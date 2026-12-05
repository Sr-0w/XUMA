# Pass E: hardware ray tracing on Vulkan (design and status)

Branch `vulkan/hwrt` (worktree `wt-vk-hwrt`), on top of `vulkan/xmem-windows`.
Everything is behind `BOXON_HW_RT=1`, **off by default**. With the switch off the
translation of every shader is byte for byte what it was (checked on the 2682 compute
containers of the store, DXIL and meta).

Reference: the Victory D3D12 tree (`wt-hwrt`), done and validated there:
`crates/victory-gpu/src/hwrt.rs` (structures), `crates/victory-hle/src/modules/xboxbvh.rs`
(HLE of the title's `XboxBvhBuilder.dll`), `crates/victory-shader/src/emit/rayquery.rs`
(lifting), and `docs/victory/fork-ray-tracing.md` here. Origin chain (GPL-3.0):
SandBar-developer/VIctory-SandBar 1f07fbe3 and follow-ups, after
Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0, 5f55bca8 (570a7f7c); original by dakisback2
ecc49d5b, 72f8316a (85b0b11b).

## Why

GPU profile (`profile-2026-12-04.md`): the top compute shaders f22a76fc (11-14 ms),
6d7fe774 (8-11 ms), 3592426e (2-3 ms) and others are the title's BVH traversals with the
node test `image_bvh(64)_intersect_ray` emulated in software: ~25-27 ms of ~110 ms GPU per
frame, plus the title's 52 builder programs (run translated today, `Entry::PipelineBuilder`).

## Design

### 1. Translator: traversal loops lifted to RayQuery (done)

`greenfield/vkshader/src/emit/rayquery.rs` (ported whole) finds the console traversal loops
(per-lane `image_bvh64_intersect_ray`, wave-shared pairs `image_bvh_intersect_ray`) and lifts
a loop to a DXR 1.1 `RayQuery` only where every value the loop leaves behind is accounted
for. A loop that is not keeps the software walk; with `BOXON_HW_RT=1` that walk misses every
node (`intersect.rs` `bvh_miss`: the console structures are never written once the builder is
ours, a walk would read memory nobody filled). A program whose lifted form is refused by the
lowering is lowered again without lifting.

The top-level structure is a root `RaytracingAccelerationStructure` SRV at `t230..t241` in
`ROOT_CBV_SPACE` (`SLOT_TLAS_BASE..=SLOT_TLAS_MAX`), listed in `root_srvs`.
`HostShader.ray_queries.tlas_srvs` = `(tlas_root_slot, table_root_slot, table_dword)`: the
host binds there the host TLAS of the console structure whose address is in the buffer
descriptor at dword `table_dword` of the table of root parameter `table_root_slot`.

### 2. DXIL to SPIR-V (no change needed)

dxil-probe (`vkback/tools/probe.cpp`) maps every root SRV in `ROOT_SPACE` to
`DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS` with a push-block root index. dxil-spirv b540c8a
handles an `RTAccelerationStructure` root descriptor by loading the 64-bit address from the
push block and `OpConvertUToAccelerationStructureKHR` (`dxil_resources.cpp`
`resource_is_physical_rtas`). DXIL `RayQuery` ops become `SPV_KHR_ray_query`.
**So binding a TLAS is writing its device address into the root slot of the push block:
no descriptor set, no change in the descriptor code (pass B's area).**

### 3. HLE: XboxBvhBuilder (done, step 1)

`boxon-hle` `vk_hle/xboxbvh.rs` serves `xboxbvhbuilder.dll` with the DLL's 12 C++ exports,
registered only with `BOXON_HW_RT=1` on the Vulkan backend (`modules::all`). The title's DLL
is then never loaded and its 52 builder programs never run (no `Entry::PipelineBuilder`
pipelines). `boxon-gpu-vk` `hwrt.rs` holds the DLL's ABI structures and records:
- `Entry::HwRtBuild` (50, a list call): one record of bytes (`encode_builds`, parsed by
  `frame::hwrt::parse_builds`) with every build of the call, each with its console dest and
  source, inputs, told size, the geometry descriptions as the title gave them (a null slot of
  the array-of-pointers layout kept as kind 0xffff so `GeometryIndex` stays the title's), and
  its postbuild requests. Copied at record time.
- `Entry::HwRtCopy` (51): dest, source, mode.
- Rehydrations (the shipped packed static structures) are recorded as bottom-level builds
  from their source geometry (the reference's approach; the packed bytes are not read).
- Prebuild and postbuild sizes: a deterministic estimate (256 + 128 bytes a primitive or
  instance), at least 256 and a multiple of 256 (#3706). They only place the title's own
  allocations: the host holds the structures, nothing of the title's structure memory is
  read or written on this path.

### 4. vkback: acceleration structures (done, step 2)

`greenfield/vkback/src/hwrt.rs` (`HwRt`, made at the first build; `live.rs` runs
`Call::HwRtBuild` / `Call::HwRtCopy` in list order; lists with them stay on the serial path:
`liststage` sends unknown entries there):
- Each build is planned then placed in turn (a top level's instance table names the bottom
  levels placed before it in the same call); then recorded: the prep dispatches, a barrier,
  the bottom-level builds, a barrier, the top-level builds, a barrier; then the postbuild
  answers (`write_label`: the told size; serialisation: told size and 0).
- `vkCmdBuildAccelerationStructuresKHR` goes through the tape (`tape.rs` `Op::BuildAs`,
  `record_as_build`; `Fns::accel`), so taped lists replay it on the recording threads.
- Host structure keyed by the console destination address; rebuilt in place when only the
  map holds it and it is big enough, else a new one (the old one in `graves` until the
  timeline passes and no top level holds it; its storage goes to a pool for the next).
- Inputs (`shaders/hwrt_prep.comp`, read through the title window, `bias + title address`):
  16/32-bit indices clamped to 32-bit ones, the title's meshlet indices (format 53) decoded,
  positions of every vertex format the console builder takes (float32 2/3 components,
  float16, unorm/snorm 16 and 8, 10-10-10-2) to float3 with far/non-finite -> NaN, the
  title's quantised positions (format 16) decoded, a transform copied 16-byte aligned. AABBs
  are read in place (8-aligned, stride a multiple of 8; otherwise an empty geometry). A
  geometry whose format is not taken, null, or of the other type than the structure's stays
  as an empty geometry (counted).
- Top levels: the 64-byte D3D12 instance descriptions are copied with the bottom-level
  console address replaced by the host one from a sorted table (binary search on the card;
  absent: address 0, an inactive instance). The table is rebuilt only when a bottom level
  changed (`version`), and the top level keeps the bottom levels of its table alive.
- Scratch, prep outputs, instance copies, tables: leases from a pool, given back after the
  submission's serial (`retire`), spare bounded (256 MiB).
- Refits only with `BOXON_HW_RT_REFIT=1` and when the source is updatable with the same
  primitive counts; otherwise built whole (`PERFORM_UPDATE` stripped).
- Copies: the destination names the source's host structure (no GPU copy).
- Device: umem's full-features device enables `VK_KHR_acceleration_structure`,
  `VK_KHR_ray_query`, `VK_KHR_deferred_host_operations` and their features only with
  `BOXON_HW_RT=1` (`umem::hw_rt_requested`, `Memory::has_ray_tracing`).
- Memory: the report line every window, "hardware RT: N structures X MiB (derived), leases
  ... builds ... empty geometries ... top levels bound (missing)".

### 5. Binding (done, step 3)

`draw.rs` `push_one`: for an `s` root that is one of the translation's `tlas` rows (meta
`ray_queries.tlas`, `shader.rs` `Translated::tlas`), the console address is the view address
of the slot at `root_table(table_slot) + dword * 4` (`view_addr`, as user words 0x101/0x102),
and the pushed address is the host top level's device address, or the empty top level's
(built once at the manager's creation) when the title's is not built. The parallel recorders
(`execpar`) send a list with such a pipeline to the serial path.

## Status

| step | state |
|---|---|
| translator lifting + tests | done, b8535547; panic fix a561c58a |
| switch in cache keys | done: `BOXON_HW_RT`, `BOXON_HW_RT_LIFT`, `BOXON_BVH_MISS` in vkshader's `translation_fingerprint` (build.rs collects them) and boxon-gpu-vk `shader_cache` |
| translate-dir meta `ray_queries` + `ray_queries.tsv` | done |
| HLE builder + list records | done, a37fb3e7 (`Entry::HwRtBuild` 50, `HwRtCopy` 51; frame `hwrt.rs` parser) |
| vkback AS manager | done (compiles; not run in game) |
| TLAS binding | done (compiles; not run in game) |

### Offline results (2026-12-05, store containers, 2682 compute)

- `BOXON_HW_RT=1`: 2682 translate. Off: 2682, identical (DXIL and meta) to the base translator.
- Programs with traversal loops: **64; lifted fully 54, partly 3, fell back 7** (0b57596e;
  was 49 / 1 / 14). The heaviest three lift fully: f22a76fc (5 loops), 6d7fe774 (7),
  3592426e (8).
- The 14 that fell back are all wave-shared walks (`image_bvh_intersect_ray`). Diagnosed with
  `BOXON_HW_RT_WHY=2`: the loops themselves pass the analysis; the lowering then met lane-mask
  joins at the loop's exit whose value on the loop edge is a mask the skipped loop blocks made
  (EXEC, and registers the walk uses as scratch masks: `s_and_b32 s, s74, exec`,
  `s_and_saveexec`, compares on its stack and node data). `Lower::lifted_exit_mask` gives
  that edge EXEC as it came into the loop (the walk's back branch is the wave's), a mask the
  walk does not change, no lanes for a register that may hold both a mask and a number at the
  exit (not one virtual register live across it: the console compiler reuses a register only
  once its value is dead) or for one nothing past the loop reads; otherwise the lift is
  refused. 7 of the 14 now lift (5 fully: 43ce3255, 881646f6, a96bb7e1, b1e1f8b5, e9c39e7e;
  partly: 1250dc06 33 of 36, 81378347 10 of 12, whose remaining loops have the older reason
  "unrecognized live-out value", as a41f0b55 9 of 12).
- **The 7 that still fall back** read, after the walk, a lane mask the walk itself computed,
  in cross-lane code that combines a ray's results (`s_and_b32` of it with another mask, then
  `v_cndmask_b32`; `v_readlane` of the hit distance at the first lane before it):
  | program | register at the exit | what the walk leaves in it |
  |---|---|---|
  | 534b3645, fb515ca9 | S16, read by `v_cndmask_b32` | `s_and_saveexec` / `s_and_b32` of compares on node data (three masks, all made by the walk) |
  | c2d3fdef, d50c03da | S64 / S55, read by `s_and_b32` | a mask the walk computes or the pre-loop mask (two different masks) |
  | 7ec122fc | S57, read by `s_and_b32` | EXEC copied inside the walk (`s_mov_b32 s57, exec`) or a pre-loop mask |
  | 9ad35778 | S54, read by `s_and_b32` | `s_lshl_b64` in the walk or `s_lshr_b64` before it (two shifts) |
  | ffd9788b | S52, read by `s_and_b32` | `v_readfirstlane`, `v_readlane`, a literal, an `s_load_dword` |
  Their per-lane value depends on which lanes were active at the walk's last pass through
  that code: state of the console's traversal schedule that a `RayQuery` does not have. No
  equivalent can be derived from the code alone without the meaning of these joins, so they
  are refused, not guessed.
- dxil-probe: 64 of 64 (the 50 lifted and the 14 that fall back) to SPIR-V.
- RGA (`-s vulkan -c gfx1101`, the installed AMD driver): **64 of 64 build**. The 50 with
  lifted loops have the hardware node test `image_bvh64_intersect_ray` in their ISA (from
  `rayQueryProceedEXT`): f22a76fc 5 (5024 ISA lines), 6d7fe774 7 (13791), 3592426e 8 (9963).
  The 14 that fall back have none (their walk misses at once).
- RGA gfx1101 on the 7 newly lifted: all build; each has as many `image_bvh64_intersect_ray`
  as lifted loops (1250dc06 33, 43ce3255 12, 81378347 10, 881646f6 4, a96bb7e1 4, b1e1f8b5 4,
  e9c39e7e 12). dxil-probe: all to SPIR-V.
- vkshader tests: 353 pass, 7 ignored (two need local title data:
  `the_store_containers_lift_their_ray_queries` with `BOXON_RT_CONTAINERS`).

### Per-query refusal and the hybrid builder (2026-12-05)

- **Per-query refusal** (69e73df7): a lifted query the lowering refuses (and names:
  `rayquery::REFUSED_QUERY`) keeps its software walk; the plan is made again without it
  (`analyze_excluding`) and every other loop of the program lifts. 64 trace programs:
  **54 lifted fully, 10 partly, 0 fall back; 362 of 397 loops lifted, 35 on the software walk.**
  dxil-probe: the 10 partial programs to SPIR-V; RGA gfx1101: all 10 build, each with exactly
  as many `image_bvh64_intersect_ray` as lifted loops. Off: the 64 translate byte for byte as
  the base translator.
- **Hybrid builder** (`BOXON_HW_RT_BUILDER`, default `auto`): with `BOXON_HW_RT=1`, a loop left
  unlifted is the software walk itself (not the forced miss), over console structures the
  title's own builder writes:
  - generic HLE wrapper (`boxon-hle` `registry::wraps` / `set_wrapped` / `wrapped`,
    `modules::wrapping`): the app maps the title's copy of a DLL our module wraps (its imports
    still bind to our exports) and hands it the DLL's exports of the names we serve;
  - `vk_hle/xboxbvh.rs` forwards each of the 12 calls to the title's DLL as well as recording
    the host builds; the title's answers stand (prebuild sizes, postbuild writes, HRESULTs;
    our records then carry no postbuild answers);
  - the decision (`boxon-gpu-vk` `hwrt::builder_forwarding`, once, at the builder's
    construction): `1` always, `0` never (then unlifted loops miss: not for validation),
    `auto` forwards unless this translator build is known to leave no software loop:
    `boxon translate --warm` writes `hwrt-complete-<build>.txt` in the shader cache folder
    after translating the whole store, and every translation keeping a software loop is noted
    in `hwrt-software-<build>.txt`; complete and none noted: the title's builder is not called;
  - cost in the "hardware RT:" line: dispatches of the title's builder programs since the start
    (the D3D12 tree measured ~13 ms of `CopyForBVHUpdate` alone in the dorm). `BOXON_HW_RT_BUILDER`
    is a translation switch (in both cache keys).

### Open: the 10 programs with loops on the software walk (the path to drop the hybrid)

Per program, loops left (found - lifted) and why:

| program | loops left | reason |
|---|---|---|
| 1250dc06 | 3 of 36 | loop analysis: unrecognized live-out (a phi of the loop, V74, read after it) |
| 81378347 | 2 of 12 | loop analysis: unrecognized live-out (V72) |
| a41f0b55 | 3 of 12 | loop analysis: unrecognized live-out (V75) |
| 534b3645 | 2 of 12 | exit mask S16 read after the walk (`v_cndmask_b32`): three masks the walk makes |
| fb515ca9 | 5 of 36 | the same shape (S16) |
| c2d3fdef | 3 of 12 | exit mask S64 read by `s_and_b32`: a walk mask or the pre-loop mask |
| d50c03da | 3 of 6 | the same shape (S55) |
| 7ec122fc | 5 of 18 | exit mask S57: EXEC copied inside the walk or a pre-loop mask |
| 9ad35778 | 1 of 6 | exit register S54: `s_lshl_b64` in the walk or `s_lshr_b64` before it |
| ffd9788b | 8 of 36 | exit register S52: `v_readfirstlane` / `v_readlane` / literal / `s_load_dword` |

The common shape (seen in a96bb7e1 before it lifted, and in these): after the wave-shared walk
the program combines a ray's results across lanes: `s_and_b32 s, s76, exec` / `s_ff1_i32_b32`
picks a lane, `v_readlane_b32` its hit distance, `v_cmp_eq_f32` against each lane's, then
`s_and_b32` of that with a mask the walk left (lanes that were in a branch of the walk's last
pass: `s_and_saveexec` after compares on node and stack data), and `v_cndmask_b32` selects
values with it. To lift those loops: find what the walk's last-pass masks mean for the
combine (likely "lanes whose candidate came from this half of the pair"), give them from the
`RayQuery`'s committed state, and teach the loop analysis the three live-out phis. Then the
hybrid builder is not called (`auto`).

### The "unrecognized live-out" loops (1250dc06, 81378347, a41f0b55: 8 loops), 2026-12-05
`BOXON_HW_RT_WHY=2` now prints, for such a value, the reads it reaches through phi chains outside
the loop and the phi's arguments with their definitions. All 8: a loop-carried VGPR (v57-v75)
whose header phi takes a pre-loop copy (`v_mov_b32` of another VGPR) and an update made inside the
walk; after the loop it is read as a float (`v_mul_f32` / `v_mac_f32`). Likely an attribute
captured when a hit is committed. To lift: find the update's block (the commit path) and give the
value from the `RayQuery`'s committed state (a new `LiveOutKind`), as for t / barycentrics.

### Open: structures read from the descriptor heap (5 more programs partly lifted)

A query whose TLAS comes from `ResourceDescriptorHeap[]` (`TlasSource::Heap`) is refused
(`HEAP_TLAS_BOUND = false` in rayquery.rs): 12 queries in 002e93a6, 07c93bfb, 0e64f14f, 96ccb14e,
dbdbf362. Lifted, they became dxil-spirv's bindless acceleration-structure array (set 0,
binding 7), which the runtime layout does not declare: the AMD Windows driver crashed at pipeline
creation (vk129 bake, amdvlk64 +0x1116e8; found with spirv-reduce, 2026-12-05). To lift them: a
GPU table from console structure address to host TLAS address (hwrt.rs fills it at each top-level
build), the query loads the console descriptor's address from the heap and looks it up; then
`HEAP_TLAS_BOUND = true`.

Design (2026-12-05, all on the GPU; no CPU tracking of which slot holds a structure):
1. The lifted query reads the console structure address of its heap slot from `VIEW_ADDRESSES`
   (kept by vkback for every buffer view, as the by-address paths use it).
2. It looks the address up in a small open-addressing table (`hwrt.rs`, N entries: keys = console
   top-level addresses) reached by BDA through a new root (`s254`, as `s255` for the strides):
   probe from `hash(addr) % N`, at most P probes; found -> entry j, not found -> entry 0.
3. It calls the heap RTAS handle with index j. The probe maps heap RTAS to
   `DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_BUFFER_DEVICE_ADDRESS` (raw VA, as vkd3d-proton binds heap
   RTAS): dxil-spirv loads a u64 from an SSBO at set 0 binding 7 indexed by j and converts it
   (`OpConvertUToAccelerationStructureKHR`). Binding 7 becomes that SSBO in the layout; its
   entries are the host top levels' device addresses, entry 0 the empty top level.
4. `hwrt.rs` updates key and address of an entry with `cmd_update_buffer` in the command stream
   at each top-level build (GPU order: a query sees the table as of its place in the stream).

Offline check of driver compiles: `BOXON_HW_RT=1 vk-xlcost <translate-dir out> <tsv> --only <hashes>`
(its device enables ray query with the switch since fc503346); a crash is a segfault of vk-xlcost.

## How to enable

```
BOXON_HW_RT=1            # everything of pass E (off by default)
BOXON_HW_RT_LIFT=0       # diagnostic: structures built, no loop lifted (every ray misses)
BOXON_HW_RT_WHY=1        # log why a loop is not lifted (=2: more)
BOXON_HW_RT_REFIT=1      # refit dynamic BLASes instead of building them whole
BOXON_HW_RT_BUILDER=auto # the title's builder too where loops stay on the software walk (1 always, 0 never)
```

## How to validate offline

```
cd runtime/greenfield/vkback/translate && cargo build --release
BOXON_HW_RT=1 translate-dir <containers dir with compute-*.bin> <out>   # ray_queries.tsv
dxil-probe <out>/CS/<h>.dxil <h>.spv --push-base 0 --user-dwords N --title-base 0x200000000000 --root <c:/s:/u: from meta>
C:\Tools\rga\rga.exe -s vulkan -c gfx1101 --comp <h>.spv --isa <h>.isa
```

## What remains before an in-game test

- Nothing blocks a first run: everything compiles, off by default.
- Not ported from the reference (documented gaps): eviction when the title frees memory
  (structures stay until rebuilt or replaced at the same address; memory is in the report
  line), the per-frame BLAS budget/backlog and the BLAS memory budget with LRU, compaction
  (a copy aliases), DRED-style markers.
- The 14 programs that fall back (their rays miss with the switch on).
- No vkback test runs a build on the GPU yet (the prep shader and the builds are only
  compiled; vkback tests cover the push block and the formats).

## How to test in game

1. `BOXON_HW_RT=1` (with the bench save, fullscreen, as every run). First run: also
   `BOXON_HW_RT_WHY=1` to log the loops not lifted. Shader cache: the switch is in the key,
   so the trace programs translate again (lifted) on first use.
2. Check in the log: "HLE XboxBvhBuilder constructed (pass E ...)", no
   "hardware RT unavailable", and the "hardware RT:" report line (structures, builds bottom/
   top, empty geometries, top levels bound vs missing). Missing should fall to ~0 once the
   world is in.
3. Look for rule-32 lines with "hardware RT" (records that do not parse, structures not made).
4. Picture against the console video (`vmatch.py`): interiors lit, shadows of lamps and sun,
   reflections. Compare with `BOXON_HW_RT_LIFT=0` (structures built, every ray misses) to see
   what the lifted traversal gives.
5. GPU profile: f22a76fc, 6d7fe774, 3592426e should drop from ~25 ms to a few ms.
6. A device loss: run again with `BOXON_HW_RT_LIFT=0`; if it stays, it is in the structure
   work (builds, preps), if it goes, in the lifted traversal.
