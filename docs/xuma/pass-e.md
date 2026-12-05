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
- Programs with traversal loops: **64; lifted fully 49, partly 1, fell back 14**.
  The 14 (all wave-shared pair loops, 4 to 36 each, e.g. 1250dc06, fb515ca9, ffd9788b) first
  panicked in the bitcode writer: a live instruction read a phi of a lifted loop's skipped
  blocks. `Module::unreached_read` now finds that and the lifted form is refused (reason
  "a lifted ray query leaves a value of its loop in use"): they keep the software walk, which
  misses every node with `BOXON_HW_RT=1`. **Open: their rays miss until the lift accounts for
  that value** (fidelity loss on whatever those programs light; they must be identified in a
  run, `BOXON_HW_RT_WHY=1`).
  The partial one, a41f0b55: 9 of 12 wave-shared loops lifted, "bvh32: unrecognized live-out
  value" (a phi the analysis does not account for: it keeps the walk, by the rules).
  The three heaviest lift fully: f22a76fc (5 loops), 6d7fe774 (7), 3592426e (8).
- dxil-probe: 64 of 64 (the 50 lifted and the 14 that fall back) to SPIR-V.
- RGA (`-s vulkan -c gfx1101`, the installed AMD driver): **64 of 64 build**. The 50 with
  lifted loops have the hardware node test `image_bvh64_intersect_ray` in their ISA (from
  `rayQueryProceedEXT`): f22a76fc 5 (5024 ISA lines), 6d7fe774 7 (13791), 3592426e 8 (9963).
  The 14 that fall back have none (their walk misses at once).
- vkshader tests: 353 pass (rayquery_tests: 6 pass, 1 ignored needing a local cache).

### Open

- The 14 programs that fall back (above): root cause in `rayquery.rs`'s live-out accounting
  for wave-shared pairs (a phi of the loop read after it).

## How to enable

```
BOXON_HW_RT=1            # everything of pass E (off by default)
BOXON_HW_RT_LIFT=0       # diagnostic: structures built, no loop lifted (every ray misses)
BOXON_HW_RT_WHY=1        # log why a loop is not lifted (=2: more)
BOXON_HW_RT_REFIT=1      # refit dynamic BLASes instead of building them whole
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
