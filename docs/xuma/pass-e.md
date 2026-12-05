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

### 3. HLE: XboxBvhBuilder (to do, step 1)

`runtime/crates/boxon-hle`: a module serving `xboxbvhbuilder.dll` with the DLL's 12 C++
exports (reference `xboxbvh.rs`), registered only with `BOXON_HW_RT=1` (and the Vulkan
backend). With it the title's DLL is never loaded, its 52 builder programs never run (no
`Entry::PipelineBuilder` pipelines). Each call is recorded into the title's command-list
event stream as a new `record.rs` `Entry` (appended numbers), with the build descriptions
(inputs, geometry descs, instance desc addresses, postbuild descs) copied at record time;
`vicrec`/vkback `frame::decode` gets the matching `Call`. Prebuild sizes are answered on the
title thread, as the reference does (`prebuild_info`, `told_size`: a conservative size that
the title then allocates; the host's real size lives in the host AS).

### 4. vkback: acceleration structures (to do, step 2)

New module `greenfield/vkback/src/hwrt.rs`, replaying the recorded calls in list order:
- BLAS/TLAS by `vkCmdBuildAccelerationStructuresKHR`, keyed by the console destination VA;
  host AS storage in device-local buffers accounted as derived data (size logged: pass D).
- Inputs by device address through the title window (`umem::BIAS_REQUEST` + title address):
  no copy of title memory, except the reference's sanitising copies (#3706): indices clamped
  (a vertex at or past `VertexCount` -> `0,0,0`), positions not finite or farther than 1e10
  -> NaN (inactive triangle); a geometry that cannot be given stays as an inactive one so
  `GeometryIndex` is the title's. Meshlet index format 53 and quantised 24-bit vertices 16
  decoded as the reference does.
- Scratch and instance memory from a lease pool, reused after the submission's fence.
- TLAS instances: the console instance (128 bytes, BLAS address in 256-byte units) is
  rewritten on the GPU to `VkAccelerationStructureInstanceKHR` with the host BLAS device
  address from a lookup table (reference `REMAP_HLSL`, ported to GLSL, compiled by glslc at
  build time as vkback's other shaders).
- Refits (`PERFORM_UPDATE`) only with `BOXON_HW_RT_REFIT=1` (reference default: built whole).
- Rehydration of the shipped packed static structures: the reference rebuilds them from their
  source geometry descriptions (`rehydrate_batched2`); same here.
- Eviction when the title frees memory (`title_memory_freed` from the xmem free path), LRU
  under a BLAS memory budget; a TLAS keeps the BLASes it may name until rebuilt.
- Device: umem's `full_features` device enables `VK_KHR_acceleration_structure`,
  `VK_KHR_ray_query`, `VK_KHR_deferred_host_operations` and the features only with
  `BOXON_HW_RT=1` and when `rtcaps` says the device has them (RX 7800 XT: yes).

### 5. Binding (to do, step 3)

At a dispatch of a pipeline whose translation has `ray_queries.tlas_srvs`, vkback reads the
console buffer descriptor (table root slot, dword), takes the console TLAS address from it,
looks up the host TLAS and writes `vkGetAccelerationStructureDeviceAddressKHR` into the
push-block root slot of `tlas_root_slot`. No host TLAS for that address: the address of an
empty TLAS built once (never 0).

## Status

| step | state |
|---|---|
| translator lifting + tests | done, b8535547; panic fix a561c58a |
| switch in cache keys | done: `BOXON_HW_RT`, `BOXON_HW_RT_LIFT`, `BOXON_BVH_MISS` in vkshader's `translation_fingerprint` (build.rs collects them) and boxon-gpu-vk `shader_cache` |
| translate-dir meta `ray_queries` + `ray_queries.tsv` | done |
| HLE builder + list records | done, a37fb3e7 (`Entry::HwRtBuild` 50, `HwRtCopy` 51; frame `hwrt.rs` parser) |
| vkback AS manager | to do |
| TLAS binding | to do |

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
- dxil-probe: 50 of 50 to SPIR-V.
- RGA (`-s vulkan -c gfx1101`, the installed AMD driver): the 12 first all build; f22a76fc
  builds and its ISA has 5 `image_bvh64_intersect_ray` (the hardware node test, from
  `rayQueryProceedEXT`), in 5024 lines. Full run to redo (interrupted).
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

## How to test in game (when steps 1-3 are in)

To be written with the host side.
