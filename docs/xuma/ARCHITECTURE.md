# XUMA architecture: component map and audit (2026-12-05)

The lead's transversal directive (PLAN.md): XUMA is one architecture we own end to end. This file
maps what exists (audit of `runtime/`, 2026-12-05, ~340k lines of Rust + one C++ tool), what each
part is responsible for, how the parts talk, and which inherited Boxon/VKtory assumptions contradict
the target. The contracts between parts are in [CONTRACTS.md](CONTRACTS.md). Each violation below
names the pass (PLAN.md A-H) that removes it.

Target, in one paragraph: the title runs natively on x86-64; its system calls are implemented by
our HLE; its memory is one physical identity per page (umem), reached directly by CPU and GPU at
stable addresses (GPU VA = window bias + title address), placed by real use; its GPU commands are
recorded by vkback on Vulkan (AMD Windows driver), its shaders translated RDNA2 -> DXIL -> SPIR-V
with descriptors read by the shaders from the title's own heap and buffers by address; hardware RT
from the title's builder calls; no legacy path, no duplicated source of truth, no compatibility layer.

## 1. Components

| Component (code) | Responsibility | Live on XUMA? | XUMA name |
|---|---|---|---|
| `apps/boxon` | CLI: `run`, precompile/bake (`vk-store` compiled in), translate tools | yes | `xuma` |
| `crates/boxon-pe` | PE32+/COFF reading | yes | part of `xuma-loader` |
| `crates/boxon-loader` | map the title's image, bind imports, code patches, crash reports | yes | `xuma-loader` |
| `crates/boxon-core` | config, paths, env lookup (BOXON_/VICTORY_ fallback), logging | yes | `xuma-core` |
| `crates/boxon-game` | title profiles, shader container archive | yes | part of `xuma-core` |
| `crates/boxon-hle` | Xbox system API; `vk_hle/` = the XUMA modules (xmem, umem client, dstorage, d3d12x, xboxbvh) | yes (vk_hle); legacy D3D12 modules compiled in | `xuma-hle` (+ `xuma-streaming` = vk_hle/dstorage) |
| `greenfield/umem` | physical page identity, title window (sparse), binds/ordering, homes (pass A) | yes | `xuma-memory` |
| `crates/boxon-gpu-vk` | D3D12.X front end: objects, root signatures, descriptor heaps/view table, VICREC event recording, shader cache (PE side), RT builder HLE | yes | `xuma-gpu` |
| `greenfield/vicrec`, `greenfield/frame` | event format (VICREC02) and decoders shared with vkback | yes (+ capture/replay-only code) | part of `xuma-gpu` |
| `greenfield/vkback` (+ `translate/`, `tools/probe.cpp`) | the Vulkan renderer: decode, record (workers/tape), submit, descriptors, images, memory views, RT structures; tools translate-dir, dxil-probe, vk-store, vk-xlcost | yes | `xuma-vulkan` (+ `xuma-rt` = hwrt.rs if split) |
| `greenfield/vkshader` (`boxon-vkshader`) | RDNA2 -> DXIL translator, ray-query lifting | yes | `xuma-shader` |
| `crates/boxon-pipeline` | content-addressed cache (both shader caches) | yes | part of `xuma-shader` |
| `crates/boxon-gpu` (74k) | the D3D12 backend | **no** (linked; only `console::set` and app tools call it) | remove |
| `crates/boxon-shader` (57k) | older drifted copy of the translator | **no** for runtime (app translate tools, boxon-gpu) | remove |
| `greenfield/wine` | Wine/Unix bridge (op codes, vkback-bridge) | partly (op codes, bridge entry) | fold into xuma-gpu/xuma-memory |
| dxil-spirv (third party, via dxil-probe) | DXIL -> SPIR-V | yes | keep name |

## 2. Flows

* **Commands**: title -> `boxon-gpu-vk` objects -> VICREC events (`record.rs`) through `unixgate`
  -> vkback `live.rs` decoder (`liststage.rs`) -> `execpar` workers -> tape -> submit (one timeline).
* **Descriptors**: title writes `[VIEW_TAG, w0, w1]` records (view-table entry / CONSTANT / PLACED);
  PE `sync_heaps` diffs a full CPU copy of each heap every Execute and sends changed slots; vkback
  rebuilds host descriptors per slot (default path) or, with pass B, shaders read the record and
  index host descriptors by view-table entry (virtual range `VIEWS_AT`).
* **Memory**: `xmem` (title XMem* calls) -> umem pool (64 GiB, 64 MiB chunks) shown at title
  addresses and bound in the sparse title window; queue-ordered `CopyPageMappings` via maporder;
  notifications (`title_memory_*`, `kernel_will_write`) -> vkback WRITTEN events.
* **Streaming**: `vk_hle/dstorage.rs` decodes (zlib-rs, BCPack) into RAM, copies to the destination
  (address or page list), notifies; status written in sequence order.
* **Shaders**: console container -> `boxon-vkshader` (translate-dir or PE-side shader_cache) ->
  DXIL + meta -> dxil-probe (dxil-spirv) -> SPIR-V -> `pipejob` (layout contract check) -> driver.
* **RT**: title builder calls -> `xboxbvh` HLE -> `HwRtBuild` events -> vkback `hwrt.rs` (prep
  shader, BLAS/TLAS) -> TLAS address pushed to lifted queries (root `s230..241`).

## 3. Inherited assumptions that contradict the target (and the pass that removes them)

1. **Two backends.** Vulkan only with `BOXON_BACKEND=vulkan`; the D3D12 modules, `boxon-gpu` and
   `boxon-shader` are compiled and linked (hle `lib.rs:28-38`, `modules/mod.rs:61-108`). -> naming
   step 1 + G: XUMA is the only backend; remove D3D12 modules and crates.
2. **Several page-identity tables.** xmem `PHYSICAL`/`PAGES`/`SHOWN`, umem `maps`/`Lookup`, homes
   statics, gpu-vk `UMEM`/`GPU_ONLY` ranges, a Windows section per allocation besides the umem pool.
   -> D/G: umem is the only identity; xmem keeps title-call bookkeeping only; sections removed.
3. **Texture copies instead of title memory.** Every non-linear texture is an arena copy refilled
   from the window; GPU-written images live in the arena (vk130: 1,178 GPU-written images, ~4 GB)
   and reach title memory only through texback's heuristic write-back; depth twins; re-tiling copies.
   -> C: images over title memory (one identity), explicit layout transforms where the hardware
   format differs, write-back as a contract, not a heuristic. **Prime suspect for the water loss**
   (the title's CPU and its other passes read GPU-written water data through title memory).
4. **Descriptor rebuild per slot on the CPU** with five copies of each descriptor (title heap, PE
   `SentSlots.copied`, PE view table, vkback view table, vkback slot cache); pass B off by default.
   -> B.
5. **Reuse by frame count, not GPU completion.** View-table entries reused after 8 title presents
   (`COOL_FRAMES`), virtual slot nulled at once, shaders never check the generation. -> B.
6. **Commit pieces reused while GPU work is in flight** (`decommit` -> `free_piece` immediately; only
   whole chunks go through `bury`/`reap`). -> D/G.
7. **Invalidation at CPU time, not queue time.** In-place images dropped at the next Execute vkback
   processes; texture watch resolves the backing when the event is processed, not when written;
   RT structures never invalidated on unmap. -> C (images), E (structures), D (ordering).
8. **Placement by Xbox attribute, not use.** `Kind::from_xbox_attributes`, chunk kind fixed at first
   view; use-based placement only in pass A (closed, off). -> A when reopened in H.
9. **DirectStorage gaps.** Fence-signal slot not implemented (`missing::<5>`); status does not wait
   for pending GPU-ordered remaps over destinations; decode-aside + copy. -> G.
10. **Contracts defined twice or as literals.** Layout (probe.cpp vs layout.rs; set 0 binding 7 and
    set 3 declared by the probe only), push-block user-word codes (hex literals in two vkback
    copies of `push_one`), VICREC format (three copies), record constants (three crates), switch
    reading (`BOXON_DIRECT_DESC`/`BOXON_HW_RT` read differently on each side: can disagree),
    `heap_slots` literal x3 with no `<= VIEWS_AT` check, two shader-cache keys. -> CONTRACTS.md,
    each with the pass that owns it.
11. **RADV/Linux/Wine assumptions** in comments and code (RADV notes, `on_wine()`, Unix .so paths,
    RX 9070 XT host constants) on an AMD Windows target. -> naming/cleanup steps, by component.
12. **Switch sprawl**: ~500 env switch names (BOXON_ 93+69+140+42, VKB_ 74, UMEM_ 16, VICTORY_
    fallback on every lookup). -> naming: one `XUMA_` registry; diagnostics kept only where they
    serve an open question.

## 4. Naming plan (XUMA identity)

Grouped steps, each one build, never a priority over architecture:
1. Remove what is not XUMA (D3D12 modules of boxon-hle, `boxon-gpu`, `boxon-shader`, Wine paths).
2. Crates: boxon-core -> xuma-core, boxon-loader(+pe) -> xuma-loader, boxon-hle -> xuma-hle,
   umem -> xuma-memory, boxon-gpu-vk(+vicrec, frame) -> xuma-gpu, vkback -> xuma-vulkan,
   boxon-vkshader(+pipeline) -> xuma-shader; binary `boxon` -> `xuma`.
3. Env: one registry (`xuma-core::env`) reading `XUMA_*`; old names accepted for one transition
   build with a loud note, then removed.
4. Paths: `%LOCALAPPDATA%\XUMA\{cache,data,shader-store,tools}`; logs and messages.
5. **Driver cache**: the AMD driver keys its pipeline cache by executable name; the precompile
   already bakes under the running exe (`precompile.rs:110-112`). The exe rename is done together
   with the next translator change that forces a full re-bake anyway (no extra 2 h bake).
Licences, copyrights and provenance of Boxon/VKtory and third parties stay (LICENSE, headers, README
section on provenance).
