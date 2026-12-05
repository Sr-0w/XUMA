# XUMA contracts between components

One definition per contract, owned by one component, used by every other one; each contract has a
check (a test or a run-time refusal) so that a mismatch is found without running the game. Status
as of 2026-12-05 (audit, [AUDIT-2026-12-05.md](AUDIT-2026-12-05.md); target [ARCHITECTURE.md](ARCHITECTURE.md)). "Gap" = a known violation, with the
pass that removes it.

## C1. Physical identity of title memory
* **Contract**: every title page has exactly one physical identity (a umem pool page); every view
  of it (CPU address, GPU window address, image bound in place, descriptor, derived structure)
  reads and writes that page. No permanent copy holds the page's content.
* **Owner**: `umem` (`maps`, `Lookup`). Consumers: xmem (title calls), vkback (views, images), RT.
* **Check**: umem unit tests; run-time stray-write detector.
* **Gaps**: identity also kept by xmem `PHYSICAL`/`PAGES`/`SHOWN`, gpu-vk range tables, a Windows
  section per allocation (D/G); texture arena copies, depth twins, re-tiling copies (C).

## C2. Addressing
* **Contract**: GPU address of title address `a` = `bias + a` (sparse title window, 2^37 bytes),
  stable for the process; a shader reaches title memory only through it (one root constant).
  CPU address = `a`. Buffers and root views are BDA into the window.
* **Owner**: `umem` (`BIAS_REQUEST`, `title_window`), `TITLE_ADDRESS_BITS` (vkshader `shader.rs`).
* **Check**: `flatviews.rs` test (constants), run-time bias check (logged).
* **Gaps**: probe default `--title-base` used where the flag is not passed (`tools.rs:841`,
  `vk-xlcost.rs:97`); the run-time bias mismatch is only logged (should refuse).

## C3. Ownership and visibility
* **Contract**: memory written by the CPU is visible to GPU work submitted after the write
  (host-coherent memory + submission); memory written by the GPU is visible to the CPU after the
  title waits on the fence/label that follows the write; DirectStorage writes land in the page
  itself before the request's status/fence is signalled.
* **Owner**: umem (memory types), vkback submit (timeline, labels), dstorage (status order).
* **Check**: to add: an integration test writing on the CPU, reading on the GPU and back (window
  and in-place image), and a streaming test (status observed => bytes present).
* **Gaps**: GPU-written images live in arena copies; the title's CPU and other passes see them only
  after texback write-back (C, prime suspect for the water loss); DS fence slot missing, DS status
  not ordered after pending GPU-ordered remaps (G).

## C4. Lifetimes
* **Contract**: a page, a descriptor/view-table entry, an image or a derived structure is reused
  or destroyed only after every GPU submission that may read it has completed (timeline value),
  never after a frame count; a released descriptor reads as null or as its old content until then,
  never as a new owner's.
* **Owner**: vkback timeline (`serial`, `reader_reserve`), umem `bury`/`reap`, hwrt `graves`.
* **Check**: to add: reuse-with-work-in-flight integration test (free + reallocate while a
  submission that reads it is pending; the pending read must see the old content).
* **Gaps**: view-table entries cooled by 8 presents (`COOL_FRAMES`), virtual slot nulled at once,
  shader ignores the generation (B); commit pieces reused at once after decommit (D/G); pushed TLAS
  address not held by the recording (E).

## C5. Order of operations, remaps and submissions
* **Contract**: a remap/unmap takes effect for GPU work in title submission order; every object
  derived from the old mapping (in-place image, texture copy, descriptor, RT structure) is
  invalidated at that queue position; CPU-immediate remaps rely on the title having waited for its
  GPU work (as on the console).
* **Owner**: umem binds (sparse queue, `bind_wait`), maporder (queue-ordered copies), vkback.
* **Check**: to add: remap integration test (image/descriptor/structure over a range, remap, next
  submission must see the new pages).
* **Gaps**: in-place image invalidation at the next processed Execute (CPU time) (C); texture
  watch resolves the backing at processing time (C); RT structures never invalidated (E);
  `CopyPageMappings` reads its source pages at apply time (D).

## C6. Synchronisation and coherence guarantees
* **Contract**: one timeline per renderer; labels/fences the title waits on are signalled after the
  work and memory effects they cover; barriers inside a list follow the title's; globally coherent
  accesses run at device scope (`coherent.rs`).
* **Owner**: vkback `submit.rs`, `sync.rs`, `coherent.rs`.
* **Check**: sync unit tests; GPU breadcrumbs at device loss (`VKB_BREADCRUMB`).

## C7. Translator <-> renderer conventions
| Convention | Single owner (target) | Check | Gap |
|---|---|---|---|
| Descriptor layout (sets, bindings, types) | `vkback/src/layout.rs` (`SET0`, `SET0_RTAS`, `declared`) | `check_spirv` at every pipeline (refuses), corpus test `VKB_SPIRV_DIR`; 0 refusals in vk131/vk132 | probe.cpp keeps its own enum (C++); set 3 (`SET_META`) declared by the probe only, never emitted so far (latent); types not compared |
| Heap RTAS | set 0 binding 7 = one SSBO of host top-level addresses (`tlas_addrs`); keys in t255 at `TLAS_KEYS`; `tlas_hash` shared by translator and hwrt.rs | layout test; to add: lookup integration test | implemented 2026-12-05 (translator, probe, vkback), built with the next re-bake |
| Push block (256 B, VS 0.., PS 32.., root ordinals, user-word codes) | vkshader `emit/shader.rs` constants | to add: shared constants imported by vkback, VS block <= 32 words assert | user-word codes duplicated as hex literals in two `push_one` copies (B) |
| Record format `[VIEW_TAG, w0, w1]`, kinds, generations | one module (vkshader or a `xuma-gpu` contract module) | to add | defined in 3 crates + asm literals (B) |
| Magic tables (`VIEWS_AT`, `VIEW_ENTRIES`, `VIRT_SLOTS`, `RAW_TWIN`, `SLOT_STRIDES`, `VIEW_ADDRESSES`, `TLAS_KEYS`, `PAGE_USAGE_AT`) | vkshader `emit/shader.rs`; vkback imports the t255 ones (boxon-vkshader is a normal dependency since 2026-12-05) | tests in vkback `lib.rs`/`flatviews.rs` (except PAGE_USAGE) | other mirrors still duplicated; `heap_slots` literal x3, no `<= VIEWS_AT` assert (B) |
| Switches that change translation (`DIRECT_DESC`, `HW_RT`, ...) | one reader (`xuma-core::env`) | to add: both sides read the same function | read differently on each side (translator accepts `VICTORY_`, renderer not): can disagree (B/E) |
| Shader cache keys | one key (translation fingerprint) | — | PE-side `shader_cache.rs` keeps a hand-written switch list (B) |
| VICREC event format | `vicrec` | to add: boxon-gpu-vk uses `vicrec` | 3 copies (record.rs, vicrec, vklive WRITTEN=9 and the WRITTEN_EXACT bit) |
| dxil-spirv version | `runtime/third_party/dxil-spirv/` (xuma.patch on BASE, build script) | rebuild from the repo | (was outside the repo until 2026-12-05) |

## Integration tests (game-independent), status
| Test | Covers | Status |
|---|---|---|
| layout contract on a translated corpus (`VKB_SPIRV_DIR`) | C7 layout | **done** (catches the vk129 crash class) |
| driver compile of lifted ray-query programs (`vk-xlcost --only`, `BOXON_HW_RT=1`) | C7 + E | done (offline tool) |
| CPU write -> GPU read -> CPU read, window and in-place image | C1, C2, C3 | to add |
| free/reallocate with a pending reader | C4 | view-table entries: `release_tests` (done); umem pieces: to add |
| remap under an image/descriptor/structure | C5 | to add |
| BLAS/TLAS build, publish, query hit/miss | E | to add (structures now suballocated: bufheap.rs) |
| streaming: status => bytes present; pending remap over a destination | C3, G | to add |
