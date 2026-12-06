# XUMA contracts (statement only)
The contracts the implementation is meant to satisfy, as stated by the project: the contract text and its owner only.

## C0. Page state (the memory authority)
* **Contract**: every physical page of title memory has exactly one record in one ledger
  (`xuma-memory`): state `Free -> Owned -> Retiring(serial) -> Free`, owner, generation, its views
  (address, CPU, GPU) and the leases held on it. Every other component (xmem, umem binds, vkback,
  DirectStorage, textures, RT) asks the ledger and changes pages only through ledger transactions;
  no component keeps its own mapping fact. A transaction carries the title's stream position; it
  takes effect for the CPU at the call (as on the console) only once no lease conflicts, and for the
  GPU between the submissions that hold events before and after it. GPU work is tracked as
  recorded, submitted and completed, each with the generation of the pages it names; a page leaves
  `Retiring` only when the timeline passes every submission recorded before its last unmap.
  Derived objects (GPU-written textures, in-place images, buffer views, RT structures) subscribe to
  page generations and are invalidated at the transaction's position.
* **Owner**: `xuma-memory` (to build, M1).

## C1. Physical identity of title memory
* **Contract**: every title page has exactly one physical identity (a umem pool page); every view
  of it (CPU address, GPU window address, image bound in place, descriptor, derived structure)
  reads and writes that page. No permanent copy holds the page's content.
* **Owner**: `umem` (`maps`, `Lookup`). Consumers: xmem (title calls), vkback (views, images), RT.

## C2. Addressing
* **Contract**: GPU address of title address `a` = `bias + a` (sparse title window, 2^37 bytes),
  stable for the process; a shader reaches title memory only through it (one root constant).
  CPU address = `a`. Buffers and root views are BDA into the window.
* **Owner**: `umem` (`BIAS_REQUEST`, `title_window`), `TITLE_ADDRESS_BITS` (vkshader `shader.rs`).

## C3. Ownership and visibility
* **Contract**: memory written by the CPU is visible to GPU work submitted after the write
  (host-coherent memory + submission); memory written by the GPU is visible to the CPU after the
  title waits on the fence/label that follows the write; DirectStorage writes land in the page
  itself before the request's status/fence is signalled.
* **Owner**: umem (memory types), vkback submit (timeline, labels), dstorage (status order).

## C4. Lifetimes
* **Contract**: a page, a descriptor/view-table entry, an image or a derived structure is reused
  or destroyed only after every GPU submission that may read it has completed (timeline value),
  never after a frame count; a released descriptor reads as null or as its old content until then,
  never as a new owner's.
* **Owner**: vkback timeline (`serial`, `reader_reserve`), umem `bury`/`reap`, hwrt `graves`.

## C5. Order of operations, remaps and submissions
* **Contract**: a remap/unmap takes effect for GPU work in title submission order; every object
  derived from the old mapping (in-place image, texture copy, descriptor, RT structure) is
  invalidated at that queue position; CPU-immediate remaps rely on the title having waited for its
  GPU work (as on the console).
* **Owner**: umem binds (sparse queue, `bind_wait`), maporder (queue-ordered copies), vkback.

## C6. Synchronisation and coherence guarantees
* **Contract**: one timeline per renderer; labels/fences the title waits on are signalled after the
  work and memory effects they cover; barriers inside a list follow the title's; globally coherent
  accesses run at device scope (`coherent.rs`).
* **Owner**: vkback `submit.rs`, `sync.rs`, `coherent.rs`.

## C7. Translator <-> renderer conventions
* Descriptor layout (sets, bindings, types): one owner, `vkback/src/layout.rs` (`SET0`, `SET0_RTAS`, `declared`)
* Heap RTAS: one owner, set 0 binding 7 = one SSBO of host top-level addresses (`tlas_addrs`); keys in t255 at `TLAS_KEYS`; `tlas_hash` shared by translator and hwrt.rs
* Push block (256 B, VS 0.., PS 32.., root ordinals, user-word codes): one owner, vkshader `emit/shader.rs` constants
* Record format `[VIEW_TAG, w0, w1]`, kinds, generations: one owner, one module (vkshader or a `xuma-gpu` contract module)
* Magic tables (`VIEWS_AT`, `VIEW_ENTRIES`, `VIRT_SLOTS`, `RAW_TWIN`, `SLOT_STRIDES`, `VIEW_ADDRESSES`, `TLAS_KEYS`, `PAGE_USAGE_AT`): one owner, vkshader `emit/shader.rs`; vkback imports the t255 ones (boxon-vkshader is a normal dependency since 2026-12-05)
* Switches that change translation (`DIRECT_DESC`, `HW_RT`, ...): one owner, one reader (`xuma-core::env`)
* Shader cache keys: one owner, one key (translation fingerprint)
* VICREC event format: one owner, `vicrec`
* dxil-spirv version: one owner, `runtime/third_party/dxil-spirv/` (xuma.patch on BASE, build script)

## C8. Content version of title memory
* **Contract**:
  1. *Identity and content are two things.* A mapping change (C0 transition) changes what an address
     shows. A write changes bytes without changing any mapping or generation. An alias made or
     removed elsewhere changes neither for the objects at the other address.
  2. *Every writer of title memory reports the bytes it wrote, when they are there*, to one place
     (`umem::derived::wrote` / `wrote_pages`), with the title's stream position: DirectStorage and
     kernel reads (at the write, in `dstorage.rs`), the CPU as far as the page guards see it (the
     guards' block is the range), the renderer's own writes into title memory that other derived
     objects may hold copies of (write-back of GPU-written copies, exact-home write-back, queue-
     ordered page-mapping copies as their destination's content). A writer that cannot report is a
     gap listed here, never a silent path.
  3. *A write reaches every derived object made from those bytes*, by byte range (not by page:
     small textures share a page) and **through every address that shows the page** (the ledger's
     views: aliases, page lists by number).
  4. *A derived object has a content version.* It counts the batches of writes told to it since
     its registration. Its owner holds the version its copy was made from; the two differ exactly
     while the copy is stale. An object whose copy is stale is brought up to date **before the first
     work, at or after the write's stream position, that uses it** (a copy a descriptor shows, or one
     the GPU writes: ahead of the next lists; one nothing names: when it is named). No budget, timer
     or frame count stands between a reported write and that update; budgets apply only to page-
     granular reports (guards), where the write may not concern the object at all.
  5. *An object that is identity-invalid is not content-told*: it is dropped and made again (C5).
  6. *Deliberately partial is not stale*: a texture whose memory the title has not mapped (holes)
     or whose levels it has not requested is registered over holes; it is told when something
     appears there (identity) and when bytes are written there (content), nothing else.
  7. *The GPU copy is the authority for GPU-written content.* For a texture the GPU writes (render
     target, depth, unordered access) held as a copy, title memory is newer than the copy only when
     the title's side wrote it (DirectStorage, the kernel, a CPU write the guards report exactly) or
     when its address shows other pages (identity). A write the renderer's own GPU work made into
     that title memory (a buffer copy, a label, a read-back, a write-back) is not: the copy is left
     as it is. Known deviation, listed: a raw GPU copy by the title into the memory of a GPU-written
     texture does not reach its copy (C1 gap: such textures live in copies, not in their pages).
* **Owner**: `umem::derived` (the registry: identity from the ledger's transitions, content from
  `wrote`). Consumers: vkback (`derived_reach`: copies, exact homes), later RT inputs.
