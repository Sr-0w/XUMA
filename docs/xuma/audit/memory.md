# Audit: memory coherence (umem, derived, binds, budget, pagesync; render's copies, aliases, write-backs, images, heap, retire, arena)

Branch `xuma/audit-memory`, 2026-12-12. Scope (lead's correction): the completeness of xuma-render
and its wiring to umem, the ledger and the derived registry; vkback is the functional reference,
never the architectural one. Each row: the console input, where xuma-render receives it, what
executes it, status, evidence, fix, test.

Status words: **complete**, **incomplete**, **missing**, **not wired**, **violates** (invariant).

## Matrix

| # | Console input | Received | Executed on Vulkan | Status | Evidence | Fix | Test |
|---|---|---|---|---|---|---|---|
| M1 | Unordered views of a depth-stencil texture's planes (UAV `PlaneSlice`; R16 of a D16 plane, R8_UINT of the stencil plane): the tiled lighting's class buffer | `Images::view` from view-table entries and placed records | Colour twin per plane, made with the first such view; copies at the title's barriers into and out of unordered access (`twin.rs`), exact stages | **complete** (was: storage view on an image without STORAGE usage, the stores lost: the lighting tiles of xr77) | E1: formats 118/119/120 and the plane index of the 2D unordered view (API contract); the ISA of a title program writing both planes through two unordered views (stencil read as green, dmask 0x2); xr77 traces of the 119/120 views | 94b0bf6, 91ead9e | twin.rs unit tests; images `unordered_views_of_a_depth_texture_go_to_its_twin`; **GPU: xr-twin-probe passed (420827c)** |
| M2 | Title writes (DirectStorage, kernel, CPU by guard, remaps) over a texture the GPU writes | derived registry invalidations (`reach`) | GPU-written colour textures registered by their title memory; `gpu_ahead` from each list's declared writes; refill, keep (C8.7) or rule-32 conflict, as vkback `derived_reach` | **complete** (was: not registered, never told) | C8.7, one-write-path.md 4; vkback derived.rs | 92f9cc7 | 139 render lib tests; no device test drives `reach` |
| M3 | CPU store / write into bytes of a GPU-written copy (SYNC) | `cpu_sync` (review.rs) | Page marks at first GPU write (pagesync); `sync_cpu_access`: copies over the pages through every view, kept open, those ahead written back, answered with the write-back's timeline value | **complete** (was: answered "nothing", no page marked; the bridge never gave the waiters xuma-render's timeline) | C8.8-C8.9; liveproto cpusync; vkback texback.rs | 420827c | build + lib tests; not run on GPU |
| M4 | A placed view of another shape over a GPU-written texture | `placed_alias` `Over::Mismatch` | write-back after each submission that may write it (back.rs) | complete (unchanged) | render-review W1 | — | xr-writeback-probe |
| M5 | A placed view of the same texels as a GPU-written texture | `placed_alias` `Over::Alias` | view of its image in the view's format | complete (unchanged) | vkback `alias_at` | — | alias.rs tests |
| M6 | A placed view of the same texels as a copy of title memory (object texture, or another description) | `placed_alias` → `copy_over` | view of that image (one texture, one image) | **complete** (was: a second copy, filled and refilled) | C1 (one identity) | a7951b9 | `a_view_of_a_copys_texels_shows_its_image` |
| M7 | A streamed texture gaining lower levels | `placed_view` (key with base level), `placed_grow` | one sparse resident image of the whole chain (`make_from` -> `make_streamed` for placed 2D textures held from a level above 0); a lower level grows it in place: levels bound (umem `bind_image_levels`), UNDEFINED -> GENERAL, registered again over the longer prefix, refilled with exactly the new levels' bytes `[old prefix end, new prefix end)` (the console lays a chain out smallest level first: `Layout::bytes_from`) | **complete** (GPU: sampling cost of sparse sampled textures still to measure) | held.rs, F1, tiling `bytes_from` | a60d090, e47fd2f, 5709eef | `a_streamed_texture_binds_only_the_levels_it_did_not_have`; lib 168 |
| M8 | GPU→GPU over the same bytes, other identity (texture over texture, `written_over`) | alias census | measured only (census, `over_at_position` through aliases) | **incomplete**: awaiting the census run on a7951b9 | C9.3 | 54b7b50 | `the_objects_over_a_range_are_found_through_every_view_of_its_pages` |
| M9 | Title GPU stores into title memory through buffer views / by address over a copy | the translator's writer sets (`stores`, 9135e19), stores.rs `note` per op (skipped when the binding did not change) | ranges told to the derived registry at the op's Execute (`Writer::Title`); unknown sets (older translations, malformed) counted, never refusing the pipeline | **complete**; root stores the translator leaves unbounded are counted (none in the cohort; `Resources::buffer_at` routed if one appears) | C9.5; translator 9135e19 | 3563fba, 04c3fe3, 660d5bc, 244c027 | stores tests (translator's exact output, numeric form, one read per binding); `a_v15_meta_without_writer_sets_is_a_translation` |
| M10 | Imported host memory bound into the sparse title window | umem `queue_bind` | as before | **violates** VUID-02731: the driver advertises host-allocation import for no sparse buffer (measured) | external buffer properties query, RX 7800 XT | startup fact logged (6d60969); lead's study b995dabe | — |
| M11 | 16 GiB window buffers | umem `window` | as before | **violates** VUID-06409 (maxBufferSize 2 GiB) | vk-poc 2026-12-04, VVL | logged (6d60969); lead's study | — |
| M12 | Budget: allocations at the card's limit (RT, textures, put-off textures); the console frees a texture's memory when nothing names it | `Gpu::buffer_within`, `Renderer::room`, `keep_room`, `retry_put_off` | room made by **emptying whole blocks** (`Images::drain_plan`): every image of the cheapest blocks whose images are all refillable (from title memory, never GPU-written) and named by nothing (texture objects: no descriptor shows them; placed textures: not in the latest census of every live view heap, and no record since its start: a timeline floor, C4); retired behind the submission being built; refillable and GPU-written images never share a block; a put-off texture's room let go at the next submission, one still put off once the GPU passed it is a rule-32 line (`put_off_stuck`) | **complete** (was **violates** fidelity: xr93/xr94 let 27,668 / 29,180 placed textures go after 60 Presents unnamed, one range at a time in blocks that stayed: no room ever came back (26/26 asks refused), and 9,260 slots that still showed them read null) | C4, C11 L2; xr93/xr94 counters (session 6) | session 6 | `the_reclaimer_empties_whole_blocks`, `a_texture_put_off_is_counted_once_and_said_aloud_when_it_stays`, `the_fullest_block_takes_a_range`; GPU: a gameplay run (R4) |
| M13 | ResourceMinLODClamp | `view_key` | `VkImageViewMinLodCreateInfoEXT`, null view past the last level | **complete** (was ignored) | vkback slotwrite.rs | 91ead9e | `a_shader_views_min_lod_clamp_is_applied` |
| M14 | Storage views of sRGB textures; stencil SRV formats | `view_key` | linear twin format; stencil aspect, green | **complete** | vkback uav.rs, viewdesc | 91ead9e | images tests |
| M15 | Image end with inline descriptors still naming it | `Images::completed` | the slots made null leave the view cache | **complete** (was: stale_inline 28, a later lookup got a null slot) | xr76 | 91ead9e | `an_inline_view_whose_image_ended_is_made_again` |
| M16 | Image and view lifetimes by timeline (C4) | images retire queue (TwoStep), arena, retire.rs | destroyed after the last submission that may read them and no descriptor shows them | complete (reviewed) | resource-lifetime.md | — | images, views tests |
| M17 | Remaps under copies and GPU-written textures (C5) | derived `Cause::Mapping` | registered again, filled from the new pages, `gpu_ahead` and page marks dropped | complete | C5 | 92f9cc7, 420827c | derived tests |
| M18 | CPU reads of title memory a GPU-written texture covers | the fault handler (xuma-gpu-vk watch/readguard.rs) | while a copy is ahead, every view of its pages has no CPU access (armed by the renderer at each GPU write, `back_read_guard` -> `umem::pagesync::read_guard`); the first read faults, `SYNC` "read" writes the copies back (by bytes), the block gets its protection back; a store or a writer of ours is synchronised and disarms. Every read fault of the title's is decided under the arming lock (armed: synchronised, then run again, an arming made meanwhile faulting it again; disarmed by another reader: run again); every protection the store guards set goes through `set_protection` under that lock (on an armed block it is recorded, never put on it) | **complete** (was: missing; then the xr85 crash: two job threads reading one GPU-written buffer, a read answered "not ours" when the renderer armed the block again during its synchronisation, and the guards could put back a "no access" they found after a reader disarmed) | E2 (one identity, plain CPU reads after the fence); C3, C8.7; xr85 err.log (fault on a committed no-access page of a title view, its arming the only no-access protection of title memory in that run) | ca66858, this commit | readguard tests: plain read, atomic and plain read-modify-write, scalar and 32-byte reads across two armed blocks, another thread, eight threads; a block armed again during a read's synchronisation (the xr85 path); guards, arming and two readers at once for 1.5 s (crashed before the fix) |
| M19 | Block slack of image memory | images.rs `Blocks` | 256 MiB blocks; the fullest block that fits takes each range (the emptier ones drain); two classes (refillable, GPU-written) never mixed; the reclaimer empties whole blocks (M12); an empty block goes back to the device but the last of its type and class; every range counted where it is taken (74e4166) | **complete** in code (xr93: 34 blocks = 8,704 MB of 12,207 MB of copies, 3.1-6.6 GB in them; xr94: 33 blocks, 8,448 of 11,960 MB) | xr93/xr94 budget lines | 74e4166, session 6 | `the_blocks_count_every_range_taken`, `the_fullest_block_takes_a_range`; GPU: R4 census `blocks`, `block_fill` |
| M20 | Transient targets over shared pool pages (page-mapping batches, E3) | images.rs `pool_place`, cardpool.rs | colour and D16 targets keyed by the **ordered list of physical pages** their title range shows (the ledger's backing of each 64 KiB: pool, chunk or section page; a hash map of the exact list): the same list binds plain at offset 0 of the allocation made for it (bytes in page order: the same target made again, another format over the same pages, alias exactly as on the console); a new list gets its own allocation (the list's bytes or what the image needs), pages met in another list counted (`pool.overlap`); a holder that shows other pages now (remap), too small, another type: another allocation for the list, counted (`beside_*`); each holder a ticket of its own (an id made again no longer frees its successor's memory); a write into a shared allocation supersedes the other holders' `gpu_ahead` (`superseded_by_sharer`); D32/D32S8 dedicated, counted with `depth_over_pool` | **complete in code; census on the next run** (was: intervals of one increasing run of pool pages; xr85: `pooled (0, 0)`, `pool_not_run` 766, `pool_too_big` 5, the title's free list gives pages in any order) | E3; xr-target-probe 574bf3a, 72f306e, 0b79de5; xr85 ImageStats | 4c84198, 72f306e, 0b79de5, 81c6652, 1b18789, this commit | cardpool tests: same ordered pages share, another order does not (overlap counted), too small / other type / moved holder beside, last holder frees, an id made again keeps its memory, co-holders |
| M21 | Allocations at the card's limit (images, sparse levels) | images.rs `make_from`, `sparse_alloc` | never past the limit, never a CPU wait: blocks, memory the GPU passed, block ranges of ended images behind submitted work (first use ordered by an ALL_COMMANDS barrier, one queue), a new block within the limit, else put off and made at a later submission | **complete** (was: overrun accepted, 0f8eb21) | C4, C11 | 5709eef, cd74d53 | **GPU: xr-image-probe 20 ok (cd74d53)**; retire `the_items_behind_a_value_are_reached_in_place` |
| M22 | Process end with calls inside the bridge | xuma-gpu-vk `bridge::close` | `vkback_bridge::ending()`: events refused, CPU-sync and remap waiters released, fence waiters woken; the two unbounded waits in 100 ms steps | **complete** (was: exit 139, xr81) | xr81 | e6018de | vkback-bridge `tests/ending.rs` |
| M23 | xr80 vertex record (mesh 244ca58c, root view 3): head zero, tail written | page history, umem `pagewatch`, the probe's watched draws | diagnostic: the page's history since startup, its bytes every 50 ms, the title GPU stores on it, CPU vs GPU reads (integration agent) | **open**: the ISA of 244ca58c has no store (the writer is another program or none); xr81/xr82 invalid (0 pipelines, the parse regression fixed in 244c027); xr84 decides | Scarlett ISA of 244ca58c; xr80 probe-2285 | 74c8698, cd74d53, aba72c3 | pagewatch test |
| M24 | A view of a colour image in a format outside its typeless family (xr85: E5B9G9R9 sample views of R32-family images, `refused_view` 250) | images.rs `view_formats` (2679ed7: mutable images list their API cast family, for colour compression) | refused aloud (rule 32), the view not made: a picture defect | **incomplete**: the API's contract is wider than the typeless family: resources may be created with an explicit castable-format list (same bits per element), and a raw descriptor over title memory has no cast restriction on the console. Native form: the image's format list = its family + the castable list given at its creation (decoded today only for committed resources and discarded: `frame::decode` `_castable_list`); for textures made from raw placed records, the formats of its texel size. Costs the colour-compression gain only where the title casts | console API (castable formats on placed and committed creation; `CastingFullyTypedFormatSupported`); xr85 rule 32 lines | — | — |

## Counts

complete 18 (M1-M7, M9, M12-M19, M21, M22), incomplete 3 (M8, M20, M24), open 1 (M23, the xr80
defect: diagnostic run xr84), violates 2 (M10, M11; under the lead's study).

## Console evidence (2026-12-12, second session)

The platform references, in our words. Raw notes (disassembly, decompiler output) stay outside
the repository.

### E1. Unordered views of a depth-stencil texture's planes (M1)

* **API contract.** The console's format list has three formats past the PC's for 16-bit depth
  with stencil: 118 is the depth-stencil format (16-bit unorm depth, 8-bit uint stencil), 119 reads
  its depth plane as a 16-bit unorm red channel (the stencil bits typeless), 120 reads its stencil
  plane as an 8-bit uint **green** channel (the depth bits typeless). The 2D unordered view
  description carries a plane index besides the mip level, so a view names one plane of a
  multi-plane resource.
* **ISA.** A title compute program of the shader store (container hash
  `19b17027...`) loads four descriptors from one table at 32-byte steps (offsets 0x00, 0x20, 0x40,
  0x60): it reads the first with a full image load (the depth plane), the second with
  `image_load ... dmask:0x2` (only the green channel: the stencil plane viewed as format 120), and
  writes them, each replicated over four lanes, with two `image_store` to the third and fourth
  descriptors at the same coordinates. A depth-stencil texture is written plane by plane through
  two unordered views; no attachment write is involved. The data's format is not in the
  instruction (the store always carries four lanes; the descriptor's format decides), so which
  view is R16 and which R8 comes from the descriptors: the title's view records of runs xr77
  (probe traces: `srv fmt 119 dim 4` and `srv fmt 120 dim 4` read by the lighting draws) and the
  unordered views of formats 119/120 the twin path made (xr79: 315 twins).
* **Consequence for us.** Vulkan has no storage view of a depth image; the colour twin per plane
  (M1, `twin.rs`) is the derived resource this hardware difference needs, kept equal to the plane
  at the title's barriers. The 32-byte descriptor step is also the one `stores.rs` walks (M9).

### E2. A CPU store into memory a GPU target covers (C8.7, SYNC; M3, M18)

* **Memory model.** The console's memory functions place pages by bandwidth class only (standard
  or GPU-optimal); CPU and GPU access are page protections of a view (CPU read/write, graphics
  read-only/read-write/no-access, coherent, uncached). One physical page can have a CPU view and
  a GPU view at once. There is no copy and no runtime call between a CPU store and the bytes the
  GPU reads: the title's CPU stores are plain stores into its views (title-1021: the pool
  processor described in E3 maps the same pages into a CPU read-write view and into the GPU
  range).
* **Ordering.** The GPU's writes reach memory at the title's queue signals with their flush
  flags (colour block data and metadata, depth block data and metadata, texture L2 write-back);
  a CPU reader waits on the fence.
* **Consequence for us.** The console has one copy of a byte; our GPU-written textures are a
  second one (the Vulkan image). C8.7's "the image is the authority while it is ahead" and the
  SYNC write-back before a CPU store reproduce the console's single identity: the store lands over
  what the GPU wrote, as on the console. The rule exists because of our copy, not as a console
  rule; M20 removes the copy where the pages are GPU-only (then no SYNC is owed), and M18's read
  guards cover the CPU's reads of the shared ones.

### E3. Transient targets over shared physical pages (M20, M8)

* **Title, Ghidra (title-1021, read-only).** The title keeps one pool of 64 KiB physical pages,
  allocated GPU-optimal. It maps them at once into (a) a read-write CPU view and (b) a GPU-mapped
  pool range the queue reads its page indices from. Its render targets live in a reserved GPU
  range whose CPU protection is none. A page-mapping processor takes runs of commands (six kinds:
  map from the free list with or without a mapping record, unmap returning pages to the free
  list, ...); the free list is a packed list of 21-bit pool indices. For each batch it updates the
  CPU view with one scatter mapping, then hands the GPU-range changes to the queue's
  **batched page-mapping copy** (destination GPU address; ranges of pool pages: incrementing,
  constant, null, skip; flags, among them "no hazard").
* **API contract.** That queue call is ordered on the queue like work: a mapping takes effect
  between the work submitted before and after it. Nothing in it initialises the pages: a target
  mapped over pages another target wrote shows those bytes. The API's rules for placed or aliased
  render targets and depth apply: before its first use the title discards it (discard call, or
  a barrier from the undefined layout with the discard flag), clears it or overwrites it whole.
  xr79 counted 2,061 discards and no aliasing barrier.
* **Consequence for M20.** The console's model of its transient targets *is* page-granular
  binding of shared pool pages, ordered on the queue. The native form is the same: images bound
  page by page (opaque sparse binds, aliased) onto the card pages of those pool pages, rebound in
  queue order when the title's mapping batch changes them; no copy, no fill on a remap (the
  content after a remap is what the title leaves undefined until its discard or clear). Caveat
  for the shared interface (below): the pool's pages also have a CPU view, so they are not
  "GPU-only" by their physical page, only by the targets' virtual range.

## Shared interface: card pages of physical pages (M20 with the umem placement work)

To b995dabe, through the integrator. Goal: one card page per physical page, whoever binds it;
no duplicated VRAM; C1 (one identity), C2 (addressing), aliases and remaps without copies or
indirections.

1. **Who allocates.** umem owns card memory for title pages: `Memory::card_page(page) ->
   CardPage { memory, offset }` keyed by the ledger's physical page (number + birth). For a page
   umem places in VRAM (GPU-only title memory, b995dabe) it is that page's own backing, made when
   the page is made. For a page that lives in imported host memory (CPU/GPU shared) and that a
   GPU-written image needs on the card, umem makes a **derived card page** on the first request
   and keeps it in the same table (one per physical page, whoever asks; a ledger-owned derived
   resource). The renderer never allocates target memory itself any more.
2. **How images bind.** The renderer resolves an image's title range to physical pages at its
   position (`in_place_pages` / `backings_at_position`), takes a hold per page
   (`card_hold(pages, holder) -> Vec<CardPage>`), and binds them with `bind_image_pages`
   (opaque sparse, SPARSE_ALIASED), queued with the window binds so the ordering of binds and
   submissions is umem's one order. Every image over the same physical page gets the same card
   page: the console's aliasing, natively.
3. **Remaps.** A remap is a ledger transition (C0/C5). umem's queue-ordered mapping (the title's
   batched page-mapping copy) and the derived registry tell the renderer which of an image's
   pages changed (`Cause::Mapping` with the pages); the renderer rebinds only those 64 KiB
   ranges (`bind_image_pages` with image offsets), takes holds on the new pages and releases the
   old. No new image, no copy, no fill (E3). Pages that became null are bound to nothing
   (sparse residency of the console's null pages).
4. **Content and coherence.** A card page that *is* the title page (VRAM placement): the image is
   the title memory; nothing to write back; a title access of those bytes through another shape
   (a placed view of another description, a buffer view) reads the driver's layout, so such an
   access gets a derived conversion at its consumer (C9.2; M4's path reversed), never a write-back
   into the same page. A derived card page (host-backed shared page): the image is ahead of the
   host page while the GPU writes it (C8.7); SYNC write-backs (M3/item 5) and the read guards
   (M18) keep the CPU view right.
5. **Retirement.** Holds are released by timeline value (C4): a card page goes when its last
   holder released it and the GPU passed the last submission that read it. A VRAM title page is
   freed by umem only after the ledger's Freed transition reached every holder (the renderer
   unbinds or rebinds first). A derived card page is freed when its last hold goes or its host
   page leaves the ledger.
6. **Budget.** Card pages are charged once, to the page (title account for VRAM title pages,
   derived account for derived card pages); images over them charge nothing.

## Hooks outside my files (listed in the commits)

front.rs (`Catalog::twin`, one call per barrier arm), renderer.rs (Tables twins, room stats,
`keep_room`, `copy_noted`, `forget_slots`), review.rs (`cpu_sync` answer, counters),
entries.rs (null view), views.rs (`forget_slots`), placed.rs (`superseded_by_levels`,
`placed_evict_idle`), vkback-bridge (cpusync timeline), render Cargo.toml (xuma-liveproto).

## xr79 (census on a7951b9, loading screens only, 150 s): what holds the card

| Class | Count | Bytes |
|---|---|---|
| shared texture copies (blocks) | 16,049 | 1.29 GB in 5 blocks |
| own render targets | 433 | 2.61 GB |
| own depth | 352 | 0.76 GB |
| depth twins (with their buffers, before c796a25) | 315 | 0.66 GB |

Census: GPU->GPU 59,655 overlaps, all partial, none of the same shape, through page aliases (raw
addresses far apart); GPU->copy 64,884 (56,745 partial); no aliasing barrier, 2,061 discards;
516 remaps under GPU-written textures. Almost all from one 3840x2160 target whose pages the
title gives to its other transient targets through mappings.

Consequences:
* The streamed-levels duplicates are not what fills the card at loading (superseded 0, placed
  1.29 GB in all). M7 keeps its design (one sparse resident image, levels bound and filled as they
  become resident; umem level binds b646633) but comes after M20.
* Twins: c796a25 drops their buffers (maintenance8), about half of the 0.66 GB.
* **M20, next: card memory of GPU-written textures keyed by the title's physical pages.** On the
  console the transient targets are the same memory. Natively: a GPU-written image is bound page
  by page (opaque sparse binds, `Memory::bind_image_pages`) onto card pages keyed by the ledger's
  physical identity of the title page each 64 KiB stands for (`Backing`), shared by every image
  over the same pages; a remap rebinds the pages that changed (no new image), the old card pages
  retire behind the readers (C4). Memory: the union of the targets' physical pages instead of
  one allocation each (2.6 GB of own targets for a few hundred MB of distinct pages in xr79).
  Open before it becomes the default: whether sparse-bound targets keep the driver's colour and
  depth compression (to measure with a probe drawing into a sparse-bound and a plain target,
  GPU time by timestamps).

### Agreed split with the umem conformance work (b995dabe), 2026-12-12

* One physical page, one card page: a title page umem backs with native VRAM is its own card
  page; M20 binds images onto that `(memory, offset)` (`memory_of`, with the page's kind,
  native or host import; `is_native_vram` as a shortcut).
* "GPU-only" is a fact of the **physical page** (every view in the ledger), not of a virtual
  range: E3's pool pages have a CPU read-write view besides the targets' GPU range.
* One table of card pages standing for host pages: umem's (cardcopy generalised to
  `card_page(physical page)`); the renderer holds and releases them by timeline value and never
  allocates target memory itself; no card copy of a native VRAM page (guard at its call site).
* A native page bound to an image holds the driver's layout: a title access through another
  shape gets a derived conversion at its consumer, never a write-back into the same page.
* Budget: native VRAM chunks in umem's VRAM kind; derived card pages in a `Card` account of
  budget.rs, charged when umem makes them; images over them charge nothing; one heap.

## State at the end of session 3 (2026-12-12): what the next session continues

* **M23, the xr80 vertex record (priority).** Evidence: the Scarlett ISA of mesh 244ca58c has no
  store and no atomic, so the record's head (+0..+0x60, zero) comes from another writer or none;
  its tail is written. xr81 and xr82 are invalid: they made no pipeline, because every v15 meta
  carries `stores` as a number and the M9 parser refused it (fixed in 244c027; 660d5bc came after
  0b79de5). xr82 watched xr80's addresses, which differ from run to run. Next: the integration
  agent's probe calls `umem::pagewatch::request(range.0)` for each named range of a watched draw
  (one line). Then run xr84 with `XUMA_PAGE_HISTORY=1 XUMA_PROBE_SHADERS=244ca58c`, after
  xr-pipe-probe passes on the store. Reading: bytes changing gives a writer and its time; a "title
  GPU store covers" line gives our GPU's writer; CPU and GPU reads differing gives a C1 split
  (ours). vkback only if all three are empty.
* **M20:** done in code; a game run's census confirms the bytes (pooled against own target
  bytes, `pool_*`, `depth_dedicated`, `depth_over_pool`).
* **M7:** wired; the sampling cost of sparse sampled textures is to be measured (the integrator
  offered a probe form).
* **M8, M19:** need a run's census.

## M9: what the translator gives (C9.5 writer sets), for agent 9895ae30

One new key in each translation's meta, `"stores"`, present for every translation from the
contract version that adds it (absent: the program's stores are unknown, counted by the renderer):

```
"stores": {
  "roots":  [[slot, lo, hi], ...],
  "tables": [[slot, from, to], ...],
  "address": false
}
```

* `roots`: each root unordered view (root slot as in `root_uavs` and the `user_data` rows) the
  program stores or atomically writes through; `lo`/`hi` the byte offsets from the root address
  that bound every such access when the translator proves them (both `null` otherwise).
* `tables`: each descriptor table (its root slot) whose descriptors the program stores through
  with **buffer** unordered access (typed, raw, structured; atomics included), as the bytes of
  the table `[from, to)` its descriptor loads cover (32 bytes per descriptor; the `s_load`
  offsets); `to` `null` when the index is computed at run time and not bounded. Texture
  unordered views are left out (they store into images, not title memory through this path).
* `address`: true when the program stores through an address it computes or loads (a
  `global_store`/`flat_store`/`buffer_store` whose V# it builds itself), i.e. anywhere.
* A program with no store: `{"roots": [], "tables": [], "address": false}`.
* Loads are not listed. The renderer side (stores.rs) is in place and tested.

## M20 without sparse binds (lead, after xr-target-probe 574bf3a)

Measured (target-574.log): sparse-bound depth loses its depth metadata (D32: pass x3.2, reject
x4, clear x15); sparse colour costs up to x2 on RGBA16F. Targets are never sparse-bound.

**Design: a card pool that mirrors the title's page pool.** E3: the title's transient targets
live in a GPU range whose pages its page-mapping processor takes from one pool by **pool page
index**, and the queue's batched page-mapping copy maps them as ranges of *incrementing* pool
indices (or constant, null, skip). So:

* card memory for the pool is kept by pool page index: one `VkDeviceMemory` slab per 256 MiB of
  the pool, made on first use, card byte = pool index x 64 KiB (derived card memory of the
  pool's host pages, `Card` account, held and retired by timeline);
* a GPU-written target whose title range maps **one incrementing run** of pool pages is a plain
  image bound at that run's offset in its slab (`vkBindImageMemory`, no sparse); every target over
  the same pool pages binds the same bytes: that is the console's aliasing. **Different shapes
  over the same pages map by pool index, not by address**: a target at A over pool pages
  [i, i+n) and one at B over [j, j+m) share exactly the bytes of [max(i,j), min(i+n, j+m)) at the
  same card offsets, whatever their descriptions (the 59,655 partial overlaps of xr79 are such
  intersections). Content across aliases is undefined, as the title's discard says; each target
  starts from UNDEFINED at its first use after another alias wrote (its discard or clear);
* a remap (the batched page-mapping copy) that keeps a target on one run moves its binding with
  it (a new image at the new offset, no copy: the content is undefined until the title's discard);
* a target whose pages are not one incrementing run (a fragmented free list), or whose run
  crosses a slab: its own memory as today, counted (`targets_unpooled`), so the census says how
  often the plain form cannot be used;
* the CPU side of the pool pages: write-backs and read guards as for every derived card page
  (M3, M18, item 5).

Proof before the default: `xr-target-probe` form `aliased listed` (a target sharing one allocation
with an image of another format written before each round, taken from UNDEFINED) must time as
`plain listed` (metadata kept with aliasing), then the census of runs on a gameplay run.

## Session 5 (2026-12-12): VRAM back inside the budget

* **M20 keyed by the ordered page list (a8d62a5).** xr90's `pool_not_run_why` [unaligned 0,
  chunk 573, section 0, unknown 278, pool 2-8 runs 0, more 1]: targets are almost never on pool
  pages; they lie over umem chunk pages (title allocations' own memory) or over pages the ledger
  does not know when the target is made (pages the title maps afterwards, E3). The list key
  covers every physical kind; identical lists share, partial overlaps keep their own memory,
  counted (`pool.overlap`).
* **M19 gauge (74e4166).** Sparse levels and mip tails were never added to `block_bytes_used`:
  the "slack" read from xr85/xr90 is not known yet. The blocks now count every range.
* **Census (26bb02d)** for the next run: `pool_kind`, `in_place_possible` (the card bytes binding
  targets at the title's own device-local pages would save), `pool_not_keyed` with bytes.
* **What the census decides:**
  * `in_place_possible` large: targets bound in place on native VRAM title pages (`Memory::in_place`), with C9.2
    conversions for every other consumer of those bytes and no write-back into the same page
    (agreed split item 4);
  * `pool_not_keyed[1]` large: GPU-written textures whose pages are unknown at creation made when
    first named, at the position their pages are mapped (renderer.rs `texture_made` and
    targets.rs attachments: commands domain, through the integrator);
  * `block_fill` mostly low with `block_largest_free` small: placement by size class.

## Session 6 (2026-12-13): put-off textures and a reclaimer that gave no room (xr93, xr94)

**Symptom.** xr93's fast montage: black characters, untextured grey buildings. xr94 (d5be2fb):
`put_off 13707, put_off_made 467`, `stale_descriptors 9260` (inline 9248), RT room 26/26
refused, staging refused past the limit.

**What holds the card (texture copies 12,207 MB in xr93, 11,960 MB in xr94), exactly:**

| | xr93 | xr94 |
|---|---|---|
| shared blocks (256 MiB each) | 34 = 8,704 MB | 33 = 8,448 MB |
| of them taken by dense images (`block_bytes_used`, without sparse levels: the run predates 74e4166) | 3,078 MB | 3,234 MB |
| streamed textures' sparse levels (in blocks, not in the gauge) | <= 2,649 MB | <= 2,718 MB |
| own colour targets | 2,460 MB (439) | 2,469 MB (440) |
| own depth | 729 MB (352) | 729 MB (352) |
| depth twins | 315 MB | 315 MB |
| sum | 12,208 MB | 11,961 MB |

The blocks grew from 5 to 34 during loading (6.6 GB taken at the peak) and never went back: a
block returns only when empty, and first fit left a few ranges in each. 2.7-5.6 GB of the budget
was free space inside blocks, room for textures only; targets, RT and staging were refused.
Pooled targets (M20) were 0: these runs predate a8d62a5.

**Why nothing came back.** The reclaimer did let go: `evicted_for_room` 27,668 / 29,180 placed
textures (chosen by a count of Presents unnamed), and `copies_evicted` 0 (texture objects were all
shown). Each was one range in a block that stayed: the budget saw no room, so the next Present let
more go. Those textures were made and filled again when named (82.9 GB filled in 284 s in xr94,
staging full 4,285 times) and, chosen by frame count while census records still named them,
9,260 slots read null meanwhile: the black and flat surfaces. `put_off` counted every retry (13,707
attempts, not textures).

**Fix (session 6).**
* The reclaimer empties whole blocks (`Images::drain_plan`, room.rs `let_go`): of the blocks whose
  images may all go, the cheapest to make again first, until the room asked is planned; blocks
  that hold only ended images count as draining already. One plan in flight at a time (until the
  GPU passed the submission it let go behind), timed (`drain_us`).
* What may go is decided by the timeline (C4), never by frames: an image is stamped with the value
  of the last submission that named it (`Images::touch`: made, view written, placed record
  recorded or found by the census). The census thread reads the value being built when it begins
  (census.rs); a placed texture may go when stamped at or below that floor: no live view heap
  named it at the census and no record since. Texture objects' copies go when no descriptor shows
  them (unchanged, kept as slots change).
* Allocation: the fullest block that fits; refillable images and GPU-written ones in separate
  blocks, so a block of refillable images can always be emptied.
* Put-off textures: counted once (`put_off`), attempts apart (`put_off_tries`), `put_off_now`;
  their room is let go at the next submission (`take_room_wanted`, copies.rs `retry_put_off`);
  one still put off once the GPU passed the submission after its own is a rule-32 line, counted
  (`put_off_stuck`).
* Removed: the Present-count VRAM pressure in placed.rs (`placed_evict_idle`, the VRAM half of
  `placed_pressure`, `free_in_blocks`): it added free block space to the room, so it never saw
  the pressure the budget saw.

**Hooks outside my files:** renderer.rs (`submitted_now` at the two submits), placed.rs
(`Placed::has`, `placed_evict`, three `images.touch` calls; the VRAM half of `placed_pressure`
removed), census.rs (the floor: the value being built when a census begins).

**For the integrator (other domains):** a texture made and named but whose fill is put off
(`staging_full`/`later`) is read before its fill: the lists should not sample an image before its
first fill (fill.rs, streaming). `ended_contested` 47,212 in xr94 (placed.rs, descriptors).

**What R4 reads:** `put_off`, `put_off_now`, `put_off_stuck` (0 expected), `drained_*`,
`drain_pinned`, `drain_named`, room `drains`, `drain_us`, `drains_pending`, `blocks` and
`block_fill`, `stale_descriptors` (near 0), fills' bytes, and frame-time stalls against drains.
