# XUMA contracts between components

One definition per contract, owned by one component, used by every other one; each contract has a
check (a test or a run-time refusal) so that a mismatch is found without running the game. Status
as of 2026-12-05 (audit, [AUDIT-2026-12-05.md](AUDIT-2026-12-05.md); target [ARCHITECTURE.md](ARCHITECTURE.md)). "Gap" = a known violation, with the
pass that removes it.

**Audit 2026-12-05 ([memory-architecture-study.md](memory-architecture-study.md) 2.8):** C1, C3 and C4
are not guaranteed by the code; C5 is incorrect as written (it delegates the guarantee to the
title); C2 and C6 are incomplete; the page-state contract was missing (now C0). The memory
redesign M0-M5 (PLAN.md) rewrites C1, C3-C6 around C0; their texts below stay until each stage
lands.

## C0. Page state (the memory authority) — lead 2026-12-05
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
* **Check**: synthetic tests T1-T13 (memory-architecture-study.md 6.1); in STRICT: owner check of
  every GPU write at completion, poison binding of unbound pages, ledger vs OS comparison.
* **Gaps (today)**: no such ledger: page identity is kept in eight tables under five namespaces,
  without state or owner (study 2.1); M0-M5 builds it.
* **Publication (2026-12-07, [ledger-publication-audit.md](ledger-publication-audit.md))**. What a
  title address shows is published in the ledger by **umem**, in the critical section (its state
  lock) that changes its mapping book, for committed memory and for the title's pool pages
  (`Memory::pool_title_pages`; umem `publish.rs`): no thread sees a page in the book that the
  ledger does not show, or the reverse. The one declared exception: a part of a view the host
  takes away whole to cut it and maps again at once (`Memory::title_keeps`; not in process, where
  umem unviews the cut alone). Each fact of the ledger has one writer: the pages (`allocate`,
  `free`): xmem; what an address shows: umem; the extents: xmem, over published pages
  (`record_extent` refuses otherwise). An owner that makes an object *of* the pages (an image in
  place) asks `Memory::in_place`, which holds the derived registry's lock, the state lock and the
  ledger's (in that order) and answers for the owner's position; the lock-free lookup answers
  where an address is on the GPU, never which page it is.
  **Owner**: umem (`publish.rs`, `inplace.rs`). **Check**: run-time: `C0: umem's book maps title
  memory whose pages the ledger does not show` (`in_place`), `C0: the page ledger refused a title
  view umem mapped`, `C0: the page ledger disagrees with xmem's tables` (an extent over a page not
  shown), the C0 check of each report window (the book's page is the ledger's, nothing in
  transit, no extent over a hidden page). Tests: boxon-hle `ledger_publication.rs`
  (`a_consumer_never_sees_umems_book_apart_from_the_ledger`: the observation is made at umem's
  publication step, `umem::observe_publications`; it fails on the order before),
  `the_kept_parts_of_a_split_view_never_leave_the_books`; umem `publication.rs`.

## C1. Physical identity of title memory
* **Contract**: every title page has exactly one physical identity (a umem pool page); every view
  of it (CPU address, GPU window address, image bound in place, descriptor, derived structure)
  reads and writes that page. No permanent copy holds the page's content.
* **Owner**: `umem` (`maps`, `Lookup`). Consumers: xmem (title calls), vkback (views, images), RT.
* **Check**: umem unit tests; run-time stray-write detector.
* **Gaps**: identity also kept by xmem `PHYSICAL`/`PAGES`/`SHOWN`, gpu-vk range tables, a Windows
  section per allocation (D/G); texture arena copies, depth twins, re-tiling copies (C).
* **Driver facts (E3 S1, `vk-linprobe`, RX 7800 XT, 2026-12-07; output
  `runs/2026-12-07-vk-linprobe.txt`)**. What a page can be read through in place, besides buffers:
  * Images with LINEAR tiling of uncompressed colour formats are sampled, stored to (unordered
    access; not the sRGB formats, reached through a mutable-format view) and rendered to (colour
    attachment, blending), 2D up to 16384x16384 with 15 levels and 8192 layers, 3D up to 8192
    slices.
  * Their layout is the console's linear layout, byte for byte, in every shape probed: one level,
    full mip chains (smallest level first, the largest last), array layers (each layer its whole
    chain), odd sizes (513x257), 64 KB-row targets (1920x1080 RGBA16F, 11 levels), 3D with and
    without levels (each depth slice its whole chain): offsets, row pitches (256-byte rows), depth
    pitches and total sizes agree (9 of 9 shapes). Both are addrlib's linear mode.
  * Block-compressed formats (BC1-BC7) with LINEAR tiling are transfer-only (not sampled): a linear
    block-compressed console texture needs a copy. Depth formats have no LINEAR form.
  * Swizzled and XOR console modes cannot be read in place (the optimal layout is opaque).
  Consequence: every linear, uncompressed, non-depth console texture or target can be an image
  bound over its own pages (E3 S5); a copy of one is a C1 gap, not a constraint.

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
* **Owner**: vkback timeline (`serial`, `reader_reserve`), umem `bury`/`reap`, hwrt `graves`;
  descriptor slots: vkback `slotstore.rs` (remediation step 4, 2026-12-06).
* **Descriptor slots** (step 4, audit P1-10): a slot write takes effect at a queue position. The
  CPU side writes the slot store; each submission begins with its slot update, which writes the
  changed blocks into the device's buffers. A batch in flight reads the slot as it was when the
  batch was submitted, the next submission the new descriptor, with no null in between; the
  device's descriptor buffers, sampler buffer and stride table are never written under work in
  flight (docs/xuma/step4-slots-budget.md).
* **Check**: descriptor slots: `memory_contracts` `c4_a_batch_in_flight_reads_the_slot_it_was_recorded_with`,
  `c4_a_slot_shows_an_image_made_while_a_batch_is_in_flight_without_a_null_frame`,
  `c4_a_large_slot_update_reaches_every_slot_at_its_submission` (a list op samples the slot on the
  GPU). To add: reuse-with-work-in-flight for umem pieces (free + reallocate while a submission
  that reads it is pending; the pending read must see the old content).
* **Rows** (pass B v2, `VKB_SLOT_EXPAND=1`; vkback `expand.rs`, `slotstore/rows.rs`; pass-b.md): a
  view-table entry's host descriptors are a row, written by the ordinary slot write; title slots
  holding the entry's record are expanded from it on the card by the slot update. The slot side
  owns the store, the expansion, the routing, naming and eviction by row, and what a slot holds
  or reads null. The texture lifecycle owns readiness: one place says whether an entry's image
  can be shown at a stream position (today the slot write of the row and its retry), and an
  invalidation reaches the slots only by a write of the row (the store marks it changed, the
  sweep expands or nulls its slots at that place of the queue). No path nulls or holds an
  expanded slot by itself. Slots of an entry the title freed keep its view until the title
  writes them (the console's heap keeps the record's bytes); the slot side holds the image
  shown until the last of them was written. An image a row shows is named while a slot is expanded from the row.
  With the texture lifecycle (C11, branch `xuma/streaming`), agreed 2026-12-09:
  * a row is written only from a `Ready` answer and keeps `(image, epoch)`; the incarnation is
    the same fact (a row made for incarnation `n` is not expanded for `n + 1`: its image or
    epoch differs). No stream position is needed on `Ready`: a row is written at the renderer's
    stream position and reaches the device at a slot scope (C9.4);
  * `slots_release(id, how)` is the slot side's function. Over rows its body is the ordinary
    null of each index that shows `id`, a row's included, addressed by `slot_addr` (a row by
    its virtual slot): the store marks the row changed and the sweep nulls its slots at that
    place of the queue. `Reread` also uncaches the address and asks for its retry, which
    writes a row again through its making; `Await` does not. A row no slot uses (it names and
    shows nothing) needs no release: it is checked against `(image, epoch)` before any use;
  * `named(id)`: a slot the renderer wrote shows `id`, or a slot is expanded from a row that
    shows it (the row's slot count is not zero);
  * retirement: C11.5. A row shows its image (the shown count) while a slot is expanded from
    it or until the present after its last slot went.
  Lifetime rules the slot side relies on and keeps (2026-12-09, after the crashes of vk310-vk315;
  to hold with C11's lifetime rules of the texture side):
  * **S1. Nothing is stamped with a serial it does not have yet.** Whatever a submission reads
    (an update's staging and command buffer, an image a slot or row shows, an exact home) is
    owned by the submission that records it, and is let go by that submission's serial. A serial
    expected in advance (`serial + 1`) is not a lifetime: a setup flush in the middle of an
    Execute takes it and completes first. The store's staging is open from its gather to
    `Store::record` and belongs to the serial recorded there. The owner of the rule is
    vkback `lifetime.rs` (`hold_serial`: the open submission while lists are recorded and not
    submitted, sealed by `seal_submission`); images, exact homes and what else the slot side
    lets go are retired through it, and an image only once shown nowhere. The store's staging
    is the same rule kept by the store itself (it is recorded on the submission thread).
  * **S2. One order for a slot's content.** Slot content reaches the device in the order it was
    written: a submission made while an Execute's slot scopes wait for the Execute's submission
    (a setup flush) carries no slot update; a slot's and a row's records and writes travel in
    one stream.
  * **S3. A row shows its image while a slot is expanded from it,** and until a present after
    the card answered that none is (the rows' slot counts are the card's; the renderer's
    question is a job in its stream, answered by an update gathered behind every record sent
    before it and read when that update's submission completed; an answer older than a record
    sent for the row is dropped). An image is evicted only when no slot and no row shows it; a row that
    shows nothing is never expanded from without the check of `(image, epoch)`.
  * **S4. A slot of a freed entry shows the freed view until the title writes it;** the image
    is shown by a holder of the slot side until the card answers, to a question asked after
    the free, that no slot shows a freed view of the entry.
  * **S5. Read-only views only on the card.** A view a program can store through keeps the
    renderer's slot write: who writes which memory is known per slot (C9.5).
  * **S6. A pass writes only the store's own buffers.** Its records are made by the gather from
    the store's own block, slot and row numbers, and are not written again before the
    submission that reads them completed (S1); the expansions refuse a slot past the title's
    count.
  Check: `rows::tests::an_updates_staging_lives_until_the_submission_that_records_it`,
  `memory_contracts` `c9_a_setup_flush_inside_an_execute_does_not_put_newer_slot_content_under_an_older_scope`,
  `b2_every_category_of_view_is_in_a_row_what_the_slot_write_stores`,
  `rows::tests::the_card_expands_records_as_the_cpu_writes_them`, `memory_contracts`
  `b2_*`; in runs, the card's count of expansions from a row not ready and `VKB_EXPAND_CHECK`
  (rule 32).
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
  work and memory effects they cover; the dependencies a list needs are C9.6's (replaces "barriers
  inside a list follow the title's"); globally coherent accesses run at device scope
  (`coherent.rs`; proven on an RX 9070 XT with RADV; on the target, RX 7800 XT with AMD's Windows driver, `vk-scopetest` sees no stale load in any scope mode, 2026-12-06).
* **Owner**: vkback `submit.rs`, `sync.rs`, `coherent.rs`.
* **Check**: sync unit tests; GPU breadcrumbs at device loss (`VKB_BREADCRUMB`).

## C7. Translator <-> renderer conventions
| Convention | Single owner (target) | Check | Gap |
|---|---|---|---|
| Descriptor layout (sets, bindings, types) | `vkback/src/layout.rs` (`SET0`, `SET0_RTAS`, `declared`) | `check_spirv` at every pipeline (refuses), corpus test `VKB_SPIRV_DIR`; 0 refusals in vk131/vk132 | probe.cpp keeps its own enum (C++); set 3 (`SET_META`) declared by the probe only, never emitted so far (latent); types not compared |
| Heap RTAS | set 0 binding 7 = one SSBO of host top-level addresses (`tlas_addrs`); keys in t255 at `TLAS_KEYS`; `tlas_hash` shared by translator and hwrt.rs | layout test; to add: lookup integration test | implemented 2026-12-05 (translator, probe, vkback), built with the next re-bake |
| Push block (256 B, VS 0.., PS 32.., root ordinals, user-word codes) | vkshader `emit/shader.rs` constants | to add: shared constants imported by vkback, VS block <= 32 words assert | user-word codes duplicated as hex literals in two `push_one` copies (B) |
| Record format `[VIEW_TAG, w0, w1]`, kinds, generations | one module (vkshader or a `xuma-gpu` contract module) | to add | defined in 3 crates + asm literals (B) |
| Magic tables (`VIEWS_AT`, `VIEW_ENTRIES`, `VIRT_SLOTS`, `RAW_TWIN`, `SLOT_STRIDES`, `VIEW_ADDRESSES`, `TLAS_KEYS`, `PAGE_USAGE_AT`) | vkshader `emit/shader.rs`; vkback imports the t255 ones (boxon-vkshader is a normal dependency since 2026-12-05) | tests in vkback `lib.rs`/`flatviews.rs` (except PAGE_USAGE) | other mirrors still duplicated; `heap_slots` literal x3 (B); `with_dev` refuses a heap past `VIEWS_AT` (2026-12-09) |
| The view heap's null run: the `NULL_RUN` (4,096) slots below the null slot are null too, never written (`VIEW_ENTRIES` ends before them); a view index from a table at a constant offset is the table's slot clamped once to the run's first plus its place, with no clamp per descriptor (`xleff.md`) | vkshader `emit/shader.rs` `NULL_RUN`, `lower.rs` `table_index`; vkback `direct.rs` `VIEW_ENTRIES` from it | vkback `direct::tests::no_entry_takes_the_heaps_null_slot`; vkshader `a_tables_views_are_its_own_or_null_past_the_heap` (Vulkan test host) | the null fill (robustness2) makes the run null; nothing checks at run time that no write lands there |
| Use marks of descriptors (one bit per host index below the raw twins, set by texel reads under the reading lanes' guard; `MATTRACK_SAMPLED_AT`) | vkshader `emit/shader.rs` (`use_marks`: the tracker's level 3 or direct descriptors); one taker, vkback `entryuse.rs` | `flatviews.rs` tests (layout), vkshader `mattrack_marks_*` and `direct_texel_reads_mark_the_host_index_they_used` on the Vulkan test host | a mark is after the fact (a frame late, one present lost in a race with the clear): no consumer may take "unmarked this present" for disuse; the budget does not act on it yet (pass-b.md) |
| A constant buffer view named whole in its record (kind 1) read by address, bounded by the record's size | vkshader `lower.rs` `constant_dwords`, `constant_by_address`; record format: boxon-gpu-vk `descriptor/views.rs` `constant_words` | vkshader `direct_constants_named_whole_are_read_by_address_within_their_size` | the size code and the 47-bit address are decoded in three places (PE, `frame::views`, the lowering): the record-format row above |
| A buffer view read by address from its record (pass B item 2): the view's address, bytes and stride from the record's kind; loads from the very byte, a dword inside the view or 0; stores only whole inside; `VIEW_SIZES` per view-table entry, `VIEW_SHAPES` a row per shape | vkshader `lower.rs` `direct_view`, `direct_memory`; the tables' layout `emit/shader.rs`; the rule "read by address alone" `buffer_view_by_address`; rows and sizes written by vkback `direct.rs` `shape_row`, `bufview.rs` | vkshader `direct_raw_buffers_are_read_and_written_by_address_from_their_records`, `direct_lanes_load_and_store_by_address_through_the_view_their_arm_chose` (Vulkan test host); vkback `direct::tests`, boxon-gpu-vk `raw_and_structured_buffer_shapes_are_read_by_address`; `t255_tests` | the description words are decoded on three sides (vkback `viewdesc`, the PE's windows layouts, the shape rows the shader reads): the two tests share their vectors, no single decoder; atomics and byte accesses by address have no GPU test |
| Switches that change translation (`DIRECT_DESC`, `HW_RT`, ...) | one reader (`xuma-core::env`) | to add: both sides read the same function | read differently on each side (translator accepts `VICTORY_`, renderer not): can disagree (B/E) |
| Shader cache keys | one key (translation fingerprint) | — | PE-side `shader_cache.rs` keeps a hand-written switch list (B) |
| VICREC event format | `vicrec` | to add: boxon-gpu-vk uses `vicrec` | 3 copies (record.rs, vicrec, vklive WRITTEN=9 and the WRITTEN_EXACT bit) |
| dxil-spirv version | `runtime/third_party/dxil-spirv/` (xuma.patch on BASE, build script) | rebuild from the repo | (was outside the repo until 2026-12-05) |

## C8. Content version of title memory (proposed, M4 audit 2026-12-06)
Proposed after the audit of vk151's black textures (texture-latency.md 6-8). C0 answers "which page
is at this address, and whose is it" (identity: owner, backing, mappings, generation). Nothing
answered "are these bytes the ones this derived object was made from". That question was left to
write notes with two channels, sender-side and receiver-side filters and 64 KiB matching, with no
owner and no check; the three anomalies of vk151 are that gap, not three bugs.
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
  8. *Whether a CPU write waits for the renderer is a fact of the physical page* (C8 step 3,
     2026-12-07). The ledger keeps, with each page, two marks: **written** (a texture copy the GPU
     writes is made from the page: set by the renderer for the pages the copy's address showed at
     the renderer's position, under an owner token, and moved when the copy is registered again)
     and **early** (the title executed a list that writes a texture over the page and the renderer
     has not acknowledged a later position). Every address that shows the page shares them; a
     writer resolves what it writes to pages (an address through the ledger, a page list by its
     numbers) and asks the page. The renderer answers a synchronisation by page too: the copies
     are those made from the page through any address that showed it at the event's position. No
     component keeps a mark by address. A page that leaves the ledger loses its marks.
  9. *One pre-write entry* (C8 step 5, 2026-12-07): every writer of title memory that can reach a
     GPU-written copy passes one entry before its bytes change, with four steps kept apart:
     intent and synchronisation (by page, 8); authorisation (the guards over the destination are
     opened: by the fault handler for a store, for the kernel until the publication, not at all
     for a write through a view of the runtime's own); the modification; publication (the bytes
     reported to this contract once, where they are, and the renderer told the write is over).
     From the synchronisation to the publication the renderer keeps title memory the authority of
     the copies concerned (written back behind each submission that writes them), so no GPU write
     recorded meanwhile leaves a copy ahead of the bytes being written. Never after the bytes: a
     notice that follows them neither synchronises nor opens a guard. A write that cannot be
     synchronised (a thread the renderer waits on, a thread already inside a synchronisation) goes
     on and stays the rule-32 error of its report (a store by page, or an exact partial write, over
     a copy that holds GPU writes not in title memory).
  10. *A mapping is not a write* (C8 step 6, 2026-12-07): a mapping change produces no write
     note. A view mapped over a guarded page is read-only at once, with the page. A block a store
     can reach without a fault (opened by a mapping change or for a write of ours, left open
     because the kernel writes it or the runtime changes it, or with a view that cannot be made
     read-only) is **watched by its bytes**: guarded and covered again with each batch, and told
     as written only when its bytes changed outside those our own writes under way fill.
* **Owner**: `umem::derived` (the registry: identity from the ledger's transitions, content from
  `wrote`). Consumers: vkback (`derived_reach`: copies, exact homes, RT structures), later RT
  inputs. 8: `umem::pagesync` (the marks, in the ledger). 9 and 10: boxon-gpu-vk
  `watch/prewrite.rs` (`title_write`, `title_write_pages`, `TitleWrite::published`, `store` for
  the fault handler) and `watch/live.rs` (the guards and the watch by bytes).
* **Check**: `umem/src/derived.rs` tests (a write tells the objects made from its bytes and leaves
  them valid; through an alias and by page number; at the owner's position; yields to a mapping
  change; a writer that is a derived object is not told of its own write).
  `vkback/tests/memory_contracts.rs`: `bytes_written_exactly_after_a_fill_reach_the_copy`,
  `a_late_write_through_an_alias_or_a_page_list_reaches_the_copy`,
  `a_gpu_write_into_title_memory_reaches_the_copy_made_from_it`,
  `a_refused_fill_follows_the_arrival_of_its_page`,
  `t6_behind_the_title_no_image_is_bound_over_pages_of_a_later_position`, and the tests of
  one-write-path.md section 9 (one per audit finding P0-3, P1-1 to P1-5).
  8: `umem/src/pagesync.rs` tests (every view of a marked page owes the synchronisation, partial
  pages and page lists, a page marked until its last copy goes, early marks by position, marks
  ending with the page), `derived.rs`
  `a_page_reaches_the_copies_made_from_it_through_every_view_of_the_position`; boxon-gpu-vk
  `the_synchronisation_of_a_write_is_owed_by_the_page_through_every_view`; on the GPU,
  `memory_contracts.rs` `a_cpu_store_through_another_view_of_a_gpu_written_copys_page_waits_and_is_merged`.
  9: boxon-gpu-vk `a_mapping_change_is_not_a_write_and_a_write_of_ours_is_reported_once`,
  `a_write_of_ours_through_another_view_leaves_the_page_guarded_and_reported`,
  `a_write_by_page_number_keeps_the_guards_and_is_reported_at_every_view`; boxon-hle
  `dstorage.rs` (a page-list destination announced at every view before its bytes change);
  `memory_contracts.rs` `an_exact_partial_write_over_a_page_with_newer_gpu_data_keeps_both`
  (bytes checked, with the unsynchronised control), vkback `texwatch.rs`
  `a_copy_is_open_for_an_exact_write_until_that_write_is_published`.
  10: boxon-gpu-vk `a_view_mapped_over_a_guarded_page_is_no_store_and_is_guarded_at_once`,
  `a_view_mapped_beside_a_guarded_one_is_guarded_with_it`,
  `a_view_that_cannot_be_guarded_is_watched_by_its_bytes`,
  `a_guarded_block_opened_by_a_mapping_change_is_told_only_if_stored_into`.
  Run time, never silent (4): `derived_check_stale_uses`, after the refills of each Execute and
  after a copy's own forced refill: a copy a descriptor shows, or the source of a copy being
  recorded, still behind a reported write is the rule-32 error "derived: a texture copy used while
  behind a reported write of its bytes" (an abort under `VKB_STRICT=1`). No synthetic test makes
  it fire yet (every path the tests can drive fills the copy first).
* **Writers that report today** (one write path, 2026-12-06: [one-write-path.md](one-write-path.md)
  section 2; `umem::derived::Writer`), each through the pre-write entry's publication (9):
  DirectStorage (address destinations read by the kernel or copied by a worker, GPU-only
  destinations, page lists whole and in part: at the write; a request that failed part way for
  its whole destination); kernel reads (`ReadFile`, `fread`: when the call returned); the
  runtime's own writes of title memory (xmem `write_title`: the GPU writes we emulate, the
  queue's timestamps and fence values among them, which reported nothing before); the title's CPU
  stores as the page guards see them (by 64 KiB block, through the event stream, reported at the
  event the batch leads and resolved with the views of that position); the renderer's own writes
  at the event being handled: buffer copies into title memory, labels, texture read-backs,
  write-backs of GPU-written copies (the written texture's own copy is not told), exact-home
  write-backs. A mapping change is not a write and is no longer sent as one. Reported writes are
  applied when the owner reaches their own position, whatever transition was recorded before them.
* **GPU-written copies** (C8.7 made precise, one-write-path.md section 4): each watched copy is
  either what its title memory holds or *ahead* of it (the GPU wrote it since the two were last
  made equal by a fill or a write-back). Not ahead: every reported write, by guard block included,
  is applied by a fill. Ahead: an exact title write or a page change owes a fill; a store by block
  cannot be merged and is the rule-32 error "derived: a CPU store reported by page over a texture
  copy that holds GPU writes not in title memory"; a write by our own GPU work is left (counted).
  A copy the GPU wrote stays watched (no unsubscription).
* **Gaps (today)**: stores by the title's shaders through unordered buffer views are not reported:
  the renderer knows the view's range at the slot write, not which op stores through it (direct
  descriptors: slot reads are left out), and reporting a whole view at every op would refill every
  copy under it every frame; needed: the ops' unordered slots from the translator's reflection.
  The guards report 64 KiB blocks: a store over a copy that is ahead of its title memory is
  synchronised first (8, 9); one that was not (refused, or made through a view that could not be
  guarded) is the error, not a merge; a store that races a write-back is not detected; the
  written-back kinds are still a table. Overlapped kernel reads have no completion report (a
  rule-32 error when they are over derived memory). Left of 10: a view that is part of a split
  (`title_memory_splitting`) or that the runtime unmapped earlier in the same change cannot be
  made read-only until the change is done: its page is watched by its bytes meanwhile, so a store
  through it is told but was not synchronised (the rule-32 error if its copy is ahead). Another
  view of a guarded page that a fault opened rests before it is made read-only again
  (`BOXON_GUARD_REST`, 3 ms): stores through it in the rest are told by their bytes, not
  synchronised.
  Unledgered memory (commit regions) is matched by address only, so a write through an alias of it
  is not seen (request 3 of memory-derived.md). The descriptor republication of a dropped placed
  texture (`retry_slots`) has no synthetic test.

Changes proposed to the other contracts:
* **C0**: add "the generation is identity only: it says nothing about content (C8)" and "an alias
  is not a change for the objects at another address of the page".
* **C3**: replace "DirectStorage writes land in the page itself before the request's status/fence
  is signalled" by "... and are reported to C8 before the status is written, so that every copy
  made from those bytes is updated before work submitted after the status".
* **C4**: add "a derived object dropped by the renderer keeps its logical identity (the title's
  resource or placed view): it is made again when next named; the descriptors that showed it are
  read again from title memory at the next Execute, not left null until the title rewrites them".

* **C4, view-table entries and the budget (pass B item 4, 2026-12-08)**: a derived copy shown
  only by view-table entries is in use while a texel read marks one of them (the shaders' use
  bits, taken once per present); unmarked for `entryuse::IDLE_PRESENTS` it may be evicted: its
  entries show nothing from the next submission's slot update on, the image retires behind it.
  It keeps its logical identity (C4: made again when next named): a texel read that reaches an
  evicted entry is a rule-32 error and the entry is written again from the view table. Check:
  vkback `tests/direct_contracts.rs`.

## C9. GPU -> GPU order and visibility (adopted 2026-12-06, audit docs/xuma/gpu-coherence-audit.md)

C0-C8 own identity (C0/C1), addressing (C2), lifetimes (C4), mapping order (C5), primitives (C6),
conventions (C7) and content versions along the title's stream (C8). Nothing owned the **queue
order**: where each access the renderer records, its own included, executes relative to the others.
The independent audit (verdict FAIL, phase 1 c3aef721, phase 2 e4958289) found every gap at an
object that stands between a GPU write and a GPU read (derived copy, descriptor, clamped indirect
record) placed by convenience, not by the dependency. C9 owns that axis; C8 keeps content.

* **Definition.** Every access the renderer records has a queue position `q = (serial, index)`: the
  title's ops (draw, dispatch, copy, clear, resolve, label, build) and the renderer's own (fill,
  write-back, twin copy, exact copy and write-back, clamp, slot update, RT prep). `s(O)` is a title
  op's stream position. The *source* of a derived object is the title bytes or the image it is made
  from.
* **Invariants.**
  1. *Order.* Within a title queue, `s(A) < s(B)` implies `q(A) < q(B)`. Across queues `q` respects
     every dependency the title expressed (queue waits, value waits, queue-ordered page-mapping
     copies). A dependency ends when it holds, or as a rule-32 error; never at a frame boundary
     unless the console is shown to do so (then written here).
  2. *Derived reads sit at their consumer.* A renderer-own read that makes derived object D for
     consumer C has `q(W) < q(read) <= q(C)` for every write W of D's source, by any path, with
     `s(W) < s(C)`. Hoisting it ahead of ops recorded before C needs a proof that none of them
     writes the source (their writer sets: 5).
  3. *One authority per byte at each queue position.* For every byte a GPU-written object covers,
     either the page or exactly one image holds the newest value at a given `q`. A consumer that
     reaches the byte by any identity (resource, placed description, alias address, buffer view,
     raw copy, by-address load, RT input) reads the authority, through a view of it or a copy made
     from it at 2's position; a copy ahead of its title memory is never refilled or replaced from
     title memory (audit A1); otherwise the access is a rule-32 error.
  4. *Descriptors.* An op executes with the descriptor content of its own queue position: the title
     slot words its call read when the title recorded it (the PE side captures them per call; vk196
     measured 343 of 33.6 M reads whose words differed at the Execute: the capture is the console's
     content), translated into Vulkan bytes at that position. A slot whose bytes change after ops of
     the submission were recorded takes effect at a slot scope behind them (C9-10, serial recording;
     parallel recording is not C9-conformant until it carries call positions).
  5. *Writers are known.* For every program, the destinations it can store to (unordered slots by
     table or index, root views, by-address roots) come from the translator's reflection (C7) and
     are the op's writer set; an op whose set is unknown counts as writing every source it could
     reach (counted). Tracking never depends on an event some access paths do not produce
     (indexed slots).
  6. *Visibility.* Between a write and a dependent read the title ordered (barrier, list boundary,
     submission, wait), and between any renderer-own access and its neighbours, a Vulkan dependency
     covers the stages and accesses of both. Where neither the title nor the console orders, none
     is added.
  7. *Nothing silent.* Work left out, reordered against 1, or a read that breaks 2-4 is a rule-32
     error.
* **Owner.** vkback, one queue-order module (today spread over sync.rs, submit.rs, lib.rs
  `record_setup`, live.rs `release`): assigns `q`, places renderer-own work, owns the batch's read
  and write sets. Consumers: the derived owners (fill, twin, exact, texback, hwrt), the slot store,
  the clamp.
* **Interactions.** C0/C5: unchanged (a mapping change keeps its queue position). C1: 3 is the
  GPU-side statement of one identity. C3: fences and labels signal after the `q` of what they cover.
  C4: lifetimes by serial unchanged. C6: keeps the primitives and the device-scope rule; its
  sentence "barriers inside a list follow the title's" is replaced by 6. C7: provides 5's
  reflection (one more row). C8: for writes made by GPU work, "stream position" in C8.2/C8.4 reads
  "queue position (C9)"; `umem::derived` receives `q` with each GPU-side report and registration;
  C8.7 is restated by 3.
* **Check.** The synthetic tests of the audit (P1-A..P1-E, P2-F, A1) on the production entry points
  of `VulkanBackend` (`memory_contracts.rs` rig); in STRICT, at each submission, for every derived
  object an op of the batch uses: no write of its source in the batch's write sets between its read
  and that op (per-batch sets, bounded, no permanent trace).
* **Check of 4 for records the shaders read themselves (2026-12-08, pass B; vkback
  `slotstable.rs`).** With direct descriptors (`BOXON_DIRECT_DESC=1`) no host write stands
  between a slot's record and the GPU: the op reads the record when it executes, later than the
  title's CPU would expect of the console's GPU. 4 then holds only if the title never rewrites a
  record that work in flight still reads, and that is checked, not assumed: every slot a list
  call read through a table is read again from title memory when the timeline reaches the
  serial its op was submitted with, before the completion is published to the title. In direct
  mode a record that changed, a slot read with two records in one submission, and a call that
  reads a record of an older generation of a view-table entry are rule-32 errors; in the slot
  path the same counts are evidence (`XUMA_C9_EVIDENCE=1`). Not covered: slots picked by a
  computed index (no call names them; 5's reflection is owed for them). With the skip the PE
  sends a call's reads only where the renderer acts; every read under `VKB_STRICT` or
  `XUMA_C9_EVIDENCE=1`, which is the form the check is complete in. Open, to decide on the
  first evidence run: 4 calls the call's words "the console's content", but the console's GPU
  reads the heap at execution, never before the Execute, so a record rewritten between the call
  and the Execute is read rewritten there too (pass-b.md "The stability check").
* **Status.** Not implemented. Findings and their place in the plan: remediation.md "C9".

## C10. Hardware ray-query lift: every substituted value proven (lead, 2026-12-07 night)

**Revised 2026-12-08 (lead): two modes.**
* `pragmatic`, the default and the game's: a proof that does not succeed no longer refuses the
  walk. The substitution is lifted as heuristic, its reason recorded (`Query::heuristic`), and
  its consequences measured in the game by XUMA_RT_PARITY (the taint of its values at observable
  uses).
* `proven` (`XUMA_RT_LIFT=proven`): the rule below, unchanged, kept to validate and correct.
* Both modes:
  * a structural refusal (a template the lift does not recognise, a lowering it cannot write)
    is still a refusal, never a silent fallback;
  * an incompatibility found in the game is fixed at its source;
  * no exception for a shader or a title, no synthetic vertices where the real ones exist;
  * the memory, synchronisation and stability contracts are untouched.
* The translator's fingerprint carries the mode.
* Validation debt: g2-ray-queries.md "Validation debt".

Owner: vkshader `emit/rayquery.rs` (analysis, `finalize_candidate`) and its emission
(`emit_ray_query`, `emit_rq_attr_load`). A traversal loop is replaced by a ray query only if every
value the replaced code would have produced, and that the rest of the program can observe, is
either what the query gives with the same meaning, or a value whose uses are proven to read only
what the query gives. No ground, no lift: the loop stays the software walk (named in the reason,
`BOXON_HW_RT_WHY=1`). Validation on the title's own rays: XUMA_RT_PARITY (PLAN.md G2 step 2).

The proof tool: `observable_past` / `observed_past` (rayquery.rs), a forward dependence closure
over the SSA form to a fixed point with the lifted program's shape (`Replaced`): the walk's
blocks (replaced; its callback kept), the other lifted walks (their query inputs observable,
their other reads not), the replaced sites (attribute loads, dead sites). Observable: memory
accesses (loads included), exports, messages, EXEC writes, branches. An old destination is a read
unless the instruction overwrites the whole VGPR in every lane that runs it (plain VALU,
unguarded, outside wave-wide regions; `overwrites_whole`, as `Lower::write_placed` lowers it).

| Substituted value | Given as | Ground | Status |
|---|---|---|---|
| live-out read after the walk, no meaning recognised (`DeadZero`) | 0 | nothing observable depends on it (closure) | **proven** (step 11); the scratch and implicit-old-destination rules are removed |
| committed node pointer (`CommittedHitSentinel`) | `hit ? miss ^ 1 : miss`, `miss` the walk's start value | uses: replaced attribute loads, equality with `miss` (closure, `Tests::EqualTo`) | **proven** (step 12); was `hit ? 8 : 0` |
| callback: candidate node pointers, flags | 8, 0 | read only by replaced candidate attribute loads | **proven** (step 13) |
| callback: `1 / denom` | +1 or -1 from the front face | read only by ordered tests against zero | **proven** (step 13) |
| callback: committed pointers so far | `hit ? miss ^ 1 : miss` | equality with `miss` | **proven** (step 13); was `hit ? 8 : 0` |
| callback: old destinations of guarded writes | 0 | nothing observable depends on them | **proven** (step 13) |
| ray T, barycentrics, front face (`0xfe`/`0xff`), instance, geometry, primitive, object-to-world | the query's committed or candidate getters | same meaning; numeric equality to check | XUMA_RT_PARITY |
| iteration-overflow flag (`IterOverflowZero`) | 0 | the hardware walk always completes; the console's flag is set only when its walk stops early (a truncated result) | stated; XUMA_RT_PARITY counts console overflows |
| pre-callback lane bits (`PreboundLane`), callback mask joins | constants; the candidate's front face for the test `0 < 1/denom` | the lanes that run the callback imply the value (`Bools::forced` on the callback's reach and guard); the front-face test is the query's candidate front face | **proven** (2026-12-08; the opcode-name rule `eval_pre_callback_lane_bit`, default true, is removed); the front face is compared by XUMA_RT_PARITY |
| triangle vertices | the structure's own vertices (position fetch), vertex k for the load proven to read k | `rq_vertices::vertex_roles`: each load's slot index equals component k of gpurt's `CalcTriangleCompressionVertexIndices` over every node type and well-formed triangle-id byte | **proven** (2026-12-08; the synthetic basis is gone) |
| the structure's quantisation header | `0x00ffffff` ("not quantised") | `rq_vertices::header_unread`: every read is a compare it decides or lies where that compare's other outcome is required; the fetched positions are already in object space | **proven** |
| triangle-id word | dropped | read only by the replaced vertex loads (step 14) | **proven** |
| the walks' set-up before them (root word +48, LDS stack, the structure view's load) | (was: constants, removed) | none needed: runs as the title wrote it, the title's builder made what it reads | **removed** (2026-12-08) |
| loads the lift drops (a bottom level's base through a node pointer it gives as another value) | removed | nothing observable depends on them (closure, step 14) | **proven** |

## C11. Texture lifecycle <-> slot side (proposed 2026-12-09, [streaming.md](streaming.md); to agree with pass B v2)

C4 owns lifetimes, C8 content, C9 queue order. Nothing owned the seam between "which image a
texture is, and whether it may be shown" and "which slots and rows show it": five code paths
nulled slots themselves (supersede, level change, stale drop, source gone, eviction), and the
slot write made, filled, watched and superseded textures inline.

* **Contract.**
  1. *One place decides readiness*: the texture lifecycle (vkback `texstream`). For a texture id
     it answers `Ready { image, epoch, incarnation }`, `NotReady`, or `Ended { at }` (`at`: the
     stream position of the end). `Ready` means: registered with the ledger at the renderer's
     position, guards in the arm that precedes its fill's submission, first fill ordered on the
     queue ahead of the first consumer. A texture is never `Ready` without contents ordered.
  2. *One place writes, nulls, holds and names*: the slot side (the slot store, its rows, the
     per-slot or per-row naming). It shows a texture only from a `Ready` answer, and keeps
     `(image, epoch)` to know its descriptors are still that texture's. `NotReady` is never
     written as a null for a texture that exists: the record goes to the path that makes the
     texture (pass B v2: route `NotBuilt`).
  3. *An end is told once, in stream order*: when a texture ends or its image changes, the
     lifecycle calls `slots_release(id, how)` at the renderer's stream position, before it
     retires the image. `Reread`: the title's record is still right (the slot side nulls and
     reads it again at the next Execute); `Await`: the record is dead (null until the title
     writes the slot). The slot side applies it in its own queue order (slot scopes, C9.4; rows:
     the row's reset or generation change and the sweep). The lifecycle never writes a slot, a
     row, or the naming.
  4. *Naming is the slot side's fact*: "a slot or row shows texture id" is asked of it
     (`named(id)`) by the budget and by the lifecycle's rule for unnamed copies behind their
     bytes (streaming.md section 4).
  5. *Physical destruction waits for both sides*: the lifecycle retires a released image behind
     the submission serial that may still read it (C4), and not before the slot side shows it
     nowhere (the image's shown count is zero).
  6. *Generations*: an incarnation number per texture id, bumped at every end. Work prepared
     for incarnation `n` (asynchronously or put off) is integrated only while the record's
     incarnation is `n`; a `Ready` answer carries it; a row made for `n` is not expanded for
     `n + 1`.
* **Lifetime rules (2026-12-09, lead: no fault of the lifetime class at this seam; one owner
  each, each with its check).** "Recorded work" below is every list recorded and not yet
  submitted: the open command buffer, the lists of the Execute already closed, and the lists
  the recording threads made (`ended`); it goes with one submission whose serial is not known
  while it is recorded (`HwRt::OPEN`, sealed at `submit`).
  * **L1. Destruction by serial, never by the next one.** An image, its views and its arena
    piece are destroyed only after the timeline passed the submission of every list that can
    read them, the setup job that holds their fills included. What recorded work may read is
    stamped with the open submission (`hold_serial`), never with "the next serial": a setup
    flush in the middle of an Execute takes the next serial and completes first. Owner:
    vkback `retire_image` / `retired` (the lifecycle retires; nobody else destroys an image).
    Check: `hold_serial` is the open submission whenever a list is recorded and not submitted
    (until 2026-12-09 only while one was open: lists closed, or made by the recording threads,
    did not count); test to add: an image let go between two lists of one Execute, with a setup
    flush between them, is alive when the first list runs.
  * **L2. What only idle state names goes behind the next serial.** A copy no slot shows and no
    list of the frame used is read by no recorded work: the reclaimer retires it behind the
    next serial and waits for it (`evict`). Owner: `residency.rs`. Check: `evictable_now`'s
    filters (not named, not shown, not used this frame); the budget tests.
  * **L3. Evacuation never frees under recorded work.** A copy a slot shows may be read by
    recorded work through the slot's descriptor at its slot scope. A block of such copies is
    evacuated only when no list is recorded and not submitted (at a present; inside an
    Execute's slot reads, before its lists): its images then retire behind the next serial.
    With recorded work the evacuation is not made (counted), and the allocation goes on as
    without it. Owner: `residency.rs` `evacuate`. Check: the test
    `a_block_of_copies_is_evacuated_before_an_allocation_passes_the_limit`; to add: an
    evacuation asked for inside a list is refused.
  * **L4. Released slots are made again before they are read.** `slots_release` nulls at the
    renderer's position; the null reaches the device at the next slot scope, and the record is
    read again by the retries that follow an Execute's slot reads. A submission made while
    slots an evacuation released are still null is a rule-32 error
    (`evacuated_check_submit`). Owner: the slot side for the null and the retry, the reclaimer
    for the error.
  * **L5. An arena piece is reused only after the GPU is past its image.** A piece returns to
    its block when its image is destroyed (L1), not when it is let go: the arena never hands
    out memory an image in the retire queue still has. Owner: `arena.rs` / `retire.rs`. Check:
    `Arena::block_pieces` counts retired pieces (a block with one is not "empty").
  * **L6. Incarnations at every integration point.** Whatever is put off for a texture (its
    notice awaiting the drain, a refill awaiting the refresh, a job with a worker) is applied
    only if the texture still is the one it was put off for: the drain and the refresh look the
    texture up by id and drop what names an image or a key that is gone
    (`stream_drain`'s filter; `refresh_dirty`'s "no image or no key"). A placed id is never
    reused (`placed_next` only counts up); an object's id reused by the title passes
    `destroy_object` first. Check: `stream_a_texture_superseded_before_its_drain_leaves_nothing_behind`.
  * **L7. Guards before fills.** For every fill of a copy, the guards over its pages are armed
    before the submission that holds the fill is handed to the queue (`stream_arm` in
    `take_setup`, or at the texture with the per-texture path). Owner: `texstream.rs` /
    `texwatch.rs`. Check: `stream_placed_textures_are_registered_guarded_and_filled_with_their_batch`,
    `stream_a_texture_noticed_by_one_execute_and_drained_by_a_later_one_is_guarded_with_its_fill`.
  * **L8. A fill reads title memory through the window at its queue position.** The fill is
    GPU work in the setup job: a mapping change of its pages is ordered against it by umem (the
    rebind behind the submissions that read the old binding, C5), and its registration is at
    the renderer's position (C8). The lifecycle keeps no device address of title memory past
    the recording of one fill. Owner: umem (binds), vkback `fill.rs`. Check: T3/T5 of the
    memory tests (C5); nothing new here.
* **Owner.** Readiness, creation, description, fills and refills, the ledger registration and
  guards, replacement, destruction: `texstream` (branch `xuma/streaming`). Slot store, rows,
  expansion, route scan, naming and eviction by row, hold and null semantics: the slot side
  (branch `xuma/pass-b-v2`).
* **Check.** To add with the code: a submission whose slots show a texture that is not `Ready`
  is a rule-32 error; `slots_release` for a texture whose slots are then still shown at the
  image's retirement is a rule-32 error (today's "kept until they are written again" becomes
  the counted exception it is); the tests of streaming.md section 8.
* **Status.** Proposed; the calls exist in `xuma/streaming` first with today's slot path
  behind them (`slots_release` is the five loops made one), then pass B v2 implements them
  over rows.

## Integration tests (game-independent), status
| Test | Covers | Status |
|---|---|---|
| layout contract on a translated corpus (`VKB_SPIRV_DIR`) | C7 layout | **done** (catches the vk129 crash class) |
| driver compile of lifted ray-query programs (`vk-xlcost --only`, `BOXON_HW_RT=1`) | C7 + E | done (offline tool) |
| CPU write -> GPU read -> CPU read, window and in-place image | C1, C2, C3 | to add |
| a descriptor record rewritten under work in flight that reads it (direct descriptors) | C9.4 | **done** as a run-time check and unit tests of its entry points (vkback `slotstable.rs`); a rig test in direct mode: to add (the switch is read once per process) |
| free/reallocate with a pending reader | C4 | view-table entries: `release_tests` (done); descriptor slots rewritten under a batch in flight: `memory_contracts` `c4_*` (done, step 4); umem pieces: to add |
| remap under an image/descriptor/structure | C5 | to add |
| a consumer at the publication step of a mapping call (map, replace, copy, unmap, split; CPU and GPU-only spaces) | C0 publication | **done**: boxon-hle `ledger_publication.rs`, umem `publication.rs` (ledger-publication-audit.md) |
| BLAS/TLAS build, publish, query hit/miss | E | build, instance resolution on the GPU, the ends of a structure (exact write, own pages, footprint) and altered inputs: **done** (`memory_contracts.rs` `rt_*`, on the production entry `hwrt_build`); a ray traced through the lifted query (hit/miss, T-E7 parity, T-E9 to T-E11): to add |
| streaming: status => bytes present; pending remap over a destination | C3, G | to add |

Memory redesign tests T1-T13 (study 6.1; GPU needed, run only when no game run is in progress):
T1 alias coherence under import (gate), T2 rebind order under load (gate), T3 recorded-not-submitted
write across a remap, T4 submit race, T5 in-place image across a remap, T6 derived invalidation at
stream position, T7 reuse with work in flight, T8 streaming order/status/file/entries, T9 concurrent
reader during a transition, T10 failure paths, T11 ledger vs OS, T12 watch on every alias, T13
Present back-pressure. Expected to fail on today's code: T3, T4, T5, T8.
