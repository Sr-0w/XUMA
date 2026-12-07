# The publication of a title mapping: umem's book, xmem and the ledger (audit and fix, 2026-12-07)

Asked by the lead after vk233. Branch `xuma/ledger-publication` (from 2b40eb44). Not run in the
game: the suites of umem, vkback and boxon-hle only (section 7). "Before" names the code at
2b40eb44; file:line references to it are marked (before), the others are this branch.

## 1. What happened (vk233)

STRICT abort, rule 32: `derived: an object registered over title pages nobody knows: InPlaceImage
over [(b72178b00, 400)]`. The renderer thread, at an Execute's slot reads, made an image in place
(`make_linear_in_place`, vkback imgmake.rs). It asked three things, one after the other, each under
its own locks:

1. `umem::derived::pending_over` (registry lock, ledger lock): no change pending over the range;
2. `Memory::memory_in_place` (umem's state lock, then the lock-free lookup): the range is mapped;
3. `umem::derived::register` (registry lock, ledger lock): the ledger shows no page there.

The page was a title physical page (pool). A title thread was inside `XMemMapPhysicalPages`: umem
had entered the view in its mapping book and returned; xmem had not yet recorded it in the ledger.
2b40eb44 added a fourth question in the consumer (`unknown_over`: decline in place when the ledger
shows nothing). That removes the abort and keeps the cause.

## 2. The three publications of a mapping, before

A title address that shows a page is known in three places:

* **umem's mapping book**: `State::maps` (state lock), the lookup's records (`Lookup`, lock-free
  readers: `locate`, `locate_span`, `span_of`, `memory_of`, `backing_of`, `kinds_in`) and the sparse
  binds queued with them (`queue_bind`, sent in submission order by the bind sender: C5). The
  three change together under the state lock (`insert_mapping_with`, `carve_with`, umem lib.rs).
* **the page ledger** (`umem::ledger`, its own lock): per address the page shown (`at`, the page's
  `views`, its generation, a transition stamped with the title's stream position), and the
  extents (the title's views as its calls made them).
* **xmem** (`Physical`, the lock that serialises the title's mapping calls): the host placeholders
  (`holes`); its views are the ledger's extents since remediation step 1.

Lock order: xmem's `PHYSICAL`, then umem's state lock, then the ledger's (`c0_check_sample`); the
derived registry's lock, then the ledger's (derived.rs). No thread took the state lock and the
registry's lock together.

| Operation | Order of the publications (before) | Locks | What another thread could see |
|---|---|---|---|
| Committed memory mapped (`commit`, `view`; mapping.rs) | lookup record, bind queued, `maps`, `ledger.show_committed`: one call (`insert_mapping_with`, lib.rs:912-966 before) | state lock held throughout, ledger lock inside | under the state lock: nothing half done. A lock-free lookup reader: the record a few instructions before the ledger |
| Committed memory unmapped (`decommit`, `unview`, a view replaced) | `maps.remove`, `ledger.unmap_committed`, lookup removed, unbind queued: one call (`carve_with`, lib.rs:976-1027 before); `free_committed` in `free_piece` | as above | as above |
| Pool page mapped (`XMemMapPhysicalPages`: `map_with`/`show_pool`, `map_runs` batches; xmem.rs) | (1) umem: lookup, bind, `maps` (state lock, released); (2) for a CPU view the host calls; (3) xmem `view_insert` -> `ledger.show_extent` (xmem.rs:813 before) | `PHYSICAL` throughout; state lock for (1) only; ledger lock for (3) only | between (1) and (3): **the book maps the page, the ledger shows nothing**. Every thread but title mapping threads: the renderer, DirectStorage workers, the bind sender |
| Pool page unmapped (`unmap`, xmem.rs:3044 before: "the host first, then the ledger") | (1) umem `unview`: `maps.remove`, lookup removed, unbind queued; host unmap; (2) xmem `view_remove` -> `ledger.hide_extent` | as above | between (1) and (2): **the ledger shows a page the book no longer maps** (the symmetric window: it exists) |
| A page's own view replaced (`XMemMapPhysicalPagesScatter`, batched page-mapping copies: `change`, xmem.rs:2193 before) | (1) umem batch: the new page over the old one in the book (one carve and insert); (2) xmem `view_remove` + `view_insert` in the completion loop | as above | between (1) and (2): **the ledger names the old page, the book maps the new one** (no error anywhere: a wrong identity) |
| A view cut by an unmap of a part of it (`unmap`, split) | (1) umem unviews the **whole** view; (2) `view_split`: the ledger hides the cut pages only (D1: the kept pages untouched); (3) `map_kept`: umem maps the kept parts again, the ledger not told | as above | between (1) and (3): **the ledger shows the kept pages, the book maps nothing there** (lookup readers included: `locate` answers "not mapped" for a page the title never unmapped) |
| Page-mapping copies in queue order (`map_alias`, `map_aliases`; the remapper thread at the copy's queue position) | the same paths (`unmap`, `map_runs`, `change`) | as above | the same windows; the transitions are stamped with the events sent when xmem records them (`apply_pending` adapter, derived.rs) |
| GPU-only space against CPU space | GPU-only: no host call, one state-lock hold per umem call. CPU: `map_pieces` and the batch rounds drop the state lock for the host calls (claims), so one umem call publishes in two holds (unviews carved, then views entered) | | the same windows; inside one CPU batch the book itself goes through the unviewed state (the ledger did not follow at all until xmem's turn) |
| Physical pages allocated, freed (`XMemAllocatePhysicalPages`, `XMemFreePhysicalPages`) | ledger only (`allocate`, `free`) | ledger lock | no second book: nothing to be apart from |
| A host call fails midway (`osfault` tests) | umem's book changed, the ledger not (or the reverse); said aloud (`host_failed`) | | book and ledger apart for good |

Shown by a test, not by reasoning: `boxon-hle/tests/ledger_publication.rs`
`a_consumer_never_sees_umems_book_apart_from_the_ledger` on 2b40eb44 (plus the step observer of
section 5 only), 53 disagreements at umem's publication steps:

```
CPU space: map of one run: at 0x100020000 (shown) umem's book maps a page, the ledger shows None
CPU space: map of one run: at 0x100020000 an in-place registration over a page of umem's book met a page nobody knows (1 rule-32)
CPU space: scatter over mapped pages: at 0x100070000 the ledger shows page 0x100070, the book and the OS map the page stamped 0x5a5a000000100080
CPU space: unmap of one view: at 0x100020000 (hidden) umem's book does not map a page, the ledger shows Some(1048592)
GPU-only space: map of one run: at 0x1000a0000 (shown) umem's book maps a page, the ledger shows None
...
```

and the registry's error of vk233 itself, 16 times and counting (`ERROR rule32 derived: an object
registered over title pages nobody knows: InPlaceImage over [(100020000, 10000)]`).

A second finding on the way: the in-process bridge (the transport on Windows) ignored
`OP_UNVIEW`'s "failed remap" flag (vkback-bridge lib.rs `unview`, before: `m.unview` whatever
`a2`; umem-unix honoured it). `umem::remap_failed`, meant to tell the timeline only, unviewed the
range.

## 3. The consumers

"Window" = one of the states of section 2. A consumer is exposed when it reads the book and the
ledger apart, or the book alone, and concludes something about *which page* an address shows.

| Consumer | What it reads | Exposed (before) | Consequence | After |
|---|---|---|---|---|
| **Image in place** (`make_linear_in_place`, imgmake.rs; `Kind::InPlaceImage`, registered not over holes) | `pending_over`, (`unknown_over`,) `memory_in_place` (state lock + lookup), then `register` | Yes: the map window (vk233) and the replace window | Map window: rule 32, STRICT abort; with 2b40eb44's check a silent decline (a copy made, no error left to say the books were apart). Replace window: an image bound to the new page's memory, registered over the old page; dropped at the next transitions (a wrong object for a moment, silent) | One question, `Memory::in_place` (inplace.rs:41): registry, state and ledger locks together. `unknown_over` removed (section 4) |
| **Write-back** (`derived_write_back`, derived.rs:152; `Kind::WriteBack`, not over holes) | `locate_span` (lock-free lookup; texback.rs:411), then `register` | Yes in principle: the map window (none seen in a run) | rule 32 "pages nobody knows" (STRICT abort) for a destination the title had mapped | The window is closed at its source. What remains is not a race: a destination the title maps *after* the event that writes it is unknown at the owner's position, and the registry says so (the error now names it: "page ... shown after the position") |
| **Texture copy** (`derived_copy`, derived.rs:143; over holes) and its fills (fill.rs:346, 521, 526: `locate`, `locate_span`) | lookup for the bytes, registration over holes | Map window: registered over "nothing", told when the transition arrives. Unmap window: `locate` says unmapped while the ledger shows the page (a partial fill reads zeros there). Kept gap of a split: the same with no transition to follow | Map: one fill too many. Unmap: zeros until the Hidden transition refills (transient). Kept gap: zeros in a copy with nothing to say it is stale (silent wrong texels, until the next write of the texture) | Windows closed; the kept gap is gone in process (section 4, 3) |
| **Exact home** (`derived_exact`, derived.rs:162; over holes; exact.rs:256, 322) | lookup | As the texture copy | One copy too many; in the kept gap a view classified "over no memory" (null) | As above |
| **Buffer views and descriptors** (`buf_view`, descjob.rs:230; draw-time resolves execworker.rs:383, 404, 970, 992, 1061; execpar.rs:851, 867; lib.rs:1533, 1836, 2558; landing.rs:121, 155; opwatch.rs:83, 213) | lookup only (`locate`, `locate_span`); no registration | Not to the book/ledger windows (they never ask the ledger). Yes to the kept gap of a split | A null descriptor or a skipped copy for memory the title never unmapped; nothing resolves it again (silent) | Kept gap gone in process. They still decide from the book alone, by design: the lookup answers *where* an address is on the GPU (`bias + address`, C2), not which page it is (remaining risk 2) |
| **Texture upload source** (`upload_source`, fill.rs:797; `footprint_span`, lib.rs:1533) | lookup | Kept gap | rule 32 "texture upload from memory umem does not back" for mapped memory | Kept gap gone in process |
| **RT structure** (`hwrt_dest`, hwrt/ident.rs:64; over holes) | registration only | No: a page appearing in a hole does not change it (derived.rs `apply`, audit P1-9) | none | unchanged |
| **RT build inputs** (hwrt.rs:782; `Kind::RtInput`, over holes) | registration; the geometry through the title window | Yes: the map window. Registered over "nothing" for a page of the book, then told when the transition arrives | derived.rs:489: rule 32 "the geometry of a build changed before the build was submitted" when that falls before the build's submission (a false error) | Window closed |
| **Texture watch, texpath** (`texpath::page_shown` from the registry's drain; texpath.rs:457, 595) | ledger only | No | none | unchanged |
| **Source sweep** (`source_mapped`, srclife.rs:85) | lookup, the first page, over `GONE_MS` | No (a window of microseconds against a threshold in ms) | none | unchanged |
| **Our CPU reads** (`read_backing`, selfread.rs:154, 192; present.rs:23) | book under the state lock | Kept gap | a read refused for mapped memory | Kept gap gone in process |
| **DirectStorage** (dstorage.rs:950 lease, 1276 `ledger_ids`, 1335 `footprint`, 900/1002/1112 unlease) | ledger only; writes through the pool window or the address | No: it never reads the book for an identity | none from the publication. A lease taken at Submit on a destination another title thread maps at that moment is the title's order, not ours | unchanged; the ledger it reads is now exact at every instant the book is |
| **C0 check** (`c0_check_sample`, lib.rs:1270; xmem `c0_check`) | state lock + ledger lock, under xmem's lock | No | | Also checks: nothing in transit, the page of the book is the page the ledger names, no extent over a hidden page |
| Diagnostics (derived.rs:263, retire.rs:67, mattrack.rs:303, umem mattrack.rs:1050, e1watch.rs:73, crash notes) | ledger only | No | none | unchanged |

Registrations not over holes are those two (`InPlaceImage`, `WriteBack`); every other one is over
holes (derived.rs:143, 162; hwrt/ident.rs:64; hwrt.rs:782; gpu-vk watch.rs:2426; files.rs:829).

## 4. Decision

**One publication point: umem.** What a title address shows goes into the ledger in the critical
section that puts it in umem's mapping book, and leaves it in the one that takes it out, for the
title's pool pages as for committed memory. Whoever holds umem's state lock and the ledger's sees
the two agree; there is no instant at which a page is in one and not in the other.

1. `Memory::pool_title_pages(pool, first)` (publish.rs:131) declares a pool the title's pages, with
   the ledger's name of its first page (`Backing::Pool(0)` for the page pool; `OP_POOL_CREATE` a3
   `POOL_TITLE_PAGES`). A mapping of that pool at a title address (not the caller's own window,
   `host_range`) carries the backing of its first page (`Mapping::title`, `title_backing`
   publish.rs:60).
2. `insert_mapping_with` (lib.rs:925) shows those pages (`publish_title` -> `Ledger::show_title`);
   `carve_with` (lib.rs:993) hides exactly the part removed (`unpublish_title` ->
   `Ledger::hide_title`). No flag per call: a pool view cannot be entered or removed without its
   ledger record, on any path (single views, GPU-only and CPU batches, a view replaced, a chunk
   released, a failure's revert).
3. **A split no longer takes the kept pages out of the book.** In process (Windows), umem's views
   are 64 KiB each: xmem asks umem to unview the cut alone (`pool_hide_cut`, xmem.rs:2975) and
   makes nothing again for the kept parts (`show_pool`, `kept`). They stay in the book, the lookup,
   the ledger and the CPU's view, with no transition (D1 holds by construction) and two host
   calls less per split. Through Wine's unix library the commit under a view is one allocation and
   still goes whole: umem is told first which parts the title keeps (`Memory::title_keeps`,
   `OP_UNVIEW` a2 `UNVIEW_KEEPS`), the ledger goes on showing them, and the book has them again
   when the host mapped them again (the one state left where the ledger shows a page the book does
   not map; declared, bounded by xmem's lock, and checked empty by the C0 check).
4. **The ledger's facts have one writer each** (ledger.rs module note): pages (`allocate`, `free`):
   xmem; what an address shows for memory umem maps: umem; the extents (the title's views as its
   calls made them): xmem, under its lock, over pages umem has published (`record_extent` refuses
   an extent over a page that is not shown: rule 32); pages on a section of their own, which umem
   does not map (past the pool: already a rule-32 error at their allocation): xmem as before.
   Pages freed earlier that leave the ledger with their last view are handed to their owner
   (`take_released`, xmem `settle_released`).
5. **One question for an owner that makes an object of the pages**: `Memory::in_place`
   (inplace.rs:41), under the registry's lock, the state lock and the ledger's (new lock order:
   registry, state, ledger; neither umem's mapping code nor the ledger calls the registry). It
   answers the device memory of the pages at the owner's position, `Pending` when the title
   changed them after the owner's event, `No` when the range is not one mapping. A mapping of the
   book whose pages the ledger does not show at the position, nothing pending, is the publication
   contract broken: `C0: umem's book maps title memory whose pages the ledger does not show`
   (rule-32 invariant), and nothing is made.
6. **`unknown_over` is removed**, with its use in `make_linear_in_place`. With the central
   guarantee it can only be true when the contract is broken, and there it would turn the error
   into a quiet decline. The check that stays is the central one (5) and the registry's own at
   registration.
7. **The lock-free lookup stays what it is**: where an address is on the GPU. Its readers decide
   nothing about identity (section 3). A record is entered in the same critical section as the
   ledger's page, a few instructions earlier; a reader of the two without the state lock cannot be
   made atomic and must not need to be.

Why the publication was made atomic rather than the queries answered by the ledger alone: the
object made in place is bound to device memory, which only the book knows; an answer from the
ledger alone would still need the book for the memory, read at another instant. With both changed
in one critical section and one question holding both, there is one state to ask.

Why the consumer's sequence is sound between the question and the registration (two lock holds):
a transition the title makes in between is stamped with the events it has sent, which is past the
event the owner handles, so it is pending for the owner and `seen` undoes it (derived.rs:255): the
page at the position does not change while the owner stays at its position.

### Failure paths (they changed with the publication)

* A pool view umem could not hide (the host refused): umem's book and the ledger's pages no longer
  hold it; the extent is cut to the pages still shown (`view_failed` -> `Ledger::trim_extent`), and
  the host's view stays (said aloud, as before: `host_failed`, umem's `C0: an OS unmap failed`).
  Before, the extent and the ledger's pages stayed and umem's book had lost the view.
* A pool map that failed midway: what umem had mapped of it goes (`revert_maps`, the reverts in
  `show_pool`), so the address shows nothing in every book (said aloud: `remap_failed`,
  `host_failed`). Before, the pieces mapped stayed in umem's book with no ledger record.
* `change`: the GPU-only unmaps of a batch were recorded as done before the batch ran, whatever
  its result; they now take the batch's result.
* `OP_UNVIEW`'s failed-remap flag is honoured by the in-process bridge.

## 5. What changed

| File | Change |
|---|---|
| `runtime/greenfield/umem/src/publish.rs` (new) | the publication: `pool_title_pages`, `title_backing`, `publish_title`, `unpublish_title`, `title_keeps`, the step observer `observe_publications` |
| `umem/src/lib.rs` | `Mapping::title`, `PoolState::title`, `State::transit`; `insert_mapping_with`, `carve_with` publish; `c0_check_sample` checks more |
| `umem/src/ledger.rs` | `show_title`, `hide_title`, `take_released`, `record_extent`, `forget_extent`, `cut_extent`, `trim_extent`, `Backing::nth`, `Refusal::NotShown`; the writers' note |
| `umem/src/inplace.rs`, `umem/src/derived.rs` | `Memory::in_place`, `InPlace`; `with_between`, `backings_at_position`; `unknown_over` and `memory_in_place` removed; the registration error says what the ledger shows now |
| `umem/src/mapping.rs` | the publication steps (observer calls) |
| `greenfield/wine/codes.rs`, `vkback-bridge`, `umem-unix` | `POOL_TITLE_PAGES`, `UNVIEW_FAILED_REMAP`, `UNVIEW_KEEPS` |
| `crates/boxon-hle/.../xmem.rs` | `view_insert`/`view_split`/`view_remove` record extents over published pages; `view_failed`, `settle_released`; `pool_hide_cut`, `show_pool(kept)`; `revert_maps`; `unmap` rewritten around the cut |
| `crates/boxon-hle/.../umem.rs` | the pool is declared the title's pages; `pool_keep` |
| `greenfield/vkback/src/imgmake.rs` | `make_linear_in_place` asks `Memory::in_place` |
| `greenfield/vkback/tests/memory_contracts.rs` | the title rig follows the production contract (a title pool; umem publishes) |

## 6. Tests

The concurrency is reproduced by a step, not by timing: `umem::observe_publications` calls an
observer on the mapping thread at the first instant another thread could see a change in the book
(the state lock just released). The observer does what a renderer thread would do there.

* `boxon-hle/tests/ledger_publication.rs` (the title's calls through xmem's entry points, the
  game's path: in-process bridge, the page pool, a CPU space and a GPU-only space):
  * `a_consumer_never_sees_umems_book_apart_from_the_ledger`: map of one run, of several runs,
    scatter, scatter over mapped pages, page-mapping copy, batched copies, unmap of one view, of
    several, scatter unmap. At each step: lookup and ledger agree, the page the CPU reads is the
    one the ledger names, `Memory::in_place` answers the memory with no error, an in-place
    registration knows the page. **Fails on 2b40eb44 (53 disagreements, section 2), passes here.**
  * `the_kept_parts_of_a_split_view_never_leave_the_books`: at every step of an unmap of the
    middle of a view, the kept pages are in the lookup and in the ledger, their generations
    unchanged.
* `umem/tests/publication.rs` (umem's entry points, a title pool):
  `title_views_are_in_the_ledger_exactly_while_they_are_in_the_book` (single views across a chunk
  boundary, batches, replace, part of a view, the caller's own window not published, the pool
  destroyed), `the_parts_a_title_keeps_stay_in_the_ledger_while_their_view_is_made_again`
  (`title_keeps`, a freed page kept), `in_place_answers_from_the_book_and_the_ledger_together`
  (memory, hole, pending then in place, the ledger without the page or naming another one: the
  invariant is raised).
* Unit tests: ledger `title_views_are_published_by_page_and_recorded_by_extent`; derived
  `the_backings_of_a_range_are_those_of_the_position` (replaces `unknown_over`'s).
* Existing tests that exercise the change: `xmem_pool.rs` (random four-view agreement, the split
  with a freed page, P1-13 host failures midway, title threads mapping under GPU and CPU readers,
  the C0 check), vkback `memory_contracts.rs` (30, images in place through the renderer).

## 7. Results

No game run. On the RX 7800 XT, release builds:

* umem: 100 unit tests, 55 integration tests passed (0 failed, 5 ignored as before);
* vkback: 197 unit tests (3 ignored), `memory_contracts` 30 (1 ignored), `policy` 7 (file sizes,
  toggles), `live_contracts` 1, `budget_sites` 1, `vk_replay_cli` 5, vk-store 2: all passed;
* boxon-hle: 164 unit tests (3 ignored), `ledger_publication` 2, `xmem_pool` 6,
  `xmem_pool_pressure` 2 (1 ignored), `no_dll_planting` 1: all passed; `cargo check -p boxon`
  passes. `umem-unix` (the unix library, Wine) is changed like the in-process bridge and was not
  compiled here.

## 8. Remaining risks, said plainly

1. **Not validated in a run.** STRICT validation and the mapping calls' cost are to be measured
   (the ledger's page updates now run under umem's state lock: the same work as before, moved
   inside the lock title mapping threads and the renderer's short users share; `held pool_view`
   in the lock report is the number to watch). `in_place` takes the state lock as
   `memory_in_place` did, plus the registry's.
2. **The lookup is read "now", not at the owner's position.** Buffer views, fills and copies
   resolve an address with what the title has mapped when the renderer handles the event (C5's
   known gap: a CPU-immediate remap relies on the title having waited for its GPU work, checked
   by `gpu_work_check`). Not changed here.
3. **Write-back over a destination mapped after the event that writes it**: rule 32 at its
   registration, by the registry's positional rule. Not a race any more; whether the console
   semantics want it handled (the write lands in what the address shows when the GPU runs) is a
   decision to take when one is seen.
4. **Wine (not in process)**: the split still takes the whole view out of the book for a moment
   (`title_keeps` keeps the ledger right); that path cannot be run here and was not.
5. **Pages on a section of their own** (past the pool, a rule-32 error already): xmem publishes
   them; umem does not map them. Unchanged.
6. **boxon-gpu-vk's own range tables** (`title_umem_mapped`, `title_gpu_only_mapped`, sections.rs
   `views`) are told by xmem around the calls, as before: other tables of mapping facts (audit
   P0-1's remainder), outside this change.
7. **A host failure** leaves the host's view apart from the books (loud); the books now agree
   with each other in that state, which they did not.
