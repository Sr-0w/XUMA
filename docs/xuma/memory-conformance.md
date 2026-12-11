# Memory and synchronisation conformance (branch `xuma/memory-conformance`)

The permanent conformance suite of XUMA's memory model and what it found. CPU only, independent
of any title, reproducible. It changes with the code.

## How to run

```
cd runtime/greenfield
cargo test --release -p umem --test conformance
```

* Every generative test runs a fixed list of seeds; a failure prints the seed, the step, the last
  operations and the command that reruns it.
* `XUMA_CONFORMANCE_SEED=0x1234[,0x5678]`: these seeds instead of the fixed ones.
* `XUMA_CONFORMANCE_RUNS=n`: `n` more seeds drawn from the clock (printed on failure).
* `XUMA_CONFORMANCE_STEPS=n`: steps per seed.

## Coverage

| Part | Files (`umem/tests/conformance/`) | Checked against |
|---|---|---|
| Page ledger (C0) | `ledger_model.rs`, `ledger_tests.rs` | A model of pages by physical identity (a birth no other page has), of what each address shows, of the extents and of every transition. Generated calls of every writer (the title's allocate, free, map, unmap; umem's publications of title views and of committed memory; the extents), valid and refused; after each call the return value, every transition (order, generation, stream position) and the whole state are compared. Also run from a ledger whose numbers ran out (numbers taken from the free runs). |
| Derived registry (C1, C5, C8) | `derived_tests.rs` | A title that maps, remaps, aliases, recycles, frees and writes its pages while it runs ahead of the renderer, and an owner that registers objects (strict, over holes, behind pending changes), reports writes and advances its position. The model keeps what each address showed at the owner's position by physical identity, and the physical bytes of each write. Checked at every advance: the set of objects told `Mapping` is exactly the set whose memory changed; an object registered before a write of its bytes is told (no missed content), one told was reached by a write, the cause is the strongest writer, `whole` only when exact writes cover every byte; `pending_over`, `backings_at_position`, `other_addresses_at_position`; the registry's own indexes. Also run with page numbers reused. |
| Batch front (streaming.md 2, 5) | `derived_tests.rs` (`batched_...`) | Copies added and cancelled between settles while the generated world runs: one arm call per settle, made before any registration, with the releases first; the copies it registers behave as copies registered one by one. |
| Budget (C4) | `sync_tests.rs` | Generated charges, releases, releases after GPU use and timeline reports (ahead, or an older reading) against a model: a charge is accepted exactly within its heap's limit; bytes released behind a timeline value stay booked until the timeline passed it; per account, per heap, room. |
| In-flight book (C0/C4) | `sync_tests.rs` | Pages named by recorded work are recorded until the seal, submitted until the timeline passed their serial, nothing afterwards. |
| The process's books under threads | `concurrent_tests.rs` | Two title threads (allocate, alias, unmap, free), a writer reporting writes and the renderer's thread (batches settled, advances, unregistrations) on the process's own ledger and registry, with the locks production takes: nobody waits for ever, both books keep their invariants throughout, and at the end a copy still valid shows at each address the page of its registration. |

## Defects found and fixed

| # | Defect | Root cause | Test | Fix |
|---|---|---|---|---|
| D1 | A page number past the title's 21 bits could be given out once the low numbers are all taken | `Ledger::take` counted committed memory's internal numbers (above the limit) among the used ones, so a free run could end past the limit | none (needs 2^21 live pages; hardening) | only the title's numbers are counted |
| D4 | A free naming a page twice panicked under the ledger's lock; a free of a page freed already and still shown made a second `Freed` for its views | `free_any` checked that each number was known, not that the title still owned it nor that it was named once; the list is the title's | `a_free_naming_a_page_twice_or_a_freed_page_is_refused_whole`, the generated runs | refused whole (`UnknownNumber`), nothing changed |
| D5 | `split_extent` with a cut outside the extent made the extent grow or move to the cut's bounds, over addresses showing nothing | the empty intersection was not handled (`cut_extent` did) | `a_split_outside_the_extent_changes_nothing`, the generated runs | nothing changes |
| D6 | `show_extent` over a backing no page has recorded the extent over an address showing nothing (the ledger's own check failed after a refused page) | pages were shown one by one and the refusals returned beside a recorded extent | `an_extent_over_an_unknown_backing_is_refused_whole`, the generated runs | refused before anything changes; the signature returns the freed backings only (xmem's caller follows) |
| D7 | A refused `show_committed` (unaligned address) left a committed page in the ledger, shown nowhere | the page was made before the address was checked | the generated runs (`17 pages, the model holds 16`) | the address is checked first |
| D2 | A page that took the number of a page that left, shown at the same address between two positions of the owner, read as "the same page": the object made from the first one stayed valid over other bytes | the registry compared page numbers; numbers are given out again once the title's 21 bits ran out (2^21 pages allocated) | `a_page_with_the_number_of_one_that_left_is_another_page`, the generated runs past the limit | the registry compares births |
| D3 | A page the title freed, hidden and shown again at its address between two positions, left the objects made from it valid (reachable without number reuse: the generated runs on a fresh ledger hit it) | only the last change of an address in a batch was looked at; the `Freed` before it was lost | `a_freed_page_shown_again_at_its_address_is_a_change`, the generated runs | the pages freed in the batch are kept; an address that shows one changed |
| D8 | `backings_at_position` answered `None` (or another page's backing) for a page that left the ledger after the owner's position | the backing was looked up by number in the ledger as it is now | `the_backing_of_the_position_is_that_of_a_page_gone_since`, the generated runs (every seed) | the pending change carries the backing |
| D9 | **A reported write was not told to an object** made from the page through a view that was hidden when the write was reported and shown again (same page) before the owner's next position: the copy kept old bytes for good | a write was expanded, at its report, to the addresses showing the page then; objects were matched by address | `a_write_reaches_the_object_at_a_view_hidden_and_shown_again`, the generated runs | a write names the physical page (birth) and the offset; objects are found by the page they were made from when the write is applied (`by_page`), at any address. Holes (no page): by address, as before |
| D10 | (render core) A copy registered again after an identity change asked its guard a second time; the guard layer counts ranges per block, the one release at the copy's end left the blocks guarded for good (every later store there faulted and was reported to nobody) | `reach` called `register`, which arms | by reading; the batch's arm list is checked by `batched_registrations_and_guards_match_the_model` | the re-registration goes through the batch without a guard request |
| D11 | (render core) A queue held behind a value wait stayed held until the title's next event: a store by the title's CPU sends none, and the title may itself be waiting for that queue | held work was looked at again only when an event arrived (`rx.recv()`) | by reading (no CPU-only harness of the renderer loop) | `Renderer::holding` / `poll_held`; the loop polls every millisecond while a queue is held |
| D12 | (render core) A GPU label write answered value waits for good: a wait placed after the title's CPU had stored another value at the address read as met by the old GPU write | `WaitCensus::labels` kept the last submitted value of each address for ever | `renderer::hold::tests::a_label_write_answers_waits_only_while_in_flight` | `Labels`: a write answers only while its submission is in flight; once completed, title memory is read |
| D13 | Budget: bytes released behind a timeline value already passed stayed booked when `retire` was called with an older reading of the timeline than the last one | `retire` compared with its argument, not with the highest value reported | `budget_generated_charges_match_the_model` (seed 0x1 step 1451) | compared with the highest value |
| D14 | In-flight: a batch sealed with a serial the timeline already passed read as submitted until the timeline moved again | `seal` filed it whatever `done` was | `inflight_pages_follow_recorded_submitted_completed` (seed 0x1 step 29) | such a batch completed: not filed |

**Placed textures "registered over pages nobody knows".** Not an ordering defect of the ledger:
the record is named in stream order (`ViewPlaced`, at the title's call), the transitions carry the
stream position of the mapping, and the rule-32 detail says "page shown after the position": the
title names a view of an address before it maps the pages (a view is an address on the console;
its streamed textures are views of reserved address space, backed later). The defect was the
caller's: the render core registered its copies strictly. They are registered **over holes** now,
as the old renderer's copies were ("at its fill, over holes", memory-derived.md 2): the copy is
told `Mapping` when the pages appear at the renderer's position and is filled again then. What the
suite checks of it: a registration behind a pending `Shown` snapshots "nothing", and the advance
that reaches the `Shown` invalidates it (`derived_generated_runs_match_the_model`, registrations
behind pending changes: more than 100 per run).

New in the ledger: `Page::born` and `Transition::born`, a page's birth (a count no other page
has). Numbers are given out again once the title's 21 bits ran out (after 2^21 pages allocated,
128 GiB of allocations: reachable in a long session), backings at every free. A consumer that must
know "the same page" compares births.

## Mechanisms rewritten, and their cost

* **Registry, pending changes indexed** (`derived.rs`). What an address or a page was at the
  owner's position (`seen`, `views_at_position`, `pending_over`, the "registered behind" count)
  scanned every pending change, for every page of every registration and write: with the title
  thousands of transitions ahead (scene loads), a registration cost pages x pending. Two indexes
  (`pending_at` by address, `pending_of` by page) make each lookup O(1); the first pending change
  leaves all three together.
* **Registry, one batch applied in linear time.** `apply` looked every written object up in
  vectors (told, going, strongest writer): quadratic in the writes of a batch. Hash sets and one
  record per object.
* **Writes by physical page** (D9): one pending record per page written, instead of one per view
  of the page; no view list is read at the report.
* **Batch front** (`umem/src/regbatch.rs`): `Batch::add / cancel / release_guard / settle`. One
  arm call and one registry round per settle, instead of one of each per texture on the
  renderer's thread (vk309: 123 us and 46 us a texture; with the render core, scene loads held the
  renderer past the title's frame watchdog). See "What the main agent integrates".

## Coordination

Changes in files other agents own, each in a commit of its own, minimal and separable:
* `render/src/renderer/copies.rs` (new) and `render/src/renderer.rs`: the copies' registration
  moved out of `renderer.rs` (`register`, `reach`, new `settle_copies`) and onto the batch:
  `register` adds to `Renderer::copies`; `settle_copies` runs in `submit_parts_inner` right before
  the fresh images' fills and at the end of `reach`; `gone` cancels a copy that was not settled,
  else unregisters it and queues the guard's release. `renderer.rs` was over the 1500-line policy
  limit on main (1504); it is 1471 now.
* `render/src/renderer/hold.rs`, `renderer.rs` (three lines), `vkback-bridge/src/lib.rs` (the
  render core's loop): `Labels`, `holding`, `poll_held` (D11, D12).

* xmem (`crates/boxon-hle/src/modules/vk_hle/xmem.rs`): `view_insert` follows `show_extent`'s new
  return value (one line).

## Guarantees the suite gives (and their limits)

* **Ledger.** For every generated sequence of calls: one page per backing; a refused call
  changes nothing; every transition is recorded once, in order, with the page's generation and
  birth; a freed page stays until its last view goes; title numbers stay below the title's 21
  bits and never name two live pages.
* **Registry.** At every position of the owner: an object is told `Mapping` exactly when one of
  its addresses stopped showing the physical page of its registration (numbers and backings
  reused included); no write of an object's bytes reported after its registration goes untold,
  whatever address the writer used and whatever the views did in between; nothing is told that no
  write reached.
* **Batch front.** One guard call per settle, before the registrations; a copy that ended before
  its settle is neither registered nor guarded; a settled copy behaves as one registered alone.
* **Reuse after the GPU.** Budget bytes released behind a timeline value stay booked until the
  timeline passed it; in-flight pages are recorded, submitted, then nothing.
* **Threads.** The lock order registry -> ledger holds under two title threads, a writer and the
  renderer; both books keep their invariants.

Limits, declared:
* The suite is CPU only. umem's GPU-side mechanisms (sparse binds and their ordering, the title
  window, chunk retirement in `binds.rs`, the OS views in `os_win.rs`) are covered by the older
  GPU tests (`umem/tests/contracts*.rs`, `sparse_mode.rs`, `publication.rs`, memory-tests.md), not
  here; they were not run in this work (the GPU belonged to the game runs).
* The registry's model takes the stream positions as the ledger stamps them; whether the title
  side counts its events as the renderer numbers them is the title side's contract (xuma-gpu-vk
  `record.rs`), not checked here.
* A copy registered while a remap of its address is pending is labelled with the page of the
  renderer's position and filled from what the CPU sees now (the later page); it is filled again
  when the position reaches the remap. Between the two, work of the earlier events samples the
  later bytes: inherent to reading title memory late (`pending_over` tells an owner that wants to
  decline); not changed here.
* The render core's hold logic (`renderer/hold.rs`) is tested only in its pure parts (`Labels`,
  the compares). A model-checked scheduler needs the hold logic separated from the renderer
  (open item 2).

## Open items

1. **The in-flight book is not fed by the render core.** `umem::inflight::note` and `seal` are
   called by the old renderer only; the render core calls `retire` alone. The title side's check
   that the title does not change pages its unfinished GPU work names (`xuma_gpu_vk` lib.rs,
   `gpu_work_check`, C0) therefore sees nothing under `XUMA_RENDER=1`. The front (`front.rs`,
   where a list's accesses to title memory are set up) must note them and `submit` must seal with
   its serial; or the check is dropped with the old renderer, said in CONTRACTS.md. The main
   agent's files.
2. **Hold logic as a pure scheduler.** `execute` / `runnable` / `release` decide queue order from
   value waits, fence waits, signals and presents, inside `Renderer`. Separated behind a small
   executor trait (read a value, submit parts, signal, present), it can be checked exhaustively
   against a model of the console's queue semantics (every interleaving of two or three queues
   on a small stream). Not done: it rewrites a file the main agent changes daily.
3. **Legacy in umem, candidates to delete with the old renderer.** No use in the render core,
   the bridge or the title side (by search): `cardcopy.rs`, `replica.rs`, `mattrack.rs`
   (about 2,400 lines with `inplace.rs`), `derived::apply_pending` (the queue-ordered-copy
   adapter) and the kinds `WriteBack`, `BufferView`, `ExactHome`, `CardCopy`, `Replica`. Used by
   the title side too, so to be judged with it: `pagesync.rs` (the guards' synchronisation
   marks) with the registry's `sync_written` / `over_pages_at_position`, and `inplace.rs`.
   `texpath.rs` stays (the render core reports to it). Nothing was deleted here: vkback still
   compiles against all of it.
4. **D1** has no test (it needs 2^21 live pages).
5. **GPU tests not run** after these changes: `umem/tests/contracts.rs`, `contracts_ext.rs`,
   `publication.rs`, `sparse_mode.rs`, `gpu.rs`, `budget.rs`; vkback's `memory_contracts.rs`; the
   runtime's `xmem_pool.rs`. None of their paths changed except through the ledger's refusals
   (D4, D6) and the registry's write matching (D9).
6. **Boxon names.** `xmem.rs` was changed in `crates/boxon-hle` (one call site). The crate's
   rename to XUMA is not done here: it touches every crate of the runtime workspace and the two
   other agents' branches; to do in one commit on main when both branches are in.

## What the main agent integrates

Commits of `xuma/memory-conformance`, in order (rebased on main at 454aeb6):
1. `umem: conformance suite, the page ledger against a model; five ledger defects fixed`
   (umem `ledger.rs`, xmem's `view_insert`, the suite).
2. `umem: the derived registry against a model; four defects fixed, writes by physical page, a
   batch front` (umem `derived.rs`, `regbatch.rs`).
3. `umem: a settled batch returns each copy's range with its registration`.
4. `xuma-render: copies registered and guarded by the batch, over holes` (`renderer/copies.rs`,
   `renderer.rs`). **To measure in the next run:** `register_us` in the renderer's report at a
   scene load (it was the per-texture guard call and registry locks), and that the rule-32 kind
   `derived: an object registered over title pages nobody knows` is gone for texture copies.
5. `xuma-render: label writes answer waits only while in flight; held queues polled between
   events` (`renderer/hold.rs`, `renderer.rs`, `vkback-bridge/src/lib.rs`).
6. `umem: conformance of the budget, the in-flight book and the process's books under threads`.

1, 2, 3 and 6 touch umem and the suite only and can go first. 4 and 5 are the call-site changes
in the render core; each stands alone on top of 1-3. No coordination with the shader branch is
needed (nothing in `vkshader` or the translator's conventions changed).

Call-site contract of the batch, for any later owner: `add` when the copy is made; `settle`
before the fills of the copies added are recorded, and again after re-adding copies whose
registration ended while they stay in use (no window without a registration); `cancel` at a
copy's end, and if it answers false, `unregister` + `release_guard`.
