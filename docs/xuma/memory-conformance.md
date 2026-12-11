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
