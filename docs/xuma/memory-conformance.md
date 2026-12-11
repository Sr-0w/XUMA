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

1. **Legacy in umem, candidates to delete with the old renderer.** No use in the render core,
   the bridge or the title side (by search): `cardcopy.rs`, `replica.rs`, `mattrack.rs`
   (about 2,400 lines with `inplace.rs`), `derived::apply_pending` (the queue-ordered-copy
   adapter: transitions of a queue-ordered copy carry the copy's event now, pass 2) and the kinds
   `WriteBack`, `BufferView`, `ExactHome`, `CardCopy`, `Replica`. Used by the title side too, so
   to be judged with it: `pagesync.rs` with the registry's `sync_written` /
   `over_pages_at_position`, and `inplace.rs`. `texpath.rs` stays. Nothing was deleted: vkback
   still compiles against all of it.
2. **D1** has no test (it needs 2^21 live pages).
3. **Boxon names.** `xmem.rs` (`crates/boxon-hle`) and `maporder.rs` (`crates/xuma-gpu-vk`) were
   changed by one call site each. The rename of `boxon-hle` to XUMA is not done here: it touches
   every crate of the runtime workspace and both other branches; to do in one commit on main.
4. **The C0 checks in a run.** Both halves are rule-32 errors a run will list if the title breaks
   its rule or if a class of access is noted that the title does not treat as a use (the
   inventory of the first non-STRICT run decides: `pages_changed_under_sent_work` in the
   renderer's report, and the two `C0:` kinds). Not run here: no game run is mine.
5. **The renderer loop itself** (events in, `Renderer` out) has no CPU-only harness: the
   scheduler is model-checked, the host's four functions (`renderer/hold.rs`, 60 lines) are not.

## What the main agent integrates

Pass 1 is in main (ae2dd64). Pass 2, commits of `xuma/memory-conformance` on top of it, in order:
1. `umem: the in-flight book checks work recorded after the title changed its pages` (umem
   `ledger.rs`, `inflight.rs`, the suite). Stands alone.
2. `umem: queue-ordered changes carry their own event` (umem `ledger.rs`, `derived.rs`,
   `crates/xuma-gpu-vk/src/maporder.rs`, the suite). Stands alone.
3. `xuma-render: the queues' scheduler, pure and checked against a model of the console's queue
   semantics` (`render/src/sched.rs`, `sched_tests.rs`, `lib.rs`). New files only.
4. `xuma-render: the renderer on the scheduler; the in-flight book fed` (`renderer/hold.rs`,
   `renderer.rs`, `renderer/diag.rs`, `parallel.rs`, `rt.rs`, `bin/xr-rt-probe.rs`,
   `vkback-bridge/src/lib.rs`). Needs 1 and 3.
5. The docs (this file, CONTRACTS.md C0).

To look at in the next run: the rule-32 kinds `C0: the title changed pages its sent GPU work
names, before the work was recorded` and `C0: the title changes pages its unfinished GPU work
names` (expected: none, if the title keeps the console's rule; any hit is a finding to read, not
to silence), the report's wait counters (`in flight` replaces `earlier GPU`), and that streamed
textures mapped by queue-ordered copies are filled again right after the copy's event (item 2).
No coordination with the shader branch.

## Pass 2 (2026-12-12): the in-flight book, the scheduler, the GPU tests

### The in-flight page book under the render core (C0)

**Is the check a contract worth keeping?** Yes, rebuilt. Evidence, from the code:
* XUMA is safe when the title keeps the console's rule (it waits for its fences before it takes
  away pages its sent work names): fences are answered only when the GPU completed the work
  before them (`on_signal` at the last submission's serial, the bridge's watcher).
* XUMA is **not** safe when the title breaks it, in one window: umem keeps pages bound for work
  recorded or submitted (`reader_reserve`, `binds.rs`), not for work it has not seen. Work sent
  and not recorded yet (the renderer behind the title; a queue held behind a wait, recorded many
  Executes later) reads the window after the unbind.
* The old book (`note` at record time, `over` asked at the title's call) saw only the safe half:
  work already recorded. The unsafe half was invisible by construction, and under the render
  core nothing was noted at all.

So the contract stays as a check, in two halves, both on the ledger's facts (CONTRACTS.md C0):
*changed after recording* (the title's call asks `inflight::over`), and *changed before recording*
(each note carries the position its work was sent at; at the seal the ledger's per-address history,
`Ledger::changed_after`, says which noted pages the title took away or replaced since).

What feeds it in the render core:
| Access | Where | Position |
|---|---|---|
| a list's buffers (vertex, index, indirect arguments and counts), labels, copies between title addresses, timestamps and resolves | `Tables::locate` (the one place the front resolves a title address): `note_here` | the list's Execute, set per list on the recording thread (`parallel.rs`: `inflight::recording(sent)`) |
| RT build inputs (vertices, indices, transforms, boxes, instances) | `rt.rs` `plan_build`: `note_at`, by the bytes each job reads for certain | the part's Execute (`plan_rt(.., sent)`) |
| held parts | the same, when they are recorded | the Execute that sent them (`sched::Run::sent`) |
| the seal | `Renderer::submit`, after `vkQueueSubmit`, with the submission's timeline value | |
| completion | the renderer's `retire`, and the bridge's fence watcher **before** it answers a fence | |

Not noted, on purpose: texture fills (the renderer's own reads for its copies: not work the title
sent; the derived registry follows their pages, C8) and the Present's submission (it reads no
title memory). Not seen: addresses a shader computes from data.

Defects found on the way:
| # | Defect | Root cause | Test | Fix |
|---|---|---|---|---|
| D15 | The title's fence could be answered while the book still held the work behind it: a title that frees right after its fence met `C0: the title changes pages its unfinished GPU work names` for nothing | the book was retired by the renderer at its next submission; the fence is answered by the watcher thread as soon as the timeline moved | by reading (two threads of the bridge) | the watcher retires the book before it answers a fence |
| D16 | The changes of a queue-ordered page-mapping copy were stamped with the events sent when the remapper applied them, not with the copy's own event: the copies over the destination were invalidated (and filled again) only when the renderer reached that later position, and the work that follows the copy read as sent before the change | the ledger stamps with the stream position at the call; the remapper runs long after the title sent the copy | `derived_generated_runs_match_the_model` (queue-ordered steps), the ledger's history check | `ledger::stamped_at(seq, ..)` around the remapper's application (`xuma-gpu-vk` `maporder.rs`); the registry applies a change stamped below earlier ones as soon as its position is reached, unless an earlier change of its address or page still waits |

Conformance: `sync_tests.rs` `work_recorded_after_the_title_changed_its_pages_is_told_at_the_seal`
(a generated title and work recorded at once, some events behind, or 200-600 steps later as a held
queue's is: the pages told are exactly those the title took away or replaced since the work was
sent); `ledger_tests.rs` checks `changed_after` for every address at five positions after every
generated call, queue-ordered stamps included.

Cost: the ledger keeps three changes per address that ever changed (56 bytes); a note is one hash
insert per page on the recording thread (as the old renderer's); a seal is one round of the
ledger's lock per submission and one lookup per page noted.

### The scheduler (`render/src/sched.rs`)

The hold logic is a pure module now: `Sched<W, P>` (queues, fences, label writes in flight, the
census), generic over the list type (`Work`: its label writes and value waits) and the host
(`Host`: read title memory, the GPU's progress, submit runs, answer a Signal, Present, say a queue
was given up). `renderer/hold.rs` is the renderer as that host (172 lines: the list adapters and
the six host functions).

Checked against a model of the console's queue semantics (`render/src/sched_tests.rs`):
* **exhaustively**: every stream of two queues with up to two events each (11 kinds of event:
  lists with value waits before and after label writes, a wait behind a write that does not meet
  it, two lists, an empty list, a Signal, two fence waits, a Present), in every interleaving, with
  one event of the title's CPU, the GPU or the owner (a store of three values, a CPU fence signal,
  a completion, a poll) at every place: more than 300,000 streams; every stream of three queues
  with one event each, every order, two such events: more than 1,000,000 streams;
* **generated**: 2,000 longer streams over three queues and two addresses, with a limit of 6
  Executes so that queues are given up.

The model follows what the title sent and the serial order the scheduler chose, and checks at
every step: each queue's calls, Signals and Presents run once, in the order sent, with the
position they were sent at; a value wait that runs holds for the value its address has at that
point of the serial order (label writes submitted before it, over title memory); a fence wait
passed was reached; **whenever the scheduler stops, no queue is held on a wait that is met**
(deadlock freedom under the console's rules: what the console could run is not held, so a stream
the console finishes is finished); a queue is given up only when its first wait stayed unmet past
the limit.

Defects of the hold logic the model found (all in the code it replaces):
| # | Defect | Test | Fix |
|---|---|---|---|
| D17 | A value wait behind a label write of the same submission, or of a submission in flight, that does **not** meet it was looked up in title memory, which may hold an older value that does: the list ran before its producer | `a_wait_behind_a_write_that_does_not_meet_it_holds`, the exhaustive runs | the wait reads the value of its place in the serial order: such a write holds the queue |
| D18 | A queue was given up `HOLD_LIMIT` Executes after it first held something, even when it moved from wait to wait all along: a queue never empty for 4096 Executes had its waits taken as met | `a_queue_that_keeps_moving_is_not_given_up` | the limit counts from the queue's last move |
| D19 | A queue past the limit was given up before its wait was looked at: a wait answered just then ran as given up, and every later wait of the queue with it | the generated runs (`given up after 0 Executes`) | only a queue that cannot move is given up |
| D20 | A list without calls held behind a wait never left the queue (nothing to submit read as "cannot move") | the exhaustive runs (the empty list of the alphabet) | parts without a call left go |
| D21 | A Signal, a fence Wait or a Present arriving on a held queue did not look at the held work again: a wait met meanwhile (a store of the title's CPU) stayed held until another event | the exhaustive runs (`queue is held though its next item could run`) | every event ends with a release |

### GPU tests rerun (agent windows, the GPU lock held)

| Suite | Before pass 2's changes | After them |
|---|---|---|
| umem `contracts` / `contracts_ext` / `publication` / `sparse_mode` / `gpu` / `budget` | 4 / 7 (2 ignored) / 2 / 17 (1 ignored) / 12 / 2 passed | the same, all passed |
| umem `cardcopy` / `replica` / `mattrack` | 6 / 3 / 6 passed | not rerun |
| vkback `memory_contracts` | 46 passed, 1 ignored (T13's model) | 46 passed, 1 ignored |
| boxon-hle `xmem_pool` | 6 passed | 6 passed |
| vkback `policy`; xuma-render lib (the scheduler's checks among them) | | 7 passed; 57 passed |

### Coordination (pass 2): files of other owners touched

* `render/src/sched.rs`, `render/src/sched_tests.rs` (new), `render/src/lib.rs` (one line).
* `render/src/renderer/hold.rs` (rewritten on the scheduler), `render/src/renderer.rs`
  (the `waits` / `held` / `fences` fields become `sched`; the Signal, Wait, Present, FenceSignal
  and Written arms call it; `submit_parts(parts, sent)`; the label loop after `submit` is the
  scheduler's; `Tables::locate` notes; `submit` seals; one counter in `ignored`),
  `render/src/renderer/diag.rs` (the report's wait counters), `render/src/parallel.rs`
  (`ListJob::sent`), `render/src/rt.rs` (`plan_build(.., sent, ..)` notes its inputs),
  `render/src/bin/xr-rt-probe.rs` (the new argument).
* `vkback-bridge/src/lib.rs`: the watcher retires the in-flight book before a fence.
* `crates/xuma-gpu-vk/src/maporder.rs`: `stamped_at` around the remapper's application.
Not touched: `renderer/census.rs`, `renderer/placed.rs`, `images.rs`, `fill.rs`.
