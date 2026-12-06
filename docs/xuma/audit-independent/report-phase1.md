# Independent memory-architecture audit: phase 1 (preliminary, code only)

Date: 2026-12-06. Branch `xuma/audit-independent`. Inputs: `brief.md`, `contracts-statement.md`, and
the source under `runtime/` only. No other document, no git history, no run log was read before this
report was committed. Nothing was built or run; every statement below comes from reading code.

Method and limits. The chain is about 100,000 lines. I read in full or in large part: umem
`ledger.rs`, `inflight.rs`, `timeline.rs`, `binds.rs`, the registry core of `derived.rs`, the
mapping/pool/free paths of `lib.rs` and `mapping.rs`, `homes.rs` (migration), `budget.rs`
(`allocate_memory`), `loud.rs`; boxon-hle `xmem.rs` (allocation, free, map, unmap, alias, write
paths), `umem.rs` (pool allocator); boxon-gpu-vk `maporder.rs`, `fence.rs`, `queue.rs` (signal,
present gate, page mappings), `vklive.rs` (fence watcher); vkback `submit.rs`, `maporder.rs`,
`live.rs` (Execute path, remaps), `derived.rs` (`derived_reach`), `refresh.rs`, `hwrt.rs` (keeps,
graves, placement); vkback-bridge (fence watcher, intake). Three areas (DirectStorage and write
reporting; renderer-side derived resources; budget and tests) were first read by parallel passes of
the same auditor under the same restrictions; I re-read the code behind the findings I rank P0 and
most P1 (marked "verified"). Findings marked "single pass" rest on one reading and carry their line
numbers so they can be checked. Line numbers are those of this worktree.

Status vocabulary: **demonstrated** (a concrete path is shown in the code), **plausible** (the
mechanism is in the code, the trigger depends on what the title does), **hypothesis**.

---

## 1. Reconstruction of the architecture

### 1.1 Components and what each one actually owns

| Fact | Where it lives (real owner) | Other holders of the same fact |
|---|---|---|
| Title page numbers, backing, generation, views per page | `umem::ledger::Ledger` (global mutex) | see next rows |
| What each title address shows for the CPU (views, placeholders) | boxon-hle `xmem.rs` `PHYSICAL: Physical { views, holes }` + Windows itself | ledger `at` index (updated by `views_shown`/`views_hidden` as a *mirror*, `xmem.rs:954-1002`) |
| Section behind a backing, section lifetime | `xmem.rs` `SECTIONS` (refcount per allocation call) | ledger (page presence) |
| What each title address shows for the GPU (sparse binds) | `umem::Memory::state` (`maps`, `chunk_maps`, `pools[].backing`, `pending`, `stale`) + lock-free `Lookup` | ledger; xmem `viewspace` |
| Where a pool page's bytes are (RAM chunk or VRAM page) | `State::moved` / `pinned` / `PARKED` (`homes.rs`), opt-in | ledger says `Backing::Pool(offset)` regardless |
| Pool offset allocator | boxon-hle `umem.rs` `PagePool.free` | umem `PoolState.backing` (chunks) |
| Order of binds vs GPU work | `binds.rs` `Order` (bind timeline, `reader_submitted`, `reader_reserved`) | none |
| Retirement of memory | umem `graveyard`, `retiring`, `dev_graveyard` | budget "retiring" bookings (separate release point) |
| Derived objects and their validity | `umem::derived::Registry` (from ledger transitions + `wrote`) | vkback `TexWatch` (`by_title`, `by_dev`, dirty/forced/deferred), `placed_ids`, `srclife` sweeps, hwrt `map` |
| Recorded / submitted / completed GPU work per page | nothing in production (`inflight.rs` is a diagnostic, off unless `XUMA_E4=1`) | |
| Title stream position | boxon-gpu-vk `record::stream_position` (count of events sent), read through `ledger::stream_position()` | renderer `cur_seq` |
| Budget | `umem::budget::Accounts` (books) | umem `held/used` atomics + `can_grow`; vkback `residency.rs` lines; HLE constants |

### 1.2 Data flows

* **Allocation**: `XMemAllocatePhysicalPages` creates a Windows section for every call, asks the
  HLE pool allocator for a chunk-rounded range of pool offsets (`pool_alloc`), and asks the ledger
  for numbers with `Backing::Pool(offset)` or, when the pool refuses, `Backing::Section`.
* **Map** (`XMemMapPhysicalPages`, scatter, `map_alias`): under `PHYSICAL`'s lock: lookup of every
  page, `unmap` of the destination (whole views are taken away, the parts outside the range are
  mapped again), then `map_runs`: Windows placeholder operations, umem `pool_view*` (CPU view +
  queued sparse bind), then `views_shown` (ledger), then the watch hooks, then `physical.views`.
* **Bind ordering** (`binds.rs`): binds are queued under umem's state lock, numbered into batches
  (`prepare`), sent by the `umem-binds` thread. A batch with an unbind/overwrite waits for the
  previous batch and for the renderer's timeline at `reader_submitted` (the last value *submitted*
  when the batch was prepared); every renderer submission waits for the last batch prepared before
  it (`submit_wait`, one step under the state lock). On the AMD Windows driver the batch's waits are
  met on the CPU by the sender thread before `vkQueueBindSparse` (`binds.rs:648-658`).
* **Lifetimes**: freed chunk pieces and chunks wait for the unbinding batch and for
  `reader_reserved` (the highest serial recorded so far); vkback images, temps, exact homes and RT
  graves wait for `serial <= timeline done`.
* **Title fences**: `Signal` is an event; the renderer associates it with the serial submitted
  before it; a watcher thread answers it when the Vulkan timeline reaches that serial.
* **Queue-ordered page-mapping copies**: registered at the call, released by the renderer at their
  queue position after earlier submissions went to the GPU queue, applied by a remapper thread
  (CPU views and binds together), the queue holds later work until done (5 s limit).
* **Identity changes to derived objects**: ledger transitions (stamped with the title's stream
  position at the ledger call) are drained by the registry and applied when the renderer's position
  reaches them (`advance(cur_seq)` at each Execute/Present), except after a queue-ordered copy where
  everything pending is applied (`apply_pending`).
* **Content changes**: three channels (DirectStorage direct `wrote`/`wrote_pages`; exact notes
  through the event stream to `wrote_at(cur_seq)`; page-guard block notes to `TexWatch` only).
* **Present**: the title's Present returns once the renderer published the frame `depth` back
  (`present_gate`, polling every 200 us).

### 1.3 What is sound

* The bind/submission total order is carefully built: `submit_wait` publishes the reader value and
  takes the bind number in one step under the state lock; a pure bind never waits for the reader;
  the number/dirty-flag publication order is argued and tested. I found no cycle between the bind
  timeline and the reader timeline.
* Reuse of freed chunk memory is gated on real completion (`reader_reserved` + unbinding batch),
  not on frame counts. vkback's own image/temp/home retirement is by serial.
* A map call with an unknown page number refuses before touching the destination.
* Title fences are answered from the Vulkan timeline, not at the call.
* The registry's model (snapshot of page per address, transitions in order, content versions) is
  coherent in itself and has a randomised model test.

---

## 2. Findings

### P0

#### P0-1. The page ledger is not the memory authority: four books of mapping facts, the ledger is a mirror, and disagreement is not an error (verified, demonstrated)

* **Where**: `xmem.rs` `Physical` (761-781), `views_shown`/`views_hidden`/`ledger_divergence`
  (954-1002), `map_alias` (1799-1866, resolves its source through `physical.slice_at`, not the
  ledger), `unmap` (2956-3090); umem `lib.rs` `State` (361-417: `maps`, `chunk_maps`, `pools`,
  `moved`, `pinned`, `stale`), `insert_mapping_with`/`carve_with` (1287-1380); `ledger.rs` whole
  (states are `Owned`/`FreedShown` only); `inflight.rs` (diagnostic); vkback `texwatch.rs`
  (`by_dev`, single pass).
* **Contract**: C0 (one record, one ledger, "no component keeps its own mapping fact", states
  `Free -> Owned -> Retiring(serial) -> Free`, leases, CPU/GPU views, recorded/submitted/completed
  tracking with generations), C1.
* **Mechanism**: the decisions are taken from xmem's `Physical` and umem's `State`; the ledger is
  told afterwards. The ledger has no `Retiring` state, no lease, no notion of GPU view or of
  submissions; retirement lives in umem's `retiring`/`graveyard` keyed by chunk offsets; in-flight
  work per page is not tracked in production. When the ledger and xmem disagree, `ledger_divergence`
  logs a rate-limited `tracing::warn!` ("the mirror goes at the end of M1") and, for "view shown",
  `break`s, leaving the remaining pages of the view unrecorded (`xmem.rs:972-978`). `Ledger::check`
  and `Registry::check` are called only from unit tests. Everything derived (invalidation, content
  fan-out through `p.views`) depends on the mirror being right.
* **Scenario**: any path in which `map_backing` refuses (for instance `UnknownBacking` after a free
  raced with a map, or the section fallback mixing with the pool): xmem and umem map the view, the
  ledger does not know it; derived objects over it are registered "over unknown pages", writes
  through it are not fanned out to its aliases, an unmap produces no transition. A STRICT run
  passes.
* **Consequence**: C0 is not implemented; coherence between Windows, Vulkan and the books is by
  parallel update, not by construction; a divergence is silent under STRICT.
* **Correction**: make the ledger the only holder: a transaction API (`map`, `unmap`, `free`,
  `migrate`) that returns the OS and bind operations to perform and is committed or rolled back with
  them; delete `Physical.views` (derive it from the ledger), make umem's `maps` a cache keyed by
  ledger generation; `Retiring(serial)` and leases in the ledger; divergence through `loud`.
* **Test**: an integration test that drives the real `XMem*` entry points on the pool path with
  random map/alias/unmap/free and asserts after each call: ledger == Windows (`VirtualQuery`) ==
  umem lookup == sparse binds (read back through the window), with `Ledger::check` in STRICT.

#### P0-2. One transition, three clocks: CPU view at the call, GPU binds at "whatever the renderer had submitted", derived objects at the title's stream position; the precondition that would make them agree is not checked (verified, demonstrated design; corruption plausible)

* **Where**: umem `binds.rs` `prepare` (595-601: `after = reader_submitted`), `queue_bind`;
  `ledger.rs` `record` (287-294: stamp = `stream_position()` at the ledger call); umem `derived.rs`
  `advance` (280-294); xmem `map`/`unmap` order of effects; `xmem.rs` `gpu_work_check` (3178-3186)
  and `inflight.rs` (off unless `XUMA_E4=1`, a lower bound by its own header).
* **Contract**: C0 ("takes effect ... for the GPU between the submissions that hold events before
  and after it"), C5 ("CPU-immediate remaps rely on the title having waited for its GPU work").
* **Mechanism**: for a CPU-immediate remap at stream position S while the renderer is at event
  R < S: (a) the sparse unbind/bind waits only for renderer work already *submitted*; lists of
  events in (R, S) are recorded and submitted later and see the new mapping (or a hole: sparse
  residency without a strict non-resident guarantee); (b) the derived registry keeps objects made
  from the old pages valid for exactly those events; (c) the ledger stamp is taken at the ledger
  update, which happens after the bind was queued and outside any lock shared with the event
  stream, so the stamp itself is racy against events sent by other title threads. Texture copies
  therefore show the old pages while buffer views through the window show the new ones, for the
  same events. This is harmless only if the title never changes pages that events it already sent
  still name. That precondition is the contract's own reliance, but the only instrument that tests
  it (E4) is off by default, is a declared lower bound, and reports through `tracing::warn!`.
* **Scenario**: renderer lagging by N events (streaming); the title's streaming thread recycles a
  page whose last use is in an Execute the title sent but did not wait on. On the console the GPU
  queue is short and the engine's own fence discipline covers it; here the gap is the renderer's
  lag, and nothing detects the case.
* **Consequence**: work reads memory from the future of its stream position (other texture's
  pages, holes) with no rule-32 error; the same event sees two different mapping states depending
  on the access path.
* **Correction**: one position for one transition: the bind batch of a transition is released at
  the transition's stream position (as queue-ordered copies already are), or the CPU call takes a
  lease conflict on recorded-not-completed work naming the page (C0's lease rule) and that conflict
  is rule-32. In-flight tracking must be production, complete for declared accesses, and loud.
* **Test**: contract test with the renderer held R events behind: Execute naming page P at A,
  remap A, release the renderer; assert the Execute read the old page through every path (copy,
  window, in-place image), or that a rule-32 error is raised at the remap.

#### P0-3. A stale GPU copy can be written back over newer CPU-written title bytes; CPU stores into the memory of a GPU-written texture are dropped (single pass for texback/texwatch lines; refresh.rs 47-66 verified; demonstrated path, trigger plausible)

* **Where**: vkback `refresh.rs` `title_written` (47-66: guard reports over a GPU-written copy are
  "not applied", printed with `eprintln!`), `texwatch.rs` `written` (416-421, 443-447),
  `texback.rs` (44-47, 126-132, 151-205: a slot *read* of an unordered view counts as a write and
  re-tiles the host copy into title memory at list end; kinds are four hard-coded
  width/height/format triples).
* **Contract**: C8.2 ("a writer that cannot report is a gap listed here, never a silent path"),
  C8.7, C1, C3; brief: universal, not title-specific.
* **Mechanism**: GPU-written textures live in copies (the declared C1 gap). A CPU store by the
  title into their memory is seen only at guard-block granularity and discarded for such copies.
  For the written-back kinds, the next list that merely reads the texture's unordered slot writes
  the unchanged host copy back over the CPU's bytes.
* **Scenario**: the title initialises or patches a simulation texture from the CPU, then runs a
  compute pass that reads it through an unordered view. Console: the pass sees the CPU bytes. Here:
  the pass sees the old copy and title memory is overwritten with it.
* **Consequence**: title memory content differs from the console (corruption of title-visible
  state), no rule-32 error. The hard-coded kind table means every other GPU-written texture never
  reaches title memory at all.
* **Correction**: GPU-written textures become the pages themselves (in place), or CPU writes over
  them are tracked exactly; until then a guard report over a GPU-written copy is rule-32 and
  write-back writes only what the GPU wrote. Remove the kind table.
* **Test**: CPU-write a pattern into a written-back texture's memory, run a list that only reads
  it through an unordered view, wait on the fence: the pattern is in title memory and was what the
  GPU read.

### P1

#### P1-1. Reported writes are head-of-line blocked behind later-stamped transitions (verified, demonstrated)

* **Where**: umem `derived.rs` `advance` (280-294), `wrote_except` (437-459, `push_back`),
  `wrote_at` (579-583); callers vkback `refresh.rs:75-79`, `derived.rs` `derived_gpu_wrote`.
* **Contract**: C8.4.
* **Mechanism**: `pending` is one FIFO and `advance` stops at the first entry whose stream is above
  the position. Notes from the event stream are pushed with `stream = cur_seq` (the renderer's
  position, in the title's past) behind transitions already drained with the title's current,
  later position. They wait until the renderer reaches those transitions. The unit test
  `changes_are_applied_in_order_behind_one_not_reached` encodes this as intended.
* **Scenario**: renderer at 100, title at 150 and mapping (always, while streaming). A
  `WRITTEN_EXACT` at event 101 over texture T is applied only at event 150: Executes 102..149 draw
  T stale. T is not marked stale, so `derived_check_stale_uses` raises nothing.
* **Correction**: order `pending` by (stream, seq) or keep position-stamped reports apart; apply
  every entry with `stream <= position`.
* **Test**: registry test: drain a transition at stream 9, `wrote_at(.., 5)`, `advance(5)`: a
  Content notification is expected. Integration: title ahead of the renderer.

#### P1-2. A texture that was the destination of a GPU copy/resolve leaves the watch and is never told again, of writes or of remaps (verified, demonstrated path; trigger plausible)

* **Where**: vkback `refresh.rs` `gpu_wrote` (37-43), `derived.rs` `derived_reach` (224-246:
  `Some(Owner::Copy(id)) if self.texw.watched(id)`, else `_ => {}`; 257-279: registration removed,
  nothing done unless `behind` or `watched`).
* **Contract**: C8.3, C8.4, C8.5, C5.
* **Scenario**: a sampled texture at A receives one `CopyTextureRegion`; later the title streams
  new data into A, or recycles A's pages for a texture of the same description. The image and its
  placed key stay; it shows the previous content indefinitely; it is neither in `stale` nor in the
  registry.
* **Correction**: one owner of copy validity (the registry). `gpu_wrote` marks GPU authority, it
  never unsubscribes; an identity invalidation always drops or refills.
* **Test**: fill, copy into T, `derived::wrote` over T, `derived_reach`: forced refill or rule-32.
  Same with a remap.

#### P1-3. Mapping changes are also reported as exact content writes and fan out to every alias (verified, demonstrated; overwrite of a GPU-written copy plausible)

* **Where**: boxon-gpu-vk `watch.rs` `title_memory_remapped` (2188-2192) and
  `title_memory_unmapping` (2199-2201) call `live_note_exact`; umem `derived.rs` `wrote_except`
  (444-449: one pending content change per view of the page).
* **Contract**: C8.1 (an alias made or removed elsewhere changes nothing at the other address),
  C8.7.
* **Mechanism**: the registry already receives the identity transition; the hook adds a content
  write (`by_gpu = false`) which reaches every other view of the page. A GPU-written copy at
  another view is then force-refilled from title memory.
* **Scenario**: page P backs a render-target copy at A; the title's page recycler maps P at B as
  well (the transient alias the ledger explicitly supports): the copy at A is refilled from title
  memory, over the GPU's results.
* **Correction**: identity belongs to ledger transitions only; remove the exact note from the
  remap/unmap hooks.
* **Test**: exact-only copy at A, alias its page at B through the production hooks,
  `derived_reach`: zero content invalidations at A.

#### P1-4. CPU writes seen by the guards bypass the registry; `TexWatch` keeps its own address and backing indexes (single pass, demonstrated)

* **Where**: vkback `refresh.rs` `title_written` (47-58: `texw.written(ranges, |a| tm.backing(a))`),
  `texwatch.rs` `written` (408-460).
* **Contract**: C8.2 ("to one place"), C8.3, C0.
* **Mechanism**: guard block notes go only to `TexWatch`, matched through `by_title`/`by_dev`
  (backing addresses snapshotted at the last fill: a second mapping authority, resolved when the
  renderer handles the note). Exact homes and RT inputs are never told of CPU writes.
* **Correction**: guard reports go through `derived::wrote` with a page-granular cause.
* **Test**: CPU write under a guarded copy and under an exact home: both told.

#### P1-5. Windows in which a write is never reported (single pass, demonstrated; (a) self-declared in code)

* (a) **Fill-to-guard window**: boxon-gpu-vk `watch/live.rs` `live_guard` (226-282): the renderer
  fills from title memory when its GPU work runs; the guard is armed later by a separate op; a CPU
  write in between is lost "until the next write". With a remap under way arming is deferred a
  batch.
* (b) **Kernel reads** (`ReadFile`/`fread`): boxon-hle `files.rs` (630-658), `watch.rs`
  `kernel_writing` (1842-1872): opened before the read, nothing reported after the bytes land; for
  overlapped I/O the token is dropped when the call returns pending.
* (c) **Notes resolved late**: `refresh.rs:75-79` + `derived.rs:444-456`: an event-stream note
  carries (address, length) and is resolved to views with the ledger *now*; if the title remapped
  the address meanwhile, the aliases of the page actually written are missed.
* (d) **Failed/partial DirectStorage requests** write bytes without a report
  (`dstorage.rs:755`), and successful ones report twice (direct + `kernel_will_write` channel).
* **Contract**: C8.2, C8.3, C8.4, C3.
* **Correction**: a single writer-scope API that reports (page number, generation, offset, length)
  at completion, resolved on the title side at the write; guard armed before the fill reads, with
  a version check.
* **Tests**: deterministic harness for fill/write/arm order; `ReadFile` into guarded memory under
  a registered copy (content version increments after the read; overlapped variant); write through
  A, unmap A, deliver the note: the object at alias B is told; exactly one content version per
  request.

#### P1-6. DirectStorage: destinations resolved at execution, the conflict with a pending queue-ordered remap is a warning, timers stand in for dependencies, and work is lost silently (single pass, demonstrated)

* **Where**: `dstorage.rs` `into_destination` (1730-1878; 1735-1746 warn "written before a pending
  page-mapping copy over it"; 1840-1841 raw pointer write, no lease), `page_list` (1983-2003: polls
  the title's list every 1 ms up to 1.5 s then uses what it holds), `into_pages` (1897-1932: 12
  retries with 4-128 ms sleeps, then `E_INVALIDARG` with a warn; its own comment says the title
  never reads results), `read_into` (1702-1719: 8 timed retries), `queue` (1367-1375:
  self-submission of a full queue before the title's Submit); `admit.rs` `next_startable`
  (overlap ordering only between address destinations of one queue).
* **Contract**: C3, C5, C0 (leases); brief: no polling, no fixed delay, no silent loss.
* **Scenario**: the title issues a page-mapping copy on the GPU queue and then a request to that
  address; the worker runs before the lagging renderer applies the copy; bytes land in the pages
  shown before the remap; after it the address shows pages without the data. Or: two page-list
  requests into the same physical pages run concurrently on two workers; last writer arbitrary.
* **Correction**: resolve destinations to page identity at the title's Submit under a ledger
  lease; order by physical identity; a page unknown at execution is rule-32; remove the sleeps.
* **Test**: request over a destination with a deferred remap pending (bytes in the pages shown
  after the remap, or rule-32); overlapping page-list/alias destinations land in enqueue order;
  no outcome depends on a sleep.

#### P1-7. The refresh budget can starve a copy that is owed a fill (single pass, demonstrated)

* **Where**: vkback `refresh.rs` (116-158), `derived.rs` (224-237: forced only when named *at the
  time of the report*), `texwatch.rs` (513-516 `wake_deferred`), `slotwrite.rs` (1101-1103).
* **Contract**: C8.4 ("no budget, timer or frame count stands between a reported write and that
  update").
* **Mechanism**: a copy told of an exact write while unnamed becomes dirty, not forced; when a slot
  names it later it is re-inserted as a normal entry, under the per-present 4 ms / 64 MiB budget
  that forced fills also consume. In STRICT the stale-use check aborts; otherwise it is drawn
  stale. Guard-reported copies can starve indefinitely.
* **Correction**: a newly named stale copy is forced; budgets only for page-granular reports, with
  a guaranteed share.
* **Test**: saturate forced refills; write an unnamed copy; name it: filled before that Execute's
  lists.

#### P1-8. In-place TLAS rebuild releases its BLAS references at record time (verified, demonstrated in the books; GPU effect plausible)

* **Where**: vkback `hwrt.rs` placement (949-964: `*m.keeps... = std::mem::take(&mut p.keeps)`
  drops the old `keeps`), `retire` (306-316: grave destroyed when `s <= done && strong_count == 1`).
* **Contract**: C4.
* **Mechanism**: a BLAS buried at serial S_b is kept alive only by the old TLAS's `keeps`. When the
  TLAS is rebuilt in place while batch S_t is being recorded, the old `keeps` is dropped at once.
  `retire(done)` with S_b <= done < S_t destroys the BLAS and frees its storage while submissions
  in (done, S_t) still trace the old TLAS content that references it.
* **Scenario**: BLAS compacted in frame N (original only in `keeps`), TLAS rebuilt in place in
  frame N+1 while the GPU is still in frame N.
* **Correction**: bury the old `keeps` at the rebuild's serial.
* **Test**: `HwRt` with a fake timeline: compaction at 5, in-place top rebuild recorded at 9,
  `retire(6)`: the BLAS is alive until `retire(9)`.

#### P1-9. RT structures registered over the runtime's own size estimate are forgotten for good when an unrelated page appears in a hole (single pass, plausible)

* **Where**: vkback `hwrt.rs` (996-1008 `register_over_holes` with the told span), umem
  `derived.rs` (347-352: `(Seen::Unknown, Some(_)) => true`), vkback `derived.rs` (290-296),
  `hwrt.rs` `forget` (390-404).
* **Contract**: C5, C8.6.
* **Consequence**: a static BLAS is never rebuilt by the title; its instances resolve to nothing in
  later TLAS builds; only a counter moves.
* **Correction**: register over the pages the title backs; hole-to-page is not an invalidation for
  RT structures outside the title's allocation.
* **Test**: build at a destination spanning an unmapped page, map another page there, build a TLAS:
  the instance resolves.

#### P1-10. Descriptor slots are rewritten in place while earlier submissions may read them; a new image shows as null until the GPU passes its creation serial (single pass, mechanism demonstrated)

* **Where**: vkback `descjob.rs` (module design, 1-47), `arena.rs` `hold_new` (533-547),
  `placed.rs` (102-136).
* **Contract**: C4 ("reads as null or as its old content ... never as a new owner's"); brief: no
  budget that shows nothing in place of required data.
* **Correction**: slot writes take effect at a queue position (per-slot last-reader serial with
  copy-on-write of slot ranges).
* **Test**: a long batch reading slot i; rewrite i; the batch samples the old image and the next
  Execute samples the new one with no null frame.

#### P1-11. Under memory pressure a required texture is shown as null, retried by polling; the budget is observed, not enforced; three budget authorities (single pass; `allocate_memory` verified)

* **Where**: umem `budget.rs` `allocate_memory` (685-701: on refusal `e.overrun()`, allocate
  anyway; `retry` and `charge` have no production caller); vkback `slotwrite.rs` (457-470,
  514-520), `residency.rs` (63-182: hard-coded lines, 100 ms cache, idle timers), `srclife.rs`
  (6 s sweep), `backoff.rs`, `texwatch.rs` (`PARTIAL_EVERY`); umem `lib.rs` `can_grow_pending`
  (1100-1108); `binds.rs` `collect_retired` (769, "budgets call it under pressure": only tests
  call it).
* **Contract**: scope 6; brief (no polling/timers, no silent loss, no unjustified fallback); C8.4.
* **Mechanism**: an over-limit allocation either aborts (STRICT) or is ignored; no site reclaims.
  Residency decides with its own numbers and shows null slots with a `note`. umem decides spills
  with a third set of numbers. Retired memory is reaped only on the way of later mapping calls.
* **Correction**: one limit source (the books); allocation sites charge first and call one
  reclaimer before `overrun`; needed-now resources evict synchronously or raise rule-32; reap on
  timeline progress.
* **Test**: tiny limits with a real backend: zero overruns with evictable images present; a bound
  texture is non-null in the same submission or a rule-32 hit is recorded; after a free and
  timeline progress with no umem call, `buried() == 0`.

#### P1-12. Physical-page recycling is per allocation call, and a refused pool allocation falls back to a section silently (verified, demonstrated)

* **Where**: `xmem.rs` `Sections::release` (828-849), `XMemFreePhysicalPages` (1103-1119),
  `XMemAllocatePhysicalPages` (1072-1079, comment "Few (three on the title)"); boxon-hle `umem.rs`
  `pool_alloc` (544-570: rounded up to whole chunks; `None` + `tracing::warn!` "physical pages left
  on a section"), `pool_free` (576-598).
* **Contract**: C0 (`Free` state and reuse), C1 (one identity type), brief (universal, no legacy
  fallback, faithful page recycling).
* **Mechanism**: freed pages leave the ledger, but their pool offsets and memory return only when
  every page of the same allocation call is freed and unmapped. A title that frees and reallocates
  page by page inside a large allocation grows without bound; one that allocates in small calls
  burns 64 MiB of offset space per call. When the pool refuses, pages get `Backing::Section`
  (pagefile memory, not umem, not in the budget), with a warning only.
* **Correction**: a page-granular free list of pool pages owned by the ledger; refuse the
  allocation at the limit as the console would, or rule-32; remove the section path for
  GPU-visible pages.
* **Test**: allocate 1024 pages once, free the odd ones, allocate 512 singly: pool usage unchanged.
  Pool limit forced small: the call fails or counts rule-32.

#### P1-13. Mapping transitions are not atomic across Windows, umem and the books; failures after the point of no return are ignored (verified, demonstrated; needs a host failure to trigger)

* **Where**: `xmem.rs` `unmap` (2956-3090): `views_hidden` (ledger) and `physical.views.remove`
  happen before `hide`; `let _ = ... pool_gpu_only_batch(&ops)` (3044) ignores the result; the
  re-mapping of the parts of a split view (`map(...)` at 2992-2998 and 3083-3089) ignores its
  result. `XMemMapPhysicalPages` (1672-1750): after `unmap`, a failing `map_runs` leaves the
  destination partly mapped and returns null. umem `mapping.rs` `map_pieces` (505-528): CPU views
  are mapped before the books; a `carve` error leaves them mapped without books;
  `pool_view_with` GPU-only loop (790-817) stops midway on error. umem `binds.rs` `send`
  (665-675): a failed `vkQueueBindSparse` is logged with `self.log`, its number is signalled
  without the binds, the books say bound.
* **Contract**: C0 (transactions), brief (a broken invariant is loud).
* **Scenario**: the host refuses one placeholder operation while a view is being split: the part
  of the view the title did not ask to change disappears; the ledger says hidden, Windows may
  still show it or not; the title's next access faults or reads through a view no book knows.
* **Correction**: prepare/commit: compute all operations, perform them, and only then publish to
  the books; on failure roll back or raise rule-32 and stop.
* **Test**: fault injection on each host call of `unmap`/`map_runs`; after each failure the four
  views of the state agree and either nothing changed or the run aborted.

#### P1-14. Queue-ordered page-mapping copies: source identity resolved at apply time, a 5 s give-up that lets the queue go on, failures logged once, and an adapter that applies unrelated transitions early (verified, demonstrated; consequence plausible)

* **Where**: boxon-gpu-vk `maporder.rs` (header: "The source pool pages are read when the remap
  runs"; `SOURCE_IDS`/`BOXON_REMAP_IDCHECK` diagnostic, off by default, warn-only); `xmem.rs`
  `map_alias` (source from `physical.slice_at(from + k)` at apply); vkback `maporder.rs`
  `wait_done` (`WAIT_LIMIT` 5 s) and `live.rs:837-839` (log line "ERROR ... its queue goes on
  without it", not `loud`); boxon-gpu-vk `queue.rs` `apply_page_mappings` (517-520: one
  `tracing::warn!` per process on failure); umem `derived.rs` `apply_pending` (296-305, self-named
  ADAPTER).
* **Contract**: C5, C0.
* **Mechanism**: the title's CPU maps of the source pool view are immediate, the copy is applied
  when the lagging renderer reaches it. If the title reuses the pool view before that (legal if the
  console resolves at the call, or if its GPU queue is short), the copy maps other pages than those
  named at the call. The code has a diagnostic for exactly this and no production check. After a
  queue-ordered copy the registry applies every pending transition and write regardless of
  position.
* **Correction**: resolve source page numbers at the call (they are known there) and carry them in
  the event; make the time-out and a failed mapping rule-32; stamp the copy's transitions with the
  copy's position and delete the adapter.
* **Test**: copy registered, source view remapped by the CPU before the renderer reaches the copy:
  the destination shows the pages named at the call (or the console-verified alternative), under a
  held renderer.

#### P1-15. The tests do not exercise the production memory path, and the invariants are checked only in tests (verified for the two central facts, rest single pass)

* **Where**: boxon-hle `umem.rs` `enabled()` (90-93: `if cfg!(test) { return false; }`): every
  xmem unit test runs the section path that production uses only as the fallback of P1-12;
  `show_pool`, the batched pool operations, GPU-only views, `pool_free` and `Backing::Pool` have no
  test from the HLE entry points. vkback `tests/memory_contracts.rs` `Title` (345-389) calls
  `ledger.allocate(Backing::Section)`, `pool_view`, `map_backing` itself: a second implementation
  of the transaction order; the stream position is a test atomic; the Present back-pressure test is
  `#[ignore]` on a model; DirectStorage contract tests use host buffers and never reach
  `derived::wrote`, the ledger or the guards. `Ledger::check`/`Registry::check`: tests only.
  `unbooked_calls` is a textual scan of two directories.
* **Contract**: brief ("tests should exercise the production paths"); C0-C8 validation.
* **Correction**: one integration crate linking boxon-hle, umem and vkback on a device, driving
  `XMem*`, the DirectStorage entry points and the real renderer; invariant checks in STRICT
  production (per transaction or periodic).
* **Test**: that crate's remap/alias/partial-failure/content cases on the pool path.

#### P1-16. The fix for the AMD sparse-bind ordering depends on the calling thread's name, and other senders bypass it (verified, demonstrated; opt-in or fallback paths)

* **Where**: umem `binds.rs` `send` (648-658: CPU wait only `if ... current().name() ==
  Some("umem-binds")`); callers of `send` on other threads: `bind_wait`/`submit_wait` when the
  sender thread did not start (`start_bind_sender` logs and continues), `SendAfter` in the same
  case, `homes.rs` `migrate_to_ram` (`self.send(true)` on the faulting title thread, 566).
* **Contract**: C5, C6 (do not assume more than the driver gives).
* **Mechanism**: the code states that the driver applies a sparse bind without honouring the
  bind's wait semaphores. On every path other than the sender thread the bind is issued without
  the CPU wait, so it can land under renderer work submitted before it (and, for a migration,
  before its copy ran).
* **Correction**: the dependency wait belongs to the batch (performed by whoever sends), or
  sending is restricted to the sender thread and its absence is fatal.
* **Test**: T2-style gate run with the sender disabled and with a migration fault under load.

### P2

* **P2-1. Homes (pass A, `UMEM_HOMES=1`, opt-in)**: a page's physical identity moves between the
  pool chunk and a VRAM page outside the ledger (`State::moved`), CPU views are parked and faulted
  back, placement is a policy thread with fixed windows (`OBSERVE` 1.5 s, `COOLDOWN` 30 s), pins
  are never released while the chunk lives. Incompatible with C0/C1 as written (a migration is not
  a ledger transaction; the ledger's backing no longer says where the bytes are) and with the
  no-timer rule. Demonstrated; off by default.
* **P2-2. Lazy unbind (`UMEM_LAZY_UNBIND=1`, opt-in)**: unviewed ranges stay bound for a time
  window; its own comment says it hides faults. Inherited mechanism incompatible with C5.
* **P2-3. Retired memory drains only as a side effect of later mapping calls** (`reap` from
  `prepare` and three mapping paths); the books release buried chunks before the memory is freed
  (`budget_bury` vs `reap`). Liveness and accounting gap. Single pass.
* **P2-4. VRAM to write-combined GTT spill** driven by a constant justified by this title's working
  set (`TITLE_VRAM_MAX`), counted but not rule-32. Single pass.
* **P2-5. Accounting covers `vkAllocateMemory` objects only**; command pools, swapchain, pipelines,
  descriptor pools, pagefile sections, host heaps and DirectStorage staging are in no account; the
  title's working-set statistics report the process commit and GPU-optimal use 0. Single pass.
* **P2-6. RT**: leases leak on allocation failure midway (`hwrt_plan`, no RAII); structures and
  TLAS table entries are never released (4096 entries for the process); a cloned structure aliases
  its source and follows its refit. Single pass.
* **P2-7. Retention**: `kept_shown` images kept until the title rewrites a stale slot (not
  timeline-gated); in-place pins never released. Single pass.
* **P2-8. Polling and time-outs standing in for events**: Present gate (200 us sleep loop, 10 s
  then continue), event intake back-pressure (1 ms sleep loop above 1 GiB), held-queue idle tick
  (2 ms), bind sender coalescing window (6 ms) and missed-wake bound (20 ms), `WAIT_LIMIT` 5 s,
  10 s waits in `binds.rs`. Most are bounded and loud at expiry; the Present gate and the intake
  are real dependencies implemented as polls. Verified.
* **P2-9. Fences after a timeline wait failure are "answered at once from now on"**
  (vkback-bridge watcher, log line only): the title is told work completed that did not. Device
  loss case. Verified.
* **P2-10. Dormant drop path**: `Live` drops lists above `lag_limit` (default 64 MiB) while fences
  still follow serials; the bridge sets `u64::MAX`, so it is dead in production, but the default
  and the intake comment ("the renderer drops lists long before that") contradict the contract.
  Verified.
* **P2-11. Ledger edge cases**: `Ledger::free` with a number repeated in one call panics on the
  second occurrence when the page had no view (`expect("checked")`, 209); a second free of a
  `FreedShown` page is accepted and emits `Freed` again; generations are recorded by the registry
  and never compared (`changed` compares numbers only, so a number reused after wrap inside one
  batch is not seen); for committed memory `carve_with` unmaps the whole 64 KiB ledger page for a
  partial carve. Verified by reading; the first is title-triggerable.
* **P2-12. Global GPU serialisation**: with the CPU-side wait, every batch holding an unbind makes
  the next renderer submission wait for the complete end of the previous one. Justified by the
  driver behaviour in a comment; it is still a global synchronisation point per unbind batch and
  deserves a measurement. Verified.
* **P2-13. Rule-32 coverage**: many detected violations go to `tracing::warn!` or the log with
  rate limiting and never to `loud`: ledger divergence, refused mapping calls, pool view/release
  failures, "pool pages not shown", E4 hits, sparse flush failure, page-mapping failure, remap
  time-out, "texture refused (VRAM budget)". The policy scan of switches does not cover `XUMA_*`.
  Verified for the first, third, sixth, seventh, eighth; rest single pass.

### P3

* Budget unit tests on synthetic books; two probes assert nothing; `t4_submit_race` ignored.
* `titlewrite.rs` (`BOXON_COPY_BESIDE`/`BOXON_STORE_BESIDE`, off): inherited check-then-skip write
  path, not atomic against other writers.
* DirectStorage `close_lane` drops unstarted reads and their statuses (console behaviour
  unverified: hypothesis).
* `Ledger::take` after number wrap sorts every page number under the ledger lock per allocation.

---

## 3. Verdict (phase 1): FAIL

The individual mechanisms are often careful (bind ordering, timeline-gated reuse, the registry's
model), but the architecture the contracts describe is not the one in the code:

1. **C0 is not implemented as an authority.** The ledger mirrors decisions taken from xmem's and
   umem's own tables, has no retiring state, no lease, no submission tracking, and its divergence
   from the real state is a warning. Derived-object coherence is built on that mirror (P0-1).
2. **A mapping transition has no single position.** CPU, GPU binds and derived objects each apply
   it on a different clock, and the only condition under which that is harmless is neither enforced
   nor detected in production (P0-2).
3. **Content coherence (C8) has demonstrated holes** that raise no rule-32 error: head-of-line
   blocking of reported writes, objects that leave the notification path, a second notification
   path beside the registry, write windows without report, and a write-back that can overwrite
   newer title bytes (P0-3, P1-1 to P1-7).
4. **Budgets are observed, not enforced**, by three authorities, with null descriptors and polling
   as the behaviour under pressure, and physical pages are not recycled at page granularity
   (P1-11, P1-12).
5. **The tests validate a model of the title's memory calls, not the production path**, and the
   invariant checks do not run in production (P1-15).

These are structural: they call for making the ledger the transaction authority (states, leases,
positions), routing every writer and every consumer through it, and testing through the real entry
points. A clean STRICT run does not contradict any of the above, because none of the paths listed
raises a rule-32 error.
