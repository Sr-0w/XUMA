# Remediation step 4: status

Date: 2026-12-06. Branch `xuma/step4` (from `vulkan/xmem-windows` 831988bf). Step 4 has three
parts (docs/xuma/remediation.md; audit report-phase1.md P1-10, P1-11, P1-5a). **Only P1-5a is
built here.** P1-10 and P1-11 are not started: section 2 says why and what they need.

## 1. P1-5a: the window between a fill and its guard (done)

The defect: a copy's guard request was put in a queue the title's side reads at its next batch.
The fill was recorded and could run on the GPU before the guard went up; a store of the title's
between the fill's execution and the guard was seen by nothing until the next store.

The design written in cpu-access-sync.md section 4 (a generation of guard requests, acknowledged
in the stream, and one more fill for a copy filled before its guard was acknowledged) is **not**
what was built. Checked against vk179's texpath: an image is made a median 0.3 ms before its first
fill is recorded, so nearly every copy would have been filled before its acknowledgement and
filled twice. That is the cost the earlier attempt had (every new range counted as written).

What is built instead closes the window by order, with no second fill:

* When both sides share a process (native Windows), the title's side gives the renderer its
  entry for guard requests (`OP_LIVE_ARM`, at the client's start; boxon-gpu-vk
  `watch::live_arm_now`). `TexWatch::publish` then calls it at once, on the renderer's thread,
  instead of queueing: the guard is up when `watch_texture` returns. The fill of that copy is
  submitted after that, so every store before the guard is in what the fill reads, and every
  store after it faults into the guard and is reported.
* Where the guarding has to be put off (a remapping is under way: protecting then could outlive
  its note), the block is guarded with the next batch as before, and is told as written once at
  that moment (`LiveGuards::fresh_put_off`): one refill, only for those blocks.
* Two address spaces (the title's side under Wine): no entry is set, the queue is used as
  before, and the window stays. Listed, not hidden.

Not covered: a fill whose bytes the provider reads on the CPU (memory that is not umem's) reads
them before `watch_texture` is called; a store between that read and the guard is still not seen.
The GPU fill, the live path for umem memory, is covered.

New on the renderer's thread: it now takes the page guards' lock (the title's side holds it in
its fault handler and when it guards blocks again). No path was found where a holder of that lock
waits for the renderer (the synchronisation before a store waits without it), but only a game run
shows the contention.

Tests:
* vkback `texwatch::tests::guard_requests_are_taken_at_once_when_the_pe_side_shares_the_process`:
  with the entry set, a publish hands every request over in order and nothing waits in the queue.
* boxon-gpu-vk `watch::tests::a_guard_asked_by_the_renderer_is_up_at_once_or_told_as_written_when_put_off`:
  the guard is up when the request returns; during a remapping it is put off, then up after the
  next batch and told as written once; a block guarded at once is not told.
* Neither has a form on the base (the entry did not exist: there the request waits for a batch).

Results (no game run in progress): boxon builds; vkback lib 193 passed, 3 ignored;
`memory_contracts` 19 passed, 1 ignored; boxon-gpu-vk watch tests 28 passed.

## 2. P1-10 and P1-11: not started

* **P1-10** (slot writes that take effect at a queue position; `hold_new` and its null removed)
  redesigns the descriptor path: `slotwrite.rs`, the view table, the descriptor heaps and their
  copies made aside, the parallel list recording. **P1-11** (one budget authority that reclaims
  before overrun) joins umem's books, vkback's residency lines and the RT leases, and decides an
  eviction order.
* Neither was started in this session. I have not read those parts of the code (this session's
  work was the write path, the texture watch and the page guards), and a design written without
  reading them would be a guess. Each is a piece of work of the size of step 3, to be taken from
  the code and from the audit's text with a fresh reading.

## 3. Validation run for P1-5a

Non-STRICT, the usual scene. Read: the refill lines against vk179's successor (`refills by
cause`: the guard-report rows should not grow; the blocks told as written when put off are counted
under "guard report"); frame time P50/P95/P99 and the time of "tex: fill prepare" and of the
renderer's batches (the guards' lock is new on that thread); the rule-32 window lines. Fidelity:
textures that showed older bytes after streaming (the symptom of the window) are the visible
gain, if any was visible.
