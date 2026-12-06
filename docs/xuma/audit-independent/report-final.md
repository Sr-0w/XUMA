# Independent memory-architecture audit: final report (after confrontation)

Date: 2026-12-06. Branch `xuma/audit-independent`. Phase 1 (`report-phase1.md`, commit 317ac82f)
was written from the code alone. This report confronts it with the project's documents
(`docs/xuma/`: CONTRACTS.md with its status notes, ARCHITECTURE.md, PLAN.md, STATE.md,
memory-ledger.md, memory-interfaces.md, memory-derived.md, memory-tests.md,
memory-architecture-study.md, texture-latency.md, water-differential.md, null-slots.md,
runs/2026-12-05-night.md), the commit list of the redesign, and the run logs vk164 (STRICT),
vk170 and vk171, the three most recent runs, made at or one commit before the
audited tree. Nothing was built or run. The full mechanism, scenario, correction and test of each
phase-1 finding stay in `report-phase1.md`; they are not repeated here.

Caveat on the logs: they do not record the run switches, so "STRICT" for vk164 and vk171 is taken
from the run notes (runs/2026-12-05-night.md); vk171 had no exit file when it was read (its log
ends after about 30 minutes with no rule-32 line), so its figures are those of the log as found.
Rule applied: a phase-1 finding changes only on evidence (code re-read or run data), never because
a document states otherwise.

---

## 1. What the confrontation shows, in short

1. **The project already judged its memory architecture unsound** (memory-architecture-study.md,
   2026-12-05) and decided the redesign M0-M5 around contract C0. The design documents
   (memory-ledger.md sections 2-4, ARCHITECTURE.md section 8) describe almost exactly the
   corrections phase 1 recommends: a transaction ledger with states, leases and stream positions,
   OS failures aborting before the books are published, binds released at the transition's
   position, old tables deleted, per-allocation sections removed, CopyPageMappings source resolved
   at the call.
2. **The code does not implement that design, while STATE.md says "M0-M5 merged"** and bases its
   acceptance on STRICT-clean runs. What landed is a subset: the ledger as a mirror with a
   transition stream, CPU-side bind dependency waits, `submit_wait`, retiring pieces, the derived
   registry, the budget books, the Present gate. What the documents state and the code does not
   have is listed in section 2.
3. **The run logs confirm several findings numerically and contradict none.** They also show that
   two phase-1 scenarios are bounded or dormant for this title (renderer lag is small under the
   Present gate; the title makes three physical allocations and no divergence line appears), which
   lowers their severity but not their existence.
4. **A STRICT-clean run is not evidence for the contracts**: every path phase 1 lists is outside
   rule-32. vk171 (announced as the STRICT acceptance run, 0 rule-32 lines) logged 390,165 guard reports over 451 GPU-written copies "not
   applied", 213 texture refusals for the VRAM budget, and 167,702 descriptor slot rewrites made
   with a submission in flight.

## 2. Where the documents claim guarantees the code does not give

| Document statement | Code (this tree) |
|---|---|
| STATE.md: "M0-M5 merged"; "M1: page ledger ... owns page numbers and every view" | The ledger is updated after xmem's and umem's own tables decided (`views_shown`/`views_hidden`); `ledger_divergence` still reads "the mirror goes at the end of M1" |
| ARCHITECTURE.md 8: "xmem ... keeps no mapping fact; ... the former tables (xmem physical..., viewspace authority, per-allocation sections ...) are deleted"; PLAN.md: "Mirrors ... removed at the end of the stage that introduced them" | `xmem.rs` `PHYSICAL.views`/`holes`, `SECTIONS`, a Windows section per `XMemAllocatePhysicalPages`, `viewspace`, umem `State.maps`/`chunk_maps` are all live and are what the mapping code reads |
| memory-ledger.md 2-3: `Free / Owned / Retiring{after}`, owner, leases, CPU/GPU views; commit order "a failure aborts the transaction before step 2 is published ... today's `hide`/`map_none` result discards go" | `State` is `Owned`/`FreedShown`; no lease type exists anywhere in the runtime (the word appears only in a test comment); `unmap` publishes to the ledger before `hide` and discards results (phase-1 P1-13) |
| memory-ledger.md 3 step 4, PLAN.md M2: "Stream-ordered transactions for every map/unmap/remap ... (CPU side and GPU rebind)"; "the rebind is queued with `stream_pos`; the sequencer sends it after the last submission whose events precede `stream_pos`" | Binds wait for `reader_submitted` at prepare time; no sequencer; memory-tests.md itself says T6 with the renderer behind the title "needs the stream-ordered rebind of the title window, M2" and is not covered |
| memory-derived.md 1: "the writers are the title's own lists and our HLE writers, which hold leases, M3"; PLAN.md M3: "Leases (DirectStorage, kernel reads, timestamps, descriptor reads)" | No lease. DirectStorage writes through a raw pointer or a page window resolved at execution |
| memory-interfaces.md 3: inflight "in M2 ... becomes always-on and carries the page generation" | `inflight.rs` is off unless `XUMA_E4=1`, pages only, no generation |
| PLAN.md M5: "STRICT acceptance (owner check, poison binding, ledger vs OS)"; CONTRACTS.md C0 check: the same three | None of the three exists in the code (`Ledger::check` and `Registry::check` are called from unit tests only) |
| ARCHITECTURE.md 8: "CopyPageMappings ... with its source resolved at the call" | Resolved at apply (`map_alias` through `physical.slice_at`); CONTRACTS.md C5 lists it as a gap, STATE.md as open |
| memory-interfaces.md 5: "exceeding a limit is a `BudgetError` the caller handles without dropping work (an eviction it can justify, or a rule-32 error)" | The only production reaction is `overrun()`; PLAN.md and STATE.md do record this as an open item (consistent) |
| memory-interfaces.md rules: "Tests go through the production entry points"; memory-tests.md M4: "the title's memory calls are made as xmem makes them (ledger, then umem)" | The test helper re-implements the order with `Backing::Section`; boxon-hle `umem.rs` `enabled()` returns false under `cfg!(test)`, so no xmem test runs the pool path |
| CONTRACTS.md C8 check list and "Writers that report today" | Accurate as far as it goes; it does not list the head-of-line blocking of `wrote_at`, the `gpu_wrote` unsubscription, the remap-as-write fan-out, or the before-only kernel note as gaps |
| CONTRACTS.md C0 "Gaps (today): no such ledger" | Stale in the other direction: a ledger exists; the gap is that it is not the authority |

The status notes of CONTRACTS.md are honest about C1, C3, C4 and C5 ("not guaranteed by the code";
C5 "incorrect as written"). The over-statement is in STATE.md, ARCHITECTURE.md section 8 and
memory-derived.md, which describe the target in the present tense.

## 3. Phase-1 findings after confrontation

Columns: **Known** = whether a project document records it (as a gap, an open item or a hypothesis);
**Evidence** = what the run logs say; **Final** = class after confrontation.

| Phase 1 | Finding | Known to the project | Run evidence | Final |
|---|---|---|---|---|
| P0-1 | The ledger is a mirror; four books; divergence is a warning; no retiring state, lease, GPU-work tracking | The target is documented; the remaining distance is not recorded as open (section 2) | 0 "ledger disagrees" lines in vk164/170/171: the mirror agreed in these runs. Neither confirms nor refutes the structure | **P0, confirmed** (structural; now also includes the missing sequencer and leases) |
| P0-2 | One transition on three clocks; precondition unchecked | Partly: memory-tests.md "settled" paragraph accepts ordering the rebind after earlier submissions and relies on the title's rule; T6-behind not covered | E4 was run once (vk144, "0: the title never removed a view of a page that GPU work named", a declared lower bound) and is off since. Renderer lag in vk171 is 0 to 10 MB of events under the Present gate. Map-order counters: 0 reads of pages mapped from the future, 9,747 "reads while a remap was under way" | **P1** (downgraded on evidence: bounded by the Present depth and not hit in the one instrumented run; the missing position and the production check remain) |
| P0-3 | CPU stores into GPU-written copies dropped; a stale copy can be written back over them | First half known as hypothesis H1 of water-differential.md with a counter; judged "weakened" for the water only; not listed as a C8 gap. Write-back on a slot read overwriting CPU bytes: not in any document | vk171: 390,165 reports on 451 textures (vk163: 291,607 on 446); one is a written-back kind, 256x256 format 41 at 0xfcbc60000 + 0x40000, whose 64 KiB blocks lie wholly inside the texture, so those stores are into that texture's memory. The project names that address as the height map the CPU reads, in a feature it records as "intermittent, unexplained" | **P0, first half confirmed in every run**; the overwrite half stays plausible (not instrumented) |
| P1-1 | `wrote_at` reports head-of-line blocked behind later-stamped transitions | No (the unit test encodes it as intended) | No counter. The window is the renderer's lag, small under the Present gate; "0 changes pending" at report time | **P1, stands** (unknown to the project) |
| P1-2 | Copy-destination textures leave the watch for good | Yes: texture-latency.md section 6 path 7 ("not watched any more: `gpu_wrote` removed it"), "not fixed here, by design of this stage" | Not counted separately | **P1, stands** (known, open) |
| P1-3 | Remaps reported as exact content writes, fanned out to aliases | As a redundancy only (memory-derived.md 6); not as a C8.1/C8.7 violation | vk171: "through another view 378,843" marks; "GPU-written watched 766, refilled by exact title writes 442" (not split by cause) | **P1, stands** (consequence not recognised) |
| P1-4 | Guard reports bypass the registry; `TexWatch` own indexes | Yes: CONTRACTS.md C8 gaps | 4.7 M writes reported to the watch in vk171 | **P1, stands** (known gap) |
| P1-5 | Write windows without report: (a) fill-to-guard, (b) kernel read noted before only, (c) notes resolved late, (d) failed/double DirectStorage reports | (a) no; (b) partly (study 2.5); C8 says kernel reads report; (c) known for the texture watch (C5 gap), not for `wrote_at`; (d) no | 200 registrations "behind a pending change" in vk171 | **P1, stands** |
| P1-6 | DirectStorage: destination at execution, pending-remap conflict warn-only, timers, ordering by address only | Partly: C3 gap "DS status not ordered after pending GPU-ordered remaps"; T8.2 covers address destinations only | 0 "written before a pending page-mapping copy" in the three logs | **P1, stands** (scenario not observed in these runs) |
| P1-7 | Refresh budget starves an owed fill | Yes, and fixed for never-filled textures a slot shows (aebddfc4; vk168: 4,685 such textures up to 1,150 s; vk170: 0) | vk171 has no rule-32 line, so the stale-use check found no named copy behind an exact write; "refills refused 8,559" and 93 partial fills remain | **P2** (downgraded on evidence: the named-later variant did not occur in a STRICT run; guard-reported copies remain under the budget, which C8.4 allows) |
| P1-8 | In-place TLAS rebuild drops its BLAS references at record time | No (the graves and narrowing fixes of 2026-12-06 are recent neighbours of this code) | No device loss in vk170/171; nothing counts it | **P1, stands** (unknown) |
| P1-9 | RT structures over holes forgotten when an unrelated page appears | Design known (register over holes); the false-forget risk is not | vk171: 3,984 of 16,520 RT structures forgotten; nothing tells legitimate from false | **P1, stands**; the count makes a check worthwhile |
| P1-10 | Descriptor slots rewritten in place under earlier submissions; null until creation serial | Partly (C4 gaps; null-slots.md) | vk171: "slots rewritten by vkback 186,484 (167,702 with a submission in flight)"; "image destroyed or superseded while descriptors show it (255)" | **P1, strengthened** (the in-flight case is the norm) |
| P1-11 | Budget observed not enforced; null slots under pressure; three authorities | Yes: PLAN.md "Open (vk158): the budget books overruns but nothing keeps VRAM under the device's budget" (device lost 1 GB past the budget); STATE.md open item | vk171: "refused (VRAM budget) 213"; VRAM 13,384 of 14,431 MB; heap 1 at 12,220 of 13,267 MB | **P1, confirmed** (known, open) |
| P1-12 | Page recycling per allocation call; silent section fallback | No; memory-ledger.md 4 says the per-allocation section is removed | Three allocation calls per run, pool pages constant at 7,168 MB, 0 "left on a section" | **P2** (dormant on this title; a universality and no-fallback defect) |
| P1-13 | Non-atomic transitions, discarded failures | The design names it ("result discards go"); memory-tests.md records T10 as passing, which covers refusal before any change only | No failure line in the three logs | **P1, stands** (needs a host failure) |
| P1-14 | Queue-ordered copies: source at apply, 5 s give-up, one-time warning, `apply_pending` adapter | Yes: C5 gap, STATE.md open, memory-derived.md adapter | vk171: 14,328 deferred copies, 7.4 ms mean release-to-done, longest 344 ms, 129 over 50 ms, 0 given up | **P1, stands** (known, open) |
| P1-15 | Tests do not run the production path; invariants only in tests | Partly (integration tests "to add"); the `cfg!(test)` switch and the claim of section 2 are not | n/a | **P1, stands** |
| P1-16 | AMD bind-order fix keyed on the thread name; other senders bypass it | The rule "never on a title thread" is documented; the bypass paths are not | The sender thread runs in every log; homes are off | **P2** (dormant paths) |
| P2-1..P2-13, P3 | as in phase 1 | P2-1 (homes) and P2-2 (lazy unbind) are documented as off; P2-3, P2-9, P2-11, P2-13 are not recorded | P2-10: "dropped 0" in every line | unchanged |

## 4. New findings from the confrontation

#### N-1 (P1). The redesign's acceptance does not test what the redesign promises

* **Where**: STATE.md ("M0-M5 merged. STRICT: vk161 clean 25 min"), PLAN.md method steps 3-5,
  CONTRACTS.md C0 "Check"; code as in section 2.
* **Mechanism**: acceptance is "synthetic tests pass, then a STRICT run is clean". The synthetic
  tests model the title's calls (phase-1 P1-15) and the STRICT checks named for C0 (owner check of
  GPU writes at completion, poison binding of unbound pages, ledger vs OS comparison) were not
  built. The violations found by this audit are logged through `tracing::warn!`, `eprintln!`,
  notes or counters, so they cannot fail a STRICT run. vk171 is the demonstration (section 1,
  point 4).
* **Consequence**: the project's state record over-states the guarantees reached; the next stages
  are planned on a base whose contract checks do not exist.
* **Correction**: before any further stage, build the three C0 STRICT checks and route every
  detected violation of section 3 through `loud`; record M1-M3 as partly landed with the list of
  section 2.
* **Test**: inject one violation of each kind (ledger/OS divergence, write to a page of another
  owner, read of an unbound page, dropped guard report over a GPU-written copy): STRICT aborts on
  each.

#### N-2 (P2). Memory ordering depends on a pacing parameter

* **Where**: boxon-gpu-vk `queue.rs` `present_gate` (`XUMA_PRESENT_DEPTH`, default 2, 0 turns it
  off; "the console's depth is still to verify"); logs: lag 0 to 10 MB.
* **Mechanism**: the windows of P0-2 (now P1) and P1-1 are as wide as the renderer's lag. The only
  thing that keeps the lag small is the Present gate, a polled wait on an assumed depth. With the
  gate off, or a title that presents rarely while submitting much, the lag is bounded only by the
  1 GiB intake limit.
* **Correction**: ordering guarantees must not depend on pacing: the sequencer of memory-ledger.md
  section 3. Verify the console's depth (the project's own open item).
* **Test**: the T6-behind test with the gate off.

#### N-3 (P2, hypothesis). The write-back of unordered exact homes never runs

* **Where**: logs, memory line: "copies of views not on 4 bytes: 5,955 held, 19,278,651 made,
  0 written back" (vk171); the study noted the same zero at vk140 ("deserves a check that
  unordered unaligned views are written back at all").
* **Mechanism**: either the title has no unordered view at an unaligned address (then the zero is
  right) or `exact_write_back` is never reached. Twenty million copies and zero write-backs over
  two days of runs, with no check that tells the two cases apart.
* **Test**: a synthetic unordered unaligned view written by a compute op; the bytes are in title
  memory after the fence.

#### N-4 (P2). Evidence that the title's CPU and the GPU both write one written-back texture

* **Where**: vk171 log line "guard report over a GPU-written copy, not applied: ... 256x256 fmt 41
  ... (a kind written back) at 0xfcbc60000+0x40000 frame 159 ... (32 reports so far)"; the
  project's notes name 0xfcbc60000 as the height map the CPU reads back.
* **Reading**: the blocks reported lie wholly in that texture, so something stores into its memory
  from the CPU side (the title, or a runtime CPU write that the guards see). For this texture the
  host copy and title memory are two versions written from two sides with no order between them:
  the concrete case of P0-3. Whether the stores are the title's is one instrument away (the
  faulting instruction's module).
* **Correction and test**: as P0-3.

## 5. Final list by class

**P0**
* P0-1. C0 is not the authority: the ledger mirrors xmem's and umem's tables; no retiring state,
  lease, sequencer or GPU-work tracking; divergence is a warning; the documents say otherwise.
* P0-3. CPU stores into GPU-written copies are dropped (confirmed in every run: 390,165 reports
  in vk171), and a written-back copy can overwrite them in title memory.

**P1**
* P0-2 (now P1). One transition on three clocks; the "title waited" precondition has no
  production check.
* P1-1. Reported writes head-of-line blocked behind later-stamped transitions.
* P1-2. Copy-destination textures leave the watch for good.
* P1-3. Remaps reported as content writes, fanned out to aliases (refill over GPU results).
* P1-4. Guard reports bypass the registry; a second mapping index in `TexWatch`.
* P1-5. Write windows without report (fill-to-guard, kernel reads, late resolution, failed
  requests).
* P1-6. DirectStorage destinations resolved at execution, conflict with a pending remap is a
  warning, timers stand in for dependencies.
* P1-8. In-place TLAS rebuild releases BLAS references at record time (C4).
* P1-9. RT structures over holes forgotten on an unrelated mapping.
* P1-10. Descriptor slots rewritten in place under submissions in flight (167,702 times in vk171).
* P1-11. Budget observed, not enforced; null slots and polling under pressure (213 refusals in
  vk171; device loss in vk158).
* P1-13. Mapping transitions not atomic; failures discarded after the point of no return.
* P1-14. Queue-ordered copies: source resolved at apply, 5 s give-up, adapter.
* P1-15. Tests do not exercise the production path; invariants checked only in tests.
* N-1. The acceptance of the redesign does not test what the redesign promises.

**P2**: P1-7 (residual refresh starvation), P1-12 (per-call recycling, section fallback), P1-16
(bind-order fix keyed on the thread name), P2-1 to P2-13 of phase 1, N-2, N-3, N-4.
**P3**: as in phase 1.

## 6. Final verdict: FAIL

The confrontation does not soften the phase-1 verdict; it explains it. The project reached the
same diagnosis itself on 2026-12-05 and wrote a sound target (the ledger as transaction authority,
leases, stream-ordered rebinds, one budget, STRICT checks). The code audited here implements the
observation half of that target (a ledger that is told, a registry that is told, books that
count) and not the authority half (transactions, leases, ordering by position, enforcement,
checks). The gap is not recorded: the state document reports the redesign as merged and accepts it
on STRICT-clean runs that cannot see the violations in question.

What is sound and should be kept: the bind/submission ordering with the CPU-side dependency wait,
retirement by timeline value, fences answered from the timeline, the Present gate, the registry's
model and its tests, the honest status notes of CONTRACTS.md for C1 and C3-C5.

What a CONDITIONAL PASS would need, in order:
1. The ledger becomes the writer: xmem's `Physical` and umem's `maps` derived from it, transitions
   as transactions that commit or roll back with the OS and bind operations (P0-1, P1-13), the
   three C0 STRICT checks built (N-1).
2. One position per transition: binds released at the stream position, in-flight tracking always
   on with generations, the CopyPageMappings source at the call (P0-2, P1-14, N-2).
3. One write path: every writer reports page identity at completion to the registry; reports
   ordered by position; no unsubscription; GPU-written textures as pages, or exact CPU-write
   tracking over them (P0-3, P1-1 to P1-5).
4. Enforcement and loudness: one budget authority with reclaim before overrun, no null slot
   without a rule-32 error, every detected violation through `loud` (P1-10, P1-11, P2-13).
5. Tests through the real entry points (`XMem*`, DirectStorage, the renderer) on the pool path,
   with the renderer held behind the title (P1-15).
