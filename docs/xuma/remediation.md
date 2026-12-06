# Memory remediation after the independent audit (2026-12-06)

The independent audit (`audit-independent/report-phase1.md`, `report-final.md`) gave **FAIL**: the
redesign delivered the observation half of C0 (a ledger told after the fact, a registry, books)
and not the authority half (transactions, Retiring, leases, ordering by position, enforcement,
checks). This file is the plan that closes it, in the audit's order (report-final.md section 6),
and its status. Sound parts are kept (bind/submission ordering with the CPU-side dependency wait,
retirement by timeline value, fences answered from the timeline, the Present gate, the registry's
model). No new redesign: this implements the design already written in memory-ledger.md.

| Step | What | Findings | Owner | Status |
|---|---|---|---|---|
| 0 | Loudness first: ledger divergence is rule-32; every page of a view recorded; periodic ledger vs xmem check and `Ledger::check` in production; host failures after the books changed are rule-32 (xmem unmap/split/map, umem carve/insert after CPU views, dropped sparse binds unless the device is lost) | P0-1 (part), N-1 (part), P1-13 (loudness) | lead | done 67f4a65e + next commit; vk172 (20 min): 0 divergence |
| 1 | The ledger is the only writer: view extents in the ledger, xmem's `Physical.views` and umem's `maps` derived from it; transactions validated before the OS, committed after, aborted loudly on failure; `Retiring(serial)` in the ledger | P0-1, P1-13 | lead | 1a 87fa3fd3 (extents, xmem table deleted); 1b c125d25f + ad561779 (host first, ledger after, all paths); D1 split views ef950410, D2/D3 6992f594; 1d production C0 check b33806f7 (umem books, OS, aliases vs the ledger; 0 false hits in vk187). Open: Retiring in the ledger (1c), owner check and poison binding |
| 2 | One clock (the console's, decision below): inflight always on, conflicts rule-32; derived objects on the same clock; CopyPageMappings source at the call | P0-2, P1-14, N-2 | lead | inflight always on + rule-32 3fe15ee8 (vk175 measures cost and hits); generations, derived clock, CopyPageMappings next |
| 3 | One write path: every writer reports at completion to the registry, ordered by position, no unsubscription, CPU stores into GPU-written textures kept | P0-3, P1-1..P1-5 | Fable (`xuma/one-write-path`) | merged 9265feb2 (P1-1..P1-4, P1-5b-d; P0-3 partly: CPU-access sync and P1-5a left) |
| 4 | Enforcement and loudness: one budget authority with reclaim before overrun; no null slot without rule-32; descriptors not rewritten under in-flight work; RT references held to completion | P1-8, P1-9, P1-10, P1-11 | lead | P1-8 2c4a9226, P1-9 920ab259, P1-10 slot store merged 4dd74c9e (tests C4 x3; game run vk190), P1-5a 6c4de7a3; P1-11 (one enforcing budget) merged (branch xuma/step4-slots-budget): the at-limit test's intermittent overrun was the arena's block made ahead at the limit; memory made ahead is now made only within the limit (`budget::allocate_memory_within`), suite 6/6; game validation next |
| 5 | Tests through the real entry points (`XMem*`, DirectStorage, the renderer) on the pool path, renderer held behind the title; C0 STRICT checks (owner check, poison binding, ledger vs OS) | P1-15, N-1 | with each step | pool-path harness, P0-1/P1-13/P1-12/concurrency/in-flight tests and T13 on the real gate: [step5-tests.md](step5-tests.md) (`xuma/step5-tests`); defects D1-D4 found, renderer-behind and STRICT checks open |

## C9: GPU -> GPU coherence (audit 2026-12-06, gpu-coherence-audit.md; verdict FAIL)

Part of the memory redesign's closure (closing gate, PLAN.md): the redesign is not closed while C9
is not implemented and checked. Order of work: evidence first (counters, no game-run cost), then
the queue-order module, then each derived owner moved onto it, with its synthetic test written
first (fails today, passes after).

| Item | What | Findings | Status |
|---|---|---|---|
| C9-0 | Evidence: per-batch counters (slot rewritten with other words after an op of the open batch read it; copy ahead refilled or replaced; copy made or filled while a GPU write of its source is recorded in the open batch; exact home marked stale and not copied; fence/value waits released at a present), per-build RT instance resolution (given vs resolved, `copy_missing`, forgotten) | all | vkback counters f450ec2d (P1-A registrations after a batch write, A1 ahead copies replaced/refilled, P1-C slot bytes rewritten in one submission, P2-F waits given up); PE side: table-slot words changed between the call's recording and its Execute (C9-1); first measure vk194; RT instance resolution open |
| C9-1 | Console descriptor semantics: per submission (heap read at execution) or per op (record-time words), including GPU descriptor copies and slots rewritten while a submission is held; then fix C9.4. Found 2026-12-06 (boxon-gpu-vk record.rs format): a list call's table-slot words are captured when the title **records** the call (its CPU thread), not at Execute; index slots are the latest words before the Execute. The console's GPU reads the heap when it executes. A slot the title rewrites between recording a call and executing the list reaches vkback with the recorded (older) words, and the store keeps whichever capture was processed last. Evidence to collect on the PE side: at each Execute, slots read by its lists whose title-memory words differ from the recorded ones | P1-C | open (lead) |
| C9-2 | Queue-order module in vkback: `q` for every recorded access, per-batch read/write sets; C8 receives `q` for GPU-side reports and registrations | C9 owner | open |
| C9-3 | Translator store reflection per program (unordered slots by table or index, root views, by-address roots) as a C7 convention | P1-D, P1-E, P2-G, P3-J | open |
| C9-4 | Derived reads at their consumer: fills in line when a GPU write of the source is in the open batch (P1-A); clamp prologue split unless the writer sets prove it (P1-D); exact homes, twins, write-backs kept by content version and writer sets, not table-read hooks (P1-E) | P1-A, P1-D, P1-E | open |
| C9-5 | One authority per byte: GPU-written images are the authority; other identities read them (view or copy from the image) or rule-32; no refill or replacement of an ahead copy from title memory (`hold_lower`, `upload`, `supersede_placed`) | P1-B, A1 (P1-K) | open |
| C9-6 | Waits: no release at a present without rule-32 (or the console's behaviour established and written in C6) | P2-F, A3 | open |
| C9-7 | RT: structures identified by pages; missing copy source and unresolved instances are rule-32 | P2-H, A2 | open (pass E) |
| C9-8 | Device-scope coherence on the target card and driver (`vk-scopetest`) | P2-I | open |
| C9-9 | Conservative marks made exact with the reflection; dead lag path removed; dropped draws after 60 s rule-32 | P3-J | after C9-3 |
| C9-10 | Descriptor content at queue positions: slot scopes inside a submission where a derived descriptor's bytes change after an op was recorded (c9-queue-order.md section 6); measured: 34,501 same-Execute rewrites by the descriptor helper in vk196, device lost on a read at title address 0 | P1-C (renderer side), vk196 device loss, likely the title crashes | serial recording done 54d26b5a (test c9_a_slot_changed_inside_an_execute... fails before, passes after); parallel recording (`VKB_LIST_THREADS` > 1) runs a list's slot reads before recording it and cannot place a change inside a list: runs use `VKB_LIST_THREADS=1` until the parallel path carries call positions (its rework is pass H work); first game run vk198 |

## DirectStorage (audit dstorage-integration-audit.md, plan approved 2026-12-06)

Part of the closure, after C9: DS-0 evidence (ledger identity at Submit and at the write for every
destination, committed memory included; cross-queue overlaps rule-32; page-list C8 report from the
pages written; the 1,076 cases against today's decoder), DS-1 lifetimes (`HeldFile`, status use
count on close), DS-2 destination leases in the ledger, cross-queue order by physical identity,
pending page-mapping copies as dependencies, no polls or self-submission (P1-6), DS-3 one completion
sequencer (status, fence, event after the C8 report; error record and event), DS-4 cancellation and
API surface. Later: DS-5 BCPack (decoder, BC2 constants, conformance cases evaluated separately,
reused where relevant and allowed; no proprietary binaries, nothing copied from the title or SDK),
DS-6 stages and latency; a XUMA DirectStorage-for-Windows backend stays possible.

## Step 1 design: the ledger as the only writer

**Today** (audit P0-1): a title mapping call is decided from xmem's `Physical` (view runs and the
sections they show), executed by umem (`State.maps`, `chunk_maps`, placeholders), and the ledger is
told afterwards (`views_shown` / `views_hidden`). Four books, one of them told last.

**Target**:
1. *Extents in the ledger.* The ledger records each mapping as an extent `(base, len, first
   backing)`, the unit of the title's call and of the OS view, beside its per-page index. xmem's
   `Physical.views` is deleted: `slice_at` becomes a ledger query resolved to the section through
   the existing `Sections` registry. umem's `maps` stay the executor's record of OS views and are
   checked against the ledger (step 0 check, extended to umem).
2. *Transactions.* `ledger::Txn` is planned first (`plan_map`, `plan_unmap`, `plan_free`): it
   validates against the ledger (unknown backing, overlap, a page not owned) and refuses the call
   before any OS change (the title gets the console's failure, and a rule-32 error says why). The
   executor then performs the OS and bind operations; `commit` publishes the transition (with its
   stream position) only for what the OS did; a failure after the point of no return is a loud
   invariant with the books left equal to the OS (the executor's own rollback), never a discarded
   result (P1-13: `hide`/`map_none` results).
3. *Retiring in the ledger.* A page unmapped while submitted work may read it is
   `Retiring(serial)` in the ledger; umem's `retiring`/`graveyard` become the executor's queue of
   what the ledger says, and a page leaves `Retiring` when the timeline passes `serial`.
4. *Checks.* Step 0's check plus: umem `maps` vs ledger extents; in STRICT, a sampled ledger vs OS
   comparison (`VirtualQuery` of the extent, and a read through the window of quiescent pages).

**Order of work**: (a) extents in the ledger and `slice_at` through it, `Physical.views` kept as a
checked mirror for one run, then deleted; (b) plan/commit with OS failures loud; (c) Retiring;
(d) checks. Each with tests through `XMemMapPhysicalPages`/`Scatter`/`Free` on the pool path (the
`enabled()` test gate removed, audit P1-15).

## Step 2 decision: one clock, the console's (2026-12-06)

The audit (P0-2) offers two corrections: (a) release a transition's binds at its stream position,
or (b) keep the call's clock and make a conflict with unfinished work that names the pages a
rule-32 error (C0's lease rule). **(b) is chosen**: on the console the CPU and GPU page tables change
at the call and every GPU access executing afterwards, including work the title sent earlier,
translates through the new tables (memory-ledger.md section 1, console-semantics.md 1). Binding at
the call is that semantics; deferring binds to the stream position would give work sent before the
call the old pages, which the console does not. What the console relies on, and XUMA must check
instead of assume, is the title's own discipline: it does not change pages that its sent and
unfinished work names. So:
1. in-flight tracking (`umem::inflight`) becomes production: always on, per page with the
   generation each access saw, sealed per submission, retired by the timeline; its cost measured;
2. the title's unmap, remap, CopyPageMappings and free paths ask it inside the transaction; a hit is
   a rule-32 error naming the page, the work (serial, recorded or submitted) and the call;
3. derived objects take the same clock: a transition invalidates them for all work recorded after
   it is processed (their owners already act before the next recording), so the copy path and the
   window path agree for every event;
4. coverage: addresses a shader computes from data (by-address reads off the memory base) are not
   set up by the renderer: the declared limit of (1); their pages are covered by the window, which
   is the console's semantics, and documented as the remaining limit.
