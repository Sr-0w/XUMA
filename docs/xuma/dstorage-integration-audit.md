# DirectStorage: audit of Darner's implementation and integration study for XUMA (2026-12-06)

Independent audit, report only: no runtime change was made. Scope: the DirectStorage
implementation of the external project Darner, compared with XUMA's Boxon-derived one, and how
XUMA can build its own from the validated parts, inside contracts C0-C9.

Short answer:
* Darner's DirectStorage is **the same code line as XUMA's** (same module text, same scheduler,
  same destination paths). It is ahead on the **API surface, completion marks (fence, event),
  error records, file lifetime and the BCPack decoder**; it is **behind XUMA on every ordering and
  coherence guarantee** (no overlap order, no status-use counting, no C8 report, decode in place
  in title memory).
* Its "DirectStorage Windows 1.4 backend" is an optional, experimental **raw-read bridge** with a
  silent Win32 fallback, not a queue backend. Not to take.
* **Nothing in Darner fixes corruption G or P1-6**: every P1-6 defect is present there unchanged.
  Darner does carry two protections that name a mechanism XUMA has not closed: a destination
  written while its memory is given back and handed out again.
* Licence is compatible (GPL-3.0-or-later on both sides). Provenance is **not clean** for the
  BCPack work: three of the four upstream repositories it cites are unavailable (DMCA takedown),
  so the reference data of the 1,076 tests cannot be obtained again. Listed as blockers (section 7).

## 1. Method, audited commit, limits

* Darner: `https://github.com/tyr0nsur/Darner`, cloned read-only into a scratch directory outside
  every XUMA tree. **Audited commit `3eb0f986b691301ed4b72d0828f75f5ee04ea08b`** (2026-12-06
  21:30 +0100, "Update mirrored source and README"; 1,009 commits, 1,145 files). Nothing of it was
  built, run or tested; its scripts were not executed. All statements about Darner are from
  reading its sources and documents.
* XUMA: worktree branch `xuma/dstorage-audit` at `139163be`. Read: `CLAUDE.md`, `AGENTS.md`,
  `docs/xuma/CONTRACTS.md` (C0-C9), `STATE.md`, `remediation.md`, `memory-ledger.md`,
  `dstorage-latency.md`, `console-semantics.md`, `runs/2026-12-05-night.md` (G),
  `audit-independent/report-phase1.md` and `report-final.md` (P1-6), and the code listed in
  section 2.
* Static reading only (a measurement run was in progress): no build, no cargo, no test, no GPU.
  Every "passes" or "fails" about a test below is what the source says, not a result I obtained.
* No reverse engineering of the title was done. Darner's sources contain names and image
  addresses of the title's internal functions; none is reproduced here (section 7, blocker L5).
* Line numbers: Darner at the commit above; XUMA at `139163be`. Paths are shortened:
  `D:` = Darner root, `X:` = `runtime/` of XUMA.

## 2. Where the code is

| | Darner | XUMA |
|---|---|---|
| DirectStorage HLE | `D:crates/darner-hle/src/modules/dstorage.rs` (4,922 lines, 48 tests) | `X:crates/boxon-hle/src/modules/vk_hle/dstorage.rs` (3,113 lines, 19 tests) |
| Start order of a queue | in `Lanes::start` (head only) | `dstorage/admit.rs` (`next_startable`, 3 tests) |
| Contract tests | none | `dstorage/contract_tests.rs` (T8.1-T8.4) |
| Stream log | `stream_log` module inside `dstorage.rs` (1383-1476) | `dstorage/stream_log.rs` (per stage, per class) |
| Native Windows reads | `dstorage/native_dstorage.rs` (85 lines), `D:tools/native-dstorage-bridge/bridge.cpp` (206 lines) | none |
| Decoded-result cache | `dstorage/store.rs` (1,080 lines, 9 tests) | none |
| BCPack decoder | `D:crates/darner-formats/src/bcpack.rs` (3,900 lines, 18 tests), `bcpack_bc2_tables.rs`, `bcpack_goldens.rs` + `bcpack_goldens/bc1..bc7.rs` (1,076 cases) | `X:crates/boxon-formats/src/bcpack.rs` (1,711 lines, 15 tests) |
| BCPack tables | `bcpack-tables.bin` (77,982 bytes) | same file, **byte-identical** (SHA-256 `1f1d4760...01c36b` on both) |
| Destination in-flight index | `IN_FLIGHT` (`dstorage.rs` 3028-3055), consumer `D:crates/darner-hle/src/pager.rs` | none (diagnostics only: `kept` ledger, `xmem::identities_at`) |
| Write reports | `darner_gpu::stream_memory_written` / `title_memory_written` | `umem::derived::wrote` / `wrote_pages` (C8), `e1watch`, `texpath` |
| Reference copy of a fork | `D:reference/larp/crates/larp-hle/src/modules/dstorage*.rs` (read-only, never built) | — |

The two `dstorage.rs` share their module documentation word for word, the `Request` layout
(0x48 bytes), the option bits, the three priority classes with `COST = [100, 10, 1]`, the 32 MiB
staging default, `execute`, `into_destination`, `into_pages`, `page_list` and the retry loops. A
normalised diff is 2,670 added and 861 removed lines, most of them in the areas of section 3.

## 3. Component by component

### 3.1 API surface

Darner (`dstorage.rs`):
* Factory: three interface ids accepted (`FACTORY`, `FACTORY_X`, `FACTORY_X1`, 42-61, 73-85); a
  real `QueryInterface` (`query_factory` 100-106, `query_instance` 110-120, `no_interface` 90-96).
* Factory table (396-413): `CreateQueue` without options at 0x18 (`create_queue_without_options`
  260-280), `OpenFile` 0x20, `CreateStatusArray` 0x28, `SetCPUAffinity` 0x30 (logged, not
  applied, 336-339), `SetDebugFlags` 0x38 (341-343), `SetStagingBufferSize` 0x40 (358-371),
  `GetStats` 0x48 (**zero-filled, marked "shortcut"**, 348-353), `CreateQueue1` 0x50.
* Queue description (245-256): the fifth field is `options`; bit 0 is "auto submit disabled": a
  queue created without it submits itself once half full (`queue` 2299-2303). XUMA has the same
  field as `unknown: u64`, "a field the title sets to 1" (`X:dstorage.rs` 189-195): Darner's
  reading explains it: by that reading the title turns auto-submission off for its queues.
* File (741-785): `Close` (no effect, handles live until the last reference), `GetHandle`
  (duplicate of the handle).
* Queue table (3219-3236): `EnqueueRequest` 0x18, `EnqueueStatus` 0x20, `EnqueueSignal` 0x28,
  `Submit` 0x30, `CancelRequestsWithTag` 0x38 (**no effect, marked "shortcut"**, 2349-2359),
  `Close` 0x40, `GetErrorEvent` 0x48, `RetrieveErrorRecord` 0x50, `Query` 0x58, `EnqueueSetEvent`
  0x60, `Query1` 0x68.
* An `abi` test module (4903-4922) checks structure layouts.

XUMA (`dstorage.rs`): one factory id (39-44); factory slots 0x20, 0x28, 0x40, 0x50 only (251-268);
file table empty beyond reference counting (453-462); queue slots 0x18, 0x20, 0x30, 0x40 only
(2009-2022); every other slot is `missing::<n>` (logs its offset). The title's call sites use
exactly those slots (both projects say so in the same comment).

**Verdict: adapt.** Take the surface (ids, `QueryInterface`, the two queue creations, the meaning
of `options`, `Query`/`Query1`, error event and record, file `Close`/`GetHandle`, the `abi`
layout tests). Do **not** take the two "shortcut" entries as they are: a cancel that does nothing
and a statistics structure of zeros are invented results (AGENTS.md rule 3). In XUMA they are
either implemented (cancel: section 3.4) or a rule-32 error when called. Value for the title
today: low (it calls four queue slots); value for XUMA: a `missing` slot is a jump into a logger,
a real surface is a contract with tests.

### 3.2 The "DirectStorage Windows 1.4 backend"

What it is (`native_dstorage.rs`, `bridge.cpp`, `tools/native-dstorage-bridge/README.md`):
* Selected with the IO mode `windows` (`Io::Windows`, `dstorage.rs` 481-494). A separately built,
  unsigned DLL (`bridge.cpp`) loaded from the executable's folder (`native_dstorage.rs` 15-36),
  which needs Microsoft's `dstorage.dll` and `dstoragecore.dll` of SDK 1.4.0 beside it.
* It serves **one case only**: the source bytes of a *compressed, file-backed* request, read into
  a host buffer the runtime owns (`Files::read_owned_at` 531-610, `read_into_owned` 2985-2987).
  Raw reads and every title destination stay on the Win32 path (`read_at` 613-629). Decoding,
  ordering, status and destination code are unchanged.
* Per worker thread: one PC DirectStorage queue of minimum capacity, one status array, one event
  (`thread_queue`, `bridge.cpp` 91-105). A read enqueues one request, one status, one event,
  submits and **waits** (158-172): synchronous, one request per submit, so none of the PC
  runtime's batching is used.
* Limits: 4 concurrent reads by default (1-16), 64 MiB staging in all, 16 MiB a request
  (`bridge.cpp` 27-28, 51-52, 60-76); a slot wait is a `Sleep(1)` loop (139-143).
* Late writes: the PC runtime writes into **bridge-owned** staging (`Pending::bytes`), copied to
  the caller only after the status is read successful (173-178). On a 5 s timeout or failed wait,
  native reads are disabled for the process and the queue, file reference and staging are
  **leaked on purpose** ("quarantine", 180-185), because a pending write cannot be cancelled.
* Every failure (busy slots, timeout, abort, any error, missing DLL) **falls back to Win32**
  (`read_owned_at` 576-609), counted and logged once per kind.
* Its own measurements (README): synthetic only; 800 of 1,200 reads fell back to Win32 at the
  default 4 slots; no game result; "not a frame-rate result".

**Verdict: do not take (keep XUMA's).** Reasons: (1) silent fallback is its design, which XUMA
forbids; (2) it adds a proprietary redistributable and an unsigned DLL for a synchronous
file read that `ReadFile` already does; (3) the leak-on-timeout and the `Sleep(1)` slot wait are
timers standing in for dependencies; (4) no measured gain. One rule in it is right and is kept
for XUMA's own read stage (section 9, step 6): **an asynchronous read never targets title
memory; it lands in runtime-owned staging and is copied under the destination's lease after its
completion is verified; a buffer whose read did not complete is never freed or reused.**

### 3.3 Scheduler and priorities

Common base: one pool, `Lanes::start` picks the class with the least virtual time and the lane of
that class with the fewest started bytes; a start is refused while the staged compressed bytes
would pass the staging limit.

| | Darner | XUMA |
|---|---|---|
| Workers | `off_the_frames_cores()` or a quarter of the processors (2-8) when the frame shares all cores; below-normal priority unless shared (`scheduler` 1088-1139, `shared_workers` 1481-1483); kept off the frame's cores | `available_parallelism()` workers, normal priority (663-674) |
| Which read of a lane starts | the head only (`start` 1589-1632) | the first read whose address destination overlaps neither a running nor an earlier waiting read (`Lane::startable` 594-600, `admit::next_startable`) |
| Overlap order in a queue | **none** | enqueue order (`Lane::writing` 584, T8.2) |
| Staging limit | the title's value raised to a floor of 256 MiB (`set_staging_buffer_size` 358-371) | the title's value (233-239) |
| Staging release | at finish; with a switch, once the source is read (`work` 1497-1512, `staging_next` 377-384) and another lane may pass a head that does not fit (`fits`/`fitting` 1635-1650) | at finish (877-880); a refused head returns `None` for every lane (845-850) |
| Queue self-submit | at half capacity when the queue's options ask (2299-2303); when full and unsubmitted (2277-2286) | when full and unsubmitted (1369-1378); half only with a switch (1388-1391) |
| Diagnostics | `stuck` watcher (1201-1373): names commands older than a limit by stage | stream log by stage and class, `texpath`, walls trace, per-5 s summary |

**Verdict: keep XUMA's scheduler; adapt three things from Darner.**
* Keep: XUMA's is the only one with an order between overlapping requests and with a start rule
  that does not block a queue behind its head.
* Adapt (a): worker placement and priority. `dstorage-latency.md` 2.2 already asks for a decode
  pool that is not "all logical cores" and runs below the title's threads; Darner's policy and
  its measurements (comment 1089-1103) are a starting point, to re-measure on XUMA.
* Adapt (b): staging given back once the source is read, and a lane passing a head that does not
  fit, as the one behaviour (not a switch). It is the "stages with their own executors" design of
  `dstorage-latency.md` 2.1 in small. Darner's tests `a_head_too_big_for_staging_lets_the_next_lane_start`
  (4342) and `staging_bounds_compressed_bytes_in_flight` (4397) come with it.
* Adapt (c): the `stuck` watcher as a diagnostic.
* Not taken: the 256 MiB staging floor (the title sizes its batches on the value it sets;
  `dstorage-latency.md` 2.2 keeps it for the read stage); self-submission (section 3.4).

### 3.4 Completion signals, errors, cancellation, late writes

**Marks.** Darner turns the status queue into a queue of *marks*: status entry, fence signal,
event (`Command` 1870-1876, `Mark` 1879-1883). `Lane::flush` (1759-1796) reaches a mark once no
waiting or running read of the lane has a smaller sequence number, then writes the entry, sends
the fence signal to a dedicated thread (`signal_later` 1930-1944, so that the signal does not
run under the scheduler's lock) or sets the event. The fence is called through the title-visible
object's method table (`Signal` 1887-1953: slots 0x08, 0x10, 0x50). Test:
`signals_and_events_come_after_the_reads_before_them` (3678-3715).

Guarantees and their limits, as written:
* A mark follows every read enqueued before it **on its own queue**. Nothing orders queues.
* Marks of different kinds are not strictly ordered among themselves: a fence signal is handed to
  another thread, so a status entry enqueued after it can be written before the fence fires.
* `EnqueueStatus` stores "pending" at once (2236); an entry enqueued again while pending is
  written complete by its **first** use (1789-1791). XUMA closed this (`StatusArray::uses` and
  `failed`, 472-477, 1320-1330, `flush` 970-983, test T8.3); Darner has not.
* Darner writes nothing to any content registry before the mark; XUMA reports to C8
  (`umem::derived::wrote` / `wrote_pages`, `work` 757-773) before `Lanes::finish` writes statuses.

**Errors.** Darner keeps, per queue, a failure count and the first failed request in enqueue
order (`ErrorRecord` 906-971, `Lane::failed` 1740-1750), an error event (`error_event` 2365-2368)
and `RetrieveErrorRecord` (2372-2401, resets the event under the lock). Test:
`a_failed_request_is_in_the_error_record` (3533). A stream that does not decode names its file
once as an error line (`damaged_file` 2462-2474). XUMA has the status entry's first failure only.

**Timeouts.** Same in both: 8 read retries with 1-128 ms sleeps (`read_into`: D 2988-3026,
X 1680-1725), 12 page-write retries (D 3139-3149, X 1903-1913), the page-list poll of 1.5 s
(D 3192-3212, X 1985-2005). Only the bridge has a real timeout (section 3.2).

**Late writes** (a write landing after its status was signalled). In both projects a request's
write is synchronous on its worker and its queue's marks wait for it, so a late write **inside
one queue** is excluded by construction (XUMA: T8.1). It is not excluded:
* across queues (no order in either project);
* for memory whose owner changed between enqueue and write (section 3.6);
* in Darner only: through a reused status entry (above).

**Cancellation.** Darner: none (`cancel_with_tag` logs; `close_lane` 1813-1833 drops what has
not started and waits for running reads). XUMA: slot missing; `close_lane` the same (1002-1023).

**File lifetime.** Darner: every queued or running read holds a reference on its file
(`HeldFile` 1957-1979, `Read::new` 1990-1997; released before completion is published,
`finish` 1664-1666). Tests: `queued_reads_keep_the_file_open_until_completion` (4284),
`closing_a_queue_releases_unsubmitted_file_reads` (4316), `read_into_rejects_a_null_source`
(4333). XUMA dereferences the request's file pointer at execution (`read_into` 1687-1689) with
no reference held: a title that releases a file with reads still queued makes this a use after
free (found by reading; not observed in a run).

**Verdicts.**
* Marks (fence signal, event): **adapt.** Closes the C3 gap "DS fence slot missing". In XUMA the
  marks of a queue go through **one sequencer in strict enqueue order**, after the C8 report of
  the reads they cover, and a fence is signalled through XUMA's own fence path (the timeline that
  answers the title's waits), not through a method-table offset.
* Status entries: **keep XUMA's** (use counting).
* Error record and event: **take**, with the C8 report of a failed request kept (audit P1-5d).
* `HeldFile`: **take as is**, with its three tests.
* Cancellation: **rewrite** (neither project has it): unstarted matching requests are dropped
  with their status reporting it and their leases released; running ones complete.
* Retries and polls: **rewrite** (P1-6, section 8).
* XUMA defect found on the way: `close_lane` clears `statuses` and `unsubmitted` (1010-1014)
  without releasing the entries' `uses` counts (`Status::drop`, 1280-1284, releases only the
  array). An entry pending on a closed queue stays pending, and its next use never completes
  (`flush` writes only when the count returns to zero). To fix in step 1 with a test.

### 3.5 BCPack decoder and the 1,076 conformance tests

**Decoder.** Both decode BC1, BC3-BC7 from the same table file. Differences in Darner
(`bcpack.rs`, `docs/bcpack.md`):
* BC2 (15 lanes, `BC2_WIDTHS` 586, `decode_bc2` 1060-1104, constants in `bcpack_bc2_tables.rs`).
  XUMA: "BC2 is left out (no title data uses it)" (`X:bcpack.rs` 1-3, 273-277).
* Lane scheduler (`lanes_strip` 749-896, `Lane` 596-747): each lane has an output budget for the
  whole request; a finished lane stops taking input while the others drain; a flushed fragment may
  omit up to two zero bytes. XUMA's `lanes_const` (437-503) has one rule of that family: on the
  **last** symbol a lane that has delivered stops stepping (460-464, test
  `completed_lane_does_not_fetch_past_final_symbol` 1700).
* Strictness: zero padding accepted; truncation, invalid terminal states and **nonzero trailing
  bytes are errors** (`decode` doc 558-561). XUMA ignores every byte after the last one needed
  (262-264).
* Output: 256-block strips written straight into the destination; **on error earlier strips are
  already written** (561). XUMA decodes all records first, then all blocks.
* Speed work: packed model tables, packed index arithmetic, thread-local history rings.
* A second, scalar decoder inside the tests (`ref_oracle` 1920-2828) and parity tests against it
  (`oracle_parity_*` 3499-3780).
* `IDENTITY` (46-50): the decoder's sources and tables as bytes, used as the key of the decoded
  cache.

**The 1,076 cases** (`bcpack_goldens.rs`, one test `independent_synthetic_goldens` 26-62):
* Per case: a name, the packed input as hex, the expected output **length and FNV-1a 64 hash**.
  No expected bytes, no texture, no title data.
* Counts (counted in the files): BC1 49, BC2 49, BC3 49, BC4 49, BC5 49, BC6H 497, BC7 334.
  By name family: 448 mode/partition, 285 BC7 control, 168 endpoint/index reference, 126
  compressor/decompressor round trips, 42 random, 7 whole requests.
* The test decodes each case into a guarded buffer (16 bytes of canary each side), compares
  length and hash, and for the 7 "request" cases also checks truncation at three cuts (error),
  8 bytes of zero padding (same output) and a nonzero tail (error).
* Reference, as `docs/bcpack.md` states it: 950 streams from an independent symbol encoder with
  expected bytes from the console development kit's own decompression function, and 126 round
  trips through that kit's compressor and decompressor. The hashes were computed by
  `D:tools/gen_bcpack_goldens.py` from a fixture file `tests/fixtures/bcpack-standalone.txt` of
  another repository at a named revision; the generator invokes no decoder.
* Coverage claimed: all 14 BC6H modes, 285 valid BC7 controls, separate endpoint and index
  dictionary references, history wrap, fragment resets, omitted flush zeros, requests up to
  1,024 blocks. Not covered by the cases: zlib-then-BCPack (covered by an HLE test,
  `zlib_then_bcpack` 4467), requests above 1,024 blocks, streams made by the title's own tools.
* The document's table says the decoder **before** that change produced 977 exact and 99
  rejected (25 of 49 BC1, 25 of 49 BC4, 49 of 49 BC2). Whether XUMA's decoder (the same family,
  with the one last-symbol rule) is in the "before" or "after" state for BC1 and BC4 **could not
  be established statically**; XUMA's run logs report no failed request, so the title's own
  streams are not known to hit it.

**Verdict: adapt, behind the provenance decisions of section 7.**
* Take the decoder (BC2, lane budgets, strict tails) and the cases; delete XUMA's present
  decoder in the same change (no two decoders).
* Keep XUMA's write discipline: decode in RAM, one copy into the destination (`execute`
  1478-1500). Darner decodes in place in title memory (`execute` 2553-2564), which XUMA cannot
  (destinations may be VRAM or write-combined, `inflate` 1517-1518) and which leaves partial
  output on error. With XUMA's scratch the "earlier strips already written" property stays
  inside the scratch.
* A nonzero tail or a rejected stream is a rule-32 error and a failed request, not a warning.
* First, before any replacement: run the 1,076 cases against XUMA's present decoder (a test
  only) to know what the title's data has been decoded with.

### 3.6 Memory destinations

Darner (`into_destination` 3062-3117):
* Address destination: guards opened (`kernel_writing`), the range entered in `IN_FLIGHT`
  (3028-3050), a slice made over the title's address and filled **in place** (decode included),
  then the write noted to the GPU side (3080-3084). No identity, no generation, no lease.
* Page-list destination: the title's list read at execution (`page_list` 3192-3212, 1 ms poll up
  to 1.5 s, then "what it holds then is used as it is"), written through one view when the pages
  are consecutive (`page_window`) or through a buffer and `write_physical` with 12 timed retries;
  if the list changed during the write, written again to the new pages, up to three times
  (3094-3115).
* CPU/GPU visibility: destinations are host memory; a note after the write tells the renderer.
* Remapped, aliased or freed memory under a request in flight: **no general mechanism.** One
  special case: `IN_FLIGHT` answers `destination_in_flight(at, len)` (3053-3055) for Darner's
  optional replacement of the title's streaming pager (`pager.rs`: "a block given back while a
  storage read still writes it rests until the read is done", 26-28, 307-321, counter printed at
  685-689). It covers **running** address writes only. The fork kept under `reference/larp`
  widens it to every **enqueued** address request with an interval index
  (`larp-hle/.../dstorage/destinations.rs`; test
  `a_block_is_reusable_only_after_its_last_overlapping_read_lands_or_is_cancelled`).
* An option keeps a page-list request to run it again into a buffer (`Replay` 2595-2666) for
  pages given up after upload.

XUMA (`into_destination` 1732-1880):
* The same two families, plus: destinations in a GPU-only view space through `write_title`
  (1749-1766); pages whose home is VRAM written by home (1767-1802); the kernel-write guard only
  for raw reads (1821-1830); pages faulted home before a kernel read (1835-1841).
* Reports: `umem::derived::wrote` (address) or `wrote_pages` (page numbers) before the status
  (`work` 757-773), `e1watch::after_ds_write`, page history, the `kept` ring and ledger
  (`BOXON_DS_KEEP`, `BOXON_DS_LEDGER`), a warning when a queue-ordered page-mapping copy is
  pending over the destination (1739-1747).
* Identity: read for the stream log only (`Note::enqueued` 1097-1103, `destination_note`
  1968-1976: "MOVED").

**Verdict: keep XUMA's write paths; rewrite destination resolution (P1-6); take from Darner only
the idea of the in-flight destination index, as a ledger lease.** Not taken: the pager
replacement, the page give-up and `Replay` (they replace a title mechanism with one of ours and
are written from the title's internals), in-place decode.

### 3.7 Decoded-result cache (`store.rs`)

A disk cache of decoded BCPack results keyed by file identity, offsets, sizes, options and the
decoder's identity, CRC-checked, off by default. Sound engineering (nothing unchecked is served).
**Verdict: do not take now.** It answers CPU decode cost, for which XUMA's plan is stages and GPU
decode (`dstorage-latency.md` 2.3); it is a second source of a request's bytes with its own
failure modes, and its upstream is unnamed (section 7, L6). Revisit only as a measured,
explicit performance item.

### 3.8 Summary of verdicts

| Component | Verdict | Reason in one line |
|---|---|---|
| API surface | adapt | real surface with tests; the two "shortcut" methods become real or rule-32 |
| Native Windows 1.4 bridge | do not take | synchronous raw reads, silent fallback, proprietary DLLs, no measured gain |
| Scheduler | keep XUMA's, adapt worker policy and staging release | XUMA alone orders overlaps; Darner's worker and staging work matches `dstorage-latency.md` |
| Completion marks (fence, event) | adapt | closes a C3 gap; needs one strict sequencer and XUMA's fence path |
| Status entries | keep XUMA's | Darner completes a reused entry early |
| Error record and event | take | missing in XUMA |
| File lifetime (`HeldFile`) | take as is | removes a use after free |
| Cancellation | rewrite | absent in both |
| Timeouts, retries, polls | rewrite | identical in both; P1-6 |
| BCPack decoder + 1,076 cases | adapt, after provenance decisions | stricter and wider; reference data unverifiable today |
| Memory destinations | keep XUMA's paths, rewrite resolution | Darner has no identity, generation or lease |
| In-flight destination index | adapt as a ledger lease | names the mechanism of section 8.1 |
| Decoded cache, pager replacement, page give-up | do not take | outside XUMA's architecture or rules |

## 4. Differences that matter for C0-C9

* C0/C1: neither project resolves a destination to page identity. XUMA's ledger can
  (`Ledger::shown_at`, `umem/src/ledger.rs` 375; committed memory has `Backing::Chunk`) but
  DirectStorage does not ask it, and the ledger has **no lease** yet (memory-ledger.md section 2
  designs one; the code has none).
* C3: XUMA: bytes and C8 report before the status, within a queue (T8.1-T8.3). Darner: bytes
  before the status within a queue, no report, reused entries early.
* C5: both: a pending queue-ordered page-mapping copy over a destination is at most a warning
  (XUMA 1739-1747; Darner nothing).
* C8: XUMA reports; one imprecision found: for a page-list request the report **reads the
  title's list again** after the write (`work` 764-769) instead of using the pages the request
  wrote (`into_destination` 1858-1878). If the list changed in between, the report names other
  pages than the ones written.
* C9: not concerned (CPU-side writes); the fence mark must signal after the queue position of
  what it covers (C9 "Interactions": C3).
* STRICT: Darner has no notion of it; every Darner path that warns and continues (retries,
  fallback, list not filled, damaged file) needs a rule-32 form in XUMA.

## 5. Benefits

* A complete, tested API surface instead of `missing` slots; the meaning of the queue option the
  title sets.
* Fence and event completion (a C3 gap closed), error records.
* A file-lifetime fix with tests.
* A stricter, wider BCPack decoder with 1,076 independent cases, if provenance allows; at the
  least, a measurement of XUMA's present decoder against them.
* Measured worker and staging policies as input to `dstorage-latency.md`.
* The destination-in-flight idea, which becomes the lease P1-6 asks for.

## 6. Risks

* **Regression of ordering.** Any wholesale import of Darner's `dstorage.rs` would remove M3's
  overlap order, status-use counting, the C8 reports, the home and GPU-only write paths and the
  decode-in-RAM rule. The integration is by component into XUMA's file, never by file.
* **Stricter decoder.** Nonzero-tail and terminal-state checks may reject streams XUMA accepts
  today. That is wanted (rule-32), but it must be found in a non-STRICT inventory run first.
* **Provenance** (section 7): taking the BCPack work imports material whose sources are no
  longer reachable.
* **Title internals in comments and modules** (L5): an import that is not reviewed line by line
  could bring names and addresses of the title into the tree.
* **Leases change timing.** A lease that makes a title mapping call a rule-32 error can turn a
  silent race into an abort in STRICT; the discovery run must come first, and what the console
  does in each case must be written before it is refused.
* **Unmeasured claims.** Darner's performance statements are its own, on other hardware and
  another renderer.

## 7. Licence and provenance

Licence: Darner's `LICENSE` is the GPL version 3; `Cargo.toml` declares `GPL-3.0-or-later`
(workspace). XUMA's runtime is `GPL-3.0-or-later`. **Compatible**; attributions must be kept.

Provenance by part:

| Part | Stated origin | Status |
|---|---|---|
| `dstorage.rs`, `store.rs`, `native_dstorage.rs` | Darner; history before 2026-12-01 squashed into one commit, authors listed by name only in `CREDITS.md` | usable under GPL; per-file authorship unknown (L1) |
| `bridge.cpp` | Darner | GPL source; needs Microsoft's SDK DLLs (L4) |
| `bcpack.rs` scheduler | adapted from another project's pull request (GPL-3.0-or-later), itself a port of a public hardware description by Microsoft (MIT, file `mdu_minirans.v`) | the Microsoft repository exists at the cited revision `2f6827d` under MIT (**verified**); the intermediate repository is unavailable (L2) |
| `bcpack_bc2_tables.rs` | constants from a third project (MIT, notice in `docs/bcpack-third-party.md`) | upstream unavailable (L2); nature of the constants: L3 |
| `bcpack-tables.bin` | "part of the format, not our work, the repository's licence does not cover them" | already in XUMA, byte-identical; unchanged exposure (L3) |
| `bcpack_goldens/*.rs` | generated from a fixture of another repository; expected outputs from the console development kit's decompressor | fixture unobtainable; oracle proprietary (L2) |
| `pager.rs`, `store.rs` | "ported from the CNF layer" | upstream not named or linked (L6) |
| `reference/larp/` | a GPL-3.0-or-later fork, "read-only" | contains title-derived material (L5) |

Blockers and unclear items:
* **L1. Squashed history.** The README says the history is kept; the repository starts at one
  commit of 2026-12-01. `git cherry-pick -x` (AGENTS.md) is possible only for later commits
  (for instance `3825c0a`, `bfc8c50`, `e93a8db`). Older code can only be credited as "Darner at
  `3eb0f986`, authors in its CREDITS.md". Not a licence blocker; a provenance weakness to accept
  explicitly.
* **L2. Unreachable upstreams (blocker for the BCPack import).** `git ls-remote` on 2026-12-06
  answers "Repository unavailable due to DMCA takedown" for the repository of the BCPack fix and
  fixture, for the repository of the BC2 constants, and for the repository of the overlapping
  pull request cited in `docs/bcpack.md`. Consequences: the fixture cannot be fetched, so the
  hashes cannot be regenerated or checked against their source; the MIT notice for the BC2
  constants cannot be checked against its origin; what the takedowns were about is not known to
  me (the notices were not read). `docs/bcpack.md` also says the work "is not described as a
  strict clean-room implementation" and involved "developer implementation inspection". The
  lead decides whether XUMA takes (a) the decoder changes, (b) the BC2 constants, (c) the cases.
  A path without that dependency exists for the scheduler alone: re-derive it from the public
  MIT hardware description.
* **L3. Format constants.** The BC2 tables are of the same nature as `bcpack-tables.bin`
  (constants of the format that cannot be derived). XUMA's asset policy has exactly one such
  exception (`X:docs/asset-policy.md` 29-40, "Nothing else of this kind is accepted"). BC2
  support needs the policy extended by the owner, or stays out.
* **L4. Proprietary runtime.** The bridge depends on Microsoft's redistributable DLLs. Moot: the
  bridge is not taken.
* **L5. Title internals.** Darner's `dstorage.rs` (comment at 2242-2252), `pager.rs` and the
  `reference/larp` sources name internal functions and image addresses of the title, and
  `reference/larp/shaders/replace/` holds decompiled programs of the title (its own README says
  so). `damaged_file` (2457-2461) names players. None of this may enter XUMA: every imported hunk
  is reviewed and such text removed. XUMA's copy of the half-submit comment already has the
  addresses removed.
* **L6. "CNF".** Two modules are "ported from CNF", "GPL-3.0 as ours", with no link. Unclear
  provenance; neither module is taken.

## 8. Corruption G and P1-6

### 8.1 Corruption G

Facts from XUMA's runs (not re-measured): crashes at a fixed object 0x55d662001 inside the
DirectStorage resource [0x55d600000, +0x120000); the title's relocation pass rewrites that
resource after its write; a second resource [0x55d600000, +0xaa4e0) lands at the same address
186 ms later and is relocated again; in the instrumented runs the order held; the crashing run
executed an unrelocated value; the resource is committed memory, not a pool view (vk184 note).

**Demonstrated (by reading XUMA's code; none observed in a G run):**
1. *The "MOVED" check does not see committed memory.* `xmem::identities_at` (`xmem.rs`
   1296-1301) returns `(0, 0)` for every page that is not a view of physical pages. For a
   destination in committed memory the identity at enqueue and at the write are both zeros, so
   "0 MOVED of 145,451 requests" (vk109) says nothing about the G resource: a free and a new
   commit at the same address between enqueue and write is invisible to it.
2. *No lease, no generation at the write.* An address destination is a raw pointer taken from
   the request at execution (`into_destination` 1842-1843). Memory freed and handed out again
   since the enqueue is written as if nothing happened.
3. *No order between queues.* `admit::next_startable` orders overlapping address destinations
   inside one lane only. Overlaps across lanes are counted only with `BOXON_DS_LEDGER`
   (`kept::record` 2957-2982, `cross_lane`, info level); the status of one queue says nothing
   about another queue's request into the same bytes.
4. *File object lifetime* (section 3.4): a use after free if the title releases a file with
   reads queued; the bytes written would then come from whatever the freed object's memory names.

**Plausible (mechanism exists in the code, consistent with the facts, not observed):**
* *A request landing in recycled memory.* The G address is recycled within 186 ms; a request of
  the first resource still queued or running when the title gives the block back and takes it
  again, or two requests of different queues over those bytes, would put raw file bytes over a
  relocated resource: the observed shape (raw values where pointers belong). Both Darner and the
  fork it keeps for reference built a protection against exactly "a block given back while a
  storage read still writes it" (`D:pager.rs` 26-28 and 307-321, `D:dstorage.rs` 3028-3055, larp
  `destinations.rs`). Caveat: they protect their **own replacement** of the title's allocator;
  that the title's allocator does this on the console, or in XUMA, is not shown. Darner's
  running-only version would also miss a request still queued.
* Queue latency makes it timing-dependent (vk150: median 11 ms, P95 157 ms, maximum 834 ms
  before a worker starts a request), which fits an intermittent fault tied to machine load.

**Hypothesis (no supporting code path found, or already covered):**
* *The relocation pass running before the bytes, inside one queue.* Excluded by construction in
  XUMA since M3 (T8.1, T8.3), unless through point 2 or 3 above.
* *A wrong decode.* The G resource is relocated data, not block-compressed texture data; BCPack
  is not on its path. zlib output shorter than the destination is already a rule-32 error.
* *The file use after free.* Possible in principle, no sign of it (the bytes seen are the right
  file's raw values).

**What Darner offers for G:** no fix. Its DirectStorage has fewer ordering guarantees than
XUMA's. Its contribution is the named mechanism above and the index idea; XUMA's form of it is
the lease of step 2, which also gives the measurement that decides the question: a rule-32 error
"a DirectStorage destination changed identity between Submit and the write" (or its count of
zero over G runs).

### 8.2 P1-6

Every item of P1-6 is present in Darner in the same form:

| P1-6 item | XUMA (`dstorage.rs`) | Darner (`dstorage.rs`) |
|---|---|---|
| Destination resolved at execution, raw pointer, no lease | 1732-1880 (1842-1843) | 3062-3117 (3075) |
| Pending queue-ordered remap over the destination | warning, 1739-1747 | not looked at |
| Page list polled 1 ms up to 1.5 s, then used as it is | `page_list` 1985-2005 | `page_list` 3192-3212 |
| Page write: 12 timed retries, then failure the title never reads | `into_pages` 1883-1935 | `into_pages` 3120-3171 |
| File read: 8 timed retries | `read_into` 1680-1725 | `read_into_buffer` 2988-3026 |
| A full queue submits itself before the title's Submit | `queue` 1369-1378 | `queue` 2277-2286 |
| Order by address, inside one queue only | `admit.rs` | none at all |

**Demonstrated:** Darner has no correction for P1-6. **Useful for P1-6:** (a) the queue option
(section 3.1): the title disables auto-submission, so a self-submitted queue is not something the
console does for this title; what the console does with a queue full of unsubmitted commands is
not established, and until it is, that case is a rule-32 error, not a submission; (b) the
in-flight index, as the lease; (c) the bridge's staging rule for asynchronous reads.

## 9. Integration plan

Ordered; each step is validated by its synthetic tests first (through the objects' own method
tables and the `XMem*` production entry points on the pool path, as `contract_tests.rs` and
`step5-tests.md` do), then a non-STRICT inventory run, then a STRICT run. No step adds a switch
that changes behaviour silently; diagnostics stay named and off by default.

**Step 0. Evidence, no behaviour change.**
* Identity at Submit and at the write for every destination, committed memory included, from the
  ledger (`shown_at`: page number and generation), replacing the stream-log-only "MOVED" print.
  A difference is a counted rule-32 error naming the request, both identities and the transition
  between them.
* Overlapping requests of different queues pending at the same time: counted always (today only
  with `BOXON_DS_LEDGER`), rule-32.
* A destination page the ledger does not know: counted, rule-32 (C0: no unledgered write).
* The C8 page-list report uses the pages the request wrote.
* The 1,076 cases run against the present decoder, as a test (needs decision L2 c).
* Tests: a request into committed memory freed and committed again between enqueue and start
  (workers held by an earlier overlapping request) is reported; two queues over the same bytes
  are reported; a page-list request whose list changes after the write reports the written pages.
* Contracts: C0 (identity asked of the ledger), C8.2. Check: the new rule-32 kinds counted in
  the tests; 0 or a number in the next G-sampling run.

**Step 1. Lifetimes.**
* `HeldFile` from Darner with its three tests. `Status::drop` releases its use count (the
  `close_lane` defect). An entry enqueued on a closed queue is refused loudly, not left pending.
* Tests: Darner's two file tests; a status entry dropped by `close` completes at its next use.
* Contracts: C4 (nothing is destroyed while work that reads it is pending).

**Step 2. Destination leases (P1-6, the core).**
* At the title's Submit each request resolves its destination to page identities and takes a
  **write lease** in the ledger (holder: the request; released when its report is made). Page
  lists are read at Submit, where the title's protocol makes them valid; a page unknown then is
  a rule-32 error and a failed request. The 1.5 s poll, the "written to its new pages too" loop
  and the page-write sleeps are removed; a host failure is a rule-32 error.
* Ledger transactions that conflict with a lease (unmap, free, decommit, remap of a leased page)
  follow remediation step 2's decision: a rule-32 error naming the page, the request and the
  call, after the console's behaviour for that case is written in `console-semantics.md`.
* A queue-ordered page-mapping copy pending over a destination is a dependency: the request
  waits for that queue position (woken by the ledger's transition), or the case is a rule-32
  error; never a warning.
* Order by **physical identity across all queues**: `admit` works on page identities and the
  global submit sequence; two requests over the same bytes land in submit order whatever their
  queues and whatever addresses or page lists name the bytes.
* A queue full of unsubmitted commands: rule-32, no self-submission.
* Tests (the audit's P1-6 list): a request over a destination with a deferred remap pending puts
  its bytes in the pages shown after the remap, or is refused aloud; overlapping page-list and
  alias destinations land in submit order; no outcome depends on a sleep (the tests run with the
  workers held and released by events); T8.1-T8.4 unchanged.
* Contracts: C0 (lease in the ledger, in `Ledger::check`), C3, C5, C8 (exactly one content
  version per request). STRICT check: every DirectStorage write is under a lease whose
  generation matches at the write.

**Step 3. One completion sequencer.**
* Marks per queue in strict enqueue order: status entry, fence signal, event; each after the C8
  report of every read before it. The fence goes through XUMA's fence path. `EnqueueSignal` and
  `EnqueueSetEvent` slots implemented (adapted from Darner's `Mark`).
* Error record and error event (taken from Darner).
* Tests: Darner's `signals_and_events_come_after_the_reads_before_them` and
  `a_failed_request_is_in_the_error_record` ported to the contract tests; T8.1 extended: when
  the fence value or the event is observed, the bytes are in memory **and** a derived object
  registered over them has its content version raised; a status enqueued after a fence is never
  seen before it.
* Contracts: C3 (closes "DS fence slot missing"), C6, C8, C9 interaction with C3.

**Step 4. Cancellation and the rest of the surface.**
* Cancel by tag: unstarted matching requests are dropped, their status reports it, their leases
  are released; running ones complete. Factory ids, `QueryInterface`, the two queue creations,
  `Query`/`Query1`, file `Close`/`GetHandle`, the `abi` layout tests. Statistics: real counters
  or a rule-32 error when called.
* Tests: Darner's surface tests ported; a cancelled request never writes after its status.
* Contracts: C3, C0 (a released lease frees the page for the title's next call).

**Step 5. BCPack (after decisions L2, L3).**
* Replace the decoder with the adapted one; keep decode-in-RAM and the single copy; nonzero tail
  and rejected stream are rule-32 errors. BC2 only if the asset policy is extended.
* Tests: the 1,076 cases; XUMA's 15 decoder tests; a differential test of the old and new
  decoders over streams from XUMA's own test encoder before the old one is deleted; the HLE's
  `zlib_then_bcpack` and BC request tests.
* Contracts: C7-style ownership: one decoder, one table file; its identity recorded for any
  future cache key.
* Run check: non-STRICT inventory of rejected streams on the reference save before STRICT.

**Step 6. Stages and latency (`dstorage-latency.md`).**
* Read stage: overlapped reads on a completion port into runtime-owned staging; the staging rule
  of section 3.2; staging given back when the source is read; another lane may pass a head that
  does not fit (Darner's tests). Decode pool sized and prioritised from measurements (Darner's
  policy as the first candidate). A request whose destination is not ready parks on the ledger's
  transition, never in a poll (already required by step 2).
* Tests: the scheduler unit tests; per-class latency counters; no thread sleeps in the request
  path (a test that fails if a timer fires).
* Contracts: C3 unchanged (order and status rules of steps 2 and 3 hold whatever the executor).
* Performance compared only between runs of the same profile; fidelity sheets as for any pass.

Not in the plan: the Windows bridge, the decoded cache, the pager replacement, page give-up.

## 10. What could not be established statically

* Whether XUMA's present BCPack decoder passes the 1,076 cases (needs a test run; step 0).
* Whether the title ever has two requests over the same bytes pending on different queues, or
  gives back memory that a pending request names: needs the step 0 counters in a run.
* Whether the title calls `EnqueueSignal`, cancel or the error record in gameplay (XUMA's runs
  report no `missing` slot called; not re-checked here).
* The console's behaviour for: order across queues, a full unsubmitted queue with
  auto-submission disabled, a reused pending status entry, a destination remapped under a
  pending request.
* Any Darner behaviour at run time: none of its tests was run (57 DirectStorage tests, 19 BCPack
  tests of which one holds the 1,076 cases);
  its performance statements are quoted, not verified.
* The content and scope of the takedown notices of the three unavailable repositories; the
  identity of "CNF"; whether the expected hashes of the cases really come from the stated oracle.
* Whether the `larp` fork's wider destination index reflects a fault its authors measured or a
  precaution.

## Lead decisions (2026-12-06)

* The integration plan is **approved**. Steps 0-4 (evidence, lifetimes, destination leases in the
  ledger with cross-queue order by physical identity, one completion sequencer, cancellation and
  API surface) are part of XUMA's architectural closure; they start **after C9 is finished**.
* **BCPack** (step 5): the DMCA takedowns of the cited upstream repositories are not by themselves a
  reason to set their contributions aside. The decoder changes, the BC2 constants and the 1,076
  conformance cases are evaluated **separately**: each is reused when it is technically relevant and
  its licence and rights allow it, rather than written again. Excluded in every case: proprietary
  binaries, and code copied directly from the title or from the console SDK.
* **DirectStorage for Windows**: the option of using it later through **our own backend** is kept
  (Darner's raw-read bridge is not taken; a XUMA backend would sit under the same contracts: leases,
  order, C8 report before status, no silent fallback).
* Priority unchanged: structural correctness, fidelity, stability, performance.
