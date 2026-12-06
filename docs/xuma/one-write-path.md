# One write path (remediation step 3 of the independent audit)

Date: 2026-12-06. Branch `xuma/one-write-path`. Scope: step 3 of
[audit-independent/report-final.md](audit-independent/report-final.md) section 6 and its findings
P0-3, P1-1, P1-2, P1-3, P1-4, P1-5. Contracts: C1, C3, C8 ([CONTRACTS.md](CONTRACTS.md)). The
ledger, xmem and the mapping code are step 1 (the lead agent's); what this step needs from them is
in section 8 as requests, not done here.

Status words: **done** (in the code, with a test that fails before and passes after), **done, not
tested** (in the code, no test drives it), **designed** (not in the code).

## 1. The rule

Every write of title memory is reported once, by the writer, when its bytes are there, to one
place: the derived registry (`umem::derived`). The registry resolves the write to the objects made
from those bytes through every address that shows their pages, orders it by the title's stream
position, and hands each object's owner one notification with the cause. No other component keeps
an index from addresses to derived objects, and no writer has a private channel to one consumer.

## 2. The writers

| Writer | Where it reports | What it reports | Position | Status |
|---|---|---|---|---|
| DirectStorage, address destination | `dstorage.rs` `work`, after the request ran, **whatever its result** | the destination range (`derived::wrote`) | the title's, at the write | done, not tested for the failed request (P1-5d) |
| DirectStorage, page list | the same place, whatever the result | the pages by number (`derived::wrote_pages`); a page the ledger does not know is a rule-32 error | the title's | done, not tested |
| Kernel read (`ReadFile`, `fread`) | `files.rs` `kernel_read_done`, when the call returned | the whole request (`derived::wrote`); a read still pending over memory an object is made from is a rule-32 error | the title's | done (boxon-hle test) |
| HLE writes through `kernel_will_write` / `title_memory_written` (page windows, GPU-only views, homes) | boxon-gpu-vk `watch/live.rs` `live_wrote` | the range (`derived::wrote`) | the title's | done (boxon-gpu-vk test) |
| The title's CPU stores | the page guards note the 64 KiB block; the note travels in the event stream (`WRITTEN`); `VulkanBackend::title_written` reports it | the block, as a write **by page** (`derived::wrote_at`, `Writer::TitlePage`) | the event the batch leads | done |
| The renderer's own GPU writes into title memory (buffer copies, labels, read-backs, write-backs, exact-home write-backs) | `derived_gpu_wrote` | the range, `Writer::Gpu`, the writing copy excepted | the event being handled | unchanged |
| Mapping changes | **not a write**: the ledger's transitions | identity | the transition's | done (P1-3) |

Three kinds of report, one enum (`umem::derived::Writer`): `Title` (exact bytes, the title's
side), `TitlePage` (a store somewhere in the range), `Gpu` (the renderer's GPU work). The owner is
told the strongest cause of the batch: `Content` (an exact title write; with `whole`: the writes
cover every byte of the object), `PageContent`, `GpuContent`.

Two resolutions, by who reports:
* a writer on the title's side reports **at the write**: the address is resolved with the ledger
  as it is (`Registry::wrote`);
* the renderer reports **for the event at its position** (the guards' notes, its own GPU writes):
  the address is resolved with what it showed at that position, that is the ledger's answer with
  the transitions still pending undone (`Registry::wrote_at`, `views_at_position`). This closes
  P1-5c: a store through A noted before the title unmapped A reaches the page's other views.

## 3. Ordering (P1-1)

The registry kept transitions and reported writes in one FIFO and stopped at the first entry
stamped after the owner's position. A write reported by the renderer for event 101 was queued
behind transitions the title, ahead of the renderer, had made at event 150, and was told at event
150: Executes 102 to 149 drew the copy stale, with no rule-32 error since the copy was not marked.

Now: transitions keep their FIFO (their order among themselves is the ledger's, and one without a
position goes with its predecessors); reported writes are kept apart (`Registry::writes`) and
every one whose stream position the owner reached is applied at `advance`, with the transitions
applied at the same time. Within one batch an object whose mapping changes is told of the mapping
only, as before.

## 4. GPU-written textures (P0-3)

### 4.1 The console and the two options

On the console the texture is its memory: a CPU store and a GPU write both land in the same bytes,
in the order they happen. Here a GPU-written texture is an image of ours unless it can be bound in
place. The audit names two answers: GPU-written textures as pages (in place), or exact tracking of
CPU writes over the copies with an ordered merge.

**In place is the only form that is the console's by construction**, and it exists
(`make_linear_in_place`, tested by T5): a linear texture whose layout the driver takes is the
title's pages, and nothing below applies to it. It cannot be the whole answer: the console's
swizzled and tiled layouts are not layouts a host GPU renders to, so those textures need a copy for
a format reason (the case the native-like rule allows: "a temporary copy where a resource format
strictly needs it, justified and coherent"). The question is then how a copy stays coherent.

**Exact tracking of CPU stores is not available at the guards.** A guard fault gives the address
of the first store into a 64 KiB block; the block is then open and further stores are not seen
until it is guarded again. Two ways to recover the bytes were considered and rejected:
* a snapshot of the block at the fault, compared at the next batch: a write-back of the same
  texture lands in title memory from the GPU without a fault, so the comparison attributes the
  GPU's own bytes to the CPU, and a later GPU write of the copy would be overwritten with them;
* keeping the block closed and emulating every store: a trap per store, on blocks the title also
  fills with bulk copies.

### 4.2 The choice: one authority per copy at each stream position

A copy and its title memory are two holders of one texture. What makes them coherent is not
tracking bytes but knowing, at every stream position, **which holder has the newest bytes**, and
moving the authority only by a whole, ordered synchronisation:

* `TexWatch::gpu_ahead` holds the copies the GPU wrote (or may have written) since the copy and
  its title memory were last made equal. For those the copy is the authority (C8.7) and title
  memory is older.
* A copy that is not in it holds exactly what its title memory held at its last synchronisation:
  title memory is at least as new for every byte. **Any reported write of its memory, exact or by
  guard block, is then applied by a fill**, which cannot undo anything. This is the case of the
  audit's scenario and of water-differential.md H1 (the title initialises or patches a simulation
  texture with plain stores, then runs a pass over it): the store was dropped; it now reaches the
  GPU's next read.
* The two synchronisations are a **fill** (title memory into the copy, recorded ahead of the next
  lists) and a **write-back** (the copy into title memory, recorded at the end of the list that
  wrote it). Both are whole-texture and ordered on the queue, so after either the two holders are
  equal from that queue position on.

Transitions, with the place in the code:

| Event | Effect |
|---|---|
| The GPU writes the copy: a render or depth target bound (`set_targets`, the parallel prepass), a clear, the destination of a copy or resolve, an op reading a hooked unordered slot (`texback_read`) | a fill still due to the copy is recorded first (it runs before the write on the queue: a partial GPU write lands over what title memory held), then `gpu_ahead` (`gpu_wrote` -> `TexWatch::gpu_writes`) |
| A submission | every watched unordered copy **without a read hook** becomes `gpu_ahead`: the renderer does not know which list stores through a slot that shows it (direct descriptors) (`TexWatch::submitted`) |
| A fill from title memory is recorded | not `gpu_ahead`, unless a list recorded since the last submission wrote the copy (the fill runs ahead of that list) (`synced_by_fill`) |
| A write-back is recorded | not `gpu_ahead` (`synced_by_write_back`) |

What the owner does when the registry tells a copy (`derived_reach`):

| Cause | Copy not ahead (title memory is the authority) | Copy ahead (the GPU copy is the authority) |
|---|---|---|
| `Content` (exact title write) | fill owed (C8.4) | fill owed: the title's side wrote, so title memory becomes the authority. If the write covers only part of the texture the fill also takes bytes older than the GPU's: rule-32 error "an exact title write of part of a texture copy that holds GPU writes not in title memory" |
| `PageContent` (guard block) | fill; owed and ahead of the next lists when the copy has a GPU-written description (the next list may write it), inside the refills' budget when the title only reads it (C8.4) | **not applied; rule-32 error** "a CPU store reported by page over a texture copy that holds GPU writes not in title memory" (the bytes of the store are not known and a fill would undo the GPU's writes) |
| `GpuContent` (our GPU work wrote title memory) | fill owed | left as it is, counted (C8.7; listed deviation: a raw GPU copy by the title into the memory of such a texture does not reach its copy) |
| `Mapping` | fill owed (the address shows other pages) | the same |

A fill of a copy that is ahead and is not owed (a retry due by time, a partial fill's turn) is not
made (`refresh_dirty`, counted "fills left out, the GPU copy being the authority").

**The write-back does not overwrite a CPU store.** A written-back copy (the kinds of
`texback.rs`) is ahead only inside the list that touches it: at every event boundary it equals its
title memory. A store reported at a later position therefore always finds the copy not ahead and is
applied by a fill ahead of the next lists; the write-back at the end of that list writes the store
back with whatever the GPU changed. That is the audit's test ("the pattern is in title memory and
was what the GPU read").

### 4.3 What this does not make exact, and what would

Said aloud, not hidden:
1. **A store by page over a copy that is ahead cannot be merged.** It is a rule-32 error at each
   report (the 390,165 reports of vk171 were silent). Which copies: render targets and depth the
   GPU wrote since their last fill, and every unordered copy without a read hook. Many of these
   reports are for a neighbour in the 64 KiB block; the error says so. A STRICT run aborts on the
   first one: that is the state of the contract, and the inventory of a non-STRICT run now counts
   them per texture.
2. **A store that races the write-back.** If the title stores into a written-back texture's memory
   without having waited for the GPU work that writes it back, the write-back (the whole texture)
   can land after the store and erase it; on the console only the texels the GPU wrote would be
   lost. Not detected today.
3. **The kinds table** (`texback::KINDS`) still decides which copies are written back. It is a
   list of what the title's CPU reads, found by measurement, not a property of the architecture.

The design that removes all three (**designed**, not built: it changes the page guards on the
title's side, which run on title threads, and needs a run to validate): *synchronisation on
access*. The title memory of a copy that is ahead is made inaccessible (no read, no write); the
first CPU access faults, the handler asks the renderer for the copy's write-back at the title's
current stream position, waits for its completion (a dependency, not a delay), then lets the
access go on; if it was a store, the guard's report follows as today and finds the copy not ahead.
Every access then sees the console's bytes, the merge is the order of the stream, no store is
dropped, and the kinds table goes (a copy is written back when the CPU touches it, not by kind).
The cost is one GPU round trip per first CPU access to a texture the GPU wrote since; the blocks a
texture shares with other data make neighbours pay it too, which is what a run has to measure.
Until then the error of point 1 stands.

## 5. No unsubscription (P1-2)

`gpu_wrote` took a copy that was the destination of a GPU copy or resolve out of the watch and
dropped its fill key. It now marks the copy ahead (section 4) and nothing else: the copy stays
registered and watched, an exact write of its memory or a change of its pages reaches it, and it
is not evictable while ahead (`evictable`: an evicted copy is made again from title memory, which
does not hold the GPU's bytes). A notification for a copy that is not watched, outside the polled
mode, is a rule-32 error (two messages: a write, a page change), and so is a live copy leaving the
watch for lack of a fill key.

## 6. Mapping changes are not writes (P1-3)

boxon-gpu-vk `title_memory_remapped` and `title_memory_unmapping` noted their range as written
byte for byte; the registry fanned it out to every view of the pages and refilled copies at other
addresses, GPU-written ones included. The notes are removed. Identity is the ledger's transitions,
applied by the registry at the changed address only (C8.1).

## 7. Deleted

* vkback `TexWatch`: `by_title`, `by_dev`, `Entry::dev`, `set_dev`, `written` (address and backing
  matching, the backing lookups under umem's state lock), `exact_only`, the H1 instrument
  (`guard_unapplied`, `guard_unapplied_take`, `GuardUnapplied`, the `eprintln!` line), the
  `reports` counters; `watch_texture`'s backing pieces argument.
* vkback `title_written_exact`, `parse_written_flagged`; `gpu_wrote`'s removal from the watch and
  of the fill key.
* vicrec `WRITTEN_EXACT`; boxon-gpu-vk `LIVE_EXACT`, `live_note_exact`, `live_take_exact`,
  `vicrec_exact_flag`, the exact pairs of the `WRITTEN` event: the event stream carries the guards'
  blocks only.
* The exact notes of the map and unmap hooks.
* umem `derived`: `wrote_except`, the `gpu: bool` of a pending write (now `Writer`), the single
  FIFO for writes.

Kept on purpose: `Prepared::NotNow`'s list of held ranges (its byte total decides whether a partly
mapped texture is read again); the retries of refused fills.

## 8. Not done, and requests

Not done here:
* **P1-5a, the window between a fill and its guard.** A copy's guard is asked for when the fill is
  recorded and goes up at the title's next batch; a store between the fill's execution and the
  guard is not seen until the next store. Designed: the guard is armed before the fill is
  recorded (the renderer asks the title's side synchronously, or records the fill only once the
  arming is acknowledged in the stream); where the arming has to be put off (a remap under way) the
  block counts as written once when it is armed. It changes the guard request path between vkback
  and boxon-gpu-vk (today a polled list fetched at each batch) and was left out of this time box.
* **Section 4.3**: synchronisation on access; the race of point 2; the kinds table.
* **P1-5d has no test**: a failed DirectStorage request is reported (the report no longer depends
  on the result) but no test makes a request fail.
* **Unordered buffer views**: stores by the title's shaders through them are still not reported
  (the gap already listed under C8).
* **A game run.** Nothing here was run in the title. The first non-STRICT run gives the count of
  section 4.3 point 1, which decides how urgent synchronisation on access is.

Requests to the ledger's owner (step 1), none of them needed for what is done here:
1. `xmem.rs` `pages_written` reports by address through `kernel_will_write` /
   `title_memory_written`, once per address that shows the pages, and the DirectStorage worker
   reports the same pages by number: a duplicate (harmless: an object is told once per batch).
   The report belongs with the writer, by page number (`derived::wrote_pages`), and
   `kernel_will_write` should lose its second role as an "after" notice.
2. A writer scope in the ledger (the lease of memory-ledger.md): `(page number, generation,
   offset, length)` taken at the title's Submit and reported at completion, so that a report names
   the page that was written even if its mappings changed during the write (today the title-side
   report resolves the address when the write completes).
3. Overlapped kernel reads: a completion hook (the title's `GetOverlappedResult` / completion
   port) to report when the bytes land; today a pending read over derived memory is a rule-32
   error.

## 9. Tests

| Finding | Test | Where |
|---|---|---|
| P0-3, the store reaches the GPU's next read | `a_cpu_store_into_a_gpu_written_copys_memory_reaches_what_the_gpu_next_reads` | vkback `tests/memory_contracts.rs` |
| P0-3, order with GPU writes, rule 32 | `a_cpu_store_over_gpu_writes_that_are_not_in_title_memory_is_a_rule_32_error` | the same |
| P0-3, the authority's transitions | `a_copy_is_ahead_of_title_memory_from_a_gpu_write_to_the_next_sync` | vkback `texwatch.rs` |
| P1-1 | `a_write_is_not_blocked_behind_a_transition_stamped_later` | umem `derived.rs` |
| P1-2 | `a_copy_destination_keeps_receiving_writes_and_remaps` | vkback `tests/memory_contracts.rs` |
| P1-3 | `a_remap_elsewhere_is_not_a_write_of_a_gpu_written_copy` (renderer), `a_mapping_change_is_not_a_write_and_a_writer_reports_its_bytes` (the hooks) | vkback `tests/memory_contracts.rs`, boxon-gpu-vk `watch.rs` |
| P1-4 | `a_guard_report_is_told_by_page_through_every_view` | umem `derived.rs` |
| P1-5b | `a_kernel_read_is_reported_when_its_bytes_are_there` | boxon-hle `files.rs` |
| P1-5c | `a_write_reported_at_a_position_reaches_the_views_of_that_position` | umem `derived.rs` |
| exact write coverage | `an_exact_write_says_whether_it_covers_the_object` | umem `derived.rs` |

Results (before and after) are in section 10.

## 10. Implementation status (2026-12-06)

Built and run on the branch (RX 7800 XT, no game run in progress at the time):
* `cargo build --release -p boxon`: builds.
* `cargo test --release -p umem`: lib 90 passed; one integration test fails,
  `sparse_mode::the_title_window_holds_every_title_address_at_its_own_offset` (umem's commit and
  locate, code this branch does not touch). **Not checked against the base**: a game run started
  before the base could be run for it.
* `cargo test --release -p vkback --lib`: 191 passed, 3 ignored.
* `cargo test --release -p vkback --test memory_contracts`: 17 passed, 1 ignored (T13, as before).
* `cargo test --release -p boxon-gpu-vk --features vklive --lib a_mapping_change_is_not_a_write`:
  passed. `cargo test --release -p boxon-hle --lib a_kernel_read`: passed. The other tests of these
  two crates were **not run** (boxon-gpu-vk's tests do not compile without `--features vklive`, as
  on the base).

Before the change (the same tests on the base commit f9588a5c, with the base's entry points:
`title_written_exact` for an exact report, `wrote_except` in the registry):

| Test | Base | Branch |
|---|---|---|
| `a_cpu_store_into_a_gpu_written_copys_memory_reaches_what_the_gpu_next_reads` | fails: 4,096 of 4,096 words are the older bytes | passes |
| `a_cpu_store_over_gpu_writes_that_are_not_in_title_memory_is_a_rule_32_error` | fails at the counter (the base has neither the counter nor the error; the copy itself is kept on both) | passes |
| `a_copy_destination_keeps_receiving_writes_and_remaps` | fails: 4,096 of 4,096 words are the GPU copy's after the exact write | passes |
| `a_remap_elsewhere_is_not_a_write_of_a_gpu_written_copy` | passes (the test's title model never sent the hooks' notes; the hooks are tested in boxon-gpu-vk) | passes |
| `a_write_is_not_blocked_behind_a_transition_stamped_later` | fails: nothing told at event 5 | passes |
| `a_write_reported_at_a_position_reaches_the_views_of_that_position` | fails: nothing told | passes |
| `a_mapping_change_is_not_a_write_and_a_writer_reports_its_bytes`, `a_kernel_read_is_reported_when_its_bytes_are_there` | **not run on the base** (a game run started); by reading: the hooks called `live_note_exact`, and `ReadFile`/`fread` reported nothing after the read | pass |
| `a_guard_report_is_told_by_page_through_every_view`, `an_exact_write_says_whether_it_covers_the_object`, `a_copy_is_ahead_of_title_memory_from_a_gpu_write_to_the_next_sync` | new interfaces, no base form | pass |

Not validated: no game run was made with this branch. What a first non-STRICT run has to show is
in section 8.
