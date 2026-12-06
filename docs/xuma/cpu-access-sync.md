# Synchronisation on CPU access to GPU-written copies

Date: 2026-12-06. Branch `xuma/cpu-access-sync` (from `vulkan/xmem-windows` 5571e998). Follows
[one-write-path.md](one-write-path.md) section 4.3 and run vk174. Contracts C1, C3, C8.7.

Status words as in one-write-path.md: **done** (in the code, with a test on the production path),
**done, not tested** (in the code, only a game run can drive it), **designed** (not in the code).

## 1. What vk174 says

vk174 (non-STRICT, 20 min, the merged step 3) has one rule-32 class: "a CPU store reported by page
over a texture copy that holds GPU writes not in title memory", 22,011 times.

* **Five textures in all** (the stats line: "22011 on 5 textures"), against 685 copies ahead of
  their title memory and 12,587 watched. The class is narrow.
* The log names two of the five (rule 32 prints its first 16 hits): `0x293768b5640` and
  `0x293768b57f0`, both 32x32 format 42 with unordered access (flags 0x300004), 0x48000 bytes of
  title memory each, at 0xdcb8f0000 and 0xdcbb60000. They alternate frame by frame from frame 1627
  (1627: one, 1628: the other, ...): a pair written in turn.
* The rate is steady: +119 to +120 per stats window to the end of the run.
* Both ranges start on a 64 KiB boundary and are 4.5 blocks long: four of the five blocks of each
  hold nothing but the texture. Only the last block (half of it) can hold a neighbour.

**Own bytes or a neighbour: the log cannot tell, and what it shows points to the textures' own
bytes.** The error line did not carry the block that was reported, so the split asked for is not
in vk174. What is there: five textures only, a steady per-frame rate on a pair used in turn, and
ranges that own four blocks out of five. A neighbour's store would have to fall in the one shared
half block of each, every frame. So finer guards are not the answer to this class: the title's CPU
writes these textures. The three other textures are not named by the log.

The instrument that was missing is now in the code: the registry hands the owner the reported
range (`Invalidation::at`), the error line says whether it lies wholly inside the texture's own
bytes, and the stats print the split and the eight textures with the most reports
(`stores not applied: texture ... N reports, M wholly inside its own bytes`). The next run answers
the question exactly for whatever is left.

These two copies are unordered textures that are not written back (no read hook), so the renderer
counts them written by every submission once an unordered slot shows them
(`TexWatch::submitted`). Whether the GPU really writes them each frame is not known either; the
mechanism below is right in both cases.

## 2. The mechanism (store side: done)

A store of the title's into the memory of a copy the GPU writes waits until that memory holds what
the GPU wrote; then it lands over it, as on the console, and the guards' report finds nothing to
merge.

1. **Which blocks.** vkback names the ranges of every copy the GPU writes or may write (a
   GPU-written description at `watch_texture`; any copy at its first GPU write, `gpu_writes`): a
   guard request with the `SYNC` bit (`texwatch.rs`), taken by the PE side with the others. The PE
   side keeps them per block (`watch/live.rs` `SYNCED`, lock-free for the fault handler; the other
   views of such a block's pages in `SYNC_COVER`). **done** (boxon-gpu-vk test for the marks).
2. **The fault.** The write-fault handler (`watch.rs` `on_write`), before it opens a guarded block
   or makes the store beside it, calls `live::sync_before_store`. For a marked block the thread
   sends a `SYNC` event (address, length, token) in the event stream, behind everything sent so
   far, hands it over at once, and calls `OP_LIVE_SYNC(token)`, which returns when the renderer has
   answered and the GPU has run the write-backs. No lock of the guards is held while it waits. A
   thread already inside a synchronisation does not start another, and a thread the renderer waits
   on (the renderer, its decoder, its submission, recording and list threads, the sparse-bind
   sender: `umem::runtime_thread`) never waits for the renderer (both counted). **done, not tested**
   (needs the whole runtime).
3. **The renderer** (`live.rs` -> `VulkanBackend::sync_cpu_access`, `texback.rs`), at the event's
   position, that is after every submission the title made before the store: every watched copy
   made from bytes of the range becomes *open to CPU stores* (`TexWatch::cpu_open`); those that
   are ahead of their title memory are written back in a submission of their own
   (`write_back_now`: the texture's write-back job, recorded as setup work and flushed), and are
   equal to it from there. The token is answered with that submission's timeline value
   (`cpusync.rs`); the bridge waits for it on the timeline. A dependency: nothing is timed or
   polled. **done** (Rig test).
4. **While the block is open** (from the synchronisation until the guards report the store: the
   block is writable, stores land unseen, and another thread of the title may submit work
   meanwhile) title memory stays the copy's authority: the copy is filled from title memory ahead
   of each Execute (`derived_reach`), and written back right behind each submission that wrote it,
   or may have (`cpu_open_after_submit`). So a list recorded after the store reads it even before
   the report comes, and the report, when it comes, finds the copy not ahead and is applied. The
   report closes the window; the block is guarded again by then, so the next store synchronises
   anew. **done** (the same test).
5. **A renderer that stopped** (device lost, the title ended) answers every waiter
   (`cpusync::stop` at each place the bridge stops; a `SYNC` event met after a loss is answered
   without work). **done, not tested.**

What stays a rule-32 error (never silent): a store whose synchronisation was not made (a thread
inside one already; a store through another view of a copy that became GPU-written after its
guards were set), a copy that cannot be written back (its title memory is not one GPU range, no
4-byte runs: "cpu sync: a texture copy ahead of its title memory cannot be written back before a
CPU store"), and with them the store's report over a copy still ahead.

Not exact, said here: a store that lands while a submission that writes the same texture is in
flight (between that submission's fill and its write-back). The write-back is the whole texture, so
such a store can be lost where the console would keep it unless the GPU wrote the same texels. It
is a store the title made without waiting for the GPU work on that texture.

## 3. Cost, to be measured

Each first store into a marked block after its guard went up costs the storing thread one round
trip: the renderer catches up with the stream (its lag), records and submits the write-backs, the
GPU runs them. Blocks are guarded again with each queue call's batch, so a texture the CPU writes
every frame pays it every frame. The marks are on every copy the GPU may write, not only on those
that are ahead now, because the PE side cannot know what the renderer, behind it, will find ahead;
a synchronisation that finds nothing ahead still waits for the renderer to reach the event.
vk171 had 390,165 guard reports over GPU-written copies in 30 minutes (about 216 a second); vk174
has 22,011 that met a copy ahead. Counters: the stats line of the renderer ("synchronisations
before a CPU store N (W wrote back, C copies written back, X could not be), O copies open to CPU
stores now") and the PE side's info line (count and mean wait in microseconds, at each doubling).

If the wait is too long, the lever is which blocks are marked (only copies that have been ahead at
least once, at the price of one error at the first transition), not a timeout.

## 4. Not built

* **Reads, and with them the kinds table (`texback::KINDS`).** The table says which GPU-written
  copies the title's CPU reads; they are written back at the end of every list that touches them.
  Replacing it by synchronisation on read needs the memory of a copy that is ahead to fault on
  reads: a no-access state in the page guards, which today know guarded (read-only) and open.
  Every reader of ours of title memory (safecopy, DirectStorage, kernel reads, the renderer's
  provider) would have to take that state, and each read by the title of one of the 45 written-back
  textures would stall its thread for a round trip per frame where today the write-back costs the
  title nothing. That is a change of the guard machine with a frame-time cost that only a run can
  price; it was not started. The table stays, listed as title-specific knowledge.
* **P1-5a, the window between a fill and its guard.** Designed, not built:
  1. vkback numbers its guard requests (a generation at `publish`); the PE side, once it has
     armed what it took (not while arming is put off for a remap), passes the generation it armed
     with the next batch (`OP_LIVE_EVENTS`), which the renderer learns in stream order.
  2. A copy remembers the generation of its guard request and whether its fill was submitted
     before the renderer had seen that generation armed. If it was, a store may have landed between
     the fill's execution and the arming: the copy is owed one more fill when the armed generation
     arrives. If the request was armed before the fill was submitted (the common case once the
     request is published when the texture is made, not at its fill), nothing more is done.
  3. Arming put off (a remap under way) is acknowledged late, so the same rule covers it.
  This is the version check the audit asks for; it avoids the second fill of every texture that an
  unconditional "armed counts as written" cost (7.6 s of refills per 5 s when it was tried).
* The residual race of section 2.

## 5. Tests

| What | Test | Result |
|---|---|---|
| The store waits for the write-back, is merged, the open window follows GPU writes, no rule-32 error | `a_cpu_store_over_gpu_writes_waits_for_the_write_back_and_is_merged` (vkback `tests/memory_contracts.rs`, through `sync_cpu_access`, the entry the live loop calls) | passes; no form on the base (the entry did not exist: there the same store is the rule-32 error of `a_cpu_store_over_gpu_writes_that_are_not_in_title_memory_is_a_rule_32_error`, which still passes for a store that was not synchronised) |
| Token answered once | `cpusync::tests::a_token_is_answered_once_and_a_stop_releases_the_rest` | passes |
| The marks of the PE side | `the_blocks_of_gpu_written_copies_are_marked_for_synchronisation` (boxon-gpu-vk) | see section 6 |
| The sync requests of the watch | `a_copy_is_ahead_of_title_memory_from_a_gpu_write_to_the_next_sync` (vkback `texwatch.rs`, extended) | passes |

Not tested by anything but a run: the fault handler's call, the event's way through the PE side's
buffers and the decoder, the bridge's wait.

## 6. Results and the run to make

On the branch (no game run in progress at the time): `cargo build --release -p boxon` builds;
umem lib 92 passed; vkback lib 192 passed, 3 ignored; `memory_contracts` 18 passed, 1 ignored (T13).
The boxon-gpu-vk watch tests (27, with the test of the marks) pass (`--features vklive`). No game
run was made with this branch.

The validation run recommended:

1. **Non-STRICT, 20 minutes, the same save and switches as vk174**, on this branch. Read:
   * the rule-32 window lines: the class of vk174 should be gone or reduced to the cases of
     section 2; whatever is left is split by texture and by own bytes in the stats;
   * "synchronisations before a CPU store": how many, how many wrote back; the PE side's mean wait;
   * frame time against vk174 (the host lines), and the title's watchdogs (a stall shows as the
     30 s watchdog lines);
   * the water and the screenshots against vk174 (the written-back kinds are untouched, but fills
     and write-backs of other copies now happen where they did not).
2. If the class is gone and the frame time holds: **STRICT**, same length.
3. If the wait is too high: narrow the marks (section 3) and run again; do not add a timeout.
