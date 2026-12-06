# Remediation step 4: descriptor slots at a queue position, a budget that enforces

Date: 2026-12-06. Branch `xuma/step4-slots-budget` (from `vulkan/xmem-windows` ad561779).
Findings: audit-independent/report-phase1.md P1-10 and P1-11 (report-final.md section 5);
remediation.md step 4. Contract: CONTRACTS.md C4. No title code was read for this.

No game run was made on this branch (one run at a time on the machine; other runs were in
progress). Everything measured below comes from the synthetic tests on the production paths, on
the RX 7800 XT, and from the logs of earlier runs (vk171, vk184). What only a run can show is
listed in section 5.

## 1. P1-10: slot writes take effect at a queue position

### 1.1 What was wrong

The live renderer wrote descriptors, samplers and stride-table entries with the CPU straight into
the buffers the GPU reads (`use_direct_descriptors`: host-visible VRAM). A write was seen at once
by every submission still running:

* a batch in flight read the view a later Execute brought (the title's own writes, and vkback's
  own rewrites: supersede, level, retry; "slots rewritten by vkback 186,484 (167,702 with a
  submission in flight)" in vk171);
* an image made while earlier batches ran could be reached by them through a slot before the
  driver had mapped its memory (the device losses of devlost-3). Two guards stood against that:
  `hold_new` (the slot was shown **null** until the GPU had passed the batches sent before the
  image, then written again by a retry: 4,236 to 6,120 slots per 5 s in vk184) and the image
  arena's fresh-block rule (the memory of a new block was handed out only once the GPU had passed
  a submission made after its allocation: a wait on the renderer, `wait_fresh`, up to 313 waits
  and 43 ms per 5 s in vk184).

### 1.2 The volume, and the choice

From vk184 (boat scene): 48 to 59 thousand slots holding a view and about 20 thousand nulled are
sent per frame; 3 to 17 submissions are in flight at a time ("submits pending"); the resource
descriptor buffer is 384 MiB (2^21 slots in four bindings, 2^22 in three).

| Design | Memory | Why not / why |
|---|---|---|
| A version of the heap per submission, retired by the timeline | 384 MiB per submission in flight (up to 17) and every write replayed into each version | too much memory and copying |
| A last-reader serial per slot, copy-on-write of slot ranges | small | spares nothing: material textures are read by a heap index the shader computes, so every live slot may be read by every batch in flight; and one bound buffer cannot show two values of one index |
| **A host store and a per-submission update written by the GPU** | the buffers' size in host memory once (408 MiB of address space, 0 MiB touched at the load: the null descriptor is zeros) and 36 bytes of staging per changed 32-byte block | **chosen** |

### 1.3 The design (vkback `slotstore.rs`, `shaders/slotupdate.comp`)

* The CPU side writes the **slot store**: host copies of the three buffers shaders read slots
  from (resource descriptors, samplers, the stride table), with one dirty bit per 32-byte block
  (and a summary bit per 64 blocks). Every write path ends there: the renderer's `queue_write`
  and the descriptor helper's jobs (`descjob`, whose order rule now protects the store).
* Each submission begins with its **slot update**: the blocks changed since the submission before
  are gathered (dirty bits taken, the blocks copied from the store into staging: nine words a
  record) and one compute dispatch writes them into the device's buffers through their device
  addresses, between a barrier against everything submitted before and one against the
  submission's own work. No two records of an update name the same block, so the dispatch's
  invocations write disjoint memory.
* Who does what. A helper round that belongs to a submission (`aside_send(Some(serial))`, from
  `flush_held`) gathers after its jobs and hands the update over with the round's `Ticket`; with
  no helper round under way the renderer gathers. The submission thread waits for each batch's
  ticket (as before) and records the update as the batch's first command buffer, from a command
  pool of the store's own; without a submission thread the renderer does (`slot_update_cb`).
  Staging is 4 MiB chunks tagged with the submission's serial and used again once the timeline
  passed it; the first chunk is made with the store.
* Result: a batch in flight reads every slot as it was when the batch was submitted; the next
  submission reads the new descriptor; there is no null in between; the device's buffers change
  only at queue positions. An image a slot stops showing is still retired by the timeline
  (`retire_image`: serial + 1); the update that takes it out of the slot is at the head of that
  submission.
* The stride table's third part (the top-level table's keys, written by the GPU in command order
  by `hwrt_publish_tops`) stays outside the store: it shares no block with the entries the store
  carries (a compile-time check in `slotstore.rs`).
* The staged mode (descriptor copies per epoch, used by the replay tools and when precise sync is
  off) is unchanged: it was already ordered by the queue.

### 1.4 What was deleted

* `hold_new`, `Arena::fresh` / `later` / `made` / `is_fresh`, the `hold_new` exit of `write_slot`
  and of the texture fast path, the tracker's `held (hold_new)` slot state (umem `mattrack`).
* The fresh-block rule: `Block::ready`, `Got::Wait`, `wait_fresh` and the wait in `own_memory`
  (the renderer no longer waits for the GPU before it uses new memory). Reason it could go: the
  first work that can reach an image through a slot is now submitted after the image, its memory
  and its block were made.
* The move of the descriptor buffers to host-visible VRAM at the start of a live run, and its
  diagnostic `VKB_DBUF0_SENTINEL` (the buffers stay where they were made; nothing is swapped).
* `last_draw_serial`; the "with a submission in flight" split of the rewrite counter (`remade.rs`).

### 1.5 Tests (vkback `tests/memory_contracts.rs`)

The renderer as `live.rs` starts it (`use_direct_descriptors`, `start_submitter`), slots written
through `Backend::write_view` between `index_slots_begin` / `index_slots_end`, and read by a list
op that samples the slot through the renderer's own descriptor buffers and stores the texel in
title memory (`VulkanBackend::probe_slot`, `slotprobe.rs`, `shaders/slotprobe.comp`: what a
shader of the title reads at that slot at that place of the queue).

| Test | Before (ad561779 with the probe) | After |
|---|---|---|
| `c4_a_batch_in_flight_reads_the_slot_it_was_recorded_with`: E2 (1 GiB of copies, then a read of slot 7) is running when E3 brings slot 7 showing another texture | **fails**: E2 read E3's texture (`0xb1000000` for `0xa1000000`) | passes: E2 reads A, E3 reads B |
| `c4_a_slot_shows_an_image_made_while_a_batch_is_in_flight_without_a_null_frame`: the texture is made while E2 runs | **fails**: E3 read a null descriptor (`0`) | passes: E2 reads A, E3 reads C |
| `c4_a_large_slot_update_reaches_every_slot_at_its_submission`: 3,000 slots written in one Execute and all rewritten by the next while the first runs | (new with the store) | passes; 6,001 blocks in 2 updates, gathered at 5 ns a block |

### 1.6 Cost, as far as the tests show it

* Gather: 4 to 5 ns per block (3,000 blocks: 15 µs). At the run's volume (about 70 thousand slot
  writes per frame, one to four blocks each) that is under a millisecond per frame, on the helper
  thread, and 2.5 to 10 MB of staging per frame.
* GPU: one dispatch and two barriers per submission that changes slots.
* Host memory: the store is 408 MiB of address space; pages are touched as slots are written.
* Not measured without a run: the submission thread's time to record the update, the two
  barriers' effect on GPU time, and the renderer time won back from `wait_fresh`.

## 2. P1-11: one budget authority that enforces

### 2.1 What was wrong

Three authorities, none enforcing:

* umem's books (`umem/src/budget.rs`): every allocation booked, limits per heap from the device,
  but a charge past a limit was only said aloud (`BudgetError::overrun`, the single production
  reaction; `retry` had no caller). vk158 lost the device 1 GB past the VRAM budget.
* vkback's residency lines (`residency.rs` `over_line`): numbers of its own (three quarters of
  the budget, 11.9 GB at most, 3 GiB kept for targets), a 100 ms cache of "is there room"
  (`room_for_textures`), idle timers of 5 s and 1.5 s (`let_go_idle`).
* Past both lines a texture a slot named was **refused**: its slot shown null and written again
  when a later poll found room (`refused_slots`; 213 refusals in vk171).

### 2.2 The design

One source of limits, one place that decides, and no null in place of a required texture.

* **Limits: the books.** `Accounts::room(kind)`, `fits_type(bytes, type)` and `held_on(kind)`
  answer from the heaps' limits (the device's budget less what others use). `Accounts::set_cap`
  cuts a heap's limit below the device's (tests; `XUMA_VRAM_CAP_MB` for a run at a smaller budget;
  `VKB_GTT_BUDGET_GB` is now the same cap on the PC's heap). vkback's own lines are gone.
* **The reclaimer** (vkback `residency.rs`, the one place that decides what goes):
  * what may go: an image of a texture filled from title memory (it can be made again from the
    title's bytes) that no descriptor slot names and no list of this frame used. Never a render
    target, a GPU-written texture or an image a slot shows;
  * before the limit (`keep_reserve`, each present): while a heap has less than the reserve left
    (two image blocks), such copies go, whole blocks first (their memory goes back to the device),
    least recently used first; and while the heap's room and the free bytes inside its blocks
    together are below the reserve, pieces go too (room for the next images). Nothing waits;
  * at the limit (`reclaim`, called where an allocation would pass it: `arena_memory` before a new
    image block, `own_memory`): empty blocks are freed, copies evicted, the GPU waited for (the
    evicted images retire by the timeline: serial + 1), their pieces and empty blocks freed, and
    the allocation tried again. It then succeeds within the limit;
  * nothing to evict: the allocation is made all the same, because the image is needed, and the
    books say the overrun aloud (rule 32). No refusal, no null slot, no retry by a timer.
* **Placement** (`texture_place`): the card while its heap has room for a block, its blocks have
  free bytes, or a copy there can be evicted; else the PC's memory while that has room (pass A's
  spill); else the card, with the overrun said. Never "none".
* **By use**: while the card's heap has less than the reserve left, a texture the title creates is
  made when a slot or a copy first names it, not at its creation (`memory_short`).
* The evicted bytes and objects are noted on the books (`note_reclaim`) and the budget line says
  them; the memory line has the reclaimer's own counts (`reclaim_report`).

### 2.3 What was deleted

`over_line`, `room_for_textures` and its 100 ms cache (`room_at`), `let_go_idle` and its idle
timers, `target_bytes`, `refused_slots`, the refusal in `write_slot` and `ensure_image_or`
(`Ensured::NoRoom`, `Place::None`, `Life::refused_both`), `Exit::Own` and `After::Other` (no exit
leaves a slot null for another mechanism any more), the tracker's `refused (room)` slot state, the
switches `VKB_TEXTURE_ROOM` and `VKB_TEXTURE_SWEEP`, the `force` argument of `ensure_image`.

### 2.4 Tests (vkback `tests/memory_contracts.rs`, image blocks of 4 MiB)

| Test | Before (P1-10 tree with the books' cap) | After |
|---|---|---|
| `p1_11_allocations_past_the_budget_evict_idle_copies_and_succeed`: the VRAM limit is what the renderer holds plus three image blocks; ten rounds of four 512 KiB textures (20 MiB) are shown at the same four slots while four textures stay shown at four others; every slot read by the GPU in every round | **fails**: 724 MB held against 716, 2 overruns (rule 32), nothing evicted | passes: 708-712 MB held, 0 overruns, 24-36 copies evicted, every slot shows its texture, the four that stay are never evicted |
| `p1_11_an_allocation_at_the_limit_evicts_waits_for_the_gpu_and_succeeds`: copies of ten earlier frames are held, the limit is cut to exactly what is held, then six rounds (12 MiB) come within one frame | not run on the old tree (it reads the reclaimer's counters); the old tree has no path that evicts at an allocation | passes: evicted at the limit, one wait for the GPU, 0 overruns, held within the limit, every slot shows its texture |

### 2.5 Limits of this step (not done, said)

* **Ray-tracing memory.** hwrt's heaps (`bufheap`) charge the same books and are kept under the
  limit by the reserve, but they do not call the reclaimer at an allocation (hwrt has no path to
  it) and structures are not evicted (the next lists trace them): an RT allocation past the limit
  once the reserve is used is still an overrun (rule 32). RT scratch and graves retire by the
  timeline as before.
* **The title's own memory** (umem's chunks, allocated on the title's threads) is not reclaimed
  for: it is bounded by the console profile; past a heap's limit it overruns (rule 32).
* **The image arena does not compact**: a block goes back to the device only when every image in
  it went. The reclaimer evicts whole blocks first for that reason; with fragmented blocks the
  device gets less back than was evicted.
* **Other retries stay**: `Exit::Retry` (a resource not created yet, a view below its image's
  first level, a creation that failed) is still tried again after 1, 2, 4 ... presents. That is
  not the budget's polling; it is listed in null-slots.md.
* **The reserve** (two image blocks: 512 MiB in a run) is a constant, justified by the unit the
  arena allocates and asks ahead; whether it is enough for RT growth between two presents is for
  the validation run to show (overruns must be 0).

## 3. Commits

* `5eacfa9c` vkback: descriptor slots take effect at a queue position (audit P1-10, contract C4).
* the commit of section 2 (audit P1-11) and this document: see `git log` of the branch.

## 4. Test results

| Suite | Base (ad561779) | After P1-10 | After P1-11 |
|---|---|---|---|
| vkback `--lib` | 192 passed, 3 ignored | 193 passed | 193 passed |
| vkback `memory_contracts` | 19 passed, 1 ignored | 22 passed | 24 passed |
| vkback `budget_sites` | 1 passed | 1 passed | 1 passed |
| umem (all) | all but `sparse_mode::the_title_window_holds_every_title_address_at_its_own_offset` | the same | the same |
| vkback `policy` | 3 fail (file sizes, unregistered `BOXON_*` toggles, shtest's direct commands) | the same 3 | the same 3 |
| `cargo build --release -p boxon` | builds | builds | builds |

## 5. The validation run to make

Non-STRICT first (discovery), the usual scene and save, `XUMA_TEXPATH=1`, then STRICT.

1. **Frame time**: P50 / P95 / P99 / P99.9 from the `frame times` line against vk182 (P50 59.1,
   P95 204, P99 448 ms) and the fps median; the profile labels `aside: descriptor bytes on the
   helper thread`, `submit thread: vkQueueSubmit`, `wait: budget reclaim`; `wait: fresh memory`
   and `be:   hold_new held` must be gone.
2. **Slots**: the `slot updates` line (updates, blocks per update, gather time, staging chunks);
   rule-32 "slot update: ..." must be 0; no "descriptor job run on the renderer while a helper
   batch is in flight"; fidelity sheets at scene changes (the nulls `hold_new` showed for a few
   frames are gone: textures should appear with their first Execute).
3. **Device stability**: 25 minutes without a device loss. This is the first build without the
   fresh-block wait and `hold_new`; a loss in a phase of new arena blocks would point here.
4. **Budget**: the `budget:` line each window: VRAM held against the limit (never past it),
   `overruns 0`, `reclaimed N objects`; the `budget reclaim:` line (at the limit, waits and their
   time, evicted ahead of the limit, textures made at their first use). More VRAM is used by
   texture copies than before (the old 11.9 GB line is gone: the limit is the device's), so the
   GTT spill should fall (`texture life: in GTT`).
5. **Under pressure**: one run with `XUMA_VRAM_CAP_MB=11000` (below what the scene holds): the
   reclaimer must keep VRAM under the cap with `overruns 0` or name what it could not evict
   (RT, the title's memory); frame-time P99 with the reclaim waits; no black materials.
6. **Rule 32**: the window lines; STRICT acceptance when the non-STRICT inventory is clean.
