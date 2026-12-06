# C9 queue order: design of the module (remediation C9-2, C9-4)

Contract: CONTRACTS.md C9. Findings: gpu-coherence-audit.md. This file is the implementation design
of the owner; it changes no contract.

## 1. What the module owns

One place in vkback (`queue_order.rs`) that knows, for the batch being recorded:

* **the queue position** `q = (serial, index)` of every access recorded: `index` counts the ops
  recorded into the batch's command buffers in submission order (the title's draws, dispatches,
  copies, clears, resolves, labels, builds, and the renderer's own work: fills, write-backs, twin
  and exact copies, clamps, slot updates, RT prep). The setup command buffer is index 0 (it runs
  first); `index` restarts at each serial (`bump_serial`).
* **the batch write set**: each GPU write of title memory recorded in the batch, as (title range,
  q). Today's sources: `derived_gpu_wrote` (copies into buffers, labels, read-backs, write-backs,
  exact write-backs). With C9-3: the writer sets of draws and dispatches (store reflection).
* **the placement of derived reads**: a renderer-own read of title memory for a consumer at `q_c`
  asks the module where to record it.

## 2. Placement rule (C9.2)

`place(source ranges, q_c) -> Setup | Inline`:

* **Setup** (today's place, cheapest): no write in the batch write set overlaps the source ranges
  at a position before `q_c`. The read in setup then sees the same bytes as at `q_c`.
* **Inline**: a write overlaps. The read is recorded in the consumer's command buffer, after a
  barrier against that write's stage and access, right before the consumer (the list's position;
  the render pass is ended and resumed around it as the clamp prologue does today).

No new wait, no global barrier: a fill moves only when a write of its source is in the same batch.

## 3. The STRICT check (C9.7)

At each submission: for every derived read placed in setup, no entry of the final batch write set
overlaps its source with `q < q_c` (writes recorded after the placement decision, e.g. by a list
recorded later in the batch, are caught here). A hit is a rule-32 error naming the object, the
write and both positions. Per batch, bounded by the batch; no permanent trace.

## 4. Consumers, in order of work

1. **Fills** (P1-A): `gpu_fill_submit` asks `place`; Inline fills are recorded with
   `record_fill_phases` into the current list's buffer.
2. **Clamp prologue** (P1-D): each clamp asks `place` with the indirect record as its source; the
   shared prologue stays when the answer is Setup-like (no write of the record in the epoch so
   far), else the clamp is recorded at its op. Needs the writer sets (C9-3) to see shader stores.
3. **Exact homes, twins, write-backs** (P1-E): their copies are reads of title memory or of an
   image; placed by the same rule, and driven by content version (C8) and writer sets, not by
   table-read hooks.
4. **One authority per byte** (P1-B, A1): the module's write set includes image writes (by object);
   a copy over bytes whose authority is an image is made from the image at its consumer's position.
5. **Slot updates** (P1-C): after C9-1 settles the console's descriptor semantics.

## 5. Tests first (the audit's synthetic tests, `memory_contracts.rs` rig)

Each consumer's change starts with its test, failing on today's code: P1-A (copy then placed
texture in one list), P1-D (dispatch stores args through a table view, indirect draw), P1-E
(indexed exact home after a CPU write), P1-B and A1 (another description over a GPU-written
target; refill of an ahead copy), P2-F (fence wait across a present).

## 6. Measured (vk194-vk197): descriptors derived by the renderer change inside a submission

* vk196, `XUMA_C9_EVIDENCE=1`: of 33.6 M table-slot reads compared at their Execute, **343** had
  other words in title memory than when the call was recorded (record-time capture is close to the
  console). Slot bytes rewritten with other bytes within one submission: **35,299**, **34,501** for
  the same Execute.
* vk197 (writers logged): every rewrite comes from the descriptor helper (`descjob::Ctx::run`,
  `Ctx::buf_view`, `Ctx::desc`), i.e. the translation of the title's slot words into Vulkan
  descriptor bytes. The bytes of a slot are a function of the title's words **and of the derived
  object those words name when the job runs** (the texture copy or image made at first use,
  replaced, dropped; the buffer view; the view-address entry). Those objects change inside one
  Execute, so the same slot gets other bytes, sometimes zeros or address 0.
* With one slot update per submission and the Execute's jobs run aside without a queue position,
  every op of the submission executes with the final state: an op recorded while the object was
  valid can read a null descriptor or address 0. vk196 lost the device on a GPU read at
  0x1ffffffff000 (title address 0 - 4 KiB, a view address 0 with a negative offset) after a
  textureless moment; the title crashes on garbage memory (vk190-vk195) fit stray GPU stores
  through a view of another op.
* This is C9.4 for the renderer's own derived descriptors, independent of the console question of
  C9-1 (settled enough: 343 changes).

### Design (C9-10): descriptor content at queue positions

The bytes a slot holds for an op are fixed at that op's position:
1. Each descriptor job carries the queue position of the op whose slot read produced it (the
   Execute's list index and op index); `descjob` keeps them.
2. The store keeps, per gather window, the blocks changed **after** an op that may read them was
   recorded (bindless: every op of a list with a heap bound may read any slot). A change of bytes
   at a position later than an op already recorded opens a new **slot scope** at that position.
3. A submission carries one slot update per scope, each recorded at its position (between two ops,
   the render pass ended and resumed around it as the clamp prologue does), with the barriers the
   update already has. Ops before the scope read the old bytes, ops after the new ones.
4. A derived object a slot showed stays alive until the last op that may read the old bytes is done
   (C4: retired by the serial of that submission, as today).
5. STRICT (C9.7): a block whose bytes change at a position with an op of the batch recorded after
   the previous scope and no new scope opened is a rule-32 error.
Cost bound: scopes are opened only where bytes really change after an op was recorded (vk196:
about 20 a frame); unchanged rewrites open none.

### Where the position is lost today (read 2026-12-06)

* Parallel list recording is on by default (`VKB_LIST_THREADS=4`, live/execpar.rs). Its sequential
  pre-pass runs the per-call slot reads of a whole run of lists **before** any of them is recorded;
  the descriptor jobs they produce carry no call position. The serial path writes in-list slots
  between ops, but the store applies them all at the head of the submission anyway.
* `supersede_placed` (a placed resource at the same memory as an earlier one: the console's
  transient aliasing, shadow maps, render targets, skinning outputs) destroys the earlier object and
  nulls its slots at the new object's stream position. Ops of the same submission recorded before
  that position executed, on the console, with the earlier resource; here they see the null or the
  new object. Likely link (not shown yet) to the indoor shadow flicker, the headless characters and
  the vk196 device loss (a read at title address 0).

### Implementation steps (C9-10)

1. **Positions.** The pre-pass gives each list call its position `(list, call)` in the submission;
   every descriptor job carries the position of the call that produced it (serial path: the op
   count at the write).
2. **Scopes.** A job that changes a slot (another job than the slot's last one in this submission)
   at a position after which ops of the submission may read the slot (bindless: any op recorded or
   to be recorded earlier) opens a scope at its position. Jobs are grouped by scope; the helper runs
   scope by scope and gathers after each (one update per scope).
3. **Cuts.** The recording cuts at scope positions: between tapes (list boundary) or inside a list's
   tape at the call (the tape is split there, as the clamp prologue splits a body). The merge puts
   each scope's update command buffer at its cut, with the update's barriers.
4. **Lifetimes.** An object a slot stops showing at scope k is retired after the submission (serial
   + 1, as today), so the earlier scopes' ops can read it; `supersede_placed` no longer destroys at
   the stream position but at retirement.
5. **Check.** STRICT: a slot job that changes bytes with ops of an earlier position in the same
   scope is a rule-32 error (no silent fold into one update).
6. **Test first.** memory_contracts: two draws in one Execute, the second preceded by a placed
   texture at the memory of the first (supersede); the first draw must read the first texture.
