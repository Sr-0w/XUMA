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
