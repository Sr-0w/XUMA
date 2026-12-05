# The page ledger: design of M1-M2 (2026-12-05)

Stages M1-M2 of the memory redesign (PLAN.md "Memory redesign M0-M5"; contract C0 in CONTRACTS.md;
the why in [memory-architecture-study.md](memory-architecture-study.md)). This file is the design
the code is built against; it changes with the code.

## 1. Semantics the ledger must reproduce (console), and what is still to verify

| Operation | Console behaviour assumed | Evidence | To verify (Ghidra + call patterns) |
|---|---|---|---|
| `XMemMapPhysicalPages` / scatter / unmap (null pages) | CPU and GPU page tables change **at the call**; GPU work executing afterwards (also work recorded or submitted earlier) translates through the new tables | [GK] one page table per process shared by CPU and GPU on the console; the title waits on its own fences before remapping what in-flight work uses | whether the title ever remaps pages its submitted-not-completed work names (E4 answers this in a run) |
| `CopyPageMappings` (queue op) | applied **at its queue position**: GPU work before it sees the old mapping, after it the new; the CPU sees the change when the GPU reaches it | queue op in the title's command stream (maporder.rs) | the source's resolution time (call vs queue position): today at apply time (study 2.3) |
| `XMemFreePhysicalPages` | page numbers return to the title's allocator; no wait | xmem.rs:1110 | none (the title's own reuse) |
| DirectStorage request + status | bytes of a request are in memory before its status (or fence) says done; requests of one queue complete in enqueue order for status purposes | dstorage.rs status order | whether overlapping requests in one queue may run out of order on the console (E3 counts it) |
| `Present` | returns when the frame is queued; the title is throttled by the swap chain depth | [GK] | the depth the title expects (Ghidra on the present path) |

Consequence for T3 (memory-architecture-study.md 6.1): with console semantics, a write recorded while
A showed P1 and submitted after the title remapped A to P2 lands in **P2** (the GPU translates at
execution). The study's T3 expected the opposite; `umem/tests/contracts.rs` encodes the console
expectation. The hazard of 2.3 path 1 is real only for objects resolved at record time (in-place
images, memory-bound copies, RT inputs): those must follow the generation (M4), not the window.

## 2. Data model (`xuma-memory`, today's `umem` crate renamed with the naming step)

```
PageId    = (chunk, index)                 one 64 KiB physical page, the only identity
Gen       = u32                            bumped at every change of the page's views or owner
Page      { state, owner, gen, views: SmallVec<[View; 2]>, leases: SmallVec<[Lease; 1]> }
State     = Free | Owned | Retiring { after: Serial }
Owner     = TitlePool(pool, offset) | TitleCommit(region) | Hle(kind) | Derived(kind)
View      { at: TitleAddr | HostAddr, cpu: bool, gpu: bool }
Lease     { holder: LeaseId, range: within page, mode: Read | Write, until: Completion }
Addr map  : BTreeMap<TitlePage, PageId>    one index, under the ledger lock (replaces tables 1-7)
```

* One lock (sharded by address later if measurements ask); `Lookup` stays as the lock-free read
  index **derived** from the ledger in the same transaction (it is written only by the ledger).
* GPU work: `Batch { serial, state: Recorded | Submitted | Completed, pages: generations named }`.
  The renderer registers each access it sets up (`locate_span`, `device_address`: E4's note),
  stamped with the generation it saw; the seal at `bump_serial` makes a batch, the timeline
  completes it (E4's `inflight.rs` is the seed of this table).

## 3. Transactions

```
begin(stream_pos) -> Txn          the title's event sequence number at the call
txn.map(addr, pages) / unmap(addr, len) / remap(src, dst) / free(pages) / commit / decommit
txn.commit()                      validates, then executes on the OS and queues the GPU rebind
```

Order of a commit:
1. Conflicts: a **write lease** over a page (our HLE writer mid-copy) -> the transaction waits for
   it (bounded by the lease's own completion, never a timeout fallback). A page named by a
   **Submitted** batch of an older generation -> allowed (console semantics), recorded as E4; in
   STRICT counted per pool as the title's contract.
2. Ledger update: states, generations bumped, views; the address index and `Lookup` rewritten.
3. OS: `MapViewOfFile3`/`UnmapViewOfFile2` page-granular on the named pages only; a failure aborts
   the transaction **before** step 2 is published (steps 2 and 3 are ordered so the books never name
   a mapping the OS refused: today's `hide`/`map_none` result discards go).
4. GPU: the rebind is queued with `stream_pos`; the sequencer sends it after the last submission
   whose events precede `stream_pos` and before the first one after it (one ordered queue shared
   by binds and submissions: the `queue_submit` race of study 2.3 path 2 cannot exist).
5. Derived objects subscribed to the pages get the new generation at `stream_pos` (M4).

A page leaves `Retiring` when the timeline passes every batch recorded before its last unmap
(today's `bury`/`reap` rule for chunks, extended to pieces and pool pages: T7).

## 4. What the ledger replaces (deleted at the end of M1, mirrors cross-checked during M1)

| Today | Becomes |
|---|---|
| xmem `PHYSICAL.views`, `SHOWN`, `PAGES` | ledger pages + address index; xmem keeps only title-call translation |
| viewspace as an authority | removed (its queries answered by the ledger) |
| per-allocation Windows section in `XMemAllocatePhysicalPages` | removed: pool chunks are the only sections |
| gpu-vk `sections.rs`, `umemranges` | ledger queries |
| umem `State.maps`, `BlockState.mappings`, `chunk_maps` | the ledger itself (umem's mapping code becomes its executor) |
| `free_piece` immediate reuse | `Retiring` |
| `take_unmapped` polling | generation subscriptions (M4) |

## 5. Tests per stage

M1: T10 (failure paths), T11 (books vs OS), T9 (concurrent reader) plus every existing umem test.
M2: T2 (gate), T3, T4, T6, T7. M3: T8, T12, T13. M4: T5, T6. M5: all, in STRICT.
