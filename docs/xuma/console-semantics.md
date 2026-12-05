# Console semantics of the memory operations (reverse engineering, 2026-12-05)

What the title expects from XMem, CopyPageMappings, DirectStorage and Present, established from the
title's code (Ghidra, static) before the contracts C0-C6 are fixed (PLAN.md, memory redesign
directive). Function addresses are RVAs in the title image; no decompiled code is kept here.
Confidence: **verified** (read in the code), **strong** (code + run logs), **hypothesis**.

## 1. XMem physical pages: the title's own page recycler

**Call sites (verified).** The title calls `XMemMapPhysicalPages` from one place and
`XMemMapPhysicalPagesScatter` from one place, both through import thunks (RVA 0x5f3fce0, 0x5f3fd20);
`XMemAllocatePhysicalPages`, `XMemFreePhysicalPages` and `XMemVirtualAlloc` have no direct call site
(reached through pointers, not followed here).

**The mechanism (verified):**
* A global page pool (lock at 0x71b63b8): a free list of physical page numbers (16-bit links), and a
  sorted array of the 64 KiB addresses it has mapped.
* **Map** (FUN_142216940): takes a page off the free list and maps it at one 64 KiB address, one page
  per call (`XMemMapPhysicalPages(address, 1, &page)`); a failure is fatal (`int3`).
* **Unmap** (FUN_142216a60): returns the page to the free list **at once**, then queues the address
  in a batch (count at 0x71bfef8, addresses at 0x71bff00), flushed (FUN_140b18dc0) when the batch
  is full or at the end of a collection: `XMemMapPhysicalPagesScatter(addresses, n, NULL)`, i.e. an
  unmap of n addresses.
* **Users**: sparse object pools (FUN_1409b3270 allocates a slot in a pool and commits its pages
  through FUN_14004c030). Each 64 KiB page of a pool has a 16-bit word: low byte a reference count,
  0x100 "mapped". The first reference maps a page; references dropping to 0 leave the page mapped.
* **Collection** (FUN_140b18ce0): only when the free list is empty (FUN_14004c030's map failed): for
  every registered pool, every page that is mapped with no reference is unmapped (above), the
  batch is flushed, and the failed map is retried.

**Consequences:**
1. **Transient aliases are normal**: between the unmap (page back on the free list) and the batch
   flush, the same physical page can be mapped at its new address B while still mapped at its old
   address A. The flush then unmaps **A only**. Our xmem is address-keyed (`unmap(base)`,
   `scatter` ops by address), which is what this needs; contract C0 must state it: unmapping an
   address never affects another view of the same page, and a page may have several views of which
   only some are the title's current use.
2. **No GPU wait** anywhere on this path: these are CPU object pools (no fence, no label). A page
   moves from one pool slot to another with its old bytes (not zeroed): the new owner initialises
   it. Any XUMA-side writer still aiming at the old address or its old backing (an in-flight HLE
   write, an in-place image, a derived copy) writes into the new owner's object: **the shape of
   corruption G** (well-formed data of another kind in an object). The title cannot cause this on
   the console because nothing but the CPU touches these pools.
3. Collections happen under memory pressure only, which fits G's intermittency (about one run in
   two) and its appearance during loading and streaming.
4. E4 (`XUMA_E4=1`) answers whether GPU work still names such pages when they move; the DS ledger
   answers for DirectStorage destinations.

Open on XMem: the pools registered for collection (the list at 0x71b6420) and whether the G crash
addresses (vk136-vk140) lie in them; which pages the title's pools take (the linear pool view at
0xe5d910000 in vk138's crash note).

## 2. The byte-code program fix-up (FUN_145360920), found by E1 (vk146)

**Verified (static + run):** after DirectStorage writes a program resource, FUN_145360920 rewrites in
place the opcode byte of every program word (`word >> 24`) through a translation function
(FUN_145360ad0: file opcode -> run-time handler index, a table built when the handlers register) and
remaps u16 operand indices (FUN_145360cf0). FUN_145141100 dispatches on that byte. A program whose
words are not fixed up dispatches raw file opcodes to the wrong handlers (corruption G at `+0x5145304`,
vk138/vk140/vk145). The title runs the fix-up once, after its load completes: **it relies on the
completion signal meaning the bytes are in memory** (C3, DirectStorage status; M3 enforces it).

## 3. CopyPageMappings, DirectStorage, Present

Not established yet (next): the source resolution time of CopyPageMappings, the title's
DirectStorage ordering assumptions (status use, overlapping destinations, entry reuse), and the
swap depth the title expects at Present. `memory-ledger.md` section 1 keeps them as hypotheses
until then.
