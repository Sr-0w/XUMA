# Pass D: global memory management (state, 2026-12-05)

## What exists (reuse, do not rebuild)
* vkback `residency.rs` `mem_report` ("memory:" line): images of their own / in the arena (GPU-written
  vs texture copies), retired not yet freed, kept for slots that still show them, depth twins,
  temporary buffers, arena blocks (free, empty, largest), VRAM and GTT use against the budget
  (VK_EXT_memory_budget).
* umem `memreport.rs` (`UMEM_MEMREPORT=1`): every device memory allocation by owner tag through
  VK_EXT_device_memory_report (arena blocks, own images, twins, buffers, umem chunks; driver-internal
  objects by type).
* umem summary ("umem:" line): VRAM/GTT/GTT-WC blocks, spills, chunks, pool allocations and pages by
  view space; the mapping book and its timeline (`UMEM_TIMELINE`).
* Residency (`residency.rs`): budget-driven making and letting go of textures filled from title
  memory (D3D12-path rules).

## Gaps (the pass)
1. One ledger line with **every** owner on both homes: RAM side too (title sections committed,
   host heap of XMemAllocDefault, staging buffers, descriptor buffers, readback buffers) and the
   coming RT structures (pass E: BLAS/TLAS/scratch), so that VRAM+RAM use is explained to the MB.
2. One identity per page: derived images (copies of title textures) are counted as derived data
   with their source range; duplicates beyond derived data flagged (STRICT).
3. Allocation, reuse and release driven by the budget and fences for all pools (today only
   textures follow the budget; arena compaction exists for images).
4. Fragmentation report per pool (largest free run vs free total) and over-budget events.
Order: after pass E lands its structures (they are the largest new owner), before H.
