# greenfield / umem: title memory that is GPU memory

The greenfield workspace (`umem`, `vkback`, `vkshader`, `vkback-bridge`, `frame`, `vicrec`): its
own Cargo workspace, used by the main workspace (boxon.exe) by path. Build and test on Windows:
`cargo test --release -p vkback -p umem` (repository CLAUDE.md, "Working on XUMA").

`vkback-bridge` is the in-process call bridge between the runtime (boxon-gpu-vk, boxon-hle) and
umem + vkback: one call code per operation and one argument block (`vkback-bridge/src/codes.rs`).

> **History.** umem began as a native Linux library on RADV (amdgpu dma-buf buffer objects mapped
> at the title's addresses) and was reached from the title's Wine process through a Wine unix
> library. XUMA runs natively on Windows: title memory is host memory imported into Vulkan
> (`VK_EXT_external_memory_host`, `os_win.rs`), bound into the sparse title window, and the Linux
> and Wine paths are gone (2026-12-09). The model and the RADV findings below are kept as the
> record of the decisions; the window, the bias and the 64 KiB granularity carry over.

## Model (Linux/RADV, historical)

Every piece of title memory is an amdgpu buffer object (BO) allocated through
Vulkan as exportable dma-buf memory, mapped at the title's fixed CPU address with
`mmap(MAP_FIXED|MAP_SHARED)` of the dma-buf fd, and visible to the GPU through
VkBuffers with device addresses on the same VkDeviceMemory.

Kinds (`Kind`): `Vram` (ReBAR, write-combined), `GttCached`, `GttWriteCombined`.
`Kind::from_xbox_attributes`: GPU bits 0x2000 (cached) / 0x800 (GPU, no CPU
access, e.g. 0x801); 0x400 = write-combined. 0x2404, 0x801 -> Vram;
0x2004, 0x22004 -> GttCached; 0x4 -> None (plain RAM, not ours). The kind is
decided by allocation attributes, never by current protection.

API (`Memory`):
- `Memory::new(Config)`: instance + device, memory type selection, budget.
- `commit(kind, addr, len) -> Block` / `commit_prot(.., Prot)`: allocate + map at exactly `addr`.
- `view(&block, offset, len, at)` / `unview(at, len)`: 4 KiB granular aliases.
- `decommit(&block)`: unmaps block + all its views (ranges stay PROT_NONE reserved), frees memory.
- `protect(addr, len, Prot)`: mprotect only, memory does not move.
- `create_pool(kind, size, chunk)`, `pool_view(pool, off, len, at)`, `pool_release`, `destroy_pool`,
  `pool_chunk_kind`: lazily backed page pool; BOs of `chunk` bytes are allocated on first view.
  Kind is recorded per physical chunk (a spilled chunk stays GTT-WC).
- `gpu_address_of(cpu) -> Option<(VkBuffer, offset, device_address)>`, `locate(cpu)` (adds bytes remaining).
- `budget(kind)`, `stats()`, `reserve(at, len)` (PROT_NONE reservation helper).

## Findings that decide the shader-side design (RADV, Mesa 26.3, RX 9070 XT)

1. **Exact identity (device address == title address) is impossible** with RADV.
   Source read (mesa `radv_amdgpu_bo.c`, libdrm `amdgpu_vamgr.c`): every BO, replayable
   or not, is allocated with `AMDGPU_VA_RANGE_HIGH`; the allocator only searches the high
   range (0xffff_8001_0000_0000 ..  ~0xffff_c000_0000_0000). A requested
   `opaqueCaptureAddress` below that fails with `VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS`.
   Measured: 0x3_0000_0000, 0x10_0000_0000, +1 GiB, 0x7f_0000_0000, 0x1000_0000: all rejected, all kinds.
2. **Identity up to a constant works.** Requesting `bias + title_address` (bias
   0xffff_a000_0000_0000) with capture/replay returned exactly that address for 16 MiB .. 1 GiB BOs in all three
   kinds; neighbours back to back work; overlapping or duplicate requests fail cleanly (no collision, no
   silent relocation). RADV's own allocations stay out: plain ones grow up from 0xffff_8001_0000_0000, replayable
   ones without address come from the TOP (0xffff_bfff_...); the middle (bias range, 1 TiB of title VA) is free.
   So a shader needs one add (`title_va + K`) per raw pointer.
3. **Second address for the same pages via a second VkDeviceMemory import does NOT work:**
   importing the dma-buf ignores the opaque address (RADV `bo_from_fd` takes a normal VA, observed
   0xffff_8001_00100000 for a requested 0xffff_a020_0000_0000). The pages are shared (GPU write visible on the
   first mapping) but at an unrelated address.
4. **Sparse buffers solve both (page-pool views too).** A sparse buffer (SPARSE_BINDING|RESIDENCY) with
   `DEVICE_ADDRESS_CAPTURE_REPLAY` and an opaque address gets that address (+ a constant 2^46 added by RADV's PRT
   workaround bit; the same for every window, observed and checked). Windows of 64 GiB, even 1 TiB, are accepted.
   `vkQueueBindSparse` binds any 4 KiB-aligned (64 KiB natural) memory range at any window offset (4 KiB accepted),
   so the same physical pages can appear at any number of title addresses, each GPU-visible at
   `title address + K`. Verified: GPU copy window A -> window B, GPU fill through a re-pointed window seen by CPU.
   Cost: 16 us per bind incl. fence wait (vs 1.9 us for the CPU mmap re-point).
5. Therefore all title memory (commits, views, pool views) is bound into sparse windows (umem's only mode since
   flatimpl, 2026-11-29; the per-chunk mode without windows is gone); for every mapped byte
   `device address = title address + device_bias()` (bias = 0xffff_e000_0000_0000 with the request
   `BIAS_REQUEST` 0xffff_a000_0000_0000). Window 0 is the title window: title addresses below 2^37
   (`TITLE_ADDRESS_BITS`), which shaders read by address through 64 views of it (vkback `flatviews.rs`).
   Works for all kinds; `gpu_address_of` returns (window buffer, offset, da).
   Costs in sparse mode: view 41 us, commit+decommit 75 us (synchronous bind through a dedicated compute-family
   queue; could be batched/asynchronous). Not measured: shader access speed through sparse (PRT-flagged) pages;
   measure before committing to it.
6. Title addresses must stay below 2^40 in this scheme (bias + 2^40 < top of VA); larger fails in `window()`.

## Shader read speed through sparse windows (Linux test `sparse_speed.rs`, removed 2026-12-09)

128 MiB region, compute shader reading through a raw device address (buffer_reference), best of 5, release build.
"stream" = coalesced reads over all of it; "chase" = 65536 independent pointer chains over random 64-byte lines,
time per step (all chains advance one step per time unit; lower is better). Scatter = window page i shows a
pseudo-random page of the block (worst case for the page tables), created by `view` in sparse mode.

| | stream VRAM | chase step VRAM | stream GTT cached | chase step GTT cached |
|---|---|---|---|---|
| plain buffer (contiguous commit) | 313 GB/s | 13.9 us | 26.3 GB/s | 634 us |
| sparse window, contiguous | 316 GB/s | 13.8 us | 26.3 GB/s | 635 us |
| sparse, 64 KiB scatter | 299 GB/s (-4%) | 14.1 us (+2%) | 26.9 GB/s | 634 us |
| sparse, 4 KiB scatter | 304 GB/s (-3%) | **66 us (4.8x slower)** | 25.9 GB/s | 557 us |

Reading: sparse itself costs nothing (contiguous sparse == plain within noise). Binding at 64 KiB granularity costs
about 4% on streaming and nothing measurable on random access. 4 KiB granularity is fine for streaming but random access
in VRAM gets 4.8x slower (page-table fragmentation / TLB reach: no 64 KiB or 2 MiB fragments left). GTT is bound by PCIe
and does not care. So: pool views at >= 64 KiB granularity via sparse windows are fine; a 4 KiB-scattered VRAM
window is where directory copies (plain BOs) win. Setup cost of the 4 KiB case: 5 s for 32768 binds (150 us each in
this loop, binds are synchronous), another reason to batch.

## Title memory by address for the translated shaders

Since flatimpl (2026-11-29) there is no directory: shaders read title memory by address through the title window
(window 0, `umem::Memory::title_window`), see `boxon-vkshader` `emit::shader` `TITLE_ADDRESS_BITS` and vkback
`flatviews.rs`. (Until then a t254 directory of 64 KiB pages named a numbered copy per buffer object, with
read-only pages for the bounded-stores guard.)

## The title's page pool on umem (historical: as first built under Wine; today umem's views replace placeholders with `MapViewOfFile3`)

No umem API change: it uses `create_pool` / `pool_view` / `unview` / `pool_release` (OP 11/12/8/13) as they are.
Code: `crates/boxon-hle/src/modules/umem.rs` (pool part) and `xmem.rs` (`show_pool`, `hide`, `Section::pool`).
- One umem pool of 64 GiB of offsets, GTT cached (chunks first shown write-combined go to VRAM since the merge of test-1129b), chunks of `BOXON_UMEM_POOL_CHUNK_MB`
  (default 4) backed on the first view. Each `XMemAllocatePhysicalPages` allocation gets a chunk-aligned range of
  offsets of its own; the range is released (BOs freed, `pool_release`) when its section object drops, i.e. when every
  page is freed AND no view shows one. No page is handed out twice before that, so new pages read zeros.
- A title view (`XMemMapPhysicalPages`, scatter, the GPU's `map_alias`) is no longer a `MapViewOfFile3` of the section:
  Wine's view would show the section's own pages, and title threads read them in the microseconds before our mmap
  replaced them (the test `a_title_thread_goes_on_using_the_rest_of_a_view` caught stale reads). Instead the placeholder
  is replaced by a private commit with PAGE_NOACCESS (`VirtualAlloc2 MEM_REPLACE_PLACEHOLDER`), umem `pool_view`s over it,
  then `VirtualProtect(PAGE_READWRITE)`; a fault in that gap waits for the change like before. Unmap: umem `unview`, then
  `VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`. Wine (Proton Experimental 11) supports both. Windows calls
  such views private memory, so `boxon-gpu-vk` is told (`title_umem_mapped`) to guard them like views.
- Our own writes to pages (DirectStorage `write_physical` / `page_window`, `boxon-gpu-vk`'s writes "beside" a view through
  `boxon_gpu_vk::title_memory_beside`) go through a window: a 64 GiB reservation where pool offset o is at window + o,
  pages `pool_view`ed there on first use.
- GPU side: every pool view is bound into the windows at its title address (the pool window's own views too).
- RAM: the title maps nearly all its physical pages into views at load (7.1 GB of chunks backed within 20 s), and a
  GTT BO is resident from allocation, so lazy chunks save little. `BOXON_UMEM_POOL_MAX_MB` (default 4096) leaves
  allocations past it on sections; in the title that takes the 712 + 188 MB allocations and leaves the 6236 MB one out.
- Lifetime for a future live backend: `pool_release` frees at once; the backend must make release wait for the last
  submission that used the range (not done; the D3D12 path does not read umem through the GPU).

## Design decisions

- **Chunking.** RADV puts every BO on each submission's list, so few big BOs. Commits <= chunk/2 (default chunk
  64 MiB) are suballocated from per-kind shared chunks (first-fit free list, 64 KiB alignment, coalescing,
  mmap of the dma-buf at the sub-offset); bigger commits get a dedicated BO; > `max_bo` (1 GiB, clamped to
  maxMemoryAllocationSize) become several extents. Empty chunks are freed, except the last one of a kind.
  Pool chunks are dedicated BOs of the pool's chunk size (2-64 MiB recommended).
- **Lookup.** Lock-free 4-level radix tree over 4 KiB page numbers, with huge-page style entries (a mapping is
  entered as the largest aligned pieces: 4 KiB/2 MiB/1 GiB/512 GiB) pointing to seqlock-protected records
  (start, len, buffer, offset, device base). Readers take no lock and no atomic RMW: 3.2 ns single
  thread, 0.8 ns per lookup with 4 threads (release). Writers are serialised by one mutex. Overlays (view over
  part of a mapping) split the authoritative `BTreeMap` of mappings and re-enter remainders; a lookup racing a
  remap of the same address may transiently return None.
- **Spill.** `Vram` commits (and pool chunks) go to `GttWriteCombined` when a new VRAM BO would break
  `vram_limit`, leave less than `vram_headroom` (default 1 GiB) of the VK_EXT_memory_budget heap budget, or the
  driver says out of memory. Every spill is logged and counted (`stats().spills`); `Block::kind` vs
  `Block::requested` shows it. GTT cached has no spill (fails with `OutOfMemory`).
- **Threads.** commit/view/unview/decommit/pool ops lock one state mutex (they are microseconds); lookups never lock.
- **Safety contract.** The caller owns the address range (reserve it, or commit it through Wine first); whatever is
  mapped there is replaced. commit refuses ranges overlapping our own mappings. decommit/pool_release/unview
  assume the GPU is done with the memory.

## Tests (as first written on Linux; the GPU tests run on Windows now)

`tests/gpu.rs` (9): round trips per kind (CPU write -> GPU copy -> read through same + other view, GPU fill ->
CPU read), views/re-point/unview/decommit/recommit, `gpu_address_of` boundaries, multi-extent + chunk reuse,
spill (vram_limit), 4 writer + 3 reader threads churn, protect/no-access commit, lazy pool + spill + release.
`tests/sparse_mode.rs` (3): bias identity for all kinds, GPU access through second-address views, pools.
`tests/identity_probe.rs` (Linux, removed 2026-12-09), `tests/sparse_probe.rs`: the experiments behind findings 1-4. `tests/bench.rs`: timings.
Unit tests: lookup (boundaries, concurrency), free list.

Timings (Linux, release, RX 9070 XT, 64 KiB view, default 64 MiB chunks):
| | Vram | GttCached | GttWC |
|---|---|---|---|
| commit 64 KiB / 4 MiB / 64 MiB | 5 / 3.5 / 19 us | 15 / 127 / 2466 us | 3.5 / 7 / 93 us |
| decommit 64 KiB / 64 MiB | 2 / 11 us | 2 / 61 us | 2 / 3400 us |
| view re-point | 1.9 us | 1.9 us | 1.9 us |
| CPU write first / warm | 6.8 / 22.7 GB/s | 8.8 / 79 | 8.7 / 28.6 |
| CPU read | 0.01 | 38-82 | 0.18 |
(GTT commit cost is the kernel populating pages; it is paid at commit, not first touch.)
