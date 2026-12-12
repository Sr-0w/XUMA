# The old renderer's proven performance work, in the render core

What vkback did that was measured and kept, and where each item stands in xuma-render: present,
made unnecessary, incompatible, or missing (and then re-implemented here, on umem's ledger and
budget, not as vkback did it). Branch `xuma/memory-conformance`. It changes with the code.
**Status: section 1 (card memory) done for staging, tables and alignment; the residency policy
and the rest of the inventory are in progress.**

## 1. Card memory: pressure and residency

### The measure (xr56, 182 s, main at 823f9da)

| Account (card heap, budget 14,359 MB) | Held | What it is |
|---|---|---|
| texture copies | 11,132 MB | 31 image blocks of 256 MiB (8.2 GB taken) + render targets, depth and large images of their own |
| staging | 4,604 MB | 12 ring blocks (3,072 MB), kept after the load bursts; 929 run-table buffers (about 1.5 GB) |
| title chunks in card memory | 2,294 MB | umem (not looked at yet) |
| descriptors, indirect, RT | about 600 MB | |
| **total** | **16,357 MB** | 65,797 allocations past the limit; in xr55 49,824 placed textures refused: the black world |

### What the old renderer did, and what the render core had

| Mechanism (vkback) | Validated by | Render core before | Now |
|---|---|---|---|
| **Fill ring bounded**: one 256 MiB ring; a fill that finds it full waits for the GPU's oldest batch (first fills) or is put off (refills) | vk309: 16 waits, 10 ms in 235 s of streaming; `fill.rs` `gpu_fill_prepare` | a ring of 256 MiB blocks that only grew: 12 blocks, 3 GiB, never given back | **re-implemented** (`render/src/staging.rs`, a policy with no Vulkan): at 4 blocks the fill waits for the oldest submission that reads a block (only what one submission stages alone may pass the bound); a block idle for 600 completions goes back, one spare kept. Waits counted in the report |
| **Run tables off the card**: runs in a host-visible 64 MiB ring, row tables in 4 MiB blocks | `fill.rs` (`run_ring`, `TABLE_BLOCK`) | one buffer per shape, in card memory (resizable BAR), one `vkAllocateMemory` each: 929 objects, about 1.5 GB | **re-implemented**: shared 16 MiB blocks of host memory (`Place::Host`), filled linearly, account `Upload`; read once per fill, front to back |
| **Image memory by exact size**: arena pieces of the image's size at its alignment | `arena.rs` | `size + align - 1` taken per image and given back: up to an alignment wasted per image, counted as "used" | **fixed**: `FreeList::alloc_aligned` (the size only, at a multiple of the alignment; complete: a request the free bytes hold is never refused) |
| **The reclaimer** (`residency.rs`): before the limit (`keep_reserve`, each present: copies no slot shows go, least recently used, whole blocks first), at the limit (`reclaim`: evict, wait for the GPU, give empty blocks back, try again), nothing to evict: allocate and say the overrun | remediation step 4 (P1-11), `memory_contracts.rs` `p1_11_*`; audit C3 (the search only when something may have become evictable: 6-31 ms a present before) | none in `images.rs`: an allocation past the limit was an overrun, then a refusal by the device (xr55). `renderer/placed.rs` (main agent) ends idle placed textures when the budget's room falls under 1 GB | **the wait at the limit re-implemented** (`Images::make_room`): when a block (or an image's own memory) is about to be asked and the budget does not hold it, the newest submission an ended image is behind is waited for, the memory of every ended image comes back, and the image takes it; with nothing retiring the allocation is made and counted (`limit_waits`, `limit_wait_us`, `limit_overruns` in the image stats). **What may go stays the owners' choice**, made before the limit (placed textures: `placed.rs`); a call from `make_room` into the owners (evict now, then wait) is the next step, to agree with the main agent |
| **Block evacuation** (`evacuate`): a sparse block's live copies made again elsewhere so that the block goes back | P1-11 tests (`a_block_of_copies_is_evacuated_before_an_allocation_passes_the_limit`) | none: a block goes back only when empty | **next**, after the reclaim: xr56's blocks were full (8.24 of 8.32 GB taken), so evacuation is not what xr55 lacked |
| **Blocks made ahead** (the arena's maker thread: the next block allocated off the renderer's thread, only while it fits the budget) | step 4 (`allocate_memory_within`) | blocks made on the renderer's thread at the first image that needs one (`memory_us` in the report) | **to measure first**: `memory_us` per run says whether it matters with 256 MiB blocks |
| **Title memory the CPU only writes, on the card** (placement by attribute: the title's write-combined heaps, 0x2404, and write-combined pool chunks in card memory up to `TITLE_VRAM_MAX` 3.5 GiB; past it, or when the card lacks room with 1 GiB of headroom, GTT write-combined) | boxon-hle `umem.rs` (`TITLE_VRAM_MAX`: at 1 GiB the heaps spilled and the GPU read them over PCIe; in card memory frame times improved) | **present** (umem and the title side are shared with the old renderer): the 2,294 MB of chunks on the card heap in xr56 are these heaps, placed at boot | nothing to port. Under pressure they are the one large block that is not a copy: moving them to GTT gives 2.3 GB back at the cost that measure found; not done without a run that asks for it |

Expected after this step (to confirm in the next run's budget line): staging at most 1 GiB + the
large fills' own buffers while they are in flight, run tables 0 on the card: about 3.5 GB of card
memory back, the total under the budget before any eviction.

### Against the render core's design rules (render-core.md)

A vkback mechanism that only made the slot mirror, per-frame descriptor writes, holds released
at presents or global bind waits cheaper is **obsolete**, not missing, and is classed so in the
inventory. What this step ports, by rule:
* rule 1 (no allocation per draw) and rule 2 (nothing resolved twice): run tables made once per
  shape, in shared blocks (one `vkAllocateMemory` per 16 MiB, not per shape); staging is O(1) per
  fill, one allocation per block; an image's range is one O(log n) free-list call.
* rule 3 (no global lock on the workers' path): all of it is the front's own state; no lock.
* rule 4 and "the bottleneck must not move back to the front": the staging bound is the one
  place where the front can wait for the GPU. It waits only for a submission already handed to
  the queue, only when 1 GiB of staging is in flight from earlier submissions, and the report
  says how often and how long (`waits at the bound N in M ms`). If a run shows it costs frames,
  the bound (`staging::MAX_BLOCKS`) is the knob, and the alternative is the old renderer's other
  half: a refill (not a first fill) is put off to the next Execute instead of waiting.

### Guarantees and tests

* `render/src/staging.rs` `the_ring_is_bounded_trimmed_and_never_reuses_bytes_in_flight`
  (generated bursts and calm stretches against a model of the GPU): no byte of a block is handed
  out while a submission in flight reads it; the bound is passed only by one submission alone; a
  block is given back only when no submission in flight reads it; a calm stretch leaves the spare.
* `render/src/rt.rs` `aligned_ranges_take_their_size_only` (against a model of the gaps).
* GPU: `xr-image-probe` (the budget capped on the real device: an image at the limit waits for
  the submission its room is behind, takes the memory that came back, no third block and no
  overrun; with nothing retiring the block is made past the limit and counted).
* GPU: `xr-fill-probe` (9 shapes, 0 bytes differ) with the host run tables and the aligned image
  ranges; xuma-render lib 59 passed; policy 7.

## 2. Inventory (in progress)

To cover next, in this order: allocation and sub-allocation (arena classes and lifetimes), staging
and upload rings, hot-path locks and allocations, copies / barriers / submissions, caches (detile
runs, views, samplers, pipelines), RDNA2 specifics. Sources: `vkback/src`, the Git history of
vkback, umem and xuma-gpu-vk, `docs/xuma/runs/`, pass-a*.md, texture-latency.md, refill-volume.md,
streaming.md, larp-audit.md, STATE.md.

## Coordination

* Mine (lead's matrix): `render/src/images.rs`, `render/src/fill.rs`, `render/src/staging.rs`
  (new), the budget and residency paths, umem.
* Touched outside them, one line each: `render/src/gpu.rs` (`Place::Host`), `render/src/rt.rs`
  (`FreeList::alloc_aligned` and its test: the free list is the image blocks' too),
  `render/src/renderer.rs` (`fills.set_timeline`), `render/src/renderer/diag.rs` (the staging
  figure of the report is `Fills::staging_report`), `render/src/lib.rs`.
* Not touched: `renderer/placed.rs`, `renderer/census.rs` (main agent); the translator (Fable 1);
  coverage files (Fable 3).
