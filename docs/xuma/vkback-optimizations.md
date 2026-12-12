# The old renderer's proven performance work, in the render core

What vkback did that was measured and kept, and where each item stands in xuma-render: present,
made unnecessary, incompatible, or missing (and then re-implemented here, on umem's ledger and
budget, not as vkback did it). Branch `xuma/memory-conformance`. It changes with the code.
**Status: section 1 (card memory) ported: staging, run tables, alignment, the wait at the limit;
section 2 is the inventory, with what was not checked said in each table.**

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

### xr58 (main 3a1ba68, with the staging bound and the wait at the limit), and what followed

| Seen | Cause | Change |
|---|---|---|
| 13 staging blocks (3.3 GiB) with the bound at 4; 2 waits | the bound holds between submissions only (a fill cannot wait for the submission it is recorded in), and one Execute after a scene load carried every first fill made since the last one | `Renderer::fill_ahead` (`renderer/copies.rs`): while the fresh images would stage more than 768 MiB, their first fills go out in submissions of their own, 512 MiB at a time, ahead of the Execute (the old renderer: "send the setup work recorded so far and wait"). `fills_ahead` in the counts. Refills (after `reach`) are not chunked yet |
| 7,592 images refused "no block" with `limit_waits` 0 | the **device** refused the block while the budget held it (948 MB of room): `make_room` asks the budget only. Why the device refuses under its own budget is not known yet | the refusal's `VkResult` and the blocks' state are in the message; after a refusal the memory of ended images is waited for and the allocation tried again; `device_refused` counts; while the device is known full (240 completions, or until memory goes back to it) no new block is asked: a refused `vkAllocateMemory` is slow and thousands in a row were most of `image_make_us` 17.9 s |
| texture copies 10.6 GB with placed textures at 229 MB | not known from xr58's counters. By arithmetic: 29 blocks (7.4 GB) of textures that are not placed ones, so title resource objects, made and filled at their creation and never ended; about 789 allocations of their own (3.2 GB): render targets, depth, large textures | the image stats count by class now: `shared`, `own_targets`, `own_depth`, `own_large` (count, bytes) and `unviewed`: textures no view was ever made of. If `unviewed` is large, object textures are to be made when first named, as the old renderer made them (`ensure_image_or`), not at creation: the creation path is `renderer.rs` `create`, to agree with its owner |
| every image looked at at every Execute, and each fresh one found again by its handle among all | `Images::take_new` scanned the map; the fill loop called `id_of` per fresh image (quadratic at a load) | a list of fresh ids (rule 2) |

### Object textures made when first named (on the branch until xr59's `unviewed` confirms it)

The old renderer made a texture's image when a slot or a copy named it (`ensure_image_or`), and
let go of the ones nothing named. The render core made and filled every texture the title
created as an object, at its creation.

Now (`Images::declare` / `ensure`; `renderer.rs` `texture_made`; `renderer/copies.rs`
`texture_adopted`, `adopt_named`, `ensure_copied`):
* which: a texture the title made as an object (not a placed one: those are made when named
  already), that takes its contents from title memory and that the GPU does not write
  (resource flags without render target, depth-stencil or unordered access). Render targets,
  depth and GPU-written textures are made at creation as before;
* declared at creation: its description kept, its title span booked; no image, no memory, no
  registration, no fill;
* made when named: by a view (`Images::view`, the one place views are made: a view-table event,
  ahead in the stream of the Execute that uses it) or by a copy or resolve of a list
  (`ensure_copied`, on the front before the workers build the lists: the workers read the
  images' table and make nothing). The renderer adopts what was made before the next
  submission is built: the workers' table, the registration and guard with the batch, the first
  fill in the setup (or ahead of it at a burst);
* ended before it was named: never made.

Rules: nothing per draw; a texture is resolved once (rule 2); the workers still make nothing and
take no lock (rule 3). What it rests on: every use of such a texture names it through a view or
one of the three copy calls. A use that does not (none found in `front.rs`: its `cat.image` calls
are those copies) would find no image, as for any texture that failed to be made, and is counted
there.

Counters: `declared_waiting` (declared, not made), `made_when_named`, `named_failed` in the
image stats. Files outside mine, given by the main agent for this: `renderer.rs`
(`texture_made`'s tail, two calls at the top of `submit_parts_inner`).

Tested on the GPU (`xr-image-probe`): a declared texture has no image and no memory; one that
ended is never made; its first view makes it and the owner is told once; it is in the next
submission's fresh images.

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

## 2. Inventory by area

Status words: **present** (in xuma-render or in a component both renderers share), **obsolete**
(it only made a mechanism the render core does not have cheaper: the slot mirror, per-frame
descriptor writes, holds released at presents, global bind waits), **ported** (re-implemented
here), **missing** (to port, with what decides it), **to measure** (a counter of the report says
whether it matters). Evidence is the code named; "checked" means read in both renderers, "not
checked" means the render side was not read yet.

### 2.1 Texture memory: allocation, sub-allocation, classes, lifetimes

| Optimization (vkback) | Measure that validated it | In xuma-render |
|---|---|---|
| Images suballocated from large device-local blocks, one `vkAllocateMemory` per block (`arena.rs`) | tex-r10: an allocation per image was most of an image's creation | **present** (`images.rs` `Blocks`, 256 MiB; xr46) |
| Free ranges found in O(log n), exact size at the alignment | xr50 (32 s of allocation in 3 minutes with the linear list) | **present** + **ported** (`alloc_aligned`, section 1) |
| Render targets, depth and large images on memory of their own (the driver's dedicated allocations) | `imgmake.rs` | **present** (`images.rs`: attachments and > 64 MiB) |
| Buffers suballocated from blocks: the AMD Windows driver allows a few thousand live allocations (`bufheap.rs`) | vk130: 104,495 RT builds dropped at 9,662 structures | **present** for RT (`rt.rs` `AsHeap`, lease heaps) and, since section 1, for the run tables; **to watch**: every `Gpu::buffer` is one allocation (the report's object counts per account) |
| The next block made ahead, off the renderer's thread, only while it fits the budget (`arena.rs` maker, `allocate_memory_within`) | step 4 | **to measure**: `memory_us` in the image stats. Rule 3 allows it (the maker shares no lock with the workers) |
| Classes by lifetime (streamed textures apart from long-lived ones, so that blocks empty whole) | none found: vkback's arena had one class; its evacuation existed because blocks did not empty | **not a vkback acquis**. A design question for the render core: placed (streamed) textures and object textures share blocks today |
| Block evacuation (`residency.rs` `evacuate`) | `memory_contracts.rs` P1-11 | **missing**, deferred: xr56's blocks were full; decided by `blocks` x 256 MiB against `block_bytes_used` in the next runs |

### 2.2 Residency and card-memory pressure

Section 1, plus:
| Optimization | Measure | In xuma-render |
|---|---|---|
| One budget for all card memory, by account, limits from the device's budget (`umem::budget`) | M5, remediation step 4 | **present** (shared; every allocation of the render core goes through `budget::allocate_memory`) |
| Residency priorities per account (`VK_EXT_memory_priority`: what the card reads every frame first, transfer memory last; larp City's tiers) | larp-audit.md; `budget::priority` | **present** (applied inside `budget::allocate_memory`: the render core's accounts get them) |
| The reserve search only when something may have become evictable (`Reserve`, `ReserveStamp`) | audit C3: 6-31 ms a present; pass D: 35 ms a frame at the boat | **obsolete as written** (it made the old slot-named eviction search cheap). The render core's eviction (`placed.rs` `placed_pressure`) must keep the property: no scan of every texture at every present when nothing can go. Main agent's file: to check there |
| Title write-combined memory on the card, spill to GTT (`TITLE_VRAM_MAX`) | boxon-hle `umem.rs` | **present** (section 1) |
| Card copies and replicas of title pages the card reads steadily (`cardcopy.rs`, `replica.rs`) | vk427: two programs 1.48 -> 1.22 and 1.35 -> 1.01 ms | **missing, and not to port as it was**: they rest on the slot path's views. The render core reads title buffers by address through the window; whether a steady-read set should live on the card is pass A's open question, to decide on a GPU profile of the render core, not by porting |

### 2.3 Staging, uploads, buffer reuse

| Optimization | Measure | In xuma-render |
|---|---|---|
| Bounded fill ring with waits (`fill.rs`) | vk309 | **ported** (section 1) |
| Run tables off the card, shared | `fill.rs` | **ported** (section 1) |
| Detile runs cached by shape | vk309: 21 us a texture | **present** (`fill.rs` `runs`) |
| Fills as a GPU detile batched in the setup job ahead of the lists | texture-latency.md, streaming.md 1 | **present** (`fill.rs`, the setup tape) |
| Refills put off when the ring is busy (`Prepared::Busy`, `defer`) instead of waiting | `fill.rs`: ring waits 0-171 against 276-291 ms per 45 s | **missing**: the staging bound waits for first fills and refills alike. To port if `waits at the bound` shows up in a run: a refill may wait one Execute, a first fill may not |
| Rings for transient GPU data (uploads, generated command streams, RT inputs and scratch): a buffer per use was memory that grew | `fill.rs` `upload_info`, `hwrt.rs` lease heaps | **present** (`render/src/ring.rs`: chunks reused once the timeline passed their last use; one ring per owner, no lock: rule 3). Like the staging ring before section 1 it has **no bound and no trim**: a burst's chunks stay. xr56 books 96 MB (indirect) and about 100 MB (RT) there: no action; the accounts `xuma indirect ...` and RT scratch in the budget line are the watch. If they grow, `staging::Ring`'s policy is the one to reuse |
| Zero pieces shared (`ZERO_BYTES`), row tables | `fill.rs` | not checked |

### 2.4 Hot paths: allocations and locks

| Optimization | Measure | In xuma-render |
|---|---|---|
| Lists recorded on workers (tapes) | perf-spikes hand-off 10-11; render-core.md | **present** by design (`parallel.rs`, rule 3) |
| Derived registrations and guard requests by the batch | vk309: 123 us + 46 us a texture | **ported** (pass 1: umem `regbatch`) |
| Registry lookups indexed, batches applied in linear time | pass 1 | **ported** |
| Slot cache, slot store, slot release, per-slot state machine (`slotcache.rs`, `slotstore.rs`, `slotwrite.rs`, `slotrelease.rs`, `slotstable.rs`, `descjob.rs`) and everything that made them cheaper | vk452: 238k slot reads a frame | **obsolete** (rule 2: the render core has no slot mirror) |
| Lock waits instrumented (`umem::lockwait`) | vk314: 20 s of the renderer off the CPU | **present** (shared) |
| Renderer and recorder threads at above normal (`prio.rs`, `XUMA_RENDER_PRIORITY=1`, off by default) | issue #1; never made the default | **present** for the renderer's thread (the bridge raises it), **missing** for the render core's list and pipeline workers under the switch. An opt-in A/B, not an acquis: low priority |

### 2.5 Copies, barriers, submissions

| Optimization | Measure | In xuma-render |
|---|---|---|
| Exact barriers between barrier points (`sync.rs`, `barsites.rs`) | contract C9 | **present** by design (`barrier.rs`, rule 4): not compared site by site |
| Submission off the renderer's thread (`submit.rs` `start_submitter`) | stream-spikes: binds sent by the next submission cost up to 120-140 ms p99 | **to measure**: `queue_us` in the report (the front submits itself). umem's bind sender thread, which was the larger part, is **present** (shared, `binds.rs`) |
| Command buffers recorded and freed by their worker, pools trimmed (`cbpool.rs`) | cmdpool-fault diagnostics | **present** (`parallel.rs`: each worker's own transient pool; freed by the timeline) |
| Sparse binds coalesced, merged, sent by a thread, ordered against submissions (`binds.rs`) | streaming hand-offs 3-4, stream-spikes | **present** (umem, shared). Rule 4 asks for binds ordered by range, not one global dependency: `submit_wait` is one dependency per submission; to look at with a run that shows bind waits |
| Queue-ordered page-mapping copies at their event | pass 2 (D16) | **ported** |
| Holds released by the real writer, not at presents | render-core.md | **present** (pass 2: `sched.rs`) |

### 2.6 Caches and reuse

| Optimization | Measure | In xuma-render |
|---|---|---|
| Pipelines made on workers, draws wait (no drops), cache on disk in shards (`pipejob.rs`, `pipewait.rs`) | verify r1; vk24-vk25 (shard size) | **present** (`compile.rs`, `pipelines.rs`, `wait_pipelines`, `warm.rs`) |
| Views made once per image and description | rule 2 | **present** (`images.rs` `views`, `views.rs`) |
| Samplers made once per description | | **present** (`renderer.rs` `sync_samplers`, `sampler.rs`) |
| Detile runs per shape | vk309 | **present** |
| Placed views shared per texture and view | xr46 | **present** (`placed.rs`) |

### 2.7 RDNA2 and the AMD Windows driver

| Fact or optimization | Evidence | In xuma-render |
|---|---|---|
| Sparse binds take effect without waiting for their wait semaphores: the bind sender meets each batch's dependencies on the CPU | memory-tests.md T2 (5-9 of 64 pages wrong without) | **present** (umem `binds.rs`) |
| A few thousand live allocations at most | vk130 | **present** (blocks; 2.1) |
| No D24 attachments: 24-bit depth as D32 float | `images.rs` `depth_format` | **present** |
| Pipeline cache data past a size is saved in part only: shards | pipelines.rs (vk24-vk25) | **present** |
| CPU reads of card memory are very slow (0.01 GB/s): nothing the CPU reads lives there | umem `Config::force_kind` note; pass A | **present** (placement by attribute); the run tables keep it (host memory, written once) |
| Device-generated commands for ExecuteIndirect, descriptor buffers, memory priority | `indirect.rs`, `heap.rs`, `budget.rs` | **present** |
| Card memory oversubscribed pages to system memory and the GPU falls to 1 fps before any error | xr51 (16.4 of 15 GB, 1.3 fps, then lost) | **the reason for section 1**: the budget's limit must hold before the driver's |

### State at the end of this work (2026-12-12), and what stays open

In main: the staging bound and trim, the run tables in host memory, aligned image ranges, the
wait at the card's limit, the first fills of a burst sent ahead, the fresh list, the device
refusal handling, the image stats by class. On the branch only: object textures made when first
named (`3304abc`), to integrate if a run's `unviewed` count shows that textures nothing names
hold the card.

Open, each with the number that decides it (none was decided here: no game run is this
branch's):
1. **Why the device refuses a block under its own budget** (xr58: 7,592 images). The failure's
   text carries the `VkResult` now; `device_refused` counts. Not known.
2. **What the 10.6 GB of texture copies are**: the class counters (`shared`, `own_targets`,
   `own_depth`, `own_large`, `unviewed`) say it in the next run. If render targets and depth
   dominate (about 789 allocations of their own in xr58), the cause is elsewhere than lazy
   making: the title's transient targets share memory on the console and each has its own image
   here; not looked at.
3. **Refills at the staging bound**: they wait as first fills do and are not sent ahead in
   chunks. Decided by `waits at the bound` and the staging blocks after `fills_ahead`.
4. **Block evacuation**: `blocks` x 256 MiB against `block_bytes_used`.
5. **Blocks made ahead off the front** (`memory_us`), **a submission thread** (`queue_us`).
6. **The transient rings** (`ring.rs`) have no bound and no trim; small in xr56.
7. Not checked: zero pieces, barriers site by site.
8. Not measured at all in a game run: `3304abc`.

## Coordination

* Mine (lead's matrix): `render/src/images.rs`, `render/src/fill.rs`, `render/src/staging.rs`
  (new), the budget and residency paths, umem.
* Touched outside them, one line each: `render/src/gpu.rs` (`Place::Host`), `render/src/rt.rs`
  (`FreeList::alloc_aligned` and its test: the free list is the image blocks' too),
  `render/src/renderer.rs` (`fills.set_timeline`), `render/src/renderer/diag.rs` (the staging
  figure of the report is `Fills::staging_report`), `render/src/lib.rs`.
* Decided with the main agent (2026-12-12): `Images::make_room` calls nothing in `placed.rs`;
  `placed_pressure` runs at the next Present when the image stats' `limit_waits` or
  `limit_overruns` grew, and chooses what ends.
* Not touched: `renderer/placed.rs`, `renderer/census.rs` (main agent); the translator (Fable 1);
  coverage files (Fable 3).
