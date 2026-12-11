# larp-amd and larp City: comparative audit (lead, 2026-12-08)

The lead's direction:
* XUMA is not rebased on larp.
* Every relevant architectural difference is identified, without presuming our choices are
  the best.
* What is generic is ported onto XUMA's ledger and Vulkan backend.
* Never title-specific hooks, hash-chosen replacement shaders, skipped draws, or any
  title-derived material.

Sources, read only (their module documentation; no title code is copied here):
* larp-amd, github.com/iceboerg00/larp-amd, main at 6b5c936 (release 4.6.1, run unmodified at
  the boat: `runs/2026-12-08-common.md`);
* larp City / CNF, github.com/larpcity/larp at 447b9cb.
  * It shares larp-amd's memory modules: poolheap, texheap, heapfeed and cardmem are nearly
    the same files.
  * It adds `residency.rs` (residency priorities) and `ownedslab.rs` (GPU-owned copies placed
    in shared heaps).

## The measured gap (the boat, 2560x1440, RT, no frame generation)

| | larp-amd 4.6.1 | XUMA vk260 |
|---|---|---|
| fps | 31.1 | about 9 |
| frame (median) | 32.0 ms | 108-126 ms |
| CPU preparing a frame | 3.3 ms | 108-126 ms (renderer thread busy 100 %) |
| GPU | not in its log | 87-101 ms |
| draws a frame | about 3,980 | about 3,930 |
| memory | 8.7 GB private; host copies of title memory 1.1 GB | VRAM 13.8 of 14.0 GB; title pool pages 7.2 GB and chunks 2.4 GB in GTT; texture copies and GPU-written images 11.6 GB in VRAM (2.6 GB of it free but fragmented, largest range 52 MB) |

XUMA's renderer CPU in vk260 (a 5 s window, 45 frames):
* the budget reserve's search: 1,599 ms, a defect, fixed 9d558c43;
* slot reads at Execute (the slot path's descriptor mirror, about 72,000 records a frame):
  1,610 ms;
* run_list: 1,133 ms;
* Signal: 402 ms.

## Differences, and what each means for XUMA

| Area | larp-amd | XUMA today | Generic idea to port | Where |
|---|---|---|---|---|
| Descriptor heaps | heaps in the console's format (32-byte views, 16-byte samplers); shaders read records as the console's; title-written ranges fed to one card buffer | slot path: each record mirrored into a host descriptor, about 72k a frame, about 36 ms a frame of CPU | the shaders read the title's records in place: pass B direct mode. Our unified memory needs no feed, the heap is already GPU-visible | pass B (now) |
| Per-draw table copies of descriptor records (larp `descriptor/stage.rs`) | the title makes a view once, when it makes the resource, then copies its 32-byte record into each draw's table. larp makes the record's host view **once**, in a "staged" region of the shader-visible heap, and the draw's list names that slot: a copy costs nothing | each record copied into a frame's table range is "new" to the slot path and decoded and written again: about 72,000 a frame, 36 ms of CPU | a record already translated is recognised by its words, and its host descriptor bytes are reused (a copy of cached bytes, or the slot pointing at the staged descriptor) instead of decoded again. What larp **avoids**, not what it speeds up | pass B (now, first) |
| Render targets and pass-lifetime buffers (the title's alias pool) | placed in one heap, overlapping exactly where the title has them share physical pages (the title's own discard barriers make that legal); 1,645 MiB of addresses -> 476 MiB | each GPU-written image has memory of its own in the arena: 4.0 GB at the boat | images alias where their title pages alias. The ledger knows each page's physical identity, so the packing is derived from it, not from title hooks | pass A |
| Placed textures | D3D12MA heaps that stay; small textures (128 KiB or less) placed on 4 KiB in heaps of their own, so their churn leaves the big heaps whole | arena of 256 MB blocks, first fit; 2.6 GB free in fragments (largest 52 MB) | size classes, with small textures segregated in their own blocks at their own alignment; the arena's classes are only Rt and Copy today | pass A |
| Card budget | one budget with classes in order: caches dropped, then what may live in PC memory placed there, then the title's demand, then the required | reserve and reclaimer per heap; VRAM at its limit, all title pages in GTT | one budget with the same order of classes over the ledger's homes | pass A |
| Streamed geometry and buffers | streamed buffers on the card, through title hooks | title pages read in place from GTT | placement by use at allocation (umem homes): what only the GPU reads lives in VRAM, without hooks | pass A |
| RT structure memory | reserved buffers, chunks mapped by use, idle chunks unmapped | RT heap blocks in the arena (the census's "~6,464 MB" is an estimate that counts each piece as a quarter block; the store holds about 1.7 GB) | fix the census figure; consider reserved buffers for the RT store | pass E/D (minor) |
| Residency priorities (larp City) | WDDM priorities in four tiers: render targets, depth and card-local heaps high; shader-writable textures and buffers elevated; streamed textures normal; upload and staging low. Under memory pressure the OS then pages cold streamed textures out before hot targets | none: VRAM at its limit with no priority given | `VK_EXT_memory_priority` / `VK_EXT_pageable_device_local_memory` on our allocations by class (targets and GPU-written images high, texture copies normal, staging low) | pass A (with the budget's classes) |
| GPU-owned copies (larp City) | placed in shared heaps instead of committed one by one: 1-3 ms each in the kernel, 2,320 at world entry | arena pieces (already placed) | keep ours | none |
| Copies of title memory | write-watched host copies of buffers, per 64 KiB, refreshed before submissions (1.1 GB) | none: umem's one physical identity (better by design) | keep ours | none |
| GPU time | per-phase GPU timestamps (`LARP_CARD_TIMES`) | gpuprof (top pipelines) | per-phase card times in the run's line, to locate GPU cost | pass H tools (early, for measurement) |

## Their history (larp City 799 commits, larp-amd 292, read 2026-12-08)

Most perf commits are many small CPU fixes from contributors:
* lock-free fast paths, buffers kept for reuse, sorted cursors;
* each worth little alone, often behind its own opt-in switch.

The structural ones, and what they mean here:

| Commit (larp City) | What | For XUMA |
|---|---|---|
| 6308c71 | WDDM residency priorities by class | `VK_EXT_memory_priority` by class (pass A, listed above) |
| 45ea36c | small GPU-owned copies placed in shared heaps | we place in the arena already |
| feb3edc | mimalloc as the global allocator | the renderer thread is allocation-heavy (maps, vectors per frame): to measure (a one-line change, generic) |
| 7e0a7f0 | `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` on translated ray queries | legal only if no structure holds procedural (AABB) geometry. The host builder knows each structure's geometry kinds, so the flag can be set while none has any (pass E, small) |
| ecbd66e, 111bb0d | warm manifest of pipelines, cached root signatures | we have the warm-up list and `form_key` |
| 672756a, 73c684b | copies coalesced into one copy send per submission | compare with our fill and copy path in the baseline profile |
| d964563, 54bf91a | no empty submissions; fixed-function state deduplicated | we dedupe state (`fixed_changes`); check empty submissions in the profile |

## RGP on the same scene, and their history since 2026-12-08 (read 2026-12-11)

RGP at the boat, same driver (XUMA vk435/vk443, LarpCity rc.3): LarpCity's GPU is idle 5 % of the
frame (ours 37 %), with 186 command buffers in 22 submissions (ours 715 in 32), 0.20 barriers per
draw or dispatch (ours 0.35) and 132 L2 write-backs (ours ~2,800-3,200). Their costliest event is
an indirect dispatch of 588 groups, 2.3 ms; ours is the indirect dispatch of 14,705 groups, 8.9 ms,
most likely the same RT traversal (their program is a hand-written replacement; ours is the
console's walk lifted to hardware ray queries).

From their history (larp City 1,015 + 354 newer commits, larp-amd 292), generic ideas:
* b0d219e: streamed geometry committed whole in VRAM on cards of 14 GiB or more, no reserved-tile
  `UpdateTileMappings` (which stalled the copy queue behind the graphics queue). Ours: title
  memory stays in the PC's memory behind a sparse window (pass A's question, measured again).
* 91bd9f7 / 5616ce0: `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` on every inline query. Ours: a lifted
  query takes triangle candidates only, so the flag is exact; built (vkshader rayquery.rs,
  `rayTraversalPrimitiveCulling` on the device), to measure.
* fa122d0: redundant global barriers of one Barrier call deduplicated and subsumed. Ours: the
  per-op steps no longer carry the indirect-argument read; an indirect op steps to compute for its
  clamp (`sync::step_class`); exact copies and attachment barriers name their stages (vk441-vk445).
* 60cf468: small heap writes coalesced before upload; larp-amd f6954fc: a heap index read once per
  wave; 5d8a17b: killed pixels leave at the kill. To weigh.
* Not portable: their replacement shaders by hash, title-memory writes (output size, settings),
  hooks.

## Not portable (title-specific or against the contracts)

* Hash-chosen hand-written replacement shaders, 158 of them, among them the RT traversal: title-derived.
* Title-function hooks: the pager, buffer creation, the range allocator.
* Skipped pipelines and draws: AMD workarounds, `pipeline_wait` budgets.
* The title's TAA turned off under FSR, and per-card shader exclusions.

## LarpCity 1.3.1-amd-rc.3 on this PC (2026-12-10)

Build: the latest AMD build of git.larpcity.xyz/larpcity/larp, its SHA-256 checked, run
unmodified. The newest stable, v1.3.0, has no newer AMD build. Settings: 2560x1440, the title's
render scale 1/1 (with the upscaler off, the title renders at 2/3 and scales up itself),
upscaler off, frame generation off, full textures, Series X, the same bench save, borderless
fullscreen. Frame times by PresentMon; A pressed at the title screen by a scan-code key.

| Segment, no cap | LarpCity | XUMA vk413 |
|---|---|---|
| cut scenes before the boat | 40.2 fps average, median 46.7, P95 39 ms, P99 62 ms | 18.6 fps average, median 29.7 (the title's cap of 30), P95 110 ms, P99 169 ms |
| the boat | 37.7 fps average, median 38.8, P95 31 ms, P99 51 ms | 14.7 fps average, median 17.3, P95 134 ms, P99 196 ms |

* Screenshots at 120, 240, 330 and 420 s follow the same path as XUMA (prison, boat cut scene,
  packages, the boat in play); the caps are drawn.
* An earlier reference was stuck at the title screen: discarded.
* Their first start builds the shader cache: about 35 minutes, about 7 cores busy, 2.5 GB.
* The ETW capture (larp-etw) came out with context switches only (23 MB): to take again.

**#2811 (black and flickering objects).** A D3D12 driver defect on NVIDIA: pixel programs of
mesh-shader pipelines get stale user data when the cbuffer row is a constant. The fix adds a
host-set zero dword to every user-data row on NVIDIA hosts. It does not apply to XUMA (AMD,
Vulkan, our own translator), and our flicker differs: every colour texture black in one frame,
with a long frame.

**The difference that matters most** (named on 2026-12-08, measured today). LarpCity never
mirrors descriptors per draw. Its heaps are in the console's format, and a record copied into a
draw's table is pointed at a view made once. XUMA mirrors every read slot: vk419 counted 1.647
billion slot reads a run, record::slot about 19 s of the title's threads (vk409), and about 20 s
of renderer CPU in slow frames. XUMA's pass B direct mode (BOXON_DIRECT_DESC/SKIP) is the
equivalent; it was set aside on 2026-12-08 (driver compiles x6.6, about 50x more by-address
operations). Reconsidered now (lead): a bake and a discovery run in direct mode measure what
disappears on the CPU, what the shaders' resolution costs on the GPU, and how C9.4 holds.

## Next

* Measure larp-amd's per-phase GPU time (`LARP_CARD_TIMES`) at the boat, to compare GPU
  cost against vk260.
