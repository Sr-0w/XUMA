# vk27: first gameplay inventory (non-STRICT discovery, 2026-12-04)

Run: Vulkan branch at 0b124a4f + precompile as boxon.exe (125,465 pipelines), BDA shaders,
2560x1440, Series X profile, title RT on (its own BVH4 packs, node test emulated by vkshader).
World entry, opening cinematic, then ~10 min of real gameplay (the user played). 11,065 frames,
no device loss, no watchdog, no dropped list, pipeline cache 79,285 hits / 0 misses.

## Numbers (gameplay part, last 200 host lines / last 100 profile windows)

| What | Value |
|---|---|
| fps in the world | avg 13.8, min 7.2, max 30 |
| host frame | GPU median 91 ms, "preparing" (vkback CPU) median 52 ms |
| work per frame | ~6,200 draws, ~3,500 dispatches, ~1,360 recorded calls on the renderer |
| renderer thread | 45 ms/frame of events; Execute 41 ms |
| `slot_reads at Execute` (index slots) | 17.4 ms/frame |
| `run_list` | 14.9 ms/frame (stage1 prepare 6.2, record+merge 5.3) |
| list stage (aside thread) | 21 ms/frame |
| descriptor bytes (helper thread) | 8.3 ms/frame |
| texture refresh (renderer) | 4.7 ms/frame; 626,659 refills, 121 GB over the run (~11 MB/frame) |
| descriptor slots rewritten after a refusal | 400,534 (360,210 with a submission in flight) |
| write_view | ~76,000 descriptor writes/frame |
| page-mapping copies | 50-120 ms each from release to done |
| process memory | 35.6 GB private at the end |

## Analysis (dependencies)

1. **GPU 91 ms = title memory read over PCIe.** Every home is RAM today (ARCHITECTURE.md section 2):
   textures, geometry, BVH nodes, constants all cross PCIe (26 GB/s vs 387 GB/s VRAM). The
   emulated RT node test reads BVH nodes the same way. This is the first lever (step 2).
2. **CPU 52 ms = descriptor emulation.** The title writes raw descriptors into its heaps; vkback
   reads index slots at every Execute (17 ms), mirrors bytes (8 ms aside), and rewrites ~76k
   descriptors per frame; 400k slot rewrites came after refusals, most with work in flight.
   Cost is proportional to slots looked at, not to slots changed (violates "cost ∝ work").
3. **Texture refills are a copy architecture.** Title-memory textures are detiled into host
   images and refilled when the write watch sees their pages written: 121 GB in the run. The
   title's swizzle (console GB_ADDR_CONFIG) differs from the host's, so an alias is not possible;
   the copy is a detile cache. What is wrong is how often it runs: page-granular watch, a refill of
   the whole texture per write, refills of textures the GPU then reads once.
4. **35.6 GB process memory**: to account (host images + arenas + umem + driver pipelines).
5. **RT share unknown**: RT ON/OFF A/B on the same scene needed (lead 2026-12-03).

## Grouped fix pass (in order)

A. VRAM homes for GPU-only pages (ARCHITECTURE.md 2-3), with CPU-fault migration, budget.
B. Descriptors: changed-slot tracking (cost ∝ slots written), no full index-slot read per Execute.
C. Texture refills: dirty sub-ranges (mips/slices) only, coalesced per frame, skip if unread.
D. Memory accounting line (process private split by owner).
F. Fidelity: no texture sampled while empty (`GPU_UNFILLED` clear to 0 seen as fluorescent trees
   and textures that vanish, user report); the water rainbow band under the binoculars.
G. Stability (vk28, RGP attached, frame ~1490): title read a garbage pointer at +0xb7b9b
   (`[rdi+0x10]`, rdi 0x6291df000 = start of a page in the title's 24 GB CPU-view range of its
   physical pool, protection 0x4): the CPU view showed a wrong/stale page. Suspect: ordering of
   pool view remaps vs the title's reads (batched CPU view rounds). First occurrence; vk27 passed.
   vk28 retry (RGP again): its trace failed ("result -2") at 14:28:1x UTC and at that second many
   title threads read garbage pointers (+0x27c196e, +0x1f1ead, +0x4e9d265, ...). Both RGP runs
   corrupted title memory, the run without RGP (vk27, 15 min) did not: **RGP profiling mode is
   unusable with host-imported title memory + sparse windows (its trace failed and the title
   crashed at the same second). GPU time split: vkback's own gpuprof instead.
   **Correction**: vk29 and vk30 (no RGP) crashed the same way at world entry (frames ~1500-1730):
   G is real, 4 of 5 runs since vk27. Lead's triage rule 2026-12-04: it blocks safe development
   (no trustworthy gameplay run) -> resolve now, at the source if the mechanism stays.
   Evidence so far: garbage is high-entropy (compressed/texture-like); objects hit are streamed
   resources (self-relative offsets, magic 0x7b6a09ad at +0x31a60ac) in both the pool's CPU views
   (0x629..-0x62d..) and umem-committed 0x22004 memory (0xd..). Ruled out: DirectStorage queue
   self-submits (0 in every crashed run). Next evidence: the corrupted pages' bytes
   (`BOXON_CRASH_PAGES`) and xmem's view of each page (crash page notes).
   **Withdrawn (vk47: crash at 16.5 GB commit; vk45/vk46 were confounded), see STATE.md** ~~Resolved as minor (2026-12-04 evening, vk39-vk46)~~: G appears only when the system already
   holds ~64 GB of commit at start (leaked by killed runs; reproduced with a 48 GB commit hog,
   gone after a reboot: vk44 played 3+ min). Commit limit not reached (peak 100.7/127.9 GB). Lead:
   minor, documented in STATE.md; the per-killed-run commit leak (~4 GB) is to fix.
E. RT ON/OFF A/B and hardware RT (step 5) after A-C.

Validation: STRICT run on the reference save (`bench-save-2026-12-04`), PresentMon frame times.
