# Vulkan backend: state (read first after a compaction)

## 2026-12-12 midnight: R9G9B9E5 views fixed the lighting; first render-core frame times (xr94)

- **xr90 (fidelity 5f82996).** A GPU-written R32 texture now lists R9G9B9E5 among its formats.
  Before, 248-310 HDR views were refused and read zero. With the fix, skin, lighting and the
  cloud fringes are correct, and the cutscenes look close to the console (xr90 sheet).
- **xr93 isolation.** The beach pose with arms out appears at the same moment in every run, so it
  is the title's animation, not a regression.
- **xr94 (integration d5be2fb, with the frame record).**
  - Frame times: median 29.9 fps, P95 528 ms, P99 1460 ms, and 229 s of the 284 s spent in frames
    of 100 ms or more. The stalls dominate; per-stretch windows are being added.
  - put_off 13707 against put_off_made 467: under full VRAM, most textures never get an image.
    That explains the black characters and grey geometry in the fast montage (xr93 s195-s210).
    Memory session 6 is working on it: 12 GB of texture copies, a reclaimer that never frees room,
    put-off textures that stay unmade.
  - No crash and no device loss.
- **Still open:**
  - the remaining white frame (exposure after a dark shot), probed R3;
  - VRAM;
  - the per-stretch frame time, then 30 fps;
  - the translator round with its rebake;
  - removing vkback.

## 2026-12-12 23:00: T-pose fixed, post-boat crash fixed; characters animated (xr89)

xr89 ran a local merge of tpose-bufview 7c6bcef, audit-memory 1b18789 (crash fix 04300c9) and
debug-tpose 9eb07f0, on integration 4715d00.

The cutscenes before the boat show animated characters: the arrest, the station, the family,
Lucia's close-ups, and Jason walking on the beach. The run had no crash and no device loss.

- **T-pose.** The root cause was found by differential probing, then settled with the ISA and the
  header.
  - The ped mesh remaps bone indices through a typed view: `buffer_load_format_x idxen`, with the
    title's V#.
  - Our view was cut to the width of the resource description (974 elements), whereas the
    console bounds it by NumElements (1948). vkback cut it the same way.
  - Element 1783 read 0, so every bone took the same matrix and the skeleton was rigid.
  - Fix: a buffer view spans its elements (desc::buffer_span). Views that run past their resource
    are counted.
- **Post-boat crash.** It was caused by three races in the M18 read guards. Fixed in 04300c9 with
  stress tests.
- **Ruled out on the way:**
  - CPU and GPU agree on every watched view (xr85);
  - the palette is animated in memory;
  - DispatchX and DispatchMeshX already run.
- **Still open:**
  - fully white or washed-out frames (150, 204, 222, 228 s) and very dark faces (162, 186 s);
  - VRAM: M20 pools no target, because the title's transient targets use scattered pool pages;
    the next design is targets sharing identical ordered page lists;
  - the translator round with its rebake (v17), and the removal of PE-side translation in render
    mode;
  - 30 fps, then removing vkback from the default build.

## 2026-12-12 late night: umem windows conformant; M20 measured; geometry trail; AMD reproducer

- **umem windows (study branch 0443123).**
  - The 2 GiB windows remove VUID-06409. Every umem GPU suite and render probe passes.
  - VUID-02731 stays visible and counted, as the lead's provisional exception (CPU/GPU-shared
    memory). A startup probe gives its verdict.
  - Bind cost without the validation layer: about 0.3-0.45 us per bind, flat across the number of
    bound ranges and the window size. One queue and merged adjacent binds are kept.
  - GPU-only title memory goes to native VRAM. The mechanism passes its synthetic tests, but the
    reference title has no GPU-only memory (headers, Ghidra, census).
- **AMD reproducer** (xuma-work/amd-report, outside the repository; not sent): on driver 26.11.2
  the capability is not reported (sparse + host allocation), yet it works (same bytes both ways).
- **M20 measurements** (xr-target-probe):
  - Sparse depth targets lose HTILE (x3-x4), so M20 uses no sparse binds.
  - Pooled colour targets, and pooled D16, are as fast as dedicated ones (LOAD or DONT_CARE after
    a discard).
  - D32 and D32S8 lose about 15% out of a dedicated allocation; the rule is to be decided from the
    page sharing.
  - Mutable targets now list their cast family.
- **Budget**: room is found one submission ahead and the limit is never passed (xr-image-probe
  20/20).
- **Geometry (T-pose).**
  - Mesh 244ca58c reads its whole vertex blob from root SRV 3, and its ISA has no store.
  - In xr80 the blob's head is zero while its tail is written.
  - The page-watch runs xr82/xr83 gave nothing: the title's heap addresses change between runs,
    and vkback had no warm cache. A watch keyed to the draw rather than the address is being made.
- **Commands**: every barrier is scoped from the console evidence (kit guides, Ghidra).
- **Translator**: M9 writer sets (9135e19). The ray-query lifter lifts 6 of 7 conformance cases.
- **Next**:
  - an integration round with every branch except the translator;
  - the probe set;
  - a game run;
  - then the translator and one rebake.

## 2026-12-12 night: first integration run (xr80): lit, textured world; no device loss in 420 s

Build: xuma/integration d588e1e. It merges the descriptors, commands, memory and stream-rt audits.
The translator is not merged yet: it needs a rebake.

### Fixed
- **Lighting tiles shade.** Probe 2285 counts 3.7 M fragments over 28 class draws; xr77 counted 0.
  - Cause: the title writes the D16S8 class buffer through R16 and R8 UAV views of its planes.
  - Fix: colour twins per plane, copied directly through maintenance8.
- **The opening scene displays lit and textured.** Screenshots xr80/s150 and s156 show Lucia's face
  in the cutscene, then the mangrove with sky and vegetation.
- **No device loss in 420 s.** xr76 and xr77 lost the device after 3-4 min.

### Open
1. **Characters stay in bind pose.** Watch probe on mesh 244ca58c:
   - the palette t0[4] holds real rows, but the same bytes from frame to frame, and nothing writes it;
   - the per-instance records (root SRV 3) read all zeros.

   The producer is being traced in Ghidra and the ISA (translator agent).
2. **Washed-out image** (white veil in the cutscene) and **purple fringes on the clouds**.
3. **Dark ground or water.**
4. **VRAM**: heap 1 at 12.6/15.4 GB, of which:
   - texture copies 10.2 GB;
   - own targets 2.6 GB;
   - twins 0.33 GB.

   The census counts:
   - 245k GPU->GPU overlaps (nearly all partial, through page aliases);
   - 264k GPU->copy overlaps;
   - 507 declared reuses, 14k discards;
   - 250 title writes over GPU textures.

   Owners: memory session 2 (M20, M7) and the umem windows (b995dabe).
5. Since this build, the commands audit removed the per-Execute barrier, which the console
   evidence proved needless: the console issues no flush at an ExecuteCommandList boundary.

## 2026-12-12 evening: gameplay runs suspended; completeness and wiring audit in five domains

### What the runs showed
xr76 and xr77 (all merges, warm cache):
- **Device lost** after 3-4 min.
- **Lighting tiles produce no fragments.** 180 indirect draws:
  - the probe proved they receive their root constants: rc2 = [class 0..89, mode 1/2];
  - the vertex shader (console ISA via the SDK disassembler) outputs z = class/65535;
  - the depth test is EQUAL;
  - the 2560x1440 D16S8 class buffer they test against is written by no host work (fills 0, copies 0, no attachment write).
- **Characters** are in bind pose and unlit.
- **Ghosts** of earlier scenes.
- **VRAM is full.** Heap 1 is at 13.9/13.9 GB, of which texture copies take 11.6 GB:
  - 6.0 GB of live sampled images;
  - 2.6 GB of own render targets;
  - 0.76 GB of own depth;
  - about 2.3 GB of slack.

  This caused 188 RT build allocation failures and 554 budget refusals.

### Root of the class
GPU-written textures:
- live in their own images;
- were not registered in the derived registry;
- are never refilled.

Title GPU stores to memory (buffer UAVs, by address) are not reported. Another identity over the same bytes therefore keeps its own content. CONTRACTS C8.7 lists this as a known C1 deviation. It is a memory-coherence violation (C1, C8, C9.3), not a tile defect.

### Done (main)
- **Alias census**, f02c247: `XUMA_ALIAS_CENSUS=1` registers GPU-written textures as `Kind::GpuImage` and classifies overlaps through the ledger.
- **Probe frame**: root constants and indirect draws in its input trace; the state of every probed pipeline.
- **Merged**: render-standalone, 7b7d460.
- **Rule** "Platform references first": AGENTS.md and CLAUDE.md are now local and out of git.

### Now
Five Opus agents audit and complete the target architecture, one domain each (brief `xuma-work/briefs/audit-common.md`, documents `docs/xuma/audit/`):

| Domain | Branch |
|---|---|
| memory | xuma/audit-memory |
| commands and execution (with the matrix) | xuma/audit-commands |
| descriptors and views | xuma/audit-descriptors |
| translator and pipelines, on top of translator-opt b341938 | xuma/audit-translator |
| streaming and RT | xuma/audit-stream-rt |

Scope (lead's correction): vkback rendered the world, animations, textures and lighting
correctly, so the audits cover xuma-render's completeness against vkback's functional coverage,
its wiring to the existing components, and what changed since the rewrite. Mechanisms that worked
before are not reopened without proof. The target is parity, keeping the render core's structure.
The main agent alone runs GPU tests, probes, runs and rebakes. Gameplay runs resume only after the audits are integrated and verified; then one rebake for the translator.

## 2026-12-12 afternoon: the loading screens display; the 3D is lit but white, the device still lost

* **First runs with current shaders (xr65-xr73).** The bake under the contract takes 2 h 20; the
  store is `tr-7db8cc5948110798`.
* **Root cause of the black illustrations (5d6ace8):** the list builder kept one "layout the
  descriptors are bound for" for compute and graphics. A list that dispatched before it drew never
  bound the descriptor buffers for graphics: its pixel shaders read slots at random. Confirmed on
  screen in xr73. The stale translator was a real defect but not this one's cause.
* **Other defects fixed:**
  * The geometry stages of rectangle pipelines were made only by vkback's bake: half of every
    rectangle was missing with a new store (xr66). `vk-store warm` makes them; a missing one is an
    error.
  * Indirect mesh dispatch records have x only; y and z were run as found.
  * RT structures were registered over an upper bound of their size and ended by their neighbours'
    remaps: about 48,000 unresolved instances in xr66, none reported since.
  * Descriptors outlived their images (8e32454); **under audit**, see below.
  * Indirect commands that change no state are ordinary indirect draws, not generated commands.
* **Open 1: device loss**, same scene every run, submissions 22,150 to 28,240, always in world
  mesh draws of 0 to 7 groups (mesh `5bd95fde`, pixel `398971d1`). Excluded: generated commands,
  group counts, unbounded loops, mesh output counts. Descriptor binding and 8e32454 did not stop it.
* **Open 2: the 3D turns white** over about 30 s (xr73): lighting values of 8 to 9 where the
  reference has about 2. Automatic exposure is suspected, not shown.
* **Open 3: GPU cost.** About 77 ms a frame against 52 with the old shaders. Pixel shaders grew
  three times (placed lookups at every access), and 73 atomics per pixel mark used descriptors for
  vkback only (`mark_sampled`).
* **Tools added:** breadcrumbs per command with shaders and indirect sizes; the probe frame sees
  compute writes, indirect draws, draw statistics, vertices, constants, samplers, image levels and
  makes the placed lookup on the GPU; `xr-draw-probe` draws the title's shader pair off line.
* **One Fable** (lead, 2026-12-12) audits resource lifetimes on `xuma/resource-lifetime`. It owns
  heap, images, views, entries, retire and placed; I keep front, indirect, tape, probes, shaders.

## 2026-12-12 morning: the black loading images: the host ran an old translator

* **Root cause, found by the differential probe.** On the loading screen both renderers run the
  same draws. xuma-render's illustration draws (pixel shader `82ba5eae`) read six BC7 placed
  textures that exist, are in the placed table and whose title memory holds data, and still
  write zero. Their SPIR-V has no placed-table lookup: the renderer's translation store was last
  written on 2026-12-10. `translate-dir`, which makes the host's DXIL, is a separate cargo
  workspace that `cargo build -p xuma` does not build; the installed one was of 2026-12-11
  02:58. Translator versions 12 to 14 (placed views, the conformance fixes) had never reached
  the GPU. **Every picture, VRAM and performance judgement of xr30-xr63 was made with stale
  shaders.**
* **Fix: the shader contract** (lead, 2026-12-12; `greenfield/translate/src/contract.rs`).
  * The translator is inside the executable; the separate tool is gone.
  * `dxil-probe` (C++) states the hashes of its sources, its library and its bindings; one that is
    not this runtime's refuses the start.
  * The translation store is named by its contract and carries it; another contract's is set aside.
  * The renderer's descriptors are compared with the translator's at start.
  * The pipeline cache is deleted when translations, descriptors, device or driver changed.
  * The title side's cache never serves another translator's entry, and keys on every switch the
    translator reads (a hand-kept list had missed `XUMA_LOWER` and the ray-query lift mode).
  * The launcher refuses a failed build (xr59 ran an old executable after one).
  * Found on the way: vkback kept its own copy of the view table's size (782,335 entries, the
    translator 520,191). Such constants are imported now.
* **Renamed.** Everything named boxon is xuma: the executable (`xuma.exe`), crates, switches
  (`XUMA_*`), data folders. Kept: the upstream project's name in CREDITS and the README's licence
  line, dated reports.
* **VRAM.** The driver (Windows, AMD) reports a constant budget and a usage of 0; the OS counters
  show 1.4 GB held by other processes. The budget now takes a device refusal as the heap's limit
  for 10 s. With it and object textures made when first named, xr63 had no refusal and no image
  missing (xr61: 29,242 refusals).
* **Open.** Device lost at 131 s (xr61) and 184 s (xr63), both in the 3D; the second with no probe
  running. To be judged again with current shaders (one conformance fix is for a device loss).
* The PC restarted at 02:59 for a Windows update (no fault).

## 2026-12-12 night: integration of the three agents, differential probe built

* **Integrated in main.**
  * Fable 1 (shader conformance): 10 commits; translator version 14 (spilled user data,
    masked constant-buffer loads, 16-bit rounding to nearest even, loop regions, mesh groups).
  * Fable 2 (memory): staging ring bounded and trimmed, run tables in host memory, images take
    their size only, wait at the card's limit, fills of a load burst ahead in their own
    submissions, device refusals counted and retried, images by class.
  * Fable 3 (render review, 2 rounds): placed textures hold only their streamed levels (F1:
    229 MB instead of 4.0 GB in xr58), placed views over GPU-written textures alias them, depth
    views, clears, SYNC answered, write-back of GPU-written textures read through title memory,
    present planes, blend factors.
  * Mine: sampler heap read over its own slots (xr57 crash at start), RT bottom-level table made
    again after a failed make (xr58: renderer panic at 100 s), placed pressure scan gated.
* **xr58 (before the last fixes).** The loading screens' grey bands show, the illustration
  between them stays dark; the world is grey without textures. VRAM is full: heap 1 14.5/15.4 GB,
  texture copies 10.6 GB (placed only 0.23 GB of it), staging 3.3 GB, 7,592 images refused.
* **Differential probe** (xuma-debug.md): xuma-render writes the same per-op pixel history as
  vkback's pixprobe; `probediff.py` gives the first divergent op. xr60 (xuma) then a vkback run
  on the same save give the first comparison.

## 2026-12-11 late night: the black scene's causes, xuma-debug built in

* **Found with frame captures (now xuma-debug):** meshes, depth and shadow maps were right; the
  albedo was black and every lighting and post target zero; auto-exposure then ran to white. The
  title's streamed textures are views of placed memory whose records the shaders read from title
  slots, which the new core never wrote (it reads no slots): every streamed texture sampled null.
  Implemented (703ee4b): the title side tells each placed record, the renderer makes the texture
  once per content, pins its view in the inline arena and puts the record in a GPU table the
  translated shaders probe (translator 12).
* **Placed ends:** an overlap rule ended two thirds of the placed textures while draws still named
  them (descriptor trace: 718 missing records); replaced by streaming.md section 4 (a placement
  ends nothing; idle textures end only under arena pressure). Still to do: the content rule
  (a write over contested bytes ends the copy behind).
* **Crashes in title code (write to 0):** the title's 10 s frame watchdog after the renderer
  stalled: blocking captures first (made asynchronous), then one vkAllocateMemory per texture
  (textures now share 256 MiB blocks).
* **xuma-debug** (docs/xuma/xuma-debug.md): event ring, violations (umem's loud failures) with
  first-violation capture and ring dump, control channel, asynchronous captures, contents audit,
  per-draw descriptor trace. Also: value waits held at their place (c27b5bb), targetless draws
  drawn, every XOR swizzle mode and the console driver's default modes (oracle-checked).

## 2026-12-11 night: device losses resolved; every XOR mode addressed

* Device losses: root cause = compaction-only RT records never recorded (front condition);
  fixed 61e9d7c; xr30 592 s with both compactions, 200k executes, no loss (render-core.md).
* Textures: every 2D XOR swizzle mode (incl. the variable-block `VAR_R_X`, the default choice on
  the Series X) addressed with mips, slices and BC (2341f57), regression tests from reference
  layouts.
* Next: the black 3D and loading images (aliased textures written by the GPU, value waits on the
  GPU, unknown targets), then parity, STRICT, performance.

## 2026-12-11 afternoon: xuma-render reaches the 3D; ExecuteIndirect whole; cache warmed as boxon

* xr7 (timestamps fixed): the title passes its intro and reaches the 3D (first time the GPU fans
  spin up), title screen right; 3D black, video green, loading images black. Causes in the
  report: 269,200 ops skipped for cold pipelines, 338,789 ExecuteIndirect with multi-argument
  signatures, textures written by the title's CPU never guarded.
* Fixed (551a7a2, 6d16f7c): page guards over texture copies (`WRITTEN` to the derived registry);
  ExecuteIndirect with every signature's per-command state through VK_EXT_device_generated_commands
  (a rewrite pass into the core's push layout; bindings generated from pinned Khronos vk.xml with
  layout asserts; xr-indirect-probe passes on the GPU); no draw skipped for a cold pipeline (the
  Execute waits); pipeline cache in 8 parts warmed by `xuma xuma-warm` (AMD keys its cache by
  executable; ~1.43 GiB per cache); an IGNORED line in the report.
* Rule (lead): no result is valid while IGNORED > 0. Later `xuma xuma-warm` becomes `xuma warm`.
* Evening: xr8 (DGC, warmed cache: 1,035,826 generated ExecuteIndirect, 0 cold pipelines, video
  right) stuck on a white fade: the title waits on hardware RT the core did not have. Built the
  core's own RT (3d578f5: plan/record split, one-dispatch inputs, books by counts with narrowing,
  entry recycling, real compaction, VRAM trim, STRICT checks; xr-rt-probe passes), the console
  single dispatch, CopyMemory, Sync. xr9 runs it.

## 2026-12-11 day: render core rewrite started (`xuma-render`, render-core.md)

* Lead decision: a render core written from scratch, vkback kept as the reference until parity.
  Rules: no allocation per draw, no repeated resolution, no global lock on the worker path, sync
  from real dependencies; only Xbox contracts and XUMA invariants are kept.
* Built and checked: foundations (views made once, tapes, worker pool, reorder, retire, arena;
  14 unit tests and an allocation test showing 0 allocations on warm paths); step 1 device and
  descriptor heap on umem (xr-heap-probe on the 7900 XT: 384 MB heap in 88 ms); view descriptions
  and the entry writer (entry event -> cache -> heap, 10/10 GPU checks).
* Design correction: constant and placed views cannot simply become table entries (vk109: about
  780k placed views in 3 min, with no safe release rule). They stay self-describing records, made
  once on the host and found through a GPU hash table that is only a cache, with the by-address
  path as the fallback.
* Built since (all pushed):
  * the front: push programs, list builder with compute and draws (state written only on change),
    barriers and barrier groups, copies of buffers and textures, ExecuteIndirect (one-argument
    signatures), labels;
  * pipelines: compute and graphics (2,000/2,000 recorded graphics pipelines made);
  * images and the GPU detile (byte-exact), texture views, refills through the derived registry (C8);
  * the stream intake, the renderer, lists built and recorded in parallel on workers, present,
    page mappings in queue order (map-order);
  * the bridge switch `XUMA_RENDER=1` (vkback stays the default and the reference).
* The translator fingerprint now covers only its own dependency closure (a dependency added
  elsewhere re-translated all 25,889 shaders, 28 min).
* First live run (xr1) under way: the one-time bake under the new key first.


**2026-12-11 (night), `main`: where our shaders wait, measured.**
* Per program at the boat, by console hash (our gpuprof over 269 frames against LarpCity's
  `LARP_CARD_TIMES`): f22a76fc 3.15 ms (LarpCity < 0.12, hand-written there), 3592426e 1.71 (same),
  6d7fe774 1.51 / 0.41, a5dcdb5a 1.48 / 0.28, 776d835d 1.33 / 0.55, 940c2635 0.83 / 0.15, df11dcd0
  0.75 / 0.29, 34fb51b8 0.74 / 0.13; our top 30 programs 19.9 ms a frame, theirs about 2.6 ms.
  LarpCity's heavy compute programs use as many registers as ours (RGP: 144 VGPRs, occupancy 10),
  so register pressure is not the difference.
* RGP instruction timing of f22a76fc (vk450, `VKB_NAME_PIPELINES=1`, `--rgp-instruction-tracing`):
  95.7 % of its time is `s_waitcnt`; about half of it after `global_load_b128/b96/b32` (reads of
  title memory by address, 4,000-23,000 cycles each), a quarter after the BVH node test, the rest
  after descriptor buffer loads (10,000-33,000 cycles). VALU 3 %, SALU 2 %. The shaders wait on
  title memory across PCIe (the pool lives in the PC's memory); LarpCity keeps the title's
  geometry whole in VRAM (b0d219e). vk453 measures the window rebinding of card copies
  (`UMEM_CARD_REBIND=1`, 4 GB), which also covers reads by address.
* **Not PCIe**: the title page pool made in VRAM for a run (vk455, a measurement switch since
  removed; the census showed 20 GB of CPU views over VRAM/WC chunks) changed no program's GPU time
  (f22a76fc 3.16 / 3.15 ms, a5dcdb5a 1.65 / 1.48, serialised total 79.1 / 78.8 ms). The waits of
  4,000-23,000 cycles are not the bus. Pointer: the replicas of vk427 (ordinary VRAM buffers at their
  own address) did help a5dcdb5a (1.48 -> 1.22) and 6d7fe774 (1.35 -> 1.01), where the pool in VRAM
  (read through the sparse title window, bound in 64 KiB pieces) did not: next, the cost of reads
  through the sparse window itself (translation misses on scattered reads), against reads of the
  same bytes from an ordinary buffer.
* **The cause found: reads through the sparse title window bound in small pieces.** `vk-pcie`
  (random cycle over 1 GiB, contents checked): scattered dependent reads, 1,024 groups, plain VRAM
  4.31 G/s; a sparse buffer bound in 64 KiB pieces 0.65 G/s (6.6x slower); 1-2 MiB binds 2.5-3.0;
  8 MiB 4.1. Single-wave latency is about the same: the cost is address translation under many
  scattered misses. In game (`UMEM_BIND_SIZES=1`, vk456, MiB bound over the run): binds < 128 KiB
  9,339, 128 KiB-2 MiB 26,633, >= 2 MiB unaligned 13,222, >= 2 MiB aligned 10,891. Every read of
  title memory by our shaders goes through that window, which explains the uniform 3-7x and why
  the pool in VRAM changed nothing. LarpCity reads its copies of the title's buffers from ordinary
  allocations (its pieces). Next: read-mostly title memory from ordinary VRAM allocations, through
  the window where binds can be made large, else through copies (PLAN "Order now" 1).
* Consolidating the window's binds tried and dropped: the 2 MiB-aligned inside of each contiguous
  mapped run bound again as one bind (vk458: 10.9 GB rebound; vk-pcie shows a rebind recovers the
  large-bind speed, 3.09 G/s) changed no program's GPU time. The shaders' slow reads are not those
  ranges' translation. The census (`UMEM_BIND_SIZES`) and the probe stay. RGP still classes the frame
  CPU bound (GPU idle 37 %): next, the CPU side (recording ~25 ms a frame at the boat, LarpCity 3.7).
* CPU: the renderer is busy the whole frame, mostly mirroring descriptor slots (vk451 window:
  serial slot reads 1,040 ms, descriptor writes 550 ms, by kind placed buffer views 732, not a view
  364, buffer views 362, texture views 344, constant views 302). Direct mode as it stands is not
  the cure: vk460 (`XUMA_DIRECT_DESC=1 XUMA_DIRECT_SKIP=1`) cut scenes 19.2 fps, boat 7.6, recording
  32 ms a frame, 54 C9.4 rewrites, 1 device loss; vk459 with `XUMA_PRESENT_DEPTH=1` stalls the
  present 10 s a frame (the title's previous frame is not submitted yet) and still has C9.4
  rewrites, so they are not our GPU's lag. The C9.4 check compares against the words at the call:
  a record the title fills after recording and before its Execute is legal (the console's GPU reads
  it at execution) and is counted as a rewrite. To settle first: the reference at the title's
  Execute, on its own thread.
* Direct mode's C9.4 check now takes the words at the title's Execute as its reference (umem
  `c9exec`, noted by xuma-gpu-vk `c9_check_execute` under `XUMA_C9_EVIDENCE=1`). vk464 (clean
  machine): 740 records filled between the call and the Execute (read as the console reads them,
  no longer errors), 2 changed after the Execute in 103 M compared, 1,285 "two records in one
  submission" (the console's GPU also reads the last one for both calls when both writes precede
  the Execute: the slot path is the one that differs). One device loss with every breadcrumbed
  draw and dispatch finished: the fault is in unmarked work (prologues, copies, binds, present).
  Note: a crashed run can leave its xuma.exe alive holding VRAM (vk463 ran with half the budget);
  check for it before a run.
* Direct mode's two halves (vk465, `XUMA_DIRECT_DESC=1` without the skip): recording falls (cut
  scenes 6.1 ms a frame against about 8, boat 19.8 against about 25) but the frame does not: cut
  scenes 19.0 fps, boat 8.8 (default about 21.5 / 15). The GPU pays more than the CPU saves; the
  shaders now read every record from the title's heap through the window. The GPU hang comes at
  the same place in every direct run (presents 4266-4543: umem's binds wait 10 s for the reader,
  C6 queue waits given up at presents, then the title's watchdog ends at +0x23cf683), with or
  without the skip, and no breadcrumbed draw or dispatch left unfinished.
* The title's cached GPU memory (0x22004 chunks, 2.3 GB, GTT cached) moved to VRAM for a run
  (vk466, measurement switch since removed): the card overflowed to write-combined GTT and the GPU
  hung at 109 s (umem binds wait 10 s, then the title's watchdog at +0x23cf683), as direct mode does
  (vk461 at 119 s, vk460/vk464 at presents ~4290). Every change of where or how title memory is read
  has met this hang: the sparse binds' ordering against the reader under such changes is the next
  thing to examine (binds.rs 715, C6 waits given up at presents).
* The hang's mechanism (reading, to confirm): the title's waits for a memory value are holds on
  the CPU (live/release.rs); one that never holds is let go at a present (C6, a rule-32 error), and
  the parts behind it are submitted out of their order. umem's bind batch then waits on the CPU
  (binds.rs 715) for reader work that itself waits for that batch's number: the 10 s time-out, then
  the driver ends the device. In direct mode the value never comes because its writer's records
  resolve elsewhere (to find: which writer, likely a placed buffer view); with the cached memory in
  VRAM, likely because the CPU-side check reads a stale view. Two fixes to weigh: never submit past a
  given-up wait in a way that can close a cycle with a bind batch, and make the value's writer right.
* **Correction of the per-program comparison above.** gpuprof serialises every op (ALL_COMMANDS
  timestamps around each), so its per-program times are upper bounds with cold caches; LarpCity's
  `LARP_CARD_TIMES` are not taken that way. The 3-7x per program is in part this artifact: the same
  `Dispatch(320, 180, 1)` takes 215 us in RGP (vk450) where gpuprof gives 750 us. Compare RGP with
  RGP only: frame at the boat ours ~60-65 ms with the GPU idle ~37 % (busy ~40 ms), LarpCity ~26 ms
  with the GPU idle 5 % (busy ~25 ms). So the GPU gap is about 1.6x and the larger share of the
  frame is the GPU waiting for our CPU: the renderer's recording (descriptor mirroring) comes first.
* Direct mode with direct placed views (vk467, `XUMA_DIRECT_PLACED=1`): no C6 given up any more,
  but the bind time-outs (6) and the device loss remain, so the C6 release is not the hang's only
  path; and recording rose to 186 ms a frame in the cut scenes (placed views' direct path), 3.2 fps
  at the boat. The hang is to be found from the GPU side (which submission never completes), not
  from the value waits.
* **Direct-mode hang, narrowed (vk468-vk471).** Not a semaphore cycle: with the bind log's new
  per-slice timeline values (vk470), bind batch 311 waits for reader 1598 while the reader stands at
  1596, and submission 1597 waits only for bind 308 (bound to 310): the GPU work of one renderer
  submission never ends, and Windows resets the GPU (TDR) ~2 s later, before umem's 10 s time-out.
  The C6 value waits given up at presents follow from the stopped GPU; they are not the cause.
  vk464's breadcrumbs: every started op finished, the next issued op never started, so the hang is in
  a command that was not marked (copies, resolves, structure builds now carry breadcrumbs too,
  `crumbs::TAG_*`). vk471 (with them) did not hang: it ended at 225 s on crash G (+0x32629bb, read of
  all-ones). Next: repeat with breadcrumbs until the hang names its command.
* Barrier narrowing (4016f2b) reverted (e2cbd4d): no gain, and crash G came back with it (3 in 6
  runs after 0 in 20); vk451/vk452 after the revert: no crash.

**2026-12-10 (night), `main`: where the frame time goes, measured against LarpCity on the same path.**
* LarpCity 1.3.1-amd-rc.3 at the boat: 38 fps, ~4,000 draws a frame (as ours), 3.7 ms CPU a frame,
  GPU 89-92 % busy at 2.5 GHz and ~200 W, VRAM 11.2 GB. XUMA (vk434/vk435): 16.4-16.5 fps, P95
  125-128 ms, GPU 90-97 % busy at 2.2-2.6 GHz but 135-165 W, VRAM 14.8-15.1 GB (budget 14.2 GB).
  The same compute programs take 3-7x LarpCity's GPU time (gpuprof vk426 vs `LARP_CARD_TIMES`)
  while our instruction ratio is 1.6-2x: the gap is not the translator's code.
* The slow fast-scene stretches before the boat (5-10 fps) coincide with VRAM reaching the card's
  ceiling: GPU clock falls to 1.2-1.5 GHz, 75 % busy, ~90 W (Afterburner log of vk434).
* Not the cause: GPU clock (same as LarpCity in game); title memory over PCIe for the hot compute
  programs (`UMEM_CARD_COPY_MB=2048`, vk427: no change); barrier access masks (`MEMORY_*` vs exact
  device accesses, vk436 + RGP: the driver writes back and invalidates the L2 the same, ~2,800 a
  frame, on barriers whose destination includes indirect-argument reads or every stage; switch
  reverted).
* RGP at the boat (vk435): GPU idle 37 % of the frame (the frame waits on our recording), 2,771
  barriers, 1,794 dispatches, 1,003 indirect dispatches, 2,885 indirect mesh draws, 832
  buffer-to-image copies, 715 command buffers in 32 submissions.
* Arena at the boat: 12.1 GB of blocks = 6.0 GB images (4.0 GPU-written, 2.0 copies) + 2.5 GB RT
  heap blocks + 2.8 GB free inside blocks (2.2 GB in 17 copy blocks). `VKB_ARENA_COMPACT=1`
  (residency.rs `compact_copies`, A/B, built next) empties the emptiest copy block when copy blocks
  hold more free bytes than the reserve.
* Fixed: presents went through a compute queue; overlays (RTSS, Steam, OBS) record graphics work
  on the present's queue and faulted the GPU (8135245: present from a second graphics queue).
* RGP, same scene and driver (LarpCity's capture works with the title-screen A press fixed):
  LarpCity GPU idle 5 %, 6,723 events, 186 command buffers in 22 submissions, 0.20 barriers per
  draw/dispatch, **L2 132 invalidations / 132 write-backs**; XUMA GPU idle 37 %, 11,681 events,
  715 command buffers in 32 submissions, 0.35, **L2 2,803 / 2,881**. Its barriers wait for the
  shader stages only (`VS PS CS`, K/L0/L1); ours are `FULL` or `PFP` (indirect-argument reads), for
  which this driver writes back and invalidates the L2. Every indirect op of ours reads clamped
  arguments the clamp prologue's own barrier orders, so the per-op steps (`step_to_cs`,
  `step_to_gfx`) no longer carry the indirect read (`VKB_STEP_INDIRECT=1` restores it; vk441).
* Output size: the title renders at 2/3 of a 3840x2160 output (2560x1440) and upscales with its
  own FSR to 4K, which vkback shrinks to the 1440p window. The 4K output is the title's choice
  for this console type: it follows neither its `settings.xml` resolution nor the reported display
  mode (vk438-vk440). LarpCity changes it by writing into the title's memory (not ours to do). The
  4K tail (upscale, final post, UI) is a few ms, not the gap.
* The direct SPIR-V backend question (lead, 2026-12-10): parked. The measured gap is in the
  backend (memory, caches, recording), not in the code format (shader-chain-study.md, lowering-poc.md).

**2026-12-10, branch `xuma/xlaudit2`: translation after CARE (`xlaudit.md` section 11; built and
tested offline, no run yet).**
* `XUMA_LOWER` default 1013 (`XUMA_LOWER=245` is the translation before it, byte for byte):
  `DX9_SEEN` (256: the legacy multiply's idiom kept recognisable for converted integers and
  taken for two bounded factors: the console's +0, 2 instructions for 5) and `CBUF_DWORD` (512:
  a constant-buffer dword at an address of unknown place in its row is DXIL's scalar load; of
  known place, the row). `REORDER` (1024) built, exact, not default (-0.2 %).
* Driver code against 245: 37 hot compute programs -0.9 %, 200 random -0.5 %; the whole store
  translates with the same 195 refusals; vkshader 386 passed, vkback 287 passed.
* Finding 4 answered (the hardware's instruction gives +0 for a zero factor); open for the lead:
  a product by a constant factor keeps IEEE's zero sign (exact form: +2 instructions each, about
  +3 % of a5dcdb5a). Buffer descriptors' four scalar instructions are the driver's (a 64-bit
  index changes nothing).
* Needs: the A/B run (defaults against `XUMA_LOWER=245`), the picture, STRICT.

**2026-12-09 (later), branch `xuma/xlaudit` of this repository: lane booleans by what the lanes
there need (`xlaudit.md` section 9; built and tested offline, no run yet).**
* `XUMA_LOWER` bit 128 `CARE`, default (245; `XUMA_LOWER=117` is the translation before it, byte
  for byte): a lane mask read by a vector instruction, guards, branch conditions and joined masks
  are lowered without the conditions the lanes that are there already hold (`structure.rs`
  `Bools::care`, `Structured::uses`). A select under EXEC reads the compare alone, as on the
  console, not the compare ANDed with the path.
* Static (driver code): -2.4 % instructions on 37 hot compute programs, -3.4 % on 200 random
  ones (`s_and_b32` -39 %, SGPR lane moves -9 %); a5dcdb5a -7.7 % (1.37x -> 1.27x the console),
  922e1d0e -13.7 %, 982f3ccc -21 %.
* vkshader 383 and vkback 225 tests pass with it in the default; two new tests. The whole store
  translates as before (25,750, the same 195 refused); pixel modules -1.35 % in bytes, compute
  -2.72 %, none larger.
* Needs: the A/B run (defaults against `XUMA_LOWER=117`, gpuprof at the boat), the picture, STRICT.
* Measured and left (`xlaudit.md` section 9): mask operations instead of selects between lane
  booleans (net +0.3 %, dropped); legacy products with a factor converted from an integer (the
  driver's matcher misses them, 5 instructions for 1; the cheap form changes a zero's sign:
  finding 4 first); buffer descriptors at 4 scalar instructions each in the driver (1.4 % of
  compute code, driver-side).

**2026-12-09, branch `xuma/xlaudit` (second audit of the translation chain, `xlaudit.md`; not
merged; built and tested offline, no run yet).**
* Corrected: larp-amd's compute at the boat is 7.4 to about 18 ms a frame (the list read in larp5
  holds draws only); the gap to our 32.7 ms is 2x to 4x, and on the programs both sides list we
  are not slower (10.3 against 14.1 ms). Slower classes: a5dcdb5a's family (3.4x), the console's
  wave64 programs, the RT program.
* Corrected: the dispatch time is in about 330 dispatches of about 150 programs; 1,700 of the
  2,250 dispatches cost under 1 ms together.
* Built: gpuprof gives each direct dispatch's groups and group size (throughput in lane
  instructions per program); `XUMA_LOWER` bit 64 `COUNTED_LOOPS` (default 117): loops whose
  passes the code states carry no iteration limit; `loop-census`.
* Offline: vkshader 381 and vkback 280 tests pass; 53 is byte-identical to xleff's translation
  (200 programs); 9,344 of the store's 116,935 loops are counted; **3 pixel programs had loops of
  256 or 512 passes cut at 128** (fixed); the driver unrolls the counted loops (compute code
  +2.3 % in instructions on 219 programs: larger, not known faster).
* In game (vk298, merged f394758d): 17.6 fps, GPU 56.0 ms with counted loops; the 53 arm crashed
  twice (the title's intermittent crash); no measured regression; the default stays.
* **The throughput table (`tools/gpuprof/thru.py`, `xlaudit.md` section 7): a third of the
  dispatch time (10-13 ms) is in dispatches of at most 4,096 threads, over half under 65,536;
  full-screen passes are 4-6 ms.** The small dispatches are bound by one wave's latency (path
  length, spills, scratch, waits), not by throughput, and not by PCIe reads (unchanged with
  vk294's replicas). a5dcdb5a's large dispatch runs near the card's peak: bound by instruction
  count.
* Next: one wave's executed path, console against host, on the heavy family; a5dcdb5a through
  larp's translator; then guards in `structure.rs`.

**2026-12-09, branch `xuma/xleff` (translation efficiency of the hot compute programs,
`xleff.md`; no run yet).**
* The expansion is 1.3-1.4x the console's instructions on the heavy programs; their waterfalls are
  the console's own (51-72 loops there, 7-14 on the host).
* Two translator fixes, default, `XUMA_LOWER` bits: `UNIFORM_READS` (16: lane reads with a
  computed lane stay scalar) and `TABLE_SLOTS` (32: one clamp per table against a null run of
  4,096 slots, vkshader `NULL_RUN`, vkback `VIEW_ENTRIES`). Static: instructions -2.0 % (hot 20) /
  -2.9 % (200 random), vector buffer loads -35 % / -21 %, more SGPR lane spills (+12 % / +5 %).
  `XUMA_LOWER=5` is the baseline's translation byte for byte.
* Next: the in-game A/B (defaults against `XUMA_LOWER=5`, gpuprof's dispatch class), STRICT and
  the picture; then SGPR pressure (descriptors and constant rows the driver keeps live).

**2026-12-08 (night, latest): the baseline's first runs, larp audit, CPU-bound now.** This entry
comes before the earlier ones, which stay as they were.

* **Reference.** larp-amd 4.6.1 (D3D12, unmodified) runs the boat at 31.1 fps, native 1440p
  with RT; its CPU prepares a frame in 3.3 ms (`larp-audit.md`).
* **Baseline defaults** (6e9321a3): RT on, refits on, the title's builder off, lowering
  NO_DIAG + REGIONS (diagnostics kept under STRICT). Pass B direct mode is not adopted: driver
  compiles x6.6 (`pass-b.md`).
* **Fixes, measured:**
  * pass D's reserve search: 35 -> 5.8 ms a frame (9d558c43);
  * RT refits only from a source of the same build shape (9416e020). vk261 crashed in the
    driver's submit with the old check; vk263 ran 14,988 refits clean.
* **vk262/vk263 at the boat:** about 12.3 fps, 81 ms a frame, CPU 81 ms, GPU 63-65 ms
  (vk260: 87-90). Whole run: GPU median 79-82 ms.
* **CPU first.** Slot reads of the draws' tables cost about 36 ms a frame, all on the serial
  path. Done: translations kept by view-table entry (0684256b), measured by vk264.
  * Chosen next: descriptor expansion on the GPU from an entry table (`pass-b.md` "Chosen").
* **GPU.** `gpuprof` at the boat in vk264 (`VKB_LIVE_SHOT` + `shot.gpuprof`).
* **Pass A** (`pass-a.md`):
  * PCIe measured: x18 stream, x45 dependent reads (`vk-pcie`).
  * The title's memory is all CPU read-write, all in GTT. Part 1 (no-CPU memory in VRAM)
    is dropped.
  * Aliasing GPU-written images saves about 1.4 GB (census: 2,833 MB of ranges over 1,449 MB of
    pages).
  * Then card-side copies of hot GPU-read buffers as a bounded cache (larp: 50 -> 4.5 ms and
    71 -> 12 ms).
* **Rules:** CLAUDE.md and AGENTS.md consolidated (b00abd13, 882430d9).
* **vk264-vk267** (`runs/2026-12-08-common.md`). The boat runs at 13.5 fps: CPU 72 ms, GPU 62 ms.
  * The serial slot path's fast branch is taken per slot: -8 ms a frame (vk266).
  * vk267 measured nothing new: the parallel slot path has been disabled since the import
    (`PARALLEL_SLOTS_MIN = usize::MAX`). It is not revived, because the work goes instead.
* **Pass B v2** (`pass-b.md`): the card expands the title's records, with no per-slot CPU work.
  * Step 2 is done (a80f82a7): buffer descriptors built on the card from the driver's template
    are byte-exact against the driver (GPU test).
  * Next: the entry table and the expansion reading the records (steps 1 and 3).
* **2026-12-09 morning (latest), the boat: about 17.7 fps; CPU about 50 ms, GPU about 56 ms** (vk288; STRICT clean with defaults, vk289).
  * **New defaults:** parallel list recording (4 threads, C9.4-conformant: a list that changes a slot runs serially at its place).
  * **Also in:**
    * the clamp prologue kept shared when no store since it can reach the record (`sync/reach.rs`: images by physical page, buffers by unordered-access buffers): GPU -4 ms;
    * list starts in O(1);
    * memory priorities.
  * **Card-side copies, first slice** (merged, `UMEM_CARD_COPY_MB`, off):
    * correct in STRICT (vk291: 11,681 samples, 0 differing);
    * ineffective: 8 of 63 MiB copied, with remap churn and drains from rebinds;
    * vk290 crashed once (exit 139), unexplained.
  * **Next for the GPU:**
    * measure what the binds cost against what copies save;
    * consider copies at an address of their own read by the shaders (larp's way: a translator change, no rebind);
    * find what the 33 ms of dispatches read (by-address reads are not in `VKB_USAGE`).
  * **Next for the CPU:** pass B v2 (slot misses about 21 ms); run_list's remaining serial work.
  * **Texture blackout:** seen once by the lead (vk281), not since; `XUMA_TEXPRESENCE=1` is the switch to catch it.
* **2026-12-09 night, the boat:** about 15 fps; CPU 56-64 ms, GPU 64-68 ms. The GPU is the limit.
  * **CPU fixes, all measured** (`runs/2026-12-08-common.md`, vk268-vk276):
    * C9.4's scope check (-9.5 ms a frame);
    * the reserve's listing (-5.7 ms);
    * the RT instance table's alias cache, by each object's own views version in umem.
  * **STRICT (vk277), defaults only:** no rule-32 abort to the boat.
  * **Memory priorities by account** (vk278): about 2 ms, at the edge of noise.
  * **Tried and reverted:** ExecuteIndirect draws in place (vk280). Most of them are mesh dispatches.
  * **larp-amd with `LARP_CARD_TIMES`:** 30.7 ms of GPU a frame. Its hashes match ours by prefix, and it has no compute program above 0.065 ms, while our dispatches take 33 ms.
  * **Next:** pass A's card-side copies of the title's buffers read by compute (`pass-a.md` "Revised design"), then our own sync (11 ms: clamp splits of mesh records).
* **The reserve search at presents** still cost 6.4 ms a frame with nothing to evict. VRAM is
  full, so the reserve is short at every present. The memo was left out once in 2,471 searches,
  because naming changes every frame. The candidates are now listed once per present instead of
  at each of the four searches (to be measured in the next run).

**2026-12-08 (evening, latest): full hardware RT, then the official baseline, then pass A.**
This entry comes before the earlier ones, which stay as they were.
* **Order** (lead, PLAN.md "Order now"): finish full hardware RT and turn the title's BVH
  builder off; then the official development baseline (`baseline.md`: everything built
  enabled, measured, made default, STRICT revalidation); then pass A reopened, before pass H.
* **RT.**
  * 397/397 loops lifted, 101 proven (e42ae79f: committed pointers merged by value, per-query
    hit markers).
  * Attribute loads still reading console structures: 371 -> 35.
  * vkback makes a translation keeping software loops a rule-32 error (39281297).
  * vk259 (builder still on): clean to the boat, 0 rule-32 errors, GPU median 111 ms, about
    8 fps at the boat.
  * vk260 (`XUMA_HW_RT_BUILDER=0`) running.
* **Pass B.** vk258's crash is the title's 30 s stall watchdog during a burst of direct-mode
  pipeline compiles (`pass-b.md`). The fix is cheaper direct-mode programs; compile cost is now
  measured by `vk-xlcost` (`compile_ms`).
* **RT refit.** Audit F9 fixed (474c17c2): a refit never changes a copy. Its GPU test is to run
  on an idle GPU.

**2026-12-08 (morning, latest): pipeline compilation and G2.** This entry comes before the
pass B one below, which stays as it was.
* **Pipeline compilation** ([pipeline-compile.md](pipeline-compile.md)). 85,845 graphics
  pipelines were 12,336 shader tuples: the rasterizer, depth-stencil and blend descriptions
  multiplied the driver compiles.
  * Now set per draw (EDS3, `pipestate::FixedDyn`, 0d23c0cd), and the bake makes each form once
    (`pipejob::form_key`, a0a659c7).
  * vk254 (discovery) was clean to the boat with the same picture. Driver compiles took 658 s
    instead of 20-27 min, and a full translation 584 s.
  * vk255: STRICT, on an empty vkback pipeline cache and an empty AMD VkCache (both kept aside as
    `*-aside-2026-12-08`), to measure a first launch's compiles.
  * Next: graphics pipeline libraries (step 2).
* **G2.** Still 23 of 407 loops.
  * Skipped-lane facts were built and removed (no gain).
  * The remaining bvh32 refusals are the walk's spilled scalar state (writelane lanes) read
    again after the walk. Next: bvh32 state roles with their exit constants
    ([g2-ray-queries.md](g2-ray-queries.md)).
* **Pass B direct mode.** vk252 and vk253 were stopped in their bakes. To run again on the new
  pipelines, with the descriptor-decode cache (2163ec0c).
* **Known.** `memory_contracts::e2_rt_heaps...` fails while a game holds 22 GB: rerun it on an
  idle machine.
  Pre-existing: `Kind::Pipeline` replacing an object removes its built pipeline without
  destroying it.

**2026-12-08 (pass B, latest): items 1, 2 and 4 built on `xuma/pass-b2` (worktree wt-passb2, not
merged, not run in the game); item 3 waits for the Ghidra audit; the slot pipeline is not
deleted.** Details, acceptance table and runs: [pass-b.md](pass-b.md) "Second branch",
"Acceptance", "Runs to make after the second branch". This entry replaces the one below it.
* **Item 2 built**: raw and structured buffer views are read and written by address from their
  slot's record, whatever the record's kind (view-table entry through the host's tables, constant
  buffer view inline, placed view through its shape's row), byte exact, bounded as the host's
  descriptor bounds them. Host: a size per entry, a row per shape, no exact copy for these views,
  no slot write under the skip. PE: those slots are not sent, nor their end as nulls.
* **Found on the way**: the Vulkan host's raw load at an address not on 4 bytes reads the dword
  that holds the byte. Item 1's first form read unaligned constant buffer views two bytes off;
  fixed (`exact_dwords`), with a GPU test.
* **Item 4 built**: the budget evicts a copy shown only by view-table entries unmarked for 120
  presents (a first value, no run behind it); **a texel read of an evicted entry is a rule-32
  error** and the entry is written again. Depth twins: the depth texture is brought up to date
  before the first op that does not use the twin (no shader-view read event any more).
  Write-backs act on unordered slots as before. The PE sends a call's reads only where the
  renderer acts (unordered views, typed buffers, structures, placed textures), every read under
  `VKB_STRICT` or `XUMA_C9_EVIDENCE=1` (the C9.4 check).
* **Not done**: item 3 (placed textures and typed placed buffers stay on the slot path: what the
  audit must tell is listed in pass-b.md), the deletions (the slot pipeline is the only path a
  run has validated: its removal is one change after the runs and item 3), GPU tests of atomics
  and byte accesses by address, of the twins' new rule and of the PE's filters.
* **Acceptance**: none of the audit's C1 criteria is measured; "0 slot reads" holds by
  construction for entries, constants and raw or structured buffers only.
* Suites on the branch's last code commit, with vulkan/xmem-windows 7b2e565b merged
  (CARGO_BUILD_JOBS=4, no game run): xuma-vkshader 373 passed, vkback 264 with policy,
  `memory_contracts` and the new `direct_contracts` on the RX 7800 XT, umem 160, frame 19,
  xuma-gpu-vk `--features vklive --lib` 148, xuma-hle 175; 0 failed.
* Offline (private `translate-dir`, the store's 25,889 containers, `XUMA_HW_RT=1`): 25,694
  translated and 195 refused without direct mode; the same with `XUMA_DIRECT_DESC=1`, identical
  failure lists. Item 2 changes no translation without direct mode (all 25,694 byte-identical
  before and after it). **The first whole-store direct translation of item 2 refused 490
  programs more** (the title window's handle of a buffer access leaked into the next image
  instruction): found by this check, fixed (061e71af), no test of that order of instructions
  besides it. Driver compiles (private `vk-xlcost`, RX 7800 XT): 150 of 150
  direct compute translations compile.
* **GPU cost of the direct form, static, not time** (the same 150 programs, driver code, direct
  against slot path): buffer descriptor loads 12,873 -> 1,897; by-address loads and stores 2,932
  -> 149,270 with the first form, about a fifth fewer with the branchless byte-exact load (42
  programs measured again: 47,471 -> 37,242 against 746); VGPRs +34 %; SGPRs +4 %, the programs
  at the 100-SGPR mark unchanged (46). Much of it is code that does not run (the past-the-window
  count's branch at every access, gone with `XUMA_LOWER`'s NO_DIAG; a store's second form), and
  the record and table reads are made again at every access of a descriptor. **The audit's GPU
  budget has no room for it if it runs**: the first direct run must compare GPU time (title
  compute and draws) with the slot path before anything else is concluded, and sharing a
  descriptor's record and table reads between its accesses is the first thing to do if it costs.

**2026-12-08 (later): pass B, second branch (`xuma/pass-b2`, worktree wt-passb2, not merged, not
run in the game).** Details: [pass-b.md](pass-b.md) "Second branch" and "Runs to make after the
second branch".
* **Item 1 done**: constant buffer views named whole in their record are read by address, bounded
  by the record's size, in every access path (scalar from a table, scalar from a picked view,
  per-lane arrays; any descriptor source). vkshader `lower.rs` `constant_dwords`,
  `source_record`, `title_slot`. Test on the Vulkan test host with records in title memory.
* **Item 4, part**: the use bit per entry is the material tracker's mark, now emitted with direct
  descriptors (`shader::use_marks`) and taken once per present (vkback `entryuse.rs`; line "pass
  B use marks" every 300 presents). **The budget does not act on it**: a mark is after the fact,
  so an image evicted as idle and used again is read null for at least a frame, which the slot
  path never shows. To decide on the run's counts ("read with a null descriptor", "unmarked for
  120 presents"). Depth twins and write-backs are not re-keyed (they need the store reflection
  at the call; with the skip they still run on the in-list reads).
* **Item 2 not built** (placed buffers by address): designed against the code in pass-b.md (one
  by-address form through `root_memory` for every raw or structured buffer access, sizes by
  host index and a shape table in t255, typed views kept on descriptors). It changes every
  buffer access form at once and needs the test host to carry sizes and shapes first.
* **So the audit's acceptance is still out of reach**: the host still writes constant and placed
  slots (the PE-side filter comes with item 2); what the next direct runs can show is the
  picture, the rule-32 inventory, the device loss or its report, and the use counts.
* vk244's crash in `vkQueueSubmit` (the pass-b merge was in that build): nothing in those commits
  hands a submission a command buffer, a semaphore or an object; with direct mode and
  `XUMA_C9_EVIDENCE` off the completion hook returns at once, the entry retries and slot changes
  are direct mode's. C3 changes when the reserve's search runs, not what it evicts; if a change
  of the sets were missed the eviction would move to the reclaimer at the limit (the memory
  line's "at the limit N times", "reserve searches at presents N, left out M"), and an arena
  piece count out of step says "arena: a piece given back to a block that counts none taken"
  (rule 32c). Both are in the run's log if they happened.
* Offline, before the merge of G1 (private `translate-dir`, the store's 25,889 containers,
  `XUMA_HW_RT=1`): without direct mode 25,694 translated, 195 refused, and **every one of the
  25,694 translations is byte-identical to the merged first branch's** (the two commits change
  nothing without `XUMA_DIRECT_DESC=1`); with it 25,694 translated, the same 195 refused. Driver
  compiles (private `vk-xlcost`, a copy of the probe): 60 direct compute translations compile on
  the RX 7800 XT; the tool then dies (segmentation fault) at the same program on the direct and
  on the classic translations alike: not followed up, not direct mode's.
* After the merges of vulkan/xmem-windows (G1 942f9ab9, G2 9de58f8b), same tool and store: 25,694
  translated and 195 refused without direct mode, the same with it, identical failure lists (the
  translations themselves are G1's and G2's from here: not compared byte for byte any more).
* Suites before the merge: xuma-vkshader 371 passed, vkback 261 (policy and `memory_contracts`
  on the RX 7800 XT included), umem 160, frame 19, xuma-gpu-vk `--features vklive --lib` 147,
  xuma-hle 175; 0 failed. After the merges of vulkan/xmem-windows
  (G1 942f9ab9, G2 9de58f8b): the same counts, 0 failed.
**2026-12-08 04:20 (latest): where things stand.**
* **Validated in STRICT (vk250).** The merged tree (6c67e166 + later G2 commits; pass B
  items 1, 2 and 4 on the default slot path; G1; G2 steps 1-4) runs clean to the boat in STRICT:
  0 rule-32, about 9.5 fps median, 105 ms a frame, 84 ms on the GPU (vk242 had 8.6 fps, 116/92 ms).
  It is still CPU-bound: about 105 ms preparing, mostly the slot path.
* **G2.**
  - 23 of 407 loops are lifted with proofs (CONTRACTS C10 has no unproven row).
  - Step 3 (position fetch) is built; no lifted loop uses it yet.
  - Step 4: path sensitivity, whole-dword loads, triangle-type tests, candidate pointers.
  - Next refusals: "candidate flags or old destination" really read (8 programs), walk lane bits
    not implied (2), committed pointer uses beyond the status (4), unrecognised live-outs.
  - Details: g2-ray-queries.md.
* **XUMA_RT_PARITY.** vk251 (diagnostic, its own bake) is running: the first in-game parity.
* **Pass B (not closed).**
  - Fable's items 1, 2 and 4 are merged behind XUMA_DIRECT_DESC/SKIP.
  - Item 3: the Ghidra audit is done (pass-b.md, "Item 3"): buffer views live in kept tables
    rewritten per update with four versions, textures are kept per texture object and rewritten
    at streaming changes. The design key is written; nothing is built yet.
  - Next for B: a direct-mode discovery run (own bake), then item 3 and the deletions.
  - Risk: about 50x more by-address operations in direct mode.
* **Open, deferred.** XUMA_C9_EVIDENCE=1 makes runs crash: device lost at 0x1ffffffff000, or
  amdvlk64+0x1a7308 in vkQueueSubmit, at about 92-100 s (vk244-247, also vk194-198). It is not
  needed by the default path. Clue: a null base address less 4 KiB (runs/2026-12-08-common.md).
* **Fable finished.** The lead's instruction: continue alone from here.

**2026-12-08: G2 step 1, every substituted value of the ray-query lift proven
(CONTRACTS.md C10), and XUMA_RT_PARITY built (step 2), not yet run in the game.** Lead's order
(PLAN.md "G2: hardware ray queries, order of work"): soundness, parity, real triangle vertices,
path-sensitive analysis, full conversion, builder removal. External review:
g2-external-review.md.
* `observable_past` (rayquery.rs): a forward dependence closure with the lifted program's
  shape (the walk replaced, its callback kept, the other walks' inputs, replaced sites, whole
  VGPR overwrites as `Lower::write_placed` lowers them). `DeadZero` only with it (the scratch and
  implicit-old-destination rules are removed); the committed node pointer is `hit ? start ^ 1 :
  start` (was `hit ? 8 : 0`) with its uses proven to be equality tests against `start` and the
  replaced attribute loads; the callback's candidate pointers, flags, `1 / denom` (sign only),
  committed pointers so far and old destinations proven likewise; `expand_ptr_vals` follows
  explicit copies only (dakisback2 5485daf).
* Later the same day: the remaining unproven substitutions are gone. The triangle-id word,
  the quantisation header and the synthetic triangle vertices are removed: a loop that reads
  them is not lifted until step 3's real vertices. The walks' set-up before them runs as the
  title wrote it. Loads the lift drops are proven unread. The pre-callback lane bits are given
  only where the callback's reach implies them (`Bools::forced`). The opcode-name rule is
  removed. CONTRACTS.md C10 has no "to prove" row left.
* Then G2 step 3: real triangle vertices by position fetch. The vertex roles are proven
  exhaustively against gpurt's node format spec. The quantisation header is proven to decide
  only code that does not run. dxil-probe was rebuilt with dxil-spirv's NVAPI option, so the next
  run re-bakes everything. umem and vkback enable VK_KHR_ray_tracing_position_fetch, with
  ALLOW_DATA_ACCESS on bottom levels. The test checks DXIL validity, the SPIR-V position fetch and
  the pipeline on the RX 7800 XT. No lifted loop uses it yet: those programs wait on step 4.
* G2 step 4, first wave: the dependence closure is path-sensitive (lane conditions per value).
  Whole-dword loads overwrite their register. Hit pointers have a triangle type and their type
  tests are cut. Result: 22 of 407 loops lifted. Next: committed-attribute rules, then walks fed
  by walks. Details: g2-ray-queries.md.
* Fable's pass B (xuma/pass-b2, 42da2396): items 1, 2 and 4 are built behind
  XUMA_DIRECT_DESC/SKIP (off by default), with classic translations byte-identical. Item 3
  waits on my Ghidra audit: Fable's 4 questions are in its report, in pass-b.md. The slot
  pipeline is not deleted. No acceptance criterion is measured. Risk: about 50x more by-address
  operations in direct mode, so sharing descriptor reads may come first. B is NOT closed. The
  merge is only for the common runs' measurements.
* Coverage after the proofs (store, 64 programs with walks, Vulkan host settings): 10 of 407
  loops lifted (4 programs fully, 6 partly); it was 362 before (unproven); the drop is accepted
  by the lead until the path-sensitive analysis (step 4). Details: g2-ray-queries.md.
* XUMA_RT_PARITY=1 (translation switch, in the fingerprint): every loop the lift would replace
  keeps its walk; its query is traced at the exit from inputs read at the end of the entry block
  and compared (hit status, T, barycentrics, front face; attribute loads against the query's,
  ties told apart by an equal T; synthetic words counted apart; console overflow; no host
  structure). Counters per (program, loop) in the diagnostic buffer (`RT_PARITY_AT`), reported
  every 150 presents (vkback flatviews.rs `rt_parity_report`; a functional divergence is a
  rule-32 error once per loop). Candidate callbacks covered (lowered again for the query on
  fresh blocks). Not covered: exits shared with other code, several entries (named at
  translation, XUMA_HW_RT_WHY=1). All 10 lifted loops of the store are covered; every parity
  translation validates (dxil.dll). Suites: vkshader 369, vkback 209 + integration, 0 failed.
* Fable: pass B continues to its full closure on xuma/pass-b2 (lead 2026-12-08); audit before
  the merge, then the common bake (B, G1, G2) with performance runs kept apart from RT
  diagnostic (parity) runs.

**2026-12-07 night (latest): G1 done offline** (g1-legacy-multiply.md): the console's legacy
multiply and multiply-add are the hardware's own instruction (`rdna::DX9_MUL`, the idiom AMD's
compiler recognises; the factors' abs/neg on the sign bit so every modifier combination is one
VOP3 instruction, bit-exact, probe `vk-idiomprobe`); -17.9 % driver instructions on the 44
heaviest compute programs (time-weighted -16.0 %). In-game measure with pass B and G2, one bake.
Next: G2 (the 35 software traversal loops of 10 programs: 27 a lane mask the walk made read after
it, 8 an unrecognised live-out; then the title's builder), coordinated with Fable's pass B
(lower.rs).

**2026-12-08: pass B prerequisites, direct mode's audit, and the reserve scan (branch
`xuma/pass-b`, worktree wt-passb, not merged, not run in the game).** From
performance-architecture-audit.md (branch xuma/performance-audit) C1 and C3. Details, file:line
and the runs to make: [pass-b.md](pass-b.md) "Prerequisites and audit (2026-12-08)".
* **C9.4 check for records the shaders read** (vkback `slotstable.rs`, CONTRACTS.md C9): the
  slots each list call read through a table are read again from title memory when their
  submission completes, before the title can learn of it. Direct mode: a changed record, a slot
  read with two records in one submission and a stale entry generation are rule-32 errors. Slot
  path: the same counts as evidence with `XUMA_C9_EVIDENCE=1` (no bake needed: the first run to
  make). Open for the lead: C9.4 says the call's words are the console's content; the console's
  GPU reads the heap at execution, so the window that matters may start at the Execute.
* **Direct mode audited for the old device loss** (vk110-vk127): no path found that hands the
  GPU an address or index outside its buffers; the loss is **not explained**. Eight defects that
  show a wrong or missing view are fixed: the last entry sat on the heap's null slot; a constant
  buffer view's address bits above 40 were dropped; the record was read inside the slot for a
  load of a descriptor's second half; per-lane descriptors kept the title slot; an entry written
  again was read as title memory and dropped (null for the run); the slot cache's flat range
  went to the entries' virtual range; with the skip the view-address words came from the title
  slot's old address; with the skip a title slot given to an entry kept its old image "shown".
  The loss report now names the open programs by container hash and the serials.
* **C3**: the budget reserve's search (every image no slot names, every arena piece, up to four
  times a present with the card at its limit) runs only when a copy may have become evictable
  since a search that took all there was (`residency.rs` `ReserveStamp`; the arena counts its
  blocks' pieces). The search and what it evicts are unchanged; the reclaimer at the limit
  always searches. To measure: the memory line's "reserve searches at presents N, left out M"
  and `present: pipelines` against vk230.
* **Not done in pass B** (pass-b.md "Step 2, state after this branch"): constant buffer views
  by address in every path, placed buffers by address (GPU shape table), placed textures as
  entries with a release rule, the slot-read hooks re-keyed by image, then the deletions. The
  audit's acceptance (0 slot reads for directly read kinds, under 5 ms) needs them. Direct mode
  stays off by default.
* **Translator changed** (direct mode only; translations without `XUMA_DIRECT_DESC=1` are the
  same code paths): the first run after the merge re-translates. The three commits before it
  (check, host fixes, C3) change no translation.
* Offline (a private build of `translate-dir`, the store's 25,889 containers, `XUMA_HW_RT=1`, four
  threads): without direct mode 25,694 translated, 195 refused (663 s); with `XUMA_DIRECT_DESC=1`
  25,694 translated, the same 195 refused (the two failure lists are identical; 631 s). No driver
  compile of the direct translations was made.
* Suites on the branch's last code commit (CARGO_BUILD_JOBS=4, no game run on the machine): umem
  160 passed, vkback 259 (policy and `memory_contracts` on the RX 7800 XT included), xuma-vkshader
  369, frame 19, xuma-gpu-vk `--features vklive --lib` 147, xuma-hle 175; 0 failed. The four
  code commits were not built one by one, only the last tree.
* Tests added: vkback `slotstable` (6), `direct` (1), arena piece counts, signatures,
  memory_contracts `c3_the_reserve_searches_only_when_a_copy_may_have_become_evictable`;
  vkshader `direct_lanes_read_their_own_record_and_keep_a_slot_that_holds_none` and the direct
  arm of `a_tables_raw_buffer_is_read_at_its_raw_twin` (the record read runs on the RX 7800 XT,
  uniform and per lane). No test drives the renderer's live loop in direct mode (the switch is
  read once per process): to add with a rig of its own.

**2026-12-07 night (latest): merged C8 steps 3/5/6 + RT F5/F11/F12/F7 (Fable, branch
xuma/closure-c8-rt; reviewed against the target architecture: the ledger's page owns the sync
marks, one pre-write entry, mappings are not writes; gaps declared in CONTRACTS.md C8) and the
shader store's canonical state blobs (31345de7: 1,225,501 recorded pipelines were 88,579 once the
blobs' uninitialised padding is zeroed; `vk-store canon` to run on the store before the next
bake).** Next: suites on the merged tree, `vk-store canon`, a non-STRICT run (F12 may fire), then
STRICT; then pass B in direct mode (vk238 was stopped in its bake: 14x too many pipelines).
Intermittent to look at: umem `t9_concurrent_reader_during_a_transition` failed once under load
("reads of a stable neighbour faulted"), passed on every rerun.

**2026-12-07 evening (latest): STRICT validated on 35a60f2e** (vk235, vk236, vk237: three
consecutive whole STRICT runs, ~790 s of play each, boat driven, 0 rule-32, 0 invariant; the lead:
fidelity particularly good, no flicker). E3 S7 done; C8 step 7's STRICT part done. In progress
(Fable, branch xuma/closure-c8-rt, worktree wt-closure): C8 steps 3/5/6 (sync keyed by the
ledger's page, one pre-write entry, mapping events not writes) and RT F5/F11/F12/F7; its merge
needs a new STRICT run. Next after it: pass B (direct descriptors), per
performance-architecture-audit.md (branch xuma/performance-audit).

**2026-12-07 night: C8 steps 3, 5, 6 and RT audit F5, F11, F12, F7 (part) (branch
`xuma/closure-c8-rt`, not merged, not run in the game).** PLAN.md "C8 CPU-store coherence"
(checklist), CONTRACTS.md C8.8-C8.10, rt-architecture-audit.md section 5.
* **Step 3, the mark is the page's.** Audit: the PE side decided a synchronisation from three
  bit sets by the virtual block of the texture's own address and looked other views up in its
  section book; the renderer answered through the writer's address only
  (`umem::derived::over`), so a synchronisation asked through another view wrote nothing back.
  Now: `umem::pagesync` (marks in the ledger with the page: written by owner token, early by
  position; gone with the page); the renderer marks the pages of its position
  (`umem::derived::sync_written`, again at each registration of the copy: a GPU-written copy is
  watched before its memory is mapped) and resolves a synchronisation by page
  (`over_pages_at_position`); the `SYNC` event names page numbers and byte spans.
* **Step 5, one pre-write entry** (xuma-gpu-vk `watch/prewrite.rs`): `title_write` (kernel or
  copy), `title_write_pages`, `TitleWrite::published`, `store` for the fault handler. Found on the
  way: `live_reopen` and `came_back` opened blocks with no synchronisation; `write_title` (the
  queue's timestamps and fence values) reported no bytes; a copy synchronised for a kernel or
  DirectStorage write stayed open to the CPU with nothing to close it (refilled at every
  Execute until a store by page came); the notice after the bytes opened the guards again
  (stores until the next batch were not synchronised); a view opened for our own write through
  an alias was dropped from the guards' books and stayed writable; a new block the kernel was
  writing when its guard was asked was never guarded afterwards. Removed: `writing`,
  `about_to_write`, `kernel_writing`, `title_memory_written`, `XUMA_PAGE_WRITES`,
  `XUMA_STREAM_NOTICE`, the `SYNC` guard-request flag, DirectStorage's own report in `work`.
* **Step 6, a mapping is not a write.** A view mapped over a guarded page is covered at once
  (`live::views_mapped`, the ledger's views); an uncovered view is watched by its bytes instead
  of told as written at every batch; our own writes under way are left out of the fingerprints
  by page (`OWN_WRITES`), whichever came first.
* **RT.** F5: an exact title-side write over a structure's footprint ends it. F11: a rebuild with
  another footprint registers again. F12: the prep counts what it alters, on the GPU; rule 32
  "hardware RT: build inputs altered by the prep". F7: two GPU tests on `hwrt_build` with no game
  (builds, instance resolution, ends, altered inputs); no ray is traced by a test yet.
* **What a run must show** (non-STRICT first: the F12 error and the stricter notes may be met).
  1. C8 errors stay 0 ("CPU stores reported by page over GPU-written copies ... not applied"),
     and their origins line shows no `uncovered` (0x40) or `unwatched` (0x400) origin on a
     conflict; `synchronisations before a CPU store` > 0 with "could not be" 0.
  2. `synchronisation before a CPU store refused` (PE log) stays 0: a refusal is a write that
     could not be ordered.
  3. "copies open to CPU stores now" returns to 0 between streaming bursts (before, copies opened
     for kernel/DirectStorage writes never closed); texture refills by cause: "open to CPU
     stores" falls.
  4. No "cpu sync: the publication of a write the renderer was never asked to synchronise" and no
     "cpu sync: a SYNC event whose payload is not a request".
  5. Frame time and the guards' cost: every view of a guarded page is covered now, however many
     (the 64-view cut of the section book is gone for vkback's guards): `LIVE_ALIASES`, the lock
     report's guards lines and CPU prep P50/P95 against vk235.
  6. RT: `hardware RT:` line: "ended by an exact title write" (expected small: streamed structures
     replaced), "registered again over another footprint", "inputs altered by the prep [..]";
     unresolved instances stay 0. If "inputs altered" is not 0: which counter, and Ghidra on the
     console builder for that input class before any change (audit F12).
  7. The descriptor-heap trackers (`track`) still see writes of ours: no stale descriptor after
     streaming (the after-bytes notice clears their clean bits and no longer opens the blocks).
* Suites (CARGO_BUILD_JOBS=4, game runs going on on the machine): vkback 248 passed (policy and
  `memory_contracts` on the RX 7800 XT included), xuma-gpu-vk `--features vklive --lib` 147,
  xuma-hle 175, umem 159. umem's `t9_concurrent_reader_during_a_transition` (a reader beside
  remaps: mapping code this branch does not touch) failed once in the first whole run ("reads of
  a stable neighbour faulted") and passed in the two whole runs and three single runs after it:
  intermittent under load, not investigated.
* Not done: a GPU test that traces a ray (the rig makes no query program); `Unwatched` notes
  told for want of a fingerprint (`UNKNOWN`) are still told; the two error texts of
  c8-store-audit.md 7.6.

**2026-12-07 evening: the publication of a mapping (branch `xuma/ledger-publication`, not merged,
not run in the game).** Audit and fix of vk233's cause:
[ledger-publication-audit.md](ledger-publication-audit.md).
* Cause: the title's pool pages were recorded in the ledger by xmem after umem's call returned
  (and taken out after umem's unview). A test at umem's publication step shows the three windows
  on 2b40eb44: the book maps a page the ledger does not show (vk233), the ledger names the old
  page under a new one in the book (a view replaced), the ledger shows a page the book no longer
  maps (unmap); and a fourth for the kept parts of a split view (out of the book, then in again).
* Fix: umem publishes what an address shows in the ledger in the critical section that changes its
  book (`publish.rs`; the pool is declared the title's pages); xmem records the extents over
  published pages; in process a split unviews the cut alone; `make_linear_in_place` asks one
  question (`Memory::in_place`: registry, state and ledger locks together). `unknown_over`
  (2b40eb44's check in the consumer) is removed: with the guarantee it could only hide its breach.
* Also found: the in-process bridge ignored `OP_UNVIEW`'s failed-remap flag (it unviewed);
  `change` took GPU-only unmaps for done before their batch ran.
* Suites green (umem, vkback with policy, xuma-hle). To do: merge, a non-STRICT run (the lock
  report's `held pool_view`, rule-32 counts), then STRICT.

**2026-12-07 afternoon, after vk231 (latest): RT step 2, residency, STRICT.**
* vk231 (2bcbb224): rule-32 0 over a whole non-STRICT run; vk232 = first STRICT run (no build
  change). Lead: zero rule-32 is not the closure; every guarantee must be shown.
* RT audit step 2 written (not yet built or run): `umem::derived::other_addresses_at_position`
  (an object named by every address that shows all its pages in order at the owner's position;
  test), `views_epoch` (the instance table is made again when a bottom level or the views at the
  position change), instance table rows at every such address (counted: "instance rows at other
  views"; two structures at one address = rule-32). Deleted (audit 4.6, counters 0 in vk231):
  A2 suspension/revalidation, `built_pages`, `shown_pages`, P2-H `hwrt_relocate`.
* Top levels bound before any build (vk226 42, vk230 46, vk231 42): vk234's diagnostic shows
  they are **one** top level (console 0xd5d3ef800), bound from bind 24 to bind 720 (40 binds),
  its console bytes all zero at the binds (never built), first built at bind 720 at the same
  address. Not missing bottom levels: a top level the title queries before its first build. Our
  answer is the empty top level (no hit). **Shown legitimate on the console's semantics** (ISA of a
  ray-query program, saved shader 0873f80dd84a3c5c, offsets 0x684-0x8a0): the program reads the
  root node pointer at [structure + 48] (0 in an all-zero structure); its loop treats a node <= 0
  as "no node" (`v_cmpx_gt_i32 1, node`) and pops its LDS stack, whose first entry is the -1
  sentinel written before the loop; an empty stack at the top level sets the state to 0 and the
  loop ends with no committed hit. The lifter only lifts loops with this shape (rayquery.rs: the
  pre-loop root load at +48 feeding the node PHI, its other uses compares against 0), so every
  lifted query gives "no hit" on an unbuilt (zero) structure, as the empty top level does.
* Residency: vk231's 2.9 GB of copies evicted at the limit for +141 MiB of RT residency had a
  structural cause: for any arena piece the reclaimer evicted at least half a block (128 MiB) of
  least recently used copies scattered over the blocks (room not contiguous: 19 reclaims in one
  burst). Now `Arena::cheapest_room`/`cheapest_window`: the idle copies of the cheapest
  contiguous window that makes the piece's range, exactly them (test); whole blocks only when a
  new block is needed. Budget unchanged.

**2026-12-07 afternoon (latest): interface layouts, test suites, RT footprint.**
* Interface versions in one process (lead: prove no wrong method resolution in production). The
  list and queue tables differ by layout (`ID3D12Device11` titles: two more methods, later slots).
  Evidence and invariant (gpu-vk `device.rs` `Layout`):
  - a table is chosen when its object is made and never changes (`Object::new(&table)`);
  - lists and queues are made only by device methods, and the device pointer comes only from its
    creation, so the layout is known before any list or queue exists; making one without it is
    refused (rule-32);
  - the first creation fixes the layout for the process (`fix_layout`, compare-exchange); a later
    creation at the other level is refused (rule-32, `E_NOINTERFACE`), never followed; queries at
    any level never change it;
  - the title creates its device once per run (vk226, vk228, vk230: one "D3D12.X device" line,
    version 0x20004), and one executable calls through one set of headers.
  Before: a process-wide flag set by any creation at the newer level, so a second creation could
  have given objects of one interface two tables. Tests: `the_first_creation_fixes_one_layout_per_process`
  (each order, other levels, queries); list and queue tests create the title's device first and
  check the newer slots unconditionally (no more test outcome depending on test order).
* Mechanical splits (size rule 1500): vkback retire/setup/hwrt ident/live release/execworker
  indirect, gpu-vk watch guard, umem create/extents.
* umem `sparse_mode`/`sparse_probe` rewritten for the Windows title window (8 sparse buffers of
  16 GiB; the driver chooses addresses above 2^48): same invariants (address = base + offset, one
  buffer per window, aliasing seen by the CPU).
* RT footprint: rehydrated structures are packed at the call (0x81020006) or unpacked
  (0x80020006); both read now (vk230: the packed form was missed, 0 matches).

**2026-12-07 late morning (latest): C8 at 0 in vk226** (PLAN.md "C8 CPU-store coherence":
result, causes, what is left). RT audit delivered (docs/xuma/rt-architecture-audit.md: identity by
the structure's exact footprint at the build's position; awaiting the lead's review before any RT
change). STRICT validation needs the RT class (16 a run) closed.

**2026-12-07: C8 coherence redesign under way** (PLAN.md "C8 CPU-store coherence":
checklist, invariants, evidence; audit c8-store-audit.md). Step 1 (origin masks) and step 2's fix
(no sync in `writing()`) are in the tree; the RT token attempt was reverted (vk217 device lost).

**2026-12-07 morning: E3 S0-S6 done; overruns 0 since vk211** (closure.md "E3 steps").
* S2 (tables and run ring in host memory, no GPU cost), S3 (arena classes as a preference), S5
  (in-place linear shapes), S6 (pass A v1 homes, devheap, pins, GTT spill deleted), DS-0 by page.
* S7 (STRICT) blocked by two rule-32 classes, 16 a run each, both analysed in closure.md:
  C8 stores not synchronised: early PE marks (eeb23090) and kernel-write sync (0058feec) changed
  nothing; line stopped after three attempts, next approach = name the writer in the report.
  RT bottom levels whose pages the title replaces: raw-copy relocation refuted (vk213); tokens in
  the structures' console bytes (4646e1e0) measured by vk217.
* Runs now use `timeout` around watch.sh and builds (a test of mine hung ~3.5 h unwatched).
* Perf (vk215): GPU ms/frame P50 ~81, CPU prep P50 ~85; texture refreshes 267k / 15 GB a run.

**2026-12-07 night: E3 under way** (closure.md "E3 steps, state").
* S0 census (vk207): the overruns are 64 MiB RT heap blocks against an arena cut into holes of at
  most 52-58 MiB while ~2 GB is free: fragmentation, not capacity.
* S1 (`vk-linprobe`): LINEAR images match the console's linear layout byte for byte with levels,
  layers and 3D; BC and depth cannot be linear here (CONTRACTS.md C1).
* S3 (586fcacd): arena blocks by class; vk208 is its non-STRICT inventory. Next: S2.

**2026-12-07: closure in progress; roadmap in PLAN.md "Roadmap after the closure".**
* Work list: docs/xuma/closure.md (groups A-E, E3, DS; decisions). Done and tested: groups A (loud),
  B (loud), C2/C3/C4 (exact homes), C9-10 serial slot scopes (serial recording by default), D2 owner
  check, E2 (RT heaps from arena pieces), A2 suspend/restore, DS-0, DS-1, DS-2 (order by physical
  footprint, leases, no timed waits). Written, tests pending compile: DS-3 (marks, error record),
  DS-4 (cancel, Query), depth-twin index counter.
* E3: pass-a-reassessment.md (Fable) approved with S0..S7; S6 deletes the old VRAM homes; S2/S3
  resolve the deficit (fragmentation and avoidable VRAM allocations, not texture copies).
* Runs: vk199-vk205 reached the boat without the 77-98 s crash (only XUMA_C9_EVIDENCE runs crashed);
  vk200: the lead saw no shadow flicker and whole faces. Open: RT relocation by copy (pass E), the
  bridge loading late, capacity overruns (E3).

**2026-12-06 evening (latest): GPU -> GPU coherence audit FAIL; C9 adopted** (gpu-coherence-audit.md,
CONTRACTS.md C9, remediation.md "C9", ARCHITECTURE.md section 10).
* In-place paths sound; gaps at derived copies, descriptors, clamped indirect records, RT structures
  placed by convenience, not by dependency (P1-A..P1-E, A1/P1-K, P2-F..P2-I). Closing gate item 8:
  the redesign is not closed until C9 is implemented and checked. Next: C9-0 evidence counters,
  C9-1 console descriptor semantics (Ghidra), then the queue-order module.
* vk191-vk193: headless characters and RT/shadow flicker predate P1-10 and BVH_MISS (vk193: slot
  store reverted, both present). BVH_MISS is no RT OFF profile: dev runs use `XUMA_HW_RT=1` until a
  real RT OFF exists (the title makes its builder unconditionally; its RT switch not found yet).
* P1-11 at-limit test: the overrun came from the arena's block made ahead at the limit (thread
  vkback-arena), not the reclaimer: `budget::allocate_memory_within` (a prediction never passes a
  limit), branch xuma/step4-slots-budget, under test.

**2026-12-06 afternoon (latest): remediation after the audit's FAIL** (docs/xuma/remediation.md).
* Done: step 0 (ledger divergence and host failures rule-32, periodic C0 check), 1a (the title's views
  are the ledger's extents, xmem's table deleted), 1b for unmap (host first, ledger after), 2 (in-flight
  tracking always on, conflicts rule-32: 0 in vk175), 3 (one write path, Fable: P1-1..P1-5 except 5a;
  CPU stores into GPU-written copies synchronised on the store side), P1-8, P1-9.
* Open regression of step 3 (lead: stutter at scene cuts, low-poly meshes): the 8x refill volume was one
  4K target refilled at each GPU write of its memory (fixed, vk180); the cut stutter follows the
  slot-read cost at Execute (vk172 53 s, vk180 77 s per first 92 windows); vk181 (pre-step-3 baseline,
  worktree wt-base, branch xuma/baseline-pre-step3) and vk182 (current, in-flight cost timed) measure
  it. DirectStorage latency is unchanged: low-poly is not DS starvation (cause open).
* G: fixed object 0x55d662001 (relocation interpreter FUN_144e95680; vk169 executed an unrelocated
  handle); E1 runs did not crash; address notes now on every fatal report.
* Runs: watch.sh stops 60 s (or N s) after the boat marker; report frame-time P95/P99.

**2026-12-06 midday (latest): independent audit verdict FAIL** (docs/xuma/audit-independent/
report-phase1.md, report-final.md). The earlier line "M0-M5 merged" overstated it: what landed is
the observation half of the redesign (ledger told after xmem/umem decide, transition stream,
derived registry, budget books, CPU-side bind waits, retiring pieces, Present gate); the authority
half is missing: the ledger is not the writer, no Retiring state, leases or stream-ordered
sequencer, inflight off by default, no C0 STRICT checks (owner check, poison binding, ledger vs
OS), budget observed not enforced, tests not on the production pool path. A STRICT-clean run does
not see these. P0: P0-1 (ledger not the authority), P0-3 (CPU stores into GPU-written copies
dropped; 390,165 in vk171). P1: 15 items (report-final.md section 5). Remediation order: report
section 6 (1 ledger as writer with transactions; 2 one position per transition; 3 one write path;
4 enforcement and loudness; 5 tests through the real entry points). Optimisations suspended.
vk171 (STRICT): 25 min, 0 rule-32, 15.4 fps (not an acceptance, see above).

**Early 2026-12-06 (latest):**
* M0-M5 merged. STRICT: vk161 clean 25 min (0 rule-32); vk162 aborted on a CPU-filled copy whose memory
  became umem's (fixed 47414673 + synthetic test); vk163 (non-STRICT) 0 rule-32; vk164 = STRICT check.
* RT leak fixed: structures buried twice were never destroyed (e54778e8; ~1.4 GB VRAM; vk158's device
  loss); tops keep only the bottoms they name (624be17e). Budget enforcement for derived data: open
  architecture item (PLAN.md).
* Water: intermittent, unexplained (water-differential.md; vk163 had water; refill path, VRAM at F and
  H1 alone ruled out). Do not sweep switches; next samples from normal runs.
* GPU time (vk159, boat): title compute 48 %, draws 23 %, sync 17 % (1,600 barriers/frame), copies 6-11 %;
  no dominant program; 14-16 fps. Lowering PoC: 1-8 % fewer instructions (criterion not met).
* Next: vk164 result; then the re-bake group (translation-batch-1, mattrack level 3, lowering switches)
  and the A/B of `XUMA_LOWER=5`; G lead (C6 progress signals, Ghidra on Present depth, mine).

**Night 2026-12-05/06 (latest): memory redesign M0-M5 in progress (priority).**
* Gates T1/T2 passed (AMD driver applies sparse binds ahead of their wait semaphores: umem's bind sender
  meets batch dependencies on the CPU). Primitives kept. Status of T1-T13: memory-tests.md.
* M1: page ledger (umem ledger.rs, C0) owns page numbers and every view; xmem Pages/Shown/arrange
  removed; views refused whole outside reserved space (T10); 487 fixes (placeholder start, protect per
  allocation). Open: protect of a no-access view (error 87).
* M2: bind CPU waits, submit_wait (T4), Retiring pieces (T7), commits reap retired memory, ledger
  transitions with stream positions. Open: CopyPageMappings apply lag, inflight with generations.
* M3: DS order / status uses / short output loud (T8), Present paced at depth 2 (gate fix 4d1db546).
* M4: Fable agent on xuma/m4-derived (derived registry, consumers, heuristics deleted).
* M5: merged (0e2cade5, Opus agent): umem budget.rs, every allocation booked, `budget:` line.
* G at +0x5145304 (vk138/140/145): an unfixed byte-code program (fix-up FUN_145360920 ran before the DS
  bytes or skipped them); E1 (XUMA_E1_PAGES) watches the pages; vk146/147/148 runs carry it.
* Runs: vk147 15.9 fps, 0 rule-32, water, no G. Interfaces: memory-interfaces.md.

**Evening 2026-12-05 (latest): memory redesign M0-M5 is the priority** (lead decision; PLAN.md
section "Memory redesign M0-M5", CONTRACTS.md C0, ARCHITECTURE.md section 8). Study verdict: memory
architecture not sound (memory-architecture-study.md). G is base-rate (vk140 = exact vk135 binary
also crashes); vk141: RT compaction works (3.2 GiB saved, 5.67 GiB), 14.9 fps, no G, no water.
M0 in progress: DS ledger (`XUMA_DS_LEDGER`, 57ba8795) + E3 order check (851d87f4), vk142 measuring;
next: E1, E2, E4, E6 instruments and tests T1-T13 (T1/T2 gate the primitives).



**Afternoon 2026-12-05 (latest):**
* Contracts enforced in code: layout (check_spirv), C1 (GPU-written textures from title memory),
  C4 (view-table reuse at GPU completion), heap RTAS binding (E), RT storage suballocated
  (bufheap: 0 builds dropped in vk132, was 104k). dxil-spirv fork + probe build in
  `runtime/third_party/dxil-spirv`. Run tools in `runtime/scripts/xuma/`.
* Water still absent (vk130-vk132): not C1. The CPU learns water from a GPU height map read back
  (`CS_BatchReadback`); far water drawn as a vertical wall. vk133 measures the read-back pages
  (CPU view vs backing). G open (see night log).
* Next after vk133: water from its data; then pass E loops (35 software loops in 10 programs),
  pass D budget (7.5 GiB of RT structures), B step 2 CPU cost, naming step 1 (remove D3D12 path).

**Lead directive 2026-12-05 (midday): XUMA as one coherent architecture** (PLAN.md, transversal
section): audit -> `ARCHITECTURE.md`, contracts -> `CONTRACTS.md`, integration tests, XUMA naming;
folded into the passes. In progress.

**Late morning 2026-12-05 (latest):**
* Pass E: the vk129 bake crash (amdvlk64 +0x1116e8) was ours: lifted queries whose TLAS comes
  from the descriptor heap made dxil-spirv's bindless AS array (set 0 binding 7), absent from the
  runtime layout (found with spirv-reduce). Those 12 queries now keep the software walk
  (`HEAP_TLAS_BOUND`, pass-e.md open item); 64/64 lifted programs compile on the driver (49 full,
  15 partly). vk-xlcost's device enables ray query with the switch (fc503346). vk130 = bake + first
  in-game HW RT run.
* GPU breadcrumbs (`VKB_BREADCRUMB=1`, f0c29b84): VK_AMD_buffer_marker around every live
  draw/dispatch; at a device loss, the ops started and not finished (pipeline, kind, present). Next
  direct-mode run (pass B device loss) uses it; xuma.exe to rebuild after vk130.

**Morning 2026-12-05:**
* Pass E merged into `vulkan/xmem-windows` (be634605, off by default): 54 of 64 trace programs fully
  lifted, 10 partly, 0 fall back; the 35 software loops walk real structures (hybrid builder: the
  title's XboxBvhBuilder still called). Full store translates with XUMA_HW_RT=1 (195 geometry
  refused, as always). vkshader 354 tests pass. First in-game test: vk129 (bake first).
* Pass B direct mode (`XUMA_DIRECT_DESC=1`, off): renders (vk117) after two fixes (entry indices
  written; constant path tag), but **device loss ~200-350 presents after world entry** in every direct
  run (vk110, vk117-vk127): not the entry descriptors (all null still loses), not pass C, window bound
  added; RGD unusable on this machine. Open; next tool: a GPU breadcrumb of the last op.
* Runs need an idle machine (heavy jobs trip the title's 30 s watchdogs +0x2215c35 / +0x23cf683).

**Night 2026-12-04/05 (read `runs/2026-12-05-night.md`):**
* Pass B step 1 done (off by default, `XUMA_DIRECT_DESC=1`): shaders read the heap slot's record
  and use one host descriptor per view-table entry (virtual index); CONSTANT views by address in the
  scalar constant path. Full store translates (25,694; the same 195 geometry containers fail).
  Validation run vk106. Step 2 (stop per-slot host work) needs the slot-read hooks (texback, depth
  twins, exact copies) driven by use, not by slot reads: pass C design item.
* Pass C fix: images bound in place are dropped when their title address is remapped/freed
  (vk101: 6,126 stale in-place images, none written by the GPU).
* G (intermittent crashes, ~1 in 2 runs; water loss independent of it): refuted GPU reads of unbound
  pages, GPU by-address stores into the CPU heap, in-place image writes, early fences, DS notify
  before write. Crash pages are physical pages just mapped and DirectStorage-filled; the title's
  resource link step (FUN_14546a510) follows/writes pointers from loaded data. Next: bytes linked vs
  file bytes; Ghidra on the loader. Instruments: `XUMA_PAGE_HISTORY`, `XUMA_CRASH_PAGES`,
  `XUMA_PEEK`, store/last-writer marks (`XUMA_PAGE_USAGE` + `VKB_USAGE`), `UMEM_TIMELINE`.
* Crash classes: +0x2215c35 (thread watchdog) and +0x23cf683 (main-loop watchdog) are 30 s STALLS
  (vk92, vk93, vk108), not G. G = garbage/zero pointers in title objects (vk85, 86, 91, 95-105).
* Pass B step 2/3 implemented (`XUMA_DIRECT_SKIP=1`, vkback + PE filter), placed views as table
  entries in direct mode; pass C in-place images invalidated at each Execute from umem unmap events.
  Validation run vk109 (direct mode, step 2 off).
* Pass E host side ported on `vulkan/hwrt` (HEAD 92190c4d, `XUMA_HW_RT=1`, off; see that branch's
  docs/xuma/pass-e.md): HLE XboxBvhBuilder -> list calls, vkback BLAS/TLAS (prep shader: index clamp,
  meshlet/quant24 decode, instance remap), TLAS as root BDA. 50 of 64 trace programs lift (the three
  heaviest included; ISA has image_bvh64_intersect_ray); **14 wave-shared pairs do not lift yet: with
  HW RT on their rays would miss (forbidden): being fixed before any in-game test.** Not ported yet:
  eviction on free, BLAS budget/LRU, compaction.
* Pass E: ~27 ms/frame is the title's software BVH traversal (top shaders); port of the D3D12 HWRT
  (wt-hwrt hwrt.rs + rayquery.rs) to Vulkan is the next big lever (agent attempt stopped; to redo).

**Plan (lead 2026-12-04 night, permanent): `docs/xuma/PLAN.md`, passes A-H.** A closed for now
(off by default, `pass-a.md`); B direct descriptors is next. GPU baseline before B-H:
`docs/xuma/profile-2026-12-04.md` (122/110 ms GPU at world entry, 80 ms compute, 13-16 ms
barriers + descriptor copies, 4K passes = title output stage 0.31 ms, translation x2.2).

Branch `vulkan/xmem-windows` (worktree `Victory/wt-vulkan`, remote `native`). D3D12 branch
`chatgpt/e6-shared-direct` is the frozen historical reference (benchmarks only).

Lead 2026-12-04: priority = this branch; target architecture in `ARCHITECTURE.md` (to write);
Vulkan direct, AMD driver, 8 x 16 GiB windows, by-address shaders, hardware page mapping,
place by use, stable GPU VA, one source of truth, no directory, no Legacy/VKD3D/custom driver.


## 2026-12-10 (main agent): where things stand

- **On main:**
  - No predicted serials (ea59f5d, ddd84ba): lifetime.rs, umem reader_open/reader_seal, with
    tests that fail without it.
  - Texture streaming per batch, by default (830da80; XUMA_TEXSTREAM=0 kept for the picture A/B).
    Slow frames 122.6 -> 67.0 s. vk340 STRICT clean to the boat.
  - Boat about 17.3-18.0 fps, CPU about 51 ms, GPU about 55-56 ms. The GPU bounds the frame.
- **Pass B v2** (branch xuma/pass-b-v2, Fable):
  - Steps A-G built and checked on the card: 0 differ, in rows and in records.
  - Small CPU gain so far: 3.1 M records still go to the slot loop (buffer views, non-views).
  - Not the default: with VKB_SLOT_EXPAND=1 the title crashes far more often (vk310-vk360:
    about 6 crashes in 8 runs, against about 1 in 6 on main).
- **Crash G investigation** (write ring `XUMA_WRING`, branches xuma/pass-b-v2, xuma/wring-cpu,
  xuma/wring-bytes):
  - No write of ours covers the faulting objects: no device copy, fill, update or query; no CPU
    emulated write; no writable object bound there; no slot or root store view near them.
  - Remap order is clean.
  - Two crashes (vk351, vk357) fault on pool pages the title had unbound and rebound about 0.1 s
    apart, 9-15 s earlier, and the objects read zeros.
  - vk360's crash had another shape (a write to 0 in a thread-start routine; registers hold
    unmapped values).
  - The crash note now prints what the CPU reads at each alias (xuma/wring-bytes); the
    next pool-shaped crash will say whether the CPU view of a remapped address differs from the
    pool's home view.
  - Unseen writers left: a shader's own address computations (addresses read from memory),
    storage-image stores, acceleration-structure builds.
- **C8 limit:** a CPU store through an alias over a copy the GPU wrote (vk335, vk344). The
  design that removes it is synchronisation on access (one-write-path.md 4.3), not built.
- **Next levers for 30 fps (GPU):** the translator (Fable after pass B is finished), dispatch
  overlap (barriers 0.21 per op against the title's 0.09), RT traversal.

## Layout
* `greenfield/vk-poc`: the feasibility probe (all PASS, `feasibility.md`).
* `runtime/`: Boxon (GPL-3, CaullenOmdahl/Boxon ff58dcd, VKtory greenfield) imported by
  `git subtree`; build `cd runtime && GLSLC=/c/tools/msys-shaderc/ucrt64/bin/glslc.exe cargo build --release -p xuma`.
  Tools vkback needs at run time, in `%USERPROFILE%\.local\share\xuma\vkback\`: `dxil-probe.exe`
  + `dxil-spirv-c-shared.dll` (dxil-spirv b540c8a, MIT, built with MSVC: scratchpad `build_dxil.bat`),
  `translate-dir.exe`, `rect-gs.exe` (`runtime/greenfield/vkback/translate`, cargo).
* Run: `XUMA_BACKEND=vulkan RUST_LOG=info runtime/target/release/xuma.exe run <game exe> --execute`.
  `XUMA_KEYS=20:Enter,...` scripted keys (Enter = A). `XUMA_TRACE_AT=<hex>` CPU map trace.

## Done
1. umem Windows: 16 GiB windows at 0x2000_0000_0000 (driver: <=16 GiB, <2^48); placeholders from
   the OS's regions; one CPU view per 64 KiB page (no whole-run unmap gap). Commit 7dd8522d.
2. Device fault report on loss (`umem::Memory::fault_report`, VK_EXT_device_fault).
3. Title reaches its loading artwork rendered by vkback (2026-12-04 12:00), with RGD armed.

## Findings
* RTSS (RivaTuner overlay, from MSI Afterburner) hooks vkQueuePresentKHR: with it, device losses
  (fault READ at 0x0) and a driver crash under RGD. **Close RTSS/Afterburner before every run.**
* Grey/black screen earlier = those device losses.

4. Runs vk17/vk18 (2026-12-04 12:00-12:10): Press A passed, loading screen ("Compiling shaders
   4/5") at a steady 30 fps; `vk-store warm` + `bake-pipelines` before each run (19099 shaders,
   155 pipelines; scratchpad `vkrun.sh`).
5. dxil-spirv option `DXIL_SPV_OPTION_WIDE_ROOT_SPACE` (`runtime/third_party/dxil-spirv/xuma.patch`, on b540c8a):
   BDA root descriptors of one register space take a 64-bit byte offset (coordinate 0 = low
   bits, 1 = high bits) for raw loads/stores, atomics and cmpxchg. Builds; not yet used by
   vkshader. It is how by-address accesses become `root + title` with no flat views.

## Findings
* Blocker now: at the world's first frame (frame ~1602, first world pipelines, upload memory
  grows) vkback's host loop stops (no fps line, no device loss); 30 s later the title's main-loop
  watchdog (+0x23cf683, write 0x0) kills it. Same in vk17 and vk18. vk19 dumps every thread's
  stack with cdb during the stall (scratchpad `stalldump.sh`).
* RTSS: telemetry through PresentMon (ETW, no hook) instead; an A/B with RTSS once gameplay is
  stable, to tell whether its hook or our sparse windows are at fault.

6. Precompile (lead 2026-12-04: no compile as the game goes): `xuma precompile <title dir>` and
   every Vulkan `xuma run` first put the whole shader set (shaders.rpf, 25,889 unique containers)
   through console->DXIL, DXIL->SPIR-V and the recorded pipelines, behind the XUMA loading screen
   (`apps/xuma/src/precompile.rs`, GDI+, English, elapsed + remaining time; `XUMA_FULLSCREEN=1`
   borderless fullscreen for it and the title). Commit 8575d2e1.
7. True BDA (commit 513b7ebd): by-address accesses go through vkshader `TITLE_SPACE` (space 2,
   structured buffers of dwords, coordinates = 64-bit title address); dxil-spirv's wide root space
   makes it `0x2000_0000_0000 + address` with the base a shader constant. vkback writes no flat
   views any more (only the past-the-window count slot). 346 vkshader tests pass.

## Next
* Root-cause the world-entry stall (stacks).
* BDA precompile 2026-12-04 13:25: 25,749 translated, 195 not translatable (as before), 518
  pipelines compiled, 0 failed, 638 s cold. Title-root shaders checked: probe maps space 2,
  SPIR-V has PhysicalStorageBuffer and the 0x2000 base constant (about 1 shader in 150 uses it).
* vk21 (BDA, 13:33): 30 fps through boot/menus, no device loss, no past-window access; stall at
  frame 1565 (world entry) = live pipeline compiles of world pipelines (one worker in the driver
  >5 s per pipeline, draw waits, STUCK 12 s x2 > title watchdog 30 s). Not a lost job. vk20 failed
  before the title: RGD (crash mode) slows the driver bake ~600x and failed it; no RGD by default.
* The run recorded the 83,668 pipelines the title creates; precompile baked all (0 failed, 1219 s,
  cache 1.18 GB). Loading screen ETA now from the current step's rate.
* vk22 (all 83,668 baked): no waits until frame 1661, then the same stall: the title created
  9,738 pipelines no earlier run had reached (world entry), compiled live while the 14 workers
  were also re-making the 83,668 cached ones (in-run store warm-up). Offline re-bake: 93,406 hits,
  0 misses (VK_EXT_pipeline_creation_feedback, now counted in runs too). In-run store warm-up off
  (VKB_STORE_WARM=1 to restore): the precompile bakes before every run.
* vk23/vk24: still live compiles at world entry (vk24: 51,192 hits, 208 misses, 243 s compiling,
  4-5 s per world compute pipeline). VKB_PIPE_FP fingerprints: the run's 51,534 creations are
  byte-identical to the bake's, yet miss. Cause: the AMD Windows driver returns at most ~1.43 GiB
  from vkGetPipelineCacheData (file stuck at 1,461.5 MB from 93k to 101k pipelines): the bake hit
  in its own process, the run reading the file did not. Fix: the cache in 8 parts by shaders
  (`pipejob::SHARDS`, `<cache>-s<k>.bin`), the same in bake and run.
* vk25: sharded cache, still 51,543 misses. The AMD Windows driver keys pipeline cache entries by
  the executable's name: same binary, same cache, 1,500/1,500 hits as vk-store.exe, 42 as
  xuma.exe. Fix: vk-store is built into boxon (`xuma vk-store <args>`), the precompile bakes as
  xuma.exe.
* vk26 (boxon's own entries from vk25): 145 misses, 4 s compiling, yet the watchdog at frame 1615:
  two queues "hold a submission of 1 lists behind waits", the host loop stops 30 s, no compile.
  The world-entry blocker is a wait never signalled, not compiles.
* vk27 (2026-12-04 15:00, precompile as xuma.exe, 125,465 pipelines): world entry PASSED, first
  3D cinematic rendered right with BDA shaders, pipeline cache hits 79,285 misses 0. ~7 fps in the
  world: ~80 ms/frame "preparing" (vkback recording+submitting, CPU) and ~80 ms on the GPU,
  ~1,500 draws + ~2,000 dispatches/frame. Next: profile both halves (CPU recording first).
* vk27 played ~10 min by the user: BASELINE in `docs/xuma/runs/2026-12-04-vk27-baseline.md`, analysis +
  grouped plan in `docs/xuma/audit-vk27.md`. World median 84.8 ms (11.8 fps), p99 218 ms; GPU 83,
  CPU 47. Reference save: `Victory/bench-save-2026-12-04` (vkrun.sh restores it before each run).
* NOW: grouped pass A-E of audit-vk27.md (A = VRAM homes first).
* Old next: a run: the
  world-entry stall / watchdog, now with BDA shaders (lead's order: precompile, BDA, blockers).
* Then VRAM homes (ARCHITECTURE.md section 7, step 2).

## 2026-12-04 afternoon: corruption G (title memory) — investigation state

* Triage (lead rule): blocks safe development -> resolve now, at the source.
* Crashes at world entry in vk28a/vk28/vk29/vk30/vk31/vk32 (vk27 passed). Not RGP.
* Ruled out: DirectStorage self-submits (0 everywhere); linear textures bound in place
  (vk32 with `VKB_LINEAR_INPLACE=0` crashed the same way).
* vk32 page note: corrupted object at 0x62d1b81f0 (title CPU view of pool page 72572) holds
  packed 16-bit pairs (vertex/texture-like); the page is shown at 0x62d1b0000 (cpu),
  0xc2d1b0000 (gpu twin) AND 0xf3bfc0000 (a "both" 0x2404 space). The pool census shows
  pages shown in cpu and both spaces at once (`cpu+both`, up to ~700).
* vk33 (running): crash note now says, per shown address, whether the title's own mapping
  (`Physical.views`) still puts that page there (STALE otherwise) and whether the OS shows the
  same bytes. Next: if STALE -> our hide/unmap misses a view (fix in xmem); if the title meant
  it -> the writer through the both-space view is legitimate and the bug is ordering.
* Tools: `XUMA_CRASH_PAGES=<dir>` saves the 64 KiB pages registers point into.

### Corruption G, evening update (vk33-vk38)

* vk33: the corrupted page's other view (both space) is the title's own (not stale).
* vk34: umem's GPU binds of the page match the title's views exactly (not a stale GPU bind).
* vk35/vk36: streaming log `D` lines (destination addresses + physical identities): **no
  DirectStorage request ever wrote the corrupted pages**, at any view.
* vk37: RDNA raw range check (OOB_SELECT 3) for by-address buffer views (32240288, translator
  v11): correct and kept, but the crash stays -> not the cause.
* Current suspect: GPU writes landing after the title saw a label/fence of the work done
  (title reuses the page for its heap while the GPU still writes the old buffer at the both
  view). Precise + narrow sync + parallel list recording (execpar's simulated `SyncCarry`)
  decide whether a label write gets a barrier. vk38: `VKB_SYNC=global` (bisect only).
* Also landed: loading screen stays up until the first Present (c800cd07).

### Corruption G, vk39-vk41 (2026-12-04 evening)

* vk39 (`XUMA_DSTORAGE_LOG` with physical page identities at enqueue and completion): 0 address
  requests whose pages changed between enqueue and write (MOVED 0 of 64,627). The crash page
  (section page 90070) was written by 7 requests; their bytes, decompressed from levels.rpf, match
  the page except where the title itself relocated pointers afterwards (0x5000xxxx file offsets ->
  0x62e49xxxx / 0xd0f... pointers). **DirectStorage writes the right bytes to the right page.**
* All crashed runs die 2-3 s after the 30 fps menu/loading phase ends (first slow second at world
  entry); vk27 went through the same moment (30 -> 9.8 -> 4.0 fps) and lived.
* vk40: reference save without the `Player~` profile (rewritten during crashed vk28): same crash.
  The save is not the cause.
* vk41: launched exactly like vk27 (`vkrun.sh`, no `VKB_LIVE_SHOT`, no profiler): same crash. The
  launch environment is not the cause. System commit 64 GB at rest (safe below ~90 GB), no
  allocation failure logged.
* Next: build the vk27 binary itself (0b124a4f, worktree `wt-vk27`, target dir outside the repo)
  and run it on the same save. Crashes -> vk27 passed by luck (1 of 14), hunt the timing race at
  world entry. Passes -> bisect the 15 commits since (diagnostics + OOB range check + window fix).

### Corruption G, vk42-vk45: tied to machine state, not code (2026-12-04 evening)

* vk42: the vk27 binary itself (0b124a4f, worktree wt-vk27): same crash. Not a code regression.
* vk43: pipeline store cut back to vk27's 125,465 records: same crash. Not the pipeline set.
  (Full store restored from `Victory/shader-store-backup-2026-12-04`, 220,350 records.)
* Windows reboot (user, 17:10), commit 64 GB -> 12 GB at rest. vk44, same binary/save/script:
  **no crash**, 3+ min of gameplay at 12-20 fps, stopped by hand. First survivor since vk27.
* No commit refusal is logged by xmem in any run (its `commit_refused` writes crashes.log), so if
  commit pressure is the trigger, the failing allocation is elsewhere (driver / Vulkan host import)
  or silent. Other state a reboot resets: leaked driver/GPU memory of killed runs, file cache.
* vk45 (running): same as vk44 plus a 48 GB commit hog (`commithog.py`, commit 64.6 GB at start).
  Crash -> commit pressure is causal: find the silent allocation failure and make it loud and
  correct at the source. No crash -> other accumulated state (driver memory of killed runs).
* Killed runs leak commit: vk44 12.32 -> 16.34 GB after taskkill (~4 GB per killed run): to fix
  (what holds it once the process is gone).
* Fidelity (user, vk44): overlay text (credits) drawn with random textures (bricks, grime).
  Queued after G (user: "tu traiteras les textes après").

### Corruption G: cause = high system commit; classed minor (lead, 2026-12-04)

* vk45 (48 GB commit hog, 64.6 GB at start): crash at world entry. vk46 (same + 0.7 s sampler):
  crash; system commit peak 100.7 / 127.9 GB, process 28.9 GB, free RAM 24 GB: **the commit limit is
  not reached** and nothing logs a refused allocation. vk44 (12 GB at start, no hog): no crash.
* Trigger: a system already holding ~64 GB of commit when the game starts. Mechanism not found
  (not xmem commit refusals, not the GPU heap budgets, identical in vk44/vk45).
* Lead: rare on users' machines (60+ GB committed) -> minor; documented, back to A-E. Keep the idle
  commit low before runs (killed runs leak ~4 GB each: also to fix). Tools: scratchpad
  `commithog.py GB`, `memsample.ps1 out` (reproduce at will).

### Correction (vk47, same evening): commit is NOT the cause

* vk47 started at 16.5 GB commit, no hog: same crash at world entry. vk45/vk46 were confounded
  (they ran after vk44, so the machine was no longer in its post-reboot state). G stays a blocker
  (triage point 3: no trustworthy run to validate A-E).
* The two runs that lived, vk27 (after a 20 min cold pipeline bake) and vk44 (first run after a
  reboot), both likely started with levels.rpf (76 GB) out of the Windows file cache: slow
  DirectStorage reads. Warm cache = reads complete almost at once, far faster than the console.
  Hypothesis: a race in streaming completion exposed by instant reads. vk48 tests it with
  `XUMA_DSTORAGE_IO=direct` (reads past the file cache).
* vk47 gpuprof, present 1599 (95.2 ms GPU): dispatch 61.7, draw 18.6, barriers + descriptor
  copies 13.5 ms; one compute pass 11.5 ms (21 ops), one dispatch 8.0 ms.

### Corruption G, vk48-vk53 (2026-12-04 evening)

* vk48 (`XUMA_DSTORAGE_IO=direct`, reads past the file cache) lived past world entry; vk49, same
  setting, crashed (`+0x3de2cd7`). The file cache / read speed is not the cause.
* vk50 (`VKB_NO_TEXBACK=1`, texture write-back off) crashed (int3 `+0xb59278`): not texback.
* vk51: DirectStorage address destinations checked against queued page-mapping copies
  (`remap_pending_over`): none written under a pending copy. Destination page identities
  (enqueue vs completion) unchanged. Crash `+0x4e51965` again (as vk47): the entity resource base
  read through `vfunc[0x80]` points at vertex-like data (page 94219, shown at two addresses).
  Page-mapping copies: release -> applied 6 ms mean, 85 ms max (the CPU view changes late too).
* vk52: crash `+0x2215c35` (as vk40/vk42), registers in reserved, never committed addresses.
  The crash note checked pending copies only for addresses with a pool page, so the test did not
  run there. vk53 checks every address.
* Hypothesis under test: `CopyPageMappingsBatchX` is queue-ordered for the GPU, but our CPU views
  also change only when the remapper reaches it; if the title expects the CPU mapping at call
  time, its CPU reads in between see unmapped or old pages. If vk53 confirms it, the fix goes into
  pass A as a transactional remap: CPU visibility at the moment the API guarantees, GPU binds in
  queue order, old physical pages kept alive until the fences of work that used them pass,
  reusable for RAM<->VRAM migrations. No CPU-now/GPU-later split without that page-lifetime
  protection.

### Corruption G, vk53-vk60: GPU writes into the title's cached-CPU space (2026-12-04 night)

* vk53: no pending page-mapping copy over any crash page (title assert, allocator range check).
* vk54/vk55 (`XUMA_REMAP_SYNC=1`: CopyPageMappings returns once applied, CPU and GPU together):
  vk54 lived, vk55 crashed (null + 0x18). **The deferred-remap lead is dropped** (two negative
  tests); no transactional remap is built on it.
* vk56 (`XUMA_PAGE_HISTORY=1`): crash object at 0x629c1ca28 holds vertex-like bytes; the page
  was mapped there once (1.46 s before), written by DirectStorage, GPU view applied after.
* vk57 (DS log): the crash (animation track lookup, two threads at once) reads a hash table at
  0x56d2dcd90 in the title's CPU heap (protection-0x4 space 0x1_0000_0000..0x7_0000_0000)
  overwritten by 256-byte-aligned blocks of 16-byte records `{0x011c00040000xxxx, 64-bit}`
  (14 blocks on the page). **No DirectStorage request wrote that page.**
* vk58/vk59 (`UMEM_NO_GPU_RANGE=100000000:700000000`: CPU views there not bound for the GPU):
  both lived past world entry to gameplay (base rate ~3/20). But vk59 had no water, characters
  without arms, the boat on the ground: **the GPU legitimately writes into that space** (not
  CPU-only on the console; viewspace.rs's "CPU-only" reading is wrong). So G = some GPU write
  into the title's cached-CPU space landing where the title has reused the memory (wrong place or
  wrong time). Not a fix.
* vk60: `VKB_CPU_SPACE_WRITES=<file>` (vkback cpuwrites.rs) lists every write view (UAV slot or
  root view) into that space by pipeline, range and time, to match the overwritten bytes.
* vk60 (diagnostics only) crashed late (recursive tree walk, heap 0x54da00000), vk61 crashed early
  (object 0xd1f563540 -> pointer 0x56d14cb20 into garbage), vk62 (diagnostics only) lived to
  gameplay, clean per the user. The census found **no** UAV view, buffer copy, label, readback or
  query result written into 0x1..0x7 (vk60-vk62). RT builder (`VKB_RTCHECK`, vk62): no root view
  or copy of the builder in that space. Base survival is higher than 3/20 (vk54, vk58, vk59, vk62
  lived), so vk58/vk59 prove nothing alone.
* **Decision (lead, 2026-12-04 19:30)**: G is intermittent and no longer blocks development; per
  the triage rule it is documented and the work moves to the grouped pass A-E (audit-vk27.md), then
  we look whether G survives the memory refonte (pass A rewrites placement and mapping, the area G
  lives in). Diagnostics stay (all off by default).

## 2026-12-04 night: pass A status (read docs/xuma/pass-a.md first)

* Pass A v1 (VRAM homes, fault migration) is implemented in umem (devheap.rs, homes.rs) and OFF by
  default (`UMEM_HOMES=1`). vk83 verdict: net loss (faults ~230 ms each, ping-pong). Lead: fix the
  placement policy by real use; no fast fault without guaranteed coherence (memory
  avoid-ping-pong-placement). v2 design in pass-a.md.
* Lead's order now: a minimal PoC before v2: reuse the migration, place only a category with
  demonstrated GPU-only use (generic, by API guarantees), A/B on the same scene (GPU median/P95/P99,
  fps/frametimes, VRAM kept, returns and waits, integrity, fidelity; PresentMon is installed), and
  generalize only after a net reproducible gain; if negative, explain why first.
* vk85 (VKB_USAGE): declared GPU reads of title memory are ~10 MiB/frame; ~360 draws/dispatches
  per frame read by shader-computed addresses (memory base). vk86/vk87: `XUMA_PAGE_USAGE=1`
  instruments translated by-address reads (page bitmap); the vkback translator is the separate
  `greenfield/vkback/translate` workspace, installed as ~/.local/share/xuma/vkback/translate-dir.exe
  (rebuild + copy after any vkshader change; backup translate-dir.exe.bak-2026-12-04).
* User rules this session: runs fullscreen (vkrun.sh sets XUMA_FULLSCREEN=1); precompiles through
  boxon run with the progress window; the beach sunset shot = loading fallback; opening scene order
  in memory (opening-scene-order).
* Validation rule (lead, 2026-12-04): graphical fidelity is a criterion of every optimization, like
  fps, frametimes and memory integrity; no gain obtained through rendering degradation counts.
  Every A/B gets a console | A | B sheet aligned on visual landmarks (scratchpad vmatch.py).
* Fidelity gaps seen against the console video (vk89, no pass A): interiors much darker (social
  worker shot, the first protagonist's background), water more saturated/greener. Pass F items.
