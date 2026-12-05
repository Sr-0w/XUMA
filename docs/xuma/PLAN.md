# XUMA plan: passes A to H (lead, 2026-12-04, permanent)

Final goal: 30 fps stable in real gameplay, native 2560x1440, Xbox Series X profile, ray tracing
on, STRICT Native Only, no frame generation, no architectural or graphical compromise, on the
RX 7800 XT. Not done until reached and validated by reproducible measurements.

Passes A to G build a complete, coherent, faithful and stable architecture. Pass H optimises it.
Do not optimise components that a later pass will still change. Do not chase side
investigations unless they block the architecture or compromise its integrity.

## A. Physical RAM/VRAM placement (closed for now)
* Mechanism (`umem/src/devheap.rs`, `homes.rs`), the GPU-only PoC and the diagnostics stay in the
  tree, **off by default** (`UMEM_HOMES`, `UMEM_HOMES_POC`, `VKB_USAGE`, `BOXON_PAGE_USAGE`).
* Known limits (details in `pass-a.md`):
  * ~49 % of the per-frame GPU read set is umem memory outside the pool (XMemAllocDefault GPU
    heaps): blocks the pool's homes cannot move.
  * ~35 % of the pool part has CPU-only-space aliases: shared CPU/GPU access, any move ping-pongs.
  * Synchronisation cost: parking, faults, kernel pins and bind ordering against the reader
    timeline cost more than the PCIe time they save; the ceiling measured is a few ms of PCIe out
    of ~78 ms GPU.
* Reopened in H only if measurements show PCIe latency / RAM reads are still a significant
  bottleneck.

## B. Direct descriptors
* Shaders read and decode Xbox descriptors directly.
* Buffers through BDA addresses.
* Remove redundant descriptor rebuilds, translations and publications.
* Textures: keep only the mappings needed to Vulkan images.
* Remove as much as possible of the CPU work on the ~73k descriptor changes per frame.

## C. Textures
* Track modifications precisely by subresource, mip and slice.
* Remove useless copies, conversions and refreshes; batch the necessary ones.
* Handle only resources actually used.
* Guarantee coherence between the title's data and the derived Vulkan images.

## D. Global memory management
* One central account of every RAM and VRAM allocation.
* One physical identity and one reference home per page.
* Count derived images, RT structures, pools and temporary buffers too.
* Allocation, reuse and release driven by the real budget and fences.
* No unjustified duplicates, no excessive fragmentation, no budget overrun.

## E. Hardware ray tracing
* Use the hardware RT of Vulkan.
* Replace software BVH walks where functional equivalence is guaranteed.
* Build and maintain the acceleration structures efficiently.
* Keep every RT feature of the title; equivalent intersections, results and picture; never
  silently disable costly features.

## F. Graphical fidelity
* Interior/exterior lighting differences; GI, shadows, reflections, exposure, tone mapping.
* Water rendering differences.
* LOD, missing textures, geometry, flicker.
* Always checked against the console video on visually equivalent shots (`vmatch.py`).
* No scene- or title-specific corrections: fix the causes in the runtime and the translator.

## G. Stability and memory integrity
* Take up the documented intermittent memory corruptions (world-entry crashes vk86, vk91, vk92).
* Root causes; all memory invariants, aliases, concurrent accesses, synchronisation.
* No silent corruption, device loss, deadlock or Legacy fallback.
* Gameplay validated durably in STRICT Native Only.
* A coherence violation that blocks development before G is fixed at once.

## H. Global optimisation and final performance
* New full profile after the architectural changes; GPU and CPU time attributed to components,
  passes, pipelines.
* vk-xlcost (+ RGA on AMD Windows) to find and reduce shader translation overheads:
  instructions, waterfalls, registers, spills, memory accesses.
* Reopen A if PCIe/RAM access is still a significant bottleneck.
* Synchronisation, submissions, barriers, CPU/GPU parallelism.
* Passes run at 4K: adapt their resolution only where it matches how the engine works natively at
  1440p (baseline: they are the title's 3840x2160 output/UI stage, 0.31 ms/frame, `profile-2026-12-04.md`).
* Caches, pipelines, temporary allocations, remaining streaming.
* Prioritise by measured impact on the critical path; reproducible A/B; no graphical, functional
  or memory regression. Continue until the final goal.

## Permanent methodology (every pass)
* Grouped structural changes, not a series of micro-fixes.
* Non-STRICT Native Only runs to inventory recoverable violations; group by root cause; one
  global fix; STRICT to validate coherence.
* Console / A / B comparisons on visually equivalent shots.
* Reproducible fps, frame times (median, P95, P99) and GPU busy time (`pmcap.sh`, `pmstat.py`).
* No gain at the cost of fidelity, stability or memory integrity.
* No Legacy mechanism, silent workaround or title-specific solution.
* Decisions, results, limits and deferred work documented here, in `STATE.md` and the pass
  files, for continuity across sessions.

## Night rules (lead, 2026-12-04)
* Minor / non-blocking problem: document what is needed to solve it later, continue.
* Problem a later pass may remove: do not fix now; note it, re-evaluate after that pass.
* Blocking problem or memory-integrity risk: first, with verifiable hypotheses.
* No progress after three attempts or 30 minutes: stop, document, change approach.
* Never repeat a run without a new hypothesis, change or measurement goal; no long benchmark
  campaigns per minor change; use build/bake/benchmark time for independent work.

## Cost note (2026-12-05)
Every translator change (or a new translation switch value such as `BOXON_DIRECT_DESC`,
`BOXON_HW_RT`) re-bakes ~540k driver pipelines: ~2-2.5 h on this machine (the driver's own cache keeps
partial progress across restarts). Group translator changes and switch variants before a
validation run; runtime-only switches (`BOXON_DIRECT_SKIP`, `UMEM_*`, `BOXON_PAGE_HISTORY`, logs)
reuse the cache.
