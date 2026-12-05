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
* Shader chain: see the transversal "Shader lowering (C)" item below (moved before F).

## Transversal directive: XUMA as one coherent architecture (lead, 2026-12-05)

XUMA is one architecture we own end to end, not a pile of patches on Boxon/VKtory. Recent bugs
were mismatches between components (vkback refusing descriptor indices; translator bindings absent
from the Vulkan layout; in-place images keeping a stale backing after a umem remap; resource
lifetimes not coordinated), which hundreds of passing unit tests did not catch. So, inside passes
A-H (not as a separate endless project):
1. **Audit**: map every component (loader/HLE, GPU API translation, memory and mappings, streaming
   and DirectStorage, Vulkan renderer, RDNA2->DXIL translator, dxil-spirv/SPIR-V, sync,
   descriptors/resources/lifetimes, RT structures), its responsibilities, interfaces and direct and
   transitive dependencies; list the inherited Boxon/VKtory assumptions that contradict the target.
   Result: `AUDIT-2026-12-05.md` (target: `ARCHITECTURE.md`).
2. **Freedom to refactor**: any component or dependency may be changed, replaced or removed when
   coherence needs it. Reason end to end (what the title expects -> what runs on the GPU). An
   incompatible interface is redesigned with all its consumers, never wrapped in a compatibility
   layer. What is coherent is reused, not rewritten for its own sake.
3. **Explicit contracts** (`CONTRACTS.md`): physical/virtual identity of resources, CPU/GPU
   addressing, ownership and visibility, lifetimes of allocations/descriptors/derived structures,
   order of operations/remaps/submissions, sync and coherence guarantees, bindings/layouts shared
   by translator and renderer. One definition per contract, in code where possible, used by every
   side; no local reinterpretation.
4. **Game-independent integration tests**: generated shaders vs the declared layouts; direct
   descriptor reads and BDA; remaps and invalidation of dependent resources; reuse of allocations
   and descriptors with GPU work in flight; BLAS/TLAS build, publication and use; CPU/GPU coherence
   and asynchronous streaming. Each cross-component bug gets the test that would have caught it.
5. **Ghidra** for what the engine expects (intermittent or contradictory behaviour): static
   analysis confronted with measurements; no blind change, no diagnostic-switch sprawl.
6. **XUMA identity**: crates, binaries, internal identifiers, env vars (`XUMA_` prefix), config/log/
   cache paths, start-up and diagnostic messages, scripts, README become `xuma-*` (xuma, xuma-loader,
   xuma-hle, xuma-memory, xuma-gpu, xuma-vulkan, xuma-shader, xuma-streaming, xuma-rt if it is a real
   component, xuma-tools), adapted to the real code layout (no artificial modules). Third-party
   names stay; every licence, copyright, attribution and provenance stays. The exe name keys the
   GPU driver's caches: the rename is planned to avoid repeated precompiles. Not a priority over
   architecture: done in grouped steps.
Every refactor is grouped with the pass it belongs to. The /goal rules (secondary leads, 3
attempts or 30 min, STRICT validation, console comparisons) still apply.

## Shader lowering redesign (architecture C, study `shader-chain-study.md` section 8, 2026-12-05)
The x2.2 instruction overhead comes mostly from our lowering, not from DXIL: legacy multiplies
(~2.8k per heavy shader), per-instruction lane guards as selects, SGPRs at the 107 cap with heavy
spills, diagnostic address checks in production shaders. A lowering redesigned for Vulkan and RDNA
(EXEC-aligned `if` regions, wave-level uniform control flow and scalar SGPRs kept, finiteness
analysis for legacy multiplies, no production diagnostics) with a direct SPIR-V backend could take
the heavy compute ratio from ~2.06 to ~1.3-1.5 (estimate). Steps: (1) a Vulkan execution harness
for translated shaders (bit-exact A vs C, contract C7); (2) offline PoC A / A+ (new lowering in
DXIL) / C on a5dcdb5a, a47d0bb7, 2dc364df, e8c96235, c4183d3c, f22a76fc, 6d7fe774; criteria:
bit-exact, spirv-val, wave32 ISA, SGPR under the cap, >= 25% fewer instructions, then in-game GPU
A/B; (3) if retained, implement between E's validation and F's acceptance.

## Permanent methodology (every pass)
* Grouped structural changes, not a series of micro-fixes.
* Non-STRICT Native Only runs (Vulkan backend, no `VKB_STRICT`) to inventory recoverable
  violations (the run log's rule-32 counts); group by root cause; one global fix; STRICT
  (`VKB_STRICT=1`: every rule-32 error aborts) to validate coherence.
* Console / A / B comparisons on visually equivalent shots.
* Reproducible fps, frame times (median, P95, P99) and GPU busy time (`runtime/scripts/xuma/pmcap.sh`, `pmstat.py`).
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
