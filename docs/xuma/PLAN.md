# XUMA plan: passes A to H and the order of work

* **Goal.** At least 30 fps stable in real gameplay (P95/P99 too), native 2560x1440, Xbox
  Series X profile, hardware RT, no upscaling, no frame generation, STRICT Native Only, on this
  machine. It is a floor, not a ceiling. Not done until reproducible measurements show it.
  Principles and method: the repository's `CLAUDE.md`.
* **The passes A-H are a map of the work, not a fixed sequence.**
  * "Order now" (below) is the working roadmap. It is re-evaluated from measurements, and
    re-ordered whenever a result shows where the real bottleneck is.
  * A structural gain is taken when it is found, whichever pass it belongs to.
  * Work that a planned redesign will replace soon is not polished first.

## Now (2026-12-13)
1. **T-pose (F3).** R5d probe (mesh reads of records 33/84 against pools A/B; palette rows at the
   remapped indices). Then the fix at the source, with a test.
2. **Translator T1 (compacted exports)**, T3, T4 and T2 (T2 may need the lead's decision), then one
   rebake and a warm, then the indoor scenes (prison, plane) against a LarpCity reference.
3. **Device loss in xr98** and its two invariants: fix, then a VVL run.
4. **Integrate** rt-interior (043007f) after its GPU check (xr-rt-probe).
5. Then the remaining items below: F4 black water, LOD, VRAM, performance, vkback removal.

## Now (2026-12-12 evening): completeness audit before any further gameplay run
1. **The five domain audits** (STATE.md, latest entry). Each one completes and wires its domain,
   with a test for every fix. The integrator runs the GPU tests they ask for and the census run,
   then integrates the branches one by one.
2. **Verify the integrated whole without the game**: CPU and GPU unit suites, the isolated Vulkan
   tests (A write -> B alias read; C4, C8, C9), VK validation on the probes.
3. **One rebake** for the translator (v16, the converter, the audit fixes) and a warm. Before it,
   rebuild the installed dxil-probe: the contract names patch 628a254dddf49480 (b341938).
   Performance lead for later (translator-cost.md): placed lookups, by-address views and slot
   records make over 99% of the shader growth since the old store.
   vkback removal from the default build: the bakers (`bake-compute`, `bake-pipelines`) and the
   warm-up still live in vkback; they move to the neutral crates first.
4. **Resume gameplay runs.** They validate the audits (lighting, skinning, no ghosts, VRAM inside
   the budget, no device loss), then STRICT, then fidelity against the console, then 30 fps.

## Now (2026-12-12): first divergence against the reference, then parity, 30 fps, vkback removed

Lead directive (2026-12-12): the reference renderers on this machine (vkback, other translation
layers) show the title correctly; find the first divergence of xuma-render's render chain on the
same frame and fix its root cause. Prefer Ghidra, the console contract and differential
diagnosis over many runs and hypothetical fixes. The three Fable agents deliver and stop; the
rest is carried in one hand. Order:

1. Done: differential probe, loading illustrations (descriptor buffers per bind point, 5d6ace8).
2. The white 3D (xr73): first op whose value parts from the reference, then its inputs.
3. The device loss in world mesh draws, same scene every run. Resource lifetime audit by one Fable
   (`xuma/resource-lifetime`): integrate its validated delivery.
4. GPU cost of the translations: drop the use marks the render core does not read, one placed
   lookup per descriptor instead of one per access.
5. Parity sweep against the reference (probe per scene), STRICT revalidation, then the 30 fps
   gameplay measurement (P95/P99) and the removal of vkback with its specific dependencies.

## Before (2026-12-11 night): xuma-render to the picture, with xuma-debug built in

Lead directive: diagnostics are a permanent XUMA component (`xuma-debug.md`), built with the
renderer, never changing its semantics when off. Order:

1. xuma-debug foundations: asynchronous captures (the blocking dumps crashed the title: xr41,
   xr45), event ring with dumps on device loss, panic and the first invariant violation, control
   channel (`XUMA_DEBUG_DIR/ctl`).
2. Black loading images: descriptor tracing per draw (which views the loading screen's draws read,
   null ones flagged).
3. Placed views (703ee4b) validated in the 3D: materials, lighting, exposure (frame captures).
4. Then parity, STRICT, performance (30 fps), vkback removal, as below; each new subsystem reports
   through xuma-debug from its first line.

## Order now (re-ordered 2026-12-10 night from the LarpCity comparison, STATE.md)

**Order now (xuma-render, 2026-12-11 evening):**
0. Rule (lead, 2026-12-11): no visual or performance result counts while the report's
   `xuma-render: IGNORED` total is above zero; no discovery shortcut stays (ExecuteIndirect runs
   every signature's per-command state, done in 6d16f7c).
1. Live runs with `XUMA_RENDER=1` after `xuma xuma-warm`: read the report (`xuma-render:` lines,
   the IGNORED line, pipeline cache hits/cold) and bring every IGNORED kind to zero, by frequency.
2. Value waits as GPU timeline dependencies, and the title's queues on queues of their own.
3. Hardware RT (HwRtBuild/HwRtCopy, the top-level tables).
4. Write-back of GPU-written textures the title reads by address; queries; resolves; rectangle
   lists; placed textures.
5. Parity with vkback (vmatch sheets, STRICT), then performance (RGP, the 30 fps goal), then
   vkback deleted.

**Decided 2026-12-11 (lead): a render core written from scratch, `xuma-render`** (render-core.md).
The profile at the boat (vk452) shows the renderer thread busy for the whole frame: descriptor
slots ~15 ms and serial list recording ~21 ms of ~58 ms. Neither can be sped up enough where it
is: the slot state is serial by design (vk292). The new core makes each view once (no per-slot
work), records lists in parallel, and submits in order. Its foundations are built and tested.
Next, in order: device and descriptor buffers, the `Backend` front, pipelines, memory and images,
queues and synchronisation, then present/RT/indirect, then parity with vkback (vmatch, STRICT),
then vkback is deleted. GPU changes are judged by GPU time (RGP), not fps, while the CPU limits.

**Re-ordered 2026-12-11 07:00 (RGP against RGP, STATE.md):** the frame at the boat is ~60-65 ms
with the GPU idle ~37 % (LarpCity ~26 ms, idle 5 %); the GPU gap is ~1.6x, the rest is the GPU
waiting for our renderer. Order:
1. **The renderer's CPU**: descriptor mirroring (serial slot reads ~1,040 ms and writes ~550 ms a
   measurement window at the boat). Direct mode removes most of it but hangs (a given-up value wait,
   then a bind/reader cycle) and costs the GPU more than it saves: fix the hang's two causes first,
   then measure its GPU cost by RGP; in parallel, the slot path's serial fallbacks (duplicates in a
   batch send the whole batch serial).
2. The GPU, measured by RGP only (gpuprof's serialised times are upper bounds for ranking).
3. Crash G (intermittent; 0 in vk451/vk452 after e2cbd4d).

**First (2026-12-11, measured, STATE.md):** our shaders read title memory through the sparse window,
bound mostly in pieces under 2 MiB, and scattered reads through 64 KiB binds run 6.6x slower than
from an ordinary allocation (`vk-pcie`). Fix at the source: large binds where the title's mapping
allows (contiguous, aligned), and read-mostly title buffers (geometry, constants) from ordinary VRAM
allocations elsewhere (copies kept by the ledger, as replica.rs does for descriptor reads, extended
to the window). Each step measured by `UMEM_BIND_SIZES`, gpuprof per program and the cut-scene and
boat stretches.

The gap to LarpCity (38 fps at the boat) is in the backend, not the shader format:
1. **VRAM footprint under the budget, with margin** (fast scenes collapse at the ceiling): copy-block
   compaction (`VKB_ARENA_COMPACT`), per-class residency priority of arena blocks (targets and RT
   above copies, larp City `residency.rs`), a card-memory target below the budget (larp City
   `cardmem.rs`), the RT heap blocks' size.
2. **The GPU waiting on the CPU** (RGP: 37 % idle): recording cost per frame, direct mode's
   coherence (slot reuse before GPU completion) then direct mode as default.
3. **L2 write-backs at barriers** (~2,800 a frame): compare with LarpCity's RGP on the same driver;
   only if ours are a difference, reduce the barriers whose destination includes indirect
   arguments or every stage.
4. Then per-program GPU time against LarpCity again; the translator only for what remains.

## Order (lead, 2026-12-09)

Done since 2026-12-08:
* the official baseline: RT on with the title's builder off, refits;
* CPU fixes, each measured;
* parallel list recording (C9.4-conformant);
* STRICT clean with defaults (vk289).

Boat: about 17.7 fps, CPU about 50 ms, GPU about 56 ms.

0. **2026-12-09, vk294:** descriptor-resolved replicas (`UMEM_CARD_COPY_MB=512`) moved 381 MiB of
   reads to VRAM and left gpuprof's dispatch class at 33 ms. The dispatch time is not
   PCIe-bound for the hot programs, so pass A's replicas pay only where measurement shows memory-bound
   programs. **First:** the execution efficiency of the translated hot programs (VGPRs,
   occupancy, the lowered code; `vk-xlcost` statistics against gpuprof), and our sync. Section 13
   stays the memory model; its steps run when a memory-bound case is measured.

   **Amended by the second audit (`xlaudit.md`, branch `xuma/xlaudit`, not merged):**
   * larp's compute is 7.4 to about 18 ms a frame at the boat (the list read in larp5 holds
     draws only), so the gap is 2x to 4x, and on the programs both sides list we are not
     slower. The dispatch time is in about 330 dispatches of about 150 programs.
   * The order for the translated programs: (a) per-program throughput in lane instructions
     from gpuprof's dispatch sizes (which programs are bound by instruction count, which are
     stalled); (b) the classes that are slower than larp's: a5dcdb5a's family (3.4x), the
     console's wave64 programs, the RT program; (c) the guard scaffolding in `structure.rs`
     for the programs bound by instruction count. A direct SPIR-V backend is a translation-time
     and maintenance question, not a GPU one.
   * Counted loops no longer carry the stage's iteration limit (`XUMA_LOWER` bit 64): a
     fidelity fix, to validate with the next re-bake.
1. **Pass A, in the model of ARCHITECTURE.md section 13** ("logically unified, physically
   placed"). Each step is measured before the next; its net gain is shown in a run.
   1. **Measure the ceiling.** Descriptor-resolved replicas A/B (branch `xuma/cardcopy2`),
      with gpuprof per program. The translator's count of by-address loads in the hot programs
      says how much of the dispatch time descriptors can reach and how much needs 13.4.
   2. **The resolver**: one resolution of title ranges for every access the renderer builds,
      with generation tokens, cached in the slot store and in pass B v2's per-entry rows.
      Pass B v2 and pass A share it.
   3. **Coherence by construction (13.3)**: CPU writes refresh replicas in setup; declared GPU
      writers resolve against the authority; by-address stores mark pages, and a refresh pass at
      the barrier points copies them back from the home.
   4. **Selective indirection (13.4)** for the by-address load sites that measurement selects.
   5. **Placement policy (13.5)**: replicate / move the home / stay, by write regime, read heat
      and mapping stability, under the budget. Topology aware (discrete, UMA, ReBAR).
2. **CPU:** pass B v2 on the resolver (slot misses about 21 ms a frame at the boat before
   parallel lists), then run_list's remaining serial work.
3. **GPU, other:** our own sync (clamp splits of GPU-driven mesh records), then pass H.
4. Then passes C, D, F and G as below.

larp-amd and larp City stay a source of ideas (no rebase, lead 2026-12-08). XUMA's own
mechanisms come first: physical identity, generations, the store reflection, the resolver.

## A. Physical RAM/VRAM placement (reopened after the baseline, lead 2026-12-08)

> **2026-12-09: the target is ARCHITECTURE.md section 13** (one logical memory, homes and replicas,
> the resolver, coherence by construction, selective indirection, a topology-aware policy). The
> text below is the earlier direction, kept for its constraints ("never again").

**Direction (lead, 2026-12-08).** Keeping every title page in RAM was justified by the old
memory architecture. The ledger, generations, leases, ordered transactions and the VRAM budget
manager now allow a placement close to a native PC game's, the Xbox memory semantics kept
whole. This is not a memory redesign: it uses fully what was built.
* **Placement targets:**
  * CPU-only data in RAM;
  * data truly shared by CPU and GPU in memory both reach;
  * GPU-only data in VRAM;
  * geometry, vertex and index buffers and stable streamed data directly in VRAM when their
    use allows;
  * no avoidable duplication, migration or copy;
  * placement decided at allocation as far as possible.
* **Order of work:**
  1. **Measure first.** The cost of PCIe accesses, in particular the latency of dependent
     reads, and the impact of pass B's direct descriptors. Identical GPU workloads with their
     data in RAM and in VRAM, to quantify the real potential.
  2. **Study larp-amd and larp City in depth** (memory architectures; repositories in
     `rt-architecture-audit.md`). Take every relevant optimisation and adapt it to the ledger:
     * no title-specific hooks, no second memory authority;
     * their trees hold title-derived material, which is read for ideas and never copied.
  3. **Implement only if the gain is significant.** Validate up to a new STRICT Native Only
     baseline, then make it the default.
* **Never again:** RAM/VRAM ping-pong, systematic reactive migrations, global
  synchronisations, uncontrolled duplication, VRAM budget overruns.

**Earlier state (closed 2026-12-07):**
* Mechanism (`umem/src/devheap.rs`, `homes.rs`), the GPU-only PoC and the diagnostics stay in the
  tree, **off by default** (`UMEM_HOMES`, `UMEM_HOMES_POC`, `VKB_USAGE`, `XUMA_PAGE_USAGE`).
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
* State (2026-12-08, pass-b.md): the first CPU lever of performance-architecture-audit.md (C1).
  Prerequisites done on branch `xuma/pass-b`: the C9.4 stability check for records the shaders
  read (rule 32 in direct mode, evidence in the slot path), the audit of direct mode's paths
  (eight defects fixed, the old device loss not explained by reading: the loss report now names
  the open programs), view-table entries direct in every access path. Left, in order: constant
  buffer views in every path, placed buffers by address with a GPU shape table, placed textures
  as entries with a release rule, the slot-read hooks re-keyed by image and store reflection,
  then the deletion of the slot pipeline. Runs to make: pass-b.md "Runs to make".
* State (2026-12-08, branch `xuma/pass-b2`): items 1 (constant buffer views), 2 (raw and
  structured buffers by address, size and shape tables) and 4 (the budget's rule by use marks
  with a rule-32 error on a null read, depth twins and write-backs acting on what a program can
  store through) are built behind the switches and tested offline; item 3 (placed textures)
  waits for the Ghidra audit of the title's placed views; the slot pipeline's deletion follows
  the validation runs and item 3 (pass-b.md "Deletions"). No acceptance criterion is measured.

## C. Textures
* Track modifications precisely by subresource, mip and slice.
* Remove useless copies, conversions and refreshes; batch the necessary ones.
* Handle only resources actually used.
* Guarantee coherence between the title's data and the derived Vulkan images.

## D. Global memory management
* State (2026-12-08): the budget reserve's search for copies to evict no longer runs at every
  present (audit C3; vkback `residency.rs` `ReserveStamp`); to measure in the next run.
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

* **XUMA Material Tracker (lead, 2026-12-05)**: pass F rests on objective, reproducible data, not on
  screenshots alone. `XUMA_TEXPATH` is extended from texture loading to effective use on meshes: per
  identifiable mesh/instance (stable identity across recycled addresses), its textures, descriptors,
  pages and generations; what is bound vs sampled vs contributing to visible pixels (never a claimed
  semantic identity that is not accessible); mips where accessible; data -> published -> first use in
  ms; a temporal anomaly classifier (late texture, disappear/reappear, unexpected descriptor change,
  old generation after remap, in memory but absent, repeated invalidations) separated from legitimate
  LOD/mip/material/animation/occlusion/pass changes. Three levels: draw/dispatch/indirect identity,
  correlation with descriptors and the ledger, targeted SPIR-V instrumentation of sampled resources
  (bindless included, compatible with the direct SPIR-V lowering). Off by default, light mode for all,
  deep mode targetable; no per-pixel atomics, global sync or extra permanent copies. Design and status:
  `material-tracker.md`. Targets: black and missing textures, wrong faces, flickering trees,
  inconsistent materials, texturing delays after scene changes.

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

## Memory redesign M0-M5 (lead, 2026-12-05): architectural priority
Decision: strategy B of [memory-architecture-study.md](memory-architecture-study.md) (verdict: the
memory architecture is not sound). M0-M5 is XUMA's architectural priority, **above finishing passes
B, C, D, E and G**, and continues to M5 even if M0 finds G's cause. Independent work (the SPIR-V
lowering preparation, section below) goes on in parallel without disturbing validations. Authorised
through M5's validation without a new go at each step.

Kept: the Windows/Vulkan primitives (one section per pool chunk, 64 KiB views, sparse title window,
host import), **subject to the gate tests T1 (alias coherence under import) and T2 (rebind order
under load)**; if they fail on this driver, strategy C is reopened.
**Gates passed 2026-12-05** (memory-tests.md): T1 as is; T2 once umem's bind sender meets each
batch's dependencies on the CPU (the AMD Windows driver applies sparse binds ahead of their wait
semaphores). The primitives are kept.

Directives:
* **One memory authority** (`xuma-memory`'s page ledger, contract C0); the former sources of truth
  are deleted, not kept beside it. Mirrors are allowed only during the migration, cross-checked,
  and removed at the end of the stage that introduced them.
* **Generations and leases prevent** corruption (a transition waits for, or refuses, a conflicting
  holder), they do not only detect it after the fact.
* **CPU transitions respect the GPU consumers' dependencies** too: ordering the sparse binds alone
  is not enough. A CPU-side change of a page some recorded or submitted GPU work still uses is a
  transaction with a stream position, like the rebind.
* **Recorded, submitted and completed** are distinct states of GPU work in every interface, with the
  mapping each one sees stated explicitly.
* **Real guarantees verified**, not assumed: Windows (placeholders, section views, page protection),
  Vulkan (sparse binding, queue order, host-pointer import, aliasing) and the AMD driver (import of
  section views, coherence across aliases): each guarantee the design relies on has a test (T1, T2).
* **Console semantics verified** (Ghidra + the title's call patterns) for XMem, CopyPageMappings,
  DirectStorage and Present before their contracts are final.
* **No systematic global GPU synchronisation**: precise dependencies and per-range transitions.
* **Derived resources in the ledger from the start**: GPU-written textures, in-place images,
  buffer views, RT inputs subscribe to page generations.
* No legacy fallback, no silent corruption, no title-specific workaround; no diff-size or
  legacy-preservation constraint.

Method: (1) finish M0 and write the synthetic tests T1-T13 (study section 6.1); (2) implement M1-M5 in
coherent architectural blocks; (3) each block passes its synthetic tests before any game run;
(4) non-STRICT runs inventory recoverable violations, STRICT accepts; (5) the replaced mechanisms
are deleted.

| Stage | Content | Passes it serves |
|---|---|---|
| M0 | Instruments only (E1-E4, E6; E3 in the DS ledger 851d87f4); T1-T13 written, T3/T4/T5/T8 recorded as failing | G |
| M1 | Page ledger (`xuma-memory`): states, owner, generation, views; xmem writes through it; old tables as cross-checked mirrors for one stage, then removed (redundant sections, viewspace authority, umemranges) | D |
| M2 | Stream-ordered transactions for every map/unmap/remap/decommit/free (CPU side and GPU rebind), CopyPageMappings folded in, piece reuse through Retiring | D, G |
| M3 | Leases (DirectStorage, kernel reads, timestamps, descriptor reads), DS order/file reference/status entries, progress contract and Present back-pressure | G |
| M4 | Derived objects on generations (in-place images, texture copies and their write-back, buffer views, RT inputs); watch moved into `xuma-memory` | C, E, B |
| M5 | One budget; STRICT acceptance (owner check, poison binding, ledger vs OS); pass A may then be reopened on the ledger | D, H |

**Coherence audit gate (lead, 2026-12-05, after vk151).** vk151's three anomalies (textures shown with
no fill attempted; contents taken before late DirectStorage bytes and never refilled; images dropped on
a page change and never made again) are treated as a possible common gap in the coherence
architecture, not as three bugs. Three dimensions are kept apart: memory identity (ledger, backing,
mappings, generations; an alias is not a content or owner change), content version and availability
(every write source: DS, CPU, GPU, copies, remaps, write-back; a content version distinct from the
mapping generation, at its stream position, without global sync or costly systematic watching), and
the life cycle of derived resources (made is not ready; an invalidated resource keeps a logical identity
for rebuilding; a relevant write triggers its dependents; a descriptor names the right resource in the
right state at the right position). Deliberately partial or non-resident resources (console/engine
rules) are not incoherent. Acceptance: the three anomalies reproduced by synthetic tests on production
paths; writes through aliases, remaps, late DS writes, GPU writes; content change without mapping
change; invalidation, rebuild and descriptor republication; renderer behind the stream; every real
violation loud in STRICT. Goal: these bug classes impossible by construction. Primitives and ledger
kept if sound; missing contracts completed (ARCHITECTURE.md, CONTRACTS.md updated with the audit).

**Validation criterion added (lead, 2026-12-05): texture latency at scene changes.** After a scene change
textures take abnormally long to appear or to reach their expected detail. M4 and pass C are not
validated until the latency of the whole texture path is measured and matches the console's behaviour:
streaming request -> DirectStorage completion -> physical pages available -> Vulkan image made or
invalidated -> conversion/transfer -> descriptor published -> first GPU use. Each stage is timestamped per
texture (instrument `XUMA_TEXPATH`, docs/xuma/texture-latency.md), so the extra latency is located
stage by stage. No artificial preloading, fixed delays or systematic refreshes: the fix comes from the
memory architecture and the engine's own streaming behaviour.

**Proposed (M4 audit, 2026-12-06): stage M4b, content coherence (contract C8).** M4 gave derived
objects identity (page generations). vk151 showed the missing half: content. Steps: (1) the
registry's content dimension and DirectStorage reporting at the write (done on `xuma/texpath`);
(2) every other writer reports through it: kernel reads, guard reports, the renderer's write-backs,
page-mapping copies; the event stream's `WRITTEN` notes are folded into it and their filters deleted;
(3) the STRICT check "no use of a copy behind its content version"; (4) commit regions in the ledger,
so that aliases of unledgered memory are seen; (5) refills by written range instead of whole
textures. Validation: the synthetic tests of C8, then `XUMA_TEXPATH` sections "black now", "bytes
landed after a fill" and "dropped as their pages changed" at 0 for causes that are ours.

**Open (vk158, 2026-12-06): the budget books overruns but nothing keeps VRAM under the device's budget.**
Every run sits at 12.4-13.0 GB of a 13.15 GB VRAM budget, almost all of it our derived data (texture
copies 8-9.3 GB, RT structures 3.6-4.1 GB) over the title's own memory; vk158's RT structures grew to
6.4 GB, VRAM went 1 GB past the budget and the device was lost. M5 counts and reports (`overrun`) but
has no answer the interface promised ("an eviction it can justify"): texture eviction only takes
textures no descriptor slot names, RT structures are never evicted. To design, from data first
(vk159's split of RT memory: live bottom/top levels vs graves still named): (1) whether RT growth is
the title's live set or structures we keep too long (top levels' `keeps`, the instance table); (2) a
placement rule for derived data under pressure (an explicit, counted GTT placement, as texture spills
already are, never a silent fallback); (3) the lasting answer, pass C: textures sampled from title
memory without permanent copies (the 9 GB of copies is the duplication C forbids).

**Run profile rule: development runs are RT OFF by default until pass E is validated (lead, 2026-12-06).**
* **RT OFF by default** for every development run whose work does not concern ray tracing
  directly, as long as the hardware ray-tracing implementation is not finished. **Until XUMA has a real
  RT OFF, development runs use hardware RT (`XUMA_HW_RT=1`)** (lead, 2026-12-06). A real RT OFF has
  the title take its own rendering path without RT: no structure builder, no RT passes, no RT memory
  (how the title decides is under study). `XUMA_BVH_MISS=1` is **not** an RT OFF profile and is not
  used: a pre-XUMA flag that makes the software walk miss every node, while the title's builder,
  its RT passes (on 'no hit' results) and the structures' memory stay; the title is not written for
  'no ray hits anything'. Leaving out `XUMA_HW_RT=1` alone is not RT off either: the title's own
  builder and translated traversal loops then run in software (software RT; vk188/vk189).
* RT OFF runs develop, diagnose and validate the shared foundations: memory, descriptors, textures,
  geometry, streaming, synchronisation and stability.
* The method is unchanged: non-STRICT runs inventory the violations, STRICT runs validate the fixes.
* **RT ON** (`XUMA_HW_RT=1`) when a change concerns ray tracing directly: BLAS/TLAS, their
  dependencies, their lifetime, or the memory pressure they bring.
* **Periodic RT ON validations** as well, to catch regressions across components.
* Performance is compared only between runs with the same RT profile and equivalent conditions.
* Turning RT off is only a development and diagnostic tool, never a solution to an architectural or
  graphical defect.
* Once pass E is finished and validated, RT ON becomes the default again.
* The final goal is strictly unchanged: 30 fps stable in real gameplay, native 2560x1440, Xbox Series
  X profile, **RT on**, STRICT Native Only, no frame generation, no architectural or graphical
  compromise.


**Closing gate of the memory redesign (lead, 2026-12-06): independent global validation.** Before any
further performance or visual work, the memory redesign (M0-M5, C8 and every fix since) is closed
only when: (1) an independent audit (a fresh Fable agent, clean context, worktree `wt-audit`, branch
`xuma/audit-independent`) is favourable; phase 1 from the code and the contract statements alone
(`docs/xuma/audit-independent/brief.md`, `contracts-statement.md`), committed before it reads any
history, audit or run note; phase 2 confronts it with them; findings P0-P3, verdict PASS /
CONDITIONAL PASS / FAIL; no code change during the audit; (2) every P0 and P1 is fixed at the root
(sound primitives kept, no new redesign without demonstrated need); (3) the contracts are enforced
on the production paths; (4) T1-T13 run, C8's missing tests written, every ignored or incomplete
test justified, tests of concurrency, recycling, memory pressure, budget saturation, progress and
no starvation on the production paths; (5) several consecutive STRICT runs with scene changes and
representative memory pressure, no visual or significant performance regression; (6) the memory
budget is controlled (enforced, not only observed); (7) remaining limits documented; (8) GPU -> GPU
coherence (C9, gpu-coherence-audit.md, verdict FAIL 2026-12-06) implemented and checked: remediation.md
"C9"; (9) DirectStorage steps DS-0..DS-4 (remediation.md "DirectStorage", after C9); (10) E3: the unified memory exploited by the renderer (closure.md group E3: passes A and C re-evaluated, census of in-place vs derived resources, in-place generalised, placement by use, derived only for real layout conversions) with the memory budget respected in gameplay (STRICT). The architecture is finished only then. E3 follows the approved plan S0..S7 of pass-a-reassessment.md (S2 host memory for staging/rings/tables with PCIe and GPU measured; S3 arena by real ranges, contiguity, alignment and lifetime; S6 old VRAM homes deleted, dynamic placement kept as a target capability for pass H, only through ledger transactions, generations, leases and dependencies). Corruption G
stays open until its cause is shown and fixed, even with zero rule-32 errors. Then ARCHITECTURE.md,
CONTRACTS.md, PLAN.md and STATE.md state the final architecture and the guarantees demonstrated.
**New optimisations that could change the foundations are suspended until then**; diagnostic tools
may go on.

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
**Step 2 done (2026-12-06, `lowering-poc.md`, branch `xuma/lowering-poc`):** A+ (switches
`XUMA_LOWER`, default off, byte-identical) is bit-exact on level 1 and spirv-val clean but removes
1-8 % of wave32 instructions, SGPRs still at the cap: the 25 % criterion is not met. At wave32 the
console ratio is 1.63-1.97, not 2.06; legacy-multiply factors are 85-90 % loaded values (no
finiteness proof); wave-wide branches through `structure_wide` grow the code. C not built. Candidate
for an in-game A/B with the next re-bake: `XUMA_LOWER=5` (no diagnostics + EXEC regions).

**Lowering PoC result (2026-12-06, `lowering-poc.md`, branch `xuma/lowering-poc` 68d0e4c5): criterion
not met.** A+ removes 1-8% of wave32 instructions on the seven heavy programs (REGIONS carries most of it,
NO_DIAG 3.5-7% on by-address programs, FINITE < 2% and sign-of-zero caveat, WAVE regresses); SGPRs stay at
the 107 cap; C (direct SPIR-V) would add only a few percent. The real wave32 ratio to the console is
1.63-1.97, not 2.06. Consequence: the lowering redesign cannot by itself take the title from ~15 to 30 fps.
Next for performance: measure GPU time per pass and per pipeline in game (where the ~65 ms/frame goes:
RT, heavy compute, raster, our own passes) before choosing the next lever; `XUMA_LOWER=5` (NO_DIAG +
REGIONS) stays a candidate for an in-game A/B with the next grouped re-bake.

## C8 CPU-store coherence (lead, 2026-12-07): blocks S7 and the closure

Audit: docs/xuma/c8-store-audit.md (Fable, approved). Completion: zero C8 violations across
repeated STRICT runs reaching gameplay, deterministic data-integrity tests passing, no regression
of validated invariants. Then rendering correctness and performance.

Invariants (non-negotiable): no silent data loss or corruption; no dropped or fabricated write
notifications; no bypasses, compatibility fallbacks or title-specific workarounds; no weakening of
STRICT or rule-32; no blanket synchronisation instead of precise dependencies; unorderable
accesses stay explicit rule-32; the physical-page ledger is the source of truth; correctness
before performance. Audit instrumentation (`XUMA_C8_TRACE`, origin masks) stays until validated.

Checklist (in order):
1. [x] Baseline (vk219-vk222: origin masks, all errors counted by origin, refusals 0): origin bit mask in every WRITTEN note (top 16 bits of the address,
   xuma-gpu-vk watch/live.rs `origin`), PE-side refusals (`SYNCS[2]`) exposed, instrumented run:
   the real distribution of C8 origins. (STRICT aborts at the first rule-32: the distribution is
   taken non-STRICT, then STRICT confirms the first one.)
2. [x] DirectStorage silent corruption of 0058feec: synchronisation before destination bytes
   change, never after. Address destinations, GPU-only destinations and page lists (whole and in
   part) pass the pre-write entry before their bytes (step 5); the notice after the bytes neither
   synchronises nor opens a guard. Data-integrity tests with bytes checked: page-list
   destinations and partial writes (xuma-gpu-vk
   `a_write_by_page_number_keeps_the_guards_and_is_reported_at_every_view`, xuma-hle dstorage
   page-list test), aliases (`a_write_of_ours_through_another_view_leaves_the_page_guarded_and_reported`),
   pages holding newer GPU data (vkback `an_exact_partial_write_over_a_page_with_newer_gpu_data_keeps_both`,
   on the GPU, with the unsynchronised control).
3. [x] Synchronisation owned by the physical-page ledger (2026-12-07, branch
   `xuma/closure-c8-rt`): the marks are the pages', kept in the ledger (`umem::pagesync`:
   written, by owner token; early, by position) and shared by every address that shows the page;
   the PE side's bit sets by virtual block (`SYNCED`, `SYNC_EARLY`, `SYNC_COVER`), its `SYNC`
   guard requests and its use of the section book for them are deleted. The renderer answers by
   page (`umem::derived::over_pages_at_position`: the copies made from the page through any
   address of the event's position; before, through the writer's address only: a
   synchronisation asked through another view reached no copy). The guards' view lookups are the
   ledger's too. Tests: aliases, partial pages, page lists, a page with newer GPU data (umem
   `pagesync.rs`, xuma-gpu-vk, vkback `memory_contracts.rs` on the GPU).
4. [x] Protection lifetime (65fb0ad7: marks at the Execute with its position, cleared by an acknowledgement of a later one; kernel + other view 39 -> 19): early mark at the Execute, kept until the renderer acknowledges that
   execution position; marks carry a generation/position so an older acknowledgement cannot clear
   a newer protection. (Since step 3 the early marks are the pages', in the ledger.)
5. [x] One CPU write path (2026-12-07): the one pre-write entry, xuma-gpu-vk
   `watch/prewrite.rs`, with its four steps kept apart (intent and synchronisation by page;
   authorisation; the modification; publication: the bytes reported once and the renderer told
   the write is over). Every writer passes it: stores that fault (guarded block, a block opened
   again after a remapping, a fault that met a mapping change: the last two did not
   synchronise), kernel reads, DirectStorage (kernel-read and copied address destinations,
   GPU-only destinations, page lists), the runtime's own writes (`write_title`: reported
   nothing before). `writing`, `about_to_write`, `kernel_writing`, `title_memory_written`,
   `XUMA_PAGE_WRITES` and `XUMA_STREAM_NOTICE` are deleted. From a write's synchronisation to
   its publication the renderer keeps title memory the authority of the copies concerned
   (`TexWatch::cpu_writes`, closed by the `PUBLISHED` event; before, a copy synchronised for a
   kernel or DirectStorage write stayed open, refilled at every Execute, until a store by page
   happened to close it).
6. [x] Mapping events are not writes (2026-12-07): no mapping change produces a note; a view
   mapped over a guarded page is read-only at once (before: every guarded view was opened and
   the new one stayed writable until the next batch); a block a store can reach without a fault
   (opened by a mapping change or for our own write, left open, or with a view that cannot be
   made read-only) is watched by its bytes and told only when they changed outside our own
   writes under way (before: an uncovered view was told as written at every batch). Left, in
   CONTRACTS.md C8 "Gaps": views inside a split or unmapped earlier in the same change, and the
   3 ms rest of another view after a fault, are watched by their bytes: a store there is told,
   not synchronised.
7. [~] Validation: alias stores, concurrent CPU/GPU access, partial writes, remapping, protection
   lifetime, DirectStorage, overlapping execution generations; then repeated STRICT runs. The
   deterministic tests of steps 2, 3, 5, 6 are in. Repeated STRICT runs **done** on 35a60f2e
   (before steps 3, 5, 6): vk235, vk236, vk237, three consecutive whole runs (~790 s of play
   each, the boat driven): 0 rule-32, 0 invariant, no crash. Steps 3, 5, 6 need their own runs
   (non-STRICT first, then STRICT; what they must show: STATE.md, 2026-12-07 night).

Result: vk226 C8 0 over 240 s of gameplay (from 69-77 at the vk219-vk220 baseline). Causes
found and fixed, each a note that was not a store or a synchronisation missing on a path: put-off
blocks told as written (fingerprints: e80d5a85, baca5cf0, decbd1ee), mapping opens told as writes
(baca5cf0), early marks cleared too soon (65fb0ad7), own writes (kernel reads, DirectStorage) told
late as page notes (aa1651ef). Steps 2, 3, 5 and 6 were finished on 2026-12-07 (branch
`xuma/closure-c8-rt`, tests green, no game run). Left: step 7 (a non-STRICT inventory, then
repeated STRICT runs).

Evidence so far: vk214 all 16 stores after the GPU write (missed synchronisations); vk215 early
marks, vk216 kernel-write sync: unchanged; vk218 trace: 3 of 4 reported blocks never seen by a
fault, kernel write or reopen (notes from paths the trace does not see: mapping or synthetic).

## Roadmap after the closure (lead, 2026-12-07)

Order: (1) finish C0-C9 and DS-0..DS-4 (closure.md); (2) bring pass-a-reassessment.md up to date
against that code; (3) S0..S7 (E3) and the closure validated in STRICT (several consecutive runs, no
overrun, no corruption, no graphical compromise); (4) then the original passes, in order, each
re-evaluated on the final architecture, finishing only what remains (nothing validated during the
memory redesign is redone):

* **A, physical RAM/VRAM placement**: closed with the S6 policy (title pages in RAM from first map to
  last; derived and GPU-written images, RT structures in VRAM; staging in RAM). Dynamic migrations
  return in H only if measures justify them, only through ledger transactions, generations, leases
  and dependencies.
* **B, direct descriptors**: finish and re-enable the direct path everywhere (parallel recording
  with call positions, C9-10); remove redundant CPU-side translations, publications and rebuilds.
* **C, textures**: coherence finished, in-place paths where the layout allows (S5), the conversions
  that remain necessary (not taken as irreducible), streaming latency.
* **D, global memory management**: RAM/VRAM budgets controlled (E1-E3), fragmentation (S3),
  allocations, lifetimes, recycling (D4 page-granular pool recycling).
* **E, hardware RT**: the remaining BVH traversals converted, missing BLAS/TLAS instances resolved
  (relocation by copy, P2-H), fidelity of results, the RT modes (OFF, SOFTWARE, HARDWARE, AUTO).
* **F, graphical fidelity**: LOD, geometry, textures, lighting, GI, shadows, reflections, water,
  flickering solved structurally; systematic comparison with the console.
* **G, stability**: show and remove the causes of the remaining corruptions (the 77-98 s crash
  window, G), then sustained gameplay in STRICT Native Only.
* **H, global optimisation**: a new full profile; CPU/GPU optimisation, shader lowering,
  parallelism (parallel list recording with positions), synchronisation, DirectStorage,
  decompression, caches, RAM/VRAM placement re-evaluated.

Permanent method: grouped structural fixes, non-STRICT inventory, STRICT validation, no silent
corruption, no Legacy fallback, no graphical compromise. Goal unchanged: 30 fps stable in real
gameplay, native 2560x1440, Series X profile, hardware RT on, STRICT Native Only, no frame
generation, RX 7800 XT.

## G2: hardware ray queries, order of work (lead, 2026-12-07 night)

Correct coverage before coverage: a lower hardware share that is right beats 100 % on
approximations. No title-specific exception, no silent fallback, no driver change, no weakened
invariant. External review: [g2-external-review.md](g2-external-review.md).

1. **Soundness of the current lift.** Every value the lift substitutes has a proof; a loop
   without one stays the software walk (a temporary drop of lifted loops is accepted).
   `DeadZero` only where `observable_past` proves nothing observable depends on the value
   (the "BVH-internal scratch" and "implicit old destination only" rules are removed);
   `expand_ptr_vals` follows explicit copies only. The other substitutions (hit sentinel,
   candidate constants, the watchdog flag, `ConstU32`, `SynthTriVertex`, dead sites) each get a
   stated ground in CONTRACTS.md C10 or are replaced (step 3).
2. **XUMA_RT_PARITY** (design validated): each lifted loop keeps its software walk and also
   runs the hardware query from the same inputs; every live-out, lane mask and attribute
   compared on the GPU; coverage counted per program and per loop (a loop never executed is not
   validated); functional divergences told apart from legitimate numeric differences
   (equidistant hits) without an arbitrary tolerance; no extra side effect on title memory; no
   cost with the switch off. Also used to test whether the interior lighting differences come
   from RT.
3. **Real triangle vertices** through a host geometry table in place of `SynthTriVertex` (the
   title's resident vertex and index buffers, decoded as the BLAS build decodes them;
   generations, lifetimes and the ledger's authority kept; no unjustified copy of geometry).
4. **Path-sensitive analysis**: dakisback2's lane-disjointness proof and MiniVI's
   `PreLoopInit`, adapted to XUMA's structuriser with proofs and non-regression tests; then
   the exit-mask class.
5. **Full conversion**, then the title's BVH builder removed only once shown unneeded.

H1 (PCIe RAM/VRAM latency) and H2 (Vulkan queue overlap) probes when a technical blocker stops
the steps above.

## Long-term direction (lead, 2026-12-06): RT modes, launcher, three components

Documented now so that current decisions stay compatible; **not implemented now** (apart from the
real RT OFF study already under way). The priority stays the closure of C0-C9, fidelity, stability
and 30 fps stable at native 1440p, Series X profile, hardware RT on.

1. **Four officially maintained RT modes**, none a silent fallback, none a way around C0-C9:
   * **RT OFF**: the title's own rendering path without RT, where the title allows it (modest
     hardware). Not "every ray misses" (XUMA_BVH_MISS is not this mode).
   * **RT SOFTWARE**: the title's software traversal kept and maintained, for GPUs strong enough
     without compatible hardware RT.
   * **RT HARDWARE**: Vulkan hardware acceleration (pass E), the current fidelity and performance
     target.
   * **AUTO**: chosen from the hardware's capabilities and what the title allows; the choice is
     stated (logged and shown), never silent.
2. **A future XUMA Launcher**: a modern GUI with a library of several titles and per-title
   settings: console profile (Series S / Series X), render and output resolution, RT mode, fps
   limit, supported graphics settings, memory budgets and their automatic management, shader caches
   and pipeline warm-up, diagnostics, STRICT mode and benchmarks, hardware detection and
   recommended profiles.
3. **Three independent components**: **XUMA Runtime** (execution, translation, rendering),
   **XUMA Launcher** (library, configuration, launch; no rendering logic), **XUMA Tools**
   (diagnostics, benchmarks, cache management). The runtime runs on its own from a structured,
   documented and validated configuration, not from an accumulation of environment variables.

Consequences for today's work (compatibility rules, no refactor now):
* A new behaviour switch is a named, documented setting with one reader (C7 "switches that change
  translation"), so that it can move into the structured configuration; no new ad-hoc variable
  whose meaning depends on another's.
* RT mode, console profile, resolutions and budgets are runtime settings the renderer reads once,
  not compile-time or scattered checks; the translation key (shader cache) names every setting that
  changes translation.
* Diagnostics (counters, STRICT, benchmarks, cache tools) stay separable from the rendering path.
* Goal: XUMA usable by the general public, adaptable to varied hardware, universal enough for
  several titles.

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
Every translator change (or a new translation switch value such as `XUMA_DIRECT_DESC`,
`XUMA_HW_RT`) re-bakes ~540k driver pipelines: ~2-2.5 h on this machine (the driver's own cache keeps
partial progress across restarts). Group translator changes and switch variants before a
validation run; runtime-only switches (`XUMA_DIRECT_SKIP`, `UMEM_*`, `XUMA_PAGE_HISTORY`, logs)
reuse the cache.
