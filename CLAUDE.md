# CLAUDE.md: XUMA

Read [AGENTS.md](AGENTS.md) too: its rules apply to every agent.

XUMA (Xbox Unified Memory Architecture) runs a retail Xbox Series title natively on Windows with a
Vulkan renderer: an independent compatibility layer, built from open-source bases (Victory, XUMA,
VKtory, xcl) whose licences, copyrights and attributions it keeps. Code: `runtime/` (repository
`github.com/Sr-0w/XUMA`, branch `main`, remote `origin`). Docs: [docs/xuma/](docs/xuma/):
* [STATE.md](docs/xuma/STATE.md): where the work is (read first after a compaction);
* [PLAN.md](docs/xuma/PLAN.md): the goal, the order of work ("Order now") and the passes A-H;
* [baseline.md](docs/xuma/baseline.md): the official development baseline and its protocol;
* [ARCHITECTURE.md](docs/xuma/ARCHITECTURE.md), [CONTRACTS.md](docs/xuma/CONTRACTS.md): the
  target and the contracts between components;
* [larp-audit.md](docs/xuma/larp-audit.md): what larp-amd and larp City do that we compare against;
* `pass-*.md`, `runs/` (run logs), `profile-*.md`.

This repository holds XUMA only. The earlier implementations (the Victory D3D12 tree and
`docs/victory/`, XUMA's Linux/Wine transport and launch scripts) stay, frozen, in the
Victory-Native repository (`github.com/Sr-0w/Victory-Native`, branch `vulkan/xmem-windows`), where
XUMA was developed until its import here ([docs/xuma/migration.md](docs/xuma/migration.md)).
References to `docs/victory/` in older XUMA documents point there.

## The goal

**At least 30 fps stable in real gameplay** (P95/P99 frame times too), native 2560x1440, Xbox
Series X profile, hardware ray tracing on, no upscaling, no frame generation, STRICT Native Only,
on this machine (RX 7800 XT, Ryzen 7 3700X, 64 GB). 30 fps is a floor, not a ceiling: once reached,
keep taking the performance there is. Reached only when reproducible measurements show it.

The reference to beat is larp-amd 4.6.1 (D3D12): 31.1 fps at the boat at native 1440p with RT
(`runs/2026-12-08-common.md`). The aim is not only to match it but to build an architecture that
can exceed it while being more faithful, more generic and cleaner.

## Principles (non-negotiable; they state results, not means)

They guide decisions; they never fix how a result is reached. Any design that keeps them is open,
including replacing what exists.


* **Independence.** Nothing proprietary of the title in the tree, its history, releases or
  artifacts: no game files, code, assets, decompiled code, shaders derived from the title, or the
  game's name ("the title"). Licences and attributions of every base and third party stay.
* **Genericity.** No title-specific hooks, no shader replaced by hash, no per-title or per-shader
  exception. Every improvement is a mechanism any title benefits from.
* **Fidelity.** The title's semantics, behaviour and picture are kept. No work the picture needs is
  skipped for speed; no gain is counted with a degraded picture (console | A | B sheets,
  `vmatch.py`).
* **Coherence.** One memory authority (umem's ledger: one physical identity per page), coherent data
  and resources, explicit and controlled migrations, a clean Vulkan backend. A derived resource (a
  texture copy, an acceleration structure, a host descriptor) is allowed where the hardware or a
  format needs it, owned and tracked by the ledger. Never the Legacy architecture's design.
* **Correctness made visible (STRICT Native Only).** Translate, don't fake (AGENTS.md): no invented
  result, no silent fallback. A broken invariant is a rule-32 error, an abort under
  `VKB_STRICT=1`. Tests never loosen a production invariant.
* **Cleanliness.** Robust, simple, coherent code. Redundant paths, obsolete switches, inherited
  mechanisms and temporary workarounds are removed once their replacement is validated. The size of
  a diff is not a cost; needless complexity is.

## Responsibilities and autonomy

The lead sets the goal and the principles. Within them, the agent owns the technical decisions:
* choose, redesign or replace any subsystem (memory strategy, resources, descriptors, shaders,
  synchronisation) when measurements show a better design. No implementation is kept because work
  went into it; no choice is final;
* set and re-order the roadmap (PLAN.md "Order now") from results: a working tool, not a fixed
  sequence. Prioritise by measured impact, dependencies and architectural value, and keep
  STATE.md current;
* integrate validated solutions as the default and delete what they replace;
* ask the lead only when a decision is really theirs: a principle at stake, an outward-facing or
  irreversible action, or a trade-off the principles do not settle.

## Why the renderer was rewritten (lead, 2026-12-11/12)

xuma-render (`runtime/greenfield/render`, [render-core.md](docs/xuma/render-core.md)) replaces
the old renderer, vkback. The reason is measured: at the boat (vk452), vkback's renderer thread
took about 58 ms of a 57 ms frame:
* about 238,000 descriptor slot reads per frame, each through a per-slot state machine: 15 ms;
* lists recorded one after the other: 21 ms;
* submission: 10 ms; RT planning: 4.5 ms.

A comparison layer on the same frame makes each view once, does nothing per slot and records
lists in parallel: about 26 ms of GPU time. The four design rules that follow are permanent, and
every change and every port from vkback is checked against them:
1. no allocation per draw;
2. nothing resolved again that did not change: a view is made once per entry change or content,
   never per slot or per draw;
3. no global lock on the workers' critical path;
4. synchronisation from real dependencies: exact barriers; a title wait is a GPU-side wait,
   never a CPU hold released at a present; sparse binds ordered by range, not by a global
   dependency.

What vkback optimised to make its slot mirror, per-frame descriptor rewrites or present holds
cheaper is obsolete, not missing. vkback stays a functional reference (it shows the title
correctly) until parity is validated, then it is deleted with its specific dependencies.

## Platform references first (permanent; lead, 2026-12-12)

The console's own references establish what the title expects. They are the first source of truth,
not a last resort after failed runs:
* **The platform reference tools** (kept outside the repository; their location is in the
  operator's local notes; never named, quoted or copied here): the console SDK's shader
  disassembler, its headers and its layout libraries. Ghidra on the title binary, opened
  read-only.
* **Translator:** for every shader a fix concerns, read the console ISA (GFX10) with the SDK's
  disassembler. Check the registers and user SGPRs, the root constants and tables, the
  descriptors, and the exports (position, depth, targets) against our SPIR-V.
* **Renderer and memory:** check each console contract (formats, depth and stencil, barriers,
  indirect signatures, descriptors, placed memory) in the SDK headers. Where the headers do not
  settle it, check the disassembled runtime in Ghidra.
* **Every correction records three things:**
  * the proof of the expected semantics (the ISA lines, the header contract or the Ghidra
    function, described in our words);
  * the gap in our implementation;
  * the non-regression test that pins it.

  Decompiled or SDK material itself never enters the repository.
* **Runs validate supported hypotheses.** They do not replace the analysis.
* **Delegated agents follow the same method.** Their briefs say so.

## Method

* **Measure, then decide.** CPU and GPU profiles (the run's profile line, `gpuprof`), synthetic
  benches (`vk-pcie`, `vk-xlcost`, the GPU tests), reproducible comparisons. Find the root cause;
  check that a change removes work rather than moving it to another component. A theoretical gain
  is not a measured one.
* **Question the work before speeding it up (a reflex; lead, 2026-12-09).** On every significant
  problem (performance, stability, fidelity or architecture), and without waiting to be asked,
  first ask why the work exists. Then ask whether another design avoids it entirely, and only
  then how to make it faster.
  * **Compare where it is relevant:**
    * larp-amd and larp City (sources and history in `C:\Users\robin\Documents\Projects\ext\`; ideas only, never their title-derived material);
    * how a native PC title and the console do it;
    * what Vulkan offers (extensions, driver mechanisms).
  * **Start from the audits** (`docs/xuma/larp-audit.md` and the others). Where they hold no
    answer, read the implementations and their commit history directly, or delegate that study to
    an agent.
  * **Keep the goal in view.** We do not copy larp. Its best ideas and those of others become
    XUMA-native designs: generic, one memory authority, STRICT-correct.
  * **Treat no earlier choice of ours as settled.** A better design that removes the problem at
    its source replaces the old one, with everything that depended on it.
  * **Stay proportionate.** A small fix needs no survey. A problem that costs frames, stability
    or fidelity gets the comparison and a design question before the fix.
  * **Structural gains come before micro-optimisations.**
* **Validate, integrate, simplify.**
  1. Validate in STRICT, with fidelity and frame time.
  2. Make the solution the default.
  3. Delete the path, switch or legacy mechanism it replaces; keep the diagnostics that stay
     useful.

  A/B switches live only as long as their question is open.
* **The cycle.**
  1. Discover with non-STRICT runs; their rule-32 inventory is the list.
  2. Analyse root causes globally.
  3. Fix in groups.
  4. Validate in STRICT, together with fidelity, stability and frame time.
  5. Iterate.

  Never repeat a run without a new hypothesis, change or measurement goal.
* **Be pragmatic.** When validations give enough confidence, move on. Write down what remains
  uncertain and come back to it. Change approach after three attempts or 30 minutes without
  progress on a non-blocking issue.
* **Use the waits.** While a build, translation, bake, test or run proceeds, work on the next fix,
  the audit, the analysis of what is already there, or another independent area. Never perturb a
  measurement: no build or heavy job during a measured run.
  * Parallel work goes in its own worktree.
  * Watch every process launched (`watch.sh`, monitors), act at once on its end, crash or stall,
    and never wait on something that no longer progresses.
* **Keep continuity.** Commit each coherent step (signed, explicit paths); findings and decisions in
  `docs/xuma/`. STATE.md and PLAN.md must let a fresh session continue after a compaction.
* **Don't stop at a milestone.** After a pass, a run, a fix or a new finding, go straight to the next
  most valuable work.

## Working on XUMA

* Build the runtime: `cd runtime && GLSLC=<glslc.exe> cargo build --release -p xuma`
  (`runtime/target/release/xuma.exe`). vkback, umem, vkshader tests and tools:
  `cd runtime/greenfield && GLSLC=<glslc.exe> cargo test --release -p vkback --target-dir ../target-gf`.
  The shader translator is part of the executable (`greenfield/translate`, run as
  `xuma translate-dir ...` by itself). The one tool apart is `dxil-probe` with `dxil-spirv` (C++),
  installed in `%USERPROFILE%\.local\share\xuma\vkback\` by
  `runtime/third_party/dxil-spirv/build-dxil-probe.ps1`.
* **The shader contract** (`greenfield/translate/src/contract.rs`): translator, converter,
  translation store, descriptors and pipeline cache state their versions and the fingerprints of
  their sources, checked at every start. A cache of another contract is set aside or deleted; a part
  that is not this runtime's refuses the start. `xuma contract` prints and checks it without a run.
  A new cache or external tool states its contract from its first commit.
* Defaults are the baseline (2026-12-08):
  * hardware RT on with every traversal loop lifted;
  * the title's BVH builder off;
  * RT refits on;
  * lowering NO_DIAG + REGIONS (diagnostics kept under `VKB_STRICT=1`);
  * fixed-function state per draw;
  * the slot path for descriptors.

  A/B switches are listed in `runtime/greenfield/tools/policy/toggles.txt`.
* Run: `runtime/scripts/xuma/run.sh TAG SECONDS` with `XUMA_RUNS_DIR`, `XUMA_TITLE_EXE`, the
  reference save (`XUMA_SAVE_DIR` + `XUMA_BENCH_SAVE`, the boat scene), watched by `watch.sh DIR
  600`. The first run after a translator change precompiles (translation about 11 min, then the
  driver bake). One game run at a time, fullscreen, on an idle machine for measurements.
* Offline checks: the layout contract on a translated corpus
  (`VKB_SPIRV_DIR=<dir of .spv> cargo test -p vkback contract_tests`); driver compiles and their
  cost (`vk-xlcost <translate-dir out> <tsv>`; set the AMD `VkCache` aside for real compile times,
  then restore it).
* Commits: signed, one subject, the body says why, what was measured and what was not checked;
  stage explicit paths (untracked build folders live under `runtime/`); push to `origin main`.
  Chat with the lead in French; code, comments, commits and docs in English.
