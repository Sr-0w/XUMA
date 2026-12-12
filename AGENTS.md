# AGENTS.md: working on XUMA

For everyone who changes this tree, people and AI agents alike. The project, its goal, the
development cycle and how to build and run are in [CLAUDE.md](CLAUDE.md); the plan and state in
[docs/xuma/](docs/xuma/) (PLAN.md, STATE.md, ARCHITECTURE.md, CONTRACTS.md). This repository holds
XUMA only; the earlier implementations (Victory D3D12, `docs/victory/`) stay frozen in the
Victory-Native repository.

## XUMA is an independent project (lead, 2026-12-05)

The old method of minimal changes existed to make pull requests acceptable to upstream projects
(Victory, XUMA, VKtory, xcl). That constraint is gone: XUMA is our own independent project, built
from their open-source bases, whose licences, copyrights and attributions we keep. We do not
contribute patches back.
* Do not limit the scope of a change to stay compatible with upstream or to keep the diff small.
  The size of a diff is not a cost; needless complexity, duplication, technical debt and
  architectural inconsistency are.
* When the right design needs several crates changed, interfaces redesigned, our own version of a
  dependency maintained, or inherited mechanisms removed, do it, with all consumers, in one
  coherent change (grouped with its pass).
* Always choose the best architecture for XUMA, not the least invasive change to XUMA.
* Unchanged: every licence, copyright, attribution and provenance stays; the measurement,
  fidelity and Native Only rules stay.

## Transversal directive: XUMA as one coherent architecture (lead, 2026-12-05)

Every change is checked against the contracts in [docs/xuma/CONTRACTS.md](docs/xuma/CONTRACTS.md)
(identity, addressing, visibility, lifetimes, ordering, sync, translator<->renderer conventions).
A contract has one owner and one definition, used by every side; a fix is made at the owner,
with all its consumers, and comes with the test (or run-time refusal) that would have caught the
mismatch. An interface that contradicts the target is redesigned, never wrapped in a
compatibility layer. Full text in [docs/xuma/PLAN.md](docs/xuma/PLAN.md).

## Permanent rule: tests never loosen production invariants (lead, 2026-12-05)
Never loosen a production invariant only to make a test pass. If a test does not respect the
architectural contract, fix the test; if the implementation violates the contract, fix the
implementation. Tests exercise the real production mechanisms as far as possible (the same entry
points, counters and paths production uses), not shortcuts around them. No permissive fallback
(`saturating` guards, "treat as last use", `cfg(test)` switches of production behaviour) is added to
make a mismatch disappear: a broken invariant is said aloud (rule 32).

## Ray tracing in development runs

Hardware RT is the default since the baseline (2026-12-08): every traversal loop is lifted to a
ray query, and the title's BVH builder is off. `XUMA_HW_RT=0` exists for A/B only. It is not an
"RT off" profile, since the title still runs its RT passes. Performance is compared only between
runs with the same profile.

## The rule: translate, don't fake

It applies to every component: rendering, shaders, ray tracing, memory, audio,
synchronisation, streaming and system APIs.

1. Translate the behaviour of the Xbox hardware and APIs into its PC equivalent.
2. Where no native equivalent exists, reproduce the semantics, and test them.
3. Never invent a result to hide a feature that is wrong or missing: no stand-in light, no
   made-up value or success code, no empty or constant texture, no silently dropped work.
4. Never mistake a visual enhancement for a renderer fix.
5. Fix root causes. Workarounds are allowed only to diagnose or to unblock an investigation:
   optional, off by default, named in the run log and STATE.md, and logged when they act. Each
   one has a named switch and a way out.
6. Optimise without changing what the game is meant to do. A faster path must give the same
   result; prove it with a test, a comparison or an A/B run.
7. A problem is fixed when measurements show it. Until then, say "not fixed" or "not proven".
8. Never hide an error, a crash, an incompatibility or a regression. Log it, list it, report
   it. In code: a rule-32 error (`umem::loud::fail`, `xuma_hle::loud`), counted, and an abort
   under `VKB_STRICT=1`.

Inherited code that breaks the rule is not extended: it is replaced with the real implementation,
across every component it touches. Where that belongs to a later pass, it is listed in
[docs/xuma/AUDIT-2026-12-05.md](docs/xuma/AUDIT-2026-12-05.md) or
[docs/xuma/CONTRACTS.md](docs/xuma/CONTRACTS.md) under that pass.

## Coherence: one memory authority

Not negotiable. umem's ledger is the one authority:
* one physical identity per page;
* CPU/GPU coherence guaranteed;
* placement decided by use;
* migrations explicit and controlled.

A derived resource is allowed where the hardware or a format needs it, owned and tracked by the
ledger with its generation and lifetime: a texture copy in the card's layout, an acceleration
structure, a host descriptor. Never a duplicate kept in step by concurrent copies. Never the
Legacy architecture's design.

The means are free to change: memory strategy, placement and resource management may be
redesigned whole when measurements show a better design. Details in [CLAUDE.md](CLAUDE.md).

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

## The development cycle (permanent)

1. Discover with non-STRICT Native Only runs; the rule-32 inventory in the run log is the list.
2. Analyse root causes globally. For a significant problem this includes, as a reflex: why the
   work exists, and how larp-amd and larp City, native PC titles, the console and Vulkan avoid it
   or do it. Use the audits first, then the sources and their history. Prefer the design that
   removes the problem at its source; no earlier XUMA choice is settled. Keep it proportionate:
   no survey for small fixes (CLAUDE.md "Method").
3. Fix in one grouped pass.
4. Validate in STRICT (`VKB_STRICT=1`).
5. Iterate.

STRICT runs validate; they are not how problems are found. No "one change, one run" cycles. Never
repeat a run without a new hypothesis, change or measurement goal. Details in CLAUDE.md.

## Measuring

- Runs: `runtime/scripts/xuma/run.sh` (CLAUDE.md). A run is comparable only to a run on the same
  machine, reference save, scripted input (`XUMA_KEYS`, set by the script), switches, build and
  pipeline cache (after a translator change the first run re-bakes: never measure that run's
  loading).
- The frame time from the run's host lines (`xuma_gpu::host: N fps, T ms/frame (P preparing:
  vkback recording and submitting; G on the GPU)`): say which side limits it. GPU passes:
  `profile-*.md`, offline shader cost: `vk-xlcost`.
- Fidelity is a criterion like frame time: console | A | B sheets aligned on visual landmarks
  (`vmatch.py`); no gain is counted with a degraded picture.
- No build or heavy job while a run is measured on the same machine; only one game runs at a
  time. No screen recording during a measurement run (it loads the encoder and the CPU): OBS
  only in dedicated in-depth graphics validation runs, never in benchmarks.
- One run is noisy (±10%): repeat before concluding a performance change.

## Working together

- Each person or agent works in a git worktree and on a branch of its own; XUMA's branch is
  `main` (remote `origin`, `github.com/Sr-0w/XUMA`).
- Code taken from elsewhere is cherry-picked (`git cherry-pick -x`) with only the commits that
  belong to the change, keeping authorship and source attribution.
- Analyses, run findings and reports go in `docs/xuma/` (runs in `docs/xuma/runs/`), committed
  and pushed.

## Commits

- Signed commits, one subject each. Title `Area: what changed`. The body says why, what was
  measured, and what was not checked.
- Stage and commit explicit paths, never `git add -A` on a directory: untracked build folders live
  under `runtime/` (they were pushed once and the history had to be rewritten). An agent sharing
  a worktree commits only its own paths (`git commit -- <paths>`).
- Keep authors. Work taken from elsewhere names its source; licences and attributions stay.
- No game files, code or assets in the tree. No game name in code, commits, issues or docs:
  write "a retail game" or "the title". Decompiled code of the title never goes in the tree.
- On GitHub, mention (`@name`) every person a comment refers to.
