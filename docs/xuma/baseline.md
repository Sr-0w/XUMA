# The official development baseline (lead, 2026-12-08)

The lead's direction: once full hardware RT works and the title's Xbox BVH builder is off, every
pass component and optimisation already built is integrated and enabled, crashes and
regressions are fixed at their source (never by turning a component off), and the result is
measured under reproducible conditions. It then becomes the default, the transition switches
and dead paths go, and a STRICT Native Only run with the default configuration (no switch set
by hand) confirms it. This baseline is the reference every later improvement is measured
against, up to 30 fps stable.

## Inventory of built components off by default

| Component | Switch today | State | Before it is on in the baseline |
|---|---|---|---|
| Hardware RT, every loop lifted (pass E, G2 pragmatic) | `BOXON_HW_RT=1` | 397/397 lifted, 101 proven; vk259 clean to the boat | builder off (below); then default on |
| Title's BVH builder off | `BOXON_HW_RT_BUILDER=0` | vk260 measures it | no shader reading console structures (35 attribute loads left, `g2-ray-queries.md`); then the hybrid builder and its notes go |
| Dynamic BLAS refit | `BOXON_HW_RT_REFIT=1` | built, never on in a run | audit F9: a refit in place of a structure a clone aliases changes the clone (`rt-architecture-audit.md`): fix first |
| Pass B direct descriptors (items 1, 2, 4) | `BOXON_DIRECT_DESC=1`, `BOXON_DIRECT_SKIP=1` | measured 2026-12-08: driver compiles x6.6, by-address ops x43, VGPRs x1.6 against the slot path; vk258 killed by the title's watchdog during its compiles | **not adopted** (`pass-b.md` "Result and decision"): the slot path stays, its CPU cost is the work; direct mode's code goes once the optimised slot path is validated |
| Lowering NO_DIAG + REGIONS | `XUMA_LOWER=5` | level-1 bit-exact, static -1 to -8 % instructions (`lowering-poc.md`) | in the baseline translation; FINITE waits for the console's answer to finding 4; WAVE is a regression (not taken) |
| Fixed-function state per draw (EDS3) | on (`XUMA_DYN_FIXED=0` for A/B) | validated vk254-vk256 | the switch goes once the baseline confirms the p99 |
| Pass D reserve search | on | its cost was a defect: 35 ms a frame at the boat (every free range summed per candidate), fixed 9d558c43 | the gain read from the profile's label in the baseline run |

Not baseline components (kept as options, by an earlier decision):
* `UMEM_LAZY_UNBIND`: a user option that hides GPU faults (deviation from the console).
* Pass A homes (`UMEM_HOMES`): closed, because their synchronisation cost more than the PCIe
  time they save (`pass-a.md`).
* Diagnostics: `VKB_STRICT`, `XUMA_C9_EVIDENCE`, `XUMA_RT_PARITY`, `BOXON_REMAP_SYNC`,
  `VKB_USAGE`, and others.

## Measurement protocol

* Idle machine; fullscreen 2560x1440; the reference save (boat scene) through `run.sh`.
* Play stopped 240 s after the boat marker (`watch.sh`).
* Frames with more than 1,000 draws, aligned on play time, not on the marker.
* What is reported:
  * fps;
  * frame time P50/P95/P99;
  * CPU time (vkback recording and submitting) and GPU time per frame;
  * RAM and VRAM (`UMEM_MEMREPORT=1`);
  * synchronisations (barriers, waits, submits);
  * cost per component: descriptor mirroring, texture copies and refreshes, RT structure
    builds, the title's builder dispatches, and the `gpuprof` frames' top programs.
