# XUMA documentation

Read in this order after a compaction:
1. [PLAN.md](PLAN.md): the lead's passes A-H, final goal, methodology (permanent).
2. [STATE.md](STATE.md): where the work is.
3. [CONTRACTS.md](CONTRACTS.md): contracts between components; [AUDIT-2026-12-05.md](AUDIT-2026-12-05.md): the code against the target.
4. Per-pass files: [pass-a.md](pass-a.md), [pass-b.md](pass-b.md), [pass-d.md](pass-d.md), [pass-e.md](pass-e.md).
5. [ARCHITECTURE.md](ARCHITECTURE.md): target architecture; [feasibility.md](feasibility.md): the PoC.
7. [shader-chain-study.md](shader-chain-study.md), [shader-harness.md](shader-harness.md): shader chain and lowering redesign.
6. [profile-2026-12-04.md](profile-2026-12-04.md): GPU baseline before passes B-H.

Run tools: `runtime/scripts/xuma/` (run.sh, vmatch.py, pmcap.sh, pmstat.py, stalldump.sh). Run reports: [runs/](runs/) (`runs/<date>-<topic>.md`; no frame of the title is committed).
The Victory D3D12 documents (`docs/victory/`, cited by some older documents here) stay in the
frozen Victory-Native repository. How this repository was made from it, and how to carry work over:
[migration.md](migration.md).
