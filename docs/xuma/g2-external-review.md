# G2: review of other projects' hardware ray-query lifting (2026-12-07)

The question: before writing a new path-sensitive analysis for the 35 traversal loops XUMA still
refuses, do public projects already solve the two refused classes soundly?

1. **Live lane masks at the exit.** A lane mask made inside the loop is read after it
   (`Lower::lifted_exit_mask`, 7 programs).
2. **Unrecognised committed live-outs.** The error is "bvh32: unrecognized live-out value
   (PHI ...)" (3 programs).

Nothing was copied. Licences are noted for any later adaptation. XUMA's vkshader is
GPL-3.0-or-later, and its `rayquery.rs` is already a port of dakisback2's GPL-3.0 code.

## Sources read

| Project | State read | Licence | Approach |
|---|---|---|---|
| Androtim/MiniVI | #339, PR #387 (`bfb94b9`, with `4f147a0`, `6a052d2`, `78bf1c5`), `21d4e02` (#391, carries `393a511`), `954d395` (#431), HEAD `056a1b3` | GPL-3.0 | The general analyser (same lineage as ours) grew to 10.5k lines through about 20 "Gate 2 soundness" fix rounds. It was then **replaced** (#443, `larp-shader`) by a per-hash table of the title's programs. |
| dakisback2/VIctory-Nvidia-Linux | `85b0b11b..f2617c2`, mainly `5485daf` ("lift all 461 queries") | GPL-3.0 | Same lineage. `5485daf` adds a lane-disjointness proof for live-outs and an `expand_ptr_vals` fix. |
| elaboratecl/VIctory-AMD-4K | HEAD `d663734`, `crates/victory-shader/src/bvh_lift.rs` | GPL-3.0 | Its own lifter. "64/64" is reached by type-based guessing and by changing ray flags. |
| aleksesipenko/VIctory-RTX | HEAD `9473dbd`, `rayquery_lift/*`, `docs/ray-tracing-rt-cores.md` | GPL-3.0 | Its own recogniser (from maren-halv's VIctory-DXR). It keeps a per-triangle normal table on the host. |
| GPUOpen-Drivers/gpurt | `src/shaders/RayQuery1_1.hlsl` | MIT | AMD's reference ray-query state machine for RTIP 1.1 (committed/candidate state, `instNodePtr`, `currNodePtr`, stack, `numIterations`). |
| NuthanReddy/BryKytyPS5 | `docs/perf-research/raytracing-plan.md`, `tests/ShaderRayTracingTests.inc` | GPL-2.0-or-later | It emulates `image_bvh*` and does not lift. Its methodology is the useful part. |

## Class 1: live lane masks at the exit

No project solves this class soundly.

- **MiniVI (pre-larp).**
  - The lowering fills an exit mask join with `self.boolean(args[n], tail)`. That is the structuriser's tracked Bool for the edge, evaluated at the hardware query's final block.
  - Its atoms are loop values the lift either never lowers or replaces with query results. The program then fails, or reads a value that is not proven.
  - There is no equivalent of `lifted_exit_mask`'s refusal.
- **MiniVI (larp, HEAD).**
  - It checks "EXEC at X is EXEC at E" and that "every value W defines that is read after it is in a listed register".
  - The registers' meanings come from a table keyed by program hash, with code offsets. That is a title-specific exception, which XUMA excludes.
  - The EXEC check itself is general, and `lifted_exit_mask` already accepts that case.
- **VIctory-AMD-4K.** Live-outs are classified by type: "float not barycentric → ray T", "integer → status". This is not a proof.
- **dakisback2.** Nothing on mask joins. Its new proof applies to data values (below).

## Class 2: unrecognised live-outs

Two general rules exist upstream. Both can be demonstrated in XUMA's model and are candidates.

1. **dakisback2 `5485daf`, `is_only_implicit_or_disjoint_outside`.**
   - It accepts a live-out when every explicit read of it after the loop runs only on lanes that are disjoint from the lanes that ran the loop.
   - The proof is a BDD meet: the use's guard with `st.reach[header]` is unsatisfiable. The second case is a lane-mask join `Atom::Phi` with fixed polarity on every tainted edge, which proves the else branch.
   - Constraints are dropped at every loop header, so a back edge never aliases two executions of an atom.
   - Lanes that skip the walk then keep their pre-loop VGPR value: `DeadZero` with the header phi, instead of 0.
   - This is a path-sensitive analysis over the structuriser's lane predicates.
   - Its soundness rests on two things: what `reach` and `phi_masks` mean, and dropping constraints at loop headers. It must be checked against XUMA's `structure.rs` before adoption.
2. **MiniVI `PreLoopInit` (`is_invariant_header_phi`, `find_invariant_preloop_source`).**
   - A header phi whose every back-edge argument reduces, through plain unguarded moves, to itself or to its single entry value is loop-invariant.
   - Its exit value is then its entry value.
   - This is provable as stated.

Whether these rules lift the 3 refused programs is still open. Example: `a41f`'s v75 is changed inside the loop (`31146`) and read at `0x88fc`. Only the disjointness rule could apply there, and only if that read is lane-disjoint from the walk.

## Soundness gaps in XUMA's current lift, found by this review

These matter more than the 35 refused loops, because they concern loops that are already lifted.

1. **`is_pure_bvh_internal_scratch`.**
   - This rule gives `DeadZero` (the value 0) for a live-out that is read after the loop, whenever its loop definitions lie outside the hit and callback blocks.
   - Its stated justification ("a register clobbered inside the walk cannot hold a live pre-loop variable") is an assumption, not a proof.
   - MiniVI hit one failure of it: a mutated ray origin was zeroed. They now protect ray inputs (`ray_input_vals`).
   - The census of the store's lifts (`BOXON_HW_RT_WHY=1`, `HWRT-SHAPE`) shows `DeadZero` is by far the most common live-out kind. The count includes retries.
   - **To do:** gate every `DeadZero` of a value that is read after the loop on a proof:
     - the dependence closure (`unobservable_past_loop`), or
     - the lane-disjointness proof.
     Refuse the lift otherwise, and measure the loss.
2. **`expand_ptr_vals` follows implicit old-destination reads.** dakisback2 fixed this: a `v_mov_b32 v_inst, v_zero` reset is not a copy of the pointer. Ours still follows them.
3. **Synthetic triangle vertices (`AttrKind::SynthTriVertex`).**
   - The lift replaces the 3 BLAS vertex fetches with a basis whose normal faces the ray.
   - `ConstU32` replaces the triangle-id and quantisation header words.
   - This is a fidelity loss.
   - VIctory-AMD-4K fetches the real vertices instead. A host geometry table (`SLOT_RT_GEOM_TABLE`) is indexed by the BLAS geometry base of `CommittedInstanceIndex` plus `CommittedGeometryIndex`. It points at the title's resident vertex and index buffers (with our meshlet and 24-24-16 decode).
   - VIctory-RTX keeps one packed normal per triangle of each bottom level.
   - Either one is exact and general. The geometry table needs no extra build pass.
   - This is a candidate cause of the interior lighting difference (hit normals of reflection and visibility programs). XUMA_RT_PARITY will measure it.

## Rejected (not proven, or a fidelity change)

- **VIctory-AMD-4K's visibility-only fast path.** It adds `FORCE_OPAQUE` and `ACCEPT_FIRST_HIT` to regions it classifies as hit/miss only.
  - `FORCE_OPAQUE` drops the non-opaque (alpha-tested) candidate callback, which changes shadows.
  - `ACCEPT_FIRST_HIT` alone is exact only for an opaque-only query whose sole consumer is the committed status. That is a pass H candidate that needs its own proof.
- **VIctory-AMD-4K's type-based live-out classification.**
- **MiniVI larp's per-hash table.**
- **VIctory-RTX's "root word" substitution while the title's builder does not run.** XUMA keeps the title builder until it is proven unneeded.

## Methodology taken

- **BryKyty.** CPU golden models of the node tests, and a tiny in-test builder that writes the node formats. GPU comparisons: pointers bit-exact, floats within a stated ULP, against a brute-force closest hit, with no game data in the repository.
- **This is no substitute for XUMA_RT_PARITY.** BryKyty emulates the instruction. XUMA replaces a recognised loop, so the parity has to run on the title's own loops.
- **The useful part for XUMA.** Synthetic BVHs and golden models for the vkshader parity comparison tests and for the node-format semantics.
- **gpurt `RayQuery1_1`.** The state model (committed and candidate, `instNodePtr`, `currNodePtr`, stack, iteration count) is the reference for naming what a live-out register is, when writing general committed-attribute rules.

## Next steps

All of these are general, with no title-specific exception, no silent fallback and no driver change.

1. Fix the soundness gaps in the current lift:
   - prove or refuse each `DeadZero` of a value read after the loop;
   - add the `expand_ptr_vals` explicit-read fix;
   - add ray-input protection.
   Re-count the lifted loops.
2. XUMA_RT_PARITY (validated design).
3. H1 and H2 probes.
4. Path-sensitive analysis:
   - adapt the lane-disjointness proof (dakisback2) and `PreLoopInit` (MiniVI) after checking them against XUMA's structuriser, with synthetic tests;
   - then the exit-mask class.
5. Real triangle vertices through a host geometry table, in place of `SynthTriVertex`.
