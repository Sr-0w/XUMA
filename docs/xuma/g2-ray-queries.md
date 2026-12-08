# G2: hardware ray queries (state, proofs, parity, next steps)

Lead's order (PLAN.md "G2: hardware ray queries, order of work"):
1. soundness;
2. parity;
3. real triangle vertices;
4. path-sensitive analysis;
5. full conversion, then the builder.

Contract: CONTRACTS.md C10. External review: [g2-external-review.md](g2-external-review.md).

## Step 1: every substituted value proven (done, 2026-12-08)

`observable_past` / `observed_past` (vkshader `emit/rayquery.rs`) is a forward dependence closure over the SSA form, to a fixed point, with the lifted program's shape (`Replaced`):

- the walk's blocks are replaced, but its callback is kept;
- reads of the walk's own state, made by its callback, are not observations;
- a value made past the walk and read inside it means an enclosing loop: refused;
- other lifted walks: only their query inputs are observable;
- replaced sites (attribute loads, dead sites) observe nothing and depend on no register;
- an old destination is a read unless the instruction overwrites the whole VGPR in every lane that runs it (`overwrites_whole`).

**Observable:** memory accesses (loads included), exports, messages, EXEC writes, branches.

**Test modes for the start value:**
- `Tests::EqualTo(miss)`: equality with the walk's start value gives the hit status. Copies are followed through unguarded plain moves and through joins with the start value itself.
- `Tests::Sign`: ordered tests against zero.

### Coverage of the store

The store has 64 programs with walks and 397 loops. Measured with the Vulkan host's settings: host wave 64, as translate-dir uses.

| State | Loops lifted |
|---|---|
| before (unproven rules) | 362 of 397 |
| after the proofs | 10 of 407 (4 programs fully, 6 partly) |

The lead accepts the drop until step 4.

### What stops the others

Every refusal names its first observable read and the chain that reaches it (`BOXON_HW_RT_WHY=1`, `HWRT-DZ`, `HWRT-HIT`, `HWRT-CB`).

**Dominant reasons:**
- a walk value that reaches an EXEC write (`s_and_saveexec`, `v_cmpx`) or a load address;
- a merge with a value of another path, then a compare.

Those chains need the path-sensitive analysis: is the walk's value the one selected on the lanes that observe it?

**Bugs found on the way:**
- **Start value read after the callback rebound it.** The emission read the committed pointer's start value after the callback's lowering had rebound the walk's header join, which gave a forward reference. It is now read before the callback.
- **Wrong test host.** The store test ran with the D3D12 host's wave (32), unlike translate-dir. It now uses the Vulkan host's settings.

## Step 4: path-sensitive analysis (first wave, 2026-12-08)

`observed_past` now keeps, for each dependent value, the lanes where it holds the walk's value:
a disjunction of conjunctions of the structuriser's conditions.
- **Joins:** the edge's lanes, from the predecessor's reach and branch condition. A wave-wide block takes every lane that reaches it.
- **Instructions:** the lanes that run them. An old destination keeps only the lanes outside the instruction's guard.
- **Loop headers:** a join at a loop header loses the conditions (an atom there may belong to another iteration; dakisback2 5485daf's rule).
- **Size cap:** past 48 conjunctions or 24 conditions, every lane is assumed.
- **Observable reads:** a read is refused only where its lanes can meet those (`Bools::meet`, which says "can" when its budget runs out).

With it:
- **Whole-dword loads** (global, buffer, LDS, image loads and samples; not d16, not into LDS, not atomics) overwrite their register like plain VALU writes. Their old destination is no read.
- **The committed node pointer** is given as `((start & !7) ^ 8) | 16` on a hit (2026-12-08; was `(start & !7) ^ 8`), which is a triangle node's type, never the start value, never 0 nor `INVALID_NODE`: so a chain of walks, one starting from another's committed pointer, still tells a hit from the miss constant it began with. Tests of its type bits (a mask within 7) against a constant are cut when their outcome is the same for every triangle type, 0 to 3: the query commits triangles only.

| Stage | Loops lifted (of 407) |
|---|---|
| step 1 proofs only | 10 |
| + lane conditions | 16 |
| + whole-dword loads, triangle-type tests | 22 (5 programs fully, 10 partly) |
| + candidate pointers: triangle-type tests, equality with INVALID_NODE or 0 (gpurt: no node pointer is either) | 23 (6 fully, 10 partly) |

Every parity translation validates; vkshader 372 tests pass.

**Next refusals, by count:**
- a walk value reaching a load address or an EXEC write through merges. The value is often the walk's own state in another register, so these need the committed-attribute rules (gpurt `RayQuery1_1` state model);
- inputs of another lifted walk (`image_bvh_intersect_ray`), i.e. walks fed by walks.

## Step 2: XUMA_RT_PARITY (built, offline-validated; not yet run in the game)

### Switch

`XUMA_RT_PARITY=1` is a translation switch and is part of the translation fingerprint. Every loop the lift would replace keeps its walk (`Lower::rq` is empty). The plan is kept in `Lower::parity` (vkshader `emit/rt_parity.rs`).

### Inputs

The inputs are read at the end of the loop's single entry block:
- the walk's header joins bound to what that block brings;
- the lift's own `rq_inputs`: structure, ray, range, mask;
- the active mask;
- the accumulator starts.

### The query

The query is traced in the exit block, which must be the walk's only exit, under the active mask. It uses the lift's own `rq_proceed`.

A candidate callback is lowered a second time on fresh DXIL blocks, from the walk's starting state, so the query makes its own commit decisions:
- the walk's values are hidden, as the lift sees them;
- the joins and loop counters of the copy are filled at once;
- the software walk's lowering state is then put back as it was.

### Compared, per lane

- hit status: the committed node pointer against its start value;
- when both hit, bit for bit: T, barycentrics, front face;
- accumulators;
- each committed attribute load after the walk: the walk's loaded words against the query's;
  - a different identity at an equal T is a tie, which is legitimate;
  - synthetic words (`ConstU32`, `SynthTriVertex`) are counted apart;
- console walks stopped early (watchdog flag);
- heap structures the host had none for.

### Reporting

**Where the counts go:** counted on the GPU per (program, loop) in the diagnostic buffer (`RT_PARITY_AT`, 20 words per entry, `rt_parity_word`), per lane. No wave operation: one would make the program ask for a host wave size.

**Host report:** every 150 presents (vkback `flatviews.rs` `rt_parity_report`).
- A functional divergence (status, front face, attribute at a different T, accumulator) is a rule-32 error, once per loop.
- A loop no lane reached is not listed, so it is not validated.

**Not covered** (named at translation): several entries; an exit block other code reaches.

**Side effects:** the counters are the host's buffer. Title memory sees nothing more. With the switch off, nothing is emitted.

### Offline checks

- Every translated program with a compared loop validates with dxil.dll, on the whole store.
- The host's table layout is checked against the translator's (`rt_parity_table_matches_the_translator`).

### To run

A diagnostic run, never mixed with performance measurements, on the reference save. The report lines go to the run's notes. The interior lighting question needs the loops whose programs light interiors to be covered: today only 10 loops are, so step 4 widens it.

## Step 3: real triangle vertices (built 2026-12-08; no lifted loop uses it yet)

**Today:** `AttrKind::SynthTriVertex` gives a basis facing the ray in place of the three vertices, and `ConstU32(0x00ffffff)` gives "unquantised" for the BLAS header word. This is a fidelity loss, and a candidate cause of the interior lighting differences.

**Chosen form:** the vertices the host's own bottom level holds, read by the query: `VK_KHR_ray_tracing_position_fetch`.
- `rayTracingPositionFetch = true` on the RX 7800 XT (vulkaninfo).
- No copy of the geometry. One identity: the structure the query hit. Its generation and lifetime are the structure's.

**SPIR-V side:** `OpRayQueryGetIntersectionTriangleVertexPositionsKHR` (committed or candidate). XUMA's dxil-spirv base (`b540c8a`) already emits it, from upstream `10b689fc`, from the DXIL that NVAPI's `NvRtCommittedTriangleObjectPositions` / `NvRtCandidateTriangleObjectPositions` make:
- an opcode and the query's ray-flags call stored into a magic UAV's record;
- nine `IncrementCounter` results.

**vkshader side:** the lift emits that sequence (XUMA's own register and space for the magic UAV).
- dxil-probe enables `DXIL_SPV_OPTION_NVAPI` on that register.
- vkback enables the feature and builds bottom levels with `ALLOW_DATA_ACCESS`.

**To verify:**
- the positions are in the bottom level's space after the build's geometry transform (our 24-24-16 header transform);
- the role mapping (`classify_tri_vertex_loads`) gives v0, v1, v2 in index order, as the winding flag keeps them.

XUMA_RT_PARITY's `SUBSTITUTED` count must then fall to 0 on those loads.

**Vertex roles, a finding (2026-12-08):** today `classify_tri_vertex_loads` guesses which load
is v0, v1, v2 from data flow (the vertex subtracted twice; a `v_mad_f32` operand position) and
falls back to a fixed order ("[1, 0, 2]", named after one program): a heuristic, not a proof.
With real vertices the order decides the normal's sign. The ground to use instead: each load's
address is `triangle node + 12 * index`, `index` decoded from the triangle-id word the lift gives
as a constant; a constant evaluation of that index (every other input unknown) that yields one
constant k per load proves the load reads vertex k; otherwise the loop is not lifted. Host side
done in the working tree (not committed until the translator uses it): umem and vkback's tool
device enable `VK_KHR_ray_tracing_position_fetch` with ray tracing, bottom levels are built with
`ALLOW_DATA_ACCESS` (`HwRt::data_access`).

**Vertex roles, the ground (2026-12-08):** the title's code decodes the compressed triangle
node as AMD's runtime specifies it (gpurt, MIT: `CalcTriangleCompressionVertexIndices(nodeType,
triangleId)`, src/shadersClean/common/Common.hlsl): the swizzle `(x, y, z)` from the triangle-id
byte of the node type (I at bits 0-1, J at bits 2-3, x = 3 - I - J) picks the node's vertex slots
from the type's mapping `{0x210, 0x231, 0x432, 0x042}`, which gives the triangle's vertices in
its original order (the order the hardware's barycentrics, swizzled back, refer to). The proof:
evaluate each load's slot index (`triangle node + 12 * index`) concretely over every node type
(the committed pointer's low bits) and every triangle-id byte (1,024 cases, every other input
held at two different values to show it does not matter); a load whose index equals component
c of the specification in every case reads vertex c (x, y, z: the query's positions 0, 1, 2 in
index order). Anything else: not lifted.

**Built (2026-12-08):**
- vkshader `rq_vertices.rs`: `vertex_roles` (the exhaustive proof above; on the title's decode in
  compute-41d9... it gives first load = vertex 1, second = vertex 0, third = vertex 2, every case),
  `header_unread` (the header word "not quantised" decides only code that does not run then);
  `AttrKind::TriVertex(k)` / `UnquantisedHeader`; the triangle-id load is a dropped load (proven
  unread, step 14).
- `Shader::ray_query_triangle_positions`: NVAPI's position sequence on a never-bound structured
  buffer `u0, space 7` (`RT_POSITIONS_SPACE`); dxil-probe gives that slot to dxil-spirv
  (`DXIL_SPV_OPTION_NVAPI`), which emits `OpRayQueryGetIntersectionTriangleVertexPositionsKHR`.
  dxil-probe rebuilt and installed (previous one kept as `.bak-2026-12-08`): every translation is
  baked again at the next run. Only the executable: the `dxil-spirv-c-shared.dll` in the
  vk-audit checkout's build folder is stale (4 valu tests fail with it); the installed DLL is kept.
  A rebuild must run `build-dxil-probe.bat` whole (cmake build first), not copy that DLL. Test `a_ray_query_reads_the_hit_triangles_vertices_by_position_fetch`:
  the program validates (dxil.dll), the SPIR-V holds the position fetch, the pipeline is made on the
  RX 7800 XT. Found on the way: PSV0 listed structured UAVs among the SRVs (fixed: every UAV kind
  with the UAVs, in the module's order).
- Host: umem and vkback's tool device enable `VK_KHR_ray_tracing_position_fetch`; bottom levels are
  built with `ALLOW_DATA_ACCESS` (`HwRt::data_access`).
- XUMA_RT_PARITY counts vertex words that differ apart (the console's words are quantised where
  its header says so: evidence to read with the header, not a divergence by itself).

**Not yet:** a GPU test that traces a ray through a built structure and checks the positions
(the test host has no structure binding); the programs that read vertices are still refused
earlier, by their live-outs (step 4).

Rejected alternatives:
- a host geometry table over the title's vertex and index buffers (VIctory-AMD-4K): a second path to the same geometry, with its own decode and generation tracking;
- a per-triangle normal table (VIctory-RTX): a copy.

## Step 4 continued (2026-12-08): what the remaining bvh32 refusals are

**Tried and removed: facts about the lanes that skipped a walk.** In the lanes outside a walk's
active mask a register the walk never writes there keeps its value from before; where that value
is a constant move those lanes ran, a compare of it has a fixed outcome there, and
`observed_past` could split each question by activity. Built with its soundness checks (a
write's lanes from its block's reach and guard, the constant moves checked per question,
optimistic constant propagation through joins, compares of constants only), census 23 of 407
before and after three versions: no refusal is of that kind. Removed (no complexity without
effect); the census test keeps `XUMA_RT_ONLY=<name>` to look at one program, and WHY mode prints
each unclassified live-out (`HWRT-LIVEOUT`: register, header join, entry values).

**What they are (1250dc06, 36 walks).** The unclassified live-outs are not ray data. Example:
`v28` in the first walk is the console compiler's scalar spill register: `v_writelane` /
`v_readlane` keep the walk's scalar state (stack pointer and friends, `s10`, `s11`, `s14`) in
lanes 12-14, and `v_mov v28, s11` / `v_mov v28, 0` use it as a stack address in the active
lanes. After the walk, `v_mov v28, -1000.0` (the next walk's tmax) overwrites only the lanes
then active; the others keep the walk's state, and the shading code after reads `v28` in lanes
that become active again (`v_mul_f32` at 0x9714, `v_cmpx_ngt_f32` at 0x9720). Replacing the walk
by a query leaves those lanes with nothing to give: a faithful lift has to give them the walk's
final values. These are knowable (the walk ends with an empty stack, so its scalar state at the
exit is fixed), but only by modelling the template's state registers: the next step is the
bvh32 state roles (stack pointer, stack base, lane slots), from gpurt's RayQuery1_1 structure,
with a proof per role that its exit value is a constant, then those constants as live-out values
(a new `LiveOutKind`, its value checked by XUMA_RT_PARITY).

**Measured (census in WHY mode, 2026-12-08; 26 of 407 lifted).** Of the walk values left
unproven, 184 of 273 (67%) are registers that the walk writes with `v_writelane_b32`: the
console compiler's scalar spill. `v_writelane` writes its lane whatever EXEC is, so the walk
changes them even in the lanes it does not run in. 71 are not spilled; 18 are dead join
arguments.

**One case read in full (1250dc06, the walk at 0x10de8).**
* The walk runs only in the lanes the previous walk missed (`v_cmpx_eq exec, 0, v46`).
* After it, every lane reads its hit instance's InstanceID at `v[50:51] << 8` plus the node
  (`global_load_dword` at 0x11d58, under `v46 != 0`).
* `v[50:51]` is the TLAS base. Each walk sets it at its exit, for the lanes it ran.
* In between, this walk keeps its stack in `v50`'s lanes: lanes 12-14 and the stack slots,
  written by `v_writelane`.
* So on the console, the lanes that hit in the previous walk and sit on those lane slots read
  their InstanceID through a base the spill overwrote.

That is the console's behaviour, not an imprecision of the analysis: no proof can call it
unobservable. To lift such a walk exactly, the query would have to give those lanes the
stack the walk left, which depends on the traversal. **Decision needed (lead):** keep these
walks on the software path, or define these spill lanes' contents as not reproduced and count
them with XUMA_RT_PARITY.

Also tried and removed: a live-out kind for values the walk carries through unchanged. It
classified 2 values and lifted no loop.

**Spill registers under exception B (lead 2026-12-08): five exact formulations tried, none
lifted a loop; stopped.** Exception B: the stack slots that `v_writelane` writes are not
reproduced; every other lane must be. 1250dc06 (36 walks) was the test case, then the store.
1. *Entry value in the walk's inactive lanes, proof in its active lanes* (`SpillKeep`).
   Refused: the template's plain moves (`v_mov v28, s11`, the LDS overflow address, then
   `v_mov v28, 0`) also reach lanes outside the scalar activity mask, so those lanes do not
   keep their entry value.
2. *One constant in every lane but the slots* (`SpillConst`). Refused: under a guard, the
   moves leave the lanes outside it their old value, and that old value goes back to the
   walk's entry, which is not a constant.
3. *`select(g, c, e)` over the lanes `g` of the constant moves.* Refused: the analysis
   describes `g` with atoms the walk defines (its EXEC join), so `g` cannot be computed before
   the query.
4. *`g` = EXEC at the walk's entry, the walk writing no EXEC.* Refused: every walk writes
   EXEC.
5. *`g` from EXEC SSA values: every EXEC the walk sets within the entry mask, restores
   recognised through `*_saveexec`.* Refused: the restores go back to a mask the walk
   narrowed itself, at its start and inside each iteration (`v_cmpx`, `s_and_saveexec`,
   `s_andn2`). The spill register's plain moves run under that narrowed mask `N`, recomputed
   in the loop.

**What an exact value needs.** At the exit, the register is `c` in `N` and the entry value
elsewhere (slots aside), with `N` the walk's own per-iteration activity. The query does not
give `N`; it would have to be recomputed or proven invariant.

**Decision.** Stopped; the remaining non-spill refusals come next (bvh64 candidate flags,
committed node pointers used past the walk, lane masks the callback reads, chained walks).

**Census after the day's fixes (2026-12-08): 54 of 407** (was 23 this morning). Each step is sound
and checked against the validator and the vkshader suite:
* loop headers drop only the conditions the loop defines (26);
* old destinations the callback binds to their real value are no longer proven as 0 (38);
* a committed pointer's copies at each exit are followed together (46);
* a join is a copy where it holds the walk's value, refuted and redone if an input turns
  dependent (54).

**Chains of walks** (built, no loop yet). One walk starting from another's committed pointer is
handled as follows:
* the hit encoding above;
* the starting values of other walks' committed pointers are inputs whatever their active mask.
  Before this, without an active mask, a dependency into such a walk was dropped silently,
  which was a latent unsoundness;
* a value reaching only such a start, and tested against a constant, is followed through that
  walk's exits;
* a chained walk's miss is resolved to the chain's first constant (`chain_miss`). Its tests then
  count against that constant only, never against the other walk's pointer: two rays can hit
  the same node.

**Next in this family.** The chained pointer is then read as an address: attribute loads through
the merged pointer. The query of whichever walk hit gives the attribute, chosen per lane.

**Spill register exception (lead 2026-12-08, after the census showed spills as the wall).**
What a walk's spill register holds after the walk is the walk's scalar stack state, not a result
of the ray. A spill register is a VGPR the walk writes with `v_writelane`. The rule:
* the lift gives that register its value from before the walk, in every lane
  (`LiveOutKind::SpillEntry`, `spill_entry`);
* the walk's results (T, hit status, barycentrics, attributes, accumulators) are classified
  before this point and stay proven;
* XUMA_RT_PARITY counts the lanes where the walk left something else (`SPILL_VALUES`,
  `SPILL_DIFF`). These are reported, not counted as functional divergences.

Census: 56 of 407.

**Per-loop refusals, census after the exception (366 not lifted).** Counted by refusal, not by
program:
* 69 loops: the committed pointer is used past the walk (50 as an address, `global_load`, mostly
  after a chained walk; 11 for an exec mask; 8 into another walk; plus image stores).
* 63 loops: an unclassified live-out, not a spill, feeds another walk's ray inputs. Examples:
  `v57` and `v62` through float math, the ray registers the walk transforms into object space
  per instance and restores at the top level.
* Live-outs observed by branches (`s_cbranch`, 46), exec masks (`s_and_saveexec`, 38; `v_cmpx`,
  21), image loads and stores, buffer stores.
* 16 loops: single-BVH templates (`orphan inner/unpaired`).
* 14 loops: lane-mask joins the callback reads.

**Next.**
* Prove the restored ray registers equal their entry values. The walk ends at the top level
  only, so this needs the walk's level as a path condition.
* Attribute loads through a chain's merged pointer, chosen per lane by which walk hit.

**The spill exception is experimental (lead 2026-12-08).** `XUMA_RT_SPILL_EXCEPTION=1`, off by
default, part of the translator's fingerprint. It is not C10-conformant until measured.
* A divergence internal to the walk with no observable consequence is acceptable; a functional
  or graphical one is not.
* Census: **56 of 407 without it** (the default, C10), 58 with it.

Measurement still to build:
* register lanes: done, `SPILL_VALUES` and `SPILL_DIFF` with XUMA_RT_PARITY;
* observable consequences: a taint bit carried with each value the spill register reaches, in
  parity mode only, counted at each observable use (memory access, branch or EXEC, another
  walk's input);
* RT results: the existing functional counters (status, attributes, accumulators);
* the picture: frames with the switch on and off on the same route (vmatch), when runs resume.

**Cross-query merges, fixed point (58 with the exception, part of 56 without).** Two walks whose
committed pointers meet at a merge block share their attribute loads. Phase 4 replaced these
for surviving walks only, and each walk was refused for those very loads. `analyze_excluding`
now proceeds as follows:
* a lenient pass assumes every post-walk load replaced;
* the merges' sites from that pass become the assumed sites of the next strict pass;
* this repeats until the merges replace exactly what was assumed. The set only shrinks, and
  at the end every assumption is a replacement;
* be59cd59 is lifted whole (3 of 3).

**Measuring the spill exception's consequences (built 2026-12-08).** It runs under
`XUMA_RT_PARITY=1` and `XUMA_RT_SPILL_EXCEPTION=1`; the walk runs, so the program keeps the
console's values. A taint marks the lanes where the exception would give the spill register
another value. Mechanism:
* the taint starts at each `SpillEntry` live-out, as "the walk left something else than the
  value from before it";
* it follows every data dependency: reads to writes, arguments to joins (taint joins filled
  with the data joins);
* regions are off in this mode, so a taint is made after each instruction;
* at every observable instruction (memory access, branch, EXEC write, traversal), the tainted
  lanes that run it are counted (`SPILL_OBS`, word 21), with the last such offset
  (`SPILL_SITE`, word 22);
* the host prints them on the parity line.

The taint over-approximates: zero means no observable consequence. Validated on the store
(58 lifted programs with the instrumentation, every one DXIL-valid). The in-game measurement
waits for runs.

## SMT PoC (lead 2026-12-08): z3 refutes lane meets the BDD keeps

**Why.** The structure's BDD treats every compare result as an independent variable. The
program's compares are correlated: the same values compared again, in another way, after
another walk. Many refusals come from meets that cannot happen.

**What (`emit/g2smt.rs`, `XUMA_G2_SMT=1`, offline, off by default).** Where `observed_past` finds
a walk value at an observable read, the meet the BDD keeps is written in SMT-LIB and given to
z3. Only `unsat` drops it; `sat`, `unknown`, a timeout or a failure keep it, so a refusal stays a
refusal. The encoding:
* Each atom is the compare that defines it:
  * `v_cmp`, `v_cmpx`, `s_cmp` on 32-bit integers, signed and unsigned;
  * `v_cmp_*_f32` in IEEE single precision, ordered and unordered forms. A subnormal operand
    gives a free boolean, since the denormal mode is not modelled.
* Integer arithmetic is exact: moves, add, sub, and, or, xor, shifts, `bfe`, multiplications,
  and `v_cndmask_b32` by the lane's bit of its mask.
* Everything else is a free variable named by its SSA value: joins (so no loop is unrolled and
  no proof is bounded by an iteration count), float arithmetic, cross-lane operations, operands
  with modifiers, values past a depth limit. One name per SSA value keeps two reads of one value
  equal, the BDD's own assumption.
* BDD nodes, terms and compares are shared definitions (`define-fun`), so formulas stay at a few
  hundred definitions.
* Results are cached on disk by the formula's hash.
* The timeout is 5 s per formula.

**Census: 62 of 407 with it (56 without), 17 programs whole (15), every lifted program
validated.**
* 9,864 formulas: 9,374 unsat, 490 sat, 0 unknown or timed out.
* Gains: aeb93e08 0 to 3 of 3; 881646f6 3 to 4 of 4; b1e1f8b5 2 to 3 of 4; 3592426e 0 to 1
  of 8 (the costliest RT program of the boat scene, g2-priorities.md).
* First full run 456 s on a cold cache.

**Not yet before an integration.**
* Only observable reads ask z3. The meets inside the closure (each value's lanes) still use the
  BDD alone, which keeps more lanes than z3 would.
* The cache key is a 64-bit hash with the formula's length. An integration needs a
  collision-free key: the formula itself, or a 256-bit hash.
* z3 is an external process. An integration needs it shipped, or the proofs moved to the
  offline bake.

**Second use: callback lane bits (64 of 407 with z3).**
* A walk lane bit the callback reads is bound to a constant only where running the callback
  forces it.
* With `XUMA_G2_SMT=1`, what the BDD cannot force, z3 may: the callback's lanes with the bit
  clear (or set) proven empty.
* Gains: 3592426e 1 to 2 of 8, 6d7fe774 0 to 1 of 7 (the first and third costliest RT programs
  of the boat scene).
* 7,816 formulas, 7,280 unsat.

**Tried and removed: z3 on the closure's own meets.** 26,260 formulas on 3592426e, no loop more.

## Pragmatic mode (lead 2026-12-08): 376 of 407

The lead's change of strategy: full hardware RT first, then fidelity, then performance, with
formal proof no longer a blocker.
* `XUMA_RT_LIFT` sets the mode: `pragmatic` by default, `proven` for validation.
* In the pragmatic mode, a proof that fails turns its substitution into a heuristic one, with
  its reason. This covers the five proof steps: unclassified live-outs given 0, a committed
  pointer used past its status, the callback's bindings, dropped loads, the quantisation header.
* Everything built since C10 stays and decides what is proven: the proofs, z3 (`XUMA_G2_SMT`),
  chains, merges, the spill rule.

**Census (default, pragmatic): 376 of 407 loops lifted.**
* 64 proven, 312 heuristic;
* 56 programs whole, 8 partly, none left on the software path;
* every lifted program validated; vkshader passes.

**Left (31 loops), structural:**
* a lane mask a lifted query's loop made, read after it (lowering; 3 programs);
* walk lane-mask joins and lane bits the callback reads, which the analysis cannot bind
  (5 programs);
* the single-BVH templates (`orphan inner/unpaired`).

### Validation debt

What the pragmatic mode lifts without a proof, to come back to:
* each heuristic query's reasons (`HWRT-SKIP`-style lines in WHY mode, `Query::heuristic`);
* the in-game measure of their consequences: XUMA_RT_PARITY with the taint generalised to every
  unproven value (next step), on the boat route and on more scenes when saves are available;
* the z3 PoC and the proven mode, to turn heuristic queries into proven ones over time.

**397 of 397 (2026-12-08, pragmatic mode).** Every traversal loop of the store is lifted to a
hardware ray query: 64 proven, 333 heuristic; all 64 programs whole; every lifted program
validated; vkshader passes. The last two families, heuristic:
* **The callback's gating lane bits and mask joins** the analysis cannot prove forced: bound as
  set where the callback runs, since the query calls it for the candidates the walk let through.
* **A 64-bit scalar the walk leaves, read after it as a lane mask** (a structure base: the
  lowering's `lifted_exit_mask`): given the register's value from before the walk, the header
  join's single entry made before the loop, as the spill registers. 7ec122fc, 9ad35778,
  d50c03da.

The census count is now 397 loops (407 before): the inner loops reported as orphans were
claimed by their lifted outer walks.

**Next (phase 1):**
* no software walk left: a loop the lift cannot take is an error, not a silent fallback;
* the Xbox BVH builder disabled once no shader reads its structures;
* what it allocated, copied and synchronised removed;
* the first run with every walk lifted.

## Merged committed pointers chosen by value (2026-12-08): 101 of 397 proven

Phase 1 of full hardware RT: the shaders' last reads of the console structures. The pragmatic
census counted 371 attribute loads through committed node pointers merged past the walks,
read from memory nobody writes once the title's builder is off.
* **The merges' fixed point ran only for refused walks.** In the pragmatic mode every walk is
  lifted, so it never ran, and loads the cross-query merges replace stayed heuristic. It now
  runs while a plan has unproven substitutions, and keeps the plan with fewest (66 proven,
  347 loads).
* **Hit markers per query.** The lift's committed pointer for query `q` is
  `(((start & !7) ^ 8) | 16) ^ ((q + 1) << 16)` (`rayquery::hit_marker`, one definition).
  * Its properties are unchanged: a triangle type, never the start, never 0 or
    `INVALID_NODE`.
  * Two queries from one start differ (test `hit_markers_tell_a_hit_and_which_query`).
* **Merges by value.** Where pointers from several walks meet through joins of joins (no edge
  brings one query alone), the merge chooses its query by comparing the merged pointer with
  each query's marker. This is `MergedQuery::by_value`, needing walks that start from a
  constant.
  * A structure base shared by all the merged queries, and constant-0 arguments of any form,
    are recognized.
  * In the pragmatic mode, a value made before every walk is taken as "no query" (attributes
    0), told by `HWRT-MERGE-HEURISTIC`.
* **Census.** 397 of 397 lifted, **101 proven** (64 before), 240 merges.
  * Heuristic substitutions 2,336 -> 2,046.
  * Attribute loads through committed pointers 371 -> 35. About 19 of them reach the load
    through a chained walk, whose own lift replaces it.
