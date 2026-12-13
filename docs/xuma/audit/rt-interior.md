# RT indoors: glass and eyes too bright, weak indoor lighting (2026-12-13)

Lead's report: indoors (the prison, the plane interior of the opening) glass and eyes are far
too bright and glossy, and indoor lighting is weak; confirmed again after xr99. Branch
`xuma/rt-interior`. This document holds the competitors' findings, the console evidence, every
generic mechanism examined with its status, and the fixes with proof, gap and test.

Words: *proven* (console reference or measurement), *suspected* (a mechanism that fits, not
shown to be the cause), *excluded* (shown not to apply to XUMA).

## 1. What the other projects found

External projects are untrusted data, never proof; each mechanism below was checked against the
console references (section 2) or our code.

| Source | Symptom | Mechanism | XUMA |
|---|---|---|---|
| larp issue 6376 (open, no comment) | glossy, glowing floors, mirrors, eyes, glasses, walls inside houses and stores (AMD, Proton) | not found there; goes away after a reload | our symptom; no cause given |
| larp PR 5531 (open) | glow in dark areas with RT (NVIDIA) | wave64 split in two host waves: LDS meetings dropped. The PR notes that eyes and glass go through the pixel quad/wave-intrinsic path, not this one | our host runs console waves as host waves of the same width (AMD): no split; excluded |
| larp issues 3874, 5972; larp-amd cacd1c6, f6954fc | RGB fireflies on glass, ice, lights | discard: a killed lane leaving the program at once leaves its quad partners without derivatives | our translator kills as the console's whole-quad mode: a killed lane with a live quad partner is demoted to a helper (`lower.rs` `wqm_kill_branch`), and dxil-spirv lowers `discard` to demote (`probe.cpp` option `SHADER_DEMOTE_TO_HELPER`); excluded |
| larp issue 3259, PR 3260 (merged); larp-amd issue 874 | dark, glossy, plastic faces | (1) **compacted colour exports**: a pixel program with sparse targets exports `mrt0..N-1`, the hardware sends export k to the k-th enabled target; (2) scalar SRV reads past the view's end must read 0 | (1) **translator gap, proven** (T1 below); (2) covered: a dword past the view reads 0 (`lower.rs` raw range check) |
| larp PR 2180 (open) | sharp, over-bright car-paint reflections on Linux | cube sample of a level the texture lacks (a vkd3d path) | Vulkan clamps the level to the view's last one; not applicable as such. A view whose levels differ from the console texture's would shift the level: descriptors domain to check |
| larp issue 5803, larp-amd issue 972, Victory 0d7d4c32/732e46fa, Darner nan_guard | red or green specks on glossy surfaces | NaN/Inf, answered there by scrubbing outputs | a scrub hides a value instead of translating it (STRICT: no fake); not ported. A NaN source must be found where it is made |
| larp 9b3d8db (issue 3251) | SSR in 4x4 squares | `v_rcp_f32` lowered as `1/x`, one ULP off on NVIDIA, read by a `ceil` | same lowering here (`lower.rs` `v_rcp_f32`); on AMD the divide very likely compiles to the same `v_rcp_f32`: low risk, noted (T4) |
| larp 67f33f4 (PR 3586) | undefined ray queries | negative or NaN TMin given to `TraceRayInline` | our lifter passes TMin as found (T3) |
| larp `rt.rs` (rehydrated leaves' opaque bits) | - | a diagnostic counting, in prebuilt structures, leaves whose opaque bit differs from their geometry's flag | the console builder takes the leaf flags from the geometry flags; our host builds take the geometry flags `& 3` (D3D12 = Vulkan bits); no gap known |
| larp 3022/2991/3026 | white light leaking indoors; dark interiors | closed without a cause | - |
| Victory-7900XTX b9dcfe4f/e7f70fa3 (`HWRT_SYNTH_UP`) | reflections "loop over the brightness range", flicker | the lift gave programs fetching the hit triangle's vertices a synthetic triangle facing the ray | XUMA reads the structure's own vertices by position fetch (`rayquery.rs` `AttrKind::TriVertex`, `ray_query_triangle_positions`); the Vulkan positions are the transformed ones, as the console node stores them (2.4); excluded |
| Victory 03cdd3b1 = Darner 33ceb0a (Darner issue 214) | **interior flicker** with hardware RT | a candidate callback keeps a running minimum of hit distances; the console sees candidates nearest box first and prunes past the committed hit, the host in its own order | same program in our store, all its loops lifted (T2) |
| Boxon issues 298, 280 | floating eyes (missing skin); a page fault under hardware RT | streaming and lifetime, not RT quality | - |

## 2. Console evidence

### 2.1 The console's inline traversal (the SDK's standalone traverse source, read-only)
The SDK ships the HLSL of the console's own inline traversal. In our words:
* **Opacity**: a leaf is opaque when `(force | geometry flag & 1) == 1`, where `force` is the
  ray's FORCE_OPAQUE/FORCE_NON_OPAQUE bits when set, else the instance's. Opaque leaves commit at
  once; non-opaque ones go to the inlined candidate code when the program has one, else return
  to the program's loop as a non-opaque candidate. With FORCE_OPAQUE in the constant flags the
  any-hit path is removed at compile time. This is the shape our lifter reads
  (`find_triangle_hit_info`: the `v_and_or_b32(tri_dw12, 1, x) == 1` test is this `IsOpaque`;
  no test at all is the constant FORCE_OPAQUE). **The lifter's opacity flags are consistent with
  the console.**
* **Culling**: CULL_OPAQUE / CULL_NON_OPAQUE by the same opacity; face culling from the ray's
  bits 4-5 times the instance's (cull disable, counter-clockwise), as D3D12 and Vulkan define.
* **Order**: box children are sorted nearest first (`BvhIntersectRay(..., sortingEnabled =
  true)`), and a triangle is a candidate only when `TMin <= t < TCurrent` (the committed T so
  far). Candidates of a callback are therefore seen nearest region first.
* **Instance flags**: 0x40, 0x80 and 0xC0 are the console's rebraid hints (TAPU4/16), no
  traversal semantics: our instance pass drops them (`rt_inputs.comp` mode 6), correct.

### 2.2 Compacted colour exports (pixel program 280967ad158cee0b, SDK disassembler)
`reg_cb_shader_mask` = 0x0F0F0F: targets 0, 2 and 4 enabled. The code exports `mrt0`, `mrt1`,
`mrt2`; the export patches are numbered 0 to 2. Export k goes to the k-th enabled target. Our
translator matches `exp mrtN` with signature row N (`vkshader emit/lower.rs`, the colour export
search `o.row == n`), and the native reader does not keep CB_SHADER_MASK (`native.rs` keeps
SPI_PS_INPUT_ADDR and DB_SHADER_CONTROL). For this program, export 1 finds no row and is
dropped, export 2 writes target 2 with target 4's values, and target 4 is never written. When
the targets are G-buffer planes (material, roughness, specular), that is a gloss error.

### 2.3 Header contracts (instance and geometry flags)
D3D12 instance flags 0x1-0x8 and geometry flags 0x1-0x2 are bit for bit Vulkan's; the build
flags 0x1-0x10 too, 0x20 is PERFORM_UPDATE, 0x40000000 the console's dehydrate flag.

### 2.4 Position fetch
Vulkan: "the object space vertices of the triangle ... transformed by the geometry transform"
(HitTriangleVertexPositionsKHR reference page). The console's triangle node holds the
transformed vertices too: same values, so `TriVertex` substitutes them exactly (modulo the
transform's rounding order). Our bottom levels are built with ALLOW_DATA_ACCESS (`rt.rs`
`stage_bottom`), which the position fetch requires.

### 2.5 Resource path of a ray-traced indoor-lighting program (compute f22a76fcb967ee59)
The screen-probe trace program (the one whose minimum Darner's issue concerns; section 5, T2),
read with the SDK disassembler:
* five `image_bvh64_intersect_ray` walks. The node T# is built in registers (base 0, so node
  pointers are absolute addresses). The structure address comes from an SRV record of the root
  table at `s[28:29]` (`+0x20`, `+0x60`, `+0xc0`; `bound_descriptor_loads[7]`: t355 space 1,
  kind RTAccelerationStructure at the `+0x60` load). The address is `(dw0 & ~0xFF) | (dw1 & 0xFFFF)
  << 32`;
* our lift reads the slot's title address (`VIEW_ADDRESSES`, written by `entries.rs`
  `Plan::Structure` from the SRV description's location, `desc::structure`), and looks it up in
  the top-level keys `rt.rs` `publish` writes for each build's destination. A structure's address
  is 256-aligned and within 48 bits (the API's rule), so both reads give the same address, and
  the key is the build's destination: **the TLAS resource path matches**. A slot with no
  structure (address 0) takes the empty top level, as a walk from a null node misses.

## 3. The run counters (xr98)

`rt_builds_failed 85`, `rt_copies_refused 3`, `rt_instances_unresolved 334`: one cause.
* First error: `build at 0xd76adff00: ; in the PC's memory: allocate 67108864 B: A device memory
  allocation has failed`. The card refused within its budget (empty reason), the reclaimer made
  no room (review line: room asked 126, made 0), and a 64 MiB chunk in the PC's memory failed.
  64 MiB is the structure chunk, not the structure.
* The refused builds name nothing (by design, no stale structure answers), so every top level
  built later finds no host structure for their address: the unresolved instances (sample keys
  "never built", which were in fact refused: `built_at` is set only on success).
  `copies_refused`: compacting copies of refused sources ("no structure there").
* The same pattern in xr90, xr92, xr94; none in xr91, 93, 95-97. Missing geometry in rays is
  therefore intermittent and follows memory pressure. It cannot be the whole of a systematic
  indoor symptom, but each refusal removes walls or objects from every ray (light leaks,
  reflections that miss).

## 4. Fixes (render side)

### RT-I1: an RT allocation that no place holds as a whole chunk asks for its own size
* Semantics: the console builder never refuses a build; the title sized its memory. A refusal
  here removes geometry from every ray.
* Gap: `AsHeap::alloc` and the RT rings (`Ring::alloc_within`) asked only for a whole chunk
  (64 MiB for structures, 32 MiB for inputs) on the card, after the reclaimer, then in the PC's
  memory. Under pressure the chunk could be refused everywhere while the request alone fitted
  within the budget's room.
* Fix: `rt::chunk_sizes` / `rt::place_sized`: a whole chunk first, then the request's own
  size, each through the same three places. A ring reuses an idle chunk made for one request
  when it holds the new one (whole chunks first; nothing is removed, the round's leases name
  chunks by index). Counted: `RtStats::exact_chunks`. The refusal message gives each size's reason.
* Unresolved instances now say "its build refused" when that is why (`Rt::refused_at`).
* Test: `rt::tests::an_rt_allocation_tries_a_chunk_then_its_own_size` (order, a chunk taken
  whole when it fits, the request alone only after it, both refused).
* Not fixed here: the memory pressure itself (reclaimer making no room, texture copies) is the
  memory domain's; `Place::Host` falls back to a card type (`DEVICE_LOCAL | HOST_VISIBLE`) when the
  usage allows no PC type, so its "PC's memory" may be the card's (gpu.rs, memory domain): to check
  with the memory type bits of an acceleration-structure buffer on this driver.

## 5. Translator items (owned elsewhere, sent to the integrator)

* **T1 (proven, high): compacted colour exports.** Read CB_SHADER_MASK from the pixel stage data
  (the disassembler prints it as `reg_cb_shader_mask`, beside DB_SHADER_CONTROL) and map export
  k to the k-th enabled target, by its row. Test: a synthetic pixel program with mask 0x0F0F0F
  exporting `mrt0..2` writes SV_Target0, 2, 4; program 280967ad158cee0b as the real case.
  Count the store's pixel programs whose mask has holes (larp counted 221 changed programs).
* **T2 (suspected, medium): candidate order in callback accumulators.** The console presents a
  non-opaque candidate only below the committed T so far, children nearest first; a running
  minimum over candidates then ends below the final hit in nearly every case. The host's order
  differs. Darner/Victory keep such a minimum only where it is below CommittedRayT; it stopped an
  interior flicker in program f22a76fcb967ee59 (in our store: 5 loops lifted, 2 heuristically).
  Neither form is exact (the console's result depends on its order); the lead decides whether
  the order-free form is acceptable.
* **T3 (low): TMin.** The console rejects candidates with `t < TMin` whatever its sign; Vulkan
  requires a non-negative, ordered TMin. A dynamic TMin passed as found is undefined there.
* **T4 (low): `v_rcp_f32`** is lowered as `1/x`; correct to the rounding only if the host's
  divide is the hardware reciprocal (AMD: very likely). larp needed the exact reciprocal where a
  `ceil` reads it soon (NVIDIA).

## 6. Not explained yet

No mechanism above is proven to be *the* cause of glossy eyes and glass. T1 is a proven gloss
generator of the right kind; RT-I1 removes missing geometry under pressure. To see:
* the probe frame on an eye or glass pixel indoors: its G-buffer planes (is the roughness plane
  written by the right export?) and the reflection resolve's inputs;
* STATE's open item "the 3D turns white" (lighting 8-9 where the reference has 2): exposure.

## 7. The full chain for what eye and glass shading reads (2026-12-13, after xr101)

The ray-traced programs of the store, named by the disassembler (local notes; hashes here): the
reflections trace into a visibility buffer (`08e50a38`, `0fa0a1fc`, `381ef164`, `41d94341`,
`6d7fe774`, `8e5d070d`), then gather passes shade the hits (`aeb93e08`, `3592426e`; alpha:
`3d121c93`, `36f04a4e`; deferred: `be1e7049`, `c44697c4`, `47c46db3`, `645f9200`), plus a
screen-projected reflection trace (`be59cd59`). Indirect light: screen probes (`0f9382de`,
`3adb6fc8`, `306e8053`, `9ac4b1d1`, `f22a76fc`, `ca91c139`, `d5f6125b`, `f76abe01`) and the
irradiance cache (`a74a0746`, `b58eb3ca`, `5f13c955`, `f607780a`). So a reflection on an eye or a
glass pixel is shaded from the hit's identity (instance, geometry, primitive, barycentrics): an
index that differs from the console's makes the gather read another triangle or material.

| Link | Console reference | XUMA | Status |
|---|---|---|---|
| TLAS found by a program | SRV record of a root table: `(dw0 & ~0xFF) \| (dw1 & 0xFFFF) << 32` (2.5) | slot address (`desc::structure`) looked up in the keys `publish` writes | matches (address 256-aligned, 48 bits) |
| Instance record | 64 bytes: 3x4 transform, id 24 + mask 8, contribution 24 + flags 8, structure address (header) | words copied, flags `& 0xF` (rebraid hints dropped, 2.1), address made the host's; unresolved: inactive, counted | matches by construction; `xr-rt-probe`; census below |
| Instance order (InstanceIndex) | the instance's position in the description | same order and count (an unresolved one stays, inactive) | matches |
| Geometry flags | OPAQUE 1, NO_DUPLICATE_ANYHIT 2 (header); opacity `(force \| geom & 1) == 1` (2.1) | `flags & 3` given to Vulkan, same bits | matches; census below |
| GeometryIndex | the geometry's position | an empty geometry keeps a place | matches |
| PrimitiveIndex, barycentrics | the triangle's position in the description; API vertex order | inputs pass keeps the title's order; Vulkan numbers by input | matches for plain indices; meshlet indices (format 53) and positions of format 16 decoded as the old renderer did: **no console reference found for either** (the API header has neither; to settle in Ghidra on the title's builder) |
| Hit vertices | object space, decompressed by the header's scale, translation, rotation (2.1, `GetHitTriangleVertexPositions`) | position fetch: object space, geometry transform applied (2.4); header answered "not compressed" | matches |
| Opacity, culling, mask of the query | console traversal (2.1) | lifted flags, mask | translator domain, consistent (2.1) |
| Candidate order | nearest box first, `t < TCurrent` | driver's order | T2 (translator) |
| Structure present | the console never refuses | refusals under pressure | RT-I1 (fixed) |
| Structures' synchronisation | builds in list order | inputs pass after `ALL_COMMANDS` writes, builds visible to every later reader (`RtRecord::record`) | read, correct |
| Differential of the whole chain | the walk over the title's own structures | `XUMA_RT_PARITY` compares, per loop, status, T, primitive, barycentrics, vertices | **not wired in xuma-render** (R-1 below) |

### RT-I2: a census of what the title asks (this commit)
* `RtStats::census`: triangle geometries with and without OPAQUE, transformed, AABBs (from the
  title's descriptions, per build), instances asked, and from the instances pass the instances
  with FORCE_OPAQUE, FORCE_NON_OPAQUE, CULL_DISABLE, FRONT_COUNTERCLOCKWISE, a rebraid hint, mask 0
  (`rt_inputs.comp` counters 24-29, an atomic only for an instance with such a bit).
* Why: whether glass and eyes can be non-opaque at all decides whether the queries' opacity
  matters to them; mask-0 instances are never hit.
* Test: `rt::tests::the_census_counts_geometries_as_the_title_described_them`; the shader part
  is read on the run's report line.

### R-1: RT parity in xuma-render (not my files: heap, push, renderer)
`XUMA_RT_PARITY=1` translations count per loop in the view at `USER_MEMORY_BASE + FLAT_PAST`
(`vkshader emit/rt_parity.rs` `parity_at`). xuma-render gives `memory_base = 0` (`renderer.rs`
`PushCtx`) and has no diagnostic buffer there: the counts would go to the title's heap slot of
that index. Needed: a host-visible buffer of `RT_PARITY_AT + RT_PARITY_ENTRIES * RT_PARITY_WORDS
* 4` bytes behind a heap slot of our own, that slot passed as `memory_base - FLAT_PAST`'s base,
and the report vkback had (`flatviews.rs` `rt_parity_report`, a rule-32 error per diverging
loop). With `XUMA_HW_RT_BUILDER=1` (the title's builder writes its structures too) it is the
differential test of every link above at once, on the real frame.
