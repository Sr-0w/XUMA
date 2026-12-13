# Translator: colour exports, ray-query bounds, reciprocal, candidate minima (2026-12-13)

Branch `xuma/translator-exports`. Items T1-T4 of the indoor RT audit
(`docs/xuma/audit/rt-interior.md` on `xuma/rt-interior`, section 5). Each item gives the console
semantics with its evidence (in our words), the gap in our translator, the fix and its test.

Words: *proven* (a console reference: the console disassembler's output for a program of the
store, the console graphics runtime read in Ghidra, the console's inline traversal source),
*suspected*, *excluded*.

## T1: compacted colour exports (proven, fixed)

### Console semantics
* **Where the mask is.** A pixel program's stage data holds, after the input semantics, the
  hardware registers in this order: SPI_SHADER_PGM_RSRC2_PS (E+0x128), SPI_SHADER_Z_FORMAT
  (E+0x12c), SPI_PS_IN_CONTROL (E+0x130), SPI_PS_INPUT_ADDR (E+0x134), DB_SHADER_CONTROL (E+0x138),
  **CB_SHADER_MASK (E+0x13c)**, then the export patch size (E+0x148) and the patches. Shown on
  pixel program 280967ad158cee0b: the console disassembler prints `reg_cb_shader_mask` 0x0F0F0F
  (outputs 0, 2 and 4 enabled, 15 each) and the dword at E+0x13c is 0x000F0F0F; the registers
  before it match the printed ones value for value.
* **The compiler numbers colour exports densely.** That program exports `mrt0`, `mrt1`, `mrt2`;
  its export patches are numbered 0 to 2, and the patch k's code (in every one of its ten format
  variants) is an `exp mrt<k>`. Over the whole store (12,059 pixel programs, 29,223 colour
  exports): the patches are always numbered 0..N-1 with N the number of targets the mask enables;
  the code at patch k is always `exp mrt<k>`; the enabled targets are always the rows of the
  program's `SV_Target` signature elements. 221 programs enable targets with gaps (642 exports);
  their exports are still `mrt0..N-1`.
* **The colour block hands export k to the k-th enabled target.** The console graphics runtime
  (its PC build, read in Ghidra) makes SPI_SHADER_COL_FORMAT, the per-export format, from the
  shader's per-target channel mask and the pipeline's render-target formats: it walks the
  targets in order, skips those whose mask nibble is 0, and puts the format of each enabled
  target in the next export nibble, advancing the export index only for enabled targets. Export
  k's format is therefore the k-th enabled target's format: export k is that target's. (Mesa's
  driver for the same hardware family keeps CB_SHADER_MASK per target and compacts the export
  formats the same way; external, consistent, not the proof.)
* **The mask decides, not the pipeline's formats.** In the same runtime function a target the
  mask enables but whose render-target format is unknown still takes its export slot (it gets a
  16-bit format, not ZERO): the mapping depends only on the program's mask. A target the
  pipeline does not bind is written nowhere, as in D3D12 and Vulkan (a fragment output with no
  attachment is discarded), so routing by the mask alone is exact.
* **Channel nibbles.** In the store every nibble is 0 or 0xF: a target is written whole or not
  at all.

### Gap
`io::raise` turned `exp mrt<k>` into render target k, and the lowering wrote it to the
`SV_Target` element of row k. For a mask with gaps (targets 0, 2, 4), export 1 found no row and
was dropped, export 2 wrote target 2 with target 4's values, and target 4 was never written. The
native reader did not keep CB_SHADER_MASK.

### Fix
* `native.rs`: the stage data's CB_SHADER_MASK (`StageIo::Ps::cb_shader_mask`), and
  `color_target(mask, slot)`: the slot-th enabled target.
* `io.rs`: `Target::Color` holds the render target, resolved from the export slot through the
  mask. A colour export past the enabled targets, a colour export outside a pixel program, or a
  partial channel nibble is an unsupported-construct error (said, not guessed); the store has
  none.
* Translator version 18 (branches in flight use 16 and 17).

### Programs touched
The 221 pixel programs whose mask has gaps (the same count larp found). For the other 11,838 the
k-th enabled target is k: their translation is unchanged.

### Tests
* `native::tests::reads_pixel_io_and_applies_the_full_export_patch`: the mask is read at E+0x13c.
* `native::tests::colour_export_slots_count_the_enabled_targets`: mask 0x0F0F0F gives targets
  0, 2, 4 for slots 0, 1, 2 and none after.
* `io::tests::colour_exports_go_to_the_enabled_targets_in_order`: `mrt0..2` with mask 0x0F0F0F
  are targets 0, 2, 4; a dense mask keeps 0, 1, 2; too few targets or a partial nibble fail.
* `emit::tests::compacted_colour_exports_store_to_the_enabled_targets`: a synthetic pixel
  program with `SV_Target0/2/4` and mask 0x0F0F0F exporting 1.0, 2.0, 4.0 from `mrt0..2`: the
  emitted DXIL stores each value, all four channels, to its own target.
* `emit::tests::the_store_compacted_colour_exports` (ignored, a local tool over the read-only
  shader store; `XUMA_EXPORT_PROGRAM=<hash prefix>` for one program): checks the dense patch
  numbering of every pixel program, translates each program whose mask has gaps and checks that
  every target is stored. Run locally: 12,059 pixel containers, 221 with gaps, all 221 translated
  and checked; program 280967ad158cee0b stores SV_Target0, 2 and 4, four channels each.

### Audit of the other pixel-export paths (full-chain rule)
* **Depth, stencil, sample mask (`exp mrtz`).** Over the store, SPI_SHADER_Z_FORMAT and
  DB_SHADER_CONTROL take two shapes only: no `mrtz` export (10,889 programs), or depth alone
  (Z format 32_R, Z_EXPORT_ENABLE; 1,170 programs). No program exports stencil, a sample mask,
  coverage to mask or alpha to mask. In the 32_R layout the depth is channel 0, which the
  lowering writes to the `SV_Depth*` element (`lower.rs`, `Target::Depth`): conforming. The
  stencil (channel 1) and mask (channel 2) paths follow the GFX10 layout but no program of the
  store exercises them.
* **Export formats per target (open, sent to the integrator).** The console runtime does not
  export every target as 32-bit values. It picks one of the ten export variants per target from
  the target's format, its blend state and whether alpha is written (two tables in the same
  function, read in Ghidra):
  * RGBA16F, RGBA8 unorm/sRGB/snorm, RGB10A2 and R11G11B10F targets: always FP16_ABGR. The variant
    packs every channel with `v_cvt_pkrtz_f16_f32`, i.e. rounds toward zero to fp16, so an
    over-range value becomes 65504, never +Inf.
  * 32-bit formats: 32_R/32_GR/32_AR/32_ABGR.
  * 16-bit unorm, snorm and integer formats: UNORM16, SNORM16, UINT16 or SINT16, or 32-bit when
    alpha or blending asks for it.

  Our translation applies the 32_ABGR variant to every export and lets the host driver convert
  for the attachment. That is exact only if the host driver makes the same choice. AMD's
  compiler normally exports fp16 and 8-bit targets the same way (FP16 with round toward zero),
  but the offline compiler cannot take attachment formats, so this is **not proven**. It needs
  the installed driver (a GPU-side check; command in the report). If the host rounds to nearest
  or overflows to +Inf, an over-range HDR value (a specular highlight on eyes or glass) is +Inf
  on the host and 65504 on the console: a candidate for the glow. The exact fix would carry the
  console's export format per target (known only at pipeline creation) into the program, as a
  specialisation of the export, which is a pipeline-side contract change. Left to the
  integrator's decision once the GPU check is in.
* **Blend.** The export variant depends on blend state (above). Blend itself is pipeline state
  (render side, not this audit). With dual-source blending the runtime gives export 1 target 0's
  format; whether the title uses dual-source blending is not examined here.

## T3: TMin of a lifted ray query (proven, fixed)

### Console semantics (the console's inline traversal source, and its software node test)
* A triangle node test returns a miss for any hit at `t <= 0`: the hit is taken only when
  `t_num * sign(t_den) > 0`, and a NaN `t` misses.
* Box tests clip the ray to [0, TCurrent]: an interval starting at 0, ending at the extent; a
  child is kept when its entry is at most the extent. TMin is not given to the node tests.
* The traversal then accepts a triangle hit when `!(t < TMin || t >= TCurrent)`, TCurrent
  starting at TMax.
* So:
  * a TMin that is negative, zero or NaN bounds nothing (the bound is the node test's `t > 0`);
  * a positive TMin is the lower bound;
  * no candidate exists at all when TMax is NaN or not above that bound.

### Vulkan
Ray-query initialisation requires TMin and TMax to be non-negative, and TMin <= TMax; anything
else is undefined.

### Gap
The lift recovered TMin from the title's comparison and passed it, and TMax, as found.

### Fix
`rayquery.rs` `host_t_range` (the model) and `Lower::rq_inputs` (one definition for the lift and
its parity check), in integer tests on the float bits so no fast-math fold can change a NaN case:
* host TMin = TMin when `0 < bits <= +Inf`, else 0;
* when TMax is NaN or not above it, the query traces [0, 0] with instance mask 0: nothing found,
  every operand valid;
* the program-visible committed T of a miss is still the title's TMax.

### Left over
Equality edges: the console excludes `t == 0` and `t == TCurrent`, Vulkan includes them. The
host's own intersection arithmetic is not the console's (`t_num * rcp(t_den)`), so `t` itself is
not bit-equal there. An infinite TMax is passed as is: it is non-negative, which is what Vulkan
asks.

### Tests
* `rayquery_tests::a_ray_query_traces_the_t_range_the_console_accepts`: for 15 x 15 bounds
  (NaNs, infinities, signed zeros, denormals, negatives) and 13 values of t, the host range
  accepts exactly what the console accepts (equality edges excepted), and is always valid
  (non-negative, ordered, finite TMin).
* The lifted programs of the store still validate (`the_store_containers_lift_their_ray_queries`,
  with and without `XUMA_RT_PARITY=1`; results in the commit).

## T4: `v_rcp_f32` (proven, no change)

### Console
The title's code uses the hardware reciprocal: on pixel program 280967ad158cee0b the console
disassembler shows six `v_rcp_f32` and one `v_rcp_iflag_f32`. The hardware reciprocal is accurate
to 1 ULP and not always correctly rounded.

### Host
We lower `v_rcp_f32` to one `fdiv 1.0, x`. AMD's compiler for our card (offline, gfx1101) makes it
a single `v_rcp_f32`:
* on a synthetic compute program;
* on that program's translated SPIR-V from the current store: 7 `OpFDiv 1.0, x` became seven
  `v_rcp_f32`, with no division sequence.

The host therefore computes the hardware reciprocal itself. larp's correction to the correctly
rounded value fixed a host whose divide is not that instruction (NVIDIA). On AMD it would make
our result differ from the console wherever the hardware reciprocal is not correctly rounded:
not ported.

### Left over
* Whether the gfx11 reciprocal is bit-equal to gfx10's is not established; no reference states
  it.
* The installed driver's compiler may differ from the offline one. The GPU check is in the
  report.
* The console's fp32 denormal mode (FLOAT_MODE 0xC0: fp32 denormals flushed) is not declared in
  our SPIR-V (no `DenormFlushToZero`). That concerns every float instruction, not the
  reciprocal; noted for the integrator.

### Test
`emit::tests::a_reciprocal_is_the_hosts_hardware_reciprocal`: the lowering stays one
`fdiv 1.0, x` with no other float operation.

## T2: running minima in candidate callbacks of lifted loops (no exact form; lead's decision)

### The program (compute f22a76fcb967ee59, console disassembler)
* Five `image_bvh64_intersect_ray` walks; walks 2 and 3 have candidate code with running minima
  carried around the loop.
* In walk 2:
  * `v23 = v_min_f32(v23, t)` on the branch that does not commit;
  * `v32` takes `t` under `t < v32`, with a payload `v31` (a word loaded from the candidate's
    node, + 1);
  * commits go through `t < TCurrent` compares (`v24`, `v15`).
* Commit decisions read only the candidate itself (its flags and its t against the current
  committed T), so the final committed T is order-independent: the nearest qualifying candidate.

### What the console computes
* The console walks the structure nearest box first and prunes boxes and triangles at or past
  the current committed T (2.1 of the rt-interior audit; T3 above).
* Let T_f be the final committed T. Every candidate with `t < T_f` is seen: at any moment
  TCurrent >= T_f > t, so neither its boxes nor its triangle test prune it.
* A candidate with `t >= T_f` is seen only if it was tested before the commit that put TCurrent
  at or below its t.
* So the console's running minimum is:
  * the minimum over the candidates below T_f, when one exists: order-independent;
  * otherwise, the minimum over an order-dependent set S of candidates at or behind T_f,
    or the initial value when S is empty.

### Why no host form is exact
S depends on how the console's structure groups the triangles. Example: same triangles, same
ray, a front face F at t = 5 (its box entered at 4) and a committed back face H at t = 3 (box
entered at 2.5).
* A build that puts F beside a triangle G whose box is entered at 1 visits {G, F} first: F is
  tested before H commits, and the minimum is 5.
* A build that puts F beside H visits H first, commits 3, then prunes F (its box starts at
  4 > 3): the minimum stays at its initial value.

Both are structures the console builder can make from the same geometry (grouping is the
builder's choice). The host sees the same triangles and ray in both cases, and its structure is
built by the host driver (the title's builder is off by default), so no function of what the
host knows gives both answers. An exact result needs the console's own structure and order:
the software walk over the title-built structure for these loops.

### The forms
1. **As now (no clamp).** Equal to the console when a candidate lies below T_f; otherwise the
   minimum over what the host's order happened to show, which can change from frame to frame
   with the host's structure (the reported flicker).
2. **Keep the minimum only below the final committed T, else the initial value**
   (Victory 03cdd3b1 / Darner 33ceb0a). Order-free and deterministic. Equal to the console when
   a candidate lies below T_f, or when the console's order shows none behind it. Otherwise
   different: the initial value where the console has a value at or behind T_f. A payload kept
   with the minimum (`v31` with `v32`) must follow the same rule, or the pair becomes
   inconsistent: Victory's form clamps the minimum alone.
3. **The software walk for loops whose callbacks keep such minima** (the title's builder on for
   their structures, those loops not lifted). Exact, at the cost of the title's builder and the
   software walks.

Options 1 and 2 are approximations; option 3 is exact. None of them is implemented. Under the
full-chain rule (no silent approximation), option 2 can only be the lead's explicit decision.
