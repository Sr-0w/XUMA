# Fidelity: picture defects of the render core (xuma-render against vkback)

Owner: the fidelity agent (branch `xuma/fidelity-exposure`, from 7c6bcef, 2026-12-12). Scope:
the picture defects the cutscene runs xr80-xr89 show with correct geometry and animation, found
at their source. vkback showed these scenes correctly; it says what the title needs, never how.

Symptoms (xr89 contact sheet, seconds of the run):
- S1, washed or white frames: s144 (white veil), s150 (washed white), s204 (white glare), s222
  and s228 (pure white); xr80 s150.
- S2, skin nearly black while hair, glasses and clothes are lit: s162, s186.
- S3, purple fringes on clouds and a dark ground or water: xr80 s156.

## Summary

| Row | Mechanism | Status | Fix | Test |
|---|---|---|---|---|
| F1 | Placed views over GPU-written R32 textures read in R9G9B9E5 | fixed, validated on the GPU (xr90) | 5f82996 | `images::tests::a_written_r32_texture_lists_the_shared_exponent_format_its_views_read` |
| F2 | Exposure chain (metering, exposure pair, adaptation) | traced from the title's ISA; one white frame left (xr90 s228) | open | probe R2 |

## F1: R9G9B9E5 views over R32 textures the GPU writes

**Evidence (console semantics).**
- The placed view description of the console API carries its own format, the view's dimension
  and fields, the memory address and the memory's image layout; the resource argument is
  optional. A placed view therefore reads the bytes at its address in the format it names. The
  only physical constraint is the texel: the same bytes per texel read through the same tiling.
- R9G9B9E5_SHAREDEXP (format 67) is a 4-byte texel, like R32_UINT (format table in
  `frame::tiling::format`). The API lets no GPU work write it (no render target, no typed
  unordered view): a title that wants shared-exponent colour computed on the GPU stores the packed
  32-bit words through an R32_UINT view and reads them back in R9G9B9E5.
- The title does exactly that, in every run since the alias views exist: xr87 248, xr88 and xr89
  310 placed views of GPU-written textures not made (`placed_alias_views_not_made`), the first
  one `view [0x43 = 67, dim 4 (2D), ...] of written texture ... at 0xd5c090000`; all 16 rule-32
  lines of each run read `a view format outside the image's cast family (not made): ...
  format: E5B9G9R9_UFLOAT_PACK32 ..., listed [R32_UINT, R32_SFLOAT, R32_SINT]`. No other format is
  refused.
- vkback made its images `MUTABLE_FORMAT` with no format list (`imgmake.rs`): every format of the
  size class could be viewed, and these views were made. It showed the scenes.

**Gap.** xuma-render makes colour images mutable with a format list of their API cast family
(`images.rs` `view_formats`, so the driver keeps its colour compression). A GPU-written texture
of the R32 family is listed R32_UINT, R32_SFLOAT, R32_SINT; the R9G9B9E5 view the title asks for
is refused (rule 32) and the slot reads null: every texel of that lighting input reads zero.
Which pass reads it is not yet named (the probe trace does not describe placed texture views,
and the readers are compute work); dark skin with lit hair (S2) and a metering of a scene missing
a light term (S1) are what a zero HDR input gives, to be confirmed by run R1.

**Fix.** `images.rs` `reinterpreted_formats`: a texture the GPU writes (render target or unordered
access) whose cast family is the 4-byte raw-word family (R32) also lists E5B9G9R9, the only
4-byte format no GPU work can write. Other families keep their lists unchanged, so their
compression is unaffected; textures the GPU does not write are unchanged (their placed views
make their own textures). The view is then made by the ordinary path (one view per key, made
once), no copy, no new mechanism.

**Test.** `images::tests::a_written_r32_texture_lists_the_shared_exponent_format_its_views_read`:
every R32 family member lists E5B9G9R9, which has the word's texel size and layout; the other
families (RGBA16F, R10G10B10A2, R11G11B10, RGBA8, R16G16, R16, R8G8_B8G8) list nothing more.

## F2: the exposure chain (from the title's ISA)

What the title does, read from the console disassembly of its pixel and compute shaders (in our
words; hashes are the store's):
- **Metering.** A compute pass clears a histogram buffer (typed 4-component stores by thread
  index), a histogram pass reads the scene colour, bins luminance in shared memory and adds the
  bins to the buffer with buffer atomics (`buffer_atomic_add ... idxen`), and an average pass
  reads the bins (typed `buffer_load_format_x`), reduces them in shared memory and writes a 1x1
  metering texture (`image_store`) and a typed buffer. Other variants downsample the scene colour
  by pixel passes into 640x360 and 320x180 targets first (seen in xr80's probe: R16G16B16A16 2560x1440
  -> B10G11R11 1280x720 -> 640x360 -> ...).
- **Exposure pair.** A 3-vertex draw into a 1x1 R32G32B32A32_FLOAT target (two targets, read and
  written in turn from frame to frame). Its pixel shader (`00fae014`, `42ac930c` for a reset,
  `80946292` for the previous-value form) loads texel (0,0) of the metering (.y average, .w) and of
  the previous exposure (.y = EV), computes the target EV as log2(key / max(average, 1e-6)) or by a
  curve, adds a compensation sampled from a 4096-texel R32_FLOAT 1D curve, clamps it, moves the
  previous EV toward it by a clamped speed, clamps again, and writes (2^EV, EV, target EV,
  metering.w), plus two float4 to a typed buffer (format stores at index 0 and 1).
- **Divergence to white** therefore means a high EV: an average luminance read too low (a dark or
  zero metering input), not a NaN (every step clamps with `v_med3`, which the translator lowers
  with the console's NaN rule, `valu_tests::v_med3_f32_matches_rdna2_with_nan`). A scene cut that
  resets the pair (the reset shader) brings it back, as the runs show after each white stretch.

Our side, checked by reading: the pair is two render targets read through shader views of the
same textures (made once per key, no copy), the metering texture is an unordered-view texture of
its own image, the histogram buffer is ordinary title memory written by atomics; the full-screen
draw after a mesh draw sets its vertex state again (front.rs, the defect vkback once had here).
No defect of ours in this chain is shown by reading; F1 is a zero input upstream of the metering
and of the lighting.

## GPU runs asked of the integrator

- **R1 (decides F1, S1, S2).** The xr89 configuration (same save and timing, screenshots every 6 s)
  on a build with this branch. Pass: `placed_alias_views_not_made 0` and no `cast family` line in
  the log; s144-s228 compared with xr89's (skin lit in s162/s186; no white in s150, s222, s228).
  Also the frame time against xr89 (the listed format must not cost the R32 textures' compression
  noticeably).
- **R2 (only if S1 stays).** A probe frame inside a white stretch (xr89: about 145 s and 222 s)
  with `XUMA_PROBE_SHADERS=00fae014,42ac930c,80946292,647d1f74,bf7d40e7`: the exposure draws' and
  the metering passes' buffers at the draw, at the frame's end and one frame later. It tells
  whether the metering average is near zero (an upstream zero input: the luminance source) or
  sane (then the pair or its read).

## Results

- **xr90** (R1: local merge of 5f82996 and audit-memory 1b18789): 0 `cast family` lines (16 a run
  before); no crash, no device loss. S2 gone (skin and faces lit, s162-s192), S1 reduced to one
  white frame (s228, right after the dark loading shot at s222), S3 not seen (s204, s246: clouds
  and water clean). F1 was therefore the cause of S2, S3 and most of S1.
- Still open: s228 (R2 decides), and characters in a bind pose in s222, s234, s240 and s246 (in
  xr89 the same character walked with its arms down at s240): see R2.
- **xr91** (R2, one probe frame written, present 2079, then a driver crash): the frame is the
  sky shot before the dark shot and the white frame, a correct picture. The exposure draw's inputs
  as the GPU holds them: metering (4522.7, 7719.3, 10320.8, 0), so an average of 7719 in the
  title's physical units; exposure pair (1.3158e-4, -12.892, -12.892, 0), i.e. EV = -log2(7719)
  plus a compensation of +0.02 read from the 4096-texel curve (values near -0.495, written by
  the GPU), the current EV at its target; the typed buffer the draw writes is finite and the
  same at the draw and at the frame's end. The chain is coherent on a correct frame: no NaN, no
  stale pair, the curve is present. The white frame is therefore decided by its own inputs (and
  those of the dark shot before it), which R3 probes.
- **xr93** (5f82996 with the M18 crash fix only): the arms-out pose is in every run at the same
  moment (s219, s222), so not the memory merge; the arms hang about 30 degrees below the
  horizontal with relaxed hands, a real pose rather than the bind pose (R3 checks the bones).
  New in the fast montage s195-s210: black character silhouettes, untextured grey buildings, a
  coarse truck. The same run's log has the card memory full during it: heap 1 14361/14310 MB,
  texture copies 12207 MB in 1143 objects, 14564 allocations refused, and from that moment 27
  textures put off (`put_off 27`, `put_off_made 1`, room asked 26 refused 26). A put-off texture
  has no image; its views read null, which draws black (albedo) or unlit grey. R3 decides it
  draw by draw ("NO IMAGE" against filled images).
- **xr94** (R3 on integration d5be2fb; one probe frame written, present 2024): the frame is the
  beach shot (s204-s207 of that run), the character with the arms out.
  - Pose: the character is drawn by a position-only depth mesh shader over pre-skinned
    positions and a transform mesh shader; its bone palette buffer holds rotation rows far from
    identity (first row -0.979 0.116 0.084 -0.061, second -0.118 -0.982 -0.019 0.022): an
    animated skeleton, not the bind pose. The arms-out pose is the title's animation. Closed.
  - Exposure: metering (3388.4, 6975.7, 12807.9, 0), pair (1.416e-4, -12.786, -12.744, 0): EV
    moving toward its target -log2(6976) plus the compensation. Coherent again.
  - No black draw in this shot. The only views without an image in the frame are the title's
    null descriptors (resource 0, entries 0-4 of each dimension); no draw reads a put-off texture
    here. The montage's black and grey draws are not classified by this probe; the run's
    `put_off 13707, put_off_made 467` makes the memory cause the leading one (routed to memory).

## F3: character bodies in the bind pose (open, top priority)

Correction of the xr94 row above: a palette row far from identity does not prove animation (a
bind pose placed by one root rotation gives the same); what decides is whether the bones differ.
The lead reports the bind pose on every character body (arrest, prison, plane, beach) while faces
animate.

Path, from the console disassembly of the body skinning compute (`CS_PedStandardSkinning_N`, all
variants share it) and of its mesh readers (`MS_VS_PedTransformPreSkinD_*`):
- the constant buffer of table 1 record 8 gives the bone base (dword 12), flags selecting the
  bone index form (four 8-bit indices, or 32-bit indices masked to 12 bits; dword 13), and two
  heap indices: the vertex stream (dword 16) and the bone remap (dword 17);
- the remap is a typed buffer read from the resource heap at that index (a dynamic descriptor
  load, not a table view): remap[(bone & 0xfff) + base];
- the palette is table 0 record 1 (structured, 48-byte rows: three float4), read at the remap's
  result;
- the pre-skinned positions are stored through table 0 records 24 and 25 (the two pools) and read
  back by the transform mesh shaders through their tables.

Face expressions come from the blend-shape compute (`CSComputeSkinningPedBlendShapes*`), which
does not go through the bones: faces moving with rigid bodies means the bone stage gives every
vertex the same bone. Candidates, in order: the heap-picked remap reading zero or one value (its
heap entry, its typed decode from the raw view by the slot's stride word, or its bound), the
palette rows all equal, or the mesh reading a pool range the compute did not write this frame.
Probe R5 decides between them.

## F4: the dark shot's water renders black, and the white frame after it (open)

xr96 (R4, integration a8a1297): the five probe frames are presents 2184-2190, six frames of game
time (each probe frame slows the game to about 5 s a frame), all in the dark shot before the white
frame: the character on the left, everything below the horizon black.
- Below the horizon is water: one indirect draw of the water surface resolve writes the same
  G-buffer value (1.0, 0.969, 0.498, 0.502) at four points across it (depth 0.0017-0.0035); the
  class buffer there stays at its cleared 1.0 (water is not lit by the lighting tiles, which do
  run: 120 tile draws, 530,617 fragments).
- The water's lighting inputs are present: the screen-probe and lighting buffers hold 6-35 at
  the water points (about the sky's 6-23), and an R32 texture written in the same step as the
  scene colour holds shared-exponent radiance of 16-32 there.
- The scene colour of the water stays at 0.04-0.08 red, 0.09-0.19 green, 0.25-0.53 blue, against
  32-43 for the sky in the same frame: about 150 times darker. The water's composition does not
  add its reflection and scattering.
- Every frame of the shot runs the exposure reset shader (the EV snaps to the metering of a mostly
  black picture); the next shot then starts from that EV, white until it adapts. The white frame
  is a consequence of the black water: one defect, not two.
Next: probe R6 on the water's own passes.

### F3 so far (xr98, xr99)
- The remap view is R16_UINT: the probe prints view words in hex, `[39, 1, 1688, ...]` is format
  0x39 = 57 (the console header numbers DXGI formats as the PC does: R32_TYPELESS 39, R16_UINT
  57), 2126 elements of 2 bytes = 0x109c, the resource's width. The renderer's element (2) and
  bound are right. Read as u16 (xr99), its entries are dense indices, the same on CPU and GPU:
  the remap is not the cause.
- The palette rows are distinct bones.
- The skinning's outputs, from the program's used-resource list: two raw unordered views of the
  root-slot-0 table at dwords 192 and 200 (records 24 and 25, u7 and u8); its four stores take
  their descriptors at the table's bytes 0x300 and 0x320. Constant-buffer dword 16 is the heap
  index of the vertex stream it reads. Our translation keeps the stores (56 stores by physical
  address in its SPIR-V, at the address the slot's record gives).
- The probe's trace and watch read only the first records of each table (8 in the trace, 16 in
  the watch until 3dd6445), so records 24 and 25 and their writes never showed: the "no such
  view" and "last writer: none" lines of xr98/xr99 are that limit, not evidence. xr100 reads them.
