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
