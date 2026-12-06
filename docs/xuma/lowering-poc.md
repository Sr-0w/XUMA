# Shader lowering PoC, step 2 of architecture C (2026-12-06, branch `xuma/lowering-poc`)

Step 2 of PLAN.md "Shader lowering redesign (architecture C)": the offline A / A+ / C comparison
of `shader-chain-study.md` section 8.6 on the seven compute programs a5dcdb5a, a47d0bb7, 2dc364df,
e8c96235, c4183d3c, f22a76fc, 6d7fe774. No bake, no game run.

**Short answer.** The redesigned lowering, emitted as DXIL (A+), is bit-exact on the level-1
harness and spirv-val clean, but it removes **1-8 %** of the wave32 instructions (best combination,
per program), not the 25 % of the study's criterion. SGPRs stay at the ceiling. The study's two
largest estimates do not hold at wave32 on the real driver:
* the instruction ratio to the console is **1.63-1.97** at wave32 on the heavy non-RT programs
  (2.83 on e8c96235), not 2.06-2.28 (those were RGA wave64 counts);
* the legacy multiplies are not removable by a finiteness analysis: **85-90 % of their factors
  come from memory** (buffer, constant-buffer and texture loads), which no static analysis can
  prove finite; each costs 3 instructions more than the console's one (`v_min` of magnitudes,
  `v_cmp`, `v_cndmask`) and that form is already minimal for the exact D3D9 rule;
* wave-wide (uniform) branches, done with the existing `structure_wide` machinery, make the code
  **larger** (+15-75 %): past a wave-wide branch the lane no longer knows its EXEC bit, so every
  vector instruction is guarded again. A region-based form fixes part of it, not enough.

C (a direct SPIR-V backend) was not built in this step (see "C" below). The decision rule of
section 8.6 ("the redesign at all if the instruction ratio drops >= 25 % on a5dcdb5a/a47d0bb7 at
wave32, or SGPRs fall below the ceiling with spills gone") is **not met** by A+.

## What was built (switches, default off)

`XUMA_LOWER` (bits; `emit::lowering()`, `emit::with_lowering` per thread; in the translation
fingerprint only when set). Unset, the translation is byte-identical to today's (checked on the
seven programs: DXIL and meta identical before and after the branch).

| bit | name | what (study item) | where |
|---|---|---|---|
| 1 | NO_DIAG | no past-the-window counter (two atomics, two stores and a branch per by-address access) in production shaders; the access still reads zeros / drops its write (S6) | `lower.rs` `memory` / `count_past` |
| 2 | FINITE | finiteness analysis of the legacy multiplies' factors over the whole module (joins by fixed point, register round trips through `i32` joins, sign-bit integer ops, conversions from integers, saturate, sin/cos, fract, rounding, exp2 of small values, products and sums of bounded values); drops the zero test (both factors finite) or tests one factor (one finite) (S1) | `bitcode/finite.rs`, `lower.rs` `note_legacy` |
| 4 | REGIONS | runs of VALU instructions under one lane guard lowered as one `if (guard)` region, the VGPRs they write joined after it, instead of a select per written dword; SALU, SMEM, `s_waitcnt`-like and compares of values from before the region are lowered in the region's head (S2) | `lower.rs` `region_inst`, `region_eligible`, `close_region` |
| 8 | WAVE | every branch on a lane mask with a known wave-wide meaning taken by the whole wave (`widen` seeded with all of them) where the host's wave is the console's (S5) | `emit/mod.rs` `emit` |

Tools: `translate/src/bin/lowering-poc.rs` (translates per `XUMA_LOWER` value, module census,
FINITE counts, WAVE outcome; `XUMA_FINITE_WHY=1` prints why factors stay unproven);
`vk-xlcost` now reads the code of the run's own pipeline (console wave size, layout, patches)
through `VK_AMD_shader_info` where the driver gives no internal representation (AMD Windows), with
the driver's register statistics (`XUMA_SHADER_INFO`, set by the tool only; `Dev` enables the
extension only then). This is the gfx1101 ISA at wave32 the run gets; RGA compiles the same SPIR-V
at wave64 (it has no subgroup-size input: checked, its code uses `s_*_b64` EXEC operations).

## Measurements

RX 7800 XT (gfx1101), AMD Windows Vulkan driver, installed dxil-probe; instruction counts exclude
`s_delay_alu`, `s_nop`, `s_clause` and other scheduling hints (not translation overhead, study
8.1). Waves per SIMD at wave32 from VGPRs (1,536 per lane, granule 24, cap 16). "spills": SGPR
spill traffic to VGPR lanes (`v_writelane`/`v_readlane`). Console: GFX10 disassembly, same count.

### Per program: A vs A+ (NO_DIAG + FINITE + REGIONS = 7) vs A+ with WAVE (15)

| program | console | A | A+ (7) | change | A+ WAVE (15) | VGPR A / A+ | SGPR A / A+ | lane spills A / A+ | waves A / A+ |
|---|---|---|---|---|---|---|---|---|---|
| a5dcdb5a | 19,169 | 33,767 | 31,502 | -6.7 % | 39,262 | 216 / 174 | 107 / 107 | 1,463 / 1,022 | 7 / 8 |
| a47d0bb7 | 17,848 | 29,129 | 28,839 | -1.0 % | 37,757 | 160 / 160 | 107 / 107 | 630 / 733 | 9 / 9 |
| 2dc364df | 1,872 | 3,139 | 2,907 | -7.4 % | 3,613 | 95 / 71 | 95 / 94 | 0 / 0 | 16 / 16 |
| e8c96235 | 4,649 | 13,134 | 12,066 | -8.1 % | 13,932 | 168 / 145 | 107 / 107 | 293 / 311 | 9 / 9 |
| c4183d3c (wave64) | 2,331 | 4,586 | 4,309 | -6.0 % | (not taken: needs 64-lane host waves) | 158 / 144 | 106 / 106 | 36 / 36 | 9 / 10 |
| f22a76fc | 3,759 | 7,072 | 6,759 | -4.4 % | 9,927 | 107 / 104 | 86 / 82 | 0 / 0 | 12 / 12 |
| 6d7fe774 | 8,863 | 15,098 | 14,409 | -4.6 % | 26,303 | 128 / 123 | 107 / 107 | 79 / 50 | 10 / 10 |
| f22a76fc lifted (`BOXON_HW_RT=1`) | - | 3,641 | 3,640 | 0 % | - | 86 / 86 | 69 / 69 | 0 / 0 | 16 / 16 |
| 6d7fe774 lifted (`BOXON_HW_RT=1`) | - | 9,692 | 9,680 | -0.1 % | - | 116 / 116 | 107 / 107 | 9 / 9 | 12 / 12 |

Scratch: a47d0bb7 48 bytes in A, 0 in A+; a5dcdb5a 0 in A, 48 in A+ (stack spills of a few
dwords). spirv-val (`--target-env vulkan1.3`): every SPIR-V of every variant clean (7 x 7, and the
lifted forms). Every variant translated all seven programs.

### Each switch alone (instructions, wave32)

| program | A | NO_DIAG | FINITE | REGIONS | WAVE |
|---|---|---|---|---|---|
| a5dcdb5a | 33,767 | 33,767 | 33,159 (-1.8 %) | 31,667 (-6.2 %) | 47,078 (+39 %) |
| a47d0bb7 | 29,129 | 29,129 | 28,931 (-0.7 %) | 28,995 (-0.5 %) | 45,899 (+58 %) |
| 2dc364df | 3,139 | 3,139 | 3,111 (-0.9 %) | 2,939 (-6.4 %) | 4,277 (+36 %) |
| e8c96235 | 13,134 | 12,184 (-7.2 %) | 13,130 | 12,741 (-3.0 %) | 14,712 (+12 %) |
| c4183d3c | 4,586 | 4,586 | 4,556 (-0.7 %) | 4,355 (-5.0 %) | (not taken) |
| f22a76fc | 7,072 | 6,764 (-4.4 %) | 7,072 | 7,062 (-0.1 %) | 10,739 (+52 %) |
| 6d7fe774 | 15,098 | 14,563 (-3.5 %) | 15,081 (-0.1 %) | 15,057 (-0.3 %) | 28,092 (+86 %) |

So the gain is carried by **REGIONS** on the guard-heavy programs (a5dcdb5a: `v_cndmask` 5,587 ->
3,591, VGPRs 216 -> 174, one more wave per SIMD, lane spills -30 %; 2dc364df, c4183d3c, e8c96235
VGPRs -14 to -25 %) and by **NO_DIAG** on the by-address programs (e8c96235, f22a76fc,
6d7fe774: atomics 199/188/415 -> 5/6/9 in the module). **FINITE** gives under 2 %, **WAVE** is a
regression.

RGA 2.15 (`-s vulkan -c gfx1101`, its default wave64; the same SPIR-V), A -> A+ (7), instructions
without scheduling hints / `v_cndmask` / lane spills:

| program | A | A+ | change |
|---|---|---|---|
| a5dcdb5a | 39,478 / 5,860 / 2,011 | 37,867 / 3,780 / 2,050 | -4.1 % |
| a47d0bb7 | 34,443 / 3,502 / 1,022 | 34,135 / 3,290 / 1,147 | -0.9 % |
| 2dc364df | 3,714 / 502 / 0 | 3,406 / 303 / 0 | -8.3 % |
| e8c96235 | 17,467 / 2,306 / 510 | 16,510 / 1,965 / 667 | -5.5 % |
| c4183d3c | 4,549 / 646 / 8 | 4,272 / 354 / 14 | -6.1 % |
| f22a76fc | 8,259 / 875 / 12 | 7,911 / 878 / 4 | -4.2 % |
| 6d7fe774 | 17,789 / 1,578 / 408 | 17,098 / 1,557 / 420 | -3.9 % |

Same direction and size as the driver's wave32 code; wave64 inflates every count (study 8.1).

### Why FINITE proves so little

Of the legacy products the lowering still tests after its local check (2,153 in a5dcdb5a, 2,136 in
a47d0bb7), FINITE proves both factors finite in 0-40 and one factor in 160-410. The unproven
factors' first unbounded value (`XUMA_FINITE_WHY`, seven programs): raw buffer loads 2,046,
reciprocal square roots 1,472, constant-buffer loads 1,395, texture samples 1,063, divisions 672,
16-bit float conversions 311, square roots 212, logarithms 109, other loads ~200. Loaded values are
title data: no static proof is possible, and a run-time proof (a uniform test of a constant-buffer
value) still needs the compare and select the rule needs. The study's estimate (S1: 2-5k per heavy
program) assumed provable sources (unorm/snorm formats, clamps); the formats are in descriptors
read at run time, not in the code. What remains is irreducible without a hardware instruction the
driver exposes (`v_mul_dx9_zero_f32` on RDNA3; no SPIR-V or DXIL route, study S1).

FINITE also follows the open reference of shader-harness.md (finding 4): where it makes a product
plain, a zero product of two finite factors may come back -0 where today's full form gives +0,
exactly as today's RDNA form already does for the factors it proves finite (`rdna::LEGACY`:
"a zero may have the other sign"). On RDNA hosts only. So FINITE is bit-exact to A on every
non-zero result and on every case the level-1 tests check, but not on the sign of such zeros; it
should not be merged before the console's answer to finding 4 is measured.

### Why WAVE grows the code

`structure_wide` keeps the console's wave-wide branch, but then the lane learns nothing about its
own EXEC bit from the way the wave went, so every vector instruction in the branch carries the
guard again (module guard selects 2,677 -> 11,627 on a5dcdb5a) and wave loops run all lanes with
per-instruction guards. With REGIONS the selects fall back (11,627 -> 1,560 in the module) but the
code is twice wrapped (a uniform branch, then a per-lane `if`), with more EXEC operations and
branches (a5dcdb5a: 495 -> 744 EXEC operations, 693 -> 1,462 branches), VGPRs up to 256 with
scratch, and 5 waves instead of 7. Doing S5 right needs the structuriser to carry the lane's bit
into a wave-wide branch (inside `if (any(c))` the lane's EXEC is `c`: the per-lane `if (c)` region
and nothing more), i.e. a change to `structure.rs`'s path conditions, not a lowering switch.

### Bit-exactness

* Level 1 (every vkshader test module with a Vulkan run, `XUMA_SHADER_HOSTS=vulkan`): 362 passed,
  0 failed, 7 ignored for `XUMA_LOWER` = 0, 1, 2, 4, 8, 7 and 15 each. Two new edge cases
  (valu_tests): `a_region_of_several_writes_keeps_the_old_values_outside` (a region with several
  writes, a register written twice, SALU and `s_nop` inside, values read after it) and
  `legacy_products_of_factors_finite_across_a_join` (factors finite only across a join, second
  factor over zeros, infinities and NaNs; the -0 of finding 4 accepted for finite pairs only).
* The seven programs themselves: **not run**. Level 2 (dispatch replay with captured inputs,
  shader-harness.md) does not exist yet, and a synthetic dispatch of these programs needs typed
  views at the heap slots their own descriptor records name, which level 1 cannot build. Their
  bit-exactness rests on the family tests above.
* Two failures found and fixed during the PoC: a region could not open where the lowering cannot
  form the guard (now: the instruction as without regions); FINITE rewrote the spelled-out
  (non-RDNA) form, whose contract has no sign freedom (now: RDNA hosts only).

## C

Not built in this step. A direct SPIR-V writer for the lowering's module (all `dx.op` calls these
seven programs use, handles in vkback's descriptor-buffer and BDA layout of contract C7, the
structurizer for its CFG shapes) is the study's 2-3 weeks (section 5.2); with A+ at 1-8 %, and
the study's estimate that SPIR-V-only items (trinary min/max, float LDS atomics, float controls)
are a few percent more, C cannot reach the 25 % threshold on these programs either. Its case stays
the maintenance one of sections 1-7, not instruction count.

## What remains for an in-game GPU A/B

Static counts are not time. Worth one grouped A/B (gpuprof, bench save) with the next re-bake:
REGIONS (VGPR drop and one more wave on a5dcdb5a; fewer selects) and NO_DIAG (atomics and their
branch gone from every by-address access), `XUMA_LOWER=5`. Not FINITE (finding 4 first), not WAVE.

## Ready to merge with the next re-bake

The switches, default off (byte-identical translation when unset; the source hash changes, so the
merge itself re-bakes once, as any translator change). Turning on `XUMA_LOWER=5` (NO_DIAG +
REGIONS) is a translation change: STRICT validation and the console comparison after the bake.
NO_DIAG removes a rule-32 diagnostic from production shaders: the past-the-window count then needs
a diagnostic translation (`XUMA_LOWER` without bit 1) to be read again.

## Data

Scratchpad of the PoC session (`poc/`): `in/` (the seven containers), `M2/` (per variant: DXIL,
meta, SPIR-V, driver ISA, spirv-val, `xlcost.tsv`; `census.tsv`, `isa.tsv`), `M3rt/` (lifted
forms), `rga/`, `isa.py`, `con.py`, `measure.sh`. Only counts are reported here (no title code).
