# G1: the console's legacy multiply as the hardware's own instruction (2026-12-07)

Performance audit G1 (branch xuma/performance-audit, `performance-architecture-audit.md`): the
translator spelled the console's `v_mul_legacy_f32` / `v_fma_legacy_f32` (D3D9 rule: a zero factor
of either sign gives +0, infinity and NaN included) as four instructions (a minimum of magnitudes,
a product, a compare, a select). gfx11 has the instruction (`v_mul_dx9_zero_f32`,
`v_fma_dx9_zero_f32`), and AMD's pipeline compiler makes it of one idiom (amdvlk issue 346):
`(b == 0 ? 0 : a) * (a == 0 ? 0 : b)` and `fma((b == 0 ? 0 : a), (a == 0 ? 0 : b), c)`.

## Probe (`vk-idiomprobe`, vkback/src/bin; RX 7800 XT, Windows driver)
Compiles each form, reads the driver's code (`VK_AMD_shader_info`), runs it over a grid (signed
zeros, ones, overflowing and underflowing factors, subnormals, infinities, NaN; addends +-0, 1.5,
-2.5) and compares every result with the rule spelled out on the same GPU (NaN with any NaN; every
other result bit for bit; the zero-factor `+0 + c` of the reference written in integers, because
the driver folds `0.0 + c` and `c == 0.0 ? 0.0 : c` to `c` even under `precise`).
* The idiom with plain factors: the hardware instruction, exact (mul and fma).
* A factor's modifier written as a float operation (`-x`, `abs(x)`) or as `0 - x`: not recognised;
  the driver folds the modifier into the selects and multiplies as IEEE does: -0 where the console
  gives +0. `a * (a == 0 ? 0 : b)` alone: not recognised.
* **The modifiers as integer operations on the sign bit** (`^ 0x80000000`, `& 0x7fffffff`,
  `| 0x80000000`): the hardware instruction with the VOP3 modifier (`-v1`, `|v1|`, `-|v1|`), one
  instruction, exact, for all 16 abs/neg combinations of mul and of fma, with and without the
  sources' integer flush to zero (the legacy multiply-add's FTZ).
* The hardware multiply-add gives +0 for `0 * x + (-0)` (IEEE, the console); the previous spelled
  form gave -0 there through the driver's fold (`legacy_mad_fuses_its_product_and_flushes_its_sources`
  documents it).

## Translator
`rdna::DX9_MUL` (vkshader emit/mod.rs, in `rdna::ALL`, part of the translation key through
`host_rdna`): on an RDNA host the legacy multiply and multiply-add are the idiom
(`Lower::dx9_operands`), the factors' abs on the sign bit (`fsrc_with`, `fabs_bits`; neg already
was, `fneg`). The static shortcuts (a factor proven finite, constants) are unchanged. A host whose
driver does not recognise the idiom runs the selects and the product as written (portable; a zero
factor's sign may then differ, as with `rdna::LEGACY`; `BOXON_RDNA_FLOAT` sets the bits).
Tests: vkshader's GPU tests of the legacy forms pass unchanged
(`legacy_multiply_zero_times_anything_is_plus_zero` with VOP2, VOP3, -a, |b|;
`legacy_mad_fuses_its_product_and_flushes_its_sources`; `rdna_forms_give_what_the_spelled_out_ones_give`).

## Offline measures
* Store census (console code, 25,889 containers, isa-disasm): legacy multiplies 5.95 M, 14.0 % of
  the instructions (mul 5.92 M, fma 24.7 k); with a modifier on a factor 1.64 % of them, all neg,
  no abs anywhere; time-weighted over the profile's heaviest compute programs: 4.79 %.
* Driver code of the 44 heaviest compute programs vk-xlcost can compile (20.6 ms of GPU a frame;
  9 others crash vk-xlcost with both translators, RT programs: not G1's): 693,395 -> 568,966
  instructions, **-17.9 % (time-weighted -16.0 %)**; 33,022 hardware legacy instructions, 167 with
  a modifier. Examples: a5dcdb5a 39,354 -> 32,616; a47d0bb7 33,635 -> 27,227; d0130073 38,504 ->
  31,778.
* Not measured: GPU time in the game (with pass B and G2, in one bake, lead 2026-12-07).
