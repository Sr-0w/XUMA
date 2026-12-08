# G2: existing RDNA semantics for the z3 PoC (2026-12-08, short audit)

The question: can an existing open model give `g2smt.rs` the instruction semantics it lacks
(float arithmetic, cross-lane operations, EXEC, scalar spills, operand modifiers) rather than
writing them by hand? Checked through the repositories themselves (licence, content, ISA
generation); nothing was taken.

| Source | Licence | ISA | What it holds | Use for z3 |
|---|---|---|---|---|
| tinygrad `test/mockgpu/amd` (`emu.py`, `pcode.py`) and `renderer/amd/generate.py` | MIT | RDNA3, RDNA4, CDNA (no RDNA2) | AMD's pseudocode per instruction, parsed from the ISA PDFs (encodings from AMD's XML), compiled to tinygrad UOps; `_pcode_fixes` lists where AMD's pseudocode is wrong. Cross-lane operations (DPP, permlane, readlane), EXEC and modifiers are in the emulator's Python, not in the pseudocode. | Best candidate: a UOp to SMT-LIB writer over its pseudocode parser. RDNA2 needs its PDF fed to the generator. |
| Qazalin/remu | none found | RDNA3 | Rust emulator, formerly tinygrad's CI | Not reusable: no licence. Reading only. |
| gem5 `src/arch/amdgpu` | BSD-3-Clause | GFX9 (Vega, GCN family: wave64, no wave32) | C++ execute() per instruction | Reference for VALU float details only; a manual port, and GCN differs from RDNA2. |
| NaviSim | (not found public) | RDNA1/RDNA2 per its paper | built on MGPUSim (sarchlab/mgpusim, MIT, GCN3) | Not available to check. |
| GPUOpen isa_spec_manager + machine-readable XML | MIT | RDNA2 XML exists | Encodings, operands, types; its `Expression` elements describe encoding conditions, not semantics | Operand types and decoding only (we decode already). |
| Sail / Isla | (no AMD GPU model found) | — | — | None. |

## What it means

* **No RDNA2 semantic model exists ready to use.** tinygrad has the most usable machinery: an
  MIT-licensed pseudocode parser and generator, whose own fix list shows AMD's pseudocode is
  not exact everywhere.
* **The parts G2 needs most are outside any pseudocode.** Cross-lane operations, EXEC (lane
  masking, `v_writelane` ignoring it), the denormal mode and operand modifiers are the
  emulators' own code. They would be written and checked by hand in any case.

**RDNA2 against RDNA3, where it matters here:**
* RDNA3 adds VOPD dual issue, WMMA and `s_delay_alu`, and changes some encodings (VOP3P, DPP8
  forms) and the float defaults its emulator assumes (DAZ and FTZ). The pseudocode of the
  instructions that do exist in both is mostly shared, but this is not proven per instruction.
* **The float mode is per program on RDNA2** (`COMPUTE_PGM_RSRC1.FLOAT_MODE`), which the PoC must
  read rather than assume. Today a subnormal operand is left free.

**Validation is the cost.** The machine is an RDNA3 card (RX 7800 XT), not RDNA2, so no external
model can be checked on RDNA2 hardware here. The available check is differential: the SMT
encoding of an instruction against our translator's own tested lowering (the `valu_tests`
vectors) on random and edge inputs (NaN, signed zeros, subnormals, overflow). An instruction
enters the PoC only once it agrees on all of them; until then it stays a free variable.

## Recommendation

Keep `g2smt.rs`'s own small model, extended instruction by instruction, each one checked
against the translator's lowering as above. Use tinygrad's RDNA3 pseudocode (MIT, with its
attribution) as a reference when writing each one, not as a dependency. Start with what the
refusals hit:
* the float compares' denormal mode, read from the program;
* `v_max`, `v_min`, `v_med3`, `v_mul`, `v_add` and `v_fma` in f32;
* `v_bfi` and `v_lshl_or`;
* `v_readlane` and `v_readfirstlane` with a uniform result.
