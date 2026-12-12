# Shader translator conformance suite (branch `xuma/shader-conformance`)

A differential suite for the shader translator (`runtime/greenfield/vkshader`): HLSL whose meaning
is known is compiled by the console's compiler and by the PC compiler from the same text; the
console container is translated and run on the chain XUMA runs; the PC program is the reference.
Every word every thread wrote is compared. It finds translation errors and unsupported console
code; each error fixed has a regression test that needs no fixture.

State of this document: 2026-12-12, first whole runs on the RX 7800 XT. Numbers under "Results"
are from the last run named there.

## What it is made of

| Part | Where | What |
|---|---|---|
| Corpus | `runtime/greenfield/vkshader/conformance/*.conf` | The cases, as text: one file per family, read when the test runs (a new case needs no rebuild) |
| Runner | `runtime/greenfield/vkshader/src/emit/diff_tests/conf_tests.rs` | Compiles (or reads fixtures), translates, runs on every backend, compares, reports |
| Regressions | `.../diff_tests/conf_fix_tests.rs`, `spill.rs` tests, `wave64_tests.rs` | Hand-written console programs for the errors found: no compiler, no fixture |
| Fixtures | outside the repository (`XUMA_CONF_FIXTURES`) | The console and PC containers of each case, named by a hash of the exact source and flags |

The test modules are declared from `diff_tests.rs` (a `*_tests.rs` module): the translator's source
hash, which keys the shader cache, does not change with the suite.

### A case

Thread `N` (0..255: 2x2 groups of 8x8 threads, one console wave of 64 per group) reads four input
dwords from a raw buffer (`FA`, `FB` floats; `IA`, `IB` integers) and writes up to 16 dwords with
`OUT(slot, value)`. The environment every case sees (one root signature, 16 user-data dwords: the
console's registers exactly):

* root constants `ku` (the input set, 5) and `kf` (0.75, -1.5);
* a table of eleven views: two raw buffers, two 8x8 RGBA32F textures, a typed and a structured
  buffer, a cube, and the input buffer again as `R8G8B8A8_UINT`, `R8G8B8A8_UNORM` and `R16_FLOAT`;
* a table of three samplers (point clamp, linear wrap, comparison) and two immediate samplers;
* a table of five UAVs: two raw buffers, an RGBA32F and an R32_UINT texture, an RGBA16F buffer;
* a root constant buffer and a root raw buffer.

Input sets (`variants`): 0 and 1 are every pair of 16 edge values (floats: zeros, ones,
denormals, the largest finite, infinities, a NaN, the integer conversion bounds, the half
conversion bounds and ties; integers: shift counts, sign bounds, carries); 2 and above are
ordinary numbers.

The file format (`conf_tests::parse`): `case <name>`, then `flags`, `variants`, `wave`, `spill`,
`rest <tol>`, and either `pre`/`f <tol> <expr>`/`u <expr>` lines (one output slot each) or a whole
program between `hlsl` and `end` with `slot <tol> <label>` lines.

### Comparison

| Tolerance | Meaning | Used for |
|---|---|---|
| `bits` | the same bits | integers, bit casts, loads and stores, control flow |
| `ulp0` | the same bits, or two NaNs | what IEEE 754 defines exactly: add, subtract, multiply, divide, roundings, min/max, comparisons' selects, conversions |
| `ulp<n>` | within n representable values (a zero of either sign for n > 0) | square root, reciprocals (Direct3D: 1 ulp), fused forms |
| `rel<e>` | relative difference, zeros of either sign | exponentials, trigonometry, filtered samples |
| `abs<e>` | absolute difference | inverse trigonometry (each compiler expands it into its own polynomial; the console's is within 7e-5) |

The PC program runs on the hardware adapter and, where the case does not depend on the wave's
shape, on WARP. A result within tolerance of the hardware reference is `equal`; one that is only
within tolerance of WARP's is `equal-warp` (the two PC implementations differ there and ours is one
of them: e.g. unordered float comparisons, which the PC hardware driver folds); anything else is a
mismatch. The report also counts the words where the two references differ from each other.

### Where the PC is not the reference

The console compiler does not always emit what the PC compiler does for the same HLSL; the
translator's contract is the console code. Found so far, and how the corpus handles each:

| HLSL | Console code | Corpus |
|---|---|---|
| `-a` | `0 - a`: +0 stays +0, a denormal is flushed | `0 - a` on the edge sets; `-a` on sets without zeros' signs at stake (`ulp1`) |
| `sign(a)` | compares unordered: a NaN has a sign | sets without NaN |
| `sin`, `cos` | turns (`v_sin_f32` of `a / 2pi` reduced): `sin(-0)` is +0 | `rel` (zeros of either sign) |
| `asin`, `acos`, `atan` | the compiler's polynomial, within 7e-5 absolute | `abs1e-4`, `rel1e-3` |
| `float(half * half)` without the strict flag | fused in 32 bits (`v_fma_mix_f32`): not rounded to 16 bits | strict cases compare; the ordinary-number case documents it |
| unsigned division by zero | a reciprocal sequence; not all ones | not in the corpus |
| `a * b + c` without the strict flag | either compiler may fuse | only in the strict case (`ulp1`) |

The console's float mode (from the register state the console's second back end writes for the
same programs): 32-bit denormals flushed on input and output, 16- and 64-bit denormals kept,
rounding to nearest even for every width, DX10 clamp.

## How to run

```
cd runtime/greenfield
GLSLC=<glslc.exe> cargo test --release -p xuma-vkshader --target-dir ../target-gf -- \
    --test-threads=1 --nocapture conf_tests::conformance
```

* `XUMA_CONF_FIXTURES=<folder>`: the fixtures. A case without its fixture is reported "no
  fixture" and does not fail the run.
* With `BOXON_CONSOLE_DXC=<the console compiler>` (and a PC `dxc.exe`: `BOXON_PC_DXC`, else the
  newest Windows SDK's) a missing fixture is compiled and stored: that run regenerates them. A
  compiler that does not finish in a minute is stopped (one case's loop was unrolled without end).
* `XUMA_CONF_ONLY=<substring of family/name>`, `XUMA_CONF_REPORT=<tsv>` (one line per case: setup,
  instructions, words, reference differences, D3D12, Vulkan, WARP, the console instructions it
  has), `XUMA_CONF_KEEP=<folder>` (sources, containers, translated DXIL), `XUMA_CONF_LOCK=<file>`
  (no case starts while it exists), `XUMA_CONF_GPU=0` (the translation runs on WARP only).
* Without a GPU: `conf_tests::the_corpus_translates` (every fixture translates for both hosts'
  conventions), `the_corpus_parses`, and the regression tests' structural checks.
* `conf_tests::the_corpus_against_a_store` (`--ignored`): the console instructions of a store of
  title programs (read-only) against the corpus's: coverage by instruction name and by count.

Safety: a translation runs on WARP before the GPU where WARP takes it; a translation that fails
there is not run on the GPU (a device lost on the GPU is lost for every process using it).

## Backends

| Label | Program | Where |
|---|---|---|
| reference | the PC compiler's DXIL | D3D12, hardware adapter; WARP |
| `vulkan` | the translation with vkback's host conventions, through dxil-spirv | the Vulkan test host (`vkback::shtest`): the chain a run uses |
| `d3d12` | the translation with the D3D12 host's conventions | D3D12, hardware adapter (and WARP first) |

## Results (2026-12-12, RX 7800 XT, console compiler of 2026, 24 to 49 s a run)

96 cases, 8,203 console instructions of 269 different names, 1,776,384 words compared per backend.

| Family | Cases | What | Vulkan | D3D12 |
|---|---|---|---|---|
| `float` | 14 | IEEE arithmetic on every pair of edge values, roundings, roots, exponentials, trigonometry, vectors, comparisons, the non-strict forms | 14 equal | 14 equal |
| `int` | 11 | arithmetic, division, shifts, bit counts, 64-bit and 16-bit integers, bit fields, selects | 11 | 11 |
| `conv` | 9 | float to integer and back, halves (bits, exact arithmetic, rounding), doubles, bit casts, minimum precision | 9 | 9 |
| `flow` | 16 | per-lane branches and loops, switches, breaks, nested loops, early returns, uniform branches, loads and stores in loops, local arrays | 16 | 16 |
| `wave` | 9 | reductions, prefixes, lane reads (constant, uniform, per lane), ballots, quads, under branches and in loops, products | 8, 1 refused (known) | 8, 1 refused |
| `mem` | 17 | raw, structured, typed and constant buffers, reads and stores past the end, shared memory (also structures, 16-bit), atomics (shared, buffer, texture), constant tables, sizes | 17 | 15, 2 known (test host) |
| `tex` | 9 | loads, point and linear sampling, address modes, gradients, gathers, comparison sampling and gathers, cubes, textures and samplers picked per thread | 9 | 9 |
| `desc` | 2 | buffers and textures picked per thread from a table, their sizes | 2 | 2 |
| `spill` | 2 | root signatures past the 16 user-data registers | 2 | 2 |
| `rt` | 7 | ray queries from the console's traversal source: translated only | 7 translated, 0 of 8 loops lifted (known) | - |

The crate's other tests after the fixes (410 with the suite's): 392 pass, 11 ignored tools; the
tests that fail did before this branch with the current console compiler (below, "Open").

### Coverage of the title's console instructions

`the_corpus_against_a_store` on the local store (25,945 containers, 44.0 million instructions of
412 names): the corpus's console code has 242 of the names, 93.2 % of the instructions by count;
with the hand-written tests of the crate (every instruction a test lowers, `XUMA_CONF_SEEN`) 323
of the 412 names, 98.5 % of the instructions. The 22 names with 1,000 instructions or more that no
test ran were listed by the tool; `conf_fix_tests.rs` now runs `v_cvt_f32_ubyte2/3`,
`v_cvt_pkrtz_f16_f32`, `v_fmaak_f32`, `v_cmpx_{lg,eq,ge,le,neq}_f32`, `v_cmp_le_i32`,
`s_cmp_{gt,lt}_i32`, `s_cmp_le_u32`, `s_cmp_eq_u64`, `s_bfm_b32` against CPU references. Still
run by no test: `s_buffer_load_dwordx2`, `buffer_load_format_xyz`, `buffer_store_format_xyzw`,
`tbuffer_load_format_xyz`, `image_sample_b`, `v_cvt_pk_u8_f32`, `v_interp_p1ll_f16` (pixel
stage).

## Translation errors found and fixed

Each has a regression test written by hand (no fixture): `diff_tests/conf_fix_tests.rs` unless
said.

| # | Error | Root cause | Fix | Test |
|---|---|---|---|---|
| 1 | Every program of a root signature past 16 user-data dwords refused; one reading a spilled root view and a group id would have mixed them | The console keeps the parameters below index 16 in registers and spills the rest; the group ids follow the user registers (s15, s16) and a spilled dword's entry value was named by its index (s16) | A spilled dword's entry register is 8 above its index (`spill::entry_sgpr`); `is_spilled` (root views by address) only when no parameter is in a register | `spill.rs` `a_spilled_dword_is_never_a_system_registers`; `spill` family |
| 2 | Device lost (D3D12 and Vulkan) by a constant-buffer load | A constant buffer read at a per-lane index under EXEC loads in every host lane; a lane left out indexed with what its register held (loaded data after a loop); a root constant buffer has no bound | Such a lane reads row 0 (one select per guarded load) | `a_masked_constant_buffer_load_does_not_index_with_a_lane_left_out`; `mem/constant buffers` |
| 3 | 16-bit float results one step low | The console rounds 16-bit results to nearest even; the host's `f32tof16` rounds toward zero (AMD, NVIDIA); the exact rounding was an off-by-default switch | Always the exact rounding (`f16_nearest`, rewritten: the 32-bit addition of a power of two 13 binades above the value rounds it to a half's last place, ties to even; 13 host operations where the switch's form took 25) for `v_cvt_f16_f32`, 16-bit arithmetic, packed forms, `v_fma_mix*_f16`, 16-bit interpolation; `BOXON_F16_NEAREST` removed | `a_float_converts_to_16_bits_to_nearest_even`, `wave64_tests::a_16_bit_sum_rounds_to_nearest`; `conv` halves |
| 4 | `WaveReadLaneAt` with a per-lane index read 0 in half the lanes | The console's loop for it reads lanes that left the loop (`v_readlane` ignores EXEC); `scalar_splits` takes such a loop wave-wide, but a loop of one block had an empty region (a block post-dominates itself) | The closing block is in its loop's region (`lane_regions`) | `a_lane_read_in_a_loop_reads_lanes_that_left_it`; `wave/prefixes and lanes` |

| 5 | A mesh program drew part of its triangles (`diff_tests` "grid through shared memory", D3D12) | The console runs a mesh group as one lane per output; the current console compiler's containers hold the HLSL thread count (32 for 36 vertices and 64 primitives) and the translation ran that many lanes | The group's lanes are the largest of the thread count and the two output maxima | `diff_tests::translated_mesh_shaders_draw_as_pc_ones` (needs the console compiler) |

Console code that was refused and now translates: 64-bit float arithmetic, conversions and
compares (`doubles_multiply_and_add`, `conv/doubles`); `image_sample_d_o`, `image_sample_c_lz_o`,
`image_gather4_c_lz(_o)`; a cube's size from its descriptor; `WaveActiveProduct`; the float
exclusive prefix sum.

Every one of these changes translations: **the translator's version must be bumped at
integration** (it is not on this branch).

### Effect on the store's translations

`conf_store_tests::the_store_translated` translates every container of the local store with
vkback's conventions and lists a hash and the size of each translation;
`the_translations_of_two_builds_compared` compares two lists. The translator before this branch
against this branch, then this branch with one fix left out (`XUMA_CONF_WITHOUT`, test builds
only):

| Build | Translations changed (of 25,750 translated) | DXIL of the changed ones |
|---|---|---|
| every fix | 12,390 | 649.5 MB to 661.6 MB (+1.9 %) |
| without the 16-bit rounding (3) | 3,035 | 383.2 MB to 380.9 MB (-0.6 %) |
| without the loop region (4) | 12,058 | +2.3 % |
| without the constant-buffer guard (2) | 12,386 | +1.9 % |
| without the mesh lanes (5) | 12,390 | +1.9 % (the title's containers already hold the lanes' count: none of its translations changes) |

So: the 16-bit rounding touches 9,355 translations (pixel, vertex and mesh programs with 16-bit
interpolants, conversions and packed results) and is the whole growth (with the first,
25-operation form of the rounding the changed translations grew 3.5 %); the loop region changes
332 (their DXIL is 19 % smaller: a loop the wave takes together needs no per-lane exit); the
constant-buffer guard changes 4; the mesh lanes change none. The remaining changes (about 2,700 translations, not broken down further) come with the other edits of the lowering: among them the offsets of gradient and comparison samples, now immediates where constant. No translation refused before is translated now in the store (its 195 refusals are containers without a program). No translation is lost.

Not measured: GPU time in a run (the main agent's, after integration). A whole translation of the
store took 586 s with 10 threads on this machine (the translator alone, without the SPIR-V
conversion and the driver's compile that a run adds).

## Ray queries

The seven `rt` cases are the console's own traversal source (short stack, 64-lane waves) compiled
by the console compiler around a query: closest hit, shadow ray, committed attributes, culling
with a mask from a constant, candidates accepted by the shader, two queries, a query in a branch.
The lifter (`emit/rayquery.rs`) **finds all 8 loops and lifts none**: "cannot determine instance
mask in kind==6 block" (4 cases), "multiple global_load_dwordx4 inside BVH loop", "cannot
determine TMin in triangle block", "tlas_base_lo has no def". The programs translate with the
software walk (`intersect.rs`). So the lifter is not wrong on these, it is specific: its forms
are those of the title's programs (another revision of the traversal source and compiler). What
this says for a second title, or a title update built with a newer kit: hardware ray tracing
falls back to the software walk, which needs the console's structures in memory.

Not done: running a lifted query against the same query on the PC. It needs acceleration
structures in both test hosts (a host top level built from the triangles, keyed by the console
structure's address in the tables the lifted code probes; the D3D12 side's DXR 1.1 structure):
see "Remaining".

## Open

* `wave/prefix products`: the console compiler's product prefix (a parallel-prefix network with
  `v_permlane16`, lane writes) is not followed by the whole-wave simulation: refused.
* The D3D12 test host binds structured views where the D3D12 lowering reads a raw view's size
  (two `mem` cases, D3D12 only; the Vulkan chain is right).
* `diff_tests` with the current console compiler (they passed with the 2020 one, and failed
  before this branch's changes): `translated_compute_matches_pc` stops at a case that needs the
  stride table on D3D12 (the suite's runner gives it); `translated_shaders_draw_as_pc_ones`: "the
  primitive id" in a pixel program is not supported. (The mesh test passes since error 5.)
* Samples with implicit derivatives outside a pixel program read level 0 (`lower.rs`, a
  documented shortcut; 730 compute programs of the title): the console takes them from
  neighbouring lanes. Not tested here (the test textures have one level).
* The console compiler itself: it does not finish unrolling one loop with `break` and
  `continue` (the case uses `[loop]`), and stops on an internal error with one mix of shared
  memory atomics (the case avoids it).

## Remaining

1. Graphics stages on the Vulkan chain (the draw cases run on D3D12 only).
2. The direct-descriptor mode (`BOXON_DIRECT_DESC`): records in title memory, the entries
   table, constants by address, the placed table (`direct_index`): the Vulkan test host needs the
   tables; the corpus's `desc` and `mem` families are the cases to run there.
3. Ray queries executed (above), then the equivalence of the title's lifted loops.
4. 16-bit float results cost 13 host operations each (error 3). A native 16-bit conversion would
   be one, where the host's is proven to round to nearest (a probe at device creation).
5. Mips, arrays, 3D and integer textures in the test hosts (level queries, derivatives in
   compute).

## Coordination

This branch is the only one that changes the translator (`runtime/greenfield/vkshader`); the main
agent integrates it and bumps the translator's version. Changes outside the translator on this
branch: `xuma-gpu-vk/src/shader_cache.rs` (the removed switch's name leaves the cache key's list)
and `tools/policy/toggles.txt` (its line). A translator change another branch needs is asked for
here.
