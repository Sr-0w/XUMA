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

Not covered by this suite yet: graphics stages on Vulkan (the existing `diff_tests` draw pixel,
vertex and mesh cases on D3D12 only), the direct-descriptor mode's tables (`direct_index`, the
placed table), ray queries. See "Remaining".
