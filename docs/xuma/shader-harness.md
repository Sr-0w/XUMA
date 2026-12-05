# Shader execution harness (design, 2026-12-05)

Step 1 of the shader lowering redesign (PLAN.md, "Shader lowering redesign (architecture C)"):
run translated shaders on Vulkan outside the game and compare two translations bit for bit
(A: current chain, A+ / C: redesigned lowering). Today the translator's semantic tests run DXIL on
D3D12, not the chain XUMA uses (shader-chain-study.md); the frame capture and `vk-replay` predate
the current memory architecture (capture to file removed 2026-11-29, record.rs header).

## Two levels

1. **Instruction-family tests on Vulkan** (unit level, no game data). Small RDNA2 programs per
   family (VALU float/legacy multiply, SALU/scalar branches, EXEC-masked regions, LDS, buffer and
   by-address loads/stores, atomics, subgroup ops, image sample/load/store), translated by both
   lowerings, run through dxil-probe (A) or the SPIR-V backend (C) on the real device with a small
   title window (one buffer as the window, `bias` = its device address), inputs random, outputs
   compared bit for bit, also against a CPU reference where the family has one. Lives in vkback
   (it owns the device, layout.rs, pipejob.rs), as `vk-shtest`.

   Implementation path: the translator's semantic tests (~8.6k lines: valu, waterfall, permlane,
   intersect, rayquery, cube_lod, probe, diff) all go through `emit::host` (`Host::new`,
   `root_signature_for`, `compute_pipeline`, `dispatch(roots, views, samplers, groups)`), which is
   D3D12 (types in the signatures: `ID3D12RootSignature`, `D3D12_SAMPLER_DESC`, `DXGI_FORMAT`). A
   Vulkan host with the same interface (root signature -> vkback layout + push block, views ->
   descriptor buffer / BDA, DXIL -> dxil-probe -> SPIR-V, later the SPIR-V backend) makes every
   existing test run on the chain XUMA uses, and on both lowerings. vkshader dev-depends on vkback
   for it (vkback depends on vkshader; a dev-dependency cycle is allowed). The tests translate with
   the D3D12-host conventions today; on the Vulkan host they translate with `set_vkback_host()`.

2. **Dispatch replay with real inputs** (the PoC shaders). A dispatch reads title memory by address
   anywhere, so a full memory snapshot is out of reach; the page-usage marks give exactly the pages
   one dispatch reads and writes (`BOXON_PAGE_USAGE=1` translation, `VKB_USAGE=1`: read and store
   bitmaps per 64 KiB page, usage.rs, flatviews.rs). Capture, in a diagnostic run, for a watched
   pipeline (container hash): the push block words, the bound descriptor slots' records (and the
   view-table entries they name), and, after the dispatch completes, the read pages' contents
   **as they were before it** (copied in the same submission, before the dispatch) and the stored
   pages after it. Offline: map the read pages into a sparse window at their title addresses,
   rebuild the descriptors, run variant X, compare the stored pages with the captured ones (A must
   reproduce them bit for bit: the check of the harness itself), then run C and compare with A.
   Pages a dispatch reads that another queue writes concurrently are flagged (the capture runs the
   watched dispatch alone, `VKB_SYNC_OPS`-style, in that diagnostic run only).

## Measures per shader (A vs A+ vs C)
Bit-exact outputs (level 1 per family, level 2 per dispatch), `spirv-val`, RGA gfx1101 ISA at the
pipeline's real wave size (wave32 for the compute shaders of the profile), instruction count by
class, VGPR/SGPR and spills, occupancy, then GPU time in game (gpuprof) for the retained variant.

## Order
Level 1 first (no game run, no bake: it gates any lowering change), then level 2's capture in one
diagnostic run grouped with other diagnostics, then the PoC on a5dcdb5a, a47d0bb7, 2dc364df,
e8c96235, c4183d3c, f22a76fc, 6d7fe774.

## Level 1 status (2026-12-05, branch `xuma/vk-test-host`)

**What exists.** `vkback::shtest` (runtime/greenfield/vkback/src/shtest.rs) is a Vulkan host for
one translated compute shader, built from the run's own parts: the translate-dir meta read by
`shader::parse`, dxil-probe with the run's arguments (`--push-base`, `--user-dwords`, `--root`,
`--title-base` = the device address of a 16 MiB host-visible title window), `layout::make` +
`layout::with_samplers` + `pipejob::make_with` (layout contract `check_spirv`, coherence patch,
console wave size), descriptors made by `descjob::buf_blob` at the bindings `descjob` writes them
(SRV 4, UAV 5+4, CBV 6, raw twins at `RAW_TWIN + slot`, typed buffers 2/3, images 0/1, sampler heap
set 1, static samplers set 2 as embedded samplers), push block as `draw.rs` `push_one` (root views
as device addresses, then user words; host words 0x100/0x103/0x106/0x107/0x108 filled, 0x101/0x102/
0x104/0x105 refused: no title address means anything in a level-1 program). The past-the-window
counter sits at `MEM_BASE + FLAT_PAST` and a dispatch that counts any access fails.

boxon-vkshader's tests reach it through `emit::vkhost_tests`: a test's builder runs twice, once as
before (D3D12 host) and once under `lower::with_vkback_host` (`set_vkback_host`'s settings for the
test thread only: wave 64, RDNA float forms, raw views at 2^21, null slot 2^21 - 1; a setting the
test made itself stays). The D3D12-style bindings (`Dispatch`, `Root`, `View`, `D3D12_SAMPLER_DESC`)
are mapped to the Vulkan host's (root parameter index -> root view class and slot as
`root_signature_for` orders them; user words matched by root, slot and dword), and the test's own
check runs on the result labelled `vulkan`: same expectations on both chains.

**Where it lives, and why.** vkback depends on boxon-vkshader (C7 tables, record format), so
boxon-vkshader dev-depends on vkback (`[target.'cfg(windows)'.dev-dependencies]`); cargo allows the
cycle for tests. The tests' boxon-vkshader is a second copy of the crate whose types are not
vkback's, so only plain data crosses: the DXIL and the meta. The meta writer moved from translate-dir
into boxon-vkshader (`emit::vkback_meta`, `emit/meta.rs`, unchanged) so translate-dir and the tests
use one definition of the interface a run reads (C7).

**Switches.** `XUMA_SHADER_HOSTS` (`d3d12`, `vulkan`, comma list; default both). `XUMA_DXIL_PROBE`
(else vkback's tool folders, else `%USERPROFILE%/.local/share/boxon/vkback`). `XUMA_SHTEST_KEEP=<dir>`
keeps each pipeline's DXIL, SPIR-V and meta. Diagnostic `XUMA_SHTEST_NAN_PRESERVE=1` (off by
default, said on stderr): adds SignedZeroInfNanPreserve to the module (see the finding below).
Without a Vulkan device or dxil-probe the Vulkan runs are skipped with a line on stderr, as the
D3D12 ones are without a device.

**Source hash.** `vkshader/build.rs` now leaves `*_tests.rs` out of the translator's source hash
(each checked at build time to be declared under `#[cfg(... test ...)]`), so harness and test edits
no longer change the shader cache key. This branch still changes the key once (non-test edits:
`emit/meta.rs`, the `VIEW_LIMIT_HERE` test override in `shader.rs`, `with_vkback_host` in
`lower.rs`, and the hash rule itself): the first run after the merge re-bakes. No translation output
changes.

**Results** (RX 7800 XT, AMD Windows Vulkan driver, dxil-probe from runtime/third_party/dxil-spirv;
D3D12 = the same machine's hardware adapter and WARP):

| module | tests on Vulkan | pass on Vulkan | fail on Vulkan (pass on D3D12) |
|---|---|---|---|
| waterfall_tests | 6 of 6 (incl. `immediate_sampler_chosen_by_control_flow`, static samplers in set 2) | 6 | 0 |
| valu_tests | 41 of 42 (1 ignored on both) | 37 | 4 |

The 4 valu failures, all NaN/Inf inputs:
* `v_sin_and_v_cos_f32_reduce_large_turns`: `v_sin_f32(NaN)` = 0, want NaN;
* `v_sin_and_v_cos_f16_reduce_large_turns`: `v_sin_f16(0x7e00)` = 0, want NaN;
* `v_fract_f16_never_returns_one`: `v_fract_f16(0x7e00)` = 0x3bff, want NaN;
* `rdna_forms_give_what_the_spelled_out_ones_give`: the spelled-out `fract` of +inf gives
  0.99999994, the RDNA form NaN.

**Finding (cause proven on the harness, fix not made):** dxil-probe's SPIR-V declares no float
controls (`OpCapability SignedZeroInfNanPreserve` / execution mode absent; probe.cpp sets
`FLOAT_CONTROLS_2` off), so the Vulkan driver may assume operands are never NaN or Inf and folds the
translator's NaN-preserving sequences; D3D12 DXIL without fast-math flags keeps IEEE semantics. With
`XUMA_SHTEST_NAN_PRESERVE=1` all 42 valu tests pass on Vulkan. This concerns every shader of a run,
not the tests: a fidelity defect of the current chain (A) wherever the title's code feeds NaN or Inf
to `v_sin`/`v_cos`/`v_fract` and similar. The fix belongs to dxil-probe (emit the execution mode for
the float widths the module uses, as vkd3d-proton does for DXIL without fast-math), a translation
change: one re-bake, then STRICT validation and a cost check (the driver may emit more code).

**Not yet on Vulkan.** `whole_wave_f64_sum_and_cvt_f32_f64` (its own dispatch loop, D3D12 only);
the other modules (permlane, intersect, rayquery, cube_lod, probe, diff, wave64, size); title memory
by address is implemented in the host (`Dispatch::memory`, `Host::title_read`) but no ported test
uses it yet; draw and mesh are out of scope.

### Update 2026-12-05 (evening)
The NaN/Inf defect is fixed at the source (runtime/third_party/dxil-spirv xuma.patch: every module
declares SignedZeroInfNanPreserve) and dxil-probe rebuilt: **valu_tests 42/42 on Vulkan** with the
installed probe (no diagnostic override). In-game check: vk137 (re-bake).
