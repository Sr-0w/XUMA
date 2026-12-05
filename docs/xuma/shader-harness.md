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

## Level 1, every compute module on Vulkan (2026-12-05, branch `xuma/harness-l1b`)

Every semantic test that dispatches a compute program through `emit::host` now also runs on the
Vulkan test host, with the same expectations, labelled `vulkan`; and per-family edge cases were added
where coverage was thin. Measured on the RX 7800 XT (AMD Windows Vulkan driver, the installed
dxil-probe with SignedZeroInfNanPreserve), D3D12 on the same machine's hardware adapter and WARP.

**How.** `emit::vkhost_tests` gained `Backends` (a program's pipelines on the D3D12 devices a test
names, then on Vulkan; one dispatch runs on each and returns `(label, uavs)`), `Vulkan::dispatch_at`
(title memory written before the dispatch, and the host word `USER_DISPATCH_THREADS_X`, 0x106, that
the D3D12 lowering takes as a user word) and `host_wave`: a test that lowers a console wave64
program for two 32-lane host waves asks for the D3D12 device's wave there, and for vkback's (64)
when `both` lowers it for vkback, whose pipelines run at the console's wave size; the 32-lane split
is the D3D12 host's alone. Tests whose program differs per host build each on its own:
`intersect_tests` over title memory lowers the D3D12 form with the tests' stand-in (`TEST_MEMORY`) and
the Vulkan form without it, the buffer written into the title window at 0x100000 and read by
address as a run reads it (`Place::Whole`, `Place::Descriptor`); the raw-twin tests of `size_tests`
expect, on Vulkan, vkback's twins (`RAW_TWIN + slot`, the same buffer as the slot).

**Test-host gap found and fixed (shtest).** A program that picks buffer views from the heap at a
computed index reads vkback's stride table, root SRV `t255` (`SLOT_STRIDES`: bytes per element and
title address per slot, `bufview.rs`), which the Vulkan host did not bind (`a_picked_buffer_is_read_at_its_raw_twin`:
"root view s255 not given"). shtest now keeps that table and fills it from the views as
`write_buffer_view` does (raw 1, structured its stride, typed its bytes and `fmt::view_kind`), and
buffer views (SRVs and UAVs) are title memory, in the title window from `VIEWS_AT` (8 MiB), as a
run's are, so their table addresses are where their bytes are; a test's `memory` stays below. A test
that gives its own `t255` (the picked-view-address test) keeps it.

| module | GPU tests (Vulkan) | pass on Vulkan | fail on Vulkan (pass on D3D12) | not on Vulkan |
|---|---|---|---|---|
| valu_tests | 48 of 49 (1 ignored on both): 42 before, `whole_wave_f64_sum_and_cvt_f32_f64`, 5 new | 48 | 0 | - |
| waterfall_tests | 6 of 6 | 6 | 0 | - |
| permlane_tests | 1 (all 32 row/EXEC/FI/BC/alias forms x 25 selector/mask cases, wave32 and wave64) + 1 lowering-only | 1 | 0 | - |
| cube_lod_tests | 1 of 1 | 1 | 0 | - |
| intersect_tests | 6 (node test 64/32-bit, host buffer and title memory by address; picked view address; mask on a joined number) + 2 lowering-only | 6 | 0 | - |
| size_tests | 7 + 1 lowering-only | 7 | 0 | - |
| wave64_tests | 16 + 7 lowering-only | 16 | 0 | - |
| rayquery_tests | 1 pipeline (with `BOXON_HW_RT=1`: the device has ray queries only then) + 6 lowering-only, 2 ignored tools | 1 (pipeline made) | 0 | - |
| diff_tests | 2 compute (float semantics; translated vs PC, ours on Vulkan against the PC program on D3D12) | not run here | - | needs `BOXON_CONSOLE_DXC` (absent on this machine); draws and mesh out of scope |
| probe_tests | - | - | - | an ignored tool over DXIL from elsewhere (no translate-dir meta): not ported |

The whole crate on both hosts: 360 passed, 7 ignored (after the tolerance below); vkback 189 passed.

**New edge cases** (valu_tests; CPU references, bit for bit):
* `legacy_multiply_zero_times_anything_is_plus_zero`: `v_mul_legacy_f32` VOP2, VOP3, with `neg`
  and `abs`, over ±0, ±1, ±2.5/0.75, ±3e38, ±inf and NaNs: a zero factor gives +0 whatever the other;
  `v_mac_legacy_f32` (fused on RDNA 2) with addends 1.5 and -0.
* `exec_masked_regions_and_a_divergent_loop_give_each_lane_its_own`: nested `s_and_saveexec` /
  `s_cbranch_execz` regions, empty ones included, and a loop each lane leaves on its own
  (`s_and_b32 exec` / `s_cbranch_execnz`), 32 lanes.
* `scalar_branches_and_a_scalar_loop_take_the_consoles_path`: `s_cmp` / `s_cbranch_scc0/1` /
  `s_branch`, an if-else and a counted scalar loop.
* `lds_exchange_and_lds_atomics_across_waves`: 64 threads, LDS written and read across two waves
  through `s_barrier`, `ds_add_u32` / `ds_max_u32` / `ds_or_b32` from every lane.
* `buffer_atomics_from_every_lane_and_from_an_exec_mask`: `buffer_atomic_add/umax/or/xor/smin/smax`
  from 64 lanes, and an add under a `v_cmpx` mask.
* `wave_operations_under_a_partial_exec_and_lane_moves`: `v_mbcnt_lo` of EXEC, `s_bcnt1`,
  `v_readfirstlane`, `s_ff1` under partial masks (an empty one included); DPP `row_mirror` and DPP8.

All pass on Vulkan and D3D12 (hardware and, where they run there, WARP).

**Findings.**
1. *No Vulkan-only defect left in these families.* After the SignedZeroInfNanPreserve fix
   (evening update above) no test fails on Vulkan that passes on D3D12.
2. *D3D12 hardware compiler folds `+0 + c` to `c` (D3D12 host only).* `legacy_fmad` writes a zero
   factor's result as `+0 + c` so that the sign of a zero addend follows IEEE addition; on the AMD
   D3D12 adapter, `v_mac_legacy_f32(0, x, -0)` returns -0 (32 of 162 cases, all with a zero factor
   and a -0 addend); on Vulkan, +0 (IEEE: +0 + -0 = +0). The D3D12 reference is wrong there, not
   the chain XUMA runs; the test tolerates it on the `hardware` label only, and says so on stderr.
3. *Translation gap (both hosts):* `buffer_atomic_sub`, `_inc` and `_dec` are refused by
   the lowering (`lower.rs`, the buffer atomic table maps add/and/or/xor/smin/smax/umin/umax/swap/
   cmpswap only); `sub` is an add of the negated value, `inc`/`dec` need a compare-exchange loop or
   DXIL's missing wrapping forms. Not fixed (a translation change, for the lead's grouping); whether
   the title uses them is to be counted on the corpus.
4. *Open reference: the sign of a legacy product's zero for a factor the lowering proves finite.*
   The RDNA form multiplies plainly there (`legacy_mul`: a constant finite factor, `a == b`, two
   bounded factors), so `+0 * -1` gives -0 where the spelled-out form (and the DX9 rule as LLVM's
   AMDGPU combine documents it) gives +0; `rdna_forms_give_what_the_spelled_out_ones_give` accepts
   either. The new test covers operands read at run time only. The console's answer needs a
   measurement on the console (or the RDNA 2 ISA's exact wording) before the redesign's finiteness
   analysis relies on either.

**What remains.**
* Three compute dispatch tests live in `emit/mod.rs` itself (`scalar_buffer_loads_read_the_same_dwords_one_call_or_four`,
  `valu_div_f32_sequence_executes_on_gpu`, the ignored `div_fixup_corner_program_executes_on_gpu`):
  editing `mod.rs` changes the translator's source hash (a re-bake), so they are not ported here; moving them to a `*_tests.rs` module belongs with the
  next grouped translation change.
* `diff_tests` compute ports run only with the console compiler (`BOXON_CONSOLE_DXC`).
* Draw and mesh tests (`diff_tests`, `rect.rs`, `mod.rs` quad/edge tests): out of level 1's scope.
* The C backend (direct SPIR-V) plugs into `Host::compute` beside dxil-probe; level 2 (dispatch
  replay) as planned above.

## Translation batch 1 (branch `xuma/translation-batch-1`, waits for a scheduled re-bake)

Grouped for one re-bake; not merged until the lead schedules it.
* **Buffer atomics `sub`, `inc`, `dec`** (finding 3 above): `buffer_atomic_sub` is an add of the
  negated data; `buffer_atomic_inc` / `_dec` (and `global_atomic_inc` / `_dec` over title memory,
  refused before too) are RDNA's wrapping forms, which DXIL lacks, as a compare-exchange loop from
  the dword's value (`Lower::buffer_wrap_atomic`; inc `mem >= data ? 0 : mem + 1`, dec
  `mem == 0 || mem > data ? data : mem - 1`, unsigned); `glc` returns the old value. Tests
  (valu_tests, CPU references, both hosts): `buffer_atomic_sub_inc_dec_return_the_old_value_and_wrap`
  (13 (mem, data) pairs per op: wrap at 0, at `data`, at 2^32 - 1, above `data`) and
  `buffer_atomic_inc_dec_wrap_under_contention` (64 lanes on one dword: the returned values are the
  cycle's first 64 steps, in any order, and the end is where 64 steps lead).
* **The three dispatch tests of `emit/mod.rs`** moved to `emit/scalar_div_tests.rs` and run on both
  hosts (`scalar_buffer_loads_read_the_same_dwords_one_call_or_four`, WARP and Vulkan;
  `valu_div_f32_sequence_executes_on_gpu`; the ignored `div_fixup_corner_program_executes_on_gpu`).
  Later edits to them no longer change the source hash.
* **Shader cache key** (vkback `shader::tools_fingerprint`): it hashed translate-dir.exe and
  dxil-probe.exe, not `dxil-spirv-c-shared.dll`, which holds the translation; the
  SignedZeroInfNanPreserve rebuild changed the DLL alone, so the key kept naming the old SPIR-V. The
  key now includes the DLL beside the probe (`shader::probe_library`; Windows: the loader takes it
  from there; the Unix build links it by rpath from its build tree), and a probe without it is
  refused with an error naming the file (`the_translators_library_beside_the_probe_keys_the_cache`).
  This changes the key once: the first run re-translates and re-bakes.
* **Census tool** `valu_tests::the_store_census_of_atomics` (`--ignored`): counts each atomic in the
  store's source programs. Run on the local store (2026-12-05, 26,140 programs, none unreadable):
  **no** `buffer_atomic_sub`, `_inc`, `_dec`, `global_atomic_inc` / `_dec`, nor LDS `inc`/`dec`/`sub`.
  Buffer atomics used: add 3,240 instructions in 608 containers, or 1,259/325, umin 402/371, umax
  337/322, cmpswap 46/25, smax 28/7, smin 22/5, and 4/4, swap 1/1; global: fmax and fmin 129/7 each,
  add 4/4, sub 4/4 (already lowered); image: umax 2,444/982, or 719/708, umin 707/701, add 11/11,
  cmpswap 1/1. So the new lowering changes no translation of the current corpus (it closes a gap
  for later content); this batch's re-bake comes from the cache key (the DLL) and the source hash.
