# Shader chain study: RDNA2 -> DXIL -> SPIR-V vs RDNA2 -> SPIR-V (2026-12-05)

Question (lead): the target is now Vulkan only. Is it more relevant, or simpler, to translate the
title's RDNA2 machine code directly to SPIR-V instead of RDNA2 -> our IR -> DXIL (LLVM 3.7
bitcode we write ourselves) -> SPIR-V through our patched dxil-spirv? Is DXIL now architectural
debt that costs more than its replacement?

Method: read-only study of the translator (`runtime/greenfield/vkshader`), the DXIL -> SPIR-V step
(`runtime/greenfield/vkback/tools/probe.cpp`, `runtime/third_party/dxil-spirv/xuma.patch`, upstream
dxil-spirv b540c8a), the renderer's consumers (`vkback` `layout.rs`, `pipejob.rs`,
`shader/tools.rs`), the XUMA docs, the existing offline artefacts of the 2026-12-04 profile (RGA
gfx1101 ISA and console disassembly of the top compute shaders), and the architectures of other
translators. No build, no run, no translation. Line numbers are as of `a18d07cf`. Estimates are
marked **(estimate)**; assumptions **(assumption)**.

**Short answer:** direct SPIR-V is the right end state, but not a reason to stop now. The gain is
mostly in ownership and correctness (no DXIL-shaped workarounds, no third-party structurizer tuned
for DXC output, 64-bit pointers natively, one layout contract). The expected ISA and frame-time gain
from the change of format alone is small, because the x2.2 instruction overhead comes mainly from
our own lowering choices, which a SPIR-V backend would carry over as they are. The cheapest correct
route is **a second backend behind the existing IR and lowering** (retarget the in-memory SSA
module, not redesign the IR), **compute shaders first**, **started at pass H**, unless one of the
triggers in section 7 fires earlier. The full recommendation is in section 7.

**Update (same day, section 8, lowering performance):** the lead asked whether dropping DXIL lets us
*redesign the lowering* (architecture C) and remove a significant part of the x2.2. Answer: **yes,
the x2.2 can be reduced substantially, but by the lowering redesign, not by the format.** Per-lane
guards as selects, SGPR pressure, in-shader address checks and the legacy-multiply expansion are
the measurable sources; most of them can be removed in any output IR. Theoretical potential of C on
the heavy non-RT compute shaders: host/console instruction ratio from ~2.0 (corrected for RDNA3
`s_delay_alu`) to **~1.2-1.5 (estimate, not demonstrated)**. Two earlier statements are corrected:
title loads are *not* split per dword in the final ISA (the driver merges them: 4.3), and the
profile's RGA numbers were compiled at wave64 while those programs run at wave32 (section 8.1).
Revised recommendation (8.7): skip B as a separate step; run an **offline A / A+ / C PoC now**
(no bake, no game run); if it meets its thresholds, implement C (new lowering + SPIR-V backend
together, compute first) **between pass E's closure and pass F's acceptance**, not at the end of H.

---

## 1. Audit of the existing chain

### 1.1 Stages and their intermediate forms

`emit::translate` (`vkshader/src/emit/mod.rs:608`) -> `translate_plain` (`mod.rs:642-669`):

| # | Stage | Code | Form after it |
|---|---|---|---|
| 1 | Container parse, native program extraction (XDAT/XBCH/FSSM, root layout, used resources) | `dxbc.rs`, `dxil.rs`, `native.rs` (1.3k) | `NativeProgram` |
| 2 | Decode GFX10 | `gfx10/` (3.7k: `opcodes.rs`, `fields.rs`, `sp3.rs`) | instruction list |
| 3 | SSA, one `Inst` per machine instruction, EXEC/SCC/M0 explicit; spilled user-data rewrite | `ir.rs` (2.5k), `spill.rs` | `ir::Program` |
| 4 | Structurisation: lane masks -> per-lane booleans, guards per vector instruction, reducible CFG | `structure.rs` (2.1k; header `structure.rs:1-16`) | `Structured` (`structure.rs:455-495`) |
| 5 | Resource tracking (root params, heap loads, descriptors by data flow) | `resource.rs` (4.2k) | `Resources` |
| 6 | I/O raising (interpolation, exports, system values) | `io.rs` (0.9k) | `Io` |
| 7 | Lowering, one machine instruction at a time, into an in-memory SSA module | `emit/lower.rs` (15.3k), `wave.rs`, `own_bits.rs`, `memory_flat.rs`, `lds_*`, `intersect.rs`, `rayquery.rs` (7.7k), `threading.rs` | `bitcode::Module` with `dx.op.*` calls |
| 8 | Exact clean-up passes on that module (DCE, fold, reuse, branch facts, loads) | `emit/bitcode/opt.rs` (2.3k) | same module |
| 9 | LLVM 3.7 bitcode + DXIL metadata + container (SFI0/ISG1/OSG1/PSV0/hash) | `emit/bitcode.rs` (1.4k), `emit/shader.rs` (1.5k), `emit/container.rs` (0.6k) | `.dxil` + `meta.json` (translate-dir) |
| 10 | DXIL -> SPIR-V: one `dxil-probe` **process per shader**, our resource remapping and options | `vkback/tools/probe.cpp` (231), dxil-spirv (57k lines C++, of which the CFG structurizer ~4.7k and its own bitcode reader ~9k) + `xuma.patch` (307) | `.spv` + probe JSON (wave sizes) |
| 11 | Layout contract check, pipeline creation with required subgroup size | `vkback/src/layout.rs:17-83`, `pipejob.rs:80-103, 292-299` | driver pipeline |

The wave-structure retries (`mod.rs:31-41`, `112-383`, `470-593`: first-half pairs, mask ops on
numbers, wave-wide branches, local waves, loop branches per host wave, jump threading) run stages
4-7 several times on one program; they are about RDNA2 semantics on a host, not about DXIL.

### 1.2 What reconstructs RDNA2 semantics (format-independent)

Stages 1-6 and the semantic half of stage 7 owe nothing to DXIL:

* **Decode, SSA, implicit operands** (`ir.rs:1-17`): EXEC, SCC, M0 explicit; the old value of a
  VGPR read by every write (lanes off in EXEC keep it).
* **EXEC and divergence** (`structure.rs:1-16`): masks become per-lane booleans; `s_cbranch_execz`
  and friends become per-lane branches; a path-sensitive proof removes guards where EXEC is known
  to hold. **SPIR-V needs exactly the same**: neither IR has an EXEC register or a "scalar unit".
* **Scalar vs vector**: SGPRs are plain i32 SSA values; uniformity is left to the driver's
  divergence analysis in both chains. `v_readfirstlane` and waterfalls in the host ISA come from
  values the driver cannot prove uniform, which our per-lane structurisation creates; a different
  output format does not change that.
* **Whole-wave sections** (`wave.rs:1-13`): simulated symbolically and lowered to wave reductions;
  needed because neither DXIL nor SPIR-V can read inactive lanes.
* **Wave64 console code on wave32-capable hosts** (`mod.rs:187-383`, `own_bits.rs`): retries and
  idioms; pure semantics.
* **Float semantics of RDNA2** (`lower.rs:4615` max/min with -0 < +0, `lower.rs:6404` LDS float
  min/max with RDNA2 NaN rules, `v_mul_legacy`, `v_med3`, `v_fract`, turn-range sin/cos;
  `mod.rs:434-457` `rdna_float`): semantics; only the *spelling* of some of them depends on what
  the target IR offers (section 2).
* **Resource provenance** (`resource.rs`), **pass B direct descriptor reads** (`lower.rs:9005`
  `heap_index`, `pass-b.md`), **by-address memory** (`lower.rs:3800` `memory`), **BVH node test**
  (`intersect.rs`, `bvh.rs`) and **ray-query lifting analysis** (`rayquery.rs`): semantics.

**(estimate)** Of the ~64k lines of `vkshader`, ~55k (stages 1-8 including tests of semantics) are
format-independent in substance. Inside `lower.rs`, ~10-15 % of lines exist to satisfy DXIL rules
(validator appeasement, signature/packing rules, handle creation, op overload names) rather than to
express RDNA2.

### 1.3 What exists only because of DXIL

| Item | Where | Why it exists |
|---|---|---|
| LLVM 3.7 bitcode writer (unabbreviated records, value numbering) | `emit/bitcode.rs` writer half (~0.7k of 1.4k), `write()` at `bitcode.rs:651` | DXIL's container format |
| Container: SFI0 flags, ISG1/OSG1/PSG1 signatures, PSV0 runtime info v2, container hash | `emit/container.rs` (556), parts of `mod.rs:1323-1500` | D3D12 validator 1.6 / runtime checks; dxil-spirv reads some of it |
| DXIL validator binding (`dxil.dll`, COM) and D3D12 host execution harness | `emit/validator.rs` (221), `emit/host.rs` (1.5k, feature `host`) | tests validate DXIL and run it on **D3D12** (host GPU, WARP) |
| Resource metadata, register spaces, root-signature emulation (`USER_SPACE`, `ROOT_CBV_SPACE`, `TITLE_SPACE`, root SRV/UAV/CBV handles) | `emit/shader.rs:1-120, 510-880` | DXIL binds resources by (space, register); vkback/probe map them to Vulkan |
| Title memory as a *structured buffer of dwords* whose coordinates are the 64-bit address split in two, and the argument patch that puts the high half in the second coordinate (`hi_of`, `title_unknown_hi`) | `emit/shader.rs:17-21`, `shader.rs:479-496` | "DXIL has no per-lane 64-bit load (a buffer offset is 32 bits)" (`shader.rs:97`); the structured form exists "so DXIL validates both" |
| `DXIL_SPV_OPTION_WIDE_ROOT_SPACE` patch in dxil-spirv | `third_party/dxil-spirv/xuma.patch` | to turn the split coordinates back into one 64-bit BDA add; it also **disables dxil-spirv's vectorized physical load path** for that root (`xuma.patch:177`, `return 0`) |
| `dxil-probe` C++ tool: per-type binding remap (set 0 bindings 0-7, set 1, set 2 static samplers, set 3 meta), push-block root ordinals, option set "as vkd3d-proton turns on for RADV" | `probe.cpp:20-31, 84-135, 188-209` | dxil-spirv's remapping interface; the layout enum is a **second definition** of `layout.rs:SET0` (CONTRACTS.md C7 gap) |
| One process per shader, files on disk (`.dxil`, `meta.json`, `.spv`), JSON on stdout | `vkback/src/shader/tools.rs:550-700` (`probe_one` at 675) | C++ library behind a CLI |
| MSVC + CMake + Ninja build of dxil-spirv and the probe; DLL install | `third_party/dxil-spirv/README.md`, `build-dxil-probe.bat` | C++ dependency |
| Wave size carried as DXIL `[WaveSize]`, read back by dxil-spirv, printed by the probe, parsed by vkback | `vkback/src/shader.rs:60-95`, `pipejob.rs:105-150` | round trip through DXIL metadata |
| Heap acceleration structures as dxil-spirv's "bindless RTAS array" (set 0 binding 7 as an SSBO of addresses) | `rayquery.rs:1045`, `layout.rs:28-32`, `pass-e.md` "structures read from the descriptor heap" | dxil-spirv's binding model; the vk129 driver crash came from a mismatch here |
| DXC-shape assumptions inside dxil-spirv | commit `9b506ef7` (2026-11-26): six compute programs never got a pipeline because dxil-spirv's pre-structurizer pass recursed on a loop with two back edges ("DXC writes every loop with one latch"); fixed upstream in dxil-spirv 694cc67 | our DXIL is not DXC-shaped; we are outside dxil-spirv's tested envelope |

### 1.4 What becomes unnecessary with direct SPIR-V, and what is reusable

Unnecessary: the bitcode writer half, `container.rs`, `validator.rs`, `host.rs` (its D3D12
execution must be replaced by a Vulkan one anyway, see 4.5), the DXIL-specific parts of `shader.rs`,
the title-space coordinate split and its patch, `xuma.patch`, `probe.cpp`, the dxil-spirv build and
DLL, the per-shader process and file round trip, the wave-size round trip, the probe-side layout
enum. That is ~4-5k lines of ours plus a 57k-line third-party C++ dependency and a C++ toolchain.

Directly reusable: everything in 1.2, **and** the in-memory module of stage 7-8. `bitcode::Module`
is already a backend-neutral SSA IR in all but name: symbolic values, typed `bin/cast/cmp/select/
phi/load/store/atomic/cmpxchg`, blocks with `Br/CondBr/Ret` terminators (`bitcode.rs:178-189,
246-520`), plus `call`s to ~50 distinct `dx.op` intrinsics (`shader.rs:470-507` `op`; names counted
in `lower.rs`, `rayquery.rs`, `intersect.rs`, `wave.rs`). `opt.rs`'s exact passes run on it and stay.

What is **not** reusable as is: control flow. Our module is a reducible CFG with phis
(`structure.rs:14`: "must be reducible (DXIL's only requirement)"). Vulkan SPIR-V requires
**structured** control flow (`OpSelectionMerge`, `OpLoopMerge` with merge and continue targets,
single back edge per loop, dominance rules). Today dxil-spirv's CFG structurizer (~4.7k lines
C++, `cfg_structurizer*.cpp`) does that. A direct backend must own it.

---

## 2. DXIL vs SPIR-V for RDNA2 fidelity

| Area | DXIL (SM 6.6 as we emit it, through dxil-spirv) | SPIR-V on Vulkan 1.3/1.4 + extensions | Consequence for XUMA |
|---|---|---|---|
| **By-address memory** | no per-lane 64-bit pointer; we emulate with a structured buffer + split coordinates + our dxil-spirv patch; vectorized physical access disabled for that root | `PhysicalStorageBuffer` pointers (`VK_KHR_buffer_device_address`), `OpConvertUToPtr` of `bias + addr`, `Aligned` loads of `uvec2/uvec4` | direct expression of `global_load_dwordx4` as one 16-byte load; no patch. Real simplification; possible vmem gain (see 4.3) |
| **EXEC / per-lane control** | none; per-lane `if` | none; per-lane `if` | equal |
| **SGPR/VGPR** | none; driver uniformity analysis | none; driver uniformity analysis; `OpGroupNonUniformBroadcastFirst` to force uniformity (same as `WaveReadLaneFirst`) | equal |
| **Reconvergence** (our lowering assumes code after a loop/branch runs with the wave reconverged, `mod.rs:540-546`) | decided by dxil-spirv's structurizer and the optional maximal-reconvergence mode (`dxil_converter.cpp:7965-7972`) | we place merge blocks ourselves; `SPV_KHR_maximal_reconvergence` (enabled when present: `umem/src/lib.rs:815`), `VK_KHR_shader_subgroup_uniform_control_flow` | **fidelity gain**: reconvergence points are ours, not a heuristic of a third-party structurizer |
| **Wave32/64** | `[WaveSize]` metadata -> probe JSON -> `requiredSubgroupSize` (`pipejob.rs:80-103`: compute console size, mesh/task 64, VS/PS driver's choice) | `VK_EXT_subgroup_size_control` / Vulkan 1.3 `requiredSubgroupSize` set by the pipeline directly from our meta; `requiredSubgroupSizeStages` on this driver to be checked for fragment/vertex **(assumption: compute+mesh only, as used today)** | equal capability; simpler plumbing |
| **Cross-lane ops** | `WaveReadLaneAt`, `WaveReadLaneFirst`, `QuadReadLaneAt`, `QuadOp`, `WaveActive*`, `WavePrefix*`, ballot | all of those, plus `OpGroupNonUniformShuffleXor/Up/Down`, `Rotate` (`VK_KHR_shader_subgroup_rotate`), **clustered reductions** (`GroupOperation ClusteredReduce`, e.g. clusters of 16/32 = `row_*` DPP and `v_permlanex16` scopes, and the two halves of a console wave64 on a wave32 host), `SPV_AMD_shader_ballot` (`SwizzleInvocationsAMD`, `SwizzleInvocationsMaskedAMD` ~ `ds_swizzle`/quad_perm, `MbcntAMD`) **(assumption: VK_AMD_shader_ballot exposed by amdvlk64; to verify)** | moderate fidelity/ISA gain for DPP- and permlane-heavy code (`wave.rs`, `permlane` lowering `lower.rs:10060-10075`) |
| **Inactive-lane reads** (`v_permlane*` fetch-inactive, whole-wave sections) | impossible (`lower.rs:10068`) | impossible | equal; `wave.rs` stays |
| **Structured CF requirement** | reducible CFG suffices | structured CF mandatory | **cost** for the direct path (section 5) |
| **Atomics** | int32/int64 (SM 6.6), no float min/max on group-shared memory (`lower.rs:6404`: CAS loop) | int64 on BDA (`shaderBufferInt64Atomics`), float add/min/max via `VK_EXT_shader_atomic_float(2)` | float LDS min/max could become `ds_min_f32`/`ds_max_f32` **if** the driver's NaN/-0 rules match RDNA2's (they are the same hardware family; to verify bit-exactly with the existing `valu_tests` cases) |
| **Memory model, cache control** | `globallycoherent`, barriers; "DXIL cannot say invalidate" (`lower.rs:13159`, `buffer_gl0_inv`/`gl1_inv` lowered to nothing, safe only because no container uses them) | Vulkan memory model: scopes, `MakeAvailable/MakeVisible`, `NonPrivate*`, `Volatile`, per-access `Coherent` on PSB pointers | exact mapping of `glc/dlc/slc` and invalidates possible; matters for pass G-type coherence questions |
| **FMA, legacy mul** | `FMad` (dxil-spirv emits `GLSL.std.450 Fma`, `dxil_arithmetic.cpp:50-75`), no dx9-zero multiply | `Fma`; **no** dx9-zero multiply op in core or AMD extensions known to us | `v_mul_legacy`/`v_mac_legacy` stay compare+select in both (largest `v_cndmask` source, 4.3) |
| **min3/max3/med3** | min(max()) | `SPV_AMD_shader_trinary_minmax` `FMid3AMD`, `FMin3AMD`, `FMax3AMD` **(assumption: exposed)** | small ISA gain, exactness of `v_med3` NaN rules to re-check |
| **Descriptors** | SM 6.6 heap indexing, mapped by dxil-spirv to one Vulkan binding per descriptor type (`layout.rs:20-28`) over `VK_EXT_descriptor_buffer` | same emulation possible, or **`VK_EXT_descriptor_heap` + `SPV_EXT_descriptor_heap`** (untyped heap indexing, the "SM 6.6 model"; Vulkan 1.4.340; DXVK 3.0 uses heaps by default; AMD lists it in a 25.30.17 Windows driver) **(assumption: present on Adrenalin 26.11.2; to verify)**, `VK_EXT_mutable_descriptor_type` | potential simplification of the heap emulation (one heap, one index space); orthogonal to the IR choice but only usable directly from SPIR-V we write |
| **Descriptor from raw T#/V# bits** | impossible | impossible | pass B's design (host image per view-table entry) stays either way |
| **Images, samplers, formats** | Sample/SampleLevel/Grad/Cmp/Gather/Load/Store/CalculateLOD with DXIL operand rules (offsets -8..7, `lower.rs:12823`; LOD coordinate rules `mod.rs:1706`) | `OpImageSample*`, `OpImageFetch/Read/Write`, `ConstOffsets`, `MinLod`, `OpImageQueryLod`, `SPV_AMD_texture_gather_bias_lod`, `StorageImageReadWithoutFormat` | equal to slightly better; most rules stay because they are the hardware's |
| **Ray query** | `RayQuery` ops -> dxil-spirv -> `SPV_KHR_ray_query`; TLAS as root BDA or the heap SSBO trick | `OpRayQuery*KHR` directly, TLAS from any 64-bit value with `OpConvertUToAccelerationStructureKHR` | simplification of pass E binding; lifting analysis unchanged |
| **16-bit** | native 16-bit needs SM 6.2 types; probe sets `min_precision_native_16bit` false | `Float16`/`Int16`, `StorageBuffer16BitAccess` | equal capability, our choice in both |
| **Mesh output counts** | one `SetMeshOutputCounts` dominating all writes (`lower.rs:5737`) | `OpSetMeshOutputsEXT`, same uniformity/once rule | equal |
| **Validation** | `dxil.dll` validator (tests only), dxil-spirv silently accepts much | `spirv-val` (SPIRV-Tools), our `check_spirv` | we own validity: **mandatory spirv-val in tests and in the bake**, since this driver crashes on invalid pipelines (vk129) |

Vulkan/driver limits that hold for both chains: capture/replay BDA windows <= 16 GiB and < 2^48
(`feasibility.md`); no placed CPU mapping of VRAM; `vkGetPipelineCacheData` ~1.43 GiB cap
(`STATE.md`); AMD's Windows compiler returns statistics but no ISA (`profile-2026-12-04.md`), so
ISA inspection stays through RGA. The AMD Windows driver's compiler front end consumes SPIR-V
whichever way it was produced; it is LLVM-based (LLPC lineage) **(assumption: still so in
Adrenalin 26.11)**.

---

## 3. Existing solutions

| Project | Chain | What fits XUMA | What does not |
|---|---|---|---|
| **shadPS4** ([repo](https://github.com/shadps4-emu/shadPS4), `src/shader_recompiler/`) | GCN (PS4) machine code -> `frontend/` (`decode.cpp`, `control_flow_graph.cpp`, **`structured_control_flow.cpp`**, `translate/`) -> own SSA IR (`ir/`, passes incl. `ssa_rewrite_pass.cpp`, `resource_discover/patching`, `lower_wave64_pass.cpp`, `readlane_elimination_pass.cpp`, `inverse_ballot_elimination_pass.cpp`, `lower_movrel_pass.cpp`, `shared_memory_*`) -> `backend/spirv` (Sirit) | the closest analogue: AMD machine code to SPIR-V with **its own structurizer at the IR level** (inherited from yuzu's goto-elimination), readlane/ballot clean-up passes, wave64 lowering, V#/T# tracking. Proof that direct ISA -> SPIR-V is workable at scale for an AMD console | C++, PS4 GCN focus; its EXEC handling assumes compiler idioms more loosely than our proof-based guards; no by-address title window, no RT lifting. Ideas, not code (licence GPL-2.0, ours GPL-3.0: compatible only one way **(assumption: check before copying)**) |
| **yuzu** (archived) / **Ryujinx** (`Ryujinx.Graphics.Shader`; original repository taken down in 2024, continued in community forks) | Maxwell SASS -> own IR -> structurizer -> SPIR-V (yuzu: `shader_recompiler/frontend/maxwell/structured_control_flow.cpp` + [Sirit](https://github.com/yuzu-emu/sirit); Ryujinx: `StructuredIr` + `CodeGen/Spirv` via its own C# SPIR-V generator) | goto-elimination structurizer for arbitrary machine-code CFGs is a known, published technique and is the piece we would need | different ISA; GLSL/GLASM backends irrelevant |
| **Xenia** ([repo](https://github.com/xenia-project/xenia), `src/xenia/gpu/spirv_shader_translator.cc`, `dxbc_shader_translator.cc`) | Xenos microcode -> SPIR-V directly (Vulkan backend) and -> DXBC directly (D3D12 backend), from one `ShaderTranslator` front end | shows the "one front end, one backend per API, no intermediate API IR" split we would end at | Xenos control flow is already structured-ish; tiny ISA by comparison |
| **Dolphin** | GPU state -> generated shader source (GLSL/HLSL/SPIR-V via glslang) | nothing structural | not a machine-code translator |
| **vkd3d-proton + dxil-spirv** ([dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv)) | DXIL (from DXC) -> SPIR-V; LLVM-free bitcode reader, CFG structurizer, heap-to-binding remapping, AGS/NVAPI magic intrinsics | what we use; excellent for **DXC-shaped** DXIL; its option set and remap model are a ready reference for Vulkan bindings | tuned to DXC output (our multi-latch incident `9b506ef7`); its model is D3D12's (spaces, root signatures), which we now emulate only to undo it; patches needed for our 64-bit title root |
| **DXVK** | DXBC -> SPIR-V; since **DXVK 3.0 (June 2026)** through **dxbc-spirv** ([doitsujin/dxbc-spirv](https://github.com/doitsujin/dxbc-spirv)), an SSA IR "trivially lowered to SPIR-V", shared with vkd3d-proton's DXBC path; descriptor heaps by default | strongest recent evidence for our question: the DXVK authors replaced a direct translator with **front end -> own SSA IR -> SPIR-V**, not with a detour through another API's IR. Their release notes claim correctness fixes and smaller output, *not* general performance gains | DXBC is structured; no machine-code structurisation problem |
| **Mesa ACO** | NIR -> AMD ISA (the reverse direction) | reference for what good RDNA3 code looks like (wave32 masks, `s_*_b32`, waterfall shapes); not used by the AMD Windows driver | not usable on our driver |
| **SPIR-V libraries** | [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) (`spirv-val`, `spirv-opt`, `spirv-reduce`, `spirv-dis`); [rspirv](https://github.com/gfx-rs/rspirv) (Rust: `dr::Builder`, binary parse/emit, generated from the grammar); `spirv` crate (headers); Sirit (C++); [naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga) | `spirv-val` + `spirv-reduce` already in our toolbox (vk129); rspirv or a ~1k-line hand writer for emission (our bitcode writer shows we can own a writer); `spirv-opt` as an optional offline pass, measured | naga requires its own structured IR and cannot express our needs (BDA pointers in all forms, AMD extensions); rust-gpu `spirv-builder` compiles Rust source, irrelevant |

Take-away: every mature console/API translator that targets Vulkan only ends at **own IR ->
SPIR-V**. The ones with unstructured machine-code input (shadPS4, yuzu, Ryujinx) carry their own
structurizer. Nobody of them routes through DXIL.

---

## 4. Impact

### 4.1 Code volume and complexity (estimates)

| | Today (DXIL) | Direct SPIR-V backend on the existing IR |
|---|---|---|
| Ours, removed | — | ~4-5k lines (bitcode writer half, container, validator, D3D12 host harness, DXIL parts of `shader.rs`, probe, patch) |
| Ours, added | — | SPIR-V writer + type/constant/decoration management ~1.5k (or rspirv); op mapping of ~50 intrinsics + I/O/builtins/interpolation/mesh/RT ~3-4k; **structurizer to SPIR-V structured form ~2-4k + hardening**; Vulkan execution test harness ~1.5k. Total **~9-12k** |
| Third party | dxil-spirv 57k C++ + submodules (SPIRV-Headers, etc.), MSVC/CMake build, DLL install | none required; SPIRV-Tools as an offline test tool |
| Contracts | layout defined twice (`probe.cpp` enum vs `layout.rs`), wave size via metadata, push ordinals in the probe | one Rust definition used by translator and renderer (closes C7 gaps) |

Net code grows by ~5-7k lines of ours while a 57k-line external dependency disappears. Complexity
moves from "keep our DXIL inside what dxil-spirv and the validator accept" to "produce valid
structured SPIR-V ourselves". The second is harder to get right once, easier to keep right.

### 4.2 Translation and precompile time

* The ~2-2.5 h re-bake after a translator change (PLAN.md cost note; ~540-645k pipelines) is the
  **driver compiling pipelines**. The shader-side translation of the whole store (25.7k
  containers, translate-dir + dxil-probe, plus 518 pipelines) took **638 s cold** on 2026-12-04
  (STATE.md). The dxil-probe share is a part of those ~10 min: one process spawn per shader
  (`tools.rs:675-700`), file round trip, dxil-spirv parse/structurize. **(estimate)** Removing it
  saves at most a few minutes per full translation, <5 % of a re-bake.
* The bake itself is unchanged by the format: any change to the SPIR-V re-bakes. **Migrating costs
  extra re-bakes** (one per migrated stage family), and each must be grouped with other translator
  changes (PLAN.md cost note).
* Driver compile time scales with SPIR-V size and CFG complexity **(assumption)**; a direct emitter
  can produce leaner SPIR-V than dxil-spirv's (e.g. no wide-root composite juggling per access), but
  this is not measured and is not a reason on its own.

### 4.3 Final RDNA3 ISA quality

Measured from the existing artefacts (console GFX10 disassembly vs RGA gfx1101 of the SPIR-V of
the 2026-12-04 profile; instruction classes, counts; RGA compiled without the required subgroup
size, so host `s_*_b64`/saveexec are inflated by wave64; `s_delay_alu` is RDNA3 scheduling, not
overhead):

| shader (GPU ms/frame) | console | host | `v_cndmask` c/h | `v_cmp*` c/h | waits c/h | lane r/w c/h | vmem c/h | `v_*_legacy` (console) |
|---|---|---|---|---|---|---|---|---|
| f22a76fc (12.9) | 3934 | 9157 | 230 / 875 | 352 / 790 | 174 / 937 | 4 / 15 | 136 / 247 | 110 |
| 6d7fe774 (9.2) | 9416 | 20104 | 423 / 1578 | 706 / 1410 | 520 / 1941 | 87 / 449 | 421 / 585 | 63 |
| 2dc364df (2.5) | 1901 | 4290 | 96 / 502 | 89 / 328 | 95 / 440 | 3 / 5 | 22 / 36 | 285 |
| a5dcdb5a (2.0) | 19576 | 44584 | 644 / 5857 | 959 / 3324 | 1236 / 4856 | 282 / 2141 | 414 / 461 | 2780 |
| a47d0bb7 (1.5) | 18233 | 38753 | 597 / 3508 | 833 / 3236 | 1189 / 4568 | 82 / 1126 | 225 / 364 | 2775 |

Attribution of the overhead (**estimate**, from the classes above and the lowering code):

* **Per-lane guards and EXEC emulation** (`v_cmp`/`v_cndmask`, extra branches): structurisation
  design (`structure.rs`). Same in SPIR-V.
* **Legacy multiplies** (compare + select, `rdna::LEGACY`, `mod.rs:447-450`): a5dcdb5a and a47d0bb7
  have ~2.8k each, matching most of their `v_cndmask` excess. No SPIR-V op either; unchanged.
* **Lane reads / waterfalls** (`v_readfirstlane`/`v_readlane`, up to x8 on a5dcdb5a): values our
  per-lane form makes divergent (scalars written in per-lane regions, heap indices from per-lane
  loads). IR/lowering design; unchanged by format. Real lever: keep wave-uniform values uniform in
  the lowering (e.g. scalar regions, `BroadcastFirst` where provably uniform), available in both.
* **Waits and vector memory** (`s_waitcnt` x3-5, vmem 1.1-1.8x on the top 5, up to 4.8x on
  e8c96235): partly descriptor reads (pass B changes it), partly **title loads split per dword**:
  `opt::WIDE` is off by default (`opt.rs:56-70`; "the driver joins the loads" was measured on another
  driver) and the wide-root patch disables dxil-spirv's vectorized path (`xuma.patch:177`).
  **Correction (section 8.2, measured):** the final ISA does *not* keep them split: the AMD
  compiler merges adjacent dwords (f22a76fc: console 5 `global_load_dwordx4`, host 55
  `global_load_b128`; 82a2ad6d: 363 `buffer_load_dwordx4` vs 220 `b128` + 48 `b96` + 32 `b64`). The
  vmem excess is elsewhere (descriptor fetches, extra checks). The DXIL chain costs little here.
* **Format-specific small wins** with direct SPIR-V: `FMid3AMD` for `v_med3`, native float LDS
  min/max, clustered/rotate/swizzle subgroup ops for DPP and permlane, exact cache-control
  semantics. **(estimate)** a few percent on the shaders that use them, 0 elsewhere.

Overall **(estimate)**: direct SPIR-V with the same IR and lowering gives **0-10 % fewer host
instructions** on the top compute shaders and no change in VGPR pressure (VGPR 80-242 is set by our
value lifetimes and the guard form). The x2.2 ratio is reduced by IR/lowering work (uniformity,
guard elimination, legacy-mul proofs, load widening), which is **equally possible in both chains**.

### 4.4 Fidelity and ease of validation

* Gains: we decide merge/reconvergence points (today dxil-spirv's structurizer and its heuristics
  do, on DXIL it was not built for); 64-bit title addresses without the split; Vulkan memory model
  semantics expressible; no DXIL validator rules shaping the lowering; one layout definition.
* Losses/risks: we must produce **valid** structured SPIR-V for 25.7k containers. A structurizer bug
  is a silent miscompile or a driver crash (this driver crashes on invalid pipelines). Mitigation:
  `spirv-val` on every module in tests and in the bake, `check_spirv`, differential testing against
  the DXIL chain during migration.
* Today's semantic tests (`valu_tests.rs`, `wave64_tests.rs`, `waterfall_tests.rs`, ...) execute
  DXIL on **D3D12** (AMD's D3D12 compiler and WARP), not the chain that runs in XUMA (dxil-spirv +
  amdvlk64). A Vulkan execution harness is needed **in either case** for honest validation; with it
  the differential test DXIL-chain vs direct-chain is cheap.

### 4.5 Hardware RT

Lifting (`rayquery.rs`, 7.7k lines: loop recognition, live-out analysis, per-query refusal) is
unchanged. Emission (`shader.rs:582-725`, ~15 ray-query ops) maps 1:1 to `OpRayQuery*KHR`. The heap
TLAS path (`TLAS_KEYS` lookup -> SSBO at set 0 binding 7 -> dxil-spirv's bindless RTAS array) becomes
"lookup -> 64-bit address -> `OpConvertUToAccelerationStructureKHR`" with no binding at all. A
genuine simplification, but small: the open items of pass E (the 35 software loops in 10 programs)
are analysis problems, not format problems.

### 4.6 Removing DXIL and dxil-spirv

Removes: a C++ toolchain, a forked third-party library with a patch to rebase, a process per
shader, a second layout definition, DXIL validator constraints, and the risk class "our non-DXC
DXIL hits an untested dxil-spirv path". Adds: ownership of a SPIR-V structurizer and of SPIR-V
validity. Independence improves; responsibility increases.

---

## 5. Migration strategy

### 5.1 Backend on the existing IR, not an IR redesign

Redesigning the IR (shadPS4-style passes over a new IR) would rewrite ~40k lines of proven
semantics (structurisation proofs, wave-structure retries, resource tracking, pass B, pass E) for no
fidelity gain attributable to the redesign. Rejected.

Recommended shape:
1. Rename the in-memory module into a backend-neutral host IR and replace stringly `dx.op.*` calls
   by a typed intrinsic enum (`HostOp::Sample{..}`, `WaveReduce{..}`, `RayQuery*`, `TitleLoad{ptr,
   width}`...). The DXIL writer keeps working from it (it maps the enum back to `dx.op`), so the
   change is translation-neutral and testable byte-for-byte against today's output.
2. Title memory as a first-class `TitleLoad/Store/Atomic(addr64, width, semantics)` in the host IR;
   the DXIL writer lowers it to the split form, the SPIR-V writer to PSB pointers.
3. A **SPIR-V writer** for the host IR: types/constants/capabilities, interface variables and
   builtins, bindings from `layout.rs` constants (one definition), push block from `shader.rs`
   constants, wave size and meta directly into `HostShader`.
4. A **structurizer** from our reducible CFG to SPIR-V structured form (merge/continue
   construction, single latch, exit unification, as the goto-elimination of yuzu/shadPS4 or
   dxil-spirv's algorithm). Best placed on the host IR after `opt.rs`, so the lowering's own
   generated blocks (guards, CAS loops, waterfalls) are covered too.
5. Per-stage switch in the translation fingerprint (`XUMA_SPIRV_DIRECT=cs|cs,ms|all`), removed once
   every stage is migrated (no permanent dual path).

### 5.2 Complexity per instruction family and shader type (estimates)

| Family / stage | Effort | Notes |
|---|---|---|
| SALU/VALU integer and float, conversions, bit ops | low | 1:1 to SPIR-V core/GLSL.std.450; already lowered to generic ops |
| Wave ops, DPP, permlane, ballot | low-medium | `GroupNonUniform*`; clustered ops are an improvement opportunity, not a requirement |
| LDS, barriers, atomics | medium | memory semantics and scopes must be chosen explicitly (exactness) |
| By-address memory | low | PSB pointers; simpler than today |
| Descriptors (heap, pass B, samplers, static samplers) | medium | reproduce today's bindings exactly first; heap extension later |
| Image/sample/gather/LOD | medium-high | many operand forms; DXIL rules already encode hardware rules; tests exist |
| Compute (CS) | **first**: no I/O signatures; 65-72 % of GPU time (`profile-2026-12-04.md`); 2682 containers |
| Mesh (MS) | medium | output arrays, per-primitive, `OpSetMeshOutputsEXT`, culling primitive rule |
| Vertex (VS) + rectangle-list GS (`rect.rs`) | medium | locations replace signature rows; `rect-gs` tool to port |
| Pixel (PS) | high | interpolation modes and barycentrics, helper lanes/demote, early depth, interlock (ROV), sample mask, discard semantics |
| RT lifting output | low | ~15 ops; heap TLAS simpler |
| Structurizer | **high, the critical path** | must accept every CFG the 25.7k containers and the wave-structure retries produce |

**(estimate)** Compute-only backend + structurizer + harness: 3-5 weeks of focused work; all
stages: 8-12 weeks, plus one re-bake per migrated stage family. Pass E's port is the scale
reference.

### 5.3 Representative PoC (offline, no game run)

Compute only, on the profile's heaviest programs (`profile-2026-12-04.md`, scratchpad `rank.md`):
* **f22a76fc** (12.9 ms) and **6d7fe774** (9.2 ms): BVH walks, lifted to ray queries (pass E): RT
  emission, title loads, waits.
* **a5dcdb5a** (2.0 ms, 242 VGPR, 2780 legacy multiplies, x8 lane reads) and **a47d0bb7** (1.5 ms):
  guard/uniformity-heavy, the worst ISA ratios in absolute count.
* **2dc364df** (2.5 ms): non-RT, image-heavy.
* **e8c96235** (0.37 ms, ratio 3.93, vmem 334/69, 168 lane reads): the by-address worst case.
* Plus one wave64 program that needs the local-wave or wave-wide forms (from `WAVE64-RETRY` logs),
  to exercise the structurizer on retried CFGs.

### 5.4 Objective comparison method

1. **Validity**: `spirv-val --target-env vulkan1.3` on every module; `layout::check_spirv`; driver
   compile through `vk-xlcost` (same layout as a run).
2. **Functional equivalence**: a Vulkan execution harness (replacing `host.rs`'s D3D12 role): run the
   DXIL-chain and direct-chain SPIR-V of the same container on synthetic inputs (the existing
   `valu_tests`/`wave64_tests` programs first), compare outputs bit for bit; then on captured
   frames with `vk-replay` (title memory and descriptors replayed), diff every UAV/RT output.
3. **ISA**: RGA gfx1101 **with the run's subgroup size**, instruction counts by class (as in 4.3),
   VGPR/SGPR, occupancy, `v_readfirstlane`, `s_waitcnt`, vmem count; `vk-xlcost` statistics from the
   real driver.
4. **GPU time**: in-game A/B on the bench save, gpuprof per dispatch for the PoC shaders, PresentMon
   median/P95/P99, both variants on the same build (switch in the fingerprint), STRICT for the
   accepted variant. Picture vs console video (`vmatch.py`).
5. **Translation time**: wall time of the full-store translation, both chains.

Decision thresholds for going beyond the PoC **(proposal)**: 100 % `spirv-val` clean and bit-exact
on the harness for the PoC set, and either (a) >= 5 % less GPU time on the PoC shaders, or (b)
equal GPU time and the planned removal of dxil-spirv for all stages accepted as maintenance gain.

### 5.5 Timing relative to passes B-H

* Not during B (direct descriptors still changing the resource lowering), E (open loop analysis,
  first in-game RT validation), F (fidelity: we need a stable translator to attribute differences),
  G (intermittent corruption: changing the whole shader chain would confound every hypothesis).
* Best moment: **start of pass H's shader work**, when PLAN.md H already asks to "reduce shader
  translation overheads" with vk-xlcost + RGA and re-bakes are planned anyway. The step-1 refactor
  (typed host intrinsics, translation-neutral) can be done earlier at no bake cost.

---

## 6. Risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Structurizer miscompiles or rejects rare CFGs (wave-structure retries, threaded edges, lifted loops) | medium | silent picture errors or driver crashes | spirv-val everywhere; differential testing on the full store; keep DXIL chain until a stage family is 100 % clean |
| Reconvergence differs from today and changes wave-op results | medium | fidelity regressions in wave-op-heavy passes (light tiling, scalarised loops) | maximal reconvergence mode; harness tests of `own_bits`/`wave.rs` idioms; console video compare |
| AMD Windows driver behaves differently on our SPIR-V shapes than on dxil-spirv's (untested paths) | medium | crashes at bake (vk129 class) | `spirv-reduce` workflow already proven; compile every module once offline before a run |
| Extensions assumed (AMD ballot/trinary, descriptor heap, atomic float) absent on this driver | low-medium | small wins lost | query at device creation; they are optional improvements |
| Effort underestimated, competes with B-G | high if started now | delays the 30 fps goal | do not start before H; compute-only PoC first with hard thresholds |
| Extra re-bakes | certain | ~2.5 h each | group with other translator changes; one per stage family |

## 7. Recommendation

> Revised by section 8.7 (lowering redesign C). This section stays as the answer for B, i.e. a
> format change with the lowering kept as it is.

**Do it later, under conditions. Do not do it now. Do not redesign the IR.**

Reasons:
1. DXIL *is* architectural debt for a Vulkan-only XUMA: ~4-5k lines of ours plus a patched 57k-line
   C++ dependency exist only to be undone by dxil-spirv; it forces the 64-bit title address split,
   duplicates the layout contract, shapes the lowering around validator rules, and has already
   cost an incident because our DXIL is not DXC-shaped (`9b506ef7`) and a driver crash through
   dxil-spirv's binding model (vk129).
2. But the debt is **not** where the frame time is. The x2.2 instruction overhead is mostly our
   structurisation/lowering design (guards, legacy multiplies, uniformity), which a SPIR-V backend
   carries over unchanged and which can be reduced inside the current chain. The re-bake time is
   the driver's, unchanged by the format.
3. The replacement has one hard part we do not own today (structured CF) and needs a Vulkan test
   harness we should build anyway.

**Expected benefits (estimates):** 0-10 % fewer host instructions on memory-heavy compute shaders
(wider title loads, fewer waits), a few percent more where AMD extensions/subgroup forms apply;
translation of the store a few minutes faster; removal of dxil-spirv, the patch, the probe and a
C++ toolchain; one layout definition (C7 gaps closed); simpler pass E binding; reconvergence under
our control. No change expected in VGPR use or in the re-bake duration.

**Do now (no bake, no risk):** build the Vulkan execution harness for the semantic tests (they
currently validate DXIL on D3D12, not the chain XUMA runs); keep pass-H ISA work (uniformity,
guards, `WIDE` loads) in the IR/lowering where both chains benefit.

**Trigger** (any one starts the PoC of 5.3):
* pass H shader work begins (default timing); or
* a fidelity or stability defect is traced to dxil-spirv (structurizer, binding model,
  reconvergence) and cannot be fixed by a small, upstreamable change; or
* a pass needs something DXIL cannot express and would require a second dxil-spirv patch (vector
  BDA loads beyond the current patch, Vulkan memory-model semantics for coherence work in G,
  descriptor heap model, AMD subgroup extensions); or
* dxil-spirv upstream changes break our patch or our non-DXC input again.

Then: compute-only PoC on the six shaders of 5.3, judged by the thresholds of 5.4; if met, migrate
CS -> MS -> VS -> PS behind one fingerprint switch, one re-bake per family, and delete the DXIL path
when the last family passes STRICT and the console comparison.

## 8. Lowering performance: A vs B vs C (follow-up, 2026-12-05)

* **A**: RDNA2 -> IR -> current lowering -> DXIL -> dxil-spirv -> SPIR-V (today).
* **B**: RDNA2 -> IR -> current lowering -> SPIR-V (sections 1-7).
* **C**: RDNA2 -> IR -> lowering redesigned for Vulkan on RDNA -> SPIR-V.
* **A+** (control, added here): A with the format-independent parts of C. It separates what the
  *format* gives from what the *lowering* gives.

Data: RGA gfx1101 ISA and console GFX10 disassembly of the profile's top compute shaders (scratchpad
`xlc/rga`, `xlc/con`), driver statistics from `vk-xlcost` at the run's subgroup size
(`xlc/host.tsv`), counted offline with two small scripts (scratchpad `study/hist.py`,
`study/legacy.py`). Only aggregate counts are reported (no title code). Code at `1630b610`.

### 8.1 Measurement caveats to fix first

1. **Wave size.** The nine shaders examined are console **wave32** programs (`wave64=false` in the
   disassembly header, except c4183d3c), and the run makes them with `requiredSubgroupSize = 32`
   (`host.tsv` column `subgroup`, `pipejob.rs:80-103`). RGA compiled their SPIR-V **without** a
   subgroup size, i.e. at wave64. The host's `s_*_b64`, `saveexec_b64` and the SGPR spill traffic
   in the profile's table are therefore inflated relative to the run. The 2.22 ratio is an upper
   bound. A fair ISA comparison needs a wave32 compile (RGA with a pipeline-state file carrying the
   subgroup size, **to verify that RGA honours it**, or the driver's own statistics only).
2. **RDNA3 `s_delay_alu`.** RDNA3 emits `s_delay_alu` dependency hints that RDNA2 code does not
   have. They are counted as instructions but are not translation overhead. On a5dcdb5a, scheduling
   and no-op instructions are 452 on the console vs 5,143 on the host. Without them the
   host/console ratio is **2.06**, not 2.28.

### 8.2 Overhead sources, one by one

Table of the measured excess (host - console, RGA wave64, so some scalar counts are upper bounds):

| shader | console | host | `v_cndmask` | `v_cmp*` | SALU mask ops (`s_*` incl. b64) | waits | `v_readlane`/`v_writelane` | `v_readfirstlane` | VGPR c->h (driver, wave32) | SGPR c->h |
|---|---|---|---|---|---|---|---|---|---|---|
| f22a76fc | 3934 | 9157 | 230->875 | 352->790 | 652->1611 | 174->937 | 2->12 | 2->3 | 71->107 | 47->86 |
| 6d7fe774 | 9416 | 20104 | 423->1578 | 706->1410 | 1534->3247 | 520->1941 | 4->408 | 83->41 | 86->124 | 92->107 |
| 2dc364df | 1901 | 4290 | 96->502 | 89->328 | 172->534 | 95->440 | 0->0 | 3->5 | 64->95 | 82->94 |
| a5dcdb5a | 19576 | 44584 | 644->5857 | 959->3324 | 2695->7062 | 1236->4856 | 190->2035 | 92->106 | 146->216 | 105->107 |
| a47d0bb7 | 18233 | 38753 | 597->3508 | 833->3236 | 2453->6408 | 1189->4568 | 14->1024 | 68->102 | 128->156 | 96->107 |

Console registers are the highest register index referenced in the disassembly, plus one. Host
registers are `numUsedVgprs/Sgprs` from the real driver at wave32. 107 is the ceiling.

Each source below is described with (1) why it exists, (2) whether it is intrinsic to translating
machine code or inherited from DXIL, (3) whether another IR or a dedicated SPIR-V lowering removes
it, (4) whether it is achievable in A, and (5) the gain.

**S1. Legacy multiplies (`v_mul_legacy_f32`, `v_mac/fma_legacy_f32`).**
(1) The console multiplies with the DX9 rule 0 x anything = 0 (2,763 in a5dcdb5a, 2,756 in
a47d0bb7, 282 in 2dc364df). `legacy_mul` (`lower.rs:4848-4880`) emits a multiply plus, unless
range facts prove it unnecessary (`bounded`, a finite non-zero constant, `a == b`), a min of
absolute values, a compare and a select: 2-3 extra instructions each. `legacy_fmad`
(`lower.rs:4898-4919`) emits a fused multiply-add plus two compares, an or, an add and a select.
(2) Intrinsic. The operation exists on RDNA3 (`v_mul_dx9_zero_f32`), but **neither DXIL nor SPIR-V
(core, KHR, or any `SPV_AMD_*` we know) can express it**, and the AMD compiler does not recognise
the select pattern: 0 `dx9`/`legacy` instructions in every host ISA examined (measured).
(3) No IR removes it by itself. A dedicated lowering can **prove more products exact**: the rule
only matters when one factor is 0 and the other infinite or NaN. A forward finiteness analysis
(values from unorm/snorm formats, `saturate`/clamp/`med3` with finite bounds, sin/cos, finite
constants, `v_rcp` of a value proven non-zero...) extends today's local `bounded` check (12 bits of
range). 17-19 % of these multiplies have a scalar operand (measured: 472 of 2,763; 535 of 2,756);
there the zero test is uniform and can be hoisted to scalar code. Only 2-3 % sit in `pow`
expansions (log -> multiply -> exp, measured), so idiom matching helps little.
(4) Yes, entirely: the analysis is on our IR.
(5) a5dcdb5a/a47d0bb7: ~5.5-8.3k instructions each, 22-33 % of their excess. **(estimate)** A
finiteness analysis may prove 30-60 % of them, saving 2-5k each. The remainder is irreducible
without driver support. A request to AMD for an extended instruction, or an LLPC pattern for the
select form, is the only route to zero. That is outside our control and **outside SPIR-V-vs-DXIL**.

**S2. Per-lane guards as selects (EXEC emulation).**
(1) `structure.rs` gives each vector instruction a guard where it cannot prove that EXEC holds.
`write_placed` (`lower.rs:5529-5547`) then lowers a guarded VGPR write to
`select(guard, new, old)`, tagged `Tag::Guard`, which costs one `v_cndmask` per written dword. It
keeps the old value live (VGPR pressure), and the guard boolean live (a lane mask: SGPR pressure).
Only stores, atomics and side-effecting ops use real branches (`begin_guarded`, `lower.rs:5632`,
25 call sites). On the console, EXEC masks the write for free.
(2) Intrinsic in part: host lanes outside the console EXEC must not change. The *form*, a select
per instruction, is ours. Neither DXIL nor dxil-spirv imposes it.
(3) **Yes: region-based EXEC.** Group the runs of vector instructions under the same guard into one
`if (guard) { ... }` region. The phi at the join is then lowered by the AMD compiler to an
EXEC-masked write into the same register (no `v_cndmask` once coalesced), exactly what the console
does with `s_and_saveexec` / restore. shadPS4 does this at the CFG level (`control_flow_graph.cpp`:
`is_open_scope`/`is_close_scope` on `s_and_saveexec`, `v_cmpx`, EXEC restores;
`SplitDivergenceScopes` makes each scope a block entered on `Execnz`). Our proof-based guard
elimination stays; only the emission changes. Cost: more blocks, so structured CF and reconvergence
must be right (S5).
(4) Achievable in A as plain `if` blocks, but then the region shape goes through dxil-spirv's
structurizer, and the new CFG shapes are exactly the kind that already hit its untested paths
(`9b506ef7`). Cleaner in C, where we write the merge blocks.
(5) `v_cndmask` excess not explained by S1: a5dcdb5a ~2.4k, 6d7fe774 ~1.1k, f22a76fc ~0.5k,
a47d0bb7 ~0.1k, 2dc364df ~0.1k. Plus the compares and mask combinations that build guards (part
of the `v_cmp` and SALU excess). **(estimate)** 60-90 % of that removable. Also lower VGPR pressure,
because old values no longer stay live across guarded writes.

**S3. SGPR pressure and SGPR spills to VGPR lanes.**
(1) The driver reports 107 SGPRs (the ceiling) for 6 of the 9 shaders at wave32 (a seventh at 106). In the wave64 RGA
compile, `v_writelane`/`v_readlane` (the LLVM AMDGPU spill of SGPRs into VGPR lanes) go from 190 to
2,035 on a5dcdb5a and from 14 to 1,024 on a47d0bb7. The console fits in 105/96 SGPRs without
them. The sources are live lane masks (guards, compare results kept for later guards, EXEC copies
turned into booleans), 64-bit address and descriptor values, and the in-shader address checks (S6).
(2) Ours: a consequence of S2/S6 and of how many booleans the structurisation keeps live.
(3) Removing select-guards (S2) and the checks (S6) removes most live masks. In wave32 every mask is
one SGPR, not two: C must compile and measure at the run's wave size. No IR-level "SGPR" annotation
exists in SPIR-V or DXIL. The pressure can only be reduced by having fewer live uniform values.
(4) Yes.
(5) **(estimate)** Most of the lane-transfer excess (1-2k instructions on the two heaviest; at
wave32 the measured number is unknown, see 8.1), plus the latency of spill traffic in loops.

**S4. `v_readfirstlane` and waterfalls.**
(1) Measured: **not** a major source. Host and console counts are close (a5dcdb5a 106 vs 92,
a47d0bb7 102 vs 68, 6d7fe774 41 vs 83, e8c96235 168 vs 155). The console's own waterfall loops are
recognised and lowered to per-lane (`NonUniform`) handles (`lower.rs:8524-8528`, 10210-10218,
`resource::Waterfall`). `v_readfirstlane` lowers to `WaveReadLaneFirst`, or with a guard to ballot +
two `firstbitlow` + `WaveReadLaneAt` (`lower.rs:5969-5994`). The two-host-wave exchange machinery
(`lower.rs:10229-10287`) is not used on AMD (`set_host_max_wave(64)`, `lower.rs:1574`).
(2)-(4) The guarded form could use `OpGroupNonUniformBroadcastFirst` inside the guard region (C, S2)
instead of the ballot sequence. Same in DXIL with a region.
(5) Small: tens of instructions per shader **(estimate)**. The "lane r/w" column in
`profile-2026-12-04.md` is dominated by S3's spills, not by waterfalls.

**S5. Uniformity loss at joins (scalar values that become per-lane).**
(1) The structuriser turns the console's EXEC-based branches (`s_cbranch_execz`, `s_and_saveexec`)
into per-lane branches on the lane's own bit (`structure.rs:1-16`). For the AMD compiler's
uniformity analysis, a phi after a divergent branch is divergent. So a console SGPR value joined
there (a descriptor index, a loop counter, a base address) becomes a VGPR value. It then gets
`v_readfirstlane` before each scalar use, or a waterfall if used as a descriptor index without
proof. The translator has its own uniformity analysis (`lane_uniform`, `lower.rs:964-1066`), but
uses it only for the two-host-wave case (`lower.rs:2227`).
(2) Ours: the console knows these values are uniform (they live in SGPRs). We drop that fact.
(3) **Yes, and this is where C differs most.** On AMD, compute runs at the console's wave size
(`pipejob.rs:80-103`), so **one host wave is exactly one console wave** for compute when the group
size is a multiple of it (to make it a guarantee: `REQUIRE_FULL_SUBGROUPS`, not set today). The
console's wave-level control flow is then valid host control flow. A console `s_cbranch_execz`
becomes a **uniform** branch on `OpGroupNonUniformAny(lane_bit)`, whose result the compiler knows
is uniform, with the per-lane region (S2) inside. Every SGPR value then stays in uniform control
flow and therefore scalar. Where a join is still divergent, a console SGPR value can be re-asserted
uniform with `OpGroupNonUniformBroadcastFirst` (exact: the console guarantees one value per wave).
Supporting tools: `SPV_KHR_maximal_reconvergence` (enabled when present, `umem/src/lib.rs:815`),
`VK_KHR_shader_subgroup_uniform_control_flow`. The SPIR-V `Uniform`/`UniformId` decoration exists,
but whether the AMD compiler uses it is **unknown (to test in the PoC)**. Pixel shaders: host waves
hold different pixels than console waves, so this applies only where the value is uniform by
construction (constants, SCC branches). Today's per-lane form stays there.
(4) Achievable in A (`WaveActiveAnyTrue`, `WaveReadLaneFirst`), but the wave-level branch structure
must survive dxil-spirv's restructuring. C makes it explicit.
(5) Hard to count from ISA alone: it shows up inside S3, the SALU and waits columns, and VGPR
counts. **(estimate)** Part of the VGPR excess (a5dcdb5a 146->216) and most SGPR-to-VGPR traffic
come back. Demonstrable only by the PoC.

**S6. Address checks and diagnostics inside production shaders.**
(1) Each by-address access (or run of loads) goes through `memory` (`lower.rs:3800-3890`): masks
the high bits, compares with the window end, applies two selects, then runs a per-lane branch
(`begin_guarded(past)`) holding two atomics and two stores that count past-the-window addresses
per shader (`FLAT_PAST`, `FLAT_PAST_TABLE`). With `BOXON_PAGE_USAGE=1` it also marks pages. That is
~6 ALU, one divergent branch (saveexec + exec restore) and two extra live values per access or run.
(2) Ours (a rule 5/32 run-time check). ARCHITECTURE.md section 5 says "diagnostics are switches
outside production shaders".
(3)-(4) Remove from production translations in A as well as in C. Unbound pages already read 0
through the sparse window (`feasibility.md`). The check becomes a STRICT/diagnostic translation
switch.
(5) **(estimate)** f22a76fc/6d7fe774 (by-address walkers; most of their loads are lifted away by
pass E, the rest keep it): ~5-10 % of instructions on by-address-heavy shaders; fewer branches and
live SGPRs.

**S7. Waits (`s_waitcnt`) x3-5.**
(1) More memory instructions in flight (S6 stores, descriptor fetches), and guard branches that
break load clauses: the compiler waits before every branch region that uses a loaded value.
(2)-(4) Consequence of S2/S6 and the descriptor path (pass B). Not format-specific.
(5) **(estimate)** 30-50 % of the excess with S2 and S6 fixed. Matters more for time than for count.

**S8. Loads and vector memory.**
(1) `raw_dwords` (`lower.rs:7316-7338`) issues one call per dword unless `opt::WIDE` is on
(`opt.rs:56-70`, off by default), and the wide-root patch disables dxil-spirv's vectorized
access (`xuma.patch:177`).
(2)-(5) **Measured: the final ISA merges them** (section 4.3 correction: hosts have *more*
`b128` loads than consoles have `x4`). With PhysicalStorageBuffer pointers, C would emit one
`Aligned` `uvec4` load per console x4 load (`OpLoad ... Aligned 4`, `Nontemporal` for `slc`). This
removes a dependency on the compiler's merging but **no measured instruction gain**. Remaining vmem
excess (e8c96235: 334 vs 69) is descriptor fetches. Pass B addresses that, not the format.

**S9. Float semantics spelt out.**
(1) `max_min` (`lower.rs:4618-4636`: -0 < +0, off on RDNA hosts via `rdna::MAX_MIN`), `med3`
(`lower.rs:4755`), `fract`, `trig_turns`, LDS float min/max as a CAS loop (`lower.rs:6404-6430`,
"DXIL has no float atomics on group-shared memory"), `ftz` (`lower.rs:4882`, 3 call sites; console
MODE not modelled).
(2) Mostly intrinsic. The LDS float atomics and `med3` spellings are DXIL-inherited.
(3) C/SPIR-V: `FMid3AMD`/`FMin3AMD`/`FMax3AMD` (`SPV_AMD_shader_trinary_minmax`), float LDS
min/max (`VK_EXT_shader_atomic_float2`, if its NaN/-0 rules match RDNA2: test with the existing
`valu_tests` cases), per-entry denorm/rounding modes (`SPV_KHR_float_controls`:
`DenormPreserve`/`DenormFlushToZero`/`RoundingModeRTE`, `float_controls2`) instead of `ftz` code.
(4) No for these three. DXIL has only a coarse fp32 denorm mode.
(5) Small on the measured shaders (med3 58 per heavy shader, max/min ~290 now native). Larger only
on LDS-atomic-heavy passes **(estimate: <2 % overall)**.

**S10. 16-bit and packed math.** None of the measured heavy shaders uses `v_pk_*` (0 on console and
host). f16 instructions are few, except 6d7fe774's 171 host conversions (the software node test's
half-precision node fields, gone where pass E lifts the loop). Native `Float16`/`Int16` in C is
possible and as possible in A (SM 6.2 types). No measurable gain on today's top list.

**S11. MAD/FMA.** FMA counts are at parity (a5dcdb5a 2,535 console vs 2,671 host;
`FMad` -> `GLSL.std.450 Fma`). No gain.

**S12. Descriptor transformations.** Descriptor index math, raw twins, slot strides
(`heap_index`, `raw_twin`, `slot_stride`, `lower.rs:8620-9100`) and the per-type binding emulation
(`layout.rs:20-28`). Pass B already moves this to direct record reads. C adds the option of one heap
(`VK_EXT_descriptor_heap` / `SPV_EXT_descriptor_heap`, untyped heap indexing, **availability on this
driver to verify**), which removes the per-type binding fan-out. Gain unknown until pass B's final
form is measured.

### 8.3 Registers and occupancy

Waves per SIMD, wave32, from register counts only (**assumption**: RDNA2 1,024 VGPRs per lane slot
per SIMD with granule 8; RDNA3 gfx1101 1,536 with granule 24; cap 16; LDS and barriers ignored):

| shader | console VGPR -> waves | host VGPR -> waves |
|---|---|---|
| f22a76fc | 71 -> 14 | 107 -> 12 |
| 6d7fe774 | 86 -> 11 | 124 -> 10 |
| 2dc364df | 64 -> 16 | 95 -> 16 |
| a5dcdb5a | 146 -> 6 | 216 -> 7 |
| a47d0bb7 | 128 -> 8 | 156 -> 9 |
| e8c96235 | 60 -> 16 | 168 -> 9 |

RDNA3's larger register file absorbs most of the VGPR growth. Occupancy is a real loss only on some
programs (e8c96235 16 -> 9). **Instruction count and latency (S1, S2, S3, S6, S7) matter more than
occupancy** for the heavy list. SGPRs at the 107 ceiling (S3) are the register problem that
matters.

### 8.4 What shadPS4 and Mesa ACO do, and what fits

* **shadPS4** ([shader_recompiler](https://github.com/shadps4-emu/shadPS4/tree/main/src/shader_recompiler)):
  EXEC scopes become CFG regions (`frontend/control_flow_graph.cpp`: `MakeCondition` maps
  `s_cbranch_execz/execnz` and `v_cmpx` to `Condition::Execz/Execnz`; `IgnoresExecMask` exempts
  SALU, SMEM, `v_readlane`/`v_writelane`/`v_readfirstlane`; `SplitDivergenceScopes` turns
  `s_and_saveexec` ... EXEC-restore scopes into a block entered on `Execnz`). Goto elimination to
  structured CF (`frontend/structured_control_flow.cpp`: `GotoPass`, `EliminateAsConditional`,
  `EliminateAsLoop`). IR passes in `ir/passes/` include `ssa_rewrite_pass.cpp`,
  `readlane_elimination_pass.cpp` (resolves `ReadLane` of a constant lane through `WriteLane`
  chains and phis), `inverse_ballot_elimination_pass.cpp`, `lower_wave64_pass.cpp`,
  `resource_discover_pass.cpp`/`resource_patching_pass.cpp` (V#/T# tracking), and
  `lower_buffer_format_to_raw.cpp`. Backend: SPIR-V through Sirit.
  **Fits:** region-based EXEC (S2), scalar instructions kept outside EXEC regions, readlane/writelane
  forwarding (relevant to wave.rs-type code), goto elimination as the structurizer technique.
  **Does not fit as is:** its EXEC model relies on compiler idioms. Ours proves guards
  (`structure.rs`), which is stronger and stays.
* **Mesa ACO** (`src/amd/compiler/`, with NIR's `src/compiler/nir/nir_divergence_analysis.c`):
  every SSA value has a divergence bit from NIR's analysis, and instruction selection
  (`aco_instruction_selection*.cpp`) puts uniform values in SGPRs (`RegType::sgpr`) and divergent
  ones in VGPRs. Booleans are lane masks in SGPRs, with dedicated phi lowering
  (`aco_lower_phis.cpp`). Uniform control flow is tracked separately from divergent control flow,
  and divergent `if`s are lowered with EXEC save/restore. Non-uniform descriptor access becomes
  waterfall loops in NIR (`nir_lower_non_uniform_access`) only where the index is divergent. SGPR
  spills go to VGPR lanes (`aco_spill.cpp`), the same mechanism as the LLVM AMDGPU `v_writelane`
  spills we see. ACO is not the AMD Windows driver's compiler, but the AMD Windows driver's LLVM
  backend works on the same model (a uniformity analysis decides SGPR vs VGPR).
  **Fits:** the lesson that uniformity must be *visible in the control flow* the compiler sees (S5).
  The compiler re-derives it, so a uniform value behind a divergent join is lost whatever the IR.
  So C must hand the driver uniform branches where the console had them.

### 8.5 Potential of C, separated by evidence level

a5dcdb5a, as the example of the heavy non-RT compute family. Host 44,584 vs console 19,576.
Excluding `s_delay_alu`/no-ops: 39,441 vs 19,124, ratio 2.06.

| Source | Excess (host - console) | C removes | Evidence |
|---|---|---|---|
| S1 legacy multiplies | ~5.5-8.3k | 2-5k (finiteness proofs) | count demonstrable; removal estimate |
| S2 select guards (+ guard compares/mask ops) | ~3-5k | 60-90 % | estimate |
| S3 SGPR spills to VGPR lanes | ~1.8k (wave64 compile) | 50-100 % | wave32 value unknown |
| S6 in-shader checks | part of SALU/VALU/branches | ~all | code demonstrable; count estimate |
| S7 waits | ~3.6k | 30-50 % | estimate |
| SALU/VALU rest (addresses, descriptor math, mask algebra) | ~4-6k | 20-50 % | estimate |

Theoretical result **(estimate)**: about 9-18k of the ~20k excess removable, i.e. **ratio 2.06 ->
~1.1-1.6, central ~1.3-1.5**. a47d0bb7 is similar (S1-dominated). f22a76fc/6d7fe774 are BVH walkers
whose traversal is replaced by pass E's lifting. Their post-lift form must be re-measured before
estimating. **Time** **(estimate)**: instruction reduction translates into time only on ALU-bound
dispatches. If C reduced non-RT compute dispatch time by 15-35 %, that would be ~6-15 ms/frame of
the ~40-50 ms of non-RT compute in `profile-2026-12-04.md`. **Nothing of this is demonstrated.**
What is demonstrated: the counts in 8.2, that loads are already merged (S8), that waterfalls are not
the issue (S4), the SGPR ceiling (S3), and that no SPIR-V route to `v_mul_dx9_zero` exists today
(S1).

Share of C's gain that needs SPIR-V rather than DXIL **(estimate)**: S1, S2, S3, S6, S7 and most of
S5 are format-independent (A+ can have them). SPIR-V-only: trinary min/max, float LDS atomics,
float controls, clustered/AMD subgroup ops, explicit merge/reconvergence control, a single
descriptor heap. That is a few percent of instructions, plus **robustness of the region-based CF**,
which A+ would push through dxil-spirv's structurizer.

### 8.6 Comparative PoC: A / A+ / C (offline first)

Scope: compute only. Shaders: a5dcdb5a, a47d0bb7 (S1/S2/S3-heavy), 2dc364df (image-heavy),
e8c96235 (occupancy and descriptor-fetch case), c4183d3c (wave64 console program), and the **lifted**
forms of f22a76fc and 6d7fe774 (pass E). No bake: only these shaders, compiled offline.

Variants:
* **A**: today's translation.
* **A+**: today's chain with (i) region-based guards, (ii) wave-level uniform branches +
  `WaveReadLaneFirst` re-assertion, (iii) no in-shader address checks, (iv) the finiteness analysis
  for legacy multiplies. This is the lowering redesign emitted as DXIL.
* **C**: the same lowering emitted directly as SPIR-V (minimal compute writer + structurizer for
  the PoC's shapes), plus the SPIR-V-only items of S9.

Measurements and decision criteria:
1. **Validity**: `spirv-val` clean; `layout::check_spirv`; driver compile through `vk-xlcost`.
2. **Functional equivalence**: bit-exact outputs of A vs A+ vs C on a Vulkan harness. This uses
   `valu_tests`/`wave64_tests` programs first, then the PoC shaders on captured inputs
   (`vk-replay`); any difference is investigated before counting gains.
3. **ISA at the run's wave size** (8.1): instructions by class, VGPR/SGPR, `v_writelane`/
   `v_readlane`, waits, occupancy. Driver statistics from `vk-xlcost` at wave32 as the reference
   for registers.
4. **GPU time** (only after 1-3 pass): one grouped in-game A/B with gpuprof on the bench save,
   with the variant behind a translation switch, and console video comparison.

Decision:
* **C over A+** only if C is >= 5 % better in GPU time on the PoC set, or equal with the
  maintenance case of sections 1-7 accepted.
* **The redesign (A+ or C) at all** if the instruction ratio drops >= 25 % on a5dcdb5a/a47d0bb7
  at wave32, or SGPRs fall below the ceiling with spills gone, with bit-exact outputs.
* **Stop** if the bit-exact criterion cannot be met for region-based EXEC on retried (wave64)
  forms.

Effort **(estimate)**: A+ items (i)-(iv) 2-3 weeks. The C writer on top of them 2-3 weeks for
compute (section 5.2).

### 8.7 Where it belongs in A-H (revised)

* The lowering redesign is now the **largest identified lever inside the translator**. Pass E
  removes the BVH traversals (~25 ms). The non-RT compute that remains is mostly title math run
  through our guards and expansions. Leaving it to the end of H means F's console comparisons and
  H's profile would be done on a lowering that is then rewritten. PLAN.md: "do not optimise
  components that a later pass will still change".
* Proposal: (1) **now**: the offline PoC of 8.6 and the wave32 measurement fix of 8.1, both with no
  bake and no game run, compatible with an in-progress diagnostic run (single RGA/xlcost compiles).
  (2) After pass E is validated in game and pass B step 3 is settled (both change the lowering's
  resource and RT paths): implement the chosen variant for compute, one re-bake, grouped with other
  translator changes. (3) Then pass F's acceptance and the H profile are done on the new lowering.
  Graphics stages follow in H.
* B alone (format change, same lowering) is not worth a separate step. If the PoC picks C, the
  SPIR-V backend of sections 1-7 comes with it. If it picks A+, DXIL stays until H, as in section 7.

**Revised recommendation:** run the A / A+ / C PoC now, offline. Expect the x2.2 (2.06 corrected)
to fall to ~1.3-1.5 on heavy non-RT compute through the lowering redesign (estimate). Expect a few
percent more, and a cleaner CF/reconvergence model, from emitting SPIR-V directly. Place the
implementation between E and F if the thresholds are met. Main risks: exactness of region-based
EXEC and wave-level branches (bit-exact harness first), and the structurizer for new CF shapes.

## Sources

Code (this repo, `a18d07cf`): `runtime/greenfield/vkshader/src/{emit/mod.rs, emit/lower.rs,
emit/shader.rs, emit/bitcode.rs, emit/bitcode/opt.rs, emit/container.rs, emit/validator.rs,
emit/host.rs, emit/wave.rs, emit/rayquery.rs, structure.rs, ir.rs}`, `runtime/greenfield/vkback/
{tools/probe.cpp, src/layout.rs, src/pipejob.rs, src/shader.rs, src/shader/tools.rs}`,
`runtime/third_party/dxil-spirv/{xuma.patch, README.md, BASE}`, `runtime/greenfield/umem/src/lib.rs`;
dxil-spirv b540c8a (`dxil_converter.cpp`, `opcodes/dxil/dxil_arithmetic.cpp`, `cfg_structurizer*.cpp`);
docs `PLAN.md`, `STATE.md`, `ARCHITECTURE.md`, `CONTRACTS.md`, `AUDIT-2026-12-05.md`, `pass-b.md`,
`pass-e.md`, `profile-2026-12-04.md`, `feasibility.md`, `runs/2026-12-05-night.md`; commit `9b506ef7`.
ISA class counts: scratchpad `xlc/con` and `xlc/rga` (2026-12-04 artefacts), counted offline.

External:
* shadPS4 shader recompiler: https://github.com/shadps4-emu/shadPS4/tree/main/src/shader_recompiler
* Ryujinx shader translator: `src/Ryujinx.Graphics.Shader` (original GitHub repository taken down in 2024; community forks)
* Sirit: https://github.com/yuzu-emu/sirit
* Xenia: https://github.com/xenia-project/xenia (src/xenia/gpu/spirv_shader_translator.cc)
* dxil-spirv: https://github.com/HansKristian-Work/dxil-spirv
* dxbc-spirv: https://github.com/doitsujin/dxbc-spirv ; DXVK 3.0 coverage: https://phoronix.com/news/DXVK-3.0-Release
* VK_EXT_descriptor_heap: https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_descriptor_heap.html ;
  SPV_EXT_descriptor_heap: https://github.khronos.org/SPIRV-Registry/extensions/EXT/SPV_EXT_descriptor_heap.html ;
  AMD Windows driver note: https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-WIN-25-30-17-02-EXPANDED-VLK-SUPPORT.html
* SPIRV-Tools: https://github.com/KhronosGroup/SPIRV-Tools ; rspirv: https://github.com/gfx-rs/rspirv
