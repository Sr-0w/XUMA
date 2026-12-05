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
  driver) and the wide-root patch disables dxil-spirv's vectorized path (`xuma.patch:177`). This is
  the one large class where the **DXIL chain itself** plausibly costs ISA. In SPIR-V a console
  `global_load_dwordx4` becomes one aligned `uvec4` load from one 64-bit pointer. It can also be
  attacked inside the DXIL chain (turn `WIDE` on, extend the patch). **(estimate)** 0-10 % of
  instructions on memory-heavy shaders, more in latency (fewer waits) than in count.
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
