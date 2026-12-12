# Audit: translator and pipelines (2026-12-12)

Branch `xuma/audit-translator`. Domain: `greenfield/vkshader`, `greenfield/translate`, the
dxil-spirv patch, `render/src/{translation,gfx,pipelines,compile,warm,contract}.rs`, the PE-side
pipeline code (`crates/xuma-gpu-vk/src/pipeline*`).

Method. Every row names the console reference its expected semantics rest on, in our words:
the console's D3D12 header contract (with its line in the 261000 header, "header" below), the
ISA of a named shader (the console compiler's disassembly of the store container), or a corpus
fact read from the shader store (`source.sqlite`: 1,533 recorded pipeline states, 88,579
pipelines; translations `tr-7db8cc5948110798`). Where only the API's own rule exists (fixed
function the console does not describe further), the row says so. vkback and vkd3d-proton are
cited only as the previous behaviour, never as the proof.

Status words: complete, incomplete, missing, not wired, violates invariant.

## Summary

| Status | Rows |
|---|---|
| complete (before the audit) | 17 |
| complete (fixed or made visible in this audit) | 13 |
| missing, in another domain (routed) | 1 |
| open, outside this domain (needs a probe, said why) | 1 |

Commits: c40d43c, 2611b13, a9e978e, 5ff8c2f, and the one carrying this document.

## 1. Graphics pipeline state (`render/src/gfx.rs`)

| # | Console input | Console reference | Received | Executed on Vulkan | Status | Fix | Test |
|---|---|---|---|---|---|---|---|
| 1.1 | Blend factors and ops | header `D3D12_BLEND` 1-19 (l. 12718), `D3D12_BLEND_OP` 1-5 (l. 12739): the API's numbering, unchanged on the console | PE stream subobject 8 -> `frame::gfx::RtBlend` | `blend_factor`, `alpha_factor` (a colour factor in the alpha slot reads alpha), `blend_op` | complete | - | `blend_factors_and_alpha` |
| 1.2 | Dual-source blending (a SRC1 factor on target 0) | header `D3D12_BLEND_SRC1_*` 16-19. ISA: pixel `0038b3b8` (in one of the 26 dual-source states) exports `mrt0` then `mrt1` (the second export is what the colour block reads as source 1) | same | was: SV_Target1 at Location 1, a second attachment; the SRC1 factor read whatever. Now: the pipeline's copy of the pixel module moves Location 1 to Location 0 Index 1 (`dualsrc.rs`), the other attachments take no writes | complete (fixed) | c40d43c | `dualsrc::*` (3), `dual_source_blending_writes_target_0_only` |
| 1.3 | Logic op | header `D3D12_LOGIC_OP`; corpus: no state enables it | `RtBlend.logic_enable` | `logic_op_enable` with `logic_op` | complete | - | - |
| 1.4 | Blend on an integer target | the API ignores blending there; Vulkan forbids it (VUID 06062) | same | blend off on integer formats | complete | - | `no_blending_into_an_integer_target` |
| 1.5 | Depth clip and clamp | header `D3D12_RASTERIZER_DESC.DepthClipEnable` (l. 12822). The console exposes clip apart from bias and clamp (`RSSetDepthBiasX(..., DepthClipEnable)`, l. 19118). That depth is always clamped to the viewport's range is the API's rasterizer rule; the console header adds no wording and it is fixed function (no ISA) | subobject 10 | was: `depthClampEnable` never set, the clip structure chained without checking the extension. Now: clamp on and clip from the state with VK_EXT_depth_clip_enable, clamp = !clip without it (`depth_clamp_clip`) | complete (fixed) | c40d43c | `depth_is_clamped_as_the_api_clamps` |
| 1.6 | `RSSetDepthBiasX` (depth bias, clamp, slope and clip set on the list, not in the pipeline) | header l. 19118 / 20611 | not received: no PE command-list slot and no `frame::decode` call handle it | - | missing (commands domain) | routed to the integrator | - |
| 1.7 | Conservative rasterization | header `D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON` = 1 (l. 12811), `RASTERIZER_DESC.ConservativeRaster`; corpus: 13 states | subobject 10 | was dropped. Now overestimate with VK_EXT_conservative_rasterization; a device without it refuses the pipeline (rule 32) | complete (fixed) | c40d43c | `conservative_rasterization_is_made_or_refused` |
| 1.8 | Depth bias (constant, clamp, slope) | header `RASTERIZER_DESC` fields | subobject 10 | static pipeline bias | complete | - | - |
| 1.9 | Fill, cull, front face | header `D3D12_FILL_MODE`, `D3D12_CULL_MODE`, `FrontCounterClockwise`; the translated shaders write the API's clip space and the viewport is flipped (negative height), so winding is judged in the same framebuffer space | subobject 10 | `polygon_mode`, `cull_mode`, `front_face` | complete | - | - |
| 1.10 | Depth and stencil compare, stencil ops | header `D3D12_COMPARISON_FUNC` 1-8 (l. 12627), `D3D12_STENCIL_OP` 1-8 plus the console's 9-16 (ONE, REPLACE_OP, AND, OR, XOR, NAND, NOR, XNOR, l. 12645); field order fail, depth-fail, pass (l. 12665). Corpus: ops seen 1, 2, 3, 6, 7; compares 2, 3, 4, 6, 8 | subobject 11/21 | `compare`, `stencil_op`. Was: an op past 8 silently KEEP. Now the pipeline is refused (Vulkan has no such op) | complete (fixed) | this commit | corpus fact; refusal inline in `build_graphics` |
| 1.11 | Read-only depth-stencil view | header `D3D12_DSV_FLAG_READ_ONLY_DEPTH` 1, `_STENCIL` 2 (l. 16527), the DSV description's third word | was not read. Now `target_desc::dsv_read_only` -> `TargetInfo.read_only` | DEPTH_WRITE_ENABLE and STENCIL_WRITE_MASK dynamic; per draw the pipeline's writes, off for a read-only plane (`front::draw_writes`), set only when they change | complete (fixed) | a9e978e | `read_only_depth_stencil_planes_turn_writes_off`, `read_only_planes_of_a_depth_stencil_view` |
| 1.12 | Depth formats 118-120 (16-bit depth with stencil and its planes) | layout oracle and header formats; the lighting tile's class test (z = n / 65535, EQUAL) | subobject 16 | D16_UNORM_S8_UINT (`images::depth_format`) | complete | - | `the_consoles_16_bit_depth_stays_16_bit` |
| 1.13 | Primitive topology | header `D3D_PRIMITIVE_TOPOLOGY` (l. 3660): 6 triangle fan, 17 rectangle list, 18 line loop, 19 quad list, 20 quad strip are console extensions | `Call::Topology` | 1-5, 10-13, patches as the API; 6 fan (fixed); 17 three vertices completed by the rectangle geometry stage; 18-20 refused and counted (`topology_unknown`: 0 in xr78) | complete (fan fixed) | c40d43c | `console_topologies`, `a_draw_of_an_unknown_topology_is_refused_and_counted` |
| 1.14 | Vertex input elements | header `D3D12_INPUT_ELEMENT_DESC`; corpus formats 2, 6, 10, 16, 17, 24, 28, 30, 41; no instance step rate other than 1; slots 0-8 | subobject 12 | bindings, attributes (append-aligned), strides per draw. Was: elements past slot 15 or with an unknown format dropped silently. Now refused, and a step rate other than 1 too | complete (fixed) | this commit | `the_titles_vertex_formats`, `vertex_inputs_the_host_cannot_fetch_are_refused`, `vertex_inputs_follow_the_signature_and_append_aligned` |
| 1.15 | Sample mask, alpha to coverage, sample count | header `SampleMask`, `DXGI_SAMPLE_DESC` | subobjects 9, 17 | multisample state | complete | - | - |
| 1.16 | Dynamic state per pipeline kind | Vulkan: a mesh pipeline takes no vertex input state (VUID 07065/07066) | - | vertex: 10 dynamic states, mesh: 7 | complete | - | front `a_vertex_draw_after_a_mesh_draw_sets_its_vertex_state_again` |
| 1.17 | Viewports and scissors | header `D3D12_VIEWPORT`, 16 per pipeline | `Call::Viewports`, `Call::Scissors` | `gfx::rects` (negative height, scissor clamped) | complete | - | `a_scissor_cut_*`, `a_viewport_without_width_*` |

## 2. The title's pipeline streams (PE, `crates/xuma-gpu-vk/src/pipeline*`)

| # | Console input | Console reference | Before | Now | Status | Fix | Test |
|---|---|---|---|---|---|---|---|
| 2.1 | Stream subobjects 25-29 | header `D3D12_PIPELINE_STATE_SUBOBJECT_TYPE` (l. 14198): 25 pixel shader options, 26 depth-stencil options, 27 graphics shader limits, 28 tessellation parameters, 29 compute shader limits; each an `alignas(void*)` type word then its description (d3dx12 helpers) | not sized: the reader stopped at the first one and lost the rest of the stream (state after it would be the API's defaults) | sized 40, 32, 64, 16, 32 bytes | complete (fixed) | 2611b13 | `console_subobjects_are_sized` |
| 2.2 | Subobjects 100-102 (depth-stencil 2, rasterizer 1 and 2) | header l. 14234: numbered, with no description in this header | warning, rest dropped | rule-32 error (cannot be sized from the contract) | complete (made visible) | 2611b13 | same |
| 2.3 | Pixel shader options (Z order, depth before shader, per-sample iteration, texture kill, execution on hierarchical fail or no-op) | header `D3D12XBOX_PIXEL_SHADER_OPTIONS_DESC` (l. 13811), defaults all 0 (d3dx12 `IsDefault`) | ignored | non-default options that change what is drawn: rule-32 error; conservative Z export and out-of-order rasterization change nothing drawn | complete (made visible) | 2611b13 | `console_options_away_from_their_defaults_are_named` |
| 2.4 | Depth-stencil options (back-face disable, depth bounds disable, colour writes on depth fail/pass, back-face masks, separate test and operation references) | header `D3D12XBOX_DEPTH_STENCIL_OPTIONS_DESC` (l. 12699), defaults 0 and operation references 1 | ignored | non-default: rule-32 error (Vulkan has one reference per face for test and operation) | complete (made visible) | 2611b13 | same |
| 2.5 | Shader and tessellation limits (27-29) | header `D3D12XBOX_GRAPHICS_SHADER_LIMITS_DESC` (l. 13937) etc.: wave counts and compute-unit masks | ignored | ignored: scheduling only, no effect on results | complete | - | - |
| 2.6 | Plain graphics description | header `D3D12_GRAPHICS_PIPELINE_STATE_DESC` (l. 13712): the API's layout | shaders kept, no state: its draws had no graphics state | the whole state (`GraphicsState::of_desc`) | complete (fixed) | 2611b13 | `a_plain_description_keeps_its_state`, `pipelines_keep_their_shaders` |

Evidence that the title does not hit 2.1 today: the recorded states carry target formats in
1,531 of 1,533. Whether it emits 25-29 at all is not known offline; a non-default option is
fatal under STRICT, so the first STRICT run says it.

## 3. What the translated shaders are fed (`push.rs`, `translation.rs`, meta)

| # | Console input | Console reference (ISA) | Executed | Status | Test |
|---|---|---|---|---|---|
| 3.1 | Root parameters to user SGPRs | Lighting tile vertex `25ebc920` (integrator): root constant slot 2 at s10..s13, z = float(s10) * (1/65535); our SPIR-V reads push word 11. Mesh `9c21ed0b`: user data starts at s8; `rootsig_layout` gives tables at allocated offsets 8, 9, 10 (s16, s17, s18), the root SRV of slot 3 (`DX12_ROOT_DESCRIPTOR_64`) at offset 11 (s19:s20), root constants of slot 4 at offset 13, the heap pointers at 15 and 16. Meta: `root_srvs [255, 3]`, user words tables 0/1/2, heap start, memory base | push program compiled per pipeline (`PushProgram`): root views as device addresses, tables as offsets from the heap's start | complete | `push::tests` |
| 3.2 | Push block size | corpus: no stage past 64 words, no vertex or mesh stage past 32 (pixel at 32); largest compute 44 | refused past 64 | complete | `a_block_past_256_bytes_or_an_unknown_word_is_refused` |
| 3.3 | Host words 0x101/0x102 (a table view's address) | none in the store: direct descriptors read the address from the record | filled 0 and counted (`unsupported`) | complete (unused) | - |
| 3.4 | Wave size | dump ABI field `enable_wave32` (9c21ed0b: 0, wave 64); compute: a declared `[WaveSize]` or 64 | compute `compute_wave`, mesh/task 64, vertex and pixel the driver's | complete | `waves_follow_the_console` |
| 3.5 | Static samplers | `rootsig_layout` `DX12_IMMEDIATE_SAMPLER` entries | set 2 immutable samplers per distinct set | complete | `a_meta_as_the_translator_writes_it` |

## 4. The T-pose (characters in bind pose)

ISA of the skinned meshes, mesh shaders `9c21ed0b` and `244ca58c` (the same skinning code):
* The bone palette is SRV t4: `used_resource` of `DX12_DESCRIPTOR_TABLE_RANGE`, root slot 0,
  table dword 32 (the table's fifth descriptor), `resource_stride 48`. The shader loads its
  descriptor with a scalar load from the table pointer s[16:17] at byte 0x80.
* Each bone index selects three float4 rows: `buffer_load_dwordx4 ... idxen` at offsets 0, 16
  and 32 from the same index register, eight bones per vertex (24 row loads in a group).
* Per-instance records come from the root SRV of slot 3 (s19:s20): the shader builds a raw
  buffer descriptor over that 64-bit address itself and reads it with scalar loads.

Our translation of that path: the stride comes from the used-resource entry (48), the rows are
read at the element's byte plus 0, 16, 32, bounded by the view's size (`direct_load`); root
slot 3 is push words of `root_srvs`. The picture (xr76 s228: a whole, coherent bind pose, not
torn geometry) means the palette's bytes hold rest-pose matrices when the mesh reads them.

| # | Row | Status |
|---|---|---|
| 4.1 | Bone rows by index, stride 48, offsets 0/16/32 | complete (translation faithful) |
| 4.2 | Who writes the palette, and when the mesh reads it | open, outside this domain: needs the probe asked of the integrator (the placed view at table 0 index 4: its range and first rows at two frames; the last writer of that range in queue order: CPU, copy or compute; root SRV 3's address and first bytes) |

## 5. Shader indirections (lead, 2026-12-12)

| # | Per-access work | Console reference | Change | Effect (243 containers, render-core settings) | Status | Fix | Test |
|---|---|---|---|---|---|---|---|
| 5.1 | A table's descriptor at a fixed place: slot, record read, placed probes, view decode made again in every block that used it | ISA `9c21ed0b`: the bone palette's descriptor load (`s_load_dwordx4 s[8:11], s[16:17], 0x80`) sits after the program's first `s_cbranch_execz`, next to its use: the console compiler places descriptor loads in the branches and loops that use them | made once in the entry block (`fixed_table_load`: a root table, fixed offset, base a user word), merged by value numbering; the records are stable for the command (C9.4) | SPIR-V bytes: compute -27.0%, pixel -29.0%, mesh -23.2%; instructions -26.7 / -28.1 / -23.0% (table in the commit) | complete (fixed) | 5ff8c2f | `a_fixed_table_descriptor_is_looked_up_in_the_entry_block` (4 late reads before, 0 after) |
| 5.1b | A constant-buffer record's decode (kind, size, high address word) per use | as 5.1 | with its record, in the entry block | CS -0.2% bytes, PS and MS under 0.1% | complete (fixed) | 3aa1fd6 | 5.1's test; `direct_constants_named_whole_*` (GPU, passed) |
| 5.4 | C9.5 writer sets for the memory audit's M9 | - | meta `stores` {roots, tables, address} from each store's descriptor source; the old mask moved to `store_kinds` | 243-container cohort: 122 CS and 2 PS store through bounded table ranges, none through roots or computed addresses | complete | 9135e19 | `store_sets_name_the_tables_roots_and_addresses_stored_through` |
| 5.2 | The placed-table lookup itself | render-core.md 2026-12-11: placed and constant records stay self-describing (the title copies records as bytes; an entry could not be freed safely) | kept: a lookup per distinct descriptor per invocation | - | complete (by decision) | - | `two_texel_reads_of_one_descriptor_share_the_placed_lookup` |
| 5.3 | Dual-source Index 1 move | 1.2 above: the console exports MRT1 as source 1 | a per-pipeline rewrite of six words of decoration, made once at pipeline creation, no shader instruction | 0 | complete | c40d43c | 1.2 |

## 6. Conformance exceptions (lead: defects, not baselines)

From the last full GPU conformance (translator-opt, `XUMA_SHADER_HOSTS=d3d12,vulkan`): 86 pass,
10 exceptions. Now:

| # | Case | Console reference and cause | Fix | Status | Test |
|---|---|---|---|---|---|
| 6.1 | `mem/structured and typed loads`, `mem/size of typed and structured buffers` | the translation's contract views a structured buffer raw (bytes, divided by the stride for a count), as the renderer and the Vulkan host make it; the D3D12 test host made a true structured view, so the count was divided twice (4 records of 16 bytes instead of 64) | the D3D12 test host makes the raw view | complete (GPU check pending) | the two conformance cases (no longer known) |
| 6.2 | `wave/prefix products` | ISA of the case: the product prefix narrows EXEC per step and moves lanes with `row_shr:n fi:1` DPP, `v_permlanex16`, `v_permlane16` (selectors in SGPRs), `v_writelane`. The simulation gave up on DPP under a partial EXEC and knew neither permlane16 nor writelane | RDNA2 rules for an inactive source lane (fetch-inactive reads it; else out of row: 0 with bound_ctrl, no write without), permlane16, writelane | complete (values: GPU check pending) | corpus 96/96 (`the_corpus_translates` fails on any refusal) |
| 6.3a | `rt/closest hit, opaque`, `two queries`, `a query in a branch` | ISA: the instance mask test written straight into EXEC (`v_cmpx_lt_u32 exec, 0x00ffffff, dw0`); TMin a literal (`v_cmp_gt_f32 0.001, t`) | lifter recognises both | complete, proven | rt conformance |
| 6.3b | `rt/culling and a mask from a constant` | ISA: `v_cmp_gt_f32 s6, t`, TMin a root constant | TMin::Value for `tmin > t` | complete, proven | rt conformance |
| 6.3c | `rt/committed attributes` | console traversal header: instance node world-to-object packed at 64 (`XdxrMatrix_UnpackInstanceWorldToObject`), CompressionParams at 120, `GetWorldToObjectMatrix`; ISA: any width of load inside the matrices, the bounds read under the translated flag (`v_cmpx_eq_u32 exec, 1, (cp >> 30) & 1`) | matrices word by word from the host query; CompressionParams "not transformed" (0x007F7F7F); the bounds loads proven never to run | complete, proven | rt conformance |
| 6.3d | `rt/shadow ray` | ISA: a second `global_load_dwordx4` at `inst_offset:92` beside the leaf fetch at the node address | leaf fetch = the load at the node address | complete, proven | rt conformance |
| 6.3e | `rt/candidates accepted by the shader` | the walk resumes across `Proceed()` (6.5) | open: the lifter must take the outer loop as the traversal | open | - |

### 6.4 The title's own lifts (C10 proof engine)

Census tool: `translate-dir` now writes `ray_queries.tsv` with a `heuristic` and a
`merge_heuristic` column and `ray_query_heuristics.tsv` (every unproven substitution, one row).
Before this, cross-query merges resting on "made before every walk, taken as no query" were
counted nowhere. Store census (64 programs with walks, translate-dir settings, CPU):

| | loops lifted | on a heuristic | heuristic merges | unproven substitutions |
|---|---|---|---|---|
| c463b41 | 397 | 296 | 16 | 1,916 |
| 5b235ad | 397 | 296 | 16 | 1,867 |
| 5b235ad, `XUMA_RT_LIFT=proven` | 65 | 0 | 0 | 0 (332 loops refused) |

5b235ad proves one class: a value the walk leaves that comes around an enclosing loop into the
replaced walk is observed only through the walk's own query inputs (`walk_inputs`): 56 such
substitutions to 7. No loop becomes fully proven: each carries other classes. The classes left
(counts of substitutions, `ray_query_heuristics.tsv`):

| Class | Substitutions | What a proof needs |
|---|---|---|
| a live-out (or committed pointer, or dropped load) feeding another lifted walk's query inputs | about 690 | ISA of the chain: most go through 64-bit address arithmetic and joins where a register is reused (path sensitivity), some are real ray inputs (a bounce or shadow ray from the hit) that need the value given from the query |
| a live-out read by a branch or EXEC write (`s_cbranch_*`, `s_and_saveexec`, `v_cmpx_*`) | about 560 | what the value is (hit flag, status, counter) and a new `LiveOutKind` giving it from the query |
| a live-out stored or loaded through (`image_store`, `buffer_store`, `ds_min`, loads) | about 300 | as above |
| a committed node pointer used beyond its hit status | about 330 | the address the pointer builds (attribute loads not recognised) |
| the walk's spill register (v_writelane lanes) | in the above | its exit value rebuilt from the spilled scalars, not the entry value |
| merges "made before every walk" | 16 | the path where no walk ran proven unreached |

**Open, not done in this audit.** Proving the remaining 296 loops is per-class ISA work in the
lifter. Making `proven` the default now would refuse 332 loops: with the title's builder off
their software walk misses everything (`rayquery_tests::with_hardware_ray_tracing_and_no_title_
builder_the_fallback_misses_*`), a larger fidelity loss than the heuristics. The lead decides
between them; until then the heuristics are counted and listed, not hidden.

### 6.5 `rt/candidates accepted by the shader` (Proceed() outer loop)

ISA of the case (fixture `rt-candidates_accepted_by_the_shader.7873edba222aebfc`): the outer loop
heads at 0x138 (`v_cmp_ne_u32 vcc, 0, v25`: v25 the walk state, 3 walking, 1 a candidate, 0
done), the inner walk loops 0x160-0x89c (`v_cmpx_ne_u32 exec, 3, v25`), Proceed()'s result is
`v31 = v25 != 0 ? -1 : 0` at 0x8ac, and the blocks 0x8b8-0x8fc are the shader's candidate code
(CandidateType test `v_cmpx_eq_u32 exec, 1, v25`, `bary.x + bary.y < 0.75`, the commit as
`v_cndmask` of v1, v2, v7 from the candidate's v5, v11, v6) before the outer latch 0x130. The
lifter matches only a callback inside the walk loop. **Open, not done in this audit**: the
refactor (outer loop as the traversal, 0x8b8-0x8fc as the callback, v25 as the state) has not
been written; the case stays a known exception, refused visibly (software walk).

### 6.6 Device capabilities of the translations (integrator's xr-gfx-probe, c463b41)

| # | Input | Console reference | Gap | Fix | Test |
|---|---|---|---|---|---|
| 6.6a | Quad broadcasts in mesh programs | ISA mesh `03f66246`: `ds_swizzle_b32 offset:28/60/92` (and 0x1c, or 0/1/2: lane 4n+k); no implicit-LOD sample. The quad is threads 4n..4n+3; only DerivativeGroupLinear fixes it on the host, so the converter declares it (42 programs) | device made without VK_KHR_compute_shader_derivatives: VUID 08740, 08742, 10153 | a1be696 (needs per translation, refusal), 025f7a3 (umem, enabling) | `what_each_capability_needs_of_the_device`, `a_module_needing_an_extension_the_device_lacks_is_refused`; probe at 025f7a3: the three VUIDs gone |
| 6.6b | 64-bit image atomics | ISA `b6df66af`: `image_atomic_umax v[22:23] ... dmask:0x3` (679 programs declare Int64ImageEXT) | VK_EXT_shader_image_atomic_int64 not enabled | same | same |
| 6.6c | xr-gfx-probe kept every pipeline (19 GB after 7,000) | - | - | 2f7d2ea | - |

### 6.7 M9 root stores (memory audit)

| # | Input | Console reference | Gap | Fix | Test |
|---|---|---|---|---|---|
| 6.7 | A store through a raw view a program builds over a root descriptor | RDNA2 buffer range checking, dword 3 OOB_SELECT: 3 (raw) bounds the VGPR and instruction offsets to [0, num_records), soffset added after the check | store set unbounded; and through the host's own root view the check was not applied (a store past num_records wrote past the console's buffer) | 8c28376: the check applied through the host view too (stores dropped, loads zero); the set bounds [base + soffset, + num_records) for mode 3 with a fixed base and constant soffset, unknown otherwise | `a_host_root_view_keeps_the_consoles_range_check`, `store_sets_name_*`; cohort of 243 unchanged byte for byte |

### 6.8 DispatchMeshX payload and amplification (commands agent's spec; the title never calls them)

ISA, compiled by the console compiler from a minimal mesh program with `in payload` and an
amplification program with `DispatchMesh(2, 1, 1, s)` (scratch, outside the repository):
* mesh: `s_and_b32 s3, s10, 15`, `s_mov_b32 s2, s11`, `s_lshl_b64 s[2:3], s[2:3], 4`,
  `global_load_dwordx2 ... v[0:1]`: the payload is at `(((s10 & 15) << 32) | s11) << 4`; s11 is
  bits 35..4 and s10's low four bits 39..36. Root constants sit at allocated offset 8 (s16 on).
* amplification (a compute program): s3 = payload pointer >> 8, s2 = indirect-arguments pointer
  >> 8, s12 the group id less s4; it stores the payload at `(s3 << 8) + 16 (s12 - s4)` and the
  record `{2, 0, hi, lo}` (groups, reserved, payload bits 39..36, bits 35..4) at
  `(s2 << 8) + 16 (s12 - s4)`.
* Today: the mesh program is refused ("an address not from a root parameter"), the amplification
  container is refused ("a container without a vertex, pixel, compute or mesh program"): visible,
  never silent.
* The proposed host words 0x107/0x108 are taken (`USER_HEAP_BASE`); free: 0x109 and up.

**Open, not done in this audit** (after the RT proof work, as asked): the host words, the mesh
payload read by address, the amplification stage as a compute pipeline.

## Routed to other domains

* Commands: `RSSetDepthBiasX` (1.6) is not handled: no PE list slot, no decoded call. If the
  title calls it, the pipelines' static bias and clip are wrong for those draws; the fix needs
  the call decoded and depth bias and clip made dynamic.
* Memory / commands: the T-pose's producer (4.2), pending the probe.
