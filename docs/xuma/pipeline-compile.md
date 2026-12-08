# Pipeline compilation: cost, cause, plan (2026-12-08)

The lead's question: the bake is very slow; would a first launch without discovered shaders ever
cope? Measured on the store as it stands (`source.sqlite`, 2026-12-08), RX 7800 XT, AMD
proprietary driver 26.11.2 (LLPC), Vulkan 1.4.359.

## What a launch compiles

| What | Count |
|---|---|
| Shaders wanted (translations) | 25,945 (25,750 translatable) |
| Pipelines recorded | 88,579: 85,845 graphics, 2,734 compute |
| Distinct graphics shader tuples | 12,336 |
| Distinct pre-rasterization stage sets (vertex or mesh) | 7,853 |
| Distinct pixel shaders | 8,528 |
| Distinct graphics states | 1,533 |

Bake times: translation of the whole store about 11.5 min on all cores (688 s, earlier bake);
driver compiles 88,579 pipelines in about 20-27 min with the slot path, 1 h 40+ in pass B's
direct mode (vk252, 4x slower in the driver), vk253 51,729 of them in 11 min 39 s on a cache
partly warm.

During play a pipeline not made makes its draw wait (pipewait.rs: no drops, a hard rule). On a
cold store every new material, view or effect waits for its translation and its driver
compile; with 3 play workers the world arrives only after tens of minutes of waiting. Without
a bake, the first launch does not cope.

## Cause: the state multiplies the compiles

Which graphics-state fields vary across the states one shader tuple is recorded with (12,336
tuples):

| Field | Tuples where it varies |
|---|---|
| depth-stencil desc | 4,921 |
| rasterizer desc | 2,377 |
| render target formats | 1,915 |
| blend desc | 1,840 |
| depth format | 1,458 |
| independent blend | 120 |
| input layout, topology type, strip cut, samples, sample mask, alpha to coverage | 0 |

Each distinct state is a full driver compile of the same shaders: 85,845 compiles for 12,336
tuples (median 2, up to 151 per tuple). With blend, rasterizer and depth-stencil state dynamic,
what stays in the pipeline is the shaders and the attachment formats: **19,819** graphics
pipelines (4.3x fewer). With graphics pipeline libraries the shader compiles fall to the
distinct stages (7,853 pre-rasterization plus 8,528 fragment), and a new format combination
costs a link, not a compile.

## Device support (vulkaninfo, this machine)

`VK_EXT_extended_dynamic_state` 1, 2 and 3 (every field the title's states need: polygon mode,
depth clamp, depth clip, conservative mode, sample mask, alpha to coverage, logic op, blend
enable, equation and write mask), `VK_EXT_vertex_input_dynamic_state`,
`VK_EXT_graphics_pipeline_library` with `graphicsPipelineLibraryFastLinking` and independent
interpolation decorations, `VK_KHR_pipeline_library`, `VK_EXT_shader_object`.

## Plan

1. **Dynamic fixed-function state.** Rasterizer, depth-stencil and blend state set per draw
   (EDS1/2/3), as vkd3d-proton does when the device allows it. The pipeline is keyed by its
   shaders, attachment formats and sample count, and what changes the shaders (dual-source
   blending rewrites the pixel shader, dualsrc.rs). The per-draw state goes through the existing
   dynamic-state cache (`pipestate::DynSet`), set only when it changes. Acceptance: same
   pictures (vmatch sheets), 0 rule-32, the pipeline count of the store recomputed under the new
   key (expected 19,819 graphics), bake time measured, frame time measured (no CPU or GPU
   regression).
2. **Graphics pipeline libraries.** Pre-rasterization and fragment shader libraries compiled
   once per stage set; vertex input and fragment output interfaces per state; fast-linked at
   first use, then the link-time-optimised pipeline made by the workers and swapped in.
   Acceptance: a cold store reaches the world without waiting on driver compiles beyond the
   libraries; optimised pipelines' frame time equal to monolithic ones.
3. **Cold first launch.** Translation on demand stays (11.5 min for everything on all cores);
   measured from an empty store once 1 and 2 are in.

## Status

* Step 1 built (2026-12-08): `pipestate::FixedDyn` is the one mapping of a pipeline's D3D12
  rasterizer, depth-stencil and blend description to Vulkan; `pipejob::make_gfx` writes it into
  the pipeline, or with `pipejob::DYN_FIXED` (umem `has_dynamic_fixed`: EDS3 with depth clamp,
  depth clip, blend enable, equation, write mask, conservative mode) writes the same placeholder
  values for every state and `ListState::record` sets the state per draw, only what changed
  (`fixed_changes`, `tape::Op::Fixed`). The bake uses umem's device, so it makes the pipelines
  in the same form as the run. Synthetic tests: `fixed_state_maps_the_d3d12_description`,
  `fixed_state_leaves_other_targets_unwritten_with_dual_source`,
  `fixed_changes_sets_only_what_changed`.
* **Validated** (runs/2026-12-08-common.md):
  * vk254 (discovery): the same picture to the boat.
  * vk255 (STRICT): clean to the boat, from empty vkback and AMD caches. It compiled 19,832
    graphics pipelines (predicted 19,819) in 866 s of driver compiles, 1,091 s for the whole
    precompile; the cache file is 574 MB, not 9.8 GB.
  * vk256 (STRICT, `XUMA_DYN_FIXED=0`): its frame and GPU times differ from vk255's no more
    than two static runs differ.
  * `XUMA_DYN_FIXED` goes once another measured run confirms the p99.
* **First launch now** (translations not in the store): about 10 min of translation and 15 min
  of driver compiles on all cores, before play.
  * During play a new pipeline still waits for its compile (no drops).
  * Step 2 (libraries) takes that to a link.
