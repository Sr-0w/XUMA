# Vulkan conformance of the render core

Mission (2026-12-12): every Vulkan call the render core (`runtime/greenfield/render`, crate
xuma-render) makes must be valid usage. The device is lost in every game run in world mesh draws
(submissions about 22,000 to 28,000; the fault report gives no address); invalid usage is the
first suspect. Before this pass one such defect was known and fixed (6550dc1: mesh pipelines
declared vertex dynamic state, VUID 07065/07066).

Method: the GPU probes under the Khronos validation layer (`ext/vvl`, API 1.4.370), and a
reading of every call the probes do not reach, checked against the specification text (not
against what the driver tolerates). Each finding gives its VUID, the call, the root cause, the
fix and its test.

## Running under the layer

`XUMA_VK_VALIDATION` (read where umem makes the instance, `umem/src/validation.rs`): a comma list
of independent checks. Each word alone turns the other checks off, so each run's cost and
findings stay apart.

| value | checks |
|---|---|
| unset, `0` | none (the instance is made as before) |
| `core` (or `1`) | core validation: objects, state, parameters, every draw's rules |
| `sync` | synchronization validation only (hazards between commands and submissions) |
| `gpuav` | GPU-assisted validation only (out-of-bounds buffer device addresses, descriptors, indirect arguments, as the GPU runs) |
| `core,sync`, ... | the union |

* The loader must find the layer: `VK_ADD_LAYER_PATH=<folder of VkLayer_khronos_validation.json>`
  (here `C:\Users\robin\Documents\Projects\ext\vvl`). Missing layer, a layer without
  `VK_EXT_layer_settings`, or an unknown word: the start fails and says why (no run with other
  checks than asked).
* Settings through `VK_EXT_layer_settings`: `validate_core`, `validate_sync`, `gpuav_enable`, and
  `enable_message_limit` off (the counts are exact).
* Each distinct message id is logged once to stderr, `vk validation ERROR [VUID-...] on thread
  <name>: <the layer's text>`, then the Rust frames of ours on the stack (the call site:
  `xuma_render::tape::Tape::record` for a recorded command, a pipeline build for a creation; none
  for checks made at submission or on the layer's threads).
* The renderer's report line ends with `vk validation (<mode>): N errors, M warnings, K distinct:
  <VUID> xN, ...` (every id with its count, most frequent first).
* The pipeline-cache warm refuses to run under the switch (GPU-assisted validation instruments
  every shader: the shared cache would hold pipelines no plain run makes). Warm first, without the
  switch; then the validation runs.
* Under `gpuav` every pipeline is compiled again (instrumented), cold: draws wait for their
  pipelines much longer; the run is for findings, not for frame times.

Protocol for the integrator (who runs the game, one run at a time, on a warm cache):
1. `xr-format-probe` (no switch): device features the recording relies on (exit 1 if one is
   missing) and formats without the feature their use needs.
2. `runtime/scripts/xuma/vk-validate-probes.sh OUT core` (and `sync`, `gpuav`): the probes under
   each mode; `OUT/vuids.txt`.
3. Three game runs at the bench save, each with `VK_ADD_LAYER_PATH` and one mode:
   `XUMA_VK_VALIDATION=core`, then `sync`, then `gpuav`. From each run log:
   `grep -A16 '^vk validation' <log>` (first occurrence and call site of every id) and the
   report lines' `vk validation (...)` counts.

## Findings

(The device runs: see "Open" at the end; results are added as the integrator sends them.)

### F1. Blending into an integer target

* VUID-VkGraphicsPipelineCreateInfo-renderPass-06062: with dynamic rendering, a colour attachment
  format without `COLOR_ATTACHMENT_BLEND` must have `blendEnable = VK_FALSE`.
* Call: `vkCreateGraphicsPipelines` (gfx.rs `build_graphics`).
* Root cause: the title's blend state applies to every target (`independent_blend` off: target 0's
  state for all); the API ignores it on an integer target, Vulkan forbids it.
* Fix: `gfx::integer_format`; no blending into integer formats (20c85d9). STATE_RULES 4 (the warm
  makes the changed pipelines again).
* Test: `gfx::tests::no_blending_into_an_integer_target`.

### F2. Zero-sized buffer copy

* VUID-VkBufferCopy-size-01988: `size` must be greater than 0.
* Call: `vkCmdCopyBuffer` (front.rs `copy`, the title's CopyBufferRegion).
* Root cause: a title copy of zero bytes was recorded as is (`copy_memory` already skipped them).
* Fix: nothing recorded (20c85d9). Test: `front::tests::a_copy_of_zero_bytes_records_nothing`.

### F3. Viewport without width

* VUID-VkViewport-width-01770: `width` must be greater than 0.
* Call: `vkCmdSetViewportWithCount` (gfx.rs `rects`).
* Root cause: the API takes a zero-width viewport (nothing is drawn through it).
* Fix: width 1 with the scissor, already cut to the viewport, empty: nothing drawn (c383124).
* Test: `gfx::tests::a_viewport_without_width_draws_nothing_and_is_valid`.

### F4. Texel buffer descriptors over buffers without the texel usage

* VUID-VkDescriptorGetInfoEXT-type-12222 / -12223: a uniform (storage) texel buffer descriptor's
  address must be in a buffer made with `UNIFORM_TEXEL_BUFFER` (`STORAGE_TEXEL_BUFFER`) usage.
* Call: `vkGetDescriptorEXT` (heap.rs `buffer_view`, every typed view of title memory).
* Root cause: the title windows (umem lib.rs `window`) had neither texel usage, the card copies
  (replica.rs) no storage texel usage.
* Fix: one `umem::TITLE_BUFFER_USAGE` for both, with every usage title memory is read or written
  as (7e9d0d8). Test: `umem title_usage_tests::title_buffers_take_every_buffer_descriptor_usage`.

### F5. Barriers naming the shading-rate attachment stage

* VUID-VkMemoryBarrier2-srcStageMask-07316 / dstStageMask-07316: the stage
  `FRAGMENT_SHADING_RATE_ATTACHMENT` needs a shading-rate feature; the device enables none
  (`VK_KHR_fragment_shading_rate` is not enabled).
* Call: `vkCmdPipelineBarrier2` (barrier.rs `state_scope`, the title's `SHADING_RATE_SOURCE`).
* Fix: a shading-rate source is read by shaders only, by address: shader stages, memory read
  (d6133a2). Test: `barrier::tests::no_barrier_names_the_shading_rate_attachment_stage`.

### F6. Vertex bindings read but never bound

* VUID-vkCmdDraw-None-04007 (every binding the vertex shader reads must have a buffer, or the null
  buffer, bound) and VUID-vkCmdDraw-pStrides-04913 (the dynamic stride set by
  `vkCmdBindVertexBuffers2`).
* Call: `vkCmdDraw*` after `vkCmdBindVertexBuffers2` (front.rs `ready_to_draw`).
* Root cause: the bind went up to the last slot the title gave a buffer, and only when the title
  changed its buffers. A pipeline that reads a slot past it, or a slot the previous pipeline did
  not read, drew through a binding never bound in the command buffer: a vertex fetch through
  undefined state (a device-loss candidate). Empty slots below it got an inherited stand-in (the
  first located buffer with size 0), whose reads `robustBufferAccess` alone does not even make zero.
* Fix (3c392bf, then e52b56e): each slot up to the last one the pipeline reads or the title gave
  is the title's buffer (its address, size, stride) where it gave one; no buffer
  (`VK_NULL_HANDLE`, robustness2 `nullDescriptor`: reads give zero, the API's unbound slot) where it
  gave none, counted when the pipeline reads it (`vertex_unbound_reads`); a buffer the title gave
  that is outside mapped title memory refuses the draw, rule 32, counted (`vertex_unlocated`). The
  tape tracks the slots it bound; a pipeline that reads more binds again. The renderer says at start
  if the device lacks `nullDescriptor`.
* Console semantics (the console's own headers, `d3d12_xs.h` `IASetVertexBuffers`): the slot's
  command packet carries the address and the stride only, not the size; a null array clears the
  slots. What a cleared slot reads on the console is not established: `vertex_unbound_reads` in a
  run says whether the title ever draws so (if it does, the console's fetch of a cleared slot is
  read in the title's driver with Ghidra before anything else is decided). That the size is not
  sent means the console bounds no vertex fetch by the view's size; binding with the title's size
  bounds ours (robust reads past it give zero). A fidelity question, not a validity one: left open,
  to measure (a draw reading past its view's size).
* Test: `front::tests::every_vertex_slot_the_pipeline_reads_is_bound`.

### F7. Cube-compatible arrays that are not square

* VUID-VkImageCreateInfo-flags-08865: a `CUBE_COMPATIBLE` 2D image must be square.
* Call: `vkCreateImage` (images.rs `make_from`).
* Root cause: every single-sampled 2D image of six layers or more was made cube-compatible.
* Fix: `images::cube_compatible` adds the square test (a non-square array has no cube view) (e79cc4e).
* Test: `images::tests::only_square_arrays_are_cube_compatible`.

### F8. Passes and pipelines with different attachments

* VUID-vkCmdDraw-colorAttachmentCount-06179 (pipeline and pass colour counts equal),
  -dynamicRenderingUnusedAttachments-08912 / 08913 / 08916 (a null view, or no depth or stencil
  attachment, needs `VK_FORMAT_UNDEFINED` in the pipeline). All apply only without
  `dynamicRenderingUnusedAttachments`.
* Call: every draw (front.rs `begin_pass` makes the pass from the targets the title bound; gfx.rs
  makes the pipeline with its state's formats; nothing reconciles them).
* Root cause: the API lets a pipeline state and the bound targets differ where one side has no
  target (the other side's attachment takes no writes) and in count; the title draws with no
  target bound hundreds of times per report (xr73 `draws_no_targets`).
* Fix: the device takes `VK_EXT_dynamic_rendering_unused_attachments`, which gives Vulkan these
  semantics exactly; the renderer says at start (rule 32) if the device lacks it (ab7ea79).
* Still invalid with the feature, and mismatched in the API's own terms: a bound view whose format
  differs from a defined pipeline format (08911 / 08915 / 08918). The layer shows them in a run.
* Test: `xr-format-probe` exits 1 if the device was made without the feature (dda1010; a unit test
  cannot make the device).

### F9. A mesh feature enabled without its requirement

* VUID-VkPhysicalDeviceMeshShaderFeaturesEXT-primitiveFragmentShadingRateMeshShader-07033: needs
  `primitiveFragmentShadingRate` of `VK_KHR_fragment_shading_rate`.
* Call: `vkCreateDevice` (umem create.rs: every supported feature is turned on).
* Fix: `umem::features::drop_unmet` turns it off in the queried chain (909514b).
* Test: `umem features::tests::no_mesh_shading_rate_without_the_shading_rate_extension`.

### F10. Cube views of images that are not cube-compatible

* VUID-VkImageViewCreateInfo-image-01003: a cube view needs a `CUBE_COMPATIBLE` image.
* Call: `vkCreateImageView` (images.rs `view_key`, after F7 made only square images cube-compatible).
* Fix: a cube view of a non-square image is refused and counted (`refused_view`): the API's cubes
  are square (d8ab694). Test: `images::tests::no_cube_view_of_an_image_that_is_not_cube_compatible`.

## Checked by reading, found clean

* Graphics pipelines (gfx.rs): dynamic states per stage set (after 6550dc1), vertex input against
  the dynamic stride, depth/stencil formats of the pipeline equal to the depth image's (images.rs
  `depth_format` on both sides), stencil format only with a stencil format, descriptor-buffer
  flag on every pipeline and layout, required subgroup size only with a wave size.
* Layouts (pipelines.rs, heap.rs): every set layout made for descriptor buffers, set 2 with
  embedded immutable samplers, one push range of 256 bytes for all stages; descriptor sizes the
  robust ones (robustBufferAccess is on).
* Recording (tape.rs, front.rs): every barrier, copy, clear, fill, update, query reset and dispatch
  outside a pass (each path ends the pass first); viewport and scissor counts equal; scissors
  inside the render area; attachment clears inside the area and layers; primitive restart only on
  strips (no list restart feature needed); push constants in words from offset 0; descriptor
  offsets and embedded samplers per bind point after each layout change; label writes of 4 or 8
  bytes, query writes in 64 KiB chunks.
* Indirect (indirect.rs): the rewrite pass before the pass begins, its barrier to the preprocess
  and indirect stages; generated-commands layouts with the pipeline's stages, a stride of the
  rewritten words, preprocess memory of the driver's size, alignment and types; vertex-buffer
  tokens only with pipelines that have the dynamic stride.
* Ray tracing (rt.rs): scratch aligned to the device's (and 256), inputs copied into buffers of
  build-input usage, build-to-build and build-to-query barriers on the build stage, compaction
  copies behind a build-stage barrier, query reset before each write, outside passes.
* Samplers (sampler.rs): anisotropy and bias inside the limits, comparison never with min/max
  reduction, custom borders only with the feature.
* Barriers (barrier.rs): every access paired with a stage that performs it.

## Open (needs the device: the integrator's runs)

* Pass formats against pipeline formats where both are defined and differ (08911/08915/08918).
* Typed buffer views of 8- and 16-bit formats at offsets that are not a multiple of 4 give a
  storage-buffer descriptor (heap.rs `buffer_view` makes one for every view) whose address may
  break `minStorageBufferOffsetAlignment` (VUID-VkDescriptorGetInfoEXT-type-12266).
* `xr-format-probe`'s list: a depth format without depth-attachment support (D16_UNORM_S8_UINT
  for the console's 16-bit depth with stencil, ac8f346) would be invalid image creation.
* Copies between a depth image and a colour image (the API copies between a depth resource and a
  colour texture of its family, e.g. R32 typeless and R32 float): without `VK_KHR_maintenance8`,
  depth formats are compatible only with themselves and the aspects must match
  (VUID-vkCmdCopyImage-srcImage-01548 and the aspect rules). `copy_resource` and `copy_texture`
  pass the images' own aspects; if the core run shows it, the device's maintenance8 is the
  translation (it defines these copies), else a copy through a buffer.
* Formats the device cannot sample (`xr-format-probe`): e.g. three-channel 32-bit formats, which
  the API may hold as textures.
* What synchronization validation is expected to find, from the design: the API orders render
  target and depth writes across draws, passes and lists without barriers; Vulkan orders
  attachment accesses only inside one render pass instance. A pass begun again over attachments an
  earlier pass instance wrote, with no title barrier between (a pass cut by a label write, a copy,
  a query, a probe, or a new list), is a write-after-write or read-after-write hazard to Vulkan.
  The translation is a dependency at the pass's begin from the attachment stages' writes to its
  load and writes, emitted only when one of its attachments was written by an earlier instance
  since the last barrier that covers it (rule 4: a real dependency, not a global one). Not
  changed before the sync run shows it.
* Everything only GPU-assisted validation can see (shader reads by address out of bounds, indirect
  arguments past their limits).
