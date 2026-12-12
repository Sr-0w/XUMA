# Audit: descriptors and views (xuma-render against vkback)

Owner: the descriptors agent (branch `xuma/audit-descriptors`, 2026-12-12). Scope as the lead
corrected it: the new renderer's descriptor and view handling, its wiring to the PE-side capture
and the translator's record conventions, and what changed since the rewrite. The old renderer
(vkback) showed the world correctly; it is the reference for what had to be handled. The PE-side
descriptor code and the record format worked before and are not questioned without proof.

Files: `render/src/views.rs`, `entries.rs`, `desc.rs`, `sampler.rs`, `renderer/placed.rs`,
`renderer/placed_table.rs`, `renderer/census.rs`, `frame/src/views.rs`; PE side
`xuma-gpu-vk/src/descriptor/`. Texture view decoding lives in `images.rs` (memory's file): its
gaps are described here with their rule ported into `desc.rs`, wiring routed to the integrator.

## Summary

| Status | Rows |
|---|---|
| complete (incl. parity notes) | 22 |
| fixed on this branch | 3 |
| rule ported, wiring owed (images.rs) | 3 |
| incomplete / missing (routed) | 4 |

## Matrix

Console input -> where we receive it -> what executes it -> status -> evidence -> fix -> test.

| Console input | Received | Executed by | Status | Evidence | Fix | Test |
|---|---|---|---|---|---|---|
| `CreateShaderResourceView` / `CreateUnorderedAccessView` with a resource (record `[vVIE, i, gen]`, view-table entry) | PE `descriptor.rs` `create_srv/uav` -> `views::entry` -> `ViewEntry` event | `renderer.rs` `call` -> `ViewCache::entry_changed` -> `EntryWriter` at `VIEWS_AT + i` | complete | render-core.md rule 2; once per generation | — | `views::tests::an_entry_is_written_once_whatever_the_slots_that_name_it` |
| SRV/UAV of **no resource** with a description (the probe's `entry 4 NOT MADE srv fmt 42 dim 1 0x0 NO IMAGE`) | same (PE keys `View::Shader(0, desc)`, one entry per description, never forgotten) | `entries::plan` -> `Plan::NullResource` -> `Heap::null_view` | **fixed** | header: `pResource` is `_In_opt_`; the API's null resource with a description is a null descriptor (reads 0, writes dropped); Vulkan's robustness2 null descriptor is the same and the renderer refuses a device without it (`renderer.rs` `null_descriptor`). Gap: the writer took it as waiting for resource 0 (counted `resource_missing` / `textures_pending`, pending and retried for the run); the slot was null already, so the picture is unchanged, the bookkeeping was wrong | 094919e | `entries::tests::a_view_of_no_resource_is_the_null_descriptor` |
| Buffer SRV/UAV: typed, raw (`FLAG_RAW`, R32_TYPELESS), structured | entry | `EntryWriter::buffer` -> `Heap::buffer_view` (SSBO, raw twin, texel form, tables) | complete | header `D3D12_BUFFER_SRV` / `_UAV` layout (union at dword 4 / 2); `desc::tests::srv_and_uav_buffer_unions_sit_where_the_api_puts_them` | — | `desc::tests::*`, `xr-heap-probe` |
| Raw/structured buffer view **not on 4 bytes** (16-bit data at addresses ending in 2) | entry | `entries::placement` -> `ByAddress`: descriptor null, tables keep address, stride word, size | **fixed** | vkback `bufview.rs` `write_buffer_at`: in direct mode the tables are kept and the shaders read by address (`buffer_view_by_address`); the render core nulled the tables, so the view read zero | df4865b | `entries::tests::an_unaligned_raw_or_structured_view_is_read_by_address` |
| Typed or constant buffer view not on 4 bytes | entry | null, now loud (rule 32) | incomplete | vkback served them from exact copies (`exact.rs`, `exact_texel`); the render core's design refuses private copies. Not seen counted yet; if a run shows `views_unaligned_null` > 0, decide | — | same test |
| Console strided-typed buffer flag (`*_FLAG_STRIDED_TYPED`, 0x2) | entry | ignored (as vkback) | complete (parity) | header defines it; vkback ignored it too; no proof the title uses it | — | — |
| Ray-tracing structure SRV (dim 11, resource null) | entry / placed buffer shape | `Plan::Structure` -> null descriptor, address in the tables | complete | vkback `write_structure_view` | — | `entries::tests::*` |
| CBV (`CreateConstantBufferView`), null CBV | PE: inline record kind 1 (`constant_words`), else entry; null desc -> `Constant(0,0)` | shaders read kind-1 records by address (C7 row); entries via `EntryWriter::constant` | complete | CONTRACTS C7 "constant buffer view named whole" | — | vkshader `direct_constants_named_whole_*` |
| Texture SRV of every dimension (1D, 1D array, 2D, 2D array, MS, MS array, 3D, cube, cube array): levels, layers | entry | `EntryWriter::texture` -> `Images::view` -> `view_key` (images.rs) | complete | compared field by field with vkback `viewdesc::range`; same words, same rest-of-levels rule | — | `images.rs` tests |
| `Shader4ComponentMapping`, alpha-only and no-alpha formats | entry | `images.rs` `format_mapping` / `components` | complete | vkback `viewdesc::components` | — | `images::tests::component_mappings` |
| **ResourceMinLODClamp** | entry | ignored (`images_min_lod_ignored`) | rule ported, wiring owed | vkback `slotwrite.rs` (vkd3d-proton's rule): minLod via VK_EXT_image_view_min_lod (umem enables it, `has_min_lod`), null past the last level. A streaming title clamps above the levels it has not loaded: their memory holds other bytes | b1a20c6 (`desc::min_lod`) | `desc::tests::min_lod_clamp_follows_the_old_renderer` |
| **Stencil SRV** (format 22/47/120 of a depth image) | entry | aspect from `PlaneSlice == 1` only, no swizzle | rule ported, wiring owed | vkback `viewdesc::components`: the stencil aspect from the format, the stencil (Vulkan red) read in green, zero elsewhere. A stencil read through green reads zero now | 09a6b3c (`desc::stencil_read`, `stencil_mapping`) | `desc::tests::stencil_views_read_the_stencil_in_green` |
| **UAV of an sRGB texture** | entry | storage view in the sRGB format (not storable) | rule ported, wiring owed | vkback `uav.rs` `uav_key`: linear twin | b1a20c6 (`desc::storage_format`) | `desc::tests::storage_views_of_srgb_are_linear` |
| UAV of a depth texture | entry | storage view of the depth image (invalid) | missing (memory) | vkback `twin.rs`, `slotwrite.rs` ~607: a colour twin per plane, copied back | — | — |
| UAV counter resource | entry (`View::Unordered.counter`) | not used by the host | complete (parity) | the console's append/consume are GDS ops in the shader (vkshader `ds_append`/`ds_consume`); vkback did not bind counters either | — | — |
| Placed SRV/UAV (`CreatePlaced*View`, record kind 2, shape rows) | PE `views::words_for` -> `ViewPlaced` + `ViewShape` | `renderer/placed.rs` (texture once per content, pinned arena slot, placed table) | complete | render-core.md "View lifetime" | — | `placed::tests`, `placed_table::tests` |
| Placed buffer views | shape rows | shaders by address (`VIEW_SHAPES`) | complete | C7 buffer-view row | — | vkshader direct tests |
| Placed view of no memory (address 0) | placed | not entered: reads null | complete | `null_view` in placed.rs | — | `placed::tests::a_view_of_no_memory_*` |
| Placed records the title copies (CopyDescriptors, byte copies) | census thread (heaps read twice a second) | `placed_census` | complete | a copied record is self-describing | — | — |
| Placed table full / moves | — | `placed_table::displace` | complete | rule 32 on failure | — | `a_table_four_fifths_full_takes_every_record` |
| Placed texture ended while work in flight names its record | — | row removed at once, slot and image after the GPU | incomplete (C9.4, low) | in-flight work that probes after the removal reads null for that op; ends happen on idle/contested textures, so the reader is rare | — | — |
| `ViewForget` (resource released), generations, reuse after cooling (C4) | PE `forget` -> `ViewForget`; `release_cooled` on `umem::gpu_done_frame` | `entry_forgotten` nulls the slot; reuse written in place | complete | the title releases only after its fence for the readers; the render core publishes `set_gpu_done_frame` from its timeline (`renderer.rs` completed) | — | PE `release_tests::a_freed_entry_is_reused_only_after_its_frame_completed_on_the_gpu` |
| Stale record (old generation) | — | `ViewTable::resolve` -> `Stale` -> null | complete | | — | `views::tests::a_stale_record_reads_null`, `frame::views::tests` |
| Entry whose image ended under it | `Images::take_unshown` | `entry_lost` + `retry` | complete | | — | `views::tests::an_entry_lost_with_its_image_is_made_again_with_its_resource` |
| Inline (placed/alias) slots still showing an image at its end (`stale_inline` 28, xr76) | images.rs `completed` | slot nulled, counted | incomplete (memory) | placed ids are unique and `end_placed`/`alias_end` release slots before the image; suspect: images.rs `declare`/`make_from` "remade" paths end the old image without `Renderer::gone`, so alias views of a title object stay | — | — |
| View heaps the title copies (`CopyDescriptors`, `CopyDescriptorsSimple`) | PE `copy`/`copy_simple` (byte copies) | nothing to do: entry and inline records are self-describing; placed ones via the census | complete | | — | — |
| Heap samplers (`CreateSampler`, 13 words) | entry -> sampler heap sync per Execute (`sync_samplers`) | `sampler::from_d3d` -> `state` -> `make`, one per distinct description | complete | header `D3D12_SAMPLER_DESC` | — | `sampler::tests` |
| Console samplers (`CreateSamplerX`, 27 words) | entry | `sampler::from_console` | **fixed** (parity) | header layout of the console description (separate XY/mip/mode filters, address modes 6-8); vkback `layout::sampler` decodes mip from its bit for anisotropic filters (0x54 = point mips); the render core forced linear mips. Unknown modes: repeat -> clamp as vkback, with vkback's rule-32 reports restored | f935319 | `sampler::tests::anisotropic_point_mips_stay_point`, `unknown_address_modes_clamp` |
| Static samplers | translation meta | `pipelines.rs` layout | complete | | — | — |
| Border colours (standard, custom) | sampler | `state` | complete | vkback also checks the custom-border room (`custom_border_room`); the render core does not: past the device's custom border samplers a creation fails (counted `samplers_failed`) | — | `a_heap_border_colour_and_bad_lods` |
| Comparison with NEVER/ALWAYS on a console sampler | sampler | compare off for 1 and 8 (as vkback) | complete (parity) | | — | — |
| C9.4: a descriptor's content at its op's queue position | — | entries written in place at their event; reuse only after C4; samplers in place at the Execute | complete for entries; see placed row | render-core.md rule 2 | — | — |

## What remains, and why

1. Wire `desc::min_lod`, `desc::stencil_read`/`stencil_mapping` and `desc::storage_format` into
   `images.rs` `view_key`/`view` (memory's file; ask made to the integrator).
2. Depth UAV twins (memory domain).
3. `stale_inline` paths in images.rs (memory domain).
4. Typed/constant views off the alignment: decide only if a run counts any.

GPU check that would confirm the fixes (integrator): a run's review line should show
`view_entries_waiting_now` without the null-resource entries and `views_unaligned_null` 0; the
probe's "entry NOT MADE ... NO IMAGE" lines for resource 0 disappear.
