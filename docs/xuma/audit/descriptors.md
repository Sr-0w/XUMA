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
| complete (incl. parity notes) | 21 |
| fixed on this branch | 7 |
| rule here, wired by the memory agent in images.rs | 3 |
| owned and fixed by the memory agent | 2 |
| closed by measurement (guarded, rule 32) | 1 |

## Matrix

Console input -> where we receive it -> what executes it -> status -> evidence -> fix -> test.

| Console input | Received | Executed by | Status | Evidence | Fix | Test |
|---|---|---|---|---|---|---|
| `CreateShaderResourceView` / `CreateUnorderedAccessView` with a resource (record `[vVIE, i, gen]`, view-table entry) | PE `descriptor.rs` `create_srv/uav` -> `views::entry` -> `ViewEntry` event | `renderer.rs` `call` -> `ViewCache::entry_changed` -> `EntryWriter` at `VIEWS_AT + i` | complete | render-core.md rule 2; once per generation | — | `views::tests::an_entry_is_written_once_whatever_the_slots_that_name_it` |
| SRV/UAV of **no resource** with a description (the probe's `entry 4 NOT MADE srv fmt 42 dim 1 0x0 NO IMAGE`) | same (PE keys `View::Shader(0, desc)`, one entry per description, never forgotten) | `entries::plan` -> `Plan::NullResource` -> `Heap::null_view` | **fixed** | header: `pResource` is `_In_opt_`; the API's null resource with a description is a null descriptor (reads 0, writes dropped); Vulkan's robustness2 null descriptor is the same and the renderer refuses a device without it (`renderer.rs` `null_descriptor`). Gap: the writer took it as waiting for resource 0 (counted `resource_missing` / `textures_pending`, pending and retried for the run); the slot was null already, so the picture is unchanged, the bookkeeping was wrong | 094919e | `entries::tests::a_view_of_no_resource_is_the_null_descriptor` |
| Buffer SRV/UAV: typed, raw (`FLAG_RAW`, R32_TYPELESS), structured | entry | `EntryWriter::buffer` -> `Heap::buffer_view` (SSBO, raw twin, texel form, tables) | complete | header `D3D12_BUFFER_SRV` / `_UAV` layout (union at dword 4 / 2); `desc::tests::srv_and_uav_buffer_unions_sit_where_the_api_puts_them` | — | `desc::tests::*`, `xr-heap-probe` |
| Raw/structured buffer view **not on 4 bytes** (16-bit data at addresses ending in 2) | entry | `entries::placement` -> `ByAddress`: descriptor null, tables keep address, stride word, size | **fixed** | vkback `bufview.rs` `write_buffer_at`: in direct mode the tables are kept and the shaders read by address (`buffer_view_by_address`); the render core nulled the tables, so the view read zero | df4865b | `entries::tests::an_unaligned_raw_or_structured_view_is_read_by_address` |
| Typed or constant buffer view not on 4 bytes | entry | null, loud (rule 32) | closed by measurement | vkback served them from exact copies (`exact.rs`); xr76 counted `unaligned_null: 0` over the whole run (every unaligned view, raw included, was counted there then): the title makes none. A run that meets one aborts under STRICT | df4865b | same test |
| Console strided-typed buffer flag (`*_FLAG_STRIDED_TYPED`, 0x2) | entry | ignored (as vkback) | complete (parity) | header defines it; vkback ignored it too; no proof the title uses it | — | — |
| Ray-tracing structure SRV (dim 11, resource null) | entry / placed buffer shape | `Plan::Structure` -> null descriptor, address in the tables | complete | vkback `write_structure_view` | — | `entries::tests::*` |
| CBV (`CreateConstantBufferView`), null CBV | PE: inline record kind 1 (`constant_words`), else entry; null desc -> `Constant(0,0)` | shaders read kind-1 records by address (C7 row); entries via `EntryWriter::constant` | complete | CONTRACTS C7 "constant buffer view named whole" | — | vkshader `direct_constants_named_whole_*` |
| Texture SRV of every dimension (1D, 1D array, 2D, 2D array, MS, MS array, 3D, cube, cube array): levels, layers | entry | `EntryWriter::texture` -> `Images::view` -> `view_key` (images.rs) | complete | compared field by field with vkback `viewdesc::range`; same words, same rest-of-levels rule | — | `images.rs` tests |
| `Shader4ComponentMapping`, alpha-only and no-alpha formats | entry | `images.rs` `format_mapping` / `components` | complete | vkback `viewdesc::components` | — | `images::tests::component_mappings` |
| **ResourceMinLODClamp** | entry | ignored (`images_min_lod_ignored`; 0 in xr76) | rule here, wiring by the memory agent (diff handed over: `xuma-work/descriptors/view_key-wiring.diff`) | vkback `slotwrite.rs` (vkd3d-proton's rule): minLod via VK_EXT_image_view_min_lod (umem enables it, `has_min_lod`), null past the last level. A streaming title clamps above the levels it has not loaded: their memory holds other bytes | b1a20c6 (`desc::min_lod`) | `desc::tests::min_lod_clamp_follows_the_old_renderer` |
| **Stencil SRV** (format 22/47/120 of a depth image) | entry | aspect from `PlaneSlice == 1` only, no swizzle | rule here, wiring by the memory agent | vkback `viewdesc::components`: the stencil aspect from the format, the stencil (Vulkan red) read in green, zero elsewhere. A stencil read through green reads zero now | 09a6b3c (`desc::stencil_read`, `stencil_mapping`) | `desc::tests::stencil_views_read_the_stencil_in_green` |
| **UAV of an sRGB texture** | entry | storage view in the sRGB format (not storable) | rule here, wiring by the memory agent | vkback `uav.rs` `uav_key`: linear twin | b1a20c6 (`desc::storage_format`) | `desc::tests::storage_views_of_srgb_are_linear` |
| UAV of a depth texture | entry | colour twins per plane | memory agent (`render/src/twin.rs`, branch `xuma/audit-memory`) | vkback `twin.rs`; the title writes the lighting class buffer (D16S8) through R16_UNORM and R8_UINT views: the lighting tiles' root cause | memory's | memory's |
| UAV counter resource | entry (`View::Unordered.counter`) | not used by the host | complete (parity) | the console's append/consume are GDS ops in the shader (vkshader `ds_append`/`ds_consume`); vkback did not bind counters either | — | — |
| Placed SRV/UAV (`CreatePlaced*View`, record kind 2, shape rows) | PE `views::words_for` -> `ViewPlaced` + `ViewShape` | `renderer/placed.rs` (texture once per content, pinned arena slot, placed table) | complete | render-core.md "View lifetime" | — | `placed::tests`, `placed_table::tests` |
| Placed buffer views | shape rows | shaders by address (`VIEW_SHAPES`) | complete | C7 buffer-view row | — | vkshader direct tests |
| Placed view of no memory (address 0) | placed | not entered: reads null | complete | `null_view` in placed.rs | — | `placed::tests::a_view_of_no_memory_*` |
| Placed records the title copies (CopyDescriptors, byte copies) | census thread (heaps read twice a second) | `placed_census` | complete | a copied record is self-describing | — | — |
| Placed table full / moves | — | `placed_table::displace` | complete | rule 32 on failure | — | `a_table_four_fifths_full_takes_every_record` |
| Placed texture or alias view ended while work in flight names its record | — | the record leaves the host's books at once; its row stays until the timeline passes the submission being built, its arena slot released at the same value | **fixed** (C9.4) | the rows were emptied at once, so ops already submitted read null; the slot was released one submission early (the open one could still read it). vkback applied slot changes at submission boundaries | 5b01f61 | `placed_table::tests::a_leaving_row_stays_until_its_readers_completed` |
| `ViewForget` (resource released), generations, reuse after cooling (C4) | PE `forget` -> `ViewForget`; `release_cooled` on `umem::gpu_done_frame` | `entry_forgotten` nulls the slot; reuse written in place | complete | the title releases only after its fence for the readers; the render core publishes `set_gpu_done_frame` from its timeline (`renderer.rs` completed) | — | PE `release_tests::a_freed_entry_is_reused_only_after_its_frame_completed_on_the_gpu` |
| Stale record (old generation) | — | `ViewTable::resolve` -> `Stale` -> null | complete | | — | `views::tests::a_stale_record_reads_null`, `frame::views::tests` |
| Entry whose image ended under it | `Images::take_unshown` | `entry_lost` + `retry` | complete | | — | `views::tests::an_entry_lost_with_its_image_is_made_again_with_its_resource` |
| Inline (placed/alias) slots still showing an image at its end (`stale_inline` 28, xr76) | images.rs `completed` | slot nulled, counted | memory agent | placed ids are unique and `end_placed`/`alias_end` release slots before the image; suspect: images.rs `declare`/`make_from` "remade" paths end the old image without `Renderer::gone`, so alias views of a title object stay | — | — |
| View heaps the title copies (`CopyDescriptors`, `CopyDescriptorsSimple`) | PE `copy`/`copy_simple` (byte copies) | nothing to do: entry and inline records are self-describing; placed ones via the census | complete | | — | — |
| Heap samplers (`CreateSampler`, 13 words) | entry -> sampler heap sync per Execute (`sync_samplers`) | `sampler::from_d3d` -> `state` -> `make`, one per distinct description | complete | header `D3D12_SAMPLER_DESC` | — | `sampler::tests` |
| Console samplers (`CreateSamplerX`, 27 words) | entry | `sampler::from_console` | **fixed** (parity) | header layout of the console description (separate XY/mip/mode filters, address modes 6-8); vkback `layout::sampler` decodes mip from its bit for anisotropic filters (0x54 = point mips); the render core forced linear mips. Unknown modes: repeat -> clamp as vkback, with vkback's rule-32 reports restored | f935319 | `sampler::tests::anisotropic_point_mips_stay_point`, `unknown_address_modes_clamp` |
| Static samplers | translation meta | `pipelines.rs` layout | complete | | — | — |
| Border colours (standard, custom) | sampler | `state`, `make` | **fixed** | every caller assumed VK_EXT_custom_border_color and nothing counted custom samplers against `maxCustomBorderColorSamplers` (vkback `custom_border_room`, vkd3d-proton). `SamplerLimits::of` asks the device; past the extension or the limit, transparent black, loudly | 5b3b802 | `a_custom_border_without_the_extension_is_transparent_black`, `the_custom_border_budget_runs_out` |
| Shader-visible sampler heap size | creation | `sampler::heap_slots` | **fixed** | the API caps it at 2048 (the header's maximum); a larger heap was truncated silently (vkback reported it) | 6738c8c | `a_sampler_heap_is_served_up_to_the_apis_limit` |
| Null CBV descriptor (validation) | — | `Heap::null_view` -> `make(None)`: a null `pUniformBuffer` | complete | the layer's 08940/08938 came from `xr-heap-probe`'s own unused reference descriptor (address 0, range 0); the probe now checks a null CBV slot against the driver's null descriptor | b2d748e | `xr-heap-probe` |
| Comparison with NEVER/ALWAYS on a console sampler | sampler | compare off for 1 and 8 (as vkback) | complete (parity) | | — | — |
| C9.4: a descriptor's content at its op's queue position | — | entries written in place at their event; reuse only after C4; placed rows at their queue position; samplers in place at the Execute (the title rewrites a slot only after its readers completed, as on the console, where the GPU reads the heap at execution) | complete | render-core.md rule 2 | 5b01f61 | — |

## What remains, and why

Nothing in this domain. Wired by the memory agent in images.rs (its file): `desc::min_lod`,
`desc::stencil_read`/`stencil_mapping`, `desc::storage_format` (a tested diff handed over);
depth UAV twins and `stale_inline` are its own.

GPU checks (integrator): `xr-heap-probe` under the validation layer (no 08940/08938, the null CBV
check ok); in a run's review line `view_entries_waiting_now` without the null-resource entries,
`unaligned_null` 0, and no "entry NOT MADE ... NO IMAGE" probe lines for resource 0.
