# Audit: memory coherence (umem, derived, binds, budget, pagesync; render's copies, aliases, write-backs, images, heap, retire, arena)

Branch `xuma/audit-memory`, 2026-12-12. Scope (lead's correction): the completeness of xuma-render
and its wiring to umem, the ledger and the derived registry; vkback is the functional reference,
never the architectural one. Each row: the console input, where xuma-render receives it, what
executes it, status, evidence, fix, test.

Status words: **complete**, **incomplete**, **missing**, **not wired**, **violates** (invariant).

## Matrix

| # | Console input | Received | Executed on Vulkan | Status | Evidence | Fix | Test |
|---|---|---|---|---|---|---|---|
| M1 | Unordered views of a depth-stencil texture's planes (UAV `PlaneSlice`; R16 of a D16 plane, R8_UINT of the stencil plane): the tiled lighting's class buffer | `Images::view` from view-table entries and placed records | Colour twin per plane, made with the first such view; copies at the title's barriers into and out of unordered access (`twin.rs`), exact stages | **complete** (was: storage view on an image without STORAGE usage, the stores lost: the lighting tiles of xr77) | UAV desc `D3D12_TEX2D_UAV { MipSlice, PlaneSlice }`; depth textures are never promoted implicitly (explicit barrier); vkback `twin.rs`, title-side `twin_texture` | 94b0bf6, 91ead9e | twin.rs unit tests; images `unordered_views_of_a_depth_texture_go_to_its_twin`; **GPU: xr-twin-probe passed (420827c)** |
| M2 | Title writes (DirectStorage, kernel, CPU by guard, remaps) over a texture the GPU writes | derived registry invalidations (`reach`) | GPU-written colour textures registered by their title memory; `gpu_ahead` from each list's declared writes; refill, keep (C8.7) or rule-32 conflict, as vkback `derived_reach` | **complete** (was: not registered, never told) | C8.7, one-write-path.md 4; vkback derived.rs | 92f9cc7 | 139 render lib tests; no device test drives `reach` |
| M3 | CPU store / write into bytes of a GPU-written copy (SYNC) | `cpu_sync` (review.rs) | Page marks at first GPU write (pagesync); `sync_cpu_access`: copies over the pages through every view, kept open, those ahead written back, answered with the write-back's timeline value | **complete** (was: answered "nothing", no page marked; the bridge never gave the waiters xuma-render's timeline) | C8.8-C8.9; liveproto cpusync; vkback texback.rs | 420827c | build + lib tests; not run on GPU |
| M4 | A placed view of another shape over a GPU-written texture | `placed_alias` `Over::Mismatch` | write-back after each submission that may write it (back.rs) | complete (unchanged) | render-review W1 | — | xr-writeback-probe |
| M5 | A placed view of the same texels as a GPU-written texture | `placed_alias` `Over::Alias` | view of its image in the view's format | complete (unchanged) | vkback `alias_at` | — | alias.rs tests |
| M6 | A placed view of the same texels as a copy of title memory (object texture, or another description) | `placed_alias` → `copy_over` | view of that image (one texture, one image) | **complete** (was: a second copy, filled and refilled) | C1 (one identity) | a7951b9 | `a_view_of_a_copys_texels_shows_its_image` |
| M7 | A streamed texture gaining lower levels | `placed_view` (key with base level) | the image held from the lower level replaces the higher ones at once | **incomplete**: duplicates removed (a60d090); the new image is still filled whole. Native target: one image, levels bound as they stream (sparse residency) | held.rs, F1 | a60d090 | 139 lib tests |
| M8 | GPU→GPU over the same bytes, other identity (texture over texture, `written_over`) | alias census | measured only (census, `over_at_position` through aliases) | **incomplete**: awaiting the census run on a7951b9 | C9.3 | 54b7b50 | `the_objects_over_a_range_are_found_through_every_view_of_its_pages` |
| M9 | Title GPU stores into title memory through buffer views / by address over a copy | — | not reported (C8 known gap; needs the translator's writer sets, C9.5) | **missing** (translator domain) | C8 gaps, C9.5 | — | — |
| M10 | Imported host memory bound into the sparse title window | umem `queue_bind` | as before | **violates** VUID-02731: the driver advertises host-allocation import for no sparse buffer (measured) | external buffer properties query, RX 7800 XT | startup fact logged (6d60969); lead's study b995dabe | — |
| M11 | 16 GiB window buffers | umem `window` | as before | **violates** VUID-06409 (maxBufferSize 2 GiB) | vk-poc 2026-12-04, VVL | logged (6d60969); lead's study | — |
| M12 | Budget: allocations at the card's limit (RT, textures) | `Gpu::buffer_within`, `Renderer::room` | within the limit or refused; room from retiring images, idle placed textures, unshown copies (made again when named) | **complete** for the interface; RT call sites: RT agent | C4, C11 L2 | 166bfd1 | lib tests; not run on GPU |
| M13 | ResourceMinLODClamp | `view_key` | `VkImageViewMinLodCreateInfoEXT`, null view past the last level | **complete** (was ignored) | vkback slotwrite.rs | 91ead9e | `a_shader_views_min_lod_clamp_is_applied` |
| M14 | Storage views of sRGB textures; stencil SRV formats | `view_key` | linear twin format; stencil aspect, green | **complete** | vkback uav.rs, viewdesc | 91ead9e | images tests |
| M15 | Image end with inline descriptors still naming it | `Images::completed` | the slots made null leave the view cache | **complete** (was: stale_inline 28, a later lookup got a null slot) | xr76 | 91ead9e | `an_inline_view_whose_image_ended_is_made_again` |
| M16 | Image and view lifetimes by timeline (C4) | images retire queue (TwoStep), arena, retire.rs | destroyed after the last submission that may read them and no descriptor shows them | complete (reviewed) | resource-lifetime.md | — | images, views tests |
| M17 | Remaps under copies and GPU-written textures (C5) | derived `Cause::Mapping` | registered again, filled from the new pages, `gpu_ahead` and page marks dropped | complete | C5 | 92f9cc7, 420827c | derived tests |
| M18 | Write-back of GPU-written textures the CPU reads without writing | — | no fact tells a CPU read (reads are not guarded) | **missing**: vkback served it by a table of kinds (not generic). Open with the lead | vkback texback.rs `KINDS` | — | — |
| M19 | Block slack of image memory (2.3 GB in xr76) | images.rs `Blocks` | first fit in 256 MiB blocks | **incomplete**: waiting for the run's numbers | xr76 | — | — |

## Counts

complete 12 (M1-M6, M12-M17 less M7/M8), incomplete 3 (M7, M8, M19), missing 2 (M9, M18),
violates 2 (M10, M11; under the lead's study).

## Hooks outside my files (listed in the commits)

front.rs (`Catalog::twin`, one call per barrier arm), renderer.rs (Tables twins, room stats,
`keep_room`, `copy_noted`, `forget_slots`), review.rs (`cpu_sync` answer, counters),
entries.rs (null view), views.rs (`forget_slots`), placed.rs (`superseded_by_levels`,
`placed_evict_idle`), vkback-bridge (cpusync timeline), render Cargo.toml (xuma-liveproto).

## xr79 (census on a7951b9, loading screens only, 150 s): what holds the card

| Class | Count | Bytes |
|---|---|---|
| shared texture copies (blocks) | 16,049 | 1.29 GB in 5 blocks |
| own render targets | 433 | 2.61 GB |
| own depth | 352 | 0.76 GB |
| depth twins (with their buffers, before c796a25) | 315 | 0.66 GB |

Census: GPU->GPU 59,655 overlaps, all partial, none of the same shape, through page aliases (raw
addresses far apart); GPU->copy 64,884 (56,745 partial); no aliasing barrier, 2,061 discards;
516 remaps under GPU-written textures. Almost all from one 3840x2160 target whose pages the
title gives to its other transient targets through mappings.

Consequences:
* The streamed-levels duplicates are not what fills the card at loading (superseded 0, placed
  1.29 GB in all). M7 keeps its design (one sparse resident image, levels bound and filled as they
  become resident; umem level binds b646633) but comes after M20.
* Twins: c796a25 drops their buffers (maintenance8), about half of the 0.66 GB.
* **M20, next: card memory of GPU-written textures keyed by the title's physical pages.** On the
  console the transient targets are the same memory. Natively: a GPU-written image is bound page
  by page (opaque sparse binds, `Memory::bind_image_pages`) onto card pages keyed by the ledger's
  physical identity of the title page each 64 KiB stands for (`Backing`), shared by every image
  over the same pages; a remap rebinds the pages that changed (no new image), the old card pages
  retire behind the readers (C4). Memory: the union of the targets' physical pages instead of
  one allocation each (2.6 GB of own targets for a few hundred MB of distinct pages in xr79).
  Open before it becomes the default: whether sparse-bound targets keep the driver's colour and
  depth compression (to measure with a probe drawing into a sparse-bound and a plain target,
  GPU time by timestamps).
