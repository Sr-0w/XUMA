# xuma-render completeness review (branch `xuma/render-review`)

An independent check that everything the title needs is in place in the new render core
(`runtime/greenfield/render`), against the imported renderer (`vkback`, the reference) and the
console contract, with the gaps found fixed here. 2026-12-12. Evidence: the code, the reports of
the main agent's runs (xr54: gameplay reached, world black), unit tests. This agent ran no game
and no GPU test: every fix below is checked by unit tests only and needs a live run.

Scope (lead's ownership matrix): coverage and correctness. Not performance, allocation, VRAM or
staging (Fable 2), not the translator (Fable 1), not placed-view lifetime (main agent).

## First thing to read: the VRAM blocker of xr54/xr55 is very likely F1

xr55/xr56 look for fragmentation, staging blocks and duplicate copies. Before that, look at F1:
**every placed texture was made from its whole mip chain**, where the title holds (and `vkback`
makes) only the levels from the view's first level on. A 4096x4096 block-compressed texture held
from level 3 took 22 MiB instead of 0.35 MiB, and was filled from bytes that are other textures'.
F1 is the first commit of the branch and touches `images.rs`, `fill.rs`, `placed.rs` (see
Coordination); its counters (`textures_held`, `held_bytes`, `held_whole_bytes`) say at once how
much it saves.

## Coordination (files touched, why)

Each fix is its own commit; mechanisms are in new files. In integration order (the branch's
order, rebased on main 823f9da):

| # | Commit subject (short) | Files | Other owners' files touched |
|---|---|---|---|
| F1 | placed textures held from a level on | new `renderer/held.rs`; `renderer.rs` (`resource_inner` split into `texture_made(id, info, base)`) | `images.rs` (`Image::base`, `make_from`, views moved by the base), `fill.rs` (runs key + first filled level, regions moved by the base) — Fable 2; `placed.rs` (key gets the base, lookup of a texture held lower, `make_placed_texture` through `held`) — main |
| F4 | trace names placed buffers | `renderer/diag.rs` | |
| F2 | target views decoded; layered passes | new `target_desc.rs`; `renderer/targets.rs`, `tape.rs` (`Pass::layers`, `begin_pass_layered`), `front.rs` | |
| F3 | clears with rectangles; 3D slices | `front.rs` | |
| F6 | views over GPU-written textures (alias) | new `renderer/alias.rs`; `renderer.rs` | `placed.rs` (`placed_table_put/take`, `placed_touch`, `placed_end_at`, one call in `placed_view`, alias records named in the census) — main |
| R | review counters on their own report line | new `renderer/review.rs`; one line of `diag.rs` | |
| F7 | target records per call | `stream.rs`, `front.rs` (`ListBuilder::at`), `parallel.rs` | |
| F8 | events counted, SYNC answered | `stream.rs`, `renderer.rs`, `review.rs`, `vkback-bridge/src/lib.rs` | |
| F9 | list semantics (topology, vertex unbind, scissor, GPU writes, queries counted) | `front.rs`, `gfx.rs` | |
| F10 | sampler heap defined and re-read | `renderer.rs` (`sync_samplers`, start), `review.rs` | |
| F11 | IGNORED: view entries waiting now | `renderer.rs` (`ignored`), `views.rs` | changes what three IGNORED names mean: drop if unwanted |
| F12 | placed view of no memory = null view | | `placed.rs` (early return in `placed_view`, `null_views`) — main |
| F13 | placed table: move an occupant | new `renderer/placed_table.rs` | `placed.rs` (`placed_table_put`, `entry_slots`, `table_moves`) — main |
| F14 | alpha-only and no-alpha formats | `renderer/targets.rs`, `gfx.rs` (target format), `renderer.rs`, `warm.rs` (decision at start) | `images.rs` (`format_mapping`, `alpha8_native`) — Fable 2 |
| F15 | present keeps aspect ratio; planes counted | new `present_fit.rs`; `present.rs`, `renderer.rs`, `review.rs` | |
| F16 | ResolveSubresource | `tape.rs`, `front.rs`, `renderer.rs` (`ImageRef::samples`) | |

Nothing Boxon-named was modified. The translator was not touched. The vkback optimisation
inventory was handed to Fable 2 before anything was written (only `arena.rs`, `residency.rs`
headers and the commit list were read).

## Coverage matrix

**Stream events** (`stream.rs`): CALL, CREATE, GONE, WRITTEN, MEMORY (target records) handled;
SLOTS not used by design (counted); SYNC was dropped, now answered and counted (F8); FRAME, START,
END counted as marks; unknown kinds and short events were dropped, now in IGNORED (F8).

**List calls** (`front.rs`; "counted" = in IGNORED):

| Call | vkback | xuma-render |
|---|---|---|
| Draw, DrawIndexed, DispatchMesh, Dispatch | run | run; unknown topology was drawn with the previous one, now refused and counted (F9) |
| ExecuteIndirect | clamp + native | native or device-generated commands; refusals and failures counted |
| DispatchMeshX | not seen | counted (`draws_graphics_pending`), not implemented: its arguments are not decoded |
| DispatchX, CopyTextureRegionX, CopyResourceX, ListResetX | beside the plain call | DispatchX falls in `list_calls_pending` (counted) though its plain call runs: informative only |
| CopyBufferRegion, CopyMemory | run | run, GPU writes told to the registry |
| CopyTextureRegion (image-image, buffer-image, image-buffer) | run | run; image-to-buffer did not tell its write, fixed (F9); buffer-to-buffer footprints counted |
| CopyResource | run | run (buffers, images up to 16 levels) |
| Resolve | run | was counted, now runs for colour (F16); depth resolve counted |
| Targets, ClearRtv, ClearDsv | run | run; wrong record per call (F7), wrong depth/3D views (F2), rectangles dropped (F3): fixed |
| Viewports, Scissors, Topology, StencilRef, BlendFactor, DepthBounds, IndexBuffer, VertexBuffers | run | run; scissor edge and vertex unbind fixed (F9); 8-bit index never asked |
| Barrier, BarrierGroups(Full), Sync | run | memory barriers (all images stay GENERAL) |
| Write32/Write64 (labels, timestamps) | run | run; Write32 with a timestamp flag counted (`label_stamps_pending`, 0 so far) |
| WaitValue(64) | CPU hold | scheduler (main, Fable 2) |
| QueryMark, ResolveQueries | plausible values | same values, now counted (`queries_not_measured`) and told as GPU writes (F9). **Not measured: still a stand-in** |
| HwRtBuild, HwRtCopy | hwrt | rt.rs; failures counted (all of xr54's were allocation failures) |
| AllocateUpload | none | counted in `list_calls_pending` if it ever comes in a list |

**Queue/device calls** (`renderer.rs`): Execute, Signal, Wait, FenceSignal, Present,
CopyPageMappings(Ranges), ViewEntry/ViewShape/ViewForget, ViewPlaced handled; Create*View,
CopyDescriptors*, PipelineBuilder covered by the view-table events; anything else counted
(`calls_pending`). UnregisterPagePool falls there (counted).

**Descriptor paths**: entries (written once per generation; waiting ones now a state, F11);
constants and placed buffers by address (shape rows); placed textures (F1 held levels, F6 alias,
F12 null view, F13 table room); samplers (F10); raw twins, typed buffer views, structures: read,
no defect found; UAV counters: the view's counter resource is ignored and the translator has no
counter operation: **not implemented, not counted** (no evidence the title uses one).

**Formats**: typeless families, sRGB views, BC, R11G11B10, R9G9B9E5 mapped; alpha-only and
no-alpha fixed (F14); DXGI 116/117 (console 10-bit float) have no host format: refused and
counted (`images_refused_format`, 0 in xr54); depth 24 as D32F (exact).

**Present**: first plane's first resource, blit, now letterboxed (F15). Missing: see below.

## Findings and fixes

* **F1** Placed textures made from their whole description. Evidence (xr54): 41,981 textures
  made, 82,082 views not made, 83,940 images failed, first errors "device memory allocation has
  failed" for RT and generated commands (803,549 and 17,940 failures follow from it), 9,405
  "contested" ends, a placed texture's title memory "unreadable" over its whole range. Cause and
  fix as in the box above (`renderer/held.rs`; as `vkback` `Img::base`/`held_from`).
* **F2** A depth-stencil view was read with a render target view's layout and dimension numbers
  (a 2D array view lost its slice: every cascade or cube face drawn into slice 0); a 3D target's
  slices were read as array layers; passes had one layer. `target_desc.rs`.
* **F3** A clear with rectangles on a target outside the current pass cleared the whole view.
* **F4** The trace printed placed buffer views as `placed MISSING` (most of the 10k).
* **F6** A view placed at the address of a texture the GPU writes was made a second texture from
  title memory (black): now a view of the written texture in the view's format, as `vkback`
  `alias_at`. This is the path of textures compute writes and shaders read through another
  format (sky, probes): a strong candidate for the black lighting once F1 lets views be made.
  Residual risk: a *placed* written texture has no end the host sees; if the title reuses its
  memory for a texture of the same shape, the alias shows the old image (the mismatch case is
  counted apart, `mismatched_placed`).
* **F7** One target record per slot per list was kept: every Targets/clear of a list resolved a
  slot to the record its last call read.
* **F8** SYNC events were dropped (a title thread would wait for good); now answered "nothing
  written back" and counted. Unknown and short events counted.
* **F9–F16** as in the table and the commit messages.

## Second round (after the first 20 commits were integrated, main ea9eb4e)

Claims (ownership matrix): new files `render/src/writeback.rs`, `renderer/back.rs`,
`bin/xr-writeback-probe.rs`; small edits in `renderer.rs` (two hook lines, fields), `alias.rs`,
`review.rs`, `present.rs`, `gfx.rs`; title side `crates/xuma-gpu-vk/src/queue.rs` (`present`
only) and `frame` (`decode.rs` Present, `d3d.rs` `present_planes`). Nothing in `images.rs`,
`fill.rs`, `placed.rs`, `census.rs`, `sync_samplers`, the translator.

| # | What | Files |
|---|---|---|
| W1 | Write-back of a GPU-written texture into title memory: mechanism (reverse of a fill, swapped detile runs) and GPU probe | `writeback.rs`, `bin/xr-writeback-probe.rs` |
| W2 | When: only a written texture known to be read through title memory (a placed view of another shape over it), only after a submission whose lists may write it (the title's barriers, copies, resolves, target records); the write is told to the derived registry, which refills the reader | `renderer/back.rs`, hooks |
| P1 | Present planes recorded whole on the title side (72-byte plane parameters, every plane's resources and source rectangles, read guarded); decoded (`present_planes`); the core shows the first plane's source rectangle, counts other colour spaces and extra planes | `queue.rs`, `frame`, `review.rs`, `present.rs` |
| G1 | `ALPHA_FACTOR` blend factors multiplied colour by the constant's colour, not its alpha | `gfx.rs` |

Design rules: W2 looks at a list's calls only while a read texture exists (nothing per frame
otherwise), writes back in a submission of its own ordered by memory barriers on the queue (no
CPU hold, no lock), and leaves refills to the registry's rule. P1 costs one small record per
present.

W1/W2 limits, to do next (needs the written copies in the derived registry by page, an edit of
`texture_made`/`gone`/`reach` to agree with Fable 2):
* the SYNC before a CPU store (`over_pages_at_position` -> write back the copies ahead -> answer
  the token with the submission's value; then the store is applied to the image by a fill);
  today answered "nothing written back" and counted. The title side marks the textures a
  list's copies write at each Execute (`pagesync::early`), so SYNC events can come under the
  core; xr54's stall dumps show no thread waiting on one (checked), so none came in that run;
* a CPU *read* of a written texture: no fact tells it (reads are not guarded); vkback used a
  fixed list of shapes, which is not generic and was not brought over;
* a reader that is itself a placed texture over a placed written texture is "contested" by the
  placed rule and ends at each write-back instead of refilling (it is made again when named).

Reviewed in this round, no defect found: `gfx.rs` raster, depth, stencil, logic-op, compare and
cull mappings (winding is right with the flipped viewport); `push.rs` (root tables are offsets
from the view heap's start for sampler tables too, as vkback: parity, not checked against the
translator). Noted, not fixed: depth bias of 24-bit depth made 32-bit float keeps the title's
integer bias (another unit near 0); no tessellation state (a patch pipeline fails, counted);
conservative raster and forced sample count ignored without a count. `indirect.rs`: argument
types and refusals read (every refusal counted); `rt.rs` not read; video: not looked at (lowest
priority).

## The fixes against the core's design rules (render-core.md)

vkback was read for its semantics only; none of its mechanisms (slot mirror, per-slot state,
supersede rules, per-frame descriptor writes) was brought over.

| Rule | How the fixes keep it |
|---|---|
| 1. No allocation per draw | Nothing added to a draw allocates: the topology check is a match, clears write fixed arrays in sixteens, vertex unbinding writes the list's own state. `tests/no_alloc.rs` passes with every fix. A list's target record versions go in the recording's reused vectors, one per *changed* record, not per call. |
| 2. No repeated resolution | F1, F6, F12, F13 act when a placed record is first named (once per record), never per slot or draw; a held texture, an alias view and a null view are decided there and stay. Target views (F2) are still made once per (resource, description). The sampler sync (F10) still compares words and makes nothing for unchanged slots; an unresolved slot is read again only until it resolves. No mirror, no per-frame descriptor write was added. |
| 3. No global lock on the workers' path | No lock added. The workers read `ListRec::target_at` (their own list) and the read-only catalog; `ListBuilder::at` is the worker's own. The alias and placed tables belong to the front thread. The alpha-only decision is a `OnceLock` read (no contention after start). |
| 4. Synchronisation from real dependencies | No CPU hold added. The SYNC answer (F8) is given at the event's stream position and names a timeline value (0: none), the title's thread waiting on the GPU timeline as before. Clears in a pass of their own (F3) and the resolve (F16) are ordered by memory barriers at their place, as the existing clears and copies. The new GPU-write reports (F9) feed the derived registry (C8.7), which orders refills. |

## Still missing (not fixed here)

1. **Write-back of GPU-written textures into title memory** (C1; `vkback` texback/cpusync):
   second round W1/W2 does the case of a placed view of another shape; the SYNC and CPU-read
   cases remain (see "Second round"). Before that: the core wrote none. A title CPU read, or a view of *another shape* over a written texture,
   reads title memory that does not hold the GPU's result (counted:
   `placed_views_over_written_mismatched`, `cpu_syncs_without_write_back`). If the black loading
   images persist after F1/F6, the review line's `first mismatch` names the shapes.
2. (Done in the second round, P1, except composing a second plane and converting colour spaces.)
   **Present parameters (title side, `xuma-gpu-vk/src/queue.rs` `present`)**: plane parameters are
   recorded with a 24-byte stride where the console's structure is 72 bytes, so source
   rectangles (a title that renders a part of its image), colour space, scale filter and every
   plane after the first never reach a renderer. To do with whoever owns the title side: record,
   per plane, its resources, source rectangles, colour space, scale filter and flags after the
   existing fields (older decoders read them as leftover).
3. **HDR / colour space**: the swapchain is B8G8R8A8 sRGB-nonlinear and the blit converts
   nothing; right only for an SDR picture already encoded for display.
4. **Measured queries** (occlusion, statistics): stand-in values, counted.
5. **DispatchMeshX**, **depth resolve**, **UAV counters**, **buffer views larger than the
   device's storage range** (cut without a count in `heap.rs`).
6. **Second shader-visible sampler heap**: one is mirrored; counted when two live.
7. Not reviewed for lack of time: `indirect.rs` and `rt.rs` internals, `push.rs` host words,
   `gfx.rs` pipeline state (blend, depth, stencil, rasteriser), video decode.

## Runs asked from the main agent

1. A discovery run to gameplay with this branch. Read: `placed views` (`textures_held`,
   `held_bytes`/`held_whole_bytes`, `not_made`, `null_views`, `table_moves`), `images_failed`,
   the budget lines, and the `xuma-render review:` line (`views over written textures`: records,
   mismatched, first mismatch; `first image error`). A capture at gameplay with the descriptor
   trace (`placed MISSING` now names texture views only).
2. If the picture is still black with views made: the same with `XUMA_DEBUG` category `placed`
   and a capture, to see which targets stay zero.
3. On the GPU (AGENT_WINDOW): `xr-fill-probe` after F1 (the fill of a held texture), and one
   image made in the alpha-only format (F14).
