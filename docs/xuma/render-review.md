# xuma-render completeness review (branch `xuma/render-review`)

An independent check that everything the title needs is in place in the new render core
(`runtime/greenfield/render`), against the imported renderer (`vkback`, the reference) and the
console contract, with the gaps found fixed here. Started 2026-12-12. Evidence comes from the
code, from the reports of the main agent's runs (xr54: gameplay reached, world black) and from
unit tests; this agent runs no game.

## Coordination (files touched, why, and how to merge)

Each fix is its own commit; mechanisms live in new files where possible.

| Commit | Files | Why |
|---|---|---|
| F1 placed textures held from a level on | new `render/src/renderer/held.rs`; `renderer/placed.rs` (texture key gets a base level, `make_placed_texture` goes through `held`; two counters); `renderer.rs` (`resource_inner` split: `texture_made(id, info, base)`; `first_image_error`); `images.rs` (`Image::base`, `Images::make_from`, views moved by the base); `fill.rs` (runs key, copy regions moved by the base); `renderer/diag.rs` (report: first image error) | see F1 below |
| F4 trace names placed buffers | `renderer/diag.rs` (`placed_trace_name`) | see F4 |

`placed.rs` and `census.rs` are the main agent's: the change in `placed.rs` is the key type
(`TextureKey = (address, description, base)`), the lookup of an existing texture held from a
lower level, and `make_placed_texture` building its info through `held::held`. Nothing else in
its logic (ends, pressure, census) is changed. Nothing Boxon-named was modified.

## Findings and fixes

### F1. Placed textures were made from their whole description (root cause of the placed views not made)

* **Evidence (xr54 report).** `placed views: textures_made 41,981, not_made 82,082`;
  `images_failed 83,940`; first RT error `allocate 33554432 B: A device memory allocation has
  failed`, first indirect error `allocate 16777216 B: A device memory allocation has failed`;
  `indirect_failed 803,549`, `rt_builds_failed 17,940`; `ended_contested 9,405`,
  `evicted_for_room 13,521`; fills of 26.2 GB in 92,846 fills. The texture audit of the same run
  shows a placed BC7 texture whose title memory is "unreadable" over its whole range. The card's
  memory was exhausted by the placed textures; every later image, generated-commands buffer and
  acceleration structure failed with it.
* **Cause.** The console lays the levels of a texture out with the smallest first; a streaming
  title describes the whole chain at an address but gives memory only to the levels it holds (a
  prefix) and names them by a view whose `MostDetailedMip` is the first held level. `vkback`
  makes such a texture from that level on (`Img::base`, `held_from`, frame
  `TextureInfo::base_level` / `hold_from`); the title-side layer does the same for its host
  copies. xuma-render used neither: each placed texture was an image of the whole chain (a
  4096x4096 BC7 texture held from level 3 took 22 MiB instead of 0.35 MiB), filled from and
  registered over the whole chain's bytes, which belong to other textures or are not mapped; the
  over-long ranges made neighbours "contested" (ended at their next write) and refilled copies
  on writes that were not theirs.
* **Fix.** `renderer/held.rs`: the first level from the view (shader views of 2D textures, as
  `vkback` and the title side), the image's base level and the narrowed info. A placed texture's
  key is (address, description, base); a record is served by a texture already held from a lower
  level. `Images::make_from` makes the image from the base level; views and fills name the
  title's levels and are moved by the base; a view of a level the image does not hold is refused
  (counted), never moved onto other levels. The fill's runs are cached by first filled level too
  (the same shape held from another level packs its runs differently).
* **Tests.** `renderer::held::tests` (first level, narrowing, bytes, runs inside the prefix,
  whole-block bases, what stays whole), `images::tests::views_of_an_image_made_from_a_level_on`.
* **Not checked here.** A live run (asked below): `textures_held`, `held_bytes` against
  `held_whole_bytes`, `not_made`, `images_failed`, `ended_contested` in the report.

### F4. The descriptor trace called placed buffer views "MISSING"

Placed buffer views are read by address through their shape's row and never enter the placed
table; the trace printed every one of them as `placed MISSING` (most of the "10k missing slots":
records whose address lies in the frame's descriptor memory, such as `0x4228c020 0x80298000`, are
buffers). The trace now says `placed buffer`, `placed MISSING` (a texture view the table lacks)
or `placed BAD SHAPE`.

## Runs asked from the main agent

1. After F1: a discovery run to gameplay with the usual report; read `placed views` (`textures_held`,
   `held_bytes`/`held_whole_bytes`, `not_made`, `fail_*`), `images_failed`, `first image error`,
   `indirect_failed`, `rt_builds_failed`, and a capture at gameplay (descriptor trace: `placed
   MISSING` should now name texture views only).
