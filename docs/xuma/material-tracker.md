# Material tracker: textures as the geometry uses them (2026-12-05)

Pass F (graphical fidelity) diagnostic. It extends `XUMA_TEXPATH` ([texture-latency.md](texture-latency.md))
from "when a texture is loaded and published" to "which geometry uses which texture, in what state,
and how that changes over time". It is not a second infrastructure: it is built on texpath's hooks,
the ledger (C0) and the derived registry (M4), and writes its report beside texpath's. No game
run has used it yet. Everything below is unit-tested or synthetic-tested offline (section 9).
No number in this file comes from a run.

Switches: `XUMA_TEXPATH=1` plus `XUMA_MATTRACK=1` (light) or `XUMA_MATTRACK=deep:key=value,...`.
Level 3 also needs translations made with `XUMA_MATTRACK_SPV=1|2`, which means a re-bake.
Report: `XUMA_MATTRACK_FILE` (default `mattrack.txt` in the run's folder), rewritten every 120
presents. The run log gets one `material tracker (XUMA_MATTRACK): ...` line at the same time.

## 1. Feasibility per level

| Level | What | Feasible now | Built |
|---|---|---|---|
| 1 | Stable identity of draws, mesh dispatches, indirect draws, dispatches, and their instances | Yes, from what vkback holds at recording: the ledger for the geometry's pages, the shader keys, the render targets | Yes (vkback `mattrack.rs`) |
| 2 | Materials, descriptors, Vulkan resources and ledger generations correlated with each draw | Yes for everything named through descriptor tables (the PE side already sends each draw's table reads). Not for slots reached only by a dynamic heap index (SM 6.6 bindless): level 3 covers those | Yes (light mode) |
| 3 | The resources shaders actually sample | Yes, with one translator change (one funnel, `Lower::handle`, and one image-op site), so a re-bake | Translator part behind `XUMA_MATTRACK_SPV`, separate commit, **needs a re-bake**. Host side built |
| - | Mips actually used | Not without more per-sample instrumentation (section 8.1). The mips *available* (image levels, first level) are recorded | Available mips only |
| - | Contribution to visible pixels | Not cheaply (section 3) | No (designed) |

## 2. Identity scheme (level 1)

Addresses are recycled by the title, so no identity uses an address alone.

* **Memory identity.** For each buffer a draw's geometry comes from (the index buffer when the draw
  reads it, the first vertex buffer its input layout reads, the first four root SRVs that are not
  ray-query top levels), the ledger is asked for the page at the address: `(page number,
  allocation it came from, offset in the page, size)`.
  * A buffer shown at another address over the same pages keeps its identity.
  * An address given to other pages, or a page given to another allocation, gets a new one.
  * The page's generation is not part of the identity: it changes at every view change. It is
    summed per draw (`geom_gen`), and a change under a stable identity is reported as
    `geometry remapped` (legitimate).
  * Memory the ledger does not know (the title's virtual allocations until commit regions are in
    the ledger, [memory-derived.md](memory-derived.md) request 3) falls back to the address. Such
    draws are counted (`geometry buffers over memory the ledger does not know`).
  * The ledger is asked once per page and present, from a cache cleared at each present.
* **Geometry** = hash of:
  * the shader keys (the shader store's, stable across runs);
  * the op kind;
  * the counts that do not vary with culling: index or vertex count and start, base vertex. Not the
    instance count, and not the group counts of mesh or compute dispatches;
  * the render pass (its colour and depth targets' formats and sizes, not their ids);
  * the memory identities above.
* **Site** (one draw of one instance) = geometry + its *occurrence*: how many draws of the same
  geometry came before it in the frame. The same mesh drawn N times is told apart by order, which
  holds while the title's draw order of that mesh holds. The occurrence is in every report line, so
  an anomaly on a site with occurrence > 0 can be read with that caveat.
* Per-instance data in rotating constant buffers (root CBVs) is left out of the identity on
  purpose: those addresses change every frame.
* Ids are 64-bit, splitmix-style hashes. They are stable across runs on the same build and shader
  store (unit test `hashes_are_stable`), so two runs' reports can be joined on them.

## 3. Bound, sampled, contributing

Three distinct states. They are never merged in the report.

* **Bound.** A slot that the draw's tables name, at the moment of the draw, shows the texture.
  * The PE side sends, with each draw, the slots its shaders read through tables (boxon-gpu-vk
    `draw::State::reads`: every used table entry), and drops a slot it already sent in the same
    list with the same words.
  * vkback learns, per pipeline, where in its root tables those reads fall: a *footprint* of
    (table root slot, byte offset), up to 512 entries, learned from the reads it does get. At every
    draw it names the slots at those offsets of the tables bound now.
  * `words_at` keeps the last words the PE side sent per slot, so that a pass-B view-table entry
    resolves to its own host index. These are descriptor words, not page facts. They are exact
    because the PE side only drops a repeat of identical words in the same list.
  * What a slot shows is vkback's `slot_img`, which names only textures filled from title memory
    (placed or evictable). A position with no id there is not thereby null: vkback's `mt_slot`
    says what the slot holds (`mattrack::Slot`: an image the tracker does not follow, a buffer
    view, the title's own null, or a null descriptor with the exit of its last write). Until
    2026-12-06 every such position was reported `null` ([null-slots.md](null-slots.md)).
  * A footprint position counts as an image position once a slot there has shown a texture filled
    from title memory. Only a null descriptor the renderer left (held, retry owed, refused,
    dropped, final, no write recorded) is reported as `null` from then on; the title's own null is
    `title-null`, a buffer view `not-an-image`, another image `untracked`.
* **Sampled** (level 3). A shader executed a texel read (sample, gather, load; not a size or LOD
  query) through a descriptor read at that heap index, in that frame.
  * It is per frame, not per draw: the bitmap does not say which draw.
  * A texture sampled with no draw of the frame binding it was reached by a dynamic, bindless
    index. That is counted.
  * The deep watch (section 8) counts hits on one slot and names the last shader.
* **Contributes.** Not measured. Two designs, neither built:
  * (a) Per-pixel attribution. For a targeted texture in deep mode, replace its descriptor for one
    frame with a marker texture and diff the presented frame (a readback, one frame, on demand).
  * (b) Translations that, in pixel shaders, AND the sampling lane's "not discarded" with
    post-depth coverage and count in a per-slot counter. This adds per-pixel atomics, so deep only.

  Both are deep-mode only and both cost a re-bake for (b). Until one exists, the report never says
  "visible".
* **Semantic identity.** Material names and texture names are not accessible. The report says
  "texture id 0x..." (the renderer's id) and "site 0x..."; texpath's per-texture line
  (`texpath.txt`) has the same id with its title range.

### 3.1 Proposal: the contribution probe (design (a), not built; lead, 2026-12-05)

Chosen over (b) because it needs no re-bake, no per-pixel atomics and no permanent cost: it acts
on one texture, for three frames, on demand. It is a diagnostic in the sense of AGENTS.md rule 5:
it changes what one frame shows, so it has a named switch, is off by default, and logs when it acts.

* **Switch.** `XUMA_MATTRACK=deep:tex=<id>,contrib=<present>`. At that present the renderer runs
  the probe once on texture `<id>`. A level-3 watch on its slot may run at the same time.
* **Marker.** An image with the same description as the target: dimensions, format, levels,
  layers. Every level is cleared to a marker colour that is unlikely in the title's frames, with
  `vkCmdClearColorImage`: saturated magenta, or for integer and depth-like formats a value at the
  top of the range. It is a temporary object for the probe's three frames, not a copy of the
  target.
* **Frames.**
  * N (the given present): drawn normally.
  * N+1: every slot that shows the target shows the marker instead (`img_slots`, written through
    the normal slot path), and the target's other slots are not touched.
  * N+2: the slots are written back to the target.
  * Each of the three presented images is read back once. That is three readbacks of the
    swapchain image, in the present path, waited on that frame's own fence, with no global sync.
* **Result.**
  * A pixel *contributes* when frame N+1 differs from N **and** from N+2, while N and N+2 agree
    within a tolerance. The agreement test removes motion and animation: what changes by itself
    between N and N+2 is not counted.
  * The report adds one `contrib` line: tex, frame, pixels contributing, pixels that moved by
    themselves (N vs N+2), the bounding box of the contributing pixels, and the sites that bound
    the texture in N+1 (from the light mode's history).
  * The three frames are written as PNG beside the report for the lead's visual check (cropped to
    the render, as published images are).
* **What it cannot say.**
  * A texture whose effect is hidden by the marker's own value (a mask read as 0 or 1) may show no
    difference.
  * A texture read only by passes whose output never reaches the frame (shadow maps of objects off
    screen) contributes 0 in that frame, which is correct for that frame and nothing more.
* **Cost.** Three frames of slot rewrites for one texture, one marker image, three swapchain
  readbacks (about 15 MB each at 2560x1440 RGBA8) and their comparison on the CPU (tens of ms,
  once). Nothing when the key is absent.
* **To build.**
  * the marker image and its clears (a texture made by the renderer, not from title memory: not
    registered with the derived registry);
  * a hook in the slot path that substitutes and restores, keyed on the probe's three presents;
  * a swapchain readback in `present.rs`;
  * the comparison and the report line.

  Estimate: one vkback module plus small hooks; no translator change.

## 4. Texture state and generations (level 2)

texpath's hooks (`made`, `range`, `filled`, `put`, `published`, `gone`) forward each event to
`umem::mattrack` with one call each. The tracker keeps the *current* state per texture, where
texpath keeps first times:

| State | Meaning |
|---|---|
| `empty` | Made, never filled. |
| `partial` | Filled from part of its memory. |
| `whole` | Filled with all of its memory, or bound in place. |
| `stale` | Invalidated by the derived registry (its title pages changed) after its last fill and not refilled yet: an old generation. An in-place image is dropped by its owner instead, and a never-filled texture stays `empty`. |
| `gone` | The renderer let it go. |
| `untracked` | Not a texture filled from title memory (render targets, GPU-written images). |

Generations:
* At each fill the ledger is asked for the first page's `(number, generation)`. This is the
  generation the contents came from. When it differs from the previous fill's, `backing_changes`
  is incremented: the texture was filled from other pages.
* A page change under a texture is never detected by the tracker itself. It is the M4 invalidation
  arriving through `Put::Invalidated`. No mirror of page facts is kept.

## 5. The classifier: anomaly vs legitimate change

Per site and per position (table root slot << 15 | offset / 32), at each observation:

| Anomaly | Rule | Cause given |
|---|---|---|
| `late-texture` | The position showed something `empty`, `partial`, `null` or `stale` in an earlier frame, and now shows a whole texture. | The texture's renderer waits (refused, budget, unnamed, ring, timer), else "the bytes came late" (see texpath stages 1-3). |
| `disappear-reappear` | A texture left the position, the position showed something **not whole** (null, empty, partial, stale, gone) in between, and the texture came back within 120 frames with the site and shaders unchanged. | The gap in frames and what stood in. |
| `old-generation-used` | The bound texture is `stale`. | Counted once per episode. |
| `stale-descriptor` | The slot names a texture id the renderer let go. | - |
| `complete-but-absent` | The texture that left the position is still whole and alive while the position shows null or a non-whole texture. | Reported when the absence ends, with its length. |
| `descriptor-churn` | 8 or more changes at one position within 60 frames that are not a cycle. | - |
| `remade` (per texture) | Made 3 or more times under the same id. | - |
| `refill-without-change` (per texture) | 3 or more refills of a whole texture with no page change in between: write notes or timers, not the ledger. | - |

| Legitimate | Rule |
|---|---|
| `lod` | Another texture with the same format and other dimensions. |
| `mip` | Same dimensions and format, other levels available (count or first level). |
| `material` | Another format at the position. Other shaders make another site, so those are never compared. |
| `animation (suspected)` | The new texture was already seen twice at the position in its last 8 changes (a cycle). |
| `not drawn` | The site was not drawn for more than 2 frames (occlusion, culling, another view). It is never a disappearance: only consecutive observations of a drawn site are compared. |
| `geometry remapped` | Same identity, other page generations. |
| `swap` | Another texture of the same description, once. Listed in the timeline but not counted as an anomaly: the tracker cannot tell a streaming swap from a material change. A cycle turns it into an animation, repetition into churn. |
| (render pass) | Part of the site identity, so a texture used in two passes is two sites, never a change. |

Known limits, stated:
* The first return of a two-texture animation through a non-whole texture counts as a
  disappearance until the cycle has been seen twice.
* A change of draw order among draws of the same geometry shifts occurrences, so it appears as
  swaps on those sites.

## 6. Report format

`mattrack.txt` contains:
1. Counters.
2. Anomalies and legitimate changes by kind, with the late-texture and disappearance latencies
   (median, P95, max).
3. Machine-readable, tab-separated lines. Each kind has a `#kind` header line naming its fields,
   and the first field of each line is the kind:

| Kind | Fields |
|---|---|
| `anomaly` | kind, frame, t_ms, site, pos, tex, other, dur_ms, frames, cause |
| `legit` | kind, frame, t_ms, site, pos, tex, other, frames |
| `texanomaly` | kind, tex, cause |
| `site` | site, geom, pass, shaders, kind, occurrence, first/last frame, first_ms, draws, positions, anomalies, and what each position shows now. Sites with anomalies first, then the most drawn; 2,000 at most. |
| `tex` | Every texture bound or sampled: state, title range, in_place, made / whole / published / first-bound times, bound and sampled frame counts, fills, invalidations, remakes, unexplained refills, backing (number/generation) and its changes, waits. |
| `deep` (deep mode) | frame, t_ms, ordinal, occurrence, site, geom, pass, shaders, kind, geom_gen, shader keys, and per bound texture: pos@slot:tex:state:desc:fills:inval:backing. |
| `sampledwatch` (deep + level 3, level 2) | frame, slot, tex, hits, shader container id. |

Other details:
* Times are in ms on texpath's clock, so they join texpath's per-texture times.
* Timelines keep the last 65,536 events. Counters count everything.
* Past 262,144 sites, the least recently drawn half is dropped and counted.

## 7. Modes and costs

Nothing below has been measured in a run. These are estimates from the code.

| Mode | Per draw | Per present | Other |
|---|---|---|---|
| **Off** (default) | One `OnceLock<bool>` load at each of 4 hooks (`mattrack_call`, `mattrack_slots`, `op_of`, `mattrack_op`) | One load | None. The `FLAT_PAST` buffer grows by 256 KiB + 16 bytes (host-visible, always, like the page-usage bitmaps before it) |
| **Light** | Copy of the call's slot reads; footprint learning (a linear search over at most 512 entries per read); one `slot_index` + `slot_img` + `images` lookup per footprint image entry; the ledger lock once per *new* page per present; one hash entry for the occurrence; a `Draw` pushed | One mutex for the whole frame's draws; classification at a few hash operations per bound texture; the report every 120 presents (O(sites + textures), written to disk) | Parallel list recording stays on: each worker captures its ops (a few vectors per op, `mattrack::capture`) and the renderer resolves them in list order at the merge, after the Execute's slots are written (what the submission reads). The resolve runs on the renderer thread, so its cost is not spread over the workers. A light run is a diagnostic run, not a measurement run. Estimate: 1-3 µs per draw on the renderer thread, so 10-30 ms per frame at 10k draws. Not measured. |
| **Deep** (target) | Light, plus `deep_match` per draw and one formatted line per matching draw | Light | Lines bounded at 65,536 |
| **Level 3, `XUMA_MATTRACK_SPV=1`** | GPU: per texel read, `waveIsFirstLane` (+ `waveReadLaneFirst` for a lane-varying index) and one `atomicOr` per wave and distinct index, on the host-visible `FLAT_PAST` buffer (PCIe atomics, as `BOXON_PAGE_USAGE` does) | Host: a 256 KiB scan and clear of the bitmap | **Re-bake**. Expected heavy in texture-bound passes (an atomic per wave per sample instruction). For diagnostic runs only; never measure frame time with it |
| **Level 3, `=2`** | Level 1, plus a load of the watch word per marking lane, and on a hit an atomic add and a store | Watch read and re-armed | Re-bake (another translation key) |

There are no per-pixel atomics by default and no readbacks by default. Level 3 reads host-visible
memory the GPU writes with atomics, which is not a copy and not a synchronisation. There is no
global synchronisation and no extra permanent copy.

## 8. SPIR-V instrumentation (level 3) and the interface any lowering keeps

Built, in vkshader. This is the separate commit; it changes the translator, so it re-bakes even
with the switch off.
* `Lower::handle` records, for every heap handle it makes, the heap index and whether it varies
  between lanes (`handle_index`). Root views and constant descriptors have no heap index and are
  not marked.
* `image_with_sampler` calls `mark_sampled(h, guard)` after taking the handle of a texel read: ops
  60-66 and 73. Not 72 (size query) and not 81 (LOD query); UAVs are not marked.
* `mark_sampled`:
  1. Runs only in the reading lanes (a real branch on the guard).
  2. The first active lane, plus any lane whose index differs from the first lane's, does
     `atomicOr` of the index's bit at `MATTRACK_SAMPLED_AT + 4 * (index / 32)` of the buffer at
     heap slot `USER_MEMORY_BASE + FLAT_PAST`. Indices at or past the raw twins (2^21) are left
     out.
  3. At level 2, a hit on the watched index (`MATTRACK_WATCH_AT`) adds 1 to the hit count and
     stores the shader's container id.
* `translation_fingerprint` includes `mattrack_spv()`.
* vkback `flatviews.rs` defines the same layout (`SAMPLED_WATCH_AT`, `SAMPLED_AT`,
  `SAMPLED_BYTES`) and initialises the watch to none. The translator commit adds the test that the
  two sides agree.

**The interface the future direct SPIR-V lowering (architecture C) must keep** (shader.rs
`MATTRACK_*`, the one definition):
1. Every texel read through a descriptor taken from the resource heap marks the host heap index
   that descriptor was read at: one bit at `MATTRACK_SAMPLED_AT`, in the past-the-window buffer.
   * The index is the host's (after pass B's view-table resolution), as `createHandleFromHeap` /
     the descriptor-heap index gets it.
   * Size and LOD queries are not marked, nor UAV accesses.
2. Marking happens only in the lanes that read, at most one atomic per distinct index per wave,
   and never for an index at or past `VKBACK_RAW_VIEWS`.
3. At level 2, the watch protocol: word 0 is the watched index (`u32::MAX` for none); on a hit,
   add 1 to word 1 and store the shader's container id in word 2. Word 3 is reserved.
4. The switch is in the translation key.

In SPIR-V with `SPV_EXT_descriptor_heap`, or with the current per-type bindings, the natural place
is the instruction that forms the image handle from the heap index (`OpAccessChain` into the
binding array, or the heap-untyped load). The guard is the structured branch the lowering already
emits.

### 8.1 Mips used (designed, not built)
* Per sampled index in deep mode, `CalculateLevelOfDetail` (DXIL op 81) or, in SPIR-V,
  `OpImageQueryLod` with the sample's coordinates.
* Write the minimum LOD per watched slot (`atomicMin` on a fixed-point word in the watch header).
* This costs one more query per sample in watched shaders, so level 2 only, with another
  translation key.

## 9. Tests (title-independent)

* `umem/tests/mattrack.rs` runs through the real ledger and the real derived registry. A texture
  copy is registered over its pages as vkback's owner does, and the owner's `derived_reach` is
  reproduced: invalidations become `Put::Invalidated`.
  * `late_texture`: refused fills while drawn; the page arrives and invalidates the copy registered
    over the hole; the fill is whole, so a late texture with "3 refused" as its cause.
  * `remap_under_a_used_texture`: a remap under a drawn texture gives one `old-generation-used`,
    and a refill from the new page (`backing_changes` = 1).
  * `stale_descriptor`.
  * `disappear_reappear_and_complete_but_absent`: null for three frames while the texture stays
    whole.
  * `complete_in_memory_but_absent_from_rendering`: a whole texture is replaced by a not-yet-filled
    one with a higher LOD.
  * `legitimate_changes_are_not_anomalies`: LOD, material, animation, not drawn, render targets.
* `umem/tests/mattrack_hooks.rs` goes through the production entry points: texpath's hooks,
  `mattrack::frame`, `summary`. The report file is written, and its `anomaly`, `tex` and `deep`
  lines are read back.
* `umem` unit tests: parsing of the modes, the classifier rules, deep targeting.
* `vkback` unit tests:
  * footprints learned once name the slots of later tables;
  * slot reads fall in the closest table;
  * geometry identity follows pages, not addresses (moved, recycled, reallocated);
  * hash stability.
* vkshader `waterfall_tests.rs` (`mattrack_*`, the Vulkan test host of
  [shader-harness.md](shader-harness.md), RX 7800 XT): the level-3 translation on the GPU.
  * Texel reads with per-lane indices (if/else arms, per-lane offsets, a waterfall narrowed by
    `v_cmpx`) mark exactly heap indices 0 and 1.
  * Buffer loads mark nothing.
  * Level 2's watch on slot 1 counts hits and keeps the container id; on an unread slot it
    counts none.
  * The first version emitted the marks in the middle of the image instruction's lowering. It
    broke the bitcode ("forward reference outside a phi"), and these cases found it. Marks are now
    emitted after the instruction.
* Not done:
  * a GPU test that records real draws through `VulkanBackend::draw_call` (it needs translated
    pipelines in the rig);
  * any game run.

## 10. Open questions and requests

1. **Done (lead, 2026-12-05).** The parallel list recorder is hooked (`execworker.rs` captures, `execpar.rs` resolves at the merge): the light mode no longer turns parallel recording off.
2. **To the ledger's owner.** Commit regions in the ledger (memory-derived.md request 3). Until
   then, geometry in the title's virtual allocations is identified by address. The run line counts
   how often.
3. **To the PE side (boxon-gpu-vk).** A per-draw "table footprint" message once per pipeline
   (the used table entries, with resource kinds) would replace the learned footprint and tell
   image positions from buffers without guessing. The PE side has it (`t.used`). This changes the
   event format.
4. **To the translator's owner.** Level 3's commit re-bakes, so it should go with the next grouped
   translator change. Its shader-harness cases are in `waterfall_tests.rs` (`mattrack_*`, on the
   Vulkan test host). They cover per-lane indices from if/else arms, per-lane offsets and a
   waterfall narrowed by `v_cmpx` (guarded lanes); buffer loads left unmarked; and the level-2
   watch.
5. Is the occurrence ordinal good enough for instancing in the title's main passes? The first run
   will tell, from the swap rate on sites with occurrence > 0.
6. Contribution: the lead chose (a), written as a proposal (section 3.1); not built.

## 11. Texture presence per present (`XUMA_TEXPRESENCE=1`, 2026-12-09)

A light companion, built for the periodic blackout the lead saw at the boat (every few seconds
every mesh texture black for a fraction of a second). Code: vkback `mattrack/texpresence.rs`. It
needs neither `XUMA_TEXPATH` nor `XUMA_MATTRACK` (it shares their slot causes, `slot_why`). No
run has used it yet.

* **What it counts.** The slot reads the PE side sends with each graphics call (draw, indexed
  draw, mesh dispatch, an indirect execute under a graphics pipeline), each host index once per
  present at its first read, after the call's slot writes. Each texture read is classed from the
  title's words (view table) and the renderer's state: `ok` (a filled copy, or an image not from
  title memory), `null` (the title's null view), `unfilled` (not filled yet, partly filled, an
  older fill), `remade` (let go and not made again, made again in the last two presents, or a
  slot naming a copy that is gone), `stale` (a view-table entry forgotten or of another
  generation, past the table, or words that are no view where the slot showed an image),
  `dropped` (nulled by a supersede, level replacement, in-place drop, source gone, or Live's
  `stale_words`), `other` (retry owed, refused for good, no write recorded, a buffer view where
  the words name a texture).
* **Events per present** (relaxed atomics, any thread): null descriptors written, evictions (and
  those of the reserve), reclaims at the limit and their GPU waits, copies made again, images
  retired (and kept for slots still showing them), slots nulled by kind, retry and index slots,
  fills (deferred, partial), view-table entries, forgets and refusals, view heap rebuilds, slot
  updates and blocks, slot updates skipped (no staging) or lost (no command buffer), descriptor
  writes past the buffer, pipeline cache saves.
* **Lines in err.log.** Every 60 presents `texpresence: presents A-B: ...` (the window's sums,
  the worst present, the events). On a spike, at once, `texpresence SPIKE present N t=<unix>
  run <s>: ...`: non-`ok` reads above 4 times their median over the last 120 presents and at
  least 64 above it, or `ok` reads below a quarter of their median (when that is at least 256);
  the present's classes, the events of this present and the one before, and the first 16
  offending reads (`[slot index, res, tex, class: cause; made / let go / filled N presents and
  ms ago]`).
* **Limits.** It sees what the CPU knows when the call is recorded: a blackout with every read
  `ok` and no event points past the CPU state (the slot update on the GPU, the descriptor buffer
  binding, the samplers, the shaders). Slots reached only through a dynamic heap index (bindless)
  are not in the calls' reads. With `VKB_LIST_THREADS` above 1, an indirect execute is classed
  by the renderer's bound pipeline, not the list's. Cost when off: one `OnceLock` load per hook.
