# Null slots over whole textures: what vk165 and vk166 measured (2026-12-06)

Question: the Material Tracker (`XUMA_MATTRACK=1`) reported thousands of `late-texture` +
`complete-but-absent` pairs in vk165 and vk166, read as "a new draw site's texture position is
drawn null for seconds while its texture is whole" and as the cause of the black materials the
lead sees at scene changes. Which path leaves a slot null for 2 to 14 s?

Answer: **none that these two runs show.** The pairs are a measurement defect of the tracker, not
null slots over material textures. The black materials are not explained by this data. The
tracker is corrected on branch `xuma/null-slots` so that one run tells the paths apart
(section 4). Nothing in the slot path was changed: no cause was proven there.

No title code was read for this (no disassembly). Everything below is from the two runs' reports
and logs and from our own code.

## 1. What the reports hold

The `#anomaly` list of `mattrack.txt` is a ring of the last 65,536 events. The counters above it
count every event. The night log read the list as if it were the run.

| | vk165 | vk166 |
|---|---|---|
| late-texture, counted | 95,647 | 68,878 |
| late-texture, listed | 11,266 | 6,726 |
| listed, on compute dispatch sites | 11,265 | 6,681 (45 mesh) |
| listed, texture `0x80000000000000d8` at position `0x99` | 10,995 | 6,486 |
| distinct textures in the list | 3 | 6 |
| distinct sites behind `d8@0x99` | 426 | 414 |
| frames the list covers | 5717-6590 | 4827-5632 |

* The listed episodes are the end of the run (the boat scene), not the opening scenes where the
  materials are black.
* 96 % of them are **one position of one table**: position `0x99` (entry 153 of the table at root
  slot 0) of a family of compute shaders (130 shader sets, 414 dispatches a frame in vk166).
* On every one of those sites the position shows texture `d8` for **one frame**, then no texture
  id for 3 to 140 frames, then `d8` for one frame again, 16 times in the list (vk166; frames 4827,
  4875, 4920, 4970, 5002, 5143, 5155, 5169, 5235, 5327, 5332, 5352, 5485, 5504, 5569, 5632). The
  "4.9 s median, 14 s P90" is the spacing of those frames. Each return was counted as a late
  texture and a complete-but-absent on each of the 414 sites.
* `d8` is a 512 KiB placed texture made at 20.7 s, filled once, alive to the end. It is not a
  texture that streams in at a scene change.
* The tracker saw 552 textures bound by a draw in vk166 (493 in vk165) out of 144,364 known, and
  19,194 whole, published textures never bound. The textures it sees are the few hundred of the
  shared tables. Material textures are not named by a table position it follows: they are
  reached by a dynamic heap index, which only level 3 (`XUMA_MATTRACK_SPV=1`, a re-bake) sees.
  **The light mode cannot see a character's or the ground's material textures at all.**

## 2. The defect: "no texture id" was called "null"

`mt_slot` took what a slot shows from vkback's `slot_img`. `slot_set` fills `slot_img` only for
textures filled from title memory (`placed_keys` or `evictable`, slotwrite.rs). A slot that shows
a render target, a depth twin, a GPU-written or committed texture, the target a placed view
aliases, or a buffer view has 0 there. The tracker reported every such position as `null` once a
texture filled from title memory had been seen at the position (`Entry::image`), and counted the
next frame with such a texture as a late texture.

So a table entry where the title alternates between a texture from its memory and anything else
produces the pattern of section 1, with no null descriptor involved. Whether `0x99` holds another
image, a buffer view or a real null between two frames of `d8` is **not known** from vk165/vk166:
the reports do not say. The corrected tracker does.

## 3. The paths that do leave a slot null, and their size in vk166

How a slot the title writes reaches vkback:

1. A view made by a call (`Create*View`, `CopyDescriptors*`): `descriptor::mirror` sends its
   words at the call (`sent::SentSlots::send`).
2. A record the title copies into its heap as bytes: `descriptor::sync_heaps` before each
   submission asks the heap's write watch for the changed pages, compares every record on them
   with the one last seen (`copied::Copied`) and sends the new ones (`send_batch`). A slot that
   held a view and no longer does is sent once more, so that vkback nulls it.
3. A table entry a draw's shaders read: sent with the draw (`draw::State::reads`), a repeat within
   one list left out.
4. vkback writes loose slots at the Execute (`index_slots`) and table reads in list order
   (`live/slots.rs`; the slot cache skips a read whose words are unchanged), through
   `write_slot`, whose every exit is named (`slotwrite::Exit`).

| Path | What it would look like | vk166 |
|---|---|---|
| Renderer port 2 (title stores patched, changed pages looked at 16 a frame every 8 frames) | seconds, periodic | **not in use**: "not working, no store of the title's was patched" on all 490 frame lines; every changed page is looked at every frame (232-252 pages, 650-700 k records, 8-9 ms) |
| `BOXON_HEAP_SYNC=0` | never sent | on (default); 59 k slots sent holding a view and 16-17 k nulled per frame in the boat scene |
| `Exit::Retry` (resource or image not there yet; retried after 1, 2, 4 ... 64 presents) | up to 127 presents, 8-13 s at 10-15 fps | **70 slots in the whole run**, 15 written at a retry |
| Refused for room (`refused_slots`) | until room | 132 texture refusals in the run, "refused past both lines 0" |
| Image-creation pacing (256 images or 4 ms per present) | seconds at a scene change | removed (ad8c5ccb); 182,005 in vk165, on slots the light mode does not see |
| `hold_new` | until earlier batches ran (frames) | 65,074 holds, short |
| View below its image's first level | retry | 0 noted |
| Superseded placed texture, slot not written again by the title (`supersede_placed`: "null until a list reads it") | unbounded for a slot only a heap index names | 58,792 textures superseded; slots affected: **not counted** |
| Image replaced by one with more levels (`hold_lower`), other slots written again at the next Execute by the heap being written | one Execute; unbounded for a slot of another heap (audit A6) | 23,066 replaced; slots: not counted |

The seconds-long candidate the durations suggested (a periodic re-read) is ruled out: port 2's
fallback does not run. The retry backoff has the right length and 70 slots. The two unbounded
rows are real design gaps for slots that only a heap index names, with no count of slots yet:
the corrected tracker's `dropped, not written again` state counts them where a table reads the
slot, and level 3 is needed for the others.

Not a null slot, and a possible reading of "almost black": vk166's last texture line has
`stale texture-seconds: partial 211561 (564 now)` and 15,156 "texture title memory partly
unmapped (hole: zeros there, or the last fill kept)". A texture bound and filled with zeros where
its memory was not mapped is black with a slot that is right. That is contract C8's side
(content), not this document's; it is a lead, not a finding.

## 4. The correction (branch `xuma/null-slots`)

* **What a slot holds** (`umem::mattrack::Slot`, set by vkback `mt_slot` from the slot's own
  state): `texture`; `image not from title memory` (`shown`: the slot's descriptor shows an
  image); `buffer view` (`buffer_slots`, `non_null_slots`); and for a null descriptor the exit of
  its last write, kept per slot in `slot_why` while the tracker is on: the title's null view, not
  a descriptor, a buffer view without memory, held (`hold_new`), retry owed, refused, final,
  write refused, dropped (the image went under the slot: superseded, let go, replaced, remapped)
  and not written again, or no write recorded.
* **Classifier.** Only a null the renderer left counts as `null`. The title's own null is
  `title-null`, a buffer view `not-an-image`, another image `untracked`: none starts a late
  texture. A late texture after a null slot names the slot's cause, not the texture's fill waits
  ("the bytes came late" was said of slots, wrongly).
* **Report.**
  * `## Positions drawn without a texture id, by what the slot held`: one count per state, the
    renderer's nulls marked `[null slot]`.
  * `#late` lines: every late texture by (position, texture), with episodes, distinct sites, mean
    and longest duration, first and last frame and the states before. It counts all episodes,
    so the ring's tail can no longer stand for the run, and one position repeated on 414 sites
    shows as one line.
  * The header says how many late textures were the first at their (site, position), and the
    timeline says how many events it no longer lists.
* **Cost.** Off: one `OnceLock<bool>` load per slot write exit. On: one byte per slot index.
* **Tests.** umem `mattrack` (12 pass): the vk166 pattern (another image between two frames of a
  texture) gives no anomaly; the title's nulls and buffer views give none; a slot the renderer
  left null is late with its cause and counted by position and texture; a partial texture keeps
  its own cause. vkback `mattrack` (6 pass): every `Exit` of slotwrite.rs has a cause (the test
  reads the exits' reasons from the file's text, so a reworded reason fails there), a null slot's
  cause from its code. vkback lib 193 pass, `memory_contracts` 13 pass (GPU), unchanged.
* **Not tested:** `mt_slot` itself on the production slot path with a device. The tracker's
  switch is a process-wide `OnceLock`, so a Rig test of it needs a test binary of its own; the
  Rig harness lives in `memory_contracts.rs` and was not copied. Not run in the title.

## 5. The run that answers the question

`XUMA_TEXPATH=1 XUMA_MATTRACK=1`, non-STRICT, the reference save, through the opening scenes to
the boat (as vk166), on a build of this branch. No re-bake: the translator is untouched, the
pipeline cache is keyed to boxon.exe as usual. Read in `mattrack.txt`:

1. `## Positions drawn without a texture id`: the `[null slot]` lines. If they are near zero, no
   table position the tracker follows is drawn null by the renderer, and the black materials are
   not there.
2. `#late` for `0x99` / `0x80000000000000d8`: the `was` column says what the position held
   between two frames of `d8`. `image not from title memory` or a title state closes it as the
   title's own alternation. `dropped`, `held`, `retry` or `no write recorded` makes it a real
   slot bug, with its path named.
3. The run log's issue lines for the same windows: `slot left null for a cause that can pass`,
   `texture refused`, the superseded and replaced counts.

Then, for the materials themselves, level 3 (`XUMA_MATTRACK_SPV=1`, in the re-bake group already
planned): it marks the heap slots shaders sample, table or not, and its `showing no texture`
count is the one that can show a material slot null. With it, `deep:tex=<id>` on one black
material of the opening scenes.

## 6. Open

* What `0x99` holds between two frames of `d8` (section 5, point 2).
* Slots of a superseded or replaced texture that only a heap index names: no count, no bound on
  how long they stay null. The lasting answer is the one already written for `hold_new` in the
  night log: descriptors published at the stream position, written again from the title's record
  whenever the image under them changes, whichever heap they are in (audit A6).
* The classifier counts a position's first return as a disappearance and its later returns as
  late textures again. Kept as it was; the `episode N at this position` text and the `#late`
  lines make it visible.
* Partial fills as the cause of black materials (C8): not looked at here.
