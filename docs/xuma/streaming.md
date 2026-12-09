# Texture streaming: the lifecycle redesign (2026-12-09, branch `xuma/streaming`)

Design note, written before the implementation; it changes with the code. Owner of the texture
lifecycle: this branch. Owner of the slot store, rows and naming: pass B v2 (`pass-b.md`). The
contract between the two is CONTRACTS.md C11.

## 1. The measure (vk309, latency trace with sub-labels)

234.7 s of run; 390 frames of 150 ms or more hold 111.4 s. In those frames the renderer thread
handles events for 96.6 s. Per placed texture, on the renderer thread, at the slot read that
first names it:

| Label | Time in slow frames | Calls | Each |
|---|---|---|---|
| `be: supersede: destroy_object` | 21.7 s | 34,205 | 633 us |
| `tex: watch: page guards armed (publish)` | 20.1 s | 162,883 | 123 us |
| `tex: watch: derived copy registered (umem)` | 7.5 s | 162,883 | 46 us |
| `live: slot reads: serial path` (own) | 6.6 s | 320,501 | |
| `live: ev gone (destroy)` | 3.7 s | 9,746 | 376 us |
| `tex: detile runs (cached by shape)` | 2.5 s | 119,311 | 21 us |
| `be: placed: hold_lower` | 1.3 s | 123,167 | 10 us |
| `img: vkCreateImage + memory` | 1.6 s | 86,702 | 18 us |
| `replay: texture provider` | 0.35 s | 163,042 | 2 us |
| `fill: umem pieces (locate)` | 0.07 s | 119,311 | 0.6 us |
| `wait: fill ring full` | 0.01 s | 16 | |

* The title places about 780 textures a second there and 300 a second are superseded; 76,342
  of the 86,541 first fills are put off to the refresh (`defer_first_fill`), and that path
  watches the texture twice (162,883 watches for 86,702 images).
* **What the time is not:** creating the image (18 us), describing the texture (2 us), resolving
  its memory (0.6 us), recording its fill (the fills are a GPU detile, batched in the setup job
  and taped already), the disk, the GPU.
* **What it is:** three pieces of per-texture bookkeeping, each paid alone and at once: arming
  the page guards (one call into the guard layer, its locks and protections, per texture, twice),
  registering with the ledger's derived registry (two lock rounds per texture, twice), and
  destroying a superseded texture synchronously (whole-map scans and a guard call each).

So the first-order redesign is not "the same work on another thread". Almost none of this
work needs to exist per texture. A worker (section 6) is kept for what is left once the
bookkeeping is batched, and its protocol is fixed here so that the lifecycle is built for it.

## 2. Why each step exists, and what becomes of it

| Step today (renderer thread, per texture, at the slot read) | Why it exists | Becomes |
|---|---|---|
| second provider lookup in `supersede_placed` | only for `tiled_bytes` | **removed**: the range is the texture record's |
| `watch_texture` at the deferral and again at the fill | two callers of one first fill | **once**: at integration |
| `texw.publish()` per texture (guards armed at once) | a store must be either in the fill or behind the guard (audit P1-5a) | **one arm per batch, before the batch's fills are submitted**: the fill reads when the GPU executes it, so the guard has to be up before the submission, not before the recording (section 5) |
| `derived_register` per texture (`advance` + `register`: two rounds of registry and ledger locks) | the copy's page snapshot at the renderer's position | **one lock round per batch** (`umem::derived::register_many`) |
| neighbourhood scan under the head rule, on the critical path | to end textures whose memory the title reused | **replaced** by the ledger's facts (section 4) |
| slots nulled synchronously by five copies of one loop (supersede, level change, stale drop, source gone, eviction) | a slot must not show a texture that ended | **one release call into the slot side** (C11), in stream order |
| `destroy_object` synchronously: `attach_cache` key scan, `twin_slots.retain`, `texback` scans, `targets_at.retain`, a guard call | physical end of the image | **logical end at once (O(1)), physical end batched** behind the submission that may still read it; the scans replaced by indexes |
| image creation inline | the slot's descriptor needs the view | stays inline (18 us); position-independent, so it is also what a worker may do ahead (section 6) |
| fill prepared inline or put off, by a time budget | bound the renderer's time per present | **every first fill is ordered by the drain ahead of the lists of the Execute that first names the texture**; no budget on first fills, because their cost per texture is now the recording only |

## 3. The model

`vkback/src/texstream.rs` owns the lifecycle of every texture filled from title memory
(placed or object). One record per texture id:

* **identity**: its key (placed: address and description words; object: the title's resource),
  its title range `[address, address + tiled_bytes)`;
* **incarnation** `n`: bumped at every logical end; anything prepared for incarnation `n` is
  discarded when it meets `n + 1`;
* **state**:

  | State | Meaning | Readiness told to the slot side |
  |---|---|---|
  | `Noticed(P)` | a record named it at stream position `P`; its image exists, nothing is registered or filled | not ready |
  | `Ordered` | integrated by a drain: registered in the ledger at the renderer's position, guards in the batch's arm, first fill in the setup job ahead of the lists | ready: image, epoch, incarnation |
  | `Owed` | a write or a page change was reported over its bytes (C8.4); the refill is ordered before its next use | ready (same image; the refill precedes the consumer on the queue) |
  | `Ended(P)` | logically ended at stream position `P` | invalid at `P` |
  | (retired) | its image is in the retire queue behind a submission serial | gone |

* **The drain.** Once per Execute, after its slot reads and before its lists (and at presents):
  every `Noticed` texture is integrated in one pass: pieces resolved against the ledger at the
  renderer's position, **one** registry lock round for all registrations, fills appended to the
  setup job, **one** guard arm, then the states turn `Ordered`. The same pass ends the textures
  the ledger says ended (section 4) and hands their images to the retire queue.
* **Hold.** A slot is written with a texture's view only when the texture's first fill is in
  the setup job that precedes the slot's first consumer on the queue (it always is: the drain
  runs between the slot reads and the lists). A texture is never shown without contents;
  under STRICT a submission whose slots show a `Noticed` texture is a rule-32 error.
* **Physical destruction** is by serial, as today (`retired`), but an ended texture costs O(1)
  at its end: its record is marked, its registrations and guard requests go with the drain's
  batch, its image goes to the retire queue. No scan over other textures.

## 4. Replacement (guarantee 1)

Today a placed texture ends when another is placed with its start within 4 KiB (`heads_meet`,
a port of the address rule of the inherited renderer). That rule is neither correct nor needed:
* it misses overlaps past the head, knows nothing of aliases (two addresses of one physical
  page), and ends textures that are still valid (neighbours);
* its slot side (`superseded`, stale words) exists only to undo its own ping-pong.

What the architecture knows instead, and uses:

* **A placement ends nothing.** Two descriptions over the same bytes, wholly or partly, at one
  address or through two views of the same physical pages, are two derived copies of the same
  bytes: both stay correct, because every reported write reaches every copy made from the
  bytes it covers, by byte range and through every view of the page (C8.3, the registry's
  `by_number` index). On the console the two views read the same memory; here too.
* **Identity changes end or refill, at their stream position.** The ledger's transitions
  (remap, unmap, free: `umem::derived`, applied when the renderer's position reaches them)
  invalidate the registration: a copy whose address shows other pages owes a refill; a copy
  whose pages are gone ends (`srclife.rs`, unchanged).
* **A copy ends when its bytes are rewritten under another placement, never by a placement
  alone.** The title's memory reuse inside a pool is not a ledger event; what shows it is a
  *content* fact the registry already holds: a write reported over a copy's bytes (C8.2) while
  another description is placed over those bytes (overlap by byte range through the page's
  identity, so partial overlaps and aliases count the same). Such a copy is behind its bytes
  and contested: refilling it would show the new texture's bytes through the old description.
  It ends at the report's stream position with `Await` (C11): its slots read null, and a list
  that reads its record again makes it again, filled from the bytes there then (the existing
  rule of superseded slots, which is what keeps an end from ever being a wrong picture).
  * Not contested and behind: refilled (C8.4), as today (more levels streamed into the same
    texture).
  * Contested and not behind: both stay (two views of the same bytes).
  * Nobody names it and it is behind: ends, contested or not (any later use needs a whole fill).
* **Why not "an unnamed copy ends" alone.** A record the title abandons keeps its words in the
  heap until the slot is written again, so a dead texture can stay named for long; naming is not
  liveness. Hence the content rule above.
* **Decided on numbers.** `texstream.rs` counts, in every run, what the head rule ends (same
  start or elsewhere in the head; shown by a slot; behind a write; GPU-written), which ended keys
  are made again and how soon (ends the title did not mean), and on a sample of placements the
  overlapped textures the head rule leaves. The rule above replaces the head rule
  (`XUMA_TEXSTREAM=2`) once that census confirms the cases; after step 1 the head rule costs
  little, so this step is about correctness, not time.
* **GPU-written placed textures** (targets, unordered) keep C9.3: one authority per byte. Their
  replacement stays the current rule in this branch (they are not streamed); the byte-range
  form of it belongs with pass A's aliasing of GPU-written images by physical page.
* **Order.** Logical invalidation happens when the renderer's position reaches the transition
  or the reported write (queue order, C9); the slot side releases the slots at that position
  (C11); the image is destroyed behind the last submission that could read it (C4), in batches.

Staging: step 1 keeps the head rule and only makes it cheap; step 3 replaces it behind a
switch, with tests for partial overlap, alias and generation change, then the game A/B.

## 5. Coherence by construction (guarantee 2)

* A texture copy is registered and guarded **for its whole life**, whatever filled it. There is
  no "final" state: a texture DirectStorage completed is `Ordered` like any other, and a later
  write of its bytes, by the CPU (guards), by an exact writer (DirectStorage, kernel reads, our
  own writes) or by our GPU work (reported at its queue position), turns it `Owed`, refilled
  before its next use.
* **The guard invariant, restated for batches.** For every fill F of copy T: the guards over
  T's pages are armed before F's submission is handed to the queue. A store before the arm is
  in what F reads (F executes after it); a store after the arm faults and is reported. The
  arm of a batch therefore sits in `take_setup`, ahead of the setup job's submission, and
  nowhere else on the fill path. Guard releases ride the same call (a guard held a little
  longer reports a write nobody is registered for: no effect).
* **DirectStorage as a trigger, through the ledger.** A texture named before its bytes arrive
  is filled with what is there (partial fill) and is `Owed` again by the write report of each
  request that lands in its range: the completion is the fill's trigger, with no timer. The
  retries by timer stay only for refusals that are not page or write events.
* **STRICT** keeps `derived_check_stale_uses` and the VRAM/RAM samples as verification only.

## 6. Asynchronous preparation (guarantee 3)

The protocol, fixed now; what is given to the worker is decided by measurement (after step 2
the candidates are the first-of-a-kind costs: a new description's layout, 1.3 ms, and a new
shape's detile table; image creation is 18 us).

* **A job is position-independent by construction.** It receives `(id, incarnation, key,
  description)` and returns `(image, memory requirements, layout, run tables)`. It reads no
  title memory, resolves no address, registers nothing. So no generation can go wrong in it:
  a page that changes or is unmapped during preparation changes nothing the job holds.
* **Everything that depends on the position happens at integration**, on the renderer thread,
  at its stream position, in the drain: pieces resolved, registration under the ledger's lock,
  guard arm, fill recorded into the setup job. That is one authority, used at one place.
* **Generations.** The drain integrates a result only if the record's incarnation is still the
  job's. Otherwise the result is retired unshown. A texture prepared for incarnation `n` is
  never shown for `n + 1`.
* **Lifetimes.** Ending a texture never waits for its job: it bumps the incarnation. The
  worker's images reach destruction only through the retire queue, on the renderer thread.
* **Order.** A consumer that needs a texture whose job is not back waits for that job (a
  join on one texture), then integrates it: the prepared work is a head start, never a
  semantic change. Waits are counted and labelled (`tex: wait: preparation not back`).
* **Notice point.** The worker's head start comes from noticing earlier than the slot read: the
  title's own placed-view creation in the live stream. Added only with the worker.

## 7. The interface with the slot side (guarantee 4; CONTRACTS.md C11)

One place decides readiness (texstream); one place writes, nulls and holds slots and rows, and
owns naming (the slot side: today `slotwrite.rs` and `img_slots`, with pass B v2 the rows).

* **Slot side asks:** `tex_view(id) -> TexView`:
  `Ready { image, epoch, incarnation }` | `NotReady` | `Ended { at }`.
  * `Ready`: the row or slot may show the image; the pair `(image, epoch)` is what a row keeps
    to know its descriptors are still the texture's (B v2's `Row::image`, `Row::epoch`).
  * `NotReady`: no descriptor is written from it (B v2 route `NotBuilt`: the row is built by
    the CPU path, which makes the texture: `tex_make`); never a null shown for a texture that
    exists.
  * `Ended`: null, and the record is one to read again or to wait for, as the release said.
* **Texture side tells, in stream order:** `slots_release(id, how)` when a texture ends or
  its image changes, with `how`:
  * `Reread`: the title's record is still right, the image is not (level change, stale drop,
    source back, eviction): the slot side nulls and reads the records again at the next Execute;
  * `Await`: the record itself is dead (the texture ended): null until the title writes it.

  The call is made at the renderer's stream position, before the texture side retires the
  image; the slot side applies it in its own queue order (slot scopes, C9.4; with rows: `Reset`
  or `Generation` and the sweep). The texture side never touches `slot_img`, `img_slots`, the
  store or a row.
* **Slot side tells:** naming (`named(id)`: a slot or row shows it), read by the budget and by
  section 4's rule. The texture side never infers naming.
* **Lifetime.** An image released is retired by the texture side behind `hold_serial()`, and
  not before the slot side reports that no slot shows it (`shown` count zero: today
  `kept_shown`, with rows the row's slot count).

## 8. Steps, switches, tests

| Step | Content | Switch (off until the game A/B) |
|---|---|---|
| 1 | No second provider lookup; `destroy_object` without whole-map scans; one registry lock round per registration | none: same results, less work |
| 2 | Watch once; one guard arm per batch at `take_setup`; `register_many`; first fills by the drain (no time budget on them) | `XUMA_TEXSTREAM=1` |
| 3 | `texstream` records, incarnations, `tex_view` / `slots_release` (C11); replacement by the ledger (section 4) | `XUMA_TEXSTREAM=2` |
| 4 | The preparation worker and the early notice, if step 2's trace still shows first-of-a-kind hitches | `XUMA_TEXSTREAM=3` |

Tests (vkback `tests/memory_contracts.rs` rig and unit tests; production entry points):
* a store between a texture's notice and its batch's submission is in the fill; one after the
  arm is reported and refilled (guard invariant of section 5);
* a write after a texture was filled from a completed request reaches it (no final state);
* two descriptions over the same bytes, partly overlapping, and through an alias of the page:
  both right after a write through either (section 4);
* an unnamed copy behind its bytes ends; a named one is refilled; a page change ends or refills
  at its stream position, not before;
* a texture ended while a job holds its incarnation is never shown; a destruction during
  preparation frees the job's image through the retire queue (section 6);
* a slot never shows a `Noticed` texture at a submission (rule 32).

A/B recipe for the main agent (same save, defaults, latency trace on):
`XUMA_TEXSTREAM=0` against `=1` (then `=2`), reading the frames of 150 ms or more, the labels of
section 1, the 4-5 s hitch at gameplay, the picture (console | A | B), then one STRICT run.

## 9. State (2026-12-09 evening): steps 1 and 2 built and tested, no game run yet

* **Step 1 (no switch).**
  * `destroy_object`: the attachment-view index (`attach_of`) answered only for images that had
    attachment views; for every other image, so for every texture copy, the fallback scanned
    every key of `attach_cache`. An image without an entry has no such view: the scan is gone.
    `texback_gone` scans its maps only for a texture an unordered slot showed (`TexBack::shown`);
    `twin_slots` only for a depth texture.
  * `supersede_placed` takes the size from the provider's answer of the fill just made.
  * `umem::derived::register_at`: the position and the registrations in one round of the locks.
* **Step 2 (`XUMA_TEXSTREAM=1`, `vkback/src/texstream.rs`).** Notice at the slot write
  (`stream_notice`), drain at the head of `refresh_dirty` (`stream_drain`: one `register_at`
  for the batch, each texture forced into the refresh that follows), a copy watched again over
  the same memory asks for no guard, the one arm in `take_setup` (`stream_arm`), rule 32 at
  `submit` (`stream_check_submit`).
  * Found by the tests: the refresh takes a never-filled texture first only if a slot *names* it,
    and the slot write names an object's texture only once it is filled (`evictable`). An
    object's texture made again at a slot write after an eviction, with its first fill put off,
    therefore waited unfilled behind its own slot. With the per-texture path this needs the
    refresh budget to be exceeded at that moment; with the drain it was every such texture. The
    drain forces its textures' first fills, named or not.
* **C11.** `vkback/src/slotrelease.rs`: `slots_release(id, Reread | Await | Later, heap, keep)`
  with today's slot path as its body, called by the superseded placed texture, the image
  replaced for more levels, the copy dropped with its pages and the copy let go with its source.
  `slot_addr` is defined there with the plain body; pass B v2's replaces it at the merge.
* **Census.** Printed every 300 presents (`texture stream census:`), section 4.
* **Tests** (`tests/memory_contracts.rs`, on the GPU): the three `stream_*` tests of section 8's
  first, second and last lines; the whole of vkback's and umem's tests pass with the default,
  and `memory_contracts`, `direct_contracts`, `live_contracts` with `XUMA_TEXSTREAM=1` in the
  environment.
* **Not done:** the game A/B; step 3 (records and incarnations, the replacement rule); step 4.

## 10. The budget under the stream (vk312, 2026-12-09)

vk312 (STRICT, pass B v2's expansion on) aborted on an allocation past the limit. Its log says
which: `an arena block past the limit for an RT heap block: 16384 KB ...; its blocks hold
207 MB free, the largest range 14976 KB`. Not the reclaimer's pace: its shape.
* 34,092 texture copies (4.8 GB) lie in 44 blocks with 217 MB free in ranges of at most 5 MB.
  A 16 MiB piece needs a contiguous window of idle copies (`evict_window`); none exists, because
  copies some slot names are interleaved with the idle ones in every block; and no block is made
  of idle pieces only, so none can go back to the device (`evict_for(.., device)`).
* The arena's classes are a preference (`Arena::fit`): copies spill into every block.
* What the lifecycle gives the budget that it does not use yet: **a texture copy can always be
  made again** from title memory (it is derived). So a block can always be emptied: its idle
  copies evicted, its named copies released with `Reread` (C11) and made again elsewhere at the
  next Execute. Done at a present, after the frame's last lists, no draw reads the nulls: the
  next Execute reads the records again before its lists.
* **Design (next step on this branch):**
  1. texture copies only in blocks of their own class, small copies (128 KiB or less) in blocks
     of their own (larp-audit.md "Placed textures": their churn leaves the large ranges whole);
  2. the present's reserve keeps one empty block per device heap by *evacuating* the copy block
     with the fewest named bytes (idle evicted, named released with `Reread`), bounded per
     present;
  3. at the limit the reclaimer then always has a block to give; an allocation past the limit
     stays the rule-32 error it is, and no longer happens while copies exist.

### Built (2026-12-09 night; tested on the GPU, no game run yet)

* `residency.rs` `evacuate(kind, min_idle, at_limit)`: the block whose every piece is a movable
  texture copy, with the fewest bytes slots show, is emptied: idle copies evicted, shown ones
  released (`slots_release`, `Reread`) and evicted.
  * **At presents** (`keep_reserve`, when the device search finds no block of idle copies
    alone): a block at least half idle, at most one every 30 presents. After the frame's last
    lists nothing reads the released slots before the next Execute reads their records again.
  * **At the limit** (`reclaim`, when no window of idle copies and no idle block exists): any
    such block, before the allocation would pass the limit. The slots it releases stay null
    until the retries that follow an Execute's slot reads; a submission made before them is the
    rule-32 error `budget: slots released by an evacuation at the limit read null in this
    submission` (`evacuated_check_submit`).
* The arena's classes stay a preference: with evacuation a wall is an optimisation (fewer copies
  to make again per evacuation), to decide on a run's `blocks of copies evacuated` counts.
* A cascade seen in the test at the limit: the block freed for an allocation of device memory
  (an image's own memory, a block of another class) leaves less room than a block, so the
  copies released need a second evacuation while they are made again, during the retries; its
  slots are read again only at the next Execute (the error above). Candidates if a run shows
  it: the live loop repeats its retries while an evacuation released slots; or the reclaimer
  evacuates for what the released copies need as well.
* Default path too (`fill.rs` `defer_first_fill`): a first fill put off is forced in the next
  refresh, named or not (section 9's finding).
* Test: `a_block_of_copies_is_evacuated_before_an_allocation_passes_the_limit` (both paths:
  at the limit, and at presents; no overrun, the textures read right).

## 11. The first A/B (vk313 `XUMA_TEXSTREAM=0`, vk314 `=1`; against vk309)

| | vk309 | vk313 (step 1) | vk314 (steps 1 and 2) |
|---|---|---|---|
| seconds in frames of 150 ms or more | 111.4 | 75.5 | 75.0 |
| `be: supersede: destroy_object` | 21.66 s | 1.12 s | 0.92 s |
| guards armed | 20.06 s, 162,883 calls | 6.66 s | 2.84 s, 663 calls |
| derived registration | 7.47 s | 3.56 s | 0.78 s (drain) + 0.06 s |

* Step 1 gave the 36 s. Step 2 moved 7 s of labels and not the slow frames: in vk314 the
  title's own thread is the wall for 70 of the 75 s, so the renderer is no longer what those
  frames wait for. No `noticed and not drained` error; both runs reached the boat.
* The guard arm is 663 calls of 4.3 ms: the cost is per block protected, not per call
  (`live_guard`); what is left of it is the guard layer's own work for about 780 new textures
  a second.
* **The census** (vk314): 177,483 placed textures made; the head rule ended 66,481, of them
  65,441 at the same start with another length, 1,040 starting elsewhere in the head; 568 were
  shown by a slot, 56,745 were behind a reported write. 15,276 ended keys were made again (21
  within a present, 2,767 within 60, 12,488 later). On 2,773 sampled placements, 22,821
  overlapped textures stayed (8 each).
  * 85 % of what the rule ends is already behind a reported write: the content rule of section
    4 ends the same textures from a fact instead of an address.
  * Under 1 % were shown by a slot: the rule almost never takes a texture from a slot.
  * About 8 overlapped textures stay per placement: the head rule leaves most overlaps alone;
    they are the copies that pile up between evictions (section 10).
  * 23 % of the ended keys come back, most of them later than 60 presents: the title streaming
    a texture out and in again at its old place, not a ping-pong (21 within a present).
