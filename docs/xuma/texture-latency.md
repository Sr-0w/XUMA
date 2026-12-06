# Texture latency at scene changes: the path, its instrument, its waits (2026-12-05)

Validation criterion of M4 and pass C (PLAN.md): after a scene change textures take abnormally long
to appear or to reach their detail. This file says what a texture goes through between the title's
streaming request and its first use on the GPU, how each stage is timed (`XUMA_TEXPATH=1`), what each
stage should cost by design, and which waits on the path depend on a timer, a frame count or a budget
instead of on the thing they wait for. No measurement of a game run is in this file yet: the
instrument was built and unit-tested offline; the numbers come with the first run that sets the switch.

## 1. The path

| # | Stage | Where | Real dependency |
|---|---|---|---|
| 1 | The title enqueues DirectStorage requests for the texture's bytes | boxon-hle `dstorage.rs` `enqueue_request` | the title |
| 2 | A worker starts the request, reads, decompresses, writes the destination | `dstorage.rs` `work` / `execute` | a free worker, the file, M3's order between overlapping requests |
| 3 | The title's pages are shown at the texture's addresses | xmem -> `umem::ledger` (`Shown` transitions) | the title's map calls |
| 4 | The Vulkan image is made, or an existing one is invalidated | vkback `make_image` (at creation, at a slot naming a placed texture, or lazily when there is room), `derived_reach` | the event that names the texture; room in the texture budget |
| 5 | Conversion or transfer: the fill from title memory (detile on the GPU into an arena image), refills | vkback `fill.rs` `upload`, `refresh.rs` `refresh_dirty` | the bytes being in the pages (2, 3); the fill ring; the refresh budget |
| 6 | A descriptor slot shows the image | vkback `slotwrite.rs` `slot_set` | the title writing the slot; the slot read at an Execute |
| 7 | First effective GPU use | the first submission made after 5 and 6, and its completion | the title's Execute, the GPU |

An image bound in place over its pages (linear textures, `make_linear_in_place`) has no stage 5: the
pages are the image.

## 2. The instrument (`XUMA_TEXPATH=1`, `umem/src/texpath.rs`)

Off by default; each hook costs one load of a `OnceLock<bool>` then. When on: one mutex, a few hash
lookups per event, and the ledger's lock once per fill.

**Keying across layers.** The renderer names a texture by id and knows its title range: the range of
its derived registration (`umem::derived`, stage M4). DirectStorage names bytes by title address or by
the title's physical page numbers; the ledger names pages by number and address. The instrument keeps
*times of events* per 64 KiB page, by page number and by address (first request enqueued and started,
last request done; last time the ledger showed it), never which page is where. When the renderer
records a fill, the pages under the texture's range are asked of the ledger (the one authority, C0)
and their event times are read and consumed. No page fact is mirrored; the page-time tables are
bounded (2^20 entries, dropped wholesale past that).

**Hooks.**

| Time | Hook | Site |
|---|---|---|
| `ds_enqueued`, `ds_started`, `ds_done` | `texpath::ds_done(enqueued, started, dest, bytes)` | `dstorage.rs` `work`, after `execute` (the request's note keeps its enqueue instant when the switch is on) |
| `pages` | `texpath::page_shown(addr)` | `umem::derived` when it drains a `Shown` transition (the stream's one consumer) |
| `made` | `texpath::made(id)` | `make_image` |
| the range, `in_place` | `texpath::range(id, addr, len, in_place)` | `derived_copy`, in-place binding |
| `fill_first`, `fill_full`, fills, partial fills | `texpath::filled(id, partial)` | `upload`, `refresh_dirty` (GPU and CPU fills) |
| refusals, budget waits, unnamed waits, full fill ring, retries by timer alone, invalidations | `texpath::put(id, Put::..)` | the branch of `upload` / `refresh_dirty` / `derived_reach` that takes each |
| `published` | `texpath::published(id)` | `slot_set` |
| `use_submitted`, `use_done` | `texpath::submitted(serial)`, `completed(serial)` | `bump_serial`, `retire` |
| `gone` | `texpath::gone(id)` | `destroy_object`, a failed `make_image` |

Stage 7 is an approximation, said here once: the first submission made after the texture was both
published and whole may sample it; whether a draw of that submission really does is not tracked
(that would need per-draw descriptor reads).

**Latencies reported** (median, P95, max over textures; and over DirectStorage requests):
1. ds queue: enqueued -> started;
2. ds read: started -> done;
3. data -> pages shown: ds done -> last page shown (0 when the pages were shown first);
4. **data ready -> all contents filled**: from the later of (last request done, last page shown,
   image made) to the first fill of all of its memory: the renderer's share, where timers, budgets
   and refusals act;
5. image made -> first fill recorded;
6. **shown without all contents**: published -> all contents filled (the visible symptom: a slot
   shows an image that is empty, partial or stale);
7. all contents and published -> first submission completed;
8. the whole path.

**Scene changes.** A burst of 48 new textures within one second opens a scene change (the textures
of that second join it); it stays open while bursts keep coming within 2 s. Per scene change: its
textures, how long until 50 %, 95 % and all of them reached a completed submission with all contents,
the eight latencies over its textures, and its waits by kind.

**Output.** Every 120 presents the run log gets
`texture path (XUMA_TEXPATH): N textures (+new), S scene changes, R DS requests; whole path median/P95/max; slowest stage "..." median/P95/max`
and the full report is rewritten to `XUMA_TEXPATH_FILE` (default `texpath.txt` in the working
directory, which is the run's folder under `run.sh`): DirectStorage latencies, stages over all
textures, waits by kind, each scene change, then one line per texture with all its times and counts.

## 3. What each stage should cost by design, and the waits that are not dependencies

"Tick" below is a present (`VulkanBackend::frame_no`): at 30 fps, 33 ms; in a loading scene, whatever
a frame takes then.

| Stage | By design | Waits on a timer, frame count or budget (file:what) | Verdict |
|---|---|---|---|
| 1-2 DS | queue: until a worker is free; read: I/O + decompression | `dstorage.rs` `page_list`: polls every 1 ms up to **1.5 s** for a page list "not filled in yet"; `write_physical` retries with sleeps 2..128 ms, 12 times (**~1.5 s**) | Polling in place of the ledger: both wait for the title's pages to be known or mapped, which is a ledger transition. To replace by a wait on the page's `Shown` (M3 lease owner) |
| 2 -> 5 notice | the renderer learns the bytes are there | write notes ride the event stream at the head of the next batch that ends with a queue call (`boxon-gpu-vk vklive.rs`); guard "rest" **3 ms** (`watch.rs`, `BOXON_GUARD_REST`) | One batch of latency by design; the rest is a timer |
| 4 image made | at the event that names it | lazy creation when "no room": `room_for_textures` answer cached **100 ms**, target bytes cached **1 s** (`residency.rs:82,105`); speculative placed images paced per present (`index_placed_over_budget`, `paced_slots`) | Cached answers and a per-present pace: a texture named at a scene change can wait for the cache to expire or for its turn. Suspect |
| 5 first fill | once, when the bytes are in the pages | speculative first fills are deferred when the per-present refresh budget is spent (`upload`: `refresh_over_budget`); a refused fill (memory not there) is retried by `backoff`: after 1, 2, 4 ... **64 presents** (`backoff.rs` `MAX_WAIT`: 2 s at 30 fps, more in a slow scene) | The backoff waits a number of presents for pages to arrive. With M4 the copy is registered over its (partly missing) pages, so the page that arrives invalidates it and the try comes at the next present. The timer stays as a fallback only for memory the ledger does not know (memory-derived.md, request 3) |
| 5 partial fill | zeros for the missing part, completed when the pages arrive | `PARTIAL_EVERY` = **30 presents** between two reads of a partly mapped texture "while no write is reported"; `partial_unchanged` skips a read when no more of it is mapped | Same defect and same replacement: the registration over holes. The 30-present read is then redundant for ledger pages |
| 5 refill | when its memory was written or its pages changed | the refresh budget: **4 ms** of recording and **64 MiB** per present (`VKB_REFRESH_MS`, `VKB_REFRESH_MB`, `texwatch::refresh_limits`); what is left stays dirty for the next present; forced fills (a copy reads it, a GPU-written texture) ignore it | A budget that throttles fills: at a scene change with hundreds of textures to (re)fill it sets a floor of (bytes / 64 MiB) presents. Prime suspect for "detail arrives late"; to be judged on the instrument's `budget_waits` and stage 4 |
| 5 refill | | dirty textures no slot names are deferred until a slot names them or a copy reads them (`deferred`, `wake_deferred`) | A real dependency (use). Not a defect |
| 5 refill | | the fill ring is full (`Prepared::Busy`): this one and the rest wait for the next refresh | A real dependency (GPU progress) if the ring's size is right; `ring_waits` tells |
| 5 invalidation | one refill when the pages under a copy change | M4: every `Shown` under a registered copy invalidates it; a texture streamed in over several Executes is refilled whole each time a page arrives (as it was with the PE side's "a page mapped is a write" notes, which still come too) | An invalidation that refills more than needed: the refill should read the pages that changed. To fix with dirty state per subresource or per page range (study 4.6); not done here |
| 6 descriptor | at the slot write | slots left null for a cause that can pass are retried by the same `backoff` (1..64 presents) (`slotwrite::Exit::Retry`, `take_retry_slots`); slots "refused for want of texture room" wait for room | The retry timer again; the dependency is the image being made (room) or the memory being there |
| 4/5 churn | none | a copy whose source's first page has been unmapped **6 s** goes (`srclife.rs` `GONE_MS`); unnamed textures idle **4 frames and 5 s** are let go (`residency.rs:151`) | Time-based eviction: after a scene change the textures of the previous scene go by the clock, and the ones needed again are made and filled again. The dependency is the budget (M5) and the pages' generation (M4) |

## 4. Fix made in this stage

* A copy whose fill was refused (memory not there) stays registered over its pages
  (`fill.rs`, `refresh.rs`: `derived_copy` in the `NotNow` branches). A page shown there invalidates
  it, which marks it dirty; `TexWatch::take_dirty` brings its retry to the next present instead of the
  backoff's 1..64. Partial fills were registered already (M4). Test:
  `vkback/tests/memory_contracts.rs` `a_refused_fill_follows_the_arrival_of_its_page`.
* Not changed without a measurement: the refresh budget, the pacing of speculative images, the
  eviction clocks. Nothing is preloaded, delayed or refreshed systematically.

## 5. What a run should show

Run with `XUMA_TEXPATH=1` and read `texpath.txt`:
* stage 4 ("data ready -> all contents filled") large with `budget_waits` high: the refresh budget is
  the floor; the fix is to order fills by what is shown and to size the budget on the GPU's real
  progress, not a constant per present;
* stage 4 large with `refused` and `timer_retries` high and `pages_unknown` > 0: the texture's memory
  is not in the ledger (commit regions), the timers still act: request 3 of memory-derived.md;
* stage 6 ("shown without all contents") large: descriptors are published before contents; compare
  with stage 1-3 to see whether the bytes were late (the title's streaming) or the fill was;
* stages 1-2 large: DirectStorage (workers, the 1.5 s polls above);
* many `invalidated` per texture with as many fills: the whole-texture refill per arriving page.

## 6. Black textures: the paths found in the code (2026-12-06)

A black texture is the latency problem at its limit: a slot shows an image whose contents never
came. Found by reading the code; **none is confirmed by a run yet**. "Instrument" says what
`texpath.txt` shows for it (section "Alive, shown by a slot and never whole", by cause; the per-texture
columns).

| # | Path | Lasts | Instrument |
|---|---|---|---|
| 1 | **An object texture dropped by the renderer is never made again.** `drop_stale_texture` (in-place images whose pages changed, since pass C; copies standing in for one, M4) ended in `destroy_object`. The live loop makes an object once, at its creation event (`Live::known`), so nothing made it again: its slots read null from then on. The water's linear maps are such textures. | for ever | `gone_why` 4 ("dropped as their pages changed") and "made again" in the "Images gone" line. **Fixed here**: the image goes, the texture stays one to make (`lazy`), as when let go idle |
| 2 | **Images in place dropped and declined in a loop** (M4 only). The registry invalidated the objects over a page when the page was shown at another address; the title aliases pages every frame (queue-ordered page-mapping copies). In-place images were dropped (6,536 in vk149), then declined as "pending", made as copies, dropped again. With path 1, every one that was an object texture stayed black. | every frame | `invalidated` per texture, `gone_why` 4. **Fixed here**: objects follow their own addresses, and a page mapped again at the same address is no change (memory-derived.md 1) |
| 3 | **Starvation in the refresh.** The dirty set comes in id order and the per-present budget (4 ms, 64 MiB) cuts the list; the rest is put back. Textures written every frame take the budget every present, and the ones behind them (higher ids: the newest textures) wait for as long as that lasts. More refills (M4: 46,124 in vk149) mean more starvation. | as long as the load lasts | `budget_waits` high with `fill_full` empty; cause "put off by the refresh budget, never filled". **Fixed here**: never-filled textures first, then a turn that goes on where the last refresh stopped (`texwatch::refresh_order`) |
| 4 | A refused first fill (memory not there) whose retry does not come: the texture left the write watch (`refresh_dirty` finds it without a key or without an image and removes its watch; `upload` returned without a key for a cause that is not `NotNow`). Nothing brings it back. | for ever | cause "left the write watch without a fill" (`unwatched`), added here |
| 5 | A shape the GPU fill does not take (`Prepared::Never`: detile runs refused by the layout, runs past 4 GiB, no detile pass): cleared, never filled, a note in the log. | for ever | cause "no fill can be made for its shape" (`never`), added here |
| 6 | A partial fill never completed: zeros for the pages not mapped; completed when a write or a page is reported, else every 30 presents (`PARTIAL_EVERY`), skipped while no more of it is mapped. For memory the ledger does not know, a page that arrives without a write report waits for the timer; if the texture is unnamed meanwhile it is deferred. | until its pages are reported | cause "partial fill never completed"; `pages_unknown` tells whether the ledger knew its pages |
| 7 | Contents taken before the DirectStorage bytes landed, and no refill: the fill read the pages, the request ended later, and the write note did not mark the texture (not watched any more: `gpu_wrote` removed it; or the note named an address where the page was not shown yet and the later map was not reported). | for ever | section "Alive with contents taken before the last DirectStorage request over their pages ended" (`late_bytes`), added here |
| 8 | A slot left null whose retry is dropped: `retry_dropped` ("slot to write again is no longer readable title memory", "names a destroyed resource"). | for ever | not in the instrument (slots are not textures); the notes are counted in the run log |
| 9 | Evictions: `let_go_idle` (unnamed 4 frames and 1.5-5 s over the budget line) and `free_gone` (source unmapped 6 s) keep the texture in `lazy`; it is made and filled again when a slot names it. Black only for the time of that fill, unless path 3 or 4 follows. | one fill | `gone_why` 2 and 3 and "made again" |
| 10 | An image in place over pages not written yet shows what the pages hold; the bytes are visible when they land. | until the bytes land | `late_bytes` on an in-place texture (no fill is owed) |

What vk150's report (made before these additions) can tell: paths 3 and 6 (budget waits, partial
fills, refusals and timer retries per texture, never whole), and how many invalidations each texture
took. Not paths 1, 4, 5, 7 and 9: the columns `never`, `unwatched`, `late_bytes`, `gone_why` and the
"black now" section come with this change.

Not fixed here, by design of this stage: paths 4-8. Each needs its measurement first; none is to be
fixed by a preload, a delay or a systematic refresh. For path 4 the fix is that a texture whose fill
is owed never leaves the watch; for 6 and 7 that the copy follows its pages' generation and the
request's completion (ledger and lease, M3), not a write note by address.

## 7. vk151: what the three anomalies are (2026-12-06)

From the report's per-texture lines (`vk151-texpath.txt`) and the code.

| Anomaly in the report | What the lines say | What it is |
|---|---|---|
| 487 "no fill attempted" | all placed, all with no title range (`len` 0), no refusal, no "never" | textures with no contents in title memory to fill from (`Source::None`): render targets, depth, multisampled, and the swizzle modes we do not read. The first three owe no fill (the instrument now leaves GPU-written textures out and names the reason for the others); a non-GPU-written texture in a mode we cannot read is a real, permanent black, counted by reason from now on. **Not confirmed which**: the run predates the `gpu_written` and `no_source` columns |
| 263 "partial fill never completed" | `pages_unknown` is most of each texture's pages; fills are repeated partial fills; thousands of budget waits each | mostly the title's own partial streaming (it has not mapped the larger levels: deliberate, not stale). The defect beside it: each of these was put off by the refresh budget thousands of times (41.8 M deferrals in the run): a fill owed because pages arrived waited behind the budget |
| 61 (672 mid-run) "contents taken before the last DirectStorage request ended" | many with 0 invalidations; several per 64 KiB page | two things. The instrument matched by page, so a neighbour's request counted (now by bytes). And the real gap: a byte-exact write marked GPU-written textures only (`TexWatch::written_exact`); an ordinary copy was refilled only if a guard over its block was armed when the write came. **Content had no owner** (C8) |
| 6,235 "dropped as their pages changed, 0 made again" | all placed, all in place, 1 KiB typical, 6,225 never made again at their address, all shown by a slot | "made again" counted by id, and a placed texture made again has a new id (now counted by address). The real gap: their slots were handed to `superseded`, which waits for the title to write the slot again; the title's descriptor had not changed, so the slot read null from then on. **A dropped object had no way back** (life cycle) |

The common gap: identity had an authority (the ledger, M1-M4); content and life cycle had none
(ARCHITECTURE.md 9, CONTRACTS.md C8).

## 8. What was changed for it

* `umem::derived`: `wrote` / `wrote_pages` (content, by bytes, through every view of the page, at
  the stream position); `Cause::{Mapping, Content}`; a content version per object.
* `dstorage.rs`: a request reports its bytes at the write (address or page list).
* vkback: `derived_reach` marks a copy told of a write for a fill, forced when a slot shows it or
  the GPU writes it; exact homes are copied again. `TexWatch::written_bytes`: the event stream's
  exact notes reach ordinary textures too, by bytes. `drop_stale_texture`: slots go to `retry_slots`
  (read again from title memory at the next Execute); object textures stay in `lazy`.
* Not done: descriptor republication has no synthetic test (it needs a descriptor heap and placed
  views in the rig); GPU writes by the title's shaders into title memory are not reported; the
  STRICT check of C8.4; refills by written range.

## 9. vk152 (C8 merged): what the three classes are (2026-12-06)

From `texpath.txt` and `mattrack.txt` of the run, read against the code. Nothing here was checked by a
further run.

| Class in the report | What the lines say | Conclusion |
|---|---|---|
| 393 "no address (null placed view) and not in host.bin" | all placed, address 0, none GPU-written | the title's **null placed views**: descriptors with a description and no memory. A null view reads zeros by definition (on the console too): black by the title's design, no fill owed. The instrument now counts them apart and leaves them out of "black now" |
| 516 "contents taken before the last DirectStorage request ended" | every one of them had its bytes land in the **last second** before the report; up to 16 per 64 KiB page; several with no request of their own | not a loss: fills in flight at the moment of the report, plus neighbours counted because a page-list request is matched by page. What the run does measure: 1,529 copies showed older bytes for a median 88 ms, P95 1.8 s, max 2.2 s before the fill that read them. The report now prints how long before it those bytes landed |
| 6,126 in-place images dropped, 12 made again | all made within one instant (54.85 s), all dropped within one instant (70.3 s), all 1 KiB, 200 pages packed with 64 of them each, one address range | one block of small linear textures that the title made together and whose memory changed together. **Not determined** whether the title unmapped that memory (then nothing is owed) or remapped it (then they are owed again and the slot re-read fails). The instrument now tells the two apart (`gone_why` 5: the address shows nothing any more) |

The material tracker's anomalies (complete-but-absent 2,815, late 2,491, disappear-reappear 483)
concern **five textures**, mostly one (`0x80000000000000d8`: a copy, filled once, alive, never
dropped, not a null view, no late bytes): its slot reads null for 1 to 3 frames at many draw sites
while the texture is whole. None of them is in the three classes above: they are descriptor timing
(a slot written after the draw that reads it), not texture memory.

## 10. vk153: the water, the stale uses, and a fill that reads zeros (2026-12-06)

**GPU-written textures (the water's simulation state).** vk153's lines: 785 GPU-written textures
with title memory, none invalidated by a mapping change, 434 filled a second time 0.7 to 2.8 s after
they were made (the streamed warm start: also so before M4), and **five screen-sized ones filled
again from title memory 10,070 times each** (every frame; never shown by a slot). 8.0 M writes were
reported in the run. Those refills come from C8's reports of the renderer's *own* GPU writes into
title memory (buffer copies, labels, read-backs, write-backs; 60ac35de): a GPU-written copy told of
one was filled from title memory, which holds at best what a write-back put there, over the GPU's
newer state. Fixed (C8.7): the GPU copy is the authority for GPU-written content; a write by the
renderer's own GPU work is told apart (`Cause::GpuContent`) and leaves a GPU-written copy as it is;
a write by the title's side (DirectStorage, the kernel) still fills it, as before M4. Test:
`a_gpu_written_copy_keeps_its_state_until_the_title_writes_its_memory`.
This does **not** explain the water's loss in vk149-vk152, which predate those reports.

**The 16 stale uses** ("a texture copy used while behind a reported write"): partly filled textures
(`partial true`, `still dirty false`). A partly filled texture waits in the retry queue for its
next read (30 presents); told of a write, its forced fill was taken out of the dirty set and put
off to the next present by `TexWatch::take_dirty` ("at most one try a present"), and drawn with
the older bytes meanwhile. Fixed: a forced fill does not wait behind a retry.

**OPEN, and the likeliest common cause of the water's loss and of black textures since M4.** A
copy filled by the first submission after its page is mapped reads **zeros** through the title
window: all of the texture for an ordinary copy, a varying part (896 to 1,376 of 4,096 words) for a
GPU-written one. Reproduced in `memory_contracts.rs` (`an_ordinary_copy_filled_right_after_the_map_
holds_its_page`, `a_gpu_written_copy_starts_from_its_title_memory`, both ignored as open). With a
present and one more Execute between the map and the fill, the same textures read the page's bytes.
Reading: the sparse bind of a newly mapped address is sent without an order against the submission
that reads it (umem binds: a pure bind of an unmapped address "takes effect at once", the form of
T4 set aside as stricter than the console). Before M4 a fill after a remap came at least a batch
later and inside the refresh budget, so the bind had landed. M4 and C8 fill at once when a page
arrives (invalidation over a hole, forced for GPU-written copies and for copies a slot shows): the
fill can now run before the bind, and what it reads is zeros: black or partly black textures, and
a wave simulation warm-started from partly zero state. **Not proven in a game run.** The fix
belongs to umem's bind sequencing (M2): a submission waits for every bind queued before it, pure
binds included; nothing in the renderer should delay the fill instead.

## 11. A texture made before its pages arrive (2026-12-06, corrects the reading of section 10)

The "fill right after a map reads zeros" of section 10 is **not** the bind order (the lead waited
for every queued bind in the reproducer: the ordinary copy still read 4,096 zero words). It was the
renderer, in two parts:
* **Ordinary copy, fixed.** Made before its page: the first fill is refused and the texture waits
  in the retry queue (`backoff`). The page shown invalidates it and marks it dirty; `take_dirty`
  then moved it back to the retry queue ("at most one try a present"), out of the dirty set, and
  `used_now` (a copy about to read it) looked only at the dirty and deferred sets: the copy was read
  empty until the next present. Now a fill owed by a page change or a reported write (C8.4, for
  identity as for content) is remembered until it is made (`derived_fill_owed`), and made before the
  first use: at `used_now` for the source of a copy, at `slot_set` for a descriptor (ahead of that
  Execute's lists), whatever queue the texture waits in. The stale-use check covers these too.
  Test: `an_ordinary_copy_filled_right_after_the_map_holds_its_page` (was all zeros).
* **GPU-written copy, open.** Its fill is forced at the first Execute after the map and reads back
  partly zero, a different part each run (896 to 1,728 of 4,096 words); a later fill of the same
  copy (an exact write) is whole. Not the binds (waited for: same result). Not the order between the
  pending clear of a never-filled image and its fill: a barrier now follows those clears (two
  transfer writes of one image in one command buffer had none), and the result is the same.
  Reproducer: `a_gpu_written_copy_starts_from_its_title_memory` (ignored, open). If it is the
  renderer's, it is the warm start of the wave simulation read partly as zeros.

## 12. The open GPU-written case: what the code says (read only, 2026-12-06)

Nothing below was run. The four suspected races, against the code:

| Suspect | In the code | Verdict |
|---|---|---|
| Read-back not ordered after the fill; layouts | every image stays in `GENERAL` (no transition after its creation barrier); the read-back is one `cmd_copy_image_to_buffer` in `GENERAL` (`landing.rs` `read_back`), the same for every texture; a fill is bracketed by barriers (`record_detile`: before the dispatches, after them, after the byte copies) and the setup command buffer ends with `barrier_all` | not it: the ordinary copy takes the same path and reads whole |
| DCC or another compression on STORAGE images | images get `STORAGE` usage whenever the format allows it, GPU-written or not (`make_image`), and no layout transition exists that a driver could decompress at | cannot be told by reading; no difference between the failing and the passing texture |
| Fill split over command buffers or queues | live fills are queued (`setup_fills`) and recorded at `take_setup`: at the end of the setup command buffer, or in one taped command buffer of their own after it; both go in the same submission ahead of the lists, on the one queue | ordered |
| Staging reused before the copy completes | the ring piece is released at queue time for `serial + 1` (`release_temp`), and the fill is recorded by the next `take_setup`; in the reproducer that is the next submission | not in the reproducer; a setup job not taken by the very next submission would be a real hole (not checked further) |

What does separate the failing fill from every passing one, in the tests so far:

| Fill | Submission it is in | Result |
|---|---|---|
| GPU-written copy, forced at the first Execute after the map | the **first submission after the map**: the one whose `submit_wait` flushes the page's sparse bind | partly zero, varying |
| ordinary copy, made when the next list's copy names it | the submission after that | whole |
| GPU-written copy, after an exact write later | a later submission | whole |
| any copy, with a present and an Execute between the map and the fill | a later submission | whole |

So the bind is back as the suspect, in a narrower form than section 10's: not "the bind is not
ordered" (`submit_wait` flushes the binds and makes the submission wait for their timeline value),
but **the submission that flushes a bind and reads the newly bound page in the same go**. The
lead's probe (waiting for the binds before the first Execute) could not see it: `wait_binds` waits
for the batches already prepared, and this bind is only prepared at that first submission's own
flush; and the ordinary copy's zeros in that probe were the renderer's (section 11), not a read of
the page. memory-tests.md records that this driver applies a sparse bind's effect out of step with
its semaphores (T2). A partly bound page read by a fill gives exactly zeros for the part not bound
yet. To check when the machine is free, without changing the product: in the reproducer, make one
empty submission after the map and wait for the binds *after* it, then let the forced fill come
with the next one (for example by mapping the page before the texture is told of it); whole then
means the bind's effect lags its signal at the flushing submission.

## 13. Probe results (2026-12-06): section 12's bind reading is withdrawn

* **Not the binds.** `wait_binds` flushes what is queued (`bind_wait`) and waits for it on the CPU:
  with it before the first Execute, the GPU-written copy still reads back partly zero. Section 12's
  "the bind is only prepared at the first submission's flush" was wrong.
* **Not the pending clear.** With the clear of the never-filled image dropped when its fill is
  recorded, the result is the same (change not kept).
* **What the zeros are** (measured in the reproducer): the **image** holds them (a second read-back
  in another Execute returns the same words); title memory at the address is intact; they are
  **runs of 8 texels (32 bytes) at columns 8-15 and 56-63 of the rows**, about 120 to 216 runs of
  the 512 a 64x64 texture has, a different number each run. So the fill itself skips or zeroes
  whole runs: the detile pass copies run by run, one run per invocation. Not explained further:
  the run table read while it is still being written, the dispatch's group count, or the zero
  pieces of a partial fill are the places to look. An ordinary copy filled one submission later
  from the same page reads whole.

**vk154's 16 stale uses**: copies whose pages changed once (a mapping change) and that were then
never filled (`fills` 1, hundreds of retries by timer, thousands of budget waits): their refill
came due and was skipped because nothing more of their memory was mapped than at their last fill
(`partial_unchanged`), or refused because none was. The fill stayed "owed" and every later use was
reported. That is the title's streaming, not staleness (C8.6): such a copy now owes no fill until a
page arrives, which invalidates it again.

**vk154's GPU-written textures**: 788 with title memory, none invalidated, none dropped, none
partial or refused; 435 filled a second time shortly after they were made (as in vk153 and, by the
exact-write counters, before M4); none filled every frame any more (C8.7).

## 14. The partly zero first fill: found and fixed (2026-12-06)

Traced in the reproducer (which fills are queued, by whom, into which command buffer):
* A GPU-written texture made **before its pages arrive** is not refused its first fill: it gets a
  *partial fill* with nothing mapped, that is a fill of zeros (`gpu_fill_prepare`: a first fill with
  no memory there is a partial fill; an ordinary texture's is refused instead). In the live
  renderer a fill is queued (`setup_fills`) and recorded when the setup job is taken, at the next
  submission.
* The page arrives before that submission. M4/C8 owe the copy a fill at once (forced, for a
  GPU-written copy): a second fill of the same image is queued in the same setup job.
* `record_fill_phases` recorded every detile dispatch, then every `cmd_copy_buffer_to_image`, one
  after the other. The two copies into the one image had **no barrier between them**: two writes of
  one image that nothing ordered. The image kept blocks of the zero fill: runs of 8 texels, a
  different set each time (what sections 10-13 measured).
* With the image's first fill submitted one submission earlier, the result is whole (probe).

Fixed: in a setup job, a fill of an image already written by an earlier fill of the same job is
recorded behind a barrier. `a_gpu_written_copy_starts_from_its_title_memory` passes un-ignored
(4 of 4 runs; it failed 12 of 12 before), and the C8.7 test checks its warm start again.

In the game this is the streaming case and the wave simulation's warm start: a texture made, its
zero fill queued, its page (or the DirectStorage write: an exact write owes a GPU-written copy a
forced fill) arriving before the setup job is sent. Before M4 the second fill came at least a batch
later, inside the refresh budget, in another submission. **Not proven in a game run** that this is
the water's loss; it is the one defect found that corrupts GPU-written state since M4.
The same race exists for any two fills of one image in one setup job (an ordinary texture filled
at its creation and again by a forced fill before the job is sent): same fix.

## 15. vk156 (water back): the 16 stale uses (2026-12-06)

* **15 at one submission** (serial 73415, "still dirty true"): fifteen forced refills met a **full
  fill ring** at one Execute (the run's note "texture refills put off: the fill ring is full" went
  from 32 to 41 around it). A refill is prepared as one that may be put off (`Prepared::Busy`): it
  was, forced or not, and the copies were drawn behind the reported writes. Fixed: a forced refill
  (owed before this Execute's lists, C8.4) waits for room in the ring, as a first fill does; only a
  refill inside the budget is put off. No test on the production path: it needs 256 MiB of fills in
  flight.
* **1 early** (serial 1328, "still dirty false", one fill, one mapping change, 216 retries by timer
  afterwards): its owed fill was tried and did not happen for a cause that is not "memory not
  there" (that case owes nothing since b68dc762): the fill pass refused its shape, a buffer could
  not be made, or the provider gave no contents. Not determined which; then the report is right
  (the copy is behind and cannot be brought up to date). The error's text now says whether the fill
  is still forced and the texture's key state.
