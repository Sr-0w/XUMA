# Texture refill volume after the one write path (vk172 against vk174)

Date: 2026-12-06. Branch `xuma/cpu-access-sync`. The lead's directive: a coherence defect of
step 3, to be explained by a measured breakdown and fixed by making the notifications precise,
not by a budget or a delay. This file says what the two logs prove, what they cannot say, the
instrument that now gives the breakdown, and what was made precise already.
**The cause of the volume is not identified yet**: the logs do not carry it (section 2).

## 1. What the logs prove

Both runs are 20 minutes of the same scene. Counters are those of the renderer's line
(`refreshed N (M MB)`: refills recorded by `refresh_dirty`, first fills not included).

| | vk172 (before step 3) | vk174 (step 3 merged, and step 1b) |
|---|---|---|
| refills | 1,071,750 | 878,748 |
| bytes | 57.5 GB | 467 GB |
| per refill, whole run | 54 KB | 532 KB |
| per stats window of the last third of the run | 23 to 393 MB, 6 to 89 KB a refill | **1,910 to 1,941 MB in nearly every window**, 535 to 1,240 KB a refill |
| writes told by the registry | 9.63 M | 13.03 M, 2.99 M of them by guard block |
| copies filled again for changed pages | 66,609 | 67,886 |
| first fills retried | 62,804 | 77,145 |
| stores by guard block applied to GPU-written copies | (dropped: 380,347 on 447 textures) | 0 applied; 22,011 not applied on 5 textures |
| fills left out, the GPU copy being the authority | n/a | 7 |

1. **Fewer refills, about ten times larger.** The extra bytes are not more notifications of the
   same textures: they are large textures filled again that were not before.
2. **The extra volume is a constant per window, about 1.9 GB, whatever the window's presents**
   (57 presents: 1,910 MB; 60 presents: 1,914 to 1,941 MB), from about the 50th window to the end,
   with a few windows back at the old level (135 MB). It is not the refresh budget being used up
   (that is per present) and it does not follow the number of refills in the window (1,603 to
   3,654). Something refills the same large bytes at a steady rate in time, about 380 MB a second.
3. It starts where the scene starts (the same windows where the five textures of
   cpu-access-sync.md begin), not during loading: the first 25 windows are at 16 to 19 KB a
   refill, as in vk172.
4. **It is not the store-by-block path of GPU-written copies**: none was applied in vk174, and the
   ones not applied fill nothing.
5. It is not the changed-pages path (the same count as before) and not the retries of first
   fills (their bytes are not in this counter).

What that leaves, in the code of step 3, as candidates the logs cannot tell apart:
* **exact reports that tell more than was written**: step 3 made the guards' hooks around our
  own writers report to the registry directly, before the write and after it, and made kernel
  reads report the whole request; one request could be told two or three times at different
  stream positions, each telling a fill of every copy made from those bytes, and a copy with a
  GPU-written description that the GPU has not written since its fill is then filled ahead of the
  lists, outside any counter of vk174;
* **a write of our own GPU work into title memory told to a copy with a GPU-written description
  that is not ahead**: before step 3 such a copy ignored every write of that kind (C8.7 for all
  GPU-written textures); since step 3 only a copy that is ahead ignores it, and the others are
  filled, ahead of the lists;
* a copy that was the destination of a GPU copy stays watched since step 3 (P1-2) and is told
  again; before, it left the watch.

## 2. The breakdown asked for, and why it is not in these logs

The lead's four classes: (a) real content changes, (b) notifications caused by the 64 KiB guard
granularity, (c) writes to neighbours in the block, (d) redundant fills. vk172 and vk174 count
refills in one total; neither says why a texture was filled, which textures took the bytes, nor
whether a fill was owed or budgeted. No number for (a) to (d) can be read from them, and none is
given here.

## 3. The instrument (in the code, always on, no behaviour change)

`vkback/src/derived.rs`, printed with the derived lines of each stats window:

* `refills by cause (since the start)`: for each cause, refills and MB **owed ahead of the lists**
  and **inside the refresh budget**:
  * `pages changed` (identity);
  * `exact write, whole` and `exact write, part` (the writes of the batch hold every byte of the
    texture, or not: a fill for a part is a whole-texture fill, class d);
  * `guard report inside its bytes` (the reported range lies wholly in the texture: its own
    bytes, class a or d) and `guard report reaching outside` (a block shared with something
    else: classes b and c);
  * `our GPU wrote its title memory`;
  * `open to CPU stores` (cpu-access-sync.md);
  * `retry or first fill` (no report since the last fill);
  * and how many were recorded just before a GPU write of the copy.
* `N textures refilled, M of them once`, and the eight textures that took the most bytes:
  dimensions, format, flags, mips, title range, whether ahead, fills, MB, and its causes with
  counts. A texture filled thousands of times for one cause is the answer to point 2 above.

What it does not measure: whether the bytes of a fill differ from the copy's (class a against d
for one fill). That needs the source bytes hashed at each fill; a CPU read of title memory that
may be write-combined or GPU-only is not something to add to every fill. If the first run with
the instrument leaves that question open for the textures it names, a hash of those textures
only is the next instrument.

## 4. Made precise in this change

These are right whatever the instrument shows; each removes tellings that carry no new bytes.

* **One report per write, by the bytes written, at completion.** The guards' hooks
  (`kernel_will_write`, `title_memory_written`) report nothing any more; the writer does:
  DirectStorage once per request (`dstorage.rs` `work`), kernel reads once with the count read
  (`files.rs`: `ReadFile`'s count, `fread`'s elements), the home path of a kernel read once.
  Before: the notice before the write, the notice after it and the worker's own report were three
  reports of one request, and a kernel read reported its whole buffer.
* Tellings were already once per object per batch, by the object's own byte range, through each
  view once.

Not done, and why:
* **A fill of only the written bytes** (a partial exact write, a guard report inside the
  texture): the fill pass takes a texture's runs whole; clipping them to a range is the same
  change the exact merge of a partial write needs (one-write-path.md 4.2) and is the next step of
  this design once the instrument says which textures it matters for.
* **Skipping a fill whose source is unchanged**: see section 3.

## 5. One design with the synchronisation on CPU access

Both are the same object: what a report over a copy makes the renderer do. The rule, for every
cause: a copy is filled when title memory holds bytes it does not, once per change, for the bytes
that changed; a copy ahead of its title memory is never filled from it except by an exact title
write or a page change; a store is merged by bringing title memory up to date first
(cpu-access-sync.md). The instrument of section 3 counts every one of these paths, the
synchronisation's fills included (`open to CPU stores`).

## 6. Validation run and what to report from it

1. **Non-STRICT, the scene of vk172/vk174, at least to 200 s past the boat scene's start** (the
   regime of point 2 is established within a few windows of it), on this branch. From the log:
   * the `refills by cause` line and the eight `refilled most` lines at the last window: the
     breakdown (a) to (d) as far as section 3 gives it, and the textures behind the 1.9 GB a
     window if it is still there;
   * `refreshed N (M MB)` per window against vk172 and vk174 (section 1's table);
   * the rule-32 window lines and the store lines of cpu-access-sync.md;
   * frame time P50/P95/P99 per window and over the run (the live line, since 24802636) against
     vk172; windows under 5 fps;
   * with `XUMA_TEXPATH=1`: the DirectStorage and fill stages of `texpath.txt` during the scene
     cuts, against vk172's if it had the switch (otherwise against a vk172-build run with it).
2. The fix that the instrument points to, then the same run again, then STRICT.

## 7. Status of the branch (2026-12-06)

Built and tested with no game run in progress except where said: `cargo build --release -p boxon`
builds; vkback lib 192 passed, 3 ignored; `memory_contracts` 18 passed, 1 ignored (the instrument
asserted through the production refresh path; this run overlapped the first seconds of a game run
by mistake); boxon-gpu-vk watch tests 27 passed; boxon-hle `a_kernel_read_is_reported_when_its_
bytes_are_there` passed (the count read is what is reported). No game run was made with the
branch: the instrument's numbers, the cause of the volume and the cost of the synchronisation on
CPU access all wait for the run of section 6.

## 8. vk179: what the instrument found, and the two fixes (2026-12-06)

vk179 (the merged branch, 375 s of play): 72 GB refilled.

| Cause | Owed ahead of the lists | Inside the budget |
|---|---|---|
| our GPU wrote its title memory | 3,921 fills, 41.7 GB | 0 |
| guard report inside its bytes | 635, 1.7 GB | 15,990, 13.3 GB |
| retry or first fill | 85,452, 7.0 GB | 142, 0.1 GB |
| pages changed | 6,270, 4.5 GB | 5 |
| guard report reaching outside | 4,095, 0.15 GB | 266,869, 2.4 GB |
| exact write, part | 1,578, 0.5 GB | 0 |
| open to CPU stores | 4,558, 0.5 GB | 0 |
| exact write, whole | 6,777, 0.09 GB | |

**Cause 1: one texture is 40 GB of it.** `0x1e31fa3dd90`, 3840x2160 format 26, a render target
(flags 0x300001) at 0x435cf0000+0x1fe0000: 1,269 fills, all for "our GPU wrote its title memory".
It is a copy with a GPU-written description that is **not ahead**: the GPU has not written it
through its own object since its fill (a target bound, cleared or copied into makes a copy
ahead, and a copy ahead ignores these reports). So nothing renders to it, and something else
written by the title's lists lives in the same memory. Step 3 made two changes that meet here:
a copy that is not ahead is told of our GPU's writes into its memory (before, every GPU-written
texture ignored them), and a copy with a GPU-written description was filled **ahead of the next
lists whether or not anything shows it**. The second is the defect: C8.4 owes the fill before the
first work that uses the copy, and "one nothing names: when it is named".

Fix: the fill owed by a reported write is recorded ahead of the next lists only for a copy a slot
shows. For any other it stays owed and is made at the copy's next use: when a slot names it, when
a copy reads it (`used_now`), or just before the GPU writes it (`gpu_wrote` records an owed fill
first, whatever the copy's authority, so that the write lands over it in order). One fill then
stands for every write since the last use. Test:
`gpu_writes_into_the_memory_of_an_unused_gpu_written_copy_fill_it_once_at_its_next_use` (three GPU
writes into the memory of an unused target: no fill; then a list reads it: one fill, the last
bytes). Not run against the code before the fix; by reading, that code filled at each write.

**Which writer, and what if a slot shows the texture.** The log does not say which of our writers
it is, and whether a slot shows this target. Both are now in the `refilled most` lines: "a slot
shows it", and for copies told of GPU writes the count, the last range and the smallest and
largest length (a label is 4 or 8 bytes; a copy or a read-back its length). If the next run shows
this texture named and still filled at each write, the write is small against 32 MB and the
answer is a fill of the written range only (section 4, not built); bringing the copy up to date
from the GPU object the bytes came from costs the same blit as the fill from the title window
(that fill is already a GPU copy, not a trip through the CPU) and saves nothing by itself.

**Cause 2: the cost of slot reads at Execute** (the first 92 windows: vk172 53 s, vk174 122 s,
vk179 78 s). Two things in step 3 ran in the slot path:
* forced refills made from inside slot processing for copies told several times of one write
  (removed by the single report of section 4: 122 s to 78 s);
* `texback_slot`, called for **every** slot written (hundreds of thousands a frame), did a map
  insertion for each unordered texture view and a map removal for every other slot, to know which
  unordered copies a slot shows (the authority of copies without a read hook). Fix: one bit per
  slot (`SlotBits`); the map is touched only when a slot's state changes.
Whether the bit accounts for the remaining 25 s is for the run to say: the profile line "live:
slot_reads at Execute (index slots)" against vk172's.

The other large rows are not step 3's: "guard report inside its bytes" (13.3 GB budgeted) is
textures the title's CPU writes continuously (for instance a 1280x720 format 61 texture filled 809
times); they were refilled before step 3 too. They are whole-texture fills for stores that may be
partial: the partial fill of section 4 is what makes them proportional.

Results of the branch with these two fixes (no game run in progress): boxon builds; vkback lib 192
passed; `memory_contracts` 19 passed, 1 ignored.

Validation run: the scene of vk179 with `XUMA_TEXPATH=1`. Compare with vk172 and vk179: the
`refills by cause` line (the GPU-write row should fall to a few fills), the `refilled most` lines
(this texture: named or not, the writer's lengths), `refreshed N (M MB)` per window, the
slot-read profile line over the first 92 windows, windows under 5 fps, frame time P50/P95/P99.
