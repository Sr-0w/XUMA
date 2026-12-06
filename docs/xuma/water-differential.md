# The sea in the boat scene: runs with and without water compared (2026-12-06)

Scope: our run logs, the `XUMA_TEXPATH` per-texture tables and our code. No reverse engineering of
the title, no game run, no GPU test. Shader entry names come from the shader store's listing made
earlier (`shaderinfo.txt` of the run scratch folder), not from the title's code.

Result in one paragraph: **no counter and no periodic line in the existing logs differs before the
boat scene starts**, over 17 runs (7 with water, 10 without). The fill history of every GPU-written
texture is the same in a run with water (vk156) and one without (vk154). So what decides the water
is not a fill, a refusal, a forced refill, an eviction or a budget event that the logs count: it is
the *contents* of something, or an order the logs do not record. Two markers tell the outcome
within 45 s of the boat scene's start. The first-ranked cause left by the code is a write path that
is dropped without a count (H1); its instrument is on this branch. One existing switch
(`BOXON_PEEK`) cuts the problem in two in the same run (H2).

## 1. When the water is decided

* `F` below is the frame of the first bind of `CS_SurfaceWaveSimUpdate` (`d894b34b80070ea1`): about
  60 water compute programs (ocean FFT, shallow-water simulation, tessellation, underwater mask,
  water shading) are first bound in that same frame and a dozen more within 230 frames, in every
  run. F is 195 to 216 s after the
  game's first log line (frame 2,870 to 3,489): it is the cut to the boat scene (the dialogue on
  the boat), about 110 s after the first world frame (frame ~1,620, +84 s).
* The simulation's textures exist long before: the 765 GPU-written textures with title memory are
  made 20 to 30 s after the start (vk156: 740 of them between 20 and 30 s) and filled a second
  time about 2 s later by an exact title write. Between that and F, 165 s later, the tables show
  no fill of any of those, with or without water (the few later fills of GPU-written textures are
  on textures made at scene cuts, section 3).
* A run without water has none from the first screenshot of the boat scene (vk160 `s540`, F+27 s:
  the boat on dark ground under the title card; vk156 `s540`: green sea). The loss is not a decay
  during gameplay: it is there when the scene opens, or within its first seconds.

## 2. Evidence table

Water as recorded in `runs/2026-12-05-night.md`. "2nd read-back bind": the frame at which a second
pipeline made from `CS_BatchReadback` (`aff43dffcb37574e`; the store lists that program under three
grass batch effects, one of them the underwater one) is first bound, relative to F. "RT leases":
`hardware RT: ... leases N MiB in use` at the stats line nearest F+1,200 presents. "census": the
count of `census: first GPU copy into a texture filled from title memory` at the same line.

| run | water | F | 2nd read-back bind | RT leases MiB | census | GPU-written watched | exact refills | ring full | stale uses |
|---|---|---|---|---|---|---|---|---|---|
| vk134 | yes | 3213 | none | 50.6 | 18479 | 766 | 209477 | 32 | - |
| vk135 | yes | 3181 | F+8419 | 51.5 | 18215 | 765 | 209541 | 35 | - |
| vk142 | yes | 3133 | none | 50.2 | 18582 | 765 | 211696 | 35 | - |
| vk146 | yes | 2870 | none | 48.8 | 18023 | 764 | 210544 | 35 | - |
| vk147 | yes | 3152 | F+14922 | 49.8 | 18177 | 765 | 209558 | 35 | - |
| vk148 | yes | 3077 | none | 50.3 | 17980 | 764 | 211653 | 35 | - |
| vk156 | yes | 3118 | none | 53.1 | 18378 | 765 | 442 | 41 | 17 |
| vk141 | no | 3062 | F+413 | 29.1 | 17415 | 766 | 210854 | 35 | - |
| vk143 | no | 3112 | F+1426 | 31.2 | 17584 | 765 | 210627 | 35 | - |
| vk144 | no | 3054 | F+392 | 28.9 | 16929 | 765 | 214173 | 32 | - |
| vk149 | no | 3208 | F+1400 | 31.2 | 17496 | 764 | 210746 | 38 | - |
| vk150 | no | 3085 | F+380 | 29.5 | 16999 | 764 | 209571 | 35 | - |
| vk151 | no | 3138 | F+367 | 28.8 | (short run) | 765 | 209715 | 32 | - |
| vk153 | no | 2971 | F+242 | (no value) | 16784 | 765 | 6054 | 38 | 10761 |
| vk154 | no | 3104 | F+372 | 28.0 | 17382 | 764 | 435 | 29 | 95 |
| vk159 | no | 3489 | F+391 | 30.8 | 17310 | 764 | 439 | 5 | - |
| vk160 | no | 3091 | F+383 | 31.2 | 17214 | 766 | 435 | 0 | - |
| vk161 | no | 3141 | F+390 | 28.9 | 17196 | 765 | 439 | 0 | - |

("exact refills" counted marks before C8 and fills after it: the two populations are not
comparable; within each the value is the same with and without water.)

What the table says:

* **Marker M1, 18 of 18 runs.** Without water a second `CS_BatchReadback` pipeline is bound 242 to
  1,426 frames after F (11 of 11). With water there is none (5 of 7) or it comes 8,400 to 14,900
  frames later, in gameplay (2 of 7). It is an effect, not a cause (a grass batch drawn where the
  sea should cover the ground is the likely reading), but it gives the outcome from the log alone
  about 40 s into the boat scene:
  `grep 'first bind.*\(aff43dff\|d894b34b\)' err.log` and compare the `frame=` values.
* **Marker M2, 17 of 17 runs with a value.** RT leases in use at F+1,200: 48.8 to 53.1 MiB with
  water, 28.0 to 31.2 MiB without. Also an effect.
* The census count is higher with water (17,980 to 18,582 against 16,784 to 17,584): more GPU
  copies into textures, an effect of the sea being drawn.
* **Nothing else separates.** A search over every number of every stats line (cumulative values at
  F-60, F+60, F+300 and F+1,200 presents) and over every timestamped periodic line (sums, maxima
  and last values up to F, F+3 s, F+10 s and F+30 s) found no quantity whose values with water
  and without do not overlap, other than the three above, and none at or before F+60 except the
  device's VRAM budget figure in the two runs with water that print it (14,070 and 14,318 MB
  against 13,678 to 14,062 MB in seven runs without: a margin of 8 MB on two runs, not a finding;
  to look at again when more runs have the line). Time
  from start to F does not separate either (195.3 to 246.8 s with water, 194.8 to 215.6 s without).

## 3. What the per-texture tables say (vk156 with water; vk154, vk153 without)

`texpath.txt` (`XUMA_TEXPATH=1`) has one line per texture. For the GPU-written ones:

* 749 GPU-written textures with title memory are common to the three runs (same address and
  length). Their history is the same in vk156 and vk154 for all 749: pages shown before or after
  the image was made (428 before, 320 with no page event, 1 after), number of fills, partial fills,
  invalidations. vk153 differs on five screen-sized targets only: the every-frame refills that C8.7
  removed.
* None of them was let go while idle or dropped as its pages changed: 765 (764) are alive at the
  end of the run; the 20 to 24 that went were destroyed by the title.
* The textures of the kinds written back to title memory (45, `texback: written back`, the same
  list in six runs; the 256x256 R32_FLOAT map at `0xfcbc60000` has the same address in all six) are
  made at about 28 s, filled twice within 2 s, and first written back at F+1.
* Init phase (20 to 60 s): 16,975 textures made in vk156 and in vk154 (16,937 in vk153); of 1,184
  copies common to the three runs, 22 differ in fill count or page order, none in a way that sets
  vk156 against both runs without water except four ordinary copies (streaming order at start; one
  run with water is not enough to read anything into them).
* One difference to keep an eye on, with one run on each side only: a GPU-written texture of
  `0x870000` bytes is made about 10 s after F in vk156 (two fills 16 ms apart, alive 36 s, and a
  second one made at 240 s lives to the end of the run); in vk154 its counterpart has one fill and
  goes after 24 s; vk153 has none after F. Textures of that size come and go at each scene cut
  before F in all three runs. It may be an effect (a target only the water passes use).

## 4. Ruled out by this comparison

| Suspect | Evidence | Verdict |
|---|---|---|
| The partly zero first fill (8f8fcabb) as the whole cause | vk159-vk161 have the fix and no water; the GPU-written fill histories of vk156 and vk154 are the same | not the cause (the defect was real) |
| Forced refills meeting a full fill ring (6b1df12f) | "fill ring is full": 32 to 41 with water and 29 to 38 without before the change, 0 to 5 after it, still no water | not the cause |
| Exact title writes refilling GPU-written copies over newer GPU state | 435 to 442 refills in every run since C8.7, the same with and without water; on the simulation's textures all of them fall at 20 to 32 s | not at the scene's start; an order question at 20 to 32 s stays open (H1) |
| GPU-written copies let go idle, spilled or evicted and made again from title memory | none let go in the three tables | ruled out |
| Budget, VRAM pressure, GTT spills | `let go idle`, `refused (VRAM budget)`, `spilled`, VRAM use at F: overlapping ranges | no separation |
| The write-back set | the same 45 textures and addresses in six runs | no separation |
| DirectStorage order as the logs record it | the E3 lines "overlap with another queue's earlier request" (printed when the DirectStorage ledger is on): 11 to 17 with water (5 runs), 5 to 17 without (7 runs), all before F; the three latest runs without water (vk159-vk161) and vk141 ran without the ledger, vk143-vk154 without water ran with it: the ledger switch does not decide the water either | no separation |
| Which water programs run | the same 62 compute programs are first bound at F in every run; the coarse height raster's quad variant is first bound near frame 1,640 in every run, its mesh variant between F-1,535 and F+51 on both sides | no separation |

## 5. Hypotheses, ranked, each with its check

### H1. The title's own CPU stores into the memory of a GPU-written copy are dropped (not counted)

In the code: `TexWatch::written` (`vkback/src/texwatch.rs`) takes every guard report (a store by
the title's code, by 64 KiB block) and marks the textures over that block, **except** the
GPU-written ones (`exact_only`): `watch_texture` (`refresh.rs`) keeps title memory as their truth
for exact writes only (the kernel, DirectStorage, a remapping), because a block-granular report
could put older bytes over GPU results. The guards are armed over those textures all the same, the
reports arrive, and nothing counts them. On the console the memory is the texture: an initial state
the title writes there with plain stores is what the first GPU pass reads.

Why it fits what is seen:
* The simulation's textures are made at 20 to 30 s and the simulation first runs at F, 165 s later.
  Whatever the title's CPU puts in their memory in between reaches the host image only if it is
  there at one of the two fills (creation, and the exact write about 2 s later). Whether it is
  depends on the order of a title thread's stores against the render stream: run to run.
* The rate fell when M4/C8 merged (water in 6 of 9 runs from vk134 to vk148, in 1 of the 9 runs
  judged since vk149):
  M4 made the second fill come at once when the exact write is reported, where it came a batch or
  more later inside the refresh budget before. An earlier second fill catches fewer of the title's
  stores. This is an inference from the dates, not a measurement.
* Every counted event is the same with and without water (sections 2 to 4): the difference has to
  be in something not counted, and this path is not.

Against: no run shows such a store yet; the hole is the same in the runs with water, so the claim
rests on an order that is not measured.

**Check (instrument on this branch, `xuma/water-2`, always on, no behaviour change):**
* stats line `  guard reports over GPU-written copies, not applied (C1; water-differential.md H1): N on M textures`;
* one line per texture at its first report, then at most one every 300 frames (64 a texture):
  `texwatch: guard report over a GPU-written copy, not applied: <id> WxH fmt F flags ... at <address>+<len> frame N event E (R reports so far; ...)`
  with "(a kind written back)" for the water map kinds.
* Read with `texpath.txt`'s `made` and `fill_last` of the same address and with F:
  * **confirmed** if textures of the water kinds (256x256 formats 41 and 16, 128x128 format 36,
    64x64 format 16, or others bound by the water programs) get reports after their last fill and
    before F, and the set or the order against the last fill differs between a run with water and
    one without (M1 gives the outcome);
  * **refuted** if M is 0, or if the reports stop before every texture's last fill in the runs
    without water too.
* Caveat written in the line: a report is for a 64 KiB block, and a 32 KiB texture shares its
  block with a neighbour.

If confirmed, the fix belongs to the owner of C1/C8 (texture watch and the derived registry), not
to a delay or a re-read: a GPU-written copy that the GPU has not written since its last fill from
title memory is in the state of an ordinary copy, and a reported store can fill it again without
undoing anything; once the GPU has written it, the GPU copy is the authority (C8.7) until the
title's next exact write. That needs "written by the GPU since its last fill" per copy, with a test
on the production path. Not prepared here: the hypothesis is not confirmed.

### H2. The top-down water height map the CPU reads is empty or wrong (the read-back chain, C3/C6)

The 256x256 R32_FLOAT map at `0xfcbc60000+0x40000` is written back to title memory from F+1 in
every run. The one run that watched it (vk98, `BOXON_PEEK`) shows zeros until F, then **all 65,536
words equal to 1,000,000.0** for the 19 s the run lasted after F; whether that run had water is
not known (it ended before the first boat screenshot). No run with a known outcome has this data.

**Check (existing switch, no code change):**
`BOXON_PEEK=fcbc60000:40000,dc12d0000:80000,dc08b0000:40000` (about 1 MiB read each second through
ReadProcessMemory). In a run without water (M1), from F on:
* all words 1,000,000.0, or zeros: the height raster drew no water. The loss is upstream of the
  map: the water geometry it rasterizes or the draws themselves (H4), not the simulation's state;
* finite, varying heights: the map is right and the loss is downstream (the simulation's state,
  H1/H3, or the CPU's reading of it);
* non-finite words: a state that blew up (H3).
A run with water gives the reference for the same three ranges.

### H3. A GPU-side order at the simulation's first frame (the class of 8f8fcabb)

The first frame at F binds 62 water programs and reads textures filled 165 s earlier; a recurrent
state keeps one bad first step for the run. Nothing in the logs supports or excludes a missing
order between two GPU writes there. **Check:** only if H1's counter is 0 and H2 shows non-finite
or varying garbage: a one-shot hash (and non-finite count) of the host images bound to the first
dispatch of each water program at F, compared between two runs. Not prepared.

### H4. The scene's own water data arrives late (streaming at the cut)

Section 3's `0x870000` texture (two fills and a long life with water, one fill and a short life
without). **Check:** in the next pair of runs, the `texpath.txt` lines of GPU-written textures made
between F and F+15 s: fills, `late_bytes`, `gone`. Supported if the pattern repeats; it is an
effect if H2 shows the map empty from F+1 (10 s before that texture exists).

## 6. Next run

Non-STRICT (a discovery run), on this branch's build, with
`XUMA_TEXPATH=1 BOXON_PEEK=fcbc60000:40000,dc12d0000:80000,dc08b0000:40000` added to the usual
switches. 600 s are enough: F is near `s510`, M1 answers by about `s560`. Read, in this order: M1
(the outcome), the peek lines from F on (H2), the `guard reports over GPU-written copies` count and
its per-texture lines against `texpath.txt` (H1), the textures made just after F (H4). The same
run repeated until one of each outcome exists is not a blind repeat: each run without water
already answers H2, and H1 needs one run of each kind to compare.

## 7. On this branch

* `vkback/src/texwatch.rs`: `guard_unapplied` (reports, and per texture), `guard_unapplied_take`;
  test `a_guard_report_over_a_gpu_written_copy_is_counted_and_not_applied`.
* `vkback/src/refresh.rs` (`title_written`): the per-texture line.
* `vkback/src/live/present.rs`: the stats line.
* Checked: `cargo check -p vkback` and the 15 `texwatch::` unit tests (no GPU), with no game
  running. Not checked: a release build of the runtime, any game run, the cost of the lines in a
  run (bounded at 64 a texture).
