# The graphics translation chain, a second audit (2026-12-09, branch `xuma/xlaudit`)

An independent look at the chain console ISA -> per-lane IR -> DXIL -> SPIR-V -> driver ISA and at
what it costs on the card, after `xleff.md` (compute only, static counts). It re-reads the measured
context first, because two of the premises the roadmap stood on do not hold. Only counts, hashes,
mnemonics and structure are reported (no title code).

Status of this note: first turn. The evidence of sections 1 and 2 comes from logs of runs already
made (vk279, vk294, larp5) and from the artefacts of `xleff`. What was built is in section 4, its
offline validation in section 6; no game run yet.

## 1. Two premises corrected

### 1.1 larp's compute is not "under 0.065 ms a program"

`runs/2026-12-08-common.md` (larp5) reads larp-amd's `LARP_CARD_TIMES` line as "its 30 heaviest
programs are all pixel or mesh shaders; no compute program reaches 0.065 ms". That list is, in
larp's own words, "the draws of all pipelines by their last stage's program": it holds draws only.
The compute programs are in the first list of the same line (the heaviest forty kinds of work).
Read from the 128 reports of larp5 (means of the last 30 reports, ms a frame):

| larp-amd 4.6.1, boat | ms |
|---|---|
| graphics queue, whole frame | 30.8 |
| compute programs among the heaviest forty (about 17 of them) | 7.4 |
| draws, the heaviest thirty by last stage | 9.8 |
| "between lists" | 1.7 |
| layer work listed | 0.9 |
| not listed (compute and draws below about 0.2 ms each) | about 11 |

So larp's compute is between 7.4 ms and about 18 ms a frame, not under 2. Ours is 32.7 ms
(gpuprof, serialised). The compute gap is **about 2x to 4x, not 16x**.

Program by program (larp's hashes are the first 64 bits of ours; ours = mean of three typical
gpuprof frames of vk279 and vk294; larp = mean of the reports that list the program):

| program | ours ms (dispatches) | larp ms | note |
|---|---|---|---|
| f22a76fc (RT) | 2.35 (1) | 0.46 | larp replaces its walk by a rule keyed on the hash |
| 8bbcbda6 + 776d835d (twins, consecutive) | 1.15 + 1.04 | 0.44 + 1.57 | sum 2.19 against 2.01: equal (larp's stretches smear between neighbours) |
| a5dcdb5a | 0.94 (12) | 0.28 | **3.4x** |
| 6d7fe774 | 0.52 (3) | 0.52 | equal |
| 34fb51b8, 940c2635, 982f3ccc | 0.41, 0.37, 0.28 | 0.35, 0.35, 0.26 | equal |
| 2dc364df, 922e1d0e, 39f0e9ae | 0.35, 0.21, 0.24 | 0.60, 0.41, 1.74 | ours faster |
| 8dd8d739, 66081415, 269b802f, 87bf9e3f (wave64) | 0.53, 0.51, 0.48, 0.33 | never listed (< about 0.2) | **at least 1.7x to 2.6x** |
| df11dcd0, 82a2ad6d, 5b6eed17, c519f7a7, a7eeed06, 7c90a988, ccb2ef0f | 0.30 to 0.49 each | never listed | at least 1.5x to 2.5x |

On the programs both sides list, the sums are 14.1 ms (larp) and 10.3 ms (ours): **on larp's own
heaviest compute programs we are not slower**. The gap is elsewhere:
* the RT program (larp's is a hash-keyed replacement: not portable);
* a5dcdb5a and, by their shape, the family xleff calls heavy (a5dcdb5a, 3b9d6c2d, d0130073,
  231d2daa, 1e1d0a49, b671c90c, eaeb10a2: 0.15-0.29 ms each for 4-8 dispatches, never in larp's
  list);
* the console's wave64 programs (8dd8d739, 66081415, 269b802f, 87bf9e3f, c519f7a7), which xleff
  counted and did not study;
* a middle of about 100 programs of 0.05-0.2 ms each (10 ms in sum) that larp's list cannot show.
  Our programs of 0.15 ms or more that larp never lists sum to 11.4 ms.

Caveat: larp attributes a stretch to the mark before it (39f0e9ae at 1.74 ms there and 0.24 here,
6697dff1 at 1.06 there and 0.001 here are such smears), so single ratios are weak; sums and
"never listed" are robust. larp cannot print more than forty kinds without a modified build.

### 1.2 The dispatch time is not a tail of 1,500 small dispatches

One typical frame (vk294, 2,248 dispatches, 32.7 ms), by dispatch duration:

| duration | dispatches | ms |
|---|---|---|
| under 5 us | 1,698 | 0.97 |
| 5-20 us | 216 | 2.35 |
| 20-100 us | 274 | 13.9 |
| 0.1-1 ms | 58 | 11.7 |
| over 1 ms | 2 | 3.8 |

and by program (747 pipelines): the top 17 are 10.6 ms, the top 100 are 25.0 ms; programs of 0.2 ms
or more a frame: 44, 18.0 ms; 0.05-0.2 ms: 100, 10.1 ms; under 0.05 ms: 603, 4.6 ms. Three quarters
of the dispatches cost nothing measurable. The time is in about 330 dispatches of about 150
programs: per-dispatch overhead (pipeline switch, descriptors, drains) is not what the dispatch
class measures; the programs' own run time is.

### 1.3 What the two corrections change

* larp's translator is a sibling of ours (the same ancestry: `larp-shader` has our file layout,
  ISA -> per-lane IR -> DXIL), compiled by AMD's D3D12 compiler where ours goes through dxil-spirv
  and AMD's Vulkan compiler. With the top programs at parity, **the chain itself (DXIL then
  SPIR-V, the Vulkan driver) is not shown to be the handicap**; specific program classes are.
* A 1.3-1.4x instruction expansion cannot explain a 3.4x time ratio on a5dcdb5a. Either the
  dynamic path is much worse than the static count (spills in the light loops, waterfalls, scratch),
  or larp's lowering differs for that family. Static counts cannot settle it: the next measurement
  is per-dispatch throughput (section 4.1).

## 2. The chain, and what each stage loses

```
console ISA (wave code: VGPR/SGPR, EXEC masks, lane ops)
  -> ir.rs (SSA on register dwords)            keeps: scalar/vector, masks as values
  -> structure.rs (per-lane booleans, BDDs)    drops: EXEC; masks become one lane's bit
  -> lower.rs (DXIL, one lane's program)       drops: scalar/vector (all i32/f32 SSA), wave ops spelled as dx.op wave intrinsics
  -> dxil-spirv (SPIR-V)                       adds: structured control flow, descriptor indexing through runtime arrays
  -> AMD Vulkan compiler                       recovers: uniformity (its own divergence analysis), EXEC (from branches), registers
```

The chain de-vectorises machine code and lets the driver vectorise it again. What is lost and
whether the driver gets it back (evidence: `xleff.md` class table, the ISA of 20 hot programs):

| information | lost at | recovered by the driver? | evidence |
|---|---|---|---|
| scalar (SGPR) against vector | lowering | yes where the sources are uniform by construction (push constants, group id, constant-offset loads); no behind a dynamic lane read (fixed: UNIFORM_READS) | vector loads 742 -> 302 in two programs |
| EXEC regions | structurisation | partly: a guard the pass cannot prove becomes a select or a nested `if`; `v_cndmask` 2.1x, EXEC operations 1.35x the console's on heavy programs; `s_or_saveexec` 29 against 6 in a 276-instruction wave64 program | xleff cause 4 |
| value lifetimes (the console reloads descriptors and constant rows at use) | lowering (SSA, loads hoisted and shared by the driver) | no: 107 SGPRs, 600-1,100 lane spills where the console has 0-230 | xleff cause 3 |
| paired LDS and buffer accesses (`ds_read2`, `s_buffer_load_dwordx4`) | lowering (one dword per access) | partly | 87bf9e3f: 58 console LDS reads for 96 dwords, 103 on the host |
| loop structure | lowering adds a second exit to every loop (the iteration limit) | no | section 3 |
| wave size | kept (the pipeline takes the console's) | - | `pipejob.rs` |
| waterfalls | none added (console 51-72, host 7-14) | - | xleff |

Reading: nothing here says the intermediate DXIL costs GPU time. A direct SPIR-V backend would
serve maintenance and translation time (one IR writer and one structuriser less; see 5), not the
card. The losses that cost are in **our own first two stages**: per-lane structurisation (guards)
and the lowering's flattening of scalars and lifetimes. They are fixed there or not at all; no
later stage has the information.

## 3. A fidelity defect found: counted loops cut short (fixed, `COUNTED_LOOPS`)

Every loop of a translated program has an iteration limit: a counter, a compare and a second
exit through which the lane leaves the program (a pixel discards). The stage
shortcuts put it at 128 passes for pixel programs, 256 for vertex and mesh, 4,096 for compute
(`lower.rs` `count_iteration`, marked `shortcut`). It exists for loops whose end depends on data
the host has not got yet. But it is applied to every loop, including those whose passes the code
states (`for (i = 0; i < 1024; i++)`): such a loop past the limit is silently cut short, and its
lane killed. larp-amd found three pixel programs of a title that take 1,024 samples a pixel left
after 128 this way, and exempts loops that count to a literal; our tree has the same limits and
no exemption. That is an invented result (AGENTS.md rule 3), invisible in STRICT.

Fix (`emit/counted.rs`, `XUMA_LOWER` bit 64 `COUNTED_LOOPS`, in the default): a loop is left
without a limit when the code proves its passes: one back edge, from a latch ending in
`s_cbranch_scc0/1` on a 32-bit `s_cmp_*`/`s_cmpk_*` of `i + a` with a constant, `i` a header join
that takes one constant from every entry and `i + step` from the back edge. The passes are
counted in 32-bit wrapping arithmetic up to the default limit (2^20); a count not met by then
keeps the limit. Loops whose test is in the header (`while` form with an unconditional back
edge), whose bound is a uniform read from memory, and the callbacks of lifted ray queries keep
the limit (not covered yet).

For the card it also removes a counter, a compare and a second exit per pass, and hands the
driver a single-exit loop with a known trip count (the form it unrolls; it does: section 6).

## 4. What was built

### 4.1 gpuprof: each direct dispatch with its threads

`gpuprof op` lines of direct dispatches now end with the groups dispatched and the program's group
size (`draw.rs`, `gpuprof.rs`; `frames.py` reads the longer line). With `vk-xlcost`'s instruction
count this gives, per program, **lane instructions a second**: (threads x compiled instructions) /
time, to set against the card's peak (RX 7800 XT: 3,840 lanes at about 2.4 GHz, about 9 x 10^9
lane instructions a millisecond). A program near the peak is bound by its instruction count (the
lever is the translation's expansion); a program far under it is stalled (memory, spills to
scratch, waterfalls, LDS, occupancy), and no instruction count will show why. This is the
measurement that separates the two for a5dcdb5a's family and the wave64 programs. Needs one run
with `VKB_LIVE_SHOT` as vk279.

### 4.2 `COUNTED_LOOPS` (section 3)

Tests (`valu_tests.rs`): the analysis on machine code (literal bounds, steps, a do-while that
runs once, a count that never meets its bound, bound/start/step from registers); on the hosts, a
compute loop of 5,000 passes gives the full sum with the switch and not without it.

## 5. Options weighed and not taken (now)

* **SPIR-V emitted directly.** Not for GPU time (1.3). For translation time it removes dxil-spirv
  from 25,750 translations (584-641 s in all on this machine; the split between our lowering and
  dxil-spirv is not measured yet: a `translate-dir` profile is the first step). To decide on that
  profile.
* **A wave-level backend** (keep EXEC and SGPRs, emit masks and subgroup ops explicitly instead of
  one lane's program): the only design that would keep all of section 2's lost information. SPIR-V
  cannot express it (no scalar class, no explicit EXEC); `lowering-poc.md` WAVE showed that
  wave-wide branches on top of the per-lane form grow the code 12-86 %. Not viable through a
  driver compiler.
* **Structuriser path conditions carrying the lane's bit into a wave-wide branch** (`lowering-poc`
  "doing S5 right"): the real fix of the guard scaffolding. A change of `structure.rs`, the largest
  item left; to size after 4.1's numbers say how much of the time is guard code.
* **SGPR pressure**: loads re-made at use cannot be forced through SPIR-V (the driver hoists them
  again). What can be tried: fewer live uniform values by construction (constant rows loaded as
  the dwords used; descriptor loads behind the branch that uses them, which REGIONS partly does).
* **Driver-side capabilities.** Wave size is already the console's. Descriptor buffers are in
  use. `VK_EXT_shader_object` and pipeline libraries change compile scheduling, not code. No
  Vulkan hint reaches AMD's register allocator. Specialisation constants could fold the heap's
  constants, which are literals already.

## 6. Validation (offline, 2026-12-09) and what the run must show

Built and run in a window without measured runs (own target directories; heavy jobs under a
watchdog that stops them when `BENCH.lock` appears).

* **Tests.** `cargo test --release -p boxon-vkshader`: 381 passed, 0 failed, 8 ignored (D3D12
  hardware, WARP and Vulkan hosts), the two new tests among them. `cargo test --release -p
  vkback`: 280 passed, 0 failed.
* **Identity.** With `XUMA_LOWER=53` the new translator writes xleff's DXIL byte for byte on its
  200 random compute programs (200 of 200; the 20 hot ones have no kept reference at 53). With the
  default (117), 80 of the 219 translated programs change.
* **The loops of the store** (`loop-census`, 25,945 containers, 25,750 translated, 195 geometry
  containers not): 116,935 loops, of which **9,344 are counted** (8 %) in 3,270 programs:

  | stage | programs with loops | loops that keep the limit | counted loops | programs with a counted loop |
  |---|---|---|---|---|
  | compute | 1,972 | 67,998 | 5,046 | 1,042 |
  | pixel | 4,816 | 32,221 | 4,296 | 2,226 |
  | mesh | 1,366 | 6,456 | 0 | 0 |
  | vertex | 172 | 916 | 2 | 2 |

  Passes: 9,285 loops of 8 or fewer, 53 of 9 to 64, 6 of 256 or 512.
  **The fidelity defect is real and small: 3 pixel programs (8992ac65, a467d848, f9b6e272) have 6
  loops of 256 or 512 passes that the pixel limit cut at 128, discarding the pixel.** They now
  run to their count. Whether they are drawn at the boat is not known.
* **Driver code, 219 compute programs** (`vk-xlcost --isa`, 53 -> 117): instructions 1,414,471
  -> 1,446,661 (**+2.3 %**; 73 programs larger, 4 smaller), branches +1.6 %, SGPR lane spills
  +0.8 %, VGPRs +0.6 % in sum, scratch 2,288 -> 2,304 B; the driver's compile time for the set
  229 -> 196 s (one pass each, the driver's own cache not set aside: indicative only).
  The growth is the driver **unrolling** the loops it now sees as counted: in the smallest case
  (c98c71d7) 85 instructions with one branch become 177 with none, and its loads go from 17 to
  65. Per pass the counter, its compare and the limit's branch are gone; the code is larger.
  Larger code is not slower code, and it is not proven faster either: this is the one point the
  run decides. If the dispatch class does not improve, the switch still stands on fidelity (the 3
  programs), and the unrolling can be weighed separately.

What the run must show (a re-translation and a re-bake: the lowering is in the key):
1. A = defaults (`XUMA_LOWER` unset = 117), B = `XUMA_LOWER=53` (the current merged default);
   gpuprof at the boat as vk279 (`VKB_LIVE_SHOT`): the dispatch class, the hot programs, fps and
   P95/P99; translation and bake times of both;
2. the `gpuprof op` lines' new fields (groups and group size of each direct dispatch) for the
   throughput table of section 4.1 (from either run);
3. the picture sheets (the 3 pixel programs may look different, and right), then STRICT.

## 7. The run (vk298) and the throughput table

In game (the lead's runs, merged as f394758d): defaults (117), vk298: boat 17.6 fps, CPU 51.8 ms,
GPU 56.0 ms (P95 58.3), gpuprof's dispatch class 41.5 / 42.0 / 31.6 ms on three frames. The 53 arm
(vk299, vk300) hit the title's intermittent crash twice; the earlier 53 run (vk297) had 16.7 fps
and 57.5 ms. No measured regression, no measured gain: counted loops stay the default on fidelity.

The dispatch sizes (`tools/gpuprof/thru.py`; the hot dispatches are indirect, so their groups
come from the `gpuprof indirect` lines and the group size from the translation) change the
picture of where the dispatch time is. Three frames of vk298, dispatch time by **threads a
dispatch**:

| threads a dispatch | ms (three frames) | programs | dispatches |
|---|---|---|---|
| up to 4,096 (at most one wave32 on each of the card's 120 SIMDs) | 11.9 / 12.8 / 10.1 | about 245 | 1,018-1,246 |
| 4,097 to 65,536 | 9.4 / 10.6 / 7.8 | about 137 | 351-490 |
| 65,537 to 1 M | 14.3 / 12.5 / 9.3 | about 113 | about 175 |
| over 1 M (full-screen passes) | 5.7 / 6.0 / 4.2 | 35-39 | 35-39 |

**A third of the dispatch time is in dispatches so small that the card runs one wave per SIMD or
less, and over half in dispatches under 65,536 threads. Full-screen passes are 4-6 ms.** For the
small ones the card's throughput is irrelevant: the time is one wave's latency from first to last
instruction.

Per program (one frame; "of peak": threads x compiled instructions / time against 9.2 x 10^9 lane
instructions a millisecond, an upper bound since not every instruction runs):

| program | ms | dispatches | threads | us a dispatch | of peak | reading |
|---|---|---|---|---|---|---|
| a5dcdb5a | 1.07 | 12 (one of 308,672 threads) | 310,208 | 89 | 66-111 % | bound by its instruction count: the expansion costs time one for one |
| 940c2635, 2dc364df | 0.28, 0.34 | 1 | 0.8 M, 2.9 M | | about 100 % and over (branches skip code) | bound by instruction count |
| 6d7fe774, b48d48f8 | 0.68, 0.25 | 3, 1 | 266 k, 86 k | 226, 253 | 39 %, 27 % | mixed |
| 776d835d | 0.63-1.34 | 1 | 1,472-2,176 | 634-1,339 | 0 % | latency: about 30 groups, each thread loops for about a millisecond (larp: 1.57 ms, the same) |
| f22a76fc (RT) | 1.81 | 1 | 143,808 | | 3 % | the traversal (ray queries) |
| 8bbcbda6 | 0.41 | 1 | 43,904 | | 5 % | latency |
| 66081415, f8f50ab8 | 0.95, 0.53 | 23 | 64 a dispatch | 41, 23 | 0 % | latency: one group a dispatch |
| 1e1d0a49, 3a659496, 46539424, a73284b6, ebd66fe3, b7a7fb5b, 3d547602, a4169662 | 0.14-0.25 each | 4 | 56 to 1,408 a dispatch | 35-65 | 0-5 % | latency: the heavy family's small dispatches |
| 8dd8d739, 269b802f, 7c90a988, c519f7a7 | 0.56, 0.25, 0.33, 0.41 | 7, 13, 1, 1 | 115 k to 1.5 M | | 1-6 % | stalled: 48 to 497 instructions; stores, atomics, memory |

Checked against vk294 (the replicas in VRAM): the latency-bound programs did not move (1e1d0a49
71 -> 76 us a dispatch, a5dcdb5a 73 -> 70, 8dd8d739 75 -> 77, 3a659496 56 -> 61), so their latency
is not reads of title memory over PCIe. The descriptor buffers are in VRAM (`lib.rs`,
`DEVICE_LOCAL`). A fixed cost per dispatch is not it either: dispatches of 3 and 8 us exist in
numbers (c9da71da, 3b471c12).

What this says about the levers:
* For the latency-bound class (the largest), what counts is the **length of one wave's path**:
  instructions executed, memory round trips that the wave waits for one after another (scratch
  spills, SGPR spills to lanes, waterfall loops, loads the driver does not batch), not occupancy
  or instruction totals. The heavy family is exactly where xleff found 107 SGPRs, 600-1,100 lane
  spills and 48-112 B of scratch. The console code of these programs is the reference for the
  path length, block by block.
* For the instruction-bound class (a5dcdb5a's large dispatch, the full-screen passes) the 1.3x
  expansion is the cost, and guards are its largest part.
* The 3.4x against larp on a5dcdb5a is not explained by a bound we hit: we run it near the card's
  peak. Either larp's code for it is far shorter or its stretch does not hold the whole dispatch.
  The offline comparison (larp's translator on this program, same driver statistics) decides.

### 7.1 One wave's path in the heavy family, console against host (static)

1e1d0a49 and a5dcdb5a, console code against the host code of the current default (117), the
operations a wave waits on or that lengthen its path:

| | 1e1d0a49 console / host | a5dcdb5a console / host |
|---|---|---|
| memory waits (`s_waitcnt`) | 1,180 / 1,017 | 1,236 / 1,163 |
| descriptor loads (`s_load`) | 772 / 392 | 707 / 392 |
| scalar buffer loads | 645 / 838 | 531 / 694 |
| vector buffer loads | 208 / 222 | 392 / 363 |
| texture operations | 182 / 186 | 170 / 165 |
| waterfall loops | 55 / 11 | 64 / 14 |
| SGPR lane reloads and saves (`v_readlane`, `v_writelane`) | 14 / 881 | 190 / 981 |
| guard branches (`s_cbranch_execz`) | 252 / 361 | 320 / 556 |
| scratch (driver statistics, bytes) | 0 / 0 | 0 / 32 |

The host wave does **not** wait on memory more often than the console's (fewer waits, half the
descriptor loads, a fifth of the waterfalls, 0 and 32 bytes of scratch at 117). What it has more of is register
traffic (about 900 lane moves for spilled SGPRs) and guard branches: instructions, not waits.
So, statically, the path of a wave is the console's times about 1.3, and **the latency of these
small dispatches is mostly the programs' own length**: 20,000 instructions and several hundred
memory waits, in loops, take tens of microseconds on any card. The console pays the same
latency; what it does not do is wait for each dispatch before starting the next. In our frames
the serialised sum of gpuprof (57-59 ms) is the frame's real GPU time (56 ms): the dispatches do
not overlap. For this class the first lever is therefore **overlap between dispatches** (barriers
and drains between them: the renderer's side, taken by the lead), and the code inside is worth
at most the 1.3x. (Static: the dynamic path is not measured; a per-block execution count would
need an instrumented translation.)

## 8. Next

1. The latency-bound class is first a scheduling matter (7.1; the lead's side). In the code: the
   SGPR lane traffic (about 900 moves a program) and the guard branches, which are the same
   work as item 2's second part.
2. a5dcdb5a through larp's translator, offline, against ours (driver statistics): what the 3.4x
   is made of.
   Then the guard scaffolding in `structure.rs` for the programs bound by instruction count.
3. The wave64 programs' expansion (1.8-1.9x on 8dd8d739, 87bf9e3f): guards and unpaired LDS
   accesses.
4. Translation time: a profile of `translate-dir` (our lowering against dxil-spirv), before
   deciding on a direct SPIR-V backend.
5. The other stages (vertex, pixel, mesh): `vk-xlcost` reads compute only; draws are 9-11 ms and
   at or under larp's, so they come after compute.

## 9. Lane booleans by what the lanes there need (`CARE`, 2026-12-09)

Built in the new repository (branch `xuma/xlaudit`), default, `XUMA_LOWER` bit 128 (the default is
now 245; `XUMA_LOWER=117` is the translation before it, byte for byte: checked on the 37 programs
below against the old tree's translator).

### What was wrong

Per mnemonic, a5dcdb5a against its console code (117): the largest scalar excess was mask logic
(`s_and_b32` 366 on the console, 1,516 on the host; `s_or_b32` 471 / 956; `s_xor_b32` 162 / 378),
then selects (`v_cndmask_b32` 644 / 1,951), SGPR lane reloads (136 / 835) and guard branches
(320 / 556). Read in the host code, most of the `s_and_b32` stand in rows of two or three in front
of a select: the select's condition is the compare ANDed with every condition of the path.

The cause is in the hand-over between `structure.rs` and the lowering. A compare under EXEC writes
a mask whose lane bit is "the compare, and the lane is in EXEC"; the structuriser keeps exactly
that boolean for the mask (`Structured::masks`), and the lowering wrote it out in full wherever
the mask was read (`Lower::boolean`). But a select that runs under the same EXEC is only seen by
lanes that are in it: for them the mask is the compare alone, which is what the console's
`v_cndmask` reads. The same holds, more weakly, for guards, branch conditions and joined masks:
they were simplified against what the lanes that reach the block hold only atom by atom
(`Bools::given`: an atom the path decides outright), not as functions.

### The change

`Bools::care(f, care)` (`structure.rs`): the restrict operator of Coudert and Madre on the pass's
decision diagrams: a function equal to `f` wherever `care` holds, built by dropping the tests
`care` already decides; never over an atom `f` does not test, and taken only when it has fewer
nodes than `f`. Used for:
* each lane mask a vector instruction reads (a select's mask, a carry in, `v_div_fmas`'s VCC), with
  `care` = the lanes that run the instruction (reach its block, EXEC bit set): `Structured::uses`,
  read by `Lower::mask_read` at the instruction being lowered;
* guards and branch conditions, with `care` = what holds in every lane that enters the block;
* masks joined over an edge, with `care` = what holds on that edge.

Exactness: every boolean of a translated program is evaluated per lane from one valuation of the
atoms; a lane runs an instruction only where `care` holds under that valuation, and there the
restricted function is the mask's. Lanes elsewhere never see the instruction's result (a guarded
write keeps the old value, a region is not entered). Nothing wave-wide (ballots, SCC "some lane",
exchanges between host waves) reads the restricted forms: those keep `Structured::masks` and
`scc_some`.

### Static result (driver code, RX 7800 XT, `vk-xlcost --isa`, 117 -> 245)

| set | instructions | `s_and_b32` | selects | SGPR lane moves | VGPRs (sum) | scratch (B) |
|---|---|---|---|---|---|---|
| 37 hot compute programs (the 20 of `xleff.md` and section 7's others) | 451,643 -> 440,596 (**-2.4 %**) | 14,059 -> 10,285 | 33,823 -> 33,170 | 18,304 -> 17,389 | 4,160 -> 4,161 | 672 -> 384 |
| 200 random compute programs (seed 1209) | 1,221,455 -> 1,180,278 (**-3.4 %**) | 41,041 -> 25,198 (-39 %) | 94,225 -> 89,049 | 45,046 -> 40,959 (-9 %) | 15,333 -> 15,330 | 1,856 -> 1,824 |

Of the 200: 118 changed, 114 with fewer instructions, 4 with more. Per program (console / 117 /
245): a5dcdb5a 17,890 / 24,527 / 22,635 (**-7.7 %**, 1.37x -> 1.27x the console);
922e1d0e 13,449 / 18,384 / 15,862 (-13.7 %); 982f3ccc 2,675 / 3,955 / 3,109 (-21 %);
34fb51b8 1,319 / 1,498 / 1,425; the rest of the heavy family -0.2 to -3 % (1e1d0a49 -2.8 %,
a4169662 -3.1 %, ccb2ef0f -3.1 %, b671c90c -2.8 %, 231d2daa -0.6 %). The uses alone give -1.7 %
on the 37; guards, branches and joins the rest (and most of a5dcdb5a's).

### Validation

* `cargo test --release -p boxon-vkshader`: 383 passed, 0 failed, 8 ignored, with CARE in the
  default (every host test of the suite now runs through it); `-p vkback`: 225 passed. New:
  `a_function_restricted_to_its_care_set_is_the_function_there` (4,000 random pairs of functions
  of six atoms, every valuation; no new atom; never larger) and
  `a_select_reads_its_mask_under_the_exec_it_was_made_in_and_outside` (D3D12 and Vulkan hosts, with
  and without the branch around the narrowed code, with and without CARE: the select under the
  EXEC its mask was made in, and the same mask read again after EXEC is restored, where the lanes
  that were outside must still read 0).
* The whole store (25,945 containers) translated at 117 and at 245: 25,750 translated and the
  same 195 refused (geometry containers) on both sides; every program that changes gets a smaller
  module, none a larger one:

  | stage | programs | changed | DXIL bytes |
  |---|---|---|---|
  | compute | 2,734 | 1,650 | -2.72 % |
  | pixel | 12,059 | 6,282 | -1.35 % |
  | mesh | 8,765 | 1,011 | -0.08 % |
  | vertex | 2,192 | 131 | -0.11 % |

  (9 min 44 s at 117 and 11 min 15 s at 245 on 12 threads, the second with other jobs running
  beside it: the translation time is not compared cleanly.)
* The layout contract holds on the 37 programs' SPIR-V (`contract_tests` with `VKB_SPIRV_DIR`).
* Not checked: the title's programs on the GPU (no level 2), the picture, the driver's code of
  the pixel programs (`vk-xlcost` reads compute only). Needs the run below.

### Seen on the way (measured, not changed)

* **Selects between lane booleans: tried, not taken.** The lowering writes a decision node with
  two non-constant branches as `select i1`; the driver makes a 16-bit vector select of it (both
  booleans materialised with `v_cndmask 0, 1`, then `v_cndmask_b16`, `v_cmp_eq_u16`): about 150
  such instructions in a5dcdb5a. Written as mask operations instead (`l ^ (a & (h ^ l))`) the
  16-bit code goes (154 -> 49) and 22 of the 37 programs shrink by 0.1-0.6 %, but a5dcdb5a grows
  7 % (`s_xor_b32` 221 -> 1,269: the driver simplifies nested selects and not the xor form). Net
  +0.3 % on the 37: dropped, no switch kept.
* **Compares inside `if` regions: tried, not taken.** REGIONS closes a region at each compare of
  a value the region wrote and opens the next under the same guard (a5dcdb5a has stretches of
  eight consecutive `s_and_saveexec` on one mask). With such compares lowered inside the region
  (their lane bit joined false outside) the 37 programs move by -0.04 % in sum (a5dcdb5a +0.6 %):
  the split costs nothing measurable in the driver's code. Dropped, no switch kept.
* **Legacy products the driver's matcher misses: the cause.** About 160 of a5dcdb5a's 2,763
  `v_mul_legacy_f32` (30 in 2dc364df and in 940c2635) stay a multiply with two compares and two
  selects (5 instructions for 1). In the cases read, one factor is an integer converted to float:
  the driver's own optimiser rewrites that factor's zero test as an integer compare, and the
  idiom of `dx9_operands` is no longer the one its matcher knows. A factor converted from an
  integer is finite, so one select would do (`(i == 0 ? 0 : a) * float(i)`), but a zero `a` then
  gives the sign of `a * b` where the hardware instruction gives +0: the open reference of
  `shader-harness.md` finding 4. Left exact; about 1.4 % of a5dcdb5a waits on that answer.
* **Buffer descriptors cost four scalar instructions each.** A constant buffer or storage buffer
  taken from the heap is, in the driver's code, `s_lshl4_add_u32` (slot x 16 + place), `s_ashr_i32
  .., 31` (the sum sign-extended), `s_add_u32`, `s_addc_u32` and the `s_load_b128`; an image or a
  texel buffer of the same table is one `s_load` at a base and an immediate (the form
  `TABLE_SLOTS` aimed at). The SPIR-V is the same shape for both (`UMin` + constant, one access
  chain): the difference is the driver's own lowering of buffer-block descriptors. 5,433
  sign extensions in the 200 random programs, about 16,000 instructions (1.4 %); 610 instructions
  in a5dcdb5a. Not reachable from the translation short of reading those buffers another way.
* **A dword of a constant buffer at a computed address** is a row load and three compare-select
  pairs (`cbuffer_dword`: 9 instructions where the console has one `s_buffer_load_dword`): 76
  places in the 37 programs (16 in 87bf9e3f, a twelfth of its code; 41 in a5dcdb5a), 17 in the
  200 random ones. Small in sum.
* **Region joins with a constant** (`v_cndmask v, x, 0, mask` after an `if`, 138 in a5dcdb5a) are
  the driver's way of writing "zero before the branch, the value inside": one instruction either
  way, not an excess.
* **A mask ANDed into every branch of a stretch.** In a5dcdb5a some stretches still AND one
  long-lived mask into each branch condition (one `s_and_b32` a branch; 292 mask ANDs are left
  where 1,018 were). Not traced to its cause (a guess: lanes that are done but stay in a loop's
  blocks).
* **larp's rules by hash, read for what they say about the gap** (their texts are title-derived and
  not copied): 158 replaced shaders (f22a76fc and 6d7fe774 among ours) and per-program lowering
  rules for hosts of 32-lane waves (8dd8d739, 922e1d0e, f8f50ab8 among ours). Nothing there
  touches a5dcdb5a's family: its 3.4x in larp's list is not a replacement or a rule.
* **Translation time.** `translate-dir` writes DXIL only: its 584-641 s for the store are our
  structuriser and lowering, with no dxil-spirv in them (that runs in vkback and in `vk-xlcost`).
  The 200 random programs translate and compile in 116 s at 117 and 97 s at 245 (one pass each,
  indicative).

What is left of a5dcdb5a's expansion after CARE (22,635 against 17,890): selects (+1,200, of which
the legacy products above and the joins), SGPR lane moves (+640), the buffer descriptors (+610),
mask logic (+640), guard branches (+220). None is a single cause as large as the one removed.

### The run this needs

A translator change: the first run re-translates and re-bakes (never measure that run's loading).
* A = this branch's defaults (`XUMA_LOWER` unset = 245); B = `XUMA_LOWER=117` with the same
  binaries (the translation of today's `main`).
* Both with `translate-dir`, `dxil-probe` and `boxon` built from this branch; gpuprof at the boat as
  vk298 (`VKB_LIVE_SHOT`), `tools/gpuprof/thru.py` for the per-program table.
* Compare: the dispatch class (ms), a5dcdb5a (12 dispatches, 1.07 ms in vk298), 922e1d0e, 982f3ccc,
  the heavy family's small dispatches (us a dispatch), fps and P95/P99; then the picture sheets and
  a STRICT run (under `VKB_STRICT=1` the default is 244: CARE without NO_DIAG).
* Expected from the static counts: a5dcdb5a's large dispatch is bound by its instruction count
  (section 7), so about -7 % there; 922e1d0e and 982f3ccc -14 % and -21 % of their code; a few
  tenths of a millisecond over the dispatch class as a whole (-2 to -3 % of compute code). Not a
  step towards 30 fps by itself: the first lever of the class stays the overlap between dispatches.

## 10. Where the chain stands after this audit

* **What the translation itself still costs** is known program by program: 1.27x the console's
  instructions on a5dcdb5a after CARE, 1.25-1.37x on its family, about parity on the programs
  larp also lists. The causes left are each 1-3 % of a heavy program (section 9) and three of
  the five are the driver's (buffer descriptors, SGPR spills of hoisted loads, its matcher for
  the legacy multiply). UNIFORM_READS, TABLE_SLOTS and CARE together took a5dcdb5a from 1.39x
  to 1.27x.
* **What it cannot cost**: the latency of a wave's path (memory waits are the console's count or
  fewer, section 7.1), which is what a third of the dispatch time is made of. That time is spent
  because dispatches run one after another; the translation has no lever on it.
* **No stage of the chain loses what another could give back.** Lane booleans were the one place
  where information the structuriser had (what the lanes that are there hold) was not used by
  the lowering; it is now. A direct SPIR-V writer or a wave-level backend would change the
  maintenance and translation time, not the card's code (sections 2 and 5).
* **For the frame time** the order of levers stays: overlap between dispatches (renderer), then
  the RT program's traversal, then this 1.27x.


## 11. After CARE: the idiom the driver stops seeing, constant-buffer dwords, the order of lane booleans (2026-12-09, branch `xuma/xlaudit2`)

Section 10's open items re-checked with the driver's code in hand, and larp's translator read for
what it does differently on the heavy family. Three changes built (`XUMA_LOWER` bits 256, 512,
1024); numbers in 11.5.

### 11.1 Legacy products: finding 4 answered, and what the missed idiom really gives

`vk-idiomprobe --derived` (new mode; RX 7800 XT, Windows driver; reference computed on the CPU)
tries the idiom with a second factor the driver's optimiser knows something about.

* **The reference (shader-harness finding 4).** The hardware's instruction
  (`v_mul_dx9_zero_f32`, gfx11's name for the console's `v_mul_legacy_f32`) gives **+0 for a zero
  factor of either sign whatever the other factor's sign**: every form the driver makes the
  instruction of is bit-exact against the rule with +0, over signed zeros, negative finite
  factors, infinities and NaN (the earlier probe's grid and this one's). That is the console's
  answer as far as it can be had without a console: the same instruction, renamed. So
  `rdna::LEGACY`'s "a zero may have the other sign" is a looseness, not an open question.
* **A missed idiom is not only slower, it is inexact.** `(b == 0 ? 0 : a) * (a == 0 ? 0 : b)`
  run as written is IEEE's product of the two selects: -0 where exactly one factor is -0
  (`-0 * 5`: the first select keeps -0, the second gives +0, the product is -0; the instruction
  gives +0). The form is exact only where the driver recognises it.
* **Integer converted to float** (`v_cvt_f32_i32/u32` then the product; also `float(x & 1)`): the
  driver rewrites the factor's zero test as an integer compare (`v_cmp_ne_u32`), the matcher
  misses, 5 instructions for 1 and the -0 above. Negating both factors on the sign bit, or
  clearing the sign bit of an unsigned conversion, does not help (the optimiser sees through
  both). **A minimum with the largest finite float does**: `min(float(i), FLT_MAX)` is the same
  value (a converted integer is a number, at most 2^32, never -0), its zero test stays a float
  compare, and the driver emits `v_min_f32` and the hardware instruction: 2 instructions for 5,
  exact (mul and fma, signed, unsigned and masked conversions).
* **A select between constants** (`c ? 1.0 : 0.0`, `c ? 2.5 : 0.0`): recognised as written, one
  instruction, exact. No change needed.
* **Not solved: a negated product.** Where the console negates a legacy product at its consumer
  (a VOP3 `neg` on the next instruction's source), the driver moves the negation into the
  product's first select (`b == 0 ? -0 : -a`) and the matcher misses it (seen in a5dcdb5a's code:
  about 70 places by a 10-instruction window heuristic). No exact opaque form of a negation was
  found that costs nothing; left as is.
* **Not changed: a constant factor.** `a * k` with `k` a finite non-zero constant is a plain
  product (448 of a5dcdb5a's 2,752 legacy multiplies): -0 for `a = -0, k > 0` and for
  `a = +0, k < 0` where the console gives +0. The idiom with a constant folds to
  `a * (a == 0 ? 0 : k)`, which the driver does not recognise, so the exact form is a compare
  and a select more per product (+2 instructions each, about +3 % of a5dcdb5a). The sign of a
  zero product by a constant only shows through a division by it, `atan2`, a sign-bit test or a
  bit cast. **A fidelity/cost trade-off the principles do not settle: the lead's call** (the
  exact form is a three-line change in `legacy_mul`).

`XUMA_LOWER` bit 256, `DX9_SEEN` (`lower.rs` `dx9_factor`): a factor that is a converted integer
goes through the minimum; two bounded factors (a saturate, a fraction, a converted integer) take
the idiom instead of the plain product they had (one instruction either way, the zero's sign now
the console's). a5dcdb5a's legacy multiplies by how they are lowered (245): idiom 2,105 (68 with
a converted factor, 231 with one bounded factor), plain 658 (448 a constant factor, 181 a value
with itself, which is exact, 29 two bounded factors).

### 11.2 A dword of a constant buffer at a computed address

`cbuffer_dword` loaded the dword's row (`cbufferLoadLegacy`, four dwords) and picked the dword
with three compares and selects: 9 instructions where the console has one
`s_buffer_load_dword` with an offset register (41 places in a5dcdb5a, 16 in 87bf9e3f). DXIL has
a scalar load by byte offset (`cbufferLoad`, opcode 58; DXC does not emit it, dxil-spirv
implements it: an access into the same buffer declared a second time as an array of dwords).
`XUMA_LOWER` bit 512, `CBUF_DWORD`: `cbuffer_dword` is that one call where the address's place in
its row is not known. No change of dxil-spirv.

The scalar load everywhere was a loss (first try: +0.4 % on the 37 hot programs, +0.5 % on the
200): most computed addresses are a multiple of 16 plus a constant (an index shifted by 4), and
there the driver already folded the row and selects to one `s_buffer_load_b128` for four dwords,
where four scalar loads are four loads and three additions. So the lowering now decides it
itself: `Module::low_bits` (the low four bits of an address, from constants, shifts, products by
constants, sums, masks and selects); known place: the row's legacy load and a constant component,
the dwords of a row sharing the load; unknown: the scalar load.

D3D12 hosts do not take opcode 58 (this machine's hardware driver loses its device compiling it,
WARP faults): the scalar lowering is tested on the Vulkan host only, the legacy one on all three.
The buffer is the same descriptor with the same range; an address inside the view reads the same
dword (`constant_buffer_dwords_at_computed_addresses_are_the_views_dwords`, D3D12 and Vulkan
hosts, both lowerings). The optimiser's rule "a constant buffer cannot change" covers the scalar
load as it did the legacy one (`bitcode/opt.rs` `effect`).

### 11.3 Lane booleans written from the latest atom down (what larp does differently)

larp's translator shares our ancestry (ISA, per-lane IR, decision diagrams for lane booleans).
Read for the heavy family, without its per-hash rules and replacements, it differs from ours in
the lowering of lane booleans: it writes them from a second diagram table with **the opposite
order of atoms** (the latest atom at the root). The structurisation tests an earlier atom
nearer the root, so a nested condition (its parent's and one test more) carries the new test at
the end of every path of the parent and shares no node with it; code written node by node then
writes the parent's tests again for each nested condition. With the latest atom at the root the
nested condition is one node over its parent's node: the parent's code and one instruction.
A reduced ordered diagram is its function under any order: same lanes, different code.
(Its legacy multiply is the rule spelled out, four operations, and its constant-buffer dword is
ours: nothing there.)

`XUMA_LOWER` bit 1024, `REORDER` (`structure.rs` `Reordered`, our own table; `Lower::boolean`):
each boolean, after CARE, is imported into the reordered table and written from there when that
form has no more nodes than the structurisation's (an order can be exponentially worse than
another; the table is capped at four times the structurisation's). Exactness:
`a_reordered_function_is_the_function` (random functions of six atoms on every valuation; the
root tests the function's latest atom; a nested condition is one node over its parent's).

### 11.4 Buffer descriptors (4 scalar instructions each): the cause, and why it stays

In the SPIR-V both kinds of descriptor are indexed alike (`UMin(slot, K) + place`, an unsigned
32-bit index into a runtime array). In the driver's code an image descriptor is
`s_lshl_b32 s, slot, 5` (shared by the table's images) and one `s_load_b256 s[base], s offset:imm`
(SMEM's register-plus-immediate form); a buffer descriptor is `s_lshl4_add_u32` (slot x 16 +
place), `s_ashr_i32 .., 31`, `s_add_u32`, `s_addc_u32`, `s_load_b128 .., null`: the driver
sign-extends the 32-bit byte offset of buffer descriptors and adds in 64 bits, where it
zero-extends the image's (the register-offset form). The clamp makes the offset provably
non-negative and the driver still sign-extends: its own lowering of buffer-block descriptors.

Tried: the same access chain with the index zero-extended to 64 bits (`OpUConvert` to a 64-bit
unsigned, the SPIR-V rewritten after dxil-spirv, a5dcdb5a): the driver's code is byte for byte
the same, sign extension included. The descriptor's kind decides, not the index's type: it
stays, short of reading constant buffers through another kind of descriptor (a texel buffer has
the cheap form, but no 16-byte row and a view per buffer: a renderer change, not weighed here).
These are scalar instructions once per wave, not memory waits: small in time whatever the count.

### 11.5 Results and validation (2026-12-10)

Driver code (`vk-xlcost --isa`, RX 7800 XT), instructions against 245:

| lowering | 37 hot | 200 random | notes |
|---|---|---|---|
| 501 (`DX9_SEEN`) | -0.7 % | -0.5 % | hardware multiply +3.6 %, selects -3.8 %, compares -2.6 %; 28 hot fewer, 2 more |
| 757 (`CBUF_DWORD`, hybrid) | -0.1 % | -0.0 % | 87bf9e3f -8.2 %, a73284b6 -2.0 %, 98fef92f -4.6 %; 13 fewer, 4 more (at most +2 instructions) |
| **1013 (default)** | **-0.9 %** | **-0.5 %** | 440,444 -> 436,566 and 1,176,531 -> 1,170,580; hot 29 fewer, 2 more; random 83 fewer, 24 more |
| 1269 (`REORDER` alone) | -0.2 % | -0.2 % | 16-bit selects -38 %, mask logic +2 %; as many programs larger as smaller |

`REORDER` is built and exact but not in the default: its gain is within what the driver's own
choices move, program by program. (`XUMA_LOWER=2037` is the default with it: -0.4 % and -0.1 %.)

* Identity: `XUMA_LOWER=245` writes the DXIL of the translator before this section byte for byte
  on the 237 programs.
* The whole store (25,945 containers) at 245 and at 1013: 25,750 translated and the same 195
  refused on both sides. DXIL bytes: compute -1.72 % (1,863 of 2,734 changed), vertex -1.22 %
  (413 of 2,192), mesh +0.08 % (1,333 of 8,765), pixel +0.34 % (6,873 of 12,059): the idiom and
  the minimum are more DXIL than a plain product for one instruction of the card either way.
* Tests: `cargo test --release -p boxon-vkshader` 386 passed, 0 failed, 8 ignored (new: `legacy_multiply_by_a_converted_integer_is_plus_zero_for_a_zero_factor`,
  `constant_buffer_dwords_at_computed_addresses_are_the_views_dwords`,
  `a_reordered_function_is_the_function`).
* Not checked: the title's programs on the GPU, the picture, pixel programs' driver code.

The run this needs: A = defaults (1013), B = `XUMA_LOWER=245`, same binaries (`translate-dir`,
`dxil-probe`, `boxon` from this branch; each re-translates and re-bakes: never measure that
run's loading); gpuprof at the boat, the dispatch class, fps, P95/P99, the picture sheets, then
STRICT. Expected: under 1 % of compute code, so a few hundredths to a tenth of a millisecond of
the dispatch class; the value of DX9_SEEN is first fidelity (the console's +0 where the missed
idiom gave -0). Optional C = `XUMA_LOWER=2037` (REORDER).

What is left, in order of size, is unchanged from section 10: none of the translation's causes
is above 3 % of a heavy program, and three are the driver's. The chain (DXIL, dxil-spirv,
SPIR-V) loses nothing a direct writer would give back in the card's code; the dispatch class's
lever is the overlap between dispatches.
