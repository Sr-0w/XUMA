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

## 7. Next

1. The run of section 6, then the lane-instruction throughput table (4.1).
2. From that table: the stalled programs first (what they wait on), then the guard scaffolding in
   `structure.rs` for the programs bound by instruction count.
3. The wave64 programs' expansion (1.8-1.9x on 8dd8d739, 87bf9e3f): guards and unpaired LDS
   accesses.
4. Translation time: a profile of `translate-dir` (our lowering against dxil-spirv), before
   deciding on a direct SPIR-V backend.
5. The other stages (vertex, pixel, mesh): `vk-xlcost` reads compute only; draws are 9-11 ms and
   at or under larp's, so they come after compute.
