# Translation efficiency of the hot compute programs (2026-12-09, branch `xuma/xleff`)

At the boat the GPU spends about 33 ms a frame in about 2,250 compute dispatches, and moving
their reads to VRAM (vk294) left that time unchanged. This note measures, for the 20 hottest
compute programs (gpuprof, vk279), how much our translation expands the console's code, finds
the general causes in the translator, and lands the two with the clearest static effect. No game
run: the numbers are static (driver compiles of the translated programs, `vk-xlcost`, RX 7800 XT,
AMD Windows Vulkan driver, wave32 as the console). Only counts and instruction mnemonics are
reported (no title code).

## Short answer

* The expansion is **1.3-1.4x** in instructions on the heavy programs (1.09-1.91x on the 20; the
  RT program below 1x). VGPRs are **+27 to +32** over the console's own count on the heavy
  programs (+6 to +41 on the 20); scratch (48-112 B) in 8 of 20.
* **Waterfalls are the console's own.** Each heavy program runs 51-72 waterfall loops on the
  console (`s_andn2_wrexec`); our host code has 7-14. Uniformity of descriptors is not lost by
  the translation.
* Two general causes found and fixed (both default, both A/B-able with `XUMA_LOWER`):
  1. **Scalar values made vector by lane reads** (`UNIFORM_READS`, bit 16). A console lane read
     with a computed lane (`v_readlane_b32` of an SGPR lane, `v_readfirstlane_b32` under a partial
     EXEC) became a dynamic `WaveReadLaneAt`, i.e. a SPIR-V shuffle (`ds_bpermute`), whose result
     the driver must take as divergent. Everything computed from it (addresses, constant loads)
     went vector. Fixed by telling the driver the value is the same in every lane.
  2. **Per-descriptor index scaffolding** (`TABLE_SLOTS`, bit 32). Every view loaded from a table
     cost `s_add`, `s_lshr 5`, `s_min 0x1fffff`, `s_lshl 5` (the clamp to the heap's null slot),
     and the clamped offsets were kept live in SGPRs (spilled). Fixed by clamping the table's slot
     once against a null run of 4,096 slots below the null slot; the descriptor's place becomes the
     load's immediate offset, as on the console.
* Static result on the 20 hot programs: instructions **-2.0 %** (228,141 -> 223,501), vector
  buffer loads **-35 %** (3,289 -> 2,141; 231d2daa/d0130073: 742 -> 302), `s_min_u32` 2,618 ->
  382, VGPRs -15 in sum. On 200 random compute programs: instructions **-2.9 %**, buffer loads
  **-21 %**, VGPRs -103 in sum.
* **Not improved, and the next lever:** SGPR pressure. The heavy programs sit at the SGPR ceiling
  (107) with 600-1,100 lane-spill instructions where the console has 0-230; the spilled values are
  descriptors and constant-buffer rows the driver keeps live after hoisting, where the console
  reloads them near use. Both fixes move SGPR spills around (+12 % lane spills on the 20, +5 % on
  the 200; programs with scratch 25 -> 32 of 200, 32-80 B each). Whether the net is a gain in
  time needs the in-game A/B.

## Method and tools

* Inputs: the 20 programs of `times.tsv` (gpuprof at the boat, vk279), their console containers
  from the store (`source.sqlite`, stage `compute`), and 200 random compute containers of the store
  (seed 1209).
* Console counts: `isa-disasm` of each container; instructions without scheduling hints (`s_nop`,
  `s_waitcnt*`, `s_delay_alu`, `s_clause`, `s_inst_prefetch`, `s_code_end`); console VGPRs = the
  highest VGPR the code names + 1 (a lower bound of its allocation).
* Host: `translate-dir` (this branch, `BOXON_SHADER_LOOP_LIMIT=4096` as `run.sh`) then
  `vk-xlcost --isa` (the run's own pipeline, the driver's statistics and gfx1101 ISA); same
  instruction filter. "Lane spills": `v_readlane_b32` + `v_writelane_b32` (SGPR spills to VGPR
  lanes; the console's own lane reads and writes are counted on its side).
* Byte-identity: with `XUMA_LOWER=5` (the baseline's bits) the new translator writes the
  baseline's DXIL **byte for byte** on all 220 programs (20 hot + 200 random); the default (now 53)
  gives the "after" columns.

## Where the expansion is (11 heavy programs, by instruction class)

a5dcdb5a, 231d2daa, 1e1d0a49, 3b9d6c2d, b671c90c, eaeb10a2, d0130073, 922e1d0e, 8bbcbda6, 6d7fe774,
b48d48f8; console / host before / host after:

| class | console | before | after |
|---|---|---|---|
| total (a dual-issue pair counts once) | 152,591 | 200,899 | 197,264 |
| SALU (no moves, compares, selects) | 7,453 | 26,831 | 22,462 |
| `v_cndmask` | 7,286 | 15,543 | 15,433 |
| SGPR lane spills | 1,104 | 6,812 | 7,740 |
| `v_cmp` | 8,126 | 12,970 | 12,780 |
| EXEC operations | 13,685 | 18,506 | 16,560 |
| `s_mov` | 3,111 | 6,017 | 6,495 |
| `s_cmp`/`s_cselect` | 2,137 | 4,449 | 4,957 |
| scalar buffer loads | 5,475 | 5,221 | 7,600 |
| vector memory loads | 2,401 | 3,766 | 2,606 |
| descriptor loads (`s_load`) | 5,866 | 2,936 | 2,923 |
| other VALU (+ dual-issue pairs x2) | 81,804 | 92,276 | 91,699 |

Reading:
* SALU was the largest excess (+19,400): 2,306 `s_min_u32` (console: 2), 2,313 `s_lshr_b32`,
  2,648 `s_lshl_b32`, 3,242 `s_add_i32`, 1,507 `s_add_u32`/`s_addc_u32` pairs: the per-descriptor
  index and address arithmetic (cause 2).
* Vector loads were 1.6x the console's, 2.6x on 231d2daa/d0130073: constant-buffer data the
  console reads with `s_buffer_load` at SGPR offsets, read per lane after a lane read (cause 1).
* The driver keeps half as many descriptor loads as the console (2,936 against 5,866): it hoists
  and shares them, the console reloads them at use. This and the constant rows it keeps live are
  what fills the SGPRs (cause 3, not fixed).
* `v_cndmask`, `v_cmp` and EXEC operations (+8,200, +4,800, +4,800): the lane-guard scaffolding
  that REGIONS reduced but did not remove (cause 4, not addressed here).
* The legacy multiplies are not an excess: the driver makes `v_mul_dx9_zero_f32` of their form
  (1,258 in 231d2daa alone).

## Root causes, with evidence

### 1. Lane reads with a computed lane lose uniformity (fixed: `UNIFORM_READS`)

The console's loops over the lanes of a mask (`s_ff1_i32_b32` of a mask, then `v_readlane_b32
sX, vY, s_lane`) read one lane into an SGPR; so does `v_readfirstlane_b32` under a partial EXEC,
which our lowering spells as a ballot, the lowest set bit and a read of that lane. Both reads were
`dx.op.waveReadLaneAt` with a non-constant lane, which dxil-spirv writes as
`OpGroupNonUniformShuffle` and the driver as `ds_bpermute_b32` with a divergent result. What the
console computes from the SGPR then became vector code: per-lane addresses, `buffer_load` instead
of `s_buffer_load`, `v_cndmask` chains for its selects.

Evidence: console readlanes with an SGPR lane: 3-7 per heavy program (a5dcdb5a 3, 231d2daa 4,
1e1d0a49 7, b671c90c 7); host `ds_bpermute_b32`: 7-19. In 231d2daa a light loop's base index,
`s_bfe_u32` on the console, is `v_bfe_u32` on the host, and the eight `s_buffer_load_dwordx4` the
console makes of a table at that base became 275 `buffer_load_b96` with a select per element.

Fix: the read is wrapped in `waveReadLaneFirst` (`lower.rs` `read_lane_uniform`): the lane is an
SGPR on the console (the same in every lane of the host wave, which is the console's wave for
compute) or the lowest lane of a ballot, so every lane reads the same value; reading it from the
first lane changes nothing and tells the driver (BroadcastFirst: `v_readfirstlane_b32` into an
SGPR). A constant lane is a broadcast already and is left alone; `v_readlane_b32`'s paths through
the lane exchange of two host waves (wave64 consoles on 32-lane host waves) are left alone.

Effect: 231d2daa/d0130073 vector loads 742 -> 302 (console 287); b671c90c 327 -> 233;
1e1d0a49 312 -> 218; scratch gone in b671c90c and some others. Instructions +6.5 % on
231d2daa/d0130073 alone: the scalar loads are single dwords (`s_buffer_load_b32` each with its
`s_add`, where the console loads x4), and more SGPR lane spills (cause 3). The `WIDE` load option
(`BOXON_SHADER_OPT` 64) was measured on top: no gain (+0.3 %), so not taken.

### 2. Per-descriptor index scaffolding (fixed: `TABLE_SLOTS` and the heap's null run)

Every view the program loads from a table at `table + offset` was `min((table + offset) >> 5,
null slot)`: the clamp keeps an index from data inside the host's heap (an index past it faulted
AMD and hung NVIDIA). The driver makes `s_add`, `s_lshr`, `s_min`, `s_lshl` and a 64-bit add of
it per descriptor, where the console has one `s_load_dwordx8 s, s[table], offset`. Worse, the
driver hoists these chains and keeps each descriptor's clamped offset live: in 8bbcbda6 29 of the
101 SGPR spill writes were such offsets (`s_lshl_b32` results).

Fix (`lower.rs` `table_index`): for a table load at a constant offset on a slot (offset % 32 ==
0, offset / 32 < 4,096) the index is `min(table >> 5, null slot - 4,096) + offset / 32`, and no
clamp follows (the raw twin adds `RAW_TWIN` instead of OR-ing it, the same bits since the index is
below it). The host keeps the 4,096 slots below the null slot null (`NULL_RUN`: vkback
`VIEW_ENTRIES` ends before them; the null fill makes them null; `with_dev` refuses a title heap
past `VIEWS_AT`). Equivalence with the old clamp: with the offset on a slot, `(table + offset)
>> 5 = (table >> 5) + offset / 32`; a table whose slot is at or below the run's first gives the
same slot, at most the null slot; any other table gives a slot of the null run, where the clamp
gave the null slot or a slot of the run: null either way. The only difference is a table within
`offset` bytes of 4 GiB, where the old 32-bit sum wrapped to a low slot (the console adds in 64
bits and wraps nowhere): now null.

Effect: `s_min_u32` 2,618 -> 382 on the 20 hot programs, 13,844 -> 2,471 on the 200; descriptor
loads now take `s[table], offset:imm` as on the console; instructions -3.1 % on the 200 by
itself, -5.8 % on 8bbcbda6/776d835d (lane spills 325 -> 253).

### 3. SGPR pressure (not fixed)

The heavy programs use 107 SGPRs (the wave32 ceiling) and spill 600-1,200 values to VGPR lanes;
the console uses up to 105 and spills 0-230. The values spilled (a5dcdb5a with `UNIFORM_READS`
alone, by the instruction that made them): constant-buffer rows (`s_buffer_load_b128`, 40), descriptors (`s_load_b256` 33,
`s_load_b128` 28), lane masks (`s_and/or/xor_b32` 39). The console reloads descriptors at use
(565 `s_load_dwordx4` in a5dcdb5a against the host's 224). This is the driver's hoisting and
sharing of invariant loads with no rematerialisation; the translation hands it one load per
console load (handles are made per block). Levers to measure next: the lane-mask values (cause
4), constant rows loaded as the dwords used, and whether a per-use descriptor reload can be kept
by the driver at all (an opaque index per use costs instructions).

### 4. Lane-guard scaffolding (not addressed)

`v_cndmask` 2.1x, `v_cmp` 1.6x, EXEC operations 1.35x the console's on the heavy programs, with
REGIONS on. The structuriser's path conditions are where the lane's EXEC bit gets lost
(`lowering-poc.md`, WAVE).

### Checked and not a cause

* **Waterfalls**: console 51-72 per heavy program, host 7-14 (table above).
* **Wave size**: the console's wave32 compute programs run at wave32 (vkback makes each pipeline at
  the console's wave size).
* **Unrolling**: the driver unrolls short constant loops (8bbcbda6's two 3D stores of a loop are 16
  stores on the host): code size, not work.
* **64-bit address arithmetic per lane**: not seen in the hot programs' vector code; the 64-bit
  scalar adds (`s_add_u32`/`s_addc_u32`) sit with the descriptor address chains (cause 2).

## Before / after, the 20 hot programs

ms and dispatches: gpuprof at the boat (vk279). Instructions: console / host before / host after
(ratio to the console). Waterfalls do not change.

| program | ms | dispatches | instructions | VGPRs: console / before / after | scratch B before / after | waterfalls: console / host | vector loads: console / before / after | lane spills: console / before / after |
|---|---|---|---|---|---|---|---|---|
| f22a76fc | 4.15 | 1 | 3,579 / 3,417 / 3,362 (0.95x -> 0.94x) | 71 / 86 / 86 | 0 / 0 | 0 / 0 | 125 / 12 / 12 | 2 / 0 / 0 |
| 8bbcbda6 | 1.12 | 1 | 2,959 / 4,159 / 3,907 (1.41x -> 1.32x) | 141 / 168 / 168 | 112 / 112 | 0 / 0 | 1 / 1 / 1 | 0 / 325 / 253 |
| 776d835d | 1.05 | 1 | 2,959 / 4,160 / 3,908 (1.41x -> 1.32x) | 141 / 168 / 168 | 112 / 112 | 0 / 0 | 1 / 1 / 1 | 0 / 325 / 253 |
| a5dcdb5a | 1.03 | 12 | 17,890 / 24,841 / 24,072 (1.39x -> 1.35x) | 146 / 178 / 177 | 64 / 64 | 64 / 14 | 410 / 397 / 359 | 190 / 978 / 1,098 |
| 6d7fe774 | 0.76 | 3 | 8,339 / 9,096 / 9,052 (1.09x -> 1.09x) | 86 / 116 / 116 | 0 / 0 | 72 / 12 | 409 / 99 / 99 | 4 / 0 / 19 |
| 940c2635 | 0.62 | 1 | 2,413 / 3,044 / 2,922 (1.26x -> 1.21x) | 64 / 70 / 70 | 0 / 0 | 0 / 0 | 33 / 45 / 45 | 0 / 0 / 0 |
| b48d48f8 | 0.56 | 1 | 5,693 / 7,393 / 7,086 (1.30x -> 1.24x) | 80 / 93 / 93 | 0 / 0 | 51 / 7 | 105 / 65 / 65 | 3 / 84 / 96 |
| 269b802f | 0.50 | 15 | 418 / 501 / 497 (1.20x -> 1.19x) | 27 / 40 / 40 | 0 / 0 | 0 / 0 | 9 / 9 / 9 | 0 / 0 / 0 |
| 3b9d6c2d | 0.50 | 4 | 15,440 / 20,381 / 19,424 (1.32x -> 1.26x) | 130 / 157 / 154 | 0 / 48 | 51 / 7 | 207 / 221 / 199 | 231 / 818 / 844 |
| 8dd8d739 | 0.47 | 6 | 276 / 498 / 491 (1.80x -> 1.78x) | 14 / 20 / 20 | 0 / 0 | 0 / 0 | 3 / 3 / 3 | 10 / 18 / 18 |
| 87bf9e3f | 0.43 | 16 | 785 / 1,497 / 1,484 (1.91x -> 1.89x) | 24 / 22 / 22 | 0 / 0 | 0 / 0 | 6 / 7 / 7 | 0 / 0 / 0 |
| 66081415 | 0.43 | 15 | 10,225 / 11,583 / 11,174 (1.13x -> 1.09x) | 72 / 113 / 113 | 0 / 0 | 0 / 0 | 14 / 7 / 7 | 14 / 0 / 0 |
| 2dc364df | 0.40 | 1 | 1,766 / 2,330 / 2,225 (1.32x -> 1.26x) | 64 / 69 / 69 | 0 / 0 | 0 / 0 | 22 / 36 / 36 | 0 / 0 / 0 |
| 922e1d0e | 0.35 | 1 | 13,449 / 18,551 / 17,962 (1.38x -> 1.34x) | 100 / 108 / 104 | 0 / 0 | 0 / 0 | 24 / 24 / 24 | 4 / 1,119 / 1,073 |
| d0130073 | 0.34 | 4 | 19,855 / 25,713 / 26,431 (1.30x -> 1.33x) | 130 / 161 / 162 | 48 / 48 | 71 / 9 | 285 / 743 / 303 | 210 / 755 / 872 |
| b671c90c | 0.34 | 4 | 17,324 / 22,986 / 22,432 (1.33x -> 1.29x) | 128 / 155 / 152 | 80 / 0 | 55 / 11 | 234 / 327 / 233 | 14 / 572 / 913 |
| eaeb10a2 | 0.34 | 8 | 15,277 / 19,960 / 19,081 (1.31x -> 1.25x) | 131 / 162 / 158 | 48 / 48 | 52 / 7 | 216 / 228 / 208 | 224 / 720 / 866 |
| c519f7a7 | 0.33 | 1 | 165 / 212 / 174 (1.28x -> 1.05x) | 33 / 34 / 34 | 0 / 0 | 0 / 0 | 10 / 10 / 10 | 0 / 0 / 0 |
| 1e1d0a49 | 0.33 | 4 | 16,575 / 22,126 / 21,382 (1.33x -> 1.29x) | 128 / 156 / 154 | 48 / 48 | 55 / 11 | 223 / 312 / 218 | 14 / 682 / 818 |
| 231d2daa | 0.33 | 4 | 19,814 / 25,693 / 26,435 (1.30x -> 1.33x) | 130 / 161 / 162 | 48 / 48 | 71 / 9 | 287 / 742 / 302 | 210 / 759 / 888 |

Sums:

| set | instructions | VGPRs (sum) | programs with scratch | scratch (B) | buffer loads | lane spills | `s_min_u32` |
|---|---|---|---|---|---|---|---|
| 20 hot, before | 228,141 | 2,237 | 8 | 560 | 3,289 | 7,155 | 2,618 |
| 20 hot, after | 223,501 (-2.0 %) | 2,222 | 8 | 528 | 2,141 (-35 %) | 8,011 (+12 %) | 382 |
| 200 random, before | 1,229,313 | 15,338 | 25 | 1,424 | 16,636 | 42,749 | 13,844 |
| 200 random, `TABLE_SLOTS` only | 1,191,255 (-3.1 %) | 15,346 | 34 | 1,968 | 16,634 | 44,611 | 2,067 |
| 200 random, after (both) | 1,193,892 (-2.9 %) | 15,235 | 32 | 1,760 | 13,194 (-21 %) | 45,035 (+5 %) | 2,471 |

Of the 200, 190 changed: 177 with fewer instructions, 13 with more; VGPRs fewer in 34, more in
16; scratch more in 14 (32-80 B, all at the SGPR ceiling), less in 6.

## Fidelity

* Both changes are exact on the console's semantics within the translation's existing
  assumption (a console SGPR is the same in every lane of the host wave). `TABLE_SLOTS` differs
  from the old clamp only for a table within its offset of 4 GiB (garbage on any side).
* Level 1 (`cargo test -p boxon-vkshader`, D3D12 and Vulkan test hosts): all pass, with two new
  tests: `v_readlane_b32_of_a_computed_lane_reads_that_lane` (SGPR lanes, wrap past the wave,
  with and without `UNIFORM_READS`) and `a_tables_views_are_its_own_or_null_past_the_heap` (a
  table inside the heap reads its view; tables past the null run's first slot and far past the
  heap read null, with and without `TABLE_SLOTS`). vkback: `no_entry_takes_the_heaps_null_slot`
  checks the null run against the entries.
* The 220 programs: byte-identical to the baseline with `XUMA_LOWER=5`; the layout contract holds
  on their SPIR-V (`contract_tests` with `VKB_SPIRV_DIR`).
* Not checked: the programs themselves on the GPU (level 2 does not exist); the console | A | B
  picture (needs the run).

## What needs the run

A translator change re-translates and re-bakes everything (the source hash is in the key;
`XUMA_LOWER` is too). Then, at the boat:
1. defaults (new: `XUMA_LOWER` unset = 53) against `XUMA_LOWER=5` (the baseline's translation):
   gpuprof's dispatch class and the hot programs' times, P95/P99;
2. if the net is unclear, each bit alone (`XUMA_LOWER=21`: UNIFORM_READS; `XUMA_LOWER=37`:
   TABLE_SLOTS);
3. a STRICT run (`VKB_STRICT=1`: the lowering is then 52, without NO_DIAG) and the picture sheets.

## Not done

* SGPR pressure (cause 3) and the lane-guard scaffolding (cause 4): measured, not changed.
* The sampler heap's clamp (2,047) per sampler is left as it was (sampler tables are small).
* Wave64 console programs (269b802f, 8dd8d739, 87bf9e3f, 66081415, 922e1d0e, c519f7a7) were
  counted but not studied.
* The RT program f22a76fc (4.15 ms, the largest) is below the console's instruction count; its
  time is the traversal, not the translation's expansion.
