# Translator GPU cost

## Measured from the stores

The old store was `tr-0dcbdd48bcfc8525`. The current store was
`tr-7db8cc5948110798` (translator 15). Both were opened read-only. Entries were
paired by shader hash and push base and ranked by current SPIR-V size. The
historical comparison takes the largest 20 comparable pixel and 20 comparable
mesh translations with source containers present. Counts include every SPIR-V
instruction after the five-word module header, including declarations.

| Stage | Shaders | Old bytes | Current bytes | Old instructions | Current instructions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pixel | 20 | 8,855,588 | 42,138,852 | 468,156 | 2,145,347 |
| Mesh | 20 | 7,419,116 | 27,999,108 | 379,197 | 1,401,175 |
| Total | 40 | 16,274,704 | 70,137,960 | 847,353 | 3,546,522 |

| SPIR-V opcode | Pixel old → current | Mesh old → current |
| --- | ---: | ---: |
| CompositeExtract | 14,893 → 281,610 | 12,551 → 181,680 |
| IAdd | 6,861 → 200,324 | 13,012 → 126,995 |
| Bitcast | 59,020 → 242,017 | 44,472 → 154,513 |
| Select | 31,848 → 171,256 | 42,438 → 156,522 |
| IEqual | 3,208 → 112,197 | 3,262 → 58,096 |
| BitwiseAnd | 4,830 → 93,612 | 6,665 → 65,874 |
| LogicalAnd | 457 → 83,438 | 920 → 46,300 |
| ShiftLeftLogical | 1,380 → 66,364 | 3,395 → 48,631 |
| InBoundsAccessChain | 0 → 60,065 | 451 → 34,534 |
| Load | 12,517 → 70,149 | 13,610 → 39,599 |
| IMul | 1,277 → 45,167 | 5,111 → 20,639 |
| AtomicOr | 8 → 4,289 | 0 → 1,816 |

| Example | Old bytes | Current bytes | Old instructions | Current instructions | Current AtomicOr |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pixel `398971d1` | 370,720 | 1,151,572 | 18,903 | 57,632 | 73 |
| Pixel `9106dcae` | 76,316 | 421,700 | 4,044 | 21,232 | 19 |
| Mesh `5bd95fde` | 79,584 | 242,940 | 4,179 | 12,163 | 0 |

An opcode count measures static code size. Atomic OR also covers atomics
introduced by other instrumentation or requested by the shader. Placed
descriptor decoding emits the tag and kind checks, hashes two key words,
loads four two-word keys, compares both words of each key, and selects the
matching entry and index. In the baseline, the lowering can repeat that
chain across different consumers of the same record. Direct buffer views
also load address, size and shape metadata. The many extracts, bitcasts,
integer operations and loads are consistent with that code. The comparison
also spans conformance fixes and gives no isolated cost per cause.

C7 and C9.4 keep descriptor content stable at the command's queue position.
The native and comparison paths can name already-made views directly. The
render-core design has the same target for all records. While inline records
still require the placed lookup, a later access using the same record can
reuse the descriptor index from an earlier dominating access.

## Changes in translator 16

- The effective use-mark level is zero for `XUMA_RENDER=1`. The setting
  joins the PE fingerprint and the offline `translator.settings` fingerprint,
  with the effective level also stated explicitly in the store contract.
  Vkback continues to request the use bitmap.
- Descriptor records and host table entries are read as integer words. Only
  these immutable reads are eligible for the existing dominator-based value
  numbering across stores or control-flow edges. The lookup shares its
  result when the operands agree. A placed hit still requires the tag, kind
  and both key words to match. The existing miss path and probe order remain
  the same.
- A synthetic shader exercises two live texture samples through one source
  with a control-flow edge between them and both results exported. The tests
  count the emitted atomics, samples and placed probes after DXIL optimisation.

## Fresh offline comparison

A small executable calls the normal `xuma_translate::dispatch` entry point.
Each arm uses the same source containers and the render-core direct descriptor
settings. The converter, pixel push base, title base and root arguments match
`vk-store warm`. The conversion used the installed converter whose identity
matches translator 15's store. Running these arguments on the stored DXIL for
`398971d1` reproduced the stored SPIR-V byte for byte. Fresh baseline output
for that shader also matched the store byte for byte. All 240 ranked baseline
modules matched the stored byte size and opcode histogram individually.

| Stage | Shaders | Before bytes | After bytes | Before instructions | After instructions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compute | 200 | 902,216,916 | 693,862,076 | 45,120,397 | 34,513,808 |
| Pixel | 22 | 43,712,124 | 30,462,640 | 2,224,211 | 1,541,604 |
| Mesh | 21 | 28,242,048 | 22,043,748 | 1,413,338 | 1,096,028 |
| Total | 243 | 974,171,088 | 746,368,464 | 48,757,946 | 37,151,440 |

The full sample covers the 200 largest entries with source containers, the 40
paired pixel and mesh entries, and three named examples. The measurement
manifest in scratch has size and instruction counts per shader. It also has
per-opcode counts for every arm that translated that shader. Across the 243
modules, the patch removes 227,802,624 bytes (23.4%) and 11,606,506
instructions (23.8%).

| Example | Before bytes | After bytes | Before instructions | After instructions | AtomicOr before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pixel `398971d1` | 1,151,572 | 929,680 | 57,632 | 46,200 | 73 → 0 |
| Pixel `9106dcae` | 421,700 | 303,560 | 21,232 | 15,240 | 19 → 0 |
| Mesh `5bd95fde` | 242,940 | 187,908 | 12,163 | 9,437 | 0 → 0 |

## Attribution of historical growth

The matched pixel and mesh groups use an ordered series of changes. Each row
reports the reduction from the preceding arm. Descriptor records and other
immutable table reads are shared in the record arm. The final arm also shares
the four placed key probes, their comparisons, and the index resolution that
depends on them.

### Pixel

The historical increase was 33,283,264 bytes and 1,677,191 instructions.

| Cause or residual | SPIR-V bytes | Share of byte growth | Instructions | Share of instruction growth |
| --- | ---: | ---: | ---: | ---: |
| Use marks | 2,441,744 | 7.3% | 131,386 | 7.8% |
| Integer descriptor reads | 1,709,360 | 5.1% | 106,886 | 6.4% |
| Record and other table-read reuse | 5,329,216 | 16.0% | 262,907 | 15.7% |
| Placed-probe reuse | 3,429,132 | 10.3% | 164,004 | 9.8% |
| Remaining growth over the old store | 20,373,812 | 61.2% | 1,012,008 | 60.3% |

### Mesh

The historical increase was 20,579,992 bytes and 1,021,978 instructions.

| Cause or residual | SPIR-V bytes | Share of byte growth | Instructions | Share of instruction growth |
| --- | ---: | ---: | ---: | ---: |
| Use marks | 2,024,648 | 9.8% | 104,124 | 10.2% |
| Integer descriptor reads | 809,056 | 3.9% | 50,651 | 5.0% |
| Record and other table-read reuse | 3,037,704 | 14.8% | 146,807 | 14.4% |
| Placed-probe reuse | 271,860 | 1.3% | 13,002 | 1.3% |
| Remaining growth over the old store | 14,436,724 | 70.1% | 707,394 | 69.2% |

Largest remaining opcode increases in either group, comparing the optimised
arm with the old store.

| SPIR-V opcode | Pixel old → after | Mesh old → after |
| --- | ---: | ---: |
| CompositeExtract | 14,893 → 181,525 | 12,551 → 135,241 |
| IAdd | 6,861 → 126,615 | 13,012 → 93,307 |
| Select | 31,848 → 139,944 | 42,438 → 134,096 |
| BitwiseAnd | 4,830 → 72,603 | 6,665 → 53,152 |
| IEqual | 3,208 → 71,565 | 3,262 → 42,612 |
| Bitcast | 59,020 → 108,438 | 44,472 → 87,053 |
| LogicalAnd | 457 → 49,705 | 920 → 31,797 |
| ShiftLeftLogical | 1,380 → 43,222 | 3,395 → 37,013 |
| ULessThan | 245 → 35,464 | 457 → 29,443 |
| InBoundsAccessChain | 0 → 37,150 | 451 → 24,410 |

The remaining work includes separate lookups in sibling control-flow blocks
when no equivalent lookup dominates both. Each remaining placed lookup reads
all four keys, including on the ordinary entry path, and direct buffer views
still decode their address and shape metadata. The opcode comparison also
includes the conformance changes between stores. Their individual costs
remain unmeasured. Making every record name an entry would remove the placed
path from the renderer's shaders.

## Validation

- The four-job release build succeeded. The CPU unit pass ran 337 tests
  successfully, including both new regressions and the corpus parser. It
  left 11 ignored and filtered 66 for device-dependent or separately run
  checks.
- CPU corpus translation ran under both host conventions and again with
  the render-core settings. Each pass translated 95 of 96 cases, with the
  existing `wave/prefix products` refusal.
- `xuma-translate` passed all five tests.
- With GPU backends enabled, the unit suite passed 402 tests and ignored 11.
  It ran in two windows to respect the three-minute GPU lock limit.
- GPU conformance ran after `BENCH.lock` cleared. It reported 86 passing
  cases and ten existing exceptions, covering structured views in the D3D12
  test host, Vulkan ray queries, and `wave/prefix products`. It reported
  zero new failures.

The campaign measured offline code size and instruction counts. The
integrator owns the bake, the `xuma-warm` profile selection, and the frame-time
and fidelity measurements.

## Where the remaining pixel instructions come from

The first v16 result for the 20 matched pixel shaders still had 166,632 more
`OpCompositeExtract`, 119,754 more `OpIAdd` and 108,096 more `OpSelect`
instructions than the old store. To trace them, the offline analysis followed
value IDs through the converter's address sequence and through the operands of
selects in those same modules. These are counts of the recognised patterns.

| Pattern in the first v16 pixel cohort | Count | Source and invariant | Opportunity |
| --- | ---: | --- | --- |
| Wide title-address sequence | 12,237 | `slot_record_at` and the by-address memory paths pass a low and high byte coordinate to `Shader::op`. The converter's `build_physical_pointer_address_for_raw_load_store` calls `emit_u32x2_u64_add`. C2 requires the address to be `bias + a`. | Every matched bias has low word zero and high word `0x2000`. Adding the bias needs only the high-word addition and packing the two words. The converter can avoid the generic low-word carry path for this constant. |
| Extracts and adds inside those sequences | 73,422 extracts, 24,474 adds | The two converter helpers extract the base words, unpack the low add and carry, pack an intermediate pair, then unpack it again to add the high coordinate. The sequence accounts for 44% of the net extract increase and 20% of the net integer-add increase. It occurs zero times in the old cohort. | The generic sequence is needed for an arbitrary bias. The aligned constant case belongs at the converter's wide-root address builder. |
| Data components extracted from the corresponding wide loads | 33,021 extracts | `slot_record_at` extracts descriptor words and `exact_dwords` extracts the dwords that cover the requested byte range. C7 requires exact bytes, including for a view beginning inside a dword. | The load's extra surrounding dword can be skipped when the byte address is provably aligned. The retained components carry actual descriptor or buffer values. |
| Address adds feeding a recognised window check | 5,281 adds | `slot_record_at`, `constant_by_address` and `direct_memory` add a byte offset to an address. The low word can overflow into the high word. This carry is distinct from the converter's add of the aligned bias. | Dynamic offsets still need the carry where wrap is possible. The split address and size encoded in an immutable record can be decoded before the access-specific work and reused. |
| Paired selects feeding a wide address under a recognised window check | 10,582 selects | `slot_record_at` and `memory` substitute the null address outside the 37-bit window. This prevents a read outside the buffer. A 47-bit inline record also needs to reject high bits before the 40-bit address path can truncate them. See C2, C7 and the out-of-window cases in [pass-b.md](pass-b.md). | The slot check can directly compare the full high word with 32. In-range high words already fit the eight-bit mask used by the old test. The null substitution stays. |
| Aligned-value selects in the unaligned reconstruction | 11,798 selects | `exact_dwords` formerly selected the unshifted word after constructing the two-word result. C7 requires the same result at each of the four byte alignments. | A bitfield insert with width zero preserves the input word at alignment zero. The same operation combines the two words at the other three alignments. |
| Descriptor-table arithmetic | 20,221 table-base adds and 14,106 probe-step adds | `direct_index` computes the four scattered key positions and `decode_direct_view` adds the offsets of the entry and shape tables. The offsets and probe order agree with the host's C7 table layout. | A still-live lookup needs those positions. Reusing the whole lookup eliminates the arithmetic. A direct-handle record avoids the probe sequence entirely. |
| Descriptor kind and hit selection | 13,643 kind selects and 18,808 key-hit selects | `direct_index` and `decode_direct_view` use the tag, kind and key comparison to choose the entry, placed view or fallback. The 18,808 key-hit selects are four per 4,702 lookup sequences. | The choices are required while those record kinds share the same interface. Repeated equivalent lookups remain shareable wherever their definitions dominate. |
| Complete-dword selection after reconstructed reads | 11,798 selects, including 3,868 distinct adds into recognised end-offset comparisons | `constant_by_address` and `direct_load` put zero in a component outside the view. C7 and the raw- and constant-buffer tests require that result. | Keep the zero selection. A raw load can compute the remaining size once instead of adding and checking every dword's end offset. |

The wide-load payload extracts are a count within the v16 title-memory path.
The old shader could load equivalent values by another path, so this number
is separate from the net increase in extracts.

DXIL disassembly identifies the records behind that load cost. The pixel
cohort has 24,923 raw reads of the host's t255 tables and 45,144 DXIL
extracts from them. The lookup arguments identify 18,808 placed-key reads
and 4,702 selected-index reads in `direct_index`. The remaining 1,413
inputs are addresses, sizes and shape rows in `decode_direct_view`. There
are also 15,843 extracts from 5,281 slot-record reads and 17,931 from title
data reads. The old cohort has 5,470 extracts from raw heap loads. The
texture sample count is 4,119 in both cohorts and the extracts from those
samples total 6,579 in each. The heap constant-buffer extracts change from
6,242 to 6,328. These counts locate the extra raw reads in descriptor and
memory lowering, with only a small increase in the constant-buffer heap arm.
Each table load that resolves a live view serves C7. Repeating the lookup
after a branch where the previous result has no dominating definition is
the remaining opportunity on the translator side.

The buffer view also checks how much of a load is inside the view. C7 requires
a complete dword for each result and a complete range for a store. The tests
`direct_raw_buffers_are_read_and_written_by_address_from_their_records` and
`direct_constants_named_whole_are_read_by_address_within_their_size` exercise
partial reads, inline constants, placed views, nulls and heap fallback. A
single remaining-byte calculation can serve all the results of a raw load.
It also preserves the rule that a wide access cannot wrap back into the view.

The per-lane constant-buffer guard that redirects inactive lanes to row zero
serves `a_masked_constant_buffer_load_does_not_index_with_a_lane_left_out`
and `mem/constant buffers`. It stays. The loop region serves
`a_lane_read_in_a_loop_reads_lanes_that_left_it` and `wave/prefixes and lanes`.
Half rounding serves `a_float_converts_to_16_bits_to_nearest_even` and the
half cases in `conv`. Those algorithms and the spilled-root handling stay.
The historical conformance audit measured a 1.9% DXIL increase for the
translations changed by its whole pass. Its denominator is different from
these 20 SPIR-V modules. [Conformance regressions and attribution](shader-conformance.md)

The inline constant path now decodes the size and high address word before
the two arms. The existing value numbering can share that decode when
the same record dominates a later access. A single conditional and join
carry the values from the inline load or the heap load. The heap arm keeps
the masked-index rule. Unaligned dwords use integer loads and the DXIL
bitfield insert, with a direct read of just the requested words if known
bits prove alignment. [DXIL bitfield insert](https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/DXIL.rst#bfi)

### Before and after this address pass

Both arms use the same 243 containers, direct-descriptor settings, converter
and shader push bases as the first pass. The before arm is the recorded,
fresh translation of the committed v16 code. The after arm translated and
converted all 243 containers, with no translation failures. Both arms
declare translator version 16.

| Cohort | Shaders | Before bytes | After bytes | Before instructions | After instructions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compute | 200 | 693,862,076 | 676,150,352 | 34,513,808 | 33,132,794 |
| Pixel | 22 | 30,462,640 | 29,379,048 | 1,541,604 | 1,467,379 |
| Mesh | 21 | 22,043,748 | 21,675,504 | 1,096,028 | 1,061,785 |
| Total | 243 | 746,368,464 | 727,204,904 | 37,151,440 | 35,661,958 |
| Matched pixel | 20 | 29,229,400 | 28,178,524 | 1,480,164 | 1,408,368 |
| Matched mesh | 20 | 21,855,840 | 21,489,192 | 1,086,591 | 1,052,565 |

No shader in the sample increased in byte size or instruction count. The
paired pixel group sheds 1,050,876 bytes and 71,796 instructions, or 5.2% of
the remaining byte growth and 7.1% of the remaining instruction growth over
the old store.

| Opcode in the matched pixel group | Old store | First v16 pass | Address pass |
| --- | ---: | ---: | ---: |
| CompositeExtract | 14,893 | 181,525 | 181,525 |
| IAdd | 6,861 | 126,615 | 122,835 |
| Select | 31,848 | 139,944 | 127,754 |
| Bitcast | 59,020 | 108,438 | 90,507 |
| BitFieldInsert | 0 | 0 | 11,798 |
| Phi | 49,969 | 63,386 | 57,058 |
| BranchConditional | 9,641 | 15,845 | 12,754 |

The trace recognises the same 12,237 wide-address sequences, 33,021
wide-load components and 10,582 window selects after the pass. It finds
zero unaligned-word selects and zero adds in the previously recognised
end-offset checks. All 11,798 complete-dword selects still have a zero
arm. Integer loads remove 17,931 pixel bitcasts. Sharing inline metadata
and emitting one conditional per inline/heap choice reduces the branch
and phi counts. The remaining extract growth calls first for the aligned
bias specialisation in the converter. The descriptor-table reads also
remain a separate cost until their address and view records can be reused
or named more directly.

The per-shader before/after byte and instruction counts are in
`translator-cost-scratch/v16-address-cost.tsv`. Opcode histograms and
pattern counts are in scratch alongside the converted modules.

### Address-pass validation

- The CPU unit pass ran 337 tests successfully, including the two
  descriptor regressions from the first v16 pass. Device tests were
  filtered during the warm lock. The 96-case corpus was checked with the
  standard host settings and with render-core direct descriptors. Both
  translated 95 cases and reported the known `wave/prefix products` refusal.
- `xuma-translate` passed five tests. The resulting area and version
  fingerprints still describe the new shader source with version 16.
- Once the warm lock cleared, the Vulkan test host passed all three
  focused regressions. These covered all four alignments for an inline
  constant view, raw range and wrap checks, and lane-specific placed
  buffer reads and stores.
- The full GPU conformance run reported 86 passing cases, the same ten
  established exceptions, and zero new failures. The GPU lock was
  released after the run.

Frame time and fidelity in the title remain integration measurements.
The aligned-bias change follows in the converter (next section). The
renderer's all-entry descriptor target would remove the remaining
placed-table route at its source.

## Converter: the title base added as constants

Every access through the wide root space (the title space, C2) adds a
64-bit byte offset to the title base. The base is a constant of the shader
(`--title-base`, `0x200000000000` in a run). The converter used to build it
as a vector, extract its words, add the low coordinate with a carry,
rebuild a vector, extract it again and add the high coordinate: six
extracts, an add with carry, two adds and two constructs per access.
`emit_wide_root_address` (in `xuma.patch`) now adds the base's words as
constants: a zero low word passes the low coordinate through (adding zero
never carries), a zero high word adds nothing. A run's base leaves one add
(high coordinate + `0x2000`) and one construct. A base with a non-zero low
word keeps the add with carry; its high sum is the same sum in another
order, modulo 2^32.

Console semantics checked on the reference disassembly of a vertex, a
pixel, a compute and a mesh program (`88b52b58`, `398971d1`, `f133e35e`,
`5bd95fde`): the descriptors and tables are read by `s_load_dwordx4/x8`
from a 64-bit SGPR pair whose high word the code sets to zero
(`s_mov_b32 s57, 0` after `s_mov_b32 s56, s9`, s9 the user SGPR of the
table parameter, as in the translation's user data). The translation reads
the same title address through the wide root; the SPIR-V of the same
access in `88b52b58` goes from `(0 + lo, 0x2000 + carry + hi)` to
`(lo, hi + 0x2000)`. The user data, root views and outputs are the
translator's and do not change: across the 243 sampled modules and 30
large vertex programs (273 modules), the only opcode changes are 6
extracts, one add with carry, one add and one construct per site
(365,650 sites), and every module passes `spirv-val`.

| Cohort | Shaders | Before bytes | After bytes | Before instructions | After instructions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compute | 200 | 676,150,352 | 616,661,252 | 33,132,794 | 30,158,339 |
| Pixel | 22 | 29,379,048 | 27,075,948 | 1,467,379 | 1,352,224 |
| Mesh | 21 | 21,675,504 | 19,830,864 | 1,061,785 | 969,553 |
| Total | 243 | 727,204,904 | 663,568,064 | 35,661,958 | 32,480,116 |
| Matched pixel | 20 | 28,178,524 | 25,975,864 | 1,408,368 | 1,298,235 |
| Matched mesh | 20 | 21,489,192 | 19,661,292 | 1,052,565 | 961,170 |
| Vertex (30 largest) | 30 | 22,861,240 | 20,681,080 | | |

The same DXIL feeds both arms (translator 16, render-core settings); only
the converter differs. The before arm reproduced the recorded totals of
the address pass byte for byte. No module grew. In the matched pixel
group the pass removes exactly the 73,422 extracts and 12,237 sequences
traced above. Since the old store's 8.9 MB, the 243 modules went from
974 MB to 664 MB over the three passes.

Tests: the CPU unit pass (337), the 96-case corpus under both settings
(95 translate, the known `wave/prefix products` refusal), `xuma-translate`
(5), the GPU unit suite (402) and GPU conformance (86 pass, the same ten
known exceptions, no new failure), all with the new `dxil-probe`
(`XUMA_DXIL_PROBE`). The Vulkan test host's title base has a non-zero low
word (`0x200b40000`), so the GPU runs exercised the carrying branch; the
zero-low-word branch is proven by the addition itself and by the opcode
check above.

## Growth from the old store, by feature

The old store's translations are reproduced by today's translator with
direct descriptors off and the 16-bit rounding fix left out, converted by
today's converter: all 43 historical entries match in size and opcode
histogram, 36 byte for byte. Each feature is then switched off in turn
from the current render-core translation (a scratch build reads the
switches; nothing of it is committed): placed lookups, then by-address
views, then the slot record and entry index (`XUMA_DIRECT_DESC` off),
then the conformance fixes (`XUMA_CONF_WITHOUT`). The rows add up to the
whole growth.

| Feature | Pixel bytes (20) | Pixel instructions | Mesh bytes (20) | Mesh instructions | Required by | What could still go |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Placed lookups (`direct_index` probes) | 8,258,576 (48.2%) | 399,784 | 4,172,100 (34.1%) | 201,975 | C7: a placed record (the title's streamed textures) names the view the renderer made for its content; `direct_lanes_load_and_store_by_address_through_the_view_their_arm_chose`, `desc` cases | All of it once every record names an entry (the renderer's all-entry target). Until then: lookups in sibling blocks without a dominating one, and the four key loads on the entry path. |
| By-address buffer views (`direct_view`) | 2,673,156 (15.6%) | 122,075 | 4,426,292 (36.2%) | 203,759 | C7 exact bytes and bounds; `direct_raw_buffers_are_read_and_written_by_address_from_their_records`, `direct_constants_named_whole_are_read_by_address_within_their_size`, `mem` cases | The per-dword end checks where alignment and size are known; shape decoding shared across blocks. |
| Slot record read and entry index | 6,136,492 (35.8%) | 305,548 | 3,584,380 (29.3%) | 173,205 | C7, C9.4: descriptor content at the command's queue position, read on the GPU instead of the slot mirror the render core removed | The window check and record decode where a dominating read exists; the record of a table read at a constant offset could be read once per table. |
| 16-bit rounding to nearest even | 52,052 (0.3%) | 2,672 | 59,404 (0.5%) | 3,034 | `conv/half arithmetic`; `a_float_converts_to_16_bits_to_nearest_even`, `a_16_bit_sum_rounds_to_nearest` | A native 16-bit conversion with round-to-nearest-even float controls, where the driver honours them. |
| Masked constant-buffer rows, loop regions, mesh lanes, spilled user data | 0 | 0 | 0 | 0 | `mem/constant buffers`, `wave/prefixes and lanes`, the mesh cases, the spill cases | Nothing to remove: no change in these programs. |
| Total growth | 17,120,276 | 830,079 | 12,242,176 | 581,973 | | |

Old store: pixel 8,855,588 bytes and 468,156 instructions; mesh 7,419,116
and 379,197. Today: pixel 25,975,864 and 1,298,235; mesh 19,661,292 and
961,170. The placed lookups are mostly integer adds, extracts, compares,
selects and two multiplies per hash (14,106 lookups left in the pixel
group, 7,125 in the mesh group); the views and the record path are mostly
selects, masks, adds and unsigned compares (window and size checks). Use
marks are no longer in the render-core translation; with them (vkback,
`XUMA_MATTRACK_SPV=1`) the slot path would add 1,662,204 pixel bytes.

Direct descriptors are therefore over 99% of the remaining growth, and the
placed lookups alone a third to a half of it. The structural removal is on
the renderer's side (records that name entries); the translator-side
remainders are the sharing listed in the last column.
