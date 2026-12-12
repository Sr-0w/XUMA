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
