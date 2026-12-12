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
  with a store between them. The tests count the emitted atomics, samples
  and placed probes after DXIL optimisation.

## Remaining verification

The offline corpus is staged in scratch using the same
`<stage>-<hash>.bin` input convention as `vk-store warm`. It includes the
largest 200 rows with a container and the 40 historical pairs. These 240
current modules occupy 972,354,876 bytes and contain 48,666,919 SPIR-V
instructions. A per-shader and per-opcode historical manifest was generated
in scratch. Running the production `dxil-probe` arguments on the stored
DXIL for `398971d1` reproduced its stored SPIR-V byte for byte. Re-translating the corpus before and after the patch and running
the test suites are pending while the benchmark lock is held.

Lookups in sibling control-flow blocks can still have separate copies when
no earlier matching lookup dominates them. Each remaining placed lookup
still reads all four keys, including on the ordinary entry path. The
render-core target of making every record name an entry would remove that
path at its source. Fidelity and GPU frame time need the integrator's run.
