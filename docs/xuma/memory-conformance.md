# Memory and synchronisation conformance (branch `xuma/memory-conformance`)

The permanent conformance suite of XUMA's memory model and what it found. CPU only, independent
of any title, reproducible. It changes with the code.

## How to run

```
cd runtime/greenfield
cargo test --release -p umem --test conformance
```

* Every generative test runs a fixed list of seeds; a failure prints the seed, the step, the last
  operations and the command that reruns it.
* `XUMA_CONFORMANCE_SEED=0x1234[,0x5678]`: these seeds instead of the fixed ones.
* `XUMA_CONFORMANCE_RUNS=n`: `n` more seeds drawn from the clock (printed on failure).
* `XUMA_CONFORMANCE_STEPS=n`: steps per seed.

## Coverage

| Part | Files (`umem/tests/conformance/`) | Checked against |
|---|---|---|
| Page ledger (C0) | `ledger_model.rs`, `ledger_tests.rs` | A model of pages by physical identity (a birth no other page has), of what each address shows, of the extents and of every transition. Generated calls of every writer (the title's allocate, free, map, unmap; umem's publications of title views and of committed memory; the extents), valid and refused; after each call the return value, every transition (order, generation, stream position) and the whole state are compared. Also run from a ledger whose numbers ran out (numbers taken from the free runs). |

## Defects found and fixed

| # | Defect | Root cause | Test | Fix |
|---|---|---|---|---|
| D1 | A page number past the title's 21 bits could be given out once the low numbers are all taken | `Ledger::take` counted committed memory's internal numbers (above the limit) among the used ones, so a free run could end past the limit | none (needs 2^21 live pages; hardening) | only the title's numbers are counted |
| D4 | A free naming a page twice panicked under the ledger's lock; a free of a page freed already and still shown made a second `Freed` for its views | `free_any` checked that each number was known, not that the title still owned it nor that it was named once; the list is the title's | `a_free_naming_a_page_twice_or_a_freed_page_is_refused_whole`, the generated runs | refused whole (`UnknownNumber`), nothing changed |
| D5 | `split_extent` with a cut outside the extent made the extent grow or move to the cut's bounds, over addresses showing nothing | the empty intersection was not handled (`cut_extent` did) | `a_split_outside_the_extent_changes_nothing`, the generated runs | nothing changes |
| D6 | `show_extent` over a backing no page has recorded the extent over an address showing nothing (the ledger's own check failed after a refused page) | pages were shown one by one and the refusals returned beside a recorded extent | `an_extent_over_an_unknown_backing_is_refused_whole`, the generated runs | refused before anything changes; the signature returns the freed backings only (xmem's caller follows) |
| D7 | A refused `show_committed` (unaligned address) left a committed page in the ledger, shown nowhere | the page was made before the address was checked | the generated runs (`17 pages, the model holds 16`) | the address is checked first |

New in the ledger: `Page::born` and `Transition::born`, a page's birth (a count no other page
has). Numbers are given out again once the title's 21 bits ran out (after 2^21 pages allocated,
128 GiB of allocations: reachable in a long session), backings at every free. A consumer that must
know "the same page" compares births.

## Coordination

* xmem (`crates/boxon-hle/src/modules/vk_hle/xmem.rs`): `view_insert` follows `show_extent`'s new
  return value (one line).
