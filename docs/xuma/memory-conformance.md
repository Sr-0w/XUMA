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
| Derived registry (C1, C5, C8) | `derived_tests.rs` | A title that maps, remaps, aliases, recycles, frees and writes its pages while it runs ahead of the renderer, and an owner that registers objects (strict, over holes, behind pending changes), reports writes and advances its position. The model keeps what each address showed at the owner's position by physical identity, and the physical bytes of each write. Checked at every advance: the set of objects told `Mapping` is exactly the set whose memory changed; an object registered before a write of its bytes is told (no missed content), one told was reached by a write, the cause is the strongest writer, `whole` only when exact writes cover every byte; `pending_over`, `backings_at_position`, `other_addresses_at_position`; the registry's own indexes. Also run with page numbers reused. |
| Batch front (streaming.md 2, 5) | `derived_tests.rs` (`batched_...`) | Copies added and cancelled between settles while the generated world runs: one arm call per settle, made before any registration, with the releases first; the copies it registers behave as copies registered one by one. |

## Defects found and fixed

| # | Defect | Root cause | Test | Fix |
|---|---|---|---|---|
| D1 | A page number past the title's 21 bits could be given out once the low numbers are all taken | `Ledger::take` counted committed memory's internal numbers (above the limit) among the used ones, so a free run could end past the limit | none (needs 2^21 live pages; hardening) | only the title's numbers are counted |
| D4 | A free naming a page twice panicked under the ledger's lock; a free of a page freed already and still shown made a second `Freed` for its views | `free_any` checked that each number was known, not that the title still owned it nor that it was named once; the list is the title's | `a_free_naming_a_page_twice_or_a_freed_page_is_refused_whole`, the generated runs | refused whole (`UnknownNumber`), nothing changed |
| D5 | `split_extent` with a cut outside the extent made the extent grow or move to the cut's bounds, over addresses showing nothing | the empty intersection was not handled (`cut_extent` did) | `a_split_outside_the_extent_changes_nothing`, the generated runs | nothing changes |
| D6 | `show_extent` over a backing no page has recorded the extent over an address showing nothing (the ledger's own check failed after a refused page) | pages were shown one by one and the refusals returned beside a recorded extent | `an_extent_over_an_unknown_backing_is_refused_whole`, the generated runs | refused before anything changes; the signature returns the freed backings only (xmem's caller follows) |
| D7 | A refused `show_committed` (unaligned address) left a committed page in the ledger, shown nowhere | the page was made before the address was checked | the generated runs (`17 pages, the model holds 16`) | the address is checked first |
| D2 | A page that took the number of a page that left, shown at the same address between two positions of the owner, read as "the same page": the object made from the first one stayed valid over other bytes | the registry compared page numbers; numbers are given out again once the title's 21 bits ran out (2^21 pages allocated) | `a_page_with_the_number_of_one_that_left_is_another_page`, the generated runs past the limit | the registry compares births |
| D3 | A page the title freed, hidden and shown again at its address between two positions, left the objects made from it valid (reachable without number reuse: the generated runs on a fresh ledger hit it) | only the last change of an address in a batch was looked at; the `Freed` before it was lost | `a_freed_page_shown_again_at_its_address_is_a_change`, the generated runs | the pages freed in the batch are kept; an address that shows one changed |
| D8 | `backings_at_position` answered `None` (or another page's backing) for a page that left the ledger after the owner's position | the backing was looked up by number in the ledger as it is now | `the_backing_of_the_position_is_that_of_a_page_gone_since`, the generated runs (every seed) | the pending change carries the backing |
| D9 | **A reported write was not told to an object** made from the page through a view that was hidden when the write was reported and shown again (same page) before the owner's next position: the copy kept old bytes for good | a write was expanded, at its report, to the addresses showing the page then; objects were matched by address | `a_write_reaches_the_object_at_a_view_hidden_and_shown_again`, the generated runs | a write names the physical page (birth) and the offset; objects are found by the page they were made from when the write is applied (`by_page`), at any address. Holes (no page): by address, as before |

New in the ledger: `Page::born` and `Transition::born`, a page's birth (a count no other page
has). Numbers are given out again once the title's 21 bits ran out (after 2^21 pages allocated,
128 GiB of allocations: reachable in a long session), backings at every free. A consumer that must
know "the same page" compares births.

## Mechanisms rewritten, and their cost

* **Registry, pending changes indexed** (`derived.rs`). What an address or a page was at the
  owner's position (`seen`, `views_at_position`, `pending_over`, the "registered behind" count)
  scanned every pending change, for every page of every registration and write: with the title
  thousands of transitions ahead (scene loads), a registration cost pages x pending. Two indexes
  (`pending_at` by address, `pending_of` by page) make each lookup O(1); the first pending change
  leaves all three together.
* **Registry, one batch applied in linear time.** `apply` looked every written object up in
  vectors (told, going, strongest writer): quadratic in the writes of a batch. Hash sets and one
  record per object.
* **Writes by physical page** (D9): one pending record per page written, instead of one per view
  of the page; no view list is read at the report.
* **Batch front** (`umem/src/regbatch.rs`): `Batch::add / cancel / release_guard / settle`. One
  arm call and one registry round per settle, instead of one of each per texture on the
  renderer's thread (vk309: 123 us and 46 us a texture; with the render core, scene loads held the
  renderer past the title's frame watchdog). See "What the main agent integrates".

## Coordination

* xmem (`crates/boxon-hle/src/modules/vk_hle/xmem.rs`): `view_insert` follows `show_extent`'s new
  return value (one line).
