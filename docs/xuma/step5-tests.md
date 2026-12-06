# Remediation step 5: tests through the real entry points on the pool path (2026-12-06)

Step 5 of [remediation.md](remediation.md), for the audit's P1-15 ("the tests do not exercise the
production memory path") and the tests the audit asks of P0-1, P1-12 and P1-13
([audit-independent/report-phase1.md](audit-independent/report-phase1.md)). Branch
`xuma/step5-tests` (from `vulkan/xmem-windows` 831988bf). RX 7800 XT, AMD Windows driver, release
builds, no game run in progress while the tests ran (two game runs started during the work: every
test run waited for them to end; one compile overlapped the start of the first one).

## 1. The harness: the game's path, no test branch

* **The gate is gone.** boxon-hle `umem::enabled()` returned `false` under `cfg!(test)`, so every
  xmem test took the section path production uses only as the fallback of P1-12. It is removed: tests
  bring umem up exactly as the game does (the first physical allocation calls `OP_INIT` through
  `boxon_gpu_vk::unixgate`, the in-process bridge on Windows, which makes umem's `Memory` on a real
  device, its bind sender and its pool). No test-only branch replaces it. The xmem unit tests now run
  on the pool path; `physical_pages_are_umems_pool_pages` fails if a page is section-backed or umem
  does not map the view.
* **Integration tests of the crate** (`crates/boxon-hle/tests/`, one process per file): they call the
  title's entry points as the title does (`XMemAllocatePhysicalPages`, `XMemMapPhysicalPages`,
  `XMemMapPhysicalPagesScatter`, `XMemFreePhysicalPages`) and the page-mapping copies as the queue's
  `CopyPageMappings` does (`xmem::map_alias`, `xmem::map_aliases`). `common/mod.rs`'s `Harness`
  checks first that the pages are umem pool pages (a test on another path fails at once).
* **Four views of every title address** (`common::four_views`, the audit's P0-1 test):
  1. the page ledger: per-page index (`shown_at`), extents (`extent_at`), `Ledger::check`;
  2. Windows: `VirtualQuery` (a CPU view is committed mapped memory; a GPU-only space keeps its
     placeholder);
  3. umem's lookup: `Memory::backing_of` (identity: two addresses have the same backing exactly when
     the ledger names the same page);
  4. the GPU: the page read back through the title window (`OP_GPU_COPY` through the same transport,
     a GPU copy from the title window into committed umem memory).
  Every physical page carries a stamp naming its number (first and last 8 bytes, written through a
  CPU view of the title's), so a view that shows *a* page but not *the* page the ledger names is caught
  on the CPU and on the GPU. Rule-32 errors are counted through `umem::loud::total()` and
  `boxon_hle::loud::total()` (two accessors added).
* **What it needed in production code**: `vkback_bridge::memory()` (the bridge's `Memory`, for the
  lookup), `loud::total()` (umem and boxon-hle) and the fault injection point below. Nothing that
  changes behaviour.
* **Fault injection (P1-13)**: `umem::osfault` at the OS boundary, in `os_win.rs`, in place of the
  result of `MapViewOfFile3` (each 64 KiB view) and `UnmapViewOfFile2` (each view taken away): "the
  n-th next call of this kind fails" with the host's out-of-resources error. Why there: the OS cannot be
  made to refuse these calls on a valid placeholder from outside (umem's T10 injects only what can be
  made from outside), and at the call's own result everything above it (umem's books, the bridge,
  xmem, the ledger) runs exactly as when Windows refuses; the call's real error path is the one taken.
  Always compiled (the binary tested is the binary shipped), one relaxed load per call when disarmed,
  armed by nothing in production. Not covered: `vkQueueBindSparse` failures, chunk allocation failures
  (umem T10's list), xmem's own `VirtualFree` splits.

## 2. Tests added and results

`cargo test --release -p boxon-hle --test xmem_pool <name>` (each in its own process: a failing test
leaves the process-wide ledger broken, which the next test of the process would report),
`--test xmem_pool_pressure -- --test-threads=1`. Before this step none of these existed and no test
reached the pool path from the HLE entry points.

| Test | What it proves | Result |
|---|---|---|
| xmem unit tests (23 + `physical_pages_are_umems_pool_pages`) | the existing remap/alias/partial-failure/content cases, now on the pool path | **pass** (before: pass on the section path) |
| `p0_1_random_mapping_calls_keep_the_four_views_equal` | P0-1: 3 seeds x 250 random map/unmap/scatter/copy/batched copy/free/allocate calls over a CPU space and a GPU-only space; after every call the four views agree with each other and with the model, no rule-32 error | **fails, defect D1** (seed 0x5eed0001, step 23). With frees limited to pages shown nowhere (exploratory local run, not committed) all 750 steps pass: D1 is the only disagreement found |
| `a_split_view_keeps_the_freed_page_it_still_shows` | D1 alone, deterministic | **fails, defect D1** |
| `p1_13_a_host_failure_midway_leaves_the_views_equal_or_is_loud` | P1-13: 6 transitions (remap inside a view, unmap of part of a view, map into empty slots, scatter, copy, batched copies) x the n-th `MapViewOfFile3` / `UnmapViewOfFile2` failing (39 cases); after each, the views agree or a rule-32 error was raised | **fails, defects D2 and D3**: 11 of 39 cases leave the views apart silently; 19 are loud (7 of them with the views apart: loud, not atomic); 9 agree with nothing raised |
| `title_threads_map_while_the_gpu_and_cpu_read` | C0/T9 through the entry points: two title threads map, unmap and scatter (~175,000 calls in 3 s) while a GPU reader reads every slot through the title window and a CPU reader reads the stable slots in place | **pass**: stable slots always their page (GPU and CPU, ~4,300 GPU and ~670 M CPU reads), changing slots one of their pages or zero, no fault, views agree at the end, no rule-32 error |
| `recycling_a_page_under_unfinished_gpu_work_is_a_rule_32_error` | C0 in-flight check (step 2) through the entry points: free + remap, unmap, scatter, copy over, remap of the view, with the renderer's notes recorded, submitted, completed | **pass**: one hit per call while recorded or submitted, none once completed, views agree after each |
| `p1_12_freed_pages_are_recycled_page_by_page` | P1-12: 1024 pages, free the odd ones, 512 single allocations take the freed pool pages | **fails, defect D4**: 0 of 512 take a freed page; 255 take a new 64 MiB range each, 257 are left on sections |
| `p1_12_an_allocation_past_the_pool_is_refused_or_loud` | P1-12: past the pool's offsets (256 single-page calls) the call is refused or rule-32 | **fails, defect D4**: call 256 succeeds on a section, no rule-32 error |
| `pool_chunks_are_accounted_and_vram_spills_at_its_cap` | umem's existing books under pressure: a chunk shown for the CPU is held as GTT and released with its allocation; write-combined chunks go to VRAM up to the 3.5 GiB cap, the next spills (counted) and every page keeps its bytes on CPU and GPU | **pass** (VRAM 0 -> 3584 MiB over 56 chunks, spill at chunk 56) |
| boxon-gpu-vk `queue::tests::t13_present_returns_within_the_swap_depth` | T13 on the real gate (`present_gate`) instead of vkback's model: a title that never waits stays within the swap depth of a renderer publishing completed frames | **pass** (before: only the ignored model existed) |

## 3. Defects found (implementation, not tests)

* **D1 (P0-1): splitting a view loses the freed pages it still shows.** A page the title freed stays
  shown until unmapped (`FreedShown`). When a call changes another page of the same view, xmem's
  `unmap` hides the whole view in the ledger (`view_remove` -> `hide_extent`: the freed page's last
  view goes, the ledger forgets the page and its backing), then maps the kept part again (`map` ->
  `view_insert` -> `show_extent`), which the ledger refuses (`UnknownBacking`). Windows and umem show
  the page, the ledger has an extent with no page (`Ledger::check` fails), the stamp is still readable.
  Loud ("C0: the page ledger disagrees with xmem's tables"), but the state is broken and the section
  may be released while still mapped if it was its last page. Fix (step 1): a split is one ledger
  transaction (split the extent, never hide then show), or the kept part is shown before the whole is
  hidden.
* **D2 (P1-13): a failed `UnmapViewOfFile2` is silent.** umem `os_win.rs` `map_none` discards
  `unmap_overlapping`'s error (`let _ = ...`); umem's books and the ledger then say unmapped while
  Windows still shows the view (unmap of part of a view, scatter, batched copies: 10 of the 11 silent
  cases). xmem's `hide` also returns `true` for pool views whatever `pool_hide` did (`pool_hide`
  returns nothing). Fix: `map_none` returns its result; a failure after the books changed is a
  rule-32 invariant; `pool_hide` reports it.
* **D3 (P1-13): a page-mapping copy that fails midway is silent.** `map_alias` returns `false` from
  `map_runs` without `host_failed` (XMemMapPhysicalPages has it): the pages mapped before the failure
  are in umem and Windows, not in the ledger, and nothing is raised (1 of the 11 silent cases).
* **Loud but not atomic (P1-13)**: in 7 cases a failure is raised but the views stay apart (umem
  mapped the pieces before the failing one, the ledger recorded none). STRICT aborts there; the
  transaction design of step 1 (prepare, execute, commit only what the OS did) removes it.
* **D4 (P1-12)**: pool offsets are not recycled page by page (64 MiB of offsets per allocation call,
  given back only when every page of the call is freed and unmapped), and past the pool's 16 GiB of
  offsets an allocation silently gets a section (pagefile memory outside umem and the budget). Known
  from the audit; the tests now show it.

None was fixed here: D1-D3 are step 1's transaction work (owner: lead), D4 is P1-12 (step 4's budget
authority is being built on `xuma/step4`); the tests stay failing until then.

## 4. T1-T13 and the other contract tests

| Test | Result | Note |
|---|---|---|
| T1, T2, T3, T7 (`umem/tests/contracts.rs`) | pass | |
| T4 `t4_remap_inside_the_submit_window` | pass | |
| T4 `t4_submit_race` | ignored | stricter than the console contract: a pure bind of an unmapped address takes effect at once, as the console translates at execution; the ordered cases are T4's other test (E4: 0 such patterns in game). Justified, kept |
| `t2_probe_where_the_order_breaks` | ignored | a probe that prints and asserts nothing (diagnostic) |
| T9, T10 (both), T11 (both), T12 umem part | pass | T12's boxon-gpu-vk watch part is still specified only (gap) |
| umem lib (94, with `osfault`) | pass | |
| T5, T6, C8 (`vkback/tests/memory_contracts.rs`) | pass | 19 passed |
| T8.1-T8.4 (`dstorage/contract_tests.rs`) | pass | |
| T13 model (`memory_contracts.rs`) | ignored | kept as the specification on a model of the Present of before M3; the real gate now has its own test (boxon-gpu-vk queue.rs), whose run is below |

Runs of this branch (all pass unless said):
* umem lib: 94 passed. `contracts`: 4 passed (T1, T2, T3, T7). `contracts_ext`: 7 passed, 2 ignored
  (above).
* vkback `memory_contracts` (`--test-threads=1`, `VKB_NO_PIPELINE_CACHE=1`): 19 passed (T5 x3, T6 x2,
  the C8 tests of CONTRACTS.md and one-write-path.md section 9), 1 ignored (T13 model).
* boxon-hle lib (now on the pool path): 158 passed, 3 ignored (two benchmarks, one DualSense device
  test), T8.1-T8.4 among them.
* boxon-gpu-vk (`--features vklive`): `t13_present_returns_within_the_swap_depth` passes (depth 2,
  200 frames, 2 ms per frame); `release_tests` passes. That release test and T13 publish the
  process-wide completed frame (`umem::set_gpu_done_frame`, which only grows): the release test now
  takes its frame numbers above what was published, and both hold `FRAME_TESTS` (test fix, no
  production change). The rest of boxon-gpu-vk's tests were not run here.
* Not run: `umem/tests/sparse_mode.rs` and the other older umem probes (known failures listed in
  memory-tests.md, outside T1-T13).

## 5. Remaining gaps

* **The renderer is not driven from the HLE entry points.** The GPU view is a GPU copy through the
  title window, not the renderer's own work; the in-flight test uses the renderer's production API
  (`umem::inflight::note/seal/retire`) instead of a recording renderer; "renderer held behind the
  title" (remediation step 5's last item, P0-2/P1-14) needs vkback's live renderer in this process.
  vkback's `memory_contracts.rs` still drives the renderer with its own model of the title's calls
  (`Title`, audit P1-15); joining the two (one crate linking boxon-hle and the renderer on one device)
  is the next piece.
* **DirectStorage** contract tests (T8) use host buffers and never reach `derived::wrote` or the
  ledger through the pool (P1-15): not changed here.
* **C0 STRICT checks** asked by step 5 (owner check of GPU writes, poison binding, periodic ledger vs
  OS in production): not built; the tests compare ledger and OS, production does not.
* **Fault kinds not injected**: `vkQueueBindSparse` failure, chunk allocation failure midway, xmem's
  `VirtualFree` splits, GPU-only batches (no host call).
* **Budget**: no enforcement exists to test (no reclaim before overrun, no refusal at the limit):
  what exists is accounting and the VRAM cap's spill, tested above. P1-11's tests (tiny limits with
  evictable images, bound texture non-null or rule-32, `buried() == 0` after timeline progress) wait for
  step 4.
* **C8 tests the docs list as missing**: no synthetic test makes `derived_check_stale_uses` fire
  (every path the rig can drive fills the copy before its use), and the descriptor republication of a
  dropped placed texture (`retry_slots`) has no test. Both need the vkback rig with a write reported
  between a copy's refill and its use inside one Execute; not written here.
* **Other `cfg(test)` behaviour switches** outside the pool path, left as they are: boxon-gpu-vk
  `watch.rs` `rest()` (the guards' rest time set by the test), `titlewrite.rs` (an off-by-default
  diagnostic turned on in its tests).
* **No GPU, no test**: these tests need the GPU, as the game does; on a machine without one they
  fail at the harness ("umem is not up"), by design.
