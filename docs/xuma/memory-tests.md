# Memory contract tests T1-T13: status (2026-12-05)

**Update (evening): both gates pass.** The 487 refusal is fixed (`take_placeholder` takes the
placeholder's start from `AllocationBase`, 754ee40c). The AMD Windows driver was shown to apply a
sparse bind's effect without waiting for its wait semaphores (T2: 5-9 of 64 pages wrong without a CPU
wait, 0 with it, 7 of 7 runs): umem's bind sender thread now meets each batch's dependencies on the CPU
before `vkQueueBindSparse` (per batch, exact values, never on a title thread). T2 passes 5/5,
`an_unbind_waits_for_reads_in_flight` passes; T4's submit race passes most runs (its deterministic form,
the window between `bind_wait` and `reader_submitted`, is M2's sequencer). **M2 first pieces (later the same evening):** `queue_submit`'s bind wait and the publication of its reader
value are one step under the state lock (`submit_wait`): T4's deterministic form passes. Freed pieces
retire until their unbinding flush ran and the reader passed (`Retiring`): **T7 passes**. T4's race form
is ignored as stricter than the console contract (a pure bind of an unmapped address takes effect at once,
as on the console; unbinds and overwrites are ordered after earlier submissions; E4 found the title never
does this, vk144). **The primitives are kept**
(PLAN.md gate). Still failing as expected: T4 window (M2), T7 (M2 Retiring), T10 midway (M1 failure
paths), T5/T6/T13 models (M4/M3), T8.2-8.4 (M3); and `the_title_window_holds_every_title_address_at_its_own_offset`
(pre-existing, to look at).

Synthetic, title-independent tests of the memory redesign (PLAN.md "Memory redesign M0-M5",
CONTRACTS.md C0, memory-architecture-study.md 6.1). They need the GPU: never run them during a game
run. Files: `umem/tests/contracts.rs` (T1, T2, T3, T7), `umem/tests/contracts_ext.rs` (T4, T9-T12),
`vkback/tests/memory_contracts.rs` (T5, T6, T13), `boxon-hle/src/modules/vk_hle/dstorage/contract_tests.rs` (T8).

## Results on today's code (RX 7800 XT, AMD Windows driver, release)

| Test | Result | Detail |
|---|---|---|
| T1 alias coherence under import (gate) | **pass** | two section views of one page, CPU and GPU through the window, 3000 random steps per memory kind |
| T2 rebind order under load (gate) | **fails** | first on umem error 487 (below); with the slots mapped in order (probe `t2_probe_where_the_order_breaks`): 4-9 of 64 pages hold an older fill than the title's order gives; 0 when the CPU waits each submission or the bind timeline after each remap |
| T3 recorded, remapped, submitted | **pass** | the write lands in the page A shows at execution (console semantics, memory-ledger.md 1) |
| T4 submit window / submit race | fails | a rebind runs while a submission made before the remap is pending; 127-142 of 3000 submissions cut by a rebind |
| T5 in-place image across a remap | fails (model, ignored) | the clear overwrote the pattern at B (4096 of 4096 words) |
| T6 derived invalidation at stream position | fails (model, ignored) | 3 of 8 reads see the wrong page; RT part not written |
| T7 reuse with work in flight | fails | the freed piece goes to a new owner while submitted work reads it (C4) |
| T8.1 status => bytes present | pass | |
| T8.2 overlapping requests in enqueue order | fails (ignored) | the older, slower request lands last |
| T8.3 status entry reused while pending | fails (ignored) | entry 0 reads complete while none of the next request's bytes are written |
| T8.4 short output never silent | fails (ignored) | success, 3096 tail bytes unchanged, nothing counted |
| T9 concurrent reader during a transition (umem) | pass | 896,541 reads; 0 faults on stable neighbours |
| T10 refused views / view failing midway | pass / **fails** | books name a backing whose bytes the OS does not show there |
| T11 books against the OS | **fails** | umem refuses a valid view: Windows error 487 |
| T12 protection per view (umem part) | pass | the gpu-vk watch part is specified only |
| T13 Present back-pressure | fails (model, ignored) | 200 frames ahead for a bound of 2 |

Also failing on this machine in the older `umem/tests/sparse_mode.rs`: three 487 cases,
`an_unbind_waits_for_reads_in_flight` (the in-flight copy reads the new pages) and
`the_title_window_holds_every_title_address_at_its_own_offset`.

## Two findings that come first

1. **umem refuses valid views (Windows error 487).** `os_win.rs::take_placeholder` uses
   `VirtualQuery`'s `BaseAddress`, which is the queried page, not the placeholder's start
   (`AllocationBase`/region start is needed): a view ending where its placeholder ends is not split
   off and `MapViewOfFile3` fails. A memory-integrity defect (a refused view leaves the title's
   address unmapped while the books may name it: T10/T11). Fixed first.
2. **Gate T2 does not hold yet.** Rebinds take effect before work submitted earlier has run, though
   the bind timeline's signal waits correctly; the existing `an_unbind_waits_for_reads_in_flight`
   fails the same way. Either umem's wait wiring for `vkQueueBindSparse` or the driver applying the
   bind's effect ahead of its wait semaphores. To separate: make the bind sender wait on the CPU for
   the semaphores a batch must wait for before calling `vkQueueBindSparse` (a per-batch dependency,
   not a global sync) and rerun T2 and the unbind test. If the driver ignores sparse-bind wait
   semaphores, the sequencer (memory-ledger.md 3, step 4) must enforce order itself; strategy C is
   reopened only if no ordering at all can be obtained.

## Contradictions with the design documents (to fix in them)
* T3 passes: CONTRACTS.md and PLAN.md still list it as expected to fail (memory-ledger.md 1 already
  reversed it).
* Study 4.8 "order between rebinds and GPU work fully achievable with semaphores": not on this driver
  as measured (finding 2).
* memory-ledger.md 1 row 1 says work "recorded or submitted earlier" translates through the new
  tables; C0 and memory-ledger.md 3 step 4 order a rebind after earlier submissions. Settled: on the
  console the GPU translates at execution, but the title only remaps what its finished work used
  (E4 measures it); XUMA orders the rebind after submissions that precede it (C0), which equals the
  console wherever the title follows its own rule, and is safe where it does not.
* T8.1 passes; T9 passes at umem level (the 1.3 risk is in xmem's whole-view unmap and re-map).
* T7 fails as the study predicted; it was missing from the expected-failure lists.

## M3 (DirectStorage and Present), evening 2026-12-05
* T8.2-T8.4 pass: overlapping address destinations of one queue run in enqueue order (a read waits
  for running reads of its queue over the same bytes); a status entry enqueued again while pending
  stays pending until its last use is written (its uses are counted at `enqueue_status`; a write no
  enqueue counted is a rule-32 error, never absorbed); a request shorter than its destination is a
  rule-32 error ("dstorage: a request wrote fewer bytes than its destination").
* Present (C6): the title's Present waits until the renderer published the end of frame N-2
  (`XUMA_PRESENT_DEPTH`, default 2, the console's depth still to verify) once a renderer registered
  itself for frame pacing (`umem::register_frame_pacing_renderer`). T13's model is to be ported to it.
* Known, not ours: `boxon-gpu-vk` `list::tests::dispatch_mesh_and_dispatch_mesh_x_vtable_and_recording`
  fails in the full suite (also on the base) and passes alone: tests share the global draw counters;
  the test must be fixed to read its own counts.

## M1 completion and umem fixes (late evening)
* **T10 passes**: a view call is refused before any change when its range reaches address space that is
  not reserved (`check_cpu_view_range` walks the regions), so books and OS agree after a refused call.
* `protect_range` changes protection allocation by allocation: a single `VirtualProtect` over a run
  of 64 KiB views failed with Windows error 487.
* Commits reap retired memory first (C4: what the GPU finished with is reusable before the commit
  chooses where it goes); `Memory::collect_retired()` frees it on demand (M5 under pressure); tests
  written before Retiring wait for the unbinding flush instead of expecting reuse at once.
* Fixed: views are mapped read-write and then given their protection (a view mapped no-access took
  no access as its maximum: opening it failed with Windows error 87; `gpu.rs` 12/12). The reserved-range
  check runs under the OS tracker's lock (a concurrent view transition was seen half done).
* Open: `sparse_mode.rs` `the_title_window_holds_every_title_address_at_its_own_offset`
  (pre-existing).

## M4 (derived objects), night 2026-12-05
* T5 and T6 no longer run a model: `vkback/tests/memory_contracts.rs` makes a `VulkanBackend` as the
  game does and drives its production entry points; the title's memory calls are made as xmem makes
  them (ledger, then umem). Results (RX 7800 XT, release, `--test-threads=1`):
  `t5_gate_an_image_in_place_is_the_title_page` pass; `t5_in_place_image_across_a_remap` pass (the
  in-step write reaches A, then B is intact after the move; one image dropped; no rule-32 error of
  the registry); `t5_in_place_image_when_its_page_is_shown_elsewhere` pass (the page recycler's
  order: shown at B before A is unmapped); `t6_derived_objects_follow_the_stream_position` pass
  (renderer in step: 4 of 4 reads see the right page). T13 unchanged (ignored model).
* Not covered: T6 with the renderer behind the title (needs the stream-ordered rebind of the title
  window, M2; the registry's part is unit-tested: `changes_wait_for_the_owners_position`), T6's RT
  part on a GPU.
* After the merge of M5 and the M1 fixes (82dc6ba1): umem lib 63 passed (13 of them
  `derived::tests`); vkback lib 189 passed, 3 ignored; `budget_sites` passes (this stage adds no
  allocation site); `memory_contracts` 4 passed, T13 ignored.
  `vkback/tests/policy.rs`: `file_size`, `toggles_registered` and `list_commands_go_through_the_tape`
  fail on files this stage did not grow or touch (lib.rs and umem lib.rs are shorter than on the base).
  umem: `sparse_mode::the_title_window_holds_every_title_address_at_its_own_offset` and
  `sparse_probe::sparse_window_aliases_title_pages` fail here and on `vulkan/xmem-windows` (015e230f)
  alike. In one full-suite run `gpu::protect_and_noaccess_commit` (Windows error 87 from
  `commit_prot`) and `sparse_mode::concurrent_views_keep_cpu_and_lookup_in_agreement` ("view range
  reaches address space that is not reserved") failed too; three reruns of both suites passed them,
  as one run on the base did: intermittent, in the reservation paths, not looked into here.
* The rig sets `VKB_NO_PIPELINE_CACHE=1`. Its first runs did not, and each backend made by a test
  loaded the game's pipeline cache and wrote it back when dropped (8 shards, 10006.1 MiB, rewritten
  from the driver's own data through a temporary file and a rename; each rewrite was loaded whole by
  the next test). Any test that makes a `VulkanBackend` needs that switch.

## Validation criterion: texture latency at scene changes (lead, 2026-12-05)
Textures appear late or stay at low detail for too long after scene changes. M4 and pass C acceptance
require the per-texture path timeline (request, DS completion, pages, image, conversion/transfer,
descriptor, first GPU use) to show where the extra latency is, and the fix to come from the
architecture (no preloading, fixed delays or systematic refreshes). Tracked in texture-latency.md.
