# Audit: streaming and ray tracing (render core)

Scope (lead, 2026-12-12, scope correction): functional parity of the render core's streaming and
RT paths (`fill.rs`, `staging.rs`, `rt.rs`, `rt_book.rs`) with the old renderer (vkback), which
showed the title right, and their wiring to the parts that fed vkback (DirectStorage, the frame
crate's detiling, the hwrt records). Those parts are not re-audited without a proven defect.

Evidence run: xr76 (2026-12-12), final report line.

## Matrix

| Console input | Received | Executed on Vulkan | Status | Evidence | Fix | Test |
|---|---|---|---|---|---|---|
| Texture made over title memory (placed/committed, colour, no RT/DS/UA flags) | `copies.rs` `texture_adopted` registers the copy | `fill.rs` detile pass + buffer-to-image copy in the setup tape | complete | vkback `fill.rs` `upload` | - | `xr-fill-probe` (GPU) |
| First fill with no staging memory now | `fill_fresh` | was: dropped, texture without contents until rewritten | **was incomplete, fixed** | vkback `Prepared::Busy`/`NotNow` retried (texwatch, backoff); xr76 145 dropped fills | adc5a78 | `staging::a_refused_block_waits_for_the_oldest_submitted_reader`; `xr-fill-probe` |
| Refill after a write of title memory (title CPU, DirectStorage, GPU) | derived registry invalidation, `reach()`, `Fills::owe` | refill in the next submission's setup, before its lists, of the written runs only (`Fills::refill`) | **fill side done (4f180b4); waits for the registry to give every written range** (memory interface, routed) | vkback `texwatch.rs`, refill-volume.md section 8 | 4f180b4, cc6b4b7 | `fill::a_part_refill_of_the_written_runs_gives_the_whole_fill`, `a_refill_put_off_owes_again_what_it_owed`; `xr-fill-probe` part pass |
| Refill with no staging memory now | renderer.rs refill loop | was: dropped | **was incomplete, fixed** | as above | adc5a78 | as above |
| Shape with no detile runs | `Fills::runs` | refused | complete; now noted with its reason (2 in xr76 had none) | - | adc5a78 | - |
| Depth texture (XOR mode, 352 in xr76) | `fill` | not filled | complete by contract | D3D12 contract: a placed render-target or depth resource must be initialised by a clear, discard or copy before use; vkback did not fill them either | - | - |
| Multisampled texture (2) | `fill` | not filled | complete by contract (same rule: multisampled resources are targets) | as above | - | - |
| Levels held from a level other than 0 | `Images::make_from` (`img.base`), `runs_key` keyed by first level | image of those levels only | complete | vkback cleared the unheld levels; the core makes no image for them | - | - |
| Partly mapped texture (streamed levels) | registered over holes | unbound pages read zeros; a mapping event refills | complete | vkback `VKB_FILL_PARTIAL` (zeros), re-read on write or after 30 presents; the core re-reads on the mapping event | - | memory domain |
| Fill reads title memory DirectStorage is writing | publication (`title_write ... published`) invalidates the copy | refill at the next submission, ahead of the lists that follow the title's wait | complete (a torn first fill is replaced before any ordered reader) | DS-3: status and fence after the publication; a GPU wait on that fence holds the queue (sched.rs) until the CPU signal | - | - |
| Staging ring at its bound | `StagingPool::alloc` | waits for the oldest submitted reader | complete | staging.rs tests | - | existing tests |
| `HwRtBuild` bottom level | `plan_rt` -> `Rt::plan_build` | inputs pass + build, compacted-size query | complete | vkback `hwrt.rs` | - | `xr-rt-probe` round 1 |
| `HwRtBuild` with `PERFORM_UPDATE` | same | **refit** (mode UPDATE) from an updatable source of the same shape built earlier, into a new structure; else built whole (counted) | **was incomplete, fixed** | vkback `refit_enabled`, `shape_of`; Vulkan update rules | c2d276c | `rt::an_update_shape_ignores_addresses_and_sees_every_rule`, `an_update_source_lives_until_its_reader_completed`; `xr-rt-probe` rounds 4-5 |
| `HwRtBuild` top level: instance resolution | `stage_top` against the books' snapshot | `rt_inputs.comp` binary search, unresolved = inactive instance, counted | **was incomplete, fixed**: the table was a device allocation per snapshot and failed with the card full (all 188 refused builds of xr76) | xr76 first error "build at ...: allocate 76544 B"; unresolved instances rise with the refused builds | 8c8a07c | `xr-rt-probe` rounds 1-3 |
| Structure storage with the card full | `AsHeap::alloc` | was: build refused | **was incomplete, fixed**: PC's memory when the card refuses a chunk | vkback `hwrt_provision_for` (an RT block in the PC's heap) | 52fac66 | `xr-rt-probe` (normal path only) |
| `HwRtCopy` mode 1 (compact) | `Rt::plan_copy` | compacted copy when the size is known, else the source named | **was incomplete, fixed**: the source address kept the uncompacted structure; our own compaction asked for it again (699 refused) | xr76 compactions_repeated 699 of 701 | 8c8a07c | `xr-rt-probe` rounds 2-3 |
| `HwRtCopy` mode 0 (clone) | `plan_copy` | the source's structure named at the destination | complete | vkback `hwrt_copy` | - | - |
| `HwRtCopy` of an address naming nothing | `plan_copy` | refused, destination forgotten | complete (the 1 of xr76 follows a refused build) | - | - | - |
| Postbuild info | `answers` | the console sizes the title was told | complete | - | - | `xr-rt-probe` |
| A structure's memory mapped elsewhere | derived `Mapping` | forgotten, its top-level entry at the empty top level | complete | vkback same; content writes leave it (xr20) | - | - |
| RT memory under the budget authority | `AsHeap` through `place_chunk` | card within its limit, card after reclaim, PC memory, refused | **RT side done (cc6b4b7); waits for `Gpu::buffer_within` and the renderer's reclaimer** (memory interface, routed) | vkback `hwrt_provision_for` | 52fac66, cc6b4b7 | `rt::an_rt_chunk_goes_to_the_card_then_reclaims_then_the_pc` |
| Probe setup (`xr-rt-probe`) | - | - | fixed: instance buffer for its three records (gpuav OOB at +0x7c), structures over committed title memory (rule-32 "pages nobody knows") | gpuav log, main f02c247 | 9ad7aa1 | `xr-rt-probe` plain and gpuav |

Counts: 22 rows; complete 13 (3 by contract), fixed here 7 (including the probe setup), done on
the render side and waiting for a memory interface 2 (refill ranges, RT budget).

## Proofs, gaps, tests

### RT-1: the instance table (8c8a07c)
* Semantics: a top level's instance names a bottom level by its console address; the instance
  pass resolves it against a table of (address, host structure) rows. vkback leased the table
  from its rings ("these are leases, reused once the timeline passed the submission").
* Gap: the core made a buffer of its own for each snapshot of the books. Under VRAM pressure it was
  the first allocation to fail; the whole top-level build was refused and its address named
  nothing. All 188 refused builds of xr76 failed there; the 194 unresolved instances follow them
  (their sample keys are "built, not named now": the forgotten address of a refused rebuild).
* Fix: the table is written once a round into a lease of the upload ring the jobs already use.
* Test: `xr-rt-probe` round 1 (resolution through the table), rounds 2-3 (new rounds, new leases).

### RT-2: compacting copies (8c8a07c)
* Semantics: a compacted copy traces as its source does; the title lets the source's memory go
  after its compacting copy.
* Gap: the source address kept naming the uncompacted structure, which stayed on the card. 64
  rounds later our own compaction asked for the same source and was refused (a second compaction
  of one source lost the device in xr10-xr18): 699 of 701.
* Fix: every address naming the source names the compacted copy (`Book::replace`, as our own
  compaction does); the source goes once nothing holds it. No structure can be compacted twice (a
  compacted copy has no size query). The `XUMA_RT_COMPACT_REPEAT` switch is removed.
* Test: `xr-rt-probe` round 3: the source names the compacted copy, a second compaction makes no
  copy and names the same structure, a ray through a third top level hits.

### RT-3: structure storage at the card's limit (52fac66)
* Semantics: vkback placed an RT heap block in the PC's heap when the card had no room.
* Gap: the core's chunks came only from the card; a refused chunk refused the build.
* Fix: a chunk the card refuses is made in the PC's memory (counted `host_chunks`); structures
  charged to `RtStructure` (residency priority 0.9) instead of a named account (0.5, below the
  texture copies).
* Test: `xr-rt-probe` covers the normal path; the PC path has no isolated test (it needs a full
  card).

### F-1: fills put off, not dropped (adc5a78)
* Semantics: vkback told a fill that cannot be made now from one that never can and tried the
  first again.
* Gap: `Fills::fill` returned false for both and its callers dropped the texture: with the card
  full, xr76 dropped 145 fills (counted as "no contents" with no reason); those textures kept no
  contents until the title wrote them again.
* Fix: `Filled::{Done, Never, Later}`. A refused staging block waits for the oldest submitted
  reader as at the bound (`staging::Ring::refused`); with none, the fill is `Later` and goes back
  on the refill list.
* Test: `staging::tests::a_refused_block_waits_for_the_oldest_submitted_reader`; `xr-fill-probe`
  and `xr-writeback-probe` updated to the new result.

## xr76 counters explained

* `no_contents 499` = 352 depth (XOR mode) + 2 multisampled, by contract, + 145 staging
  refusals with the card full (F-1).
* `runs_failed 2`: shapes with no detile runs; the reason is now in the unfilled list.
* `builds_failed 188`, `instances_unresolved 194`, `copies_refused 1`: one cause, RT-1 (and RT-3
  for the structure storage under the same pressure).
* `compactions_repeated 699`: RT-2.
* The card was full in xr76 (heap 1 13887/13919 MB, texture copies 11.6 GB): the root of the
  refusals is the memory budget (memory domain). The fixes above make streaming and RT correct
  under that pressure; they do not lower it.

## Fill cost (346k fills, 121 GB in xr76)

* Why: 216k of the 346k fills are refills, and every refill copied the whole texture for any
  reported write. vk179's instrument in the old renderer (refill-volume.md section 8) names the
  rows: guard reports of 64 KiB blocks (266,869 fills, most reaching outside the texture's own
  bytes), CPU-written textures refilled whole for partial stores, GPU writes into a copy's memory.
* Fix (4f180b4): a copy owes what was written (`Owed`, merged per copy in `OwedBook`), and
  `Fills::refill` detiles only the runs those bytes meet, over the subresources they touch read
  back from the image. A 64 KiB guard report then costs at most 64 KiB of detile, whatever the
  texture's size; an exact write costs its bytes. Proved on the CPU model of the pass for six
  shapes (`a_part_refill_of_the_written_runs_gives_the_whole_fill`) and on the GPU by
  `xr-fill-probe`'s part pass.
* What it waits for: the registry tells only the first written range of a batch
  (`Invalidation::at`). Until it tells them all (`Invalidation::ranges`, asked of the memory
  domain), `Owed::of` owes the whole, the behaviour of before; the switch is one line in
  `Owed::of` with its test.
* What remains by design: a refill per reported write between two submissions is owed by the
  content (C8 order: the lists after the write read it). A guard report whose store was in a
  neighbour's bytes still refills the texture's bytes of that block (at most 64 KiB): telling them
  apart needs the exact writer, which only the guards' precision can give (memory domain).

## The beach shot (loading fallback)

Not proven. A streamed texture whose fill was dropped (F-1) stayed without contents until the
title wrote it again; the dropped fills of xr76 came in one burst at the card's limit. That is one
mechanism that matches "streaming stuck"; a run with F-1 must show whether the shot remains.

## Routed to other domains

* Memory: `Invalidation::ranges` (every written range of the batch, at the object's addresses).
* Memory: `Gpu::buffer_within` (no overrun past the limit) and the renderer's reclaimer callable
  from RT planning; the card was full in xr76 (texture copies 11.6 GB) and the core has no
  reclaimer of texture copies.
* `ring.rs` (unowned): the RT rings charge `Account::Other`; they should charge `RtScratch`.
