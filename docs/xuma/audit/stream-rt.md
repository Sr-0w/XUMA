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
| Refill after a write of title memory (title CPU, DirectStorage, GPU) | derived registry invalidation (`ranges`), `reach()`, `Fills::owe` | refill in the next submission's setup, before its lists, of the written runs only, copying only the boxes they touch | **done**: part refills are the path, never turned whole; a guard note whose bytes hash as at the copy's last refill refills nothing | vkback `texwatch.rs`, refill-volume.md section 8 | 4f180b4, cc6b4b7, 660827b, 73fb091, 1b94fe8 | `fill::a_part_refill_of_the_written_runs_gives_the_whole_fill`, `an_invalidation_owes_the_bytes_it_names`, `a_guard_block_whose_bytes_did_not_change_is_not_refilled`, `a_refill_put_off_owes_again_what_it_owed`; `xr-fill-probe` part pass |
| Refill with no staging memory now | renderer.rs refill loop | was: dropped | **was incomplete, fixed** | as above | adc5a78 | as above |
| Shape with no detile runs | `Fills::runs` | refused | complete; now noted with its reason (2 in xr76 had none) | - | adc5a78 | - |
| Depth texture (XOR mode, 352 in xr76) | `fill` | not filled | complete by contract | D3D12 contract: a placed render-target or depth resource must be initialised by a clear, discard or copy before use; vkback did not fill them either | - | - |
| Multisampled texture (2) | `fill` | not filled | complete by contract (same rule: multisampled resources are targets) | as above | - | - |
| Levels held from a level other than 0 | `Images::make_from` (`img.base`), `runs_key` keyed by first level | image of those levels only | complete | vkback cleared the unheld levels; the core makes no image for them | - | - |
| Partly mapped texture (streamed levels) | registered over holes | unbound pages read zeros; a mapping event refills | complete | vkback `VKB_FILL_PARTIAL` (zeros), re-read on write or after 30 presents; the core re-reads on the mapping event | - | memory domain |
| Fill reads title memory DirectStorage is writing | publication (`title_write ... published`) invalidates the copy | refill at the next submission, ahead of the lists that follow the title's wait | complete (a torn first fill is replaced before any ordered reader) | DS-3: status and fence after the publication; a GPU wait on that fence holds the queue (sched.rs) until the CPU signal | - | - |
| Staging ring at its bound | `StagingPool::alloc` | waits for the oldest submitted reader | complete | staging.rs tests | - | existing tests |
| `HwRtBuild` bottom level | `plan_rt` -> `Rt::plan_build` | inputs pass + build, compacted-size query | complete | vkback `hwrt.rs` | - | `xr-rt-probe` round 1 |
| `HwRtBuild` with `PERFORM_UPDATE` | same | **refit** (mode UPDATE): in place when the update's destination is its source and nothing else names it (the console's update), else into a new structure; built whole only when the source cannot take it (counted) | **was incomplete, fixed** | vkback `refit_enabled`, `shape_of`; Vulkan update rules | c2d276c, 4db1f78 | `rt::an_update_shape_ignores_addresses_and_sees_every_rule`, `an_update_source_lives_until_its_reader_completed`; `xr-rt-probe` rounds 4-5 (in place) |
| `HwRtBuild` top level: instance resolution | `stage_top` against the books' snapshot | `rt_inputs.comp` binary search, unresolved = inactive instance, counted | **was incomplete, fixed**: the table was a device allocation per snapshot and failed with the card full (all 188 refused builds of xr76) | xr76 first error "build at ...: allocate 76544 B"; unresolved instances rise with the refused builds | 8c8a07c | `xr-rt-probe` rounds 1-3 |
| Structure storage with the card full | `AsHeap::alloc` | was: build refused | **was incomplete, fixed**: PC's memory when the card refuses a chunk | vkback `hwrt_provision_for` (an RT block in the PC's heap) | 52fac66 | `xr-rt-probe` (normal path only) |
| `HwRtCopy` mode 1 (compact) | `Rt::plan_copy` | compacted copy when the size is known, else the source named | **was incomplete, fixed**: the source address kept the uncompacted structure; our own compaction asked for it again (699 refused) | xr76 compactions_repeated 699 of 701 | 8c8a07c | `xr-rt-probe` rounds 2-3 |
| `HwRtCopy` mode 0 (clone) | `plan_copy` | the source's structure named at the destination | complete | vkback `hwrt_copy` | - | - |
| `HwRtCopy` of an address naming nothing | `plan_copy` | refused, destination forgotten | complete (the 1 of xr76 follows a refused build) | - | - | - |
| Postbuild info | `answers` | the console sizes the title was told | complete | - | - | `xr-rt-probe` |
| A structure's memory mapped elsewhere | derived `Mapping` | forgotten, its top-level entry at the empty top level | complete | vkback same; content writes leave it (xr20) | - | - |
| RT memory under the budget authority | `AsHeap` and the RT rings through `place_chunk` | card within its limit (`buffer_within`), card after `Renderer::room`, PC memory (last step, counted), refused; never past the limit | **done** | vkback `hwrt_provision_for` | 52fac66, cc6b4b7, 660827b | `rt::an_rt_chunk_goes_to_the_card_then_reclaims_then_the_pc` |
| Probe setup (`xr-rt-probe`) | - | - | fixed: instance buffer for its three records (gpuav OOB at +0x7c), structures over committed title memory (rule-32 "pages nobody knows") | gpuav log, main f02c247 | 9ad7aa1 | `xr-rt-probe` plain and gpuav |

Counts: 22 rows; complete 13 (3 by contract), fixed here 9 (including the probe setup); none
open in this domain.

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
* Fix: a copy owes the bytes the registry names (`Owed::of` from `Invalidation::ranges`, merged per
  copy in `OwedBook`); `Fills::refill` detiles only the runs those bytes meet and copies only the
  box they touch out of the image and back. A guard report costs at most 64 KiB of detile and its
  box; an exact write its bytes. A new identity (mapping) or a whole exact write still fills the
  whole, as it must.
* No systematic refresh: nothing in the fill path refills on a timer or a present; a copy is
  refilled only for an invalidation (the old renderer's re-read every 30 presents of partly
  mapped textures has no counterpart: a page mapped later is a mapping invalidation).
* A guard note does not mean the bytes changed (1b94fe8): each range names its writer; a guard
  block is checked against the hash of its bytes at the copy's last refill of it and refills
  nothing when equal. Exact title writes and our GPU's are refilled as named (the CPU cannot see
  a GPU write before the GPU runs). A hash is dropped when a certain write touches its block, at a
  whole fill, and when a refill is put off.
* A part is never filled whole: title memory is current only on the bytes named (a GPU-written
  copy, a partial write-back), so `Fills::refill_owed` with ranges is their entry point too.

### Estimate on xr76's workload (to be measured on the integration run)

The log does not split first fills from refills by bytes nor refills by cause; the estimate takes
the overall mean (about 350 KB a fill) and vk179's causes.
* First fills: about 130k (one per image made, 130,406), about 45 GB: unchanged by this work
  (each is owed: a texture made from title memory). Their volume is the memory domain's (copies
  made again for the same bytes).
* Refills: about 216k, about 76 GB today. With part refills, guard reports (most of them) read at
  most 64 KiB each and exact writes their bytes; mapping refills stay whole (vk179: 6% of the
  bytes). Expected: about 5 to 15 GB read from title memory, plus the boxes copied inside the card
  (about as much again); the count falls by the guard notes over unchanged bytes (read:
  pages_unchanged; vk179: most of its 266,869 guard refills reached outside the texture).
* In all: about 121 GB to about 50 to 60 GB, first fills then the larger part.
* Counters to read: `fills`, `bytes`, `part_fills`, `part_bytes`, `part_copied`, `part_none`,
  `later`, and the review line's `room`.

## RT per-frame work (xr76: 2,493 presents)

| Work | xr76 | per frame | after this work |
|---|---|---|---|
| Bottom-level builds | 12,242 | 4.9 | updates among them refit (mode UPDATE) |
| Updates (`PERFORM_UPDATE`) | 4,275 built whole | 1.7 | refits, in place when the destination is the source: an update's cost, no structure made |
| Top-level builds | 2,632 | 1.06 | unchanged (built whole, as their instances are resolved again) |
| Instance tables | 609 buffers made | 0.24 | a lease of the upload ring a round, no allocation |
| Compacting copies, the title's | 701 | 0.28 | the source's names move to the copy: no second compaction |
| Compacting copies, ours | 7,166 | 2.9 | unchanged (bottom levels unchanged 64 rounds); updatable ones are not compacted |
| Refused builds | 188 | | none expected while the reclaimer or the PC's memory has room |

The inputs pass copies each build's vertices and indices out of title memory (12 bytes a vertex
and a triangle): it converts the title's formats (meshlets, quantised positions) and keeps
out-of-range indices and non-finite positions from the driver, so it stays per build.

## The beach shot (loading fallback)

Not proven. A streamed texture whose fill was dropped (F-1) stayed without contents until the
title wrote it again; the dropped fills of xr76 came in one burst at the card's limit. That is one
mechanism that matches "streaming stuck"; a run with F-1 must show whether the shot remains.

## Routed to other domains

* Memory: the writer of each range of an invalidation (to skip guard notes whose bytes did not
  change). `Invalidation::ranges`, `Gpu::buffer_within` and `Renderer::room` landed (6d60969,
  166bfd1) and are wired.
* `ring.rs` (unowned): the RT rings charge `Account::Other`; they should charge `RtScratch`.
