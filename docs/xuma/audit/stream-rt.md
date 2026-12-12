# Audit: streaming and ray tracing (render core)

Scope (lead, 2026-12-12, scope correction): functional parity of the render core's streaming and
RT paths (`fill.rs`, `staging.rs`, `rt.rs`, `rt_book.rs`) with the old renderer (vkback), which
showed the title right, and their wiring to the parts that fed vkback (DirectStorage, the frame
crate's detiling, the hwrt records). Those parts are not re-audited without a proven defect.

Evidence run: xr76 (2026-12-12), final report line.

## Matrix

| Console input | Received | Executed on Vulkan | Status | Evidence | Fix | Test |
|---|---|---|---|---|---|---|
| Texture made over title memory (placed/committed, colour, no RT/DS/UA flags) | `copies.rs` `texture_adopted` registers the copy | `fill.rs` detile pass + buffer-to-image copy in the setup tape | complete | E1 (layout library: size and bytes of every subresource, 14 shapes, modes 21/27/5/9/linear); E2 (the mode taken when none is named) | - | `layout_oracle` (CPU, against the library); `xr-fill-probe` (GPU) |
| First fill with no staging memory now | `fill_fresh` | was: dropped, texture without contents until rewritten | **was incomplete, fixed** | vkback `Prepared::Busy`/`NotNow` retried (texwatch, backoff); xr76 145 dropped fills | adc5a78 | `staging::a_refused_block_waits_for_the_oldest_submitted_reader`; `xr-fill-probe` |
| Refill after a write of title memory (title CPU, DirectStorage, GPU) | derived registry invalidation (`ranges`), `reach()`, `Fills::owe` | refill in the next submission's setup, before its lists, of the written runs only (a span of the runs sorted by tiled offset: two binary searches), copying only the disjoint boxes they touch; one barrier sequence for the submission's fills | **done** | refill-volume.md section 8 (what the title writes); E1 (the runs) | 4f180b4, 660827b, 73fb091, 43313ea | `fill::a_part_refill_of_the_written_runs_gives_the_whole_fill`, `an_invalidation_owes_the_bytes_it_names`, `a_refill_put_off_owes_again_what_it_owed`; `xr-fill-probe` part pass |
| Refill with no staging memory now | renderer.rs refill loop | was: dropped | **was incomplete, fixed** | as above | adc5a78 | as above |
| Shape with no detile runs | `Fills::runs` | refused | complete; now noted with its reason (2 in xr76 had none) | - | adc5a78 | - |
| Depth texture (XOR mode 24, 352 in xr76) | `fill` | not filled | complete by contract | E3 (a depth target is samples plus HTILE metadata; mode 24 is the library's depth mode `64KB_Z_X`, E2); E4 (discard API) | - | `layout_oracle` (mode 24 for the 2560x1440 depth of xr76) |
| Multisampled texture (2) | `fill` | not filled | complete by contract | E3 (a multisampled target is samples plus CMask, FMask and DCC: the samples alone are not its texels) | - | - |
| Levels held from a level other than 0 | `Images::make_from` (`img.base`), `runs_key` keyed by first level | image of those levels only | complete | vkback cleared the unheld levels; the core makes no image for them | - | - |
| Partly mapped texture (streamed levels) | registered over holes | unbound pages read zeros; a mapping event refills | complete | vkback `VKB_FILL_PARTIAL` (zeros), re-read on write or after 30 presents; the core re-reads on the mapping event | - | memory domain |
| Fill reads title memory DirectStorage is writing | publication (`title_write ... published`) invalidates the copy | refill at the next submission, ahead of the lists that follow the title's wait | complete (a torn first fill is replaced before any ordered reader) | E5 (a status entry and a fence are written once every request enqueued before them completed) | - | dstorage `a_status_waits_for_every_earlier_read` |
| Staging ring at its bound, or a block refused | `StagingPool::alloc` | the fill is put off to a later submission (`Later`), no CPU wait | **was a CPU wait of up to 5 s, fixed** | integration review | 43313ea | `staging` model test |
| `HwRtBuild` bottom level | `plan_rt` -> `Rt::plan_build` | inputs pass + build, compacted-size query | complete | E6 (build description: destination, inputs, optional source, scratch; flags) | - | `xr-rt-probe` round 1 |
| `HwRtBuild` with `PERFORM_UPDATE` | same | **refit** (mode UPDATE): in place when the update's destination is its source and nothing else names it, else into a new structure; built whole only when the source cannot take it (counted) | **was incomplete, fixed** | E6 (update flag 0x20 with a source that is a separate, optional field: in place or not); E7 (the builder refuses an update during rehydration, the frame records rehydrations without one); Vulkan's update rules for the shape | c2d276c, 4db1f78 | `rt::an_update_shape_ignores_addresses_and_sees_every_rule`, `an_update_source_lives_until_its_reader_completed`; `xr-rt-probe` rounds 4-5 (in place) |
| `HwRtBuild` top level: instance resolution | `stage_top` against the books' snapshot | `rt_inputs.comp` binary search, unresolved = inactive instance, counted | **was incomplete, fixed**: the table was a device allocation per snapshot and failed with the card full (all 188 refused builds of xr76) | E8 (instance record: 64 bytes, bottom level's address in its last 8); xr76 first error "build at ...: allocate 76544 B" | 8c8a07c | `xr-rt-probe` rounds 1-3 |
| Structure storage with the card full | `AsHeap::alloc` | was: build refused | **was incomplete, fixed**: PC's memory when the card refuses a chunk | vkback `hwrt_provision_for` (an RT block in the PC's heap) | 52fac66 | `xr-rt-probe` (normal path only) |
| `HwRtCopy` mode 1 (compact) | `Rt::plan_copy` | compacted copy when the size is known, else the source named | **was incomplete, fixed**: the source address kept the uncompacted structure; our own compaction asked for it again (699 refused) | E9 (the builder's copy acts for mode 1 only, a copy of the structure on the GPU); xr76 compactions_repeated 699 of 701 | 8c8a07c | `xr-rt-probe` rounds 2-3 |
| `HwRtCopy` any other mode (clone, tools' modes) | `plan_copy` | nothing (counted `copies_other_mode`) | **was wrong, fixed**: a clone named the source's structure at the destination, and a tools' mode forgot the destination | E9 (the builder's copy entry point does nothing for a mode other than 1) | 5a86e91 | `xr-rt-probe` round 3 (a clone does nothing) |
| Compacting copy of an address naming nothing | `plan_copy` | refused, destination forgotten | complete (the 1 of xr76 follows a refused build) | E9 (the console would copy whatever bytes are there: no structure of ours stands for them) | - | - |
| Postbuild info | `answers`, per built structure | compacted size: the structure's compacted-size query copied by the GPU into the title's address after the build; current size (and compacted size of a structure built without compaction): its own size; serialization: a serialization-size query and the bottom-level pointers; tools'/offline kinds counted | **was a stated difference, fixed** (ee441c1) | E10 | ee441c1 | `rt::postbuild_answers_come_from_the_built_structure`; `xr-rt-probe` round 1 (GPU-written compacted size) |
| A structure's memory mapped elsewhere | derived `Mapping` | forgotten, its top-level entry at the empty top level | complete | vkback same; content writes leave it (xr20) | - | - |
| RT memory under the budget authority | `AsHeap` and the RT rings through `place_chunk` | card within its limit (`buffer_within`), card after `Renderer::room`, PC memory (last step, counted), refused; never past the limit | **done** | vkback `hwrt_provision_for` | 52fac66, cc6b4b7, 660827b | `rt::an_rt_chunk_goes_to_the_card_then_reclaims_then_the_pc` |
| Probe setup (`xr-rt-probe`) | - | - | fixed: instance buffer for its three records (gpuav OOB at +0x7c), structures over committed title memory (rule-32 "pages nobody knows") | gpuav log, main f02c247 | 9ad7aa1 | `xr-rt-probe` plain and gpuav |

Counts: 22 rows; complete 12 (3 by contract), fixed here 10 (including the probe setup and the
copy modes found wrong by the console evidence); none open in this domain.

## Console evidence

Every semantic row rests on one of these, read in the console's own references (its API header,
its storage header, its texture layout library run as an oracle, its BVH builder library analysed
read-only in the title's project). In our words; nothing copied.

* **E1, layout of every texture the title fills (oracle).** `frame/tests/layout_oracle.rs` loads
  the console's texture layout library (`XUMA_LAYOUT_ORACLE`), asks its texture computer for the
  resource size and copies every subresource out of the same random tiled bytes into linear rows.
  Our layout gives the same size and the same bytes, by the CPU detile and by the GPU's runs, for
  14 shapes: modes 21 (`4KB_S_X`) and 27 (`64KB_R_X`), the plain modes 5 and 9, linear; mip chains,
  arrays, BC1 and BC7, elements of 1 to 16 bytes, odd sizes. 0 bytes differ (run 2026-12-12).
* **E2, the mode of a texture that names none.** Same test file: for 19 descriptions (plain,
  block-compressed, render target, depth, unordered access, the sizes the title makes), the mode
  `frame::texture` takes is the one the library suggests. A 2560x1440 depth of format 19 gets mode
  24 (`64KB_Z_X`): the 352 depth textures of xr76.
* **E3, targets are made of components.** The API header's placed-address structure gives a depth
  target as depth samples plus an HTILE (compression metadata), a depth-stencil target as those
  plus stencil samples, a non-multisampled render target as colour samples plus CMask and DCC, a
  multisampled one as colour samples plus CMask, FMask (which sample holds which fragment) and
  DCC; resource flags deny or force each kind of metadata. The bytes of the samples in title memory
  are therefore not the target's values without its metadata: a fill from them would be wrong,
  and the title's own work (clear, draw, discard) is what gives the target its contents.
* **E4, discard.** The API header exposes a discard of whole subresources or rectangles of them,
  the call a title makes instead of a clear when it overwrites a target. With E3 it is the
  console's way of initialising a target; nothing the title expects lives in a target's title
  memory before its first clear, discard or draw. (The rule that a placed target must be
  initialised so is the platform's documented contract; the header gives its API, not its text.)
* **E5, DirectStorage completion order.** The storage header: a status entry is written when every
  request enqueued before it completed, with the first failure in enqueue order since the previous
  entry; it may be enqueued again only once complete. A fence signal and an event are written
  when every request before them completed. A queue keeps its requests until Submit (or half
  full). A cancelled request may or may not do its read and is counted as a failure neither in a
  status nor in the error record. Our lanes follow it (`Lane::flush`); **the cancel did not**: it
  marked a cancelled read E_ABORT in the status after it. Fixed (cd79cae, `Lane::cancel`), test
  `ds4_cancel_by_tag_drops_unstarted_reads_without_a_failure`. The half-full submission stays
  behind `XUMA_DSTORAGE_HALF`: our requests start at submission and the title fills their page
  lists in its own Submit (dstorage.rs `half_submits`), while the console reads them when the
  hardware runs the request.
* **E6, build description.** The API header: a build names its destination, its inputs (type,
  flags, count, layout, geometry or instance pointer), an optional source and a scratch; the flags
  are allow-update 0x01, allow-compaction 0x02, the two preferences, minimise-memory 0x10,
  perform-update 0x20, and a console dehydrate flag. An update is a build with flag 0x20 and the
  source set; destination and source are separate fields, so an update may be in place or into
  another structure. Ours takes both (in place when the destination is the source).
* **E7, the builder's rehydration rules** (builder library, read-only): a rehydration's source must
  be a dehydrated structure in CPU-readable memory, and the update flag is refused with it. The
  runtime records rehydrations as builds without a source (xuma-gpu-vk `hwrt.rs`).
* **E8, instance record.** The API header: 64 bytes, a 3x4 float transform, a 24-bit instance id
  and 8-bit mask, a 24-bit hit-group offset and 8-bit flags, then the bottom level's GPU address in
  the last 8 bytes: what `rt_inputs.comp` reads and `xr-rt-probe` writes.
* **E9, the builder's copy** (builder library, read-only): its copy entry point calls the
  compaction (a GPU copy of the structure) for mode 1 and does nothing for every other mode,
  clone included. `plan_copy` named the source's structure at the destination of a clone and
  forgot the destination of a tools' mode; it now does nothing for them (xr76 had only mode 1).
* **E10, postbuild answers** (API header and builder library): types 0 (compacted size) and 3
  (current size) are written by one GPU program from the built structure, type 2 (serialization)
  by another, and the offline statistics are refused for builds at run time. Ours come from the
  built structure too (ee441c1): the compacted and serialization sizes from size queries the GPU
  copies into the title's addresses right after the build, the current size the structure's own.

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
* Guard notes are refilled as named (measured, 43313ea): checking that a guard block's bytes
  changed means reading 64 KiB without faulting, 4 to 35 us of the front thread before any hash;
  the part refill it would save costs 0.5 to 1.2 us of planning (its runs found by two binary
  searches in the shape's runs sorted by tiled offset) and a few small copies on the GPU. The
  check (1b94fe8) cost more than the refills and was removed. Measuring also found the part
  refill's first planning walked every run of the block (360 us for a BC7 level), now O(log n).
* One barrier sequence for a submission's fills (43313ea), with exact stages, where each fill had
  two or three barriers from and to every stage. No CPU wait on staging: a fill with no staging
  now goes with a later submission.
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
* `ring.rs`: the RT rings (`Ring::alloc_within`, used by RT only) charge `Account::RtScratch`.

vkback is cited where it shows what the title needs (functional reference); the semantics rest on
E1 to E10.
