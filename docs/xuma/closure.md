# Closure of the foundations: C0-C9, DS-0..DS-4 (lead, 2026-12-06)

The single working list until the foundations are closed. Each item: what, the group it is fixed
with, its deterministic synthetic test (production entry points), state. Groups are fixed and
tested together, then one non-STRICT inventory run, then STRICT validation runs. No new audit, no
optimisation, no individual visual fix; disabled optimisations are listed at the end.

## Group A: nothing silent (C9.7, C6, C5 loudness)

| Item | What | Test | State |
|---|---|---|---|
| A1 (C9-6, P2-F) | A fence or value wait given up at a present is a rule-32 error (the dependency did not hold) | live: a queue waits on a fence signalled after the present | **done**: test `a1_a_fence_wait_given_up_at_a_present_is_loud` (tests/live_contracts.rs: the live event harness, a process of its own) |
| A2 (C9-7, P2-H) | Hardware RT: a copy whose source has no host structure, and an instance that resolves to no bottom level, are rule-32 errors | hwrt unit: copy of a missing source; top build naming an unknown bottom | test `a2_an_rt_copy_of_a_missing_structure_is_loud`; vk201/vk202: unresolved instances found (each address built once, forgotten once); A2 fix: forgotten bottom levels suspended and restored when their address shows the pages they were built in again, buried when it shows other pages. Code done (copy: rule-32; instances: counted by the prep shader in the used bitmap's extra word, rule-32 at retire); test open |
| A3 (C9-9, P3-J) | A draw or dispatch given up after 60 s (pipewait) is rule-32; the dead lag-drop path (`dropped_lists`, `lag_limit = u64::MAX`) removed | pipewait unit | done: pipeline wait given up and lag-dropped lists are rule-32 (the lag path stays, dead in the game, now loud) |
| A4 (C9-8, P2-I) | Device-scope coherence on the target card and driver: `vk-scopetest` run on the RX 7800 XT, result written in C6 | the tool itself | **done** 2026-12-06: RX 7800 XT, AMD Windows driver, 2^20 leaves x 8 rounds, all 8 scope modes: 0 stale loads, 0 wrong nodes (device scope kept: required on RDNA4/RADV where it was proven) |

## Group B: one authority per byte (C9.3)

| Item | What | Test | State |
|---|---|---|---|
| B1 (A1/P1-K) | A copy ahead of its title memory (`gpu_ahead`) is never refilled or replaced from title memory (`hold_lower`, `upload`, `supersede_placed`): the levels it holds are taken from the image (GPU copy) or the op is a rule-32 error | memory_contracts: GPU-copy a pattern into level 2 of a placed texture held from level 2, write a view from level 0, sample level 2 | loud: the three paths are rule-32 and keep the copy (hold_lower, refill) instead of taking older bytes; vk194-vk196 counters: 0 in the game. Carry-over from the image if it ever fires; test open (placed views in the rig) |
| B2 (P1-B) | A placed view of another description over the memory of a GPU-written image (another format width, levels, size, a depth target, another alias address, a buffer view) reads the image's bytes (a view of it where Vulkan allows, a copy from it at the consumer's position) or is rule-32 | memory_contracts: target written by a draw, then (a)-(d) consumers | loud for the certain case: a view of another description placed at the exact start of a texture the GPU writes is rule-32; partial overlaps need the title-memory footprint of images (not their Vulkan size): open; test open |

## Group C: order and writers (C9.2, C9.5)

| Item | What | Test | State |
|---|---|---|---|
| C1 (C9-2) | Queue-order module: batch write set by queue position (reported GPU writes; with C2 the writer sets) | unit | open |
| C2 (C9-3) | Translator store reflection per program (unordered slots by table or index, root views, by-address roots) as a C7 convention, read by vkback | vkshader unit on a store corpus | code: `HostShader::stores` (buffer, image, global/flat, scalar stores and atomics, from the console instructions, computed at `emit` for every form; UNKNOWN outside it), meta `stores`, `Translated::stores` (None for older metas: may store). Coarse (kinds, not destinations): destinations are the next refinement |
| C3 (C9-4, P1-D) | Clamp prologue kept only when no op of the epoch can write the indirect record (writer sets), else the clamp at its op | memory_contracts: dispatch stores args through a table view, indirect draw | code: a clamp after any op that may store (since the prologue opened) is put at its own op; staged-copy case rule-32 |
| C4 (C9-4, P1-E) | Exact homes, depth twins, write-back kinds kept by content version and writer sets, not by table-read hooks | memory_contracts: indexed exact home after a CPU write | exact homes: a stale home (registry, list start) is copied before the next op without a hook (unit test); GPU stores of other ops into those bytes need store destinations (C2 refinement); twins and write-back kinds open |
| C5 (C9-4, P1-A) | Fill placed at its consumer when a GPU write of its source is in the batch write set (the buffer-copy case already holds: guard test) | guard test + shader-store variant after C2 | open |
| C9-1 | Console descriptor semantics | vk196: 343 of 33.6 M table-slot reads had other words at the Execute than at the call's recording: record-time capture is faithful; C9.4 fixed in CONTRACTS.md | **closed** |
| C6 (C9-10) | Descriptor content at queue positions: serial recording done (d9a3c02e, test); parallel recording carries call positions (pass H, disabled until then) | c9_a_slot_changed_inside_an_execute... | serial done |

## Group D: C0 authority checks (remediation steps 1c, 5)

| Item | What | Test | State |
|---|---|---|---|
| D1 (1c) | `Retiring(serial)` in the ledger: a page given back while GPU work names it is retiring, not free, until the timeline passes | ledger unit + xmem_pool | **decided**: covered by the in-flight tracking (always on): the title releasing or remapping pages its unfinished GPU work names is rule-32 (0 in the game). A Retiring state would only change what follows that violation; the console has none (the title's discipline), so XUMA keeps it loud rather than adding a state the console lacks |
| D2 | STRICT owner check: a transition by a component that does not own the page is rule-32 | ledger unit | **done**: `Refusal::NotOwner`: the title's calls (`map`, `free`, `unmap`, extents) change Pool/Section pages only, umem's (`show_committed`, `free_committed`, `unmap_committed`) Chunk pages only; a refusal changes nothing; umem's refusal is rule-32 (test `each_kind_of_page_is_changed_by_its_owner_only`) |
| D3 | STRICT poison binding: freed/retired pages bound to a poison page on the GPU side so a late read is seen | xmem_pool + GPU test | **decided**: not a production mechanism: an unbound sparse page reads zeros on the console's equivalent path too (no page there); a poison pattern is not detected without shader checks. Late GPU accesses are caught where they are set up (in-flight tracking) |
| D4 (P1-12) | Page-granular recycling of freed pool pages (the ignored test) | p1_12_freed_pages_are_recycled_page_by_page | **deferred** (dormant: the title makes three physical allocations and recycles pages itself; past the pool is rule-32, C1). Design: pool chunks shared between allocations, a free list of pages per chunk, pool release per chunk when its last page goes |
| D5 | Renderer held behind the title in tests (step 5) | step5 harness | the live event harness exists (tests/live_contracts.rs: vicrec events into `Live`); further contract tests use it |

## Group E: budget (P1-11)

| Item | What | Test | State |
|---|---|---|---|
| E1 | One enforcing authority: every device allocation within the limit or reclaimed for; device room kept for allocators without a reclaimer (d9a3c02e) | p1_11 tests; vk200: overruns 0 | partial: vk200 still 5 overruns (RT structure block, RT scratch, upload) |
| E3 | (see group E3 below) Capacity: with every mechanism in place (E1, E2), the boat scene's working set passes the VRAM limit (vk203: 16 overruns, image blocks with nothing evictable: ~10 GB of texture copies shown by slots, besides the title's memory). Overruns stay rule-32 (STRICT aborts). The structural answer is one physical identity for textures (copies are a second home: textures in place on VRAM-homed title pages where the layout allows, pass A/C), not a looser limit | STRICT run with the boat scene | open (blocks STRICT validation of the boat scene) |
| E2 | One device-memory suballocator for images **and** buffers (RT structures, RT scratch, upload rings): their memory comes from the arena's blocks (memory allocated with device addresses), so the room the reclaimer makes inside blocks serves every consumer. Cause: fragmentation; vk200 had 2 GB free inside image blocks while a 256 MiB RT block found no device room (a block with one shown image cannot go back to the device) | memory_contracts: at the limit with fragmented image blocks, an RT structure and a scratch range are made without an overrun | **done** (code 86c26741 + scratch block size and memory type fix): test `e2_rt_heaps_take_arena_room_at_the_limit_without_an_overrun` (the contracts' device now has hardware RT, as the game) |

### E2 design

1. Arena blocks are allocated with `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT` (`MemoryAllocateFlagsInfo`)
   so that buffers with device addresses can be bound inside them, beside images.
2. The device heaps of hwrt (`BufHeap`: RT structures, RT scratch) and the fill path's upload ring get
   their blocks as **arena pieces** (`arena_memory`: the reclaimer is in that path), each block a
   `VkBuffer` bound at the piece; their block size becomes at most a quarter of an arena block (the
   arena's piece limit). An allocation larger than that takes memory of its own through the same
   reclaimer (`reclaim(piece: false)`).
3. hwrt plans in two phases: the sizes first (prebuild queries, no allocation), then the renderer
   provisions the heaps (blocks from the arena, reclaiming as needed) outside any borrow of hwrt,
   then the plan allocates from provisioned heaps; a heap short of room after provisioning is a
   rule-32 error, never a silent drop.
4. Test: memory_contracts, the VRAM limit set with image blocks fragmented (every block holds a shown
   texture), then an RT structure and a scratch range: made from pieces, no overrun.

## Group E3: the unified memory exploited by the renderer (lead, 2026-12-06)

Part of the closure, after C0-C9 and DS-0..DS-4. vk203 measured ~10 GB of texture copies in VRAM
besides the title's own memory: incompatible at that scale with one physical identity per page,
placement by use and the fewest redundant representations. Not answered by a larger budget, lower
fidelity, hidden overruns or more eviction; no new architecture: the one built (umem, ledger,
derived registry, C8/C9) is exploited fully.

| Item | What | Measure / test | State |
|---|---|---|---|
| E3-1 | Re-evaluate passes A and C with every guarantee now in place (C0-C9, DS): earlier runs' conclusions are not taken as still valid | targeted audit (Fable, worktree ../wt-passa, branch xuma/pass-a-reassessment, report docs/xuma/pass-a-reassessment.md), started 2026-12-06 while C0-C9/DS are closed; **its conclusions are brought up to date against the final code of C0-C9 and DS-0..DS-4 before the A/C and E3 integration starts** | audit running |
| E3-2 | Census of what the renderer holds: which resources use the title's pages directly (buffers, by-address, in-place images), which need a derived representation, by category, with bytes | a census line per window (images in place / copies by reason: tiling, format, mips, aliasing, GPU-written), measured in a run | open |
| E3-3 | Each derived category classified: a Vulkan constraint that cannot be avoided (a layout Vulkan cannot sample in place: tiled or swizzled formats, compressed layouts) or a limitation inherited from Boxon (a copy kept where an in-place image or view would do) | table in closure.md with the evidence per category | open |
| E3-4 | In-place resources generalised wherever technically possible (linear layouts, buffers, render targets and GPU-written textures in their pages where the layout allows): no copy beside the page | memory_contracts tests per category (in place, coherent through C8/C9) | open; **S1 done 2026-12-07** (`vk-linprobe`, CONTRACTS.md C1 driver facts): LINEAR images of uncompressed formats match the console's linear layout byte for byte with levels, layers and 3D, and can be sampled, stored to and rendered to; BC and depth cannot. The S5 gate covers every linear uncompressed non-depth shape |
| E3-5 | RAM/VRAM placement by real use (umem homes), no needless migration, no ping-pong (pass A rule) | run: placement counters, migrations per page, no ping-pong | open |
| E3-6 | What truly needs a layout conversion keeps one coherent derived representation with controlled lifetime and residence (C8/C9, budget) | the census: derived bytes = conversion-only | open |
| E3-7 | Budget respected in gameplay: 0 overruns in the boat scene and the cut scenes, with E3-4..E3-6 | STRICT runs | open |

The architecture is finished only after C0-C9, DS-0..DS-4 and E3, with the memory budget actually
respected in gameplay.

### E3 decisions (lead, 2026-12-07)

* The audit's conclusions (docs/xuma/pass-a-reassessment.md) and its plan S0..S7 are approved.
  Order: finish C0-C9 and DS-0..DS-4, bring the audit's conclusions up to date against that code,
  then S0..S7.
* S6: the old VRAM homes (homes.rs, devheap.rs, writes by home, in-place pins) are deleted: not
  C0-C9 conformant. **Dynamic RAM/VRAM placement stays a capability of the target architecture**,
  re-evaluated in pass H on objective measures; any future implementation goes only through the
  ledger: transactions, generations, leases, dependencies.
* Today's need for Xbox/Vulkan layout conversions is not an absolute impossibility to reduce them
  later.
* S2 (staging, rings, detile tables to host memory) also measures its effect on PCIe traffic and
  GPU performance.
* S3 (arena): the allocator reasons on the ranges really available, their contiguity, alignment
  and lifetime, not on the sum of free space.
* S2 and S3 resolve E3 structurally, with no artificial budget increase.
* Final validation: several consecutive STRICT runs, no overrun, no corruption, no graphical
  compromise.

### E3 steps, state (2026-12-07)

| Step | State | Evidence |
|---|---|---|
| S0 census | done (443eeb43) | vk207: every block made past the limit is a 64 MiB RT heap block; the arena then holds ~2.0-2.3 GB free in holes of at most 52-58 MiB; RT heap blocks in the arena 27 (~1.7 GB); images in place 8,851 (~24 MB) |
| S1 driver probe | done (65c03319) | `vk-linprobe`: LINEAR uncompressed images = the console's linear layout byte for byte (levels, layers, 3D; 9/9 shapes); sampled, storage, colour attachment. BC, depth: no. CONTRACTS.md C1 |
| S3 arena classes | 586fcacd strict classes: vk208 worse (52 overruns, all RT); classes made a preference with fallback to real ranges; vk209 measures, with the VRAM share per account and ring peaks (S2 census) | Blocks by class (RT heap blocks, GPU-written images, texture copies); an empty block takes any class; at the limit only a copy is served by holes (copy blocks), any other class by whole blocks emptied; reserve and texture placement count the copy class's room. Tests: `arena::s3_classes_keep_whole_ranges_for_rt_heap_blocks_among_interleaved_copies`, `e2_rt_heaps_take_arena_room_at_the_limit_without_an_overrun` (idle copies evicted by whole blocks) |
| S2 host memory for CPU-written, GPU-read-once data | done for the run ring (64 MiB) and the detile tables (~660 MB): vk210 overruns 1, GPU time unchanged (P50 81.4 -> 82.0 ms). Kept in VRAM by need: the fill ring (255/256 MB used, full 16 times: a GPU -> GPU intermediate), exact copies (256 MB), descriptors (408 MB). The upload ring (128 MB host) was never used: to size or drop with S6 | run ring, detile tables, zero buffer, staging to host memory; fill ring and exact-copy buffer sized by need; PCIe and GPU measured |
| S5 in-place linear with levels, layers, 3D | written and tested: `make_linear_in_place` compares every subresource with `TextureInfo::linear_subresources`; test `s5_a_linear_texture_with_levels_and_layers_is_in_place`; the tests that needed a copy use a swizzled layout (`copy_layout`). vk211: 8 textures with levels/layers/depth in place (small share), 0 overruns; render targets wait for B2 |
| S4 | open | GPU-written images keyed by pages (B2 footprint) |
| S6 delete homes, devheap, pins, GTT spill | done: umem homes.rs, devheap.rs, pins, parking, placement thread, PoC hot pages, the HLE home branches (files, DirectStorage, xmem), gpu-vk hooks, the copies' GTT spill (never taken), the superseded DS admission helpers; `memory_in_place` -> `memory_of`. `xmem_pool`, `xmem_pool_pressure`, umem and vkback suites pass. ARCHITECTURE.md section 3 states the policy |
| S7 STRICT runs | done (35a60f2e) | vk235, vk236, vk237: three consecutive whole STRICT runs, 0 rule-32 |

Fixed (identity by page number; test extended), DS-0 (vk207 24, vk208 20 at the start of play): "a DirectStorage destination's pages changed
between the title's Submit and the write": in every case the same page numbers with the generation
one higher (`ledger::map` bumps the generation at each map: the title mapped the same page at the
same address again between Submit and write). To decide (DS, not E3): identity = page number
(the bytes land where the title's address shows them, as the console's DMA through the GPU's VA at
write time) or (page, generation) (today: also flags a free and reuse of the same number). Next
step: log the transition kinds between the two moments (`Transition` stream), then fix the rule
at its source; no crash or corruption tied to it so far.

Pre-existing, not E3: `vkback/tests/policy.rs` fails on file sizes (vkback lib.rs 3,551 lines,
umem lib.rs, live.rs, execworker.rs, gpu-vk watch.rs), unregistered toggles read by gpu-vk
(BOXON_HW_RT, BOXON_DIRECT_*, BOXON_BVH_MISS...) and three direct `cmd_*` calls in shtest.rs:
debt to clear with the closure's code cleanup (S6).

## Group DS (after A-E)
### DS state (2026-12-06 night)

| Step | Done | Tests |
|---|---|---|
| DS-0 | destination identity (ledger page and generation) at Submit vs at the write, rule-32 on change; two queues writing the same bytes at once rule-32; vk204: 0 of both in the game | `ds0_a_destination_whose_pages_changed_since_submit_is_loud` |
| DS-1 | a queued read holds its file (refcount until done or dropped); a status dropped by close gives its use back; a command on a closed queue is rule-32 | `ds1_a_queued_read_holds_its_file`, `ds1_a_status_dropped_by_close_gives_its_use_back` |
| DS-2 | order across all queues by physical footprint (ledger page numbers, page lists read at Submit): two requests over the same bytes land in submit order whatever addresses, aliases or lists name them; write leases in the ledger from Submit to report (unmapping or freeing a leased page is rule-32); no timed waits: page-list poll, page-write retries and read retry sleeps removed (rule-32 instead), self-submission of a full queue rule-32 | `ds2_requests_over_the_same_page_land_in_submit_order_across_queues`, `a_leased_page_unmapped_or_freed_is_loud`, `a_read_into_memory_that_stays_guarded_fails_loudly_without_waiting` |
| DS-3 | one completion sequencer: status entries, fence signals (EnqueueSignal 0x28, through the fence's Signal) and events (EnqueueSetEvent 0x60) in one queue order, each after every read before it landed and was reported (C8); error record (RetrieveErrorRecord 0x50, layout from Darner) and error event (GetErrorEvent 0x48) | `ds3_marks_come_after_the_reads_before_them`, `ds3_a_failed_request_is_in_the_error_record` |
| DS-4 | CancelRequestsWithTag (0x38): unstarted matching reads fail with E_ABORT, their files and leases released; Query (0x58), Query1 (0x68); the title calls none of these slots in the game (no 'runtime method not implemented') | `ds4_cancel_by_tag_fails_unstarted_reads_with_abort` |

C4 measure (vk206): **329 depth-twin slots reached only by a computed index** (no table read names them): a shader may store to the twin with no per-op hook, so the plane it writes never returns to the depth texture and an indexed read may see an old plane. A real gap; a correct rule needs which ops may write which slots (bindless: store destinations); handled with E3 R6/S4 (twins only where written) and the store-destination refinement of C2.

C3 cost (vk206): 1,004,166 clamps put at their own op (conservative rule), P95/P99 unchanged (236/462 ms); listed with the disabled optimisations.

C8 open item, analysed 2026-12-07 (vk211/vk212: 16 a run, BC3 sRGB and RGBA8 render-target copies,
reported range wholly inside the texture, no "cpu sync" line): the synchronisation on CPU access
(cpusync.rs) did not run for these stores; cpu-access-sync.md names the case "a copy that became
GPU-written after its guards were set". Next step: the report's stream position against the
position at which the copy became ahead (TexWatch to record it): a store earlier in the stream than
the GPU write is ordered before it (the console's bytes are the store's, then the GPU's texels),
which a page-range refill made before that GPU write would give; a store later is a missed
synchronisation. Pass C.
**vk214 (discriminator): all 16 stores came after the GPU write that put the copy ahead, by 5,000
to 17,000 events: missed synchronisations.** Cause: the SYNC mark of a copy is asked of the PE side
by the renderer when it records the GPU write (texwatch.rs `sync_on_store`, outbox, watch/live.rs
`live_guard`), and the renderer runs thousands of events behind the title: the title's store into
the copy's memory comes before the PE side knows the copy is GPU-written. Fix (pass C, design of
cpu-access-sync.md "marks on every copy the GPU may write"): the PE side marks the destination's
blocks for synchronisation when it records the write (CopyTextureRegion/X, ResolveSubresource,
render and depth targets bound, clears, unordered writes: the destination resource's title range,
known to the PE side's resource table), an early mark kept until the renderer's own marks cover
that stream position (an extra synchronisation costs one round trip and finds nothing ahead;
never a wrong result). Needs the PE side to read destinations out of the recorded arguments
(record.rs records generically today).
**vk215 (eeb23090, early marks on copy and resolve destinations): unchanged, 16 errors (59 reports
on 3 BC textures, all after the GPU write), while 352 synchronisations ran (3,147 copies written
back, none failed).** The early marks are kept (they close the race the design names) but these
stores do not reach the fault handler's synchronisation: next hypothesis, the writes are noted by
a runtime thread (a DirectStorage worker or a kernel read, `live_note`), which never synchronises
(`vklive::sync_access` returns at once on runtime threads). Next step: name the noting path in
the report (fault, DirectStorage, kernel), then order such a write against the copy's write-back
at the request's Submit (DS-2 leases give the position) instead of at the store.
**vk216 (0058feec, kernel writes synchronised before they open blocks): unchanged (16 errors; 71
reports on 5-6 textures; 410 synchronisations, none refused).** Three attempts without progress:
this line stops here (rule of the night). What is known: the stores come after the GPU write, are
reported by page, and are neither faults nor kernel reads through `writing`/`kernel_writing`. Left
unverified: DirectStorage workers (runtime threads, never synchronised) and writes through
another view whose cover is stale. Next approach (not a fourth tweak): name the writer in the
report itself (the guard report carries its origin: fault, kernel, DS, cover), one run, then fix at
that origin.

C8 open item (every run, ~50 a run): "a CPU store reported by page over a texture copy that holds GPU writes not in title memory (the store is not applied)": the title's CPU stores into memory whose GPU-written copy is ahead; loud; the merge of such stores (cpusync, step 3) does not cover these cases: to classify (which textures) and resolve in pass C.

Seen again (lead, 2026-12-07): the indoor RT/shadow flicker (vk191-vk193; absent from vk200 on,
after C9-10) in vk223's prison scene (e4d67001: C8 synchronisation by page through every view,
about_to_write before DirectStorage's writes). Not seen by the lead in vk221/vk222. Recorded, not
chased during C8 (closure rule). Lead, same day: seen once only, the known intermittent flicker,
not tied to these changes (pass F/G item, as before).

Pass E open item (from C9-7): bottom levels whose bytes the title relocates into other physical pages at
the same address (vk204 diagnostic: the address shows other pages) have no host structure there
(audit P2-H, relocation by copy): rule-32, kept loud.
2026-12-07: P2-H implemented as the audit asked (a raw copy relocates a structure; a suspended one
takes the structure its new pages hold): vk213 counts 0 of both, so the bytes do not move by raw
copies and the new pages hold no structure we built. Without the hybrid builder nobody writes the
console structure's bytes, so whatever the title copies when it relocates them (CPU, compute,
DMA, then a remap) carries no identity. **Design for pass E (identity by content):** at each build
the GPU writes a token (magic, host structure index, generation) into the first bytes of the
console structure at its destination, as the console builder writes its header (a GPU write of
title memory, reported with the structure itself as owner so it does not invalidate it); the
top level's prep pass resolves each instance by reading the token at the instance's address
through the title window (then the index table), not by the address. Any relocation the title
makes (it copies the structure's bytes, whatever the engine) carries the token; an address whose
token is absent or stale stays a loud unresolved instance. Test: a structure whose bytes are copied
by the CPU to other pages, then shown at its address, resolves.
**vk217 (4646e1e0, tokens written by the GPU into the console bytes at each bottom-level build):
device lost at present 1605, in gameplay. Reverted.** The console bytes of a structure are not
ours to write: translated programs that keep a traversal loop on the software walk read them (the
hybrid builder's note: "loops left on the software walk read structures nobody writes"), and a
token is a header they follow. Identity by content needs either every traversal lifted to RayQuery
(then nothing reads those bytes; to verify by the translator's census before trying again) or a
token outside the structure's bytes (a side table keyed by the title's pages and their copies,
which brings back the question of how the title copies them).


DS-0 evidence, DS-1 lifetimes, DS-2 destination leases and cross-queue order (P1-6), DS-3 one
completion sequencer, DS-4 cancellation and API surface (dstorage-integration-audit.md, remediation.md
"DirectStorage").

## Validation

After each group: memory_contracts + vkback lib + umem + boxon-hle tests; one non-STRICT run
(inventory), fixes, then STRICT runs (`VKB_STRICT=1`, several consecutive, scene changes) for the
closure.

## Optimisations disabled for correctness (to bring back properly)

| What | Why | How to bring back |
|---|---|---|
| Parallel list recording (`VKB_LIST_THREADS` default 4 -> 1, d9a3c02e) | its pre-pass runs a list's slot reads before recording it: no queue position for a slot change inside a list (C9.4) | the pre-pass records each slot job's call position; tapes cut at scope positions; merge places each scope's update |
| Shared clamp prologue (one per epoch) | a clamp after an op whose program may store cannot read its record early (C9.2, closure C3) | with store destinations (not only kinds) in the reflection, keep the shared prologue when no store can reach the record |
| RT heap blocks of 256 MiB | blocks come from arena pieces (closure E2): at most a quarter of an arena block | none needed |
| One slot update per submission (P1-10) | replaced by slot scopes where a slot changes after ops of the submission | none needed (scopes only where bytes change) |
