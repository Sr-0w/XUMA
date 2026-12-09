# Pass A: VRAM homes by use (design, 2026-12-04)

Lead's order: audit-vk27.md grouped pass A-E, A first. ARCHITECTURE.md sections 2-4 are the target;
this is how umem gets there. Status lines at the end.

## What is there today (read 2026-12-04)

* Every umem chunk on Windows is a page-file section mapped in our process and imported into Vulkan as
  host memory (`os_win.rs` `make_chunk` -> `import_host_pointer_chunk`), whatever its `Kind`:
  `Kind::Vram` only picks the host-pointer memory type the driver allows (system memory). **No title
  byte lives in VRAM**; the GPU reads all of it over PCIe (vk27: GPU 91 ms/frame, the serial
  single-group passes of the RT builder pay dependent loads over PCIe).
* The pool (XMemAllocatePhysicalPages, 6.3 GB + 0.77 GB WC) is backed by 64 MiB chunks entered at a
  pool chunk's first view (`PoolState::backing`), one kind per chunk. CPU views: `MapViewOfFile3` of
  the chunk's section at the title address. GPU views: sparse binds of the chunk's `VkDeviceMemory`
  into the title windows (8 x 16 GiB, `binds.rs`), ordered against vkback's reader timeline.
* Title views of pool pages, census (vk55): 6.27 GB allocation shown cpu+both / gpu+both /
  cpu+gpu+both; 0.77 GB shown write-combined only. Almost every page has a CPU-reachable view
  *somewhere*; whether the CPU really touches it is the question (`BOXON_UMEM_CPU_PROBE`, vk63).

## Target

A physical page (64 KiB of the pool, or of an XMemAlloc block) has one home: RAM (section, CPU views
mapped at the title addresses) or VRAM (device-local memory; every CPU view at a title address is a
no-access placeholder; HLE writers reach it through the chunk's own host-visible BAR mapping).

1. **Per-page home.** `PoolState::backing` stays the default home per 64 MiB pool chunk; a page whose
   home differs from its chunk's has an entry in `PoolState::moved: HashMap<page, (chunk, off)>`.
   Lookups (`pool_view*`, `read_backing`, HLE writes) take the page's home, not the chunk's.
2. **Reverse map.** `PoolState::shown: HashMap<page, SmallVec<(addr, cpu)>>`: every title address the
   page is shown at, so a migration rebinds every alias (one physical identity, all views).
3. **VRAM chunks.** `Kind::Vram` allocates device-local + host-visible memory (ReBAR type), not a
   section: `RawChunk::handle = OsHandle::Device { mapped }` with the driver's mapping for HLE writes.
   No CPU view at a title address can map it: `map_view` of a VRAM page = `map_none` placeholder
   (reserved, no access), remembered as "CPU view parked".
4. **Migration (one mechanism, both ways).** `Memory::migrate(pages, to)`: under the state lock
   claim the pages (`busy`), then without it:
   a. allocate the new homes (64 KiB pages of a chunk of the target kind, runs of up to 2 MiB);
   b. wait for the reader timeline value covering all GPU work submitted before the decision (the
      only work that may still write the old home);
   c. copy old -> new on the GPU (one command buffer on umem's queue, one fence per batch);
   d. queue the sparse rebinds of every GPU alias to the new home (the bind waits on (b), later
      reader submissions wait on the bind: `binds.rs` order);
   e. RAM target: map every CPU view from the new section; VRAM target: park every CPU view;
   f. retire the old home to the graveyard, freed once the bind flush and the reader timeline passed
      (`bury`, existing rule).
   No second copy is ever visible: the CPU views are parked or unmapped during (b)-(e) and a CPU
   access waits in the fault handler; the GPU sees old or new, never a mix (one bind per page).
5. **CPU fault -> RAM.** A vectored handler (registered first, before the write guards and the
   crash handler) catches an access violation on a parked view: `migrate([page run], Ram)`, map, let
   the access run again. Pinned in RAM after it (hysteresis: a page that went back to RAM twice stays
   there; counted).
6. **GPU-steady -> VRAM.** A sampler thread parks random RAM pages of the CPU-reachable spaces for a
   window (as `cpuprobe.rs`): a page not touched by the CPU in `K` windows while the GPU binds name it
   is migrated to VRAM in batches, under the VRAM budget (VK_EXT_memory_budget, headroom for vkback's
   images and arenas). Initial home stays RAM (today's behaviour: safe start, no fault storm at boot).
7. **HLE writers.** DirectStorage (`write_physical`, `page_window`) and the other HLE writers ask umem
   for the page's home: RAM -> the section view as today; VRAM -> the BAR mapping (write-combined,
   sequential writes only; no reads through it).
8. **Kernel writes.** A kernel API writing a parked page (ReadFile into title memory) fails with
   ERROR_NOACCESS instead of faulting: HLE file reads into title memory touch (fault in) the
   destination first; pages the title hands to host kernel32 calls directly are pinned in RAM
   (counted, rule 32 if one fails).

## Invariants (STRICT)

* One home per page; the ledger (`PoolState`) is the only truth; every bind and CPU view is checked
  against it in STRICT after each migration batch.
* A parked CPU view is never readable; an unbound GPU page is never read (poison page in STRICT).
* Migrations are counted per direction, with bytes, waits and copy time; a page that bounces twice is
  pinned and reported.

## Order of implementation

1. umem: per-page home table + reverse map + VRAM chunk kind + parked CPU views (unit tests).
2. umem: `migrate` (both ways), graveyard reuse, counters.
3. boxon-hle: fault handler, HLE writer routing (DirectStorage), kernel-write guard.
4. Sampler + budget.
Then B, C, D; then one non-STRICT discovery run, global analysis, STRICT validation.

## Status

* 2026-12-04 19:50: design written; vk63 = CPU probe discovery run (which CPU-reachable pool pages
  the CPU really touches) to size the VRAM share and the fault rate.
* vk63 (CPU probe, before world entry): of ~3,500 sampled CPU-reachable pool pages, 4 read and 3
  written by the CPU in 100 ms windows (< 0.2 %): VRAM homes with fault migration are viable.
* 2026-12-04 21:10, commit 60f7683a: pass A implemented (devheap.rs, homes.rs; routing of binds,
  CPU views, read_backing; copies in the bind flushes; placement thread; fault handler; write-watch
  hook; DirectStorage pre-touch; vkback in-place pins and self-read fallback).
* vk64 (first run): 44,427 pages to VRAM (2.5 GiB), 3,692 back (3,846 faults, 1.8 ms each on
  average), 629 pages touched while watched, 85 pinned in place. Died on a rule-32 stop: a parked
  view in the HLE's own pool window (not umem's placeholders) could not be mapped again (error
  487). Fix: views in our own window are parked by protection (no access, still mapped to the RAM
  page) and restored by protection; title addresses keep placeholders. vk65 checks it.
* vk65-vk76 (fixes, in order): views with mixed protections (thread stack guard pages) are never
  watched (one restore per 64 KiB lost them); only read-write views are watched (a read-only view is
  the write watch's guard); the VRAM room comes from the driver's budget less 3 GiB headroom and no
  watching happens without room; kernel writes into title memory (ReadFile, fread, DirectStorage raw
  reads) touch parked pages first and those pages are not watched/moved for 30 s; a fault finds a
  view in any of our transitions (PARKED set before WATCHED cleared, access restored before an entry
  goes, the handler looks again ~20 ms while a page is no-access or a placeholder).
* Loading stalls (vk67-vk72, the title idle, no thread in umem): with every CPU-viewed pool page
  eligible. Copies verified exact (vk72). vk73 (nothing moved) loaded. Eligible now: pages the title
  shows in a GPU space (GPU-only, write-combined, GPU-cached 'both') and not in its CPU-only space
  (heaps; what it hands the kernel lives there). viewspace.rs classes reach umem through a hook.
* vk77: loading progressed, world reached at 14.4 fps, but 47.8k of 104.7k moved pages came back
  (53k faults, 372 s waited): 28k DirectStorage writes into recycled streaming pages. Fix (720c9365):
  HLE writers write VRAM-homed pages through the BAR (write_physical by page home; no in-place decode
  window over pool pages while homes move; address destinations made aside and written by home).
* Open: the fault path waits for all submitted GPU work (~7 ms each); the cpu+gpu+both pages (~4 GB)
  are not eligible yet (what in them stalls the title is unknown).
* vk78-vk82: races fixed (HLE write vs pending inbound copy: 331526da; aligned aside buffer for
  routed ReadFile: 212c3734); vk81/vk82 still idle early (3 draws/frame, 0 faults, 0 HLE writes):
  cause not found. vk83 (`UMEM_HOMES_DELAY_S=200`: moves start in the world) reached step 5 of the
  opening (boat talk), picture matches the console reference (user's video, 2026-12-04).
* **vk83 verdict (gameplay)**: pass A as it is costs more than it gives: 2,079 faults, 482 s waited
  (~230 ms each: a fault waits for all submitted GPU work, several frames in the world), 6,375 moved
  / 1,945 back, 277 MiB resident; GPU 84-88 ms/frame vs 55-71 ms before the moves. Faults are mostly
  the title's asynchronous (OVERLAPPED) file reads into resource pages (kernel writes, not routed).
* Next (design): (1) a cheap fault: read faults map the RAM page read-only at once after a CPU copy
  from the BAR, the GPU copy back runs when the reader passes, write access then; only writes wait;
  (2) pages a kernel call wrote stay in RAM (pinned), or async reads are routed aside like sync ones;
  (3) longer observation. Pass A stays off by default until a run shows a net GPU gain without stalls.

## v2: placement by real use (lead, 2026-12-04 night)

Lead after vk83: the problem is the placement policy, not the migration speed; build an architecture
that avoids the ping-pong, not one that makes it faster. The BAR-snapshot "fast read fault" was
dropped (a GPU write in flight makes the snapshot incoherent; reverted before any commit).

Fact that reframes it: textures (most resource bytes) are not read by the GPU from title memory each
frame: vkback copies them once into its own images (already in VRAM). Moving their source pages
buys little and only creates traffic. What the GPU reads by address every frame is buffers
(vertex/index, constants, structured, shader by-address reads) and RT structures.

1. **Real use, from vkback**: per frame, the title ranges the GPU reads by address (buffer views,
   root views, vertex/index, RT) and the ranges it writes (UAV, targets, copy destinations, labels,
   with their submission serial), at 64 KiB, as bitsets folded per frame.
2. **Candidates**: read by address by the GPU in most recent frames, shown in a GPU space of the
   title, no CPU write and no kernel operation on it. Texture source pages stay in RAM.
3. **Initial placement in VRAM** once a page is established hot (one move).
4. **Targeted return**: a move back waits only for the last submission that writes that page; none in
   flight -> the copy needs no GPU wait (coherent by construction).
5. **No ping-pong**: a page brought back by a CPU write is pinned in RAM for the run (CPU-written
   data); pages a kernel operation targets are pinned until that operation completes.

Step 1 first: it also measures how much the GPU reads by address per frame (the ceiling of pass A's
gain) before anything moves.
* **v2 PoC measurement (vk85, fullscreen, VKB_USAGE)**: what the GPU reads through declared paths
  (buffer/root views, descriptors, copies, labels) is tiny: steady 8-11 MiB/frame (6 MiB in UAV
  buffers), 40-50 MiB seen over 8 frames. Meanwhile ~360 draws/dispatches per frame get the memory
  base and read by addresses computed in shaders (pointers in the title's data: world mesh shaders,
  RT builder): invisible to vkback and to the API. A declared GPU-only category is a few MiB: the
  PoC as scoped cannot show a gain. Ghidra: physical page mapping goes through one generic manager
  (free-page table, scatter buffer), no per-category type there. Next: measure the real GPU read set
  on the GPU side (sampled page bitmap in translated by-address loads, diagnostic switch), the
  ceiling of pass A, before any placement work.

## v2 PoC result (2026-12-04 night): negative, and why

* Real GPU read set (vk89, `BOXON_PAGE_USAGE=1` shader page marks + declared accesses; a lower
  bound: one lane per access marks): 45-153 MiB steady per frame, 86-235 MiB over 8 frames, ~90 %
  of it memory reached by shader-computed addresses (no declared buffer resource).
* Arm A (vk89, instrumented, nothing moves), PresentMon 120 s from fps line 62: 12.5 fps; frametime
  median 79.1 / P95 100.4 / P99 148.1 ms; GPU busy median 78.4 / P95 96.6 / P99 109.2 ms.
* Arm B (vk90, `UMEM_HOMES=1 UMEM_HOMES_POC=hot`: only the steady read set moves): **fidelity
  regression** (user: low-LOD 3D, textures, flicker; at 330 s arm B was still at opening step 3 with
  low-LOD people while arm A was at step 5). Stopped: no perf A/B on a degraded picture.
* Why: of 98,015 hot-page looks, 49 % are not pool pages (umem blocks: the title's XMemAllocDefault
  GPU heaps, outside pass A's scope), 35 % are pool pages the title also shows in its CPU-only space,
  7.5 % have no GPU view. The 19 MiB that moved were not GPU-only: 62 came back (71 CPU faults,
  ~26 ms each), 69 kernel writes and 70 DirectStorage writes targeted them. "Read by the GPU every
  frame" is not "used by the GPU only": the hot set is shared CPU/GPU data (streaming state), and
  stalls on it starved streaming (low LOD, late scenes).
* Ceiling: even all of the read set in VRAM is 50-150 MiB/frame, a few ms of PCIe at 25 GB/s against
  ~78 ms of GPU time: pass A cannot be the main lever. No further investment in pass A placement
  until the GPU time is attributed (gpuprof by pass: which dispatches/draws make the 78 ms and
  whether they are memory-latency bound).
* Arm B's PresentMon window did complete before the stop: 16.7 fps, frametime median 60.0 / P95 88.5
  / P99 146.1 ms, GPU busy median 60.0 / P95 84.2 / P99 92.1 ms. **Not a gain**: arm B was at opening
  step 3 with low-LOD models (less GPU work) while arm A was at step 5; the windows show different
  scenes. Recorded for completeness only.

## Closed for now (lead, 2026-12-04 night)

Pass A is closed provisionally (`PLAN.md`). Kept in the tree, all **off by default**: the migration
mechanism (`umem/src/devheap.rs`, `homes.rs`, `UMEM_HOMES`), the GPU-only PoC (`UMEM_HOMES_POC=hot`,
`UMEM_HOMES_CLASS=gpuonly`), the diagnostics (`VKB_USAGE`, `BOXON_PAGE_USAGE`, `UMEM_HOMES_VERIFY`,
`VKB_CPU_SPACE_WRITES`). Limits recorded: umem blocks outside the pool (~49 % of the GPU read set),
shared CPU/GPU access (~35 % of the pool part has CPU-only-space aliases), synchronisation costs
(parking, faults, kernel pins, bind ordering) above the PCIe time saved. Reopened in pass H only if
the H profile shows PCIe latency / RAM reads as a significant bottleneck.

## PCIe cost, measured (2026-12-08, pass A reopened: "measure first")

`vk-pcie`: the same shader reads the same bytes by address from the card's memory and from
the PC's memory (GTT), as the title's shaders read its memory. RX 7800 XT, Ryzen 7 3700X,
PCIe 4.0; best of 5; GPU timestamps; 256 MiB buffers.

| Read | VRAM | GTT | Ratio |
|---|---|---|---|
| Streaming, coalesced | 515.8 GB/s | 28.3 GB/s | x18 |
| One dependent chain, one wave (latency) | 317 ns a read | 939 ns a read | x3 |
| Dependent chains, 1,024 groups (latency-bound throughput) | 9.50 G reads/s | 0.21 G reads/s | **x45** |

* **Where the title's memory is.** At the boat (vk260), 9.6 GB of the title's memory the card
  reads in place lives in GTT:
  * umem pool pages, 7.2 GB;
  * GTT chunks, 2.4 GB.

  Only 2.3 GB of umem chunks are in VRAM. The title's memory is Windows memory (file-mapping
  views) imported with `VK_EXT_external_memory_host`, so every page the card reads crosses
  PCIe.
* **The earlier estimate understated it.** It put PCIe at "a few ms out of ~78 ms GPU". It
  rested on bandwidth. Scattered and dependent reads (indices, pointers, descriptor records,
  vertex fetch through indices) pay up to 45 times the card's own memory, which bandwidth
  alone does not show.
* **Next measure.** The bytes and the kind of reads the card makes in GTT per frame, by owner
  (vertex and index data, constants, structured buffers, the descriptor heap, textures sampled
  in place). Then an in-game A/B with the card's hot title pages in VRAM.
* **The driver's limits on the design** (vulkaninfo, AMD 26.11.2):
  * no `VK_EXT_map_memory_placed`: the card's memory cannot be mapped at the title's
    addresses for the CPU;
  * `VK_EXT_memory_priority` and `VK_EXT_pageable_device_local_memory` are there;
  * the card's heap is 15.98 GiB (budget 15.05 GiB).

  So a title page homed in VRAM is reached by the card through umem's GPU binding (sparse
  binds, as page remaps are today). A CPU access is an explicit migration (the page guarded,
  brought back on a fault), never a second live copy. Placement is decided by use class at
  allocation or first use, with hysteresis, so no page ping-pongs between the two memories.

## Proposal: native placement on the ledger (2026-12-08, the lead's green light for a deep redesign)

The measured facts it rests on:
* **PCIe:** GTT reads cost x18 (streaming) to x45 (dependent reads) against VRAM.
* **Title memory:** 9.6 GB of it lives in GTT at the boat. All of umem's chunks are host
  memory imported with `VK_EXT_external_memory_host`, so even "VRAM" chunks are GTT: the
  report says `chunks VRAM 2294 MB (VRAM 0 ...)`.
* **Derived copies:** VRAM is at its limit, 13.8 of 14.0 GB, with 11.6 GB of texture copies
  and GPU-written images. 2.6 GB of it is free but fragmented, its largest range 52 MB.
* **larp keeps its alias pool small** by packing render targets where the title shares
  physical pages: 1,645 MiB of addresses became 476 MiB.

Four parts, in order of gain against risk, each measured on its own:

1. **Title memory with no CPU access lives in the card's memory, decided at the commit.**
   * What: the title commits it with protection `PAGE_NOACCESS`, or with the attributes of
     memory the CPU never reaches (`GPU_NO_CPU`).
   * How: umem allocates device-local memory and binds it at the title's GPU addresses with
     the same sparse binds it uses today. The CPU range stays reserved with no access, as on
     the console.
   * Safety: a CPU access is a fault, and a rule-32 error, never a silent copy.
   * Cost: no copy, no migration, no second identity.
   * The census added today (`umem title memory by attributes and CPU access`) gives its
     size.
2. **GPU-written images alias where the title's pages alias** (the title's render-target
   pool). The ledger knows each page's physical identity:
   * two images whose title ranges share physical pages share one piece of the arena;
   * images whose ranges share none never overlap;
   * the title's own discard barriers make the sharing legal, as larp found.

   It removes most of the 4.0 GB of GPU-written images.
3. **The arena by size class** (fragmentation):
   * small textures (128 KiB or less) in blocks of their own at 4 KiB alignment;
   * large ones in theirs;
   * RT heap blocks in theirs, as today.

   With residency priority by class (`VK_EXT_memory_priority`): targets and GPU-written
   images high, texture copies normal, staging low.
4. **Hot GPU-read title memory in VRAM by use, not by reaction.**
   * Scope: pages the CPU writes once and the card then reads every frame (streamed
     geometry, vertex and index data, constant pools).
   * Mechanism: an explicit migration at a quiet point, when the page has been CPU-silent
     for a window. The page is guarded, and a CPU write brings it back (counted).
   * Hysteresis: a page that came back is not moved again for a long window, so nothing
     ping-pongs.
   * This is the part the earlier homes PoC tried. It comes last, and only if parts 1-3
     leave the GPU bound by GTT reads.

Acceptance for each part: the same pictures; 0 rule-32 errors; GPU time per frame measured
at the boat against the baseline; VRAM within the budget.

## Revised design after the larp audit (2026-12-08): card-side copies, not migrations

* **What larp measured** (`crates/larp-gpu/src/shadow.rs`, read for ideas). With title buffers
  read by the card in the PC's memory:
  * the BVH skinning list took **50.5 ms** a frame, and **4.5 ms** with them in the card's;
  * the walks' page directory cost **71 ms**, against **12 ms**;
  * one skinning dispatch of a single group took 1.8 ms: 170 dependent loads over the bus.

  So larp keeps, for every title buffer of 1 MiB or more (up to 1 GB) and for the title
  allocator's windows (up to 4 GB), a copy in the card's memory. The CPU side stays the title's
  memory, and the changed ranges go up before each submission.
* **Why our earlier homes failed.** They migrated pages: the CPU view was parked and a CPU fault
  brought the page back. Parking, faults and kernel pins cost more than the PCIe time saved. The
  PCIe cost was underestimated then (bandwidth, not dependent-read latency: x45, measured
  today).
* **The design: a card-side copy as a ledger-derived resource.** The title's page in RAM stays
  the one authority (CPU views at the title's addresses, untouched). For a page in the class
  below, the ledger owns a derived copy in VRAM with its generation, like a texture copy:
  * **the card reads the copy.** The page's GPU binding at the title's address is pointed at the
    copy (umem's sparse binds), so every shader and every alias reads VRAM, with no translator
    change;
  * **CPU writes are tracked** (umem's write watch and guards), and the changed pages are copied
    up on the queue, in order, before the next submission that may read them (a stream-ordered
    transaction);
  * **the class:** pages the card reads and does not write. A page any GPU write can reach
    (a storage view, a copy destination, an RT build destination) keeps today's binding (GTT)
    until a write-back path exists, which needs no new mechanism: the same ordered copy, the
    other way;
  * **the budget:** copies are a class of the VRAM budget (priority below targets), largest and
    most-read first. Under pressure a copy goes and the binding points back at the RAM page,
    never a silent stale read.
* **Measure first** (the next runs):
  * the census of title memory by attributes and CPU access (added today);
  * the card's reads per page (`BOXON_PAGE_USAGE`);
  * the bytes the CPU writes per frame into GPU-read pages (write-watch counts).

  Then the first slice: the big read-only title buffers (vertex, index, constant pools),
  measured with `gpuprof` at the boat.

### VRAM room comes first (the lead's question, 2026-12-08)

VRAM is at its limit, 13.8 of 14.0 GB, so card-side copies come after the room they need is
taken back:
1. **GPU-written images alias where the title shares physical pages:** 4.0 GB today (larp:
   1,645 -> 476 MiB).
2. **Size classes for the arena:** 2.6 GB free today but fragmented.
3. **Title memory with no CPU access in VRAM, with no copy:** it leaves GTT, it is not added.
4. **Only then the card-side copies,** as a bounded cache:
   * the most-read buffers first;
   * priority below targets;
   * evicted at any time by pointing the binding back at the RAM page (slower, never wrong);
   * never past the budget.

### Aliasing GPU-written images: design (2026-12-08)

* **The census** (vk262): 762 GPU-written images with title ranges, 2,833 MB of ranges over
  1,449 MB of distinct physical pages.
* **Placement.** Two images may overlap in the arena only if their title ranges share a
  physical page (umem's ledger, `shown_at`); images that share none never overlap. A new
  image takes the arena range of an image it shares pages with when the size fits, and is
  checked against every live image it does not share pages with.
* **Legality in Vulkan.** An image that takes memory another one wrote must start from
  `UNDEFINED`, which also resets the driver's compression metadata. The title states this
  itself, and frame decodes it already (`frame::d3d`):
  * `ResBarrier::Aliasing { before, after }`;
  * enhanced texture barriers whose layout before is `UNDEFINED` (a discard).

  At those, the image of `after` (or of the discarded texture) gets an `UNDEFINED -> GENERAL`
  barrier in the list, in order. An aliased image used without such a statement is a rule-32
  error (the title reading undefined contents, said aloud).
* **Fidelity.** The same as the console's: there too the title's aliased targets hold what the
  last writer left, and the title discards before use.

## Card-side copies: implementation plan (2026-12-09, after the larp card times)

**The measure.** larp-amd at the boat spends 30.7 ms of GPU a frame, with no compute program above 0.065 ms. XUMA spends about 33 ms in about 2,250 dispatches (`runs/2026-12-08-common.md`, larp5 and vk279). The case for card-side copies is measured.

**What exists, so no translator change.**
* **The title window.** Every title address is bound into one sparse buffer, at the window address plus the title address. Shaders, views and aliases all read through it, so rebinding a page changes what they all read.
* **CPU writes.** They reach umem's derived registry in stream order:
  * the guards' `WRITTEN` event at the head of each batch;
  * exact writers through `wrote` / `wrote_pages`;
  * the per-object content version.
* **Rebinds** (`binds.rs`) take effect at submission boundaries. A flush that overwrites a binding waits for the work before it (a drain), so rebinds are batched once a present.
* **Room.** Sparse pages need no contiguous range: a copy takes 64 KiB pieces from the arena's free space (2.6 GB, fragmented).

**The open problem: GPU writes.** Our own writes are known (`derived_gpu_wrote`, unordered views, UAV buffers). Shader stores by computed address are not tracked in production. larp declares writes by UAV views, compares a before-copy on the card and merges changed bytes back.

**First slice: classify and evict, no copy-back.**
1. **umem `cardcopy`.**
   * A table of copies keyed by ledger page number (one copy serves every alias).
   * `card_enter` binds every view of the page to the copy; `card_evict` binds back to RAM and retires the piece after the flush and the reader passed it.
   * `ram_location` gives the chunk's own memory, the upload source.
   * The mapping paths drop a copy whose address shows another page: no VRAM binding survives at an address that shows something else.
2. **Order.**
   * The first fill RAM -> VRAM goes in a submission's setup; the binds that bring copies in are queued after that submission is published, once a present.
   * Dirty pages are uploaded in each submission's setup, before every op.
3. **Selection** (revised after vk287: the card's steady declared read set is 63 MiB a frame, 55 MiB of it in no buffer resource and 0 MiB in read-only buffers, so larp's rule of buffers of 1 MiB or more would select nothing).
   * The pages the card reads steadily: `usage.rs`'s 8-frame history, read in at least 6 frames, minus the pages in buffers with unordered access. Guarded on every view.
   * Not under images bound in place or GPU-written images, and not pages the CPU writes many times a second.
   * Largest first, within `UMEM_CARD_COPY_MB`.
4. **Evict on write.** A recorded op that may write a copied page (our exact writes, an unordered view or UAV buffer over it, an image in place over it) queues the rebind to RAM, so the write lands in RAM. The page is held out for a while.
5. **STRICT.** Each present, a card pass hashes a rotating sample of clean copied pages, the VRAM copy against RAM. A mismatch is a rule-32 error naming the page, its views and its writer. This catches a store by address to a copied page.
6. **Tests** (umem, on a real device):
   * reads through the window see the copy;
   * a CPU write plus upload is seen by the next submission;
   * evict brings RAM back, and the piece is freed only after it was reaped;
   * an unview or a new view unbinds the copy;
   * two views of one page share the copy;
   * a bind queued before its fill's submission is published is refused.

   vkback contracts: copies reached by `WRITTEN`, `wrote_pages` and GPU writes.
7. **Measure.** `UMEM_CARD_COPY_MB` A/B, with gpuprof's dispatch class at the boat. Before the slice, `VKB_USAGE` says how much of the read set is buffer resources: in vk89, 90 % of reads went through computed addresses, so selecting buffer resources may miss most of it.

**Later.**
* Copy-back for GPU-written pages, on larp's model: a before-copy compared on the card and a byte-exact merge that keeps concurrent CPU stores.
* The descriptor heaps read in place (larp's `heapfeed`).

### First slice built (2026-12-09, branch `xuma/cardcopy`)

Off by default (`UMEM_CARD_COPY_MB=0`). Not run in the game yet.

* **umem** (`umem/src/cardcopy.rs`):
  * copies keyed by ledger page number;
  * memory: device-local blocks of up to 64 MiB, of a type the title window binds (type 0 on
    the RX 7800 XT, checked at setup), booked to the new account `CardCopy` (priority 0.65,
    below texture copies) and made only within the budget;
  * `card_enter` refuses (rule 32) a copy whose fill's submission is not published;
  * the mapping rule: hooks in `queue_bind`, the lazy unview and `insert_mapping_with`.

  Why umem's own blocks and not vkback's arena: the binds, their order and the pieces'
  retirement are umem's, and the memory must be of a type the window binds.
* **vkback** (`vkback/src/derived/card.rs`):
  * selection every 8 presents from `usage.rs` (tracked whenever the switch is set);
  * guards on every view before the fill;
  * fills and uploads in the setup job;
  * evictions:
    * at `derived_gpu_wrote`;
    * at unordered buffer views (`bufview.rs`) and root UAVs (`draw.rs`);
    * at buffers with unordered access (`sync/reach.rs`);
    * at images in place with unordered access (`imgmake.rs`);
  * STRICT samples (4 copies a present, read back beside their RAM);
  * counters at the end of the `memory:` line (`card copies (UMEM_CARD_COPY_MB N): ...`).
* **Tests:** `umem/tests/cardcopy.rs` (6, on the device) and `vkback/tests/memory_contracts.rs`
  `card_copies_are_reached_by_written_wrote_pages_and_evicted_by_gpu_writes`.
* **Open risks:**
  * **Drains.** Every bind of a copy overwrites a binding, so the next submission waits for the
    work before it. Bringing copies in is batched once a present, but evictions happen when
    they are needed.
  * **Guard faults.** Copied pages are guarded on every view.
  * **Stores by computed address to a copied page.** They land in the copy and RAM never sees
    them; an eviction loses them. Only the STRICT samples see them.
  * **Unordered views reached only through direct descriptors** (pass B) are not seen here.
* **Next:** an A/B at the boat, `UMEM_CARD_COPY_MB=256` against 0. Read gpuprof's dispatch class
  and the `card copies` part of the memory line. Then a STRICT run for the samples.

## Card-side copies, second design: copies at their own address, as larp (2026-12-09, lead's go)

**Why the first slice failed** (vk290, vk291). Copies bound into the title window are correct (STRICT: 11,681 samples, 0 differing), but:
* each bind in or out overwrites a binding and drains the queue;
* the title remaps the pages the card reads often, and every remap evicts the copy (8 of 63 MiB stayed copied).

**larp's way** (`shadow.rs`, ideas only). A title buffer the card reads gets a copy at an address of its own. "A title GPU address inside the buffer is the same offset in its copy": the layer writes the copy's address where it builds vertex and index views, constant views, buffer views and root descriptors. The pages the title wrote are brought up to date before each submission. Nothing is rebound.

**For XUMA (lead's go: a translator change is fine):**
1. **Descriptor-level retargeting** (no translator change). vkback builds every buffer descriptor, root view and vertex/index binding from a title address (`locate_span` gives the window). Where a card copy covers `[addr, addr + len)`, the copy's device address is written instead. vk287: 55 of the 63 MiB steady read set goes through views, so this covers most of the declared reads.
   * The title window stays bound to RAM, and RAM stays the one authority.
   * A remap no longer destroys a copy: the copy follows the physical pages (ledger numbers) or its title range, re-validated by the ledger when the mapping changes.
2. **Coherence.**
   * CPU writes reach the copy through the derived registry (the first slice's uploads, in the submission's setup).
   * GPU writes: ranges written through unordered views stay uncopied; a writer found later evicts (the descriptors are rewritten to the window before the write's op).
   * Stores by computed address land in RAM; a copy they make stale is caught by the STRICT VRAM/RAM samples (rule 32).
3. **Descriptor caches.** Slot descriptors are cached by title words (the slot cache, the entry cache). A copy made or evicted must rewrite the slots, root views and bindings that show its range, in queue order. Each copy keeps the slots that point into it, as `img_slots` does for images.
4. **Second step, the translator.** Reads by computed address (the flat window base in translated shaders) go through a page table on the card (title page -> copy address or window) for the pages that have copies: one extra dependent read from VRAM, against up to 45 times the cost over PCIe. Only after step 1 is measured.

### Second design built: replicas resolved by the descriptors (2026-12-09, branch `xuma/cardcopy2`)

A comparison mode, larp's model (lead, 2026-12-09): ARCHITECTURE.md section 13 is the target, and these are its **replicas**, resolved where the accesses are built. Off by default: with `UMEM_CARD_COPY_MB=0` nothing of it runs and every access gets the window, as before. Not run in the game yet.

* **Memory** (`umem/src/replica.rs`): pieces of device-local blocks (64 MiB, `Account::CardCopy`), contiguous, each at a device address of its own, behind one buffer per block whose usage is the window's (storage, uniform, vertex, index, indirect, uniform texel, transfers). A piece given back waits for the reader to pass the value reserved for the work recorded so far (`reader_reserve`). The window is never rebound.
* **Replicas** (`vkback/src/derived/replica.rs`): a title range `[start, end)` (64 KiB aligned, at most a block), registered with the derived registry page by page (kind `Replica`), filled from the window in the setup of the submission being recorded.
  * **Selection** (every 8 presents): the read-only buffer views the slots show now and the steady pages of `usage.rs` (6 of 8 frames), merged into runs of whole views. Left out: pages any recorded op may write (`sync/reach.rs`), ranges of unordered views in the slots, images in place, GPU-written texture copies, pages a write of ours reached lately (600 presents), pages already replicated, runs not wholly mapped or whose pages change after the renderer's position.
  * **CPU writes** (`WRITTEN`, exact writers, `wrote_pages`): the page is refreshed from the window in the next submission's setup.
  * **Remaps** (`Cause::Mapping`): the page is registered again over what the address shows and refilled; the replica follows its title range, the views keep their address. An address that shows nothing ends it.
  * **Writes of ours** (`derived_gpu_wrote`, unordered views, root UAVs, buffers and images in place with unordered access; for lists recorded in parallel, their copies, labels, query resolves and root UAVs found in the pre-pass): the replica leaves the lookup at once; its views are resolved to the window again at the next safe point between ops (`replica_settle`: `pre_op`, the parallel pre-pass, `derived_reach`, the present), then its piece is given back.
* **Resolution** (`vkback/src/derived/resolve.rs`): a read-only access a replica holds whole gets the replica's address. These are the hooks a single resolver (ARCHITECTURE.md 13.2) would replace:
  * slot buffer views, at the three places a `descjob::BufJob` is made: `write_buffer_at` (`bufview.rs`), `write_aligned_buf_aside` (`slotwrite.rs`), `commit_prepared_chunks` (`live/slots.rs`), through `replica_buf_job`. The job carries the address (`BufJob::replica`), so its fingerprint differs and C9.4's slot scopes order a re-resolution;
  * the resolution token: `Replicas::slots`, the last buffer view written at each slot (kept by `run_job` and the fast paths, forgotten by a null slot). A replica made re-resolves the views it holds whole; one let go re-resolves its views to the window before its piece goes;
  * vertex and index buffers, root constant views (64 KiB), copy sources: `replica_read` (`draw.rs`, `opwatch.rs`), and `Table::cover` in the parallel recorders (`live/execworker.rs`, the snapshot `BackendSnap::replicas`);
  * the writers' side: `replica_hazard` (`derived.rs`, `imgmake.rs`, `sync/reach.rs`, `draw.rs`, the pre-pass in `live/execpar.rs`).
* **STRICT:** VRAM/home samples of clean replicated pages at each present (rule 32 on a difference, the replica goes), and every view resolved to a replica checked against the live replicas.
* **The first slice stays, off:** `UMEM_CARD_REBIND=1` makes `UMEM_CARD_COPY_MB` drive it instead (the window-rebinding path ARCHITECTURE.md 13.7 keeps for home moves). It shares almost nothing with the replicas (binds, ledger numbers, the mapping hooks).
* **Tests:** `umem/tests/replica.rs` (own address, the window reads the home; retirement after the reader; limit; off with the first slice and with 0); `vkback/tests/memory_contracts.rs` `replicas_serve_read_views_and_follow_cpu_writes_remaps_and_gpu_writes` and `an_unordered_view_over_a_replica_sends_its_readers_back_to_the_window` (a probe shader reads the slot's shader view and constant view on the GPU, `probe_buffer_slot`).
* **Not covered or risky:**
  * root shader views (no length), indirect arguments and counts, and every read by computed address (the flat window base): they read the window;
  * a descriptor range that straddles a replica's end, or two replicas, is not resolved (replicas never merge after they are made);
  * a write of ours reported after its op's `pre_op` (labels, write-backs, region copies) is ahead of the views' re-resolution by that one op; stores by computed address into a replicated range are seen only by the STRICT samples (ARCHITECTURE.md 13.3's page marks would make it exact);
  * a fill reads the window at its submission's start: ops of that submission recorded before the selection see the replica's bytes as of the setup, as the first slice's uploads did;
  * guard faults on replicated pages (guarded for CPU writes), and per-present selection cost over the slots' views.
* **First A/B:** `UMEM_CARD_COPY_MB=512` against 0 at the boat (the steady read set was 63 MiB, so 512 leaves room for whole views): gpuprof's dispatch class and the `replicas` part of the memory line (ranges, views resolved, retargeted per frame, evictions by cause). Then STRICT for the samples.
