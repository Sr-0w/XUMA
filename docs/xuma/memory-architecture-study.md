# XUMA memory architecture study (2026-12-05)

Independent audit of the memory system of the Vulkan branch (`vulkan/xmem-windows`, code read at
57ba8795; c46d63b8 on top of it changes docs only). Scope: `runtime/greenfield/umem`,
`runtime/greenfield/vkback`, `runtime/crates/boxon-gpu-vk`, `runtime/crates/boxon-hle/src/modules/vk_hle`,
`runtime/crates/boxon-loader/src/crash.rs`, the vk130-vk141 run logs and the saved crash pages.
Nothing from `docs/victory/`, the `nat*` runs or the D3D12 implementation is used as evidence.

All code paths below are relative to `runtime/`.

## 0. Verdict

**The memory architecture is not sound.** It is not sound independently of corruption "G": the
code cannot guarantee the invariants the lead's target states, whether or not one of the gaps
turns out to be G's cause. G's cause is **not** identified by this study.

The primitives are sound and should be kept: one pagefile-backed section per pool chunk, one
64 KiB CPU view per page, one sparse title window at `bias + title address`, host-pointer import.
What is unsound is everything that decides *who owns a page, when a mapping changes for whom,
and when a page or a derived object may be reused*. Five structural reasons:

1. **No single owner of page identity.** The fact "physical page P is at title address A" is
   stored in eight places under five identity namespaces, updated at different instants under
   different locks, with failure paths that leave them diverged. No table records the *owner* or
   *state* of a physical page, and nothing ever compares the books with what the OS really maps.
2. **Mapping changes are not ordered with the GPU work they affect.** A GPU access resolves
   `address -> page` when the GPU executes (through the sparse window). umem orders a rebind only
   after reader work already *submitted*; work recorded but not yet submitted runs against the
   new mapping. Only `CopyPageMappings` is a stream event; every other map, unmap and free
   applies at CPU time.
3. **Lifetimes rest on unchecked promises.** umem's rule is "the caller guarantees the GPU is
   done"; no caller does. Images bound in place hold physical memory outside the window and are
   invalidated by polling. Several triggers are frame counts or milliseconds.
4. **Permanent copies without a complete coherence contract.** About 6.5 GiB of arena texture
   copies (4 GiB GPU-written), the copies of unaligned views, and RT geometry are kept in step by
   a per-view page-protection watch and notes that carry no stream position.
5. **Title-visible progress signals are not tied to real progress.** `Present` returns at once
   and the renderer may lag without bound; the title's own reuse rules are written against
   console timing.

**Recommended strategy: B**, a structural redesign of ownership, mapping order, synchronisation
and lifetimes on the same primitives (section 5). Not A: the gaps are not local. Not C: no
evidence shows that sparse binding plus Windows sections cannot hold the invariants; section 4.6
says what they can and cannot guarantee, and section 6 gives the tests that would force C if
they failed.

How far to trust each statement:

| Mark | Meaning |
|---|---|
| **[V]** | I read the lines or the log myself. |
| **[R]** | Read in the code by one of five delegated readers (one per component), cited with lines, not re-read by me. |
| **[H]** | Hypothesis. |
| **[GK]** | General knowledge of Windows or Vulkan, not checked against the specifications here. |

## 1. What the memory system really does

### 1.1 Physical memory

* A physical page is `(chunk id, chunk offset)`; a pool page is `(pool id, offset)` resolved
  through `PoolState.backing` (`greenfield/umem/src/lib.rs:283-309`) [R].
* Each chunk (64 MiB by default, `lib.rs:152-153`) is its own pagefile section with one canonical
  whole-chunk view and one `VK_EXT_external_memory_host` import of that view
  (`greenfield/umem/src/os_win.rs:815-971`) [R]. There is no single big section.
* The title's `XMemAllocatePhysicalPages` takes whole pool chunks (`vk_hle/umem.rs:548-560` [V])
  **and** creates a Windows section per allocation that is redundant when the pool serves it
  (`vk_hle/xmem.rs:1036`, `1070`) [R]. vk140: 3 allocations, 7,232 MiB [V, log].
* Other title memory (`XMemVirtualAlloc` with commit, upload arenas) is committed in pieces
  suballocated first-fit from shared chunks (`lib.rs:489-546`, `freelist.rs:11-23`) or imported
  in place as `External` (`mapping.rs:301-379`) [R].
* Section pages are never zeroed, reset or decommitted by umem [R].

### 1.2 Identity and aliases

* The title maps one physical page at several addresses itself: a CPU view (e.g. `0x55a110000`)
  and a linear view of its whole pool (`0xe5d910000` in vk138), plus GPU-space twins made by
  `CopyPageMappings` [V, vk138 crash note; R].
* xmem never recycles a physical page between owners: memory returns to umem only when a whole
  allocation's section drops (`vk_hle/xmem.rs:734-756`). `XMemFreePhysicalPages` only removes page
  numbers (`xmem.rs:1110-1122` [V]). **Reuse of physical pages between resources is the title's
  own allocator**, by remapping.
* Our HLE has its own window on the pool, reserved above 2^41 (`vk_hle/umem.rs:482-539` [V]),
  populated a chunk at a time on first HLE write and never removed (`umem.rs:794-866`) [R].

### 1.3 CPU mappings

* Reservations are placeholders (`VirtualAlloc2`); a view is one `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)`
  per 64 KiB page; replacing a view first unmaps the whole range with
  `UnmapViewOfFile2(MEM_PRESERVE_PLACEHOLDER)` (`os_win.rs:464-539`, `583-604`) [R].
* On a view, the OS mapping is made first without umem's state lock; lookup and bind follow under
  it. On an unview the order is reversed (`mapping.rs:498-520`, `571-580`, `1073-1116`) [R].
* xmem keeps views as multi-page entries. Unmapping part of one removes the whole view, hides it
  in the OS, then maps the remainders again (`xmem.rs:3096-3118` [V]); the re-map results are
  ignored. Threads that touch the gap are rescued by the fault handler, which waits up to 1 s for
  the address to come back (`boxon-gpu-vk/src/watch.rs:2069-2117`) [R].
* A decommit inside a committed-whole reservation is a `write_bytes(0)` with the table lock
  dropped, the memory staying read-write (`xmem.rs:3301-3316` [V]).

### 1.4 GPU mappings (sparse binding)

* Eight 16 GiB sparse buffers with capture/replay addresses (`lib.rs:1198-1215` [V]).
  `locate*` returns the window and `offset = address` (`lib.rs:1253-1255`) [R], so every buffer
  access and device address follows the sparse binding **current when the GPU executes**.
* Binds are queued under the state lock (`binds.rs:460-492` [V]), numbered into batches
  (`binds.rs:520-563` [V]) and sent by the `umem-binds` thread on a dedicated sparse queue.
* Ordering: batch `n` waits batch `n-1`; it waits the reader timeline at `reader_submitted`
  **only** if it holds an unbind, an overwrite or a burial (`binds.rs:476-478`, `536`, `549`
  [V]). A reader submission waits `bind_wait()` and publishes `reader_submitted(v)` after
  `vkQueueSubmit` returns (`binds.rs:437-450` [V]).
* A failed `vkQueueBindSparse` drops the binds, still signals its number, and logs
  (`binds.rs:606-616`) [R].

### 1.5 DirectStorage

* Requests are copied by value at enqueue; the file object, page list and name are raw pointers
  with no reference taken (`vk_hle/dstorage.rs:1581-1583` [V]).
* One global scheduler lock; one worker per core; workers run requests in parallel with **no
  serialisation by destination** (`dstorage.rs:695-729` [V]).
* The destination is resolved at execution. An address destination is written through the
  title's own CPU view (`dstorage.rs:1736-1737` [V]); a compressed request decodes into a
  thread-local buffer and copies (`dstorage.rs:1380-1394`) [R]. A page-list destination is read
  at execution, written by physical identity through our pool window and re-read up to three
  times (`dstorage.rs:1752-1772` [V]).
* A status entry is stored once no read of a lower sequence number is pending or running
  (`dstorage.rs:878-900` [V]). `enqueue_status` writes `E_PENDING` without looking at the entry's
  state (`dstorage.rs:1234` [V]).
* Slots not implemented return `E_NOTIMPL` and log on every call; none was called in vk135-vk140
  [V, log: 0 lines].

### 1.6 Remap, decommit, free, reuse

* `CopyPageMappings`: ops recorded at the call, released by the renderer at their queue position,
  applied by the `vkback-remaps` thread through `xmem::map_alias` (`boxon-gpu-vk/src/maporder.rs:113-170`,
  `queue.rs:448-539`) [R]. It moves mappings, never bytes. Sources are resolved **at apply time**
  (`xmem.rs:1947` [V]). Between call and apply, CPU and GPU see the old mapping.
* `XMemMapPhysicalPages`, scatter maps, unmaps and frees apply at the call (`xmem.rs:1781-1869`) [R].
* Reuse inside umem: a suballocated piece returns to the free list at once in `free_piece`
  (`lib.rs:1186-1197` [V]); whole chunks go through `bury`/`reap`, which wait the bind timeline
  and `reader_reserved` (`binds.rs:641-683` [V]).

### 1.7 Synchronisation

* One renderer timeline. `signal_now` gives the title's fence the last submitted serial
  (`greenfield/vkback/src/live.rs:849-858`) [R]; fences reach the title only on real GPU
  completion.
* Labels, query results, read-backs, texture write-back and exact write-back are GPU commands in
  the same submission, so the fence covers them (`vkback/src/landing.rs:38-171`, `exact.rs:421-447`,
  `texback.rs`) [R]. The only host-thread writes into title memory are timestamps, DirectStorage,
  title `ReadFile`, the decommit memset and `CopyDescriptors`.
* `Present` returns at once (`boxon-gpu-vk/src/queue.rs:280-345`); the title is slowed only past
  1 GiB of pending events, and live `lag_limit` is `u64::MAX` (`greenfield/wine/vkback-bridge/src/lib.rs:529`
  [V], `638-641` [R]).

### 1.8 Derived objects

| Object | Resolution made | Invalidated by | Where |
|---|---|---|---|
| Image bound in place | at creation: chunk memory + offset (`vkback/src/imgmake.rs:196-224` [V]) | umem's `take_unmapped`, drained at the next processed Execute (`live.rs:668` [V]); present-time check | CPU time |
| Arena texture copy | fill prepared at processing, read by the GPU later (`fill.rs:312-594`) | WRITTEN notes by address and backing (`texwatch.rs:355-441`) | event stream, no own position |
| Buffer view | at slot write | slot rewrite only | processing |
| Unaligned-view copy ("exact home") | per epoch (`exact.rs:281-413`) | detach | in the list |
| BLAS/TLAS | inputs read at build | `forget_over` on the **destination** only (`hwrt.rs:321-337`) | Execute |

All [R] unless marked.

* Write watch: `VirtualProtect(PAGE_READONLY)` per 64 KiB block on each known view of the page,
  with a vectored handler that reopens the block and notes it (`boxon-gpu-vk/src/watch.rs:1473-1566`,
  `2331-2403`) [R]. Pages with more than 64 views, our pool window and GPU-only views are not
  covered (`watch.rs:1453`, `watch/umemranges.rs:10-44`) [R].
* Notes of writes are put at the head of the next batch that ends with a queue call, with the
  sequence number of that batch's first event (`boxon-gpu-vk/src/vklive.rs:400-420`) [R].

## 2. Architectural violations

### 2.1 Several sources of truth (C1)

"Which physical page is at which address" is held by [R]:

| # | Table | Lock |
|---|---|---|
| 1 | xmem `PHYSICAL.views` (`xmem.rs:769`) | `PHYSICAL` |
| 2 | xmem `SHOWN` (`xmem.rs:840-852`) | own |
| 3 | xmem `PAGES` (`xmem.rs:790`) | own |
| 4 | viewspace `views`/`now`/`pages` (`viewspace.rs:46-59`) | own |
| 5 | umem `State.maps`, `Lookup`, `BlockState.mappings`, `chunk_maps` (`lib.rs:306`, `355`, `399`) | umem state; `Lookup` read lock-free |
| 6 | gpu-vk `sections.rs` views (`sections.rs:16-41`) | own |
| 7 | gpu-vk `UMEM` / `GPU_ONLY` ranges (`watch/umemranges.rs:18-64`) | own |
| 8 | the OS tracker `VmTracker.views`, the OS itself, pending binds, the GPU's sparse state | tracker mutex / none |

Identity namespaces: title page number, `(Arc<Section> pointer, index)`, `(section handle, offset)`,
pool offset, `(chunk, chunk offset)`.

Where they diverge [R]:
* `hide` returns true whatever the pool unview did (`xmem.rs:2938-2944`); GPU-only unmaps are
  marked done before the batch runs (`xmem.rs:2327-2362`); `unmap` discards the batch result
  (`xmem.rs:3162`).
* viewspace is updated before the umem call and not rolled back (`xmem.rs:2355`, `2462`, `2680`, `2866`).
* `map_view` unmaps the whole range first; a later `MapViewOfFile3` failure leaves holes while
  the books name the old mapping (`os_win.rs:594-602`); `map_none` discards its error (`os_win.rs:627`).
* A `Lookup` read that races a rewrite answers "not mapped" and callers take it as a fact
  (`lookup.rs:83-89`, `240-273`).
* **Nothing compares the books with the OS.** The crash note's "title: this page" compares two
  xmem tables; "same bytes" compares 32 bytes at the page start (`xmem.rs:1388-1461`) [R].

There is no record of a physical page's owner or state, so no transition can be checked.

### 2.2 Premature reuse (C4)

* **Suballocated pieces**: reusable before the unbind is flushed, before any GPU completion and
  before the old CPU views are unmapped (`lib.rs:1186-1197` [V], `mapping.rs:622-633` [R]).
* **Pool pages**: `pool_view*` accepts any offset whatever else shows it or is still bound for
  in-flight work (`mapping.rs:738-832`, `988-1125`) [R]. The stated contract, "the caller
  guarantees the GPU is done" (`mapping.rs:596-597`, `1185`), is not checked and no caller waits.
* **Images in place** keep the physical memory, not the address: an unordered-access write
  through such an image reaches the physical page even after the title gave the address other
  pages, until the next processed Execute drains `take_unmapped` (`imgmake.rs:181-246`, `317-333`) [R].
* **Frame- or time-based triggers** [R]: guard "rest" of 3 ms (`watch.rs:1041-1057`), texture
  eviction idle 4 frames / 5 s (`residency.rs:124-135`), source sweep 6 s (`srclife.rs:25`), fence
  poll of 200 µs up to 20 s (`fence.rs:163-169`), remap give-up after 5 s (`vkback/src/maporder.rs:113`),
  `BOXON_REMAP_SYNC` give-up after 2 s (`boxon-gpu-vk/src/maporder.rs:72-101`), DirectStorage kernel-read
  retries with sleeps (`dstorage.rs:1596-1616`). CONTRACTS.md names `COOL_FRAMES`; that symbol is
  no longer in the tree [R].
* `bufheap.free` reuses at once; discipline is left to the caller (`bufheap.rs:82-87`) [R].

### 2.3 Late mapping resolution and ordering (C5)

Three verified paths let GPU work recorded against address A run after A was rebound or unbound:

1. **Recorded but not submitted.** An unbind or overwrite batch waits only `reader_submitted` as
   read when it is prepared (`binds.rs:549` [V]). Work sitting in the renderer, in `held`, in the
   submit channel or on tapes is not covered; when submitted it waits the batch and then runs
   **against the new binding**: reads of zero or undefined data, lost writes, or writes into the
   new owner's page.
2. **Race inside `queue_submit`.** Between `bind_wait()` (`binds.rs:438`) and
   `reader_submitted(v)` (`binds.rs:447`) [V], a title thread can prepare an unbind that reads
   `v-1`. Submission `v` and that batch are then unordered. The window is one `vkQueueSubmit`.
3. **Submissions that publish nothing** (`dev.rs:254-270` `one_shot`) [R].

Other ordering faults [R]:
* Only `CopyPageMappings` is in the event stream; `xmem.rs` contains no call that records a map,
  unmap or free as an event.
* `CopyPageMappings` resolves its source by address at apply time and pins nothing
  (`boxon-gpu-vk/src/queue.rs:376-385`, `xmem.rs:1947` [V]). vk140: one deferred remap took
  5,915 ms from release to done [V, log].
* WRITTEN notes have no position of their own; the texture watch resolves the backing when the
  note is processed.
* RT structures are forgotten only when their **destination** is unmapped; the geometry they
  copied survives a free or remap of the vertex and index buffers.

### 2.4 DirectStorage against xmem, umem and submissions (C3)

[R] unless marked:
* **No landing order between overlapping requests**: an older, slower request can overwrite a
  newer one on the same destination. The status order guarantees only that earlier requests
  finished. The existing detector needs `BOXON_DSTORAGE_TRACE` and sees page lists only
  (`dstorage.rs:1090-1131`).
* **Destination identity is not pinned** between enqueue and write, nor during the copy.
  `write_title` drops `PHYSICAL` before copying (`xmem.rs:2992-3007` [V]). A remap during a copy
  splits the bytes between old and new pages without a trace.
* **The copy is not atomic** for the title: a decoded request is visible half-written before its
  status.
* **File object without a reference**: a release to zero closes the handles under queued requests
  (`dstorage.rs:94-102`).
* **Status entry reuse** [V]: two statuses in flight on one entry let the first flush report the
  second complete.
* **Short output leaves stale tail bytes**: a zlib stream shorter than its destination, or a raw
  source smaller than it, with no state change (`dstorage.rs:1349-1353`, `1447`).
* Failures are silent for the title when it reads only `is_complete`; BCPack table failures log
  once at `warn`, then at `debug` (`dstorage.rs:1458-1472`).

### 2.5 Visibility and asynchronous notifications (C3)

[R]:
* **Lost-update window at the first fill**: the guard request is published when a texture is
  added and armed when the title side fetches it, with no order against the GPU's read
  (`texwatch.rs:166-177`, `538-543`). A write in between is never reported.
* **Fills read on the GPU while the title or DirectStorage writes**; correctness rests on a later
  note.
* **Exact write-back**: `copy` and `snap` are two successive buffer copies from title memory
  (`exact.rs:400-406`); a CPU write between them makes the shader write the old byte back.
  vk140's counter reads "118759 made, 0 written back" [V, log], so this did not act in that run;
  the same zero also deserves a check that unordered unaligned views are written back at all.
* **Protection**: `set_read_only` checks only the first page's old protection (`watch.rs:1552-1559`);
  read-only is assumed to be ours, so a protection of the title's is lost on reopen; change and
  restore are two calls.
* **Kernel writes**: only title `ReadFile` and raw DirectStorage reads announce themselves; any
  other kernel write into a guarded block fails.
* `fence::reach` works on a raw pointer the title may have released (`vklive.rs:88`,
  `fence.rs:179-184`): a host-heap use after free.

### 2.6 What Windows and Vulkan really guarantee

Windows [GK, with the code facts marked]:
* No atomic view replacement exists. Between `UnmapViewOfFile2(MEM_PRESERVE_PLACEHOLDER)` and
  `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)` the range is reserved; a concurrent access raises an
  access violation. It never reads torn or zero content. Kernel-mode writes fail instead.
* A pagefile-backed section keeps its content while a handle or view exists; all views of a page
  are coherent with each other.
* `VirtualProtect` is per view; it is not atomic against writers on other threads or other
  aliases. `MEM_WRITE_WATCH` does not exist for section views (the code refuses it for umem
  memory, `watch.rs:283-285` [R]).
* Not documented anywhere I know: that the AMD driver's host-pointer import keeps other views of
  the same section coherent with the GPU. umem's start-up probe checks only that the import
  succeeds (`os_win.rs:150-205`) [R]; `tests/gpu.rs` and `tests/sparse_mode.rs` cover a CPU/GPU
  round trip and pool aliases [R].

Vulkan [GK]:
* Rebinding a sparse range while pending commands use it is undefined; order between
  `vkQueueBindSparse` and another queue exists only through the semaphores the application gives.
* Without `residencyNonResidentStrict`, reads of unbound ranges are undefined. The feature is
  never queried (the only mentions are comments, [V] grep), although ARCHITECTURE.md section 5
  relies on "unbound pages read 0".
* The window buffer is created without an external-memory create-info chain
  (`lib.rs:1200-1211` [V]) and the in-place image likewise (`imgmake.rs:205-216` [V]) while
  host-imported memory is bound to them. Whether the specification requires the chain here is to
  be checked against the valid-usage rules before anything is concluded.

### 2.7 Inherited assumptions no longer valid

* **"Reuse after N frames is safe"** (console, Boxon): true where `Present` paces the title to
  the GPU. Here `Present` never blocks.
* **"The caller guarantees the GPU is done"** (VKtory umem): the caller is now a retail title
  whose guarantee is against console timing, through an HLE that does not wait.
* **"Unbound reads return zero"** (RADV behaviour, comments in `flatviews.rs:24`,
  `live/present.rs:9`): not required from the AMD Windows driver.
* **"CPU-only space"** for `0x1..0x7` (viewspace): refuted by vk59; the class is still
  authoritative for whether a pool view gets a CPU mapping (`xmem.rs:2863-2872`, `2969`) and is
  never retired when the address range is recycled [R].
* **Linux/Wine overcommit and `mmap(MAP_FIXED)` atomic replacement**: Windows has neither; the
  unmap-then-map sequence plus a fault handler stands in for it.
* **Title-specific constants** [R]: 21-bit page numbers (`xmem.rs:796-799`), `TITLE_VRAM_MAX`
  3,584 MiB (`vk_hle/umem.rs:103-115`), always-`GRAPHICS` query answer (`xmem.rs:297-300`), the
  `arrange` page swap under `BOXON_PORT_CONSTANTS` (`xmem.rs:1714-1744`), texture write-back by
  kind (`texback.rs:47`), meshlet and 24-bit formats in `hwrt.rs:55-58`, invented query results
  (`landing.rs:101-107`), the 11,900 MiB ceiling (`residency.rs:91`).

### 2.8 Contracts C1-C7

| Contract | Verdict | Why |
|---|---|---|
| C1 identity | **Not guaranteed; incomplete** | Owner named (umem) but eight tables hold the fact; no page owner or state; no check against the OS. The listed check ("run-time stray-write detector") covers one switch. The contract does not define "owner", so reuse cannot be judged. |
| C2 addressing | Holds for the constant; **incomplete** | `bias + a` is stable. The contract omits *when* `a -> page` is resolved; that is where 2.3 lives. |
| C3 visibility | **Not guaranteed; partly incorrect** | "Written by the CPU is visible to GPU work submitted after the write" is false for every texture copy (visible after note, processing and refill). DirectStorage "before status" holds for one request, not for overlapping ones, reused entries or a remap during the copy. Its gap list still says GPU-written images reach title memory "only after texback write-back", which the code now does in the same submission. |
| C4 lifetimes | **Not guaranteed** | Stated correctly; true for arena pieces, retired images, RT graves, buried chunks. False for umem pieces, pool pages, in-place images, `bufheap`. The gap list is out of date (`COOL_FRAMES`). |
| C5 order | **Incorrect as written** | "CPU-immediate remaps rely on the title having waited for its GPU work (as on the console)" delegates the guarantee to the title while 1.7 shows our progress signals differ from the console's. Only one remap call is ordered. |
| C6 synchronisation | **Incomplete** | Fences follow real completion [R]. Missing: back-pressure (what `Present` means), fences that advance without the work (forced value waits, abandoned remaps, device loss; all zero in vk135-vk140 [V, log]), DirectStorage status as a signal. |
| C7 conventions | Outside this study, except that `PAGE_USAGE` marks are read and cleared non-atomically (`flatviews.rs:127-131`) [R], which weakens every experiment built on them. |

A contract missing altogether: **C0, page state** (who owns a page, which transitions exist,
who may write it now). C1-C5 cannot be checked without it.

## 3. Reconciliation with G

### 3.1 Facts

From the logs [V]:
* vk136, vk137b, vk138, vk139, vk140 crash; vk130-vk135 and vk141 do not.
* In every one of vk135-vk140: lists dropped 0, value waits forced 0, remaps given up 0, page
  mappings applied ahead 0, reads from the future 0, pool errors 0, file reads failed 0, runtime
  methods not implemented 0, page list changed 0.
* vk140: 14 "reads while a remap was under way"; one remap 5,915 ms from release to done.
* vk138 and vk140 fault at the same instruction with the same data pointer (`0x55a11d2d8`) and
  **different** byte-code positions (`rbx` `0x55a18d5e2` and `0x55a18bb72`).

From the saved vk138 pages [V]:
* Page `0x55a110000` is not noise. It holds several well-formed arrays; the one the handler
  landed in starts **exactly at `0xd000`** (a 4 KiB boundary) and is a run of 8-byte records
  `{u16, u16, u16, u16}` up to `0xe9d8`. Before `0xd000` the records are of another kind.
* The three first words of each record are in a narrow band. Read as half floats they are
  coordinates of the order of 600-1,300, followed by a small index. The values at the same
  address in vk140 are in the same band and different.
* Page `0x55a180000` holds regular byte-code-like records at the offset vk140 was executing, so
  that page is the same resource in both runs.
* The crash note shows two title views (`0x55a110000`, `0xe5d910000`), no pending bind, and a
  history of one map and one DirectStorage address write 45.6 s earlier.

Limits of the instruments [R]:
* Page history does not record views over 4,096 pages. **The title's linear pool view is such a
  view**, so a page's earlier life through that alias is invisible: "mapped once" does not mean
  "fresh".
* The census of GPU writes filters by title address in `[0x1_0000_0000, 0x7_0000_0000)`
  (`vkback/src/cpuwrites.rs:14-15`, `51`): a write addressed through the linear view or a GPU twin
  of the same page is not counted.
* Page-usage marks are a lower bound and lose marks; they see neither buffer copies, label
  writes, read-backs nor in-place images.
* `MOVED` compares bookkeeping identities at enqueue and after completion: it misses a change
  and return, and a change of title-level owner on the same page.
* The DirectStorage ledger hashes the decoded buffer, not the destination after the copy; it
  covers address requests only and records the landing order without lane or request sequence.
* `remap_pending_over` tests destinations only, once, before the write.
* `BOXON_REMAP_SYNC` gives up after 2 s and blocks only the calling thread.

### 3.2 Reading

The vk138/vk140 bytes look like **valid, live data of another kind**, not damaged file bytes [H].
Two shapes fit:

* **(P) Another owner's writes are in the page.** Something wrote a coordinate-like array over
  part of a streamed resource, starting on a 4 KiB boundary.
* **(Q) The page is right and the reader is wrong.** The interpreter's data pointer comes from
  another object that is stale or corrupt.

"Bytes differ run to run at one address" does not separate them, and does not show a decode or
ordering fault in DirectStorage: live data differs between runs by itself.

### 3.3 Symptoms against mechanisms

| Symptom | Mechanisms that could produce it | For | Against / refuted | Decides it |
|---|---|---|---|---|
| Other-kind structured data where a byte-code header is expected (vk138, vk140) | (a) GPU write recorded against one mapping, run against another (2.3); (b) GPU or CPU write by the title through the linear view after the title recycled the pages, the title relying on console pacing (2.7); (c) in-place image writing physical pages (2.2); (d) older overlapping DirectStorage request landing last (2.4); (e) shape Q | GPU-like data; 4 KiB start; ~1 run in 2 | (c) vk101: no in-place image was unordered; (d) only if the "other" data is file data, which its run-to-run change argues against | E1, E2 |
| `-1` in pooled LOD lists, past the logged request's range (vk136, vk139) | Older bytes or never-fixed bytes: (d); a status seen before the bytes (entry reuse); a page list aimed at the same physical page (not in the ledger); title-level reuse (b) | Address is past the request's range | Short streams 0 (counter exists only with `BOXON_DS_KEEP`, address requests only) | E1, E3 |
| Raw resource-relative words (vk137b) | Bytes arrived after the fix-up pass: (d), entry reuse; fix-ups written through a destination of a deferred `CopyPageMappings` not yet applied, landing in the old page | 103 of 256 blocks did change: a fix-up ran on that page | Pending copies at DS writes 0 (destinations only) | E1, E3 |
| Zero span crossing 64 KiB, ending on 4 KiB (vk103) | Decommit memset racing a recommit (`xmem.rs:3314`); a GPU copy whose **source** was unbound when it ran (zeros copied, mappings 4 KiB-granular); a failed kernel read chunk | Granularity matches | Partial decommits 0 in the runs checked then; reads failed 0 | E2, decommit log |
| 16-byte records aligned on 256 over a CPU-heap hash table (vk57) | GPU write through an alias (a/b); RT instance table has that geometry (`hwrt.rs:254-256`, `581-588`) but lives in our buffers | Shape | Census of the CPU space found no writer (blind to aliases) | E2 |
| 16-bit vertex-like data where pointers are expected (vk101, vk105) | Shape Q with a stale pointer; (a)/(b) | Pages legitimately held streamed vertex data (vk105) | — | E1 |
| Random 8-byte field in a sane object (vk104) | Timestamp write at an address captured at record time with no owner check (`queue.rs:242-255`) [R]; a GPU label or query write (a) | 8 bytes | — | E2 |
| Water absent, boat not driven (vk94, vk102, vk130-vk133, vk141) | Recurrent GPU simulation losing a step: lost-update window (2.5), copy coherence | Independent of crashes (vk102, vk141) | C1 texture fix did not cure it | pass C contract tests |
| Stale or black textures (vk96) | Late resolution and polling of in-place images and refills (1.8) | 728 refills over holes | — | T5, T6 |

Refuted and to keep refuted: NaN preservation (vk139), a regression since vk135 (vk140), GPU
reads of unbound pages as the water cause (vk97), failed or missing DirectStorage calls, early
fences through dropped lists or forced waits (counters above), exact write-back in vk140.

### 3.4 Is there a common cause?

Not shown. What the symptoms share is weaker than a cause: *a page holds bytes that belong to
another moment or another owner*. Three families produce that, and the present architecture
cannot exclude any of them because it has no page state:

* **F1, order**: an effect (GPU write, DirectStorage write, remap) applied against a mapping
  other than the one it was issued for (2.3, 2.4).
* **F2, progress**: the title reuses memory on a signal that means less here than on the console
  (2.7, C5, C6).
* **F3, title-level**: shape Q, with XUMA at most supplying a wrong answer upstream.

Water and textures are most likely separate from the crashes (they occur in runs without G) and
belong to the copy-coherence gaps of 2.5.

### 3.5 Discriminating experiments

* **E1. Who wrote the bytes: CPU or not.** After each DirectStorage request completes on a
  sampled set of pages, hash the destination and arm the existing guard on **every** alias of
  the page, the linear view included. Log each first CPU write (instruction, thread, alias). At
  a crash compare: bytes changed with a logged CPU writer -> F2/F3 and Ghidra starts from that
  writer; bytes changed with no CPU writer -> GPU, kernel or our window, hence F1.
* **E2. Owner check for every GPU write.** For each write-capable reference vkback records
  (unordered views, copies, labels, queries, read-backs, write-backs, in-place images, RT
  post-build), keep `(address, backing)` at record time and compare `backing_of(address)` when
  its serial completes. Key the census by physical page, with no address filter. Any mismatch
  names the writer and the page.
* **E3. Overlapping DirectStorage requests, from existing stream logs, no code.** Join the
  request and destination lines; look for pairs over one address range or one physical identity
  with `seq_i < seq_j` and `done_i > done_j`. Then add lane, request sequence and enqueue time to
  the ledger, record page lists by physical identity, and verify the destination after the copy
  and again before the status.
* **E4. Does the title remap under its own unfinished GPU work?** At each xmem unmap, remap and
  free, ask vkback whether any recorded and not completed op names the range. A count above zero
  proves F1 or F2 is live; zero over a G run removes both.
* **E5. Causal test for F2.** Bound the renderer's lag at `Present` to the console's swap depth
  and compare the G rate over enough runs (base rate about 1 in 2: ten runs each side).
* **E6. Books against the OS.** In the crash note and as a STRICT sampler: compare the full
  64 KiB at each title address with umem's canonical chunk view for the page the books name.

E1 and E2 together split the whole space in one crashing run. E3 costs nothing.

## 4. Target memory architecture

### 4.1 One ledger

`xuma-memory` owns one **page ledger**; every other table of 2.1 disappears or becomes an index
inside it, updated in the same transaction under the same lock.

* Per physical page: state, owner, generation, views `(address, CPU yes/no, GPU yes/no)`, leases.
* States: `Free -> Owned -> Retiring(serial) -> Free`. `Retiring` ends at a timeline value, never
  at a frame count.
* xmem becomes a translation of title calls into ledger transactions and keeps no mapping fact.
  The per-allocation Windows section, viewspace as an authority, `sections.rs`, `umemranges` and
  the `arrange` heuristic go.
* The OS tracker stays as the executor; a verifier compares ledger and OS (E6) in tests and STRICT.

### 4.2 Transitions are transactions with a stream position

Every map, unmap, remap, decommit and free:

1. takes the title's event sequence number `S` at the call;
2. changes the CPU side at the call (what the console does), page-granular, touching only the
   pages the call names;
3. queues the GPU rebind so that it runs **after every submission holding events before `S`**
   and **before any submission holding events after `S`**.

`CopyPageMappings` is then one case of the rule, with its source resolved to page identities at
the call. The `queue_submit` race disappears because the bind sequencer and the submit thread
share one ordered queue of stream positions; nothing is ordered by "what was submitted when I
looked".

### 4.3 Reuse

* A page leaves `Retiring` when the timeline passes every submission recorded before its last
  unmap. umem pieces follow the rule chunks already follow (`bury`/`reap`).
* The title's own reuse of physical pages cannot be refused; it is made *checkable*: each GPU
  write reference carries the generation of the pages it was recorded against, and a mismatch at
  completion is a rule-32 error naming writer and page (E2 becomes permanent).
* In-place images, placed textures, buffer views and RT structures subscribe to page
  generations and are dropped at the transaction's stream position. No polling, no present-time
  comparison, no destination-only rule for RT.

### 4.4 Progress signals (C6 rewritten)

* A fence, a label, a DirectStorage status and the return of `Present` each have a defined
  meaning: every effect they cover is in title memory, and for `Present`, the GPU is within the
  console's swap depth of the title.
* No path advances a signal without its work. Forced waits, abandoned remaps and dropped lists
  become rule-32 errors, not fallbacks.

### 4.5 DirectStorage and other HLE writers

* A request takes a **range lease** on its destination from start of write to status. Transitions
  take the lease exclusively, so no copy is split by a remap; no fault handler is needed for our
  own threads.
* Overlapping in-flight destinations run in submit order.
* The request holds a reference on its file; a status entry refuses a second enqueue while pending.
* The destination generation at enqueue and at completion is checked (today's `MOVED`, made
  exact and permanent).
* The same lease covers kernel reads, timestamps and descriptor reads.

### 4.6 Copies

A copy is allowed where the hardware format differs (console tiling) and then has a contract:
source pages and generations, a dirty epoch per subresource, refill ordered in the stream.
Write-back of GPU-written copies is by texture, not by kind. The page-protection watch stays the
only dirty source Windows offers for section views; it moves into `xuma-memory`, covers every
alias the ledger knows, and its arming is ordered with the first fill.

### 4.7 Budgets

One account in the ledger for pool pages, texture copies, RT structures, staging and scratch,
tagged by owner. An allocation failure is a rule-32 error; no work is dropped.

### 4.8 Can sparse binding plus Windows sections hold these invariants?

| Invariant | Answer |
|---|---|
| One physical identity per page | Yes: section pages, coherent across views by the OS. |
| Stable virtual addresses | Yes: placeholders and capture/replay windows. |
| CPU/GPU coherence | Yes if host import of one view keeps the others coherent: plausible, tested only as a round trip. Gate test T1. |
| Order between rebinds and GPU work | Only what the application builds with semaphores; fully achievable with 4.2. Vulkan gives nothing by default. |
| Atomic CPU remap | **No.** Windows cannot replace a view atomically. The design must never need it: page-granular changes on the named range only, leases for our own threads, and a title thread racing its own remap is the title's fault as on the console (counted). |
| GPU fault on a bad access | **No.** The GPU never faults; unbound reads are undefined on this driver. Validation must be by ledger at record and completion, plus a poison binding in STRICT. |
| Dirty tracking of section views | Only by page protection, per view. |

So: yes for identity, addresses, order and reuse, **provided one sequencer owns every
transition**; no for atomic remap and GPU faults, which the design works around by construction
rather than by fault handlers and timeouts.

## 5. Strategies

| | A: local fixes | B: structural redesign on the same primitives | C: rebuild on other foundations |
|---|---|---|---|
| What | Patch each gap of section 2 where it is | Ledger, stream-ordered transactions, generations, leases, one budget (section 4) | Drop the sparse window and section views (per-resource buffers and copies, or a kernel component for atomic remap) |
| Fidelity | Unchanged; copy coherence stays heuristic | Copy contract makes water/texture faults testable | Per-resource copies are the Legacy design: forbidden |
| Stability | Each fix leaves the next unowned transition; G stays unexplained because nothing can name a writer | Every write has an owner check; G either disappears or is named | Unknown; new risk everywhere |
| Performance | Neutral | Sequencer replaces the 6 ms coalescing guesswork; leases cost one uncontended lock per HLE write; back-pressure may lower title-side latency, not GPU time | Worse (copies) or unknowable (driver) |
| Complexity | Grows: eight tables stay | Falls: one ledger replaces eight tables and five namespaces; xmem shrinks | Highest |
| Risks | False confidence | Large change across four crates; must land in stages behind tests | Violates the native-like rule or needs a signed driver |
| Validation without the title | Poor: no state to assert on | Good: the ledger is a state machine; every contract has a synthetic test (section 6) | Poor until rebuilt |

**B.** C becomes necessary only if gate tests T1 or T2 fail on this driver.

## 6. Action plan

### 6.1 Synthetic integration tests (no title)

Each runs on umem + vkback with generated work, in the existing `greenfield` test targets. They
need the GPU, so they run when no game run is in progress.

| # | Test | Exposes |
|---|---|---|
| T1 | **Alias coherence under import**: write through view A, read on the GPU through the window at B and through the canonical view; all orders, under memory pressure | Foundation gate (4.8) |
| T2 | **Rebind order under load**: thousands of rebinds interleaved with submissions that write a pattern naming their stream position; every page must hold the pattern of the last writer the stream allows | Foundation gate; 2.3 |
| T3 | **Recorded, not submitted**: record a write to A, remap A to another page filled by the CPU, then submit; the second page must be intact | 2.3 path 1 |
| T4 | **Submit race**: test hook between `bind_wait` and `vkQueueSubmit`; one thread submits a write to A, another unviews A and views another page there | 2.3 path 2 |
| T5 | **In-place image across a remap**: unordered clear recorded on an image over P at A; unview A, view P at B with a pattern; submit; B must be intact | 2.2 |
| T6 | **Derived object invalidation at stream position**: image, buffer view and RT structure over a range; remap; the next submission sees the new pages, the previous one the old | C5 |
| T7 | **Reuse with work in flight**: free and reallocate a piece and a pool page while a submission reads them | C4 |
| T8 | **Streaming**: status observed implies bytes present; overlapping requests land in submit order; a remap during a copy never splits it; a released file under a queued request; a reused status entry; short output | C3, 2.4 |
| T9 | **Concurrent reader during a transition**: a thread reads neighbours of a range being unmapped; it must never fault and never see other bytes | 1.3 |
| T10 | **Failure paths**: injected `MapViewOfFile3`, `map_none` and `vkQueueBindSparse` failures; ledger and OS must agree afterwards or the run aborts | 2.1 |
| T11 | **Books against the OS**: random transition sequences, then compare every view with the canonical chunk view | 2.1 |
| T12 | **Watch**: write through alias B of a page armed at A; write between first fill and arming; kernel write into a guarded block | 2.5 |
| T13 | **Back-pressure**: a producer that never waits; the lag at `Present` stays within the bound | C6 |

T3, T4, T5 and T8 are expected to **fail on today's code**; that is their value.

### 6.2 Staged migration and the passes

| Stage | Content | Pass |
|---|---|---|
| M0 | Instruments only, no behaviour change: E1, E2, E3, E4, E6. Tests T1, T2 (gates), T3-T5, T8 written and recorded as failing | G (now) |
| M1 | Page ledger in `xuma-memory`: states, owner, generation, views. xmem writes through it; old tables kept one build as cross-checked mirrors, then removed with the redundant sections and viewspace | D |
| M2 | Stream-ordered transactions: every map/unmap/free stamped and sequenced with submissions; `CopyPageMappings` folded in; piece reuse through `Retiring`; page-granular CPU changes | D + G |
| M3 | Leases and DirectStorage (order, file reference, status entries, verified destination); progress contract and `Present` back-pressure | G |
| M4 | Derived objects on generations: in-place images, buffer views, RT inputs; copy contract and watch moved into `xuma-memory` | C, E, B |
| M5 | One budget; STRICT validation (owner check, poison binding, books against the OS) as acceptance; then pass A can be reopened on a ledger that knows homes | D, then H |

M0 comes first because it may name G's writer in one crashing run; M1-M2 are the redesign proper
and remove families F1 and the unprovable part of F2 whatever M0 finds.

## 7. Method and limits

* Read-only; no build, no test, no game or Ghidra run. Logs of vk134-vk140 read with the escape
  codes stripped; vk141's folder not touched.
* The code was read by five delegated readers (umem; xmem and the crash notes; DirectStorage;
  the gpu-vk memory front end; vkback), each returning line-cited findings. I re-read the lines
  marked [V], which are the ones the verdict rests on: bind ordering, piece reuse, DirectStorage
  workers, status and destination paths, xmem unmap, decommit, physical free, in-place binding,
  the window buffer, list dropping. Statements marked [R] were not re-read.
* Two reader statements conflict with the docs and are left open: a comment in
  `vkback/src/cpuwrites.rs:1-9` says removing GPU writes into the CPU space ended G, where
  STATE.md says the census found no such write; and CONTRACTS.md's `COOL_FRAMES` is not in the tree.
* The half-float reading of the vk138 page is an interpretation of 0x2000 bytes, not a decode.
* No title code or data is reproduced here.
