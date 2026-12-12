# umem and Vulkan conformance (study, 2026-12-12)

The question (lead, 2026-12-12). umem breaks two valid-usage rules on the target machine (RX 7800 XT,
AMD's Windows driver 26.11.2), and vkback and the render core run on that design without a fault.
Is there a memory architecture that is fully Vulkan-conformant and keeps umem's advantages?
* **C1**: one physical page per title page, seen at the title's CPU address, with CPU aliases and
  remaps.
* **C2**: one stable flat GPU address, `bias + a`.
* No copies, no indirections, no costly synchronisation.

The study changes nothing in umem. Tools and prototypes live in `runtime/greenfield/umem-study`
(`umem-caps`, `umem-proto windows|current|cost`). The outputs are in `runs/2026-12-12-umem-caps.txt`,
`runs/2026-12-12-umem-proto-windows.txt` and `runs/2026-12-12-umem-proto-current.txt`. All runs used
the Khronos validation layer.

## Answer

* **VUID-VkBufferCreateInfo-size-06409 (window larger than maxBufferSize) has a conformant
  solution, measured.**
  * The title space becomes 64 windows of 2 GiB at fixed back-to-back addresses.
  * The flat address `bias + a` and every umem property are unchanged.
  * Accesses that cross a window border are handled by kind:
    * shader loads by address need nothing;
    * copies are cut into one region per window;
    * the rare vertex or index range over a border goes through a "seam" buffer bound to the
      same pages.
  * All of it passes on the GPU, with no validation message of its own (W0-W9). The one message
    in those runs, VUID-VkMemoryBarrier2-dstAccessMask-03916, came from the prototype's own test
    barrier (HOST_READ under ALL_COMMANDS). It was fixed after the run (a separate HOST barrier).
    It is not part of the design.
* **VUID-VkSparseMemoryBind-memory-02731 has no conformant solution on AMD's Windows driver as it
  is exposed today.** It cannot be had without copies or a translation table in the shaders.
  * Every way Vulkan offers to give a page a chosen GPU address is closed for memory the OS maps
    at a chosen CPU address, and the reverse (section "The limit, proven").
  * This is a driver capability, not a hardware or platform limit:
    * the same operation works on this driver (C2: equal bytes both ways);
    * AMD's open driver code refuses it by a blanket rule;
    * RADV (Linux) exposes it, so umem's design is conformant there.
* **Recommendation:**
  1. Take the 2 GiB windows (06409 solved).
  2. Move the title's GPU-only memory to memory Vulkan allocates, in VRAM. That part becomes
     fully conformant and reads about 21 times faster than host memory (W8).
  3. Keep host-memory imports, bound sparse, for title memory the CPU and the GPU both see. This
     is the one remaining, named deviation, checked at start-up by a functional probe.
  4. Ask AMD to report host allocations as compatible with sparse buffers. This is outward-facing
     and needs the lead's decision.

## The two rules, as the validation layer states them

* **02731** (`vkQueueBindSparse`): "If memory was created by a memory import operation, the
  external handle type of the imported memory must also have been set in
  VkExternalMemoryBufferCreateInfo::handleTypes ... when the resource was created."
* **00920** (`vkCreateBuffer`, the way out of 02731): the handle types a buffer declares "must only
  contain bits that are also in ... compatibleHandleTypes, as returned by
  vkGetPhysicalDeviceExternalBufferProperties" for the buffer's flags and usage. So the driver's
  answer for a *sparse* buffer decides.
* **06409**: "size must be less than or equal to VkPhysicalDeviceMaintenance4Properties::
  maxBufferSize."
* **Import and capture-replay** (the other way to choose a GPU address): "If the parameters define
  an import operation, VkMemoryOpaqueCaptureAddressAllocateInfo::opaqueCaptureAddress must be zero."
  The host-pointer import is named on its own as well.

`runs/2026-12-12-umem-proto-current.txt` reproduces both of today's messages on an isolated model
of umem:
* a section view imported as host memory, aliased at a second CPU address;
* bound into a 16 GiB capture-replay window.

The bytes are equal both ways, CPU (alias view) -> GPU and GPU -> CPU. The layer reports 06409 at
the window and 02731 at the bind. Into a 2 GiB window only 02731 remains.

## Driver facts (AMD 26.11.2, Vulkan 1.4.359; `runs/2026-12-12-umem-caps.txt`)

| Fact | Value |
|---|---|
| maxBufferSize, maxMemoryAllocationSize | 2 GiB, 2 GiB |
| maxMemoryAllocationCount | 4294967295 (no practical limit) |
| sparseAddressSpaceSize | 65512 GiB; residencyNonResidentStrict = 1 |
| sparseResidencyAliased, bufferDeviceAddressCaptureReplay | yes, yes |
| Capture-replay sparse buffer of 2, 4, 16 GiB | made at the exact asked address (4 and 16 GiB break 06409) |
| Capture-replay sparse buffer of 32 GiB | VK_ERROR_UNKNOWN (also beyond maxBufferSize) |
| VK_EXT_map_memory_placed | **absent** |
| VK_KHR_device_address_commands | present; VK_EXT_vertex_address_binding_unrestricted absent |
| Host pointer of a section view | importable as types 1, 3, 5, 7 (and twins 9-15): host memory only |
| External buffer properties, any of the 10 handle types, any sparse flag set (SB, SB\|RES, SB\|RES\|AL, with or without CR), any usage | **none** (not importable, not exportable, nothing compatible) |
| Same, non-sparse buffers | HOST_ALLOCATION importable; OPAQUE_WIN32(_KMT) import/export; D3D11 texture and D3D12 resource dedicated-only imports; **D3D12_HEAP: none** |
| External image properties with sparse flags | not supported for any handle type |
| A 2 GiB sparse buffer that declares a handle type anyway | the driver makes it; the layer reports 00920 for each of the 7 Windows types |
| Memory exportable as OPAQUE_WIN32(_KMT) | in no host-visible type (the buffer's types hold device-local ones only) |
| A section handle given as OPAQUE_WIN32 | invalid usage (VUID 00666: opaque types cannot be queried from a foreign handle) |

### The same question in the drivers' sources

The sources are shallow clones in `C:\Users\robin\Documents\Projects\ext\`.

* **AMD xgl** (`icd/api/vk_physical_device.cpp`, `GetExternalMemoryProperties`), the open
  counterpart of the Windows driver.
  * `GetExternalBufferProperties` passes `isSparse = (flags & SparseEnablingFlags) != 0`.
  * Every handle type is handled inside `if (isSparse == false)`. For a sparse buffer the
    features stay 0 and the call returns `VK_ERROR_FORMAT_NOT_SUPPORTED`.
  * That is a blanket rule. It does not test whether the memory can be remapped. PAL's
    `RemapVirtualMemoryPages` takes any GPU memory, pinned host memory included (`gpuMemory.cpp`:
    a pinned allocation is ordinary non-local GPU memory). The measured behaviour agrees: the
    bind works.
* **RADV** (`radv_formats.c`, `radv_GetPhysicalDeviceExternalBufferProperties`).
  * It ignores the buffer's flags. HOST_ALLOCATION is importable, and OPAQUE_FD and DMA_BUF are
    importable and exportable, whatever the sparse flags.
  * It exposes `VK_EXT_map_memory_placed` (`memoryMapPlaced = true`; `radv_device_memory.c`
    honours `VkMemoryMapPlacedInfoEXT`).
  * So on Linux, umem's original design is conformant: Vulkan memory mapped at the title's
    address, or a dma-buf mapped at several addresses, bound sparse into the window.
* **vkd3d-proton** (`libs/vkd3d`).
  * `OpenExistingHeapFromAddress` / `FromFileMapping` import host memory with HOST_ALLOCATION into
    plain buffers only. Such heaps take placed cross-adapter buffers, never sparse binds; its
    sparse (reserved) resources bind memory Vulkan allocated.
  * It creates buffers beyond maxBufferSize with only a FIXME (`resource.c`). That is industry
    practice, but not conformance.
  * Its GPU-address lookup (`va_map`) is a CPU-side table. vkd3d never needs a shader-side
    translation, because D3D12 placed resources live in heaps it allocates itself.
* **DXVK** has nothing on this point. Its sparse (tiled) resources bind memory it allocates; host
  imports are not used for them.

## The limit, proven (02731)

What a title page needs:
* (a) a CPU view at an address the title or xmem chooses, several views of one page (aliases), and
  a view that can change page (remap);
* (b) a GPU view at `bias + a`;
* (c) both views on one physical page.

The ways each side can be had on this driver, conformantly:

* **CPU at a chosen address.**
  * An OS section (`MapViewOfFile3`) or private memory: the OS owns the pages.
  * Vulkan memory: only through `vkMapMemory`, at an address the driver chooses, once per memory
    object (no `VK_EXT_map_memory_placed`).
  * A second mapping of Vulkan memory needs an exported handle. The only exportable types are
    device-local, and an exported handle is not a section.
  * So a chosen CPU address, an alias or a remap requires OS-owned pages.
* **GPU at a chosen address.**
  * Sparse binding, or capture-replay of a memory allocation.
  * Capture-replay is forbidden for every import (above).
  * Sparse binding of imported memory needs a handle type the driver reports compatible with
    sparse buffers. It reports none, for every handle type.
  * So a chosen GPU address requires memory Vulkan allocated.
* **Bridges between the two sides.**
  * OS pages to Vulkan through D3D12 (`OpenExistingHeapFromFileMapping`, then a shared heap
    handle): D3D12_HEAP is not importable for buffers at all, and nothing is sparse-compatible.
  * Vulkan pages to the OS through an exported handle: not host-visible, and not a section.
  * Nothing exists in Vulkan or the OS to map OS pages at a chosen GPU address, or driver pages at
    a chosen CPU address.

So (a), (b) and (c) cannot hold together conformantly for one page. Every remaining design gives up
one of them:
* (a): the title cannot see its page at its address;
* (b): a translation is needed between title addresses and GPU addresses, which shaders that
  compute addresses from data must perform, i.e. an indirection;
* (c): two pages kept in step, i.e. copies.

## Candidate architectures

| | Design | C1 | C2 | 02731 | 06409 | Cost / verdict |
|---|---|---|---|---|---|---|
| A | Today: sections imported as host memory, bound sparse into 16 GiB windows | yes | yes | breaks | breaks | works on this driver (C2 prototype) |
| B | A, with 64 back-to-back 2 GiB windows (+ seam buffers) | yes | yes | breaks | **conformant** | measured: W0-W9 pass; see below |
| C | Bridge through D3D12 (section -> existing heap -> shared handle -> Vulkan) | - | - | - | - | **closed**: D3D12_HEAP not importable for buffers; no handle type sparse-compatible |
| D | Vulkan memory mapped at the title address (`map_memory_placed`), bound sparse | yes | yes | conformant | with B | **closed on AMD Windows** (no extension); the conformant design on RADV |
| E | Vulkan memory, the driver's `vkMapMemory` address given to the title as its address | **no** | yes | conformant | with B | no alias (one map per object, exports not host-visible), no remap of a CPU address, addresses beyond 2^37, title-chosen addresses impossible: breaks C1 |
| F | Vulkan memory as the page's only home, bound sparse; the title's CPU view a section kept in step on faults (write-watch, copies) | **no** (two pages) | yes | conformant | with B | systematic copies on every CPU-GPU shared page: rejected (each CPU-written, GPU-read page pays a fault, a copy and a rebind; earlier measure 0.5-1.1 ms/MiB moved, feasibility.md) |
| G | Host memory imported into plain buffers (conformant), GPU at the driver's address per chunk | yes | **no** | conformant | n/a | shaders translate title addresses (page table): the indirection the window removed (feasibility.md: 556k lookup sites) |
| H | **Split by CPU visibility**: title memory with no CPU access as Vulkan memory (VRAM) bound sparse; CPU-visible title memory as A/B | yes | yes | **conformant for GPU-only memory**, breaks for CPU-visible | with B | no copy, no indirection; VRAM reads 595-609 GB/s against 28 GB/s for host memory (W8) |
| I | `VK_KHR_device_address_commands` for vertex, index, copy and indirect ranges | - | - | - | - | does not lift the rule: a range must still lie in one buffer ("the buffer from which addressRange was queried"); `vertexAddressBindingUnrestricted` is absent. Seam buffers stay |

### B in detail (06409)

* **Layout.** Window size `S` is the largest power of two within maxBufferSize: 2 GiB here, 64
  windows for 2^37 bytes. Window k is at `BIAS + k*S`, by capture-replay: exact and contiguous (W0,
  19 ms for all 64).
* **What stays.** The flat address `bias + a`, the one root constant and the device bias. Title
  address `a` sits in window `a >> 31` at offset `a & (S - 1)`: a shift and a mask, not a table.
  umem already cuts binds and lookup records at window borders (`binds.rs`, `insert_mapping_with`).
  The render core already asks `locate(address, len) -> (buffer, offset)`.
* **Loads by address in shaders.** No buffer rule applies to one load other than lying in a
  buffer. An aligned load of N <= 16 bytes never straddles a 2 GiB border. W1 reads 256 KiB across
  windows 0/1 with one pointer.
* **Copies.** One region per window, the same bytes (W2, both directions).
* **Vertex, index and texel ranges over a border.** A seam buffer: a sparse buffer of one window's
  size, centred on the border, bound to the same pages (SPARSE_ALIASED). It is a second GPU view
  of the same page, not a copy (W3: indices over the edge and vertices over the edge, fetched
  through the seam, and the windows see the same pages). Seams are made per border when a range
  first crosses it, and are derived bindings in the ledger (C0). The extra binds are paid only for
  pages near a border in use.
* **Flat descriptor views.** vkback's flat views are already 64 views of 2 GiB over the window
  (`flatviews.rs`). With 2 GiB windows each view is exactly one window.
* **Aliases, remaps, coherence.**
  * A page at two title addresses in two windows (W4).
  * A remap A -> B -> unbound at an unchanged address, which reads 0 once unbound (W5).
  * CPU -> GPU and GPU -> CPU equal for host memory and BAR, GPU -> GPU for VRAM (W6).
  * 64 window addresses unchanged through all binds (W9).
* **Bandwidth.** Streaming 256 MiB of VRAM across windows 31/32 runs at 609 GB/s, and inside one
  window at 595 GB/s (W8). A border costs nothing.
* **Bind cost.**
  * W7: 4096 single-page binds in one 2 GiB window cost 543 ms bind+wait (662 ms unbind). The
    same 4096 spread over 64 windows cost 51 ms (24 ms).
  * This agrees with the earlier umem probe: bind cost grows with the ranges of the buffer bound
    into (`tests/sparse_cost_probe.rs`, `bind_cost_is_per_buffer`).
  * Not yet measured directly: a 16 GiB window against a 2 GiB one. `umem-proto cost` (K1) does
    it, empty and with 16384 ranges already bound. W7 alone does not show that 2 GiB windows bind
    faster than 16 GiB ones.

### H in detail (02731 where it can be solved)

* **Which memory.** Title memory whose attributes give the CPU no access (`Kind::from_xbox_attributes`:
  0x800; the "VRAM" kind). umem reads the attribute as "no CPU access"; this is umem's inference
  from measured values, not yet checked against the platform references (below).
* **Its home.** VRAM that Vulkan allocates, bound sparse into the windows. This is conformant:
  W1-W6 do exactly that with no validation message of their own (types 0 and 2 for VRAM and BAR,
  1 for host).
* **Writes by our own runtime** (DirectStorage destinations, fills) reach the page itself:
  * through a BAR mapping at the driver's address (type 2, W6 BAR: coherent both ways), the
    title never seeing that address;
  * or through a GPU copy.
* **One identity per page.** It holds: one page, two views. Neither view is a copy.
* **Gain.** Beyond conformance, the GPU reads that memory at VRAM speed. Today every umem chunk is
  host memory, "VRAM" kinds included (pass-a.md: 9.6 GB in GTT at the boat; W8: 28 GB/s against
  595 GB/s).
* **To prove before relying on it.**
  * That the title never touches such memory with its CPU. The console contract must be checked
    in the platform references (the attributes and their CPU access). The share of the title's
    memory that is GPU-only must be measured (umem's report by kind).
  * A touch that breaks the contract would be a rule-32 error, not a silent migration.

### What remains non-conformant, precisely

After B and H, one rule-break remains, and one only:
* **02731** at every sparse bind of a host-memory import (HOST_ALLOCATION_EXT) into a title window,
  for title memory that the CPU and the GPU both see;
* the same, at images bound over such pages (`bind_image_pages`; images report no sparse-compatible
  handle type either).

Nothing else in the design breaks a rule known so far. The behaviour it relies on:
* PAL remaps pinned host memory like any GPU memory;
* the bind takes effect, and both views read the same bytes;
* proven by C2 (16 GiB and 2 GiB windows) and earlier by vk-poc (feasibility.md).

The behaviour is **measured, not promised**: a driver update may change it without notice. It is
kept visible:
1. A start-up probe in umem, in the spirit of C2: import a section view, bind it sparse into a
   window, CPU write -> GPU read, GPU write -> CPU read, alias, remap. A failure refuses the start
   with a rule-32 error, never a silent fallback.
2. A declared exception in CONTRACTS.md C1/C2, naming the rule, the driver and the probe.
3. The validation layer's 02731 filtered by its id only. Every other message still counts.

On RADV the same design is conformant as it stands.

## Recommendation

1. **Take B (2 GiB windows, seam buffers).** It is conformant (06409), costs nothing measurable
   in bandwidth, and needs no change to the flat address. It may also make binds cheaper; K1 will
   tell.
2. **Take H.** Title GPU-only memory moves to Vulkan VRAM, after the console contract on CPU access
   is checked and the share of such memory is measured. It is the structural performance gain of
   this study as much as a conformance gain.
3. **Keep A/B for CPU-visible title memory, as a named and probed exception (02731).** Do not take
   E, F or G. They break C1 or C2, or reintroduce copies or indirections, to satisfy a capability
   bit the driver withholds while implementing the behaviour.
4. **Lead's decision (outward-facing):** report to AMD that `vkGetPhysicalDeviceExternalBufferProperties`
   answers nothing for HOST_ALLOCATION (and OPAQUE_WIN32) with sparse flags, while the driver binds
   such memory correctly. If AMD reports it, A/B becomes conformant unchanged. Another way out:
   `VK_EXT_map_memory_placed` on Windows would make D possible.

## The console contract on GPU-only memory (lead's condition for H, 2026-12-12)

What the platform's references say, in our words:
* **The protection word.**
  * The low byte is the CPU's protection, as on any Windows: none, read, read-write, write-copy
    and the execute forms, plus no-cache 0x200 and write-combine 0x400.
  * Above it is the GPU's: 0x800 no access, 0x1000 read, 0x2000 read-write, 0x4000/0x8000/0x10000
    the execute forms, plus coherent 0x20000 and GPU no-cache 0x40000.
  * **0x800 means "the GPU has no access"**. umem and the HLE's view-space census read it as "GPU
    memory without CPU access" (fixed, below).
* **How the reference title asks for memory** (the title's runtime, read in Ghidra read-only: call
  sites of the memory imports, `G:\victory-re\XmemCallSites.txt`; and a new script outside the
  repository, `xuma-work\ghidra-umem`).
  * Every commit is CPU read-write: 0x2004, 0x22004, 0x2404, 0x42404 and 4.
  * Its physical pool is viewed through three reservations over the same pages: 4 (CPU only),
    0x801 (CPU none, GPU none) and 0x2004 (CPU and GPU read-write).
  * The title imports no protection-change function at all, so a protection is never changed
    after the allocation.
  * Committed (virtual) memory has no alias API: only physical pages can be shown at several
    addresses.
* **What the runs show** (xr62, xr78, xr79: the same in all three).
  * Committed title memory by class: 0x22004 2331 MB, 0x2404 2294 MB, 0x2004 50 MB, 0x42404
    0 MB, all CPU read-write.
  * Every pool page ever shown is shown through the CPU read-write space 0x2004.
* **Conclusion.** On the reference title, no title memory is GPU-only by the console contract. The
  generic mechanism (below) has nothing to place there, and every title page stays a host page
  (the declared 02731 exception).

## Implemented (branch `xuma/umem-conformance-study`)

* **B, 2 GiB windows with seams** (8c7dc7c; umem `seams.rs`).
  * 64 windows at fixed back-to-back addresses (WIN_SHIFT 31); start refused below a 2 GiB
    maxBufferSize.
  * A range over a border is answered by `locate_span` in its seam: lazy, one per border, bound to
    the same pages. It replays the window binding book at its creation and mirrors every later
    window bind.
  * Seams take capture-replay addresses in their own region below the windows.
* **The 02731 exception, checked at every start** (8c7dc7c; `os_win.rs` `probe_host_sparse`).
  * A section page bound sparse: CPU (alias view) -> GPU, GPU -> CPU, and a remap. A failure
    refuses the start (rule 32).
  * The validation layer's 02731 messages are not filtered. CONTRACTS C1 names the exception.
* **The 0x800 reading fixed** (4418b93).
  * umem `protection.rs` decodes the word by its bits. `Kind::from_xbox_attributes` and the
    bridge's commit by attribute follow it. 0x801 is no longer GPU memory; the title never
    commits it.
  * The HLE's view-space class is `NO_CPU` (label "nocpu"; xmem `no_cpu_space`), with the same
    behaviour for every word the title uses: no CPU mapping where the CPU has no access.
  * 0x2001 (GPU read-write, CPU none) was read as both-cached before.
* **H, generic: GPU-only title memory in native VRAM** (4418b93; the integrator's decision with
  the lead's delegation).
  * A commit whose protection gives the GPU access and the CPU none goes to
    `Memory::commit_gpu_only`. That is device-local VRAM Vulkan allocates (BAR type when present),
    bound sparse at `bias + a`: no host import, so 02731 does not apply.
  * No CPU view. The caller's private CPU pages are given back, and the range stays reserved
    with no access.
  * Booked to `Account::Chunk(Vram)` on the device-local heap (budget.rs, shared with the
    renderer's card memory).
  * An alias is `view_gpu_only`: the same VRAM page at another address. A remap is a decommit
    and a commit.
  * Our own writes go through the BAR: `write_native`, bridge `OP_WRITE_NATIVE`, xmem
    `write_title`.
  * A CPU view or CPU access asked over it is refused (rule 32). The console gives no way to add
    one on the reference title: no protection change, no alias of committed memory. Moving the page
    to a host import with its content at its queue position is not built.
  * Not used by the reference title (above).

## Bind cost (K1-K7, e509607; `runs/2026-12-12-umem-proto-cost.txt`, without the validation layer)

* **The seconds seen first were the validation layer's.** With it, K1 runs take 515-3840 ms and
  grow with the ranges bound: the layer tracks every bound range. Without it, measured on the
  device:

  | Measure | Without the layer |
  |---|---|
  | 4096 single-page binds into a 2 GiB window (bind+wait) | 1.56 ms empty, 1.81 ms with 8192 ranges bound |
  | Same into a 16 GiB window | 1.63 / 1.16 ms |
  | Per bind | ~0.3-0.45 us |
  | One flush of 1024 pages (K2) | 0.27 ms; 0.58 ms with a seam mirroring them (twice the binds) |

* **K4 and K6.** The cost per bind does not depend measurably on the ranges bound in the target
  buffer or in another, nor on the window size (1, 4 or 16 windows over the same ranges). Every
  row is below the probe's resolution (0.0005 ms per bind).
* **K5.** Making 8192 separate page binds took 10.3 ms, 8192 adjacent ones 2.3 ms, one range of
  the same 512 MiB ~0 ms. Merging contiguous binds pays: umem's merge (`UMEM_BIND_MERGE`, on by
  default) stays.
* **K7.** Four threads on four queues (2.3 ms) are slower than one queue (1.0 ms): one sparse
  queue stays.
* **Conclusion.** The bind path stays as it is:
  * 2 GiB windows, one queue, adjacent binds merged;
  * a remap of a 64 KiB page costs under a microsecond of CPU on this driver;
  * a seam doubles the binds of its range only.

  umem logs `umem binds: ...` (calls, ranges, ms per call and per range, ranges bound per window)
  every 1024 flushes, so a game run gives the production numbers.

## Measurements to run (integrator)

* `umem-proto windows` and `current`: run (2026-12-12 outputs in runs/).
* `umem-proto cost`:
  * K1: binds into 16 GiB against 2 GiB windows.
  * K2: one flush of 1-1024 binds, 64 KiB pages and 4 MiB extents, into a 16 GiB window, a 2 GiB
    window, and a 2 GiB window plus its seam.
  * K3: heap use of the 64 windows, 8 seams and a 256 MiB bind made twice.
* umem GPU tests:
  * `seams` (a range over a border through its seam, remap after the seam);
  * `gpu_only` (the mechanism above);
  * `sparse_mode`, `contracts`, `contracts_ext`, `gpu` (every harness now runs the start-up probe).
* The render probe set (`xr-*-probe`) on the branch, and the AMD reproducer (outside the
  repository).

## Migration plan (as proposed before the decision; steps 2-4 are now implemented, above)

1. **Measure first.**
   * Run `umem-proto cost` (K1).
   * Count, in one run, the vertex, index, texel and copy ranges that would cross a 2 GiB border.
     The render core's `vertex_unlocated` counter, and `locate` at `S = 2^31`, give the rate of
     seam use.
   * Measure the share of title memory by kind (GPU-only vs CPU-visible).
2. **B in umem.**
   * `WIN_SHIFT` from maxBufferSize at start (a power of two; refuse to start below what C2 needs).
   * 64 windows at `BIAS_REQUEST + k*S`, made before anything else as today. `title_window` keeps
     window 0 and the bias.
   * Seams: one sparse buffer per border in use, bound with the same pages as the windows. It is
     a derived binding in the ledger (C0), unbound and rebound with the pages around it.
   * `locate` answers a seam for a range over a border. Copies are cut per window
     (`Tables::locate` callers in the render core).
   * Tests:
     * umem contracts T1/T2/T4 over a border;
     * a seam draw like W3;
     * the bias check;
     * a validation-layer run of `umem-proto windows` in CI on a GPU runner when one exists.
3. **H in umem and xmem.**
   * Placement by attribute: GPU-only kinds go to Vulkan-allocated VRAM chunks (types 0/2), bound
     sparse.
   * The title's CPU range for them stays inaccessible; a touch is a rule-32 error.
   * Runtime writers use the BAR mapping or a GPU copy (DirectStorage destination path, fills).
   * Tests: placement by kind; a DirectStorage write landing in a VRAM page; C3 for BAR pages.
4. **The exception for CPU-visible memory.** The start-up probe, the CONTRACTS.md entry, and the
   validation filter by id (02731 only).
5. **Delete what B replaces:** the 16 GiB window constants, the probes' 16 GiB assumptions
   (`sparse_mode.rs`, `sparse_probe.rs`), and the comments on vk-poc's 16 GiB limit as a design
   input.

## Not proven, open

* The cost of a 16 GiB window against a 2 GiB one (K1): built, not run.
* How often real ranges cross a 2 GiB border (seam use): not measured.
* That title memory with GPU-only attributes is never touched by the title's CPU: to check in the
  platform references and by a run with those ranges inaccessible.
* Images over title pages (`bind_image_pages`) under B: the seam rule for an image that crosses a
  border is not prototyped.
* Ranges over a border in ray-tracing build inputs: not prototyped. They take seams or a cut like
  copies.
* Whether a future AMD driver reports sparse compatibility or placed mapping: unknown. umem-caps
  answers it in one run.
