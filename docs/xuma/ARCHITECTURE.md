# XUMA: target architecture (2026-12-04; memory model revised 2026-12-09, section 13)

> **Section 13 is the current memory and placement model** (lead, 2026-12-09). Where sections 2-4,
> 7 and 12 describe placement differently, section 13 wins; they stay as the history of the
> decisions.

> Audit of what exists against this target (component map, inherited assumptions, naming plan):
> [AUDIT-2026-12-05.md](AUDIT-2026-12-05.md). Contracts between components: [CONTRACTS.md](CONTRACTS.md).

Lead's directive (2026-12-04): direct Vulkan on Windows with AMD's driver; the GPU's page tables
replace the software directory. This document is the plan; `STATE.md` is the progress.

## 1. One title space, translated by the GPU

* 128 GiB of title addresses (`TITLE_ADDRESS_BITS` 37) = 8 capture/replay sparse buffers of 16 GiB at
  device address `0x2000_0000_0000 + title` (driver limits: <= 16 GiB each, < 2^48). Made once at
  start; never move.
* A shader reaches title byte `t` at `BIAS + t`: one 64-bit add, one `global_load`/`global_store`
  (PoC ISA). No directory row, no slot, no per-lane view choice.
* Every 64 KiB title page is bound (vkQueueBindSparse) to **its one physical home**, or to nothing.

## 2. Physical pages and their homes

The title's physical pool (XMemAllocatePhysicalPages: measured 6.3 GB, plus 2.3 GB WC and 2.4 GB
cached GPU memory) is a set of physical pages. A physical page has exactly one home at a time:

| Home | Vulkan memory | CPU access at the title address | When |
|---|---|---|---|
| RAM | title RAM imported in place (VK_EXT_external_memory_host on our section) | yes, direct | the CPU touches it (cached CPU views, `0x2004`/`0x22004` written by the CPU) |
| VRAM | device-local, not host-visible (type 0) | **no**: CPU view is a placeholder | GPU-only use: views only in the GPU-only space (`0x801`), render targets, textures streamed once |
| VRAM, BAR-visible | device-local + host-visible (type 7, ReBAR) | through the driver's mapping only (not at the title address) | our own HLE writes (DirectStorage, uploads) into VRAM pages without moving them |

Aliases (one physical page at several title addresses, CPU and GPU-only spaces at once) bind the
same Vulkan memory at each address: never a copy.

Today (Boxon on Windows) every home is RAM: the GPU reads all title memory over PCIe (26 GB/s vs
387 GB/s, PoC). **Moving GPU-only pages to VRAM is the first performance change.**

## 3. Placement by real use (E3 S6, lead 2026-12-07; pass-a-reassessment.md section 9)

1. **Title pages: home RAM, from the first map to the last.** No migration, no parked view, no
   fault path, no watch window: no ping-pong and no global wait by construction. Aliases bind the
   same memory. (Pass A v1's VRAM homes, devheap, parking, pins and placement thread were deleted
   in S6: they were not C0-C9 conformant.)
2. **Derived images** (conversions: swizzled and XOR textures, BC): VRAM, in the arena's copy
   class. Residence under the budget: only copies no slot shows go, ahead of the limit.
3. **GPU-written images**: VRAM, never evicted, made at first use (arena class `Written`).
4. **In-place images**: linear uncompressed textures of every shape the driver lays out as the
   console (CONTRACTS.md C1 driver facts), on their title pages.
5. **CPU-written, GPU-read-once data** (detile tables and runs, staging, uploads): host memory
   (S2: no measurable GPU cost, vk209 -> vk210). **RT structures**: VRAM, arena class `Rt`.
   GPU -> GPU intermediates (the fill ring): VRAM, sized by measured need.
6. **Arena**: blocks by class (RT heap blocks, GPU-written images, copies) as a preference; an
   empty block serves any class; a piece goes elsewhere only into a real free range long enough
   (S3, vk208/vk209).
7. **Dynamic RAM/VRAM placement of title pages stays a target capability**, re-evaluated in pass
   H on objective measures (GPU time bound by reads of title memory over PCIe), and then only
   through the ledger: transactions, generations, leases (DS-2), dependencies, one-way moves for
   ranges with proven GPU-only use. Never a silent fallback.

## 4. Budget, residency, reuse

* One VRAM budget (VK_EXT_memory_budget), headroom for our own resources (swapchain, BVH, scratch).
  Over budget: evict the coldest VRAM runs to RAM (same path as a CPU-touch migration, without the
  fault).
* Freed homes are reused after their fence (no allocation per migration: VRAM in 64 MiB chunks
  suballocated in 64 KiB pages).

## 5. Invariants (Native Only, STRICT)

* One physical home per page; a second copy exists only during a migration, between copy and
  rebind, never visible to either side.
* The ledger (umem's mapping book) owns identities, mappings, homes, migrations; it is never read by
  a shader.
* Unbound pages read 0 on the GPU (residencyNonResidentStrict): **STRICT must catch it**: every
  bind/unbind is checked against the ledger; in STRICT, holes in the title space are bound to a
  poison page whose reads are detected (a 64 KiB page of a known pattern, checked after each
  frame), and VK_EXT_device_fault names any real fault.
* Diagnostics are switches outside production shaders (no directory in production).

## 6. What comes from where

| Part | Source | Action |
|---|---|---|
| HLE, loader, DirectStorage, title services | Boxon | keep |
| Shaders: console ISA -> DXIL -> SPIR-V | Boxon/VKtory (victory-shader lineage) + dxil-spirv (MIT) | keep; by-address loads become raw BDA (`flatviews` descriptors -> one push-constant bias) |
| Renderer (vkback) | VKtory greenfield | keep; adapt memory-facing parts |
| umem (title memory) | VKtory + Boxon Windows | rewrite homes: VRAM homes, migrations, budget (sections 2-4) |
| Windows title space | ours (PoC) | done (8 x 16 GiB windows) |
| Ray tracing | Boxon: DXR 1.1 via ray query + software BVH | move to hardware AS (VK_KHR_acceleration_structure), as approved for D3D12 |
| D3D12 Victory | ours | reference only (benchmarks) |

## 7. Order of work

1. Reach gameplay on the current Boxon base (find what blocks after loading).
2. VRAM homes for GPU-only memory (first perf lever), with CPU-fault migration and DirectStorage
   writes through BAR/GPU copy.
3. Shaders: raw BDA for title addresses (drop flat views).
4. Budget/eviction, hysteresis, batching.
5. Hardware RT.
6. Non-STRICT audit run, global analysis, grouped fixes, STRICT validation, PresentMon vs D3D12
   reference.

## 8. Memory authority (redesign M0-M5, lead 2026-12-05)
The sections above stay the target; the memory study (memory-architecture-study.md) showed the code
did not hold them. The way to hold them is one authority:
* **One page ledger** (`xuma-memory`, contract C0) is the only source of truth for physical pages:
  state, owner, generation, views, leases. xmem translates title calls into ledger transactions and
  keeps no mapping fact; umem's sections, views and sparse window are the executors; the former
  tables (xmem physical/pages/shown, viewspace authority, per-allocation sections, gpu-vk range
  tables, umemranges) are deleted.
* **Transactions with a stream position**: every map/unmap/remap/decommit/free, on the CPU side and
  as a GPU rebind, is ordered against the GPU work that uses the pages (recorded, submitted,
  completed), by per-range dependencies, never a global wait. CopyPageMappings is one such
  transaction with its source resolved at the call.
* **Generations and leases prevent** conflicts: HLE writers (DirectStorage, kernel reads, timestamps)
  hold range leases; transitions wait for or refuse them; GPU write references carry the generation
  they were recorded against.
* **Derived objects** (GPU-written textures and their write-back, in-place images, buffer views, RT
  inputs) subscribe to page generations from the start.
* **Progress signals mean progress**: fences, labels, DS statuses and Present cover their effects;
  Present keeps the GPU within the console's swap depth.
* **One budget** for pool pages, texture copies, RT structures, staging and scratch.
* Gate: the primitives stay only if T1 (alias coherence under host import) and T2 (rebind order
  under load) pass on the AMD driver.

## 9. Coherence in three dimensions (proposed, M4 audit 2026-12-06)

The audit of vk151 (texture-latency.md 6-8) found one gap behind its three anomalies: the
architecture had an authority for **identity** and none for **content** or for the **life cycle** of
what is derived from title memory.

| Dimension | Question | Authority | Signal to derived objects |
|---|---|---|---|
| Identity | which page is at this address; whose is it | the page ledger (C0): owner, backing, views, generation | transitions, applied at the owner's stream position; an object is invalid when one of **its** addresses shows something else |
| Content | are these bytes the ones this object was made from | the derived registry's content version (C8), fed by every writer | `wrote(bytes)`: the objects made from those bytes, through every view of the page, are told; they stay valid and are updated before their next use |
| Life cycle | is this object ready, stale, dropped, to be made again | its owner (vkback), on the two signals above | made (not ready) -> filled at version v (ready) -> stale (content) -> filled again; or dropped (identity) with its logical identity kept -> made again when named, its descriptors read again |

Rules that follow:
* The ledger and the primitives stay as they are; the registry gains the content dimension. No new
  table of page facts: a write is turned into the views of its pages by asking the ledger.
* A descriptor shows an object only in the state "ready at the position being handled": a fill
  owed because of a reported write or an arrived page is made ahead of the lists that use it, never
  queued behind a budget.
* Deliberately partial or non-resident (the title's own streaming: holes, levels not requested) is
  a state of its own, not staleness.
* What cannot be made coherent is said: a writer that does not report, a use of a stale copy.

## 10. The fourth dimension: queue order (C9, GPU -> GPU coherence audit 2026-12-06)

Identity (C0), content (C8) and life cycle answer *what* an object holds; none answered *when* in
the queue a read or a write executes. The independent GPU -> GPU audit (gpu-coherence-audit.md,
FAIL) found the in-place paths coherent by construction (buffers, views, by-address accesses,
vertex/index data, read-backs: kept as they are) and every gap at an object that stands between a
GPU write and a GPU read: derived copies, descriptors, clamped indirect records, RT structures.

| Dimension | Question | Authority |
|---|---|---|
| Order | where does this access execute relative to the writes it depends on | vkback's queue-order module (C9): queue position `q` for every access, the title's and the renderer's own; per-batch read and write sets |

Rules that follow:
* A derived read is placed at its consumer, not ahead of the batch (setup) or the epoch (clamp
  prologue), unless the writer sets prove nothing in between writes its source.
* One authority per byte at each queue position: a GPU-written image is the authority of its bytes;
  every other identity of those bytes reads it (a view, or a copy made from it) or is a rule-32
  error; a copy ahead of its title memory is never refilled from title memory.
* Writers are known from the translator's store reflection, not from hooks that some access paths
  (computed heap indices) never fire.
* Dependencies end when they hold, never at a frame boundary by default.
* RT structures are identified by their pages, not by a virtual address.
* The descriptor read semantics (per submission vs per op) follow the console, established first.

## 11. Long-term shape (lead, 2026-12-06; direction, not implemented)

* **Components.** XUMA Runtime (execution, translation, rendering; runs on its own), XUMA Launcher
  (library of titles, per-title configuration, launch; no rendering logic), XUMA Tools
  (diagnostics, benchmarks, shader caches and pipeline warm-up). The runtime takes one structured,
  documented, validated configuration per title (console profile, resolutions, RT mode, fps limit,
  graphics settings, memory budgets, cache policy, STRICT and diagnostics), replacing environment
  variables; the launcher and the tools write and read it, never the runtime's internals.
* **RT modes.** OFF (the title's own non-RT path, where the title allows it), SOFTWARE (the title's
  traversal, maintained), HARDWARE (Vulkan acceleration, the reference), AUTO (chosen from the
  hardware and the title, stated). Each mode is a full path under C0-C9: no silent fallback, no
  contract waived; a mode the title or the hardware cannot do is refused aloud.
* **Today's constraint.** Settings get one reader and one name; whatever changes translation is in
  the translation key; diagnostics stay outside the rendering path. The current target remains
  native 1440p, Series X profile, hardware RT, STRICT Native Only.

## 12. The renderer exploits the unified memory (closure E3, lead 2026-12-06)

umem gives one physical identity per page, placement by use and coherence (C0-C9); the renderer must
use it, not keep a second memory beside it. Rules:
* A resource uses the title's pages directly (a buffer, a by-address access, an image in place)
  wherever Vulkan can read the console's layout there.
* A derived representation exists only where a layout conversion is truly needed (a tiling or
  format Vulkan cannot sample in place); it is one representation, coherent through C8/C9, with
  its lifetime and residence controlled by the budget, and it is counted by category.
* Placement follows real use (umem homes): pages the GPU reads live where it reads them, without
  needless migrations or ping-pong.
* The memory budget is respected in gameplay by this, not by a larger limit, lower fidelity or more
  eviction. Measured by the census of in-place vs derived bytes per category (closure E3-2).

## 13. Logically unified, physically placed (lead, 2026-12-09)

### 13.1 Why a new model

* **The title sees one memory.** One address space, one identity per physical page, aliases,
  generations: kept whole. That is the console's semantics, and fidelity rests on it.
* **The host has several memories.** A discrete GPU reads its VRAM up to 45 times faster than RAM
  over PCIe for dependent reads (`vk-pcie`). An integrated GPU (UMA) has one memory. With ReBAR,
  the CPU can write VRAM.
* **The measured gap** (`runs/2026-12-08-common.md`, larp5 and vk279). At the boat our compute
  dispatches take about 33 ms a frame against under 2 ms for larp-amd. They read title memory that
  lives in RAM.
* **What did not work, and why.**
  * Pass A v1 (homes by migration, closed): synchronisation and CPU faults cost more than the
    PCIe time saved.
  * Pass A card copies, first slice (vk290, vk291): copies bound into the title window were
    correct, but each rebind drained the queue, and the title's remaps destroyed the copies.
  * Both moved memory without a model of who reads and writes what, where and when.
* **larp's way** (copies at their own address, written into the views it builds) works for its
  case. It is an inspiration, not the target. It keeps coherence by comparing and merging after
  the fact, and it misses writes outside declared views. Our ledger can do better: know the
  writers before the reads, and keep every derived representation coherent by construction.

### 13.2 The model: one logical memory, several physical representations

* **The ledger stays the only authority.** For every physical page it holds:
  * identity, owner, views (aliases), generation, leases;
  * from now on, its **representations**: where its bytes exist on the host;
  * its **authority**: which representation holds the current bytes at a given queue position.

  No second table of page facts: a representation is a ledger-derived object (the derived
  registry), with a generation of its own.
* **Representations** (per physical page or run of pages):

  | Representation | Memory | Who reaches it | Role |
  |---|---|---|---|
  | **Home** | where the window binds the page (RAM imported in place today) | every access path: CPU views, by-address GPU accesses, descriptors | the default authority |
  | **Replica** | VRAM at an address of its own | the GPU accesses that resolve to it (descriptors, selected by-address sites) | a read cache of the home, valid for one content generation |
  | **Derived form** | VRAM | the consumers of a conversion (detiled textures, RT structures) | as today (C8/C9) |

  A page has one authority. Replicas never hold bytes the authority does not.
* **Resolution: from title address to device address, as early as possible, cached.**
  * Every GPU access the renderer builds (buffer descriptors, root views, vertex and index
    bindings, copy sources, indirect records) asks one **resolver** for `[addr, addr + len)`
    and gets the device address of the best valid representation, plus a **resolution token**
    (the ledger generations it depends on).
  * The resolution is kept where it is used: the slot store, pass B v2's per-entry rows, the bind
    caches. A cached descriptor is valid while its token is; a generation change re-resolves the
    descriptors that hold it, in queue order (C9.4 slot scopes), before the next op reads them.
  * Each access is resolved once, when it is built, never per shader read.
* **Direct hardware addressing stays the default.** Shaders reach title memory through the window
  at `BIAS + t` (section 1). By-address accesses keep that path unless a site is selected (13.4).

### 13.3 Coherence by construction

Every writer of a page is known before the reads it affects, and turns into a ledger generation
change at its queue position:

| Writer | Known by | Effect |
|---|---|---|
| CPU (title threads, HLE) | the guards' `WRITTEN` and exact reports (C8) | the replica is refreshed in the setup of the next submission, before its ops; descriptors keep their token (same representation, new content) |
| GPU through declared views (UAV descriptors, root UAVs, copy and RT-build destinations) | the resolver: a write is resolved against the authority | a replicated page under a declared writer is not replicated (`sync/reach.rs` already bounds which records a writer reaches); a writer that appears later demotes the replica, descriptors re-resolved before the writing op |
| GPU stores by computed address | the translator's store reflection (C9.5: `GLOBAL`) | programs with by-address stores mark the pages they store to (a GPU page bitmap, `atomicOr` once per wave and page, as the page-usage diagnostics do); a refresh pass at the next barrier point copies the marked replicated pages from the home, in queue order, before any later read |

STRICT keeps its VRAM/RAM samples, but as a proof of the construction, not as its mechanism.

### 13.4 Selective indirection for dynamic accesses

* A table of pages on the card (title page -> replica address or the window) is consulted only
  by **selected sites**. These are by-address loads in programs that measurement shows are bound by
  PCIe latency (gpuprof per program, plus the translator's count of dependent by-address loads).
  * The translator emits the lookup at those sites only: a cached VRAM read before the access.
  * Every other site keeps `BIAS + t`.
* Stores by address always go to the home (the window), so the selection never splits an
  authority; the page marks of 13.3 keep the replicas right.

### 13.5 Placement and residence policy

* **Inputs** (all from the ledger and the renderer, generic):
  * the page's write regime (CPU-written rate, GPU writers by kind);
  * its read heat by path (`usage.rs`: descriptor reads, by-address sites);
  * the stability of its mapping (remaps);
  * the budget.
* **Decisions:**
  * **Replicate**: GPU-hot, GPU-read-mostly pages. The copy follows the physical page (ledger
    number), so remaps of other addresses leave it alone, and all aliases share it.
  * **Move the home** (rebind the window): only long-lived, GPU-dominant runs with stable
    mappings, batched once a present with hysteresis. Never a reactive ping-pong.
  * **Stay** otherwise.
* **Residence.** Replicas are a budget class (priority below targets) and the first to go under
  pressure: dropping one costs a re-resolution, never correctness.
* **Device topology.** The policy reads the memory heaps once at start:
  * **discrete GPU**: replicas and selective indirection on; home moves possible;
  * **UMA**: one memory, so no replicas and no indirection; the resolver returns the home, at no
    cost;
  * **ReBAR**: our own writes (DirectStorage, uploads) can land in VRAM directly.

  No mechanism of one topology is imposed on another.

### 13.6 Improving our own system first

What we own and larp has no equivalent for, to exploit before copying anything:
* **Physical identity and aliases.** One replica per physical page serves every alias, and a
  remap moves the address, not the copy.
* **Generations and the derived registry.** Validity is a token comparison, not a compare-and-merge
  after the fact.
* **The translator's store reflection.** It knows before recording which programs may write
  what (`sync/reach.rs` already uses it for clamp prologues: GPU -4 ms).
* **One resolver for descriptors.** It is shared with pass B v2's per-entry rows: per-entry
  translation plus address resolution, cached together.

### 13.7 What is kept, changed and retired

* **Kept:** the window and direct addressing, the ledger and its transactions, generations and
  leases, the derived registry, the guards, C0-C9.
* **Changed:**
  * the card-copy code (`umem/cardcopy.rs`, `vkback/derived/card.rs`) becomes the replica
    store, resolved through descriptors (branch `xuma/cardcopy2`, in progress);
  * the window-rebinding path stays only for home moves.
* **Retired:** copies bound into the window as the main mechanism (vk290/vk291 showed why); any
  coherence that relies on STRICT detection alone.
