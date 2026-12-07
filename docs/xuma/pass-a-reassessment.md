# Pass A reassessed: placement, in-place resources and the E3 capacity deficit (audit, 2026-12-06)

Independent audit and study for closure item E3-1 (closure.md "Group E3"). Audit only: no runtime
change, no build, no test, no GPU work, no game run was made for it. Everything below comes from
reading the code, the docs and the logs of runs that already exist.

Short answer:

* The VRAM deficit of the boat scene is **not** 10 GB of texture copies. The account named
  "texture copies" is the image arena as a whole. At the overruns of vk203 it held 2.0 GB of copies
  of title textures, 4.0 GB of GPU-written images, about 1.7 GB of ray-tracing heap blocks and
  **2.7 GB of free bytes in fragments**. Beside it, 1.6 GB of staging, tables and upload rings sit
  in VRAM. Sections 6 and 7.
* In-place images over the title's pages are possible on Vulkan for Windows only for **linear**
  layouts. The path exists, is on, and covers about 16 MB. Swizzled layouts (the bulk of the
  streamed textures) and the XOR layouts of render targets need a conversion: Vulkan on Windows
  gives no control over an image's tiling layout. Section 5.
* The deficit can be removed structurally with what exists: about 4 GB of VRAM is waste
  (fragments, transients and tables placed in VRAM), not working set. Section 7.
* Moving title pages to VRAM (pass A's homes) adds pressure on the scarce resource and removes
  none of the above. The placement that follows from the measurements is: title pages in RAM,
  derived and GPU-written images in VRAM, staging in RAM, no migration. Section 8.

This contradicts the hypothesis written in closure.md E3 ("textures in place on VRAM-homed title
pages where the layout allows") on one point: the layout allows it for almost nothing. It keeps
the directive (one identity per page, fewest representations, budget respected in gameplay
without a larger limit, lower fidelity, hidden overruns or more eviction).

## 1. Method

* Read: `CLAUDE.md`, `AGENTS.md`, `PLAN.md` (A, C, M0-M5), `ARCHITECTURE.md` 2-4 and 8-12,
  `CONTRACTS.md` C0-C9, `closure.md`, `STATE.md`, `pass-a.md`, `memory-tests.md`,
  `docs/victory/pc-memory/` (migration-net.md, p8-residency.md).
* Code read: `greenfield/umem/src` (homes.rs, devheap.rs, ledger.rs, inflight.rs, lib.rs
  `memory_of`, budget.rs accounts), `greenfield/vkback/src` (imgmake.rs, arena.rs, residency.rs,
  srclife.rs `texture_place`, fill.rs, dev.rs buffers, twin.rs, exact.rs, texback.rs, hwrt.rs
  `hwrt_provision`, tmem.rs), `crates/boxon-hle/src/modules/vk_hle` (viewspace.rs, the callers of
  `home_write_*`), `greenfield/frame/src/texture.rs`.
* Logs: the periodic `memory:`, `budget:`, `budget reclaim:`, `textures watched`, `umem homes`,
  `umem pool pages by view space` lines and the rule-32 lines of vk198 to vk204 (`err.log`).
* Not done, by the rules of this audit: no test or tool was run on the GPU, so every statement
  about the driver is either a fact the code already checks at run time or is listed in section
  11 with the test that would settle it.

## 2. Census from the run logs

All figures in MB, from the last periodic block of each run. Hardware RT on in all of them.

### 2.1 What the VRAM heap holds (vk203, last block, the run with 24 overruns)

Heap 1 (VRAM): 12,984 booked, limit 13,080, device usage 14,427 of a device budget of 14,523.
The booked accounts add up exactly to the heap's figure.

| Part | MB | What it is | Source |
|---|---|---|---|
| Arena blocks | 10,496 | 41 blocks of 256 | `memory:` "arena blocks 41" |
| of which GPU-written images | 4,002 | 1,189 render targets, depth, unordered-access textures | `memory:` |
| of which copies of title textures | 2,052 | 12,511 images | `memory:` |
| of which free | 2,746 | in 40 of 41 blocks, largest range 121 | `memory:`, `budget:` |
| of which the rest | ~1,696 | RT heap blocks placed as arena pieces since E2 (store 1,536 MiB, scratch), plus the error of the images' approximate sizes | by difference |
| Images with memory of their own | 611 | 632 allocations: depth twins (316) and others | account 11,107 less the blocks |
| Upload | 1,101 | 95 objects: fill ring 256, upload ring 128, run ring 64, detile tables kept for the session | `budget:`, fill.rs |
| Exact copies | 256 | one buffer; 7.5 MB of it in use (3,752 copies) | `budget:`, `memory:` |
| Staging | 220 | 103 objects | `budget:` |
| RT scratch, RT structures (own) | 192 | objects outside the arena | `budget:` |
| Present, zeros, small ones | 108 | | `budget:` |

Heap 0 (system RAM, shown as GTT): 12,278. The title's memory is all there: pool pages 7,168,
chunks "GTT" 2,405, chunks "VRAM" 2,294 (11,868 of the console's 13,824), plus descriptors 408.
The account named "chunks VRAM" is the title's allocation class, not where the bytes are: the
three title accounts add up to heap 0's figure. `umem homes: off`: 0 MB of VRAM homes.

The device reports 1,443 MB in use on heap 1 beyond what the books hold. Whether that is this
process (swapchain, driver objects) or other programs was not established (section 11, U8).

### 2.2 The same split across runs

| Run | Blocks | GPU-written | Texture copies | Free in blocks (largest range) | Upload | Overruns |
|---|---|---|---|---|---|---|
| vk198 (ended early) | 24 | 3,996 | 1,591 | 264 (256) | 891 | 0 |
| vk199 | 36 | 4,010 | 2,814 | 2,138 (24) | 1,085 | 4 |
| vk200 | 36 | 4,002 | 2,863 | 2,097 (113) | 992 | 5 |
| vk201 | 36 | 4,010 | 2,827 | 2,127 (96) | 1,124 | 8 |
| vk202 | 42 | 4,010 | 2,621 | 2,403 (128) | 1,089 | 3 |
| vk203 | 41 | 4,002 | 2,052 | 2,746 (121) | 1,101 | 24 |
| vk204 | 42 | 4,010 | 2,645 | 2,252 (128) | 1,026 | 3 |

Over time inside one run (vk203, vk204, vk202 agree):

* The GPU-written set is made in the first seconds (1,178 images, 4,014 MB) and stays at 1,178 to
  1,190 images for the whole run.
* Texture copies grow to a peak of 3.43 to 3.45 GB (about 33,500 images) before the reclaimer
  starts, then stay between 2.0 and 3.1 GB.
* Free bytes inside blocks are 0.2 to 0.7 GB until the evictions start, then rise to 2.3 to
  2.7 GB while the number of blocks rises from 37 to 42. Evicted bytes do not come back as usable
  room.

### 2.3 Other counts (vk203)

* Console tiling of the textures made in the run: linear 23,967 (9,240 bound in place), swizzled
  91,539, XOR 426 (258 filled from title memory). Bytes per tiling are not in the logs.
* Images in place now: at most 8,956 images of about 16 MB together (`memory:` "images own
  memory": images outside the arena, which are the in-place ones and those with memory of their
  own; in-place images average under 2 KB).
* Reclaimer: at the limit 64 times, 21 found nothing to evict, 43 waits for the GPU (538 ms);
  33,872 copies evicted (3,764 MB) over the run.
* All 24 overruns are the same allocation: a new 256 MiB arena block
  (`arena.rs:329`, thread vkback-live) with 2.7 GB free inside the blocks.
* Hardware RT: store 1,536 MiB held, 1,344 in use, compaction saved 1,377 MiB. The title's own
  builder still runs (209,426 dispatches): its structures stay in title memory as well.
* Pool pages by view space, shown now, of the 6,272 MB allocation: only the cached GPU space
  4,113; CPU + cached GPU 568; GPU-only + cached GPU 867; all three 686. No page is shown in the
  GPU-only space alone.

## 3. Mechanism map

| Mechanism | Code | What it does today | On | Guarantee |
|---|---|---|---|---|
| Title memory in RAM, imported | umem `os_win.rs`, chunks | Every title page is a page of a section, imported into Vulkan as host memory; the GPU reads it over PCIe | yes | One physical page per title page (T1 passed) |
| Title window | umem `binds.rs` | Sparse binds of the chunks' memory at `bias + address`; the bind sender meets each batch's dependencies on the CPU, because the driver applies binds ahead of their wait semaphores (T2) | yes | Rebind order (T2 passed with the CPU waits) |
| Page ledger | umem `ledger.rs` | Owner, backing (`Pool`, `Section`, `Chunk`), views, generation, transitions | yes | C0, with the states closure.md lists |
| VRAM homes | umem `homes.rs`, `devheap.rs` | A pool page moves to a 64 KiB page of device-local BAR memory; CPU views parked; a CPU fault brings it back and pins it; a policy thread watches candidates by taking access away for 1.5 s | **off** (`UMEM_HOMES`) | None today: see section 4 |
| Hot-set PoC, use diagnostics | homes.rs `hot_candidates`, vkback `usage.rs`, `cpuprobe.rs`, `viewspace.rs` | Measure what the GPU and the CPU touch; the PoC moves the GPU's steady read set | off (switches) | Diagnostics |
| HLE writes by home | `files.rs`, `dstorage.rs`, `xmem.rs` (`home_write_*`, `touch_for_kernel`) | Writers ask whether a page's home is VRAM and write through the BAR | dormant (`homes_any_moved` is false) | None today |
| In-place linear images | vkback `imgmake.rs` `make_linear_in_place` | A linear-tiling image bound over the title's own memory: no fill, no copy | yes (`VKB_LINEAR_INPLACE` default on) | C1 by construction; dropped at the position where its pages change (derived registry); tests `t5_*` |
| In-place pins | umem `memory_in_place` | Pages under an in-place image are pinned in RAM | yes | Pins are never released when the image goes (1,194 pinned in vk203); harmless while homes are off |
| Texture copies and fills | vkback `fill.rs`, `fillgpu.rs`, `texwatch.rs`, `refresh.rs`, `placed.rs` | An optimal-tiling image in the arena; a compute pass reads the tiled bytes through the title window into a linear staging piece, then a buffer-to-image copy | yes | C8 content versions, C9 placement at the consumer where closure.md says done |
| GPU-written images | vkback `imgmake.rs`, `texback.rs`, `twin.rs` | The image is the authority of its bytes; written back to title memory for the kinds the CPU reads; colour twins for depth planes written through unordered access | yes | C9.3 loud for the certain cases (B1, B2 partly open) |
| Arena | vkback `arena.rs` | 256 MiB device-local blocks, first fit by address, one free list per block, pieces up to 64 MiB; larger images get memory of their own; RT heap blocks are 64 MiB pieces (E2) | yes | E2 test |
| Residency | vkback `residency.rs`, `srclife.rs` | Evicts copies no slot shows, least recently used, whole blocks first; at the limit waits for the GPU; nothing evictable means an overrun said aloud | yes | E1 partial (closure.md) |
| Spill to system memory | `srclife.rs` `texture_place` | A copy may be made in host memory when VRAM has no room | yes, never taken (0 in every run) | None used |
| Exact copies | vkback `exact.rs` | A copy of the bytes of a buffer view that does not start on 4 bytes | yes | C9: closure C4 partly open |
| Budget books | umem `budget.rs` | Every device allocation booked by account and heap; limits; overruns rule-32 | yes | E1 partial |

## 4. The regressions of vk64 to vk90, examined again

Source: pass-a.md (the run notes of that night), STATE.md "pass A status".

| Run | What failed | Cause | Today |
|---|---|---|---|
| vk64 | Rule-32 stop: a parked view could not be mapped again (error 487) | Parking by placeholder inside the HLE's own pool window | Fixed then (parking by protection there). Not related to C0-C9 |
| vk65-vk76 | Lost guard pages, wrong protections, faults not found | The watch takes access away from views other mechanisms also protect (stack guards, the write guards' read-only views) | **Worse now**: C8 relies on write guards over every page a derived object is made from. The watch skips read-only views, so most texture source pages would never be candidates, and a page that comes back from VRAM is not guarded again by homes.rs. Two owners of one view's protection: a contract conflict (C8.2), not covered |
| vk67-vk72 | Loading stalled with every CPU-viewed page eligible | Never found; worked around by eligibility (GPU spaces only) | **Still open.** Nothing in C0-C9 explains it. The known mechanism of that family: a kernel call on a parked page fails without a fault |
| vk77 | 47.8k of 104.7k moved pages came back, 372 s waited | DirectStorage writes into recycled streaming pages | The BAR write path exists; it is not in the ledger and takes no lease. Covered only when DS-2 (destination leases) is done and a migration is a ledger transaction |
| vk78-vk82 | Races between an HLE write and a pending inbound copy; early idle runs | Ad hoc order between copies and writes; idle runs unexplained | The race class is what leases prevent (not implemented for homes). The idle runs are **still unexplained** |
| vk83 | Net loss: 2,079 faults at about 230 ms, 482 s waited | A fault waits for all submitted GPU work; most faults were the title's asynchronous file reads into resource pages | The global wait is still in the code (`migrate_to_ram`). In-flight tracking (always on now) could make it per page **only for accesses the renderer sets up**: by-address accesses, about 90 % of the GPU's read set, are declared not seen by it (`inflight.rs`). Overlapped kernel reads still have no completion report (C8 gap). Partly covered |
| vk85, vk89 | Not a regression: the measure | The GPU reads 45 to 153 MiB of title memory per frame, 90 % by computed addresses | Still the ceiling of what moving title pages can give |
| vk90 | Fidelity regression (low LOD, late scenes) with only the hot set moved | "Read by the GPU every frame" is not "used by the GPU only": the hot set is shared streaming state; 49 % was not pool memory | The pool-only scope can go (the ledger knows chunk pages). The cause itself is a property of the title's data, unchanged by C0-C9 |

Later facts that bear on placement:

* T2 (memory-tests.md): this driver applies sparse binds ahead of their wait semaphores, so every
  rebind batch needs a CPU-side wait for the work it depends on. A migration is never cheap here.
* The view-space census (2.3): no pool page is shown in the GPU-only space alone, so the console
  attributes name no GPU-only category to place from.

Conclusion: of the causes, one is fixed, two are still unexplained, and the others are either
intrinsic to the title's use of its memory or covered only once homes are rebuilt as ledger
transactions with leases. The guarantees of C0-C9 do not make the old mechanism safe as it is.

## 5. Compatibility of each mechanism with C0-C9

"Implemented" and "open" follow closure.md's states.

| Mechanism | C0 identity | C8 content | C9 order | Verdict on compatibility |
|---|---|---|---|---|
| Title window, by-address, buffers | implemented | not needed (no copy) | sound (audit) | Compatible |
| In-place linear images | implemented: registered as `InPlaceImage`, dropped at the transition's position, `pending_over` declines a bind over pages that change later | not needed | sound; B2 (a view of another description over a GPU-written image) open | Compatible |
| Texture copies | implemented | implemented; gaps listed in C8 (shader stores through unordered buffer views, guard granularity, overlapped reads) | C5 fill at its consumer open; C2 store destinations coarse | Compatible, with the open items of groups B and C |
| GPU-written images, write-back, twins | implemented | C8.7 implemented, loud | B1 loud, carry-over open; B2 partial; C4 twins and write-back kinds open | Compatible, open items listed |
| Exact copies | n/a | by registry | C4 partly done | Compatible, open items listed |
| Arena, residency | n/a | eviction keeps the logical identity (C4 addition) | lifetimes by serial | Compatible; E1 partial |
| **VRAM homes** | **Not compatible.** The home of a page is `State::moved`, a table outside the ledger; `Backing` has no device variant; a migration is not a transition, has no stream position and bumps no generation | **Not compatible.** A page back from VRAM is not guarded again; BAR writes rely on their callers' reports | **Not compatible.** Copies and rebinds are ordered by umem's bind order alone; the migration is not in the in-flight tracking and takes no lease | Predates C0-C9 entirely: no reference to the ledger, the registry or the in-flight tracking in homes.rs or devheap.rs |
| HLE writes by home | not in the ledger | reported by the callers | no lease (DS-2 open) | Dormant code on three production write paths |
| Homes' own budget | n/a | n/a | n/a | A second budget rule (driver budget less 3 GiB of headroom) beside the books: against E1 |

## 6. In-place textures on the RX 7800 XT with the Windows driver

What Vulkan needs to bind an image over the title's bytes: a layout the application knows. On
Windows there is one such layout, `VK_IMAGE_TILING_LINEAR`. `VK_EXT_image_drm_format_modifier`,
which on Linux names the vendor's tiling modes, is not offered by the Windows driver. The layout
of an optimal-tiling image is opaque by specification.

| Console layout | In place? | Evidence | What is left to establish |
|---|---|---|---|
| Linear, 2D, one level, one layer, not block compressed, sampled or unordered access | **Yes, done.** | `make_linear_in_place`: the driver's row pitch equals the console's (256-byte rows) for 9,240 textures; 12 misfits; test `t5_gate_an_image_in_place_is_the_title_page` | Nothing |
| Linear with a mip chain or array layers | **Yes (S1, 2026-12-07)** | `vk-linprobe`: the driver allows 15 levels and 8192 layers with LINEAR tiling; every level's and layer's offset and row pitch equal the console's (addrlib linear on both: smallest level first) | The gate (S5) |
| Linear, block compressed | **No (S1)** | BC1-BC7 with LINEAR tiling are transfer-only on this driver (not sampled) | Nothing |
| Linear 3D, 1D | **Yes for 3D (S1)** | 3D with and without levels: offsets, row and depth pitches equal the console's | 1D: not probed (none in the census expected) |
| Linear render target | **Yes (S1)** | `COLOR_ATTACHMENT` and blending in the linear features of every uncompressed format probed | The gate (S5), with B2 (GPU writes by footprint) |
| Linear whose pages are not contiguous in one chunk | No with a plain bind | `memory_in_place` gives one run of one chunk | Sparse binding of a linear image: test T-A; 12 cases in vk203, low value |
| Swizzled without XOR (the streamed textures: 91,539 made) | **No** | The image's layout cannot be chosen or known. Only an undocumented coincidence of the driver's optimal layout with the console's mode would allow it | Test T-B, expected negative; not a foundation even if it passed |
| XOR modes (render targets, depth) | **No** | Depend on the console GPU's pipe configuration (`Tiling::Xor`: "not addressable"); the image is the authority (C9.3) | Nothing |
| Multisampled, depth | No | No linear form in Vulkan | Nothing |
| Any layout through a texel buffer view over the title window | No, as a general path | A buffer view has no filtering, no levels, no 2D addressing: every sample would become address arithmetic and decoding in the translated shader | Nothing; possible only for unfiltered loads of uncompressed data, a translator change of low value |

Verdict: **in place is feasible for linear layouts only.** It already works for the simplest
shape. Generalising it (E3-4) can only reach the other linear shapes, after test T-A. The linear
share in bytes is not known (the run logs count images by tiling, not bytes); the in-place set
weighs 16 MB today, so the gain on a deficit counted in gigabytes is small unless the census
shows large linear textures behind the refused gates. Swizzled and XOR layouts keep one derived
representation.

Note on where in-place images live: their pages are title pages, in RAM, sampled over PCIe. That
is the right home for them (the CPU reads and writes them, section 8).

## 7. Duplications: avoidable, imposed, and waste

| Category | Bytes (vk203 / range) | Representations | Class | Reason |
|---|---|---|---|---|
| Buffers, by-address accesses, vertex and index data | all of the GPU's direct reads | 1 (the page) | None | In place through the title window |
| In-place linear images | ~16 MB | 1 (the page) | None | |
| Copies of swizzled textures | 2.0 to 3.45 GB in VRAM | 2: tiled bytes in RAM, image in VRAM | **Imposed** | No control of image layout on Windows. One representation in VRAM; the source costs RAM only |
| Copies of linear textures behind the gates | unknown part of the line above (14,700 of 24,000 linear textures were not in place) | 2 | **Avoidable in part** | Gates written without asking the driver (inherited); T-A decides |
| GPU-written images | 4.0 GB in VRAM | 1 live; their title pages in RAM hold nothing the GPU uses | **Imposed** for XOR layouts | Possible avoidable part: several descriptions over the same pages each holding an image, and images made at creation and never used. Not measured (U3) |
| Depth twins | within 611 MB | 2 in VRAM | **Imposed** (no storage depth images), only for planes written through unordered access | |
| RT structures | ~1.5 GB in VRAM | 2: the title's own structures in RAM, host structures in VRAM | **Imposed** by hardware RT; the RAM half ends when the hybrid builder ends (pass E) | |
| Linear staging, upload and run rings, detile tables | 1,101 MB in VRAM | a transient third representation, and tables | **Avoidable** | Placed in VRAM by inheritance; written by the CPU or read once |
| Exact-copy buffer | 256 MB in VRAM for 7.5 MB of copies | 2 | **Avoidable** | Fixed size; the copies themselves come from the translator's dword loads (pass B) |
| Staging | 220 MB in VRAM | transient | **Avoidable** in VRAM | |
| Free fragments in arena blocks | 2.1 to 2.7 GB in VRAM | none | **Waste** | First fit by address mixes 4 GB of permanent targets, short-lived copies of every size and 64 MiB RT blocks |

Totals in VRAM at the limit (vk203): imposed about 8.2 GB (targets 4.0, copies 2.05, RT 1.7, twins
and own 0.6 at most); avoidable or waste about 4.3 GB (fragments 2.75, upload 1.1, exact 0.25,
staging 0.22).

## 8. How E3 is removed structurally

### 8.1 Why the overruns happen

Established from code and logs:

1. Every overrun is a new 256 MiB block asked while 2.1 to 2.7 GB is free inside blocks.
2. `keep_reserve` (residency.rs) and `texture_place` (srclife.rs) count the **sum** of the free
   bytes inside blocks as room. Fragments of a few MB each satisfy the reserve, so nothing is
   evicted ahead and no spill is chosen.
3. An allocation that needs one contiguous range finds none: an RT heap block is a 64 MiB piece,
   an image may be up to 64 MiB, and the largest free range was 24 to 128 MB. `Arena::alloc`
   answers `Full`, the reclaimer finds only copies that slots show, the block is made past the
   limit.

Not established: which request it was each time (the rule-32 line names the block, not the
requester): U1.

### 8.2 The working set fits

Unconstrained peak of the boat scene, from the logs: targets 4.0 + copies 3.45 + RT 1.5 + twins
and own 0.6 = 9.55 GB of images and structures. With rings and small buffers that must stay in
VRAM (0.3 GB) and an allocator slack of 5 %, about 10.4 GB against a limit of 13.1 GB. This is an
estimate from the logs, to be confirmed by the census of S0 and a run. It needs no eviction at
the limit at all.

### 8.3 The resolution, by size of its effect

| # | Change | Recovers | Kind |
|---|---|---|---|
| R1 | Census: split the "texture copies" account into targets, copies by tiling and by refused gate, twins, RT pieces, free fragments; in-place bytes; rename "chunks VRAM". E3-2 | measure | counting only |
| R2 | Arena by lifetime and size class: permanent targets, RT heap blocks and texture copies in blocks of their own class; copies by size class, so the hole an evicted copy leaves serves the next copy of its class and emptied blocks go back whole. The reserve and `texture_place` reason on the largest free range of the class asked for, never on summed fragments | 2.1 to 2.7 GB | allocator; the Victory P8 decision "allocation by affinity and by lifetime comes first" (p8-residency.md) |
| R3 | Staging, upload ring, run ring and detile tables in host memory (the CPU writes them, the GPU reads them once); the fill ring sized by the fills in flight; the exact-copy buffer grown by need | 1.2 to 1.5 GB | placement by use of the renderer's own memory |
| R4 | GPU-written images follow the identity of their pages: one piece of memory per title page range, shared by the descriptions placed over it (C9.3: one authority per byte), and made at first use rather than at the creation event | unknown until R1 (U3) | identity; needs closure B2's footprint |
| R5 | In-place linear images generalised to the shapes T-A allows (E3-4) | the linear share, unknown, probably small | in place |
| R6 | Depth twins only for planes an unordered view really writes (check against `ever`) | part of 0.6 GB | derived only where needed |
| R7 | End of the hybrid builder (pass E) | RAM, not VRAM | pass E |

None of these is a larger limit, a fidelity change, a hidden overrun or more eviction: R2 and R3
make evictions rarer (the 43 waits for the GPU at the limit go with them). E3-6 ("derived bytes =
conversion-only") is met when the census shows derived bytes equal to swizzled copies, XOR
targets, twins and RT structures, with the fragments and the VRAM transients gone.

## 9. Placement and migration policy by real use

Facts it rests on: the GPU reads 45 to 153 MiB of title memory per frame directly, most of it
shared with the CPU (vk89, vk90); the CPU, the kernel and DirectStorage write title pages all the
time; textures and targets, the bulk of what the GPU samples, are images in VRAM already; VRAM is
the resource that is short and RAM is not (36 GB free on heap 0); a migration needs CPU-side
waits on this driver (T2).

1. **Title pages: home RAM, from the first map to the last.** No migration, no parked view, no
   fault path, no watch window. No ping-pong and no global wait by construction. Aliases keep
   binding the same memory.
2. **Derived images** (copies of swizzled textures): VRAM. Residence under the budget: only
   copies no slot shows go, ahead of the limit, by class.
3. **GPU-written images**: VRAM, never evicted, made at first use, one piece per page range.
4. **In-place linear images**: on their title pages, in RAM.
5. **Staging, uploads, tables**: host memory. **RT structures**: VRAM.
6. **Counters** (E3-5): migrations per page (0), in-place bytes, derived bytes by reason,
   fragments by class, evictions ahead of and at the limit.
7. **Reopening VRAM homes for title pages**: only in pass H, only if the H profile shows GPU time
   bound by reads of title memory over PCIe, and then as a ledger backing with transitions,
   leases (DS-2) and a one-way move for ranges with proven GPU-only use. Not on the E3 path: it
   would add to the VRAM load it is meant to relieve.

Rule 1 replaces the fault migration of ARCHITECTURE.md section 3 and should be written there if
the lead adopts it.

## 10. Verdicts

| Mechanism | Verdict | Reason |
|---|---|---|
| Title memory imported in RAM, title window, bind sender | Keep | Sound; gates T1 and T2 passed |
| Page ledger, derived registry, in-flight tracking | Keep | The authority everything below uses |
| VRAM homes: migration, watch windows, fault handler (`homes.rs`) | **Delete** | Off, not compatible with C0, C8, C9 or E1 (section 5), two unexplained failures, adds VRAM load. If pass H reopens it: rewrite as ledger transactions |
| Device heap for homes (`devheap.rs`) | Delete with it | 131 lines, trivial to write again as a ledger backing |
| HLE writes by home, kernel touch (`home_write_*`, `touch_for_kernel`) | Delete with it | Dormant branches on three production write paths |
| Hot-set PoC (`UMEM_HOMES_POC`, `set_hot_pages`) | Delete | Negative result recorded (vk90) |
| Use diagnostics (`VKB_USAGE`, `BOXON_PAGE_USAGE`, `cpuprobe.rs`, `viewspace.rs`) | Keep | The measures pass H needs; outside production paths |
| In-place linear images | Keep, adapt | Generalise the gates from the driver's answers (T-A); count bytes |
| In-place pins | Delete with homes (else adapt) | Never released; meaningless without migration |
| Texture copies, GPU fill, watch, refresh | Keep, adapt | Conversion-only representation; staging and tables out of VRAM (R3) |
| Placed textures (supersede, images from a level above 0) | Keep | 15,199 replacements a run feed the fragmentation: R2 absorbs it |
| GPU-written images | Adapt | Identity by pages, made at first use (R4) |
| Depth twins | Keep, adapt | Imposed by Vulkan; only where written (R6) |
| Write-back (`texback.rs`) | Keep | The console's semantics for CPU reads; kinds table already an open item (C4) |
| Exact copies | Adapt now, rewrite later | Buffer sized by need now; the copies end with byte-address loads in the translator (pass B) |
| Arena | **Adapt** | Classes by lifetime and size (R2) |
| Residency, reclaimer | **Adapt** | Reserve by largest range per class; fewer waits at the limit |
| Spill of copies to system memory (`texture_place` GTT) | Delete after R2 and R3 are validated | Never taken in any run; a second, slower home for a copy |
| Budget books | Keep, adapt | Accounts split (R1) |

## 11. Integration plan

Each step: its change, deterministic tests on production entry points, contract checks,
dependencies, run validation. Runs follow the cycle: one non-STRICT inventory run, then STRICT
with hardware RT on (the pressure comes from RT memory too).

| Step | Change | Tests | Contracts | Depends on | Run validation |
|---|---|---|---|---|---|
| S0 | R1 census and accounts; the requester and size logged on the arena's grow path (U1); `UMEM_MEMREPORT` owner split of Upload (U7) | `umem/tests/budget.rs`, `vkback/tests/budget_sites.rs`: every account on its heap, the sums equal the heaps | E1 (books) | none | Non-STRICT boat run: the E3-2 table; fills sections 2 and 7 with bytes by tiling |
| S1 | Driver probe tool (T-A, T-B), like `vk-scopetest`; results written in CONTRACTS.md C1 | the tool itself | C1 | none; an idle machine | none (no game) |
| S2 | R3: staging, rings and tables in host memory; exact buffer by need | `memory_contracts`: the fill tests (`bytes_written_exactly_after_a_fill_reach_the_copy`, `a_refused_fill_follows_the_arrival_of_its_page`, `a_copy_the_cpu_filled_is_filled_by_the_gpu_once_its_memory_is_the_gpus`) unchanged and passing; a budget test: Upload and Staging on heap 0 | C8.4 (no budget between a reported write and its fill), C9.2 unchanged | S0 | Non-STRICT: Upload off heap 1; fill latency counters (texture-latency.md) and frame time P95/P99 not worse; then STRICT |
| S3 | R2: arena classes; reserve and placement by largest range | `arena.rs` unit: interleaved lifetimes and sizes, then a 64 MiB piece is found without a new block; `memory_contracts`: `e2_rt_heaps_take_arena_room_at_the_limit_without_an_overrun` with fragmented copy blocks; new `e3_shown_copies_targets_and_rt_fit_at_the_limit_without_an_overrun`; the `p1_11_*` tests | E1, E2; C4 (retire by the timeline) | S0; E1, E2 done | Non-STRICT boat and cut scenes: overruns 0, fragments by class, evictions at the limit 0; then STRICT, several consecutive |
| S4 | R4, R6: target identity by pages, first use; twins where written | `memory_contracts`: two descriptions over one page range share one piece, a write through one makes a read through the other read the authority or rule-32; an unused target holds no memory; a remap drops the piece at its position | C9.3, C1, C5 | closure B2 (title-memory footprint of images), B1; S0's figures to decide whether it is worth it | Non-STRICT: GPU-written bytes against the union of their page ranges; fidelity sheet; then STRICT |
| S5 | R5: in-place linear images for the shapes S1 allows | `memory_contracts` `t5_*` per shape (levels, layers, block compressed, 3D, linear target): in place, the CPU's write is the GPU's read, dropped at a remap's position | C1, C8 (nothing to fill), C9 (B2 for targets) | S1; B2 for targets | Non-STRICT: in-place bytes up, copies down by the same bytes; then STRICT |
| S6 | Delete homes, devheap, HLE home branches, PoC, pins, GTT spill; ARCHITECTURE.md section 3 states the policy of section 9 | `boxon-hle/tests/xmem_pool.rs` and `xmem_pool_pressure.rs` pass with the branches gone; `umem/tests/contracts.rs` | C0 (no page fact outside the ledger) | the lead's decision on section 9; S3 validated before the spill goes | Non-STRICT then STRICT: unchanged counters |
| S7 | E3-7 | none new | all | S2, S3 at least; DS-0..DS-4 and groups A-D for the closure as a whole | STRICT runs, RT on, boat scene and cut scenes: 0 overruns, 0 waits at the limit, census: derived bytes are conversion-only |

Order and reasons: S0 and S1 cost nothing and decide S4 and S5. S2 and S3 remove the deficit by
themselves on the figures of section 8 and depend on nothing open. S4 and S5 are the identity
work the directive asks for; their size is unknown until S0. No step depends on an open
DirectStorage item: leases matter only to migrations, which the policy does not make.

## 12. Not established statically, and the minimal test for each

| # | Question | Minimal test |
|---|---|---|
| U1 | Which request (size, requester) meets a full arena at each overrun | A log line on the grow path of `arena_memory`; one non-STRICT run |
| U2 | Bytes of copies by console tiling and by the gate that refused in place | S0 census; one run |
| U3 | Whether GPU-written images overlap in title pages (sum against union) and how many are never used | S0 census; one run |
| U4 (T-A) | Linear tiling on this driver: features per format (sampled, storage, colour attachment, block compressed), the levels, layers and extent `vkGetPhysicalDeviceImageFormatProperties` allows, `vkGetImageSubresourceLayout` offsets and pitches against the console's linear layout (`frame::tiling`) for the shapes in the census, sparse binding of a linear image | A query-only tool: no draw, no upload; seconds on an idle machine |
| U5 (T-B) | Whether the driver's optimal layout for a sampled block-compressed texture equals a console swizzle mode | One image bound to host-visible memory, a known pattern copied in, the raw bytes read back and compared with the console equations. Expected negative; not to be built on even if positive |
| U6 (T-C) | Cost of sampling an in-place linear image from imported host memory against a VRAM copy | A micro-benchmark, only if S5 makes the in-place set large |
| U7 | What the 1.1 GB of Upload is made of (rings 448 MB by construction; the rest tables) | `UMEM_MEMREPORT` in one run |
| U8 | What holds the 1.4 GB of VRAM the device reports beyond the books | One run on a machine with nothing else on the card, the same line read |
| U9 | Why loading stalled in vk67-vk72 and idled in vk81-vk82 | Only if homes are reopened in pass H |

## 13. Refresh against the final code of C0-C9 and DS-0..DS-4 (2026-12-07, before S0)

Runtime changes since the audit's base (4b7e3f73): DS-0..DS-4 (0c27e6b3, e8fcbbff), the closure
A1/A2 tests and the depth-twin counter (e1f961b5). What they change in this report:

* **Leases exist in the ledger** (DS-2: write leases from a request's Submit to its report;
  unmapping or freeing a leased page is rule-32). Section 9's condition for any future migration
  ("ledger transactions with leases") now has its primitive; S6 still deletes the old homes, and
  dynamic placement stays a pass H capability (lead, 2026-12-07).
* **Depth twins reached only by a computed index are common** (vk206: 329 twin slots no table
  read names). R6 ("twins only for planes an unordered view really writes, check against `ever`")
  cannot rely on `ever` for those: an indexed store has no per-op hook. R6 is therefore limited to
  twins whose slots are table-read; indexed twins keep their twin until the store-destination
  refinement of C2 says which ops can write them (closure C4).
* **Overruns after the C4 fix**: vk204 3, vk205 3, vk206 7 (vk203 had 16-24 with the C4 home-copy
  regression). Section 8.1 holds: each is a new arena block asked while GBs are free in fragments;
  S2 and S3 remain the resolution.
* Nothing else in sections 2-12 is contradicted: the census figures (vk203) stand until S0
  measures them again; the verdicts and the plan S0..S7 are unchanged.
