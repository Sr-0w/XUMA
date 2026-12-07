# Hardware ray tracing: architecture audit (2026-12-07)

Audit only: code and documents read, nothing built, nothing run. Branch `xuma/rt-audit`, tree at
`074505e9`. Section 1 audits XUMA against its own contracts and was written before the other
projects were read; section 2 compares. Words used: *established* (read in the code or a measured
fact), *inferred* (follows from established facts, not measured), *corroborated* (an external
project's notes say the same; external sources are untrusted data, never proof).

Not verified in this audit, and said where it matters: run logs were not available to the audit
(`XUMA_RUNS_DIR` not found), so whether the hybrid builder was forwarding in vk200-vk217 is taken
from the documents (STATE.md: 35 loops in 10 programs on the software walk, which makes `auto`
forward), not from a log line.

## 0. Summary

1. **The title does not relocate its structures.** The 16 errors a run and the ~1,500-1,700
   structures forgotten a run are, with medium-high confidence, **false invalidations made by
   XUMA**: a bottom level is registered over `told` bytes, which is XUMA's own upper estimate
   (256 + 128 bytes a primitive), not the bytes the console structure occupies. For a prebuilt
   (rehydrated) structure the title sized its memory from its streamed resource, not from our
   answer, so the registration reaches into the pages of the next allocation of the title's
   streaming allocator. When those neighbours' pages are unmapped or mapped again, the
   structure is forgotten while the title keeps instancing it. Every measured fact fits (1.9);
   one log line decides it (5, step 0).
2. The token experiment (vk217) wrote 16 bytes over the header of structures that are real console
   structures whenever the hybrid builder forwards: format word and node count, which the title's
   own builder programs and the software-walk loops read. The device loss needs no other cause.
   Identity must never be written into guest bytes.
3. External identity tracking is sufficient, and the ledger already has what it needs: a
   structure's identity is the physical page and offset of its first byte at the build's stream
   position; the addresses that name it are that page's views at the consumer's position.
4. P0: the footprint (F1), the ledger read at the wrong position (F2). P1: the hybrid builder as a
   second authority (F3), the forced miss without the builder (F4), content writes ignored (F5),
   sizes told to the title (F6), no GPU test of the chain (F7).

## 1. Audit of XUMA against its contracts

### 1.1 The chain as built

| Stage | Where | What it does |
|---|---|---|
| Builder DLL served | `boxon-hle/src/modules/vk_hle/xboxbvh.rs` | 12 exports; with forwarding (`real()`, :32) each call also goes to the title's DLL |
| Recording | `boxon-gpu-vk/src/hwrt.rs` | `Build` records in the title's list (`record_builds` :389), sizes told (`result_size` :291), copies (:481), rehydrations as builds from geometry (:459) |
| Parsing | `greenfield/frame/src/hwrt.rs` | record to `Build` |
| Host structures | `greenfield/vkback/src/hwrt.rs` | `map: console address -> Arc<HostAs>` (:212); prep compute (`shaders/hwrt_prep.comp`); builds; instance table; top-level table; compaction; graves |
| Derived registration | `vkback/src/derived.rs`, `umem/src/derived.rs` | `Kind::RtStructure` over `[dest, dest + told)`, `Kind::RtInput` until the build's submission completed |
| Traversal | `greenfield/vkshader/src/emit/rayquery.rs`, `intersect.rs` | loops lifted to RayQuery; unlifted loops: software walk (forwarding) or forced miss |
| Binding | `vkback/src/draw.rs:54-65` | root slot of a lifted query = host top level of the console address the title's table holds |

### 1.2 Console semantics (what must be reproduced)

*Established* from the builder's ABI, `rtcheck.rs` and console-semantics.md:
* A console structure is plain title memory at an address the title chose, in the hardware's own
  node format. Its bytes are the structure: nothing else names it. Its header holds a node count
  at +4; its size is `(nodes + 1) * 64` bytes (`rtcheck.rs:86-96`).
* The builder writes it with compute programs in list order; copies and compactions are builder
  calls; a top level's instances hold the address of each bottom level.
* Prebuilt structures ship in streamed resources (regions 0x7, 0x8, 0xc in `rtcheck.rs:15-17`,
  packed form `0x81020006` at +0) and are made usable by a rehydrate call.
* Mapping: the title maps pool pages one 64 KiB page at a time, unmaps lazily in batches, and
  makes transient aliases (console-semantics.md 1). A page moves to a new owner with its old
  bytes; nothing waits for the GPU.

*Consequence*: on the console a structure ends only when (a) a builder call writes another one
over it, (b) its bytes are overwritten by another writer, or (c) its own pages stop being shown.
The title never needs to tell anyone. A top level naming a structure whose pages went away would
read other bytes on the console: a title that works on the console does not do it.

### 1.3 Identity, publication, lifetime (C0, C1, C4, C5)

* Identity today is the console **address** (`map`, hwrt.rs:212) plus, for bottom levels, the
  pages recorded at the build (`built_pages`, :260). Two definitions of identity in one module
  (address for resolution, pages for restoration): a C0 gap (one record, one owner).
* **F1 (P0).** The registered span is `told` (hwrt.rs:807 `hwrt_dest(dest, told.max(1))`), and
  `told` is `result_size` (boxon-gpu-vk hwrt.rs:279-294): an estimate with "room for the
  console's own node format ... and some more". It equals what the title allocated only for
  structures the title sized from our prebuild answer. It does not for:
  * rehydrated structures (the title's memory is its streamed chunk; `prebuild_info` ignores the
    stream description, :301);
  * every structure while the builder forwards (the title's DLL answers prebuild, xboxbvh.rs:95;
    the record still carries our estimate, boxon-gpu-vk hwrt.rs:414-419);
  * a copy's destination, registered with the **source's** span (hwrt.rs:1260), whatever the
    copy mode: a compacted copy is registered over the uncompacted estimate.
  The code already met this defect once: hwrt.rs:1178-1180 and audit P1-9
  (`umem/src/derived.rs:408-412`) exempt pages that showed **nothing** at registration. Pages
  that showed a **neighbour** at registration are still the structure's "own" pages for the
  registry, and their change invalidates it (`derived.rs` vkback :472-478 -> `forget`).
* **F2 (P0).** `shown_pages` (hwrt.rs:1482-1487) reads `ledger::lock().shown_at` at the moment
  the renderer runs, i.e. the title's present mapping. The renderer is thousands of events behind
  (closure.md: 5,000-17,000). `built_pages` (:1182) is therefore not what the address showed at
  the build's stream position, and `revalidate` (:1198) compares present with present. The
  registry does this right for its own records (`Registry::seen`, umem derived.rs:251-270, undoes
  pending transitions); hwrt keeps a second, position-less copy of the same fact. C0 ("no
  component keeps its own mapping fact"), C5 (queue position).
* Suspension and restoration (A2, hwrt.rs:439-447, 455-493) and relocation by raw copy (P2-H,
  :1215-1230) compensate F1. With a correct footprint a structure whose own pages changed is gone
  on the console too, and "same page mapped again at its address" is already not a change in the
  registry (umem derived.rs module note). A2's restore counts ~1 a run; P2-H counts 0. Both are
  mechanisms without a console counterpart.
* Lifetime (C4): graves by serial, one entry per structure (hwrt.rs:390-393), top levels keep
  what their instances resolved to (`narrow_keeps` :354-386). Sound. Open: the top-level address
  pushed for a lifted query (draw.rs:58) is not held by the recording; it is safe only because a
  replaced or forgotten top level is buried at `serial + 1` (hwrt.rs:1161-1163, 424-449).
* Publication (C5/C7): the top-level table is written in command order with fills and a barrier
  (`hwrt_publish_tops` :1362-1399). Entries are never given back (`tlas_taken` is only ever set,
  :533-535): a title that builds top levels at changing addresses exhausts 4,096 entries (loud
  when full). P3.
* A rebuild at a destination that already has a registration keeps the old span and the old
  `built_pages` (`hwrt_dest` returns early, :1175-1177): the footprint is the first build's.

### 1.4 Instance resolution, GPU-generated instances, indirect builds

* Instances are read on the GPU at the build's queue position through the title window
  (`hwrt_prep.comp` mode 6), so instances written by the title's compute programs are seen in
  order. The **table** they are resolved against is made on the CPU when the renderer plans the
  build (hwrt.rs:919-937) from `map`: correct only if `map` is the set of structures alive at the
  build's stream position, which F1/F2 break.
* An unresolved instance becomes inactive, counted on the GPU, and is a rule-32 error at retire
  (lib.rs:1531-1553). Loud, as C9.7 asks; the error arrives one or more submissions later and
  names at most eight addresses a build.
* The instance count is the description's (CPU). `XboxBatchedBuildDesc2::stream_desc`
  (boxon-gpu-vk hwrt.rs:218) is never read or recorded, and the stream description of the
  prebuild is ignored. What the title passes there is not known: **not verified**; a non-zero
  one must at least be counted (rule 8).
* `RehydrateRaytracingAccelerationStructureX` (the CPU form) returns success and builds nothing
  (xboxbvh.rs:152-157), uncounted; `ValidateRehydrate...` returns success unconditionally
  (:160-165). Made-up success codes (AGENTS.md rule 3) unless the title never calls them: to
  count.

### 1.5 Copies, compaction, refits

* A copy aliases the source's host structure (hwrt.rs:1233-1268). A clone on the console is a
  snapshot; here a later **refit in place** of the source (`reuse` by `Arc::ptr_eq`, :1116,
  whatever the reference count) also changes the clone. Only with `BOXON_HW_RT_REFIT=1`. P2.
* Compaction is the host's own policy (30 frames, 15 %, :186-194, :1304-1355). The title is told
  the same size at prebuild and at postbuild (hwrt.rs:871-883): it sees no compaction saving
  (F6).
* An update without refit is built whole from the geometry of the call: same geometry as the
  console's refit, another tree. Equivalent for rays.

### 1.6 Traversal: what still walks console bytes

*Established* from the translator:
* A loop is lifted only when every value it leaves and every load of structure memory after it is
  given by the query (`rayquery.rs:16-18`). A lifted loop reads no console structure byte.
* 35 of 397 loops in 10 of 64 programs are not lifted (pass-e.md "Open: the 10 programs").
  What they do depends on `BOXON_HW_RT_BUILDER` (`intersect.rs:78-112`):
  * forwarding (default `auto` while a software loop is known): they walk the console structures
    the title's builder writes: top-level nodes, instance nodes, bottom-level headers (+48 root
    pointer) and nodes. **They read console structure bytes.** So do the title's own builder
    programs (the top-level encode reads each bottom level's header; `rtcheck.rs:39-47`).
  * `0`: they miss every node (**F4**).
* So, in the profile the runs use, console structure bytes are read by GPU programs, and written
  by the title's builder. They are not XUMA's to write (vk217), and they are a **second
  structure** for the same geometry (**F3**): one program can trace the host structure in its
  lifted loops and the console structure in its unlifted ones. The two are built from the same
  inputs at the same queue position, but the host prep changes some inputs (indices past the
  vertex count become a degenerate triangle, positions beyond 1e10 become NaN:
  `hwrt_prep.comp` `sane_triangle`, `sane_position`), uncounted. Results can differ between loops
  of one program.

### 1.7 RDNA2 to SPIR-V and RayQuery correctness (C7)

* Build flags `& 0x1F`, geometry flags `& 3` and the 64-byte instance layout are bit-compatible
  between D3D12 and Vulkan (hwrt.rs:914, 974; prep mode 6). Established.
* Not covered by any test on the GPU: front-face and cull conventions of the lifted query against
  the console node test (`bvh.rs` is the reference of the software walk), the candidate callback
  for non-opaque geometry, `InstanceID`/contribution/geometry index/primitive index after
  empty-geometry placeholders (hwrt.rs:965-971 keeps indices; no test proves it), the inactive
  conventions. CONTRACTS.md lists "BLAS/TLAS build, publish, query hit/miss: to add" (**F7**).
* The switch that changes translation is read in three places (`umem::hw_rt_requested`,
  `boxon_core::env`, vkshader `env_var_os`): the C7 gap already listed; names are `BOXON_`.

### 1.8 Dependencies, barriers, queue order (C6, C9)

* Builds are recorded at their list position on one queue; every phase is fenced with
  `barrier_all` (hwrt.rs:828-866, 1353, 1397): correct and coarse (a full barrier three to five
  times a build call).
* The build inputs are registered until the submission completed and a change before submission
  is loud (derived.rs vkback :479-491). Sound.
* Content (C8): a write of a structure's console bytes by another writer is ignored for
  `RtStructure` (derived.rs vkback :420-422, "hold no copy of them"). On the console such a write
  ends the structure (**F5**): the title's streaming allocator hands the memory of a released
  resource to the next one without any mapping change when the pages stay mapped. The host
  structure then stays in `map` until its pages change: VRAM held for structures the console no
  longer has, and a table entry a later instance at that address would wrongly resolve to.

### 1.9 How the guest relocates: it does not

Calls that can make an address show other pages holding a valid structure, and what the code and
the measurements say of each:

| Path | Would look like | Evidence |
|---|---|---|
| Builder call (build, copy, rehydrate) at the address | "built there 2" | measured: built 1 |
| Raw GPU copy of the bytes, then a remap | `relocated` > 0 | measured 0 (vk213) |
| Pages of another structure mapped at the address (XMemMap, scatter, page-mapping copy) | `restored_by_pages` > 0 | measured 0; weak: the lookup needs the other structure still in `map` and the same page prefix (hwrt.rs:476), and reads the ledger out of position (F2) |
| CPU or compute copy into new pages, then a remap | invisible to all counters | not excluded by counters; needs the title to move live structures, which nothing shows |
| **Nothing moved: the registration covers pages that are not the structure's** | forgotten once, never rebuilt, top levels keep naming it; partial page differences | fits every fact |

Why the last row is the answer (inferred, medium-high confidence):
1. "suspended true, now: other pages (4 of 12 differ)" can only be printed for a suspended
   structure when the differing pages show **nothing** now: `revalidate` buries a suspended
   structure as soon as one page shows another page (hwrt.rs:469-471) and runs at every build
   call. So four pages of the span were unmapped, eight are the pages of the build, and the title
   still instances the structure. A title does not unmap a third of a structure it traces. Those
   four pages are not the structure's.
2. "suspended false, now: pages not recorded" is the other branch of the same thing: a page of
   the span was mapped again with another page (a new neighbour), the structure was buried and
   `built_pages` removed (:488).
3. The addresses reported (0xc7bf00100, 0xc69180100) are in a streamed region and start 0x100
   into a block-aligned address: prebuilt structures, whose memory the title sized without our
   prebuild answer. 0xc69180000 is aligned on 8 pages and not on 16: if blocks are aligned on
   their size (point 4), its block is at most 8 pages, and a 12-page span from it ends 4 pages
   into the next block. Which address the "4 of 12" line belongs to is not in the notes.
4. *Corroborated* (larp-amd `pager.rs:14-52`, an independent reading of the title's streaming
   allocator): a chunk gets a power-of-two block of 64 KiB pages aligned on its size, only the
   chunk's own pages are mapped, and small chunks share a page in 4 KiB slots. The page after a
   chunk is another resource's or nothing.
5. P1-9 was the same defect for pages that were holes at registration; it was fixed for holes
   only.

What would refute it: an unresolved address whose differing pages are the **first** pages of the
span, or whose span lies inside one mapping extent of the title (`Ledger::extent_at`). Step 0 of
the roadmap prints both.

If the hypothesis holds, relocation by remap does not exist in the title for live structures and
nothing has to follow it. The design below still follows a real remap correctly, because identity
is the page, not the address.

### 1.10 Memory (budget, fragmentation, duplication)

* Host structures: 2.5 GiB live in ~4.0 GB of store (vk160), blocks from arena pieces (E2), class
  `Rt` (S3). Compaction saves on static bottom levels after 30 frames.
* With forwarding, the same geometry also exists as console structures in title RAM (~1.5 GB,
  pass-a-reassessment.md) and the title's 52 builder programs run every frame beside the host
  builds: memory and GPU time twice (C1: a second representation).
* Without forwarding, the title still maps `told` bytes a structure that nobody writes.
* Structures kept past their console life (F1 hides it by forgetting too much; F5 keeps too many
  once F1 is fixed) count against the VRAM limit.
* The instance table is rebuilt (sort, 16 bytes a bottom level, an `Arc` clone each) whenever
  `version` changed, and `version` is bumped at every bottom-level placement, a rebuild in place
  included (hwrt.rs:1166-1168), although a rebuild in place keeps the device address. With
  ~14,500 bottom levels and dynamic ones rebuilt every frame this is a full rebuild a frame. P2.

## 2. Comparative implementation matrix

Sources (shallow clones, read only, nothing built or executed; all GPL-3.0, `LICENSE` at the
root):

| Name | Repository | Branch | Commit |
|---|---|---|---|
| larp-amd | https://github.com/iceboerg00/larp-amd | main | `52b27468d8b3126c0d89d449e978b2af69a61d94` |
| CNF | https://github.com/gamingwithhomie/larp (GitHub answers as `larpcity/larp`) | main | `13e71fe84009bd3fe9a8832f9b9776dd4b3195c4` |
| ReVictory-RDNA3 | https://github.com/VGLALALA/ReVictory-RDNA3 | main | `cc354bc48a72c8b3e2f980b7f90952bd5d3f3cfa` |
| Victory-xmem | https://github.com/lobomfz/VIctory-xmem | main | `8c4e6633098326b94873f86140974306824b0cce` |
| XUMA | this tree | xuma/rt-audit | `074505e9` |

Which repository is "the" larp-amd or CNF is my choice among several of the same name: the one
with the most stars and the one the others name as their base. `gh search repos` found no
repository named VIctory-NativeRT or VIctory-NVIDIA-HWRT (credited in XUMA's sources): not
examined.

larp-amd, CNF and ReVictory-RDNA3 share one RT design (`crates/larp-gpu/src/rt.rs`, `bvh.rs`
byte-identical in the three; CNF differs by a read-write lock on the map and cached addresses,
ReVictory-RDNA3 by ~150 lines of the same file and no `shaders/replace/` sources in the tree).
They are one row below, with their differences noted.

| | larp family (larp-amd, CNF, ReVictory-RDNA3) | Victory-xmem | XUMA today |
|---|---|---|---|
| Mechanism | D3D12 host structures built **in the title's own structure memory**: the title's block allocations are host buffers in the structure state and the title gets their card address; destinations are used as given | No host structure: the title's builder runs and the hardware's own node test instruction is issued over the title's nodes, through a patched RADV | Vulkan host structures in XUMA's heaps, keyed by console address; derived objects |
| Evidence | `rt.rs:1-45` (module note), `rt.rs:1489` `block`, `rt.rs:1591` `range_at`, `bvh.rs:1-16` | `patches/mesa.patch:127-134, 187-205, 230`, `patches/vkd3d.dxil-spirv.patch:21-86`, `crates/victory-shader/src/emit/intersect.rs:1-5` | section 1 |
| Sizes told to the title | the **host's** prebuild sizes (`rt.rs:2670`), real compacted sizes from host postbuild info | the console builder's own | XUMA's estimate; no compaction saving |
| Identity of a run-time structure | its address is its storage | its bytes | address + recorded pages |
| Prebuilt structures | named by title address; ended when the title's streaming allocator takes the memory back (`rt.rs:1170` `released`, called from `pager.rs:604, 712`): "a prebuilt structure is bytes of its resource's memory and goes with it" (`rt.rs:1161`) | bytes, native | registered over an estimate; forgotten on page changes of the estimate |
| Relocation | none handled, none needed: a structure cannot move without a builder call | follows bytes by construction | A2 and P2-H heuristics |
| Unresolved instance | mask 0, counted (`rt.rs:14-20`) | cannot happen | inactive, rule-32 |
| Traversal | hand-made HLSL replacements chosen by program hash (158 files under `shaders/replace/` in larp-amd and CNF, `shader_replace.rs:1-10`), plus a per-program table of walk sites; a pool holding a copy of every triangle's positions (36 bytes a triangle, default 512 MiB, `rt.rs:115-126`) for programs that read vertices after a hit | the console loops unchanged, node test in hardware where the card has the instruction | generic lifting of the loops (362 of 397), software walk or forced miss for the rest |
| Lifetime | title's free of a block or a range (`rt.rs:1535` `freed`), spans held by lists and top levels | the title's | graves by serial, `keeps` |
| Guarantees | exact footprint (a build larger than the title's range is refused and counted); no second copy of run-time structures | bit-exact console traversal; no duplicate, no identity problem | loud on every miss; ordering by queue position |
| Limits | needs detours of **title functions** (two allocator functions and the streaming allocator's entry points, located in the title image); replacement shaders are per title and per program and are edited decompilations of the title's programs; D3D12 | needs a modified driver (RADV, Linux); the builder's 52 programs and software BVH cost stay; only cards with the instruction | F1-F7 |
| Cost | builds once per structure; positions pool duplicates vertex data | no build translation; traversal cost of the console's loops | builds + (forwarding) the title's builder again |

### Verdicts

**larp family: reject as an implementation, adapt two ideas.**
* Reject: title-function detours and a replacement allocator are a second memory authority beside
  the ledger (C0) and title-specific; per-hash replacement shaders are title-specific hacks and
  derived from the title's programs (never in this tree); "mask 0, counted" for an unresolved
  instance is quieter than rule 32; the positions pool is a permanent copy (C1).
* Adapt 1, the principle that removes F1: **the footprint of a structure is known exactly because
  the runtime decides or learns the title's allocation**, never estimated. In XUMA terms: sizes
  told are a contract (F6), and a registration never exceeds the title's own range.
* Adapt 2, as a later study only: host structures stored in the title's own pages (one physical
  identity, C1, no derived copy). In Vulkan this is an acceleration structure created at an
  offset of a buffer over those pages. It needs those pages in VRAM (placement through the
  ledger, E3 decisions) and a proof that the AMD Windows driver accepts structure storage in the
  sparse title window. Not before pass H.
* Their notes corroborate 1.9 (streaming allocator shapes; prebuilt structures end with their
  resource's memory, never by a title call).

**Victory-xmem: reject for the target, keep as the semantic reference.**
* The design is the closest to the console (the console structure is the only structure) and has
  no identity, relocation or duplication problem. It is not available on the target: it depends
  on a driver patch exposing a private instruction and memory aliasing; the AMD Windows driver
  offers neither. Its cost profile is the software-RT one (the title's builder and loops).
* Adopt its validation idea: hit parity between the console walk and RayQuery on recorded rays
  (`docs/RT-PARITY.md`, `tools/rt-hit-parity.py`, not executed here). XUMA has both paths in one
  translator (`bvh.rs` reference walk, lifted query): the parity test of section 6 (T-E7).

Compatibility with C0-C9 of what is adapted: exact footprints are C0/C8.3 as written; nothing
adapted adds a table of mapping facts outside the ledger.

## 3. Findings

| Id | P | Finding | Evidence | Contract | Consequence | Correction |
|---|---|---|---|---|---|---|
| F1 | P0 | A structure is registered over an estimate of its size, and a copy over its source's estimate | vkback hwrt.rs:807, 1174-1191, 1260; boxon-gpu-vk hwrt.rs:279-294, 301, 414-419; umem derived.rs:408-412 | C0 (derived objects subscribe to the pages they are made from), C8.3 (by byte range) | Live structures forgotten when a neighbour's pages change: geometry missing from top levels (16 errors a run; ~22 instances a top level in vk201); or, where the estimate is short, a real change missed | Exact footprint from the owner of the size (4.2); delete A2 suspension and P2-H relocation once the count is 0 |
| F2 | P0 | hwrt keeps its own page facts, read from the ledger out of stream position | vkback hwrt.rs:260, 1182, 1198, 1482-1487; lib.rs:1546 | C0 (no component keeps a mapping fact), C5 | `built_pages` and every restore decision compare the title's present, not the build's position; diagnostics mislead | One query in `umem::derived` that answers at the owner's position (`seen`, `views_at_position` exist); `shown_pages` and `built_pages` removed |
| F3 | P1 | With forwarding, two structures per console structure and two builders | xboxbvh.rs:32-44, 102-126; intersect.rs:78-112; pass-e.md (35 loops) | C1, C9.3 (one authority), AGENTS.md rule 6 | Loops of one program trace different structures (host prep alters inputs, uncounted); title RAM ~1.5 GB and the builder's GPU time paid twice; console bytes owned by the title's builder (vk217) | Lift the 35 loops (4.5); until then count altered inputs and state the hybrid in every run's profile line |
| F4 | P1 | Without forwarding an unlifted loop misses every node | intersect.rs:86-94; boxon-gpu-vk hwrt.rs:77-82 (a log line, not rule 32) | AGENTS.md rules 3 and 8 | A made-up result ("no hit") for 35 loops; not counted | rule-32 per dispatch of such a program, or refuse `BUILDER=0` while a software loop exists |
| F5 | P1 | A write of a structure's console bytes by another writer does not end it | vkback derived.rs:420-422 | C8.2-C8.4, 1.2 (b) | Host structures outlive their console structure: VRAM held; a stale entry in the instance table | An exact title-side write (`Writer::Title`) over the footprint ends the structure, at its position; the builder's own writes are excepted as the structure's |
| F6 | P1 | The title is told XUMA's estimate, the same before and after compaction; prebuild ignores the stream description | boxon-gpu-vk hwrt.rs:285-294, 301-319; vkback hwrt.rs:871-883 | AGENTS.md rule 1 (translate the behaviour), C7 (a convention without an owner) | The title's structure arena fills differently than on the console (no compaction saving): which structures it builds may differ. Not measured | Decide and write the size contract (4.3); measure the title's arena occupancy against the console's formula |
| F7 | P1 | No test builds a structure or traces a ray on the GPU | CONTRACTS.md table ("BLAS/TLAS build, publish, query hit/miss: to add"); pass-e.md "No vkback test runs a build" | C7, PLAN (tests before runs) | Every RT regression is found in a game run | Section 6 |
| F8 | P2 | The CPU rehydrate and the validation export return success and do nothing; `stream_desc` of builds is dropped | xboxbvh.rs:152-165; boxon-gpu-vk hwrt.rs:218, 451 | rules 3, 8 | Silent if the title uses them | Count each; rule-32 on a CPU rehydrate with no host structure at its destination; Ghidra for what the stream description carries |
| F9 | P2 | A refit in place of a structure that a clone aliases changes the clone | vkback hwrt.rs:1114-1118 | console copy semantics | Wrong geometry in the clone, only with `BOXON_HW_RT_REFIT=1` | A clone that is still aliased is copied on the GPU before the source is refitted (or the refit builds anew) |
| F10 | P2 | The instance table is rebuilt at every bottom-level placement, rebuilds in place included | vkback hwrt.rs:919-937, 1166-1168 | cost only | CPU time and a 16-byte-a-structure upload a frame; `keeps` clones | Bump `version` only when a table row changes (key or device address) |
| F11 | P2 | A rebuild at a registered destination keeps the first build's span | vkback hwrt.rs:1175-1177 | C0 | Footprint stale after a larger rebuild | Register again when the footprint differs |
| F12 | P2 | Inputs altered by the prep are not counted | hwrt_prep.comp `sane_triangle`, `sane_position`, quant24 header test | rule 8 | Triangles dropped silently; differs from the console builder's result on the same data (not known what the console does) | Count on the GPU as unresolved instances are; Ghidra/console semantics for degenerate and far vertices |
| F13 | P3 | Top-level table entries are never released | vkback hwrt.rs:522-540 | C4 | Table full after 4,095 distinct top-level addresses (loud) | Release an entry when its top level is forgotten and the serial passed |
| F14 | P3 | `barrier_all` three to five times a build call | vkback hwrt.rs:829-866 | C9.6 | GPU stalls around RT work | Dependencies for the stages and accesses involved only (with C9's queue-order module) |
| F15 | P3 | Switch names and readers | umem lib.rs:1825, boxon-gpu-vk hwrt.rs:30-42, vkshader emit/mod.rs:325 | C7 (already listed) | Sides can disagree | One reader, `XUMA_` names, with the C7 cleanup |
| F16 | P3 | The decision to forward is read from note files of earlier runs | boxon-gpu-vk hwrt.rs:134-155 | measuring rules (comparable runs) | Two runs of one build can differ in profile | The decision is a translation fact (reflection of the store), printed in the run's first lines |

## 4. Target RT architecture

### 4.1 Principles

1. **A structure is identified by where its console bytes are**: the ledger page (number) and
   offset of its first byte, taken at the build's stream position, with its exact footprint in
   bytes. Addresses are views of that page. No identity in guest bytes, no page facts outside the
   ledger and the registry.
2. **A structure ends at the events that end it on the console** (1.2): a builder call whose
   destination overlaps its footprint; an exact title-side write into its footprint; its own
   pages no longer shown at the address (a mapping transition of a page of the footprint). Each
   at its stream or queue position. Nothing else ends it; nothing restores it.
3. **One structure per console structure**: the host structure is the only traversable one once
   every loop is lifted; the title's builder DLL is then used for its CPU answers only (sizes).
4. **Nothing silent**: every instance, copy, rehydrate or query that cannot be served is rule 32
   with the structure's history.

### 4.2 Footprint (corrects F1, F11)

The footprint comes from whoever owns the size, in this order:
* a structure the title sized from our prebuild answer: the size told (exact by construction);
* a compacted copy: the compacted size told for the source (4.3);
* a clone: the source's footprint (exact, since the source's is);
* a rehydrated structure: the size the console defines for it, read on the PE side at the call
  from the packed structure's own header in title memory (the bytes are there: the title calls
  rehydrate after its load completed, C3). The header layout (`rtcheck.rs:86-96`: node count at
  +4, `(nodes + 1) * 64`) is known for built and unpacked structures; the relation between the
  packed form and its unpacked size must be read in the builder DLL with Ghidra before it is
  used. **Not verified here.**
* always clamped to the title's own mapping at the build's position: the registration never
  crosses the end of the mapping extent that holds the destination (`Ledger::extent_at`) nor a
  page that shows nothing. A clamp that acts is counted (it means the size above was wrong).

The registry keeps `RtStructure` over exactly those bytes. The hole exemption of P1-9
(`kind != Kind::RtStructure`) is deleted: with an exact footprint a page appearing in it is a
real change.

### 4.3 Sizes told to the title (corrects F6)

One owner (boxon-gpu-vk `hwrt.rs`), one written rule in CONTRACTS.md C7. Proposed rule: the title
is told **the console builder's own sizes**, by calling the title's DLL prebuild (a CPU
function; the wrapper of xboxbvh.rs already can), so that the title's arena, budget and caps
behave as on the console; the host structure's size is XUMA's business. Compacted size: the
console's is `(nodes + 1) * 64` and is only known from a built console structure; without the
console builder the answer is the prebuild size (no saving), which is the F6 deviation. To decide
with a measurement of what the title does when its structure arena is full (Ghidra: the caller of
the prebuild and its budget), not here.

### 4.4 Resolution through the ledger (corrects F2; follows real remaps)

* `umem::derived` gains one query for an `RtStructure` registration: the addresses that show its
  first page at the owner's position (`views_at_position`, derived.rs:522), plus the offset.
* The instance table of a top-level build is made from it: one row per (view address + offset) of
  each live bottom level, at the build's stream position. A structure whose pages are shown at a
  second address (the title's CPU/GPU windows, a transient alias, a queue-ordered page-mapping
  copy) resolves at both; a structure whose address shows other pages resolves nowhere and has
  ended (principle 2).
* This follows every relocation that is a remap, with no guest byte written. A relocation that
  copies bytes (CPU, compute, storage) is a write into other pages: the destination has no
  structure until a builder call, and an instance naming it is a loud unresolved instance with
  the writer named (`Writer` and the transition kind at the destination). If a run ever shows
  one, the copy's source is the next thing to establish; none is shown today.

### 4.5 Traversal (corrects F3, F4)

* Lift the 35 remaining loops: the live-outs listed in pass-e.md (a value captured at the commit;
  exit masks combined across lanes) become committed-state getters, as t and barycentrics did.
  For loads of triangle vertices after a hit, if any remain: `VK_KHR_ray_tracing_position_fetch`
  (bottom levels built with data access) instead of a copy of positions; whether the target
  driver exposes it is **not verified** (vulkaninfo).
* When the translator's reflection reports no software loop for the store, the builder is not
  forwarded, the title's DLL serves prebuild only, and nothing on the GPU reads console structure
  bytes. Only then is the title-RAM half of the structures dead weight that 4.3 keeps as small as
  the console's own sizes.
* Until then the hybrid stays, declared: profile line, altered inputs counted (F12), F4 loud.

### 4.6 What is removed

`built_pages`, `suspended`, `revalidate`, `shown_pages`, `hwrt_relocate`, `restored*` and
`relocated` counters, the hole exemption in the registry. The token is not brought back.

## 5. Remediation and validation roadmap

| Step | What | Done when |
|---|---|---|
| 0 | **Measure, no behaviour change** (one RT ON non-STRICT run): in the unresolved-instance error and at each `forget` of a bottom level, print: rehydrated or built or copied; `told`; the mapping extent holding the destination and its end (`extent_at`); the indices of the pages that differ and what each showed (nothing, another page); whether forwarding is on; the packed header's words at +0 and +4 read by the PE side at the rehydrate call | 1.9 confirmed (differing pages are past the extent or past the header's size) or refuted (first pages differ, inside the extent) |
| 1 | F1 + F11: exact footprints (4.2), copy spans by mode, clamp counted; Ghidra on the builder DLL for the packed size | T-E1, T-E2; run: forgotten falls to structures really gone, unresolved 0 |
| 2 | F2: positioned queries in `umem::derived`; table rows from views (4.4); delete A2/P2-H (4.6) | T-E3, T-E4; run: 0 unresolved with `restored` gone |
| 3 | F5, F8, F12, F4: ends by content, counted no-ops, counted altered inputs, loud forced miss | T-E5, T-E6; run inventory. **Status 2026-12-07 night** (branch `xuma/closure-c8-rt`): F4 and F8 done earlier (859e15e7). **F5 done**: `Cause::Content` (an exact title-side write in the batch) over a structure's footprint ends it at that position (vkback `derived.rs` `derived_reach`: registration ended, `HwRt::forget`, counter `ended_by_write`); a store by page and the renderer's own GPU work do not. **F11 done** (with it: step 1's rest): `hwrt_dest` registers again when the footprint of a rebuild differs (`respanned`). **F12 done**: `hwrt_prep.comp` adds to four counters (`altered`), read at `HwRt::retire`, said as the rule-32 error "hardware RT: build inputs altered by the prep" with the counts (a vertex whose x is NaN, the API's inactive triangle, is not counted). T-E5 and T-E2 pass on the GPU. Not made: the run inventory (the F12 error may be met in a run: non-STRICT first) |
| 4 | F7: the GPU tests of section 6 on the production entry points | tests pass on the RX 7800 XT with no game running. **Status 2026-12-07 night**: the manager is driven by builder records on the production entry (`hwrt_build`, records by `frame::hwrt::encode_builds`), geometry and instances in title memory read through the title window: `memory_contracts.rs` `rt_a_structure_ends_with_its_console_bytes_and_follows_its_footprint` (a bottom and a top level built; the instance resolved on the GPU; T-E5 an exact write ends the structure, a store by page and a write beside do not; an instance naming the ended structure is counted on the GPU and rule 32; a builder record makes a new one; F11 a larger rebuild registered again; T-E2 a page of the footprint unmapped ends it) and `rt_inputs_the_prep_alters_are_counted_on_the_gpu_and_said_aloud` (F12). Both pass on the RX 7800 XT with no game. **Not done**: a ray traced through the lifted query path (hit/miss and what it reports: T-E1's ray, T-E6 clone results, T-E7 parity, T-E9, T-E10, T-E11): it needs a compute program with a ray query bound through set 0 binding 7 and the root slot, which the rig does not make yet |
| 5 | F6: size contract decided from Ghidra and a measurement, written in C7 | contract text + T-E8 |
| 6 | F3: lift the 35 loops; forwarding off by reflection | translate-dir census: 0 software loops; T-E7 parity; A/B sheets |
| 7 | F9, F10, F13, F14, F15, F16 | unit tests; GPU ms and CPU ms of RT work before/after |
| 8 | STRICT validation, RT ON, several consecutive runs, scene changes; console / A / B sheets | 0 rule-32 of pass E; picture equal |

If step 0 refutes 1.9: the same step's lines name the transition kinds and writers at the new
pages; steps 2 and 3 are still right (they are the contract), and step 1's footprint work is
still needed for F1's short-estimate side. No run is repeated without that new measure.

## 6. Synthetic integration tests (game-independent, production entry points)

All on `VulkanBackend` through the `memory_contracts.rs` rig (hardware RT device, as E2's test)
or the live event harness, with builder records made by `boxon_gpu_vk::hwrt::encode_builds`, the
ledger driven through its own calls, and results read from a compute program using the lifted
query path (set 0 binding 7 and the root slot) where a ray is traced. No `cfg(test)` behaviour
switch; no test weakens an invariant.

| Test | Scenario | Asserts |
|---|---|---|
| T-E1 footprint | Two structures in adjacent mappings, the first smaller than its estimate; unmap and remap the neighbour's pages | the first stays in the table; a ray hits it; 0 forgotten |
| T-E2 own pages (the unmap and the forget: **done** in the same test; the positions held apart: with T-E3) | Unmap one page of a structure's exact footprint at stream position S | work of events below S resolves it; a top-level build at or after S has an unresolved instance (rule 32, counted) and the host structure is buried at its serial |
| T-E3 position | The renderer held behind the title (step-5 harness): build at event 10, remap of the footprint at event 20, top-level build at event 15 processed after the remap happened | the instance resolves (the table is of position 15) |
| T-E4 remap follows | The structure's pages shown at a second address, then hidden at the first (alias then unmap, and through a queue-ordered page-mapping copy) | an instance naming the second address resolves to the same host structure; one naming the first is unresolved after the hide |
| T-E5 content ends (**done**, `rt_a_structure_ends_with_its_console_bytes_and_follows_its_footprint`) | `umem::derived::wrote` (title writer) over the footprint, no mapping change | the structure ends at that position; a later instance is unresolved and loud; a builder record at the address makes a new one |
| T-E6 copies | Clone then rebuild of the source; compact copy to a smaller range next to another mapping; copy of a missing source | clone unchanged (ray result); compacted destination's footprint is the compacted size; missing source is rule 32 (exists: `a2_an_rt_copy_of_a_missing_structure_is_loud`) |
| T-E7 parity | A generated scene (triangles, two instances, masks, a non-opaque geometry, cull flags, an empty geometry slot between two real ones, an out-of-range index, a NaN vertex): the same rays through the reference walk of `vkshader/src/bvh.rs` over a console-format structure the test writes, and through the lifted query over the host structure | same hit/miss, instance, geometry index, primitive index, front face; t within a stated tolerance; every difference listed |
| T-E8 sizes | Prebuild, build, postbuild answers and the registration for the same inputs | told sizes are multiples of 256, equal between prebuild and build, and the registration equals the range the contract says the title allocates |
| T-E9 instances by GPU | Instance descriptions written by a compute dispatch recorded before the top-level build in the same list | the build sees them (queue order), with no CPU read of them |
| T-E10 publication | Top level built, bound through a root table and through the heap table, rebuilt at another size, forgotten | each query reads the structure of its queue position; after the forget, the empty one; the entry is released |
| T-E11 lifetime | A top level in flight while its bottom level is replaced and the timeline has not passed | the old bottom level is alive until the serial; destroyed after (graves count) |
| T-E12 budget | Builds at the VRAM limit with fragmented image blocks (E2's test extended with compaction and forget) | no overrun; store in use falls after structures end |
| T-E13 nothing silent | CPU rehydrate, validation export, unknown copy mode, a non-zero stream description, a software-loop program without forwarding | each counted; the ones that lose work are rule 32 |

Offline, unchanged: driver compiles of the lifted programs (`vk-xlcost --only`), the layout
contract on a translated corpus.
