# XUMA render core (`runtime/greenfield/render`, crate `xuma-render`)

A render core written from scratch for XUMA, to replace the imported renderer (`vkback`). It
implements the same boundary, `frame::backend::Backend`, so it plugs in where `vkback` does today.
The old renderer stays wired as the reference until the new one reaches parity; then it is
deleted.

## Why (measured, vk452 at the boat, 2026-12-11)

The renderer thread was busy for the whole frame, about 58 ms for a 57 ms frame:

| Work on the renderer thread | ms a frame |
|---|---|
| Execute, in all | ~41 |
| of which descriptor slots of the Execute (index slots) | ~15 |
| of which recording the title's lists (`run_list`) | ~21 |
| Signal (submission) | ~10 |
| Present (of which pipeline warm-up ~5.8) | ~6 |
| Ray-tracing build plan | ~4.5 |

Descriptors: about 238,000 slot reads a frame reached the renderer after the title-side dedupe.
About 154,000 of them were unchanged and about 84,000 were real writes: the title rewrites its
per-draw tables each frame. Each write ran a per-slot state machine. Making that state machine
parallel did not help (vk292: 1,580 ms against 976 ms serial), because the per-slot state is
written serially.

The comparison layer renders the same scene at about 26 ms of GPU work with the GPU idle 5 %.
It makes every view once and does nothing per slot. That is the design this core adopts.

**Method rule.** As long as the renderer thread is the bottleneck, a GPU-side change cannot show
in fps. GPU changes are judged by GPU time (RGP), never by fps. The tests set aside that way
(pool in VRAM, barriers, compaction) are to be judged again under this rule.

## Architecture

1. **A view is made once** (`views.rs`). A record `[tag, i, generation]` names view-table entry
   `i`. The entry's descriptor lives at a fixed slot, `entries_base + i`, the one the translated
   shaders index. It is written when the entry is made or changed, a view-table event, once per
   generation. Slot reads cost nothing. Inline records (constant and placed views) are made once
   per distinct content, in an arena (`arena.rs`). They are let go when idle and reused only after
   the GPU completed their last reader (`retire.rs`). The title reuses an entry only after the GPU
   completed the readers of its old generation (contract C4), so entry slots are written in place.
2. **Lists are recorded in parallel** (`tape.rs`, `workers.rs`). Without per-slot state, a title
   list depends on no other. It becomes a tape of plain Vulkan-level ops (`Send`, payloads in side
   vectors, no allocation while recording). Persistent workers record the tapes, each with its
   own command pool. The calling thread works too, and indices are balanced through one atomic.
   A panic is reported by index and never hangs a round.
3. **Submissions keep the title's order** (`order.rs`). Recording finishes in any order. A
   reorder ring hands the command buffers on in the title's submission order.

Shader contract: the translator's direct-descriptor mode already reads the record and indexes
`VIEWS_AT + i` for entries. **Target change:** every record names an entry. The title side then
makes constant and placed views as table entries too, so no shader reads a view by address.
In the old direct mode, those by-address reads were the GPU cost (about 50x the by-address
operations) and the hang.

## Design rules (lead, 2026-12-11)

The core must not rebuild the descriptor mirror's cost inside the command tapes; that would only
move the bottleneck. Four rules hold from the design on, each with its mechanism and its check:

1. **No allocation per draw.** Tapes come from a pool and keep their capacity (`TapePool`).
   Payloads go to side vectors and ops are `Copy`. The Vulkan structures built at replay live in
   the worker's `Scratch`. *Checked:* `tests/no_alloc.rs`, with a counting allocator: 10,000
   draws into a warm tape and 100,000 reads of views already made allocate nothing.
2. **No repeated resolution of what did not change.** A view is resolved when its entry changes,
   never at a draw (`ViewCache`). The front keeps per list what is bound (pipeline, push words,
   descriptor offsets, pass) and writes an op only when it changes. Title buffer addresses are
   device addresses through umem's window, a fixed offset with no lookup. Images are resolved at
   their creation and kept by id in a dense table. A draw writes its own op and nothing else.
3. **No global lock on the workers' critical path.** A worker takes list indices from one atomic
   counter. It records from its own tape into its own command pool, with its own scratch, and
   files its output in its own index (no other thread touches it). The view cache belongs to the
   front thread only. The only shared lock is taken once per round at its start and end, never
   per list or per draw.
4. **Synchronisation from the real dependencies.**
   * Barriers come from the title's barrier calls and from each resource's last writer, with
     exact stages and accesses (no blanket `ALL_COMMANDS`).
   * A title wait is a GPU-side timeline wait on the exact value it names, never a CPU hold
     released at a present.
   * Sparse binds: the old path makes every reader submission wait for **all** bind batches
     prepared so far, and every unbind batch wait for the latest reader (umem `submit_wait`,
     `prepare`). That is a global dependency. The core orders by range instead: a submission
     waits for the batches that mapped what it reads, and an unbind waits for the readers of that
     range only.

## View lifetime: why constant and placed views stay self-describing (2026-12-11)

The validated plan was to make every constant and placed view a view-table entry. The record of
vk109 (title side `descriptor/views.rs`, `BOXON_DIRECT_PLACED`) shows why this cannot be done as
plain entries. The title makes about 780,000 distinct placed views in 3 minutes (frame-ring
memory). An entry can only be reused when no record names it any more, and the title copies its
32-byte records wherever it wants (heaps, CPU arrays, later copies). No one can know when the
last copy is gone. Reusing an entry early makes a surviving record name another view. That would
be silent corruption, the exact failure the lead asked to rule out.

**Rule kept.** A constant or placed record stays self-describing (its words carry the address and
the shape or size), so it is valid forever, whatever happens to any table. The host makes the
view's descriptor once per distinct content, in the inline arena (`views.rs`). To find it, a
shader looks the record's payload up in a GPU hash table the host fills, using open addressing
and a bounded number of probes. It is the same scheme as the translator's top-level structure
table (`TLAS_KEYS`).
* Found: the shader indexes the made-once descriptor, the cost of a descriptor access plus one
  cached probe.
* Not found: the shader reads the view by address from the record itself (the direct mode's
  by-address path), which is always correct.

The table is therefore only a cache. Evicting an entry, after the GPU completed its readers
(`retire.rs`), can make a lookup slower, never wrong. Correctness never depends on lifetime.

View-table entries (views of resources made by calls) keep their generations. The title reuses an
entry only after the renderer reported the old generation's readers complete (contract C4). The
new renderer reports completion the same way (the timeline value of the frame).

Work this adds to the translator: emit the hash lookup for constant and placed records, with the
by-address path as its fallback. Work it adds to the host: fill and evict the table, in
`views.rs`'s inline arena.

## Contracts kept, changed and dropped with the new core (2026-12-11, lead: question them)

* **C4** (reuse after GPU completion) stays: descriptors are written in place, with no copy. Its
  grain changes: frames today (`umem::set_gpu_done_frame`, the core publishes them); next, the
  exact timeline value of the last submission that could read an entry, so entries come back
  sooner.
* **C6**:
  * pacing the title's Present on completed frames stays (a latency bound, as D3D's maximum frame
    latency);
  * holding queues on the CPU for value waits and letting them go at a present is dropped: value
    waits become GPU timeline waits, the queues' step. That hold was the mechanism of the old
    hangs.
* The reader timeline (umem `set_reader_timeline`/`submit_wait`), map-order, the derived registry
  (C8) and umem's retirements (`inflight`, `texpath`, budget) are kept as they are.
* Title side (`boxon-gpu-vk`): under `XUMA_RENDER=1`, no slot reads (per draw or loose) and no
  heap sync. That work existed only for the old renderer's mirror. The title-side layer itself is
  to be rewritten as `xuma-gpu` after the first images.

## State

* Built and tested (14 unit tests and the allocation test): `retire`, `arena`, `views` (entries once, inline content
  cache with GPU-safe reuse), `tape` (ops and replay into a command buffer), `workers`
  (persistent pool, ordered outputs, panic isolation), `order`.
* Not built yet, in order:
  1. **Device and descriptor buffers: done** (`gpu.rs`, `heap.rs`). The device is umem's, and
     buffers are charged to umem's budget. The heap follows the translator's contract (bindings by
     view type, raw twins, tables) and is written in place in mapped memory, with no host copy and
     no gather before submissions. `xr-heap-probe` on the 7900 XT: a 384 MB heap made and nulled
     in 88 ms, and every binding checked against the driver's own descriptors.
  2. **The front (started).** Done: the push program compiled once per pipeline (`push.rs`),
     the list builder (`front.rs`) with the compute path complete (pipeline bound on change,
     push block written on change, dispatch), barriers (`barrier.rs`: only where the title puts
     them, global over memory, every shader stage), and buffer copies. Checked: one bind and ten
     pushes for a hundred dispatches; a warm builder takes 10,000 dispatches without allocating.
     Graphics calls are counted, waiting for the image and pass steps. Rest of the step, as first
     planned: Title calls become tapes per list: state tracking per list
     (pipeline, root constants, tables and views as push constants, targets, viewports), passes
     opened and closed from target changes, and barriers from the title's barrier calls. Each list
     keeps its own state only.
  3. **Pipelines (compute done).** `translation.rs` reads the translator's database itself (meta
     and SPIR-V; the console's wave size, rule 29). `sampler.rs` converts the title's samplers.
     `pipelines.rs` makes layouts (static samplers in set 2, shared by content) and compute
     pipelines. `xr-pipe-probe` on all 25,750 translations: every meta parses and every push
     program compiles; 400 of 400 compute pipelines are made. Open:
     * the host words 0x101/0x102 (64 shaders);
     * pipeline builds: 832 ms each cold, but 0.7 ms once the AMD driver's own disk cache holds
       them (second probe run). No cache of our own is needed, only the ahead-of-time warm-up the
       old renderer also does;
     * builds on background threads;
     * graphics pipelines: **done** (`gfx.rs`, the D3D12 pipeline state decoded; everything per
       draw is dynamic state). `xr-gfx-probe`: 2,000 of 2,000 recorded pipelines of the title made
       from the source and translation databases; rectangle lists (topology 17) and mesh pipelines
       still to cover.
  4. **Images (started).**
     * `images.rs`: images from the title's descriptions. Every image stays in `GENERAL`, so no
       layout state is shared between lists (rule 3; the DCC cost on render targets is to be
       measured by RGP). Views are decoded from the D3D12 words (dimension, levels, slices, plane,
       component mapping), made once per image and released after the GPU.
     * `fill.rs` and `shaders/detile.comp`: the GPU detile reads the title window directly, with
       no pieces and no partial-fill logic (an unmapped page reads zero). Runs are kept per shape.
     * Checked by `xr-fill-probe`: random tiled bytes in real title memory, then fill and
       read-back, byte-exact against frame's CPU detile for 6 shapes (SW_4KB_S, SW_64KB_S, linear,
       BC1, mips plus layers).
     * Open: refills on title writes (the derived registry C8), write-back of GPU-written
       textures, depth/stencil, image memory from an arena instead of dedicated allocations.

     Rest of the step, as first planned: Title buffers through umem's window; textures, tiling, and render
     targets aliased through the ledger.
  5. **Queues and synchronisation.** The title's labels (`Write32`/`Write64` in a list) and value
     waits (`WaitValue`) are GPU dependencies between queues. They become timeline semaphore
     signals and waits on the GPU, with the submission cut at those points, never a CPU hold
     released at a present (the old C6 path and its hangs). Fences, waits and title value waits as GPU-side timeline
     waits; the sparse binds ordered against readers. Nothing is held on the CPU at a present
     (the old C6 release is gone).
  6. **Present, ray tracing, indirect execution, copies, queries.**
  7. **Parity.** Same image as `vkback` (vmatch sheets), STRICT clean. Then switch the default
     and delete `vkback`.
* Every step is measured at the cut scenes and the boat, CPU by the profile and GPU by RGP.

### 2026-12-11, xr7 (timestamps, 8604dfe)

* The title passes its intro and reaches the 3D (voices heard, GPU busy for the first time);
  title screen correct. Stable: 40,851 lists, 0 failed, 754 pipelines made, 0 failed.
* Black 3D picture. In the report: 269,200 draws/dispatches skipped while their pipeline was cold
  (the bake warmed the old renderer's layouts, not the core's), and 338,789 ExecuteIndirect with
  multi-argument signatures skipped.
* Green video, black loading images: textures the title's CPU writes, never guarded by the core.
* Fixes: page guards over texture copies with `WRITTEN` events told to the derived registry
  (551a7a2); the draw read from the signature's last argument; `xr-warm`, which warms the driver
  cache with the core's own pipelines (every recorded pipeline, every core).

### 2026-12-11, ExecuteIndirect and pipelines (6d16f7c)

* **ExecuteIndirect, whole semantics.** A plain draw or indexed draw signature stays a native
  indirect draw (with its count buffer). Every other signature runs through
  `VK_EXT_device_generated_commands`: `indirect::program` maps each word of the core's push block
  to its source (base block from the list's roots, a raw command word, a root view address made a
  device address with the zero buffer for 0, groups x group size for threads in x), then vertex
  views, the index view (DXGI layout token) and the run arguments. `shaders/indirect.comp` writes
  the stream and min(count, max); `vkCmdExecuteGeneratedCommandsEXT` runs it. After it the push
  block, vertex and index buffers are written again before the next draw (their state is
  undefined after generated commands). Signatures with dispatch rays or a misplaced draw are
  refused whole and counted. Preprocess memory: size, alignment and memory type bits from the
  driver; per-worker rings by timeline value, no lock.
* **Bindings.** ash 0.38 predates the extension: `umem/tools/gen_vk_ext.py` generates
  `umem/src/vkext_dgc.rs` from Khronos vk.xml pinned by Vulkan-Docs commit and SHA-256 (another
  file is refused). It computes each structure's C layout from the registry and asserts it
  against rustc's `repr(C)` at compile time (32 layouts). Regenerate: download
  `https://raw.githubusercontent.com/KhronosGroup/Vulkan-Docs/<commit>/xml/vk.xml`, then
  `python tools/gen_vk_ext.py vk.xml VK_EXT_device_generated_commands src/vkext_dgc.rs` in umem.
* **Pipelines.** An Execute waits for the pipelines its lists set (`wait_pipelines`): no draw or
  dispatch is skipped while one builds; the wait is counted (`pipeline_waits`, `pipeline_wait_us`).
  Creation feedback counts cache hits and cold compiles. The cache is in 8 parts by shaders
  (`xuma-render-s<k>.pcache`), warmed by `boxon xuma-warm` (later `xuma warm`), as boxon.exe because
  the AMD driver keys entries by executable name, with the run's own translations database.
* **IGNORED.** The report sums every operation not run as asked (pending views, refused or failed
  ExecuteIndirect, ops without pipeline, target or buffer, list calls not handled, value waits not
  on the GPU, host words not served, fills without contents, ...). No result counts until it is 0.

### 2026-12-11, hardware RT of the core (3d578f5)

Written for the core, not ported from vkback's `hwrt` (lead: and complete what that one lacked):
* **Plan on the front, record on the workers.** `Rt::plan_build` / `plan_copy` run in list order
  in `prepare` (the identity map has one owner); a worker records the `RtRecord` at its place.
* **Inputs in one dispatch** (`shaders/rt_inputs.comp`): a jobs table, one invocation per
  element; indices 16/32/meshlet, every console vertex format (24-24-16 included), transforms,
  instances resolved against the sorted bottom-level table (rows named marked in a bitmap).
* **Fidelity for the lifted queries** (g2-ray-queries.md step 3): bottom levels with
  `ALLOW_DATA_ACCESS` (position fetch gives the title's vertices in its order, object space),
  geometry and primitive indices kept (empty geometries hold their place), instance words as the
  title wrote them. The interior lighting gap (STATE vk89) is to be measured against the console
  video once scenes reach interiors.
* **Books** (`rt_book.rs`, unit-tested): ownership by counts (names, holds by live top levels,
  last use); a top level keeps its snapshot until its build completed, then only the bottom
  levels its instances named; entries released once the GPU passed their empty publication (no
  F13); builds prepared whole before naming (a failed one names nothing).
* **Compaction**: compacted-size queries; the title's compacting copy and our own in-place
  compaction (unchanged for 64 rounds) by `COMPACT` copies; postbuild answers stay the console's.
* **Memory**: chunks with free lists; empty chunks given back under VRAM pressure.
* **Checks**: `xr-rt-probe` (ray hit with the title's indices and vertices; narrowing; a ray
  through a compacted copy); unresolved instances are rule 32 in STRICT; refusals in IGNORED.
* Not yet: refits (updates are built whole: correct, slower), measured against vkback's numbers.

### 2026-12-11 evening, device losses

* **Device losses (xr10-xr18).** Found with the Khronos validation layer (enabled per run): RT
  copy barriers named the stage of VK_KHR_ray_tracing_maintenance1 (not enabled), so they
  synchronised nothing (fixed, 5ebd61f). Losses continued; A/B: no compaction, title's only and
  ours only all clean, both together lost the device; full barriers changed nothing. An isolated
  probe (xr-rt-probe round 3) shows the driver compacts one source twice correctly: the cause is
  ours, under investigation (books audit XUMA_RT_AUDIT, breadcrumbs VKB_BREADCRUMB).
* **Console contracts now handled:** indirect argument types 100-109 (padding, descriptor table,
  DISPATCHX, DISPATCH_L2 parsed; the rest refused by number), RT instance builder hints
  (0x40/0x80/0xC0, other extensions' bits in Vulkan: masked), the console BVH header (flags
  BottomLevel, Offline, Compressed, Dehydrated, version; size (n + 1) x 64 bytes; 64-byte leaves;
  128-byte instances with the bottom-level pointer >> 8). Next: host structures from bottom
  levels the title loads already built; a translator bench for the 296 heuristic lifted loops.

### 2026-12-11 night, device losses resolved; every XOR mode addressed

* **Root cause of the device losses (xr19-xr28):** a title's compacting copy of a bottom level,
  alone in an RT record (no build, no inputs, no top-level table), never entered the tape: the
  front recorded RT work only when `inputs`, `builds` or `table` was non-empty. The destination
  was named and published, never written, and top-level builds that read it faulted. Fixed
  (61e9d7c: any non-empty record is recorded; test `a_compacting_copy_alone_is_recorded`). xr30:
  592 s, 200,654 executes, both compactions on, no loss (before: every such run lost the device).
  Real defects found on the way and kept fixed: copy barriers in the wrong stage, the reader value
  reserved before each submission, structures forgotten only on identity change, AABB inputs
  through the inputs pass, sync-validation fixes.
* **XOR swizzle modes (2341f57):** every 2D pipe/bank XOR mode (`_X`, `_T`, `VAR_*_X`) is now
  addressed with mips, array slices and block compression: one equation per console, mode and
  element size (100 tables from addrlib, the slice index is an input), the variable block being
  16 KiB per pipe (512 KiB on the Series X). Reference sizes and offsets of the console's layouts
  are regression tests (frame tiling). Before, only `SW_64KB_R_X` single-mip single-slice was
  addressed: XOR mip chains, arrays and the variable-block mode stayed unfilled.
