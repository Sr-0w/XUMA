# GPU -> GPU coherence audit (2026-12-06)

Independent audit, static analysis only (no build, no test, no run: a measurement run was in
progress). Question: does the architecture guarantee, by construction, that every GPU read sees the
GPU writes that must be visible to it, as on the console (the GPU reads title memory itself, one
physical identity per page, the title's barriers, waits and fences order its work, no derived
copy)? CPU->GPU, GPU->CPU, mappings and lifetimes are looked at only where they decide a GPU->GPU
answer.

Phase 1 (sections 1-6) was written from the code and the contract documents only, before the
observed anomalies and the run logs were read. Phase 2 is section 7.

## 1. Method

Read: `runtime/greenfield/vkback/src` (sync.rs, submit.rs, lib.rs op entry points, live.rs,
live/slots.rs, live/execpar.rs and execworker.rs for the sync carry, slotwrite.rs, slotstore.rs,
bufview.rs, exact.rs, twin.rs, texback.rs, texwatch.rs, refresh.rs, derived.rs, placed.rs,
srclife.rs, opwatch.rs, landing.rs, hwrt.rs, coherent.rs, draw.rs dispatch path, pipewait.rs),
`runtime/greenfield/umem/src` (derived.rs, binds.rs header, lib.rs `locate*`),
`runtime/crates/boxon-gpu-vk/src` (record.rs, descriptor/sync.rs, queue.rs, fence.rs headers),
`docs/xuma/CONTRACTS.md`, `ARCHITECTURE.md`, `memory-derived.md`, `memory-interfaces.md`,
`memory-ledger.md`, `memory-tests.md`.

Not read in depth (see section 6): `vkshader` (the translator: 60k lines; only its role is used),
`fill.rs` beyond the recording path, `imgmake.rs`, the PE side's `watch.rs`/`resource.rs`,
`boxon-hle`.

For each GPU write path the questions were: where the authoritative bytes live; at which **queue
position** (order of execution on the one Vulkan queue) the write and each of its consumers run;
which derived object stands between them and what brings it up to date; which Vulkan dependency
orders them; whether the access can escape the renderer's tracking; what STRICT says when it goes
wrong.

Terms. *Stream position*: the title's event number (`cur_seq`, `tick`). *Queue position*:
(submission serial, place in that submission's command order). *Batch*: the lists recorded between
two submissions. *Setup*: the renderer's own command buffer that `submit` puts **ahead** of the
batch (lib.rs `record_setup` 1301, `submit` 3159-3166, submit.rs `take_setup` 62).

## 2. Map of GPU write paths and their consumers

| # | Write path | Authority | Reaches consumers by | Derived objects in between | Order / visibility |
|---|---|---|---|---|---|
| W1 | Shader stores into buffers: by address (title window, `bias + a`), root views, aligned buffer views (table or indexed slot) | the title page (in place) | the same page through the window, for every consumer that also reads in place | none for in-place readers; **texture copies, exact homes, clamp records, RT prep inputs** made from those bytes | title barrier / list start -> `need_barrier` (lib.rs 2617-2645, 3126); narrow scopes (sync.rs 40-108) |
| W2 | Shader stores through unaligned unordered buffer views | exact home (a copy) during the op, title page after `exact_write_back` (exact.rs 441) | write-back after each op (opwatch.rs 10) | the home and its snapshot | full barriers around copy and write-back |
| W3 | Shader stores into unordered colour textures (copies) | the image (`gpu_ahead`) | same image through the same resource id or an identical placed description (`alias_at`, placed.rs 25) | title memory is behind; written back only for 4 kinds (texback.rs 47) | title barriers |
| W4 | Shader stores into a depth texture's plane (unordered view) | the colour twin until `twin_bring`/`twins_to_depth` (twin.rs 185, 259) | copies twin<->depth at slot-read hooks and at list end | the twin | full barriers around the copies |
| W5 | Render target / depth draws, clears | the image | same image | title memory behind; twins behind (`depth_written`) | attachment tracking (`att_written`, sync.rs 232-255), title barriers |
| W6 | Title copies: CopyBufferRegion / CopyMemory (memory to memory) | the title page | in place | texture copies over the destination are told at the **next** Execute (derived.rs 233, `wrote_at`) | `op: copy` is bracketed by barriers (sync.rs 150-156) |
| W7 | Title copies texture<->texture, resolve, buffer->texture, texture->buffer (read-back in place) | image / title page | same image / in place | twins (`twin_copy_use`), copies over a read-back destination told at the next Execute | `op: copy` |
| W8 | Labels, query resolves, timestamps into title memory | title page | in place | as W6 | `op: copy` |
| W9 | Renderer's own writes: texture fills (title memory -> image, in setup), write-backs (image -> title memory, at list end), twin copies, exact copies, clamp records (title memory -> scratch), slot updates, RT preps/builds | per object | see findings | all of them are derived reads or writes placed by the renderer | setup: one barrier before and after; in-line ones: `barrier_all` |
| W10 | RT: bottom/top-level builds from title memory through the window | host structure (derived, keyed by console address) | top-level table (`hwrt_publish_tops`) | host structures, instance table, prep leases | `barrier_all` around preps and builds (hwrt.rs 667-704) |
| W11 | Cross-queue / cross-submission | — | one Vulkan queue, submissions in the order the renderer handles the title's events; queue waits and value waits hold parts (`held`, live.rs 970) | — | timeline serial per submission; binds ordered by umem |

What is sound by construction (kept): buffers, root views, vertex/index buffers, aligned views and
by-address accesses all read and write the one page through the title window (C1/C2 hold for them;
aliases bind the same memory, so two virtual addresses of one page are coherent for W1); every
image stays in `GENERAL`, so no layout state can be wrong; `op: copy` and every renderer-own copy
are bracketed by full barriers; a list start is a barrier point, which covers D3D12's implicit
promotion/decay across lists; draws to one attachment are ordered (`att_written`); the slot store
removes descriptor rewrites under work in flight (C4); sparse unbinds wait for submitted readers
(binds.rs); RT builds are recorded at the title's list position with their inputs registered.

## 3. Findings

Severity: P0 = wrong results in the common path, demonstrated; P1 = a hole in the guarantee whose
mechanism is demonstrated in the code and whose trigger is plausible; P2 = hole with a narrower or
less likely trigger, or silent in STRICT; P3 = cost or hygiene. "Demonstrated mechanism" means the
code path exists as described; whether the title takes it could not be established statically
(section 6). No P0 is claimed: no run was allowed, and no finding could be shown to fire.

### P1-A. A texture fill is recorded ahead of GPU writes of its source made earlier in the same batch, and the registry then counts those writes as the copy's past
* **Where**: vkback lib.rs `record_setup` 1301-1329 and `submit` 3159-3166 (setup spliced first);
  fill.rs `gpu_fill_submit` 654-668; derived.rs `derived_register` 110-115, `derived_gpu_wrote`
  233-236; umem derived.rs `register_with` 285-288 (`advance` first), `advance` 329-349.
* **Contract**: C8.2/C8.4 (and C3). C8.4 speaks of the write's *stream position*; nothing defines
  the fill's *queue position*.
* **Mechanism**: fills read title memory on the GPU, in the setup command buffer, which runs
  before every list of the batch. A GPU write of that memory recorded earlier in the batch (W6:
  CopyMemory/CopyBufferRegion; W8: label; W7: read-back; W9: another texture's write-back or an
  exact write-back; and W1, which is not reported at all) runs **after** the fill. The write was
  reported at its own event (`wrote_at(.., cur_seq, ..)`); a copy registered after it calls
  `advance(cur_seq)` first, so the write is applied before the object exists and is never told to
  it. The copy holds the bytes from before the write until some later write is reported.
  For a copy that already existed, the write is told only at the next `derived_reach` (next
  Execute): ops of the same Execute after the write sample the old contents, and
  `derived_check_stale_uses` (live.rs 704) has already run for that Execute.
* **Scenario**: one list: `CopyMemory(B <- A, n)` (the title moves tiled texels on the GPU), then a
  draw whose table slot shows a placed texture at `B` for the first time. The fill of `B` is in
  setup, the copy in the list: the image holds what `B` held before.
* **Kind**: demonstrated mechanism; trigger not established.
* **Consequences**: fidelity (a texture one Execute late, or stale until rewritten: wrong or
  uninitialised texels). Silent in STRICT.
* **Correction**: give every derived read a queue position (C9 below). A fill whose source bytes
  have a GPU write recorded in the open batch is recorded in line at its consumer's position (the
  list's command buffer, behind a barrier), not in setup; the registry orders reported GPU writes
  and registrations by queue position, so a write that runs after a fill is in that object's
  future. No extra wait, no global sync.
* **Test** (production paths, `memory_contracts.rs` rig): fill pattern P1 at A and P0 at B; one
  Execute with one list: `copy_memory(B, A)`, then a slot write of a placed texture at B and a draw
  that samples it into a target; read the target back: must be P1. Variant with the copy existing
  before the Execute.

### P1-B. A GPU-written texture exists only in its copy: every consumer that names the same bytes by another identity reads title memory that the GPU never wrote
* **Where**: placed.rs `alias_at` 25-34 (same size, levels, texel width, `!t.depth`, one id per
  address in `targets_at`: imgmake.rs `target_at` 288); texback.rs `KINDS` 47 and `wanted` 97
  (write-back for 4 (width, height, format) kinds only); slotwrite.rs 413-432 (alias or own copy).
* **Contract**: C1 (listed gap "texture arena copies, depth twins"), C3 (listed gap), C8.7 (lists
  only the opposite direction: a raw copy *into* such a texture).
* **Mechanism**: render targets, depth and unordered textures are images of ours; their title
  memory keeps what it held. Consumers that reach the image: the same resource id, or a placed view
  with an identical shape and texel width over a **colour** target at the **same address**.
  Consumers that do not, and read stale or never-written bytes: a placed view of another format
  width, level count or size; any placed view over a **depth** target; a view at another virtual
  alias of the same physical pages; a buffer view, a by-address load, a `CopyBufferRegion` /
  `CopyMemory` source or an RT input over the texture's memory; a second GPU-written resource at the
  same address (`targets_at` keeps the last one registered, also at address 0: lib.rs counters
  `at_zero`), where the view shows whichever target registered last.
* **Scenario**: a compute pass stores into unordered texture T (not one of the 4 kinds); a later
  pass samples the same memory through a placed view with one level fewer. On the console it reads
  the compute's texels; here a copy filled from title memory (the bytes before the first GPU
  write). Same with a colour view placed over a depth target.
* **Kind**: demonstrated mechanism (a design property); which of these identities the title uses
  is not established.
* **Consequences**: fidelity (stale, zero or uninitialised reads; a pass missing its input).
  Silent in STRICT (no check that a copy made over the memory of a GPU-written texture is a second
  holder).
* **Correction**: one authority per byte range at each queue position: the registry already knows
  the objects over a page through every view; a copy made over bytes whose authority is another
  object's image (same backing, any address, any description) is either a view of that image
  (formats that Vulkan can view), or is filled **from the image** at its consumer's position
  (a GPU copy between two holders, the temporary copy the format strictly needs), or the access is
  a rule-32 error. The target is the listed C1 direction: GPU-written textures in their pages where
  the console layout can be an image in place.
* **Test**: target T at A written by a draw; in the next list a placed view at A with (a) another
  format of another width, (b) fewer levels, (c) the address of a second view of the same page,
  (d) a buffer view over A read by a compute pass; each consumer must read the draw's texels or
  raise a rule-32 error; today none does either.

### P1-C. A descriptor slot written twice inside one submission shows its last content to every op of that submission
* **Where**: slotstore.rs module text 11-21 and `gather`/`record` 307-436 (one update at the head
  of each submission); slotwrite.rs `write_slot` 194-202 and `begin_fast_slot` 668-675 (the
  read-then-write conflict test exists only for `precise && !direct`); lib.rs field text 594
  ("descriptor writes then also change what earlier recorded ops see").
* **Contract**: C4 (as rewritten by the slot store), C7; none states which words an op reads.
* **Mechanism**: the PE side sends each list call with the slot words *as that call read them*
  (record.rs 9-14). In direct mode a slot write goes into the host store; the device's buffers
  change once, at the head of the submission. If two calls of one batch read the same slot with
  different words, the first op executes with the second op's descriptor. The staged mode started a
  new epoch for this (`conflict`); direct mode has no counterpart and no error.
* **Scenario**: one Execute; draw 1 reads table slot S showing texture X; the title rewrites S to
  texture Y (a ring of per-draw table slots that wraps, or a slot reused between two lists of the
  same Execute); draw 2 reads S. Both draws sample Y.
* **Kind**: demonstrated mechanism; whether the title rewrites a slot it already used within one
  Execute is not established.
* **Consequences**: fidelity (a draw with another draw's texture, buffer or sampler); stability
  when the later content is null or a buffer view of another size. Silent in STRICT.
* **Correction**: the store keeps, per batch, the set of slots read by a recorded op (one bit per
  slot, the dirty-bit structure it already has); a write to such a slot with other words closes the
  batch's slot scope: the following ops get a slot update of their own at that queue position
  (a second update command buffer inside the submission, with the barriers the update already
  has). Counted; no per-op cost when the title does not do it.
* **Test**: `memory_contracts.rs` rig, one Execute, two draws into two targets reading slot S with
  words for X then Y; read both targets back: the first must hold X's texels.

### P1-D. ExecuteIndirect arguments are a derived copy made at a hoisted position; only root unordered views are checked for a later writer
* **Where**: sync.rs `clamp_prologue` 411-446, `split_clamp_prologue` 384-398, `pro_uav_overlaps`
  374-379, `close_clamps` 499-541; lib.rs `execute_indirect` 2753-2872 (direct branch 2822-2833);
  draw.rs `record_pro_root_uavs` 14-29.
* **Contract**: C6 ("barriers inside a list follow the title's"); none for the clamp.
* **Mechanism**: every indirect op runs from a clamped record in scratch, written by a compute
  dispatch that reads the title's record. In direct mode the first clamp of an epoch opens a
  prologue at that position and every later clamp of the epoch is put into the **same** prologue,
  i.e. before the ops recorded between. A later writer of the arguments is detected only if it
  binds them as a **root** unordered view (`pro_root_uavs`); a store through a table or indexed
  unordered view, or by address, is not. The justification is D3D12's state rule (a transition to
  INDIRECT_ARGUMENT is a barrier point); on the console the record is plain memory read at
  execution, and a title that leaves that transition out is correct there. `VKB_CLAMP_VERIFY` is a
  diagnostic and limited to the root-view case.
* **Scenario**: epoch: indirect draw 1; cull dispatch storing draw 2's arguments through a table
  unordered view; indirect draw 2, no title barrier between. Draw 2 runs with the arguments as they
  were before the cull (the previous frame's, or zeros).
* **Kind**: demonstrated mechanism; trigger not established (it needs the title to omit a barrier
  the console does not need).
* **Consequences**: fidelity (missing or surplus geometry, a frame late), stability if stale
  arguments exceed what the clamp bounds. Silent in STRICT (a `note`, lib.rs 2826).
* **Correction**: the clamp is a consumer-side read: its queue position is its own op's unless the
  renderer can prove no writer of the record lies between. The proof needs the writers: the
  translator's reflection of each program's unordered and by-address stores (the same reflection
  C8's gap asks for). With it: keep the shared prologue when no program of the epoch can store
  (most draws), split otherwise. Without it the hoist is an optimisation with an unproven
  precondition.
* **Test**: one list, no barrier: dispatch A stores record R1 (count 3) for indirect draw 1; draw
  1; dispatch B stores R2 (count 5) through a table unordered view over a buffer that held count 0;
  indirect draw 2 into a counting target; expected 5 primitives, today 0.

### P1-E. Slots read by a computed index carry no per-op hook: exact homes are never copied again, depth twins and write-backs are not driven
* **Where**: slotwrite.rs `slot_read_hooks` 127-144 and `slot_read_at` 169-191 (`if
  self.index_slots { return }`); live.rs 692-698 (index slots handled once per Execute, before the
  lists); exact.rs `read` 116-124, `take_due` 152-165, `stale` 178-182; twin.rs `twin_read` 165-180;
  texback.rs `texback_read` 157-168. The compensation that exists covers one case only:
  texwatch.rs `unordered_unhooked`/`unordered_named`/`submitted` 80-85, 309-314.
* **Contract**: C8 (the registry tells an exact home it is stale: derived.rs 390-395), C1 (twins).
* **Mechanism**: three derived objects are kept in step by "an op reads this slot" events. Those
  events exist only for slots a list call's table names. A slot the shaders reach by a computed
  heap index (slotstore.rs 26-27: material textures are read that way) is seen once, at the
  Execute that brings its words, with the hooks off.
  (a) *Exact home* (unaligned buffer view): copied once after its slot write (`exact_view` ->
  `read`). Afterwards `stale_all`/`stale` only mark it; a copy is made only when a hook calls
  `read`. With unchanged words and no table read it keeps its first bytes whatever the CPU,
  DirectStorage or the GPU writes later.
  (b) *Depth twin*: an indexed unordered view never marks the twin used or newer, so the plane
  written by shaders never goes back to the depth texture, and an indexed read of the twin after
  draws wrote depth reads the old plane; an indexed shader view of the depth texture is not brought
  up to date from a newer twin within the list.
  (c) *Write-back kinds*: an indexed unordered store into one of the 4 kinds is not written back.
* **Scenario** (a): the title writes a view record for a 16-bit index stream at an address ending
  in 2 into its heap, the stream's bytes arrive afterwards (streaming), the mesh shader reaches
  the slot by index. The home holds the bytes from before the stream arrived for as long as the
  words stay.
* **Kind**: demonstrated mechanism; whether such views are reached by index only is not
  established (the comment in exact.rs names mesh shaders reading through the raw twin).
* **Consequences**: fidelity (wrong indices or vertices: broken or missing geometry; stale tiled
  lighting classes); silent in STRICT.
* **Correction**: a derived object's upkeep must not depend on an event that some access paths do
  not produce. Exact homes: the home is refreshed at the next barrier point after the registry
  told it (content version, C8.4), whoever reads it; twins and write-backs: either the translator's
  reflection says which programs can store through an indexed unordered slot (then the op is
  known), or the object is treated like the unhooked colour copies already are (any submission may
  have written it), which is the existing rule made uniform.
* **Test**: slot S (index slot, never in a table) shows an unaligned view over bytes B0; draw
  through index reads B0; CPU rewrites the bytes to B1 with a C8 report; next Execute's indexed
  read must see B1.

### P2-F. Waits are given up at a present without a rule-32 error
* **Where**: live.rs `release` 970-1084: `Held::Wait` is ready when `all` (1011); a `Held::Part`
  whose value wait is not met runs "on" at a present with a log line for the first 8 (1003-1009,
  1043-1048); `Call::Present` 783-788; `value_met` 890-911 (an unreadable value counts as met,
  with a rule-32 error).
* **Contract**: C6, C5 (order of submissions).
* **Mechanism**: a queue held behind a fence wait or a memory-value wait is released at the next
  Present whatever it waits for. If the signalling work is submitted after that Present, the
  waiting queue's lists execute before the work they were ordered behind. For fence waits nothing
  is logged; for value waits a log line, not `fail`.
* **Kind**: plausible risk (the counter `wait_stats.1` says how often; not read in phase 1).
* **Consequences**: a consumer runs before its producer (stale input for one frame); invisible in
  STRICT.
* **Correction**: a wait is a dependency; it ends when its condition holds or as a rule-32 error.
  If the console really drops waits at a frame boundary, that is a console-semantics fact to
  establish and write into C6; otherwise the release at Present goes.
* **Test**: queue B: Wait(F, 1), Execute(reads buffer X); Present; queue A: Execute(writes X),
  Signal(F, 1). B's read must see A's write, or the run must say so.

### P2-G. Stores by the title's shaders into title memory are not reported to the derived registry (C8 gap, wider than listed)
* **Where**: CONTRACTS.md C8 "Gaps (today)" (unordered buffer views); the same holds for by-address
  stores and root unordered views: no call to `derived_gpu_wrote` from `draw_call`/`dispatch_call`.
* **Mechanism**: a texture copy (not GPU-written by description) or a clamp record made from bytes
  a shader stores into is never told. Exact homes are saved by the per-epoch copy when hooked
  (P1-E when not). RT inputs are read at the build's position, in order.
* **Scenario**: a compute pass generates a table or a small texture's texels into a buffer through
  an unordered buffer view; a placed texture view over the same bytes samples it.
* **Kind**: listed gap; the by-address and root-view writers are not in the list.
* **Correction**: the translator's store reflection per program (unordered slots, root views,
  by-address roots) gives the op's possible destinations; reported at the op's queue position.

### P2-H. Hardware RT: three silent losses
* **Where**: hwrt.rs `hwrt_copy` 1029-1034 (`copy_missing`: a copy whose source has no host
  structure is counted and dropped); host structures are keyed by console address and
  `copy_memory_range` (opwatch.rs 74-95) does not move them, so a structure the title relocates
  with a raw memory copy has none at its new address; `hwrt_plan` (746-790) resolves instances
  through the table at prep time and an instance whose address has no host structure becomes
  inactive without a count that STRICT sees.
* **Contract**: C5 (RT structures), C7 (heap RTAS); "translate, don't fake" rule 3.
* **Kind**: plausible risk (pass E is unfinished; RT runs are not the default).
* **Consequences**: geometry missing from reflections, shadows or GI; silent.
* **Correction**: a missing source and an unresolved instance are rule-32 errors; a raw copy whose
  source range holds a registered RT structure moves the registration (the registry knows the
  objects over the source range).

### P2-I. Device-scope coherence inside one dispatch was proven on another card and driver
* **Where**: coherent.rs 1-43 (RX 9070 XT, RADV; the argument is about GFX12 cache scopes and
  Mesa's handling of `Volatile`).
* **Mechanism**: the title's structure builder relies on stores of one wave being visible to other
  waves of the same dispatch. On the target (RX 7800 XT, AMD's Windows driver) neither the need
  nor the effect of the `Volatile` mark is established in the code or the contracts.
* **Kind**: hypothesis. **Test**: `vk-scopetest` on the target card and driver.

### P3-J. Work done with no consumer, and conservative marks that hide what is known
* twin.rs 165-173: every read of a twin slot marks the twin written; `twins_to_depth` copies the
  whole plane back at each list end. texback.rs 37-40, 157-168: by kind, a slot read counts as a
  write, a write-back per list. texwatch.rs 309-314: every submission marks every unhooked
  unordered copy ahead. exact.rs 441-467: a write-back dispatch after **each op** for every
  unordered home copied in the epoch. All four stand in for the missing store reflection (P2-G);
  with it they become exact.
* pipewait.rs 290-299: a draw or dispatch given up after 60 s is a `note`, not a rule-32 error
  (a dropped compute pass is a missing GPU write).
* live.rs 699, 731-733: `dropped_lists` under lag is dead in the game (`lag_limit = u64::MAX`,
  vkback-bridge lib.rs 541) and should go, or be a rule-32 error.
* lib.rs 2734-2738 (indirect DispatchMeshX), 2760-2762 (`max != 1`), 3055-3058 (depth or
  mixed-format resolve): dropped or reduced work, each a rule-32 error already (sound: said aloud).

### Checked and found sound (no finding)
* Narrow barriers (sync.rs): a scope deferred for one stage class is carried in `pending` until
  an op of that class or a full barrier; mesh and task stages are inside `ALL_GRAPHICS`; indirect
  reads go through scratch behind `clamp_barrier`. The source/destination masks cover the accesses
  the ops make. Not checked against the driver.
* List starts are barrier points in direct mode (lib.rs 3122-3127) and for parallel workers
  (execworker.rs `need_barrier: true`): implicit state decay across lists is covered.
* Read-only to read-only transitions and BEGIN_ONLY halves are skipped (lib.rs 2617-2637): no
  write to order.
* Setup's fills of one image are ordered among themselves (fill.rs 679-698).
* GPU->CPU: write-back at list end is inside the list's submission, before its fences.

## 4. Contract assessment

| Topic | Contracts | Status |
|---|---|---|
| Identity of buffer memory seen by the GPU | C1, C2 | covered and implemented (window, BDA) |
| GPU-written textures as copies | C1 gap, C3 gap, C8.7 | (c) incomplete: one direction of one case is listed (P1-B) |
| Reported writes -> derived copies | C8.2-C8.4 | (a) wrongly implemented for same-batch GPU writes: stream position is used where queue position decides (P1-A); (b) not tested for that case |
| Shader stores as writers | C8 gap | (c) incomplete (P2-G) |
| Barriers, visibility | C6 | (c) ambiguous: "follow the title's" does not say what the renderer's own hoisted reads may assume (P1-D), nor that D3D12 state rules are a valid proxy for console semantics |
| Descriptor read by an op | C4, C7 | (d) absent: no statement of which words an op reads, per op or per submission (P1-C) |
| Accesses the renderer cannot attribute to an op | — | (d) absent (P1-E) |
| Order across queues, waits | C5, C6 | (c) incomplete: release at Present is not in any contract (P2-F) |
| RT structures as derived objects | C0, C5, C7 | (b) insufficiently tested, three silent paths (P2-H) |
| Coherence inside a dispatch | C6 (`coherent.rs`) | (b) not tested on the target (P2-I) |

C0-C8 do not cover GPU->GPU coherence. C8 answers "is this copy made from these bytes" along the
title's **stream**; C6 names the primitives. Nothing owns the **queue order**: where each read and
write the renderer records, its own included, executes relative to the others. Every P1 above is
a derived read or a descriptor placed at a queue position that no contract fixes. Extending C8
would mix two axes (content version, execution order) under one owner that cannot check the second
(umem knows nothing of command buffers). A new contract is needed; C8 keeps content and gets its
positions from it.

### Proposed C9. GPU -> GPU order and visibility

* **Definition.** Every access the renderer records has a *queue position* `q = (serial, index)`:
  the title's ops (draw, dispatch, copy, clear, resolve, label, build) and the renderer's own
  (fill, write-back, twin copy, exact copy and write-back, clamp, slot update, RT prep). For a
  title op `O`, `s(O)` is its stream position. *Source* of a derived object: the title bytes or
  the image it is made from.
* **Invariants.**
  1. *Order.* For ops A, B of one title queue, `s(A) < s(B)` implies `q(A) < q(B)`. Across title
     queues `q` respects every dependency the title expressed (queue waits, value waits,
     queue-ordered page-mapping copies). A dependency ends when it holds, or as a rule-32 error;
     never at a frame boundary.
  2. *Derived reads sit at their consumer.* A renderer-own read that makes derived object D for
     consumer C has `q(W) < q(read) <= q(C)` for every write W of D's source, by any path, with
     `s(W) < s(C)`. Hoisting a read ahead of ops recorded before C is allowed only with a proof
     that none of them writes the source (the writer set of each op is known: 5).
  3. *One authority per byte at each queue position.* For every byte of title memory that a
     GPU-written object covers, either the page or exactly one image holds the newest value at a
     given `q`. A consumer that reaches the byte by any identity (resource, placed description,
     alias address, buffer view, raw copy, by-address load, RT input) reads the authority, through
     a view of it or through a copy made from it at 2's position; otherwise the access is a rule-32
     error.
  4. *Descriptors.* An op executes with the descriptors its own record-time words named. A slot
     whose words change after an op of the open batch read it takes its new content at a queue
     position behind that op.
  5. *Writers are known.* For every program, the set of destinations it can store to (unordered
     slots by table or index, root views, by-address roots) comes from the translator's reflection
     and is the op's writer set; an op whose writer set is unknown is treated as writing every
     source it could reach, and that is counted. Tracking never depends on an event some access
     paths do not produce (indexed slots).
  6. *Visibility.* Between a write and a dependent read that the title ordered (a barrier, a list
     boundary, a submission, a wait) and between any renderer-own read or write and its neighbours,
     a Vulkan dependency covers the stages and accesses of both. Where the title gives no ordering
     and the console gives none either, none is added.
  7. *Nothing silent.* Work left out, reordered against 1, or a read that breaks 2-4 is a rule-32
     error.
* **Owner.** vkback, one module for queue order (today spread over sync.rs, submit.rs, lib.rs
  `record_setup`, live.rs `release`): it assigns `q`, places renderer-own work, owns the batch's
  read and write sets. Consumers: the derived owners (fills, twins, exact homes, texback, hwrt),
  the slot store, the clamp.
* **Interactions.** C0/C5: a mapping change keeps its queue position (unchanged). C1: 3 is the
  GPU-side statement of "one identity"; where a copy stays, 3 says who is the authority. C3: fences
  and labels signal after the `q` of what they cover (unchanged). C4: lifetimes are by serial
  (unchanged); 4 adds content at the op. C6: keeps the primitives and the device-scope rule; its
  sentence "barriers inside a list follow the title's" is replaced by 6. C7: the translator
  provides 5's reflection (one more convention row). C8: unchanged in what it defines; "stream
  position" in C8.2 and C8.4 becomes "queue position (C9)" for writes made by GPU work, and
  `umem::derived` receives `q` with each GPU-side report and registration; C8.7 is restated by 3.
* **Validation.** The synthetic tests described under P1-A to P1-E and P2-F (production entry
  points of `VulkanBackend`, the `memory_contracts.rs` rig); a run-time check in STRICT: at each
  submission, for every derived object used by an op of the batch, no write of its source in the
  batch's write sets lies between its read and that op (sets are per batch, bounded; no permanent
  trace).

## 5. Verdict (phase 1)

**FAIL** for GPU->GPU coherence as a guarantee. The in-place paths (buffers, views, by-address
accesses, vertex/index data, read-backs) are coherent by construction and should be kept. The
guarantee fails wherever a derived object or a descriptor stands between a GPU write and a GPU
read: its place in the queue order is decided by convenience (setup ahead of the batch, one clamp
prologue per epoch, one slot update per submission, hooks on table reads) and not by the
dependency, and none of the five P1 mechanisms raises a rule-32 error. Whether the title triggers
them is a separate question that static analysis cannot answer.

## 6. What could not be established statically

* Whether the title: omits barriers the console does not need (P1-D, exact homes' epoch rule);
  rewrites a slot inside one Execute after using it (P1-C); reaches unaligned views, depth-plane
  unordered views or write-back kinds by computed index only (P1-E); names GPU-written memory
  through a second description, alias or buffer view (P1-B); moves texels or RT structures with raw
  GPU copies (P1-A, P2-H); has waits that cross a present (P2-F).
* What the console does with descriptors: read at record time per call (the PE side's event format
  assumes it) or at execution.
* The translator (`vkshader`): how stores, atomics and image stores are emitted, whether every
  store path goes through the window, and whether a store reflection per program exists already.
* The AMD Windows driver: whether a memory barrier with a narrowed destination stage is honoured as
  written for sparse buffers; what `Volatile` selects (P2-I).
* Equivalence of the parallel recording path (execpar/execworker) with the serial one beyond the
  sync carry (its exact-copy path and unordered homes were read only in part).
* The PE side (`boxon-gpu-vk`): which slot reads it leaves out (`DEDUPED`), whether a table read is
  sent for every op.
* Counters that would size the findings (`wait_stats`, `at_zero`, `copy_missing`, clamp notes,
  exact copies per epoch): they are in run logs, closed in phase 1.

## 7. Phase 2: confrontation with the observed anomalies

Read after the phase-1 commit (c3aef721): `gpu-coherence-audit/observed-anomalies.md`, `STATE.md`,
`remediation.md`, `runs/2026-12-05-night.md` (vk174-vk192), `water-differential.md`,
`docs/victory/fidelity/anomalies.md`, `docs/victory/runs/2026-11-27.md`. Phase-1 text above is
unchanged; corrections are the amendments of 7.1. No link below is established: each is a
candidate with the evidence that would confirm or refute it. Confidence: *medium* = the finding's
mechanism produces this picture and something in the logs or the history points the same way;
*low* = the mechanism could produce it, nothing else supports it; *none* = no finding of this
audit applies.

### 7.1 Amendments to phase 1

* **A1 (new, P1-K, a case of P1-B found while reading the porcelain history).** A copy that is
  ahead of its title memory can be refilled or replaced from title memory without the authority
  test. placed.rs `hold_lower` 157-236: when a view of a placed texture starts at a lower level
  than the copy holds, the copy is either dropped and made again with more levels (198-206), or
  filled again through `upload` (213-231); neither asks `gpu_ahead`, and fill.rs `upload` 147 has
  no such test (only `refresh_dirty`, refresh.rs 173, and `evictable`, lib.rs 2094, have it).
  The description must be a title-filled one (`r[12] & 7 == 0`), but such textures are GPU copy
  destinations in volume (the census note "first GPU copy into a texture filled from title memory"
  counts 16,800-18,600 per run, water-differential.md section 2). The GPU-copied levels are
  replaced by what title memory holds. Same for `supersede_placed` (placed.rs 65-99), which
  destroys an ahead copy when a view of another length is placed at its address. Demonstrated
  mechanism; silent in STRICT. Correction: C9.3 (the image is the authority of those levels: a
  copy with more levels takes them from the image, at that queue position). Test: fill a placed
  texture held from level 2, GPU-copy a pattern into level 2, write a view from level 0, sample
  level 2: must be the pattern.
* **A2 (P2-H, wider).** Host RT structures are keyed by the console structure's *virtual* address
  and forgotten when that address shows other pages (hwrt.rs `forget` 390; derived.rs 448-454).
  A structure whose pages the title shows at another address (no rebuild is needed on the console:
  the bytes are the structure) has no host structure there. The run notes count 3,175 to 3,995
  structures forgotten per run. Whether the title names them again at a new address is not
  established. Identity should be the pages (the ledger's page numbers), not the address.
* **A3 (P2-F, narrower).** memory-architecture-study.md 2.8 reports "value waits forced 0" in
  vk135-vk140: the value-wait branch did not fire in those runs. The fence-wait branch
  (`Held::Wait` released at a present) has no counter, so nothing is known about it.
* **A4 (P1-C, context).** remediation step 4 / P1-10 is the slot store; before it, slot writes
  reached the device's buffers at once (167,702 of 186,484 vkback-made rewrites with a submission
  in flight in vk171, remade.rs). P1-C is what remains of that class after P1-10: within one
  batch. vk190 and vk191 are the first runs with the store.
* **A5 (P3-J, confirmed in volume).** vk159: 1,600 barriers per frame, sync 17 % of GPU time,
  copies 6-11 % (STATE.md): the cost side of the conservative marks listed in P3-J is measured;
  how much of it has no consumer is not.

### 7.2 Anomaly by anomaly

| Anomaly | Candidate findings | Confidence | What would confirm / refute |
|---|---|---|---|
| Headless characters (skin mesh not drawn or black; intermittent; D3D12 path and XUMA) | **P1-C** (the skinning dispatch or the skin draw executes with another op's descriptor; before P1-10 and on the D3D12 path the same class was timing-dependent: slot writes under work in flight, A4). **P1-E(a)** (a mesh shader's unaligned stream read by index keeps its first bytes; exact.rs names mesh shaders as the users of such views). **P1-D** (the skin's G-buffer is one indirect mesh draw, victory runs 2026-11-27: arguments read before their writer). | low to medium for P1-C; low for P1-E and P1-D | P1-C: a counter in the slot store of slot writes with other words after an op of the open batch read the slot, with the pipeline of both ops; 0 over a run with the anomaly refutes it. vk193 (store reverted) with the anomaly present refutes the store itself but not the class. P1-E: per exact home, registry `stale` marks not followed by a copy, and whether its slot is ever read by a table; P1-D: `VKB_CLAMP_VERIFY` extended to every indirect op (compare the record at the op with the clamp's copy). Against a single renderer cause: the anomaly exists on two backends that share only the PE side and the translator; a capture of one bad frame (the deformed vertex buffer's bytes at the draw) separates "vertices not written" from "written, not read" |
| The same run's crash on garbage pointers (vk190, vk191 at 80-98 s) | P1-C with an unordered buffer view (a store through another op's view lands in memory that is not the skin's) would give both pictures at once | low; vk192 (store on, hardware RT) has neither | the same counter, restricted to unordered views; `VKB_CPU_SPACE_WRITES` on the crashing pages |
| Indoor shadow flicker (vk192, hardware RT) | **P2-H + A2** (instances that resolve to no host bottom level, structures forgotten when their address shows other pages, copies of a missing source: rays miss where a caster was) ; P1-C for the top-level table is unlikely (the table is written in command order, not through the store) | low to medium | per top-level build: instances resolved (the prep's `used` bitmap) against instances given, `copy_missing`, `forgotten`, `bound_missing` per frame, correlated with the flicker frames; vk193 (store reverted) still flickering clears P1-10 |
| RT / indirect light flicker (history, Victory; gone when title memory was committed whole) | none: a mapping fault (GPU reads through views of pages that were reserved, not committed), C0/C1 territory | none | — |
| Water absent (intermittent, decided when the boat scene opens) | **P1-B** (a consumer of the simulation's maps through another description or a buffer view reads title memory; the height map's chain passes through a read-back program); **P1-A** (a copy over memory a write-back of the same batch wrote is one Execute late, or stale for good if made in that batch); **P1-E(c)** (a store into a written-back kind through an indexed view is not written back). water-differential.md's H1 (CPU stores) is CPU->GPU and is not this audit's. | low for each; P2-F is weakened by A3 (0 forced value waits in runs without water) | water-differential's H2 peek (`BOXON_PEEK` on the height map) placed against these: map right and water absent points downstream (P1-B/P1-A readers); a per-texture line "copy made or filled while a GPU write of its source is recorded in the open batch" (P1-A's condition) at F..F+60 frames in a run with and one without water; a list of placed views created over the address range of a GPU-written texture with another description (P1-B's condition): empty in both kinds of run refutes both |
| Late LODs, low-poly meshes, a bridge missing (at cuts) | **P1-B on the GPU->CPU side**: only 4 texture kinds are written back; if the title's streaming or LOD feedback is another GPU-written texture or one written through an indexed view, its CPU reads stale memory. P1-D (arguments one position early) gives one frame, not "a while". The measured part of the picture is CPU cost at cuts (pass B), not coherence. | low | `BOXON_READ_WATCH` over a cut: title CPU reads of memory whose copy is ahead and is not a written-back kind (a non-empty list confirms the class); DirectStorage latency is already excluded (vk179) |
| Black flash (every texture black for a fraction of a second; vk187) | none of the GPU->GPU findings; vk187 predates the slot store, when a slot showing an image made under work in flight was held null (`hold_new`, removed by P1-10): a C4 lifecycle event | none (the nearest is P1-C's class, already changed by P1-10) | `XUMA_TEXPATH=1 XUMA_MATTRACK=1` on those scenes, with the store on: null slots per frame at the flash |
| Porcelain skin (history, Victory) | **A1 / P1-B**: the Victory analysis of the time reads "a texture made again later is filled from title memory, but what the GPU produced into it is not replayed", and counted 4,907 host copies replaced by ones with more levels; vkback's `hold_lower` is that path and has no authority test | medium for the class; not observed on XUMA | a counter in `hold_lower`/`upload`/`supersede_placed` of copies that were `gpu_ahead` when replaced or refilled; A1's synthetic test |

### 7.3 One gap behind several anomalies?

Three of the anomalies (porcelain skin, water, late LODs) have a candidate in the same gap: a
GPU-written texture is a second holder beside its page, and every path that reaches the bytes
another way (another description, a refill, a replacement, the CPU outside the 4 kinds) gets the
other holder (P1-B, A1). Two (headless characters, the crash that goes with them) have a candidate
in the descriptor's position (P1-C) and are not explained by P1-B. The shadow flicker has its
candidate in RT structure identity (P2-H, A2). So the anomalies do not reduce to one mechanism;
what they share is the statement of section 4: objects that stand between a GPU write and a GPU
read have neither a single authority nor a queue position. That is a statement about the
architecture, not a diagnosis: no link above is confirmed, and two anomalies (the historical RT
flicker, the black flash) lie outside this audit's subject.

The cheapest evidence that separates the candidates, none of it permanent tracing: four counters
(slot rewritten after a read in the open batch; ahead copy refilled or replaced; copy made or
filled while a GPU write of its source is recorded in the open batch; exact home marked stale and
not copied), the per-build instance resolution of hardware RT, and the six synthetic tests of
section 3 plus A1's, which need no game run.

### 7.4 Verdict after phase 2

Unchanged: **FAIL** as a guarantee. Phase 2 adds one mechanism (A1) and widens one (A2); it
confirms none of the links and refutes none.
