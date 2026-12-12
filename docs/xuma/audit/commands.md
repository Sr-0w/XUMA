# Completeness audit: commands and execution (2026-12-12)

Domain: the list builder (`front.rs`), tapes, barriers, push blocks, indirect execution, targets,
presents, the queue order (`sched.rs`, `order.rs`), workers and parallel recording, submissions
and the timeline (`renderer.rs`), the `frame` crate's decoding and the PE-side command capture.
Branch `xuma/audit-commands` from main `f02c247`. Master index: [matrix.md](matrix.md).

## Method and references

Scope (lead, 2026-12-12): parity with vkback for what the title needs, ported natively with the
render core's rules; every uncertain console semantic rests on a console reference, never on
vkback alone. The references used, described in our words (raw notes outside the repository):

* **Header**: the console's D3D12 header (declarations, enums, inline packet writers).
* **Reference documentation** of the console kit ("doc" below): the method pages and the
  enhanced-barriers guide. The console runtime itself is not available: the title imports a
  loader library that loads the system driver at run time, so the implementation of
  ExecuteCommandLists, ExecuteIndirect or the barriers cannot be disassembled; the documentation
  states their contracts.
* **The title in Ghidra** (read only): its calls through the command list's function table,
  with the arguments it loads, for what the title actually uses.
* **Runs**: counters of xr73-xr77 (a call the PE side does not map logs "method not
  implemented"; xuma-render counts what it leaves out).

## Summary

| Status | Rows |
|---|---|
| complete (checked against a console reference) | 36 |
| fixed by this audit | 15 |
| refused aloud, unused by the title (evidence below) | 1 (DispatchMeshX amplification and payload forms) |
| open | 0 |

Commits, in order: 045717e, 75e1d64, c3e5518, 9f517c8, 8f4e604, c1d4261, 762093f, 3386fa9,
5d393e9, 2c33856, 61447c7, c340f3a, d437f32, 649342d, 25c01c0, 4f28a7e (later ones correct
earlier ones against the console evidence; the rows below give the final state). Tests:
xuma-render 140 unit tests and the allocation tests, frame, vicrec; the scheduler's model
checks. GPU: `xr-indirect-probe` passed (integrator, 2c33856).

## Ordering and synchronisation

### O1. Execute boundary: nothing; fence Wait: the next run of the queue is ordered (649342d)
* **Console.** Doc (enhanced barriers, differences with the PC): on the console "the
  ExecuteCommandList boundary flush is not issued", for performance, so there is no
  barrier-free access. Doc (queue Wait): the queue executes nothing until the fence reaches the
  value.
* **Gap.** xuma-render had no ordering where the title relies on one: one Vulkan queue carries
  every title queue, and submission order orders nothing. A first fix put a full barrier at every
  list, then at every Execute; the evidence shows neither is a console ordering.
* **Fix.** `sched::Run::ordered`: the first run of a queue after it passed a fence Wait starts
  with a full barrier (`ListBuilder::boundary`); no barrier at Execute or list boundaries.
* **Tests.** `sched::tests::the_run_after_a_fence_wait_is_ordered`; the scheduler's model now
  checks, over every small stream of two queues, that exactly the first run after a passed wait
  is ordered.

### O2. Value waits (Wait32BitValueX, Wait64BitValueX) (649342d)
* **Console.** Header and doc: `Wait32BitValueX(address, comparison, reference, mask, flags)`,
  met when `(memory & mask) <comparison> reference`; the 64-bit form has no mask. The queue
  executes nothing after the wait until it is met.
* **Gap.** The capture dropped the mask (it read only three arguments), so a masked wait compared
  the whole word. At a met wait nothing ordered what follows behind the writer.
* **Fix.** The PE side captures the mask; `frame::decode` reads it (all ones for older
  recordings); the scheduler compares `value & mask`. The wait records a full barrier (the work
  before the label that meets it is everything before it on its queue).
* **Tests.** `sched::tests::a_value_wait_compares_under_its_mask`,
  `front::tests::a_value_wait_and_a_list_start_are_full_barriers`.

### O3. Labels: Write32/Write64BitValueBottomOfPipeX (75e1d64, 649342d)
* **Console.** Doc: the value is written after all shader execution and render back-end
  processing complete, "but probably before" their memory writes complete; the flush argument
  invalidates or writes back the texture caches with it (L2 write-back 0x800). Header: the
  timestamp flags are valid with the 64-bit form only. Ghidra: the title's 64-bit writes pass the
  L2 write-back flush at some sites.
* **Gap.** xuma-render's label waited for earlier work but never made it available to the host,
  and held every later command until the label was written; a 32-bit write with flags wrote
  nothing.
* **Fix.** `barrier::label_release(writeback)`: the write waits for every earlier command; their
  writes reach the host only when the title's flush asks for the write-back; then the label
  reaches the host; later work does not wait. A 32-bit write always writes its value.
* **Test.** `front::tests::a_label_waits_for_earlier_work_and_writes_back_when_asked`.

### O4. Clears and copies serialised, except in the no-sync modes (9f517c8, 649342d)
* **Console.** Doc (driver hints): "all clear/copy work will be serialized on the GPU": the
  driver inserts pipeline synchronisation and cache flushes into each clear and copy, unless
  the list is put in a no-sync mode by `DriverHintX(DONT_SYNC_ON_CLEAR / COPY / CLEAR_OR_COPY,
  1)` or by ResetX flags 2 / 4; the driver synchronises at the hint going in and going out. Doc
  (enhanced barriers): copies remain serialised on the console. Ghidra: the title's clear routine
  brackets ClearRenderTargetView and ClearDepthStencilView with `DriverHintX(2, 1)` and
  `DriverHintX(2, 0)`.
* **Gap.** DriverHintX was not captured; ResetX's flags never reached the list (the capture
  recorded them before the reset it makes, which cleared them); copies and clears were not
  serialised (first state), then over-narrowed (c340f3a).
* **Scope.** The guide to the console's GPU performance: the driver "inserts its own hidden
  synchronization after each Copy or Clear", not knowing the operation's dependencies, and "must
  complete the operation before allowing a queue to proceed"; the synchronisation guide: a
  partial flush blocks every later packet. So before the operation every earlier command
  completes, and after it every later command waits for it; the exact flush bits are not
  documented, and these two ends are the scope.
* **Fix.** DriverHintX captured (`Entry::DriverHint`) and decoded; ResetX recorded after its
  reset, the intake keeping it. Outside the no-sync modes: `barrier::serialized_before(op)`,
  every earlier command to the operation's own stages (copy: transfer; image clear: clear stage;
  clear in its own pass: attachment stages), and `serialized_after(op)`, the operation's stages
  to every later command; a serialised operation right after another needs no barrier before
  it. Going into a no-sync mode, the mode's operations wait for everything before; going out,
  everything after waits for them; nothing in between.
* **Test.** `front::tests::clears_and_copies_are_serialised_outside_the_no_sync_modes`.

### O5. Split barriers (045717e, 649342d)
* **Console.** Doc (enhanced barriers): split barriers are converted to immediate barriers on the
  near side (the first call), the far side ignored, blocking every later command.
* **Fix.** Legacy: the BEGIN_ONLY half records the transition (its states after give the
  destination), END_ONLY nothing. Enhanced: the first call (SyncAfter SPLIT, its accesses after
  named) waits for its work before, for the stages that make its accesses after
  (`barrier::access_stages`, the console's access enum); the second records nothing.
* **Tests.** `barrier::tests::a_split_barrier_is_immediate_at_its_first_half`,
  `front::tests::a_split_transition_waits_at_its_begin`.

### O6. Resource states, barrier syncs, SyncTop/BottomOfPipeX, aliasing (4f28a7e)
* **Console.** Header, the console's `D3D12_RESOURCE_STATES`: PRESENT is 0x100000 (not COMMON);
  the PRESERVE_* modifiers (bits 25-30) keep compression states and name no access; video
  states. Doc (COMMON): the state for access by another engine type or the CPU. Header, the
  barrier sync enum. Doc (SyncTopOfPipeX/SyncBottomOfPipeX): their operations in order: command
  processor DMA sync, VS/PS/CS partial flushes, colour and depth block flushes, cache
  invalidations and write-backs, IDLE. Doc (enhanced barriers): the console's legacy aliasing
  barrier waits on a fence for bottom-of-pipe flushes, then synchronises the top of the pipe.
* **Gap.** PRESERVE modifiers, PRESENT and video bits made a transition cover every stage; a Sync
  was a full barrier whatever its flags.
* **Fix.** `barrier::state_scope` and `sync_stages` read the console's values (PRESERVE ignored,
  PRESENT a copy read, video nothing, COMMON every stage, any other bit said aloud);
  `barrier::sync` waits for the work its flushes name, nothing for cache operations alone,
  everything for IDLE, every later command waiting (the synchronisation guide: the micro-engine
  blocks every later packet until the flushed stage has drained); aliasing keeps a full barrier; a barrier of no D3D12 type is said aloud.
* **Tests.** `barrier::tests::console_states_are_read_by_their_values`,
  `barrier::tests::a_sync_waits_for_the_work_it_flushes`.

### O7. Passes over one image (c3e5518)
* **Console.** D3D12 (the console's own API reference) orders draws and clears to one render
  target by itself; Vulkan orders attachment accesses only inside one render pass instance.
* **Fix.** The list keeps the images its passes wrote since a barrier over attachments (32,
  fixed); the next pass over one of them gets an attachment-stage barrier.
* **Test.** `front::tests::a_second_pass_over_a_written_image_waits_for_the_first`.

## Work

### W1. DispatchX (045717e)
* **Console.** Header and doc: `DispatchX(x, y, z, flags)`, groups per dimension;
  `USE_THREAD_DIMENSIONS` (0x20) makes them thread counts; the other flags tune wave launch and
  caches. The capture records DispatchX alone (no plain Dispatch beside it).
* **Gap.** Never run (a pending call).
* **Fix.** Groups, or whole groups of the program's size with the threads in x given to it.
* **Test.** `front::tests::dispatch_x_runs_groups_or_threads`.

### W2. DispatchMeshX (045717e, 649342d)
* **Console.** Header and doc: `DispatchMeshX(ThreadGroupCountX, Flags, IndirectArgsPointer,
  PayloadPointer)`: mesh programs are one-dimensional; flag 1 launches the amplification stage,
  which writes mesh dispatch records at the indirect pointer (it must be 0 otherwise); the
  payload pointer is the mesh program's payload; both reach the program through its ABI.
* **Fix.** The plain form draws `groups` mesh groups. The amplification and payload forms need
  the translation to carry the pointers' ABI: refused aloud (rule 32).
* **Evidence the title does not use them.** Every DispatchMeshX was counted in xr73-xr77 and the
  counter stayed 0 (163 report lines).
* **Test.** `front::tests::dispatch_mesh_x_draws_its_groups`.

### W3. ExecuteIndirect (c1d4261, 762093f, 61447c7, 25c01c0)
* **Console.** Doc: the count is `min(count buffer, MaxCommandCount)` (or MaxCommandCount), each
  record interpreted by the signature; nothing bounds the records' contents.
* **Fix.** Draw-only signatures and one plain dispatch are the native indirect draws and dispatch
  (no rewrite: the console reads them as written). Other signatures are rewritten on the GPU
  (`indirect.comp`, mesh records held as vkback's for unfilled slots). The rewrite pass goes to
  its epoch's start (after the last barrier, outside any pass): each epoch start records a
  `Prologue` mark that a placed pass fills in place, with one barrier after the epoch's passes and
  the compute state put back; nothing moves in the tape.
* **Tests.** `front::tests::a_draw_only_signature_is_a_native_indirect_draw`,
  `front::tests::indirect_rewrites_go_to_the_epoch_start_and_the_compute_state_is_put_back`;
  `xr-indirect-probe` (GPU, passed).

### W4. Render target ranges (8f4e604)
* **Console.** Doc (OMSetRenderTargets): with `RTsSingleHandleToDescriptorRange` the handle is
  the first of a contiguous range of `NumRenderTargetDescriptors` descriptors, the driver
  stepping through it. The device reports 128 bytes per render target descriptor
  (`descriptor.rs` `increment`), so the title's range steps by 128.
* **Gap.** Only the first target of a range was bound.
* **Test.** `front::tests::a_target_range_binds_every_target`.

### W5. AllocateUpload, ListResetX (3386fa9, 649342d)
* AllocateUpload hands an address out: no GPU work. ListResetX carries the no-sync flags (O4).

## Rows checked complete

| Row | Console reference |
|---|---|
| Barrier, BarrierGroupsFull | Header: the D3D12 state and sync enums (O6); one global memory barrier per call: every image stays in `GENERAL`, and shaders reach title buffers by address, so a barrier covers memory, not a resource. |
| BarrierGroups (count only) | Never captured live: the capture records every group with its barriers (`record.rs` `barrier_groups`); older recordings only, left out as pending. |
| Clears | O4. |
| Resolve, copies | O4 (serialised). |
| Dynamic state, vertex and index buffers, push blocks | Written on change only (design rule 2). |
| Queries | Results as vkback writes them (occlusion all passed, statistics 0, timestamps from the clock), counted `queries_not_measured`; the title's use: 12,096 in xr76. |
| Timestamps (Write64 flags 1/2) | Header: GPU and system timestamp flags of the 64-bit write; written at record time and by the CPU once the list ran. |
| Fences | O1; Signal answered from the timeline. |
| Present | Present plane blit after the frame's work (`present.rs`). |
| Submission order, workers | `order.rs`, `workers.rs`: the title's order, one atomic per round, no lock per list. |
| Unmapped list methods | An unmapped method logs "method not implemented": none in xr75-xr77. RSSetDepthBiasX: not called by the title (Ghidra: no call through its table slot loads its float arguments; no log line). |

## Design rules, checked on the changes

* No allocation per draw: fixed arrays for target ranges and written attachments; prologue marks
  filled in place; `no_alloc` and the warm builder test pass.
* No redundant resolution; no lock on the recording path: none added.
* Synchronisation from real dependencies: each barrier stands for a console ordering named above
  and no wider: a fence Wait, a value wait, serialised clears and copies outside the no-sync
  modes, the near side of a split barrier, a label's end-of-pipe wait, D3D12's ordering of one
  target's draws, the syncs' named flushes.

## GPU runs for the integrator (integration build)

1. `XUMA_VK_VALIDATION=sync` gameplay window (boat save): no hazard at fence waits, clears and
   copies, passes over one image, labels.
2. The device-loss run with breadcrumbs (`VKB_BREADCRUMB=1`): `boundaries`, `attachment_orders`,
   `generated` in the list counts; the profile line.
3. The console | A | B sheet at the boat (W4).

## In other domains

* `renderer/hold.rs` (memory): two patterns: a Write32 with flags is a label for the scheduler
  (O3), and a 32-bit wait carries its mask (O2); `submit` passes each run's `ordered` (O1).
* vkback: `live.rs`, `live/listcut.rs`: patterns only, for the decoder's new mask field.
