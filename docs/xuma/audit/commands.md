# Completeness audit: commands and execution (2026-12-12)

Domain: the list builder (`front.rs`), tapes, barriers, push blocks, indirect execution, targets,
presents, the queue order (`sched.rs`, `order.rs`), workers and parallel recording, submissions
and the timeline (`renderer.rs`), the `frame` crate's decoding and the PE-side command capture.
Branch `xuma/audit-commands` from main `f02c247`. Master index: [matrix.md](matrix.md).

Scope (lead, 2026-12-12): vkback showed the title right; the regressions came with xuma-render.
The reference of each row is **what vkback does**; the gap is **what xuma-render lacks or does
differently**. The missing function is ported natively, with the render core's rules (no
allocation per draw, nothing resolved again, no lock on the workers' path, barriers from real
dependencies), never vkback's structure. Every gap found is fixed here, with its test.

## Summary

| Status | Rows |
|---|---|
| complete (parity or beyond, checked) | 34 |
| fixed by this audit | 11 (one of them, F8, withdrawn as no dependency: copies are complete) |
| incomplete, missing, not wired, violating an invariant | 0 |

Fixes, in order: 045717e, 75e1d64, c3e5518, 9f517c8, 8f4e604, c1d4261, 762093f, 3386fa9,
5d393e9, 2c33856, 61447c7, c340f3a (the last two narrow the first versions to their real
dependencies, after the integrator's review). Tests: xuma-render unit tests, 137, all pass, and the allocation tests (`no_alloc`,
`list::a_warm_list_builder_does_not_allocate`). GPU runs: below, for the integrator.

## Fixes (proof, gap, test)

### F1. A full barrier at every Execute's start and at every value wait (045717e, narrowed c340f3a)
* **Proof.** D3D12 completes an ExecuteCommandLists' work, its resources' states decaying, before
  the queue runs its next one (implicit state transitions); a title fence Wait sits between two
  Executes of its queue and orders what follows it behind the signalling queue's work. A value
  wait orders what follows it behind the write that meets it, which on the console lands after all
  the work before that write (end-of-pipe). The lists of one Execute are ordered by the title's
  own barriers only: no barrier there (C9.6: where neither the title nor the console orders, none
  is added).
* **Gap.** xuma-render recorded nothing at those points. On its one Vulkan queue, submission
  order orders nothing: an Execute could overlap the one before it, or the other queue's work its
  fence Wait was behind, and the work after a met value wait could run before the label's
  producers.
* **Fix.** `ListBuilder::boundary` (ALL_COMMANDS writes to ALL_COMMANDS reads and writes) at an
  Execute's first list (`parallel::starts_execute`: about 1.3 a submission, 15,160 in xr76) and at
  a value wait. The source is every earlier command because the Execute boundary and the
  end-of-pipe write are exactly that. A first version put one at every list (141,824 in xr76):
  narrowed, since nothing orders lists within an Execute.
* **Tests.** `parallel::tests::an_execute_starts_with_its_first_list_only`,
  `front::tests::a_value_wait_and_a_list_start_are_full_barriers`.
* A device-loss candidate (draws reading what the previous Execute or queue wrote), not proven.

### F2. DispatchX runs (045717e)
* **Proof.** The console's `DispatchX(x, y, z, flags)`: flag `USE_THREAD_DIMENSIONS` (0x20) means
  the counts are threads in each dimension; the other flags tune wave launch and caches (header
  contract, the dispatch flags enum). The PE side records `DispatchX` alone, with no plain
  `Dispatch` beside it (`list.rs` `dispatch_x`). vkback runs it (`draw.rs` `dispatch_x`).
* **Gap.** xuma-render counted it as a pending call: never run.
* **Fix.** `ListBuilder::dispatch_x`: plain counts are groups; with 0x20, whole groups of the
  pipeline's group size and the threads in x given to the program (host word 0x106).
* **Test.** `front::tests::dispatch_x_runs_groups_or_threads`.

### F3. DispatchMeshX runs (045717e)
* **Proof.** `DispatchMeshX(ThreadGroupCountX, Flags, IndirectArgsPointer, PayloadPointer)`; the
  title's mesh programs are one-dimensional. vkback: a direct one draws `(x, 1, 1)`; one with its
  count in GPU memory is dropped and said aloud (`lib.rs` `dispatch_mesh_x`).
* **Gap.** xuma-render only counted every one (`graphics_pending`).
* **Fix.** Direct: `DrawMesh { x: groups, 1, 1 }` through `ready_to_draw`; indirect pointer:
  counted and `umem::loud::fail` (rule 32), as vkback. None in xr76 (`draws_graphics_pending 0`).
* **Test.** `front::tests::dispatch_mesh_x_draws_its_groups`.

### F4. Split barriers (045717e)
* **Proof.** A legacy split transition is two calls with the same states, `BEGIN_ONLY` then
  `END_ONLY`; only the second must synchronise (vkback skips the first half, `lib.rs` 2421). An
  enhanced split barrier names `SyncAfter = SPLIT` in its first call and `SyncBefore = SPLIT` in
  its second, whose wait is for the first call's work.
* **Gap.** `barrier::group` read `SPLIT` as plain sync bits: no stage, so the second half waited
  for nothing (src `NONE`).
* **Fix.** First half: no barrier. Second half: source every earlier command (wider, never
  weaker). Legacy `BEGIN_ONLY`: no barrier.
* **Tests.** `barrier::tests::a_split_barrier_waits_at_its_second_half`,
  `front::tests::a_split_transition_waits_at_its_end`.

### F5. Labels and query results release to the host; later work does not wait (75e1d64, narrowed c340f3a)
* **Proof.** A bottom-of-pipe write is the console's end-of-pipe write with its cache
  write-back: written once every earlier command is done, the title polling it from the CPU and
  reusing the memory it guards at once (vkback's `label_release`, its "crash G" fix). It holds
  nothing after it.
* **Gap.** xuma-render's barriers did not take the host domain, and its after barrier held every
  later command until the label was written.
* **Fix.** `barrier::label_release`: before, every earlier command's writes to the copy stage and
  the host; after, the copy to the host only. A value wait the label meets orders what follows it
  (F1); other submissions are ordered by the timeline.
* **Test.** `front::tests::a_label_releases_earlier_writes_to_the_host`.

### F6. Passes over one image ordered (c3e5518)
* **Proof.** D3D12 orders draws to one render target by itself; Vulkan orders attachment
  accesses only inside one render pass instance. vkback put a barrier between two draws or clears
  on one image (`att_written`).
* **Gap.** A pass reopened over an image an earlier pass of the list wrote (after a dispatch, a
  target change, a copy) had nothing before it: blending, depth tests and loads could read before
  the first pass's writes.
* **Fix.** The list keeps the images its passes wrote since a barrier over attachments (fixed
  table of 32, then "all"); the next pass over one of them gets an attachment-stage barrier. A
  barrier whose source covers attachment output forgets them.
* **Test.** `front::tests::a_second_pass_over_a_written_image_waits_for_the_first`.

### F7. Write32 always writes (c3e5518)
* **Proof.** The timestamp flags are valid with the 64-bit bottom-of-pipe write only (header,
  `D3D12XBOX_WRITE_VALUE_BOP_FLAGS`); vkback writes a Write32's value whatever the flags.
* **Gap.** xuma-render wrote nothing when the flags were not 0 (`label_stamps_pending`, removed).
* **Test.** Covered by `a_label_releases_earlier_writes_to_the_host` (the Write32 path).

### F8. Copies: no barrier of their own (9f517c8, withdrawn c340f3a)
* vkback bracketed every copy with full barriers; a first fix ported that. No console ordering
  stands behind it: a copy is ordered by the title's COPY_SOURCE/COPY_DEST transitions (the
  transfer stages, `barrier::state_scope`) and, for a resource used in its common state, by the
  Execute boundary (F1). Withdrawn; copies run bare as before, ordered by those.

### F8b. Clears ordered in the attachment and clear stages only (c340f3a)
* **Proof.** D3D12 orders ClearRenderTargetView/ClearDepthStencilView with the target's draws and
  clears; the title's barriers into and out of the target state name the attachment stages. The
  host clear runs in the attachment stages (in a pass) or the clear stage (an image clear).
* **Gap.** xuma-render ordered every clear with full barriers on both sides.
* **Fix.** `barrier::clear_order` before and after: the attachment and clear stages, attachment
  and transfer writes. The title's barriers chain through the attachment stages to and from it.
* **Test.** `front::tests::a_clear_is_ordered_in_the_attachment_and_clear_stages`.

### F9. A render target range binds every target (8f4e604)
* **Proof.** `OMSetRenderTargets` with `RTsSingleHandleToDescriptorRange`: the targets follow the
  first handle a descriptor (128 bytes) apart. The capture records that one handle and the count,
  and a target record for every expanded handle (`list.rs` `targets`); vkback and the frame
  replay expand the range.
* **Gap.** xuma-render bound the recorded handle only: a draw to several targets given as one
  range wrote its first target and never the others.
* **Fix.** The range expanded on the stack (8 at most), then the ordinary path.
* **Test.** `front::tests::a_target_range_binds_every_target`.

### F10. Indirect execution: plain signatures native, the rewrite at the epoch start (c1d4261, 762093f, 5d393e9, 61447c7)
* **Proof.** The console's command processor reads an indirect record as the title wrote it,
  the count being min(count, max); it clamps nothing. vkback's clamp (`clamp.comp`) mattered for
  the mesh records: the console's carry x only, y and z left as found, and unfilled all-ones slots
  (the shoreline fix). A garbage draw record would be a fault at its source (stale or unwritten
  arguments), not one to mask.
* **Gap.** Every rewritten call (mesh, root constants, views, several commands) broke the render
  pass at the call, a compute pass inside the draw sequence.
* **Fix.** Draw-only signatures and one plain dispatch are the native indirect draws and dispatch
  (a first version sent them through the rewrite too, for vkback's clamp: withdrawn, 61447c7, as no
  console semantic asks for it and it cost a compute pass for each of 1.38 M calls). The other
  signatures keep the rewrite (`indirect.comp`, sizes held as vkback's for mesh records); its
  compute pass goes to the start of the epoch (the ops since the last barrier, outside any pass):
  the arguments cannot change within an epoch, since a GPU write to them needs a barrier, and
  labels are ordered at their value waits. The compute pipeline, compute descriptor offsets and
  push block the passes disturb are put back after them; one barrier (`indirect::PASSES_DONE`)
  follows all of an epoch's passes. Placing them is a rotate of the op vector, no allocation.
* **Tests.** `front::tests::a_draw_only_signature_is_a_native_indirect_draw`,
  `front::tests::indirect_rewrites_go_to_the_epoch_start_and_the_compute_state_is_put_back`;
  `xr-indirect-probe` on the GPU: exit 0, no validation error (integrator, 2c33856).

### F11. AllocateUpload and ListResetX are no work (3386fa9)
* They fell into the pending calls. An upload block handed out runs nothing (vkback: nothing);
  a ListResetX is followed by the plain reset it makes.

## Rows checked complete

| Row | Evidence |
|---|---|
| `BarrierGroups` without contents | Only in recordings older than the full form: live capture always records `BarrierGroupsFull` (`record.rs` `barrier_groups`). The full barrier for it is correct; it is never on the live path. |
| `Barrier`, `BarrierGroupsFull` | One global memory barrier per call from the states or sync/access bits (`barrier.rs`); every image stays in `GENERAL`, so no layout can be wrong. vkback used a full barrier for each; the narrower scopes were validated by runs (the narrowing to a state's own stage was reverted, e2cbd4d). Read-to-read transitions record an execution-only barrier. |
| `Sync` (SyncTopOfPipeX, SyncBottomOfPipeX) | Full barrier, as vkback. |
| Clears | Image clear between full barriers, or attachment clear in the pass when it covers the target, or in a pass of its own (`clear`). |
| `Resolve` | Device resolve for multisampled colour, copy for one sample; depth or integer-mixed resolves counted (none in xr76). |
| Dynamic state, vertex and index buffers | Written on change only (`Gfx::dirty`). |
| Push blocks | Written when their words change (`push`), design rule 2. |
| Queries | Stand-in results as vkback writes them (`queries_not_measured`, 12,096 in xr76); parity. |
| Timestamps (`Write64` flags 1/2, query kind 2) | Written at record time and by the CPU once the list ran, as vkback. |
| Value waits | `sched.rs`: a queue is cut at an unmet wait and held, GPU-side order, never a CPU hold released at a present (vkback's hang design, dropped by render-core.md); exhaustively model-checked (`sched_tests.rs`). |
| Fence Signal/Wait, CPU fence signal | `sched.rs`; title fences answered from the timeline (`on_signal`). |
| Present | Blit of the present plane after the frame's work, synchronised by barriers and semaphores (`present.rs`); more planes and source rectangles: 0 in xr76. |
| Submission order | `order.rs` reorder ring: command buffers in the title's order whatever order the workers finish. |
| Workers | `workers.rs`: one atomic counter, own pool, scratch and output per worker; a panic reported by index. The only lock is per round. |
| Decoding | `frame::decode` fed vkback correctly; xuma-render consumes it the same way except the rows fixed above (F2, F3, F9). |
| PE-side capture | Unchanged: it fed vkback correctly, and no xuma-render row needed it changed. Unmapped list methods log "method not implemented": none in xr75-xr77. |

## Design rules, checked on the changes

* No allocation per draw: the target range, the attachment table and the hoisted rewrite use
  fixed arrays and in-place rotation; `no_alloc` and the warm builder test pass.
* Nothing resolved again: no new per-draw lookup.
* No global lock on the recording path: none added.
* Synchronisation from real dependencies: each barrier stands for a console ordering point and is
  no wider than it: the Execute boundary and a value wait (every earlier command, as the console);
  D3D12's ordering of draws and clears on one target (attachment and clear stages, only when a
  pass reopens over an image written since the last such barrier); a label's end-of-pipe write
  (holds nothing after it). Copies and the lists of one Execute get none of their own.

## GPU runs for the integrator

1. `xr-indirect-probe`: done at 2c33856 (exit 0, no validation error, no rule-32).
2. A STRICT validation window: `XUMA_VK_VALIDATION=sync runtime/scripts/xuma/run.sh xr78-sync 120`
   with the boat save: no hazard between lists, copies, passes over one image, labels.
3. The device-loss run: `runtime/scripts/xuma/run.sh xr79 600` (no validation, breadcrumbs on:
   `VKB_BREADCRUMB=1`). Expected: past the 3-4 minutes of xr76/xr77; `boundaries`,
   `attachment_orders` and `indirect`/`generated` in the list counts; the profile line.
4. The picture: the console | A | B sheet at the boat (multiple render targets given as one range
   are now all written, F9).

## One line in another domain's file

* `renderer/hold.rs` (memory) built the scheduler's label writes from `Write32` with flags 0
  only; since a `Write32` with flags writes its value (F7), the scheduler counts it too, as
  vkback did (one pattern, listed in its commit).
