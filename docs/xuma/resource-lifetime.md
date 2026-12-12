# Resource lifetimes in the render core (audit of 2026-12-12)

An audit of how `xuma-render` (`runtime/greenfield/render`) keeps Vulkan resources alive, asked
for after 8e32454 ("No descriptor outlives its image"). It covers images, image views,
descriptors and the mapped tables beside them, arena slots, view-table entries, staging and ring
memory, ray-tracing structures, and the timeline values that release each of them.

Read with [render-core.md](render-core.md) (the four design rules), [CONTRACTS.md](CONTRACTS.md)
(C4 lifetimes, C8 derived copies) and [streaming.md](streaming.md) (placed textures).

## The rules everything below follows

1. **One timeline.** The renderer has one queue and one timeline semaphore. A submission signals
   `serial + 1`; `serial` is the last value submitted. "The GPU completed `v`" means the
   semaphore's counter reached `v`.
2. **Descriptors are read when work runs, not when it is recorded.** The heap and its tables are
   mapped memory the GPU reads in place. A host write is seen at once by work already submitted
   and by everything submitted later. Nothing is copied at a submission.
3. **A handle recorded in a command buffer is used until that submission completes.** An image,
   view or buffer named by handle in submission `v` lives until the GPU completed `v`.
4. **A descriptor slot can be reached in two ways only:**
   * a view-table entry's slot (`VIEWS_AT + i`), by any record `[tag, i, generation]` the
     title's memory holds, valid or stale, at any time. The shaders do not check the generation;
   * an inline (arena) slot, only through a row of the placed table that names it.

   So an entry slot must hold a live view or null at every moment, and an inline slot must do so
   for as long as a row names it and until the work submitted before the row left completed.

## Who owns what, and what releases it

| Resource | Owner | Kept alive by | Released at | Proof |
|---|---|---|---|---|
| Image, its memory range, its shader views | `Images` (`images.rs`) | the title's object (until `GONE`), the placed texture (until `end_placed`), or its id (until made again) | the GPU completed the value its end names (`serial + 1`: the submission being built may name it), **and** no slot shows it; if one did, the work submitted before that slot was made null | `retire::TwoStep` tests; `xr-image-probe` (three checks) |
| Attachment views (render targets) | the image (`Images::attach`) | the image | with the image | `xr-image-probe`; by reading |
| Shared image blocks (256 MiB) | `Images::blocks` | any range taken in it | when its last range comes back, unless it is the last block of its memory type | `rt::FreeList` fuzz test; `xr-image-probe` |
| View-table entry slot | the title's view table (`frame::views`), written by `ViewCache::entry_changed` | the entry's generation | rewritten in place when the title changes the entry; the title reuses an entry only after the frame that could read it completed (C4, `umem::set_gpu_done_frame`) | title side `release_cooled` tests; see "Open" 1 |
| Inline slot of a placed or alias view | `ViewCache` arena, pinned by `Placed` / `Aliases` | its row in the placed table | row cleared at the end; slot free once the GPU completed the last value submitted then; **made null as it becomes free** | `views.rs` `a_released_placed_slot_reads_null_once_the_gpu_passed_its_readers` |
| Placed table row | `Placed` (`placed.rs`, `placed_table.rs`) | the placed texture or alias | cleared at once at the end (work that runs later misses and reads null) | `placed_table` tests; see "Open" 3 |
| Descriptor heap, sampler heap, tables buffer | `Heap` | the renderer | never (process life) | - |
| Fill staging blocks | `staging::Ring` in `fill.rs` | the last submission that reads the block | block reused when the GPU completed that value; idle blocks trimmed | `staging.rs` generated test |
| Indirect and RT input chunks | `ring::Ring` per worker | the last value that used the chunk | chunk reused when `done` reached it | by reading |
| RT structures, snapshots, table entries | `rt_book` | names, holds by live top levels, last use | `Book::collect(done)` | `rt_book` tests, STRICT audit each round |
| Command buffers | `Renderer::in_flight` | their submission | the GPU completed it | by reading |
| Samplers, pipeline layouts | `Renderer::samplers`, `Pipelines` | caches by content | never | - |
| Pipelines | `Tables::entries` | the title's pipeline object (until `GONE` or made again) | the GPU completed `serial + 1` (`Renderer::pipeline_gone`) | by reading (D9) |

Title memory is not in this table: its pages, their placement and their generations belong to
umem's ledger alone. The renderer holds none of it. Its texture copies are registered with the
derived registry (`copies.rs`), their device memory is charged to umem's budget
(`Account::TextureCopy`, `Account::Descriptor`), and nothing added by this audit keeps a second
record of title memory: the new books (`heap::Shown`, `heap::ShownAt`) hold host descriptor
slots and Vulkan view handles only.

## How an image ends (the design after this audit)

```
end (GONE, id made again, end_placed)      last_use = serial + 1
        |
        v   the GPU completed last_use
   step 1: for each slot the image's views were written to:
           does the heap still show one of its views there?  -> null it
        |                         |
   no slot showed it         some slot did (counted)
        |                         v   the GPU completed `serial` as of step 1
        v                    step 2
   destroy views, image; give the memory back
```

* The heap keeps, per slot, the image view it shows (`heap::Shown`: one word per slot, written
  with the descriptor; no lock, no allocation).
* The image keeps the slots its views were written to (`heap::ShownAt`). The list is tidied when
  it doubles, so it stays within twice the slots that really show the image.
* Step 2 exists because work submitted before the null write may have read the descriptor a
  moment earlier. Work submitted after reads null.
* An inline slot is made null when the arena takes it back, which is before the image it showed
  is destroyed (the slot's value is `serial`, the image's `serial + 1`, and the retire pass
  sweeps the arena first). So step 2 is needed only for view-table entries the title kept on a
  texture it let go.

## Defects found

Severity: **A** may read freed memory on the GPU; **B** wrong picture or unbounded growth;
**C** cost or cleanliness.

### D1 (A, supposed to occur; not shown in a run). A render target made again under its id kept its old attachment view

`renderer/targets.rs`, `renderer.rs` (`prepare`, `texture_made`). `Tables::targets` caches the
attachment view of `(resource, description)`. When an id was made again without a `GONE`
between (`Images::declare` / `make_from` replace the image), the cache kept the view of the old
image. The old image was destroyed one submission later; every later list that set this target
rendered into a destroyed view of a destroyed image.

Whether the title makes an id again without `GONE` is not known. Before 8e32454 such images
retired at value 0, which shows the case was met at least in code; no counter existed.

*Fix.* An id made again is an end followed by a make: `texture_made` calls `gone(id)` first.
That drops the cached targets, the derived registration and its guard (see D4), the aliases and
the write-back state of the old image. Counted (`ImageStats::remade`).

*Test.* None at unit level: `Renderer` cannot be built without a device and a translations
database. Checked by reading. The counter tells in the next run whether the case occurs.

### D2 (B, proven by reading). Attachment views were never destroyed

`renderer/targets.rs:39`, `renderer.rs` `gone`. `gone` removed the cached `TargetInfo` and
dropped its `vk::ImageView` without destroying it. One driver object leaked per distinct render
target view, for the life of the process.

*Fix.* `Images::attach(id, view)`: the view belongs to the image and is destroyed with it, after
the GPU. *Test.* `xr-image-probe` ("a view made of an image is the image's").

### D3 (B/C, proven by the run's counters). Free inline slots kept the descriptor of an ended image, and every such image paid a second wait

`heap.rs` (`let_go`), `images.rs` (`condemned`). A placed view's slot was released to the arena
with its descriptor still in it. The slot was unreachable (its row had left the table), so this
was not a read of freed memory. But 8e32454 found those descriptors at the image's end, made
them null there, and then held the image until everything submitted so far completed. In xr73
that was 52,537 of 58,912 destroyed images (76,598 descriptors): nine in ten images, and their
memory, waited for about as many extra submissions as the GPU was behind (up to 44). The
counters `stale_images` / `stale_descriptors` therefore said nothing about real stale
descriptors.

*Fix.* The arena makes a slot null when it becomes free (`SlotArena::completed` tells each slot
back; `ViewCache::sweep` writes the null). `Renderer::retire` sweeps the arena before it
completes the images. A free slot shows nothing; the image finds no descriptor of its own left
and is destroyed in one step. `stale_inline` counts the inline slots an image still found (none
expected outside the wait at the card's limit, which completes images without a sweep; they are
handled by the two steps all the same).

*Test.* `views.rs` `a_released_placed_slot_reads_null_once_the_gpu_passed_its_readers` and the
changed `an_inline_view_is_made_once_and_let_go_after_the_gpu`. On the old code `sweep` takes no
writer and writes nothing: the tests do not compile there, and by reading no null was written
before the slot's reuse.

### D4 (B, proven by reading). An id made again was registered twice with the derived registry

`renderer/copies.rs` `texture_adopted` -> `register`. The second registration replaced
`derived_of[id]`; the first stayed in umem's registry and in `derived`, and its guard was
counted twice (the kind of double count `reach` already avoids for remaps).

*Fix.* With D1: `gone(id)` unregisters the old copy and releases its guard before the new one is
made. *Test.* None (as D1).

### D5 (B, proven by reading and by test). The inverse table grew with every view write

`heap.rs` `Shown::by_view`: `image_view` pushed the slot at each write, also when that view was
already at that slot, for the image's whole life. A render target or a long-lived texture whose
entries the title writes again each frame grew its list without bound; `let_go` walked it.

*Fix.* `heap::ShownAt` (kept with the image): a repeat of the last slot is not added, and the
list is sorted, deduplicated and cleaned of slots that show something else when it doubled.
*Test.* `heap.rs` `the_slots_of_an_image_stay_bounded_whatever_the_writes` (100,000 writes over
8 slots: at most 32 kept) and `slots_rewritten_since_leave_the_list`. The old book had one
element per write by construction (`by_view.entry(v).or_default().push(i)`); it needed a device
to run, so the old behaviour was shown by reading, not by running the test on it.

### D6 (C, proven by reading). A mutex and two hash maps on every view write

`heap.rs`: every `null_view` (so every buffer view, constant view and entry write) took the
mutex and removed from a hash map; every image view took it twice, inserted in two maps and
could allocate. The lock was never contended (the heap has one writer), so the cost was the
work itself, and a lock on a shared object invites the next use from a worker.

*Fix.* `heap::Shown`: one word per slot, a relaxed atomic store with the descriptor. No lock, no
hashing, no allocation. 16 MiB of host memory for the 2^21 slots.

### D7 (B, supposed). An entry made null by its image's end stayed null for good

`views.rs`. When an image ended while the title kept an entry of it, 8e32454 made the slot null
but `ViewCache::entry_made` still held the entry's generation. If the texture was then made
again under the same id, the title side sent no new event (it already had that view, same
entry, same generation), and the slot stayed null.

*Fix.* The image's end reports the entry slots it made null (`Images::take_unshown`);
`Renderer::entries_lost` marks them not made (`ViewCache::entry_lost`) and makes them again from
the view table at once if their resource exists, else leaves them waiting for it
(`waiting_for`). *Test.* `views.rs` `an_entry_lost_with_its_image_is_made_again_with_its_resource`
(does not compile on the old code: no `entry_lost`).

### D8 (C). `wait_retiring` did not see images in their second step

`images.rs`. At the card's limit the wait looked at `retiring.newest()` only; images held in
`condemned` (nine in ten, D3) were not waited for. *Fix.* `TwoStep::newest` covers both steps.

### D9 (B, proven by reading). Pipelines were dropped, never destroyed

`renderer.rs` `gone`, `create` (`Create::Pipeline`). The `PipelineEntry` of a pipeline object
the title let go, or made again under its id, was removed from the table and its `vk::Pipeline`
never destroyed: one driver pipeline leaked per released object.

*Fix.* `Renderer::pipeline_gone`: the pipeline waits in a `RetireQueue` for `serial + 1` (the
submission being built is the last that may bind it; lists are built from the table as it is at
their submission) and is destroyed in `retire`. One pipeline is made per title object and
generated commands keep no execution set, so no other id shares the handle. Layouts stay: they
are shared by content. Counted (`pipelines_destroyed`). *Test.* None at unit level (as D1).

## What was checked and found sound

* **`Renderer::gone` value (`serial + 1`).** Lists are built at submission time from the tables
  as they are then, so a list held by the scheduler names no image that ended meanwhile (it
  misses it: counted in IGNORED). `serial + 1` covers the submission being built.
* **Inline slot release value (`serial`).** `end_placed` and `alias_end` clear the row first.
  Work that runs after the clear misses. Work that read the row before is submitted, so at most
  `serial`. The image ends at `serial + 1`, after its slots.
* **Monotonic queues.** `RetireQueue::push` raises a lower value to the last one pushed, so a
  slot released "at 0" (a view that could not be written) waits behind the others.
* **Staging ring and chunk rings.** A block or chunk is reused only when `done` reached the last
  value that used it; `Take::Wait(v)` names a value below the one being recorded, which is
  submitted because values are consecutive.
* **RT books.** `rt.round` collects with a `done` read before the round allocates; the books are
  audited every round in STRICT. Not changed.
* **Fresh images.** Every image moves to `GENERAL` and is filled in the setup of the first
  submission after it was made, ahead of the lists; `fill_ahead` keeps that order. Every
  submission that can legitimately name a new record or entry comes after that setup.
* **In-place writes and their readers.** The heap, the sampler heap and the tables are written
  in place (design rule 2: no per-submission slot update). Each such write was checked for a
  reader that is entitled to the old content:
  * an entry made, changed or forgotten: none (C4: the title reuses or frees it after its
    readers completed);
  * a slot made null at an image's end: none (the image's own work completed), and the image
    stays alive past everything submitted before the write;
  * a placed row written: none (the title names the record now), and the row names a live slot;
  * a placed row cleared: none entitled to more than null (the texture ended);
  * a placed row moved (`displace`, 86 moves in xr73): the mover is written at its new entry
    first, so a lookup finds it at one of the two, except a lookup that had passed the new
    entry before the write and reaches the old one after it was given away. It then misses
    once and reads null for one draw. It can never obtain a free slot: it reads the old index
    within the slot's retire window, 0, or a live slot;
  * a sampler slot rewritten (`sync_samplers`, 54 writes in xr73): samplers are never
    destroyed.

  What remains is a record that is stale by the title's own doing, read by work in flight at
  the instant of a write: it may see the old content, the new one, or bytes of both. On the
  console such a read returns whatever the memory holds. Here every content it can see names
  live memory or null, except a descriptor torn between a live view and null, which is
  conceivable (a descriptor is 32 to 64 bytes, written without atomicity) and not shown.

## Open

1. **View-table entries and held work (C4 by frame). Supposed, not shown; the fix is outside
   the files of this audit.** The title side (`runtime/crates/xuma-gpu-vk/src/descriptor/views.rs`
   `release_cooled`) reuses a freed entry once the frame after its forget completed
   (`umem::gpu_done_frame`). Work the scheduler holds (`renderer/hold.rs`, a queue behind a
   fence or value wait) is built and submitted later; held past that frame's present, it reads
   the entry's new owner. Not a read of freed memory (the new view is alive): a wrong texture
   for that work. The exact change, C4's stated next step: the title side stamps a freed entry
   with the stream position of its forget instead of the frame; the renderer publishes, beside
   `set_gpu_done_frame`, the lowest stream position of work not yet completed on the GPU (held
   work included: `Sched` knows the position each held item was sent at); `release_cooled`
   frees an entry when that position passed its stamp.
2. **The translator's comment on `PLACED_KEYS`** (`vkshader/src/emit/shader.rs`): "The host
   writes an entry before the submission that may read it and clears it only after the GPU
   completed its readers." The host clears a row at once and retires the slot it named. The
   exact change: "... and clears it at once when its texture ends: a later lookup misses; the
   descriptor it named stays until the GPU completed the work submitted before."
3. **Tests at renderer level.** D1, D4 and D9 have no automated test: nothing builds a
   `Renderer` without the title's stream and a translations database. A recorded-stream replay
   harness would cover them and Open 1. Their counters (`remade`, `attachments`,
   `pipelines_destroyed`) make them visible in runs.

## Validation (2026-12-12)

* `cargo test --release -p xuma-render --lib`: 122 pass (on main 756150f). `--test no_alloc`: 2 pass.
  `cargo test --release -p umem --lib`: 110 pass.
* On the device, the title not running: `xr-image-probe` 18 checks (7 new: the slot a view
  shows, the two steps of an image a slot still shows, the single step of one no slot shows,
  attachment views), `xr-heap-probe` 10, `xr-fill-probe` 9, `xr-writeback-probe` 9: no failure.
* The old book (8e32454's `by_view`) under the new test's writes, run alone: 100,000 slots kept
  for 8 shown; the new one keeps at most 32.
* Not run: the title (the counters `remade`, `stale_inline`, `stale_descriptors`,
  `inline_nulled`, `attachments` and `pipelines_destroyed` are to be read in the next run),
  `xr-rt-probe` (ray tracing was read, not changed), the validation layer.

## Can any of this explain the device loss of xr66 to xr73?

Not proven, and on the evidence unlikely for D2 to D8:

* at the loss in xr73 the GPU was 38 submissions behind and the breadcrumbs stop inside one
  submission's mesh draws. The driver reports no faulting address. That is the signature of work
  that does not finish, not of a page fault on freed memory;
* the losses occur with and without 8e32454, which already removed reads of destroyed views
  through slots;
* D3's stale descriptors were in unreachable slots.

D1 is the one defect here that reads freed memory, and only if the title makes a render target
again under a live id. `ImageStats::remade` answers that in the next run: if it stays 0, D1 did
not occur and is ruled out.
