# Device loss of xr98, put-off textures, placed view-table entries

Run xr98 (build 3f5019a, `XUMA_RENDER=1`, two probe frames) ended in `DEVICE LOST at submit` at
submission 21035, about frame 2296 (300 s). xr80 to xr97 had no device loss. This note records
what the logs and the code prove, the console contracts the fixes rest on, the gaps and the tests.
Proven and supposed are kept apart.

## 1. What the logs show

| Counter (end of run) | xr93 | xr94 | xr95 | xr96 | xr97 | xr98 |
|---|---|---|---|---|---|---|
| placed textures ended for room (`evicted_for_room`) | 27,668 | 29,180 | 0 | 0 | 0 | 0 |
| blocks drained by the reclaimer (`drained_blocks`) | n/a | n/a | 0 | 0 | 0 | 0 |
| textures put off / stuck past their room | 27 / n/a | 13,707 / n/a | 0 / 0 | 5,754 / 5,168 | 18,892 / 17,509 | 10,219 / 9,796 |
| placed records whose image failed (`fail_image`) | 0 | 335 | 0 | 4,768 | 18,010 | 8,174 |
| block ranges of ended images reused early (`reused_early`) | 0 | 59, 0.7 GB | 0 | 84, 1.6 GB | 115, 1.7 GB | 173, 3.5 GB |
| images ended while a descriptor showed them (`stale_images`) | 30 | 5,021 | 0 | 2,814 | 3,046 | 17,300 |

xr95 to xr98 run 9b315e4 (the reclaimer empties whole blocks only). In every one of them the
reclaimer drained no block: at xr98's end the 33 texture blocks of 256 MiB were 97.6% full
(`block_fill [0, 0, 0, 33]`), each holding some texture named since the census floor
(`drain_named 19,749`, `drain_pinned 4,843`). Room for a put-off texture was asked as a whole
block; no plan ever made any, so the textures stayed put off (they read null) and the placed records
over them were counted `fail_image`. The card stayed at its budget (heap 1: 14,258 MB held against
14,182 MB of device budget, usage equal to the budget). The driver refused real allocations: the
first RT error is `allocate 67108864 B: A device memory allocation has failed`, the first indirect
error `allocate 1048576 B: ...` (`indirect_failed 413`, `rt_builds_failed 85`).

At the loss, `VK_EXT_device_fault` returned a description and no address and no vendor record. The
submissions in flight were 21029 to 21035 (30 lists, 2,482 indirect draws in 21029; 16 RT builds in
21030; three write-backs).

## 2. Root cause of the device loss

**Proven in the code.** At the card's limit with the blocks full, `Images::reuse_retiring` gave
the block ranges of ended images back before their own work was done, and marked them `Mem::None`.
These images' descriptors are cut (made null) by the two-step end only once their own work is done
(`retire.rs TwoStep`). Between the reuse and that cut:
1. work submitted after the reuse could still reach the ended image through a descriptor. xr98 shows
   these descriptors: 34,089 of them, all in the inline arena (the placed views of placed textures
   that ended contested or unnamed, whose arena slots retire behind the submission being built);
2. the image made in the same range overwrote those bytes (aliasing, undefined contents);
3. once the work submitted before the reuse was done (`reuse_upto`), `Blocks::sweep` gave every
   empty block back to the device. A block whose ranges had all been given back early went, while
   an image still bound there could be read through a descriptor not yet cut. A read of an image
   whose memory is freed is a GPU page fault, which the driver reports as a device loss.

**Supported by the counters, not proven on the GPU.** The pressure behind this grew with 9b315e4.
The reclaimer freed nothing, so every new texture went through `reuse_retiring`: 3.5 GB was reused
early in xr98, against 1.6-1.7 GB in xr96/xr97 and none in xr95. The stale descriptors rose to
17,300 images (about 3,000 in xr96/xr97). The fault report had no address, so the faulting access
is not named. The breadcrumbs were off in xr98.

**Excluded, with the console references.** The two compute programs translated and first bound at
frame 2296 (c8c53d32de5c858d, 27afb6546fe3e225):
* they read and write buffers only. Their reference disassembly lists five used resources: three
  SRV table ranges and one UAV table range of 4-dword buffer descriptors, and a root constant
  buffer. Their only memory instructions are `buffer_load_*` and `buffer_store_*`. So they read
  neither the put-off textures nor the placed texture entries;
* each has one loop, and both loops are bounded by an 8-bit count. In c8c53d32 the count is
  `s54 = s39 >> 24`, from a constant buffer, counting down to 2. In 27afb654 it is
  `s46 = s0 & 0xff`. So neither can hang the queue.

The VRAM budget overflow from the probe captures (`xuma capture`, 511 MB at peak) also happened
in xr94, xr96 and xr97 without a loss. It adds pressure; it is not the fault.

## 3. Console contracts the fixes rest on

* **A placed view is a descriptor of memory, not of an object.** The placed shader-resource and
  unordered-access view calls take an optional resource and a view description. That description
  carries the view's 64-bit graphics virtual address (`ResourceLocation`), its image format and its
  memory type, and the call writes the hardware descriptor to a CPU descriptor handle. The
  platform's resource-management notes describe these calls as making "resource view descriptors
  directly from a graphics virtual address and resource format and dimensions". Two consequences:
  * any address is a valid view, so one above 2^40 is too. Such a view does not fit our inline
    record and becomes a view-table entry;
  * the bytes are there as long as the title maps them. Residency calls act on pageable objects,
    and a placed view has none, so the console never "puts off" a placed texture.
* **What the title's shaders read is whatever the descriptor names, at every read.** A texture
  copy our renderer keeps for such a view must therefore exist whenever a descriptor naming it can
  be read. A put-off texture that reads null is a gap in our implementation, not console behaviour.
* **Ghidra.** The title's call sites of the placed view methods were not disassembled for this
  note. The contract above rests on the header and the platform notes. A check of the addresses
  the title passes (where the entries above 2^40 come from) is still open; see section 6.

## 4. The fixes

### 4.1 No descriptor reaches a range reused early (the device loss)

* **Gap.** `reuse_retiring` reused ranges without cutting the images' descriptors (section 2).
* **Fix.** `images.rs reuse_ranges` cuts each image whose range comes back, before anything is
  made in that range. The cut uses `cut_slots`, the same cut the two-step end uses: slots still
  showing the image read null; entries go to `unshown` and are made again from the view table;
  inline slots are forgotten. Work submitted before the reuse may still read the old descriptor,
  which is safe: the old bytes stay until the new image's first use, ordered after all submitted
  work. The block is swept only once that work is done. Work submitted after the reuse reads null.
* **Tests.** `a_range_reused_early_is_cut_first` checks that only ranges submitted work alone may
  read come back, each cut first, never twice. `a_cut_tells_entries_and_inline_slots_apart`.

### 4.2 Put-off textures get room (the cause of the pressure)

* **Gap.** A refillable texture put off needs a free range in a block of its class. The reclaimer
  only counted whole blocks, and no block could empty (section 1). The ask was also dropped while
  a plan was still in flight: `let_go` returned early and the wanted bytes were lost.
* **Fix.**
  * **Two kinds of room** (`images.rs Want`): budget room, and room inside blocks (the sum, and the
    largest single texture asked).
  * **Ordering in `drain_plan`.** It takes the blocks by the bytes that stay in them, then by the
    bytes to make again.
    * A block whose images may all go empties, which gives both kinds of room.
    * For room inside blocks, every image that may go in a block is let go. The block then counts
      the largest free range it will have (`FreeList::largest_with`), and a block whose range is
      too short for the largest texture asked is left alone.
    * Budget room alone drains on one block per plan, the closest to empty.
  * **What may go** is unchanged (refillable, unnamed since the census floor), plus one rule: a
    placed texture that a view-table entry shows stays, because the title holds that descriptor.
  * **Asks are never lost.** An ask made while a plan is in flight waits for the next plan
    (`want_again`). The put-off textures learn when their room comes back (`room_planned`). A
    texture still put off once the GPU passed that value is said aloud, as before (rule 32,
    `put_off_stuck`). A plan short of the ask is said aloud too (`room_short`): what is named
    needs more than the card holds.
  * **Users of a put-off texture are made when it is** (`copies.rs adopt_named`):
    * view-table entries that waited for it (`entries_waiting_for`; before, only a resource
      creation retried them);
    * placed records named while it was put off (`placed_made`). Before, the record was counted
      `fail_image`, and the texture id was dropped while its image stayed declared: an orphan,
      made later and never named again, which held its block.
* **Tests.** `room_inside_a_block_serves_the_textures_put_off`;
  `the_reclaimer_empties_whole_blocks` (whole blocks still first; a block that cannot empty drains
  on, one per plan); `a_texture_put_off_is_counted_once_and_said_aloud_when_it_stays` (asks kept
  across a plan in flight, said aloud once the GPU passed its room).

### 4.3 Placed view-table entries are made (`entries.rs:311`)

* **Gap.** The title side makes a placed view a view-table entry when its address does not fit
  an inline record (40 bits) or the shapes are full. The renderer handed those entries to the
  entry writer, which makes no texture: `a placed texture view reached the entry writer`, about
  290 entries in xr98 (slots 1,318,720 to 1,319,009, entries 8,000 to 8,289). They read null.
  A placed buffer or structure entry took the same path.
* **Fix.** `renderer.rs make_entry` (used by the entry event, the retries, and the entries lost
  with their image) makes a placed texture entry a view of its texture first, through
  `placed.rs placed_entry_view`. The texture is the one the GPU writes at that address, if any
  (`alias_target`, shared with the records), else the placed texture made from title memory
  (`placed_texture`, shared with the records). The view keeps the entry's own words; a view of no
  memory is the null view. `entries.rs plan` makes placed buffer and structure entries by address,
  as inline ones. The writer's invariant stays for any path that would still hand it a placed
  texture.
* **Tests.** `a_placed_view_table_entry_is_planned_as_an_inline_one` (the split of the 16 words is
  the title side's; the plan matches the inline record's). The texture side runs on the GPU only.

## 5. GPU checks (for the integrator)

1. A gameplay run like xr98 (the same save, about 300 s, probe frames on), STRICT off. Expected:
   * no device loss;
   * `drained_partial` > 0, `put_off_stuck` near 0, `fail_image` 0;
   * no `entries.rs:311` invariant, and `placed views ... entries` > 0;
   * `room_short` says whether the named working set exceeds the card.
2. The same with the breadcrumbs on and the Vulkan validation layer (`ext\vvl`, core and
   synchronisation) for 120 s. It checks that no freed memory is bound to an image some command
   still uses.

## 6. Open

* Where the placed views above 2^40 come from: the Ghidra check of the addresses the title passes
  to the placed view methods.
* Whether the named working set fits the card: `room_short` in the next run says it. If it does
  not, the texture copies need another home (a lower level of detail is not acceptable: fidelity).
