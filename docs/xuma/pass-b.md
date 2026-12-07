# Pass B: descriptors (finding, 2026-12-04)

Audit-vk27 B said "changed-slot tracking, cost proportional to slots written". Mapped 2026-12-04
(file:line map in the session; summary here):

* The PE side already sends only slots whose words changed: port #2 marks on the title's patched
  descriptor stores + a compare against the last-seen copy of each heap (`descriptor/sync.rs`,
  `copied.rs`), plus every slot written by Create*View / CopyDescriptors (`sent.rs`, which does not
  compare with the last words sent). One `SLOTS` event before each Execute (`record.rs` pack_loose).
* vkback skips unchanged words through its slot cache (`live/slots.rs` slot_reads_fast_serial).
* vk62 gameplay, per frame: PE looked at 646k slots, 73.5k records new (7.4 ms on the PE side);
  vkback 210k slot reads, 138k cache hits, ~72k real writes (resolve + Vulkan descriptor, 12 ms on
  the renderer at Execute, 8 ms more on the helper thread for descriptor bytes).
* Cause: the title's descriptor heap is its per-frame allocator: it writes ~73k descriptors per
  frame (draw/dispatch tables). On the console those are plain stores the GPU reads; here each one
  becomes a host descriptor. The churn is real: filtering cannot remove it.
* Structural fix (ARCHITECTURE.md section 7 step 3): shaders read the console descriptors directly.
  Buffers (V#: base, stride, records) need nothing on the host (BDA through the title window);
  textures (T#) need a host image per texture, found from the T# by a GPU table maintained when
  textures are made, not per slot write. Translator work (boxon-shader / dxil-spirv).
* Order: the GPU is the bottleneck (~90 ms/frame vs ~29 ms renderer CPU in vk62), so pass A
  (VRAM homes) first; B (direct descriptors) after A's measurement.

## Design (2026-12-05 night): shaders decode the slot records themselves

Map of today's path (Explore agent, file:line in the session; summary):
* A heap slot does **not** hold a console V#/T#/S#: `Create*View` writes a 12-byte record
  `[VIEW_TAG, w0, w1]` (`boxon-gpu-vk/src/descriptor.rs` `record`), and the title copies records
  into its shader-visible heaps with plain stores. `w1 >> 30` is the record kind
  (`descriptor/views.rs`): **0 TABLE** (`w0` = view-table entry `i`, deduplicated by view in
  `views.index`), **1 CONSTANT** (CBV named whole: 47-bit address + 15-bit size code inline),
  **2 PLACED** (40-bit address + shape number; shapes deduplicated, a few hundred).
* Translator (`vkshader/src/emit/lower.rs` `handle` / `heap_index`): a descriptor load from a
  table or heap becomes `createHandleFromHeap(slot)`, slot = heap byte offset >> 5 (>> 4 samplers);
  SM 6.6 heap indexing; host arrays (VK_EXT_descriptor_buffer, set 0 bindings 0-6, set 1 samplers)
  are indexed by **title slot**.
* So every slot change needs a host descriptor at that slot: PE compares heap pages (9.6 ms/frame:
  650k slots looked at, 72k new records), sends SLOTS events; vkback resolves each (12 ms at
  Execute + 8 ms descriptor-bytes helper).
* GPU "sync" class is barriers + exact copies of unaligned buffer views, not descriptor copies.

Target (`BOXON_DIRECT_DESC=1`, translation switch in the shader-cache key, off until validated):
1. **The shader reads the record at the slot's title address**, as the console reads its V#
   with `s_load` at that address: heap title base (new host word) + the byte offset `heap_index`
   already computes; one 8-byte scalar load (`Lower::memory`, title space) when uniform.
2. Decode by kind, in the shader:
   * **CONSTANT** -> by-address access at the record's address, bounded by its size (no host
     descriptor at all; CBV reads become title-space raw loads).
   * **PLACED buffer** -> address + the shape's stride/first/count from a small GPU shape table
     (written once per new shape: `ViewShape` events already cross) -> by-address access.
   * **TABLE** -> `createHandleFromHeap(i)`: host descriptor arrays indexed by **view-table entry**,
     written once when the entry is made / re-pointed (`ViewEntry`, `ViewForget` events), never per
     slot write. Textures, typed buffers, samplers, UAV counters keep their host descriptors there.
   * **PLACED texture** -> becomes a TABLE entry at creation (PE: `create_placed_srv/uav` of a
     non-buffer shape takes a deduplicated table entry), so the image is found by index.
3. PE: with every slot direct, `sync_heaps` page comparison, `SentSlots` and the SLOTS events are
   not needed for shader reads; what remains is the per-entry stream (proportional to distinct
   views, not to slot writes). Texture use tracking (today hung on slot reads) moves to pass C.
4. vkback: `live/slots.rs` slot pipeline, `slotwrite.rs`, `descjob.rs` per-slot jobs, `exact.rs`
   unaligned copies go away for direct shaders; view-table writer added.

Order: census first (which kinds the 72k/frame are, `BOXON_DESC_CENSUS=1`, run vk93), then
CONSTANT + PLACED buffers (shader-only, no host change), then TABLE indexing, then retiring the
slot pipeline. Each step translates all store containers offline (`translate-dir`, failures = 0)
before a game run.

## Step 1 implemented (2026-12-05, `BOXON_DIRECT_DESC=1`, off by default, in the shader cache key)
* Census (vk94, gameplay, mirrored records per frame): nulled 17-22k, CONSTANT 12-15k, PLACED
  16-35k, TABLE 15-17k.
* Translator: `heap_index` (the one place every view-heap access gets its index: handles, raw twins,
  t255 strides and view addresses) reads the slot's record from title memory (host words 0x107/0x108:
  the heap start vkback subtracts; one guard-free raw load of 3 dwords) and, for a view-table entry
  (tag "vVIE", kind 0, `i < VIEW_ENTRIES`), returns host index `VIEWS_AT + i` (0x140000 + i, between
  the title's 1,245,184 slots and the raw twins at 2^21); otherwise the slot index as before.
  Constant buffer views named whole (kind 1) are read by address with their size bound in the scalar
  constant path (`constant_by_address`). Samplers unchanged.
* PE: every view-table entry made sends one virtual slot read at `VIRT_SLOTS + 32 i`
  (0x7e00_0000_0000) with its record; a forgotten entry sends a null one. vkback registers that range
  as a view heap whose slot index is `VIEWS_AT + i`, so its existing slot pipeline writes the entry's
  descriptors (view, raw twin, stride and address tables) once per entry.
* Kept for now (step 2): the host still writes the title's heap slots as before, so mechanisms keyed
  on slot reads (texback, depth twins, exact copies) keep working; PLACED views keep the slot path
  (as entries they would never be freed: no resource object to forget them by).
* Offline: the 53 heaviest compute shaders translate and compile (driver); full store translation
  in direct mode running.
* Step 2: stop sending/writing TABLE (and nulled) heap slots once the slot-read hooks are keyed by
  image instead of slot; PLACED buffers by address with a GPU shape table; then the PE heap sync goes.
* Tests (2026-12-05): vkshader lib tests 347 passed, 0 failed, 5 ignored (release), with pass B step 1
  and the G page marks in the tree. Full-store direct translation: 25,694 translated, the same 195
  geometry containers refused as without it.

## Step 2 implemented (vkback only, `BOXON_DIRECT_SKIP=1` with `BOXON_DIRECT_DESC=1`, off)
* A title view-heap slot read whose record names a view-table entry the shaders reach directly
  (`direct_entry`: tag, kind 0, `i < VIEW_ENTRIES`; the same test as vkshader's `heap_index`) is no
  longer resolved or written, in the serial slot path (`live/slots.rs`) and in the parallel lists'
  precheck (`live/execpar.rs`); an in-list read runs the slot hooks (texback, depth twins, exact
  copies) on the entry's own index `VIEWS_AT + i`, set when its virtual slot was written. Sampler
  heap slots and every other record kind keep the slot path. Counter line every 300 presents.
* No translation change: A/B against step 1 on the same pipeline cache.
* Left for step 3: the PE side still compares heap pages and sends those slots (9.6 ms/frame of
  its sync); PLACED views (largest share) still per slot (by address with a GPU shape table).
* Step 3 (part, PE): with `BOXON_DIRECT_SKIP=1` the heap sync no longer sends slots whose record
  names a directly read view-table entry (`descriptor/sync.rs`); in-list reads are still sent (they
  drive the hooks). The page comparison itself goes only when every kind is read directly.
* Placed views (largest share): with `BOXON_DIRECT_DESC=1` a placed view is a view-table entry,
  keyed by address and shape without filler words, so the direct path covers placed buffers and
  textures alike (no shape table needed). Entries are never forgotten: a view names an address and
  stays valid across remaps (texture refills are pass C's); a full virtual range keeps the inline
  record and the slot path. Count in the census line.

## Prerequisites and audit (2026-12-08, branch `xuma/pass-b`, not run in the game)

performance-architecture-audit.md C1 names two things to settle before direct mode is run
again: a check of the one assumption direct descriptors make about the title, and the device
loss of vk110-vk127. Paths below are relative to `runtime/`.

### The stability check (CONTRACTS.md C9.4, `greenfield/vkback/src/slotstable.rs`)
* **What is assumed.** A direct shader reads a slot's record when the GPU executes the work, as
  the console's GPU does. Our GPU runs later relative to the title's CPU, so a record the title
  rewrites after it recorded a call and before the submission that runs it has completed is read
  with its new words by work recorded with the old ones. The slot path does not have this: it
  shows each op the words of its call (C9.4, slot scopes).
* **The check.** The slots each list call read through a table (the words at the call, as
  boxon-gpu-vk `draw::State::bind` sends them) are kept with the serial their op is submitted
  with at the latest (`live/slots.rs:403`). When the timeline reaches that serial, before the
  completion is told to the title (`greenfield/wine/vkback-bridge/src/lib.rs:921`: the fences
  behind it move afterwards, so a write of the title after it has learnt of the completion is
  never counted), the same slots are read again from title memory, a 4 KiB page at a time, on
  the watcher's thread (never the renderer).
* **Direct mode** (`BOXON_DIRECT_DESC=1`): always on; three rule-32 kinds (an abort under
  `VKB_STRICT=1`): a record rewritten before its submission completed; one slot read with two
  records by calls of one submission; a call that reads a record naming a view-table entry at an
  older generation (the slot path shows nothing there, a direct shader does not see generations
  and shows the entry's current view).
* **Slot path** (direct mode off): with `XUMA_C9_EVIDENCE=1` the same counts are evidence only.
  One run of the current store says what direct mode would meet, before any bake.
* **Line** (every 300 presents): "C9.4 records read by calls (...): kept, compared at their
  submission's completion, changed since the call, read with two records in one submission,
  page not readable, stale entries read, dropped; comparing N ms".
* **Limits.** Slots a program picks by an index it computes are named by no call (329 twin
  slots are reached only that way, performance-architecture-audit.md C1): not covered. A record changed and changed back
  inside the window is not seen. The existing PE-side counter ("words changed since the call
  was recorded", 343 of 33.6 M in vk196) compares at the Execute; this one at the completion,
  which is the window direct mode adds.
* **To decide with the first evidence run**: the console's GPU cannot run a list before its
  Execute, so a record rewritten between the call and the Execute is read with the new words on
  the console too; C9.4 today names the call's words "the console's content". If the evidence
  run shows changes, the two windows (call to Execute: the PE counter; Execute to completion:
  the difference) say which statement of C9.4 the title needs. No contract text is changed
  before that run.
* **Cost when pass B is final.** The check needs the per-call table reads the slot pipeline
  sends today. Once those events are deleted for shader reads, keeping the check means keeping
  that capture under STRICT (and evidence) only: a decision for after the validation runs.

### Audit of direct mode for the device loss (vk110-vk127)
Known from the runs: only in direct mode, 200-350 presents after world entry, not the entry
descriptors' contents (vk123: every class null, still lost), not the record read's window bound
(vk125), not pass C's drops (vk127). Since then the slot store (every descriptor write reaches
the device's buffers with a submission's slot update, in queue order: C4), the C9 lifetime
rules and the breadcrumbs exist. Read for this audit: the translator's added code
(`vkshader/src/emit/lower.rs` `heap_index`, `slot_record_at`, `constant_by_address`,
`fetched_index`, `raw_twin`, `heap_view_address`; `emit/shader.rs` `heap_handle_at`), vkback's
slot writer for entry indices, the PE's entry events.

| Candidate | Verdict | Where |
|---|---|---|
| An index past the host arrays | Not possible: bindings 0-3 hold 2^21 descriptors, 4-6 2^22 (`vkback/src/lib.rs` `desc_counts`); `VIEWS_AT + i` < 2^21; the raw twin is `umin(index, 2^21 - 1) \| 2^21`; the stride and address tables are clamped at 2^21 - 1 | `lower.rs` `raw_twin`, `heap_view_address` |
| The entry on the heap's null slot | **Found**: `VIEW_ENTRIES` let entry 786,431 sit at host index 2^21 - 1, the null slot every out-of-range index is clamped to (`set_view_heap_limit`). With 780k placed entries in three minutes (vk109) the range filled. Fixed: one entry fewer, `entry_index` | `emit/shader.rs:228`, `vkback/src/direct.rs:10` |
| A record read outside the title window | Not possible since vk125: the address is bounded to the 2^37 window, which is one sparse buffer (`umem` `TITLE_ADDRESS_BITS`); an unbound page reads zeros | `lower.rs` `slot_record_at` |
| A constant buffer view's address past 40 bits | **Found** (wrong data, not a fault): the record carries 47 bits, `memory` keeps 40: the high bits were dropped and the low 40 read. Fixed: such an address is past the window (zeros) | `lower.rs` `constant_by_address` |
| The record read inside a slot | **Found**: a load of a descriptor's second half read "the record" at the slot's byte 16: no tag, so the title slot's own host descriptor was used, which the skip no longer writes (null). Fixed: the record is read at the slot's start | `lower.rs:9458` |
| A per-lane descriptor | **Found**: `fetched_index` kept the title's slot index (null with the skip). Fixed: each lane's record, as `heap_index` | `lower.rs:9360` |
| A view-table entry forgotten while in flight | Covered since C4: a freed entry cools until the frame after its release is done on the GPU (`Views::release_cooled`), its virtual slot is nulled then, and the null reaches the device with a later submission's slot update. A stale record that still names the entry then shows nothing; after the entry's reuse it shows the new view: detected at the call (stability check, third kind), not prevented | boxon-gpu-vk `descriptor/views.rs` |
| The virtual slot range | **Found** (three host defects, none a GPU fault): an entry written again was read as title memory at 0x7e00... and dropped (null for the run); the slot cache's flat range went to the virtual range (the larger one), every title slot on the paged path; and with the skip the view-address words of a table (`USER_VIEW_ADDRESS`, the TLAS lookup) were answered from the title slot's old address | `live/slots.rs:356`, `:422`, `live/execpar.rs:702`, `slotwrite.rs:107` |
| A title slot given to an entry | **Found**: with the skip, an image an earlier record showed at the slot stayed "shown" (never evictable), its hooks armed. Fixed: `slot_given_to_entry` | `slotwrite.rs:123`, `live/slots.rs:589` |
| Raw twins, t255 strides | Written for an entry index by the same writer as a title slot's; indices bounded as above | `vkback/src/bufview.rs` |

**The loss is not explained by reading.** Nothing found hands the GPU an address or an index
outside its buffers. What a run logs to settle it (all in the tree):
* `VKB_BREADCRUMB=1`: at the loss, the draws and dispatches started and not finished, and now
  their programs by container hash (`crumbs::open_pipelines`, `live.rs:438`): the faulting
  program can be translated in direct mode and read offline.
* The same report says the last serial submitted and completed. No open op with a submission
  outstanding means the fault is in the renderer's own work (slot update, fills, copies, RT
  builds), which has no breadcrumbs.
* `VK_EXT_device_fault`'s report (`umem` `fault_report`), unchanged.
* The stability check's line: a loss right after "changed since the call" grows points at a
  record read mid-rewrite.
* `VKB_DIRECT_NULL=<classes>` (existing) still bisects by view class.

### Step 2, state after this branch
Done, behind the existing switches:
* Every access path of a view-table entry is direct (uniform, per lane, chosen by a condition or
  control flow), read at the slot's start.
* The host's view-address words and retries work for entries; a title slot given to an entry
  holds nothing.

Not done (the remaining work of the audit's C1 "Solution", in dependency order):
1. **CONSTANT in every path.** Today only the scalar constant path reads by address
   (`lower.rs:7895`); a constant buffer view reached through a handle (per lane, picked from the
   heap, read as a raw twin) keeps the title slot's host descriptor. Each such path needs the
   by-address form with the view's size bound.
2. **PLACED buffers by address.** The record holds the address (40 bits) and a shape number.
   Needs a GPU shape table (first element, count, stride, typed or raw: written once per
   `ViewShape` event, in the t255 buffer after the TLAS keys) and by-address forms of every
   buffer access that goes through a handle today (typed loads, structured loads and stores,
   raw twins, the record count `descriptor_data` rebuilds, unordered stores and counters), each
   with the view's bound (the console's range rule, C7). This is the largest share of the 71 k
   records a frame (16-35 k) and the reason exact copies exist.
3. **PLACED textures as entries with a release rule.** `BOXON_DIRECT_PLACED=1` makes every
   placed view an entry that is never freed (vk109: the range filled in three minutes, mostly
   frame-ring buffers). With 2 done only textures remain; they need a rule for the end of an
   entry (the title copies records as bytes, so nothing says when the last one is gone).
   Proposed: an entry is released when its image is let go for a source that is gone
   (srclife.rs) or superseded at its address, with the generation in the record and the
   stability check's third kind as the guard; to decide with the lead.
4. **Hooks re-keyed by image** (closure C2/C4). Today `read_hooks` runs on table reads: depth
   twins (`twin.rs`), write-backs by kind (`texback.rs`), exact homes (`exact.rs`), and the
   residency sets (`naming`, `unnamed`, `shown`). Without per-slot events: a twin is brought up
   to date where its depth image is written and read where the store reflection says a program
   samples it; write-backs by the image's GPU writes, not by reads; exact homes go with 2; and
   "in use" for the budget cannot come from slots any more: it needs either the entries'
   lifetime (resources) plus a use mark for placed textures written by the shaders (one bit per
   entry, as `BOXON_PAGE_USAGE` does per page), or the draws' reflection. Not designed further
   here: it decides what the budget evicts and needs the lead's choice.
5. **Deletions**, once 1-4 are validated by runs: `sync_heaps`' page comparison and the heap
   page guards (boxon-gpu-vk `descriptor/sync.rs`, `watch.rs`), SLOTS events for shader reads
   (`record.rs`), the slot cache and `slot_reads` at the Execute (`live/slots.rs`,
   `slotcache.rs`), per-slot `descjob` work, `exact.rs`, `slotstore` shrunk to the entry tables;
   `PARALLEL_SLOTS_MIN`, `BOXON_DIRECT_SKIP`, the dedupe. Then direct is the only path.

Why 1-4 are not in this branch: each is a translator or residency design whose result only a
picture and a STRICT run can validate, and 2 alone touches every buffer access form of a
15,000-line lowering. The switches stay off; nothing here is a fallback to keep.

### Lead's decisions (2026-12-07 evening)
* Item 3 (release of a placed texture's entry): **a Ghidra audit first** of how the title makes,
  copies and recycles its placed views (its descriptor writers, the heap ring, the frame-ring
  buffers of vk109), before a rule is chosen. Fable's proposal (released with its image, the
  generation in the record, C9.4's third kind as the guard) stands as the candidate.
* Item 4 ("in use" for the budget without per-slot events): **a use bit per entry written by the
  shaders** (as `BOXON_PAGE_USAGE` does per page), with the entries' lifetime for resources: the
  use measured on the GPU, not the draws' reflection.

### Second branch (2026-12-08, `xuma/pass-b2`, not run in the game)
Paths relative to `runtime/greenfield/`.

**Item 1, done: constant buffer views by address in every access path.** One helper
(`vkshader/src/emit/lower.rs` `constant_dwords`) serves the three places a constant buffer view
is read through a heap descriptor: the scalar load from a table (`smem`), the scalar load from a
view the program picks from the heap (the arm the stride table sends to a constant buffer), and
the per-lane load of a dynamically indexed array (`buffer`). The slot's record is found for any
descriptor source (`source_record`: the same in every lane, each lane's own, chosen by a
condition or by control flow; `title_slot` gives the title's slot first). Where the record names
the view whole (tag, kind 1) the dwords come from title memory at the record's address, each
bounded by the record's size (a dword past it reads 0, as a constant buffer read past its end);
for any other record the host's descriptor is read, as before. Only one of the two runs.
Left on the slot path: a constant buffer view too large or too unaligned for the inline record
(boxon-gpu-vk `constant_words` refuses 4 MiB and more: it is a view-table entry then, read
through its entry's descriptor).

**Item 4, part: the use bit.** The mark exists since the material tracker's level 3: a texel
read (sample, gather, load) through a heap descriptor sets one bit per host index, under the
reading lanes' guard, at most one atomic per distinct index per wave (`emit_mark`,
`MATTRACK_SAMPLED_AT`: 2^21 bits, so a view-table entry's own index has its bit). It is now on
with direct descriptors as well (`emit/shader.rs` `use_marks`), and the host takes the bits once
per present for every consumer (`vkback/src/entryuse.rs`: `entry_use_take`, the present each
index was last marked at, the tracker reads the same list). Line every 300 presents: "pass B use
marks: marked, of them view-table entries, read with a null descriptor; entries showing a
texture copy now, of them unmarked for 120 presents".
Not done, and why:
* **The budget does not act on the marks yet.** In direct mode with the skip an image is shown
  by its entry's descriptor for as long as the entry lives, so the reserve never finds it idle
  (`naming` never falls to 0). A rule "unmarked for N presents => may go" needs an eviction that
  nulls the entry's descriptor and makes the image again when it is next used. **The marks say
  that after the fact**: the first frames that sample an evicted entry read a null descriptor
  (at least one frame, until the next take, the image creation and its fill). The slot path
  never shows such a frame (a slot write names the texture before its use). So the rule trades
  a possible wrong frame for memory; the line's "read with a null descriptor" and "unmarked for
  120 presents" counts say how often that would be and how much memory is at stake. To decide
  with those numbers: N, whether entries of resources (alive as long as the title's object) are
  ever evicted, and whether a null read after an eviction is a rule-32 error.
* **Depth twins and write-backs.** Both act on reads of *unordered* slots (`twin_read`,
  `texback_read`) and must run before the list closes (the write-back's bytes are in title
  memory before the fences move), so a mark read at the next present is too late for them. They
  need what closure C2 lists: the slots a program can store through, from the translator's
  reflection, read at the call by the PE side (a few per program, not every table read). With
  the skip they work today: in-list reads are still sent and run the hooks on the entry's index.
* **Exact homes** go with item 2.

**Item 2, not done: placed buffers by address.** Read for it: `buffer` (every vector buffer
load, store and atomic), `smem` (scalar loads), `descriptor_data` (the record count), `slot_word`
(the stride of a picked buffer), `view_address` and `heap_view_address` (the address words),
`root_memory` and `root_address` (the existing by-address form for root views: the handle
becomes the title window's, the offset the title byte, the bound `inside`). The design that
fits the code:
* One by-address form for every raw or structured buffer access in direct mode, whatever the
  record's kind, through the existing `root_memory` machinery: address and size from the record
  (CONSTANT: inline; PLACED: the record's address plus the shape's first element times its
  stride, size from the shape; TABLE: the entry's address from `VIEW_ADDRESSES` and its size
  from a new table by host index), the console's range rule as `inside` (mode 3: first byte for
  a load, every byte for a store), no descriptor and no exact copy.
* Host tables in the t255 buffer after the TLAS keys: `VIEW_SIZES` (a dword per host index,
  written by `write_buffer` beside the stride and the address) and `SHAPES` (16 bytes per shape:
  byte offset, bytes, stride and flags; written once at the `ViewShape` event, which vkback
  already applies to its view table). boxon-gpu-vk keeps inline placed records only for shapes
  below the table's size.
* Typed buffer views (a format the driver converts: `bufferLoad` through a texel buffer view)
  stay on descriptors: the PE side keeps sending the slots of placed shapes with a typed
  format; raw and structured shapes are no longer sent.
* The five consumers of a host answer by slot change together: the stride of a picked buffer,
  the record count, the two address words, the raw twin.
Why it is not in this branch: it changes every buffer access form at once, and its test needs
the Vulkan test host to carry records, sizes and shapes (it carries records and title memory
today: the item 1 test). Shipping part of it would leave shaders with two bound rules. Next
step, in order: the test host's tables, the scalar SRV path, `buffer`, then the PE filter.

### Offline check (2026-12-08)
The store's 25,889 containers translated with this branch's translator (a private build of
`translate-dir`, `BOXON_HW_RT=1`, four threads): 25,694 translated and 195 refused without
direct mode; 25,694 translated and the same 195 refused with `BOXON_DIRECT_DESC=1` (identical
failure lists). Not done: a driver compile of the direct translations (`vk-xlcost`).

**Offline, second branch.** Before the merge of G1: every one of the store's 25,694 translations
without direct mode is byte-identical to the first branch's; with `BOXON_DIRECT_DESC=1` 25,694
translated, the same 195 refused. After the merges of G1 and G2: the same counts and identical
failure lists. 60 direct compute translations compile on the driver (`vk-xlcost`; the tool then
dies at one program on the direct and the classic translations alike).

### Runs to make after the second branch (2026-12-08)
The four runs below stand; with `xuma/pass-b2` merged, runs 2 to 4 (one bake) also carry item 1
and the use marks. What they must show in addition:
* Run 2 (`BOXON_DIRECT_DESC=1 VKB_BREADCRUMB=1`): the picture equal with constant buffer views
  read by address (a wrong constant shows at once: transforms, colours, exposure); "addresses
  past the title window" (`past_report`) not higher than without direct mode (a record whose
  address is no title memory reads zeros and is counted there); the line "pass B use marks":
  "marked" and "of them view-table entries" above 0 in play, "read with a null descriptor" (how
  many texel reads met a null entry: with the slot path's rule every one is a texture not shown).
* Run 3 (`+ BOXON_DIRECT_SKIP=1`): the same line's "entries showing a texture copy now" against
  "of them unmarked for 120 presents": the memory a rule by use would free, to decide the
  budget's rule on (item 4). No acceptance on it.
* Not measurable yet: "slot reads at the Execute" under 5 ms (constant and placed slots are
  still written by the host: the shaders stop reading the constant ones, the host does not know
  that yet; the PE-side filter comes with item 2, when no handle path is left for buffers).

### Runs to make (in order; each on the reference save, `BOXON_HW_RT=1`)
1. **Evidence, slot path, no bake** (commits without the translator change): `XUMA_C9_EVIDENCE=1`,
   non-STRICT. Read the "C9.4 records read by calls (slot path: evidence)" line: "changed since
   the call" and "read with two records in one submission" over "compared". 0 or a handful of
   one kind: direct mode can be run. Thousands: say which slots (the PE counter gives the part
   before the Execute) before any bake. Also the memory line's "reserve searches at presents N,
   left out with nothing changed M" and the profile's `present: pipelines` against vk230
   (audit C3 acceptance: Present under 2 ms p50 at the limit; evictions and overruns unchanged).
2. **Direct, step 1** (bake): `BOXON_DIRECT_DESC=1 VKB_BREADCRUMB=1`, non-STRICT. Picture equal
   (console | A | B), "descriptors written at view-table entry indices" > 0, the three C9.4
   kinds in the rule-32 inventory, and either no loss past present ~2,000 after world entry or
   the loss report (open programs, serials).
3. **Direct, step 2** (same bake): add `BOXON_DIRECT_SKIP=1`. "slot reads left out" grows,
   "slots whose earlier view was let go for an entry" is small and stops growing, picture
   equal, "slot reads at the Execute" lower by the TABLE share (15-17 k of 71 k a frame).
4. **STRICT** of 3 (`VKB_STRICT=1`) only when 2 and 3 show no new rule-32 class.
The audit's acceptance for the whole pass (0 slot reads for directly read kinds, "slot reads at
the Execute" under 5 ms p50, no new rule-32 class, picture equal) needs items 1-4 above; runs
2-4 validate what exists and settle the device loss.
