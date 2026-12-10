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
Paths relative to `runtime/`. Everything below is behind `BOXON_DIRECT_DESC=1` (the translation)
and `BOXON_DIRECT_SKIP=1` (the host and PE leaving the slot work out), both off by default.

**What a direct shader reads, by record kind.**

| Record at the slot | Shader | Host | PE |
|---|---|---|---|
| view-table entry (kind 0): texture, typed buffer, unordered view | the entry's own descriptor (`VIEWS_AT + i`), written once per entry | one write per entry; nothing at the title slot | slot not sent; a call's read sent only where the renderer acts (unordered, typed buffer, structure) |
| view-table entry: raw or structured buffer | by address: the entry's address, bytes and stride from the host's tables (`VIEW_ADDRESSES`, `VIEW_SIZES`, `SLOT_STRIDES`) | the three table entries, once per entry; no exact copy | slot and reads not sent |
| constant buffer view named whole (kind 1) | by address, inline address and size | nothing | slot and reads not sent |
| view of placed memory (kind 2), raw or structured buffer | by address: the record's address plus the shape's row (`VIEW_SHAPES`) | one row per shape, once | slot and reads not sent |
| view of placed memory, typed buffer or **texture** | the title slot's host descriptor (slot path) | per slot write, as before | sent, as before (**item 3**) |
| no record | no view (reads 0, stores dropped) | a null only where it held something | sent once if a view was sent before |

**Item 1, constant buffer views** (`greenfield/vkshader/src/emit/lower.rs` `constant_dwords`,
`constant_by_address`): by address in the three places a constant buffer view is read through a
heap descriptor, for any descriptor source (`source_record`, `title_slot`), each dword bounded
by the record's size, read from the view's very byte.

**Item 2, buffers by address** (`lower.rs` `direct_view`, `direct_memory`, `direct_load`,
`direct_store`, `exact_dwords`; `intersect.rs`). One form for every raw or structured access:
vector loads, stores, atomics, byte and 16-bit accesses, explicit-format loads (`buffer`),
scalar loads (`smem`), the record count and the address words (`descriptor_data`,
`view_address`, `heap_view_address`), the stride of a picked view, a structure held in a buffer
view. The rules:
* a load reads from the view's very byte; each dword whole inside the view's bytes, else 0;
* a store goes only if all its bytes are inside; at a byte off 4 it writes the two dwords that
  hold each value with and/or pairs on its own bits;
* an atomic at a byte off 4 touches nothing and is counted past the title window (rule 32);
* an address past 40 bits is no title memory (zeros, counted past the window);
* a program that stores to buffers loads by address through the writable root.
Found on the way (GPU test): the Vulkan host's raw load at an address not on 4 bytes gives the
dword that holds the byte. Item 1's first form read unaligned constant buffer views two bytes
off; `exact_dwords` is the fix and the reason exact copies are not needed for these views.
Host: `greenfield/vkback/src/direct.rs` (`shape_row`, `shape_by_address`, `record_by_address`),
`bufview.rs` (`write_shape_row`, the size entry, no exact copy), `descjob.rs` (the store's keys),
`live/slots.rs` and `live/execpar.rs` (the skip). PE: `crates/boxon-gpu-vk/src/descriptor/
views.rs` (`shape_limit`, `SHAPE_BY_ADDRESS`), `sync.rs` (`read_directly`), `sent.rs`
(`host_view`). One rule for "read by address alone" on both sides: vkshader
`buffer_view_by_address`.

**Item 4, use and hooks.**
* *The use bit* (`emit/shader.rs` `use_marks`, `lower.rs` `emit_mark`; vkback `entryuse.rs`):
  texel reads mark the host index their descriptor was read at; taken once per present.
* *The budget's rule* (`entryuse.rs`, `residency.rs`): a copy shown only by view-table entries
  none of which was marked or written for 120 presents is a candidate of the same reclaimer.
  The slot path's rule is one frame; 120 is a first value with no run behind it. **A texel read
  that reaches an evicted entry is a rule-32 error**, and the entry is written again (the copy
  made again) at the next Execute. Decision taken here: said aloud rather than prevented,
  because nothing can prevent it structurally: the use is known after the fact. If runs show
  the error, the copy was not idle and the value is wrong (or entries of that kind must not be
  evicted by use): the line gives the counts.
* *Depth twins* (`twin.rs` `twins_before_op`): a shader view's read no longer brings the depth
  texture up to date from its twin (no such event); the depth texture is given the twin's
  contents before the first draw or dispatch that does not itself use the twin.
* *Write-backs* (`texback.rs`): unchanged, they act on unordered slots.
* *What the PE still sends per call* (`descriptor.rs` `read_is_sent`): reads of unordered views
  (the store reflection: what a program can store through), typed buffer views and constant
  buffer views that are entries (exact copies of unaligned ones), ray-tracing structures (the
  top-level lookup), views of placed textures (item 3). Under `VKB_STRICT` or
  `XUMA_C9_EVIDENCE=1` every read, for the C9.4 check.

**Item 3, not done: placed textures.** The one record kind still on the slot path with volume
(typed placed buffers are the other). What the Ghidra audit has to tell before a rule is chosen:
1. Where the title writes a placed texture's record (its `CreatePlaced*View` callers: per frame
   into the frame ring, or once into a table it keeps), and whether it writes the same view
   (address and shape) again every frame or copies an earlier record's bytes.
2. Whether a record can outlive its texture: is a slot of the frame ring ever read by a draw
   recorded in a later frame than the one that wrote it.
3. How many distinct (address, shape) placed textures are live at once, and how fast addresses
   are reused for another texture (the streaming pool's reuse): this bounds the entries and says
   whether "an entry lives as long as its copy" loses anything.
4. Whether the title ever reads back a descriptor's bytes (compares, hashes) rather than only
   copying them: an entry record has other bytes than the inline record.
With 1-3 the candidate rule can be judged: a placed texture is a view-table entry keyed by
(address, shape); the entry is released when its copy is let go for a source that is gone or
superseded at its address; the generation in the record and C9.4's third kind guard a stale
record. The code path exists (`BOXON_DIRECT_PLACED=1`, `descriptor/views.rs`), without a release.

**Deletions, not done, and why.** With items 1, 2 and 4 the slot pipeline has no work left for
the kinds above, but it still carries placed textures and typed placed buffers, and it is the
only validated path: nothing here has run in the game. Deleting `sync_heaps`' comparison, the
heap guards, the slot cache, `slot_reads`, per-slot `descjob` work, the raw twins and `exact.rs`
now would remove the path every STRICT run was validated on, for one no run has shown a
picture of. The order that closes B without a period with no validated path:
1. the runs below (evidence, direct, direct with skip, STRICT);
2. item 3 after the Ghidra audit, and typed placed buffers as entries with it (same release
   rule), so that no record kind needs a slot write;
3. one run of that, then direct becomes the only translation and the slot pipeline is deleted
   in one change: `descriptor/sync.rs` page comparison and `watch.rs` heap guards, `sent.rs`,
   `copied.rs`, SLOTS events (`record.rs`) but the store-reflection reads, `live/slots.rs`,
   `slotcache.rs`, `slotwrite.rs` but the entry writer, per-slot `descjob`, the raw twins
   (`RAW_TWIN`, `raw_views`), `exact.rs`, `slotstore` shrunk to the entry tables,
   `PARALLEL_SLOTS_MIN`, the dedupe, `BOXON_DIRECT_*` and `BOXON_VIEW_INLINE`.

### Acceptance (performance-architecture-audit.md), state after the second branch
| Criterion | State | Evidence |
|---|---|---|
| C1: 0 slot reads for directly read kinds | **met by construction for entries, constants, raw and structured buffers; not met for placed textures and typed placed buffers (item 3); not measured** | host: `live/slots.rs` skip (`DIRECT_SKIPPED`, `DIRECT_BY_ADDRESS`); PE: `sent::host_view`, `read_is_sent` (`READS_NOT_SENT`); the run's lines give the counts |
| C1: "slot reads at the Execute" under 5 ms p50, under 15 ms at scene changes | **not measured; cannot be met before item 3** if placed textures are a large share of the 16-35 k placed records a frame (the census does not split them: `BOXON_DESC_CENSUS=1` in run 3 does, with this branch's "placed" count against "left out as buffer views read by address") | none yet |
| C1: no new rule-32 class | **not measured**; new classes exist by design and must stay at 0: the three C9.4 kinds, "a shape of placed views past the shape rows", "a texture copy the budget evicted as idle was sampled", an atomic at a byte off 4 (counted past the window) | unit and GPU tests only |
| C1: picture equal | **not measured** | GPU tests of each access form on the Vulkan test host; no game frame |
| C3: Present under 2 ms p50 with VRAM at the limit; evictions and overruns unchanged | **built (first branch), not measured** | `c3_the_reserve_searches_only_when_a_copy_may_have_become_evictable`; the direct contract test: 5 searches, 277 presents left out |
| GPU time not higher than the slot path's (the audit's GPU side is the tied limit) | **not measured; at risk**: the driver's code of 150 compute programs has 13 to 50 times the by-address loads and stores of the slot path's (static: the past-the-window count's branch at every access, record and table reads not shared between a descriptor's accesses), buffer descriptor loads down 85 %, VGPRs +34 % | `vk-xlcost` on the same programs, direct against slot path (STATE.md 2026-12-08); the run's host line (GPU ms) and gpuprof, same scene, both arms |
| C9.4 for direct records | **check built; evidence run not made** | `slotstable.rs` tests |
| C4 (lifetimes): an entry's descriptor under work in flight | **held by the slot store and `release_cooled`** (first branch's audit); the budget's eviction of an entry's copy nulls the entry with the next submission's slot update and retires the image behind it | `direct_contracts.rs` |

### Runs to make after the second branch (2026-12-08)
The four runs below stand (one bake: pass B, G1, G2). With `xuma/pass-b2` merged they carry
items 1, 2 and 4, and must show in addition:
* Run 1 (evidence, slot path): unchanged.
* Run 2 first of all: **GPU ms of the host line against run 1's, same scene** (the direct
  shaders carry more by-address code: see Acceptance). If the GPU side is slower by more than
  the run-to-run noise, stop there: the record and table reads must be shared between a
  descriptor's accesses (and `XUMA_LOWER`'s NO_DIAG taken) before the pass is judged.
* Run 2 (`BOXON_DIRECT_DESC=1 VKB_BREADCRUMB=1 XUMA_C9_EVIDENCE=1 BOXON_DESC_CENSUS=1`): the
  picture equal with buffers and constants read by address (geometry, skinning, lights and
  culling read buffers: a wrong bound or address shows at once); "addresses past the title
  window" not higher than without direct mode, and its per-shader table empty of new programs
  (an atomic at a byte off 4 and an address past 40 bits are counted there); the "pass B use
  marks" line: "marked" and "of them view-table entries" above 0; no "a shape of placed views
  past the shape rows".
* Run 3 (`+ BOXON_DIRECT_SKIP=1`, still with `XUMA_C9_EVIDENCE=1` so that every read is sent
  and checked): "slot reads left out" and "left out as buffer views read by address" grow;
  "slots whose earlier view was let go" small; the PE's sync line "whose record was new and was
  mirrored" lower by the entries, constants and placed buffers; "slot reads at the Execute"
  lower by the same share; the census's "placed" against "left out as buffer views read by
  address" gives the placed textures' share (item 3's size); "copies evicted as idle by their
  entries' marks" and **"sampled after such an eviction" = 0**; picture equal, depth-twin users
  included (tiled lighting, anything that reads depth after it).
* Run 3b (the same without `XUMA_C9_EVIDENCE`): the PE line's "reads of directly read views not
  sent" grows; `run_list`'s "slot reads in lists" falls; picture and rule-32 inventory as run 3.
* Run 4 (`VKB_STRICT=1` on run 3's switches): only when 2 and 3 show no new rule-32 class.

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

## Item 3: Ghidra audit of the placed views (2026-12-08, vk249 `XUMA_PLACED_CALLERS=1`)

The diagnostic counted 18,998,818 placed views over 424 s of play, at 8 title call sites. Return
addresses, RVAs in the title:

| Site | Kind | Calls | Distinct records | Seen again | Range |
|---|---|---|---|---|---|
| +0x4d9de06 | srv | 11,149,947 | 200,000+ | 5,398,826 | 0xaf80020..0x15973518 |
| +0x4d9f369 | srv | 6,312,563 | 200,000+ | 904,508 | 0xaf80000..0xca7ffa0 |
| +0x4ecc821 | srv | 723,598 | 200,000+ | 353,997 | 0x0..0x107e1a0000 |
| +0x4e32624 | srv | 507,133 | 191,943 | 315,190 | 0xaf8daa0..0x15973518 |
| +0x4eecc79 | srv | 123,096 | 63,082 | 60,014 | 0xaf80150..0xca7fe50 |
| +0x4e31ccb | srv | 100,468 | 19,910 | 80,558 | 0x109e4e80..0x11d72000 |
| +0x511f267 | uav | 76,812 | 21,918 | 54,894 | 0xca80000..0x11d7f100 |
| +0xa71edb | uav | 5,201 | 1,505 | 3,696 | 0xca80000..0x10daf860 |

Decompiled (Ghidra project title-1021; code not in the repository):

* **FUN_144d9dce0** (+0x4d9de06, the largest): a typed buffer SRV over a GPU address.
  - The view: format `param_6`, buffer dimension, default component mapping.
  - The device call: vtable +0x230.
  - The destination: the descriptor handle of entry `(param_2 & 0xffff) >> 2` of a table of 32-byte entries kept in the owning object (`+0x1fa20`).
  - Afterwards, bit `param_2 & 3` is set in a dirty mask (`-0x12760`): four versions of the entry, a rotation by frame or by use.
  - An address inside the CPU upload range (`_DAT_149e1dac0`, size `..ac8`) is moved to its GPU alias (`..ad0`) first.
* **FUN_144d9f200** (+0x4d9f369):
  - allocates `param_4` bytes (often 0x80) from a linear allocator by frame (`-0x12780`), and copies the data in;
  - creates a raw SRV (format 0x27, flag RAW) over that transient address, into entry `param_2` of the same kept table.
* **FUN_144ecc800** (+0x4ecc821): a thin wrapper.
  - Calls the same creation (+0x230), then `FUN_144ecc830(handle, 0)`.
  - Its callers (the textures, range up to 0x107e1a0000) are not yet read.

Answers to the four questions (Fable's report), for the two largest sites (91 % of the calls):

1. **Where the record is written.** Into a kept table, one descriptor handle per logical binding, rewritten in place by the device call at each update. It is not a ring of records, nor a byte copy, and the record is made by our HLE.
2. **Can a record outlive its data.** The data are transient (an allocator by frame). The same entry gets a new address every update, with four versions behind the dirty mask. So a record is valid only for the frames that rotation covers. Work submitted earlier reads the version it was recorded with: that is C9's "read at the Execute" question, and the rotation is what makes it safe on the console.
3. **How many records live at once.** More than 200,000 distinct addresses over the run, with "seen again" 5.4 M of 11.1 M at the largest site: the same transient addresses come back as the allocator wraps.
4. **Read back.** In these functions the title never reads descriptor bytes back.

For the design: these two sites are buffer views (typed, and raw). The raw ones are already read by address under item 2. The typed ones need the format: one shape row per (format, stride), as item 2 does for structured views. The placed **textures** are the third site's callers, to read next.

**The placed textures** (third site, +0x4ecc821, read 2026-12-08):
- **The wrapper.** FUN_144ecc800 is called from 7 places: +0x4ecc510, +0x4ec5a70, +0x4ec5bb0, +0x501f530, +0x15e6c70, +0x5bdb950, and one outside a known function.
- **What FUN_144ecc510 does.** It makes a texture's SRV from the texture object (`*(param_1+8)`: format at +0x3f, dimension at +0x3e, size at +0x3c, mip count at +0x42, flags at +0x44/+0x45).
  - View dimension: 4, 5, 8 or 9.
  - The most detailed mip is `param_2` (0xf: the last one).
  - Component mapping 0x1688 or a given swizzle.
  - It writes into the descriptor kept in the owning object (`*(param_1+0x18)`), through the device call (+0x230) or, under a size threshold (`_DAT_14a943ab8`), through FUN_140164ee0.
  - The view is made again with another most detailed mip when the streaming changes what is resident (the `uStack_50 >> param_2` mip-range shifts).
- **So:** one record per texture object, rewritten in place, and rarely: at streaming changes, not by frame.

**Consequence for item 3's design.** Every record is made by our own HLE's view creation (the device call +0x230). The title copies descriptors around but never reads them back. So the stable key of a placed texture entry is (texture address, shape, mip range) at its creation, with these properties:
- a shape changes only by streaming;
- an entry is released when no record names it any more: the C4 release rule, with the generations of the kept view table;
- the buffer views (sites 1 and 2) need no image: typed views get a shape row per (format, stride), as item 2 gives raw and structured ones.

## Direct mode: code size and driver compiles (2026-12-08)

**Size.** Measured on compute 3e0536ff and 40a32233, the stretch where vk253 and vk257's bakes
slowed down. Their DXIL is 990 KB in direct mode against 289 KB on the slot path (3.4x); their
SPIR-V 3.7 MB against 0.99 MB.

**Where it comes from.** Each access to a heap view carries the whole decoder:
* the slot record read from title memory;
* the three kinds (view-table entry, constant buffer view, placed view) computed together and
  chosen by selects, with four table reads;
* the bounds and window checks.

3e0536ff decodes 523 times, for 295 distinct descriptor sources. Reusing a decode wherever its
block dominates the access would save at most 44%. The per-block cache (2163ec0c) saves nothing:
each direct access splits the output block, so no two decodes share a block.

**Driver cost.** Baking 400 such compute pipelines alone (`vk-store bake-pipelines --from 51600
--limit 400`) took 1,666 s of compiles, 4.2 s each on average; 25 of them took 20 s or more,
49 s on average. The 2,734 compute pipelines are about 15-30 min of the bake on 14 threads: slow
but feasible. vk253's crawl was the machine's other work; vk257 was stopped too early.

**What would remove it.** One record kind on the host, so that the shader does one table read
and no selection, and the decode is done once per descriptor source:
* every slot a view-table entry; or
* the constant buffer views and placed views given entries as well.

This is a design question for item 3 (placed views), which comes next. vk258 measures the
GPU and CPU cost of the current form first.

## vk258's crash explained (2026-12-08)

* **What killed it.** The title's own 30 s stall watchdog: `+0x23cf683` writes `0x4d8bd421` to
  address 0. It is called from the watchdog thread (`+0x2215a60`, a once-a-second check of the
  main loop's heartbeat; the handler's string decodes to "GPU Loc Sig"). STATE.md already lists
  this crash class as a 30 s stall. It is not a wrong value read by the title.
* **What stalled.**
  * The last frames are at 09:42:33; the crash comes 43 s later, with no present between.
  * The sampled stacks show vkback-live in `build_pipeline` -> `wait_made` (a draw waiting for
    its pipeline: pipewait has no drops). All ten `vkback-pipe` workers are inside the AMD
    driver's compiler.
  * It was the first binds of the play scene (frame 2166): a burst of compute and mesh
    pipelines.
* **Cause.** The direct mode's driver compile cost: 4.2 s per pipeline on average, up to 49 s,
  in its bake (6,621 s against about 15 min on the slot path). The slot path takes the same
  burst with stalls under 0.2 s.
  * Whether these were cache misses at load or slow loads from the cache, the run cannot tell:
    its last report came before the stall.
* **Fix, at the source (before direct mode runs again).** Make direct-mode programs cheap to
  compile:
  * share a descriptor's record and table reads between its accesses, instead of making them
    again at every access;
  * remove the past-the-window branch at each access (`NO_DIAG`);
  * use one store form.

  Measure `vk-xlcost` and the bake's per-pipeline compile time against the slot path; the
  acceptance is no pipeline above the slot path's worst. The run must also log any pipeline
  creation above 1 s while playing.

## Direct mode's shader cost, measured without the driver's cache (2026-12-08)

`vk-xlcost` now reports each pipeline's driver compile time. The AMD driver's disk cache was
set aside for the measure, then restored. The sample is 191 compute programs of the store
(every 14th).

* **Same 114 programs:**
  * compile 121 s on the slot path against 785 s in direct mode (x6.5);
  * by-address loads and stores 2,612 against 115,514 (x44);
  * buffer descriptor loads 11,974 against 1,855;
  * the largest programs reach 256 VGPRs, against 167-199 on the slot path.
* **Worst programs:** 3.9 s to 29.8 s each, against 3-4 s on the slot path.
* **Reading.** Direct mode moves the descriptor decode into every access of every shader. A
  native PC title does the opposite: descriptors are written on the CPU at a few tens of ns
  each, and shaders stay simple. The slot path is the native model. Its problem is its CPU
  cost: about 0.5 us a record, about 72,000 records a frame, 36 ms a frame at the boat
  (vk260).
* **Decision pending the `XUMA_LOWER=5` arm** (NO_DIAG + REGIONS, same sample):
  * Either direct mode becomes cheap enough to compile and run.
  * Or the slot path stays the architecture, and its per-record CPU cost is the target
    (decode, resolve, write, caches; vkd3d-proton writes a descriptor in tens of ns with
    descriptor buffers).

### Result and decision (2026-12-08)

* **All 191 programs** (slot path against direct mode):
  * compile 225 s against 1,487 s (x6.6); median 348 ms against 1,731 ms;
  * p95 3.8 s against 26.5 s; max 9.2 s against 42.7 s;
  * programs over 5 s: 3 against 67;
  * VGPR median 69 against 115; by-address loads and stores 4,894 against 210,761.
* **`XUMA_LOWER=5`** (NO_DIAG + REGIONS, the first 28 programs): direct mode 131 s -> 109 s,
  still 4.9 times the slot path (22 s); by-address ops 21,642 -> 17,049, against 524.
* **Decision.**
  * **The slot path stays the descriptor architecture.** The CPU writes host descriptors,
    the native model, and shaders stay simple.
  * **Direct mode is not made the default.** Decoding records in every access costs every
    shader 5-6x the driver compile and about 1.6x the VGPRs, and it crashed vk258 through
    the title's stall watchdog.
  * **Pass B's work becomes the slot path's CPU cost:** about 0.5 us a record, about 72,000
    records a frame, 36 ms a frame at the boat. The profile now splits it into decode,
    commit and serial path.
  * **Direct mode's code is deleted** once the optimised slot path is validated in the
    baseline.

## The slot path's CPU cost: what to remove (2026-12-08, design candidates)

* **Where it is.** A texture view's record (a view-table entry) takes the serial path:
  `write_existing_texture_slot` makes about ten map lookups and calls per slot (image, view
  range, view key, the image view, descriptor bytes, the descriptor queue, the naming for the
  budget, hooks).
* **Why it repeats.** The title makes a view once, then copies its record into each draw's table
  range. Our slot cache is keyed by slot address, so each copy is a miss and a full
  translation: about 72,000 a frame.
* **What larp does.** It makes a record's host view once, in a "staged" region, and the draw's
  list names that slot (`larp-audit.md`).
* **Candidates, in order:**
  1. **A content cache.** Record words (entry, generation) map to the translated result: image,
     view, descriptor bytes, flags. Valid while the entry's generation and the image are the
     same. A copy then costs a byte copy into the store, plus the naming the budget needs.
  2. **The copies on the GPU.**
     * The CPU keeps one table of host descriptor bytes per view-table entry; it changes only
       when an entry does.
     * `slotupdate.comp`, which runs at every submission already, expands the title's records
       of the dirty heap pages into host descriptors on the card.
     * The CPU then does no per-slot work for entry records. Only records that need the CPU
       (an image to make, constant and placed views) stay on it.
     * The budget's naming moves from slots to entries: an image no entry shows may go.
* The split of the CPU time in the next run's profile (decode, commit, serial path) picks
  between them. Candidate 2 removes the work, where candidate 1 only shrinks it.

## Chosen: descriptor expansion on the GPU (2026-12-08, after vk262)

* **The measure.** vk262: CPU limits (81 ms a frame against 64 ms on the GPU). The draws'
  table reads cost about 36 ms a frame, all on the serial path (345,223 small calls in 5 s). The
  per-slot code is already tuned (one bit per slot, maps touched only on change). A content
  cache would shrink it, not remove it.
* **The design.** The work larp avoids, moved where it costs nothing:
  1. **An entry descriptor table on the card.** For each view-table entry whose image is made
     and needs nothing of the CPU at a read (no read hook, no depth twin, not placed), the host
     descriptor bytes (sampled and storage forms). The CPU writes an entry's bytes when the
     entry, its image or its generation changes: about 8,400 entries, rarely.
  2. **Expansion in `slotupdate.comp`.** A slot-update record may say "slot S takes entry E of
     generation G". The card copies the entry's bytes, or a null if E's generation is no longer
     G. The CPU's per-slot work for such a record is one 8-byte record, not a translation.
  3. **Residency by entry.** The expansion marks the entries it copies (a bitmap), as the
     shaders' entry marks of pass B item 4 do. An image whose entries were unmarked for N
     presents may go; evicting it writes its entry's bytes null first, in queue order.
  4. **Later, if the CPU still shows it:** the card reads the title's records of the dirty heap
     pages itself, and the CPU no longer enumerates slots.
* Steps 1-2 are measured alone, by the same profile labels. Records that need the CPU (an image
  to make or fill, placed and constant views, hooks, twins) keep today's path.

## After vk266: the per-slot machinery is the cost (2026-12-08)

* **The volume.** About 206,000 slot reads a frame; a hit costs 48 ns, and a miss 131 ns to
  1.28 us depending on its kind (`runs/2026-12-08-common.md` vk266). No single step dominates:
  the store write, the naming, the caches and the hooks each take their share, for every
  slot.
* **Consequence.** Tuning each kind's path cannot reach the goal (30 ms a frame of slot reads
  today against a 33 ms frame). The work has to stop being per slot on the CPU:
  * **Texture entries:** expansion on the GPU from the entry table ("Chosen" above).
  * **Buffers (resource, placed, constant views, about 2.9 M misses in 5 s):** the descriptor
    is a function of (address, size, kind). The candidate is to have the slot update build it
    on the card from a per-driver template:
    * the host's buffer descriptor format is read once at start from `vkGetDescriptorEXT` on
      sample addresses (the fixed bits, the address and size fields);
    * a mismatch on any sample keeps the CPU path for buffers, said in the log at start
      (a capability, never a silent fallback);
    * every descriptor the card builds is compared with the driver's in a GPU test.
  * **Nulls and hits:** cheap only if they never reach vkback. The title side can leave out
    the reads of slots whose heap page did not change since they were last sent (write-watch
    generations): today's de-duplication works within one list only.

## Pass B v2: no per-slot work on the CPU (design, 2026-12-08)

The CPU translates each record the title copies into its heap: about 72,000 new ones a frame,
each with its bookkeeping. A native PC title writes a descriptor once, at view creation, and
copies are memcpy. The generic equivalent: the card expands the title's records itself.
* **Per entry, on the CPU, rarely.** For each view-table entry: its host descriptor bytes
  (sampled, storage), its kind flags (depth with twin, needs a hook) and its image's naming.
  Written into an **entry table** on the card when the entry, its image or its generation
  changes.
* **Buffer records** (constant and placed views carry address and size inline): the card builds
  the host buffer descriptor from a per-driver template. The template's fields are read from
  `vkGetDescriptorEXT` at start and checked on samples; a driver whose format the check refuses
  keeps the CPU path for buffers, said at start.
* **Expansion at each submission's head** (`slotupdate.comp`): over the heap ranges the title
  wrote since the last expansion (write-watch, as the descriptor sync finds them today), the
  card reads each slot's record from title memory and writes the host descriptor and the
  stride-table entry, or a null for a record that is not a view or names a stale generation.
* **The per-slot CPU state goes or moves:**

  | State | Becomes |
  |---|---|
  | `slot_cache` (per address) | not needed: no per-slot CPU work |
  | `show_image` naming | per entry: the expansion marks the entries it writes (a bitmap), and the budget evicts an image whose entries went unmarked for N presents, nulling the entry first in queue order |
  | `view_addr` (the view-address words shaders ask for) | written by the expansion beside the descriptor |
  | `buffer_slots`, `non_null_slots`, strides | written by the expansion (the stride table) |
  | read hooks (depth twins, C9) | per entry: an entry whose image has a twin is marked; the twin's copy is made at the entry's first mark of a submission |
* **Order of work, each step tested on the card before a run:**
  1. the entry table and the texture expansion (a GPU test: the same bytes as the CPU path);
  2. the buffer template;
  3. the expansion reading title records itself;
  4. naming by entry;
  5. deletion of the per-slot CPU path.
* **Step 2's premise, measured (`vk-descprobe`, AMD 26.11.2, RX 7800 XT).** Storage, uniform
  and texel buffer descriptors are 16 bytes. Each is exactly a fixed template XOR a field per
  set bit of the address (bits 2-46) and of the size (bits 3-30): **0 mismatches** against
  `vkGetDescriptorEXT` on 2,000 random (address, size) pairs per type. The card can build them
  from 72 masks per type (a texel buffer's template per format). The same probe runs at start
  in the renderer to decide; a refusal keeps the CPU path, said in the log.
* **Step 2 built and checked on the card (2026-12-08).**
  * `vkback/src/slotstore/bufdesc.rs` reads the driver's template and masks at start and checks the model on samples.
  * `shaders/bufdesc.glsl` (`bufdesc_word`) builds a descriptor on the card.
  * The test `the_card_builds_the_drivers_buffer_descriptors` compares about 16,400 descriptors (4 types; random, smallest and largest addresses and sizes) with `vkGetDescriptorEXT`: **byte for byte equal**.
  * Not wired into the slot update yet. Alone it saves only the driver call per buffer slot; the gain comes with step 3, where the card reads the records.

## Pass B v2: implementation plan (2026-12-08, after vk267)

The flow was mapped end to end, from the title's heap write to the slot store. One change to the design above: **the card expands the records the CPU already sends (the `SLOTS` payload: 3 untranslated words a slot), not the title's memory.** Reading title memory would have three costs:
* a window between the Execute and the head of its submission, where C9.4 shows the words as they were at the call;
* the CPU could no longer route the records that need it;
* the in-list scope check needs each slot's last words on the CPU anyway.

Reading title memory stays an option once `XUMA_C9_EVIDENCE` shows that window is stable.

* **Routing, never a silent fallback.** A scan of about 5 ns per record classes each one:
  * kind 0, by a byte per entry: Ready, NeedsCpu, NotBuilt or Evicted;
  * kind 2, by a byte per shape, set at the `ViewShape` event;
  * kinds 1 and 2, by the address's alignment.

  The CPU classes keep today's path in stream order, each class counted:
  * image creation or re-making;
  * placed textures and their supersede;
  * depth twins and the C9.3 target check;
  * typed texel buffers;
  * views not on 4 bytes;
  * structured views, `first != 0` and min-LOD clamps;
  * samplers.

  A NotBuilt entry is built at once (image made, row written). On the card, a record whose row is not ready is written null and counted (rule 32, read back).
* **Rows.**
  * Each view-table entry's host descriptors and t255 words (stride, view address) are a row at host index `VIEWS_AT + e`.
  * They are written by today's `write_slot` on the entry's virtual address, so all of today's translation is reused.
  * There is a row-generation table.
  * An expansion copies the row, builds a buffer descriptor (`bufdesc`) or writes a null.
* **The store.**
  * Pending records: one a slot, the latest wins, gathered per slot scope (`descjob.rs`), so C4/C9 are kept.
  * Dirty bits per 4-byte word, with masked copies, because a block copy must not overwrite a neighbour the card expanded.
  * `slotupdate.comp` becomes three passes: copies, then a sweep (slots whose row changed are re-expanded, or nulled on a generation mismatch), then expansions.
* **Naming by row (step 4).**
  * A GPU `src[slot] = (row, gen)` array and per-row slot counts (atomic ±1 in the expansion), read at completion: the same "named while a slot shows it" rule, per row.
  * Eviction nulls the row in queue order, then the sweep runs.
* **Order, each step checked on the card against the CPU path (byte-equal slot ranges):**

  | Step | What it does |
  |---|---|
  | A | Infrastructure (rows, pending records, word dirty bits, the three passes), with the GPU test `the_card_expands_records_as_the_cpu_writes_them` |
  | B | Ready entry records (textures, resource buffers) expanded. `VKB_SLOT_EXPAND` A/B; under STRICT, `VKB_EXPAND_CHECK=N` runs the CPU path for 1 record in N and compares it with a readback (rule 32) |
  | C | Inline buffers (kinds 1 and 2: aligned, raw or structured, `first == 0`) by `bufdesc` |
  | D | Non-views and stale records as nulls |
  | E | The slot ranges belong to the card (a CPU `Store::write` there is a rule-32 error); `opwatch` reads the device buffer |
  | F | An Execute's index payload copied to staging after the route scan: no `SlotRead` and no translation per record |
  | G | Naming and eviction by row |

* **Open: the view cut.** The CPU cuts a view at the end of its run (`locate_span`, `descjob.rs`); the card cannot. Uncut, a view reads the bytes that follow, as on the console, and unbound pages read 0. To check first: under STRICT, `locate_span(a).device_address` equals the title window's address plus `a`.
* **Deleted at the end:**
  * the parallel prepare (`PARALLEL_SLOTS_MIN`, `prepare_slots_*`, `commit_prepared_chunks`);
  * the per-slot write paths (`begin_fast_slot`, `write_*_slot`, `write_aligned_buf_aside`, per-slot `slot_set`/`show_image`);
  * `BufJob` and the per-slot null jobs;
  * the paged slot cache, which becomes a flat `last_words`;
  * `view_addr`, `buffer_slots`, `non_null_slots`, `slot_img`/`img_slots`;
  * direct mode's virtual addressing;
  * `epoch_reads`/`cur_reads` (dead in live mode).
* **Labels:**
  * `live: slot records: route scan (index slots)`;
  * `live: slot records: in-list compare`;
  * counts of expanded records by kind, of records sent to the CPU by class, of rows written, of slots re-expanded by the sweep, and of rows not ready (rule 32);
  * `gpuprof` for the three passes.

## Pass B v2: what is built (2026-12-09, branch `xuma/pass-b-v2`, not run in the game)

Steps A, B, C and D of the plan are built and tested on the card (C was added after the first milestone, its own section below); E-G are open (below). Off by default: `VKB_SLOT_EXPAND=1` turns it on. With the switch off the only change to the slot path is the store's copies, which now carry a mask of the words written (below).

### How it works

* **Rows** (`vkback/src/expand.rs`). A view-table entry's host descriptors are its row: host index `VIEWS_AT + e` in every binding, with its raw twins, stride word and view address. A row is written by today's slot write on the entry's virtual address, between `xp_row_begin` and `xp_row_end`. Everything that write does therefore holds for a row as for a slot: the image it shows, the budget's naming, retries, replicas, supersedes.
* **Expansion** (`vkback/src/slotstore/rows.rs`, `shaders/slotexpand.comp`). A title slot that comes to hold the record of an entry whose row is ready gets one expansion record (slot, entry, generation) instead of a translation. The slot update's second pass copies the row's parts to the slot on the card.
* **The parts mask.** A view's write touches some bindings only. The store notes which parts of a row were written since its last reset; the expansion copies those parts, the stride word and the view address. That is byte for byte what the renderer's write of the same record into that slot stores.
* **The sweep** (`shaders/slotsweep.comp`). The card keeps, per title slot, the entry and generation it was expanded from. Every write of a row, by anything, marks the row changed in the store. The update that carries the change runs the sweep: the row's slots are expanded again, or nulled when the row is not ready; slots of a freed entry (another generation) are let go as they are (deviation 5). So an image a row stops showing is shown by no slot of the row behind that place of the queue (C4), and nothing in the renderer needs to know which slots a row has.
* **The store** (`vkback/src/slotstore.rs`). A slot update is up to three passes, each behind a barrier: copies, expansions, sweep (and the check). The copies carry one mask bit per 4-byte word, so a block copy never writes a neighbour the card expanded. Pending records are one a slot, the latest wins. Records and row changes travel as descriptor jobs (`Job::Expand`, `Job::Row`) in the renderer's one stream, so they are gathered with the slot scope they belong to (C9.4) and keep their order with the renderer's own writes of the same slot.

### Routing (never a silent fallback)

A record of a view-table entry (kind 0) read at a title slot that missed live's slot cache is routed by `Live::xp_try` (`live/slots.rs`):

| Case | What happens | Counted as |
|---|---|---|
| The row is ready | One expansion record | `slot records: expanded on the card: entry rows` |
| The row is not made for this generation | The row is written now (the entry's virtual slot, the ordinary slot write), then the record is expanded | `slot records: rows written` |
| The row is ready but no slot uses it (below) | It names its image again without a write, if the image is the same one; else it is written again | `rows naming their image again, no write` |
| The row has a read hook (depth twin, exact copy, write-back), or shows no view (null, a failure to retry, a twin's or an alias's image) | The renderer's slot write | `to the CPU: the row needs the renderer at reads or shows no view` |
| The entry is a sampler, a ray-tracing structure's view, or has no description | The renderer's slot write | `to the CPU: the entry is no view the card expands` |
| The record is stale or names no entry | The renderer's path; an expanded slot is nulled on the card by one record (step D) | `to the CPU: a stale or unknown entry`, `expanded on the card: nulls` |
| Records of other kinds (constant views named whole, placed views), samplers, slots off the title's heap, slots nulled by a supersede | The renderer's slot write, as before | the slot kinds' labels, unchanged |

A record never reaches the card unless the renderer made its row ready. If one does, the card writes null and counts it; the count is read back when the submission completed and is a rule-32 error (`Rows::judge`).

### What the renderer still keeps per slot, and what it no longer does

* **Kept:** the slot cache's compare (a record that did not change costs what it cost), the C9.4 scope check (one fingerprint per expansion), and two words per title slot: the entry it was expanded from and that entry's generation.
* **Naming by row** (the plan's step G, with the counts on the CPU for now). The rule stays "an image is named while a slot shows it". Each row counts the slots expanded from it. A row whose last slot went stops naming and showing its image at the next present; its descriptors stay. A record that names it again takes the naming back if the image is still the same one (handle and epoch), else the row is written again. So the budget evicts the image of a row no slot uses exactly as it evicts one no slot shows, and an evicted image's row is never expanded from.
* **A slot the renderer writes itself** after the card expanded it is released first, in stream order. The release is made in `slot_scope_check`, the one place every descriptor write passes (`write_aligned_buf_aside`, which collects its job itself, calls it too).
* **A row that gets a read hook** while slots are expanded from it (a twin made for its depth texture): its slots leave live's cache, so their next read writes them through the renderer, with the hook.
* **Gone for an expanded record:** the view-table lookup, the image and view lookups, the descriptor bytes, the descriptor job and its shard, the store write of each binding, the gather of its blocks, `show_image` and `slot_set` per slot.

### Deviations from the plan, and why

1. **Pass order: copies, expansions, sweep** (the plan: copies, sweep, expansions). A slot the renderer writes itself must be released before the sweep, or the sweep would write the row over the renderer's bytes; the release is an expansion record. The sweep skips the slots the same update expanded (an update number per slot), so nothing is written twice.
2. **Naming by row is in step B, with CPU counts.** Without it a row would pin its image for as long as the entry lives and the budget could evict nothing. The card's counts (the plan's G) are needed only when the CPU stops seeing each record (F).
3. **`VKB_EXPAND_CHECK=N` compares on the card.** One expansion in N gets a check record: the bytes the renderer's write stores for that record (the row's parts, from the store). A fourth pass (`shaders/slotcheck.comp`) compares them with the slot after the update's passes and counts differences; the count is read back and is a rule-32 error. Running the renderer's slot write itself for the comparison would change the renderer's state (naming, hooks) and the slot.
4. **A slot's last writer in an update wins whole.** An expansion followed, in the same slot update, by a write of the renderer to the same slot is not applied. The bindings that write does not cover then hold what they held before the update, where the renderer's path left the dropped record's bytes. Both are leftovers of a view the slot no longer shows.
5. **Slots of a freed entry keep showing its view until the title writes them** (changed after vk310). The first build nulled them at the sweep; vk310 showed textures blinking to black at the boat with 14,672 such slots. On the console a record's bytes stay in the heap when the title frees the resource, so the slot shows the view until it is overwritten, and the renderer's own slot path does the same (the image is kept behind the slots that show it). Now the sweep lets such a slot go as it is (it only forgets its row), and the renderer holds the image by an index of its own (`show_image`, the one rule for retirement: shown nowhere) until every slot of that entry and generation was written again (`Xp::orphans`, counted `slots of a freed entry left showing its view until written`).
6. **The labels.** `live: slot records: route scan (index slots)` and `in-list compare` are steps F's: in step B the routing is inside the slot loop, not a pass of its own. Its time is the sampled label `live:   slot kind: expanded on the card, or a row written`.
7. **GPU time of the passes: `VKB_SLOT_PROF=1`,** by timestamps of the store's own (the profile's labels `gpu: slot update: ...` and the store's stats line), not through `gpuprof`'s marks: the update is recorded by the submission thread, outside the lists.
8. **The expansion is refused, said in the log at start,** with `BOXON_DIRECT_DESC=1`, the material tracker (`XUMA_MATTRACK`, `XUMA_TEXPRESENCE`) or a shader or bind watch: they read what a slot shows from the renderer's per-slot state.

### Tests (on the card, RX 7800 XT)

| Test | What it shows |
|---|---|
| `slotstore::rows::tests::the_card_expands_records_as_the_cpu_writes_them` | Step A. Two stores on the device, one with rows driven by records, one written as the renderer writes slots, by one random stream of 6,000 operations: rows made, rewritten, touched, freed; slots expanded (also from rows not ready and stale generations), written by the renderer after an expansion, nulled; several operations a slot between updates; neighbours in one block. After every update the title's slots are byte-equal in every binding, raw twin, stride and view address. The card's count of rows not ready equals the model's; every ready expansion passes the check. |
| `the_check_counts_an_expanded_slot_that_differs_from_the_renderers_bytes` | The check sees a row changed behind the store. |
| `the_card_builds_the_buffer_views_a_record_names_whole` | Step C's card half: 300 buffer records (constant, shader, unordered) give the driver's own descriptors in the bindings the buffer job writes. |
| `memory_contracts::b2_an_expanded_slot_shows_its_entrys_texture_at_its_place_in_the_queue` | Step B on the renderer's entry points: a list op samples through expanded slots; a slot the renderer writes over an expansion; a batch in flight reads the slot as it was (C4); every expansion checked. |
| `b2_a_row_that_changes_takes_its_slots_along` | The sweep: a row written again shows in its slots with no record; a freed entry's slots keep its view until written. |
| `b2_a_slot_expanded_inside_an_execute_shows_each_op_its_content_at_that_op` | C9.4: an expansion inside a list opens a slot scope behind the ops recorded before it. |
| `b2_rows_no_slot_uses_let_the_budget_evict_their_images` | Naming by row: the budget test (`p1_11`) with every slot expanded. |

### Step C: buffer views named whole (built 2026-12-09, after the first milestone)

* **Where it is routed: in the buffer job, not in the slot loop** (`descjob.rs` `Ctx::buf_on_card`). The renderer's part of a buffer view (the slot's books, the unordered view's hazards, the replica it resolves to) is unchanged. The job, which runs on the helper threads, still makes the lookup (`locate_span`); where the card can say the view whole it then sends one record (`OP_BUFFER`) instead of two or three `vkGetDescriptorEXT` calls, the store's writes and their blocks in the gather.
* **Why there** (a deviation from the plan's route scan): the card cannot know whether the memory is committed nor where its run ends, and an unbound sparse page's read is not defined. That lookup is on the helper today; a route on the renderer would have moved it onto the renderer's thread, which is the one that limits.
* **Sent to the card:** a view of a title slot, on the window (no replica), committed, not cut at its run's end or at the device's limit, in whole dwords, with its raw twin and no texel form, whose device address is the title window's plus its title address (the windows are one flat device range: `umem::Memory::device_bias`). A lookup that disagrees with that address is a rule-32 error and keeps the job's bytes. Every other view keeps the bytes path, counted by cause in the notes (`slot expansion: buffer view kept on the renderer's job ...`).
* **At start:** the driver's templates are probed (`bufdesc::Templates::probe`); a refusal, or no title window yet, keeps every buffer view on the job's bytes and says so.
* **A record a later write overtakes.** The copies run before the expansions. A write of the renderer to a title slot with a record pending in the same update therefore turns that record into a release (`Rows::wrote`, counted in the stats line): the slot's last writer wins whole (deviation 4).
* **The start probe's refusal on umem's device was a fault of the model, fixed (2026-12-10).** The masks of the bits the base address and size have set (bits 8 and 32, 2 and 30) were taken by setting the bit, which changes nothing: they were zeros, and every sample without one of those bits differed from the driver. The probe refused, on every device: the earlier "byte for byte equal" of `the_card_builds_the_drivers_buffer_descriptors` was that test finding nothing to check (it says so and returns). The masks are now taken by flipping the bit. On this driver a storage or uniform buffer descriptor is plain: the 48-bit address, the 32-bit range, one constant word. With the fix the probe accepts, and the three card tests (the templates against the driver, the store's buffer records, the rig's constant view read by a list op) run for real and pass.
* **Expected:** nothing on the renderer's thread; less of `aside: descriptor bytes on the helper thread` and of the submission thread's wait for it, fewer blocks a slot update. To be read in the A/B, not assumed.
* **Not covered by `VKB_EXPAND_CHECK`** (it compares entry expansions). The card's bytes are checked against the driver's in `the_card_builds_the_buffer_views_a_record_names_whole` and by a list op in `b2_a_buffer_view_named_whole_is_built_on_the_card`.

### Not built, and what each needs

* **E, the slot ranges owned by the card.** The store's copy of an expanded slot is not the slot's content. Nothing reads it today for title slots; `opwatch` and the stride words `Store::word` serves must read the device's buffer before a store write there can be made an error.
* **F, the index payload copied after a route scan.** Needs the PE side to send an Execute's index slots as one payload and the card's counts of slots per row (G); the per-record cost left on the CPU after step B (cache compare, two array writes, one job) is what F removes.
* **G on the card.** The per-row slot counts kept by the expansion and read at completion, when F makes the CPU stop seeing records.
* **Deletion** of the per-slot paths of entry records (`write_existing_texture_slot` at title slots, the entry cache `tex_entry_cache`, the dead parallel prepare) waits for the game A/B and the STRICT validation: validate, make default, delete.

### Runs to make (main agent; each on the reference save, same profile)

1. **A/B, frame time and CPU.** `VKB_SLOT_EXPAND=1` against the same build without it. Read: the host line (P, G, fps, P95/P99), `live: slot_reads at Execute (index slots)`, `live: slot_reads in lists`, `aside: descriptor bytes on the helper thread`, the new `live: slot records: ...` counts, the store's stats line (`expanded on the card: ...`). The first line `vkback live: slot expansion on` confirms the switch took.
2. **STRICT validation.** `VKB_STRICT=1 VKB_SLOT_EXPAND=1 VKB_EXPAND_CHECK=16`: any expansion from a row not ready, or any expanded slot that differs from the renderer's bytes, aborts with its rule-32 line. Then the console | A | B sheets (`vmatch.py`).
3. **GPU cost of the passes** (not a measurement run): `VKB_SLOT_EXPAND=1 VKB_SLOT_PROF=1`, labels `gpu: slot update: ...`.

Expected: of the about 72,000 records translated a frame at the boat, those of view-table entries (texture views of resources, buffer views of resources, table constant views) leave the translation: the misses of kinds "texture view of a resource" (1.28 us each in vk266) and "buffer view of a resource". Constant views named whole and placed views (step C and the placed textures) stay. The gain is to be read in the two `slot_reads` labels and the helper's time, not assumed.

### The boundary with texture streaming (lead, 2026-12-09; CONTRACTS.md C4 "Rows")

The slot side (this pass) owns the store, the expansion, the routing, naming and eviction by row, and what a slot holds or reads null. The texture lifecycle (notice, creation, fills, replacement and invalidation in stream order, deferred destruction) is the streaming work's. What the rows consume of it today, all through the ordinary slot write of the row:
* whether the entry's view can be shown now (the write shows an image: `xp_built`), or not yet (the write's retry, which writes the row again through `xp_row`);
* the image's identity (`images[id].image` and `Img::epoch`), to take a row's naming back without a write;
* an invalidation: anything that writes the row's index again (a null, another image) is seen by the store, which marks the row changed; the sweep brings its slots along. The paths that null an image's slots and ask for a retry address a row by its virtual slot (`slot_addr`).

Changed in the boundary's files by this branch: `slotwrite.rs` (`slot_addr`, `slot_in_arrays` and `rebuild_view_heaps` know the rows; `xp_built` after `show_image` in `write_slot` and `write_texture_slot_bytes`; `write_not_a_view_slot` nulls an expanded slot on the card; `write_aligned_buf_aside` releases an expanded slot), `placed.rs`, `imgmake.rs`, `srclife.rs` (`slot_addr` for the slots written again), `twin.rs` (a row whose texture gets a twin), `bufview.rs` (`xp_built`). Not touched: the placed path of `write_slot`, `fill.rs`, `refresh.rs`. Placed textures (kind 2 records) are not expanded: they keep the renderer's slot write, whatever the streaming work makes of it.

### After the first game runs (vk310-vk312, 2026-12-09)

* **vk312** (STRICT, `VKB_EXPAND_CHECK=16`): 745,458 checks sent, 745,455 compared, 0 differ; 0 expansions from a row not ready. `Live::xp_try` ran for 11.9 M entry records.
* **The blink at the boat** (vk310): deviation 5, changed (slots of a freed entry keep their view; the image is held behind them).
* **The STRICT abort of vk312** (`an allocation passes its memory limit`, texture copies at 11.9 GB): not the rows' naming. The run had 9,464 rows written in all, 685 of them un-named when their last slot went; at the two reserve searches the log shows, about 211,000 copies no slot named, 195,000 of them evictable with no descriptor showing them. The reclaimer began searching only in the run's last seconds (`reserve searches at presents 3`, `device searches left out with no block or own memory to give 16`) while placed textures were made at 7,000 an interval. That is the budget's reclaim under the stream of placed textures (the streaming work's side), reached because with the expansion the renderer keeps up with the stream and every texture is made.
* **Crash G in vk310 and vk311** (the second with the switch off). Reviewed what the branch changes with the switch off: the masked copies (10-word records, stride and push constants on both sides, the mask's width, the four destinations, of which the fourth is never selected without rows), `slot_addr` (the same address as before without rows), the scope check's order. No path found that writes title memory: the copies' destinations are the three descriptor buffers' device addresses, and the equivalence test now also checks the reference card word for word against its store in all three buffers, samplers included (the masked copies write every word written and nothing else). Not proven absent: two crashes in two runs is a small sample against the known intermittent one.

### The crashes of vk310, vk311 and vk315: the bisection (2026-12-09)

Three runs of this branch ended in the title reading garbage (two with the switch on, one off), against one in six on main and the streaming branch. Reviewed offline; nothing found that explains the run with the switch off:
* **Active with the switch off:** only the store's masked copies. Every other change is behind `xp.on` (`slot_addr`, `slot_in_arrays`, `rebuild_view_heaps`, `row_entry`, the scope check's hook, the present's calls). The copies write the three descriptor buffers and nothing the title reads; the equivalence test checks the card word for word against the store. A masked copy differs from a block copy only where the device held other bytes than the store in the same block, which needs a writer of those buffers outside the store: none found (the top-level table's keys are in blocks of their own).
* **To answer it by a run: `VKB_SLOT_BLOCKS=1`** (diagnostic, refused with the expansion): the copies carry their blocks whole, as on main. The branch's binary without `VKB_SLOT_EXPAND` and with `VKB_SLOT_BLOCKS=1` does what main does at every slot. Proposed, three runs an arm: (1) that; (2) the branch with neither switch (the masked copies alone); (3) `VKB_SLOT_EXPAND=1`. If (1) crashes like the others, the cause is not in this branch's slot path.
* **Found with the switch on, fixed:** a row of a constant buffer view that is a view-table entry answered 0 as its slots' view address (`view_addr`, the draws' view-address words) where the renderer's slot write answers the buffer's address. A program that takes a view's address from the table and reads or stores by it then walked title address 0. Such entries exist only where the title's constant views are table entries; whether the title has any at the boat is not known. Not proven to be the crash.

### The root causes found behind the crashes (2026-12-09, evening)

Ranked by how well they explain "the title reads garbage, far more often with the expansion on":
1. **The staging of a slot scope's update was used again before the submission that reads it** (fixed; `slotstore.rs`). A scope's update is gathered when the scope ends, and its staging chunk was stamped with the serial the Execute was expected to take (`serial + 1`). A setup flush in the middle of the Execute takes that serial and completes first; the chunk was then free, and later gathers wrote over the scope's records while the Execute's submission had not applied them. On main the update then read other copy records (older content applied late: wrong descriptors, in bounds). On this branch with the expansion on, one chunk holds records of three sizes: a copy pass reading expansion records takes a slot number for a destination and writes up to 32 GiB past a descriptor buffer's device address, which is where the title's windows are. More streaming means more setup flushes in an Execute, and the expansion lets the renderer keep up with the stream. Now a piece of staging is open from its gather until `Store::record`, and belongs to the serial recorded there. Test: `an_updates_staging_lives_until_the_submission_that_records_it`.
2. **`hold_serial` with lists recorded and not submitted** (found by the streaming work; its fix): an image let go between two lists of an Execute was stamped `serial + 1` and destroyed behind a setup flush while earlier lists still read it. The same class as 1; rows and holders retire their images through it.
3. **A setup flush applied newer slot content under an older scope** (fixed; `submit.rs` `flush_held`, `flush_setup`). The flush gathered what the store held, written after the Execute's waiting scopes ended, and its submission ran first; the Execute's submission then applied the older scopes over it, for good. A slot could so keep the descriptor of an image that was retired meanwhile. Now a submission made while an Execute's scopes wait carries no slot update. Test: `c9_a_setup_flush_inside_an_execute_does_not_put_newer_slot_content_under_an_older_scope`.
4. **Views a program can store through were expanded** (fixed; `xp_expandable`). The renderer's slot write of an unordered view acts per slot (which copy holds the newest bytes, write-back into title memory, card copies under a buffer). The card now expands read-only views only. Not shown to have caused a fault; removed as a class. With it the earlier constant-view address fix, and one test over every category of view (`b2_every_category_of_view_is_in_a_row_what_the_slot_write_stores`).
* **The class of 1 and 2 has one owner on main since ea59f5d: vkback `lifetime.rs`** (`hold_serial`, `seal_submission`); the exact homes' detach in the slot write goes through it.
* **Not done:** the ring of every write into title-visible memory (labels, resolves, copies, stores through views, sparse binds) dumped at a crash. With 1 fixed, the slot update's passes read only records the gather made for them (CONTRACTS.md C4 S1, S6); the ring remains the tool for a fault that is not ours to bound.
* **What the three-arm series can say:** with `VKB_SLOT_BLOCKS=1` or nothing, cause 1 writes in bounds (as on main) and 2 is the candidate; with the expansion, 1 writes out of bounds. A run of the fixed build with the expansion answers one question: does the fault still occur once 1 and 3 are fixed and 2 is merged.

### E, F, G: the order and the design from what is built (2026-12-10; not built)

What steps A-D leave on the renderer for an expanded record: the slot cache's compare, the route (one load of the row's state), two words per slot (the entry it was expanded from), the row's slot count, one descriptor job. F removes that; G and E follow from it. The order that keeps every step testable against the one before it:

1. **G first, on the card, beside the CPU counts.** The expansion pass keeps a count per row: `atomicAdd(+1)` on the new row, `-1` on the row the slot's source word named (the source table already holds it), the sweep's releases likewise. The counts are read at a submission's completion. While the CPU still sees every record, the two counts must agree at each completed submission with no expansion pending: that equality is the test (rig) and a rule-32 check in runs. Only then may naming read the card's counts. A count read at completion is late by the submissions in flight: a row is un-named only when its count is zero at a completion that is behind every expansion sent for it (the row's last expansion serial is kept on the CPU: one word a row, not a slot).
2. **F, in two parts.**
   * *The class table on the card.* One byte per entry, written with the row's state (`RowOp`): ready, or the renderer's. One byte per shape for the records of placed views, set at the `ViewShape` event (step C's buffer shapes; placed textures stay the renderer's).
   * *The payload.* The PE side (`boxon-gpu-vk` `descriptor/sync.rs`, the index slots of an Execute) sends the changed slots as one payload: (slot, three words) each, as today's `SlotRead`s but one event. The renderer copies it to staging and scans it once (the route scan, about 5 ns a record: the class byte of the record's entry, the address's alignment for the inline kinds). Records of ready rows are not touched again: the card's expansion pass takes them from the payload itself (a pass variant whose record is the title's three words; it reads the class table and the row table, and counts the rows not ready as today). Records of every other class are handed to today's slot loop, in stream order, counted by class.
   * *What the scan must still give the CPU:* the C9.4 scope check needs each slot's last words for slots read in lists; index slots are no call's reads, so the payload needs no per-slot compare. The slot cache stays for in-list reads only (`last_words`).
   * *What the renderer then no longer knows per slot:* which row a slot was expanded from. That is why G comes first, and why a slot the renderer writes itself must be released by the card: the copy pass cannot know it, so the route scan sends a release record for every slot it hands to the CPU path (one record, no lookup), instead of today's lookup of the source words.
3. **E last.** With F every write of a title slot is either a record of the payload or a CPU write behind a release the scan sent. The store's copy of a title slot is then written only by CPU-class records; `opwatch` and `Store::word` readers of title slots are moved to a readback of the device's buffer, and a store write to a slot with no release in the same update becomes a rule-32 error.
4. **Deletion**, after the A/B and STRICT of each step: the per-slot path of entry records, `tex_entry_cache`, the dead parallel prepare, the per-slot source words (after F), `VKB_SLOT_BLOCKS`, the study test.

Open questions to settle before F: whether the PE side's index slots can carry the dirty heap pages whole (then the card reads slots, not records: one copy, no list); what the in-list reads of an expanded slot cost once index slots are free (they keep the cache compare and one job).

### Step G built: the rows' slot counts on the card (2026-12-10)

* **On the card** (`shaders/slotrows.glsl` `rowcnt`, two words an entry, device memory). The count of title slots that follow a row, and the count of slots that still show the view of a generation the title freed (S4). They move with the source table, in the passes that move it: an expansion or a release takes the slot out of the count its source words name (`count_leave`) and an entry record adds one to its row; the sweep moves a slot of a freed generation from the followers to the freed count instead of forgetting its row (its generation word becomes `GEN_ORPHAN`, which the sweep leaves alone; before, the slot's source was zeroed and nothing on the card knew it still showed a view). A record that reaches a row of another generation (rule 32, counted as before) is counted with the freed ones, as the renderer counts it.
* **Read back per update, not live** (`shaders/slotcounts.comp`, pass kind `COUNTS`, the update's last). The pass copies the counts of the rows it is given into its own staging piece, which is the submission's (S1: stamped at `Store::record`, read in `Store::retire` before the stage's `done` moves). What the renderer reads is therefore the state behind exactly that update, whatever later updates in flight did since. A mapped live table would have had no such place in the queue and the card would have written host memory at every record.
* **The check (deviation from the design's "agree with no expansion pending").** The store derives the same two counts from the records it stages (`rows::Tally`, per-slot work on the gather's thread, so only with `VKB_EXPAND_CHECK`), in the card's order (a generation change first, then the records), and every update reads back the rows it moved. Each is compared when its submission completed: a difference is a rule-32 error (`slot expansion: a row's slot counts on the card differ from what the records sent imply`). This needs no quiet moment, which a pipelined run never has. The renderer's own counts (`Row::slots`, the orphans) are compared with the tally in the rig (`VulkanBackend::slot_count_check`), where every record is gathered at a known point.
* **Naming reads the card's counts from step F on** (below), by the rule of the design: a row is un-named when its count is zero in an update behind every record sent for it.
* **Tests.** `the_card_expands_records_as_the_cpu_writes_them` (every update of the 6,000-operation stream reads its rows back: none differs), `b2_a_row_that_changes_takes_its_slots_along` (one follower of the new generation, one slot showing the freed one, on the card, in the tally and in the renderer's books), `the_parameters_are_laid_out_as_the_shaders_read_them`.
* **Run recipe (unchanged):** `VKB_STRICT=1 VKB_SLOT_EXPAND=1 VKB_EXPAND_CHECK=16`; the store's stats line gains `rows' slot counts read back in N updates, M rows compared, 0 differ`.

### Step F built: the route scan, compact records, naming by the card's counts (2026-12-10; not run in the game)

What the renderer did per expanded record after step B: the slot cache's compare, a load of the 48-byte row, two source words per slot, the count of the row the slot left and of the row it joined (two writes into rows anywhere in memory), and one 80-byte job. What it does now for a record of a ready row at an Execute's index slots: the cache's compare, one load of the row's class word, the slot's bit, and a 12-byte record appended to a run.

* **The route scan** (`live/slots.rs` `xp_scan`, `expand.rs` `xp_fast`). One pass over the Execute's index slots before the slot loop. A record of a view-table entry at a title slot that missed the cache is sent to the card when the row's class word says so: the row is ready at that generation and its slots answer no view address (a texture's view; a buffer view's slots answer its address per slot and keep `xp_slot`). Cache hits with no hook are done. Every other record is handed to the slot loop in order, unchanged, counted there by kind and cause. The scan is left out for a batch that is not in slot order with each slot once (the loop's order between two records of one slot must hold), counted.
* **The payload was already one event.** The PE side's index slots arrive as the Execute's `slots` slice (boxon-gpu-vk `record::extend_loose`); nothing was to change there.
* **Compact records** (`descjob.rs` `Job::Expands`, `Aside::collect_expand`, `desc_expand`). Entry records are collected in runs of up to six per job, each run behind every job of its slot's shard made before it (S2: one order for a slot's content), with the same slot scope check as before. Test: `entry_records_are_collected_in_runs_behind_the_jobs_of_their_shard`.
* **Naming by the card's counts** (`expand.rs` `xp_present`, `slotstore/rows.rs` `Asks`). The renderer no longer knows which row a slot follows: it keeps one bit a title slot (the card wrote it last, so a write of its own releases it first) and, per row, the round of the last record sent for it. At each present it asks the card for the counts of up to 4,096 rows (those that may have followers and name an image, and the entries with an image held for a freed generation). The question is a job in the stream (`Job::Ask`): the first update gathered behind it answers it (step G's counts pass), and the answer is read when that update's submission completed (S1). A row with no follower and no record sent since the question stops naming and showing its image; an answer older than a record is dropped and the row is asked about again (counted). An image held for a freed entry's slots (S4) is let go when an answer to a question asked after the free shows no slot with a freed view of the entry.
* **Rows that leave the card** (a read hook, a rewrite that is not ready): the slots whose record names them are found in live's slot cache, which holds each slot's record (`Paged::forget_where`, `xp_left`), where step B scanned the source words.
* **Deleted with it:** the per-slot source words (`Xp::src`, `src_gen`), the rows' slot counts on the CPU and the orphans' counts, `xp_unsource`.
* **Deviations from the design, and why.**
  1. *The records still pass through the store's pending table on the helper* (one compact job per six records), not straight from the payload into staging. The pending table is what keeps a slot's last writer in an update winning whole against the renderer's own writes and the in-list records of the same slot; a pass reading the payload directly needs that rule made again for records the store never saw. Left as the next cut, to be decided by the measured helper and gather time per record.
  2. *The class is the row table's ready flag and generation* (the card's side existed) plus one class word per entry on the renderer; there is no separate byte table on the card.
  3. *No release record per record handed to the slot loop:* the slot's bit says whether the card wrote it last, so only a slot the card owns is released (as before, in `slot_scope_check`).
  4. *The counts are polled, not pushed.* Rows are asked about in turn, 4,096 a present; a row's naming ends a few presents after its last follower left. An event from the card at a count's fall to zero would cut the polling; not built.
  5. *An image of a freed entry is held until the card's answer whenever the row was ready,* also when no slot showed it (the renderer cannot know): it is retired a few presents later than in step B.
* **Tests** (on the card): `the_card_answers_a_rows_slot_counts_behind_the_records_before_the_question` (a question waits for its place in the stream; followers and freed counts through expansions, a release, a freed entry, a null), `b2_a_row_that_changes_takes_its_slots_along` (the freed generation's image is held while a slot shows it and let go after the card's answer), `b2_rows_no_slot_uses_let_the_budget_evict_their_images` (naming by the card's answers lets the budget evict), every `b2_` test through `xp_fast` and compact runs. **Not covered by a test:** the scan's loop in live (`xp_scan`: the cache's part, the order check); it runs only in the game.
* **Run recipe (main agent).** A/B: `VKB_SLOT_EXPAND=1` against the same build without it, and against the step B build (ccae939). Read: the host line, `live: slot_reads at Execute (index slots)`, `live: slot records: route scan (index slots)` (time and count), `route scan: sent to the card with one class load`, `route scan: to the slot loop`, `route scan left out, records not in slot order`, `rows the card was asked about`, `answers of the card too late`, `aside: descriptor bytes on the helper thread`, the store's stats line. STRICT: `VKB_STRICT=1 VKB_SLOT_EXPAND=1 VKB_EXPAND_CHECK=16`: every expansion checked one in 16, every update's row counts compared (`0 differ`), then the sheets.
* **Expected.** The renderer's time per record sent by the scan falls to the cache compare plus a few loads; what remains per record is on the helper (the pending table's write) and the gather. If `route scan: to the slot loop` or `left out` is large at the boat, the next work is the class of those records (buffer views of entries: their view address per slot), not E.

### Step E built: a title slot the card expanded is the card's (2026-12-10; not run in the game)

* **The rule** (`slotstore/rows.rs` `Rows::wrote`, `owned`). The store keeps one bit a title slot: an entry record was staged for it and no release, null or buffer record since. A write of the store's copy of such a slot, or of a slot whose pending record is an entry record, with no release before it, is a rule-32 error (`slot expansion: the renderer wrote a title slot the card owns with no release before it`, counted in the stats line). The renderer's release comes from `slot_scope_check`, the one place its descriptor writes pass, in the same shard as the write: the check is that this place has no way round it.
* **No readback was needed (deviation from the design).** The design moved `opwatch` and the `Store::word` readers of title slots to a readback of the device's buffer. Read in the code: the only reader of the store's copy of a title slot outside tests is `opwatch.rs` `watch_dump` (a slot's stride word), which runs under a watch, and a watch refuses the expansion at start (`expand.rs` `wanted`). `slot_contract` is the tests'. So with the expansion on nothing reads the store's copy of an owned slot; if the watch is ever to run with the expansion, that reader is the one to move.
* **What "owned by the card" does not yet mean:** the store still holds a host copy of the title slots' range (the copies' source for the renderer's own slots, which share the range slot by slot). Giving the range up needs every title slot's record on the card (constant views, placed views): step C's direction, not E's.
* **Tests:** `a_write_of_a_slot_the_card_owns_with_no_release_before_is_counted` (the renderer's own slots, a slot behind a null record and one behind a release: no error; an applied and a pending entry record written over: counted; the slot is the renderer's after the write won), the 6,000-operation stream and `b2_a_row_that_changes_takes_its_slots_along` (0).
* **Run recipe:** as F's; under `VKB_STRICT=1` a violation aborts with its line. The stats line ends with `writes of a slot the card owns with no release 0 (rule 32)`.

### What is left (2026-12-10)

* **Deletion,** after the game A/B and STRICT of F: the per-slot path of entry records in the slot loop (`xp_try` stays for in-list reads), `tex_entry_cache`, the dead parallel prepare, `VKB_SLOT_BLOCKS`, the study test `b2_study_buffer_descriptors`.
* **The payload read by the card** (deviation 1) and **zero events** (deviation 4), each by measurement.

### vk330 and vk331 (the step B-D build 51961dc; read 2026-12-10)

* **vk331's end (STRICT, `VKB_EXPAND_CHECK=16`; 975,867 compared, 0 differ) was no STRICT abort.** The log ends with two first-chance access violations in the title's own image, at the same instruction (image `+0x1d422`, called from `+0x18509`) on two threads within one log line of each other: a write at the first address above the thread's stack (`0xa45a600000` with `rsp 0xa45a5fd810`; `0xa45b600000` with `rsp 0xa45b5fd560`), `rcx = 0xffffffff`, mask-like values in `rax` (`0x1ff`, `0x7fff`). The stack walks print 40 frames of data, not return addresses: the stack was overwritten before the fault. The title's code ran a write loop up through its own stack, on two workers at once, which is what a decoder does with input that is not what it expects. The process then died in the fault path (the log stops inside the second stack walk; no `unhandled exception` line, no `crashes.log` entry); `exit 127` is what the launcher reported, not a code of ours. Class: the title reading wrong bytes (the crash G family), another signature than G's read of `0xffff...`. Not shown to be the expansion's: one run. To do before it can be assigned: the function at `+0x1d422` in Ghidra (what it decodes and from where), and the same STRICT run without `VKB_SLOT_EXPAND`.
* **vk330's slow frames (144.3 s against 122.6 s in vk327) are `be: supersede: destroy_object`** (47.8 s of own time in the frames over 150 ms; the next label has 11 s). Over the whole run: vk327 42.9 s in 59,781 calls (718 us each), vk330 65.3 s in 53,098 calls (1,230 us each); `live: ev gone (destroy)` rises the same way (598 to 955 us each). Fewer destroys, each 70 % dearer. No label of the expansion is in it (the scans for a row's slots count 0 in the window read). `destroy_object` walks whole tables for every object (`twin_slots.retain`, `texback.slots.retain`, `texback.written.retain`): what grew under one of them with the expansion on is not measured. Next measurement: a label per part of `destroy_object`. It is the texture lifecycle's function (the streaming work's side).

### vk337 and vk338 (9b81c45, steps G and F; read 2026-12-10)

* **Both faults are in the title's image, not in ours.** `boxon-image-<hash>.dll` is the title's executable as the loader prepares it (`boxon-loader` `prepare.rs` `file_name`); it has no symbols of ours, and Ghidra's project reads it by the same offsets.
* **They are two different faults.** vk337: `+0x4da10b9`, a read of `0xffffffffffffffff` (crash G's signature). vk338: `+0x4e683d6`, a call through the first word of an object whose first 16 bytes are zeros (the object at `0x5614b4770`, reached from an entry of a table the caller walks; a section page shown at two title addresses and bound on the device at `0x200812d4770`). Neither function touches graphics state: the title found wrong bytes in its own memory. Both at 245 s of play says the same moment of the scene, not the same cause.
* **What the checks said before the fault:** 1,249,910 row counts compared, 0 differ; 498,989 expansions compared, 0 differ. The expansion's passes did what the records said.
* **Count so far with the expansion on:** vk310, vk315, vk331, vk337, vk338 ended in the title reading wrong bytes; vk330 did not. On main: one run in six. Not explained. What could write title memory from this work: a pass of the slot update reading records that are not its own (found once: the staging used again, fixed), and a buffer view built on the card with a wrong address or range that a program stores through (step C, live since f58ea51; not covered by `VKB_EXPAND_CHECK`).
* **Built to tell these apart:**
  * *The copy pass is bounded* (`slotupdate.comp`, `Store::copy_faults`): a record that names a block past its buffer is not written and is counted; the count is a rule-32 error at the submission's completion and in the stats line (`copy records past their buffer N`). Before, such a record wrote up to 32 GiB past the buffer's device address. Test: `a_copy_record_past_its_buffer_is_not_written_and_counted`. Every pass of the update now refuses what is outside the store's buffers (S6 holds by the shaders, not by the records being right).
  * *`VKB_EXPAND_BUFFERS=0`:* buffer views stay on the renderer's job.
* **Runs that answer it (main agent), each STRICT with `VKB_EXPAND_CHECK=16`, same save:** (1) no `VKB_SLOT_EXPAND` (this branch's base rate); (2) `VKB_SLOT_EXPAND=1 VKB_EXPAND_BUFFERS=0`; (3) `VKB_SLOT_EXPAND=1`. A `copy records past their buffer` count above 0 in any of them names the store. (2) clean and (3) not names the buffer views built on the card.

### vk341-vk343 and the write ring (2026-12-10)

* **The arms:** vk341 (no expansion) clean, vk342 (`VKB_SLOT_EXPAND=1 VKB_EXPAND_BUFFERS=0`) crashed at 329 s, vk343 (`VKB_SLOT_EXPAND=1`) clean; `copy records past their buffer 0` in all three. The buffer views built on the card are not the cause, and the copy pass wrote nowhere outside its buffers. With the expansion on: six runs ended in the title reading wrong bytes (vk310, vk315, vk331, vk337, vk338, vk342), two did not (vk330, vk343).
* **vk338's object, read in Ghidra** (the decompiled text stays outside the repository). The fault is a virtual call on an object whose first 16 bytes are zeros; the object is an element of a store the caller walks by 32-bit offsets from a base (a table of streamed resources, each with a key and a pointer to its object); the walk runs on a job thread that only counts a reference down afterwards. So the wrong bytes are in a streamed resource's own memory: a pool page the title shows at two addresses and umem binds at three (`0x200812d4770`, `0x5614b4770`, `0x865ad4770`). Who writes such a page: the title's loader (DirectStorage, fix-ups), the title's page mappings (xmem), and, from our side, whatever the device is told to write or bind there. Nothing of the slot store's is in that list by its own records.
* **The instrument: `XUMA_WRING=<file>`** (`umem/src/wring.rs`). The device's function table is wrapped once, where umem makes the device: every buffer copy, fill, update, image-to-buffer copy and query-result copy whose destination is a title window, and every sparse bind or unbind of a window, is noted (time, title address, length, source) before it is made. It is taken at the functions, not at the 60-odd call sites, so no site can be missed and a new one is covered. A second ring holds the views a program can store through (unordered buffer views by title address), the rows' state changes and each slot update recorded (serial, records, copy faults). Per 64 KiB page the last record of the first ring is kept after the ring turned (1,048,576 records a ring).
* **At a crash:** the crash report's note of each register's address gains `| write ring: ...`: every address that shows the same bytes (the ledger's views of the page, and the same memory bound elsewhere by the ring's binds), then for each the last write on its page, the latest writes over it, and the views a program could store through over it. Both rings are written to the file at the first note.
* **Not seen by it, said here so that an empty answer is read right:** what a shader stores (only that a view over the address was written into a slot); host writes outside the device (the PE side's DirectStorage and page mappings: their own records in the same crash note); a device object another crate loads from the same handle.
* **Run recipe (main agent):** the STRICT arm that crashes most, with the ring: `XUMA_WRING=<run folder>/wring.txt VKB_STRICT=1 VKB_SLOT_EXPAND=1 VKB_EXPAND_CHECK=16` (and the crash pages as before). Read at the crash: the `write ring:` part of the note of the register that held the faulting object (in vk338's shape: `rcx`), then `wring.txt` around that time. A write of ours over the object's bytes names the writer; `no write of ours on these pages, no view to store through over them` sends the search to the PE side's records in the same note. The ring costs about 110 MiB of host memory and one table lookup per copy or bind; it is not for measured runs.
* **Tests:** `umem` `wring::tests::the_last_write_of_a_page_is_kept_when_the_ring_has_turned` (a page's last write after the ring turned; a write found through a second address the same memory is bound at; a view to store through; the dump). The hooks themselves run on every device call of the vkback tests only when the variable is set: not run with it here.

### The ring after vk345 and vk347 (2026-12-10)

* **vk345, vk347:** no write of ours through the device (and, with the main agent's `CPU` records, none by our CPU) on the pages of the faulting pointers; only binds. vk347's dump had the first ring only and its report had no notes.
* **The second ring was lost with the process.** Three threads crashed at once; the first wrote the dump while another's report ended the process, in the middle of a million lines of the second ring. Now each ring is flushed before the next begins, the second ring writes its latest 262,144 records, and every other crashing thread waits for the dump (30 s at most) before its own notes.
* **The notes were lost to a lock.** The PE side's note took its pages' lock by one try and gave nothing when another crashing thread's note held it. It now asks again for up to half a second (once per process), and without the lock still gives the ledger's page and the ring's part.
* **The binds as they stand** (`wring.rs` `Binds`): the windows' sparse binds are kept in a table by title address and by memory, so the addresses that show the same bytes are known exactly at the crash, however long ago they were bound (before: from the ring's records only). A bind of memory that another title address is bound to as well is a record of its own (`ALIAS`); where the ledger has two different pages at the two addresses it is `ALIAS_OTHER_PAGE`, in capitals in the dump: a view on the card of a page whose CPU identity is another's, through which a program's stores would change that other page with no copy recorded. The ledger is only tried at a bind (a bind made under its lock is not compared), and an address the ledger does not show (a view for the card only) is not compared: an absent `ALIAS_OTHER_PAGE` is no proof.
* **Recipe:** unchanged. Read first: `grep "ANOTHER PAGE" wring.txt`; then the faulting registers' notes (`the bytes show at ...`, each address with its last write, the writes over it, the views a program could store through over it).

### The ring after vk351: objects bound on title memory (2026-12-10)

* **vk351:** the four faulting objects lie in a title range that was unbound and bound again, 8.8 s before the crash, to pool memory that two other title addresses show as well. No copy, no host write, no view to store through over those pages or the others; no `ANOTHER PAGE`. What the ring did not see: an object of the card bound on that same memory and written by the card itself (an image in place, a twin, a buffer of an acceleration structure), in particular one left bound there from before the title used the memory again.
* **Added (`wring.rs`, the same wrap of the device's functions):**
  * every image and buffer made, bound (whole or sparsely) and destroyed is in a table by handle: usage flags, memory, offset, length, when bound;
  * a bind or an end of an object on memory a title window shows is a record at the title addresses that memory shows at (`OBJECT`, `OBJECT_GONE`);
  * every command recorded that writes an image is noted on the image (its last write: when, how) and, for an image on such memory, in the ring (`OBJECT_WRITE`): a render pass's colour, depth and stencil attachments (through the views' images), clears, copies from buffers and images, blits, resolves.
* **At a crash,** the note of each address that shows the faulting bytes also lists the objects bound now on its memory (the 64 KiB page): kind, handle, usage, where on the memory, since when, its last write command, and `BOUND THERE BEFORE THIS ADDRESS WAS` when the object's bind is older than the title address's own bind. The file ends with every live object on memory the windows show.
* **What that answers for vk351's shape:** which writable object sat on the physical memory of the faulting pages after their rebind, or still sat there from before. **What it still does not see:** a program's stores through a storage image or a buffer (the object and its usage are listed, not the store); an acceleration structure's own build (its buffer is listed as an object; the build command is in an extension's table, not wrapped); objects of a second device.
* **Read first at the next crash:** `grep "BEFORE THIS ADDRESS" crashes.log`, then the `on the memory of` parts of the faulting registers' notes, then `# objects` at the end of `wring.txt`.
* **Tests:** the ring's unit test (an image bound on memory before a title address is bound to it again is named with its age and its last write; one destroyed is not, and its end is a record); `memory_contracts` `b2_`, `p1_11`, `c11_` with the variable set (the wraps on a live device: images, views, buffers, render passes).

### The ring after vk354: stores by address (2026-12-10)

* **vk354:** nothing of ours is bound on the faulting pages' memory but umem's own windows; the page mappings are in order. Left: what programs store by address through the title window.
* **Added:** a third ring of the **root views a program can store through** (`STORE_ROOT`: the address, the pipeline, the submission's serial), noted where the push block of a draw or dispatch takes the view's address (`draw.rs` `push_one`, through `cpuwrites::note`), once per submission and (pipeline, address). A root view has no length for us: the program stores from its address on. The renderer's own path of a slot's unordered buffer view (`bufview.rs`) is noted too (`STORE_VIEW` with the pipeline), beside the one made on the helper.
* **At a crash,** for each address that shows the faulting bytes: the four nearest root views below it within 256 MiB (distance, pipeline, serial, time), latest record of each (pipeline, address). `wring.txt` has the third ring whole, before the slot views.
* **Reading it:** a root view a few hundred bytes to a few MiB below the faulting object, noted after the title's rebind of the page, names the pipeline whose program could have written it; its shader is then the thing to read (what it stores, at which offsets). A root view far below, or only before the rebind, does not.
* **Still unseen:** stores through a storage image; a program that takes an address from memory itself (a table of addresses in a buffer) and stores there, with no view of ours.

