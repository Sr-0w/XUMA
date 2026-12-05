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
