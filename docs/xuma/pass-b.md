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
