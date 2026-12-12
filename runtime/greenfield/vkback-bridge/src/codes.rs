//! The bridge's call codes and argument block: one definition, used by the bridge
//! ([`crate::dispatch`]) and its callers in the same process (xuma-gpu-vk, xuma-hle).
//! Every call takes a pointer to one [`Call`]: six inputs, six outputs, a return value
//! (0 = ok, 1 = "nothing to do" where noted, negative = error; see [`OP_LAST_ERROR`]).

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct Call {
    pub a: [u64; 6],
    pub o: [u64; 6],
    pub ret: i64,
}

/// a1 = vram_limit (0 = none), a2 = chunk_size (0 = default). o0 = device bias (0 until the first window
/// is made), o1 = 1 if capture/replay. (a0 bit 0 and a3 chose the sparse mode and its bias until flatimpl.)
pub const OP_INIT: u32 = 0;
/// a0 = kind (0 Vram, 1 GttCached, 2 GttWriteCombined), a1 = addr, a2 = len, a3 = prot (0 none, 1 r, 2 rw).
/// o0 = block id, o1 = kind placed, o2 = device address, o3 = VkBuffer, o4 = VkDeviceMemory, o5 = buffer offset.
pub const OP_COMMIT: u32 = 1;
/// Same, but a0 = Xbox attributes; ret 1 = CPU-only attributes (nothing allocated).
pub const OP_COMMIT_ATTR: u32 = 2;
/// a0 = block, a1 = offset, a2 = len, a3 = at.
pub const OP_VIEW: u32 = 3;
/// a0 = at, a1 = len. a2 [`UNVIEW_FAILED_REMAP`]: unview nothing, only tell umem's timeline
/// (`UMEM_TIMELINE`) that a remap of the caller failed and left `[at, at + len)` unmapped (xmem.rs,
/// memtimeline).
pub const OP_UNVIEW: u32 = 4;
/// `OP_UNVIEW` a2 bit: nothing is unviewed, the timeline is told of a failed remap.
pub const UNVIEW_FAILED_REMAP: u64 = 1 << 0;
/// a0 = block.
pub const OP_DECOMMIT: u32 = 5;
/// a0 = addr, a1 = len, a2 = prot.
pub const OP_PROTECT: u32 = 6;
/// a0 = kind, a1 = size, a2 = chunk size, a3 [`POOL_TITLE_PAGES`]. o0 = pool.
pub const OP_POOL_CREATE: u32 = 7;
/// `OP_POOL_CREATE` a3 bit: the pool holds the title's physical pages, the page ledger's
/// `Backing::Pool(offset)`: umem publishes its views at title addresses in the ledger (umem
/// `pool_title_pages`).
pub const POOL_TITLE_PAGES: u64 = 1 << 0;
/// a0 = pool, a1 = offset, a2 = len, a3 = at, a4 = kind for the chunks this view backs (0: the pool's, else kind + 1).
/// a5 [`POOL_VIEW_HOST_RANGE`]: `at` is the caller's own window over the pool, never a title address (umem `host_range`);
/// a5 [`POOL_VIEW_GPU_ONLY`]: bound for the GPU only, nothing mapped for the CPU (umem `pool_view_gpu_only`).
/// a5 [`POOL_VIEW_GPU_ONLY_BATCH`]: batched GPU-only pool ops (`a1 = *const GpuPoolOp`, `a2 = count`).
/// a5 [`POOL_VIEW_CPU_BATCH`]: batched CPU-mapped pool ops (`a1 = *const GpuPoolOp`, `a2 = count`, optional `POOL_VIEW_HOST_RANGE`).
pub const OP_POOL_VIEW: u32 = 8;
/// `OP_POOL_VIEW` a5 bit: `at` is the caller's own window over the pool, never a title address (umem `host_range`).
pub const POOL_VIEW_HOST_RANGE: u64 = 1 << 0;
/// `OP_POOL_VIEW` a5 bit: a view in one of the title's GPU-only view spaces (console protection 0x800).
pub const POOL_VIEW_GPU_ONLY: u64 = 2;
/// `OP_POOL_VIEW` a5 bit: batched GPU-only pool ops (`a1 = *const GpuPoolOp`, `a2 = count`).
pub const POOL_VIEW_GPU_ONLY_BATCH: u64 = 4;
/// `OP_POOL_VIEW` a5 bit: batched CPU-mapped pool ops (`a1 = *const GpuPoolOp`, `a2 = count`).
pub const POOL_VIEW_CPU_BATCH: u64 = 1 << 3;

/// One pool op in a `POOL_VIEW_GPU_ONLY_BATCH` or `POOL_VIEW_CPU_BATCH` call (`offset == u64::MAX`: unview `[at, at + len)`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GpuPoolOp {
    pub offset: u64,
    pub len: u64,
    pub at: u64,
    pub want: u64,
}
/// a0 = pool, a1 = offset, a2 = len.
pub const OP_POOL_RELEASE: u32 = 9;
/// a0 = pool.
pub const OP_POOL_DESTROY: u32 = 10;
/// a0 = pool, a1 = offset; ret = kind of the backing chunk, or -1 (not backed yet).
pub const OP_POOL_KIND: u32 = 11;
/// a0 = cpu address; ret 1 = not mapped. o0 = VkBuffer, o1 = offset, o2 = device address, o3 = bytes remaining.
pub const OP_LOCATE: u32 = 12;
/// o0 = spills, o1 = chunks created, o2 = chunks freed, o3 = device bias (known after the first commit).
pub const OP_STATS: u32 = 13;
/// a0 = kind. o0 = heap budget, o1 = heap usage, o2 = held, o3 = used.
pub const OP_BUDGET: u32 = 14;
/// GPU copy (vkCmdCopyBuffer) between two CPU addresses: a0 = src, a1 = dst, a2 = len.
pub const OP_GPU_COPY: u32 = 15;
/// GPU fill: a0 = dst cpu address, a1 = len, a2 = value.
pub const OP_GPU_FILL: u32 = 16;
/// a0 = pointer to a buffer, a1 = capacity; ret = bytes written (the last error text of this process).
/// a2 != 0 (crash reports): instead, umem's GPU bindings of the chunk byte under title address a2.
pub const OP_LAST_ERROR: u32 = 17;
/// vkback live: a0 = pointer to a batch of events (events.bin layout without the
/// magic), a1 = bytes. Copied and queued for the renderer thread. o0 = bytes queued after it.
pub const OP_LIVE_EVENTS: u32 = 18;
/// o0 = bytes queued, o1 = batches handled, o2 = 1 if the renderer stopped (panic).
pub const OP_LIVE_STATS: u32 = 19;
/// vkback live: a0 = pointer to u64[2 * a1] (fence, value) pairs the GPU has reached; waits up to a2 ms for one. ret = pairs written. A pair
/// whose first word is one of the `DONE_*` tags is no fence: work the caller does at that point,
/// in order, before the fences after it. (The `DONE_LAND` tag, readbacks landed by the CPU
/// into memory umem did not back, is gone with that path: memtimeline 2026-11-29.)
pub const OP_LIVE_DONE: u32 = 20;
/// `OP_LIVE_DONE` tag: write the GPU clock (the D3D12 path's) at the address in the second word.
pub const DONE_STAMP_GPU: u64 = u64::MAX;
/// `OP_LIVE_DONE` tag: write the system clock at the address in the second word.
pub const DONE_STAMP_SYSTEM: u64 = u64::MAX - 1;
/// vkback live: a0 = pointer to u64[2 * a1] (title address, length) ranges the
/// caller is to guard for texture writes (length bit 63: stop guarding); ret = pairs written.
pub const OP_LIVE_GUARDS: u32 = 21;
/// a0 = address, a1 = length: ret = 1 if part of it is VRAM or write-combined GTT (a CPU read
/// there runs at 0.02-0.16 GB/s), 0 otherwise. The HLE's checked entry point for its reads.
pub const OP_CPU_READ_SLOW: u32 = 22;
/// vkback live: the title's window, to present into. a0 = its HWND, a1/a2 = client width/height
/// (for the log).
pub const OP_LIVE_WINDOW: u32 = 23;
/// vkback live, page mappings in queue order (vkback maporder.rs): a0 = the
/// `CopyPageMappingsBatchX` call's event sequence number, a1 = pointer to u64[2 * a2] destination
/// (address, length) ranges, a3 = what: `REMAP_DEFERRED` (registered; mapped once released, ret 1 =
/// refused, map now), `REMAP_APPLYING` (it is about to be mapped; a1/a2 unused).
pub const OP_LIVE_REMAP: u32 = 24;
pub const REMAP_DEFERRED: u64 = 0;
pub const REMAP_APPLYING: u64 = 2;
/// The caller's remapper wait (vkback maporder.rs `take_released`): a3 = every number up to it is mapped
/// (0: none yet); a0 = pointer to u64[a1] for released numbers, waits up to a2 ms for one. ret = numbers
/// written.
pub const OP_LIVE_REMAPS: u32 = 25;
/// vkback live: a hotkey went down. a0 = its Windows virtual-key code (the HLE's
/// input poll thread sends F1-F12 only); vkback hotkey.rs maps keys to actions. ret 0.
pub const OP_LIVE_HOTKEY: u32 = 26;
/// vkback live: the caller's note of one title present for the frame flight
/// recorder (vkback frec.rs). a0 = present number (counted as the renderer counts them), a1 = us since
/// the title's previous Present, a2 = the title thread's CPU us in that time, a3 = heap-sync us (all
/// threads), a4 = DirectStorage requests, a5 = DirectStorage KiB. ret 0; never waits.
pub const OP_LIVE_FRAME: u32 = 27;
/// vkback live: in-game quality overlay input & live config sync.
/// a0 = command (0 = sync, 1 = nav action in a1, 2 = storage path ptr in a1 / len in a2).
/// o0 = 1 if overlay open, o1 = live render scale f32 bits (0 = default), o2 = live fps limit (u32::MAX = default), o3 = upscaler kind (0 = default).
pub const OP_LIVE_OVERLAY: u32 = 28;
/// vkback live: synchronisation on CPU access (vkback cpusync.rs). a0 = the token of a `SYNC`
/// event the caller sent: returns once the renderer handled that event and the GPU ran the
/// write-backs it recorded for it. ret = 0: title memory is up to date; 1: the renderer stopped.
pub const OP_LIVE_SYNC: u32 = 29;
/// vkback live: a0 = the address of the caller's
/// `extern "C" fn(*const u64, usize)` that takes guard requests at once on the calling thread
/// (vkback texwatch.rs `ARM_NOW`). ret = 0.
pub const OP_LIVE_ARM: u32 = 30;
/// C0 check of umem's books against the page ledger and the OS a0 = pages to
/// look at. ret = pages looked at; each disagreement is a rule-32 invariant raised in umem.
pub const OP_C0_CHECK: u32 = 31;
/// Our own write (an emulated GPU or DMA write) into GPU-only title memory, which has no CPU view
/// (umem `write_native`): a0 = title address, a1 = pointer to the bytes, a2 = length. ret 0 = written.
pub const OP_WRITE_NATIVE: u32 = 32;
/// Entries of the bridge's call table (every call above): the table's array type
/// (`[Entry; OP_COUNT]`) makes a missing or extra entry a build error.
pub const OP_COUNT: usize = OP_WRITE_NATIVE as usize + 1;
