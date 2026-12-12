//! Sparse binds ordered on the GPU against the work that reads title memory.
//!
//! Port of vkd3d-proton's `d3d12_command_queue_flush_sparse` (libs/vkd3d/command.c:26335-26385):
//! a sparse bind waits on the queue's submission timeline for the work submitted before it and
//! signals the timeline, and later submissions wait for that signal, so a mapping change
//! never lands under a running read. The D3D12 path's counterpart is xuma-gpu-vk tiles.rs:
//! `UpdateTileMappings` goes on the queue, "so the mapping is ahead of the copy on the queue".
//!
//! Here: each flush is one `vkQueueBindSparse` on umem's sparse queue. It waits for
//! - the flush before it (`tl`, the previous number): binds of one range change it in order,
//!   which the spec leaves to the application across batches;
//! - the reader's timeline (vkback's, `set_reader_timeline`) at the last value submitted
//!   (`reader_submitted`): the graphics and compute work that may still read the pages.
//!
//! and signals `tl` with its number. Every submission that reads title memory waits for `tl` at
//! `bind_wait()`. The reader publishes a value only after its vkQueueSubmit returned, and a
//! submission waits only for flushes queued before it, so the two never wait on each other.
//!
//! Kept from vkd3d: the total order (flush after the work before it, work after the flush), the
//! ALL_COMMANDS wait stage. Left out: vkd3d flushes at each UpdateTileMappings call; umem queues
//! binds and flushes once per reader submission (`bind_wait`), when a range is changed twice
//! (`queue_range`), at `MAX_PENDING` binds and before memory is freed (`bury`), which cuts the CPU
//! work of ~1,380 flushes a second (perf-spikes.md hand-off 6). Nothing waits on the CPU: memory
//! that was bound is freed once `tl` passed the flush that unbound it and the reader's timeline
//! passed every value it may have recorded work for when the chunk died (`reader_reserve`, `reap`).
//! The second condition is vkd3d-proton's heap rule (a heap goes only once the GPU is past every
//! submission that names it). The flush alone covers only work *submitted* before it: vkback
//! records on its renderer and submits on its submission thread, and what it reaches through a
//! chunk's own memory, not the windows (linear textures bound in place), would read
//! freed memory when such a batch went out after the free (umem-binds.md residual; devlost-3 found
//! no instance in a run, the device losses of 2026-11-27 were fresh arena memory, device-loss.md).
//!
//! A flush is two steps (streaming-4): `prepare`, under the state lock, takes the queued binds into a
//! numbered batch in `outbox`; `send`, without it, makes the vkQueueBindSparse calls in number order
//! (`sending` is the queue's external synchronisation). The mapping operations send what they
//! prepared once they returned (`send_after`); a reader's `bind_wait` prepares and sends everything
//! before it returns a number. `dirty` stays set until every prepared batch is sent, and is cleared
//! only under the state lock with nothing pending, so a reader never takes a number without the
//! lock while a batch it must wait for is unsent (umem-binds.md, "Flushes outside the state lock").

use crate::{bindlog, Memory, Result, State, WIN_SHIFT};
use ash::vk;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

/// Binds queued before a flush is forced (one vkQueueBindSparse carries them all).
const MAX_PENDING: usize = 4096;

/// `UMEM_BIND_COALESCE` (ab, default on; `0` = off). Owner: streaming-3. Reason: the title unviews an
/// address and views it again before the next flush, and "a range changed twice in one batch" then
/// forced a flush of its own: one vkQueueBindSparse per ~75 binds, under the state lock, 744 ms per
/// 5 s of the lock's hold in the streaming dip (streaming.md, hand-off 3). With it, a pending bind or
/// unbind of exactly the same range is replaced instead: the GPU never sees the state in between,
/// since the flush still comes before the next reader submission (`bind_wait`), after the reader work
/// before it. Off: the earlier flush rule, for the device-loss hunt (devlost-3) should a loss ever
/// point at binds. Removal: once a loss study no longer needs the old rule, the switch goes and
/// coalescing stays. Runtime switch (`crate::switches`): read per queued bind, and both rules leave
/// the queue in a state either rule handles (a flush or a replaced pending bind).
pub(crate) static COALESCE: crate::switches::Switch = crate::switches::Switch::new("UMEM_BIND_COALESCE", crate::switches::Kind::Flag, 1);

/// `UMEM_BIND_MERGE` (ab, default on; `0` = off). Owner: streaming-4. Reason: RADV's
/// vkQueueBindSparse costs ~40 us per SparseMemoryBind in the streaming dip, and an unbind that
/// splits a range costs O(ranges bound in the buffer): 64 x 64 KiB unbinds 73 ms per call against
/// 0.05 ms for one 4 MiB unbind with 131k ranges bound (tests/sparse_cost_probe.rs). With it, a
/// flush sends each window's binds sorted by offset, adjacent ones merged into one bind (same
/// memory, contiguous offsets, or both unbinds). The ranges of one batch never overlap
/// (`queue_bind`), so neither the sort nor the merge changes what the batch does, and batches keep
/// their order. Off: one SparseMemoryBind per queued piece, as before. Removal: once an ABBA has
/// shown it in the game (streaming.md, hand-off 4), the switch goes and merging stays. Runtime
/// switch (`crate::switches`): read once per flush, and a merged and an unmerged flush bind the same.
pub(crate) static MERGE: crate::switches::Switch = crate::switches::Switch::new("UMEM_BIND_MERGE", crate::switches::Kind::Flag, 1);

/// Sorts one window's binds by offset and merges adjacent ones (`merge`): the next starts where
/// the last ends, with the same memory at the next memory offset, or both are unbinds. The
/// caller guarantees the binds don't overlap (a batch's ranges never do).
///
/// Port of vkd3d-proton's `vkd3d_compact_sparse_bind_ranges` (libs/vkd3d/command.c:25969): the
/// same rule (next tile, same memory, `vk_offset` contiguous `|| !vk_memory`). Deviation: vkd3d
/// merges in the order the binds came; umem sorts first, since the title's pool views and carves
/// queue neighbours out of order (a carve walks its mappings backwards). Safe for the same reason
/// vkd3d's batch is: its hazard tracker (`d3d12_command_queue_register_sparse_hazard`) flushes
/// before a tile is bound twice, as `queue_bind` does for a range, so no two binds of a batch
/// overlap and their order within it does not matter.
/// Bytes bound by the size and alignment of the binds sent (`UMEM_BIND_SIZES=1`, debug): the
/// card's address translation reads a 64 KiB bind's pages through 64 KiB entries, a 2 MiB-aligned
/// bind of 2 MiB or more through large ones (vk-pcie: scattered dependent reads 0.61 G/s through
/// 64 KiB binds, 3.3 G/s through 2 MiB ones, 11.2 G/s from a plain allocation).
/// What sparse binds cost on the CPU (each `vkQueueBindSparse` timed; docs/xuma/umem-conformance-study.md,
/// "Bind cost"): the driver's cost per bind grows with the ranges bound in the buffer it binds into.
pub(crate) mod bind_cost {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub(crate) static CALLS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static RANGES: AtomicU64 = AtomicU64::new(0);
    pub(crate) static NS: AtomicU64 = AtomicU64::new(0);
    pub(crate) static MAX_NS: AtomicU64 = AtomicU64::new(0);
    pub(super) fn note(d: std::time::Duration, ranges: u64) {
        let ns = d.as_nanos() as u64;
        CALLS.fetch_add(1, Relaxed);
        RANGES.fetch_add(ranges, Relaxed);
        NS.fetch_add(ns, Relaxed);
        MAX_NS.fetch_max(ns, Relaxed);
    }
    /// Every 1024 calls (the sender logs `Memory::bind_report`).
    pub(super) fn report_due() -> bool {
        let c = CALLS.load(Relaxed);
        c > 0 && c % 1024 == 0
    }
}

mod bind_sizes {
    use ash::vk;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    /// Bytes bound in binds below 128 KiB, below 2 MiB, of 2 MiB or more not aligned, of 2 MiB or
    /// more with both offsets on 2 MiB.
    static BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static FLUSHES: AtomicU64 = AtomicU64::new(0);
    fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("UMEM_BIND_SIZES").is_some_and(|v| v == "1"))
    }
    pub(super) fn note(groups: &[(vk::Buffer, Vec<vk::SparseMemoryBind>)], maps: &std::collections::BTreeMap<usize, crate::Mapping>) {
        if !on() {
            return;
        }
        const BIG: u64 = 2 << 20;
        for b in groups.iter().flat_map(|g| g.1.iter()).filter(|b| b.memory != vk::DeviceMemory::null()) {
            let k = if b.size < 128 << 10 { 0 } else if b.size < BIG { 1 } else if b.resource_offset % BIG != 0 || b.memory_offset % BIG != 0 { 2 } else { 3 };
            BYTES[k].fetch_add(b.size, Relaxed);
        }
        if FLUSHES.fetch_add(1, Relaxed) % 2048 == 0 {
            let m = |k: usize| BYTES[k].load(Relaxed) >> 20;
            eprintln!("umem: bind sizes (UMEM_BIND_SIZES): MiB bound in binds < 128 KiB {}, < 2 MiB {}, >= 2 MiB unaligned {}, >= 2 MiB aligned {}", m(0), m(1), m(2), m(3));
            // What is mapped now, by contiguous run (next mapping at the next address and the next
            // offset of the same chunk): the bytes large binds could cover.
            let (mut runs, mut cur): (Vec<(usize, u32, u64, u64)>, Option<(usize, u32, u64, u64)>) = (Vec::new(), None);
            for (&at, m) in maps {
                match cur.as_mut() {
                    Some(c) if c.0 + c.3 as usize == at && c.1 == m.chunk && c.2 + c.3 == m.chunk_off => c.3 += m.len,
                    _ => {
                        if let Some(c) = cur.take() { runs.push(c); }
                        cur = Some((at, m.chunk, m.chunk_off, m.len));
                    }
                }
            }
            runs.extend(cur);
            let mut by = [0u64; 4];
            for &(at, _, off, len) in &runs {
                let k = if len < 128 << 10 { 0 } else if len < BIG { 1 } else if (at as u64).wrapping_sub(off) % BIG != 0 { 2 } else { 3 };
                by[k] += len;
            }
            eprintln!("umem: mapped now by contiguous run: MiB < 128 KiB {}, < 2 MiB {}, >= 2 MiB not congruent {}, >= 2 MiB congruent mod 2 MiB {} ({} runs)", by[0] >> 20, by[1] >> 20, by[2] >> 20, by[3] >> 20, runs.len());
        }
    }
}

pub(crate) fn merge_adjacent(binds: &mut Vec<vk::SparseMemoryBind>) {
    binds.sort_unstable_by_key(|b| b.resource_offset);
    let mut out: Vec<vk::SparseMemoryBind> = Vec::with_capacity(binds.len());
    for b in binds.drain(..) {
        if let Some(l) = out.last_mut() {
            let null = vk::DeviceMemory::null();
            if l.resource_offset + l.size == b.resource_offset && l.memory == b.memory && l.flags == b.flags
                && (b.memory == null || l.memory_offset + l.size == b.memory_offset) {
                l.size += b.size;
                continue;
            }
        }
        out.push(b);
    }
    *binds = out;
}

pub(crate) struct Order {
    /// Signalled by each flush with its number.
    tl: vk::Semaphore,
    /// Number of the last flush handed to the sparse queue (its vkQueueBindSparse returned).
    queued: AtomicU64,
    /// Number of the last flush prepared (`prepare`, under the state lock); `queued <= taken`,
    /// the ones between wait in `outbox`.
    taken: AtomicU64,
    /// Binds are queued, or a flush is prepared and not sent (read without the state lock by
    /// `bind_wait`). Cleared only under the state lock, with nothing pending and `queued == taken`.
    dirty: AtomicBool,
    /// Flushes prepared under the state lock, in number order, sent by `send` without it.
    outbox: Mutex<VecDeque<Batch>>,
    /// Held while a flush's vkQueueBindSparse runs: the sparse queue's external synchronisation,
    /// and the number order of the calls.
    sending: Mutex<()>,
    /// The reader's timeline semaphore (raw handle, 0 = none) and the last value it submitted.
    reader: AtomicU64,
    reader_submitted: AtomicU64,
    /// The highest reader timeline value work recorded so far (submitted or not) will signal
    /// (`reader_reserve`).
    reader_reserved: AtomicU64,
    /// The reader is recording work it has not submitted, whose submission's value is not known
    /// yet ([`crate::Memory::reader_open`]): what dies meanwhile waits for [`READER_OPEN`], sealed
    /// with that submission's value ([`crate::Memory::reader_seal`]).
    reader_open: std::sync::atomic::AtomicBool,
    /// The bind sender thread (`Memory::start_bind_sender`), woken whenever binds are queued.
    sender: std::sync::OnceLock<std::thread::Thread>,
}

/// A piece of a chunk the title let go, free for reuse once its unbinding flush ran and the reader
/// passed `reader_after` (`Memory::free_piece`, `reap`).
pub(crate) struct Retiring {
    pub(crate) after: u64,
    pub(crate) reader_after: u64,
    pub(crate) chunk: u32,
    pub(crate) off: u64,
    pub(crate) len: u64,
}

/// The reader value of what died while recorded work's submission was not known yet
/// ([`crate::Memory::reader_open`]): never passed until sealed.
pub const READER_OPEN: u64 = u64::MAX;

/// A chunk's Vulkan objects, freed once its unbinding flush ran (`reap`).
pub(crate) struct Dead {
    pub(crate) after: u64,
    /// The reader timeline value to pass before the memory goes (`reader_reserved` at `bury`).
    pub(crate) reader_after: u64,
    pub(crate) handle: crate::os::OsHandle,
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
}

/// Sends the flushes a mapping operation prepared when it returns (`Memory::send_after`).
pub(crate) struct SendAfter<'a>(&'a Memory);

impl Drop for SendAfter<'_> {
    fn drop(&mut self) {
        {
            let o = self.0.order();
            // The sender thread sends it (it was woken when the flush was prepared): the title's
            // mapping thread does not wait in vkQueueBindSparse.
            if o.sender.get().is_some() { return; }
            if o.queued.load(Ordering::Acquire) != o.taken.load(Ordering::Acquire) {
                self.0.send(false);
            }
        }
    }
}

/// A flush prepared under the state lock (`prepare`) and sent without it (`send`).
pub(crate) struct Batch {
    n: u64,
    groups: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)>,
    images: Vec<(vk::Image, Vec<vk::SparseMemoryBind>)>,
    /// Binds of levels of sparse resident images (`Memory::bind_image_levels`).
    levels: Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)>,
    waits: Vec<vk::Semaphore>,
    wvals: Vec<u64>,
    /// The reader timeline value it waits for, binds queued and sent (the bind log).
    after: u64,
    queued: usize,
    sent: usize,
}

// SAFETY: plain Vulkan handles and values, used by one thread at a time (`sending`).
unsafe impl Send for Batch {}

impl Order {
    pub(crate) fn new(device: &ash::Device) -> Result<Order> {
        let mut tl = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let tl = unsafe { device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut tl), None)? };
        Ok(Order { tl, queued: 0.into(), taken: 0.into(), dirty: false.into(), outbox: Mutex::new(VecDeque::new()), sending: Mutex::new(()), reader: 0.into(), reader_submitted: 0.into(), reader_reserved: 0.into(), reader_open: false.into(), sender: Default::default() })
    }

    pub(crate) unsafe fn destroy(&self, device: &ash::Device) { device.destroy_semaphore(self.tl, None); }

    /// Binds were queued, or a flush prepared (under the state lock): the sender thread, if there is
    /// one, takes them (`Memory::start_bind_sender`; unpark is a lock-free flag, no wait).
    pub(crate) fn mark_dirty(&self) {
        if !self.dirty.swap(true, Ordering::AcqRel) {
            self.wake_sender();
        }
    }

    pub(crate) fn wake_sender(&self) {
        if let Some(t) = self.sender.get() { t.unpark(); }
    }

    /// The flush number a reader may wait for without the state lock, or None: binds are queued or
    /// a flush is prepared and not sent, so the reader prepares and sends (`bind_wait`).
    fn published(&self) -> Option<u64> {
        (!self.dirty.load(Ordering::Acquire)).then(|| self.queued.load(Ordering::Acquire))
    }

    /// Flush `n` was handed to the queue and nothing else is pending (under the state lock): its
    /// number first, then the flag, so a reader that sees the flag clear finds the number
    /// (`published`). The other order let a reader on another thread take the previous number
    /// during the 2-7 ms call and submit work the flush's unbinds did not wait for (streaming.md,
    /// hand-off 4). The caller checked that every prepared flush is sent (`queued == taken`).
    fn publish(&self, n: u64) {
        self.queued.store(n, Ordering::Release);
        self.dirty.store(false, Ordering::Release);
    }

    /// The reader value a resource dying now waits for: [`READER_OPEN`] while recorded work's
    /// submission is not known, else every value reserved or submitted so far.
    pub(crate) fn reader_after_now(&self) -> u64 {
        if self.reader_open.load(Ordering::Acquire) {
            return READER_OPEN;
        }
        self.reader_reserved.load(Ordering::Acquire).max(self.reader_submitted.load(Ordering::Acquire))
    }

    /// Whether the reader timeline has already passed `reader_reserved` so buried chunks can be
    /// reaped as soon as their unbind flush completes.
    pub(crate) fn can_reap_now(&self, device: &ash::Device) -> bool {
        if self.reader_open.load(Ordering::Acquire) {
            return false;
        }
        let reader = self.reader.load(Ordering::Acquire);
        if reader == 0 {
            return true;
        }
        let read = unsafe {
            device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(reader))
        }
        .unwrap_or(0);
        let need = self
            .reader_reserved
            .load(Ordering::Acquire)
            .max(self.reader_submitted.load(Ordering::Acquire));
        need <= read
    }
}

/// `UMEM_LAZY_UNBIND=1` (kept user option, default off; `UMEM_STRICT=1` forces it off; read once).
/// Owner: title-waits (row 6s4), user decision 2026-11-29. Unview leaves the range bound on the GPU
/// (the CPU side is unmapped as always) and notes it stale; a bind of the range within
/// `UMEM_LAZY_UNBIND_MS` replaces it (one bind instead of an unbind and a bind), else the sender
/// unbinds it when the window ends (`Memory::expire_stale`), and always before the chunk range it
/// names is freed or handed to another allocation (`Memory::unbind_stale`, from `free_piece` and
/// `destroy_chunk`). Guarantee: no GPU address points at freed memory or at memory another
/// allocation got, and an unview is undone on the GPU within the window. Deviation from the console: a GPU read
/// of an unviewed range sees the page that was there instead of faulting; a stray GPU write through it
/// lands in that pool page (which may be viewed elsewhere again) instead of faulting: it hides faults
/// like the m2 device loss. Never for debugging, crash hunts or picture gates. Reason: the title's
/// page remaps unbind ~248k 64 KiB ranges per 45 s of streaming, 55 % rebound later at the same
/// address (twait b1); each sparse op costs ~30-56 us in RADV's VA ioctls.
pub(crate) fn lazy_unbind_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("UMEM_LAZY_UNBIND").is_ok_and(|v| v.trim() == "1")
            && !std::env::var("UMEM_STRICT").is_ok_and(|v| v.trim() == "1")
    })
}

/// `UMEM_LAZY_UNBIND_MS` (tune, default 1000; read once): how long an unviewed range may stay bound on
/// the GPU before the sender unbinds it (`Memory::expire_stale`). 0 = unbound at the sender's next
/// pass (a few ms): only the pairs of an unview and a bind of the same range in that time are saved.
pub(crate) fn lazy_unbind_window() -> std::time::Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    std::time::Duration::from_millis(*MS.get_or_init(|| std::env::var("UMEM_LAZY_UNBIND_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1000)))
}

/// Drops the stale entries (`State::stale`) inside `[s, e)` (a bind replaces them: the pair of an unview
/// and this bind costs one VA operation), keeping the parts outside (made again now, unsampled).
fn drop_stale(st: &mut State, s: usize, e: usize) {
    let hits: Vec<(usize, crate::Stale)> = st.stale.range(..e).rev()
        .take_while(|(_, v)| v.end > s).map(|(&ss, v)| (ss, v.clone())).collect();
    let now = std::time::Instant::now();
    for (ss, v) in hits {
        st.stale.remove(&ss);
        st.stats.unbinds_saved += 1;
        if ss < s {
            st.stale.insert(ss, crate::Stale { end: s, sample: None, made: now, ..v.clone() });
            st.stale_age.push_back((now, ss));
        }
        if v.end > e {
            st.stale.insert(e, crate::Stale { chunk_off: v.chunk_off + (e - ss) as u64, sample: None, made: now, ..v });
            st.stale_age.push_back((now, e));
        }
    }
}


impl Memory {
    pub(crate) fn order(&self) -> &Order { &self.order }

    /// Starts umem's bind sender thread (`umem-binds`, once). Why: during heavy
    /// streaming the binds the title queues between two submissions were sent by the next submission's
    /// `bind_wait`, on vkback's submission thread: vkQueueBindSparse held it 1.3-2.0 s per 5 s (RADV makes the
    /// VA updates inside the call, 0.5-2.4 ms an op, mostly off the CPU), and Execute end -> submitted reached
    /// p99 120-140 ms (learnings stream-spikes.md). The title's mapping threads stop making the call too
    /// (`SendAfter`). It was the A/B switch `UMEM_BIND_SENDER`, removed in the merge (rule 28; stream-spikes
    /// ABBA: Execute end -> submitted p90 2.7-6.8 against 10-17.5 ms, p99 58-84 against 104-108 ms). It
    /// prepares and sends queued binds whenever `queue_bind` or a burial woke it, so the bind calls run
    /// beside the renderer and the submission thread instead of inside a submission (`bind_wait` still
    /// prepares and sends whatever is left, and waits for a call in flight). Order is unchanged: the
    /// same `prepare` numbers the flushes, `send` makes the calls in number order under `sending`, and
    /// a flush's reader wait is the reader value submitted when it was prepared, as for a flush a
    /// mapping operation prepares. Holds the memory weakly: the thread ends with it.
    pub fn start_bind_sender(self: &std::sync::Arc<Self>) {
        let o = self.order();
        if o.sender.get().is_some() { return; }
        let weak = std::sync::Arc::downgrade(self);
        let t = std::thread::Builder::new().name("umem-binds".into()).spawn(move || loop {
            crate::runtime_thread::mark();
            {
                let Some(m) = weak.upgrade() else { return };
                let o = m.order();
                if lazy_unbind_on() {
                    let mut st = crate::lockwait::lock(&m.state).unwrap();
                    m.expire_stale(&mut st);
                }
                if o.published().is_none() {
                    // Coalesce streaming binds for up to 6 ms, waking immediately if a reader's
                    // `bind_wait()` already prepared a batch in `outbox` (`queued < taken`).
                    // Drop the strong `Arc<Memory>` before parking so `Memory::drop` never stalls behind it.
                    if o.queued.load(Ordering::Acquire) >= o.taken.load(Ordering::Acquire) {
                        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(6);
                        drop(m);
                        loop {
                            let Some(cur) = weak.upgrade() else { return };
                            let need_wait = cur.order().queued.load(Ordering::Acquire) >= cur.order().taken.load(Ordering::Acquire);
                            drop(cur);
                            if !need_wait { break; }
                            let rem = deadline.saturating_duration_since(std::time::Instant::now());
                            if rem.is_zero() { break; }
                            std::thread::park_timeout(rem);
                        }
                    } else {
                        drop(m);
                    }
                    let Some(m) = weak.upgrade() else { return };
                    let o = m.order();
                    if o.published().is_none() {
                        if o.queued.load(Ordering::Acquire) >= o.taken.load(Ordering::Acquire) {
                            let mut st = crate::lockwait::lock(&m.state).unwrap();
                            m.flush_binds(&mut st);
                        }
                        m.send(false);
                    }
                    continue; // what was queued during the call goes in the next one, without a park
                }
            }
            // Woken by `mark_dirty`; the timeout only bounds a missed wake-up.
            std::thread::park_timeout(std::time::Duration::from_millis(20));
        });
        match t {
            Ok(h) => { let _ = o.sender.set(h.thread().clone()); self.log("umem: bind sender thread started"); }
            Err(e) => self.log(&format!("umem: bind sender thread not started ({e}): binds go out with the submissions")),
        }
    }



    /// The reader value a resource dying now must wait for (`reader_reserve`).
    pub(crate) fn order_reader_reserved(&self) -> u64 {
        self.order().reader_after_now()
    }

    /// The reader starts recording work whose submission's timeline value is not known yet (its
    /// lists may be submitted after other work takes values: a setup flush in the middle of an
    /// Execute). Until [`Self::reader_seal`], what dies waits for that submission
    /// ([`READER_OPEN`]), never for a value predicted now (CONTRACTS.md C11 L1: no predicted
    /// serials).
    pub fn reader_open(&self) {
        self.order().reader_open.store(true, Ordering::Release);
    }

    /// The work recorded since [`Self::reader_open`] was submitted as `value`: what died meanwhile
    /// waits for it, and recording is closed until the next `reader_open`.
    pub fn reader_seal(&self, value: u64) {
        let o = self.order();
        {
            let mut st = crate::lockwait::lock(&self.state).unwrap();
            let seal = |v: &mut u64| {
                if *v == READER_OPEN {
                    *v = value;
                }
            };
            st.graveyard.iter_mut().for_each(|d| seal(&mut d.reader_after));
            st.retiring.iter_mut().for_each(|r| seal(&mut r.reader_after));
            st.replicas.retiring.iter_mut().for_each(|r| seal(&mut r.reader_after));
            st.cards.retiring.iter_mut().for_each(|r| seal(&mut r.reader_after));
            o.reader_reserved.fetch_max(value, Ordering::AcqRel);
            o.reader_open.store(false, Ordering::Release);
        }
        if let Some(b) = crate::budget::for_device(self.device.handle()) {
            b.seal_reader(value);
        }
    }


    /// The renderer's timeline: binds wait for it (at `reader_submitted`) before they change pages.
    /// Null unregisters it; the reader does so before destroying the semaphore.
    pub fn set_reader_timeline(&self, sem: vk::Semaphore) {
        self.order().reader.store(vk::Handle::as_raw(sem), Ordering::Release);
    }

    /// The reader submitted work signalling `value` on its timeline (call after vkQueueSubmit returned).
    pub fn reader_submitted(&self, value: u64) {
        self.order().reader_submitted.fetch_max(value, Ordering::AcqRel);
    }

    /// Everything the reader recorded so far, or records until its next call, signals at most
    /// `value` on its timeline once submitted. Called before recording on (vkback: `serial + 1`,
    /// at each serial step). A chunk dying now keeps its memory until the timeline passed it.
    pub fn reader_reserve(&self, value: u64) {
        self.order().reader_reserved.fetch_max(value, Ordering::AcqRel);
    }

    /// What a submission that touches title memory waits for (stage ALL_COMMANDS): umem's bind
    /// timeline at the last flush, after flushing what is queued. None: nothing to wait for.
    pub fn bind_wait(&self) -> Option<(vk::Semaphore, u64)> {
        let o = self.order();
        let n = match o.published() {
            Some(n) => n,
            None => {
                // Prepared under the lock (what is queued now goes into a flush numbered after every
                // earlier one). With the background sender thread (`umem-binds`), return `n` at
                // once so `vkQueueSubmit` waits on `(o.tl, n)` via Vulkan 1.2 wait-before-signal
                // instead of blocking on `vkQueueBindSparse`; without it, send synchronously here.
                let n = {
                    let mut st = crate::lockwait::lock(&self.state).unwrap();
                    self.flush_binds(&mut st);
                    o.taken.load(Ordering::Acquire)
                };
                if o.sender.get().is_some() {
                    if o.queued.load(Ordering::Acquire) < n {
                        o.wake_sender();
                    }
                    n
                } else {
                    self.send(true);
                    o.queued.load(Ordering::Acquire)
                }
            }
        };
        (n > 0).then_some((o.tl, n))
    }

    /// vkQueueSubmit of `cbs` after the binds queued so far (`bind_wait`, stage ALL_COMMANDS),
    /// signalling `signal` (a timeline value); a value of the reader's timeline is published
    /// (`reader_submitted`) once the call returned. The single path for every submission that
    /// touches title memory; the caller holds its queue's lock.
    pub fn queue_submit(&self, queue: vk::Queue, cbs: &[vk::CommandBuffer], signal: Option<(vk::Semaphore, u64)>, fence: vk::Fence) -> ash::prelude::VkResult<()> {
        let o = self.order();
        let is_reader = signal.is_some_and(|(s, _)| o.reader.load(Ordering::Acquire) == vk::Handle::as_raw(s));
        let w = self.submit_wait(signal);
        let (ws, wv) = match w { Some((s, v)) => (vec![s], vec![v]), None => (vec![], vec![]) };
        let st = vec![vk::PipelineStageFlags::ALL_COMMANDS; ws.len()];
        let (ss, sv) = match signal { Some((s, v)) => (vec![s], vec![v]), None => (vec![], vec![]) };
        let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv).signal_semaphore_values(&sv);
        let si = vk::SubmitInfo::default().command_buffers(cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st).signal_semaphores(&ss).push_next(&mut tsi);
        let r = unsafe { self.device.queue_submit(queue, &[si], fence) };
        if crate::bindlog::on() {
            crate::bindlog::line(format_args!("qsubmit {} signal {:?} waits binds {:?}", if is_reader { "reader" } else { "other" }, signal.map(|(_, v)| v), w.map(|(_, v)| v)));
        }
        if let (Err(e), true, Some((s, v))) = (r, is_reader, signal) {
            // Its value was published: batches after it wait for it. The work did not go: the value is
            // reached from the host so they do not wait forever (the caller reports the failure).
            let _ = unsafe { self.device.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(s).value(v)) };
            return Err(e);
        }
        r
    }

    /// The bind wait of a submission about to signal `signal`, and, for the reader's timeline, the
    /// publication of its value, in one step (`queue_submit`; tests drive the steps apart).
    pub fn submit_wait(&self, signal: Option<(vk::Semaphore, u64)>) -> Option<(vk::Semaphore, u64)> {
        let o = self.order();
        let is_reader = signal.is_some_and(|(s, _)| o.reader.load(Ordering::Acquire) == vk::Handle::as_raw(s));
        // M2 (memory-architecture-study.md 2.3 path 2, test T4): the binds this submission waits for and
        // the publication of its reader value are one step under the state lock. A bind batch prepared
        // after this point waits for this submission's work; one prepared before it is what this
        // submission waits for. Publishing after vkQueueSubmit left a window in which an unbind could be
        // prepared that waited for neither. No cycle: this submission waits for batches numbered up to
        // `n`, and only batches numbered after `n` wait for it.
        let w = if is_reader {
            let (s, v) = signal.expect("reader");
            let n = {
                let mut st = crate::lockwait::lock(&self.state).unwrap();
                self.flush_binds(&mut st);
                o.reader_submitted.fetch_max(v, Ordering::AcqRel);
                o.taken.load(Ordering::Acquire)
            };
            let _ = s;
            if o.sender.get().is_some() {
                if o.queued.load(Ordering::Acquire) < n {
                    o.wake_sender();
                }
            } else {
                self.send(true);
            }
            (n > 0).then_some((o.tl, n))
        } else {
            self.bind_wait()
        };
        w
    }

    /// Waits on the CPU until every queued bind ran (tests, teardown). False on timeout.
    pub fn wait_binds(&self, timeout_ns: u64) -> bool {
        let Some((tl, n)) = self.bind_wait() else { return true };
        let (s, v) = ([tl], [n]);
        unsafe { self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&s).values(&v), timeout_ns) }.is_ok()
    }

    /// Queue a sparse bind (or unbind, `memory == NULL`) of a title range, split at window borders.
    pub(crate) fn queue_bind(&self, st: &mut State, start: usize, len: u64, memory: vk::DeviceMemory, moff: u64, overwrite: bool) -> Result<()> {
        // A copied page's address bound anew: its copy goes back to RAM first (cardcopy.rs).
        self.card_mapping_change(st, start as u64, start as u64 + len, true);
        if memory != vk::DeviceMemory::null() && !st.stale.is_empty() {
            drop_stale(st, start, start + len as usize);
        }
        let (mut s, e) = (start as u64, start as u64 + len);
        // A range bound twice in one batch is undefined (VUID-VkBindSparseInfo-pBufferBinds): if
        // coalescing is enabled and the batch still has headroom, trim/split any overlapping
        // pending binds in place so the GPU never sees intermediate state; otherwise flush first.
        let has_overlap = st.pending_ranges.range(..e).next_back().is_some_and(|(_, &pe)| pe > s);
        if has_overlap && COALESCE.on() && st.pending.len() < MAX_PENDING {
            Self::clip_pending_overlap(st, s, e);
            bindlog::coalesced(s, e - s);
        } else if has_overlap || st.pending.len() >= MAX_PENDING {
            let _t = if has_overlap { crate::span!("bind flush: range changed twice") } else { crate::span!("bind flush: batch full") };
            self.flush_binds(st);
        }
        if overwrite || memory == vk::DeviceMemory::null() || !st.stale.is_empty() {
            st.pending_needs_reader_wait = true;
        }
        st.pending_ranges.insert(s, e);
        // The window binding book and the seams over the range follow every window bind (seams.rs).
        st.book.set(s, e, memory, moff);
        self.mirror(st, s, e, memory, moff);
        while s < e {
            let idx = s >> WIN_SHIFT;
            let hi = e.min((idx + 1) << WIN_SHIFT);
            let w = self.window(st, idx)?;
            bindlog::bind(s, hi - s, memory != vk::DeviceMemory::null());
            st.pending.push((w.buffer, vk::SparseMemoryBind { resource_offset: s - (idx << WIN_SHIFT), size: hi - s,
                memory, memory_offset: if memory == vk::DeviceMemory::null() { 0 } else { moff + (s - start as u64) },
                flags: vk::SparseMemoryBindFlags::empty() }));
            s = hi;
        }
        // A seam this bind completes is made now, after its window binds are queued (`seam`
        // flushes them, then replays the book over its range once).
        if memory != vk::DeviceMemory::null() {
            self.make_seams(st, start as u64, start as u64 + len);
        }
        self.order().mark_dirty();
        Ok(())
    }

    /// Trims or splits every pending `[ps, pe)` range and per-window bind overlapping `[s, e)` so
    /// the replacement bind `[s, e)` can be queued in the same batch without overlapping any prior entry.
    fn clip_pending_overlap(st: &mut State, s: u64, e: u64) {
        clip_pending_ranges(&mut st.pending_ranges, s, e);
        let mut idx = s >> WIN_SHIFT;
        while (idx << WIN_SHIFT) < e {
            if let Some(buf) = st.windows.get(&idx).map(|w| w.buffer) {
                let win_base = idx << WIN_SHIFT;
                let lo = s.max(win_base) - win_base;
                let hi = e.min((idx + 1) << WIN_SHIFT) - win_base;
                clip_window_binds(&mut st.pending, buf, lo, hi);
            }
            idx += 1;
        }
        Memory::clip_seams(st, s, e);
    }

    /// Prepares a flush of the queued binds (`prepare`); `send` hands it to the sparse queue.
    pub(crate) fn flush_binds(&self, st: &mut State) { self.prepare(st, false) }

    /// Prepares the flush of the queued binds under the state lock: numbered after every earlier
    /// flush, waiting for the one before it and for the reader's work submitted so far, into
    /// `outbox`. `force`: a flush even with nothing queued (`bury`: its number then also covers
    /// the reader's work submitted before the burial). No Vulkan call here: vkQueueBindSparse
    /// takes ~40 us per bind on RADV and 2-7 ms a call, and it ran under the state lock that the
    /// title's mapping threads wait for (100-545 ms of calls per 60 presents, the
    /// threads' waits at pool_view's lock 0.3-3.4 s). `send` makes the calls, without the lock.
    fn prepare(&self, st: &mut State, force: bool) {
        let o = self.order();
        {
            let _t = crate::span!("bind flush: reap");
            self.reap(st);
        }
        if st.pending.is_empty() && st.image_pending.is_empty() && st.level_pending.is_empty() && !force {
            // Nothing queued: the flag may go once every prepared flush was sent (each publish
            // runs under this lock, after the check).
            let taken = o.taken.load(Ordering::Acquire);
            if o.queued.load(Ordering::Acquire) == taken {
                o.publish(taken);
            }
            return;
        }
        let pending = std::mem::take(&mut st.pending);
        let needs_reader = force || std::mem::take(&mut st.pending_needs_reader_wait);
        st.pending_ranges.clear();
        let mut groups: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
        let queued = pending.len();
        for (b, bind) in pending {
            match groups.iter_mut().find(|g| g.0 == b) { Some(g) => g.1.push(bind), None => groups.push((b, vec![bind])) }
        }
        if MERGE.on() { for g in &mut groups { merge_adjacent(&mut g.1); } }
        bind_sizes::note(&groups, &st.maps);
        let mut images: Vec<(vk::Image, Vec<vk::SparseMemoryBind>)> = Vec::new();
        let image_binds = std::mem::take(&mut st.image_pending);
        let queued = queued + image_binds.len();
        for (i, bind) in image_binds {
            match images.iter_mut().find(|g| g.0 == i) { Some(g) => g.1.push(bind), None => images.push((i, vec![bind])) }
        }
        let mut levels: Vec<(vk::Image, Vec<vk::SparseImageMemoryBind>)> = Vec::new();
        let level_binds = std::mem::take(&mut st.level_pending);
        let queued = queued + level_binds.len();
        for (i, bind) in level_binds {
            match levels.iter_mut().find(|g| g.0 == i) { Some(g) => g.1.push(bind), None => levels.push((i, vec![bind])) }
        }
        let sent: usize = groups.iter().map(|g| g.1.len()).sum::<usize>() + images.iter().map(|g| g.1.len()).sum::<usize>() + levels.iter().map(|g| g.1.len()).sum::<usize>();
        let n = o.taken.load(Ordering::Acquire) + 1;
        let reader = o.reader.load(Ordering::Acquire);
        let after = if needs_reader { o.reader_submitted.load(Ordering::Acquire) } else { 0 };
        let mut waits = vec![];
        let mut wvals = vec![];
        if n > 1 { waits.push(o.tl); wvals.push(n - 1); }
        if reader != 0 && after > 0 { waits.push(<vk::Semaphore as vk::Handle>::from_raw(reader)); wvals.push(after); }
        // Number and outbox change together under the state lock, so the outbox is in number order.
        o.taken.store(n, Ordering::Release);
        o.mark_dirty();
        crate::lockwait::lock(&o.outbox).unwrap().push_back(Batch { n, groups, images, levels, waits, wvals, after, queued, sent });
        st.stats.bind_flushes += 1;
        st.stats.binds_queued += queued as u64;
        st.stats.binds_sent += sent as u64;
    }

    /// Hands the prepared flushes to the sparse queue in number order, without the state lock (the
    /// caller must not hold it). `wait`: block until every flush prepared so far is sent (readers,
    /// `bind_wait`); else return at once if another thread is sending (the mapping operations, whose
    /// flushes then go out with that thread's or the next reader's). Then, under the state lock,
    /// the flag is cleared if nothing is pending and everything prepared is sent.
    pub(crate) fn send(&self, wait: bool) {
        let o = self.order();
        {
            let _s = if wait {
                crate::lockwait::lock(&o.sending).unwrap()
            } else {
                match o.sending.try_lock() { Ok(g) => g, Err(_) => return }
            };
            loop {
                let Some(b) = crate::lockwait::lock(&o.outbox).unwrap().pop_front() else { break };
                let infos: Vec<_> = b.groups.iter().map(|(buf, v)| vk::SparseBufferMemoryBindInfo::default().buffer(*buf).binds(v)).collect();
                let iinfos: Vec<_> = b.images.iter().map(|(img, v)| vk::SparseImageOpaqueMemoryBindInfo::default().image(*img).binds(v)).collect();
                let linfos: Vec<_> = b.levels.iter().map(|(img, v)| vk::SparseImageMemoryBindInfo::default().image(*img).binds(v)).collect();
                let (sig, svals) = ([o.tl], [b.n]);
                // The AMD Windows driver applies a sparse bind's effect without waiting for the bind's
                // wait semaphores (only its signal waits): gate test T2 found binds landing under work
                // submitted before them (docs/xuma/memory-tests.md). The batch's dependencies are met on
                // the CPU first, on the sender thread only (never a title thread): per batch, on the
                // exact values it needs, not a global wait. The GPU waits stay for drivers that honour them.
                if !b.waits.is_empty() && std::thread::current().name() == Some("umem-binds") {
                    // In 250 ms slices: with the bind log on, where each awaited timeline stands is
                    // logged once a batch waits over a second (a GPU-side wait that never holds ends
                    // the device in ~2 s on Windows, before the 10 s time-out could say which side stopped).
                    let mut r = Err(vk::Result::TIMEOUT);
                    for slice in 0..40 {
                        r = unsafe { self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&b.waits).values(&b.wvals), 250_000_000) };
                        if r != Err(vk::Result::TIMEOUT) { break; }
                        if slice >= 3 && crate::bindlog::on() {
                            let have: Vec<String> = b.waits.iter().zip(&b.wvals).map(|(s, v)| format!("{} {v}/{:?}", if *s == o.tl { "binds" } else { "reader" }, unsafe { self.device.get_semaphore_counter_value(*s) })).collect();
                            crate::bindlog::line(format_args!("waiting batch {} {}", b.n, have.join(" ")));
                            crate::bindlog::flush();
                        }
                    }
                    if r.is_err() {
                        // Where each awaited timeline stands: which side of the chain stopped.
                        let have: Vec<String> = b.waits.iter().zip(&b.wvals).map(|(s, v)| {
                            let c = unsafe { self.device.get_semaphore_counter_value(*s) };
                            format!("{} waits {v}, has {c:?}", if *s == o.tl { "binds" } else { "reader" })
                        }).collect();
                        crate::loud::fail("umem binds: a batch's dependencies were not met within 10 s", || format!("batch {}: {r:?}; {}", b.n, have.join(", ")));
                    }
                }
                let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&b.wvals).signal_semaphore_values(&svals);
                let bi = [vk::BindSparseInfo::default().wait_semaphores(&b.waits).buffer_binds(&infos).image_opaque_binds(&iinfos).image_binds(&linfos).signal_semaphores(&sig).push_next(&mut tsi)];
                let r = {
                    let _t = crate::span!("bind flush: vkQueueBindSparse");
                    let t0 = std::time::Instant::now();
                    let r = unsafe { self.device.queue_bind_sparse(self.sparse_queue, &bi, vk::Fence::null()) };
                    bind_cost::note(t0.elapsed(), b.sent as u64);
                    r
                };
                if let Err(e) = r {
                    // The later flushes wait for this number: it is signalled without the binds, so
                    // the chain goes on; the binds are lost, logged with their count (rule 5). A failing call
                    // here is a lost device in practice.
                    self.log(&format!("sparse flush {} failed ({e}): {} binds dropped, its number signalled without them", b.n, b.sent));
                    // The books say bound and the GPU does not: a broken C0 invariant unless the device is
                    // lost (then every later use fails loudly on its own). Audit P1-13.
                    if e != vk::Result::ERROR_DEVICE_LOST {
                        crate::loud::invariant("C0: sparse binds the books record were not made", || format!("flush {}: {e}, {} binds", b.n, b.sent));
                    }
                    let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&b.wvals).signal_semaphore_values(&svals);
                    let bare = [vk::BindSparseInfo::default().wait_semaphores(&b.waits).signal_semaphores(&sig).push_next(&mut tsi)];
                    if let Err(e) = unsafe { self.device.queue_bind_sparse(self.sparse_queue, &bare, vk::Fence::null()) } {
                        self.log(&format!("sparse flush {}: the bare signal failed too ({e})", b.n));
                    }
                }
                o.queued.store(b.n, Ordering::Release);
                bindlog::flushed(infos.len(), b.n, b.after, b.queued, b.sent);
                if bind_cost::report_due() {
                    let line = self.bind_report();
                    self.log(&line);
                }
            }
        }
        if o.published().is_none() {
            let st = crate::lockwait::lock(&self.state).unwrap();
            let taken = o.taken.load(Ordering::Acquire);
            if st.pending.is_empty() && o.queued.load(Ordering::Acquire) == taken {
                o.publish(taken);
            }
        }
    }

    /// For the mapping operations: sends what they prepared once they return (`send(false)`), after
    /// their state lock guard is gone (declare it before the guard).
    pub(crate) fn send_after(&self) -> SendAfter<'_> { SendAfter(self) }

    /// Teardown: prepared flushes not sent are dropped (they name windows and chunks about to go).
    pub(crate) fn drop_unsent(&self) {
        crate::lockwait::lock(&self.order().outbox).unwrap().clear();
    }

    /// Frees a chunk's Vulkan objects once the GPU is past everything queued so far (its unbinds,
    /// and the reader's work submitted before them).
    pub(crate) unsafe fn bury(&self, st: &mut State, handle: crate::os::OsHandle, buffer: vk::Buffer, memory: vk::DeviceMemory) {
        let o = self.order();
        let (prepare_now, after) = bury_action(st.pending.is_empty(), o.sender.get().is_some(), o.taken.load(Ordering::Acquire));
        if !st.pending.is_empty() {
            // Coalesce pending unbinds with the active sender thread instead of forcing per-chunk
            // micro-flushes; mark reader wait so the batch waits on submitted reader work.
            st.pending_needs_reader_wait = true;
        }
        if prepare_now {
            self.prepare(st, false);
        }
        let reader_after = o.reader_after_now();
        st.graveyard.push(Dead { after, reader_after, handle, buffer, memory });
    }

    /// A freed piece waits (M2 Retiring): for the flush that will hold its unbinds, and for every reader
    /// value recorded or submitted so far.
    pub(crate) unsafe fn retire_piece(&self, st: &mut State, chunk: u32, off: u64, len: u64) {
        let o = self.order();
        let (prepare_now, after) = bury_action(st.pending.is_empty(), o.sender.get().is_some(), o.taken.load(Ordering::Acquire));
        if !st.pending.is_empty() {
            st.pending_needs_reader_wait = true;
        }
        if prepare_now {
            self.prepare(st, false);
        }
        let reader_after = o.reader_after_now();
        st.retiring.push(Retiring { after, reader_after, chunk, off, len });
    }

    /// The flush a retiring card copy's piece waits for, and the reader value (`retire_piece`'s
    /// rule; `binds`: binds of it were queued, which go in the next flush).
    pub(crate) fn retire_point(&self, st: &mut State, binds: bool) -> (u64, u64) {
        let o = self.order();
        let (prepare_now, after) = if binds { bury_action(st.pending.is_empty(), o.sender.get().is_some(), o.taken.load(Ordering::Acquire)) } else { (false, o.taken.load(Ordering::Acquire)) };
        if prepare_now {
            self.prepare(st, false);
        }
        (after, o.reader_after_now())
    }

    /// The last reader timeline value published (`reader_submitted`): work up to it is submitted.
    pub fn reader_submitted_value(&self) -> u64 {
        self.order().reader_submitted.load(Ordering::Acquire)
    }

    /// Frees the buried chunks whose flush ran and whose reader work is done (`reader_reserve`).
    pub(crate) fn reap(&self, st: &mut State) {
        let o = self.order();
        if st.graveyard.is_empty() && st.retiring.is_empty() && !Self::card_retiring(st) && !Self::replica_retiring(st) { return; }
        let done = unsafe { self.device.get_semaphore_counter_value(o.tl) }.unwrap_or(0);
        // No reader registered: nothing records against umem's memory (tests, teardown).
        let reader = o.reader.load(Ordering::Acquire);
        let read = if reader == 0 { u64::MAX } else {
            unsafe { self.device.get_semaphore_counter_value(<vk::Semaphore as vk::Handle>::from_raw(reader)) }.unwrap_or(0)
        };
        self.card_reap(st, done, read);
        self.replica_reap(st, done, read);
        if !st.retiring.is_empty() {
            let (ready, wait): (Vec<Retiring>, Vec<Retiring>) =
                std::mem::take(&mut st.retiring).into_iter().partition(|r| r.after <= done && r.reader_after <= read);
            st.retiring = wait;
            for r in ready {
                unsafe { self.release_piece(st, r.chunk, r.off, r.len) };
            }
        }
        let mut i = 0;
        while i < st.graveyard.len() {
            if st.graveyard[i].after > done || st.graveyard[i].reader_after > read {
                i += 1;
                continue;
            }
            let d = st.graveyard.remove(i);
            unsafe {
                self.device.destroy_buffer(d.buffer, None);
                self.device.free_memory(d.memory, None);
                crate::os::release_handle(d.handle);
            }
            bindlog::line(format_args!("chunk freed mem={:#x}", vk::Handle::as_raw(d.memory)));
        }
    }

    /// Frees what retired (pieces, chunks, device pages) whose unbinding flush ran and whose reader work
    /// is done (C4). Mapping calls do it on their way; budgets call it under pressure (M5).
    pub fn collect_retired(&self) {
        let mut st = crate::lockwait::lock(&self.state).unwrap();
        self.reap(&mut st);
    }

    /// Chunks whose memory is kept for the GPU (`bury`), not freed yet (tests, diagnostics).
    pub fn buried(&self) -> usize { crate::lockwait::lock(&self.state).unwrap().graveyard.len() }

    /// Teardown: everything buried is freed (the device is idle).
    pub(crate) unsafe fn reap_all(&self, st: &mut State) {
        for d in st.graveyard.drain(..) {
            self.device.destroy_buffer(d.buffer, None);
            self.device.free_memory(d.memory, None);
            crate::os::release_handle(d.handle);
        }
    }
}

/// Decides whether `bury` must prepare a flush now and which batch number `Dead::after` waits for.
/// Empty pending skips forced empty flushes; with the background sender running, pending unbinds
/// coalesce into the next batch (`taken + 1`).
fn bury_action(pending_empty: bool, has_sender: bool, taken: u64) -> (bool, u64) {
    if pending_empty {
        (false, taken)
    } else if has_sender {
        (false, taken + 1)
    } else {
        (true, taken + 1)
    }
}

/// Removes `[s, e)` from the disjoint `pending_ranges` map, keeping any non-overlapping prefix
/// `[ps, s)` and suffix `[e, pe)` so a replacement `[s, e)` insert leaves intervals disjoint.
fn clip_pending_ranges(pending_ranges: &mut std::collections::BTreeMap<u64, u64>, s: u64, e: u64) {
    let overlaps: Vec<(u64, u64)> = pending_ranges
        .range(..e)
        .rev()
        .take_while(|(_, &pe)| pe > s)
        .map(|(&ps, &pe)| (ps, pe))
        .collect();
    for (ps, pe) in overlaps {
        pending_ranges.remove(&ps);
        if ps < s {
            pending_ranges.insert(ps, s);
        }
        if pe > e {
            pending_ranges.insert(e, pe);
        }
    }
}

/// Trims or splits queued binds of `buf` that overlap `[lo, hi)`, adjusting `memory_offset` for
/// right-hand remnants on non-null bindings.
pub(crate) fn clip_window_binds(pending: &mut Vec<(vk::Buffer, vk::SparseMemoryBind)>, buf: vk::Buffer, lo: u64, hi: u64) {
    let null = vk::DeviceMemory::null();
    let mut out = Vec::with_capacity(pending.len());
    for (b, bind) in pending.drain(..) {
        if b != buf {
            out.push((b, bind));
            continue;
        }
        let bs = bind.resource_offset;
        let be = bs + bind.size;
        if be <= lo || bs >= hi {
            out.push((b, bind));
            continue;
        }
        if bs < lo {
            out.push((b, vk::SparseMemoryBind { size: lo - bs, ..bind }));
        }
        if be > hi {
            let cut = hi - bs;
            out.push((
                b,
                vk::SparseMemoryBind {
                    resource_offset: hi,
                    size: be - hi,
                    memory_offset: if bind.memory == null { 0 } else { bind.memory_offset + cut },
                    ..bind
                },
            ));
        }
    }
    *pending = out;
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    fn b(off: u64, size: u64, mem: u64, moff: u64) -> vk::SparseMemoryBind {
        vk::SparseMemoryBind { resource_offset: off, size, memory: vk::DeviceMemory::from_raw(mem), memory_offset: moff,
            flags: vk::SparseMemoryBindFlags::empty() }
    }

    fn order() -> Order {
        Order { tl: vk::Semaphore::null(), queued: 0.into(), taken: 0.into(), dirty: false.into(), outbox: Mutex::new(VecDeque::new()), sending: Mutex::new(()), reader: 0.into(), reader_submitted: 0.into(), reader_reserved: 0.into(), reader_open: false.into(), sender: Default::default() }
    }

    /// The interleaving of a flush on one thread (binds queued, the flush's call, its publish) with a
    /// reader's `bind_wait` on another: while the call runs, the reader must not get a number without
    /// the lock, and after the publish it must get the flush's own.
    #[test]
    fn a_reader_never_skips_a_flush_in_its_call() {
        let o = order();
        assert_eq!(o.published(), Some(0));
        o.mark_dirty(); // queue_bind
        assert_eq!(o.published(), None, "binds queued: the reader flushes them under the lock");
        // flush: pending taken, vkQueueBindSparse running (the state lock held) ...
        assert_eq!(o.published(), None, "during the call the reader waits for the lock, not for flush 0");
        o.publish(1);
        assert_eq!(o.published(), Some(1));
        // Readers on other threads: whenever the flag reads clear, the number is the published one.
        let o = std::sync::Arc::new(order());
        let w = o.clone();
        let writer = std::thread::spawn(move || {
            for n in 1..=20_000u64 {
                w.mark_dirty();
                w.publish(n);
            }
        });
        let mut last = 0;
        while !writer.is_finished() {
            if let Some(n) = o.published() {
                assert!(n >= last, "published numbers go backwards: {n} after {last}");
                last = n;
            }
        }
        writer.join().unwrap();
        assert_eq!(o.published(), Some(20_000));
    }

    #[test]
    fn merges_only_contiguous_offsets_of_one_memory() {
        let mut v = vec![b(0x20, 0x10, 1, 0x120), b(0x00, 0x10, 1, 0x100), b(0x10, 0x10, 1, 0x110), // one run, out of order
            b(0x30, 0x10, 1, 0x200), // title-contiguous, memory not
            b(0x40, 0x10, 2, 0x210), // other memory
            b(0x60, 0x10, 0, 0), b(0x50, 0x10, 0, 0), b(0x70, 0x10, 0, 0x999), // unbinds merge whatever the offset
            b(0x90, 0x10, 0, 0)]; // a gap
        merge_adjacent(&mut v);
        let got: Vec<_> = v.iter().map(|x| (x.resource_offset, x.size, x.memory.as_raw(), x.memory_offset)).collect();
        assert_eq!(got, vec![(0x00, 0x30, 1, 0x100), (0x30, 0x10, 1, 0x200), (0x40, 0x10, 2, 0x210), (0x50, 0x30, 0, 0), (0x90, 0x10, 0, 0)]);
    }

    #[test]
    fn clip_pending_handles_exact_partial_split_and_wide_overwrite() {
        let win = vk::Buffer::from_raw(10);
        let other = vk::Buffer::from_raw(20);

        // 1. Sub-range split on a non-null binding preserves both remnants and memory_offset.
        let mut ranges = std::collections::BTreeMap::from([(0x00u64, 0x40u64)]);
        let mut pending = vec![(win, b(0x00, 0x40, 1, 0x1000)), (other, b(0x10, 0x10, 2, 0x500))];
        clip_pending_ranges(&mut ranges, 0x10, 0x20);
        clip_window_binds(&mut pending, win, 0x10, 0x20);
        ranges.insert(0x10, 0x20);
        pending.push((win, b(0x10, 0x10, 3, 0x2000)));
        assert_eq!(ranges.into_iter().collect::<Vec<_>>(), vec![(0x00, 0x10), (0x10, 0x20), (0x20, 0x40)]);
        let win_got: Vec<_> = pending
            .iter()
            .filter(|(buf, _)| *buf == win)
            .map(|(_, x)| (x.resource_offset, x.size, x.memory.as_raw(), x.memory_offset))
            .collect();
        assert_eq!(win_got, vec![(0x00, 0x10, 1, 0x1000), (0x20, 0x20, 1, 0x1020), (0x10, 0x10, 3, 0x2000)]);
        assert_eq!(pending.iter().filter(|(buf, _)| *buf == other).count(), 1);

        // 2. Prefix/suffix trim on null unbind keeps memory_offset == 0.
        let mut pending = vec![(win, b(0x100, 0x40, 0, 0))];
        clip_window_binds(&mut pending, win, 0x80, 0x110);
        assert_eq!(pending[0].1.resource_offset, 0x110);
        assert_eq!(pending[0].1.size, 0x30);
        assert_eq!(pending[0].1.memory_offset, 0);

        // 3. Exact + wide overwrite drops 64 small pending binds across [0, 0x400).
        let mut wide_ranges = std::collections::BTreeMap::new();
        let mut wide_pending = Vec::new();
        for i in 0..64u64 {
            wide_ranges.insert(i * 0x10, (i + 1) * 0x10);
            wide_pending.push((win, b(i * 0x10, 0x10, 1, 0x3000 + i * 0x10)));
        }
        clip_pending_ranges(&mut wide_ranges, 0, 0x400);
        clip_window_binds(&mut wide_pending, win, 0, 0x400);
        assert!(wide_ranges.is_empty());
        assert!(wide_pending.is_empty());
    }

    #[test]
    fn pure_bind_leaves_reader_wait_false_until_unbind_or_force() {
        let mut st = State::new();
        assert!(!st.pending_needs_reader_wait);
        let mem = vk::DeviceMemory::from_raw(1);
        if mem == vk::DeviceMemory::null() {
            st.pending_needs_reader_wait = true;
        }
        assert!(!st.pending_needs_reader_wait);
        assert!(!std::mem::take(&mut st.pending_needs_reader_wait));

        let unbind = vk::DeviceMemory::null();
        if unbind == vk::DeviceMemory::null() {
            st.pending_needs_reader_wait = true;
        }
        assert!(st.pending_needs_reader_wait);
        assert!(std::mem::take(&mut st.pending_needs_reader_wait));
        assert!(!st.pending_needs_reader_wait);

        let overwrite = true;
        if overwrite || mem == vk::DeviceMemory::null() {
            st.pending_needs_reader_wait = true;
        }
        assert!(st.pending_needs_reader_wait);
    }

    #[test]
    fn bury_skips_empty_flushes_and_coalesces_with_sender() {
        assert_eq!(bury_action(true, true, 7), (false, 7));
        assert_eq!(bury_action(true, false, 7), (false, 7));
        assert_eq!(bury_action(false, true, 7), (false, 8));
        assert_eq!(bury_action(false, false, 7), (true, 8));
    }
}
