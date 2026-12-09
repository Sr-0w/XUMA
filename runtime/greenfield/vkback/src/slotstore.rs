//! Descriptor slots that take effect at a queue position (contract C4, audit P1-10).
//!
//! Until 2026-12-06 the live renderer wrote descriptors, samplers and stride-table entries with the
//! CPU straight into the buffers the GPU reads (host-visible VRAM): a write was seen at once by
//! every submission still running, whatever it was recorded with. Two mechanisms stood guard
//! against the worst of it and are gone with it: `hold_new` (a slot coming to show an image made
//! while earlier batches ran was null until the GPU had passed them, and written again by a retry)
//! and the fresh-block rule of the image arena (memory of a new block was handed out only once the
//! GPU had passed a submission made after its allocation: a wait on the renderer).
//!
//! Now the CPU side writes a **store**: host copies of the three buffers (resource descriptors,
//! samplers, the stride table) with one dirty bit per 32-byte block. Each submission begins with
//! its **slot update**: the blocks changed since the submission before, copied from the store into
//! staging memory and written into the device's buffers by one compute dispatch
//! (shaders/slotupdate.comp) at the head of the submission. So:
//! * a batch in flight reads every slot as it was when the batch was submitted;
//! * the next submission reads the new descriptor, with no null in between;
//! * a slot is never rewritten under work that may read it: the device's buffers change only at
//!   queue positions, between a barrier against everything before and one against everything after;
//! * an image a slot stops showing is still retired by the timeline (`retire_image`, serial + 1):
//!   the update that takes it out of the slot is at the head of that submission.
//!
//! Why this shape (measured, docs/xuma/step4-slots-budget.md): the title sends 48-59 thousand slots
//! holding a view and about 20 thousand nulled per frame, and 3 to 17 submissions are in flight at
//! a time. A version of the heap per submission is 384 MiB each; a last-reader serial per slot
//! cannot spare any write, because material textures are read by a heap index computed in the
//! shader (every live slot may be read by every batch in flight). The store costs the buffers' size
//! in host memory once and 36 bytes of staging per changed block.
//!
//! Threads. Writers are the renderer and the descriptor helper's threads (`descjob`), never at the
//! same time as a gather: a gather runs on the helper after the round's jobs, or on the renderer
//! when the helper is idle (`VulkanBackend::aside_send`). The update's command buffer is recorded
//! by the thread that submits (the submission thread, or the renderer without one), from a command
//! pool of the store's own.

// Wired into the slot update by pass B v2 step 3 (docs/xuma/pass-b.md); tested on the card now.
#[cfg_attr(not(test), allow(dead_code))]
pub mod bufdesc;

use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

/// Bytes of a block, the unit a slot update carries.
pub(crate) const BLOCK: u64 = 32;
/// Words of a record in staging: the destination and the block.
const RECORD_WORDS: usize = 9;
const RECORD: u64 = RECORD_WORDS as u64 * 4;
/// Bytes of a staging chunk (116,508 records).
const CHUNK: u64 = 4 << 20;

// The stride table's third part (the top-level table's keys, hwrt.rs `hwrt_publish_tops`) is written
// by the GPU in command order, not through the store: it shares no block with the entries the
// store carries (strides and view addresses), so no update writes the store's copy over it.
const _: () = assert!(boxon_vkshader::emit::TLAS_KEYS as u64 % BLOCK == 0 && boxon_vkshader::emit::VIEW_ADDRESSES as u64 % BLOCK == 0);

/// A piece of a slot update in staging: `count` records at device address `addr`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Update {
    addr: u64,
    count: u32,
}

/// A host copy of one of the device's buffers, zeroed at the start (pages never written stay
/// untouched: the null descriptor of AMD's driver is zeros).
struct Shadow {
    ptr: *mut u8,
    len: usize,
}

impl Shadow {
    fn new(len: u64) -> Result<Shadow, String> {
        let len = len as usize;
        let layout = std::alloc::Layout::from_size_align(len.max(BLOCK as usize), 64).map_err(|e| e.to_string())?;
        // SAFETY: a non-zero size.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(format!("no host memory for a descriptor store of {len} bytes"));
        }
        Ok(Shadow { ptr, len })
    }
}

impl Drop for Shadow {
    fn drop(&mut self) {
        let layout = std::alloc::Layout::from_size_align(self.len.max(BLOCK as usize), 64).expect("the layout it was made with");
        // SAFETY: allocated in `new` with this layout.
        unsafe { std::alloc::dealloc(self.ptr, layout) };
    }
}

/// One dirty bit per block, with a summary bit per word of them.
struct Bits {
    words: Box<[AtomicU64]>,
    top: Box<[AtomicU64]>,
}

impl Bits {
    fn new(blocks: u64) -> Bits {
        let words = blocks.div_ceil(64) as usize;
        Bits { words: (0..words).map(|_| AtomicU64::new(0)).collect(), top: (0..words.div_ceil(64)).map(|_| AtomicU64::new(0)).collect() }
    }

    #[inline]
    fn set(&self, block: u64) {
        let (wi, m) = ((block >> 6) as usize, 1u64 << (block & 63));
        let w = &self.words[wi];
        if w.load(Relaxed) & m != 0 {
            return;
        }
        if w.fetch_or(m, Relaxed) == 0 {
            self.top[wi >> 6].fetch_or(1u64 << (wi & 63), Relaxed);
        }
    }

    /// Takes the dirty bits: (word index, bits) of every word that had some, in block order.
    fn take(&self, out: &mut Vec<(u32, u64)>) {
        for (ti, t) in self.top.iter().enumerate() {
            if t.load(Relaxed) == 0 {
                continue;
            }
            let mut tb = t.swap(0, Relaxed);
            while tb != 0 {
                let wi = ti * 64 + tb.trailing_zeros() as usize;
                tb &= tb - 1;
                let bits = self.words[wi].swap(0, Relaxed);
                if bits != 0 {
                    out.push((wi as u32, bits));
                }
            }
        }
    }
}

/// A staging chunk: host-visible memory the update's dispatch reads.
struct Chunk {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    addr: u64,
    /// Bytes handed out.
    head: u64,
    /// The serial of the last submission that reads a piece of it.
    last: u64,
}

struct Stage {
    chunks: Vec<Chunk>,
    /// The chunk pieces are taken from.
    cur: usize,
    /// The timeline value reached (`Store::retire`).
    done: u64,
    /// The memory type of the chunks (host-visible, coherent).
    ty: u32,
}

struct Cbs {
    pool: vk::CommandPool,
    free: Vec<vk::CommandBuffer>,
    /// Recorded for the submission of this serial.
    used: Vec<(u64, vk::CommandBuffer)>,
}

/// Counters of the store since the start (the stats line, `Store::report`).
#[derive(Default)]
struct Stats {
    updates: AtomicU64,
    pieces: AtomicU64,
    blocks: AtomicU64,
    largest: AtomicU64,
    /// Nanoseconds spent gathering (on the helper or the renderer).
    gather_ns: AtomicU64,
    /// Bytes of the store that were not zeros at the load (the rest was never touched then).
    loaded: AtomicU64,
    /// C9 evidence (audit P1-C, `XUMA_C9_EVIDENCE=1`): writes of bytes already written with other
    /// bytes since the last gather (the same slot rewritten within one submission).
    rewritten: AtomicU64,
    /// Of them, both writes made for the same Execute of the title (the rest: Executes merged into
    /// one submission).
    rewritten_same_exec: AtomicU64,
}

pub(crate) struct Store {
    dev: ash::Device,
    /// 0 resource descriptors, 1 samplers, 2 the stride table.
    shadow: [Shadow; 3],
    bits: [Bits; 3],
    /// The device addresses of the three buffers.
    gpu: [u64; 3],
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    stage: Mutex<Stage>,
    cbs: Mutex<Cbs>,
    stats: Stats,
    /// The bytes written since the last gather, by (buffer, offset): a hash of them
    /// (`XUMA_C9_EVIDENCE=1` only; cleared by `gather`).
    written: Option<Mutex<std::collections::HashMap<(u8, u64), (u64, u64)>>>,
    /// The title's Execute being handled (its event number), set by the renderer (`set_exec`).
    exec: AtomicU64,
}

// SAFETY: the shadows are plain memory written at disjoint bytes by the writers (each slot's jobs
// stay on one helper thread, `descjob::slot_key`) and read by a gather that runs when no writer
// does (the module's text); the staging chunks and the command pool are behind their mutexes.
unsafe impl Send for Store {}
unsafe impl Sync for Store {}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    umem::lockwait::lock(m).unwrap_or_else(|e| e.into_inner())
}

impl Store {
    /// A store for the three buffers `bufs` (their sizes whole blocks), empty: `load` gives it
    /// what the device's buffers hold.
    pub(crate) fn new(d: &crate::dev::Dev, bufs: [&crate::dev::Buf; 3]) -> Result<Store, String> {
        if let Some(b) = bufs.iter().find(|b| b.size % BLOCK != 0 || b.size / BLOCK >= 1 << 30) {
            return Err(format!("a descriptor buffer of {} bytes is not a whole number of {BLOCK}-byte blocks below 2^30", b.size));
        }
        let shadow = [Shadow::new(bufs[0].size)?, Shadow::new(bufs[1].size)?, Shadow::new(bufs[2].size)?];
        let bits = [Bits::new(bufs[0].size / BLOCK), Bits::new(bufs[1].size / BLOCK), Bits::new(bufs[2].size / BLOCK)];
        let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/slotupdate.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let e = |x: vk::Result| format!("vulkan: {x}");
        // SAFETY: plain object creation on the live device; the create infos outlive the calls.
        unsafe {
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(36)];
            let layout = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(e)?;
            let m = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(e)?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(layout);
            let made = d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, x)| e(x));
            d.dev.destroy_shader_module(m, None);
            let pipeline = match made {
                Ok(p) => p[0],
                Err(x) => {
                    d.dev.destroy_pipeline_layout(layout, None);
                    return Err(x);
                }
            };
            let undo = |x: String| {
                d.dev.destroy_pipeline(pipeline, None);
                d.dev.destroy_pipeline_layout(layout, None);
                x
            };
            let pool = d.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(d.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|x| undo(e(x)))?;
            // The chunks' memory type, from a probe buffer's requirements.
            let probe = d.dev.create_buffer(&chunk_info(), None).map_err(|x| undo(e(x)))?;
            let bits_ok = d.dev.get_buffer_memory_requirements(probe).memory_type_bits;
            d.dev.destroy_buffer(probe, None);
            let Some(ty) = d.find_mem(bits_ok, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT) else {
                d.dev.destroy_command_pool(pool, None);
                return Err(undo("no host-visible memory type for the slot updates' staging".into()));
            };
            // The first chunk now: not inside the first submission's gather.
            let Some(first) = Chunk::new(&d.dev, ty) else {
                d.dev.destroy_command_pool(pool, None);
                return Err(undo("no memory for the slot updates' staging".into()));
            };
            Ok(Store {
                dev: d.dev.clone(),
                shadow,
                bits,
                gpu: [bufs[0].addr, bufs[1].addr, bufs[2].addr],
                pipeline,
                layout,
                stage: Mutex::new(Stage { chunks: vec![first], cur: 0, done: 0, ty }),
                cbs: Mutex::new(Cbs { pool, free: vec![], used: vec![] }),
                stats: Stats::default(),
                written: crate::c9ev::on().then(|| Mutex::new(std::collections::HashMap::new())),
                exec: AtomicU64::new(0),
            })
        }
    }

    /// The store's copy of buffer `sel` becomes `bytes` at `off` without a dirty bit: what the
    /// device's buffer already holds (`use_direct_descriptors`). Pages of zeros are left untouched.
    pub(crate) fn load(&self, sel: u8, off: u64, bytes: &[u8]) {
        let s = &self.shadow[sel as usize];
        assert!(off as usize + bytes.len() <= s.len, "store load past buffer {sel}");
        for (i, page) in bytes.chunks(4096).enumerate() {
            if page.iter().any(|b| *b != 0) {
                self.stats.loaded.fetch_add(page.len() as u64, Relaxed);
                // SAFETY: inside the shadow (asserted); nothing else reads or writes it yet.
                unsafe { std::ptr::copy_nonoverlapping(page.as_ptr(), s.ptr.add(off as usize + i * 4096), page.len()) };
            }
        }
    }

    /// `bytes` at `off` of buffer `sel`: into the store, its blocks dirty. They reach the device's
    /// buffer with the next submission's slot update.
    #[inline]
    pub(crate) fn write(&self, sel: u8, off: u64, bytes: &[u8]) {
        let s = &self.shadow[sel as usize];
        let end = off as usize + bytes.len();
        if end > s.len || bytes.is_empty() {
            if end > s.len {
                crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::StoreWritePast, 1);
                umem::loud::invariant("descriptor write past its buffer (not written)", || format!("vkback: buffer {sel} +{off:#x} len {} of {:#x}", bytes.len(), s.len));
            }
            return;
        }
        if let Some(w) = &self.written {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            bytes.hash(&mut h);
            let h = h.finish();
            let exec = self.exec.load(Relaxed);
            if let Some((old, old_exec)) = lock(w).insert((sel, off), (h, exec)).filter(|&(old, _)| old != h) {
                let _ = old;
                if old_exec == exec {
                    self.stats.rewritten_same_exec.fetch_add(1, Relaxed);
                }
                let n = self.stats.rewritten.fetch_add(1, Relaxed);
                if n < 24 {
                    // The bytes the store holds (the first write) against the new ones.
                    // SAFETY: inside the shadow (checked above).
                    let before = unsafe { std::slice::from_raw_parts(s.ptr.add(off as usize), bytes.len()) };
                    let hex = |b: &[u8]| b.iter().take(32).map(|x| format!("{x:02x}")).collect::<String>();
                    // Who writes it (the first 24 only): the renderer's frames, its own crates only.
                    let bt = std::backtrace::Backtrace::force_capture().to_string();
                    let frames: Vec<&str> = bt.lines().map(str::trim).filter(|l| l.contains("vkback::") && !l.contains("slotstore::") && !l.contains("backtrace")).take(8).collect();
                    eprintln!("C9 evidence: slot rewritten within one submission: buffer {sel} +{off:#x} len {}: {} -> {} (Executes {old_exec} -> {exec}); by {}", bytes.len(), hex(before), hex(bytes), frames.join(" < "));
                }
            }
        }
        // SAFETY: inside the shadow; writers write disjoint bytes and no gather runs (the module's text).
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), s.ptr.add(off as usize), bytes.len()) };
        let bits = &self.bits[sel as usize];
        let (first, last) = (off / BLOCK, (end as u64 - 1) / BLOCK);
        bits.set(first);
        if last != first {
            for b in first + 1..=last {
                bits.set(b);
            }
        }
    }

    /// Word `index` (4 bytes) of buffer `sel` as the store holds it.
    pub(crate) fn word(&self, sel: u8, index: u64) -> u32 {
        let s = &self.shadow[sel as usize];
        if (index as usize + 1) * 4 > s.len {
            return 0;
        }
        // SAFETY: inside the shadow.
        unsafe { std::ptr::read_volatile(s.ptr.add(index as usize * 4).cast::<u32>()) }
    }

    /// The slot update of the submission with serial `serial`: every block changed since the last
    /// gather goes to staging (clean afterwards). The pieces, in the order to apply them (they
    /// name disjoint blocks). Empty: nothing changed.
    pub(crate) fn gather(&self, serial: u64) -> Vec<Update> {
        let t0 = std::time::Instant::now();
        if let Some(w) = &self.written {
            lock(w).clear();
        }
        let mut dirty: [Vec<(u32, u64)>; 3] = Default::default();
        let mut total = 0u64;
        for (sel, d) in dirty.iter_mut().enumerate() {
            self.bits[sel].take(d);
            total += d.iter().map(|&(_, b)| u64::from(b.count_ones())).sum::<u64>();
        }
        if total == 0 {
            return vec![];
        }
        // The staging pieces first (all of them, or the blocks stay dirty), then the records.
        let mut pieces: Vec<(*mut u32, u64, u32)> = Vec::with_capacity(1);
        {
            let mut stage = lock(&self.stage);
            let mut left = total;
            while left > 0 {
                let Some((ptr, addr, count)) = stage.take(&self.dev, left, serial) else {
                    // No staging memory: every block stays dirty for the next update, said aloud.
                    drop(stage);
                    crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::StoreNoStaging, 1);
                    umem::loud::invariant("slot update: no staging memory (blocks left for the next submission)", || format!("vkback: {total} blocks, serial {serial}"));
                    for (sel, d) in dirty.iter().enumerate() {
                        for &(wi, mut bits) in d {
                            while bits != 0 {
                                self.bits[sel].set(u64::from(wi) * 64 + u64::from(bits.trailing_zeros()));
                                bits &= bits - 1;
                            }
                        }
                    }
                    return vec![];
                };
                pieces.push((ptr.cast(), addr, count));
                left -= u64::from(count);
            }
        }
        let mut next = pieces.iter();
        let (mut at, mut room) = (std::ptr::null_mut::<u32>(), 0u32);
        for (sel, d) in dirty.iter().enumerate() {
            let s = &self.shadow[sel];
            for &(wi, mut bits) in d {
                while bits != 0 {
                    let block = u64::from(wi) * 64 + u64::from(bits.trailing_zeros());
                    bits &= bits - 1;
                    if room == 0 {
                        let &(ptr, _, count) = next.next().expect("pieces for every dirty block");
                        (at, room) = (ptr, count);
                    }
                    // SAFETY: `at` has room for one record (`Stage::take`); the block is inside the
                    // shadow (bits exist only for blocks of the buffer); staging pieces are not
                    // read by the GPU before this submission.
                    unsafe {
                        at.write_unaligned((sel as u32) << 30 | block as u32);
                        std::ptr::copy_nonoverlapping(s.ptr.add((block * BLOCK) as usize), at.add(1).cast::<u8>(), BLOCK as usize);
                        at = at.add(RECORD_WORDS);
                    }
                    room -= 1;
                }
            }
        }
        let out: Vec<Update> = pieces.iter().map(|&(_, addr, count)| Update { addr, count }).collect();
        self.note_gather(&out, total, t0);
        out
    }

    fn note_gather(&self, out: &[Update], blocks: u64, t0: std::time::Instant) {
        self.stats.updates.fetch_add(1, Relaxed);
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::StoreUpdates, 1);
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::StoreBlocks, blocks);
        self.stats.pieces.fetch_add(out.len() as u64, Relaxed);
        self.stats.blocks.fetch_add(blocks, Relaxed);
        self.stats.largest.fetch_max(blocks, Relaxed);
        self.stats.gather_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
    }

    /// A command buffer that applies `updates`, to be the first of the submission with serial
    /// `serial`. None (said aloud): it could not be made.
    pub(crate) fn record(&self, updates: &[Update], serial: u64) -> Option<vk::CommandBuffer> {
        if updates.is_empty() {
            return None;
        }
        let mut cbs = lock(&self.cbs);
        // SAFETY: the pool and its command buffers are used under the lock only; the buffers the
        // dispatch names live as long as the store.
        unsafe {
            let cb = match cbs.free.pop() {
                Some(cb) => cb,
                None => match self.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cbs.pool).command_buffer_count(1)) {
                    Ok(v) => v[0],
                    Err(e) => {
                        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::StoreLost, 1);
                        umem::loud::invariant("slot update: no command buffer (the update is lost)", || format!("vkback: {e}, serial {serial}"));
                        return None;
                    }
                },
            };
            if let Err(e) = self.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) {
                crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::StoreLost, 1);
                umem::loud::invariant("slot update: no command buffer (the update is lost)", || format!("vkback: begin {e}, serial {serial}"));
                cbs.free.push(cb);
                return None;
            }
            // Everything submitted before has read (and written) what it reads before the blocks change.
            let before = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&before));
            self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            let mut pc = [0u8; 36];
            for (i, a) in self.gpu.iter().enumerate() {
                pc[8 + i * 8..16 + i * 8].copy_from_slice(&a.to_le_bytes());
            }
            for u in updates {
                pc[..8].copy_from_slice(&u.addr.to_le_bytes());
                pc[32..].copy_from_slice(&u.count.to_le_bytes());
                self.dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                self.dev.cmd_dispatch(cb, u.count.div_ceil(64), 1, 1);
            }
            // The submission's own work reads the blocks as written.
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::DESCRIPTOR_BUFFER_READ_EXT)];
            self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&after));
            if let Err(e) = self.dev.end_command_buffer(cb) {
                crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::StoreLost, 1);
                umem::loud::invariant("slot update: no command buffer (the update is lost)", || format!("vkback: end {e}, serial {serial}"));
                cbs.free.push(cb);
                return None;
            }
            cbs.used.push((serial, cb));
            Some(cb)
        }
    }

    /// The timeline passed `done`: the staging and the command buffers of the submissions up to
    /// it are free again.
    pub(crate) fn retire(&self, done: u64) {
        lock(&self.stage).done = done;
        let mut cbs = lock(&self.cbs);
        let cbs = &mut *cbs;
        let mut i = 0;
        while i < cbs.used.len() {
            if cbs.used[i].0 <= done {
                cbs.free.push(cbs.used.swap_remove(i).1);
            } else {
                i += 1;
            }
        }
    }

    /// For the stats line: updates, blocks, staging held.
    /// C9 evidence: slot bytes rewritten with other bytes within one submission (None: not counted).
    pub(crate) fn rewritten(&self) -> Option<(u64, u64)> {
        self.written.as_ref().map(|_| (self.stats.rewritten.load(Relaxed), self.stats.rewritten_same_exec.load(Relaxed)))
    }

    /// The title's Execute now handled (C9 evidence: which Execute a slot write is for; the
    /// descriptor helper's writes of an Execute may land after the next one is set: approximate).
    pub(crate) fn set_exec(&self, seq: u64) {
        self.exec.store(seq, Relaxed);
    }

    pub(crate) fn report(&self) -> String {
        let (chunks, shadow) = (lock(&self.stage).chunks.len() as u64, self.shadow.iter().map(|s| s.len as u64).sum::<u64>());
        let (updates, blocks) = (self.stats.updates.load(Relaxed), self.stats.blocks.load(Relaxed));
        format!(
            "slot updates {updates} ({blocks} blocks of {BLOCK} bytes, {} per update, largest {}, {} pieces; gathered in {:.1} ms, {} ns a block; staging {} MiB in {chunks} chunks; store {} MiB of host memory, {} MiB not zeros at the load)",
            if updates == 0 { 0 } else { blocks / updates },
            self.stats.largest.load(Relaxed),
            self.stats.pieces.load(Relaxed),
            self.stats.gather_ns.load(Relaxed) as f64 / 1e6,
            self.stats.gather_ns.load(Relaxed) / blocks.max(1),
            chunks * CHUNK >> 20,
            shadow >> 20,
            self.stats.loaded.load(Relaxed) >> 20
        )
    }

    /// Frees the store's device objects (the GPU is idle, no thread uses the store any more).
    pub(crate) fn destroy(&self) {
        let stage = std::mem::replace(&mut *lock(&self.stage), Stage { chunks: vec![], cur: 0, done: 0, ty: 0 });
        let cbs = lock(&self.cbs);
        // SAFETY: nothing submitted reads these any more (the caller waited for the GPU).
        unsafe {
            for c in stage.chunks {
                self.dev.destroy_buffer(c.buf, None);
                umem::budget::free_memory(&self.dev, c.mem);
            }
            self.dev.destroy_command_pool(cbs.pool, None);
            self.dev.destroy_pipeline(self.pipeline, None);
            self.dev.destroy_pipeline_layout(self.layout, None);
        }
    }
}

fn chunk_info() -> vk::BufferCreateInfo<'static> {
    vk::BufferCreateInfo::default().size(CHUNK).usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
}

impl Stage {
    /// Room for up to `want` records read by the submission of `serial`: (where, its device
    /// address, records). A chunk whose every piece the GPU is past is used again; else a new
    /// chunk is made. None: no memory for a new chunk.
    fn take(&mut self, dev: &ash::Device, want: u64, serial: u64) -> Option<(*mut u8, u64, u32)> {
        let done = self.done;
        let fits = |c: &Chunk| c.head + RECORD <= CHUNK;
        if !self.chunks.get(self.cur).is_some_and(fits) {
            match self.chunks.iter().position(|c| c.last <= done) {
                Some(i) => {
                    self.chunks[i].head = 0;
                    self.cur = i;
                }
                None => {
                    self.chunks.push(Chunk::new(dev, self.ty)?);
                    self.cur = self.chunks.len() - 1;
                }
            }
        } else if self.chunks[self.cur].last <= done {
            // Nothing in flight reads it: from its start again.
            self.chunks[self.cur].head = 0;
        }
        let c = &mut self.chunks[self.cur];
        let count = want.min((CHUNK - c.head) / RECORD);
        let at = c.head;
        c.head += count * RECORD;
        c.last = serial;
        // SAFETY: inside the chunk's mapping.
        Some((unsafe { c.ptr.add(at as usize) }, c.addr + at, count as u32))
    }
}

impl Chunk {
    fn new(dev: &ash::Device, ty: u32) -> Option<Chunk> {
        // SAFETY: plain object creation on the live device; undone on failure.
        unsafe {
            let buf = dev.create_buffer(&chunk_info(), None).ok()?;
            let req = dev.get_buffer_memory_requirements(buf);
            let mut fl = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut fl);
            let _tag = umem::memreport::tag_default("vkback slot update staging");
            let Ok(mem) = umem::budget::allocate_memory(dev, &ai, umem::budget::Account::Staging) else {
                dev.destroy_buffer(buf, None);
                return None;
            };
            let mapped = dev.bind_buffer_memory(buf, mem, 0).and_then(|()| dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()));
            let Ok(ptr) = mapped else {
                dev.destroy_buffer(buf, None);
                umem::budget::free_memory(dev, mem);
                return None;
            };
            let addr = dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Some(Chunk { buf, mem, ptr: ptr.cast(), addr, head: 0, last: 0 })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_bits_are_taken_once_in_block_order() {
        let b = Bits::new(1 << 20);
        for block in [5u64, 5, 64, 70_000, 4097, 6] {
            b.set(block);
        }
        let mut got = vec![];
        b.take(&mut got);
        let blocks: Vec<u64> = got.iter().flat_map(|&(wi, bits)| (0..64).filter(move |i| bits >> i & 1 != 0).map(move |i| u64::from(wi) * 64 + i)).collect();
        assert_eq!(blocks, vec![5, 6, 64, 4097, 70_000]);
        got.clear();
        b.take(&mut got);
        assert!(got.is_empty(), "a block was taken twice");
        // Dirty again after the take: taken again.
        b.set(6);
        b.take(&mut got);
        assert_eq!(got, vec![(0, 1 << 6)]);
    }
}
