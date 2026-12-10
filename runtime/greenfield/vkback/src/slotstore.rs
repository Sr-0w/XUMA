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
//! samplers, the stride table) with one dirty bit per 32-byte block and a mask of the block's
//! 4-byte words that were written. Each submission begins with its **slot update**: the words
//! changed since the submission before, copied from the store into staging memory and written
//! into the device's buffers by a compute dispatch (shaders/slotupdate.comp) at the head of the
//! submission. So:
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
//! in host memory once and 40 bytes of staging per changed block.
//!
//! Pass B v2 (docs/xuma/pass-b.md, `rows.rs`): the card may write title slots itself. A slot
//! update is then up to three passes at the same place of the queue: the **copies** above (which
//! carry the rows, the host descriptors of view-table entries, like any slot), the
//! **expansions** (one record a slot: the slot takes its row's descriptors, a buffer descriptor
//! built from the driver's template, or nulls) and the **sweep** (slots whose row changed are
//! expanded again or nulled). The store's copy of a slot the card expanded is not that slot's
//! content: hence the word masks, which keep a copy from writing a neighbour's words in the
//! same block.
//!
//! Threads. Writers are the renderer and the descriptor helper's threads (`descjob`), never at the
//! same time as a gather: a gather runs on the helper after the round's jobs, or on the renderer
//! when the helper is idle (`VulkanBackend::aside_send`). The update's command buffer is recorded
//! by the thread that submits (the submission thread, or the renderer without one), from a command
//! pool of the store's own.

pub mod bufdesc;
pub(crate) mod rows;

use ash::vk;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
use std::sync::Mutex;

/// Bytes of a block, the unit a slot update carries.
pub(crate) const BLOCK: u64 = 32;
/// Words of a copy record in staging: the destination, the mask of its words, the block.
const RECORD_WORDS: usize = 10;
const RECORD: u64 = RECORD_WORDS as u64 * 4;
/// Bytes of a staging chunk (104,857 copy records).
const CHUNK: u64 = 4 << 20;
/// The buffers a store holds a copy of: 0 resource descriptors, 1 samplers, 2 the stride table,
/// 3 the row table (`rows.rs`; empty without the expansion).
const BUFS: usize = 4;

/// What a piece of a slot update is (`Update::kind`), in the order the passes run.
pub(crate) const COPY: u8 = 0;
pub(crate) const EXPAND: u8 = 1;
pub(crate) const SWEEP: u8 = 2;
pub(crate) const CHECK: u8 = 3;
/// The rows' slot counts written back into staging (step G; after every other pass).
pub(crate) const COUNTS: u8 = 4;

// The stride table's third part (the top-level table's keys, hwrt.rs `hwrt_publish_tops`) is written
// by the GPU in command order, not through the store: it shares no block with the entries the
// store carries (strides and view addresses), so no update writes the store's copy over it.
const _: () = assert!(boxon_vkshader::emit::TLAS_KEYS as u64 % BLOCK == 0 && boxon_vkshader::emit::VIEW_ADDRESSES as u64 % BLOCK == 0);

/// A piece of a slot update: `count` records of pass `kind` in staging at device address `addr`
/// (the sweep has no records: `count` title slots). `first`: the first piece of a gather; what a
/// gather wrote may be written again by the next one, so they are applied one after the other.
/// `epoch`: the gather's number for the expansion passes (`rows::Plan::epoch`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Update {
    addr: u64,
    count: u32,
    epoch: u32,
    /// The staging chunk its records are in (`NO_CHUNK`: none), open until it is recorded.
    chunk: u32,
    kind: u8,
    first: bool,
}

const NO_CHUNK: u32 = u32::MAX;

/// A staging piece: where its records are written, their device address, how many, its chunk.
pub(super) type Piece = (*mut u32, u64, u32, u32);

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
pub(super) struct Bits {
    words: Box<[AtomicU64]>,
    top: Box<[AtomicU64]>,
}

impl Bits {
    pub(super) fn new(blocks: u64) -> Bits {
        let words = blocks.div_ceil(64) as usize;
        Bits { words: (0..words).map(|_| AtomicU64::new(0)).collect(), top: (0..words.div_ceil(64)).map(|_| AtomicU64::new(0)).collect() }
    }

    #[inline]
    pub(super) fn set(&self, block: u64) {
        let (wi, m) = ((block >> 6) as usize, 1u64 << (block & 63));
        let w = &self.words[wi];
        if w.load(Relaxed) & m != 0 {
            return;
        }
        if w.fetch_or(m, Relaxed) == 0 {
            self.top[wi >> 6].fetch_or(1u64 << (wi & 63), Relaxed);
        }
    }

    /// Whether `block`'s bit is set.
    #[inline]
    pub(super) fn contains(&self, block: u64) -> bool {
        self.words[(block >> 6) as usize].load(Relaxed) >> (block & 63) & 1 != 0
    }

    /// Takes the dirty bits: (word index, bits) of every word that had some, in block order.
    pub(super) fn take(&self, out: &mut Vec<(u32, u64)>) {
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

/// The bits of `taken` (`Bits::take`) as indices, in order.
pub(super) fn indices(taken: &[(u32, u64)]) -> impl Iterator<Item = u64> + '_ {
    taken.iter().flat_map(|&(wi, bits)| {
        let mut b = bits;
        std::iter::from_fn(move || {
            (b != 0).then(|| {
                let i = u64::from(wi) * 64 + u64::from(b.trailing_zeros());
                b &= b - 1;
                i
            })
        })
    })
}

/// A staging chunk: host-visible memory the update's dispatch reads.
struct Chunk {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    addr: u64,
    /// Bytes handed out.
    head: u64,
    /// The serial of the last submission that reads a piece of it, among the pieces recorded.
    last: u64,
    /// Pieces gathered and not recorded yet (`Update::chunk`): which submission reads them is
    /// not known until `Store::record` (a scope's update is gathered when the scope ends and
    /// recorded with the Execute's submission, and a setup flush may take a serial in between).
    /// The chunk is not used again while one is open.
    open: u32,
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

/// The GPU time of the passes (`VKB_SLOT_PROF=1`): a timestamp before the first pass of a
/// recorded update and one after each pass, read when its submission completed.
struct Prof {
    pool: vk::QueryPool,
    /// Nanoseconds a tick.
    period: f64,
    /// The next query of the ring.
    next: u32,
    /// Recorded and not read: (serial, first query, the passes' kinds; `kinds.len() + 1` queries).
    open: Vec<(u64, u32, Vec<u8>)>,
    /// Per kind of pass: nanoseconds and passes, since the start and since `Store::pass_times`.
    sums: [(f64, u64); 5],
    taken: [(f64, u64); 5],
}

/// Queries of the profile's ring.
const PROF_QUERIES: u32 = 4096;

struct Cbs {
    pool: vk::CommandPool,
    free: Vec<vk::CommandBuffer>,
    /// Recorded for the submission of this serial.
    used: Vec<(u64, vk::CommandBuffer)>,
    prof: Option<Prof>,
}

pub(crate) struct Store {
    dev: ash::Device,
    /// The host copies (`BUFS`).
    shadow: [Shadow; BUFS],
    bits: [Bits; BUFS],
    /// Per block: the words written since the last gather (one bit a word).
    masks: [Box<[AtomicU8]>; BUFS],
    /// The device addresses of the buffers.
    gpu: [u64; BUFS],
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    stage: Mutex<Stage>,
    cbs: Mutex<Cbs>,
    stats: Stats,
    /// Pass B v2: the rows and the expansions on the card (None: every slot is the renderer's).
    rows: Option<rows::Rows>,
    /// `VKB_SLOT_BLOCKS=1` (diagnostic, without rows only): a copy carries its block whole, as
    /// before the word masks (the bisection of the crashes of vk310-vk315, pass-b.md).
    whole: bool,
    /// The bytes written since the last gather, by (buffer, offset): a hash of them
    /// (`XUMA_C9_EVIDENCE=1` only; cleared by `gather`).
    written: Option<Mutex<std::collections::HashMap<(u8, u64), (u64, u64)>>>,
    /// The title's Execute being handled (its event number), set by the renderer (`set_exec`).
    exec: AtomicU64,
    /// Host memory the copy pass counts in: records that named a block past their buffer and
    /// were not written (word 0), one such destination word (word 1); and the count judged.
    faults: Chunk,
    faults_judged: AtomicU64,
}

// SAFETY: the shadows are plain memory written at disjoint bytes by the writers (each slot's jobs
// stay on one helper thread, `descjob::slot_key`) and read by a gather that runs when no writer
// does (the module's text); the staging chunks and the command pool are behind their mutexes.
unsafe impl Send for Store {}
unsafe impl Sync for Store {}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    umem::lockwait::lock(m).unwrap_or_else(|e| e.into_inner())
}

/// A compute pipeline of the store from SPIR-V `code`, with `push` bytes of push constants.
pub(super) fn compute_pipeline(dev: &ash::Device, code: &[u8], push: u32) -> Result<(vk::Pipeline, vk::PipelineLayout), String> {
    let code: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let e = |x: vk::Result| format!("vulkan: {x}");
    // SAFETY: plain object creation on the live device; the create infos outlive the calls.
    unsafe {
        let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(push)];
        let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(e)?;
        let m = match dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None) {
            Ok(m) => m,
            Err(x) => {
                dev.destroy_pipeline_layout(layout, None);
                return Err(e(x));
            }
        };
        let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(layout);
        let made = dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, x)| e(x));
        dev.destroy_shader_module(m, None);
        match made {
            Ok(p) => Ok((p[0], layout)),
            Err(x) => {
                dev.destroy_pipeline_layout(layout, None);
                Err(x)
            }
        }
    }
}

impl Store {
    /// A store for the three buffers `bufs` (their sizes whole blocks), empty: `load` gives it
    /// what the device's buffers hold. `expand`: with the rows and the expansions on the card
    /// (pass B v2), for the descriptor layout it names.
    pub(crate) fn new(d: &crate::dev::Dev, bufs: [&crate::dev::Buf; 3], expand: Option<rows::Setup>) -> Result<Store, String> {
        if let Some(b) = bufs.iter().find(|b| b.size % BLOCK != 0 || b.size / BLOCK >= 1 << 30) {
            return Err(format!("a descriptor buffer of {} bytes is not a whole number of {BLOCK}-byte blocks below 2^30", b.size));
        }
        let (pipeline, layout) = compute_pipeline(&d.dev, include_bytes!(concat!(env!("OUT_DIR"), "/slotupdate.spv")), 68)?;
        let undo = |x: String| {
            // SAFETY: made just above, used by nothing yet.
            unsafe {
                d.dev.destroy_pipeline(pipeline, None);
                d.dev.destroy_pipeline_layout(layout, None);
            }
            x
        };
        let rows = match expand {
            Some(setup) => Some(rows::Rows::new(d, setup, [bufs[0].addr, bufs[2].addr]).map_err(undo)?),
            None => None,
        };
        let free_rows = |x: String| {
            if let Some(r) = &rows {
                r.destroy(&d.dev);
            }
            undo(x)
        };
        let sizes = [bufs[0].size, bufs[1].size, bufs[2].size, rows.as_ref().map_or(0, |r| r.info_bytes())];
        let mut shadow = Vec::with_capacity(BUFS);
        for s in sizes {
            shadow.push(Shadow::new(s).map_err(free_rows)?);
        }
        let Ok(shadow) = <[Shadow; BUFS]>::try_from(shadow) else { unreachable!("one shadow a buffer") };
        let bits = sizes.map(|s| Bits::new(s / BLOCK));
        let masks = sizes.map(|s| (0..s / BLOCK).map(|_| AtomicU8::new(0)).collect::<Box<[AtomicU8]>>());
        let e = |x: vk::Result| format!("vulkan: {x}");
        // SAFETY: plain object creation on the live device; the create infos outlive the calls.
        unsafe {
            let pool = d.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(d.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(|x| free_rows(e(x)))?;
            // The chunks' memory type, from a probe buffer's requirements.
            let probe = match d.dev.create_buffer(&chunk_info(), None) {
                Ok(p) => p,
                Err(x) => {
                    d.dev.destroy_command_pool(pool, None);
                    return Err(free_rows(e(x)));
                }
            };
            let bits_ok = d.dev.get_buffer_memory_requirements(probe).memory_type_bits;
            d.dev.destroy_buffer(probe, None);
            let Some(ty) = d.find_mem(bits_ok, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT) else {
                d.dev.destroy_command_pool(pool, None);
                return Err(free_rows("no host-visible memory type for the slot updates' staging".into()));
            };
            // The first chunk now: not inside the first submission's gather.
            let Some(first) = Chunk::new(&d.dev, ty) else {
                d.dev.destroy_command_pool(pool, None);
                return Err(free_rows("no memory for the slot updates' staging".into()));
            };
            let prof = prof_on().then(|| Prof::new(d)).flatten();
            // Where the copy pass counts records that name a block past their buffer.
            let Some(faults) = Chunk::new(&d.dev, ty) else {
                d.dev.destroy_command_pool(pool, None);
                d.dev.destroy_buffer(first.buf, None);
                umem::budget::free_memory(&d.dev, first.mem);
                return Err(free_rows("no memory for the slot updates' fault counter".into()));
            };
            std::ptr::write_bytes(faults.ptr, 0, 16);
            Ok(Store {
                faults,
                faults_judged: AtomicU64::new(0),
                dev: d.dev.clone(),
                shadow,
                bits,
                masks,
                gpu: [bufs[0].addr, bufs[1].addr, bufs[2].addr, rows.as_ref().map_or(0, |r| r.info_addr())],
                pipeline,
                layout,
                stage: Mutex::new(Stage { chunks: vec![first], cur: 0, done: 0, ty }),
                cbs: Mutex::new(Cbs { pool, free: vec![], used: vec![], prof }),
                stats: Stats::default(),
                whole: rows.is_none() && std::env::var("VKB_SLOT_BLOCKS").is_ok_and(|v| v == "1"),
                rows,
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

    /// The words of `[off, end)` in buffer `sel` are dirty: their blocks' bits and masks.
    #[inline]
    fn dirty(&self, sel: usize, off: u64, end: u64) {
        let (bits, masks) = (&self.bits[sel], &self.masks[sel]);
        let (first, last) = (off / BLOCK, (end - 1) / BLOCK);
        for b in first..=last {
            // The block's words the write covers: from word `lo` to word `hi` of it.
            let lo = if b == first { (off % BLOCK) / 4 } else { 0 };
            let hi = if b == last { ((end - 1) % BLOCK) / 4 } else { 7 };
            let m = if self.whole { 0xff } else { word_mask(lo, hi) };
            let have = &masks[b as usize];
            if have.load(Relaxed) & m != m {
                have.fetch_or(m, Relaxed);
            }
            bits.set(b);
        }
    }

    /// `bytes` at `off` of buffer `sel`: into the store, its words dirty. They reach the device's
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
        self.dirty(sel as usize, off, end as u64);
        // A write of a row: the slots the card expanded from it follow (`rows.rs`).
        if let Some(r) = &self.rows {
            r.wrote(self, sel, off);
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

    /// Word `index` of buffer `sel` becomes `v` (dirty when that changes it).
    pub(super) fn set_word(&self, sel: u8, index: u64, v: u32) {
        let s = &self.shadow[sel as usize];
        if (index as usize + 1) * 4 > s.len {
            umem::loud::invariant("descriptor write past its buffer (not written)", || format!("vkback: buffer {sel} word {index} of {:#x} bytes", s.len));
            return;
        }
        // SAFETY: inside the shadow; a word has one writer at a time (the module's text).
        unsafe {
            let p = s.ptr.add(index as usize * 4).cast::<u32>();
            if p.read() == v {
                return;
            }
            p.write(v);
        }
        self.dirty(sel as usize, index * 4, index * 4 + 4);
    }

    /// Pass B v2: whether the card expands slots (`rows.rs`).
    pub(crate) fn expands(&self) -> bool {
        self.rows.is_some()
    }

    /// Pass B v2: title slot `slot` comes to hold `rec` (`rows::OP_*`) with the next slot
    /// update's expansions; the latest record of a slot wins.
    #[inline]
    pub(crate) fn expand(&self, slot: u32, rec: [u32; 4]) {
        match &self.rows {
            Some(r) => r.pend(slot, rec),
            None => {
                umem::loud::invariant("slot expansion without the rows (record not applied)", || format!("vkback: slot {slot} {rec:x?}"));
            }
        }
    }

    /// Pass B v2 step C: the card builds buffer views named whole (`rows::buffer_record`) for
    /// title slots below the count given, at device address title address + the window given.
    pub(crate) fn expands_buffers(&self) -> Option<(u64, u32)> {
        let r = self.rows.as_ref()?;
        Some((r.window()?, r.heap_slots()))
    }

    /// Pass B v2: a change of row `entry`'s state (`rows::RowOp`).
    pub(crate) fn row(&self, entry: u32, op: rows::RowOp) {
        match &self.rows {
            Some(r) => r.row(self, entry, op),
            None => {
                umem::loud::invariant("slot expansion without the rows (row not changed)", || format!("vkback: entry {entry} {op:?}"));
            }
        }
    }

    /// Pass B v2: what the store and the card counted (`rows::Counts`); None without the rows.
    pub(crate) fn expand_counts(&self) -> Option<rows::Counts> {
        self.rows.as_ref().map(|r| r.counts())
    }

    /// Pass B v2, naming by row: the renderer asks for the slot counts of `entries` (round
    /// `round`); `ask_reached` is the question's place in the stream of jobs; `answers` are
    /// those of the submissions that completed (`rows::Asks`).
    pub(crate) fn ask(&self, round: u32, entries: Vec<u32>) {
        if let Some(r) = &self.rows {
            r.ask(round, entries);
        }
    }

    pub(crate) fn ask_reached(&self, round: u32) {
        if let Some(r) = &self.rows {
            r.ask_reached(round);
        }
    }

    pub(crate) fn answers(&self) -> Vec<(u32, Vec<[u32; 3]>)> {
        self.rows.as_ref().map_or(vec![], |r| r.answers())
    }

    /// The staging pieces for `total` records of `record` bytes: (where, device address,
    /// records, chunk), each open until recorded. None: no staging memory (none is left open).
    fn pieces(&self, total: u64, record: u64) -> Option<Vec<Piece>> {
        let mut out: Vec<Piece> = Vec::with_capacity(1);
        let mut stage = lock(&self.stage);
        let mut left = total;
        while left > 0 {
            let Some((ptr, addr, count, chunk)) = stage.take(&self.dev, left, record) else {
                for p in &out {
                    stage.chunks[p.3 as usize].open -= 1;
                }
                return None;
            };
            out.push((ptr.cast(), addr, count, chunk));
            left -= u64::from(count);
        }
        Some(out)
    }

    /// Pieces taken for a gather that is given up: not open any more.
    fn close(&self, pieces: &[Piece]) {
        let mut stage = lock(&self.stage);
        for p in pieces {
            stage.chunks[p.3 as usize].open -= 1;
        }
    }

    /// The slot update of a submission to come (`serial`: the one expected, for the log only; the
    /// staging belongs to the submission that records it): every word changed since the last
    /// gather goes to staging (clean afterwards), with the expansions pending and, when a row
    /// changed, the sweep. The pieces, in the order to apply them. Empty: nothing changed.
    pub(crate) fn gather(&self, serial: u64) -> Vec<Update> {
        let t0 = std::time::Instant::now();
        if let Some(w) = &self.written {
            lock(w).clear();
        }
        // The rows first: what a row's change owes is written into the row table's copy.
        let plan = self.rows.as_ref().map(|r| r.begin(self));
        let mut dirty: [Vec<(u32, u64)>; BUFS] = Default::default();
        let mut total = 0u64;
        for (sel, d) in dirty.iter_mut().enumerate() {
            self.bits[sel].take(d);
            total += d.iter().map(|&(_, b)| u64::from(b.count_ones())).sum::<u64>();
        }
        let expansions = plan.as_ref().map_or(0, |p| p.slots.len() as u64);
        let checks = plan.as_ref().map_or(0, |p| p.checks.len() as u64);
        let sweep = plan.as_ref().is_some_and(|p| p.sweep);
        // (The renderer's questions about rows' counts whose place in the stream this gather is
        // behind: an update of their own when nothing else changed.)
        let asks = self.rows.as_ref().map_or(vec![], |r| r.asks_due());
        if total == 0 && expansions == 0 && !sweep && asks.is_empty() {
            return vec![];
        }
        // The staging pieces first (all of them, or everything stays dirty), then the records.
        let check_record = self.rows.as_ref().map_or(4, |r| r.check_record());
        let staged = (|| {
            let copies = self.pieces(total, RECORD)?;
            let Some(expand) = self.pieces(expansions, rows::RECORD) else {
                self.close(&copies);
                return None;
            };
            let Some(check) = self.pieces(checks, check_record) else {
                self.close(&copies);
                self.close(&expand);
                return None;
            };
            Some((copies, expand, check))
        })();
        let Some((copies, expand, check)) = staged else {
            // No staging memory: everything stays dirty for the next update, said aloud.
            crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::StoreNoStaging, 1);
            umem::loud::invariant("slot update: no staging memory (blocks left for the next submission)", || format!("vkback: {total} blocks, {expansions} expansions, serial {serial}"));
            for (sel, d) in dirty.iter().enumerate() {
                for block in indices(d) {
                    self.bits[sel].set(block);
                }
            }
            if let (Some(r), Some(p)) = (&self.rows, plan) {
                r.put_back(p);
                for (round, entries) in asks {
                    r.asks_staged(round, entries, &[]);
                }
            }
            return vec![];
        };
        let mut next = copies.iter();
        let (mut at, mut room) = (std::ptr::null_mut::<u32>(), 0u32);
        for (sel, d) in dirty.iter().enumerate() {
            let s = &self.shadow[sel];
            for block in indices(d) {
                if room == 0 {
                    let &(ptr, _, count, _) = next.next().expect("pieces for every dirty block");
                    (at, room) = (ptr, count);
                }
                let mask = self.masks[sel][block as usize].swap(0, Relaxed);
                // SAFETY: `at` has room for one record (`Stage::take`); the block is inside the
                // shadow (bits exist only for blocks of the buffer); staging pieces are not
                // read by the GPU before this submission.
                unsafe {
                    at.write_unaligned((sel as u32) << 30 | block as u32);
                    at.add(1).write_unaligned(u32::from(mask));
                    std::ptr::copy_nonoverlapping(s.ptr.add((block * BLOCK) as usize), at.add(2).cast::<u8>(), BLOCK as usize);
                    at = at.add(RECORD_WORDS);
                }
                room -= 1;
            }
        }
        let mut out: Vec<Update> = copies.iter().map(|&(_, addr, count, chunk)| Update { addr, count, epoch: 0, chunk, kind: COPY, first: false }).collect();
        if let (Some(r), Some(p)) = (&self.rows, plan) {
            r.stage(self, &p, &expand, &check);
            let epoch = p.epoch;
            out.extend(expand.iter().map(|&(_, addr, count, chunk)| Update { addr, count, epoch, chunk, kind: EXPAND, first: false }));
            if p.sweep {
                out.push(Update { addr: 0, count: r.heap_slots(), epoch, chunk: NO_CHUNK, kind: SWEEP, first: false });
            }
            out.extend(check.iter().map(|&(_, addr, count, chunk)| Update { addr, count, epoch, chunk, kind: CHECK, first: false }));
            // Step G: the counts of the rows this update moved, read back behind its passes.
            let expect = r.tally(self, &p);
            if !expect.is_empty() {
                let counts = self.pieces(expect.len() as u64, rows::COUNT_RECORD).unwrap_or_default();
                r.tally_staged(expect, &counts);
                out.extend(counts.iter().map(|&(_, addr, count, chunk)| Update { addr, count, epoch, chunk, kind: COUNTS, first: false }));
            }
            // The renderer's questions whose place in the stream this gather is behind.
            for (round, entries) in asks {
                let counts = self.pieces(entries.len() as u64, rows::COUNT_RECORD).unwrap_or_default();
                out.extend(counts.iter().map(|&(_, addr, count, chunk)| Update { addr, count, epoch, chunk, kind: COUNTS, first: false }));
                r.asks_staged(round, entries, &counts);
            }
        }
        if let Some(u) = out.first_mut() {
            u.first = true;
        }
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
        // The pieces are this submission's from here on, whatever becomes of the recording: their
        // chunks are used again once the timeline passed `serial` (never by the serial the
        // gather expected: a setup flush may have taken it, and completed, before this one).
        {
            let mut stage = lock(&self.stage);
            for u in updates.iter().filter(|u| u.chunk != NO_CHUNK) {
                if let Some(c) = stage.chunks.get_mut(u.chunk as usize) {
                    c.open = c.open.saturating_sub(1);
                    c.last = c.last.max(serial);
                }
            }
        }
        if umem::wring::on() {
            umem::wring::note(umem::wring::SLOT_UPDATE, serial, updates.len() as u64, updates.iter().map(|u| u64::from(u.count)).sum(), self.copy_faults().0);
        }
        let mut cbs = lock(&self.cbs);
        let cbs = &mut *cbs;
        // SAFETY: the pool and its command buffers are used under the lock only; the buffers the
        // dispatches name live as long as the store.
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
            // A pass reads what the pass before it wrote (the rows, the slots).
            let between = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            let mut pc = [0u8; 68];
            for (i, a) in self.gpu.iter().enumerate() {
                pc[8 + i * 8..16 + i * 8].copy_from_slice(&a.to_le_bytes());
                // (A buffer's blocks: a record past them is not written, and counted.)
                pc[52 + i * 4..56 + i * 4].copy_from_slice(&((self.shadow[i].len as u64 / BLOCK) as u32).to_le_bytes());
            }
            pc[40..48].copy_from_slice(&self.faults.addr.to_le_bytes());
            // The passes' times (`VKB_SLOT_PROF`): a timestamp before the first pass and after each.
            let passes = 1 + updates.windows(2).filter(|w| w[1].first || w[1].kind != w[0].kind).count() as u32;
            let mut prof = cbs.prof.as_mut().and_then(|p| p.begin(&self.dev, cb, passes).map(|q| (p, q, Vec::with_capacity(passes as usize))));
            let mut pass: Option<u8> = None;
            for u in updates {
                if let Some(k) = pass.filter(|&k| u.first || k != u.kind) {
                    if let Some((p, q, kinds)) = prof.as_mut() {
                        kinds.push(k);
                        p.stamp(&self.dev, cb, *q + kinds.len() as u32);
                    }
                    self.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&between));
                    pass = None;
                }
                if u.kind == COPY {
                    if pass.is_none() {
                        self.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
                    }
                    pc[..8].copy_from_slice(&u.addr.to_le_bytes());
                    pc[48..52].copy_from_slice(&u.count.to_le_bytes());
                    self.dev.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                    self.dev.cmd_dispatch(cb, u.count.div_ceil(64), 1, 1);
                } else if let Some(r) = &self.rows {
                    if u.kind == COUNTS {
                        r.tally_recorded(u.addr, serial);
                    }
                    r.dispatch(&self.dev, cb, u.kind, u.addr, u.count, u.epoch, pass.is_none());
                } else {
                    umem::loud::invariant("slot update: an expansion pass without the rows (left out)", || format!("vkback: kind {}, serial {serial}", u.kind));
                }
                pass = Some(u.kind);
            }
            if let (Some((p, q, mut kinds)), Some(k)) = (prof, pass) {
                kinds.push(k);
                p.stamp(&self.dev, cb, q + kinds.len() as u32);
                p.open.push((serial, q, kinds));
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
    /// it are free again; what the card counted in them is judged (rule 32, `rows.rs`).
    pub(crate) fn retire(&self, done: u64) {
        // (Before the staging they are in may be handed out again.)
        if let Some(r) = &self.rows {
            r.judge_counts(done);
        }
        lock(&self.stage).done = done;
        {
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
            if let Some(p) = cbs.prof.as_mut() {
                p.collect(&self.dev, done);
            }
        }
        if let Some(r) = &self.rows {
            r.judge();
        }
        // Rule 32: a copy record that named a block past its buffer (not written).
        let (n, one) = self.copy_faults();
        if self.faults_judged.swap(n, Relaxed) < n {
            umem::loud::invariant("slot update: a copy record names a block past its buffer (not written; the pass read records that are not the store's)", || format!("vkback: {n} so far, one of them destination {one:#x}, up to serial {done}"));
        }
    }

    /// What the copy pass counted: records that named a block past their buffer, and one such
    /// destination word.
    pub(crate) fn copy_faults(&self) -> (u64, u32) {
        // SAFETY: the mapping of the fault counter's memory, two words; the card adds to it
        // while this reads (each word is read whole).
        unsafe { (u64::from(self.faults.ptr.cast::<u32>().read_volatile()), self.faults.ptr.cast::<u32>().add(1).read_volatile()) }
    }

    /// For tests: a copy record of `words` as it is, staged as an update of its own.
    #[cfg(test)]
    pub(crate) fn raw_copy_record(&self, words: [u32; RECORD_WORDS]) -> Vec<Update> {
        let pieces = self.pieces(1, RECORD).expect("staging");
        // SAFETY: the piece has room for one record.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), pieces[0].0, RECORD_WORDS) };
        vec![Update { addr: pieces[0].1, count: 1, epoch: 0, chunk: pieces[0].3, kind: COPY, first: true }]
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
        let mut line = format!(
            "slot updates {updates} ({blocks} blocks of {BLOCK} bytes, {} per update, largest {}, {} pieces; gathered in {:.1} ms, {} ns a block; staging {} MiB in {chunks} chunks; store {} MiB of host memory, {} MiB not zeros at the load)",
            if updates == 0 { 0 } else { blocks / updates },
            self.stats.largest.load(Relaxed),
            self.stats.pieces.load(Relaxed),
            self.stats.gather_ns.load(Relaxed) as f64 / 1e6,
            self.stats.gather_ns.load(Relaxed) / blocks.max(1),
            chunks * CHUNK >> 20,
            shadow >> 20,
            self.stats.loaded.load(Relaxed) >> 20
        );
        line.push_str(&format!("; copy records past their buffer {} (rule 32)", self.copy_faults().0));
        if let Some(r) = &self.rows {
            line.push_str(&format!("; {}", r.report()));
        }
        if let Some(p) = &lock(&self.cbs).prof {
            let ms = |k: u8| format!("{:.2} ms in {}", p.sums[k as usize].0 / 1e6, p.sums[k as usize].1);
            line.push_str(&format!("; GPU time of the passes (serialised by their timestamps): copies {}, expansions {}, sweeps {}, checks {}, counts read back {}", ms(COPY), ms(EXPAND), ms(SWEEP), ms(CHECK), ms(COUNTS)));
        }
        line
    }

    /// The GPU time of the passes since the last call (`VKB_SLOT_PROF=1`), per kind of pass
    /// (copies, expansions, sweeps, checks, counts read back): (nanoseconds, passes). None: not
    /// measured.
    pub(crate) fn pass_times(&self) -> Option<[(f64, u64); 5]> {
        lock(&self.cbs).prof.as_mut().map(|p| std::mem::take(&mut p.taken))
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
            self.dev.destroy_buffer(self.faults.buf, None);
            umem::budget::free_memory(&self.dev, self.faults.mem);
            if let Some(p) = &cbs.prof {
                self.dev.destroy_query_pool(p.pool, None);
            }
            self.dev.destroy_command_pool(cbs.pool, None);
            self.dev.destroy_pipeline(self.pipeline, None);
            self.dev.destroy_pipeline_layout(self.layout, None);
        }
        if let Some(r) = &self.rows {
            r.destroy(&self.dev);
        }
    }
}

/// The mask of a block's words `lo..=hi` (one bit a word).
#[inline]
fn word_mask(lo: u64, hi: u64) -> u8 {
    ((0xffu32 >> (7 - hi)) & (0xffu32 << lo)) as u8
}

/// `VKB_SLOT_PROF=1`: the GPU time of the slot update's passes, in the store's stats line and
/// the profile. Off by default: its timestamps wait for the work before them.
fn prof_on() -> bool {
    std::env::var("VKB_SLOT_PROF").is_ok_and(|v| v == "1")
}

impl Prof {
    fn new(d: &crate::dev::Dev) -> Option<Prof> {
        // SAFETY: plain object creation and a host reset on the live device.
        unsafe {
            let pool = d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(PROF_QUERIES), None).ok()?;
            d.dev.reset_query_pool(pool, 0, PROF_QUERIES);
            let period = f64::from(d.instance.get_physical_device_properties(d.phys).limits.timestamp_period);
            Some(Prof { pool, period, next: 0, open: vec![], sums: [(0.0, 0); 5], taken: [(0.0, 0); 5] })
        }
    }

    /// Room for an update of `passes` passes: its first query, stamped. None: the ring holds
    /// updates not read yet where this one would go (it is not measured).
    fn begin(&mut self, dev: &ash::Device, cb: vk::CommandBuffer, passes: u32) -> Option<u32> {
        let need = passes + 1;
        if need > PROF_QUERIES {
            return None;
        }
        let from = if self.next + need > PROF_QUERIES { 0 } else { self.next };
        if self.open.iter().any(|o| o.1 < from + need && from < o.1 + o.2.len() as u32 + 1) {
            return None;
        }
        self.next = from + need;
        self.stamp(dev, cb, from);
        Some(from)
    }

    fn stamp(&self, dev: &ash::Device, cb: vk::CommandBuffer, query: u32) {
        // SAFETY: `query` is inside the pool and reset (`new`, `collect`).
        unsafe { dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, query) };
    }

    /// Reads the updates of the submissions up to `done` and frees their queries.
    fn collect(&mut self, dev: &ash::Device, done: u64) {
        let mut i = 0;
        while i < self.open.len() {
            if self.open[i].0 > done {
                i += 1;
                continue;
            }
            let (_, q, kinds) = self.open.swap_remove(i);
            let mut r = vec![0u64; kinds.len() + 1];
            // SAFETY: the queries were written by a submission that completed.
            unsafe {
                if dev.get_query_pool_results(self.pool, q, &mut r, vk::QueryResultFlags::TYPE_64).is_ok() {
                    for (k, w) in kinds.iter().zip(r.windows(2)) {
                        let ns = w[1].saturating_sub(w[0]) as f64 * self.period;
                        for sums in [&mut self.sums, &mut self.taken] {
                            sums[*k as usize].0 += ns;
                            sums[*k as usize].1 += 1;
                        }
                    }
                }
                dev.reset_query_pool(self.pool, q, r.len() as u32);
            }
        }
    }
}

fn chunk_info() -> vk::BufferCreateInfo<'static> {
    vk::BufferCreateInfo::default().size(CHUNK).usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
}

impl Stage {
    /// Room for up to `want` records of `record` bytes: (where, its device address, records,
    /// its chunk). The piece is open until `Store::record` says which submission reads it. A
    /// chunk with no open piece whose every recorded piece the GPU is past is used again; else a
    /// new chunk is made. None: no memory for a new chunk.
    fn take(&mut self, dev: &ash::Device, want: u64, record: u64) -> Option<(*mut u8, u64, u32, u32)> {
        let done = self.done;
        let fits = |c: &Chunk| c.head + record <= CHUNK;
        let free = |c: &Chunk| c.open == 0 && c.last <= done;
        if !self.chunks.get(self.cur).is_some_and(fits) {
            match self.chunks.iter().position(free) {
                Some(i) => {
                    self.chunks[i].head = 0;
                    self.cur = i;
                }
                None => {
                    self.chunks.push(Chunk::new(dev, self.ty)?);
                    self.cur = self.chunks.len() - 1;
                }
            }
        } else if free(&self.chunks[self.cur]) {
            // Nothing in flight or still to be submitted reads it: from its start again.
            self.chunks[self.cur].head = 0;
        }
        let c = &mut self.chunks[self.cur];
        let count = want.min((CHUNK - c.head) / record);
        let at = c.head;
        c.head += count * record;
        c.open += 1;
        // SAFETY: inside the chunk's mapping.
        Some((unsafe { c.ptr.add(at as usize) }, c.addr + at, count as u32, self.cur as u32))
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
            Some(Chunk { buf, mem, ptr: ptr.cast(), addr, head: 0, last: 0, open: 0 })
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
