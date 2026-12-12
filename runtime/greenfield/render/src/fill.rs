//! Texture contents from title memory: the GPU detile (`shaders/detile.comp`) reads the texture's
//! tiled bytes straight from the title window (device address = title address + umem's bias;
//! a page nothing is bound to reads zeros), writes its linear contents into a staging buffer, and
//! a buffer-to-image copy puts them in the image. All of it goes into a tape: it runs on the
//! queue, in the title's order, before the work recorded after it.
//!
//! The runs of a texture shape are made once and kept on the device (`RunsKey`). The staging
//! buffers go back after the GPU passed the fill's timeline value.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use ash::vk;
use frame::texture::{Source, TextureInfo, Tiling};

use crate::gpu::{Buffer, Gpu, Place};
use crate::images::Image;
use crate::retire::RetireQueue;
use crate::tape::{MemBarrier, Op, Tape};
use crate::views::Fx;

const DETILE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/detile.spv"));

/// A texture shape's runs: everything the layout is made from, and the first level filled (a
/// texture held from a level on has its runs packed from that level: `TextureInfo::hold_from`).
type RunsKey = (u32, u32, u32, u32, u32, u32, u32, u32, u32, u32);

fn runs_key(i: &TextureInfo) -> RunsKey {
    (i.dimensions, i.width, i.height, i.depth, i.layers, i.mips, i.format, i.swizzle.unwrap_or(u32::MAX), i.samples, i.subresources.first().map_or(0, |s| s.mip))
}

/// What [`Fills::fill`] did. A fill refused for want of memory now is told apart from one that can
/// never be made, so that the caller tries it again (the old renderer's `Prepared::Busy`/`NotNow`:
/// a texture whose fill was dropped stayed without contents until the title wrote it again;
/// xr76: 145 fills dropped with the card full).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filled {
    /// Recorded into the tape.
    Done,
    /// Not from title memory, whatever happens (no contents there, a shape with no runs, depth).
    Never,
    /// No staging memory now: nothing recorded; to be tried again at a later submission.
    Later,
}

/// Fills done, and refused (rule 5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FillStats {
    pub fills: u64,
    pub bytes: u64,
    pub no_contents: u64,
    pub runs_failed: u64,
    pub depth_skipped: u64,
    pub runs_shapes: u64,
    /// Time (microseconds): shapes' runs found or made, staging taken.
    pub runs_us: u64,
    pub staging_us: u64,
    /// Staging ring blocks alive.
    pub staging_blocks: u64,
    /// Waits for the GPU with the staging ring at its bound, their time, and those that failed.
    pub staging_waits: u64,
    pub staging_wait_us: u64,
    pub staging_wait_failed: u64,
    /// Fills put off for want of staging memory (tried again later), and the device's refusals of
    /// a staging block that a wait for the GPU answered instead.
    pub later: u64,
    pub staging_refused_waits: u64,
    /// Bytes of the run tables (host memory).
    pub runs_bytes: u64,
}

pub struct Fills {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// Each shape's run table: (device address, runs), in the table blocks.
    runs: HashMap<RunsKey, (u64, u32), BuildHasherDefault<Fx>>,
    /// The run tables' memory: host blocks filled linearly, kept (a shape's runs are made once).
    /// One buffer per shape in card memory, as it was, held 1.5 GB of the card in 929 objects
    /// (xr56); the tables are read once per fill, front to back.
    tables: Vec<(Buffer, u64)>,
    staging: RetireQueue<Staged>,
    pool: StagingPool,
    pub stats: FillStats,
    /// Textures left unfilled by reason: count and the first one's shape.
    unfilled: HashMap<&'static str, (u64, String)>,
    /// XOR-mode textures filled, by (mode, resource flags): count and the first one's shape.
    xor_filled: HashMap<(u32, u32), (u64, String)>,
}

/// Bytes of a block of run tables.
const TABLE_BLOCK: u64 = 16 << 20;

impl Fills {
    /// The staging ring and the run tables, for the report: blocks alive, waits at the bound
    /// (count, milliseconds, failed), the run tables' bytes and shapes.
    pub fn staging_report(&self) -> String {
        let s = &self.stats;
        format!("{} (waits at the bound {} in {} ms, {} failed; run tables {} MiB host for {} shapes)", staging_blocks(), s.staging_waits, s.staging_wait_us / 1000, s.staging_wait_failed, s.runs_bytes >> 20, s.runs_shapes)
    }

    /// The renderer's timeline: the staging ring waits on it at its bound.
    pub fn set_timeline(&mut self, timeline: vk::Semaphore) {
        self.pool.timeline = timeline;
    }

    pub fn new(g: &Gpu) -> Result<Self, String> {
        let words: Vec<u32> = DETILE_SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // SAFETY: object creation on a live device; the module goes once the pipeline is made.
        unsafe {
            let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).offset(0).size(28)];
            let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None).map_err(|e| format!("detile layout: {e}"))?;
            let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(|e| format!("detile module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let r = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None);
            g.dev.destroy_shader_module(module, None);
            let pipeline = r.map_err(|(_, e)| format!("detile pipeline: {e}"))?[0];
            Ok(Self { pipeline, layout, runs: HashMap::default(), tables: Vec::new(), staging: RetireQueue::new(), pool: StagingPool::new(), stats: FillStats::default(), unfilled: HashMap::new(), xor_filled: HashMap::new() })
        }
    }

    /// The device runs of `info`'s shape (made once): packed `(tiled | words << 40, linear)`.
    fn runs(&mut self, g: &Gpu, info: &TextureInfo) -> Option<(u64, u32)> {
        let key = runs_key(info);
        if let Some(&(addr, n)) = self.runs.get(&key) {
            return Some((addr, n));
        }
        let runs = match info.detile_runs() {
            Ok(r) => r,
            Err(_) => {
                self.stats.runs_failed += 1;
                return None;
            }
        };
        let mut packed: Vec<u64> = Vec::with_capacity(runs.len() * 2);
        for [tiled, linear, len] in runs {
            if tiled >= 1 << 40 || len >> 2 >= 1 << 24 || tiled % 4 != 0 || linear % 4 != 0 || len % 4 != 0 {
                self.stats.runs_failed += 1;
                return None;
            }
            packed.push(tiled | (len >> 2) << 40);
            packed.push(linear);
        }
        let n = (packed.len() / 2) as u32;
        let bytes = packed.len() as u64 * 8;
        let take = bytes.next_multiple_of(16);
        if !self.tables.last().is_some_and(|(b, head)| head + take <= b.size) {
            let b = g.buffer(umem::budget::Account::Upload, take.max(TABLE_BLOCK), vk::BufferUsageFlags::STORAGE_BUFFER, Place::Host).ok()?;
            self.tables.push((b, 0));
        }
        let (b, head) = self.tables.last_mut()?;
        // SAFETY: `bytes` bytes of a mapped buffer no fill has named yet.
        unsafe { b.write(*head, std::slice::from_raw_parts(packed.as_ptr().cast::<u8>(), bytes as usize)) };
        let addr = b.addr + *head;
        *head += take;
        self.runs.insert(key, (addr, n));
        self.stats.runs_shapes += 1;
        self.stats.runs_bytes += take;
        Some((addr, n))
    }

    /// A texture left unfilled: counted by reason, the first of each kept for the report.
    fn note(&mut self, why: &'static str, info: &TextureInfo) {
        let e = self.unfilled.entry(why).or_insert((0, String::new()));
        e.0 += 1;
        if e.1.is_empty() {
            e.1 = format!("{}x{}x{} fmt {} mips {} tiling {:?}", info.width, info.height, info.layers.max(info.depth), info.format, info.mips, info.tiling);
        }
    }

    /// Unfilled by design: textures the GPU writes whose initial contents D3D12 leaves undefined
    /// (depth in an XOR mode, multisampled), the title clears or draws them.
    pub fn unfilled_by_design(&self) -> u64 {
        self.unfilled.iter().filter(|(w, _)| w.starts_with("depth in an XOR") || w.starts_with("multisampled")).map(|(_, (n, _))| *n).sum()
    }

    /// The XOR-mode textures filled from title memory, by mode and resource flags (render target 1,
    /// depth 2, unordered access 4): count and the first one's shape.
    pub fn xor_filled(&self) -> Vec<String> {
        let mut v: Vec<_> = self.xor_filled.iter().collect();
        v.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
        v.iter().map(|((m, f), (n, first))| format!("mode {m} flags {f:#x}: {n} (first {first})")).collect()
    }

    /// The unfilled textures by reason: (reason, count, first one).
    pub fn unfilled(&self) -> Vec<(&'static str, u64, String)> {
        let mut v: Vec<_> = self.unfilled.iter().map(|(&k, (n, s))| (k, *n, s.clone())).collect();
        v.sort_by_key(|x| std::cmp::Reverse(x.1));
        v
    }

    /// Records the fill of `img` from title memory into `tape`; `use_value`: the timeline value of
    /// the submission that carries the tape (its staging goes back after it). False when the
    /// texture has no contents in title memory or its shape gives no runs (counted).
    pub fn fill(&mut self, g: &Gpu, tape: &mut Tape, img: &Image, use_value: u64) -> Filled {
        let info = &img.info;
        let Source::TitleMemory { address, .. } = info.source else {
            self.stats.no_contents += 1;
            let why = match info.source {
                Source::None(w) => w,
                _ => "host copy only",
            };
            self.note(why, info);
            return Filled::Never;
        };
        if img.depth {
            // Depth contents come from the GPU's own writes (the title clears or draws them).
            self.stats.depth_skipped += 1;
            return Filled::Never;
        }
        if info.contents_bytes == 0 || matches!(info.tiling, Tiling::Unknown(_)) {
            self.stats.no_contents += 1;
            self.note(if info.contents_bytes == 0 { "no contents bytes" } else { "unknown tiling" }, info);
            return Filled::Never;
        }
        let t0 = std::time::Instant::now();
        let runs = self.runs(g, info);
        self.stats.runs_us += t0.elapsed().as_micros() as u64;
        let Some((runs, count)) = runs else {
            self.note("no detile runs for its shape", info);
            return Filled::Never;
        };
        if let Tiling::Xor(mode) = info.tiling {
            let e = self.xor_filled.entry((mode, info.desc.flags)).or_insert((0, String::new()));
            e.0 += 1;
            if e.1.is_empty() {
                e.1 = format!("{}x{}x{} fmt {} mips {}", info.width, info.height, info.layers.max(info.depth), info.format, info.mips);
            }
        }
        let t1 = std::time::Instant::now();
        let got = self.pool.alloc(g, info.contents_bytes, use_value, &mut self.stats);
        self.stats.staging_us += t1.elapsed().as_micros() as u64;
        let Some((staging, sbuf, saddr, soff)) = got else {
            // Put off, not dropped: the caller tries it again at a later submission.
            self.stats.later += 1;
            return Filled::Later;
        };
        let src = g.mem.device_bias() + address;
        let mut push = [0u8; 28];
        push[0..8].copy_from_slice(&src.to_le_bytes());
        push[8..16].copy_from_slice(&saddr.to_le_bytes());
        push[16..24].copy_from_slice(&runs.to_le_bytes());
        push[24..28].copy_from_slice(&count.to_le_bytes());
        type S = vk::PipelineStageFlags2;
        type A = vk::AccessFlags2;
        // Title memory as the GPU last wrote it (a copy into it in an earlier submission).
        tape.barrier(&[MemBarrier { src_stage: S::ALL_COMMANDS, src_access: A::MEMORY_WRITE, dst_stage: S::COMPUTE_SHADER, dst_access: A::SHADER_STORAGE_READ }], &[]);
        tape.op(Op::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline: self.pipeline });
        tape.push_constants(self.layout, 0, &push);
        tape.op(Op::Dispatch { x: count.div_ceil(64), y: 1, z: 1 });
        tape.barrier(&[MemBarrier { src_stage: S::COMPUTE_SHADER, src_access: A::SHADER_STORAGE_WRITE, dst_stage: S::COPY, dst_access: A::TRANSFER_READ }], &[]);
        // The title's levels the image holds (its level 0 is the title's `img.base`).
        let regions: Vec<vk::BufferImageCopy> = info
            .subresources
            .iter()
            .filter(|s| s.mip >= img.base && s.mip - img.base < img.mips)
            .map(|s| {
                let texels_per_row = s.row_bytes / info.element_bytes.max(1) * info.block.max(1);
                vk::BufferImageCopy {
                    buffer_offset: soff + s.offset,
                    buffer_row_length: texels_per_row,
                    buffer_image_height: s.rows * info.block.max(1),
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: s.mip - img.base, base_array_layer: s.layer, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: s.width, height: s.height, depth: s.depth },
                }
            })
            .collect();
        tape.copy_to_image(sbuf, img.image, &regions);
        // Reads and writes after it (a second fill of the same image in one setup writes after
        // this one: write after write, found by sync validation in xr17).
        tape.barrier(&[MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: S::ALL_COMMANDS, dst_access: A::MEMORY_READ | A::MEMORY_WRITE }], &[]);
        self.stats.fills += 1;
        self.stats.bytes += info.contents_bytes;
        self.staging.push(use_value, staging);
        Filled::Done
    }

    /// Frees the staging buffers whose fills the GPU completed.
    pub fn completed(&mut self, g: &Gpu, done: u64) {
        let pool = &mut self.pool;
        self.staging.drain(done, |b| pool.release(g, b));
        pool.completed(g, done);
        self.stats.staging_blocks = staging_blocks();
    }
}

/// A fill's staging bytes: in a ring block (given back with the block), or a buffer of its own.
enum Staged {
    Ring,
    Own(Buffer),
}

/// Staging for fills: a ring of 256 MiB device-local blocks (the policy: staging.rs). One
/// allocation per block, O(1) per fill: per-fill allocations and then a first-fit list held the
/// renderer's thread (xr47, xr50). Bounded and trimmed: the ring grew to 12 blocks in a load
/// burst and kept them (3 GiB of card memory, xr56).
struct StagingPool {
    ring: crate::staging::Ring,
    blocks: Vec<Option<Buffer>>,
    /// The renderer's timeline: waited on when the ring is at its bound.
    timeline: vk::Semaphore,
}

const STAGING_BLOCK: u64 = 256 << 20;
static STAGING_BLOCKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Staging ring blocks alive.
pub fn staging_blocks() -> u64 {
    STAGING_BLOCKS.load(std::sync::atomic::Ordering::Relaxed)
}
const STAGING_SHARED_MAX: u64 = 64 << 20;
const STAGING_ALIGN: u64 = 256;

impl StagingPool {
    fn new() -> StagingPool {
        StagingPool { ring: crate::staging::Ring::new(STAGING_BLOCK), blocks: Vec::new(), timeline: vk::Semaphore::null() }
    }

    /// `bytes` of device-local staging for a fill in the submission of timeline value
    /// `use_value`: (what to give back after it, buffer, device address, offset).
    fn alloc(&mut self, g: &Gpu, bytes: u64, use_value: u64, stats: &mut FillStats) -> Option<(Staged, vk::Buffer, u64, u64)> {
        use crate::staging::Take;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
        if bytes > STAGING_SHARED_MAX {
            let b = g.buffer(umem::budget::Account::Staging, bytes, usage, Place::Device).ok()?;
            let (buf, addr) = (b.buf, b.addr);
            return Some((Staged::Own(b), buf, addr, 0));
        }
        let take = bytes.next_multiple_of(STAGING_ALIGN);
        loop {
            match self.ring.take(take, use_value) {
                Take::At { block, offset } => {
                    let b = self.blocks.get(block)?.as_ref()?;
                    return Some((Staged::Ring, b.buf, b.addr + offset, offset));
                }
                Take::New => {
                    let buf = match g.buffer(umem::budget::Account::Staging, STAGING_BLOCK, usage, Place::Device) {
                        Ok(b) => b,
                        // The card has no room for a block: the oldest submitted reader of a block
                        // is waited for, as at the bound; with none, the fill is put off.
                        Err(_) => {
                            let value = self.ring.refused(use_value)?;
                            stats.staging_refused_waits += 1;
                            if !self.wait(g, value, stats) {
                                stats.staging_wait_failed += 1;
                                return None;
                            }
                            self.completed(g, value);
                            continue;
                        }
                    };
                    let (b, addr) = (buf.buf, buf.addr);
                    let k = self.ring.added(take, use_value);
                    if self.blocks.len() <= k {
                        self.blocks.resize_with(k + 1, || None);
                    }
                    self.blocks[k] = Some(buf);
                    STAGING_BLOCKS.store(self.ring.blocks() as u64, std::sync::atomic::Ordering::Relaxed);
                    return Some((Staged::Ring, b, addr, 0));
                }
                // The ring is at its bound: the GPU finishes the oldest submission that reads a
                // block (it is submitted: the wait ends), rather than more card memory taken.
                Take::Wait(value) => {
                    if !self.wait(g, value, stats) {
                        // (No timeline, a lost device or a GPU 5 s behind: said by the count; a
                        // block is made so that the fill is not dropped.)
                        stats.staging_wait_failed += 1;
                        let buf = g.buffer(umem::budget::Account::Staging, STAGING_BLOCK, usage, Place::Device).ok()?;
                        let (b, addr) = (buf.buf, buf.addr);
                        let k = self.ring.added(take, use_value);
                        if self.blocks.len() <= k {
                            self.blocks.resize_with(k + 1, || None);
                        }
                        self.blocks[k] = Some(buf);
                        STAGING_BLOCKS.store(self.ring.blocks() as u64, std::sync::atomic::Ordering::Relaxed);
                        return Some((Staged::Ring, b, addr, 0));
                    }
                    self.completed(g, value);
                }
            }
        }
    }

    /// Waits (at most 5 s) for the GPU to complete the submission of timeline value `value`.
    fn wait(&self, g: &Gpu, value: u64, stats: &mut FillStats) -> bool {
        let t0 = std::time::Instant::now();
        let waited = self.timeline != vk::Semaphore::null() && {
            let (sems, vals) = ([self.timeline], [value]);
            let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
            // SAFETY: a wait on a live timeline for a value already submitted.
            unsafe { g.dev.wait_semaphores(&info, 5_000_000_000) }.is_ok()
        };
        stats.staging_waits += 1;
        stats.staging_wait_us += t0.elapsed().as_micros() as u64;
        waited
    }

    /// The GPU completed the submissions up to `done`: idle blocks go back to the device.
    fn completed(&mut self, g: &Gpu, done: u64) {
        for k in self.ring.completed(done) {
            if let Some(b) = self.blocks.get_mut(k).and_then(Option::take) {
                g.destroy(b);
            }
        }
        STAGING_BLOCKS.store(self.ring.blocks() as u64, std::sync::atomic::Ordering::Relaxed);
    }

    /// Gives a fill's own staging buffer back (its fill completed).
    fn release(&mut self, g: &Gpu, s: Staged) {
        if let Staged::Own(b) = s {
            g.destroy(b);
        }
    }
}
