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

/// A texture shape's runs: everything the layout is made from.
type RunsKey = (u32, u32, u32, u32, u32, u32, u32, u32, u32);

fn runs_key(i: &TextureInfo) -> RunsKey {
    (i.dimensions, i.width, i.height, i.depth, i.layers, i.mips, i.format, i.swizzle.unwrap_or(u32::MAX), i.samples)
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
}

pub struct Fills {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    runs: HashMap<RunsKey, (Buffer, u32), BuildHasherDefault<Fx>>,
    staging: RetireQueue<Staged>,
    pool: StagingPool,
    pub stats: FillStats,
    /// Textures left unfilled by reason: count and the first one's shape.
    unfilled: HashMap<&'static str, (u64, String)>,
    /// XOR-mode textures filled, by (mode, resource flags): count and the first one's shape.
    xor_filled: HashMap<(u32, u32), (u64, String)>,
}

impl Fills {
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
            Ok(Self { pipeline, layout, runs: HashMap::default(), staging: RetireQueue::new(), pool: StagingPool::default(), stats: FillStats::default(), unfilled: HashMap::new(), xor_filled: HashMap::new() })
        }
    }

    /// The device runs of `info`'s shape (made once): packed `(tiled | words << 40, linear)`.
    fn runs(&mut self, g: &Gpu, info: &TextureInfo) -> Option<(u64, u32)> {
        let key = runs_key(info);
        if let Some((b, n)) = self.runs.get(&key) {
            return Some((b.addr, *n));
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
        let b = g.buffer(umem::budget::Account::Staging, bytes, vk::BufferUsageFlags::STORAGE_BUFFER, Place::Upload).ok()?;
        // SAFETY: a mapped buffer of `bytes` bytes, not yet read by the GPU.
        unsafe { b.write(0, std::slice::from_raw_parts(packed.as_ptr().cast::<u8>(), bytes as usize)) };
        let addr = b.addr;
        self.runs.insert(key, (b, n));
        self.stats.runs_shapes += 1;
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
    pub fn fill(&mut self, g: &Gpu, tape: &mut Tape, img: &Image, use_value: u64) -> bool {
        let info = &img.info;
        let Source::TitleMemory { address, .. } = info.source else {
            self.stats.no_contents += 1;
            let why = match info.source {
                Source::None(w) => w,
                _ => "host copy only",
            };
            self.note(why, info);
            return false;
        };
        if img.depth {
            // Depth contents come from the GPU's own writes (the title clears or draws them).
            self.stats.depth_skipped += 1;
            return false;
        }
        if info.contents_bytes == 0 || matches!(info.tiling, Tiling::Unknown(_)) {
            self.stats.no_contents += 1;
            self.note(if info.contents_bytes == 0 { "no contents bytes" } else { "unknown tiling" }, info);
            return false;
        }
        let t0 = std::time::Instant::now();
        let runs = self.runs(g, info);
        self.stats.runs_us += t0.elapsed().as_micros() as u64;
        let Some((runs, count)) = runs else { return false };
        if let Tiling::Xor(mode) = info.tiling {
            let e = self.xor_filled.entry((mode, info.desc.flags)).or_insert((0, String::new()));
            e.0 += 1;
            if e.1.is_empty() {
                e.1 = format!("{}x{}x{} fmt {} mips {}", info.width, info.height, info.layers.max(info.depth), info.format, info.mips);
            }
        }
        let t1 = std::time::Instant::now();
        let got = self.pool.alloc(g, info.contents_bytes);
        self.stats.staging_us += t1.elapsed().as_micros() as u64;
        let Some((staging, sbuf, saddr, soff)) = got else {
            self.stats.no_contents += 1;
            return false;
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
        let regions: Vec<vk::BufferImageCopy> = info
            .subresources
            .iter()
            .map(|s| {
                let texels_per_row = s.row_bytes / info.element_bytes.max(1) * info.block.max(1);
                vk::BufferImageCopy {
                    buffer_offset: soff + s.offset,
                    buffer_row_length: texels_per_row,
                    buffer_image_height: s.rows * info.block.max(1),
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: s.mip, base_array_layer: s.layer, layer_count: 1 },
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
        true
    }

    /// Frees the staging buffers whose fills the GPU completed.
    pub fn completed(&mut self, g: &Gpu, done: u64) {
        let pool = &mut self.pool;
        self.staging.drain(done, |b| pool.release(g, b));
    }
}

/// A fill's staging bytes: a range of a pool block, or a buffer of its own.
enum Staged {
    Pooled(usize, u64, u64),
    Own(Buffer),
}

/// Staging blocks for fills (one allocation per 256 MiB, not per fill: an allocation is a kernel
/// call, and the title fills thousands of textures; xr47 spent most of its front time there).
/// First fit per block (`rt::FreeList`); ranges given back once the GPU completed their fill.
#[derive(Default)]
struct StagingPool {
    blocks: Vec<Option<(Buffer, crate::rt::FreeList)>>,
}

const STAGING_BLOCK: u64 = 256 << 20;
const STAGING_SHARED_MAX: u64 = 64 << 20;
const STAGING_ALIGN: u64 = 256;

impl StagingPool {
    /// `bytes` of device-local staging: (what to give back, buffer, device address, offset).
    fn alloc(&mut self, g: &Gpu, bytes: u64) -> Option<(Staged, vk::Buffer, u64, u64)> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
        if bytes > STAGING_SHARED_MAX {
            let b = g.buffer(umem::budget::Account::Staging, bytes, usage, Place::Device).ok()?;
            let (buf, addr) = (b.buf, b.addr);
            return Some((Staged::Own(b), buf, addr, 0));
        }
        let take = bytes.next_multiple_of(STAGING_ALIGN);
        for (k, slot) in self.blocks.iter_mut().enumerate() {
            if let Some((b, list)) = slot {
                if let Some(at) = list.alloc(take) {
                    return Some((Staged::Pooled(k, at, take), b.buf, b.addr + at, at));
                }
            }
        }
        let b = g.buffer(umem::budget::Account::Staging, STAGING_BLOCK, usage, Place::Device).ok()?;
        let mut list = crate::rt::FreeList::new(STAGING_BLOCK);
        let at = list.alloc(take)?;
        let (buf, addr) = (b.buf, b.addr);
        let k = match self.blocks.iter().position(Option::is_none) {
            Some(k) => k,
            None => {
                self.blocks.push(None);
                self.blocks.len() - 1
            }
        };
        self.blocks[k] = Some((b, list));
        Some((Staged::Pooled(k, at, take), buf, addr + at, at))
    }

    /// Gives a fill's staging back (its fill completed); an empty block beyond the first goes.
    fn release(&mut self, g: &Gpu, s: Staged) {
        match s {
            Staged::Own(b) => g.destroy(b),
            Staged::Pooled(k, at, take) => {
                let Some(Some((_, list))) = self.blocks.get_mut(k) else { return };
                if !list.free(at, take) {
                    umem::loud::invariant("xuma-render: a fill's staging range given back twice", || format!("block {k}, at {at:#x}"));
                    return;
                }
                if list.is_empty() && self.blocks.iter().filter(|b| b.is_some()).count() > 1 {
                    if let Some((b, _)) = self.blocks[k].take() {
                        g.destroy(b);
                    }
                }
            }
        }
    }
}
