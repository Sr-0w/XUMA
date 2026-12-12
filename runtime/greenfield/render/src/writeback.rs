//! A texture the GPU wrote, written back into its title memory (CONTRACTS.md C1: on the console
//! the memory is the texture; here the texture is an image of ours and its title memory keeps
//! what it held before).
//!
//! The reverse of a fill (fill.rs), on the queue, in the title's order: the image's subresources
//! are copied into a linear staging buffer, then the detile pass runs with each run's two
//! offsets swapped (`shaders/detile.comp` copies words from `src + x` to `dst + y`: here from the
//! staging's linear offset to the title window's tiled offset). Bytes of the texture's
//! allocation that no run covers (padding) are left as they are.
//!
//! Nothing here decides *when*: a write-back is recorded only for a texture something is known to
//! read through its title memory (renderer/back.rs).

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use ash::vk;
use frame::texture::{TextureInfo, Tiling};

use crate::gpu::{Buffer, Gpu, Place};
use crate::retire::RetireQueue;
use crate::tape::{MemBarrier, Op, Tape};
use crate::views::Fx;

const DETILE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/detile.spv"));

/// A texture shape's runs: everything the layout is made from.
type RunsKey = (u32, u32, u32, u32, u32, u32, u32, u32);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WritebackStats {
    pub written_back: u64,
    pub bytes: u64,
    /// Rule 32: a texture that could not be written back (its shape gives no runs, no staging).
    pub refused: u64,
}

pub struct Writebacks {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    runs: HashMap<RunsKey, (Buffer, u32, Vec<u64>), BuildHasherDefault<Fx>>,
    staging: RetireQueue<Buffer>,
    pub stats: WritebackStats,
    pub first_refusal: Option<String>,
}

/// The packed runs of `all` ([`swapped_runs`]) whose title bytes meet a range of `part` (byte ranges
/// from the texture's start): the write-back of the bytes a CPU write is about to land on.
pub fn runs_meeting(all: &[u64], part: &[(u64, u64)]) -> Vec<u64> {
    all.chunks_exact(2)
        .filter(|r| {
            let (tiled, bytes) = (r[1], (r[0] >> 40) << 2);
            part.iter().any(|&(a, n)| a < tiled + bytes && tiled < a + n)
        })
        .flatten()
        .copied()
        .collect()
}

/// The runs of `info` for a write-back, packed for `detile.comp`: for each run of the fill
/// (tiled offset, linear offset, bytes), `(linear | words << 40, tiled)`. `Err`: why the shape
/// cannot be written back.
pub fn swapped_runs(info: &TextureInfo) -> Result<Vec<u64>, &'static str> {
    if matches!(info.tiling, Tiling::Unknown(_)) {
        return Err("unknown tiling");
    }
    if info.samples > 1 {
        return Err("multisampled");
    }
    let runs = info.detile_runs().map_err(|_| "no address equation for the layout")?;
    let mut packed = Vec::with_capacity(runs.len() * 2);
    for [tiled, linear, len] in runs {
        if linear >= 1 << 40 || len >> 2 >= 1 << 24 || tiled % 4 != 0 || linear % 4 != 0 || len % 4 != 0 {
            return Err("a run off four bytes or past the packing");
        }
        packed.push(linear | (len >> 2) << 40);
        packed.push(tiled);
    }
    Ok(packed)
}

impl Writebacks {
    pub fn new(g: &Gpu) -> Result<Self, String> {
        let words: Vec<u32> = DETILE_SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // SAFETY: object creation on a live device; the module goes once the pipeline is made.
        unsafe {
            let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).offset(0).size(28)];
            let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None).map_err(|e| format!("write-back layout: {e}"))?;
            let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(|e| format!("write-back module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let r = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None);
            g.dev.destroy_shader_module(module, None);
            let pipeline = r.map_err(|(_, e)| format!("write-back pipeline: {e}"))?[0];
            Ok(Self { pipeline, layout, runs: HashMap::default(), staging: RetireQueue::new(), stats: WritebackStats::default(), first_refusal: None })
        }
    }

    fn refuse(&mut self, why: &str, info: &TextureInfo) -> bool {
        self.stats.refused += 1;
        self.first_refusal.get_or_insert_with(|| format!("{why}: {}x{}x{} fmt {} mips {} tiling {:?}", info.width, info.height, info.layers.max(info.depth), info.format, info.mips, info.tiling));
        false
    }

    /// Records the write-back of `image` (every level and layer `info` has, colour) into title
    /// memory at `address`, laid out as `info` says; `use_value`: the timeline value of the
    /// submission that carries the tape. False (counted) when it cannot be written back.
    pub fn record(&mut self, g: &Gpu, tape: &mut Tape, image: vk::Image, info: &TextureInfo, address: u64, use_value: u64) -> bool {
        self.record_part(g, tape, image, info, address, use_value, None)
    }

    /// [`Writebacks::record`] of only the runs that meet `part` (byte ranges of the texture's title
    /// memory, from its start): a CPU write about to land on some pages needs those bytes in title
    /// memory, not the whole texture. `None`: every run.
    #[allow(clippy::too_many_arguments)]
    pub fn record_part(&mut self, g: &Gpu, tape: &mut Tape, image: vk::Image, info: &TextureInfo, address: u64, use_value: u64, part: Option<&[(u64, u64)]>) -> bool {
        if info.contents_bytes == 0 || info.subresources.is_empty() {
            return self.refuse("no contents", info);
        }
        let key: RunsKey = (info.dimensions, info.width, info.height, info.depth, info.layers, info.mips, info.format, info.swizzle.unwrap_or(u32::MAX));
        if !self.runs.contains_key(&key) {
            let packed = match swapped_runs(info) {
                Ok(p) => p,
                Err(why) => return self.refuse(why, info),
            };
            let bytes = packed.len() as u64 * 8;
            let Ok(b) = g.buffer(umem::budget::Account::Staging, bytes.max(16), vk::BufferUsageFlags::STORAGE_BUFFER, Place::Upload) else {
                return self.refuse("no memory for the runs", info);
            };
            // SAFETY: a mapped buffer of at least `bytes` bytes, not yet read by the GPU.
            unsafe { b.write(0, std::slice::from_raw_parts(packed.as_ptr().cast::<u8>(), bytes as usize)) };
            self.runs.insert(key, (b, (packed.len() / 2) as u32, packed));
        }
        let (mut runs, mut count) = self.runs.get(&key).map(|(b, n, _)| (b.addr, *n)).expect("just made");
        // Only the runs that meet `part`, in a table of their own (retired with the staging).
        let mut part_table = None;
        if let Some(part) = part {
            let all = &self.runs[&key].2;
            let kept = runs_meeting(all, part);
            if kept.is_empty() {
                return true;
            }
            let bytes = kept.len() as u64 * 8;
            let Ok(b) = g.buffer(umem::budget::Account::Staging, bytes, vk::BufferUsageFlags::STORAGE_BUFFER, Place::Upload) else {
                return self.refuse("no memory for the runs", info);
            };
            // SAFETY: a mapped buffer of `bytes` bytes, not yet read by the GPU.
            unsafe { b.write(0, std::slice::from_raw_parts(kept.as_ptr().cast::<u8>(), bytes as usize)) };
            (runs, count) = (b.addr, (kept.len() / 2) as u32);
            part_table = Some(b);
        }
        let Ok(staging) = g.buffer(umem::budget::Account::Staging, info.contents_bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, Place::Device) else {
            return self.refuse("no staging memory", info);
        };
        type S = vk::PipelineStageFlags2;
        type A = vk::AccessFlags2;
        // The image as the work before wrote it.
        tape.barrier(&[MemBarrier { src_stage: S::ALL_COMMANDS, src_access: A::MEMORY_WRITE, dst_stage: S::COPY, dst_access: A::TRANSFER_READ | A::TRANSFER_WRITE }], &[]);
        let regions: Vec<vk::BufferImageCopy> = info
            .subresources
            .iter()
            .map(|s| vk::BufferImageCopy {
                buffer_offset: s.offset,
                buffer_row_length: s.row_bytes / info.element_bytes.max(1) * info.block.max(1),
                buffer_image_height: s.rows * info.block.max(1),
                image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: s.mip, base_array_layer: s.layer, layer_count: 1 },
                image_offset: vk::Offset3D::default(),
                image_extent: vk::Extent3D { width: s.width, height: s.height, depth: s.depth },
            })
            .collect();
        tape.copy_from_image(image, staging.buf, &regions);
        tape.barrier(&[MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: S::COMPUTE_SHADER, dst_access: A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE }], &[]);
        let dst = g.mem.device_bias() + address;
        let mut push = [0u8; 28];
        push[0..8].copy_from_slice(&staging.addr.to_le_bytes());
        push[8..16].copy_from_slice(&dst.to_le_bytes());
        push[16..24].copy_from_slice(&runs.to_le_bytes());
        push[24..28].copy_from_slice(&count.to_le_bytes());
        tape.op(Op::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline: self.pipeline });
        tape.push_constants(self.layout, 0, &push);
        tape.op(Op::Dispatch { x: count.div_ceil(64), y: 1, z: 1 });
        // Title memory as written, for everything after.
        tape.barrier(&[MemBarrier { src_stage: S::COMPUTE_SHADER, src_access: A::SHADER_STORAGE_WRITE, dst_stage: S::ALL_COMMANDS, dst_access: A::MEMORY_READ | A::MEMORY_WRITE }], &[]);
        self.stats.written_back += 1;
        self.stats.bytes += info.contents_bytes;
        self.staging.push(use_value, staging);
        if let Some(b) = part_table {
            self.staging.push(use_value, b);
        }
        true
    }

    /// Frees the staging buffers whose write-backs the GPU completed.
    pub fn completed(&mut self, g: &Gpu, done: u64) {
        self.staging.drain(done, |b| g.destroy(b));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::d3d::ResourceDesc;
    use frame::texture::TexKey;

    fn info(format: u32, layout: u32, mips: u16, layers: u16, flags: u32) -> TextureInfo {
        let d = ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 256, depth_or_array: layers, mips, format, samples: 1, quality: 0, layout, flags };
        TextureInfo::build(TexKey::Object(1), d, Some(0x10_0000), None, 0).unwrap()
    }

    /// Applied to a linear image of the texture, the swapped runs give back the tiled bytes the
    /// fill's runs read: a fill then a write-back is the identity on every byte a run covers, for
    /// the default swizzle, a render target's XOR mode, a chain with layers and a linear texture.
    #[test]
    fn a_write_back_is_the_fills_inverse() {
        for i in [info(41, 0, 1, 1, 4), info(28, 0x100 | 27, 1, 1, 1), info(28, 0, 5, 3, 4), info(16, 1, 1, 1, 4)] {
            let tiled_len = i.tiled_bytes.unwrap() as usize;
            let tiled: Vec<u8> = (0..tiled_len).map(|k| (k * 31 >> 3) as u8).collect();
            let linear = i.detile(&tiled).unwrap();
            let packed = swapped_runs(&i).unwrap();
            let mut back = vec![0xEEu8; tiled_len];
            let mut covered = vec![false; tiled_len];
            for r in packed.chunks_exact(2) {
                let (l, n, t) = ((r[0] & ((1 << 40) - 1)) as usize, ((r[0] >> 40) as usize) << 2, r[1] as usize);
                back[t..t + n].copy_from_slice(&linear[l..l + n]);
                covered[t..t + n].iter_mut().for_each(|c| *c = true);
            }
            let all = (0..tiled_len).all(|k| if covered[k] { back[k] == tiled[k] } else { back[k] == 0xEE });
            assert!(all, "{}x{} fmt {} tiling {:?}", i.width, i.height, i.format, i.tiling);
            assert!(covered.iter().filter(|c| **c).count() as u64 >= i.contents_bytes, "every texel is written");
        }
    }

    /// A partial write-back takes the runs whose title bytes meet the written pages, and only
    /// those; together the parts are the whole.
    #[test]
    fn a_partial_write_back_takes_the_runs_of_the_pages() {
        let i = info(28, 0, 1, 1, 0);
        let all = swapped_runs(&i).unwrap();
        let total = i.tiled_bytes.unwrap();
        assert_eq!(runs_meeting(&all, &[(0, total)]), all);
        assert!(runs_meeting(&all, &[(total, 0x1000)]).is_empty());
        let first = runs_meeting(&all, &[(0, 0x1000)]);
        assert!(!first.is_empty() && first.len() < all.len());
        assert!(first.chunks_exact(2).all(|r| r[1] < 0x1000));
        let rest = runs_meeting(&all, &[(0x1000, total - 0x1000)]);
        assert_eq!(first.len() + rest.len(), all.len(), "a run lies in one page or the other");
    }

    #[test]
    fn shapes_without_runs_are_refused() {
        let mut ms = info(28, 0, 1, 1, 1);
        ms.samples = 4;
        assert!(swapped_runs(&ms).is_err());
        let mut unknown = info(28, 0, 1, 1, 0);
        unknown.tiling = Tiling::Unknown(99);
        assert!(swapped_runs(&unknown).is_err());
    }
}
