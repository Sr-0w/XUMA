//! Frame dumps (debug, `XUMA_DUMP_DIR`): every `XUMA_DUMP_EVERY` seconds (default 10), at a
//! Present, each render target the frame's lists used and each texture its barriers named (the
//! images compute passes write), in first-use order, and the presented
//! image are read back and written as PNG, with per-channel statistics (minimum, maximum, mean,
//! NaN and infinite counts) in `index.txt`. For checking each stage of a frame: geometry,
//! materials, lighting, post-processing.
//!
//! Display mapping: normalized formats as they are; float and integer formats scaled per channel
//! from their finite minimum to maximum; NaN pixels magenta, infinite ones cyan. Alpha is in the
//! statistics, not the picture.

use std::io::Write as _;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ash::vk;

use crate::gpu::{Gpu, Place};

/// One image the frame drew into: the subresource the target view names.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Shot {
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub mip: u32,
    pub layer: u32,
    pub depth: bool,
    pub resource: u64,
}

pub struct Dumper {
    dir: PathBuf,
    every: Duration,
    last: Instant,
    count: u32,
    /// The current frame's targets, in first-use order.
    pub frame: Vec<Shot>,
    /// Textures filled from title memory to check at the next dump (their raw bytes: the share
    /// of all-zero 16-byte words).
    pub textures: Vec<Shot>,
}

/// At most this many targets per dump (the first used).
const MAX_SHOTS: usize = 120;

impl Dumper {
    pub fn from_env() -> Option<Dumper> {
        let dir = PathBuf::from(std::env::var_os("XUMA_DUMP_DIR")?);
        let every = std::env::var("XUMA_DUMP_EVERY").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(10.0);
        let _ = std::fs::create_dir_all(&dir);
        Some(Dumper { dir, every: Duration::from_secs_f64(every.max(0.5)), last: Instant::now(), count: 0, frame: Vec::new(), textures: Vec::new() })
    }

    /// A target the frame uses (kept once, in first-use order).
    pub fn note(&mut self, s: Shot) {
        if self.frame.len() < MAX_SHOTS && !self.frame.iter().any(|f| f.image == s.image && f.mip == s.mip && f.layer == s.layer) {
            self.frame.push(s);
        }
    }

    pub fn due(&self) -> bool {
        self.last.elapsed() >= self.every
    }

    /// Reads back the frame's targets and `present` after everything submitted so far, writes
    /// them, and starts the next frame's list. Waits for the queue (debug only).
    pub fn dump(&mut self, g: &Gpu, queue: vk::Queue, pool: vk::CommandPool, present: Option<Shot>) {
        self.last = Instant::now();
        self.count += 1;
        let mut shots = std::mem::take(&mut self.frame);
        shots.extend(present);
        let stamp = self.count;
        let mut index = String::new();
        let mut jobs = Vec::new();
        for (k, s) in shots.iter().enumerate() {
            let Some(bpp) = texel_bytes(s.format, s.depth) else {
                index.push_str(&format!("{stamp:04}-{k:02} resource {:#x} {:?} {}x{}: format not read back\n", s.resource, s.format, s.extent.width, s.extent.height));
                continue;
            };
            let size = u64::from(s.extent.width) * u64::from(s.extent.height) * u64::from(bpp);
            let Ok(b) = g.buffer(umem::budget::Account::Other("xuma frame dump"), size.max(4), vk::BufferUsageFlags::TRANSFER_DST, Place::Upload) else { continue };
            jobs.push((k, *s, b));
        }
        // SAFETY: one command buffer recorded, submitted and waited for on this thread; the images
        // are alive (the frame's targets); the buffers are this dump's.
        unsafe {
            let Ok(cbs) = g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) else { return };
            let cb = cbs[0];
            let _ = g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
            let b = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::COPY).dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b)));
            for (_, s, buf) in &jobs {
                let aspect = if s.depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
                let region = vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: s.mip, base_array_layer: s.layer, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: s.extent.width, height: s.extent.height, depth: 1 },
                };
                g.dev.cmd_copy_image_to_buffer(cb, s.image, vk::ImageLayout::GENERAL, buf.buf, &[region]);
            }
            let b = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COPY).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ);
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b)));
            let _ = g.dev.end_command_buffer(cb);
            let si = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
            if g.dev.queue_submit(queue, &[si], vk::Fence::null()).is_ok() {
                let _ = g.dev.queue_wait_idle(queue);
            }
            g.dev.free_command_buffers(pool, &[cb]);
        }
        for (k, s, buf) in jobs {
            let n = (s.extent.width * s.extent.height) as usize;
            let bpp = texel_bytes(s.format, s.depth).unwrap_or(4) as usize;
            // SAFETY: the buffer is mapped, `n * bpp` bytes, written by the copy the queue finished.
            let bytes = unsafe { std::slice::from_raw_parts(buf.ptr, n * bpp) }.to_vec();
            g.destroy(buf);
            let is_present = present.is_some_and(|p| p == s) && k == shots.len() - 1;
            let name = format!("{stamp:04}-{k:02}{}-{:x}-{:?}-{}x{}", if is_present { "-present" } else { "" }, s.resource, s.format, s.extent.width, s.extent.height).replace(' ', "");
            let (rgb, stats) = picture(&bytes, s.format, s.depth, n);
            let _ = write_png(&self.dir.join(format!("{name}.png")), s.extent.width, s.extent.height, &rgb);
            index.push_str(&format!("{name}: {stats}\n"));
        }
        index.push_str(&self.texture_check(g, queue, pool, stamp));
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(self.dir.join("index.txt")) {
            let _ = f.write_all(index.as_bytes());
        }
    }

    /// Reads back the chosen mip of the textures in [`Dumper::textures`] and says, per texture, the share
    /// of its 16-byte words that are all zero (an empty texture: its contents never arrived).
    fn texture_check(&mut self, g: &Gpu, queue: vk::Queue, pool: vk::CommandPool, stamp: u32) -> String {
        let texs = std::mem::take(&mut self.textures);
        let mut jobs = Vec::new();
        for s in &texs {
            let size = match block_bytes(s.format) {
                Some(b) => u64::from(s.extent.width.div_ceil(4)) * u64::from(s.extent.height.div_ceil(4)) * u64::from(b),
                None => match texel_bytes(s.format, s.depth) {
                    Some(b) => u64::from(s.extent.width) * u64::from(s.extent.height) * u64::from(b),
                    None => continue,
                },
            };
            if let Ok(b) = g.buffer(umem::budget::Account::Other("xuma frame dump"), size.max(16), vk::BufferUsageFlags::TRANSFER_DST, Place::Upload) {
                jobs.push((*s, b, size));
            }
        }
        // SAFETY: as in `dump`.
        unsafe {
            let Ok(cbs) = g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) else { return String::new() };
            let cb = cbs[0];
            let _ = g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
            let b = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::COPY).dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b)));
            for (s, buf, _) in &jobs {
                let region = vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: if s.depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR }, mip_level: s.mip, base_array_layer: 0, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: s.extent.width, height: s.extent.height, depth: 1 },
                };
                g.dev.cmd_copy_image_to_buffer(cb, s.image, vk::ImageLayout::GENERAL, buf.buf, &[region]);
            }
            let b = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COPY).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ);
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b)));
            let _ = g.dev.end_command_buffer(cb);
            let si = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb));
            if g.dev.queue_submit(queue, &[si], vk::Fence::null()).is_ok() {
                let _ = g.dev.queue_wait_idle(queue);
            }
            g.dev.free_command_buffers(pool, &[cb]);
        }
        let mut out = String::new();
        let (mut empty, mut total) = (0, 0);
        for (s, buf, size) in jobs {
            // SAFETY: mapped, `size` bytes written by the finished copy.
            let bytes = unsafe { std::slice::from_raw_parts(buf.ptr, size as usize) };
            let words = bytes.chunks_exact(16).count().max(1);
            let zero = bytes.chunks_exact(16).filter(|w| w.iter().all(|&b| b == 0)).count();
            g.destroy(buf);
            total += 1;
            if zero == words {
                empty += 1;
            }
            out.push_str(&format!("{stamp:04}-tex {:#x} {:?} mip {} {}x{}: zero words {:.1}%\n", s.resource, s.format, s.mip, s.extent.width, s.extent.height, 100.0 * zero as f64 / words as f64));
        }
        out.push_str(&format!("{stamp:04}-tex summary: {empty} of {total} sampled textures entirely zero\n"));
        out
    }
}

/// Bytes per texel read back (the depth aspect alone for depth formats); `None` for formats this
/// dump does not decode.
/// Bytes per 4x4 block of a block-compressed format.
fn block_bytes(f: vk::Format) -> Option<u32> {
    use vk::Format as F;
    Some(match f {
        F::BC1_RGB_UNORM_BLOCK | F::BC1_RGB_SRGB_BLOCK | F::BC1_RGBA_UNORM_BLOCK | F::BC1_RGBA_SRGB_BLOCK | F::BC4_UNORM_BLOCK | F::BC4_SNORM_BLOCK => 8,
        F::BC2_UNORM_BLOCK | F::BC2_SRGB_BLOCK | F::BC3_UNORM_BLOCK | F::BC3_SRGB_BLOCK | F::BC5_UNORM_BLOCK | F::BC5_SNORM_BLOCK | F::BC6H_UFLOAT_BLOCK | F::BC6H_SFLOAT_BLOCK | F::BC7_UNORM_BLOCK | F::BC7_SRGB_BLOCK => 16,
        _ => return None,
    })
}

fn texel_bytes(f: vk::Format, depth: bool) -> Option<u32> {
    use vk::Format as F;
    if depth {
        return match f {
            F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT | F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT => Some(4),
            F::D16_UNORM | F::D16_UNORM_S8_UINT => Some(2),
            _ => None,
        };
    }
    Some(match f {
        F::R8_UNORM | F::R8_UINT | F::R8_SNORM => 1,
        F::R8G8_UNORM | F::R8G8_UINT | F::R16_SFLOAT | F::R16_UNORM | F::R16_UINT => 2,
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB | F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32 | F::B10G11R11_UFLOAT_PACK32 | F::E5B9G9R9_UFLOAT_PACK32 | F::R16G16_SFLOAT | F::R16G16_UNORM | F::R32_SFLOAT | F::R32_UINT | F::R8G8B8A8_UINT | F::R16G16_UINT | F::R8G8B8A8_SNORM => 4,
        F::R16G16B16A16_SFLOAT | F::R16G16B16A16_UNORM | F::R32G32_SFLOAT | F::R32G32_UINT | F::R16G16B16A16_UINT => 8,
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT => 16,
        _ => return None,
    })
}

fn half(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = f32::from(h & 0x3ff);
    match e {
        0 => s * m * 2f32.powi(-24),
        31 => {
            if m == 0.0 {
                s * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * 2f32.powi(i32::from(e) - 15),
    }
}

/// An unsigned float of `mbits` mantissa and 5 exponent bits (R11G11B10).
fn small_float(v: u32, mbits: u32) -> f32 {
    let e = (v >> mbits) & 0x1f;
    let m = (v & ((1 << mbits) - 1)) as f32;
    let scale = (1u32 << mbits) as f32;
    match e {
        0 => m / scale * 2f32.powi(-14),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m / scale) * 2f32.powi(e as i32 - 15),
    }
}

/// The texel's channels (up to four) and how many there are; `normalized`: already in 0..1.
fn texel(b: &[u8], f: vk::Format, depth: bool) -> ([f32; 4], usize, bool) {
    use vk::Format as F;
    let u8n = |i: usize| f32::from(b[i]) / 255.0;
    let u16_ = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let u32_ = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let f32_ = |i: usize| f32::from_bits(u32_(i));
    if depth {
        return match f {
            F::D16_UNORM | F::D16_UNORM_S8_UINT => ([f32::from(u16_(0)) / 65535.0, 0.0, 0.0, 0.0], 1, false),
            F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT => ([(u32_(0) & 0xFF_FFFF) as f32 / 16_777_215.0, 0.0, 0.0, 0.0], 1, false),
            _ => ([f32_(0), 0.0, 0.0, 0.0], 1, false),
        };
    }
    match f {
        F::R8_UNORM => ([u8n(0), 0.0, 0.0, 0.0], 1, true),
        F::R8_SNORM => ([f32::from(b[0] as i8) / 127.0, 0.0, 0.0, 0.0], 1, false),
        F::R8_UINT => ([f32::from(b[0]), 0.0, 0.0, 0.0], 1, false),
        F::R8G8_UNORM => ([u8n(0), u8n(1), 0.0, 0.0], 2, true),
        F::R8G8_UINT => ([f32::from(b[0]), f32::from(b[1]), 0.0, 0.0], 2, false),
        F::R16_SFLOAT => ([half(u16_(0)), 0.0, 0.0, 0.0], 1, false),
        F::R16_UNORM => ([f32::from(u16_(0)) / 65535.0, 0.0, 0.0, 0.0], 1, true),
        F::R16_UINT => ([f32::from(u16_(0)), 0.0, 0.0, 0.0], 1, false),
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB => ([u8n(0), u8n(1), u8n(2), u8n(3)], 4, true),
        F::R8G8B8A8_SNORM => ([f32::from(b[0] as i8) / 127.0, f32::from(b[1] as i8) / 127.0, f32::from(b[2] as i8) / 127.0, f32::from(b[3] as i8) / 127.0], 4, false),
        F::R8G8B8A8_UINT => ([f32::from(b[0]), f32::from(b[1]), f32::from(b[2]), f32::from(b[3])], 4, false),
        F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB => ([u8n(2), u8n(1), u8n(0), u8n(3)], 4, true),
        F::A2B10G10R10_UNORM_PACK32 => {
            let v = u32_(0);
            ([(v & 1023) as f32 / 1023.0, ((v >> 10) & 1023) as f32 / 1023.0, ((v >> 20) & 1023) as f32 / 1023.0, (v >> 30) as f32 / 3.0], 4, true)
        }
        F::A2R10G10B10_UNORM_PACK32 => {
            let v = u32_(0);
            ([((v >> 20) & 1023) as f32 / 1023.0, ((v >> 10) & 1023) as f32 / 1023.0, (v & 1023) as f32 / 1023.0, (v >> 30) as f32 / 3.0], 4, true)
        }
        F::B10G11R11_UFLOAT_PACK32 => {
            let v = u32_(0);
            ([small_float(v & 0x7ff, 6), small_float((v >> 11) & 0x7ff, 6), small_float(v >> 22, 5), 1.0], 3, false)
        }
        F::E5B9G9R9_UFLOAT_PACK32 => {
            let v = u32_(0);
            let e = 2f32.powi((v >> 27) as i32 - 15 - 9);
            ([(v & 511) as f32 * e, ((v >> 9) & 511) as f32 * e, ((v >> 18) & 511) as f32 * e, 1.0], 3, false)
        }
        F::R16G16_SFLOAT => ([half(u16_(0)), half(u16_(2)), 0.0, 0.0], 2, false),
        F::R16G16_UNORM => ([f32::from(u16_(0)) / 65535.0, f32::from(u16_(2)) / 65535.0, 0.0, 0.0], 2, true),
        F::R16G16_UINT => ([f32::from(u16_(0)), f32::from(u16_(2)), 0.0, 0.0], 2, false),
        F::R32_SFLOAT => ([f32_(0), 0.0, 0.0, 0.0], 1, false),
        F::R32_UINT => ([u32_(0) as f32, 0.0, 0.0, 0.0], 1, false),
        F::R16G16B16A16_SFLOAT => ([half(u16_(0)), half(u16_(2)), half(u16_(4)), half(u16_(6))], 4, false),
        F::R16G16B16A16_UNORM => ([f32::from(u16_(0)) / 65535.0, f32::from(u16_(2)) / 65535.0, f32::from(u16_(4)) / 65535.0, f32::from(u16_(6)) / 65535.0], 4, true),
        F::R16G16B16A16_UINT => ([f32::from(u16_(0)), f32::from(u16_(2)), f32::from(u16_(4)), f32::from(u16_(6))], 4, false),
        F::R32G32_SFLOAT => ([f32_(0), f32_(4), 0.0, 0.0], 2, false),
        F::R32G32_UINT => ([u32_(0) as f32, u32_(4) as f32, 0.0, 0.0], 2, false),
        F::R32G32B32A32_SFLOAT => ([f32_(0), f32_(4), f32_(8), f32_(12)], 4, false),
        F::R32G32B32A32_UINT => ([u32_(0) as f32, u32_(4) as f32, u32_(8) as f32, u32_(12) as f32], 4, false),
        _ => ([0.0; 4], 1, true),
    }
}

/// The picture (RGB8) and the statistics line.
fn picture(bytes: &[u8], f: vk::Format, depth: bool, n: usize) -> (Vec<u8>, String) {
    let bpp = texel_bytes(f, depth).unwrap_or(4) as usize;
    let mut lo = [f32::INFINITY; 4];
    let mut hi = [f32::NEG_INFINITY; 4];
    let mut sum = [0f64; 4];
    let (mut nan, mut inf) = (0u64, 0u64);
    let mut channels = 1;
    let mut normalized = true;
    let mut values = Vec::with_capacity(n);
    for i in 0..n {
        let (v, c, norm) = texel(&bytes[i * bpp..(i + 1) * bpp], f, depth);
        channels = c;
        normalized = norm;
        for (k, &x) in v.iter().enumerate().take(c) {
            if x.is_nan() {
                nan += 1;
            } else if x.is_infinite() {
                inf += 1;
            } else {
                lo[k] = lo[k].min(x);
                hi[k] = hi[k].max(x);
                sum[k] += f64::from(x);
            }
        }
        values.push(v);
    }
    let mut rgb = Vec::with_capacity(n * 3);
    for v in &values {
        let bad = v[..channels].iter().find(|x| !x.is_finite());
        if let Some(x) = bad {
            rgb.extend_from_slice(if x.is_nan() { &[255, 0, 255] } else { &[0, 255, 255] });
            continue;
        }
        let shown = |k: usize| -> u8 {
            let x = if normalized {
                v[k]
            } else if hi[k] > lo[k] {
                (v[k] - lo[k]) / (hi[k] - lo[k])
            } else {
                0.0
            };
            (x.clamp(0.0, 1.0) * 255.0).round() as u8
        };
        match channels {
            1 => {
                let g = shown(0);
                rgb.extend_from_slice(&[g, g, g]);
            }
            2 => rgb.extend_from_slice(&[shown(0), shown(1), 0]),
            _ => rgb.extend_from_slice(&[shown(0), shown(1), shown(2)]),
        }
    }
    let mut stats = String::new();
    for k in 0..channels {
        let mean = sum[k] / n.max(1) as f64;
        stats.push_str(&format!("c{k} [{:.4}, {:.4}] mean {:.4}; ", lo[k], hi[k], mean));
    }
    stats.push_str(&format!("nan {nan} inf {inf}"));
    (rgb, stats)
}

fn write_png(path: &std::path::Path, w: u32, h: u32, rgb: &[u8]) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| e.to_string())?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(rgb).map_err(|e| e.to_string())
}
