//! Frame captures (xuma-debug, docs/xuma/xuma-debug.md; `XUMA_DUMP_DIR`): every
//! `XUMA_DUMP_EVERY` seconds (default 10), or when the control channel asks, at a Present: each
//! render target the frame's lists used and each texture its barriers named (the images compute
//! passes write), in first-use order, the presented image, and a sample of textures copied from
//! title memory. Written as PNG with per-channel statistics (minimum, maximum, mean, NaN and
//! infinite counts) in `index.txt`; the sampled textures as the share of their 16-byte words that
//! are zero.
//!
//! **Asynchronous** (xuma-debug principle 1): the copies are recorded into the Present's own
//! command buffer, on its timeline value; a worker thread waits for that value, decodes, encodes
//! and frees. The renderer's thread never waits for the GPU or encodes (the first version did both
//! and blocked it past the title's 10 s frame watchdog: xr41, xr45). A capture reads back at most
//! [`CAPTURE_BYTES`]; what does not fit is listed, not read.
//!
//! Display mapping: normalized formats as they are; float and integer formats scaled per channel
//! from their finite minimum to maximum; NaN pixels magenta, infinite ones cyan. Alpha is in the
//! statistics, not the picture.

use std::io::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ash::vk;

use crate::gpu::{Buffer, Gpu, Place};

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
    /// For a texture check: its title memory now (0 not looked at, 1 zeros, 2 data, 3 unreadable).
    pub title: u8,
    /// For a texture check: GPU copies into it and fills from title memory so far.
    pub copies_in: u32,
    pub fills: u32,
}

/// What a capture job is for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Target { present: bool },
    Texture,
}

struct Job {
    k: usize,
    shot: Shot,
    kind: Kind,
    buf: Buffer,
    size: u64,
}

/// A capture recorded into a submission, waiting for its timeline value.
pub struct Pending {
    stamp: u32,
    jobs: Vec<Job>,
    index: String,
}

pub struct Dumper {
    dir: PathBuf,
    every: Duration,
    last: Instant,
    count: u32,
    asked: bool,
    /// The current frame's targets, in first-use order.
    pub frame: Vec<Shot>,
    /// Textures filled from title memory to check at the next capture.
    pub textures: Vec<Shot>,
    /// The descriptor trace of the captured frame's draws (renderer diag.rs), written with it.
    pub trace: Vec<String>,
    worker: Option<std::sync::mpsc::Sender<(Pending, u64)>>,
}

/// At most this many targets per capture (the first used).
const MAX_SHOTS: usize = 120;
/// Bytes a capture reads back at most.
const CAPTURE_BYTES: u64 = 512 << 20;

impl Dumper {
    /// Periodic captures in `XUMA_DUMP_DIR`; or, with only `XUMA_DEBUG_DIR`, captures on request
    /// (control channel, first violation) in its `captures` directory.
    pub fn from_env() -> Option<Dumper> {
        let (dir, every) = match std::env::var_os("XUMA_DUMP_DIR") {
            Some(d) => (PathBuf::from(d), std::env::var("XUMA_DUMP_EVERY").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(10.0)),
            None => (xuma_debug::dir()?.join("captures"), f64::INFINITY),
        };
        let _ = std::fs::create_dir_all(&dir);
        Some(Dumper { dir, every: Duration::try_from_secs_f64(every.max(0.5)).unwrap_or(Duration::MAX), last: Instant::now(), count: 0, asked: false, frame: Vec::new(), textures: Vec::new(), trace: Vec::new(), worker: None })
    }

    /// The worker that finishes captures: waits for each one's timeline value on `timeline`.
    pub fn start_worker(&mut self, g: Arc<Gpu>, timeline: vk::Semaphore) {
        let (tx, rx) = std::sync::mpsc::channel::<(Pending, u64)>();
        let dir = self.dir.clone();
        let started = std::thread::Builder::new().name("xuma-capture".into()).spawn(move || {
            while let Ok((p, value)) = rx.recv() {
                // SAFETY: a wait on a live timeline semaphore.
                let ok = unsafe { g.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[timeline]).values(&[value]), 30_000_000_000) }.is_ok();
                finish(&g, &dir, p, ok);
            }
        });
        if started.is_ok() {
            self.worker = Some(tx);
        }
    }

    pub fn has_worker(&self) -> bool {
        self.worker.is_some()
    }

    /// The control channel asked a capture of the next frame.
    pub fn ask(&mut self) {
        self.asked = true;
    }

    /// A target the frame uses (kept once, in first-use order).
    pub fn note(&mut self, s: Shot) {
        if self.frame.len() < MAX_SHOTS && !self.frame.iter().any(|f| f.image == s.image && f.mip == s.mip && f.layer == s.layer) {
            self.frame.push(s);
        }
    }

    pub fn due(&self) -> bool {
        self.asked || self.last.elapsed() >= self.every
    }

    /// Records the copies of the frame's targets, `present` and the textures to check into `cb`
    /// (the Present's command buffer, before its own commands). Returns the capture to hand to the
    /// worker with the submission's timeline value ([`Dumper::submitted`]).
    pub fn record(&mut self, g: &Gpu, cb: vk::CommandBuffer, present: Option<Shot>) -> Pending {
        self.last = Instant::now();
        self.asked = false;
        self.count += 1;
        let stamp = self.count;
        let mut shots: Vec<(Shot, Kind)> = std::mem::take(&mut self.frame).into_iter().map(|s| (s, Kind::Target { present: false })).collect();
        shots.extend(present.map(|p| (p, Kind::Target { present: true })));
        shots.extend(std::mem::take(&mut self.textures).into_iter().map(|s| (s, Kind::Texture)));
        let mut index = String::new();
        for t in std::mem::take(&mut self.trace) {
            index.push_str(&format!("{stamp:04}-draw {t}\n"));
        }
        let mut jobs = Vec::new();
        let mut total = 0u64;
        for (k, (s, kind)) in shots.into_iter().enumerate() {
            let size = match (kind, block_bytes(s.format)) {
                (Kind::Texture, Some(b)) => Some(u64::from(s.extent.width.div_ceil(4)) * u64::from(s.extent.height.div_ceil(4)) * u64::from(b)),
                _ => texel_bytes(s.format, s.depth).map(|b| u64::from(s.extent.width) * u64::from(s.extent.height) * u64::from(b)),
            };
            let Some(size) = size else {
                index.push_str(&format!("{stamp:04}-{k:02} resource {:#x} {:?} {}x{}: format not read back\n", s.resource, s.format, s.extent.width, s.extent.height));
                continue;
            };
            if total + size > CAPTURE_BYTES {
                index.push_str(&format!("{stamp:04}-{k:02} resource {:#x} {:?} {}x{}: over the capture's {} MiB, not read back\n", s.resource, s.format, s.extent.width, s.extent.height, CAPTURE_BYTES >> 20));
                continue;
            }
            let Ok(buf) = g.buffer(umem::budget::Account::Other("xuma capture"), size.max(16), vk::BufferUsageFlags::TRANSFER_DST, Place::Upload) else { continue };
            total += size;
            jobs.push(Job { k, shot: s, kind, buf, size });
        }
        // SAFETY: recording into the caller's command buffer; the images are alive until the
        // submission completes (they retire on the timeline).
        unsafe {
            let b = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::COPY).dst_access_mask(vk::AccessFlags2::TRANSFER_READ);
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b)));
            for j in &jobs {
                let s = &j.shot;
                let region = vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: if s.depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR }, mip_level: s.mip, base_array_layer: s.layer, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: s.extent.width, height: s.extent.height, depth: 1 },
                };
                g.dev.cmd_copy_image_to_buffer(cb, s.image, vk::ImageLayout::GENERAL, j.buf.buf, &[region]);
            }
            let b = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COPY).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ);
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&b)));
        }
        Pending { stamp, jobs, index }
    }

    /// The capture's submission went with timeline value `value` (`None`: it failed; the
    /// buffers are freed now).
    pub fn submitted(&mut self, g: &Gpu, p: Pending, value: Option<u64>) {
        match (value, self.worker.as_ref()) {
            (Some(v), Some(w)) => {
                if let Err(e) = w.send((p, v)) {
                    for j in e.0.0.jobs {
                        g.destroy(j.buf);
                    }
                }
            }
            _ => {
                for j in p.jobs {
                    g.destroy(j.buf);
                }
            }
        }
    }
}

/// The worker's side: decodes, writes and frees one capture (`ok`: its submission completed).
fn finish(g: &Gpu, dir: &std::path::Path, p: Pending, ok: bool) {
    let stamp = p.stamp;
    let mut index = p.index;
    let (mut empty, mut total) = (0, 0);
    let (mut empty_title_data, mut empty_title_zero, mut empty_title_unreadable) = (0, 0, 0);
    for j in p.jobs {
        if !ok {
            g.destroy(j.buf);
            continue;
        }
        // SAFETY: mapped, `size` bytes, written by the completed copy.
        let bytes = unsafe { std::slice::from_raw_parts(j.buf.ptr, j.size as usize) }.to_vec();
        g.destroy(j.buf);
        let s = j.shot;
        match j.kind {
            Kind::Target { present } => {
                let n = (s.extent.width * s.extent.height) as usize;
                let k = j.k;
                let name = format!("{stamp:04}-{k:02}{}-{:x}-{:?}-{}x{}", if present { "-present" } else { "" }, s.resource, s.format, s.extent.width, s.extent.height).replace(' ', "");
                let (rgb, stats) = picture(&bytes, s.format, s.depth, n);
                let _ = write_png(&dir.join(format!("{name}.png")), s.extent.width, s.extent.height, &rgb);
                index.push_str(&format!("{name}: {stats}\n"));
            }
            Kind::Texture => {
                let words = bytes.chunks_exact(16).count().max(1);
                let zero = bytes.chunks_exact(16).filter(|w| w.iter().all(|&b| b == 0)).count();
                total += 1;
                let title = ["?", "zeros", "data", "unreadable"][s.title.min(3) as usize];
                if zero == words {
                    empty += 1;
                    match s.title {
                        2 => empty_title_data += 1,
                        1 => empty_title_zero += 1,
                        3 => empty_title_unreadable += 1,
                        _ => {}
                    }
                }
                index.push_str(&format!("{stamp:04}-tex {:#x} {:?} mip {} {}x{}: zero words {:.1}%, title memory {title}, copies in {}, fills {}\n", s.resource, s.format, s.mip, s.extent.width, s.extent.height, 100.0 * zero as f64 / words as f64, s.copies_in, s.fills));
            }
        }
    }
    if !ok {
        index.push_str(&format!("{stamp:04}: the capture's submission did not complete in time; nothing read\n"));
    }
    index.push_str(&format!("{stamp:04}-tex summary: {empty} of {total} sampled textures entirely zero; of those, title memory now: data {empty_title_data}, zeros {empty_title_zero}, unreadable {empty_title_unreadable}\n"));
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("index.txt")) {
        let _ = f.write_all(index.as_bytes());
    }
}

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
