//! Pixel history of one frame (xuma-debug `probe` command): after every draw of the frame, the
//! squares around given screen points of the draw's targets are copied to a readback buffer; at
//! the frame's end the squares that changed are written as lines, op by op.
//!
//! Why: the reference renderer (vkback's `pixprobe.rs`) writes the same lines for the same frame
//! of the title, so the two histories line up by the title's shaders (each op names its pipeline's
//! shader hashes) and the first op where they part is the first divergence of the render chain
//! (docs/xuma/xuma-debug.md, "Differential"). The line format is the reference's:
//! `op N <label> pipe <id> | pK img <id> WxH FORMAT at x0,y0 wxh c=[..] min=[..] max=[..] nan/inf=n`
//! and `pipe <title pipeline> ["stage:hash", ..]` the first time a pipeline writes.
//!
//! Invasive (labelled in the file): in a probe frame every draw ends its rendering pass and is
//! followed by two barriers and a copy, so the frame is slower; nothing changes what is drawn
//! (passes reopen with their contents loaded). Off, the builder pays one `Option` test per draw.

use ash::vk;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

/// Squares below this target size are not read (shadow maps, tiles, probes: many, and they do
/// not hold the screen point), as the reference does.
pub const MIN_W: u32 = 320;
pub const MIN_H: u32 = 180;

/// A probe frame's request and buffer, shared by the workers that build its lists.
pub struct ProbeCfg {
    /// Points as fractions of each target's width and height, with the square's side.
    pub points: Vec<(f32, f32, u32)>,
    pub buffer: vk::Buffer,
    pub size: u64,
    pub next: AtomicU64,
    /// Pipeline statistics, one query a draw ([`STATISTICS`]), and how many are taken.
    pub queries: vk::QueryPool,
    pub next_query: std::sync::atomic::AtomicU32,
}

/// Queries of a probe frame, and what each counts: vertices shaded, primitives into and out of the
/// clipper, fragments shaded.
pub const QUERIES: u32 = 8192;
pub const STATISTICS: vk::QueryPipelineStatisticFlags = vk::QueryPipelineStatisticFlags::from_raw(
    vk::QueryPipelineStatisticFlags::VERTEX_SHADER_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::CLIPPING_PRIMITIVES.as_raw()
        | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS.as_raw(),
);

impl ProbeCfg {
    /// A statistics query; None once they are all taken.
    pub fn take_query(&self) -> Option<u32> {
        let q = self.next_query.fetch_add(1, Ordering::Relaxed);
        (q < QUERIES).then_some(q)
    }

    /// `len` bytes of the buffer, 16-aligned; None once it is full.
    pub fn take(&self, len: u64) -> Option<u64> {
        let len = (len + 15) & !15;
        let at = self.next.fetch_add(len, Ordering::Relaxed);
        (at + len <= self.size).then_some(at)
    }
}

/// One square copied after one draw.
#[derive(Clone, Debug)]
pub struct ProbeSite {
    /// The draw's place: its Execute (set by the renderer), its list in the Execute, its index in
    /// the list.
    pub execute: u64,
    pub list: u32,
    /// The order of the squares in the list, and what they follow ("draw", "compute").
    pub step: u32,
    pub what: &'static str,
    /// The draw's statistics query, for an entry that is one and not a square (`what` "stats").
    pub query: Option<u32>,
    pub draw: u32,
    pub pipeline: u64,
    pub image: vk::Image,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub point: u8,
    pub x0: u32,
    pub y0: u32,
    pub w: u32,
    pub h: u32,
    pub offset: u64,
    pub bpp: u32,
}

/// The points of a request (`x y [win]` per `;`-separated item, `#` comments).
pub fn parse(text: &str) -> Vec<(f32, f32, u32)> {
    text.split([';', '\n'])
        .map(|l| l.split('#').next().unwrap_or(""))
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let x: f32 = it.next()?.parse().ok()?;
            let y: f32 = it.next()?.parse().ok()?;
            let w: u32 = it.next().and_then(|w| w.parse().ok()).unwrap_or(16);
            Some((x.clamp(0.0, 1.0), y.clamp(0.0, 1.0), w.clamp(1, 256)))
        })
        .collect()
}

/// The square around point (x, y) of a `w`x`h` target: (x0, y0, side w, side h).
pub fn square(w: u32, h: u32, (x, y, win): (f32, f32, u32)) -> (u32, u32, u32, u32) {
    let (rw, rh) = (win.min(w), win.min(h));
    let cx = ((x * w as f32) as u32).min(w - 1);
    let cy = ((y * h as f32) as u32).min(h - 1);
    (cx.saturating_sub(rw / 2).min(w - rw), cy.saturating_sub(rh / 2).min(h - rh), rw, rh)
}

/// Bytes per texel of the formats read (the depth plane of depth formats), 0 for the rest.
pub fn bpp(f: vk::Format) -> u32 {
    use vk::Format as F;
    match f {
        F::R8_UNORM | F::R8_UINT | F::R8_SNORM | F::A8_UNORM_KHR => 1,
        F::R8G8_UNORM | F::R8G8_UINT | F::R8G8_SNORM | F::R16_SFLOAT | F::R16_UNORM | F::R16_UINT | F::R16_SNORM | F::D16_UNORM | F::D16_UNORM_S8_UINT => 2,
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB | F::R8G8B8A8_UINT | F::R8G8B8A8_SNORM | F::R16G16_SFLOAT | F::R16G16_UNORM | F::R16G16_UINT | F::R16G16_SNORM | F::R32_SFLOAT | F::R32_UINT | F::B10G11R11_UFLOAT_PACK32 | F::A2B10G10R10_UNORM_PACK32 | F::E5B9G9R9_UFLOAT_PACK32 | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT | F::X8_D24_UNORM_PACK32 | F::D24_UNORM_S8_UINT => 4,
        F::R16G16B16A16_SFLOAT | F::R16G16B16A16_UNORM | F::R16G16B16A16_UINT | F::R16G16B16A16_SNORM | F::R32G32_SFLOAT | F::R32G32_UINT => 8,
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT => 16,
        _ => 0,
    }
}

/// The format a texel of the copied plane is read as (depth formats: their depth plane).
fn plane(f: vk::Format) -> vk::Format {
    use vk::Format as F;
    match f {
        F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => F::R32_SFLOAT,
        F::D16_UNORM | F::D16_UNORM_S8_UINT => F::R16_UNORM,
        _ => f,
    }
}

fn half(h: u16) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let e = (h >> 10) & 0x1f;
    let m = f32::from(h & 0x3ff) / 1024.0;
    s * match e {
        0 => m * 2f32.powi(-14),
        31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
        _ => (1.0 + m) * 2f32.powi(i32::from(e) - 15),
    }
}

/// The channels of one texel as numbers; None for formats not decoded.
pub fn decode(fmt: vk::Format, px: &[u8]) -> Option<Vec<f32>> {
    let u32_at = |i: usize| u32::from_le_bytes([px[i], px[i + 1], px[i + 2], px[i + 3]]);
    let f11 = |v: u32, mbits: u32| -> f32 {
        let e = (v >> mbits) & 0x1f;
        let m = (v & ((1 << mbits) - 1)) as f32 / (1u32 << mbits) as f32;
        match e {
            0 => m * 2f32.powi(-14),
            31 => if m == 0.0 { f32::INFINITY } else { f32::NAN },
            _ => (1.0 + m) * 2f32.powi(e as i32 - 15),
        }
    };
    use vk::Format as F;
    Some(match plane(fmt) {
        F::R16G16B16A16_SFLOAT | F::R16G16_SFLOAT | F::R16_SFLOAT => px.chunks_exact(2).map(|c| half(u16::from_le_bytes([c[0], c[1]]))).collect(),
        F::R32G32B32A32_SFLOAT | F::R32G32_SFLOAT | F::R32_SFLOAT => px.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        F::R32G32B32A32_UINT | F::R32G32_UINT | F::R32_UINT => px.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
        F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::B8G8R8A8_UNORM | F::B8G8R8A8_SRGB | F::R8G8_UNORM | F::R8_UNORM | F::A8_UNORM_KHR => px.iter().map(|&b| f32::from(b) / 255.0).collect(),
        F::R8G8B8A8_UINT | F::R8G8_UINT | F::R8_UINT => px.iter().map(|&b| f32::from(b)).collect(),
        F::R8G8B8A8_SNORM | F::R8G8_SNORM | F::R8_SNORM => px.iter().map(|&b| (f32::from(b as i8) / 127.0).max(-1.0)).collect(),
        F::R16G16B16A16_UNORM | F::R16G16_UNORM | F::R16_UNORM => px.chunks_exact(2).map(|c| f32::from(u16::from_le_bytes([c[0], c[1]])) / 65535.0).collect(),
        F::R16G16B16A16_UINT | F::R16G16_UINT | F::R16_UINT => px.chunks_exact(2).map(|c| f32::from(u16::from_le_bytes([c[0], c[1]]))).collect(),
        F::R16G16B16A16_SNORM | F::R16G16_SNORM | F::R16_SNORM => px.chunks_exact(2).map(|c| (f32::from(i16::from_le_bytes([c[0], c[1]])) / 32767.0).max(-1.0)).collect(),
        F::B10G11R11_UFLOAT_PACK32 => {
            let v = u32_at(0);
            vec![f11(v & 0x7ff, 6), f11((v >> 11) & 0x7ff, 6), f11(v >> 22, 5)]
        }
        F::A2B10G10R10_UNORM_PACK32 => {
            let v = u32_at(0);
            vec![(v & 0x3ff) as f32 / 1023.0, ((v >> 10) & 0x3ff) as f32 / 1023.0, ((v >> 20) & 0x3ff) as f32 / 1023.0, (v >> 30) as f32 / 3.0]
        }
        F::E5B9G9R9_UFLOAT_PACK32 => {
            let v = u32_at(0);
            let s = 2f32.powi(((v >> 27) as i32) - 15 - 9);
            vec![(v & 0x1ff) as f32 * s, ((v >> 9) & 0x1ff) as f32 * s, ((v >> 18) & 0x1ff) as f32 * s]
        }
        _ => return None,
    })
}

fn vals(v: &[f32]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        let _ = write!(s, "{x:.4}");
    }
    s.push(']');
    s
}

/// The history's lines from the frame's sites and the buffer's bytes: per op in order, the
/// squares that changed since the last op that read the same (image, point). `name` gives a
/// target's title address; `pipe` a pipeline's shaders (stage:hash).
pub fn lines(sites: &mut [ProbeSite], data: &[u8], name: &dyn Fn(vk::Image) -> u64, pipe: &dyn Fn(u64) -> Vec<String>) -> Vec<String> {
    sites.sort_by_key(|s| (s.execute, s.list, s.step));
    let mut out = Vec::new();
    let mut last: std::collections::HashMap<(vk::Image, u8), Vec<u8>> = Default::default();
    let mut named = std::collections::HashSet::new();
    let mut op = 0u64;
    let mut prev = None;
    for s in sites.iter() {
        let key = (s.execute, s.list, s.step);
        if prev != Some(key) {
            prev = Some(key);
            op += 1;
        }
        let n = (u64::from(s.w) * u64::from(s.h) * u64::from(s.bpp)) as usize;
        let Some(bytes) = data.get(s.offset as usize..s.offset as usize + n) else { continue };
        let changed = match last.get(&(s.image, s.point)) {
            Some(b) => b.as_slice() != bytes,
            None => bytes.iter().any(|&b| b != 0),
        };
        last.insert((s.image, s.point), bytes.to_vec());
        if !changed {
            continue;
        }
        if named.insert(s.pipeline) {
            out.push(format!("pipe {:#x} {:?}", s.pipeline, pipe(s.pipeline)));
        }
        let mut line = format!("op {op} {} e{} l{} d{} pipe {:#x} | p{} img {:#x} {}x{} {:?} at {},{} {}x{}", s.what, s.execute, s.list, s.draw, s.pipeline, s.point, name(s.image), s.extent.width, s.extent.height, s.format, s.x0, s.y0, s.w, s.h);
        let texels: Vec<Option<Vec<f32>>> = bytes.chunks_exact(s.bpp as usize).map(|t| decode(s.format, t)).collect();
        let centre = ((s.h / 2) * s.w + s.w / 2) as usize;
        match texels.get(centre).cloned().flatten() {
            Some(c) => {
                let nch = c.len();
                let (mut mn, mut mx, mut bad) = (vec![f32::INFINITY; nch], vec![f32::NEG_INFINITY; nch], 0usize);
                for t in texels.iter().flatten() {
                    for (j, &v) in t.iter().enumerate().take(nch) {
                        if v.is_finite() {
                            mn[j] = mn[j].min(v);
                            mx[j] = mx[j].max(v);
                        } else {
                            bad += 1;
                        }
                    }
                }
                let _ = write!(line, " c={} min={} max={} nan/inf={bad}", vals(&c), vals(&mn), vals(&mx));
            }
            None => {
                let b = s.bpp as usize;
                let _ = write!(line, " c=raw {:02x?}", &bytes[centre * b..(centre + 1) * b]);
            }
        }
        out.push(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_points() {
        assert_eq!(parse("0.5 0.25; 0.1 0.2 32\n# c\nbad"), vec![(0.5, 0.25, 16), (0.1, 0.2, 32)]);
    }

    #[test]
    fn squares_stay_inside() {
        assert_eq!(square(2560, 1440, (0.5, 0.5, 16)), (1272, 712, 16, 16));
        assert_eq!(square(2560, 1440, (1.0, 0.0, 16)), (2544, 0, 16, 16));
        assert_eq!(square(8, 8, (0.5, 0.5, 16)), (0, 0, 8, 8));
    }

    #[test]
    fn a_square_is_written_when_it_changes() {
        let site = |draw, offset| ProbeSite { execute: 1, list: 0, step: draw, what: "draw", query: None, draw, pipeline: 7, image: vk::Image::null(), format: vk::Format::R8G8B8A8_UNORM, extent: vk::Extent2D { width: 640, height: 360 }, point: 0, x0: 0, y0: 0, w: 1, h: 1, offset, bpp: 4 };
        let mut sites = vec![site(0, 0), site(1, 16), site(2, 32)];
        let mut data = vec![0u8; 48];
        data[..4].copy_from_slice(&[255, 0, 0, 255]);
        data[16..20].copy_from_slice(&[255, 0, 0, 255]);
        data[32..36].copy_from_slice(&[0, 255, 0, 255]);
        let l = lines(&mut sites, &data, &|_| 0x1000, &|_| vec!["ps:abc".into()]);
        assert_eq!(l.len(), 3, "{l:?}");
        assert!(l[0].starts_with("pipe 0x7"));
        assert!(l[1].starts_with("op 1 ") && l[1].contains("c=[1.0000 0.0000 0.0000 1.0000]"));
        assert!(l[2].starts_with("op 3 ") && l[2].contains("c=[0.0000 1.0000 0.0000 1.0000]"));
    }
}
