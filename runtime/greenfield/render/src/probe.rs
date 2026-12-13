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
    /// The mesh draws' statistics ([`MESH_STATISTICS`]; null where the device has no mesh shader
    /// queries), and how many are taken.
    pub mesh_queries: vk::QueryPool,
    pub next_mesh_query: std::sync::atomic::AtomicU32,
    /// Title bytes copied on the GPU right after given draws ([`ByteAsks`]), and whether any are.
    pub asks: std::sync::Mutex<ByteAsks>,
    pub any_asks: std::sync::atomic::AtomicBool,
}

/// Title ranges the watch asks to be copied on the GPU right after a draw, at its queue position
/// (the draw's list position in its submission and its call index), for the Execute being built:
/// (tag, title address, bytes). Written by the front before the lists are built, read by them.
#[derive(Default)]
pub struct ByteAsks {
    pub execute: u64,
    pub by_call: std::collections::HashMap<(u32, u32), Vec<(u32, u64, u64)>>,
}

impl ProbeCfg {
    /// The copies asked after call `call` of the list at position `pos` (none when nothing is
    /// asked: one load).
    pub fn asks_at(&self, pos: u32, call: u32) -> Vec<(u32, u64, u64)> {
        if !self.any_asks.load(Ordering::Relaxed) {
            return Vec::new();
        }
        self.asks.lock().unwrap_or_else(|e| e.into_inner()).by_call.get(&(pos, call)).cloned().unwrap_or_default()
    }

    /// Asks for Execute `execute` (those of an earlier one are dropped).
    pub fn ask(&self, execute: u64, pos: u32, call: u32, what: (u32, u64, u64)) {
        let mut a = self.asks.lock().unwrap_or_else(|e| e.into_inner());
        if a.execute != execute {
            a.by_call.clear();
            a.execute = execute;
        }
        a.by_call.entry((pos, call)).or_default().push(what);
        self.any_asks.store(true, Ordering::Relaxed);
    }
}

/// A view of a draw's tables: root table slot and record index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableView {
    pub table: u32,
    pub index: u32,
}

/// Dwords of a view to print (`XUMA_PROBE_DWORDS=T:I:D[+N],...`): `N` dwords from dword `D` of
/// record `I` of root table `T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dwords {
    pub view: TableView,
    pub dword: u32,
    pub count: u32,
}

/// An indexed read (`XUMA_PROBE_INDEXED=...`), from dword `D` of view (T, I):
/// - `T:I:D>T2:I2:S:N`: the dword is an element index into view (T2, I2) of stride `S`; `N`
///   elements from it are read (a palette's rows from its base, a remap table's entries);
/// - `T:I:D>H:N[@T3:I3:D3]`: the dword is an index into the view heap the list bound (a
///   descriptor the program picks from the heap); `N` elements of that view are read, of its own
///   element size, from element 0 or from the element index dword `D3` of view (T3, I3) gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indexed {
    pub from: Dwords,
    pub into: IndexedInto,
    pub count: u32,
}

/// Where an indexed read's dword points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexedInto {
    View { view: TableView, stride: u64 },
    Heap { base: Option<Dwords> },
}

fn nums(s: &str) -> Option<Vec<u64>> {
    s.split(':').map(|n| n.trim().parse().ok()).collect()
}

fn dwords_of(s: &str) -> Option<Dwords> {
    let (head, count) = match s.split_once('+') {
        Some((h, n)) => (h, n.trim().parse().ok()?),
        None => (s, 1),
    };
    match nums(head)?.as_slice() {
        &[t, i, d] => Some(Dwords { view: TableView { table: t as u32, index: i as u32 }, dword: d as u32, count }),
        _ => None,
    }
}

/// The dwords of `XUMA_PROBE_DWORDS` (malformed items left out).
pub fn parse_dwords(text: &str) -> Vec<Dwords> {
    text.split([',', ';', ' ']).filter(|s| !s.trim().is_empty()).filter_map(dwords_of).collect()
}

/// The indexed reads of `XUMA_PROBE_INDEXED` (malformed items left out).
pub fn parse_indexed(text: &str) -> Vec<Indexed> {
    text.split([',', ';', ' '])
        .filter(|s| !s.trim().is_empty())
        .filter_map(|s| {
            let (a, b) = s.split_once('>')?;
            let from = dwords_of(a)?;
            if let Some(h) = b.strip_prefix("H:") {
                let (n, base) = match h.split_once('@') {
                    Some((n, base)) => (n, Some(dwords_of(base)?)),
                    None => (h, None),
                };
                let count: u32 = n.trim().parse().ok().filter(|&n| n > 0)?;
                return Some(Indexed { from, into: IndexedInto::Heap { base }, count });
            }
            match nums(b)?.as_slice() {
                &[t, i, stride, n] if stride > 0 && n > 0 => Some(Indexed { from, into: IndexedInto::View { view: TableView { table: t as u32, index: i as u32 }, stride }, count: n as u32 }),
                _ => None,
            }
        })
        .collect()
}

/// The bytes of elements `[index, index + count)` of stride `stride` in a view `(start, len)`,
/// cut at the view's end; None when the first one is outside it (an index of -1: no remap).
pub fn element_range(view: (u64, u64), index: u32, stride: u64, count: u32) -> Option<(u64, u64)> {
    let off = u64::from(index).checked_mul(stride)?;
    if off >= view.1 {
        return None;
    }
    Some((view.0 + off, (u64::from(count) * stride).min(view.1 - off)))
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

/// The mesh draws' statistics, in the order the query returns them (the flags' bit order):
/// primitives into and out of the clipper, fragments shaded, task and mesh shader invocations.
pub const MESH_STATISTICS: vk::QueryPipelineStatisticFlags = vk::QueryPipelineStatisticFlags::from_raw(
    vk::QueryPipelineStatisticFlags::CLIPPING_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::CLIPPING_PRIMITIVES.as_raw()
        | vk::QueryPipelineStatisticFlags::FRAGMENT_SHADER_INVOCATIONS.as_raw()
        | vk::QueryPipelineStatisticFlags::TASK_SHADER_INVOCATIONS_EXT.as_raw()
        | vk::QueryPipelineStatisticFlags::MESH_SHADER_INVOCATIONS_EXT.as_raw(),
);

/// Which pool a probe query number is in: the vertex draws' (`false`) or, past [`QUERIES`], the
/// mesh draws' (`true`), and its index there.
pub fn query_place(q: u32) -> (bool, u32) {
    if q >= QUERIES { (true, q - QUERIES) } else { (false, q) }
}

impl ProbeCfg {
    /// A statistics query for a draw of a pipeline of `stages`: from the vertex draws' pool or
    /// the mesh draws' (numbered past [`QUERIES`]); None once its pool's are all taken, or for a
    /// mesh draw on a device without mesh shader queries.
    pub fn take_query(&self, stages: vk::ShaderStageFlags) -> Option<u32> {
        if stages.contains(vk::ShaderStageFlags::MESH_EXT) {
            if self.mesh_queries == vk::QueryPool::null() {
                return None;
            }
            let q = self.next_mesh_query.fetch_add(1, Ordering::Relaxed);
            return (q < QUERIES).then_some(QUERIES + q);
        }
        if !stages.contains(vk::ShaderStageFlags::VERTEX) {
            return None;
        }
        let q = self.next_query.fetch_add(1, Ordering::Relaxed);
        (q < QUERIES).then_some(q)
    }

    /// The pool and index of probe query `q` ([`query_place`]).
    pub fn pool_of(&self, q: u32) -> (vk::QueryPool, u32) {
        match query_place(q) {
            (true, i) => (self.mesh_queries, i),
            (false, i) => (self.queries, i),
        }
    }

    /// `len` bytes of the buffer, 16-aligned; None once it is full.
    pub fn take(&self, len: u64) -> Option<u64> {
        let len = (len + 15) & !15;
        let at = self.next.fetch_add(len, Ordering::Relaxed);
        (at + len <= self.size).then_some(at)
    }
}

/// Probe asks waiting their turn: each is armed at a Present once the probe before it ended and
/// its readback is there; one that cannot be armed for [`ASK_TRIES`] Presents is given up, with
/// its reason logged. Every ask ends in a file or a logged reason.
pub struct AskQueue<T> {
    q: std::collections::VecDeque<(T, u32)>,
}

/// Presents an ask waits for its readback before it is given up.
pub const ASK_TRIES: u32 = 600;

/// What became of the front ask at a Present.
#[derive(Debug, PartialEq, Eq)]
pub enum Attempt<T> {
    /// Nothing asked.
    Empty,
    /// Armed: this frame is probed.
    Armed(T),
    /// Not now (its readback was refused): tried again at the next Present; the tries so far.
    Later(u32),
    /// Given up after this many tries.
    Dropped(T, u32),
}

impl<T> Default for AskQueue<T> {
    fn default() -> Self {
        AskQueue { q: Default::default() }
    }
}

impl<T> AskQueue<T> {
    pub fn push(&mut self, ask: T) {
        self.q.push_back((ask, 0));
    }

    pub fn len(&self) -> usize {
        self.q.len()
    }

    pub fn is_empty(&self) -> bool {
        self.q.is_empty()
    }

    /// The front ask at a Present with no probe running: armed when `ready` (its readback is
    /// there), else tried again later, or given up after [`ASK_TRIES`].
    pub fn attempt(&mut self, ready: bool) -> Attempt<T> {
        let Some(front) = self.q.front_mut() else { return Attempt::Empty };
        if ready {
            return Attempt::Armed(self.q.pop_front().expect("a front").0);
        }
        front.1 += 1;
        if front.1 >= ASK_TRIES {
            let (ask, tries) = self.q.pop_front().expect("a front");
            return Attempt::Dropped(ask, tries);
        }
        Attempt::Later(front.1)
    }
}

/// Sizes the probe's readback is tried with, largest first (a frame's squares fill what there
/// is; a smaller readback keeps the first ones).
pub const READBACK_SIZES: [u64; 4] = [256 << 20, 128 << 20, 64 << 20, 32 << 20];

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

// Watched draws (`XUMA_PROBE_SHADERS=<hash prefix>,...`): in a probe frame, the buffer views
// and root views of the draws whose shaders match are followed. For each, the last write the
// renderer saw over its range before the draw, in the order the frame's work reached it, and its
// first bytes at the draw, at the frame's end and one frame later (an animated buffer changes).

/// The shader hash prefixes of `XUMA_PROBE_SHADERS` (commas or spaces between them; lower case).
pub fn watch_filter(text: &str) -> Vec<String> {
    text.split([',', ' ', ';']).map(|s| s.trim().to_ascii_lowercase()).filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_hexdigit())).collect()
}

/// Whether a pipeline's shaders (stage, hash) include one the filter names.
pub fn watched(filter: &[String], shaders: &[(String, String)]) -> bool {
    shaders.iter().any(|(_, h)| {
        let h = h.to_ascii_lowercase();
        filter.iter().any(|f| h.starts_with(f.as_str()))
    })
}

/// The title range of a buffer view (an SRV's or a UAV's ten description words) over a buffer
/// at `base` of `size` bytes, as the shaders see it (renderer.rs `shape_row`): `None` for a
/// view that is no buffer or a structure, or of a format no buffer takes.
pub fn buffer_view_range(base: u64, size: u64, unordered: bool, words: &[u32; 10]) -> Option<(u64, u64)> {
    buffer_view_span(base, size, unordered, words).map(|s| (s.at, s.len))
}

/// A buffer view as the renderer makes it: its first element, element count and size, the title
/// range it shows (its elements: `desc::buffer_span`), and whether that range reaches past the
/// resource's bytes (counted by the renderer, never cut: the shaders bound their reads by the
/// elements).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewSpan {
    pub first: u64,
    pub count: u64,
    pub element: u64,
    pub at: u64,
    pub len: u64,
    pub past_resource: bool,
}

/// The [`ViewSpan`] of a buffer view (an SRV's or a UAV's ten description words) over a buffer at
/// `base` of `size` bytes, as `EntryWriter::buffer` computes it (`desc::buffer_span`).
pub fn buffer_view_span(base: u64, size: u64, unordered: bool, words: &[u32; 10]) -> Option<ViewSpan> {
    if words[1] != crate::desc::DIM_BUFFER {
        return None;
    }
    let r = crate::desc::buffer(!unordered, words);
    let e = crate::desc::Access::of(words[0], &r)?.element();
    let off = r.first.saturating_mul(e);
    let len = r.count.saturating_mul(e);
    Some(ViewSpan { first: r.first, count: r.count, element: e, at: base + off, len, past_resource: off.saturating_add(len) > size })
}

impl std::fmt::Display for ViewSpan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "first {} count {} x{} -> {:#x}+{:#x}", self.first, self.count, self.element, self.at, self.len)?;
        if self.past_resource {
            write!(f, " PAST THE RESOURCE")?;
        }
        Ok(())
    }
}

/// What wrote title memory, as the renderer saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Wrote {
    /// The title's CPU, a store the page guards saw in a guarded block (stream position).
    CpuStore { seq: u64 },
    /// `CopyBufferRegion` / `CopyResource` / `CopyMemory` from title address `src`.
    Copy { src: u64 },
    /// A texture copied into the buffer's footprint.
    TextureToBuffer { texture: u64 },
    /// A label: the title's immediate write (`Write32` / `Write64`).
    Label,
    /// A query resolve into the buffer.
    Immediate,
    /// A compute dispatch or a draw through an unordered-access view over the range (table slot,
    /// record index).
    Uav { shaders: String, table: u32, index: u32 },
    /// An unordered view the program picked from the view heap by index (the descriptor a
    /// constant buffer's dword names), over the range.
    HeapUav { shaders: String, index: u32 },
    /// A compute dispatch with a root view at the address: its class (SRV or UAV) and length are
    /// the shader's; a candidate only.
    RootView { shaders: String, slot: u32 },
}

/// One write the renderer saw in a probe frame: the range (`len` 0: from `at`, length not known),
/// what wrote it and where (Execute, list, call index; Execute 0 for CPU stores).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteRec {
    pub at: u64,
    pub len: u64,
    pub what: Wrote,
    pub execute: u64,
    pub list: u64,
    pub call: u32,
}

/// The last write of `log` (kept in the order the frame's work reached the renderer) over
/// `range`. A write of unknown length counts when it starts inside `extent` (the buffer the view
/// shows) and before the range ends.
pub fn last_writer(log: &[WriteRec], range: (u64, u64), extent: (u64, u64)) -> Option<&WriteRec> {
    let (a, end) = (range.0, range.0 + range.1.max(1));
    log.iter().rev().find(|w| {
        if w.len == 0 {
            w.at >= extent.0 && w.at < extent.0 + extent.1.max(1) && w.at < end
        } else {
            w.at < end && a < w.at + w.len
        }
    })
}

/// Every write of `log` over `range` (as [`last_writer`] counts them), oldest first.
pub fn writers_over<'a>(log: &'a [WriteRec], range: (u64, u64), extent: (u64, u64)) -> Vec<&'a WriteRec> {
    let (a, end) = (range.0, range.0 + range.1.max(1));
    log.iter()
        .filter(|w| if w.len == 0 { w.at >= extent.0 && w.at < extent.0 + extent.1.max(1) && w.at < end } else { w.at < end && a < w.at + w.len })
        .collect()
}

impl std::fmt::Display for WriteRec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let len = if self.len == 0 { "?".to_owned() } else { format!("{:#x}", self.len) };
        let place = format!("e{} list {:#x} call {}", self.execute, self.list, self.call);
        match &self.what {
            Wrote::CpuStore { seq } => write!(f, "cpu store (guarded block {:#x}+{len}, stream {seq})", self.at),
            Wrote::Copy { src } => write!(f, "copy {place} into {:#x}+{len} from {src:#x}", self.at),
            Wrote::TextureToBuffer { texture } => write!(f, "texture copy {place} into {:#x}+{len} from texture {texture:#x}", self.at),
            Wrote::Label => write!(f, "label {place} at {:#x}+{len}", self.at),
            Wrote::Immediate => write!(f, "query resolve {place} at {:#x}+{len}", self.at),
            Wrote::Uav { shaders, table, index } => write!(f, "uav t{table}[{index}] {place} at {:#x}+{len} by {shaders}", self.at),
            Wrote::HeapUav { shaders, index } => write!(f, "heap uav entry {index} {place} at {:#x}+{len} by {shaders}", self.at),
            Wrote::RootView { shaders, slot } => write!(f, "root view rv{slot} {place} at {:#x} (class and length the shader's) by {shaders}", self.at),
        }
    }
}

/// The parts of `[at, at + len)` page by page (pages of `page` bytes): each part's page address,
/// its offset in the page and its length.
pub fn page_parts(at: u64, len: u64, page: u64) -> Vec<(u64, u64, u64)> {
    let mut out = Vec::new();
    let (mut a, end) = (at, at.saturating_add(len));
    while a < end {
        let base = a - a % page;
        let n = (base + page).min(end) - a;
        out.push((base, a - base, n));
        a += n;
    }
    out
}

/// A short fingerprint of bytes (FNV-1a), to tell reads through several addresses apart.
pub fn print(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3))
}

/// Bytes as dwords, for the watch lines of typed and raw reads (a remap table's entries).
pub fn dword_rows(b: &[u8]) -> String {
    b.chunks_exact(4).map(|c| format!("{:#x}", u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect::<Vec<_>>().join(" ")
}

/// Bytes as u16 words, for the watch lines of 2-byte element views (a bone remap of 16-bit indices).
pub fn u16_rows(b: &[u8]) -> String {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]).to_string()).collect::<Vec<_>>().join(" ")
}

/// One dword of a watch line: a float when its bits are a normal float, else its hex bits, so
/// integers (indices, packed 16-bit pairs) never print as a denormal "0.0000".
pub fn word(c: [u8; 4]) -> String {
    let bits = u32::from_le_bytes(c);
    let exponent = (bits >> 23) & 0xff;
    if bits == 0 {
        "0".to_owned()
    } else if exponent == 0 || exponent == 0xff {
        format!("{bits:#x}")
    } else {
        format!("{:.4}", f32::from_bits(bits))
    }
}

/// Bytes as float4 rows, for the watch lines (non-float bits in hex, see `word`).
pub fn float4_rows(b: &[u8]) -> String {
    b.chunks(16)
        .map(|row| format!("({})", row.chunks_exact(4).map(|c| word([c[0], c[1], c[2], c[3]])).collect::<Vec<_>>().join(" ")))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_holds_its_elements_and_says_when_it_passes_its_resource() {
        // A typed R32 view (format 42, 4 bytes) of 1799 elements from element 10 over a resource
        // of 0xf60 bytes: it holds its 0x1c1c bytes (as the renderer makes it, desc::buffer_span),
        // past the resource's end.
        let srv = [42, crate::desc::DIM_BUFFER, 0x1688, 0, 10, 0, 1799, 0, 0, 0];
        let s = buffer_view_span(0x1000, 0xf60, false, &srv).unwrap();
        assert_eq!((s.first, s.count, s.element, s.at, s.len, s.past_resource), (10, 1799, 4, 0x1000 + 40, 0x1c1c, true));
        assert!(s.to_string().ends_with("PAST THE RESOURCE"));
        let r = crate::desc::buffer(true, &srv);
        assert_eq!(crate::desc::buffer_span(&r, &crate::desc::Access::of(42, &r).unwrap(), 0xf60), (40, s.len), "the renderer's span");
        // The same view of 974 elements over a large resource: inside it.
        let srv = [42, crate::desc::DIM_BUFFER, 0x1688, 0, 0, 0, 974, 0, 0, 0];
        let s = buffer_view_span(0x1000, 0x10000, false, &srv).unwrap();
        assert_eq!((s.len, s.past_resource), (0xf38, false));
        assert_eq!(buffer_view_range(0x1000, 0x10000, false, &srv), Some((0x1000, 0xf38)));
    }

    #[test]
    fn asks_queue_and_each_ends_armed_or_given_up() {
        let mut q = AskQueue::default();
        assert_eq!(q.attempt(true), Attempt::<u32>::Empty);
        q.push(1);
        q.push(2);
        assert_eq!(q.attempt(true), Attempt::Armed(1), "in order");
        // The second's readback is refused: it waits, then is given up.
        for k in 1..ASK_TRIES {
            assert_eq!(q.attempt(false), Attempt::Later(k));
        }
        assert_eq!(q.attempt(false), Attempt::Dropped(2, ASK_TRIES));
        assert!(q.is_empty());
        // One refused, then ready: armed.
        q.push(3);
        assert_eq!(q.attempt(false), Attempt::Later(1));
        assert_eq!(q.attempt(true), Attempt::Armed(3));
    }

    #[test]
    fn dwords_and_indexed_reads_are_parsed() {
        assert_eq!(parse_dwords("1:0:12, 1:0:29;1:2:0+16 bad 1:2"), [
            Dwords { view: TableView { table: 1, index: 0 }, dword: 12, count: 1 },
            Dwords { view: TableView { table: 1, index: 0 }, dword: 29, count: 1 },
            Dwords { view: TableView { table: 1, index: 2 }, dword: 0, count: 16 },
        ]);
        let x = parse_indexed("1:0:12>0:4:48:16,1:0:29>1:2:4:16,1:0:12>0:4:0:16,x");
        assert_eq!(x.len(), 2, "a zero stride is refused");
        assert_eq!(x[0], Indexed { from: Dwords { view: TableView { table: 1, index: 0 }, dword: 12, count: 1 }, into: IndexedInto::View { view: TableView { table: 0, index: 4 }, stride: 48 }, count: 16 });
        assert_eq!(x[1].into, IndexedInto::View { view: TableView { table: 1, index: 2 }, stride: 4 });
        // The heap: a descriptor picked by a constant buffer's dword 17, its first 16 elements or
        // those from the base dword 12 of record 0.
        let h = parse_indexed("1:8:17>H:16, 1:8:17>H:16@1:0:12, 1:8:17>H:0, 1:8:17>H:x");
        assert_eq!(h.len(), 2, "a count of 0 or not a number is refused");
        assert_eq!(h[0], Indexed { from: Dwords { view: TableView { table: 1, index: 8 }, dword: 17, count: 1 }, into: IndexedInto::Heap { base: None }, count: 16 });
        assert_eq!(h[1].into, IndexedInto::Heap { base: Some(Dwords { view: TableView { table: 1, index: 0 }, dword: 12, count: 1 }) });
        assert_eq!(dword_rows(&[1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]), "0x1 0xffffffff");
        // Two 16-bit indices (5, 18) are a denormal as a float: shown in hex, and as u16.
        assert_eq!(float4_rows(&[5, 0, 18, 0, 0, 0, 0x80, 0x3f]), "(0x120005 1.0000)");
        assert_eq!(u16_rows(&[5, 0, 18, 0]), "5 18");
        assert_eq!(float4_rows(&[0, 0, 0, 0]), "(0)");
    }

    #[test]
    fn element_ranges_stay_in_their_view() {
        // A palette of 100 bones of 48 bytes: rows from bone 10, 16 of them.
        assert_eq!(element_range((0x1000, 4800), 10, 48, 16), Some((0x1000 + 480, 768)));
        // Near the end: cut at the view's end.
        assert_eq!(element_range((0x1000, 4800), 95, 48, 16), Some((0x1000 + 4560, 240)));
        // An index of -1 (no remap) or past the view: nothing.
        assert_eq!(element_range((0x1000, 4800), u32::MAX, 48, 16), None);
        assert_eq!(element_range((0x1000, 4800), 100, 48, 1), None);
    }

    #[test]
    fn byte_asks_belong_to_their_execute() {
        use ash::vk::Handle as _;
        let c = ProbeCfg { points: vec![], buffer: vk::Buffer::null(), size: 0, next: AtomicU64::new(0), queries: vk::QueryPool::from_raw(1), next_query: 0.into(), mesh_queries: vk::QueryPool::null(), next_mesh_query: 0.into(), asks: Default::default(), any_asks: Default::default() };
        assert!(c.asks_at(0, 5).is_empty());
        c.ask(7, 0, 5, (1, 0x1000, 0x80));
        c.ask(7, 0, 5, (2, 0x2000, 0x300));
        assert_eq!(c.asks_at(0, 5), [(1, 0x1000, 0x80), (2, 0x2000, 0x300)]);
        assert!(c.asks_at(1, 5).is_empty());
        c.ask(8, 1, 9, (3, 0x3000, 4));
        assert!(c.asks_at(0, 5).is_empty(), "an earlier Execute's asks are dropped");
        assert_eq!(c.asks_at(1, 9), [(3, 0x3000, 4)]);
    }

    #[test]
    fn mesh_queries_are_numbered_past_the_vertex_ones() {
        use ash::vk::Handle as _;
        assert_eq!(query_place(5), (false, 5));
        assert_eq!(query_place(QUERIES), (true, 0));
        assert_eq!(query_place(QUERIES + 7), (true, 7));
        let cfg = |mesh: bool| ProbeCfg { points: vec![], buffer: vk::Buffer::null(), size: 0, next: AtomicU64::new(0), queries: vk::QueryPool::from_raw(1), next_query: 0.into(), mesh_queries: if mesh { vk::QueryPool::from_raw(2) } else { vk::QueryPool::null() }, next_mesh_query: 0.into(), asks: Default::default(), any_asks: Default::default() };
        let (c, m, v) = (cfg(true), vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT);
        assert_eq!((c.take_query(v), c.take_query(m), c.take_query(m), c.take_query(v)), (Some(0), Some(QUERIES), Some(QUERIES + 1), Some(1)));
        assert_eq!(c.pool_of(QUERIES + 1), (vk::QueryPool::from_raw(2), 1));
        assert_eq!(cfg(false).take_query(m), None, "no mesh shader queries on the device");
        assert_eq!(c.take_query(vk::ShaderStageFlags::COMPUTE), None);
    }

    #[test]
    fn the_watch_filter_takes_hash_prefixes() {
        let f = watch_filter("9C21ED0B, 244ca58c;; zz ");
        assert_eq!(f, ["9c21ed0b", "244ca58c"]);
        let shaders = vec![("vs".to_owned(), "aaaa".to_owned()), ("ms".to_owned(), "9c21ed0b8e1a3435ed054dad6e953ae5".to_owned())];
        assert!(watched(&f, &shaders));
        assert!(!watched(&f, &shaders[..1]));
        assert!(!watched(&[], &shaders));
    }

    #[test]
    fn a_structured_view_covers_its_elements() {
        // An SRV of 64 elements of 48 bytes (a palette of 16 bones of 3 float4) from element 2:
        // it holds its elements, over a buffer of 2 KiB as over a larger one (desc::buffer_span).
        let srv = [0, crate::desc::DIM_BUFFER, 0x1688, 0, 2, 0, 64, 48, 0, 0];
        assert_eq!(buffer_view_range(0x1000_0000, 0x800, false, &srv), Some((0x1000_0000 + 96, 64 * 48)));
        assert_eq!(buffer_view_range(0x1000_0000, 0x10000, false, &srv), Some((0x1000_0000 + 96, 64 * 48)));
        // A raw UAV (format R32_TYPELESS, raw flag) of 16 words.
        let uav = [39, crate::desc::DIM_BUFFER, 0, 0, 16, 0, 0, 0, 1, 0];
        assert_eq!(buffer_view_range(0x2000, 0x1000, true, &uav), Some((0x2000, 64)));
        // A texture view is no range.
        assert_eq!(buffer_view_range(0x2000, 0x1000, false, &[28, 4, 0, 0, 0, 0, 0, 0, 0, 0]), None);
    }

    #[test]
    fn the_last_writer_is_the_latest_over_the_range() {
        let w = |at, len, what| WriteRec { at, len, what, execute: 1, list: 2, call: 3 };
        let log = vec![
            w(0x1000, 0x100, Wrote::CpuStore { seq: 5 }),
            w(0x1080, 0x10, Wrote::Copy { src: 0x9000 }),
            w(0x2000, 0x100, Wrote::Immediate),
            w(0x1000, 0, Wrote::RootView { shaders: "cs:x".into(), slot: 1 }),
        ];
        // The root view starts in the buffer, before the range's end: the latest candidate.
        assert_eq!(last_writer(&log, (0x1080, 0x40), (0x1000, 0x1000)).map(|r| &r.what), Some(&Wrote::RootView { shaders: "cs:x".into(), slot: 1 }));
        // Another buffer: the root view does not count; the copy is the latest over the range.
        assert_eq!(last_writer(&log, (0x1080, 0x40), (0x1080, 0x40)).map(|r| &r.what), Some(&Wrote::Copy { src: 0x9000 }));
        // Past the copy, the CPU store.
        assert_eq!(last_writer(&log, (0x10c0, 0x10), (0x10c0, 0x10)).map(|r| &r.what), Some(&Wrote::CpuStore { seq: 5 }));
        // Nothing wrote there.
        assert_eq!(last_writer(&log, (0x3000, 0x10), (0x3000, 0x10)), None);
        assert!(log[1].to_string().starts_with("copy e1 list 0x2 call 3 into 0x1080+0x10 from 0x9000"));
        // Every write over the range, oldest first; the last of them is the last writer.
        let all = writers_over(&log, (0x1080, 0x40), (0x1000, 0x1000));
        assert_eq!(all.len(), 3);
        assert_eq!(all.last().map(|w| &w.what), last_writer(&log, (0x1080, 0x40), (0x1000, 0x1000)).map(|w| &w.what));
        assert!(writers_over(&log, (0x3000, 0x10), (0x3000, 0x10)).is_empty());
    }

    #[test]
    fn a_range_is_cut_at_its_pages() {
        const P: u64 = 0x10000;
        assert_eq!(page_parts(0xc8_8765_230, 0x10000, P), [(0xc8_8760_000, 0x5230, P - 0x5230), (0xc8_8770_000, 0, 0x5230)]);
        assert_eq!(page_parts(0x20000, 0x100, P), [(0x20000, 0, 0x100)]);
        assert!(page_parts(0x20000, 0, P).is_empty());
        assert_ne!(print(&[1, 2]), print(&[2, 1]));
        assert_eq!(print(&[]), print(&[]));
    }

    #[test]
    fn rows_are_float4s() {
        let b: Vec<u8> = [1.0f32, 0.0, 0.0, 2.5, 0.5, 1.0, 0.0, 0.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        assert_eq!(float4_rows(&b), "(1.0000 0 0 2.5000) (0.5000 1.0000 0 0)");
    }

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
