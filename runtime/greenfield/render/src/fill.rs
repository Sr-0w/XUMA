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
    /// Refills of the written runs only, the bytes they read from title memory, and refills owed
    /// for writes that met none of the texture's held bytes (nothing recorded).
    pub part_fills: u64,
    pub part_bytes: u64,
    pub part_none: u64,
    /// Bytes the part refills copied out of their images and back (their boxes).
    pub part_copied: u64,
    /// Refills left out because every guard block they owed held the bytes of their last refill,
    /// and the bytes of the guard blocks found unchanged.
    pub pages_unchanged: u64,
    pub pages_unchanged_bytes: u64,
    /// Bytes of the run tables (host memory).
    pub runs_bytes: u64,
}

pub struct Fills {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// Each shape's run table: (device address, runs), in the table blocks.
    runs: HashMap<RunsKey, (u64, u32, *const u64), BuildHasherDefault<Fx>>,
    /// The runs of a shape refilled in part, by tiled offset (made at its first part refill).
    by_tiled: HashMap<RunsKey, Vec<u32>, BuildHasherDefault<Fx>>,
    /// The runs of part refills, one list a fill, read once by its detile pass.
    part_runs: crate::ring::Ring,
    done: u64,
    /// What each copy on the refill list owes, and the hashes of the guard blocks it was refilled
    /// for (with the bytes they are read into).
    owed: OwedBook,
    hashes: PageHashes,
    page_scratch: Vec<u8>,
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

// SAFETY: the run tables' host pointers point into mapped buffers `Fills` owns and never frees
// while it lives; `Fills` is used by one thread at a time (the renderer's front).
unsafe impl Send for Fills {}

/// What a copy owes its title memory since its last fill: everything (a first fill, a new page, a
/// fill put off), or bytes (title addresses, merged): `exact`, written for certain (the title's
/// exact writes, our GPU's), and `pages`, guard blocks where a store may have been (refilled only
/// if their bytes changed: [`PageHashes`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Owed {
    Whole,
    Part { exact: Vec<(u64, u64)>, pages: Vec<(u64, u64)> },
}

/// Ranges merged: sorted, overlapping and touching ones joined.
fn merged(mut a: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    a.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(a.len());
    for (at, n) in a {
        match out.last_mut() {
            Some(l) if at <= l.0 + l.1 => l.1 = l.1.max(at + n - l.0),
            _ => out.push((at, n)),
        }
    }
    out
}

impl Owed {
    /// Bytes written for certain.
    pub fn exact(ranges: Vec<(u64, u64)>) -> Owed {
        Owed::Part { exact: merged(ranges), pages: Vec::new() }
    }

    /// What a derived invalidation of a texture copy owes: the bytes the registry names, by
    /// writer; the whole texture for a new identity or a whole exact write.
    pub fn of(inv: &umem::derived::Invalidation) -> Owed {
        Owed::owed(inv.cause, inv.whole, &inv.ranges)
    }

    fn owed(cause: umem::derived::Cause, whole: bool, ranges: &[(u64, u64, umem::derived::Writer)]) -> Owed {
        use umem::derived::{Cause, Writer};
        match cause {
            Cause::Mapping => Owed::Whole,
            // Every byte it was made from written exactly: no read-back is worth it.
            Cause::Content if whole => Owed::Whole,
            // (A content change names its bytes; none named would be a registry fault: the whole.)
            _ if ranges.is_empty() => Owed::Whole,
            _ => Owed::Part {
                exact: merged(ranges.iter().filter(|r| r.2 != Writer::TitlePage).map(|r| (r.0, r.1)).collect()),
                pages: merged(ranges.iter().filter(|r| r.2 == Writer::TitlePage).map(|r| (r.0, r.1)).collect()),
            },
        }
    }

    /// `more` owed too: the union (a part beside the whole is the whole).
    pub fn add(&mut self, more: Owed) {
        match (&mut *self, more) {
            (Owed::Whole, _) => {}
            (_, Owed::Whole) => *self = Owed::Whole,
            (Owed::Part { exact, pages }, Owed::Part { exact: e2, pages: p2 }) => {
                exact.extend(e2);
                *exact = merged(std::mem::take(exact));
                pages.extend(p2);
                *pages = merged(std::mem::take(pages));
            }
        }
    }
}

/// The hash of each guard block's bytes (title address, length) as a copy's last refill read
/// them, per copy: a guard note over a block whose bytes hash the same changed nothing the copy
/// holds, and is not refilled. Dropped for a block an exact write or our GPU's touched since (the
/// copy then holds bytes the hash does not describe), and for the whole copy at a whole fill.
#[derive(Default)]
pub struct PageHashes(HashMap<u64, Vec<(u64, u64, u64)>, BuildHasherDefault<Fx>>);

impl PageHashes {
    /// `owed` for copy `id`, its guard blocks checked: those whose bytes (`read`: the title's
    /// bytes now, `None` when they cannot be read) hash as at the copy's last refill of them are
    /// dropped; the others stay owed and their hashes are kept for the next note. Returns what is
    /// still owed and the bytes of guard blocks found unchanged.
    pub fn check(&mut self, id: u64, owed: Owed, mut read: impl FnMut(u64, u64) -> Option<u64>) -> (Owed, u64) {
        let Owed::Part { exact, pages } = owed else {
            self.0.remove(&id);
            return (Owed::Whole, 0);
        };
        let known = self.0.entry(id).or_default();
        // Blocks a certain write touched: their hashes describe bytes the copy no longer holds.
        known.retain(|&(a, n, _)| !exact.iter().any(|&(e, m)| e < a + n && a < e + m));
        let mut keep = Vec::with_capacity(pages.len());
        let mut unchanged = 0;
        for (a, n) in pages {
            let h = read(a, n);
            let before = known.iter().position(|k| k.0 == a && k.1 == n);
            match (h, before) {
                (Some(h), Some(k)) if known[k].2 == h => unchanged += n,
                (Some(h), Some(k)) => {
                    known[k].2 = h;
                    keep.push((a, n));
                }
                (Some(h), None) => {
                    known.retain(|k| !(k.0 < a + n && a < k.0 + k.1));
                    known.push((a, n, h));
                    keep.push((a, n));
                }
                (None, k) => {
                    if let Some(k) = k {
                        known.swap_remove(k);
                    }
                    keep.push((a, n));
                }
            }
        }
        if known.is_empty() {
            self.0.remove(&id);
        }
        (Owed::Part { exact, pages: keep }, unchanged)
    }

    /// Copy `id` was filled whole, or went.
    pub fn forget(&mut self, id: u64) {
        self.0.remove(&id);
    }
}

/// The hash of `bytes` (64-bit FNV-1a over words, then the tail).
pub fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut words = bytes.chunks_exact(8);
    for w in &mut words {
        h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x0100_0000_01b3);
    }
    for &b in words.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    h ^ bytes.len() as u64
}

/// What each copy on the refill list owes since its last fill (pure: the refill path's book).
#[derive(Default)]
pub struct OwedBook(HashMap<u64, Owed, BuildHasherDefault<Fx>>);

impl OwedBook {
    /// Copy `id` owes `more` too.
    pub fn owe(&mut self, id: u64, more: Owed) {
        match self.0.get_mut(&id) {
            Some(o) => o.add(more),
            None => {
                self.0.insert(id, more);
            }
        }
    }

    /// What copy `id` owes, taken for its refill (a copy the book does not know owes the whole:
    /// it was never filled, or its fill was put off before anything was owed).
    pub fn take(&mut self, id: u64) -> Owed {
        self.0.remove(&id).unwrap_or(Owed::Whole)
    }

    /// Copy `id` was filled whole, or went: it owes nothing.
    pub fn forget(&mut self, id: u64) {
        self.0.remove(&id);
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }
}

/// The runs (indices into a shape's packed table: `(tiled | words << 40, linear)` pairs) whose
/// tiled bytes meet `ranges` (offsets in the texture's title memory, merged, sorted), ascending.
/// `by_tiled`: the runs' indices sorted by tiled offset. Runs do not overlap in title memory.
fn runs_meeting(packed: &[u64], by_tiled: &[u32], ranges: &[(u64, u64)]) -> Vec<u32> {
    let tiled = |i: u32| packed[2 * i as usize] & ((1 << 40) - 1);
    let len = |i: u32| (packed[2 * i as usize] >> 40) * 4;
    let mut out = Vec::new();
    for &(at, n) in ranges {
        // The first run that ends past `at`: runs are disjoint, so their ends follow their starts.
        let mut k = by_tiled.partition_point(|&i| tiled(i) + len(i) <= at);
        while k < by_tiled.len() && tiled(by_tiled[k]) < at + n {
            out.push(by_tiled[k]);
            k += 1;
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The bytes of one subresource a part refill touches, as a box of its linear contents:
/// bytes `x0..x1` of rows `y0..y1` of slices `z0..z1` (x aligned to the texel block and to 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bx {
    x0: u64,
    x1: u64,
    y0: u64,
    y1: u64,
    z0: u64,
    z1: u64,
}

impl Bx {
    /// The box of `len` bytes at offset `rel` of a subresource of `row` bytes a row, `rows` rows.
    fn of(rel: u64, len: u64, row: u64, rows: u64) -> Bx {
        let slice = row * rows;
        let (z, zl) = (rel / slice, (rel + len - 1) / slice);
        if z != zl {
            return Bx { x0: 0, x1: row, y0: 0, y1: rows, z0: z, z1: zl + 1 };
        }
        let w = rel % slice;
        let (y, yl) = (w / row, (w + len - 1) / row);
        if y != yl {
            return Bx { x0: 0, x1: row, y0: y, y1: yl + 1, z0: z, z1: z + 1 };
        }
        Bx { x0: w % row, x1: w % row + len, y0: y, y1: y + 1, z0: z, z1: z + 1 }
    }

    fn join(self, o: Bx) -> Bx {
        Bx { x0: self.x0.min(o.x0), x1: self.x1.max(o.x1), y0: self.y0.min(o.y0), y1: self.y1.max(o.y1), z0: self.z0.min(o.z0), z1: self.z1.max(o.z1) }
    }

    /// Widened to whole texel blocks of `element` bytes and to 4 bytes (copy offsets), inside the row.
    fn aligned(self, element: u64, row: u64) -> Bx {
        let a = if element % 4 == 0 { element } else { element * 4 / gcd(element, 4) };
        Bx { x0: self.x0 / a * a, x1: self.x1.next_multiple_of(a).min(row), ..self }
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// A part refill's work: the packed runs meeting `rel` that land in a subresource `held` keeps,
/// the box each subresource is touched in, and the runs' bytes. Contents are laid out by
/// subresource, in order.
#[allow(clippy::type_complexity)]
fn pick(packed: &[u64], by_tiled: &[u32], rel: &[(u64, u64)], subs: &[frame::texture::Subresource], element: u64, held: impl Fn(&frame::texture::Subresource) -> bool) -> (Vec<u64>, Vec<Option<Bx>>, u64) {
    let mut boxes: Vec<Option<Bx>> = vec![None; subs.len()];
    let mut runs: Vec<u64> = Vec::new();
    let mut bytes = 0;
    for i in runs_meeting(packed, by_tiled, rel) {
        let (a, b) = (packed[2 * i as usize], packed[2 * i as usize + 1]);
        let k = subs.partition_point(|s| s.offset + s.size <= b);
        let Some(s) = subs.get(k).filter(|s| held(s)) else { continue };
        let len = (a >> 40) * 4;
        let bx = Bx::of(b - s.offset, len, u64::from(s.row_bytes), u64::from(s.rows)).aligned(element, u64::from(s.row_bytes));
        boxes[k] = Some(boxes[k].map_or(bx, |o| o.join(bx)));
        runs.extend_from_slice(&[a, b]);
        bytes += len;
    }
    (runs, boxes, bytes)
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
            Ok(Self { pipeline, layout, runs: HashMap::default(), by_tiled: HashMap::default(), part_runs: crate::ring::Ring::new("xuma fill part runs", vk::BufferUsageFlags::STORAGE_BUFFER, vk::BufferUsageFlags2KHR::empty(), Place::Host, 4 << 20), done: 0, owed: OwedBook::default(), hashes: PageHashes::default(), page_scratch: Vec::new(), tables: Vec::new(), staging: RetireQueue::new(), pool: StagingPool::new(), stats: FillStats::default(), unfilled: HashMap::new(), xor_filled: HashMap::new() })
        }
    }

    /// The device runs of `info`'s shape (made once): packed `(tiled | words << 40, linear)`.
    fn runs(&mut self, g: &Gpu, info: &TextureInfo) -> Option<(u64, u32)> {
        let key = runs_key(info);
        if let Some(&(addr, n, _)) = self.runs.get(&key) {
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
        let host = b.ptr.wrapping_add(*head as usize) as *const u64;
        *head += take;
        self.runs.insert(key, (addr, n, host));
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
        let regions: Vec<vk::BufferImageCopy> = info.subresources.iter().filter(|s| held(img, s)).map(|s| region(img, s, soff + s.offset)).collect();
        tape.copy_to_image(sbuf, img.image, &regions);
        // Reads and writes after it (a second fill of the same image in one setup writes after
        // this one: write after write, found by sync validation in xr17).
        tape.barrier(&[MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: S::ALL_COMMANDS, dst_access: A::MEMORY_READ | A::MEMORY_WRITE }], &[]);
        self.stats.fills += 1;
        self.stats.bytes += info.contents_bytes;
        self.staging.push(use_value, staging);
        Filled::Done
    }

    /// Records the refill of `img` for what it owes (`Owed`): the whole texture as [`Fills::fill`],
    /// or only the runs whose tiled bytes the reported writes met. A part refill reads the
    /// subresources it touches out of the image into staging, detiles the written runs over them
    /// from title memory, and copies those subresources back: the bytes nobody wrote stay as
    /// the image holds them (what title memory held at the last fill, or what the GPU wrote since,
    /// the authority for those: C8.7). The old renderer and this one filled the whole texture for
    /// any write (xr76: 216k refills, 121 GB with the first fills; vk179: a 64 KiB guard report
    /// refilled a whole texture).
    pub fn refill(&mut self, g: &Gpu, tape: &mut Tape, img: &Image, use_value: u64, owed: &Owed) -> Filled {
        let info = &img.info;
        let (Owed::Part { exact, pages }, Source::TitleMemory { address, tiled_bytes }) = (owed, info.source) else {
            return self.fill(g, tape, img, use_value);
        };
        let ranges = merged(exact.iter().chain(pages).copied().collect());
        if img.depth || info.contents_bytes == 0 || matches!(info.tiling, Tiling::Unknown(_)) {
            return self.fill(g, tape, img, use_value);
        }
        let rel: Vec<(u64, u64)> = ranges
            .iter()
            .filter_map(|&(a, n)| {
                let (lo, hi) = (a.max(address), (a + n).min(address + tiled_bytes));
                (lo < hi).then(|| (lo - address, hi - lo))
            })
            .collect();
        if rel.is_empty() {
            self.stats.part_none += 1;
            return Filled::Done;
        }
        let Some((_, _)) = self.runs(g, info) else {
            self.note("no detile runs for its shape", info);
            return Filled::Never;
        };
        let key = runs_key(info);
        let (_, n, host) = self.runs[&key];
        // SAFETY: the shape's packed runs, `n` pairs in a mapped table block `Fills` keeps.
        let packed = unsafe { std::slice::from_raw_parts(host, 2 * n as usize) };
        let order = self.by_tiled.entry(key).or_insert_with(|| {
            let mut v: Vec<u32> = (0..n).collect();
            v.sort_unstable_by_key(|&i| packed[2 * i as usize] & ((1 << 40) - 1));
            v
        });
        let subs = &info.subresources;
        let (runs, boxes, bytes) = pick(packed, order, &rel, subs, u64::from(info.element_bytes.max(1)), |s| held(img, s));
        if runs.is_empty() {
            self.stats.part_none += 1;
            return Filled::Done;
        }
        // (Never the whole fill for a part, however large: title memory is current only on the
        // bytes named. A copy the GPU wrote holds its own bytes elsewhere, and a partial
        // write-back leaves the others older in title memory; a whole fill would lose them.)
        let _ = bytes;
        // The staging spans the touched subresources (the detile writes runs at their contents'
        // offsets); only their boxes go through the copies.
        let lo = subs.iter().zip(&boxes).filter(|x| x.1.is_some()).map(|x| x.0.offset).min().unwrap_or(0);
        let hi = subs.iter().zip(&boxes).filter(|x| x.1.is_some()).map(|x| x.0.offset + x.0.size).max().unwrap_or(0);
        let Some((staging, sbuf, saddr, soff)) = self.pool.alloc(g, hi - lo, use_value, &mut self.stats) else {
            self.stats.later += 1;
            return Filled::Later;
        };
        let Ok((ri, ro)) = self.part_runs.alloc(g, runs.len() as u64 * 8, 16, u32::MAX, use_value, self.done) else {
            self.pool.release(g, staging);
            self.stats.later += 1;
            return Filled::Later;
        };
        let rb = self.part_runs.buffer(ri);
        // SAFETY: the lease just taken, `runs.len()` words; no running work reads it.
        unsafe { rb.write(ro, std::slice::from_raw_parts(runs.as_ptr().cast::<u8>(), runs.len() * 8)) };
        let count = (runs.len() / 2) as u32;
        let regions: Vec<vk::BufferImageCopy> = subs.iter().zip(&boxes).filter_map(|(s, b)| Some(region_box(img, s, soff + s.offset - lo, (*b)?))).collect();
        self.stats.part_copied += regions.iter().map(|r| u64::from(r.image_extent.width.div_ceil(info.block.max(1))) * u64::from(info.element_bytes) * u64::from(r.image_extent.height.div_ceil(info.block.max(1))) * u64::from(r.image_extent.depth)).sum::<u64>();
        let mut push = [0u8; 28];
        push[0..8].copy_from_slice(&(g.mem.device_bias() + address).to_le_bytes());
        // Linear offsets are the contents'; the staging holds them from `lo`.
        push[8..16].copy_from_slice(&saddr.wrapping_sub(lo).to_le_bytes());
        push[16..24].copy_from_slice(&(rb.addr + ro).to_le_bytes());
        push[24..28].copy_from_slice(&count.to_le_bytes());
        type S = vk::PipelineStageFlags2;
        type A = vk::AccessFlags2;
        // The image as its last writer left it, then title memory as the GPU last wrote it.
        tape.barrier(&[MemBarrier { src_stage: S::ALL_COMMANDS, src_access: A::MEMORY_WRITE, dst_stage: S::COPY, dst_access: A::TRANSFER_READ }], &[]);
        tape.copy_from_image(img.image, sbuf, &regions);
        tape.barrier(&[MemBarrier { src_stage: S::COPY | S::ALL_COMMANDS, src_access: A::TRANSFER_WRITE | A::MEMORY_WRITE, dst_stage: S::COMPUTE_SHADER, dst_access: A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE }], &[]);
        tape.op(Op::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline: self.pipeline });
        tape.push_constants(self.layout, 0, &push);
        tape.op(Op::Dispatch { x: count.div_ceil(64), y: 1, z: 1 });
        // The detiled runs to the copy back, and the read-back's reads of the image before the
        // copy writes it.
        tape.barrier(&[MemBarrier { src_stage: S::COMPUTE_SHADER | S::COPY, src_access: A::SHADER_STORAGE_WRITE, dst_stage: S::COPY, dst_access: A::TRANSFER_READ | A::TRANSFER_WRITE }], &[]);
        tape.copy_to_image(sbuf, img.image, &regions);
        tape.barrier(&[MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: S::ALL_COMMANDS, dst_access: A::MEMORY_READ | A::MEMORY_WRITE }], &[]);
        self.stats.fills += 1;
        self.stats.part_fills += 1;
        self.stats.part_bytes += bytes;
        self.stats.bytes += bytes;
        self.staging.push(use_value, staging);
        Filled::Done
    }

    /// Copy `id` owes `more` since its last fill (merged with what it owed).
    pub fn owe(&mut self, id: u64, more: Owed) {
        self.owed.owe(id, more);
    }

    /// Copy `id` went (or its owed fill is no more): what it owed is dropped.
    pub fn forget(&mut self, id: u64) {
        self.owed.forget(id);
        self.hashes.forget(id);
    }

    /// The refill of copy `id` (`img`) for what it owes ([`Fills::refill`]); put off, it still owes
    /// it.
    pub fn refill_owed(&mut self, g: &Gpu, tape: &mut Tape, id: u64, img: &Image, use_value: u64) -> Filled {
        let owed = self.owed.take(id);
        // Guard blocks whose bytes are those of the copy's last refill of them: nothing to fill.
        let scratch = &mut self.page_scratch;
        let (owed, unchanged) = self.hashes.check(id, owed, |a, n| {
            scratch.resize(n as usize, 0);
            crate::selfread::read(a, scratch).then(|| hash_bytes(scratch))
        });
        self.stats.pages_unchanged_bytes += unchanged;
        if let Owed::Part { exact, pages } = &owed {
            if exact.is_empty() && pages.is_empty() {
                self.stats.pages_unchanged += 1;
                return Filled::Done;
            }
        }
        let r = self.refill(g, tape, img, use_value, &owed);
        if r == Filled::Later {
            // Nothing was filled: the hashes just kept describe bytes the copy does not hold.
            self.hashes.forget(id);
            self.owe(id, owed);
        }
        r
    }

    /// Frees the staging buffers whose fills the GPU completed.
    pub fn completed(&mut self, g: &Gpu, done: u64) {
        self.done = self.done.max(done);
        let pool = &mut self.pool;
        self.staging.drain(done, |b| pool.release(g, b));
        pool.completed(g, done);
        self.stats.staging_blocks = staging_blocks();
    }
}

/// Whether the image holds the title's level of subresource `s` (its level 0 is the title's
/// `img.base`).
fn held(img: &Image, s: &frame::texture::Subresource) -> bool {
    s.mip >= img.base && s.mip - img.base < img.mips
}

/// The copy between subresource `s` of `img` and its linear bytes at `buffer_offset`.
fn region(img: &Image, s: &frame::texture::Subresource, buffer_offset: u64) -> vk::BufferImageCopy {
    let info = &img.info;
    vk::BufferImageCopy {
        buffer_offset,
        buffer_row_length: s.row_bytes / info.element_bytes.max(1) * info.block.max(1),
        buffer_image_height: s.rows * info.block.max(1),
        image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: s.mip - img.base, base_array_layer: s.layer, layer_count: 1 },
        image_offset: vk::Offset3D::default(),
        image_extent: vk::Extent3D { width: s.width, height: s.height, depth: s.depth },
    }
}

/// The copy of box `b` of subresource `s` of `img`, whose linear contents start at `base` in the
/// buffer.
fn region_box(img: &Image, s: &frame::texture::Subresource, base: u64, b: Bx) -> vk::BufferImageCopy {
    let info = &img.info;
    let (eb, blk) = (u64::from(info.element_bytes.max(1)), info.block.max(1));
    let (row, slice) = (u64::from(s.row_bytes), u64::from(s.row_bytes) * u64::from(s.rows));
    let (tx0, tx1) = ((b.x0 / eb) as u32 * blk, ((b.x1 / eb) as u32 * blk).min(s.width));
    let (ty0, ty1) = (b.y0 as u32 * blk, (b.y1 as u32 * blk).min(s.height));
    vk::BufferImageCopy {
        buffer_offset: base + b.z0 * slice + b.y0 * row + b.x0,
        buffer_row_length: s.row_bytes / info.element_bytes.max(1) * blk,
        buffer_image_height: s.rows * blk,
        image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: s.mip - img.base, base_array_layer: s.layer, layer_count: 1 },
        image_offset: vk::Offset3D { x: tx0 as i32, y: ty0 as i32, z: b.z0 as i32 },
        image_extent: vk::Extent3D { width: tx1 - tx0, height: ty1 - ty0, depth: (b.z1 - b.z0) as u32 },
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

#[cfg(test)]
mod tests {
    use super::*;
    use frame::d3d::ResourceDesc;
    use frame::texture::{TexKey, TextureInfo};

    /// The packed table `Fills::runs` makes, and its order by tiled offset.
    fn table(info: &TextureInfo) -> (Vec<u64>, Vec<u32>) {
        let mut packed = Vec::new();
        for [t, l, n] in info.detile_runs().unwrap() {
            packed.extend_from_slice(&[t | (n >> 2) << 40, l]);
        }
        let mut order: Vec<u32> = (0..(packed.len() / 2) as u32).collect();
        order.sort_unstable_by_key(|&i| packed[2 * i as usize] & ((1 << 40) - 1));
        (packed, order)
    }

    /// The detile pass on the CPU: each packed run copied from `tiled` to `out`.
    fn detile(packed: &[u64], tiled: &[u8], out: &mut [u8]) {
        for r in packed.chunks(2) {
            let (t, n, l) = ((r[0] & ((1 << 40) - 1)) as usize, ((r[0] >> 40) * 4) as usize, r[1] as usize);
            out[l..l + n].copy_from_slice(&tiled[t..t + n]);
        }
    }

    /// A part refill (the written runs detiled over what the image holds, in the subresources they
    /// touch) gives exactly the whole fill of the new title memory, for swizzled mip chains, an XOR
    /// mode, an array and a texture held from level 2; and reads far less than the whole for a
    /// small write. Writes past the texture, and between its runs, read nothing.
    #[test]
    fn a_part_refill_of_the_written_runs_gives_the_whole_fill() {
        let mk = |width: u64, height: u32, depth: u16, mips: u16, format: u32, layout: u32| ResourceDesc { dimension: 3, alignment: 0, width, height, depth_or_array: depth, mips, format, samples: 1, quality: 0, layout, flags: 0 };
        let mut cases: Vec<TextureInfo> = [mk(512, 256, 1, 0, 71, 0), mk(1024, 1024, 1, 0, 28, 0), mk(256, 256, 6, 0, 98, 0), mk(513, 357, 1, 1, 28, 0x100 | 27), mk(2048, 2048, 1, 0, 98, 0)]
            .into_iter()
            .map(|d| TextureInfo::build(TexKey::Object(1), d, Some(0x10000), None, 0).unwrap())
            .collect();
        let mut held_from = TextureInfo::build(TexKey::Placed { address: 0x10000, desc: [0; 14] }, mk(512, 256, 1, 0, 71, 0), Some(0x10000), None, 0).unwrap();
        held_from.hold_from(2);
        cases.push(held_from);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for info in &cases {
            let Source::TitleMemory { address, tiled_bytes } = info.source else { panic!("{:?}", info.source) };
            assert!(info.subresources.windows(2).all(|w| w[0].offset + w[0].size <= w[1].offset), "subresources in order");
            let (packed, order) = table(info);
            let mut memory: Vec<u8> = (0..tiled_bytes).map(|_| rnd() as u8).collect();
            let mut image = vec![0u8; info.contents_bytes as usize];
            detile(&packed, &memory, &mut image);
            for round in 0..8 {
                // A few writes: small ones, one 64 KiB guard block, one past the end.
                let mut after = memory.clone();
                let mut owed = Owed::exact(vec![]);
                for k in 0..3 {
                    let n = if k == 0 && round % 2 == 0 { 0x10000 } else { 1 + rnd() % 300 };
                    let at = rnd() % tiled_bytes;
                    let end = (at + n).min(tiled_bytes);
                    for b in &mut after[at as usize..end as usize] {
                        *b = rnd() as u8;
                    }
                    owed.add(Owed::exact(vec![(address + at, n)]));
                }
                owed.add(Owed::exact(vec![(address + tiled_bytes + 16, 64)]));
                let Owed::Part { exact: ranges, .. } = &owed else { unreachable!() };
                let rel: Vec<(u64, u64)> = ranges.iter().filter_map(|&(a, n)| {
                    let (lo, hi) = (a.max(address), (a + n).min(address + tiled_bytes));
                    (lo < hi).then(|| (lo - address, hi - lo))
                }).collect();
                let (runs, boxes, bytes) = pick(&packed, &order, &rel, &info.subresources, u64::from(info.element_bytes.max(1)), |_| true);
                // As the pass does: the boxes read out of the image into a staging of garbage, the
                // runs detiled over it, the boxes copied back. A run outside its box would be lost.
                let mut staging: Vec<u8> = (0..image.len()).map(|_| rnd() as u8).collect();
                let each = |f: &mut dyn FnMut(usize, usize)| {
                    for (s, b) in info.subresources.iter().zip(&boxes) {
                        let Some(b) = b else { continue };
                        let (row, slice) = (u64::from(s.row_bytes), u64::from(s.row_bytes) * u64::from(s.rows));
                        for z in b.z0..b.z1 {
                            for y in b.y0..b.y1 {
                                let at = (s.offset + z * slice + y * row + b.x0) as usize;
                                f(at, (b.x1 - b.x0) as usize);
                            }
                        }
                    }
                };
                each(&mut |at, n| staging[at..at + n].copy_from_slice(&image[at..at + n]));
                detile(&runs, &after, &mut staging);
                let mut part = image.clone();
                each(&mut |at, n| part[at..at + n].copy_from_slice(&staging[at..at + n]));
                for (s, b) in info.subresources.iter().zip(&boxes) {
                    if b.is_none() {
                        assert_eq!(part[s.offset as usize..][..s.size as usize], image[s.offset as usize..][..s.size as usize], "untouched subresource kept");
                    }
                }
                let mut whole = vec![0u8; info.contents_bytes as usize];
                detile(&packed, &after, &mut whole);
                assert_eq!(part, whole, "{}x{} fmt {} round {round}", info.width, info.height, info.format);
                if info.contents_bytes >= 1 << 20 && round % 2 == 1 {
                    assert!(bytes * 8 < info.contents_bytes, "{bytes} of {} read for three small writes", info.contents_bytes);
                    // The boxes copied out and back: a fraction of the texture, not its levels.
                    let mut copied = 0usize;
                    each(&mut |_, n| copied += n);
                    assert!((copied as u64) * 4 < info.contents_bytes, "{copied} of {} copied for three small writes", info.contents_bytes);
                }
                // The next round starts from what this one left.
                image = whole;
                memory = after;
            }
        }
    }

    /// What a copy owes merges: overlapping and touching ranges join, the whole absorbs a part.
    #[test]
    fn owed_bytes_merge_and_the_whole_absorbs_them() {
        let mut o = Owed::exact(vec![(10, 5)]);
        o.add(Owed::exact(vec![(30, 5), (14, 6)]));
        assert_eq!(o, Owed::exact(vec![(10, 10), (30, 5)]));
        o.add(Owed::exact(vec![(20, 10)]));
        assert_eq!(o, Owed::exact(vec![(10, 25)]));
        o.add(Owed::Whole);
        assert_eq!(o, Owed::Whole);
        o.add(Owed::exact(vec![(0, 1)]));
        assert_eq!(o, Owed::Whole);
    }

    /// The refill path's book: a refill put off (`Later`) owes again what it owed, merged with
    /// the writes reported meanwhile; a first fill (whole) forgets what was owed before it; a copy
    /// nothing was owed for is refilled whole.
    #[test]
    fn a_refill_put_off_owes_again_what_it_owed() {
        let mut b = OwedBook::default();
        assert_eq!(b.take(7), Owed::Whole, "unknown: whole");
        b.owe(7, Owed::exact(vec![(100, 10)]));
        let taken = b.take(7);
        assert_eq!(taken, Owed::exact(vec![(100, 10)]));
        assert_eq!(b.len(), 0);
        // Put off: owed again, and a write reported before the retry joins it.
        b.owe(7, taken);
        b.owe(7, Owed::exact(vec![(105, 20)]));
        assert_eq!(b.take(7), Owed::exact(vec![(100, 25)]));
        // A first fill put off owes the whole, whatever was reported.
        b.owe(8, Owed::exact(vec![(0, 4)]));
        b.forget(8);
        b.owe(8, Owed::Whole);
        b.owe(8, Owed::exact(vec![(0, 4)]));
        assert_eq!(b.take(8), Owed::Whole);
        // Gone: nothing kept.
        b.owe(9, Owed::Whole);
        b.forget(9);
        assert_eq!(b.len(), 0);
    }

    /// What an invalidation owes: a new identity or a whole exact write the whole texture; a
    /// part write, a guard block or our GPU's write the bytes the registry names, merged.
    #[test]
    fn an_invalidation_owes_the_bytes_it_names() {
        use umem::derived::{Cause, Writer};
        let of = |c: Cause, w: bool, r: &[(u64, u64, Writer)]| Owed::owed(c, w, r);
        let part = |exact: Vec<(u64, u64)>, pages: Vec<(u64, u64)>| Owed::Part { exact, pages };
        assert_eq!(of(Cause::Mapping, false, &[]), Owed::Whole);
        assert_eq!(of(Cause::Content, true, &[(0x1000, 0x100, Writer::Title)]), Owed::Whole);
        assert_eq!(of(Cause::Content, false, &[(0x1080, 0x10, Writer::Title), (0x1000, 0x100, Writer::Title)]), part(vec![(0x1000, 0x100)], vec![]));
        // A guard block is a page to check; the title's exact write and our GPU's are certain.
        assert_eq!(
            of(Cause::Content, false, &[(0x10000, 0x10000, Writer::TitlePage), (0x10100, 0x10, Writer::Title), (0x20, 4, Writer::Gpu)]),
            part(vec![(0x20, 4), (0x10100, 0x10)], vec![(0x10000, 0x10000)])
        );
        assert_eq!(of(Cause::Content, false, &[]), Owed::Whole, "no bytes named: the whole");
    }

    /// A guard note over a block whose bytes hash as at the copy's last refill of it is left out;
    /// a changed block, an unreadable one, and a block a certain write touched since are refilled;
    /// a whole fill forgets the hashes.
    #[test]
    fn a_guard_block_whose_bytes_did_not_change_is_not_refilled() {
        let mut memory: HashMap<u64, u64> = HashMap::new();
        memory.insert(0x10000, 1);
        memory.insert(0x20000, 2);
        let page = |a: u64| Owed::Part { exact: vec![], pages: vec![(a, 0x10000)] };
        let mut h = PageHashes::default();
        let check = |h: &mut PageHashes, o: Owed, m: &HashMap<u64, u64>| h.check(7, o, |a, _| m.get(&a).copied());
        // First note: no hash yet, refilled, hash kept.
        assert_eq!(check(&mut h, page(0x10000), &memory), (page(0x10000), 0));
        // The same bytes: nothing owed.
        assert_eq!(check(&mut h, page(0x10000), &memory), (Owed::Part { exact: vec![], pages: vec![] }, 0x10000));
        // Changed: refilled, and the new hash kept.
        memory.insert(0x10000, 3);
        assert_eq!(check(&mut h, page(0x10000), &memory).0, page(0x10000));
        assert_eq!(check(&mut h, page(0x10000), &memory).1, 0x10000);
        // A certain write in the block (title or GPU) drops its hash: the next note refills even
        // if the bytes read as before (the copy holds what that write put there).
        let both = Owed::Part { exact: vec![(0x10010, 4)], pages: vec![] };
        check(&mut h, both, &memory);
        assert_eq!(check(&mut h, page(0x10000), &memory).0, page(0x10000));
        // Unreadable: refilled, no hash.
        let mut h2 = PageHashes::default();
        assert_eq!(h2.check(9, page(0x30000), |_, _| None), (page(0x30000), 0));
        assert_eq!(h2.check(9, page(0x30000), |_, _| None).0, page(0x30000));
        // A whole fill forgets.
        assert_eq!(check(&mut h, Owed::Whole, &memory).0, Owed::Whole);
        assert_eq!(check(&mut h, page(0x10000), &memory).0, page(0x10000), "after a whole fill the first note refills");
        // Hashing: equal bytes equal, a byte changed differs.
        assert_eq!(hash_bytes(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), hash_bytes(&[1, 2, 3, 4, 5, 6, 7, 8, 9]));
        assert_ne!(hash_bytes(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), hash_bytes(&[1, 2, 3, 4, 5, 6, 7, 8, 8]));
    }
}
