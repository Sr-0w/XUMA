//! Texture contents from title memory: the GPU detile (`shaders/detile.comp`) reads the texture's
//! tiled bytes straight from the title window (device address = title address + umem's bias;
//! a page nothing is bound to reads zeros), writes its linear contents into a staging buffer, and
//! a buffer-to-image copy puts them in the image. All of it goes into a tape: it runs on the
//! queue, in the title's order, before the work recorded after it.
//!
//! The runs of a texture shape are made once and kept on the device (`RunsKey`). The staging
//! buffers go back after the GPU passed the fill's timeline value; with none free the fill is put
//! off to a later submission, never waited for. A submission's fills are batched and recorded by
//! [`Fills::flush`] behind one barrier sequence with exact stages. A refill of written bytes
//! detiles only the runs they meet (one span of the shape's runs sorted by tiled offset) and copies
//! only the boxes they touch.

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
    /// Textures whose title memory lies past the GPU's title window (rule 32): never read.
    pub outside_window: u64,
    pub runs_failed: u64,
    pub depth_skipped: u64,
    pub runs_shapes: u64,
    /// Time (microseconds): shapes' runs found or made, staging taken.
    pub runs_us: u64,
    pub staging_us: u64,
    /// Staging ring blocks alive.
    pub staging_blocks: u64,
    /// Fills put off because the staging ring was at its bound or the card refused a block (no
    /// CPU wait: the fill goes with a later submission).
    pub staging_full: u64,
    /// Fills put off for want of staging memory (tried again later), and the device's refusals of
    /// a staging block that a wait for the GPU answered instead.
    pub later: u64,
    /// Refills of the written runs only, the bytes they read from title memory, and refills owed
    /// for writes that met none of the texture's held bytes (nothing recorded).
    pub part_fills: u64,
    pub part_bytes: u64,
    pub part_none: u64,
    /// Batches of fills recorded (one barrier sequence each).
    pub batches: u64,
    /// Bytes the part refills copied out of their images and back (their boxes).
    pub part_copied: u64,

    /// Bytes of the run tables (host memory).
    pub runs_bytes: u64,
}

pub struct Fills {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    /// Each shape's run table: (device address, runs), in the table blocks.
    runs: HashMap<RunsKey, ShapeRuns, BuildHasherDefault<Fx>>,
    /// The fills recorded since the last [`Fills::flush`], emitted together under one barrier
    /// sequence, and the timeline value of the submission they belong to.
    batch: Batch,
    batch_value: u64,
    /// What each copy on the refill list owes.
    owed: OwedBook,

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
/// fill put off), or the bytes written (title addresses, merged), by whatever writer: the title's
/// exact writes, the guards' blocks, our GPU's writes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Owed {
    Whole,
    Ranges(Vec<(u64, u64)>),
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
    /// These bytes.
    pub fn exact(ranges: Vec<(u64, u64)>) -> Owed {
        Owed::Ranges(merged(ranges))
    }

    /// What a derived invalidation of a texture copy owes: the bytes the registry names, by
    /// writer; the whole texture for a new identity or a whole exact write.
    pub fn of(inv: &umem::derived::Invalidation) -> Owed {
        Owed::owed(inv.cause, inv.whole, &inv.ranges)
    }

    fn owed(cause: umem::derived::Cause, whole: bool, ranges: &[(u64, u64, umem::derived::Writer)]) -> Owed {
        use umem::derived::Cause;
        match cause {
            Cause::Mapping => Owed::Whole,
            // Every byte it was made from written exactly: no read-back is worth it.
            Cause::Content if whole => Owed::Whole,
            // (A content change names its bytes; none named would be a registry fault: the whole.)
            _ if ranges.is_empty() => Owed::Whole,
            // (A guard block is refilled as named, as a write: checking that its bytes changed
            // costs more than the part refill it would save; measured: docs/xuma/audit/stream-rt.md.)
            _ => Owed::Ranges(merged(ranges.iter().map(|r| (r.0, r.1)).collect())),
        }
    }

    /// `more` owed too: the union (a part beside the whole is the whole).
    pub fn add(&mut self, more: Owed) {
        match (&mut *self, more) {
            (Owed::Whole, _) => {}
            (_, Owed::Whole) => *self = Owed::Whole,
            (Owed::Ranges(a), Owed::Ranges(b)) => {
                a.extend(b);
                *a = merged(std::mem::take(a));
            }
        }
    }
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

/// Bytes of the detile pass's push constants: source, destination, runs, the runs' index by tiled
/// offset (0: none), the first index and the count (`shaders/detile.comp`; every user of the
/// pass builds them with [`detile_push`]: the write-back's own 28-byte block lost the device when
/// the index came in, 43313ea).
pub const PUSH: usize = 40;

/// The detile pass's push constants: runs `first..first + count` of the table at `runs` (through
/// `index` when it is not 0), from `src` into `dst`.
pub fn detile_push(src: u64, dst: u64, runs: u64, index: u64, first: u32, count: u32) -> [u8; PUSH] {
    let mut push = [0u8; PUSH];
    push[0..8].copy_from_slice(&src.to_le_bytes());
    push[8..16].copy_from_slice(&dst.to_le_bytes());
    push[16..24].copy_from_slice(&runs.to_le_bytes());
    push[24..32].copy_from_slice(&index.to_le_bytes());
    push[32..36].copy_from_slice(&first.to_le_bytes());
    push[36..40].copy_from_slice(&count.to_le_bytes());
    push
}

/// A shape's runs: on the card (`addr`, `n` packed pairs) and on the host (`host`, the same
/// mapped bytes), and its part index once a part refill named it.
struct ShapeRuns {
    addr: u64,
    n: u32,
    host: *const u64,
    part: Option<PartIndex>,
}

/// A shape's runs by tiled offset (the runs a range of title memory meets are one span of it), on
/// the host and on the card, and each 64 KiB block of title memory's boxes by subresource.
struct PartIndex {
    order: Vec<u32>,
    order_addr: u64,
    blocks: Vec<Vec<(u32, Bx)>>,
}

/// The fills of one submission waiting for [`Fills::flush`]: read-backs, detile dispatches
/// (push constants, workgroups), copies into images, their regions in one vector (capacities
/// kept: no allocation per fill once warm), and the images named.
#[derive(Default)]
struct Batch {
    reads: Vec<(vk::Image, vk::Buffer, u32, u32)>,
    dispatches: Vec<([u8; PUSH], u32)>,
    writes: Vec<(vk::Buffer, vk::Image, u32, u32)>,
    regions: Vec<vk::BufferImageCopy>,
    images: Vec<vk::Image>,
}

impl Batch {
    fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    fn clear(&mut self) {
        self.reads.clear();
        self.dispatches.clear();
        self.writes.clear();
        self.regions.clear();
        self.images.clear();
    }

    /// One detile dispatch: runs `first..first + count` of the table at `runs` (through `index`
    /// when it is not 0), from title memory at `src` into the staging at `dst`.
    fn dispatch(&mut self, src: u64, dst: u64, runs: u64, index: u64, first: u32, count: u32) {
        self.dispatches.push((detile_push(src, dst, runs, index, first, count), count.div_ceil(64)));
    }
}

/// Bytes of the title memory blocks a part index keeps boxes for.
const PART_BLOCK: u64 = 64 << 10;

/// A shape's part index (made once): its runs sorted by tiled offset, and for each 64 KiB block of
/// its title memory, the box of the runs that meet the block in each subresource they land in.
#[allow(clippy::type_complexity)]
fn part_index(packed: &[u64], subs: &[frame::texture::Subresource], element: u64) -> (Vec<u32>, Vec<Vec<(u32, Bx)>>) {
    let n = (packed.len() / 2) as u32;
    let tiled = |i: u32| packed[2 * i as usize] & ((1 << 40) - 1);
    let mut order: Vec<u32> = (0..n).collect();
    order.sort_unstable_by_key(|&i| tiled(i));
    let end = order.last().map_or(0, |&i| tiled(i) + (packed[2 * i as usize] >> 40) * 4);
    let mut blocks: Vec<Vec<(u32, Bx)>> = vec![Vec::new(); end.div_ceil(PART_BLOCK) as usize];
    for i in 0..n {
        let (a, b) = (packed[2 * i as usize], packed[2 * i as usize + 1]);
        let (t, len) = (a & ((1 << 40) - 1), (a >> 40) * 4);
        let k = subs.partition_point(|s| s.offset + s.size <= b);
        let Some(s) = subs.get(k) else { continue };
        let bx = Bx::of(b - s.offset, len, u64::from(s.row_bytes), u64::from(s.rows)).aligned(element, u64::from(s.row_bytes));
        for blk in t / PART_BLOCK..=(t + len - 1) / PART_BLOCK {
            let list = &mut blocks[blk as usize];
            match list.iter_mut().find(|e| e.0 == k as u32) {
                Some(e) => e.1 = e.1.join(bx),
                None => list.push((k as u32, bx)),
            }
        }
    }
    (order, blocks)
}

/// Adds box `bx` of subresource `k` to `boxes`, joined with every box of the same subresource
/// whose rows (and slices) it shares: the boxes left cover disjoint row bands, so the copies' regions
/// never overlap in the buffer nor in the image (a copy's regions must not); boxes far apart stay
/// apart (three writes in a large level copy three small boxes, not their bounding box).
fn add_box(boxes: &mut Vec<(u32, Bx)>, k: u32, mut bx: Bx) {
    loop {
        let Some(i) = boxes.iter().position(|&(j, o)| j == k && o.y0 < bx.y1 && bx.y0 < o.y1 && o.z0 < bx.z1 && bx.z0 < o.z1) else { break };
        bx = bx.join(boxes.swap_remove(i).1);
    }
    boxes.push((k, bx));
}

/// A part refill's work for ranges `rel` (offsets in the texture's title memory): the spans of
/// `order` whose runs meet them (merged), the boxes by subresource (from the blocks the ranges
/// meet: a superset of the runs', copied out of the image and back unchanged where nothing is
/// detiled; disjoint row bands), and the bytes named. O(log n) a range: no walk over the runs.
#[allow(clippy::type_complexity)]
fn plan_part(packed: &[u64], order: &[u32], blocks: &[Vec<(u32, Bx)>], rel: &[(u64, u64)]) -> (Vec<(u32, u32)>, Vec<(u32, Bx)>, u64) {
    let tiled = |i: u32| packed[2 * i as usize] & ((1 << 40) - 1);
    let len = |i: u32| (packed[2 * i as usize] >> 40) * 4;
    let mut spans: Vec<(u32, u32)> = Vec::new();
    let mut boxes: Vec<(u32, Bx)> = Vec::new();
    let mut bytes = 0;
    for &(at, n) in rel {
        let k0 = order.partition_point(|&i| tiled(i) + len(i) <= at) as u32;
        let k1 = order.partition_point(|&i| tiled(i) < at + n) as u32;
        if k0 >= k1 {
            continue;
        }
        bytes += n;
        match spans.iter_mut().find(|s| s.0 <= k1 && k0 <= s.1) {
            Some(s) => *s = (s.0.min(k0), s.1.max(k1)),
            None => spans.push((k0, k1)),
        }
        for blk in at / PART_BLOCK..=((at + n - 1) / PART_BLOCK).min(blocks.len().saturating_sub(1) as u64) {
            for &(k, bx) in blocks.get(blk as usize).into_iter().flatten() {
                add_box(&mut boxes, k, bx);
            }
        }
    }
    (spans, boxes, bytes)
}

/// Bytes of a block of run tables.
const TABLE_BLOCK: u64 = 16 << 20;

impl Fills {
    /// The staging ring and the run tables, for the report: blocks alive, waits at the bound
    /// (count, milliseconds, failed), the run tables' bytes and shapes.
    pub fn staging_report(&self) -> String {
        let s = &self.stats;
        format!("{} (full or refused, fills put off: {}; run tables {} MiB host for {} shapes)", staging_blocks(), s.staging_full, s.runs_bytes >> 20, s.runs_shapes)
    }

    pub fn new(g: &Gpu) -> Result<Self, String> {
        let words: Vec<u32> = DETILE_SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // SAFETY: object creation on a live device; the module goes once the pipeline is made.
        unsafe {
            let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).offset(0).size(PUSH as u32)];
            let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None).map_err(|e| format!("detile layout: {e}"))?;
            let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).map_err(|e| format!("detile module: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let r = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None);
            g.dev.destroy_shader_module(module, None);
            let pipeline = r.map_err(|(_, e)| format!("detile pipeline: {e}"))?[0];
            Ok(Self { pipeline, layout, runs: HashMap::default(), batch: Batch::default(), batch_value: 0, owed: OwedBook::default(), tables: Vec::new(), staging: RetireQueue::new(), pool: StagingPool::new(), stats: FillStats::default(), unfilled: HashMap::new(), xor_filled: HashMap::new() })
        }
    }

    /// The device runs of `info`'s shape (made once): packed `(tiled | words << 40, linear)`.
    fn runs(&mut self, g: &Gpu, info: &TextureInfo) -> Option<(u64, u32)> {
        let key = runs_key(info);
        if let Some(r) = self.runs.get(&key) {
            return Some((r.addr, r.n));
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
        self.runs.insert(key, ShapeRuns { addr, n, host, part: None });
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

    /// A texture whose title memory lies past the title window: the detile reads `bias +
    /// address`, and past the window that is no memory of the device (a GPU page fault). Never
    /// filled, said aloud (rule 32).
    fn outside(&mut self, address: u64, bytes: u64) -> Filled {
        self.stats.outside_window += 1;
        umem::loud::fail("xuma-render: a texture's title memory lies past the GPU's title window (not filled)", || format!("{address:#x} + {bytes:#x}"));
        Filled::Never
    }

    /// Records the fill of `img` from title memory into `tape`; `use_value`: the timeline value of
    /// the submission that carries the tape (its staging goes back after it). False when the
    /// texture has no contents in title memory or its shape gives no runs (counted).
    pub fn fill(&mut self, g: &Gpu, tape: &mut Tape, img: &Image, use_value: u64) -> Filled {
        let info = &img.info;
        let Source::TitleMemory { address, tiled_bytes } = info.source else {
            self.stats.no_contents += 1;
            let why = match info.source {
                Source::None(w) => w,
                _ => "host copy only",
            };
            self.note(why, info);
            return Filled::Never;
        };
        if !crate::in_title_window(address, tiled_bytes) {
            return self.outside(address, tiled_bytes);
        }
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
        self.enter(tape, img.image, use_value);
        let src = g.mem.device_bias() + address;
        self.batch.dispatch(src, saddr, runs, 0, 0, count);
        // The title's levels the image holds (its level 0 is the title's `img.base`).
        let at = self.batch.regions.len() as u32;
        self.batch.regions.extend(info.subresources.iter().filter(|s| held(img, s)).map(|s| region(img, s, soff + s.offset)));
        self.batch.writes.push((sbuf, img.image, at, self.batch.regions.len() as u32 - at));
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
        let (Owed::Ranges(ranges), Source::TitleMemory { address, tiled_bytes }) = (owed, info.source) else {
            return self.fill(g, tape, img, use_value);
        };
        if !crate::in_title_window(address, tiled_bytes) {
            return self.outside(address, tiled_bytes);
        }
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
        let element = u64::from(info.element_bytes.max(1));
        let Some(shape) = self.runs.get_mut(&key) else { return Filled::Never };
        // SAFETY: the shape's packed runs, `n` pairs in a mapped table block `Fills` keeps.
        let packed = unsafe { std::slice::from_raw_parts(shape.host, 2 * shape.n as usize) };
        if shape.part.is_none() {
            // Once a shape: its runs by tiled offset (on the card, for the detile pass to read a
            // span of) and each 64 KiB block's boxes.
            let (order, blocks) = part_index(packed, &info.subresources, element);
            let bytes = order.len() as u64 * 4;
            let take = bytes.max(4).next_multiple_of(16);
            if !self.tables.last().is_some_and(|(b, head)| head + take <= b.size) {
                let Ok(b) = g.buffer(umem::budget::Account::Upload, take.max(TABLE_BLOCK), vk::BufferUsageFlags::STORAGE_BUFFER, Place::Host) else {
                    self.stats.later += 1;
                    return Filled::Later;
                };
                self.tables.push((b, 0));
            }
            let (b, head) = self.tables.last_mut().expect("a table block");
            // SAFETY: `bytes` bytes of a mapped table block no fill has named yet.
            unsafe { b.write(*head, std::slice::from_raw_parts(order.as_ptr().cast::<u8>(), bytes as usize)) };
            let order_addr = b.addr + *head;
            *head += take;
            self.stats.runs_bytes += take;
            shape.part = Some(PartIndex { order, order_addr, blocks });
        }
        let part = shape.part.as_ref().expect("made above");
        let subs = &info.subresources;
        let (spans, boxes, bytes) = plan_part(packed, &part.order, &part.blocks, &rel);
        let order_addr = part.order_addr;
        if spans.is_empty() || !boxes.iter().any(|&(k, _)| held(img, &subs[k as usize])) {
            self.stats.part_none += 1;
            return Filled::Done;
        }
        let runs_addr = self.runs[&key].addr;
        // (Never the whole fill for a part, however large: title memory is current only on the
        // bytes named. A copy the GPU wrote holds its own bytes elsewhere, and a partial
        // write-back leaves the others older in title memory; a whole fill would lose them.)
        // The staging spans the touched subresources (the detile writes runs at their contents'
        // offsets); only the held ones' boxes go through the copies.
        let lo = boxes.iter().map(|&(k, _)| subs[k as usize].offset).min().unwrap_or(0);
        let hi = boxes.iter().map(|&(k, _)| subs[k as usize].offset + subs[k as usize].size).max().unwrap_or(0);
        let Some((staging, sbuf, saddr, soff)) = self.pool.alloc(g, hi - lo, use_value, &mut self.stats) else {
            self.stats.later += 1;
            return Filled::Later;
        };
        self.enter(tape, img.image, use_value);
        let at = self.batch.regions.len() as u32;
        self.batch.regions.extend(boxes.iter().map(|&(k, b)| (&subs[k as usize], b)).filter(|(s, _)| held(img, s)).map(|(s, b)| region_box(img, s, soff + s.offset - lo, b)));
        let n = self.batch.regions.len() as u32 - at;
        self.stats.part_copied += self.batch.regions[at as usize..].iter().map(|r| u64::from(r.image_extent.width.div_ceil(info.block.max(1))) * u64::from(info.element_bytes) * u64::from(r.image_extent.height.div_ceil(info.block.max(1))) * u64::from(r.image_extent.depth)).sum::<u64>();
        self.batch.reads.push((img.image, sbuf, at, n));
        // Linear offsets are the contents'; the staging holds them from `lo`.
        let src = g.mem.device_bias() + address;
        for (k0, k1) in spans {
            self.batch.dispatch(src, saddr.wrapping_sub(lo), runs_addr, order_addr, k0, k1 - k0);
        }
        self.batch.writes.push((sbuf, img.image, at, n));
        self.stats.fills += 1;
        self.stats.part_fills += 1;
        self.stats.part_bytes += bytes;
        self.stats.bytes += bytes;
        self.staging.push(use_value, staging);
        Filled::Done
    }

    /// A fill of `image` joins the batch of the submission of value `use_value`: a batch left from
    /// another submission is a fill that was never recorded (rule 32); an image already in the
    /// batch is flushed first (its second fill writes after the first).
    fn enter(&mut self, tape: &mut Tape, image: vk::Image, use_value: u64) {
        if !self.batch.is_empty() && self.batch_value != use_value {
            umem::loud::fail("xuma-render fills: fills of an earlier submission were never flushed into its tape", || format!("batch of {} for {}", self.batch_value, use_value));
            self.batch.clear();
        }
        if self.batch.images.contains(&image) {
            self.flush(tape);
        }
        self.batch_value = use_value;
        self.batch.images.push(image);
    }

    /// Records the batched fills into `tape`, behind one barrier sequence with the exact stages:
    /// what earlier work wrote to title memory and to the images (shader stores, transfers) and
    /// read of the images, before the read-backs and the detile; the read-backs before the detile
    /// that writes over their staging; the detile before the copies into the images; the copies
    /// before the shader and transfer reads and writes that follow. Was a barrier pair from and to
    /// every stage around each fill (two or three a fill, hundreds of thousands a run).
    pub fn flush(&mut self, tape: &mut Tape) {
        if self.batch.is_empty() {
            return;
        }
        type S = vk::PipelineStageFlags2;
        type A = vk::AccessFlags2;
        let shaders = S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER;
        let transfers = S::COPY | S::CLEAR | S::RESOLVE | S::BLIT;
        let b = &self.batch;
        let reads = !b.reads.is_empty();
        tape.barrier(&[MemBarrier { src_stage: shaders | transfers, src_access: A::SHADER_STORAGE_WRITE | A::TRANSFER_WRITE, dst_stage: S::COMPUTE_SHADER | S::COPY, dst_access: A::SHADER_STORAGE_READ | A::TRANSFER_READ | A::TRANSFER_WRITE }], &[]);
        for &(image, buf, at, n) in &b.reads {
            tape.copy_from_image(image, buf, &b.regions[at as usize..(at + n) as usize]);
        }
        if reads {
            tape.barrier(&[MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: S::COMPUTE_SHADER, dst_access: A::SHADER_STORAGE_WRITE }], &[]);
        }
        tape.op(Op::BindPipeline { point: vk::PipelineBindPoint::COMPUTE, pipeline: self.pipeline });
        for (push, groups) in &b.dispatches {
            tape.push_constants(self.layout, 0, push);
            tape.op(Op::Dispatch { x: *groups, y: 1, z: 1 });
        }
        tape.barrier(&[MemBarrier { src_stage: S::COMPUTE_SHADER | S::COPY, src_access: A::SHADER_STORAGE_WRITE, dst_stage: S::COPY, dst_access: A::TRANSFER_READ | A::TRANSFER_WRITE }], &[]);
        for &(buf, image, at, n) in &b.writes {
            tape.copy_to_image(buf, image, &b.regions[at as usize..(at + n) as usize]);
        }
        tape.barrier(&[MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: shaders | transfers, dst_access: A::SHADER_SAMPLED_READ | A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE | A::TRANSFER_READ | A::TRANSFER_WRITE }], &[]);
        self.stats.batches += 1;
        self.batch.clear();
    }

    /// Copy `id` owes `more` since its last fill (merged with what it owed).
    pub fn owe(&mut self, id: u64, more: Owed) {
        self.owed.owe(id, more);
    }

    /// Copy `id` went (or its owed fill is no more): what it owed is dropped.
    pub fn forget(&mut self, id: u64) {
        self.owed.forget(id);
    }

    /// The refill of copy `id` (`img`) for what it owes ([`Fills::refill`]); put off, it still owes
    /// it.
    pub fn refill_owed(&mut self, g: &Gpu, tape: &mut Tape, id: u64, img: &Image, use_value: u64) -> Filled {
        let owed = self.owed.take(id);
        let r = self.refill(g, tape, img, use_value, &owed);
        if r == Filled::Later {
            self.owe(id, owed);
        }
        r
    }

    /// Frees the staging buffers whose fills the GPU completed.
    pub fn completed(&mut self, g: &Gpu, done: u64) {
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
}

const STAGING_BLOCK: u64 = 256 << 20;

/// What a fill does with its staging: the detile pass writes it (storage), the copy into the image
/// reads it (transfer source), a part refill's read-back of the image writes it (transfer
/// destination: without it, VUID-vkCmdCopyImageToBuffer-dstBuffer-00191 at the first part refill).
const STAGING_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw());
static STAGING_BLOCKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Staging ring blocks alive.
pub fn staging_blocks() -> u64 {
    STAGING_BLOCKS.load(std::sync::atomic::Ordering::Relaxed)
}
const STAGING_SHARED_MAX: u64 = 64 << 20;
const STAGING_ALIGN: u64 = 256;

impl StagingPool {
    fn new() -> StagingPool {
        StagingPool { ring: crate::staging::Ring::new(STAGING_BLOCK), blocks: Vec::new() }
    }

    /// `bytes` of device-local staging for a fill in the submission of timeline value
    /// `use_value`: (what to give back after it, buffer, device address, offset).
    fn alloc(&mut self, g: &Gpu, bytes: u64, use_value: u64, stats: &mut FillStats) -> Option<(Staged, vk::Buffer, u64, u64)> {
        use crate::staging::Take;
        let usage = STAGING_USAGE;
        if bytes > STAGING_SHARED_MAX {
            let Ok(b) = g.buffer(umem::budget::Account::Staging, bytes, usage, Place::Device) else {
                stats.staging_full += 1;
                return None;
            };
            let (buf, addr) = (b.buf, b.addr);
            return Some((Staged::Own(b), buf, addr, 0));
        }
        let take = bytes.next_multiple_of(STAGING_ALIGN);
        // No CPU wait, ever: at the ring's bound, or with the card refusing a block, the fill is
        // put off to a later submission (`Filled::Later`); the GPU frees blocks meanwhile.
        match self.ring.take(take, use_value) {
            Take::At { block, offset } => {
                let b = self.blocks.get(block)?.as_ref()?;
                Some((Staged::Ring, b.buf, b.addr + offset, offset))
            }
            Take::New => {
                let Ok(buf) = g.buffer(umem::budget::Account::Staging, STAGING_BLOCK, usage, Place::Device) else {
                    stats.staging_full += 1;
                    return None;
                };
                let (b, addr) = (buf.buf, buf.addr);
                let k = self.ring.added(take, use_value);
                if self.blocks.len() <= k {
                    self.blocks.resize_with(k + 1, || None);
                }
                self.blocks[k] = Some(buf);
                STAGING_BLOCKS.store(self.ring.blocks() as u64, std::sync::atomic::Ordering::Relaxed);
                Some((Staged::Ring, b, addr, 0))
            }
            Take::Full => {
                stats.staging_full += 1;
                None
            }
        }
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
            let (packed, _) = table(info);
            let (order, blocks) = part_index(&packed, &info.subresources, u64::from(info.element_bytes.max(1)));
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
                let Owed::Ranges(ranges) = &owed else { unreachable!() };
                let rel: Vec<(u64, u64)> = ranges.iter().filter_map(|&(a, n)| {
                    let (lo, hi) = (a.max(address), (a + n).min(address + tiled_bytes));
                    (lo < hi).then(|| (lo - address, hi - lo))
                }).collect();
                let (spans, boxes, bytes) = plan_part(&packed, &order, &blocks, &rel);
                // The boxes of one subresource share no row.
                for (x, &(k, a)) in boxes.iter().enumerate() {
                    assert!(boxes[x + 1..].iter().all(|&(j, b)| j != k || b.y1 <= a.y0 || a.y1 <= b.y0 || b.z1 <= a.z0 || a.z1 <= b.z0), "overlapping boxes");
                }
                // The runs the pass detiles: the spans of the order.
                let runs: Vec<u64> = spans.iter().flat_map(|&(k0, k1)| order[k0 as usize..k1 as usize].iter().flat_map(|&i| [packed[2 * i as usize], packed[2 * i as usize + 1]])).collect();
                // Every run the ranges meet, and none other, is in the spans.
                let meets = |i: usize| rel.iter().any(|&(a, n)| { let (t, l) = (packed[2 * i] & ((1 << 40) - 1), (packed[2 * i] >> 40) * 4); t < a + n && a < t + l });
                assert_eq!(runs.len() / 2, (0..packed.len() / 2).filter(|&i| meets(i)).count(), "the spans hold the runs the ranges meet");
                // As the pass does: the boxes read out of the image into a staging of garbage, the
                // runs detiled over it, the boxes copied back. A run outside its box would be lost.
                let mut staging: Vec<u8> = (0..image.len()).map(|_| rnd() as u8).collect();
                let each = |f: &mut dyn FnMut(usize, usize)| {
                    for &(k, b) in &boxes {
                        let s = &info.subresources[k as usize];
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
                for (k, s) in info.subresources.iter().enumerate() {
                    if !boxes.iter().any(|b| b.0 == k as u32) {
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
        let part = |exact: Vec<(u64, u64)>, pages: Vec<(u64, u64)>| Owed::exact(exact.into_iter().chain(pages).collect());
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

    /// The decision against checking guard notes (measured, 2026-12-12, release build): reading a
    /// 64 KiB guard block without faulting (ReadProcessMemory) costs 4 to 35 us of the renderer's
    /// front thread (cache state), before any hashing (a fast 64-bit hash added about 0 to 40 us);
    /// the CPU side of the part refill it would save (its plan: two binary searches and the
    /// block's boxes) 0.5 to 1.2 us, its GPU side a few copies of at most the block's boxes. The
    /// check costs more than the refill: guard notes are refilled as named.
    #[test]
    #[ignore = "measurement"]
    fn a_guard_note_check_costs_more_than_the_part_refill_it_would_save() {
        let block = vec![7u8; 64 << 10];
        let mut scratch = vec![0u8; 64 << 10];
        let n = 2000usize;
        let t0 = std::time::Instant::now();
        let mut fold = 0u64;
        for _ in 0..n {
            assert!(crate::selfread::read(block.as_ptr() as u64, &mut scratch));
            fold = fold.wrapping_add(u64::from(scratch[(fold as usize) % scratch.len()]));
        }
        let read_us = t0.elapsed().as_nanos() as f64 / n as f64 / 1000.0;
        let d = frame::d3d::ResourceDesc { dimension: 3, alignment: 0, width: 2048, height: 2048, depth_or_array: 1, mips: 0, format: 98, samples: 1, quality: 0, layout: 0x105, flags: 0 };
        let info = TextureInfo::build(TexKey::Object(1), d, Some(0x10000), None, 0).unwrap();
        let (packed, _) = table(&info);
        let (order, blocks) = part_index(&packed, &info.subresources, 16);
        let t1 = std::time::Instant::now();
        let mut spans = 0;
        for k in 0..n {
            spans += plan_part(&packed, &order, &blocks, &[((k as u64 * 0x1_0000) % 0x50_0000, 0x1_0000)]).0.len();
        }
        let plan_us = t1.elapsed().as_nanos() as f64 / n as f64 / 1000.0;
        println!("reading a 64 KiB guard block: {read_us:.1} us; a part refill's plan: {plan_us:.2} us ({spans} spans) [{fold}]");
        assert!(plan_us < read_us, "the plan ({plan_us:.2} us) costs more than the read ({read_us:.1} us): measure the check again");
    }

    /// The detile pass's push block, read from its compiled SPIR-V: the members' offsets and the
    /// block's size are the ones `detile_push` writes (and every user's layout range, `PUSH`).
    /// The write-back kept a 28-byte block when the index came in and lost the device.
    #[test]
    fn the_detile_push_block_is_the_one_its_users_write() {
        let w: Vec<u32> = DETILE_SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        // Instructions from word 5: (word count << 16 | opcode).
        let (mut i, mut block_types, mut pc_pointee, mut pointers, mut offsets) = (5usize, vec![], None, vec![], vec![]);
        let mut instrs = vec![];
        while i < w.len() {
            let (n, op) = ((w[i] >> 16) as usize, w[i] & 0xffff);
            instrs.push((op, &w[i + 1..i + n]));
            i += n;
        }
        for &(op, a) in &instrs {
            match op {
                71 if a[1] == 2 => block_types.push(a[0]),                  // OpDecorate Block
                32 => pointers.push((a[0], a[1], a[2])),                    // OpTypePointer id, class, type
                59 if a[2] == 9 => pc_pointee = Some(a[0]),                 // OpVariable PushConstant: its pointer type
                _ => {}
            }
        }
        let ptr = pc_pointee.expect("a push-constant variable");
        let ty = pointers.iter().find(|p| p.0 == ptr).expect("its pointer type").2;
        assert!(block_types.contains(&ty));
        for &(op, a) in &instrs {
            if op == 72 && a[0] == ty && a[2] == 35 {
                offsets.push(a[3]); // OpMemberDecorate struct member Offset value
            }
        }
        offsets.sort_unstable();
        assert_eq!(offsets, vec![0, 8, 16, 24, 32, 36], "the detile push block changed: update detile_push, PUSH and every user");
        assert_eq!(PUSH, 40);
        let p = detile_push(1, 2, 3, 4, 5, 6);
        assert_eq!((u64::from_le_bytes(p[24..32].try_into().unwrap()), u32::from_le_bytes(p[36..40].try_into().unwrap())), (4, 6));
    }

    /// The staging takes every use a batch makes of it: written by the detile pass and by a part
    /// refill's read-back of its image, read by the copy into the image.
    #[test]
    fn the_staging_takes_every_use_the_fills_make_of_it() {
        use ash::vk::BufferUsageFlags as U;
        assert!(STAGING_USAGE.contains(U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST));
    }
}
