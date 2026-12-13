//! Hardware ray tracing: the title's acceleration structures as Vulkan ones.
//!
//! **Contract.** The title builds console structures (`HwRtBuild`, `HwRtCopy`) and its traversal
//! code, lifted to ray queries by the translator, finds a top level by its console address: a
//! hash of the address in the tables buffer (`TLAS_KEYS`, every one of `TLAS_PROBES` entries
//! probed) gives an entry, whose host structure address is in the top-level table (set 0 binding
//! 7); entry 0 is an empty top level (every ray misses). The lifted code reads the hit triangle's
//! vertices by position fetch, in the title's order, in object space, unquantised; geometry and
//! primitive indices and instance words are the title's.
//!
//! **Design.**
//! * One owner: the front plans every build and copy of an Execute in list order before the lists
//!   are built; a worker only records the plan ([`RtRecord`]).
//! * The books ([`crate::rt_book`]): who names and who keeps each structure, by counts; the
//!   top-level table's entries, released once the GPU passed their last use.
//! * Inputs made on the card from title memory in one dispatch per call
//!   (`shaders/rt_inputs.comp`); a top level's instance job marks the bottom levels its instances
//!   named, and once its build completed it keeps only those.
//! * Every build is prepared whole (sizes, structure, scratch, inputs) before anything is named or
//!   published; a build that cannot be made is discarded and its address names nothing (no stale
//!   structure answers for content the title replaced).
//! * A build always makes a new structure: work already submitted keeps tracing the old one.
//! * Compaction on the card: bottom levels report their compacted size (query); the title's
//!   compacting copy (the only copy mode the console's builder acts on) gets a compacted structure, and a bottom level unchanged for a while is
//!   compacted in place of itself. Postbuild answers come from the built structure, as the
//!   console's: the compacted and serialization sizes from size queries copied by the GPU into the
//!   title's addresses right after the build, the current size the structure's own.
//! * Memory: structures in chunks with free lists; chunks left empty are given back under VRAM
//!   pressure.
//! * Counted, never approximated: every refusal is in the report's IGNORED line; an instance
//!   naming no known structure is a rule-32 error in STRICT.

use std::collections::HashMap;

use ash::vk;
use frame::hwrt::{Build, Geometry, NULL_GEOMETRY};

use crate::gpu::{Buffer, Gpu, Place};
use crate::ring::Ring;
use crate::rt_book::{Book, Sid};

const RT_INPUTS_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rt_inputs.spv"));

/// Console index formats (DXGI numbers).
const IFMT_R16_UINT: u32 = 57;
const IFMT_R32_UINT: u32 = 42;
const IFMT_R32_TYPELESS: u32 = 39;
/// The console's meshlet index stream.
const IFMT_MESHLET: u32 = 53;
/// The console's quantised 24-24-16 positions.
const VFMT_QUANT24: u32 = 16;
/// Compacted-size query slots.
const QUERIES: u32 = 4096;
/// Elements a geometry may have (vertices, triangles, boxes): past it the title's count is not a
/// geometry's (refused, counted).
const MAX_ELEMENTS: u64 = 1 << 24;
/// Rounds a bottom level stays unchanged before it is compacted in place of itself.
const COMPACT_AFTER: u64 = 64;
/// Bytes of a console structure's header, at its address.
const HEADER: u64 = 64;

/// `rt_inputs.comp` modes.
mod mode {
    pub const IB16: u32 = 0;
    pub const IB32: u32 = 1;
    pub const MESHLET: u32 = 2;
    pub const POSITIONS: u32 = 3;
    pub const QUANT24: u32 = 4;
    pub const TRANSFORM: u32 = 5;
    pub const INSTANCES: u32 = 6;
    pub const AABBS: u32 = 7;
}

/// How the positions of a console vertex format are read (encoding in the low byte, components
/// above), `None` for a format the console builder does not take.
pub fn vertex_kind(fmt: u32) -> Option<u32> {
    let k = |enc: u32, comps: u32| Some(enc | comps << 8);
    match fmt {
        1 | 2 | 5 | 6 => k(0, 3),
        15 => k(0, 2),
        9 | 10 => k(1, 3),
        33 | 34 => k(1, 2),
        11 => k(2, 3),
        35 => k(2, 2),
        13 => k(3, 3),
        37 => k(3, 2),
        28 => k(4, 3),
        49 => k(4, 2),
        31 => k(5, 3),
        51 => k(5, 2),
        24 => k(6, 3),
        _ => None,
    }
}

/// One job of `rt_inputs.comp` (16 words).
#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Job {
    src: u64,
    dst: u64,
    aux: u64,
    count: u32,
    limit: u32,
    mode: u32,
    fmt: u32,
    first: u32,
    _pad: u32,
    bits: u64,
    _pad2: u64,
}

const _: () = assert!(std::mem::size_of::<Job>() == 64);

/// One geometry of a build, as plain data (the Vulkan structures are made at recording).
#[derive(Clone, Copy, Debug)]
pub enum Geom {
    Triangles { flags: u32, vertices: u64, max_vertex: u32, indices: u64, transform: u64 },
    Aabbs { flags: u32, data: u64, stride: u64 },
    Instances { data: u64 },
}

/// What a Vulkan update repeats of its source build (`vkCmdBuildAccelerationStructuresKHR` with
/// mode `UPDATE`): the flags, the geometry count, and per geometry its type, flags, primitive
/// count, highest vertex, index and transform presence, box stride. Not the data addresses: an
/// update reads new ones. (vkback `shape_of`; vk261: an update of another shape took the driver
/// down at the submit.)
pub fn shape(flags: vk::BuildAccelerationStructureFlagsKHR, geoms: &[Geom], counts: &[u32]) -> Vec<u64> {
    let mut v = vec![u64::from(flags.as_raw()), geoms.len() as u64];
    for (g, &n) in geoms.iter().zip(counts) {
        match *g {
            Geom::Triangles { flags, max_vertex, indices, transform, .. } => v.extend([1 | u64::from(flags) << 8 | u64::from(indices != 0) << 40 | u64::from(transform != 0) << 41, u64::from(max_vertex) | u64::from(n) << 32]),
            Geom::Aabbs { flags, stride, .. } => v.extend([2 | u64::from(flags) << 8 | stride << 42, u64::from(n) << 32]),
            Geom::Instances { .. } => v.extend([3, u64::from(n) << 32]),
        }
    }
    v
}

impl Geom {
    fn vk(&self) -> vk::AccelerationStructureGeometryKHR<'static> {
        match *self {
            Geom::Triangles { flags, vertices, max_vertex, indices, transform } => {
                let tri = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vk::Format::R32G32B32_SFLOAT)
                    .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: vertices })
                    .vertex_stride(12)
                    .max_vertex(max_vertex)
                    .index_type(if indices == 0 { vk::IndexType::NONE_KHR } else { vk::IndexType::UINT32 })
                    .index_data(vk::DeviceOrHostAddressConstKHR { device_address: indices })
                    .transform_data(vk::DeviceOrHostAddressConstKHR { device_address: transform });
                vk::AccelerationStructureGeometryKHR::default()
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .flags(vk::GeometryFlagsKHR::from_raw(flags))
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: tri })
            }
            Geom::Aabbs { flags, data, stride } => vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::AABBS)
                .flags(vk::GeometryFlagsKHR::from_raw(flags))
                .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs: vk::AccelerationStructureGeometryAabbsDataKHR::default().data(vk::DeviceOrHostAddressConstKHR { device_address: data }).stride(stride) }),
            Geom::Instances { data } => vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { instances: vk::AccelerationStructureGeometryInstancesDataKHR::default().data(vk::DeviceOrHostAddressConstKHR { device_address: data }) }),
        }
    }
}

/// One structure build of a record.
#[derive(Clone, Debug)]
pub struct AsBuild {
    pub top: bool,
    pub flags: vk::BuildAccelerationStructureFlagsKHR,
    pub dst: vk::AccelerationStructureKHR,
    pub scratch: u64,
    pub geoms: Vec<Geom>,
    pub counts: Vec<u32>,
    /// The compacted-size query slot it reports to.
    pub query: Option<u32>,
    /// An update (refit) of this structure into `dst`; null: a build.
    pub src: vk::AccelerationStructureKHR,
    /// The serialization-size query slot it reports to (a postbuild answer of that kind).
    pub serial: Option<u32>,
}

/// What recording an [`RtRecord`] needs (cloned to the workers once per round).
#[derive(Clone)]
pub struct RtCtx {
    pub accel: ash::khr::acceleration_structure::Device,
    pub inputs: (vk::Pipeline, vk::PipelineLayout),
    pub table: vk::Buffer,
    pub queries: vk::QueryPool,
    /// Serialization-size queries (postbuild answers of that kind).
    pub serial_queries: vk::QueryPool,
}

/// What is recorded for one `HwRtBuild` or `HwRtCopy` call (or the front's own maintenance),
/// planned by the front. In this order: inputs, bottom levels and their size queries, top levels,
/// compacting copies, top-level table entries.
#[derive(Clone, Debug, Default)]
pub struct RtRecord {
    /// The inputs' dispatch: jobs table, job count, elements, counters.
    pub inputs: Option<(u64, u32, u32, u64)>,
    pub builds: Vec<AsBuild>,
    /// Compacting copies: (source, destination).
    pub compactions: Vec<(vk::AccelerationStructureKHR, vk::AccelerationStructureKHR)>,
    /// Top-level table entries to write, in this order: (entry, host structure address).
    pub table: Vec<(u32, u64)>,
    /// Postbuild answers known when planned: (title address, value), written by the front in
    /// list order.
    pub postbuild: Vec<(u64, u64)>,
    /// Postbuild answers the GPU writes from a size query of the structure just built, right after
    /// its build (the console writes them from the built structure too).
    pub queried: Vec<Queried>,
}

/// A postbuild answer from a size query: the title address, the kind (compacted size, or
/// serialization size), the query slot, and where the address is in a buffer once the front
/// located it (`RtRecord::locate`).
#[derive(Clone, Copy, Debug)]
pub struct Queried {
    pub address: u64,
    pub serial: bool,
    pub query: u32,
    pub at: Option<(vk::Buffer, u64)>,
}

impl RtRecord {
    pub fn is_empty(&self) -> bool {
        self.inputs.is_none() && self.builds.is_empty() && self.compactions.is_empty() && self.table.is_empty() && self.queried.is_empty()
    }

    /// The queried answers' title addresses located in buffers (`locate`: the front's catalog);
    /// returns how many could not be (not written: counted by the caller).
    pub fn locate(&mut self, locate: impl Fn(u64, u64) -> Option<(vk::Buffer, u64)>) -> u32 {
        let mut missed = 0;
        for q in &mut self.queried {
            q.at = locate(q.address, 8);
            missed += u32::from(q.at.is_none());
        }
        missed
    }
}

/// One host structure's Vulkan side.
struct Host {
    accel: vk::AccelerationStructureKHR,
    addr: u64,
    storage: (usize, u64, u64),
    /// Compacted-size query slot, then the size it reported.
    query: Option<u32>,
    compacted: Option<u64>,
    /// The round it was made at, and whether it is a compacted copy.
    round: u64,
    compact: bool,
    /// A top level's bitmap of the snapshot rows its instances named (host pointer, words).
    bits: Option<(*const u32, u32)>,
    /// A bottom level built with `ALLOW_UPDATE`: its build's shape (`shape`), what a refit of it
    /// must repeat.
    updatable: Option<Vec<u64>>,
}

/// One chunk's free space: coalesced ranges indexed by offset and by size, best fit, O(log n)
/// (pure, tested alone). The linear first-fit list it replaces scanned every range at each call:
/// with thousands of textures and fills per second it held the renderer's thread (xr50: 32 s of
/// allocation in 3 minutes).
#[derive(Debug)]
pub struct FreeList {
    size: u64,
    by_at: std::collections::BTreeMap<u64, u64>,
    by_size: std::collections::BTreeSet<(u64, u64)>,
}

impl FreeList {
    pub fn new(size: u64) -> FreeList {
        let mut f = FreeList { size, by_at: Default::default(), by_size: Default::default() };
        if size > 0 {
            f.insert(0, size);
        }
        f
    }

    fn insert(&mut self, at: u64, n: u64) {
        self.by_at.insert(at, n);
        self.by_size.insert((n, at));
    }

    fn remove(&mut self, at: u64, n: u64) {
        self.by_at.remove(&at);
        self.by_size.remove(&(n, at));
    }

    /// Best fit (the smallest range that holds `size`, lowest offset among equals); `None` when no
    /// range holds it.
    pub fn alloc(&mut self, size: u64) -> Option<u64> {
        if size == 0 {
            return None;
        }
        let &(n, at) = self.by_size.range((size, 0)..).next()?;
        self.remove(at, n);
        if n > size {
            self.insert(at + size, n - size);
        }
        Some(at)
    }

    /// `size` bytes at a multiple of `align`, from the smallest range that holds them there:
    /// the bytes before and after stay free (an image's memory is aligned; taking `size + align
    /// - 1` and giving the same back, as the image blocks did, wasted up to an alignment per
    /// image: with thousands of small textures, a large share of each block).
    pub fn alloc_aligned(&mut self, size: u64, align: u64) -> Option<u64> {
        let align = align.max(1);
        if size == 0 {
            return None;
        }
        let fits = |&(n, at): &(u64, u64)| at.next_multiple_of(align) + size <= at + n;
        // The smallest ranges first (a few), then one of at least `size + align - 1`, which
        // always fits; with none of those (a block nearly full), every range that could.
        let found = self
            .by_size
            .range((size, 0)..)
            .take(8)
            .find(|r| fits(r))
            .or_else(|| self.by_size.range((size + align - 1, 0)..).next())
            .or_else(|| self.by_size.range((size, 0)..).find(|r| fits(r)))
            .copied()?;
        let (n, at) = found;
        let start = at.next_multiple_of(align);
        self.remove(at, n);
        if start > at {
            self.insert(at, start - at);
        }
        if start + size < at + n {
            self.insert(start + size, at + n - (start + size));
        }
        Some(start)
    }

    /// The largest free range.
    pub fn largest(&self) -> u64 {
        self.by_size.last().map_or(0, |&(n, _)| n)
    }

    /// Gives `[at, at + size)` back. A range not wholly allocated (a double free, or past the
    /// chunk) is refused: false.
    pub fn free(&mut self, at: u64, size: u64) -> bool {
        if size == 0 || at.checked_add(size).is_none_or(|e| e > self.size) {
            return false;
        }
        let prev = self.by_at.range(..=at).next_back().map(|(&a, &n)| (a, n));
        let next = self.by_at.range(at..).next().map(|(&a, &n)| (a, n));
        if prev.is_some_and(|(a, n)| a + n > at) || next.is_some_and(|(a, _)| a < at + size) {
            return false;
        }
        let (mut start, mut len) = (at, size);
        if let Some((a, n)) = prev {
            if a + n == at {
                self.remove(a, n);
                start = a;
                len += n;
            }
        }
        if let Some((a, n)) = next {
            if at + size == a {
                self.remove(a, n);
                len += n;
            }
        }
        self.insert(start, len);
        true
    }

    pub fn is_empty(&self) -> bool {
        self.by_at.len() == 1 && self.by_at.get(&0) == Some(&self.size)
    }
}

/// Device memory for structures: chunks with first-fit free lists.
/// What RT planning allocates with: the device, and the renderer's reclaimer (`Renderer::room`:
/// makes `bytes` of a kind of memory room under the budget's limit; true when it is there).
pub struct Space<'a> {
    pub g: &'a Gpu,
    pub room: &'a mut dyn FnMut(umem::Kind, u64) -> bool,
}

/// Where an RT allocation the round needs was placed (the budget contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placed {
    /// On the card, within its limit.
    Card,
    /// On the card, after the reclaimer made room.
    CardReclaimed,
    /// In the PC's memory: the card had no room and nothing to give back (slower to trace, never
    /// wrong; the old renderer placed an RT heap block in the PC's heap the same way).
    Pc,
}

/// The order of an RT allocation the round needs: the card within its limit; the card again after
/// the reclaimer made room; the PC's memory; else refused (`None`: the build is refused, counted).
/// Never past the card's limit.
pub(crate) fn place_chunk<B>(mut card: impl FnMut() -> Option<B>, mut room: impl FnMut() -> bool, pc: impl FnOnce() -> Option<B>) -> Option<(B, Placed)> {
    if let Some(b) = card() {
        return Some((b, Placed::Card));
    }
    if room() && let Some(b) = card() {
        return Some((b, Placed::CardReclaimed));
    }
    pc().map(|b| (b, Placed::Pc))
}

/// The sizes an RT allocation of `size` bytes tries, in this order: a whole chunk (several
/// requests share it), then, when no place holds a whole chunk, exactly what the request needs.
/// Under pressure a chunk can be refused everywhere while the request alone fits: xr98 refused 85
/// builds on 64 MiB chunks (card and PC), their addresses named nothing, and the 334 instances
/// naming them were unresolved (missing walls and objects in every ray). Pure: tested alone.
pub(crate) fn chunk_sizes(size: u64, chunk: u64) -> impl Iterator<Item = u64> {
    let whole = size.max(chunk);
    std::iter::once(whole).chain((size < whole).then_some(size))
}

/// [`place_chunk`] for each of [`chunk_sizes`] in turn: the first placed, with its size; else the
/// reasons `make` gave. `make(bytes)` is `place_chunk` over the three places for that size.
pub(crate) fn place_sized<B>(size: u64, chunk: u64, mut make: impl FnMut(u64) -> Option<(B, Placed)>) -> Option<(B, Placed, u64)> {
    chunk_sizes(size, chunk).find_map(|n| make(n).map(|(b, p)| (b, p, n)))
}

struct AsHeap {
    chunks: Vec<Option<(Buffer, FreeList)>>,
    chunk: u64,
    /// Frees refused by the free list (double frees): rule 32 in STRICT.
    bad_frees: u64,
    /// Chunks placed in the PC's memory because the card had no room after the reclaimer, and
    /// chunks the reclaimer made room for.
    host_chunks: u64,
    reclaimed_chunks: u64,
    /// Chunks of exactly one request's size: no place held a whole chunk.
    exact_chunks: u64,
}

impl AsHeap {
    fn alloc(&mut self, sp: &mut Space<'_>, size: u64) -> Result<(usize, u64), String> {
        let size = size.next_multiple_of(256);
        for (i, c) in self.chunks.iter_mut().enumerate() {
            let Some((_, free)) = c else { continue };
            if let Some(at) = free.alloc(size) {
                return Ok((i, at));
            }
        }
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR;
        let acct = umem::budget::Account::RtStructure;
        let why = std::cell::RefCell::new(String::new());
        let g = sp.g;
        let room = &mut *sp.room;
        let (b, at, n) = place_sized(size, self.chunk, |n| {
            place_chunk(
                || g.buffer_within(acct, n, usage, Place::Device).map_err(|e| why.borrow_mut().push_str(&format!("{n} B on the card: {e}; "))).ok().flatten(),
                || room(umem::Kind::Vram, n),
                || g.buffer_within(acct, n, usage, Place::Host).map_err(|e| why.borrow_mut().push_str(&format!("{n} B in the PC's memory: {e}; "))).ok().flatten(),
            )
        })
        .ok_or_else(|| {
            let w = why.borrow().clone();
            if w.is_empty() { format!("{size} B: no room on the card after the reclaimer, none in the PC's memory") } else { w }
        })?;
        match at {
            Placed::Pc => self.host_chunks += 1,
            Placed::CardReclaimed => self.reclaimed_chunks += 1,
            Placed::Card => {}
        }
        if n < self.chunk {
            self.exact_chunks += 1;
        }
        let mut free = FreeList::new(b.size);
        let at = free.alloc(size).expect("a fresh chunk holds its first structure");
        let i = match self.chunks.iter().position(Option::is_none) {
            Some(i) => i,
            None => {
                self.chunks.push(None);
                self.chunks.len() - 1
            }
        };
        self.chunks[i] = Some((b, free));
        Ok((i, at))
    }

    fn buffer(&self, chunk: usize) -> vk::Buffer {
        self.chunks[chunk].as_ref().map_or(vk::Buffer::null(), |c| c.0.buf)
    }

    fn free(&mut self, chunk: usize, at: u64, size: u64) {
        let size = size.next_multiple_of(256);
        let ok = self.chunks.get_mut(chunk).and_then(Option::as_mut).is_some_and(|(_, f)| f.free(at, size));
        if !ok {
            self.bad_frees += 1;
            umem::loud::fail("xuma-render RT: a structure's storage freed twice or outside its chunk", || format!("chunk {chunk} at {at:#x} size {size:#x}"));
        }
    }

    /// Gives back the chunks no structure uses (all of them under `pressure`, else all but one
    /// spare); the bytes given back.
    fn trim(&mut self, g: &Gpu, pressure: bool) -> u64 {
        let mut spare = if pressure { 0 } else { 1 };
        let mut given = 0;
        for c in &mut self.chunks {
            if !c.as_ref().is_some_and(|(_, f)| f.is_empty()) {
                continue;
            }
            if spare > 0 {
                spare -= 1;
                continue;
            }
            if let Some((b, _)) = c.take() {
                given += b.size;
                g.destroy(b);
            }
        }
        given
    }
}

/// What the manager did and refused.
#[derive(Clone, Copy, Debug, Default)]
pub struct RtStats {
    pub blas: u64,
    pub tlas: u64,
    pub copies: u64,
    pub updates_built_whole: u64,
    /// Updates refitted from their source (`PERFORM_UPDATE` of an updatable bottom level of the
    /// same shape).
    pub refits: u64,
    /// Of those, in place (the update's destination is its source, named by nothing else).
    pub refits_in_place: u64,
    pub postbuild: u64,
    /// Postbuild answers of a kind the console does not write for builds at run time.
    pub postbuild_unknown: u64,
    pub structures: u64,
    pub destroyed: u64,
    pub forgotten: u64,
    pub tables: u64,
    pub narrowed: u64,
    pub compactions_asked: u64,
    pub compactions_deferred: u64,
    pub compactions_own: u64,
    pub compacted_saved: u64,
    /// Content changes at structures' addresses (kept: see `Rt::invalidated`).
    pub dest_writes: u64,
    pub compactions_bad_size: u64,
    pub entries_released: u64,
    pub bytes_given_back: u64,
    /// Refused (IGNORED): builds that could not be made, copies of unknown structures or
    /// modes, geometries the console builder does not take, top levels past the table.
    pub builds_failed: u64,
    pub copies_refused: u64,
    /// Copies in a mode other than compaction: the console's builder does nothing for them.
    pub copies_other_mode: u64,
    pub geometries_refused: u64,
    pub table_full: u64,
    /// The title's own inputs out of range, as `rt_inputs.comp` counts them.
    pub inputs_altered: [u64; 4],
    pub instances_unresolved: u64,
    /// Structure chunks placed in the PC's memory (no room on the card after the reclaimer: the
    /// compensating last step, never the normal path), and chunks the reclaimer made room for.
    pub host_chunks: u64,
    pub reclaimed_chunks: u64,
    /// Structure chunks of one request's size, made when no place held a whole chunk.
    pub exact_chunks: u64,
    /// The census of what the title asked (its build descriptions, as given): triangle
    /// geometries with and without the OPAQUE flag, with a transform, AABB geometries; top-level
    /// instances asked; and, from the instances pass, instances with FORCE_OPAQUE,
    /// FORCE_NON_OPAQUE, CULL_DISABLE, FRONT_COUNTERCLOCKWISE, a rebraid hint, mask 0.
    pub census: Census,
}

/// What the title's builds asked, counted as given (see [`RtStats::census`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub triangles_opaque: u64,
    pub triangles_non_opaque: u64,
    pub triangles_transformed: u64,
    pub aabbs: u64,
    pub instances: u64,
    pub instance_flags: [u64; 6],
}

impl Census {
    /// A bottom level's geometries, as the title described them.
    pub fn bottom(&mut self, geometries: &[Geometry]) {
        for g in geometries {
            match g.kind {
                0 if g.flags & 1 != 0 => self.triangles_opaque += 1,
                0 => self.triangles_non_opaque += 1,
                1 => self.aabbs += 1,
                _ => {}
            }
            if g.kind == 0 && g.transform() != 0 {
                self.triangles_transformed += 1;
            }
        }
    }
}

/// The hardware-RT manager (front thread only).
pub struct Rt {
    accel: ash::khr::acceleration_structure::Device,
    pub inputs_pipeline: vk::Pipeline,
    pub inputs_layout: vk::PipelineLayout,
    heap: AsHeap,
    ring: Ring,
    upload: Ring,
    scratch_align: u64,
    pub book: Book,
    hosts: HashMap<Sid, Host>,
    /// The bottom levels' table written for this round: (snapshot, round, device address, rows).
    /// A lease of the upload ring, like the jobs it is read with.
    table_lease: Option<(u32, u64, u64, u32)>,
    /// The top-level table (set 0 binding 7) and the empty top level at entry 0.
    pub table_buffer: Buffer,
    /// The keys' area of the heap's tables buffer (`TLAS_KEYS`), 8 bytes an entry.
    keys: *mut u8,
    empty: Option<(vk::AccelerationStructureKHR, u64)>,
    /// Entries to point at the empty top level before the next lists (top levels forgotten).
    pub pending_table: Vec<(u32, u64)>,
    queries: vk::QueryPool,
    free_queries: Vec<u32>,
    /// Serialization-size query slots, and those in use with the submission that writes them.
    serial_queries: vk::QueryPool,
    free_serial: Vec<u32>,
    serial_pending: Vec<(u64, u32)>,
    /// Bottom levels to compact in place of themselves at the next maintenance.
    due: Vec<Sid>,
    /// Derived registrations of console structures: id to console address, and back.
    derived: HashMap<umem::derived::DerivedId, u64>,
    derived_of: HashMap<u64, umem::derived::DerivedId>,
    counters: Buffer,
    /// Console addresses whose structure was forgotten (memory changed or moved), and every
    /// address a structure was ever built at: what an unresolved instance's key was (bounded).
    forgotten_at: std::collections::HashSet<u64>,
    built_at: std::collections::HashSet<u64>,
    /// Console addresses whose last build was refused (its address names nothing): an unresolved
    /// instance naming one is that refusal's consequence, not a structure the title never built.
    refused_at: std::collections::HashSet<u64>,
    pub stats: RtStats,
    compacting_own: bool,
    /// The first reason a build or copy was refused (the report says it).
    pub first_error: Option<String>,
    value: u64,
    done: u64,
    round: u64,
}

// SAFETY: Vulkan handles and mapped buffers used by the front's thread.
unsafe impl Send for Rt {}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE` answers of a built structure
/// (the console writes them from the built structure: one GPU program for the compacted and the
/// current size, another for the serialization; stream-rt.md E10). `size`: our structure's size;
/// `compact`: its compacted-size query (a compactable bottom level); `serial`: a serialization
/// query slot if one is asked; `pointers`: a top level's instances (bottom levels it points at).
fn answers(b: &Build, size: u64, compact: Option<u32>, mut serial: impl FnMut() -> Option<u32>, pointers: u64, rec: &mut RtRecord) -> (u64, Option<u32>) {
    let (mut unknown, mut slot) = (0, None);
    for &(address, kind) in &b.postbuild {
        match kind {
            // Compacted size: the query of the build; a structure built without compaction (an
            // updatable bottom level, a top level) compacts to its own size.
            0 => match compact {
                Some(query) => rec.queried.push(Queried { address, serial: false, query, at: None }),
                None => rec.postbuild.push((address, size)),
            },
            // Current size.
            3 => rec.postbuild.push((address, size)),
            // Serialization: its size (a query of the built structure) and the bottom-level pointers.
            2 => {
                match slot.or_else(&mut serial) {
                    Some(query) => {
                        slot = Some(query);
                        rec.queried.push(Queried { address, serial: true, query, at: None });
                    }
                    None => unknown += 1,
                }
                rec.postbuild.push((address + 8, pointers));
            }
            // Tools' and the offline statistics (refused by the console for builds at run time).
            _ => unknown += 1,
        }
    }
    (unknown, slot)
}

/// Planning state of one call: the jobs and the record.
struct Call {
    jobs: Vec<Job>,
    rec: RtRecord,
}

impl Rt {
    /// The manager, or `None` when hardware RT is switched off.
    pub fn new(g: &Gpu, heap: &crate::heap::Heap) -> Result<Option<Rt>, String> {
        if !umem::hw_rt_requested() {
            return Ok(None);
        }
        let accel = ash::khr::acceleration_structure::Device::new(&g.instance, &g.dev);
        let mut props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        // SAFETY: a query on a live physical device; the chain lives across the call.
        unsafe { g.instance.get_physical_device_properties2(g.pdev, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut props)) };
        let e = |x: vk::Result| format!("rt: {x}");
        // SAFETY: object creation on a live device.
        let (inputs_layout, inputs_pipeline, queries, serial_queries) = unsafe {
            let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 28 }];
            let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).map_err(e)?;
            let code: Vec<u32> = RT_INPUTS_SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(e)?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let r = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None);
            g.dev.destroy_shader_module(module, None);
            let pipe = r.map_err(|(_, x)| e(x))?[0];
            let qp = g.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR).query_count(QUERIES), None).map_err(e)?;
            let sq = g.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR).query_count(QUERIES), None).map_err(e)?;
            (layout, pipe, qp, sq)
        };
        let entries = vkshader::emit::TLAS_TABLE_ENTRIES as usize;
        let table_buffer = g.buffer(umem::budget::Account::RtScratch, entries as u64 * 8, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, Place::Upload)?;
        let counters = g.buffer(umem::budget::Account::RtScratch, 128, vk::BufferUsageFlags::STORAGE_BUFFER, Place::Upload)?;
        let keys_end = u64::from(vkshader::emit::TLAS_KEYS) + entries as u64 * 8;
        if keys_end > heap.tables.size {
            return Err(format!("the tables buffer ({} B) has no room for the top-level keys (to {keys_end})", heap.tables.size));
        }
        // SAFETY: fresh mapped buffers no GPU work reads yet; the keys' area is inside the tables.
        let keys = unsafe {
            std::ptr::write_bytes(table_buffer.ptr, 0, entries * 8);
            std::ptr::write_bytes(counters.ptr, 0, 128);
            heap.tables.ptr.add(vkshader::emit::TLAS_KEYS as usize)
        };
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        Ok(Some(Rt {
            accel,
            inputs_pipeline,
            inputs_layout,
            heap: AsHeap { chunks: Vec::new(), chunk: 64 << 20, bad_frees: 0, host_chunks: 0, reclaimed_chunks: 0, exact_chunks: 0 },
            ring: Ring::new("xuma rt inputs", usage, vk::BufferUsageFlags2KHR::empty(), Place::Device, 32 << 20),
            upload: Ring::new("xuma rt jobs", usage, vk::BufferUsageFlags2KHR::empty(), Place::Upload, 4 << 20),
            scratch_align: u64::from(props.min_acceleration_structure_scratch_offset_alignment).max(256),
            book: Book::new(entries),
            hosts: HashMap::new(),
            table_lease: None,
            table_buffer,
            keys,
            empty: None,
            pending_table: Vec::new(),
            queries,
            free_queries: (0..QUERIES).rev().collect(),
            serial_queries,
            free_serial: (0..QUERIES).rev().collect(),
            serial_pending: Vec::new(),
            due: Vec::new(),
            derived: HashMap::new(),
            derived_of: HashMap::new(),
            counters,
            forgotten_at: std::collections::HashSet::new(),
            built_at: std::collections::HashSet::new(),
            refused_at: std::collections::HashSet::new(),
            stats: RtStats::default(),
            compacting_own: false,
            first_error: None,
            value: 0,
            done: 0,
            round: 0,
        }))
    }

    pub fn ctx(&self) -> RtCtx {
        RtCtx { accel: self.accel.clone(), inputs: (self.inputs_pipeline, self.inputs_layout), table: self.table_buffer.buf, queries: self.queries, serial_queries: self.serial_queries }
    }

    /// The Execute's timeline value and the GPU's progress: what completed is collected first,
    /// before this round allocates anything (the leases it reads back are not reused before).
    pub fn round(&mut self, g: &Gpu, value: u64, done: u64) {
        self.value = value;
        self.done = done;
        self.round += 1;
        self.collect(g, done);
    }

    /// `dest`'s build was refused (bounded, for the report's unresolved sample).
    fn note_refused(&mut self, dest: u64) {
        if self.refused_at.len() < 1 << 20 {
            self.refused_at.insert(dest);
        }
    }

    fn refuse(&mut self, why: impl FnOnce() -> String) {
        if self.first_error.is_none() {
            self.first_error = Some(why());
        }
    }

    /// Storage and a Vulkan structure of `size` bytes.
    fn make(&mut self, sp: &mut Space<'_>, size: u64, top: bool) -> Result<(vk::AccelerationStructureKHR, u64, (usize, u64, u64)), String> {
        let (chunk, at) = self.heap.alloc(sp, size)?;
        let ci = vk::AccelerationStructureCreateInfoKHR::default()
            .buffer(self.heap.buffer(chunk))
            .offset(at)
            .size(size)
            .ty(if top { vk::AccelerationStructureTypeKHR::TOP_LEVEL } else { vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL });
        // SAFETY: object creation on a live device; the storage is this structure's.
        let accel = match unsafe { self.accel.create_acceleration_structure(&ci, None) } {
            Ok(a) => a,
            Err(x) => {
                self.heap.free(chunk, at, size);
                return Err(format!("acceleration structure: {x}"));
            }
        };
        // SAFETY: a query on the structure just made.
        let addr = unsafe { self.accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(accel)) };
        Ok((accel, addr, (chunk, at, size)))
    }

    /// A host structure of `size` bytes in the books (named by nobody, not recorded yet).
    fn create(&mut self, sp: &mut Space<'_>, size: u64, top: bool, compact: bool) -> Result<Sid, String> {
        let (accel, addr, storage) = self.make(sp, size, top)?;
        let s = self.book.create(top, self.value);
        self.hosts.insert(s, Host { accel, addr, storage, query: None, compacted: None, round: self.round, compact, bits: None, updatable: None });
        self.stats.structures += 1;
        Ok(s)
    }

    /// Destroys structure `s`'s Vulkan side (the books let it go).
    fn destroy(&mut self, s: Sid) {
        if let Some(h) = self.hosts.remove(&s) {
            // SAFETY: the books say no submission and no live top level uses it.
            unsafe { self.accel.destroy_acceleration_structure(h.accel, None) };
            self.heap.free(h.storage.0, h.storage.1, h.storage.2);
            if let Some(q) = h.query {
                self.free_queries.push(q);
            }
            self.stats.destroyed += 1;
        }
    }

    /// A prepared structure whose build is given up: never recorded, let go now.
    fn discard(&mut self, s: Sid) {
        self.book.discard(s);
        self.destroy(s);
        self.stats.destroyed -= 1;
        self.stats.structures -= 1;
    }

    fn sizes(&self, geoms: &[Geom], counts: &[u32], top: bool, flags: vk::BuildAccelerationStructureFlagsKHR) -> (u64, u64) {
        let (size, build, _) = self.sizes3(geoms, counts, top, flags);
        (size, build)
    }

    /// Structure size, build scratch and update scratch.
    fn sizes3(&self, geoms: &[Geom], counts: &[u32], top: bool, flags: vk::BuildAccelerationStructureFlagsKHR) -> (u64, u64, u64) {
        let vg: Vec<vk::AccelerationStructureGeometryKHR<'_>> = geoms.iter().map(Geom::vk).collect();
        let ty = if top { vk::AccelerationStructureTypeKHR::TOP_LEVEL } else { vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL };
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(ty).flags(flags).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(&vg);
        let mut s = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: a query; the geometry descriptions live across the call.
        unsafe { self.accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, counts, &mut s) };
        (s.acceleration_structure_size, s.build_scratch_size, s.update_scratch_size)
    }

    fn lease(&mut self, sp: &mut Space<'_>, bytes: u64, align: u64) -> Result<u64, String> {
        let (i, o) = self.ring.alloc_within(sp, bytes.max(16), align, u32::MAX, self.value, self.done)?;
        Ok(self.ring.buffer(i).addr + o)
    }

    fn scratch(&mut self, sp: &mut Space<'_>, bytes: u64) -> Result<u64, String> {
        Ok(self.lease(sp, bytes + self.scratch_align, self.scratch_align)?.next_multiple_of(self.scratch_align))
    }

    /// The record that makes the empty top level (entry 0: every lookup that finds nothing
    /// misses), once, for the first Execute's setup, before any list.
    pub fn start(&mut self, sp: &mut Space<'_>) -> Option<Result<RtRecord, String>> {
        if self.empty.is_some() {
            return None;
        }
        let mut make = |rt: &mut Rt| -> Result<RtRecord, String> {
            let geom = Geom::Instances { data: 0 };
            let (size, scratch) = rt.sizes(&[geom], &[0], true, vk::BuildAccelerationStructureFlagsKHR::empty());
            let (accel, addr, _) = rt.make(sp, size, true)?;
            let s = rt.scratch(sp, scratch)?;
            rt.empty = Some((accel, addr));
            Ok(RtRecord { builds: vec![AsBuild { top: true, flags: vk::BuildAccelerationStructureFlagsKHR::empty(), dst: accel, scratch: s, geoms: vec![geom], counts: vec![0], query: None, src: vk::AccelerationStructureKHR::null(), serial: None }], table: vec![(0, addr)], ..Default::default() })
        };
        Some(make(self))
    }

    fn empty_addr(&self) -> u64 {
        self.empty.map_or(0, |e| e.1)
    }

    /// `dest` names nothing from this submission on; a top level's entry points at the empty
    /// top level in command order (`out`).
    fn forget(&mut self, dest: u64, out: &mut Vec<(u32, u64)>) {
        if let Some(e) = self.book.forget(dest, self.value) {
            out.push((e, self.empty_addr()));
        }
    }

    /// Names `dest` with `s` from this submission on; a top level's entry gets its address in
    /// command order (`rec`).
    fn publish(&mut self, dest: u64, s: Sid, rec: &mut RtRecord) {
        let top = self.book.slot(s).top;
        // A different kind over the address: the old name goes first (its entry, if a top level,
        // released in order).
        if self.book.named(dest).is_some_and(|o| self.book.slot(o).top != top) {
            self.forget(dest, &mut rec.table);
        }
        self.book.name(dest, s, self.value);
        if !top {
            return;
        }
        use vkshader::emit::{TLAS_PROBES, TLAS_TABLE_ENTRIES, tlas_hash};
        let first = tlas_hash(dest as u32, (dest >> 32) as u32);
        let probes = (0..TLAS_PROBES).map(move |k| {
            let e = (first + k) & (TLAS_TABLE_ENTRIES - 1);
            if e == 0 { 1 } else { e }
        });
        match self.book.entry(dest, probes) {
            Some((e, new)) => {
                if new {
                    // An entry no lookup matches before: its key written now.
                    // SAFETY: inside the keys' area of the tables buffer (checked at `new`).
                    unsafe { std::ptr::copy_nonoverlapping(dest.to_le_bytes().as_ptr(), self.keys.add(e as usize * 8), 8) };
                }
                rec.table.push((e, self.hosts[&s].addr));
            }
            None => {
                self.stats.table_full += 1;
                self.refuse(|| format!("top-level table: every probe of {dest:#x} taken"));
            }
        }
    }

    /// The console structure at `dest` registered at `position` by its header: a new page there (or
    /// none) ends it. Not by all the bytes it may take: the size the title was told is an upper
    /// bound, the title gives the memory it does not use to others, and a change of theirs ended
    /// structures its top levels still named (xr66: 63 of 137 pages of one were never its own).
    fn register(&mut self, dest: u64, position: u64) {
        if self.derived_of.contains_key(&dest) {
            return;
        }
        let id = umem::derived::register_at(position, &[(umem::derived::Kind::RtStructure, (dest, HEADER), false)])[0];
        self.derived.insert(id, dest);
        self.derived_of.insert(dest, id);
    }

    /// A derived invalidation: the console structure it names is forgotten (true when it was one
    /// of ours); a top level's entry points at the empty top level before the next lists.
    pub fn invalidated(&mut self, id: umem::derived::DerivedId, cause: umem::derived::Cause) -> bool {
        if !self.derived.contains_key(&id) {
            return false;
        }
        // Only a new identity ends a structure: the host structure is made from the build's
        // inputs, not from the console bytes at its address (nothing of ours writes those). Bytes
        // written there (a store into the same 64 KiB block, a neighbour's data) leave it as the
        // title built it: forgetting it on those dropped bottom levels the title's top levels
        // still named (xr20: 632,587 unresolved instances, every key "forgotten").
        if cause != umem::derived::Cause::Mapping {
            self.stats.dest_writes += 1;
            return true;
        }
        let Some(dest) = self.derived.remove(&id) else { return false };
        umem::derived::unregister(id);
        self.derived_of.remove(&dest);
        if self.book.named(dest).is_some() {
            if self.forgotten_at.len() < 1 << 20 {
                self.forgotten_at.insert(dest);
            }
            let mut out = std::mem::take(&mut self.pending_table);
            self.forget(dest, &mut out);
            self.pending_table = out;
            self.stats.forgotten += 1;
        }
        true
    }

    /// Plans one `HwRtBuild` call: bottom levels, then top levels (which may name the bottom
    /// levels before them). The call's inputs table is reserved first for every build it may
    /// need; each build is then prepared whole and only then named and published; one that
    /// cannot be made is taken out and its address names nothing.
    pub fn plan_build(&mut self, sp: &mut Space<'_>, builds: &[Build], bias: u64, position: u64, sent: u64) -> RtRecord {
        let mut call = Call { jobs: Vec::new(), rec: RtRecord::default() };
        // At most three jobs a geometry and one a top level.
        let bound: u64 = builds.iter().map(|b| if b.kind == 0 { 1 } else { 3 * b.geometries.len() as u64 }).sum();
        let jobs_at = if bound > 0 {
            match self.upload.alloc_within(sp, bound * 64, 64, u32::MAX, self.value, self.done) {
                Ok((i, o)) => Some((i, o)),
                Err(e) => {
                    // Nothing prepared, nothing named: every build of the call refused, their
                    // addresses name nothing.
                    for b in builds {
                        self.forget(b.dest, &mut call.rec.table);
                        self.note_refused(b.dest);
                    }
                    self.stats.builds_failed += builds.len() as u64;
                    self.refuse(|| format!("inputs table: {e}"));
                    return call.rec;
                }
            }
        } else {
            None
        };
        let (bottoms, tops): (Vec<&Build>, Vec<&Build>) = builds.iter().partition(|b| b.kind != 0);
        for b in bottoms.into_iter().chain(tops) {
            let (jobs_before, builds_before) = (call.jobs.len(), call.rec.builds.len());
            if b.kind == 0 {
                self.stats.census.instances += if b.instances == 0 { 0 } else { u64::from(b.num_descs) };
            } else {
                self.stats.census.bottom(&b.geometries);
            }
            let staged = if b.kind == 0 { self.stage_top(sp, b, bias, &mut call) } else { self.stage_bottom(sp, b, bias, &mut call) };
            match staged {
                Ok(s) => {
                    // Its postbuild answers, from the structure just prepared.
                    if !b.postbuild.is_empty() {
                        let h = &self.hosts[&s];
                        let (size, compact) = (h.storage.2, h.query);
                        let pointers = if b.kind == 0 && b.instances != 0 { u64::from(b.num_descs) } else { 0 };
                        let free = &mut self.free_serial;
                        let (unknown, slot) = answers(b, size, compact, || free.pop(), pointers, &mut call.rec);
                        if let Some(q) = slot {
                            if let Some(last) = call.rec.builds.last_mut() {
                                last.serial = Some(q);
                            }
                            self.serial_pending.push((self.value, q));
                        }
                        self.stats.postbuild += b.postbuild.len() as u64;
                        self.stats.postbuild_unknown += unknown;
                    }
                    if self.built_at.len() < 1 << 20 {
                        self.built_at.insert(b.dest);
                    }
                    self.refused_at.remove(&b.dest);
                    self.publish(b.dest, s, &mut call.rec);
                    self.register(b.dest, position);
                }
                Err((s, e)) => {
                    // A refused build answers the size the title was told (counted refused).
                    for &(address, kind) in &b.postbuild {
                        if kind != 2 {
                            call.rec.postbuild.push((address, b.told));
                        }
                    }
                    call.jobs.truncate(jobs_before);
                    call.rec.builds.truncate(builds_before);
                    if let Some(s) = s {
                        self.discard(s);
                    }
                    self.forget(b.dest, &mut call.rec.table);
                    self.note_refused(b.dest);
                    self.stats.builds_failed += 1;
                    self.refuse(|| format!("build at {:#x}: {e}", b.dest));
                }
            }
        }
        // C0's in-flight book: the title memory the builds read (vertices, indices, transforms,
        // boxes, instances), with the position their Execute was sent at. By the bytes each
        // job reads for certain (16-bit indices: the least an index job reads).
        for j in &call.jobs {
            let bytes = match j.mode {
                mode::POSITIONS | mode::QUANT24 | mode::AABBS => u64::from(j.count) * u64::from(j.limit),
                mode::TRANSFORM => 48,
                mode::INSTANCES => u64::from(j.count) * 64,
                _ => u64::from(j.count) * 6,
            };
            umem::inflight::note_at(j.src.wrapping_sub(bias), bytes.max(1), sent);
        }
        if let (Some((i, o)), false) = (jobs_at, call.jobs.is_empty()) {
            let mut first = 0u32;
            for j in &mut call.jobs {
                j.first = first;
                first += j.count;
            }
            let b = self.upload.buffer(i);
            // SAFETY: the reserved, mapped range (at most `bound` jobs); `Job` is plain data.
            unsafe { b.write(o, std::slice::from_raw_parts(call.jobs.as_ptr().cast::<u8>(), call.jobs.len() * 64)) };
            call.rec.inputs = Some((b.addr + o, call.jobs.len() as u32, first, self.counters.addr));
        }
        call.rec
    }

    /// Prepares a bottom level: its inputs' jobs, its structure, scratch and size query.
    fn stage_bottom(&mut self, sp: &mut Space<'_>, b: &Build, bias: u64, call: &mut Call) -> Result<Sid, (Option<Sid>, String)> {
        let aabbs = b.geometries.iter().any(|x| x.kind == 1);
        let mut geoms = Vec::with_capacity(b.geometries.len());
        let mut counts = Vec::with_capacity(b.geometries.len());
        let dummy = self.lease(sp, 64, 16).map_err(|e| (None, e))?;
        // A geometry that cannot be given keeps its place empty: GeometryIndex stays the title's.
        let empty = |aabbs: bool| if aabbs { Geom::Aabbs { flags: 0, data: dummy, stride: 24 } } else { Geom::Triangles { flags: 0, vertices: dummy, max_vertex: 0, indices: 0, transform: 0 } };
        for x in &b.geometries {
            let flags = x.flags & 3;
            match (x.kind, aabbs) {
                (0, false) => match self.triangles(sp, x, flags, bias, &mut call.jobs).map_err(|e| (None, e))? {
                    Some((geom, tris)) => {
                        geoms.push(geom);
                        counts.push(tris);
                    }
                    None => {
                        geoms.push(empty(false));
                        counts.push(0);
                    }
                },
                (1, true) => {
                    let (n, start, stride) = x.aabbs();
                    if n == 0 || start == 0 || start % 8 != 0 || stride < 24 || stride % 8 != 0 || n > MAX_ELEMENTS {
                        if n != 0 {
                            self.stats.geometries_refused += 1;
                        }
                        geoms.push(empty(true));
                        counts.push(0);
                    } else {
                        // Copied out of title memory by the inputs pass: the build reads only
                        // our memory (a count or stride past the title's range reads zeros there,
                        // not an unbound page).
                        let data = self.lease(sp, n * 24, 16).map_err(|e| (None, e))?;
                        call.jobs.push(Job { src: start + bias, dst: data, count: n as u32, limit: stride as u32, mode: mode::AABBS, ..Default::default() });
                        geoms.push(Geom::Aabbs { flags, data, stride: 24 });
                        counts.push(n as u32);
                    }
                }
                _ => {
                    if x.kind != NULL_GEOMETRY {
                        self.stats.geometries_refused += 1;
                    }
                    geoms.push(empty(aabbs));
                    counts.push(0);
                }
            }
        }
        // Position fetch reads the hit triangle's vertices from the structure. A bottom level the
        // title builds updatable keeps `ALLOW_UPDATE` (its updates refit it); any other may be
        // compacted (the title's copy, or ours once it stays unchanged), as the old renderer did.
        type F = vk::BuildAccelerationStructureFlagsKHR;
        let mut flags = F::from_raw(b.flags & 0x1F) | F::ALLOW_DATA_ACCESS;
        let updatable = flags.contains(F::ALLOW_UPDATE);
        if !updatable {
            flags |= F::ALLOW_COMPACTION;
        }
        let want = shape(flags, &geoms, &counts);
        // `PERFORM_UPDATE`: a refit of the source's structure when it was built updatable with the
        // same shape in an earlier submission (the update reads it); else built whole. Into a new
        // structure: work already submitted keeps tracing the source, which lives until this one.
        let src = if b.is_update() {
            let from = self.book.named(b.source).filter(|&x| self.book.is_live(x) && !self.book.slot(x).top && self.book.slot(x).built < self.value && self.hosts.get(&x).is_some_and(|h| h.updatable.as_ref() == Some(&want)));
            if from.is_none() {
                self.stats.updates_built_whole += 1;
            }
            from
        } else {
            None
        };
        let (size, build_scratch, update_scratch) = self.sizes3(&geoms, &counts, false, flags);
        // In place, as the console updates: the title's update into its own source, which no other
        // address names (a clone shares the structure and keeps its content: a snapshot). Work
        // submitted before traces the old content first (one queue, the build's barrier); top
        // levels keep naming the same structure (the title builds them again after an update).
        // No structure made, no memory doubled, the books' version unchanged (no new instance
        // table).
        if let Some(x) = src.filter(|&x| b.source == b.dest && self.book.named(b.dest) == Some(x) && self.book.slot(x).names == 1) {
            let sc = self.scratch(sp, update_scratch).map_err(|e| (None, e))?;
            self.book.rebuilt(x, self.value);
            self.stats.refits += 1;
            self.stats.refits_in_place += 1;
            self.stats.blas += 1;
            let accel = self.hosts[&x].accel;
            call.rec.builds.push(AsBuild { top: false, flags, dst: accel, scratch: sc, geoms, counts, query: None, src: accel, serial: None });
            return Ok(x);
        }
        let s = self.create(sp, size, false, false).map_err(|e| (None, e))?;
        let sc = self.scratch(sp, if src.is_some() { update_scratch } else { build_scratch }).map_err(|e| (Some(s), e))?;
        let query = if flags.contains(F::ALLOW_COMPACTION) { self.free_queries.pop() } else { None };
        let src_accel = match src {
            Some(x) => {
                self.book.used(x, self.value);
                self.stats.refits += 1;
                self.hosts[&x].accel
            }
            None => vk::AccelerationStructureKHR::null(),
        };
        let h = self.hosts.get_mut(&s).unwrap();
        h.query = query;
        h.updatable = updatable.then_some(want);
        call.rec.builds.push(AsBuild { top: false, flags, dst: h.accel, scratch: sc, geoms, counts, query, src: src_accel, serial: None });
        self.stats.blas += 1;
        Ok(s)
    }

    /// A triangle geometry's inputs: the jobs that make them and the geometry, or `None` for an
    /// empty one (counted when the title gave a format the console builder does not take).
    fn triangles(&mut self, sp: &mut Space<'_>, x: &Geometry, flags: u32, bias: u64, jobs: &mut Vec<Job>) -> Result<Option<(Geom, u32)>, String> {
        let (vcount, icount) = (x.vertex_count(), x.index_count());
        let tris = if icount > 0 { icount / 3 } else { vcount / 3 };
        let vfmt = x.vertex_format();
        let kind = if vfmt == VFMT_QUANT24 { Some(u32::MAX) } else { vertex_kind(vfmt) };
        let imode = match x.index_format() {
            _ if icount == 0 => Some(None),
            IFMT_R16_UINT => Some(Some(mode::IB16)),
            IFMT_R32_UINT | IFMT_R32_TYPELESS => Some(Some(mode::IB32)),
            IFMT_MESHLET => Some(Some(mode::MESHLET)),
            _ => None,
        };
        let (Some(kind), Some(imode)) = (kind, imode) else {
            self.stats.geometries_refused += 1;
            return Ok(None);
        };
        if vcount == 0 || tris == 0 || x.vertex_buffer() == 0 || (icount > 0 && x.index_buffer() == 0) {
            return Ok(None);
        }
        if u64::from(vcount) > MAX_ELEMENTS || u64::from(tris) > MAX_ELEMENTS {
            self.stats.geometries_refused += 1;
            return Ok(None);
        }
        let stride = (x.vertex_stride() & 0x7FFF) as u32;
        let vb = self.lease(sp, u64::from(vcount) * 12, 16)?;
        jobs.push(if kind == u32::MAX {
            Job { src: x.vertex_buffer() + bias, dst: vb, count: vcount, limit: stride.max(8), mode: mode::QUANT24, ..Default::default() }
        } else {
            Job { src: x.vertex_buffer() + bias, dst: vb, count: vcount, limit: stride, mode: mode::POSITIONS, fmt: kind, ..Default::default() }
        });
        let mut indices = 0;
        if let Some(m) = imode {
            let ib = self.lease(sp, u64::from(tris) * 12, 16)?;
            jobs.push(Job { src: x.index_buffer() + bias, dst: ib, count: tris, limit: vcount, mode: m, ..Default::default() });
            indices = ib;
        }
        let mut transform = 0;
        if x.transform() != 0 {
            let t = self.lease(sp, 48, 16)?;
            jobs.push(Job { src: x.transform() + bias, dst: t, count: 12, mode: mode::TRANSFORM, ..Default::default() });
            transform = t;
        }
        Ok(Some((Geom::Triangles { flags, vertices: vb, max_vertex: vcount - 1, indices, transform }, tris)))
    }

    /// Prepares a top level: the bottom levels' table it resolves against, its instances' job
    /// (with the bitmap of rows named), its structure and scratch.
    fn stage_top(&mut self, sp: &mut Space<'_>, b: &Build, bias: u64, call: &mut Call) -> Result<Sid, (Option<Sid>, String)> {
        let n = if b.instances == 0 { 0 } else { b.num_descs };
        let (k, table, entries) = self.snapshot(sp).map_err(|e| (None, e))?;
        let out = self.lease(sp, u64::from(n.max(1)) * 64, 16).map_err(|e| (None, e))?;
        let words = entries.div_ceil(32).max(1);
        let (bi, bo) = self.upload.alloc_within(sp, u64::from(words) * 4, 16, u32::MAX, self.value, self.done).map_err(|e| (None, e))?;
        let bits = self.upload.buffer(bi);
        // SAFETY: a mapped chunk no running work reads.
        unsafe { std::ptr::write_bytes(bits.ptr.add(bo as usize), 0, words as usize * 4) };
        let (bits_addr, bits_ptr) = (bits.addr + bo, bits.ptr.wrapping_add(bo as usize) as *const u32);
        let flags = vk::BuildAccelerationStructureFlagsKHR::from_raw(b.flags & 0x1F) & !vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
        if b.flags & 0x20 != 0 {
            self.stats.updates_built_whole += 1;
        }
        let geoms = vec![Geom::Instances { data: out }];
        let (size, scratch) = self.sizes(&geoms, &[n], true, flags);
        let s = self.create(sp, size, true, false).map_err(|e| (None, e))?;
        let sc = self.scratch(sp, scratch).map_err(|e| (Some(s), e))?;
        if n > 0 {
            call.jobs.push(Job { src: b.instances + bias, dst: out, aux: table, count: n, limit: entries, mode: mode::INSTANCES, bits: bits_addr, ..Default::default() });
        }
        self.book.built_from(s, k);
        let h = self.hosts.get_mut(&s).unwrap();
        h.bits = Some((bits_ptr, words));
        call.rec.builds.push(AsBuild { top: true, flags, dst: h.accel, scratch: sc, geoms, counts: vec![n], query: None, src: vk::AccelerationStructureKHR::null(), serial: None });
        self.stats.tlas += 1;
        Ok(s)
    }

    /// The bottom levels' table now: the books' snapshot, written once a round into a lease of
    /// the upload ring (read by this round's instance jobs only; the books keep the rows). It was
    /// a buffer of its own per snapshot, a device allocation at each change of the books (609 in
    /// xr76), and the first allocation to fail with the card full: 188 builds refused there, and
    /// the instances that named their addresses unresolved.
    fn snapshot(&mut self, sp: &mut Space<'_>) -> Result<(u32, u64, u32), String> {
        let ids: HashMap<u64, umem::derived::DerivedId> = self.derived_of.iter().map(|(&d, &id)| (d, id)).collect();
        let (k, fresh) = self.book.snapshot(self.value, |a, _| {
            let Some(&id) = ids.get(&a) else { return vec![] };
            umem::derived::other_addresses_at_position(&[id]).into_iter().flat_map(|(_, v)| v).collect()
        });
        if fresh {
            self.stats.tables += 1;
        }
        if let Some((_, _, addr, n)) = self.table_lease.filter(|&(lk, round, ..)| lk == k && round == self.round) {
            return Ok((k, addr, n));
        }
        let rows = self.book.snapshot_rows(k);
        let (i, o) = self.upload.alloc_within(sp, (rows.len() as u64 * 16).max(16), 16, u32::MAX, self.value, self.done)?;
        let b = self.upload.buffer(i);
        for (r, &(a, s)) in rows.iter().enumerate() {
            let mut row = [0u8; 16];
            row[..8].copy_from_slice(&a.to_le_bytes());
            row[8..].copy_from_slice(&self.hosts[&s].addr.to_le_bytes());
            // SAFETY: the lease just taken, 16 bytes a row inside it; no running work reads it.
            unsafe { b.write(o + r as u64 * 16, &row) };
        }
        let (addr, n) = (b.addr + o, rows.len() as u32);
        self.table_lease = Some((k, self.round, addr, n));
        Ok((k, addr, n))
    }

    /// Plans one `HwRtCopy` call (the title's builder's copy). A compacting copy gets a compacted
    /// structure when the source's compacted size is known, else the source's; any other mode does
    /// nothing, as the console's builder.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_copy(&mut self, sp: &mut Space<'_>, dest: u64, src: u64, mode: u32, position: u64) -> RtRecord {
        let mut rec = RtRecord::default();
        // The console's builder copies for the compacting mode only: its copy entry point does
        // nothing for any other mode (clone, the tools' modes), and the destination keeps what it
        // held (the builder library, read-only analysis: docs/xuma/audit/stream-rt.md, RT-E2).
        if mode != 1 {
            self.stats.copies_other_mode += 1;
            return rec;
        }
        let Some(s) = self.book.named(src) else {
            self.stats.copies_refused += 1;
            self.refuse(|| format!("compacting copy of {src:#x}: no structure there"));
            // The destination's former content is not what the title asked for any more.
            self.forget(dest, &mut rec.table);
            return rec;
        };
        self.stats.copies += 1;
        let mut named = s;
        if !self.book.slot(s).top {
            self.stats.compactions_asked += 1;
            match self.compacted(sp, s) {
                Ok(Some((c, from, to))) => {
                    rec.compactions.push((from, to));
                    // The compacted copy holds what the source holds (a compaction changes no
                    // traversal result), from the copy on: every address naming the source names
                    // the copy, as our own compaction does, and the source goes once nothing
                    // holds it. The title lets the source's memory go after its compacting copy;
                    // the source's name kept the uncompacted structure alive on the card
                    // (xr76: 699 compactions of ours asked again of such sources, refused).
                    self.book.replace(s, c, self.value);
                    named = c;
                }
                Ok(None) => self.stats.compactions_deferred += 1,
                Err(e) => self.refuse(|| format!("compaction of {src:#x}: {e}")),
            }
        }
        self.publish(dest, named, &mut rec);
        self.register(dest, position);
        self.refused_at.remove(&dest);
        rec
    }

    /// A compacted copy of bottom level `s` (its size known from its query): the new structure,
    /// the copy's source and destination; `None` while the size is not known yet.
    #[allow(clippy::type_complexity)]
    fn compacted(&mut self, sp: &mut Space<'_>, s: Sid) -> Result<Option<(Sid, vk::AccelerationStructureKHR, vk::AccelerationStructureKHR)>, String> {
        // `XUMA_RT_COMPACT` (A/B): `0` none (a compacting copy names the source), `title` only
        // the title's compacting copies, `own` only ours; default both.
        if !compaction_allowed(self.compacting_own) {
            return Ok(None);
        }
        // One compacted copy per structure, by construction: a compacted copy has no size query,
        // and a compacted source is named by nothing after its copy (`Book::replace`). A second
        // compaction of one source lost the device in every run that made one (xr10-xr18).
        let Some(size) = self.hosts[&s].compacted else { return Ok(None) };
        // The size the query gave: above zero and at most the structure's own.
        if size == 0 || size > self.hosts[&s].storage.2 {
            self.stats.compactions_bad_size += 1;
            let own = self.hosts[&s].storage.2;
            self.refuse(|| format!("compacted size {size} for a structure of {own}"));
            return Ok(None);
        }
        let c = self.create(sp, size, false, true)?;
        let (from, to) = (self.hosts[&s].accel, self.hosts[&c].accel);
        self.stats.compacted_saved += self.hosts[&s].storage.2.saturating_sub(size);
        Ok(Some((c, from, to)))
    }

    /// The front's own maintenance for the next setup (`compacting_own` set while it runs): bottom levels unchanged long enough
    /// compacted in place of themselves (every address naming one names the compacted copy).
    pub fn maintenance(&mut self, sp: &mut Space<'_>) -> RtRecord {
        let mut rec = RtRecord::default();
        self.compacting_own = true;
        for s in std::mem::take(&mut self.due) {
            if !self.hosts.contains_key(&s) || self.book.slot(s).names == 0 {
                continue;
            }
            match self.compacted(sp, s) {
                Ok(Some((c, from, to))) => {
                    rec.compactions.push((from, to));
                    self.book.replace(s, c, self.value);
                    self.stats.compactions_own += 1;
                }
                Ok(None) => {}
                Err(e) => self.refuse(|| format!("own compaction: {e}")),
            }
        }
        self.compacting_own = false;
        rec
    }

    /// What completed by `done`: compacted sizes read, top levels narrowed to the bottom levels
    /// they named, structures and tables nobody holds destroyed, released entries' keys cleared,
    /// empty chunks given back under VRAM pressure, the title's out-of-range inputs counted
    /// (instances naming no known structure: rule 32 in STRICT).
    fn collect(&mut self, g: &Gpu, done: u64) {
        let ready: Vec<(Sid, u32)> = self.hosts.iter().filter(|(s, h)| h.compacted.is_none() && h.query.is_some() && self.book.slot(**s).built <= done).map(|(s, h)| (*s, h.query.unwrap())).collect();
        for (s, q) in ready {
            let mut v = [0u64; 1];
            // SAFETY: a query of a submission that completed.
            let r = unsafe { g.dev.get_query_pool_results(self.queries, q, &mut v, vk::QueryResultFlags::TYPE_64) };
            self.free_queries.push(q);
            let h = self.hosts.get_mut(&s).unwrap();
            h.query = None;
            if r.is_ok() && v[0] > 0 {
                h.compacted = Some(v[0]);
            }
        }
        // Bottom levels unchanged long enough, with a compacted size worth it: due.
        let round = self.round;
        for (s, h) in &self.hosts {
            if !h.compact && h.compacted.is_some_and(|c| c * 10 < h.storage.2 * 9) && round == h.round + COMPACT_AFTER && !self.book.slot(*s).top && self.book.slot(*s).names > 0 {
                self.due.push(*s);
            }
        }
        for t in self.book.to_narrow(done) {
            let rows: Vec<u32> = match self.hosts.get(&t).and_then(|h| h.bits) {
                Some((ptr, words)) => {
                    // SAFETY: the bitmap's lease is not reused before this round's allocations
                    // (collect runs first) and the build that wrote it completed.
                    let w = unsafe { std::slice::from_raw_parts(ptr, words as usize) };
                    (0..words * 32).filter(|&r| w[(r / 32) as usize] >> (r % 32) & 1 != 0).collect()
                }
                None => Vec::new(),
            };
            self.book.narrow(t, &rows);
            if let Some(h) = self.hosts.get_mut(&t) {
                h.bits = None;
            }
            self.stats.narrowed += 1;
        }
        let free = &mut self.free_serial;
        self.serial_pending.retain(|&(v, q)| {
            let keep = v > done;
            if !keep {
                free.push(q);
            }
            keep
        });
        let released = self.book.collect(done);
        for s in released.structures {
            self.destroy(s);
        }
        // `XUMA_RT_AUDIT=1` (debug), and STRICT: the books' counts recomputed every round.
        if umem::loud::strict() || std::env::var("XUMA_RT_AUDIT").is_ok_and(|v| v == "1") {
            let mut bad = self.book.audit();
            // The books and the Vulkan side agree: a live slot has its structure, and back.
            for s in self.hosts.keys() {
                if !self.book.is_live(*s) {
                    bad.push(format!("structure {s} alive on the card, not in the books"));
                }
            }
            for s in self.book.live_ids() {
                if !self.hosts.contains_key(&s) {
                    bad.push(format!("structure {s} in the books, not on the card"));
                }
            }
            if !bad.is_empty() {
                umem::loud::fail("xuma-render RT: the books' counts disagree with what holds them", || format!("round {}: {}", self.round, bad.iter().take(6).cloned().collect::<Vec<_>>().join("; ")));
            }
        }
        // (Released snapshots hold no memory of their own: their table was a lease of a round.)
        for e in released.entries {
            // The entry's address is the empty top level's since its release was recorded and that
            // completed: the key goes, the entry is free for another address.
            // SAFETY: inside the keys' area (checked at `new`).
            unsafe { std::ptr::write_bytes(self.keys.add(e as usize * 8), 0, 8) };
            self.stats.entries_released += 1;
        }
        let pressure = umem::budget::for_device(g.dev.handle()).is_some_and(|a| a.room(umem::Kind::Vram) < 256 << 20);
        self.stats.bytes_given_back += self.heap.trim(g, pressure);
        self.stats.host_chunks = self.heap.host_chunks;
        self.stats.reclaimed_chunks = self.heap.reclaimed_chunks;
        self.stats.exact_chunks = self.heap.exact_chunks;
        // SAFETY: host-coherent counters the shader adds to; read as they are now.
        let c = unsafe { std::slice::from_raw_parts(self.counters.ptr.cast::<u32>(), 5) };
        for k in 0..4 {
            self.stats.inputs_altered[k] = u64::from(c[k]);
        }
        // SAFETY: as above (words 24..29 of the 32).
        let k = unsafe { std::slice::from_raw_parts(self.counters.ptr.cast::<u32>().add(24), 6) };
        for (i, &v) in k.iter().enumerate() {
            self.stats.census.instance_flags[i] = u64::from(v);
        }
        let unresolved = u64::from(c[4]);
        if unresolved > self.stats.instances_unresolved && umem::loud::strict() {
            umem::loud::fail("xuma-render RT: top-level instances name console structures with no host structure", || format!("{} more (total {unresolved})", unresolved - self.stats.instances_unresolved));
        }
        self.stats.instances_unresolved = unresolved;
    }

    /// The first unresolved instance keys, each with the nearest console address a bottom level
    /// has (below and above), for the report.
    pub fn unresolved_sample(&self) -> String {
        // SAFETY: host-coherent words the shader writes once each.
        let w = unsafe { std::slice::from_raw_parts(self.counters.ptr.cast::<u32>(), 24) };
        let n = (w[5] as usize).min(8);
        let mut bottoms: Vec<u64> = self.book.map.iter().filter(|(_, s)| !self.book.slot(**s).top).map(|(a, _)| *a).collect();
        bottoms.sort_unstable();
        (0..n)
            .map(|k| {
                let key = u64::from(w[8 + 2 * k]) | u64::from(w[9 + 2 * k]) << 32;
                let i = bottoms.partition_point(|&a| a < key);
                let below = i.checked_sub(1).map(|j| bottoms[j]);
                let above = bottoms.get(i).copied();
                let past = if self.refused_at.contains(&key) {
                    "its build refused"
                } else if self.forgotten_at.contains(&key) {
                    "forgotten"
                } else if self.built_at.contains(&key) {
                    "built, not named now"
                } else {
                    "never built"
                };
                // The console header there (a structure the title loaded already built holds one:
                // version word first; XDXR_VERSION_BLAS_2007 = 0x80000003, packed 0x80020006).
                let mut hdr = [0u8; 16];
                let past = if crate::selfread::read(key, &mut hdr) {
                    let w: Vec<u32> = hdr.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    format!("{past}, header {:08x} {:08x} {:08x} {:08x}", w[0], w[1], w[2], w[3])
                } else {
                    format!("{past}, unreadable")
                };
                format!("{key:#x} {past} (below {:?}, above {:?})", below.map(|b| format!("{b:#x} -{:#x}", key - b)), above.map(|a| format!("{a:#x} +{:#x}", a - key)))
            })
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Host structures alive (named, held or in flight).
    pub fn structures(&self) -> usize {
        self.hosts.len()
    }

    /// The size of the host structure a console address names (tests and probes).
    pub fn host_size(&self, dest: u64) -> Option<u64> {
        self.book.named(dest).and_then(|s| self.hosts.get(&s)).map(|h| h.storage.2)
    }

    /// A console address's host structure device address (tests and probes).
    pub fn host_address(&self, dest: u64) -> Option<u64> {
        self.book.named(dest).and_then(|s| self.hosts.get(&s)).map(|h| h.addr)
    }
}

/// Whether a compaction (ours: `own`) may be made (`XUMA_RT_COMPACT`, A/B).
fn compaction_allowed(own: bool) -> bool {
    static MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    match MODE.get_or_init(|| std::env::var("XUMA_RT_COMPACT").unwrap_or_default()).as_str() {
        "0" => false,
        "title" => !own,
        "own" => own,
        _ => true,
    }
}

impl RtRecord {
    /// Records the call, each step behind the barrier its readers need.
    ///
    /// # Safety
    /// `cb` is recording; every structure and buffer named lives until the work completes.
    pub unsafe fn record(&self, dev: &ash::Device, ctx: &RtCtx, cb: vk::CommandBuffer, crumbs: Option<(&crate::crumbs::Crumbs, u32)>) {
        use crate::crumbs::phase;
        // SAFETY: the caller's contract.
        let mark = |p: u8, end: bool| if let Some((c, base)) = crumbs { unsafe { c.mark(cb, base, p, end) } };
        type S = vk::PipelineStageFlags2;
        type A = vk::AccessFlags2;
        let barrier = |src: S, sa: A, dst: S, da: A| {
            let b = [vk::MemoryBarrier2::default().src_stage_mask(src).src_access_mask(sa).dst_stage_mask(dst).dst_access_mask(da)];
            // SAFETY: the caller's contract.
            unsafe { dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b)) };
        };
        // SAFETY: the caller's contract.
        unsafe {
            if let Some((jobs, count, total, counters)) = self.inputs {
                mark(phase::RT_INPUTS, false);
                barrier(S::ALL_COMMANDS, A::MEMORY_WRITE, S::COMPUTE_SHADER, A::SHADER_READ);
                let row = 64 * 65535u32;
                let mut pc = [0u8; 28];
                pc[..8].copy_from_slice(&jobs.to_le_bytes());
                pc[8..16].copy_from_slice(&counters.to_le_bytes());
                pc[16..20].copy_from_slice(&count.to_le_bytes());
                pc[20..24].copy_from_slice(&total.to_le_bytes());
                pc[24..28].copy_from_slice(&row.to_le_bytes());
                dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, ctx.inputs.0);
                dev.cmd_push_constants(cb, ctx.inputs.1, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                dev.cmd_dispatch(cb, total.div_ceil(64).clamp(1, 65535), total.div_ceil(row).max(1), 1);
                barrier(S::COMPUTE_SHADER, A::SHADER_WRITE, S::ACCELERATION_STRUCTURE_BUILD_KHR, A::SHADER_READ | A::ACCELERATION_STRUCTURE_READ_KHR);
                mark(phase::RT_INPUTS, true);
            }
            // An update in place writes a structure earlier work may still trace: those reads first.
            if self.builds.iter().any(|b| b.src != vk::AccelerationStructureKHR::null() && b.src == b.dst) {
                barrier(S::ALL_COMMANDS, A::NONE, S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR);
            }
            for top in [false, true] {
                let builds: Vec<&AsBuild> = self.builds.iter().filter(|b| b.top == top).collect();
                if builds.is_empty() {
                    continue;
                }
                let geoms: Vec<Vec<vk::AccelerationStructureGeometryKHR<'static>>> = builds.iter().map(|b| b.geoms.iter().map(Geom::vk).collect()).collect();
                let infos: Vec<vk::AccelerationStructureBuildGeometryInfoKHR<'_>> = builds
                    .iter()
                    .zip(&geoms)
                    .map(|(b, g)| {
                        vk::AccelerationStructureBuildGeometryInfoKHR::default()
                            .ty(if top { vk::AccelerationStructureTypeKHR::TOP_LEVEL } else { vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL })
                            .flags(b.flags)
                            .mode(if b.src == vk::AccelerationStructureKHR::null() { vk::BuildAccelerationStructureModeKHR::BUILD } else { vk::BuildAccelerationStructureModeKHR::UPDATE })
                            .src_acceleration_structure(b.src)
                            .dst_acceleration_structure(b.dst)
                            .geometries(g)
                            .scratch_data(vk::DeviceOrHostAddressKHR { device_address: b.scratch })
                    })
                    .collect();
                let ranges: Vec<Vec<vk::AccelerationStructureBuildRangeInfoKHR>> = builds.iter().map(|b| b.counts.iter().map(|&n| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n)).collect()).collect();
                let range_refs: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> = ranges.iter().map(Vec::as_slice).collect();
                let p = if top { phase::RT_TOP } else { phase::RT_BOTTOM };
                mark(p, false);
                ctx.accel.cmd_build_acceleration_structures(cb, &infos, &range_refs);
                barrier(S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_WRITE_KHR, S::ACCELERATION_STRUCTURE_BUILD_KHR | S::ALL_COMMANDS, A::ACCELERATION_STRUCTURE_READ_KHR | A::SHADER_READ);
                // Compacted sizes of the bottom levels just built.
                for b in builds.iter().filter(|b| b.query.is_some()) {
                    let q = b.query.unwrap();
                    dev.cmd_reset_query_pool(cb, ctx.queries, q, 1);
                    ctx.accel.cmd_write_acceleration_structures_properties(cb, &[b.dst], vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, ctx.queries, q);
                }
                for b in builds.iter().filter(|b| b.serial.is_some()) {
                    let q = b.serial.unwrap();
                    dev.cmd_reset_query_pool(cb, ctx.serial_queries, q, 1);
                    ctx.accel.cmd_write_acceleration_structures_properties(cb, &[b.dst], vk::QueryType::ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR, ctx.serial_queries, q);
                }
                mark(p, true);
            }
            // Postbuild answers from the size queries just written, into the title's addresses: the
            // copy waits for the query results; the title reads them on the GPU or after its fence.
            if self.queried.iter().any(|q| q.at.is_some()) {
                barrier(S::ACCELERATION_STRUCTURE_BUILD_KHR, A::NONE, S::COPY, A::TRANSFER_WRITE);
                for q in &self.queried {
                    if let Some((buf, off)) = q.at {
                        let pool = if q.serial { ctx.serial_queries } else { ctx.queries };
                        dev.cmd_copy_query_pool_results(cb, pool, q.query, 1, buf, off, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);
                    }
                }
                barrier(S::COPY, A::TRANSFER_WRITE, S::PRE_RASTERIZATION_SHADERS | S::FRAGMENT_SHADER | S::COMPUTE_SHADER | S::COPY | S::HOST, A::SHADER_READ | A::TRANSFER_READ | A::HOST_READ);
            }
            if !self.compactions.is_empty() {
                mark(phase::RT_COMPACT, false);
                // Copies of structures run in the build stage (core Vulkan: the copy stage is
                // VK_KHR_ray_tracing_maintenance1's, not enabled; a barrier naming it synchronised
                // nothing and two compactions raced the builds that read them: xr10-xr12's device
                // losses, found by the validation layer in xr15).
                let full = std::env::var("XUMA_RT_COPY_FULL_BARRIER").is_ok_and(|v| v == "1");
                if full {
                    barrier(S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE, S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
                } else {
                    barrier(S::ACCELERATION_STRUCTURE_BUILD_KHR | S::ALL_COMMANDS, A::ACCELERATION_STRUCTURE_WRITE_KHR | A::MEMORY_WRITE, S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_READ_KHR | A::ACCELERATION_STRUCTURE_WRITE_KHR);
                }
                for &(src, dst) in &self.compactions {
                    ctx.accel.cmd_copy_acceleration_structure(cb, &vk::CopyAccelerationStructureInfoKHR::default().src(src).dst(dst).mode(vk::CopyAccelerationStructureModeKHR::COMPACT));
                    if full {
                        barrier(S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE, S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE);
                    }
                }
                barrier(S::ACCELERATION_STRUCTURE_BUILD_KHR, A::ACCELERATION_STRUCTURE_WRITE_KHR, S::ACCELERATION_STRUCTURE_BUILD_KHR | S::ALL_COMMANDS, A::ACCELERATION_STRUCTURE_READ_KHR | A::SHADER_READ);
                mark(phase::RT_COMPACT, true);
            }
            if !self.table.is_empty() {
                barrier(S::ALL_COMMANDS, A::MEMORY_READ, S::COPY, A::TRANSFER_WRITE);
                for &(e, addr) in &self.table {
                    dev.cmd_update_buffer(cb, ctx.table, u64::from(e) * 8, &addr.to_le_bytes());
                }
                barrier(S::COPY, A::TRANSFER_WRITE, S::ALL_COMMANDS, A::SHADER_READ | A::MEMORY_READ);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FreeList, Geom, shape};
    use ash::vk;

    /// Random allocations and frees: no two live ranges overlap, every free of a live range is
    /// taken, a double free is refused, and the list is empty once all is given back.
    #[test]
    fn the_free_list_never_hands_out_a_byte_twice() {
        let size = 1u64 << 20;
        let mut f = FreeList::new(size);
        let mut live: Vec<(u64, u64)> = Vec::new();
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for step in 0..200_000 {
            if live.is_empty() || rnd() % 3 != 0 {
                let n = (rnd() % 64 + 1) * 256;
                if let Some(at) = f.alloc(n) {
                    assert!(at + n <= size);
                    assert!(live.iter().all(|&(a, m)| at + n <= a || a + m <= at), "step {step}: {at:#x}+{n:#x} overlaps a live range");
                    live.push((at, n));
                }
            } else {
                let i = (rnd() as usize) % live.len();
                let (at, n) = live.swap_remove(i);
                assert!(f.free(at, n), "step {step}: a live range refused");
                assert!(!f.free(at, n), "step {step}: a double free taken");
            }
        }
        for (at, n) in live.drain(..) {
            assert!(f.free(at, n));
        }
        assert!(f.is_empty());
    }

    /// The same with alignments (an image's memory): each range starts at a multiple of its
    /// alignment, takes its size only (what is given back is what was asked), and a request the
    /// free bytes hold at that alignment is never refused.
    #[test]
    fn aligned_ranges_take_their_size_only() {
        let size = 1u64 << 22;
        let mut f = FreeList::new(size);
        let mut live: Vec<(u64, u64)> = Vec::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut used, mut refused) = (0u64, 0u64);
        for step in 0..200_000 {
            if live.is_empty() || rnd() % 3 != 0 {
                let align = [256u64, 4096, 65536][(rnd() % 3) as usize];
                let n = (rnd() % 300 + 1) * 256;
                // Whether some free range holds it at that alignment (the model: every gap).
                let mut sorted = live.clone();
                sorted.sort_unstable();
                let mut gaps = Vec::new();
                let mut at = 0;
                for &(a, m) in &sorted {
                    gaps.push((at, a));
                    at = a + m;
                }
                gaps.push((at, size));
                let room = gaps.iter().any(|&(from, to)| from.next_multiple_of(align) + n <= to);
                match f.alloc_aligned(n, align) {
                    Some(at) => {
                        assert!(room, "step {step}: handed out with no room");
                        assert!(at % align == 0 && at + n <= size, "step {step}: {at:#x} for alignment {align:#x}");
                        assert!(live.iter().all(|&(a, m)| at + n <= a || a + m <= at), "step {step}: {at:#x}+{n:#x} overlaps a live range");
                        live.push((at, n));
                        used += n;
                    }
                    None => {
                        assert!(!room, "step {step}: {n:#x} at alignment {align:#x} refused though a free range holds it");
                        refused += 1;
                    }
                }
            } else {
                let i = (rnd() as usize) % live.len();
                let (at, n) = live.swap_remove(i);
                assert!(f.free(at, n), "step {step}: a live range refused");
                used -= n;
            }
            assert!(used <= size);
        }
        assert!(refused > 0, "the list was never full");
        for (at, n) in live.drain(..) {
            assert!(f.free(at, n));
        }
        assert!(f.is_empty());
    }

    /// An update repeats its source's shape: new data addresses keep it, any change Vulkan's
    /// update rules forbid (flags, a highest vertex, a primitive count, an index or a transform
    /// appearing, a box stride, a geometry more) gives another.
    #[test]
    fn an_update_shape_ignores_addresses_and_sees_every_rule() {
        type F = vk::BuildAccelerationStructureFlagsKHR;
        let f = F::ALLOW_UPDATE | F::ALLOW_DATA_ACCESS;
        let tri = |vertices: u64, max_vertex: u32, indices: u64, transform: u64| Geom::Triangles { flags: 1, vertices, max_vertex, indices, transform };
        let base = shape(f, &[tri(0x1000, 99, 0x2000, 0), Geom::Aabbs { flags: 0, data: 0x3000, stride: 24 }], &[30, 4]);
        assert_eq!(base, shape(f, &[tri(0x9000, 99, 0xa000, 0), Geom::Aabbs { flags: 0, data: 0xb000, stride: 24 }], &[30, 4]), "new data, same shape");
        for other in [
            shape(f | F::PREFER_FAST_TRACE, &[tri(0x1000, 99, 0x2000, 0), Geom::Aabbs { flags: 0, data: 0x3000, stride: 24 }], &[30, 4]),
            shape(f, &[tri(0x1000, 98, 0x2000, 0), Geom::Aabbs { flags: 0, data: 0x3000, stride: 24 }], &[30, 4]),
            shape(f, &[tri(0x1000, 99, 0x2000, 0), Geom::Aabbs { flags: 0, data: 0x3000, stride: 24 }], &[31, 4]),
            shape(f, &[tri(0x1000, 99, 0, 0), Geom::Aabbs { flags: 0, data: 0x3000, stride: 24 }], &[30, 4]),
            shape(f, &[tri(0x1000, 99, 0x2000, 0x4000), Geom::Aabbs { flags: 0, data: 0x3000, stride: 24 }], &[30, 4]),
            shape(f, &[tri(0x1000, 99, 0x2000, 0), Geom::Aabbs { flags: 0, data: 0x3000, stride: 32 }], &[30, 4]),
            shape(f, &[tri(0x1000, 99, 0x2000, 0), Geom::Aabbs { flags: 2, data: 0x3000, stride: 24 }], &[30, 4]),
            shape(f, &[tri(0x1000, 99, 0x2000, 0)], &[30]),
        ] {
            assert_ne!(base, other);
        }
    }

    /// An update's source lives until the submission that reads it completed, though no address
    /// names it any more (the update's destination took its address).
    #[test]
    fn an_update_source_lives_until_its_reader_completed() {
        let mut b = crate::rt_book::Book::new(4096);
        let src = b.create(false, 1);
        b.name(0x1000, src, 1);
        let dst = b.create(false, 5);
        b.used(src, 5);
        b.name(0x1000, dst, 5);
        assert!(b.collect(4).structures.is_empty(), "submission 5 reads the source");
        assert_eq!(b.collect(5).structures, vec![src]);
    }

    /// The placement order: the card, the card after a reclaim that made room, the PC's memory,
    /// refused; the reclaimer is asked only when the card refused, the PC only when it did not help.
    #[test]
    fn an_rt_chunk_goes_to_the_card_then_reclaims_then_the_pc() {
        use super::{Placed, place_chunk};
        use std::cell::Cell;
        let (cards, rooms, pcs) = (Cell::new(0), Cell::new(0), Cell::new(0));
        // (card answers in order, reclaim helps, pc has room) -> placed
        for (answers, helps, pc_ok, want) in [
            (vec![true], false, true, Some(Placed::Card)),
            (vec![false, true], true, true, Some(Placed::CardReclaimed)),
            (vec![false], false, true, Some(Placed::Pc)),
            (vec![false, false], true, true, Some(Placed::Pc)),
            (vec![false], false, false, None),
        ] {
            cards.set(0);
            rooms.set(0);
            pcs.set(0);
            let got = place_chunk(
                || {
                    let k = cards.get();
                    cards.set(k + 1);
                    answers[k].then_some(1u8)
                },
                || {
                    rooms.set(rooms.get() + 1);
                    helps
                },
                || {
                    pcs.set(pcs.get() + 1);
                    pc_ok.then_some(2u8)
                },
            );
            assert_eq!(got.map(|g| g.1), want, "{answers:?} {helps} {pc_ok}");
            assert_eq!(cards.get(), answers.len(), "the card asked again only after a reclaim that helped");
            assert_eq!(rooms.get(), usize::from(!answers[0]));
            assert_eq!(pcs.get(), usize::from(want.is_none() || want == Some(Placed::Pc)));
        }
    }

    /// Under pressure: a whole chunk first, then only the request; the request alone is tried
    /// only when no place held the chunk, and a request of a chunk or more is tried once.
    #[test]
    fn an_rt_allocation_tries_a_chunk_then_its_own_size() {
        use super::{Placed, chunk_sizes, place_sized};
        assert_eq!(chunk_sizes(1 << 20, 64 << 20).collect::<Vec<_>>(), vec![64 << 20, 1 << 20]);
        assert_eq!(chunk_sizes(64 << 20, 64 << 20).collect::<Vec<_>>(), vec![64 << 20]);
        assert_eq!(chunk_sizes(80 << 20, 64 << 20).collect::<Vec<_>>(), vec![80 << 20]);
        // xr98: the 64 MiB chunk refused everywhere, a 1 MiB structure placed on its own.
        let mut asked = Vec::new();
        let got = place_sized(1 << 20, 64 << 20, |n| {
            asked.push(n);
            (n <= 4 << 20).then_some((n, Placed::CardReclaimed))
        });
        assert_eq!(got, Some((1 << 20, Placed::CardReclaimed, 1 << 20)));
        assert_eq!(asked, vec![64 << 20, 1 << 20]);
        // A chunk that fits is taken whole, the request alone never asked.
        let mut asked = Vec::new();
        assert_eq!(place_sized(1 << 20, 64 << 20, |n| { asked.push(n); Some((n, Placed::Card)) }).map(|g| g.2), Some(64 << 20));
        assert_eq!(asked, vec![64 << 20]);
        // Nothing anywhere: refused after both.
        assert_eq!(place_sized(1 << 20, 64 << 20, |_| None::<(u64, Placed)>), None);
    }

    /// The census counts the title's geometries as described: OPAQUE or not (triangles only),
    /// transformed, AABBs; a null slot is not a geometry.
    #[test]
    fn the_census_counts_geometries_as_the_title_described_them() {
        use super::Census;
        use frame::hwrt::{Geometry, NULL_GEOMETRY};
        let g = |kind, flags, transform| Geometry { kind, flags, data: [transform, 0, 0, 0, 0, 0] };
        let mut c = Census::default();
        c.bottom(&[g(0, 1, 0), g(0, 0, 0x100), g(0, 2, 0), g(1, 1, 0), g(NULL_GEOMETRY, 0, 0)]);
        assert_eq!((c.triangles_opaque, c.triangles_non_opaque, c.triangles_transformed, c.aabbs), (1, 2, 1, 1));
    }

    /// The postbuild answers of a built structure: a compactable bottom level's compacted size from
    /// its query; current size, and the compacted size of a structure built without compaction,
    /// its own size; serialization from one query slot with its bottom-level pointers; other kinds
    /// counted, not answered.
    #[test]
    fn postbuild_answers_come_from_the_built_structure() {
        use super::{RtRecord, answers};
        let b = frame::hwrt::Build { postbuild: vec![(0x100, 0), (0x108, 3), (0x110, 2), (0x120, 0x10)], ..Default::default() };
        let mut rec = RtRecord::default();
        let mut slots = vec![9u32];
        let (unknown, slot) = answers(&b, 4096, Some(5), || slots.pop(), 3, &mut rec);
        assert_eq!((unknown, slot), (1, Some(9)));
        assert_eq!(rec.queried.iter().map(|q| (q.address, q.serial, q.query)).collect::<Vec<_>>(), vec![(0x100, false, 5), (0x110, true, 9)]);
        assert_eq!(rec.postbuild, vec![(0x108, 4096), (0x118, 3)]);
        // Built without compaction: the compacted size is its size.
        let mut rec = RtRecord::default();
        answers(&frame::hwrt::Build { postbuild: vec![(0x100, 0)], ..Default::default() }, 2048, None, || None, 0, &mut rec);
        assert!(rec.queried.is_empty());
        assert_eq!(rec.postbuild, vec![(0x100, 2048)]);
    }
}
