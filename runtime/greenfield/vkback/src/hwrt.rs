//! Pass E, hardware ray tracing (`BOXON_HW_RT=1`, off by default): the title's ray-tracing
//! structures as `VK_KHR_acceleration_structure` structures.
//!
//! boxon-hle serves the title's `XboxBvhBuilder.dll` (`vk_hle/xboxbvh.rs`); each build,
//! rehydration and copy arrives here in the title's list order as `Call::HwRtBuild` /
//! `Call::HwRtCopy` (boxon-gpu-vk `hwrt.rs` records, `frame::hwrt` parses). Each console
//! structure, by its destination address, gets a host structure: its identity is the console
//! address, the host structure is derived data (counted in [`HwRt::line`]). The traversal loops
//! the translator lifted to `RayQuery` read the host top level through a root address
//! ([`VulkanBackend::hwrt_tlas_address`]).
//!
//! What a build is given is made on the card from title memory read through the title window
//! (`shaders/hwrt_prep.comp`), at every build: indices clamped (a triangle naming a vertex past
//! the count becomes 0,0,0), positions to float3 with far or non-finite ones NaN (an inactive
//! triangle), the title's meshlet indices and quantised positions decoded, a transform copied
//! aligned, the top level's instances given the host bottom levels' addresses from a sorted
//! table (an address with no host structure: an inactive instance). A geometry that cannot be
//! given keeps its place as an empty one, so `GeometryIndex` stays the title's (#3706).
//! These are leases, reused once the timeline passed the submission that used them; nothing of
//! title memory has a second home.
//!
//! Refits (`PERFORM_UPDATE`) only with `BOXON_HW_RT_REFIT=1`, as the reference (skinned
//! characters kept an older pose with refits); otherwise an update is built whole. A copy
//! (compaction, clone) gives the destination the same host structure (no GPU copy); a later
//! build of either makes it a structure of its own. A top level keeps the bottom levels it may
//! name until it is built again.
//!
//! Ported from the Victory D3D12 tree (`victory-gpu` `hwrt.rs`), after
//! SandBar-developer/VIctory-SandBar, Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0, 5f55bca8;
//! original by dakisback2/VIctory-Nvidia-Linux ecc49d5b, 72f8316a (GPL-3.0).

use crate::VulkanBackend;
use crate::bufheap::{BufHeap, Sub};
use crate::dev::Dev;
use crate::fx::HashMap;
use ash::vk;
use frame::hwrt::{Build, Geometry, NULL_GEOMETRY};
use std::sync::Arc;

/// `BOXON_HW_RT=1` (umem enables the device extensions with the same switch).
pub fn requested() -> bool {
    umem::hw_rt_requested()
}

/// `BOXON_HW_RT_REFIT=1`: dynamic bottom levels refitted when the title asks (off: built whole).
fn refit_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BOXON_HW_RT_REFIT").is_ok_and(|v| v == "1"))
}

/// Console index formats (DXGI numbers).
const IFMT_R16_UINT: u32 = 57;
const IFMT_R32_UINT: u32 = 42;
const IFMT_R32_TYPELESS: u32 = 39;
/// The title's meshlet-compressed indices (`DXGI_FORMAT_R16_TYPELESS`).
const IFMT_MESHLET: u32 = 53;
/// The title's quantised 24-24-16 positions (`DXGI_FORMAT_R32G32_FLOAT`, 8 bytes a vertex).
const VFMT_QUANT24: u32 = 16;

/// How positions of a console vertex format are read (`hwrt_prep.comp` mode 3: the encoding in
/// the low byte, the components above), `None` for a format the console builder does not take.
pub(crate) fn vertex_kind(fmt: u32) -> Option<u32> {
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

/// `hwrt_prep.comp` modes.
mod mode {
    pub const IB16: u32 = 0;
    pub const IB32: u32 = 1;
    pub const MESHLET: u32 = 2;
    pub const POSITIONS: u32 = 3;
    pub const QUANT24: u32 = 4;
    pub const TRANSFORM: u32 = 5;
    pub const INSTANCES: u32 = 6;
}

/// One host acceleration structure.
pub(crate) struct HostAs {
    accel: vk::AccelerationStructureKHR,
    buf: Sub,
    /// Its device address (what a top level's instance or a ray query names).
    addr: u64,
    top: bool,
    /// Built with `ALLOW_UPDATE`.
    updatable: bool,
    /// Builds into this structure so far (a rebuild in place makes a pending compacted-size query
    /// stale: `Compact::built`).
    built: u64,
    /// Primitives per geometry (what a refit must keep).
    prims: Vec<u32>,
    /// A top level: the bottom levels it names. At the build, every bottom level of the instance
    /// table (what the GPU resolves is not known yet); once the build completed, only those its
    /// instances resolved to (`HwRt::narrow_keeps`). Kept until it is built again or destroyed.
    keeps: std::sync::Mutex<Vec<Arc<HostAs>>>,
}

/// Bytes of the prep push block.
const PREP_BYTES: u32 = 48;

/// One prep dispatch: the push block of `hwrt_prep.comp`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Prep {
    pub src: u64,
    pub dst: u64,
    pub aux: u64,
    pub count: u32,
    pub limit: u32,
    pub mode: u32,
    pub fmt: u32,
    /// Mode 6: a bitmap (one bit per table entry) where each instance marks the entry it resolved to.
    pub used: u64,
}

impl Prep {
    pub(crate) fn bytes(&self) -> [u8; PREP_BYTES as usize] {
        let mut b = [0u8; PREP_BYTES as usize];
        b[0..8].copy_from_slice(&self.src.to_le_bytes());
        b[8..16].copy_from_slice(&self.dst.to_le_bytes());
        b[16..24].copy_from_slice(&self.aux.to_le_bytes());
        b[24..28].copy_from_slice(&self.count.to_le_bytes());
        b[28..32].copy_from_slice(&self.limit.to_le_bytes());
        b[32..36].copy_from_slice(&self.mode.to_le_bytes());
        b[36..40].copy_from_slice(&self.fmt.to_le_bytes());
        b[40..48].copy_from_slice(&self.used.to_le_bytes());
        b
    }
}

/// Counters since the start: builds (bottom, top), refits, copies, rehydrations, geometries
/// given empty (format not taken, null slot, misaligned), copies whose source had no host
/// structure, postbuild answers, top levels bound, top levels missing at a bind.
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct Stats {
    pub blas: u64,
    pub tlas: u64,
    pub refits: u64,
    pub copies: u64,
    pub rehydrated: u64,
    pub empty_geometries: u64,
    pub copy_missing: u64,
    pub postbuild: u64,
    pub bound: u64,
    pub bound_missing: u64,
    /// Structures dropped because the title pages of their console structure changed (`forget`).
    pub forgotten: u64,
    /// (A2) Suspended bottom levels whose pages came back at their address.
    pub restored: u64,
    /// (P2-H) Bottom levels whose console bytes a raw memory copy took to another address (the host
    /// structure follows), and suspended ones restored from the structure their new pages hold.
    pub relocated: u64,
    pub restored_by_pages: u64,
    /// (RT audit F1) Bottom levels whose registered footprint is their console size, read from
    /// their header, below the size estimate (`told`).
    pub footprint_exact: u64,
    /// Bottom levels copied compacted, and the bytes that saved (`hwrt_compact_due`).
    pub compacted: u64,
    pub compacted_saved: u64,
    /// Compaction funnel: queried, then dropped because the structure changed or went, the
    /// query failed or answered 0, or the saving was too small (diagnostics of the policy).
    pub compact_queried: u64,
    pub compact_changed: u64,
    pub compact_query_failed: u64,
    pub compact_small_saving: u64,
    /// Top levels whose kept bottom levels were cut to those their instances name, and the entries
    /// cut (`narrow_keeps`).
    pub keeps_narrowed: u64,
    pub keeps_dropped: u64,
    /// C9.7: instances that named an address with no host bottom level (rule-32 errors).
    pub unresolved_instances: u64,
}

/// The smallest lease handed out.
const LEASE_MIN: u64 = 64 << 10;

/// Compacted-size queries kept in flight at most (a ring).
const COMPACT_QUERIES: u32 = 8192;
/// Frames a bottom level must keep unchanged before it is compacted: one rebuilt every frame (the
/// title's dynamic geometry) is not worth a copy.
const COMPACT_AFTER_FRAMES: u64 = 30;
/// Compacted only when it saves at least this share of the structure.
const COMPACT_MIN_SAVING: f64 = 0.15;

/// A bottom level whose compacted size is being read (`VulkanBackend::hwrt_compact_due`).
struct Compact {
    key: u64,
    a: std::sync::Weak<HostAs>,
    /// The structure's `built` when queried.
    built: u64,
    query: u32,
    serial: u64,
    frame: u64,
}

/// The manager (one per renderer, made at the first call: `VulkanBackend::hwrt_mut`).
pub(crate) struct HwRt {
    accel: ash::khr::acceleration_structure::Device,
    prep: (vk::Pipeline, vk::PipelineLayout),
    /// Console destination address -> host structure.
    map: HashMap<u64, Arc<HostAs>>,
    /// Bumped at every change of a bottom level in `map` (the instance table's key).
    version: u64,
    /// The sorted instance table of `version`: (version, buffer, entries, the structures in it).
    table: Option<(u64, Sub, u32, Vec<Arc<HostAs>>)>,
    /// Leases in use until a serial, and free ones (device local, host visible).
    leases: Vec<(u64, Sub, bool)>,
    /// Lease heaps: device local, host visible (`bufheap.rs`: one allocation per block).
    heaps: [BufHeap; 2],
    /// Acceleration-structure storage heap.
    store: BufHeap,
    /// Structures let go, destroyed once the timeline passed the serial and nothing holds them.
    /// Keyed by the structure (`Arc::as_ptr`): one structure is buried once, at the latest serial
    /// that may use it (vk161: 1,351 structures, 1.25 GiB, were listed twice, e.g. let go at a
    /// copy's destination and again at its source, so their count never fell to one).
    graves: HashMap<usize, (u64, Arc<HostAs>)>,
    /// An empty top level: what a ray query reads where the title's is not built (every ray misses).
    empty: Option<Arc<HostAs>>,
    /// The top-level table (vkshader shader.rs `TLAS_KEYS`): console top-level address -> entry,
    /// entries taken (entry 0 is the empty top level's), and the tops built or copied since the
    /// last publication, with whether entry 0 holds the empty one yet.
    tlas_entries: HashMap<u64, u32>,
    tlas_taken: Vec<bool>,
    pending_tops: Vec<(u64, u64)>,
    entry0: bool,
    /// Compaction (pass D/E memory): bottom levels built with `ALLOW_COMPACTION` since the last
    /// build call (console key, structure), their compacted-size queries in flight (`Compact`),
    /// and the query pool (a ring of `COMPACT_QUERIES`).
    fresh: Vec<(u64, std::sync::Weak<HostAs>)>,
    compacts: std::collections::VecDeque<Compact>,
    qpool: vk::QueryPool,
    qnext: u32,
    scratch_align: u64,
    /// Stage M4 (derived.rs): each console structure's registration over its title memory, with
    /// its span; and the inputs of builds not yet completed, by the serial of their submission.
    dests: HashMap<u64, (umem::derived::DerivedId, u64)>,
    inputs: Vec<(u64, umem::derived::DerivedId)>,
    /// Top-level builds whose instance bitmap is read once they completed (`narrow_keeps`).
    named: Vec<Named>,
    pub(crate) stats: Stats,
    /// C9.7 diagnostics: instance addresses that resolved to no host bottom level (first 64),
    /// and what became of each address: bottom levels built there, and forgotten there (its
    /// pages showed something else: A2 of the GPU audit).
    pub(crate) unresolved_keys: Vec<u64>,
    pub(crate) built_at: HashMap<u64, u32>,
    /// (Diagnostic, RT audit's first step: no behaviour depends on it) how the last bottom level at
    /// each destination was made (1 built, 2 rehydrated, 3 copied) and the footprint it was
    /// registered over (`told`).
    pub(crate) made_how: HashMap<u64, (u8, u64)>,
    pub(crate) forgotten_at: HashMap<u64, u32>,
    /// C9.7 (audit A2: a structure's identity is its pages): the physical pages each bottom level's
    /// console structure was built in, page by page (None: nothing shown there).
    pub(crate) built_pages: HashMap<u64, (u64, Vec<Option<umem::ledger::Backing>>)>,
    /// Bottom levels whose pages changed, out of the instance table but alive: restored when their
    /// address shows the pages they were built in again, buried when it shows other pages.
    pub(crate) suspended: HashMap<u64, (Arc<HostAs>, u64)>,
}

/// A top-level build in flight: once the timeline passes `serial`, its `keeps` (the instance table
/// at the build) shrink to the entries its instances marked in `used`, if the structure was not
/// built again since (`built`).
struct Named {
    serial: u64,
    top: std::sync::Weak<HostAs>,
    built: u64,
    used: Sub,
}

impl HwRt {
    /// The manager on `d`, `None` when the device has no acceleration structures (the caller
    /// says so, loudly, once).
    pub(crate) fn new(d: &Dev, accel: ash::khr::acceleration_structure::Device) -> Result<HwRt, String> {
        let mut asp = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut asp);
        unsafe { d.instance.get_physical_device_properties2(d.phys, &mut p2) };
        let scratch_align = u64::from(asp.min_acceleration_structure_scratch_offset_alignment).max(256);
        let prep = unsafe {
            let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/hwrt_prep.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let m = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let pr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(PREP_BYTES)];
            let pl = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pr), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main")).layout(pl);
            let p = d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            d.dev.destroy_shader_module(m, None);
            (p, pl)
        };
        let lease_use = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR | vk::BufferUsageFlags::TRANSFER_DST;
        // (The device heap's blocks come from arena pieces: at most a quarter of an arena block,
        // closure E2.)
        let heaps = [BufHeap::new(umem::budget::Account::RtScratch, lease_use, false, rt_block()), BufHeap::new(umem::budget::Account::RtScratch, lease_use, true, 64 << 20)];
        // Blocks of an arena piece's size at most (closure E2: the renderer gives them from the arena).
        let store = BufHeap::new(umem::budget::Account::RtStructure, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, false, rt_block());
        let mut tlas_taken = vec![false; boxon_vkshader::emit::TLAS_TABLE_ENTRIES as usize];
        tlas_taken[0] = true;
        let qpool = unsafe { d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR).query_count(COMPACT_QUERIES), None) }.map_err(|e| format!("compacted-size query pool: {e}"))?;
        Ok(HwRt { accel, prep, map: HashMap::default(), version: 0, table: None, leases: vec![], heaps, store, graves: HashMap::default(), empty: None, tlas_entries: HashMap::default(), tlas_taken, pending_tops: vec![], entry0: false, fresh: vec![], compacts: std::collections::VecDeque::new(), qpool, qnext: 0, scratch_align, dests: HashMap::default(), inputs: vec![], named: vec![], stats: Stats::default(), unresolved_keys: vec![], built_at: HashMap::default(), made_how: HashMap::default(), forgotten_at: HashMap::default(), built_pages: HashMap::default(), suspended: HashMap::default() })
    }

    /// A lease of at least `size` bytes (device local, or host visible and mapped), given back
    /// with [`Self::release`]: a range of the lease heaps (`bufheap.rs`), not an allocation.
    fn lease(&mut self, d: &Dev, size: u64, host: bool) -> Result<Sub, String> {
        self.heaps[usize::from(host)].alloc(d, size.max(256), 256)
    }

    /// `b` is in use until the timeline passes `serial`.
    fn release(&mut self, b: Sub, host: bool, serial: u64) {
        self.leases.push((serial, b, host));
    }

    /// The timeline passed `done`: leases and structures let go before it are free.
    /// Returns the arena pieces of the blocks emptied (closure E2: the renderer gives them back).
    pub(crate) fn retire(&mut self, d: &Dev, done: u64) -> Vec<(vk::Buffer, crate::arena::Piece)> {
        self.narrow_keeps(done);
        let mut keep = vec![];
        for (s, b, h) in std::mem::take(&mut self.leases) {
            if s <= done {
                self.heaps[usize::from(h)].free(b);
            } else {
                keep.push((s, b, h));
            }
        }
        self.leases = keep;
        let mut keep = HashMap::default();
        for (k, (s, a)) in std::mem::take(&mut self.graves) {
            if s <= done && Arc::strong_count(&a) == 1 {
                if let Ok(a) = Arc::try_unwrap(a) {
                    self.destroy(a);
                }
            } else {
                keep.insert(k, (s, a));
            }
        }
        self.graves = keep;
        // Empty blocks beyond one per heap go back to the driver (or to the arena).
        let mut pieces = vec![];
        for h in &mut self.heaps {
            pieces.extend(h.trim(d, 1));
        }
        pieces.extend(self.store.trim(d, 1));
        pieces
    }

    /// Top-level builds the timeline passed: each keeps only the bottom levels its instances
    /// resolved to (vk159: tops not built again held every bottom level of their old instance table,
    /// 1.4 GB of structures the title had let go). An entry no instance names is dropped; a bottom
    /// level still in the map or another table stays alive through them.
    fn narrow_keeps(&mut self, done: u64) {
        let mut later = vec![];
        for n in std::mem::take(&mut self.named) {
            if n.serial > done {
                later.push(n);
                continue;
            }
            if let Some(top) = n.top.upgrade().filter(|t| t.built == n.built) {
                let mut keeps = top.keeps.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                let before = keeps.len();
                // SAFETY: host visible and mapped; the build that wrote it completed (`done`).
                let base = before.div_ceil(32).max(1);
                let words = unsafe { std::slice::from_raw_parts(n.used.ptr as *const u32, base + 17) };
                self.stats.unresolved_instances += u64::from(words[base]);
                for k in 0..(words[base].min(8) as usize) {
                    let key = u64::from(words[base + 1 + k * 2]) | (u64::from(words[base + 2 + k * 2]) << 32);
                    if self.unresolved_keys.len() < 64 && !self.unresolved_keys.contains(&key) {
                        self.unresolved_keys.push(key);
                    }
                }
                let mut i = 0usize;
                keeps.retain(|_| {
                    let named = words[i / 32] >> (i % 32) & 1 != 0;
                    i += 1;
                    named
                });
                self.stats.keeps_narrowed += 1;
                self.stats.keeps_dropped += (before - keeps.len()) as u64;
            }
            self.leases.push((0, n.used, true));
        }
        self.named = later;
    }

    /// `a` is let go: destroyed once the timeline passed `serial` and nothing else names it. A
    /// structure already buried keeps one entry, at the later serial.
    fn bury(&mut self, serial: u64, a: Arc<HostAs>) {
        let e = self.graves.entry(Arc::as_ptr(&a) as usize).or_insert((serial, a));
        e.0 = e.0.max(serial);
    }

    fn destroy(&mut self, a: HostAs) {
        unsafe { self.accel.destroy_acceleration_structure(a.accel, None) };
        self.store.free(a.buf);
        // Its bottom levels go with the last top level holding them (graves, in turn).
        drop(a.keeps.into_inner());
    }

    /// A host structure of `size` bytes and type `top`, in the structure heap.
    fn create(&mut self, d: &Dev, size: u64, top: bool) -> Result<HostAs, String> {
        let size = size.next_multiple_of(256);
        let buf = self.store.alloc(d, size, 256)?;
        let ty = if top { vk::AccelerationStructureTypeKHR::TOP_LEVEL } else { vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL };
        let ci = vk::AccelerationStructureCreateInfoKHR::default().buffer(buf.buf).offset(buf.offset).size(size).ty(ty);
        let accel = match unsafe { self.accel.create_acceleration_structure(&ci, None) } {
            Ok(a) => a,
            Err(e) => {
                self.store.free(buf);
                return Err(format!("vkCreateAccelerationStructureKHR {size} B: {e}"));
            }
        };
        let addr = unsafe { self.accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(accel)) };
        Ok(HostAs { accel, buf, addr, top, updatable: false, built: 0, prims: vec![], keeps: std::sync::Mutex::new(vec![]) })
    }

    /// The title pages under the console structure at `dest` changed (its registration was
    /// invalidated, derived.rs): its host structure no longer exists for the title; it leaves the
    /// map (destroyed once retired and unreferenced, `graves`), and a top level's table entry shows
    /// the empty top level from the next publication (true then). A structure the title builds
    /// there again is made anew. (CONTRACTS.md C0/C5: derived objects follow the title's pages.)
    pub(crate) fn forget(&mut self, dest: u64, serial: u64) -> bool {
        self.dests.remove(&dest);
        let Some(a) = self.map.remove(&dest) else { return false };
        if !a.top {
            *self.forgotten_at.entry(dest).or_default() += 1;
        }
        let top = a.top;
        if top {
            if let Some(e) = self.empty.as_ref() {
                self.pending_tops.push((dest, e.addr));
            }
        } else {
            self.version += 1;
        }
        self.stats.forgotten += 1;
        if top || !self.built_pages.contains_key(&dest) {
            self.bury(serial, a);
        } else {
            // (A2) Its bytes are the pages it was built in: kept until its address shows them again
            // or shows other pages (`revalidate`).
            if let Some((old, s)) = self.suspended.insert(dest, (a, serial)) {
                self.bury(s, old);
            }
        }
        top
    }

    /// (A2) Suspended bottom levels against what their addresses show now (`shown`: the backing of
    /// each page of the span, as `built_pages`): those whose pages are back return to the map
    /// (counted), those whose address shows other pages are buried. Returns the dests restored (the
    /// renderer registers them again).
    pub(crate) fn revalidate(&mut self, shown: impl Fn(u64, usize) -> Vec<Option<umem::ledger::Backing>>, serial: u64) -> Vec<u64> {
        let mut back = vec![];
        let dests: Vec<u64> = self.suspended.keys().copied().collect();
        for dest in dests {
            let Some(built) = self.built_pages.get(&dest).map(|b| b.1.clone()) else { continue };
            let now = shown(dest, built.len());
            if now == built {
                let (a, _) = self.suspended.remove(&dest).expect("listed");
                if let Some(old) = self.map.insert(dest, a) {
                    self.bury(serial, old);
                }
                self.version += 1;
                self.stats.restored += 1;
                back.push(dest);
            } else if now.iter().zip(&built).any(|(n, b)| n.is_some() && n != b) {
                let (a, s) = self.suspended.remove(&dest).expect("listed");
                self.bury(s.max(serial), a);
                // (P2-H) The address shows other pages: the structure those pages hold, if a raw
                // copy put a structure's bytes there (`relocate`: registered at its copy address
                // with these pages), is the one at this address now. A structure follows its pages.
                let span = built.len();
                let held = self.built_pages.iter().filter(|&(&other, (_, pages))| other != dest && pages.len() >= span && pages[..span] == now[..] && now.iter().all(Option::is_some)).find_map(|(&other, _)| self.map.get(&other).filter(|o| !o.top).cloned());
                if let Some(o) = held {
                    if let Some(old) = self.map.insert(dest, o) {
                        self.bury(serial, old);
                    }
                    self.version += 1;
                    self.stats.restored_by_pages += 1;
                    back.push(dest);
                    if let Some(b) = self.built_pages.get_mut(&dest) {
                        b.1 = now;
                    }
                } else {
                    self.built_pages.remove(&dest);
                }
            }
        }
        back
    }

    /// The registration of the console structure at `dest`, and its span.
    pub(crate) fn dest_registration(&self, dest: u64) -> Option<(umem::derived::DerivedId, u64)> {
        self.dests.get(&dest).copied()
    }

    pub(crate) fn set_dest_registration(&mut self, dest: u64, id: umem::derived::DerivedId, span: u64) {
        self.dests.insert(dest, (id, span));
    }

    /// The inputs of the builds recorded for the submission of `serial` are registered as `id`.
    pub(crate) fn input_registered(&mut self, serial: u64, id: umem::derived::DerivedId) {
        self.inputs.push((serial, id));
    }

    /// An input registration ended (its pages changed: `derived_reach`).
    pub(crate) fn input_gone(&mut self, id: umem::derived::DerivedId) {
        self.inputs.retain(|i| i.1 != id);
    }

    /// The timeline passed `done`: the builds submitted up to it have read their geometry; a built
    /// structure holds its own copy (as the console's does), so their input registrations end.
    pub(crate) fn inputs_done(&mut self, done: u64) -> Vec<umem::derived::DerivedId> {
        self.inputs.extract_if(.., |i| i.0 <= done).map(|i| i.1).collect()
    }

    /// The table entry of the console top level at `console` (vkshader `tlas_hash`, the same probes
    /// as the lifted query's), taken if new; `None` when its probes are all taken by others.
    fn tlas_entry(&mut self, console: u64) -> Option<u32> {
        use boxon_vkshader::emit::{TLAS_PROBES, TLAS_TABLE_ENTRIES, tlas_hash};
        if let Some(&e) = self.tlas_entries.get(&console) {
            return Some(e);
        }
        let first = tlas_hash(console as u32, (console >> 32) as u32);
        for k in 0..TLAS_PROBES {
            let mut e = (first + k) & (TLAS_TABLE_ENTRIES - 1);
            if e == 0 {
                e = 1;
            }
            if !self.tlas_taken[e as usize] {
                self.tlas_taken[e as usize] = true;
                self.tlas_entries.insert(console, e);
                return Some(e);
            }
        }
        None
    }

    /// The host top level for the console structure at `console`: its device address, or the
    /// empty top level's (every ray misses) when it is not built.
    pub(crate) fn tlas_address(&mut self, console: u64) -> Option<u64> {
        if let Some(a) = self.map.get(&console).filter(|a| a.top) {
            self.stats.bound += 1;
            return Some(a.addr);
        }
        self.stats.bound_missing += 1;
        self.empty.as_ref().map(|a| a.addr)
    }

    /// Bytes of host structures held (derived data), structures, leases in use and spare.
    pub(crate) fn bytes(&self) -> (u64, usize, u64, u64) {
        let held: u64 = self.map.values().map(|a| a.buf.size).sum::<u64>() + self.graves.values().map(|(_, a)| a.buf.size).sum::<u64>();
        let used: u64 = self.leases.iter().map(|(_, b, _)| b.size).sum();
        // Blocks held beyond what is in use (leases and structures).
        let spare: u64 = self.heaps.iter().chain(std::iter::once(&self.store)).map(|h| { let (_, held, inuse) = h.usage(); held - inuse }).sum();
        (held, self.map.len(), used, spare)
    }

    /// The log line (every report window): counters and memory.
    /// Its buffer heaps, for the budget's fragmentation report (`VulkanBackend::budget_line`).
    pub(crate) fn budget_heaps(&self) -> [(&'static str, &BufHeap); 3] {
        [("hwrt leases device", &self.heaps[0]), ("hwrt leases host", &self.heaps[1]), ("hwrt store", &self.store)]
    }

    /// Where the held bytes are (vk158: 9.8 GiB held when VRAM ran over and the device was lost):
    /// bottom and top levels in the map, structures let go not destroyed yet (graves), and of
    /// those the ones still named by another holder (a top level's `keeps`, the instance table).
    fn held_split(&self) -> String {
        let mib = |b: u64| b as f64 / 1048576.0;
        let (mut bot, mut nb, mut top, mut nt) = (0u64, 0usize, 0u64, 0usize);
        for a in self.map.values() {
            if a.top {
                top += a.buf.size;
                nt += 1;
            } else {
                bot += a.buf.size;
                nb += 1;
            }
        }
        let graves: u64 = self.graves.values().map(|(_, a)| a.buf.size).sum();
        let named = self.graves.values().filter(|(_, a)| Arc::strong_count(a) > 1);
        let (nn, nnb) = named.fold((0usize, 0u64), |(n, b), (_, a)| (n + 1, b + a.buf.size));
        // Who names the graves still named: the map (a copy's alias at another destination), a
        // top level's keeps (in the map or a grave), the instance table, or none of those.
        let ptr = |a: &Arc<HostAs>| Arc::as_ptr(a) as usize;
        let in_map: std::collections::HashSet<usize> = self.map.values().map(ptr).collect();
        let mut in_keeps = std::collections::HashSet::new();
        for a in self.map.values().chain(self.graves.values().map(|(_, a)| a)).filter(|a| a.top) {
            for k in a.keeps.lock().unwrap_or_else(std::sync::PoisonError::into_inner).iter() {
                in_keeps.insert(ptr(k));
            }
        }
        let in_table: std::collections::HashSet<usize> = self.table.iter().flat_map(|t| t.3.iter().map(ptr)).collect();
        let (mut by_map, mut by_keeps, mut by_table, mut by_none) = ((0usize, 0u64), (0usize, 0u64), (0usize, 0u64), (0usize, 0u64));
        let mut seen = std::collections::HashSet::new();
        for (_, a) in self.graves.values().filter(|(_, a)| Arc::strong_count(a) > 1) {
            let p = ptr(a);
            if !seen.insert(p) {
                continue;
            }
            let slot = if in_map.contains(&p) { &mut by_map } else if in_keeps.contains(&p) { &mut by_keeps } else if in_table.contains(&p) { &mut by_table } else { &mut by_none };
            slot.0 += 1;
            slot.1 += a.buf.size;
        }
        let who = format!(
            "by the map {} {:.1} MiB, a top's keeps {} {:.1} MiB, the table {} {:.1} MiB, other {} {:.1} MiB",
            by_map.0, mib(by_map.1), by_keeps.0, mib(by_keeps.1), by_table.0, mib(by_table.1), by_none.0, mib(by_none.1)
        );
        let largest = self.map.values().map(|a| a.buf.size).max().unwrap_or(0);
        let (_, store_held, store_used) = self.store.usage();
        format!(
            "held: bottom {nb} {:.1} MiB, top {nt} {:.1} MiB, graves {} {:.1} MiB (still named elsewhere {nn} {:.1} MiB: {who}), largest {:.1} MiB; store {:.1} MiB held {:.1} MiB in use",
            mib(bot), mib(top), self.graves.len(), mib(graves), mib(nnb), mib(largest), mib(store_held), mib(store_used)
        )
    }

    pub(crate) fn line(&self) -> String {
        let (held, n, used, spare) = self.bytes();
        let s = &self.stats;
        let split = self.held_split();
        format!(
            "hardware RT: {n} structures {:.1} MiB (derived; {split}), leases {:.1} MiB in use {:.1} MiB spare; builds {} bottom {} top, {} refits, {} rehydrated, {} copies ({} without a source), {} empty geometries, {} postbuild answers, top levels bound {} (missing {}), forgotten as their title pages changed {} (restored {}, from other pages {}; relocated by copies {}; footprints from the console header {}), compacted {} ({:.1} MiB saved; queried {}, changed or gone {}, query failed {}, small saving {}), top levels' kept bottom levels cut to those named {} ({} entries let go)",
            held as f64 / 1048576.0,
            used as f64 / 1048576.0,
            spare as f64 / 1048576.0,
            s.blas,
            s.tlas,
            s.refits,
            s.rehydrated,
            s.copies,
            s.copy_missing,
            s.empty_geometries,
            s.postbuild,
            s.bound,
            s.bound_missing,
            s.forgotten,
            s.restored,
            s.restored_by_pages,
            s.relocated,
            s.footprint_exact,
            s.compacted,
            s.compacted_saved as f64 / 1048576.0,
            s.compact_queried,
            s.compact_changed,
            s.compact_query_failed,
            s.compact_small_saving,
            s.keeps_narrowed,
            s.keeps_dropped,
        )
    }
}

/// What a build is given, worked out before anything is recorded.
struct Planned {
    build: Build,
    geoms: Vec<crate::tape::AsGeom>,
    ranges: Vec<vk::AccelerationStructureBuildRangeInfoKHR>,
    preps: Vec<Prep>,
    /// Leases this build uses (device local unless the flag).
    leases: Vec<(Sub, bool)>,
    flags: vk::BuildAccelerationStructureFlagsKHR,
    /// A refit of this host structure (`BOXON_HW_RT_REFIT=1`).
    refit_of: Option<Arc<HostAs>>,
    /// A top level: the bottom levels its instance table names.
    keeps: Vec<Arc<HostAs>>,
    /// The title memory the build reads (address, bytes): geometry, transforms, instances.
    inputs: Vec<(u64, u64)>,
    /// A top level: the bitmap its instances mark (one bit per entry of `keeps`), host visible.
    used: Option<Sub>,
}

/// The device address of title address `va` through the title window.
fn window(bias: u64, va: u64) -> u64 {
    bias.wrapping_add(va)
}

impl VulkanBackend {
    /// The manager, made at the first call; `None` (said once, loudly) without the device
    /// extensions.
    pub(crate) fn hwrt_mut(&mut self) -> Option<&mut HwRt> {
        if self.hwrt.is_none() && !self.hwrt_refused {
            let made = match self.vk.f.accel.clone() {
                Some(a) => HwRt::new(&self.d, a),
                None => Err("BOXON_HW_RT=1 without VK_KHR_acceleration_structure + VK_KHR_ray_query on this device".into()),
            };
            match made {
                Ok(h) => {
                    self.hwrt = Some(Box::new(h));
                    self.hwrt_make_empty();
                }
                Err(e) => {
                    self.hwrt_refused = true;
                    self.fail("hardware RT unavailable: the title's structures are not built (every lifted ray misses)", || e);
                }
            }
        }
        self.hwrt.as_deref_mut()
    }

    /// The title window's device address (title address 0), if there is one.
    fn hwrt_bias(&self) -> Option<u64> {
        self.tm.as_ref().and_then(|t| t.m.title_window()).map(|(_, da)| da)
    }

    /// `Call::HwRtBuild`: the builds of one call of the title's builder, in its order.
    /// Closure E2 (one enforcing budget authority): the device heaps of hardware RT (structures,
    /// scratch) keep at least one block of room, made from the image arena's pieces through
    /// `arena_memory` (the reclaimer is in that path), before builds and compactions plan: a plan
    /// then allocates without new device memory, so an RT structure never passes the limit while
    /// room exists inside the arena's blocks (vk199/vk200: 256 MiB blocks overran with 2 GB free
    /// inside image blocks).
    pub fn hwrt_provision(&mut self) {
        self.hwrt_provision_for(0, 0);
    }

    /// `hwrt_provision` with room for one structure of `store` bytes and a scratch of `scratch`
    /// bytes: a heap whose longest free range is shorter gets an arena piece of that size (above a
    /// block). RT heap blocks are `rt_block()` (16 MiB): vk219-vk227's overruns were 64 MiB blocks
    /// asked while the arena held ~3 GB free in holes of at most 64.6 MiB.
    pub(crate) fn hwrt_provision_for(&mut self, store: u64, scratch: u64) {
        for which in 0..2 {
            loop {
                let Some(h) = self.hwrt.as_ref() else { return };
                let heap = if which == 0 { &h.store } else { &h.heaps[0] };
                let need = if which == 0 { store } else { scratch };
                let usage = heap.usage_flags();
                let block = heap.block_size().max(need.next_multiple_of(1 << 16));
                if heap.largest_free() >= block.max(heap.block_size()) || (need > 0 && heap.largest_free() >= need) {
                    break;
                }
                let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
                let Ok(buf) = (unsafe { self.d.dev.create_buffer(&vk::BufferCreateInfo::default().size(block).usage(usage), None) }) else { break };
                let req = unsafe { self.d.dev.get_buffer_memory_requirements(buf) };
                // The device-local type the buffer allows whose arena blocks have room first (the
                // images' blocks), else the first device-local one it allows.
                let local = |i: u32| req.memory_type_bits & (1 << i) != 0 && self.device_local(i);
                let n = self.d.mem.memory_type_count;
                let ty = (0..n).filter(|&i| local(i)).max_by_key(|&i| self.arena.free_where(None, |t| t == i)).or_else(|| self.d.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL));
                let piece = ty.and_then(|ty| self.arena_memory(ty, crate::arena::Class::Rt, req, "an RT heap block"));
                let Some((mem, off, piece)) = piece else {
                    unsafe { self.d.dev.destroy_buffer(buf, None) };
                    self.fail("C9: hardware RT heap: no arena piece for a block (its next allocation takes device memory of its own)", || format!("{block} B"));
                    break;
                };
                let addr = unsafe {
                    if let Err(e) = self.d.dev.bind_buffer_memory(buf, mem, off) {
                        self.d.dev.destroy_buffer(buf, None);
                        self.arena.free(piece);
                        self.fail("hardware RT heap: binding a block to an arena piece failed", || e.to_string());
                        break;
                    }
                    self.d.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf))
                };
                *self.arena_buf_pieces.entry(piece.0).or_default() += 1;
                let h = self.hwrt.as_mut().unwrap();
                let heap = if which == 0 { &mut h.store } else { &mut h.heaps[0] };
                heap.add_block(crate::dev::Buf { buf, mem: vk::DeviceMemory::null(), ptr: std::ptr::null_mut(), size: block, addr }, piece);
            }
        }
    }

    /// The hardware-RT device heaps' longest free ranges (structures, scratch), made if needed:
    /// tests (closure E2). None without hardware RT.
    pub fn hwrt_heap_room(&mut self) -> Option<(u64, u64)> {
        let h = self.hwrt_mut()?;
        Some((h.store.largest_free(), h.heaps[0].largest_free()))
    }

    /// Arena pieces of RT heap blocks emptied: their buffers destroyed (the GPU is past them:
    /// `retire`), the pieces back to the arena.
    pub(crate) fn hwrt_return_pieces(&mut self, pieces: Vec<(vk::Buffer, crate::arena::Piece)>) {
        for (buf, p) in pieces {
            unsafe { self.d.dev.destroy_buffer(buf, None) };
            if let Some(n) = self.arena_buf_pieces.get_mut(&p.0) {
                *n -= 1;
                if *n == 0 {
                    self.arena_buf_pieces.remove(&p.0);
                }
            }
            self.arena.free(p);
        }
    }

    pub(crate) fn hwrt_build(&mut self, record: &[u8]) {
        let builds = match frame::hwrt::parse_builds(record) {
            Ok(b) => b,
            Err(e) => {
                self.fail("hardware RT build record does not parse (dropped)", || e);
                return;
            }
        };
        let Some(bias) = self.hwrt_bias() else {
            self.fail("hardware RT without a title window: builds dropped", String::new);
            return;
        };
        if self.hwrt_mut().is_none() {
            return;
        }
        let Some(cb) = self.cb else { return };
        let serial = self.serial + 1;
        // Bottom levels first (their host structures exist once planned: a top level's
        // instance table, planned after, names them), then the top levels.
        let (bottoms, tops): (Vec<Build>, Vec<Build>) = builds.into_iter().partition(|b| !b.is_top());
        // Each planned and placed in turn: a top level's instance table names the bottom levels
        // placed before it in the same call.
        let mut records = Vec::new();
        self.hwrt_revalidate();
        for b in bottoms.into_iter().chain(tops) {
            self.hwrt_provision();
            let placed = self.hwrt_plan(b, bias).and_then(|p| self.hwrt_place(p));
            match placed {
                Ok(r) => {
                    // The console structure lives in title memory at its destination: the host
                    // structure follows those pages (derived.rs).
                    let span = self.hwrt_footprint(&r.0.build);
                    self.hwrt_dest(r.0.build.dest, span.max(1));
                    records.push(r)
                }
                Err(e) => self.fail("hardware RT build not made (dropped)", || e),
            }
        }
        if records.is_empty() {
            return;
        }
        // The geometry these builds read through the title window, registered until their
        // submission completed (`HwRt::inputs_done`): a change of those pages before the builds
        // were submitted is a rule-32 error (`derived_reach`). Over holes: an extent computed from
        // counts and strides may run past the title's buffer by less than one element.
        let inputs: Vec<(u64, u64)> = records.iter().flat_map(|r| r.0.inputs.iter().copied()).filter(|i| i.0 != 0 && i.1 != 0).collect();
        if !inputs.is_empty() {
            let id = self.derived_register(umem::derived::Kind::RtInput, &inputs, crate::derived::Owner::RtInput(serial), true);
            if let Some(h) = self.hwrt.as_mut() {
                h.input_registered(serial, id);
            }
        }
        // Record: the preps, a barrier, bottom-level builds, a barrier, top-level builds, a barrier.
        self.end_pass(cb);
        self.barrier_all(cb);
        let cb = self.pre_op(cb, "op: copy");
        self.bound.1[1] = vk::Pipeline::null();
        self.bound.2[1] = vk::PipelineLayout::null();
        let (pipe, layout) = self.hwrt.as_ref().map(|h| h.prep).unwrap();
        let any_prep = records.iter().any(|r| !r.0.preps.is_empty());
        if any_prep {
            unsafe { self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe) };
            for (p, ..) in &records {
                for prep in &p.preps {
                    unsafe {
                        self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &prep.bytes());
                        self.vk.cmd_dispatch(cb, prep.count.div_ceil(64).clamp(1, 65_535), 1, 1);
                    }
                }
            }
            self.barrier_all(cb);
        }
        let mut last_top = None;
        for (p, dst, scratch, mode, src) in &records {
            let top = p.build.is_top();
            if last_top == Some(false) && top {
                self.barrier_all(cb);
            }
            last_top = Some(top);
            let b = crate::tape::AsBuild {
                ty: if top { vk::AccelerationStructureTypeKHR::TOP_LEVEL } else { vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL },
                flags: p.flags,
                mode: *mode,
                src: *src,
                dst: *dst,
                scratch: *scratch,
                geoms: p.geoms.clone(),
                ranges: p.ranges.clone(),
            };
            unsafe { self.vk.cmd_build_as(cb, b) };
        }
        self.barrier_all(cb);
        self.dirty = true;
        self.hwrt_publish_tops(cb);
        self.hwrt_query_compacted(cb);
        self.hwrt_compact_due(cb);
        // Postbuild answers: the size told at prebuild (the title places its copies with it).
        let mut answers = vec![];
        for (p, ..) in &records {
            for &(address, kind) in &p.build.postbuild {
                match kind {
                    0 | 3 => answers.push((address, p.build.told)),
                    2 => {
                        answers.push((address, p.build.told));
                        answers.push((address + 8, 0));
                    }
                    _ => {}
                }
            }
        }
        // Leases back after this submission; a top level's bitmap is read first (`narrow_keeps`).
        let h = self.hwrt.as_mut().unwrap();
        for (p, ..) in records {
            if let Some(used) = p.used {
                // `p.keeps` taken: the structure's keeps are this build's table (not a refit in
                // place of a structure another holder names, which keeps its own).
                match h.map.get(&p.build.dest).filter(|a| a.top && p.keeps.is_empty()) {
                    Some(a) => h.named.push(Named { serial, top: Arc::downgrade(a), built: a.built, used }),
                    None => h.release(used, true, serial),
                }
            }
            for (b, host) in p.leases {
                h.release(b, host, serial);
            }
        }
        h.stats.postbuild += answers.len() as u64;
        for (address, value) in answers {
            self.write_label(address, value, 64);
        }
        self.sync_op(|| "hardware RT builds".to_owned());
    }

    /// What `b` is given: geometries with their prep dispatches, or the instance table.
    fn hwrt_plan(&mut self, b: Build, bias: u64) -> Result<Planned, String> {
        let refit = refit_enabled();
        let d = &self.d as *const Dev;
        let h = self.hwrt.as_mut().unwrap();
        // SAFETY: `self.d` is not touched through `h` (a separate field).
        let d = unsafe { &*d };
        let mut flags = vk::BuildAccelerationStructureFlagsKHR::from_raw(b.flags & 0x1F);
        let mut p = Planned { build: b, geoms: vec![], ranges: vec![], preps: vec![], leases: vec![], flags, refit_of: None, keeps: vec![], inputs: vec![], used: None };
        if p.build.is_top() {
            let n = p.build.num_descs;
            // The instance table: every bottom level, sorted by console address.
            if h.table.as_ref().is_none_or(|t| t.0 != h.version) {
                let mut rows: Vec<(u64, Arc<HostAs>)> = h.map.iter().filter(|(_, a)| !a.top).map(|(&k, a)| (k, a.clone())).collect();
                rows.sort_by_key(|r| r.0);
                let tb = h.lease(d, (rows.len() as u64 * 16).max(16), true)?;
                for (i, (k, a)) in rows.iter().enumerate() {
                    // SAFETY: host visible, mapped, 16 bytes an entry inside the lease.
                    unsafe {
                        let at = tb.ptr.add(i * 16) as *mut u64;
                        at.write_unaligned(*k);
                        at.add(1).write_unaligned(a.addr);
                    }
                }
                if let Some((_, old, _, _)) = h.table.take() {
                    // The old table may still be read by work in flight.
                    h.release(old, true, self.serial + 1);
                }
                let entries = rows.len() as u32;
                h.table = Some((h.version, tb, entries, rows.into_iter().map(|r| r.1).collect()));
            }
            let (_, tb, entries, keeps) = h.table.as_ref().unwrap();
            let (table_addr, entries) = (tb.addr, *entries);
            p.keeps = keeps.clone();
            let out = h.lease(d, u64::from(n.max(1)) * 64, false)?;
            if n > 0 && p.build.instances != 0 {
                // The entries the instances resolve to, marked by the prep (read at retire).
                // (Then a count of instances that resolved to nothing and their first eight
                // addresses: C9.7.)
                let words = u64::from(entries.div_ceil(32).max(1)) + 1 + 16;
                let used = h.lease(d, words * 4, true)?;
                // SAFETY: host visible, mapped, `words` u32 inside the lease; no GPU work uses it yet.
                unsafe { std::ptr::write_bytes(used.ptr, 0, (words * 4) as usize) };
                p.inputs.push((p.build.instances, u64::from(n) * 64));
                p.preps.push(Prep { src: window(bias, p.build.instances), dst: out.addr, aux: table_addr, count: n, limit: entries, mode: mode::INSTANCES, fmt: 0, used: used.addr });
                p.used = Some(used);
            }
            let n = if p.build.instances == 0 { 0 } else { n };
            p.geoms.push(crate::tape::AsGeom::Instances { flags: vk::GeometryFlagsKHR::empty(), data: out.addr });
            p.ranges.push(vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n));
            p.leases.push((out, false));
            h.stats.tlas += 1;
            p.flags = flags & !vk::BuildAccelerationStructureFlagsKHR::from_raw(0x20);
            return Ok(p);
        }
        // A bottom level: an AABB one if any geometry is (Vulkan: one type per structure).
        let aabbs = p.build.geometries.iter().any(|g| g.kind == 1);
        let dummy = h.lease(d, LEASE_MIN, false)?;
        let empty_geom = |aabbs: bool| {
            if aabbs {
                crate::tape::AsGeom::Aabbs { flags: vk::GeometryFlagsKHR::empty(), data: dummy.addr, stride: 24 }
            } else {
                crate::tape::AsGeom::Triangles { flags: vk::GeometryFlagsKHR::empty(), vertices: dummy.addr, stride: 12, max_vertex: 0, indices: 0, transform: 0 }
            }
        };
        let geoms: Vec<Geometry> = p.build.geometries.clone();
        for g in &geoms {
            let gflags = vk::GeometryFlagsKHR::from_raw(g.flags & 0x3);
            let range = |n: u32| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n);
            match g.kind {
                0 if !aabbs => {
                    let (vcount, icount) = (g.vertex_count(), g.index_count());
                    let tris = if icount > 0 { icount / 3 } else { vcount / 3 };
                    let vfmt = g.vertex_format();
                    let kind = if vfmt == VFMT_QUANT24 { Some(u32::MAX) } else { vertex_kind(vfmt) };
                    let imode = match g.index_format() {
                        _ if icount == 0 => Some(None),
                        IFMT_R16_UINT => Some(Some(mode::IB16)),
                        IFMT_R32_UINT | IFMT_R32_TYPELESS => Some(Some(mode::IB32)),
                        IFMT_MESHLET => Some(Some(mode::MESHLET)),
                        _ => None,
                    };
                    let (Some(kind), Some(imode)) = (kind, imode) else {
                        h.stats.empty_geometries += 1;
                        p.geoms.push(empty_geom(false));
                        p.ranges.push(range(0));
                        continue;
                    };
                    if vcount == 0 || tris == 0 || g.vertex_buffer() == 0 || (icount > 0 && g.index_buffer() == 0) {
                        h.stats.empty_geometries += 1;
                        p.geoms.push(empty_geom(false));
                        p.ranges.push(range(0));
                        continue;
                    }
                    let vb = h.lease(d, u64::from(vcount) * 12, false)?;
                    let stride = (g.vertex_stride() & 0x7FFF) as u32;
                    p.inputs.push((g.vertex_buffer(), u64::from(vcount) * u64::from(stride.max(8))));
                    if kind == u32::MAX {
                        p.preps.push(Prep { src: window(bias, g.vertex_buffer()), dst: vb.addr, aux: 0, count: vcount, limit: stride.max(8), mode: mode::QUANT24, fmt: 0, used: 0 });
                    } else {
                        p.preps.push(Prep { src: window(bias, g.vertex_buffer()), dst: vb.addr, aux: 0, count: vcount, limit: stride, mode: mode::POSITIONS, fmt: kind, used: 0 });
                    }
                    let mut indices = 0;
                    if let Some(m) = imode {
                        // (A meshlet index stream's extent is its decoder's to know: its first page.)
                        let index_bytes = match m {
                            mode::IB16 => u64::from(icount) * 2,
                            mode::IB32 => u64::from(icount) * 4,
                            _ => 1,
                        };
                        p.inputs.push((g.index_buffer(), index_bytes));
                        let ib = h.lease(d, u64::from(tris) * 12, false)?;
                        p.preps.push(Prep { src: window(bias, g.index_buffer()), dst: ib.addr, aux: 0, count: tris, limit: vcount, mode: m, fmt: 0, used: 0 });
                        indices = ib.addr;
                        p.leases.push((ib, false));
                    }
                    let mut transform = 0;
                    if g.transform() != 0 {
                        p.inputs.push((g.transform(), 48));
                        let t = h.lease(d, 64, false)?;
                        p.preps.push(Prep { src: window(bias, g.transform()), dst: t.addr, aux: 0, count: 12, limit: 0, mode: mode::TRANSFORM, fmt: 0, used: 0 });
                        transform = t.addr;
                        p.leases.push((t, false));
                    }
                    p.geoms.push(crate::tape::AsGeom::Triangles { flags: gflags, vertices: vb.addr, stride: 12, max_vertex: vcount - 1, indices, transform });
                    p.ranges.push(range(tris));
                    p.leases.push((vb, false));
                }
                1 if aabbs => {
                    let (count, start, stride) = g.aabbs();
                    if count == 0 || start == 0 || start % 8 != 0 || stride < 24 || stride % 8 != 0 || count > u64::from(u32::MAX) {
                        h.stats.empty_geometries += 1;
                        p.geoms.push(empty_geom(true));
                        p.ranges.push(range(0));
                        continue;
                    }
                    p.inputs.push((start, count * stride));
                    p.geoms.push(crate::tape::AsGeom::Aabbs { flags: gflags, data: window(bias, start), stride });
                    p.ranges.push(range(count as u32));
                }
                _ => {
                    // A null slot, or a geometry of the other type than the structure's.
                    if g.kind != NULL_GEOMETRY {
                        h.stats.empty_geometries += 1;
                    }
                    p.geoms.push(empty_geom(aabbs));
                    p.ranges.push(range(0));
                }
            }
        }
        p.leases.push((dummy, false));
        // A refit where the title asks for one and the host structure can take it; otherwise
        // the update is built whole.
        let prims: Vec<u32> = p.ranges.iter().map(|r| r.primitive_count).collect();
        if p.build.is_update() {
            if refit
                && let Some(src) = h.map.get(&p.build.source)
                && src.updatable
                && !src.top
                && src.prims == prims
            {
                p.refit_of = Some(src.clone());
                h.stats.refits += 1;
            }
            flags &= !vk::BuildAccelerationStructureFlagsKHR::from_raw(0x20);
        }
        if p.build.rehydrate {
            h.stats.rehydrated += 1;
        }
        h.stats.blas += 1;
        // A bottom level that is not updated in place may be compacted later (`hwrt_compact_due`):
        // the flag only lets the driver keep what a compacted copy needs.
        if !p.build.is_top() && !flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE) {
            flags |= vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION;
        }
        p.flags = flags;
        Ok(p)
    }

    /// The host structure `p` builds into (made, or the one in place when it can take it), its
    /// scratch, the mode and the source.
    #[allow(clippy::type_complexity)]
    fn hwrt_place(&mut self, mut p: Planned) -> Result<(Planned, vk::AccelerationStructureKHR, u64, vk::BuildAccelerationStructureModeKHR, vk::AccelerationStructureKHR), String> {
        let d = &self.d as *const Dev;
        let serial = self.serial + 1;
        let h = self.hwrt.as_mut().unwrap();
        // SAFETY: `self.d` is not touched through `h` (a separate field).
        let d = unsafe { &*d };
        let top = p.build.is_top();
        let geoms: Vec<vk::AccelerationStructureGeometryKHR<'_>> = p.geoms.iter().map(crate::tape::AsGeom::vk).collect();
        let ty = if top { vk::AccelerationStructureTypeKHR::TOP_LEVEL } else { vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL };
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(ty).flags(p.flags).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(&geoms);
        let counts: Vec<u32> = p.ranges.iter().map(|r| r.primitive_count).collect();
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe { h.accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &counts, &mut sizes) };
        drop(geoms);
        let (mode, src) = match &p.refit_of {
            Some(s) => (vk::BuildAccelerationStructureModeKHR::UPDATE, s.accel),
            None => (vk::BuildAccelerationStructureModeKHR::BUILD, vk::AccelerationStructureKHR::null()),
        };
        let scratch_need = if p.refit_of.is_some() { sizes.update_scratch_size } else { sizes.build_scratch_size };
        // (RT memory, vk219-vk227: room for this structure and its scratch as arena pieces of
        // their own size where a block would not hold them.)
        let (as_need, sc_need) = (sizes.acceleration_structure_size.next_multiple_of(256), scratch_need + h.scratch_align);
        self.hwrt_provision_for(as_need, sc_need);
        let h = self.hwrt.as_mut().unwrap();
        let scratch = h.lease(d, scratch_need + h.scratch_align, false)?;
        let scratch_addr = scratch.addr.next_multiple_of(h.scratch_align);
        p.leases.push((scratch, false));
        let dest = p.build.dest;
        // In place: a refit into its own source, or a rebuild of a structure only the map holds
        // that is big enough (no work in flight reads it out of order: one queue, barriers).
        let reuse = match h.map.get(&dest) {
            Some(a) if Arc::strong_count(a) == 1 && a.top == top && a.buf.size >= sizes.acceleration_structure_size => true,
            Some(a) if p.refit_of.as_ref().is_some_and(|s| Arc::ptr_eq(s, a)) => true,
            _ => false,
        };
        let updatable = p.flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE);
        let dst = if reuse {
            let a = h.map.get_mut(&dest).unwrap();
            let (accel, released) = match Arc::get_mut(a) {
                Some(m) => {
                    m.built += 1;
                    m.updatable = updatable;
                    m.prims = counts.clone();
                    let old = std::mem::replace(m.keeps.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner), std::mem::take(&mut p.keeps));
                    (m.accel, old)
                }
                // (a refit into its source while a top level holds it: in place, as asked)
                None => (a.accel, Vec::new()),
            };
            // The bottom levels the old build named stay alive until this rebuild's serial: work
            // submitted before it still traces the old content (C4; audit P1-8: they were released
            // at record time and a retire in between could destroy one still traced).
            // Only those already let go (in the graves) need it; one still in the map is buried at
            // its own later serial when it leaves it.
            for k in released {
                if let Some(e) = h.graves.get_mut(&(Arc::as_ptr(&k) as usize)) {
                    e.0 = e.0.max(serial);
                }
            }
            accel
        } else {
            let mut a = h.create(d, sizes.acceleration_structure_size, top)?;
            a.updatable = updatable;
            a.prims = counts.clone();
            a.keeps = std::sync::Mutex::new(std::mem::take(&mut p.keeps));
            let accel = a.accel;
            if top {
                h.pending_tops.push((dest, a.addr));
            }
            let compactable = !top && p.flags.contains(vk::BuildAccelerationStructureFlagsKHR::ALLOW_COMPACTION);
            let a = Arc::new(a);
            if compactable {
                h.fresh.push((dest, Arc::downgrade(&a)));
            }
            if !top {
                *h.built_at.entry(dest).or_default() += 1;
                h.made_how.insert(dest, (if p.build.rehydrate { 2 } else { 1 }, p.build.told));
            }
            if let Some(old) = h.map.insert(dest, a) {
                h.bury(serial, old);
            }
            accel
        };
        if !top {
            h.version += 1;
        }
        Ok((p, dst, scratch_addr, mode, src))
    }

    /// The console structure at `dest` (`span` bytes of title memory) has a host structure: its
    /// registration over those pages, made if there is none (one invalidated left with `forget`).
    fn hwrt_dest(&mut self, dest: u64, span: u64) {
        if self.hwrt.as_ref().is_none_or(|h| h.dest_registration(dest).is_some()) {
            return;
        }
        // `span` is the build's size bound, above what the title maps for the structure (vk149: 16 builds
        // over partly unmapped destinations): pages showing nothing are holes, and a page appearing there
        // later invalidates the structure like any other change.
        let id = self.derived_register(umem::derived::Kind::RtStructure, &[(dest, span)], crate::derived::Owner::RtStructure(dest), true);
        let pages = shown_pages(dest, ((dest & (umem::ledger::PAGE - 1)) + span).div_ceil(umem::ledger::PAGE) as usize);
        if let Some(h) = self.hwrt.as_mut() {
            h.set_dest_registration(dest, id, span);
            h.built_pages.insert(dest, (span, pages));
            // A structure built there again replaces a suspended one.
            if let Some((old, s)) = h.suspended.remove(&dest) {
                h.bury(s, old);
            }
        }
    }

    /// (RT audit F1, rt-architecture-audit.md 4.2) The bytes of the console structure at
    /// `b.dest`: what its registration covers. `told` is the size estimate the title was answered
    /// for its own builds (exact for those: the title sized them from it). A streamed structure
    /// (rehydrated) was sized by the title without our answer: its console size is in its header
    /// once unpacked (`0x80020006` at +0, node count `n` at +4, `(n + 1) * 64` bytes: rtcheck.rs
    /// `classify`, struct-writer.md); `told` reaches past it into the next allocation, whose
    /// change ended the structure (vk228: every unresolved instance a rehydrated structure whose
    /// differing pages lie past its header size). Never above `told`.
    fn hwrt_footprint(&mut self, b: &Build) -> u64 {
        if !b.rehydrate {
            return b.told;
        }
        let mut hdr = [0u8; 8];
        let read = crate::selfread::read_self(b.dest, &mut hdr);
        {
            // (Diagnostic, RT audit step 1: what the destination and the packed source hold at the
            // call; the first 24 calls.)
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                let mut src = [0u8; 16];
                let sread = b.source != 0 && crate::selfread::read_self(b.source, &mut src);
                let w = |x: &[u8], i: usize| u32::from_le_bytes(x[i * 4..i * 4 + 4].try_into().unwrap());
                eprintln!("RT footprint: rehydrate dest {:#x} told {:#x}: dest {} {:#010x} {:#010x}; source {:#x} {} {:#010x} {:#010x} {:#010x} {:#010x}", b.dest, b.told, if read { "read" } else { "unreadable" }, w(&hdr, 0), w(&hdr, 1), b.source, if sread { "read" } else { "unreadable" }, w(&src, 0), w(&src, 1), w(&src, 2), w(&src, 3));
            }
        }
        if !read {
            return b.told;
        }
        let (w0, n) = (u32::from_le_bytes(hdr[..4].try_into().unwrap()), u32::from_le_bytes(hdr[4..].try_into().unwrap()));
        const UNPACKED: u32 = 0x8002_0006;
        if w0 != UNPACKED || n == 0 {
            return b.told;
        }
        let size = (u64::from(n) + 1) * 64;
        if size < b.told {
            if let Some(h) = self.hwrt.as_mut() {
                h.stats.footprint_exact += 1;
            }
        }
        size.min(b.told)
    }

    /// (A2) Suspended bottom levels whose pages are back are restored (and registered again) before
    /// the instance table is made.
    fn hwrt_revalidate(&mut self) {
        let serial = self.serial + 1;
        let back = match self.hwrt.as_mut() {
            Some(h) if !h.suspended.is_empty() => h.revalidate(shown_pages, serial),
            _ => return,
        };
        for dest in back {
            let span = self.hwrt.as_ref().and_then(|h| h.built_pages.get(&dest)).map_or(0, |p| p.0);
            if let Some(h) = self.hwrt.as_mut() {
                h.dests.remove(&dest);
            }
            self.hwrt_dest(dest, span.max(1));
        }
    }

    /// (P2-H, gpu-coherence-audit.md) A raw copy of title memory `[src, src + len)` to `dst`: the
    /// console bytes of each bottom level that starts in the source now also lie at the same offset
    /// from `dst`; the structure exists there (the title relocates structures by copying their bytes
    /// and then showing the new pages at the old address: vk204-vk211 "now: other pages"). The host
    /// structure follows, as a clone copy (mode 0) would make it.
    pub(crate) fn hwrt_relocate(&mut self, dst: u64, src: u64, len: u64) {
        let Some(h) = self.hwrt.as_ref() else { return };
        if dst == src || len == 0 {
            return;
        }
        let moved: Vec<u64> = h.map.iter().filter(|&(&d, a)| !a.top && d >= src && d < src + len).map(|(&d, _)| d).collect();
        for d in moved {
            let to = dst + (d - src);
            if let Some(h) = self.hwrt.as_mut() {
                h.stats.relocated += 1;
                // (Counted as a relocation, not as a title copy call.)
                h.stats.copies = h.stats.copies.saturating_sub(1);
            }
            self.hwrt_copy(to, d, 0);
        }
    }

    /// `Call::HwRtCopy`: the destination names the source's host structure (no GPU copy).
    pub fn hwrt_copy(&mut self, dest: u64, src: u64, mode: u32) {
        let serial = self.serial + 1;
        // D3D12 copy modes: 0 clone, 1 compact; 2 visualisation, 3 serialise, 4 deserialise are
        // tools' modes no title path here takes.
        if mode > 1 {
            self.fail("hardware RT copy of a mode not taken (dropped)", || format!("mode {mode} {src:#x} -> {dest:#x}"));
            return;
        }
        let Some(h) = self.hwrt_mut() else { return };
        h.stats.copies += 1;
        let Some(a) = h.map.get(&src).cloned() else {
            h.stats.copy_missing += 1;
            // C9.7 (audit P2-H): the copy's destination would have no host structure.
            self.fail("C9: hardware RT copy of a structure that has no host structure", || format!("mode {mode} {src:#x} -> {dest:#x}"));
            return;
        };
        let top = a.top;
        if top {
            h.pending_tops.push((dest, a.addr));
        }
        if let Some(old) = h.map.insert(dest, a) {
            h.bury(serial, old);
        }
        if !top {
            h.version += 1;
        }
        // The copy lives at `dest` with the source's span.
        let span = h.dest_registration(src).map_or(1, |r| r.1);
        if !top {
            h.made_how.insert(dest, (3, span));
        }
        self.hwrt_dest(dest, span);
        if top {
            if let Some(cb) = self.cb {
                let cb = self.pre_op(cb, "op: copy");
                self.hwrt_publish_tops(cb);
            }
        }
    }

    /// The compacted sizes of the bottom levels just built, into the query ring (after the builds'
    /// barrier, in the same command buffer).
    fn hwrt_query_compacted(&mut self, cb: vk::CommandBuffer) {
        let serial = self.serial + 1;
        let frame = self.frame_no;
        let Some(h) = self.hwrt.as_mut() else { return };
        let fresh = std::mem::take(&mut h.fresh);
        let pool = h.qpool;
        let mut writes = vec![];
        for (key, w) in fresh {
            let Some(a) = w.upgrade() else { continue };
            let query = h.qnext % COMPACT_QUERIES;
            h.qnext = h.qnext.wrapping_add(1);
            // The oldest query of the ring is given up when it is still waiting.
            while h.compacts.len() >= COMPACT_QUERIES as usize {
                h.compacts.pop_front();
            }
            writes.push((a.accel, query));
            h.stats.compact_queried += 1;
            let built = a.built;
            h.compacts.push_back(Compact { key, a: w, built, query, serial, frame });
        }
        for (accel, q) in writes {
            unsafe {
                self.vk.cmd_reset_query_pool(cb, pool, q, 1);
                self.vk.cmd_as_compacted_size(cb, accel, pool, q);
            }
        }
    }

    /// Bottom levels that kept unchanged for `COMPACT_AFTER_FRAMES` frames and whose query the GPU
    /// answered: those that save at least `COMPACT_MIN_SAVING` are copied compacted into a smaller
    /// structure, which takes their place in the map (the old one goes to the graves; top levels
    /// holding it keep it until they are rebuilt; the instance table follows `version`).
    pub(crate) fn hwrt_compact_due(&mut self, cb: vk::CommandBuffer) {
        self.hwrt_provision();
        let done = self.refresh_done_serial();
        let (frame, serial) = (self.frame_no, self.serial + 1);
        let d = &self.d as *const Dev;
        let Some(h) = self.hwrt.as_mut() else { return };
        // SAFETY: `self.d` is not touched through `h` (a separate field).
        let d = unsafe { &*d };
        let mut copies = vec![];
        while let Some(c) = h.compacts.front() {
            if c.serial > done || c.frame + COMPACT_AFTER_FRAMES > frame {
                break;
            }
            let c = h.compacts.pop_front().unwrap();
            let Some(a) = c.a.upgrade().filter(|a| a.built == c.built && h.map.get(&c.key).is_some_and(|m| Arc::ptr_eq(m, a))) else {
                h.stats.compact_changed += 1;
                continue;
            };
            let mut size = [0u64; 1];
            let got = unsafe { d.dev.get_query_pool_results(h.qpool, c.query, &mut size, vk::QueryResultFlags::TYPE_64) };
            if got.is_err() || size[0] == 0 {
                h.stats.compact_query_failed += 1;
                continue;
            }
            if (size[0] as f64) > a.buf.size as f64 * (1.0 - COMPACT_MIN_SAVING) {
                h.stats.compact_small_saving += 1;
                continue;
            }
            let mut n = match h.create(d, size[0], false) {
                Ok(n) => n,
                Err(_) => continue,
            };
            n.updatable = false;
            n.prims = a.prims.clone();
            copies.push((a.accel, n.accel));
            h.stats.compacted += 1;
            h.stats.compacted_saved += a.buf.size.saturating_sub(n.buf.size);
            let old = h.map.insert(c.key, Arc::new(n));
            if let Some(old) = old {
                h.bury(serial, old);
            }
            h.version += 1;
        }
        if copies.is_empty() {
            return;
        }
        for (s, t) in copies {
            unsafe { self.vk.cmd_copy_as_compact(cb, s, t) };
        }
        self.barrier_all(cb);
        self.dirty = true;
    }

    /// Writes the top levels built or copied since the last call into the top-level table (keys in
    /// t255 at `TLAS_KEYS`, host addresses in `tlas_addrs`), and the empty top level at entry 0 once,
    /// in command order, then a barrier: a lifted query recorded after this reads them
    /// (CONTRACTS.md C5/C7). A table whose probes are all taken is a loud error (the query reads
    /// the empty top level: its rays miss).
    pub(crate) fn hwrt_publish_tops(&mut self, cb: vk::CommandBuffer) {
        let (Some(st), Some(tb)) = (self.strides.as_ref().map(|b| b.buf), self.tlas_addrs.as_ref().map(|b| b.buf)) else { return };
        let Some(h) = self.hwrt.as_mut() else { return };
        let mut writes: Vec<(u32, u64, u64)> = vec![];
        if !h.entry0 {
            if let Some(e) = h.empty.as_ref() {
                writes.push((0, 0, e.addr));
                h.entry0 = true;
            }
        }
        let mut full = vec![];
        for (console, addr) in std::mem::take(&mut h.pending_tops) {
            match h.tlas_entry(console) {
                Some(e) => writes.push((e, console, addr)),
                None => full.push(console),
            }
        }
        for c in full {
            self.fail("hardware RT top-level table full (its queries read the empty top level)", || format!("{c:#x}"));
        }
        if writes.is_empty() {
            return;
        }
        let keys = u64::from(boxon_vkshader::emit::TLAS_KEYS);
        for (e, console, addr) in writes {
            let at = u64::from(e) * 8;
            unsafe {
                if e != 0 {
                    self.vk.cmd_fill_buffer(cb, st, keys + at, 4, console as u32);
                    self.vk.cmd_fill_buffer(cb, st, keys + at + 4, 4, (console >> 32) as u32);
                }
                self.vk.cmd_fill_buffer(cb, tb, at, 4, addr as u32);
                self.vk.cmd_fill_buffer(cb, tb, at + 4, 4, (addr >> 32) as u32);
            }
        }
        self.barrier_all(cb);
        self.dirty = true;
    }

    /// The host top level's device address for the console structure at `console` (the root
    /// address a lifted ray query reads), the empty top level's when it is not built (made at
    /// the first need), `None` without hardware RT.
    pub(crate) fn hwrt_tlas_address(&mut self, console: u64) -> Option<u64> {
        self.hwrt_mut()?;
        self.hwrt.as_mut()?.tlas_address(console)
    }

    /// The empty top level (zero instances), built once when the manager is made (a one-shot
    /// submission, before any list of the title's uses it).
    fn hwrt_make_empty(&mut self) {
        let d = &self.d as *const Dev;
        let h = self.hwrt.as_mut().unwrap();
        // SAFETY: `self.d` is not touched through `h` (a separate field).
        let d = unsafe { &*d };
        let made = (|| -> Result<(HostAs, crate::tape::AsBuild, Vec<Sub>), String> {
            let dummy = h.lease(d, LEASE_MIN, false)?;
            let geom = crate::tape::AsGeom::Instances { flags: vk::GeometryFlagsKHR::empty(), data: dummy.addr };
            let geoms = [geom.vk()];
            let info = vk::AccelerationStructureBuildGeometryInfoKHR::default().ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL).mode(vk::BuildAccelerationStructureModeKHR::BUILD).geometries(&geoms);
            let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
            unsafe { h.accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[0], &mut sizes) };
            let a = h.create(d, sizes.acceleration_structure_size.max(256), true)?;
            let scratch = h.lease(d, sizes.build_scratch_size + h.scratch_align, false)?;
            let b = crate::tape::AsBuild {
                ty: vk::AccelerationStructureTypeKHR::TOP_LEVEL,
                flags: vk::BuildAccelerationStructureFlagsKHR::empty(),
                mode: vk::BuildAccelerationStructureModeKHR::BUILD,
                src: vk::AccelerationStructureKHR::null(),
                dst: a.accel,
                scratch: scratch.addr.next_multiple_of(h.scratch_align),
                geoms: vec![geom],
                ranges: vec![vk::AccelerationStructureBuildRangeInfoKHR::default()],
            };
            Ok((a, b, vec![dummy, scratch]))
        })();
        let accel = h.accel.clone();
        match made {
            Ok((a, b, leases)) => {
                let ran = self.one_shot_timed(|cb| unsafe { crate::tape::record_as_build(&accel, cb, &b) });
                let h = self.hwrt.as_mut().unwrap();
                for l in leases {
                    // (the one-shot waited for the GPU)
                    h.release(l, false, 0);
                }
                match ran {
                    Ok(()) => h.empty = Some(Arc::new(a)),
                    Err(e) => self.fail("hardware RT: no empty top level (lifted ray queries read address 0)", || e),
                }
            }
            Err(e) => self.fail("hardware RT: no empty top level (lifted ray queries read address 0)", || e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_formats_the_console_builder_takes() {
        assert_eq!(vertex_kind(6), Some(3 << 8));
        assert_eq!(vertex_kind(2), Some(3 << 8), "float4: xyz");
        assert_eq!(vertex_kind(10), Some(1 | 3 << 8));
        assert_eq!(vertex_kind(37), Some(3 | 2 << 8));
        assert_eq!(vertex_kind(24), Some(6 | 3 << 8));
        assert_eq!(vertex_kind(VFMT_QUANT24), None, "decoded by its own mode");
        assert_eq!(vertex_kind(87), None);
    }

    #[test]
    fn the_prep_push_block_is_the_shaders() {
        let p = Prep { src: 1, dst: 2, aux: 3, count: 4, limit: 5, mode: 6, fmt: 7, used: 8 };
        let b = p.bytes();
        assert_eq!(&b[0..8], &1u64.to_le_bytes());
        assert_eq!(&b[16..24], &3u64.to_le_bytes());
        assert_eq!(&b[36..40], &7u32.to_le_bytes());
        assert_eq!(&b[40..48], &8u64.to_le_bytes());
    }
}

/// The block of the device RT heaps (structures, scratch): 16 MiB, a quarter of an arena block at
/// most. A structure or scratch above it takes an arena piece of its own size (`hwrt_provision_for`).
pub(crate) fn rt_block() -> u64 {
    (16u64 << 20).min(crate::arena::block() / 4)
}

/// (A2) The physical page each of `n` pages from `dest` (page-aligned down) shows now.
pub(crate) fn shown_pages(dest: u64, n: usize) -> Vec<Option<umem::ledger::Backing>> {
    let base = dest & !(umem::ledger::PAGE - 1);
    let l = umem::ledger::lock();
    (0..n as u64).map(|i| l.shown_at(base + i * umem::ledger::PAGE).map(|(_, p)| p.backing)).collect()
}
