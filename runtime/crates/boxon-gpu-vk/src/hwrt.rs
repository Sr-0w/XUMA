//! Pass E, hardware ray tracing (`BOXON_HW_RT=1`, off by default): the title side.
//!
//! With the switch on, boxon-hle serves `XboxBvhBuilder.dll` itself (`vk_hle/xboxbvh.rs`): the
//! title's DLL is never loaded and its 52 builder programs never run. Each build, rehydration
//! and copy the title asks of the builder is recorded into the title's command list, in its
//! order, as a list call (`record.rs` [`Entry::HwRtBuild`], [`Entry::HwRtCopy`]) with every
//! description it points at copied now (the title may reuse that memory once the call returns).
//! vkback replays them as `VK_KHR_acceleration_structure` builds keyed by the console
//! destination address (`greenfield/vkback/src/hwrt.rs`), and lifted ray queries
//! (`boxon-vkshader` `emit/rayquery.rs`) read the host structures.
//!
//! The sizes the title is told (prebuild, postbuild) only place the title's own allocations:
//! nothing of the title's structure memory is read or written on this path (the host holds the
//! structures). They are a deterministic estimate from the inputs, at least 256 bytes and a
//! multiple of 256 (the structures' alignment, #3706), the same at prebuild and in the build's
//! postbuild answers.
//!
//! Ported from the Victory D3D12 tree (`victory-gpu` `hwrt.rs`, `victory-hle` `xboxbvh.rs`),
//! after SandBar-developer/VIctory-SandBar, Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0, 5f55bca8;
//! original by dakisback2/VIctory-Nvidia-Linux ecc49d5b, 72f8316a (GPL-3.0).

// The `XboxBvhBuilder` entry points take the title's pointers as the DLL's do.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `BOXON_HW_RT=1`: pass E (the title's structure builder replaced, structures built by the
/// host, traversal loops lifted to `RayQuery`: boxon-vkshader `emit::hw_rt`, the same variable).
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = boxon_core::env::var("BOXON_HW_RT").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                lift = boxon_vkshader::emit::hw_rt_lift(),
                "BOXON_HW_RT=1: the title's XboxBvhBuilder is ours (host acceleration structures, ray queries lifted)"
            );
        }
        on
    })
}

// ---------------------------------------------------------------------------
// The hybrid builder: the title's own builder kept for loops left on the software walk
// ---------------------------------------------------------------------------

/// Translated programs that keep a traversal loop on the software walk (the translator could
/// not lift it equivalently), by container hash, since the start.
static SOFTWARE: std::sync::Mutex<Option<std::collections::HashSet<[u8; 16]>>> = std::sync::Mutex::new(None);
/// Their number (also in [`calls`]' report).
static SOFTWARE_PROGRAMS: AtomicU64 = AtomicU64::new(0);
/// The shader cache's folder: where the notes of earlier runs and warm-ups are.
static DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

pub(crate) fn use_dir(dir: &std::path::Path) {
    let _ = DIR.set(dir.to_path_buf());
}

fn note_path(kind: &str) -> Option<std::path::PathBuf> {
    Some(DIR.get()?.join(format!("hwrt-{kind}-{}.txt", crate::shader_cache::build_hex())))
}

/// A translation was made or served: with `BOXON_HW_RT=1`, one that keeps a loop on the
/// software walk is counted and noted in the cache folder (for the next runs' decision).
pub(crate) fn note_translation(container: &[u8], shader: &boxon_vkshader::emit::HostShader) {
    let q = &shader.ray_queries;
    if !boxon_vkshader::emit::hw_rt() || q.found() <= q.lifted() {
        return;
    }
    let hash: [u8; 16] = blake3::hash(container).as_bytes()[..16].try_into().unwrap();
    let mut set = SOFTWARE.lock().unwrap_or_else(|e| e.into_inner());
    if !set.get_or_insert_with(Default::default).insert(hash) {
        return;
    }
    SOFTWARE_PROGRAMS.fetch_add(1, Relaxed);
    if FORWARDING.get() == Some(&false) {
        // RT audit F4: its rays would read console structures nobody wrote (every node missed): a
        // made-up "no hit", said aloud as rule 32 (counted; STRICT stops).
        let software = q.found() - q.lifted();
        umem::loud::fail("hardware RT: a program keeps loops on the software walk while the title's builder is off (its rays read structures nobody wrote)", || format!("{software} software loops, container {}", hash.iter().map(|b| format!("{b:02x}")).collect::<String>()));
    }
    if let Some(p) = note_path("software") {
        let line: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        let known = std::fs::read_to_string(&p).unwrap_or_default();
        if !known.lines().any(|l| l == line) {
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
                let _ = writeln!(f, "{line}");
            }
        }
    }
}

/// `boxon translate --warm` translated every container of the store with this build: the notes
/// in the cache folder now list every program that keeps a software loop (none, or some).
pub fn note_scan_complete() {
    if let Some(p) = note_path("complete") {
        let _ = std::fs::write(p, SOFTWARE_PROGRAMS.load(Relaxed).to_string());
    }
}

/// Builder calls forwarded to the title's DLL (the hybrid builder) since the start.
static FORWARDED: AtomicU64 = AtomicU64::new(0);

pub fn note_forwarded() {
    FORWARDED.fetch_add(1, Relaxed);
}

/// Builder calls forwarded to the title's DLL since the start.
pub fn forwarded() -> u64 {
    FORWARDED.load(Relaxed)
}

/// Programs with software loops seen since the start.
pub fn software_programs() -> u64 {
    SOFTWARE_PROGRAMS.load(Relaxed)
}

static FORWARDING: OnceLock<bool> = OnceLock::new();

/// Whether the title's own builder may be needed at all: `BOXON_HW_RT=1` and
/// `BOXON_HW_RT_BUILDER` not `0` (boxon-hle then keeps the title's DLL loaded behind its module).
pub fn builder_allowed() -> bool {
    requested() && !boxon_core::env::var("BOXON_HW_RT_BUILDER").is_some_and(|v| v == "0")
}

/// Whether boxon-hle's `xboxbvh` forwards the title's builder calls to the title's DLL as well
/// (the hybrid builder), decided once, at the builder's construction: `BOXON_HW_RT_BUILDER=1`
/// always, `0` never; unset or `auto`, unless this translator build is known to leave no loop on
/// the software walk (a complete warm-up of the store noted none, and none was seen since). The
/// title's builder is then the console structures' only writer, as without the switch, and the
/// loops left unlifted walk them (boxon-vkshader `intersect::hw_rt_builder`).
pub fn builder_forwarding() -> bool {
    *FORWARDING.get_or_init(|| {
        let mode = boxon_core::env::var("BOXON_HW_RT_BUILDER").unwrap_or_default();
        let forward = match mode.as_str() {
            "0" => false,
            "1" => true,
            _ => {
                let complete = note_path("complete").is_some_and(|p| p.is_file());
                let listed = note_path("software").and_then(|p| std::fs::read_to_string(p).ok()).is_some_and(|t| t.lines().any(|l| !l.is_empty()));
                !(complete && !listed && SOFTWARE_PROGRAMS.load(Relaxed) == 0)
            }
        };
        tracing::info!(
            forward,
            mode = %mode,
            software_programs = SOFTWARE_PROGRAMS.load(Relaxed),
            "hardware RT: the title's own structure builder {}",
            if forward { "runs too (loops left on the software walk, or not known to be none)" } else { "is not called" }
        );
        forward
    })
}

// ---------------------------------------------------------------------------
// The DLL's ABI (D3D12 DXR structures as the console GDK lays them out)
// ---------------------------------------------------------------------------

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XboxBuildInputs {
    /// 0 top level, 1 bottom level.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 array, 1 array of pointers.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU address) for a top level, `pGeometryDescs` / `ppGeometryDescs` (CPU).
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct XboxGeometryDesc {
    /// 0 triangles, 1 procedural AABBs.
    pub kind: u32,
    pub flags: u32,
    /// Triangles: transform, formats (index low, vertex high), counts (index low, vertex high),
    /// index buffer, vertex buffer, vertex stride. AABBs: count, address, stride.
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

/// A geometry slot the title left null (array of pointers): kept in its place so the
/// geometries after it keep their `GeometryIndex`; vkback gives it as an inactive geometry.
pub const NULL_GEOMETRY_KIND: u32 = 0xffff;

/// The geometry descriptions of `inputs` (bottom level), copied: `num_descs` of them, a null
/// pointer of the array-of-pointers layout as [`NULL_GEOMETRY_KIND`].
///
/// # Safety
/// `inputs.descs` points to `inputs.num_descs` descriptions in the layout `descs_layout` says.
unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<XboxGeometryDesc> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    (0..inputs.num_descs as usize)
        .map(|i| {
            if inputs.descs_layout == 1 {
                // SAFETY: array of pointers, `num_descs` of them (the caller's promise).
                let ptr = unsafe { *(inputs.descs as *const *const XboxGeometryDesc).add(i) };
                if ptr.is_null() {
                    XboxGeometryDesc { kind: NULL_GEOMETRY_KIND, ..Default::default() }
                } else {
                    // SAFETY: a non-null description pointer of the title's.
                    unsafe { ptr.read_unaligned() }
                }
            } else {
                // SAFETY: a contiguous array of `num_descs`.
                unsafe { (inputs.descs as *const XboxGeometryDesc).add(i).read_unaligned() }
            }
        })
        .collect()
}

/// Primitives a geometry gives: triangles (index count / 3, or vertex count / 3 without
/// indices) or AABBs.
fn primitives(g: &XboxGeometryDesc) -> u64 {
    match g.kind {
        0 => {
            let (icount, vcount) = (g.data[2] as u32, (g.data[2] >> 32) as u32);
            u64::from(if icount > 0 { icount } else { vcount } / 3)
        }
        1 => g.data[0],
        _ => 0,
    }
}

/// Bytes of the estimate per primitive or instance: room for the console's own node format
/// (64-byte triangle nodes, 128-byte box nodes over four children) and some more.
const BYTES_PER_PRIMITIVE: u64 = 128;
/// Bytes of the estimate for a structure's header and root.
const HEADER_BYTES: u64 = 256;

/// The size the title is told a structure takes: at least 256 bytes and a multiple of 256, so
/// what the title places after it stays aligned (#3706).
pub fn told_size(estimate: u64) -> u64 {
    estimate.max(256).next_multiple_of(256)
}

/// The told size of a structure built from `kind` (0 top level) with `count` instances or the
/// geometries `geometries`.
pub fn result_size(kind: u32, count: u32, geometries: &[XboxGeometryDesc]) -> u64 {
    let items = if kind == 0 { u64::from(count) } else { geometries.iter().map(primitives).sum() };
    told_size(HEADER_BYTES.saturating_add(items.saturating_mul(BYTES_PER_PRIMITIVE)))
}

/// Calls taken: prebuild, builds (top, bottom), rehydrations, copies, postbuild answers.
static CALLS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`. The scratch the title
/// is told is tiny: the host builds with its own scratch.
pub fn prebuild_info(inputs: *const XboxBuildInputs, _stream_desc: *const u8, out: *mut XboxPrebuildInfo) {
    if out.is_null() {
        return;
    }
    CALLS[0].fetch_add(1, Relaxed);
    let size = if inputs.is_null() {
        told_size(0)
    } else {
        // SAFETY: the title's inputs (non-null).
        let inp = unsafe { inputs.read_unaligned() };
        // SAFETY: the title's geometry descriptions for those inputs.
        let geoms = unsafe { read_geometries(&inp) };
        result_size(inp.kind, inp.num_descs, &geoms)
    };
    // SAFETY: the title's out pointer (non-null).
    unsafe {
        out.write_unaligned(XboxPrebuildInfo { result_data_max_size: size, scratch_data_size: 256, update_scratch_data_size: 256 })
    };
}

// ---------------------------------------------------------------------------
// The records (decoded by greenfield/frame `decode.rs` `HwRtBuild`)
// ---------------------------------------------------------------------------

/// Version word of a build record.
pub const BUILD_RECORD_VERSION: u32 = 1;

/// One build as it is recorded: the console destination and source, the inputs, the told size
/// (for postbuild answers), whether it rehydrates a shipped structure, its geometry
/// descriptions (bottom level) and the postbuild requests `(address, type)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Build {
    pub dest: u64,
    pub source: u64,
    pub inputs: XboxBuildInputs,
    pub told: u64,
    pub rehydrate: bool,
    pub geometries: Vec<XboxGeometryDesc>,
    pub postbuild: Vec<(u64, u32)>,
}

impl PartialEq for XboxBuildInputs {
    fn eq(&self, o: &Self) -> bool {
        (self.kind, self.flags, self.num_descs, self.descs_layout, self.descs)
            == (o.kind, o.flags, o.num_descs, o.descs_layout, o.descs)
    }
}
impl Eq for XboxBuildInputs {}

/// The record of `builds`: little-endian, the version and count, then per build
/// dest, source (u64), kind, flags, num_descs (u32), instance descs (u64: a top level's GPU
/// address, 0 otherwise), told (u64), rehydrate (u32), geometry count (u32), postbuild count
/// (u32), pad (u32), the geometries (56 bytes each, as the title gave them) and the postbuild
/// requests (address u64, type u32, pad u32).
pub fn encode_builds(builds: &[Build]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + builds.len() * 64);
    let w32 = |o: &mut Vec<u8>, v: u32| o.extend_from_slice(&v.to_le_bytes());
    let w64 = |o: &mut Vec<u8>, v: u64| o.extend_from_slice(&v.to_le_bytes());
    w32(&mut out, BUILD_RECORD_VERSION);
    w32(&mut out, builds.len() as u32);
    for b in builds {
        w64(&mut out, b.dest);
        w64(&mut out, b.source);
        w32(&mut out, b.inputs.kind);
        w32(&mut out, b.inputs.flags);
        w32(&mut out, b.inputs.num_descs);
        w64(&mut out, if b.inputs.kind == 0 { b.inputs.descs } else { 0 });
        w64(&mut out, b.told);
        w32(&mut out, u32::from(b.rehydrate));
        w32(&mut out, b.geometries.len() as u32);
        w32(&mut out, b.postbuild.len() as u32);
        w32(&mut out, 0);
        for g in &b.geometries {
            w32(&mut out, g.kind);
            w32(&mut out, g.flags);
            for &d in &g.data {
                w64(&mut out, d);
            }
        }
        for &(address, kind) in &b.postbuild {
            w64(&mut out, address);
            w32(&mut out, kind);
            w32(&mut out, 0);
        }
    }
    out
}

fn record_builds(list: *const (), builds: &[Build]) {
    if builds.is_empty() {
        return;
    }
    // With the title's builder running too, its own answers stand (its structures, its sizes).
    let stripped: Vec<Build>;
    let builds = if FORWARDING.get() == Some(&true) {
        stripped = builds.iter().map(|b| Build { postbuild: Vec::new(), ..b.clone() }).collect();
        &stripped[..]
    } else {
        builds
    };
    let tlas = builds.iter().filter(|b| b.inputs.kind == 0).count() as u64;
    CALLS[1].fetch_add(tlas, Relaxed);
    CALLS[2].fetch_add(builds.len() as u64 - tlas, Relaxed);
    CALLS[5].fetch_add(builds.iter().map(|b| b.postbuild.len() as u64).sum(), Relaxed);
    #[cfg(all(windows, feature = "vklive"))]
    {
        let bytes = encode_builds(builds);
        crate::record::call!(crate::record::Entry::HwRtBuild, list, crate::record::Bytes(bytes.as_ptr(), bytes.len()));
    }
    #[cfg(not(all(windows, feature = "vklive")))]
    let _ = list;
}

fn build_of(d: &XboxBuildDesc, rehydrate: bool, postbuild: Vec<(u64, u32)>) -> Build {
    // SAFETY: the title's geometry descriptions for those inputs (bottom level).
    let geometries = unsafe { read_geometries(&d.inputs) };
    let told = result_size(d.inputs.kind, d.inputs.num_descs, &geometries);
    Build { dest: d.dest_va, source: d.source_va, inputs: d.inputs, told, rehydrate, geometries, postbuild }
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: *const (), num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let builds: Vec<Build> = (0..num_descs as usize)
        .map(|i| {
            // SAFETY: the title passed `num_descs` descriptions.
            let d = unsafe { descs.add(i).read_unaligned() };
            let mut postbuild = Vec::new();
            if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
                for j in 0..d.num_postbuild_info_descs as usize {
                    // SAFETY: the title passed `num_postbuild_info_descs` of them.
                    let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                    postbuild.push((p.dest_buffer, p.info_type));
                }
            }
            build_of(&d.desc, false, postbuild)
        })
        .collect();
    record_builds(list, &builds);
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(list: *const (), desc: *const XboxBuildDesc, num_postbuild: u32, postbuild: *const XboxPostbuildDesc) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: the title's description (non-null).
    let desc = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 { desc, num_postbuild_info_descs: num_postbuild, _pad: 0, postbuild_info_descs: postbuild, stream_desc: [0, 0] };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and `BatchedX`): the
/// shipped packed ("dehydrated") static structures. Their descriptions carry the full source
/// geometry, so the host builds them as bottom levels from it (the reference's approach); the
/// packed bytes in title memory are not read. `S_OK` (0), or `E_INVALIDARG`.
pub fn rehydrate_batched2(list: *const (), num_descs: u32, descs: *const XboxBuildDesc, _src_vas: *const u64) -> i32 {
    const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    let builds: Vec<Build> = (0..num_descs as usize)
        .map(|i| {
            // SAFETY: the title passed `num_descs` descriptions.
            let d = unsafe { descs.add(i).read_unaligned() };
            // (`PREFER_FAST_TRACE`: a static structure, built once.)
            let mut b = build_of(&d, true, Vec::new());
            b.source = 0;
            b.inputs.flags = 0x4;
            b
        })
        .collect();
    CALLS[3].fetch_add(builds.len() as u64, Relaxed);
    record_builds(list, &builds);
    0
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: *const (), dest: u64, src: u64, mode: u32) {
    if list.is_null() || dest == 0 || src == 0 {
        return;
    }
    CALLS[4].fetch_add(1, Relaxed);
    #[cfg(all(windows, feature = "vklive"))]
    crate::record::call!(crate::record::Entry::HwRtCopy, list, dest, src, mode);
    #[cfg(not(all(windows, feature = "vklive")))]
    let _ = mode;
}

/// Calls taken so far: prebuild, top-level builds, bottom-level builds, rehydrations, copies,
/// postbuild requests.
pub fn calls() -> [u64; 6] {
    std::array::from_fn(|i| CALLS[i].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri(icount: u32, vcount: u32) -> XboxGeometryDesc {
        XboxGeometryDesc { kind: 0, flags: 1, data: [0, 0x0000_0002_0000_002a, u64::from(icount) | u64::from(vcount) << 32, 0x1000, 0x2000, 12] }
    }

    #[test]
    fn told_sizes_are_multiples_of_256() {
        for (kind, count, geoms) in [(0, 0, vec![]), (0, 3, vec![]), (1, 1, vec![tri(3, 3)]), (1, 2, vec![tri(300, 100), tri(0, 9)])] {
            let s = result_size(kind, count, &geoms);
            assert!(s >= 256 && s % 256 == 0, "{s}");
        }
        assert_eq!(result_size(1, 1, &[tri(300, 100)]), told_size(256 + 100 * 128));
        // Without indices: vertices / 3.
        assert_eq!(result_size(1, 1, &[tri(0, 9)]), told_size(256 + 3 * 128));
    }

    #[test]
    fn prebuild_reads_an_array_of_pointers_with_a_null() {
        let g = tri(30, 10);
        let ptrs: [*const XboxGeometryDesc; 2] = [&g, std::ptr::null()];
        let inputs = XboxBuildInputs { kind: 1, flags: 0, num_descs: 2, descs_layout: 1, descs: ptrs.as_ptr() as u64 };
        // SAFETY: two pointers, one null.
        let read = unsafe { read_geometries(&inputs) };
        assert_eq!(read.len(), 2);
        assert_eq!(read[0], g);
        assert_eq!(read[1].kind, NULL_GEOMETRY_KIND);
        let mut out = XboxPrebuildInfo::default();
        prebuild_info(&inputs, std::ptr::null(), &mut out);
        assert_eq!(out.result_data_max_size, told_size(256 + 10 * 128));
        assert_eq!(out.scratch_data_size, 256);
    }

    #[test]
    fn a_build_record_has_its_fixed_layout() {
        let b = Build {
            dest: 0x1_0000,
            source: 0,
            inputs: XboxBuildInputs { kind: 1, flags: 0x2, num_descs: 1, descs_layout: 0, descs: 0xdead },
            told: 512,
            rehydrate: false,
            geometries: vec![tri(3, 3)],
            postbuild: vec![(0x8000, 0)],
        };
        let bytes = encode_builds(&[b]);
        assert_eq!(bytes.len(), 8 + 60 + 56 + 16);
        assert_eq!(&bytes[0..4], &BUILD_RECORD_VERSION.to_le_bytes());
        // A bottom level's descs (a CPU pointer) is not recorded.
        assert_eq!(&bytes[8 + 28..8 + 36], &0u64.to_le_bytes());
    }
}
