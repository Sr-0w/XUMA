//! Hardware ray tracing (`XUMA_HW_RT=1`, `lower/rayquery.rs`): the
//! lifting of the console's traversal loops to DXR 1.1 `RayQuery`.
//!
//! - A node test that is not a traversal loop (the synthetic program of
//!   `intersect_tests.rs`) is not lifted: the program keeps its software walk,
//!   unchanged, and says why.
//! - A `RayQuery` program as `rayquery.rs` emits it (handle in the entry, the
//!   structure at [`SLOT_TLAS_BASE`], `Proceed` loop, committed getters)
//!   passes `dxil.dll` and makes a compute pipeline on WARP with the root
//!   signature the host builds for it.
//! - Offline, by hand (`--ignored`): the title's ray-tracing programs of a
//!   local `known-shaders.bin` (`VICTORY_KNOWN_SHADERS`, never in the
//!   repository), how many of their loops are lifted, and that every lifted
//!   one validates. It prints counts and the programs' short hashes only.
//!
//! Written for this tree; the lifting is ported from
//! Leslie-d-a/VIctory-NVIDIA-HWRT 570a7f7c, original by dakisback2 85b0b11b.

use super::bitcode::{Attr, Cast, Term, pred};
use super::intersect_tests::{WHOLE, native, program};
use super::shader::{SLOT_TLAS_BASE, Shader, rq_op};
use super::{HostShader, TEST_HW_RT, lower, validator};
use crate::native::HwStage;
use crate::{io, ir, resource, structure};

/// `TEST_HW_RT` set for the scope (and the host's 32-lane waves, as NVIDIA's).
struct HwRt(Option<bool>, Option<u32>);

impl HwRt {
    fn on(on: bool) -> Self {
        Self(TEST_HW_RT.replace(Some(on)), lower::TEST_HOST_WAVE.replace(Some(32)))
    }
}

impl Drop for HwRt {
    fn drop(&mut self) {
        TEST_HW_RT.set(self.0);
        lower::TEST_HOST_WAVE.set(self.1);
    }
}

fn lowered(words: &[u32]) -> (Vec<u8>, super::RayQueries) {
    let native = native(words);
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = io::raise(&p, &native).expect("io::raise");
    let l = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lowered");
    assert!(l.tlas_srvs.is_empty() || l.ray_queries.lifted() > 0);
    (l.dxil, l.ray_queries)
}

#[test]
fn a_node_test_outside_a_traversal_loop_keeps_the_software_walk_and_says_why() {
    let words = program(true, WHOLE);
    let (off, none) = {
        let _g = HwRt::on(false);
        lowered(&words)
    };
    assert_eq!(none, super::RayQueries::default(), "nothing is counted with the switch off");
    let (on, rq) = {
        let _g = HwRt::on(true);
        lowered(&words)
    };
    assert_eq!(rq.found, [1, 0], "the one bvh64 site is found");
    assert_eq!(rq.lifted, [0, 0], "and not lifted");
    assert!(rq.tlas_srvs.is_empty());
    let why = rq.why.expect("a reason");
    assert!(why.contains("not inside a natural loop"), "{why}");
    let missed = {
        let _g = HwRt::on(false);
        let _m = Miss::on();
        lowered(&words).0
    };
    assert_ne!(missed, off, "the miss form is not the walk");
    // Without the title's builder (the default): the walk's miss form.
    assert_eq!(on, missed, "the program falls back to the software walk's miss form");
    // With it (`XUMA_HW_RT_BUILDER=1`, a diagnostic): the walk itself.
    let with_builder = {
        let _g = HwRt::on(true);
        let _b = Builder::on();
        lowered(&words).0
    };
    assert_eq!(with_builder, off, "the program keeps the software walk");
}

/// `XUMA_HW_RT_LIFT=0` (#3706 diagnostic): with hardware ray tracing on,
/// no loop is lifted and the program is the software walk's forced-miss
/// form, both node-test forms.
#[test]
fn with_hw_rt_lift_0_the_program_is_the_fallback_miss_form() {
    for wide in [true, false] {
        let words = program(wide, WHOLE);
        let missed = {
            let _g = HwRt::on(false);
            let _m = Miss::on();
            lowered(&words).0
        };
        let (unlifted, rq) = {
            let _g = HwRt::on(true);
            let old = super::TEST_HW_RT_LIFT.replace(Some(false));
            let out = lowered(&words);
            super::TEST_HW_RT_LIFT.set(old);
            out
        };
        assert_eq!(rq.lifted, [0, 0], "wide={wide}: nothing lifted");
        assert!(rq.tlas_srvs.is_empty(), "wide={wide}: no structure bound");
        assert_eq!(unlifted, missed, "wide={wide}: the fallback-miss form");
    }
}

/// `TEST_BUILDER` set for the scope (as `XUMA_HW_RT_BUILDER=1`).
struct Builder(bool);

impl Builder {
    fn on() -> Self {
        Self(super::lower::intersect::TEST_BUILDER.replace(true))
    }
}

impl Drop for Builder {
    fn drop(&mut self) {
        super::lower::intersect::TEST_BUILDER.set(self.0);
    }
}

/// With hardware ray tracing and the title's builder run on request (`XUMA_HW_RT_BUILDER=1`,
/// a diagnostic), a loop left unlifted is the software walk itself, as without the switch.
#[test]
fn with_hardware_ray_tracing_and_the_title_builder_the_fallback_is_the_walk() {
    let _b = Builder::on();
    for wide in [true, false] {
        let words = program(wide, WHOLE);
        let walk = {
            let _g = HwRt::on(false);
            lowered(&words).0
        };
        let _g = HwRt::on(true);
        assert!(!super::bvh_miss(), "wide={wide}: the walk, not the miss");
        let (fallback, rq) = lowered(&words);
        assert_eq!(rq.lifted, [0, 0], "wide={wide}: not lifted, so the fallback");
        assert_eq!(fallback, walk, "wide={wide}: the software walk");
    }
}

/// `TEST_MISS` set for the scope (as `XUMA_BVH_MISS=1`).
struct Miss(bool);

impl Miss {
    fn on() -> Self {
        Self(super::lower::intersect::TEST_MISS.replace(true))
    }
}

impl Drop for Miss {
    fn drop(&mut self) {
        super::lower::intersect::TEST_MISS.set(self.0);
    }
}

/// With `XUMA_HW_RT=1` (the title's builder off, the default) the title's builder never runs, so the console
/// structures are never written: a loop left on the software walk misses
/// every node even with `XUMA_BVH_MISS=0` (here: `TEST_MISS` off, the
/// switch unset), or it would walk memory nobody filled (#3706: a device
/// removal after about 100 s). Both node-test forms.
#[test]
fn with_hardware_ray_tracing_and_no_title_builder_the_fallback_misses_even_with_bvh_miss_0() {
    for wide in [true, false] {
        let words = program(wide, WHOLE);
        assert!(!super::lower::intersect::TEST_MISS.get());
        let walk = {
            let _g = HwRt::on(false);
            lowered(&words).0
        };
        let missed = {
            let _g = HwRt::on(false);
            let _m = Miss::on();
            lowered(&words).0
        };
        let _g = HwRt::on(true);
        assert!(super::bvh_miss(), "wide={wide}: hardware path, the fallback misses");
        let (fallback, rq) = lowered(&words);
        assert_eq!(rq.lifted, [0, 0], "wide={wide}: not lifted, so the fallback");
        assert_ne!(fallback, walk, "wide={wide}: not the walk");
        assert_eq!(fallback, missed, "wide={wide}: the miss form");
    }
}

#[test]
fn a_node_test_of_the_32_bit_form_alone_is_not_lifted_either() {
    let words = program(false, WHOLE);
    let _g = HwRt::on(true);
    let (_, rq) = lowered(&words);
    assert_eq!(rq.found, [0, 1]);
    assert_eq!(rq.lifted, [0, 0]);
    assert!(rq.why.is_some());
}

/// A compute program as `emit_ray_query` builds one: the handle allocated in
/// the entry block, `TraceRayInline` on the structure at [`SLOT_TLAS_BASE`],
/// a `Proceed` loop committing non-opaque triangles, the committed getters,
/// stored to the root UAV `u0`.
fn ray_query_program() -> HostShader {
    ray_query_program_with(false)
}

/// [`ray_query_program`]; `positions`: the committed triangle's vertices read too (G2 step 3,
/// `Shader::ray_query_triangle_positions`) and stored after the other words.
fn ray_query_program_with(positions: bool) -> HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([32, 1, 1]);
    let entry = s.entry;
    let tlas = s.root_tlas_handle(SLOT_TLAS_BASE);
    let uav = s.root_uav_handle(0);
    let rq = s.allocate_ray_query(entry, 0);
    let zero = s.m.i32(0);
    let mask = s.m.i32(0xFF);
    let f = |s: &mut Shader, x: f32| s.m.f32(x.to_bits());
    let (ox, oy, oz) = (f(&mut s, 0.25), f(&mut s, 0.25), f(&mut s, -2.0));
    let (dx, dy, dz) = (f(&mut s, 0.0), f(&mut s, 0.0), f(&mut s, 1.0));
    let (tmin, tmax) = (f(&mut s, 0.001), f(&mut s, 100.0));
    s.ray_query_trace_inline(entry, rq, tlas, zero, mask, [ox, oy, oz], tmin, [dx, dy, dz], tmax);
    let (head, body, commit, latch, done) =
        (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
    s.m.terminate(entry, Term::Br(head));
    let more = s.ray_query_proceed(head, rq);
    s.m.terminate(head, Term::CondBr(more, body, done));
    let kind = s.ray_query_state_i32(body, rq, rq_op::CANDIDATE_TYPE);
    let triangle = s.m.cmp(body, pred::EQ, kind, zero);
    s.m.terminate(body, Term::CondBr(triangle, commit, latch));
    s.ray_query_commit_non_opaque(commit, rq);
    s.m.terminate(commit, Term::Br(latch));
    s.m.terminate(latch, Term::Br(head));
    let i32t = s.t.i32;
    let void = s.t.void;
    let status = s.ray_query_state_i32(done, rq, rq_op::COMMITTED_STATUS);
    let t = s.ray_query_state_f32(done, rq, rq_op::COMMITTED_RAY_T);
    let t = s.m.cast(done, Cast::Bitcast, t, i32t);
    let u = s.ray_query_state_vec_f32(done, rq, rq_op::COMMITTED_TRIANGLE_BARYCENTRICS, 0);
    let u = s.m.cast(done, Cast::Bitcast, u, i32t);
    let front = s.ray_query_state_i1(done, rq, rq_op::COMMITTED_TRIANGLE_FRONT_FACE);
    let front = s.m.cast(done, Cast::ZExt, front, i32t);
    let instance = s.ray_query_state_i32(done, rq, rq_op::COMMITTED_INSTANCE_ID);
    let row = s.ray_query_state_matrix_f32(done, rq, rq_op::COMMITTED_OBJ_TO_WORLD_3X4, 0, 3);
    let row = s.m.cast(done, Cast::Bitcast, row, i32t);
    let undef = s.m.undef(i32t);
    let (mask4, align) = (s.m.i8(15), s.m.i32(4));
    let (at0, at16) = (s.m.i32(0), s.m.i32(16));
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, at0, undef, status, t, u, front, mask4, align]);
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, at16, undef, instance, row, zero, zero, mask4, align]);
    if positions {
        let p = s.ray_query_triangle_positions(done, rq, false);
        for (n, w) in p.chunks(3).enumerate() {
            let at = s.m.i32(32 + 16 * n as u32);
            let mask3 = s.m.i8(7);
            s.op(done, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &[uav, at, undef, w[0], w[1], w[2], undef, mask3, align]);
        }
    }
    s.m.terminate(done, Term::Ret);
    HostShader {
        stage: HwStage::Cs,
        dxil: s.finish(),
        user_data: Vec::new(),
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: vec![SLOT_TLAS_BASE],
        root_uavs: vec![0],
        root_indexed_views: Vec::new(),
        kept_per_lane: None,
        stores: 0,
        ray_queries: super::RayQueries {
            tlas_srvs: vec![(SLOT_TLAS_BASE, 1, 0)],
            found: [1, 0],
            lifted: [1, 0],
            heuristic: 0,
            why: None,
        },
    }
}

#[test]
fn a_ray_query_program_declares_inline_ray_tracing() {
    let cs = ray_query_program();
    let c = crate::dxbc::Container::parse(&cs.dxil).expect("a container");
    let sfi0 = c.part(crate::dxbc::FourCC(*b"SFI0")).expect("SFI0");
    let features = u64::from_le_bytes(sfi0.data[..8].try_into().expect("8 bytes"));
    assert_ne!(features & 0x10_0000, 0, "SFI0 declares Raytracing_Tier_1_1");
}

#[test]
fn a_ray_query_program_validates_and_makes_a_pipeline_on_warp() {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_FEATURE_D3D12_OPTIONS5, D3D12_FEATURE_DATA_D3D12_OPTIONS5, D3D12_RAYTRACING_TIER_1_1,
    };
    let mut cs = ray_query_program();
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v.validate(&mut cs.dxil).expect("dxil.dll accepts the RayQuery program"),
        Err(e) => eprintln!("no dxil.dll ({e}): not validated"),
    }
    // vkback: the same DXIL through dxil-probe (the structure as a root view address), the
    // pipeline on the device as a run makes it. The device has ray queries with `XUMA_HW_RT=1`
    // only (as a run's), set for the test process.
    if std::env::var("XUMA_HW_RT").is_ok_and(|v| v == "1") {
        let both = super::vkhost_tests::Both { d3d12: cs.clone(), vulkan: Ok(cs.clone()) };
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        match super::vkhost_tests::Vulkan::new(&both) {
            Some(_) => eprintln!("vulkan: the RayQuery pipeline made"),
            None => eprintln!("no Vulkan test host; pipeline not made there"),
        }
    } else {
        eprintln!("vulkan: XUMA_HW_RT=1 not set (the device has no ray queries without it); not made");
    }
    if !super::vkhost_tests::d3d12_on() {
        return;
    }
    let host = super::host::Host::new(true).expect("WARP");
    let mut o5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: the query writes the structure of the given size.
    let tier = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut o5).cast(),
            size_of_val(&o5) as u32,
        )
    }
    .is_ok()
        && o5.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0;
    if !tier {
        eprintln!("WARP without DXR 1.1 here: pipeline not made");
        return;
    }
    host.compute_pipeline(&cs).expect("a compute pipeline with the structure as root SRV t230");
}

/// G2 step 3: the committed triangle's vertices read by a query (NVAPI's position sequence on
/// `RT_POSITIONS_SPACE`) validate, and dxil-probe turns them into SPIR-V's position fetch
/// (`OpRayQueryGetIntersectionTriangleVertexPositionsKHR`, 5340) on a pipeline the device makes
/// (with `XUMA_HW_RT=1`, as a run's device; `XUMA_DXIL_PROBE` to try a probe not installed).
#[test]
fn a_ray_query_reads_the_hit_triangles_vertices_by_position_fetch() {
    let mut cs = ray_query_program_with(true);
    match validator::Validator::load(validator::Validator::default_path().as_deref()) {
        Ok(mut v) => v.validate(&mut cs.dxil).expect("dxil.dll accepts the position reads"),
        Err(e) => eprintln!("no dxil.dll ({e}): not validated"),
    }
    if !std::env::var("XUMA_HW_RT").is_ok_and(|v| v == "1") {
        eprintln!("vulkan: XUMA_HW_RT=1 not set; the pipeline and its SPIR-V not checked");
        return;
    }
    let both = super::vkhost_tests::Both { d3d12: cs.clone(), vulkan: Ok(cs.clone()) };
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(vk) = super::vkhost_tests::Vulkan::new(&both) else {
        eprintln!("no Vulkan test host; not checked");
        return;
    };
    const OP_RAY_QUERY_TRIANGLE_POSITIONS: u32 = 5340;
    let words = vk.spirv();
    let mut at = 5;
    let mut found = false;
    while at < words.len() {
        let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
        found |= op == OP_RAY_QUERY_TRIANGLE_POSITIONS;
        at += len.max(1);
    }
    assert!(found, "the SPIR-V reads the triangle's positions from the structure");
}

/// `cargo test -p victory-shader --features host rayquery_tests -- --ignored --nocapture`
/// with `VICTORY_KNOWN_SHADERS` the path of a local `known-shaders.bin`.
#[test]
#[ignore = "reads a local shader cache of the title (VICTORY_KNOWN_SHADERS)"]
fn the_local_shader_cache_lifts_its_ray_queries() {
    let Some(path) = std::env::var_os("VICTORY_KNOWN_SHADERS") else {
        eprintln!("VICTORY_KNOWN_SHADERS not set: skipped");
        return;
    };
    let bytes = std::fs::read(&path).expect("the shader cache");
    let _g = HwRt::on(true);
    let mut v = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    let (mut programs, mut whole, mut partly, mut none, mut failed, mut invalid) = (0, 0, 0, 0, 0, 0);
    let (mut found, mut lifted) = ([0u32; 2], [0u32; 2]);
    let mut reasons: std::collections::BTreeMap<String, u32> = Default::default();
    let mut pos = 0;
    while pos + 37 <= bytes.len() {
        let hash = &bytes[pos + 1..pos + 9];
        let len = u32::from_le_bytes(bytes[pos + 33..pos + 37].try_into().expect("4")) as usize;
        pos += 37;
        let Some(container) = bytes.get(pos..pos + len) else { break };
        pos += len;
        let Ok(c) = crate::dxbc::Container::parse(container) else { continue };
        let Some(part) = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC)) else {
            continue;
        };
        let Ok(natives) = crate::native_programs(part.data) else { continue };
        let walks = natives.iter().filter(|n| n.stage == HwStage::Cs).any(|n| {
            crate::gfx10::decode(&n.code).is_ok_and(|insts| {
                insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
            })
        });
        if !walks {
            continue;
        }
        programs += 1;
        let short: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        match super::translate(container) {
            Ok(mut hs) => {
                let rq = &hs.ray_queries;
                for k in 0..2 {
                    found[k] += u32::from(rq.found[k]);
                    lifted[k] += u32::from(rq.lifted[k]);
                }
                if let Some(why) = &rq.why {
                    *reasons.entry(why.clone()).or_default() += 1;
                }
                let (n, m) = (rq.lifted(), rq.found());
                match (n, m) {
                    (0, _) => none += 1,
                    (n, m) if n == m => whole += 1,
                    _ => partly += 1,
                }
                eprintln!("{short} lifted {n} of {m} (bvh64 {}/{}, bvh32 {}/{}) {:?}", rq.lifted[0], rq.found[0], rq.lifted[1], rq.found[1], rq.why);
                if n > 0
                    && let Some(v) = v.as_mut()
                    && let Err(e) = v.validate(&mut hs.dxil)
                {
                    invalid += 1;
                    eprintln!("  {short} does not validate: {e}");
                }
            }
            Err(e) => {
                failed += 1;
                eprintln!("{short} not translated: {e}");
            }
        }
    }
    eprintln!(
        "ray-tracing programs {programs}: all lifted {whole}, partly {partly}, none {none}, not translated {failed}, lifted not validating {invalid}; loops bvh64 {}/{}, bvh32 {}/{}",
        lifted[0], found[0], lifted[1], found[1]
    );
    for (why, n) in &reasons {
        eprintln!("  {n:5} {why}");
    }
    assert_eq!(invalid, 0, "every lifted program validates");
}

/// Pass E, the store's containers (never in the repository):
/// `XUMA_RT_CONTAINERS=<dir of compute-*.bin> cargo test -p xuma-vkshader --release rayquery_tests::the_store -- --ignored --nocapture`.
/// Every program translates with hardware ray tracing (no panic: a lifted form the lowering
/// cannot write is refused, never written), and none is refused for a lane mask its walk left at
/// the exit that the lift gives (EXEC as it came in, a mask the walk does not change, a register
/// the walk leaves undefined, one nothing reads: `Lower::lifted_exit_mask`). Prints the counts.
#[test]
#[ignore = "reads the title's shader containers (XUMA_RT_CONTAINERS)"]
fn the_store_containers_lift_their_ray_queries() {
    let Some(dir) = std::env::var_os("XUMA_RT_CONTAINERS") else {
        eprintln!("XUMA_RT_CONTAINERS not set: skipped");
        return;
    };
    let _g = HwRt::on(true);
    // The Vulkan host's wave (64), not the D3D12 host's `HwRt` sets (the guard restores it).
    lower::TEST_HOST_WAVE.set(Some(64));
    let (mut programs, mut whole, mut partly, mut none) = (0, 0, 0, 0);
    let mut loops = (0u32, 0u32);
    let mut heuristic_loops = 0u32;
    let mut validator = validator::Validator::load(validator::Validator::default_path().as_deref()).ok();
    let mut invalid: Vec<String> = vec![];
    let mut reasons: std::collections::BTreeMap<String, u32> = Default::default();
    for e in std::fs::read_dir(dir).expect("the containers").flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !(name.starts_with("compute-") && name.ends_with(".bin")) {
            continue;
        }
        // XUMA_RT_ONLY=<substring>: only the containers whose name has it (one program's census).
        if std::env::var("XUMA_RT_ONLY").is_ok_and(|only| !name.contains(&only)) {
            continue;
        }
        let bytes = std::fs::read(e.path()).expect("a container");
        // Only programs with a node test (decoding is cheap, translating is not).
        let walks = crate::dxbc::Container::parse(&bytes).ok().and_then(|c| {
            let part = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC))?;
            let natives = crate::native_programs(part.data).ok()?;
            Some(natives.iter().any(|n| crate::gfx10::decode(&n.code).is_ok_and(|insts| insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh"))))))
        });
        if walks == Some(false) {
            continue;
        }
        // The Vulkan host's settings, as translate-dir sets them.
        let hs = std::panic::catch_unwind(|| lower::with_vkback_host(|| super::translate(&bytes))).unwrap_or_else(|_| panic!("{name}: the translation panicked"));
        let Ok(mut hs) = hs else { continue };
        let rq = &hs.ray_queries;
        if rq.found() == 0 {
            continue;
        }
        programs += 1;
        // A lifted program (with XUMA_RT_PARITY=1: its walks and their compared queries) must
        // validate.
        if rq.lifted() > 0
            && let Some(v) = validator.as_mut()
            && let Err(e) = v.validate(&mut hs.dxil)
        {
            invalid.push(format!("{name}: {e}"));
        }
        let rq = &hs.ray_queries;
        loops.0 += rq.lifted();
        loops.1 += rq.found();
        heuristic_loops += u32::from(rq.heuristic);
        eprintln!("{name}: lifted {} of {} {:?}", rq.lifted(), rq.found(), rq.why);
        match (rq.lifted(), rq.found()) {
            (0, _) => none += 1,
            (n, m) if n == m => whole += 1,
            _ => partly += 1,
        }
        if let Some(why) = &rq.why {
            assert!(!why.contains("leaves a value of its loop in use"), "{name}: {why}");
            *reasons.entry(why.chars().take(80).collect()).or_default() += 1;
        }
    }
    eprintln!("g2smt queries, cache hits, unsat, sat, other: {:?}", super::lower::g2smt_stats());
    eprintln!("programs with traversal loops {programs}: lifted fully {whole}, partly {partly}, fell back {none}; loops lifted {} of {} ({} proven, {heuristic_loops} heuristic); validator {}; {reasons:#?}", loops.0, loops.1, loops.0 - heuristic_loops, if validator.is_some() { "loaded" } else { "absent" });
    assert!(invalid.is_empty(), "lifted programs that do not validate: {invalid:#?}");
}

/// The lift's committed hit pointer (`rayquery::hit_marker`): a triangle node's type, never the
/// walk's start, 0 or gpurt's `INVALID_NODE`, and distinct between queries from one start (the
/// merges choose their query by it), also along a chain started from another walk's marker.
#[test]
fn hit_markers_tell_a_hit_and_which_query() {
    use super::lower::rayquery::hit_marker;
    let starts = [0u32, 1, 5, 8, 16, 24, 0x18, 0xffff_ffff, 0x1234_5678, 0x0001_0018, 0xffff_fff8];
    for &start in &starts {
        let mut seen = std::collections::HashSet::new();
        for q in 0..256 {
            let m = hit_marker(start, q);
            assert_eq!(m & 7, 0, "type bits of {m:#x}");
            assert_ne!(m, start, "start {start:#x} query {q}");
            assert_ne!(m, 0);
            assert_ne!(m, u32::MAX);
            assert!(seen.insert(m), "two queries share {m:#x} from {start:#x}");
            // A chain: another walk started from this marker never gives back the chain's start.
            for q2 in (0..64).filter(|&q2| q2 != q) {
                let c = hit_marker(m, q2);
                assert_ne!(c, m);
                assert_ne!(c, start, "chain {start:#x} -> {q} -> {q2}");
            }
        }
    }
}

/// The host query's t range against the console's acceptance of a triangle hit at t (its node
/// test: `t > 0`; its boxes: clipped to [0, TMax]; its traversal: `!(t < TMin || t >= TCurrent)`),
/// for every kind of bound: NaN, infinities, signed zeros, negatives, denormals. Equal for every t
/// but the equality edges `t == 0` and `t == TMax` (the console excludes them, Vulkan includes
/// them), and the range is always a valid Vulkan one: non-negative, ordered, a finite TMin.
#[test]
fn a_ray_query_traces_the_t_range_the_console_accepts() {
    use super::lower::rayquery::host_t_range;
    let values = [
        f32::NAN,
        -f32::NAN,
        f32::NEG_INFINITY,
        -1.0e30,
        -2.5,
        -1.0e-40,
        -0.0,
        0.0,
        1.0e-40,
        1.0e-3,
        0.5,
        1.0,
        2.5,
        1.0e30,
        f32::INFINITY,
    ];
    let ts = [1.0e-40f32, 1.0e-6, 1.0e-3, 0.25, 0.5, 0.75, 1.0, 2.0, 2.5, 3.0, 1.0e20, 1.0e30, 3.0e38];
    for &tmin in &values {
        for &tmax in &values {
            let range = host_t_range(tmin.to_bits(), tmax.to_bits());
            if let Some((lo, hi)) = range {
                let (lo, hi) = (f32::from_bits(lo), f32::from_bits(hi));
                assert!(lo >= 0.0 && lo.is_finite() && hi >= lo, "{tmin} {tmax}: [{lo}, {hi}]");
                assert!(lo.is_sign_positive() && hi.is_sign_positive());
            }
            for &t in &ts {
                if t == tmax {
                    continue;
                }
                let console = t > 0.0 && t <= tmax && !(t < tmin || t >= tmax);
                let host = range.is_some_and(|(lo, hi)| f32::from_bits(lo) <= t && t <= f32::from_bits(hi));
                assert_eq!(host, console, "TMin {tmin}, TMax {tmax}, t {t}");
            }
        }
    }
    // A NaN TMax, or one not above the bound: no candidate at all.
    assert_eq!(host_t_range(0.0f32.to_bits(), f32::NAN.to_bits()), None);
    assert_eq!(host_t_range(2.0f32.to_bits(), 2.0f32.to_bits()), None);
    assert_eq!(host_t_range((-1.0f32).to_bits(), 0.0f32.to_bits()), None);
    // A NaN or negative TMin bounds nothing.
    assert_eq!(host_t_range(f32::NAN.to_bits(), 4.0f32.to_bits()), Some((0, 4.0f32.to_bits())));
    assert_eq!(host_t_range((-3.0f32).to_bits(), 4.0f32.to_bits()), Some((0, 4.0f32.to_bits())));
}
