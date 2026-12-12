//! End-to-end tests of waterfall loops over per-lane descriptors: the
//! synthetic GFX10 programs of `resource::tests` lowered to DXIL, validated
//! by `dxil.dll` when present, and run on the host GPU and WARP, each lane
//! reading the resource its own descriptor names.

use windows::Win32::Graphics::Direct3D12::*;

use super::host::{Dispatch, Host, Root, Stride, View};
use super::vkhost_tests::{Both, Vulkan, both, d3d12_on};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

/// Lowers a wave32 compute program of 32 threads with the table of views at
/// s0 (textures, or with `buffers` structured buffers of dwords, at entries
/// 0 and 1, a raw UAV at entry 2) and the table of samplers at s1, for the
/// D3D12 host and for vkback ([`both`]).
fn build(words: &[u32], buffers: bool) -> Both {
    both(|| build_for_host(words, buffers))
}

/// [`build`] for one host: the process's (or the thread's) host settings.
fn build_for_host(words: &[u32], buffers: bool) -> HostShader {
    let lowered = lower_for_host(words, buffers);
    // One access with each lane's own heap index, no wave operation (the material tracker's
    // marks, `mattrack_marks_*`, add theirs).
    // (With direct descriptors a buffer is read by address from its record: no handle at all.)
    assert_eq!(lowered.nonuniform_handles, u32::from(!(buffers && super::shader::direct_desc())));
    assert!(!lowered.wave_ops || super::shader::use_marks() != 0);
    let shader = HostShader {
        ray_queries: Default::default(),
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
        kept_per_lane: None,
        stores: 0,
        store_set: None,
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    shader
}

fn lower_for_host(words: &[u32], buffers: bool) -> lower::Lowered {
    lower_program(&program(words, buffers), Vec::new())
}

fn program(words: &[u32], buffers: bool) -> NativeProgram {
    let table = |user_data: u8| RootParam {
        root: RootType::Table,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: user_data,
    };
    let range = |kind, table_offset_dwords, dwords, stride, user_data| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride,
        dwords,
        user_data,
        slot: user_data,
    };
    let views = if buffers {
        range(ResourceType::Srv, 0, 4, 4, 0)
    } else {
        range(ResourceType::Srv, 0, 8, 0, 0)
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![table(0), table(1)],
        used: vec![
            views,
            range(ResourceType::Uav, 16, 4, 0, 0),
            range(ResourceType::Sampler, 0, 4, 0, 1),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn lower_program(native: &NativeProgram, outputs: Vec<super::container::SigElement>) -> lower::Lowered {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
    let io = io::raise(&p, native).expect("io::raise");
    lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs,
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower")
}

/// The sampler heap of these tests: one point sampler, clamped.
fn point_clamp() -> [D3D12_SAMPLER_DESC; 1] {
    [D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    }]
}

/// The user data of `shader`: both tables start at heap index 0.
fn tables_at_zero(shader: &HostShader) -> Vec<u32> {
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        // (A direct translation also asks for the view heap's title address: 0 here, the heap at
        // title address 0, where no record lies.)
        // And for the heap index of the title-memory views (its use marks' buffer lies after them):
        // the Vulkan test host answers both itself.
        let hosts = |k: u32| k == super::shader::USER_HEAP_BASE || k == super::shader::USER_HEAP_BASE + 1 || k == super::shader::USER_MEMORY_BASE;
        assert!(matches!(u.root, RootType::Table) || matches!(u.root, RootType::Other(k) if hosts(k)), "{u:?}");
        ud[u.index as usize] = 0;
    }
    ud
}

/// [`run`] on the D3D12 hosts, then on the Vulkan test host ("vulkan").
pub(super) fn run_both(shader: &Both, views: &[View]) -> Vec<(&'static str, Vec<u32>)> {
    let mut out = if d3d12_on() { run(shader, views) } else { Vec::new() };
    out.extend(run_vulkan(shader, views).map(|words| ("vulkan", words)));
    out
}

/// As [`run`], on the Vulkan test host alone (`None`: that backend is off or absent).
pub(super) fn run_vulkan(shader: &Both, views: &[View]) -> Option<Vec<u32>> {
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let vk = Vulkan::new(shader)?;
    let words = vk
        .dispatch(&Dispatch {
            roots: vec![(0, Root::Constants(tables_at_zero(shader)))],
            views,
            samplers: &point_clamp(),
            groups: [1, 1, 1],
        })
        .unwrap_or_else(|e| panic!("vulkan: dispatch failed: {e}"));
    Some(words[0].clone())
}

/// Runs `shader` with `views` at heap indices 0.. (the UAV last) on the
/// hardware GPU and on WARP (each skipped without a device) and returns,
/// per one that ran, the UAV's 32 dwords.
pub(super) fn run(shader: &HostShader, views: &[View]) -> Vec<(&'static str, Vec<u32>)> {
    let samplers = point_clamp();
    let mut out = Vec::new();
    // One GPU test at a time, with the VALU tests: in parallel on the
    // hardware adapter and WARP the test process sometimes died of an
    // access violation (7 of 24 runs of these four tests).
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        let (root, pso) = match host.compute_pipeline(shader) {
            Ok(p) => p,
            Err(e) => panic!("{label}: compute_pipeline failed: {e}"),
        };
        // Both tables start at heap index 0.
        let ud = tables_at_zero(shader);
        let words = host
            .dispatch(
                &root,
                &pso,
                &Dispatch {
                    roots: vec![(0, Root::Constants(ud))],
                    views,
                    samplers: &samplers,
                    groups: [1, 1, 1],
                },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        out.push((label, words[0].clone()));
    }
    out
}

/// The red channel each lane sampled from two 1x1 textures, red 1.0 at
/// heap index 0 and 2.0 at 1.
fn sampled(shader: &Both) -> Vec<(&'static str, Vec<f32>)> {
    let first = [[1.0f32, 0.0, 0.0, 1.0]];
    let second = [[2.0f32, 0.0, 0.0, 1.0]];
    let views = [
        View::Texture(1, 1, &first),
        View::Texture(1, 1, &second),
        View::RawUav(32),
    ];
    run_both(shader, &views)
        .into_iter()
        .map(|(label, words)| (label, words.into_iter().map(f32::from_bits).collect()))
        .collect()
}

#[test]
fn lanes_sample_the_texture_their_if_else_arm_chose() {
    use crate::resource::tests::WATERFALL_JOINED_WAVE32;
    let shader = build(WATERFALL_JOINED_WAVE32, false);
    for (label, red) in sampled(&shader) {
        // Lanes below 16 took the first texture, the others the second.
        let want: Vec<f32> = (0..32).map(|l| if l < 16 { 1.0 } else { 2.0 }).collect();
        assert_eq!(red, want, "{label}");
    }
}

#[test]
fn lanes_sample_the_texture_their_arm_loaded_or_picked() {
    use crate::resource::tests::WATERFALL_JOINED_MIXED_WAVE32;
    let shader = build(WATERFALL_JOINED_MIXED_WAVE32, false);
    for (label, red) in sampled(&shader) {
        // Lanes below 16 loaded entry (lane & 1); of the others, lanes
        // below 24 picked the first, the rest the second.
        let want: Vec<f32> = (0..32)
            .map(|l| match l {
                0..16 => [1.0, 2.0][l & 1],
                16..24 => 1.0,
                _ => 2.0,
            })
            .collect();
        assert_eq!(red, want, "{label}");
    }
}

#[test]
fn lanes_load_from_the_buffer_their_nested_arms_chose() {
    use crate::resource::tests::WATERFALL_JOINED_BUFFER_WAVE32;
    let shader = build(WATERFALL_JOINED_BUFFER_WAVE32, true);
    let first: Vec<u32> = (0..32).map(|i| 100 + i).collect();
    let second: Vec<u32> = (0..32).map(|i| 200 + i).collect();
    let views = [
        View::Buffer {
            data: &first,
            stride: Stride::Structured(4),
        },
        View::Buffer {
            data: &second,
            stride: Stride::Structured(4),
        },
        View::RawUav(32),
    ];
    for (label, got) in run_both(&shader, &views) {
        // Dword `lane` of the first buffer below 16, of the second from 16
        // to 23; lanes from 24 on load and store nothing.
        let want: Vec<u32> = (0..32)
            .map(|l| match l {
                0..16 => 100 + l,
                16..24 => 200 + l,
                _ => 0,
            })
            .collect();
        assert_eq!(got, want, "{label}");
    }
}

#[test]
fn lanes_sample_the_entry_their_offset_names_in_the_console_waterfall() {
    use crate::resource::tests::WATERFALL_INDEXED_WAVE32;
    let shader = build(WATERFALL_INDEXED_WAVE32, false);
    let results = sampled(&shader);
    assert!(!results.is_empty());
    for (label, red) in results {
        // Even lanes hold entry 0's offset, odd lanes entry 1's.
        let want: Vec<f32> = (0..32).map(|l| [1.0, 2.0][l & 1]).collect();
        assert_eq!(red, want, "{label}");
    }
}

/// Whether `shader` asks the host for the view heap's title address: it reads slot records
/// itself (pass B, direct descriptors).
fn reads_records(shader: &HostShader) -> bool {
    shader.user_data.iter().any(|u| u.root == RootType::Other(super::shader::USER_HEAP_BASE))
}

/// Pass B (direct descriptors): a descriptor each lane has its own of is found through each
/// lane's own record (until 2026-12-07 a per-lane descriptor kept the title's slot index, which
/// the host no longer writes for a view-table entry). Here title memory holds no record at the
/// slots (zeros), so every lane keeps its slot's own descriptor: the record read runs on the GPU
/// in each lane, bounded to the title window, and the picture is the one without direct mode.
#[test]
fn direct_lanes_read_their_own_record_and_keep_a_slot_that_holds_none() {
    use crate::resource::tests::WATERFALL_INDEXED_WAVE32;
    let classic = build(WATERFALL_INDEXED_WAVE32, false);
    assert!(!reads_records(&classic.d3d12) && classic.vulkan.as_ref().is_ok_and(|s| !reads_records(s)), "without direct mode no shader reads a record");
    super::shader::DIRECT_DESC_HERE.set(Some(true));
    let direct = build(WATERFALL_INDEXED_WAVE32, false);
    super::shader::DIRECT_DESC_HERE.set(None);
    assert!(reads_records(&direct.d3d12), "a per-lane descriptor load does not read its record in direct mode");
    assert!(direct.vulkan.as_ref().is_ok_and(reads_records), "vkback's lowering: {:?}", direct.vulkan.as_ref().err());
    let first = [[1.0f32, 0.0, 0.0, 1.0]];
    let second = [[2.0f32, 0.0, 0.0, 1.0]];
    let views = [View::Texture(1, 1, &first), View::Texture(1, 1, &second), View::RawUav(32)];
    // The results' buffer is written by address (item 2): its slot (the table's third entry)
    // holds the record of a raw view of placed memory, where the test host puts the buffer.
    let out = [u32::from_le_bytes(*b"vVIE"), 0x80_0000, 2 << 30 | 2 << 8];
    let raw = [0u32, 0, 128, 1];
    let memory: Vec<(u64, &[u32])> = vec![(64, &out[..]), ((1u64 << 40) + u64::from(super::shader::VIEW_SHAPES + 32), &raw[..])];
    let ran = {
        let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        Vulkan::new(&direct).map(|vk| {
            let d = Dispatch { roots: vec![(0, Root::Constants(tables_at_zero(&direct)))], views: &views, samplers: &point_clamp(), groups: [1, 1, 1] };
            vk.dispatch_at(&d, &memory, 0).unwrap_or_else(|e| panic!("vulkan: dispatch failed: {e}"))[0].clone()
        })
    };
    if let Some(words) = ran {
        let red: Vec<f32> = words.into_iter().map(f32::from_bits).collect();
        // Even lanes hold entry 0's offset, odd lanes entry 1's.
        let want: Vec<f32> = (0..32).map(|l| [1.0, 2.0][l & 1]).collect();
        assert_eq!(red, want, "vulkan, direct");
    }
}

#[test]
fn lanes_sample_their_own_texture_in_a_waterfall_narrowed_by_v_cmpx() {
    use crate::resource::tests::cmpx_waterfall;
    // Lanes below 16 hold the first descriptor, the others the second.
    let want: Vec<f32> = (0..32).map(|l| if l < 16 { 1.0 } else { 2.0 }).collect();
    for folded in [false, true] {
        let shader = build(&cmpx_waterfall(false, folded), false);
        let results = sampled(&shader);
        assert!(!results.is_empty());
        for (label, red) in results {
            assert_eq!(red, want, "{label}, folded {folded}");
        }
    }
}

#[test]
fn immediate_sampler_chosen_by_control_flow() {
    let s_mov_lit = |dst: u8, lit: u32| [0xBE80_03FF | (dst as u32) << 16, lit];
    let s_mov_zero = |dst: u8| 0xBE80_0380 | (dst as u32) << 16;
    let s_load_x8 = |dst: u8, base: u8| [0x3D << 26 | 0x03 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25];
    let s_load_x4_off = |dst: u8, base: u8, off: u32| [0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1), 125 << 25 | off];
    // image_sample_lz v4, v[2:3], s[8:15], s[16:19] dmask:0x1 dim:SQ_RSRC_IMG_2D
    let image_sample_lz: [u32; 2] = [
        0x3C << 26 | 0x21 << 18 | 1 << 8 | 1 << 3, // dmask=1, dim=2D(1)
        (16u32 >> 2) << 21 | (8u32 >> 2) << 16 | 4 << 8 | 2,
    ];
    // buffer_store_dword v4, off, s[20:23], 0
    let buf_store: [u32; 2] = [0x38 << 26 | 0x1C << 18, 0x80 << 24 | (20u32 >> 2) << 16 | 4 << 8];

    // Two distinct valid immediate sampler descriptors (different wrap/filter bits).
    let samp_a: [u32; 4] = [0x0000_0092, 0x00C0_0000, 0x1850_0000, 0];
    let samp_b: [u32; 4] = [0x0000_0092, 0x00C0_0000, 0x1850_0001, 0];

    for (case_name, alt) in [("same_sampler", samp_a), ("different_samplers", samp_b)] {
        let mut words = Vec::new();
        // s[2:3] = view table base (s0, 0).
        words.push(0xBE80_0300 | (2 << 16)); // s_mov_b32 s2, s0
        words.push(s_mov_zero(3));
        words.extend_from_slice(&s_load_x8(8, 2)); // s[8:15] = texture SRV (offset 0)
        words.extend_from_slice(&s_load_x4_off(20, 2, 64)); // s[20:23] = raw UAV (offset 16 dwords = 64B)
        // v2 = 0.5, v3 = 0.5 (sample coordinates).
        words.push(0x7E00_02F0 | (2 << 17)); // v_mov_b32 v2, 0.5
        words.push(0x7E00_02F0 | (3 << 17)); // v_mov_b32 v3, 0.5
        // s_cmp_eq_u32 s1, 0; s_cbranch_scc0 else_arm
        words.push(0xBF00_8001); // s_cmp_eq_u32 s1, 0 (const 128)
        let br_else = words.len();
        words.push(0); // placeholder s_cbranch_scc0
        // then arm: load samp_a into s[16:19]
        for (i, &w) in samp_a.iter().enumerate() {
            words.extend_from_slice(&s_mov_lit(16 + i as u8, w));
        }
        let br_join = words.len();
        words.push(0); // placeholder s_branch
        let else_pc = words.len();
        // else arm: load alt into s[16:19]
        for (i, &w) in alt.iter().enumerate() {
            words.extend_from_slice(&s_mov_lit(16 + i as u8, w));
        }
        let join_pc = words.len();
        words[br_else] = 0xBF84_0000 | ((else_pc - br_else - 1) as u32 & 0xFFFF);
        words[br_join] = 0xBF82_0000 | ((join_pc - br_join - 1) as u32 & 0xFFFF);
        words.extend_from_slice(&image_sample_lz);
        words.extend_from_slice(&buf_store);
        words.push(0xBF81_0000); // s_endpgm

        let make = || {
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                RootParam {
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 0,
                    slot: 0,
                },
                RootParam {
                    root: RootType::Constants,
                    table_offset_dwords: 0,
                    sgprs: 1,
                    base_register: 0,
                    user_data: 1,
                    slot: 1,
                },
            ],
            used: vec![
                UsedResource {
                    kind: ResourceType::Srv,
                    root: RootType::Table,
                    table_offset_dwords: 0,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 8,
                    user_data: 0,
                    slot: 0,
                },
                UsedResource {
                    kind: ResourceType::Uav,
                    root: RootType::Table,
                    table_offset_dwords: 16,
                    lower_bound: 0,
                    stride: 0,
                    dwords: 4,
                    user_data: 0,
                    slot: 0,
                },
            ],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 2 << 1,
                threads: [1, 1, 1],
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };

        let p = ir::build(&native.code, false, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        let io = io::raise(&p, &native).expect("io::raise");
        let lowered = lower::lower(&lower::Parts {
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
        .unwrap_or_else(|e| panic!("{case_name}: lower failed: {e}"));

        let static_samplers = lowered
            .samplers
            .iter()
            .map(|&w| super::StaticSampler::from_words(w))
            .collect();
        let shader = HostShader {
            ray_queries: Default::default(),
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers,
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: Vec::new(),
            kept_per_lane: None,
            stores: 0,
            store_set: None,
        };
        if let Ok(mut v) =
            validator::Validator::load(validator::Validator::default_path().as_deref())
        {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
        };
        let shader = both(make);
        let user = |branch: u32| {
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Table, 0) => 0,
                    (RootType::Constants, 1) => branch,
                    other => panic!("unexpected user data {other:?}"),
                };
            }
            ud
        };
        let texels = [[1.0f32, 0.0, 0.0, 1.0]];
        let views = [View::Texture(1, 1, &texels), View::Texture(1, 1, &texels), View::RawUav(1)];

        let _one = super::valu_tests::ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (label, warp) in [("hardware", false), ("warp", true)].into_iter().filter(|_| d3d12_on()) {
            let Ok(host) = Host::new(warp) else {
                continue;
            };
            let (root, pso) = host
                .compute_pipeline(&shader.d3d12)
                .unwrap_or_else(|e| panic!("{case_name}/{label}: compute_pipeline failed: {e}"));
            for branch in [0u32, 1u32] {
                let out = host
                    .dispatch(
                        &root,
                        &pso,
                        &Dispatch {
                            roots: vec![(0, Root::Constants(user(branch)))],
                            views: &views,
                            samplers: &[],
                            groups: [1, 1, 1],
                        },
                    )
                    .unwrap_or_else(|e| panic!("{case_name}/{label}: dispatch failed: {e}"));
                let got = f32::from_bits(out[0][0]);
                assert_eq!(got, 1.0, "{case_name}/{label} branch={branch}");
            }
        }
        if let Some(vk) = Vulkan::new(&shader) {
            for branch in [0u32, 1u32] {
                let out = vk
                    .dispatch(&Dispatch { roots: vec![(0, Root::Constants(user(branch)))], views: &views, samplers: &[], groups: [1, 1, 1] })
                    .unwrap_or_else(|e| panic!("{case_name}/vulkan: dispatch failed: {e}"));
                assert_eq!(f32::from_bits(out[0][0]), 1.0, "{case_name}/vulkan branch={branch}");
            }
        }
    }
}

/// Material tracker level 3 (docs/xuma/material-tracker.md section 8), on the Vulkan test host: a
/// program translated with `XUMA_MATTRACK_SPV` at `level` (for this thread), run with the views of
/// [`sampled`] (textures at heap indices 0 and 1, the UAV at 2) and the watch on `watch`. Both
/// tables at heap index 0, as [`tables_at_zero`] (which refuses the mark's host word).
fn marks(words: &[u32], buffers: bool, level: u8, watch: u32, views: &[View]) -> Option<(Vec<u32>, u32, u32)> {
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            super::shader::MATTRACK_HERE.set(None);
            super::shader::RENDER_CORE_HERE.set(None);
        }
    }
    super::shader::MATTRACK_HERE.set(Some(level));
    super::shader::RENDER_CORE_HERE.set(Some(false));
    let off = Off;
    let shader = build(words, buffers);
    drop(off);
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let vk = Vulkan::new(&shader)?;
    let d = Dispatch { roots: vec![(0, Root::Constants(vec![0; shader.d3d12.user_data_dwords().max(1) as usize]))], views, samplers: &point_clamp(), groups: [1, 1, 1] };
    Some(vk.dispatch_marks(&d, watch).unwrap_or_else(|e| panic!("vulkan: dispatch failed: {e}")))
}

fn two_textures<R>(f: impl FnOnce(&[View]) -> R) -> R {
    let first = [[1.0f32, 0.0, 0.0, 1.0]];
    let second = [[2.0f32, 0.0, 0.0, 1.0]];
    f(&[View::Texture(1, 1, &first), View::Texture(1, 1, &second), View::RawUav(32)])
}

/// Texel reads with an index per lane (if/else arms, per-lane offsets, a waterfall narrowed by
/// v_cmpx: guarded lanes) mark exactly the two slots the lanes sampled.
#[test]
fn mattrack_marks_the_slots_texel_reads_used() {
    use crate::resource::tests::{WATERFALL_INDEXED_WAVE32, WATERFALL_JOINED_WAVE32, cmpx_waterfall};
    for (name, words) in [("joined", WATERFALL_JOINED_WAVE32.to_vec()), ("indexed", WATERFALL_INDEXED_WAVE32.to_vec()), ("cmpx", cmpx_waterfall(false, false))] {
        let Some((sampled, hits, _)) = two_textures(|v| marks(&words, false, 1, u32::MAX, v)) else {
            eprintln!("no Vulkan test host: mattrack marks not checked");
            return;
        };
        assert_eq!(sampled, vec![0, 1], "{name}");
        assert_eq!(hits, 0, "{name}: level 1 has no watch");
    }
}

/// Pass B item 2 (direct descriptors): buffer loads each lane makes through the descriptor its
/// own arm chose, and the store of their results, by address from the slots' records (views of
/// placed memory): no host descriptor is read. The lanes' picture is the one of
/// `lanes_load_from_the_buffer_their_nested_arms_chose`.
#[test]
fn direct_lanes_load_and_store_by_address_through_the_view_their_arm_chose() {
    use crate::resource::tests::WATERFALL_JOINED_BUFFER_WAVE32;
    use super::shader::VIEW_SHAPES;
    super::shader::DIRECT_DESC_HERE.set(Some(true));
    let shader = build(WATERFALL_JOINED_BUFFER_WAVE32, true);
    super::shader::DIRECT_DESC_HERE.set(None);
    let first: Vec<u32> = (0..32).map(|i| 100 + i).collect();
    let second: Vec<u32> = (0..32).map(|i| 200 + i).collect();
    let views = [
        View::Buffer { data: &first, stride: Stride::Structured(4) },
        View::Buffer { data: &second, stride: Stride::Structured(4) },
        View::RawUav(32),
    ];
    // Where the test host puts the views' bytes in title memory (each on 256 bytes from 8 MiB).
    let tag = u32::from_le_bytes(*b"vVIE");
    let placed = |address: u32, shape: u32| [tag, address, 2 << 30 | shape << 8];
    let (a, b, out) = (placed(0x80_0000, 1), placed(0x80_0100, 1), placed(0x80_0200, 2));
    // Shape 1: a structured view of 32 dwords (stride 4); shape 2: a raw view of 32 dwords.
    let (structured, raw) = ([0u32, 0, 128, 4], [0u32, 0, 128, 1]);
    let table_at = |byte: u32| (1u64 << 40) + u64::from(byte);
    let memory: Vec<(u64, &[u32])> = vec![(0, &a[..]), (32, &b[..]), (64, &out[..]), (table_at(VIEW_SHAPES + 16), &structured[..]), (table_at(VIEW_SHAPES + 32), &raw[..])];
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let Some(vk) = Vulkan::new(&shader) else {
        eprintln!("no Vulkan test host: buffers by address per lane not checked");
        return;
    };
    let d = Dispatch { roots: vec![(0, Root::Constants(tables_at_zero(&shader)))], views: &views, samplers: &point_clamp(), groups: [1, 1, 1] };
    let got = vk.dispatch_at(&d, &memory, 0).unwrap_or_else(|e| panic!("vulkan: dispatch failed: {e}"));
    // Dword `lane` of the first buffer below 16, of the second from 16 to 23; lanes from 24 on
    // load and store nothing.
    let want: Vec<u32> = (0..32)
        .map(|l| match l {
            0..16 => 100 + l,
            16..24 => 200 + l,
            _ => 0,
        })
        .collect();
    assert_eq!(got[0], want, "vulkan, direct");
    // With no record at the slots there is no view: nothing is loaded, nothing stored.
    let got = vk.dispatch_at(&d, &[], 0).unwrap_or_else(|e| panic!("vulkan: dispatch failed: {e}"));
    assert_eq!(got[0], vec![0u32; 32], "vulkan, direct, no records");
}

/// The two samples share a descriptor. The export keeps both results live.
const REPEATED_TEXEL_READS: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xBE86_0301, // s_mov_b32 s6, s1
    0xBE87_0380, // s_mov_b32 s7, 0
    0xF408_0203, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[6:7], 0
    0xF40C_0302, 0xFA00_0000, // s_load_dwordx8 s[12:19], s[4:5], 0
    0x7E04_0380, // v_mov_b32 v2, 0
    0x7E06_0380, // v_mov_b32 v3, 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF09C_0F08, 0x0043_0C02, // image_sample_lz v[12:15], v[2:3], s[12:19], s[8:11]
    0xBF82_0000, // s_branch to the next instruction
    0x7E04_02F2, // v_mov_b32 v2, 1.0
    0xF09C_0F08, 0x0043_1002, // image_sample_lz v[16:19], v[2:3], s[12:19], s[8:11]
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xF800_180F, 0x100C_100C, // exp mrt0 v12, v16, v12, v16 done vm
    0xBF81_0000, // s_endpgm
];

/// A raw buffer read in a loop's body, its descriptor loaded there too (as the console's
/// compiler places a descriptor load next to its use): the body is a block of its own.
const LOOPED_BUFFER_READ: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0302, 0xFA00_0040, // s_load_dwordx4 s[12:15], s[4:5], 0x40 (the UAV)
    0xBE94_0380, // s_mov_b32 s20, 0
    0xF408_0202, 0xFA00_0000, // loop: s_load_dwordx4 s[8:11], s[4:5], 0 (the SRV)
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0xF420_0404, 0xFA00_0000, // s_buffer_load_dword s16, s[8:11], 0
    0xBF8C_C07F, // s_waitcnt lgkmcnt(0)
    0x8014_8114, // s_add_u32 s20, s20, 1
    0xBF0A_8214, // s_cmp_lt_u32 s20, 2
    0xBF85_FFF7, // s_cbranch_scc1 loop
    0x7E02_0210, // v_mov_b32 v1, s16
    0xE070_0000, 0x8003_0100, // buffer_store_dword v1, s[12:15], 0
    0xBF81_0000, // s_endpgm
];

fn repeated_texel_reads(render_core: bool) -> (Vec<u8>, super::bitcode::census::Census) {
    texel_reads(REPEATED_TEXEL_READS, render_core)
}

fn texel_reads(words: &[u32], render_core: bool) -> (Vec<u8>, super::bitcode::census::Census) {
    use super::shader::{DIRECT_DESC_HERE, MATTRACK_HERE, RENDER_CORE_HERE};

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            DIRECT_DESC_HERE.set(None);
            MATTRACK_HERE.set(None);
            RENDER_CORE_HERE.set(None);
        }
    }

    DIRECT_DESC_HERE.set(Some(true));
    MATTRACK_HERE.set(Some(0));
    RENDER_CORE_HERE.set(Some(render_core));
    let _reset = Reset;
    let fingerprint = lower::with_vkback_host(super::translation_fingerprint);
    let census = super::bitcode::census::capture(|| {
        lower::with_vkback_host(|| {
            let mut native = program(words, false);
            native.stage = HwStage::Ps;
            native.io = StageIo::Ps {
                inputs: Vec::new(),
                input_addr: 0,
                db_shader_control: 0,
                patches: Vec::new(),
            };
            native.used.retain(|r| r.kind != ResourceType::Uav);
            let target = super::container::SigElement {
                name: "SV_Target".into(),
                index: 0,
                kind: 16,
                comp: 9,
                interp: 0,
                row: Some(0),
                col: 0,
                cols: 4,
                usage: 15,
                half: false,
            };
            lower_program(&native, vec![target]).dxil
        })
    });
    (fingerprint, census)
}

fn instruction_count(census: &super::bitcode::census::Census, kind: &str) -> u32 {
    let index = super::bitcode::census::KINDS.iter().position(|&name| name == kind).unwrap();
    census.counts[index]
}

#[test]
fn the_render_core_profile_has_no_descriptor_atomics() {
    let (render, unmarked) = repeated_texel_reads(true);
    let (vkback, marked) = repeated_texel_reads(false);
    assert_ne!(render, vkback);
    assert_eq!(instruction_count(&unmarked, "texture_read"), 2);
    assert_eq!(instruction_count(&marked, "texture_read"), 2);
    assert_eq!(instruction_count(&unmarked, "atomic"), 0);
    assert_eq!(instruction_count(&marked, "atomic"), 2);
}

#[test]
fn two_texel_reads_of_one_descriptor_share_the_placed_lookup() {
    let (_, census) = repeated_texel_reads(true);
    assert_eq!(instruction_count(&census, "texture_read"), 2);
    assert_eq!(instruction_count(&census, "placed_probes"), super::shader::PLACED_PROBES);
}

/// A table's descriptor at a fixed place is looked up once, in the entry block, whatever block
/// reads it: every block follows the entry, so every read of it (in sibling branches too, where
/// none dominates another) shares that one lookup. Before translator 17 the lookup was made in
/// the block of the read, and again in each block no earlier read dominated.
#[test]
fn a_fixed_table_descriptor_is_looked_up_in_the_entry_block() {
    use super::shader::{DIRECT_DESC_HERE, MATTRACK_HERE, RENDER_CORE_HERE};
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            DIRECT_DESC_HERE.set(None);
            MATTRACK_HERE.set(None);
            RENDER_CORE_HERE.set(None);
        }
    }
    DIRECT_DESC_HERE.set(Some(true));
    MATTRACK_HERE.set(Some(0));
    RENDER_CORE_HERE.set(Some(true));
    let _reset = Reset;
    let census = super::bitcode::census::capture(|| lower::with_vkback_host(|| lower_for_host(LOOPED_BUFFER_READ, true).dxil));
    assert!(instruction_count(&census, "blocks") > 1, "the loop's body is a block of its own");
    assert!(instruction_count(&census, "buffer_load") > 0);
    assert_eq!(instruction_count(&census, "descriptor_reads_late"), 0);
}

/// Contract C9.5 (M9): where a program stores into title memory. The looped program stores
/// through the unordered buffer view at bytes 64-95 of the table in root slot 0; a program that
/// stores through an address it computes (`global_store`) stores anywhere.
#[test]
fn store_sets_name_the_tables_roots_and_addresses_stored_through() {
    let set = |words: &[u32]| {
        let native = program(words, true);
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        super::stores::set_of(&native, &p, &res)
    };
    let looped = set(LOOPED_BUFFER_READ);
    assert_eq!(looped, super::stores::StoreSet { roots: vec![], tables: vec![(0, 64, Some(96))], address: false });
    assert_eq!(super::stores::meta_json(&looped), ",\"stores\":{\"roots\":[],\"tables\":[[0,64,96]],\"address\":false}");
    // A raw view the program builds over the root descriptor of slot 3 (s2:s3), as the title's
    // mesh shaders do over theirs: the root is stored through, unbounded.
    // dword 3 `word3`, num_records 256, soffset operand code `soffset`.
    let root = |word3: u32, soffset: u32| {
        let words: &[u32] = &[
            0xBE88_0302, // s_mov_b32 s8, s2
            0xBE89_0303, // s_mov_b32 s9, s3
            0xBE8A_03FF, 0x100, // s_mov_b32 s10, 256
            0xBE8B_03FF, word3, // s_mov_b32 s11, word3
            0x7E02_0280, // v_mov_b32 v1, 0
            0x7E00_0280, // v_mov_b32 v0, 0
            0xE070_1000, 0x0002_0100 | soffset << 24, // buffer_store_dword v1, v0, s[8:11], soffset offen
            0xBF81_0000, // s_endpgm
        ];
        let mut native = program(words, true);
        native.layout = vec![RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 0, slot: 0 }, RootParam { root: RootType::Descriptor, table_offset_dwords: 0, sgprs: 2, base_register: 0, user_data: 2, slot: 3 }];
        native.used = vec![UsedResource { kind: ResourceType::Uav, root: RootType::Descriptor, table_offset_dwords: 0, lower_bound: 0, stride: 1, dwords: 4, user_data: 2, slot: 3 }];
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("track");
        super::stores::set_of(&native, &p, &res)
    };
    assert_eq!(root(0x1101_4FAC, 0x80), super::stores::StoreSet { roots: vec![(3, None)], tables: vec![], address: false });
    // OOB_SELECT 3 (raw): the console writes only bytes [0, num_records) of the view, soffset
    // added after the check: bytes [soffset, soffset + num_records) from the root's address.
    assert_eq!(root(0x3101_4FAC, 0x80).roots, vec![(3, Some((0, 256)))]);
    assert_eq!(root(0x3101_4FAC, 0x84).roots, vec![(3, Some((4, 260)))], "an inline soffset of 4");
    // soffset in an SGPR (s5): known only at run time.
    assert_eq!(root(0x3101_4FAC, 0x05).roots, vec![(3, None)]);
    let none = set(&[0xBF81_0000]);
    assert_eq!(none, super::stores::StoreSet::default());
    assert_eq!(super::stores::meta_json(&none), ",\"stores\":{\"roots\":[],\"tables\":[],\"address\":false}");
    let rows = super::stores::meta_json(&super::stores::StoreSet { roots: vec![(3, None), (4, Some((0, 64)))], tables: vec![(1, 0, None)], address: true });
    assert_eq!(rows, ",\"stores\":{\"roots\":[[3,null,null],[4,0,64]],\"tables\":[[1,0,null]],\"address\":true}");
}

/// Pass B item 4, the use bit: with direct descriptors a texel read marks the host index its
/// descriptor was read at, with the material tracker's switch off. Here no record lies at the
/// slots, so the indices are the title's slots; a view-table entry's own index has its bit in the
/// same bitmap (2^21 bits).
#[test]
fn direct_texel_reads_mark_the_host_index_they_used() {
    use crate::resource::tests::WATERFALL_INDEXED_WAVE32;
    struct Off;
    impl Drop for Off {
        fn drop(&mut self) {
            super::shader::DIRECT_DESC_HERE.set(None);
        }
    }
    super::shader::DIRECT_DESC_HERE.set(Some(true));
    let off = Off;
    let got = two_textures(|v| marks(WATERFALL_INDEXED_WAVE32, false, 0, u32::MAX, v));
    drop(off);
    let Some((sampled, hits, _)) = got else {
        eprintln!("no Vulkan test host: the use marks of direct descriptors not checked");
        return;
    };
    assert_eq!(sampled, vec![0, 1]);
    assert_eq!(hits, 0, "no watch without the tracker's level 2");
    // Without direct descriptors and without the tracker nothing is marked.
    let Some((sampled, _, _)) = two_textures(|v| marks(WATERFALL_INDEXED_WAVE32, false, 0, u32::MAX, v)) else { return };
    assert!(sampled.is_empty(), "{sampled:?}");
}

/// Buffer loads are not texel reads: nothing is marked.
#[test]
fn mattrack_leaves_buffer_loads_unmarked() {
    use crate::resource::tests::WATERFALL_JOINED_BUFFER_WAVE32;
    let first: Vec<u32> = (0..32).map(|i| 100 + i).collect();
    let second: Vec<u32> = (0..32).map(|i| 200 + i).collect();
    let views = [View::Buffer { data: &first, stride: Stride::Structured(4) }, View::Buffer { data: &second, stride: Stride::Structured(4) }, View::RawUav(32)];
    let Some((sampled, _, _)) = marks(WATERFALL_JOINED_BUFFER_WAVE32, true, 1, u32::MAX, &views) else { return };
    assert!(sampled.is_empty(), "{sampled:?}");
}

/// Level 2: the watched slot counts the marking lanes that read it and keeps the shader's id; a
/// slot nothing reads counts none.
#[test]
fn mattrack_watch_counts_hits_on_its_slot() {
    use crate::resource::tests::WATERFALL_JOINED_WAVE32;
    let Some((sampled, hits, shader)) = two_textures(|v| marks(WATERFALL_JOINED_WAVE32, false, 2, 1, v)) else { return };
    assert_eq!(sampled, vec![0, 1]);
    assert!(hits >= 1, "hits {hits}");
    assert_eq!(shader, super::container_id());
    let Some((_, hits, _)) = two_textures(|v| marks(WATERFALL_JOINED_WAVE32, false, 2, 5, v)) else { return };
    assert_eq!(hits, 0);
}
