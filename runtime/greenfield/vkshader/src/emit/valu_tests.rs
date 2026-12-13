//! End-to-end tests of synthetic GFX10 VALU shaders lowered to DXIL, validated
//! by `dxil.dll` when present, and executed on the host GPU and WARP.
//!
//! Covers RDNA2 hardware semantics that differ from naive DXIL lowering:
//! `v_med3_f32`/`v_med3_f16` with NaN operands, `v_fract_f32`/`v_fract_f16`
//! near `1.0`, turn-range reduction for `v_sin_*`/`v_cos_*`, and the LDS
//! float atomics `ds_min_f32`/`ds_max_f32`.

use super::host::{Dispatch, Host, Root, View};
use super::vkhost_tests::{Both, Vulkan, both, d3d12_on};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// SOP1 `s_mov_b32 sdst, src0`.
const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

/// SOP2 `op sdst, src0, src1`.
const fn sop2(op: u8, sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000
        | (op as u32 & 0x7F) << 23
        | (sdst as u32 & 0x7F) << 16
        | (src1 as u32) << 8
        | src0 as u32
}

/// SOPK `op sdst, simm16`; the compares read `sdst` as their operand.
const fn sopk(op: u8, sdst: u8, simm16: u16) -> u32 {
    0xB000_0000 | (op as u32 & 0x1F) << 23 | (sdst as u32 & 0x7F) << 16 | simm16 as u32
}

/// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0` (soffset = null).
const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

/// VOP1 `op vdst, src0` (`src0`: 0..105 = SGPR, 256..511 = VGPR).
const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// VOP1 SDWA `op_sdwa vdst, vsrc0 dst_sel dst_unused src0_sel`.
const fn vop1_sdwa(
    op: u16,
    vdst: u8,
    vsrc0: u8,
    dst_sel: u8,
    dst_unused: u8,
    src0_sel: u8,
) -> [u32; 2] {
    [
        vop1(op, vdst, 0xF9),
        vsrc0 as u32
            | (dst_sel as u32 & 7) << 8
            | (dst_unused as u32 & 3) << 11
            | (src0_sel as u32 & 7) << 16,
    ]
}

/// VOP2 SDWA `op_sdwa vdst, vsrc0, vsrc1 dst_sel dst_unused src0_sel src1_sel`.
const fn vop2_sdwa(
    op: u8,
    vdst: u8,
    vsrc0: u8,
    vsrc1: u8,
    dst: (u8, u8),
    src_sel: [u8; 2],
) -> [u32; 2] {
    [
        (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | 0xF9,
        vsrc0 as u32
            | (dst.0 as u32 & 7) << 8
            | (dst.1 as u32 & 3) << 11
            | (src_sel[0] as u32 & 7) << 16
            | (src_sel[1] as u32 & 7) << 24,
    ]
}

/// VOP3 `op vdst, src0, src1, src2` (no modifiers).
const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    vop3_mod(op, vdst, src0, src1, src2, 0, 0, 0, false)
}

/// VOP3 `op vdst, src0, src1, src2` with explicit `abs`, `neg`, `omod`, `clamp`.
#[allow(clippy::too_many_arguments)]
const fn vop3_mod(
    op: u16,
    vdst: u8,
    src0: u16,
    src1: u16,
    src2: u16,
    abs: u8,
    neg: u8,
    omod: u8,
    clamp: bool,
) -> [u32; 2] {
    [
        0x35 << 26
            | (op as u32 & 0x3FF) << 16
            | (clamp as u32) << 15
            | (abs as u32 & 7) << 8
            | vdst as u32,
        (neg as u32 & 7) << 29
            | (omod as u32 & 3) << 27
            | (src0 as u32 & 0x1FF)
            | (src1 as u32 & 0x1FF) << 9
            | (src2 as u32 & 0x1FF) << 18,
    ]
}

/// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0 offset:byte_off`.
const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

const fn sgpr(n: u8) -> u16 {
    n as u16
}

const fn vgpr(n: u8) -> u16 {
    256 + n as u16
}

/// Builds and lowers a 1-thread synthetic RDNA2 compute shader that receives
/// 4 dwords of root constants in `s0..s3`, runs `body` (leaving its result in
/// `v0`), and stores `v0` to dword 0 of the raw UAV at heap index 0.
fn build_valu_cs(body: &[u32]) -> Both {
    build_cs(body, 1, 0)
}

/// [`build_valu_cs`] with `threads` threads in x (thread index in `v0`
/// on entry, before `body`) and `lds_bytes` of LDS (a multiple of 512),
/// lowered for the D3D12 host and for vkback ([`both`]).
fn build_cs(body: &[u32], threads: u32, lds_bytes: u32) -> Both {
    both(|| lower_cs(body, threads, lds_bytes))
}

/// [`build_cs`] for one host: the process's (or the thread's) host settings.
fn lower_cs(body: &[u32], threads: u32, lds_bytes: u32) -> HostShader {
    let mut words = Vec::new();
    // s[4:5] = descriptor table address (heap index 0 -> byte offset 0).
    words.push(s_mov_b32(5, 0x80)); // inline constant 0
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    // Copy root constants s0..s3 into v1..v4 so VALU instructions operate on
    // VGPRs just as they do in real shaders.
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, sgpr(i))); // v_mov_b32
    }
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: (5 << 1) | ((lds_bytes / 512) << 15), // 5 user SGPRs: s0..s4
            threads: [threads, 1, 1],
        }),
        code,
    };

    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res =
        resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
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
    .expect("lower");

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
        root_indexed_views: res.root_indexed_views,
        kept_per_lane: None,
        stores: 0,
    };

    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        let ours = copy[4..20].to_vec();
        v.validate(&mut copy).expect("DXIL validation failed");
        assert_eq!(copy[4..20], ours[..], "container hash mismatch");
    }

    shader
}

/// One GPU test at a time. With these tests on the hardware adapter and WARP
/// from several test threads at once, now and then none of their dispatches
/// ever completes and the test binary hangs; and two GPU tests at once on
/// WARP can end the test process with an access violation. Other GPU test
/// modules take this lock too.
pub(super) static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runs `shader` on every available SM 6.6 host (hardware GPU and WARP) and
/// on the Vulkan test host ("vulkan") for each 4-dword input set and invokes
/// `check(backend, case_index, inputs, result_dword)`.
fn run_cases(
    shader: &Both,
    cases: &[[u32; 4]],
    check: impl FnMut(&str, usize, [u32; 4], u32),
) {
    run_cases_on(shader, cases, &[("hardware", false), ("warp", true)], check);
}

fn run_cases_on(
    shader: &Both,
    cases: &[[u32; 4]],
    devices: &[(&str, bool)],
    mut check: impl FnMut(&str, usize, [u32; 4], u32),
) {
    run_buffer_cases_on(shader, cases, devices, 1, |label, i, inputs, out| {
        check(label, i, inputs, out[0]);
    });
}

/// The user data of `shader` for one case: the constants `s0..s3`, the
/// table at heap index 0.
fn user_data(shader: &HostShader, inputs: [u32; 4]) -> Vec<u32> {
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        ud[u.index as usize] = match (u.root, u.slot) {
            (RootType::Constants, 0) => inputs[u.dword as usize],
            (RootType::Table, 1) => 0,
            other => panic!("unexpected user data {other:?}"),
        };
    }
    ud
}

/// Runs on `devices` (D3D12), and on the Vulkan test host where `devices`
/// has the hardware adapter (a case for WARP alone stays WARP's).
fn run_buffer_cases_on(
    shader: &Both,
    cases: &[[u32; 4]],
    devices: &[(&str, bool)],
    dwords: u32,
    mut check: impl FnMut(&str, usize, [u32; 4], &[u32]),
) {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for &(label, warp) in devices.iter().filter(|_| d3d12_on()) {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        let (root, pso) = host
            .compute_pipeline(&shader.d3d12)
            .unwrap_or_else(|e| panic!("{label}: compute_pipeline failed: {e}"));
        for (i, &inputs) in cases.iter().enumerate() {
            let ud = user_data(shader, inputs);
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(dwords)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            check(label, i, inputs, &out[0]);
        }
        ran += 1;
    }
    if devices.iter().any(|&(_, warp)| !warp)
        && let Some(vk) = Vulkan::new(shader)
    {
        for (i, &inputs) in cases.iter().enumerate() {
            let out = vk
                .dispatch(&Dispatch {
                    roots: vec![(0, Root::Constants(user_data(shader, inputs)))],
                    views: &[View::RawUav(dwords)],
                    samplers: &[],
                    groups: [1, 1, 1],
                })
                .unwrap_or_else(|e| panic!("vulkan: dispatch failed: {e}"));
            check("vulkan", i, inputs, &out[0]);
        }
        ran += 1;
    }
    if ran == 0 && devices.iter().all(|&(_, warp)| !warp) {
        // A case for the hardware adapter alone, on a machine without one.
        eprintln!("no SM 6.6 hardware device; a hardware-only case not run");
        return;
    }
    assert!(ran > 0, "no SM 6.6 device available ({devices:?})");
}

#[test]
fn signed_scalar_arithmetic_preserves_scc() {
    // Assembled with LLVM MC for gfx1030. First exercise the unchanged
    // unsigned carry path, which also runs when signed lowering fails.
    let devices = [("hardware", false)];
    let unsigned = build_valu_cs(&[
        0x8006_0100, // s_add_u32 s6, s0, s1
        0x8507_8081, // s_cselect_b32 s7, 1, 0
        0x7E0A_0206, // v_mov_b32 v5, s6
        0xE070_0004, 0x8002_0500, // buffer_store_dword v5, off, s[8:11], 0 offset:4
        0x7E00_0207, // v_mov_b32 v0, s7
    ]);
    run_buffer_cases_on(&unsigned, &[[u32::MAX, 1, 0, 0]], &devices, 2, |backend, _, _, got| {
        eprintln!("{backend}: unsigned carry control readback={got:08x?}");
        assert_eq!(got, [1, 0], "{backend}: unsigned carry and sum");
    });

    // Capture SCC after each arithmetic operation. Word 0 contains the
    // four packed flags. Words 1 through 4 contain the arithmetic results.
    let shader = build_valu_cs(&[
        0x8106_0100, // s_add_i32 s6, s0, s1
        0x8507_8081, // s_cselect_b32 s7, 1, 0
        0x7E0A_0206, // v_mov_b32 v5, s6
        0xE070_0004, 0x8002_0500, // buffer_store_dword v5, off, s[8:11], 0 offset:4
        0x8186_0100, // s_sub_i32 s6, s0, s1
        0x850C_8082, // s_cselect_b32 s12, 2, 0
        0x7E0A_0206, // v_mov_b32 v5, s6
        0xE070_0008, 0x8002_0500, // buffer_store_dword v5, off, s[8:11], 0 offset:8
        0x8807_0C07, // s_or_b32 s7, s7, s12
        0xBE86_0300, // s_mov_b32 s6, s0
        0xB786_0001, // s_addk_i32 s6, 1
        0x850C_8084, // s_cselect_b32 s12, 4, 0
        0x7E0A_0206, // v_mov_b32 v5, s6
        0xE070_000C, 0x8002_0500, // buffer_store_dword v5, off, s[8:11], 0 offset:12
        0x8807_0C07, // s_or_b32 s7, s7, s12
        0xBE86_0300, // s_mov_b32 s6, s0
        0xB786_FFFF, // s_addk_i32 s6, -1
        0x850C_8088, // s_cselect_b32 s12, 8, 0
        0x7E0A_0206, // v_mov_b32 v5, s6
        0xE070_0010, 0x8002_0500, // buffer_store_dword v5, off, s[8:11], 0 offset:16
        0x8807_0C07, // s_or_b32 s7, s7, s12
        0x7E00_0207, // v_mov_b32 v0, s7
    ]);
    let cases = [
        (i32::MAX, 1),
        (i32::MAX, -1),
        (i32::MIN, 1),
        (i32::MIN, -1),
        (i32::MAX, i32::MAX),
        (i32::MIN, i32::MIN),
        (0, i32::MIN),
        (-1, 1),
        (0, 1),
        (1, -1),
        (0, 0),
    ];
    let inputs = cases.map(|(a, b)| [a as u32, b as u32, 0, 0]);
    run_buffer_cases_on(&shader, &inputs, &devices, 5, |backend, i, _, got| {
        let (a, b) = cases[i];
        let (sum, add) = a.overflowing_add(b);
        let (difference, sub) = a.overflowing_sub(b);
        let (incremented, inc) = a.overflowing_add(1);
        let (decremented, dec) = a.overflowing_add(-1);
        let scc = u32::from(add) | u32::from(sub) << 1 | u32::from(inc) << 2 | u32::from(dec) << 3;
        let expected = [scc, sum as u32, difference as u32, incremented as u32, decremented as u32];
        eprintln!("{backend}: a={a} b={b} SCC readback={got:08x?} expected={expected:08x?}");
        assert_eq!(got, expected, "{backend}: a={a} b={b}");
    });
}

#[test]
fn scalar_quad_masks_pack_nibbles_and_set_scc() {
    let pack_words = |opcode: u32| {
        [
            0xBE90_0000 | opcode << 8,   // s_quadmask s16, s0 (pairs for b64)
            sop2(0x0a, 18, 129, 128),  // s_cselect_b32 s18, 1, 0
            sop2(0x1e, 18, 18, 144),   // s_lshl_b32 s18, s18, 16
            sop2(0x10, 16, 16, 18),    // s_or_b32 s16, s16, s18
            vop1(1, 0, sgpr(16)),      // v_mov_b32 v0, s16
        ]
    };
    let cases = [
        ([0, 0, 0, 0], [0, 0]),
        ([0x8000_0420, 0x0100_0001, 0, 0], [0x1_0086, 0x1_4186]),
        ([0, 0x8000_0000, 0, 0], [0, 0x1_8000]),
        ([u32::MAX, u32::MAX, 0, 0], [0x1_00ff, 0x1_ffff]),
    ];
    let inputs = cases.map(|(input, _)| input);
    for (wide, opcode) in [0x2c, 0x2d].into_iter().enumerate() {
        let shader = build_valu_cs(&pack_words(opcode));
        run_cases(&shader, &inputs, |backend, i, _, got| {
            assert_eq!(got, cases[i].1[wide], "{backend}, opcode {opcode:#x}");
        });
    }
    let high = build_valu_cs(&[
        0xBE90_2D00, // s_quadmask_b64 s[16:17], s[0:1]
        vop1(1, 0, sgpr(17)),
    ]);
    run_cases(&high, &inputs, |backend, _, _, got| {
        assert_eq!(got, 0, "{backend}: high dword");
    });
}

fn is_f16_nan(bits: u16) -> bool {
    (bits & 0x7FFF) > 0x7C00
}

#[test]
fn a_branch_to_fallthrough_keeps_both_values_at_a_join() {
    let shader = build_valu_cs(&[
        0xBF06_0100,            // s_cmp_eq_u32 s0, s1
        0xBF85_0002,            // s_cbranch_scc1 -> the s2 = 1 path
        s_mov_b32(2, 128),      // s2 = 0
        0xBF82_0002,            // s_branch -> the join
        s_mov_b32(2, 129),      // s2 = 1
        0xBF85_0000,            // s_cbranch_scc1 -> the following instruction
        vop1(0x001, 0, sgpr(2)), // join: v0 = s2
    ]);
    run_cases(
        &shader,
        &[[7, 7, 0, 0], [7, 5, 0, 0]],
        |backend, _, inputs, actual| {
            assert_eq!(actual, u32::from(inputs[0] == inputs[1]), "{backend}");
        },
    );
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x3FF;
    let f32_bits = match exp {
        0 => {
            if mant == 0 {
                sign
            } else {
                let mut m = u32::from(mant);
                let mut e = 127 - 14;
                while (m & 0x400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x3FF) << 13)
            }
        }
        0x1F => sign | (0xFF << 23) | (u32::from(mant) << 13),
        _ => sign | ((u32::from(exp) + 112) << 23) | (u32::from(mant) << 13),
    };
    f32::from_bits(f32_bits)
}

/// MTBUF `op vdata, off, s[srsrc:srsrc+3], 0 format:format` (at byte 0).
const fn mtbuf(op: u8, vdata: u8, srsrc: u8, format: u8) -> [u32; 2] {
    [
        0x3A << 26 | (format as u32 & 0x7F) << 19 | (op as u32 & 7) << 16,
        0x80 << 24
            | (op as u32 >> 3 & 1) << 21
            | (srsrc as u32 >> 2 & 0x1F) << 16
            | (vdata as u32) << 8,
    ]
}

/// Stores `v1` to the buffer, then reads it back into `v0` with the tbuffer
/// load `op` in buffer format `format`.
fn tbuffer_load_of_v1(op: u8, format: u8) -> Both {
    let mut body = buffer_store_dword(1, 8, 0).to_vec();
    body.extend(mtbuf(op, 0, 8, format));
    build_valu_cs(&body)
}

#[test]
fn shift_add_and_align_take_sign_bit_modifiers() {
    // VOP3 abs / neg on v_lshl_add_u32, v_add_lshl_u32, v_alignbit_b32 and
    // v_alignbyte_b32 clear / flip a source's bit 31, as on a float
    // (RDNA2: boykopovar/AnyPS5#25964 on gfx1036 and gfx1201, #25799).
    // (op, NEG bits, ABS bits, inputs v1..v3, result)
    let cases: &[(u16, u32, u32, [u32; 3], u32)] = &[
        (0x346, 4, 0, [5, 2, 1], 0x8000_0015),          // lshl_add: neg(src2)
        (0x347, 0, 1, [0x8000_0003, 1, 0], 4),          // add_lshl: abs(src0)
        (0x14E, 2, 0, [0, 1, 31], 1),                   // alignbit: neg(src1)
        (0x14F, 2, 0, [0, 0x00FF_FFFF, 3], 0x80),       // alignbyte: neg(src1)
        (0x14E, 0, 2, [0, 0x8000_0000, 31], 0),         // alignbit: abs(src1)
    ];
    for &(op, neg, abs, [a, b, c], want) in cases {
        let mut w = vop3(op, 0, vgpr(1), vgpr(2), vgpr(3));
        w[0] |= abs << 8;
        w[1] |= neg << 29;
        let shader = build_valu_cs(&w);
        run_cases(&shader, &[[a, b, c, 0]], |backend, _, _, got| {
            assert_eq!(got, want, "{backend}: op {op:#x} neg {neg} abs {abs} of {a:#x}, {b:#x}, {c:#x} = {got:#010x}, want {want:#010x}");
        });
    }
}

#[test]
fn tbuffer_d16_loads_pack_two_channels_per_dword() {
    // tbuffer_load_format_d16_x and tbuffer_load_format_d16_xy.
    let (x, xy) = (8, 9);
    // (opcode, format, dword stored, dword loaded)
    let cases: &[(u8, u8, u32, u32)] = &[
        // 16_16_FLOAT: the f16 pair (1.0, 2.0) as it was stored.
        (xy, 29, 0x4000_3C00, 0x4000_3C00),
        // 16_16_UINT: the 16-bit integers as they were stored.
        (xy, 27, 0xBEEF_1234, 0xBEEF_1234),
        // 16_16_UNORM: 0.0 and 1.0, as f16.
        (xy, 23, 0xFFFF_0000, 0x3C00_0000),
        // 16_FLOAT, one channel: the high half is 0.
        (x, 13, 0x4000_3C00, 0x0000_3C00),
    ];
    for &(op, format, stored, want) in cases {
        let shader = tbuffer_load_of_v1(op, format);
        run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, _, got| {
            assert_eq!(
                got, want,
                "{backend}: d16 opcode {op} format {format} of {stored:#010x} = {got:#010x}, want {want:#010x}",
            );
        });
    }
}

#[test]
fn normalized_buffer_formats_load_their_ends_exactly() {
    // tbuffer_load_format_x.
    let x = 0;
    // (format, dword stored, value loaded)
    let cases: &[(u8, u32, f32)] = &[
        (1, 0xFF, 1.0),   // 8_UNORM
        (7, 0xFFFF, 1.0), // 16_UNORM
        (2, 0x7F, 1.0),   // 8_SNORM: the top, the one above the lowest, the lowest
        (2, 0x81, -1.0),
        (2, 0x80, -1.0),
        (8, 0x7FFF, 1.0), // 16_SNORM
        (8, 0x8001, -1.0),
        (8, 0x8000, -1.0),
    ];
    for &(format, stored, want) in cases {
        let shader = tbuffer_load_of_v1(x, format);
        run_cases(&shader, &[[stored, 0, 0, 0]], |backend, _, _, got| {
            assert_eq!(
                got,
                want.to_bits(),
                "{backend}: format {format} of {stored:#x} = {got:#010x}, want {want}",
            );
        });
    }
}

/// Codes of the normalized formats sampled below: every 8-bit code; for
/// 16 bits a stride, the RX 6700 XT's division misses (257, 261, ...) and
/// the ends.
fn normalized_codes(bits: u32) -> Vec<u32> {
    if bits <= 10 {
        return (0..1 << bits).collect();
    }
    let edges = [1, 2, 3, 255, 256, 257, 261, 265, 269, 511, 512, 1000, 0x7FFF, 0x8000, 0x8001, 0xFFFE];
    (0..=0xFFFF).step_by(257).chain(edges).collect()
}

/// Every normalized code loads as the float nearest its exact quotient,
/// as the console's buffer unit converts it, not as the host divides (the
/// RX 6700 XT gave 125 of the 8-bit codes one ulp high and 16-bit codes
/// such as 257 one ulp low): unsigned and signed, 8, 10 (the x channel of
/// 2_10_10_10) and 16 bits, the signed formats' two lowest codes -1.0.
#[test]
fn normalized_buffer_formats_load_correctly_rounded_quotients() {
    let x = 0;
    // (format, bits, signed): 8_UNORM, 16_UNORM, 8_SNORM, 16_SNORM,
    // 2_10_10_10_UNORM and _SNORM.
    for (format, bits, signed) in [(1u8, 8u32, false), (7, 16, false), (2, 8, true), (8, 16, true), (50, 10, false), (51, 10, true)] {
        let shader = tbuffer_load_of_v1(x, format);
        let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
        run_cases(&shader, &cases, |backend, _, [a, ..], got| {
            let want = if signed {
                let top = (1i32 << (bits - 1)) - 1;
                let s = ((a << (32 - bits)) as i32) >> (32 - bits);
                (s.max(-top) as f32 / top as f32).to_bits()
            } else {
                (a as f32 / ((1u32 << bits) - 1) as f32).to_bits()
            };
            let sign = if signed { "signed" } else { "unsigned" };
            assert_eq!(got, want, "{backend}: {bits}-bit {sign} normalized {a:#x} loads as {got:#010x}, want {want:#010x}");
        });
    }
}

/// A title truncates `x * (2^n - 1)` back to the code it stored (the
/// material index a mesh program reads from a vertex colour's alpha, as
/// `v_mul_legacy_f32` by 255.0 then `v_cvt_u32_f32`): every code comes back
/// as itself, on hardware and WARP, which a quotient one ulp low breaks.
#[test]
fn normalized_codes_truncate_back_to_themselves() {
    let x = 0;
    for (format, bits) in [(1u8, 8u32), (7, 16)] {
        let scale = (((1u32 << bits) - 1) as f32).to_bits();
        let mut body = buffer_store_dword(1, 8, 0).to_vec();
        body.extend(mtbuf(x, 0, 8, format));
        // v_mul_legacy_f32 v0, literal, v0; v_cvt_u32_f32 v0, v0.
        body.extend([0x07 << 25 | 0xFF, scale]);
        body.push(vop1(0x07, 0, vgpr(0)));
        let shader = build_valu_cs(&body);
        let cases: Vec<[u32; 4]> = normalized_codes(bits).iter().map(|&a| [a, 0, 0, 0]).collect();
        run_cases(&shader, &cases, |backend, _, [a, ..], got| {
            assert_eq!(got, a, "{backend}: {bits}-bit code {a} comes back as {got}");
        });
    }
}

#[test]
fn packed_add_selects_halves_of_inline_constants() {
    // Add the inline constant 1/(2*pi) to v1 (zero) to read back its two halves.
    // The same GFX10 source field (248) has a different bit pattern for a
    // packed floating-point and a packed integer instruction.
    let cases = [
        // v_pk_add_f16 v0, 0x3118, v1
        ([0xcc0f4000, 0x1a0202f8], 0x0000_3118),
        // v_pk_add_f16 v0, 0x3118, v1 op_sel_hi:[0,1] (use low twice)
        ([0xcc0f4000, 0x120202f8], 0x3118_3118),
        // v_pk_add_u16 v0, 0x3e22f983, v1
        ([0xcc0a4000, 0x1a0202f8], 0x3e22_f983),
    ];
    for (words, expected) in cases {
        let shader = build_valu_cs(&words);
        run_cases(&shader, &[[0; 4]], |backend, _, _, got| {
            assert_eq!(got, expected, "{backend}: {words:08x?}");
        });
    }
}

/// The float `v_cvt_f32_f64` gives for `x`: Rust's rounding (to nearest
/// even), with results below the smallest normal float flushed to signed
/// zero as the console's default float mode does.
fn cvt_f32_f64_reference(x: f64) -> u32 {
    let r = x as f32;
    if r.is_subnormal() || (r == 0.0 && x != 0.0) {
        r.to_bits() & 0x8000_0000
    } else {
        r.to_bits()
    }
}

#[test]
#[ignore = "expects results below the smallest normal float flushed to zero; the IEEE lowering (v_cvt_f32_f64_matches_ieee754) is kept until the console's mode is checked"]
fn v_cvt_f32_f64_rounds_to_nearest_even() {
    // v_cvt_f32_f64 v0, v[1:2] (VOP1 opcode 0x0f)
    let shader = build_valu_cs(&[vop1(0x00f, 0, vgpr(1))]);
    let tie_even = 1.0f64 + f64::from(f32::EPSILON) / 2.0; // ties to 1.0
    let tie_odd = 1.0f64 + 1.5 * f64::from(f32::EPSILON); // ties up to 1 + 2 ulp
    let values = [
        0.0,
        -0.0,
        1.0,
        -2.5,
        std::f64::consts::PI,
        1.0e-3,
        123_456_789.123,
        tie_even,
        tie_odd,
        1.0 + f64::from(f32::EPSILON) * 0.75,
        f64::from(f32::MAX),
        f64::from(f32::MAX) * 1.000_000_1, // rounds to infinity
        1.0e300,
        -1.0e300,
        1.0e-40, // a float denormal: flushed
        -1.0e-300,
        f64::from(f32::MIN_POSITIVE),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let inputs: Vec<[u32; 4]> = values
        .iter()
        .map(|x| {
            let b = x.to_bits();
            [b as u32, (b >> 32) as u32, 0, 0]
        })
        .collect();
    run_cases(&shader, &inputs, |backend, i, _, got| {
        let x = values[i];
        if x.is_nan() {
            assert!(f32::from_bits(got).is_nan(), "{backend}: cvt({x}) = {got:#010x}, want NaN");
            return;
        }
        let want = cvt_f32_f64_reference(x);
        assert_eq!(got, want, "{backend}: cvt({x:e}) = {got:#010x}, want {want:#010x}");
    });
}

/// The lane `v_permlane16_b32` (`cross` false) or `v_permlanex16_b32` reads
/// for `lane`, with selector dwords `s1` (lanes 0-7 of a row) and `s2`.
fn permlane_source(lane: u32, s1: u32, s2: u32, cross: bool) -> u32 {
    let sel = u64::from(s1) | u64::from(s2) << 32;
    let pick = (sel >> (4 * (lane & 15)) & 15) as u32;
    let row = if cross {
        (lane & !31) | ((lane & 16) ^ 16)
    } else {
        lane & !15
    };
    row | pick
}

#[test]
fn v_permlane16_and_x16_read_the_lanes_their_selectors_pick() {
    // 32 lanes, each with its lane number in v0; v1 = permute(v0, s0, s1);
    // lane `read` of v1 into s12, then into v0 for the store.
    let selectors: [(u32, u32); 3] = [
        (0x7654_3210, 0xfedc_ba98), // identity within the row
        (0x89ab_cdef, 0x0123_4567), // reversed
        (0x1111_1111, 0xf0f0_f0f0), // repeats
    ];
    for (op, cross) in [(0x377u16, false), (0x378, true)] {
        for read in [0u8, 5, 15, 16, 22, 31] {
            let mut body = Vec::new();
            body.extend_from_slice(&vop3(op, 1, vgpr(0), sgpr(0), sgpr(1)));
            // v_readlane_b32 s12, v1, read (inline constant 128 + read)
            body.extend_from_slice(&vop3(0x360, 12, vgpr(1), 128 + u16::from(read), 0));
            body.push(vop1(0x001, 0, sgpr(12))); // v_mov_b32 v0, s12
            let shader = build_cs(&body, 32, 0);
            let inputs: Vec<[u32; 4]> = selectors.iter().map(|&(a, b)| [a, b, 0, 0]).collect();
            // Cross-lane code declares WaveSize(32), which WARP's pipeline
            // creation refuses: hardware only.
            run_cases_on(&shader, &inputs, &[("hardware", false)], |backend, i, inp, got| {
                let want = permlane_source(u32::from(read), inp[0], inp[1], cross);
                assert_eq!(
                    got, want,
                    "{backend}: op {op:#x} selectors {:08x?}, lane {read}",
                    selectors[i]
                );
            });
        }
    }
}

/// `v_readlane_b32` with the lane in an SGPR (a computed lane, as the console's loops over the
/// lanes of a mask pick one with `s_ff1`): every lane gets the value of that lane, wrapped to the
/// wave, with the read told uniform to the driver (`lowering::UNIFORM_READS`) or not.
#[test]
fn v_readlane_b32_of_a_computed_lane_reads_that_lane() {
    let mut body = Vec::new();
    body.push(vop2(0x25, 1, sgpr(1), 0)); // v_add_nc_u32 v1, s1, v0 (lane + s1)
    body.extend_from_slice(&vop3(0x360, 12, vgpr(1), sgpr(0), 0)); // v_readlane_b32 s12, v1, s0
    body.extend_from_slice(&vop3(0x360, 13, vgpr(1), sgpr(2), 0)); // v_readlane_b32 s13, v1, s2
    body.push(vop1(0x001, 0, sgpr(12))); // v_mov_b32 v0, s12 (every lane stores the same)
    body.extend_from_slice(&vop3(0x169, 0, vgpr(0), sgpr(13), 0)); // v_mul_lo_u32 v0, v0, s13
    let inputs: Vec<[u32; 4]> = vec![[0, 1000, 1, 0], [5, 1000, 31, 0], [31, 7, 0, 0], [33, 7, 40, 0], [17, 0xffff_fff0, 3, 0]];
    for bits in [super::lowering::DEFAULT, super::lowering::DEFAULT & !super::lowering::UNIFORM_READS] {
        let shader = super::with_lowering(bits, || build_cs(&body, 32, 0));
        run_cases_on(&shader, &inputs, &[("hardware", false)], |backend, _, inp, got| {
            let read = |lane: u32| (lane & 31).wrapping_add(inp[1]);
            let want = read(inp[0]).wrapping_mul(read(inp[2]));
            assert_eq!(got, want, "{backend}: lowering {bits:#x}, lanes {} and {}, s1 {}", inp[0], inp[2], inp[1]);
        });
    }
}

#[test]
fn v_med3_f32_matches_rdna2_with_nan() {
    // v_med3_f32 v0, v1, v2, v3 (VOP3 opcode 0x157)
    let shader = build_valu_cs(&vop3(0x157, 0, vgpr(1), vgpr(2), vgpr(3)));
    let nan = f32::NAN.to_bits();
    let f = f32::to_bits;

    let cases: &[([u32; 4], Option<f32>)] = &[
        // Normal medians (all orderings).
        ([f(1.0), f(2.0), f(3.0), 0], Some(2.0)),
        ([f(3.0), f(1.0), f(2.0), 0], Some(2.0)),
        ([f(-5.0), f(0.0), f(5.0), 0], Some(0.0)),
        ([f(1.0), f(1.0), f(2.0), 0], Some(1.0)),
        // One NaN: RDNA2 returns min3 of the non-NaN operands.
        ([f(1.0), f(2.0), nan, 0], Some(1.0)),
        ([nan, f(1.0), f(0.0), 0], Some(0.0)),
        ([nan, f(0.0), f(1.0), 0], Some(0.0)),
        ([f(2.0), nan, f(1.0), 0], Some(1.0)),
        ([f(-3.0), nan, f(4.0), 0], Some(-3.0)),
        // Two NaNs: returns the sole non-NaN operand.
        ([nan, f(5.0), nan, 0], Some(5.0)),
        ([nan, nan, f(-2.0), 0], Some(-2.0)),
        ([f(7.0), nan, nan, 0], Some(7.0)),
        // Three NaNs: returns NaN.
        ([nan, nan, nan, 0], None),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert_eq!(
                got_f,
                want,
                "{backend}: v_med3_f32({:?}, {:?}, {:?}) = {got_f} ({got:#010x}), want {want}",
                f32::from_bits(inp[0]),
                f32::from_bits(inp[1]),
                f32::from_bits(inp[2]),
            ),
            None => assert!(
                got_f.is_nan(),
                "{backend}: v_med3_f32(NaN, NaN, NaN) = {got_f} ({got:#010x}), want NaN",
            ),
        }
    });
}

/// RDNA2 orders -0 below +0 in its maximums and minimums; DXIL's FMax and
/// FMin compare and select, which can give either zero.
#[test]
fn max_and_min_order_negative_zero_below_positive_zero() {
    let (pz, nz) = (0_u32, 0x8000_0000_u32);
    // Each case has a -0 and a +0 among its first two operands.
    let cases = [
        [nz, pz, nz, 0],
        [pz, nz, nz, 0],
        [nz, pz, pz, 0],
        [pz, nz, pz, 0],
    ];
    let ops = [
        ("v_max_f32", 0x110, pz),
        ("v_min_f32", 0x10F, nz),
        ("v_max3_f32", 0x154, pz),
        ("v_min3_f32", 0x151, nz),
    ];
    for (name, op, want) in ops {
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_cases(&shader, &cases, |backend, _, inp, got| {
            assert_eq!(got, want, "{backend}: {name} {inp:x?}");
        });
    }
}

/// The f16 forms go through the same `max_min` helper, after widening to f32.
#[test]
fn f16_max_and_min_order_negative_zero_below_positive_zero() {
    let (pz, nz) = (0_u32, 0x8000_u32);
    let cases = [
        [nz, pz, nz, 0],
        [pz, nz, nz, 0],
        [nz, pz, pz, 0],
        [pz, nz, pz, 0],
    ];
    let ops = [
        ("v_max_f16", 0x139, pz),
        ("v_min_f16", 0x13A, nz),
        ("v_max3_f16", 0x354, pz),
        ("v_min3_f16", 0x351, nz),
    ];
    for (name, op, want) in ops {
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_cases(&shader, &cases, |backend, _, inp, got| {
            // The f16 result is the low half of v0.
            assert_eq!(got & 0xFFFF, want, "{backend}: {name} {inp:x?}");
        });
    }
}

#[test]
fn v_min3_max3_med3_integer_forms_match_rdna2() {
    // v_{min3,max3,med3}_{i32,u32} v0, v1, v2, v3 (VOP3 0x152..0x159).
    type Pick = fn([u32; 3]) -> u32;
    let ops: [(&str, u16, Pick); 6] = [
        ("v_min3_i32", 0x152, |t| {
            t.into_iter().min_by_key(|&x| x as i32).unwrap()
        }),
        ("v_min3_u32", 0x153, |t| t.into_iter().min().unwrap()),
        ("v_max3_i32", 0x155, |t| {
            t.into_iter().max_by_key(|&x| x as i32).unwrap()
        }),
        ("v_max3_u32", 0x156, |t| t.into_iter().max().unwrap()),
        ("v_med3_i32", 0x158, |mut t| {
            t.sort_by_key(|&x| x as i32);
            t[1]
        }),
        ("v_med3_u32", 0x159, |mut t| {
            t.sort_unstable();
            t[1]
        }),
    ];
    // Every ordering of three values, with the sign bit set on some so that
    // the signed and unsigned answers differ.
    let values = [0u32, 1, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF];
    let mut cases = Vec::new();
    for a in values {
        for b in values {
            for c in values {
                cases.push([a, b, c, 0]);
            }
        }
    }
    for (name, op, pick) in ops {
        let shader = build_valu_cs(&vop3(op, 0, vgpr(1), vgpr(2), vgpr(3)));
        run_cases(&shader, &cases, |backend, _, inp, got| {
            let want = pick([inp[0], inp[1], inp[2]]);
            assert_eq!(
                got, want,
                "{backend}: {name}({:#010x}, {:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
                inp[0], inp[1], inp[2],
            );
        });
    }
}

#[test]
fn v_med3_f16_matches_rdna2_with_nan() {
    // v_med3_f16 v0, v1, v2, v3 (VOP3 opcode 0x357)
    let shader = build_valu_cs(&vop3(0x357, 0, vgpr(1), vgpr(2), vgpr(3)));
    let h0 = 0x0000u32; // 0.0
    let h1 = 0x3C00u32; // 1.0
    let h2 = 0x4000u32; // 2.0
    let h3 = 0x4200u32; // 3.0
    let h5 = 0x4500u32; // 5.0
    let hn2 = 0xC000u32; // -2.0
    let nan = 0x7E00u32;

    let cases: &[([u32; 4], Option<u16>)] = &[
        ([h1, h2, h3, 0], Some(h2 as u16)),
        ([hn2, h0, h3, 0], Some(h0 as u16)),
        ([h1, h2, nan, 0], Some(h1 as u16)),
        ([nan, h1, h0, 0], Some(h0 as u16)),
        ([nan, h0, h1, 0], Some(h0 as u16)),
        ([h2, nan, h1, 0], Some(h1 as u16)),
        ([nan, h5, nan, 0], Some(h5 as u16)),
        ([nan, nan, nan, 0], None),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => assert_eq!(
                got_h, want,
                "{backend}: v_med3_f16({:#06x}, {:#06x}, {:#06x}) = {got_h:#06x}, want {want:#06x}",
                inp[0], inp[1], inp[2],
            ),
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_med3_f16(NaN, NaN, NaN) = {got_h:#06x}, want NaN",
            ),
        }
    });
}

/// `v_cmp_lg_*` is "less or greater": ordered and not equal, so false when
/// either operand is a NaN (RDNA2 ISA; the same on gfx1036 hardware).
#[test]
fn v_cmp_lg_is_false_for_nan() {
    // v_cmp_lg_{f32,f16}_e64 s20, v1, v2 (VOPC 0x005 / 0x0cd in VOP3);
    // v_cndmask_b32_e64 v0, 0, 1, s20 (VOP3 0x101)
    let nan = f32::NAN.to_bits();
    let (inf, ninf) = (f32::INFINITY.to_bits(), f32::NEG_INFINITY.to_bits());
    let f = f32::to_bits;
    let f32_cases: &[([u32; 4], u32)] = &[
        ([f(1.0), f(2.0), 0, 0], 1),
        ([f(2.0), f(1.0), 0, 0], 1),
        ([f(1.0), f(1.0), 0, 0], 0),
        ([f(0.0), f(-0.0), 0, 0], 0),
        ([inf, ninf, 0, 0], 1),
        ([inf, inf, 0, 0], 0),
        ([nan, f(1.0), 0, 0], 0),
        ([f(1.0), nan, 0, 0], 0),
        ([nan, nan, 0, 0], 0),
        ([0x7F80_0001, f(0.0), 0, 0], 0), // a signalling NaN
    ];
    let f16_cases: &[([u32; 4], u32)] = &[
        ([0x3C00, 0x4000, 0, 0], 1),
        ([0x4000, 0x3C00, 0, 0], 1),
        ([0x3C00, 0x3C00, 0, 0], 0),
        ([0x0000, 0x8000, 0, 0], 0),
        ([0x7C00, 0xFC00, 0, 0], 1),
        ([0x7E00, 0x3C00, 0, 0], 0),
        ([0x3C00, 0x7E00, 0, 0], 0),
        ([0x7E00, 0x7E00, 0, 0], 0),
        ([0x7C01, 0x0000, 0, 0], 0),           // a signalling NaN
        ([0xABCD_3C00, 0x1234_7E00, 0, 0], 0), // only the low halves are read
    ];
    for (op, what, cases) in [
        (0x005u16, "v_cmp_lg_f32", f32_cases),
        (0x0cd, "v_cmp_lg_f16", f16_cases),
    ] {
        let mut body = vop3(op, 20, vgpr(1), vgpr(2), 0x80).to_vec();
        body.extend_from_slice(&vop3(0x101, 0, 0x80, 0x81, sgpr(20)));
        let shader = build_valu_cs(&body);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
        run_cases(&shader, &inputs, |backend, i, inp, got| {
            let want = cases[i].1;
            assert_eq!(
                got, want,
                "{backend}: {what}({:#010x}, {:#010x}) = {got}, want {want}",
                inp[0], inp[1],
            );
        });
    }
}

/// 64-bit integer compares order by the high dword (signed for i64), then
/// by the low one. AMD's D3D12 compiler runs an ordered i64 `icmp` as if the
/// dwords were swapped (RX 9070 and gfx1036 alike), so the lowering compares
/// the dwords; the values are picked so that the two orders disagree.
#[test]
fn v_cmp_u64_and_i64_order_by_the_high_dword() {
    type Order = fn(u64, u64) -> bool;
    let ops: [(u16, &str, Order); 12] = [
        (0x0a1, "v_cmp_lt_i64", |a, b| (a as i64) < (b as i64)),
        (0x0a2, "v_cmp_eq_i64", |a, b| a == b),
        (0x0a3, "v_cmp_le_i64", |a, b| (a as i64) <= (b as i64)),
        (0x0a4, "v_cmp_gt_i64", |a, b| (a as i64) > (b as i64)),
        (0x0a5, "v_cmp_ne_i64", |a, b| a != b),
        (0x0a6, "v_cmp_ge_i64", |a, b| (a as i64) >= (b as i64)),
        (0x0e1, "v_cmp_lt_u64", |a, b| a < b),
        (0x0e2, "v_cmp_eq_u64", |a, b| a == b),
        (0x0e3, "v_cmp_le_u64", |a, b| a <= b),
        (0x0e4, "v_cmp_gt_u64", |a, b| a > b),
        (0x0e5, "v_cmp_ne_u64", |a, b| a != b),
        (0x0e6, "v_cmp_ge_u64", |a, b| a >= b),
    ];
    let values: [u64; 10] = [
        0,
        1,
        0xFFFF_FFFF,
        0x1_0000_0000,
        0x1_FFFF_FFFF,
        0x0000_0040_C010_FBFF,
        0x0001_8000_0000_0040,
        0x7FFF_FFFF_FFFF_FFFF,
        0x8000_0000_0000_0001,
        0xFFFF_FFFF_0000_0000,
    ];
    let inputs: Vec<[u32; 4]> = values
        .iter()
        .flat_map(|&a| values.iter().map(move |&b| (a, b)))
        .map(|(a, b)| [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32])
        .collect();
    for (op, name, order) in ops {
        // op s20, v[1:2], v[3:4] and, sharing v2, op s20, v[1:2], v[2:3];
        // v_cndmask_b32_e64 v0, 0, 1, s20
        for second in [3, 2] {
            let mut body = vop3(op, 20, vgpr(1), vgpr(second), 0x80).to_vec();
            body.extend_from_slice(&vop3(0x101, 0, 0x80, 0x81, sgpr(20)));
            let shader = build_valu_cs(&body);
            let at = usize::from(second) - 1;
            run_cases(&shader, &inputs, |backend, _, inp, got| {
                let a = u64::from(inp[0]) | u64::from(inp[1]) << 32;
                let b = u64::from(inp[at]) | u64::from(inp[at + 1]) << 32;
                let want = u32::from(order(a, b));
                assert_eq!(got, want, "{backend}: {name}({a:#018x}, {b:#018x})");
            });
        }
    }
}

#[test]
fn v_cvt_off_f32_i4_uses_the_signed_low_nibble() {
    // v_cvt_off_f32_i4 v0, v1 (VOP1 opcode 0x00e)
    let shader = build_valu_cs(&[vop1(0x00e, 0, vgpr(1))]);
    let nibble = |n: u32| (((n as i32) << 28) >> 28) as f32 / 16.0;

    let mut cases: Vec<u32> = (0..16).collect();
    // Bits above the low nibble are ignored.
    cases.extend([0xABCD_EF05, 0xFFFF_FFF8, 0x1234_5670, 0x8000_000F, 0x0000_00F7]);
    let inputs: Vec<[u32; 4]> = cases.iter().map(|&x| [x, 0, 0, 0]).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let want = nibble(cases[i]).to_bits();
        assert_eq!(
            got, want,
            "{backend}: v_cvt_off_f32_i4({:#010x}) = {got:#010x} ({:?}), want {want:#010x}",
            inp[0],
            f32::from_bits(got),
        );
    });
    // Spot-check the reference itself: 0x5 -> 0.3125, 0x8 -> -0.5, 0xF -> -0.0625.
    assert_eq!(nibble(0xABCD_EF05), 0.3125);
    assert_eq!(nibble(8), -0.5);
    assert_eq!(nibble(0xF), -0.0625);
}

#[test]
fn v_fract_f32_never_returns_one() {
    // v_fract_f32 v0, v1 (VOP1 opcode 0x020)
    let shader = build_valu_cs(&[vop1(0x020, 0, vgpr(1))]);
    let f = f32::to_bits;
    let below_one = 0x3F7F_FFFFu32;

    let cases: &[(u32, Option<u32>)] = &[
        // Tiny negatives: must clamp strictly below 1.0 (not 0x3f800000).
        (f(-1e-10), Some(below_one)),
        (f(-1e-8), Some(below_one)),
        (f(-2.0f32.powi(-25)), Some(below_one)),
        (f(-2.0f32.powi(-24)), Some(below_one)),
        // Normal values.
        (f(0.0), Some(f(0.0))),
        (f(-0.0), Some(f(0.0))),
        (f(0.25), Some(f(0.25))),
        (f(3.75), Some(f(0.75))),
        (f(-0.25), Some(f(0.75))),
        (f(-3.25), Some(f(0.75))),
        (f(1.0), Some(f(0.0))),
        (f(-1.0), Some(f(0.0))),
        // Non-finite inputs yield NaN.
        (f(f32::NAN), None),
        (f(f32::INFINITY), None),
        (f(f32::NEG_INFINITY), None),
    ];

    let inputs: Vec<[u32; 4]> = cases.iter().map(|&(x, _)| [x, 0, 0, 0]).collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        match expect {
            Some(want) => assert_eq!(
                got,
                want,
                "{backend}: v_fract_f32({:?} / {:#010x}) = {got:#010x} ({:?}), want {want:#010x}",
                f32::from_bits(inp[0]),
                inp[0],
                f32::from_bits(got),
            ),
            None => assert!(
                f32::from_bits(got).is_nan(),
                "{backend}: v_fract_f32({:?}) = {got:#010x}, want NaN",
                f32::from_bits(inp[0]),
            ),
        }
    });
}

#[test]
fn v_fract_f16_never_returns_one() {
    // v_fract_f16 v0, v1 (VOP1 opcode 0x05f)
    let shader = build_valu_cs(&[vop1(0x05f, 0, vgpr(1))]);
    let below_one = 0x3BFFu16; // 1.0 - 2^-11

    assert_eq!(f16_to_f32(0x9400), -2.0f32.powi(-10));
    assert_eq!(f16_to_f32(0x9000), -2.0f32.powi(-11));
    assert_eq!(f16_to_f32(0x8C00), -2.0f32.powi(-12));

    let cases: &[(u16, Option<u16>)] = &[
        // Negatives in (-2^-11, 0): must clamp to 0x3BFF, never 0x3C00 (1.0).
        (0x8C00, Some(below_one)), // -2^-12
        (0x8400, Some(below_one)), // -2^-14
        (0x8001, Some(below_one)), // -2^-24 (smallest negative f16 subnormal)
        (0x9000, Some(below_one)), // -2^-11 (exact 1 - 2^-11 = 0x3BFF)
        (0x9400, Some(0x3BFE)),    // -2^-10 (exact 1 - 2^-10 = 0x3BFE)
        // Normal values.
        (0x0000, Some(0x0000)), // 0.0 -> 0.0
        (0x3400, Some(0x3400)), // 0.25 -> 0.25
        (0xB400, Some(0x3A00)), // -0.25 -> 0.75
        (0x4300, Some(0x3800)), // 3.5 -> 0.5
        (0x3C00, Some(0x0000)), // 1.0 -> 0.0
        // Non-finite inputs yield NaN.
        (0x7E00, None), // NaN
        (0x7C00, None), // +inf
        (0xFC00, None), // -inf
    ];

    let inputs: Vec<[u32; 4]> = cases
        .iter()
        .map(|&(x, _)| [u32::from(x), 0, 0, 0])
        .collect();
    run_cases(&shader, &inputs, |backend, i, inp, got| {
        let expect = cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => assert_eq!(
                got_h, want,
                "{backend}: v_fract_f16({:#06x}) = {got_h:#06x}, want {want:#06x}",
                inp[0],
            ),
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_fract_f16({:#06x}) = {got_h:#06x}, want NaN",
                inp[0],
            ),
        }
    });
}

/// RDNA2's flt16_to_snorm16 / flt16_to_unorm16: clamp, scale by 32767 or
/// 65535, round the exact product to nearest even; NaN gives 0.
fn cvt_norm16_reference(bits: u16, signed: bool) -> u16 {
    let x = f16_to_f32(bits);
    if x.is_nan() {
        return 0;
    }
    let (lo, scale) = if signed {
        (-1.0, 32767.0)
    } else {
        (0.0, 65535.0)
    };
    // f64 holds the product of an f16 and a 16-bit scale exactly.
    let p = f64::from(x.clamp(lo, 1.0)) * scale;
    p.round_ties_even() as i32 as u16
}

#[test]
fn v_cvt_norm_i16_and_u16_f16_round_the_exact_product() {
    // Every 251st f16 pattern, plus the values where an f32 product would
    // round before the rounding to an integer, ties, and the edges.
    let mut bits: Vec<u16> = (0..=u16::MAX).step_by(251).collect();
    bits.extend([
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3800, 0xB800, 0x3801, 0xB801, 0x37FF,
        0x3BFF, 0xBBFF, 0x3C00, 0xBC00, 0x3C01, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0xFE00, 0x7C01,
        0x3A9B, 0xBA9B, 0x2E66, 0x1400,
    ]);
    for (op, signed, what) in [
        (0x063u16, true, "v_cvt_norm_i16_f16"),
        (0x064, false, "v_cvt_norm_u16_f16"),
    ] {
        // v_cvt_norm_*16_f16 v0, v1 (VOP1); v0's high half starts at 0.
        let shader = build_valu_cs(&[vop1(0x001, 0, 128), vop1(op, 0, vgpr(1))]);
        let inputs: Vec<[u32; 4]> = bits.iter().map(|&b| [u32::from(b), 0, 0, 0]).collect();
        run_cases(&shader, &inputs, |backend, i, _, got| {
            let want = cvt_norm16_reference(bits[i], signed);
            assert_eq!(
                got,
                u32::from(want),
                "{backend}: {what}({:#06x}) = {got:#010x}, want {want:#06x}",
                bits[i],
            );
        });
    }
}

#[test]
fn v_sin_and_v_cos_f32_reduce_large_turns() {
    let sin_shader = build_valu_cs(&[vop1(0x035, 0, vgpr(1))]);
    let cos_shader = build_valu_cs(&[vop1(0x036, 0, vgpr(1))]);
    let f = f32::to_bits;
    let half_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;

    let sin_cases: &[(f32, Option<f32>)] = &[
        (0.0, Some(0.0)),
        (0.25, Some(1.0)),
        (255.0, Some(0.0)),
        (255.25, Some(1.0)),
        (255.5, Some(0.0)),
        (-255.25, Some(-1.0)),
        (10_000.125, Some(half_sqrt2)),
        (f32::NAN, None),
        (f32::INFINITY, None),
        (f32::NEG_INFINITY, None),
    ];
    let sin_inputs: Vec<[u32; 4]> = sin_cases.iter().map(|&(x, _)| [f(x), 0, 0, 0]).collect();
    run_cases(&sin_shader, &sin_inputs, |backend, i, inp, got| {
        let expect = sin_cases[i].1;
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert!(
                (got_f - want).abs() < 1e-5,
                "{backend}: v_sin_f32({}) = {got_f}, want {want} (err = {})",
                f32::from_bits(inp[0]),
                (got_f - want).abs(),
            ),
            None => assert!(
                got_f.is_nan(),
                "{backend}: v_sin_f32({}) = {got_f}, want NaN",
                f32::from_bits(inp[0]),
            ),
        }
    });

    let cos_cases: &[(f32, Option<f32>)] = &[
        (0.0, Some(1.0)),
        (0.25, Some(0.0)),
        (255.0, Some(1.0)),
        (255.25, Some(0.0)),
        (255.5, Some(-1.0)),
        (-255.5, Some(-1.0)),
        (10_000.125, Some(half_sqrt2)),
        (f32::NAN, None),
        (f32::INFINITY, None),
        (f32::NEG_INFINITY, None),
    ];
    let cos_inputs: Vec<[u32; 4]> = cos_cases.iter().map(|&(x, _)| [f(x), 0, 0, 0]).collect();
    run_cases(&cos_shader, &cos_inputs, |backend, i, inp, got| {
        let expect = cos_cases[i].1;
        let got_f = f32::from_bits(got);
        match expect {
            Some(want) => assert!(
                (got_f - want).abs() < 1e-5,
                "{backend}: v_cos_f32({}) = {got_f}, want {want} (err = {})",
                f32::from_bits(inp[0]),
                (got_f - want).abs(),
            ),
            None => assert!(
                got_f.is_nan(),
                "{backend}: v_cos_f32({}) = {got_f}, want NaN",
                f32::from_bits(inp[0]),
            ),
        }
    });

    // Main's `trig_turns` preserves sin(-0.0) = -0.0 and produces exact +0.0 at
    // half-turns (sin) and quarter-turns (cos).
    let exact_sin: &[(u32, u32)] = &[
        (0x8000_0000, 0x8000_0000), // sin(-0.0) = -0.0
        (f(255.0), 0),              // sin(255.0) = +0.0
        (f(255.5), 0),              // sin(255.5) = +0.0
    ];
    let exact_sin_in: Vec<[u32; 4]> = exact_sin.iter().map(|&(x, _)| [x, 0, 0, 0]).collect();
    run_cases(&sin_shader, &exact_sin_in, |backend, i, inp, got| {
        let want = exact_sin[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_sin_f32({:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0],
        );
    });
    let exact_cos: &[(u32, u32)] = &[
        (f(0.25), 0),   // cos(0.25) = +0.0
        (f(255.25), 0), // cos(255.25) = +0.0
    ];
    let exact_cos_in: Vec<[u32; 4]> = exact_cos.iter().map(|&(x, _)| [x, 0, 0, 0]).collect();
    run_cases(&cos_shader, &exact_cos_in, |backend, i, inp, got| {
        let want = exact_cos[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cos_f32({:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0],
        );
    });
}

#[test]
fn v_cvt_u16_and_i16_f16_saturate() {
    // v_mov_b32 v0, 0; v_cvt_u16_f16 / v_cvt_i16_f16 v0, v1 (VOP1 0x052 / 0x053).
    let cases: &[(u16, u16, u16)] = &[
        // (f16 input, u16 result, i16 result)
        (0x0000, 0, 0),          // 0
        (0x8000, 0, 0),          // -0
        (0x3E00, 1, 1),          // 1.5 -> 1 (toward zero)
        (0xBE00, 0, 0xFFFF),     // -1.5 -> 0 / -1
        (0x57D0, 125, 125),      // 125.0
        (0x7800, 32768, 32767),  // 32768 saturates i16
        (0x77FF, 32752, 32752),  // 32752, the largest f16 below 32768
        (0xF800, 0, 0x8000),     // -32768 fits i16
        (0xF801, 0, 0x8000),     // -32800 saturates i16
        (0x7BFF, 65504, 32767),  // max finite f16
        (0xFBFF, 0, 0x8000),     // -65504
        (0x7C00, 0xFFFF, 32767), // +inf
        (0xFC00, 0, 0x8000),     // -inf
        (0x7E00, 0, 0),          // NaN
        (0xFE00, 0, 0),          // -NaN
        (0x0001, 0, 0),          // smallest subnormal
    ];
    for (op, what, pick) in [
        (0x052u16, "v_cvt_u16_f16", 0usize),
        (0x053, "v_cvt_i16_f16", 1),
    ] {
        let shader = build_valu_cs(&[vop1(0x001, 0, 128), vop1(op, 0, vgpr(1))]);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| [u32::from(c.0), 0, 0, 0]).collect();
        run_cases(&shader, &inputs, |backend, i, _, got| {
            let want = if pick == 0 { cases[i].1 } else { cases[i].2 };
            assert_eq!(
                got,
                u32::from(want),
                "{backend}: {what}({:#06x}) = {got:#010x}, want {want:#06x}",
                cases[i].0,
            );
        });
    }
}

#[test]
fn v_cvt_f16_u16_and_i16_widen_the_integer_first() {
    // v_mov_b32 v0, 0; v_cvt_f16_u16 / v_cvt_f16_i16 v0, v1 (VOP1 0x050 / 0x051).
    // Only integers f16 holds exactly: how the others round is the narrowing's
    // business, not this conversion's. `None`: the result depends on rounding.
    let cases: &[(u16, Option<u16>, Option<u16>)] = &[
        // (u16 / i16 input bits, f16 of the unsigned value, f16 of the signed value)
        (0x0000, Some(0x0000), Some(0x0000)), // 0
        (0x0001, Some(0x3C00), Some(0x3C00)), // 1.0
        (0x07FF, Some(0x67FF), Some(0x67FF)), // 2047, the last integer below 2048 that f16 holds
        (0x8000, Some(0x7800), Some(0xF800)), // 32768 / -32768
        (0xFC00, Some(0x7BE0), Some(0xE400)), // 64512 / -1024
        (0xFFFE, None, Some(0xC000)),         // 65534 does not fit f16 / -2
        (0xFFFF, None, Some(0xBC00)),         // 65535 does not fit f16 / -1
    ];
    for (op, what, pick) in [
        (0x050u16, "v_cvt_f16_u16", 0usize),
        (0x051, "v_cvt_f16_i16", 1),
    ] {
        let shader = build_valu_cs(&[vop1(0x001, 0, 128), vop1(op, 0, vgpr(1))]);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| [u32::from(c.0), 0, 0, 0]).collect();
        run_cases(&shader, &inputs, |backend, i, _, got| {
            let want = if pick == 0 { cases[i].1 } else { cases[i].2 };
            let Some(want) = want else { return };
            assert_eq!(
                got,
                u32::from(want),
                "{backend}: {what}({:#06x}) = {got:#010x}, want {want:#06x}",
                cases[i].0,
            );
        });
    }
}

#[test]
fn s_cmpk_compares_against_the_extended_immediate() {
    // s_cmpk_<cond>_<type> s0, imm; s_cselect_b32 s6, 1, 0 (SOP2 0x0a, on SCC);
    // v_mov_b32 v0, s6. The signed forms sign-extend the 16-bit immediate, the
    // unsigned forms zero-extend it.
    type Cond = fn(i64, i64) -> bool;
    let conds: [(&str, Cond); 6] = [
        ("eq", |a, b| a == b),
        ("lg", |a, b| a != b),
        ("gt", |a, b| a > b),
        ("ge", |a, b| a >= b),
        ("lt", |a, b| a < b),
        ("le", |a, b| a <= b),
    ];
    // An immediate below and one at the sign bit; operands around each extension.
    let imms: [u16; 2] = [0x0005, 0x8000];
    let operands: [u32; 9] = [
        0,
        4,
        5,
        6,
        0x7FFF,
        0x8000,
        0xFFFF_8000,
        0xFFFF_FFFF,
        0x8000_0000,
    ];
    for (signed, first_op) in [(true, 0x003u8), (false, 0x009)] {
        for (k, (cond, holds)) in conds.iter().enumerate() {
            for imm in imms {
                let shader = build_valu_cs(&[
                    sopk(first_op + k as u8, 0, imm),
                    sop2(0x0a, 6, 129, 128),
                    vop1(0x001, 0, sgpr(6)),
                ]);
                let name = format!("s_cmpk_{cond}_{}32", if signed { "i" } else { "u" });
                let inputs: Vec<[u32; 4]> = operands.iter().map(|&v| [v, 0, 0, 0]).collect();
                run_cases(&shader, &inputs, |backend, i, _, got| {
                    let (a, b) = if signed {
                        (i64::from(operands[i] as i32), i64::from(imm as i16))
                    } else {
                        (i64::from(operands[i]), i64::from(imm))
                    };
                    let want = u32::from(holds(a, b));
                    assert_eq!(
                        got, want,
                        "{backend}: {name}({:#010x}, {imm:#06x}) = {got}, want {want}",
                        operands[i],
                    );
                });
            }
        }
    }
}

#[test]
fn v_sin_and_v_cos_f16_reduce_large_turns() {
    let sin_shader = build_valu_cs(&[vop1(0x060, 0, vgpr(1))]);
    let cos_shader = build_valu_cs(&[vop1(0x061, 0, vgpr(1))]);

    // Sanity-check the f16 bit encodings of large turns.
    assert_eq!(f16_to_f32(0x5BF8), 255.0);
    assert_eq!(f16_to_f32(0x5BFA), 255.25);
    assert_eq!(f16_to_f32(0x5BFC), 255.5);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);

    let sin_cases: &[(u16, Option<f32>)] = &[
        (0x5BF8, Some(0.0)),  // 255.0
        (0x5BFA, Some(1.0)),  // 255.25
        (0x5BFC, Some(0.0)),  // 255.5
        (0xDBFA, Some(-1.0)), // -255.25
        (0x7BFF, Some(0.0)),  // 65504.0 (largest finite f16, exact integer)
        (0x7E00, None),       // NaN
        (0x7C00, None),       // +inf
        (0xFC00, None),       // -inf
    ];
    let sin_inputs: Vec<[u32; 4]> = sin_cases
        .iter()
        .map(|&(x, _)| [u32::from(x), 0, 0, 0])
        .collect();
    run_cases(&sin_shader, &sin_inputs, |backend, i, inp, got| {
        let expect = sin_cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => {
                let got_f = f16_to_f32(got_h);
                assert!(
                    (got_f - want).abs() < 1e-3,
                    "{backend}: v_sin_f16({:#06x} = {}) = {got_f} ({got_h:#06x}), want {want}",
                    inp[0],
                    f16_to_f32(inp[0] as u16),
                );
            }
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_sin_f16({:#06x}) = {got_h:#06x}, want NaN",
                inp[0],
            ),
        }
    });

    let cos_cases: &[(u16, Option<f32>)] = &[
        (0x5BF8, Some(1.0)),  // 255.0
        (0x5BFA, Some(0.0)),  // 255.25
        (0x5BFC, Some(-1.0)), // 255.5
        (0x7BFF, Some(1.0)),  // 65504.0 (largest finite f16, exact integer)
        (0x7E00, None),       // NaN
        (0x7C00, None),       // +inf
        (0xFC00, None),       // -inf
    ];
    let cos_inputs: Vec<[u32; 4]> = cos_cases
        .iter()
        .map(|&(x, _)| [u32::from(x), 0, 0, 0])
        .collect();
    run_cases(&cos_shader, &cos_inputs, |backend, i, inp, got| {
        let expect = cos_cases[i].1;
        let got_h = got as u16;
        match expect {
            Some(want) => {
                let got_f = f16_to_f32(got_h);
                assert!(
                    (got_f - want).abs() < 1e-3,
                    "{backend}: v_cos_f16({:#06x} = {}) = {got_f} ({got_h:#06x}), want {want}",
                    inp[0],
                    f16_to_f32(inp[0] as u16),
                );
            }
            None => assert!(
                is_f16_nan(got_h),
                "{backend}: v_cos_f16({:#06x}) = {got_h:#06x}, want NaN",
                inp[0],
            ),
        }
    });
}

/// A 32-bit literal in a signed 64-bit operand is sign-extended (an
/// unsigned one's is zero-extended): -100 compared with `v[1:2]`, and
/// shifted by `s_ashr_i64`.
#[test]
fn signed_64_bit_operands_sign_extend_their_literal() {
    const MINUS_100: u32 = -100_i32 as u32;
    let check = |name: &str, body: &[u32], cases: &[([u32; 4], u32)]| {
        let shader = build_valu_cs(body);
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
        run_cases(&shader, &inputs, |backend, i, inp, got| {
            let want = cases[i].1;
            assert_eq!(got, want, "{backend}: {name} {inp:x?}");
        });
    };
    // v_cmp_*_i64 s6, v[1:2], -100 (VOP3, literal src1), then
    // v_cndmask_b32 v0, 0, 1, s6.
    let compare = |op: u16| {
        let [a, b] = vop3(op, 6, vgpr(1), 255, 0);
        let [c, d] = vop3(0x101, 0, 0x80, 0x81, sgpr(6));
        [a, b, MINUS_100, c, d]
    };
    // An i64 as the two input dwords of `v[1:2]`.
    let pair = |n: i64| [n as u32, (n >> 32) as u32, 0, 0];
    let eq = [(pair(-100), 1), ([MINUS_100, 0, 0, 0], 0), (pair(0), 0)];
    check("v_cmp_eq_i64", &compare(0x0A2), &eq);
    let lt = [(pair(-200), 1), (pair(-50), 0), (pair(0), 0)];
    check("v_cmp_lt_i64", &compare(0x0A1), &lt);
    // s_ashr_i64 s[6:7], -100, 4; v_mov_b32 v0, s7: the high dword.
    let ashr = [sop2(0x23, 6, 255, 0x84), MINUS_100, vop1(0x001, 0, sgpr(7))];
    check("s_ashr_i64", &ashr, &[([0; 4], u32::MAX)]);
}

/// `v_mad_i64_i32` sign-extends a 32-bit literal in `src2` (`S2.i64`), while
/// `v_mad_u64_u32` zero-extends it (`S2.u64`).
#[test]
fn mad_i64_i32_sign_extends_literal_addend() {
    const MINUS_100: u32 = -100_i32 as u32;
    // VOP3B `v_mad_* v[5:6], s6, v1, v2, -100`; return the high dword `v6`.
    let high_dword = |op: u16| {
        let [a, b] = vop3(op, 5, vgpr(1), vgpr(2), 255);
        [a | 6 << 8, b, MINUS_100, vop1(0x001, 0, vgpr(6))]
    };
    let check = |name: &str, op: u16, cases: &[([u32; 4], u32)]| {
        let shader = build_valu_cs(&high_dword(op));
        let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
        run_cases(&shader, &inputs, |backend, i, inp, got| {
            assert_eq!(got, cases[i].1, "{backend}: {name} {inp:x?}");
        });
    };
    check(
        "v_mad_i64_i32",
        0x177,
        &[
            ([0, 0, 0, 0], u32::MAX),
            ([10, 10, 0, 0], 0),
            ([(-100_000_i32) as u32, 100_000, 0, 0], 0xFFFF_FFFD),
        ],
    );
    check(
        "v_mad_u64_u32",
        0x176,
        &[([0, 0, 0, 0], 0), ([10, 10, 0, 0], 1)],
    );
}

#[test]
fn bfe_signed_and_unsigned_match_rdna2() {
    // v_bfe_i32 v0, v1, v2, v3 (VOP3 opcode 0x149)
    let v_signed = build_valu_cs(&vop3(0x149, 0, vgpr(1), vgpr(2), vgpr(3)));
    // v_bfe_u32 v0, v1, v2, v3 (VOP3 opcode 0x148)
    let v_unsigned = build_valu_cs(&vop3(0x148, 0, vgpr(1), vgpr(2), vgpr(3)));
    // s_bfe_i32 s6, s0, s1 (SOP2 opcode 0x28: s1 = off[4:0] | width[22:16]); v_mov_b32 v0, s6
    let s_signed = build_valu_cs(&[sop2(0x28, 6, 0, 1), vop1(0x001, 0, sgpr(6))]);
    // s_bfe_u32 s6, s0, s1 (SOP2 opcode 0x27: s1 = off[4:0] | width[22:16]); v_mov_b32 v0, s6
    let s_unsigned = build_valu_cs(&[sop2(0x27, 6, 0, 1), vop1(0x001, 0, sgpr(6))]);
    // SCC = (result != 0), consumed by s_cselect_b32 s7, s2, s3.
    let s_signed_scc = build_valu_cs(&[
        sop2(0x28, 6, 0, 1),
        sop2(0x0A, 7, 2, 3),
        vop1(0x001, 0, sgpr(7)),
    ]);
    let s_unsigned_scc = build_valu_cs(&[
        sop2(0x27, 6, 0, 1),
        sop2(0x0A, 7, 2, 3),
        vop1(0x001, 0, sgpr(7)),
    ]);

    let signed_cases: &[([u32; 4], u32)] = &[
        // Field crosses bit 31: extends from bit 31.
        ([0xd2f9_0159, 28, 16, 0], 0xffff_fffd),
        ([0x8000_0000, 31, 4, 0], 0xffff_ffff),
        ([0x7000_0000, 28, 8, 0], 0x0000_0007),
        // Normal fields inside 32 bits.
        ([0x0000_0080, 4, 4, 0], 0xffff_fff8),
        ([0x0000_0070, 4, 4, 0], 0x0000_0007),
        // Edge widths: 0 yields 0; v_bfe masks width to 5 bits (32 -> 0),
        // while 31 extracts all remaining bits from offset 4.
        ([0xffff_ffff, 4, 0, 0], 0),
        ([0x8000_0000, 4, 31, 0], 0xf800_0000),
    ];
    let v_in: Vec<[u32; 4]> = signed_cases.iter().map(|c| c.0).collect();
    run_cases(&v_signed, &v_in, |backend, i, inp, got| {
        let want = signed_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_bfe_i32({:#010x}, {}, {}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });
    // v_bfe_{i32,u32} width is 5-bit (src2[4:0]), so width=32 wraps to 0.
    for (name, shader) in [("v_bfe_i32", &v_signed), ("v_bfe_u32", &v_unsigned)] {
        run_cases(shader, &[[0x8000_0000, 4, 32, 0]], |backend, _, _, got| {
            assert_eq!(got, 0, "{backend}: {name} width 32 should mask to 0");
        });
    }

    const WHEN_NZ: u32 = 0xAAAA_5555;
    const WHEN_ZERO: u32 = 0x1111_2222;
    let pack = |off: u32, width: u32| (off & 31) | ((width & 0x7F) << 16);

    // s_bfe_i32 width is 7-bit (src1[22:16]), so widths >= 32 keep all remaining bits
    // with sign extension from bit 31 (including width=64 where width & 31 == 0).
    let mut s_cases = signed_cases.to_vec();
    s_cases.extend([
        ([0x8000_0000, 4, 32, 0], 0xf800_0000),
        ([0x8000_0000, 0, 32, 0], 0x8000_0000),
        ([0x8000_0000, 4, 64, 0], 0xf800_0000),
        ([0xd2f9_0159, 28, 127, 0], 0xffff_fffd),
        ([0x0000_000f, 4, 32, 0], 0),
    ]);
    let mut s_in: Vec<[u32; 4]> = s_cases
        .iter()
        .map(|&(inp, _)| [inp[0], pack(inp[1], inp[2]), WHEN_NZ, WHEN_ZERO])
        .collect();
    // Unused bits src1[15:5] and src1[31:23] are ignored by hardware.
    s_cases.push(([0x8000_0000, 4, 32, 0], 0xf800_0000));
    s_in.push([0x8000_0000, 0xFF80_FFE0 | pack(4, 32), WHEN_NZ, WHEN_ZERO]);
    s_cases.push(([0xffff_ffff, 4, 0, 0], 0));
    s_in.push([0xffff_ffff, 0xFF80_FFE4, WHEN_NZ, WHEN_ZERO]);
    run_cases(&s_signed, &s_in, |backend, i, inp, got| {
        let want = s_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: s_bfe_i32({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });
    run_cases(&s_signed_scc, &s_in, |backend, i, inp, got| {
        let want = if s_cases[i].1 != 0 {
            WHEN_NZ
        } else {
            WHEN_ZERO
        };
        assert_eq!(
            got, want,
            "{backend}: s_bfe_i32 SCC({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });

    let unsigned_cases: &[([u32; 4], u32)] = &[
        ([0xd2f9_0159, 28, 16, 0], 0x0000_000d),
        ([0x8000_0000, 31, 4, 0], 0x0000_0001),
        ([0x0000_0080, 4, 4, 0], 0x0000_0008),
        ([0xffff_ffff, 4, 0, 0], 0),
        ([0x8000_0000, 4, 31, 0], 0x0800_0000),
    ];
    let u_in: Vec<[u32; 4]> = unsigned_cases.iter().map(|c| c.0).collect();
    run_cases(&v_unsigned, &u_in, |backend, i, inp, got| {
        let want = unsigned_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_bfe_u32({:#010x}, {}, {}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1], inp[2],
        );
    });

    // s_bfe_u32 width is 7-bit (src1[22:16]): widths >= 32 shift without sign extension.
    let mut su_cases = unsigned_cases.to_vec();
    su_cases.extend([
        ([0x8000_0000, 4, 32, 0], 0x0800_0000),
        ([0x8000_0000, 0, 32, 0], 0x8000_0000),
        ([0x8000_0000, 4, 64, 0], 0x0800_0000),
        ([0xd2f9_0159, 28, 127, 0], 0x0000_000d),
        ([0x0000_000f, 4, 32, 0], 0),
    ]);
    let mut su_in: Vec<[u32; 4]> = su_cases
        .iter()
        .map(|&(inp, _)| [inp[0], pack(inp[1], inp[2]), WHEN_NZ, WHEN_ZERO])
        .collect();
    su_cases.push(([0x8000_0000, 4, 32, 0], 0x0800_0000));
    su_in.push([0x8000_0000, 0xFF80_FFE0 | pack(4, 32), WHEN_NZ, WHEN_ZERO]);
    su_cases.push(([0xffff_ffff, 4, 0, 0], 0));
    su_in.push([0xffff_ffff, 0xFF80_FFE4, WHEN_NZ, WHEN_ZERO]);
    run_cases(&s_unsigned, &su_in, |backend, i, inp, got| {
        let want = su_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: s_bfe_u32({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });
    run_cases(&s_unsigned_scc, &su_in, |backend, i, inp, got| {
        let want = if su_cases[i].1 != 0 {
            WHEN_NZ
        } else {
            WHEN_ZERO
        };
        assert_eq!(
            got, want,
            "{backend}: s_bfe_u32 SCC({:#010x}, {:#010x}) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });

    // Literal src1 (`0xFF` followed by 32-bit immediate) for both s_bfe_u32 and s_bfe_i32:
    // offset=4 (with ignored bits [15:5]), width=32/64/0 (with ignored bits [31:23]).
    let literals: [(u8, u32, u32, u32, u32); 6] = [
        (0x27, 0x8020_FFE4, 0x8000_0000, 0x0800_0000, WHEN_NZ),
        (0x28, 0x8020_FFE4, 0x8000_0000, 0xf800_0000, WHEN_NZ),
        (0x27, 0x0040_001C, 0xd2f9_0159, 0x0000_000d, WHEN_NZ),
        (0x28, 0x0040_001C, 0xd2f9_0159, 0xffff_fffd, WHEN_NZ),
        (0x27, 0xFF80_FFE4, 0xffff_ffff, 0, WHEN_ZERO),
        (0x28, 0xFF80_FFE4, 0xffff_ffff, 0, WHEN_ZERO),
    ];
    for (op, lit, src0, want, want_scc) in literals {
        let val_cs = build_valu_cs(&[sop2(op, 6, 0, 255), lit, vop1(0x001, 0, sgpr(6))]);
        run_cases(&val_cs, &[[src0, 0, 0, 0]], |backend, _, _, got| {
            assert_eq!(
                got, want,
                "{backend}: literal sop2({op:#x}, {src0:#010x}, {lit:#010x}) = {got:#010x}, want {want:#010x}",
            );
        });
        let scc_cs = build_valu_cs(&[
            sop2(op, 6, 0, 255),
            lit,
            sop2(0x0A, 7, 2, 3),
            vop1(0x001, 0, sgpr(7)),
        ]);
        run_cases(
            &scc_cs,
            &[[src0, 0, WHEN_NZ, WHEN_ZERO]],
            |backend, _, _, got| {
                assert_eq!(
                    got, want_scc,
                    "{backend}: literal sop2({op:#x}) SCC({src0:#010x}, {lit:#010x}) = {got:#010x}",
                );
            },
        );
    }
}

#[test]
fn f16_omod_applies_before_clamp() {
    // VOP3 v_add_f16 (0x132 = 0x100 + VOP2 0x32): v0 = (v1 + v2) * omod [clamp]
    let mul2 = build_valu_cs(&vop3_mod(0x132, 0, vgpr(1), vgpr(2), 0, 0, 0, 1, false));
    let mul4 = build_valu_cs(&vop3_mod(0x132, 0, vgpr(1), vgpr(2), 0, 0, 0, 2, false));
    let div2 = build_valu_cs(&vop3_mod(0x132, 0, vgpr(1), vgpr(2), 0, 0, 0, 3, false));
    let div2_clamp = build_valu_cs(&vop3_mod(0x132, 0, vgpr(1), vgpr(2), 0, 0, 0, 3, true));

    // f16 constants: 0.25=0x3400, 0.5=0x3800, 0.75=0x3A00, 1.0=0x3C00, 1.5=0x3E00, 2.0=0x4000, -0.5=0xB800
    run_cases(
        &mul2,
        &[[0x3400, 0x3800, 0, 0]], // (0.25 + 0.5) * 2 = 1.5 (0x3E00)
        |backend, _, _, got| {
            assert_eq!(got as u16, 0x3E00, "{backend}: v_add_f16 mul:2");
        },
    );
    run_cases(
        &mul4,
        &[[0x3400, 0x3400, 0, 0]], // (0.25 + 0.25) * 4 = 2.0 (0x4000)
        |backend, _, _, got| {
            assert_eq!(got as u16, 0x4000, "{backend}: v_add_f16 mul:4");
        },
    );
    run_cases(
        &div2,
        &[[0x3E00, 0x3E00, 0, 0]], // (1.5 + 1.5) / 2 = 1.5 (0x3E00)
        |backend, _, _, got| {
            assert_eq!(got as u16, 0x3E00, "{backend}: v_add_f16 div:2");
        },
    );
    // Ordering check: (0.75 + 0.75) = 1.5; div:2 before clamp gives 0.75 (0x3A00),
    // whereas clamp before div:2 would give 0.5 (0x3800).
    let clamp_cases: &[(u16, u16, u16)] = &[
        (0x3A00, 0x3A00, 0x3A00), // (0.75 + 0.75) / 2 = 0.75 -> 0.75
        (0x3E00, 0x3E00, 0x3C00), // (1.5 + 1.5) / 2 = 1.5 -> clamped to 1.0
        (0xB800, 0xB800, 0x0000), // (-0.5 + -0.5) / 2 = -0.5 -> clamped to 0.0
    ];
    let inputs: Vec<[u32; 4]> = clamp_cases
        .iter()
        .map(|&(a, b, _)| [u32::from(a), u32::from(b), 0, 0])
        .collect();
    run_cases(&div2_clamp, &inputs, |backend, i, _, got| {
        let want = clamp_cases[i].2;
        assert_eq!(
            got as u16, want,
            "{backend}: v_add_f16 div:2 clamp case {i}: got {:#06x}, want {want:#06x}",
            got as u16,
        );
    });
}

#[test]
fn cvt_16bit_int_from_f16_saturates_and_honors_modifiers() {
    // VOP3 v_cvt_u16_f16 = 0x1D2 (0x180 + VOP1 0x52)
    // VOP3 v_cvt_i16_f16 = 0x1D3 (0x180 + VOP1 0x53)
    let cvt_u16 = build_valu_cs(&vop3_mod(0x1D2, 0, vgpr(1), 0, 0, 0, 0, 0, false));
    let cvt_u16_abs = build_valu_cs(&vop3_mod(0x1D2, 0, vgpr(1), 0, 0, 1, 0, 0, false));
    let cvt_i16 = build_valu_cs(&vop3_mod(0x1D3, 0, vgpr(1), 0, 0, 0, 0, 0, false));
    let cvt_i16_neg = build_valu_cs(&vop3_mod(0x1D3, 0, vgpr(1), 0, 0, 0, 1, 0, false));

    let u16_cases: &[(u16, u16)] = &[
        (0xBC00, 0),      // -1.0 -> 0
        (0xFC00, 0),      // -inf -> 0
        (0x7E00, 0),      // NaN -> 0
        (0x57BC, 123),    // 123.75 -> 123
        (0x7BFF, 65504),  // 65504.0 (max finite f16) -> 65504
        (0x7C00, 0xFFFF), // +inf -> 65535 (saturated)
    ];
    let u16_in: Vec<[u32; 4]> = u16_cases.iter().map(|&(x, _)| [u32::from(x), 0, 0, 0]).collect();
    run_cases(&cvt_u16, &u16_in, |backend, i, inp, got| {
        let want = u16_cases[i].1;
        assert_eq!(
            got as u16, want,
            "{backend}: v_cvt_u16_f16({:#06x}) = {:#06x}, want {want:#06x}",
            inp[0], got as u16,
        );
    });
    run_cases(
        &cvt_u16_abs,
        &[[0xD7BC, 0, 0, 0]], // |-123.75| -> 123
        |backend, _, _, got| {
            assert_eq!(got as u16, 123, "{backend}: v_cvt_u16_f16 |src0|");
        },
    );

    let i16_cases: &[(u16, u16)] = &[
        (0xFC00, 0x8000),       // -inf -> -32768
        (0xF8E2, 0x8000),       // -40000.0 -> -32768 (saturated, not wrapped)
        (0xD7BC, (-123i16) as u16), // -123.75 -> -123
        (0x7E00, 0),            // NaN -> 0
        (0x57BC, 123),          // 123.75 -> 123
        (0x78E2, 0x7FFF),       // +40000.0 -> 32767 (saturated, not wrapped)
        (0x7C00, 0x7FFF),       // +inf -> 32767
    ];
    let i16_in: Vec<[u32; 4]> = i16_cases.iter().map(|&(x, _)| [u32::from(x), 0, 0, 0]).collect();
    run_cases(&cvt_i16, &i16_in, |backend, i, inp, got| {
        let want = i16_cases[i].1;
        assert_eq!(
            got as u16, want,
            "{backend}: v_cvt_i16_f16({:#06x}) = {:#06x}, want {want:#06x}",
            inp[0], got as u16,
        );
    });
    run_cases(
        &cvt_i16_neg,
        &[[0x57BC, 0, 0, 0], [0x78E2, 0, 0, 0]], // -(123.75) -> -123; -(40000.0) -> -32768
        |backend, i, _, got| {
            let want = [(-123i16) as u16, 0x8000][i];
            assert_eq!(got as u16, want, "{backend}: v_cvt_i16_f16 -src0 case {i}");
        },
    );
}

const S_BARRIER: u32 = 0xBF8A_0000;

/// VOP2 `op vdst, src0, vsrc1`.
const fn vop2(op: u8, vdst: u8, src0: u16, vsrc1: u8) -> u32 {
    (op as u32 & 0x3F) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// DS `op vdst, addr, data0` at offset 0.
const fn ds(op: u8, vdst: u8, addr: u8, data0: u8) -> [u32; 2] {
    [
        0x36 << 26 | (op as u32) << 18,
        (vdst as u32) << 24 | (data0 as u32) << 8 | addr as u32,
    ]
}

const DS_WRITE_B32: u8 = 0x0D;
const DS_MIN_F32: u8 = 0x12;
const DS_MAX_F32: u8 = 0x13;
const DS_MIN_RTN_F32: u8 = 0x32;
const DS_MAX_RTN_F32: u8 = 0x33;
const DS_READ_B32: u8 = 0x36;

/// What RDNA2 writes for `ds_max_f32` / `ds_min_f32` over a dword holding
/// `old` with `data` (bits), as measured on gfx1036 with f32 denormals kept:
/// an sNaN, data first, then memory, is written quieted; otherwise a NaN
/// loses to a number (two quiet NaNs give the data); numbers compare as
/// floats with -0 below +0.
fn lds_min_max_ref(old: u32, data: u32, max: bool) -> u32 {
    let nan = |x: u32| x & 0x7FFF_FFFF > 0x7F80_0000;
    let snan = |x: u32| nan(x) && x & 0x40_0000 == 0;
    let key = |x: u32| {
        let b = x as i32;
        if b < 0 { b ^ 0x7FFF_FFFF } else { b }
    };
    if snan(data) {
        return data | 0x40_0000;
    }
    if snan(old) {
        return old | 0x40_0000;
    }
    match (nan(data), nan(old)) {
        (true, true) | (false, true) => return data,
        (true, false) => return old,
        (false, false) => {}
    }
    let take = if max {
        key(data) > key(old)
    } else {
        key(data) < key(old)
    };
    if take { data } else { old }
}

#[test]
fn ds_min_max_f32_order_floats_and_return_the_old_value() {
    let values = [
        0.0f32,
        -0.0,
        1.0,
        -1.0,
        2.5,
        -2.5,
        1e-30,
        -1e-30,
        f32::from_bits(1), // denormal
        f32::from_bits(0x8000_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
    ];
    // Quiet and signalling NaNs of both signs, in memory and as data.
    let nans = [
        0x7FC0_0000u32,
        0xFFC0_0000,
        0x7F80_0001,
        0xFFA0_0000,
        0x7FBF_FFFF,
    ];
    let bits: Vec<u32> = values.iter().map(|v| v.to_bits()).chain(nans).collect();
    let mut cases: Vec<[u32; 4]> = Vec::new();
    for &old in &bits {
        for &data in &bits {
            cases.push([old, data, 0, 0]);
        }
    }
    for (rtn, plain, max, what) in [
        (DS_MAX_RTN_F32, DS_MAX_F32, true, "ds_max"),
        (DS_MIN_RTN_F32, DS_MIN_F32, false, "ds_min"),
    ] {
        // v5 = 0; LDS[v5] = v1; the atomic with v2; v0 = the old value
        // (rtn) or the dword afterwards (read back).
        let mut returns_old = vec![vop1(0x001, 5, 0x80)];
        returns_old.extend(ds(DS_WRITE_B32, 0, 5, 1));
        returns_old.extend(ds(rtn, 0, 5, 2));
        let mut returns_new = vec![vop1(0x001, 5, 0x80)];
        returns_new.extend(ds(DS_WRITE_B32, 0, 5, 1));
        returns_new.extend(ds(plain, 0, 5, 2));
        returns_new.extend(ds(DS_READ_B32, 0, 5, 0));
        for (body, old_result) in [(returns_old, true), (returns_new, false)] {
            // One thread with LDS declares WaveSize(32), which WARP's
            // pipeline creation refuses: hardware only (the 64-thread test
            // below runs on WARP too).
            let shader = build_cs(&body, 1, 512);
            run_cases_on(
                &shader,
                &cases,
                &[("hardware", false)],
                |backend, _, inp, got| {
                    let (old, data) = (f32::from_bits(inp[0]), f32::from_bits(inp[1]));
                    let want = if old_result {
                        inp[0]
                    } else {
                        lds_min_max_ref(inp[0], inp[1], max)
                    };
                    assert_eq!(
                        got,
                        want,
                        "{backend}: {what}_f32 on {old:e} [{:#010x}] with {data:e} [{:#010x}] gave {got:#010x}, want {want:#010x} ({})",
                        inp[0],
                        inp[1],
                        if old_result {
                            "old value"
                        } else {
                            "dword after"
                        },
                    );
                },
            );
        }
    }
}

#[test]
fn ds_min_max_f32_are_atomic_across_waves() {
    // 64 threads (two host waves of 32 or one of 64): LDS[0] = v1, then
    // every thread applies (thread - 32) as a float; v0 = LDS[0].
    for (op, max, init, want) in [
        (DS_MAX_F32, true, f32::NEG_INFINITY, 31.0f32),
        (DS_MAX_F32, true, 100.0, 100.0),
        (DS_MIN_F32, false, f32::INFINITY, -32.0),
        (DS_MIN_F32, false, -0.0, -32.0),
    ] {
        let mut body = vec![vop1(0x001, 5, 0x80)];
        body.extend(ds(DS_WRITE_B32, 0, 5, 1));
        body.push(S_BARRIER);
        body.push(vop2(0x26, 6, vgpr(0), 3)); // v_sub_nc_u32 v6, v0, v3
        body.push(vop1(0x005, 6, vgpr(6))); // v_cvt_f32_i32
        body.extend(ds(op, 0, 5, 6));
        body.push(S_BARRIER);
        body.extend(ds(DS_READ_B32, 0, 5, 0));
        let shader = build_cs(&body, 64, 512);
        run_cases(
            &shader,
            &[[init.to_bits(), 0, 32, 0]],
            |backend, _, _, got| {
                assert_eq!(
                    f32::from_bits(got),
                    want,
                    "{backend}: {} from {init} over 64 threads",
                    if max { "max" } else { "min" },
                );
            },
        );
    }
}

#[test]
fn v_cmp_class_f16_matches_rdna2() {
    // v_cmp_class_f16_e64 s6, v1, v2 (VOP3 opcode 0x08f); v_cndmask_b32_e64 v0, 0, 1, s6
    let cmp_lo = build_valu_cs(&[
        vop3(0x08f, 6, vgpr(1), vgpr(2), 0)[0],
        vop3(0x08f, 6, vgpr(1), vgpr(2), 0)[1],
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[0],
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[1],
    ]);
    // Same with op_sel:[1,0] (high half of v1) + neg on src0 (bit 29 of w1).
    let [mut w0, mut w1] = vop3(0x08f, 6, vgpr(1), vgpr(2), 0);
    w0 |= 1 << 11; // opsel[0] = 1 (high half)
    w1 |= 1 << 29; // neg[0] = 1
    let cmp_hi_neg = build_valu_cs(&[
        w0,
        w1,
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[0],
        vop3(0x101, 0, 0x80, 0x81, sgpr(6))[1],
    ]);

    // All 10 IEEE-754 binary16 classes: bit k corresponds to class k.
    let classes: &[(u32, u32)] = &[
        (0x7C01, 0), // sNaN (+sNaN, quiet bit 0x0200 clear)
        (0xFDFF, 0), // -sNaN (sign ignored for NaNs)
        (0x7E00, 1), // +qNaN
        (0xFE01, 1), // -qNaN
        (0xFC00, 2), // -inf
        (0xBC00, 3), // -normal (-1.0)
        (0x8001, 4), // -denormal
        (0x8000, 5), // -0.0
        (0x0000, 6), // +0.0
        (0x0001, 7), // +denormal
        (0x3C00, 8), // +normal (+1.0)
        (0x7C00, 9), // +inf
    ];
    let mut cases = Vec::new();
    for &(bits, cls) in classes {
        // Exact class bit -> true; complement of class bit across all 10 bits -> false.
        cases.push(([bits, 1u32 << cls, 0, 0], 1u32));
        cases.push(([bits, 0x3FF & !(1u32 << cls), 0, 0], 0u32));
    }
    let inputs: Vec<[u32; 4]> = cases.iter().map(|c| c.0).collect();
    run_cases(&cmp_lo, &inputs, |backend, i, inp, got| {
        let want = cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cmp_class_f16({:#06x}, {:#05x}) = {got}, want {want}",
            inp[0], inp[1],
        );
    });

    // High half with neg: high half 0x3C00 (+1.0) negated -> -normal (class 3);
    // high half 0x7C01 (+sNaN) negated -> still sNaN (class 0, not quieted).
    let hi_cases: &[([u32; 4], u32)] = &[
        ([0x3C00_0000, 1 << 3, 0, 0], 1),
        ([0x3C00_0000, 1 << 8, 0, 0], 0),
        ([0x7C01_FFFF, 1 << 0, 0, 0], 1),
        ([0x7C01_FFFF, 1 << 1, 0, 0], 0),
    ];
    let hi_in: Vec<[u32; 4]> = hi_cases.iter().map(|c| c.0).collect();
    run_cases(&cmp_hi_neg, &hi_in, |backend, i, inp, got| {
        let want = hi_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cmp_class_f16(-hi({:#010x}), {:#05x}) = {got}, want {want}",
            inp[0], inp[1],
        );
    });
}

#[test]
fn v_cvt_f32_f64_matches_ieee754() {
    // v_cvt_f32_f64 v0, v[1:2] (VOP1 opcode 0x00f -> VOP3 opcode 0x18f).
    let plain = build_valu_cs(&[vop1(0x00f, 0, vgpr(1))]);
    // Same with abs + neg on src0 (VOP3: abs[0] = bit 8 of w0, neg[0] = bit 29 of w1).
    let [mut w0, mut w1] = vop3(0x18f, 0, vgpr(1), 0, 0);
    w0 |= 1 << 8;
    w1 |= 1 << 29;
    let neg_abs = build_valu_cs(&[w0, w1]);

    let values: &[f64] = &[
        0.0,
        -0.0,
        1.0,
        -1.0,
        3.5,
        -123456.75,
        // Tie-to-even: even mantissa stays, odd mantissa rounds up.
        f64::from_bits(0x3FF0_0000_1000_0000), // 1.0 + 0.5 ulp(f32) -> 1.0
        f64::from_bits(0x3FF0_0000_3000_0000), // (1.0 + 1 ulp) + 0.5 ulp -> 1.0 + 2 ulp
        f64::from_bits(0x3FF0_0000_1000_0001), // > 0.5 ulp -> rounds up
        // Largest finite f32 and overflow to +Inf / -Inf.
        f64::from(f32::MAX),
        f64::from(f32::MAX) * 1.000_001,
        -f64::from(f32::MAX) * 1.000_001,
        1e300,
        // Subnormal range (exp64 in [874, 896]), including carry into smallest normal.
        f64::from(f32::MIN_POSITIVE),
        f64::from(f32::MIN_POSITIVE) * 0.5,
        f64::from(f32::MIN_POSITIVE) * 0.75,
        f64::from(f32::from_bits(0x007F_FFFF)),
        f64::from_bits(0x380F_FFFF_F000_0000), // max subnormal + 0.5 ulp -> min normal
        // exp64 == 873: exact 2^-150 ties to 0; strictly greater rounds to min subnormal (1).
        f64::from_bits(0x3690_0000_0000_0000),
        f64::from_bits(0x3690_0000_0000_0001),
        f64::from_bits(0xB690_0000_0000_0001),
        // Deep underflow -> +/-0.0.
        1e-200,
        -1e-200,
        // Infinities and NaNs.
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x7FF8_0000_0000_0000), // +qNaN
        f64::from_bits(0x7FF0_0000_0000_0001), // +sNaN -> quieted
    ];
    let inputs: Vec<[u32; 4]> = values
        .iter()
        .map(|&x| {
            let b = x.to_bits();
            [b as u32, (b >> 32) as u32, 0, 0]
        })
        .collect();
    run_cases(&plain, &inputs, |backend, i, _, got| {
        let x = values[i];
        let want = (x as f32).to_bits();
        if x.is_nan() {
            assert!(
                f32::from_bits(got).is_nan() && (got & 0x0040_0000) != 0,
                "{backend}: v_cvt_f32_f64({:#018x}) = {got:#010x}, expected qNaN",
                x.to_bits(),
            );
        } else {
            assert_eq!(
                got, want,
                "{backend}: v_cvt_f32_f64({x} / {:#018x}) = {got:#010x}, want {want:#010x}",
                x.to_bits(),
            );
        }
    });

    // -|x| via VOP3 abs + neg modifiers.
    let mod_values: &[f64] = &[2.5, -2.5, 0.0, f64::INFINITY];
    let mod_in: Vec<[u32; 4]> = mod_values
        .iter()
        .map(|&x| {
            let b = x.to_bits();
            [b as u32, (b >> 32) as u32, 0, 0]
        })
        .collect();
    run_cases(&neg_abs, &mod_in, |backend, i, _, got| {
        let x = mod_values[i];
        let want = (-(x.abs()) as f32).to_bits();
        assert_eq!(
            got, want,
            "{backend}: v_cvt_f32_f64(-|{x}|) = {got:#010x}, want {want:#010x}",
        );
    });
}

#[test]
fn whole_wave_f64_sum_and_cvt_f32_f64() {
    let s_or_saveexec_b32 =
        |sdst: u8, src0: u8| 0xBE80_0000 | (sdst as u32) << 16 | 0x3D << 8 | src0 as u32;
    let v_mov_dpp8 = |vdst: u8, vsrc: u8, sel: u32| [vop1(0x001, vdst, 0xE9), vsrc as u32 | (sel << 8)];
    let v_mov_row_mirror = |vdst: u8, vsrc: u8| {
        [
            vop1(0x001, vdst, 0xFA),
            vsrc as u32 | (0x140 << 8) | (1 << 19) | (0xF << 24) | (0xF << 28),
        ]
    };

    let mut words = Vec::new();
    words.push(s_mov_b32(5, 0x80));
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    // Per-lane f64 input in v[6:7] = (s0, s1).
    words.push(vop1(0x001, 6, sgpr(0)));
    words.push(vop1(0x001, 7, sgpr(1)));
    // Whole-wave f64 sum over Wave32 with s_mov_b32 copy before EXEC restore.
    words.push(s_or_saveexec_b32(12, 0xC1));
    words.extend_from_slice(&vop3(0x101, 2, 0x80, vgpr(6), sgpr(12)));
    words.extend_from_slice(&vop3(0x101, 3, 0x80, vgpr(7), sgpr(12)));
    for sel in [14570689u32, 9658386, 2340] {
        words.extend_from_slice(&v_mov_dpp8(4, 2, sel));
        words.extend_from_slice(&v_mov_dpp8(5, 3, sel));
        words.extend_from_slice(&vop3(0x164, 2, vgpr(4), vgpr(2), 0)); // v_add_f64
    }
    words.extend_from_slice(&v_mov_row_mirror(4, 2));
    words.extend_from_slice(&v_mov_row_mirror(5, 3));
    words.extend_from_slice(&vop3(0x164, 2, vgpr(4), vgpr(2), 0));
    words.extend_from_slice(&vop3(0x378, 4, vgpr(2), 0x80, 0x80)); // v_permlanex16_b32
    words.extend_from_slice(&vop3(0x378, 5, vgpr(3), 0x80, 0x80));
    words.extend_from_slice(&vop3(0x164, 2, vgpr(4), vgpr(2), 0));
    words.extend_from_slice(&vop3(0x360, 14, vgpr(2), 0x80, 0)); // v_readlane_b32 s14, v2, 0
    words.extend_from_slice(&vop3(0x360, 15, vgpr(3), 0x80, 0)); // v_readlane_b32 s15, v3, 0
    words.push(s_mov_b32(16, 14));
    words.push(s_mov_b32(17, 15));
    words.push(s_mov_b32(126, 12)); // restore exec_lo
    words.push(vop1(0x00f, 0, sgpr(16))); // v_cvt_f32_f64 v0, s[16:17]
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);

    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 12,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [4, 1, 1],
        }),
        code,
    };

    // Lowered for the D3D12 host and for vkback ([`both`]).
    let shader = both(|| {
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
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
        .expect("lower");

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
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            let mut copy = shader.dxil.clone();
            v.validate(&mut copy).expect("DXIL validation failed");
        }
        shader
    });

    let cases: &[(f64, f32)] = &[(1.25, 5.0), (-0.75, -3.0)];
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    for (label, warp) in [("hardware", false), ("warp", true)].into_iter().filter(|_| d3d12_on()) {
        let Ok(host) = Host::new(warp) else {
            continue;
        };
        let (root, pso) = match host.compute_pipeline(&shader) {
            Ok(p) => p,
            // WARP does not support fixed WaveSize(32) on SM 6.6.
            Err(e) if warp => {
                eprintln!("{label}: compute_pipeline skipped ({e})");
                continue;
            }
            Err(e) => panic!("{label}: compute_pipeline failed: {e}"),
        };
        for &(x, want) in cases {
            let b = x.to_bits();
            let inputs = [b as u32, (b >> 32) as u32, 0, 0];
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                ud[u.index as usize] = match (u.root, u.slot) {
                    (RootType::Constants, 0) => inputs[u.dword as usize],
                    (RootType::Table, 1) => 0,
                    other => panic!("unexpected user data {other:?}"),
                };
            }
            let out = host
                .dispatch(
                    &root,
                    &pso,
                    &Dispatch {
                        roots: vec![(0, Root::Constants(ud))],
                        views: &[View::RawUav(1)],
                        samplers: &[],
                        groups: [1, 1, 1],
                    },
                )
                .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
            assert_eq!(
                out[0][0],
                want.to_bits(),
                "{label}: wave f64 sum({x}) = {:#010x}, want {:#010x}",
                out[0][0],
                want.to_bits(),
            );
        }
    }
    if let Some(vk) = Vulkan::new(&shader) {
        for &(x, want) in cases {
            let b = x.to_bits();
            let out = vk
                .dispatch(&Dispatch {
                    roots: vec![(0, Root::Constants(user_data(&shader, [b as u32, (b >> 32) as u32, 0, 0])))],
                    views: &[View::RawUav(1)],
                    samplers: &[],
                    groups: [1, 1, 1],
                })
                .unwrap_or_else(|e| panic!("vulkan: dispatch failed: {e}"));
            assert_eq!(out[0][0], want.to_bits(), "vulkan: wave f64 sum({x}) = {:#010x}, want {:#010x}", out[0][0], want.to_bits());
        }
    }
}

/// Whether the hardware adapter is an AMD RDNA card's: what the translator
/// writes for one ([`super::rdna`]) holds there.
fn rdna_card() -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::*;
    let Ok(host) = Host::new(false) else { return false };
    let mut waves = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // SAFETY: plain queries.
    unsafe {
        let amd = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|f| f.EnumAdapterByLuid::<IDXGIAdapter1>(host.device.GetAdapterLuid()))
            .and_then(|a| a.GetDesc1())
            .is_ok_and(|d| d.VendorId == 0x1002);
        amd && host
            .device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                (&raw mut waves).cast(),
                size_of_val(&waves) as u32,
            )
            .is_ok()
            && waves.WaveLaneCountMin == 32
            && waves.WaveLaneCountMax == 64
    }
}

/// The forms written for the console's own kind of hardware give, on such a
/// card, what the ones spelled out for every host give; a legacy product's
/// zero may have the other sign. `v_mad_legacy_f32` is not among them: since
/// 3ad8fffda it is fused as RDNA 2 runs it whatever the bits say
/// (`legacy_fmad`; `legacy_mad_fuses_its_product_and_flushes_its_sources`).
#[test]
fn rdna_forms_give_what_the_spelled_out_ones_give() {
    if !rdna_card() {
        eprintln!("no RDNA card; skipped");
        return;
    }
    const ONE: u16 = 242;
    const MINUS_ONE: u16 = 243;
    let (a, b, c) = (vgpr(1), vgpr(2), vgpr(3));
    let saturated = vop3_mod(0x110, 5, vgpr(1), vgpr(1), 0, 0, 0, 0, true);
    let two = |x: [u32; 2], y: [u32; 2]| [x, y].concat();
    let bodies: [(&str, Vec<u32>, bool); 13] = [
        ("max", vop3(0x110, 0, a, b, 0).to_vec(), true),
        ("min", vop3(0x10F, 0, a, b, 0).to_vec(), true),
        ("max3", vop3(0x154, 0, a, b, c).to_vec(), true),
        ("min3", vop3(0x151, 0, a, b, c).to_vec(), true),
        ("med3 0 1", vop3(0x157, 0, a, 128, ONE).to_vec(), true),
        ("med3 1 0", vop3(0x157, 0, ONE, a, 128).to_vec(), true),
        ("med3 1 -1", vop3(0x157, 0, ONE, MINUS_ONE, a).to_vec(), true),
        ("fract", vec![vop1(0x020, 0, a)], true),
        ("mul_legacy", vop3(0x107, 0, a, b, 0).to_vec(), false),
        ("mul_legacy by itself", vop3(0x107, 0, a, a, 0).to_vec(), false),
        ("mul_legacy by a constant", vop3(0x107, 0, a, MINUS_ONE, 0).to_vec(), false),
        ("mul_legacy of a saturated", two(saturated, vop3(0x107, 0, vgpr(5), b, 0)), false),
        ("max of a mul_legacy", two(vop3(0x107, 5, a, b, 0), vop3(0x110, 0, vgpr(5), c, 0)), false),
    ];
    let numbers = [0.0f32, -0.0, 1.0, -1.0, 0.3, -2.5e-7, 3e38, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let mut cases = Vec::new();
    for (i, x) in numbers.iter().enumerate() {
        for (j, y) in numbers.iter().enumerate() {
            let z = numbers[(3 * i + j) % numbers.len()];
            cases.push([x.to_bits(), y.to_bits(), z.to_bits(), 0]);
        }
    }
    for (name, body, exact) in bodies {
        // Per backend ("hardware", "vulkan"): the results without and with the RDNA forms.
        let mut got: std::collections::BTreeMap<String, [Vec<u32>; 2]> = Default::default();
        let mut written = Vec::new();
        for (k, bits) in [0, super::rdna::ALL].into_iter().enumerate() {
            lower::TEST_RDNA.set(Some(bits));
            let shader = build_valu_cs(&body);
            lower::TEST_RDNA.set(None);
            written.push(shader.dxil.clone());
            run_cases_on(&shader, &cases, &[("hardware", false)], |label, _, _, r| got.entry(label.to_owned()).or_default()[k].push(r));
        }
        // (By a constant, DX9_SEEN writes the rule out on every host: the spelled-out form.)
        if name != "mul_legacy by a constant" {
            assert_ne!(written[0], written[1], "{name}: written alike");
        }
        for (label, [without, with]) in &got {
            for (case, (&was, &is)) in cases.iter().zip(without.iter().zip(with)) {
                let (x, y) = (f32::from_bits(was), f32::from_bits(is));
                let same = was == is || x.is_nan() && y.is_nan() || !exact && x == 0.0 && y == 0.0;
                assert!(same, "{label}: {name} of {:?}: {x} ({was:#x}), now {y} ({is:#x})", case.map(f32::from_bits));
            }
        }
    }
}

/// `v_mad_legacy_f32` as RDNA 2 runs it: fused (`v_fma_legacy_f32`), with
/// flushed subnormal sources and the legacy zero-factor rule.
#[test]
fn legacy_mad_fuses_its_product_and_flushes_its_sources() {
    let mad = build_valu_cs(&vop3(0x140, 0, vgpr(1), vgpr(2), vgpr(3)));
    let cases = [
        // (1 + 2^-23) * (1 - 2^-23) - 1 is -2^-46 exactly: kept by one
        // rounding, lost when the product is rounded before the add.
        [0x3f80_0001, 0x3f7f_fffe, 0xbf80_0000, 0],
        // A subnormal source flushes to zero: subnormal * 1.0 + 0.0 == 0.0.
        [0x0000_0001, 0x3f80_0000, 0x0000_0000, 0],
        // A flushed subnormal factor triggers the legacy zero-factor rule with +inf.
        [0x0000_0001, 0x7f80_0000, 0x3f80_0000, 0],
        // A zero factor gives a +0 product even with an infinite factor.
        [0, 0x7f80_0000, 0x3f80_0000, 0],
    ];
    let want = [0xa880_0000u32, 0x0000_0000, 0x3f80_0000, 0x3f80_0000];
    if Host::new(false).is_err() && Host::new(true).is_err() {
        eprintln!("no SM 6.6 host or WARP device; skipped");
        return;
    }
    run_cases(&mad, &cases, |backend, i, _, got| {
        if backend == "warp" && i == 0 {
            // WARP rounds the product before the add; hardware's single
            // rounding is the reference for the fused form.
            eprintln!("{backend}: fused rounding differs on WARP; skipped");
            return;
        }
        assert_eq!(got, want[i], "{backend}: case {i}");
    });
}

/// Every f32 comparison (VOPC 0x000-0x00F: f, lt, eq, le, gt, lg, ge, o, u,
/// nge, nlg, ngt, nle, neq, nlt, tru) gives the IEEE answer for NaNs,
/// infinities and signed zeros. `o`, `u` and the `n` forms test NaN on the
/// bits, so a driver that takes fast-math operands as never NaN cannot fold
/// them away.
#[test]
fn every_f32_comparison_answers_nans_as_ieee() {
    let nan = f32::NAN.to_bits();
    let snan = 0x7F80_0001u32;
    let f = f32::to_bits;
    let values = [f(1.0), f(2.0), f(-0.0), f(0.0), f32::INFINITY.to_bits(), nan, snan];
    let mut pairs = Vec::new();
    for &a in &values {
        for &b in &values {
            pairs.push([a, b, 0, 0]);
        }
    }
    let ieee = |op: u16, a: f32, b: f32| -> bool {
        let un = a.is_nan() || b.is_nan();
        match op {
            0x0 => false,
            0x1 => a < b,
            0x2 => a == b,
            0x3 => a <= b,
            0x4 => a > b,
            0x5 => a < b || a > b,
            0x6 => a >= b,
            0x7 => !un,
            0x8 => un,
            0x9 => !(a >= b),
            0xA => !(a < b || a > b),
            0xB => !(a > b),
            0xC => !(a <= b),
            0xD => !(a == b),
            0xE => !(a < b),
            _ => true,
        }
    };
    for op in 0x000u16..=0x00F {
        // v_cmp_<op>_f32_e64 s20, v1, v2; v_cndmask_b32_e64 v0, 0, 1, s20
        let mut body = vop3(op, 20, vgpr(1), vgpr(2), 0x80).to_vec();
        body.extend_from_slice(&vop3(0x101, 0, 0x80, 0x81, sgpr(20)));
        let shader = build_valu_cs(&body);
        run_cases(&shader, &pairs, |backend, _, inp, got| {
            let want = u32::from(ieee(op, f32::from_bits(inp[0]), f32::from_bits(inp[1])));
            assert_eq!(got, want, "{backend}: v_cmp {op:#05x} ({:#010x}, {:#010x})", inp[0], inp[1]);
        });
    }
}

/// SCC after the SOP2 `op s12, s0, s1`, read back into `v0` through
/// `s_cselect_b32 s13, 1, 0`.
fn scc_after(op: u8) -> Both {
    build_valu_cs(&[
        sop2(op, 12, 0, 1),
        sop2(0x0A, 13, 129, 128), // s_cselect_b32 s13, 1, 0
        vop1(0x001, 0, sgpr(13)), // v_mov_b32 v0, s13
    ])
}

/// Checks the SCC that `op` leaves for each `(s0, s1, scc)`.
fn check_scc(name: &str, op: u8, cases: &[(u32, u32, u32)]) {
    let inputs: Vec<[u32; 4]> = cases.iter().map(|&(a, b, _)| [a, b, 0, 0]).collect();
    run_cases(&scc_after(op), &inputs, |backend, i, inp, got| {
        let want = cases[i].2;
        assert_eq!(
            got, want,
            "{backend}: SCC after {name}({:#010x}, {:#010x}) = {got}, want {want}",
            inp[0], inp[1],
        );
    });
}

#[test]
fn s_min_and_s_max_set_scc_when_src0_is_chosen() {
    let m1 = (-1i32) as u32;
    check_scc("s_min_i32", 0x06, &[(m1, 2, 1), (2, m1, 0), (4, 4, 0)]);
    check_scc("s_min_u32", 0x07, &[(3, 5, 1), (5, 3, 0), (4, 4, 0)]);
    check_scc("s_max_i32", 0x08, &[(2, m1, 1), (m1, 2, 0), (4, 4, 0)]);
    check_scc("s_max_u32", 0x09, &[(5, 3, 1), (3, 5, 0), (4, 4, 0)]);
}

#[test]
fn s_lshl_add_sets_scc_on_unsigned_overflow() {
    // (s0 << n) + s1 past 32 bits, through the shift or through the add.
    check_scc(
        "s_lshl1_add_u32",
        0x2E,
        &[
            (1, 2, 0),
            (1, 0xFFFF_FFFD, 0),
            (1, 0xFFFF_FFFE, 1),
            (0x8000_0000, 0, 1),
        ],
    );
    check_scc(
        "s_lshl4_add_u32",
        0x31,
        &[
            (0x0FFF_FFFF, 0xF, 0),
            (0x0FFF_FFFF, 0x10, 1),
            (0x1000_0000, 0, 1),
        ],
    );
}

#[test]
fn sdwa_16bit_dst_unused_sext_sign_extends_word0() {
    // SDWA dst_sel: 4 = WORD_0, 5 = WORD_1.
    // SDWA dst_unused: 0 = UNUSED_PAD, 1 = UNUSED_SEXT, 2 = UNUSED_PRESERVE.
    // Pre-seed v0 from v4 (0xABCD_1234) so UNUSED_SEXT/UNUSED_PAD/UNUSED_PRESERVE
    // are distinguishable from each other.
    let seed = 0xABCD_1234u32;

    // v_cvt_i16_f16_sdwa v0, v1 dst_sel:WORD_0 dst_unused:UNUSED_SEXT src0_sel:WORD_0
    let mut body = vec![vop1(0x001, 0, vgpr(4))];
    body.extend_from_slice(&vop1_sdwa(0x053, 0, 1, 4, 1, 4));
    let cvt_sext = build_valu_cs(&body);
    let cvt_cases: &[(u32, u32)] = &[
        (0xBC00, 0xFFFF_FFFF), // -1.0 -> -1i16 sign-extended to -1i32
        (0xF800, 0xFFFF_8000), // -32768.0 -> -32768i16 sign-extended
        (0x3C00, 0x0000_0001), // +1.0 -> +1i16 zero-extended (old v0 upper bits cleared)
        (0x7BFF, 0x0000_7FFF), // +65504.0 -> saturated +32767i16
        (0x0000, 0x0000_0000), // 0.0 -> 0
    ];
    let cvt_in: Vec<[u32; 4]> = cvt_cases.iter().map(|&(x, _)| [x, 0, 0, seed]).collect();
    run_cases(&cvt_sext, &cvt_in, |backend, i, inp, got| {
        let want = cvt_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cvt_i16_f16_sdwa({:#06x}, WORD_0, UNUSED_SEXT) = {got:#010x}, want {want:#010x}",
            inp[0],
        );
    });

    // v_cvt_norm_i16_f16_sdwa v0, v1 dst_sel:WORD_0 dst_unused:UNUSED_SEXT src0_sel:WORD_1
    let mut body = vec![vop1(0x001, 0, vgpr(4))];
    body.extend_from_slice(&vop1_sdwa(0x063, 0, 1, 4, 1, 5));
    let norm_sext = build_valu_cs(&body);
    let norm_cases: &[(u32, u32)] = &[
        (0xBC00_3C00, 0xFFFF_8001), // high half -1.0 -> -32767i16 sign-extended
        (0x3C00_BC00, 0x0000_7FFF), // high half +1.0 -> +32767i16
    ];
    let norm_in: Vec<[u32; 4]> = norm_cases.iter().map(|&(x, _)| [x, 0, 0, seed]).collect();
    run_cases(&norm_sext, &norm_in, |backend, i, inp, got| {
        let want = norm_cases[i].1;
        assert_eq!(
            got, want,
            "{backend}: v_cvt_norm_i16_f16_sdwa({:#010x}, WORD_0, UNUSED_SEXT) = {got:#010x}, want {want:#010x}",
            inp[0],
        );
    });

    // v_add_f16_sdwa v0, v1, v2 dst_sel:WORD_0 dst_unused:UNUSED_SEXT src0_sel:WORD_0 src1_sel:WORD_0
    let mut body = vec![vop1(0x001, 0, vgpr(4))];
    body.extend_from_slice(&vop2_sdwa(0x32, 0, 1, 2, (4, 1), [4, 4]));
    let add_sext = build_valu_cs(&body);
    let add_cases: &[(u32, u32, u32)] = &[
        (0xBC00, 0xC000, 0xFFFF_C200), // -1.0 + -2.0 = -3.0 (0xC200, bit 15 set -> sign-extended)
        (0x3C00, 0x4000, 0x0000_4200), // +1.0 + +2.0 = +3.0 (0x4200, bit 15 clear)
    ];
    let add_in: Vec<[u32; 4]> = add_cases.iter().map(|&(a, b, _)| [a, b, 0, seed]).collect();
    run_cases(&add_sext, &add_in, |backend, i, inp, got| {
        let want = add_cases[i].2;
        assert_eq!(
            got, want,
            "{backend}: v_add_f16_sdwa({:#06x}, {:#06x}, WORD_0, UNUSED_SEXT) = {got:#010x}, want {want:#010x}",
            inp[0], inp[1],
        );
    });

    // Regression check for the other dst_sel / dst_unused modes on v_cvt_i16_f16_sdwa(-1.0):
    // WORD_0 + UNUSED_PAD -> 0x0000_FFFF, WORD_0 + UNUSED_PRESERVE -> 0xABCD_FFFF,
    // WORD_1 + UNUSED_PAD / UNUSED_SEXT -> 0xFFFF_0000 (bits below WORD_1 pad with 0),
    // WORD_1 + UNUSED_PRESERVE -> 0xFFFF_1234, DWORD -> 0x0000_FFFF.
    let modes: &[(u8, u8, u32)] = &[
        (4, 0, 0x0000_FFFF),
        (4, 2, 0xABCD_FFFF),
        (5, 0, 0xFFFF_0000),
        (5, 1, 0xFFFF_0000),
        (5, 2, 0xFFFF_1234),
        (6, 0, 0x0000_FFFF),
    ];
    for &(dst_sel, dst_unused, want) in modes {
        let mut body = vec![vop1(0x001, 0, vgpr(4))];
        body.extend_from_slice(&vop1_sdwa(0x053, 0, 1, dst_sel, dst_unused, 4));
        let shader = build_valu_cs(&body);
        run_cases(&shader, &[[0xBC00, 0, 0, seed]], |backend, _, _, got| {
            assert_eq!(
                got, want,
                "{backend}: v_cvt_i16_f16_sdwa(-1.0, dst_sel={dst_sel}, dst_unused={dst_unused}) = {got:#010x}, want {want:#010x}",
            );
        });
    }
}

// Edge cases per instruction family (docs/xuma/shader-harness.md): the families the redesigned
// lowering (PLAN.md, architecture C: EXEC-aligned regions, scalar control flow kept, finiteness
// analysis of legacy multiplies) changes, as bit-exact references on every backend before it.

/// Inline constant `n` (0..=64) as a source operand.
const fn int(n: u8) -> u16 {
    128 + n as u16
}

/// The literal-constant source operand (the literal follows the instruction).
const LITERAL: u16 = 255;
const EXEC_LO: u8 = 126;
const VCC_LO: u8 = 106;

/// VOPC `op vcc_lo, src0, vsrc1` (`v_cmpx_*` write EXEC).
const fn vopc(op: u8, src0: u16, vsrc1: u8) -> u32 {
    0x7C00_0000 | (op as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

/// SOP1 `op sdst, ssrc0`.
const fn sop1(op: u8, sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | (op as u32) << 8 | src0 as u32
}

/// SOPC `op ssrc0, ssrc1`.
const fn sopc(op: u8, src0: u8, src1: u8) -> u32 {
    0xBF00_0000 | (op as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

/// SOPP `op simm16` (branches: dwords from the next instruction).
const fn sopp(op: u8, simm: i32) -> u32 {
    0xBF80_0000 | (op as u32) << 16 | (simm as u32 & 0xFFFF)
}

const S_BRANCH: u8 = 2;
const S_CBRANCH_SCC0: u8 = 4;
const S_CBRANCH_SCC1: u8 = 5;
const S_CBRANCH_EXECZ: u8 = 8;
const S_CBRANCH_EXECNZ: u8 = 9;
const S_AND_SAVEEXEC_B32: u8 = 0x3C;

/// MUBUF `op vdata, vaddr, s[8:11], 0 offen offset:off` (a store, or an atomic without return).
const fn mubuf_offen(op: u8, vdata: u8, vaddr: u8, off: u16) -> [u32; 2] {
    [0x38 << 26 | (op as u32) << 18 | 1 << 12 | (off as u32 & 0xFFF), 0x80 << 24 | 2 << 16 | (vdata as u32) << 8 | vaddr as u32]
}

const BUFFER_STORE_DWORD: u8 = 0x1C;

/// `buffer_store_dword vdata, vaddr, s[8:11], 0 offen offset:4`: dword `1 + t` of the UAV for a
/// lane whose `vaddr` is `4 t` (dword 0 is the store every lane makes at the end, of v0).
const fn store_lane(vdata: u8, vaddr: u8) -> [u32; 2] {
    mubuf_offen(BUFFER_STORE_DWORD, vdata, vaddr, 4)
}

/// `v_lshlrev_b32 v{dst}, 2, v0`: the lane's byte offset.
const fn lane_offset(dst: u8) -> u32 {
    vop2(0x1A, dst, int(2), 0)
}

/// `v_mov_b32 v0, 0`: what every lane stores at dword 0 at the end.
const V0_ZERO: u32 = vop1(0x001, 0, int(0));

/// Same bits, or both NaN.
fn same_float(got: u32, want: u32) -> bool {
    got == want || f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan()
}

/// `v_mul_legacy_f32` (VOP2, VOP3, VOP3 with neg and abs) and `v_mac_legacy_f32` (RDNA 2: fused,
/// `v_fmac_legacy_f32`) of operands the program reads at run time: DX9's rule, a zero factor of
/// either sign gives +0 whatever the other is, infinity and NaN included; other products are
/// IEEE's. (A factor the lowering proves finite, a constant, is outside this reference: the RDNA
/// form multiplies plainly there and may give -0, see `rdna_forms_give_what_the_spelled_out_ones_give`.)
#[test]
fn legacy_multiply_zero_times_anything_is_plus_zero() {
    let f = f32::to_bits;
    let legacy = |a: f32, b: f32| if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
    let values = [0.0f32, -0.0, 1.0, -1.0, 2.5, -0.75, 3e38, -3e38, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::from_bits(0xFFC0_0001)];
    let mut cases = Vec::new();
    for &a in &values {
        for &b in &values {
            cases.push([f(a), f(b), 0, 0]);
        }
    }
    let forms: [(&str, Vec<u32>, fn(f32, f32) -> (f32, f32)); 4] = [
        ("v_mul_legacy_f32 (VOP2)", vec![vop2(0x07, 0, vgpr(1), 2)], |a, b| (a, b)),
        ("v_mul_legacy_f32 (VOP3)", vop3(0x107, 0, vgpr(1), vgpr(2), 0).to_vec(), |a, b| (a, b)),
        ("v_mul_legacy_f32 -a", vop3_mod(0x107, 0, vgpr(1), vgpr(2), 0, 0, 1, 0, false).to_vec(), |a, b| (-a, b)),
        ("v_mul_legacy_f32 |b|", vop3_mod(0x107, 0, vgpr(1), vgpr(2), 0, 2, 0, 0, false).to_vec(), |a, b| (a, b.abs())),
    ];
    for (name, body, operands) in forms {
        let shader = build_valu_cs(&body);
        run_cases(&shader, &cases, |backend, _, inp, got| {
            let (a, b) = operands(f32::from_bits(inp[0]), f32::from_bits(inp[1]));
            let want = f(legacy(a, b));
            assert!(same_float(got, want), "{backend}: {name} of {a:?}, {b:?}: {got:#010x} ({}), want {want:#010x}", f32::from_bits(got));
        });
    }
    // v0 = c; v_mac_legacy_f32 v0, v1, v2. Products exact here (no subnormals: the sources are
    // flushed), so fused and unfused agree.
    let values = [0.0f32, -0.0, 1.0, -1.0, 2.5, -0.75, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let mut cases = Vec::new();
    for &a in &values {
        for &b in &values {
            for c in [1.5f32, -0.0] {
                cases.push([f(a), f(b), f(c), 0]);
            }
        }
    }
    let mac = build_valu_cs(&[vop1(0x001, 0, vgpr(3)), vop2(0x06, 0, vgpr(1), 2)]);
    run_cases(&mac, &cases, |backend, _, inp, got| {
        let [a, b, c] = [inp[0], inp[1], inp[2]].map(f32::from_bits);
        let want = f(legacy(a, b) + c);
        // The D3D12 hardware adapter's compiler (AMD) folds the lowering's `+0 + c` to `c`, so a
        // -0 addend after a zero factor comes back -0 there; IEEE's +0 + -0 is +0, which the
        // Vulkan chain gives (SignedZeroInfNanPreserve). A D3D12 host fact, tolerated there only.
        if backend == "hardware" && want == 0 && got == 0x8000_0000 && c == 0.0 {
            eprintln!("hardware: v_mac_legacy_f32 {a:?} * {b:?} + -0 gave -0 (the D3D12 compiler's fold)");
            return;
        }
        assert!(same_float(got, want), "{backend}: v_mac_legacy_f32 {a:?} * {b:?} + {c:?}: {got:#010x} ({}), want {want:#010x}", f32::from_bits(got));
    });
}

/// `v_mul_legacy_f32` by a constant factor (the inline constants 2.0 and -2.0): +0 for a zero
/// of either sign, where a plain product gives the sign of `x * k` (`XUMA_LOWER` DX9_SEEN writes
/// the rule out; without the switch the zero may have either sign).
#[test]
fn legacy_multiply_by_a_constant_is_plus_zero_for_a_zero_factor() {
    let f = f32::to_bits;
    let floats = [0.0f32, -0.0, 1.0, -1.0, 2.5, -0.75, 3e38, -3e38, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let cases: Vec<[u32; 4]> = floats.iter().map(|&a| [f(a), 0, 0, 0]).collect();
    for bits in [super::lowering::DEFAULT, super::lowering::DEFAULT & !super::lowering::DX9_SEEN] {
        let exact = bits & super::lowering::DX9_SEEN != 0;
        for (operand, k) in [(244u16, 2.0f32), (245, -2.0)] {
            // v0 = k * v1 (legacy)
            let body = [vop2(0x07, 0, operand, 1)];
            let shader = super::with_lowering(bits, || build_valu_cs(&body));
            run_cases(&shader, &cases, |backend, _, inp, got| {
                let a = f32::from_bits(inp[0]);
                let want = f(if a == 0.0 { 0.0 } else { a * k });
                let either_zero = want == 0 && got == 0x8000_0000;
                // (The D3D12 hosts' compilers are their own: a zero of the other sign is theirs.)
                assert!(
                    same_float(got, want) || either_zero && (!exact || backend != "vulkan"),
                    "{backend}: v_mul_legacy_f32 of {a:?} by {k:?} (lowering {bits}): {got:#010x}, want {want:#010x}"
                );
            });
        }
    }
}

/// `v_mul_legacy_f32` where a factor is an integer converted to float (`v_cvt_f32_i32`,
/// `v_cvt_f32_u32`): the same rule, +0 for a zero factor of either sign. The Vulkan driver's
/// optimiser rewrites such a factor's zero test as an integer compare and then does not know the
/// idiom of the hardware's instruction any more: the selects run as written and a -0 factor
/// gives -0 (`XUMA_LOWER` DX9_SEEN keeps the factor's test a float compare; `vk-idiomprobe
/// --derived`). Without the switch the product's zero may have either sign, as documented for
/// the RDNA forms; with it, the rule bit for bit.
#[test]
fn legacy_multiply_by_a_converted_integer_is_plus_zero_for_a_zero_factor() {
    let f = f32::to_bits;
    let legacy = |a: f32, b: f32| if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
    let floats = [0.0f32, -0.0, 1.0, -1.0, 2.5, -0.75, 3e38, -3e38, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let ints = [0u32, 1, 7, 0xFFFF_FFFF, 0x8000_0000, 0x7FFF_FFFF, 1000];
    let mut cases = Vec::new();
    for &a in &floats {
        for &b in &ints {
            cases.push([f(a), b, 0, 0]);
        }
    }
    for bits in [super::lowering::DEFAULT, super::lowering::DEFAULT & !super::lowering::DX9_SEEN] {
        let exact = bits & super::lowering::DX9_SEEN != 0;
        for (name, cvt, signed) in [("v_cvt_f32_i32", 0x005u16, true), ("v_cvt_f32_u32", 0x006, false)] {
            // v2 = float(v2); v0 = v1 * v2 (legacy)
            let body = [vop1(cvt, 2, vgpr(2)), vop2(0x07, 0, vgpr(1), 2)];
            let shader = super::with_lowering(bits, || build_valu_cs(&body));
            run_cases(&shader, &cases, |backend, _, inp, got| {
                let a = f32::from_bits(inp[0]);
                let b = if signed { inp[1] as i32 as f32 } else { inp[1] as f32 };
                let want = f(legacy(a, b));
                let either_zero = want == 0 && got == 0x8000_0000;
                // (The D3D12 hosts' compilers are their own: a zero of the other sign is theirs.)
                assert!(
                    same_float(got, want) || either_zero && (!exact || backend != "vulkan"),
                    "{backend}: {name} then v_mul_legacy_f32 of {a:?}, {b:?} (lowering {bits}): {got:#010x}, want {want:#010x}"
                );
            });
        }
    }
}

/// 32 lanes, nested EXEC regions (`s_and_saveexec` / `s_cbranch_execz` / EXEC restore), empty
/// ones included: `v = t + 1000; if (t < s0) { v += 100; if (t odd) v <<= 1; v += s1 }`; then a
/// loop each lane leaves on its own (`s_and_b32 exec` / `s_cbranch_execnz`), `(t & 7) + 1` rounds
/// of `w += 3`. Lane t stores both.
#[test]
fn exec_masked_regions_and_a_divergent_loop_give_each_lane_its_own() {
    let mut inner = vec![
        vop2(0x1B, 6, int(1), 0),  // v_and_b32 v6, 1, v0
        vopc(0xC5, int(0), 6),     // v_cmp_ne_u32 vcc, 0, v6
        sop1(S_AND_SAVEEXEC_B32, 14, VCC_LO),
    ];
    let doubled = [vop2(0x1A, 5, int(1), 5)]; // v_lshlrev_b32 v5, 1, v5
    inner.push(sopp(S_CBRANCH_EXECZ, doubled.len() as i32));
    inner.extend(doubled);
    inner.push(sop1(0x03, EXEC_LO, 14)); // s_mov_b32 exec_lo, s14
    inner.push(vop2(0x25, 5, sgpr(1), 5)); // v_add_nc_u32 v5, s1, v5
    let mut body = vec![
        vop2(0x25, 5, LITERAL, 0), 1000, // v_add_nc_u32 v5, 1000, v0
        vopc(0xC4, sgpr(0), 0),          // v_cmp_gt_u32 vcc, s0, v0
        sop1(S_AND_SAVEEXEC_B32, 13, VCC_LO),
    ];
    let mut region = vec![vop2(0x25, 5, LITERAL, 5), 100]; // v_add_nc_u32 v5, 100, v5
    region.extend(inner);
    body.push(sopp(S_CBRANCH_EXECZ, region.len() as i32));
    body.extend(region);
    body.push(sop1(0x03, EXEC_LO, 13));
    // the loop: v7 = 0, v6 = (t & 7) + 1, s13 = exec
    body.extend([
        vop1(0x001, 7, int(0)),
        vop2(0x1B, 6, int(7), 0),
        vop2(0x25, 6, int(1), 6),
        sop1(0x03, 13, EXEC_LO),
    ]);
    let round = [
        vop2(0x25, 7, int(3), 7),       // v_add_nc_u32 v7, 3, v7
        vop2(0x27, 6, int(1), 6),       // v_subrev_nc_u32 v6, 1, v6
        vopc(0xC5, int(0), 6),          // v_cmp_ne_u32 vcc, 0, v6
        sop2(14, EXEC_LO, EXEC_LO, VCC_LO), // s_and_b32 exec_lo, exec_lo, vcc_lo
    ];
    body.extend(round);
    body.push(sopp(S_CBRANCH_EXECNZ, -(round.len() as i32 + 1)));
    body.push(sop1(0x03, EXEC_LO, 13));
    body.push(lane_offset(6));
    body.extend(store_lane(5, 6));
    body.push(vop2(0x25, 6, LITERAL, 6)); // v6 += 128: dword 33 + t
    body.push(128);
    body.extend(store_lane(7, 6));
    body.push(V0_ZERO);
    let shader = build_cs(&body, 32, 0);
    let cases: Vec<[u32; 4]> = [0u32, 1, 2, 17, 31, 32, 100].iter().map(|&s0| [s0, 7, 0, 0]).collect();
    run_buffer_cases_on(&shader, &cases, &[("hardware", false)], 65, |backend, _, inp, out| {
        for t in 0..32u32 {
            let mut v = t + 1000;
            if t < inp[0] {
                v += 100;
                if t & 1 == 1 {
                    v <<= 1;
                }
                v += inp[1];
            }
            assert_eq!(out[1 + t as usize], v, "{backend}: s0 = {}, lane {t}: the regions", inp[0]);
            assert_eq!(out[33 + t as usize], 3 * ((t & 7) + 1), "{backend}: lane {t}: the loop");
        }
    });
}

/// Scalar control flow: `s6 = s0 > s1 ? s2 : s3` by `s_cmp` / `s_cbranch_scc0` / `s_branch`,
/// then a scalar loop `for (n = s0 & 15; n != 0; n--) s7 += n` (n in s16) (`s_cbranch_scc1` out, `s_branch`
/// back), and `v0 = s6 ^ s7`.
#[test]
fn scalar_branches_and_a_scalar_loop_take_the_consoles_path() {
    let mut body = vec![sopc(8, 0, 1)]; // s_cmp_gt_u32 s0, s1
    let then = [s_mov_b32(6, 2)];
    let otherwise = [s_mov_b32(6, 3)];
    body.push(sopp(S_CBRANCH_SCC0, then.len() as i32 + 1));
    body.extend(then);
    body.push(sopp(S_BRANCH, otherwise.len() as i32));
    body.extend(otherwise);
    body.extend([
        s_mov_b32(7, 0x80),             // s7 = 0
        sop2(14, 16, 0, int(15) as u8), // s_and_b32 s16, s0, 15
    ]);
    let step = [
        sop2(0, 7, 7, 16),             // s_add_u32 s7, s7, s16
        sop2(1, 16, 16, int(1) as u8), // s_sub_u32 s16, s16, 1
    ];
    // loop: s_cmp_eq_u32 s16, 0; s_cbranch_scc1 done; step; s_branch loop
    body.push(sopc(6, 16, 0x80));
    body.push(sopp(S_CBRANCH_SCC1, step.len() as i32 + 1));
    body.extend(step);
    body.push(sopp(S_BRANCH, -(step.len() as i32 + 3)));
    body.push(sop2(18, 6, 6, 7)); // s_xor_b32 s6, s6, s7
    body.push(vop1(0x001, 0, sgpr(6)));
    let shader = build_valu_cs(&body);
    let mut cases = Vec::new();
    for s0 in [0u32, 1, 5, 15, 16, 0xFFFF_FFFF, 0x8000_0007] {
        for s1 in [0u32, 5, 0xFFFF_FFFF] {
            cases.push([s0, s1, 0x1111_0000, 0x2222_0000]);
        }
    }
    run_cases(&shader, &cases, |backend, _, inp, got| {
        let pick = if inp[0] > inp[1] { inp[2] } else { inp[3] };
        let n = inp[0] & 15;
        let want = pick ^ (n * (n + 1) / 2);
        assert_eq!(got, want, "{backend}: s0 = {:#x}, s1 = {:#x}", inp[0], inp[1]);
    });
}

const DS_ADD_U32: u8 = 0x00;
const DS_MAX_U32: u8 = 0x08;
const DS_OR_B32: u8 = 0x0A;

/// 64 threads (two console waves of 32), LDS across waves: lane t writes `3 t + s0` at LDS[t],
/// barrier, reads LDS[63 - t]; then every lane adds `t + 1`, takes the max with `7 t` and ORs
/// `1 << (t & 31)` into three dwords zeroed before a barrier, and reads them after another.
#[test]
fn lds_exchange_and_lds_atomics_across_waves() {
    let mut body = vec![
        lane_offset(5),
        vop2(0x0B, 6, int(3), 0),       // v_mul_u32_u24 v6, 3, v0
        vop2(0x25, 6, sgpr(0), 6),      // v_add_nc_u32 v6, s0, v6
    ];
    body.extend(ds(DS_WRITE_B32, 0, 5, 6));
    // v7 = 256 (the three dwords' address), v1 = 0: zeroed by every lane
    body.extend([vop1(0x001, 7, LITERAL), 256, vop1(0x001, 1, int(0)), vop1(0x001, 2, LITERAL), 260, vop1(0x001, 3, LITERAL), 264]);
    body.extend(ds(DS_WRITE_B32, 0, 7, 1));
    body.extend(ds(DS_WRITE_B32, 0, 2, 1));
    body.extend(ds(DS_WRITE_B32, 0, 3, 1));
    body.push(S_BARRIER);
    body.push(vop2(0x26, 4, int(63), 0)); // v_sub_nc_u32 v4, 63, v0
    body.push(vop2(0x1A, 4, int(2), 4));  // v_lshlrev_b32 v4, 2, v4
    body.extend(ds(DS_READ_B32, 6, 4, 0));
    body.extend(store_lane(6, 5));
    body.push(vop2(0x25, 6, int(1), 0)); // v6 = t + 1
    body.extend(ds(DS_ADD_U32, 0, 7, 6));
    body.push(vop2(0x0B, 6, int(7), 0)); // v6 = 7 t
    body.extend(ds(DS_MAX_U32, 0, 2, 6));
    body.push(vop1(0x001, 6, int(1)));
    body.push(vop2(0x1A, 6, vgpr(0), 6)); // v6 = 1 << (t & 31)
    body.extend(ds(DS_OR_B32, 0, 3, 6));
    body.push(S_BARRIER);
    body.push(vop1(0x001, 1, int(0)));
    for (k, addr) in [7u8, 2, 3].into_iter().enumerate() {
        body.extend(ds(DS_READ_B32, 6, addr, 0));
        body.extend(mubuf_offen(BUFFER_STORE_DWORD, 6, 1, 4 * (65 + k as u16)));
    }
    body.push(V0_ZERO);
    let shader = build_cs(&body, 64, 512);
    run_buffer_cases_on(&shader, &[[11, 0, 0, 0]], &[("hardware", false), ("warp", true)], 68, |backend, _, inp, out| {
        for t in 0..64u32 {
            assert_eq!(out[1 + t as usize], 3 * (63 - t) + inp[0], "{backend}: lane {t} read LDS[{}]", 63 - t);
        }
        assert_eq!(out[65..68], [64 * 65 / 2, 7 * 63, u32::MAX], "{backend}: ds_add_u32, ds_max_u32, ds_or_b32");
    });
}

/// 64 threads, buffer atomics without return on dwords of a zeroed UAV: add 1, umax `5 t`, or
/// `1 << (t & 31)`, xor `t + 1`, smin `t - 20`, smax `t - 40` (from 0: 23); and an add of 1 by the odd lanes
/// alone (`v_cmpx`). (`sub`, `inc` and `dec`: `buffer_atomic_sub_inc_dec_return_the_old_value_and_wrap`.)
#[test]
fn buffer_atomics_from_every_lane_and_from_an_exec_mask() {
    let mut body = vec![vop1(0x001, 5, int(0)), vop1(0x001, 7, int(1)), vop1(0x001, 6, int(1))];
    body.extend(mubuf_offen(0x32, 6, 5, 4)); // add
    body.push(vop2(0x0B, 6, int(5), 0));
    body.extend(mubuf_offen(0x38, 6, 5, 8)); // umax
    body.push(vop2(0x1A, 6, vgpr(0), 7));
    body.extend(mubuf_offen(0x3A, 6, 5, 12)); // or
    body.push(vop2(0x25, 6, int(1), 0));
    body.extend(mubuf_offen(0x3B, 6, 5, 16)); // xor
    body.extend([vop1(0x001, 4, int(20)), vop2(0x26, 6, vgpr(0), 4)]); // v6 = t - 20
    body.extend(mubuf_offen(0x35, 6, 5, 20)); // smin
    body.extend([vop1(0x001, 4, LITERAL), 40, vop2(0x26, 6, vgpr(0), 4)]); // v6 = t - 40
    body.extend(mubuf_offen(0x37, 6, 5, 24)); // smax
    body.extend([sop1(0x03, 13, EXEC_LO), vop2(0x1B, 6, int(1), 0), vopc(0xD5, int(0), 6)]); // v_cmpx_ne_u32 exec, 0, t & 1
    body.extend(mubuf_offen(0x32, 7, 5, 28)); // add 1
    body.push(sop1(0x03, EXEC_LO, 13));
    body.push(V0_ZERO);
    let shader = build_cs(&body, 64, 0);
    run_buffer_cases_on(&shader, &[[0; 4]], &[("hardware", false), ("warp", true)], 8, |backend, _, _, out| {
        let xor = (1..=64u32).fold(0, |x, v| x ^ v);
        assert_eq!(out[1..8], [64, 5 * 63, u32::MAX, xor, (-20i32) as u32, 23, 32], "{backend}: add, umax, or, xor, smin, smax, add under EXEC");
    });
}

/// 32 lanes, wave operations under a partial EXEC (`exec_lo &= s0`): `v_mbcnt_lo` of EXEC (the
/// active lanes below), `s_bcnt1` of EXEC, `v_readfirstlane` and `s_ff1` (the first active lane);
/// then, under the whole EXEC, DPP `row_mirror` and DPP8 reversing each 8 lanes. Lane t stores
/// what it saw.
#[test]
fn wave_operations_under_a_partial_exec_and_lane_moves() {
    let mut body = vec![lane_offset(4), sop1(S_AND_SAVEEXEC_B32, 13, 0)];
    let mut region = vec![];
    region.extend(vop3(0x365, 5, EXEC_LO as u16, int(0), 0)); // v_mbcnt_lo_u32_b32 v5, exec_lo, 0
    region.extend([
        sop1(0x0F, 6, EXEC_LO),            // s_bcnt1_i32_b32 s6, exec_lo
        vop1(0x002, 7, vgpr(0)),           // v_readfirstlane_b32 s7, v0
        sop1(0x13, 16, EXEC_LO),           // s_ff1_i32_b32 s16, exec_lo
        sop2(30, 6, 6, int(8) as u8),      // s_lshl_b32 s6, s6, 8
        sop2(30, 7, 7, int(16) as u8),     // s_lshl_b32 s7, s7, 16
        sop2(30, 16, 16, int(24) as u8),   // s_lshl_b32 s16, s16, 24
        sop2(16, 6, 6, 7),                 // s_or_b32 s6, s6, s7
        sop2(16, 6, 6, 16),                // s_or_b32 s6, s6, s16
        vop2(0x1C, 5, sgpr(6), 5),         // v_or_b32 v5, s6, v5
    ]);
    region.extend(store_lane(5, 4));
    body.push(sopp(S_CBRANCH_EXECZ, region.len() as i32));
    body.extend(region);
    body.push(sop1(0x03, EXEC_LO, 13));
    // v5 = v0 row_mirror; v6 = v0 dpp8 [7,6,5,4,3,2,1,0]
    body.extend([vop1(0x001, 5, 0xFA), (0x140 << 8) | (1 << 19) | (0xF << 24) | (0xF << 28)]);
    let reverse = (0..8u32).fold(0, |s, i| s | (7 - i) << (3 * i));
    body.extend([vop1(0x001, 6, 0xE9), reverse << 8]);
    body.push(vop2(0x1A, 6, int(8), 6));
    body.push(vop2(0x1C, 5, vgpr(5), 6));
    body.push(vop2(0x25, 4, LITERAL, 4));
    body.push(128);
    body.extend(store_lane(5, 4));
    body.push(V0_ZERO);
    let shader = build_cs(&body, 32, 0);
    let masks = [u32::MAX, 0x8000_0001, 0x5555_5555, 0xFFFF_0000, 0x0000_0100, 0];
    let cases: Vec<[u32; 4]> = masks.iter().map(|&m| [m, 0, 0, 0]).collect();
    run_buffer_cases_on(&shader, &cases, &[("hardware", false)], 65, |backend, _, inp, out| {
        let mask = inp[0];
        for t in 0..32u32 {
            let want = if mask >> t & 1 == 0 {
                0
            } else {
                let below = (mask & ((1u32 << t) - 1)).count_ones();
                let first = mask.trailing_zeros();
                below | mask.count_ones() << 8 | first << 16 | first << 24
            };
            assert_eq!(out[1 + t as usize], want, "{backend}: EXEC {mask:#010x}, lane {t}");
            let mirror = (t & !15) | (15 - (t & 15));
            let rev = (t & !7) | (7 - (t & 7));
            assert_eq!(out[33 + t as usize], mirror | rev << 8, "{backend}: lane {t}: row_mirror, dpp8");
        }
    });
}

const BUFFER_ATOMIC_SUB: u8 = 0x33;
const BUFFER_ATOMIC_INC: u8 = 0x3C;
const BUFFER_ATOMIC_DEC: u8 = 0x3D;

/// [`mubuf_offen`] with `glc`: an atomic that returns the value from before in `vdata`.
const fn mubuf_offen_glc(op: u8, vdata: u8, vaddr: u8, off: u16) -> [u32; 2] {
    let [w0, w1] = mubuf_offen(op, vdata, vaddr, off);
    [w0 | 1 << 14, w1]
}

/// What RDNA 2 leaves in memory after `buffer_atomic_{sub,inc,dec}` on `mem` with `data` (ISA:
/// unsigned; inc wraps to 0 at or past `data`, dec to `data` at 0 or past it).
fn wrap_atomic_ref(op: u8, mem: u32, data: u32) -> u32 {
    match op {
        BUFFER_ATOMIC_SUB => mem.wrapping_sub(data),
        BUFFER_ATOMIC_INC => if mem >= data { 0 } else { mem + 1 },
        BUFFER_ATOMIC_DEC => if mem == 0 || mem > data { data } else { mem - 1 },
        _ => unreachable!(),
    }
}

/// One thread: dword 1 = s0, then `buffer_atomic_{sub,inc,dec}` of s1 on it with `glc`; dword 2
/// the value it returned, dword 1 what it left. Wrap-around at both ends of the range and of `data`.
#[test]
fn buffer_atomic_sub_inc_dec_return_the_old_value_and_wrap() {
    let mut cases = Vec::new();
    for (mem, data) in [
        (0u32, 0u32),
        (5, 10),
        (9, 10),
        (10, 10),
        (11, 10),
        (1, 10),
        (7, 0),
        (0, 7),
        (u32::MAX, u32::MAX),
        (u32::MAX - 1, u32::MAX),
        (u32::MAX, 3),
        (0x8000_0000, 0x8000_0001),
        (0, 0x8000_0000),
    ] {
        cases.push([mem, data, 0, 0]);
    }
    for (op, name) in [(BUFFER_ATOMIC_SUB, "sub"), (BUFFER_ATOMIC_INC, "inc"), (BUFFER_ATOMIC_DEC, "dec")] {
        let mut body = vec![vop1(0x001, 5, int(0))];
        body.extend(mubuf_offen(BUFFER_STORE_DWORD, 1, 5, 4)); // dword 1 = s0
        body.push(vop1(0x001, 6, vgpr(2))); // v6 = s1
        body.extend(mubuf_offen_glc(op, 6, 5, 4));
        body.extend(mubuf_offen(BUFFER_STORE_DWORD, 6, 5, 8)); // dword 2 = the old value
        body.push(V0_ZERO);
        let shader = build_cs(&body, 1, 0);
        run_buffer_cases_on(&shader, &cases, &[("hardware", false), ("warp", true)], 3, |backend, _, inp, out| {
            let want = wrap_atomic_ref(op, inp[0], inp[1]);
            assert_eq!(out[1..3], [want, inp[0]], "{backend}: buffer_atomic_{name} of {:#x} on {:#x}: left, returned", inp[1], inp[0]);
        });
    }
}

/// 64 threads on one dword from 0, each with `glc`: `inc` and `dec` of 9 (the dword cycles through
/// ten values), `sub` of `t + 1`. In whatever order the lanes come, the values returned are the
/// cycle's first 64 steps and the dword ends where 64 steps lead.
#[test]
fn buffer_atomic_inc_dec_wrap_under_contention() {
    for (op, name) in [(BUFFER_ATOMIC_SUB, "sub"), (BUFFER_ATOMIC_INC, "inc"), (BUFFER_ATOMIC_DEC, "dec")] {
        let mut body = vec![vop1(0x001, 5, int(0)), lane_offset(4)];
        if op == BUFFER_ATOMIC_SUB {
            body.push(vop2(0x25, 6, int(1), 0)); // v6 = t + 1
        } else {
            body.push(vop1(0x001, 6, int(9)));
        }
        body.extend(mubuf_offen_glc(op, 6, 5, 4));
        body.extend(mubuf_offen(BUFFER_STORE_DWORD, 6, 4, 8)); // dword 2 + t = the old value
        body.push(V0_ZERO);
        let shader = build_cs(&body, 64, 0);
        run_buffer_cases_on(&shader, &[[0; 4]], &[("hardware", false), ("warp", true)], 66, |backend, _, _, out| {
            let mut returned = out[2..66].to_vec();
            returned.sort_unstable();
            if op == BUFFER_ATOMIC_SUB {
                // The old values depend on the order; the end does not.
                assert_eq!(out[1], 0u32.wrapping_sub((1..=64).sum()), "{backend}: sub, the end");
                return;
            }
            let mut steps = Vec::new();
            let mut mem = 0u32;
            for _ in 0..64 {
                steps.push(mem);
                mem = wrap_atomic_ref(op, mem, 9);
            }
            steps.sort_unstable();
            assert_eq!(returned, steps, "{backend}: {name}, the values returned");
            assert_eq!(out[1], mem, "{backend}: {name}, the end");
        });
    }
}

/// A tool (`--ignored`): how many of the title's programs in the local shader store use each
/// buffer, global and LDS atomic, to know which refused ones matter (buffer `sub`, `inc`, `dec`
/// were refused until 2026-12-05). The store: `XUMA_CENSUS_STORE`, else
/// `%USERPROFILE%/.local/share/boxon/shader-store` (`source.sqlite`, read only). Prints counts and
/// short container hashes only.
#[test]
#[ignore = "a tool: reads the local shader store"]
fn the_store_census_of_atomics() {
    use std::collections::BTreeMap;
    let dir = std::env::var_os("XUMA_CENSUS_STORE")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(|h| std::path::PathBuf::from(h).join(".local/share/boxon/shader-store")))
        .expect("a store");
    let src = dir.join("source.sqlite");
    let (mut programs, mut unreadable) = (0usize, 0usize);
    // instruction name -> (instructions, containers, a few container hashes)
    let mut seen: BTreeMap<&'static str, (usize, usize, Vec<String>)> = BTreeMap::new();
    vkback::shaderdb::with_readonly(&src, vkback::shaderdb::Kind::Source, |db| {
        for (stage, hash, _) in db.containers()? {
            let Some(bytes) = db.container(&stage, &hash)? else { continue };
            let progs = crate::Container::parse(&bytes)
                .ok()
                .and_then(|c| c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC)).map(|p| crate::native_programs(p.data)));
            let Some(Ok(progs)) = progs else {
                unreadable += 1;
                continue;
            };
            let mut here: BTreeMap<&'static str, usize> = BTreeMap::new();
            for p in progs {
                programs += 1;
                let Ok(insts) = crate::gfx10::decode(&p.code) else {
                    unreadable += 1;
                    continue;
                };
                for name in insts.iter().filter_map(|i| i.name()) {
                    if name.contains("_atomic_") || name.starts_with("ds_") && (name.contains("_inc") || name.contains("_dec") || name.contains("_sub") || name.contains("_rsub")) {
                        *here.entry(name).or_default() += 1;
                    }
                }
            }
            for (name, n) in here {
                let e = seen.entry(name).or_default();
                e.0 += n;
                e.1 += 1;
                if e.2.len() < 4 {
                    e.2.push(format!("{stage}-{}", &hash[..8]));
                }
            }
        }
        Ok(())
    })
    .expect("the store's source database");
    println!("{programs} programs, {unreadable} unreadable");
    for (name, (n, containers, some)) in &seen {
        println!("{name:<32} {n:>6} instructions in {containers:>5} containers  e.g. {}", some.join(" "));
    }
}

// Edge cases of the redesigned lowering's own mechanisms (`XUMA_LOWER`, docs/xuma/lowering-poc.md).
// They hold for today's lowering too: run the suite with `XUMA_LOWER` unset and set to compare.

/// An EXEC region with several VGPR writes, one register written twice, scalar instructions and
/// `s_nop` between them, and values read after the region: lanes outside keep their old values
/// (REGIONS lowers the run as one `if` region, the SALU in its head). 32 lanes, `t < s0` inside:
/// `v5 = t + 1000; v6 = 7; v7 = t; if (t < s0) { v5 += 100; s20 = s1 + 5; v6 = s20 ^ v5;
/// v5 <<= 1; v7 = v6 + v5 }`; lane t stores v5, v6, v7.
#[test]
fn a_region_of_several_writes_keeps_the_old_values_outside() {
    let mut body = vec![
        vop2(0x25, 5, LITERAL, 0), 1000, // v_add_nc_u32 v5, 1000, v0
        vop1(0x001, 6, int(7)),          // v_mov_b32 v6, 7
        vop1(0x001, 7, vgpr(0)),         // v_mov_b32 v7, v0
        vopc(0xC4, sgpr(0), 0),          // v_cmp_gt_u32 vcc, s0, v0
        sop1(S_AND_SAVEEXEC_B32, 13, VCC_LO),
    ];
    let region = [
        vop2(0x25, 5, LITERAL, 5), 100,     // v_add_nc_u32 v5, 100, v5
        sop2(0, 20, 1, int(5) as u8),       // s_add_u32 s20, s1, 5
        sopp(0, 0),                         // s_nop 0
        vop2(0x1D, 6, sgpr(20), 5),         // v_xor_b32 v6, s20, v5
        vop2(0x1A, 5, int(1), 5),           // v_lshlrev_b32 v5, 1, v5
        vop2(0x25, 7, vgpr(6), 5),          // v_add_nc_u32 v7, v6, v5
    ];
    body.push(sopp(S_CBRANCH_EXECZ, region.len() as i32));
    body.extend(region);
    body.push(sop1(0x03, EXEC_LO, 13)); // s_mov_b32 exec_lo, s13
    body.push(lane_offset(8));
    body.extend(store_lane(5, 8));
    body.push(vop2(0x25, 8, LITERAL, 8));
    body.push(128);
    body.extend(store_lane(6, 8));
    body.push(vop2(0x25, 8, LITERAL, 8));
    body.push(128);
    body.extend(store_lane(7, 8));
    body.push(V0_ZERO);
    let shader = build_cs(&body, 32, 0);
    let cases: Vec<[u32; 4]> = [0u32, 1, 13, 31, 32].iter().map(|&s0| [s0, 0x55, 0, 0]).collect();
    run_buffer_cases_on(&shader, &cases, &[("hardware", false)], 97, |backend, _, inp, out| {
        for t in 0..32u32 {
            let (mut v5, mut v6, mut v7) = (t + 1000, 7, t);
            if t < inp[0] {
                v5 += 100;
                v6 = (inp[1] + 5) ^ v5;
                v5 <<= 1;
                v7 = v6.wrapping_add(v5);
            }
            assert_eq!(out[1 + t as usize], v5, "{backend}: s0 = {}, lane {t}: v5", inp[0]);
            assert_eq!(out[33 + t as usize], v6, "{backend}: s0 = {}, lane {t}: v6", inp[0]);
            assert_eq!(out[65 + t as usize], v7, "{backend}: s0 = {}, lane {t}: v7", inp[0]);
        }
    });
}

/// A select's mask, made by a compare under a narrowed EXEC, read under that EXEC and again
/// after EXEC is restored (`XUMA_LOWER` CARE: under the EXEC it was made in, the mask is lowered
/// as the compare alone; outside it the lanes that were not in EXEC must still read 0). With and
/// without the branch around the narrowed code (a lane branch, or a guard). 32 lanes:
/// `v5 = 7; v6 = 9; EXEC &= t < s0; m = EXEC & (t < s1); [if any] v5 = m ? t + 2000 : t + 1000;
/// EXEC restored; v6 = m ? 5 : 3`; lane t stores v5 and v6.
#[test]
fn a_select_reads_its_mask_under_the_exec_it_was_made_in_and_outside() {
    for (branch, bits) in [(true, super::lowering::DEFAULT & !super::lowering::CARE), (false, super::lowering::DEFAULT & !super::lowering::CARE), (true, super::lowering::DEFAULT), (false, super::lowering::DEFAULT)] {
        let mut body = vec![
            sop1(0x03, 20, 128),               // s_mov_b32 s20, 0 (the mask where the branch skips its compare)
            vop1(0x001, 5, int(7)),            // v_mov_b32 v5, 7
            vop1(0x001, 6, int(9)),            // v_mov_b32 v6, 9
            vop2(0x25, 10, LITERAL, 0), 1000,  // v_add_nc_u32 v10, 1000, v0
            vop2(0x25, 11, LITERAL, 0), 2000,  // v_add_nc_u32 v11, 2000, v0
            vopc(0xC4, sgpr(0), 0),            // v_cmp_gt_u32 vcc, s0, v0
            sop1(S_AND_SAVEEXEC_B32, 13, VCC_LO),
        ];
        let mut narrowed = vop3(0x0C4, 20, sgpr(1), vgpr(0), 0x80).to_vec(); // v_cmp_gt_u32 s20, s1, v0
        narrowed.extend(vop3(0x101, 5, vgpr(10), vgpr(11), sgpr(20)));      // v_cndmask_b32 v5, v10, v11, s20
        if branch {
            body.push(sopp(S_CBRANCH_EXECZ, narrowed.len() as i32));
        }
        body.extend(narrowed);
        body.push(sop1(0x03, EXEC_LO, 13)); // s_mov_b32 exec_lo, s13
        body.extend(vop3(0x101, 6, int(3), int(5), sgpr(20))); // v_cndmask_b32 v6, 3, 5, s20
        body.push(lane_offset(8));
        body.extend(store_lane(5, 8));
        body.push(vop2(0x25, 8, LITERAL, 8));
        body.push(128);
        body.extend(store_lane(6, 8));
        body.push(V0_ZERO);
        let shader = super::with_lowering(bits, || build_cs(&body, 32, 0));
        let cases: Vec<[u32; 4]> = [(0u32, 0u32), (32, 32), (32, 0), (0, 32), (13, 20), (20, 13), (1, 31), (31, 1)].iter().map(|&(s0, s1)| [s0, s1, 0, 0]).collect();
        run_buffer_cases_on(&shader, &cases, &[("hardware", false)], 65, |backend, _, inp, out| {
            for t in 0..32u32 {
                let (inside, m) = (t < inp[0], t < inp[0] && t < inp[1]);
                let v5 = if !inside { 7 } else if m { t + 2000 } else { t + 1000 };
                let v6 = if m { 5 } else { 3 };
                let what = format!("{backend}, branch {branch}, lowering {bits}: s0 = {}, s1 = {}, lane {t}", inp[0], inp[1]);
                assert_eq!(out[1 + t as usize], v5, "{what}: v5");
                assert_eq!(out[33 + t as usize], v6, "{what}: v6");
            }
        });
    }
}

/// Legacy products whose factor is a finite number only across a join (FINITE proves it over the
/// whole module; today's local check does not): `v8 = float(t - 16)`, and in lanes `t < s0`
/// `v8 = float(t - 20)`; after the region `v9 = v8 *legacy s1` and `v10 = v8 *legacy float(t)`.
/// s1 runs over zeros, infinities and NaNs. The D3D9 rule's results: a zero factor gives +0. The
/// sign of a zero product of two finite factors is the open reference of shader-harness.md
/// (finding 4): today's lowering already multiplies plainly where it proves both factors finite,
/// and FINITE does where it proves it, so a zero there may come back -0; everything else is exact.
#[test]
fn legacy_products_of_factors_finite_across_a_join() {
    let f = f32::to_bits;
    let mut body = vec![
        vop2(0x27, 10, int(16), 0),  // v_subrev_nc_u32 v10, 16, v0: t - 16
        vop1(0x05, 8, vgpr(10)),     // v_cvt_f32_i32 v8, v10
        vopc(0xC4, sgpr(0), 0),      // v_cmp_gt_u32 vcc, s0, v0
        sop1(S_AND_SAVEEXEC_B32, 13, VCC_LO),
    ];
    let region = [
        vop2(0x27, 10, int(20), 0), // v_subrev_nc_u32 v10, 20, v0
        vop1(0x05, 8, vgpr(10)),    // v_cvt_f32_i32 v8, v10
    ];
    body.push(sopp(S_CBRANCH_EXECZ, region.len() as i32));
    body.extend(region);
    body.push(sop1(0x03, EXEC_LO, 13));
    body.extend([
        vop2(0x07, 9, vgpr(8), 2),  // v_mul_legacy_f32 v9, v8, v2 (v2 = s1)
        vop1(0x06, 11, vgpr(0)),    // v_cvt_f32_u32 v11, v0
        vop2(0x07, 12, vgpr(8), 11), // v_mul_legacy_f32 v12, v8, v11
    ]);
    body.push(lane_offset(13));
    body.extend(store_lane(9, 13));
    body.push(vop2(0x25, 13, LITERAL, 13));
    body.push(128);
    body.extend(store_lane(12, 13));
    body.push(V0_ZERO);
    let shader = build_cs(&body, 32, 0);
    let legacy = |a: f32, b: f32| if a == 0.0 || b == 0.0 { 0.0 } else { a * b };
    let mut cases = Vec::new();
    for s1 in [0.0f32, -0.0, 2.5, -1.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        for s0 in [0u32, 17, 32] {
            cases.push([s0, f(s1), 0, 0]);
        }
    }
    run_buffer_cases_on(&shader, &cases, &[("hardware", false)], 65, |backend, _, inp, out| {
        for t in 0..32u32 {
            let v8 = if t < inp[0] { t as i32 - 20 } else { t as i32 - 16 } as f32;
            let s1 = f32::from_bits(inp[1]);
            for (got, want, what, both_finite) in [
                (out[1 + t as usize], f(legacy(v8, s1)), "v8 * s1", s1.is_finite()),
                (out[33 + t as usize], f(legacy(v8, t as f32)), "v8 * t", true),
            ] {
                let zero_sign = both_finite && want == 0 && got == 0x8000_0000;
                assert!(same_float(got, want) || zero_sign, "{backend}: s0 = {}, s1 = {s1:?}, lane {t}: {what} = {got:#010x}, want {want:#010x}", inp[0]);
            }
        }
    });
}

/// The passes [`super::counted`] finds for each loop header of `body` (in block order).
fn counted_passes(body: &[u32]) -> Vec<Option<u32>> {
    let code: Vec<u8> = body.iter().chain([&S_ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
    let p = ir::build(&code, false, 8).expect("ir");
    let order = ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; p.blocks.len()];
    for (n, &b) in order.iter().enumerate() {
        rpo[b] = n;
    }
    let counted = super::counted::Counted::new(&p);
    (0..p.blocks.len())
        .filter(|&b| rpo[b] != usize::MAX)
        .filter_map(|b| {
            let back = |q: usize| rpo[q] != usize::MAX && rpo[b] <= rpo[q];
            p.blocks[b].preds.iter().any(|&q| back(q)).then(|| counted.passes(b, back))
        })
        .collect()
}

/// `s16 = start; do { s7 += s16; s16 += step } while (s16 <cmp> bound)`, the compare by its
/// SOPC opcode, the bound a literal.
fn counting_do_while(start: u8, step: u8, cmp: u8, bound: u32) -> Vec<u32> {
    vec![
        s_mov_b32(7, int(0) as u8),
        s_mov_b32(16, int(start) as u8),
        sop2(0, 7, 7, 16),                // L: s_add_u32 s7, s7, s16
        sop2(0, 16, 16, int(step) as u8), // s_add_u32 s16, s16, step
        sopc(cmp, 16, LITERAL as u8),     // s_cmp_* s16, bound
        bound,
        sopp(S_CBRANCH_SCC1, -5),
    ]
}

const S_CMP_LG_U32: u8 = 7;
const S_CMP_LT_U32: u8 = 10;

/// `XUMA_LOWER` COUNTED_LOOPS, the analysis: a loop that counts to a literal states its passes;
/// one whose bound, start or step is data, or whose count never meets its bound, does not.
#[test]
fn a_loop_counting_to_a_literal_states_its_passes() {
    assert_eq!(counted_passes(&counting_do_while(0, 1, S_CMP_LT_U32, 5000)), [Some(5000)]);
    assert_eq!(counted_passes(&counting_do_while(3, 2, S_CMP_LT_U32, 10)), [Some(4)], "3, 5, 7, 9");
    assert_eq!(counted_passes(&counting_do_while(1, 1, S_CMP_LT_U32, 0)), [Some(1)], "a do-while runs once");
    assert_eq!(counted_passes(&counting_do_while(0, 4, S_CMP_LG_U32, 64)), [Some(16)]);
    // even counts never equal 5 before the default limit: not told from a loop without end
    assert_eq!(counted_passes(&counting_do_while(0, 2, S_CMP_LG_U32, 5)), [None]);
    // the bound in a register (data)
    let mut data = counting_do_while(0, 1, S_CMP_LT_U32, 0);
    data[4] = sopc(S_CMP_LT_U32, 16, 1); // s_cmp_lt_u32 s16, s1
    data.remove(5);
    data[5] = sopp(S_CBRANCH_SCC1, -4);
    assert_eq!(counted_passes(&data), [None]);
    // the start from a register (data)
    let mut from = counting_do_while(0, 1, S_CMP_LT_U32, 100);
    from[1] = s_mov_b32(16, 0); // s16 = s0
    assert_eq!(counted_passes(&from), [None]);
    // the count stepped by a register (data)
    let mut by = counting_do_while(0, 1, S_CMP_LT_U32, 100);
    by[3] = sop2(0, 16, 16, 1); // s_add_u32 s16, s16, s1
    assert_eq!(counted_passes(&by), [None]);
    // the 16-bit immediate forms: s_movk_i32 s16, 0; L: ...; s_addk_i32 s16, 3; s_cmpk_lt_u32 s16, 300
    let keyed = [s_mov_b32(7, int(0) as u8), sopk(0x00, 16, 0), sop2(0, 7, 7, 16), sopk(0x0F, 16, 3), sopk(0x0D, 16, 300), sopp(S_CBRANCH_SCC1, -4)];
    assert_eq!(counted_passes(&keyed), [Some(100)]);
}

/// `XUMA_LOWER` COUNTED_LOOPS on the hosts: a compute loop of 5,000 passes, past the compute
/// stage's shortcut limit of 4,096, makes them all and the lane lives (`s7 = sum of 0..4999`,
/// `v0 = s7 ^ s0`). Without the switch the lane leaves the program at the limit and stores
/// nothing: the result is not the sum.
#[test]
fn a_counted_loop_past_the_stage_limit_runs_to_its_count() {
    let mut body = counting_do_while(0, 1, S_CMP_LT_U32, 5000);
    body.push(sop2(18, 7, 7, 0)); // s_xor_b32 s7, s7, s0
    body.push(vop1(0x001, 0, sgpr(7)));
    let cases = [[0, 0, 0, 0], [0x8000_0001, 0, 0, 0]];
    let on = super::lowering::DEFAULT;
    assert_ne!(on & super::lowering::COUNTED_LOOPS, 0, "the default lowering");
    let shader = super::with_lowering(on, || build_valu_cs(&body));
    run_cases(&shader, &cases, |backend, _, inp, got| {
        assert_eq!(got, (4999 * 5000 / 2) ^ inp[0], "{backend}: s0 = {:#x}", inp[0]);
    });
    let shader = super::with_lowering(on & !super::lowering::COUNTED_LOOPS, || build_valu_cs(&body));
    run_cases(&shader, &cases, |backend, _, inp, got| {
        assert_ne!(got, (4999 * 5000 / 2) ^ inp[0], "{backend}: cut at the limit without the switch");
    });
}
