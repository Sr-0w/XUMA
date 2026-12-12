//! Regression tests of translation errors the conformance suite found (docs/xuma/shader-conformance.md),
//! on programs written here by hand so they need no fixture.

use crate::emit::host::{Dispatch, Root, View};
use crate::emit::vkhost_tests::{Backends, Refused, both};
use crate::emit::{HostShader, lower, validator};
use crate::native::{ComputeIo, StageIo};
use crate::{HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource};

/// A compute program of 8 threads in one wave of 32, four root constants in `s0`-`s3` and one
/// table in `s4` whose views are `used` (kind, dwords from the table's start), lowered for both hosts.
fn compute(words: &[u32], used: &[(ResourceType, u32)]) -> crate::emit::vkhost_tests::Both {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: used.iter().map(|&(kind, at)| UsedResource { kind, root: RootType::Table, table_offset_dwords: at, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 }).collect(),
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [8, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    both(|| {
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        // As the translation of a container does: the branches whose regions hold scalars or
        // lane reads the console's wave runs once are taken by the whole wave.
        let mut wide = std::collections::HashSet::new();
        let st = loop {
            let st = crate::structure::structure_wide(&p, &wide).unwrap();
            let more: Vec<usize> = lower::scalar_splits(&p, &st).unwrap_or_default().into_iter().filter(|b| !wide.contains(b)).collect();
            if more.is_empty() {
                break st;
            }
            wide.extend(more);
        };
        let res = crate::resource::track(&p, &native.layout, native.stage, Some(&st)).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let l = lower::lower(&lower::Parts { native: &native, p: &p, st: &st, io: &io, res: &res, inputs: Vec::new(), outputs: Vec::new(), prims: Vec::new(), mesh_stride: 0 }).unwrap();
        let mut cs = HostShader {
            ray_queries: Default::default(),
            stage: HwStage::Cs,
            dxil: l.dxil,
            user_data: l.user_data,
            samplers: l.samplers,
            static_samplers: Vec::new(),
            root_cbvs: l.root_cbvs,
            root_srvs: l.root_srvs,
            root_uavs: l.root_uavs,
            root_indexed_views: res.root_indexed_views,
            kept_per_lane: None,
            stores: 0,
            store_set: None,
        };
        if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
            v.validate(&mut cs.dxil).unwrap();
        }
        // (`XUMA_CONF_FIX_DUMP=<file>`: the translated DXIL, to read with `dxc -dumpbin`.)
        if let Some(path) = std::env::var_os("XUMA_CONF_FIX_DUMP") {
            let _ = std::fs::write(path, &cs.dxil);
        }
        cs
    })
}

/// The LLVM text of a DXIL container (`dxc -dumpbin`), when a PC dxc is installed.
fn text(container: &[u8]) -> Option<String> {
    let dxc = match crate::env_var_os("XUMA_PC_DXC") {
        Some(p) => std::path::PathBuf::from(p),
        None => validator::Validator::default_path()?.with_file_name("dxc.exe"),
    };
    if !dxc.exists() {
        return None;
    }
    let file = std::env::temp_dir().join(format!("xuma-conf-fix-{}-{:?}.dxil", std::process::id(), std::thread::current().id()));
    std::fs::write(&file, container).ok()?;
    let out = std::process::Command::new(dxc).arg("-dumpbin").arg(&file).output().ok()?;
    let _ = std::fs::remove_file(&file);
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Whether the value named `name` in `text` is computed, at most `depth` definitions up, from a
/// `select`.
fn through_a_select(text: &str, name: &str, depth: u32) -> bool {
    let Some(rhs) = text.lines().find_map(|l| l.trim().strip_prefix(&format!("{name} = "))) else { return false };
    if rhs.starts_with("select ") {
        return true;
    }
    depth > 0 && rhs.split(|c: char| !(c.is_ascii_alphanumeric() || c == '%')).filter(|t| t.starts_with('%') && t.len() > 1).any(|t| through_a_select(text, t, depth - 1))
}

/// A constant buffer read at each lane's own index under an EXEC mask: the lanes the mask leaves
/// out do not load on the console. The translation loads in every lane and picks the result by
/// the guard, so the index of a lane left out must not be what its register holds: a constant
/// buffer's bound is not checked by the host, and a read far outside it loses the device (found
/// by the conformance case `mem/constant buffers`, where lanes that left a loop held loaded data
/// in the index register).
///
/// Lanes 0-3 load row `s0`; lanes 4-7, masked out, hold an index of 2^24 rows and more. Checked
/// in the translated code first (the load's row is picked by the guard), then run.
#[test]
fn a_masked_constant_buffer_load_does_not_index_with_a_lane_left_out() {
    let words = [
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (the constant buffer view)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the UAV)
        0x2C02_0082, // v_lshrrev_b32 v1, 2, v0 (0 in lanes 0-3, 1 in lanes 4-7)
        0x3402_0298, // v_lshlrev_b32 v1, 24, v1
        0x4A02_0200, // v_add_nc_u32 v1, s0, v1
        0x7E0A_02FF,
        0xDEAD_0000, // v_mov_b32 v5, 0xdead0000
        0x7D88_0084, // v_cmp_gt_u32 vcc_lo, 4, v0
        0xBE86_3C6A, // s_and_saveexec_b32 s6, vcc_lo
        0xE030_2000,
        0x8002_0501, // buffer_load_dword v5, v1, s[8:11], 0 idxen
        0xBE80_0000 | 126 << 16 | 0x03 << 8 | 6, // s_mov_b32 exec_lo, s6
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0xE070_1000,
        0x8003_0506, // buffer_store_dword v5, v6, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let shader = compute(&words, &[(ResourceType::Cbv, 0), (ResourceType::Uav, 8)]);
    let Some(dxil) = text(&shader.d3d12.dxil) else {
        eprintln!("no PC dxc to read the translation with; skipped");
        return;
    };
    let loads: Vec<&str> = dxil.lines().filter(|l| l.contains("@dx.op.cbufferLoad")).filter(|l| !l.trim_start().starts_with("declare")).collect();
    assert!(!loads.is_empty(), "no constant buffer load:\n{dxil}");
    let mut computed = 0;
    for l in &loads {
        // (the operation, the handle, the row or byte): the last operand, where it is no constant
        // (the user data's rows are).
        let open = l.find('(').unwrap();
        let args = &l[open + 1..open + l[open..].find(')').unwrap()];
        let Some(index) = args.rsplit(',').next().map(str::trim).and_then(|a| a.strip_prefix("i32 ")).filter(|v| v.starts_with('%')) else { continue };
        computed += 1;
        assert!(through_a_select(&dxil, index, 6), "the row of a load every lane runs is not picked by its guard: {l}\n{dxil}");
    }
    assert!(computed > 0, "no constant buffer load at a computed row:\n{dxil}");
    // Four rows; the program reads dword 0 of row s0.
    let data: Vec<u32> = (0..16u32).map(|i| 0x0101_0101 * (i + 1)).collect();
    let backends = Backends::and_vulkan(&shader, &[("hardware", false)], Refused::Fails);
    for row in [0u32, 2, 3] {
        for (label, out) in backends.each(&Dispatch { roots: vec![(0, Root::Constants(vec![row, 0, 0, 0, 0]))], views: &[View::Cbv(&data), View::RawUav(8)], samplers: &[], groups: [1, 1, 1] }) {
            let want: Vec<u32> = (0..8).map(|t| if t < 4 { data[4 * row as usize] } else { 0xDEAD_0000 }).collect();
            assert_eq!(out[0][..8], want[..], "{label}: row {row}");
        }
    }
}

/// The UAV's descriptor into `s[12:15]` (the table's first view).
const UAV: [u32; 3] = [
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0302,
    0xFA00_0000, // s_load_dwordx4 s[12:15], s[4:5], 0x0
];

/// `x` as a 16-bit float, rounded to nearest even (IEEE 754 binary16).
fn f16_nearest(x: f32) -> u16 {
    let bits = x.to_bits();
    let (sign, ax) = ((bits >> 16) as u16 & 0x8000, bits & 0x7FFF_FFFF);
    if ax > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if ax >= 0x477F_F000 {
        return sign | 0x7C00; // 65520 and above
    }
    if ax >= 0x3880_0000 {
        // normal: the exponent rebased, 13 bits dropped with the half and the even tie
        return sign | (((ax - 0x3800_0000) + 0xFFF + (ax >> 13 & 1)) >> 13) as u16;
    }
    let shift = 126 - (ax >> 23); // 14 and more
    if shift > 25 {
        return sign;
    }
    let m = u64::from((ax & 0x7F_FFFF) | 0x80_0000);
    sign | ((m + (1u64 << (shift - 1)) - 1 + (m >> shift & 1)) >> shift) as u16
}

#[test]
fn the_reference_rounds_halves_as_ieee_does() {
    for (x, want) in [(1.0f32, 0x3C00u16), (65504.0, 0x7BFF), (65519.9, 0x7BFF), (65520.0, 0x7C00), (f32::MAX, 0x7C00), (-2.5, 0xC100), (5.9604645e-8, 1), (2.9802322e-8, 0), (8.940697e-8, 2), (1.0 + 1.0 / 2048.0, 0x3C00), (1.0 + 3.0 / 2048.0, 0x3C02), (0.0, 0), (-0.0, 0x8000), (6.097555e-5, 0x03FF), (6.1035156e-5, 0x0400)] {
        assert_eq!(f16_nearest(x), want, "{x:e}");
    }
}

/// `v_cvt_f16_f32` rounds to nearest even, as the console's float mode has it, whatever the
/// host's own conversion does (toward zero on the AMD and NVIDIA drivers: 65519 became 65504's
/// half and the largest float stayed finite; found by the conformance case `conv/half
/// arithmetic`). Four conversions a dispatch, of the four root constants.
#[test]
fn a_float_converts_to_16_bits_to_nearest_even() {
    let mut words = UAV.to_vec();
    words.extend([
        0x7E02_1400, // v_cvt_f16_f32 v1, s0
        0x7E04_1401, // v_cvt_f16_f32 v2, s1
        0x7E06_1402, // v_cvt_f16_f32 v3, s2
        0x7E08_1403, // v_cvt_f16_f32 v4, s3
        0x340C_0084, // v_lshlrev_b32 v6, 4, v0
        0xE078_1000,
        0x8003_0106, // buffer_store_dwordx4 v[1:4], v6, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let shader = compute(&words, &[(ResourceType::Uav, 0)]);
    let mut inputs: Vec<f32> = vec![
        f32::MAX, -f32::MAX, 65519.0, 65520.0, 65504.0, 65505.0, 1.0 + 1.0 / 2048.0, 1.0 + 3.0 / 2048.0, f32::from_bits(0x3F80_1001), 0.1, -0.3, 1000.7,
        5.9604645e-8, 2.9802322e-8, 8.940697e-8, 3.1e-8, 6.1e-5, 6.0975e-5, 1e-10, 0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, 12345.678,
    ];
    let mut seed = 0x1234_5678u32;
    for _ in 0..40 {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        // any float between 2^-20 and 2^17, either sign
        inputs.push(f32::from_bits((seed & 0x807F_FFFF) | (107 + (seed >> 23) % 38) << 23));
    }
    let backends = Backends::and_vulkan(&shader, &[("hardware", false)], Refused::Fails);
    let mut wrong = Vec::new();
    for four in inputs.chunks(4) {
        let k: Vec<u32> = four.iter().map(|f| f.to_bits()).chain([0]).collect();
        for (label, out) in backends.each(&Dispatch { roots: vec![(0, Root::Constants(k.clone()))], views: &[View::RawUav(32)], samplers: &[], groups: [1, 1, 1] }) {
            for (n, x) in four.iter().enumerate() {
                let (got, want) = (out[0][n] & 0xFFFF, u32::from(f16_nearest(*x)));
                if got != want {
                    wrong.push(format!("{label}: {x:e} ({:#x}): {got:#x}, want {want:#x}", x.to_bits()));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    // A NaN stays one.
    for (label, out) in backends.each(&Dispatch { roots: vec![(0, Root::Constants(vec![0x7FC0_0000, 0xFFC0_0000, 0, 0, 0]))], views: &[View::RawUav(32)], samplers: &[], groups: [1, 1, 1] }) {
        for n in 0..2 {
            assert!(out[0][n] & 0x7C00 == 0x7C00 && out[0][n] & 0x3FF != 0, "{label}: {:#x}", out[0][n]);
        }
    }
}

/// A lane read at a number each lane holds, as the console compiler expands `WaveReadLaneAt` with
/// a per-lane index: a loop of one block that takes the first remaining lane's number, reads
/// that lane, gives the result to the lanes that hold the same number and drops them
/// (`v_readfirstlane`, `v_cmpx_eq`, `v_readlane`, `s_andn2_wrexec`, `s_cbranch_execnz`). The
/// console reads a lane whatever EXEC holds; lowered with each lane leaving the loop on its own,
/// the lanes read later had left and the read gave nothing (found by the conformance case
/// `wave/prefixes and lanes`: half the lanes read 0). The loop's own block belongs to the region
/// only some lanes run, so the loop is taken by the whole wave.
///
/// Lane t reads lane 7 - t of `16 * lane + 100`.
#[test]
fn a_lane_read_in_a_loop_reads_lanes_that_left_it() {
    let mut words = UAV.to_vec();
    words.extend([
        0x340A_0084, // v_lshlrev_b32 v5, 4, v0
        0x4A0A_0AFF,
        100, // v_add_nc_u32 v5, 100, v5
        0x4C0C_0087, // v_sub_nc_u32 v6, 7, v0
        0x7E12_0280, // v_mov_b32 v9, 0
        0xBE86_037E, // s_mov_b32 s6, exec_lo
        0xBE87_037E, // s_mov_b32 s7, exec_lo
        0x7E12_0506, // v_readfirstlane_b32 s9, v6
        0x7DA4_0C09, // v_cmpx_eq_u32 exec, s9, v6
        0xD760_0009,
        0x0000_1305, // v_readlane_b32 s9, v5, s9
        0x7E12_0209, // v_mov_b32 v9, s9
        0xBE86_4706, // s_andn2_wrexec_b32 s6, s6
        0xBF89_FFF9, // s_cbranch_execnz -7
        0xBEFE_0307, // s_mov_b32 exec_lo, s7
        0x340C_0082, // v_lshlrev_b32 v6, 2, v0
        0xE070_1000,
        0x8003_0906, // buffer_store_dword v9, v6, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let shader = compute(&words, &[(ResourceType::Uav, 0)]);
    let backends = Backends::and_vulkan(&shader, &[("hardware", false)], Refused::Fails);
    for (label, out) in backends.each(&Dispatch { roots: vec![(0, Root::Constants(vec![0; 5]))], views: &[View::RawUav(8)], samplers: &[], groups: [1, 1, 1] }) {
        let want: Vec<u32> = (0..8).map(|t| 16 * (7 - t) + 100).collect();
        assert_eq!(out[0][..8], want[..], "{label}");
    }
}

/// 64-bit float arithmetic (`v_cvt_f64_f32`, `v_mul_f64`, `v_add_f64`, `v_cvt_f32_f64`): refused
/// before the conformance case `conv/doubles`. `a * b + a` in doubles, its two dwords and its
/// nearest float.
#[test]
fn doubles_multiply_and_add() {
    let mut words = UAV.to_vec();
    words.extend([
        0x7E04_2000, // v_cvt_f64_f32 v[2:3], s0
        0x7E08_2001, // v_cvt_f64_f32 v[4:5], s1
        0xD565_0006,
        0x0002_0902, // v_mul_f64 v[6:7], v[2:3], v[4:5]
        0xD564_0006,
        0x0002_0506, // v_add_f64 v[6:7], v[6:7], v[2:3]
        0x7E02_1F06, // v_cvt_f32_f64 v1, v[6:7]
        0x3414_0084, // v_lshlrev_b32 v10, 4, v0
        0xE070_1000,
        0x8003_010A, // buffer_store_dword v1, v10, s[12:15], 0 offen
        0xE074_1004,
        0x8003_060A, // buffer_store_dwordx2 v[6:7], v10, s[12:15], 0 offen offset:4
        0xBF81_0000, // s_endpgm
    ]);
    let shader = compute(&words, &[(ResourceType::Uav, 0)]);
    let backends = Backends::and_vulkan(&shader, &[("hardware", false)], Refused::Fails);
    for (a, b) in [(1.1f32, 3.3f32), (1e20, 1e20), (16_777_217.0, 0.333_333_34), (-2.5, 1e-30), (3.0, f32::INFINITY), (0.1, -0.1)] {
        let d = f64::from(a) * f64::from(b) + f64::from(a);
        for (label, out) in backends.each(&Dispatch { roots: vec![(0, Root::Constants(vec![a.to_bits(), b.to_bits(), 0, 0, 0]))], views: &[View::RawUav(32)], samplers: &[], groups: [1, 1, 1] }) {
            assert_eq!([out[0][1], out[0][2]], [d.to_bits() as u32, (d.to_bits() >> 32) as u32], "{label}: {a:e} * {b:e} + {a:e}");
            assert_eq!(out[0][0], (d as f32).to_bits(), "{label}: the float nearest {d:e}");
        }
    }
}

// ---- Instructions the store's programs have and no test had run ----
// (the census of `conf_store_tests::the_corpus_against_a_store`: these were lowered without any
// test executing them; each is run here against a reference computed on the CPU.)

/// `x` as a 16-bit float rounded toward zero (`v_cvt_pkrtz_f16_f32`: a finite value past the
/// largest half stays the largest half).
fn f16_toward_zero(x: f32) -> u16 {
    let bits = x.to_bits();
    let (sign, ax) = ((bits >> 16) as u16 & 0x8000, bits & 0x7FFF_FFFF);
    if ax > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if ax == 0x7F80_0000 {
        return sign | 0x7C00;
    }
    if ax >= 0x4780_0000 {
        return sign | 0x7BFF;
    }
    if ax >= 0x3880_0000 {
        return sign | ((ax - 0x3800_0000) >> 13) as u16;
    }
    let shift = 126 - (ax >> 23);
    if shift > 24 {
        return sign;
    }
    sign | (((ax & 0x7F_FFFF) | 0x80_0000) >> shift) as u16
}

/// `v_cvt_f32_ubyte2`/`3` (a byte of a dword as a float), `v_cvt_pkrtz_f16_f32` (two floats
/// packed as halves, rounded toward zero), `v_fmaak_f32` (a fused multiply-add with a literal).
#[test]
fn bytes_to_floats_packed_halves_and_a_fused_literal() {
    let mut words = UAV.to_vec();
    words.extend([
        0x7E02_2600, // v_cvt_f32_ubyte2 v1, s0
        0x7E04_2800, // v_cvt_f32_ubyte3 v2, s0
        0x7E0E_0202, // v_mov_b32 v7, s2
        0x5E06_0E01, // v_cvt_pkrtz_f16_f32 v3, s1, v7
        0x5A08_0E01,
        0xBF80_0000, // v_fmaak_f32 v4, s1, v7, -1.0
        0x340C_0084, // v_lshlrev_b32 v6, 4, v0
        0xE078_1000,
        0x8003_0106, // buffer_store_dwordx4 v[1:4], v6, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ]);
    let shader = compute(&words, &[(ResourceType::Uav, 0)]);
    let backends = Backends::and_vulkan(&shader, &[("hardware", false)], Refused::Fails);
    let step = 1.0 + 1.0 / 4096.0;
    let mut wrong = Vec::new();
    for (bytes, a, b) in [
        (0x1234_5678u32, 1.5f32, -2.25f32),
        (0xFF00_80FF, step, step), // the product's last bit is lost unless the multiply-add is fused
        (0x00FF_0000, 65519.9, 1.000_1),
        (0x8000_0001, 1e-6, -3.3e-7),
        (0, 123_456.7, 0.333_333_34),
        (0xABCD_EF01, -0.1, 1e10),
    ] {
        let want = [((bytes >> 16) & 0xFF) as f32, (bytes >> 24) as f32].map(f32::to_bits);
        let packed = u32::from(f16_toward_zero(a)) | u32::from(f16_toward_zero(b)) << 16;
        let fused = a.mul_add(b, -1.0).to_bits();
        for (label, out) in backends.each(&Dispatch { roots: vec![(0, Root::Constants(vec![bytes, a.to_bits(), b.to_bits(), 0, 0]))], views: &[View::RawUav(32)], samplers: &[], groups: [1, 1, 1] }) {
            let got = &out[0][..4];
            if got != [want[0], want[1], packed, fused] {
                wrong.push(format!("{label}: {bytes:#x}, {a:e}, {b:e}: {got:x?}, want {:x?}", [want[0], want[1], packed, fused]));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `v_cmpx_lg_f32`, `_eq_`, `_ge_`, `_le_`, `_neq_` (compares that narrow EXEC) and `v_cmp_le_i32`.
/// Lane t holds t - 3; each compare is of `s1` against it (`s1 OP lane`), and a lane the compare
/// keeps writes 1. `s1` a number, a number no lane holds, a NaN.
#[test]
fn float_compares_that_narrow_exec() {
    let narrowed = |op: u32, v: u32| {
        [
            0xBE87_037E,                       // s_mov_b32 s7, exec_lo
            0x7C00_0C01 | op << 17,            // v_cmpx_<op>_f32 exec, s1, v6
            0x7E00_0281 | v << 17,             // v_mov_b32 v<v>, 1
            0xBEFE_0307,                       // s_mov_b32 exec_lo, s7
        ]
    };
    let mut words = UAV.to_vec();
    words.extend([
        0x7E0C_0D00, // v_cvt_f32_u32 v6, v0
        0x060C_0CFF,
        0xC040_0000, // v_add_f32 v6, -3.0, v6
        0x7E02_0280, // v_mov_b32 v1, 0
        0x7E04_0280, // v_mov_b32 v2, 0
        0x7E06_0280, // v_mov_b32 v3, 0
        0x7E08_0280, // v_mov_b32 v4, 0
        0x7E0A_0280, // v_mov_b32 v5, 0
        0x7E10_0281, // v_mov_b32 v8, 1
    ]);
    for (op, v) in [(0x15, 1), (0x12, 2), (0x16, 3), (0x13, 4), (0x1D, 5)] {
        words.extend(narrowed(op, v));
    }
    words.extend([
        0x7D06_0002, // v_cmp_le_i32 vcc, s2, v0
        0x0212_1080, // v_cndmask_b32 v9, 0, v8, vcc
        0x7E14_0209 | 256, // v_mov_b32 v10, v9
        0x7E12_0305, // v_mov_b32 v9, v5 (the fifth compare's lanes)
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0xE078_1000,
        0x8003_0106, // buffer_store_dwordx4 v[1:4], v6, s[12:15], 0 offen
        0xE074_1010,
        0x8003_0906, // buffer_store_dwordx2 v[9:10], v6, s[12:15], 0 offen offset:16
        0xBF81_0000, // s_endpgm
    ]);
    let shader = compute(&words, &[(ResourceType::Uav, 0)]);
    let backends = Backends::and_vulkan(&shader, &[("hardware", false)], Refused::Fails);
    let mut wrong = Vec::new();
    for (a, k) in [(1.0f32, 3i32), (-3.0, -1), (0.5, 100), (f32::NAN, 0), (4.0, 7), (f32::INFINITY, i32::MIN)] {
        for (label, out) in backends.each(&Dispatch { roots: vec![(0, Root::Constants(vec![0, a.to_bits(), k as u32, 0, 0]))], views: &[View::RawUav(64)], samplers: &[], groups: [1, 1, 1] }) {
            for t in 0..8usize {
                let x = t as f32 - 3.0;
                // lg: ordered and different; neq: not equal, a NaN included.
                let want = [a < x || a > x, a == x, a >= x, a <= x, a != x, k <= t as i32].map(u32::from);
                let got = &out[0][8 * t..8 * t + 6];
                if got != want {
                    wrong.push(format!("{label}: {a:e} against {x}, {k} against {t}: {got:?}, want {want:?} (lg, eq, ge, le, neq, le_i32)"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `s_cmp_gt_i32`, `s_cmp_lt_i32`, `s_cmp_le_u32`, `s_cmp_eq_u64` (into SCC, read by
/// `s_cselect_b32`) and `s_bfm_b32` (a mask of `s0` bits shifted left by `s1`).
#[test]
fn scalar_compares_and_a_bit_field_mask() {
    let mut words = UAV.to_vec();
    words.extend([
        0xBF02_0100, // s_cmp_gt_i32 s0, s1
        0x8505_8081, // s_cselect_b32 s5, 1, 0
        0xBF04_0100, // s_cmp_lt_i32 s0, s1
        0x8506_8081, // s_cselect_b32 s6, 1, 0
        0xBF0B_0100, // s_cmp_le_u32 s0, s1
        0x8507_8081, // s_cselect_b32 s7, 1, 0
        0xBF12_0200, // s_cmp_eq_u64 s[0:1], s[2:3]
        0x8508_8081, // s_cselect_b32 s8, 1, 0
        0x9209_0100, // s_bfm_b32 s9, s0, s1
        0x7E02_0205, // v_mov_b32 v1, s5
        0x7E04_0206, // v_mov_b32 v2, s6
        0x7E06_0207, // v_mov_b32 v3, s7
        0x7E08_0208, // v_mov_b32 v4, s8
        0x7E0A_0209, // v_mov_b32 v5, s9
        0x340C_0085, // v_lshlrev_b32 v6, 5, v0
        0xE078_1000,
        0x8003_0106, // buffer_store_dwordx4 v[1:4], v6, s[12:15], 0 offen
        0xE070_1010,
        0x8003_0506, // buffer_store_dword v5, v6, s[12:15], 0 offen offset:16
        0xBF81_0000, // s_endpgm
    ]);
    let shader = compute(&words, &[(ResourceType::Uav, 0)]);
    let backends = Backends::and_vulkan(&shader, &[("hardware", false)], Refused::Fails);
    let mut wrong = Vec::new();
    for k in [[5u32, 3, 5, 3], [3, 5, 3, 6], [0xFFFF_FFFF, 1, 0xFFFF_FFFF, 1], [0x8000_0000, 0x7FFF_FFFF, 0, 0], [7, 7, 7, 7], [33, 40, 33, 41], [0, 31, 0, 31]] {
        let want = [
            u32::from((k[0] as i32) > k[1] as i32),
            u32::from((k[0] as i32) < k[1] as i32),
            u32::from(k[0] <= k[1]),
            u32::from(k[0] == k[2] && k[1] == k[3]),
            ((1u32 << (k[0] & 31)) - 1) << (k[1] & 31),
        ];
        let mut roots = k.to_vec();
        roots.push(0);
        for (label, out) in backends.each(&Dispatch { roots: vec![(0, Root::Constants(roots.clone()))], views: &[View::RawUav(64)], samplers: &[], groups: [1, 1, 1] }) {
            if out[0][..5] != want {
                wrong.push(format!("{label}: {k:x?}: {:x?}, want {want:x?} (gt_i32, lt_i32, le_u32, eq_u64, bfm)", &out[0][..5]));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
