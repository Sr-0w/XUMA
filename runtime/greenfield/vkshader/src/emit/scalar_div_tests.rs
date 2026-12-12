//! Scalar buffer loads across a view's end and the f32 division sequence (`v_div_scale`,
//! `v_div_fmas`, `v_div_fixup`), end to end on the D3D12 host and the Vulkan test host
//! (`vkhost_tests`). Moved out of `emit/mod.rs` so that they change without changing the
//! translator's source hash (`build.rs` leaves `*_tests.rs` out of it).

use super::host::{Dispatch, Root, Stride, View};
use super::vkhost_tests::{Backends, Refused, both};
use super::HostShader;

/// What [`super::lower::lower`] gives, as the host takes it.
fn host_shader(l: super::lower::Lowered) -> HostShader {
    HostShader {
        ray_queries: Default::default(),
        stage: super::HwStage::Cs,
        dxil: l.dxil,
        user_data: l.user_data,
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: l.root_cbvs,
        root_srvs: l.root_srvs,
        root_uavs: l.root_uavs,
        root_indexed_views: Vec::new(),
        kept_per_lane: None,
        stores: 0,
        store_set: None,
    }
}

/// `s_buffer_load_dwordx4`, `x8` and `x16` from a raw SRV read the dwords
/// the console's range-checked load reads, a call a dword or
/// (`XUMA_SHADER_OPT` with 64) a call for every four: also where a
/// call's four dwords lie across the view's end (the dwords out of it
/// are 0, the others are read). On the software adapter only: run the
/// test once plain and once with `XUMA_SHADER_OPT=127`.
/// (And on the Vulkan test host.)
#[test]
fn scalar_buffer_loads_read_the_same_dwords_one_call_or_four() {
    // (first register, dwords) of the three loads, in order.
    const LOADS: [(u32, u32); 3] = [(16, 8), (24, 4), (32, 16)];
    let mut words: Vec<u32> = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (the SRV)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the UAV)
        0xF42C_0404,
        0x0000_0000, // s_buffer_load_dwordx8 s[16:23], s[8:11], s0
        0xF428_0604,
        0xFA00_0008, // s_buffer_load_dwordx4 s[24:27], s[8:11], 0x8
        0xF430_0804,
        0x0200_0004, // s_buffer_load_dwordx16 s[32:47], s[8:11], s1, 0x4
    ];
    let mut out_dword = 0u32;
    for (first, n) in LOADS {
        for k in 0..n {
            // v_mov_b32 v1, s<first + k>
            words.push(0x7E00_0000 | 1 << 17 | 0x001 << 9 | (first + k));
            // buffer_store_dword v1, s[12:15], offset 4 * out_dword
            words.push(0x38 << 26 | 0x1C << 18 | (4 * out_dword));
            words.push(0x80 << 24 | (12 >> 2) << 16 | 1 << 8);
            out_dword += 1;
        }
    }
    words.push(0xBF81_0000); // s_endpgm
    let table = |kind, at| crate::UsedResource {
        kind,
        root: crate::RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![
            crate::RootParam {
                root: crate::RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            crate::RootParam {
                root: crate::RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![table(crate::ResourceType::Srv, 0), table(crate::ResourceType::Uav, 8)],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo {
            rsrc2: 5 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let make = || {
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts {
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
        .unwrap();
        let mut cs = host_shader(l);
        if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
            v.validate(&mut cs.dxil).unwrap();
        }
        cs
    };
    // The calls that read the SRV: 28 a dword, 7 with four a call.
    let wide = super::shader_opt() & super::bitcode::opt::WIDE != 0;
    let cs = both(make);
    let backends = Backends::and_vulkan(&cs, &[("warp", true)], Refused::Fails);
    if !backends.any() {
        eprintln!("no software adapter or Vulkan host; the dispatch is skipped");
        return;
    }
    // Twelve dwords: the loads below run across the view's end.
    let data: Vec<u32> = (0..12u32).map(|i| 0x1111_1111u32.wrapping_mul(i + 1) ^ 0x8000_0000).collect();
    let dword = |byte: u64| -> u32 {
        if byte.is_multiple_of(4) && byte + 4 <= 4 * data.len() as u64 { data[(byte / 4) as usize] } else { 0 }
    };
    for (s0, s1) in [(0u32, 0u32), (16, 0), (24, 4), (40, 28), (48, 44), (8, 12)] {
        let ran = backends.each(&Dispatch {
            roots: vec![(0, Root::Constants(vec![s0, s1, 0, 0, 0]))],
            views: &[View::Buffer { data: &data, stride: Stride::Raw }, View::RawUav(32)],
            samplers: &[],
            groups: [1, 1, 1],
        });
        let starts = [u64::from(s0), 8, u64::from(s1) + 4];
        let mut want = Vec::new();
        for (&(_, n), start) in LOADS.iter().zip(starts) {
            want.extend((0..u64::from(n)).map(|k| dword(start + 4 * k)));
        }
        for (label, out) in ran {
            eprintln!("{label}: offsets {s0} and {s1}, four dwords a call: {wide}: {:x?}", &out[0][..28]);
            assert_eq!(out[0][..28], want[..], "{label}: offsets {s0} and {s1}, four dwords a call: {wide}");
        }
    }
}

/// Dwords of a constant buffer view at computed addresses (`s_buffer_load_dwordx8` at `s0`,
/// `s_buffer_load_dwordx4` at `s1 + 4`, and `s_buffer_load_dwordx8` at `16 * s2 + 8`, an address
/// whose place in its row is known): each is the view's dword at that byte, with the row and
/// selects of the legacy load and with `XUMA_LOWER` CBUF_DWORD (DXIL's scalar load, or the row
/// where the place in it is known), on the hosts that take the program (D3D12 hosts do not take the
/// scalar load). Addresses inside the view only (what a host reads past a constant buffer is its own).
#[test]
fn constant_buffer_dwords_at_computed_addresses_are_the_views_dwords() {
    const LOADS: [(u32, u32); 3] = [(16, 8), (24, 4), (28, 8)];
    let mut words: Vec<u32> = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (the constant buffer view)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the UAV)
        0xF42C_0404,
        0x0000_0000, // s_buffer_load_dwordx8 s[16:23], s[8:11], s0
        0xF428_0604,
        0x0200_0004, // s_buffer_load_dwordx4 s[24:27], s[8:11], s1, 0x4
        0x8F02_8402, // s_lshl_b32 s2, s2, 4
        0xF42C_0704,
        0x0400_0008, // s_buffer_load_dwordx8 s[28:35], s[8:11], s2, 0x8
    ];
    let mut out_dword = 0u32;
    for (first, n) in LOADS {
        for k in 0..n {
            words.push(0x7E00_0000 | 1 << 17 | 0x001 << 9 | (first + k)); // v_mov_b32 v1, s<first + k>
            words.push(0x38 << 26 | 0x1C << 18 | (4 * out_dword)); // buffer_store_dword v1, s[12:15], 4 * out_dword
            words.push(0x80 << 24 | (12 >> 2) << 16 | 1 << 8);
            out_dword += 1;
        }
    }
    words.push(0xBF81_0000); // s_endpgm
    let table = |kind, at| crate::UsedResource { kind, root: crate::RootType::Table, table_offset_dwords: at, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 };
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![
            crate::RootParam { root: crate::RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            crate::RootParam { root: crate::RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![table(crate::ResourceType::Cbv, 0), table(crate::ResourceType::Uav, 8)],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 5 << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let make = || {
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts { native: &native, p: &p, st: &st, io: &io, res: &res, inputs: Vec::new(), outputs: Vec::new(), prims: Vec::new(), mesh_stride: 0 }).unwrap();
        let mut cs = host_shader(l);
        if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
            v.validate(&mut cs.dxil).unwrap();
        }
        cs
    };
    // 32 dwords: every address below is inside the view.
    let data: Vec<u32> = (0..32u32).map(|i| 0x1111_1111u32.wrapping_mul(i + 1) ^ 0x8000_0000).collect();
    for bits in [super::lowering::DEFAULT, super::lowering::DEFAULT & !super::lowering::CBUF_DWORD] {
        let cs = super::with_lowering(bits, || both(make));
        // (The scalar load is an operation DXC never writes and D3D12 hosts do not take: this
        // machine's hardware driver loses its device compiling it and WARP faults, 2026-12-10.
        // That lowering runs on the Vulkan host, the path the title's programs take; the legacy
        // one on every host.)
        let scalar = bits & super::lowering::CBUF_DWORD != 0;
        let devices: &[(&'static str, bool)] = if scalar { &[] } else { &[("hardware", false), ("warp", true)] };
        let backends = Backends::and_vulkan(&cs, devices, Refused::Fails);
        if !backends.any() {
            eprintln!("no host; the dispatch is skipped");
            return;
        }
        for (s0, s1, s2) in [(0u32, 0u32, 0u32), (16, 0, 1), (24, 4, 5), (40, 28, 3), (96, 108, 2), (8, 12, 4), (4, 52, 5)] {
            let ran = backends.each(&Dispatch {
                roots: vec![(0, Root::Constants(vec![s0, s1, s2, 0, 0]))],
                views: &[View::Cbv(&data), View::RawUav(32)],
                samplers: &[],
                groups: [1, 1, 1],
            });
            let want: Vec<u32> = (0..8).map(|k| data[(s0 / 4 + k) as usize]).chain((0..4).map(|k| data[((s1 + 4) / 4 + k) as usize])).chain((0..8).map(|k| data[(4 * s2 + 2 + k) as usize])).collect();
            assert!(!ran.is_empty(), "no host ran lowering {bits}");
            for (label, out) in ran {
                assert_eq!(out[0][..20], want[..], "{label}: offsets {s0} and {s1}, lowering {bits}");
            }
        }
    }
}

/// Pass B item 1 (direct descriptors): a constant buffer view read through a table. Where the
/// slot's record names the view whole (tag, kind 1: address and size inline), its dwords come
/// from title memory at the record's address, bounded by the record's size, and the host's
/// descriptor at the slot is not read; with no record at the slot the host's descriptor is read,
/// as without direct descriptors. On the Vulkan test host (the D3D12 hosts have no title window).
#[test]
fn direct_constants_named_whole_are_read_by_address_within_their_size() {
    let words: Vec<u32> = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (the constant buffer view)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the UAV)
        0xF428_0604,
        0xFA00_0008, // s_buffer_load_dwordx4 s[24:27], s[8:11], 0x8
        0x7E02_0218, // v_mov_b32 v1, s24
        0x38 << 26 | 0x1C << 18,
        0x80 << 24 | (12 >> 2) << 16 | 1 << 8, // buffer_store_dword v1, s[12:15], offset 0
        0x7E02_0219, // v_mov_b32 v1, s25
        0x38 << 26 | 0x1C << 18 | 4,
        0x80 << 24 | (12 >> 2) << 16 | 1 << 8,
        0x7E02_021A, // v_mov_b32 v1, s26
        0x38 << 26 | 0x1C << 18 | 8,
        0x80 << 24 | (12 >> 2) << 16 | 1 << 8,
        0x7E02_021B, // v_mov_b32 v1, s27
        0x38 << 26 | 0x1C << 18 | 12,
        0x80 << 24 | (12 >> 2) << 16 | 1 << 8,
        0xBF81_0000, // s_endpgm
    ];
    let table = |kind, at| crate::UsedResource {
        kind,
        root: crate::RootType::Table,
        table_offset_dwords: at,
        lower_bound: 0,
        stride: 4,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![
            crate::RootParam { root: crate::RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            crate::RootParam { root: crate::RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![table(crate::ResourceType::Cbv, 0), table(crate::ResourceType::Uav, 8)],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 5 << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let make = || {
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts { native: &native, p: &p, st: &st, io: &io, res: &res, inputs: Vec::new(), outputs: Vec::new(), prims: Vec::new(), mesh_stride: 0 }).unwrap();
        host_shader(l)
    };
    super::shader::DIRECT_DESC_HERE.set(Some(true));
    let cs = both(make);
    super::shader::DIRECT_DESC_HERE.set(None);
    let backends = Backends::and_vulkan(&cs, &[], Refused::Fails);
    if !backends.any() {
        eprintln!("no Vulkan host; the dispatch is skipped");
        return;
    }
    // What the host's descriptor at the slot shows, and what title memory holds at 0x1000.
    let through_the_heap: Vec<u32> = (0..8u32).map(|i| 0xAAAA_0000 | i).collect();
    let in_title_memory: Vec<u32> = (0..8u32).map(|i| 0x7171_0000 | i).collect();
    let dispatch = Dispatch {
        roots: vec![(0, Root::Constants(vec![0, 0, 0, 0, 0]))],
        views: &[View::Cbv(&through_the_heap), View::RawUav(32)],
        samplers: &[],
        groups: [1, 1, 1],
    };
    let tag = u32::from_le_bytes(*b"vVIE");
    // The record of slot 0 (the view heap starts at title address 0): kind 1, the view at 0x1000,
    // `size` bytes.
    let record = |size: u32| [tag, 0x1000u32, 1 << 30 | size << 15];
    let (out_record, raw_row) = ([tag, 0x80_0000u32, 2 << 30 | 2 << 8], [0u32, 0, 128, 1]);
    for (what, memory, want) in [
        ("no record at the slot: the host's descriptor", vec![(0x1000u64, &in_title_memory[..])], [0xAAAA_0002u32, 0xAAAA_0003, 0xAAAA_0004, 0xAAAA_0005]),
        ("a record naming 32 bytes: title memory", vec![(0, &record(32)[..]), (0x1000, &in_title_memory[..])], [0x7171_0002, 0x7171_0003, 0x7171_0004, 0x7171_0005]),
        ("a record naming 16 bytes: the dwords past them read 0", vec![(0, &record(16)[..]), (0x1000, &in_title_memory[..])], [0x7171_0002, 0x7171_0003, 0, 0]),
        // The aligned case above and these three cases cover every bitfield width.
        ("an inline view one byte into a dword", vec![(0, &[tag, 0x1001u32, 1 << 30 | 32 << 15][..]), (0x1000, &in_title_memory[..])], [0x0371_7100, 0x0471_7100, 0x0571_7100, 0x0671_7100]),
        ("an inline view two bytes into a dword", vec![(0, &[tag, 0x1002u32, 1 << 30 | 32 << 15][..]), (0x1000, &in_title_memory[..])], [0x0003_7171, 0x0004_7171, 0x0005_7171, 0x0006_7171]),
        ("an inline view three bytes into a dword", vec![(0, &[tag, 0x1003u32, 1 << 30 | 32 << 15][..]), (0x1000, &in_title_memory[..])], [0x7100_0371, 0x7100_0471, 0x7100_0571, 0x7100_0671]),
        ("bytes that are no record (no tag): the host's descriptor", vec![(0, &[7u32, 0x1000, 1 << 30 | 32 << 15][..]), (0x1000, &in_title_memory[..])], [0xAAAA_0002, 0xAAAA_0003, 0xAAAA_0004, 0xAAAA_0005]),
    ] {
        // The results' buffer is written by address (item 2): its slot holds the record of a raw
        // view of placed memory, where the test host puts the buffer.
        let mut memory = memory;
        memory.push((32, &out_record[..]));
        memory.push(((1u64 << 40) + u64::from(super::shader::VIEW_SHAPES + 32), &raw_row[..]));
        for (label, out) in backends.each_at(&dispatch, &memory, None) {
            assert_eq!(out[0][..4], want, "{label}: {what}");
        }
    }
}

/// Pass B item 2 (direct descriptors): raw buffer views read and written by address, found from
/// the slot's record alone. The scalar loads of `scalar_buffer_loads_read_the_same_dwords_one_
/// call_or_four` (across the view's end: the dwords out of it are 0) and the dword stores of
/// their results, with the two views named three ways: a view of placed memory (kind 2: the
/// record's address and its shape's row), a view-table entry (kind 0: the host's tables at the
/// entry's own index), and a view that begins two bytes into a dword (read and written from that
/// very byte). No host descriptor is involved: the heap slots hold nothing the shader reads.
/// On the Vulkan test host.
#[test]
fn direct_raw_buffers_are_read_and_written_by_address_from_their_records() {
    use super::shader::{VIEW_ADDRESSES, VIEW_SHAPES, VIEW_SIZES, VIEWS_AT};
    const LOADS: [(u32, u32); 3] = [(16, 8), (24, 4), (32, 16)];
    let mut words: Vec<u32> = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0 (the SRV)
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20 (the UAV)
        0xF42C_0404,
        0x0000_0000, // s_buffer_load_dwordx8 s[16:23], s[8:11], s0
        0xF428_0604,
        0xFA00_0008, // s_buffer_load_dwordx4 s[24:27], s[8:11], 0x8
        0xF430_0804,
        0x0200_0004, // s_buffer_load_dwordx16 s[32:47], s[8:11], s1, 0x4
    ];
    let mut out_dword = 0u32;
    for (first, n) in LOADS {
        for k in 0..n {
            words.push(0x7E00_0000 | 1 << 17 | 0x001 << 9 | (first + k)); // v_mov_b32 v1, s<first + k>
            words.push(0x38 << 26 | 0x1C << 18 | (4 * out_dword)); // buffer_store_dword v1, s[12:15], offset
            words.push(0x80 << 24 | (12 >> 2) << 16 | 1 << 8);
            out_dword += 1;
        }
    }
    words.push(0xBF81_0000); // s_endpgm
    let table = |kind, at| crate::UsedResource { kind, root: crate::RootType::Table, table_offset_dwords: at, lower_bound: 0, stride: 4, dwords: 4, user_data: 4, slot: 1 };
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 4,
        layout: vec![
            crate::RootParam { root: crate::RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            crate::RootParam { root: crate::RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used: vec![table(crate::ResourceType::Srv, 0), table(crate::ResourceType::Uav, 8)],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo { rsrc2: 5 << 1, threads: [1, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let make = || {
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts { native: &native, p: &p, st: &st, io: &io, res: &res, inputs: Vec::new(), outputs: Vec::new(), prims: Vec::new(), mesh_stride: 0 }).unwrap();
        host_shader(l)
    };
    super::shader::DIRECT_DESC_HERE.set(Some(true));
    let cs = both(make);
    super::shader::DIRECT_DESC_HERE.set(None);
    let backends = Backends::and_vulkan(&cs, &[], Refused::Fails);
    if !backends.any() {
        eprintln!("no Vulkan host; the dispatch is skipped");
        return;
    }
    let data: Vec<u32> = (0..12u32).map(|i| 0x1111_1111u32.wrapping_mul(i + 1) ^ 0x8000_0000).collect();
    // Where the test host puts the two views' bytes in title memory (its `VIEWS_AT`, each view on
    // 256 bytes): the SRV's twelve dwords, then the UAV's 32.
    let (srv_at, uav_at) = (0x80_0000u32, 0x80_0100u32);
    let tag = u32::from_le_bytes(*b"vVIE");
    let table_at = |byte: u32| (1u64 << 40) + u64::from(byte);
    // A view of placed memory: kind 2, address bits 32-39 in the low byte of w1, the shape above.
    let placed = |address: u32, shape: u32| [tag, address, 2 << 30 | shape << 8];
    // Shape rows: 1 = a raw view of 48 bytes, 2 = a raw view of 128 bytes, 3 = 40 bytes from
    // byte 8 on (a first element of 2 dwords).
    let rows: [(u32, [u32; 4]); 3] = [(1, [0, 0, 48, 1]), (2, [0, 0, 128, 1]), (3, [8, 0, 40, 1])];
    let shape_rows: Vec<(u64, &[u32])> = rows.iter().map(|(n, r)| (table_at(VIEW_SHAPES + 16 * n), &r[..])).collect();
    // A view-table entry (kind 0, generation 1): entry 5 is the SRV, entry 6 the UAV.
    let entry = |i: u32| [tag, i, 1];
    let e_stride = |i: u32| table_at(4 * (VIEWS_AT + i));
    let e_address = |i: u32| table_at(VIEW_ADDRESSES + 8 * (VIEWS_AT + i));
    let e_size = |i: u32| table_at(VIEW_SIZES + 4 * i);
    let (one, srv_addr, uav_addr, srv_size, uav_size) = ([1u32], [srv_at, 0], [uav_at, 0], [48u32], [128u32]);
    let entries: Vec<(u64, &[u32])> = vec![
        (e_stride(5), &one[..]), (e_address(5), &srv_addr[..]), (e_size(5), &srv_size[..]),
        (e_stride(6), &one[..]), (e_address(6), &uav_addr[..]), (e_size(6), &uav_size[..]),
    ];
    // What a load of the view's byte `byte` gives: the dword if it lies whole inside `bytes`.
    let image: Vec<u8> = data.iter().flat_map(|w| w.to_le_bytes()).collect();
    let dword = |base: usize, bytes: usize, byte: u64| -> u32 {
        let b = byte as usize;
        if b + 4 <= bytes { u32::from_le_bytes(image[base + b..base + b + 4].try_into().unwrap()) } else { 0 }
    };
    // A wide access at the end of the u32 offset space cannot wrap its
    // later dwords into the first bytes of the view.
    for (s0, s1) in [(0u32, 0u32), (16, 0), (24, 4), (40, 28), (48, 44), (8, 12), (u32::MAX - 3, 44)] {
        let dispatch = Dispatch {
            roots: vec![(0, Root::Constants(vec![s0, s1, 0, 0, 0]))],
            views: &[View::Buffer { data: &data, stride: Stride::Raw }, View::RawUav(32)],
            samplers: &[],
            groups: [1, 1, 1],
        };
        let starts = [u64::from(s0), 8, u64::from(s1) + 4];
        let want = |base: usize, bytes: usize| -> Vec<u32> {
            let mut w = Vec::new();
            for (&(_, n), start) in LOADS.iter().zip(starts) {
                w.extend((0..u64::from(n)).map(|k| dword(base, bytes, start + 4 * k)));
            }
            w
        };
        // Placed views: the SRV whole, then from its byte 8 on (shape 3), then from its byte 2.
        for (what, srv, base, bytes) in [
            ("placed views", placed(srv_at, 1), 0usize, 48usize),
            ("a placed view with a first element", placed(srv_at, 3), 8, 40),
            ("a placed view two bytes into a dword", placed(srv_at + 2, 3), 10, 38),
        ] {
            // (Shape 3 has 40 bytes; from byte 2 + 8 of the data only 38 are the data's: the
            // last two bytes it reads are the zeros after them.)
            let uav = placed(uav_at, 2);
            let mut memory: Vec<(u64, &[u32])> = vec![(0, &srv[..]), (32, &uav[..])];
            memory.extend(shape_rows.iter().copied());
            let mut padded = image.clone();
            padded.resize(64, 0);
            let expect: Vec<u32> = {
                let mut w = Vec::new();
                for (&(_, n), start) in LOADS.iter().zip(starts) {
                    w.extend((0..u64::from(n)).map(|k| {
                        let b = (start + 4 * k) as usize;
                        let inside = if what.starts_with("a placed view two") { 40 } else { bytes };
                        if b + 4 <= inside { u32::from_le_bytes(padded[base + b..base + b + 4].try_into().unwrap()) } else { 0 }
                    }));
                }
                w
            };
            for (label, out) in backends.each_at(&dispatch, &memory, None) {
                assert_eq!(out[0][..28], expect[..], "{label}: {what}, offsets {s0} and {s1}");
            }
        }
        // View-table entries.
        let (srv, uav) = (entry(5), entry(6));
        let mut memory: Vec<(u64, &[u32])> = vec![(0, &srv[..]), (32, &uav[..])];
        memory.extend(entries.iter().copied());
        for (label, out) in backends.each_at(&dispatch, &memory, None) {
            assert_eq!(out[0][..28], want(0, 48)[..], "{label}: view-table entries, offsets {s0} and {s1}");
        }
        // No record at the slots: no view, every load reads 0 and nothing is stored.
        for (label, out) in backends.each_at(&dispatch, &[], None) {
            assert_eq!(out[0][..28], [0u32; 28], "{label}: slots without a record, offsets {s0} and {s1}");
        }
    }
    // A store into a view that begins two bytes into a dword lands from that very byte.
    let dispatch = Dispatch {
        roots: vec![(0, Root::Constants(vec![0, 0, 0, 0, 0]))],
        views: &[View::Buffer { data: &data, stride: Stride::Raw }, View::RawUav(32)],
        samplers: &[],
        groups: [1, 1, 1],
    };
    let (srv, uav) = (placed(srv_at, 1), placed(uav_at + 2, 2));
    let mut memory: Vec<(u64, &[u32])> = vec![(0, &srv[..]), (32, &uav[..])];
    memory.extend(shape_rows.iter().copied());
    let starts = [0u64, 8, 4];
    let mut stored: Vec<u32> = Vec::new();
    for (&(_, n), start) in LOADS.iter().zip(starts) {
        stored.extend((0..u64::from(n)).map(|k| dword(0, 48, start + 4 * k)));
    }
    let mut bytes = vec![0u8; 2];
    bytes.extend(stored.iter().flat_map(|w| w.to_le_bytes()));
    bytes.resize(128, 0);
    let expect: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    for (label, out) in backends.each_at(&dispatch, &memory, None) {
        assert_eq!(out[0][..], expect[..], "{label}: stores into a view two bytes into a dword");
    }
}

// Exercise the fixup with independent q/den/num, not only a complete
// division sequence: the important q=NaN corner cannot be assumed away.
fn div_fixup_corner_fixture() -> super::lower::Lowered {
    let words: &[u32] = &[
        0xBE85_0380,
        0xF408_0202, 0xFA00_0000,
        0xF408_0302, 0xFA00_0020,
        0x340E_0084, // v7 = 16 * lane
        0xE038_1000, 0x8002_0107, // load v1..v4 (q, denominator, numerator, pad)
        0xD55F_0001, 0x040E_0501, // fixup v1, v1, v2, v3
        0x340E_0082,
        0xE070_1000, 0x8003_0107,
        0xBF81_0000,
    ];
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 9,
        layout: vec![
            crate::RootParam {
                root: crate::RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            crate::RootParam {
                root: crate::RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![
            crate::UsedResource {
                kind: crate::ResourceType::Srv,
                root: crate::RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
            crate::UsedResource {
                kind: crate::ResourceType::Uav,
                root: crate::RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
        ],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo {
            rsrc2: 5 << 1,
            threads: [12, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
    let io = crate::io::raise(&p, &native).unwrap();
    let st = crate::structure::structure(&p).unwrap();
    let l = super::lower::lower(&super::lower::Parts {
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
    .unwrap();
    l
}

#[test]
fn div_fixup_corner_program_lowers_without_gpu() {
    let l = div_fixup_corner_fixture();
    assert!(!l.dxil.is_empty());
}

/// `v_div_fixup_f32` over the q = NaN corners and NaN/inf/zero operands (hardware D3D12 and
/// Vulkan).
#[test]
#[ignore = "requires an explicitly available D3D12 adapter"]
fn div_fixup_corner_program_executes_on_gpu() {
    let cs = both(|| host_shader(div_fixup_corner_fixture()));
    let cases: [(u32, u32, u32, u32); 12] = [
        (0x7fc00000, 0x3f800000, 0x00000000, 0x00000000),
        (0x7fc00000, 0xbf800000, 0x00000000, 0x80000000),
        (0x7fc00000, 0xbf800000, 0x80000000, 0x00000000),
        (0x7fc00000, 0x7f800000, 0x3f800000, 0x00000000),
        (0x7fc00000, 0xff800000, 0x40400000, 0x80000000),
        (0x7fc00000, 0x00000000, 0x3f800000, 0x7f800000),
        (0x7fc00000, 0x3f800000, 0x7f800000, 0x7f800000),
        (0x7fc00000, 0x3f800000, 0x3f800000, 0x7f800000),
        (0x7fc00000, 0x00000000, 0x00000000, 0xffc00000),
        (0x7fc00000, 0x7f800000, 0x7f800000, 0xffc00000),
        (0x40000000, 0x3f800000, 0x7fa00000, 0x7fe00000),
        (0x40000000, 0xffa00000, 0x3f800000, 0xffe00000),
    ];
    let inputs: Vec<u32> = cases.iter().flat_map(|&(q, d, n, _)| [q, d, n, 0]).collect();
    let backends = Backends::on(&cs, &[("hardware", false)], Refused::Fails);
    assert!(backends.any(), "a D3D12 adapter or the Vulkan host is required for this test");
    let ran = backends.each(&Dispatch {
        roots: vec![(0, Root::Constants(vec![0, 0, 0, 0, 0]))],
        views: &[View::Buffer { data: &inputs, stride: Stride::Raw }, View::RawUav(64)],
        samplers: &[],
        groups: [1, 1, 1],
    });
    for (label, out) in ran {
        for (i, case) in cases.iter().enumerate() {
            assert_eq!(out[0][i], case.3, "{label}: q={:#010x} den={:#010x} num={:#010x}", case.0, case.1, case.2);
        }
    }
}

#[test]
fn valu_div_f32_sequence_executes_on_gpu() {
    let words: &[u32] = &[
        0xBE85_0380, // s_mov_b32 s5, 0
        0xF408_0202,
        0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0x0
        0xF408_0302,
        0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
        0x340E_0083, // v_lshlrev_b32 v7, 3, v0
        0xE034_1000,
        0x8002_0107, // buffer_load_dwordx2 v[1:2], v7, s[8:11], 0 offen
        0xD56D_6A03,
        0x0406_0502, // v_div_scale_f32 v3, vcc_lo, v2, v2, v1
        0xD56D_1008,
        0x0406_0501, // v_div_scale_f32 v8, s16, v1, v2, v1
        0x7E08_5503, // v_rcp_f32 v4, v3
        0xD54B_0005,
        0x23CA_0903, // v_fma_f32 v5, -v3, v4, 1.0
        0xD54B_0004,
        0x0412_0905, // v_fma_f32 v4, v5, v4, v4
        0x100A_0908, // v_mul_f32 v5, v8, v4
        0xD54B_0006,
        0x2422_0B03, // v_fma_f32 v6, -v3, v5, v8
        0xD56F_0004,
        0x0416_0906, // v_div_fmas_f32 v4, v6, v4, v5
        0xD55F_0001,
        0x0406_0504, // v_div_fixup_f32 v1, v4, v2, v1
        0x340E_0082, // v_lshlrev_b32 v7, 2, v0
        0xE070_1000,
        0x8003_0107, // buffer_store_dword v1, v7, s[12:15], 0 offen
        0xBF81_0000, // s_endpgm
    ];
    let native = super::NativeProgram {
        stage: super::HwStage::Cs,
        wave64: false,
        vgprs: 9,
        layout: vec![
            crate::RootParam {
                root: crate::RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            crate::RootParam {
                root: crate::RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![
            crate::UsedResource {
                kind: crate::ResourceType::Srv,
                root: crate::RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
            crate::UsedResource {
                kind: crate::ResourceType::Uav,
                root: crate::RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 4,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
        ],
        io: crate::native::StageIo::Cs(crate::native::ComputeIo {
            rsrc2: 5 << 1,
            threads: [7, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let cs = both(|| {
        let p = crate::ir::build(&native.code, native.wave64, native.vgprs).unwrap();
        let res = crate::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let io = crate::io::raise(&p, &native).unwrap();
        let st = crate::structure::structure(&p).unwrap();
        let l = super::lower::lower(&super::lower::Parts {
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
        .unwrap();
        let mut cs = host_shader(l);
        if let Ok(mut v) = super::validator::Validator::load(super::validator::Validator::default_path().as_deref()) {
            v.validate(&mut cs.dxil).unwrap();
        }
        cs
    });
    let inputs: Vec<u32> = [7.0f32, 3.0, -1.0, 1e-40, 1.0, 1e35, 1e-35, 1e-36, 0.0, 0.0, -1.0, 0.0, -1e35, 1e35]
        .into_iter()
        .map(f32::to_bits)
        .collect();
    let backends = Backends::on(&cs, &[("hardware", false)], Refused::Fails);
    let ran = backends.each(&Dispatch {
        roots: vec![(0, Root::Constants(vec![0, 0, 0, 0, 0]))],
        views: &[View::Buffer { data: &inputs, stride: Stride::Raw }, View::RawUav(64)],
        samplers: &[],
        groups: [1, 1, 1],
    });
    for (label, out) in ran {
        let got: Vec<f32> = out[0][..7].iter().copied().map(f32::from_bits).collect();
        assert!((got[0] - (7.0f32 / 3.0)).abs() < 1e-6, "{label}: got {:?}", got);
        assert_eq!(out[0][1], (-1.0f32 / 1e-40).to_bits(), "{label}");
        assert!(
            (got[2] - 1e-35).abs() <= 1e-40,
            "{label}: lane 2 got {:?} ({:#x})",
            got[2],
            out[0][2]
        );
        assert!(
            (got[3] - 10.0).abs() < 1e-5,
            "{label}: lane 3 got {:?} ({:#x})",
            got[3],
            out[0][3]
        );
        assert_eq!(out[0][4], 0xFFC0_0000, "{label}");
        assert_eq!(out[0][5], (-1.0f32 / 0.0).to_bits(), "{label}");
        assert!(
            (got[6] - (-1.0)).abs() < 1e-6,
            "{label}: lane 6 got {:?} ({:#x})",
            got[6],
            out[0][6]
        );
    }
}
