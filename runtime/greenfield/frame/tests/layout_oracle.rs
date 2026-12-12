//! The console's texture layout library as the oracle of our detiling (`frame::texture`).
//!
//! `XUMA_LAYOUT_ORACLE` names the console's layout library (a Windows x64 DLL exporting
//! `XGCreateTextureComputer`). For each shape below, the library's texture computer gives the
//! resource size and copies every subresource out of the same random tiled bytes into linear rows;
//! ours must give the same size and the same bytes (`TextureInfo::detile`, and the GPU's runs,
//! `TextureInfo::detile_runs`). Ignored by default: run with the variable set and `--ignored`.
#![cfg(windows)]

use frame::d3d::ResourceDesc;
use frame::texture::{Source, TexKey, TextureInfo};

/// The library's resource description (the D3D12 one, C layout).
#[repr(C)]
#[derive(Clone, Copy)]
struct Desc {
    dimension: u32,
    alignment: u64,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mips: u16,
    format: u32,
    samples: u32,
    quality: u32,
    layout: u32,
    flags: u32,
}
const _: () = assert!(std::mem::size_of::<Desc>() == 56);

type Create = unsafe extern "system" fn(*const Desc, *mut *mut *const usize) -> i32;
type SizeBytes = unsafe extern "system" fn(*mut *const usize) -> u64;
type CopyFrom = unsafe extern "system" fn(*mut *const usize, *mut u8, u32, u32, u32, *const u8, u32, u32) -> i32;
type Release = unsafe extern "system" fn(*mut *const usize) -> u32;

struct Oracle {
    create: Create,
}

impl Oracle {
    fn load() -> Option<Oracle> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        let path = std::env::var("XUMA_LAYOUT_ORACLE").ok()?;
        let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
        // SAFETY: loading a library the tester named; its export is called with its own signature.
        unsafe {
            let m = LoadLibraryW(wide.as_ptr());
            assert!(!m.is_null(), "the layout library at {path} does not load");
            let f = GetProcAddress(m, c"XGCreateTextureComputer".as_ptr().cast()).expect("XGCreateTextureComputer");
            Some(Oracle { create: std::mem::transmute::<_, Create>(f) })
        }
    }

    /// The library's size and its linear copy of every subresource (D3D12 order: mip + slice *
    /// mips), with `info`'s row pitch, from `tiled`.
    fn copy_out(&self, d: &ResourceDesc, info: &TextureInfo, tiled: &[u8]) -> (u64, Vec<u8>) {
        let desc = Desc { dimension: d.dimension, alignment: d.alignment, width: d.width, height: d.height, depth_or_array: d.depth_or_array, mips: d.mips, format: d.format, samples: d.samples, quality: d.quality, layout: d.layout, flags: d.flags };
        let mut c: *mut *const usize = std::ptr::null_mut();
        // SAFETY: the library's documented entry points; its computer's methods by vtable slot.
        unsafe {
            assert_eq!((self.create)(&desc, &mut c), 0, "the library refuses the description");
            let vt = *c;
            let size = std::mem::transmute::<usize, SizeBytes>(*vt.add(3))(c);
            let mut out = vec![0u8; info.contents_bytes as usize];
            let mut padded = tiled.to_vec();
            padded.resize(size.max(tiled.len() as u64) as usize, 0);
            for s in &info.subresources {
                let sub = s.mip + s.layer * info.mips;
                let row = s.row_bytes;
                let slice = s.row_bytes * s.rows;
                let hr = std::mem::transmute::<usize, CopyFrom>(*vt.add(9))(c, out.as_mut_ptr().add(s.offset as usize), 0, sub, 0, padded.as_ptr(), row, slice);
                assert_eq!(hr, 0, "copy out of subresource {sub}");
            }
            std::mem::transmute::<usize, Release>(*vt.add(1))(c);
            (size, out)
        }
    }
}

fn desc(dimension: u32, width: u64, height: u32, depth: u16, mips: u16, format: u32, layout: u32) -> ResourceDesc {
    ResourceDesc { dimension, alignment: 0, width, height, depth_or_array: depth, mips, format, samples: 1, quality: 0, layout, flags: 0 }
}

/// Every swizzle mode the title's textures use (21 `4KB_S_X`, 27 `64KB_R_X`, 5 `4KB_S`, 9
/// `64KB_S`, linear), with mip chains, arrays, block-compressed and 1-, 4-, 8- and 16-byte
/// elements, odd sizes: same size and same bytes as the console's library.
#[test]
#[ignore = "needs XUMA_LAYOUT_ORACLE (the console's layout library)"]
fn our_detiling_matches_the_consoles_layout_library() {
    let Some(oracle) = Oracle::load() else { panic!("set XUMA_LAYOUT_ORACLE") };
    let cases = [
        desc(3, 256, 256, 1, 1, 28, 0x100 | 21),
        desc(3, 300, 200, 1, 0, 28, 0x100 | 21),
        desc(3, 128, 128, 1, 0, 61, 0x100 | 21),
        desc(3, 1920, 1080, 1, 1, 10, 0x100 | 21),
        desc(3, 513, 357, 1, 1, 28, 0x100 | 27),
        desc(3, 3840, 2160, 1, 1, 61, 0x100 | 27),
        desc(3, 1024, 1024, 1, 0, 28, 0x100 | 27),
        desc(3, 256, 256, 6, 1, 2, 0x100 | 27),
        desc(3, 512, 256, 1, 0, 71, 0x100 | 5),
        desc(3, 2048, 2048, 1, 0, 98, 0x100 | 5),
        desc(3, 256, 256, 3, 5, 28, 0x100 | 5),
        desc(3, 1024, 64, 1, 4, 10, 0x100 | 9),
        desc(3, 512, 512, 1, 0, 71, 0x100 | 9),
        desc(3, 300, 200, 1, 1, 28, 1),
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut failures = vec![];
    for d in cases {
        let info = TextureInfo::build(TexKey::Object(1), d, Some(0x10000), None, 0).expect("our layout");
        let Source::TitleMemory { tiled_bytes, .. } = info.source else { panic!("{:?}", info.source) };
        let tiled: Vec<u8> = (0..tiled_bytes)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed as u8
            })
            .collect();
        let ours = info.detile(&tiled).expect("our detile");
        let mut runs = vec![0u8; ours.len()];
        for [t, l, n] in info.detile_runs().expect("our runs") {
            runs[l as usize..][..n as usize].copy_from_slice(&tiled[t as usize..][..n as usize]);
        }
        let (size, theirs) = oracle.copy_out(&d, &info, &tiled);
        let wrong = ours.iter().zip(&theirs).filter(|(a, b)| a != b).count();
        let wrong_runs = runs.iter().zip(&theirs).filter(|(a, b)| a != b).count();
        let line = format!("{}x{}x{} mips {} fmt {} layout {:#x}: size ours {tiled_bytes} theirs {size}, bytes differing {wrong} (runs {wrong_runs}) of {}", d.width, d.height, d.depth_or_array, info.mips, d.format, d.layout, ours.len());
        println!("{line}");
        if size != tiled_bytes || wrong != 0 || wrong_runs != 0 {
            failures.push(line);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

type Suggest = unsafe extern "system" fn(*const Desc, u32, *mut u32) -> i32;

/// A texture whose description names no swizzle mode takes the mode the console's library
/// suggests (performance, the default): plain and block-compressed textures, render targets, depth,
/// unordered access, of the sizes the title makes. (The modes the title names itself are checked
/// above; this is the rule `frame::texture` applies when it names none.)
#[test]
#[ignore = "needs XUMA_LAYOUT_ORACLE (the console's layout library)"]
fn an_unnamed_layout_takes_the_mode_the_consoles_library_suggests() {
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    let path = std::env::var("XUMA_LAYOUT_ORACLE").expect("set XUMA_LAYOUT_ORACLE");
    let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
    // SAFETY: the library's documented export, called with its own signature.
    let suggest = unsafe {
        let m = LoadLibraryW(wide.as_ptr());
        assert!(!m.is_null());
        std::mem::transmute::<_, Suggest>(GetProcAddress(m, c"XGSuggestSwizzleMode".as_ptr().cast()).expect("XGSuggestSwizzleMode"))
    };
    let mut failures = vec![];
    for (w, h, f, fl) in [
        (256u64, 256u32, 28u32, 0u32), (2048, 2048, 71, 0), (1024, 1024, 98, 0), (4, 4, 71, 0),
        (512, 512, 28, 1), (1, 1, 61, 1), (64, 64, 28, 5), (1024, 1024, 40, 2),
        (256, 256, 61, 4), (512, 512, 61, 4), (128, 128, 49, 4), (256, 256, 49, 4),
        (100, 60, 10, 4), (128, 128, 10, 4), (64, 64, 2, 4), (128, 128, 2, 4), (1920, 1080, 28, 4),
        (2560, 1440, 19, 2), (3840, 2160, 28, 1),
    ] {
        let d = ResourceDesc { dimension: 3, alignment: 0, width: w, height: h, depth_or_array: 1, mips: 1, format: f, samples: 1, quality: 0, layout: 0, flags: fl };
        let desc = Desc { dimension: 3, alignment: 0, width: w, height: h, depth_or_array: 1, mips: 1, format: f, samples: 1, quality: 0, layout: 0, flags: fl };
        let mut theirs = 0u32;
        // SAFETY: a description and room for the answer.
        let hr = unsafe { suggest(&desc, 0, &mut theirs) };
        let ours = TextureInfo::build(TexKey::Object(1), d, Some(0x10000), None, 0).and_then(|i| i.swizzle);
        let line = format!("{w}x{h} fmt {f} flags {fl}: ours {ours:?} theirs {:#x} (hr {hr:#x})", theirs);
        println!("{line}");
        if hr != 0 || ours != Some(theirs & 0x1f) {
            failures.push(line);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
