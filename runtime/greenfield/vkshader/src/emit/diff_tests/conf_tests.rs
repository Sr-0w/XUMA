//! The shader conformance suite's runner (docs/xuma/shader-conformance.md).
//!
//! A case is HLSL of ours whose meaning is known. It is compiled twice from the same text: by the
//! console's compiler (the container the translator reads, console ISA inside) and by the PC
//! compiler. The console container is translated and run on the chain XUMA runs (the Vulkan test
//! host, `vkhost_tests`) and on the D3D12 host; the PC program runs on D3D12 (the hardware adapter
//! and, where the case does not depend on the wave's shape, WARP). Every word every thread wrote
//! is compared under the case's tolerance ([`Tol`]).
//!
//! The suite itself needs no console tools: console containers are fixtures read from
//! `XUMA_CONF_FIXTURES` (a folder outside the repository), named by a hash of the exact source and
//! flags, so a stale fixture is never used. With `BOXON_CONSOLE_DXC` (and a PC `dxc.exe`,
//! `BOXON_PC_DXC` or the newest Windows SDK's) a missing fixture is compiled and stored there:
//! that run is the regeneration. A case without fixture nor compiler is reported "no fixture".
//!
//! The cases are text files, `vkshader/conformance/<family>.conf` ([`parse`]), read when the test
//! runs: a new case needs no rebuild.
//!
//! Switches: `XUMA_CONF_ONLY` (substring of `family/name`), `XUMA_CONF_LOCK` (a file: while it
//! exists no case starts), `XUMA_CONF_REPORT` (a TSV the run
//! appends one line per case and backend to), `XUMA_CONF_KEEP` (a folder: each case's source,
//! containers and translated DXIL), `XUMA_CONF_GPU=0` (the translation runs on WARP only), `XUMA_CONF_CONSOLE_FLAGS` (flags for the console compiler alone, `;` between them), `XUMA_SHADER_HOSTS` (as the other GPU tests).

use std::collections::BTreeSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::emit::host::{Dispatch, Host, Root, Stride, View};
use crate::emit::vkhost_tests::{Vulkan, both, d3d12_on};
use crate::emit::{HostShader, RootType, translate};

/// How two words (ours, the reference's) are compared.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Tol {
    /// The same bits.
    Bits,
    /// The same bits, or two NaNs (their payloads are nobody's contract), or two floats at most
    /// this many representable values apart. `Ulp(0)` keeps the sign of a zero.
    Ulp(u32),
    /// As `Ulp(0)`, or two zeros of any sign, or two normal floats within this relative difference.
    Rel(f32),
    /// As `Ulp(0)`, or two finite floats within this absolute difference.
    Abs(f32),
    /// As `Ulp(0)`, or two finite floats within this many steps of a 16-bit float of their size
    /// (2^-10 of the power of two below them; 2^-24 under 2^-14, the denormal halves' step).
    HalfSteps(u32),
    /// Not compared (a word the case leaves to the implementation).
    Free,
}

fn is_nan(a: u32) -> bool {
    a & 0x7FFF_FFFF > 0x7F80_0000
}

/// A float's place on the line of representable values (±0 at 0).
fn rank(a: u32) -> i64 {
    let m = i64::from(a & 0x7FFF_FFFF);
    if a >> 31 == 1 { -m } else { m }
}

pub(super) fn same(tol: Tol, a: u32, b: u32) -> bool {
    match tol {
        Tol::Bits => a == b,
        Tol::Free => true,
        Tol::Ulp(n) => a == b || is_nan(a) && is_nan(b) || n > 0 && !is_nan(a) && !is_nan(b) && (rank(a) - rank(b)).unsigned_abs() <= u64::from(n),
        Tol::Abs(eps) => same(Tol::Ulp(0), a, b) || {
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            x.is_finite() && y.is_finite() && (x - y).abs() <= eps
        },
        Tol::HalfSteps(n) => same(Tol::Ulp(0), a, b) || {
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            let size = x.abs().max(y.abs());
            let exponent = ((size.to_bits() >> 23) as i32 - 127).max(-14);
            x.is_finite() && y.is_finite() && (x - y).abs() <= n as f32 * 2f32.powi(exponent - 10)
        },
        Tol::Rel(eps) => {
            let (x, y) = (f32::from_bits(a), f32::from_bits(b));
            same(Tol::Ulp(0), a, b) || x == 0.0 && y == 0.0 || x.is_normal() && y.is_normal() && (x - y).abs() <= eps * x.abs().max(y.abs())
        }
    }
}

/// One conformance case.
pub(super) struct Case {
    pub name: String,
    /// The compute program: declarations and the entry `cs` (the prelude's `CS` macro gives the
    /// usual signature).
    pub src: String,
    /// What each dword a thread writes with `OUT(slot, v)` is, and how it is compared.
    pub slots: Vec<(String, Tol)>,
    /// How every other word is compared (the other UAVs, slots past `slots`).
    pub rest: Tol,
    /// The input sets it runs on ([`inputs`]).
    pub variants: Vec<u32>,
    /// Extra compiler flags, both compilers.
    pub flags: Vec<String>,
    /// The result depends on which threads share a wave: the PC program is not run on WARP.
    pub wave: bool,
    /// The root signature has four more root constants (`kx`), 20 user-data dwords: the console
    /// keeps the constants and the tables in registers and spills the two root views.
    pub spill: bool,
    /// The case is translated, not run (the test hosts have no acceleration structures): a ray
    /// query whose traversal loop the console compiler wrote out. With the count of loops that
    /// must be found and lifted to a host ray query, every one of them.
    pub lifts: Option<u16>,
}

impl Case {
    pub(super) fn new(name: impl Into<String>, src: impl Into<String>) -> Self {
        Case { name: name.into(), src: src.into(), slots: Vec::new(), rest: Tol::Bits, variants: vec![0, 1, 2], flags: Vec::new(), wave: false, spill: false, lifts: None }
    }
}

/// The root signature every case has (console and PC compile).
const RS: &str = "RootConstants(num32BitConstants=CONSTANTS, b0), \
    DescriptorTable(SRV(t0, numDescriptors=11)), DescriptorTable(Sampler(s0, numDescriptors=3)), \
    DescriptorTable(UAV(u0, numDescriptors=5)), CBV(b1), SRV(t15), \
    StaticSampler(s3, filter=FILTER_MIN_MAG_LINEAR_MIP_POINT, addressU=TEXTURE_ADDRESS_MIRROR, \
        addressV=TEXTURE_ADDRESS_BORDER, borderColor=STATIC_BORDER_COLOR_OPAQUE_WHITE), \
    StaticSampler(s4, filter=FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT, comparisonFunc=COMPARISON_LESS_EQUAL, \
        addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP)";

/// Heap index of the view table's first view (`t0`); index 0 is a decoy.
const SRV_AT: usize = 1;
/// Heap index of the UAV table's first view (`u0`).
const UAV_AT: usize = 12;

/// Threads of one dispatch: 2x2 groups of the usual 8x8 threads.
pub(super) const THREADS: usize = 256;
/// Dwords a thread may write with `OUT`.
pub(super) const SLOTS: usize = 16;

/// What every case sees. Thread `N` (0..255, `CS`: 8x8 threads, 2x2 groups) reads its four input
/// dwords `FA`, `FB` (floats), `IA`, `IB` (integers) from `in0` and writes `OUT(slot, dword)`.
const PRELUDE: &str = r#"
#if defined(CONSOLE) && defined(TRAVERSAL)
// (The console's traversal source, for the ray-query cases: before the macros below.)
#include CONSOLE_TRAVERSAL
#endif
cbuffer K : register(b0) { uint2 ku; float2 kf; KX };
// (With `-DOWN_INS`, `-DOWN_TEXS`, `-DOWN_SMPS`, `-DOWN_OUTS` a pair of views is one array: `ins`,
// `texs`, `smps`, `outs`, for cases that pick a view at a computed index.)
#ifdef OWN_INS
ByteAddressBuffer ins[2] : register(t0);
#define in0 ins[0]
#define in1 ins[1]
#else
ByteAddressBuffer in0 : register(t0);
ByteAddressBuffer in1 : register(t1);
#endif
#ifdef OWN_TEXS
Texture2D<float4> texs[2] : register(t2);
#define tex texs[0]
#define tex2 texs[1]
#else
Texture2D<float4> tex : register(t2);
Texture2D<float4> tex2 : register(t3);
#endif
Buffer<float4> typed : register(t4);
struct S { float a; uint b; float2 c; };
StructuredBuffer<S> structured : register(t5);
TextureCube<float4> cubet : register(t6);
Buffer<uint4> in_u8x4 : register(t7);
Buffer<float4> in_unorm8x4 : register(t8);
Buffer<float> in_half : register(t9);
#ifdef OWN_SMPS
SamplerState smps[2] : register(s0);
#define smp_point smps[0]
#define smp_linear smps[1]
#else
SamplerState smp_point : register(s0);
SamplerState smp_linear : register(s1);
#endif
SamplerComparisonState smp_cmp : register(s2);
SamplerState smp_static : register(s3);
SamplerComparisonState smp_static_cmp : register(s4);
#ifdef OWN_OUTS
RWByteAddressBuffer outs[2] : register(u0);
#define out0 outs[0]
#define out1 outs[1]
#else
RWByteAddressBuffer out0 : register(u0);
RWByteAddressBuffer out1 : register(u1);
#endif
RWTexture2D<float4> outt : register(u2);
RWTexture2D<uint> ut : register(u3);
RWBuffer<half4> hb : register(u4);
cbuffer R : register(b1) { float4 table[16]; };
ByteAddressBuffer rootraw : register(t15);
#define N (d.y * 16 + d.x)
#define UA in0.Load(16 * N)
#define UB in0.Load(16 * N + 4)
#define FA asfloat(UA)
#define FB asfloat(UB)
#define IA in0.Load(16 * N + 8)
#define IB in0.Load(16 * N + 12)
#define OUT(slot, v) out0.Store(64 * N + 4 * (slot), v)
#define CS [RootSignature(RS)] [numthreads(8, 8, 1)] \
    void cs(uint3 grp : SV_GroupID, uint3 thr : SV_GroupThreadID, \
            uint3 d : SV_DispatchThreadID, uint i : SV_GroupIndex)
"#;

/// Float inputs with the cases IEEE and the conversions single out.
const F_EDGES: [[u32; 16]; 2] = [
    [
        0x0000_0000, // +0
        0x8000_0000, // -0
        0x3F80_0000, // 1
        0xBF80_0000, // -1
        0x3F00_0000, // 0.5
        0xC020_0000, // -2.5
        0x0000_0001, // the smallest denormal
        0x807F_FFFF, // the largest negative denormal
        0x0080_0000, // the smallest normal
        0x7F7F_FFFF, // the largest finite
        0xFF7F_FFFF, // its negative
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // a quiet NaN
        0x4F32_D05E, // 3e9: above the signed range
        0x40490FDB, // pi
    ],
    [
        0x4F00_0000, // 2^31
        0xCF00_0000, // -2^31
        0x4F80_0000, // 2^32
        0x4EFF_FFFF, // the float below 2^31
        0x4B80_0000, // 2^24
        0x3FC0_0000, // 1.5
        0x4020_0000, // 2.5 (ties to even)
        0xBF00_0000, // -0.5
        0xBFC0_0000, // -1.5
        0x3EFF_FFFF, // the float below 0.5
        0x477F_E000, // 65504: the largest half
        0x477F_F000, // 65520: rounds to an infinite half
        0x3380_0000, // 2^-24: the smallest half denormal
        0x3300_0000, // 2^-25: a tie between 0 and it
        0x3F7F_FFFF, // the float below 1
        0x42C8_0000, // 100
    ],
];

/// Integer inputs: shift counts, sign boundaries, carries.
const I_EDGES: [[u32; 16]; 2] = [
    [0, 1, 2, 3, 31, 32, 33, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF, 0xFFFF_FFFE, 0x0000_FFFF, 0x0001_0000, 0x1234_5678, 0x8000_0001, 0x5555_5555],
    [7, 8, 15, 16, 17, 63, 64, 0x0000_00FF, 0x0000_0100, 0x00FF_FF00, 0xFF00_0000, 0xAAAA_AAAA, 0x0F0F_0F0F, 0x7FFF_FFFE, 0xFFFF_8000, 0x0000_8000],
];

fn xorshift(s: &mut u32) -> u32 {
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    *s
}

/// Input set `variant`: four dwords per thread. 0 and 1: every pair of 16 edge values (the low
/// four bits of the thread pick `FA`/`IA`, the high four `FB`/`IB`). 2 and above: ordinary numbers
/// (floats in ±100, with small integers and fractions among them; any integers).
pub(super) fn inputs(variant: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(THREADS * 4);
    let mut seed = 0x2545_F491u32.wrapping_mul(variant + 1) | 1;
    for n in 0..THREADS {
        if let Some(fe) = F_EDGES.get(variant as usize) {
            let ie = &I_EDGES[variant as usize];
            out.extend([fe[n & 15], fe[n >> 4], ie[n & 15], ie[n >> 4]]);
        } else {
            let f = |seed: &mut u32| {
                let r = xorshift(seed);
                let v = match r & 7 {
                    0 => ((r >> 8) % 201) as f32 - 100.0,
                    1 => ((r >> 8) % 1601) as f32 / 16.0 - 50.0,
                    _ => ((r >> 8) as f32 / (1 << 24) as f32) * 200.0 - 100.0,
                };
                v.to_bits()
            };
            let (a, b) = (f(&mut seed), f(&mut seed));
            out.extend([a, b, xorshift(&mut seed), xorshift(&mut seed)]);
        }
    }
    out
}

/// The root constants: `ku` = (the variant, 5), `kf` = (0.75, -1.5), and for a `spill` case `kx` =
/// (11, 22, 33, 44). (Four dwords without `kx`: with the three
/// tables and the two root views the root signature fills the console's 16 user-data registers
/// exactly; the `spill` family has the larger ones.)
fn constants(variant: u32) -> [u32; 8] {
    [variant, 5, 0.75f32.to_bits(), (-1.5f32).to_bits(), 11, 22, 33, 44]
}

pub(super) struct Tools {
    pub console: Option<PathBuf>,
    pub pc: Option<PathBuf>,
    pub fixtures: Option<PathBuf>,
}

pub(super) fn tools() -> Tools {
    let exists = |p: PathBuf| p.exists().then_some(p);
    Tools {
        console: crate::env_var_os("BOXON_CONSOLE_DXC").map(PathBuf::from).and_then(exists),
        pc: crate::env_var_os("BOXON_PC_DXC").map(PathBuf::from).or_else(|| Some(crate::emit::validator::Validator::default_path()?.with_file_name("dxc.exe"))).and_then(exists),
        fixtures: std::env::var_os("XUMA_CONF_FIXTURES").map(PathBuf::from),
    }
}

/// The text both compilers read.
fn source(case: &Case) -> String {
    let (constants, kx) = if case.spill { ("8", "uint4 kx;") } else { ("4", "") };
    format!("#define KX {kx}\n#define RS \"{}\"\n{PRELUDE}\n{}\n", RS.replace("CONSTANTS", constants), case.src)
}

/// The flags both compilers get.
fn flags(case: &Case) -> Vec<&str> {
    let mut f = vec!["-T", "cs_6_5", "-E", "cs"];
    if case.src.contains("half") || case.src.contains("int16_t") || case.src.contains("min16") {
        f.push("-enable-16bit-types");
    }
    f.extend(case.flags.iter().map(String::as_str));
    f
}

fn stem(family: &str, case: &Case) -> String {
    format!("{family}-{}", case.name).chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' }).collect()
}

/// A case's container from `side`'s compiler (`console` or `pc`): the fixture, else compiled now
/// (and stored as the fixture). `Err`: neither, or the compiler's message.
pub(super) fn container(t: &Tools, family: &str, case: &Case, side: &str) -> Result<Vec<u8>, String> {
    let (text, mut flags) = (source(case), flags(case));
    let mut h = blake3::Hasher::new();
    h.update(text.as_bytes());
    h.update(flags.join(" ").as_bytes());
    // Flags for the console compiler alone, from outside the repository (`XUMA_CONF_CONSOLE_FLAGS`,
    // separated by `;`; not in the fixture's name): where the console's own headers are, and
    // the names a case's macros stand for.
    let extra: Vec<String> = std::env::var("XUMA_CONF_CONSOLE_FLAGS").map(|v| v.split(';').filter(|f| !f.is_empty()).map(str::to_owned).collect()).unwrap_or_default();
    if side == "console" {
        flags.extend(extra.iter().map(String::as_str));
    }
    // (The compilers' own versions are not in the key: fixtures are regenerated by emptying the
    // folder when the console compiler changes.)
    let key = &h.finalize().to_hex()[..16];
    let name = format!("{}.{key}.{side}.cso", stem(family, case));
    let fixture = t.fixtures.as_ref().map(|d| d.join(&name));
    if let Some(bytes) = fixture.as_ref().and_then(|p| std::fs::read(p).ok()) {
        return Ok(bytes);
    }
    let dxc = if side == "console" { &t.console } else { &t.pc };
    let Some(dxc) = dxc else {
        return Err(format!("no fixture {name} and no {side} compiler"));
    };
    let dir = std::env::temp_dir().join(format!("xuma-conf-{}-{:?}", std::process::id(), std::thread::current().id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (input, output) = (dir.join("t.hlsl"), dir.join("t.cso"));
    std::fs::write(&input, &text).map_err(|e| e.to_string())?;
    // (A compiler that does not finish in a minute is stopped: seen on a loop it unrolls.)
    let errors = dir.join("errors.txt");
    let mut child = std::process::Command::new(dxc)
        .args(&flags)
        .arg("-Fo")
        .arg(&output)
        .arg(&input)
        .args((side == "console").then_some("-DCONSOLE"))
        .stdout(std::process::Stdio::null())
        .stderr(std::fs::File::create(&errors).map_err(|e| e.to_string())?)
        .spawn()
        .map_err(|e| e.to_string())?;
    let start = std::time::Instant::now();
    let status = loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(status) => break status,
            None if start.elapsed().as_secs() >= 60 => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("{side} compiler: not finished after a minute"));
            }
            None => std::thread::sleep(std::time::Duration::from_millis(20)),
        }
    };
    if !status.success() {
        return Err(format!("{side} compiler: {}", std::fs::read_to_string(&errors).unwrap_or_default().trim()));
    }
    let bytes = std::fs::read(&output).map_err(|e| e.to_string())?;
    let _ = std::fs::remove_dir_all(&dir);
    if let Some(p) = fixture {
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        // Earlier fixtures of the same case (another source) go: one file per case and side.
        if let Some(d) = p.parent().and_then(|d| std::fs::read_dir(d).ok()) {
            let prefix = format!("{}.", stem(family, case));
            for e in d.flatten() {
                let n = e.file_name().to_string_lossy().into_owned();
                if n.starts_with(&prefix) && n.ends_with(&format!(".{side}.cso")) {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }
        std::fs::write(&p, &bytes).map_err(|e| e.to_string())?;
    }
    Ok(bytes)
}

/// The console instructions of a container (names, sorted, once each) and their count.
pub(super) fn opcodes(container: &[u8]) -> (BTreeSet<&'static str>, usize) {
    let mut names = BTreeSet::new();
    let mut count = 0;
    let progs = crate::Container::parse(container).ok().and_then(|c| c.part(crate::FourCC::DXIL).map(|p| crate::native_programs(p.data)));
    if let Some(Ok(progs)) = progs {
        for p in progs {
            if let Ok(insts) = crate::gfx10::decode(&p.code) {
                count += insts.len();
                names.extend(insts.iter().filter_map(|i| i.name()));
            }
        }
    }
    (names, count)
}

/// The console's user-data words of a translated program.
fn user_data(s: &HostShader, k: &[u32; 8]) -> Result<Vec<u32>, String> {
    let mut data = vec![0; (s.user_data_dwords() as usize).max(1)];
    for u in &s.user_data {
        data[u.index as usize] = match (u.root, u.slot) {
            (RootType::Constants, 0) => k[u.dword as usize],
            // The tables' first heap indices (the sampler table's is 1), in the console's units (32 bytes a view, 16 a sampler).
            (RootType::Table, 1) => SRV_AT as u32 * 32,
            (RootType::Table, 2) => 16,
            (RootType::Table, 3) => UAV_AT as u32 * 32,
            other => return Err(format!("unexpected user data {other:?}")),
        };
    }
    Ok(data)
}

/// The data a dispatch's views are made of (kept while the dispatch runs).
struct Data {
    input: Vec<u32>,
    second: Vec<u32>,
    texels: Vec<[f32; 4]>,
    texels2: Vec<[f32; 4]>,
    cube: Vec<[f32; 4]>,
    typed: Vec<u32>,
    structured: Vec<u32>,
    root_cbv: Vec<u32>,
    root_srv: Vec<u32>,
}

impl Data {
    fn new(variant: u32) -> Data {
        Data {
            input: inputs(variant),
            second: (0..256u32).map(|i| i.wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995).collect(),
            texels: (0..64).map(|i| [i as f32 / 64.0, (i % 8) as f32 * 0.3 - 1.0, ((i * 7) % 13) as f32, 1.0 / (1.0 + i as f32)]).collect(),
            texels2: (0..64).map(|i| [((i * 5) % 17) as f32 - 8.0, (i / 8) as f32 * 0.125, 0.5, i as f32]).collect(),
            cube: (0..96).map(|i| [(i / 16) as f32, (i % 4) as f32 * 0.25, (i / 4 % 4) as f32 * 0.25, 1.0]).collect(),
            typed: (0..256).map(|i| (i as f32 * 0.25 - 3.0).to_bits()).collect(),
            structured: (0..256u32).map(|i| if i % 4 == 1 { i.wrapping_mul(0x0101_0101) } else { (i as f32 * 0.5).to_bits() }).collect(),
            root_cbv: (0..64).map(|i| (i as f32 * -0.125 + 1.0).to_bits()).collect(),
            root_srv: (0..64u32).map(|i| i * 0x0001_0003 + 7).collect(),
        }
    }

    /// Heap index 0 a decoy; from [`SRV_AT`] the view table (`t0`..`t10`); from [`UAV_AT`] the UAV
    /// table (`u0`..`u4`).
    fn views(&self) -> Vec<View<'_>> {
        let v = vec![
            View::Texture(1, 1, &[[9.0; 4]]),
            View::Buffer { data: &self.input, stride: Stride::Raw },
            View::Buffer { data: &self.second, stride: Stride::Raw },
            View::Texture(8, 8, &self.texels),
            View::Texture(8, 8, &self.texels2),
            View::Buffer { data: &self.typed, stride: Stride::Typed },
            View::Buffer { data: &self.structured, stride: Stride::Structured(16) },
            View::Cube(4, 1, &self.cube),
            View::Buffer { data: &self.input, stride: Stride::Format(DXGI_FORMAT_R8G8B8A8_UINT, 4) },
            View::Buffer { data: &self.input, stride: Stride::Format(DXGI_FORMAT_R8G8B8A8_UNORM, 4) },
            View::Buffer { data: &self.input, stride: Stride::Format(DXGI_FORMAT_R16_FLOAT, 2) },
            // `t10`: where a ray-query case has its acceleration structure (those are not run).
            View::Buffer { data: &self.second, stride: Stride::Raw },
            View::RawUav((THREADS * SLOTS) as u32),
            View::RawUav(1024),
            View::TextureUav(16, 16),
            View::UintTextureUav(16, 16),
            View::HalfUav(256),
        ];
        assert!(matches!(v[UAV_AT], View::RawUav(_)) && v.len() == UAV_AT + 5);
        v
    }
}

fn samplers() -> [D3D12_SAMPLER_DESC; 4] {
    let s = |filter, address, cmp| D3D12_SAMPLER_DESC {
        Filter: filter,
        AddressU: address,
        AddressV: address,
        AddressW: address,
        MaxAnisotropy: 1,
        ComparisonFunc: cmp,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    let point = s(D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_COMPARISON_FUNC(0));
    [
        point,
        point,
        s(D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_WRAP, D3D12_COMPARISON_FUNC(0)),
        s(D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT, D3D12_TEXTURE_ADDRESS_MODE_CLAMP, D3D12_COMPARISON_FUNC_LESS_EQUAL),
    ]
}

/// The stride table (`t255`) the D3D12 host's lowering reads for these views: bytes per element
/// by heap index (the Vulkan test host keeps its own).
fn stride_table(views: &[View]) -> Vec<u32> {
    let mut table = vec![0u32; crate::emit::SLOT_STRIDES_BYTES as usize / 4];
    for (i, v) in views.iter().enumerate() {
        table[i] = match *v {
            View::RawUav(_) | View::Buffer { stride: Stride::Raw, .. } => 1,
            View::Buffer { stride: Stride::Typed, .. } => 16,
            View::Buffer { stride: Stride::Structured(s), .. } => s,
            View::Buffer { stride: Stride::Format(f, b), .. } => b | if f == DXGI_FORMAT_R8G8B8A8_UINT { crate::emit::shader::VIEW_INTEGER } else { 0 },
            View::HalfUav(_) => 8,
            _ => 0,
        };
    }
    table
}

/// The root arguments of a translated program: its user data, then its root views in root
/// parameter order (the CBV `b1` is the title's parameter 4, the SRV `t15` its 5, the stride
/// table the translator's own 255).
fn our_roots(s: &HostShader, k: &[u32; 8], data: &Data, views: &[View], strides: bool) -> Result<Vec<(u32, Root)>, String> {
    let mut roots = vec![(0, Root::Constants(user_data(s, k)?))];
    let mut root_views: Vec<(u8, bool)> = s.root_cbvs.iter().map(|&r| (r, false)).chain(s.root_srvs.iter().map(|&r| (r, true))).collect();
    root_views.sort_unstable();
    for (n, (slot, srv)) in root_views.into_iter().enumerate() {
        let d = match (slot, srv) {
            (4, false) => data.root_cbv.clone(),
            (5, true) => data.root_srv.clone(),
            (crate::emit::SLOT_STRIDES, true) if strides => stride_table(views),
            // (The Vulkan test host fills the table itself; a root view still takes its place.)
            (crate::emit::SLOT_STRIDES, true) => continue,
            other => return Err(format!("unexpected root view {other:?}")),
        };
        roots.push((1 + n as u32, Root::View { srv, data: d }));
    }
    Ok(roots)
}

/// How one backend's result of a case stands against the references.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Verdict {
    /// Every word within the tolerance of the hardware reference.
    Equal,
    /// Every word within the tolerance of the hardware reference or of WARP's; this many are
    /// WARP's alone (the two PC implementations differ there).
    EqualEither(usize),
    /// Words outside the tolerance: how many, and the first (`variant`, UAV, word, ours, reference).
    Mismatch(usize, String),
    /// The translator refused the program, or the backend its pipeline or dispatch.
    Refused(String),
    /// The backend is not on this machine (or switched off).
    NotRun,
}

/// One case's results.
pub(super) struct Outcome {
    pub name: String,
    /// Console instructions (distinct names) and their count.
    pub ops: BTreeSet<&'static str>,
    pub insts: usize,
    /// Words compared per backend run.
    pub words: usize,
    /// Ours (the D3D12 lowering) on WARP, where WARP takes the program.
    pub warp: Verdict,
    pub d3d12: Verdict,
    pub vulkan: Verdict,
    /// Words where the two PC references differ from each other under the case's tolerance.
    pub refs_differ: usize,
    /// Set when the case could not be set up at all (no fixture, a compiler's refusal).
    pub setup: Option<String>,
    /// What a translated-only case found.
    pub note: String,
}

fn tol_of(case: &Case, uav: usize, word: usize) -> Tol {
    if uav == 0 { case.slots.get(word % SLOTS).map_or(case.rest, |s| s.1) } else { case.rest }
}

fn describe(case: &Case, variant: u32, uav: usize, word: usize, ours: u32, theirs: u32, input: &[u32]) -> String {
    let fl = |v: u32| format!("{v:#010x} ({:e})", f32::from_bits(v));
    if uav == 0 {
        let (n, slot) = (word / SLOTS, word % SLOTS);
        let label = case.slots.get(slot).map_or("?", |s| s.0.as_str());
        let i = &input[4 * n..4 * n + 4];
        format!("variant {variant} thread {n} slot {slot} `{label}`: ours {} reference {}; FA {} FB {} IA {:#x} IB {:#x}", fl(ours), fl(theirs), fl(i[0]), fl(i[1]), i[2], i[3])
    } else {
        format!("variant {variant} uav {uav} word {word}: ours {} reference {}", fl(ours), fl(theirs))
    }
}

/// Words of `ours` outside the case's tolerance of `theirs` (and, with `other`, of that second
/// reference's too): how many, the first, and how many per slot (by label; the UAV for the words
/// no slot names).
fn differences(case: &Case, variant: u32, ours: &[Vec<u32>], theirs: &[Vec<u32>], other: Option<&[Vec<u32>]>, input: &[u32]) -> (usize, Option<String>, std::collections::BTreeMap<String, usize>) {
    let (mut count, mut first, mut by) = (0, None, std::collections::BTreeMap::new());
    for (uav, (o, t)) in ours.iter().zip(theirs).enumerate() {
        for (word, (&a, &b)) in o.iter().zip(t).enumerate() {
            let tol = tol_of(case, uav, word);
            let second = other.and_then(|x| x.get(uav)?.get(word).copied());
            if !same(tol, a, b) && second.is_none_or(|c| !same(tol, a, c)) {
                count += 1;
                first.get_or_insert_with(|| describe(case, variant, uav, word, a, b, input));
                let label = if uav == 0 { case.slots.get(word % SLOTS).map_or_else(|| format!("slot {}", word % SLOTS), |s| s.0.clone()) } else { format!("uav {uav}") };
                *by.entry(label).or_default() += 1;
            }
        }
    }
    (count, first, by)
}

struct Runner {
    tools: Tools,
    hardware: Option<Host>,
    warp: Option<Host>,
}

impl Runner {
    fn new() -> Runner {
        let host = |warp| if d3d12_on() { Host::new(warp).map_err(|e| eprintln!("no SM 6.6 {} device ({e})", if warp { "WARP" } else { "hardware" })).ok() } else { None };
        Runner { tools: tools(), hardware: host(false), warp: host(true) }
    }

    fn run(&self, family: &str, case: &Case) -> Outcome {
        let mut out = Outcome { name: format!("{family}/{}", case.name), ops: BTreeSet::new(), insts: 0, words: 0, warp: Verdict::NotRun, d3d12: Verdict::NotRun, vulkan: Verdict::NotRun, refs_differ: 0, setup: None, note: String::new() };
        let console = match container(&self.tools, family, case, "console") {
            Ok(c) => c,
            Err(e) => {
                out.setup = Some(e);
                return out;
            }
        };
        (out.ops, out.insts) = opcodes(&console);
        if let Some(want) = case.lifts {
            // Translated with vkback's conventions, hardware ray tracing on (the default).
            let r = std::panic::catch_unwind(|| crate::emit::lower::with_vkback_host(|| translate(&console)));
            out.vulkan = match r {
                Ok(Ok(t)) => {
                    let q = &t.ray_queries;
                    let (found, lifted) = (q.found[0] + q.found[1], q.lifted[0] + q.lifted[1]);
                    out.note = format!("{found} loops, {lifted} lifted ({} proven, {} heuristic){}", lifted.saturating_sub(q.heuristic), q.heuristic, q.why.as_ref().map(|w| format!("; not lifted: {w}")).unwrap_or_default());
                    if found == want && lifted == want { Verdict::Equal } else { Verdict::Refused(format!("{want} loops to lift: {}", out.note)) }
                }
                Ok(Err(e)) => Verdict::Refused(e.to_string()),
                Err(_) => Verdict::Refused("the translator panicked".into()),
            };
            return out;
        }
        let pc = match container(&self.tools, family, case, "pc") {
            Ok(c) => c,
            Err(e) => {
                out.setup = Some(e);
                return out;
            }
        };
        if let Some(dir) = std::env::var_os("XUMA_CONF_KEEP").map(PathBuf::from) {
            let _ = std::fs::create_dir_all(&dir);
            let s = stem(family, case);
            let _ = std::fs::write(dir.join(format!("{s}.hlsl")), source(case));
            let _ = std::fs::write(dir.join(format!("{s}.console.cso")), &console);
            let _ = std::fs::write(dir.join(format!("{s}.pc.cso")), &pc);
            if let Ok(t) = translate(&console) {
                let _ = std::fs::write(dir.join(format!("{s}.ours.dxil")), &t.dxil);
            }
        }
        let Some(hw) = &self.hardware else {
            out.setup = Some("no hardware D3D12 device for the PC reference".into());
            return out;
        };
        // The PC program on the hardware adapter and on WARP.
        let reference = |host: &Host, variant: u32| -> Result<Vec<Vec<u32>>, String> {
            // SAFETY: the PC container carries its root signature.
            let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &pc) }.map_err(|e| e.to_string())?;
            let pso = host.compute_pipeline_with(&root, &pc)?;
            let data = Data::new(variant);
            let views = data.views();
            let table = |sampler, index| Root::Table { sampler, index };
            let roots = vec![
                (0, Root::Constants(constants(variant)[..if case.spill { 8 } else { 4 }].to_vec())),
                (1, table(false, SRV_AT)),
                (2, table(true, 1)),
                (3, table(false, UAV_AT)),
                (4, Root::View { srv: false, data: data.root_cbv.clone() }),
                (5, Root::View { srv: true, data: data.root_srv.clone() }),
            ];
            host.dispatch(&root, &pso, &Dispatch { roots, views: &views, samplers: &samplers(), groups: [2, 2, 1] })
        };
        let mut refs = Vec::new();
        for &v in &case.variants {
            let hw_ref = match reference(hw, v) {
                Ok(r) => r,
                Err(e) => {
                    out.setup = Some(format!("the PC reference: {e}"));
                    return out;
                }
            };
            let warp_ref = self.warp.as_ref().filter(|_| !case.wave).and_then(|w| reference(w, v).map_err(|e| eprintln!("{}: WARP reference: {e}", out.name)).ok());
            if let Some(w) = &warp_ref {
                out.refs_differ += differences(case, v, w, &hw_ref, None, &inputs(v)).0;
            }
            out.words += hw_ref.iter().map(Vec::len).sum::<usize>();
            refs.push((v, hw_ref, warp_ref));
        }
        // Ours: one translation per host's conventions.
        let shader = match std::panic::catch_unwind(|| translate(&console)) {
            Ok(Ok(_)) => both(|| translate(&console).expect("translated a moment ago")),
            Ok(Err(e)) => {
                out.d3d12 = Verdict::Refused(e.to_string());
                out.vulkan = Verdict::Refused(e.to_string());
                return out;
            }
            Err(_) => {
                out.d3d12 = Verdict::Refused("the translator panicked".into());
                out.vulkan = out.d3d12.clone();
                return out;
            }
        };
        let judge = |run: &dyn Fn(u32, &Data, &[View]) -> Result<Vec<Vec<u32>>, String>| -> Verdict {
            // A word is right when it is within tolerance of the hardware reference, or of WARP's
            // where the case has one: the two PC implementations differ in places (the hardware
            // driver folds `0 - a` into a negation and unordered comparisons into ordered ones;
            // WARP keeps 32-bit denormals), and the console's code agrees with one or the other.
            let (mut hw_bad, mut bad, mut first) = (0, 0, None);
            let mut by = std::collections::BTreeMap::<String, usize>::new();
            for (v, hw_ref, warp_ref) in &refs {
                let data = Data::new(*v);
                let views = data.views();
                let ours = match run(*v, &data, &views) {
                    Ok(o) => o,
                    Err(e) => return Verdict::Refused(e),
                };
                hw_bad += differences(case, *v, &ours, hw_ref, None, &data.input).0;
                let (n, f, slots) = differences(case, *v, &ours, hw_ref, warp_ref.as_deref(), &data.input);
                bad += n;
                for (label, n) in slots {
                    *by.entry(label).or_default() += n;
                }
                if first.is_none() {
                    first = f;
                }
            }
            match (hw_bad, bad) {
                (0, _) => Verdict::Equal,
                (_, 0) => Verdict::EqualEither(hw_bad),
                _ => {
                    let by: Vec<String> = by.iter().map(|(l, n)| format!("`{l}` {n}")).collect();
                    Verdict::Mismatch(bad, format!("{}; by slot: {}", first.unwrap_or_default(), by.join(", ")))
                }
            }
        };
        // Ours on WARP first, where it runs there: a translation that never ends, or that the
        // device does not survive, must not reach the GPU other work shares (a device lost there
        // is lost for every process). The line before it names the case if the process has to be
        // stopped.
        if let Some(w) = self.warp.as_ref().filter(|_| d3d12_on()) {
            if let Ok((root, pso)) = w.compute_pipeline(&shader.d3d12) {
                eprintln!("{}: ours on WARP", out.name);
                out.warp = judge(&|v, data, views| {
                    let roots = our_roots(&shader.d3d12, &constants(v), data, views, true)?;
                    w.dispatch(&root, &pso, &Dispatch { roots, views, samplers: &samplers(), groups: [2, 2, 1] })
                });
                if let Verdict::Refused(e) = &out.warp {
                    out.d3d12 = Verdict::Refused(format!("not run on the GPU: on WARP: {e}"));
                    out.vulkan = out.d3d12.clone();
                    return out;
                }
            }
        }
        if std::env::var("XUMA_CONF_GPU").is_ok_and(|v| v == "0") {
            return out;
        }
        if d3d12_on() {
            out.d3d12 = match hw.compute_pipeline(&shader.d3d12) {
                Ok((root, pso)) => judge(&|v, data, views| {
                    let roots = our_roots(&shader.d3d12, &constants(v), data, views, true)?;
                    hw.dispatch(&root, &pso, &Dispatch { roots, views, samplers: &samplers(), groups: [2, 2, 1] })
                }),
                Err(e) => Verdict::Refused(format!("pipeline: {e}")),
            };
        }
        let vk = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Vulkan::new(&shader)));
        out.vulkan = match vk {
            Ok(Some(vk)) => judge(&|v, data, views| {
                // (The user words are the D3D12 lowering's by index; the host maps them.)
                let roots = our_roots(&shader.d3d12, &constants(v), data, views, false)?;
                vk.dispatch(&Dispatch { roots, views, samplers: &samplers(), groups: [2, 2, 1] })
            }),
            Ok(None) => Verdict::NotRun,
            Err(p) => Verdict::Refused(p.downcast_ref::<String>().cloned().unwrap_or_else(|| "the Vulkan host refused the program".into())),
        };
        out
    }
}

/// Cases known to fail, by `family/name` and backend (`d3d12`, `vulkan` or `both`), with the
/// reason (an open translation error, a limit of the test hosts): they are reported and do not
/// fail the run; one that passes does (the entry is stale). Each is listed in
/// docs/xuma/shader-conformance.md.
pub(super) const KNOWN: &[(&str, &str, &str)] = &[
    // The D3D12 host's lowering takes a structured view's record count from a raw view (bytes
    // over the stride) and the D3D12 test host binds a structured one: 64 records read as 4.
    // The chain a run uses (Vulkan) is right.
    ("mem/structured and typed loads", "d3d12", "the D3D12 test host's structured views"),
    ("mem/size of typed and structured buffers", "d3d12", "the D3D12 test host's structured views"),
    // The console compiler's product prefix (a parallel-prefix network with lane permutes and
    // lane writes) is not followed by the whole-wave simulation: refused, not mistranslated.
    ("wave/prefix products", "both", "the product prefix's network is not simulated"),
    // Ray queries compiled from the console's current traversal source by its current compiler:
    // the lifter finds each loop and lifts none (it is shaped on the forms the title's programs
    // have: "cannot determine instance mask", "multiple global_load_dwordx4 inside BVH loop",
    // "cannot determine TMin", "tlas_base_lo has no def"). The programs still translate, with the
    // software walk over the console's structure. Not a mistranslation: a limit of the lifter's
    // genericity (docs/xuma/shader-conformance.md, "Ray queries").
    ("rt/closest hit, opaque", "vulkan", "the loop is found, not lifted"),
    ("rt/shadow ray", "vulkan", "the loop is found, not lifted"),
    ("rt/committed attributes", "vulkan", "the loop is found, not lifted"),
    ("rt/culling and a mask from a constant", "vulkan", "the loop is found, not lifted"),
    ("rt/candidates accepted by the shader", "vulkan", "the loop is found, not lifted"),
    ("rt/two queries", "vulkan", "the loops are found, not lifted"),
    ("rt/a query in a branch", "vulkan", "the loop is found, not lifted"),
];

fn report_line(o: &Outcome) -> String {
    let v = |v: &Verdict| match v {
        Verdict::Equal => "equal".to_owned(),
        Verdict::EqualEither(n) => format!("equal ({n} words as WARP)"),
        Verdict::Mismatch(n, first) => format!("MISMATCH {n} words; {first}"),
        Verdict::Refused(e) => format!("REFUSED {}", e.replace(['\n', '\t'], " ")),
        Verdict::NotRun => "not-run".to_owned(),
    };
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        o.name,
        o.setup.as_deref().unwrap_or("ok").replace(['\n', '\t'], " "),
        o.insts,
        o.words,
        o.refs_differ,
        v(&o.d3d12),
        v(&o.vulkan),
        v(&o.warp),
        o.ops.iter().copied().collect::<Vec<_>>().join(",")
    )
}

/// Waits while the file `XUMA_CONF_LOCK` names exists (another agent's run holds the GPU): checked
/// before every case, so a suite run yields within one case.
fn wait_for_gpu() {
    let Some(lock) = std::env::var_os("XUMA_CONF_LOCK").map(PathBuf::from) else { return };
    let mut said = false;
    while lock.exists() {
        if !said {
            eprintln!("{} exists; waiting", lock.display());
            said = true;
        }
        std::thread::sleep(std::time::Duration::from_secs(5));
    }
}

/// Runs a family's cases and fails on any result that is neither equal nor [`KNOWN`].
fn run_family(family: &str, cases: Vec<Case>) {
    let only = std::env::var("XUMA_CONF_ONLY").ok();
    let _one = crate::emit::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let runner = Runner::new();
    let mut report = std::env::var_os("XUMA_CONF_REPORT").and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(Path::new(&p)).ok());
    let (mut failures, mut ran, mut no_fixture, mut passed) = (Vec::new(), 0, 0, 0);
    for case in &cases {
        let full = format!("{family}/{}", case.name);
        if only.as_ref().is_some_and(|o| !full.contains(o.as_str())) {
            continue;
        }
        assert!(case.slots.len() <= SLOTS, "{full}: more than {SLOTS} slots");
        wait_for_gpu();
        let o = runner.run(family, case);
        let line = report_line(&o);
        if let Some(r) = &mut report {
            let _ = writeln!(r, "{line}");
        }
        let known = KNOWN.iter().find(|k| k.0 == full);
        if let Some(why) = &o.setup {
            if why.starts_with("no fixture") {
                no_fixture += 1;
                eprintln!("{full}: {why}");
                continue;
            }
            failures.push(format!("{full}: {why}"));
            continue;
        }
        ran += 1;
        let bad = |v: &Verdict| matches!(v, Verdict::Mismatch(..) | Verdict::Refused(_));
        let cols: Vec<&str> = line.split('\t').collect();
        eprintln!("{full}: {} instructions, {} words; d3d12 {}; vulkan {}; warp {}{}", o.insts, o.words, cols[5], cols[6], cols[7].split(';').next().unwrap_or_default(), if !o.note.is_empty() { format!("; {}", o.note) } else if o.refs_differ > 0 { format!("; the PC references differ in {} words", o.refs_differ) } else { String::new() });
        // What fails that no entry of KNOWN covers; and an entry nothing fails under.
        let covered = |backend: &str| known.is_some_and(|k| k.1 == backend || k.1 == "both");
        let unknown: Vec<String> = [("d3d12", &o.d3d12, cols[5]), ("vulkan", &o.vulkan, cols[6])].iter().filter(|(b, v, _)| bad(v) && !covered(b)).map(|(b, _, text)| format!("{b} {text}")).collect();
        let stale = known.is_some_and(|k| match k.1 {
            "d3d12" => !bad(&o.d3d12),
            "vulkan" => !bad(&o.vulkan),
            _ => !bad(&o.d3d12) && !bad(&o.vulkan),
        });
        if let Some(k) = known.filter(|_| !stale) {
            eprintln!("{full}: known ({}: {})", k.1, k.2);
        }
        if !unknown.is_empty() {
            failures.push(format!("{full}: {}", unknown.join("; ")));
        } else if stale && case.lifts.is_none() && !matches!((&o.d3d12, &o.vulkan), (Verdict::NotRun, _) | (_, Verdict::NotRun)) {
            failures.push(format!("{full}: passes, yet listed in KNOWN"));
        } else if known.is_none() {
            passed += 1;
        }
    }
    eprintln!("{family}: {ran} cases run, {passed} pass, {no_fixture} without fixture, {} fail", failures.len());
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn the_tolerances_compare_as_documented() {
    let (one, next) = (1.0f32.to_bits(), 1.0f32.to_bits() + 1);
    assert!(same(Tol::Bits, one, one) && !same(Tol::Bits, one, next));
    assert!(same(Tol::Ulp(0), 0x7FC0_0000, 0xFFC0_0001), "two NaNs");
    assert!(!same(Tol::Ulp(0), 0, 0x8000_0000), "the sign of a zero is kept");
    assert!(same(Tol::Ulp(1), 0, 0x8000_0000) && same(Tol::Ulp(1), one, next) && !same(Tol::Ulp(1), one, next + 1));
    assert!(same(Tol::Ulp(2), 1, 0x8000_0001), "across zero");
    assert!(!same(Tol::Ulp(4), 0x7F80_0000, 0x7FC0_0000), "an infinity is no NaN");
    assert!(same(Tol::Rel(1e-3), 1000.0f32.to_bits(), 1000.5f32.to_bits()) && !same(Tol::Rel(1e-3), 1000.0f32.to_bits(), 1002.0f32.to_bits()));
    assert!(!same(Tol::Rel(1e-3), 0, 1), "a denormal is not within a relative difference of zero");
    assert!(same(Tol::Abs(1e-4), 0.5f32.to_bits(), 0.50005f32.to_bits()) && !same(Tol::Abs(1e-4), 0.5f32.to_bits(), 0.5002f32.to_bits()));
    // 1 and the next half above it (1 + 2^-10); two steps are not one.
    assert!(same(Tol::HalfSteps(1), 1.0f32.to_bits(), 1.000_976_6f32.to_bits()) && !same(Tol::HalfSteps(1), 1.0f32.to_bits(), 1.001_953_1f32.to_bits()));
    assert!(same(Tol::HalfSteps(1), 0, 5.9604645e-8f32.to_bits()) && !same(Tol::HalfSteps(1), 0, 1.5e-7f32.to_bits()), "the denormal halves' step");
}

#[test]
fn the_input_sets_hold_every_pair_of_edges() {
    for v in 0..2 {
        let i = inputs(v);
        assert_eq!(i.len(), THREADS * 4);
        let pairs: BTreeSet<(u32, u32)> = i.chunks(4).map(|c| (c[0], c[1])).collect();
        assert_eq!(pairs.len(), 256, "variant {v}");
    }
    assert_ne!(inputs(2), inputs(3));
    assert!(inputs(2).chunks(4).all(|c| f32::from_bits(c[0]).abs() <= 100.0));
}

fn tol(word: &str) -> Result<Tol, String> {
    Ok(match word {
        "bits" => Tol::Bits,
        "free" => Tol::Free,
        w => {
            if let Some(n) = w.strip_prefix("ulp") {
                Tol::Ulp(n.parse().map_err(|_| format!("tolerance `{w}`"))?)
            } else if let Some(n) = w.strip_prefix("half") {
                Tol::HalfSteps(n.parse().map_err(|_| format!("tolerance `{w}`"))?)
            } else if let Some(e) = w.strip_prefix("abs") {
                Tol::Abs(e.parse().map_err(|_| format!("tolerance `{w}`"))?)
            } else if let Some(e) = w.strip_prefix("rel") {
                Tol::Rel(e.parse().map_err(|_| format!("tolerance `{w}`"))?)
            } else {
                return Err(format!("tolerance `{w}`"));
            }
        }
    })
}

/// The cases of one family file (`vkshader/conformance/<family>.conf`). Line by line:
/// * `# ...`: a comment (outside `hlsl` blocks);
/// * `case <name>`: a new case; then, for it:
/// * `flags <compiler flags>`, `variants <n> ...` ([`inputs`]), `wave` ([`Case::wave`]),
///   `spill` ([`Case::spill`]), `lifts <n>` ([`Case::lifts`]: translated only),
///   `rest <tol>` (every word no slot names);
/// * `pre <hlsl>`: statements before the outputs (several lines add up);
/// * `f <tol> <expr>`: the next `OUT` slot is this float expression's bits;
/// * `u <expr>`: the next slot is this integer expression (compared bit for bit);
/// * `slot <tol> <label>`: names the next slot of a program given whole;
/// * `hlsl` ... `end`: the program given whole (declarations and `CS { ... }`), instead of
///   `pre`/`f`/`u`.
///
/// Tolerances: `bits`, `ulp<n>`, `rel<eps>`, `abs<eps>`, `half<n>`, `free` ([`Tol`]).
pub(super) fn parse(text: &str) -> Result<Vec<Case>, String> {
    let mut cases: Vec<Case> = Vec::new();
    // Per case: the statements and the outputs of the generated form.
    let mut forms: Vec<(String, Vec<String>)> = Vec::new();
    let mut lines = text.lines().enumerate();
    while let Some((n, raw)) = lines.next() {
        let line = raw.trim();
        let at = |e: String| format!("line {}: {e}", n + 1);
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (word, rest) = line.split_once(' ').unwrap_or((line, ""));
        let rest = rest.trim();
        if word == "case" {
            cases.push(Case::new(rest, ""));
            forms.push((String::new(), Vec::new()));
            continue;
        }
        let (Some(case), Some(form)) = (cases.last_mut(), forms.last_mut()) else {
            return Err(at("before any `case`".into()));
        };
        match word {
            "flags" => case.flags = rest.split_whitespace().map(str::to_owned).collect(),
            "variants" => case.variants = rest.split_whitespace().map(|v| v.parse().map_err(|_| at(format!("variant `{v}`")))).collect::<Result<_, _>>()?,
            "wave" => case.wave = true,
            "spill" => case.spill = true,
            "lifts" => case.lifts = Some(rest.parse().map_err(|_| at(format!("a count of loops, `{rest}`")))?),
            "rest" => case.rest = tol(rest).map_err(at)?,
            "pre" => {
                form.0.push_str("    ");
                form.0.push_str(rest);
                form.0.push('\n');
            }
            "f" | "slot" => {
                let (t, e) = rest.split_once(' ').ok_or_else(|| at("a tolerance and an expression".into()))?;
                case.slots.push((e.trim().to_owned(), tol(t).map_err(at)?));
                if word == "f" {
                    form.1.push(format!("asuint(float({}))", e.trim()));
                }
            }
            "u" => {
                case.slots.push((rest.to_owned(), Tol::Bits));
                form.1.push(format!("uint({rest})"));
            }
            "hlsl" => {
                for (_, l) in lines.by_ref() {
                    if l.trim() == "end" {
                        break;
                    }
                    case.src.push_str(l);
                    case.src.push('\n');
                }
            }
            other => return Err(at(format!("`{other}`"))),
        }
    }
    for (case, (pre, outs)) in cases.iter_mut().zip(forms) {
        if case.src.is_empty() {
            case.src = format!("CS {{\n{pre}");
            for (slot, e) in outs.iter().enumerate() {
                case.src.push_str(&format!("    OUT({slot}, {e});\n"));
            }
            case.src.push_str("}\n");
        } else if !outs.is_empty() || !pre.is_empty() {
            return Err(format!("case `{}`: a whole program and `pre`/`f`/`u` lines", case.name));
        }
        if case.slots.len() > SLOTS {
            return Err(format!("case `{}`: more than {SLOTS} slots", case.name));
        }
    }
    Ok(cases)
}

/// The corpus: every `*.conf` of `vkshader/conformance`, by family (the file's stem).
pub(super) fn corpus() -> Vec<(String, Vec<Case>)> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("conformance");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())).flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "conf")).collect();
    files.sort();
    files
        .into_iter()
        .map(|p| {
            let family = p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            let cases = parse(&text).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
            (family, cases)
        })
        .collect()
}

/// The suite: every family of the corpus on every backend this machine has.
#[test]
fn conformance() {
    let mut failed = Vec::new();
    for (family, cases) in corpus() {
        if let Err(e) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run_family(&family, cases))) {
            failed.push(e.downcast_ref::<String>().cloned().unwrap_or(family));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Every case whose console container is at hand translates, for both hosts' conventions (no GPU:
/// what a machine without one can check). `XUMA_CONF_ONLY` narrows it.
#[test]
fn the_corpus_translates() {
    let t = tools();
    let only = std::env::var("XUMA_CONF_ONLY").ok();
    let (mut done, mut refused) = (0, Vec::new());
    for (family, cases) in corpus() {
        for case in &cases {
            let full = format!("{family}/{}", case.name);
            if only.as_ref().is_some_and(|o| !full.contains(o.as_str())) {
                continue;
            }
            let Ok(console) = container(&t, &family, case, "console") else { continue };
            let start = std::time::Instant::now();
            eprintln!("{full}: translating");
            match translate(&console) {
                Ok(_) => {
                    let b = both(|| translate(&console).expect("translated a moment ago"));
                    if let Err(e) = &b.vulkan {
                        refused.push(format!("{full}: vkback's conventions: {e}"));
                    }
                    done += 1;
                }
                Err(e) => refused.push(format!("{full}: {e}")),
            }
            let took = start.elapsed();
            if took.as_secs() >= 5 {
                eprintln!("{full}: translated in {took:.1?}");
            }
        }
    }
    eprintln!("{done} cases translate; refused: {refused:#?}");
    let unknown: Vec<&String> = refused.iter().filter(|r| !KNOWN.iter().any(|k| k.1 == "both" && r.starts_with(&format!("{}:", k.0)))).collect();
    assert!(unknown.is_empty(), "{unknown:#?}");
}

/// The corpus parses, and its names are unique (they name the fixtures).
#[test]
fn the_corpus_parses() {
    let mut names = BTreeSet::new();
    let mut total = 0;
    for (family, cases) in corpus() {
        for c in &cases {
            assert!(names.insert(stem(&family, c)), "{family}/{}: a second case of that name", c.name);
            assert!(c.src.contains("cs(") || c.src.contains("CS {"), "{family}/{}: no entry", c.name);
            total += 1;
        }
    }
    assert!(total > 0, "an empty corpus");
}
