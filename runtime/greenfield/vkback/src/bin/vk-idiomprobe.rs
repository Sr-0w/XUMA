//! vk-idiomprobe: which forms of the console's legacy multiply (`v_mul_legacy_f32`) and legacy
//! fused multiply-add (`v_fma_legacy_f32`) this host's driver turns into the hardware's own
//! instructions (`v_mul_dx9_zero_f32`, `v_fmac_dx9_zero_f32` on gfx11), and whether each form gives
//! the console's results bit for bit (performance audit G1).
//!
//! The rule (D3D9, the console's instruction): a zero factor of either sign gives +0 (the
//! multiply-add: `+0 + c`), infinity and NaN included; other products are IEEE's. The factors may
//! carry the console's source modifiers (abs, neg, both). AMD's pipeline compiler recognises
//! `(b == 0 ? 0 : a) * (a == 0 ? 0 : b)` and its `fma` form (amdvlk issue 346); with a modifier on
//! a factor it folds the modifier into the selects and multiplies as IEEE does.
//!
//! For each operation (mul, fma), each pair of factor modifiers and each way of applying them
//! (inline: as GLSL writes them; bits: integer operations on the sign bit; sub: a negation as
//! `0 - x`, an absolute value as `max(x, 0 - x)`), it compiles the form, counts the driver's
//! arithmetic instructions (`VK_AMD_shader_info`), runs it over a grid of values (signed zeros,
//! ones, overflowing and underflowing factors, infinities, NaN, subnormals) and compares every
//! result with the spelled-out rule run on the same GPU (NaN with any NaN; every other result bit
//! for bit). No game, no store. Usage: `GLSLC=<glslc> vk-idiomprobe [<dir for the .s files>]`.
//!
//! `vk-idiomprobe --derived`: the same question for a factor the driver's own optimiser knows
//! something about (an integer converted to float, a select between constants): it rewrites that
//! factor's zero test (an integer compare, the select's condition) and its matcher then misses
//! the idiom (`docs/xuma/xlaudit.md` section 9). Each kind of factor is tried with the idiom as
//! written and with the factor made opaque in several ways; the reference is computed on the CPU.

use ash::vk;
use vkback::dev::Dev;

/// Factor modifiers: none, neg, abs, neg of abs.
const MODS: [&str; 4] = ["x", "-x", "|x|", "-|x|"];
/// Ways of applying them.
/// (`ftzbits`: the translator's integer flush of a subnormal source to a zero of its sign, then
/// the modifiers on the sign bit, as the legacy multiply-add's sources are made.)
const WAYS: [&str; 4] = ["inline", "bits", "sub", "ftzbits"];

/// GLSL of `x` with modifier `m` applied the `way` way.
fn apply(x: &str, m: usize, way: &str) -> String {
    match (m, way) {
        (_, "ftzbits") => apply(&format!("ftz({x})"), m, "bits"),
        (0, _) => x.to_string(),
        (1, "inline") => format!("(-{x})"),
        (2, "inline") => format!("abs({x})"),
        (3, "inline") => format!("(-abs({x}))"),
        (1, "bits") => format!("uintBitsToFloat(floatBitsToUint({x}) ^ 0x80000000u)"),
        (2, "bits") => format!("uintBitsToFloat(floatBitsToUint({x}) & 0x7fffffffu)"),
        (3, "bits") => format!("uintBitsToFloat(floatBitsToUint({x}) | 0x80000000u)"),
        (1, _) => format!("(0.0 - {x})"),
        (2, _) => format!("max({x}, 0.0 - {x})"),
        _ => format!("(0.0 - max({x}, 0.0 - {x}))"),
    }
}

/// The candidate: the factors bound once (so the compare and the select see one value), then
/// the recognised idiom.
fn candidate(fma: bool, ma: usize, mb: usize, way: &str) -> String {
    let (a, b) = (apply("a", ma, way), apply("b", mb, way));
    let body = if fma { "r = fma((B == 0.0 ? 0.0 : A), (A == 0.0 ? 0.0 : B), c);" } else { "r = (B == 0.0 ? 0.0 : A) * (A == 0.0 ? 0.0 : B);" };
    format!("float A = {a}; float B = {b}; {body}")
}

/// The reference: the rule spelled out, the modifiers as GLSL writes them (exact on every host).
/// The multiply-add's zero-factor result `+0 + c` is written in integers (`c`, or +0 where `c` is
/// -0): the driver folds `0.0 + c`, and even `c == 0.0 ? 0.0 : c`, to `c` under `precise`, which
/// gives -0 for a -0 addend where IEEE (and the console) give +0.
fn reference(fma: bool, ma: usize, mb: usize, ftz: bool) -> String {
    let (x, y) = if ftz { ("ftz(a)", "ftz(b)") } else { ("a", "b") };
    let (a, b) = (apply(x, ma, "inline"), apply(y, mb, "inline"));
    let body = if fma { "uint cu = floatBitsToUint(c); r = (A == 0.0 || B == 0.0) ? uintBitsToFloat(cu == 0x80000000u ? 0u : cu) : fma(A, B, c);" } else { "r = (A == 0.0 || B == 0.0) ? 0.0 : A * B;" };
    format!("float A = {a}; float B = {b}; {body}")
}

fn glsl(expr: &str) -> String {
    format!(
        "#version 450\nlayout(local_size_x = 64) in;\nlayout(std430, binding = 0) buffer B {{ float v[]; }} buf;\n\
         float ftz(float x) {{ uint u = floatBitsToUint(x); return uintBitsToFloat((u & 0x7f800000u) == 0u ? (u & 0x80000000u) : u); }}\n\
         void main() {{ uint i = gl_GlobalInvocationID.x * 4u; float a = buf.v[i]; float b = buf.v[i + 1u]; \
         float c = buf.v[i + 2u]; precise float r; {expr} buf.v[i + 3u] = r; }}\n"
    )
}

fn spirv(glslc: &str, src: &str, tmp: &std::path::Path, name: &str) -> Result<Vec<u32>, String> {
    let (inp, out) = (tmp.join(format!("{name}.comp")), tmp.join(format!("{name}.spv")));
    std::fs::write(&inp, src).map_err(|e| e.to_string())?;
    // -O0: the selects reach the driver as written.
    let st = std::process::Command::new(glslc).args(["-O0", "-o"]).arg(&out).arg(&inp).status().map_err(|e| format!("{glslc}: {e}"))?;
    if !st.success() {
        return Err(format!("glslc failed on {name}"));
    }
    let b = std::fs::read(&out).map_err(|e| e.to_string())?;
    Ok(b.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect())
}

/// The grid: factor values (signed zeros, ones, overflowing, underflowing to zero, subnormal,
/// infinities, NaN) and addends.
fn grid() -> Vec<[f32; 3]> {
    let f = [0.0f32, -0.0, 1.0, -1.0, 2.5, -0.75, 3e38, -3e38, 1e-30, -1e-30, 1e-20, f32::from_bits(1), f32::from_bits(0x8000_0400), f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    let c = [1.5f32, -0.0, 0.0, -2.5];
    let mut v = Vec::new();
    for &a in &f {
        for &b in &f {
            for &cc in &c {
                v.push([a, b, cc]);
            }
        }
    }
    v
}

/// `--derived`: the kinds of second factor (GLSL of `B` from the raw `b`, the same on the CPU).
const KINDS: [(&str, &str); 5] = [
    ("float(int)", "float(floatBitsToInt(b) >> 20)"),
    ("float(uint)", "float(floatBitsToUint(b) >> 20)"),
    ("float(int&1)", "float(floatBitsToInt(b) & 1)"),
    ("b>.5?1:0", "(b > 0.5 ? 1.0 : 0.0)"),
    ("b>.5?2.5:0", "(b > 0.5 ? 2.5 : 0.0)"),
];

fn kind_cpu(k: usize, b: f32) -> f32 {
    match k {
        0 => ((b.to_bits() as i32) >> 20) as f32,
        1 => (b.to_bits() >> 20) as f32,
        2 => (b.to_bits() & 1) as f32,
        3 => {
            if b > 0.5 {
                1.0
            } else {
                0.0
            }
        }
        _ => {
            if b > 0.5 {
                2.5
            } else {
                0.0
            }
        }
    }
}

/// `--derived`: the ways of writing the product of `A` and the derived `B`.
/// * `idiom`: as the translator writes it;
/// * `negneg`: both factors negated on the sign bit (the product of two negations is the product,
///   and a zero factor gives +0 either way);
/// * `min`: `B` through a minimum with the largest finite float (the same value: `B` is finite);
/// * `absbits`: `B`'s sign bit cleared (kinds that are never negative);
/// * `spelled`: the rule with a minimum of magnitudes (no hardware instruction; for the count).
const FORMS: [&str; 5] = ["idiom", "negneg", "min", "absbits", "spelled"];

fn derived(fma: bool, k: usize, form: &str) -> Option<String> {
    let neg = |x: &str| format!("uintBitsToFloat(floatBitsToUint({x}) ^ 0x80000000u)");
    let (a, b) = match form {
        "idiom" | "spelled" => ("a".to_string(), "B0".to_string()),
        "negneg" => (neg("a"), neg("B0")),
        "min" => ("a".to_string(), "min(B0, 3.4028234663852886e38)".to_string()),
        // (a signed conversion can be negative)
        "absbits" if k != 0 => ("a".to_string(), "uintBitsToFloat(floatBitsToUint(B0) & 0x7fffffffu)".to_string()),
        _ => return None,
    };
    let body = match (form, fma) {
        ("spelled", false) => "r = min(abs(A), abs(B)) == 0.0 ? 0.0 : A * B;",
        ("spelled", true) => "uint cu = floatBitsToUint(c); r = min(abs(A), abs(B)) == 0.0 ? uintBitsToFloat(cu == 0x80000000u ? 0u : cu) : fma(A, B, c);",
        (_, false) => "r = (B == 0.0 ? 0.0 : A) * (A == 0.0 ? 0.0 : B);",
        (_, true) => "r = fma((B == 0.0 ? 0.0 : A), (A == 0.0 ? 0.0 : B), c);",
    };
    Some(format!("float B0 = {}; float A = {a}; float B = {b}; {body}", KINDS[k].1))
}

/// The rule on the CPU (IEEE products; a fused multiply-add).
fn rule_cpu(fma: bool, a: f32, b: f32, c: f32) -> u32 {
    let zero = a == 0.0 || b == 0.0;
    let r = match (fma, zero) {
        (false, true) => 0.0,
        (false, false) => a * b,
        (true, true) => 0.0 + c,
        (true, false) => a.mul_add(b, c),
    };
    r.to_bits()
}

fn derived_main(gpu: &Gpu, glslc: &str, tmp: &std::path::Path, grid: &[[f32; 3]]) -> Result<(), String> {
    for fma in [false, true] {
        let op = if fma { "fma" } else { "mul" };
        for (k, kind) in KINDS.iter().enumerate() {
            let want: Vec<u32> = grid.iter().map(|g| rule_cpu(fma, g[0], kind_cpu(k, g[1]), g[2])).collect();
            for form in FORMS {
                let Some(src) = derived(fma, k, form) else { continue };
                let (arith, got) = gpu.run(glslc, tmp, &format!("d_{op}_{k}_{form}"), &glsl(&src), grid)?;
                let hw = arith.iter().any(|l| l.contains("dx9"));
                let bad: Vec<String> = grid
                    .iter()
                    .zip(got.iter().zip(want.iter()))
                    .filter(|(_, (g, w))| !(g == w || f32::from_bits(**g).is_nan() && f32::from_bits(**w).is_nan()))
                    .take(3)
                    .map(|(x, (g, w))| format!("({:e},{:e},{:e})->{g:#x} want {w:#x}", x[0], x[1], x[2]))
                    .collect();
                println!(
                    "{op} B={:12} {form:8}: {} instr, {}, {} | {}",
                    kind.0,
                    arith.len(),
                    if hw { "HW" } else { "no hw" },
                    if bad.is_empty() { "EXACT".to_string() } else { format!("DIFFERS {}", bad.join(" ")) },
                    arith.join(" ; ")
                );
            }
        }
    }
    Ok(())
}

struct Gpu<'a> {
    d: &'a Dev,
    pl: vk::PipelineLayout,
    set: vk::DescriptorSet,
    buf: vk::Buffer,
    ptr: *mut f32,
    lanes: usize,
}

impl Gpu<'_> {
    /// Compiles `src`, returns (its arithmetic instructions, its results over the grid).
    fn run(&self, glslc: &str, tmp: &std::path::Path, name: &str, src: &str, grid: &[[f32; 3]]) -> Result<(Vec<String>, Vec<u32>), String> {
        let d = self.d;
        let code = spirv(glslc, src, tmp, name)?;
        let info = ash::amd::shader_info::Device::new(&d.instance, &d.dev);
        // SAFETY: objects of the tool's device, destroyed here; the buffer is host-coherent.
        unsafe {
            let m = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default().layout(self.pl).stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main"));
            let pipe = d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string())?[0];
            let text = info.get_shader_info_disassembly(pipe, vk::ShaderStageFlags::COMPUTE).map_err(|e| format!("shader info: {e}"))?;
            let asm = String::from_utf8_lossy(&text[..text.iter().position(|&x| x == 0).unwrap_or(text.len())]).into_owned();
            let arith: Vec<String> = asm
                .lines()
                .map(str::trim)
                .filter(|l| ["v_mul", "v_fma", "v_mad", "v_cndmask", "v_cmp", "v_min", "v_max", "v_xor", "v_and", "v_or", "v_sub", "v_add", "v_bfi", "v_med3", "v_cvt", "v_ashr", "v_lshr"].iter().any(|p| l.starts_with(p)))
                .map(|l| l.split("  ").next().unwrap_or(l).to_string())
                .collect();
            for (i, g) in grid.iter().enumerate() {
                for k in 0..3 {
                    self.ptr.add(i * 4 + k).write(g[k]);
                }
                self.ptr.add(i * 4 + 3).write(0.0);
            }
            let cb = d.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(d.pool).command_buffer_count(1)).map_err(|e| e.to_string())?[0];
            d.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| e.to_string())?;
            d.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            d.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, self.pl, 0, &[self.set], &[]);
            d.dev.cmd_dispatch(cb, self.lanes.div_ceil(64) as u32, 1, 1);
            let bar = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            d.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[bar], &[], &[]);
            d.dev.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let fence = d.dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            d.dev.queue_submit(d.queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], fence).map_err(|e| e.to_string())?;
            d.dev.wait_for_fences(&[fence], true, 10_000_000_000).map_err(|e| e.to_string())?;
            d.dev.destroy_fence(fence, None);
            d.dev.free_command_buffers(d.pool, &[cb]);
            d.dev.destroy_pipeline(pipe, None);
            d.dev.destroy_shader_module(m, None);
            let out: Vec<u32> = (0..grid.len()).map(|i| self.ptr.add(i * 4 + 3).read().to_bits()).collect();
            let _ = self.buf;
            Ok((arith, out))
        }
    }
}

fn main() -> Result<(), String> {
    let glslc = std::env::var("GLSLC").map_err(|_| "set GLSLC to glslc.exe".to_string())?;
    let derived = std::env::args().nth(1).as_deref() == Some("--derived");
    let keep = std::env::args().nth(1).filter(|_| !derived).map(std::path::PathBuf::from);
    // VK_AMD_shader_info on the tool's device.
    // SAFETY: before any thread starts.
    unsafe { std::env::set_var("XUMA_SHADER_INFO", "1") };
    let d = Dev::new()?;
    println!("vk-idiomprobe: {}", d.name);
    let tmp = std::env::temp_dir().join(format!("vk-idiomprobe-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).map_err(|e| e.to_string())?;
    let grid = grid();
    let lanes = grid.len().next_multiple_of(64);
    let size = (lanes * 16) as u64;
    // SAFETY: the tool's objects; freed at the end.
    let (dsl, pl, pool, set, b, buf, ptr) = unsafe {
        let binding = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let dsl = d.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binding), None).map_err(|e| e.to_string())?;
        let pl = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]), None).map_err(|e| e.to_string())?;
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1)];
        let pool = d.dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None).map_err(|e| e.to_string())?;
        let set = d.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[dsl])).map_err(|e| e.to_string())?[0];
        // Host-visible and coherent, through the budget (the tool's own device).
        let b = d.buffer(umem::budget::Account::Staging, size, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        let (buf, ptr) = (b.buf, b.ptr.cast::<f32>());
        let bi = [vk::DescriptorBufferInfo::default().buffer(buf).offset(0).range(size)];
        d.dev.update_descriptor_sets(&[vk::WriteDescriptorSet::default().dst_set(set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&bi)], &[]);
        (dsl, pl, pool, set, b, buf, ptr)
    };
    let gpu = Gpu { d: &d, pl, set, buf, ptr, lanes };
    let mut found = Vec::new();
    if derived {
        derived_main(&gpu, &glslc, &tmp, &grid)?;
    }
    for fma in [false, true].into_iter().filter(|_| !derived) {
        let op = if fma { "fma" } else { "mul" };
        for ma in 0..4 {
            for mb in 0..4 {
                let (_, want_plain) = gpu.run(&glslc, &tmp, &format!("ref_{op}_{ma}{mb}"), &glsl(&reference(fma, ma, mb, false)), &grid)?;
                let (_, want_ftz) = gpu.run(&glslc, &tmp, &format!("rff_{op}_{ma}{mb}"), &glsl(&reference(fma, ma, mb, true)), &grid)?;
                for way in WAYS {
                    if ma == 0 && mb == 0 && way != "inline" && way != "ftzbits" {
                        continue;
                    }
                    let want = if way == "ftzbits" { &want_ftz } else { &want_plain };
                    let name = format!("{op}_{}_{}_{way}", MODS[ma], MODS[mb]).replace(['|', '-'], "_");
                    let (arith, got) = gpu.run(&glslc, &tmp, &name, &glsl(&candidate(fma, ma, mb, way)), &grid)?;
                    let hw = arith.iter().any(|l| l.contains("dx9"));
                    let bad: Vec<String> = grid
                        .iter()
                        .zip(got.iter().zip(want.iter()))
                        .filter(|(_, (g, w))| !(g == w || f32::from_bits(**g).is_nan() && f32::from_bits(**w).is_nan()))
                        .take(3)
                        .map(|(x, (g, w))| format!("({:e},{:e},{:e})->{g:#x} want {w:#x}", x[0], x[1], x[2]))
                        .collect();
                    let exact = bad.is_empty();
                    println!(
                        "{op} a={:5} b={:5} {way:6}: {} instr, {}, {} | {}",
                        MODS[ma],
                        MODS[mb],
                        arith.len(),
                        if hw { "HW" } else { "no hw" },
                        if exact { "EXACT".to_string() } else { format!("DIFFERS {}", bad.join(" ")) },
                        arith.join(" ; ")
                    );
                    if hw && exact {
                        found.push(format!("{op} {} {} {way} ({} instr)", MODS[ma], MODS[mb], arith.len()));
                    }
                    if let Some(dir) = &keep {
                        let _ = std::fs::create_dir_all(dir);
                        let _ = std::fs::write(dir.join(format!("{name}.txt")), arith.join("\n"));
                    }
                }
            }
        }
    }
    println!("hardware and exact: {}", found.join("; "));
    // SAFETY: nothing uses them any more.
    unsafe {
        d.dev.destroy_descriptor_pool(pool, None);
        d.dev.destroy_pipeline_layout(pl, None);
        d.dev.destroy_descriptor_set_layout(dsl, None);
    }
    d.free_buf(b);
    let _ = std::fs::remove_dir_all(&tmp);
    Ok(())
}
