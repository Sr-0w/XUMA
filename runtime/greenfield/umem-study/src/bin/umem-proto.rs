//! umem-proto: isolated prototypes of the umem conformance study (docs/xuma/umem-conformance-study.md).
//!
//! `umem-proto windows`  the title space as back-to-back windows no larger than maxBufferSize, at
//!                       fixed addresses, backed by memory Vulkan allocates: address stability,
//!                       by-address loads, copies and indexed draws across a window boundary (the
//!                       draws through a seam buffer), GPU aliases, remaps, CPU/GPU coherence of
//!                       each memory kind, and the cost of binds and of reads across a boundary.
//! `umem-proto current`  today's model (a section view imported as host memory, sparse-bound into a
//!                       16 GiB window, and into a 2 GiB one), to file its validation messages.
//! `umem-proto cost`     sparse bind cost of one 16 GiB window (today's size, beyond maxBufferSize:
//!                       measurement only) against one 2 GiB window, empty and with title-like
//!                       background ranges already bound.
//!                       Then K2: one flush of N binds (N = 1, 16, 128, 1024; single 64 KiB
//!                       pages and 4 MiB extents) into a 16 GiB and a 2 GiB window holding 16384
//!                       ranges, and into a 2 GiB window whose range a seam mirrors (each bind
//!                       twice); K3: the device heaps' budget and use before and after the 64
//!                       windows, 8 seams and 256 MiB of binds (windows and seams hold no memory).
//!                       K4-K7: the structure of the bind cost (structure()): against the ranges
//!                       bound in the target buffer and in another one, one large range against many
//!                       small ones, the same ranges cut into 1, 4 or 16 windows, and binds into
//!                       four windows serial on one queue against four threads on four queues.
//! `umem-proto all`      all three.
//!
//! Each property prints PASS/FAIL; validation messages are listed under the step that raised them.

use ash::vk;
use std::time::Instant;
use umem_study::*;

const PEEK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/peek.spv"));
const POKE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/poke.spv"));
const SUM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sum.spv"));
const FETCH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fetch.spv"));

fn main() {
    let what = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    let ctx = match Ctx::new() {
        Ok(c) => c,
        Err(e) => {
            println!("FAIL setup: {e}");
            std::process::exit(2);
        }
    };
    println!("device: {}", ctx.device_name());
    let mut results = Vec::new();
    let tools = match Tools::new(&ctx) {
        Ok(t) => t,
        Err(e) => {
            println!("FAIL pipelines: {e}");
            std::process::exit(2);
        }
    };
    if what == "windows" || what == "all" {
        windows(&ctx, &tools, &mut results);
    }
    if what == "current" || what == "all" {
        current(&ctx, &tools, &mut results);
    }
    if what == "cost" || what == "all" {
        cost(&ctx, &mut results);
        batches(&ctx, &mut results);
        budget(&ctx, &mut results);
        structure(&ctx, &mut results);
    }
    tools.destroy(&ctx);
    let ok = report(&results);
    std::process::exit(if ok { 0 } else { 1 });
}

fn spirv(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

struct Tools {
    layout: vk::PipelineLayout,
    peek: vk::Pipeline,
    poke: vk::Pipeline,
    sum: vk::Pipeline,
    fetch: vk::Pipeline,
    timestamps: vk::QueryPool,
    period_ns: f64,
}

impl Tools {
    fn new(ctx: &Ctx) -> Result<Tools, String> {
        unsafe {
            let dev = &ctx.device;
            let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::VERTEX).offset(0).size(24)];
            let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).map_err(|e| format!("{e}"))?;
            let module = |b: &[u8]| {
                let code = spirv(b);
                dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| format!("{e}"))
            };
            let compute = |b: &[u8]| -> Result<vk::Pipeline, String> {
                let m = module(b)?;
                let st = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main");
                let p = dev
                    .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(st).layout(layout)], None)
                    .map_err(|(_, e)| format!("{e}"))?[0];
                dev.destroy_shader_module(m, None);
                Ok(p)
            };
            let peek = compute(PEEK)?;
            let poke = compute(POKE)?;
            let sum = compute(SUM)?;
            // Indexed fetch with rasterisation discarded: no attachment, no fragment stage.
            let vm = module(FETCH)?;
            let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(c"main")];
            let vb = [vk::VertexInputBindingDescription::default().binding(0).stride(4).input_rate(vk::VertexInputRate::VERTEX)];
            let va = [vk::VertexInputAttributeDescription::default().location(0).binding(0).format(vk::Format::R32_UINT).offset(0)];
            let vi = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&vb).vertex_attribute_descriptions(&va);
            let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::POINT_LIST);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().rasterizer_discard_enable(true).line_width(1.0);
            let mut rendering = vk::PipelineRenderingCreateInfo::default();
            let gp = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vi)
                .input_assembly_state(&ia)
                .rasterization_state(&rs)
                .layout(layout)
                .push_next(&mut rendering);
            let fetch = dev.create_graphics_pipelines(vk::PipelineCache::null(), &[gp], None).map_err(|(_, e)| format!("fetch pipeline: {e}"))?[0];
            dev.destroy_shader_module(vm, None);
            let timestamps = dev
                .create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)
                .map_err(|e| format!("{e}"))?;
            Ok(Tools { layout, peek, poke, sum, fetch, timestamps, period_ns: ctx.props.limits.timestamp_period as f64 })
        }
    }

    fn destroy(&self, ctx: &Ctx) {
        unsafe {
            for p in [self.peek, self.poke, self.sum, self.fetch] {
                ctx.device.destroy_pipeline(p, None);
            }
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_query_pool(self.timestamps, None);
        }
    }

    fn push(&self, ctx: &Ctx, cb: vk::CommandBuffer, a: u64, b: u64, c: u32, d: u32) {
        let mut bytes = [0u8; 24];
        bytes[0..8].copy_from_slice(&a.to_le_bytes());
        bytes[8..16].copy_from_slice(&b.to_le_bytes());
        bytes[16..20].copy_from_slice(&c.to_le_bytes());
        bytes[20..24].copy_from_slice(&d.to_le_bytes());
        unsafe { ctx.device.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::VERTEX, 0, &bytes) };
    }

    /// GPU: copy `words` words from address `src` to address `dst`.
    fn peek(&self, ctx: &Ctx, src: u64, dst: u64, words: u32) -> Result<(), String> {
        ctx.run(|cb| unsafe {
            ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.peek);
            self.push(ctx, cb, src, dst, words, 0);
            ctx.device.cmd_dispatch(cb, words.div_ceil(64), 1, 1);
            ctx.barrier(cb);
        })
    }

    /// GPU: write `value + i` to word i at address `dst`.
    fn poke(&self, ctx: &Ctx, dst: u64, words: u32, value: u32) -> Result<(), String> {
        ctx.run(|cb| unsafe {
            ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.poke);
            self.push(ctx, cb, dst, 0, words, value);
            ctx.device.cmd_dispatch(cb, words.div_ceil(64), 1, 1);
            ctx.barrier(cb);
        })
    }

    /// GPU time (ns) of streaming `bytes` from address `src` (the best of `reps`).
    fn stream(&self, ctx: &Ctx, src: u64, bytes: u64, sink: u64, reps: u32) -> Result<f64, String> {
        let mut best = f64::MAX;
        for _ in 0..reps {
            ctx.run(|cb| unsafe {
                ctx.device.cmd_reset_query_pool(cb, self.timestamps, 0, 2);
                ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.sum);
                self.push(ctx, cb, src, sink, (bytes / 16) as u32, 0);
                ctx.device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.timestamps, 0);
                ctx.device.cmd_dispatch(cb, 4096, 1, 1);
                ctx.device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.timestamps, 1);
            })?;
            let mut t = [0u64; 2];
            unsafe { ctx.device.get_query_pool_results(self.timestamps, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.map_err(|e| format!("{e}"))?;
            best = best.min((t[1].wrapping_sub(t[0])) as f64 * self.period_ns);
        }
        Ok(best)
    }
}

/// The title space as back-to-back sparse windows of `size` bytes at `BIAS + k * size`.
struct Windows {
    size: u64,
    bufs: Vec<(vk::Buffer, u64)>,
    flags: vk::BufferCreateFlags,
}

impl Windows {
    /// (window buffer, offset in it) of title address `a`.
    fn at(&self, a: u64) -> (vk::Buffer, u64) {
        (self.bufs[(a / self.size) as usize].0, a % self.size)
    }
    /// Sparse binds of title range [a, a + len) to `memory` at `moff`, cut at window borders.
    fn binds(&self, a: u64, len: u64, memory: vk::DeviceMemory, moff: u64) -> Vec<(vk::Buffer, vk::SparseMemoryBind)> {
        let mut v = Vec::new();
        let (mut s, e) = (a, a + len);
        while s < e {
            let hi = e.min((s / self.size + 1) * self.size);
            let (b, off) = self.at(s);
            v.push((b, sparse_bind(off, hi - s, memory, moff + (s - a))));
            s = hi;
        }
        v
    }
    fn unbinds(&self, a: u64, len: u64) -> Vec<(vk::Buffer, vk::SparseMemoryBind)> {
        self.binds(a, len, vk::DeviceMemory::null(), 0)
    }
    fn addr(&self, a: u64) -> u64 {
        BIAS + a
    }
    fn destroy(&self, ctx: &Ctx) {
        for (b, _) in &self.bufs {
            unsafe { ctx.device.destroy_buffer(*b, None) };
        }
    }
}

fn outcome(results: &mut Vec<Outcome>, name: &str, r: Result<String, String>) {
    let (pass, detail) = match r {
        Ok(d) => (Some(true), d),
        Err(d) if d.starts_with("SKIP") => (None, d),
        Err(d) => (Some(false), d),
    };
    println!("{} {name}: {detail}", match pass { Some(true) => "PASS", Some(false) => "FAIL", None => "SKIP" });
    print_messages(name);
    results.push(Outcome { name: name.into(), pass, detail });
}

fn compare(got: &[u32], want: impl Fn(usize) -> u32) -> Result<(), String> {
    for (i, &g) in got.iter().enumerate() {
        let w = want(i);
        if g != w {
            return Err(format!("word {i}: got {g:#010x}, want {w:#010x}"));
        }
    }
    Ok(())
}

// =============================================================================================
// Candidate: windows <= maxBufferSize, memory Vulkan allocates.

fn windows(ctx: &Ctx, t: &Tools, results: &mut Vec<Outcome>) {
    println!();
    println!("== WINDOWS: the title space as windows no larger than maxBufferSize");
    let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m4);
    unsafe { ctx.instance.get_physical_device_properties2(ctx.pdev, &mut p2) };
    // The largest power of two within maxBufferSize: a title address splits into window and offset by shift.
    let size = 1u64 << (63 - m4.max_buffer_size.leading_zeros());
    let count = (1u64 << TITLE_ADDRESS_BITS) / size;
    let flags = vk::BufferCreateFlags::SPARSE_BINDING
        | vk::BufferCreateFlags::SPARSE_RESIDENCY
        | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY
        | if ctx.aliased { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() };

    // ---- W0: make them, each at its asked address.
    let name = "W0 windows at fixed back-to-back addresses";
    step(name);
    let t0 = Instant::now();
    let mut w = Windows { size, bufs: Vec::new(), flags };
    let mut made = Ok(());
    for k in 0..count {
        let want = BIAS + k * size;
        let mut cap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(want);
        let ci = vk::BufferCreateInfo::default().size(size).usage(title_usage()).flags(flags).push_next(&mut cap);
        match unsafe { ctx.device.create_buffer(&ci, None) } {
            Ok(b) => {
                let da = unsafe { ctx.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b)) };
                w.bufs.push((b, da));
                if da != want {
                    made = Err(format!("window {k}: asked {want:#x}, got {da:#x}"));
                    break;
                }
            }
            Err(e) => {
                made = Err(format!("window {k} at {want:#x}: {e}"));
                break;
            }
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let ok = made.is_ok();
    outcome(
        results,
        name,
        made.map(|_| format!("{count} windows of {} MiB from {BIAS:#x} to {:#x}, contiguous, made in {ms:.2} ms (maxBufferSize {:#x})", size / MIB, BIAS + count * size, m4.max_buffer_size)),
    );
    if !ok {
        w.destroy(ctx);
        return;
    }
    let req = unsafe { ctx.device.get_buffer_memory_requirements(w.bufs[0].0) };
    let page = req.alignment.max(64 * KIB);
    let host_ty = ctx.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::DEVICE_LOCAL);
    let vram_ty = ctx.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::HOST_VISIBLE);
    let bar_ty = ctx.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::empty());
    println!("window page {page:#x}, memory types {:#x}: host {host_ty:?} vram {vram_ty:?} bar {bar_ty:?}", req.memory_type_bits);
    let Some(host_ty) = host_ty else {
        outcome(results, "W* host memory", Err("no host-visible coherent type in the windows' memory types".into()));
        w.destroy(ctx);
        return;
    };
    let result = match ctx.host_buffer(4 * MIB) {
        Ok(b) => b,
        Err(e) => {
            outcome(results, "W* result buffer", Err(e));
            w.destroy(ctx);
            return;
        }
    };
    let addrs_before: Vec<u64> = w.bufs.iter().map(|b| b.1).collect();

    // Host memory around the first window boundary: title [S - 128K, S + 128K).
    let span = 256 * KIB;
    let edge = size;
    let a0 = edge - span / 2;
    let host = ctx.alloc(span, host_ty, true);
    let host = match host {
        Ok(m) => m,
        Err(e) => {
            outcome(results, "W* host memory", Err(e));
            w.destroy(ctx);
            return;
        }
    };
    let hptr = unsafe { ctx.device.map_memory(host, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.unwrap() as *mut u32;
    let hwords = unsafe { std::slice::from_raw_parts_mut(hptr, (span / 4) as usize) };
    for (i, x) in hwords.iter_mut().enumerate() {
        *x = pattern(1, i as u64);
    }

    // ---- W1: by-address loads across the boundary.
    let name = "W1 by-address loads across a window boundary";
    step(name);
    let r = (|| {
        ctx.bind(&w.binds(a0, span, host, 0))?;
        result.words()[..(span / 4) as usize].fill(0);
        t.peek(ctx, w.addr(a0), result.addr, (span / 4) as u32)?;
        compare(&result.words()[..(span / 4) as usize], |i| pattern(1, i as u64))?;
        Ok(format!("{} words read at {:#x}..{:#x} (two windows, one pointer) equal the CPU's", span / 4, w.addr(a0), w.addr(a0 + span)))
    })();
    outcome(results, name, r);

    // ---- W2: copies across the boundary, cut into one region per window.
    let name = "W2 copies across a window boundary (one region per window)";
    step(name);
    let r = (|| {
        result.words()[..(span / 4) as usize].fill(0);
        let parts = w.binds(a0, span, host, 0);
        ctx.run(|cb| unsafe {
            let mut dst = 0;
            for (b, m) in &parts {
                ctx.device.cmd_copy_buffer(cb, *b, result.buffer, &[vk::BufferCopy::default().src_offset(m.resource_offset).dst_offset(dst).size(m.size)]);
                dst += m.size;
            }
            ctx.barrier(cb);
        })?;
        compare(&result.words()[..(span / 4) as usize], |i| pattern(1, i as u64))?;
        // And into the windows: from the result buffer back over the boundary, read by the CPU.
        for (i, x) in result.words()[..(span / 4) as usize].iter_mut().enumerate() {
            *x = pattern(2, i as u64);
        }
        ctx.run(|cb| unsafe {
            let mut src = 0;
            for (b, m) in &parts {
                ctx.device.cmd_copy_buffer(cb, result.buffer, *b, &[vk::BufferCopy::default().src_offset(src).dst_offset(m.resource_offset).size(m.size)]);
                src += m.size;
            }
            ctx.barrier(cb);
        })?;
        compare(hwords, |i| pattern(2, i as u64))?;
        Ok(format!("out of and into the windows, {} regions, {} bytes", parts.len(), span))
    })();
    outcome(results, name, r);

    // ---- W3: indexed draws whose index and vertex ranges cross the boundary, through a seam buffer.
    let name = "W3 index and vertex bindings across a boundary (seam buffer)";
    step(name);
    let r = seam_draws(ctx, t, &w, host, hwords, a0, span, &result);
    outcome(results, name, r);

    // ---- W4: the same page at two title addresses in two windows (a GPU alias).
    let name = "W4 one page at two title addresses (GPU alias)";
    step(name);
    let r = (|| {
        let mem = ctx.alloc(page, host_ty, true)?;
        let ptr = unsafe { ctx.device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(|e| format!("{e}"))? as *mut u32;
        let words = unsafe { std::slice::from_raw_parts_mut(ptr, (page / 4) as usize) };
        let x = (3 % count) * size + 5 * page;
        let y = (7 % count) * size + 9 * page;
        let mut binds = w.binds(x, page, mem, 0);
        binds.extend(w.binds(y, page, mem, 0));
        ctx.bind(&binds)?;
        let n = (page / 4) as u32;
        t.poke(ctx, w.addr(x), n, 0x4000_0000)?;
        result.words()[..n as usize].fill(0);
        t.peek(ctx, w.addr(y), result.addr, n)?;
        compare(&result.words()[..n as usize], |i| 0x4000_0000 + i as u32)?;
        compare(words, |i| 0x4000_0000 + i as u32).map_err(|e| format!("CPU view: {e}"))?;
        ctx.bind(&[w.unbinds(x, page), w.unbinds(y, page)].concat())?;
        unsafe { ctx.device.free_memory(mem, None) };
        Ok(format!("written at {:#x}, read at {:#x} and by the CPU; sparseResidencyAliased={}", w.addr(x), w.addr(y), ctx.aliased))
    })();
    outcome(results, name, r);

    // ---- W5: remap a title page to other memory and away; its address does not move.
    let name = "W5 remap: same address, new page, then unbound";
    step(name);
    let r = (|| {
        let m1 = ctx.alloc(page, host_ty, true)?;
        let m2 = ctx.alloc(page, host_ty, true)?;
        for (m, tag) in [(m1, 5u32), (m2, 6u32)] {
            let p = unsafe { ctx.device.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(|e| format!("{e}"))? as *mut u32;
            for i in 0..(page / 4) as usize {
                unsafe { *p.add(i) = pattern(tag, i as u64) };
            }
        }
        let z = (5 % count) * size + 3 * page;
        let n = (page / 4) as u32;
        let before = unsafe { ctx.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(w.at(z).0)) };
        ctx.bind(&w.binds(z, page, m1, 0))?;
        t.peek(ctx, w.addr(z), result.addr, n)?;
        compare(&result.words()[..n as usize], |i| pattern(5, i as u64)).map_err(|e| format!("first page: {e}"))?;
        ctx.bind(&w.binds(z, page, m2, 0))?;
        t.peek(ctx, w.addr(z), result.addr, n)?;
        compare(&result.words()[..n as usize], |i| pattern(6, i as u64)).map_err(|e| format!("after the remap: {e}"))?;
        ctx.bind(&w.unbinds(z, page))?;
        result.words()[..n as usize].fill(0xdead_beef);
        t.peek(ctx, w.addr(z), result.addr, n)?;
        let strict = ctx.props.sparse_properties.residency_non_resident_strict == vk::TRUE;
        let unbound_zero = result.words()[..n as usize].iter().all(|&x| x == 0);
        let after = unsafe { ctx.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(w.at(z).0)) };
        unsafe {
            ctx.device.free_memory(m1, None);
            ctx.device.free_memory(m2, None);
        }
        if before != after {
            return Err(format!("window address moved: {before:#x} -> {after:#x}"));
        }
        if strict && !unbound_zero {
            return Err("unbound page did not read 0 (residencyNonResidentStrict)".into());
        }
        Ok(format!("{:#x}: page A, then page B, then unbound (reads 0: {unbound_zero}); window address unchanged", w.addr(z)))
    })();
    outcome(results, name, r);

    // ---- W6: CPU/GPU coherence of each memory kind bound in a window.
    for (kind, ty) in [("host (system RAM)", Some(host_ty)), ("BAR (VRAM, host-visible)", bar_ty), ("VRAM (device-local only)", vram_ty)] {
        let name = format!("W6 coherence, {kind}");
        step(&name);
        let r = (|| {
            let Some(ty) = ty else { return Err(format!("SKIP no {kind} type in the windows' memory types")) };
            let mem = ctx.alloc(page, ty, true)?;
            let visible = ctx.mem_props.memory_types[ty as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
            let z = (9 % count) * size + 11 * page;
            let n = (page / 4) as u32;
            ctx.bind(&w.binds(z, page, mem, 0))?;
            let mut detail = String::new();
            if visible {
                let p = unsafe { ctx.device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }.map_err(|e| format!("{e}"))? as *mut u32;
                let words = unsafe { std::slice::from_raw_parts_mut(p, n as usize) };
                for (i, x) in words.iter_mut().enumerate() {
                    *x = pattern(7, i as u64);
                }
                t.peek(ctx, w.addr(z), result.addr, n)?;
                compare(&result.words()[..n as usize], |i| pattern(7, i as u64)).map_err(|e| format!("CPU write -> GPU read: {e}"))?;
                t.poke(ctx, w.addr(z), n, 0x7000_0000)?;
                compare(words, |i| 0x7000_0000 + i as u32).map_err(|e| format!("GPU write -> CPU read: {e}"))?;
                detail.push_str("CPU write -> GPU read through the window, GPU write -> CPU read: equal");
            } else {
                t.poke(ctx, w.addr(z), n, 0x7100_0000)?;
                t.peek(ctx, w.addr(z), result.addr, n)?;
                compare(&result.words()[..n as usize], |i| 0x7100_0000 + i as u32)?;
                detail.push_str("GPU write -> GPU read through the window: equal (no CPU view)");
            }
            ctx.bind(&w.unbinds(z, page))?;
            unsafe { ctx.device.free_memory(mem, None) };
            Ok(detail)
        })();
        outcome(results, &name, r);
    }

    // ---- W7: cost of binds spread over many windows against binds in one.
    let name = "W7 bind cost: 4096 pages in one window vs spread over all windows";
    step(name);
    let r = (|| {
        let Some(ty) = vram_ty.or(bar_ty) else { return Err("SKIP no VRAM type".into()) };
        let pages = 4096u64;
        let mem = ctx.alloc(pages * page, ty, true)?;
        let one: Vec<_> = (0..pages).flat_map(|i| w.binds((11 % count) * size + 2 * i * page, page, mem, i * page)).collect();
        let spread: Vec<_> = (0..pages).flat_map(|i| w.binds((i % count) * size + (2 * (i / count) + 64) * page, page, mem, i * page)).collect();
        let time = |b: &[(vk::Buffer, vk::SparseMemoryBind)]| -> Result<f64, String> {
            let s = Instant::now();
            ctx.bind(b)?;
            Ok(s.elapsed().as_secs_f64() * 1e3)
        };
        let unb = |b: &[(vk::Buffer, vk::SparseMemoryBind)]| -> Vec<(vk::Buffer, vk::SparseMemoryBind)> { b.iter().map(|(x, m)| (*x, sparse_bind(m.resource_offset, m.size, vk::DeviceMemory::null(), 0))).collect() };
        let mut v = Vec::new();
        for _ in 0..3 {
            let a = time(&one)?;
            let au = time(&unb(&one))?;
            let b = time(&spread)?;
            let bu = time(&unb(&spread))?;
            v.push((a, au, b, bu));
        }
        unsafe { ctx.device.free_memory(mem, None) };
        let best = |f: fn(&(f64, f64, f64, f64)) -> f64| v.iter().map(f).fold(f64::MAX, f64::min);
        Ok(format!(
            "bind+wait one window {:.2} ms, unbind {:.2} ms; spread over {count} windows {:.2} ms, unbind {:.2} ms (best of 3)",
            best(|x| x.0),
            best(|x| x.1),
            best(|x| x.2),
            best(|x| x.3)
        ))
    })();
    outcome(results, name, r);

    // ---- W8: read bandwidth across a boundary against inside one window.
    let name = "W8 stream bandwidth: across a boundary vs inside one window";
    step(name);
    let r = (|| {
        let Some(ty) = vram_ty.or(bar_ty) else { return Err("SKIP no VRAM type".into()) };
        let bytes = 256 * MIB;
        let mem = ctx.alloc(bytes, ty, true)?;
        let mid = (count / 2) * size;
        let across = mid - bytes / 2;
        let inside = (13 % count) * size + 64 * MIB;
        ctx.bind(&[w.binds(across, bytes, mem, 0), w.binds(inside, bytes, mem, 0)].concat())?;
        let sink = result.addr;
        let ta = t.stream(ctx, w.addr(across), bytes, sink, 5)?;
        let ti = t.stream(ctx, w.addr(inside), bytes, sink, 5)?;
        let host_mem = ctx.alloc(64 * MIB, host_ty, true)?;
        let hz = (17 % count) * size;
        ctx.bind(&w.binds(hz, 64 * MIB, host_mem, 0))?;
        let th = t.stream(ctx, w.addr(hz), 64 * MIB, sink, 5)?;
        ctx.bind(&[w.unbinds(across, bytes), w.unbinds(inside, bytes), w.unbinds(hz, 64 * MIB)].concat())?;
        unsafe {
            ctx.device.free_memory(mem, None);
            ctx.device.free_memory(host_mem, None);
        }
        let gbs = |b: u64, ns: f64| b as f64 / ns;
        Ok(format!(
            "VRAM 256 MiB across windows {}/{}: {:.1} GB/s; inside one window: {:.1} GB/s; host memory 64 MiB: {:.1} GB/s",
            count / 2 - 1,
            count / 2,
            gbs(bytes, ta),
            gbs(bytes, ti),
            gbs(64 * MIB, th)
        ))
    })();
    outcome(results, name, r);

    // ---- W9: window addresses after every bind and remap above.
    let name = "W9 window addresses stable through binds and remaps";
    step(name);
    let after: Vec<u64> = w.bufs.iter().map(|b| unsafe { ctx.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.0)) }).collect();
    let r = if after == addrs_before { Ok(format!("{count} windows, addresses unchanged")) } else { Err("a window address changed".into()) };
    outcome(results, name, r);

    let _ = ctx.bind(&w.unbinds(a0, span));
    unsafe { ctx.device.free_memory(host, None) };
    ctx.free_host_buffer(result);
    let _ = w.flags;
    w.destroy(ctx);
}

/// Two indexed point draws over title memory around the boundary at `a0 + span / 2`, bound through
/// a seam buffer: one sparse buffer of one window's size centred on the boundary, bound to the same
/// pages. Draw A's index range crosses the boundary, draw B's vertex range does.
#[allow(clippy::too_many_arguments)]
fn seam_draws(ctx: &Ctx, t: &Tools, w: &Windows, host: vk::DeviceMemory, hwords: &mut [u32], a0: u64, span: u64, result: &HostBuf) -> Result<String, String> {
    let edge = a0 + span / 2;
    let seam_base = edge - w.size / 2;
    let mut fl = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
    if ctx.aliased {
        fl |= vk::BufferCreateFlags::SPARSE_ALIASED;
    }
    let seam = unsafe { ctx.device.create_buffer(&vk::BufferCreateInfo::default().size(w.size).usage(title_usage()).flags(fl), None) }.map_err(|e| format!("seam buffer: {e}"))?;
    let res = (|| {
        ctx.bind(&[(seam, sparse_bind(a0 - seam_base, span, host, 0))])?;
        let m: u64 = 4096;
        let perm = |j: u64| ((j * 2_654_435_761) % m) as u32;
        // Title layout in [a0, a0 + span): draw A: indices over the edge, vertices below.
        // Draw B: vertices over the edge, indices below. Word index in `hwords` = (title - a0) / 4.
        let idx_a = edge - m * 2; // m u32 indices: [edge - 8K, edge + 8K)
        let vtx_a = a0; // [a0, a0 + 16K)
        let vtx_b = edge - m * 2; // reuse after draw A
        let idx_b = a0 + 32 * KIB;
        let wi = |a: u64| ((a - a0) / 4) as usize;
        let mut draw = |idx: u64, vtx: u64, tag: u32| -> Result<(), String> {
            for j in 0..m {
                hwords[wi(idx) + j as usize] = perm(j);
            }
            for v in 0..m {
                hwords[wi(vtx) + v as usize] = pattern(tag, v);
            }
            result.words()[..m as usize].fill(0);
            ctx.run(|cb| unsafe {
                let area = vk::Rect2D::default().extent(vk::Extent2D { width: 1, height: 1 });
                ctx.device.cmd_begin_rendering(cb, &vk::RenderingInfo::default().render_area(area).layer_count(1));
                ctx.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, t.fetch);
                t.push(ctx, cb, result.addr, 0, 0, 0);
                ctx.device.cmd_bind_vertex_buffers(cb, 0, &[seam], &[vtx - seam_base]);
                ctx.device.cmd_bind_index_buffer(cb, seam, idx - seam_base, vk::IndexType::UINT32);
                ctx.device.cmd_draw_indexed(cb, m as u32, 1, 0, 0, 0);
                ctx.device.cmd_end_rendering(cb);
                ctx.barrier(cb);
            })?;
            compare(&result.words()[..m as usize], |v| pattern(tag, v as u64))
        };
        draw(idx_a, vtx_a, 3).map_err(|e| format!("draw A (indices across the edge): {e}"))?;
        draw(idx_b, vtx_b, 4).map_err(|e| format!("draw B (vertices across the edge): {e}"))?;
        // The windows still read what the draws read: one page, two buffers.
        t.peek(ctx, w.addr(idx_a), result.addr, m as u32)?;
        compare(&result.words()[..m as usize], |v| pattern(4, v as u64)).map_err(|e| format!("window view after the seam draws: {e}"))?;
        Ok(format!("{m} indices over the edge and {m} vertices over the edge fetched through one seam buffer of {} MiB; the windows see the same pages", w.size / MIB))
    })();
    let _ = ctx.bind(&[(seam, sparse_bind(a0 - seam_base, span, vk::DeviceMemory::null(), 0))]);
    unsafe { ctx.device.destroy_buffer(seam, None) };
    res
}

// =============================================================================================
// Baseline: today's model (host memory imported, sparse-bound), to file its validation messages.

#[cfg(windows)]
fn current(ctx: &Ctx, t: &Tools, results: &mut Vec<Outcome>) {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::*;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    println!();
    println!("== CURRENT: a section view imported as host memory, sparse-bound (today's umem)");
    let Some(hp) = &ctx.host_ptr else {
        outcome(results, "C* host import", Err("SKIP VK_EXT_external_memory_host absent".into()));
        return;
    };
    let size = 64 * MIB;
    let result = match ctx.host_buffer(size.min(4 * MIB)) {
        Ok(b) => b,
        Err(e) => {
            outcome(results, "C* result buffer", Err(e));
            return;
        }
    };
    unsafe {
        let sec = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, size as u32, std::ptr::null());
        let v1 = MapViewOfFile3(sec, GetCurrentProcess(), std::ptr::null(), 0, size as usize, 0, PAGE_READWRITE, std::ptr::null_mut(), 0);
        let v2 = MapViewOfFile3(sec, GetCurrentProcess(), std::ptr::null(), 0, size as usize, 0, PAGE_READWRITE, std::ptr::null_mut(), 0);
        let (p1, p2) = (v1.Value as *mut u32, v2.Value as *mut u32);
        // C1 on the CPU: one section page at two addresses.
        *p2 = 0x1234_5678;
        let cpu_alias = *p1 == 0x1234_5678;

        let name = "C1 host import of a section view";
        step(name);
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        let _ = (hp.fp().get_memory_host_pointer_properties_ext)(ctx.device.handle(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, v1.Value, &mut props);
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT).host_pointer(v1.Value);
        let ty = props.memory_type_bits.trailing_zeros();
        let mem = ctx.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut imp).push_next(&mut flags_info), None);
        let mem = match mem {
            Ok(m) => {
                outcome(results, name, Ok(format!("imported as type {ty} (types {:#x}); CPU alias of the section: {cpu_alias}", props.memory_type_bits)));
                m
            }
            Err(e) => {
                outcome(results, name, Err(format!("{e}")));
                return;
            }
        };

        for (label, wsize, base) in [("16 GiB window (today)", 16 * GIB, BIAS + 0x300_0000_0000), ("2 GiB window", 2 * GIB, BIAS + 0x340_0000_0000)] {
            let name = format!("C2 host memory sparse-bound into a {label}");
            step(&name);
            let r = (|| {
                let mut cap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(base);
                let fl = vk::BufferCreateFlags::SPARSE_BINDING
                    | vk::BufferCreateFlags::SPARSE_RESIDENCY
                    | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY
                    | if ctx.aliased { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() };
                let win = ctx
                    .device
                    .create_buffer(&vk::BufferCreateInfo::default().size(wsize).usage(title_usage()).flags(fl).push_next(&mut cap), None)
                    .map_err(|e| format!("window: {e}"))?;
                let da = ctx.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(win));
                let off = GIB;
                let r = (|| {
                    ctx.bind(&[(win, sparse_bind(off, size, mem, 0))])?;
                    let n = (4 * MIB / 4) as u32;
                    // CPU writes through the second view, the GPU reads through the window.
                    for i in 0..n as usize {
                        *p2.add(i) = pattern(9, i as u64);
                    }
                    t.peek(ctx, da + off, result.addr, n)?;
                    compare(&result.words()[..n as usize], |i| pattern(9, i as u64)).map_err(|e| format!("CPU (alias view) -> GPU: {e}"))?;
                    // The GPU writes through the window, the CPU reads through the first view.
                    t.poke(ctx, da + off, n, 0x5000_0000)?;
                    let got = std::slice::from_raw_parts(p1, n as usize);
                    compare(got, |i| 0x5000_0000 + i as u32).map_err(|e| format!("GPU -> CPU (first view): {e}"))?;
                    Ok(format!("window at {da:#x}: CPU alias -> GPU and GPU -> CPU equal (works on this driver; see the validation messages)"))
                })();
                let _ = ctx.bind(&[(win, sparse_bind(off, size, vk::DeviceMemory::null(), 0))]);
                ctx.device.destroy_buffer(win, None);
                r
            })();
            outcome(results, &name, r);
        }
        ctx.device.free_memory(mem, None);
        UnmapViewOfFile(v1);
        UnmapViewOfFile(v2);
        CloseHandle(sec);
    }
    ctx.free_host_buffer(result);
}

#[cfg(not(windows))]
fn current(_ctx: &Ctx, _t: &Tools, results: &mut Vec<Outcome>) {
    outcome(results, "C* current model", Err("SKIP Windows only".into()));
}

// =============================================================================================
// Bind cost by window size: the same binds into a 16 GiB window (today) and a 2 GiB one.

fn cost(ctx: &Ctx, results: &mut Vec<Outcome>) {
    println!();
    println!("== COST: sparse bind cost by window size (VRAM pages, Vulkan-allocated)");
    let page = 64 * KIB;
    let fl = vk::BufferCreateFlags::SPARSE_BINDING
        | vk::BufferCreateFlags::SPARSE_RESIDENCY
        | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY
        | if ctx.aliased { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() };
    let vram = |bits: u32| ctx.mem_type(bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::HOST_VISIBLE);
    // 4096 timed pages (every other page of the first 512 MiB) and 8192 background pages
    // (every other page of 1 GiB: the next GiB of the 16 GiB window, the 2 GiB window's second half).
    let timed = 4096u64;
    let background = 8192u64;
    let mut lines = Vec::new();
    for (label, wsize, base) in [("16 GiB window (today, size beyond maxBufferSize)", 16 * GIB, BIAS + 0x380_0000_0000), ("2 GiB window", 2 * GIB, BIAS + 0x3c0_0000_0000)] {
        let name = format!("K1 bind cost, {label}");
        step(&name);
        let r = (|| -> Result<String, String> {
            let mut cap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(base);
            let win = unsafe { ctx.device.create_buffer(&vk::BufferCreateInfo::default().size(wsize).usage(title_usage()).flags(fl).push_next(&mut cap), None) }
                .map_err(|e| format!("window: {e}"))?;
            let req = unsafe { ctx.device.get_buffer_memory_requirements(win) };
            let ty = vram(req.memory_type_bits).ok_or("no VRAM type")?;
            let mem = ctx.alloc((timed + background) * page, ty, true)?;
            let bg_base = if wsize > 2 * GIB { 512 * MIB } else { GIB };
            let timed_binds: Vec<_> = (0..timed).map(|i| (win, sparse_bind(2 * i * page, page, mem, i * page))).collect();
            let timed_unbinds: Vec<_> = (0..timed).map(|i| (win, sparse_bind(2 * i * page, page, vk::DeviceMemory::null(), 0))).collect();
            let bg: Vec<_> = (0..background).map(|i| (win, sparse_bind(bg_base + 2 * i * page, page, mem, (timed + i) * page))).collect();
            let time = |b: &[(vk::Buffer, vk::SparseMemoryBind)]| -> Result<f64, String> {
                let s = Instant::now();
                ctx.bind(b)?;
                Ok(s.elapsed().as_secs_f64() * 1e3)
            };
            let mut best = [f64::MAX; 4];
            for _ in 0..3 {
                best[0] = best[0].min(time(&timed_binds)?);
                best[1] = best[1].min(time(&timed_unbinds)?);
            }
            ctx.bind(&bg)?;
            for _ in 0..3 {
                best[2] = best[2].min(time(&timed_binds)?);
                best[3] = best[3].min(time(&timed_unbinds)?);
            }
            let bg_un: Vec<_> = bg.iter().map(|(b, m)| (*b, sparse_bind(m.resource_offset, m.size, vk::DeviceMemory::null(), 0))).collect();
            ctx.bind(&bg_un)?;
            unsafe {
                ctx.device.free_memory(mem, None);
                ctx.device.destroy_buffer(win, None);
            }
            Ok(format!(
                "{timed} single-page binds: empty window bind {:.2} ms / unbind {:.2} ms; with {background} ranges bound: bind {:.2} ms / unbind {:.2} ms (best of 3, bind+wait)",
                best[0], best[1], best[2], best[3]
            ))
        })();
        if let Ok(d) = &r {
            lines.push(format!("{label}: {d}"));
        }
        outcome(results, &name, r);
    }
}

/// K2: one flush of N binds, by window size and with a seam mirroring the range.
fn batches(ctx: &Ctx, results: &mut Vec<Outcome>) {
    println!();
    println!("== K2: bind cost per flush, real batch sizes");
    let page = 64 * KIB;
    let fl = vk::BufferCreateFlags::SPARSE_BINDING
        | vk::BufferCreateFlags::SPARSE_RESIDENCY
        | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY
        | if ctx.aliased { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() };
    let name = "K2 bind+wait per flush: 16 GiB window, 2 GiB window, 2 GiB window + seam";
    step(name);
    let r = (|| -> Result<String, String> {
        let make = |size: u64, at: u64| -> Result<vk::Buffer, String> {
            let mut cap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(at);
            unsafe { ctx.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(title_usage()).flags(fl).push_next(&mut cap), None) }.map_err(|e| format!("{e}"))
        };
        let w16 = make(16 * GIB, BIAS + 0x400_0000_0000)?;
        let w2 = make(2 * GIB, BIAS + 0x440_0000_0000)?;
        let seam = make(2 * GIB, BIAS + 0x480_0000_0000)?;
        let req = unsafe { ctx.device.get_buffer_memory_requirements(w2) };
        let ty = ctx.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::HOST_VISIBLE).ok_or("no VRAM type")?;
        // 8192 background pages: every other page of 1 GiB (the 2 GiB windows' upper half).
        let background = 8192u64;
        // 1 GiB of background pages + 512 MiB for the timed binds (within maxMemoryAllocationSize).
        let mem = ctx.alloc(background * page + 512 * MIB, ty, true)?;
        // Title-like background: every other page of 2 GiB of the 16 GiB window, of the 2 GiB windows' upper half.
        let bg = |b: vk::Buffer, base: u64| -> Vec<(vk::Buffer, vk::SparseMemoryBind)> { (0..background).map(|i| (b, sparse_bind(base + 2 * i * page, page, mem, i * page))).collect() };
        ctx.bind(&bg(w16, 4 * GIB))?;
        ctx.bind(&bg(w2, GIB))?;
        ctx.bind(&bg(seam, GIB))?;
        let moff0 = background * page;
        let mut lines = Vec::new();
        for (what, len) in [("64 KiB pages", page), ("4 MiB extents", 4 * MIB)] {
            for n in [1u64, 16, 128, 1024] {
                // Every bind of a flush on its own range (stride 2*len within the lower 1 GiB).
                if 2 * n * len > GIB || n * len > 512 * MIB { continue; }
                // Binds at stride 2*len in the lower half (below the background), then their unbinds.
                let set = |b: vk::Buffer, m: vk::DeviceMemory| -> Vec<(vk::Buffer, vk::SparseMemoryBind)> {
                    (0..n).map(|i| (b, sparse_bind(2 * i * len, len, m, if m == vk::DeviceMemory::null() { 0 } else { moff0 + i * len }))).collect()
                };
                let time = |b: &[(vk::Buffer, vk::SparseMemoryBind)]| -> Result<f64, String> {
                    let s = Instant::now();
                    ctx.bind(b)?;
                    Ok(s.elapsed().as_secs_f64() * 1e3)
                };
                let mut best = [f64::MAX; 6];
                for _ in 0..3 {
                    best[0] = best[0].min(time(&set(w16, mem))?);
                    best[1] = best[1].min(time(&set(w16, vk::DeviceMemory::null()))?);
                    best[2] = best[2].min(time(&set(w2, mem))?);
                    best[3] = best[3].min(time(&set(w2, vk::DeviceMemory::null()))?);
                    // The same binds into the window and its seam, in one flush (umem mirrors them).
                    best[4] = best[4].min(time(&[set(w2, mem), set(seam, mem)].concat())?);
                    best[5] = best[5].min(time(&[set(w2, vk::DeviceMemory::null()), set(seam, vk::DeviceMemory::null())].concat())?);
                }
                let l = format!(
                    "{n:5} x {what}: 16 GiB {:.2}/{:.2} ms, 2 GiB {:.2}/{:.2} ms, 2 GiB + seam {:.2}/{:.2} ms (bind/unbind)",
                    best[0], best[1], best[2], best[3], best[4], best[5]
                );
                println!("    {l}");
                lines.push(l);
            }
        }
        let un = |b: vk::Buffer, base: u64| -> Vec<(vk::Buffer, vk::SparseMemoryBind)> { (0..background).map(|i| (b, sparse_bind(base + 2 * i * page, page, vk::DeviceMemory::null(), 0))).collect() };
        ctx.bind(&[un(w16, 4 * GIB), un(w2, GIB), un(seam, GIB)].concat())?;
        unsafe {
            ctx.device.free_memory(mem, None);
            for b in [w16, w2, seam] {
                ctx.device.destroy_buffer(b, None);
            }
        }
        Ok(format!("{} batch rows (listed above), best of 3, each window holding {background} ranges", lines.len()))
    })();
    outcome(results, name, r);
}

/// K3: what the windows and seams cost in device memory (VK_EXT_memory_budget).
fn budget(ctx: &Ctx, results: &mut Vec<Outcome>) {
    println!();
    println!("== K3: heap budget and use around the windows, seams and binds");
    let name = "K3 VRAM budget: 64 windows + 8 seams + 256 MiB bound";
    step(name);
    let r = (|| -> Result<String, String> {
        if !has(&ctx.dev_exts, ash::ext::memory_budget::NAME) {
            return Err("SKIP VK_EXT_memory_budget absent".into());
        }
        let read = || {
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            unsafe { ctx.instance.get_physical_device_memory_properties2(ctx.pdev, &mut p) };
            let n = ctx.mem_props.memory_heap_count as usize;
            (0..n).map(|h| (b.heap_budget[h], b.heap_usage[h])).collect::<Vec<_>>()
        };
        let show = |label: &str, v: &[(u64, u64)]| {
            let s: Vec<String> = v.iter().enumerate().map(|(h, (b, u))| format!("heap {h}: used {} MiB of {} MiB", u / MIB, b / MIB)).collect();
            println!("    {label}: {}", s.join("; "));
        };
        let before = read();
        show("before", &before);
        let fl = vk::BufferCreateFlags::SPARSE_BINDING
            | vk::BufferCreateFlags::SPARSE_RESIDENCY
            | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY
            | if ctx.aliased { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() };
        let mut bufs = Vec::new();
        for k in 0..72u64 {
            // 64 windows, then 8 seams in their own region.
            let at = if k < 64 { BIAS + 0x500_0000_0000 + k * 2 * GIB } else { 0x1000_0000_0000 + (k - 64) * 2 * GIB };
            let mut cap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(at);
            let b = unsafe { ctx.device.create_buffer(&vk::BufferCreateInfo::default().size(2 * GIB).usage(title_usage()).flags(fl).push_next(&mut cap), None) }.map_err(|e| format!("buffer {k}: {e}"))?;
            bufs.push(b);
        }
        let made = read();
        show("64 windows + 8 seams made", &made);
        let req = unsafe { ctx.device.get_buffer_memory_requirements(bufs[0]) };
        let ty = ctx.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::HOST_VISIBLE).ok_or("no VRAM type")?;
        let mem = ctx.alloc(256 * MIB, ty, true)?;
        let allocated = read();
        show("256 MiB VRAM allocated", &allocated);
        // The same 256 MiB bound in a window and in the seam over it: one memory, two views.
        ctx.bind(&[(bufs[3], sparse_bind(0, 256 * MIB, mem, 0)), (bufs[64], sparse_bind(0, 256 * MIB, mem, 0))])?;
        let bound = read();
        show("bound in a window and a seam", &bound);
        ctx.bind(&[(bufs[3], sparse_bind(0, 256 * MIB, vk::DeviceMemory::null(), 0)), (bufs[64], sparse_bind(0, 256 * MIB, vk::DeviceMemory::null(), 0))])?;
        unsafe {
            ctx.device.free_memory(mem, None);
            for b in bufs {
                ctx.device.destroy_buffer(b, None);
            }
        }
        let vram = (0..ctx.mem_props.memory_heap_count as usize).find(|&h| ctx.mem_props.memory_heaps[h].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).unwrap_or(0);
        let d = |a: &[(u64, u64)], b: &[(u64, u64)]| b[vram].1 as i64 - a[vram].1 as i64;
        Ok(format!(
            "VRAM heap use: +{} MiB for 72 sparse buffers of 2 GiB (page tables), +{} MiB for the 256 MiB allocation, +{} MiB for binding it twice",
            d(&before, &made) / MIB as i64,
            d(&made, &allocated) / MIB as i64,
            d(&allocated, &bound) / MIB as i64
        ))
    })();
    outcome(results, name, r);
}

/// K4-K7: what a sparse bind's cost depends on.
fn structure(ctx: &Ctx, results: &mut Vec<Outcome>) {
    println!();
    println!("== K4-K7: the structure of the bind cost");
    let page = 64 * KIB;
    let fl = vk::BufferCreateFlags::SPARSE_BINDING
        | vk::BufferCreateFlags::SPARSE_RESIDENCY
        | if ctx.aliased { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() };
    let make = |size: u64| -> Result<vk::Buffer, String> {
        unsafe { ctx.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(title_usage()).flags(fl), None) }.map_err(|e| format!("{e}"))
    };
    let ty = |b: vk::Buffer| -> Result<u32, String> {
        let req = unsafe { ctx.device.get_buffer_memory_requirements(b) };
        ctx.mem_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::HOST_VISIBLE).ok_or("no VRAM type".to_string())
    };
    let time = |b: &[(vk::Buffer, vk::SparseMemoryBind)]| -> Result<f64, String> {
        let s = Instant::now();
        ctx.bind(b)?;
        Ok(s.elapsed().as_secs_f64() * 1e3)
    };
    let unbinds = |b: &[(vk::Buffer, vk::SparseMemoryBind)]| -> Vec<(vk::Buffer, vk::SparseMemoryBind)> { b.iter().map(|(x, m)| (*x, sparse_bind(m.resource_offset, m.size, vk::DeviceMemory::null(), 0))).collect() };
    // Single pages at stride 2 from `base` (within the buffer).
    let pages = |b: vk::Buffer, base: u64, n: u64, mem: vk::DeviceMemory, moff: u64| -> Vec<(vk::Buffer, vk::SparseMemoryBind)> { (0..n).map(|i| (b, sparse_bind(base + 2 * i * page, page, mem, moff + i * page))).collect() };
    // 256 timed single-page binds + their unbinds, best of 3, ms per bind (bind and unbind each).
    let probe = |b: vk::Buffer, mem: vk::DeviceMemory, moff: u64| -> Result<(f64, f64), String> {
        let set = pages(b, 0, 256, mem, moff);
        let (mut bi, mut un) = (f64::MAX, f64::MAX);
        for _ in 0..3 {
            bi = bi.min(time(&set)?);
            un = un.min(time(&unbinds(&set))?);
        }
        Ok((bi / 256.0, un / 256.0))
    };

    // K4: ranges bound in the target buffer, and in another buffer.
    let name = "K4 ms per bind against ranges bound in the target buffer / another buffer";
    step(name);
    let r = (|| -> Result<String, String> {
        let (a, b) = (make(2 * GIB)?, make(2 * GIB)?);
        let mem = ctx.alloc(8192 * page + 256 * page, ty(a)?, true)?;
        let timed_off = 8192 * page;
        let mut rows = Vec::new();
        for n in [0u64, 512, 2048, 8192] {
            let bg = pages(a, GIB, n, mem, 0);
            if n > 0 { ctx.bind(&bg)?; }
            let (ta, ua) = probe(a, mem, timed_off)?;
            let (tb, ub) = probe(b, mem, timed_off)?;
            if n > 0 { ctx.bind(&unbinds(&bg))?; }
            let l = format!("{n:5} ranges in A: bind/unbind into A {ta:.3}/{ua:.3} ms, into empty B {tb:.3}/{ub:.3} ms");
            println!("    {l}");
            rows.push(l);
        }
        unsafe { ctx.device.free_memory(mem, None); ctx.device.destroy_buffer(a, None); ctx.device.destroy_buffer(b, None); }
        Ok(format!("{} rows (listed above)", rows.len()))
    })();
    outcome(results, name, r);

    // K5: the same 512 MiB bound as one range, as 8192 adjacent page binds, as 8192 separate pages.
    let name = "K5 ms per bind after 512 MiB bound as 1 range / 8192 adjacent pages / 8192 separate pages";
    step(name);
    let r = (|| -> Result<String, String> {
        let a = make(2 * GIB)?;
        let mem = ctx.alloc(8192 * page + 256 * page, ty(a)?, true)?;
        let timed_off = 8192 * page;
        let mut rows = Vec::new();
        let one = vec![(a, sparse_bind(GIB, 8192 * page, mem, 0))];
        let adjacent: Vec<_> = (0..8192u64).map(|i| (a, sparse_bind(GIB + i * page, page, mem, i * page))).collect();
        let separate = pages(a, GIB / 2, 8192, mem, 0);
        for (label, bg) in [("one range", one), ("8192 adjacent page binds", adjacent), ("8192 separate pages", separate)] {
            let tb = time(&bg)?;
            let (t, u) = probe(a, mem, timed_off)?;
            ctx.bind(&unbinds(&bg))?;
            let l = format!("{label}: made in {tb:.1} ms; then bind/unbind {t:.3}/{u:.3} ms per bind");
            println!("    {l}");
            rows.push(l);
        }
        unsafe { ctx.device.free_memory(mem, None); ctx.device.destroy_buffer(a, None); }
        Ok(format!("{} rows (listed above)", rows.len()))
    })();
    outcome(results, name, r);

    // K6: 8192 ranges over 2 GiB of title space held by 1, 4 or 16 windows; 256 binds into one.
    let name = "K6 ms per bind with 8192 ranges in 2 GiB held by 1 / 4 / 16 windows";
    step(name);
    let r = (|| -> Result<String, String> {
        let mut rows = Vec::new();
        for parts in [1u64, 4, 16] {
            let size = 2 * GIB / parts;
            let wins: Vec<vk::Buffer> = (0..parts).map(|_| make(size)).collect::<Result<_, _>>()?;
            let mem = ctx.alloc(8192 * page + 256 * page, ty(wins[0])?, true)?;
            // Background: every other page of the upper half of each window (8192 in all).
            let per = 8192 / parts;
            let bg: Vec<_> = wins.iter().enumerate().flat_map(|(k, &w)| pages(w, size / 2, per, mem, k as u64 * per * page)).collect();
            ctx.bind(&bg)?;
            // 256 timed binds in the lower half of window 0 (fits: 256 * 128 KiB = 32 MiB <= size / 2).
            let (t, u) = probe(wins[0], mem, 8192 * page)?;
            ctx.bind(&unbinds(&bg))?;
            let l = format!("{parts:2} windows of {} MiB ({per} ranges each): bind/unbind {t:.3}/{u:.3} ms per bind", size / MIB);
            println!("    {l}");
            rows.push(l);
            unsafe {
                ctx.device.free_memory(mem, None);
                for w in wins { ctx.device.destroy_buffer(w, None); }
            }
        }
        Ok(format!("{} rows (listed above)", rows.len()))
    })();
    outcome(results, name, r);

    // K7: 4 x 1024 binds into four windows (each holding 2048 ranges): serial on one queue, then
    // four threads each on its own queue.
    let name = "K7 4 x 1024 binds into four windows: one queue serial vs four threads on four queues";
    step(name);
    let r = (|| -> Result<String, String> {
        if ctx.queues.len() < 4 {
            return Err(format!("SKIP {} queues in the family", ctx.queues.len()));
        }
        let wins: Vec<vk::Buffer> = (0..4).map(|_| make(2 * GIB)).collect::<Result<_, _>>()?;
        let mem = ctx.alloc(4 * (2048 + 1024) * page, ty(wins[0])?, true)?;
        let bg: Vec<_> = wins.iter().enumerate().flat_map(|(k, &w)| pages(w, GIB, 2048, mem, k as u64 * 2048 * page)).collect();
        ctx.bind(&bg)?;
        let sets: Vec<Vec<(vk::Buffer, vk::SparseMemoryBind)>> = wins.iter().enumerate().map(|(k, &w)| pages(w, 0, 1024, mem, (8192 + k as u64 * 1024) * page)).collect();
        let s = Instant::now();
        for set in &sets { ctx.bind(set)?; }
        let serial = s.elapsed().as_secs_f64() * 1e3;
        for set in &sets { ctx.bind(&unbinds(set))?; }
        let dev = ctx.device.clone();
        let s = Instant::now();
        let errs: Vec<String> = std::thread::scope(|sc| {
            let hs: Vec<_> = sets.iter().zip(&ctx.queues).map(|(set, &q)| {
                let dev = dev.clone();
                sc.spawn(move || -> Result<(), String> {
                    let binds: Vec<vk::SparseMemoryBind> = set.iter().map(|(_, m)| *m).collect();
                    let info = [vk::SparseBufferMemoryBindInfo::default().buffer(set[0].0).binds(&binds)];
                    let bi = [vk::BindSparseInfo::default().buffer_binds(&info)];
                    unsafe {
                        dev.queue_bind_sparse(q, &bi, vk::Fence::null()).map_err(|e| format!("{e}"))?;
                        dev.queue_wait_idle(q).map_err(|e| format!("{e}"))
                    }
                })
            }).collect();
            hs.into_iter().filter_map(|h| h.join().ok().and_then(|r| r.err())).collect()
        });
        let parallel = s.elapsed().as_secs_f64() * 1e3;
        if let Some(e) = errs.first() { return Err(e.clone()); }
        for set in &sets { ctx.bind(&unbinds(set))?; }
        ctx.bind(&unbinds(&bg))?;
        unsafe {
            ctx.device.free_memory(mem, None);
            for w in wins { ctx.device.destroy_buffer(w, None); }
        }
        Ok(format!("serial {serial:.1} ms, four threads on four queues {parallel:.1} ms"))
    })();
    outcome(results, name, r);
}
