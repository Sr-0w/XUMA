//! ExecuteIndirect with a multi-argument signature on the real device: the rewrite pass and
//! device-generated commands (`indirect.rs`), checked command by command.
//!
//! Signature: a root unordered view (per command: one of two buffers), a root constant (per
//! command: its index), then a dispatch (per command: index + 1 groups). Six commands, a count
//! buffer that says five. The dispatch writes, at its constant's index in its view's buffer, the
//! constant, its threads in x (the push block's host word, groups times the group size) and the
//! groups it ran with. The fourth is a record the title has not filled (its groups all ones): it
//! must run empty and be reported. Exit code 0 when every other command ran with its own state and
//! the sixth did not run.

use std::sync::Arc;

use ash::vk;
use xuma_render::gpu::{Gpu, Place};
use xuma_render::indirect::{Dgc, Signature, program, ty};
use xuma_render::push::{PUSH_WORDS, PushProgram, StageInterface};

const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/probe_indirect.spv"));
const GROUP: u32 = 8;
const UNFILLED: u32 = 3;

fn desc(t: u32, a: u32, b: u32, c: u32) -> [u8; 16] {
    let mut d = [0u8; 16];
    for (k, v) in [t, a, b, c].iter().enumerate() {
        d[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
    }
    d
}

fn main() {
    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Arc::new(Gpu::new(mem));
    let acct = || umem::budget::Account::Other("xr-indirect-probe");
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let outs = [g.buffer(acct(), 4096, usage, Place::Upload).expect("out a"), g.buffer(acct(), 4096, usage, Place::Upload).expect("out b")];
    let zero = g.buffer(acct(), 4096, usage, Place::Upload).expect("zero");
    let args = g.buffer(acct(), 4096, usage, Place::Upload).expect("args");
    let count = g.buffer(acct(), 64, usage, Place::Upload).expect("count");
    // SAFETY: fresh mapped buffers no GPU work reads yet.
    unsafe {
        for b in outs.iter().chain([&zero]) {
            b.write(0, &[0u8; 4096]);
        }
    }

    // The signature and six commands of 32 bytes: view (8), constant (4), dispatch (12), padding.
    let mut d = Vec::new();
    d.extend(desc(ty::UNORDERED_ACCESS_VIEW, 0, 0, 0));
    d.extend(desc(ty::CONSTANT, 1, 0, 1));
    d.extend(desc(ty::DISPATCH, 0, 0, 0));
    let stride = 32u32;
    let sig = Signature::parse(stride, &d, 3);
    assert!(sig.refused.is_empty(), "signature refused: {:?}", sig.refused);
    let max = 6u32;
    for i in 0..max {
        let mut rec = [0u8; 32];
        rec[..8].copy_from_slice(&outs[i as usize % 2].addr.to_le_bytes());
        rec[8..12].copy_from_slice(&i.to_le_bytes());
        for (k, v) in (if i == UNFILLED { [u32::MAX; 3] } else { [i + 1, 1, 1] }).iter().enumerate() {
            rec[12 + 4 * k..16 + 4 * k].copy_from_slice(&v.to_le_bytes());
        }
        // SAFETY: as above.
        unsafe { args.write(u64::from(i * stride), &rec) };
    }
    // SAFETY: as above.
    unsafe { count.write(0, &5u32.to_le_bytes()) };

    // The dispatch's pipeline: push block as the core lays it out (root u0, constant slot 1 dword
    // 0, threads in x), the core's push range (all stages, 256 bytes).
    let push = PushProgram::compile(&[StageInterface { push_base: 0, roots: &[('u', 0)], user_words: &[(0, 1, 0, 0), (1, 0, 6 + 0x106, 0)], user_dwords: 2 }]).expect("push program");
    // SAFETY: object creation on a live device.
    let (layout, pipeline) = unsafe {
        let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::ALL, offset: 0, size: 4 * PUSH_WORDS as u32 }];
        let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).expect("layout");
        let code: Vec<u32> = SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).expect("module");
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let p = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| e).expect("pipeline")[0];
        g.dev.destroy_shader_module(module, None);
        (layout, p)
    };

    let prog = program(&sig, &push, &[0; PUSH_WORDS], GROUP, 0).expect("program");
    println!("program: {} words per command, push {} words", prog.out_words(), prog.push_len);
    let report = xuma_render::indirect::Report::new(&g).expect("report");
    let mut dgc = Dgc::new(&g, report.clone()).expect("device-generated commands");
    dgc.round(1, 0);
    let generated = dgc.prepare(&prog, stride, max, args.addr, count.addr, pipeline, layout, vk::ShaderStageFlags::COMPUTE, 0, zero.addr).expect("prepare");
    println!("stream {} B, preprocess {} B", generated.stream_size, generated.preprocess_size);

    // SAFETY: recording and submitting on a live device; everything named lives until the wait.
    unsafe {
        let queue = g.dev.get_device_queue(g.family, 0);
        let pool = g.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).expect("pool");
        let cb = g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).expect("begin");
        generated.record_pass(&g.dev, cb, dgc.pass_pipeline, dgc.pass_layout);
        // The barrier after an epoch's rewrite passes (the front records it once after them).
        let m = xuma_render::indirect::PASSES_DONE;
        let done = [vk::MemoryBarrier2::default().src_stage_mask(m.src_stage).src_access_mask(m.src_access).dst_stage_mask(m.dst_stage).dst_access_mask(m.dst_access)];
        g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&done));
        g.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
        g.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, &[0u8; 16]);
        generated.record_execute(&dgc.f, cb);
        let b = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ)];
        g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
        g.dev.end_command_buffer(cb).expect("end");
        let fence = g.dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
        g.dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], fence).expect("submit");
        g.dev.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
    }

    let read = |b: &xuma_render::gpu::Buffer, i: u32| -> [u32; 3] {
        // SAFETY: mapped memory the GPU finished writing (fence waited).
        let w = unsafe { std::slice::from_raw_parts(b.ptr.cast::<u32>(), 1024) };
        [w[3 * i as usize], w[3 * i as usize + 1], w[3 * i as usize + 2]]
    };
    let mut ok = true;
    for i in 0..max {
        let got = read(&outs[i as usize % 2], i);
        let want = if i < 5 && i != UNFILLED { [i, (i + 1) * GROUP, i + 1] } else { [0, 0, 0] };
        let pass = got == want;
        ok &= pass;
        println!("command {i}: view {} got {got:?} want {want:?} {}", i % 2, if pass { "ok" } else { "WRONG" });
    }
    // The other buffer must not have the command's words.
    for i in 0..5u32 {
        let other = read(&outs[(i as usize + 1) % 2], i);
        if other != [0, 0, 0] {
            ok = false;
            println!("command {i} wrote the other view too: {other:?} WRONG");
        }
    }
    let refused = report.refused();
    if refused.0 != 1 || refused.1[1..] != [u32::MAX; 3] {
        ok = false;
        println!("the unfilled record's report: {refused:x?} WRONG");
    }
    // The first command's groups, as the title's memory holds them.
    if report.size_of(generated.slot) != 1 {
        ok = false;
        println!("the first command's size: {} WRONG", report.size_of(generated.slot));
    }
    println!("{}", if ok { "xr-indirect-probe: every command ran with its own state" } else { "xr-indirect-probe: FAILED" });
    std::process::exit(if ok { 0 } else { 1 });
}
