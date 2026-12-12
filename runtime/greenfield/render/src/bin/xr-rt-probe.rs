//! Hardware RT on the real device, end to end: console builds planned by the render core's RT
//! manager (`rt.rs`), recorded as a worker records them, then a ray query that finds the top level
//! through the table as a lifted query does, and position fetch.
//!
//! The scene, in "title memory" (buffers whose device addresses stand for title addresses, bias
//! 0): a bottom level of two geometries (a null slot, then one triangle with 16-bit indices and
//! float3 vertices given in a rotated order), a top level of one instance (id 0x123, identity
//! transform) naming the bottom level by its console address. Exit code 0 when the ray hits at
//! T = 1 with primitive 0, geometry 1, id 0x123 and the title's three vertices in its order.

use std::sync::Arc;

use ash::vk;
use frame::hwrt::{Build, Geometry, NULL_GEOMETRY};
use xuma_render::gpu::{Gpu, Place};
use xuma_render::heap::Heap;
use xuma_render::rt::{Rt, Space};

const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/probe_rt.spv"));

fn main() {
    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Arc::new(Gpu::new(mem));
    let heap = Heap::new(&g).expect("heap");
    let mut rt = Rt::new(&g, &heap).expect("rt").expect("hardware RT on this device");
    let acct = || umem::budget::Account::Other("xr-rt-probe");
    // Buffers standing for title memory, with its transfer usages (umem TITLE_BUFFER_USAGE): the
    // postbuild answers are copied into them from queries.
    let up = |n: u64| g.buffer(acct(), n, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC, Place::Upload).expect("buffer");
    // Three instance records (rounds 1-3), 64 bytes each: the instance pass reads the record a
    // top level names (gpuav, main f02c247: a 64-byte buffer read at +0x7c by round 2).
    let (vb, ib, inst, out) = (up(256), up(64), up(192), up(256));
    // The console structures' addresses are title memory, as the title's are: committed, so the
    // ledger knows their pages when the builds register them (a structure registered over pages
    // the ledger does not know is a rule-32 error in production).
    let span: u64 = 16 << 20;
    let base = umem::reserve(Some(0x7_0000_0000), span).expect("reserve");
    assert_eq!(base, 0x7_0000_0000, "the structures' addresses below are in this range");
    let _block = g.mem.commit(umem::Kind::GttCached, base, span).expect("commit");
    // The triangle (z = 0), its vertices stored rotated: index order 2, 0, 1 gives the title's
    // vertices A, B, C.
    let (a, b, c) = ([0.0f32, 0.0, 0.0], [1.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0]);
    let stored = [b, c, a];
    let mut v = Vec::new();
    for p in stored {
        for x in p {
            v.extend_from_slice(&x.to_le_bytes());
        }
    }
    let idx: Vec<u8> = [2u16, 0, 1].iter().flat_map(|i| i.to_le_bytes()).collect();
    let blas_dest = 0x7_0000_0000u64;
    let tlas_dest = 0x7_0010_0000u64;
    // The instance: identity 3x4, id 0x123 mask 0xFF, contribution 0 flags 0, the console
    // bottom-level address.
    let mut d = Vec::new();
    for (k, x) in [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0].iter().enumerate() {
        let _ = k;
        d.extend_from_slice(&x.to_le_bytes());
    }
    d.extend_from_slice(&(0x123u32 | 0xFF << 24).to_le_bytes());
    d.extend_from_slice(&0u32.to_le_bytes());
    d.extend_from_slice(&blas_dest.to_le_bytes());
    // SAFETY: fresh mapped buffers no GPU work reads yet.
    unsafe {
        vb.write(0, &v);
        ib.write(0, &idx);
        inst.write(0, &d);
        out.write(0, &[0u8; 256]);
    }
    let null = Geometry { kind: NULL_GEOMETRY, flags: 0, data: [0; 6] };
    // Triangles: no transform; index format R16_UINT (57), vertex format R32G32B32_FLOAT (6);
    // 3 indices, 3 vertices; buffers; stride 12.
    let tri = Geometry { kind: 0, flags: 1, data: [0, 57 | 6 << 32, 3 | 3 << 32, ib.addr, vb.addr, 12] };
    let bottom = Build { dest: blas_dest, kind: 1, flags: 0, num_descs: 2, told: 4096, geometries: vec![null, tri], postbuild: vec![(out.addr + 128, 0)], ..Default::default() };
    let top = Build { dest: tlas_dest, kind: 0, flags: 0, num_descs: 1, instances: inst.addr, told: 4096, ..Default::default() };
    // A second bottom level no instance names (the top level must not keep it once narrowed).
    let unused = Build { dest: 0x7_0020_0000, kind: 1, flags: 0, num_descs: 1, told: 4096, geometries: vec![tri], ..Default::default() };

    rt.round(&g, 1, 0);
    let start = rt.start(&mut Space { g: &g, room: &mut |_, _| false }).expect("first start").expect("empty top level");
    let mut rec = rt.plan_build(&mut Space { g: &g, room: &mut |_, _| false }, &[bottom, unused, top], 0, 1, u64::MAX);
    // The bottom level's compacted-size answer comes from its query, copied by the GPU into the
    // title's address right after the build (here a buffer's own address stands for it).
    let missed = rec.locate(|a, n| (a >= out.addr && a + n <= out.addr + 256).then(|| (out.buf, a - out.addr)));
    let answer_queried = missed == 0 && rec.queried.len() == 1 && !rec.queried[0].serial;
    println!("planned: {} builds, table {:?}, postbuild {:?}, inputs {:?}; stats {:?}", rec.builds.len(), rec.table, rec.postbuild, rec.inputs.map(|i| (i.1, i.2)), rt.stats);
    let entry = rec.table.iter().find(|t| t.0 != 0).map(|t| t.0).expect("a top-level entry");
    let ctx = rt.ctx();

    // SAFETY: object creation, recording and submission on a live device; everything named lives
    // until the wait.
    unsafe {
        let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 20 }];
        let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).expect("layout");
        let code: Vec<u32> = SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).expect("module");
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipe = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| e).expect("pipeline")[0];
        let queue = g.dev.get_device_queue(g.family, 0);
        let pool = g.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).expect("pool");
        let cb = g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).expect("begin");
        start.record(&g.dev, &ctx, cb, None);
        rec.record(&g.dev, &ctx, cb, None);
        let mut pc = [0u8; 20];
        pc[..8].copy_from_slice(&rt.table_buffer.addr.to_le_bytes());
        pc[8..16].copy_from_slice(&out.addr.to_le_bytes());
        pc[16..20].copy_from_slice(&entry.to_le_bytes());
        g.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        g.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        g.dev.cmd_dispatch(cb, 1, 1, 1);
        let b = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ)];
        g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
        g.dev.end_command_buffer(cb).expect("end");
        let fence = g.dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
        g.dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], fence).expect("submit");
        g.dev.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
    }
    // SAFETY: mapped memory the GPU finished writing.
    let w = unsafe { std::slice::from_raw_parts(out.ptr.cast::<u32>(), 64) };
    let f = |i: usize| f32::from_bits(w[i]);
    let got_v = [[f(5), f(6), f(7)], [f(8), f(9), f(10)], [f(11), f(12), f(13)]];
    println!("hit {} t {} primitive {} geometry {} id {:#x} vertices {:?}; inputs altered {:?}, instances unresolved {}", w[0], f(1), w[2], w[3], w[4], got_v, rt.stats.inputs_altered, rt.stats.instances_unresolved);
    let mut ok = w[0] == 1 && (f(1) - 1.0).abs() < 1e-5 && w[2] == 0 && w[3] == 1 && w[4] == 0x123 && got_v == [a, b, c] && rt.stats.instances_unresolved == 0;
    // The answer: the size the structure compacts to, above 0 and at most its size.
    let answer = u64::from(w[32]) | u64::from(w[33]) << 32;
    let structure = rt.host_size(blas_dest).unwrap_or(0);
    let answered = answer_queried && answer > 0 && answer <= structure;
    println!("round 1: postbuild compacted size {answer} for a structure of {structure} (from the query: {answer_queried})");
    ok &= answered;
    println!("round 1: {}", if ok { "the ray hit the title's triangle with the title's indices and vertices" } else { "FAILED" });

    // Round 2: what round 1 built completed. The title compacts the bottom level into another
    // address and builds a second top level naming the compacted copy.
    rt.round(&g, 2, 1);
    let (narrowed, compactable) = (rt.stats.narrowed, rt.stats.compactions_asked);
    let compact_dest = 0x7_0030_0000u64;
    let copy = rt.plan_copy(&mut Space { g: &g, room: &mut |_, _| false }, compact_dest, blas_dest, 1, 2);
    let mut d2 = d.clone();
    d2[56..64].copy_from_slice(&compact_dest.to_le_bytes());
    // SAFETY: the instance buffer's first record is not read by work in flight (round 1 done).
    unsafe { inst.write(64, &d2) };
    let top2 = Build { dest: 0x7_0040_0000, kind: 0, flags: 0, num_descs: 1, instances: inst.addr + 64, told: 4096, ..Default::default() };
    let rec2 = rt.plan_build(&mut Space { g: &g, room: &mut |_, _| false }, &[top2], 0, 2, u64::MAX);
    let entry2 = rec2.table.iter().find(|t| t.0 != 0).map(|t| t.0).expect("an entry for the second top level");
    // SAFETY: as round 1.
    unsafe {
        out.write(0, &[0u8; 64]);
        let pool = g.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).expect("pool");
        let cb = g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).expect("begin");
        copy.record(&g.dev, &ctx, cb, None);
        rec2.record(&g.dev, &ctx, cb, None);
        let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 20 }];
        let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).expect("layout");
        let code: Vec<u32> = SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).expect("module");
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipe = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| e).expect("pipeline")[0];
        let mut pc = [0u8; 20];
        pc[..8].copy_from_slice(&rt.table_buffer.addr.to_le_bytes());
        pc[8..16].copy_from_slice(&out.addr.to_le_bytes());
        pc[16..20].copy_from_slice(&entry2.to_le_bytes());
        g.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
        g.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
        g.dev.cmd_dispatch(cb, 1, 1, 1);
        let b = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ)];
        g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
        g.dev.end_command_buffer(cb).expect("end");
        let fence = g.dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
        g.dev.queue_submit(g.dev.get_device_queue(g.family, 0), &[vk::SubmitInfo::default().command_buffers(&[cb])], fence).expect("submit");
        g.dev.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
    }
    rt.round(&g, 3, 2);
    let w = unsafe { std::slice::from_raw_parts(out.ptr.cast::<u32>(), 16) };
    let got2 = [[f32::from_bits(w[5]), f32::from_bits(w[6]), f32::from_bits(w[7])], [f32::from_bits(w[8]), f32::from_bits(w[9]), f32::from_bits(w[10])], [f32::from_bits(w[11]), f32::from_bits(w[12]), f32::from_bits(w[13])]];
    // (A one-triangle structure saves nothing compacted: the copy itself is what is checked.)
    let compacted = rt.stats.compactions_asked == compactable + 1 && rt.stats.compactions_deferred == 0 && copy.compactions.len() == 1;
    let round2 = w[0] == 1 && w[2] == 0 && w[3] == 1 && w[4] == 0x123 && got2 == [a, b, c];
    println!("round 2: narrowed {} (before: {narrowed}), compacted copy {compacted} (saved {} B), hit through the compacted copy {round2}, stats {:?}", rt.stats.narrowed, rt.stats.compacted_saved, rt.stats);
    ok &= narrowed >= 1 && compacted && round2 && rt.stats.instances_unresolved == 0;

    // Round 3: after the title's compacting copy, the source's address names the compacted copy
    // (the uncompacted structure goes once nothing holds it), and a second compaction of the
    // source makes no second copy (one lost the device in xr10-xr18): it names the compacted
    // structure at a third address, traced through a third top level.
    {
        let source_moved = rt.host_address(blas_dest).is_some() && rt.host_address(blas_dest) == rt.host_address(compact_dest);
        let again = 0x7_0050_0000u64;
        let copy3 = rt.plan_copy(&mut Space { g: &g, room: &mut |_, _| false }, again, blas_dest, 1, 3);
        let same = rt.host_address(again) == rt.host_address(compact_dest);
        println!("round 3: source names the compacted copy {source_moved}, a second compaction names it too {same}, copies recorded {}", copy3.compactions.len());
        ok &= source_moved && same && copy3.compactions.is_empty();
        // A clone (mode 0): the console's builder copies nothing for it; the destination names
        // nothing new.
        let clone_dest = 0x7_00a0_0000u64;
        let clone = rt.plan_copy(&mut Space { g: &g, room: &mut |_, _| false }, clone_dest, blas_dest, 0, 3);
        let clone_none = clone.compactions.is_empty() && clone.table.is_empty() && rt.host_address(clone_dest).is_none() && rt.stats.copies_other_mode == 1;
        println!("round 3: a clone does nothing {clone_none}");
        ok &= clone_none;
        let mut d3 = d.clone();
        d3[56..64].copy_from_slice(&again.to_le_bytes());
        // SAFETY: the third record of the instance buffer, read by nothing in flight.
        unsafe { inst.write(128, &d3) };
        let top3 = Build { dest: 0x7_0060_0000, kind: 0, flags: 0, num_descs: 1, instances: inst.addr + 128, told: 4096, ..Default::default() };
        let rec3 = rt.plan_build(&mut Space { g: &g, room: &mut |_, _| false }, &[top3], 0, 3, u64::MAX);
        let entry3 = rec3.table.iter().find(|t| t.0 != 0).map(|t| t.0).expect("an entry for the third top level");
        // SAFETY: as round 1.
        unsafe {
            out.write(0, &[0u8; 64]);
            let pool = g.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).expect("pool");
            let cb = g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
            g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).expect("begin");
            copy3.record(&g.dev, &ctx, cb, None);
            rec3.record(&g.dev, &ctx, cb, None);
            let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 20 }];
            let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).expect("layout");
            let code: Vec<u32> = SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).expect("module");
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipe = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| e).expect("pipeline")[0];
            let mut pc = [0u8; 20];
            pc[..8].copy_from_slice(&rt.table_buffer.addr.to_le_bytes());
            pc[8..16].copy_from_slice(&out.addr.to_le_bytes());
            pc[16..20].copy_from_slice(&entry3.to_le_bytes());
            g.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            g.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            g.dev.cmd_dispatch(cb, 1, 1, 1);
            let b = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ)];
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
            g.dev.end_command_buffer(cb).expect("end");
            let fence = g.dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
            let r = g.dev.queue_submit(g.dev.get_device_queue(g.family, 0), &[vk::SubmitInfo::default().command_buffers(&[cb])], fence);
            let w = r.and_then(|_| g.dev.wait_for_fences(&[fence], true, 5_000_000_000));
            println!("round 3 (second compaction of one source): submit and wait {w:?}");
            let w3 = std::slice::from_raw_parts(out.ptr.cast::<u32>(), 16);
            let ok3 = w.is_ok() && w3[0] == 1 && w3[3] == 1 && w3[4] == 0x123;
            println!("round 3: {}", if ok3 { "the source's second compaction traced through the one compacted copy" } else { "FAILED" });
            ok &= ok3;
        }
    }
    // Rounds 4 and 5: an updatable bottom level (ALLOW_UPDATE) built at a fourth address, then
    // the title's update of it (PERFORM_UPDATE, source = destination) with its vertices moved: a
    // refit in place (mode UPDATE, source and destination the same structure), traced through a fourth top
    // level; position fetch gives the moved vertices.
    let upd_dest = 0x7_0070_0000u64;
    let moved = [[0.0f32, 0.0, 0.0], [2.0f32, 0.0, 0.0], [0.0f32, 2.0, 0.0]];
    let vb2 = up(256);
    let mut v2 = Vec::new();
    for p in [moved[1], moved[2], moved[0]] {
        for x in p {
            v2.extend_from_slice(&x.to_le_bytes());
        }
    }
    let tri2 = Geometry { kind: 0, flags: 1, data: [0, 57 | 6 << 32, 3 | 3 << 32, ib.addr, vb2.addr, 12] };
    let mut d4 = d.clone();
    d4[56..64].copy_from_slice(&upd_dest.to_le_bytes());
    let inst4 = up(64);
    // SAFETY: fresh mapped buffers no GPU work reads yet.
    unsafe {
        vb2.write(0, &v2);
        inst4.write(0, &d4);
    }
    let rt_table = rt.table_buffer.addr;
    let trace = |recs: &[&xuma_render::rt::RtRecord], entry: u32| -> [u32; 16] {
        // SAFETY: as round 1: one command buffer, waited for.
        unsafe {
            out.write(0, &[0u8; 64]);
            let pool = g.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).expect("pool");
            let cb = g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
            g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).expect("begin");
            for r in recs {
                r.record(&g.dev, &ctx, cb, None);
            }
            let range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 20 }];
            let layout = g.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).expect("layout");
            let code: Vec<u32> = SPV.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let module = g.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).expect("module");
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let pipe = g.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, e)| e).expect("pipeline")[0];
            let mut pc = [0u8; 20];
            pc[..8].copy_from_slice(&rt_table.to_le_bytes());
            pc[8..16].copy_from_slice(&out.addr.to_le_bytes());
            pc[16..20].copy_from_slice(&entry.to_le_bytes());
            g.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            g.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            g.dev.cmd_dispatch(cb, 1, 1, 1);
            let b = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ)];
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&b));
            g.dev.end_command_buffer(cb).expect("end");
            let fence = g.dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
            g.dev.queue_submit(g.dev.get_device_queue(g.family, 0), &[vk::SubmitInfo::default().command_buffers(&[cb])], fence).expect("submit");
            g.dev.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
            let mut w = [0u32; 16];
            w.copy_from_slice(std::slice::from_raw_parts(out.ptr.cast::<u32>(), 16));
            w
        }
    };
    let verts = |w: &[u32; 16]| [[f32::from_bits(w[5]), f32::from_bits(w[6]), f32::from_bits(w[7])], [f32::from_bits(w[8]), f32::from_bits(w[9]), f32::from_bits(w[10])], [f32::from_bits(w[11]), f32::from_bits(w[12]), f32::from_bits(w[13])]];
    rt.round(&g, 4, 3);
    let blas4 = Build { dest: upd_dest, kind: 1, flags: 1, num_descs: 1, told: 4096, geometries: vec![tri], ..Default::default() };
    let top4 = Build { dest: 0x7_0080_0000, kind: 0, flags: 0, num_descs: 1, instances: inst4.addr, told: 4096, ..Default::default() };
    let rec4 = rt.plan_build(&mut Space { g: &g, room: &mut |_, _| false }, &[blas4, top4.clone()], 0, 4, u64::MAX);
    let entry4 = rec4.table.iter().find(|t| t.0 != 0).map(|t| t.0).expect("an entry for the fourth top level");
    let w4 = trace(&[&rec4], entry4);
    let ok4 = w4[0] == 1 && w4[4] == 0x123 && verts(&w4) == [a, b, c] && rt.stats.refits == 0;
    println!("round 4 (updatable bottom level): {}", if ok4 { "hit" } else { "FAILED" });
    // (The update below goes in place: the same host structure keeps the address.)
    let host4 = rt.host_address(upd_dest);
    rt.round(&g, 5, 4);
    let refits = rt.stats.refits;
    let update = Build { dest: upd_dest, source: upd_dest, kind: 1, flags: 0x21, num_descs: 1, told: 4096, geometries: vec![tri2], ..Default::default() };
    let rec5 = rt.plan_build(&mut Space { g: &g, room: &mut |_, _| false }, &[update, top4], 0, 5, u64::MAX);
    let refitted = rt.stats.refits == refits + 1 && rec5.builds.iter().any(|b| b.src != vk::AccelerationStructureKHR::null() && b.src == b.dst) && rt.stats.refits_in_place == 1 && rt.host_address(upd_dest) == host4;
    let w5 = trace(&[&rec5], entry4);
    let ok5 = refitted && w5[0] == 1 && w5[4] == 0x123 && verts(&w5) == [moved[0], moved[1], moved[2]] && rt.stats.instances_unresolved == 0;
    println!("round 5 (update refitted {refitted}): vertices {:?}: {}", verts(&w5), if ok5 { "the refit holds the moved vertices" } else { "FAILED" });
    ok &= ok4 && ok5;
    println!("{}", if ok { "xr-rt-probe: every check passed" } else { "xr-rt-probe: FAILED" });
    std::process::exit(if ok { 0 } else { 1 });
}
