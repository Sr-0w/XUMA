//! vk-pcie: what the card pays to read memory in the PC's memory (GTT) against its own (pass A,
//! "measure first", lead 2026-12-08). The same shader reads the same bytes by address
//! (shaders/pcieprobe.comp) from a buffer in each place:
//! * bandwidth: every lane streams dwords, coalesced, over a buffer far larger than the caches;
//! * latency: chains of dependent reads (each read's address is the previous read's value) over a
//!   random permutation, with one wave (pure latency) and with many (latency-bound throughput,
//!   what a shader's dependent descriptor and pointer reads look like).
//!
//! The title's memory the card reads in place is in the PC's memory today (umem pool pages and
//! chunks in GTT: 9.6 GB at the boat, vk260). This says what each kind of read costs there.
//!
//! Usage: `vk-pcie [MiB, default 256]`. Times are the GPU's own timestamps.
use ash::vk;
use vkback::dev::Dev;

fn main() -> Result<(), String> {
    let mib: u64 = std::env::args().nth(1).map_or(256, |s| s.parse().expect("MiB"));
    let bytes = mib << 20;
    let n = (bytes / 4) as u32;
    assert!(n.is_power_of_two(), "the size must give a power-of-two count of dwords");
    let d = Dev::new()?;
    let e = |x: vk::Result| x.to_string();
    let acc = umem::budget::Account::Other("pcie probe");
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
    // The card's memory, mapped (resizable BAR) so the CPU fills it; the PC's memory, as umem's GTT.
    let vram = d.buffer_bar(acc, bytes, usage)?;
    let gtt = d.buffer(acc, bytes, usage, true)?;
    let out = d.buffer(acc, 64 << 20, usage, false)?;
    // The chain's next index: one random cycle through every dword (Sattolo's algorithm, fixed
    // seed), so each read lands anywhere in the buffer as a shader's scattered reads do. (A constant
    // stride, as before 2026-12-11, measured the stride's pattern against the memory channels.)
    let mut next: Vec<u32> = (0..n).collect();
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for i in (1..n as usize).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        next.swap(i, (x % i as u64) as usize);
    }
    for b in [&vram, &gtt] {
        let w = unsafe { std::slice::from_raw_parts_mut(b.ptr.cast::<u32>(), n as usize) };
        w.copy_from_slice(&next);
    }
    drop(next);
    // The title window's shape (umem): a sparse buffer whose 64 KiB pages are bound to card memory,
    // in order and in a shuffled order (the title maps physical pages wherever it likes). The same
    // bytes are copied in, so the chains read the same values as from the plain VRAM buffer.
    let sparse = |shuffle: bool, bind: u64, skew: u64| -> Result<(vk::Buffer, vk::DeviceMemory, u64), String> {
        unsafe {
            let su = usage | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            let buf = d.dev.create_buffer(&vk::BufferCreateInfo::default().size(bytes).usage(su).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY), None).map_err(e)?;
            let req = d.dev.get_buffer_memory_requirements(buf);
            let page = req.alignment.max(if bind == 0 { 2 << 20 } else { bind });
            let mem = d.alloc(acc, vk::MemoryRequirements { size: bytes + skew, alignment: page, memory_type_bits: req.memory_type_bits }, vk::MemoryPropertyFlags::DEVICE_LOCAL, true)?;
            let pages = bytes / page;
            let mut order: Vec<u64> = (0..pages).collect();
            if shuffle {
                // A fixed permutation (xorshift), so runs compare.
                let mut x = 0x2545_F491_4F6C_DD1Du64;
                for i in (1..order.len()).rev() {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    order.swap(i, (x % (i as u64 + 1)) as usize);
                }
            }
            // `bind` 0: bound first in 64 KiB pieces, then again in 2 MiB binds of the same memory at
            // the same offsets (what umem's consolidation does over the title window).
            let (first, then) = if bind == 0 { (64u64 << 10, Some(2u64 << 20)) } else { (page, None) };
            for size in std::iter::once(first).chain(then) {
                let binds: Vec<vk::SparseMemoryBind> = (0..bytes / size).map(|i| vk::SparseMemoryBind::default().resource_offset(i * size).size(size).memory(mem).memory_offset(if bind == 0 { i * size } else { order[i as usize] * page + skew })).collect();
                let bb = [vk::SparseBufferMemoryBindInfo::default().buffer(buf).binds(&binds)];
                d.dev.queue_bind_sparse(d.queue, &[vk::BindSparseInfo::default().buffer_binds(&bb)], vk::Fence::null()).map_err(e)?;
                d.dev.queue_wait_idle(d.queue).map_err(e)?;
            }
            d.one_shot(|cb| d.dev.cmd_copy_buffer(cb, vram.buf, buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]))?;
            let addr = d.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            // The copy reached every page: a sample of 4 KiB from each 16 MiB read back and compared.
            let check = d.buffer_readback(acc, 4096, vk::BufferUsageFlags::TRANSFER_DST)?;
            let mut bad = 0u32;
            for at in (0..bytes).step_by(16 << 20) {
                d.one_shot(|cb| d.dev.cmd_copy_buffer(cb, buf, check.buf, &[vk::BufferCopy { src_offset: at, dst_offset: 0, size: 4096 }]))?;
                let got = std::slice::from_raw_parts(check.ptr, 4096);
                let want = std::slice::from_raw_parts(vram.ptr.add(at as usize), 4096);
                bad += u32::from(got != want);
            }
            if bad > 0 {
                return Err(format!("sparse buffer (binds of {bind} B, skew {skew}): {bad} sampled pages differ from the source"));
            }
            Ok((buf, mem, addr))
        }
    };
    let in_order = sparse(false, 64 << 10, 0)?;
    let k256 = sparse(true, 256 << 10, 0)?;
    let k512 = sparse(true, 512 << 10, 0)?;
    let m1 = sparse(true, 1 << 20, 0)?;
    let big_shuffled = sparse(true, 2 << 20, 0)?;
    let big_skewed = sparse(false, 2 << 20, 64 << 10)?;
    let m8 = sparse(true, 8 << 20, 0)?;
    let rebound = sparse(false, 0, 0)?;
    let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/pcieprobe.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    unsafe {
        let pcr = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(28)];
        let layout = d.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pcr), None).map_err(e)?;
        let module = d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(e)?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let pipe = d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).map_err(|(_, x)| e(x))?[0];
        let qp = d.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None).map_err(e)?;
        let period = f64::from(d.instance.get_physical_device_properties(d.phys).limits.timestamp_period);
        let run = |src: u64, mode: u32, groups: u32, steps: u32| -> Result<f64, String> {
            let mut best = f64::MAX;
            for _ in 0..5 {
                d.one_shot(|cb| {
                    d.dev.cmd_reset_query_pool(cb, qp, 0, 2);
                    d.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                    let mut pc = Vec::with_capacity(28);
                    pc.extend_from_slice(&src.to_le_bytes());
                    pc.extend_from_slice(&out.addr.to_le_bytes());
                    for v in [mode, n, steps] {
                        pc.extend_from_slice(&v.to_le_bytes());
                    }
                    d.dev.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
                    d.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
                    d.dev.cmd_dispatch(cb, groups, 1, 1);
                    d.dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
                })?;
                let mut ts = [0u64; 2];
                d.dev.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).map_err(e)?;
                best = best.min((ts[1] - ts[0]) as f64 * period);
            }
            Ok(best)
        };
        println!("{}: {mib} MiB a buffer; card memory (BAR) and PC memory (GTT), the best of 5", d.name);
        for (name, addr) in [("VRAM", vram.addr), ("GTT ", gtt.addr), ("sparse 64 KiB binds", in_order.2), ("sparse 256 KiB binds", k256.2), ("sparse 512 KiB binds", k512.2), ("sparse 1 MiB binds", m1.2), ("sparse 2 MiB binds", big_shuffled.2), ("sparse 2 MiB binds, memory 64 KiB off", big_skewed.2), ("sparse 8 MiB binds", m8.2), ("sparse 64 KiB then 2 MiB again", rebound.2)] {
            let ns = run(addr, 0, 4096, 0)?;
            let stream = bytes as f64 / ns;
            let steps = 2048u32;
            let one = run(addr, 1, 1, steps)? / f64::from(steps);
            let groups = 1024u32;
            let many = run(addr, 1, groups, steps)?;
            let reads = f64::from(groups * 64) * f64::from(steps);
            println!(
                "{name}: stream {stream:6.1} GB/s | dependent read, one wave {one:7.0} ns each | {groups} groups of chains: {:7.2} G reads/s ({:5.1} ns a read amortised)",
                reads / many,
                many / reads
            );
        }
        d.dev.destroy_pipeline(pipe, None);
        d.dev.destroy_shader_module(module, None);
        d.dev.destroy_pipeline_layout(layout, None);
        d.dev.destroy_query_pool(qp, None);
    }
    Ok(())
}
