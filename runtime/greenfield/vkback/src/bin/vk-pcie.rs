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
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    // The card's memory, mapped (resizable BAR) so the CPU fills it; the PC's memory, as umem's GTT.
    let vram = d.buffer_bar(acc, bytes, usage)?;
    let gtt = d.buffer(acc, bytes, usage, true)?;
    let out = d.buffer(acc, 64 << 20, usage, false)?;
    // The chain's next index: idx + a (mod n), `a` odd so every index comes once, and large so
    // each read lands on another page.
    let a: u64 = 0x9E37_79B9 | 1;
    for b in [&vram, &gtt] {
        let w = unsafe { std::slice::from_raw_parts_mut(b.ptr.cast::<u32>(), n as usize) };
        for (i, x) in w.iter_mut().enumerate() {
            *x = ((i as u64 + a) & u64::from(n - 1)) as u32;
        }
    }
    let spv = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/pcieprobe.spv");
    let code_bytes = std::fs::read(spv).map_err(|x| format!("{spv}: {x} (glslc --target-env=vulkan1.3 shaders/pcieprobe.comp -o shaders/pcieprobe.spv)"))?;
    let code: Vec<u32> = code_bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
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
        for (name, b) in [("VRAM", &vram), ("GTT ", &gtt)] {
            let ns = run(b.addr, 0, 4096, 0)?;
            let stream = bytes as f64 / ns;
            let steps = 2048u32;
            let one = run(b.addr, 1, 1, steps)? / f64::from(steps);
            let groups = 1024u32;
            let many = run(b.addr, 1, groups, steps)?;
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
