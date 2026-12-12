//! The render core's texture fill on the real device, checked against the CPU detile of frame:
//! random tiled bytes in real title memory (umem), the GPU detile and copy into an image, the
//! image read back, every byte compared, for several shapes and swizzle modes. Exit code 0 when
//! every texture matches.

use std::sync::Arc;

use ash::vk;
use frame::d3d::ResourceDesc;
use frame::texture::{TexKey, TextureInfo};
use xuma_render::fill::{Fills, Owed};
use xuma_render::gpu::{Gpu, Place};
use xuma_render::images::Images;
use xuma_render::tape::{Scratch, Tape};

fn desc(width: u64, height: u32, layers: u16, mips: u16, format: u32, layout: u32) -> ResourceDesc {
    ResourceDesc { dimension: 3, alignment: 0, width, height, depth_or_array: layers, mips, format, samples: 1, quality: 0, layout, flags: 0 }
}

fn main() {
    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem.clone());
    let mut images = Images::default();
    let mut fills = Fills::new(&g).expect("fills");
    let db = ash::ext::descriptor_buffer::Device::new(&g.instance, &g.dev);
    let mesh = ash::ext::mesh_shader::Device::new(&g.instance, &g.dev);
    let queue = unsafe { g.dev.get_device_queue(g.family, 0) };
    let pool = unsafe { g.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None) }.expect("pool");

    // Title memory for the textures: a reserved range below the title's 128 GiB, committed.
    let len: u64 = 64 << 20;
    let base = umem::reserve(Some(0x3_0000_0000), len).expect("reserve");
    let _block = mem.commit(umem::Kind::GttCached, base, len).expect("commit");
    let mut parts = 0u64;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // (width, height, layers, mips, DXGI format, layout): the console's default 2D swizzle
    // (layout 0, SW_4KB_S), linear (layout 1), explicit 64 KiB S (0x100 | 9), a BC1 texture, a
    // mipped and layered one.
    let shapes = [
        (256u64, 256u32, 1u16, 1u16, 28u32, 0u32),
        (300, 200, 1, 1, 28, 1),
        (512, 512, 1, 1, 28, 0x100 | 9),
        (512, 256, 1, 1, 71, 0),
        (256, 256, 3, 5, 28, 0),
        (1024, 64, 1, 4, 10, 0x100 | 9),
        // SW_64KB_R_X (27) with the XOR tables: four bytes, one byte (the loading screens' 4K A8),
        // sixteen bytes.
        (512, 512, 1, 1, 28, 0x100 | 27),
        (3840, 2160, 1, 1, 65, 0x100 | 27),
        (256, 256, 1, 1, 2, 0x100 | 27),
    ];
    let mut failures = 0;
    let mut at = base as u64;
    for (k, &(w, h, layers, mips, format, layout)) in shapes.iter().enumerate() {
        let info = TextureInfo::build(TexKey::Object(k as u64 + 1), desc(w, h, layers, mips, format, layout), Some(at), None, 0).expect("texture info");
        let tiled_bytes = info.tiled_bytes.unwrap_or(0);
        // SAFETY: committed title memory, CPU-mapped at its own address.
        let tiled = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, tiled_bytes as usize) };
        for c in tiled.chunks_mut(8) {
            let v = rnd().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        let id = k as u64 + 1;
        images.make(&g, id, info.clone()).expect("image");
        let img = images.get(id).expect("made");
        let contents = info.contents_bytes;
        let readback = g.buffer(umem::budget::Account::Staging, contents, vk::BufferUsageFlags::TRANSFER_DST, Place::Upload).expect("readback");
        // Pass 0: the first fill. Pass 1: the title writes three small ranges (one a 64 KiB guard
        // block, clipped to the texture) and the copy is refilled for those bytes only
        // (`Fills::refill`): the image must equal the whole detile of the new title memory.
        for pass in 0..2u64 {
        let mut tape = Tape::default();
        let parts_before = fills.stats.part_fills;
        let (expected, filled) = if pass == 0 {
            let r = fills.fill(&g, &mut tape, img, 1) == xuma_render::fill::Filled::Done;
            fills.flush(&mut tape);
            (info.detile_counted(tiled), r)
        } else {
            let mut ranges = vec![];
            for n in [0x10000u64, 24, 200] {
                let off = (rnd() % tiled_bytes) & !3;
                let end = (off + n).min(tiled_bytes);
                for b in &mut tiled[off as usize..end as usize] {
                    *b = rnd() as u8;
                }
                ranges.push((at + off, end - off));
            }
            let mut owed = Owed::exact(vec![]);
            owed.add(Owed::exact(ranges));
            let r = fills.refill(&g, &mut tape, img, 2, &owed) == xuma_render::fill::Filled::Done;
            fills.flush(&mut tape);
            (info.detile_counted(tiled), r)
        };
        let part = fills.stats.part_fills > parts_before;
        parts += u64::from(part);
        // SAFETY: one-time command buffer on this thread; every handle lives until the wait.
        unsafe {
            let cb = g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
            g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS };
            let to_general = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_WRITE | vk::AccessFlags2::MEMORY_READ)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .image(img.image)
                .subresource_range(range);
            if pass == 0 {
                g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_general)));
            }
            tape.record(&g.dev, &db, &mesh, None, None, None, cb, &mut Scratch::default());
            let regions: Vec<vk::BufferImageCopy> = info
                .subresources
                .iter()
                .map(|s| vk::BufferImageCopy {
                    buffer_offset: s.offset,
                    buffer_row_length: s.row_bytes / info.element_bytes.max(1) * info.block.max(1),
                    buffer_image_height: s.rows * info.block.max(1),
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: s.mip, base_array_layer: s.layer, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: s.width, height: s.height, depth: s.depth },
                })
                .collect();
            g.dev.cmd_copy_image_to_buffer(cb, img.image, vk::ImageLayout::GENERAL, readback.buf, &regions);
            let host = vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::COPY).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE).dst_stage_mask(vk::PipelineStageFlags2::HOST).dst_access_mask(vk::AccessFlags2::HOST_READ);
            g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(std::slice::from_ref(&host)));
            g.dev.end_command_buffer(cb).expect("end");
            // As every reader of title memory: after the binds queued so far.
            let (ws, wv) = match mem.bind_wait() {
                Some((s, v)) => (vec![s], vec![v]),
                None => (vec![], vec![]),
            };
            let st = vec![vk::PipelineStageFlags::ALL_COMMANDS; ws.len()];
            let mut tsi = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv);
            let fence = g.dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
            let cbs = [cb];
            g.dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws).wait_dst_stage_mask(&st).push_next(&mut tsi)], fence).expect("submit");
            g.dev.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
            g.dev.destroy_fence(fence, None);
            g.dev.free_command_buffers(pool, &[cb]);
        }
        // SAFETY: a mapped buffer the GPU is done with.
        let got = unsafe { std::slice::from_raw_parts(readback.ptr, contents as usize) };
        let ok = filled && expected.as_deref() == Some(got);
        let wrong = expected.as_ref().map_or(usize::MAX, |e| e.iter().zip(got).filter(|(a, b)| a != b).count());
        println!(
            "{} {} {w}x{h} layers {layers} mips {mips} fmt {format} layout {layout:#x}: tiling {:?}, {} B tiled, {} B contents, {wrong} bytes differ",
            if ok { "ok  " } else { "FAIL" },
            if pass == 0 { "fill        " } else if part { "part refill " } else { "whole refill" },
            info.tiling,
            tiled_bytes,
            contents
        );
        failures += usize::from(!ok);
        }
        g.destroy(readback);
        at = (at + tiled_bytes + 0xffff) & !0xffff;
    }
    // At least one shape is large enough for three small writes to take the part path.
    if parts == 0 {
        println!("FAIL no refill took the part path");
        failures += 1;
    }
    println!("fills {} ({} B), part refills {} ({} B), runs shapes {}, {failures} failure(s)", fills.stats.fills, fills.stats.bytes, fills.stats.part_fills, fills.stats.part_bytes, fills.stats.runs_shapes);
    std::process::exit(i32::from(failures != 0));
}
