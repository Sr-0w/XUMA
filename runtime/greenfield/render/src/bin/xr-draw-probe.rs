//! A translated pixel shader drawn off line: the shader of the store as the renderer runs it, over
//! a known texture named by a placed record (the lookup in the placed table included), its output
//! read back. For the question "does this shader, given right inputs, give the right pixel?"
//! without running the title.
//!
//! Usage: `xr-draw-probe <translations tr-*.sqlite> <pixel shader hash> [<source.sqlite> <vertex
//! shader hash>]`: a pixel shader that reads one texture at the start of its table 0 with the
//! sampler of root constant 0, a colour at location 0 and coordinates at location 1 (the title's
//! user interface shaders). With the source database, the title's own vertex shader (a colour and
//! a position, and a matrix of four rows in the constant buffer at the table's second record) and
//! each recorded state of the pair, through the renderer's pipeline maker. Exit code 0 when the
//! target shows the texture's colour.

use std::sync::Arc;

use ash::vk;
use vkshader::emit::{placed_hash, VIEW_ENTRIES, VIEWS_AT};
use xuma_render::gpu::{Gpu, Place};
use xuma_render::heap::Heap;
use xuma_render::push::{PUSH_WORDS, PushCtx, PushProgram, Roots, StageInterface};

const VERT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/probe_draw.spv"));
const SIDE: u32 = 64;
const COLOR: [f32; 4] = [1.0, 0.5, 0.25, 1.0];
/// A placed texture record of the title's (run xr69).
const RECORD: [u32; 3] = [frame::views::VIEW_TAG, 0x6755_8000, 0x8002_db0b];
const AT: u64 = 0x180;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (db, hash, title) = match &args[..] {
        [_, db, hash] => (db, hash, None),
        [_, db, hash, source, vertex] => (db, hash, Some((source, vertex))),
        _ => panic!("usage: xr-draw-probe <translations tr-*.sqlite> <pixel shader hash> [<source.sqlite> <vertex shader hash>]"),
    };
    let db = rusqlite::Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).expect("translations");
    let load = |hash: &str, base: u32| {
        let (meta, code): (Vec<u8>, Vec<u8>) = db.query_row("SELECT s.meta, c.code FROM shaders s JOIN spirv c ON c.hash = s.hash AND c.base = s.base WHERE s.hash = ?1 AND s.base = ?2", rusqlite::params![hash, base], |r| Ok((r.get(0)?, r.get(1)?))).expect("the shader is in the store");
        xuma_render::translation::parse(&meta, &code, base).expect("translation")
    };
    let mut t = load(hash, 32);
    let mut vertex = title.map(|(_, v)| load(v, 0));

    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Arc::new(Gpu::new(mem));
    xuma_render::gfx::raster_native(&g);
    let heap = Heap::new(&g).expect("heap");
    let acct = || umem::budget::Account::Other("xr-draw-probe");
    let table = g.buffer(acct(), 4096, vk::BufferUsageFlags::STORAGE_BUFFER, Place::Upload).expect("table");
    let out = g.buffer(acct(), u64::from(SIDE * SIDE * 4), vk::BufferUsageFlags::TRANSFER_DST, Place::Host).expect("out");
    // SAFETY: a fresh mapped buffer.
    unsafe {
        table.write(0, &[0; 4096]);
        for (k, w) in RECORD.iter().enumerate() {
            table.write(AT + 4 * k as u64, &w.to_le_bytes());
        }
        // The second record: a constant buffer of 64 bytes right after it (run xr69), its matrix,
        // and the vertices: an opaque white square of half the 16-bit range.
        let at = (table.addr & 0xffff_ffff) as u32 + AT as u32 + 64;
        for (k, w) in [frame::views::VIEW_TAG, at, 1 << 30 | 64 << 15].iter().enumerate() {
            table.write(AT + 32 + 4 * k as u64, &w.to_le_bytes());
        }
        let rows = [[3e-5f32, 0.0, 0.0, 0.029], [0.0, -2e-5, 0.0, 0.3], [1.5e-5, 0.0, 0.0, 0.5], [0.0, 1.5e-5, 0.0, 0.5]];
        for (k, v) in rows.iter().flatten().enumerate() {
            table.write(AT + 64 + 4 * k as u64, &v.to_le_bytes());
        }
        for (k, (x, y)) in [(-32751f32, -32729f32), (32750.0, -32729.0), (32750.0, 32728.0), (-32751.0, -32729.0), (32750.0, 32728.0), (-32751.0, 32728.0)].iter().enumerate() {
            let at = 1024 + 12 * k as u64;
            table.write(at, &[0xff; 4]);
            table.write(at + 4, &x.to_le_bytes());
            table.write(at + 8, &y.to_le_bytes());
        }
    }
    // The shaders read title memory at 0x2000_0000_0000 + address, an address below 2^37: here the
    // window is moved so that the table's buffer lies at a title address below 2^32.
    let window = (table.addr >> 32) as u32;
    for code in std::iter::once(&mut t.spirv).chain(vertex.as_mut().map(|v| &mut v.spirv)) {
        let (mut moved, mut at) = (0, 5);
        while at < code.len() {
            let (op, len) = (code[at] & 0xffff, (code[at] >> 16) as usize);
            if op == 43 && len == 4 && code[at + 3] == 0x2000 {
                code[at + 3] = window;
                moved += 1;
            }
            at += len.max(1);
        }
        assert_eq!(moved, 1, "the title window's base in the shader");
    }

    let mut ok = true;
    // SAFETY: objects made on a live device, used by submissions waited for below.
    unsafe {
        let d = &g.dev;
        let image = |usage: vk::ImageUsageFlags| {
            let ci = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(vk::Format::R8G8B8A8_UNORM).extent(vk::Extent3D { width: SIDE, height: SIDE, depth: 1 }).mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
            let i = d.create_image(&ci, None).expect("vulkan");
            let req = d.get_image_memory_requirements(i);
            let props = g.instance.get_physical_device_memory_properties(g.pdev);
            let ty = (0..props.memory_type_count).find(|&k| req.memory_type_bits & (1 << k) != 0 && props.memory_types[k as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).expect("memory type");
            let m = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).expect("vulkan");
            d.bind_image_memory(i, m, 0).expect("vulkan");
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            let v = d.create_image_view(&vk::ImageViewCreateInfo::default().image(i).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R8G8B8A8_UNORM).subresource_range(range), None).expect("vulkan");
            (i, v, range)
        };
        let (tex, tex_view, range) = image(vk::ImageUsageFlags::SAMPLED);
        let (target, target_view, _) = image(vk::ImageUsageFlags::COLOR_ATTACHMENT);
        // The texture's descriptor in the inline arena and its record's entry in the placed table.
        let slot = VIEWS_AT + VIEW_ENTRIES + 631;
        heap.image_view(&g, slot, true, tex_view, vk::ImageLayout::GENERAL);
        heap.set_placed(placed_hash(RECORD[1], RECORD[2]).0, RECORD[1], RECORD[2], slot);
        let sampler = d.create_sampler(&vk::SamplerCreateInfo::default().mag_filter(vk::Filter::LINEAR).min_filter(vk::Filter::LINEAR).max_lod(vk::LOD_CLAMP_NONE), None).expect("vulkan");
        for i in 0..16 {
            heap.sampler(&g, i, sampler);
        }
        // The push block, filled by the renderer's own program from the list's roots.
        let ifaces: Vec<StageInterface<'_>> = vertex.iter().chain([&t]).map(|t| StageInterface { push_base: t.push_base, roots: &t.roots, user_words: &t.user_words, user_dwords: t.user_dwords }).collect();
        let push = PushProgram::compile(&ifaces).expect("push program");
        let base = table.addr & 0xffff_ffff;
        let mut roots = Roots::default();
        roots.set_table(0, base + AT);
        roots.set_constants(1, 0, &[5, 0]);
        let mut block = [0u32; PUSH_WORDS];
        push.fill(&roots, &PushCtx { bias: u64::from(window) << 32, zero: table.addr + 2048, tables: heap.tables.addr, heap_start: base, memory_base: 0, threads_x: 0 }, &mut block);
        println!("push block {:x?}", &block[..push.len as usize]);

        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::ALL, offset: 0, size: 256 }];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&heap.sets).push_constant_ranges(&ranges), None).expect("vulkan");
        let module = |c: &[u32]| d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(c), None).expect("vulkan");
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(module(&words(VERT))).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(module(&t.spirv)).name(c"main"),
        ];
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: SIDE, height: SIDE } };
        let view = [vk::Viewport { x: 0.0, y: 0.0, width: SIDE as f32, height: SIDE as f32, min_depth: 0.0, max_depth: 1.0 }];
        let scissor = [area];
        let (vi, ia) = (vk::PipelineVertexInputStateCreateInfo::default(), vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST));
        let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&view).scissors(&scissor);
        let rs = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&att);
        let formats = [vk::Format::R8G8B8A8_UNORM];
        let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let ci = vk::GraphicsPipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stages(&stages).vertex_input_state(&vi).input_assembly_state(&ia).viewport_state(&vp).rasterization_state(&rs).multisample_state(&ms).color_blend_state(&cb).layout(layout).push_next(&mut ri);
        let own = d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|x| x.1).expect("pipeline")[0];
        // With the title's vertex shader: each recorded state of the pair, made by the renderer.
        let mut draws = vec![("the check's own state".to_owned(), own, layout, false)];
        if let (Some((source, vs)), Some(v)) = (title, vertex.as_ref()) {
            let source = rusqlite::Connection::open_with_flags(source, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).expect("source");
            let lim = xuma_render::sampler::SamplerLimits { max_aniso: g.limits.max_sampler_anisotropy, max_bias: g.limits.max_sampler_lod_bias, custom_border: true };
            let mut pipes = xuma_render::pipelines::Pipelines::new(d, heap.sets, lim).expect("pipelines");
            let mut q = source.prepare("SELECT line FROM pipelines WHERE line LIKE ?1 AND line LIKE ?2").expect("pipelines");
            let lines: Vec<String> = q.query_map([format!("%{vs}%"), format!("%{hash}%")], |r| r.get(0)).expect("pipelines").filter_map(Result::ok).collect();
            for l in lines {
                let Some(state) = l.split("\"state\":\"").nth(1).and_then(|x| x.split('"').next()) else { continue };
                let blob: Vec<u8> = source.query_row("SELECT blob FROM states WHERE hash = ?1", [state], |r| r.get(0)).expect("state");
                let Some(gs) = frame::gfx::GraphicsState::parse(&blob) else { continue };
                if gs.rt_count != 1 || gs.rt_formats[0] != 28 || gs.samples > 1 {
                    continue;
                }
                let p = pipes.graphics(d, &[v, &t], &gs).expect("the title's pipeline");
                draws.push((format!("state {state} (blend {} {:?}, topology {}, {} inputs)", gs.blend[0].blend_enable, (gs.blend[0].src, gs.blend[0].dst), gs.topology, gs.inputs.len()), p.pipeline, p.layout, true));
            }
        }

        let queue = d.get_device_queue(g.family, 0);
        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None).expect("vulkan");
        let mut first = true;
        for (name, pipeline, layout, real) in draws {
        let c = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("vulkan")[0];
        d.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()).expect("vulkan");
        let all = |old, image| vk::ImageMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE).old_layout(old).new_layout(vk::ImageLayout::GENERAL).image(image).subresource_range(range);
        let from = if std::mem::take(&mut first) { vk::ImageLayout::UNDEFINED } else { vk::ImageLayout::GENERAL };
        let start = [all(from, tex), all(from, target)];
        d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().image_memory_barriers(&start));
        d.cmd_clear_color_image(c, tex, vk::ImageLayout::GENERAL, &vk::ClearColorValue { float32: COLOR }, &[range]);
        let between = [all(vk::ImageLayout::GENERAL, tex)];
        d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().image_memory_barriers(&between));
        let color = [vk::RenderingAttachmentInfo::default().image_view(target_view).image_layout(vk::ImageLayout::GENERAL).load_op(vk::AttachmentLoadOp::CLEAR).store_op(vk::AttachmentStoreOp::STORE)];
        d.cmd_begin_rendering(c, &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color));
        g.db.cmd_bind_descriptor_buffers(c, &heap.bindings());
        d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipeline);
        g.db.cmd_set_descriptor_buffer_offsets(c, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[0, 1], &[0, 0]);
        let bytes: Vec<u8> = block.iter().flat_map(|w| w.to_le_bytes()).collect();
        d.cmd_push_constants(c, layout, vk::ShaderStageFlags::ALL, 0, &bytes[..4 * push.len as usize]);
        if real {
            g.db.cmd_bind_descriptor_buffer_embedded_samplers(c, vk::PipelineBindPoint::GRAPHICS, layout, 2);
            // (The renderer's viewport: the title's clip space, y up.)
            d.cmd_set_viewport_with_count(c, &[vk::Viewport { x: 0.0, y: SIDE as f32, width: SIDE as f32, height: -(SIDE as f32), min_depth: 0.0, max_depth: 1.0 }]);
            d.cmd_set_scissor_with_count(c, &scissor);
            d.cmd_set_stencil_reference(c, vk::StencilFaceFlags::FRONT_AND_BACK, 0);
            d.cmd_set_blend_constants(c, &[1.0; 4]);
            d.cmd_set_depth_bounds(c, 0.0, 1.0);
            d.cmd_set_primitive_topology(c, vk::PrimitiveTopology::TRIANGLE_LIST);
            d.cmd_set_primitive_restart_enable(c, false);
            d.cmd_bind_vertex_buffers2(c, 0, &[table.buf], &[1024], Some(&[72]), Some(&[12]));
            d.cmd_draw(c, 6, 1, 0, 0);
        } else {
            d.cmd_draw(c, 3, 1, 0, 0);
        }
        d.cmd_end_rendering(c);
        let after = [all(vk::ImageLayout::GENERAL, target)];
        d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().image_memory_barriers(&after));
        let region = vk::BufferImageCopy::default().image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 }).image_extent(vk::Extent3D { width: SIDE, height: SIDE, depth: 1 });
        d.cmd_copy_image_to_buffer(c, target, vk::ImageLayout::GENERAL, out.buf, &[region]);
        d.end_command_buffer(c).expect("vulkan");
        d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[c])], vk::Fence::null()).expect("vulkan");
        d.queue_wait_idle(queue).expect("vulkan");
        // The mapped readback buffer, written by the copy waited for above.
        let px = std::slice::from_raw_parts(out.ptr, (SIDE * SIDE * 4) as usize);
        let mid = &px[((SIDE / 2 * SIDE + SIDE / 2) * 4) as usize..][..4];
        let want = COLOR.map(|c| (c * 255.0).round() as u8);
        let right = mid.iter().zip(want).all(|(a, b)| a.abs_diff(b) <= 1);
        ok &= right;
        println!("{name}: {mid:?}, the texture holds {want:?}: {}", if right { "ok" } else { "WRONG" });
        }
    }
    println!("xr-draw-probe: {hash}: {}", if ok { "ok" } else { "WRONG" });
    std::process::exit(i32::from(!ok));
}
