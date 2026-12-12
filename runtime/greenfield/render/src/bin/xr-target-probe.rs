//! Whether render targets bound page by page keep the driver's compression (docs/xuma/audit/memory.md
//! M20): the same draws, timed by GPU timestamps, into targets made the ways the renderer may make
//! them, at 2560x1440:
//! * `plain`: one allocation, bound whole (the driver's preferred form for attachments);
//! * `plain mutable`: as the renderer makes colour targets today (MUTABLE_FORMAT | EXTENDED_USAGE,
//!   no format list);
//! * `listed mutable`: MUTABLE_FORMAT with a format list of the views a typeless target takes;
//! * `sparse`: SPARSE_BINDING | SPARSE_ALIASED, bound by opaque binds of one sparse block each
//!   onto scattered blocks of a pool (the M20 design: card pages keyed by the title's physical
//!   pages, shared by every image over them);
//! * `sparse mutable`, `sparse listed`: the same with the colour target's mutable forms.
//! * `fresh listed`: listed mutable, taken from UNDEFINED at every round (as after a discard);
//! * `shared @N`: listed mutable in a non-dedicated allocation, at offset N (MiB), alone;
//! * `aliased @N <init>`: the same, sharing the allocation with an R32_UINT image (from offset 0)
//!   written before each round; the target taken from UNDEFINED and initialised by `<init>`: a
//!   clear by the load operation (`load-clear`), a clear command (`clear-cmd`), or nothing (the
//!   first pass's load operation DONT_CARE, every texel written by the opaque phase: `dont-care`).
//!   The M20 card pool without sparse binds; the shared memory is sized and typed from both
//!   images' requirements (their ends, the intersection of their memory types).
//!
//! Phases, each `ROUNDS` times, the median printed:
//! * colour: a clear by the attachment's load operation; `DRAWS` opaque full-screen draws; `DRAWS`
//!   additive blended draws (each reads the target);
//! * depth: a clear; `DRAWS` draws that pass the test and write; `DRAWS` draws behind them that
//!   fail it (a hierarchical-depth reject where the depth metadata is kept).
//!
//! Reading: where the metadata is kept the clear costs almost nothing, the blended and rejected
//! draws cost a fraction of the uncompressed form's. The image's memory requirements are printed
//! too: a size larger than the texels' is the metadata. Prints only; exit 0.

use std::sync::Arc;

use ash::vk;
use xuma_render::gpu::Gpu;

const VERT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/probe_target.spv"));
const FRAG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/probe_target_frag.spv"));
const W: u32 = 2560;
const H: u32 = 1440;
const DRAWS: u32 = 64;
const ROUNDS: usize = 9;

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// How an aliased target taken from UNDEFINED is initialised in the first (timed "clear") phase.
#[derive(Clone, Copy, PartialEq)]
enum Init {
    LoadClear,
    ClearCmd,
    DontCare,
    /// Nothing: UNDEFINED, then the load operation LOAD (what follows a discard in the renderer
    /// when the title draws without a clear).
    Load,
}

#[derive(Clone, Copy, PartialEq)]
enum Form {
    Plain,
    PlainMutable,
    PlainListed,
    /// Listed mutable, from UNDEFINED at every round.
    Fresh,
    Sparse,
    SparseMutable,
    SparseListed,
    /// Listed mutable in a non-dedicated allocation at byte offset `at`; with `other`, sharing it
    /// with an image of another format written before each round, taken from UNDEFINED and
    /// initialised by `init` (the M20 card pool).
    Shared { at: u64, other: bool, init: Init },
    /// Listed mutable, alone in a non-dedicated allocation of `block` bytes (0: exactly its
    /// size) at offset 0, from UNDEFINED at every round when `fresh`.
    Block { block: u64, fresh: bool },
}

impl Form {
    fn name(self) -> String {
        match self {
            Form::Plain => "plain".into(),
            Form::PlainMutable => "plain mutable".into(),
            Form::PlainListed => "listed mutable".into(),
            Form::Fresh => "fresh listed".into(),
            Form::Sparse => "sparse".into(),
            Form::SparseMutable => "sparse mutable".into(),
            Form::SparseListed => "sparse listed".into(),
            Form::Shared { at, other: false, .. } => format!("shared @{}", at >> 20),
            Form::Block { block: 0, fresh } => format!("exact @0{}", if fresh { " fresh" } else { "" }),
            Form::Block { block, fresh } => format!("block {}M @0{}", block >> 20, if fresh { " fresh" } else { "" }),
            Form::Shared { at, other: true, init } => format!(
                "aliased @{} {}",
                at >> 20,
                match init {
                    Init::LoadClear => "load-clear",
                    Init::ClearCmd => "clear-cmd",
                    Init::DontCare => "dont-care",
                    Init::Load => "load",
                }
            ),
        }
    }
    fn sparse(self) -> bool {
        matches!(self, Form::Sparse | Form::SparseMutable | Form::SparseListed)
    }
    fn mutable(self) -> bool {
        !matches!(self, Form::Plain | Form::Sparse)
    }
    fn listed(self) -> bool {
        matches!(self, Form::PlainListed | Form::SparseListed | Form::Fresh | Form::Shared { .. } | Form::Block { .. })
    }
    /// Taken from UNDEFINED at every round.
    fn fresh(self) -> bool {
        matches!(self, Form::Fresh | Form::Shared { other: true, .. } | Form::Block { fresh: true, .. })
    }
    fn init(self) -> Init {
        match self {
            Form::Shared { other: true, init, .. } => init,
            _ => Init::LoadClear,
        }
    }
}

struct Target {
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
    size: u64,
    align: u64,
    stencil: bool,
    /// Aliased: the other image over the same memory (cleared before each round).
    other: Option<vk::Image>,
    /// Taken from UNDEFINED at every round, and how it is initialised then.
    fresh: bool,
    init: Init,
}

/// The same-size views a typeless colour target of `format` takes (a UNORM/SRGB pair, the typed
/// forms of a 64-bit texel).
fn listed(format: vk::Format) -> Vec<vk::Format> {
    match format {
        vk::Format::R8G8B8A8_UNORM => vec![vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB],
        vk::Format::R16G16B16A16_SFLOAT => vec![vk::Format::R16G16B16A16_SFLOAT, vk::Format::R16G16B16A16_UNORM],
        f => vec![f],
    }
}

fn main() {
    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem.clone());
    // SAFETY: objects made on the live device, used by submissions waited for, destroyed at the end.
    unsafe {
        let d = &g.dev;
        let fam = g.instance.get_physical_device_queue_family_properties(g.pdev)[g.family as usize];
        assert!(fam.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING), "the renderer's queue family binds sparse memory");
        assert!(fam.timestamp_valid_bits > 0, "timestamps on the renderer's queue");
        let queue = d.get_device_queue(g.family, 0);
        let period = f64::from(g.limits.timestamp_period);
        let props = g.instance.get_physical_device_memory_properties(g.pdev);
        let local = |bits: u32| (0..props.memory_type_count).find(|&k| bits & (1 << k) != 0 && props.memory_types[k as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)).expect("a device-local memory type");

        let make = |format: vk::Format, depth: bool, form: Form| -> Option<Target> {
            type U = vk::ImageUsageFlags;
            let mut usage = U::SAMPLED | U::TRANSFER_SRC | U::TRANSFER_DST;
            usage |= if depth { U::DEPTH_STENCIL_ATTACHMENT } else { U::COLOR_ATTACHMENT };
            let mut flags = vk::ImageCreateFlags::empty();
            if form.sparse() {
                flags |= vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_ALIASED;
            }
            if form.mutable() && !depth {
                flags |= vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            }
            let list = listed(format);
            let mut fl = vk::ImageFormatListCreateInfo::default().view_formats(&list);
            let mut ci = vk::ImageCreateInfo::default().flags(flags).image_type(vk::ImageType::TYPE_2D).format(format).extent(vk::Extent3D { width: W, height: H, depth: 1 }).mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage);
            if form.listed() && !depth {
                ci = ci.push_next(&mut fl);
            }
            let image = match d.create_image(&ci, None) {
                Ok(i) => i,
                Err(e) => {
                    println!("{format:?} {}: not made: {e}", form.name());
                    return None;
                }
            };
            let req = d.get_image_memory_requirements(image);
            let ty = local(req.memory_type_bits);
            let memory;
            let mut other = None;
            if form.sparse() {
                // A pool of the image's size; block k of the image onto a scattered block of it.
                memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None).expect("pool");
                let n = req.size.div_ceil(req.alignment);
                let stride = (1..n).rev().find(|s| gcd(*s, n) == 1 && *s > n / 3).unwrap_or(1);
                assert_eq!(req.size % req.alignment, 0, "a sparse image of whole blocks");
                let binds: Vec<vk::SparseMemoryBind> = (0..n).map(|k| vk::SparseMemoryBind::default().resource_offset(k * req.alignment).size(req.alignment).memory(memory).memory_offset((k * stride) % n * req.alignment)).collect();
                let scattered = {
                    let mut used: Vec<u64> = binds.iter().map(|b| b.memory_offset).collect();
                    used.sort_unstable();
                    used.dedup();
                    used.len() as u64 == n
                };
                assert!(scattered, "a permutation of the pool's blocks");
                let opaque = [vk::SparseImageOpaqueMemoryBindInfo::default().image(image).binds(&binds)];
                let info = vk::BindSparseInfo::default().image_opaque_binds(&opaque);
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
                d.queue_bind_sparse(queue, &[info], fence).expect("bind sparse");
                d.wait_for_fences(&[fence], true, u64::MAX).expect("bind");
                d.destroy_fence(fence, None);
            } else if let Form::Block { block, .. } = form {
                memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(block.max(req.size)).memory_type_index(ty), None).expect("memory");
                d.bind_image_memory(image, memory, 0).expect("bind");
            } else if let Form::Shared { at, other: with, .. } = form {
                // One non-dedicated allocation; the target `at` in; with `with`, the other image
                // (R32_UINT, the same extent) from its start: they overlap over most of their
                // bytes. Sized and typed from both images' requirements (M20 checks the same).
                let o = with.then(|| {
                    let oci = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(vk::Format::R32_UINT).extent(vk::Extent3D { width: W, height: H, depth: 1 }).mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::STORAGE);
                    let o = d.create_image(&oci, None).expect("other image");
                    (o, d.get_image_memory_requirements(o))
                });
                assert_eq!(at % req.alignment, 0, "the target's offset is aligned");
                let (bits, end) = o.map_or((req.memory_type_bits, at + req.size), |(_, r)| (req.memory_type_bits & r.memory_type_bits, (at + req.size).max(r.size)));
                if bits == 0 {
                    println!("{format:?} {}: no memory type both images take", form.name());
                    o.map(|x| d.destroy_image(x.0, None));
                    d.destroy_image(image, None);
                    return None;
                }
                memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(end).memory_type_index(local(bits)), None).expect("memory");
                d.bind_image_memory(image, memory, at).expect("bind");
                if let Some((o, _)) = o {
                    d.bind_image_memory(o, memory, 0).expect("bind other");
                    other = Some(o);
                }
            } else {
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
                memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut dedicated), None).expect("memory");
                d.bind_image_memory(image, memory, 0).expect("bind");
            }
            let aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
            // (The view: the depth aspect; the barriers take every aspect of the format.)
            let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            let view = d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D).format(format).subresource_range(range), None).expect("view");
            Some(Target { image, view, memory, size: req.size, align: req.alignment, stencil: format == vk::Format::D32_SFLOAT_S8_UINT, other, fresh: form.fresh(), init: form.init() })
        };

        let push_range = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, offset: 0, size: 32 }];
        let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push_range), None).expect("layout");
        let vm = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words(VERT)), None).expect("vert");
        let fm = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words(FRAG)), None).expect("frag");
        let pipeline = |color: Option<(vk::Format, bool)>, depth: Option<vk::Format>| {
            let stages_all = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vm).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fm).name(c"main"),
            ];
            let stages = if color.is_some() { &stages_all[..] } else { &stages_all[..1] };
            let view = [vk::Viewport { x: 0.0, y: 0.0, width: W as f32, height: H as f32, min_depth: 0.0, max_depth: 1.0 }];
            let scissor = [vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: H } }];
            let (vi, ia) = (vk::PipelineVertexInputStateCreateInfo::default(), vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST));
            let vp = vk::PipelineViewportStateCreateInfo::default().viewports(&view).scissors(&scissor);
            let rs = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
            let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blend = color.is_some_and(|c| c.1);
            let att = [vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(blend)
                .src_color_blend_factor(vk::BlendFactor::ONE)
                .dst_color_blend_factor(vk::BlendFactor::ONE)
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(vk::BlendFactor::ONE)
                .dst_alpha_blend_factor(vk::BlendFactor::ONE)
                .alpha_blend_op(vk::BlendOp::ADD)];
            let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(if color.is_some() { &att[..] } else { &att[..0] });
            let ds = vk::PipelineDepthStencilStateCreateInfo::default().depth_test_enable(depth.is_some()).depth_write_enable(depth.is_some()).depth_compare_op(vk::CompareOp::LESS);
            let cf: Vec<vk::Format> = color.map(|c| c.0).into_iter().collect();
            let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&cf).depth_attachment_format(depth.unwrap_or(vk::Format::UNDEFINED));
            let ci = vk::GraphicsPipelineCreateInfo::default().stages(stages).vertex_input_state(&vi).input_assembly_state(&ia).viewport_state(&vp).rasterization_state(&rs).multisample_state(&ms).color_blend_state(&cb).depth_stencil_state(&ds).layout(layout).push_next(&mut ri);
            d.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|x| x.1).expect("pipeline")[0]
        };

        let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).expect("pool");
        let c = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
        let qp = d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(8), None).expect("queries");
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: W, height: H } };
        let push = |c: vk::CommandBuffer, z: f32, rgba: [f32; 4]| {
            let mut b = [0u8; 32];
            b[..4].copy_from_slice(&z.to_le_bytes());
            for (k, v) in rgba.iter().enumerate() {
                b[16 + 4 * k..20 + 4 * k].copy_from_slice(&v.to_le_bytes());
            }
            d.cmd_push_constants(c, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, &b);
        };
        // One round: phases 0..3 between timestamps 0..3; the times in ms.
        let round = |t: &Target, depth: bool, pipes: &[vk::Pipeline; 2], first: bool| -> [f64; 3] {
            d.reset_command_buffer(c, vk::CommandBufferResetFlags::empty()).expect("reset");
            d.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            d.cmd_reset_query_pool(c, qp, 0, 8);
            // Aliased: the other image writes the shared bytes, then the target is taken from
            // UNDEFINED (the title's discard).
            let first = first || t.fresh;
            if let Some(o) = t.other {
                let all = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
                let b = [vk::ImageMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::CLEAR).dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).image(o).subresource_range(all)];
                d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().image_memory_barriers(&b));
                d.cmd_clear_color_image(c, o, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { uint32: [0xdead_beef; 4] }, &[all]);
                let m = [vk::MemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::CLEAR).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE).dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().memory_barriers(&m));
            }
            let (aspect, layout_att, stage, access) = if depth {
                let stencil = if t.stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::empty() };
                (vk::ImageAspectFlags::DEPTH | stencil, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            } else {
                (vk::ImageAspectFlags::COLOR, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_READ | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            };
            let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
            let barrier = |old| [vk::ImageMemoryBarrier2::default().src_stage_mask(stage).src_access_mask(access).dst_stage_mask(stage).dst_access_mask(access).old_layout(old).new_layout(layout_att).image(t.image).subresource_range(range)];
            let init = if depth { Init::LoadClear } else { t.init };
            d.cmd_write_timestamp2(c, vk::PipelineStageFlags2::ALL_COMMANDS, qp, 0);
            if init == Init::ClearCmd && first {
                // UNDEFINED -> a clear command -> the attachment layout.
                let to = [vk::ImageMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS).src_access_mask(vk::AccessFlags2::MEMORY_WRITE).dst_stage_mask(vk::PipelineStageFlags2::CLEAR).dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).image(t.image).subresource_range(range)];
                d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().image_memory_barriers(&to));
                d.cmd_clear_color_image(c, t.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] }, &[range]);
                let back = [vk::ImageMemoryBarrier2::default().src_stage_mask(vk::PipelineStageFlags2::CLEAR).src_access_mask(vk::AccessFlags2::TRANSFER_WRITE).dst_stage_mask(stage).dst_access_mask(access).old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(layout_att).image(t.image).subresource_range(range)];
                d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().image_memory_barriers(&back));
            } else {
                d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().image_memory_barriers(&barrier(if first { vk::ImageLayout::UNDEFINED } else { layout_att })));
            }
            let attach = |load| {
                let clear = if depth { vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } } } else { vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } } };
                vk::RenderingAttachmentInfo::default().image_view(t.view).image_layout(layout_att).load_op(load).store_op(vk::AttachmentStoreOp::STORE).clear_value(clear)
            };
            let begin = |load| {
                let a = [attach(load)];
                let info = vk::RenderingInfo::default().render_area(area).layer_count(1);
                if depth {
                    d.cmd_begin_rendering(c, &info.depth_attachment(&a[0]));
                } else {
                    d.cmd_begin_rendering(c, &info.color_attachments(&a));
                }
            };
            let between = || d.cmd_pipeline_barrier2(c, &vk::DependencyInfo::default().image_memory_barriers(&barrier(layout_att)));
            begin(match init {
                Init::LoadClear => vk::AttachmentLoadOp::CLEAR,
                Init::ClearCmd => vk::AttachmentLoadOp::LOAD,
                Init::DontCare => vk::AttachmentLoadOp::DONT_CARE,
                Init::Load => vk::AttachmentLoadOp::LOAD,
            });
            d.cmd_end_rendering(c);
            d.cmd_write_timestamp2(c, vk::PipelineStageFlags2::ALL_COMMANDS, qp, 1);
            between();
            for (k, &p) in pipes.iter().enumerate() {
                begin(vk::AttachmentLoadOp::LOAD);
                d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, p);
                for i in 0..DRAWS {
                    // Depth: the first phase moves nearer at each draw (every draw passes and
                    // writes); the second stays behind all of it (every draw fails).
                    let z = if k == 0 { 0.99 - 0.4 * i as f32 / DRAWS as f32 } else { 0.95 };
                    push(c, z, [0.25, 0.125, 0.0625, 0.0]);
                    d.cmd_draw(c, 3, 1, 0, 0);
                }
                d.cmd_end_rendering(c);
                d.cmd_write_timestamp2(c, vk::PipelineStageFlags2::ALL_COMMANDS, qp, 2 + k as u32);
                between();
            }
            d.end_command_buffer(c).expect("end");
            d.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[c])], vk::Fence::null()).expect("submit");
            d.queue_wait_idle(queue).expect("wait");
            let mut ts = [0u64; 4];
            d.get_query_pool_results(qp, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).expect("timestamps");
            let ms = |a: u64, b: u64| (b.wrapping_sub(a) as f64) * period / 1e6;
            [ms(ts[0], ts[1]), ms(ts[1], ts[2]), ms(ts[2], ts[3])]
        };

        let colour = [vk::Format::R8G8B8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT, vk::Format::B10G11R11_UFLOAT_PACK32];
        const M: u64 = 1 << 20;
        let aliased = |at, init| Form::Shared { at, other: true, init };
        let alone = |at| Form::Shared { at, other: false, init: Init::LoadClear };
        let colour_forms = [
            Form::Plain,
            Form::PlainMutable,
            Form::PlainListed,
            Form::Fresh,
            Form::Sparse,
            Form::SparseMutable,
            Form::SparseListed,
            alone(0),
            alone(M),
            alone(2 * M),
            aliased(0, Init::LoadClear),
            aliased(M, Init::LoadClear),
            aliased(2 * M, Init::LoadClear),
            aliased(2 * M, Init::ClearCmd),
            aliased(2 * M, Init::DontCare),
            aliased(2 * M, Init::Load),
            Form::Shared { at: 2 * M, other: false, init: Init::LoadClear },
            Form::Block { block: 0, fresh: false },
            Form::Block { block: 0, fresh: true },
            Form::Block { block: 256 * M, fresh: false },
            Form::Block { block: 256 * M, fresh: true },
        ];
        let depth_forms = [
            Form::Plain,
            Form::Fresh,
            Form::Sparse,
            alone(0),
            alone(M),
            alone(2 * M),
            aliased(M, Init::LoadClear),
            aliased(2 * M, Init::LoadClear),
            Form::Block { block: 0, fresh: false },
            Form::Block { block: 0, fresh: true },
            Form::Block { block: 256 * M, fresh: false },
            Form::Block { block: 256 * M, fresh: true },
        ];
        println!("{W}x{H}, {DRAWS} full-screen draws a phase, median of {ROUNDS} rounds; GPU ms");
        for (format, depth) in colour.iter().map(|&f| (f, false)).chain([(vk::Format::D32_SFLOAT, true), (vk::Format::D32_SFLOAT_S8_UINT, true), (vk::Format::D16_UNORM, true)]) {
            let pipes = if depth { [pipeline(None, Some(format)), pipeline(None, Some(format))] } else { [pipeline(Some((format, false)), None), pipeline(Some((format, true)), None)] };
            let (p1, p2) = if depth { ("pass", "reject") } else { ("opaque", "blend") };
            for &form in if depth { &depth_forms[..] } else { &colour_forms[..] } {
                let Some(t) = make(format, depth, form) else { continue };
                let mut runs: Vec<[f64; 3]> = (0..ROUNDS).map(|r| round(&t, depth, &pipes, r == 0)).collect();
                let med = |k: usize, runs: &mut Vec<[f64; 3]>| {
                    runs.sort_by(|a, b| a[k].total_cmp(&b[k]));
                    runs[ROUNDS / 2][k]
                };
                let (clear, a, b) = (med(0, &mut runs), med(1, &mut runs), med(2, &mut runs));
                let texels = u64::from(W) * u64::from(H) * bytes_per_texel(format);
                println!("{format:?} {:>24}: size {:>9} (texels {texels}, +{:.1}%) align {:>6} | clear {clear:7.3} | {p1} {a:7.3} | {p2} {b:7.3}", form.name(), t.size, (t.size as f64 / texels as f64 - 1.0) * 100.0, t.align);
                d.destroy_image_view(t.view, None);
                d.destroy_image(t.image, None);
                if let Some(o) = t.other {
                    d.destroy_image(o, None);
                }
                d.free_memory(t.memory, None);
            }
            for p in pipes {
                d.destroy_pipeline(p, None);
            }
        }
        d.destroy_query_pool(qp, None);
        d.destroy_command_pool(pool, None);
        d.destroy_shader_module(vm, None);
        d.destroy_shader_module(fm, None);
        d.destroy_pipeline_layout(layout, None);
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn bytes_per_texel(f: vk::Format) -> u64 {
    match f {
        vk::Format::R16G16B16A16_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => 8,
        vk::Format::D16_UNORM => 2,
        _ => 4,
    }
}
