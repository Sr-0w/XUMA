//! A write through one identity of a depth texture read through the other, on the real device
//! (docs/xuma/audit/memory.md M1, twin.rs): a 2560x1440 D16S8 texture made for depth and
//! unordered access, as the title's tiled lighting makes its class buffer.
//!
//! 1. Its unordered views of plane 0 (R16_UNORM) and plane 1 (R8_UINT) are made by the
//!    production entry (`Images::view`): each a view of a colour twin.
//! 2. A: the twins are written (a clear stands for the compute pass's stores), then the title's
//!    barrier out of unordered access into a depth read (`twin::at_barriers`, the call the list
//!    builder makes). B: the depth and stencil aspects are read back: they hold what was written
//!    through the twins.
//! 3. The other way: the depth texture is written as a depth target is (a depth clear), the
//!    title's barrier from depth write into unordered access, and the twins read back hold it.
//!
//! Exit code 0 when every check holds.

use std::sync::Arc;

use ash::vk;
use frame::d3d::{ResBarrier, ResourceDesc};
use frame::texture::{TexKey, TextureInfo};
use xuma_render::gpu::{Gpu, Place};
use xuma_render::images::Images;
use xuma_render::tape::{MemBarrier, Op, Scratch, Tape};
use xuma_render::twin::{Twin, Twins};

const W: u32 = 2560;
const H: u32 = 1440;

struct One(Twin);
impl Twins for One {
    fn twin(&self, id: u64) -> Option<&Twin> {
        (id == 1).then_some(&self.0)
    }
}

fn main() {
    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem.clone());
    let db = ash::ext::descriptor_buffer::Device::new(&g.instance, &g.dev);
    let mesh = ash::ext::mesh_shader::Device::new(&g.instance, &g.dev);
    // SAFETY: queue and pool of the live device.
    let queue = unsafe { g.dev.get_device_queue(g.family, 0) };
    let pool = unsafe { g.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family), None) }.expect("pool");
    let mut failures = 0;
    let mut check = |ok: bool, what: &str| {
        println!("{} {what}", if ok { "ok  " } else { "FAIL" });
        failures += u32::from(!ok);
    };

    // DXGI 118 (D16_UNORM_S8_UINT), depth-stencil and unordered access.
    let desc = ResourceDesc { dimension: 3, alignment: 0, width: u64::from(W), height: H, depth_or_array: 1, mips: 1, format: 118, samples: 1, quality: 0, layout: 0, flags: 2 | 4 };
    let info = TextureInfo::build(TexKey::Object(1), desc, Some(0x3_0000_0000), None, 0).expect("texture info");
    let mut images = Images::default();
    images.make(&g, 1, info).expect("depth image");
    // UAV words: format, dimension (texture 2D), mip slice, plane slice.
    let plane0 = images.view(&g, 1, false, Some(&[56, 4, 0, 0, 0, 0, 0, 0, 0, 0]));
    let plane1 = images.view(&g, 1, false, Some(&[62, 4, 0, 1, 0, 0, 0, 0, 0, 0]));
    check(plane0.is_some() && plane1.is_some(), "unordered views of both planes of a D16S8 texture are made");
    check(images.stats.twins.0 == 1 && images.stats.twins_refused == 0, "through one twin, nothing refused");
    let (fresh, mut twins, _) = images.take_twins();
    check(fresh.len() == 2 && twins.len() == 1, "two plane images given out once");
    let Some((_, twin)) = twins.pop() else { std::process::exit(1) };
    let depth = images.get(1).expect("made").image;
    let cat = One(twin);
    let t = &cat.0;
    let read = g.buffer(umem::budget::Account::TextureCopy, u64::from(W * H) * 3, vk::BufferUsageFlags::TRANSFER_DST, Place::Host).expect("read-back buffer");

    type S = vk::PipelineStageFlags2;
    type A = vk::AccessFlags2;
    let all = MemBarrier { src_stage: S::ALL_COMMANDS, src_access: A::MEMORY_WRITE, dst_stage: S::ALL_COMMANDS, dst_access: A::MEMORY_READ | A::MEMORY_WRITE };
    let run = |tape: &Tape, layouts: bool| {
        // SAFETY: one-time command buffer; every handle lives until the wait.
        unsafe {
            let cb = g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).expect("cb")[0];
            g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).expect("begin");
            if layouts {
                let general = |image, aspect_mask| {
                    vk::ImageMemoryBarrier2::default()
                        .dst_stage_mask(S::ALL_COMMANDS)
                        .dst_access_mask(A::MEMORY_WRITE | A::MEMORY_READ)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .image(image)
                        .subresource_range(vk::ImageSubresourceRange { aspect_mask, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 })
                };
                let b = [general(depth, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL), general(fresh[0], vk::ImageAspectFlags::COLOR), general(fresh[1], vk::ImageAspectFlags::COLOR)];
                g.dev.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b));
            }
            tape.record(&g.dev, &db, &mesh, None, None, None, cb, &mut Scratch::default());
            g.dev.end_command_buffer(cb).expect("end");
            let fence = g.dev.create_fence(&vk::FenceCreateInfo::default(), None).expect("fence");
            let cbs = [cb];
            g.dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).expect("submit");
            g.dev.wait_for_fences(&[fence], true, u64::MAX).expect("wait");
            g.dev.destroy_fence(fence, None);
            g.dev.free_command_buffers(pool, &[cb]);
        }
    };
    let whole = |aspect_mask| vk::ImageSubresourceRange { aspect_mask, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
    let to_read = |tape: &mut Tape, image, aspect, at: u64| {
        let r = vk::BufferImageCopy { buffer_offset: at, image_subresource: vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 }, image_extent: vk::Extent3D { width: W, height: H, depth: 1 }, ..Default::default() };
        tape.copy_from_image(image, read.buf, &[r]);
    };
    // SAFETY: the read-back buffer is mapped host memory, read after the GPU is done.
    let bytes = || unsafe { std::slice::from_raw_parts(read.ptr, (W * H * 3) as usize) }.to_vec();
    let px = |b: &[u8], i: usize| u16::from_le_bytes([b[2 * i], b[2 * i + 1]]);

    // A: classes stored through the twins (0.25 in plane 0, 0x5a in plane 1), then the barrier
    // out of unordered access into a depth read; B: the depth texture's planes.
    let mut tape = Tape::default();
    tape.op(Op::ClearColor { image: t.planes[0].image, value: vk::ClearColorValue { float32: [0.25, 0.0, 0.0, 0.0] }, range: whole(vk::ImageAspectFlags::COLOR) });
    tape.op(Op::ClearColor { image: t.planes[1].image, value: vk::ClearColorValue { uint32: [0x5a, 0, 0, 0] }, range: whole(vk::ImageAspectFlags::COLOR) });
    // (The stores were the compute pass's: done before the title's barrier.)
    tape.barrier(&[MemBarrier { src_stage: S::ALL_TRANSFER, src_access: A::TRANSFER_WRITE, dst_stage: S::COMPUTE_SHADER, dst_access: A::SHADER_STORAGE_READ }], &[]);
    let n = xuma_render::twin::at_barriers(&mut tape, &cat, &[ResBarrier::Transition { resource: 1, subresource: 0xffff_ffff, before: 0x8, after: 0x20, flags: 0 }]);
    tape.barrier(&[all], &[]);
    to_read(&mut tape, depth, vk::ImageAspectFlags::DEPTH, 0);
    to_read(&mut tape, depth, vk::ImageAspectFlags::STENCIL, u64::from(W * H) * 2);
    run(&tape, true);
    let b = bytes();
    let depth_ok = (0..(W * H) as usize).all(|i| px(&b, i).abs_diff(16384) <= 1);
    let stencil_ok = b[(W * H * 2) as usize..].iter().all(|&s| s == 0x5a);
    check(n == 2, "the barrier out of unordered access copies both planes");
    check(depth_ok, "the depth plane reads what was stored through its R16 twin");
    check(stencil_ok, "the stencil plane reads what was stored through its R8 twin");

    // The other way: a depth clear (0.75, stencil 0x33), then the barrier into unordered access.
    let mut tape = Tape::default();
    tape.op(Op::ClearDepth { image: depth, value: vk::ClearDepthStencilValue { depth: 0.75, stencil: 0x33 }, range: whole(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) });
    tape.barrier(&[MemBarrier { src_stage: S::ALL_TRANSFER, src_access: A::TRANSFER_WRITE, dst_stage: S::LATE_FRAGMENT_TESTS, dst_access: A::DEPTH_STENCIL_ATTACHMENT_READ }], &[]);
    let n = xuma_render::twin::at_barriers(&mut tape, &cat, &[ResBarrier::Transition { resource: 1, subresource: 0xffff_ffff, before: 0x10, after: 0x8, flags: 0 }]);
    tape.barrier(&[all], &[]);
    to_read(&mut tape, t.planes[0].image, vk::ImageAspectFlags::COLOR, 0);
    to_read(&mut tape, t.planes[1].image, vk::ImageAspectFlags::COLOR, u64::from(W * H) * 2);
    run(&tape, false);
    let b = bytes();
    check(n == 2, "the barrier into unordered access copies both planes");
    check((0..(W * H) as usize).all(|i| px(&b, i).abs_diff(49151) <= 1), "the R16 twin reads the depth plane");
    check(b[(W * H * 2) as usize..].iter().all(|&s| s == 0x33), "the R8 twin reads the stencil plane");

    // Only the stencil plane named (subresource 1): the depth plane's twin is left alone.
    let mut tape = Tape::default();
    let n = xuma_render::twin::at_barriers(&mut tape, &cat, &[ResBarrier::Transition { resource: 1, subresource: 1, before: 0x8, after: 0x20, flags: 0 }]);
    check(n == 1, "a barrier naming one plane copies that plane only");

    g.destroy(read);
    images.gone(1, 0);
    images.completed(&g, 0);
    // SAFETY: every command buffer of the pool was waited for and freed.
    unsafe { g.dev.destroy_command_pool(pool, None) };
    if failures > 0 {
        eprintln!("{failures} check(s) failed");
        std::process::exit(1);
    }
}
