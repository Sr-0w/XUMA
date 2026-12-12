//! What the device offers for streamed textures as one image with levels bound as they stream
//! (docs/xuma/audit/memory.md M7): sparse residency of 2D images, the block shapes and the mip tail
//! of the title's typical streamed textures. Prints only; makes and destroys one image per shape.

use std::sync::Arc;

use ash::vk;
use xuma_render::gpu::Gpu;

fn main() {
    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem.clone());
    // SAFETY: queries on the live physical device; the images are made and destroyed here.
    unsafe {
        let f = g.instance.get_physical_device_features(g.pdev);
        let p = g.instance.get_physical_device_properties(g.pdev).sparse_properties;
        println!(
            "features: sparseBinding {} sparseResidencyImage2D {} sparseResidencyAliased {} | properties: standard2DBlockShape {} alignedMipSize {} nonResidentStrict {}",
            f.sparse_binding, f.sparse_residency_image2_d, f.sparse_residency_aliased, p.residency_standard2_d_block_shape, p.residency_aligned_mip_size, p.residency_non_resident_strict
        );
        type U = vk::ImageUsageFlags;
        let usage = U::SAMPLED | U::TRANSFER_DST | U::TRANSFER_SRC;
        for (name, format, side, mips) in [("BC7", vk::Format::BC7_UNORM_BLOCK, 4096u32, 13u32), ("BC1", vk::Format::BC1_RGBA_UNORM_BLOCK, 2048, 12), ("RGBA8", vk::Format::R8G8B8A8_UNORM, 2048, 12)] {
            let props = g.instance.get_physical_device_sparse_image_format_properties(g.pdev, format, vk::ImageType::TYPE_2D, vk::SampleCountFlags::TYPE_1, usage, vk::ImageTiling::OPTIMAL);
            for sp in &props {
                println!("{name}: granularity {:?} flags {:?} aspect {:?}", sp.image_granularity, sp.flags, sp.aspect_mask);
            }
            let flags = vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY | vk::ImageCreateFlags::MUTABLE_FORMAT;
            let ci = vk::ImageCreateInfo::default().flags(flags).image_type(vk::ImageType::TYPE_2D).format(format).extent(vk::Extent3D { width: side, height: side, depth: 1 }).mip_levels(mips).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage);
            match g.dev.create_image(&ci, None) {
                Ok(image) => {
                    let req = g.dev.get_image_memory_requirements(image);
                    let sparse = g.dev.get_image_sparse_memory_requirements(image);
                    for s in &sparse {
                        println!("{name} {side}x{side} {mips} levels: size {} align {} | mipTailFirstLod {} mipTailSize {} mipTailOffset {} stride {} | granularity {:?} flags {:?}", req.size, req.alignment, s.image_mip_tail_first_lod, s.image_mip_tail_size, s.image_mip_tail_offset, s.image_mip_tail_stride, s.format_properties.image_granularity, s.format_properties.flags);
                    }
                    g.dev.destroy_image(image, None);
                }
                Err(e) => println!("{name}: a sparse resident image is refused: {e}"),
            }
        }
    }
}
