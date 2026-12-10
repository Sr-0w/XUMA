//! vk-linprobe: what this driver allows for images with LINEAR tiling (E3 S1, pass-a-reassessment.md
//! U4 "T-A"). Query-only: no draw, no upload, no game. For each format the title's textures use, the
//! usages LINEAR tiling supports (sampled, storage, colour attachment), the largest extent, levels and
//! layers `vkGetPhysicalDeviceImageFormatProperties` allows, and for a few shapes the layout of every
//! subresource (`vkGetImageSubresourceLayout`: offset, row pitch, array pitch) of an image made with
//! LINEAR tiling and bound to nothing. Whether those layouts can be the console's linear layout over
//! the title's pages is read from this against `frame::tiling` (the console: rows on 256 bytes).
//!
//! Usage: `vk-linprobe`. Seconds; an idle machine.

use ash::vk;
use vkback::dev::Dev;

fn main() -> Result<(), String> {
    let d = Dev::new()?;
    println!("{}: images with LINEAR tiling", d.name);
    let formats: &[(vk::Format, &str)] = &[
        (vk::Format::R8G8B8A8_UNORM, "R8G8B8A8_UNORM"),
        (vk::Format::R8G8B8A8_SRGB, "R8G8B8A8_SRGB"),
        (vk::Format::B8G8R8A8_UNORM, "B8G8R8A8_UNORM"),
        (vk::Format::R16G16B16A16_SFLOAT, "R16G16B16A16_SFLOAT"),
        (vk::Format::R32_SFLOAT, "R32_SFLOAT"),
        (vk::Format::R32_UINT, "R32_UINT"),
        (vk::Format::R16_SFLOAT, "R16_SFLOAT"),
        (vk::Format::R8_UNORM, "R8_UNORM"),
        (vk::Format::B10G11R11_UFLOAT_PACK32, "B10G11R11_UFLOAT"),
        (vk::Format::A2B10G10R10_UNORM_PACK32, "A2B10G10R10_UNORM"),
        (vk::Format::BC1_RGBA_UNORM_BLOCK, "BC1_UNORM"),
        (vk::Format::BC3_UNORM_BLOCK, "BC3_UNORM"),
        (vk::Format::BC4_UNORM_BLOCK, "BC4_UNORM"),
        (vk::Format::BC5_UNORM_BLOCK, "BC5_UNORM"),
        (vk::Format::BC6H_UFLOAT_BLOCK, "BC6H_UFLOAT"),
        (vk::Format::BC7_UNORM_BLOCK, "BC7_UNORM"),
        (vk::Format::D32_SFLOAT, "D32_SFLOAT"),
    ];
    let usages = [
        (vk::ImageUsageFlags::SAMPLED, "sampled"),
        (vk::ImageUsageFlags::STORAGE, "storage"),
        (vk::ImageUsageFlags::COLOR_ATTACHMENT, "colour attachment"),
    ];
    for &(fmt, name) in formats {
        let fp = unsafe { d.instance.get_physical_device_format_properties(d.phys, fmt) };
        let feats = fp.linear_tiling_features;
        let mut line = format!("{name}: linear features {:?}", feats);
        for &(usage, uname) in &usages {
            for (ty, tname) in [(vk::ImageType::TYPE_2D, "2D"), (vk::ImageType::TYPE_3D, "3D")] {
                let r = unsafe { d.instance.get_physical_device_image_format_properties(d.phys, fmt, ty, vk::ImageTiling::LINEAR, usage, vk::ImageCreateFlags::empty()) };
                match r {
                    Ok(p) => line += &format!("; {uname} {tname}: max {}x{}x{}, levels {}, layers {}", p.max_extent.width, p.max_extent.height, p.max_extent.depth, p.max_mip_levels, p.max_array_layers),
                    Err(_) => line += &format!("; {uname} {tname}: no"),
                }
            }
        }
        println!("{line}");
    }
    // Subresource layouts of a few shapes (sampled), as the driver lays a LINEAR image out, against
    // the console's linear layout of the same description (frame::tiling, addrlib's linear mode):
    // each level and layer's offset and row pitch (3D: the depth pitch, one depth slice with its whole
    // mip chain on both), "=" where they agree, "!=" where they differ.
    // (format, DXGI number, label, width, height, depth (3D) or 1, levels, layers)
    let shapes: &[(vk::Format, u32, &str, u32, u32, u32, u32, u32)] = &[
        (vk::Format::R8G8B8A8_UNORM, 28, "R8G8B8A8 256x256", 256, 256, 1, 1, 1),
        (vk::Format::R8G8B8A8_UNORM, 28, "R8G8B8A8 256x256 9 levels", 256, 256, 1, 9, 1),
        (vk::Format::R8G8B8A8_UNORM, 28, "R8G8B8A8 200x100 4 layers", 200, 100, 1, 1, 4),
        (vk::Format::R8G8B8A8_UNORM, 28, "R8G8B8A8 200x100 8 levels 4 layers", 200, 100, 1, 8, 4),
        (vk::Format::R16G16B16A16_SFLOAT, 10, "RGBA16F 1920x1080 11 levels", 1920, 1080, 1, 11, 1),
        (vk::Format::R32_SFLOAT, 41, "R32F 513x257 10 levels", 513, 257, 1, 10, 1),
        (vk::Format::R8_UNORM, 61, "R8 64x64 7 levels 6 layers", 64, 64, 1, 7, 6),
        (vk::Format::R8G8B8A8_UNORM, 28, "R8G8B8A8 3D 64x64x16", 64, 64, 16, 1, 1),
        (vk::Format::R8G8B8A8_UNORM, 28, "R8G8B8A8 3D 64x64x16 7 levels", 64, 64, 16, 7, 1),
        // 1D (height 0 here): vk395, 12,846 linear 1D textures.
        (vk::Format::R8G8B8A8_UNORM, 28, "R8G8B8A8 1D 256", 256, 0, 1, 1, 1),
        (vk::Format::R32_SFLOAT, 41, "R32F 1D 1024 11 levels", 1024, 0, 1, 11, 1),
        (vk::Format::R16G16B16A16_SFLOAT, 10, "RGBA16F 1D 513 4 layers", 513, 0, 1, 1, 4),
        (vk::Format::R8_UNORM, 61, "R8 1D 4096 13 levels 2 layers", 4096, 0, 1, 13, 2),
    ];
    let (mut agree, mut differ) = (0u32, 0u32);
    for &(fmt, dxgi, name, w, h, depth, levels, layers) in shapes {
        let one_d = h == 0;
        let h = h.max(1);
        let ty = if depth > 1 {
            vk::ImageType::TYPE_3D
        } else if one_d {
            vk::ImageType::TYPE_1D
        } else {
            vk::ImageType::TYPE_2D
        };
        let ci = vk::ImageCreateInfo::default()
            .image_type(ty)
            .format(fmt)
            .extent(vk::Extent3D { width: w, height: h, depth })
            .mip_levels(levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .initial_layout(vk::ImageLayout::PREINITIALIZED);
        let image = match unsafe { d.dev.create_image(&ci, None) } {
            Ok(i) => i,
            Err(e) => {
                println!("{name}: not made ({e})");
                continue;
            }
        };
        let console = frame::tiling::Texture::new(&frame::tiling::TextureDesc {
            dimension: if depth > 1 {
                frame::tiling::Dimension::Tex3d
            } else if one_d {
                frame::tiling::Dimension::Tex1d
            } else {
                frame::tiling::Dimension::Tex2d
            },
            width: w,
            height: h,
            depth_or_array: if depth > 1 { depth } else { layers },
            mips: levels,
            format: dxgi,
            samples: 1,
            swizzle: frame::tiling::Swizzle::LINEAR,
        });
        let req = unsafe { d.dev.get_image_memory_requirements(image) };
        let mut parts = vec![];
        let mut same = true;
        let cl = console.as_ref().ok().map(|t| &t.planes[0].layout);
        for level in 0..levels {
            for layer in 0..layers {
                let sub = vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: level, array_layer: layer };
                let l = unsafe { d.dev.get_image_subresource_layout(image, sub) };
                let ebytes = cl.map_or(1, |c| u64::from(c.desc.element_bytes));
                let c = cl.and_then(|c| c.mips.get(level as usize).map(|m| (u64::from(layer) * c.slice_size + m.offset, u64::from(m.pitch) * ebytes, c.slice_size, m.tail.is_some())));
                let mark = match c {
                    Some((off, pitch, depth_pitch, tail)) => {
                        // (A 1D image's row pitch says nothing: the offsets do; as imgmake.rs.)
                        let ok = off == l.offset && (one_d || pitch == l.row_pitch) && !tail && (depth == 1 || depth_pitch == l.depth_pitch);
                        same &= ok;
                        format!("{} console {off}/{pitch}{}", if ok { "=" } else { "!=" }, if tail { " (tail)" } else { "" })
                    }
                    None => {
                        same = false;
                        "console ?".into()
                    }
                };
                parts.push(format!("L{level}/{layer}: {} row {} depth {} {mark}", l.offset, l.row_pitch, l.depth_pitch));
            }
        }
        let csize = cl.map_or(0, |c| c.size);
        if same && csize >= req.size { agree += 1 } else { differ += 1 }
        println!("{name}: driver size {} alignment {}, console size {csize} ({}); {}", req.size, req.alignment, if same { "LAYOUTS AGREE" } else { "layouts differ" }, parts.join("; "));
        if let Err(e) = &console {
            println!("  console layout: {e:?}");
        }
        unsafe { d.dev.destroy_image(image, None) };
    }
    println!("shapes whose layouts agree: {agree}, differ: {differ}");
    // A linear image over scattered title pages could only be bound page by page (sparse binding,
    // as umem's title window buffer): does the driver take SPARSE_BINDING with LINEAR tiling?
    // (vk398: 6,220 linear textures whose pages lie in several non-contiguous mappings.)
    let feats = unsafe { d.instance.get_physical_device_features(d.phys) };
    println!("sparse: sparseBinding {}, sparseResidencyBuffer {}, sparseResidencyImage2D {}, sparseResidencyImage3D {}, residencyAliased {}", feats.sparse_binding, feats.sparse_residency_buffer, feats.sparse_residency_image2_d, feats.sparse_residency_image3_d, feats.sparse_residency_aliased);
    for (fmt, name) in [(vk::Format::R8G8B8A8_UNORM, "R8G8B8A8_UNORM"), (vk::Format::R16G16B16A16_SFLOAT, "RGBA16F"), (vk::Format::R32_SFLOAT, "R32F")] {
        for (ty, tname) in [(vk::ImageType::TYPE_1D, "1D"), (vk::ImageType::TYPE_2D, "2D"), (vk::ImageType::TYPE_3D, "3D")] {
            for (flags, fname) in [(vk::ImageCreateFlags::SPARSE_BINDING, "binding"), (vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_ALIASED, "binding+aliased")] {
                let r = unsafe { d.instance.get_physical_device_image_format_properties(d.phys, fmt, ty, vk::ImageTiling::LINEAR, vk::ImageUsageFlags::SAMPLED, flags) };
                let made = (|| {
                    let ci = vk::ImageCreateInfo::default()
                        .flags(flags)
                        .image_type(ty)
                        .format(fmt)
                        .extent(vk::Extent3D { width: 256, height: if ty == vk::ImageType::TYPE_1D { 1 } else { 64 }, depth: if ty == vk::ImageType::TYPE_3D { 4 } else { 1 } })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .tiling(vk::ImageTiling::LINEAR)
                        .usage(vk::ImageUsageFlags::SAMPLED)
                        .initial_layout(vk::ImageLayout::UNDEFINED);
                    let image = unsafe { d.dev.create_image(&ci, None) }.ok()?;
                    let req = unsafe { d.dev.get_image_memory_requirements(image) };
                    let l = unsafe { d.dev.get_image_subresource_layout(image, vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, array_layer: 0 }) };
                    unsafe { d.dev.destroy_image(image, None) };
                    Some(format!("made: size {} alignment {} row {}", req.size, req.alignment, l.row_pitch))
                })();
                println!("sparse {fname} LINEAR {tname} {name}: properties {}; {}", match r { Ok(p) => format!("ok (levels {}, layers {})", p.max_mip_levels, p.max_array_layers), Err(e) => format!("refused ({e})") }, made.unwrap_or_else(|| "not made".into()));
            }
        }
    }
    Ok(())
}
