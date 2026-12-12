//! The formats the render core makes things in, against what the device supports for that use
//! (docs/xuma/vk-conformance.md): every DXGI format of the table as a colour target (attachment,
//! blend), a depth target (images.rs `depth_format`), a sampled and a storage image, a vertex
//! attribute, and a texel buffer (desc.rs `buffer_format`). A use the device does not support is
//! invalid usage the layer would report when it happens (an image or view made in a format
//! without the feature, a pipeline that blends into a target that cannot blend). Prints one line
//! per unsupported use (a report: a format the title never uses is harmless).
//!
//! Then the device features the core's recording relies on (the regression check of
//! docs/xuma/vk-conformance.md F8 and F6): dynamicRenderingUnusedAttachments (passes and pipelines
//! with different attachments) and nullDescriptor (unbound vertex slots). Exit code 1 if one is
//! missing.

use std::sync::Arc;

use ash::vk;
use xuma_render::gpu::Gpu;

fn main() {
    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem);
    type F = vk::FormatFeatureFlags;
    let props = |f: vk::Format| unsafe { g.instance.get_physical_device_format_properties(g.pdev, f) };
    let mut lines = Vec::new();
    let mut lack = |dxgi: u32, use_: &str, f: vk::Format, have: F, want: F| {
        if !have.contains(want) {
            lines.push(format!("dxgi {dxgi:3} as {use_:<16} {f:?}: lacks {:?}", want & !have));
        }
    };
    for dxgi in 1..=255u32 {
        if let Some(d) = xuma_render::images::depth_format(dxgi) {
            lack(dxgi, "depth target", d, props(d).optimal_tiling_features, F::DEPTH_STENCIL_ATTACHMENT | F::SAMPLED_IMAGE);
        }
        let Some(m) = frame::vkformat::vk_format(dxgi).filter(|m| m.vk != 0) else { continue };
        let f = vk::Format::from_raw(m.vk as i32);
        let p = props(f);
        if !m.depth {
            lack(dxgi, "sampled image", f, p.optimal_tiling_features, F::SAMPLED_IMAGE);
            lack(dxgi, "colour target", f, p.optimal_tiling_features, F::COLOR_ATTACHMENT);
            if p.optimal_tiling_features.contains(F::COLOR_ATTACHMENT) {
                lack(dxgi, "blended target", f, p.optimal_tiling_features, F::COLOR_ATTACHMENT_BLEND);
            }
            lack(dxgi, "storage image", f, p.optimal_tiling_features, F::STORAGE_IMAGE);
            lack(dxgi, "vertex attribute", f, p.buffer_features, F::VERTEX_BUFFER);
        }
        if let Some(b) = xuma_render::desc::buffer_format(dxgi) {
            let bp = props(b.vk);
            lack(dxgi, "texel buffer", b.vk, bp.buffer_features, F::UNIFORM_TEXEL_BUFFER);
            lack(dxgi, "storage texels", b.vk, bp.buffer_features, F::STORAGE_TEXEL_BUFFER);
        }
    }
    for l in &lines {
        println!("{l}");
    }
    println!("{} unsupported uses", lines.len());
    let required = [("VK_EXT_dynamic_rendering_unused_attachments", umem::dynamic_rendering_unused_attachments()), ("robustness2 nullDescriptor", umem::null_descriptor())];
    let mut missing = 0;
    for (what, on) in required {
        println!("device {what}: {}", if on { "on" } else { "MISSING" });
        missing += usize::from(!on);
    }
    std::process::exit(i32::from(missing > 0));
}
