//! Render targets: attachment views of images from the title's RTV/DSV descriptions.

use ash::vk;

use super::Renderer;
use crate::front::TargetInfo;

impl Renderer {
    /// An attachment view of image `resource` from its RTV/DSV description words.
    pub(super) fn make_target(&mut self, resource: u64, d: &[u32; 6], depth: bool) -> Option<TargetInfo> {
        let Some(img) = self.images.get(resource) else {
            let known = self.t.res.buffer(resource).is_some();
            self.target_missing(if known { "a buffer" } else { "no image" }, resource, d);
            return None;
        };
        let (image, extent0, mips, layers, img_depth, img_stencil, format) = (img.image, img.extent, img.mips, img.layers, img.depth, img.stencil, img.format);
        // RTV/DSV: format, dimension, then (DSV: flags) the union; a texture 2D: mip slice, an array:
        // mip slice, first slice, size.
        let (u, dim) = if depth { (3usize, d[1]) } else { (2usize, d[1]) };
        let (mip, first, count) = match dim {
            3 | 5 | 7 => (if dim == 7 { 0 } else { d[u] }, if dim == 7 { d[u] } else { d[u + 1] }, if dim == 7 { d[u + 1] } else { d[u + 2] }),
            8 => (d[u], d[u + 1], d[u + 2]),
            _ => (d[u.min(5)], 0, 1),
        };
        let mip = mip.min(mips.saturating_sub(1));
        let first = first.min(layers.saturating_sub(1));
        let count = if count == 0 || count == u32::MAX { layers - first } else { count.min(layers - first) };
        let aspect = if img_depth {
            if img_stencil { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH }
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let view_format = if img_depth || d[0] == 0 { format } else { frame::vkformat::vk_format(d[0]).filter(|m| m.vk != 0).map_or(format, |m| vk::Format::from_raw(m.vk as i32)) };
        let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: mip, level_count: 1, base_array_layer: first, layer_count: count.max(1) };
        let ty = if count > 1 { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if img_depth { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::COLOR_ATTACHMENT });
        let ci = vk::ImageViewCreateInfo::default().image(image).view_type(ty).format(view_format).subresource_range(range).push_next(&mut usage);
        // SAFETY: object creation on a live device; the image is alive (kept until its GONE).
        let view = match unsafe { self.g.dev.create_image_view(&ci, None) } {
            Ok(v) => v,
            Err(e) => {
                let why = format!("view {e:?}: image {format:?} view {view_format:?} mip {mip} layers {first}+{count}");
                self.target_missing("view failed", resource, d);
                self.target_fail_first.get_or_insert(why);
                return None;
            }
        };
        let extent = vk::Extent2D { width: (extent0.width >> mip).max(1), height: (extent0.height >> mip).max(1) };
        Some(TargetInfo { view, image, extent, range, depth: img_depth, stencil: img_stencil })
    }
}
