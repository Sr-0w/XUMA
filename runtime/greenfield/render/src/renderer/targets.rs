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
        // The level and layers the description names (target_desc.rs: the two descriptions have
        // their own layouts and dimension numbers; a 3D target's layers are depth slices).
        let of = crate::target_desc::TargetImage { mips, layers, depth: (img.ty == vk::ImageType::TYPE_3D).then_some(extent0.depth) };
        let (mip, first, count) = match crate::target_desc::decode(depth, d, of) {
            Ok(r) => (r.mip, r.first, r.count),
            Err(why) => {
                self.target_missing(why, resource, d);
                return None;
            }
        };
        let aspect = if img_depth {
            if img_stencil { vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH }
        } else {
            vk::ImageAspectFlags::COLOR
        };
        // (An alpha-only image is its own format: the table gives its red stand-in.)
        let view_format = if img_depth || d[0] == 0 || format == vk::Format::A8_UNORM_KHR { format } else { frame::vkformat::vk_format(d[0]).filter(|m| m.vk != 0).map_or(format, |m| vk::Format::from_raw(m.vk as i32)) };
        let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: mip, level_count: 1, base_array_layer: first, layer_count: count.max(1) };
        let ty = if count > 1 { vk::ImageViewType::TYPE_2D_ARRAY } else { vk::ImageViewType::TYPE_2D };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(if img_depth { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { vk::ImageUsageFlags::COLOR_ATTACHMENT });
        let ci = vk::ImageViewCreateInfo::default().image(image).view_type(ty).format(view_format).subresource_range(range).push_next(&mut usage);
        // SAFETY: object creation on a live device; the image is alive (kept until its GONE).
        let view = match unsafe { self.g.dev.create_image_view(&ci, None) } {
            // The view is the image's: destroyed with it, after the GPU (it was never destroyed).
            Ok(v) if self.images.attach(resource, v) => v,
            Ok(v) => {
                // SAFETY: a view nothing names yet.
                unsafe { self.g.dev.destroy_image_view(v, None) };
                return None;
            }
            Err(e) => {
                let why = format!("view {e:?}: image {format:?} view {view_format:?} mip {mip} layers {first}+{count}");
                self.target_missing("view failed", resource, d);
                self.target_fail_first.get_or_insert(why);
                return None;
            }
        };
        let extent = vk::Extent2D { width: (extent0.width >> mip).max(1), height: (extent0.height >> mip).max(1) };
        let read_only = if depth { crate::target_desc::dsv_read_only(d) } else { (false, false) };
        Some(TargetInfo { view, image, extent, range, depth: img_depth, stencil: img_stencil, format: view_format, slices: of.depth.is_some(), read_only })
    }
}
