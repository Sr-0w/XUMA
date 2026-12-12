//! Where the title's picture goes in the window: scaled with its aspect ratio kept, centred, the
//! rest of the window black (as the imported renderer's present does). Stretched over a window of
//! another shape, the picture was distorted without a word.

use ash::vk;

/// The rectangle of a window of extent `dst` that a picture of extent `src` fills with its aspect
/// ratio kept: the largest that fits, centred. The whole window when the shapes agree (within the
/// pixel the rounding gives).
pub fn letterbox(src: vk::Extent2D, dst: vk::Extent2D) -> vk::Rect2D {
    let whole = vk::Rect2D { offset: vk::Offset2D::default(), extent: dst };
    if src.width == 0 || src.height == 0 || dst.width == 0 || dst.height == 0 {
        return whole;
    }
    // Compare src.w / src.h with dst.w / dst.h exactly (cross products).
    let (a, b) = (u64::from(src.width) * u64::from(dst.height), u64::from(dst.width) * u64::from(src.height));
    let (w, h) = if a > b {
        // The picture is wider than the window: full width, bars above and below.
        (dst.width, ((u64::from(dst.width) * u64::from(src.height) + u64::from(src.width) / 2) / u64::from(src.width)) as u32)
    } else {
        (((u64::from(dst.height) * u64::from(src.width) + u64::from(src.height) / 2) / u64::from(src.height)) as u32, dst.height)
    };
    let (w, h) = (w.clamp(1, dst.width), h.clamp(1, dst.height));
    vk::Rect2D { offset: vk::Offset2D { x: ((dst.width - w) / 2) as i32, y: ((dst.height - h) / 2) as i32 }, extent: vk::Extent2D { width: w, height: h } }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(w: u32, h: u32) -> vk::Extent2D {
        vk::Extent2D { width: w, height: h }
    }

    #[test]
    fn the_same_shape_fills_the_window() {
        assert_eq!(letterbox(e(3840, 2160), e(2560, 1440)), vk::Rect2D { offset: vk::Offset2D::default(), extent: e(2560, 1440) });
        assert_eq!(letterbox(e(1920, 1080), e(1920, 1080)).extent, e(1920, 1080));
    }

    #[test]
    fn another_shape_keeps_the_aspect_ratio_centred() {
        // A 16:9 picture in a 16:10 window: bars above and below.
        let r = letterbox(e(3840, 2160), e(2560, 1600));
        assert_eq!((r.offset, r.extent), (vk::Offset2D { x: 0, y: 80 }, e(2560, 1440)));
        // In a 21:9 window: bars left and right.
        let r = letterbox(e(3840, 2160), e(3440, 1440));
        assert_eq!((r.offset, r.extent), (vk::Offset2D { x: 440, y: 0 }, e(2560, 1440)));
        // Degenerate extents: the whole window.
        assert_eq!(letterbox(e(0, 0), e(800, 600)).extent, e(800, 600));
    }
}
