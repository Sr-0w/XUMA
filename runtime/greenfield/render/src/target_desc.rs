//! Render target and depth-stencil view descriptions decoded (the words of a
//! `D3D12_RENDER_TARGET_VIEW_DESC` / `D3D12_DEPTH_STENCIL_VIEW_DESC` as a target record carries
//! them): which level and which layers of the image a target is.
//!
//! The two descriptions differ, and so do their dimension numbers:
//! * a render target view: `Format`, `ViewDimension`, the union at word 2 (it holds a 64-bit
//!   field). Dimensions: 1 buffer, 2 1D, 3 1D array, 4 2D, 5 2D array, 6 2D multisampled,
//!   7 2D multisampled array, 8 3D;
//! * a depth-stencil view: `Format`, `ViewDimension`, `Flags`, the union at word 3. Dimensions:
//!   1 1D, 2 1D array, 3 2D, 4 2D array, 5 2D multisampled, 6 2D multisampled array.
//!
//! A 3D render target's layers are the depth slices of its level (`FirstWSlice`, `WSize`). A
//! description of dimension 0 is the resource's own view: level 0, every layer (or slice).
//!
//! A view that names a level or a first layer the image does not have is refused, never moved
//! onto another level or layer (rule 32: the caller counts it).

/// The level and layers of an image a target view shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetRange {
    pub mip: u32,
    /// First array layer (a 3D image: first depth slice of the level).
    pub first: u32,
    /// Layers (at least 1).
    pub count: u32,
}

/// The image a view is of: its levels, array layers and, for a 3D image, its depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetImage {
    pub mips: u32,
    pub layers: u32,
    /// `Some(depth)` for a 3D image.
    pub depth: Option<u32>,
}

/// How a dimension's union is read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// `MipSlice`.
    Level,
    /// `MipSlice`, `FirstArraySlice` (or `FirstWSlice`), `ArraySize` (or `WSize`).
    LevelLayers,
    /// Nothing (multisampled: one level, one layer).
    Whole,
    /// `FirstArraySlice`, `ArraySize` (multisampled array).
    Layers,
    /// The resource's own view.
    Default,
}

/// Decodes the description words `d` of a render target view (`depth` false) or a depth-stencil
/// view (`depth` true) of `img`.
/// The planes a depth-stencil view's flags (its third word, D3D12_DSV_FLAG_READ_ONLY_DEPTH 1
/// and _STENCIL 2) make read-only: (depth, stencil). Draws through it write neither plane,
/// whatever their pipeline says.
pub fn dsv_read_only(d: &[u32; 6]) -> (bool, bool) {
    (d[2] & 1 != 0, d[2] & 2 != 0)
}

pub fn decode(depth: bool, d: &[u32; 6], img: TargetImage) -> Result<TargetRange, &'static str> {
    let (shape, u) = if depth {
        (
            match d[1] {
                0 => Shape::Default,
                1 | 3 => Shape::Level,
                2 | 4 => Shape::LevelLayers,
                5 => Shape::Whole,
                6 => Shape::Layers,
                _ => return Err("a depth-stencil view of an unknown dimension"),
            },
            3usize,
        )
    } else {
        (
            match d[1] {
                0 => Shape::Default,
                2 | 4 => Shape::Level,
                3 | 5 | 8 => Shape::LevelLayers,
                6 => Shape::Whole,
                7 => Shape::Layers,
                1 => return Err("a render target view of a buffer"),
                _ => return Err("a render target view of an unknown dimension"),
            },
            2usize,
        )
    };
    let (mip, first, count) = match shape {
        Shape::Default => (0, 0, u32::MAX),
        Shape::Level => (d[u], 0, 1),
        Shape::LevelLayers => (d[u], d[u + 1], d[u + 2]),
        Shape::Whole => (0, 0, 1),
        Shape::Layers => (0, d[u], d[u + 1]),
    };
    if mip >= img.mips.max(1) {
        return Err("a target view of a level the image does not have");
    }
    // A 3D image's layers are the level's depth slices; a view of one level of it that names no
    // slices (a 2D view) is its first slice.
    let layers = match img.depth {
        Some(depth) => (depth >> mip).max(1),
        None => img.layers.max(1),
    };
    if first >= layers {
        return Err("a target view from a layer the image does not have");
    }
    let rest = layers - first;
    // 0 and all-ones are "the rest" (the API's -1; a zeroed description).
    let count = if count == 0 || count == u32::MAX { rest } else { count.min(rest) };
    Ok(TargetRange { mip, first, count })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ARRAY: TargetImage = TargetImage { mips: 4, layers: 6, depth: None };

    #[test]
    fn render_target_views() {
        // 2D: the level alone (the next word is the plane).
        assert_eq!(decode(false, &[28, 4, 2, 0, 0, 0], ARRAY), Ok(TargetRange { mip: 2, first: 0, count: 1 }));
        // 2D array: level, first slice, slices.
        assert_eq!(decode(false, &[28, 5, 1, 3, 2, 0], ARRAY), Ok(TargetRange { mip: 1, first: 3, count: 2 }));
        // All-ones: the rest.
        assert_eq!(decode(false, &[28, 5, 0, 4, u32::MAX, 0], ARRAY), Ok(TargetRange { mip: 0, first: 4, count: 2 }));
        // Multisampled array: first slice, slices.
        assert_eq!(decode(false, &[28, 7, 5, 1, 0, 0], ARRAY), Ok(TargetRange { mip: 0, first: 5, count: 1 }));
        // Multisampled: nothing to read.
        assert_eq!(decode(false, &[28, 6, 9, 9, 9, 9], TargetImage { mips: 1, layers: 1, depth: None }), Ok(TargetRange { mip: 0, first: 0, count: 1 }));
        // The resource's own view: level 0, every layer.
        assert_eq!(decode(false, &[0; 6], ARRAY), Ok(TargetRange { mip: 0, first: 0, count: 6 }));
    }

    /// A 3D target's layers are its level's depth slices.
    #[test]
    fn a_3d_render_target_view_names_depth_slices() {
        let volume = TargetImage { mips: 3, layers: 1, depth: Some(64) };
        assert_eq!(decode(false, &[10, 8, 0, 40, 8, 0], volume), Ok(TargetRange { mip: 0, first: 40, count: 8 }));
        assert_eq!(decode(false, &[10, 8, 1, 0, u32::MAX, 0], volume), Ok(TargetRange { mip: 1, first: 0, count: 32 }));
        assert!(decode(false, &[10, 8, 1, 32, 1, 0], volume).is_err(), "level 1 has 32 slices");
        assert_eq!(decode(false, &[0; 6], volume), Ok(TargetRange { mip: 0, first: 0, count: 64 }));
    }

    /// A depth-stencil view has its flags before the union and its own dimension numbers: a 2D
    /// array is 4 (a render target view's 2D), a 2D view is 3 (a render target view's 1D array).
    #[test]
    fn depth_stencil_views() {
        // 2D array (a shadow cascade): level 0, slice 2, one slice.
        assert_eq!(decode(true, &[40, 4, 0, 0, 2, 1], ARRAY), Ok(TargetRange { mip: 0, first: 2, count: 1 }));
        // 2D: the level alone, whatever lies in the words after it.
        assert_eq!(decode(true, &[40, 3, 0, 1, 7, 7], ARRAY), Ok(TargetRange { mip: 1, first: 0, count: 1 }));
        // Read-only flags do not move the union.
        assert_eq!(decode(true, &[40, 4, 3, 1, 5, 1], ARRAY), Ok(TargetRange { mip: 1, first: 5, count: 1 }));
        // Multisampled array.
        assert_eq!(decode(true, &[40, 6, 0, 1, 2, 0], ARRAY), Ok(TargetRange { mip: 0, first: 1, count: 2 }));
        assert_eq!(decode(true, &[0; 6], ARRAY), Ok(TargetRange { mip: 0, first: 0, count: 6 }));
    }

    /// A depth-stencil view's third word is its flags: read-only depth (1), stencil (2).
    #[test]
    fn read_only_planes_of_a_depth_stencil_view() {
        assert_eq!(dsv_read_only(&[40, 3, 0, 0, 0, 0]), (false, false));
        assert_eq!(dsv_read_only(&[40, 3, 1, 0, 0, 0]), (true, false));
        assert_eq!(dsv_read_only(&[40, 4, 2, 1, 5, 1]), (false, true));
        assert_eq!(dsv_read_only(&[40, 4, 3, 1, 5, 1]), (true, true));
    }

    #[test]
    fn views_beyond_the_image_are_refused() {
        assert!(decode(false, &[28, 4, 4, 0, 0, 0], ARRAY).is_err());
        assert!(decode(false, &[28, 5, 0, 6, 1, 0], ARRAY).is_err());
        assert!(decode(true, &[40, 4, 0, 0, 6, 1], ARRAY).is_err());
        assert!(decode(false, &[28, 1, 0, 0, 16, 0], ARRAY).is_err());
        assert!(decode(true, &[40, 9, 0, 0, 0, 0], ARRAY).is_err());
    }
}
