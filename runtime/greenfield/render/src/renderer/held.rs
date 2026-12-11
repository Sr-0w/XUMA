//! Placed textures held from a level on (docs/xuma/render-review.md F1).
//!
//! The console lays a texture's levels out with the smallest nearest its start
//! (frame `tiling::Layout::bytes_from`). A title that streams textures describes the whole chain
//! but gives memory only to the levels it holds, a prefix of the texture's bytes, and names them
//! through a view that starts at the first held level; the bytes past the prefix are not mapped
//! or belong to the next texture. The host copy of such a texture is therefore:
//! * an image of the held levels only, its level 0 the title's level [`Held::base`]
//!   (`Images::make_from`);
//! * filled from, registered over and guarded over the prefix only (`TextureInfo::hold_from`).
//!
//! Made from the whole description instead, every streamed texture took the memory of its full
//! chain (the card's memory ran out: 82,082 placed views not made in xr54), was filled from bytes
//! that are another texture's, and was "contested" by its neighbours (9,405 ends in xr54).
//!
//! The first level comes from the view, as the title-side layer and the imported renderer read it
//! (shader views of 2D textures; every other view starts at 0).

use frame::texture::{Source, TexKey, TextureInfo};

/// `D3D12_SRV_DIMENSION_TEXTURE2D`.
const SRV_TEXTURE2D: u32 = 4;
/// Levels a texture can have (a 2^15 side).
const MAX_LEVEL: u32 = 15;

/// The level a view of placed memory starts at: `MostDetailedMip` of a shader view of a 2D
/// texture (the union's first word, description word 4), 0 for every other view.
pub(super) fn first_level(unordered: bool, view: &[u32]) -> u32 {
    if !unordered && view.get(1) == Some(&SRV_TEXTURE2D) { view.get(4).copied().unwrap_or(0).min(MAX_LEVEL) } else { 0 }
}

/// A placed texture's description narrowed to what the title holds.
pub(super) struct Held {
    /// What the image is made and filled from (levels below `from` dropped, the source a prefix).
    pub info: TextureInfo,
    /// The title's level that is the image's level 0.
    pub base: u32,
    /// The title memory the copy is made from: the prefix's bytes.
    pub bytes: u64,
}

/// The texture at `address` of description `resource` (its 14 words, `desc` parsed from them) for
/// views that start at level `first`. `None` when the description makes no texture.
pub(super) fn held(address: u64, resource: &[u32; 14], desc: frame::d3d::ResourceDesc, first: u32) -> Option<Held> {
    let mut info = TextureInfo::build(TexKey::Placed { address, desc: *resource }, desc, Some(address), None, 0)?;
    // Only a texture filled from title memory is narrowed: one the GPU writes is the host's whole.
    let base = if first > 0 && desc.flags & 7 == 0 { info.base_level(first) } else { 0 };
    if first > 0 && desc.flags & 7 == 0 {
        info.hold_from(first);
    }
    let bytes = match info.source {
        Source::TitleMemory { tiled_bytes, .. } => tiled_bytes,
        _ => info.tiled_bytes.unwrap_or(1),
    };
    Some(Held { info, base, bytes: bytes.max(1) })
}

/// The base level of [`held`] alone (the placed textures' key), without the info.
pub(super) fn base_of(address: u64, resource: &[u32; 14], desc: frame::d3d::ResourceDesc, first: u32) -> u32 {
    if first == 0 || desc.flags & 7 != 0 {
        return 0;
    }
    TextureInfo::build(TexKey::Placed { address, desc: *resource }, desc, Some(address), None, 0).map_or(0, |i| i.base_level(first))
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::d3d::ResourceDesc;

    fn bc7(side: u32, mips: u16) -> ResourceDesc {
        ResourceDesc { dimension: 3, alignment: 0, width: u64::from(side), height: side, depth_or_array: 1, mips, format: 98, samples: 1, quality: 0, layout: 0, flags: 0 }
    }

    #[test]
    fn the_first_level_is_a_2d_shader_views_most_detailed_mip() {
        // SRV: format, dimension, mapping, padding, then the union (MostDetailedMip first).
        assert_eq!(first_level(false, &[98, 4, 0x1688, 0, 3, u32::MAX, 0, 0, 0, 0]), 3);
        // A 2D array view, a cube, an unordered view: the whole texture.
        assert_eq!(first_level(false, &[98, 5, 0x1688, 0, 3, 1, 0, 6, 0, 0]), 0);
        assert_eq!(first_level(false, &[98, 9, 0x1688, 0, 2, 1, 0, 0, 0, 0]), 0);
        assert_eq!(first_level(true, &[98, 4, 3, 0, 0, 0, 0, 0, 0, 0]), 0);
        assert_eq!(first_level(false, &[98, 4, 0x1688, 0, 400, 1, 0, 0, 0, 0]), MAX_LEVEL);
    }

    /// A streamed 4096x4096 BC7 texture read from level 3 on: the image starts at level 3 and
    /// the copy takes the prefix that holds levels 3.., a small part of the whole chain's bytes.
    #[test]
    fn a_streamed_texture_takes_its_held_levels_only() {
        let desc = bc7(4096, 0);
        let whole = held(0x10_0000, &[0; 14], desc, 0).unwrap();
        assert_eq!(whole.base, 0);
        assert_eq!(whole.info.subresources.len(), 13);
        let h = held(0x10_0000, &[0; 14], desc, 3).unwrap();
        assert_eq!(h.base, 3);
        assert_eq!(base_of(0x10_0000, &[0; 14], desc, 3), 3);
        assert!(h.info.subresources.iter().all(|s| s.mip >= 3));
        assert_eq!(h.info.subresources[0].offset, 0);
        assert!(h.bytes * 16 < whole.bytes, "{:#x} of {:#x}", h.bytes, whole.bytes);
        assert!(h.info.contents_bytes * 16 < whole.info.contents_bytes);
        assert!(matches!(h.info.source, Source::TitleMemory { address: 0x10_0000, tiled_bytes } if tiled_bytes == h.bytes));
        // Every run of the fill stays inside the prefix.
        assert!(h.info.detile_runs().unwrap().iter().all(|r| r[0] + r[2] <= h.bytes && r[1] + r[2] <= h.info.contents_bytes));
    }

    /// Textures the GPU writes, arrays and views of the whole chain are not narrowed.
    #[test]
    fn written_textures_arrays_and_whole_views_stay_whole() {
        let desc = bc7(1024, 0);
        let target = ResourceDesc { format: 28, flags: 1, ..desc };
        assert_eq!(held(0x10_0000, &[0; 14], target, 3).unwrap().base, 0);
        assert_eq!(base_of(0x10_0000, &[0; 14], target, 3), 0);
        let array = ResourceDesc { depth_or_array: 6, ..desc };
        let a = held(0x10_0000, &[0; 14], array, 3).unwrap();
        assert_eq!((a.base, a.info.subresources.len()), (0, 66));
        assert_eq!(held(0x10_0000, &[0; 14], desc, 0).unwrap().base, 0);
        // A buffer makes no texture.
        assert!(held(0x10_0000, &[0; 14], ResourceDesc { dimension: 1, ..desc }, 0).is_none());
    }

    /// A base level is one a block-compressed image can start at (whole blocks): the smallest
    /// levels of a chain are held with the first whole one above them.
    #[test]
    fn the_base_is_a_whole_block_level() {
        let desc = bc7(512, 0);
        for first in 0..10 {
            let h = held(0x10_0000, &[0; 14], desc, first).unwrap();
            assert!(h.base <= first);
            let side = 512u32 >> h.base;
            assert!(side % 4 == 0 || h.base == 0, "level {first}: base {} of side {side}", h.base);
            // The view's first level is always among the filled ones.
            assert!(h.info.subresources.iter().any(|s| s.mip == first), "level {first} is filled");
        }
    }
}
