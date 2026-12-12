//! Colour twins of depth textures written through unordered access (docs/xuma/audit/memory.md M1).
//!
//! **What the console does.** A depth-stencil texture is two planes in memory, depth then
//! stencil, and the title may make unordered views of each plane in a colour format of its bits
//! (a texture-2D unordered view names a `PlaneSlice`): its tiled lighting writes each pixel's
//! class into the depth plane of a 2560x1440 D16S8 texture as R16_UNORM, and masks into the
//! stencil plane as R8_UINT, in one compute pass; the lighting draws then test depth EQUAL
//! against those classes. The memory is the texture: what the shader stored is what the depth
//! test reads.
//!
//! **What Vulkan offers.** No storage depth image. So a depth texture viewed for unordered access
//! gets one colour image per plane (R16_UNORM for 16-bit depth, R32_SFLOAT for 32-bit, R8_UINT for
//! stencil) that its unordered views show, and the two sides are copied into each other through
//! a buffer of ours (a depth aspect and a colour image cannot be copied into each other directly
//! without VK_KHR_maintenance8).
//!
//! **Where the copies go (C9.2: at the consumer's queue position).** D3D12 orders every use of a
//! depth texture by the title's own barriers: a depth-stencil texture is never promoted
//! implicitly, so it enters and leaves the unordered-access state only through a barrier that
//! names it (a transition, or an enhanced barrier whose access or layout before or after is
//! unordered access). That barrier is the dependency: entering, the twin is given the depth
//! plane (unless the title discards the content); leaving, the depth plane is given the twin.
//! Copies, depth tests and shader reads of the depth texture all sit behind a barrier out of
//! unordered access. Nothing is kept per list or per draw: each list decides from its own calls
//! (design rule 3), and lists stay independent.
//!
//! The old renderer (vkback `twin.rs`) decided per op from the descriptor slots each op read and
//! a newer/older flag per side, serially; that state is what the core does not keep.

use ash::vk;
use frame::d3d::{BarrierGroup, GroupBarrier, ResBarrier};

use crate::tape::{MemBarrier, Tape};

type S = vk::PipelineStageFlags2;
type A = vk::AccessFlags2;

/// `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
const STATE_UNORDERED: u32 = 0x8;
/// `D3D12_BARRIER_ACCESS_UNORDERED_ACCESS`, `D3D12_BARRIER_ACCESS_NO_ACCESS`.
const ACCESS_UNORDERED: u32 = 0x10;
const NO_ACCESS: u32 = 0x8000_0000;
/// `D3D12_BARRIER_LAYOUT_UNDEFINED` and the unordered-access layouts (any queue, direct, compute).
const LAYOUT_UNDEFINED: u32 = 0xffff_ffff;
const LAYOUTS_UNORDERED: [u32; 3] = [3, 20, 26];
/// All subresources.
const ALL: u32 = 0xffff_ffff;

/// One plane's twin: its colour image and, per subresource (layer-major, then level), the copy
/// region of the depth side and of the twin side (same buffer offsets).
#[derive(Clone, Debug)]
pub struct TwinPlane {
    pub image: vk::Image,
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub regions: Vec<(vk::BufferImageCopy, vk::BufferImageCopy)>,
}

/// The twins of one depth texture (what the lists read; the images own the memory).
#[derive(Clone, Debug)]
pub struct Twin {
    pub depth: vk::Image,
    /// The buffer the copies go through; null when the device copies depth and colour into each
    /// other directly (VK_KHR_maintenance8: no buffer, half the traffic).
    pub buffer: vk::Buffer,
    pub mips: u32,
    pub layers: u32,
    /// Plane 0 (depth), then plane 1 (stencil) when the format has one.
    pub planes: Vec<TwinPlane>,
}

/// Which side a barrier hands the content to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    /// Entering unordered access: the twin is given the depth plane.
    ToTwin,
    /// Leaving unordered access: the depth plane is given the twin.
    ToDepth,
}

/// A transition from state `before` to `after`.
pub fn legacy(before: u32, after: u32) -> Option<Dir> {
    match (before & STATE_UNORDERED != 0, after & STATE_UNORDERED != 0) {
        (false, true) => Some(Dir::ToTwin),
        (true, false) => Some(Dir::ToDepth),
        _ => None,
    }
}

/// An enhanced texture barrier: by its accesses, or its layouts where the access says nothing
/// (`COMMON` access is every access the layout allows). Entering from an undefined layout or no
/// access: the content is given up, nothing to give the twin.
pub fn enhanced(access: [u32; 2], layout: [u32; 2]) -> Option<Dir> {
    let unordered = |i: usize| access[i] & NO_ACCESS == 0 && (access[i] & ACCESS_UNORDERED != 0 || (access[i] == 0 && LAYOUTS_UNORDERED.contains(&layout[i])));
    match (unordered(0), unordered(1)) {
        (false, true) if layout[0] == LAYOUT_UNDEFINED || access[0] & NO_ACCESS != 0 => None,
        (false, true) => Some(Dir::ToTwin),
        (true, false) => Some(Dir::ToDepth),
        _ => None,
    }
}

/// The subresources a barrier names, as (planes, layers, levels) ranges over a texture of
/// `mips` levels, `layers` layers and `planes` planes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Subs {
    pub planes: (u32, u32),
    pub layers: (u32, u32),
    pub mips: (u32, u32),
}

impl Subs {
    fn whole(mips: u32, layers: u32, planes: u32) -> Subs {
        Subs { planes: (0, planes), layers: (0, layers), mips: (0, mips) }
    }

    /// A D3D12 subresource index (`ALL`: every one).
    pub fn index(sub: u32, mips: u32, layers: u32, planes: u32) -> Subs {
        if sub == ALL {
            return Subs::whole(mips, layers, planes);
        }
        let (m, l) = (mips.max(1), layers.max(1));
        let (mip, layer, plane) = (sub % m, (sub / m) % l, sub / (m * l));
        Subs { planes: (plane, plane + 1), layers: (layer, layer + 1), mips: (mip, mip + 1) }
    }

    /// A `D3D12_BARRIER_SUBRESOURCE_RANGE` (`NumMipLevels` 0: the first word is an index).
    pub fn range(r: [u32; 6], mips: u32, layers: u32, planes: u32) -> Subs {
        if r[1] == 0 {
            return Subs::index(r[0], mips, layers, planes);
        }
        let span = |first: u32, n: u32, all: u32| (first.min(all), first.saturating_add(n).min(all));
        Subs { mips: span(r[0], r[1], mips), layers: span(r[2], r[3], layers), planes: span(r[4], r[5].max(1), planes) }
    }
}

/// What a list's barrier call needs of the twins: for each resource it names that has a twin,
/// the copies, in the barrier's order.
pub trait Twins {
    fn twin(&self, id: u64) -> Option<&Twin>;
}

impl Twins for dyn crate::front::Catalog + '_ {
    fn twin(&self, id: u64) -> Option<&Twin> {
        crate::front::Catalog::twin(self, id)
    }
}

/// Records the copies a list of legacy barriers needs (after the title's own barrier).
pub fn at_barriers<T: Twins + ?Sized>(tape: &mut Tape, twins: &T, list: &[ResBarrier]) -> u32 {
    let mut n = 0;
    for b in list {
        if let ResBarrier::Transition { resource, subresource, before, after, .. } = *b {
            let (Some(dir), Some(t)) = (legacy(before, after), twins.twin(resource)) else { continue };
            let subs = Subs::index(subresource, t.mips, t.layers, t.planes.len() as u32);
            let (src, _) = crate::barrier::state_scope(before);
            let (dst, dst_access) = crate::barrier::state_scope(after);
            n += copy(tape, t, dir, subs, src, dst, dst_access);
        }
    }
    n
}

/// Records the copies a list of enhanced barrier groups needs (after the title's own barrier).
pub fn at_groups<T: Twins + ?Sized>(tape: &mut Tape, twins: &T, groups: &[BarrierGroup]) -> u32 {
    let mut n = 0;
    for g in groups {
        for b in &g.barriers {
            let GroupBarrier::Texture { resource, sync, access, layout, subresources } = *b else { continue };
            let (Some(dir), Some(t)) = (enhanced(access, layout), twins.twin(resource)) else { continue };
            let subs = Subs::range(subresources, t.mips, t.layers, t.planes.len() as u32);
            let src = crate::barrier::sync_stages(sync[0]);
            let dst = crate::barrier::sync_stages(sync[1]);
            // (No stage after: the work that follows waits on a later barrier, which names the
            // title's stages, not ours: the copy is made visible to every command.)
            let (dst, dst_access) = if dst.is_empty() { (S::ALL_COMMANDS, A::MEMORY_READ | A::MEMORY_WRITE) } else { (dst, A::MEMORY_READ | A::MEMORY_WRITE) };
            n += copy(tape, t, dir, subs, if src.is_empty() { S::NONE } else { src }, dst, dst_access);
        }
    }
    n
}

/// The copies of `subs` from one side of `t` to the other: the earlier work of `src` done, the
/// side copied into the buffer and from it into the other side, then visible to `dst`. Returns
/// the regions copied.
fn copy(tape: &mut Tape, t: &Twin, dir: Dir, subs: Subs, src: S, dst: S, dst_access: A) -> u32 {
    let mut n = 0;
    let mips = t.mips.max(1);
    fn sel<'a>(p: &'a TwinPlane, plane: u32, mips: u32, subs: Subs) -> impl Iterator<Item = (usize, &'a (vk::BufferImageCopy, vk::BufferImageCopy))> + 'a {
        p.regions.iter().enumerate().filter(move |(i, _)| {
            let (layer, mip) = (*i as u32 / mips, *i as u32 % mips);
            (subs.planes.0..subs.planes.1).contains(&plane) && (subs.layers.0..subs.layers.1).contains(&layer) && (subs.mips.0..subs.mips.1).contains(&mip)
        })
    }
    if !t.planes.iter().enumerate().any(|(k, p)| sel(p, k as u32, mips, subs).next().is_some()) {
        return 0;
    }
    if t.buffer == vk::Buffer::null() {
        tape.barrier(&[MemBarrier { src_stage: src, src_access: A::MEMORY_WRITE, dst_stage: S::COPY, dst_access: A::TRANSFER_READ | A::TRANSFER_WRITE }], &[]);
        for (k, p) in t.planes.iter().enumerate() {
            for (_, &(depth_side, twin_side)) in sel(p, k as u32, mips, subs) {
                let (from, to) = match dir {
                    Dir::ToTwin => ((t.depth, depth_side), (p.image, twin_side)),
                    Dir::ToDepth => ((p.image, twin_side), (t.depth, depth_side)),
                };
                let c = vk::ImageCopy { src_subresource: from.1.image_subresource, src_offset: vk::Offset3D::default(), dst_subresource: to.1.image_subresource, dst_offset: vk::Offset3D::default(), extent: from.1.image_extent };
                tape.copy_image(from.0, to.0, &[c]);
                n += 1;
            }
        }
        tape.barrier(&[MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: dst, dst_access }], &[]);
        return n;
    }
    tape.barrier(&[MemBarrier { src_stage: src, src_access: A::MEMORY_WRITE, dst_stage: S::COPY, dst_access: A::TRANSFER_READ | A::TRANSFER_WRITE }], &[]);
    for (k, p) in t.planes.iter().enumerate() {
        for (_, &(depth_side, twin_side)) in sel(p, k as u32, mips, subs) {
            match dir {
                Dir::ToTwin => tape.copy_from_image(t.depth, t.buffer, &[depth_side]),
                Dir::ToDepth => tape.copy_from_image(p.image, t.buffer, &[twin_side]),
            }
            n += 1;
        }
    }
    tape.barrier(&[MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: S::COPY, dst_access: A::TRANSFER_READ }], &[]);
    for (k, p) in t.planes.iter().enumerate() {
        for (_, &(depth_side, twin_side)) in sel(p, k as u32, mips, subs) {
            match dir {
                Dir::ToTwin => tape.copy_to_image(t.buffer, p.image, &[twin_side]),
                Dir::ToDepth => tape.copy_to_image(t.buffer, t.depth, &[depth_side]),
            }
        }
    }
    tape.barrier(&[MemBarrier { src_stage: S::COPY, src_access: A::TRANSFER_WRITE, dst_stage: dst, dst_access }], &[]);
    n
}

/// The regions of one plane of a depth image of `extent`, `mips` levels and `layers` layers whose
/// aspect `aspect` has `texel` bytes, starting at buffer offset `at`; returns them and the offset
/// after them. Buffer offsets of depth and stencil copies are multiples of 4 (16 here).
pub fn regions(extent: vk::Extent3D, mips: u32, layers: u32, aspect: vk::ImageAspectFlags, texel: u64, mut at: u64) -> (Vec<(vk::BufferImageCopy, vk::BufferImageCopy)>, u64) {
    let mut out = Vec::with_capacity((mips * layers) as usize);
    for layer in 0..layers.max(1) {
        for mip in 0..mips.max(1) {
            let e = vk::Extent3D { width: (extent.width >> mip).max(1), height: (extent.height >> mip).max(1), depth: (extent.depth >> mip).max(1) };
            let sub = |a| vk::ImageSubresourceLayers { aspect_mask: a, mip_level: mip, base_array_layer: layer, layer_count: 1 };
            let r = |a| vk::BufferImageCopy { buffer_offset: at, buffer_row_length: 0, buffer_image_height: 0, image_subresource: sub(a), image_offset: vk::Offset3D::default(), image_extent: e };
            out.push((r(aspect), r(vk::ImageAspectFlags::COLOR)));
            at = (at + u64::from(e.width) * u64::from(e.height) * u64::from(e.depth) * texel).next_multiple_of(16);
        }
    }
    (out, at)
}

/// The colour format and texel bytes of plane `plane` of a depth image of format `f` (`None`:
/// the plane has no twin: no stencil, or a depth format whose bits are not the title's).
pub fn plane_format(f: vk::Format, plane: u32) -> Option<(vk::Format, u64, vk::ImageAspectFlags)> {
    match (f, plane) {
        (vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT, 0) => Some((vk::Format::R16_UNORM, 2, vk::ImageAspectFlags::DEPTH)),
        (vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT, 0) => Some((vk::Format::R32_SFLOAT, 4, vk::ImageAspectFlags::DEPTH)),
        (vk::Format::D16_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT | vk::Format::S8_UINT, 1) => Some((vk::Format::R8_UINT, 1, vk::ImageAspectFlags::STENCIL)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entering_and_leaving_unordered_access_moves_the_content() {
        // Depth write -> unordered access; unordered access -> depth read; pixel shader read.
        assert_eq!(legacy(0x10, 0x8), Some(Dir::ToTwin));
        assert_eq!(legacy(0x8, 0x20), Some(Dir::ToDepth));
        assert_eq!(legacy(0x8, 0x80 | 0x40), Some(Dir::ToDepth));
        assert_eq!(legacy(0x8, 0x800), Some(Dir::ToDepth), "a copy source reads the depth plane");
        // Between two states that are not unordered access, or unordered access kept.
        assert_eq!(legacy(0x10, 0x20), None);
        assert_eq!(legacy(0x8, 0x8 | 0x80), None);
    }

    #[test]
    fn enhanced_barriers_by_access_then_layout() {
        // Depth-stencil write -> unordered access, by access and by layout.
        assert_eq!(enhanced([0x20, 0x10], [4, 3]), Some(Dir::ToTwin));
        assert_eq!(enhanced([0x20, 0], [4, 3]), Some(Dir::ToTwin));
        assert_eq!(enhanced([0, 0], [4, 26]), Some(Dir::ToTwin), "compute-queue unordered layout");
        // Leaving for a depth read or a shader resource.
        assert_eq!(enhanced([0x10, 0x40], [3, 5]), Some(Dir::ToDepth));
        assert_eq!(enhanced([0x10, 0x80], [0, 0]), Some(Dir::ToDepth));
        // Content given up before entering: nothing to give the twin.
        assert_eq!(enhanced([NO_ACCESS, 0x10], [LAYOUT_UNDEFINED, 3]), None);
        assert_eq!(enhanced([NO_ACCESS, 0x10], [4, 3]), None);
        // Unordered access to unordered access; a common access in a common layout says nothing.
        assert_eq!(enhanced([0x10, 0x10], [3, 3]), None);
        assert_eq!(enhanced([0, 0x40], [0, 5]), None);
    }

    #[test]
    fn subresources_by_index_and_by_range() {
        // 1 level, 1 layer, 2 planes: index 1 is the stencil plane.
        assert_eq!(Subs::index(1, 1, 1, 2), Subs { planes: (1, 2), layers: (0, 1), mips: (0, 1) });
        assert_eq!(Subs::index(ALL, 3, 2, 2), Subs { planes: (0, 2), layers: (0, 2), mips: (0, 3) });
        // Range: levels 1..3, layer 0, plane 0 only.
        assert_eq!(Subs::range([1, 2, 0, 1, 0, 1], 4, 2, 2), Subs { planes: (0, 1), layers: (0, 1), mips: (1, 3) });
        // NumMipLevels 0: an index.
        assert_eq!(Subs::range([ALL, 0, 0, 0, 0, 0], 1, 1, 2), Subs::whole(1, 1, 2));
    }

    #[test]
    fn a_d16s8_texture_has_a_r16_and_a_r8_plane_with_aligned_regions() {
        assert_eq!(plane_format(vk::Format::D16_UNORM_S8_UINT, 0).map(|p| p.0), Some(vk::Format::R16_UNORM));
        assert_eq!(plane_format(vk::Format::D16_UNORM_S8_UINT, 1).map(|p| p.0), Some(vk::Format::R8_UINT));
        assert_eq!(plane_format(vk::Format::D32_SFLOAT, 1), None);
        let e = vk::Extent3D { width: 2560, height: 1440, depth: 1 };
        let (r0, end0) = regions(e, 1, 1, vk::ImageAspectFlags::DEPTH, 2, 0);
        let (r1, end1) = regions(e, 1, 1, vk::ImageAspectFlags::STENCIL, 1, end0);
        assert_eq!((r0.len(), r1.len()), (1, 1));
        assert_eq!(end0, 2560 * 1440 * 2);
        assert_eq!(r1[0].0.buffer_offset, end0);
        assert_eq!(end1, end0 + 2560 * 1440);
        assert_eq!(r1[0].0.image_subresource.aspect_mask, vk::ImageAspectFlags::STENCIL);
        assert_eq!(r1[0].1.image_subresource.aspect_mask, vk::ImageAspectFlags::COLOR);
        // Levels: each offset a multiple of 16.
        let (r, _) = regions(vk::Extent3D { width: 33, height: 17, depth: 1 }, 3, 2, vk::ImageAspectFlags::DEPTH, 2, 0);
        assert_eq!(r.len(), 6);
        assert!(r.iter().all(|x| x.0.buffer_offset % 16 == 0));
        assert_eq!(r[4].0.image_subresource.base_array_layer, 1);
    }

    struct One(Twin);
    impl Twins for One {
        fn twin(&self, id: u64) -> Option<&Twin> {
            (id == 7).then_some(&self.0)
        }
    }

    fn twin() -> Twin {
        let e = vk::Extent3D { width: 64, height: 32, depth: 1 };
        let (r0, end) = regions(e, 1, 1, vk::ImageAspectFlags::DEPTH, 2, 0);
        let (r1, _) = regions(e, 1, 1, vk::ImageAspectFlags::STENCIL, 1, end);
        use ash::vk::Handle;
        Twin {
            depth: vk::Image::from_raw(1),
            buffer: vk::Buffer::from_raw(2),
            mips: 1,
            layers: 1,
            planes: vec![
                TwinPlane { image: vk::Image::from_raw(3), format: vk::Format::R16_UNORM, aspect: vk::ImageAspectFlags::DEPTH, regions: r0 },
                TwinPlane { image: vk::Image::from_raw(4), format: vk::Format::R8_UINT, aspect: vk::ImageAspectFlags::STENCIL, regions: r1 },
            ],
        }
    }

    /// With VK_KHR_maintenance8 (no buffer): one direct copy per plane between the depth aspect
    /// and the twin, in the barrier's direction, inside the barrier's stages.
    #[test]
    fn with_direct_copies_each_plane_is_one_image_copy() {
        use crate::tape::Op;
        let t = One(Twin { buffer: vk::Buffer::null(), ..twin() });
        let mut tape = Tape::default();
        assert_eq!(at_barriers(&mut tape, &t, &[ResBarrier::Transition { resource: 7, subresource: ALL, before: 0x8, after: 0x20, flags: 0 }]), 2);
        assert_eq!(tape.ops.len(), 4);
        assert!(matches!(tape.ops[1], Op::CopyImage { src, dst, .. } if src == t.0.planes[0].image && dst == t.0.depth));
        assert!(matches!(tape.ops[2], Op::CopyImage { src, dst, .. } if src == t.0.planes[1].image && dst == t.0.depth));
        let c = tape.image_copies[0];
        assert_eq!((c.src_subresource.aspect_mask, c.dst_subresource.aspect_mask), (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH));
        assert_eq!(tape.image_copies[1].dst_subresource.aspect_mask, vk::ImageAspectFlags::STENCIL);
        assert_eq!(c.extent, vk::Extent3D { width: 64, height: 32, depth: 1 });
        assert!(tape.mem_barriers[1].dst_stage.contains(S::EARLY_FRAGMENT_TESTS));
    }

    /// The tile pass: depth plane and stencil plane written through unordered views, then the
    /// lighting's depth test. The copies sit at the title's barriers, in order, with the
    /// barrier's own stages around them; resources without a twin get nothing.
    #[test]
    fn the_copies_sit_at_the_titles_barriers() {
        use crate::tape::Op;
        let t = One(twin());
        let mut tape = Tape::default();
        // Into unordered access, whole resource: both planes into their twins.
        let n = at_barriers(&mut tape, &t, &[
            ResBarrier::Transition { resource: 7, subresource: ALL, before: 0x10, after: 0x8, flags: 0 },
            ResBarrier::Transition { resource: 8, subresource: ALL, before: 0x10, after: 0x8, flags: 0 },
        ]);
        assert_eq!(n, 2);
        let ops: Vec<Op> = tape.ops.clone();
        assert!(matches!(ops[1], Op::CopyFromImage { src, .. } if src == t.0.depth));
        assert!(matches!(ops[2], Op::CopyFromImage { src, .. } if src == t.0.depth));
        assert!(matches!(ops[4], Op::CopyToImage { dst, .. } if dst == t.0.planes[0].image));
        assert!(matches!(ops[5], Op::CopyToImage { dst, .. } if dst == t.0.planes[1].image));
        assert_eq!(ops.len(), 7);
        let first = &tape.mem_barriers[0];
        assert!(first.src_stage.contains(S::LATE_FRAGMENT_TESTS) && first.dst_stage == S::COPY);
        // Out of unordered access, the stencil plane only (subresource 1): its twin into it.
        let mut tape = Tape::default();
        assert_eq!(at_barriers(&mut tape, &t, &[ResBarrier::Transition { resource: 7, subresource: 1, before: 0x8, after: 0x20, flags: 0 }]), 1);
        assert!(matches!(tape.ops[1], Op::CopyFromImage { src, .. } if src == t.0.planes[1].image));
        assert!(matches!(tape.ops[3], Op::CopyToImage { dst, .. } if dst == t.0.depth));
        let last = tape.mem_barriers.last().unwrap();
        assert!(last.src_stage == S::COPY && last.dst_stage.contains(S::EARLY_FRAGMENT_TESTS));
        // A UAV barrier, or a transition between two other states: nothing.
        let mut tape = Tape::default();
        assert_eq!(at_barriers(&mut tape, &t, &[ResBarrier::Uav { resource: 7 }, ResBarrier::Transition { resource: 7, subresource: ALL, before: 0x10, after: 0x20, flags: 0 }]), 0);
        assert!(tape.ops.is_empty());
        // Enhanced: out of unordered access to a depth read.
        let mut tape = Tape::default();
        let g = BarrierGroup { kind: 1, barriers: vec![GroupBarrier::Texture { resource: 7, sync: [0x80, 0x20], access: [0x10, 0x40], layout: [3, 5], subresources: [ALL, 0, 0, 0, 0, 0] }] };
        assert_eq!(at_groups(&mut tape, &t, &[g]), 2);
    }
}
