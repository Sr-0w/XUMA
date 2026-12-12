//! Views placed over a texture the GPU writes (docs/xuma/render-review.md F6).
//!
//! On the console the memory is the texture (CONTRACTS.md C1): a view the title places at the
//! address of a texture its GPU work writes (a render target, a depth target, an unordered
//! access texture, made as an object or itself placed) shows what that work wrote, whatever
//! description the view carries. The title uses it to read a texture through another format (a
//! packed-float view of a texture compute writes as 32-bit integers: sky and probe textures).
//!
//! On the host such a texture's contents are in its image only. A placed view of another
//! description at its address would be a second texture, filled from title memory nobody
//! writes: it reads black. As the imported renderer (`alias_at`) and the title-side layer do, a
//! placed view of a description the GPU does not write, with the same dimension, size, levels,
//! layers and texel width as the texture written at its address, is a view of that texture's
//! image in the view's format.
//!
//! A view whose description does not match the written texture's is counted (`mismatched`, with
//! the first one): it is made from title memory, which does not hold what the GPU wrote.
//!
//! Lifetimes: the alias records leave the placed table, and their descriptors the arena, when
//! the written texture goes or another one takes its address; a record named again is made
//! again from what is there then.

use std::collections::HashMap;

use frame::d3d::ResourceDesc;

use super::Renderer;
use crate::entries::EntryWriter;

/// The tag of the inline arena's keys of alias views (never a record's, nor a placed view's).
const ALIAS_VIEW_TAG: u32 = u32::from_le_bytes(*b"xALV");

/// How many distinct kinds of `written_over` the review names.
const WRITTEN_OVER_KINDS: usize = 12;

/// What makes two descriptions the same texels at one address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mips: u32,
    /// Bytes of an element and texels of its side (frame `tiling::format`).
    element: (u32, u32),
}

impl Shape {
    pub(super) fn of(d: &ResourceDesc) -> Option<Shape> {
        let f = frame::tiling::format(d.format)?;
        Some(Shape { dimension: d.dimension, width: d.width, height: d.height, depth_or_array: d.depth_or_array.max(1), mips: d.mip_levels(), element: (f.bytes, f.block) })
    }
}

#[derive(Default)]
struct Shown {
    records: Vec<(u32, u32)>,
    views: Vec<(u64, [u32; 10], bool)>,
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct AliasStats {
    /// Textures the GPU writes that have an address (now).
    pub written: u64,
    /// Placed records served by a written texture, the views made for them, records ended.
    pub records: u64,
    pub views_made: u64,
    pub ended: u64,
    /// A placed view of another shape over a texture object the GPU writes: made from title
    /// memory, into which the written texture is then written back (back.rs). Rule 32: an alias
    /// view that could not be made (the record reads null).
    pub mismatched: u64,
    pub not_made: u64,
    /// A placed view of another shape over a *placed* texture the GPU writes: the title may have
    /// given the memory another use since (a placed texture has no end the host sees). Counted,
    /// not an error.
    pub mismatched_placed: u64,
    /// A texture the GPU writes made at the address of another one the GPU writes, still alive.
    /// On the console both are the same memory: the second one shows what the first one's work
    /// wrote. Here each has its own image, so the second one starts without it (rule 32 gap,
    /// counted with its first kinds in `written_over_kinds`).
    pub written_over: u64,
}

#[derive(Default)]
pub(super) struct Aliases {
    /// Address -> the texture the GPU writes there (the latest made) and its shape.
    written_at: HashMap<u64, (u64, Shape)>,
    /// Written texture -> its address.
    address_of: HashMap<u64, u64>,
    /// (texture, view description, unordered) -> the view's key in the inline arena.
    views: HashMap<(u64, [u32; 10], bool), [u32; 3]>,
    /// Written texture -> the records and views that show it.
    shown: HashMap<u64, Shown>,
    /// Alias record -> the written texture it shows.
    target_of: HashMap<(u32, u32), u64>,
    next: u64,
    pub(super) stats: AliasStats,
    pub(super) first_mismatch: Option<String>,
    pub(super) first_not_made: Option<String>,
    /// The first distinct (earlier, later) description pairs of `written_over`.
    pub(super) written_over_kinds: Vec<String>,
}

/// What a placed view at an address is against the texture written there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Over {
    /// No written texture there, or the view's own description is one the GPU writes.
    Nothing,
    /// The written texture `id` shows through the view.
    Alias(u64),
    /// A written texture of another shape.
    Mismatch(u64),
}

impl Aliases {
    /// What a placed view of description `rd` at `address` is over.
    pub(super) fn over(&self, address: u64, rd: &ResourceDesc) -> Over {
        if address == 0 || rd.flags & 7 != 0 {
            return Over::Nothing;
        }
        let Some(&(id, shape)) = self.written_at.get(&address) else { return Over::Nothing };
        if Shape::of(rd) == Some(shape) { Over::Alias(id) } else { Over::Mismatch(id) }
    }

    /// Texture `id` of description `d`, which the GPU writes, is at `address`. Returns the texture
    /// that was there before (its aliases end).
    fn written(&mut self, id: u64, address: u64, d: &ResourceDesc) -> Option<u64> {
        let shape = Shape::of(d)?;
        let old = self.written_at.insert(address, (id, shape)).map(|o| o.0).filter(|&o| o != id);
        if let Some(o) = old {
            self.address_of.remove(&o);
        }
        self.address_of.insert(id, address);
        self.stats.written = self.written_at.len() as u64;
        old
    }

    /// Texture `id` went: no longer what its address shows.
    fn forget(&mut self, id: u64) {
        if let Some(a) = self.address_of.remove(&id) {
            if self.written_at.get(&a).is_some_and(|w| w.0 == id) {
                self.written_at.remove(&a);
            }
        }
        self.stats.written = self.written_at.len() as u64;
    }
}

impl Renderer {
    /// A texture was made: when the GPU writes it (render target, depth, unordered access) and
    /// it has an address, placed views of the same shape there show it from now on.
    pub(super) fn written_made(&mut self, id: u64, d: &ResourceDesc, address: Option<u64>) {
        let Some(address) = address.filter(|&a| a != 0 && d.flags & 7 != 0) else { return };
        if let Some(&(earlier, _)) = self.aliases.written_at.get(&address).filter(|w| w.0 != id) {
            self.aliases.stats.written_over += 1;
            if self.aliases.written_over_kinds.len() < WRITTEN_OVER_KINDS {
                let named = |r: &frame::d3d::ResourceDesc| format!("fmt {} {}x{}x{} mips {} flags {:#x}", r.format, r.width, r.height, r.depth_or_array, r.mips, r.flags);
                let kind = format!("{} -> {}", self.images.get(earlier).map_or("gone".to_owned(), |i| named(&i.info.desc)), named(d));
                if !self.aliases.written_over_kinds.contains(&kind) {
                    self.aliases.written_over_kinds.push(kind);
                }
            }
        }
        if let Some(old) = self.aliases.written(id, address, d) {
            self.alias_end(old);
        }
        // Placed textures made there from title memory before this one existed: their records
        // show this texture from now on (made again as its views when named).
        let shape = Shape::of(d);
        self.placed_end_at(address, |other| shape.is_some() && Shape::of(other) == shape);
    }

    /// The alias record `(w0, w1)` was named: the placed texture it shows, if it is one, is named.
    pub(super) fn alias_named(&mut self, w0: u32, w1: u32) {
        if let Some(&target) = self.aliases.target_of.get(&(w0, w1)) {
            self.placed_touch(target);
        }
    }

    /// Texture `id` went: the records that showed it leave the placed table.
    pub(super) fn written_gone(&mut self, id: u64) {
        self.t.twins.remove(&id);
        self.back_gone(id);
        self.aliases.forget(id);
        self.alias_end(id);
    }

    fn alias_end(&mut self, id: u64) {
        let Some(shown) = self.aliases.shown.remove(&id) else { return };
        for (w0, w1) in shown.records {
            self.aliases.target_of.remove(&(w0, w1));
            self.placed_table_take(w0, w1);
            self.aliases.stats.ended += 1;
        }
        for v in shown.views {
            if let Some(k) = self.aliases.views.remove(&v) {
                self.views.release_placed(k, self.serial);
            }
        }
    }

    /// The placed record `(w0, w1)` (a texture view of description `resource` and view words
    /// `rest` at `address`) when it lies over a texture the GPU writes: true when the record is
    /// served here (made, or counted as not made); false when it is an ordinary placed texture.
    pub(super) fn placed_alias(&mut self, w0: u32, w1: u32, unordered: bool, resource: &[u32; 14], rest: &[u32; 14], address: u64) -> bool {
        let Some(rd) = super::placed::parse_resource(resource) else { return false };
        let target = match self.aliases.over(address, &rd) {
            Over::Nothing => return false,
            Over::Mismatch(id) if id & super::placed::PLACED_ID != 0 => {
                self.aliases.stats.mismatched_placed += 1;
                self.back_reader(id);
                return false;
            }
            Over::Mismatch(id) => {
                self.aliases.stats.mismatched += 1;
                let images = &self.images;
                self.aliases.first_mismatch.get_or_insert_with(|| format!("view at {address:#x} {rd:?} over texture {id:#x} {:?}", images.get(id).map(|i| i.info.desc)));
                // Its texture is made from title memory: the written texture is kept there (back.rs).
                self.back_reader(id);
                return false;
            }
            Over::Alias(id) => id,
        };
        // A depth image shows its planes, not other formats of its bits.
        if self.images.get(target).is_none_or(|i| i.depth) {
            self.aliases.stats.mismatched += 1;
            self.aliases.first_mismatch.get_or_insert_with(|| format!("view at {address:#x} {rd:?} over depth or missing texture {target:#x}"));
            return false;
        }
        // The view's format: its own, else its resource description's (the texture's image has
        // another one).
        let mut desc = [0u32; 10];
        desc.copy_from_slice(&rest[..10]);
        if desc[0] == 0 {
            desc[0] = rd.format;
        }
        let vkey = (target, desc, unordered);
        let arena_key = match self.aliases.views.get(&vkey) {
            Some(&k) => k,
            None => {
                self.aliases.next += 1;
                let n = self.aliases.next;
                [ALIAS_VIEW_TAG, n as u32, (n >> 32) as u32]
            }
        };
        let view = if unordered { frame::views::View::Unordered { resource: target, counter: 0, desc: Some(desc) } } else { frame::views::View::Shader { resource: target, desc: Some(desc) } };
        let mut w = EntryWriter { gpu: &self.g, heap: &self.heap, res: &self.t.res, images: &mut self.images, bias: self.g.mem.device_bias(), align: 4, stats: &mut self.entry_stats };
        let Some(slot) = self.views.placed_slot(arena_key, crate::views::ViewRef::Entry(&view), &mut w) else {
            self.aliases.stats.not_made += 1;
            self.aliases.first_not_made.get_or_insert_with(|| format!("view {desc:x?} of written texture {target:#x} at {address:#x}"));
            return true;
        };
        let shown = self.aliases.shown.entry(target).or_default();
        if self.aliases.views.insert(vkey, arena_key).is_none() {
            self.aliases.stats.views_made += 1;
            shown.views.push(vkey);
        }
        if !self.placed_table_put(w0, w1, slot) {
            self.aliases.stats.not_made += 1;
            return true;
        }
        self.aliases.shown.entry(target).or_default().records.push((w0, w1));
        self.aliases.target_of.insert((w0, w1), target);
        self.aliases.stats.records += 1;
        self.placed_touch(target);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(format: u32, flags: u32) -> ResourceDesc {
        ResourceDesc { dimension: 3, alignment: 0, width: 256, height: 128, depth_or_array: 1, mips: 1, format, samples: 1, quality: 0, layout: 0, flags }
    }

    /// A packed-float view (DXGI 67) placed where compute writes a 32-bit integer texture (42,
    /// unordered access) shows that texture; so does any view of the same shape and texel width.
    #[test]
    fn a_view_of_the_same_shape_over_a_written_texture_is_its_alias() {
        let mut a = Aliases::default();
        assert_eq!(a.written(7, 0x4000_0000, &desc(42, 4)), None);
        assert_eq!(a.over(0x4000_0000, &desc(67, 0)), Over::Alias(7));
        assert_eq!(a.over(0x4000_0000, &desc(28, 0)), Over::Alias(7));
        // Another address, or address 0 (no memory): nothing.
        assert_eq!(a.over(0x4000_1000, &desc(67, 0)), Over::Nothing);
        assert_eq!(a.over(0, &desc(67, 0)), Over::Nothing);
        // The view's own description is one the GPU writes: its own texture (the same key when
        // the descriptions are the same).
        assert_eq!(a.over(0x4000_0000, &desc(42, 4)), Over::Nothing);
    }

    #[test]
    fn another_shape_over_a_written_texture_is_a_mismatch() {
        let mut a = Aliases::default();
        a.written(7, 0x4000_0000, &desc(42, 4));
        // Texels of another width, another size, more levels, an array.
        assert_eq!(a.over(0x4000_0000, &desc(10, 0)), Over::Mismatch(7));
        assert_eq!(a.over(0x4000_0000, &ResourceDesc { width: 128, ..desc(67, 0) }), Over::Mismatch(7));
        assert_eq!(a.over(0x4000_0000, &ResourceDesc { mips: 2, ..desc(67, 0) }), Over::Mismatch(7));
        assert_eq!(a.over(0x4000_0000, &ResourceDesc { depth_or_array: 6, ..desc(67, 0) }), Over::Mismatch(7));
        // A full chain named as 0 levels is the same chain.
        let mut b = Aliases::default();
        b.written(8, 0x5000_0000, &ResourceDesc { mips: 0, ..desc(42, 4) });
        assert_eq!(b.over(0x5000_0000, &ResourceDesc { mips: 9, ..desc(67, 0) }), Over::Alias(8));
    }

    /// The latest texture made at an address is what it shows; a texture gone shows nothing.
    #[test]
    fn the_address_follows_the_textures_made_and_gone() {
        let mut a = Aliases::default();
        a.written(7, 0x4000_0000, &desc(42, 4));
        assert_eq!(a.written(9, 0x4000_0000, &desc(42, 1)), Some(7), "the texture before ends its aliases");
        assert_eq!(a.over(0x4000_0000, &desc(67, 0)), Over::Alias(9));
        // The old texture's end does not take the new one's address.
        a.forget(7);
        assert_eq!(a.over(0x4000_0000, &desc(67, 0)), Over::Alias(9));
        a.forget(9);
        assert_eq!(a.over(0x4000_0000, &desc(67, 0)), Over::Nothing);
        assert_eq!(a.stats.written, 0);
    }
}
