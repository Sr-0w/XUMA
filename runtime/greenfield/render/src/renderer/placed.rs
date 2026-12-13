//! Views of placed memory (docs/xuma/render-core.md "View lifetime"): textures the title describes
//! by a record that carries their address and shape, with no resource object (its streamed
//! textures, about 4,000 a second). The title side tells each record it names (`ViewPlaced`). Here,
//! once per content:
//! * the texture: one image per (address, resource description, base level), made, filled from
//!   title memory and registered with the derived registry as any texture copy (refilled when its
//!   memory changes). A view that starts above level 0 names a texture the title holds from that
//!   level on (a streamed texture): its image has those levels only and its copy the bytes that
//!   hold them (renderer/held.rs);
//! * the view: its descriptor in the inline arena, pinned (the host does not see the shaders'
//!   lookups), and the record's entry in the placed table the translated shaders probe
//!   (`PLACED_KEYS`).
//!
//! Ends (docs/xuma/streaming.md section 4):
//! * **a placement ends nothing**: two descriptions over the same bytes are two copies of those
//!   bytes, both kept correct by the derived registry;
//! * **a written copy that is contested or unnamed ends**: when the title writes bytes a placed
//!   texture was made from (the registry's content invalidation) and another placed texture lies
//!   over those bytes (the title reused the memory), or none of its records was named for
//!   [`IDLE_WRITTEN`] Presents, it ends instead of being filled again (refilling would show the new
//!   texture's bytes through the old description, and keeps dead copies: 16 GB of them in xr51);
//!   otherwise it is filled again (more levels streamed into it);
//! * **pressure**: when the inline arena is three quarters full, the textures idle the longest
//!   end; for room on the card the reclaimer (room.rs, `Images::drain_plan`) ends the placed
//!   textures of the blocks it empties (`placed_evict`).
//!
//! A record named again after its texture ended is made again. An ended texture's records leave
//! the table at once; their slots and the image go once the GPU completed the work submitted so far.

use frame::views::{ResolvedRef, VIEW_TAG};

use super::Renderer;
use crate::entries::EntryWriter;

/// The tag of the inline arena's keys of placed views (never a record's: records carry `VIEW_TAG`).
const PLACED_VIEW_TAG: u32 = u32::from_le_bytes(*b"xPLV");

/// The texture ids of placed textures (above every title object id).
pub(super) const PLACED_ID: u64 = 1 << 63;

/// A placed texture's key: its address, resource description and the title's level its image
/// starts at (renderer/held.rs).
type TextureKey = (u64, [u32; 14], u32);

impl Placed {
    /// Whether `id` is a placed texture (the reclaimer may end it: `placed_evict`).
    pub(super) fn has(&self, id: u64) -> bool {
        self.by_id.contains_key(&id)
    }
}

/// Placed textures and their views.
#[derive(Default)]
pub(super) struct Placed {
    /// Texture key (address, resource description, base level) -> texture id.
    textures: std::collections::HashMap<TextureKey, u64>,
    /// Texture id -> (address, end, key, its records, the Present count when a record of it was
    /// last named).
    by_id: std::collections::HashMap<u64, (u64, u64, TextureKey, Vec<(u32, u32)>, u64, Vec<(u64, [u32; 10], bool)>)>,
    /// A view of a placed texture: (texture, view description, unordered) -> its key in the
    /// inline arena. Records naming the same view share its slot.
    views: std::collections::HashMap<(u64, [u32; 10], bool), [u32; 3]>,
    next_view: u64,
    /// Start address -> the placed textures starting there (overlap queries).
    starts: std::collections::BTreeMap<u64, Vec<u64>>,
    /// Record (w0, w1) -> its texture id.
    record_texture: std::collections::HashMap<(u32, u32), u64>,
    /// Record (w0, w1) -> placed table entry.
    entries: std::collections::HashMap<(u32, u32), u32>,
    /// Placed table entry -> record.
    taken: std::collections::HashMap<u32, (u32, u32)>,
    /// Placed table entry -> the heap index of its descriptor (to move an entry, placed_table.rs).
    entry_slots: std::collections::HashMap<u32, u32>,
    /// Records out of the table whose rows stay for work in flight (placed_table.rs `Leaving`).
    leaving: super::placed_table::Leaving,
    /// Records named while their texture was put off for want of room (images.rs `put_off`):
    /// their views are made once it is ([`Renderer::placed_made`]).
    waiting: std::collections::HashMap<u64, Vec<(u32, u32)>>,
    next: u64,
    pub(super) stats: PlacedStats,
    /// The first failure of each kind (for the report).
    pub(super) first_fail: Option<String>,
    pub(super) first_fail_texture: Option<String>,
    pub(super) first_fail_image: Option<String>,
    pub(super) first_fail_view: Option<String>,
}

/// Counters.
#[derive(Default, Debug, Clone, Copy)]
pub(super) struct PlacedStats {
    pub records: u64,
    pub views_made: u64,
    pub textures_made: u64,
    /// Of those: made from a level above 0 (held.rs), and the bytes of title memory their copies
    /// take against the bytes of their whole chains.
    pub textures_held: u64,
    pub held_bytes: u64,
    pub held_whole_bytes: u64,
    pub textures_ended: u64,
    /// Ends under pressure (idle textures), and the pressure checks that found none to end.
    pub evicted: u64,
    /// Placed textures ended because the same texture was made held from a lower level (one that
    /// is not a streamed image, or that could not grow).
    pub superseded_by_levels: u64,
    /// Streamed textures that grew to a lower level in place (M7).
    pub grown: u64,
    /// Ends on a write: contested (another placed texture over its bytes) or unnamed.
    pub ended_contested: u64,
    pub ended_unnamed: u64,
    /// Ends for VRAM room.
    pub evicted_for_room: u64,
    pub pressure_none_idle: u64,
    pub buffers: u64,
    /// Records of a texture view of no memory (address 0): the null view, nothing made.
    pub null_views: u64,
    /// Rule 32: a record whose view could not be made, or whose table probes were all taken.
    pub not_made: u64,
    pub table_full: u64,
    /// Records moved within their probe window to make room for another (placed_table.rs).
    pub table_moves: u64,
    pub bad_shape: u64,
    /// Why views were not made: description not parsed, no texture from it, image refused, no
    /// arena slot or descriptor.
    pub fail_parse: u64,
    pub fail_texture: u64,
    pub fail_image: u64,
    pub fail_view: u64,
    /// Records named while their texture was put off (made once it is), and view-table entries
    /// that hold a placed view, made as views of their placed texture (`placed_entry_view`).
    pub views_waiting: u64,
    pub entries: u64,
    /// Placed texture entries past the GPU's title window (rule 32: null).
    pub outside_window: u64,
}

impl Placed {
    /// Whether the placed record `(w0, w1)` has its entry in the placed table (diagnostics).
    /// The texture a record in the table shows: (id, its title address).
    pub(super) fn texture_of(&self, w0: u32, w1: u32) -> Option<(u64, u64)> {
        self.entries.get(&(w0, w1))?;
        let id = *self.record_texture.get(&(w0, w1))?;
        Some((id, self.by_id.get(&id).map_or(0, |t| t.0)))
    }
}

impl Renderer {
    /// The census saw placed record `(w0, w1)`: its texture marked named; false when it has none.
    pub(super) fn placed_mark_named(&mut self, w0: u32, w1: u32) -> bool {
        // (A record served by a texture the GPU writes has an entry and no placed texture of its
        // own: named, and so is that texture when it is a placed one.)
        let Some(&id) = self.placed.record_texture.get(&(w0, w1)) else {
            self.alias_named(w0, w1);
            return self.placed.entries.contains_key(&(w0, w1));
        };
        if let Some(t) = self.placed.by_id.get_mut(&id) {
            t.4 = self.presents;
        }
        self.images.touch(id);
        true
    }

    /// The title named the placed record `(w0, w1)`: its texture and view made if they are not.
    pub(super) fn placed_view(&mut self, w0: u32, w1: u32) {
        self.placed.stats.records += 1;
        if self.placed.entries.contains_key(&(w0, w1)) {
            match self.placed.record_texture.get(&(w0, w1)).copied() {
                Some(id) => self.placed_touch(id),
                None => self.alias_named(w0, w1),
            }
            return;
        }
        let (unordered, resource, rest, address) = match self.table.resolve_ref([VIEW_TAG, w0, w1]) {
            ResolvedRef::Placed { unordered, resource, rest, address } => (unordered, *resource, *rest, address),
            _ => {
                self.placed.stats.bad_shape += 1;
                return;
            }
        };
        // Buffer views are read by address in the shaders (the shape rows).
        if resource[0] == crate::desc::DIM_BUFFER {
            self.placed.stats.buffers += 1;
            return;
        }
        // A view of no memory (address 0) of a texture the GPU does not write is the title's null
        // view with a shape: it reads zero, which is what a record absent from the placed table
        // reads (the null descriptor). No texture is made for it: an image of that shape would
        // hold whatever its memory held (it has no contents to fill it from).
        if null_view(address, &resource) {
            self.placed.stats.null_views += 1;
            return;
        }
        // Over a texture the GPU writes: a view of that texture (alias.rs).
        if self.placed_alias(w0, w1, unordered, &resource, &rest, address) {
            return;
        }
        let Some(id) = self.placed_texture(unordered, &resource, &rest, address) else {
            self.placed.stats.not_made += 1;
            return;
        };
        // Its image put off for want of room: the view is made once it is (`placed_made`).
        if self.images.get(id).is_none() && self.images.waits(id) {
            self.placed.waiting.entry(id).or_default().push((w0, w1));
            self.placed.stats.views_waiting += 1;
            self.images.touch(id);
            return;
        }
        // The view's descriptor, pinned in the inline arena.
        let mut desc = [0u32; 10];
        desc.copy_from_slice(&rest[..10]);
        let view = if unordered {
            frame::views::View::Unordered { resource: id, counter: 0, desc: Some(desc) }
        } else {
            frame::views::View::Shader { resource: id, desc: Some(desc) }
        };
        let vkey = (id, desc, unordered);
        let arena_key = match self.placed.views.get(&vkey) {
            Some(&k) => k,
            None => {
                self.placed.next_view += 1;
                let n = self.placed.next_view;
                [PLACED_VIEW_TAG, n as u32, (n >> 32) as u32]
            }
        };
        let mut w = EntryWriter { gpu: &self.g, heap: &self.heap, res: &self.t.res, images: &mut self.images, bias: self.g.mem.device_bias(), align: 4, stats: &mut self.entry_stats };
        let Some(slot) = self.views.placed_slot(arena_key, crate::views::ViewRef::Entry(&view), &mut w) else {
            self.placed.stats.not_made += 1;
            self.placed.stats.fail_view += 1;
            self.placed.first_fail_view.get_or_insert_with(|| format!("view {desc:x?} of texture {id:#x}, arena {} used", self.views.inline_views()));
            return;
        };
        if self.placed.views.insert(vkey, arena_key).is_none() {
            self.placed.stats.views_made += 1;
            if let Some(t) = self.placed.by_id.get_mut(&id) {
                t.5.push(vkey);
            }
        }
        // Its entry in the placed table.
        if !self.placed_table_put(w0, w1, slot) {
            return;
        }
        if let Some(t) = self.placed.by_id.get_mut(&id) {
            t.3.push((w0, w1));
            t.4 = self.presents;
        }
        self.images.touch(id);
        self.placed.record_texture.insert((w0, w1), id);
    }

    /// The placed texture (made from title memory) a view at `address` of description
    /// `resource` and view words `rest` shows: found, grown (M7) or made. `None` when its
    /// description makes no texture or its image fails. Its image may be put off for want of
    /// room (`Images::waits`): it is made at a later submission.
    fn placed_texture(&mut self, unordered: bool, resource: &[u32; 14], rest: &[u32; 14], address: u64) -> Option<u64> {
        // The level the view starts at: the title holds the texture from there on (held.rs). A
        // texture already held from a lower level has the view's levels too.
        let first = super::held::first_level(unordered, rest);
        let base = self.placed_base(resource, address, first)?;
        let filler = without_filler(resource);
        let key = (address, filler, base);
        let found = (0..=base).find_map(|b| self.placed.textures.get(&(address, filler, b)).copied());
        found.or_else(|| self.placed_grow(key, resource, first)).or_else(|| self.make_placed_texture(key, resource, address, first))
    }

    /// A view-table entry holds a view of placed memory (the title side makes one an entry when
    /// its address does not fit an inline record, or the shapes are full): the view the entry
    /// writer makes at the entry's slot. A texture view is a view of the placed texture
    /// (`placed_texture`, or the texture the GPU writes there, alias.rs), with the view's own
    /// words; a view of no memory is the null view; a buffer or structure view stays as it is
    /// (the writer reads it by its address: entries.rs `plan`). `None` when no texture can be
    /// made from it (counted: the entry reads null, loudly).
    pub(super) fn placed_entry_view(&mut self, unordered: bool, resource: &[u32; 14], desc: &[u32; 16]) -> Option<frame::views::View> {
        let (rest, address) = crate::entries::placed_entry_words(desc);
        let as_view = |id: u64, words: [u32; 10]| {
            if unordered {
                frame::views::View::Unordered { resource: id, counter: 0, desc: Some(words) }
            } else {
                frame::views::View::Shader { resource: id, desc: Some(words) }
            }
        };
        if resource[0] == crate::desc::DIM_BUFFER || desc[1] == crate::desc::DIM_STRUCTURE {
            return Some(frame::views::View::Placed { unordered, resource: *resource, desc: *desc });
        }
        self.placed.stats.entries += 1;
        if null_view(address, resource) {
            self.placed.stats.null_views += 1;
            return Some(as_view(0, rest[..10].try_into().expect("ten words")));
        }
        if let Some((target, words)) = self.alias_target(unordered, resource, &rest, address) {
            self.placed_touch(target);
            return Some(as_view(target, words));
        }
        // Past the title window the GPU reaches no byte of it: a texture made there could never
        // be filled (fill.rs `outside`). The title side names such memory only through resources
        // our runtime placed in host memory (docs/xuma/audit/device-lost-xr98.md section 3).
        if !crate::in_title_window(address, 1) {
            self.placed.stats.not_made += 1;
            self.placed.stats.outside_window += 1;
            umem::loud::fail("xuma-render: a view-table entry's placed texture view lies past the GPU's title window (reads null)", || format!("address {address:#x} resource {resource:x?}"));
            return None;
        }
        let Some(id) = self.placed_texture(unordered, resource, &rest, address) else {
            self.placed.stats.not_made += 1;
            umem::loud::fail("xuma-render: a view-table entry's placed texture view makes no texture (reads null)", || format!("address {address:#x} resource {resource:x?}"));
            return None;
        };
        self.placed_touch(id);
        Some(as_view(id, rest[..10].try_into().expect("ten words")))
    }

    /// Placed texture `id`, put off for want of room, was made (renderer/copies.rs
    /// `adopt_named`): the views of the records named meanwhile are made now.
    pub(super) fn placed_made(&mut self, id: u64) {
        let Some(records) = self.placed.waiting.remove(&id) else { return };
        for (w0, w1) in records {
            self.placed_view(w0, w1);
        }
    }

    /// The title's level the image of the texture at `address` starts at for a view from level
    /// `first` (held.rs). `None` (counted) when the description does not parse.
    fn placed_base(&mut self, resource: &[u32; 14], address: u64, first: u32) -> Option<u32> {
        if first == 0 {
            return Some(0);
        }
        let Some(desc) = parse_resource(resource) else {
            self.placed.stats.fail_parse += 1;
            self.placed.first_fail.get_or_insert_with(|| format!("parse: resource {resource:x?} at {address:#x}"));
            return None;
        };
        Some(super::held::base_of(address, resource, desc, first))
    }

    /// Placed texture `id` was named now (it does not end as idle or unnamed).
    pub(super) fn placed_touch(&mut self, id: u64) {
        if let Some(t) = self.placed.by_id.get_mut(&id) {
            t.4 = self.presents;
        }
        self.images.touch(id);
    }

    /// Ends the placed textures made from title memory (not GPU-written) that start at `address`
    /// and whose description `same` accepts: a texture the GPU writes was made there, and their
    /// records are to show it (alias.rs); named again, they are made as its views.
    pub(super) fn placed_end_at(&mut self, address: u64, same: impl Fn(&frame::d3d::ResourceDesc) -> bool) {
        let Some(ids) = self.placed.starts.get(&address).cloned() else { return };
        for id in ids {
            let Some(t) = self.placed.by_id.get(&id) else { continue };
            if parse_resource(&t.2.1).is_some_and(|d| d.flags & 7 == 0 && same(&d)) {
                self.end_placed(id);
            }
        }
    }

    /// Puts record `(w0, w1)` in the placed table, naming the descriptor at heap index `slot`.
    /// False (rule 32, counted) when every entry its lookup probes is taken.
    pub(super) fn placed_table_put(&mut self, w0: u32, w1: u32, slot: u32) -> bool {
        use super::placed_table::{displace, window};
        let free = window(w0, w1).find(|e| !self.placed.taken.contains_key(e));
        let e = match free {
            Some(e) => e,
            // The window is full: an occupant moves within its own window (placed_table.rs),
            // written at its new entry before its old one is given away.
            None => match displace(w0, w1, |e| self.placed.taken.get(&e).copied()) {
                Some(moves) => {
                    for &(from, to) in &moves {
                        let mover = self.placed.taken[&from];
                        let mover_slot = self.placed.entry_slots.get(&from).copied().unwrap_or(0);
                        self.heap.set_placed(to, mover.0, mover.1, mover_slot);
                        // A leaving record keeps leaving from its new entry.
                        if self.placed.entries.get(&mover) == Some(&from) {
                            self.placed.entries.insert(mover, to);
                        } else {
                            self.placed.leaving.moved(mover, from, to);
                        }
                        self.placed.taken.remove(&from);
                        self.placed.taken.insert(to, mover);
                        self.placed.entry_slots.insert(to, mover_slot);
                        self.placed.stats.table_moves += 1;
                    }
                    // The last mover left an entry of this record's window (overwritten below).
                    moves[moves.len() - 1].0
                }
                None => {
                    self.placed.stats.table_full += 1;
                    umem::loud::fail("xuma-render: the placed view table has no free entry within its probes", || format!("record {w0:#x} {w1:#x}"));
                    return false;
                }
            },
        };
        self.heap.set_placed(e, w0, w1, slot);
        self.placed.entries.insert((w0, w1), e);
        self.placed.taken.insert(e, (w0, w1));
        self.placed.entry_slots.insert(e, slot);
        true
    }

    /// Takes record `(w0, w1)` out of the placed table: named again it is made again, but its
    /// row stays for the work submitted so far and the submission being built, which may probe
    /// it (C9.4), and is emptied once the GPU passed them ([`Renderer::placed_completed`]). Its
    /// descriptor is the caller's to release, through [`Renderer::placed_release_slot`] (the same
    /// last use).
    pub(super) fn placed_table_take(&mut self, w0: u32, w1: u32) {
        if let Some(e) = self.placed.entries.remove(&(w0, w1)) {
            self.placed.leaving.push(self.serial + 1, e, (w0, w1));
        }
    }

    /// Releases a placed or alias view's arena slot `key` after the rows that name it
    /// ([`Renderer::placed_table_take`]): once the GPU passed the submission being built.
    pub(super) fn placed_release_slot(&mut self, key: [u32; 3]) {
        self.views.release_placed(key, self.serial + 1);
    }

    /// The timeline reached `done`: rows of records that left the table and that no work in
    /// flight may probe any more are emptied (unless another record took the entry since).
    pub(super) fn placed_completed(&mut self, done: u64) {
        let (taken, slots, heap) = (&mut self.placed.taken, &mut self.placed.entry_slots, &self.heap);
        let entries = &self.placed.entries;
        self.placed.leaving.completed(done, |e, r| {
            if taken.get(&e) == Some(&r) && entries.get(&r) != Some(&e) {
                taken.remove(&e);
                slots.remove(&e);
                heap.set_placed(e, 0, 0, 0);
            }
        });
    }

    /// Makes the image of placed texture `key` at `address` for a view from level `first`. `None`
    /// when the description makes no texture or its image fails.
    fn make_placed_texture(&mut self, key: TextureKey, resource: &[u32; 14], address: u64, first: u32) -> Option<u64> {
        let Some(desc) = parse_resource(resource) else {
            self.placed.stats.fail_parse += 1;
            self.placed.first_fail.get_or_insert_with(|| format!("parse: resource {resource:x?} at {address:#x}"));
            return None;
        };
        let Some(held) = super::held::held(address, resource, desc, first) else {
            self.placed.stats.fail_texture += 1;
            self.placed.first_fail_texture.get_or_insert_with(|| format!("{desc:?} at {address:#x}"));
            return None;
        };
        debug_assert_eq!(held.base, key.2);
        let end = address + held.bytes;
        if held.base > 0 {
            self.placed.stats.textures_held += 1;
            self.placed.stats.held_bytes += held.bytes;
            self.placed.stats.held_whole_bytes += held.info.tiled_bytes.unwrap_or(held.bytes);
        }
        self.placed.next += 1;
        let id = PLACED_ID | self.placed.next;
        self.texture_made(id, held.info, held.base);
        // (Put off for want of room it is kept: made at a later submission, `placed_made`.)
        if self.images.get(id).is_none() && !self.images.waits(id) {
            self.placed.stats.fail_image += 1;
            self.placed.first_fail_image.get_or_insert_with(|| format!("{desc:?} at {address:#x}"));
            return None;
        }
        self.placed.textures.insert(key, id);
        self.placed.by_id.insert(id, (address, end, key, Vec::new(), self.presents, Vec::new()));
        self.placed.starts.entry(address).or_default().push(id);
        self.placed.stats.textures_made += 1;
        // The same texture held from a higher level (fewer levels streamed when it was made): this
        // one holds its levels too, so it ends now (its records are made again, over this one, when
        // next named: `placed_view` looks for a base at or below the view's). Kept until idle
        // under pressure, every streamed texture had a copy per level step it streamed through.
        let older: Vec<u64> = (key.2 + 1..=MAX_BASE).filter_map(|b| self.placed.textures.get(&(key.0, key.1, b)).copied()).collect();
        for o in older {
            self.end_placed(o);
            self.placed.stats.superseded_by_levels += 1;
        }
        if xuma_debug::on(xuma_debug::Cat::Placed) {
            xuma_debug::record(xuma_debug::Cat::Placed, "texture made", id, address, end - address);
        }
        Some(id)
    }

    /// The texture of `key` (address, description, base level) as a streamed texture held from a
    /// higher level that grows to `key`'s base (M7): its image binds the levels it lacked, it is
    /// registered over the longer prefix and owes the bytes of the new levels; its records and
    /// views stand (they name levels it still has). `None` when there is no such texture or it
    /// cannot grow: the caller makes the texture again (it supersedes the older one).
    fn placed_grow(&mut self, key: TextureKey, resource: &[u32; 14], first: u32) -> Option<u64> {
        let (address, filler, base) = key;
        let (old_key, id) = (base + 1..=MAX_BASE).find_map(|b| self.placed.textures.get(&(address, filler, b)).map(|&id| ((address, filler, b), id)))?;
        if !self.images.is_streamed(id) {
            return None;
        }
        let held = super::held::held(address, resource, parse_resource(resource)?, first)?;
        if held.base != base {
            return None;
        }
        let range = (address, held.bytes);
        let new_levels = self.images.grow(&self.g, id, held.info, base)?;
        self.placed.textures.remove(&old_key);
        self.placed.textures.insert(key, id);
        if let Some(t) = self.placed.by_id.get_mut(&id) {
            t.1 = address + held.bytes;
            t.2 = key;
        }
        self.placed.stats.grown += 1;
        self.placed.stats.held_bytes += new_levels.1;
        self.copy_widened(id, range);
        // The new levels' bytes, exactly (written by the title before it named them).
        self.fills.owe(id, crate::fill::Owed::exact(vec![new_levels]));
        if !self.refill.contains(&id) {
            self.refill.push(id);
        }
        Some(id)
    }

    /// Ends placed texture `id`: its records leave the table now; their slots and the image go
    /// once the GPU completed the work submitted so far.
    fn end_placed(&mut self, id: u64) {
        let Some((address, _, key, records, _, views)) = self.placed.by_id.remove(&id) else { return };
        self.placed.waiting.remove(&id);
        for r in records {
            self.placed.record_texture.remove(&r);
            self.placed_table_take(r.0, r.1);
        }
        for v in views {
            if let Some(k) = self.placed.views.remove(&v) {
                self.placed_release_slot(k);
            }
        }
        self.placed.textures.remove(&key);
        if let Some(v) = self.placed.starts.get_mut(&address) {
            v.retain(|&x| x != id);
            if v.is_empty() {
                self.placed.starts.remove(&address);
            }
        }
        self.gone(id);
        self.placed.stats.textures_ended += 1;
        if xuma_debug::on(xuma_debug::Cat::Placed) {
            xuma_debug::record(xuma_debug::Cat::Placed, "texture ended", id, address, self.serial);
        }
    }
}

/// The highest base level a placed texture is held from (a 2^15 side).
const MAX_BASE: u32 = 15;
/// Presents without a record named after which a written placed texture ends.
const IDLE_WRITTEN: u64 = 60;
/// The longest placed texture (an overlap query looks this far below an address).
const LONGEST: u64 = 1 << 30;

impl Renderer {
    /// The title wrote bytes placed texture `id` was made from: true when it ended (contested or
    /// unnamed), false when it is to be filled again.
    pub(super) fn placed_written(&mut self, id: u64) -> bool {
        let Some(&(address, end, _, _, seen, _)) = self.placed.by_id.get(&id) else { return false };
        let contested = self.placed.starts.range(address.saturating_sub(LONGEST)..end).flat_map(|(_, v)| v.iter()).any(|&o| o != id && self.placed.by_id.get(&o).is_some_and(|t| t.1 > address && t.0 < end));
        let unnamed = self.presents.saturating_sub(seen) >= IDLE_WRITTEN;
        if !(contested || unnamed) {
            return false;
        }
        if contested {
            self.placed.stats.ended_contested += 1;
        } else {
            self.placed.stats.ended_unnamed += 1;
        }
        self.end_placed(id);
        true
    }
}

/// Presents without a record named before a placed texture may end under pressure.
const IDLE_PRESENTS: u64 = 600;
/// The inline arena's use above which idle placed textures end, and the use they end down to.
const HIGH_WATER: usize = (vkshader::emit::INLINE_VIEWS as usize) * 3 / 4;
const LOW_WATER: usize = (vkshader::emit::INLINE_VIEWS as usize) * 3 / 5;

impl Renderer {
    /// The reclaimer (renderer/room.rs, `Images::drain_plan`): placed texture `id` ends for room
    /// (made again when a record names it). False when it is not a placed texture.
    pub(super) fn placed_evict(&mut self, id: u64) -> bool {
        if !self.placed.by_id.contains_key(&id) {
            return false;
        }
        self.end_placed(id);
        self.placed.stats.evicted_for_room += 1;
        true
    }

}

impl Renderer {
    /// At each Present: under pressure (the inline arena three quarters full), the placed textures
    /// idle the longest end, down to [`LOW_WATER`].
    pub(super) fn placed_pressure(&mut self) {
        if self.views.inline_views() < HIGH_WATER {
            return;
        }
        let now = self.presents;
        let mut idle: Vec<(u64, u64)> = self.placed.by_id.iter().filter(|(_, t)| now.saturating_sub(t.4) >= IDLE_PRESENTS).map(|(&id, t)| (t.4, id)).collect();
        if idle.is_empty() {
            self.placed.stats.pressure_none_idle += 1;
            return;
        }
        idle.sort_unstable();
        for (_, id) in idle {
            if self.views.inline_views() <= LOW_WATER {
                break;
            }
            self.end_placed(id);
            self.placed.stats.evicted += 1;
        }
    }
}

/// Whether a placed texture view at `address` of description words `resource` is a view of no
/// memory: address 0 and a description the GPU does not write (render target, depth, unordered
/// access: flags word 12).
fn null_view(address: u64, resource: &[u32; 14]) -> bool {
    address == 0 && resource[12] & 7 == 0
}

/// The resource description of a placed record's 14 words.
pub(super) fn parse_resource(resource: &[u32; 14]) -> Option<frame::d3d::ResourceDesc> {
    let mut b = [0u8; 56];
    for (i, w) in resource.iter().enumerate() {
        b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    frame::d3d::ResourceDesc::parse(&b)
}

/// A resource description without the words the title leaves unset (its stack's garbage): two
/// records of one texture differ there (xuma-gpu-vk `resource::without_filler`).
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_of_no_memory_is_the_null_view_unless_the_gpu_writes_it() {
        let mut r = [0u32; 14];
        r[0] = 3;
        assert!(null_view(0, &r));
        assert!(!null_view(0x1000, &r));
        // An unordered access texture "at 0" is the host's own.
        r[12] = 4;
        assert!(!null_view(0, &r));
        // The flags word is where the description's parser reads it.
        assert_eq!(parse_resource(&r).unwrap().flags, 4);
    }
}

fn without_filler(r: &[u32; 14]) -> [u32; 14] {
    let mut k = *r;
    // Words 1 (alignment, high half) and 13 (after the flags) carry no texture fact.
    k[1] = 0;
    k[13] = 0;
    k
}
