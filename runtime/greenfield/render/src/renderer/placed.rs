//! Views of placed memory (docs/xuma/render-core.md "View lifetime"): textures the title describes
//! by a record that carries their address and shape, with no resource object (its streamed
//! textures, about 4,000 a second). The title side tells each record it names (`ViewPlaced`). Here,
//! once per content:
//! * the texture: one image per (address, resource description), made, filled from title memory
//!   and registered with the derived registry as any texture copy (refilled when its memory
//!   changes);
//! * the view: its descriptor in the inline arena, pinned (the host does not see the shaders'
//!   lookups), and the record's entry in the placed table the translated shaders probe
//!   (`PLACED_KEYS`).
//!
//! A texture ends when another texture's description is placed over its memory (the title reused
//! it): its records leave the table at once, their slots and the image after the GPU completed the
//! work submitted so far.

use std::collections::BTreeMap;

use frame::views::{ResolvedRef, VIEW_TAG};
use vkshader::emit::{placed_hash, PLACED_PROBES, PLACED_TABLE_ENTRIES};

use super::Renderer;
use crate::entries::EntryWriter;

/// The texture ids of placed textures (above every title object id).
const PLACED_ID: u64 = 1 << 63;

/// Placed textures and their views.
#[derive(Default)]
pub(super) struct Placed {
    /// Texture key (address, resource description) -> texture id.
    textures: std::collections::HashMap<(u64, [u32; 14]), u64>,
    /// Texture id -> (address, end, key, its records).
    by_id: std::collections::HashMap<u64, (u64, u64, (u64, [u32; 14]), Vec<(u32, u32)>)>,
    /// Address -> texture id (start of each live texture's bytes).
    starts: BTreeMap<u64, u64>,
    /// Record (w0, w1) -> placed table entry.
    entries: std::collections::HashMap<(u32, u32), u32>,
    /// Placed table entry -> record.
    taken: std::collections::HashMap<u32, (u32, u32)>,
    next: u64,
    pub(super) stats: PlacedStats,
}

/// Counters.
#[derive(Default, Debug, Clone, Copy)]
pub(super) struct PlacedStats {
    pub records: u64,
    pub views_made: u64,
    pub textures_made: u64,
    pub textures_ended: u64,
    pub buffers: u64,
    /// Rule 32: a record whose view could not be made, or whose table probes were all taken.
    pub not_made: u64,
    pub table_full: u64,
    pub bad_shape: u64,
}

impl Placed {
    /// Whether the placed record `(w0, w1)` has its entry in the placed table (diagnostics).
    pub(super) fn has_record(&self, w0: u32, w1: u32) -> bool {
        self.entries.contains_key(&(w0, w1))
    }
}

impl Renderer {
    /// The title named the placed record `(w0, w1)`: its texture and view made if they are not.
    pub(super) fn placed_view(&mut self, w0: u32, w1: u32) {
        self.placed.stats.records += 1;
        if self.placed.entries.contains_key(&(w0, w1)) {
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
        let key = (address, without_filler(&resource));
        let id = match self.placed.textures.get(&key) {
            Some(&id) => id,
            None => match self.make_placed_texture(key, &resource, address) {
                Some(id) => id,
                None => {
                    self.placed.stats.not_made += 1;
                    return;
                }
            },
        };
        // The view's descriptor, pinned in the inline arena.
        let mut desc = [0u32; 10];
        desc.copy_from_slice(&rest[..10]);
        let view = if unordered {
            frame::views::View::Unordered { resource: id, counter: 0, desc: Some(desc) }
        } else {
            frame::views::View::Shader { resource: id, desc: Some(desc) }
        };
        let mut w = EntryWriter { gpu: &self.g, heap: &self.heap, res: &self.t.res, images: &mut self.images, bias: self.g.mem.device_bias(), align: 4, stats: &mut self.entry_stats };
        let Some(slot) = self.views.placed_slot([VIEW_TAG, w0, w1], crate::views::ViewRef::Entry(&view), &mut w) else {
            self.placed.stats.not_made += 1;
            return;
        };
        // Its entry in the placed table.
        let first = placed_hash(w0, w1);
        let Some(e) = (0..PLACED_PROBES).map(|p| (first + p) & (PLACED_TABLE_ENTRIES - 1)).find(|e| !self.placed.taken.contains_key(e)) else {
            self.placed.stats.table_full += 1;
            self.views.release_placed([VIEW_TAG, w0, w1], self.serial);
            umem::loud::fail("xuma-render: the placed view table has no free entry within its probes", || format!("record {w0:#x} {w1:#x}"));
            return;
        };
        self.heap.set_placed(e, w0, w1, slot);
        self.placed.entries.insert((w0, w1), e);
        self.placed.taken.insert(e, (w0, w1));
        if let Some(t) = self.placed.by_id.get_mut(&id) {
            t.3.push((w0, w1));
        }
        self.placed.stats.views_made += 1;
    }

    /// Makes the image of placed texture `key` at `address`, ending the textures whose memory it
    /// takes. `None` when the description makes no texture or its image fails.
    fn make_placed_texture(&mut self, key: (u64, [u32; 14]), resource: &[u32; 14], address: u64) -> Option<u64> {
        let mut b = [0u8; 56];
        for (i, w) in resource.iter().enumerate() {
            b[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let desc = frame::d3d::ResourceDesc::parse(&b)?;
        let info = frame::texture::TextureInfo::build(frame::texture::TexKey::Placed { address, desc: *resource }, desc, Some(address), None, 0)?;
        let end = address + info.tiled_bytes.unwrap_or(1).max(1);
        // The title placed another texture over these bytes: the ones there end.
        // (Textures start below `end`; one starting more than 1 GiB below cannot reach `address`.)
        let lowest = address.saturating_sub(1 << 30);
        let over: Vec<u64> = self.placed.starts.range(lowest..end).filter_map(|(_, &id)| self.placed.by_id.get(&id).filter(|t| t.1 > address).map(|_| id)).collect();
        for id in over {
            self.end_placed(id);
        }
        self.placed.next += 1;
        let id = PLACED_ID | self.placed.next;
        self.resource_inner(id, desc, Some(address));
        self.images.get(id)?;
        self.placed.textures.insert(key, id);
        self.placed.by_id.insert(id, (address, end, key, Vec::new()));
        self.placed.starts.insert(address, id);
        self.placed.stats.textures_made += 1;
        if xuma_debug::on(xuma_debug::Cat::Placed) {
            xuma_debug::record(xuma_debug::Cat::Placed, "texture made", id, address, end - address);
        }
        Some(id)
    }

    /// Ends placed texture `id`: its records leave the table now; their slots and the image go
    /// once the GPU completed the work submitted so far.
    fn end_placed(&mut self, id: u64) {
        let Some((address, _, key, records)) = self.placed.by_id.remove(&id) else { return };
        for r in records {
            if let Some(e) = self.placed.entries.remove(&r) {
                self.placed.taken.remove(&e);
                self.heap.set_placed(e, 0, 0, 0);
            }
            self.views.release_placed([VIEW_TAG, r.0, r.1], self.serial);
        }
        self.placed.textures.remove(&key);
        if self.placed.starts.get(&address) == Some(&id) {
            self.placed.starts.remove(&address);
        }
        self.gone(id);
        self.placed.stats.textures_ended += 1;
        if xuma_debug::on(xuma_debug::Cat::Placed) {
            xuma_debug::record(xuma_debug::Cat::Placed, "texture ended", id, address, self.serial);
        }
    }
}

/// A resource description without the words the title leaves unset (its stack's garbage): two
/// records of one texture differ there (xuma-gpu-vk `resource::without_filler`).
fn without_filler(r: &[u32; 14]) -> [u32; 14] {
    let mut k = *r;
    // Words 1 (alignment, high half) and 13 (after the flags) carry no texture fact.
    k[1] = 0;
    k[13] = 0;
    k
}
