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
//! Ends (docs/xuma/streaming.md section 4): **a placement ends nothing**: two descriptions over the
//! same bytes are two copies of those bytes, both kept correct by the derived registry (a write or
//! an identity change of the pages refills each). A texture ends only under pressure: when the
//! inline arena is three quarters full, the textures none of whose records the title named for
//! [`IDLE_PRESENTS`] Presents end, oldest first, down to [`LOW_WATER`]; a record named again is
//! made again. Its records leave the table at once; their slots and the image go once the GPU
//! completed the work submitted so far. Still to do: the content rule of section 4 (a write over
//! bytes another description is placed on ends the copy that is behind).

use frame::views::{ResolvedRef, VIEW_TAG};
use vkshader::emit::{placed_hash, PLACED_PROBES, PLACED_TABLE_ENTRIES};

use super::Renderer;
use crate::entries::EntryWriter;

/// The tag of the inline arena's keys of placed views (never a record's: records carry `VIEW_TAG`).
const PLACED_VIEW_TAG: u32 = u32::from_le_bytes(*b"xPLV");

/// The texture ids of placed textures (above every title object id).
const PLACED_ID: u64 = 1 << 63;

/// Placed textures and their views.
#[derive(Default)]
pub(super) struct Placed {
    /// Texture key (address, resource description) -> texture id.
    textures: std::collections::HashMap<(u64, [u32; 14]), u64>,
    /// Texture id -> (address, end, key, its records, the Present count when a record of it was
    /// last named).
    by_id: std::collections::HashMap<u64, (u64, u64, (u64, [u32; 14]), Vec<(u32, u32)>, u64, Vec<(u64, [u32; 10], bool)>)>,
    /// A view of a placed texture: (texture, view description, unordered) -> its key in the
    /// inline arena. Records naming the same view share its slot.
    views: std::collections::HashMap<(u64, [u32; 10], bool), [u32; 3]>,
    next_view: u64,
    /// Record (w0, w1) -> its texture id.
    record_texture: std::collections::HashMap<(u32, u32), u64>,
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
    /// Ends under pressure (idle textures), and the pressure checks that found none to end.
    pub evicted: u64,
    pub pressure_none_idle: u64,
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
            if let Some(id) = self.placed.record_texture.get(&(w0, w1)).copied() {
                if let Some(t) = self.placed.by_id.get_mut(&id) {
                    t.4 = self.presents;
                }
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
            return;
        };
        if self.placed.views.insert(vkey, arena_key).is_none() {
            self.placed.stats.views_made += 1;
            if let Some(t) = self.placed.by_id.get_mut(&id) {
                t.5.push(vkey);
            }
        }
        // Its entry in the placed table.
        let first = placed_hash(w0, w1);
        let Some(e) = (0..PLACED_PROBES).map(|p| (first + p) & (PLACED_TABLE_ENTRIES - 1)).find(|e| !self.placed.taken.contains_key(e)) else {
            self.placed.stats.table_full += 1;
            umem::loud::fail("xuma-render: the placed view table has no free entry within its probes", || format!("record {w0:#x} {w1:#x}"));
            return;
        };
        self.heap.set_placed(e, w0, w1, slot);
        self.placed.entries.insert((w0, w1), e);
        self.placed.taken.insert(e, (w0, w1));
        if let Some(t) = self.placed.by_id.get_mut(&id) {
            t.3.push((w0, w1));
            t.4 = self.presents;
        }
        self.placed.record_texture.insert((w0, w1), id);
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
        self.placed.next += 1;
        let id = PLACED_ID | self.placed.next;
        self.resource_inner(id, desc, Some(address));
        self.images.get(id)?;
        self.placed.textures.insert(key, id);
        self.placed.by_id.insert(id, (address, end, key, Vec::new(), self.presents, Vec::new()));
        self.placed.stats.textures_made += 1;
        if xuma_debug::on(xuma_debug::Cat::Placed) {
            xuma_debug::record(xuma_debug::Cat::Placed, "texture made", id, address, end - address);
        }
        Some(id)
    }

    /// Ends placed texture `id`: its records leave the table now; their slots and the image go
    /// once the GPU completed the work submitted so far.
    fn end_placed(&mut self, id: u64) {
        let Some((address, _, key, records, _, views)) = self.placed.by_id.remove(&id) else { return };
        for r in records {
            self.placed.record_texture.remove(&r);
            if let Some(e) = self.placed.entries.remove(&r) {
                self.placed.taken.remove(&e);
                self.heap.set_placed(e, 0, 0, 0);
            }
        }
        for v in views {
            if let Some(k) = self.placed.views.remove(&v) {
                self.views.release_placed(k, self.serial);
            }
        }
        self.placed.textures.remove(&key);
        self.gone(id);
        self.placed.stats.textures_ended += 1;
        if xuma_debug::on(xuma_debug::Cat::Placed) {
            xuma_debug::record(xuma_debug::Cat::Placed, "texture ended", id, address, self.serial);
        }
    }
}

/// Presents without a record named before a placed texture may end under pressure.
const IDLE_PRESENTS: u64 = 600;
/// The inline arena's use above which idle placed textures end, and the use they end down to.
const HIGH_WATER: usize = (vkshader::emit::INLINE_VIEWS as usize) * 3 / 4;
const LOW_WATER: usize = (vkshader::emit::INLINE_VIEWS as usize) * 3 / 5;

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

/// A resource description without the words the title leaves unset (its stack's garbage): two
/// records of one texture differ there (xuma-gpu-vk `resource::without_filler`).
fn without_filler(r: &[u32; 14]) -> [u32; 14] {
    let mut k = *r;
    // Words 1 (alignment, high half) and 13 (after the flags) carry no texture fact.
    k[1] = 0;
    k[13] = 0;
    k
}
