//! Placed textures (views of title memory without a resource object): which ones are stale when a
//! new one is made, the levels each is filled from, and the GPU-written texture a view placed over
//! it shows. Mirrors boxon-gpu-vk's `descriptor::host::Spans` and `resource::placed_bytes_from`.

use crate::{fmt, ResourceDesc, VulkanBackend, GPU_FILLED, GPU_UNFILLED};
use frame::backend::Backend;
use ash::vk;

/// The first bytes of a placed texture that are its own (boxon-gpu-vk `HEAD`).
const HEAD: u64 = 4096;

/// Whether one of two placed spans starts inside the other's head: its first [`HEAD`] bytes, or all
/// of it where it is shorter than that. The title packs its smallest textures back to back (colour
/// tables of 256 bytes, sixteen to a 4 KiB block): they start well within [`HEAD`] of one another
/// and share no byte, so none of them makes another stale. Port of boxon-gpu-vk `heads_meet`
/// (71add4c99, CristianCiubancan; descriptor/host.rs `Spans::note` under `Rule::Start`).
fn heads_meet(a: u64, a_end: u64, b: u64, b_end: u64) -> bool {
    let (low, low_end, high) = if a <= b { (a, a_end, b) } else { (b, b_end, a) };
    high < low.saturating_add(HEAD.min(low_end.saturating_sub(low)))
}

impl VulkanBackend {
    /// The texture the GPU writes at `address` that a view placed there with description `rd`
    /// shows: same size, levels and layers, texels of the same width (boxon-gpu-vk `alias_of`).
    pub(crate) fn alias_at(&self, address: u64, rd: &ResourceDesc) -> Option<u64> {
        if rd.flags & 7 != 0 {
            return None;
        }
        let &id = self.targets_at.get(&address)?;
        let t = self.images.get(&id)?;
        let bpp = fmt::dxgi(rd.format, false)?.1;
        let same = t.desc.width == rd.width && t.desc.height == rd.height && t.desc.depth_or_array == rd.depth_or_array && t.desc.mip_levels() == rd.mip_levels() && t.desc.dimension == rd.dimension && t.bpp == bpp && !t.depth;
        same.then_some(id)
    }

    /// The provider's key of texture `id`: its placed key, else its object.
    pub(crate) fn tex_key_of(&self, id: u64) -> frame::texture::TexKey {
        match self.placed_keys.get(&id) {
            Some(&(address, desc)) => frame::texture::TexKey::Placed { address, desc },
            None => frame::texture::TexKey::Object(id),
        }
    }

    /// A placed texture `id` was made at `address`: the placed textures it cannot be there with are
    /// stale, their slots null and their images retired. As boxon-gpu-vk's `Spans::note` under its
    /// default `Rule::Start` (descriptor/host.rs:663, 600-630): only those that start within the 4 KiB
    /// block of the smallest levels (`HEAD`) around `address`, at the same address only with another
    /// length. A texture whose larger levels the title never loaded has the next texture where they
    /// would be; overlap at full size says nothing. The overlap rule (vkback before 2026-11-27, the
    /// D3D12 path's before its run 188) made neighbours retire each other at every view write: t5 had
    /// 131,415 supersedes and ~8,000 refills per 5 s in a still room.
    ///
    /// The superseded texture's slots (`heap`: the start of the heap being written) are nulled and
    /// handed to Live (`superseded`), which takes their words out of its cache and remembers them:
    /// as boxon-gpu-vk's `unmake` (descriptor/host.rs:2456-2472: `quick_is(index, 0)`,
    /// `made.set(index, 0)`), after which the next `mirror` of the same record makes the slot
    /// again. With its guard: there, a record read at the heap sync (not by a draw) only waits for
    /// its texture's first use (`waiting_texture`, host.rs:3196-3204), a draw's table read makes it
    /// at once (`for_draw`). So Live writes such a slot again when a list reads the same words,
    /// not when they come with an Execute's index slots (`Live::stale_words`): made at the index
    /// slots, the stale record of a slot ring would supersede the texture that replaced it at
    /// every sync of its page (the ping-pong of t5 above). Until 2026-11-28 the words stayed
    /// cached and the slot null for as long as the title wrote the same words (audit A2: a
    /// texture streamed out and in again at its old place with its old description).
    pub(crate) fn supersede_placed(&mut self, id: u64, address: u64, desc: [u32; 14], heap: u64) {
        // Address 0 is no memory: textures "placed" there replace nothing (boxon-gpu-vk keeps one
        // resource per description at 0, `resource::texture_at`). By the start rule they all went
        // stale at each other's creation, targets included (t5: 31,175 images made at 0).
        if address == 0 {
            self.placed_keys.insert(id, (address, desc));
            return;
        }
        let t0 = crate::tick::Tick::now();
        let len = self.tex.as_mut().and_then(|p| p(&frame::texture::TexKey::Placed { address, desc })).and_then(|(i, _)| i.tiled_bytes);
        self.pf("be:    supersede: provider lookup (tiled bytes)", t0);
        let Some(len) = len else { return };
        let end = address + len.max(1);
        let gone: Vec<u64> = self
            .placed_at
            .range((address.saturating_sub(HEAD - 1), 0)..(address.saturating_add(HEAD), 0))
            .filter(|&(&(at, other), &e)| other != id && !(at == address && e == end) && heads_meet(at, e, address, end))
            .map(|(&(_, other), _)| other)
            .collect();
        for old in gone {
            // C9.3 (audit A1): the GPU wrote this copy since it last matched its memory: dropping it
            // loses bytes no other holder has.
            if self.texw.gpu_ahead.contains(&old) {
                self.c9.ahead_replaced += 1;
                self.fail("C9: a copy ahead of its title memory superseded by a view placed at its memory (its GPU-written bytes are lost)", || format!("{old:#x} by {id:#x} at {address:#x}"));
            }
            let t1 = crate::tick::Tick::now();
            let slots: Vec<u32> = self.img_slots.remove(&old).unwrap_or_default().into_iter().filter(|&s| self.slot_img.get(s as usize) == Some(&old)).collect();
            self.count_remade(crate::remade::Why::Supersede, slots.len());
            crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::SupersedeNulled, slots.len() as u64);
            for s in slots {
                self.slot_set(s, None);
                self.write_null_slot(s);
                self.mt_why(s, umem::mattrack::Slot::Dropped as u8);
                self.superseded.push(heap + u64::from(s) * 32);
            }
            self.pf("be:    supersede: slots nulled", t1);
            if let Some(key) = self.placed_keys.remove(&old) {
                self.placed_ids.remove(&key);
                self.placed_at.remove(&(key.0, old));
            }
            let t2 = crate::tick::Tick::now();
            self.destroy_object(old);
            self.pf("be:    supersede: destroy_object", t2);
            self.placed_gone += 1;
        }
        self.placed_at.insert((address, id), end);
        self.placed_keys.insert(id, (address, desc));
    }

    /// Slot `index`'s descriptor shows `image` now (None: no image).
    pub(crate) fn show_image(&mut self, index: u32, image: Option<vk::Image>) {
        use vk::Handle;
        let i = index as usize;
        if self.shown.0.len() <= i {
            if image.is_none() {
                return;
            }
            self.shown.0.resize(i + 1, 0);
        }
        let old = std::mem::replace(&mut self.shown.0[i], image.map_or(0, |m| m.as_raw()));
        if old != 0 {
            if let Some(n) = self.shown.1.get_mut(&old) {
                *n -= 1;
                if *n == 0 {
                    self.shown.1.remove(&old);
                    self.reserve.shown.del(old);
                    // The last slot of an image kept for its slots (`retire_image`) shows something else.
                    if let Some((views, img)) = self.kept_shown.remove(&old) {
                        self.forget_in_place(img.image);
                        self.retired.push((self.hold_serial(), views, Some(img)));
                    }
                }
            }
        }
        if let Some(m) = image {
            self.image_slots.insert(index);
            if !self.shown.1.contains_key(&m.as_raw()) {
                self.reserve.shown.add(m.as_raw());
            }
            *self.shown.1.entry(m.as_raw()).or_insert(0) += 1;
        }
    }

    /// Image `img` and its `views` go once the GPU is past them, but not while a slot's descriptor
    /// still shows it (`why` counts those): it is kept until the last such slot is written again
    /// (`show_image`). As boxon-gpu-vk, where a host slot holds a reference to the resource it views
    /// (descriptor/host.rs:2836 `keep`, released by the next write or `unmake`), so a destroyed or
    /// superseded resource lives on behind the slots that still show it. Freed at once, those slots
    /// read freed arena memory that may hold another texture by then (t10/t11: 19-47 images, 66-126
    /// slots, outside `img_slots`). Callers null the slots they know of first, as `unmake` does.
    pub(crate) fn retire_image(&mut self, img: crate::Img, views: Vec<vk::ImageView>, why: &'static str) {
        let serial = self.hold_serial();
        self.retire_image_at(img, views, why, serial);
    }

    /// `retire_image` after `serial`: the open command buffer's submission (`hold_serial`) for an
    /// image the work being recorded may use; the next serial for one it cannot (budget eviction:
    /// copies no work of this frame names, freed by the reclaimer's wait for that serial).
    pub(crate) fn retire_image_at(&mut self, img: crate::Img, views: Vec<vk::ImageView>, why: &'static str, serial: u64) {
        use vk::Handle;
        let raw = img.image.as_raw();
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::Retired, 1);
        if let Some(&n) = self.shown.1.get(&raw) {
            crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::RetiredShown, 1);
            self.note(why, || format!("{n} slots; kept until they are written again"));
            self.kept_shown.insert(raw, (views, img));
            return;
        }
        self.forget_in_place(img.image);
        self.retired.push((serial, views, Some(img)));
    }

    /// A view of placed texture `id` starts at level `first`: the levels it is filled and watched
    /// from (`held_from`, `TextureInfo::hold_from`) go down to it if they started higher, and an
    /// image made already is filled again with them. `filled`: a texture filled from title memory
    /// (not one the GPU writes). As boxon-gpu-vk: a host copy with more levels replaces the one a
    /// view starting lower cannot use (resource.rs `REPLACED`, texture.rs:1877 `read_from`).
    /// `heap`, `index`: the start of the heap being written and the slot.
    pub(crate) fn hold_lower(&mut self, id: u64, first: u32, filled: bool, heap: u64, index: u32) {
        if !filled || (first == 0 && self.held_from.is_empty()) {
            return;
        }
        let exists = self.images.contains_key(&id);
        match self.held_from.get(&id).copied() {
            None if !exists && !self.lazy.contains_key(&id) => {
                if first > 0 {
                    self.held_from.insert(id, first);
                }
            }
            Some(h) if first < h => {
                if first == 0 {
                    self.held_from.remove(&id);
                } else {
                    self.held_from.insert(id, first);
                }
                let (Some(img), Some(&(k, state))) = (self.images.get(&id).copied(), self.tex_keys.get(&id)) else { return };
                if state != GPU_FILLED && state != GPU_UNFILLED {
                    return;
                }
                let want = self.tex.as_mut().and_then(|p| p(&k)).map_or(0, |(info, _)| info.base_level(first));
                if want < img.base {
                    // The image lacks levels this view reads: it goes, and the caller makes one with
                    // them (boxon-gpu-vk replaces a host copy by one with more levels, resource.rs
                    // `REPLACED`). Its other slots read null until written again from title memory
                    // at the next Execute (`retry_slots`), by the heap being written now: slots of
                    // one texture in another heap stay null until the title writes them with other
                    // words (their words stay cached: which heap a slot index of the shared index
                    // space belongs to is not kept, audit A6; one shader-visible view heap at a
                    // time is the unproven assumption there).
                    let slots: Vec<u32> = self.img_slots.remove(&id).unwrap_or_default().into_iter().filter(|&s| s != index && self.slot_img.get(s as usize) == Some(&id)).collect();
                    self.count_remade(crate::remade::Why::Level, slots.len());
                    crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::LevelNulled, slots.len() as u64);
                    for s in slots {
                        self.slot_set(s, None);
                        self.write_null_slot(s);
                        self.mt_why(s, umem::mattrack::Slot::Dropped as u8);
                        let at = heap + u64::from(s) * 32;
                        self.uncache.push(at);
                        self.retry_slots.push(at);
                    }
                    if self.texw.gpu_ahead.contains(&id) {
                        // C9.3 (audit A1): made again from title memory it would lose the GPU's bytes:
                        // kept as it is, said aloud.
                        self.c9.ahead_replaced += 1;
                        self.fail("C9: a copy ahead of its title memory would be made again from title memory for more levels (kept)", || format!("{id:#x} from level {first}"));
                        return;
                    }
                    self.images.remove(&id);
                    let views = self.take_views(img.image);
                    self.retire_image(img, views, "image replaced by one with more levels while descriptors show it");
                    self.texw.remove(id);
                    self.texw.publish();
                    self.tex_keys.remove(&id);
                    self.fill_info.remove(&id);
                    self.base_replaced += 1;
                    return;
                }
                if state == GPU_UNFILLED {
                    // Already deferred as GPU_UNFILLED and image covers `first`; `held_from` now
                    // holds `first` so the pending fill in `refresh_dirty` will start there.
                    return;
                }
                if self.texw.gpu_ahead.contains(&id) {
                    // C9.3 (audit A1): refilled from title memory it would lose the GPU's bytes: kept.
                    self.c9.ahead_refilled += 1;
                    self.fail("C9: a copy ahead of its title memory would be filled again from title memory for more levels (kept)", || format!("{id:#x} from level {first}"));
                    return;
                }
                self.texw.remove(id);
                self.tex_keys.remove(&id);
                self.fill_info.remove(&id);
                if let Err(e) = self.upload(id, &img, Some(k)) {
                    self.note("texture fill of more levels failed", || e);
                }
                if !self.tex_filled(id) {
                    // Not all of the levels are readable: back to what it held, which stays right.
                    // (A refusal for now left it watched for a retry of the lower levels; the fill
                    // below, of the levels it held, takes the watch over again. The lower levels are
                    // then filled only when a view that starts lower is written anew: open.)
                    self.note("texture fill of more levels refused (kept the levels it holds)", || format!("{id:#x} from {first} (held from {h})"));
                    self.held_from.insert(id, h);
                    self.texw.remove(id);
                    self.tex_keys.remove(&id);
                    if let Err(e) = self.upload(id, &img, Some(k)) {
                        self.note("texture fill of the levels it held failed", || e);
                    }
                }
                self.held_refills += 1;
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::heads_meet;

    /// The shapes of boxon-gpu-vk's `small_neighbours_stay` (71add4c99): 256-byte colour tables back
    /// to back do not meet; one starting inside another's bytes does; a large texture's head is its
    /// first 4 KiB.
    #[test]
    fn small_neighbours_stay() {
        let at = 0xc_042b_e000u64;
        let table = |from: u64| (at + from, at + from + 0x100);
        let (a, b, c) = (table(0), table(0x100), table(0xa00));
        assert!(!heads_meet(a.0, a.1, b.0, b.1));
        assert!(!heads_meet(b.0, b.1, a.0, a.1));
        assert!(!heads_meet(a.0, a.1, c.0, c.1));
        // Inside another's bytes: that one meets, and so does the neighbour it reaches into
        // (the fork's test: both 76_523 and 97_420 go stale); the one further on does not.
        assert!(heads_meet(a.0, a.1, a.0 + 0x80, a.0 + 0x180));
        assert!(heads_meet(b.0, b.1, a.0 + 0x80, a.0 + 0x180));
        assert!(!heads_meet(c.0, c.1, a.0 + 0x80, a.0 + 0x180));
        // At the same start with another length.
        assert!(heads_meet(c.0, c.1, c.0, c.0 + 0x400));
        // A larger texture's head is its first 4 KiB.
        let big = 0xb_86bf_8000u64;
        assert!(heads_meet(big, big + 0x2c000, big + 0x800, big + 0x800 + 0x2c000));
        assert!(!heads_meet(big, big + 0x2c000, big + 0x2800, big + 0x2800 + 0x2c000));
    }
}
