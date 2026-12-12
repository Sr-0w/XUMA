//! When a GPU-written texture is written back into its title memory (the mechanism:
//! writeback.rs; docs/xuma/render-review.md W1).
//!
//! Not every frame and not every texture: only a texture something is **known** to read through
//! its title memory, and only after work that may have written it.
//!
//! * **Readers (facts).** A placed view of another shape at the address of a written texture
//!   (alias.rs `Over::Mismatch`): its texture is a copy made from that title memory, so the
//!   memory must hold what the GPU wrote. The written texture is a *read* texture from then
//!   until it goes.
//! * **Writes (facts).** The title's own calls in a list say what the list may write: a barrier
//!   that takes a texture out of or into a writable state, an unordered-access barrier, a
//!   barrier group naming it, a copy or resolve into it, a target record. Only lists of
//!   submissions made while a read texture exists are looked at.
//! * **Then.** After a submission whose lists may have written a read texture, the texture is
//!   written back in a submission of its own right behind it, and the write is told to the
//!   derived registry at the renderer's position: the copies made from those bytes are filled
//!   again before later work (C8.7), by the registry's own rule.
//!
//! CPU accesses: a store or a write of ours is synchronised before it lands (`SYNC`, C8.8-C8.9,
//! `sync_cpu_access`); a read is too, through the PE side's read guards (M18): while a copy is
//! ahead, every view of its pages has no CPU access, and the first read asks for the write-back
//! (`back_read_guard` arms them at each GPU write).

use std::collections::HashSet;

use frame::d3d::{GroupBarrier, ResBarrier, TexLocKind};
use frame::decode::{self, Call};
use vicrec::Entry;

use super::Renderer;

/// `D3D12_RESOURCE_STATES` a texture is written in: render target, unordered access, depth
/// write, copy destination, resolve destination.
const WRITABLE: u32 = 0x4 | 0x8 | 0x10 | 0x400 | 0x1000;

#[derive(Default)]
pub(super) struct Back {
    mech: Option<crate::writeback::Writebacks>,
    /// Written textures read through their title memory.
    readers: HashSet<u64>,
    /// Of those: the ones work submitted since their last write-back may have written.
    ahead: HashSet<u64>,
    /// Every texture the GPU writes that is registered as a copy of its title memory, whose image
    /// holds GPU writes title memory does not (C8.7: the image is the authority for its bytes).
    /// Set when a list built for a submission writes it, cleared by its write-back.
    pub(super) gpu_ahead: HashSet<u64>,
    /// Their page marks (C8.8, umem pagesync): a CPU write into a marked page asks the renderer
    /// first (`SYNC`). Texture -> mark owner.
    marks: std::collections::HashMap<u64, u64>,
    /// Copies whose title memory a CPU write may be landing in (after a `SYNC`, until the store
    /// is reported by page, or until the writer of a token published its bytes): title memory is
    /// kept their authority (written back behind each submission that writes them).
    pub(super) open: HashSet<u64>,
    /// Of the textures to write back: those a CPU write needs only some bytes of (byte ranges from
    /// the texture's start, `sync_cpu_access`). A texture written back for any other reason is
    /// written back whole (its entry goes).
    partial: std::collections::HashMap<u64, Vec<(u64, u64)>>,
    /// Copies whose pages are armed for reads since the last release (`back_read_guard`).
    read_armed: HashSet<u64>,
    releases_seen: u64,
    writes: std::collections::HashMap<u64, Vec<u64>>,
    pub(super) stats: BackStats,
    scratch: Vec<u64>,
}

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct BackStats {
    /// Written textures read through title memory (now), write-back submissions, textures in them.
    pub readers: u64,
    pub submissions: u64,
    pub textures: u64,
    /// Rule 32: a read texture that could not be written back (depth, no image, refused shape).
    pub not_written_back: u64,
    /// GPU-written textures registered by their title memory: writes of our own GPU work over one
    /// that is ahead (left, C8.7), title writes that refilled one, and title writes over one that is
    /// ahead that cannot be merged (rule 32: a CPU store by page, an exact write of part of it).
    pub gpu_kept: u64,
    pub gpu_refilled: u64,
    pub gpu_conflicts: u64,
    /// `SYNC` requests answered, those that wrote copies back, the copies, and publications of a
    /// token nobody asked for (rule 32).
    pub syncs: u64,
    pub syncs_written_back: u64,
    pub syncs_copies: u64,
    pub syncs_unknown_token: u64,
    /// `SYNC` requests of a CPU read on a page armed for reads (M18).
    pub syncs_reads: u64,
    /// GPU-written textures no longer ahead because another image over the same card allocation
    /// (pooled targets over the same pages, M20) was written: its bytes are theirs now.
    pub superseded_by_sharer: u64,
}

/// The textures a list call may write, by what the call itself says (appended to `out`).
pub(super) fn written_by(call: &Call<'_>, out: &mut Vec<u64>) {
    match call {
        Call::Barrier(list) => {
            for b in list {
                match *b {
                    ResBarrier::Transition { resource, before, after, .. } if (before | after) & WRITABLE != 0 => out.push(resource),
                    ResBarrier::Uav { resource } => out.push(resource),
                    _ => {}
                }
            }
        }
        Call::BarrierGroupsFull { groups } => {
            for g in groups {
                for b in &g.barriers {
                    if let GroupBarrier::Texture { resource, .. } = *b {
                        out.push(resource);
                    }
                }
            }
        }
        Call::CopyTextureRegion { dst: Some(d), .. } if matches!(d.what, TexLocKind::Subresource(_)) => out.push(d.resource),
        Call::CopyResource { dst, .. } | Call::Resolve { dst, .. } => out.push(*dst),
        _ => {}
    }
}

impl Renderer {
    /// A placed view of another shape reads written texture `id` through its title memory: it is
    /// a read texture from now on, and is written back at once (what was drawn into it so far is
    /// not known to be in title memory).
    pub(super) fn back_reader(&mut self, id: u64) {
        if self.back.readers.insert(id) {
            self.back.stats.readers = self.back.readers.len() as u64;
            self.back.ahead.insert(id);
            self.back.partial.remove(&id);
            self.write_back_ahead();
        }
    }

    pub(super) fn back_gone(&mut self, id: u64) {
        self.back.partial.remove(&id);
        self.back.gpu_ahead.remove(&id);
        self.back.open.remove(&id);
        if let Some(owner) = self.back.marks.remove(&id) {
            umem::pagesync::written_end(owner);
        }
        if self.back.readers.remove(&id) {
            self.back.ahead.remove(&id);
            self.back.stats.readers = self.back.readers.len() as u64;
        }
    }

    /// Before a list is built: the read textures it may write (nothing is looked at while no
    /// texture is read through title memory).
    pub(super) fn back_note_list(&mut self, list_id: u64, list: &crate::stream::ListRec) {
        if self.back.readers.is_empty() {
            return;
        }
        let mut ids = std::mem::take(&mut self.back.scratch);
        ids.clear();
        for c in &list.calls {
            let e = c.entry;
            if e == Entry::Barrier as u16 || e == Entry::BarrierGroupsFull as u16 || e == Entry::CopyTextureRegion as u16 || e == Entry::CopyResource as u16 || e == Entry::Resolve as u16 {
                if let Ok(rec) = decode::decode_call(e, list_id, list.args(c)) {
                    written_by(&rec.call, &mut ids);
                }
            }
        }
        ids.extend(list.targets.iter().map(|(_, r)| r.resource));
        for id in ids.drain(..) {
            if self.back.readers.contains(&id) {
                self.back.ahead.insert(id);
                self.back.partial.remove(&id);
            }
        }
        self.back.scratch = ids;
    }

    /// After a submission: the read textures it may have written are written back, in a
    /// submission of its own behind everything submitted so far.
    pub(super) fn write_back_ahead(&mut self) {
        if self.back.ahead.is_empty() {
            return;
        }
        let ids: Vec<u64> = self.back.ahead.drain().collect();
        if self.back.mech.is_none() {
            match crate::writeback::Writebacks::new(&self.g) {
                Ok(m) => self.back.mech = Some(m),
                Err(_) => {
                    self.back.stats.not_written_back += ids.len() as u64;
                    return;
                }
            }
        }
        let value = self.serial + 1;
        self.g.mem.reader_reserve(value);
        // SAFETY: a timeline query on a live semaphore.
        let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        let mut tape = self.tapes.take();
        let mut wrote: Vec<(u64, u64)> = Vec::new();
        let mut back_ids: Vec<(u64, bool, Vec<(u64, u64)>)> = Vec::new();
        let mech = self.back.mech.as_mut().expect("made above");
        mech.completed(&self.g, done);
        for id in ids {
            let ok = match self.images.get(id) {
                Some(img) if !img.depth && img.base == 0 => match img.info.address.filter(|&a| a != 0) {
                    Some(address) => {
                        let part = self.back.partial.remove(&id);
                        let ok = mech.record_part(&self.g, &mut tape, img.image, &img.info, address, value, part.as_deref());
                        if ok {
                            // What title memory now holds of the image: the part, or all of it.
                            let ranges: Vec<(u64, u64)> = match &part {
                                Some(p) => p.iter().map(|&(o, n)| (address + o, n)).collect(),
                                None => vec![(address, img.info.tiled_bytes.unwrap_or(0).max(1))],
                            };
                            wrote.extend(ranges.iter().copied());
                            back_ids.push((id, part.is_none(), ranges));
                        }
                        ok
                    }
                    None => false,
                },
                _ => false,
            };
            if ok {
                self.back.stats.textures += 1;
            } else {
                self.back.stats.not_written_back += 1;
            }
        }
        if wrote.is_empty() {
            self.tapes.give(tape);
            return;
        }
        let n = wrote.len();
        self.submit(tape, Vec::new(), value, format!("write-back of {n} GPU-written textures into title memory"));
        if self.serial == value {
            self.back.stats.submissions += 1;
            // The renderer's own write into title memory, at its position: the copies made from
            // those bytes are filled again before later work (C8.7).
            // (The written texture itself is not told: it holds those bytes.)
            for (id, whole, ranges) in &back_ids {
                for &(a, n) in ranges {
                    umem::derived::wrote_at(a, n, self.position, self.derived_of.get(id).map(|x| x.0), umem::derived::Writer::Gpu);
                }
                // Written back whole: title memory holds what the image does (C8.7). A part leaves
                // the image newer elsewhere.
                if *whole {
                    self.back.gpu_ahead.remove(id);
                }
            }
            self.counts.gpu_writes += n as u64;
        }
    }
}

impl Renderer {
    /// A synchronisation request before a CPU write (`vicrec::event::SYNC`, C8 steps 4 and 5; the
    /// old renderer's `sync_cpu_access`, docs/xuma/cpu-access-sync.md): the GPU-written copies
    /// made from the pages it names, through any address of them at this position, are kept with
    /// title memory as their authority until the write is reported, and those ahead of it are
    /// written back now. Returns the timeline value the writing thread waits for (0: nothing to
    /// wait for), for the answer.
    pub(super) fn sync_cpu_access(&mut self, payload: &[u8]) -> u64 {
        use xuma_liveproto::cpusync::{parse, what};
        let Some(r) = parse(payload) else { return 0 };
        self.back.stats.syncs += 1;
        // The objects as they are at this position of the stream.
        self.reach();
        let mut ids: Vec<u64> = Vec::new();
        for d in umem::derived::over_pages_at_position(&r.pages) {
            if let Some(&id) = self.derived.get(&d) {
                if !ids.contains(&id) && self.images.get(id).is_some_and(|i| i.info.desc.flags & 7 != 0) {
                    ids.push(id);
                }
            }
        }
        if r.what == what::WRITE {
            self.back.writes.entry(r.token).or_default().extend(&ids);
        } else if r.what == what::READ {
            // A read opens nothing: the copies are written back, the CPU reads them (M18).
            self.back.stats.syncs_reads += 1;
        } else {
            self.back.open.extend(&ids);
        }
        ids.retain(|id| self.back.gpu_ahead.contains(id));
        if ids.is_empty() {
            return 0;
        }
        self.back.stats.syncs_copies += ids.len() as u64;
        // Only the bytes the write lands on: the pages' views met with each texture's memory
        // (a texture already due whole stays whole).
        let views = umem::pagesync::views_of_pages(&r.pages);
        for &id in &ids {
            if self.back.ahead.contains(&id) && !self.back.partial.contains_key(&id) {
                continue;
            }
            let Some(&(_, (a, n))) = self.derived_of.get(&id) else { continue };
            let part = part_of(&views, a, n);
            if part.is_empty() {
                self.back.partial.remove(&id);
            } else {
                self.back.partial.entry(id).or_default().extend(part);
            }
        }
        self.back.ahead.extend(ids);
        let before = self.serial;
        self.write_back_ahead();
        if self.serial > before {
            self.back.stats.syncs_written_back += 1;
            self.serial
        } else {
            0
        }
    }

    /// The writer of `token` published its bytes (C8 step 5): the copies it opened are closed on
    /// its account (the fill its report owes them is the registry's, at its position).
    pub(super) fn cpu_write_published(&mut self, token: u64) {
        if self.back.writes.remove(&token).is_none() {
            self.back.stats.syncs_unknown_token += 1;
            umem::loud::fail("cpu sync: the publication of a write the renderer was never asked to synchronise", || format!("token {token}"));
        }
    }

    /// Whether title memory is kept the authority of copy `id` for a CPU write under way.
    pub(super) fn cpu_open(&self, id: u64) -> bool {
        self.back.open.contains(&id) || self.back.writes.values().any(|v| v.contains(&id))
    }

    /// GPU-written copy `id` (made from `range`) holds GPU writes from now on: its pages carry
    /// its mark (a CPU write there asks first), and while a CPU write may be landing in its
    /// memory it is written back behind the submission.
    pub(super) fn back_ahead(&mut self, id: u64, range: (u64, u64)) {
        if !self.back.marks.contains_key(&id) {
            let owner = umem::pagesync::new_owner();
            umem::derived::sync_written(owner, &[range]);
            self.back.marks.insert(id, owner);
        }
        if self.cpu_open(id) {
            self.back.ahead.insert(id);
            self.back.partial.remove(&id);
        }
    }

    /// GPU-written copy `id` is ahead of its title memory from this submission on: every view of
    /// its pages gets no CPU access until a read or a write is synchronised (M18; the PE side's
    /// read guards). Armed once per copy until a read or a remap gave pages back
    /// (`umem::pagesync::releases`); nothing per draw.
    pub(super) fn back_read_guard(&mut self, id: u64) {
        let r = umem::pagesync::releases();
        if r != self.back.releases_seen {
            self.back.read_armed.clear();
            self.back.releases_seen = r;
        }
        if !self.back.read_armed.insert(id) {
            return;
        }
        if let Some(&owner) = self.back.marks.get(&id) {
            umem::pagesync::read_guard(owner);
        }
    }

    /// Copy `id` is registered again over what its address shows now: its mark leaves the old
    /// pages (set again over the new ones at its next GPU write).
    pub(super) fn back_remapped(&mut self, id: u64) {
        if let Some(owner) = self.back.marks.remove(&id) {
            umem::pagesync::written_end(owner);
        }
    }
}

/// The bytes of a texture over title memory `[a, a + n)` that the title addresses `views` (the
/// views of the pages a CPU write lands on) meet, as `(offset from a, length)`.
fn part_of(views: &[(u64, u64)], a: u64, n: u64) -> Vec<(u64, u64)> {
    views.iter().filter(|v| v.0 < a + n && a < v.0 + v.1).map(|v| (v.0.max(a) - a, (v.0 + v.1).min(a + n) - v.0.max(a))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synchronised CPU write writes back only the bytes of the texture its pages show: the
    /// views met with the texture, clipped, from its start; a view outside it gives nothing.
    #[test]
    fn a_cpu_write_writes_back_the_bytes_its_pages_show() {
        let a = 0x10_0000;
        let views = [(a - 0x8000, 0x10000), (a + 0x30000, 0x10000), (a + 0x10_0000, 0x10000)];
        assert_eq!(part_of(&views, a, 0x4_0000), vec![(0, 0x8000), (0x30000, 0x10000)]);
        assert!(part_of(&views[2..], a, 0x4_0000).is_empty());
    }

    #[test]
    fn a_lists_calls_say_what_it_may_write() {
        let mut out = Vec::new();
        // Out of the render target state, into unordered access, a UAV barrier: written.
        written_by(&Call::Barrier(vec![
            ResBarrier::Transition { resource: 1, subresource: 0, before: 0x4, after: 0x80, flags: 0 },
            ResBarrier::Transition { resource: 2, subresource: 0, before: 0x80, after: 0x8, flags: 0 },
            ResBarrier::Uav { resource: 3 },
            // Between two read states: not written.
            ResBarrier::Transition { resource: 4, subresource: 0, before: 0x80, after: 0x40, flags: 0 },
            ResBarrier::Aliasing { before: 5, after: 6 },
        ]), &mut out);
        assert_eq!(out, [1, 2, 3]);
        out.clear();
        written_by(&Call::CopyResource { dst: 7, src: 8 }, &mut out);
        written_by(&Call::Resolve { dst: 9, dst_sub: 0, src: 10, src_sub: 0, format: 28 }, &mut out);
        written_by(&Call::Draw { vertex_count: 3, instance_count: 1, start_vertex: 0, start_instance: 0 }, &mut out);
        assert_eq!(out, [7, 9]);
    }
}
