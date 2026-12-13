//! The renderer's copies of title memory and the derived registry (contract C8): made copies are
//! registered and guarded by the batch (umem `regbatch`; docs/xuma/streaming.md sections 2 and
//! 5), and the registry's invalidations are turned into refills at each Execute.

use super::Renderer;

impl Renderer {
    /// Image `id` is a copy of title `range`: registered and guarded at the next settle, with
    /// the other copies made since the last one (thousands at a scene load; per copy, the guard
    /// call and the registry's locks held the renderer past the title's frame watchdog). Over
    /// holes: a view names an address, and the title may map its pages later (a streamed
    /// texture): the copy is filled again when they appear.
    pub(super) fn register(&mut self, id: u64, range: (u64, u64)) {
        self.copies.add(id, umem::derived::Kind::TextureCopy, range, true, true);
    }

    /// Copy `id` is made from `range` from now on (a streamed texture that grew: M7): registered
    /// and guarded over it instead of what it covered, at the next settle; its span follows.
    pub(super) fn copy_widened(&mut self, id: u64, range: (u64, u64)) {
        if !self.copies.cancel(&id) {
            if let Some((d, old)) = self.derived_of.remove(&id) {
                umem::derived::unregister(d);
                self.derived.remove(&d);
                self.copies.release_guard(old);
            }
        }
        self.copies.add(id, umem::derived::Kind::TextureCopy, range, true, true);
        if self.span_of.get(&id) == Some(&range.0) {
            self.texture_spans.insert(range.0, (range.0 + range.1.max(1), id));
        }
    }

    /// The copies made since the last settle registered at the renderer's position and their
    /// ranges guarded (the title's stores there come back as `WRITTEN` events): one guard call,
    /// one round of the registry's locks. Before the fills of those copies are recorded: a store
    /// before the arm is in what the fill reads, one after it is reported.
    pub(super) fn settle_copies(&mut self) {
        if self.copies.is_empty() {
            return;
        }
        let t_reg = std::time::Instant::now();
        let on_guard = &mut self.on_guard;
        let made = self.copies.settle(self.position, |requests| {
            if let Some(f) = on_guard.as_mut() {
                f(requests);
            }
        });
        for (id, range, d) in made {
            self.derived.insert(d, id);
            self.derived_of.insert(id, (d, range));
        }
        self.counts.register_us += t_reg.elapsed().as_micros() as u64;
    }

    /// The registry at this position: the copies whose memory changed are filled again before the
    /// work that follows; one whose pages were mapped elsewhere is registered again too.
    pub(super) fn reach(&mut self) {
        umem::derived::advance(self.position);
        for inv in umem::derived::take_invalidated() {
            if self.rt.as_mut().is_some_and(|rt| rt.invalidated(inv.id, inv.cause)) {
                continue;
            }
            if self.coherence_invalidated(&inv) {
                continue;
            }
            let Some(&id) = self.derived.get(&inv.id) else { continue };
            // What it owes: for a texture the GPU writes, by which side holds the newest bytes (C8.7).
            let owed = if inv.cause == umem::derived::Cause::Mapping { crate::fill::Owed::of(&inv) } else {
                match self.gpu_written_owed(id, &inv) {
                    Some(o) => o,
                    None => continue,
                }
            };
            // A placed texture written while contested or unnamed ends (renderer/placed.rs).
            if inv.cause != umem::derived::Cause::Mapping && id & (1 << 63) != 0 && self.placed_written(id) {
                continue;
            }
            if xuma_debug::on(xuma_debug::Cat::Mem) {
                xuma_debug::record(xuma_debug::Cat::Mem, "copy invalidated", id, inv.cause as u64, self.position);
            }
            if inv.cause == umem::derived::Cause::Mapping {
                umem::derived::unregister(inv.id);
                // Filled again from what the address shows now: no GPU write is ahead of it.
                self.back.gpu_ahead.remove(&id);
                self.back_remapped(id);
                self.derived.remove(&inv.id);
                if let Some((_, range)) = self.derived_of.remove(&id) {
                    // Registered again over what the addresses show now; its guard stands (a
                    // second request counted the range twice and its release left the blocks
                    // guarded for good).
                    self.copies.add(id, umem::derived::Kind::TextureCopy, range, true, false);
                }
            }
            if !self.refill.contains(&id) {
                self.refill.push(id);
            }
            self.fills.owe(id, owed);
            self.counts.refills += 1;
        }
        // Registered again before the refills that follow are recorded, and before any later
        // write report: a copy is never between two registrations when a change is told.
        self.settle_copies();
    }

    /// Texture `id`'s image exists from now on: the workers' table names it, what views placed
    /// at its address show follows (a GPU-written one), and a texture the GPU does not write is
    /// registered as a copy of its title memory.
    pub(super) fn texture_adopted(&mut self, id: u64) {
        use ash::vk;
        let Some(i) = self.images.get(id) else { return };
        let aspect = match (i.depth, i.stencil) {
            (true, true) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            (true, false) => vk::ImageAspectFlags::DEPTH,
            _ => vk::ImageAspectFlags::COLOR,
        };
        let (d, address) = (i.info.desc, i.info.address);
        let base = i.base;
        // A texture made from title memory is registered as a copy of it, the GPU-written ones too
        // (C8.7, as the old renderer's watched copies): a title write over their bytes, or a
        // remap, reaches them; whether it is applied depends on which side holds the newest bytes
        // (`reach`). Depth images are never filled from title memory: not registered.
        let from_title = match i.info.source {
            frame::texture::Source::TitleMemory { address, tiled_bytes } if !i.depth => Some((address, tiled_bytes)),
            _ => None,
        };
        self.t.images.insert(id, crate::front::ImageRef { image: i.image, extent: i.extent, mips: i.mips, layers: i.layers, aspect, format: i.info.format, samples: i.samples.as_raw(), host_format: i.format });
        self.written_made(id, &d, address);
        self.coherence_made(id);
        if from_title.is_some() {
            self.copy_noted(id, &d, address, base);
        }
        if let Some(range) = from_title {
            let t_reg = std::time::Instant::now();
            self.register(id, range);
            self.counts.register_us += t_reg.elapsed().as_micros() as u64;
        }
    }

    /// The textures put off for want of room (images.rs `put_off`) made where memory came back,
    /// and adopted (registered, filled) with this submission: before its copies settle. The
    /// room the ones still put off need is let go now (room.rs: blocks emptied, room inside
    /// blocks), so it is back once the GPU passed this submission, and they are made at the next
    /// one. While the room of the last plan is on its way, the ask waits for the next plan.
    pub(super) fn retry_put_off(&mut self) {
        self.images.retry_put_off(&self.g);
        self.adopt_named();
        let wanted = self.images.take_room_wanted();
        if wanted.is_empty() {
            return;
        }
        if self.let_go(wanted) {
            self.images.room_planned(self.room_stats.drain_until);
        } else {
            self.images.want_again(wanted);
        }
    }

    /// The textures made when something named them (a view: `Images::view`; a copy:
    /// `ensure_copied`) join the renderer's books, before the submission that may use them is
    /// built: registered and guarded with its batch, filled in its setup.
    pub(super) fn adopt_named(&mut self) {
        let (made, errors) = self.images.take_named();
        for id in made {
            self.texture_adopted(id);
            // What named it while it was put off: view-table entries, placed records.
            self.entries_waiting_for(id);
            self.placed_made(id);
        }
        for e in errors {
            self.counts.images_failed += 1;
            self.first_image_error.get_or_insert(e);
        }
    }

    /// The textures `list`'s copies and resolves name are made if they were only declared (the
    /// workers read the images' table; they make nothing).
    pub(super) fn ensure_copied(&mut self, list: &crate::stream::ListRec) {
        use vicrec::Entry;
        if self.images.stats.declared_waiting == 0 {
            return;
        }
        let mut named = false;
        for c in &list.calls {
            if c.entry != Entry::CopyTextureRegion as u16 && c.entry != Entry::CopyResource as u16 && c.entry != Entry::Resolve as u16 {
                continue;
            }
            let Ok(rec) = frame::decode::decode_call(c.entry, 0, list.args(c)) else { continue };
            let ids: [Option<u64>; 2] = match rec.call {
                frame::decode::Call::CopyTextureRegion { dst, src, .. } => [dst.map(|l| l.resource), src.map(|l| l.resource)],
                frame::decode::Call::CopyResource { dst, src } => [Some(dst), Some(src)],
                frame::decode::Call::Resolve { dst, src, .. } => [Some(dst), Some(src)],
                _ => [None, None],
            };
            for id in ids.into_iter().flatten() {
                if self.images.waits(id) {
                    let t_make = std::time::Instant::now();
                    self.images.ensure(&self.g, id);
                    self.counts.image_make_us += t_make.elapsed().as_micros() as u64;
                    named = true;
                }
            }
        }
        if named {
            self.adopt_named();
        }
    }

    /// The images made since the last submission moved to `GENERAL` and filled from title
    /// memory, recorded into `setup` (the submission of timeline value `value`): those whose
    /// fills stage at most `limit` bytes together.
    pub(super) fn fill_fresh(&mut self, setup: &mut crate::tape::Tape, value: u64, limit: u64) {
        use ash::vk;
        // Images made in block ranges that submitted work may still read (images.rs
        // `reuse_retiring`): what follows in this submission comes after every earlier command
        // (one queue: submission order), as the memory's last readers end. No CPU wait.
        if self.images.take_reused() {
            type S = vk::PipelineStageFlags2;
            type A = vk::AccessFlags2;
            setup.barrier(&[crate::tape::MemBarrier { src_stage: S::ALL_COMMANDS, src_access: A::MEMORY_READ | A::MEMORY_WRITE, dst_stage: S::ALL_COMMANDS, dst_access: A::MEMORY_READ | A::MEMORY_WRITE }], &[]);
        }
        let mut fresh = Vec::new();
        self.images.take_new(limit, &mut fresh);
        for &(_, image, aspect) in &fresh {
            let range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS };
            setup.barrier(
                &[],
                &[crate::tape::ImageBarrier {
                    mem: crate::tape::MemBarrier { src_stage: vk::PipelineStageFlags2::NONE, src_access: vk::AccessFlags2::NONE, dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS, dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE },
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    image,
                    range,
                }],
            );
        }
        // Levels of streamed images bound since (M7): new memory, so from `UNDEFINED`, before the
        // refills that fill them (recorded after this).
        for (image, level, count) in self.images.take_grown() {
            let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: level, level_count: count, base_array_layer: 0, layer_count: 1 };
            setup.barrier(
                &[],
                &[crate::tape::ImageBarrier {
                    mem: crate::tape::MemBarrier { src_stage: vk::PipelineStageFlags2::NONE, src_access: vk::AccessFlags2::NONE, dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS, dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE },
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    image,
                    range,
                }],
            );
        }
        // Colour twins of depth textures made since (twin.rs): to `GENERAL` with the fresh images,
        // and given to the lists built after this setup.
        let (twin_images, twins, ended) = self.images.take_twins();
        // Twins of textures that ended (also when an id was made again without a GONE): the lists
        // built from here on no longer copy through them.
        for id in ended {
            self.t.twins.remove(&id);
        }
        let color = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS };
        for image in twin_images {
            setup.barrier(
                &[],
                &[crate::tape::ImageBarrier {
                    mem: crate::tape::MemBarrier { src_stage: vk::PipelineStageFlags2::NONE, src_access: vk::AccessFlags2::NONE, dst_stage: vk::PipelineStageFlags2::ALL_COMMANDS, dst_access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE },
                    old_layout: vk::ImageLayout::UNDEFINED,
                    new_layout: vk::ImageLayout::GENERAL,
                    image,
                    range: color,
                }],
            );
        }
        for (id, t) in twins {
            self.t.twins.insert(id, t);
        }
        for (id, ..) in fresh {
            let mut later = false;
            if let Some(i) = self.images.get(id) {
                let t_fill = std::time::Instant::now();
                later = self.fills.fill(&self.g, setup, i, value) == crate::fill::Filled::Later;
                self.counts.fill_us += t_fill.elapsed().as_micros() as u64;
            }
            self.refill.retain(|&r| r != id);
            self.fills.forget(id);
            // Put off for want of staging memory: tried again at the next submission.
            if later {
                self.refill.push(id);
                self.fills.owe(id, crate::fill::Owed::Whole);
            }
            self.print_fill(id);
            if xuma_debug::on(xuma_debug::Cat::Fill) {
                xuma_debug::record(xuma_debug::Cat::Fill, "fill", id, value, 0);
            }
        }
        self.fills.flush(setup);
    }

    /// A load burst: while the images made since the last submission would stage more than
    /// [`FILL_AHEAD`] bytes, their first fills go out in submissions of their own, [`FILL_CHUNK`]
    /// at a time, ahead of the Execute that follows. The staging ring's bound holds only
    /// between submissions (a fill cannot wait for the submission it is recorded in): one
    /// Execute after a scene load staged 3.3 GiB in 13 blocks by itself (xr58). The old
    /// renderer sent the setup work recorded so far and waited (`gpu_fill_prepare`). The fills
    /// stay ahead of the lists that may name their textures: same queue, earlier submissions.
    pub(super) fn fill_ahead(&mut self) {
        while self.images.fresh_bytes() > FILL_AHEAD {
            self.settle_copies();
            let value = self.serial + 1;
            self.g.mem.reader_reserve(value);
            let mut setup = self.tapes.take();
            self.fill_fresh(&mut setup, value, FILL_CHUNK);
            self.counts.fills_ahead += 1;
            self.submit(setup, Vec::new(), value, "first fills of a load burst".into());
            if self.serial != value {
                // (The submission failed: the rest goes with the Execute, as before.)
                break;
            }
        }
    }
}

/// Bytes the fresh images' fills may stage before they go out ahead of their Execute, and the
/// bytes of each such submission (two staging blocks).
const FILL_AHEAD: u64 = 768 << 20;
const FILL_CHUNK: u64 = 512 << 20;

impl Renderer {
    /// What a content write over texture `id`'s title memory owes its image (C8.7; the old
    /// renderer's `derived_reach`, one-write-path.md section 4), refilled by the bytes named
    /// (`Fills::refill_owed`). A texture the GPU does not write owes what was written. One whose
    /// image holds GPU writes title memory does not (`gpu_ahead`) owes only the bytes title
    /// memory has newer ([`ahead_owes`]); `None`: nothing.

    pub(super) fn gpu_written_owed(&mut self, id: u64, inv: &umem::derived::Invalidation) -> Option<crate::fill::Owed> {
        use crate::fill::Owed;
        use umem::derived::Cause;
        if self.images.get(id).is_none_or(|i| i.info.desc.flags & 7 == 0) {
            return Some(Owed::of(inv));
        }
        // A copy a CPU write is landing in has title memory as its authority where the write was
        // synchronised (written back before it, `sync_cpu_access`): the store's block is filled.
        let open = self.cpu_open(id);
        if inv.cause == Cause::PageContent {
            self.back.open.remove(&id);
        }
        if !self.back.gpu_ahead.contains(&id) || (inv.cause == Cause::Content && inv.whole) {
            // Title memory is the newest everywhere it was written (or written whole).
            self.back.gpu_ahead.remove(&id);
            self.back.stats.gpu_refilled += 1;
            return Some(Owed::of(inv));
        }
        // Ahead: our own GPU's writes into its title memory are older than the image (left);
        // exact title writes are merged byte for byte; a guard block it was not opened for cannot
        // be merged (rule 32: the store's bytes are unknown).
        let (kept, conflict) = ahead_owes(&inv.ranges, open);
        if conflict {
            self.back.stats.gpu_conflicts += 1;
            let at = (inv.at, inv.stream);
            umem::loud::fail("derived: a CPU store reported by page over a texture copy that holds GPU writes not in title memory", || format!("texture {id:#x}, store at {:#x}+{:#x}, stream {}", at.0 .0, at.0 .1, at.1));
        }
        if kept.is_empty() {
            self.back.stats.gpu_kept += 1;
            return None;
        }
        self.back.stats.gpu_refilled += 1;
        // A part: the image stays newer elsewhere.
        Some(Owed::of(&umem::derived::Invalidation { ranges: kept, cause: Cause::Content, whole: false, ..inv.clone() }))
    }

    /// The textures a list built for this submission writes (its targets, the resources its
    /// barriers say were written, its copy destinations): those registered by their title memory
    /// hold GPU writes it does not from now on.
    pub(super) fn gpu_wrote(&mut self, written: &[u64]) {
        // Images sharing a written one's card allocation (M20): the console's one memory, the
        // written image's bytes are theirs now; what they held is not written back over them.
        // (Written in the same submission: their order is not known here, both stay ahead.)
        for &id in written {
            for other in self.images.sharing(id) {
                if !written.contains(&other) && self.back.gpu_ahead.remove(&other) {
                    self.back.stats.superseded_by_sharer += 1;
                }
            }
        }
        for &id in written {
            let Some(&(_, range)) = self.derived_of.get(&id) else { continue };
            if self.images.get(id).is_some_and(|i| i.info.desc.flags & 7 != 0) {
                self.back.gpu_ahead.insert(id);
                self.back_ahead(id, range);
                self.back_read_guard(id);
            }
        }
    }
}

impl Renderer {
    /// A list's title GPU stores (C9.5, stores.rs), at this Execute's position: the ranges its
    /// roots name and the unordered buffer views of the table records it stores through, told
    /// to the derived registry as the title's own bytes. The copies made from them are filled
    /// again before later work; a GPU-written texture over them takes them as newer than its
    /// image (`ahead_owes`: a title write is merged byte for byte).
    pub(super) fn title_stores_told(&mut self, mut ranges: Vec<(u64, u64)>, records: &[[u32; 3]], counts: &crate::stores::StoreCounts) {
        self.counts.stores.add(counts);
        for &w in records {
            match crate::stores::record_range(self.table.resolve_ref(w), |id| self.t.res.buffer(id).map(|b| (b.address, b.size))) {
                Some((a, n)) => crate::stores::push_merged(&mut ranges, a, n),
                None => self.counts.stores.records_unresolved += 1,
            }
        }
        if !ranges.is_empty() {
            // (Diagnostic: a watched address a GPU store of the title's lands on, umem `pagewatch`.)
            if umem::pagewatch::on() {
                for &(a, n) in &ranges {
                    for w in umem::pagewatch::covers(a, n) {
                        eprintln!("page watch: a title GPU store covers watched {w:#x} (range {a:#x}+{n:#x}) at stream position {}", self.position);
                    }
                }
            }
            umem::derived::wrote_all_at(&ranges, self.position, umem::derived::Writer::Title);
            self.counts.title_stores += ranges.len() as u64;
        }
    }
}

/// Of the writes `ranges` over a copy whose image is ahead of its title memory: the bytes title
/// memory has newer (exact title writes; the guard blocks of a CPU store the copy was opened for,
/// written back before it), and whether a guard block it was not opened for came too (rule 32:
/// the store's bytes are unknown, nothing of it can be merged). Our own GPU's writes are older
/// than the image: never owed.
fn ahead_owes(ranges: &[(u64, u64, umem::derived::Writer)], open: bool) -> (Vec<(u64, u64, umem::derived::Writer)>, bool) {
    use umem::derived::Writer;
    let kept = ranges.iter().copied().filter(|r| r.2 == Writer::Title || (open && r.2 == Writer::TitlePage)).collect();
    (kept, !open && ranges.iter().any(|r| r.2 == Writer::TitlePage))
}

#[cfg(test)]
mod tests {
    use super::ahead_owes;
    use umem::derived::Writer::{Gpu, Title, TitlePage};

    /// C8.7 by bytes: over an image ahead of its title memory, exact title writes are merged,
    /// our GPU's writes are left, a guard block is merged only where the CPU write was
    /// synchronised (the copy open), else it is the conflict.
    #[test]
    fn a_copy_ahead_owes_only_what_title_memory_has_newer() {
        let w = [(0x1000, 0x100, Title), (0x2000, 0x100, Gpu), (0x10000, 0x10000, TitlePage)];
        assert_eq!(ahead_owes(&w, false), (vec![(0x1000, 0x100, Title)], true));
        assert_eq!(ahead_owes(&w, true), (vec![(0x1000, 0x100, Title), (0x10000, 0x10000, TitlePage)], false));
        assert_eq!(ahead_owes(&[(0x2000, 0x100, Gpu)], false), (vec![], false), "our own write: nothing");
    }
}
