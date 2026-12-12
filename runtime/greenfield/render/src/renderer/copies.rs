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
            // A texture the GPU writes: which side holds its newest bytes decides (C8.7).
            if inv.cause != umem::derived::Cause::Mapping && !self.gpu_written_told(id, &inv) {
                continue;
            }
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

    /// The textures made when something named them (a view: `Images::view`; a copy:
    /// `ensure_copied`) join the renderer's books, before the submission that may use them is
    /// built: registered and guarded with its batch, filled in its setup.
    pub(super) fn adopt_named(&mut self) {
        let (made, errors) = self.images.take_named();
        for id in made {
            self.texture_adopted(id);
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
        // Colour twins of depth textures made since (twin.rs): to `GENERAL` with the fresh images,
        // and given to the lists built after this setup.
        let (twin_images, twins) = self.images.take_twins();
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
            if let Some(i) = self.images.get(id) {
                let t_fill = std::time::Instant::now();
                self.fills.fill(&self.g, setup, i, value);
                self.counts.fill_us += t_fill.elapsed().as_micros() as u64;
            }
            self.refill.retain(|&r| r != id);
            self.print_fill(id);
            if xuma_debug::on(xuma_debug::Cat::Fill) {
                xuma_debug::record(xuma_debug::Cat::Fill, "fill", id, value, 0);
            }
        }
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
    /// A content write over GPU-written texture `id`'s title memory (C8.7; the old renderer's
    /// `derived_reach`, docs/xuma/one-write-path.md section 4): true when its image is to be
    /// filled again from title memory. While the image holds GPU writes title memory does not
    /// (`gpu_ahead`), a write of our own GPU work there is older than the image and is left; a
    /// CPU store seen by page, or an exact write of part of it, cannot be merged with the image
    /// (rule 32) and the fill takes title memory whole (the exact write) or nothing (the store).
    /// A texture the GPU does not write is always filled again.
    pub(super) fn gpu_written_told(&mut self, id: u64, inv: &umem::derived::Invalidation) -> bool {
        use umem::derived::Cause;
        if self.images.get(id).is_none_or(|i| i.info.desc.flags & 7 == 0) {
            return true;
        }
        // A copy a CPU write may be landing in has title memory as its authority (written back
        // before the write and behind each submission since): what the write left is filled.
        let open = self.cpu_open(id);
        if inv.cause == Cause::PageContent {
            self.back.open.remove(&id);
        }
        let ahead = !open && self.back.gpu_ahead.contains(&id);
        let s = &mut self.back.stats;
        match (inv.cause, ahead) {
            (Cause::GpuContent, true) => {
                s.gpu_kept += 1;
                false
            }
            (Cause::PageContent, true) => {
                s.gpu_conflicts += 1;
                let at = (inv.at, inv.stream);
                umem::loud::fail("derived: a CPU store reported by page over a texture copy that holds GPU writes not in title memory", || format!("texture {id:#x}, store at {:#x}+{:#x}, stream {}", at.0 .0, at.0 .1, at.1));
                false
            }
            (Cause::Content, true) if !inv.whole => {
                s.gpu_conflicts += 1;
                let at = (inv.at, inv.stream);
                umem::loud::fail("derived: an exact title write of part of a texture copy that holds GPU writes not in title memory (the fill from title memory replaces all of it)", || format!("texture {id:#x}, write at {:#x}+{:#x}, stream {}", at.0 .0, at.0 .1, at.1));
                self.back.gpu_ahead.remove(&id);
                self.back.stats.gpu_refilled += 1;
                true
            }
            _ => {
                self.back.gpu_ahead.remove(&id);
                s.gpu_refilled += 1;
                true
            }
        }
    }

    /// The textures a list built for this submission writes (its targets, the resources its
    /// barriers say were written, its copy destinations): those registered by their title memory
    /// hold GPU writes it does not from now on.
    pub(super) fn gpu_wrote(&mut self, written: &[u64]) {
        for &id in written {
            let Some(&(_, range)) = self.derived_of.get(&id) else { continue };
            if self.images.get(id).is_some_and(|i| i.info.desc.flags & 7 != 0) {
                self.back.gpu_ahead.insert(id);
                self.back_ahead(id, range);
            }
        }
    }
}
