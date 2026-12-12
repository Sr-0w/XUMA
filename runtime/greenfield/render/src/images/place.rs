//! Where an image's memory comes from: the card pools, room made under the budget, retiring memory reused.

use super::*;

impl Images {
    /// A target's memory from the card pool (cardpool.rs, M20): `None` when it is not pooled
    /// (memory of its own follows), `Some(None)` when it is but there is no room now (put off),
    /// `Some(Some(..))` the memory to bind and the offset. Colour targets and 16-bit depth are
    /// pooled; 32-bit depth keeps memory of its own (pooled it loses about 15% of its depth
    /// speed, xr-target-probe 0b79de5: dedicated memory itself matters), counted.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pool_place(&mut self, g: &Gpu, id: u64, info: &TextureInfo, req: &vk::MemoryRequirements, ty: u32, format: vk::Format, depth: bool) -> Option<Option<(Mem, vk::DeviceMemory, u64)>> {
        use crate::cardpool::{run_of, Placed, PAGE};
        let address = info.address.filter(|&a| a != 0)?;
        let title = info.tiled_bytes?;
        let run = || {
            let pages: Vec<Option<u64>> = umem::derived::backings_at_position(&[(address, title.max(1))])
                .into_iter()
                .map(|(_, b)| match b {
                    Some(umem::ledger::Backing::Pool(o)) => Some(o),
                    _ => None,
                })
                .collect();
            (address % PAGE == 0).then(|| run_of(&pages)).flatten()
        };
        let pooled_kind = !depth || format == vk::Format::D16_UNORM;
        if !pooled_kind {
            self.stats.depth_dedicated = (self.stats.depth_dedicated.0 + 1, self.stats.depth_dedicated.1 + req.size);
            if run().is_some_and(|(s, n)| self.pool.overlaps(s, n)) {
                self.stats.depth_over_pool = (self.stats.depth_over_pool.0 + 1, self.stats.depth_over_pool.1 + req.size);
            }
            return None;
        }
        let Some((start, bytes)) = run() else {
            self.stats.pool_not_run += 1;
            return None;
        };
        if req.size > bytes {
            self.stats.pool_too_big += 1;
            return None;
        }
        let align = req.alignment.max(1);
        // Whether a holder still shows the pool bytes it bound (a remap since moved it): an
        // ended holder's bytes are free to share (its last use comes first in submission order).
        let by_id = &self.by_id;
        let still = |h: u64, s: u64, n: u64| {
            let Some(a) = by_id.get(&h).and_then(|i| i.info.address) else { return true };
            let pages: Vec<Option<u64>> = umem::derived::backings_at_position(&[(a, n)]).into_iter().map(|(_, b)| match b {
                Some(umem::ledger::Backing::Pool(o)) => Some(o),
                _ => None,
            }).collect();
            run_of(&pages) == Some((s, n))
        };
        match self.pool.place(id, start, bytes, still) {
            Placed::Shared { memory, offset } => {
                let fits = self.pool_mem.get(&memory).is_some_and(|&(_, t)| t == ty && req.memory_type_bits & (1 << t) != 0);
                if !fits || offset % align != 0 {
                    self.pool.release(id, start);
                    self.stats.pool_misfit += 1;
                    return None;
                }
                // Over bytes another image binds: its first use after that image's work.
                self.reused = true;
                self.reuse_upto = Some(self.reuse_upto.unwrap_or(0).max(self.submitted));
                Some(Some((Mem::Pooled(id, start), self.pool_mem[&memory].0, offset)))
            }
            Placed::New { start, bytes } => {
                if !self.make_room(g, bytes, ty) || self.device_full > 0 {
                    return Some(None);
                }
                let ai = vk::MemoryAllocateInfo::default().allocation_size(bytes).memory_type_index(ty);
                match umem::budget::allocate_memory(&g.dev, &ai, umem::budget::Account::TextureCopy) {
                    Ok(m) => {
                        use ash::vk::Handle;
                        self.pool.made(id, start, bytes, m.as_raw());
                        self.pool_mem.insert(m.as_raw(), (m, ty));
                        Some(Some((Mem::Pooled(id, start), m, 0)))
                    }
                    Err(_) => {
                        self.stats.device_refused += 1;
                        self.device_full = DEVICE_FULL_ROUNDS;
                        Some(None)
                    }
                }
            }
            Placed::Apart => None,
        }
    }

    /// Whether the budget holds `bytes` more of memory type `ty` (no budget: yes).
    pub(super) fn fits(g: &Gpu, bytes: u64, ty: u32) -> bool {
        umem::budget::for_device(g.dev.handle()).is_none_or(|b| b.fits_type(bytes, ty))
    }

    /// At the card's limit: `bytes` of memory type `ty` are about to be allocated and the budget
    /// does not hold them. The memory of the images that ended and that the GPU already passed
    /// comes back now (the timeline's value is read, never waited for). True when the budget
    /// holds them after it.
    pub(super) fn make_room(&mut self, g: &Gpu, bytes: u64, ty: u32) -> bool {
        if Self::fits(g, bytes, ty) {
            return true;
        }
        if self.timeline != vk::Semaphore::null() {
            // SAFETY: a query of the renderer's live timeline.
            let done = unsafe { g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
            self.reclaim_done(g, done.min(self.submitted));
        }
        Self::fits(g, bytes, ty)
    }

    /// At the card's limit with the blocks full: the block ranges of memory type `ty` that ended
    /// images hold and that only submitted work may still read go back to their blocks now; the
    /// images themselves (and their views) stay until that work is done. What is made in those
    /// ranges is first used after all submitted work (`take_reused`: the setup's barrier from
    /// every earlier command; one queue, so submission order). A descriptor that still shows an
    /// ended image reads what replaced it, as console memory the title let go. True when some
    /// came back.
    pub(super) fn reuse_retiring(&mut self, ty: u32) -> bool {
        let (blocks, stats) = (&mut self.blocks, &mut self.stats);
        let mut back = 0;
        self.retiring.each_upto(self.submitted, |x| {
            for m in std::iter::once(&mut x.mem).chain(x.more.iter_mut()) {
                if let Mem::Block(b, at, take) = *m {
                    if blocks.blocks.get(b).and_then(Option::as_ref).is_some_and(|k| k.1 == ty) && blocks.give_back(b, at, take) {
                        stats.block_bytes_used = stats.block_bytes_used.saturating_sub(take);
                        back += take;
                        *m = Mem::None;
                    }
                }
            }
        });
        if back > 0 {
            self.reused = true;
            self.reuse_upto = Some(self.submitted);
            self.stats.reused_early = (self.stats.reused_early.0 + 1, self.stats.reused_early.1 + back);
        }
        back > 0
    }
}
