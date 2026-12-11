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
            if let (Some(rt), Some(guard)) = (self.rt.as_mut(), self.on_guard.as_mut()) {
                if rt.invalidated(inv.id, inv.cause, &mut **guard) {
                    continue;
                }
            } else if let Some(rt) = self.rt.as_mut() {
                if rt.invalidated(inv.id, inv.cause, &mut |_| {}) {
                    continue;
                }
            }
            let Some(&id) = self.derived.get(&inv.id) else { continue };
            // A placed texture written while contested or unnamed ends (renderer/placed.rs).
            if inv.cause != umem::derived::Cause::Mapping && id & (1 << 63) != 0 && self.placed_written(id) {
                continue;
            }
            if xuma_debug::on(xuma_debug::Cat::Mem) {
                xuma_debug::record(xuma_debug::Cat::Mem, "copy invalidated", id, inv.cause as u64, self.position);
            }
            if inv.cause == umem::derived::Cause::Mapping {
                umem::derived::unregister(inv.id);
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
}
