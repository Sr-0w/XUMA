//! The render core's reclaimer (docs/xuma/audit/memory.md M12): room on the card under the
//! budget's limit, made by letting go of what may go, never by passing the limit.
//!
//! The budget counts the memory the renderer allocates: whole blocks of textures (images.rs
//! `Blocks`), and the memory of targets, depth, RT and staging. A texture let go in a block that
//! stays gives room to nothing but another texture there; the reclaimer therefore empties whole
//! blocks (`Images::drain_plan`): it lets go of every image of the blocks it picks, the cheapest
//! to make again first. xr93/xr94 let 27-29 thousand textures go for room, one at a time, and the
//! room never came back (34 blocks, 8.7 GB, 3.1-3.4 GB of images in them; 26 of 26 asks refused).
//!
//! What may go (C4, by the timeline, never by a count of frames):
//! * the memory of images that already ended, once the GPU passed the submissions that may read
//!   them (a query of the timeline, never a wait);
//! * images made again, the same, when next named (filled from title memory, never written by the
//!   GPU) that nothing names now: a texture object's copy no descriptor shows, a placed texture
//!   the latest census of the live view heaps did not find and no record named since.
//!
//! What is let go retires behind the submission being built (work recorded may name it), so its
//! room comes back once the GPU passed that submission: [`Renderer::keep_room`] keeps
//! [`ROOM_LOW`] free ahead of need at each Present, a texture put off for want of room has its
//! room let go at the next submission (`retry_put_off`, copies.rs), and [`Renderer::room`]
//! answers an ask with what the GPU passed already. A texture still put off once the GPU passed
//! that submission is said aloud (images.rs `retry_put_off`).
//! None changes a picture: what is let go is made again, the same, when next named.

use super::Renderer;

/// Room under which copies are let go at a Present, and the room they are let go up to.
const ROOM_LOW: i64 = 1 << 30;
const ROOM_TARGET: i64 = 2 << 30;

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct RoomStats {
    /// Room asked (by RT and others), answered yes, answered no.
    pub asked: u64,
    pub made: u64,
    pub refused: u64,
    /// Texture copies no descriptor showed let go, and their bytes.
    pub copies_evicted: u64,
    pub copies_evicted_bytes: u64,
    /// Drain plans made, their time (microseconds), and the plans not made because the room
    /// of the last one was still on its way (the GPU had not passed `drain_until`, the submission
    /// it let go behind: one plan in flight at a time; it planned `drain_planned` bytes).
    pub drains: u64,
    pub drain_us: u64,
    pub drains_pending: u64,
    pub drain_until: u64,
    pub drain_planned: u64,
}

impl Renderer {
    fn room_now(&self, kind: umem::Kind) -> i64 {
        umem::budget::for_device(self.g.dev.handle()).map_or(i64::MAX, |a| a.room(kind))
    }

    /// Makes `bytes` of `kind` room under the budget's limit at this position: true when the
    /// room is there. The memory of images that ended and that the GPU passed comes back; what is
    /// idle is let go for the next asks (it retires behind the submission being built). Never a
    /// wait for the GPU.
    pub fn room(&mut self, kind: umem::Kind, bytes: u64) -> bool {
        self.room_stats.asked += 1;
        let need = bytes as i64;
        if self.room_now(kind) >= need {
            self.room_stats.made += 1;
            return true;
        }
        if kind == umem::Kind::Vram {
            // What ended and the GPU passed already (no wait on the submit path: what work in
            // flight may still read comes back later), then what is idle (for the asks that
            // follow).
            // SAFETY: a query of the renderer's live timeline.
            let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
            self.images.reclaim_done(&self.g, done);
            if self.room_now(kind) < need {
                self.let_go(need - self.room_now(kind) + ROOM_LOW);
            }
        }
        let ok = self.room_now(kind) >= need;
        if ok {
            self.room_stats.made += 1;
        } else {
            self.room_stats.refused += 1;
        }
        ok
    }

    /// At each Present: under [`ROOM_LOW`] of room on the card, idle copies are let go up to
    /// [`ROOM_TARGET`], so that the memory is retiring before an allocation needs it.
    pub(super) fn keep_room(&mut self) {
        let room = self.room_now(umem::Kind::Vram);
        if room < ROOM_LOW {
            self.let_go(ROOM_TARGET - room);
        }
    }

    /// Lets go of about `bytes` of the budget: every image of the blocks the plan empties
    /// (placed textures end, texture objects' copies are declared again), not those the
    /// submission being built fills.
    pub(super) fn let_go(&mut self, bytes: i64) {
        if bytes <= 0 {
            return;
        }
        // SAFETY: a query of the renderer's live timeline (never a wait).
        let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        if done < self.room_stats.drain_until {
            self.room_stats.drains_pending += 1;
            return;
        }
        let t0 = std::time::Instant::now();
        let floor = self.census.floor;
        let refill: std::collections::HashSet<u64> = self.refill.iter().copied().collect();
        let placed = &self.placed;
        let (ids, planned, _) = self.images.drain_plan(bytes as u64, floor, |id, object| !refill.contains(&id) && (object || placed.has(id)));
        self.room_stats.drains += 1;
        self.room_stats.drain_until = self.serial + 1;
        self.room_stats.drain_planned = planned;
        for id in ids {
            if !self.placed_evict(id) {
                let n = self.images.get(id).map_or(0, |i| i.info.contents_bytes);
                self.evict_copy(id);
                self.room_stats.copies_evicted += 1;
                self.room_stats.copies_evicted_bytes += n;
            }
        }
        self.room_stats.drain_us += t0.elapsed().as_micros() as u64;
    }

    /// The renderer submitted timeline value `value`: the images and the census are told (the
    /// value the next submission builds is what a naming is stamped with).
    pub(super) fn submitted_now(&mut self, value: u64) {
        self.images.set_submitted(value);
        self.census.building.store(value + 1, std::sync::atomic::Ordering::Release);
    }

    /// Texture copy `id` goes and is declared again: made, filled and registered when next named.
    fn evict_copy(&mut self, id: u64) {
        let Some(info) = self.images.get(id).map(|i| i.info.clone()) else { return };
        self.gone(id);
        self.texture_made(id, info, 0);
    }
}
