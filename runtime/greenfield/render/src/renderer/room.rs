//! The render core's reclaimer (docs/xuma/audit/memory.md M12): room on the card under the
//! budget's limit, made by letting go of what may go, never by passing the limit.
//!
//! What may go, in order of cost:
//! 1. the memory of images that already ended: it comes back once the GPU passed the submissions
//!    that may read them (a wait for submitted work, nothing else);
//! 2. placed textures no record named for a while (made again when named);
//! 3. texture copies of title memory no descriptor shows (objects the GPU does not write, made
//!    again when a view or a copy names them: `Images::declare`). The old renderer's residency
//!    rule L2 (CONTRACTS C11: "a copy no slot shows ... is retired behind the next serial").
//!
//! An image let go retires behind the submission being built (C4: work recorded may name it),
//! so 2 and 3 give room to the next allocation, not to this one: [`Renderer::keep_room`] runs
//! them at each Present ahead of need (one Present of slack: [`ROOM_LOW`]), and
//! [`Renderer::room`] takes back what the GPU passed already. Nothing here waits for the GPU: an
//! ask the room cannot answer now is refused (the caller places the memory elsewhere: RT on the
//! PC's memory) and the room it let go serves the next asks.
//! Neither changes a picture: what is let go is made again, the same, when next named.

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

    /// Lets go of about `bytes`: idle placed textures, then copies no descriptor shows.
    fn let_go(&mut self, bytes: i64) {
        let mut freed = self.placed_evict_idle(bytes.max(0) as u64) as i64;
        if freed >= bytes {
            return;
        }
        // (Not the ones the submission being built fills.)
        for (id, n) in self.images.unshown_copies() {
            if freed >= bytes {
                break;
            }
            if self.refill.contains(&id) {
                continue;
            }
            self.evict_copy(id);
            self.room_stats.copies_evicted += 1;
            self.room_stats.copies_evicted_bytes += n;
            freed += n as i64;
        }
    }

    /// Texture copy `id` goes and is declared again: made, filled and registered when next named.
    fn evict_copy(&mut self, id: u64) {
        let Some(info) = self.images.get(id).map(|i| i.info.clone()) else { return };
        self.gone(id);
        self.texture_made(id, info, 0);
    }
}
