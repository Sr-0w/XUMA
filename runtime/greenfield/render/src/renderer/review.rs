//! The report's line of the completeness review (docs/xuma/render-review.md): what its fixes
//! count, on a line of its own (`xuma-render review:`) so that the main report line is not edited
//! for each of them.

use super::Renderer;

/// Counters of the review's fixes.
#[derive(Default, Debug, Clone, Copy)]
pub(super) struct ReviewCounts {
    /// Synchronisation requests before a CPU store (`SYNC` events) answered with nothing written
    /// back: the core has no write-back of GPU-written copies into title memory yet, so a request
    /// (some copy is owed to title memory) is answered at once and counted in IGNORED.
    pub syncs_answered: u64,
    /// A writer's "published" notes (nobody waits for them).
    pub syncs_published: u64,
    /// Requests too short to carry a token: nobody can be answered.
    pub syncs_malformed: u64,
}

/// `what` of a `SYNC` event: the writer of the token published its bytes (not answered).
const SYNC_PUBLISHED: u64 = 2;

impl Renderer {
    /// A synchronisation request before a CPU store (`vicrec::event::SYNC`: token, what, pages),
    /// at its position of the stream. The thread that sent it waits for the answer: it is always
    /// given. The core writes no GPU-written copy back into title memory yet, so the answer is
    /// "nothing to wait for" and the request is counted (rule 32); before this the event was
    /// dropped and the title's thread would have waited for good.
    pub(super) fn cpu_sync(&mut self, payload: &[u8]) {
        if payload.len() < 16 {
            self.review.syncs_malformed += 1;
            return;
        }
        let token = frame::rd::u64_at(payload, 0);
        if frame::rd::u64_at(payload, 8) == SYNC_PUBLISHED {
            self.review.syncs_published += 1;
            return;
        }
        self.review.syncs_answered += 1;
        if let Some(f) = self.on_sync.as_mut() {
            f(token, 0);
        }
    }

    /// A line (with its leading newline) of the review's counters and first examples.
    pub(super) fn review_line(&self) -> String {
        format!(
            "\nxuma-render review: {:?} | first image error: {} | views over written textures {:?} first mismatch: {:?} first not made: {:?}",
            self.review,
            self.first_image_error.as_deref().unwrap_or("none"),
            self.aliases.stats,
            self.aliases.first_mismatch,
            self.aliases.first_not_made,
        )
    }
}
