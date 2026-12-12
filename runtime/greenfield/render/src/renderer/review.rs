//! The report's line of the completeness review (docs/xuma/render-review.md): what its fixes
//! count, on a line of its own (`xuma-render review:`) so that the main report line is not edited
//! for each of them.

use super::Renderer;

/// The API's default sampler description (`D3D12_SAMPLER_DESC` as a default-initialised sampler
/// has it: linear filtering, clamped addresses, no comparison, every level).
pub(super) fn default_sampler() -> crate::sampler::SamplerDesc {
    crate::sampler::SamplerDesc { filter: 0x15, address: [3, 3, 3], bias: 0.0, aniso: 1, cmp: 1, border: 0, border_rgba: Some([0.0; 4]), min_lod: 0.0, max_lod: f32::MAX }
}

/// Counters of the review's fixes.
#[derive(Default, Debug, Clone)]
pub(super) struct ReviewCounts {
    /// Synchronisation requests before a CPU store (`SYNC` events) answered with nothing written
    /// back: the core has no write-back of GPU-written copies into title memory yet, so a request
    /// (some copy is owed to title memory) is answered at once and counted in IGNORED.
    pub syncs_answered: u64,
    /// A writer's "published" notes (nobody waits for them).
    pub syncs_published: u64,
    /// Requests too short to carry a token: nobody can be answered.
    pub syncs_malformed: u64,
    /// Presents of more than one plane: only the first plane is shown.
    pub presents_more_planes: u64,
    /// Sampler heap slots whose record does not resolve to a sampler now (a bit per slot), the
    /// samplers that could not be made, and the first such error.
    sampler_unresolved: Vec<u64>,
    pub samplers_failed: u64,
    pub first_sampler_error: Option<String>,
    /// The shader-visible sampler heap being mirrored, the heaps made in all, and those made
    /// while another was alive (the core mirrors one: a list that sets another reads the wrong
    /// samplers).
    sampler_heap: Option<u64>,
    pub sampler_heaps_made: u64,
    pub sampler_heaps_concurrent: u64,
}

impl ReviewCounts {
    /// Sampler slot `i`'s record resolves to a sampler or is empty (`unresolved` false), or not.
    pub(super) fn sampler_unresolved(&mut self, i: usize, unresolved: bool) {
        if self.sampler_unresolved.len() <= i / 64 {
            if !unresolved {
                return;
            }
            self.sampler_unresolved.resize(i / 64 + 1, 0);
        }
        let (w, bit) = (&mut self.sampler_unresolved[i / 64], 1u64 << (i % 64));
        if unresolved { *w |= bit } else { *w &= !bit }
    }

    /// Sampler slots whose record does not resolve now.
    pub(super) fn samplers_unresolved_now(&self) -> u64 {
        self.sampler_unresolved.iter().map(|w| u64::from(w.count_ones())).sum()
    }

    /// A shader-visible sampler heap was made.
    pub(super) fn sampler_heap_made(&mut self, id: u64) {
        self.sampler_heaps_made += 1;
        if self.sampler_heap.is_some_and(|h| h != id) {
            self.sampler_heaps_concurrent += 1;
        }
        self.sampler_heap = Some(id);
        // The new heap's slots are read afresh.
        self.sampler_unresolved.clear();
    }

    pub(super) fn sampler_heap_gone(&mut self, id: u64) {
        if self.sampler_heap == Some(id) {
            self.sampler_heap = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unresolved_sampler_slots_are_a_state_not_a_sum() {
        let mut r = ReviewCounts::default();
        r.sampler_unresolved(5, true);
        r.sampler_unresolved(5, true);
        r.sampler_unresolved(700, true);
        assert_eq!(r.samplers_unresolved_now(), 2);
        r.sampler_unresolved(5, false);
        r.sampler_unresolved(2000, false);
        assert_eq!(r.samplers_unresolved_now(), 1);
    }

    #[test]
    fn a_second_sampler_heap_counts_only_while_the_first_is_alive() {
        let mut r = ReviewCounts::default();
        r.sampler_heap_made(1);
        r.sampler_heap_gone(1);
        r.sampler_heap_made(2);
        assert_eq!((r.sampler_heaps_made, r.sampler_heaps_concurrent), (2, 0));
        r.sampler_heap_made(3);
        assert_eq!(r.sampler_heaps_concurrent, 1);
    }

    #[test]
    fn the_default_sampler_is_the_apis() {
        let lim = crate::sampler::SamplerLimits { max_aniso: 16.0, max_bias: 16.0, custom_border: true };
        let s = crate::sampler::state(&default_sampler(), &lim);
        assert_eq!((s.min, s.mag, s.mip), (ash::vk::Filter::LINEAR, ash::vk::Filter::LINEAR, ash::vk::SamplerMipmapMode::LINEAR));
        assert_eq!(s.address, [ash::vk::SamplerAddressMode::CLAMP_TO_EDGE; 3]);
        assert!(s.compare.is_none() && s.aniso.is_none());
    }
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
            "\nxuma-render review: {:?} | write-backs {:?} | first image error: {} | views over written textures {:?} first mismatch: {:?} first not made: {:?}",
            self.review,
            self.back.stats,
            self.first_image_error.as_deref().unwrap_or("none"),
            self.aliases.stats,
            self.aliases.first_mismatch,
            self.aliases.first_not_made,
        )
    }
}
