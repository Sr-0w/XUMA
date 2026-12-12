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
    /// Presents whose first plane is in a colour space other than sRGB (DXGI 0): shown without
    /// conversion; the colour spaces seen (DXGI numbers), and presents with a source rectangle
    /// that is not the whole image.
    pub presents_other_colour_space: u64,
    pub colour_spaces_seen: Vec<u32>,
    pub presents_with_source_rect: u64,
    /// The source rectangle of each present noted and not shown yet, in order.
    present_rects: std::collections::VecDeque<Option<frame::d3d::Rect>>,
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

    /// A present as the title made it: its first plane's source rectangle is kept for when it
    /// is shown; more planes and other colour spaces are counted.
    pub(super) fn present_noted(&mut self, planes: &[frame::d3d::PresentPlane], count: u32) {
        if count > 1 || planes.iter().filter(|p| !p.resources.is_empty()).count() > 1 {
            self.presents_more_planes += 1;
        }
        let first = planes.first();
        if let Some(cs) = first.and_then(|p| p.colour_space) {
            if !self.colour_spaces_seen.contains(&cs) && self.colour_spaces_seen.len() < 8 {
                self.colour_spaces_seen.push(cs);
            }
            if cs != 0 {
                self.presents_other_colour_space += 1;
            }
        }
        // Presents are shown in the order they were made; a backlog means some were never shown.
        if self.present_rects.len() >= 64 {
            self.present_rects.pop_front();
        }
        self.present_rects.push_back(first.and_then(|p| p.rects.first().copied()));
    }

    /// The part of an image of extent `image` the present being shown shows: its source
    /// rectangle inside the image, the whole image without one (or with an empty one).
    #[cfg(test)]
    pub(super) fn present_shown(&mut self, image: ash::vk::Extent2D) -> ash::vk::Rect2D {
        let noted = self.present_take();
        self.present_rect(noted, image)
    }

    /// The source rectangle noted for the present being handled (taken once per present, shown
    /// or not, so that the next present reads its own).
    pub(super) fn present_take(&mut self) -> Option<frame::d3d::Rect> {
        self.present_rects.pop_front().flatten()
    }

    /// [`Self::present_shown`] for a rectangle already taken.
    pub(super) fn present_rect(&mut self, noted: Option<frame::d3d::Rect>, image: ash::vk::Extent2D) -> ash::vk::Rect2D {
        let whole = ash::vk::Rect2D { offset: ash::vk::Offset2D::default(), extent: image };
        let Some(r) = noted else { return whole };
        let (x0, y0) = (r.left.clamp(0, image.width as i32), r.top.clamp(0, image.height as i32));
        let (x1, y1) = (r.right.clamp(x0, image.width as i32), r.bottom.clamp(y0, image.height as i32));
        if x1 == x0 || y1 == y0 {
            return whole;
        }
        let rect = ash::vk::Rect2D { offset: ash::vk::Offset2D { x: x0, y: y0 }, extent: ash::vk::Extent2D { width: (x1 - x0) as u32, height: (y1 - y0) as u32 } };
        if rect != whole {
            self.presents_with_source_rect += 1;
        }
        rect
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
    fn a_present_shows_its_source_rectangle_and_counts_what_is_not_shown() {
        use frame::d3d::{PresentPlane, Rect};
        let mut r = ReviewCounts::default();
        let e = ash::vk::Extent2D { width: 3840, height: 2160 };
        // A plane that shows the top-left 2560x1440 of its image, in HDR10; then a plain one.
        r.present_noted(&[PresentPlane { resources: vec![1], rects: vec![Rect { left: 0, top: 0, right: 2560, bottom: 1440 }], colour_space: Some(12), ..Default::default() }], 1);
        r.present_noted(&[PresentPlane { resources: vec![1], colour_space: Some(0), ..Default::default() }, PresentPlane { resources: vec![2], ..Default::default() }], 2);
        assert_eq!(r.present_shown(e).extent, ash::vk::Extent2D { width: 2560, height: 1440 });
        assert_eq!(r.present_shown(e).extent, e);
        // Nothing noted: the whole image.
        assert_eq!(r.present_shown(e).extent, e);
        assert_eq!((r.presents_with_source_rect, r.presents_other_colour_space, r.presents_more_planes), (1, 1, 1));
        assert_eq!(r.colour_spaces_seen, [12, 0]);
        // A rectangle past the image is kept inside it; an empty one is the whole image.
        r.present_noted(&[PresentPlane { resources: vec![1], rects: vec![Rect { left: -10, top: 0, right: 9000, bottom: 100 }], ..Default::default() }], 1);
        assert_eq!(r.present_shown(e).extent, ash::vk::Extent2D { width: 3840, height: 100 });
        r.present_noted(&[PresentPlane { resources: vec![1], rects: vec![Rect { left: 5, top: 5, right: 5, bottom: 5 }], ..Default::default() }], 1);
        assert_eq!(r.present_shown(e).extent, e);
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
    /// given: the timeline value of the write-backs it needed (renderer/back.rs
    /// `sync_cpu_access`), 0 when none.
    pub(super) fn cpu_sync(&mut self, payload: &[u8]) {
        if payload.len() < 16 {
            self.review.syncs_malformed += 1;
            return;
        }
        let token = frame::rd::u64_at(payload, 0);
        if frame::rd::u64_at(payload, 8) == SYNC_PUBLISHED {
            self.review.syncs_published += 1;
            self.cpu_write_published(token);
            return;
        }
        self.review.syncs_answered += 1;
        let serial = self.sync_cpu_access(payload);
        if let Some(f) = self.on_sync.as_mut() {
            f(token, serial);
        }
    }

    /// A line (with its leading newline) of the review's counters and first examples.
    pub(super) fn review_line(&self) -> String {
        format!(
            "\nxuma-render review: {:?} | write-backs {:?} | room {:?} | first image error: {} | views over written textures {:?} first mismatch: {:?} first not made: {:?} written over written: {:?} | ranges past a window buffer refused {}{}",
            self.review,
            self.back.stats,
            self.room_stats,
            self.first_image_error.as_deref().unwrap_or("none"),
            self.aliases.stats,
            self.aliases.first_mismatch,
            self.aliases.first_not_made,
            self.aliases.written_over_kinds,
            super::LOCATE_PAST_BUFFER.load(std::sync::atomic::Ordering::Relaxed),
            self.coherence_line(),
        )
    }
}
