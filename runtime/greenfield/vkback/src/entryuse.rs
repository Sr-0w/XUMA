//! The use marks of descriptors (pass B, docs/xuma/pass-b.md "Item 4"): which host heap indices
//! the shaders' texel reads used, measured on the GPU.
//!
//! Translated shaders set one bit per host index a sample, gather or load read its descriptor at
//! (boxon-vkshader `emit_mark`, `MATTRACK_SAMPLED_AT`): with the material tracker's level 3
//! (`XUMA_MATTRACK_SPV`) and, since pass B, with direct descriptors (`BOXON_DIRECT_DESC=1`), where
//! the index is a view-table entry's own and no slot write tells the host which textures a frame
//! uses. The bits are taken here once per present, for every consumer (the tracker, the budget):
//! [`EntryUse::taken`] for the present just ended, [`EntryUse::last`] for the present each index
//! was last used at.
//!
//! What the marks are: a measure after the fact. The marks of work still running when they are
//! taken land in the next present's set, and a mark set between the read and the clear of a word
//! is lost for one present (the bits are or-ed by the GPU, read and cleared by the CPU without a
//! lock). So "not marked this present" is no proof of disuse; "not marked for many presents" is
//! the signal, and "marked" is exact.
//!
//! Renderer thread only.

use crate::VulkanBackend;

/// Presents an index must have gone unmarked to count as idle in the periodic line (not a rule
/// of the budget: the count that says what such a rule would see).
pub(crate) const IDLE_PRESENTS: u64 = 120;

#[derive(Default)]
pub(crate) struct EntryUse {
    /// Per host index below the raw twins: the present it was last marked at, plus one (0: never).
    last: Vec<u32>,
    /// The indices marked since the take before the last one (sorted).
    pub(crate) taken: Vec<u32>,
    /// Since the last line: indices marked (summed over presents), of them view-table entries,
    /// of them indices whose descriptor is null (a texel read of nothing).
    window: [u64; 3],
    /// Since the start: presents with a take.
    takes: u64,
}

impl EntryUse {
    /// The present index `index` was last marked at (None: never).
    pub(crate) fn last(&self, index: u32) -> Option<u64> {
        self.last.get(index as usize).copied().filter(|&p| p != 0).map(|p| u64::from(p) - 1)
    }

    /// Records the marks `indices` (sorted) of present `present`.
    fn note(&mut self, present: u64, indices: Vec<u32>) {
        let stamp = (present as u32).wrapping_add(1).max(1);
        if let Some(&most) = indices.last()
            && self.last.len() <= most as usize
        {
            self.last.resize(most as usize + 1, 0);
        }
        for &i in &indices {
            self.last[i as usize] = stamp;
        }
        self.taken = indices;
        self.takes += 1;
    }
}

/// The set bits of `words` as indices, each word cleared as it is read.
///
/// # Safety
/// `words` points to `n` readable and writable u32 (device memory the GPU may or bits into).
pub(crate) unsafe fn take_bits(words: *mut u32, n: usize) -> Vec<u32> {
    let mut out = vec![];
    for w in 0..n {
        // SAFETY: `w < n`, the caller's range.
        let v = unsafe { std::ptr::read_volatile(words.add(w)) };
        if v == 0 {
            continue;
        }
        // SAFETY: as above.
        unsafe { std::ptr::write_volatile(words.add(w), 0) };
        let mut bits = v;
        while bits != 0 {
            out.push(w as u32 * 32 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }
    out
}

impl VulkanBackend {
    /// Whether translations mark their texel reads in this process (`shader::use_marks`).
    pub(crate) fn use_marks_on() -> bool {
        crate::direct_desc() || umem::mattrack::spv()
    }

    /// Once per present, before any consumer: the host indices marked since the last take.
    pub(crate) fn entry_use_take(&mut self, present: u64) {
        if !Self::use_marks_on() {
            return;
        }
        let Some(p) = self.flat_past.as_ref().map(|b| b.ptr) else { return };
        // SAFETY: host-visible and coherent, `FLAT_PAST_BYTES` long (the region is inside it:
        // flatviews.rs's tests); the GPU only ors bits in.
        let indices = unsafe { take_bits(p.add(crate::flatviews::SAMPLED_AT as usize) as *mut u32, (crate::flatviews::SAMPLED_BYTES / 4) as usize) };
        let entries = indices.iter().filter(|&&i| crate::entry_index(i)).count() as u64;
        let null = indices.iter().filter(|&&i| !self.non_null_slots.contains(i)).count() as u64;
        let w = &mut self.entry_use.window;
        *w = [w[0] + indices.len() as u64, w[1] + entries, w[2] + null];
        self.entry_use.note(present, indices);
    }

    /// The periodic line (every 300 presents, with direct descriptors): what the marks say, and
    /// how many view-table entries that show an image went unmarked for [`IDLE_PRESENTS`].
    pub(crate) fn entry_use_line(&mut self, present: u64) -> Option<String> {
        if !crate::direct_desc() || present % 300 != 0 {
            return None;
        }
        let [marked, entries, null] = std::mem::take(&mut self.entry_use.window);
        // Entries that show an image now (`slot_img`: textures filled from title memory), and of
        // them those no texel read used for a while: what a budget rule by use would call idle.
        let (mut showing, mut idle) = (0u64, 0u64);
        let from = crate::VIEWS_AT as usize;
        for (k, &id) in self.slot_img.iter().enumerate().skip(from) {
            if id == 0 || !crate::entry_index(k as u32) {
                continue;
            }
            showing += 1;
            if self.entry_use.last(k as u32).is_none_or(|p| p + IDLE_PRESENTS < present) {
                idle += 1;
            }
        }
        Some(format!(
            "  pass B use marks (texel reads, per host index; sums over the last 300 presents): marked {marked}, of them view-table entries {entries}, read with a null descriptor {null}; entries showing a texture copy now {showing}, of them unmarked for {IDLE_PRESENTS} presents {idle}; takes {}",
            self.entry_use.takes
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_are_taken_once_and_cleared() {
        let mut words = [0u32; 4];
        words[0] = 0b101;
        words[2] = 1 << 31;
        // SAFETY: four words of this test's own.
        let got = unsafe { take_bits(words.as_mut_ptr(), 4) };
        assert_eq!(got, vec![0, 2, 95]);
        assert_eq!(words, [0; 4]);
        // SAFETY: as above.
        assert!(unsafe { take_bits(words.as_mut_ptr(), 4) }.is_empty());
    }

    #[test]
    fn an_index_keeps_the_present_it_was_last_marked_at() {
        let mut u = EntryUse::default();
        assert_eq!(u.last(7), None);
        u.note(0, vec![3, 7]);
        u.note(5, vec![7]);
        assert_eq!((u.last(3), u.last(7), u.last(8), u.last(1 << 20)), (Some(0), Some(5), None, None));
        assert_eq!(u.taken, vec![7]);
    }
}
