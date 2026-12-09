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

/// Presents a view-table entry must have gone unmarked (and unwritten) for the texture copy it
/// shows to count as idle for the budget (residency.rs). The slot path's rule is "no slot names
/// it and no list of this frame used it": one frame. A mark is after the fact, so the rule by
/// marks waits far longer: a copy evicted and sampled again is read null until it is made again,
/// which is a rule-32 error (`entry_use_take`), not a cost to accept.
pub const IDLE_PRESENTS: u64 = 120;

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
    /// Marks and writes in the order they came: (present, index). An index whose newest stamp
    /// leaves this queue (older than [`IDLE_PRESENTS`]) has gone idle (`gone_idle`).
    recent: std::collections::VecDeque<(u32, u32)>,
    /// View-table entries whose texture copy the budget evicted as idle: host index -> (texture,
    /// the present of the eviction). An index here that is marked was sampled with a null
    /// descriptor.
    pub(crate) evicted: std::collections::HashMap<u32, (u64, u64)>,
    /// Since the start: copies evicted as idle by their entries' marks, and marks of an evicted
    /// entry (a null read: rule 32).
    pub(crate) counts: [u64; 2],
    /// Texture copies an entry of which has gone idle, and since when: the budget's candidates
    /// by use (checked again when it looks: `VulkanBackend::entry_idle`).
    pub(crate) idle_copies: std::collections::HashMap<u64, std::time::Instant>,
}

impl EntryUse {
    /// The present index `index` was last marked at (None: never).
    pub(crate) fn last(&self, index: u32) -> Option<u64> {
        self.last.get(index as usize).copied().filter(|&p| p != 0).map(|p| u64::from(p) - 1)
    }

    /// Records the marks `indices` (sorted) of present `present`.
    fn note(&mut self, present: u64, indices: Vec<u32>) {
        for &i in &indices {
            self.touch(i, present);
        }
        self.taken = indices;
        self.takes += 1;
    }

    /// Index `index` is in use at present `present`: a texel read marked it, or its descriptor
    /// was written (a view just shown counts as used: the frames that will sample it are still
    /// to come).
    pub(crate) fn touch(&mut self, index: u32, present: u64) {
        let stamp = (present as u32).wrapping_add(1).max(1);
        if self.last.len() <= index as usize {
            self.last.resize(index as usize + 1, 0);
        }
        if self.last[index as usize] != stamp {
            self.last[index as usize] = stamp;
            self.recent.push_back((stamp, index));
        }
    }

    /// Whether `index` was neither marked nor written for [`IDLE_PRESENTS`] before `present`.
    pub(crate) fn idle(&self, index: u32, present: u64) -> bool {
        self.last(index).is_none_or(|p| p + IDLE_PRESENTS < present)
    }

    /// The indices that have just gone idle at present `present`: their newest stamp is now
    /// older than [`IDLE_PRESENTS`] (each once, when it happens).
    pub(crate) fn gone_idle(&mut self, present: u64) -> Vec<u32> {
        let mut out = vec![];
        while let Some(&(stamp, index)) = self.recent.front() {
            if u64::from(stamp) - 1 + IDLE_PRESENTS >= present {
                break;
            }
            self.recent.pop_front();
            if self.last.get(index as usize) == Some(&stamp) {
                out.push(index);
            }
        }
        out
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

    /// Test stimulus (tests/direct_contracts.rs): sets host index `index`'s use bit in the
    /// device's buffer, as a translated shader's texel read does on the GPU (`emit_mark`). False
    /// without the buffer.
    #[doc(hidden)]
    pub fn use_mark_as_a_shader(&mut self, index: u32) -> bool {
        let Some(p) = self.flat_past.as_ref().map(|b| b.ptr) else { return false };
        if index >= crate::RAW_TWIN {
            return false;
        }
        // SAFETY: inside the bitmap (`SAMPLED_BYTES` covers every index below the raw twins).
        unsafe {
            let w = (p.add(crate::flatviews::SAMPLED_AT as usize) as *mut u32).add(index as usize / 32);
            std::ptr::write_volatile(w, std::ptr::read_volatile(w) | 1 << (index % 32));
        }
        true
    }

    /// Copies evicted as idle by their entries' marks, texel reads that met such an entry
    /// (rule 32), entries still null from an eviction.
    pub fn entry_use_counts(&self) -> [u64; 3] {
        [self.entry_use.counts[0], self.entry_use.counts[1], self.entry_use.evicted.len() as u64]
    }

    /// Once per present, before any consumer: the host indices marked since the last take.
    pub fn entry_use_take(&mut self, present: u64) {
        self.entry_use_present = present;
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
        // A mark of an entry whose copy the budget evicted as idle: its texel read met a null
        // descriptor. Said aloud (rule 32: the picture of those frames is wrong), and the entry
        // is written again at the next Execute, which makes the copy again.
        if !self.entry_use.evicted.is_empty() {
            for &i in &indices {
                let Some((id, at)) = self.entry_use.evicted.remove(&i) else { continue };
                self.entry_use.counts[1] += 1;
                self.fail("pass B: a texture copy the budget evicted as idle was sampled through its view-table entry (read null until made again)", || {
                    format!("entry index {i} texture {id:#x}, evicted at present {at}, sampled by present {present}")
                });
                if let Some(e) = i.checked_sub(crate::VIEWS_AT) {
                    self.retry_slots.push(crate::VIRT_SLOTS + u64::from(e) * 32);
                }
            }
        }
        // A copy one of whose entries is marked is in use again.
        if !self.entry_use.idle_copies.is_empty() {
            for &i in &indices {
                if let Some(&id) = self.slot_img.get(i as usize).filter(|&&id| id != 0) {
                    self.entry_use.idle_copies.remove(&id);
                }
            }
        }
        self.entry_use.note(present, indices);
        // Entries that have just gone idle: the copies they show may be the budget's to evict
        // now (one of the reserve's inputs: `Reserve::gains`).
        if crate::direct_desc() {
            let mut any = false;
            for i in self.entry_use.gone_idle(present) {
                if !crate::entry_index(i) {
                    continue;
                }
                if let Some(&id) = self.slot_img.get(i as usize).filter(|&&id| id != 0) {
                    self.entry_use.idle_copies.entry(id).or_insert_with(std::time::Instant::now);
                    any = true;
                }
            }
            if any {
                self.reserve.gains += 1;
            }
        }
    }

    /// Whether texture copy `id` is shown only by view-table entries, none of them marked or
    /// written for [`IDLE_PRESENTS`]: idle by the shaders' own account (pass B item 4). A copy a
    /// title slot shows is the slot path's (named until the slot is rewritten).
    pub(crate) fn entry_idle(&self, id: u64) -> bool {
        if !crate::direct_desc() {
            return false;
        }
        let present = self.entry_use_present;
        let mut any = false;
        for &s in self.img_slots.get(&id).map_or(&[][..], |v| v.as_slice()) {
            if self.slot_img.get(s as usize) != Some(&id) {
                continue;
            }
            if !crate::entry_index(s) || !self.entry_use.idle(s, present) {
                return false;
            }
            any = true;
        }
        any
    }

    /// The budget evicts copy `id`, idle by its entries' marks (`entry_idle`): its entries show
    /// nothing from now on (null, with the next submission's slot update: the image retires
    /// behind it), and each is remembered, so that a texel read that still reaches one is said
    /// (`entry_use_take`).
    pub(crate) fn entry_idle_evicted(&mut self, id: u64) {
        let present = self.entry_use_present;
        let slots: Vec<u32> = self.img_slots.get(&id).map_or(vec![], |v| v.iter().copied().filter(|&s| self.slot_img.get(s as usize) == Some(&id)).collect());
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::EntryIdleNulled, slots.len() as u64);
        for s in slots {
            self.slot_reset(s);
            self.write_null_slot(s);
            self.entry_use.evicted.insert(s, (id, present));
        }
        self.stride_zeros_owed();
        self.entry_use.idle_copies.remove(&id);
        self.entry_use.counts[0] += 1;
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
            "  pass B use marks (texel reads, per host index; sums over the last 300 presents): marked {marked}, of them view-table entries {entries}, read with a null descriptor {null}; entries showing a texture copy now {showing}, of them unmarked for {IDLE_PRESENTS} presents {idle}; copies evicted as idle by their entries' marks {} so far, sampled after such an eviction {} (rule 32), entries still null from one {}; takes {}",
            self.entry_use.counts[0],
            self.entry_use.counts[1],
            self.entry_use.evicted.len(),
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

    /// Pass B item 4: an index goes idle once, `IDLE_PRESENTS` after its last mark or write, and
    /// not while it is marked again.
    #[test]
    fn an_index_goes_idle_once_long_after_its_last_use() {
        let mut u = EntryUse::default();
        u.touch(9, 10);
        u.note(12, vec![4, 9]);
        assert!(!u.idle(9, 12 + IDLE_PRESENTS) && u.idle(9, 13 + IDLE_PRESENTS));
        assert!(u.gone_idle(12 + IDLE_PRESENTS).is_empty(), "the stamp of present 10 is not index 9's newest");
        assert_eq!(u.gone_idle(13 + IDLE_PRESENTS), vec![4, 9]);
        assert!(u.gone_idle(500 + IDLE_PRESENTS).is_empty(), "told once");
        // Marked again: in use, and idle again later.
        u.note(600, vec![9]);
        assert!(!u.idle(9, 601));
        assert_eq!(u.gone_idle(601 + IDLE_PRESENTS), vec![9]);
        assert!(u.idle(77, 0), "never marked, never written");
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
