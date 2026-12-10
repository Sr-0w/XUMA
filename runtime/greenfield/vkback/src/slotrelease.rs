//! CONTRACTS.md C11, the slot side's half of the seam with the texture lifecycle: the one place
//! where the slots that show a texture are released when the texture ends or its image changes.
//! Until 2026-12-09 five paths each carried this loop (a superseded placed texture, an image
//! replaced for more levels, a copy dropped as its pages changed, a copy let go with its source,
//! and their variants). The lifecycle calls [`VulkanBackend::slots_release`] at the renderer's
//! stream position, before it retires the image; it writes no slot itself.
//!
//! Owner: the slot side (pass B v2). The body is today's slot path: every index of `img_slots`
//! that shows the texture, a view-table entry's row among them, is nulled.

use crate::VulkanBackend;

/// What becomes of the title's records in the released slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Release {
    /// The record is still right, the image is not: null, and read again from title memory at
    /// the next Execute (`retry_slots`), which makes the texture again.
    Reread,
    /// The record is dead (its texture ended): null until the title writes the slot, or a list
    /// reads the same words again (`superseded`, `Live::stale_words`).
    Await,
    /// The record is right and its texture cannot be made for now (its memory is gone): null,
    /// read again by the slot retries' backoff (`slot_retry`).
    Later,
}

impl VulkanBackend {
    /// The title address of slot `index` of the heap at `heap`, as the retry lists name a slot.
    /// (Pass B v2 gives a view-table entry's own index its virtual slot here.)
    #[inline]
    pub(crate) fn slot_addr(&self, heap: u64, index: u32) -> u64 {
        heap + u64::from(index) * 32
    }

    /// Texture `id` ends or loses its image: every slot that shows it reads null from the next
    /// slot update on, and its record is treated as `how` says. `heap`: the title heap the slots
    /// are named in. `keep`: a slot the caller is writing now (left as it is). The slots released.
    pub(crate) fn slots_release(&mut self, id: u64, how: Release, heap: u64, keep: Option<u32>) -> usize {
        let slots: Vec<u32> = self.img_slots.remove(&id).unwrap_or_default().into_iter().filter(|&s| Some(s) != keep && self.slot_img.get(s as usize) == Some(&id)).collect();
        for &s in &slots {
            self.slot_set(s, None);
            self.write_null_slot(s);
            self.mt_why(s, umem::mattrack::Slot::Dropped as u8);
            let at = self.slot_addr(heap, s);
            match how {
                Release::Reread => {
                    self.uncache.push(at);
                    self.retry_slots.push(at);
                }
                Release::Await => self.superseded.push(at),
                Release::Later => {
                    // Rule 24: the words leave the slot cache when the retry comes (`take_retry_slots` uncaches them).
                    self.slot_retry.clock(self.frame_no);
                    self.slot_retry.failed(at);
                }
            }
        }
        slots.len()
    }
}
