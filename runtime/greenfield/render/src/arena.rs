//! Descriptor slots handed out from a fixed range and taken back only after the GPU is done with
//! them.
//!
//! A slot freed while work that reads it may still run goes through a [`RetireQueue`]: it is
//! reused once the timeline passes the value of the last submission that could read it, so a
//! running shader never sees another view at its slot. When it comes back its owner is told
//! (`completed`'s `freed`) and makes it null: a free slot shows nothing, so no descriptor of
//! this range outlives what it showed. Allocation and release are O(1): a free list plus a bump
//! pointer, no bitmap scan.

use crate::retire::RetireQueue;

/// Slots `[base, base + capacity)`.
#[derive(Debug)]
pub struct SlotArena {
    base: u32,
    capacity: u32,
    /// Slots never handed out yet start here (relative to `base`).
    next: u32,
    /// Slots handed back and safe to reuse.
    free: Vec<u32>,
    /// Slots handed back while the GPU may still read them.
    retiring: RetireQueue<u32>,
}

impl SlotArena {
    pub fn new(base: u32, capacity: u32) -> Self {
        Self { base, capacity, next: 0, free: Vec::new(), retiring: RetireQueue::new() }
    }

    /// A free slot, or `None` when every slot is in use or still read by the GPU.
    #[inline]
    pub fn alloc(&mut self) -> Option<u32> {
        if let Some(s) = self.free.pop() {
            return Some(s);
        }
        (self.next < self.capacity).then(|| {
            self.next += 1;
            self.base + self.next - 1
        })
    }

    /// `slot` is no longer named by new work; work up to timeline value `last_use` may read it.
    #[inline]
    pub fn release(&mut self, slot: u32, last_use: u64) {
        debug_assert!(self.contains(slot), "slot {slot} is not of this arena");
        self.retiring.push(last_use, slot);
    }

    /// The GPU completed work up to `completed`: the slots it was the last to read are free,
    /// each told to `freed` first (nothing names it any more: its descriptor is made null).
    #[inline]
    pub fn completed(&mut self, completed: u64, mut freed: impl FnMut(u32)) {
        let free = &mut self.free;
        self.retiring.drain(completed, |s| {
            freed(s);
            free.push(s);
        });
    }

    #[inline]
    pub fn contains(&self, slot: u32) -> bool {
        slot >= self.base && slot - self.base < self.capacity
    }

    /// Slots in use or waiting for the GPU.
    pub fn in_use(&self) -> u32 {
        self.next - self.free.len() as u32
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hands_out_each_slot_once_then_runs_out() {
        let mut a = SlotArena::new(100, 3);
        let s: Vec<_> = (0..3).map(|_| a.alloc().unwrap()).collect();
        assert_eq!(s, [100, 101, 102]);
        assert_eq!(a.alloc(), None);
        assert_eq!(a.in_use(), 3);
    }

    #[test]
    fn a_released_slot_waits_for_the_gpu() {
        let mut a = SlotArena::new(0, 1);
        let s = a.alloc().unwrap();
        a.release(s, 7);
        assert_eq!(a.alloc(), None, "still read by work up to value 7");
        let mut freed = vec![];
        a.completed(6, |s| freed.push(s));
        assert_eq!(a.alloc(), None);
        assert!(freed.is_empty());
        a.completed(7, |s| freed.push(s));
        assert_eq!(freed, [s], "told once, when it comes back");
        assert_eq!(a.alloc(), Some(s));
        a.completed(8, |s| freed.push(s));
        assert_eq!(freed, [s]);
    }
}
