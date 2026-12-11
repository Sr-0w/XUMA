//! Work finished in any order, handed on in the title's order.
//!
//! Lists are recorded on workers and finish in any order; the queue must get them in the order
//! the title submitted them. Each item carries its sequence number; [`Reorder::put`] files it and
//! [`Reorder::ready`] hands out the run of consecutive items from the next expected number. A ring
//! indexed by sequence number: O(1) per item, no sorting, no allocation once warm.

use std::collections::VecDeque;

#[derive(Debug)]
pub struct Reorder<T> {
    /// The sequence number of `slots[0]`.
    next: u64,
    slots: VecDeque<Option<T>>,
}

impl<T> Reorder<T> {
    /// Expects `first` first.
    pub fn new(first: u64) -> Self {
        Self { next: first, slots: VecDeque::new() }
    }

    /// Files item `seq`. An item already handed out, or filed twice, is a caller error.
    pub fn put(&mut self, seq: u64, item: T) {
        assert!(seq >= self.next, "item {seq} filed after {} was handed out", self.next);
        let at = (seq - self.next) as usize;
        if self.slots.len() <= at {
            self.slots.resize_with(at + 1, || None);
        }
        assert!(self.slots[at].is_none(), "item {seq} filed twice");
        self.slots[at] = Some(item);
    }

    /// Hands the items ready in order (from the next expected number, without a gap) to `f`.
    pub fn ready(&mut self, mut f: impl FnMut(u64, T)) {
        while let Some(Some(_)) = self.slots.front() {
            if let Some(Some(item)) = self.slots.pop_front() {
                f(self.next, item);
                self.next += 1;
            }
        }
    }

    /// The next sequence number to hand out.
    pub fn next(&self) -> u64 {
        self.next
    }

    /// Items filed and not handed out (waiting for an earlier one).
    pub fn waiting(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hands_out_in_order_whatever_the_order_filed() {
        let mut r = Reorder::new(10);
        let mut out = vec![];
        r.put(12, 'c');
        r.put(11, 'b');
        r.ready(|s, x| out.push((s, x)));
        assert!(out.is_empty(), "10 is missing");
        assert_eq!(r.waiting(), 2);
        r.put(10, 'a');
        r.ready(|s, x| out.push((s, x)));
        assert_eq!(out, [(10, 'a'), (11, 'b'), (12, 'c')]);
        assert_eq!(r.next(), 13);
    }

    #[test]
    #[should_panic(expected = "filed twice")]
    fn an_item_filed_twice_is_an_error() {
        let mut r = Reorder::new(0);
        r.put(1, ());
        r.put(1, ());
    }
}
