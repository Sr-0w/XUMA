//! Things the GPU may still use, kept until the timeline passes the value that last used them.
//!
//! Values are pushed in non-decreasing order (the order work is submitted in), so the queue is a
//! FIFO and draining is a pop from the front: O(1) per item, no search, no sort.

use std::collections::VecDeque;

/// Items waiting for the GPU timeline to reach a value.
#[derive(Debug)]
pub struct RetireQueue<T> {
    items: VecDeque<(u64, T)>,
}

impl<T> Default for RetireQueue<T> {
    fn default() -> Self {
        Self { items: VecDeque::new() }
    }
}

impl<T> RetireQueue<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// `item` is free once the timeline reaches `value`. A value below the last one pushed is
    /// raised to it: an item is never handed back before one pushed earlier.
    #[inline]
    pub fn push(&mut self, value: u64, item: T) {
        let value = self.items.back().map_or(value, |&(last, _)| value.max(last));
        self.items.push_back((value, item));
    }

    /// Hands every item whose value the timeline reached (`completed`) to `f`, oldest first.
    #[inline]
    pub fn drain(&mut self, completed: u64, mut f: impl FnMut(T)) {
        while let Some(&(v, _)) = self.items.front() {
            if v > completed {
                break;
            }
            if let Some((_, item)) = self.items.pop_front() {
                f(item);
            }
        }
    }

    /// The value the last item waits for (`None`: nothing waits): once the timeline reached it,
    /// everything pushed so far is free.
    pub fn newest(&self) -> Option<u64> {
        self.items.back().map(|x| x.0)
    }

    /// `f` on every item whose value is at most `upto` (oldest first), in place.
    pub fn each_upto(&mut self, upto: u64, mut f: impl FnMut(&mut T)) {
        for (v, item) in &mut self.items {
            if *v > upto {
                break;
            }
            f(item);
        }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

/// Things that end in two steps (an image some descriptor may still show).
///
/// 1. When the GPU completed the item's own last use, what still reaches it is cut (`cut`: its
///    descriptors made null). Nothing reached it: it is free at once.
/// 2. Something did: work submitted before the cut may have read the descriptor a moment before
///    it changed, so the item is free once the GPU completed everything submitted by then.
///
/// Work submitted after the cut reads what the cut left, never the item.
#[derive(Debug)]
pub struct TwoStep<T> {
    own: RetireQueue<T>,
    cut: RetireQueue<T>,
}

impl<T> Default for TwoStep<T> {
    fn default() -> Self {
        Self { own: RetireQueue::new(), cut: RetireQueue::new() }
    }
}

impl<T> TwoStep<T> {
    /// `item` ended; work up to timeline value `last_use` may use it.
    #[inline]
    pub fn push(&mut self, last_use: u64, item: T) {
        self.own.push(last_use, item);
    }

    /// The GPU completed `done`, and `submitted` is the last value submitted (`done` may not be
    /// above it). `cut` cuts what still reaches an item and says whether anything did; `free`
    /// gets the items nothing can use any more.
    pub fn drain(&mut self, done: u64, submitted: u64, mut cut: impl FnMut(&mut T) -> bool, mut free: impl FnMut(T)) {
        self.cut.drain(done, &mut free);
        let waiting = &mut self.cut;
        self.own.drain(done, |mut item| {
            if cut(&mut item) && done < submitted {
                waiting.push(submitted, item);
            } else {
                free(item);
            }
        });
    }

    /// The value past which everything pushed so far is free, as far as it is known now (`None`:
    /// nothing waits). An item not cut yet may wait for a later value once it is.
    pub fn newest(&self) -> Option<u64> {
        self.own.newest().max(self.cut.newest())
    }

    /// `f` on every item that only work up to `upto` may use (its own last use, or the cut it
    /// waits behind, at most `upto`): with `upto` the last value submitted, the items only
    /// submitted work may still read.
    pub fn each_upto(&mut self, upto: u64, mut f: impl FnMut(&mut T)) {
        self.cut.each_upto(upto, &mut f);
        self.own.each_upto(upto, &mut f);
    }

    pub fn len(&self) -> usize {
        self.own.len() + self.cut.len()
    }

    pub fn is_empty(&self) -> bool {
        self.own.is_empty() && self.cut.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The items behind submitted work are reached in place, and nothing past it.
    #[test]
    fn the_items_behind_a_value_are_reached_in_place() {
        let mut q = TwoStep::default();
        q.push(1, 10);
        q.push(2, 20);
        q.push(4, 40);
        let mut seen = vec![];
        q.each_upto(2, |x: &mut i32| {
            seen.push(*x);
            *x += 1;
        });
        assert_eq!(seen, [10, 20]);
        let mut out = vec![];
        q.drain(4, 4, |_| false, |x| out.push(x));
        assert_eq!(out, [11, 21, 40]);
    }

    #[test]
    fn drains_in_order_up_to_the_completed_value() {
        let mut q = RetireQueue::new();
        q.push(1, 'a');
        q.push(3, 'b');
        q.push(3, 'c');
        q.push(5, 'd');
        let mut out = vec![];
        q.drain(3, |x| out.push(x));
        assert_eq!(out, ['a', 'b', 'c']);
        assert_eq!(q.len(), 1);
        q.drain(4, |x| out.push(x));
        assert_eq!(out.len(), 3);
        assert_eq!(q.newest(), Some(5));
        q.drain(5, |x| out.push(x));
        assert_eq!(out, ['a', 'b', 'c', 'd']);
        assert!(q.is_empty() && q.newest().is_none());
    }

    #[test]
    fn a_lower_value_never_overtakes_an_earlier_one() {
        let mut q = RetireQueue::new();
        q.push(10, 1);
        q.push(2, 2);
        let mut out = vec![];
        q.drain(5, |x| out.push(x));
        assert!(out.is_empty(), "the second item waits for the first's value");
        q.drain(10, |x| out.push(x));
        assert_eq!(out, [1, 2]);
    }

    /// An image no descriptor shows is free when its own work completed; one still shown is cut
    /// then and kept until the work submitted before the cut completed.
    #[test]
    fn an_item_still_reached_waits_for_the_work_submitted_before_its_cut() {
        let mut q = TwoStep::default();
        // (name, still reached)
        q.push(5, ('a', false));
        q.push(5, ('b', true));
        let (mut cuts, mut freed) = (vec![], vec![]);
        // The GPU at 4: nothing ends, nothing is cut.
        q.drain(4, 9, |x| { cuts.push(x.0); x.1 }, |x| freed.push(x.0));
        assert!(cuts.is_empty() && freed.is_empty());
        // At 5 with 9 submitted: both are looked at once; only the unreached one is free.
        q.drain(5, 9, |x| { cuts.push(x.0); x.1 }, |x| freed.push(x.0));
        assert_eq!((cuts.clone(), freed.clone()), (vec!['a', 'b'], vec!['a']));
        assert_eq!(q.newest(), Some(9));
        // Submissions 6 to 8 may have read the descriptor before it was cut: not yet.
        q.drain(8, 12, |x| { cuts.push(x.0); x.1 }, |x| freed.push(x.0));
        assert_eq!(freed, ['a']);
        // 9 was the last submitted at the cut: free, whatever was submitted since, and not cut again.
        q.drain(9, 12, |x| { cuts.push(x.0); x.1 }, |x| freed.push(x.0));
        assert_eq!((cuts, freed), (vec!['a', 'b'], vec!['a', 'b']));
        assert!(q.is_empty());
    }

    /// With the GPU idle at the cut nothing submitted can have read the descriptor: free at once.
    #[test]
    fn a_cut_with_nothing_in_flight_frees_at_once() {
        let mut q = TwoStep::default();
        q.push(3, true);
        let mut freed = 0;
        q.drain(3, 3, |x| *x, |_| freed += 1);
        assert_eq!(freed, 1);
        assert!(q.is_empty() && q.newest().is_none());
    }
}
