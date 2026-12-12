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

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
