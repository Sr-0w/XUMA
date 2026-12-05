//! Which waiting read of a queue may start (docs/xuma/dstorage-latency.md): M3's order between
//! requests whose address destinations overlap, without the queue's head blocking the reads behind
//! it. Pure: the scheduler (`Lanes::start`) asks, the tests below check the rule.

/// Waiting reads looked at from the head of a queue (a bound on the scan; a queue whose first
/// reads all wait for bytes is rare, and the ones behind them start when these do).
pub(super) const SCAN: usize = 64;

fn overlap(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The first waiting read, in queue order, that may start: one whose address destination
/// (`None`: a page list, not by address) overlaps neither a running read's destination nor an
/// earlier waiting read's. Where destinations overlap the earlier request lands first (the
/// console's order as M3 states it, T8.2); a read over other bytes does not wait behind them.
pub(super) fn next_startable(waiting: impl Iterator<Item = Option<(usize, usize)>>, running: &[(usize, usize)]) -> Option<usize> {
    let mut earlier: Vec<(usize, usize)> = Vec::new();
    for (i, destination) in waiting.take(SCAN).enumerate() {
        let Some(range) = destination else { return Some(i) };
        if !running.iter().any(|&r| overlap(range, r)) && !earlier.iter().any(|&e| overlap(range, e)) {
            return Some(i);
        }
        earlier.push(range);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_head_starts_when_nothing_running_overlaps_it() {
        assert_eq!(next_startable([Some((0, 10)), Some((10, 20))].into_iter(), &[]), Some(0));
        assert_eq!(next_startable([Some((0, 10))].into_iter(), &[(10, 20)]), Some(0), "adjacent is not overlapping");
        assert_eq!(next_startable(std::iter::empty(), &[(0, 1)]), None);
    }

    #[test]
    fn a_read_over_other_bytes_does_not_wait_behind_a_blocked_head() {
        // The head waits for a running read over its bytes; the next one writes elsewhere.
        assert_eq!(next_startable([Some((0, 10)), Some((100, 110))].into_iter(), &[(5, 8)]), Some(1));
        // A page-list request is not by address.
        assert_eq!(next_startable([Some((0, 10)), None].into_iter(), &[(5, 8)]), Some(1));
    }

    #[test]
    fn overlapping_requests_keep_their_queue_order() {
        // The second overlaps the blocked head: it must land after it, so it waits too; the third is free.
        assert_eq!(next_startable([Some((0, 10)), Some((8, 20)), Some((30, 40))].into_iter(), &[(5, 8)]), Some(2));
        // Nothing startable: every waiting read overlaps a running or an earlier one.
        assert_eq!(next_startable([Some((0, 10)), Some((8, 20))].into_iter(), &[(5, 8)]), None);
        // Transitively: the third overlaps the second, which waits behind the head.
        assert_eq!(next_startable([Some((0, 10)), Some((8, 20)), Some((18, 25))].into_iter(), &[(0, 4)]), None);
    }
}
