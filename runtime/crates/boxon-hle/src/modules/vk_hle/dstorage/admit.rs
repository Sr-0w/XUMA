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

/// DS-2: the physical footprint of a destination: for each page it writes, the page's identity (the
/// ledger's page number; an address the ledger does not know: `UNTRACKED | page address`) and the
/// bytes written in it. Two destinations overlap when they write a byte of one page, whatever
/// addresses, aliases or page lists name it.
pub(super) type Print = Vec<(u64, u32, u32)>;

/// The key bit of a page the ledger does not know (its virtual address stands for it).
pub(super) const UNTRACKED: u64 = 1 << 63;

pub(super) fn prints_overlap(a: &Print, b: &Print) -> bool {
    a.iter().any(|&(k, lo, hi)| b.iter().any(|&(k2, lo2, hi2)| k == k2 && lo < hi2 && lo2 < hi))
}

/// DS-2: which waiting read of each queue may start, across all queues (`waiting`: per queue, its
/// waiting reads in queue order as (submit sequence, footprint)): the first, in its queue's order,
/// whose footprint overlaps no running read's (any queue) and no read submitted before it that has
/// not started (any queue). Two requests over the same bytes land in submit order.
pub(super) fn startable_across(waiting: &[(u64, Vec<(u64, &Print)>)], running: &[&Print]) -> Vec<(u64, usize)> {
    let mut out = vec![];
    for (lane, reads) in waiting {
        for (i, &(seq, print)) in reads.iter().take(SCAN).enumerate() {
            let earlier_here = reads[..i].iter().any(|&(_, p)| prints_overlap(print, p));
            let earlier_there = waiting.iter().filter(|(l, _)| l != lane).flat_map(|(_, r)| r.iter().take(SCAN)).any(|&(s, p)| s < seq && prints_overlap(print, p));
            if !earlier_here && !earlier_there && !running.iter().any(|p| prints_overlap(print, p)) {
                out.push((*lane, i));
                break;
            }
        }
    }
    out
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

    #[test]
    fn ds2_requests_over_the_same_page_land_in_submit_order_across_queues() {
        // Page 7, bytes 0..100 (queue 1, seq 1) and 50..60 (queue 2, seq 2, an alias of the same page).
        let a: Print = vec![(7, 0, 100)];
        let b: Print = vec![(7, 50, 60)];
        let c: Print = vec![(9, 0, 10)];
        // Both waiting: only the earlier starts; queue 2's read over other bytes may.
        let waiting = vec![(1, vec![(1, &a)]), (2, vec![(2, &b), (3, &c)])];
        assert_eq!(startable_across(&waiting, &[]), vec![(1, 0), (2, 1)]);
        // The earlier one running: the later waits until it is done.
        let waiting = vec![(2, vec![(2, &b)])];
        assert_eq!(startable_across(&waiting, &[&a]), vec![]);
        assert_eq!(startable_across(&waiting, &[]), vec![(2, 0)]);
        // Other bytes of the same page do not wait.
        let d: Print = vec![(7, 100, 200)];
        let waiting = vec![(2, vec![(2, &d)])];
        assert_eq!(startable_across(&waiting, &[&a]), vec![(2, 0)]);
    }
}
