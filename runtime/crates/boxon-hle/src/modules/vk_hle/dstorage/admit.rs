//! Which waiting read of a queue may start (docs/xuma/dstorage-latency.md): M3's order between
//! requests whose address destinations overlap, without the queue's head blocking the reads behind
//! it. Pure: the scheduler (`Lanes::start`) asks, the tests below check the rule.

/// Waiting reads looked at from the head of a queue (a bound on the scan; a queue whose first
/// reads all wait for bytes is rare, and the ones behind them start when these do).
pub(super) const SCAN: usize = 64;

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
    fn overlapping_requests_keep_their_queue_order() {
        // Bytes of one page (page 1): the head waits for a running read over (5, 8).
        let p = |a: u32, b: u32| -> Print { vec![(1, a, b)] };
        let (running, head) = (p(5, 8), p(0, 10));
        // The second overlaps the blocked head: it must land after it, so it waits too; the third is free.
        let (second, third) = (p(8, 20), p(30, 40));
        let waiting = vec![(1, vec![(1, &head), (2, &second), (3, &third)])];
        assert_eq!(startable_across(&waiting, &[&running]), vec![(1, 2)]);
        // Nothing startable: every waiting read overlaps a running or an earlier one.
        let waiting = vec![(1, vec![(1, &head), (2, &second)])];
        assert_eq!(startable_across(&waiting, &[&running]), vec![]);
        // Transitively: the third overlaps the second, which waits behind the head.
        let (running, third) = (p(0, 4), p(18, 25));
        let waiting = vec![(1, vec![(1, &head), (2, &second), (3, &third)])];
        assert_eq!(startable_across(&waiting, &[&running]), vec![]);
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
