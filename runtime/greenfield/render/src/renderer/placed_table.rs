//! Room in the placed table (the translator's `PLACED_KEYS`): an open-addressing table the
//! translated shaders probe [`PLACED_PROBES`] scattered entries of, from the record's hash.
//!
//! A record whose whole probe window is taken could not enter the table and read null (20
//! records in xr54, rule 32). The window of each occupant is its own: one of them can usually
//! move to another free entry of its window and leave its place. The shaders find a record at
//! any entry of its window, so a move changes nothing they read; the mover is written at its new
//! entry before its old one is given to the new record, so work in flight finds it at one of
//! the two.

use vkshader::emit::{placed_hash, PLACED_PROBES, PLACED_TABLE_ENTRIES};

/// The entries a record's lookup probes, in order.
pub(super) fn window(w0: u32, w1: u32) -> impl Iterator<Item = u32> {
    let (first, step) = placed_hash(w0, w1);
    (0..PLACED_PROBES).map(move |p| first.wrapping_add(p * step) & (PLACED_TABLE_ENTRIES - 1))
}

/// The occupants a search for room looks at before it gives up.
const SEARCH: usize = 256;

/// For a record `(w0, w1)` whose window is all taken: the moves that free one of its entries, as
/// (the entry an occupant leaves, the entry it moves to), in the order to make them: each goes to
/// an entry free by then. The shortest chain (breadth first): with neighbours' windows full too,
/// an occupant takes the place of one that moves further on (xr61: 24 records found no room by
/// one move in a table two thirds empty). `taken` gives the record at an entry. `None`: no chain
/// within [`SEARCH`] occupants.
pub(super) fn displace(w0: u32, w1: u32, taken: impl Fn(u32) -> Option<(u32, u32)>) -> Option<Vec<(u32, u32)>> {
    // (entry, the index of the occupant that would move onto it: none for the record's window)
    let mut seen: Vec<(u32, Option<usize>)> = window(w0, w1).map(|e| (e, None)).collect();
    let mut at = 0;
    while at < seen.len() && at < SEARCH {
        let (o0, o1) = taken(seen[at].0)?;
        for e in window(o0, o1) {
            if taken(e).is_none() {
                let mut moves = vec![(seen[at].0, e)];
                let mut k = at;
                while let Some(up) = seen[k].1 {
                    moves.push((seen[up].0, seen[k].0));
                    k = up;
                }
                return Some(moves);
            }
            if !seen.iter().any(|s| s.0 == e) {
                seen.push((e, Some(at)));
            }
        }
        at += 1;
    }
    None
}

/// Records that left the placed table but whose rows stay until the GPU passed the work that may
/// probe them (C9.4: an op reads the table as it was at its queue position). Work submitted
/// before the end, and the submission being built, may still look the record up; the row
/// (and the descriptor it names) stay until the timeline passes that submission, then the row
/// is emptied if no one took the entry since.
#[derive(Default)]
pub(super) struct Leaving {
    /// (timeline value after which no work reads the row, entry, record).
    rows: std::collections::VecDeque<(u64, u32, (u32, u32))>,
}

impl Leaving {
    /// Record `r` left the table at entry `e`; work up to timeline value `last_use` may read it.
    pub(super) fn push(&mut self, last_use: u64, e: u32, r: (u32, u32)) {
        self.rows.push_back((last_use, e, r));
    }

    /// Whether record `r` is leaving (its row kept for work in flight). The tests' view only.
    #[cfg(test)]
    pub(super) fn is_leaving(&self, r: (u32, u32)) -> bool {
        self.rows.iter().any(|x| x.2 == r)
    }

    /// A leaving record's row moved from entry `from` to `to` (placed_table `displace`).
    pub(super) fn moved(&mut self, r: (u32, u32), from: u32, to: u32) {
        for x in self.rows.iter_mut().filter(|x| x.2 == r && x.1 == from) {
            x.1 = to;
        }
    }

    /// The rows the GPU is done with at timeline value `done`: (entry, record), to empty where
    /// the entry still holds that record.
    pub(super) fn completed(&mut self, done: u64, mut empty: impl FnMut(u32, (u32, u32))) {
        while self.rows.front().is_some_and(|x| x.0 <= done) {
            let (_, e, r) = self.rows.pop_front().expect("checked");
            empty(e, r);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Puts `r` in `table` as the renderer does; false when no chain of moves makes room.
    fn put(table: &mut HashMap<u32, (u32, u32)>, r: (u32, u32)) -> bool {
        let free = window(r.0, r.1).find(|e| !table.contains_key(e));
        let e = match free {
            Some(e) => e,
            None => {
                let Some(moves) = displace(r.0, r.1, |e| table.get(&e).copied()) else { return false };
                for &(from, to) in &moves {
                    let m = table.remove(&from).expect("the mover is there");
                    assert!(window(m.0, m.1).any(|e| e == to), "a mover stays inside its own window");
                    assert!(table.insert(to, m).is_none(), "it goes to an entry free by then");
                }
                moves[moves.len() - 1].0
            }
        };
        assert!(window(r.0, r.1).any(|w| w == e));
        assert!(table.insert(e, r).is_none());
        true
    }

    #[test]
    fn a_table_four_fifths_full_takes_every_record() {
        // Records as a streaming title makes them: runs of page-aligned addresses, few shapes.
        let mut table = HashMap::new();
        let mut all = std::collections::HashSet::new();
        let mut x = 0x1234_5678u32;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        while all.len() < PLACED_TABLE_ENTRIES as usize * 4 / 5 {
            let (base, shape, step) = (next() & !0xfff, next() % 400, [0x1000, 0x6000, 0x1_0000, 0x2_c000][next() as usize % 4]);
            for i in 0..1 + next() % 100 {
                let r = (base.wrapping_add(i * step), 0x8000_0000 | shape << 8 | 0xc);
                if all.insert(r) {
                    assert!(put(&mut table, r), "record {:#x} {:#x} at {} records", r.0, r.1, all.len());
                }
            }
        }
        for r in &all {
            assert_eq!(window(r.0, r.1).filter(|e| table.get(e) == Some(r)).count(), 1, "a lookup finds its record, once");
        }
    }

    #[test]
    fn a_window_stays_in_the_table_and_its_entries_differ() {
        for i in 0..10_000u32 {
            let w: Vec<u32> = window(i << 12, 0x8000_0000 | i).collect();
            assert!(w.iter().all(|&e| e < PLACED_TABLE_ENTRIES));
            assert!((0..w.len()).all(|a| (a + 1..w.len()).all(|b| w[a] != w[b])), "{w:?}");
        }
    }

    /// A leaving row is emptied only once the GPU passed its last reader, and follows a move.
    #[test]
    fn a_leaving_row_stays_until_its_readers_completed() {
        let mut l = Leaving::default();
        l.push(10, 5, (1, 2));
        l.push(11, 6, (3, 4));
        assert!(l.is_leaving((1, 2)) && !l.is_leaving((9, 9)));
        l.moved((3, 4), 6, 8);
        let mut out = Vec::new();
        l.completed(9, |e, r| out.push((e, r)));
        assert!(out.is_empty(), "work up to 10 may still probe it");
        l.completed(10, |e, r| out.push((e, r)));
        assert_eq!(out, [(5, (1, 2))]);
        l.completed(11, |e, r| out.push((e, r)));
        assert_eq!(out, [(5, (1, 2)), (8, (3, 4))]);
        assert!(!l.is_leaving((3, 4)));
    }
}
