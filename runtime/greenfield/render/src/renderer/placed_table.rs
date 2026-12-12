//! Room in the placed table (the translator's `PLACED_KEYS`): an open-addressing table the
//! translated shaders probe [`PLACED_PROBES`] entries of, from the record's hash.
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
    let first = placed_hash(w0, w1);
    (0..PLACED_PROBES).map(move |p| (first + p) & (PLACED_TABLE_ENTRIES - 1))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Records whose first probe is `first`, found by search.
    fn records_at(first: u32, n: usize) -> Vec<(u32, u32)> {
        (0u32..).map(|i| (i, 0x8000_0000)).filter(|&(a, b)| placed_hash(a, b) == first).take(n).collect()
    }

    #[test]
    fn a_full_window_is_opened_by_moving_an_occupant_within_its_own() {
        let mut table: HashMap<u32, (u32, u32)> = HashMap::new();
        // Four records that hash to entries 100..104 each at its first probe, so the window of a
        // record hashing to 100 is full; the occupant of 101 can move on to 102.. only if free:
        // 102 and 103 are taken, 104 (its last probe) is free.
        for (e, r) in [(100, records_at(100, 1)[0]), (101, records_at(101, 1)[0]), (102, records_at(102, 1)[0]), (103, records_at(103, 1)[0])] {
            table.insert(e, r);
        }
        let new = records_at(100, 2)[1];
        assert!(window(new.0, new.1).all(|e| table.contains_key(&e)));
        let moves = displace(new.0, new.1, |e| table.get(&e).copied()).expect("an occupant can move");
        assert_eq!(moves.len(), 1);
        let (from, to) = moves[0];
        // The first occupant with room in its own window: the one at 101 (100's window is the
        // same full one), to 104.
        assert_eq!((from, to), (101, 104));
        let mover = table[&from];
        assert!(window(mover.0, mover.1).any(|e| e == to), "the mover stays inside its own window");
    }

    #[test]
    fn a_chain_of_moves_opens_a_window_among_full_ones() {
        // Entries 100..107 all taken; only the occupants of 104.. reach the free ones past 106.
        let mut table: HashMap<u32, (u32, u32)> = HashMap::new();
        for e in 100..107 {
            table.insert(e, records_at(e, 1)[0]);
        }
        let new = records_at(100, 2)[1];
        let moves = displace(new.0, new.1, |e| table.get(&e).copied()).expect("a chain frees an entry");
        assert!(moves.len() > 1, "{moves:?}");
        for (from, to) in &moves {
            let r = table.remove(from).expect("the mover is there");
            assert!(window(r.0, r.1).any(|e| e == *to), "every mover stays inside its own window");
            assert!(table.insert(*to, r).is_none(), "it goes to an entry free by then");
        }
        assert!(window(new.0, new.1).any(|e| !table.contains_key(&e)));
    }

    #[test]
    fn no_move_when_every_occupants_window_is_full() {
        let mut table: HashMap<u32, (u32, u32)> = HashMap::new();
        for e in 100..107 {
            table.insert(e, records_at(e.min(103), 8)[(e - 100) as usize]);
        }
        let new = records_at(100, 9)[8];
        assert_eq!(displace(new.0, new.1, |e| table.get(&e).copied()), None);
    }

    #[test]
    fn a_window_wraps_at_the_tables_end() {
        let last = PLACED_TABLE_ENTRIES - 1;
        let r = records_at(last, 1)[0];
        assert_eq!(window(r.0, r.1).collect::<Vec<_>>(), [last, 0, 1, 2]);
    }
}
