//! The RT manager's books, without Vulkan: which host structure each console address names, who
//! keeps a structure alive, the top-level table's entries. Pure data, tested alone.
//!
//! **Ownership by counts, not by shared pointers.** A structure ([`Sid`]) lives while any of:
//! * `names`: console addresses name it (a build, or a copy giving a second address the same
//!   structure);
//! * `held`: a live top level may reference it (its instance table);
//! * `last_use`: a submission not yet completed may use it.
//!
//! Each count moves exactly once per event, so two copies of one structure, a copy over its own
//! source, or a forget after a copy all balance; a structure is destroyed once all three are
//! clear ([`Book::collect`]).
//!
//! **What a top level keeps.** At its build the GPU resolves its instances against a snapshot
//! of every bottom level (the instance table): the top level holds the snapshot until the build
//! completed, then only the bottom levels its instances named (read back from the build's bitmap,
//! [`Book::narrow`]); the snapshot itself holds every bottom level in it while any top level
//! built from it is not narrowed yet, or while it is the current one.
//!
//! **Top-level table entries.** An entry is a console address's slot in the hash table lifted
//! queries probe (all probes, no early stop: freeing a slot breaks no chain). A forgotten top
//! level's entry is pointed at the empty top level in command order; the entry is free again once
//! the GPU passed that point, and only then ([`Book::collect`]).

use std::collections::HashMap;

pub type Sid = u32;

/// What a top level keeps alive.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Keeps {
    None,
    /// Until its build completed: the snapshot it was built from.
    Snapshot(u32),
    /// After: the bottom levels its instances named.
    Named(Vec<Sid>),
}

#[derive(Clone, Debug)]
pub struct Slot {
    pub top: bool,
    pub names: u32,
    pub held: u32,
    pub last_use: u64,
    pub keeps: Keeps,
    /// The submission that builds it (its compacted size and narrowing are read once done).
    pub built: u64,
}

#[derive(Clone, Debug)]
pub struct Snapshot {
    /// Rows: (console address, structure), sorted by address (aliases included).
    pub rows: Vec<(u64, Sid)>,
    /// Each structure once (what the snapshot holds).
    uniq: Vec<Sid>,
    /// Top levels built from it and not narrowed yet.
    refs: u32,
    /// The book's version it was made at (the current snapshot while it matches).
    pub version: u64,
    pub last_use: u64,
}

/// What [`Book::collect`] lets go.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Released {
    pub structures: Vec<Sid>,
    pub snapshots: Vec<u32>,
    /// Entries free again: their keys are cleared.
    pub entries: Vec<u32>,
}

#[derive(Default)]
pub struct Book {
    slots: Vec<Option<Slot>>,
    free: Vec<Sid>,
    pub map: HashMap<u64, Sid>,
    snapshots: HashMap<u32, Snapshot>,
    next_snapshot: u32,
    current: Option<u32>,
    /// Bumped by every change of which bottom level an address names.
    pub version: u64,
    /// Top-level entries: by console address; taken; released at a submission's value.
    entries: HashMap<u64, u32>,
    taken: Vec<bool>,
    releases: Vec<(u64, u32, u64)>,
    /// Structures no address names any more, waiting for their counts.
    graves: Vec<Sid>,
}

impl Book {
    pub fn new(entries: usize) -> Book {
        let mut taken = vec![false; entries];
        if let Some(t) = taken.first_mut() {
            *t = true;
        }
        Book { taken, version: 1, ..Default::default() }
    }

    pub fn slot(&self, s: Sid) -> &Slot {
        self.slots[s as usize].as_ref().expect("a live structure")
    }

    fn slot_mut(&mut self, s: Sid) -> &mut Slot {
        self.slots[s as usize].as_mut().expect("a live structure")
    }

    pub fn is_live(&self, s: Sid) -> bool {
        self.slots.get(s as usize).is_some_and(Option::is_some)
    }

    pub fn live_ids(&self) -> Vec<Sid> {
        self.slots.iter().enumerate().filter(|(_, x)| x.is_some()).map(|(i, _)| i as Sid).collect()
    }

    pub fn live(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// A new structure, named by nobody yet (a build being prepared).
    pub fn create(&mut self, top: bool, value: u64) -> Sid {
        let slot = Slot { top, names: 0, held: 0, last_use: value, keeps: Keeps::None, built: value };
        match self.free.pop() {
            Some(s) => {
                self.slots[s as usize] = Some(slot);
                s
            }
            None => {
                self.slots.push(Some(slot));
                (self.slots.len() - 1) as Sid
            }
        }
    }

    /// A prepared structure no address will name (its build failed): let go at once, it was
    /// never recorded.
    pub fn discard(&mut self, s: Sid) {
        if let Some(Keeps::Snapshot(k)) = self.slots[s as usize].as_ref().map(|x| x.keeps.clone()) {
            if let Some(snap) = self.snapshots.get_mut(&k) {
                snap.refs -= 1;
            }
        }
        self.slots[s as usize] = None;
        self.free.push(s);
    }

    /// `dest` names `s` from submission `value` on; the structure it named before, if any, is
    /// let go of that name.
    pub fn name(&mut self, dest: u64, s: Sid, value: u64) {
        let old = self.map.insert(dest, s);
        if old == Some(s) {
            return;
        }
        let sl = self.slot_mut(s);
        sl.names += 1;
        sl.last_use = sl.last_use.max(value);
        let top = sl.top;
        if let Some(o) = old {
            self.unname(o, value);
            if self.slot(o).top != top {
                self.version += 1;
            }
        }
        if !top {
            self.version += 1;
        }
    }

    fn unname(&mut self, s: Sid, value: u64) {
        let sl = self.slot_mut(s);
        sl.names -= 1;
        sl.last_use = sl.last_use.max(value);
        if sl.names == 0 {
            self.graves.push(s);
        }
    }

    /// Structure `s` is built again in place by submission `value` (an update into itself): what
    /// reads its build (size queries, narrowing) waits for that submission.
    pub fn rebuilt(&mut self, s: Sid, value: u64) {
        let sl = self.slot_mut(s);
        sl.built = value;
        sl.last_use = sl.last_use.max(value);
    }

    /// Submission `value` reads structure `s` (an update's source): it lives until that completed.
    pub fn used(&mut self, s: Sid, value: u64) {
        let sl = self.slot_mut(s);
        sl.last_use = sl.last_use.max(value);
    }

    /// `dest` names nothing from submission `value` on. Returns the top-level entry to point at
    /// the empty top level now, when `dest` named a top level.
    pub fn forget(&mut self, dest: u64, value: u64) -> Option<u32> {
        let s = self.map.remove(&dest)?;
        let top = self.slot(s).top;
        self.unname(s, value);
        if !top {
            self.version += 1;
            return None;
        }
        let e = *self.entries.get(&dest)?;
        self.releases.push((value, e, dest));
        Some(e)
    }

    /// The structure `dest` names.
    pub fn named(&self, dest: u64) -> Option<Sid> {
        self.map.get(&dest).copied()
    }

    /// Every bottom level by address, with `aliases(s)` giving other addresses that show
    /// structure `s` whole; the current snapshot when nothing changed since it was made.
    pub fn snapshot(&mut self, value: u64, aliases: impl Fn(u64, Sid) -> Vec<u64>) -> (u32, bool) {
        if let Some(c) = self.current.filter(|c| self.snapshots[c].version == self.version) {
            self.snapshots.get_mut(&c).unwrap().last_use = value;
            return (c, false);
        }
        let mut rows: Vec<(u64, Sid)> = Vec::new();
        for (&a, &s) in &self.map {
            if !self.slot(s).top {
                rows.push((a, s));
                rows.extend(aliases(a, s).into_iter().map(|o| (o, s)));
            }
        }
        rows.sort_unstable();
        rows.dedup_by_key(|r| r.0);
        let mut uniq: Vec<Sid> = rows.iter().map(|r| r.1).collect();
        uniq.sort_unstable();
        uniq.dedup();
        for &s in &uniq {
            self.slot_mut(s).held += 1;
        }
        let k = self.next_snapshot;
        self.next_snapshot += 1;
        self.snapshots.insert(k, Snapshot { rows, uniq, refs: 0, version: self.version, last_use: value });
        self.current = Some(k);
        (k, true)
    }

    pub fn snapshot_rows(&self, k: u32) -> &[(u64, Sid)] {
        &self.snapshots[&k].rows
    }

    /// Top level `t` built from snapshot `k`: it keeps the snapshot until narrowed.
    pub fn built_from(&mut self, t: Sid, k: u32) {
        self.snapshots.get_mut(&k).unwrap().refs += 1;
        self.slot_mut(t).keeps = Keeps::Snapshot(k);
    }

    /// Top level `t`'s build completed and its instances named these rows of its snapshot: it
    /// keeps those bottom levels only.
    pub fn narrow(&mut self, t: Sid, named_rows: &[u32]) {
        let Keeps::Snapshot(k) = self.slot(t).keeps.clone() else { return };
        let snap = &self.snapshots[&k];
        let mut named: Vec<Sid> = named_rows.iter().filter_map(|&r| snap.rows.get(r as usize).map(|x| x.1)).collect();
        named.sort_unstable();
        named.dedup();
        for &s in &named {
            self.slot_mut(s).held += 1;
        }
        self.snapshots.get_mut(&k).unwrap().refs -= 1;
        self.slot_mut(t).keeps = Keeps::Named(named);
    }

    /// The top levels still keeping a snapshot whose build completed by `done` (to narrow).
    pub fn to_narrow(&self, done: u64) -> Vec<Sid> {
        self.slots.iter().enumerate().filter_map(|(i, s)| s.as_ref().filter(|s| s.top && s.built <= done && matches!(s.keeps, Keeps::Snapshot(_))).map(|_| i as Sid)).collect()
    }

    /// The top-level entry of `dest` (assigned once while it is in use): `(entry, new)`, a new
    /// entry's key to write; `None` when every probe is taken.
    pub fn entry(&mut self, dest: u64, probes: impl Iterator<Item = u32>) -> Option<(u32, bool)> {
        if let Some(&e) = self.entries.get(&dest) {
            // In use again before its release: kept.
            self.releases.retain(|r| r.2 != dest);
            return Some((e, false));
        }
        for e in probes {
            if !self.taken[e as usize] {
                self.taken[e as usize] = true;
                self.entries.insert(dest, e);
                return Some((e, true));
            }
        }
        None
    }

    /// The GPU completed `done`: what no work and no count holds any more.
    pub fn collect(&mut self, done: u64) -> Released {
        let mut out = Released::default();
        // Entries whose empty-top-level publication completed (and still unused).
        let mut i = 0;
        while i < self.releases.len() {
            let (v, e, dest) = self.releases[i];
            if v <= done && !self.map.get(&dest).is_some_and(|&s| self.slot(s).top) {
                self.releases.swap_remove(i);
                self.entries.remove(&dest);
                self.taken[e as usize] = false;
                out.entries.push(e);
            } else {
                i += 1;
            }
        }
        loop {
            let mut moved = false;
            // Snapshots: not current, no top level to narrow, last read completed.
            let dead: Vec<u32> = self.snapshots.iter().filter(|(k, s)| Some(**k) != self.current.filter(|_| s.version == self.version) && s.refs == 0 && s.last_use <= done).map(|(k, _)| *k).collect();
            for k in dead {
                let s = self.snapshots.remove(&k).unwrap();
                for x in s.uniq {
                    self.slot_mut(x).held -= 1;
                    if self.slot(x).names == 0 && !self.graves.contains(&x) {
                        self.graves.push(x);
                    }
                }
                if self.current == Some(k) {
                    self.current = None;
                }
                out.snapshots.push(k);
                moved = true;
            }
            let mut j = 0;
            while j < self.graves.len() {
                let s = self.graves[j];
                let sl = self.slot(s);
                if sl.names == 0 && sl.held == 0 && sl.last_use <= done && !matches!(sl.keeps, Keeps::Snapshot(_)) {
                    self.graves.swap_remove(j);
                    let keeps = std::mem::replace(&mut self.slot_mut(s).keeps, Keeps::None);
                    if let Keeps::Named(v) = keeps {
                        for x in v {
                            self.slot_mut(x).held -= 1;
                            if self.slot(x).names == 0 && !self.graves.contains(&x) {
                                self.graves.push(x);
                            }
                        }
                    }
                    self.slots[s as usize] = None;
                    self.free.push(s);
                    out.structures.push(s);
                    moved = true;
                } else {
                    j += 1;
                }
            }
            if !moved {
                break;
            }
        }
        out
    }

    /// The counts recomputed from what holds them, against the stored ones: every difference
    /// (structure, what, stored, recomputed), and references to structures no longer alive.
    pub fn audit(&self) -> Vec<String> {
        let mut out = Vec::new();
        let n = self.slots.len();
        let (mut names, mut held) = (vec![0u32; n], vec![0u32; n]);
        let alive = |s: Sid| self.slots.get(s as usize).is_some_and(Option::is_some);
        for (&a, &s) in &self.map {
            if !alive(s) {
                out.push(format!("address {a:#x} names dead structure {s}"));
                continue;
            }
            names[s as usize] += 1;
        }
        for (k, snap) in &self.snapshots {
            for &s in &snap.uniq {
                if !alive(s) {
                    out.push(format!("snapshot {k} holds dead structure {s}"));
                    continue;
                }
                held[s as usize] += 1;
            }
        }
        for (i, sl) in self.slots.iter().enumerate() {
            let Some(sl) = sl else { continue };
            match &sl.keeps {
                Keeps::Named(v) => {
                    for &x in v {
                        if !alive(x) {
                            out.push(format!("top level {i} keeps dead structure {x}"));
                            continue;
                        }
                        held[x as usize] += 1;
                    }
                }
                Keeps::Snapshot(k) if !self.snapshots.contains_key(k) => out.push(format!("top level {i} keeps released snapshot {k}")),
                _ => {}
            }
        }
        for (i, sl) in self.slots.iter().enumerate() {
            let Some(sl) = sl else { continue };
            if sl.names != names[i] {
                out.push(format!("structure {i}: names {} stored, {} counted", sl.names, names[i]));
            }
            if sl.held != held[i] {
                out.push(format!("structure {i}: held {} stored, {} counted", sl.held, held[i]));
            }
        }
        for &g in &self.graves {
            if !alive(g) {
                out.push(format!("grave of dead structure {g}"));
            }
        }
        out
    }

    /// Every address naming `from` names `to` instead (a compacted copy took its place).
    pub fn replace(&mut self, from: Sid, to: Sid, value: u64) {
        let dests: Vec<u64> = self.map.iter().filter(|(_, s)| **s == from).map(|(d, _)| *d).collect();
        for d in dests {
            self.name(d, to, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probes(e: u32) -> impl Iterator<Item = u32> {
        (0..8).map(move |k| 1 + (e + k) % 4095)
    }

    #[test]
    fn copies_balance_their_names_and_the_structure_goes_once() {
        let mut b = Book::new(4096);
        let s = b.create(false, 1);
        b.name(0x1000, s, 1);
        // Two copies of it, then one over its own source.
        b.name(0x2000, s, 2);
        b.name(0x3000, s, 2);
        b.name(0x1000, s, 3);
        assert_eq!(b.slot(s).names, 3);
        b.forget(0x1000, 4);
        b.forget(0x2000, 4);
        assert!(b.collect(10).structures.is_empty(), "one address still names it");
        b.forget(0x3000, 5);
        assert!(b.collect(4).structures.is_empty(), "submission 5 may still use it");
        assert_eq!(b.collect(5).structures, vec![s]);
        assert_eq!(b.live(), 0);
        assert!(b.collect(100).structures.is_empty(), "let go exactly once");
    }

    #[test]
    fn a_top_level_keeps_its_snapshot_then_only_the_bottom_levels_it_named() {
        let mut b = Book::new(4096);
        let (x, y) = (b.create(false, 1), b.create(false, 1));
        b.name(0xa000, x, 1);
        b.name(0xb000, y, 1);
        let (k, fresh) = b.snapshot(2, |_, _| vec![]);
        assert!(fresh);
        let t = b.create(true, 2);
        b.built_from(t, k);
        b.name(0x7000, t, 2);
        // The title rebuilds both bottom levels elsewhere; the old ones are only held now.
        let (x2, y2) = (b.create(false, 3), b.create(false, 3));
        b.name(0xa000, x2, 3);
        b.name(0xb000, y2, 3);
        assert!(b.collect(3).structures.is_empty(), "the snapshot still holds x and y");
        // The top level's build completed: its instances named row 0 only (x).
        assert_eq!(b.to_narrow(2), vec![t]);
        b.narrow(t, &[0]);
        let r = b.collect(3);
        assert_eq!(r.structures, vec![y], "y named by nothing: only x is kept");
        assert_eq!(r.snapshots, vec![k]);
        // The top level forgotten: x goes with it.
        b.forget(0x7000, 4);
        let mut gone = b.collect(4).structures;
        gone.sort_unstable();
        assert_eq!(gone, vec![x.min(t), x.max(t)]);
    }

    #[test]
    fn a_discarded_build_leaves_nothing_named() {
        let mut b = Book::new(4096);
        let old = b.create(false, 1);
        b.name(0xa000, old, 1);
        let v = b.version;
        let s = b.create(false, 2);
        b.discard(s);
        assert_eq!(b.named(0xa000), Some(old));
        assert_eq!(b.version, v);
        assert_eq!(b.live(), 1);
    }

    #[test]
    fn a_top_level_entry_is_free_again_only_after_its_release_completed() {
        let mut b = Book::new(4096);
        let t = b.create(true, 1);
        let (e, new) = b.entry(0x7000, probes(10)).unwrap();
        assert!(new);
        b.name(0x7000, t, 1);
        assert_eq!(b.forget(0x7000, 5), Some(e));
        assert!(b.collect(4).entries.is_empty(), "work up to 5 may still look it up");
        // Another top level takes the address again before the release: the entry stays.
        let t2 = b.create(true, 5);
        assert_eq!(b.entry(0x7000, probes(10)), Some((e, false)));
        b.name(0x7000, t2, 5);
        assert!(b.collect(10).entries.is_empty());
        assert_eq!(b.forget(0x7000, 11), Some(e));
        assert_eq!(b.collect(11).entries, vec![e]);
        // Free for another address now.
        assert_eq!(b.entry(0x9000, probes(10)), Some((e, true)));
    }

    #[test]
    fn a_full_probe_window_is_refused_not_overwritten() {
        let mut b = Book::new(16);
        for d in 0..8u64 {
            assert!(b.entry(d << 20, (1..9u32).map(|e| e)).is_some());
        }
        assert_eq!(b.entry(9 << 20, (1..9u32).map(|e| e)), None);
    }

    #[test]
    fn the_audit_finds_nothing_after_every_test_sequence() {
        let mut b = Book::new(4096);
        let x = b.create(false, 1);
        b.name(0xa000, x, 1);
        b.name(0xb000, x, 1);
        let (k, _) = b.snapshot(2, |_, _| vec![0xc000]);
        let t = b.create(true, 2);
        b.built_from(t, k);
        b.name(0x7000, t, 2);
        let c = b.create(false, 3);
        b.replace(x, c, 3);
        assert_eq!(b.audit(), Vec::<String>::new());
        b.narrow(t, &[0, 1]);
        b.collect(3);
        assert_eq!(b.audit(), Vec::<String>::new());
        b.forget(0x7000, 4);
        b.collect(4);
        assert_eq!(b.audit(), Vec::<String>::new());
    }

    #[test]
    fn a_compacted_copy_takes_every_address_of_the_original() {
        let mut b = Book::new(4096);
        let s = b.create(false, 1);
        b.name(0xa000, s, 1);
        b.name(0xc000, s, 1);
        let c = b.create(false, 3);
        b.replace(s, c, 3);
        assert_eq!(b.named(0xa000), Some(c));
        assert_eq!(b.named(0xc000), Some(c));
        assert_eq!(b.slot(c).names, 2);
        assert_eq!(b.collect(3).structures, vec![s]);
    }
}
