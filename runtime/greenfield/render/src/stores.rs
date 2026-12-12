//! The title's GPU stores into title memory (contract C9.5; docs/xuma/audit/memory.md M9).
//!
//! A program of the title's stores into title memory through root unordered views (an address in
//! a root slot), through unordered buffer views of its descriptor tables, or through an address
//! it computes. Those bytes change on the GPU: every copy made from them (a texture copy of title
//! memory) is filled again from them, and a texture the GPU writes takes the bytes written as
//! newer than its image (C8.7, C9.3: one authority per byte). The translator says, per program,
//! where it stores (the meta's `stores`, [`StoreSet`]); each op of the program names its roots
//! and tables: the builder turns them into title ranges ([`note`]; table records are resolved by
//! the renderer, which holds the view table, [`record_range`]), and the renderer reports them to
//! the derived registry at the op's Execute, as the title's own bytes (`Writer::Title`).
//!
//! Nothing per draw is allocated (the ranges go into the builder's vectors, kept across lists);
//! nothing is read for a program that stores nothing. A program whose translation predates the
//! field, a store through a computed address, and a store the translator could not bound are
//! counted ([`StoreCounts`]), never guessed.

use frame::views::{ResolvedRef, View};

/// Bytes per view descriptor in a title's view heap (the console's CBV/SRV/UAV increment).
pub const DESCRIPTOR_BYTES: u64 = 32;

/// A root unordered view the program stores through: its root slot and, where the translator
/// bounds every store, the bytes from the root address `[lo, hi)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootStore {
    pub slot: u8,
    pub span: Option<(u64, u64)>,
}

/// Unordered views of a descriptor table the program stores through: the table's root slot and
/// the descriptors' bytes from the table's start `[from, to)` (`to` unknown: an index computed at
/// run time, unbounded).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableStore {
    pub slot: u8,
    pub from: u32,
    pub to: Option<u32>,
}

/// Where a program stores (the translator's reflection, C9.5).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoreSet {
    /// The translation says where it stores (false: a translation from before the field).
    pub known: bool,
    pub roots: Vec<RootStore>,
    pub tables: Vec<TableStore>,
    /// A store through an address the program computes or loads (any title memory).
    pub address: bool,
}

impl StoreSet {
    /// A set that stores nothing (a program the translator says has no store).
    pub fn none() -> StoreSet {
        StoreSet { known: true, ..Default::default() }
    }

    /// The meta's `stores`: `{"roots": [[slot, lo, hi], ...], "tables": [[slot, from, to], ...],
    /// "address": bool}`, `lo`/`hi`/`to` null where unbounded. Absent, or the number translations
    /// before the field carried there (a kinds mask, now `store_kinds`): not known.
    pub fn parse(meta: &serde_json::Value) -> Result<StoreSet, String> {
        let Some(s) = meta.get("stores").filter(|s| s.is_object()) else { return Ok(StoreSet::default()) };
        let rows = |key: &str| -> Result<Vec<[Option<u64>; 3]>, String> {
            let mut out = Vec::new();
            for r in s.get(key).and_then(|v| v.as_array()).ok_or_else(|| format!("meta: stores.{key} is not a list"))? {
                let a = r.as_array().filter(|a| a.len() == 3).ok_or_else(|| format!("meta: stores.{key} row {r} is not three numbers"))?;
                out.push([a[0].as_u64(), a[1].as_u64(), a[2].as_u64()]);
            }
            Ok(out)
        };
        let slot = |v: Option<u64>| v.and_then(|v| u8::try_from(v).ok()).ok_or("meta: stores: a root slot past 255 or missing");
        let mut set = StoreSet::none();
        for [s, lo, hi] in rows("roots")? {
            let span = match (lo, hi) {
                (Some(lo), Some(hi)) if lo < hi => Some((lo, hi)),
                (None, None) => None,
                _ => return Err(format!("meta: stores.roots: a span {lo:?}..{hi:?}")),
            };
            set.roots.push(RootStore { slot: slot(s)?, span });
        }
        for [s, from, to] in rows("tables")? {
            let from = from.and_then(|f| u32::try_from(f).ok()).ok_or("meta: stores.tables: no first byte")?;
            let to = to.map(|t| u32::try_from(t).map_err(|_| "meta: stores.tables: an end past 4 GiB")).transpose()?;
            if to.is_some_and(|t| t <= from) {
                return Err(format!("meta: stores.tables: bytes {from}..{to:?}"));
            }
            set.tables.push(TableStore { slot: slot(s)?, from, to });
        }
        set.address = s.get("address").and_then(|v| v.as_bool()).ok_or("meta: stores.address is not a boolean")?;
        Ok(set)
    }

    /// The stores of a pipeline: those of all its stages.
    pub fn union<'a>(sets: impl IntoIterator<Item = &'a StoreSet>) -> StoreSet {
        let mut out = StoreSet::none();
        for s in sets {
            out.known &= s.known;
            out.address |= s.address;
            for r in &s.roots {
                if !out.roots.contains(r) {
                    out.roots.push(*r);
                }
            }
            for t in &s.tables {
                if !out.tables.contains(t) {
                    out.tables.push(*t);
                }
            }
        }
        out
    }

    /// Whether an op of the program may store into title memory.
    #[inline]
    pub fn any(&self) -> bool {
        !self.known || self.address || !self.roots.is_empty() || !self.tables.is_empty()
    }
}

/// What could not be turned into bytes, counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreCounts {
    /// Ops of programs whose stores are reported.
    pub ops: u64,
    /// Ops of a program whose translation does not say where it stores.
    pub unknown: u64,
    /// Root or table stores the translator could not bound.
    pub unbounded: u64,
    /// Ops that store through a computed address.
    pub address: u64,
    /// Table records not read (title memory unreadable) or not resolved to a buffer view.
    pub records_unresolved: u64,
    /// Ops skipped because they store through the same program and addresses as the op before
    /// them in the list (their bytes are noted already).
    pub same_as_last: u64,
    /// The inputs of the last op noted in this list (the builder resets the counts at each list
    /// and resume): its program's set and the root and table addresses it stores through.
    last: u64,
}

impl StoreCounts {
    pub fn add(&mut self, o: &StoreCounts) {
        self.ops += o.ops;
        self.unknown += o.unknown;
        self.unbounded += o.unbounded;
        self.address += o.address;
        self.records_unresolved += o.records_unresolved;
        self.same_as_last += o.same_as_last;
    }
}

/// At an op of a program storing as `set`: the title ranges it stores into through its roots
/// (`root_view(slot)`: the root's address, 0 unset) go to `ranges`; the records of the table
/// descriptors it stores through (`table(slot)`: the table's address; `read`: title memory) go to
/// `records`, resolved by the renderer ([`record_range`]).
pub fn note(set: &StoreSet, root_view: impl Fn(u8) -> u64, table: impl Fn(u8) -> u64, read: impl Fn(u64, &mut [u8]) -> bool, ranges: &mut Vec<(u64, u64)>, records: &mut Vec<[u32; 3]>, counts: &mut StoreCounts) {
    if !set.any() {
        return;
    }
    if !set.known {
        counts.unknown += 1;
        return;
    }
    // The ranges and records an op adds depend on its program and the addresses it stores
    // through, nothing else: the same as the op before, nothing new (the records' words are read
    // once per binding, not once per op).
    let mut key = (set as *const StoreSet as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    for r in &set.roots {
        key = (key ^ root_view(r.slot)).wrapping_mul(0x100_0000_01b3);
    }
    for t in &set.tables {
        key = (key ^ table(t.slot)).wrapping_mul(0x100_0000_01b3);
    }
    if key == counts.last {
        counts.same_as_last += 1;
        return;
    }
    counts.last = key;
    counts.ops += 1;
    if set.address {
        counts.address += 1;
    }
    for r in &set.roots {
        let at = root_view(r.slot);
        match r.span {
            _ if at == 0 => {}
            Some((lo, hi)) => push_merged(ranges, at + lo, hi - lo),
            None => counts.unbounded += 1,
        }
    }
    for t in &set.tables {
        let base = table(t.slot);
        let Some(to) = t.to else {
            counts.unbounded += 1;
            continue;
        };
        if base == 0 {
            continue;
        }
        let first = u64::from(t.from) / DESCRIPTOR_BYTES;
        let end = u64::from(to).div_ceil(DESCRIPTOR_BYTES);
        for k in first..end {
            let mut w = [0u8; 12];
            if !read(base + k * DESCRIPTOR_BYTES, &mut w) {
                counts.records_unresolved += 1;
                continue;
            }
            let words = [0, 1, 2].map(|i| u32::from_le_bytes([w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]]));
            if words != [0; 3] {
                records.push(words);
            }
        }
    }
}

/// The bytes of title memory an unordered buffer view's record names: the buffer's address
/// (`buffer(resource)`) plus its first element, its elements' bytes. `None`: not an unordered
/// buffer view (a texture's view stores into its image, not title memory through this path).
pub fn record_range(r: ResolvedRef<'_>, buffer: impl Fn(u64) -> Option<(u64, u64)>) -> Option<(u64, u64)> {
    let ResolvedRef::Borrowed(View::Unordered { resource, desc: Some(d), .. }) = r else { return None };
    if d[1] != crate::desc::DIM_BUFFER {
        return None;
    }
    let range = crate::desc::buffer(false, d);
    let element = crate::desc::Access::of(d[0], &range)?.element();
    let (address, size) = buffer(*resource)?;
    let start = range.first.checked_mul(element)?;
    let len = range.count.checked_mul(element)?;
    // Held to the buffer (a view past its end stores nothing there).
    let end = start.checked_add(len)?.min(size);
    (end > start).then_some((address + start, end - start))
}

/// Adds `[at, at + len)`, merged with the last range when they meet.
#[inline]
pub fn push_merged(ranges: &mut Vec<(u64, u64)>, at: u64, len: u64) {
    if let Some(last) = ranges.last_mut()
        && at <= last.0 + last.1
        && last.0 <= at + len
    {
        let end = (last.0 + last.1).max(at + len);
        last.0 = last.0.min(at);
        last.1 = end - last.0;
        return;
    }
    ranges.push((at, len));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The translator's own output (vkshader `StoreSet::meta_json`, 9135e19), and the number
    /// earlier translations carried under the same key.
    #[test]
    fn the_translators_stores_are_read_as_it_writes_them() {
        let m: serde_json::Value = serde_json::from_str(r#"{"stage":"CS","stores":{"roots":[[3,null,null]],"tables":[[1,32,64],[2,0,null]],"address":false},"store_kinds":4}"#).unwrap();
        let s = StoreSet::parse(&m).unwrap();
        assert_eq!(s.roots, [RootStore { slot: 3, span: None }]);
        assert_eq!(s.tables, [TableStore { slot: 1, from: 32, to: Some(64) }, TableStore { slot: 2, from: 0, to: None }]);
        assert!(s.known && !s.address);
        let old = StoreSet::parse(&serde_json::from_str(r#"{"stage":"CS","stores":5}"#).unwrap()).unwrap();
        assert!(!old.known && old.any(), "a kinds mask is not a writer set: stores unknown, counted");
    }

    /// Ops of one program through the same addresses read the table once; a new table address
    /// is read again.
    #[test]
    fn an_op_with_the_bindings_of_the_last_reads_nothing() {
        let set = StoreSet { known: true, roots: vec![], tables: vec![TableStore { slot: 1, from: 0, to: Some(32) }], address: false };
        let reads = std::cell::Cell::new(0);
        let read = |_: u64, w: &mut [u8]| {
            reads.set(reads.get() + 1);
            w.fill(1);
            true
        };
        let (mut ranges, mut records, mut counts) = (Vec::new(), Vec::new(), StoreCounts::default());
        for _ in 0..3 {
            note(&set, |_| 0, |_| 0x1000, read, &mut ranges, &mut records, &mut counts);
        }
        assert_eq!((reads.get(), records.len(), counts.ops, counts.same_as_last), (1, 1, 1, 2));
        note(&set, |_| 0, |_| 0x2000, read, &mut ranges, &mut records, &mut counts);
        assert_eq!((reads.get(), records.len(), counts.ops), (2, 2, 2));
        // A new list starts from fresh counts: read again.
        let mut counts = StoreCounts::default();
        note(&set, |_| 0, |_| 0x2000, read, &mut ranges, &mut records, &mut counts);
        assert_eq!(reads.get(), 3);
    }

    #[test]
    fn the_meta_says_where_a_program_stores() {
        let m: serde_json::Value = serde_json::from_str(r#"{"stores":{"roots":[[3,0,256],[4,null,null]],"tables":[[1,64,128],[2,0,null]],"address":true}}"#).unwrap();
        let s = StoreSet::parse(&m).unwrap();
        assert_eq!(s.roots, [RootStore { slot: 3, span: Some((0, 256)) }, RootStore { slot: 4, span: None }]);
        assert_eq!(s.tables, [TableStore { slot: 1, from: 64, to: Some(128) }, TableStore { slot: 2, from: 0, to: None }]);
        assert!(s.known && s.address && s.any());
        let none = StoreSet::parse(&serde_json::from_str(r#"{"stores":{"roots":[],"tables":[],"address":false}}"#).unwrap()).unwrap();
        assert!(none.known && !none.any(), "a program the translator says stores nothing");
        let old = StoreSet::parse(&serde_json::from_str(r#"{"stage":"CS"}"#).unwrap()).unwrap();
        assert!(!old.known && old.any(), "a translation without the field may store anywhere");
        assert!(StoreSet::parse(&serde_json::from_str(r#"{"stores":{"roots":[[1,8,4]],"tables":[],"address":false}}"#).unwrap()).is_err());
        let u = StoreSet::union([&s, &none]);
        assert!(u.known && u.address && u.roots.len() == 2);
        assert!(!StoreSet::union([&s, &old]).known);
    }

    /// C9.5: an op names its stores through its roots (bounded spans at the root's address) and
    /// tables (the records of the descriptors stored through, read where the title keeps them);
    /// what cannot be bounded is counted, never guessed.
    #[test]
    fn an_op_stores_into_its_roots_spans_and_its_tables_records() {
        let set = StoreSet {
            known: true,
            roots: vec![RootStore { slot: 0, span: Some((0x10, 0x30)) }, RootStore { slot: 1, span: None }, RootStore { slot: 5, span: Some((0, 4)) }],
            tables: vec![TableStore { slot: 2, from: 32, to: Some(96) }, TableStore { slot: 3, from: 0, to: None }],
            address: false,
        };
        let root = |s: u8| [0x1000, 0x2000, 0, 0, 0, 0][s as usize];
        let table = |s: u8| if s == 2 { 0x9000 } else { 0x8000 };
        // Descriptors 1 and 2 of the table at 0x9000: a record, and an empty slot.
        let read = |a: u64, out: &mut [u8]| {
            let w: [u32; 3] = if a == 0x9000 + 32 { [frame::views::VIEW_TAG, 7, 1] } else { [0; 3] };
            out.copy_from_slice(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
            true
        };
        let (mut ranges, mut records, mut counts) = (Vec::new(), Vec::new(), StoreCounts::default());
        note(&set, root, table, read, &mut ranges, &mut records, &mut counts);
        assert_eq!(ranges, [(0x1010, 0x20)], "the bounded root's span; the unset root names nothing");
        assert_eq!(records, [[frame::views::VIEW_TAG, 7, 1]]);
        assert_eq!((counts.ops, counts.unbounded, counts.unknown, counts.address, counts.records_unresolved, counts.same_as_last), (1, 2, 0, 0, 0, 0));
        let mut c2 = StoreCounts::default();
        note(&StoreSet::default(), root, table, read, &mut ranges, &mut records, &mut c2);
        assert_eq!(c2.unknown, 1);
        note(&StoreSet::none(), root, table, read, &mut ranges, &mut records, &mut c2);
        assert_eq!((c2.ops, c2.unknown), (0, 1), "a program that stores nothing is not looked at");
    }

    #[test]
    fn an_unordered_buffer_views_record_names_its_elements_bytes() {
        // A structured view (format 0, stride 16) of elements 4..12 of a buffer at 0x10_0000.
        let mut d = [0u32; 10];
        d[1] = crate::desc::DIM_BUFFER;
        d[2] = 4; // FirstElement (low)
        d[4] = 8; // NumElements
        d[5] = 16; // StructureByteStride
        let v = View::Unordered { resource: 9, counter: 0, desc: Some(d) };
        let buffer = |id: u64| (id == 9).then_some((0x10_0000, 0x1000));
        assert_eq!(record_range(ResolvedRef::Borrowed(&v), buffer), Some((0x10_0000 + 64, 128)));
        // Past the buffer's end: held to it.
        d[4] = 1000;
        let v = View::Unordered { resource: 9, counter: 0, desc: Some(d) };
        assert_eq!(record_range(ResolvedRef::Borrowed(&v), buffer), Some((0x10_0000 + 64, 0x1000 - 64)));
        // A texture's unordered view: not title memory through this path.
        d[1] = 4;
        let v = View::Unordered { resource: 9, counter: 0, desc: Some(d) };
        assert_eq!(record_range(ResolvedRef::Borrowed(&v), buffer), None);
    }

    #[test]
    fn ranges_that_meet_are_merged() {
        let mut r = Vec::new();
        push_merged(&mut r, 0x100, 0x10);
        push_merged(&mut r, 0x110, 0x10);
        push_merged(&mut r, 0x108, 0x4);
        push_merged(&mut r, 0x200, 0x10);
        assert_eq!(r, [(0x100, 0x20), (0x200, 0x10)]);
    }
}
