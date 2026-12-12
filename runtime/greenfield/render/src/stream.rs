//! The title's event stream sorted for the render core.
//!
//! Events come in batches: `[kind u8][seq u64][len u32][payload]` each (vicrec). The title records
//! its lists on its own threads, so list calls of many lists arrive interleaved with everything
//! else. The intake keeps one recording per list: its calls (entry, sequence, a range of its
//! byte arena for the arguments) and the target records its calls read (the 40-byte records the
//! PE side sends right before the call that reads them). Everything that is not a list call is
//! handed on in stream order as an [`Item`]; an Execute hands the recordings of its lists, closed
//! at that point of the stream.
//!
//! Slot reads (12-byte records, `SLOTS` events) are not used: the shaders read the title's records
//! themselves. Recordings are reused (their vectors keep their capacity): a list recorded again
//! after its reset allocates nothing once warm.

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::ops::Range;

use frame::views::TargetRecord;
use vicrec::event::{CALL, CREATE, GONE, MEMORY, WRITTEN};
use vicrec::Entry;

use crate::views::Fx;

/// The first entry that is not a list call (Execute and the queue calls, creations, views).
const LIST_CALLS_END: u16 = 100;

/// One call of a list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rec {
    pub entry: u16,
    pub seq: u64,
    pub args: Range<usize>,
}

/// A list's recording.
#[derive(Default, Debug, Clone)]
pub struct ListRec {
    pub calls: Vec<Rec>,
    pub bytes: Vec<u8>,
    /// Target records by slot address, as the calls that read them saw them: every version of a
    /// slot's record, in the order the list's calls read them (the title writes other records
    /// into a slot between two calls of one list).
    pub targets: Vec<(u64, TargetRecord)>,
    /// For each of `targets`, the index (in `calls`) of the first call that read that version.
    pub target_calls: Vec<u32>,
    pub closed: bool,
}

impl ListRec {
    fn reset(&mut self) {
        self.calls.clear();
        self.bytes.clear();
        self.targets.clear();
        self.target_calls.clear();
        self.closed = false;
    }

    /// The arguments of call `c`.
    #[inline]
    pub fn args(&self, c: &Rec) -> &[u8] {
        &self.bytes[c.args.clone()]
    }

    /// The target record at slot address `handle`, as the list's last call that read it saw it.
    pub fn target(&self, handle: u64) -> Option<&TargetRecord> {
        self.targets.iter().rev().find(|(h, _)| *h == handle).map(|(_, r)| r)
    }

    /// The target record at slot address `handle` as call `call` (its index in `calls`) read it:
    /// the latest version read by that call or an earlier one.
    pub fn target_at(&self, handle: u64, call: u32) -> Option<&TargetRecord> {
        (0..self.targets.len()).rev().find(|&i| self.targets[i].0 == handle && self.target_calls.get(i).copied().unwrap_or(0) <= call).map(|i| &self.targets[i].1)
    }
}

/// What the render core acts on, in stream order.
pub enum Item<'a> {
    /// An object made (`CREATE`).
    Create { entry: u16, this: u64, made: u64, addresses: &'a [u8], args: &'a [u8], seq: u64 },
    /// An object's last reference went.
    Gone { id: u64, seq: u64 },
    /// A queue, device or view-table call (not a list's): its entry, object and arguments.
    Call { entry: u16, this: u64, args: &'a [u8], seq: u64 },
    /// The page guards saw the title store in these ranges: (address with the guard's origin in
    /// its top 16 bits, length) pairs.
    Written { ranges: &'a [u8], seq: u64 },
    /// A thread of the title waits before a store into memory GPU-written copies are made from
    /// (`vicrec::event::SYNC`): token (u64), what (u64), then the pages. It must be answered.
    Sync { payload: &'a [u8], seq: u64 },
    /// `ExecuteCommandLists` on queue `queue`: the recordings of `lists` (None: a list never
    /// recorded or not closed, counted).
    Execute { queue: u64, lists: &'a [u64], seq: u64 },
}

/// What the intake saw (rule 5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IntakeStats {
    pub events: u64,
    pub list_calls: u64,
    pub targets: u64,
    pub slot_reads_ignored: u64,
    pub calls_without_list: u64,
    pub truncated: u64,
    /// Events that carry nothing for the core (frame marks, window start and end).
    pub marks: u64,
    /// Rule 32: events of a kind the core does not know, and events too short for their kind.
    pub unknown_kinds: u64,
    pub malformed: u64,
}

#[derive(Default)]
pub struct Intake {
    lists: HashMap<u64, ListRec, BuildHasherDefault<Fx>>,
    spare: Vec<ListRec>,
    /// Target records read by the next list call.
    pending_targets: Vec<(u64, TargetRecord)>,
    /// The lists of the Execute being handed on (reused).
    execute: Vec<u64>,
    pub stats: IntakeStats,
}

impl Intake {
    /// The recording of list `id` (as closed at this point of the stream).
    #[inline]
    pub fn list(&self, id: u64) -> Option<&ListRec> {
        self.lists.get(&id).filter(|l| l.closed)
    }

    /// The title let list `id` go.
    pub fn list_gone(&mut self, id: u64) {
        if let Some(mut l) = self.lists.remove(&id) {
            l.reset();
            self.spare.push(l);
        }
    }

    /// Sorts one batch; `f` gets everything that is not a list call, in stream order, with the
    /// intake itself (to read the lists of an Execute).
    pub fn batch(&mut self, mut bytes: &[u8], mut f: impl FnMut(&Intake, Item<'_>)) {
        while bytes.len() >= 13 {
            let kind = bytes[0];
            let seq = u64::from_le_bytes(bytes[1..9].try_into().expect("8 bytes"));
            let len = u32::from_le_bytes(bytes[9..13].try_into().expect("4 bytes")) as usize;
            let Some(payload) = bytes.get(13..13 + len) else {
                self.stats.truncated += 1;
                return;
            };
            bytes = &bytes[13 + len..];
            self.stats.events += 1;
            match kind {
                CALL if payload.len() >= 10 => {
                    let entry = u16::from_le_bytes([payload[0], payload[1]]);
                    let this = u64::from_le_bytes(payload[2..10].try_into().expect("8 bytes"));
                    let args = &payload[10..];
                    if entry < LIST_CALLS_END {
                        self.list_call(entry, this, args, seq);
                    } else if entry == Entry::Execute as u16 {
                        self.execute.clear();
                        // The lists as frame's decoder reads them (a count, then a sized blob of ids).
                        if let Ok(frame::decode::CallRec { call: frame::decode::Call::Execute { lists }, .. }) = frame::decode::decode_call(entry, this, args) {
                            self.execute.extend_from_slice(&lists);
                        }
                        let lists = std::mem::take(&mut self.execute);
                        f(self, Item::Execute { queue: this, lists: &lists, seq });
                        self.execute = lists;
                    } else {
                        f(self, Item::Call { entry, this, args, seq });
                    }
                }
                CREATE if payload.len() >= 22 => {
                    let n = u32::from_le_bytes(payload[18..22].try_into().expect("4 bytes")) as usize;
                    let end = (22 + 8 * n).min(payload.len());
                    let item = Item::Create {
                        entry: u16::from_le_bytes([payload[0], payload[1]]),
                        this: u64::from_le_bytes(payload[2..10].try_into().expect("8 bytes")),
                        made: u64::from_le_bytes(payload[10..18].try_into().expect("8 bytes")),
                        addresses: &payload[22..end],
                        args: &payload[end..],
                        seq,
                    };
                    f(self, item);
                }
                WRITTEN => f(self, Item::Written { ranges: payload, seq }),
                GONE if payload.len() >= 8 => {
                    let id = u64::from_le_bytes(payload[..8].try_into().expect("8 bytes"));
                    self.list_gone(id);
                    f(self, Item::Gone { id, seq });
                }
                MEMORY if payload.len() >= 8 => {
                    let addr = u64::from_le_bytes(payload[..8].try_into().expect("8 bytes"));
                    let data = &payload[8..];
                    if data.len() == TargetRecord::SIZE {
                        if let Some(r) = TargetRecord::parse(data) {
                            self.pending_targets.push((addr, r));
                            self.stats.targets += 1;
                        }
                    } else {
                        self.stats.slot_reads_ignored += 1;
                    }
                }
                vicrec::event::SYNC => f(self, Item::Sync { payload, seq }),
                vicrec::event::SLOTS => self.stats.slot_reads_ignored += 1,
                vicrec::event::FRAME | vicrec::event::START | vicrec::event::END => self.stats.marks += 1,
                CALL | CREATE | GONE | MEMORY => self.stats.malformed += 1,
                _ => self.stats.unknown_kinds += 1,
            }
        }
    }

    fn list_call(&mut self, entry: u16, this: u64, args: &[u8], seq: u64) {
        self.stats.list_calls += 1;
        let spare = &mut self.spare;
        let l = self.lists.entry(this).or_insert_with(|| spare.pop().unwrap_or_default());
        // (A ListResetX is recorded after the plain reset it makes: it carries flags, not a reset.)
        if entry == Entry::ListReset as u16 {
            l.reset();
        } else if l.closed {
            // A call on a closed list without a reset between: the title's error, kept as it came.
            self.stats.calls_without_list += 1;
        }
        let at = l.bytes.len();
        l.bytes.extend_from_slice(args);
        l.calls.push(Rec { entry, seq, args: at..at + args.len() });
        let call = (l.calls.len() - 1) as u32;
        for t in self.pending_targets.drain(..) {
            // A version is kept when it differs from the slot's latest: the calls before this one
            // keep the record they read.
            if l.targets.iter().rev().find(|(h, _)| *h == t.0).is_some_and(|(_, r)| *r == t.1) {
                continue;
            }
            l.targets.push(t);
            l.target_calls.push(call);
        }
        if entry == Entry::ListClose as u16 {
            l.closed = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(out: &mut Vec<u8>, kind: u8, seq: u64, payload: &[u8]) {
        out.push(kind);
        out.extend_from_slice(&seq.to_le_bytes());
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
    }

    fn call(out: &mut Vec<u8>, seq: u64, entry: Entry, this: u64, args: &[u8]) {
        let mut p = (entry as u16).to_le_bytes().to_vec();
        p.extend_from_slice(&this.to_le_bytes());
        p.extend_from_slice(args);
        ev(out, CALL, seq, &p);
    }

    #[test]
    fn interleaved_lists_are_sorted_and_handed_at_execute() {
        let mut b = Vec::new();
        call(&mut b, 1, Entry::ListReset, 10, &[0; 16]);
        call(&mut b, 2, Entry::ListReset, 20, &[0; 16]);
        call(&mut b, 3, Entry::Dispatch, 10, &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        ev(&mut b, MEMORY, 4, &[0; 20]); // a slot read: ignored
        call(&mut b, 5, Entry::ListClose, 20, &[]);
        call(&mut b, 6, Entry::ListClose, 10, &[]);
        let mut exe = 2u32.to_le_bytes().to_vec();
        exe.extend_from_slice(&16u32.to_le_bytes());
        exe.extend_from_slice(&10u64.to_le_bytes());
        exe.extend_from_slice(&20u64.to_le_bytes());
        call(&mut b, 7, Entry::Execute, 99, &exe);
        let mut intake = Intake::default();
        let mut seen = Vec::new();
        intake.batch(&b, |i, item| {
            if let Item::Execute { queue, lists, .. } = item {
                for &l in lists {
                    let r = i.list(l).expect("closed");
                    seen.push((queue, l, r.calls.iter().map(|c| c.entry).collect::<Vec<_>>()));
                }
            }
        });
        assert_eq!(seen, [(99, 10, vec![2, 5, 1]), (99, 20, vec![2, 1])]);
        assert_eq!(intake.stats.slot_reads_ignored, 1);
        let l10 = intake.list(10).unwrap();
        assert_eq!(l10.args(&l10.calls[1]), &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
    }

    fn target_event(out: &mut Vec<u8>, seq: u64, handle: u64, resource: u64) {
        let mut p = handle.to_le_bytes().to_vec();
        p.extend_from_slice(&frame::views::RTV_TAG.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend_from_slice(&resource.to_le_bytes());
        p.extend_from_slice(&[0; 24]);
        ev(out, MEMORY, seq, &p);
    }

    /// The title writes another record into a target slot between two calls of one list: each
    /// call keeps the record it read.
    #[test]
    fn each_call_keeps_the_target_record_it_read() {
        let mut b = Vec::new();
        call(&mut b, 1, Entry::ListReset, 10, &[0; 16]);
        target_event(&mut b, 2, 0x500, 41);
        call(&mut b, 3, Entry::Targets, 10, &[]);
        call(&mut b, 4, Entry::Draw, 10, &[0; 16]);
        // The same record read again: no new version.
        target_event(&mut b, 5, 0x500, 41);
        call(&mut b, 6, Entry::ClearRtv, 10, &[]);
        // Another record in the same slot.
        target_event(&mut b, 7, 0x500, 42);
        call(&mut b, 8, Entry::Targets, 10, &[]);
        call(&mut b, 9, Entry::ListClose, 10, &[]);
        let mut intake = Intake::default();
        intake.batch(&b, |_, _| {});
        let l = intake.list(10).unwrap();
        assert_eq!(l.targets.len(), 2);
        assert_eq!(l.target_calls, [1, 4]);
        assert_eq!(l.target_at(0x500, 1).map(|r| r.resource), Some(41));
        assert_eq!(l.target_at(0x500, 3).map(|r| r.resource), Some(41), "the clear reads the first record");
        assert_eq!(l.target_at(0x500, 4).map(|r| r.resource), Some(42));
        assert_eq!(l.target_at(0x500, 0).map(|r| r.resource), None, "not read yet at the reset");
        assert_eq!(l.target(0x500).map(|r| r.resource), Some(42));
        assert_eq!(l.target_at(0x600, 9), None);
    }

    /// Nothing is dropped without a count: a synchronisation request is handed on, marks, unknown
    /// kinds and events too short for their kind are counted apart.
    #[test]
    fn every_event_is_handed_on_or_counted() {
        let mut b = Vec::new();
        ev(&mut b, vicrec::event::SYNC, 1, &[7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        ev(&mut b, vicrec::event::FRAME, 2, &[0; 8]);
        ev(&mut b, 200, 3, &[]);
        ev(&mut b, CALL, 4, &[1, 2, 3]);
        ev(&mut b, GONE, 5, &[1]);
        let mut intake = Intake::default();
        let mut syncs = Vec::new();
        intake.batch(&b, |_, item| {
            if let Item::Sync { payload, seq } = item {
                syncs.push((payload[0], seq));
            }
        });
        assert_eq!(syncs, [(7, 1)]);
        assert_eq!((intake.stats.marks, intake.stats.unknown_kinds, intake.stats.malformed), (1, 1, 2));
    }

    #[test]
    fn a_truncated_batch_stops_and_is_counted() {
        let mut b = Vec::new();
        call(&mut b, 1, Entry::ListReset, 10, &[0; 16]);
        b.truncate(b.len() - 3);
        let mut intake = Intake::default();
        intake.batch(&b, |_, _| {});
        assert_eq!(intake.stats.truncated, 1);
    }
}
