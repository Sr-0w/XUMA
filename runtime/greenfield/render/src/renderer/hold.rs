//! A queue's work held behind its waits (vkback's `Held`, the console's queue semantics): a
//! list's value wait not met cuts the list there; what follows on that queue (the rest of the
//! list, later lists, its Signals, fence Waits and Presents) waits until the value is written,
//! then runs in order. Measured (xr32-xr33): every such wait is answered by a GPU label write of
//! another queue's Execute further in the stream, at most 7 Executes on.

use std::collections::HashMap;
use std::sync::Arc;

use frame::decode::{self, Call};
use vicrec::Entry;

use super::{Intake, Renderer};

impl Renderer {
    pub(super) fn execute(&mut self, intake: &Intake, queue: u64, lists: &[u64]) {
        self.counts.executes += 1;
        if xuma_debug::on(xuma_debug::Cat::Exec) {
            xuma_debug::record(xuma_debug::Cat::Exec, "execute", self.counts.executes, queue, lists.len() as u64);
        }
        let recs: Vec<(u64, &crate::stream::ListRec)> = lists
            .iter()
            .filter_map(|&l| {
                let r = intake.list(l);
                if r.is_none() {
                    self.counts.lists_unknown += 1;
                }
                r.map(|r| (l, r))
            })
            .collect();
        // Behind work held on this queue: held too, in order (the queue runs in order).
        if self.queue_held(queue) {
            for (id, r) in recs {
                self.hold(queue, Held::Part { id, rec: Arc::new(r.clone()), from: 0 });
            }
            return;
        }
        let parts: Vec<(u64, &crate::stream::ListRec, usize)> = recs.iter().map(|&(id, r)| (id, r, 0)).collect();
        let (run, cut) = self.runnable(&parts, false);
        if !run.is_empty() {
            self.submit_parts(&run);
        }
        if let Some((i, k)) = cut {
            self.waits.held += 1;
            if xuma_debug::on(xuma_debug::Cat::Wait) {
                xuma_debug::record(xuma_debug::Cat::Wait, "cut at a value wait", queue, parts[i].0, k as u64);
            }
            for (j, &(id, r, _)) in parts.iter().enumerate().skip(i) {
                self.hold(queue, Held::Part { id, rec: Arc::new(r.clone()), from: if j == i { k } else { 0 } });
            }
        }
        self.release();
    }

    /// Whether queue `q` has work or operations held behind a wait.
    pub(super) fn queue_held(&self, q: u64) -> bool {
        self.held.iter().any(|(x, v, _)| *x == q && !v.is_empty())
    }

    /// Holds `item` at the end of queue `q`'s held work.
    pub(super) fn hold(&mut self, q: u64, item: Held) {
        let at = self.counts.executes;
        match self.held.iter_mut().find(|(x, _, _)| *x == q) {
            Some((_, v, since)) => {
                if v.is_empty() {
                    *since = at;
                }
                v.push_back(item);
            }
            None => self.held.push((q, std::collections::VecDeque::from([item]), at)),
        }
    }

    /// The calls of `parts` (list, recording, first call) that may run now, in order, up to the
    /// first value wait not met: met by a label write earlier in these parts, by a GPU label write
    /// already submitted (one queue, in order: it runs first), or by title memory now. Returns the
    /// ranges to build and where the first unmet wait is (part, call). `force`: every wait counts
    /// as met (a queue given up, counted).
    #[allow(clippy::type_complexity)]
    fn runnable<'a>(&mut self, parts: &[(u64, &'a crate::stream::ListRec, usize)], force: bool) -> (Vec<(u64, &'a crate::stream::ListRec, std::ops::Range<usize>)>, Option<(usize, usize)>) {
        let mut local: HashMap<u64, u64> = HashMap::new();
        let mut run = Vec::new();
        for (i, &(id, r, from)) in parts.iter().enumerate() {
            for (k, c) in r.calls.iter().enumerate().skip(from) {
                let e = c.entry;
                if e != Entry::Write32 as u16 && e != Entry::Write64 as u16 && e != Entry::WaitValue as u16 && e != Entry::WaitValue64 as u16 {
                    continue;
                }
                let Ok(rec) = decode::decode_call(e, id, r.args(c)) else { continue };
                match rec.call {
                    Call::Write32 { address, value, b: 0, .. } => {
                        local.insert(address, u64::from(value));
                    }
                    Call::Write64 { address, value, b: 0, .. } => {
                        local.insert(address, value);
                    }
                    Call::WaitValue { address, op, value } | Call::WaitValue64 { address, op, value } => {
                        let wide = matches!(rec.call, Call::WaitValue64 { .. });
                        let holds = |v: u64| wait_holds(op, value, v, wide);
                        if force {
                            self.waits.given_up += 1;
                        } else if local.get(&address).is_some_and(|&v| holds(v)) {
                            self.waits.local += 1;
                        } else if self.waits.labels.get(&address).is_some_and(|&v| holds(v)) {
                            self.waits.earlier_gpu += 1;
                        } else {
                            let mut raw = [0u8; 8];
                            let n = if wide { 8 } else { 4 };
                            if !crate::selfread::read(address, &mut raw[..n]) {
                                // Rule 32: an address that reads as nothing; counted as met, loud.
                                self.waits.unreadable += 1;
                            } else if holds(u64::from_le_bytes(raw)) {
                                self.waits.memory += 1;
                            } else {
                                if k > from {
                                    run.push((id, r, from..k));
                                }
                                return (run, Some((i, k)));
                            }
                        }
                    }
                    _ => {}
                }
            }
            if from < r.calls.len() {
                run.push((id, r, from..r.calls.len()));
            }
        }
        (run, None)
    }

    /// Runs what was held as soon as its waits are met: each held queue in order, its parts up
    /// to the next unmet wait, its signals, fence waits and presents in their places, until
    /// nothing more moves. A queue held longer than [`HOLD_LIMIT`] Executes is given up (its
    /// waits counted as met, rule 32, loud): a wait nothing in the stream answers.
    pub(super) fn release(&mut self) {
        loop {
            let mut progress = false;
            for qi in 0..self.held.len() {
                let mut items = std::mem::take(&mut self.held[qi].1);
                let force = !items.is_empty() && self.counts.executes.saturating_sub(self.held[qi].2) > HOLD_LIMIT;
                if force {
                    self.waits.queues_given_up += 1;
                    umem::loud::fail("xuma-render: a queue held behind a wait nothing answers, given up", || format!("queue {:#x}, {} items", self.held[qi].0, items.len()));
                }
                loop {
                    match items.front() {
                        None => break,
                        Some(Held::Signal { fence, value }) => {
                            let (f, v) = (*fence, *value);
                            items.pop_front();
                            self.signal(f, v);
                            progress = true;
                        }
                        Some(Held::Wait { fence, value }) => {
                            if force || self.fences.get(fence).is_some_and(|&r| r >= *value) {
                                items.pop_front();
                                progress = true;
                            } else {
                                break;
                            }
                        }
                        Some(Held::Present { resources }) => {
                            let r = resources.clone();
                            items.pop_front();
                            self.present(&r);
                            progress = true;
                        }
                        Some(Held::Part { .. }) => {
                            let n = items.iter().take_while(|h| matches!(h, Held::Part { .. })).count();
                            let parts: Vec<(u64, &crate::stream::ListRec, usize)> = items
                                .iter()
                                .take(n)
                                .filter_map(|h| match h {
                                    Held::Part { id, rec, from } => Some((*id, &**rec, *from)),
                                    _ => None,
                                })
                                .collect();
                            let (run, cut) = self.runnable(&parts, force);
                            if run.is_empty() {
                                break;
                            }
                            self.submit_parts(&run);
                            progress = true;
                            if xuma_debug::on(xuma_debug::Cat::Wait) {
                                xuma_debug::record(xuma_debug::Cat::Wait, "released", self.held[qi].0, run.len() as u64, self.serial);
                            }
                            match cut {
                                None => {
                                    items.drain(..n);
                                }
                                Some((i, k)) => {
                                    items.drain(..i);
                                    if let Some(Held::Part { from, .. }) = items.front_mut() {
                                        *from = k;
                                    }
                                }
                            }
                        }
                    }
                }
                if items.is_empty() {
                    self.held[qi].2 = self.counts.executes;
                }
                self.held[qi].1 = items;
            }
            self.held.retain(|(_, v, _)| !v.is_empty());
            if !progress {
                break;
            }
        }
    }

    /// A queue's Signal at its place: the title's fence answered when the GPU reaches the last
    /// submission (`on_signal`); fence waits behind it may go on.
    pub(super) fn signal(&mut self, fence: u64, value: u64) {
        if let Some(f) = self.on_signal.as_mut() {
            f(self.serial, fence, value);
        }
        let r = self.fences.entry(fence).or_insert(0);
        *r = (*r).max(value);
    }
}

/// Value waits at their place: met by a label write earlier in the same submission, by a GPU
/// label write submitted before, by title memory; held (a queue's work cut there until met);
/// unreadable (rule 32, counted as met); given up (a queue held past [`HOLD_LIMIT`]).
#[derive(Default)]
pub(super) struct WaitCensus {
    pub(super) local: u64,
    pub(super) earlier_gpu: u64,
    pub(super) memory: u64,
    pub(super) held: u64,
    pub(super) unreadable: u64,
    pub(super) given_up: u64,
    pub(super) queues_given_up: u64,
    /// The last value each label address was given by a submitted GPU write.
    pub(super) labels: HashMap<u64, u64>,
}

/// What a queue holds behind a wait not met yet (vkback's `Held`): a list's calls from `from`, a
/// Signal, a fence Wait, a Present, in the queue's order.
pub(super) enum Held {
    Part { id: u64, rec: Arc<crate::stream::ListRec>, from: usize },
    Signal { fence: u64, value: u64 },
    Wait { fence: u64, value: u64 },
    Present { resources: Vec<u64> },
}

/// Executes a queue may stay held before its waits are given up (loud): the measured producers
/// came at most 7 Executes later (xr33).
const HOLD_LIMIT: u64 = 4096;

/// Whether a value wait's condition holds for `v`: comparison codes 1 never .. 7 greater or equal
/// (D3D12 console wait compares), other codes met; 32-bit waits compare the low words.
fn wait_holds(op: u32, value: u64, v: u64, wide: bool) -> bool {
    let (v, r) = if wide { (v, value) } else { (v & 0xFFFF_FFFF, value & 0xFFFF_FFFF) };
    match op {
        1 => false,
        2 => v < r,
        3 => v == r,
        4 => v <= r,
        5 => v > r,
        6 => v != r,
        7 => v >= r,
        _ => true,
    }
}
