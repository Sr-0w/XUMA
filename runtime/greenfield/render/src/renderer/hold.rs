//! The title's queues in order: the renderer as the host of the scheduler (`crate::sched`: the
//! console's queue semantics, value waits, fence waits, Signals and Presents in their places,
//! with no Vulkan in it and checked against a model). Here: what the scheduler reads of a list
//! (its label writes and value waits) and what it asks of the renderer (title memory, the GPU's
//! progress, a submission, a Signal's answer, a Present).

use std::sync::Arc;

use frame::decode::{self, Call};
use vicrec::Entry;

use super::{Intake, Renderer};
use crate::sched::{Host, Keep, Op, Run, Work};
use crate::stream::ListRec;

/// The renderer's scheduler: lists kept when held, Presents by their resources.
pub(super) type Sched = crate::sched::Sched<Kept, Vec<u64>>;

/// A list of an Execute, borrowed from the intake.
pub(super) struct Listed<'a> {
    id: u64,
    rec: &'a ListRec,
}

/// A list held behind a wait: its recording kept (the intake's may be recorded again).
pub(super) struct Kept {
    id: u64,
    rec: Arc<ListRec>,
}

/// The label writes and value waits of `rec` from call `from` on.
fn ops(id: u64, rec: &ListRec, from: usize, f: &mut dyn FnMut(usize, Op) -> bool) {
    for (k, c) in rec.calls.iter().enumerate().skip(from) {
        let e = c.entry;
        if e != Entry::Write32 as u16 && e != Entry::Write64 as u16 && e != Entry::WaitValue as u16 && e != Entry::WaitValue64 as u16 {
            continue;
        }
        let Ok(d) = decode::decode_call(e, id, rec.args(c)) else { continue };
        let op = match d.call {
            Call::Write32 { address, value, .. } => Op::Write { address, value: u64::from(value) },
            Call::Write64 { address, value, b: 0, .. } => Op::Write { address, value },
            Call::WaitValue { address, op, value, mask } => Op::Wait { address, op, value, wide: false, mask: u64::from(mask) },
            Call::WaitValue64 { address, op, value } => Op::Wait { address, op, value, wide: true, mask: u64::MAX },
            _ => continue,
        };
        if !f(k, op) {
            return;
        }
    }
}

impl Work for Listed<'_> {
    type Rec = ListRec;
    fn id(&self) -> u64 {
        self.id
    }
    fn rec(&self) -> &ListRec {
        self.rec
    }
    fn calls(&self) -> usize {
        self.rec.calls.len()
    }
    fn ops(&self, from: usize, f: &mut dyn FnMut(usize, Op) -> bool) {
        ops(self.id, self.rec, from, f)
    }
}

impl Keep<Kept> for Listed<'_> {
    fn keep(&self) -> Kept {
        Kept { id: self.id, rec: Arc::new(self.rec.clone()) }
    }
}

impl Work for Kept {
    type Rec = ListRec;
    fn id(&self) -> u64 {
        self.id
    }
    fn rec(&self) -> &ListRec {
        &self.rec
    }
    fn calls(&self) -> usize {
        self.rec.calls.len()
    }
    fn ops(&self, from: usize, f: &mut dyn FnMut(usize, Op) -> bool) {
        ops(self.id, &self.rec, from, f)
    }
}

impl Host<ListRec, Vec<u64>> for Renderer {
    fn read(&mut self, address: u64, wide: bool) -> Option<u64> {
        let mut raw = [0u8; 8];
        let n = if wide { 8 } else { 4 };
        crate::selfread::read(address, &mut raw[..n]).then(|| u64::from_le_bytes(raw))
    }

    fn completed(&mut self) -> u64 {
        // SAFETY: a timeline query on a live semaphore.
        unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0)
    }

    fn submit(&mut self, runs: &[Run<'_, ListRec>]) -> u64 {
        let parts: Vec<(u64, &ListRec, std::ops::Range<usize>)> = runs.iter().map(|r| (r.id, r.rec, r.range.clone())).collect();
        let sent: Vec<u64> = runs.iter().map(|r| r.sent).collect();
        let ordered: Vec<bool> = runs.iter().map(|r| r.ordered).collect();
        self.submit_parts(&parts, &sent, &ordered);
        if xuma_debug::on(xuma_debug::Cat::Wait) {
            xuma_debug::record(xuma_debug::Cat::Wait, "submitted", runs.len() as u64, self.serial, sent.first().copied().unwrap_or(0));
        }
        self.serial
    }

    /// The title's fence answered when the GPU reaches the last submission (`on_signal`).
    fn signal(&mut self, fence: u64, value: u64) {
        if let Some(f) = self.on_signal.as_mut() {
            f(self.serial, fence, value);
        }
    }

    fn present(&mut self, resources: Vec<u64>) {
        self.present(&resources);
    }

    fn given_up(&mut self, queue: u64, items: usize) {
        umem::loud::fail("xuma-render: a queue held behind a wait nothing answers, given up", || format!("queue {queue:#x}, {items} items"));
    }
}

impl Renderer {
    /// The scheduler with the renderer as its host.
    pub(super) fn scheduled(&mut self, f: impl FnOnce(&mut Sched, &mut Renderer)) {
        let mut s = std::mem::take(&mut self.sched);
        f(&mut s, self);
        self.sched = s;
    }

    pub(super) fn execute(&mut self, intake: &Intake, queue: u64, lists: &[u64]) {
        self.counts.executes += 1;
        if xuma_debug::on(xuma_debug::Cat::Exec) {
            xuma_debug::record(xuma_debug::Cat::Exec, "execute", self.counts.executes, queue, lists.len() as u64);
        }
        let recs: Vec<Listed<'_>> = lists
            .iter()
            .filter_map(|&l| {
                let r = intake.list(l);
                if r.is_none() {
                    self.counts.lists_unknown += 1;
                }
                r.map(|rec| Listed { id: l, rec })
            })
            .collect();
        let sent = self.position;
        let held = self.sched.census.held;
        self.scheduled(|s, r| s.execute(r, queue, &recs, sent));
        if self.sched.census.held != held && xuma_debug::on(xuma_debug::Cat::Wait) {
            xuma_debug::record(xuma_debug::Cat::Wait, "cut at a value wait", queue, sent, self.sched.held_items() as u64);
        }
    }

    /// Whether a queue is held behind a wait.
    pub fn holding(&self) -> bool {
        self.sched.holding()
    }

    /// Held work looked at again without a new event: a value wait is also answered by a store
    /// of the title's CPU, which sends nothing (on the console the queue goes on as soon as the
    /// memory holds the value). The owner calls this while [`Self::holding`], between events.
    pub fn poll_held(&mut self) {
        if self.sched.holding() {
            self.scheduled(|s, r| s.poll(r));
        }
    }
}
