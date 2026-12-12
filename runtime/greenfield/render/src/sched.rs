//! The title's queues in order (the console's queue semantics; no Vulkan here): which of the
//! work the title sent may run now, and what waits.
//!
//! The title sends, per queue and in order: lists (Executes), fence Signals, fence Waits and
//! Presents. On the console each queue runs its own in order and stops at
//! * a **value wait** inside a list, until title memory at the address holds a value the
//!   comparison accepts (another queue's label write, or a store of the title's CPU);
//! * a **fence wait**, until the fence reached the value (a Signal placed on a queue, the
//!   fence's start, or a signal of the title's CPU).
//!
//! XUMA runs every queue on one Vulkan queue: the scheduler picks one order the console could
//! have run. It **holds** a queue at a wait that is not met: the list is cut there, and what the
//! title sends on that queue afterwards waits behind it, in order. A value wait is met by a
//! label write earlier in the same submission, by a label write of a submission in flight (one
//! queue: it runs first), or by title memory now. Whenever something may have changed (an
//! Execute, a Signal, a CPU fence signal, a reported store, a poll between events), the held
//! queues are looked at again until none can move.
//!
//! What it guarantees (checked against a model of the console's semantics, exhaustively on
//! small streams and on generated ones: `tests`):
//! * each queue's calls, Signals and Presents run exactly once, in the order sent;
//! * nothing after a wait is submitted before the wait is met, for the serial order chosen;
//! * when it stops, no held queue could move (no queue waits on a met wait);
//! * a queue is given up (its waits taken as met, said aloud) only when its first wait stayed
//!   unmet for more than the limit of Executes.

use std::collections::{HashMap, VecDeque};
use std::ops::Range;

/// What the scheduler reads of a list's calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// A label write: `value` at title `address`.
    Write { address: u64, value: u64 },
    /// A value wait: until title memory at `address`, masked by `mask`, compares (`op`: D3D12
    /// console compares, [`wait_holds`]) with `value`; `wide`: 64 bits, else the low 32.
    Wait { address: u64, op: u32, value: u64, wide: bool, mask: u64 },
}

/// A list's recording, as the scheduler sees it.
pub trait Work {
    /// What the host records from.
    type Rec: ?Sized;
    fn id(&self) -> u64;
    fn rec(&self) -> &Self::Rec;
    /// How many calls it has.
    fn calls(&self) -> usize;
    /// Its label writes and value waits from call `from` on, in order, with their call index;
    /// `f` answers false to stop.
    fn ops(&self, from: usize, f: &mut dyn FnMut(usize, Op) -> bool);
}

/// A list borrowed for the length of its Execute, kept (owned) if it must wait.
pub trait Keep<W> {
    fn keep(&self) -> W;
}

/// Calls `range` of a list, to run now; the title sent it at event `sent` of its stream.
pub struct Run<'a, R: ?Sized> {
    pub id: u64,
    pub rec: &'a R,
    pub range: Range<usize>,
    pub sent: u64,
    /// The first run of its queue after a fence Wait the queue passed: on the console the queue
    /// executes nothing until the fence is reached, so this run starts behind the signalling
    /// work (one Vulkan queue: submission order alone orders nothing).
    pub ordered: bool,
}

/// The renderer, as the scheduler drives it.
pub trait Host<R: ?Sized, P> {
    /// Title memory at `address` now (`wide`: 8 bytes, else 4); `None`: unreadable.
    fn read(&mut self, address: u64, wide: bool) -> Option<u64>;
    /// The serial of the last submission the GPU completed.
    fn completed(&mut self) -> u64;
    /// Submits `runs`, in order, as one submission: its serial.
    fn submit(&mut self, runs: &[Run<'_, R>]) -> u64;
    /// A queue's Signal reached its place: the title's fence is answered when the GPU reaches
    /// the last submission.
    fn signal(&mut self, fence: u64, value: u64);
    /// A queue's Present reached its place.
    fn present(&mut self, present: P);
    /// Queue `queue` was held behind a wait nothing answered for more than the limit: its
    /// `items` waits are taken as met (rule 32, said aloud by the host).
    fn given_up(&mut self, queue: u64, items: usize);
}

/// What a queue holds behind a wait, in its order.
enum Held<W, P> {
    Part { work: W, from: usize, sent: u64 },
    Signal { fence: u64, value: u64 },
    Wait { fence: u64, value: u64 },
    Present(P),
}

struct Queue<W, P> {
    id: u64,
    items: VecDeque<Held<W, P>>,
    /// The Execute count when its first item began to wait.
    since: u64,
}

/// Value waits at their place: met by a label write earlier in the same submission, by a label
/// write in flight, by title memory; held (a queue cut there until met); unreadable (taken as
/// met, counted); given up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
    pub local: u64,
    pub in_flight: u64,
    pub memory: u64,
    pub held: u64,
    pub unreadable: u64,
    pub given_up: u64,
    pub queues_given_up: u64,
}

/// The GPU label writes in flight: the last value each address was given by a write submitted
/// and not completed yet, which title memory does not hold yet (one queue: it runs before
/// anything submitted later). Once its submission completed, the value is in title memory, and
/// title memory is what a later wait reads: it also holds what the title's CPU stored since.
#[derive(Default)]
pub struct Labels {
    /// Address -> (value, the serial its submission signals).
    last: HashMap<u64, (u64, u64)>,
}

impl Labels {
    pub fn wrote(&mut self, address: u64, value: u64, serial: u64) {
        self.last.insert(address, (value, serial));
    }

    /// The GPU completed the submissions up to `done`: their writes are in title memory.
    pub fn retire(&mut self, done: u64) {
        self.last.retain(|_, l| l.1 > done);
    }

    pub fn in_flight(&self, address: u64) -> Option<u64> {
        self.last.get(&address).map(|l| l.0)
    }
}

/// Executes a queue's first wait may stay unmet before the queue is given up (loud): the
/// measured producers came at most 7 Executes later (xr33).
pub const HOLD_LIMIT: u64 = 4096;

pub struct Sched<W, P> {
    queues: Vec<Queue<W, P>>,
    /// The value each fence reached, for the queues' waits: Signals placed, starts, CPU signals.
    fences: HashMap<u64, u64>,
    labels: Labels,
    /// Queues that passed a fence Wait since their last run.
    waited: Vec<u64>,
    executes: u64,
    limit: u64,
    pub census: Census,
}

impl<W, P> Default for Sched<W, P> {
    fn default() -> Self {
        Sched::new(HOLD_LIMIT)
    }
}

impl<W, P> Sched<W, P> {
    /// A scheduler that gives a queue up after `limit` Executes behind an unmet wait.
    pub fn new(limit: u64) -> Self {
        Sched { queues: Vec::new(), fences: HashMap::new(), labels: Labels::default(), waited: Vec::new(), executes: 0, limit, census: Census::default() }
    }

    /// Whether queue `q` holds something behind a wait.
    pub fn queue_held(&self, q: u64) -> bool {
        self.queues.iter().any(|x| x.id == q && !x.items.is_empty())
    }

    /// Whether any queue is held.
    pub fn holding(&self) -> bool {
        self.queues.iter().any(|x| !x.items.is_empty())
    }

    /// Items held, over all queues.
    pub fn held_items(&self) -> usize {
        self.queues.iter().map(|x| x.items.len()).sum()
    }

    /// Executes seen.
    pub fn executes(&self) -> u64 {
        self.executes
    }

    /// The value fence `fence` reached (None: not known).
    pub fn fence(&self, fence: u64) -> Option<u64> {
        self.fences.get(&fence).copied()
    }

    /// A fence was made, at `initial`.
    pub fn fence_made(&mut self, fence: u64, initial: u64) {
        self.fences.insert(fence, initial);
    }

    fn reach(&mut self, fence: u64, value: u64) {
        let r = self.fences.entry(fence).or_insert(0);
        *r = (*r).max(value);
    }

    /// Queue `q` passed a fence Wait: its next run is ordered behind what came before.
    fn passed_wait(&mut self, q: u64) {
        if !self.waited.contains(&q) {
            self.waited.push(q);
        }
    }

    /// Marks the first of `run` ordered when queue `q` passed a fence Wait since its last run.
    fn order_after_wait<R: ?Sized>(&mut self, q: u64, run: &mut [Run<'_, R>]) {
        if let Some(first) = run.first_mut() {
            if let Some(at) = self.waited.iter().position(|&x| x == q) {
                self.waited.swap_remove(at);
                first.ordered = true;
            }
        }
    }

    fn hold(&mut self, q: u64, item: Held<W, P>) {
        let at = self.executes;
        match self.queues.iter_mut().find(|x| x.id == q) {
            Some(x) => {
                if x.items.is_empty() {
                    x.since = at;
                }
                x.items.push_back(item);
            }
            None => self.queues.push(Queue { id: q, items: VecDeque::from([item]), since: at }),
        }
    }
}

impl<R: ?Sized, W: Work<Rec = R>, P> Sched<W, P> {
    /// The title's Execute of `lists` on `queue`, sent at event `sent` of its stream.
    pub fn execute<B: Work<Rec = R> + Keep<W>>(&mut self, host: &mut impl Host<R, P>, queue: u64, lists: &[B], sent: u64) {
        self.executes += 1;
        // Behind work held on this queue: held too, in order (the queue runs in order).
        if self.queue_held(queue) {
            for l in lists {
                self.hold(queue, Held::Part { work: l.keep(), from: 0, sent });
            }
        } else {
            let parts: Vec<(&B, usize, u64)> = lists.iter().map(|l| (l, 0, sent)).collect();
            let (mut run, writes, cut) = self.runnable(host, &parts, false);
            self.order_after_wait(queue, &mut run);
            self.submit(host, &run, &writes);
            if let Some((i, k)) = cut {
                self.census.held += 1;
                for (j, l) in lists.iter().enumerate().skip(i) {
                    self.hold(queue, Held::Part { work: l.keep(), from: if j == i { k } else { 0 }, sent });
                }
            }
        }
        self.release(host);
    }

    /// A queue's Signal: at its place behind the queue's held work, or now.
    pub fn signal(&mut self, host: &mut impl Host<R, P>, queue: u64, fence: u64, value: u64) {
        if self.queue_held(queue) {
            self.hold(queue, Held::Signal { fence, value });
        } else {
            host.signal(fence, value);
            self.reach(fence, value);
        }
        self.release(host);
    }

    /// A queue's wait for a fence: met by a Signal already placed (or the fence's start, or a
    /// CPU signal), else the queue holds until it is.
    pub fn wait(&mut self, host: &mut impl Host<R, P>, queue: u64, fence: u64, value: u64) {
        if self.queue_held(queue) || !self.fences.get(&fence).is_some_and(|&r| r >= value) {
            self.hold(queue, Held::Wait { fence, value });
        } else {
            self.passed_wait(queue);
        }
        self.release(host);
    }

    /// A queue's Present: at its place behind the queue's held work, or now.
    pub fn present(&mut self, host: &mut impl Host<R, P>, queue: u64, present: P) {
        if self.queue_held(queue) {
            self.hold(queue, Held::Present(present));
        } else {
            host.present(present);
        }
        self.release(host);
    }

    /// The title's CPU signalled `fence` to `value`.
    pub fn fence_signal(&mut self, host: &mut impl Host<R, P>, fence: u64, value: u64) {
        self.reach(fence, value);
        self.release(host);
    }

    /// Held work looked at again: title memory may hold what a value wait is waiting for (a
    /// reported store, or a store that sends nothing: the owner polls between events while
    /// [`Self::holding`]).
    pub fn poll(&mut self, host: &mut impl Host<R, P>) {
        if self.holding() {
            self.release(host);
        }
    }

    /// The calls of `parts` (list, first call, sent) that may run now, in order, up to the first
    /// value wait not met. Returns the runs, their label writes in order, and where the first
    /// unmet wait is (part, call). `force`: every wait counts as met (a queue given up).
    #[allow(clippy::type_complexity)]
    fn runnable<'a, B: Work<Rec = R>>(&mut self, host: &mut impl Host<R, P>, parts: &[(&'a B, usize, u64)], force: bool) -> (Vec<Run<'a, R>>, Vec<(u64, u64)>, Option<(usize, usize)>) {
        let mut local: HashMap<u64, u64> = HashMap::new();
        let mut writes: Vec<(u64, u64)> = Vec::new();
        let mut run = Vec::new();
        // A label write of a completed submission is in title memory.
        let done = host.completed();
        self.labels.retire(done);
        for (i, &(work, from, sent)) in parts.iter().enumerate() {
            let mut cut = None;
            work.ops(from, &mut |k, op| {
                match op {
                    Op::Write { address, value } => {
                        local.insert(address, value);
                        writes.push((address, value));
                    }
                    Op::Wait { address, op, value, wide, mask } => {
                        let holds = |v: u64| wait_holds(op, value, v & mask, wide);
                        if force {
                            self.census.given_up += 1;
                        } else if local.get(&address).is_some_and(|&v| holds(v)) {
                            self.census.local += 1;
                        } else if local.contains_key(&address) {
                            // (A write of this submission precedes the wait and does not meet
                            // it: neither a write in flight nor memory now is what the wait
                            // will read.)
                            cut = Some(k);
                        } else if let Some(v) = self.labels.in_flight(address) {
                            // (The write in flight is what memory will hold when the wait runs.)
                            if holds(v) {
                                self.census.in_flight += 1;
                            } else {
                                cut = Some(k);
                            }
                        } else {
                            match host.read(address, wide) {
                                // Rule 32: an address that reads as nothing; taken as met, counted.
                                None => self.census.unreadable += 1,
                                Some(v) if holds(v) => self.census.memory += 1,
                                Some(_) => cut = Some(k),
                            }
                        }
                    }
                }
                cut.is_none()
            });
            if let Some(k) = cut {
                if k > from {
                    run.push(Run { id: work.id(), rec: work.rec(), range: from..k, sent, ordered: false });
                }
                return (run, writes, Some((i, k)));
            }
            if from < work.calls() {
                run.push(Run { id: work.id(), rec: work.rec(), range: from..work.calls(), sent, ordered: false });
            }
        }
        (run, writes, None)
    }

    /// Submits `run` (nothing when empty); its label writes are in flight from now on.
    fn submit(&mut self, host: &mut impl Host<R, P>, run: &[Run<'_, R>], writes: &[(u64, u64)]) {
        if run.is_empty() {
            return;
        }
        let serial = host.submit(run);
        for &(address, value) in writes {
            self.labels.wrote(address, value, serial);
        }
    }

    /// Runs what was held as soon as its waits are met: each held queue in order, its parts up
    /// to the next unmet wait, its signals, fence waits and presents in their places, until
    /// nothing more moves. A queue that cannot move and whose first wait stayed unmet for more
    /// than the limit of Executes is given up: its waits are taken as met (the host says it
    /// aloud).
    fn release(&mut self, host: &mut impl Host<R, P>) {
        loop {
            let mut progress = false;
            for qi in 0..self.queues.len() {
                let mut items = std::mem::take(&mut self.queues[qi].items);
                let q = self.queues[qi].id;
                let mut moved = self.advance(host, q, &mut items, false);
                // (Only a queue that cannot move: one whose wait was just answered goes on by
                // its waits, whatever the time it waited.)
                if !moved && !items.is_empty() && self.executes.saturating_sub(self.queues[qi].since) > self.limit {
                    self.census.queues_given_up += 1;
                    host.given_up(self.queues[qi].id, items.len());
                    moved = self.advance(host, q, &mut items, true);
                }
                progress |= moved;
                // The limit counts from the queue's last move: a queue that goes on from wait
                // to wait is not one whose wait nothing answers.
                if moved || items.is_empty() {
                    self.queues[qi].since = self.executes;
                }
                self.queues[qi].items = items;
            }
            self.queues.retain(|x| !x.items.is_empty());
            if !progress {
                break;
            }
        }
    }

    /// One queue's held items run as far as they go, in order. Whether anything moved.
    fn advance(&mut self, host: &mut impl Host<R, P>, q: u64, items: &mut VecDeque<Held<W, P>>, force: bool) -> bool {
        let mut moved = false;
        loop {
            match items.front() {
                None => break,
                Some(Held::Signal { fence, value }) => {
                    let (f, v) = (*fence, *value);
                    items.pop_front();
                    host.signal(f, v);
                    self.reach(f, v);
                }
                Some(Held::Wait { fence, value }) => {
                    if !(force || self.fences.get(fence).is_some_and(|&r| r >= *value)) {
                        break;
                    }
                    items.pop_front();
                    self.passed_wait(q);
                }
                Some(Held::Present(_)) => {
                    if let Some(Held::Present(p)) = items.pop_front() {
                        host.present(p);
                    }
                }
                Some(Held::Part { .. }) => {
                    let n = items.iter().take_while(|h| matches!(h, Held::Part { .. })).count();
                    let parts: Vec<(&W, usize, u64)> = items
                        .iter()
                        .take(n)
                        .filter_map(|h| match h {
                            Held::Part { work, from, sent } => Some((work, *from, *sent)),
                            _ => None,
                        })
                        .collect();
                    let (mut run, writes, cut) = self.runnable(host, &parts, force);
                    self.order_after_wait(q, &mut run);
                    self.submit(host, &run, &writes);
                    let ran = !run.is_empty();
                    drop(run);
                    drop(parts);
                    match cut {
                        // (Parts without a call left go too.)
                        None => {
                            items.drain(..n);
                        }
                        Some((i, k)) => {
                            if !ran && i == 0 {
                                break;
                            }
                            items.drain(..i);
                            if let Some(Held::Part { from, .. }) = items.front_mut() {
                                *from = k;
                            }
                            moved = true;
                            break;
                        }
                    }
                }
            }
            moved = true;
        }
        moved
    }
}

/// Whether a value wait's condition holds for `v`: comparison codes 1 never .. 7 greater or equal
/// (D3D12 console wait compares), other codes met; 32-bit waits compare the low words.
pub fn wait_holds(op: u32, value: u64, v: u64, wide: bool) -> bool {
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

#[cfg(test)]
#[path = "sched_tests.rs"]
mod tests;
