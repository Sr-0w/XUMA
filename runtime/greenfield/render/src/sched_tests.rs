//! The scheduler against a model of the console's queue semantics: every stream of a small
//! alphabet (two and three queues, value waits, label writes, fence waits and signals, presents,
//! CPU stores and fence signals, GPU completions, polls), and generated longer ones.
//!
//! The model follows the stream the title sent and the serial order the scheduler chose, and
//! checks at each step:
//! * **order**: what is submitted, signalled or presented is, for its queue, exactly the next
//!   thing the title sent on it (nothing lost, twice or out of order);
//! * **waits**: a value wait that runs holds for the value its address has at that point of the
//!   serial order (the label writes submitted before it, in order, over title memory); a fence
//!   wait that is passed was reached by a Signal placed before it, the fence's start or a CPU
//!   signal; unless the queue was given up;
//! * **no queue waits on a met wait**: whenever the scheduler stops, the next thing of every
//!   queue that has something left is a wait that is not met (so nothing the console could run
//!   stays held, and a stream the console finishes is finished here);
//! * **the given-up limit**: a queue is given up only when its first wait stayed unmet for more
//!   than the limit of Executes.

use super::*;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Call {
    Draw,
    Write(u64, u64),
    Wait(u64, u32, u64),
}

#[derive(Clone, Debug)]
struct List {
    id: u64,
    calls: Rc<Vec<Call>>,
}

impl Work for List {
    type Rec = [Call];
    fn id(&self) -> u64 {
        self.id
    }
    fn rec(&self) -> &[Call] {
        &self.calls
    }
    fn calls(&self) -> usize {
        self.calls.len()
    }
    fn ops(&self, from: usize, f: &mut dyn FnMut(usize, Op) -> bool) {
        for (k, c) in self.calls.iter().enumerate().skip(from) {
            let op = match *c {
                Call::Draw => continue,
                Call::Write(address, value) => Op::Write { address, value },
                Call::Wait(address, op, value) => Op::Wait { address, op, value, wide: true, mask: u64::MAX },
            };
            if !f(k, op) {
                return;
            }
        }
    }
}

impl Keep<List> for List {
    fn keep(&self) -> List {
        self.clone()
    }
}

/// What the title sends and does, and what the GPU and the owner do in between.
#[derive(Clone, Debug)]
enum Event {
    Execute(u64, Vec<Vec<Call>>),
    Signal(u64, u64),
    Wait(u64, u64, u64),
    Present(u64),
    CpuStore(u64, u64),
    CpuFence(u64, u64),
    /// The GPU completes everything submitted so far.
    Complete,
    Poll,
}

/// What the title sent on a queue, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Item {
    Call(u64, usize, Call),
    Signal(u64, u64),
    Wait(u64, u64),
    Present(u64),
}

#[derive(Default)]
struct Model {
    /// Per queue: what was sent, how much of it ran, the Execute count when it last moved,
    /// whether it was given up.
    queues: HashMap<u64, (Vec<Item>, usize, u64, bool)>,
    list_queue: HashMap<u64, u64>,
    /// The event each list was sent at (its Execute).
    list_sent: HashMap<u64, u64>,
    memory: HashMap<u64, u64>,
    fences: HashMap<u64, u64>,
    /// Label writes submitted and not completed: (serial, address, value), in order.
    flight: Vec<(u64, u64, u64)>,
    serial: u64,
    done: u64,
    executes: u64,
    limit: u64,
    error: Option<String>,
    ran: u64,
    gave_up: u64,
    /// Queues that passed a fence Wait since their last run: their next run must be ordered
    /// behind what came before, and no other run is.
    waited: std::collections::HashSet<u64>,
    ordered_runs: u64,
}

impl Model {
    fn fail(&mut self, what: String) {
        self.error.get_or_insert(what);
    }

    /// The value `address` has at the end of the serial order so far.
    fn value(&self, address: u64) -> u64 {
        self.flight.iter().rev().find(|w| w.1 == address).map(|w| w.2).unwrap_or_else(|| self.memory.get(&address).copied().unwrap_or(0))
    }

    /// The next thing of queue `q` once the fence waits that are met (or given up) are passed.
    fn next(&mut self, q: u64) -> Option<Item> {
        let fences = self.fences.clone();
        let (items, at, moved, forced) = self.queues.get_mut(&q)?;
        while let Some(Item::Wait(f, v)) = items.get(*at) {
            if !(*forced || fences.get(f).is_some_and(|r| r >= v)) {
                break;
            }
            *at += 1;
            *moved = self.executes;
            self.waited.insert(q);
        }
        if *at == items.len() {
            *forced = false;
        }
        items.get(*at).copied()
    }

    fn step(&mut self, q: u64) {
        let executes = self.executes;
        if let Some((items, at, moved, forced)) = self.queues.get_mut(&q) {
            *at += 1;
            *moved = executes;
            if *at == items.len() {
                *forced = false;
            }
        }
        self.ran += 1;
    }

    /// Whether the next thing of queue `q` is a wait that is not met (or nothing is left).
    fn blocked(&mut self, q: u64) -> bool {
        match self.next(q) {
            None => true,
            Some(Item::Wait(..)) => true,
            Some(Item::Call(_, _, Call::Wait(a, op, v))) => !wait_holds(op, v, self.value(a), true),
            Some(_) => false,
        }
    }

    /// Every queue that has something left waits on a wait that is not met.
    fn quiescent(&mut self) {
        let queues: Vec<u64> = self.queues.keys().copied().collect();
        for q in queues {
            if !self.blocked(q) {
                let next = self.next(q);
                self.fail(format!("queue {q} is held though its next item could run: {next:?}"));
            }
        }
    }
}

impl Host<[Call], u64> for Model {
    fn read(&mut self, address: u64, _wide: bool) -> Option<u64> {
        Some(self.memory.get(&address).copied().unwrap_or(0))
    }

    fn completed(&mut self) -> u64 {
        self.done
    }

    fn submit(&mut self, runs: &[Run<'_, [Call]>]) -> u64 {
        self.serial += 1;
        let serial = self.serial;
        if runs.is_empty() {
            self.fail("an empty submission".into());
        }
        for r in runs {
            let Some(&q) = self.list_queue.get(&r.id) else {
                self.fail(format!("list {} was never sent", r.id));
                continue;
            };
            if r.range.is_empty() {
                self.fail(format!("list {}: an empty run", r.id));
            }
            let _ = self.next(q);
            let waited = self.waited.remove(&q);
            if waited != r.ordered {
                self.fail(format!("queue {q}: list {} run ordered {} after a fence wait {waited}", r.id, r.ordered));
            }
            self.ordered_runs += u64::from(r.ordered);
            if self.list_sent.get(&r.id) != Some(&r.sent) {
                self.fail(format!("list {} submitted as sent at {}, the title sent it at {:?}", r.id, r.sent, self.list_sent.get(&r.id)));
            }
            for k in r.range.clone() {
                let call = r.rec[k];
                match self.next(q) {
                    Some(Item::Call(id, at, c)) if (id, at, c) == (r.id, k, call) => {}
                    other => self.fail(format!("queue {q}: call {k} of list {} ({call:?}) submitted when its next item is {other:?}", r.id)),
                }
                let forced = self.queues.get(&q).is_some_and(|x| x.3);
                match call {
                    Call::Wait(a, op, v) if !forced && !wait_holds(op, v, self.value(a), true) => {
                        self.fail(format!("queue {q}: the wait at call {k} of list {} runs with {a:#x} = {} in the serial order", r.id, self.value(a)));
                    }
                    Call::Write(a, v) => self.flight.push((serial, a, v)),
                    _ => {}
                }
                self.step(q);
            }
        }
        serial
    }

    fn signal(&mut self, fence: u64, value: u64) {
        let queues: Vec<u64> = self.queues.keys().copied().collect();
        match queues.into_iter().find(|&q| self.next(q) == Some(Item::Signal(fence, value))) {
            Some(q) => self.step(q),
            None => self.fail(format!("signal of fence {fence} to {value} is no queue's next item")),
        }
        let r = self.fences.entry(fence).or_insert(0);
        *r = (*r).max(value);
    }

    fn present(&mut self, present: u64) {
        let queues: Vec<u64> = self.queues.keys().copied().collect();
        match queues.into_iter().find(|&q| self.next(q) == Some(Item::Present(present))) {
            Some(q) => self.step(q),
            None => self.fail(format!("present {present} is no queue's next item")),
        }
    }

    fn given_up(&mut self, queue: u64, _items: usize) {
        self.gave_up += 1;
        let (executes, limit) = (self.executes, self.limit);
        match self.queues.get_mut(&queue) {
            Some((_, _, moved, forced)) => {
                let waited = executes.saturating_sub(*moved);
                *forced = true;
                if waited <= limit {
                    self.fail(format!("queue {queue} given up after {waited} Executes behind its wait (limit {limit})"));
                }
            }
            None => self.fail(format!("queue {queue} given up, which holds nothing")),
        }
    }
}

/// Runs `events` through a scheduler with limit `limit`; the first violation, or the model at
/// the end.
fn run(events: &[Event], limit: u64) -> Result<Model, String> {
    let mut m = Model { limit, ..Default::default() };
    let mut s: Sched<List, u64> = Sched::new(limit);
    m.fences.insert(1, 0);
    s.fence_made(1, 0);
    let mut next_list = 0u64;
    for (i, e) in events.iter().enumerate() {
        let mut settled = true;
        match e {
            Event::Execute(q, lists) => {
                m.executes += 1;
                let lists: Vec<List> = lists
                    .iter()
                    .map(|calls| {
                        next_list += 1;
                        m.list_queue.insert(next_list, *q);
                        m.list_sent.insert(next_list, i as u64);
                        let sent = &mut m.queues.entry(*q).or_default().0;
                        sent.extend(calls.iter().enumerate().map(|(k, c)| Item::Call(next_list, k, *c)));
                        List { id: next_list, calls: Rc::new(calls.clone()) }
                    })
                    .collect();
                s.execute(&mut m, *q, &lists, i as u64);
            }
            Event::Signal(q, v) => {
                m.queues.entry(*q).or_default().0.push(Item::Signal(1, *v));
                s.signal(&mut m, *q, 1, *v);
            }
            Event::Wait(q, f, v) => {
                m.queues.entry(*q).or_default().0.push(Item::Wait(*f, *v));
                s.wait(&mut m, *q, *f, *v);
            }
            Event::Present(q) => {
                m.queues.entry(*q).or_default().0.push(Item::Present(i as u64));
                s.present(&mut m, *q, i as u64);
            }
            Event::CpuStore(a, v) => {
                m.memory.insert(*a, *v);
                settled = false;
            }
            Event::CpuFence(f, v) => {
                let r = m.fences.entry(*f).or_insert(0);
                *r = (*r).max(*v);
                s.fence_signal(&mut m, *f, *v);
            }
            Event::Complete => {
                for (_, a, v) in std::mem::take(&mut m.flight) {
                    m.memory.insert(a, v);
                }
                m.done = m.serial;
                settled = false;
            }
            Event::Poll => s.poll(&mut m),
        }
        if settled {
            m.quiescent();
        }
        if let Some(e) = m.error.take() {
            return Err(format!("event {i}: {e}"));
        }
        let left: usize = m.queues.values().map(|q| q.0[q.1..].iter().filter(|x| !matches!(x, Item::Wait(..))).count()).sum();
        if (left == 0) != !s.holding() && settled && left == 0 {
            // (Fence waits passed are not items the scheduler keeps.)
            let waits: usize = m.queues.values().map(|q| q.0[q.1..].len()).sum();
            if waits == 0 && s.holding() {
                return Err(format!("event {i}: the scheduler holds {} items, the model none", s.held_items()));
            }
        }
    }
    Ok(m)
}

const A: u64 = 0x1000;

/// What one queue may send in one event (the fence is fence 1; `n`: a Signal's value).
fn alphabet(q: u64, n: u64) -> Vec<Event> {
    use Call::*;
    vec![
        Event::Execute(q, vec![vec![Draw]]),
        Event::Execute(q, vec![vec![Wait(A, 7, 1), Draw]]),
        Event::Execute(q, vec![vec![Draw, Write(A, 1)]]),
        Event::Execute(q, vec![vec![Write(A, 1), Wait(A, 3, 2), Draw]]),
        Event::Execute(q, vec![vec![Wait(A, 3, 2), Draw], vec![Draw]]),
        Event::Execute(q, vec![vec![Write(A, 2), Wait(A, 3, 2), Write(A, 0)]]),
        Event::Execute(q, vec![vec![]]),
        Event::Signal(q, n),
        Event::Wait(q, 1, 1),
        Event::Wait(q, 1, 3),
        Event::Present(q),
    ]
}

fn globals() -> Vec<Event> {
    vec![Event::CpuStore(A, 2), Event::CpuStore(A, 0), Event::CpuStore(A, 1), Event::CpuFence(1, 9), Event::Complete, Event::Poll]
}

/// The end of every stream: the GPU completes, the owner polls; then the title's CPU answers
/// what is left, in steps.
fn tail() -> Vec<Event> {
    vec![Event::Complete, Event::Poll, Event::CpuStore(A, 2), Event::Poll, Event::CpuFence(1, 9), Event::Complete, Event::Poll, Event::CpuStore(A, 1), Event::Poll]
}

/// Every order of `a` and `b` that keeps each one's own order.
fn interleavings(a: &[Event], b: &[Event], out: &mut Vec<Vec<Event>>, cur: &mut Vec<Event>) {
    if a.is_empty() && b.is_empty() {
        out.push(cur.clone());
        return;
    }
    if let Some((x, rest)) = a.split_first() {
        cur.push(x.clone());
        interleavings(rest, b, out, cur);
        cur.pop();
    }
    if let Some((x, rest)) = b.split_first() {
        cur.push(x.clone());
        interleavings(a, rest, out, cur);
        cur.pop();
    }
}

fn check(events: &[Event], limit: u64) -> Model {
    match run(events, limit) {
        Ok(m) => m,
        Err(e) => panic!("scheduler conformance: {e}\nstream:\n  {}", events.iter().map(|e| format!("{e:?}")).collect::<Vec<_>>().join("\n  ")),
    }
}

/// Every stream of two queues with up to two events each, in every interleaving, with one event
/// of the title's CPU, the GPU or the owner at every place, and the common tail.
#[test]
fn every_small_stream_of_two_queues_matches_the_console_model() {
    let programs = |q: u64, base: u64| -> Vec<Vec<Event>> {
        let one = alphabet(q, base + 1);
        let mut all: Vec<Vec<Event>> = vec![vec![]];
        all.extend(one.iter().map(|e| vec![e.clone()]));
        for first in &one {
            for second in alphabet(q, base + 2) {
                all.push(vec![first.clone(), second]);
            }
        }
        all
    };
    let (mut streams, mut ran, mut held_at_end) = (0u64, 0u64, 0u64);
    for a in programs(1, 0) {
        for b in programs(2, 2) {
            let mut orders = Vec::new();
            interleavings(&a, &b, &mut orders, &mut Vec::new());
            for order in orders {
                for at in 0..=order.len() {
                    for g in std::iter::once(None).chain(globals().into_iter().map(Some)) {
                        if g.is_none() && at > 0 {
                            continue;
                        }
                        let mut events = order.clone();
                        if let Some(g) = g {
                            events.insert(at, g);
                        }
                        events.extend(tail());
                        let m = check(&events, HOLD_LIMIT);
                        streams += 1;
                        ran += m.ran;
                        held_at_end += u64::from(m.queues.values().any(|q| q.1 < q.0.len()));
                    }
                }
            }
        }
    }
    assert!(streams > 300_000 && ran > 1_000_000 && held_at_end > 1000, "{streams} streams, {ran} items run, {held_at_end} streams end with a queue held");
}

/// Three queues, one event each, every order, two events of the CPU, the GPU or the owner.
#[test]
fn every_small_stream_of_three_queues_matches_the_console_model() {
    let mut streams = 0u64;
    for a in alphabet(1, 1) {
        for b in alphabet(2, 2) {
            for c in alphabet(3, 3) {
                let base = [a.clone(), b.clone(), c.clone()];
                for order in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
                    let order: Vec<Event> = order.iter().map(|&i| base[i].clone()).collect();
                    for g1 in globals() {
                        for at1 in 0..=3 {
                            for g2 in globals() {
                                let mut events = order.clone();
                                events.insert(at1, g1.clone());
                                events.push(g2);
                                events.extend(tail());
                                check(&events, HOLD_LIMIT);
                                streams += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(streams > 1_000_000, "{streams} streams");
}

/// Generated longer streams, with a small limit: queues are given up, and only when their
/// first wait stayed unmet past the limit.
#[test]
fn generated_streams_match_the_console_model() {
    let mut gave_up = 0;
    for seed in [0x1u64, 0xc0ffee, 0x2026_1212, 0x9e37_79b9_7f4a_7c15, 0x5eed] {
        let mut state = seed;
        let mut below = |n: u64| {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            (z ^ (z >> 31)) % n
        };
        for _ in 0..400 {
            let mut events = Vec::new();
            let mut signal = 0;
            for _ in 0..(20 + below(60)) {
                let q = 1 + below(3);
                events.push(match below(20) {
                    0..=7 => {
                        let lists = (0..1 + below(2))
                            .map(|_| {
                                (0..below(5))
                                    .map(|_| match below(6) {
                                        0 | 1 => Call::Draw,
                                        2 | 3 => Call::Write(A + below(2) * 8, below(3)),
                                        _ => Call::Wait(A + below(2) * 8, [3, 7, 6, 5][below(4) as usize], below(3)),
                                    })
                                    .collect()
                            })
                            .collect();
                        Event::Execute(q, lists)
                    }
                    8 | 9 => {
                        signal += 1;
                        Event::Signal(q, signal)
                    }
                    10 | 11 => Event::Wait(q, 1, 1 + below(signal + 2)),
                    12 => Event::Present(q),
                    13 | 14 => Event::CpuStore(A + below(2) * 8, below(3)),
                    15 => Event::CpuFence(1, 1 + below(signal + 2)),
                    16 | 17 => Event::Complete,
                    _ => Event::Poll,
                });
            }
            events.extend(tail());
            gave_up += check(&events, 6).gave_up;
        }
    }
    assert!(gave_up > 50, "{gave_up} queues given up");
}

/// A queue that goes on from wait to wait is not given up: the limit counts from its last move
/// (it counted from the moment the queue first held something, so a queue never empty for the
/// limit of Executes had its waits taken as met).
#[test]
fn a_queue_that_keeps_moving_is_not_given_up() {
    // Queue 1 waits for value 1; then, each round, it sends the wait for the next value before
    // queue 2 writes the value its first wait is waiting for: it always holds something.
    let mut events = vec![Event::Execute(1, vec![vec![Call::Wait(A, 3, 1), Call::Draw]])];
    for round in 1..40u64 {
        events.push(Event::Execute(1, vec![vec![Call::Wait(A, 3, round + 1), Call::Draw]]));
        events.push(Event::Execute(2, vec![vec![Call::Write(A, round)]]));
    }
    events.extend([Event::Complete, Event::Poll]);
    let m = check(&events, 6);
    assert_eq!(m.gave_up, 0);
}

/// A wait is read at its place in the serial order: a label write of the same submission, or one
/// in flight, that does not meet it holds the queue even when title memory, now, would meet it.
#[test]
fn a_wait_behind_a_write_that_does_not_meet_it_holds() {
    use Call::*;
    // Memory holds 2; the list writes 1 and then waits for 2: the wait reads 1.
    let m = check(&[Event::CpuStore(A, 2), Event::Execute(1, vec![vec![Write(A, 1), Wait(A, 3, 2), Draw]]), Event::Poll], HOLD_LIMIT);
    assert_eq!(m.queues[&1].1, 1, "the write ran, the wait holds");
    // The same with the write in flight from another queue's Execute.
    let m = check(&[Event::CpuStore(A, 2), Event::Execute(2, vec![vec![Write(A, 1)]]), Event::Execute(1, vec![vec![Wait(A, 3, 2), Draw]]), Event::Poll], HOLD_LIMIT);
    assert_eq!(m.queues[&1].1, 0);
}

#[test]
fn a_label_write_answers_waits_only_while_in_flight() {
    let mut l = Labels::default();
    l.wrote(0x1000, 7, 3);
    l.wrote(0x2000, 9, 4);
    l.retire(2);
    assert_eq!((l.in_flight(0x1000), l.in_flight(0x2000)), (Some(7), Some(9)));
    l.retire(3);
    assert_eq!((l.in_flight(0x1000), l.in_flight(0x2000)), (None, Some(9)), "submission 3 completed: memory holds its write");
    l.wrote(0x2000, 11, 6);
    l.retire(5);
    assert_eq!(l.in_flight(0x2000), Some(11));
    l.retire(6);
    assert_eq!(l.in_flight(0x2000), None);
}

/// Queue 2 waits for queue 1's Signal: the run after the wait is ordered behind what came before
/// (on the console the queue runs nothing until the fence is reached); a queue's next Execute
/// without a wait is not.
#[test]
fn the_run_after_a_fence_wait_is_ordered() {
    use Call::*;
    let m = check(&[Event::Wait(2, 1, 1), Event::Execute(2, vec![vec![Draw]]), Event::Execute(1, vec![vec![Draw]]), Event::Signal(1, 1), Event::Execute(2, vec![vec![Draw]]), Event::Poll], HOLD_LIMIT);
    assert_eq!(m.ordered_runs, 1);
    let m = check(&[Event::Execute(1, vec![vec![Draw]]), Event::Execute(1, vec![vec![Draw]])], HOLD_LIMIT);
    assert_eq!(m.ordered_runs, 0, "Executes of one queue: no boundary of their own on the console");
}

/// A 32-bit wait compares the memory value under its mask (`(value & mask) <cmp> reference`).
#[test]
fn a_value_wait_compares_under_its_mask() {
    struct One;
    impl Work for One {
        type Rec = [Call];
        fn id(&self) -> u64 {
            1
        }
        fn rec(&self) -> &[Call] {
            &[]
        }
        fn calls(&self) -> usize {
            1
        }
        fn ops(&self, _: usize, f: &mut dyn FnMut(usize, Op) -> bool) {
            f(0, Op::Wait { address: A, op: 3, value: 0x5, wide: false, mask: 0xFF });
        }
    }
    let mut m = Model::default();
    m.memory.insert(A, 0xAB05);
    let mut s: Sched<One, u64> = Sched::new(HOLD_LIMIT);
    let (run, _, cut) = s.runnable(&mut m, &[(&One, 0, 0)], false);
    assert!(cut.is_none() && run.len() == 1, "0xAB05 & 0xFF == 5: met");
    assert_eq!(s.census.memory, 1);
}

#[test]
fn value_wait_compares() {
    assert!(wait_holds(7, 5, 5, false) && wait_holds(7, 5, 6, true) && !wait_holds(7, 5, 4, true));
    assert!(wait_holds(3, 0x1_0000_0005, 5, false), "a 32-bit wait compares the low words");
    assert!(!wait_holds(3, 0x1_0000_0005, 5, true));
    assert!(!wait_holds(1, 0, 0, true) && wait_holds(6, 1, 2, true) && wait_holds(2, 2, 1, true) && wait_holds(4, 2, 2, true) && wait_holds(5, 2, 3, true));
}
