//! The page ledger against its model (ledger_model.rs): generated operations of every writer
//! (the title's calls, umem's publications of title views and of committed memory, the extents),
//! valid and refused, with the full state, every return value and every transition compared
//! after each one.

use crate::ledger_model::{Model, MT};
use crate::{seeds, steps, Rng};
use umem::ledger::{Backing, Ledger, State, FRAMES, NUMBER_LIMIT, PAGE};

/// Title addresses of the generated world: `ADDRS` pages from `A` (the title's views), and as
/// many from `C` (committed memory).
pub const A: u64 = 0x10_0000_0000;
pub const C: u64 = 0x30_0000_0000;
pub const ADDRS: u64 = 12;
/// Physical backings the title's allocator hands out again and again (pool offsets, sections).
pub const BACKINGS: u64 = 14;

std::thread_local! {
    /// The title's event stream position of the test on this thread.
    pub static STREAM: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Every test of this binary stamps its transitions with its own thread's stream position.
pub fn stream_source() {
    umem::ledger::set_stream_source(|| STREAM.with(|s| s.get()));
}

pub fn backing(i: u64) -> Backing {
    if i % 3 == 2 {
        Backing::Section(7, i)
    } else {
        Backing::Pool(i * PAGE)
    }
}

/// One generated operation (printed in a failure's trace).
#[derive(Clone, Debug)]
pub enum Op {
    Allocate(Vec<Backing>),
    Free(Vec<u64>),
    Map(u64, Vec<u64>),
    Unmap(u64, u64),
    MapBacking(u64, Backing),
    ShowTitle(u64, Backing),
    HideTitle(u64, u64),
    ShowCommitted(u64, Backing),
    UnmapCommitted(u64, u64),
    FreeCommitted(Vec<Backing>),
    ShowExtent(u64, Vec<Backing>),
    RecordExtent(u64, Vec<Backing>),
    HideExtent(u64),
    ForgetExtent(u64),
    CutExtent(u64, u64, u64),
    SplitExtent(u64, u64, u64),
}

/// The real ledger and its model, driven together.
pub struct Pair {
    pub real: Ledger,
    pub model: Model,
    pub seq: u64,
    /// False when another consumer takes the ledger's transitions (the derived registry under
    /// test): they are not compared here then.
    pub take_transitions: bool,
    /// Every change of what each address showed: (stream position, the birth of the page shown
    /// from then on; 0: nothing), in order.
    pub shown: std::collections::HashMap<u64, Vec<(u64, u64)>>,
}

impl Pair {
    pub fn new(real: Ledger) -> Pair {
        stream_source();
        let mut real = real;
        real.watch_transitions();
        Pair { real, model: Model::default(), seq: 0, take_transitions: true, shown: Default::default() }
    }

    pub fn numbers(&self) -> Vec<u64> {
        let mut n: Vec<u64> = self.model.pages.keys().copied().collect();
        n.sort_unstable();
        n
    }

    /// A page number: mostly a known one, sometimes 0 or one nobody has.
    fn number(&self, r: &mut Rng, zero: bool) -> u64 {
        let known = self.numbers();
        match r.below(12) {
            0 if zero => 0,
            1 => 0x10_0000 + r.below(4096) * FRAMES,
            _ => r.pick(&known).copied().unwrap_or(0x20_0000),
        }
    }

    pub fn generate(&self, r: &mut Rng) -> Op {
        let addr = |r: &mut Rng| A + r.below(ADDRS) * PAGE + if r.chance(1, 40) { 0x1000 } else { 0 };
        let caddr = |r: &mut Rng| C + r.below(ADDRS) * PAGE;
        let chunk = |r: &mut Rng| Backing::Chunk(1 + r.below(2) as u32, r.below(6) * PAGE);
        let extents: Vec<u64> = self.model.extents.keys().copied().collect();
        let extent = |r: &mut Rng| r.pick(&extents).copied().unwrap_or(A);
        match r.below(100) {
            0..=13 => {
                let n = 1 + r.below(3);
                let first = r.below(BACKINGS);
                Op::Allocate((0..n).map(|i| backing((first + i * if r.chance(1, 8) { 0 } else { 1 }) % BACKINGS)).collect())
            }
            14..=23 => Op::Free((0..1 + r.below(3)).map(|_| self.number(r, false)).collect()),
            24..=41 => Op::Map(addr(r), (0..1 + r.below(3)).map(|_| self.number(r, true)).collect()),
            42..=49 => Op::Unmap(addr(r), (1 + r.below(3)) * PAGE - r.below(2) * 0x800),
            50..=55 => Op::MapBacking(addr(r), backing(r.below(BACKINGS))),
            56..=61 => Op::ShowTitle(if r.chance(1, 10) { caddr(r) } else { addr(r) }, if r.chance(1, 12) { chunk(r) } else { backing(r.below(BACKINGS)) }),
            62..=65 => Op::HideTitle(addr(r), (1 + r.below(2)) * PAGE),
            66..=73 => Op::ShowCommitted(if r.chance(1, 10) { addr(r) } else { caddr(r) }, if r.chance(1, 12) { backing(r.below(BACKINGS)) } else { chunk(r) }),
            74..=77 => Op::UnmapCommitted(if r.chance(1, 10) { addr(r) } else { caddr(r) }, (1 + r.below(2)) * PAGE),
            78..=81 => Op::FreeCommitted((0..1 + r.below(2)).map(|_| if r.chance(1, 8) { backing(0) } else { chunk(r) }).collect()),
            82..=86 => {
                let first = r.below(BACKINGS);
                Op::ShowExtent(addr(r), (0..1 + r.below(3)).map(|i| backing((first + i) % BACKINGS)).collect())
            }
            87..=89 => {
                // Mostly what the addresses show (the publication happened), sometimes not.
                let base = addr(r) & !(PAGE - 1);
                let n = 1 + r.below(3);
                Op::RecordExtent(base, (0..n).map(|k| self.model.shown(base + k * PAGE).map(|(_, p)| p.backing).filter(|_| !r.chance(1, 10)).unwrap_or(backing(k))).collect())
            }
            90..=92 => Op::HideExtent(if r.chance(1, 6) { addr(r) } else { extent(r) }),
            93..=94 => Op::ForgetExtent(if r.chance(1, 6) { addr(r) } else { extent(r) }),
            95..=96 => {
                let b = extent(r);
                Op::CutExtent(b, A + r.below(ADDRS + 2) * PAGE, A + r.below(ADDRS + 2) * PAGE)
            }
            _ => {
                let b = extent(r);
                Op::SplitExtent(b, A + r.below(ADDRS + 2) * PAGE, A + r.below(ADDRS + 2) * PAGE)
            }
        }
    }

    /// Applies `op` to both and compares what they answer. The transitions it made, as the model
    /// names them (with each page's birth), for a consumer's model.
    pub fn apply(&mut self, op: &Op) -> Result<Vec<MT>, String> {
        let (l, m) = (&mut self.real, &mut self.model);
        let same = |what: &str, real: String, model: String| if real == model { Ok(()) } else { Err(format!("{what}: the ledger answers {real}, the model {model}")) };
        let sorted = |mut v: Vec<Backing>| {
            v.sort_by_key(|b| format!("{b:?}"));
            v
        };
        match op {
            Op::Allocate(b) => {
                let ok = m.allocate_ok(b);
                match l.allocate(b.len() as u64, |i| b[i as usize]) {
                    Ok(first) if ok => m.allocated(first, b)?,
                    Ok(first) => return Err(format!("allocate accepted ({first:#x}) backings the model refuses: {b:?}")),
                    Err(e) if ok => return Err(format!("allocate refused ({e:?}) backings the model accepts: {b:?}")),
                    Err(_) => {}
                }
            }
            Op::Free(n) => same("free", format!("{:?}", l.free(n).map(sorted).map_err(|_| ())), format!("{:?}", m.free(n).map(sorted)))?,
            Op::Map(at, n) => same("map", format!("{:?}", l.map(*at, n).map_err(|_| ())), format!("{:?}", m.map(*at, n)))?,
            Op::Unmap(at, len) => same("unmap", format!("{:?}", l.unmap(*at, *len).map_err(|_| ())), format!("{:?}", m.unmap(*at, *len)))?,
            Op::MapBacking(at, b) => same("map_backing", format!("{:?}", l.map_backing(*at, *b).map_err(|_| ())), format!("{:?}", m.map_backing(*at, *b)))?,
            Op::ShowTitle(at, b) => {
                same("show_title", format!("{:?}", l.show_title(*at, *b).map_err(|_| ())), format!("{:?}", m.show_title(*at, *b)))?;
                same("take_released", format!("{:?}", l.take_released()), format!("{:?}", std::mem::take(&mut m.released)))?;
            }
            Op::HideTitle(at, len) => {
                same("hide_title", format!("{:?}", l.hide_title(*at, *len).map_err(|_| ())), format!("{:?}", m.hide_title(*at, *len)))?;
                same("take_released", format!("{:?}", l.take_released()), format!("{:?}", std::mem::take(&mut m.released)))?;
            }
            Op::ShowCommitted(at, b) => {
                let real = l.show_committed(*at, *b).map_err(|_| ());
                let model = m.show_committed(*at, *b, || l.number_of(*b));
                if let Err(e) = &model {
                    if !e.is_empty() {
                        return Err(e.clone());
                    }
                }
                same("show_committed", format!("{real:?}"), format!("{:?}", model.map_err(|_| ())))?;
            }
            Op::UnmapCommitted(at, len) => same("unmap_committed", format!("{:?}", l.unmap_committed(*at, *len).map_err(|_| ())), format!("{:?}", m.unmap_committed(*at, *len)))?,
            Op::FreeCommitted(b) => same("free_committed", format!("{:?}", sorted(l.free_committed(b))), format!("{:?}", sorted(m.free_committed(b))))?,
            Op::ShowExtent(base, b) => same("show_extent", format!("{:?}", l.show_extent(*base, b).map_err(|_| ())), format!("{:?}", m.show_extent(*base, b)))?,
            Op::RecordExtent(base, b) => same("record_extent", format!("{:?}", l.record_extent(*base, b).map_err(|_| ())), format!("{:?}", m.record_extent(*base, b)))?,
            Op::HideExtent(base) => same("hide_extent", format!("{:?}", l.hide_extent(*base)), format!("{:?}", m.hide_extent(*base)))?,
            Op::ForgetExtent(base) => same("forget_extent", format!("{:?}", l.forget_extent(*base)), format!("{:?}", m.forget_extent(*base)))?,
            Op::CutExtent(base, from, to) => same("cut_extent", format!("{:?}", l.cut_extent(*base, *from, *to)), format!("{:?}", m.cut_extent(*base, *from, *to)))?,
            Op::SplitExtent(base, from, to) => same("split_extent", format!("{:?}", l.split_extent(*base, *from, *to)), format!("{:?}", m.split_extent(*base, *from, *to)))?,
        }
        self.compare()
    }

    /// The transitions since the last call and the whole state, compared.
    fn compare(&mut self) -> Result<Vec<MT>, String> {
        let (l, m) = (&mut self.real, &mut self.model);
        let stream = STREAM.with(|s| s.get());
        let model = m.take();
        if self.take_transitions {
            let real = l.take_transitions();
            if real.len() != model.len() {
                return Err(format!("{} transitions, the model expects {}: {real:?} against {model:?}", real.len(), model.len()));
            }
            for (i, (t, e)) in real.iter().zip(&model).enumerate() {
                if (t.addr, t.number, t.gen, t.kind) != (e.addr, e.number, e.gen, e.kind) || t.seq != self.seq + 1 + i as u64 || t.stream != stream {
                    return Err(format!("transition {t:?}, the model expects {e:?} at seq {} stream {stream}", self.seq + 1 + i as u64));
                }
            }
        }
        self.seq += model.len() as u64;
        for t in &model {
            match t.kind {
                umem::ledger::TransitionKind::Shown => self.shown.entry(t.addr).or_default().push((stream, t.birth)),
                umem::ledger::TransitionKind::Hidden => self.shown.entry(t.addr).or_default().push((stream, 0)),
                umem::ledger::TransitionKind::Freed => {}
            }
        }
        if l.seq() != self.seq {
            return Err(format!("seq {} after {} transitions", l.seq(), self.seq));
        }
        // (An extent over an address showing nothing is a state the contract allows between
        // umem's hiding of a view's pages and xmem's removal of its extent: the generator makes
        // it. Every other finding of the ledger's own check is an error.)
        let uncovered = m.extents.iter().any(|(&b, &len)| (0..len / PAGE).any(|k| !m.at.contains_key(&(b + k * PAGE))));
        if let Err(e) = l.check() {
            if !(uncovered && e.starts_with("extent")) {
                return Err(format!("the ledger's own check: {e}"));
            }
        }
        m.check()?;
        if l.len() != m.pages.len() {
            return Err(format!("{} pages, the model holds {}", l.len(), m.pages.len()));
        }
        for (&n, p) in &m.pages {
            let Some(q) = l.page(n) else { return Err(format!("page {n:#x} of the model is not in the ledger")) };
            let state = if p.freed { State::FreedShown } else { State::Owned };
            if (q.backing, q.state, q.gen, q.born, &q.views) != (p.backing, state, p.gen, p.birth, &p.views) {
                return Err(format!("page {n:#x}: {q:?}, the model holds {p:?}"));
            }
            if l.number_of(p.backing) != Some(n) {
                return Err(format!("backing {:?} names {:?}, not page {n:#x}", p.backing, l.number_of(p.backing)));
            }
        }
        for base in [A, C] {
            for i in 0..ADDRS {
                let a = base + i * PAGE;
                if l.shown_at(a + 0x123).map(|(n, _)| n) != m.shown(a).map(|(n, _)| n) {
                    return Err(format!("{a:#x} shows {:?}, the model {:?}", l.shown_at(a).map(|(n, _)| n), m.shown(a).map(|(n, _)| n)));
                }
            }
        }
        // What the title did to each address after each position of its stream.
        for base in [A, C] {
            for i in 0..ADDRS {
                let a = base + i * PAGE;
                let all = self.shown.get(&a).map_or(&[][..], |v| &v[..]);
                for position in [0, stream / 2, stream.saturating_sub(2), stream.saturating_sub(1), stream] {
                    let was = all.iter().rev().find(|c| c.0 <= position).map_or(0, |c| c.1);
                    let now = all.last().map_or(0, |c| c.1);
                    let later = all.iter().filter(|c| c.0 > position).count();
                    match l.changed_after(a + 0x40, position) {
                        Some(umem::ledger::Change::Unknown) if later > umem::ledger::HISTORY => {}
                        Some(umem::ledger::Change::Changed { was: w, now: n, at }) if w == was && n == now && was != 0 && was != now && at > position => {}
                        None if was == 0 || was == now => {}
                        got => return Err(format!("changed_after({a:#x}, {position}) = {got:?}; the address showed {was:#x} then, {now:#x} now, {later} changes since")),
                    }
                }
            }
        }
        let extents: Vec<(u64, u64)> = l.extents().collect();
        let expected: Vec<(u64, u64)> = m.extents.iter().map(|(&b, &l)| (b, l)).collect();
        if extents != expected {
            return Err(format!("extents {extents:x?}, the model holds {expected:x?}"));
        }
        Ok(model)
    }
}

/// Runs `steps` generated operations from `seed`; the failure names the seed, the step and the
/// last operations.
fn run(seed: u64, steps: u64, ledger: Ledger) {
    let mut r = Rng::new(seed);
    let mut p = Pair::new(ledger);
    let mut trace: std::collections::VecDeque<Op> = std::collections::VecDeque::new();
    for step in 0..steps {
        if r.chance(1, 3) {
            STREAM.with(|s| s.set(s.get() + r.below(3)));
        }
        let op = p.generate(&mut r);
        trace.push_back(op.clone());
        if trace.len() > 12 {
            trace.pop_front();
        }
        if let Err(e) = p.apply(&op) {
            panic!("ledger conformance: seed {seed:#x} step {step}: {e}\nlast operations: {trace:#x?}\nrerun: XUMA_CONFORMANCE_SEED={seed:#x} cargo test --release -p umem --test conformance ledger");
        }
    }
}

const SEEDS: [u64; 6] = [0x1, 0xc0ffee, 0x5eed_0001, 0x9e37_79b9_7f4a_7c15, 0xdead_beef_0bad_f00d, 0x2026_1211];

#[test]
fn ledger_generated_operations_match_the_model() {
    for seed in seeds(&SEEDS) {
        run(seed, steps(20_000), Ledger::new());
    }
}

/// The same once the numbers ran out and are taken from the free runs below the title's limit
/// (the title keeps 21 bits of a number): the ledger starts a few pages before the limit.
#[test]
fn ledger_generated_operations_match_the_model_past_the_number_limit() {
    for seed in seeds(&SEEDS) {
        run(seed, steps(20_000), Ledger::starting_at(NUMBER_LIMIT - 5 * FRAMES));
    }
}

/// D4: the title's free of a list that names a page twice, or a page it freed already, is refused
/// whole (it was a panic under the ledger's lock for a page shown nowhere, and a second `Freed`
/// for a page still shown).
#[test]
fn a_free_naming_a_page_twice_or_a_freed_page_is_refused_whole() {
    let mut p = Pair::new(Ledger::new());
    p.apply(&Op::Allocate(vec![backing(0), backing(1), backing(3)])).unwrap();
    let n = p.numbers();
    p.apply(&Op::Map(A, vec![n[1]])).unwrap();
    p.apply(&Op::Free(vec![n[0], n[0]])).unwrap();
    assert!(p.real.page(n[0]).is_some(), "a refused free changes nothing");
    p.apply(&Op::Free(vec![n[1]])).unwrap();
    p.apply(&Op::Free(vec![n[2], n[1]])).unwrap();
    assert!(p.real.page(n[2]).is_some(), "a refused free changes nothing");
}

/// D5: a cut that lies outside the extent leaves it as it is (it grew or moved to the cut).
#[test]
fn a_split_outside_the_extent_changes_nothing() {
    let mut p = Pair::new(Ledger::new());
    p.apply(&Op::Allocate(vec![backing(0), backing(1)])).unwrap();
    p.apply(&Op::ShowExtent(A + 2 * PAGE, vec![backing(0), backing(1)])).unwrap();
    p.apply(&Op::SplitExtent(A + 2 * PAGE, A + 6 * PAGE, A + 7 * PAGE)).unwrap();
    p.apply(&Op::SplitExtent(A + 2 * PAGE, A, A + PAGE)).unwrap();
    assert_eq!(p.real.extents().collect::<Vec<_>>(), vec![(A + 2 * PAGE, 2 * PAGE)]);
}

/// D6: a view of a section whose backing no page has is refused before anything changes (the
/// extent was recorded over an address showing nothing: the ledger's own check failed).
#[test]
fn an_extent_over_an_unknown_backing_is_refused_whole() {
    let mut p = Pair::new(Ledger::new());
    p.apply(&Op::Allocate(vec![backing(0)])).unwrap();
    p.apply(&Op::ShowExtent(A, vec![backing(0), backing(1)])).unwrap();
    assert!(p.real.shown_at(A).is_none() && p.real.extents().next().is_none());
}
