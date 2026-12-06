//! `XUMA_TEXPATH=1` (off by default): the path of every texture filled from title memory, stage
//! by stage with timestamps, to tell which stage holds the time when textures appear late after a
//! scene change (docs/xuma/texture-latency.md; PLAN.md, validation criterion of M4 and pass C).
//!
//! Layers and how a texture is keyed across them. The renderer names a texture by its id and knows
//! its title range (the range its derived registration covers, `umem::derived`). DirectStorage
//! names bytes by title address or by the title's physical page numbers, and the ledger names pages
//! by number and address. The instrument keeps **times of events** per 64 KiB page, by page number
//! and by address (when a request for it was enqueued, started and done; when the ledger showed
//! it), and never which page is where: when the renderer reports a fill of a texture, the pages
//! under its range are asked of the ledger (the one authority, contract C0) and their event times
//! are read. No page fact is mirrored.
//!
//! Stages of one texture (microseconds since the process started; 0: not seen):
//! `ds_enqueued` (first request over its pages) -> `ds_started` -> `ds_done` (last request done)
//! -> `pages` (last page shown by the ledger) -> `made` (Vulkan image) -> `fill_first` (first fill
//! recorded, perhaps partial) -> `fill_full` (first fill of all of its memory) -> `published`
//! (first descriptor slot showing it) -> `use_submitted` / `use_done` (the first submission made
//! after it was published with all its contents, and its completion on the GPU).
//!
//! Cost when off: one load of a `OnceLock<bool>` per hook. When on: one mutex, a few hash lookups
//! per event, and the ledger's lock once per fill.

use crate::ledger::PAGE;
use std::collections::HashMap;
use std::sync::Mutex;

/// `XUMA_TEXPATH=1`, read once.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_TEXPATH").is_ok_and(|v| v == "1"))
}

pub(crate) fn now_us() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64 + 1
}

/// What a DirectStorage request writes.
pub enum Dest<'a> {
    /// Title addresses.
    Range(u64, u64),
    /// The title's physical page numbers (the ledger's numbers).
    Pages(&'a [usize]),
}

/// Event times of one page (0: none).
#[derive(Clone, Default)]
struct PageTimes {
    /// The enqueue and start of the first request over it since it was last consumed by a fill,
    /// and the end of the last one.
    enqueued: u64,
    started: u64,
    done: u64,
    /// The requests over it since then: (request number, enqueued, done, the title bytes written:
    /// address and length, 0 and 0 for a page list), at most `PAGE_REQUESTS`.
    requests: Vec<(u32, u64, u64, u64, u64)>,
}

/// Requests kept per page between two fills (more are counted through the first ones' times only).
const PAGE_REQUESTS: usize = 8;

/// One texture's path.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct Tex {
    pub id: u64,
    pub addr: u64,
    pub len: u64,
    pub in_place: bool,
    pub ds_enqueued: u64,
    pub ds_started: u64,
    pub ds_done: u64,
    pub pages: u64,
    pub made: u64,
    pub fill_first: u64,
    pub fill_full: u64,
    pub published: u64,
    pub use_serial: u64,
    pub use_submitted: u64,
    pub use_done: u64,
    pub gone: u64,
    /// Fills recorded, of those partial ones; fills refused (memory not there), put off by the
    /// refresh budget, put off because nothing names it, put off because the fill ring was full;
    /// retries that came by a timer alone; invalidations by a page change.
    pub fills: u32,
    pub partial: u32,
    pub refused: u32,
    pub budget_waits: u32,
    pub unnamed_waits: u32,
    pub ring_waits: u32,
    pub timer_retries: u32,
    pub invalidated: u32,
    /// When it was first put off by the budget, and by a refusal (0: never).
    pub first_budget_wait: u64,
    pub first_refused: u64,
    /// Pages of its range the ledger did not know at its last fill (unledgered or holes).
    pub pages_unknown: u32,
    /// Fills that cannot be made for its shape (`Prepared::Never`), and times it left the write
    /// watch without a fill (nothing brings it back).
    pub never: u32,
    pub unwatched: u32,
    /// Its last fill, and the end of a DirectStorage request over its pages that came after it and
    /// that no later fill read (0: none): bytes that landed after the contents were taken.
    pub fill_last: u64,
    pub late_bytes: u64,
    /// Why it went (`Gone`), 0 while alive.
    pub gone_why: u8,
    /// Its DirectStorage requests, to tell the title's own pacing from our queue: how many; when
    /// the last one was enqueued (the first: `ds_enqueued`); the largest time between two
    /// consecutive requests the title issued for it; the largest and the summed enqueue -> done
    /// of its requests.
    pub ds_requests: u32,
    pub ds_last_enqueued: u64,
    pub ds_gap_max: u64,
    pub ds_delay_max: u64,
    pub ds_delay_sum: u64,
    /// The GPU writes it (render target, depth, unordered access), and why it has no contents in
    /// title memory to fill from ("" when it has): no fill is owed to the first kind.
    pub gpu_written: bool,
    pub no_source: &'static str,
    /// Bytes that landed after a fill and were read by a later one: how many times, and the
    /// longest time from their landing to that fill (the copy showed the older bytes meanwhile).
    pub stale_refills: u32,
    pub stale_max: u64,
    /// Times it was told that bytes it was made from were written (contract C8).
    pub written: u32,
    /// The scene change it was made in (0: none).
    pub episode: u32,
}

/// The stages reported, in order: name and how each is taken from a texture's times.
pub const STAGES: [&str; 8] = [
    "ds queue (enqueued -> started)",
    "ds read (started -> done)",
    "data -> pages shown (ds done -> last page shown; 0 when shown first)",
    "data ready -> all contents filled (the renderer's share: timers, budgets, refusals)",
    "image made -> first fill recorded",
    "shown without all contents (published -> all contents filled)",
    "all contents and published -> first submission completed",
    "whole path (first request, or image made -> first submission completed)",
];

impl Tex {
    /// When its bytes were in its pages: the later of the last request done and the last page shown.
    fn ready(&self) -> u64 {
        self.ds_done.max(self.pages)
    }

    /// The latency of each of `STAGES` in microseconds (`None`: a time it needs was not seen).
    pub fn stages(&self) -> [Option<u64>; 8] {
        let d = |a: u64, b: u64| (a != 0 && b != 0).then(|| b.saturating_sub(a));
        let shown = self.published.max(self.fill_full);
        [
            d(self.ds_enqueued, self.ds_started),
            d(self.ds_started, self.ds_done),
            d(self.ds_done, self.pages),
            if self.fill_full == 0 { None } else { Some(self.fill_full.saturating_sub(self.ready().max(self.made))) },
            d(self.made, self.fill_first),
            (self.published != 0 && self.fill_full != 0 && !self.in_place).then(|| self.fill_full.saturating_sub(self.published)),
            (self.published != 0 && self.fill_full != 0 && self.use_done != 0).then(|| self.use_done.saturating_sub(shown)),
            d(if self.ds_enqueued != 0 { self.ds_enqueued.min(self.made) } else { self.made }, self.use_done),
        ]
    }
}

/// A burst of new textures (a scene change): its start, its last burst second and its number.
#[derive(Clone, Copy, Debug)]
struct Episode {
    start: u64,
    last: u64,
}

/// New textures within one second that open a scene change, and the quiet time that closes it.
const BURST: usize = 48;
const QUIET_US: u64 = 2_000_000;

#[derive(Default)]
struct State {
    by_number: HashMap<u64, PageTimes>,
    by_addr: HashMap<u64, PageTimes>,
    shown: HashMap<u64, u64>,
    /// Every texture seen; `live` maps a renderer id to its current record.
    texs: Vec<Tex>,
    live: HashMap<u64, usize>,
    /// Records published with all contents whose first submission is not made / not completed yet.
    await_submit: Vec<usize>,
    await_done: Vec<usize>,
    /// DirectStorage requests: (queue, read) latencies in microseconds and the queue's priority
    /// class (0 low, 1 normal, 2 high), and their count and bytes.
    ds: Vec<(u32, u32, u8)>,
    ds_bytes: u64,
    next_request: u32,
    /// Creation times of the last second (burst detection) and the scene changes so far.
    recent: std::collections::VecDeque<u64>,
    episodes: Vec<Episode>,
    reported: usize,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = STATE.lock().unwrap_or_else(|p| p.into_inner());
    f(g.get_or_insert_with(State::default))
}

fn pages_of(addr: u64, len: u64) -> impl Iterator<Item = u64> {
    let first = addr & !(PAGE - 1);
    let last = (addr + len.max(1) - 1) & !(PAGE - 1);
    (first..=last).step_by(PAGE as usize)
}

/// A page-time table stays bounded: a run streams the same pages again and again, the entries are
/// consumed by fills, and what no texture ever read is dropped wholesale.
const TABLE_MOST: usize = 1 << 20;

impl State {
    fn ds(&mut self, enqueued: u64, started: u64, done: u64, dest: &Dest, bytes: u64, class: usize) {
        if enqueued != 0 {
            self.ds.push((started.saturating_sub(enqueued).min(u32::MAX as u64) as u32, done.saturating_sub(started).min(u32::MAX as u64) as u32, class.min(2) as u8));
        }
        self.ds_bytes += bytes;
        self.next_request = self.next_request.wrapping_add(1);
        let bytes_at = match dest {
            Dest::Range(addr, len) => (*addr, *len),
            Dest::Pages(_) => (0, 0),
        };
        let request = (self.next_request, if enqueued != 0 { enqueued } else { started }, done, bytes_at.0, bytes_at.1);
        let mark = |m: &mut HashMap<u64, PageTimes>, key: u64| {
            if m.len() >= TABLE_MOST {
                m.clear();
            }
            let e = m.entry(key).or_default();
            if e.enqueued == 0 {
                e.enqueued = if enqueued != 0 { enqueued } else { started };
                e.started = started;
            }
            e.done = done;
            if e.requests.len() < PAGE_REQUESTS {
                e.requests.push(request);
            }
        };
        match dest {
            Dest::Range(addr, len) => pages_of(*addr, *len).for_each(|a| mark(&mut self.by_addr, a)),
            Dest::Pages(numbers) => numbers.iter().for_each(|&n| mark(&mut self.by_number, n as u64)),
        }
    }

    fn tex(&mut self, id: u64) -> &mut Tex {
        let i = match self.live.get(&id) {
            Some(&i) => i,
            None => {
                let now = now_us();
                let episode = self.episode(now);
                self.texs.push(Tex { id, made: now, episode, ..Tex::default() });
                self.live.insert(id, self.texs.len() - 1);
                self.texs.len() - 1
            }
        };
        &mut self.texs[i]
    }

    /// A texture is made at `now`: the scene change it belongs to (0: none), opening one at a burst.
    fn episode(&mut self, now: u64) -> u32 {
        while self.recent.front().is_some_and(|&t| now - t > 1_000_000) {
            self.recent.pop_front();
        }
        self.recent.push_back(now);
        let open = self.episodes.last().is_some_and(|e| now - e.last <= QUIET_US);
        if self.recent.len() >= BURST {
            if open {
                self.episodes.last_mut().unwrap().last = now;
            } else {
                // The burst began with the oldest creation of this second: those join it.
                let start = *self.recent.front().unwrap();
                self.episodes.push(Episode { start, last: now });
                let n = self.episodes.len() as u32;
                for t in self.texs.iter_mut().rev().take_while(|t| t.made >= start) {
                    t.episode = n;
                }
            }
            return self.episodes.len() as u32;
        }
        if open { self.episodes.len() as u32 } else { 0 }
    }

    /// The event times of the pages under texture `i`'s range, from the ledger's answer for each
    /// address (taken by the caller, outside this lock's users' order: `numbers`).
    fn page_times(&mut self, i: usize, numbers: &[(u64, Option<u64>)], now: u64) {
        let (mut enq, mut started, mut done, mut shown, mut unknown) = (0u64, 0u64, 0u64, 0u64, 0u32);
        let mut requests: Vec<(u32, u64, u64, u64, u64)> = Vec::new();
        for &(addr, number) in numbers {
            let times = [number.and_then(|n| self.by_number.remove(&n)), self.by_addr.remove(&addr)];
            for t in times.into_iter().flatten() {
                enq = if enq == 0 { t.enqueued } else { enq.min(t.enqueued) };
                started = if started == 0 { t.started } else { started.min(t.started) };
                done = done.max(t.done);
                requests.extend(t.requests);
            }
            shown = shown.max(self.shown.get(&addr).copied().unwrap_or(0));
            unknown += u32::from(number.is_none());
        }
        let t = &mut self.texs[i];
        if t.ds_enqueued == 0 {
            (t.ds_enqueued, t.ds_started) = (enq, started);
        }
        t.ds_done = t.ds_done.max(done);
        t.pages = t.pages.max(shown);
        t.pages_unknown = unknown;
        // Its requests (one request over several of its pages counts once), in the order the title
        // issued them: the gaps between them are the title's pacing, each one's enqueue -> done is ours.
        requests.sort_unstable_by_key(|r| (r.1, r.0));
        requests.dedup_by_key(|r| r.0);
        // Only the requests whose bytes are this texture's (a page holds several small textures).
        let (addr, len) = (t.addr, t.len);
        requests.retain(|r| r.4 == 0 || (r.3 < addr + len && addr < r.3 + r.4));
        // Bytes that landed after its last fill: this fill reads them; the copy was stale since.
        if t.fill_last != 0 {
            if let Some(first) = requests.iter().filter(|r| r.2 > t.fill_last).map(|r| r.2).min() {
                t.stale_refills += 1;
                t.stale_max = t.stale_max.max(now.saturating_sub(first));
            }
        }
        for (_, enqueued, done, ..) in requests {
            if t.ds_last_enqueued != 0 {
                t.ds_gap_max = t.ds_gap_max.max(enqueued.saturating_sub(t.ds_last_enqueued));
            }
            t.ds_last_enqueued = t.ds_last_enqueued.max(enqueued);
            t.ds_requests += 1;
            let delay = done.saturating_sub(enqueued);
            t.ds_delay_max = t.ds_delay_max.max(delay);
            t.ds_delay_sum += delay;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Hooks
// ---------------------------------------------------------------------------------------------

/// DirectStorage: a request over `dest` of `bytes` bytes is done now; it was enqueued and started
/// at these instants (`None`: not noted).
pub fn ds_done(enqueued: Option<std::time::Instant>, started: std::time::Instant, dest: Dest, bytes: u64, class: usize) {
    if !on() {
        return;
    }
    let now = now_us();
    let back = |t: std::time::Instant| now.saturating_sub(t.elapsed().as_micros() as u64).max(1);
    with(|s| s.ds(enqueued.map_or(0, back), back(started), now, &dest, bytes, class));
}

/// The ledger shows a page at `addr` (from the derived registry, the transition stream's consumer).
pub(crate) fn page_shown(addr: u64) {
    if on() {
        let now = now_us();
        with(|s| {
            if s.shown.len() >= TABLE_MOST {
                s.shown.clear();
            }
            s.shown.insert(addr, now);
        });
    }
}

/// The renderer made the Vulkan image of texture `id` (`gpu_written`: a render target, depth or
/// unordered-access texture).
pub fn made(id: u64, gpu_written: bool) {
    if on() {
        crate::mattrack::tex_made(id);
        with(|s| {
            // An id made again (dropped and named again) is a new path.
            if let Some(i) = s.live.remove(&id) {
                if s.texs[i].gone == 0 {
                    s.texs[i].gone = now_us();
                }
            }
            s.tex(id).gpu_written = gpu_written;
        });
    }
}

/// Texture `id` has no contents in title memory to fill from: why.
pub fn no_source(id: u64, why: &'static str) {
    if on() {
        with(|s| {
            if let Some(&i) = s.live.get(&id) {
                s.texs[i].no_source = why;
            }
        });
    }
}

/// Texture `id` stands for title range `[addr, addr + len)` (its derived registration's range).
pub fn range(id: u64, addr: u64, len: u64, in_place: bool) {
    if on() {
        with(|s| {
            let t = s.tex(id);
            (t.addr, t.len, t.in_place) = (addr, len, in_place);
        });
        crate::mattrack::tex_range(id, addr, len, in_place);
        if in_place {
            // Bound over its pages: no conversion; its contents are the pages'.
            filled(id, false);
        }
    }
}

/// What happened to a fill of a texture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Put {
    /// Refused: (part of) its memory is not there.
    Refused,
    /// Put off by the per-present refresh budget.
    Budget,
    /// Put off: nothing names the texture.
    Unnamed,
    /// Put off: the fill ring is full.
    Ring,
    /// A retry that came due by a timer alone (no write, no page change).
    Timer,
    /// Invalidated: the title's pages under it changed.
    Invalidated,
    /// Bytes it was made from were written (contract C8).
    Written,
    /// No fill can be made for its shape.
    Never,
    /// It left the write watch without a fill.
    Unwatched,
}

/// Why a texture's image went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gone {
    /// The title destroyed the resource (or the placed texture was superseded).
    Destroyed = 1,
    /// Let go idle (nothing named it; the texture budget was over its line).
    Idle = 2,
    /// Let go because its source memory had been unmapped for a while.
    SourceGone = 3,
    /// Dropped because the title pages under it changed (to be made again when named).
    Stale = 4,
    /// The same where its address shows nothing any more (the title unmapped it: nothing to make
    /// again until the title maps memory there).
    StaleUnmapped = 5,
}

/// A fill of texture `id` was recorded (`partial`: from the part of its memory that is mapped).
pub fn filled(id: u64, partial: bool) {
    if !on() {
        return;
    }
    let Some((i, addr, len)) = with(|s| s.live.get(&id).map(|&i| (i, s.texs[i].addr, s.texs[i].len))) else { return };
    crate::mattrack::tex_filled(id, partial, addr, len);
    // The ledger is asked outside this module's lock (lock order: never the ledger under it).
    let numbers: Vec<(u64, Option<u64>)> = if len == 0 {
        vec![]
    } else {
        let l = crate::ledger::lock();
        pages_of(addr, len).map(|a| (a, l.shown_at(a).map(|p| p.0))).collect()
    };
    let now = now_us();
    with(|s| {
        s.page_times(i, &numbers, now);
        let t = &mut s.texs[i];
        t.fills += 1;
        t.partial += u32::from(partial);
        if t.fill_first == 0 {
            t.fill_first = now;
        }
        (t.fill_last, t.late_bytes) = (now, 0);
        if !partial && t.fill_full == 0 {
            t.fill_full = now;
            if t.published != 0 {
                s.await_submit.push(i);
            }
        }
    });
}

/// A fill of texture `id` did not happen now, or the texture was invalidated.
pub fn put(id: u64, what: Put) {
    if on() {
        crate::mattrack::tex_put(id, what);
        with(|s| {
            let Some(&i) = s.live.get(&id) else { return };
            let now = now_us();
            let t = &mut s.texs[i];
            match what {
                Put::Refused => {
                    t.refused += 1;
                    if t.first_refused == 0 {
                        t.first_refused = now;
                    }
                }
                Put::Budget => {
                    t.budget_waits += 1;
                    if t.first_budget_wait == 0 {
                        t.first_budget_wait = now;
                    }
                }
                Put::Unnamed => t.unnamed_waits += 1,
                Put::Ring => t.ring_waits += 1,
                Put::Timer => t.timer_retries += 1,
                Put::Invalidated => t.invalidated += 1,
                Put::Written => t.written += 1,
                Put::Never => t.never += 1,
                Put::Unwatched => t.unwatched += 1,
            }
        });
    }
}

/// A descriptor slot shows texture `id` (the first one counts).
pub fn published(id: u64) {
    if on() {
        crate::mattrack::tex_published(id);
        with(|s| {
            let Some(&i) = s.live.get(&id) else { return };
            if s.texs[i].published == 0 {
                s.texs[i].published = now_us();
                if s.texs[i].fill_full != 0 {
                    s.await_submit.push(i);
                }
            }
        });
    }
}

/// The renderer made the submission of timeline value `serial`: the first one after each texture
/// was published with all its contents (it may sample it from now on).
pub fn submitted(serial: u64) {
    if on() {
        with(|s| {
            if s.await_submit.is_empty() {
                return;
            }
            let now = now_us();
            for i in std::mem::take(&mut s.await_submit) {
                if s.texs[i].use_serial == 0 {
                    (s.texs[i].use_serial, s.texs[i].use_submitted) = (serial, now);
                    s.await_done.push(i);
                }
            }
        });
    }
}

/// The GPU completed every submission up to `serial`.
pub fn completed(serial: u64) {
    if on() {
        with(|s| {
            if s.await_done.is_empty() {
                return;
            }
            let now = now_us();
            let texs = &mut s.texs;
            s.await_done.retain(|&i| {
                if texs[i].use_serial <= serial {
                    texs[i].use_done = now;
                    false
                } else {
                    true
                }
            });
        });
    }
}

/// Texture `id` went: the title destroyed it (after [`gone_as`], nothing more).
pub fn gone(id: u64) {
    gone_as(id, Gone::Destroyed);
}

/// The image of texture `id` went for this reason.
pub fn gone_as(id: u64, why: Gone) {
    if on() {
        crate::mattrack::tex_gone(id);
        with(|s| {
            if let Some(i) = s.live.remove(&id) {
                (s.texs[i].gone, s.texs[i].gone_why) = (now_us(), why as u8);
            }
        });
    }
}

/// For each live texture that holds contents: the end of the last DirectStorage request over its
/// pages that came after its last fill and was not read by a fill (the page-time entries a fill
/// reads are consumed, so what is left is unread).
fn late_bytes() {
    let live: Vec<(usize, u64, u64, u64)> = with(|s| s.live.values().map(|&i| (i, &s.texs[i])).filter(|(_, t)| t.fill_last != 0 && t.len != 0).map(|(i, t)| (i, t.addr, t.len, t.fill_last)).collect());
    if live.is_empty() {
        return;
    }
    // The ledger is asked outside this module's lock.
    let numbers: Vec<Vec<(u64, Option<u64>)>> = {
        let l = crate::ledger::lock();
        live.iter().map(|&(_, addr, len, _)| pages_of(addr, len).map(|a| (a, l.shown_at(a).map(|p| p.0))).collect()).collect()
    };
    with(|s| {
        for (&(i, _, _, fill_last), pages) in live.iter().zip(&numbers) {
            let mut late = 0;
            let (at, len) = s.texs.get(i).map_or((0, 0), |t| (t.addr, t.len));
            for &(addr, number) in pages {
                let tables = [number.and_then(|n| s.by_number.get(&n)), s.by_addr.get(&addr)];
                for r in tables.into_iter().flatten().flat_map(|t| t.requests.iter()) {
                    // The request's bytes are this texture's (a page holds several small textures).
                    if r.2 > fill_last && (r.4 == 0 || (r.3 < at + len && at < r.3 + r.4)) {
                        late = late.max(r.2);
                    }
                }
            }
            if let Some(t) = s.texs.get_mut(i) {
                if t.fill_last == fill_last {
                    t.late_bytes = late;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------
// Reports
// ---------------------------------------------------------------------------------------------

/// Median, 95th centile and largest of `v` (sorted in place); `None` when empty.
fn spread(v: &mut [u64]) -> Option<(u64, u64, u64)> {
    if v.is_empty() {
        return None;
    }
    v.sort_unstable();
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    Some((at(0.5), at(0.95), v[v.len() - 1]))
}

fn ms(us: u64) -> String {
    format!("{:.1}", us as f64 / 1e3)
}

fn spread_text(v: &mut [u64]) -> String {
    match spread(v) {
        Some((m, p, x)) => format!("n {} median {} P95 {} max {} ms", v.len(), ms(m), ms(p), ms(x)),
        None => "n 0".to_owned(),
    }
}

fn stage_samples<'a>(texs: impl Iterator<Item = &'a Tex>) -> [Vec<u64>; 8] {
    let mut out: [Vec<u64>; 8] = Default::default();
    for t in texs {
        for (k, v) in t.stages().into_iter().enumerate() {
            if let Some(v) = v {
                out[k].push(v);
            }
        }
    }
    out
}

/// The title's own pacing against our queue, over the textures that had DirectStorage requests:
/// how long the title took to issue a texture's requests (its progressive streaming of mip
/// levels), against how long each request took from enqueue to done (our queue, read and decode).
fn ds_split<'a>(texs: impl Iterator<Item = &'a Tex>, indent: &str) -> String {
    use std::fmt::Write;
    let of: Vec<&Tex> = texs.filter(|t| t.ds_requests > 0).collect();
    let mut o = String::new();
    let mut line = |what: &str, f: &dyn Fn(&Tex) -> u64| {
        let mut v: Vec<u64> = of.iter().map(|t| f(t)).collect();
        let _ = writeln!(o, "{indent}{what}: {}", spread_text(&mut v));
    };
    line("title: first request enqueued -> last request enqueued, per texture", &|t| t.ds_last_enqueued.saturating_sub(t.ds_enqueued));
    line("title: largest time between two consecutive requests of a texture", &|t| t.ds_gap_max);
    line("ours: largest enqueue -> done of one request of a texture", &|t| t.ds_delay_max);
    line("ours: summed enqueue -> done of a texture's requests", &|t| t.ds_delay_sum);
    let mut counts: Vec<u64> = of.iter().map(|t| u64::from(t.ds_requests) * 1000).collect();
    if let Some((m, p, x)) = spread(&mut counts) {
        let _ = writeln!(o, "{indent}requests per texture: median {} P95 {} max {} ({} textures with requests)", m / 1000, p / 1000, x / 1000, of.len());
    }
    o
}

fn report(s: &State) -> String {
    use std::fmt::Write;
    let mut o = String::new();
    let _ = writeln!(o, "# XUMA_TEXPATH: the path of each texture filled from title memory (docs/xuma/texture-latency.md). Times in ms since the process started; latencies in ms.");
    let (mut q, mut r): (Vec<u64>, Vec<u64>) = (s.ds.iter().map(|d| u64::from(d.0)).collect(), s.ds.iter().map(|d| u64::from(d.1)).collect());
    let _ = writeln!(o, "\n## DirectStorage requests: {} noted, {:.1} MiB", s.ds.len(), s.ds_bytes as f64 / (1 << 20) as f64);
    let _ = writeln!(o, "queue (enqueued -> started): {}", spread_text(&mut q));
    let _ = writeln!(o, "read (started -> done): {}", spread_text(&mut r));
    for (class, name) in ["low", "normal", "high"].iter().enumerate() {
        let (mut q, mut r): (Vec<u64>, Vec<u64>) = s.ds.iter().filter(|d| usize::from(d.2) == class).map(|d| (u64::from(d.0), u64::from(d.1))).unzip();
        if !q.is_empty() {
            let _ = writeln!(o, "  {name} priority queues: queue {}; read {}", spread_text(&mut q), spread_text(&mut r));
        }
    }
    let _ = writeln!(o, "\n## Stages, all textures ({})", s.texs.len());
    for (k, mut v) in stage_samples(s.texs.iter()).into_iter().enumerate() {
        let _ = writeln!(o, "{}: {}", STAGES[k], spread_text(&mut v));
    }
    let _ = write!(o, "{}", ds_split(s.texs.iter(), ""));
    let sum = |f: fn(&Tex) -> u32| s.texs.iter().map(|t| u64::from(f(t))).sum::<u64>();
    let _ = writeln!(
        o,
        "waits: {} fills refused (memory not there), {} put off by the refresh budget, {} put off unnamed, {} put off by a full fill ring, {} retries by timer alone, {} invalidations, {} fills ({} partial); {} textures never filled whole, {} never published, {} in place",
        sum(|t| t.refused),
        sum(|t| t.budget_waits),
        sum(|t| t.unnamed_waits),
        sum(|t| t.ring_waits),
        sum(|t| t.timer_retries),
        sum(|t| t.invalidated),
        sum(|t| t.fills),
        sum(|t| t.partial),
        s.texs.iter().filter(|t| t.fill_full == 0).count(),
        s.texs.iter().filter(|t| t.published == 0).count(),
        s.texs.iter().filter(|t| t.in_place).count()
    );
    let _ = writeln!(o, "\n## Scene changes (a burst of {BURST} new textures within a second, until {} s without one): {}", QUIET_US / 1_000_000, s.episodes.len());
    for (n, e) in s.episodes.iter().enumerate() {
        let of: Vec<&Tex> = s.texs.iter().filter(|t| t.episode as usize == n + 1).collect();
        // When each of its textures was first usable with all its contents, from the burst's start.
        let mut shown: Vec<u64> = of.iter().filter(|t| t.use_done != 0).map(|t| t.use_done.saturating_sub(e.start)).collect();
        shown.sort_unstable();
        let reach = |q: f64| if shown.is_empty() { "-".to_owned() } else { ms(shown[((of.len() as f64 * q).ceil() as usize).clamp(1, shown.len()) - 1]) };
        let _ = writeln!(
            o,
            "\nscene change {} at {} ms, bursts for {} ms: {} textures, {} reached a completed submission with all contents (50% after {} ms, 95% after {} ms, the last after {} ms), {} never filled whole",
            n + 1,
            ms(e.start),
            ms(e.last - e.start),
            of.len(),
            shown.len(),
            reach(0.5),
            if shown.len() as f64 >= of.len() as f64 * 0.95 { reach(0.95) } else { "-".to_owned() },
            if shown.len() == of.len() { reach(1.0) } else { "-".to_owned() },
            of.iter().filter(|t| t.fill_full == 0).count()
        );
        for (k, mut v) in stage_samples(of.iter().copied()).into_iter().enumerate() {
            let _ = writeln!(o, "  {}: {}", STAGES[k], spread_text(&mut v));
        }
        let _ = write!(o, "{}", ds_split(of.iter().copied(), "  "));
        let sum = |f: fn(&Tex) -> u32| of.iter().map(|t| u64::from(f(t))).sum::<u64>();
        let _ = writeln!(o, "  waits: {} refused, {} budget, {} unnamed, {} ring, {} timer retries, {} invalidations", sum(|t| t.refused), sum(|t| t.budget_waits), sum(|t| t.unnamed_waits), sum(|t| t.ring_waits), sum(|t| t.timer_retries), sum(|t| t.invalidated));
    }
    // Black or partial now: alive, a slot shows it, never whole (docs/xuma/texture-latency.md 6).
    let now = now_us();
    let cause = |t: &Tex| -> &'static str {
        if !t.no_source.is_empty() {
            t.no_source
        } else if t.never > 0 {
            "no fill can be made for its shape"
        } else if t.fill_first != 0 {
            "partial fill never completed"
        } else if t.refused > 0 && t.timer_retries == 0 && t.invalidated == 0 {
            "fill refused (memory not there), no retry came"
        } else if t.refused > 0 {
            "fill refused (memory not there), retried without success"
        } else if t.budget_waits > 0 {
            "put off by the refresh budget, never filled"
        } else if t.unwatched > 0 {
            "left the write watch without a fill"
        } else if t.ring_waits > 0 || t.unnamed_waits > 0 {
            "put off (fill ring full or unnamed), never filled"
        } else {
            "no fill attempted"
        }
    };
    // (Not those the GPU writes: their contents are what it rendered; no fill is owed.)
    // (Nor the title's null placed views, address 0: a null view reads zeros by definition, on the
    // console too; they are counted below.)
    let null_view = |t: &Tex| t.no_source.starts_with("no address");
    let black: Vec<&Tex> = s.texs.iter().filter(|t| t.gone == 0 && t.published != 0 && t.fill_full == 0 && !t.in_place && !t.gpu_written && !null_view(t)).collect();
    let _ = writeln!(o, "\n## Alive, shown by a slot and never whole (black or partial now): {}", black.len());
    let mut by_cause: Vec<(&'static str, usize, u64)> = Vec::new();
    for t in &black {
        let (c, age) = (cause(t), now.saturating_sub(t.published));
        match by_cause.iter_mut().find(|e| e.0 == c) {
            Some(e) => (e.1, e.2) = (e.1 + 1, e.2.max(age)),
            None => by_cause.push((c, 1, age)),
        }
    }
    for (c, n, age) in by_cause {
        let _ = writeln!(o, "{c}: {n} (shown so for up to {} ms)", ms(age));
    }
    let _ = writeln!(o, "null placed views of the title (address 0; read zeros by definition, no fill owed): {}", s.texs.iter().filter(|t| t.gone == 0 && t.published != 0 && null_view(t)).count());
    let late: Vec<&Tex> = s.texs.iter().filter(|t| t.gone == 0 && t.late_bytes != 0).collect();
    // How long ago those bytes landed: a write of the last moments is a fill in flight, not a loss.
    let mut ago: Vec<u64> = late.iter().filter(|t| !t.in_place).map(|t| now.saturating_sub(t.late_bytes)).collect();
    let _ = writeln!(o, "
(next section: how long before this report those bytes landed: {}; page-list requests are matched by page, so a neighbour's request in the same 64 KiB page counts)", spread_text(&mut ago));
    let _ = writeln!(o, "\n## Alive with contents taken before the last DirectStorage request over their pages ended, and not filled again: {} ({} of them in place: the pages are the image, no fill is owed)", late.len(), late.iter().filter(|t| t.in_place).count());
    for t in late.iter().filter(|t| !t.in_place).take(64) {
        let _ = writeln!(o, "{:#x} at {:#x}+{:#x}: last fill {} ms, bytes landed {} ms ({} ms later), {} fills, {} invalidations", t.id, t.addr, t.len, ms(t.fill_last), ms(t.late_bytes), ms(t.late_bytes - t.fill_last), t.fills, t.invalidated);
    }
    let mut stale: Vec<u64> = s.texs.iter().filter(|t| t.stale_refills > 0).map(|t| t.stale_max).collect();
    let _ = writeln!(o, "\n## Bytes that landed after a fill, until the fill that read them (the copy showed older bytes): {}", spread_text(&mut stale));
    // A placed texture made again has a new id: by its address.
    let mut made_at: HashMap<u64, u64> = HashMap::new();
    for t in s.texs.iter().filter(|t| t.addr != 0) {
        let e = made_at.entry(t.addr).or_default();
        *e = (*e).max(t.made);
    }
    let dropped: Vec<&Tex> = s.texs.iter().filter(|t| t.gone_why == Gone::Stale as u8 || t.gone_why == Gone::StaleUnmapped as u8).collect();
    let _ = writeln!(
        o,
        "\n## Dropped as their pages changed: {} ({} whose address shows nothing any more: unmapped by the title, nothing to make again; {} in place, {} shown by a slot); a texture was made again at the same address for {}",
        dropped.len(),
        dropped.iter().filter(|t| t.gone_why == Gone::StaleUnmapped as u8).count(),
        dropped.iter().filter(|t| t.in_place).count(),
        dropped.iter().filter(|t| t.published != 0).count(),
        dropped.iter().filter(|t| made_at.get(&t.addr).is_some_and(|&m| m >= t.gone)).count()
    );
    let went = |why: Gone| s.texs.iter().filter(|t| t.gone_why == why as u8).count();
    // The last record of each id: an image that went was made again if a later record has its id.
    let last: HashMap<u64, usize> = s.texs.iter().enumerate().map(|(i, t)| (t.id, i)).collect();
    let again = |why: Gone| s.texs.iter().enumerate().filter(|(i, t)| t.gone_why == why as u8 && last.get(&t.id).is_some_and(|l| l > i)).count();
    let _ = writeln!(
        o,
        "\n## Images gone: {} destroyed by the title; {} let go idle ({} made again); {} let go with their source unmapped ({} made again); {} dropped as their pages changed ({} made again)",
        went(Gone::Destroyed),
        went(Gone::Idle),
        again(Gone::Idle),
        went(Gone::SourceGone),
        again(Gone::SourceGone),
        went(Gone::Stale),
        again(Gone::Stale)
    );
    let _ = writeln!(o, "\n## Textures\nid\taddr\tlen\tin_place\tepisode\tds_enqueued\tds_started\tds_done\tpages\tmade\tfill_first\tfill_full\tpublished\tuse_submitted\tuse_done\tgone\tfills\tpartial\trefused\tbudget_waits\tunnamed_waits\tring_waits\ttimer_retries\tinvalidated\tfirst_refused\tfirst_budget_wait\tpages_unknown\tnever\tunwatched\tfill_last\tlate_bytes\tgone_why\tds_requests\tds_last_enqueued\tds_gap_max\tds_delay_max\tds_delay_sum\tgpu_written\tstale_refills\tstale_max\tno_source");
    for t in &s.texs {
        let m = |us: u64| if us == 0 { "-".to_owned() } else { ms(us) };
        let _ = writeln!(
            o,
            "{:#x}\t{:#x}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            t.id,
            t.addr,
            t.len,
            u8::from(t.in_place),
            t.episode,
            m(t.ds_enqueued),
            m(t.ds_started),
            m(t.ds_done),
            m(t.pages),
            m(t.made),
            m(t.fill_first),
            m(t.fill_full),
            m(t.published),
            m(t.use_submitted),
            m(t.use_done),
            m(t.gone),
            t.fills,
            t.partial,
            t.refused,
            t.budget_waits,
            t.unnamed_waits,
            t.ring_waits,
            t.timer_retries,
            t.invalidated,
            m(t.first_refused),
            m(t.first_budget_wait),
            t.pages_unknown,
            t.never,
            t.unwatched,
            m(t.fill_last),
            m(t.late_bytes),
            t.gone_why,
            t.ds_requests,
            m(t.ds_last_enqueued),
            ms(t.ds_gap_max),
            ms(t.ds_delay_max),
            ms(t.ds_delay_sum),
            u8::from(t.gpu_written),
            t.stale_refills,
            ms(t.stale_max),
            t.no_source
        );
    }
    o
}

/// The run log's line (the textures seen since the last call and the stage that holds the most
/// time), `None` when off or nothing new; the detailed report is written to `XUMA_TEXPATH_FILE`
/// (default `texpath.txt` in the working directory, the run's folder) at each call.
pub fn summary() -> Option<String> {
    if !on() {
        return None;
    }
    late_bytes();
    let (line, text) = with(|s| {
        if s.texs.len() == s.reported && s.await_done.is_empty() {
            return (None, None);
        }
        let new = s.texs.len() - s.reported;
        s.reported = s.texs.len();
        let samples = stage_samples(s.texs.iter());
        // The stage with the largest 95th centile among the per-texture stages (not the whole path).
        let mut worst: Option<(usize, u64, u64, u64)> = None;
        let mut parts = Vec::new();
        for (k, mut v) in samples.into_iter().enumerate() {
            if let Some((m, p, x)) = spread(&mut v) {
                if k == 7 {
                    parts.push(format!("whole path median {} P95 {} max {} ms", ms(m), ms(p), ms(x)));
                } else if worst.is_none_or(|w| p > w.2) {
                    worst = Some((k, m, p, x));
                }
            }
        }
        if let Some((k, m, p, x)) = worst {
            parts.push(format!("slowest stage \"{}\" median {} P95 {} max {} ms", STAGES[k], ms(m), ms(p), ms(x)));
        }
        let line = format!("  texture path (XUMA_TEXPATH): {} textures (+{new}), {} scene changes, {} DS requests; {}", s.texs.len(), s.episodes.len(), s.ds.len(), parts.join("; "));
        (Some(line), Some(report(s)))
    });
    if let Some(text) = text {
        let path = std::env::var("XUMA_TEXPATH_FILE").unwrap_or_else(|_| "texpath.txt".to_owned());
        if let Err(e) = std::fs::write(&path, text) {
            crate::warn(&format!("texpath: the report could not be written to {path}: {e}"));
        }
    }
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tex(f: impl FnOnce(&mut Tex)) -> Tex {
        let mut t = Tex::default();
        f(&mut t);
        t
    }

    #[test]
    fn stages_are_taken_between_the_times_seen() {
        let t = tex(|t| {
            (t.ds_enqueued, t.ds_started, t.ds_done, t.pages) = (1_000, 3_000, 10_000, 4_000);
            (t.made, t.fill_first, t.fill_full, t.published, t.use_done) = (12_000, 13_000, 40_000, 20_000, 55_000);
        });
        let s = t.stages();
        assert_eq!(s[0], Some(2_000), "queue");
        assert_eq!(s[1], Some(7_000), "read");
        assert_eq!(s[2], Some(0), "the page was shown before the bytes came");
        assert_eq!(s[3], Some(28_000), "from the later of data ready (10) and image made (12) to all contents (40)");
        assert_eq!(s[4], Some(1_000));
        assert_eq!(s[5], Some(20_000), "published at 20 with part of its contents, whole at 40");
        assert_eq!(s[6], Some(15_000));
        assert_eq!(s[7], Some(54_000));
        // Never filled whole: the renderer's share and what follows are unknown, not 0.
        let t = tex(|t| (t.made, t.fill_first, t.published) = (5, 9, 12));
        let s = t.stages();
        assert_eq!((s[3], s[5], s[6], s[7]), (None, None, None, None));
        assert_eq!(s[4], Some(4));
    }

    #[test]
    fn page_times_come_from_requests_by_number_and_by_address() {
        let mut s = State::default();
        s.ds(100, 150, 400, &Dest::Pages(&[0x10_0000, 0x10_0010]), 2 * PAGE, 1);
        s.ds(300, 350, 900, &Dest::Range(0x5000_0000 + PAGE, 16), 16, 1);
        s.shown.insert(0x5000_0000, 500);
        s.live.insert(7, 0);
        s.texs.push(tex(|t| (t.id, t.addr, t.len) = (7, 0x5000_0000, 3 * PAGE)));
        // The ledger's answer: the first two addresses show the two pages, the third nothing.
        s.page_times(0, &[(0x5000_0000, Some(0x10_0000)), (0x5000_0000 + PAGE, Some(0x10_0010)), (0x5000_0000 + 2 * PAGE, None)], 1_000);
        let t = &s.texs[0];
        assert_eq!((t.ds_enqueued, t.ds_started, t.ds_done, t.pages, t.pages_unknown), (100, 150, 900, 500, 1));
        // Two requests (the first over two of its pages counts once): the title issued them 200 us
        // apart; they took 300 and 600 us from enqueue to done.
        assert_eq!((t.ds_requests, t.ds_last_enqueued, t.ds_gap_max, t.ds_delay_max, t.ds_delay_sum), (2, 300, 200, 600, 900));
        assert!(s.by_number.is_empty() && s.by_addr.is_empty(), "consumed by the fill");
    }

    #[test]
    fn a_burst_of_new_textures_is_a_scene_change() {
        let mut s = State::default();
        let mut made = |s: &mut State, id: u64, at: u64| {
            let e = s.episode(at);
            s.texs.push(tex(|t| (t.id, t.made, t.episode) = (id, at, e)));
        };
        // A trickle: no scene change.
        for i in 0..10 {
            made(&mut s, i, 1 + i * 500_000);
        }
        assert!(s.episodes.is_empty() && s.texs.iter().all(|t| t.episode == 0));
        // A burst: every texture of its second belongs to it, also those before the threshold.
        for i in 0..(BURST as u64 + 5) {
            made(&mut s, 100 + i, 20_000_000 + i * 1_000);
        }
        assert_eq!(s.episodes.len(), 1);
        assert!(s.texs.iter().filter(|t| t.id >= 100).all(|t| t.episode == 1), "{:?}", s.texs.iter().filter(|t| t.id >= 100 && t.episode != 1).count());
        // Stragglers within the quiet time join it; later ones do not.
        made(&mut s, 200, 21_500_000);
        made(&mut s, 201, 30_000_000);
        assert_eq!((s.texs[s.texs.len() - 2].episode, s.texs[s.texs.len() - 1].episode), (1, 0));
        let text = report(&s);
        assert!(text.contains("scene change 1 at") && text.contains(&format!("{} textures", BURST + 6)), "{text}");
    }

    #[test]
    fn spread_gives_median_p95_and_max() {
        let mut v: Vec<u64> = (1..=100).collect();
        assert_eq!(spread(&mut v), Some((51, 95, 100)));
        assert_eq!(spread(&mut []), None);
    }
}
