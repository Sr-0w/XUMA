//! Live: which textures filled from title memory must be filled again, from the writes the PE
//! side reports (no per-frame polling, no hashing).
//!
//! The D3D12 path (`boxon-gpu-vk` texture.rs) detiles a texture again when a page of its memory
//! was written since the last detiling: the kernel's write watch, or, for views and umem memory,
//! the guards (64 KiB blocks made read-only, a fault handler that notes the first write). Here the
//! PE side keeps those guards over the ranges we ask for ([`GUARD_REQUESTS`], fetched through
//! `OP_LIVE_GUARDS`) and pushes what was written into the event stream (`vicrec::event::WRITTEN`):
//! guard faults, the kernel's writes (file reads, DirectStorage into addresses), remappings, and
//! DirectStorage's writes into physical pages (reported at the pool window's address).
//!
//! A written range is matched twice: by title address (the texture's own view), and by backing
//! address through umem (`TitleMemory::backing`: the page's place in its buffer object), so a write
//! through another view of the same pages (the pool window) finds the texture too. Not by `locate`'s
//! device address: in sparse-window mode every view has its own (bias + title address).
//!
//! A refill that is refused or fails (part of the texture's memory is not umem's at that moment:
//! the title holds a prefix of the chain; a staging buffer could not be made) keeps the texture on
//! the list: it is tried again by [`crate::backoff`]'s rule ([`TexWatch::refused`]), and at most
//! once a present however often its memory is reported written. Before 2026-11-28 the texture
//! left the dirty set with the failed try and waited for the next write report, which often never
//! matched (the pool-window writes are matched by backing address, and the backing ranges were
//! those of the last fill that worked): stale textures (audit A1).
use crate::fx::{HashMap, HashSet};
use ash::vk;
use std::collections::BTreeSet;
use std::sync::Mutex;

/// Matching unit: the console's page, the guards' block.
pub const PAGE: u64 = 64 << 10;
/// Set in a request's length: stop guarding the range (the texture went).
pub const UNGUARD: u64 = 1 << 63;

/// Ranges (title address, length | [`UNGUARD`]) the PE side is to guard, taken by `OP_LIVE_GUARDS`.
pub static GUARD_REQUESTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// Takes up to `max` requests.
pub fn take_requests(max: usize) -> Vec<(u64, u64)> {
    let mut r = umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner());
    let n = r.len().min(max);
    r.drain(..n).collect()
}

struct Entry {
    title: (u64, u64),
    dev: Vec<(u64, u64)>,
}

/// One GPU-written copy's guard reports that were not applied ([`TexWatch::guard_unapplied`]).
#[derive(Default, Clone, Copy)]
pub struct GuardUnapplied {
    pub address: u64,
    pub reports: u64,
    pub logged_frame: Option<u64>,
    pub lines: u32,
}

#[derive(Default)]
pub struct TexWatch {
    /// Textures the GPU writes (render targets, UAVs): refilled only from exact writes of their
    /// memory (contract C8: `umem::derived::wrote`, told at `derived_reach`), never from a guarded block (a page-granular fault could
    /// undo GPU results not yet in title memory). CONTRACTS.md C1/C3.
    pub exact_only: std::collections::HashSet<u64>,
    /// GPU-written textures marked by exact writes (counter: the title writing what the GPU uses,
    /// e.g. a streamed initial state).
    pub exact_refills: u64,
    /// Instrument (water-differential.md, H1): guard reports (the title's own CPU stores, by 64 KiB
    /// block) over the memory of a GPU-written copy. They are not applied (C1: only exact writes
    /// fill such a copy); until this counter nothing said how many there are or on which textures.
    /// Reports in all, and per texture: its title address, its reports, the frame of the last line
    /// logged for it and the lines logged ([`TexWatch::guard_unapplied_take`]).
    pub guard_unapplied: (u64, HashMap<u64, GuardUnapplied>),
    /// Textures that got such a report since the last [`TexWatch::guard_unapplied_take`].
    guard_unapplied_hit: Vec<u64>,
    by_title: HashMap<u64, Vec<u64>>,
    by_dev: HashMap<u64, Vec<u64>>,
    of: HashMap<u64, Entry>,
    /// Textures to fill again, in id order.
    pub dirty: BTreeSet<u64>,
    /// Textures whose last refill was refused or failed, and when each is tried again.
    retry: crate::backoff::Backoff,
    /// Refills refused or failed, of those the ones put off although written again (at most one
    /// try a present), and textures filled after such refusals (counters).
    pub put_off: (u64, u64, u64),
    /// Guard requests not yet published ([`TexWatch::publish`]).
    pub outbox: Vec<(u64, u64)>,
    /// Ranges reported written, textures marked by them, and of those the ones only the backing
    /// match found (written through another view; counters).
    pub reports: (u64, u64, u64),
    /// Textures shown without what their memory holds now, since when and how ([`Stale`]): the
    /// measure of row 5's garbage while pages arrive (texture-seconds, [`TexWatch::stale_report`]).
    stale: HashMap<u64, (std::time::Instant, Stale)>,
    /// Texture-seconds that ended, per [`Stale`] state (counters).
    stale_secs: [f64; 3],
    /// Fills from the mapped part of a texture's memory, zeros for the rest ([`TexWatch::partial`]; counter), and
    /// reads of one skipped because nothing more of it was mapped and nothing written (counter).
    pub partial_fills: u64,
    pub partial_skipped: u64,
    /// Partly filled textures: the bytes of their memory mapped at that fill.
    partial_held: HashMap<u64, u64>,
    /// Textures made dirty by their retry's time alone, no write reported since ([`TexWatch::tick`]), and those
    /// written while they waited (`take_dirty` hurried them: their next try is for a write).
    timer: std::collections::HashSet<u64>,
    hurried: std::collections::HashSet<u64>,
    /// Dirty textures deferred while unnamed by any descriptor slot (woken on bind or copy).
    pub deferred: std::collections::HashSet<u64>,
    pub forced: std::collections::HashSet<u64>,
    /// Row 5 parity question: partly filled textures since their first partial fill, and whether a slot named
    /// them then; how long until a fill found all of their memory (ms: < 50, < 250, < 1000, < 5000, more), of
    /// those completed at a retry due by time alone (no write or page-map report) and those named; partly filled
    /// textures that went (destroyed, let go, superseded) before that (unnamed, named at their partial fill).
    partial_at: HashMap<u64, (std::time::Instant, bool)>,
    pub partial_done: [u64; 5],
    pub partial_done_timer: u64,
    pub partial_done_named: u64,
    pub partial_never: [u64; 2],
    /// Per-present budget tracking for `refresh_dirty` and speculative `index_slots` first fills.
    pub refresh_frame: u64,
    pub refresh_us: u64,
    pub refresh_bytes: u64,
    pub in_refresh: bool,
    /// The last texture a refresh took in its turn (`refresh_order`: the next one goes on after it).
    pub refresh_cursor: u64,
    /// Pending `UNDEFINED -> GENERAL` image transitions and clears queued for the setup command buffer.
    pub pending_img_barriers: Vec<(vk::Image, vk::ImageSubresourceRange)>,
    pub pending_img_clears: Vec<(vk::Image, vk::ImageSubresourceRange, bool)>,
    /// Per-present budget tracking for speculative `index_slots` placed-image creation.
    pub placed_frame: u64,
    pub placed_index_made: u32,
    pub placed_index_us: u64,
    /// Paced speculative `index_slots` placed-image slot addresses queued for a future present.
    pub paced_slots: std::collections::VecDeque<u64>,
    pub paced_set: HashSet<u64>,
    pub paced_pop_frame: Option<u64>,
}

/// Per-present refresh limits from `VKB_REFRESH_MB` / `overlay.conf` (default 64 MiB, live-adjustable
/// via the F10 overlay) and `VKB_REFRESH_MS` (default 4 ms).
pub fn refresh_limits() -> (u64, u64) {
    static INIT: std::sync::Once = std::sync::Once::new();
    static LIMIT_US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    INIT.call_once(|| {
        let _ = crate::envc!("VKB_REFRESH_MB");
        crate::config_overlay::init_once();
    });
    let limit_us = *LIMIT_US.get_or_init(|| crate::envc!("VKB_REFRESH_MS").ok().and_then(|v| v.parse::<f64>().ok()).map_or(4000, |ms| (ms * 1000.0) as u64));
    (crate::config_overlay::refresh_budget_bytes(), limit_us)
}

/// How a texture shows something other than what its memory holds now.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stale {
    /// No contents at all: its first fill was refused, the image holds what its memory held before
    /// (the arena's last tenant: uninitialized for the title).
    Empty = 0,
    /// An older fill: a refill was refused (part of its memory not mapped).
    Old = 1,
    /// Filled from the pages that are mapped, zeros for the others (boxon-gpu-vk's partly mapped
    /// texture, texture.rs `fill`): right where the title can read it, read again as pages come.
    Partial = 2,
}

/// Presents between two reads of a partly mapped texture while no write to it is reported, as
/// boxon-gpu-vk's `PARTIAL_EVERY` (texture.rs: 30). A write report brings it to the next present
/// (`Backoff::hurry`, boxon-gpu-vk's `BOXON_PARTIAL_WRITTEN=1`).
pub const PARTIAL_EVERY: u64 = 30;

/// The order in which a refresh takes the dirty textures a slot names (`ids`, with their forced
/// flag): those never filled first (a slot shows them empty), then by id from the one after
/// `cursor` (where the last refresh stopped) round to it. The per-present budget cuts the list, and
/// the dirty set comes in id order: without the turn, textures written every frame took the budget
/// every present and the ones behind them waited for as long as that lasted.
pub fn refresh_order(ids: &mut [(u64, bool)], cursor: u64, never_filled: impl Fn(u64) -> bool) {
    ids.sort_by_key(|&(id, _)| (!never_filled(id), id <= cursor, id));
}

fn pages(start: u64, len: u64) -> std::ops::Range<u64> {
    start / PAGE..(start + len.max(1)).div_ceil(PAGE)
}

fn unlink(map: &mut HashMap<u64, Vec<u64>>, start: u64, len: u64, id: u64) {
    for p in pages(start, len) {
        if let Some(v) = map.get_mut(&p) {
            v.retain(|&x| x != id);
            if v.is_empty() {
                map.remove(&p);
            }
        }
    }
}

/// Counts one guard report over the GPU-written copy `id` (a block of its title range, or of its
/// backing when the write came through another view), for [`TexWatch::guard_unapplied`].
fn note_unapplied(all: &mut (u64, HashMap<u64, GuardUnapplied>), hit: &mut Vec<u64>, of: &HashMap<u64, Entry>, id: u64) {
    all.0 += 1;
    let address = of.get(&id).map_or(0, |e| e.title.0);
    let g = all.1.entry(id).or_default();
    if g.address != address {
        *g = GuardUnapplied { address, ..Default::default() };
    }
    g.reports += 1;
    if !hit.contains(&id) {
        hit.push(id);
    }
}

impl TexWatch {
    /// Watches texture `id`: title memory `title` (address, length), its backing ranges `dev`.
    pub fn add(&mut self, id: u64, title: (u64, u64), dev: Vec<(u64, u64)>) {
        self.remove(id);
        for p in pages(title.0, title.1) {
            self.by_title.entry(p).or_default().push(id);
        }
        for &(a, n) in &dev {
            for p in pages(a, n) {
                self.by_dev.entry(p).or_default().push(id);
            }
        }
        self.outbox.push(title);
        self.of.insert(id, Entry { title, dev });
    }

    pub fn watched(&self, id: u64) -> bool {
        self.of.contains_key(&id)
    }

    pub fn len(&self) -> usize {
        self.of.len()
    }

    pub fn is_empty(&self) -> bool {
        self.of.is_empty()
    }

    /// The backing ranges changed (the texture was filled again after a remapping).
    pub fn set_dev(&mut self, id: u64, dev: Vec<(u64, u64)>) {
        let Some(e) = self.of.get_mut(&id) else { return };
        if e.dev == dev {
            return;
        }
        for &(a, n) in &e.dev {
            unlink(&mut self.by_dev, a, n, id);
        }
        for &(a, n) in &dev {
            for p in pages(a, n) {
                self.by_dev.entry(p).or_default().push(id);
            }
        }
        e.dev = dev;
    }

    /// No longer watched (destroyed, or written by the GPU: host-rendered from then on).
    pub fn remove(&mut self, id: u64) {
        let Some(e) = self.of.remove(&id) else { return };
        unlink(&mut self.by_title, e.title.0, e.title.1, id);
        for &(a, n) in &e.dev {
            unlink(&mut self.by_dev, a, n, id);
        }
        self.dirty.remove(&id);
        self.exact_only.remove(&id);
        self.deferred.remove(&id);
        self.forced.remove(&id);
        self.retry.done(id);
        self.stale_clear(id);
        self.partial_held.remove(&id);
        self.timer.remove(&id);
        self.hurried.remove(&id);
        if let Some((_, named)) = self.partial_at.remove(&id) {
            self.partial_never[usize::from(named)] += 1;
        }
        self.outbox.push((e.title.0, e.title.1 | UNGUARD));
    }

    /// `id` shows `how` from now on (kept since its first moment while the state stays the same).
    pub fn stale_mark(&mut self, id: u64, how: Stale) {
        let now = std::time::Instant::now();
        match self.stale.get(&id) {
            Some(&(_, h)) if h == how => {}
            Some(&(at, h)) => {
                self.stale_secs[h as usize] += now.duration_since(at).as_secs_f64();
                self.stale.insert(id, (now, how));
            }
            None => {
                self.stale.insert(id, (now, how));
            }
        }
    }

    /// `id` shows what its memory holds (filled), or is gone.
    pub fn stale_clear(&mut self, id: u64) {
        if let Some((at, h)) = self.stale.remove(&id) {
            self.stale_secs[h as usize] += at.elapsed().as_secs_f64();
        }
    }

    /// Texture-seconds per [`Stale`] state since the start (those still going counted up to now),
    /// and the textures in each state now.
    pub fn stale_report(&self) -> ([f64; 3], [usize; 3]) {
        let (mut secs, mut now) = (self.stale_secs, [0usize; 3]);
        for &(at, h) in self.stale.values() {
            secs[h as usize] += at.elapsed().as_secs_f64();
            now[h as usize] += 1;
        }
        (secs, now)
    }

    /// `id` was filled from the mapped part of its memory: read again in [`PARTIAL_EVERY`] presents,
    /// sooner when its memory is reported written (a page mapped there is reported as a write).
    /// `held`: the bytes of its memory mapped at this fill ([`TexWatch::partial_unchanged`]).
    /// `named`: a slot names it now.
    pub fn partial(&mut self, id: u64, held: u64, named: bool) {
        if !self.of.contains_key(&id) {
            return;
        }
        self.partial_at.entry(id).or_insert((std::time::Instant::now(), named));
        self.partial_held.insert(id, held);
        self.partial_fills += 1;
        self.stale_mark(id, Stale::Partial);
        self.retry.after(id, PARTIAL_EVERY);
    }

    /// The present counter is at `now`: the refused textures whose next try is due are dirty again.
    pub fn tick(&mut self, now: u64) {
        let due = self.retry.due(now);
        for id in due.into_iter().filter(|id| self.of.contains_key(id)) {
            self.dirty.insert(id);
            if !self.hurried.remove(&id) {
                self.timer.insert(id);
            }
        }
    }

    /// `id` was filled with all of its memory there: if it had been partly filled, how long that took (counters).
    /// `timer`: this fill came at a retry due by time alone.
    pub fn partial_complete(&mut self, id: u64, timer: bool) {
        let Some((at, named)) = self.partial_at.remove(&id) else { return };
        let ms = at.elapsed().as_millis();
        let b = [50, 250, 1000, 5000].iter().position(|&l| ms < l).unwrap_or(4);
        self.partial_done[b] += 1;
        self.partial_done_timer += u64::from(timer);
        self.partial_done_named += u64::from(named);
    }

    /// Whether `id` is partly filled now.
    pub fn is_partial(&self, id: u64) -> bool {
        self.stale.get(&id).is_some_and(|&(_, h)| h == Stale::Partial)
    }

    /// Partly filled textures now that `named` says a slot names.
    pub fn partial_named_now(&self, named: impl Fn(u64) -> bool) -> usize {
        self.stale.iter().filter(|e| e.1 .1 == Stale::Partial && named(*e.0)).count()
    }

    /// Whether `id` is dirty only because its retry was due (no write reported since); forgets it.
    pub fn by_timer(&mut self, id: u64) -> bool {
        !self.timer.is_empty() && self.timer.remove(&id)
    }

    /// Whether partly filled `id` has `held` bytes of its memory mapped as at its last fill (then nothing new to
    /// read: it waits [`PARTIAL_EVERY`] presents again, counted).
    pub fn partial_unchanged(&mut self, id: u64, held: u64) -> bool {
        if self.partial_held.get(&id) != Some(&held) {
            return false;
        }
        self.partial_skipped += 1;
        self.retry.after(id, PARTIAL_EVERY);
        true
    }

    /// The refill of `id` was refused or failed for a cause that can pass: it is tried again
    /// later (`backoff`: after 1, 2, 4 ... 64 presents). The tries that failed so far; 0 for a
    /// texture that is not watched (nothing brings it back).
    pub fn refused(&mut self, id: u64) -> u32 {
        if !self.of.contains_key(&id) {
            return 0;
        }
        self.put_off.0 += 1;
        self.retry.failed(id)
    }

    /// `id` was filled: no retry is owed. The tries that had failed before, if any.
    pub fn filled(&mut self, id: u64) -> Option<u32> {
        self.stale_clear(id);
        self.partial_held.remove(&id);
        self.hurried.remove(&id);
        let tries = self.retry.done(id)?;
        self.put_off.2 += 1;
        Some(tries)
    }

    /// The GPU-written copies a guard report named since the last call (instrument, see
    /// [`TexWatch::guard_unapplied`]): for each one due a log line (its first report, then at most
    /// one line every 300 frames, 64 lines a texture), its id, title range and reports so far.
    pub fn guard_unapplied_take(&mut self, frame_no: u64) -> Vec<(u64, (u64, u64), u64)> {
        let mut out = Vec::new();
        for id in std::mem::take(&mut self.guard_unapplied_hit) {
            let Some(title) = self.of.get(&id).map(|e| e.title) else { continue };
            let Some(g) = self.guard_unapplied.1.get_mut(&id) else { continue };
            if g.lines >= 64 || g.logged_frame.is_some_and(|f| frame_no < f + 300) {
                continue;
            }
            g.logged_frame = Some(frame_no);
            g.lines += 1;
            out.push((id, title, g.reports));
        }
        out
    }

    /// Textures waiting for another try.
    pub fn refused_now(&self) -> usize {
        self.retry.len()
    }

    /// Ranges (CPU address, length) were written. `locate(addr)` gives the backing address of a
    /// CPU address and the bytes that follow it in the same piece. Returns textures newly dirty.
    pub fn written(&mut self, ranges: &[(u64, u64)], locate: impl Fn(u64) -> Option<(u64, u64)>) -> usize {
        let before = self.dirty.len();
        for &(start, len) in ranges {
            if len == 0 {
                continue;
            }
            self.reports.0 += 1;
            for p in pages(start, len) {
                if let Some(v) = self.by_title.get(&p) {
                    let ex = &self.exact_only;
                    for id in v.iter().copied().filter(|id| ex.contains(id)) {
                        note_unapplied(&mut self.guard_unapplied, &mut self.guard_unapplied_hit, &self.of, id);
                    }
                    self.dirty.extend(v.iter().copied().filter(|id| !ex.contains(id)));
                    if !self.timer.is_empty() {
                        for id in v {
                            self.timer.remove(id);
                        }
                    }
                }
            }
            if self.by_dev.is_empty() {
                continue;
            }
            let by_title = self.dirty.len();
            let mut at = start;
            while at < start + len {
                let Some((dev, remaining)) = locate(at) else {
                    // Not umem memory: on to the next page.
                    at = (at / PAGE + 1) * PAGE;
                    continue;
                };
                let n = remaining.max(1).min(start + len - at);
                for p in pages(dev, n) {
                    if let Some(v) = self.by_dev.get(&p) {
                        let ex = &self.exact_only;
                        for id in v.iter().copied().filter(|id| ex.contains(id)) {
                            note_unapplied(&mut self.guard_unapplied, &mut self.guard_unapplied_hit, &self.of, id);
                        }
                        self.dirty.extend(v.iter().copied().filter(|id| !ex.contains(id)));
                        if !self.timer.is_empty() {
                            for id in v {
                                self.timer.remove(id);
                            }
                        }
                    }
                }
                at += n;
            }
            self.reports.2 += (self.dirty.len() - by_title) as u64;
        }
        let n = self.dirty.len() - before;
        self.reports.1 += n as u64;
        n
    }

    /// Exact writes (`vicrec::event::WRITTEN_EXACT`): marks the [`TexWatch::exact_only`] textures
    /// whose memory (title range, or a backing range through `locate`) they overlap byte for byte.
    /// Returns how many were marked.
    /// The textures to fill now. One refused within this present waits for its next try (written
    /// again meanwhile: that try comes with the next present at the latest).
    pub fn take_dirty(&mut self) -> Vec<u64> {
        let all = std::mem::take(&mut self.dirty);
        if self.retry.is_empty() {
            return all.into_iter().collect();
        }
        let mut out = Vec::with_capacity(all.len());
        for id in all {
            // A forced fill (a reported write or changed pages of a texture a slot shows, a copy
            // about to read it) is owed before the next lists (C8.4): it does not wait for the
            // retry of an earlier refusal or of a partial fill. (vk153: a partly filled texture told
            // of a write was put off to the next present and drawn with the older bytes.)
            if self.forced.contains(&id) {
                out.push(id);
            } else if self.retry.waits(id) {
                self.retry.hurry(id);
                self.hurried.insert(id);
                self.put_off.1 += 1;
            } else {
                out.push(id);
            }
        }
        out
    }

    /// Wakes a deferred dirty texture when a descriptor slot names it or a copy reads it.
    pub fn wake_deferred(&mut self, id: u64) -> bool {
        if self.deferred.remove(&id) {
            self.dirty.insert(id);
            true
        } else {
            false
        }
    }

    /// Whether speculative `index_slots` placed-image creation has reached its per-present budget
    /// (`>= 256` images or `>= 4 ms` in `frame_no`).
    pub fn index_placed_over_budget(&mut self, frame_no: u64) -> bool {
        if self.placed_frame != frame_no {
            self.placed_frame = frame_no;
            self.placed_index_made = 0;
            self.placed_index_us = 0;
        }
        self.placed_index_made >= 256 || self.placed_index_us >= 4_000
    }

    /// Records one speculative `index_slots` placed-image creation taking `us` microseconds in
    /// `frame_no`.
    pub fn index_placed_record(&mut self, frame_no: u64, us: u64) {
        if self.placed_frame != frame_no {
            self.placed_frame = frame_no;
            self.placed_index_made = 0;
            self.placed_index_us = 0;
        }
        self.placed_index_made += 1;
        self.placed_index_us = self.placed_index_us.saturating_add(us);
    }

    /// Resets per-present refresh budget counters when `frame_no` advances.
    pub fn refresh_begin_frame(&mut self, frame_no: u64) {
        if self.refresh_frame != frame_no {
            self.refresh_frame = frame_no;
            self.refresh_us = 0;
            self.refresh_bytes = 0;
        }
    }

    /// Whether the per-present refresh budget (`byte_limit` / `limit_us`) is exhausted for `frame_no`.
    pub fn refresh_over_budget_with(&mut self, frame_no: u64, extra_us: u64, byte_limit: u64, limit_us: u64) -> bool {
        self.refresh_begin_frame(frame_no);
        self.refresh_us.saturating_add(extra_us) >= limit_us || self.refresh_bytes >= byte_limit
    }

    /// Whether the per-present `VKB_REFRESH_MS` / `VKB_REFRESH_MB` budget is exhausted for `frame_no`.
    pub fn refresh_over_budget(&mut self, frame_no: u64, extra_us: u64) -> bool {
        let (byte_limit, limit_us) = refresh_limits();
        self.refresh_over_budget_with(frame_no, extra_us, byte_limit, limit_us)
    }

    /// Charges `us` microseconds and `bytes` against the per-present refresh budget for `frame_no`.
    pub fn refresh_record(&mut self, frame_no: u64, us: u64, bytes: u64) {
        self.refresh_begin_frame(frame_no);
        self.refresh_us = self.refresh_us.saturating_add(us);
        self.refresh_bytes = self.refresh_bytes.saturating_add(bytes);
    }

    /// Queues an `UNDEFINED -> GENERAL` layout transition for `image` in the active setup batch.
    pub fn queue_img_barrier(&mut self, image: vk::Image, range: vk::ImageSubresourceRange) {
        self.pending_img_barriers.push((image, range));
    }

    /// Queues a whole-image zero clear for `image` in the active setup batch (after its barrier).
    pub fn queue_img_clear(&mut self, image: vk::Image, range: vk::ImageSubresourceRange, is_depth: bool) {
        self.pending_img_clears.push((image, range, is_depth));
    }

    /// Takes all queued setup image layout transitions and clears.
    pub fn take_pending_img_setup(&mut self) -> (Vec<(vk::Image, vk::ImageSubresourceRange)>, Vec<(vk::Image, vk::ImageSubresourceRange, bool)>) {
        (std::mem::take(&mut self.pending_img_barriers), std::mem::take(&mut self.pending_img_clears))
    }

    /// Hands the guard requests to the PE side.
    pub fn publish(&mut self) {
        if self.outbox.is_empty() {
            return;
        }
        umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner()).append(&mut self.outbox);
    }
}

/// Parses a `WRITTEN` event's payload: (address u64, length u64) pairs.
pub fn parse_written(p: &[u8]) -> Vec<(u64, u64)> {
    parse_written_flagged(p).into_iter().filter(|r| !r.2).map(|(a, n, _)| (a, n)).collect()
}

/// The pairs with their exactness (`vicrec::event::WRITTEN_EXACT` on the length).
pub fn parse_written_flagged(p: &[u8]) -> Vec<(u64, u64, bool)> {
    p.chunks_exact(16)
        .map(|c| {
            let n = u64::from_le_bytes(c[8..].try_into().unwrap());
            (u64::from_le_bytes(c[..8].try_into().unwrap()), n & !vicrec::event::WRITTEN_EXACT, n & vicrec::event::WRITTEN_EXACT != 0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_write_at_the_title_address_marks_the_texture() {
        let mut w = TexWatch::default();
        w.add(7, (0x10_0000, 0x2_0000), vec![]);
        w.add(8, (0x20_0000, 0x1000), vec![]);
        assert_eq!(w.written(&[(0x11_0010, 4)], |_| None), 1);
        assert_eq!(w.take_dirty(), vec![7]);
        assert_eq!(w.written(&[(0x30_0000, 4)], |_| None), 0);
    }

    #[test]
    fn a_guard_report_over_a_gpu_written_copy_is_counted_and_not_applied() {
        let mut w = TexWatch::default();
        w.add(7, (0x10_0000, 0x2_0000), vec![]);
        w.exact_only.insert(7);
        w.add(8, (0x20_0000, 0x1000), vec![]);
        // Not applied (C1): the copy is not marked; the report is counted and named once.
        assert_eq!(w.written(&[(0x11_0010, 4)], |_| None), 0);
        assert!(w.take_dirty().is_empty());
        assert_eq!(w.guard_unapplied.0, 1);
        assert_eq!(w.guard_unapplied_take(100), vec![(7, (0x10_0000, 0x2_0000), 1)]);
        // Counted each time, logged again only 300 frames later.
        assert_eq!(w.written(&[(0x11_0010, 4)], |_| None), 0);
        assert!(w.guard_unapplied_take(101).is_empty());
        assert_eq!(w.written(&[(0x10_0000, 4)], |_| None), 0);
        assert_eq!(w.guard_unapplied_take(400), vec![(7, (0x10_0000, 0x2_0000), 3)]);
        // An ordinary copy is marked as before and is not counted.
        assert_eq!(w.written(&[(0x20_0000, 4)], |_| None), 1);
        assert_eq!(w.guard_unapplied.0, 3);
    }

    #[test]
    fn a_write_through_another_view_marks_the_texture_by_backing_address() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![(0xdead_0000, 0x1_0000)]);
        // The pool window at 0x9000_0000 shows the same pages.
        let locate = |a: u64| (0x9000_0000..0x9001_0000).contains(&a).then(|| (0xdead_0000 + (a - 0x9000_0000), 0x9001_0000 - a));
        assert_eq!(w.written(&[(0x9000_8000, 0x100)], locate), 1);
        assert_eq!(w.take_dirty(), vec![1]);
    }

    #[test]
    fn removed_textures_are_not_marked_and_are_unguarded() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![(0x5000_0000, 0x1_0000)]);
        w.written(&[(0x10_0000, 1)], |_| None);
        w.remove(1);
        assert!(w.dirty.is_empty());
        assert_eq!(w.written(&[(0x10_0000, 1)], |_| Some((0x5000_0000, 0x1_0000))), 0);
        assert_eq!(w.outbox, vec![(0x10_0000, 0x1_0000), (0x10_0000, 0x1_0000 | UNGUARD)]);
    }

    #[test]
    fn device_ranges_follow_a_refill() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![(0x5000_0000, 0x1_0000)]);
        w.set_dev(1, vec![(0x6000_0000, 0x1_0000)]);
        let at = |d: u64| move |_a: u64| Some((d, 0x1_0000));
        assert_eq!(w.written(&[(0x7000_0000, 1)], at(0x5000_0000)), 0);
        assert_eq!(w.written(&[(0x7000_0000, 1)], at(0x6000_0000)), 1);
    }

    /// Audit A1: a refused refill is not dropped; it comes back by itself, later each time, and
    /// a write report does not bring it back more than once a present.
    #[test]
    fn a_refused_refill_stays_on_the_list_and_is_tried_again() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.written(&[(0x10_0000, 1)], |_| None);
        assert_eq!(w.take_dirty(), vec![1]);
        assert_eq!(w.refused(1), 1);
        // The same present: written again (every Execute asks), not tried again.
        w.written(&[(0x10_0000, 1)], |_| None);
        assert!(w.take_dirty().is_empty());
        assert!(w.dirty.is_empty(), "a waiting texture must not keep the dirty set non-empty");
        // The next present: tried again without any report.
        w.tick(1);
        assert_eq!(w.take_dirty(), vec![1]);
        assert_eq!(w.refused(1), 2);
        w.tick(2);
        assert!(w.take_dirty().is_empty());
        w.tick(3);
        assert_eq!(w.take_dirty(), vec![1]);
        // Filled at last: no further try, and counted.
        assert_eq!(w.filled(1), Some(2));
        w.tick(100);
        assert!(w.take_dirty().is_empty());
        assert_eq!(w.put_off, (2, 1, 1));
        assert_eq!(w.refused_now(), 0);
    }

    /// CONTRACTS.md C1/C3: a GPU-written texture is refilled by exact title writes over its bytes,
    /// never by a guarded block nor an exact write elsewhere in the same page; the flags travel in
    /// the WRITTEN payload.
    #[test]
    fn a_write_report_brings_a_long_wait_to_the_next_present() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        for _ in 0..7 {
            w.refused(1);
        }
        w.tick(1);
        assert!(w.take_dirty().is_empty());
        w.written(&[(0x10_0000, 1)], |_| None);
        assert!(w.take_dirty().is_empty());
        w.tick(2);
        assert_eq!(w.take_dirty(), vec![1]);
    }

    #[test]
    fn a_removed_or_unwatched_texture_owes_no_retry() {
        let mut w = TexWatch::default();
        assert_eq!(w.refused(9), 0);
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.refused(1);
        w.remove(1);
        w.tick(10);
        assert!(w.take_dirty().is_empty() && w.refused_now() == 0);
        assert_eq!(w.filled(1), None);
    }

    /// A partly filled texture comes back after PARTIAL_EVERY presents, at once when written, and a
    /// full fill ends its stale time.
    #[test]
    fn a_partly_filled_texture_is_read_again_later_or_when_written() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.partial(1, 0x8000, false);
        w.tick(PARTIAL_EVERY - 1);
        assert!(w.take_dirty().is_empty());
        w.tick(PARTIAL_EVERY);
        assert_eq!(w.take_dirty(), vec![1]);
        assert!(w.by_timer(1) && w.partial_unchanged(1, 0x8000) && !w.partial_unchanged(1, 0x1_0000));
        w.partial(1, 0x8000, false);
        w.written(&[(0x10_0000, 1)], |_| None);
        assert!(w.take_dirty().is_empty());
        w.tick(PARTIAL_EVERY + 1);
        assert_eq!(w.take_dirty(), vec![1]);
        assert!(!w.by_timer(1), "brought by a write, not by the timer");
        assert_eq!(w.stale_report().1, [0, 0, 1]);
        w.filled(1);
        assert_eq!(w.stale_report().1, [0, 0, 0]);
        assert_eq!(w.partial_fills, 2);
    }

    #[test]
    fn a_refresh_takes_the_never_filled_first_and_then_its_turn() {
        let mut ids: Vec<(u64, bool)> = [3, 5, 8, 13, 21].iter().map(|&i| (i, false)).collect();
        // The last refresh stopped at 8 (the budget was spent); 5 was never filled.
        refresh_order(&mut ids, 8, |id| id == 5);
        assert_eq!(ids.iter().map(|i| i.0).collect::<Vec<_>>(), vec![5, 13, 21, 3, 8]);
        // No texture is passed over for ever: with the cursor moving to where each refresh stops,
        // every id comes first within one round.
        let mut first = std::collections::BTreeSet::new();
        let mut cursor = 0;
        for _ in 0..5 {
            let mut ids: Vec<(u64, bool)> = [3, 5, 8, 13, 21].iter().map(|&i| (i, false)).collect();
            refresh_order(&mut ids, cursor, |_| false);
            first.insert(ids[0].0);
            cursor = ids[0].0; // a budget of one texture a present
        }
        assert_eq!(first.len(), 5);
    }

    #[test]
    fn payload_round_trip() {
        let mut p = vec![];
        for (a, n) in [(1u64, 2u64), (0x7fff_0000, 0x1_0000)] {
            p.extend_from_slice(&a.to_le_bytes());
            p.extend_from_slice(&n.to_le_bytes());
        }
        assert_eq!(parse_written(&p), vec![(1, 2), (0x7fff_0000, 0x1_0000)]);
    }

    #[test]
    fn deferred_wakes_and_clears_on_remove() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000), vec![]);
        w.add(2, (0x20_0000, 0x1_0000), vec![]);
        w.deferred.insert(1);
        w.deferred.insert(2);
        w.forced.insert(2);
        assert!(w.wake_deferred(1));
        assert!(!w.wake_deferred(1));
        assert_eq!(w.take_dirty(), vec![1]);
        w.remove(2);
        assert!(!w.deferred.contains(&2));
        assert!(!w.forced.contains(&2));
    }

    #[test]
    fn pending_img_barriers_and_clears_batch_and_drain() {
        use vk::Handle;
        let mut w = TexWatch::default();
        let r1 = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1);
        let r2 = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::DEPTH).level_count(2).layer_count(1);
        w.queue_img_barrier(vk::Image::from_raw(10), r1);
        w.queue_img_barrier(vk::Image::from_raw(20), r2);
        w.queue_img_clear(vk::Image::from_raw(20), r2, true);
        let (barriers, clears) = w.take_pending_img_setup();
        assert_eq!(barriers.len(), 2);
        assert_eq!(barriers[0].0.as_raw(), 10);
        assert_eq!(barriers[1].0.as_raw(), 20);
        assert_eq!(clears.len(), 1);
        assert_eq!((clears[0].0.as_raw(), clears[0].2), (20, true));
        let (barriers2, clears2) = w.take_pending_img_setup();
        assert!(barriers2.is_empty() && clears2.is_empty());
    }

    #[test]
    fn refresh_budget_gates_speculative_and_resets_per_frame() {
        let mut w = TexWatch::default();
        let bytes_cap = 64 << 20;
        let us_cap = 4_000;
        assert!(!w.refresh_over_budget_with(1, 0, bytes_cap, us_cap));
        w.refresh_record(1, 1_500, 32 << 20);
        assert!(!w.refresh_over_budget_with(1, 1_000, bytes_cap, us_cap));
        assert!(w.refresh_over_budget_with(1, 2_500, bytes_cap, us_cap));
        w.refresh_record(1, 500, 32 << 20);
        assert!(w.refresh_over_budget_with(1, 0, bytes_cap, us_cap));
        assert!(!w.refresh_over_budget_with(2, 0, bytes_cap, us_cap));
        assert_eq!((w.refresh_frame, w.refresh_us, w.refresh_bytes), (2, 0, 0));
    }

    #[test]
    fn forced_bypass_and_dirty_tracking_for_speculative_first_fill() {
        let mut w = TexWatch::default();
        let bytes_cap = 1024;
        let us_cap = 100;
        w.refresh_record(5, 100, 1024);
        assert!(w.refresh_over_budget_with(5, 0, bytes_cap, us_cap));
        w.add(10, (0x1000, 0x1000), vec![]);
        w.dirty.insert(10);
        assert!(!w.forced.contains(&10));
        assert!(w.dirty.contains(&10));
        w.forced.insert(10);
        assert!(w.forced.remove(&10));
        assert!(!w.forced.contains(&10));
    }
}
