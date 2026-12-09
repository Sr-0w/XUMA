//! `XUMA_TEXPRESENCE=1` (debug, off by default): the presence of textures on the meshes, per
//! present, so that a frame where the meshes' textures go missing names the mechanism that took
//! them. A light companion of the material tracker (its slot causes, `slot_why`, are recorded
//! when either is on): no per-draw identity, no footprint, no report file; per-present counters,
//! and details only on a spike.
//!
//! **What is counted.** The slot reads the PE side sends with each graphics call (draws, indexed
//! draws, mesh dispatches, and indirect executes while a graphics pipeline is bound; not compute
//! dispatches), each host index once per present at its first read, after the call's slot writes:
//! what the submission's slot update carries for it. The title's words say what the slot should
//! hold (the view table: a texture view, a placed texture, a buffer, a stale entry); the renderer's
//! own state says what it holds (`slot_img`, `shown`, `buffer_slots`, `slot_why`, `tex_keys`, the
//! texture watch). Each texture read falls in one class ([`Cat`]):
//! * `ok`: a filled texture copy, or an image not from title memory (render target, GPU-written);
//! * `null`: the title's own null view (resource 0);
//! * `unfilled`: a copy not filled yet (`GPU_UNFILLED`), partly filled, or an older fill;
//! * `remade`: a copy let go (evicted, source gone) and not made again, made again in the last two
//!   presents, or a slot naming a copy the renderer no longer has;
//! * `stale`: words naming a view-table entry that is forgotten or of another generation, or past
//!   the table, or that resolve to no view where the slot showed an image before;
//! * `dropped`: a slot nulled by a supersede, a level replacement, a dropped in-place image, a
//!   source gone (`Slot::Dropped`) or left null by Live (`stale_words`);
//! * `other`: any other null (a retry owed, a final refusal, no write recorded) or a buffer view
//!   where the words name a texture.
//!
//! **Events.** Counters of the mechanisms that touch many textures at once, by present (from any
//! thread: relaxed atomics, [`ev`]): evictions, re-creations, retirements, slots nulled by kind,
//! fills, view-table events, heap rebuilds, slot-store updates and their failures, pipeline cache
//! saves.
//!
//! **Lines** (the run log, err.log):
//! * every 60 presents, `texpresence: presents A-B ...`: the window's classes (sums and the worst
//!   present), the events summed;
//! * on a spike, `texpresence SPIKE present N ...`: non-`ok` reads far above the running median
//!   ([`spike`]), or `ok` reads far below theirs ([`ok_drop`]); the present's classes, the events of
//!   this present and the one before, and the first offending reads.
//!
//! Cost when off: one load of a `OnceLock<bool>` per hook.

use crate::VulkanBackend;
use frame::scan::SlotRead;
use frame::views::{ResolvedRef, View};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether `XUMA_TEXPRESENCE=1`.
#[inline]
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_TEXPRESENCE").is_ok_and(|v| v == "1"))
}

/// Presents of history the medians are taken over.
const HISTORY: usize = 120;
/// A spike: non-`ok` reads above `RATIO` times the median and at least `FLOOR` above it.
const RATIO: u64 = 4;
const FLOOR: u64 = 64;
/// An `ok` drop: `ok` reads below a quarter of their median, when that median is at least this.
const OK_FLOOR: u64 = 256;
/// Offending reads kept per present for the spike line.
const OFFENDERS: usize = 16;
/// Presents between window lines.
const WINDOW: u64 = 60;

macro_rules! events {
    ($($name:ident = $text:literal),* $(,)?) => {
        /// The events counted per present (module text).
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum Ev { $($name),* }
        const EV_NAMES: &[&str] = &[$($text),*];
    };
}

events! {
    NullWrites = "null descriptors written",
    Evicted = "copies evicted",
    ReserveEvicted = "of them by the reserve at a present",
    ReclaimAtLimit = "reclaims at the limit",
    ReclaimWaits = "reclaim waits for the GPU",
    Remade = "copies made again (lazy)",
    Retired = "images retired",
    RetiredShown = "of them kept for slots showing them",
    SupersedeNulled = "slots nulled by a placed supersede",
    LevelNulled = "slots nulled by a level replacement",
    StaleNulled = "slots nulled by an in-place image dropped",
    SourceGoneNulled = "slots nulled by a source gone",
    EntryIdleNulled = "entries nulled by an idle eviction",
    RetrySlots = "slots written again at Executes",
    IndexSlots = "index slots read at Executes",
    Fills = "fills (first and refills)",
    FillsDeferred = "fills deferred (unfilled)",
    FillsPartial = "partial fills",
    ViewEntries = "view-table entries",
    ViewForgets = "view-table forgets",
    ViewRefused = "view-table events refused",
    HeapRebuilds = "view heap rebuilds",
    StoreUpdates = "slot updates",
    StoreBlocks = "slot update blocks",
    StoreNoStaging = "slot updates skipped (no staging memory)",
    StoreLost = "slot updates lost (no command buffer)",
    StoreWritePast = "descriptor writes past the buffer",
    CacheSaves = "pipeline cache saves",
}

const EVS: usize = EV_NAMES.len();
static EV: [AtomicU64; EVS] = [const { AtomicU64::new(0) }; EVS];

/// Counts `n` events of kind `e` (from any thread). One `OnceLock` load when off.
#[inline]
pub(crate) fn ev(e: Ev, n: u64) {
    if n != 0 && on() {
        EV[e as usize].fetch_add(n, Relaxed);
    }
}

fn ev_now() -> [u64; EVS] {
    std::array::from_fn(|i| EV[i].load(Relaxed))
}

/// The class of a texture read (module text).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cat {
    Ok = 0,
    Null = 1,
    Unfilled = 2,
    Remade = 3,
    Stale = 4,
    Dropped = 5,
    Other = 6,
}

const CATS: usize = 7;
const CAT_NAMES: [&str; CATS] = ["ok", "null", "unfilled", "remade", "stale", "dropped", "other"];

/// What the title's words at a slot name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Words {
    /// A texture view (shader resource of an image, or a placed texture); its resource (0 for the
    /// title's null view, for placed views the id is not known: 0).
    Texture { resource: u64, placed: bool },
    /// A buffer, constant, sampler or unordered view: not a sampled texture.
    NotTexture,
    /// Not a view record.
    NotAView,
    /// A view-table entry forgotten or of another generation.
    StaleEntry,
    /// An entry past the table, or a placed shape that is not there.
    Beyond,
}

/// What the renderer's state says of a slot (gathered by [`VulkanBackend::texp_reads`]).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Facts {
    /// `slot_img`: the copy filled from title memory it shows (0: none).
    pub tex: u64,
    pub tex_alive: bool,
    pub filled: bool,
    pub partial: bool,
    pub old: bool,
    /// Made again (after a let-go) in this present or the one before.
    pub remade_now: bool,
    /// Another image shown (`shown`).
    pub image: bool,
    /// A buffer view shown.
    pub buffer: bool,
    /// `slot_why`'s code for a null slot.
    pub why: u8,
    /// Live left it null (`stale_words`).
    pub stale_word: bool,
    /// The slot showed an image at an earlier read.
    pub ever_image: bool,
    /// The texture the words name is let go and not made again (`lazy`).
    pub let_go: bool,
}

/// The class of a read whose words are `w` and state `f`; None: not a texture read.
pub(crate) fn classify(w: Words, f: &Facts) -> Option<(Cat, &'static str)> {
    use umem::mattrack::Slot;
    if w == Words::NotTexture {
        return None;
    }
    if f.tex != 0 {
        return Some(if !f.tex_alive {
            (Cat::Remade, "names a copy the renderer no longer has")
        } else if f.remade_now {
            (Cat::Remade, "copy made again after a let-go")
        } else if !f.filled {
            (Cat::Unfilled, "copy not filled yet")
        } else if f.partial {
            (Cat::Unfilled, "copy partly filled")
        } else if f.old {
            (Cat::Unfilled, "copy holds an older fill")
        } else {
            (Cat::Ok, "copy")
        });
    }
    if f.image {
        return Some((Cat::Ok, "image"));
    }
    let texture = matches!(w, Words::Texture { .. });
    if f.buffer {
        return texture.then_some((Cat::Other, "a buffer view where the words name a texture"));
    }
    // A null descriptor.
    match w {
        Words::StaleEntry => return Some((Cat::Stale, "view-table entry forgotten or of another generation")),
        Words::Beyond => return Some((Cat::Stale, "view-table entry past the table (or no placed shape)")),
        _ => {}
    }
    if f.stale_word {
        return Some((Cat::Dropped, "left null by Live after a supersede (stale_words)"));
    }
    let why = Slot::from_code(f.why);
    if f.why != crate::mattrack::WRITTEN && why == Slot::Dropped {
        return Some((Cat::Dropped, "image dropped under the slot (supersede, level, remap, source gone)"));
    }
    if w == Words::NotAView {
        return f.ever_image.then_some((Cat::Stale, "words are not a view where the slot showed an image"));
    }
    if matches!(w, Words::Texture { resource: 0, placed: false }) || (f.why != crate::mattrack::WRITTEN && why == Slot::NullView) {
        return Some((Cat::Null, "the title's null view"));
    }
    if f.let_go {
        return Some((Cat::Remade, "texture let go, not made again"));
    }
    if f.why == crate::mattrack::WRITTEN {
        return Some((Cat::Other, "a buffer view without memory where the words name a texture"));
    }
    Some(match why {
        Slot::Retry => (Cat::Other, "null, retry owed"),
        Slot::Final => (Cat::Other, "null, refused for good"),
        Slot::Uncached => (Cat::Other, "null, write refused before it began"),
        Slot::NotAView => (Cat::Stale, "words resolve to no view"),
        _ => (Cat::Other, "null, no write recorded"),
    })
}

/// A non-`ok` spike: `bad` far above the running `median`.
pub(crate) fn spike(bad: u64, median: u64) -> bool {
    bad >= FLOOR && bad > RATIO * median && bad - median >= FLOOR
}

/// `ok` reads far below their running median.
pub(crate) fn ok_drop(ok: u64, median: u64) -> bool {
    median >= OK_FLOOR && ok.saturating_mul(4) < median
}

/// Running medians of the last [`HISTORY`] presents' non-`ok` and `ok` counts.
#[derive(Default)]
pub(crate) struct Detector {
    hist: VecDeque<(u64, u64)>,
}

impl Detector {
    /// The medians before this present: (non-`ok`, `ok`); None while the history is short.
    pub(crate) fn medians(&self) -> Option<(u64, u64)> {
        if self.hist.len() < HISTORY / 4 {
            return None;
        }
        let mut b: Vec<u64> = self.hist.iter().map(|h| h.0).collect();
        let mut o: Vec<u64> = self.hist.iter().map(|h| h.1).collect();
        b.sort_unstable();
        o.sort_unstable();
        Some((b[b.len() / 2], o[o.len() / 2]))
    }

    /// Checks this present's counts against the history, then adds them: (spike, ok drop).
    pub(crate) fn check(&mut self, bad: u64, ok: u64) -> (bool, bool, (u64, u64)) {
        let m = self.medians();
        if self.hist.len() == HISTORY {
            self.hist.pop_front();
        }
        self.hist.push_back((bad, ok));
        match m {
            Some((mb, mo)) => (spike(bad, mb), ok_drop(ok, mo), (mb, mo)),
            None => (false, false, (0, 0)),
        }
    }
}

/// When a texture was last made, let go and filled: (present + 1, ms since the start); 0: never.
#[derive(Clone, Copy, Default)]
struct Age {
    at: [u64; 3],
    ms: [u64; 3],
}

#[derive(Clone, Copy)]
pub(crate) enum Life {
    Made = 0,
    LetGo = 1,
    Filled = 2,
}

struct Offender {
    index: u32,
    resource: u64,
    tex: u64,
    cat: Cat,
    why: &'static str,
    age: Age,
}

#[derive(Default, Clone, Copy)]
struct Frame {
    cats: [u64; CATS],
    /// Of `ok`: images not from title memory.
    ok_image: u64,
    calls: u64,
    reads: u64,
    /// Reads outside every view heap, and reads that are no texture.
    unindexed: u64,
    not_texture: u64,
}

/// The diagnostic's state (in the material tracker's `DrawTrack`).
#[derive(Default)]
pub(crate) struct Presence {
    /// The last present: the frame being recorded ends with present `present + 1`.
    present: u64,
    /// Per host index: the frame (present + 1) of its last classification.
    seen: Vec<u32>,
    /// Per host index: the slot showed an image at a read.
    ever_image: Vec<bool>,
    cur: Frame,
    offenders: Vec<Offender>,
    ages: HashMap<u64, Age>,
    det: Detector,
    /// The window's sums, the worst present's non-`ok` count and its number, and the first present.
    win: Frame,
    win_worst: (u64, u64),
    win_from: u64,
    win_ev: [u64; EVS],
    ev_last: [u64; EVS],
    ev_prev: [u64; EVS],
    spikes: u64,
}

fn since_start_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

impl Presence {
    fn frame(&self) -> u64 {
        self.present + 1
    }

    fn age(&mut self, id: u64, what: Life) {
        if self.ages.len() >= 1 << 20 {
            self.ages.clear();
        }
        let f = self.frame();
        let a = self.ages.entry(id).or_default();
        a.at[what as usize] = f;
        a.ms[what as usize] = since_start_ms();
    }

    /// Whether index `i` is read for the first time this frame (and marks it).
    fn first(&mut self, i: u32) -> bool {
        let i = i as usize;
        if self.seen.len() <= i {
            self.seen.resize(i + 1, 0);
        }
        let f = self.frame() as u32;
        if self.seen[i] == f {
            return false;
        }
        self.seen[i] = f;
        true
    }

    fn ever_image(&mut self, i: u32, now: bool) -> bool {
        let i = i as usize;
        if self.ever_image.len() <= i {
            if !now {
                return false;
            }
            self.ever_image.resize(i + 1, false);
        }
        self.ever_image[i] |= now;
        self.ever_image[i]
    }

    /// "made 3p/52ms ago" parts of an age.
    fn age_text(&self, a: &Age) -> String {
        let (f, ms) = (self.frame(), since_start_ms());
        let mut out = vec![];
        for (k, name) in ["made", "let go", "filled"].iter().enumerate() {
            if a.at[k] != 0 {
                out.push(format!("{name} {}p/{}ms ago", f.saturating_sub(a.at[k]), ms.saturating_sub(a.ms[k])));
            }
        }
        if out.is_empty() { "no event seen".into() } else { out.join(" ") }
    }

    fn cats_text(f: &Frame) -> String {
        let c: Vec<String> = (0..CATS).map(|k| format!("{} {}", CAT_NAMES[k], f.cats[k])).collect();
        format!("{} (ok images {}); graphics calls {}, slot reads {}, not textures {}, outside the heaps {}", c.join(" "), f.ok_image, f.calls, f.reads, f.not_texture, f.unindexed)
    }
}

fn ev_text(d: &[u64; EVS]) -> String {
    let v: Vec<String> = d.iter().enumerate().filter(|e| *e.1 != 0).map(|(i, n)| format!("{} {n}", EV_NAMES[i])).collect();
    if v.is_empty() { "none".into() } else { v.join(", ") }
}

/// D3D12 shader resource view dimensions of textures (1 is a buffer, 11 a ray-tracing structure).
fn texture_dim(d: u32) -> bool {
    (2..=10).contains(&d)
}

impl VulkanBackend {
    /// Texture `id` was made, let go or filled (its age in a spike line).
    #[inline]
    pub(crate) fn texp_life(&mut self, id: u64, what: Life) {
        if on() {
            self.mattrack.texp.age(id, what);
        }
    }

    /// A list call `entry` with its slot reads `slots` ran its slot writes; `table`: Live's view
    /// table; `stale`: whether Live leaves the slot at an address null (`stale_words`).
    pub(crate) fn texp_reads(&mut self, entry: u16, slots: &[SlotRead], table: &frame::views::ViewTable, stale: impl Fn(u64) -> bool) {
        use vicrec::event::Entry;
        let graphics = match Entry::from_u16(entry) {
            Some(Entry::Draw | Entry::DrawIndexed | Entry::DispatchMesh | Entry::DispatchMeshX) => true,
            Some(Entry::ExecuteIndirect) => self.pipelines.get(&self.rec.cur_pipeline).is_some_and(|p| p.graphics.is_some()),
            _ => false,
        };
        if !graphics || slots.is_empty() || self.index_slots {
            return;
        }
        self.mattrack.texp.cur.calls += 1;
        for r in slots {
            self.mattrack.texp.cur.reads += 1;
            let addr = r.addr & !crate::live::DEDUPED;
            let Some(mut index) = self.slot_index(addr) else {
                self.mattrack.texp.cur.unindexed += 1;
                continue;
            };
            if crate::direct_desc()
                && let Some(e) = crate::direct_entry(r.words)
            {
                index = crate::VIEWS_AT + e;
            }
            if !self.mattrack.texp.first(index) {
                continue;
            }
            let words = match table.resolve_ref(r.words) {
                ResolvedRef::Borrowed(View::Shader { resource, desc }) => match desc {
                    Some(d) if !texture_dim(d[1]) => Words::NotTexture,
                    None if *resource != 0 && !self.images.contains_key(resource) && !self.lazy.contains_key(resource) => Words::NotTexture,
                    _ => Words::Texture { resource: *resource, placed: false },
                },
                ResolvedRef::Placed { unordered: false, rest, .. } if texture_dim(rest[1]) => Words::Texture { resource: 0, placed: true },
                ResolvedRef::NotAView(_) => Words::NotAView,
                ResolvedRef::Stale => Words::StaleEntry,
                ResolvedRef::BeyondTable | ResolvedRef::BadShape => Words::Beyond,
                _ => Words::NotTexture,
            };
            let i = index as usize;
            let tex = self.slot_img.get(i).copied().unwrap_or(0);
            let frame = self.mattrack.texp.frame();
            let age = self.mattrack.texp.ages.get(&tex).copied().unwrap_or_default();
            let stale_of = if tex != 0 { self.texw.stale_of(tex) } else { None };
            let image = self.shown.0.get(i).is_some_and(|&m| m != 0);
            let resource = match words {
                Words::Texture { resource, .. } => resource,
                _ => 0,
            };
            let mut f = Facts {
                tex,
                tex_alive: tex != 0 && self.images.contains_key(&tex),
                filled: tex != 0 && self.tex_filled(tex),
                partial: stale_of == Some(crate::texwatch::Stale::Partial),
                old: stale_of == Some(crate::texwatch::Stale::Old),
                remade_now: age.at[0] != 0 && age.at[1] != 0 && age.at[0] + 1 >= frame,
                image,
                buffer: tex == 0 && !image && (self.buffer_slots.contains(index) || (u64::from(index) < crate::SLOT_STRIDES_COUNT && self.non_null_slots.contains(index))),
                why: self.slot_why.get(i).copied().unwrap_or(0),
                stale_word: stale(addr),
                ever_image: false,
                let_go: resource != 0 && !self.images.contains_key(&resource) && self.lazy.contains_key(&resource),
            };
            f.ever_image = self.mattrack.texp.ever_image(index, tex != 0 || image);
            let t = &mut self.mattrack.texp;
            let Some((cat, why)) = classify(words, &f) else {
                t.cur.not_texture += 1;
                continue;
            };
            t.cur.cats[cat as usize] += 1;
            if cat == Cat::Ok && tex == 0 {
                t.cur.ok_image += 1;
            }
            // The title's nulls are kept only while there is room after the anomalies.
            let keep = match cat {
                Cat::Ok => false,
                Cat::Null => t.offenders.len() < OFFENDERS / 4,
                _ => t.offenders.len() < OFFENDERS || t.offenders.iter().any(|o| o.cat == Cat::Null),
            };
            if keep {
                if t.offenders.len() >= OFFENDERS
                    && let Some(k) = t.offenders.iter().position(|o| o.cat == Cat::Null)
                {
                    t.offenders.remove(k);
                }
                let age = t.ages.get(&if tex != 0 { tex } else { resource }).copied().unwrap_or_default();
                t.offenders.push(Offender { index, resource, tex, cat, why, age });
            }
        }
    }

    /// At each present (`presents`: Live's count): the frame's classes and events; the lines to log.
    pub(crate) fn texp_present(&mut self, presents: u64) -> Vec<String> {
        if !on() {
            return vec![];
        }
        let now = ev_now();
        let t = &mut self.mattrack.texp;
        let d: [u64; EVS] = std::array::from_fn(|i| now[i] - t.ev_last[i]);
        t.ev_last = now;
        let f = std::mem::take(&mut t.cur);
        let bad: u64 = f.cats[1..].iter().sum();
        let (spiked, dropped, (mb, mo)) = t.det.check(bad, f.cats[0]);
        let mut lines = vec![];
        if spiked || dropped {
            t.spikes += 1;
            let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |x| x.as_secs_f64());
            let offenders: Vec<String> = t
                .offenders
                .iter()
                .map(|o| format!("[slot {} res {:#x} tex {:#x} {}: {}; {}]", o.index, o.resource, o.tex, CAT_NAMES[o.cat as usize], o.why, t.age_text(&o.age)))
                .collect();
            lines.push(format!(
                "texpresence SPIKE present {presents} t={unix:.3} run {:.3}s: {}{}; medians non-ok {mb} ok {mo}; {}; events this present: {}; the present before: {}; first offenders: {}",
                since_start_ms() as f64 / 1e3,
                if spiked { "non-ok spike" } else { "" },
                if dropped { if spiked { " + ok drop" } else { "ok drop" } } else { "" },
                Presence::cats_text(&f),
                ev_text(&d),
                ev_text(&t.ev_prev),
                if offenders.is_empty() { "none".into() } else { offenders.join(" ") }
            ));
        }
        t.offenders.clear();
        t.ev_prev = d;
        if t.win_from == 0 {
            t.win_from = presents;
        }
        for k in 0..CATS {
            t.win.cats[k] += f.cats[k];
        }
        (t.win.ok_image, t.win.calls, t.win.reads, t.win.unindexed, t.win.not_texture) = (t.win.ok_image + f.ok_image, t.win.calls + f.calls, t.win.reads + f.reads, t.win.unindexed + f.unindexed, t.win.not_texture + f.not_texture);
        if bad >= t.win_worst.0 {
            t.win_worst = (bad, presents);
        }
        for i in 0..EVS {
            t.win_ev[i] += d[i];
        }
        if presents % WINDOW == 0 {
            lines.push(format!(
                "texpresence: presents {}-{presents}: {}; worst present {} with {} non-ok; spikes so far {}; events: {}",
                t.win_from,
                Presence::cats_text(&t.win),
                t.win_worst.1,
                t.win_worst.0,
                t.spikes,
                ev_text(&t.win_ev)
            ));
            (t.win, t.win_worst, t.win_from, t.win_ev) = (Frame::default(), (0, 0), 0, [0; EVS]);
        }
        t.present = presents;
        lines
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spike_is_far_above_the_median_and_the_floor() {
        assert!(spike(64, 0), "a floor's worth from nothing");
        assert!(!spike(63, 0), "below the floor");
        assert!(!spike(400, 100), "four times the median is not past it");
        assert!(spike(401, 100));
        assert!(!spike(81, 20), "past four times, but not a floor above the median");
        assert!(ok_drop(63, 256) && !ok_drop(64, 256) && !ok_drop(0, 255), "a quarter of a median of at least 256");
    }

    #[test]
    fn the_detector_waits_for_history_then_compares_with_the_median() {
        let mut d = Detector::default();
        for _ in 0..HISTORY / 4 {
            assert_eq!(d.check(10, 1000), (false, false, (0, 0)));
        }
        // History long enough from here on.
        assert_eq!(d.check(10, 1000), (false, false, (10, 1000)));
        let (s, o, m) = d.check(5000, 100);
        assert!(s && o, "a blackout: non-ok up, ok down");
        assert_eq!(m, (10, 1000));
        // One spike moves no median; the history stays bounded.
        assert_eq!(d.medians(), Some((10, 1000)));
        for _ in 0..3 * HISTORY {
            d.check(10, 1000);
        }
        assert_eq!(d.hist.len(), HISTORY);
    }

    #[test]
    fn reads_are_classed_by_what_the_slot_holds_then_why_it_is_null() {
        use umem::mattrack::Slot;
        let tex = Words::Texture { resource: 0x77, placed: false };
        let copy = Facts { tex: 0x77, tex_alive: true, filled: true, ..Default::default() };
        assert_eq!(classify(tex, &copy).unwrap().0, Cat::Ok);
        assert_eq!(classify(tex, &Facts { filled: false, ..copy }).unwrap().0, Cat::Unfilled);
        assert_eq!(classify(tex, &Facts { partial: true, ..copy }).unwrap().0, Cat::Unfilled);
        assert_eq!(classify(tex, &Facts { remade_now: true, ..copy }).unwrap().0, Cat::Remade);
        assert_eq!(classify(tex, &Facts { tex_alive: false, ..copy }).unwrap().0, Cat::Remade);
        assert_eq!(classify(tex, &Facts { image: true, ..Default::default() }).unwrap().0, Cat::Ok);
        assert_eq!(classify(Words::NotTexture, &copy), None, "a buffer, constant or sampler view");
        // Nulls.
        let null = |why: Slot| Facts { why: why as u8, ..Default::default() };
        assert_eq!(classify(Words::Texture { resource: 0, placed: false }, &null(Slot::NullView)).unwrap().0, Cat::Null);
        assert_eq!(classify(tex, &null(Slot::Dropped)).unwrap().0, Cat::Dropped);
        assert_eq!(classify(tex, &Facts { stale_word: true, ..Default::default() }).unwrap().0, Cat::Dropped);
        assert_eq!(classify(Words::StaleEntry, &null(Slot::NotAView)).unwrap().0, Cat::Stale);
        assert_eq!(classify(Words::Beyond, &Facts::default()).unwrap().0, Cat::Stale);
        assert_eq!(classify(tex, &Facts { let_go: true, ..null(Slot::Retry) }).unwrap().0, Cat::Remade);
        assert_eq!(classify(tex, &null(Slot::Retry)).unwrap(), (Cat::Other, "null, retry owed"));
        assert_eq!(classify(tex, &Facts { why: crate::mattrack::WRITTEN, ..Default::default() }).unwrap().0, Cat::Other);
        // Words that are no view: a texture position only where the slot showed an image before.
        assert_eq!(classify(Words::NotAView, &Facts::default()), None);
        assert_eq!(classify(Words::NotAView, &Facts { ever_image: true, ..Default::default() }).unwrap().0, Cat::Stale);
        // A buffer view shown where the words name a buffer is no texture read.
        assert_eq!(classify(Words::NotAView, &Facts { buffer: true, ..Default::default() }), None);
        assert_eq!(classify(tex, &Facts { buffer: true, ..Default::default() }).unwrap().0, Cat::Other);
    }

    #[test]
    fn every_event_has_a_name() {
        assert_eq!(EV_NAMES.len(), Ev::CacheSaves as usize + 1);
    }
}
