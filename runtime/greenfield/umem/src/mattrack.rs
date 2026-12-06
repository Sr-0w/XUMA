//! `XUMA_MATTRACK` (with `XUMA_TEXPATH=1`; off by default): the material tracker, texpath's
//! extension from a texture's arrival to its use by the geometry that draws with it
//! (docs/xuma/material-tracker.md).
//!
//! texpath follows one texture from the title's request to the first submission that may sample
//! it. The tracker follows the other side: each draw or dispatch the renderer records gets a stable
//! identity (its *site*: geometry, render pass, shaders, occurrence in the frame), and for each site
//! the textures its shaders' tables name (*bound*), frame after frame, with each texture's state at
//! that moment (empty, partial, whole, invalidated by a page change, gone). A classifier reads that
//! history and tells anomalies (a texture appearing late on geometry already drawn, a texture lost
//! and found again, an old generation drawn after a remap, a whole texture absent from the
//! geometry that used it, churn) from legitimate changes (level of detail, mips, material,
//! animation, a render pass, geometry not drawn).
//!
//! Three states, never mixed: **bound** (a slot the draw's tables name shows the texture),
//! **sampled** (a shader read the slot on an executed path: level 3, only with translations made
//! with `XUMA_MATTRACK_SPV=1`, per frame, not per draw) and **contributes** (reaches a visible
//! pixel: not measured; the design says how it could be). Names of materials or textures are not
//! accessible: ids are the renderer's and hashes of what identifies a draw.
//!
//! Layers. vkback computes the per-draw observation (`Draw`: identities from the ledger's page
//! numbers and allocations, the slots the tables name and what they show) and hands one batch per
//! frame (`frame`); texpath's hooks forward each texture's events (`tex_*`); this module keeps
//! the histories, classifies and writes the report beside texpath's. No page fact is kept here:
//! the generation a texture was filled from is asked of the ledger at the fill (as texpath does),
//! and a page change under it comes from the derived registry's invalidation (M4) through
//! texpath's `Put::Invalidated`.
//!
//! Cost when off: one load of a `OnceLock<bool>` per hook (texpath's, then this one's).

use crate::ledger::PAGE;
use crate::texpath::Put;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Mutex;

// ---------------------------------------------------------------------------------------------
// Switches
// ---------------------------------------------------------------------------------------------

/// What a deep run looks at (`XUMA_MATTRACK=deep:key=value,...`); every key given must match.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Target {
    /// A site (`site=`) or a geometry (`geom=`) id, as the report prints them.
    pub site: Option<u64>,
    pub geom: Option<u64>,
    /// A renderer texture id (`tex=`): draws that bind it.
    pub tex: Option<u64>,
    /// A prefix of one of the draw's shader keys (`shader=`).
    pub shader: Option<String>,
    /// A title address range (`addr=lo-hi`): draws whose geometry or bound textures overlap it.
    pub addr: Option<(u64, u64)>,
    /// The n-th draw or dispatch of each frame (`draw=`).
    pub draw: Option<u32>,
    /// Frames (`frames=a-b`, presents counted by the renderer).
    pub frames: Option<(u64, u64)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Every draw, aggregated: histories, anomalies, counters.
    Light,
    /// Light, plus one line per matching draw with everything known of it, and the level-3 watch
    /// on the target texture's slot.
    Deep(Target),
}

fn hex(v: &str) -> Option<u64> {
    let v = v.trim();
    u64::from_str_radix(v.strip_prefix("0x").unwrap_or(v), 16).ok()
}

/// Parses `XUMA_MATTRACK`: `1` or `light`, or `deep:key=value,...`. `Err`: the text, which the
/// caller reports (an unreadable target must not silently become "everything").
pub fn parse_mode(v: &str) -> Result<Option<Mode>, String> {
    let v = v.trim();
    match v {
        "" | "0" => return Ok(None),
        "1" | "light" => return Ok(Some(Mode::Light)),
        _ => {}
    }
    let Some(rest) = v.strip_prefix("deep") else { return Err(format!("XUMA_MATTRACK={v}: expected 1, light or deep:key=value,...")) };
    let rest = rest.strip_prefix(':').unwrap_or(rest);
    let mut t = Target::default();
    for kv in rest.split(',').filter(|s| !s.trim().is_empty()) {
        let (k, val) = kv.split_once('=').ok_or_else(|| format!("XUMA_MATTRACK: '{kv}' is not key=value"))?;
        let bad = || format!("XUMA_MATTRACK: '{kv}' has an unreadable value");
        let range = |s: &str, h: bool| -> Option<(u64, u64)> {
            let (a, b) = s.split_once('-')?;
            if h {
                Some((hex(a)?, hex(b)?))
            } else {
                Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
            }
        };
        match k.trim() {
            "site" => t.site = Some(hex(val).ok_or_else(bad)?),
            "geom" => t.geom = Some(hex(val).ok_or_else(bad)?),
            "tex" => t.tex = Some(hex(val).ok_or_else(bad)?),
            "shader" => t.shader = Some(val.trim().to_ascii_lowercase()),
            "addr" => t.addr = Some(range(val, true).ok_or_else(bad)?),
            "draw" => t.draw = Some(val.trim().parse().map_err(|_| bad())?),
            "frames" => t.frames = Some(range(val, false).ok_or_else(bad)?),
            _ => return Err(format!("XUMA_MATTRACK: unknown key '{k}' (site, geom, tex, shader, addr, draw, frames)")),
        }
    }
    Ok(Some(Mode::Deep(t)))
}

/// The mode, read once; `None` when off. The tracker extends texpath: it needs `XUMA_TEXPATH=1`
/// (said once, loudly, when only `XUMA_MATTRACK` is set).
pub fn mode() -> Option<&'static Mode> {
    static MODE: std::sync::OnceLock<Option<Mode>> = std::sync::OnceLock::new();
    MODE.get_or_init(|| {
        let v = std::env::var("XUMA_MATTRACK").unwrap_or_default();
        match parse_mode(&v) {
            Ok(Some(m)) if crate::texpath::on() => Some(m),
            Ok(Some(_)) => {
                crate::warn("mattrack: XUMA_MATTRACK is set without XUMA_TEXPATH=1: the material tracker extends texpath and stays off");
                None
            }
            Ok(None) => None,
            Err(e) => {
                crate::loud::fail("mattrack: XUMA_MATTRACK cannot be read (tracker off)", || e);
                None
            }
        }
    })
    .as_ref()
}

/// `XUMA_MATTRACK` on (light or deep), read once.
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| mode().is_some())
}

/// Level 3 (`XUMA_MATTRACK_SPV=1`): the translations mark the heap slots their image reads use.
/// A translation switch (part of the translator's fingerprint, so a re-bake); the renderer reads
/// the marks only when it is set.
pub fn spv() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_MATTRACK_SPV").is_ok_and(|v| v == "1"))
}

// ---------------------------------------------------------------------------------------------
// Observations
// ---------------------------------------------------------------------------------------------

/// The kind of recorded operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OpKind {
    Draw,
    DrawIndexed,
    DrawIndirect,
    Mesh,
    MeshIndirect,
    Dispatch,
}

impl OpKind {
    pub fn name(self) -> &'static str {
        match self {
            OpKind::Draw => "draw",
            OpKind::DrawIndexed => "indexed",
            OpKind::DrawIndirect => "indirect",
            OpKind::Mesh => "mesh",
            OpKind::MeshIndirect => "mesh-indirect",
            OpKind::Dispatch => "dispatch",
        }
    }
}

/// What the descriptor slot at a position holds, as the renderer wrote it (vkback `mt_slot`: the
/// slot's own state, and for a null descriptor how its last write ended, `slotwrite::Exit`). A
/// position with no texture id (`Bound::tex == 0`) is not thereby a null slot: until 2026-12-06 the
/// tracker called every such position "null", and a render target, a depth twin, a GPU-written
/// texture or a buffer view at a position that once showed a texture filled from title memory was
/// counted as a null slot over a whole texture (docs/xuma/null-slots.md: vk165, vk166).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Slot {
    /// A null descriptor, and no slot write recorded why (never written since the tracker started).
    #[default]
    Unknown = 0,
    /// A texture filled from title memory (`Bound::tex` names it).
    Texture,
    /// An image the tracker does not follow: a render target, a depth twin, a GPU-written or
    /// committed texture, the target a placed view aliases.
    Image,
    /// A descriptor that is not null and not an image: a buffer, constant or structure view.
    Buffer,
    /// Null: a buffer view the title gave no memory (address 0, the null page, cut to nothing).
    NullBuffer,
    /// Null: the title's view names no resource (its own null descriptor).
    NullView,
    /// Null: the title's bytes at the slot are not a descriptor.
    NotAView,
    /// Null: an image made while earlier batches may run, shown once they ran (`hold_new`).
    Held,
    /// Null for a cause that can pass, written again at a later present (`Exit::Retry`).
    Retry,
    /// Null: the texture was refused for want of room (`refused_slots`).
    Refused,
    /// Null: the image the slot showed went after its write (superseded, let go, replaced, its
    /// pages remapped), and the slot has not been written again.
    Dropped,
    /// Null, and these words can give nothing else (`Exit::Final`: a destroyed resource, a view
    /// the renderer cannot make).
    Final,
    /// Not written: the slot write was refused before it began (`Exit::Uncached`).
    Uncached,
}

impl Slot {
    pub const ALL: [Slot; 13] = [Slot::Unknown, Slot::Texture, Slot::Image, Slot::Buffer, Slot::NullBuffer, Slot::NullView, Slot::NotAView, Slot::Held, Slot::Retry, Slot::Refused, Slot::Dropped, Slot::Final, Slot::Uncached];

    pub fn from_code(c: u8) -> Slot {
        Slot::ALL.get(c as usize).copied().unwrap_or(Slot::Unknown)
    }

    pub fn name(self) -> &'static str {
        match self {
            Slot::Unknown => "null, no write recorded",
            Slot::Texture => "texture",
            Slot::Image => "image not from title memory",
            Slot::Buffer => "buffer view",
            Slot::NullBuffer => "null buffer view (the title's)",
            Slot::NullView => "null view (the title's)",
            Slot::NotAView => "not a descriptor (the title's bytes)",
            Slot::Held => "held (hold_new)",
            Slot::Retry => "retry owed",
            Slot::Refused => "refused (room)",
            Slot::Dropped => "dropped, not written again",
            Slot::Final => "final (no view from these words)",
            Slot::Uncached => "write refused",
        }
    }

    /// Null because of the renderer (or not explained): the only states the classifier counts as a
    /// null slot.
    pub fn renderer_null(self) -> bool {
        matches!(self, Slot::Unknown | Slot::Held | Slot::Retry | Slot::Refused | Slot::Dropped | Slot::Final | Slot::Uncached)
    }
}

/// A texture a draw's tables name at one position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bound {
    /// Where in the draw's tables: (table root slot << 15) | (byte offset / 32). Stable while the
    /// site's shaders are.
    pub pos: u32,
    /// The host heap index the shaders read.
    pub slot: u32,
    /// The renderer's texture id the slot shows (0: none: a null slot at a position that showed an
    /// image before).
    pub tex: u64,
    /// The renderer holds an image for `tex` (false: the slot names a texture already let go).
    pub alive: bool,
    /// The image's description, packed (`pack_desc`; 0 when not alive).
    pub desc: u64,
    /// What the slot holds ([`Slot`]): with `tex == 0`, whether it is null at all, and why.
    pub shows: Slot,
}

/// (width 16 bits, height 16, format 16, mips 8, first level 8): what tells a level-of-detail or
/// mip change from another texture of the same kind.
pub fn pack_desc(width: u64, height: u32, format: u32, mips: u32, base: u32) -> u64 {
    (width & 0xffff) | (u64::from(height) & 0xffff) << 16 | (u64::from(format) & 0xffff) << 32 | (u64::from(mips) & 0xff) << 48 | (u64::from(base) & 0xff) << 56
}

fn desc_format(d: u64) -> u64 {
    d >> 32 & 0xffff
}

/// One draw or dispatch as the renderer recorded it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Draw {
    /// Its identity (vkback `mattrack::site_id`: geometry, pass, shaders, occurrence).
    pub site: u64,
    pub geom: u64,
    pub pass: u64,
    pub shaders: u64,
    pub kind: OpKind,
    /// Its order in the frame.
    pub ordinal: u32,
    /// How many draws of the same geometry, pass and shaders came before it in the frame (part of
    /// `site`: the same mesh drawn several times is told apart by its order).
    pub occurrence: u32,
    /// The textures its tables name, by position.
    pub bound: Vec<Bound>,
    /// The ledger generation sum of its geometry's pages (a change with the same identity: the
    /// geometry's pages were mapped again).
    pub geom_gen: u64,
    /// Title addresses of its geometry (deep targeting by address).
    pub geom_addrs: Vec<(u64, u64)>,
    /// Its shader keys (deep targeting by shader).
    pub shader_keys: Vec<String>,
}

// ---------------------------------------------------------------------------------------------
// Texture state, fed by texpath's hooks
// ---------------------------------------------------------------------------------------------

/// What a texture was when a draw named it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    /// Filled with all of its memory and not invalidated since (or bound in place).
    Whole,
    /// Filled from part of its memory (zeros for the rest).
    Partial,
    /// Made, never filled.
    Empty,
    /// Its title pages changed after its last fill (derived registry): it shows an old generation.
    Stale,
    /// The slot names a texture the renderer let go (a stale descriptor).
    Gone,
    /// A null slot where an image was, null because of the renderer or unexplained
    /// ([`Slot::renderer_null`]).
    Null,
    /// The title's own null: its bytes are no descriptor, or its view names no resource.
    TitleNull,
    /// A descriptor that is not an image view (a buffer view at a position that showed an image).
    Other,
    /// Not a texture filled from title memory (a render target, a GPU-written image): its
    /// contents are not tracked, only which texture is named.
    Untracked,
}

impl Seen {
    fn bad(self) -> bool {
        matches!(self, Seen::Partial | Seen::Empty | Seen::Stale | Seen::Gone | Seen::Null)
    }
    pub fn name(self) -> &'static str {
        match self {
            Seen::Whole => "whole",
            Seen::Partial => "partial",
            Seen::Empty => "empty",
            Seen::Stale => "stale",
            Seen::Gone => "gone",
            Seen::Null => "null",
            Seen::TitleNull => "title-null",
            Seen::Other => "not-an-image",
            Seen::Untracked => "untracked",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TexState {
    pub made: u64,
    pub range: (u64, u64),
    pub in_place: bool,
    pub filled: bool,
    pub whole: bool,
    /// When its pages changed after its last fill (0: not since).
    pub stale_since: u64,
    pub gone: u64,
    pub whole_at: u64,
    pub published_at: u64,
    pub fills: u32,
    pub invalidations: u32,
    /// Made again under the same id.
    pub remakes: u32,
    /// Fills after it was whole with no invalidation since the previous fill (no page change).
    pub refills_unexplained: u32,
    inval_since_fill: bool,
    /// Fills refused, put off by the budget, put off unnamed, by a full ring, retries by timer.
    pub waits: [u32; 5],
    /// No fill can be made for its shape (`Put::Never`), or it left the write watch unfilled
    /// (`Put::Unwatched`): it stays empty until something else changes (texture-latency.md 6).
    pub unfillable: [u32; 2],
    /// The first page's (number, generation) at the last fill, and how often it differed from the
    /// fill before (the texture was filled from other pages).
    pub backing: Option<(u64, u32)>,
    pub backing_changes: u32,
    /// Frames in which a draw bound it, and in which a shader sampled its slot (level 3).
    pub first_bound: u64,
    pub last_bound_frame: u64,
    pub bound_frames: u32,
    pub last_sampled_frame: u64,
    pub sampled_frames: u32,
}

impl TexState {
    fn seen(&self) -> Seen {
        if self.gone != 0 {
            Seen::Gone
        } else if self.stale_since != 0 {
            Seen::Stale
        } else if self.whole {
            Seen::Whole
        } else if self.filled {
            Seen::Partial
        } else {
            Seen::Empty
        }
    }

    /// The renderer's waits on its fills, as a cause text.
    fn cause(&self) -> String {
        let names = ["refused (memory not there)", "refresh budget", "unnamed", "fill ring full", "timer retries"];
        let parts: Vec<String> = self.waits.iter().zip(names).filter(|(n, _)| **n != 0).map(|(n, w)| format!("{n} {w}")).collect();
        if parts.is_empty() {
            "no renderer wait recorded: the bytes came late (see texpath.txt stages 1-3)".to_owned()
        } else {
            format!("renderer waits: {}", parts.join(", "))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Anomalies and legitimate changes
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Anomaly {
    /// A draw drawn before with a texture empty, partial or null at a position, later whole.
    LateTexture,
    /// A texture left a position (null or another) and came back, site and shaders unchanged.
    DisappearReappear,
    /// A texture was drawn while its pages had changed and it was not refilled (old generation).
    OldGeneration,
    /// A slot names a texture the renderer let go.
    StaleDescriptor,
    /// A position shows null or a non-whole texture while the texture it showed before is whole
    /// and alive: complete in memory, absent from rendering.
    CompleteButAbsent,
    /// A position changes often without a pattern (not an animation cycle).
    DescriptorChurn,
    /// A texture made again three times or more.
    Remade,
    /// Refills with no page change (three or more): write notes or timers, not the ledger.
    RefillWithoutChange,
}

impl Anomaly {
    pub fn name(self) -> &'static str {
        match self {
            Anomaly::LateTexture => "late-texture",
            Anomaly::DisappearReappear => "disappear-reappear",
            Anomaly::OldGeneration => "old-generation-used",
            Anomaly::StaleDescriptor => "stale-descriptor",
            Anomaly::CompleteButAbsent => "complete-but-absent",
            Anomaly::DescriptorChurn => "descriptor-churn",
            Anomaly::Remade => "remade",
            Anomaly::RefillWithoutChange => "refill-without-change",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Legit {
    /// The same kind of texture (format) with other dimensions or levels: level of detail.
    Lod,
    /// The same dimensions with other levels available (a mip tail streamed in or out).
    Mip,
    /// Another format at the position: another material or texture kind.
    Material,
    /// The position cycles through the same few textures: animation (suspected).
    Animation,
    /// The site was not drawn for a while (occlusion, culling, another view).
    NotDrawn,
    /// The geometry's pages were mapped again (same identity, new generation).
    GeometryRemapped,
    /// Another texture of the same description, once: a streaming swap or a material change
    /// the tracker cannot tell apart (not counted as an anomaly; listed in the timeline).
    Swap,
}

impl Legit {
    pub fn name(self) -> &'static str {
        match self {
            Legit::Lod => "lod",
            Legit::Mip => "mip",
            Legit::Material => "material",
            Legit::Animation => "animation (suspected)",
            Legit::NotDrawn => "not drawn (occlusion, culling)",
            Legit::GeometryRemapped => "geometry remapped",
            Legit::Swap => "swap (same description; unclassified)",
        }
    }
}

/// One timeline entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub what: Result<Anomaly, Legit>,
    pub frame: u64,
    pub at: u64,
    pub site: u64,
    pub pos: u32,
    pub tex: u64,
    /// The texture before (changes), 0 otherwise.
    pub other: u64,
    /// How long it lasted (us) and over how many frames, where it has a length.
    pub dur: u64,
    pub frames: u64,
    pub cause: String,
}

/// Frames a site may go undrawn before its next draw counts as "not drawn" (legit) rather than a
/// continuation.
const NOT_DRAWN_FRAMES: u64 = 2;
/// A texture that comes back within this many frames of leaving is a disappear-reappear.
const RETURN_FRAMES: u64 = 120;
/// Changes at one position within `CHURN_WINDOW` frames that make churn.
const CHURN_CHANGES: usize = 8;
const CHURN_WINDOW: u64 = 60;
/// Timeline entries kept (the counters count them all).
const EVENTS_MOST: usize = 1 << 16;
/// Sites kept; past it the ones drawn least recently go (counted).
const SITES_MOST: usize = 1 << 18;

#[derive(Clone, Debug, Default)]
struct Pos {
    tex: u64,
    desc: u64,
    seen: Option<Seen>,
    /// Since when (frame, time, state) the position shows something not whole.
    bad: Option<(u64, u64, Seen)>,
    /// What the slot held when `bad` began ([`Slot`]: for a null slot, why).
    why: Slot,
    /// Late textures counted at this position so far.
    lates: u32,
    /// The texture that left the position (frame and time it left), to see it come back.
    left: Option<(u64, u64, u64)>,
    /// Since when a whole texture has been absent (frame, time, the texture).
    absent: Option<(u64, u64, u64)>,
    recent: VecDeque<u64>,
    changes: VecDeque<u64>,
    churn_flagged_at: Option<u64>,
    stale_flagged: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Site {
    pub geom: u64,
    pub pass: u64,
    pub shaders: u64,
    pub kind: Option<OpKind>,
    pub occurrence: u32,
    pub first_frame: u64,
    pub last_frame: u64,
    pub first_at: u64,
    pub draws: u64,
    pub anomalies: u32,
    geom_gen: u64,
    pos: BTreeMap<u32, Pos>,
}

/// The late textures of one (position, texture): the report's own count, so that a few positions
/// repeating on many sites show as what they are (vk165, vk166: one position of one table, read
/// by 414 dispatches, was 96 % of the listed late textures).
#[derive(Clone, Debug, Default)]
pub struct LateAt {
    pub episodes: u64,
    /// Distinct sites (the first `LATE_SITES_MOST`).
    pub sites: std::collections::HashSet<u64>,
    pub dur_us: u64,
    pub longest_us: u64,
    pub first_frame: u64,
    pub last_frame: u64,
    /// Episodes by what the slot held before ([`Slot`]) and by what the texture was (not null:
    /// partial, empty, stale), in `was[Slot::Texture]`.
    pub was: [u64; Slot::ALL.len()],
}

const LATE_SITES_MOST: usize = 4096;

/// The tracker's state (one per process; tests make their own).
#[derive(Default)]
pub struct Tracker {
    pub texs: HashMap<u64, TexState>,
    pub sites: HashMap<u64, Site>,
    pub events: VecDeque<Event>,
    pub anomalies: BTreeMap<Anomaly, u64>,
    pub legit: BTreeMap<Legit, u64>,
    /// Positions drawn without a texture id, by what the slot held (indexed by [`Slot`]).
    pub shows: [u64; Slot::ALL.len()],
    /// Late textures by (position, texture): every episode, whatever the timeline still lists.
    pub late_by: HashMap<(u32, u64), LateAt>,
    /// Late textures that were the first at their (site, position).
    pub late_first: u64,
    /// Events counted and no longer listed (the timeline keeps the last `EVENTS_MOST`).
    pub events_unlisted: u64,
    /// Latencies (us) of late textures, and of disappearances that ended.
    pub late_us: Vec<u64>,
    pub gap_us: Vec<u64>,
    pub frames: u64,
    pub draws: u64,
    pub bound: u64,
    pub sites_dropped: u64,
    /// Level 3: frames with marks, slots marked, marks on slots showing no texture, textures
    /// sampled that no draw of the frame bound (reached by a dynamic index).
    pub sampled_frames: u64,
    pub sampled_slots: u64,
    pub sampled_unnamed: u64,
    pub sampled_unbound: u64,
    /// Deep mode's target (`None`: light), and its lines (bounded).
    pub target: Option<Target>,
    pub deep: VecDeque<String>,
    reported_events: usize,
    last_frame: u64,
    /// Texture ids bound in the current frame (level 3 compares the sampled set with it).
    bound_now: std::collections::HashSet<u64>,
}

impl Tracker {
    fn event(&mut self, e: Event) {
        match e.what {
            Ok(a) => {
                *self.anomalies.entry(a).or_default() += 1;
                if let Some(s) = self.sites.get_mut(&e.site) {
                    s.anomalies += 1;
                }
            }
            Err(l) => *self.legit.entry(l).or_default() += 1,
        }
        if self.events.len() >= EVENTS_MOST {
            self.events.pop_front();
            self.events_unlisted += 1;
            self.reported_events = self.reported_events.saturating_sub(1);
        }
        self.events.push_back(e);
    }

    fn tex(&mut self, id: u64) -> &mut TexState {
        self.texs.entry(id).or_default()
    }

    // --- texture events (texpath's hooks) ---

    pub fn on_made(&mut self, id: u64, now: u64) {
        let t = self.tex(id);
        let again = t.made != 0;
        let (first_bound, bound_frames, sampled_frames, remakes) = (t.first_bound, t.bound_frames, t.sampled_frames, t.remakes);
        *t = TexState { made: now, remakes: remakes + u32::from(again), first_bound, bound_frames, sampled_frames, ..TexState::default() };
    }

    pub fn on_range(&mut self, id: u64, addr: u64, len: u64, in_place: bool) {
        let t = self.tex(id);
        t.range = (addr, len);
        t.in_place = in_place;
    }

    /// A fill was recorded; `backing`: the first page's (number, generation) the ledger showed.
    pub fn on_filled(&mut self, id: u64, partial: bool, backing: Option<(u64, u32)>, now: u64) {
        let t = self.tex(id);
        if t.whole && !t.inval_since_fill {
            t.refills_unexplained += 1;
        }
        t.fills += 1;
        t.filled = true;
        t.whole = !partial;
        t.stale_since = 0;
        t.inval_since_fill = false;
        if !partial && t.whole_at == 0 {
            t.whole_at = now;
        }
        if backing.is_some() && t.backing.is_some() && backing != t.backing {
            t.backing_changes += 1;
        }
        if backing.is_some() {
            t.backing = backing;
        }
    }

    pub fn on_put(&mut self, id: u64, what: Put, now: u64) {
        let t = self.tex(id);
        match what {
            Put::Invalidated => {
                t.invalidations += 1;
                t.inval_since_fill = true;
                // An image bound in place is dropped by its owner at the change (not drawn stale);
                // a copy keeps its old contents until its refill; one never filled stays empty.
                if !t.in_place && t.filled && t.stale_since == 0 {
                    t.stale_since = now;
                }
            }
            Put::Refused => t.waits[0] += 1,
            Put::Budget => t.waits[1] += 1,
            Put::Unnamed => t.waits[2] += 1,
            Put::Ring => t.waits[3] += 1,
            Put::Timer => t.waits[4] += 1,
            Put::Never => t.unfillable[0] += 1,
            Put::Unwatched => t.unfillable[1] += 1,
            // A reported write reached it (C8): its copy is behind until refilled; not an anomaly by itself.
            Put::Written => {
                if !t.in_place && t.filled && t.stale_since == 0 {
                    t.stale_since = now;
                }
            }
        }
    }

    pub fn on_published(&mut self, id: u64, now: u64) {
        let t = self.tex(id);
        if t.published_at == 0 {
            t.published_at = now;
        }
    }

    pub fn on_gone(&mut self, id: u64, now: u64) {
        let t = self.tex(id);
        if t.gone == 0 {
            t.gone = now;
        }
    }

    // --- draws ---

    /// What a draw saw at a position: the texture's state, or `Untracked` for a texture texpath
    /// never followed (not filled from title memory).
    fn seen_of(&self, b: &Bound) -> Seen {
        if b.tex == 0 {
            return match b.shows {
                Slot::Image => Seen::Untracked,
                Slot::Buffer | Slot::NullBuffer => Seen::Other,
                Slot::NullView | Slot::NotAView => Seen::TitleNull,
                _ => Seen::Null,
            };
        }
        if !b.alive {
            return Seen::Gone;
        }
        match self.texs.get(&b.tex) {
            Some(t) if t.made != 0 => t.seen(),
            _ => Seen::Untracked,
        }
    }

    /// One frame's draws, at its present (`now`).
    pub fn frame(&mut self, frame: u64, now: u64, draws: &[Draw]) {
        self.frames += 1;
        self.last_frame = frame;
        self.bound_now.clear();
        for d in draws {
            self.draw(frame, now, d);
            if self.target.is_some() {
                let ranges: Vec<(u64, u64)> = d.bound.iter().filter_map(|b| self.texs.get(&b.tex)).map(|x| x.range).filter(|r| r.1 != 0).collect();
                if self.target.as_ref().is_some_and(|t| deep_match(t, frame, d, &ranges)) {
                    self.deep_line(frame, now, d);
                }
            }
        }
        if self.sites.len() > SITES_MOST {
            // The sites drawn least recently go (their history with them; counted).
            let mut v: Vec<(u64, u64)> = self.sites.iter().map(|(&k, s)| (s.last_frame, k)).collect();
            v.sort_unstable();
            let n = self.sites.len() - SITES_MOST / 2;
            for (_, k) in v.into_iter().take(n) {
                self.sites.remove(&k);
            }
            self.sites_dropped += n as u64;
        }
    }

    fn draw(&mut self, frame: u64, now: u64, d: &Draw) {
        self.draws += 1;
        let site = self.sites.entry(d.site).or_insert_with(|| Site { geom: d.geom, pass: d.pass, shaders: d.shaders, kind: Some(d.kind), occurrence: d.occurrence, first_frame: frame, last_frame: frame, first_at: now, geom_gen: d.geom_gen, ..Site::default() });
        let continued = site.draws > 0;
        let gap = frame.saturating_sub(site.last_frame);
        let regen = continued && site.geom_gen != d.geom_gen;
        site.geom_gen = d.geom_gen;
        site.draws += 1;
        site.last_frame = frame;
        let mut events = Vec::new();
        if continued && gap > NOT_DRAWN_FRAMES {
            events.push((Err(Legit::NotDrawn), 0u32, 0u64, 0u64, gap, String::new()));
        }
        if regen {
            events.push((Err(Legit::GeometryRemapped), 0, 0, 0, 0, String::new()));
        }
        for e in events {
            self.event(Event { what: e.0, frame, at: now, site: d.site, pos: e.1, tex: e.2, other: e.3, dur: 0, frames: e.4, cause: e.5 });
        }
        for b in &d.bound {
            self.bound += 1;
            if b.tex != 0 {
                self.bound_now.insert(b.tex);
                let t = self.tex(b.tex);
                if t.last_bound_frame != frame || t.bound_frames == 0 {
                    t.bound_frames += 1;
                    t.last_bound_frame = frame;
                }
                if t.first_bound == 0 {
                    t.first_bound = now;
                }
            }
            if b.tex == 0 {
                self.shows[b.shows as usize] += 1;
            }
            let seen = self.seen_of(b);
            self.position(frame, now, d.site, b, seen);
        }
    }

    /// The classifier, for one position of one site.
    fn position(&mut self, frame: u64, now: u64, site: u64, b: &Bound, seen: Seen) {
        let whole_alive = |s: &Self, tex: u64| tex != 0 && s.texs.get(&tex).is_some_and(|t| t.gone == 0 && t.made != 0 && t.seen() == Seen::Whole);
        let mut out: Vec<Event> = Vec::new();
        let ev = |what, tex, other, dur, frames, cause: String| Event { what, frame, at: now, site, pos: b.pos, tex, other, dur, frames, cause };
        let new_pos = !self.sites[&site].pos.contains_key(&b.pos);
        let mut p = self.sites.get_mut(&site).unwrap().pos.remove(&b.pos).unwrap_or_default();
        if new_pos {
            p.tex = b.tex;
            p.desc = b.desc;
        }
        if !new_pos && b.tex != p.tex {
            // A change of texture at this position.
            let (old, new) = (p.tex, b.tex);
            p.changes.push_back(frame);
            while p.changes.front().is_some_and(|&f| frame - f > CHURN_WINDOW) {
                p.changes.pop_front();
            }
            let came_back = p.left.filter(|l| l.0 == new && frame - l.1 <= RETURN_FRAMES);
            let cycling = new != 0 && p.recent.iter().filter(|&&t| t == new).count() >= 2;
            // What the position showed in between was not whole (null, empty, partial, stale, gone):
            // a disappearance. Another whole texture in between is a swap or an animation.
            let between_bad = p.seen.is_some_and(Seen::bad);
            if let Some((tex, f, t)) = came_back {
                if cycling {
                    out.push(ev(Err(Legit::Animation), new, old, 0, 0, String::new()));
                } else if !between_bad {
                    out.push(ev(Err(Legit::Swap), new, old, 0, 0, String::new()));
                } else {
                    out.push(ev(Ok(Anomaly::DisappearReappear), tex, old, now.saturating_sub(t), frame - f, format!("left for {} frames ({}), site and shaders unchanged", frame - f, if old == 0 { "null slot".to_owned() } else { format!("replaced by {old:#x}") })));
                    self.gap_us.push(now.saturating_sub(t));
                    // Not also a late texture: the texture was there before.
                    p.bad = None;
                }
                p.left = None;
            } else if old != 0 {
                p.left = Some((old, frame, now));
            }
            if old != 0 && new != 0 && came_back.is_none() {
                let (a, c) = (p.desc, b.desc);
                let what = if cycling {
                    Legit::Animation
                } else if a == 0 || c == 0 {
                    Legit::Swap
                } else if desc_format(a) != desc_format(c) {
                    Legit::Material
                } else if (a & 0xffff_ffff) != (c & 0xffff_ffff) {
                    Legit::Lod
                } else if a != c {
                    Legit::Mip
                } else {
                    Legit::Swap
                };
                out.push(ev(Err(what), new, old, 0, 0, String::new()));
            }
            if p.changes.len() >= CHURN_CHANGES && !cycling && p.churn_flagged_at.is_none_or(|at| frame - at > CHURN_WINDOW) {
                p.churn_flagged_at = Some(frame);
                out.push(ev(Ok(Anomaly::DescriptorChurn), new, old, 0, p.changes.len() as u64, format!("{} changes in {CHURN_WINDOW} frames without a cycle", p.changes.len())));
            }
            if old != 0 {
                p.recent.push_back(old);
                if p.recent.len() > 8 {
                    p.recent.pop_front();
                }
            }
            // A change ends what was pending on the old texture.
            if p.bad.is_some_and(|_| old != 0) {
                p.bad = None;
            }
            p.stale_flagged = false;
            p.tex = new;
            p.desc = b.desc;
        }
        // The state of what the position shows now.
        match seen {
            Seen::Stale if !p.stale_flagged => {
                p.stale_flagged = true;
                let since = self.texs.get(&b.tex).map_or(0, |t| t.stale_since);
                out.push(ev(Ok(Anomaly::OldGeneration), b.tex, 0, now.saturating_sub(since), 0, "drawn after its title pages changed, before its refill (derived registry invalidation, M4)".to_owned()));
            }
            Seen::Gone if p.bad.is_none() => {
                out.push(ev(Ok(Anomaly::StaleDescriptor), b.tex, 0, 0, 0, "the slot names a texture the renderer let go".to_owned()));
            }
            _ => {}
        }
        if seen.bad() {
            if p.bad.is_none() {
                p.bad = Some((frame, now, seen));
                p.why = if b.tex == 0 { b.shows } else { Slot::Texture };
            }
            // A whole texture that used to be here is still whole and alive: complete in memory,
            // absent from rendering.
            if let Some(l) = p.left.filter(|l| p.absent.is_none() && whole_alive(self, l.0)) {
                p.absent = Some((frame, now, l.0));
            }
        } else {
            if let Some((f, t, was)) = p.bad.take() {
                if f < frame && matches!(was, Seen::Empty | Seen::Partial | Seen::Null | Seen::Stale) && b.tex != 0 {
                    let dur = now.saturating_sub(t);
                    // A null slot's cause is the slot's (how its last write ended); the texture's
                    // own waits explain only a texture that was there and not whole.
                    let cause = if was == Seen::Null {
                        format!("the slot was null: {}", p.why.name())
                    } else {
                        self.texs.get(&b.tex).map_or_else(|| "untracked texture".to_owned(), |t| t.cause())
                    };
                    p.lates += 1;
                    let nth = if p.lates > 1 { format!("; episode {} at this position", p.lates) } else { String::new() };
                    out.push(ev(Ok(Anomaly::LateTexture), b.tex, 0, dur, frame - f, format!("drawn {} frames {was} first; {cause}{nth}", frame - f, was = was.name())));
                    self.late_us.push(dur);
                    if p.lates == 1 {
                        self.late_first += 1;
                    }
                    let at = self.late_by.entry((b.pos, b.tex)).or_default();
                    if at.episodes == 0 {
                        at.first_frame = frame;
                    }
                    at.episodes += 1;
                    at.last_frame = frame;
                    at.dur_us += dur;
                    at.longest_us = at.longest_us.max(dur);
                    at.was[p.why as usize] += 1;
                    if at.sites.len() < LATE_SITES_MOST {
                        at.sites.insert(site);
                    }
                }
            }
            p.stale_flagged = false;
        }
        if let Some((f, t, lost)) = p.absent {
            let still = seen.bad() && p.left.is_some_and(|l| l.0 == lost) && whole_alive(self, lost);
            if !still {
                p.absent = None;
                if f < frame {
                    out.push(ev(Ok(Anomaly::CompleteButAbsent), lost, b.tex, now.saturating_sub(t), frame - f, format!("a whole texture stayed out of the position for {} frames while it showed {}", frame - f, if b.tex == 0 { "null".to_owned() } else { format!("{:#x}", b.tex) })));
                }
            }
        }
        p.seen = Some(seen);
        self.sites.get_mut(&site).unwrap().pos.insert(b.pos, p);
        for e in out {
            self.event(e);
        }
    }

    /// Level 3: the textures whose slots shaders marked in `frame` (`unnamed`: marked slots that
    /// show no texture).
    pub fn sampled(&mut self, frame: u64, texs: &[u64], unnamed: u64) {
        self.sampled_frames += 1;
        self.sampled_slots += texs.len() as u64 + unnamed;
        self.sampled_unnamed += unnamed;
        for &id in texs {
            if !self.bound_now.contains(&id) {
                self.sampled_unbound += 1;
            }
            let t = self.tex(id);
            if t.last_sampled_frame != frame || t.sampled_frames == 0 {
                t.sampled_frames += 1;
                t.last_sampled_frame = frame;
            }
        }
    }

    /// Deep mode: one line per matching draw (`deep	...`), kept with the report (the last 65,536).
    fn deep_line(&mut self, frame: u64, now: u64, d: &Draw) {
        let bound: Vec<String> = d
            .bound
            .iter()
            .map(|b| {
                let st = self.seen_of(b);
                let t = self.texs.get(&b.tex);
                format!(
                    "{:#x}@{:#x}:{:#x}:{}:{:#x}:fills={}:inval={}:backing={}",
                    b.pos,
                    b.slot,
                    b.tex,
                    st.name(),
                    b.desc,
                    t.map_or(0, |t| t.fills),
                    t.map_or(0, |t| t.invalidations),
                    t.and_then(|t| t.backing).map_or("-".to_owned(), |(n, g)| format!("{n:#x}/{g}"))
                )
            })
            .collect();
        if self.deep.len() >= EVENTS_MOST {
            self.deep.pop_front();
        }
        self.deep.push_back(format!(
            "deep	{frame}	{}	{}	{}	{:#x}	{:#x}	{:#x}	{:#x}	{}	{:#x}	{}	{}",
            ms(now),
            d.ordinal,
            d.occurrence,
            d.site,
            d.geom,
            d.pass,
            d.shaders,
            d.kind.name(),
            d.geom_gen,
            d.shader_keys.join(","),
            bound.join(" ")
        ));
    }

    /// Deep mode, level 3: the watched slot's marks (hits since the last call, the last shader's
    /// container id).
    pub fn watch_line(&mut self, frame: u64, slot: u32, tex: u64, hits: u32, shader: u32) {
        if self.deep.len() >= EVENTS_MOST {
            self.deep.pop_front();
        }
        self.deep.push_back(format!("sampledwatch	{frame}	{slot:#x}	{tex:#x}	{hits}	{}", shader.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect::<String>()));
    }

    /// Texture-level anomalies over the whole history (at each report).
    fn texture_anomalies(&self) -> Vec<(Anomaly, u64, String)> {
        let mut v = vec![];
        for (&id, t) in &self.texs {
            if t.remakes >= 3 {
                v.push((Anomaly::Remade, id, format!("made {} times (dropped and named again)", t.remakes + 1)));
            }
            if t.refills_unexplained >= 3 {
                v.push((Anomaly::RefillWithoutChange, id, format!("{} refills of a whole texture with no page change (write notes or timers)", t.refills_unexplained)));
            }
        }
        v.sort_by_key(|x| x.1);
        v
    }
}

// ---------------------------------------------------------------------------------------------
// The process's tracker and the hooks
// ---------------------------------------------------------------------------------------------

static TRACKER: Mutex<Option<Tracker>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Tracker) -> R) -> R {
    let mut g = TRACKER.lock().unwrap_or_else(|p| p.into_inner());
    f(g.get_or_insert_with(|| Tracker { target: match mode() { Some(Mode::Deep(t)) => Some(t.clone()), _ => None }, ..Tracker::default() }))
}

pub(crate) fn tex_made(id: u64) {
    if on() {
        let now = crate::texpath::now_us();
        with(|t| t.on_made(id, now));
    }
}

pub(crate) fn tex_range(id: u64, addr: u64, len: u64, in_place: bool) {
    if on() {
        with(|t| t.on_range(id, addr, len, in_place));
    }
}

/// A fill of `id` over `[addr, addr + len)` was recorded: the first page's identity is asked of the
/// ledger (outside this module's lock).
pub(crate) fn tex_filled(id: u64, partial: bool, addr: u64, len: u64) {
    if !on() {
        return;
    }
    let backing = (len != 0).then(|| crate::ledger::lock().shown_at(addr & !(PAGE - 1)).map(|(n, p)| (n, p.gen))).flatten();
    let now = crate::texpath::now_us();
    with(|t| t.on_filled(id, partial, backing, now));
}

pub(crate) fn tex_put(id: u64, what: Put) {
    if on() {
        let now = crate::texpath::now_us();
        with(|t| t.on_put(id, what, now));
    }
}

pub(crate) fn tex_published(id: u64) {
    if on() {
        let now = crate::texpath::now_us();
        with(|t| t.on_published(id, now));
    }
}

pub(crate) fn tex_gone(id: u64) {
    if on() {
        let now = crate::texpath::now_us();
        with(|t| t.on_gone(id, now));
    }
}

/// The renderer's draws of frame `frame` (one call per present).
pub fn frame(frame: u64, draws: &[Draw]) {
    if on() {
        let now = crate::texpath::now_us();
        with(|t| t.frame(frame, now, draws));
    }
}

/// Level 3: the textures sampled in `frame` (see [`Tracker::sampled`]).
pub fn sampled(frame: u64, texs: &[u64], unnamed: u64) {
    if on() {
        with(|t| t.sampled(frame, texs, unnamed));
    }
}

/// Deep mode, level 3: what the watched slot's marks say (see [`Tracker::watch_line`]).
pub fn watch(frame: u64, slot: u32, tex: u64, hits: u32, shader: u32) {
    if on() {
        with(|t| t.watch_line(frame, slot, tex, hits, shader));
    }
}

/// Deep mode: whether `d` (with its bound textures' ranges, `ranges`) is a target.
pub fn deep_match(t: &Target, frame: u64, d: &Draw, ranges: &[(u64, u64)]) -> bool {
    let overlap = |(lo, hi): (u64, u64), (a, l): (u64, u64)| a < hi && a + l.max(1) > lo;
    t.site.is_none_or(|s| s == d.site)
        && t.geom.is_none_or(|g| g == d.geom)
        && t.tex.is_none_or(|x| d.bound.iter().any(|b| b.tex == x))
        && t.shader.as_ref().is_none_or(|p| d.shader_keys.iter().any(|k| k.to_ascii_lowercase().starts_with(p.as_str())))
        && t.addr.is_none_or(|r| d.geom_addrs.iter().chain(ranges).any(|&x| overlap(r, x)))
        && t.draw.is_none_or(|n| n == d.ordinal)
        && t.frames.is_none_or(|(a, b)| frame >= a && frame <= b)
}

// ---------------------------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------------------------

fn ms(us: u64) -> String {
    format!("{:.1}", us as f64 / 1e3)
}

fn spread_text(v: &[u64]) -> String {
    if v.is_empty() {
        return "n 0".to_owned();
    }
    let mut v = v.to_vec();
    v.sort_unstable();
    let at = |q: f64| v[((v.len() - 1) as f64 * q).round() as usize];
    format!("n {} median {} P95 {} max {} ms", v.len(), ms(at(0.5)), ms(at(0.95)), ms(v[v.len() - 1]))
}

/// The report: counters, then machine-readable lines (tab-separated, first field the record kind:
/// `anomaly`, `legit`, `texanomaly`, `site`, `tex`, `deep`), each kind with a header line `#kind`.
pub fn report(t: &Tracker) -> String {
    use std::fmt::Write;
    let mut o = String::new();
    let _ = writeln!(o, "# XUMA_MATTRACK: textures as the geometry uses them (docs/xuma/material-tracker.md). Times in ms since the process started (texpath's clock); ids are the renderer's texture ids and the tracker's hashes.");
    let _ = writeln!(o, "# States: bound = a slot the draw's tables name shows it; sampled = a shader read its slot in that frame (level 3, XUMA_MATTRACK_SPV=1 translations only); contributes = not measured.");
    let _ = writeln!(o, "\n## Counters\nframes {} draws {} sites {} (dropped {}) positions bound {} textures known {}", t.frames, t.draws, t.sites.len(), t.sites_dropped, t.bound, t.texs.len());
    let bound_ever = t.texs.values().filter(|x| x.bound_frames > 0).count();
    let ready_unbound = t.texs.values().filter(|x| x.whole_at != 0 && x.published_at != 0 && x.bound_frames == 0 && x.gone == 0).count();
    let _ = writeln!(o, "textures bound by a draw {bound_ever}; whole, published, alive and never bound {ready_unbound} (not an anomaly: not drawn, or reached by a dynamic index)");
    if spv() {
        let sampled_ever = t.texs.values().filter(|x| x.sampled_frames > 0).count();
        let bound_not_sampled = t.texs.values().filter(|x| x.bound_frames > 0 && x.sampled_frames == 0).count();
        let _ = writeln!(o, "level 3: frames with marks {} slots marked {} (showing no texture {}), textures sampled {sampled_ever}, sampled without a draw of that frame binding them {} (dynamic, bindless index), bound and never sampled {bound_not_sampled}", t.sampled_frames, t.sampled_slots, t.sampled_unnamed, t.sampled_unbound);
    } else {
        let _ = writeln!(o, "level 3: off (translations without XUMA_MATTRACK_SPV=1): sampled is not known, only bound");
    }
    let _ = writeln!(o, "\n## Positions drawn without a texture id, by what the slot held (positions x draws)");
    let _ = writeln!(o, "# Only the states marked [null slot] count as a null slot: the others are the title's own nulls, or views of things the tracker does not follow.");
    for s in Slot::ALL {
        let n = t.shows[s as usize];
        if n != 0 {
            let _ = writeln!(o, "{}{}: {n}", s.name(), if s.renderer_null() { " [null slot]" } else { "" });
        }
    }
    let _ = writeln!(o, "\n## Anomalies by kind");
    for (a, n) in &t.anomalies {
        let _ = writeln!(o, "{}: {n}", a.name());
    }
    let tex_an = t.texture_anomalies();
    for a in [Anomaly::Remade, Anomaly::RefillWithoutChange] {
        let _ = writeln!(o, "{} (textures): {}", a.name(), tex_an.iter().filter(|x| x.0 == a).count());
    }
    let _ = writeln!(o, "late textures, first draw not whole -> whole: {}", spread_text(&t.late_us));
    let _ = writeln!(o, "disappearances that ended: {}", spread_text(&t.gap_us));
    let _ = writeln!(o, "\n## Legitimate changes by kind");
    for (l, n) in &t.legit {
        let _ = writeln!(o, "{}: {n}", l.name());
    }
    // Every late texture, by position and texture (the timeline below keeps only the last events).
    let _ = writeln!(o, "\n## Late textures by position and texture: {} episodes, {} the first at their (site, position), {} (position, texture) pairs", t.late_us.len(), t.late_first, t.late_by.len());
    let _ = writeln!(o, "#late\tpos\ttex\tepisodes\tsites\tmean_ms\tlongest_ms\tfirst_frame\tlast_frame\twas (state before: episodes ...)");
    let mut late: Vec<(&(u32, u64), &LateAt)> = t.late_by.iter().collect();
    late.sort_by(|a, b| b.1.episodes.cmp(&a.1.episodes).then(a.0.cmp(b.0)));
    for ((pos, tex), l) in late.iter().take(200) {
        let was: Vec<String> = Slot::ALL.iter().filter(|s| l.was[**s as usize] != 0).map(|s| format!("{}: {}", if *s == Slot::Texture { "texture not whole" } else { s.name() }, l.was[*s as usize])).collect();
        let _ = writeln!(o, "late\t{pos:#x}\t{tex:#x}\t{}\t{}{}\t{}\t{}\t{}\t{}\t{}", l.episodes, l.sites.len(), if l.sites.len() >= LATE_SITES_MOST { "+" } else { "" }, ms(l.dur_us / l.episodes.max(1)), ms(l.longest_us), l.first_frame, l.last_frame, was.join(", "));
    }
    let _ = writeln!(o, "\n# The timeline lists the last {} events; {} earlier ones are counted above and no longer listed.", t.events.len(), t.events_unlisted);
    let _ = writeln!(o, "#anomaly\tkind\tframe\tt_ms\tsite\tpos\ttex\tother\tdur_ms\tframes\tcause");
    for e in t.events.iter().filter(|e| e.what.is_ok()) {
        let _ = writeln!(o, "anomaly\t{}\t{}\t{}\t{:#x}\t{:#x}\t{:#x}\t{:#x}\t{}\t{}\t{}", e.what.unwrap().name(), e.frame, ms(e.at), e.site, e.pos, e.tex, e.other, ms(e.dur), e.frames, e.cause);
    }
    let _ = writeln!(o, "\n#legit\tkind\tframe\tt_ms\tsite\tpos\ttex\tother\tframes");
    for e in t.events.iter().filter(|e| e.what.is_err() && !matches!(e.what, Err(Legit::NotDrawn))) {
        let _ = writeln!(o, "legit\t{}\t{}\t{}\t{:#x}\t{:#x}\t{:#x}\t{:#x}\t{}", e.what.unwrap_err().name(), e.frame, ms(e.at), e.site, e.pos, e.tex, e.other, e.frames);
    }
    let _ = writeln!(o, "\n#texanomaly\tkind\ttex\tcause");
    for (a, id, c) in &tex_an {
        let _ = writeln!(o, "texanomaly\t{}\t{id:#x}\t{c}", a.name());
    }
    // Sites: the ones with anomalies first, then the most drawn (2,000 at most).
    let mut sites: Vec<(&u64, &Site)> = t.sites.iter().collect();
    sites.sort_by(|a, b| b.1.anomalies.cmp(&a.1.anomalies).then(b.1.draws.cmp(&a.1.draws)).then(a.0.cmp(b.0)));
    let _ = writeln!(o, "\n#site\tsite\tgeom\tpass\tshaders\tkind\tfirst_frame\tlast_frame\tfirst_ms\tdraws\tpositions\tanomalies\tnow (pos:tex:state ...)");
    for (k, s) in sites.iter().take(2000) {
        let now: Vec<String> = s.pos.iter().map(|(p, x)| format!("{p:#x}:{:#x}:{}", x.tex, x.seen.map_or("-", Seen::name))).collect();
        let _ = writeln!(o, "site\t{k:#x}\t{:#x}\t{:#x}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", s.geom, s.pass, s.shaders, s.kind.map_or("-", OpKind::name), s.first_frame, s.last_frame, ms(s.first_at), s.draws, s.pos.len(), s.anomalies, now.join(" "));
    }
    let _ = writeln!(o, "\n#tex\ttex\tstate\taddr\tlen\tin_place\tmade_ms\twhole_ms\tpublished_ms\tfirst_bound_ms\tbound_frames\tsampled_frames\tfills\tinvalidations\tremakes\trefills_unexplained\tbacking\tbacking_changes\twaits(refused,budget,unnamed,ring,timer)");
    let mut ids: Vec<&u64> = t.texs.keys().filter(|id| t.texs[id].bound_frames > 0 || t.texs[id].sampled_frames > 0).collect();
    ids.sort_unstable();
    let m = |us: u64| if us == 0 { "-".to_owned() } else { ms(us) };
    for id in ids {
        let x = &t.texs[id];
        let state = if x.made == 0 { "untracked" } else { x.seen().name() };
        let _ = writeln!(
            o,
            "tex\t{id:#x}\t{state}\t{:#x}\t{:#x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:?}",
            x.range.0,
            x.range.1,
            u8::from(x.in_place),
            m(x.made),
            m(x.whole_at),
            m(x.published_at),
            m(x.first_bound),
            x.bound_frames,
            x.sampled_frames,
            x.fills,
            x.invalidations,
            x.remakes,
            x.refills_unexplained,
            x.backing.map_or("-".to_owned(), |(n, g)| format!("{n:#x}/{g}")),
            x.backing_changes,
            x.waits
        );
    }
    if !t.deep.is_empty() {
        let _ = writeln!(o, "\n#deep\tframe\tt_ms\tordinal\tsite\tgeom\tpass\tshaders\tkind\tgeom_gen\tshader_keys\tbound (pos@slot:tex:state:desc:fills:inval:backing ...)");
        for l in &t.deep {
            let _ = writeln!(o, "{l}");
        }
    }
    o
}

/// The run log's line (every call: new anomalies since the last one by kind), `None` when off or
/// nothing new; the report is written to `XUMA_MATTRACK_FILE` (default `mattrack.txt` beside
/// texpath's report, in the run's folder).
pub fn summary() -> Option<String> {
    if !on() {
        return None;
    }
    let (line, text) = with(|t| {
        let new = t.events.len() - t.reported_events;
        t.reported_events = t.events.len();
        let mut by: BTreeMap<&'static str, u64> = BTreeMap::new();
        for e in t.events.iter().rev().take(new) {
            if let Ok(a) = e.what {
                *by.entry(a.name()).or_default() += 1;
            }
        }
        let total: u64 = t.anomalies.values().sum();
        let parts: Vec<String> = by.iter().map(|(k, v)| format!("{k} +{v}")).collect();
        let line = format!(
            "  material tracker (XUMA_MATTRACK): {} sites, {} draws in {} frames, {} anomalies ({}); late textures {}",
            t.sites.len(),
            t.draws,
            t.frames,
            total,
            if parts.is_empty() { "none new".to_owned() } else { parts.join(", ") },
            spread_text(&t.late_us)
        );
        (line, report(t))
    });
    let path = std::env::var("XUMA_MATTRACK_FILE").unwrap_or_else(|_| "mattrack.txt".to_owned());
    if let Err(e) = std::fs::write(&path, text) {
        crate::warn(&format!("mattrack: the report could not be written to {path}: {e}"));
    }
    Some(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(pos: u32, tex: u64, desc: u64) -> Bound {
        Bound { pos, slot: pos, tex, alive: true, desc, shows: if tex == 0 { Slot::Unknown } else { Slot::Texture } }
    }

    fn draw(site: u64, bound: Vec<Bound>) -> Draw {
        Draw { site, geom: site, pass: 1, shaders: 2, kind: OpKind::DrawIndexed, ordinal: 0, occurrence: 0, bound, geom_gen: 0, geom_addrs: vec![], shader_keys: vec!["abcd1234".into()] }
    }

    /// A description (512 x 512, format 0x40, one level).
    const D: u64 = 0x0001_0040_0200_0200;

    #[test]
    fn modes_parse_and_refuse_unknown_keys() {
        assert_eq!(parse_mode("").unwrap(), None);
        assert_eq!(parse_mode("1").unwrap(), Some(Mode::Light));
        let m = parse_mode("deep:tex=0x1f,frames=10-20,shader=ABc,addr=0x1000-0x2000,draw=3").unwrap().unwrap();
        let Mode::Deep(t) = m else { panic!() };
        assert_eq!((t.tex, t.frames, t.shader.as_deref(), t.addr, t.draw), (Some(0x1f), Some((10, 20)), Some("abc"), Some((0x1000, 0x2000)), Some(3)));
        assert!(parse_mode("deep:colour=1").is_err());
        assert!(parse_mode("deep:tex=zz").is_err());
        assert!(parse_mode("heavy").is_err());
    }

    #[test]
    fn a_texture_whole_after_frames_of_partial_draws_is_late() {
        let mut t = Tracker::default();
        t.on_made(7, 100);
        t.on_filled(7, true, None, 200);
        t.on_put(7, Put::Budget, 250);
        t.frame(1, 1_000, &[draw(1, vec![b(0, 7, D)])]);
        t.frame(2, 34_000, &[draw(1, vec![b(0, 7, D)])]);
        t.on_filled(7, false, None, 50_000);
        t.frame(3, 67_000, &[draw(1, vec![b(0, 7, D)])]);
        assert_eq!(t.anomalies.get(&Anomaly::LateTexture), Some(&1));
        let e = t.events.iter().find(|e| e.what == Ok(Anomaly::LateTexture)).unwrap();
        assert_eq!((e.tex, e.frames, e.dur), (7, 2, 66_000));
        assert!(e.cause.contains("refresh budget"), "{}", e.cause);
        // Whole from its first draw: nothing.
        t.on_made(8, 1);
        t.on_filled(8, false, None, 1);
        t.frame(4, 70_000, &[draw(2, vec![b(0, 8, D)])]);
        t.frame(5, 80_000, &[draw(2, vec![b(0, 8, D)])]);
        assert_eq!(t.anomalies.get(&Anomaly::LateTexture), Some(&1));
    }

    #[test]
    fn lod_mip_material_and_animation_are_legitimate() {
        let mut t = Tracker::default();
        let d = |w: u64, f: u32, mips: u32| pack_desc(w, w as u32, f, mips, 0);
        for id in 1..=9 {
            t.on_made(id, 1);
            t.on_filled(id, false, None, 0);
        }
        t.frame(1, 0, &[draw(1, vec![b(0, 1, d(512, 1, 10))])]);
        t.frame(2, 1, &[draw(1, vec![b(0, 2, d(1024, 1, 11))])]); // lod
        t.frame(3, 2, &[draw(1, vec![b(0, 3, d(1024, 1, 9))])]); // mip
        t.frame(4, 3, &[draw(1, vec![b(0, 4, d(1024, 2, 9))])]); // material
        assert_eq!((t.legit.get(&Legit::Lod), t.legit.get(&Legit::Mip), t.legit.get(&Legit::Material)), (Some(&1), Some(&1), Some(&1)));
        // An animation: 5, 6, 7, 5, 6, 7, ... at one position.
        let mut f = 10;
        for _ in 0..4 {
            for id in [5, 6, 7] {
                t.frame(f, f, &[draw(3, vec![b(0, id, d(256, 1, 1))])]);
                f += 1;
            }
        }
        assert!(t.legit.get(&Legit::Animation).copied().unwrap_or(0) >= 6, "{:?} {:?}", t.legit, t.anomalies);
        assert_eq!(t.anomalies.get(&Anomaly::DescriptorChurn), None, "a cycle is not churn");
        // Not drawn for a while: legit, and no disappearance.
        t.frame(100, 100, &[draw(3, vec![b(0, 5, d(256, 1, 1))])]);
        assert_eq!(t.legit.get(&Legit::NotDrawn), Some(&1));
    }

    fn nb(pos: u32, shows: Slot) -> Bound {
        Bound { pos, slot: pos, tex: 0, alive: false, desc: 0, shows }
    }

    /// vk165/vk166: one position of a table read by many dispatches showed an image the tracker
    /// does not follow (no texture id), and for one frame every few seconds a texture filled from
    /// title memory. Every such frame was a late texture and a complete-but-absent on every site.
    #[test]
    fn a_position_that_shows_another_image_between_two_frames_of_a_texture_is_not_a_null_slot() {
        let mut t = Tracker::default();
        t.on_made(3, 1);
        t.on_filled(3, false, None, 1);
        for cycle in 0..4u64 {
            let f = cycle * 10;
            for site in [1, 2, 3] {
                t.frame(f + 1, f * 1_000, &[draw(site, vec![b(4, 3, D)])]);
            }
            for k in 2..10 {
                for site in [1, 2, 3] {
                    t.frame(f + k, (f + k) * 1_000, &[draw(site, vec![nb(4, Slot::Image)])]);
                }
            }
        }
        assert_eq!(t.anomalies.get(&Anomaly::LateTexture), None);
        assert_eq!(t.anomalies.get(&Anomaly::CompleteButAbsent), None);
        assert_eq!(t.anomalies.get(&Anomaly::DisappearReappear), None);
        assert_eq!(t.shows[Slot::Image as usize], 4 * 8 * 3);
        assert!(t.late_by.is_empty());
        let r = report(&t);
        assert!(r.contains("image not from title memory: 96"), "{r}");
        assert!(!r.contains("[null slot]: "), "{r}");
    }

    #[test]
    fn the_titles_own_null_and_a_buffer_view_are_not_null_slots() {
        for shows in [Slot::NullView, Slot::NotAView, Slot::Buffer, Slot::NullBuffer] {
            let mut t = Tracker::default();
            t.on_made(3, 1);
            t.on_filled(3, false, None, 1);
            t.frame(1, 1_000, &[draw(1, vec![nb(4, shows)])]);
            t.frame(2, 2_000, &[draw(1, vec![nb(4, shows)])]);
            t.frame(3, 3_000, &[draw(1, vec![b(4, 3, D)])]);
            assert_eq!(t.anomalies.get(&Anomaly::LateTexture), None, "{shows:?}");
            assert_eq!(t.shows[shows as usize], 2);
        }
    }

    #[test]
    fn a_slot_the_renderer_left_null_is_late_with_its_cause_and_counted_by_position_and_texture() {
        let mut t = Tracker::default();
        t.on_made(3, 1);
        t.on_filled(3, false, None, 1);
        for (site, why) in [(1, Slot::Held), (2, Slot::Held), (3, Slot::Dropped), (4, Slot::Unknown)] {
            t.frame(1, 1_000, &[draw(site, vec![nb(4, why)])]);
            t.frame(2, 2_000, &[draw(site, vec![nb(4, why)])]);
            t.frame(3, 4_000, &[draw(site, vec![b(4, 3, D)])]);
        }
        assert_eq!(t.anomalies.get(&Anomaly::LateTexture), Some(&4));
        let causes: Vec<&str> = t.events.iter().filter(|e| e.what == Ok(Anomaly::LateTexture)).map(|e| e.cause.as_str()).collect();
        assert!(causes[0].contains("the slot was null: held (hold_new)"), "{}", causes[0]);
        assert!(causes[2].contains("dropped, not written again"), "{}", causes[2]);
        assert!(causes[3].contains("no write recorded"), "{}", causes[3]);
        let at = &t.late_by[&(4, 3)];
        assert_eq!((at.episodes, at.sites.len(), at.dur_us, at.longest_us, at.first_frame, at.last_frame), (4, 4, 12_000, 3_000, 3, 3));
        assert_eq!((at.was[Slot::Held as usize], at.was[Slot::Dropped as usize], at.was[Slot::Unknown as usize]), (2, 1, 1));
        assert_eq!(t.late_first, 4);
        // The same site again. The texture's first return is a disappearance (not also late); a
        // position that goes on cycling is late again each time the slot was null: an episode
        // more, not a first.
        t.frame(4, 5_000, &[draw(1, vec![nb(4, Slot::Retry)])]);
        t.frame(5, 6_000, &[draw(1, vec![b(4, 3, D)])]);
        assert_eq!((t.anomalies.get(&Anomaly::DisappearReappear), t.late_by[&(4, 3)].episodes), (Some(&1), 4));
        t.frame(6, 7_000, &[draw(1, vec![nb(4, Slot::Retry)])]);
        t.frame(7, 8_000, &[draw(1, vec![b(4, 3, D)])]);
        assert_eq!((t.late_by[&(4, 3)].episodes, t.late_first), (5, 4));
        let e = t.events.iter().rev().find(|e| e.what == Ok(Anomaly::LateTexture)).unwrap();
        assert!(e.cause.contains("retry owed") && e.cause.contains("episode 2 at this position"), "{}", e.cause);
        let r = report(&t);
        assert!(r.contains("late\t0x4\t0x3\t5\t4\t"), "{r}");
        assert!(r.contains("held (hold_new) [null slot]: 4"), "{r}");
    }

    /// A texture that was there and not whole keeps the texture's own cause (its fills' waits).
    #[test]
    fn a_partial_texture_made_whole_is_counted_as_a_texture_not_whole() {
        let mut t = Tracker::default();
        t.on_made(7, 100);
        t.on_filled(7, true, None, 200);
        t.frame(1, 1_000, &[draw(1, vec![b(0, 7, D)])]);
        t.on_filled(7, false, None, 1_500);
        t.frame(2, 2_000, &[draw(1, vec![b(0, 7, D)])]);
        assert_eq!(t.late_by[&(0, 7)].was[Slot::Texture as usize], 1);
        assert!(report(&t).contains("texture not whole: 1"));
    }

    #[test]
    fn slot_codes_round_trip() {
        for (i, s) in Slot::ALL.iter().enumerate() {
            assert_eq!(*s as usize, i);
            assert_eq!(Slot::from_code(i as u8), *s);
        }
        assert_eq!(Slot::from_code(200), Slot::Unknown);
    }

    #[test]
    fn a_texture_lost_then_back_is_a_disappearance_and_its_absence_while_whole_is_counted() {
        let mut t = Tracker::default();
        t.on_made(3, 1);
        t.on_filled(3, false, None, 0);
        t.frame(1, 1_000, &[draw(1, vec![b(4, 3, D)])]);
        t.frame(2, 2_000, &[draw(1, vec![b(4, 0, 0)])]);
        t.frame(3, 3_000, &[draw(1, vec![b(4, 0, 0)])]);
        t.frame(4, 4_000, &[draw(1, vec![b(4, 3, D)])]);
        assert_eq!(t.anomalies.get(&Anomaly::DisappearReappear), Some(&1));
        assert_eq!(t.anomalies.get(&Anomaly::CompleteButAbsent), Some(&1), "texture 3 was whole all along");
        let e = t.events.iter().find(|e| e.what == Ok(Anomaly::DisappearReappear)).unwrap();
        assert_eq!((e.tex, e.frames, e.dur), (3, 2, 2_000));
    }

    #[test]
    fn stale_and_gone_textures_are_named() {
        let mut t = Tracker::default();
        t.on_made(9, 1);
        t.on_filled(9, false, Some((0x10_0000, 1)), 0);
        t.on_put(9, Put::Invalidated, 10);
        t.frame(1, 20, &[draw(1, vec![b(0, 9, D)])]);
        t.frame(2, 30, &[draw(1, vec![b(0, 9, D)])]);
        assert_eq!(t.anomalies.get(&Anomaly::OldGeneration), Some(&1), "once per episode");
        t.on_filled(9, false, Some((0x10_0010, 2)), 40);
        assert_eq!(t.texs[&9].backing_changes, 1);
        t.frame(3, 50, &[draw(1, vec![b(0, 9, D)])]);
        assert_eq!(t.anomalies.get(&Anomaly::LateTexture), Some(&1), "stale then whole again on a drawn site");
        t.frame(4, 60, &[draw(2, vec![Bound { pos: 0, slot: 0, tex: 11, alive: false, desc: 0, shows: Slot::Texture }])]);
        assert_eq!(t.anomalies.get(&Anomaly::StaleDescriptor), Some(&1));
    }

    #[test]
    fn churn_and_texture_anomalies() {
        let mut t = Tracker::default();
        for f in 0..20u64 {
            t.frame(f, f, &[draw(1, vec![b(0, 100 + f, D)])]);
        }
        assert_eq!(t.anomalies.get(&Anomaly::DescriptorChurn), Some(&1));
        for _ in 0..4 {
            t.on_made(50, 1);
        }
        t.on_filled(50, false, None, 1);
        for _ in 0..3 {
            t.on_filled(50, false, None, 2);
        }
        let a = t.texture_anomalies();
        assert!(a.iter().any(|x| x.0 == Anomaly::Remade && x.1 == 50) && a.iter().any(|x| x.0 == Anomaly::RefillWithoutChange && x.1 == 50), "{a:?}");
        let text = report(&t);
        assert!(text.contains("anomaly\tdescriptor-churn") && text.contains("texanomaly\tremade\t0x32"), "{text}");
    }

    #[test]
    fn deep_targets_match_every_key_given() {
        let mut d = draw(5, vec![b(0, 0x77, D)]);
        d.geom_addrs = vec![(0x1000, 0x100)];
        d.ordinal = 4;
        let t = Target { tex: Some(0x77), shader: Some("abcd".into()), addr: Some((0x1080, 0x2000)), draw: Some(4), frames: Some((1, 9)), ..Target::default() };
        assert!(deep_match(&t, 3, &d, &[]));
        assert!(!deep_match(&t, 10, &d, &[]), "frame range");
        assert!(!deep_match(&Target { tex: Some(0x78), ..Target::default() }, 3, &d, &[]));
        assert!(deep_match(&Target { addr: Some((0x9000, 0xa000)), ..Target::default() }, 3, &d, &[(0x9800, 0x10)]), "a bound texture's range");
    }
}
