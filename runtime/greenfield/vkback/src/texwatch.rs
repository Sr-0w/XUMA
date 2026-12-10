//! Live: which textures filled from title memory must be filled again, and when (no per-frame
//! polling, no hashing).
//!
//! Who tells: the derived registry (`umem::derived`, contract C8; docs/xuma/one-write-path.md).
//! Every writer of title memory reports there: the title's side at the write (DirectStorage,
//! kernel reads), the page guards through the event stream (`vicrec::event::WRITTEN`: a store
//! somewhere in a 64 KiB block), the renderer's own GPU writes into title memory. The registry
//! resolves a write to the copies made from its bytes through every address that shows their
//! pages; `derived_reach` hands each one to this watch. This file keeps no address or backing
//! index of its own any more (audit P1-4: `by_title`/`by_dev`, a second mapping authority resolved
//! when the note was handled, are gone); what it keeps is the refills' queue (dirty, forced,
//! deferred, retries), the guards it asks the PE side for ([`GUARD_REQUESTS`], fetched through
//! `OP_LIVE_GUARDS`), and, per copy, **which side holds the texture's newest bytes**
//! ([`TexWatch::gpu_ahead`]).
//!
//! A refill that is refused or fails (part of the texture's memory is not umem's at that moment:
//! the title holds a prefix of the chain; a staging buffer could not be made) keeps the texture on
//! the list: it is tried again by [`crate::backoff`]'s rule ([`TexWatch::refused`]), and at most
//! once a present however often its memory is reported written (audit A1).
use crate::fx::HashMap;
use ash::vk;
use std::collections::BTreeSet;
use std::sync::Mutex;

/// Matching unit: the console's page, the guards' block.
pub const PAGE: u64 = 64 << 10;
/// Set in a request's length: stop guarding the range (the texture went).
pub const UNGUARD: u64 = 1 << 63;
// (Until 2026-12-07 a second flag, `SYNC`, asked the PE side to synchronise stores into the
// range, and the PE side kept that by the virtual block of this address. C8 step 3: it is a mark
// of the physical pages, set in the ledger where the write is recorded, `TexWatch::sync_on_store`.)

/// Ranges (title address, length | [`UNGUARD`]) the PE side is to guard, taken by `OP_LIVE_GUARDS`.
pub static GUARD_REQUESTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

/// The PE side's entry that takes guard requests **now**, on the calling thread (pairs of title
/// address and length with the flag bits, their count): set once when the two sides share a
/// process (`OP_LIVE_ARM`). With it a copy's guard is up before its fill is recorded, so no store
/// can fall between the fill's execution and the guard (audit P1-5a, docs/xuma/step4.md). Without
/// it (the PE side in another address space) the requests wait in [`GUARD_REQUESTS`] for the PE
/// side's next batch, and that window stays.
static ARM_NOW: std::sync::OnceLock<extern "C" fn(*const u64, usize)> = std::sync::OnceLock::new();

/// See [`ARM_NOW`].
pub fn set_arm_now(arm: extern "C" fn(*const u64, usize)) {
    let _ = ARM_NOW.set(arm);
}

/// Takes up to `max` requests.
pub fn take_requests(max: usize) -> Vec<(u64, u64)> {
    let mut r = umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner());
    let n = r.len().min(max);
    r.drain(..n).collect()
}

/// One copy's stores the guards reported while the GPU copy was ahead of title memory
/// ([`TexWatch::store_conflicts`]): not applied, said aloud.
#[derive(Default, Clone, Copy)]
pub struct StoreConflict {
    pub address: u64,
    pub reports: u64,
    /// Of those, the reports whose range lay wholly inside the texture's own bytes.
    pub own: u64,
}

#[derive(Default)]
pub struct TexWatch {
    /// The authority of each watched copy (docs/xuma/one-write-path.md section 4). A copy and its
    /// title memory are two holders of one texture; on the console they are the same bytes. A copy
    /// is **in here while the GPU wrote it (or may have) since it was last made equal to its title
    /// memory** by a fill (title memory into the copy) or a write-back (the copy into title
    /// memory): the copy then holds the newest bytes and title memory does not. Out of here,
    /// title memory is at least as new for every byte, so any reported write of it, exact or by
    /// guard block, is brought into the copy by a fill without undoing anything.
    pub gpu_ahead: std::collections::HashSet<u64>,
    /// `gpu_ahead` as a signature, kept with every change of it (`ahead_set`, `ahead_clear`): one
    /// of the budget reserve's inputs (residency.rs `ReserveStamp`).
    pub(crate) ahead_sig: crate::residency::SetSig,
    /// The stream position (event) at which each copy of `gpu_ahead` became ahead: a store reported
    /// at an earlier position came before the GPU write on the console's order (C8 class, pass C).
    pub ahead_since: std::collections::HashMap<u64, u64>,
    /// The renderer's stream position now (set at each event).
    pub stream: u64,
    /// Copies the lists recorded since the last submission wrote: a fill recorded now goes ahead
    /// of those lists on the queue, so it does not make the copy equal to title memory.
    pub gpu_wrote_batch: std::collections::HashSet<u64>,
    /// Watched copies with unordered access whose slots carry no read hook (not written back:
    /// `texback::wanted`), and of those the ones an unordered slot has shown since they were
    /// watched: the renderer does not know which list stores through such a slot (direct
    /// descriptors), so every submission may have written them ([`TexWatch::submitted`]).
    pub unordered_unhooked: std::collections::HashSet<u64>,
    pub unordered_named: std::collections::HashSet<u64>,
    /// Copies with a GPU-written description (render target, depth, unordered access): a fill owed
    /// to one goes ahead of the next lists, which may write it.
    pub gpu_kind: std::collections::HashSet<u64>,
    /// Copies whose title memory a thread of the title is storing into after a synchronisation
    /// (`sync_cpu_access`, docs/xuma/cpu-access-sync.md), until the guards report the store: the
    /// block is open, so stores land unseen. Meanwhile title memory stays the authority: such a
    /// copy is filled from it ahead of each Execute and written back behind each submission that
    /// wrote it.
    pub cpu_open: std::collections::HashSet<u64>,
    /// Copies whose title memory a writer that reports its own bytes (a kernel read,
    /// DirectStorage, a write of the runtime's) is writing after a synchronisation, with the
    /// number of such writes under way (C8 step 5): from the synchronisation to the writer's
    /// publication ([`TexWatch::cpu_write_ends`]). Title memory stays their authority meanwhile,
    /// as for `cpu_open`: written back behind each submission that wrote them. (The fill the
    /// write owes them comes with its report, exact, at its position: no fill before each Execute.)
    pub cpu_writes: HashMap<u64, u32>,
    /// The copies each such write opened, by its token.
    cpu_write_tokens: HashMap<u64, Vec<u64>>,
    /// GPU-written copies whose pages carry the ledger's synchronisation mark, with the owner
    /// token each marked them under (`umem::pagesync`, C8 step 3): a CPU write into one of those
    /// pages, through any address, waits for the renderer first.
    sync_asked: HashMap<u64, u64>,
    /// Copies ahead of title memory filled again from it for an exact title write (counter: the
    /// title writing what the GPU uses, e.g. a streamed initial state), and fills of a copy ahead
    /// of title memory left out because nothing owed them (a retry by time: the GPU copy is the
    /// authority).
    pub exact_refills: u64,
    pub authority_kept: u64,
    /// Stores the guards reported over a copy that was ahead of title memory: the store's bytes
    /// are not known (a 64 KiB block), so it cannot be merged with the GPU's writes; each is a
    /// rule-32 error (`derived_reach`). Reports in all, and per texture.
    pub store_conflicts: (u64, HashMap<u64, StoreConflict>),
    /// Stores the guards reported that reached a copy with a GPU-written description while title
    /// memory was its authority: applied by a fill ahead of the next lists (counter; until
    /// 2026-12-06 these were dropped, audit P0-3).
    pub stores_applied: u64,
    of: HashMap<u64, (u64, u64)>,
    /// Textures to fill again, in id order.
    pub dirty: BTreeSet<u64>,
    /// Textures whose last refill was refused or failed, and when each is tried again.
    retry: crate::backoff::Backoff,
    /// Refills refused or failed, of those the ones put off although written again (at most one
    /// try a present), and textures filled after such refusals (counters).
    pub put_off: (u64, u64, u64),
    /// Guard requests not yet published ([`TexWatch::publish`]).
    pub outbox: Vec<(u64, u64)>,
    /// `XUMA_TEXSTREAM` (texstream.rs): the requests leave in one call per submission, and a copy
    /// watched again over the same memory asks only for its guard again (no release first).
    pub batched: bool,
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

impl Drop for TexWatch {
    /// The marks its copies set on the ledger's pages go with it.
    fn drop(&mut self) {
        for (_, owner) in self.sync_asked.drain() {
            umem::pagesync::written_end(owner);
        }
    }
}

impl TexWatch {
    /// Watches texture `id`: title memory `title` (address, length). Its guards are asked for.
    /// A copy watched already over the same memory keeps its authority (this is a new first fill
    /// of the same texture, not another texture).
    pub fn add(&mut self, id: u64, title: (u64, u64)) {
        let same = self.of.get(&id) == Some(&title);
        let (ahead, batch) = (same && self.gpu_ahead.contains(&id), same && self.gpu_wrote_batch.contains(&id));
        self.remove(id);
        if same && self.batched {
            // The same memory watched again: the release `remove` just asked for goes (vk309: every
            // texture whose first fill was put off was watched twice), but the guard is asked
            // again. Guarding again also covers again the other views of its pages, which a
            // fault or a mapping change may have opened since. Without it, a store through such a
            // view was found only later, by a fingerprint, out of its order (vk335 under STRICT,
            // C8 "noted by: other view+unwatched"). It rides the same batched call.
            self.outbox.pop();
        }
        // (A request for the same guard still waiting in the batch is that guard: not twice.)
        if !(self.batched && self.outbox.contains(&title)) {
            self.outbox.push(title);
        }
        self.of.insert(id, title);
        if ahead {
            self.ahead_set(id);
        }
        if batch {
            self.gpu_wrote_batch.insert(id);
        }
    }

    pub fn watched(&self, id: u64) -> bool {
        self.of.contains_key(&id)
    }

    /// The title memory of watched copy `id`.
    pub fn title_of(&self, id: u64) -> Option<(u64, u64)> {
        self.of.get(&id).copied()
    }

    pub fn len(&self) -> usize {
        self.of.len()
    }

    pub fn is_empty(&self) -> bool {
        self.of.is_empty()
    }

    /// Copy `id` is ahead of its title memory from now on; whether it was not before.
    fn ahead_set(&mut self, id: u64) -> bool {
        let new = self.gpu_ahead.insert(id);
        if new {
            self.ahead_sig.add(id);
        }
        new
    }

    /// Copy `id` is no longer ahead of its title memory.
    fn ahead_clear(&mut self, id: u64) {
        if self.gpu_ahead.remove(&id) {
            self.ahead_sig.del(id);
        }
    }

    /// No longer watched: the texture is destroyed, let go or superseded. (Never because the GPU
    /// wrote it: audit P1-2. A copy the GPU wrote stays here, ahead of its title memory.)
    pub fn remove(&mut self, id: u64) {
        let Some(title) = self.of.remove(&id) else { return };
        self.dirty.remove(&id);
        self.ahead_clear(id);
        self.ahead_since.remove(&id);
        self.gpu_wrote_batch.remove(&id);
        self.unordered_unhooked.remove(&id);
        self.unordered_named.remove(&id);
        self.gpu_kind.remove(&id);
        self.cpu_open.remove(&id);
        self.cpu_writes.remove(&id);
        if let Some(owner) = self.sync_asked.remove(&id) {
            umem::pagesync::written_end(owner);
        }
        self.store_conflicts.1.remove(&id);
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
        self.outbox.push((title.0, title.1 | UNGUARD));
    }

    /// The GPU writes copy `id`, or may: from now on a CPU write into the pages it is made from
    /// is synchronised first. The mark is the pages' (C8 step 3): set in the ledger, now, for the
    /// pages the copy's address showed at the renderer's position, so that it holds through every
    /// address that shows them and the moment the write is recorded (no request to wait for).
    pub fn sync_on_store(&mut self, id: u64) {
        if let Some(&title) = self.of.get(&id) {
            if !self.sync_asked.contains_key(&id) {
                let owner = umem::pagesync::new_owner();
                umem::derived::sync_written(owner, &[title]);
                self.sync_asked.insert(id, owner);
            }
        }
    }

    /// The copy `id` was registered (again) over what its address shows at the renderer's
    /// position (its first registration once its pages are there, or after its pages changed):
    /// if the GPU writes it, the mark moves to the pages it is made from now. (A copy is watched,
    /// and may be asked to synchronise, before the title maps its memory: marked then, it marked
    /// nothing.)
    pub fn sync_pages_again(&mut self, id: u64) {
        if let (Some(&owner), Some(&title)) = (self.sync_asked.get(&id), self.of.get(&id)) {
            umem::pagesync::written_end(owner);
            umem::derived::sync_written(owner, &[title]);
        }
    }

    /// Whether title memory is kept the authority of a copy for a CPU write under way.
    pub fn cpu_open_any(&self) -> bool {
        !self.cpu_open.is_empty() || !self.cpu_writes.is_empty()
    }

    /// A writer that reports its own bytes was synchronised (token `token`) and is about to write
    /// the memory of copies `ids`.
    pub fn cpu_write_begins(&mut self, token: u64, ids: &[u64]) {
        for &id in ids {
            *self.cpu_writes.entry(id).or_default() += 1;
        }
        self.cpu_write_tokens.insert(token, ids.to_vec());
    }

    /// The writer of `token` published its bytes. False: no such write began.
    pub fn cpu_write_ends(&mut self, token: u64) -> bool {
        let Some(ids) = self.cpu_write_tokens.remove(&token) else { return false };
        for id in ids {
            // (A copy removed meanwhile left the map already.)
            if let Some(n) = self.cpu_writes.get_mut(&id) {
                *n -= 1;
                if *n == 0 {
                    self.cpu_writes.remove(&id);
                }
            }
        }
        true
    }

    /// The GPU writes copy `id` in the list being recorded (a render target or depth target bound,
    /// a clear, a copy or resolve into it, an op that reads a hooked unordered slot): from now on
    /// the copy is ahead of its title memory.
    pub fn gpu_writes(&mut self, id: u64) {
        if self.of.contains_key(&id) {
            if self.ahead_set(id) {
                self.ahead_since.insert(id, self.stream);
            }
            self.gpu_wrote_batch.insert(id);
            self.sync_on_store(id);
        }
    }

    /// A fill of copy `id` from title memory was recorded (into the setup commands, which run
    /// ahead of the lists recorded since the last submission): the copy is what title memory
    /// holds, unless one of those lists wrote it after.
    pub fn synced_by_fill(&mut self, id: u64) {
        if !self.gpu_wrote_batch.contains(&id) {
            self.ahead_clear(id);
            self.ahead_since.remove(&id);
        }
    }

    /// The write-back of copy `id` into its title memory was recorded at the end of the list being
    /// recorded: title memory is what the copy holds from that point of the queue on.
    pub fn synced_by_write_back(&mut self, id: u64) {
        self.ahead_clear(id);
        self.ahead_since.remove(&id);
        self.gpu_wrote_batch.remove(&id);
    }

    /// An unordered slot shows copy `id` from now on (a slot write).
    pub fn unordered_slot_shows(&mut self, id: u64) {
        if self.unordered_unhooked.contains(&id) {
            self.unordered_named.insert(id);
        }
    }

    /// A submission was made. The lists of the next one are recorded after any fill recorded from
    /// now on; and every copy an unhooked unordered slot shows may have been written by it.
    pub fn submitted(&mut self) {
        self.gpu_wrote_batch.clear();
        if !self.unordered_named.is_empty() {
            for &id in &self.unordered_named {
                if self.gpu_ahead.insert(id) {
                    self.ahead_sig.add(id);
                    self.ahead_since.insert(id, self.stream);
                }
            }
        }
    }

    /// The registry told copy `id` that its bytes were written (or its pages changed): it is due a
    /// fill, and no longer dirty by its retry's time alone.
    pub fn told_written(&mut self, id: u64) {
        if self.of.contains_key(&id) {
            self.dirty.insert(id);
            self.timer.remove(&id);
        }
    }

    /// Counts a store the guards reported over copy `id` while it was ahead of its title memory.
    /// Its reports so far.
    pub fn store_conflict(&mut self, id: u64, own: bool) -> u64 {
        self.store_conflicts.0 += 1;
        let address = self.of.get(&id).map_or(0, |t| t.0);
        let c = self.store_conflicts.1.entry(id).or_default();
        c.address = address;
        c.reports += 1;
        c.own += u64::from(own);
        c.reports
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
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::FillsPartial, 1);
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

    /// What `id` shows other than its memory's contents now (None: filled with them, or not watched).
    pub fn stale_of(&self, id: u64) -> Option<Stale> {
        self.stale.get(&id).map(|s| s.1)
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

    /// Textures waiting for another try.
    pub fn refused_now(&self) -> usize {
        self.retry.len()
    }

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

    /// Whether guard requests wait for [`TexWatch::publish`].
    pub fn has_requests(&self) -> bool {
        !self.outbox.is_empty()
    }

    /// Hands the guard requests to the PE side.
    pub fn publish(&mut self) {
        if self.outbox.is_empty() {
            return;
        }
        // A/B (page states study): no guard at all.
        if guards_mode() != GuardsMode::On {
            self.outbox.clear();
            return;
        }
        let Some(arm) = ARM_NOW.get() else {
            umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner()).append(&mut self.outbox);
            return;
        };
        // In order behind anything queued before the entry was set.
        let mut all = std::mem::take(&mut *umem::lockwait::lock(&GUARD_REQUESTS).unwrap_or_else(|e| e.into_inner()));
        all.append(&mut self.outbox);
        let flat: Vec<u64> = all.iter().flat_map(|&(a, n)| [a, n]).collect();
        arm(flat.as_ptr(), all.len());
    }
}

/// `XUMA_GUARDS` (A/B, page states study, lead 2026-12-10): `off` asks for no guard at all, so no
/// fault, no protection change and no fill from a guard (the raw ceiling; copies may be stale);
/// `refresh` asks for none either and fills every copy a slot shows before each refresh's lists
/// (`refresh.rs`): the gain without exceptions, at the cost of the fills. Unset or anything else:
/// the guards (the reference).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GuardsMode {
    On,
    Off,
    Refresh,
}

pub fn guards_mode() -> GuardsMode {
    static M: std::sync::OnceLock<GuardsMode> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("XUMA_GUARDS").as_deref().map(str::trim) {
        Ok("off") => GuardsMode::Off,
        Ok("refresh") => GuardsMode::Refresh,
        _ => GuardsMode::On,
    })
}

/// Parses a `WRITTEN` event's payload: (address u64, length u64) pairs, each a range in which the
/// page guards saw a store (64 KiB blocks, merged). Exact writers do not travel here: they report
/// to `umem::derived` where they write (docs/xuma/one-write-path.md section 2).
pub fn parse_written(p: &[u8]) -> Vec<(u64, u64)> {
    p.chunks_exact(16).map(|c| (u64::from_le_bytes(c[..8].try_into().unwrap()), u64::from_le_bytes(c[8..].try_into().unwrap()))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// docs/xuma/one-write-path.md section 4: which side holds the newest bytes of a copy.
    #[test]
    fn a_copy_is_ahead_of_title_memory_from_a_gpu_write_to_the_next_sync() {
        let mut w = TexWatch::default();
        w.add(7, (0x10_0000, 0x2_0000));
        assert!(!w.gpu_ahead.contains(&7), "filled from title memory: title memory is the authority");
        w.gpu_writes(7);
        assert!(w.gpu_ahead.contains(&7));
        // A fill recorded while the list that wrote it is not submitted runs ahead of that list.
        w.synced_by_fill(7);
        assert!(w.gpu_ahead.contains(&7), "the list's write comes after the fill on the queue");
        w.submitted();
        w.synced_by_fill(7);
        assert!(!w.gpu_ahead.contains(&7));
        // A write-back at the end of the list that wrote it: equal again from there on.
        w.gpu_writes(7);
        w.synced_by_write_back(7);
        assert!(!w.gpu_ahead.contains(&7));
        // An unordered copy without a read hook: once an unordered slot shows it, any submission
        // may have written it.
        w.unordered_unhooked.insert(7);
        w.submitted();
        assert!(!w.gpu_ahead.contains(&7), "no unordered slot shows it yet");
        w.unordered_slot_shows(7);
        w.submitted();
        assert!(w.gpu_ahead.contains(&7));
        // A copy that is not watched has no title memory to be ahead of.
        w.gpu_writes(9);
        assert!(!w.gpu_ahead.contains(&9));
        // The GPU writing a copy never ends its watch (audit P1-2).
        assert!(w.watched(7));
        w.remove(7);
        assert!(w.gpu_ahead.is_empty() && w.unordered_unhooked.is_empty());
        // The guards' requests only: the synchronisation mark is the pages', in the ledger.
        assert_eq!(w.outbox, vec![(0x10_0000, 0x2_0000), (0x10_0000, 0x2_0000 | UNGUARD)]);
    }

    /// C8 step 5: a copy stays open for a writer that reports its own bytes from that writer's
    /// synchronisation to its publication, per write (two writers of one copy, a copy removed
    /// meanwhile); a publication without a synchronisation is told.
    #[test]
    fn a_copy_is_open_for_an_exact_write_until_that_write_is_published() {
        let mut w = TexWatch::default();
        w.add(7, (0x10_0000, 0x2_0000));
        w.add(8, (0x20_0000, 0x2_0000));
        assert!(!w.cpu_open_any());
        w.cpu_write_begins(1, &[7, 8]);
        w.cpu_write_begins(2, &[7]);
        assert!(w.cpu_open_any() && w.cpu_writes[&7] == 2 && w.cpu_writes[&8] == 1);
        assert!(w.cpu_write_ends(1));
        assert!(w.cpu_writes.get(&7) == Some(&1) && !w.cpu_writes.contains_key(&8));
        w.remove(7);
        assert!(!w.cpu_open_any(), "a copy that went is open for nobody");
        assert!(w.cpu_write_ends(2), "its write still ends");
        assert!(!w.cpu_write_ends(2) && !w.cpu_write_ends(9), "a publication with no write under way");
        // A write that synchronised no copy (nothing was made from its pages) still has a token.
        w.cpu_write_begins(3, &[]);
        assert!(!w.cpu_open_any() && w.cpu_write_ends(3));
    }

    /// Audit P1-5a: with the PE side's entry set (one process), the guard requests of a publish go
    /// to it at once, in order, on the publishing thread: the guard is up before the caller records
    /// the copy's fill. Nothing waits in the queue for the PE side's next batch.
    #[test]
    fn guard_requests_are_taken_at_once_when_the_pe_side_shares_the_process() {
        static TAKEN: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
        extern "C" fn arm(pairs: *const u64, n: usize) {
            let flat = unsafe { std::slice::from_raw_parts(pairs, 2 * n) };
            TAKEN.lock().unwrap().extend(flat.chunks_exact(2).map(|p| (p[0], p[1])));
        }
        // (Other tests of this binary publish nothing they then look for in the queue.)
        set_arm_now(arm);
        let mut w = TexWatch::default();
        w.add(0x7001, (0x7000_0000, 0x2_0000));
        w.sync_on_store(0x7001);
        w.publish();
        w.remove(0x7001);
        w.publish();
        let ours: Vec<(u64, u64)> = TAKEN.lock().unwrap().iter().copied().filter(|r| r.0 == 0x7000_0000).collect();
        assert_eq!(ours, vec![(0x7000_0000, 0x2_0000), (0x7000_0000, 0x2_0000 | UNGUARD)]);
        assert!(w.outbox.is_empty());
        assert!(take_requests(usize::MAX).iter().all(|r| r.0 != 0x7000_0000), "a request waited in the queue although the PE side's entry is set");
    }

    /// Audit A1: a refused refill is not dropped; it comes back by itself, later each time, and
    /// a write report does not bring it back more than once a present.
    #[test]
    fn a_refused_refill_stays_on_the_list_and_is_tried_again() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000));
        w.told_written(1);
        assert_eq!(w.take_dirty(), vec![1]);
        assert_eq!(w.refused(1), 1);
        // The same present: written again (every Execute asks), not tried again.
        w.told_written(1);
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

    #[test]
    fn a_write_report_brings_a_long_wait_to_the_next_present() {
        let mut w = TexWatch::default();
        w.add(1, (0x10_0000, 0x1_0000));
        for _ in 0..7 {
            w.refused(1);
        }
        w.tick(1);
        assert!(w.take_dirty().is_empty());
        w.told_written(1);
        assert!(w.take_dirty().is_empty());
        w.tick(2);
        assert_eq!(w.take_dirty(), vec![1]);
    }

    #[test]
    fn a_removed_or_unwatched_texture_owes_no_retry() {
        let mut w = TexWatch::default();
        assert_eq!(w.refused(9), 0);
        w.add(1, (0x10_0000, 0x1_0000));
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
        w.add(1, (0x10_0000, 0x1_0000));
        w.partial(1, 0x8000, false);
        w.tick(PARTIAL_EVERY - 1);
        assert!(w.take_dirty().is_empty());
        w.tick(PARTIAL_EVERY);
        assert_eq!(w.take_dirty(), vec![1]);
        assert!(w.by_timer(1) && w.partial_unchanged(1, 0x8000) && !w.partial_unchanged(1, 0x1_0000));
        w.partial(1, 0x8000, false);
        w.told_written(1);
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
        w.add(1, (0x10_0000, 0x1_0000));
        w.add(2, (0x20_0000, 0x1_0000));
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
        w.add(10, (0x1000, 0x1000));
        w.dirty.insert(10);
        assert!(!w.forced.contains(&10));
        assert!(w.dirty.contains(&10));
        w.forced.insert(10);
        assert!(w.forced.remove(&10));
        assert!(!w.forced.contains(&10));
    }
}
