//! The renderer's objects derived from title memory, as owners of `umem::derived` registrations
//! (docs/xuma/memory-interfaces.md 4, contract C0, stage M4): which object each registration stands
//! for, and what its owner does when the title's pages under it changed.
//!
//! One rule for all of them: the registry is told how far event processing is (`derived_reach`, at
//! each Execute before its slots and lists, at each Present and page-mapping copy; `derived_register`
//! before any registration), and an object whose pages changed before that position is acted on
//! there, before anything of that event is recorded. Nothing here polls umem, compares mappings at
//! presents or counts frames.
//!
//! | Object | Registered | When its pages changed |
//! |---|---|---|
//! | image bound in place (`imgmake.rs`) | at its binding | dropped; made again over the pages there when named |
//! | texture copy (`refresh.rs`: every texture filled from title memory, GPU-written ones included) | at its fill | filled again from the pages there now (a GPU-written one ahead of the next lists) |
//! | write-back job (`texback.rs`) | when built | dropped; built again at its next use |
//! | exact home (`exact.rs`) | at its first slot | copied again at its next read, whatever the sync epoch |
//! | RT structure (`hwrt.rs`), by its console address | when placed or copied | forgotten (the title's structure there is gone) |
//! | RT build inputs (`hwrt.rs`) | at the build, until its submission completed | counted; a rule-32 error if the build was not submitted yet |
//! | replica (`derived/replica.rs`), page by page | at its selection | filled again from the window (registered again); ended when the address shows nothing |
//!
//! Buffer views are not registered: a view is the title window at the view's address (contract C2:
//! `bias + address`, stable for the process), so it keeps no resolution of pages; the views that
//! are copies are the exact homes above, and the views resolved to replicas follow their replica
//! (`derived/resolve.rs`: resolved to the window again before the replica goes).

use crate::exact;
use ash::vk;

pub(crate) mod card;
pub(crate) mod replica;
pub(crate) mod resolve;
use std::collections::{HashMap, HashSet};
use umem::derived::{DerivedId, Kind};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Owner {
    InPlace(vk::Image),
    /// A texture copy, by texture id.
    Copy(u64),
    /// A write-back job, by texture id.
    WriteBack(u64),
    Exact(exact::Key),
    /// An RT structure, by its console destination address.
    RtStructure(u64),
    /// The inputs of the RT builds recorded for the submission of this serial.
    RtInput(u64),
    /// A card-side copy of a title page, by the page's ledger number (card.rs).
    Card(u64),
    /// A page of a replica, by its title address (replica.rs).
    Replica(u64),
}

#[derive(Default)]
pub(crate) struct Owners {
    by_id: HashMap<DerivedId, Owner>,
    copies: HashMap<u64, DerivedId>,
    /// Each copy's title range (address, bytes): the census of physical pages under GPU-written
    /// images (`alias_census`).
    pub(crate) copy_ranges: HashMap<u64, (u64, u64)>,
    write_backs: HashMap<u64, DerivedId>,
    exact: HashMap<exact::Key, DerivedId>,
    /// Set by `make_linear_in_place` when it declined because the texture's pages change after the
    /// renderer's position; taken by `make_image` for the copy it then makes (`behind`).
    pub(crate) declined: bool,
    /// Copies made where an image in place was due (see `declined`): dropped at the change, so that
    /// the texture is made in place over the pages there when named again.
    behind: HashSet<u64>,
    /// Counters since the start: in-place images dropped, copies filled again, copies dropped for an
    /// in-place image, write-back jobs dropped, exact homes copied again, RT structures forgotten,
    /// RT builds whose inputs changed before their submission completed.
    pub(crate) acted: [u64; 7],
    /// Writes of their bytes told (contract C8): copies marked for a fill, exact homes for a copy,
    /// and GPU-written copies left as they are after a write by the GPU itself (C8.7).
    pub(crate) content: [u64; 3],
    /// Copies behind a reported write (C8.4): told and not filled since. A use of one is a rule-32
    /// error (`derived_check_stale_uses`); `stale_said`: those already reported.
    stale: HashSet<u64>,
    stale_said: HashSet<u64>,
    /// Instrument (docs/xuma/refill-volume.md): why each copy that is due a fill is due it
    /// ([`Why`]), set when it is told and taken when the fill is recorded; refills and their bytes
    /// by cause, each split into owed ahead of the lists and inside the refresh budget; of those,
    /// the ones recorded just before a GPU write of the copy; and per texture, its refills, their
    /// bytes and the cause counts.
    why: HashMap<u64, Why>,
    pub(crate) refills: [[u64; 4]; WHYS],
    pub(crate) refills_before_gpu_write: [u64; 2],
    /// Refills from guard reports (`PageOwn`, `PageShared`) by the copy's layout in title memory:
    /// swizzled, then linear (not in place: an in-place image is never filled); count and bytes.
    /// Which of them an image over the title's pages could take (lead 2026-12-10).
    guard_by_layout: [[u64; 2]; 2],
    before_gpu_write: HashSet<u64>,
    refill_textures: HashMap<u64, (u64, u64, [u32; WHYS])>,
    /// Per copy told of a write of our GPU work into its title memory: how often, the last range
    /// reported (address, length), and the smallest and largest length (which writer: a label is
    /// 4 or 8 bytes, a copy its length).
    gpu_writes_at: HashMap<u64, (u64, (u64, u64), u64, u64)>,
    /// Card-side copies (card.rs).
    pub(crate) cards: card::Cards,
    /// Replicas (replica.rs).
    pub(crate) replicas: replica::Replicas,
}

/// Why a copy is filled again from title memory (the refill instrument).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    /// Its address shows other pages.
    Mapping = 0,
    /// An exact write of the title's side that holds all of its bytes.
    ExactWhole = 1,
    /// An exact write of part of its bytes (the fill is of the whole texture).
    ExactPart = 2,
    /// A store the guards saw in a range that lies wholly inside its bytes.
    PageOwn = 3,
    /// A store the guards saw in a range that reaches outside its bytes (a neighbour of the block
    /// may be what was written).
    PageShared = 4,
    /// Our own GPU work wrote its title memory.
    GpuWrite = 5,
    /// Its memory is open to CPU stores after a synchronisation.
    CpuOpen = 6,
    /// None of those since its last fill: a retry (a first fill refused, a partial fill's turn).
    Retry = 7,
}
const WHYS: usize = 8;
const WHY_NAMES: [&str; WHYS] = ["pages changed", "exact write, whole", "exact write, part", "guard report inside its bytes", "guard report reaching outside", "our GPU wrote its title memory", "open to CPU stores", "retry or first fill"];

impl crate::VulkanBackend {
    /// Registers an object of ours made from `ranges` of title memory, at the renderer's position.
    /// `holes`: the object may cover addresses that show nothing (a partly streamed texture, a view
    /// past its memory); it is then told when something appears there.
    pub(crate) fn derived_register(&mut self, kind: Kind, ranges: &[(u64, u64)], owner: Owner, holes: bool) -> DerivedId {
        // C9 evidence (P1-A, `XUMA_C9_EVIDENCE=1` only): the copy's fill runs ahead of a GPU write of
        // its source recorded earlier in the open batch. (Every range against up to 4,096 writes:
        // not paid outside the diagnostic, RT inputs register hundreds of ranges at a time.)
        if crate::c9ev::on() && ranges.iter().any(|&(a, l)| self.batch_gpu_writes.iter().any(|&(wa, wl)| a < wa + wl && wa < a + l)) {
            self.c9.registered_after_batch_write += 1;
        }
        // At the renderer's position; one range, the usual case, in one round of the locks.
        let id = match ranges {
            [range] => umem::derived::register_at(self.cur_seq, &[(kind, *range, holes)])[0],
            _ => {
                umem::derived::advance(self.cur_seq);
                if holes { umem::derived::register_over_holes(kind, ranges) } else { umem::derived::register(kind, ranges) }
            }
        };
        self.derived.by_id.insert(id, owner);
        id
    }

    /// The texture whose copy registration `id` is.
    pub(crate) fn derived_copy_of(&self, id: DerivedId) -> Option<u64> {
        match self.derived.by_id.get(&id) {
            Some(Owner::Copy(texture)) => Some(*texture),
            _ => None,
        }
    }

    /// The owner dropped the object.
    pub(crate) fn derived_drop(&mut self, id: DerivedId) {
        if self.derived.by_id.remove(&id).is_some() {
            umem::derived::unregister(id);
        }
    }

    /// The texture copy `id` is (again) what title memory at `range` holds: registered if it is not.
    pub(crate) fn derived_copy(&mut self, id: u64, range: (u64, u64)) {
        umem::texpath::range(id, range.0, range.1, false);
        if range.1 == 0 || self.derived.copies.contains_key(&id) {
            return;
        }
        let did = self.derived_register(Kind::TextureCopy, &[range], Owner::Copy(id), true);
        self.derived.copies.insert(id, did);
        self.derived.copy_ranges.insert(id, range);
        // C8 step 3: the synchronisation mark of a GPU-written copy is on the pages it is made
        // from, which are those of this registration.
        self.texw.sync_pages_again(id);
    }

    /// `derived_copy` for many texture copies at once (the stream's drain, texstream.rs): one
    /// round of the registry's locks for all of them. None of them is registered, each has a
    /// range, and none is a copy the GPU writes (no synchronisation mark to move).
    pub(crate) fn derived_copies(&mut self, copies: &[(u64, (u64, u64))]) {
        let what: Vec<(Kind, (u64, u64), bool)> = copies.iter().map(|&(_, range)| (Kind::TextureCopy, range, true)).collect();
        if crate::c9ev::on() && copies.iter().any(|&(_, (a, l))| self.batch_gpu_writes.iter().any(|&(wa, wl)| a < wa + wl && wa < a + l)) {
            self.c9.registered_after_batch_write += 1;
        }
        let ids = umem::derived::register_at(self.cur_seq, &what);
        for (&(id, range), did) in copies.iter().zip(ids) {
            umem::texpath::range(id, range.0, range.1, false);
            self.derived.by_id.insert(did, Owner::Copy(id));
            self.derived.copies.insert(id, did);
            self.derived.copy_ranges.insert(id, range);
        }
    }

    /// Whether texture copy `id` is registered.
    pub(crate) fn derived_copy_registered(&self, id: u64) -> bool {
        self.derived.copies.contains_key(&id)
    }

    /// The write-back job of texture `id` writes `range`: registered if it is not.
    pub(crate) fn derived_write_back(&mut self, id: u64, range: (u64, u64)) -> DerivedId {
        if let Some(&did) = self.derived.write_backs.get(&id) {
            return did;
        }
        let did = self.derived_register(Kind::WriteBack, &[range], Owner::WriteBack(id), false);
        self.derived.write_backs.insert(id, did);
        did
    }

    /// The exact home of `key` holds title bytes: registered if it is not.
    pub(crate) fn derived_exact(&mut self, key: exact::Key) {
        if self.derived.exact.contains_key(&key) {
            return;
        }
        let did = self.derived_register(Kind::ExactHome, &[(key.addr, key.len)], Owner::Exact(key), true);
        self.derived.exact.insert(key, did);
    }

    /// Exact homes that went (`Homes::take_gone`): their registrations end.
    pub(crate) fn derived_exact_gone(&mut self) {
        for key in self.exact.take_gone() {
            if let Some(did) = self.derived.exact.remove(&key) {
                self.derived_drop(did);
            }
        }
    }

    /// The copy made for texture `id` stands where an image in place was due (`Owners::declined`).
    pub(crate) fn derived_copy_behind(&mut self, id: u64) {
        self.derived.behind.insert(id);
    }

    /// Texture `id` is destroyed: its registrations end (the image in place ends with `forget_in_place`).
    pub(crate) fn derived_texture_gone(&mut self, id: u64) {
        umem::texpath::gone(id);
        self.derived.why.remove(&id);
        self.derived.before_gpu_write.remove(&id);
        self.derived.stale.remove(&id);
        self.derived.stale_said.remove(&id);
        self.derived.behind.remove(&id);
        if let Some(did) = self.derived.copies.remove(&id) {
            self.derived_drop(did);
        }
        self.derived.copy_ranges.remove(&id);
        if let Some(did) = self.derived.write_backs.remove(&id) {
            self.derived_drop(did);
        }
    }

    /// Copy `id` leaves the watch although its image lives (nothing it could be filled from title
    /// memory with any more): its registration ends with it, so that no later write or page change
    /// is told to a copy nobody can bring up to date.
    pub(crate) fn derived_copy_unwatched(&mut self, id: u64) {
        self.derived.stale.remove(&id);
        self.derived.stale_said.remove(&id);
        self.derived.behind.remove(&id);
        if let Some(did) = self.derived.copies.remove(&id) {
            self.derived_drop(did);
        }
    }

    /// A fill of texture copy `id` was recorded (`partial`: zeros where its memory is not mapped,
    /// which is the title's streaming, not staleness): it holds the bytes reported so far.
    pub(crate) fn derived_copy_filled(&mut self, id: u64, partial: bool) {
        // The copy is what title memory holds (unless a list recorded since the last submission
        // wrote it: the fill runs ahead of that list).
        self.texw.synced_by_fill(id);
        self.derived.stale.remove(&id);
        self.derived.stale_said.remove(&id);
        umem::texpath::filled(id, partial);
    }

    /// Whether a fill of texture copy `id` is owed: it was told that its pages changed or that its
    /// bytes were written, and has not been filled since (C8.4).
    pub(crate) fn derived_fill_owed(&self, id: u64) -> bool {
        self.derived.stale.contains(&id)
    }

    /// No fill of texture copy `id` can be owed now: the memory it would be filled from is not
    /// there (the title unmapped it: deliberately non-resident, the copy keeps its last contents),
    /// or nothing more of it is mapped than at its last fill. Not staleness (C8.6).
    pub(crate) fn derived_fill_not_owed(&mut self, id: u64) {
        self.derived.stale.remove(&id);
        self.derived.stale_said.remove(&id);
    }

    /// The renderer writes title memory itself in the work being recorded (a copy into a buffer, a
    /// label, a texture read back or written back, an exact home written back): contract C8, the
    /// bytes are reported at the event being handled, so that every other object made from them is
    /// brought up to date before the work of the next Execute (which runs after this write on the
    /// queue). `own`: the texture whose write-back this is, which holds the bytes and is not told.
    pub(crate) fn derived_gpu_wrote(&mut self, addr: u64, len: u64, own: Option<u64>) {
        // A card-side copy there goes back to RAM before this write lands (card.rs), and a replica
        // leaves the lookup (replica.rs).
        self.replica_hazard(addr, len, umem::replica::Evict::GpuWrite);
        self.card_hazard(addr, len, umem::cardcopy::Evict::GpuWrite);
        let except = own.and_then(|id| self.derived.copies.get(&id).copied());
        if self.batch_gpu_writes.len() < 4096 {
            self.batch_gpu_writes.push((addr, len));
        }
        umem::derived::wrote_at(addr, len, self.cur_seq, except, umem::derived::Writer::Gpu);
    }

    /// Rule 32 (contract C8.2, audit P0-3): the page guards saw a store in a block that overlaps
    /// copy `id` while the copy was ahead of its title memory (the GPU wrote it, or may have,
    /// since the two were last equal). The store's bytes are not known, so it can be neither
    /// merged into the copy nor told apart from a store into a neighbour of the block: the copy
    /// stays as the GPU left it, and this says so. (What makes it exact is in
    /// docs/xuma/one-write-path.md section 4.3.)
    fn derived_store_conflict(&mut self, id: u64, stream: u64, at: (u64, u64)) {
        let title = self.texw.title_of(id).unwrap_or_default();
        // Whether the reported range lies wholly in the texture's own bytes (then the store was
        // into this texture) or reaches outside (a neighbour of the block may be what was written).
        let own = at.1 != 0 && at.0 >= title.0 && at.0 + at.1 <= title.0 + title.1;
        let reports = self.texw.store_conflict(id, own);
        let what = self.images.get(&id).map_or_else(|| "no image".to_string(), |i| format!("{}x{} fmt {} flags {:#x}{}", i.desc.width, i.desc.height, i.desc.format, i.desc.flags, if crate::texback::wanted(&i.desc) { " (a kind written back)" } else { "" }));
        let (frame, seq) = (self.frame_no, self.cur_seq);
        // The order on the console: a store before the GPU write that put the copy ahead came first
        // (its bytes, then the GPU's texels); a store after it missed its synchronisation.
        // (C8 trace) The page the reported block shows and every address that shows it (aliases).
        let page = umem::ledger::lock().shown_at(at.0 & !(umem::ledger::PAGE - 1)).map(|(n, p)| format!("page {n} gen {} views {:x?}", p.r#gen, p.views)).unwrap_or_else(|| "no page in the ledger".into());
        let since = self.texw.ahead_since.get(&id).copied();
        *self.conflict_origins.entry(self.write_origin.get(&(at.0 >> 16)).copied().unwrap_or(0)).or_default() += 1;
        let origin = self.write_origin.get(&(at.0 >> 16)).copied().map_or_else(|| "origin unknown".to_string(), |o| {
            let names = ["fault", "kernel", "reopen", "mapping", "beside", "put off", "uncovered", "other view", "other", "exact", "unwatched", "unknown"];
            let n: Vec<&str> = names.iter().enumerate().filter(|(i, _)| o & (1 << i) != 0).map(|(_, n)| *n).collect();
            format!("noted by: {}", n.join("+"))
        });
        let order = match since {
            Some(a) if stream < a => format!("the store (stream {stream}) came before the GPU write that put the copy ahead (stream {a})"),
            Some(a) => format!("the store (stream {stream}) came after the GPU write that put the copy ahead (stream {a}): a missed synchronisation"),
            None => "when the copy became ahead is not known".to_string(),
        };
        self.fail("derived: a CPU store reported by page over a texture copy that holds GPU writes not in title memory (the store is not applied)", || {
            format!("texture {id:#x} {what} at {:#x}+{:#x}, frame {frame}, event {seq} (reported at stream {stream}; {reports} reports on this texture so far; reported range {:#x}+{:#x}: {})", title.0, title.1, at.0, at.1, if own { "wholly inside the texture's own bytes" } else { "reaches outside the texture: a neighbour in the block may be what was written" }) + "; " + &order + "; " + &page + "; " + &origin
        });
    }

    /// Contract C8.4, never silent: after the refills of an Execute (and after a copy's own forced
    /// refill), a copy still behind a reported write that a descriptor shows (or that `used` names:
    /// the source of a copy being recorded) is about to be used with older bytes than the title's.
    pub(crate) fn derived_check_stale_uses(&mut self, used: Option<u64>) {
        if self.derived.stale.is_empty() {
            return;
        }
        let t0 = crate::tick::Tick::now();
        let owed = self.derived.stale.len() as u64;
        let behind: Vec<u64> = match used {
            Some(id) => self.derived.stale.contains(&id).then_some(id).into_iter().collect(),
            None => self.derived.stale.iter().copied().filter(|id| self.naming.contains_key(id)).collect(),
        };
        for id in behind {
            if self.derived.stale_said.insert(id) {
                let (seq, serial) = (self.cur_seq, self.serial);
                let state = (self.texw.watched(id), self.texw.dirty.contains(&id), self.texw.is_partial(id), self.texw.forced.contains(&id), self.tex_keys.get(&id).map(|k| k.1));
                self.fail("derived: a texture copy used while behind a reported write of its bytes", || format!("texture {id:#x} at event {seq}, serial {serial}: watched {}, still dirty {}, partial {}, still forced {}, key state {:x?}", state.0, state.1, state.2, state.3, state.4));
            }
        }
        if used.is_none() {
            // (Counted by the copies owed a fill it walked: most are copies no slot names.)
            self.pf_batch("derived: stale uses checked (count: copies owed a fill)", t0, owed);
        }
    }

    /// The work being recorded uses the object: a rule-32 error if its pages changed (false then).
    pub(crate) fn derived_use(&self, id: DerivedId, what: &str) -> bool {
        umem::derived::check_use(id, what)
    }

    /// Event processing reached `cur_seq`: every object whose title pages changed before it is
    /// acted on now, before anything of this event is recorded (module note). The live loop calls it
    /// at each Execute, Present and page-mapping copy; whoever else drives the backend's entry
    /// points does the same.
    pub fn derived_reach(&mut self) {
        let (t0, c0) = (crate::tick::Tick::now(), crate::lat::cpu_start());
        self.derived_reach_inner();
        self.pf("derived: reach (changes and writes before this event acted on)", t0);
        self.pf_cpu("cpu: derived: reach", c0);
    }

    fn derived_reach_inner(&mut self) {
        umem::derived::advance(self.cur_seq);
        // The copies whose memory a thread of the title is storing into (after a synchronisation,
        // until the guards report it): the stores land unseen, so what title memory holds now is
        // owed to the work that follows (docs/xuma/cpu-access-sync.md).
        if !self.texw.cpu_open.is_empty() {
            let open: Vec<u64> = self.texw.cpu_open.iter().copied().filter(|id| !self.texw.gpu_ahead.contains(id)).collect();
            for id in open {
                self.refill_why(id, Why::CpuOpen);
                self.texw.told_written(id);
                self.derived.stale.insert(id);
                self.texw.forced.insert(id);
            }
        }
        let gone = umem::derived::take_invalidated();
        if gone.is_empty() {
            self.card_upload_dirty();
        self.replica_upload_dirty();
            self.replica_upload_dirty();
            return;
        }
        let mut tops = false;
        for inv in gone {
            // Content (contract C8): the object stays; what it holds is brought up to date.
            if inv.cause != umem::derived::Cause::Mapping {
                use umem::derived::Cause;
                match self.derived.by_id.get(&inv.id).copied() {
                    Some(Owner::Copy(id)) if self.texw.watched(id) => {
                        // Which side holds the texture's newest bytes decides (the authority,
                        // docs/xuma/one-write-path.md section 4).
                        let ahead = self.texw.gpu_ahead.contains(&id);
                        match (inv.cause, ahead) {
                            // C8.7: the copy is ahead, and a write our own GPU work made into its
                            // title memory (a buffer copy, a label, a read-back, another texture's
                            // write-back) is not newer than it: filling it from title memory would
                            // put older bytes over the GPU's (vk152-vk153). Counted.
                            (Cause::GpuContent, true) => self.derived.content[2] += 1,
                            // A store somewhere in the block, over GPU writes that are not in
                            // title memory: no merge is possible without the store's bytes.
                            (Cause::PageContent, true) => {
                                self.texw.cpu_open.remove(&id);
                                self.derived_store_conflict(id, inv.stream, inv.at);
                            }
                            (cause, _) => {
                                // Title memory holds bytes the copy does not: a fill is due.
                                if ahead && !inv.whole {
                                    // An exact write of part of a copy that is ahead: the fill takes
                                    // the whole texture from title memory, the bytes the write did
                                    // not touch included, which are older than the GPU's.
                                    let (seq, title) = (self.cur_seq, self.texw.title_of(id).unwrap_or_default());
                                    self.fail("derived: an exact title write of part of a texture copy that holds GPU writes not in title memory (the fill from title memory replaces all of it)", || format!("texture {id:#x} at {:#x}+{:#x}, event {seq}, reported at stream {}", title.0, title.1, inv.stream));
                                }
                                self.derived.content[0] += 1;
                                let title = self.texw.title_of(id).unwrap_or_default();
                                self.refill_why(id, match cause {
                                    Cause::Content if inv.whole => Why::ExactWhole,
                                    Cause::Content => Why::ExactPart,
                                    Cause::PageContent if inv.at.1 != 0 && inv.at.0 >= title.0 && inv.at.0 + inv.at.1 <= title.0 + title.1 => Why::PageOwn,
                                    Cause::PageContent => Why::PageShared,
                                    _ => Why::GpuWrite,
                                });
                                umem::texpath::put(id, umem::texpath::Put::Written);
                                self.texw.exact_refills += u64::from(ahead);
                                self.texw.told_written(id);
                                let gpu_kind = self.texw.gpu_kind.contains(&id);
                                if cause == Cause::PageContent {
                                    self.texw.stores_applied += u64::from(gpu_kind);
                                    // The guards saw the store and hold the block again: a later
                                    // store synchronises anew.
                                    self.texw.cpu_open.remove(&id);
                                }
                                // The bytes are there for the work submitted after the write (C3). An
                                // exact write, or any write of a copy the GPU may write next (the
                                // fill must run before that write, in order): owed before the next
                                // lists when a slot shows it or the GPU writes it; a copy nothing
                                // names, when it is named. A store by page over a copy the title
                                // only reads may not concern it at all: within the refills' budget
                                // (C8.4).
                                if cause != Cause::PageContent || gpu_kind {
                                    self.derived.stale.insert(id);
                                    // Ahead of the next lists only for a copy a slot shows (C8.4).
                                    // A copy nothing names is filled when it is named, read by a
                                    // copy (`used_now`) or about to be written by the GPU
                                    // (`gpu_wrote` records the owed fill first, in order): until
                                    // then nothing can see what it holds. (Until 2026-12-06 every
                                    // copy with a GPU-written description was filled at once: vk179,
                                    // one 3840x2160 target filled 1,269 times, 40 GB, for writes of
                                    // our GPU work into its title memory.)
                                    if self.naming.contains_key(&id) {
                                        self.texw.forced.insert(id);
                                    }
                                }
                                if cause == Cause::GpuContent {
                                    self.refill_gpu_write_at(id, inv.at);
                                }
                            }
                        }
                    }
                    // A copy that is not watched: the polled refresh (`VKB_TEX_POLL=1`) reads every
                    // texture in turn; anything else is a write that reaches nobody (rule 32, audit
                    // P1-2: no copy filled from title memory leaves the watch while it lives).
                    Some(Owner::Copy(id)) => {
                        if !self.tex_poll {
                            let seq = self.cur_seq;
                            self.fail("derived: a write of title memory reported for a texture copy that is not watched (not applied)", || format!("texture {id:#x}, {:?}, event {seq}", inv.cause));
                        }
                    }
                    Some(Owner::Exact(key)) => {
                        // An exact home's own write-back is excepted at the report; any other
                        // write of its bytes, the GPU's included, makes it copy again.
                        self.derived.content[1] += 1;
                        self.exact.stale(key);
                    }
                    // RT audit F5 (rt-architecture-audit.md 4.1, principle 2): an exact title-side
                    // write (DirectStorage, a kernel read, a write of the runtime's) into the
                    // console bytes of a structure ends it at that position, as it does on the
                    // console: the bytes there are no longer that structure, and its address
                    // names one again only after a builder call. Not a store the guards saw
                    // somewhere in the block (it may be a neighbour's), and not the renderer's
                    // own GPU work (`GpuContent`: with the title's builder forwarded, the
                    // structure's own console bytes are written by its dispatches).
                    Some(Owner::RtStructure(dest)) if inv.cause == Cause::Content => {
                        self.derived.by_id.remove(&inv.id);
                        umem::derived::unregister(inv.id);
                        self.derived.acted[5] += 1;
                        let serial = self.hold_serial();
                        if let Some(h) = self.hwrt.as_mut() {
                            h.stats.ended_by_write += 1;
                            tops |= h.forget(dest, serial);
                        }
                    }
                    Some(Owner::Card(n)) => self.card_told(n, inv.cause),
                    Some(Owner::Replica(p)) => self.replica_told(p, inv.cause),
                    // An image in place is the bytes; a write-back job holds no copy of them; an
                    // RT structure is not ended by a write that is not exact (above); a build in
                    // flight reads them in submission order.
                    _ => {}
                }
                continue;
            }
            // (Not ours any more: dropped between its invalidation and now.)
            let Some(owner) = self.derived.by_id.remove(&inv.id) else { continue };
            umem::derived::unregister(inv.id);
            match owner {
                Owner::InPlace(image) => {
                    self.derived.acted[0] += 1;
                    self.drop_stale_in_place(image);
                }
                Owner::Copy(id) => {
                    umem::texpath::put(id, umem::texpath::Put::Invalidated);
                    self.derived.copies.remove(&id);
                    if self.derived.behind.remove(&id) {
                        self.derived.acted[2] += 1;
                        self.drop_stale_texture(id, "texture copy dropped: its title pages changed and an image in place is due (made again when named)");
                    } else if self.texw.watched(id) {
                        // A fill is owed (C8.4, for identity as for content): what its address shows
                        // now is the texture, and no use at or after this position may come first.
                        self.derived.stale.insert(id);
                        // What the address shows now is the texture: filled again (registered again
                        // by that fill), with the refills' own order and budget (`refresh_dirty`). A
                        // texture the GPU writes goes first, ahead of the next lists that name it,
                        // as for an exact write of its memory.
                        self.derived.acted[1] += 1;
                        self.refill_why(id, Why::Mapping);
                        self.texw.told_written(id);
                        // The title changed its pages (a map call, synchronous for the title): one
                        // the GPU writes or a slot shows is filled ahead of the next lists.
                        if self.texw.gpu_kind.contains(&id) || self.texw.gpu_ahead.contains(&id) || self.naming.contains_key(&id) {
                            self.texw.forced.insert(id);
                        }
                    } else if !self.tex_poll {
                        // Rule 32 (audit P1-2): its pages changed and nothing will fill it again.
                        let seq = self.cur_seq;
                        self.fail("derived: the title pages of a texture copy that is not watched changed (the copy keeps the old pages' contents)", || format!("texture {id:#x}, event {seq}"));
                    }
                }
                Owner::WriteBack(id) => {
                    self.derived.write_backs.remove(&id);
                    self.derived.acted[3] += 1;
                    self.texback_drop_job(id);
                }
                Owner::Exact(key) => {
                    self.derived.exact.remove(&key);
                    self.derived.acted[4] += 1;
                    self.exact.stale(key);
                }
                Owner::RtStructure(dest) => {
                    self.derived.acted[5] += 1;
                    let serial = self.hold_serial();
                    if let Some(h) = self.hwrt.as_mut() {
                        tops |= h.forget(dest, serial);
                    }
                }
                Owner::Card(n) => self.card_told(n, umem::derived::Cause::Mapping),
                Owner::Replica(p) => self.replica_told(p, umem::derived::Cause::Mapping),
                Owner::RtInput(serial) => {
                    self.derived.acted[6] += 1;
                    // The build's serial as sealed at its submission (`HwRt::OPEN` while its
                    // command buffer is still open).
                    let serial = self.hwrt.as_ref().and_then(|h| h.input_serial(inv.id)).unwrap_or(serial);
                    if let Some(h) = self.hwrt.as_mut() {
                        h.input_gone(inv.id);
                    }
                    // A build is the work of its Execute: one submitted before the change read its
                    // geometry in order (the rebind waits for it, umem binds). One still recorded
                    // only would read the pages there now (study 2.3 path 1).
                    let submitted = self.serial;
                    if serial > submitted {
                        self.fail("hardware RT: the geometry of a build changed before the build was submitted", || format!("build of serial {serial} (last submitted {submitted}), transition {} at stream {}", inv.seq, inv.stream));
                    }
                }
            }
        }
        // The forgotten top levels' table entries show the empty one before anything recorded from
        // now on, in the submission their structures stay alive through (`graves`).
        if tops && let Some(cb) = self.cb {
            let cb = self.pre_op(cb, "op: copy");
            self.hwrt_publish_tops(cb);
        }
        // The copies written since: uploaded ahead of this event's work.
        self.card_upload_dirty();
        self.replica_upload_dirty();
    }

    /// A queue-ordered page-mapping copy is done: its transitions are applied now, at the copy's
    /// queue position, before the parts held behind it are recorded (adapter: `apply_pending`).
    pub(crate) fn derived_reach_after_copy(&mut self) {
        umem::derived::apply_pending();
        self.derived_reach();
    }

    /// What the owners did since the start (`Owners::acted`): in-place images dropped, copies filled
    /// again, copies dropped for an image in place, write-back jobs dropped, exact homes copied
    /// again, RT structures forgotten, RT builds whose inputs changed before completion.
    pub fn derived_acted(&self) -> [u64; 7] {
        self.derived.acted
    }

    /// Writes of their bytes told to the owners since the start (contract C8): copies marked for
    /// a fill, exact homes marked for a copy.
    pub fn derived_content(&self) -> [u64; 3] {
        self.derived.content
    }

    /// Instrument: copy `id` is due a fill for `why` (the first cause since its last fill stays,
    /// except that a stronger knowledge replaces a retry).
    pub(crate) fn refill_why(&mut self, id: u64, why: Why) {
        self.derived.why.entry(id).or_insert(why);
    }

    /// Instrument: our GPU work wrote `at` (address, length) of copy `id`'s title memory.
    fn refill_gpu_write_at(&mut self, id: u64, at: (u64, u64)) {
        let g = self.derived.gpu_writes_at.entry(id).or_insert((0, at, at.1, at.1));
        g.0 += 1;
        g.1 = at;
        g.2 = g.2.min(at.1);
        g.3 = g.3.max(at.1);
    }

    /// Instrument: the fill due to copy `id` is recorded now because the GPU is about to write it.
    pub(crate) fn refill_before_gpu_write(&mut self, id: u64) {
        self.derived.before_gpu_write.insert(id);
    }

    /// Instrument: a refill of copy `id` of `bytes` was recorded (`forced`: owed ahead of the lists,
    /// not inside the refresh budget).
    pub(crate) fn refill_counted(&mut self, id: u64, bytes: u64, forced: bool) {
        let why = self.derived.why.remove(&id).unwrap_or(Why::Retry) as usize;
        let at = if forced { 0 } else { 2 };
        self.derived.refills[why][at] += 1;
        self.derived.refills[why][at + 1] += bytes;
        if self.derived.before_gpu_write.remove(&id) {
            self.derived.refills_before_gpu_write[0] += 1;
            self.derived.refills_before_gpu_write[1] += bytes;
        }
        if why == Why::PageOwn as usize || why == Why::PageShared as usize {
            let swizzled = self.fill_info.get(&id).is_some_and(|i| !matches!(i.tiling, frame::texture::Tiling::Linear));
            let g = &mut self.derived.guard_by_layout[usize::from(!swizzled)];
            g[0] += 1;
            g[1] += bytes;
        }
        let t = self.derived.refill_textures.entry(id).or_default();
        t.0 += 1;
        t.1 += bytes;
        t.2[why] += 1;
    }

    /// The refill instrument, since the start: per cause (`Why`'s order: pages changed; exact write,
    /// whole; exact write, part; guard report inside its bytes; guard report reaching outside; our
    /// GPU wrote its title memory; open to CPU stores; retry or first fill), refills and bytes owed
    /// ahead of the lists, then refills and bytes inside the refresh budget.
    pub fn refills_by_cause(&self) -> [[u64; 4]; 8] {
        self.derived.refills
    }

    /// CPU stores the page guards reported over copies with a GPU-written description, since the
    /// start: applied by a fill (title memory was the copy's authority), and not applied (the copy
    /// held GPU writes that are not in title memory: each a rule-32 error).
    pub fn store_reports(&self) -> (u64, u64) {
        (self.texw.stores_applied, self.texw.store_conflicts.0)
    }

    /// The stats lines: the registry's (objects by kind, changes pending, the adapter's share) and
    /// what the owners did.
    /// Pass A census (aliasing): the GPU-written images with a title range, their bytes, and the
    /// bytes of the distinct physical pages (umem's ledger) under them. The difference is what
    /// images placed where the title shares physical pages would not take (pass-a.md, part 2).
    /// Pages not shown at the moment are counted apart.
    pub(crate) fn alias_census(&self) -> (usize, u64, u64, u64) {
        let page = umem::ledger::PAGE;
        let ledger = umem::ledger::lock();
        let mut pages = std::collections::HashSet::new();
        let (mut n, mut bytes, mut unshown) = (0usize, 0u64, 0u64);
        for (id, img) in &self.images {
            if img.desc.flags & 7 == 0 {
                continue;
            }
            let Some(&(addr, len)) = self.derived.copy_ranges.get(id) else { continue };
            n += 1;
            bytes += len;
            let mut at = addr & !(page - 1);
            while at < addr + len {
                match ledger.shown_at(at) {
                    Some((number, _)) => {
                        pages.insert(number);
                    }
                    None => unshown += page,
                }
                at += page;
            }
        }
        (n, bytes, pages.len() as u64 * page, unshown)
    }

    pub(crate) fn derived_lines(&self) -> Vec<String> {
        let Some(line) = umem::derived::report() else { return vec![] };
        let a = self.derived.acted;
        // The refill instrument: by cause, then the textures that took the most bytes.
        let mb = |b: u64| b >> 20;
        let by: Vec<String> = (0..WHYS).filter(|w| self.derived.refills[*w][0] + self.derived.refills[*w][2] > 0).map(|w| { let r = self.derived.refills[w]; format!("{}: {} owed ({} MB) + {} in the budget ({} MB)", WHY_NAMES[w], r[0], mb(r[1]), r[2], mb(r[3])) }).collect();
        let mut top: Vec<(u64, u64, u64, [u32; WHYS])> = self.derived.refill_textures.iter().map(|(id, t)| (t.1, t.0, *id, t.2)).collect();
        top.sort_unstable_by(|a, b| b.cmp(a));
        let once = self.derived.refill_textures.values().filter(|t| t.0 == 1).count();
        let mut lines = vec![format!("  refills by cause (since the start): {}; {} ({} MB) of them recorded just before a GPU write of the copy; {} textures refilled, {} of them once; refills from guard reports by layout: swizzled {} ({} MB), linear {} ({} MB)", if by.is_empty() { "none".to_owned() } else { by.join("; ") }, self.derived.refills_before_gpu_write[0], mb(self.derived.refills_before_gpu_write[1]), self.derived.refill_textures.len(), once, self.derived.guard_by_layout[0][0], mb(self.derived.guard_by_layout[0][1]), self.derived.guard_by_layout[1][0], mb(self.derived.guard_by_layout[1][1]))];
        lines.extend(crate::imgmake::inplace_why_line());
        for (bytes, fills, id, why) in top.into_iter().take(8) {
            let what = self.images.get(&id).map_or_else(|| "gone".to_string(), |i| format!("{}x{}x{} fmt {} flags {:#x} mips {}", i.desc.width, i.desc.height, i.desc.depth_or_array, i.desc.format, i.desc.flags, i.desc.mips));
            let title = self.texw.title_of(id).unwrap_or_default();
            let causes: Vec<String> = (0..WHYS).filter(|w| why[*w] > 0).map(|w| format!("{} x{}", WHY_NAMES[w], why[w])).collect();
            let gpu = self.derived.gpu_writes_at.get(&id).map_or_else(String::new, |g| format!("; our GPU wrote its title memory {} times, last {:#x}+{:#x}, lengths {:#x} to {:#x}", g.0, g.1 .0, g.1 .1, g.2, g.3));
            lines.push(format!("    refilled most: texture {id:#x} {what} at {:#x}+{:#x}{}{}: {fills} fills, {} MB ({}){gpu}", title.0, title.1, if self.texw.gpu_ahead.contains(&id) { ", ahead" } else { "" }, if self.naming.contains_key(&id) { ", a slot shows it" } else { "" }, mb(bytes), causes.join(", ")));
        }
        lines.extend(vec![
            line,
            format!(
                "  derived objects acted on: {} in-place images dropped, {} copies filled again, {} copies dropped for an image in place, {} write-back jobs dropped, {} exact homes copied again, {} RT structures forgotten, {} RT builds with inputs changed before completion",
                a[0], a[1], a[2], a[3], a[4], a[5], a[6]
            ),
        ]);
        lines
    }
}
