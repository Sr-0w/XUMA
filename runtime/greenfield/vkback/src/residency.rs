//! Live texture residency under the budget (audit P1-11): the renderer's reclaimer, the one place
//! that decides what is evicted when memory is short; making evicted textures again when a slot
//! or a copy names them; and what holds the card's memory (`mem_report`).
//!
//! One authority. The limits are the books' (`umem::budget`: per heap, the device's budget less
//! what others use, cut at a cap when one is set). Until 2026-12-06 this file had lines of its
//! own (`over_line`: three quarters of the budget, 11.9 GB at most, 3 GiB kept for targets), a
//! 100 ms cache of "is there room" (`room_for_textures`) and idle timers (5 s, 1.5 s); past both
//! lines a texture a slot named was refused, its slot shown null and written again when a later
//! poll found room (`refused_slots`); and an allocation past the books' limit was only said
//! aloud. Now:
//! * **Before the limit** (`keep_reserve`, each present): while a heap has less than the reserve
//!   left (two image blocks: what the next allocations take at a time), copies no slot shows go,
//!   least recently used first, whole blocks first. Nothing waits: they retire by the timeline.
//!   The search for them runs only when a copy may have become evictable since a search that
//!   took all there was (`Reserve`, `ReserveStamp`): with the card at its limit, the normal
//!   state, the reserve is short at every present and nothing is left to evict, and until
//!   2026-12-07 every present then walked every image no slot names and every piece of the arena
//!   (audit C3: 6 to 31 ms a present on the renderer).
//! * **At the limit** (`reclaim`, called where an allocation would pass it: an image block, an
//!   image's own memory): the same eviction, then the GPU is waited for (the evicted images
//!   retire once it passed the work that may read them) and the empty blocks go back to the
//!   device. The allocation is tried again and succeeds within the limit.
//! * **Nothing to evict**: the allocation is made all the same, because the image is needed, and
//!   the books say the overrun aloud (rule 32, `BudgetError::overrun`). No slot is shown null
//!   for want of memory and nothing is tried again by a timer.
//!
//! What may go: an image of a texture filled from title memory (`evictable`: it can be made
//! again from the title's bytes) that no descriptor slot names (`unnamed`) and no list of this
//! frame used (`used_now`). Never a render target, a GPU-written texture or an image a slot
//! shows. Evicted images go through `retire_image`: freed once the timeline passed them.
//!
//! Not here: ray-tracing memory (hwrt's heaps charge the same books and are kept under the limit
//! by the reserve; the structures themselves are not evicted, the next lists trace them) and the
//! title's own memory (umem's chunks, allocated on the title's threads).

use crate::{img_bytes, residency, VulkanBackend};
use ash::vk;
use umem::switches::{Kind, Switch};

/// `VKB_POOL_TRIM_MS` (debug, cmdpool-fault 2026-11-29): how often `trim_pool` gives the command pool's
/// free list back; 0 = at every `retire`, the stress mode for the device loss of dstor/runs/m2 (a GPU
/// read of command-buffer memory the trim had destroyed). Safe to change mid-run: the trim only drops
/// buffers already freed. Removal: once that loss is explained and fixed, back to the plain 1 s.
pub static TRIM_MS: Switch = Switch::new("VKB_POOL_TRIM_MS", Kind::Num, 1000);

/// Presents between two blocks evacuated for the reserve (`VulkanBackend::evacuate`): each makes
/// the copies slots show in it again.
const EVACUATE_EVERY: u64 = 30;

/// How `ensure_image_or` ended.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Ensured {
    Made,
    /// The image could not be made (noted), or the texture is not one let go.
    Failed,
}

/// What the reclaimer did since the start (the memory line).
#[derive(Default)]
pub(crate) struct Reclaimed {
    /// Calls at the limit (`reclaim`), and those that found nothing to evict.
    pub(crate) at_limit: u64,
    pub(crate) nothing: u64,
    /// Blocks of texture copies evacuated (`evacuate`): at the limit, at presents; the copies a
    /// slot showed among theirs (released and made again), the idle ones; the present before
    /// which no block is evacuated for the reserve.
    pub(crate) evacuated: [u64; 4],
    pub(crate) evacuate_from: u64,
    /// Slots an evacuation at the limit released whose records were not read again yet
    /// (`take_retry_slots`): a submission made meanwhile shows them null (rule 32).
    pub(crate) released_open: u64,
    /// Evacuations not made because lists were recorded and not submitted (`evacuate`).
    pub(crate) evacuate_refused: u64,
    /// Images evicted at the limit and before it (`keep_reserve`), and their bytes.
    pub(crate) evicted: (u64, u64),
    pub(crate) evicted_bytes: u64,
    /// Waits for the GPU at the limit, and their time.
    pub(crate) waits: u64,
    pub(crate) waited: std::time::Duration,
    /// Empty blocks given back to the device.
    pub(crate) blocks: u64,
}

/// A set of ids as its size and the xor of a hash of each member: equal sets have equal
/// signatures whatever the order of the changes that made them, so a member that left and came
/// back (a slot nulled and written again within a frame) leaves no trace. Two different sets
/// with one signature would hide a change from the reserve (`ReserveStamp`): the search then
/// waits for the next change or for the reclaimer at the limit, which always searches.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct SetSig {
    n: u64,
    x: u64,
}

impl SetSig {
    pub(crate) fn add(&mut self, id: u64) {
        self.n = self.n.wrapping_add(1);
        self.x ^= mix(id);
    }

    pub(crate) fn del(&mut self, id: u64) {
        self.n = self.n.wrapping_sub(1);
        self.x ^= mix(id);
    }
}

/// splitmix64's finaliser: ids are addresses and small numbers, whose plain xor cancels easily.
fn mix(id: u64) -> u64 {
    let mut z = id.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Everything `evictable_now` and `evict_for` decide from, as it stood at one moment: the images
/// no slot names (`unnamed`), the ones a slot names (`naming`), the ones a descriptor shows
/// (`shown`), the copies ahead of their title memory (`texw.gpu_ahead`), and counts of the events
/// that are no set's change: a texture's fill done or an image made (`gains`), an arena piece
/// given back (a block may now be its candidates' alone). What is not in it never changes for an
/// image (its flags, its block's memory type).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct ReserveStamp {
    unnamed: SetSig,
    naming: SetSig,
    shown: SetSig,
    ahead: SetSig,
    gains: u64,
    frees: u64,
}

/// The reserve's memory of its searches (`keep_reserve`), and the signatures the owners of the
/// sets keep as they change them.
#[derive(Default)]
pub(crate) struct Reserve {
    pub(crate) unnamed: SetSig,
    pub(crate) naming: SetSig,
    pub(crate) shown: SetSig,
    pub(crate) gains: u64,
    /// Per (card or PC memory, device bytes or pieces): the stamp after a search that evicted
    /// everything it could and still fell short. While the stamp is the same, a new search
    /// finds nothing.
    memo: [[Option<ReserveStamp>; 2]; 2],
    /// Searches made at a present, and presents' searches left out for an unchanged stamp.
    pub(crate) searches: u64,
    pub(crate) left_out: u64,
    /// Where each copy no slot names had its memory when it became so (Some(block) in the arena,
    /// None its own; absent: no image then), and the counts by place: a search for device
    /// memory gives back only whole blocks or memory of its own, so it can evict something only
    /// where a block's every piece, or some own memory, is such a copy (`device_room_possible`).
    placed: crate::fx::HashMap<u64, Option<usize>>,
    in_block: Vec<u32>,
    own: u64,
    /// The last frame a copy became unnamed or was used while unnamed (`evictable_now` passes
    /// over such copies within their frame).
    pub(crate) touched_frame: u64,
    /// Device searches left out for no possible room, and (STRICT) such skips checked.
    pub(crate) device_skipped: u64,
}

/// What a heap keeps free ahead of its limit (`keep_reserve`): two image blocks (the unit the
/// arena takes at a time and the one it asks ahead), the arena's own room inside its blocks
/// counting for those only.
fn reserve() -> u64 {
    2 * crate::arena::block()
}

/// Device room (outside the arena's blocks) kept for the allocators that take memory from the device
/// without the reclaimer in their path: a hardware-RT structure block and a scratch block (hwrt.rs
/// `BufHeap`s), the fill path's upload ring. Their units, not a guess: vk199 overran by 3 MB with a
/// 256 MiB structure block while 2.1 GB lay free inside image blocks.
pub(crate) fn device_reserve() -> u64 {
    (256 << 20) + (64 << 20) + (64 << 20)
}

/// A copy that may go for the budget: since when no slot names it, its id, its bytes, its arena
/// block (None: memory of its own) and its memory's kind.
type Candidate = (std::time::Instant, u64, u64, Option<usize>, umem::Kind);

impl VulkanBackend {
    /// The books of the renderer's device (`umem::budget`), the one source of limits.
    pub(crate) fn books(&self) -> Option<std::sync::Arc<umem::budget::Accounts>> {
        umem::budget::for_device(self.d.dev.handle())
    }

    /// Whether `bytes` more of memory type `ty` stay within the budget (true without books).
    pub(crate) fn budget_fits(&self, bytes: u64, ty: u32) -> bool {
        self.books().is_none_or(|b| b.fits_type(bytes, ty))
    }

    /// Makes the image of a texture let go, when a slot or a copy names it. False if it has none.
    pub(crate) fn ensure_image(&mut self, id: u64) -> bool {
        self.ensure_image_or(id) == Ensured::Made
    }

    /// `ensure_image`, telling why not.
    pub(crate) fn ensure_image_or(&mut self, id: u64) -> Ensured {
        if self.images.contains_key(&id) {
            return Ensured::Made;
        }
        let Some(&(d, k)) = self.lazy.get(&id) else { return Ensured::Failed };
        match self.make_image(&d, id, Some(k)) {
            Ok(i) => {
                self.images.insert(id, i);
                self.reserve.gains += 1;
                self.lazy.remove(&id);
                crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::Remade, 1);
                self.texp_life(id, crate::mattrack::texpresence::Life::Made);
                self.unnamed_put(id);
                Ensured::Made
            }
            Err(e) => {
                self.note("image creation failed", || format!("{id:#x}: {e}"));
                Ensured::Failed
            }
        }
    }

    /// Whether the card's heap has less than the reserve left: textures the title makes are then
    /// made when a slot or a copy first names them, not at their creation (`create_object`).
    pub(crate) fn memory_short(&self) -> bool {
        self.books().is_some_and(|b| b.room(umem::Kind::Vram) < reserve() as i64)
    }

    /// The copies that may go (the module's text), least recently used first: (since when no slot
    /// names it, id, bytes, its arena block or None for memory of its own, its memory's kind).
    fn evictable_now(&self) -> Vec<Candidate> {
        let frame = self.frame_no;
        // (Counted: how many copies each test leaves, for the listing's cost.)
        let n = std::cell::Cell::new([0u64; 4]);
        let bump = |k: usize| {
            let mut a = n.get();
            a[k] += 1;
            n.set(a);
        };
        let mut v: Vec<_> = self
            .unnamed
            .iter()
            .inspect(|_| bump(0))
            .filter(|&(id, &(_, f))| f < frame && !self.naming.contains_key(id))
            .inspect(|_| bump(1))
            .filter(|&(id, _)| self.evictable(*id))
            .inspect(|_| bump(2))
            .filter_map(|(&id, &(at, _))| {
                let img = self.images.get(&id).filter(|i| !self.slot_shows(i.image))?;
                bump(3);
                let block = self.arena_of.get(&img.image).map(|p| p.0);
                // (Memory of its own is the card's: `own_memory`.)
                let vram = match block {
                    Some(b) => self.device_local(self.arena.block_use(b)?.0),
                    None => true,
                };
                let kind = if vram { umem::Kind::Vram } else { umem::Kind::GttWriteCombined };
                Some((at, id, img_bytes(img), block, kind))
            })
            .collect();
        // Pass B item 4: the copies shown only by view-table entries none of which a texel read
        // marked for `entryuse::IDLE_PRESENTS` (direct descriptors: no slot write says a texture
        // is out of use any more; the shaders' marks do).
        for (&id, &at) in &self.entry_use.idle_copies {
            if !self.evictable(id) || !self.entry_idle(id) {
                continue;
            }
            let Some(img) = self.images.get(&id) else { continue };
            let block = self.arena_of.get(&img.image).map(|p| p.0);
            let vram = match block {
                Some(b) => match self.arena.block_use(b) {
                    Some(u) => self.device_local(u.0),
                    None => continue,
                },
                None => true,
            };
            let kind = if vram { umem::Kind::Vram } else { umem::Kind::GttWriteCombined };
            v.push((at, id, img_bytes(img), block, kind));
        }
        v.sort_unstable_by_key(|c| (c.0, c.1));
        let n = n.get();
        self.pf_count_n("tex:  reserve: copies no slot names (count only)", n[0]);
        self.pf_count_n("tex:  reserve: of them, unnamed before this frame (count only)", n[1]);
        self.pf_count_n("tex:  reserve: of them, evictable (filled, not GPU-written ahead) (count only)", n[2]);
        self.pf_count_n("tex:  reserve: of them, no descriptor shows them (count only)", n[3]);
        v
    }

    /// No slot names image `id` from now on (or again: its time is renewed).
    pub(crate) fn unnamed_put(&mut self, id: u64) {
        self.reserve.touched_frame = self.frame_no;
        if self.unnamed.insert(id, (std::time::Instant::now(), self.frame_no)).is_none() {
            self.reserve.unnamed.add(id);
            // (Only copies of an evictable kind, `evictable`'s fixed part: an image bound in place
            // holds title memory, and GPU-written images never go for the budget.)
            if let Some(img) = self.images.get(&id).filter(|i| i.desc.flags & 7 == 0 && !self.in_place.contains_key(&i.image)) {
                let at = self.arena_of.get(&img.image).map(|p| p.0);
                self.reserve.placed.insert(id, at);
                match at {
                    Some(b) => {
                        if self.reserve.in_block.len() <= b {
                            self.reserve.in_block.resize(b + 1, 0);
                        }
                        self.reserve.in_block[b] += 1;
                    }
                    None => self.reserve.own += 1,
                }
            }
        }
    }

    /// Whether a search for device memory can evict anything: some block whose every piece is a
    /// copy no slot names, or such a copy with memory of its own (`Reserve::placed`). A
    /// necessary condition, from counts kept as the set changes, not a scan of it.
    fn device_room_possible(&self) -> bool {
        let r = &self.reserve;
        r.own > 0 || r.in_block.iter().enumerate().any(|(b, &n)| n > 0 && n as usize >= self.arena.block_pieces(b))
    }

    /// Image `id` leaves the images no slot names (a slot names it, or it is gone).
    pub(crate) fn unnamed_drop(&mut self, id: u64) {
        if self.unnamed.remove(&id).is_some() {
            self.reserve.unnamed.del(id);
            match self.reserve.placed.remove(&id) {
                Some(Some(b)) => self.reserve.in_block[b] -= 1,
                Some(None) => self.reserve.own -= 1,
                None => {}
            }
        }
    }

    /// The reserve's inputs now (`ReserveStamp`).
    pub(crate) fn reserve_stamp(&self) -> ReserveStamp {
        let r = &self.reserve;
        ReserveStamp { unnamed: r.unnamed, naming: r.naming, shown: r.shown, ahead: self.texw.ahead_sig, gains: r.gains, frees: self.arena.frees() }
    }

    /// Test and check: the signatures against the sets they stand for (true when all agree).
    pub fn reserve_signatures_agree(&self) -> bool {
        let of = |ids: &mut dyn Iterator<Item = u64>| {
            let mut s = SetSig::default();
            ids.for_each(|id| s.add(id));
            s
        };
        let r = &self.reserve;
        r.unnamed == of(&mut self.unnamed.keys().copied())
            && r.naming == of(&mut self.naming.keys().copied())
            && r.shown == of(&mut self.shown.1.keys().copied())
            && self.texw.ahead_sig == of(&mut self.texw.gpu_ahead.iter().copied())
    }

    /// The reserve's searches at presents: made, left out for an unchanged stamp.
    pub fn reserve_counts(&self) -> (u64, u64) {
        (self.reserve.searches, self.reserve.left_out)
    }

    /// Whether a descriptor slot shows `image` (`show_image`'s count: also the slots `naming` does
    /// not follow, written before the texture was filled). Such an image never goes for the budget.
    fn slot_shows(&self, image: vk::Image) -> bool {
        self.shown.1.contains_key(&vk::Handle::as_raw(image))
    }

    /// Lets copy `id` go (made again from title memory when next named): its image retires once
    /// the timeline passed the work that may read it. Its bytes.
    fn evict(&mut self, id: u64) -> u64 {
        // (A copy no slot names and no list of this frame used: no recorded work reads it, so
        // the next submission's serial is behind every reader.)
        let next = self.serial + 1;
        self.evict_behind(id, next)
    }

    /// `evict`, the image retiring behind `serial`.
    fn evict_behind(&mut self, id: u64, serial: u64) -> u64 {
        // Idle by its entries' marks: its entries show nothing from here on (entryuse.rs).
        if self.entry_use.idle_copies.contains_key(&id) && self.entry_idle(id) {
            self.entry_idle_evicted(id);
        }
        let Some(img) = self.images.remove(&id) else { return 0 };
        self.unnamed_drop(id);
        let bytes = img_bytes(&img);
        let key = self.tex_key_of(id);
        self.lazy.insert(id, (img.desc, key));
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::Evicted, 1);
        self.texp_life(id, crate::mattrack::texpresence::Life::LetGo);
        umem::texpath::gone_as(id, umem::texpath::Gone::Idle);
        self.derived_texture_gone(id);
        let views = self.take_views(img.image);
        self.retire_image_at(img, views, "image evicted for the budget while descriptors show it (never: `slot_shows`)", serial);
        if self.texw.watched(id) {
            self.texw.remove(id);
        }
        self.tex_keys.remove(&id);
        self.fill_info.remove(&id);
        self.img_slots.remove(&id);
        self.let_go.0 += 1;
        bytes
    }

    /// Evicts copies of `kind` until `want` bytes are on their way out. `device`: the bytes must
    /// go back to the device (whole blocks and images with memory of their own only: a piece
    /// freed inside a block that stays in use gives the device nothing); else pieces count (room
    /// inside the blocks, for the next image). (Images evicted, their bytes, and whether it took
    /// everything it could and still fell short of `want`: nothing more can go until a copy
    /// becomes evictable.)
    fn evict_for(&mut self, want: u64, kind: umem::Kind, device: bool) -> (u64, u64, bool) {
        let all = self.evictable_now();
        self.evict_from(&all, want, kind, device)
    }

    /// `evict_for` over candidates already listed (`evictable_now`, those evicted since left out
    /// by the caller): a present's reserve lists them once for its four searches.
    fn evict_from(&mut self, all: &[Candidate], want: u64, kind: umem::Kind, device: bool) -> (u64, u64, bool) {
        let of_kind = |k: umem::Kind| (k == umem::Kind::Vram) == (kind == umem::Kind::Vram);
        let mut go: Vec<u64> = vec![];
        let mut on_way = 0u64;
        // Whole blocks first, the ones with the least in use: every image in them may go, so the
        // block's memory goes back to the device.
        let mut by_block: std::collections::HashMap<usize, (u64, Vec<u64>)> = Default::default();
        for &(_, id, bytes, block, _) in all.iter().filter(|c| of_kind(c.4)) {
            if let Some(b) = block {
                let e = by_block.entry(b).or_default();
                e.0 += bytes;
                e.1.push(id);
            } else if on_way < want {
                // Memory of its own: back to the device when the image is freed.
                on_way += bytes;
                go.push(id);
            }
        }
        // A block is its candidates' alone when every piece in it belongs to one of them (by the
        // count of pieces: `img_bytes` is approximate; a piece of an image retired and not freed
        // yet counts against it, rightly; so does an RT heap block's: closure E2). The arena
        // counts its pieces as they are taken and given back (`Arena::block_pieces`).
        let mut whole: Vec<(u64, usize)> = by_block.iter().filter(|(b, (_, ids))| self.arena.block_pieces(**b) == ids.len()).map(|(&b, _)| (self.arena.block_use(b).map_or(0, |u| u.1), b)).collect();
        whole.sort_unstable();
        for (_, b) in whole {
            if on_way >= want {
                break;
            }
            let (_, ids) = by_block.remove(&b).expect("listed above");
            on_way += crate::arena::block();
            go.extend(ids);
        }
        if !device && on_way < want {
            // Pieces: room inside the blocks, least recently used first.
            for &(_, id, bytes, block, k) in all {
                if on_way >= want {
                    break;
                }
                if of_kind(k) && block.is_some_and(|b| by_block.contains_key(&b)) && !go.contains(&id) {
                    on_way += bytes;
                    go.push(id);
                }
            }
        }
        let mut done = (0, 0);
        for id in go {
            let b = self.evict(id);
            done = (done.0 + 1, done.1 + b);
        }
        if done.0 > 0 {
            self.texw.publish();
            if let Some(books) = self.books() {
                books.note_reclaim(done.0, done.1);
            }
            self.reclaimed.evicted_bytes += done.1;
        }
        (done.0, done.1, on_way < want)
    }

    /// `evict_for` for the reserve at a present, left out while nothing it decides from changed
    /// since a search of the same kind that took everything it could (`Reserve::memo`).
    fn evict_for_reserve(&mut self, want: u64, kind: umem::Kind, device: bool, cands: &mut Option<Vec<Candidate>>) -> u64 {
        let at = (usize::from(kind != umem::Kind::Vram), usize::from(device));
        if self.reserve.memo[at.0][at.1] == Some(self.reserve_stamp()) {
            self.reserve.left_out += 1;
            return 0;
        }
        if device && !self.device_room_possible() {
            self.reserve.device_skipped += 1;
            // STRICT: the skip checked against the full search (rule 32 if it would evict).
            if umem::loud::strict() {
                let all = self.evictable_now();
                let of_kind = |k: umem::Kind| (k == umem::Kind::Vram) == (kind == umem::Kind::Vram);
                let in_place = |id: u64| self.images.get(&id).is_some_and(|i| self.in_place.contains_key(&i.image));
                let own = all.iter().filter(|c| of_kind(c.4) && c.3.is_none() && !in_place(c.1)).count();
                let mut per: std::collections::HashMap<usize, usize> = Default::default();
                for c in all.iter().filter(|c| of_kind(c.4)) {
                    if let Some(b) = c.3 {
                        *per.entry(b).or_default() += 1;
                    }
                }
                if own > 0 || per.iter().any(|(&b, &n)| self.arena.block_pieces(b) == n) {
                    self.fail("budget reserve: a device search left out that would evict (the counts by place drifted)", || format!("own {own}, blocks {per:?}"));
                }
            }
            return 0;
        }
        self.reserve.searches += 1;
        let mut all = cands.take().unwrap_or_else(|| {
            let t = crate::tick::Tick::now();
            let v = self.evictable_now();
            self.pf("tex:  reserve: candidates listed", t);
            v
        });
        let (n, _, all_taken) = self.evict_from(&all, want, kind, device);
        if n > 0 {
            all.retain(|c| self.images.contains_key(&c.1));
        }
        *cands = Some(all);
        // An image no slot names since this frame is passed over by the search (`evictable_now`)
        // and may go at the next one with nothing else changed: no memory of this search then.
        // (At a present the frame number has just moved on, so there is none.)
        let waiting = self.reserve.touched_frame >= self.frame_no;
        self.reserve.memo[at.0][at.1] = (all_taken && !waiting).then(|| self.reserve_stamp());
        n
    }

    /// The budget's reclaimer at the limit (the module's text): an allocation `req` of memory type
    /// `ty` would pass the heap's limit. `piece`: a piece of that arena class, else (None) memory
    /// from the device. Evicts, waits for the GPU to pass what was evicted, frees it. True: room
    /// was made, the caller tries again. False: nothing is left to evict (the caller allocates all
    /// the same; the books say the overrun).
    ///
    /// A piece needs a free range of its size, not device memory: the idle copies of the cheapest
    /// contiguous window that makes one go (`Arena::cheapest_room`), exactly them. vk231: half a
    /// block of least recently used copies scattered over the blocks at each call (2.9 GB evicted
    /// for 21 calls, ~140 MB each, for 16 MiB RT heap blocks and images) gave room that was not
    /// contiguous and copies made again. Without such a window the piece needs a new block: whole
    /// blocks go back to the device. E3 S3: the arena's classes are a preference (`Arena::fit`).
    pub(crate) fn reclaim(&mut self, req: vk::MemoryRequirements, ty: u32, piece: Option<crate::arena::Class>) -> bool {
        let piece = piece.is_some();
        let tick = crate::tick::Tick::now();
        self.reclaimed.at_limit += 1;
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::ReclaimAtLimit, 1);
        // Empty blocks first: free now, nothing evicted.
        let freed = self.arena.reclaim_empty(&self.d.dev, false);
        self.reclaimed.blocks += freed as u64;
        let need = if piece { crate::arena::block() } else { req.size };
        if freed > 0 && self.budget_fits(need, ty) {
            return true;
        }
        let kind = if self.device_local(ty) { umem::Kind::Vram } else { umem::Kind::GttWriteCombined };
        let window = if piece { self.evict_window(req, ty, kind) } else { None };
        let mut n = match window {
            Some(n) => n,
            None => self.evict_for(need, kind, true).0,
        };
        if n == 0 {
            // No window of idle copies and no block of idle copies alone: a block of copies is
            // emptied whole, the ones slots show included (they are made again), before any
            // allocation passes the limit.
            n = self.evacuate(kind, 0, true);
        }
        if n == 0 {
            // (A window of no eviction means the fit should have found the range: never trusted
            // as room, so the caller cannot loop on it; the books say the overrun if it grows.)
            self.reclaimed.nothing += 1;
            return freed > 0;
        }
        self.reclaimed.evicted.0 += n;
        // The evicted images retire with the next serial at the latest (`retire_image`): that
        // submission is made now (an empty setup job when nothing else is held) and waited for.
        let t0 = std::time::Instant::now();
        let _ = self.record_setup(|_, _| {});
        self.flush_setup();
        self.flush_held();
        self.drain_submits();
        let (sems, vals) = ([self.timeline], [self.serial]);
        let passed = unsafe { self.d.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals), 5_000_000_000) }.is_ok();
        self.reclaimed.waits += 1;
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::ReclaimWaits, 1);
        self.reclaimed.waited += t0.elapsed();
        self.pf("wait: budget reclaim (the GPU past the evicted images)", tick);
        if !passed || self.lost {
            return false;
        }
        self.retire();
        self.reclaimed.blocks += self.arena.reclaim_empty(&self.d.dev, false) as u64;
        true
    }

    /// Evicts the idle copies of the cheapest contiguous window of memory type `ty` that makes a
    /// range for `req` (`Arena::cheapest_room`). Some(images evicted, 0 when the room is already
    /// there); None when no window exists.
    fn evict_window(&mut self, req: vk::MemoryRequirements, ty: u32, kind: umem::Kind) -> Option<u64> {
        let mut pieces: std::collections::HashMap<usize, std::collections::BTreeMap<u64, u64>> = Default::default();
        let mut owner: std::collections::HashMap<(usize, u64), u64> = Default::default();
        for (_, id, _, block, k) in self.evictable_now() {
            if block.is_none() || (k == umem::Kind::Vram) != (kind == umem::Kind::Vram) {
                continue;
            }
            let Some(&(b, off, len)) = self.images.get(&id).and_then(|i| self.arena_of.get(&i.image)) else { continue };
            pieces.entry(b).or_default().insert(off, len);
            owner.insert((b, off), id);
        }
        let (b, _, offs) = self.arena.cheapest_room(ty, req.size, req.alignment, &pieces)?;
        let mut done = (0u64, 0u64);
        for off in offs {
            if let Some(&id) = owner.get(&(b, off)) {
                done.0 += 1;
                done.1 += self.evict(id);
            }
        }
        if done.0 > 0 {
            self.texw.publish();
            if let Some(books) = self.books() {
                books.note_reclaim(done.0, done.1);
            }
            self.reclaimed.evicted_bytes += done.1;
        }
        Some(done.0)
    }

    /// Before the limit, at each present: while the card's heap or the PC's has less than the
    /// reserve left, copies no slot shows go (whole blocks, least recently used first). Nothing
    /// waits: they retire by the timeline and their blocks go back at a later `retire`.
    pub(crate) fn keep_reserve(&mut self) {
        let Some(books) = self.books() else { return };
        let t0 = crate::tick::Tick::now();
        let searches = self.reserve.searches;
        let mut any = false;
        // The candidates, listed at the first search that needs them and kept for the others.
        let mut cands = None;
        for kind in [umem::Kind::Vram, umem::Kind::GttWriteCombined] {
            // The device's own room: the arena's spare block plus what the allocators without a
            // reclaimer take (`device_reserve`); room inside the arena's blocks does not serve them.
            let short = (crate::arena::block() + device_reserve()) as i64 - books.room(kind);
            if short <= 0 {
                continue;
            }
            // Empty blocks first (no spare while memory is short).
            self.reclaimed.blocks += self.arena.reclaim_empty(&self.d.dev, false) as u64;
            let short = (crate::arena::block() + device_reserve()) as i64 - books.room(kind);
            if short <= 0 {
                continue;
            }
            let mut n = self.evict_for_reserve(short as u64, kind, true, &mut cands);
            if n == 0 && self.frame_no >= self.reclaimed.evacuate_from {
                // No block is idle copies alone: one that is half idle or more is emptied whole
                // (`evacuate`), at most every `EVACUATE_EVERY` presents. Here, after the frame's
                // last lists, no draw reads the slots it releases: the next Execute reads their
                // records again before its lists.
                // The search walks every image (vk333/vk334: ~7 ms a present when it ran at each
                // present and found no block): each attempt, made or not, waits its turn.
                let t0 = crate::tick::Tick::now();
                n = self.evacuate(kind, crate::arena::block() / 2, false);
                self.pf("tex: reserve: evacuation search at a present", t0);
                self.reclaimed.evacuate_from = self.frame_no + EVACUATE_EVERY;
                if n > 0 {
                    cands = None;
                }
            }
            crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::ReserveEvicted, n);
            self.reclaimed.evicted.1 += n;
            any |= n > 0;
        }
        // Room for the next images inside the blocks, where the device has none to give: the
        // heap's room and the free bytes of its blocks together below the reserve.
        for kind in [umem::Kind::Vram, umem::Kind::GttWriteCombined] {
            let vram = kind == umem::Kind::Vram;
            let inside = self.arena.free_where(None, |ty| self.device_local(ty) == vram) as i64;
            let short = reserve() as i64 - books.room(kind).max(0) - inside;
            if short <= 0 {
                continue;
            }
            let n = self.evict_for_reserve(short as u64, kind, false, &mut cands);
            crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::ReserveEvicted, n);
            self.reclaimed.evicted.1 += n;
            any |= n > 0;
        }
        any |= self.compact_copies();
        if any {
            self.pf("tex: budget reserve kept (idle copies evicted)", t0);
        } else if self.reserve.searches != searches {
            // (Its own label, audit C3: a search that evicts nothing was in no label of the profile.)
            self.pf("tex: budget reserve searched (nothing to evict)", t0);
        }
    }

    /// `VKB_ARENA_COMPACT=1` (A/B): blocks of texture copies on the card holding more free bytes than
    /// the reserve give memory to no one, and the card's heap fills up with them (vk434 at the boat:
    /// 2.2 GB free inside 17 copy blocks, 2.0 GB of copies, VRAM at its budget). The block whose free
    /// bytes and idle copies make half a block or more, and which slots show least, is emptied
    /// (`evacuate`: its copies are made again into the other blocks' holes) at most every
    /// `EVACUATE_EVERY` presents; the empty block goes back at a later `retire`.
    fn compact_copies(&mut self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| crate::envc!("VKB_ARENA_COMPACT").is_ok_and(|v| v == "1")) {
            return false;
        }
        // The blocks earlier compactions emptied go back (one spare kept per type).
        self.reclaimed.blocks += self.arena.reclaim_empty(&self.d.dev, true) as u64;
        if self.frame_no < self.reclaimed.evacuate_from {
            return false;
        }
        let free = self.arena.free_where(Some(crate::arena::Class::Copy), |ty| self.device_local(ty));
        if free <= reserve() {
            return false;
        }
        let t0 = crate::tick::Tick::now();
        let n = self.evacuate_counting(umem::Kind::Vram, crate::arena::block() / 2, false, true);
        self.pf("tex: compaction of copy blocks", t0);
        self.reclaimed.evacuate_from = self.frame_no + EVACUATE_EVERY;
        n > 0
    }

    /// Whether copy `id` with image `img` can be made again wherever there is room: a texture
    /// filled from title memory or by its provider, nothing the GPU wrote, not bound in place.
    fn movable(&self, id: u64, img: &crate::Img) -> bool {
        self.live && img.desc.flags & 7 == 0 && !self.texw.gpu_ahead.contains(&id) && (self.tex_keys.contains_key(&id) || self.placed_keys.contains_key(&id)) && !self.in_place.contains_key(&img.image)
    }

    /// Empties one arena block of memory kind `kind` whose every piece is a movable texture copy
    /// (docs/xuma/streaming.md section 10): the copies no slot shows are evicted, the ones a
    /// slot shows are released (`slots_release`, `Reread`: C11) and evicted, to be made again
    /// from title memory when their records are read again. A copy is derived: it can always be
    /// made again, so a block of copies can always be emptied, which is what the reclaimer
    /// lacked when copies some slot shows lie in every block (vk312: 34,092 copies over 44
    /// blocks, 217 MB free in ranges of 5 MB, an RT heap block of 16 MiB past the limit). The
    /// block with the fewest bytes shown by slots among those with `min_idle` bytes of idle
    /// copies or more. `at_limit`: called where an allocation would pass the limit (else at a
    /// present). The copies evicted (0: no such block).
    pub(crate) fn evacuate(&mut self, kind: umem::Kind, min_idle: u64, at_limit: bool) -> u64 {
        self.evacuate_counting(kind, min_idle, at_limit, false)
    }

    /// [`evacuate`](Self::evacuate); `count_free`: a block's free bytes count as idle (compaction).
    pub(crate) fn evacuate_counting(&mut self, kind: umem::Kind, min_idle: u64, at_limit: bool, count_free: bool) -> u64 {
        // C11.5: a copy a slot shows may be read by lists recorded and not yet submitted (the
        // slot's descriptor at their slot scope). While such lists exist the block cannot be
        // freed before their submission, so emptying it now makes no room: not done (the caller
        // goes on as without it). With none recorded, every reader of the copies is submitted:
        // their images retire behind the next serial, which is the reclaimer's own flush.
        let serial = self.hold_serial();
        if serial == crate::hwrt::HwRt::OPEN {
            self.reclaimed.evacuate_refused += 1;
            return 0;
        }
        let t0 = crate::tick::Tick::now();
        let vram = kind == umem::Kind::Vram;
        // Per block: movable pieces, bytes slots show, idle bytes, the copies.
        let mut per: std::collections::HashMap<usize, (usize, u64, u64, Vec<u64>)> = Default::default();
        for (&id, img) in &self.images {
            let Some(&(b, _, len)) = self.arena_of.get(&img.image) else { continue };
            // (A copy a slot shows that the slot side does not name cannot be released: it would
            // stay behind its slot, `retire_image`. Not counted, so its block is not chosen.)
            let named = self.naming.contains_key(&id);
            if !self.movable(id, img) || (!named && self.slot_shows(img.image)) {
                continue;
            }
            let e = per.entry(b).or_default();
            e.0 += 1;
            if named { e.1 += len } else { e.2 += len }
            e.3.push(id);
        }
        let best = per
            .iter()
            .filter(|&(&b, e)| {
                // Compaction (`compact_copies`): the block's free bytes count with its idle copies.
                let free = if count_free { self.arena.block_use(b).map_or(0, |u| crate::arena::block() - u.1) } else { 0 };
                e.2 + free >= min_idle && self.arena.block_pieces(b) == e.0 && self.arena.block_use(b).is_some_and(|u| self.device_local(u.0) == vram)
            })
            .min_by_key(|&(&b, e)| (e.1, b))
            .map(|(&b, _)| b);
        let Some(b) = best else { return 0 };
        let (_, shown_bytes, idle_bytes, mut ids) = per.remove(&b).expect("chosen above");
        ids.sort_unstable();
        let heap = self.view_heaps.first().map_or(0, |&(s, _)| s);
        let (mut shown, mut bytes, mut slots) = (0u64, 0u64, 0u64);
        for &id in &ids {
            let released = self.slots_release(id, crate::slotrelease::Release::Reread, heap, None);
            shown += u64::from(released > 0);
            slots += released as u64;
            self.count_remade(crate::remade::Why::Retry, released);
            bytes += self.evict_behind(id, serial);
        }
        self.texw.publish();
        if let Some(books) = self.books() {
            books.note_reclaim(ids.len() as u64, bytes);
        }
        self.reclaimed.evicted_bytes += bytes;
        self.reclaimed.evacuated[usize::from(!at_limit)] += 1;
        self.reclaimed.evacuated[2] += shown;
        self.reclaimed.evacuated[3] += ids.len() as u64 - shown;
        // The slots released read null until their records are read again (the retries that
        // follow an Execute's slot reads, live/slots.rs). At the limit that can fall inside an
        // Execute: a submission made before the retries shows them null, which is said then
        // (`evacuated_check_submit`). The present's evacuation exists so that this does not happen.
        if at_limit {
            self.reclaimed.released_open += slots;
            self.note("budget: a block of texture copies evacuated at the limit", || format!("block {b}: {shown} copies shown ({} KB), {} idle ({} KB)", shown_bytes >> 10, ids.len() as u64 - shown, idle_bytes >> 10));
        }
        self.pf("tex: budget: a block of texture copies evacuated", t0);
        ids.len() as u64
    }

    /// Rule 32 at a submission: slots an evacuation at the limit released are still null (their
    /// records were not read again since): the draws of this submission miss those textures.
    pub(crate) fn evacuated_check_submit(&mut self) {
        let open = std::mem::take(&mut self.reclaimed.released_open);
        if open != 0 {
            self.fail("budget: slots released by an evacuation at the limit read null in this submission (their records are read again at the next Execute)", || format!("{open} slots"));
        }
    }

    /// The reclaimer's counters: calls at the limit, those that found nothing to evict, waits for
    /// the GPU, copies evicted at the limit, copies evicted ahead of it.
    pub fn reclaim_counts(&self) -> [u64; 5] {
        let r = &self.reclaimed;
        [r.at_limit, r.nothing, r.waits, r.evicted.0, r.evicted.1]
    }

    /// The reclaimer's part of the memory line.
    pub fn reclaim_report(&self) -> String {
        let r = &self.reclaimed;
        format!(
            "  budget reclaim: at the limit {} times ({} found nothing to evict), {} waits for the GPU ({} ms); copies evicted {} at the limit, {} ahead of it ({} MB); blocks of copies evacuated {} at the limit, {} at presents ({} copies slots showed made again, {} idle; {} not made inside recorded lists); empty blocks given back {}; textures made at their first use while memory was short {}; reserve searches at presents {}, left out with nothing changed {}, device searches left out with no block or own memory to give {} (counts now: own {}, blocks whose every piece is unnamed {:?})",
            r.at_limit,
            r.nothing,
            r.waits,
            r.waited.as_millis(),
            r.evicted.0,
            r.evicted.1,
            r.evicted_bytes >> 20,
            r.evacuated[0],
            r.evacuated[1],
            r.evacuated[2],
            r.evacuated[3],
            r.evacuate_refused,
            r.blocks,
            self.let_go.1,
            self.reserve.searches,
            self.reserve.left_out,
            self.reserve.device_skipped,
            self.reserve.own,
            self.reserve.in_block.iter().enumerate().filter(|&(b, &n)| n > 0 && n as usize >= self.arena.block_pieces(b)).map(|(b, &n)| (b, n, self.arena.block_pieces(b))).collect::<Vec<_>>()
        )
    }
}

impl VulkanBackend {
    /// Live: what holds GPU memory (diagnostics): images by their own or arena memory, their
    /// approximate bytes (top mip, all layers, x4/3 with mips), images retired and not yet freed,
    /// arena blocks and their free bytes.
    pub fn mem_report(&self) -> String {
        let approx = img_bytes;
        let (mut own, mut own_b, mut ar, mut ar_b) = (0u64, 0u64, 0u64, 0u64);
        // Of the arena's images: GPU-written ones (render target, depth, UAV: desc flags & 7), count and bytes; the
        // rest are copies of title textures (VRAM breakdown, 2026-11-29).
        let (mut ar_t, mut ar_t_b) = (0u64, 0u64);
        for i in self.images.values() {
            if self.arena_of.contains_key(&i.image) {
                ar += 1;
                ar_b += approx(i);
                if i.desc.flags & 7 != 0 {
                    ar_t += 1;
                    ar_t_b += approx(i);
                }
            } else { own += 1; own_b += approx(i); }
        }
        // E3 S0: RT heap blocks in the arena, images in place (title pages, no copy), blocks made past
        // the limit by requester.
        let rt_pieces: usize = self.arena_buf_pieces.values().sum();
        let rt_b = self.arena_buf_bytes;
        // The census walks every page of the GPU-written images' title ranges under the ledger's lock
        // (tens of thousands of lookups; the title's threads wait on the lock meanwhile): a
        // diagnostic, taken with the memory report only (`UMEM_MEMREPORT`), never in play (lead
        // 2026-12-09: a stutter at each window line).
        let alias = if umem::memreport::enabled() { self.alias_census() } else { (0, 0, 0, 0) };
        let (inplace, inplace_b) = (self.in_place.len(), self.in_place.values().map(|v| v.1).sum::<u64>());
        let past: Vec<String> = self.arena_past.iter().map(|(w, (n, b))| format!("{w} {n} ({} MB)", b >> 20)).collect();
        // E3 S3: blocks by class (blocks, MB free, the longest free range in MB), then the empty ones.
        // E3 S2: each ring's most bytes in use against its size, and how often it was full.
        let ring = |name: &str, r: Option<&crate::arena::Ring>| r.map(|r| format!("{name} {}/{} MB (full {})", r.peak >> 20, r.size >> 20, r.full));
        let rings: Vec<String> = [ring("fill", self.fill_ring.as_ref().map(|x| &x.1)), ring("detile runs", self.run_ring.as_ref().map(|x| &x.1)), ring("upload", self.upload_ring.as_ref().map(|x| &x.1))].into_iter().flatten().collect();
        let classes: Vec<String> = self.arena.by_class().iter().map(|&(c, n, f, l)| format!("{} {n} ({} MB free, largest {} MB)", c.map_or("empty", crate::arena::Class::name), f >> 20, l >> 20)).collect();
        let retired = self.retired.iter().filter(|r| r.2.is_some()).count();
        let retired_b: u64 = self.retired.iter().filter_map(|r| r.2.as_ref()).map(approx).sum();
        let (blocks, free) = self.arena.usage();
        let (empty, largest) = self.arena.empty_and_largest();
        let heaps = self.tm.as_ref().map(|t| {
            let (v, g) = (t.m.budget(umem::Kind::Vram), residency::gtt_budget(t));
            format!("; VRAM {}/{} MB, GTT {}/{} MB (use/budget)", v.heap_usage >> 20, v.heap_budget >> 20, g.heap_usage >> 20, g.heap_budget >> 20)
        }).unwrap_or_default();
        let kept_b: u64 = self.kept_shown.values().map(|(_, i)| approx(i)).sum();
        let temps: u64 = self.inflight_temps.iter().flat_map(|(_, b)| b.iter()).map(|b| b.size).sum();
        let report = umem::memreport::summary();
        let report = if report.is_empty() { report } else { format!("; device memory by owner: {report}") };
        // Placement census (row 5a, with UMEM_MEMREPORT): placed textures live now by 256 MiB of title address,
        // GPU-written (render target, depth, UAV: desc flags & 7) and sampled, in MB. Says which objects sit in which
        // of the title's view spaces (boxon-hle viewspace.rs).
        let report = if report.is_empty() { report } else {
            let mut by: std::collections::BTreeMap<u64, [u64; 2]> = Default::default();
            for (&(at, id), &end) in &self.placed_at {
                let written = self.placed_keys.get(&id).and_then(|(_, w)| {
                    let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
                    frame::d3d::ResourceDesc::parse(&b)
                }).is_some_and(|d| d.flags & 7 != 0);
                by.entry(at >> 28).or_default()[usize::from(!written)] += end.saturating_sub(at);
            }
            let parts: Vec<String> = by.iter().map(|(b, [w, r])| format!("{:#x}: written {} sampled {}", b << 28, w >> 20, r >> 20)).collect();
            format!("{report}; placed textures by address (MB): {}", parts.join(", "))
        };
        format!("images own memory {own} (~{} MB), in the arena {ar} (~{} MB; GPU-written {ar_t} ~{} MB, texture copies {} ~{} MB); retired, not freed yet {retired} (~{} MB); kept for the slots showing them {} (~{} MB); depth twins {}; temporary buffers ~{} MB; arena blocks {blocks} ({} MB free, {empty} empty, largest free range {} MB){heaps}; CPU uploads {} ({} MB); copies of views not on 4 bytes: {} held ({} KB), {} made, {} written back; A census: GPU-written images with title ranges {} ({} MB of ranges over {} MB of distinct physical pages, {} MB not shown); E3 census: RT heap blocks in the arena {rt_pieces} (~{} MB), images in place {inplace} (~{} MB), blocks made past the limit by requester: {}; arena blocks by class: {}; rings used at most: {}{report}; {}", own_b >> 20, ar_b >> 20, ar_t_b >> 20, ar - ar_t, (ar_b - ar_t_b) >> 20, retired_b >> 20, self.kept_shown.len(), kept_b >> 20, self.twins.len(), temps >> 20, free >> 20, largest >> 20, self.cpu_uploads.0, self.cpu_uploads.1 >> 20, self.exact.usage().0, self.exact.usage().1 >> 10, self.exact_copies, self.exact_backs, alias.0, alias.1 >> 20, alias.2 >> 20, alias.3 >> 20, rt_b >> 20, inplace_b >> 20, if past.is_empty() { "none".to_string() } else { past.join(", ") }, classes.join(", "), if rings.is_empty() { "none".to_string() } else { rings.join(", ") }, self.copies_line())
    }

    /// The budget line (umem's budget, interface 5): the fragmentation of the renderer's
    /// suballocators (arena, hwrt heaps) and umem's chunks pushed first, the device's limits read
    /// again. None when the device has no books.
    pub fn budget_line(&self) -> Option<String> {
        let books = umem::budget::for_device(self.d.dev.handle())?;
        books.note_fragments("vkback arena", umem::budget::Account::TextureCopy, self.arena.fragments());
        if let Some(h) = self.hwrt.as_ref() {
            for (source, heap) in h.budget_heaps() {
                books.note_fragments(source, heap.account(), heap.fragments());
            }
        }
        if let Some(t) = self.tm.as_ref() {
            t.m.note_budget_fragments();
        }
        books.refresh_limits();
        Some(books.report().to_string())
    }

    /// Gives the command pool's free list back once a second (`retire`).
    pub(crate) fn trim_pool(&mut self) {
        // Freed command buffers go to the pool's free list with their command-stream memory, which
        // RADV places in VRAM here and keeps at the largest size each buffer reached (probe
        // <scratch>/vram/probe/cbmem.c: 128 buffers of 20k fills hold 171 MB after vkFreeCommandBuffers,
        // 11 MB after vkTrimCommandPool). Not proven yet: which share of the VRAM no allocation of ours
        // names (2.8 GB after 211 world s in vram/m1, growing with the streaming) this is; a run with and
        // without the trim proves it (vram.md). Once a second: a buffer made fresh costs ~30 us against
        // 0.4 us recycled (cbcost.c), so only the buffers of the next second are made fresh. Every pool
        // call is on the renderer thread (the submission thread only submits), as the trim needs.
        if self.pool_trimmed.elapsed() >= std::time::Duration::from_millis(TRIM_MS.get()) {
            self.pool_trimmed = std::time::Instant::now();
            // Once a second in the latency trace: the pool's command buffers (made fresh, reused,
            // freed into the pool since the last line; recording, pending, kept, on the free list).
            let st = self.vk.ledger.take_stats();
            let (rec, pending) = self.vk.ledger.counts();
            let (spare, free) = self.vk.ledger.kept();
            crate::lat::ev_text("cbpool", &format!("fresh={} reused={} pooled={} rec={rec} pending={pending} spare={spare} poolfree={free}", st[0], st[1], st[2]));
            // With every buffer recycled (cbpool.rs) the free list holds only the overflow past
            // `cbpool::SPARE_ALL`; nothing there, nothing to trim.
            if free == 0 {
                return;
            }
            let t0 = crate::tick::Tick::now();
            umem::bindlog_line(format_args!("pool trim free={free}"));
            unsafe { self.d.dev.trim_command_pool(self.d.pool, vk::CommandPoolTrimFlags::empty()) };
            self.vk.ledger.trimmed();
            self.pf("retire: command pool trimmed (free list memory)", t0);
        }
    }
}

/// umem's GTT budget, with `heap_budget` cut at `VKB_GTT_BUDGET_GB` when set. The driver's GTT budget follows the
/// PC's free memory: it moved from 14.6 to 15.9 GB between runs on 2026-11-27 (streaming.md), which moved the GTT
/// line and switched the let-go sweep off, so A/B arms measured different texture churn. Owner: the streaming
/// work. Reason: A/B runs at one line. Remove when the GTT line no longer follows the driver's moving budget (a line
/// of vkback's own) or no A/B needs it. A user-space cut only, never kernel tuning.
pub(crate) fn gtt_budget(tm: &crate::tmem::TitleMemory) -> umem::Budget {
    let mut g = tm.m.budget(umem::Kind::GttCached);
    if let Some(c) = gtt_cap() {
        g.heap_budget = g.heap_budget.min(c);
    }
    g
}

/// `VKB_GTT_BUDGET_GB`: the cut of the PC's heap, in bytes (the books' cap for that heap, `caps`).
pub(crate) fn gtt_cap() -> Option<u64> {
    static CAP: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| crate::envc!("VKB_GTT_BUDGET_GB").ok().and_then(|v| v.parse::<f64>().ok()).map(|gb| (gb * (1u64 << 30) as f64) as u64))
}

impl VulkanBackend {
    /// The budget's cuts for this run, set on the books at the renderer's start: `XUMA_VRAM_CAP_MB`
    /// (the card's heap: a run at a smaller budget than the device's, to see the reclaimer work;
    /// off by default, named in the run's log by the budget line's limit) and `VKB_GTT_BUDGET_GB`.
    pub(crate) fn budget_caps(&self) {
        let Some(books) = self.books() else { return };
        if let Some(mb) = crate::envc!("XUMA_VRAM_CAP_MB").ok().and_then(|v| v.parse::<u64>().ok()) {
            books.set_cap(umem::Kind::Vram, Some(mb << 20));
        }
        if let Some(c) = gtt_cap() {
            books.set_cap(umem::Kind::GttWriteCombined, Some(c));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SetSig;

    /// The reserve's signatures (audit C3): the same set gives the same signature whatever the
    /// changes that led to it, and a different set another.
    #[test]
    fn c3_a_signature_is_its_sets_whatever_the_order_of_the_changes() {
        let (mut a, mut b) = (SetSig::default(), SetSig::default());
        for id in [0x1000u64, 0x1020, 0x8000_0000_0000_0001, 7] {
            a.add(id);
        }
        for id in [7u64, 0x8000_0000_0000_0001, 0x1020, 0x1000] {
            b.add(id);
        }
        assert_eq!(a, b);
        // A member that leaves and comes back (a slot nulled and written again in a frame).
        b.del(0x1020);
        assert_ne!(a, b);
        b.add(0x1020);
        assert_eq!(a, b);
        // Neighbouring ids do not cancel (a plain xor of 1, 2, 3 is 0, as the empty set's).
        let mut c = SetSig::default();
        for id in [1u64, 2, 3] {
            c.add(id);
        }
        let mut d = SetSig::default();
        for id in [4u64, 5, 1] {
            d.add(id);
        }
        assert_ne!(c, d);
        assert_ne!(c, SetSig::default());
    }
}
