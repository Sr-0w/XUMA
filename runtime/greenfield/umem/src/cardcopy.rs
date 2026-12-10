//! Card-side copies of title pages bound into the title window: the first slice (docs/xuma/pass-a.md,
//! "Card-side copies: implementation plan" and "Revised design after the larp audit"), kept off
//! behind `UMEM_CARD_REBIND` (below) as the window-rebinding path (ARCHITECTURE.md 13.7); the
//! replicas at their own address (replica.rs) are what `UMEM_CARD_COPY_MB` drives by default.
//! The first slice: a page the card reads steadily gets a copy in the
//! card's own memory, and the title window's binding of every title address that shows the page
//! points at the copy, so every shader, view and alias reads VRAM with no translator change.
//!
//! The page in RAM stays the one authority (contract C0: one physical identity per page): its CPU
//! views are untouched, the title writes RAM, and the copy is a ledger-owned derived object, kept
//! equal to RAM by uploads that the renderer records in the setup of the submission that follows
//! a reported write. A copy holds nothing RAM does not: at any time its views may be pointed back
//! at RAM (an eviction), which is slower and never wrong.
//!
//! What this module owns, under umem's state lock:
//! * the copies, keyed by the ledger's page number (one copy serves every view of the page);
//! * the copies' memory: device-local blocks of the type the title window can bind, booked to the
//!   budget (`Account::CardCopy`, priority below the renderer's images) and made only within its
//!   limits (`allocate_memory_within`), never past `UMEM_CARD_COPY_MB`;
//! * the binds: [`Memory::card_enter`] points every view at the copy, an eviction points them back
//!   at the page's own memory and retires the piece, which returns to its block only once the
//!   flush holding those binds ran and the reader passed every value recorded before it (as a
//!   chunk piece the title let go: `binds.rs` `retire_piece`, M2 "Retiring");
//! * the mapping rule: any bind of an address that shows a copied page, other than the copy's own
//!   (the title remapped or unmapped it), a lazy unview of it, and a new view of a copied page
//!   evict the copy first, so no binding to a copy survives at an address that shows something
//!   else and no view of a copied page reads RAM while another reads the copy.
//!
//! Order (binds.rs): the fill RAM -> VRAM is recorded by the renderer in a submission's setup; the
//! binds that bring the copy in are queued only once that submission's reader value is published
//! ([`Memory::card_enter`] refuses earlier, rule 32). They overwrite a binding, so their flush waits
//! for the reader's work submitted before it: the renderer batches them once a present.
use crate::freelist::FreeList;
use crate::ledger::{self, PAGE};
use crate::switches::{Kind as SwitchKind, Switch};
use crate::{Memory, State};
use ash::vk;
use std::collections::{BTreeMap, HashMap};

/// `UMEM_CARD_COPY_MB` (ab, runtime, default 0 = off). Owner: pass A, card-side copies (first slice,
/// 2026-12-09). Reason: the card spends ~33 ms a frame at the boat in dispatches whose dependent
/// reads of title memory cross PCIe (x45 against VRAM, `vk-pcie`); the A/B measures what copies in
/// the card's memory of the pages it reads steadily give back. The value is the most MiB of copies.
/// Runtime: read at each present's selection; lowered, the copies past it are evicted (an eviction
/// points the views back at RAM: slower, never wrong); 0 stops new copies and evicts the rest.
/// Removal: once the A/B is answered, the mechanism is the default or goes.
pub static LIMIT_MB: Switch = Switch::new("UMEM_CARD_COPY_MB", SwitchKind::Num, 0);

/// `UMEM_CARD_REBIND` (ab, runtime, default 0). Owner: pass A, card-side copies. Reason: the first
/// slice (this module: copies bound into the title window) is kept, off, as the window-rebinding
/// path ARCHITECTURE.md 13.7 keeps for home moves, and for A/B against the replicas (replica.rs,
/// vkback derived/replica.rs), which `UMEM_CARD_COPY_MB` drives by default. 1: `UMEM_CARD_COPY_MB`
/// drives this module instead (no replica is made). Removal: when home moves get their own policy.
pub static REBIND: Switch = Switch::new("UMEM_CARD_REBIND", SwitchKind::Flag, 0);

/// The MiB of copies bound into the window: `UMEM_CARD_COPY_MB` under `UMEM_CARD_REBIND=1`, else 0.
pub fn rebind_mb() -> u64 {
    if REBIND.get() != 0 { LIMIT_MB.get() } else { 0 }
}

/// One block of copies' memory.
const BLOCK: u64 = 64 << 20;

/// Why a copy went back to RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Evict {
    /// An address showing it was bound to something else, unbound or left bound by a lazy unview.
    Mapping = 0,
    /// The page was shown at one more address.
    NewView = 1,
    /// Our own GPU work writes it (a copy into title memory, a label, a read-back, a write-back).
    GpuWrite = 2,
    /// An unordered view, a root UAV or a buffer with unordered access covers it.
    Unordered = 3,
    /// An image in place with unordered access covers it.
    InPlace = 4,
    /// The CPU writes it too often for a copy to pay.
    CpuHot = 5,
    /// Room: the limit was lowered, or a colder copy made way.
    Room = 6,
}

pub const EVICT_KINDS: usize = 7;
pub const EVICT_NAMES: [&str; EVICT_KINDS] = ["mapping", "new view", "GPU write", "unordered access", "image in place", "CPU-hot", "room"];

/// Why a copy was not made or not brought in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// `UMEM_CARD_COPY_MB` is 0, or the setup found no device-local type the window binds.
    Off,
    /// The ledger shows no page at the address.
    NotShown,
    /// A view of the page is not in umem's book with the page's own memory, or a mapping operation
    /// is under way there.
    NotSettled,
    /// The page has a copy already.
    Taken,
    /// No room within `UMEM_CARD_COPY_MB` or the budget.
    NoRoom,
    /// No such copy (evicted meanwhile).
    Unknown,
    /// Its fill is not recorded, or its submission is not published yet (rule 32 at `card_enter`).
    NotPublished,
}

/// Where a copy's bytes come from and go: the page's own memory (the chunk's buffer, at the page's
/// offset) and the copy (its block's buffer, at its piece). The fill and every upload copy 64 KiB
/// from `src` to `dst`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardFill {
    pub number: u64,
    pub src: (vk::Buffer, u64),
    pub dst: (vk::Buffer, u64),
}

/// Counters since the start, and the state now.
#[derive(Clone, Copy, Debug, Default)]
pub struct CardStats {
    /// Copies bound in now, and copies made whose binds are not queued yet.
    pub bound: u64,
    pub filling: u64,
    /// Bytes of copies' memory held (blocks).
    pub held: u64,
    pub made: u64,
    pub entered: u64,
    pub evicted: [u64; EVICT_KINDS],
    /// `card_begin` refusals for room (limit or budget).
    pub no_room: u64,
    /// Pieces retiring now (their binds' flush or the reader not passed yet).
    pub retiring: u64,
}

struct CardBlock {
    memory: vk::DeviceMemory,
    size: u64,
    buffer: vk::Buffer,
    free: FreeList,
}

struct Card {
    block: usize,
    off: u64,
    /// The page's own memory: its chunk and the page's offset in it.
    chunk: u32,
    chunk_off: u64,
    /// The title addresses that show the page (the ledger's views when the copy was made).
    views: Vec<u64>,
    /// The reader value of the submission holding the fill (0: complete when recorded); None:
    /// the fill is not recorded yet.
    fill: Option<u64>,
    bound: bool,
}

pub(crate) struct Retire {
    after: u64,
    pub(crate) reader_after: u64,
    block: usize,
    off: u64,
}

/// The copies (in `State`).
#[derive(Default)]
pub(crate) struct Cards {
    /// The memory type copies are made of, once set up; `failed`: the setup found none (said once).
    mem_type: Option<u32>,
    failed: bool,
    blocks: Vec<CardBlock>,
    by_number: HashMap<u64, Card>,
    /// Every title address (page) that shows a copied page -> the page's number.
    by_addr: BTreeMap<u64, u64>,
    /// The page's own memory (chunk, offset) -> the page's number.
    by_backing: HashMap<(u32, u64), u64>,
    pub(crate) retiring: Vec<Retire>,
    /// Copies evicted by umem itself (mapping changes), for the renderer (`card_take_dropped`).
    dropped: Vec<(u64, Evict)>,
    stats: CardStats,
    /// Set while this module queues binds (they are the copy's own: no mapping change).
    own_binds: bool,
}

impl Cards {
    /// Pieces in use or retiring (what counts against the limit).
    fn pieces(&self) -> u64 {
        (self.by_number.len() + self.retiring.len()) as u64
    }
}

impl Memory {
    /// Whether copies may be made: `UMEM_CARD_COPY_MB` is set and the setup found a memory type.
    /// The first call with the switch set makes the setup: the title window's memory types must
    /// include a device-local one, else a rule-32 error and the feature stays off (said once).
    pub fn card_on(&self) -> bool {
        if rebind_mb() == 0 {
            return false;
        }
        let mut st = self.lock_state();
        self.card_setup(&mut st)
    }

    fn card_setup(&self, st: &mut State) -> bool {
        if st.cards.mem_type.is_some() {
            return true;
        }
        if st.cards.failed {
            return false;
        }
        let w = match self.window(st, 0) {
            Ok(w) => w,
            Err(e) => {
                st.cards.failed = true;
                crate::loud::fail("card copies: no title window (the feature stays off)", || format!("{e}"));
                return false;
            }
        };
        let req = unsafe { self.device.get_buffer_memory_requirements(w.buffer) };
        let props = unsafe { self.instance.get_physical_device_memory_properties(self.pdev) };
        let local = |i: u32| props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let host = |i: u32| props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let bindable = |i: u32| req.memory_type_bits & (1 << i) != 0;
        let types = 0..props.memory_type_count;
        // Device-local memory the CPU does not map first (no BAR window used for nothing).
        let pick = types.clone().find(|&i| bindable(i) && local(i) && !host(i)).or_else(|| types.clone().find(|&i| bindable(i) && local(i)));
        match pick {
            Some(t) => {
                st.cards.mem_type = Some(t);
                self.log(&format!("umem: card copies: up to {} MiB of copies in memory type {t} (device local), blocks of {} MiB; the title window binds types {:#x}", rebind_mb(), BLOCK >> 20, req.memory_type_bits));
                true
            }
            None => {
                st.cards.failed = true;
                crate::loud::fail("card copies: the title window binds no device-local memory type (the feature stays off)", || format!("window memory types {:#x}", req.memory_type_bits));
                false
            }
        }
    }

    /// The copy's bytes most: `UMEM_CARD_COPY_MB` in 64 KiB pieces.
    fn card_limit_pieces() -> u64 {
        rebind_mb().saturating_mul(1 << 20) / PAGE
    }

    /// Makes a copy of the page the ledger shows at `addr` (not bound in yet): a piece of the
    /// copies' memory for it, and where its fill copies from and to. The caller records the fill
    /// (`src` -> `dst`, 64 KiB) in a submission's setup, then [`Self::card_fill_recorded`].
    /// Refused while a view of the page is not settled in the book (or the page has no view).
    pub fn card_begin(&self, addr: u64) -> Result<CardFill, Refusal> {
        let at = addr & !(PAGE - 1);
        let mut grown = false;
        loop {
            let mut st = self.lock_state();
            if rebind_mb() == 0 || !self.card_setup(&mut st) {
                return Err(Refusal::Off);
            }
            let (number, views) = {
                let l = ledger::lock();
                let (n, p) = l.shown_at(at).ok_or(Refusal::NotShown)?;
                (n, p.views.clone())
            };
            if st.cards.by_number.contains_key(&number) {
                return Err(Refusal::Taken);
            }
            let (chunk, chunk_off) = self.card_settled(&st, &views).ok_or(Refusal::NotSettled)?;
            if st.cards.by_backing.contains_key(&(chunk, chunk_off)) {
                return Err(Refusal::Taken);
            }
            if st.cards.pieces() >= Self::card_limit_pieces() {
                st.cards.stats.no_room += 1;
                return Err(Refusal::NoRoom);
            }
            let piece = st.cards.blocks.iter_mut().enumerate().find_map(|(b, k)| k.free.alloc(PAGE, PAGE).map(|o| (b, o)));
            let Some((block, off)) = piece else {
                // A block more, made without the state lock (a Vulkan allocation), within the limit.
                let held: u64 = st.cards.blocks.iter().map(|b| b.size).sum();
                if grown || held / PAGE >= Self::card_limit_pieces() {
                    st.cards.stats.no_room += 1;
                    return Err(Refusal::NoRoom);
                }
                let ty = st.cards.mem_type.expect("set up above");
                drop(st);
                // The last block holds no more than the limit asks for.
                let size = BLOCK.min((Self::card_limit_pieces() - held / PAGE) * PAGE);
                let made = self.card_block(ty, size);
                let mut st = self.lock_state();
                match made {
                    Some(b) => {
                        st.cards.stats.held += b.size;
                        st.cards.blocks.push(b);
                    }
                    None => {
                        st.cards.stats.no_room += 1;
                        return Err(Refusal::NoRoom);
                    }
                }
                grown = true;
                continue;
            };
            let src = (st.chunks[&chunk].buffer, chunk_off);
            let dst = (st.cards.blocks[block].buffer, off);
            for &v in &views {
                st.cards.by_addr.insert(v, number);
            }
            st.cards.by_backing.insert((chunk, chunk_off), number);
            st.cards.by_number.insert(number, Card { block, off, chunk, chunk_off, views, fill: None, bound: false });
            st.cards.stats.made += 1;
            return Ok(CardFill { number, src, dst });
        }
    }

    /// The chunk page every view of `views` shows in the book, if they all show one, each in a
    /// mapping no operation is changing now, inside the title window.
    fn card_settled(&self, st: &State, views: &[u64]) -> Option<(u32, u64)> {
        let mut page = None;
        for &v in views {
            let (&ms, m) = st.maps.range(..=v as usize).next_back().filter(|(&ms, m)| (v as usize) < ms + m.len as usize)?;
            let here = (m.chunk, m.chunk_off + (v - ms as u64));
            if here.1 % PAGE != 0 || v + PAGE > 1 << crate::TITLE_ADDRESS_BITS || page.is_some_and(|p| p != here) {
                return None;
            }
            if st.busy.range(..(v + PAGE) as usize).next_back().is_some_and(|(_, &e)| e > v as usize) {
                return None;
            }
            page = Some(here);
        }
        page
    }

    /// One block of copies' memory and its buffer (for the fills and uploads), within the budget.
    fn card_block(&self, ty: u32, size: u64) -> Option<CardBlock> {
        let info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty);
        let memory = match crate::budget::allocate_memory_within(&self.device, &info, crate::budget::Account::CardCopy) {
            Ok(Some(m)) => m,
            Ok(None) => return None,
            Err(e) => {
                self.log(&format!("umem: card copies: a block of {} MiB was not made ({e})", size >> 20));
                return None;
            }
        };
        use vk::BufferUsageFlags as U;
        let made = unsafe { self.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(U::TRANSFER_SRC | U::TRANSFER_DST), None) };
        let buffer = match made.and_then(|b| unsafe { self.device.bind_buffer_memory(b, memory, 0) }.map(|_| b)) {
            Ok(b) => b,
            Err(e) => {
                crate::budget::free_memory(&self.device, memory);
                self.log(&format!("umem: card copies: a block's buffer was not made ({e})"));
                return None;
            }
        };
        Some(CardBlock { memory, buffer, size, free: FreeList::new(size) })
    }

    /// The fill of copy `number` is recorded in the submission that signals `after` on the reader's
    /// timeline (0: it ran and completed already).
    pub fn card_fill_recorded(&self, number: u64, after: u64) {
        if let Some(c) = self.lock_state().cards.by_number.get_mut(&number) {
            c.fill = Some(after);
        }
    }

    /// Brings copies in: every view of each page is bound to its copy (queued; the flush overwrites
    /// bindings, so it waits for the reader's work submitted before it: call once a present). A
    /// copy whose fill's submission is not published yet is refused, a rule-32 error: its binds
    /// could land before the fill ran.
    pub fn card_enter(&self, numbers: &[u64]) -> Vec<Result<(), Refusal>> {
        let _send = self.send_after();
        let published = self.reader_submitted_value();
        let mut st = self.lock_state();
        let mut out = Vec::with_capacity(numbers.len());
        for &n in numbers {
            let Some(c) = st.cards.by_number.get(&n) else {
                out.push(Err(Refusal::Unknown));
                continue;
            };
            if c.bound {
                out.push(Ok(()));
                continue;
            }
            match c.fill {
                Some(after) if after <= published => {}
                fill => {
                    crate::loud::fail("card copy bound before its fill was published", || format!("page {n:#x}: fill {fill:?}, reader published {published}"));
                    out.push(Err(Refusal::NotPublished));
                    continue;
                }
            }
            let (views, memory, off) = (c.views.clone(), st.cards.blocks[c.block].memory, c.off);
            st.cards.own_binds = true;
            for v in views {
                if let Err(e) = self.queue_bind(&mut st, v as usize, PAGE, memory, off, true) {
                    crate::loud::invariant("card copies: a bind of a copy was not queued", || format!("page {n:#x} at {v:#x}: {e}"));
                }
            }
            st.cards.own_binds = false;
            st.cards.by_number.get_mut(&n).expect("above").bound = true;
            st.cards.stats.entered += 1;
            out.push(Ok(()));
        }
        out
    }

    /// Copy `number` goes back to RAM: its views are bound to the page's own memory again (queued
    /// now, so a write recorded after this call lands in RAM), and its piece is retired. False: no
    /// such copy (evicted meanwhile).
    pub fn card_evict(&self, number: u64, why: Evict) -> bool {
        let _send = self.send_after();
        let mut st = self.lock_state();
        self.card_drop(&mut st, number, None, why, false)
    }

    /// Drops copy `number` (under the state lock). Its views other than `skip` (an address range
    /// whose binding the caller changes itself) are bound to the page's own memory again if the
    /// copy was bound in. `tell`: the renderer learns of it through `card_take_dropped`.
    fn card_drop(&self, st: &mut State, number: u64, skip: Option<(u64, u64)>, why: Evict, tell: bool) -> bool {
        let Some(c) = st.cards.by_number.remove(&number) else { return false };
        for v in &c.views {
            if st.cards.by_addr.get(v) == Some(&number) {
                st.cards.by_addr.remove(v);
            }
        }
        st.cards.by_backing.remove(&(c.chunk, c.chunk_off));
        if c.bound {
            // (A view in the middle of a carve, about to be entered again as a leftover, shows the
            // page still; one left bound by a lazy unview shows what it showed: the page.)
            let memory = st.chunks.get(&c.chunk).map_or(vk::DeviceMemory::null(), |k| k.memory);
            st.cards.own_binds = true;
            for &v in c.views.iter().filter(|&&v| !skip.is_some_and(|(s, e)| v >= s && v < e)) {
                if let Err(e) = self.queue_bind(st, v as usize, PAGE, memory, c.chunk_off, true) {
                    crate::loud::invariant("card copies: a bind back to RAM was not queued", || format!("page {number:#x} at {v:#x}: {e}"));
                }
            }
            st.cards.own_binds = false;
        }
        let (after, reader_after) = self.retire_point(st, c.bound);
        st.cards.retiring.push(Retire { after, reader_after, block: c.block, off: c.off });
        st.cards.stats.evicted[why as usize] += 1;
        if tell {
            st.cards.dropped.push((number, why));
        }
        true
    }

    /// The mapping rule (module note), from `queue_bind` of `[start, end)` by anyone but this module
    /// (`skip_own`: that range is the caller's to bind) and from a lazy unview (the range stays
    /// bound: bound back to RAM with the rest).
    pub(crate) fn card_mapping_change(&self, st: &mut State, start: u64, end: u64, skip_own: bool) {
        if st.cards.own_binds || st.cards.by_addr.is_empty() {
            return;
        }
        let first = start & !(PAGE - 1);
        let hit: Vec<u64> = st.cards.by_addr.range(first..end).map(|(_, &n)| n).collect();
        for n in hit {
            self.card_drop(st, n, skip_own.then_some((start, end)), Evict::Mapping, true);
        }
    }

    /// A new view of `[chunk_off, chunk_off + len)` of `chunk` at a title address: the copies of
    /// those pages are evicted (every view of a page reads the same memory).
    pub(crate) fn card_new_view(&self, st: &mut State, start: usize, len: u64, chunk: u32, chunk_off: u64) {
        if st.cards.by_backing.is_empty() || st.in_host(start, len) {
            return;
        }
        let mut k = chunk_off & !(PAGE - 1);
        while k < chunk_off + len {
            if let Some(&n) = st.cards.by_backing.get(&(chunk, k)) {
                self.card_drop(st, n, None, Evict::NewView, true);
            }
            k += PAGE;
        }
    }

    /// Pieces whose binds' flush ran and whose reader work is done go back to their blocks.
    pub(crate) fn card_reap(&self, st: &mut State, done: u64, read: u64) {
        if st.cards.retiring.is_empty() {
            return;
        }
        let (ready, wait): (Vec<Retire>, Vec<Retire>) = std::mem::take(&mut st.cards.retiring).into_iter().partition(|r| r.after <= done && r.reader_after <= read);
        st.cards.retiring = wait;
        for r in ready {
            st.cards.blocks[r.block].free.free(r.off, PAGE);
        }
    }

    pub(crate) fn card_retiring(st: &State) -> bool {
        !st.cards.retiring.is_empty()
    }

    /// Where copies `numbers` copy from and to now (None: no such copy): for the uploads after a
    /// write and the STRICT samples.
    pub fn card_locations(&self, numbers: &[u64]) -> Vec<Option<CardFill>> {
        let st = self.lock_state();
        numbers
            .iter()
            .map(|&n| {
                let c = st.cards.by_number.get(&n)?;
                Some(CardFill { number: n, src: (st.chunks.get(&c.chunk)?.buffer, c.chunk_off), dst: (st.cards.blocks[c.block].buffer, c.off) })
            })
            .collect()
    }

    /// The title addresses copy `number` serves, and whether it is bound in.
    pub fn card_views(&self, number: u64) -> Option<(Vec<u64>, bool)> {
        self.lock_state().cards.by_number.get(&number).map(|c| (c.views.clone(), c.bound))
    }

    /// The copied page shown at `addr`, if any.
    pub fn card_at(&self, addr: u64) -> Option<u64> {
        self.lock_state().cards.by_addr.get(&(addr & !(PAGE - 1))).copied()
    }

    /// The copies umem evicted itself (mapping changes) since the last call.
    pub fn card_take_dropped(&self) -> Vec<(u64, Evict)> {
        std::mem::take(&mut self.lock_state().cards.dropped)
    }

    pub fn card_stats(&self) -> CardStats {
        let st = self.lock_state();
        let bound = st.cards.by_number.values().filter(|c| c.bound).count() as u64;
        CardStats { bound, filling: st.cards.by_number.len() as u64 - bound, retiring: st.cards.retiring.len() as u64, ..st.cards.stats }
    }

    /// The page's own memory behind title address `addr` (the upload source of a copy): the
    /// chunk's buffer and the offset of `addr` in it. None: not in umem's book.
    pub fn ram_location(&self, addr: u64) -> Option<(vk::Buffer, u64)> {
        let st = self.lock_state();
        let (&ms, m) = st.maps.range(..=addr as usize).next_back().filter(|(&ms, m)| (addr as usize) < ms + m.len as usize)?;
        Some((st.chunks.get(&m.chunk)?.buffer, m.chunk_off + (addr - ms as u64)))
    }

    /// Teardown (the device idle): the copies' memory goes.
    pub(crate) fn card_teardown(&self, st: &mut State) {
        st.cards.by_number.clear();
        st.cards.retiring.clear();
        st.cards.stats.held = 0;
        for b in st.cards.blocks.drain(..) {
            unsafe { self.device.destroy_buffer(b.buffer, None) };
            crate::budget::free_memory(&self.device, b.memory);
        }
    }
}
