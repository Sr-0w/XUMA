//! Interface 5 (docs/xuma/memory-interfaces.md): one budget for all GPU-visible memory XUMA holds,
//! tagged by owner (contract C0 and PLAN.md pass D: "one central account of every RAM and VRAM
//! allocation", memory-architecture-study.md 4.7).
//!
//! * An [`Account`] names the owner; [`Accounts::charge`] books `bytes` of a memory [`Kind`] to it
//!   and gives a [`Charge`] back. A charge leaves the books when it is released ([`Charge::release`],
//!   or dropped), or, for memory GPU work may still use, when the reader timeline (interface 3: the
//!   values vkback publishes with `reader_reserve` / `reader_submitted`) passes the value given to
//!   [`Charge::release_after`] ([`Accounts::retire`]); never at once.
//! * Limits per heap come from the device (VK_EXT_memory_budget: the heap's budget less what others
//!   than us use on it) and the title's console profile (the title's own memory: [`Profile`]). A
//!   charge over a limit is a [`BudgetError`]; the caller handles it without dropping work: it
//!   evicts something it can justify and retries ([`BudgetError::retry`]), or it keeps the memory and
//!   the overrun is a rule-32 error ([`BudgetError::overrun`]). Nothing falls back to another memory
//!   kind here (pass A's placement policy, frozen, is the only one that spills).
//! * Enforcement (remediation step 4, audit P1-11): the books are the one source of limits.
//!   Whoever can make room asks them before it allocates ([`Accounts::fits_type`],
//!   [`Accounts::room`]) and evicts first (vkback's reclaimer, residency.rs: idle texture copies,
//!   whole blocks first; evicted memory retires by the reader timeline); what it evicted is noted
//!   here ([`Accounts::note_reclaim`]). An allocation that still passes a limit is the overrun
//!   above: said aloud, never a refusal that shows nothing in place of required data. A cap
//!   ([`Accounts::set_cap`]) cuts a heap's limit below the device's budget (tests, runs at a
//!   smaller budget).
//! * Every `vkAllocateMemory` of umem and vkback goes through [`allocate_memory`] and every
//!   `vkFreeMemory` through [`free_memory`] (or [`retire_memory`] where the free happens later in
//!   code that cannot name the budget). A test (`tests::every_allocation_goes_through_the_budget`)
//!   reads the sources and fails on any other call.
//! * [`Accounts::report`]: per account, held / peak / retiring and fragmentation (free bytes inside
//!   partly used chunks and blocks: umem's chunks, vkback's arena and buffer heaps,
//!   pushed with [`Accounts::note_fragments`]). vkback logs it with its stats lines.
//!
//! One [`Accounts`] per Vulkan device (a process normally has one: umem's, shared by vkback; tests
//! make several), found by the device handle. Locking: one mutex per device, never held while
//! calling Vulkan or the OS.
use crate::Kind;
use ash::vk;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

/// Who holds GPU-visible memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Account {
    /// The title's physical pages (`XMemAllocatePhysicalPages`): umem's pool chunks.
    PoolPages,
    /// Other title memory umem holds in chunks (commits suballocated from shared chunks, dedicated
    /// extents, private placeholders and external imports), by the chunk's kind.
    Chunk(Kind),
    /// Images the renderer makes from title data or for the title (arena blocks, images with memory
    /// of their own, depth twins).
    TextureCopy,
    /// Acceleration structures (their storage).
    RtStructure,
    /// Acceleration structure build inputs, scratch and instance tables (hwrt's lease heaps).
    RtScratch,
    /// Transfer buffers: CPU to GPU staging and GPU to CPU readback.
    Staging,
    /// Persistent upload rings (texture fills, byte runs, CPU uploads).
    Upload,
    /// Descriptor buffers and the tables shaders read beside them.
    Descriptor,
    /// Card-side copies of title pages the card reads steadily (umem cardcopy.rs).
    CardCopy,
    /// Anything else, named (diagnostics, presentation, probes).
    Other(&'static str),
}

impl Account {
    /// The title's own memory: what its console profile bounds.
    pub fn is_title(self) -> bool {
        matches!(self, Account::PoolPages | Account::Chunk(_))
    }
}

impl fmt::Display for Account {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Account::PoolPages => f.write_str("pool pages"),
            Account::Chunk(k) => write!(f, "chunks {}", kind_name(*k)),
            Account::TextureCopy => f.write_str("texture copies"),
            Account::RtStructure => f.write_str("RT structures"),
            Account::RtScratch => f.write_str("RT scratch"),
            Account::Staging => f.write_str("staging"),
            Account::Upload => f.write_str("upload"),
            Account::Descriptor => f.write_str("descriptors"),
            Account::CardCopy => f.write_str("card copies"),
            Account::Other(s) => f.write_str(s),
        }
    }
}

fn kind_name(k: Kind) -> &'static str {
    match k {
        Kind::Vram => "VRAM",
        Kind::GttCached => "GTT",
        Kind::GttWriteCombined => "GTT-WC",
    }
}

/// The memory kind of a Vulkan memory type: device local is VRAM, else host cached or not.
pub fn kind_of_flags(f: vk::MemoryPropertyFlags) -> Kind {
    if f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
        Kind::Vram
    } else if f.contains(vk::MemoryPropertyFlags::HOST_CACHED) {
        Kind::GttCached
    } else {
        Kind::GttWriteCombined
    }
}

/// The title's console profile: how much memory the title itself may hold (its pool pages and
/// chunks), as the console gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Profile {
    pub console: &'static str,
    pub title_bytes: u64,
}

/// Which limit a charge passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    /// The device heap's budget for us (VK_EXT_memory_budget less others' use).
    Heap { heap: u32, held: u64, limit: u64 },
    /// The console profile's title memory.
    Profile { console: &'static str, held: u64, limit: u64 },
}

/// What a charge books.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Booking {
    account: Account,
    kind: Kind,
    heap: u32,
    bytes: u64,
}

/// Bytes booked to an account. Leaves the books at [`Charge::release`], at drop, or once the reader
/// timeline passed the value given to [`Charge::release_after`].
#[must_use = "a charge dropped at once releases its bytes"]
pub struct Charge {
    books: Arc<Accounts>,
    b: Booking,
    live: bool,
}

impl Charge {
    pub fn account(&self) -> Account { self.b.account }
    pub fn kind(&self) -> Kind { self.b.kind }
    pub fn bytes(&self) -> u64 { self.b.bytes }

    /// The memory is gone now (or never reached the GPU): its bytes leave the books. Returns them.
    pub fn release(mut self) -> u64 {
        self.live = false;
        self.books.unbook(self.b);
        self.b.bytes
    }

    /// The owner let the memory go, but GPU work recorded or submitted so far may still use it: the
    /// bytes stay booked (as retiring) until the reader timeline passes `reader_after`
    /// ([`Accounts::retire`]).
    pub fn release_after(mut self, reader_after: u64) {
        self.live = false;
        self.books.retire_later(self.b, reader_after);
    }
}

impl Drop for Charge {
    fn drop(&mut self) {
        if self.live {
            self.books.unbook(self.b);
        }
    }
}

impl fmt::Debug for Charge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Charge({}, {:?}, {} B)", self.b.account, self.b.kind, self.b.bytes)
    }
}

/// A charge over a limit. The caller evicts what it can justify and calls [`Self::retry`], or keeps
/// the memory with [`Self::overrun`] (a rule-32 error). Dropping it books nothing: the caller then
/// does not make the allocation (which is only right when no work depends on it).
#[must_use = "a budget error is handled: retry after an eviction, or overrun (rule 32)"]
pub struct BudgetError {
    books: Arc<Accounts>,
    b: Booking,
    pub limit: Limit,
}

impl BudgetError {
    pub fn account(&self) -> Account { self.b.account }
    pub fn kind(&self) -> Kind { self.b.kind }
    pub fn bytes(&self) -> u64 { self.b.bytes }

    /// Charges again (after the caller freed memory).
    pub fn retry(self) -> Result<Charge, BudgetError> {
        let BudgetError { books, b, .. } = self;
        Accounts::book(&books, b)
    }

    /// Keeps the memory although it passes the limit: booked, counted as an overrun, and a rule-32
    /// error (an abort under `VKB_STRICT=1`). The work that needs the memory goes on.
    #[track_caller]
    pub fn overrun(self) -> Charge {
        let BudgetError { books, b, limit } = self;
        crate::loud::fail("budget: an allocation passes its memory limit", || format!("{} B for {} ({:?}, heap {}): {limit:?}", b.bytes, b.account, b.kind, b.heap));
        books.lock().overruns += 1;
        books.book_unchecked(b);
        Charge { books, b, live: true }
    }
}

impl fmt::Debug for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BudgetError({} B for {} ({:?}): {:?})", self.b.bytes, self.b.account, self.b.kind, self.limit)
    }
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { fmt::Debug::fmt(self, f) }
}

/// Free bytes inside partly used units (chunks, blocks) of a suballocator, as its owner counted
/// them: the memory held that cannot serve a request as large as the unit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fragments {
    /// Free bytes in partly used units.
    pub free: u64,
    /// Units partly used.
    pub partial: u32,
    /// Units held (empty, partly used and full).
    pub units: u32,
}

impl Fragments {
    /// Counts one unit of `size` bytes with `free` of them free.
    pub fn add_unit(&mut self, size: u64, free: u64) {
        self.units += 1;
        if free > 0 && free < size {
            self.free += free;
            self.partial += 1;
        }
    }

    fn merge(&mut self, o: Fragments) {
        self.free += o.free;
        self.partial += o.partial;
        self.units += o.units;
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Held {
    held: u64,
    /// Of `held`, the bytes on the card's heap (E3 S2: which accounts take VRAM).
    vram: u64,
    peak: u64,
    retiring: u64,
    count: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct Heap {
    size: u64,
    /// Bytes booked on the heap (retiring included).
    held: u64,
    /// The device's budget for the process and its usage, at the last refresh.
    device_budget: u64,
    device_usage: u64,
    /// What our books may hold: the device's budget less what others than us use, cut at `cap`.
    limit: u64,
    /// A cut of the limit below the device's budget ([`Accounts::set_cap`]).
    cap: Option<u64>,
    /// What the books held when the device last refused an allocation here, and when
    /// ([`Heap::refuse`]).
    refused: Option<(u64, std::time::Instant)>,
}

/// How long a refusal bounds the heap's limit: others' use changes, so the bound is tried again.
const REFUSAL_HOLDS: std::time::Duration = std::time::Duration::from_secs(10);

impl Heap {
    /// The limit from the device's numbers, the cap and the last refusal.
    fn set_limit(&mut self, now: std::time::Instant) {
        // Others' use: the device's usage less our books. The driver may not count all of our
        // books in its usage (imported host memory): then others' use reads as none.
        let others = self.device_usage.saturating_sub(self.held);
        self.limit = self.device_budget.saturating_sub(others).min(self.cap.unwrap_or(u64::MAX));
        match self.refused {
            Some((held, at)) if now.duration_since(at) < REFUSAL_HOLDS => self.limit = self.limit.min(held),
            _ => self.refused = None,
        }
    }

    /// The device refused memory with the books at `held`: that is the limit, whatever the
    /// driver's budget says. (Windows, AMD: the budget is a constant and the usage reads 0, so
    /// what other processes hold never shows; xr61: 1.4 GB of others, 29,242 refusals with
    /// 0.6 GB of room on the books.)
    fn refuse(&mut self, now: std::time::Instant) {
        self.refused = Some((self.held, now));
        self.limit = self.limit.min(self.held);
    }
}

struct Retiring {
    reader_after: u64,
    b: Booking,
}

#[derive(Default)]
struct Inner {
    heaps: Vec<Heap>,
    /// The heap of each kind (`charge` by kind).
    kind_heap: [u32; 3],
    /// Per memory type: (kind, heap).
    types: Vec<(Kind, u32)>,
    accounts: HashMap<Account, Held>,
    title_held: u64,
    profile: Option<Profile>,
    retiring: Vec<Retiring>,
    /// The reader timeline value last seen passed (`retire`).
    done: u64,
    /// Device memory allocated through [`allocate_memory`], by handle.
    records: HashMap<u64, Booking>,
    frags: HashMap<(&'static str, Account), Fragments>,
    overruns: u64,
    refusals: u64,
    /// What the reclaimer evicted to stay under the limits: (times, objects, bytes).
    reclaimed: (u64, u64, u64),
}

/// Where the device's limits are read (VK_EXT_memory_budget when enabled).
struct Query {
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    has_budget: bool,
}

/// The books of one device.
pub struct Accounts {
    device: u64,
    query: Option<Query>,
    inner: Mutex<Inner>,
}

impl Accounts {
    /// Books for a synthetic device: heaps of `limits` bytes (their size and budget), kinds on
    /// `kind_heap`, memory type `i` of kind and heap `types[i]`. The same books production uses,
    /// with the device's numbers given instead of read (tests, tools).
    pub fn with_limits(limits: &[u64], kind_heap: [u32; 3], types: &[(Kind, u32)]) -> Arc<Accounts> {
        let heaps = limits.iter().map(|&l| Heap { size: l, device_budget: l, limit: l, ..Default::default() }).collect();
        let inner = Inner { heaps, kind_heap, types: types.to_vec(), profile: *profile_slot(), ..Default::default() };
        Arc::new(Accounts { device: 0, query: None, inner: Mutex::new(inner) })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        crate::lockwait::lock(&self.inner).unwrap_or_else(|p| p.into_inner())
    }

    /// Books `bytes` of `kind` to `account`, or says which limit it passes.
    pub fn charge(self: &Arc<Self>, account: Account, bytes: u64, kind: Kind) -> Result<Charge, BudgetError> {
        let heap = self.lock().kind_heap[kind as usize];
        Accounts::book(self, Booking { account, kind, heap, bytes })
    }

    /// As [`Self::charge`] for memory type `ty` (its kind and heap).
    pub fn charge_type(self: &Arc<Self>, account: Account, bytes: u64, ty: u32) -> Result<Charge, BudgetError> {
        let t = self.lock().types.get(ty as usize).copied();
        let Some((kind, heap)) = t else {
            crate::loud::invariant("budget: a memory type the device does not have", || format!("type {ty}, {bytes} B for {account}"));
            return Accounts::book(self, Booking { account, kind: Kind::GttWriteCombined, heap: u32::MAX, bytes });
        };
        Accounts::book(self, Booking { account, kind, heap, bytes })
    }

    fn over(&self, st: &Inner, b: Booking) -> Option<Limit> {
        if let Some(h) = st.heaps.get(b.heap as usize) {
            if h.held + b.bytes > h.limit {
                return Some(Limit::Heap { heap: b.heap, held: h.held, limit: h.limit });
            }
        }
        if let (true, Some(p)) = (b.account.is_title(), st.profile) {
            if st.title_held + b.bytes > p.title_bytes {
                return Some(Limit::Profile { console: p.console, held: st.title_held, limit: p.title_bytes });
            }
        }
        None
    }

    fn book(books: &Arc<Accounts>, b: Booking) -> Result<Charge, BudgetError> {
        {
            let mut st = books.lock();
            if books.over(&st, b).is_none() {
                Accounts::add(&mut st, b);
                return Ok(Charge { books: books.clone(), b, live: true });
            }
        }
        // The device's numbers may be old (others' use changes): read them again before refusing.
        books.refresh_limits();
        let mut st = books.lock();
        if let Some(limit) = books.over(&st, b) {
            st.refusals += 1;
            return Err(BudgetError { books: books.clone(), b, limit });
        }
        Accounts::add(&mut st, b);
        Ok(Charge { books: books.clone(), b, live: true })
    }

    /// A failed `vkAllocateMemory` of charge `c`: the charge leaves the books, and a device out of
    /// memory bounds the heap's limit ([`Heap::refuse`]).
    fn refused(&self, c: Charge, e: vk::Result) {
        let heap = c.b.heap as usize;
        c.release();
        if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY {
            if let Some(h) = self.lock().heaps.get_mut(heap) {
                h.refuse(std::time::Instant::now());
            }
        }
    }

    fn book_unchecked(&self, b: Booking) {
        Accounts::add(&mut self.lock(), b);
    }

    fn add(st: &mut Inner, b: Booking) {
        if let Some(h) = st.heaps.get_mut(b.heap as usize) {
            h.held += b.bytes;
        }
        if b.account.is_title() {
            st.title_held += b.bytes;
        }
        let a = st.accounts.entry(b.account).or_default();
        a.held += b.bytes;
        if b.kind == Kind::Vram {
            a.vram += b.bytes;
        }
        a.count += 1;
        a.peak = a.peak.max(a.held);
    }

    fn unbook(&self, b: Booking) {
        let mut st = self.lock();
        let ok = st.accounts.get(&b.account).is_some_and(|a| a.held >= b.bytes && a.count > 0);
        if !ok {
            drop(st);
            crate::loud::invariant("budget: a release of bytes the account does not hold", || format!("{} B for {} ({:?})", b.bytes, b.account, b.kind));
            return;
        }
        let a = st.accounts.get_mut(&b.account).unwrap();
        a.held -= b.bytes;
        if b.kind == Kind::Vram {
            a.vram = a.vram.saturating_sub(b.bytes);
        }
        a.count -= 1;
        if let Some(h) = st.heaps.get_mut(b.heap as usize) {
            h.held -= b.bytes;
        }
        if b.account.is_title() {
            st.title_held -= b.bytes;
        }
    }

    fn retire_later(&self, b: Booking, reader_after: u64) {
        let mut st = self.lock();
        st.accounts.entry(b.account).or_default().retiring += b.bytes;
        st.retiring.push(Retiring { reader_after, b });
    }

    /// The reader's recorded work was submitted as `value` (`Memory::reader_seal`): charges
    /// released while its value was not known wait for it.
    pub fn seal_reader(&self, value: u64) {
        let mut st = self.lock();
        st.retiring.iter_mut().filter(|r| r.reader_after == crate::READER_OPEN).for_each(|r| r.reader_after = value);
    }

    /// The reader timeline passed `done`: charges released after GPU use up to it leave the books.
    /// Returns the bytes released.
    pub fn retire(&self, done: u64) -> u64 {
        let ready: Vec<Booking> = {
            let mut st = self.lock();
            st.done = st.done.max(done);
            if st.retiring.is_empty() {
                return 0;
            }
            // (What the timeline passed, not this caller's reading of it: with an older reading
            // than the last one reported, bytes released behind a value already passed stayed
            // booked until a later call. Conformance D13.)
            let done = st.done;
            let (ready, wait): (Vec<Retiring>, Vec<Retiring>) = std::mem::take(&mut st.retiring).into_iter().partition(|r| r.reader_after <= done);
            st.retiring = wait;
            for r in &ready {
                st.accounts.entry(r.b.account).or_default().retiring -= r.b.bytes;
            }
            ready.into_iter().map(|r| r.b).collect()
        };
        ready.into_iter().map(|b| { self.unbook(b); b.bytes }).sum()
    }

    /// Reads the device's budget and usage per heap again and sets each heap's limit: its budget
    /// less what others than our books use on it.
    pub fn refresh_limits(&self) {
        let Some(q) = &self.query else { return };
        let mut bud = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceMemoryProperties2::default();
        if q.has_budget {
            p2 = p2.push_next(&mut bud);
        }
        unsafe { q.instance.get_physical_device_memory_properties2(q.pdev, &mut p2) };
        let mp = p2.memory_properties;
        let now = std::time::Instant::now();
        let mut st = self.lock();
        for (i, h) in st.heaps.iter_mut().enumerate().take(mp.memory_heap_count as usize) {
            h.size = mp.memory_heaps[i].size;
            (h.device_budget, h.device_usage) = if q.has_budget { (bud.heap_budget[i], bud.heap_usage[i]) } else { (h.size, 0) };
            h.set_limit(now);
        }
    }

    /// Cuts the limit of `kind`'s heap at `cap` bytes (None: the device's budget alone again).
    /// A user-space cut, as a run at a smaller budget or a test needs; the device's own budget
    /// still bounds it.
    pub fn set_cap(&self, kind: Kind, cap: Option<u64>) {
        {
            let mut st = self.lock();
            let heap = st.kind_heap[kind as usize] as usize;
            let Some(h) = st.heaps.get_mut(heap) else { return };
            h.cap = cap;
            // (Books without a device behind them have no budget to read again.)
            if self.query.is_none() {
                h.limit = cap.map_or(h.device_budget, |c| c.min(h.device_budget));
            }
        }
        self.refresh_limits();
    }

    /// Bytes the heap of `kind` may still take (negative: over its limit), by the limits as last
    /// read.
    pub fn room(&self, kind: Kind) -> i64 {
        let st = self.lock();
        st.heaps.get(st.kind_heap[kind as usize] as usize).map_or(i64::MAX, |h| h.limit as i64 - h.held as i64)
    }

    /// Bytes booked on the heap of `kind` (retiring included).
    pub fn held_on(&self, kind: Kind) -> u64 {
        let st = self.lock();
        st.heaps.get(st.kind_heap[kind as usize] as usize).map_or(0, |h| h.held)
    }

    /// The kind of memory type `ty` (None: the device has no such type).
    pub fn kind_of_type(&self, ty: u32) -> Option<Kind> {
        self.lock().types.get(ty as usize).map(|t| t.0)
    }

    /// Whether `bytes` more of memory type `ty` stay within its heap's limit (the device's
    /// numbers read again before a no). Nothing is booked.
    pub fn fits_type(&self, bytes: u64, ty: u32) -> bool {
        let fits = |st: &Inner| match st.types.get(ty as usize).and_then(|t| st.heaps.get(t.1 as usize)) {
            Some(h) => h.held + bytes <= h.limit,
            None => true,
        };
        if fits(&self.lock()) {
            return true;
        }
        self.refresh_limits();
        fits(&self.lock())
    }

    /// The reclaimer evicted `objects` objects of `bytes` bytes to stay under a limit (their
    /// memory leaves the books when it is freed, by the reader timeline).
    pub fn note_reclaim(&self, objects: u64, bytes: u64) {
        let mut st = self.lock();
        st.reclaimed = (st.reclaimed.0 + 1, st.reclaimed.1 + objects, st.reclaimed.2 + bytes);
    }

    /// Sets the console profile these books check (normally from [`set_console_profile`]).
    pub fn set_profile(&self, p: Option<Profile>) {
        self.lock().profile = p;
    }

    /// The latest fragmentation of `account`'s units in suballocator `source` (replaces the last).
    pub fn note_fragments(&self, source: &'static str, account: Account, f: Fragments) {
        self.lock().frags.insert((source, account), f);
    }

    /// The charge of device memory `mem` is kept by handle until [`free_memory`] or [`retire_memory`].
    fn record(&self, mem: vk::DeviceMemory, mut c: Charge) {
        c.live = false;
        let b = c.b;
        drop(c);
        if self.lock().records.insert(vk::Handle::as_raw(mem), b).is_some() {
            crate::loud::invariant("budget: device memory booked twice", || format!("memory {:#x}", vk::Handle::as_raw(mem)));
        }
    }

    fn take_record(&self, mem: vk::DeviceMemory) -> Option<Booking> {
        self.lock().records.remove(&vk::Handle::as_raw(mem))
    }

    /// Per account held / peak / retiring / fragmentation, per heap held and limits.
    pub fn report(&self) -> Report {
        let st = self.lock();
        let mut frag: HashMap<Account, Fragments> = HashMap::new();
        for (&(_, a), &f) in &st.frags {
            frag.entry(a).or_default().merge(f);
        }
        let mut names: Vec<Account> = st.accounts.iter().filter(|(_, h)| h.peak > 0).map(|(&a, _)| a).collect();
        names.extend(frag.keys().filter(|a| !st.accounts.get(a).is_some_and(|h| h.peak > 0)));
        let mut accounts: Vec<AccountReport> = names
            .into_iter()
            .map(|account| {
                let h = st.accounts.get(&account).copied().unwrap_or_default();
                AccountReport { account, held: h.held, vram: h.vram, peak: h.peak, retiring: h.retiring, count: h.count, frag: frag.get(&account).copied().unwrap_or_default() }
            })
            .collect();
        accounts.sort_by(|a, b| b.held.cmp(&a.held).then_with(|| a.account.to_string().cmp(&b.account.to_string())));
        Report {
            heaps: st.heaps.iter().map(|h| HeapReport { size: h.size, held: h.held, limit: h.limit, device_budget: h.device_budget, device_usage: h.device_usage }).collect(),
            title: st.profile.map(|p| (p.console, st.title_held, p.title_bytes)),
            accounts,
            overruns: st.overruns,
            refusals: st.refusals,
            reclaimed: st.reclaimed,
            retiring: st.retiring.len(),
            done: st.done,
        }
    }

    /// Bytes `account` holds now (retiring included).
    pub fn held(&self, account: Account) -> u64 {
        self.lock().accounts.get(&account).map_or(0, |h| h.held)
    }

    /// Device memory objects booked and not freed yet.
    pub fn live_records(&self) -> usize {
        self.lock().records.len()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HeapReport {
    pub size: u64,
    pub held: u64,
    pub limit: u64,
    pub device_budget: u64,
    pub device_usage: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct AccountReport {
    pub account: Account,
    pub held: u64,
    /// Of `held`, the bytes on the card's heap.
    pub vram: u64,
    pub peak: u64,
    pub retiring: u64,
    pub count: u64,
    pub frag: Fragments,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub heaps: Vec<HeapReport>,
    /// (console, title bytes held, its limit).
    pub title: Option<(&'static str, u64, u64)>,
    pub accounts: Vec<AccountReport>,
    pub overruns: u64,
    pub refusals: u64,
    /// What the reclaimer evicted: (times, objects, bytes).
    pub reclaimed: (u64, u64, u64),
    /// Charges waiting for the reader timeline.
    pub retiring: usize,
    pub done: u64,
}

impl Report {
    pub fn account(&self, a: Account) -> Option<&AccountReport> {
        self.accounts.iter().find(|r| r.account == a)
    }
}

impl fmt::Display for Report {
    /// One line: `heap 0 held/limit MB (device budget, usage); title ...; <account> held (peak,
    /// retiring, count, fragmentation) ...; overruns, refusals`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mb = |b: u64| b >> 20;
        let heaps: Vec<String> = self
            .heaps
            .iter()
            .enumerate()
            .filter(|(_, h)| h.held > 0)
            .map(|(i, h)| format!("heap {i} {}/{} MB (device budget {} MB, usage {} MB)", mb(h.held), mb(h.limit), mb(h.device_budget), mb(h.device_usage)))
            .collect();
        write!(f, "budget: {}", if heaps.is_empty() { "nothing held".into() } else { heaps.join(", ") })?;
        if let Some((console, held, limit)) = self.title {
            write!(f, "; title {}/{} MB ({console})", mb(held), mb(limit))?;
        }
        for a in &self.accounts {
            write!(f, "; {} {} MB (VRAM {}, peak {}, retiring {}, {} objects", a.account, mb(a.held), mb(a.vram), mb(a.peak), mb(a.retiring), a.count)?;
            if a.frag.units > 0 {
                write!(f, "; {} MB free in {} of {} partly used units", mb(a.frag.free), a.frag.partial, a.frag.units)?;
            }
            f.write_str(")")?;
        }
        write!(f, "; overruns {}, refused {}, reclaimed {} objects ({} MB) in {} reclaims, waiting for the GPU {}", self.overruns, self.refusals, self.reclaimed.1, mb(self.reclaimed.2), self.reclaimed.0, self.retiring)
    }
}

// --- The process's books: one per device ---------------------------------------------------------

struct Registry {
    books: Vec<Arc<Accounts>>,
    /// umem's device (the renderer's): [`charge`], [`report`] use it.
    primary: Option<u64>,
}

fn registry() -> MutexGuard<'static, Registry> {
    static R: Mutex<Registry> = Mutex::new(Registry { books: Vec::new(), primary: None });
    crate::lockwait::lock(&R).unwrap_or_else(|p| p.into_inner())
}

fn profile_slot() -> MutexGuard<'static, Option<Profile>> {
    static P: Mutex<Option<Profile>> = Mutex::new(None);
    crate::lockwait::lock(&P).unwrap_or_else(|p| p.into_inner())
}

/// The books of `device`, made at its first registration (later ones return the same books).
/// `primary`: the renderer's device (umem's), the one [`charge`] and [`report`] use.
pub fn register_device(instance: &ash::Instance, pdev: vk::PhysicalDevice, device: &ash::Device, has_budget: bool, primary: bool) -> Arc<Accounts> {
    let raw = vk::Handle::as_raw(device.handle());
    let mut r = registry();
    if let Some(b) = r.books.iter().find(|b| b.device == raw) {
        let b = b.clone();
        if primary {
            r.primary = Some(raw);
        }
        return b;
    }
    let mp = unsafe { instance.get_physical_device_memory_properties(pdev) };
    let types: Vec<(Kind, u32)> = (0..mp.memory_type_count as usize).map(|i| (kind_of_flags(mp.memory_types[i].property_flags), mp.memory_types[i].heap_index)).collect();
    let mut kind_heap = [0u32; 3];
    for k in Kind::ALL {
        if let Some(&(_, h)) = types.iter().find(|t| t.0 == k) {
            kind_heap[k as usize] = h;
        }
    }
    let heaps = (0..mp.memory_heap_count as usize).map(|i| Heap { size: mp.memory_heaps[i].size, device_budget: mp.memory_heaps[i].size, limit: mp.memory_heaps[i].size, ..Default::default() }).collect();
    let inner = Inner { heaps, kind_heap, types, profile: *profile_slot(), ..Default::default() };
    let b = Arc::new(Accounts { device: raw, query: Some(Query { instance: instance.clone(), pdev, has_budget }), inner: Mutex::new(inner) });
    b.refresh_limits();
    r.books.push(b.clone());
    if primary || r.primary.is_none() {
        r.primary = Some(raw);
    }
    b
}

/// The device is about to be destroyed: its books go (every allocation on it is freed by then).
pub fn unregister_device(device: vk::Device) {
    let raw = vk::Handle::as_raw(device);
    let mut r = registry();
    r.books.retain(|b| b.device != raw);
    if r.primary == Some(raw) {
        r.primary = None;
    }
}

/// The books of `device`, if it registered.
pub fn for_device(device: vk::Device) -> Option<Arc<Accounts>> {
    let raw = vk::Handle::as_raw(device);
    registry().books.iter().find(|b| b.device == raw).cloned()
}

/// The renderer's books (umem's device), if one registered.
pub fn primary() -> Option<Arc<Accounts>> {
    let r = registry();
    r.primary.and_then(|p| r.books.iter().find(|b| b.device == p).cloned())
}

/// Books with no device behind them, for charges made before any device registered (each one is
/// also an invariant error): the bytes are still counted.
fn unregistered() -> Arc<Accounts> {
    static U: std::sync::OnceLock<Arc<Accounts>> = std::sync::OnceLock::new();
    U.get_or_init(|| Accounts::with_limits(&[u64::MAX], [0; 3], &[])).clone()
}

fn books_of(device: vk::Device) -> Arc<Accounts> {
    for_device(device).unwrap_or_else(|| {
        crate::loud::invariant("budget: GPU memory on a device the budget does not know", || format!("device {:#x}", vk::Handle::as_raw(device)));
        unregistered()
    })
}

/// [`Accounts::charge`] on the renderer's books.
pub fn charge(account: Account, bytes: u64, kind: Kind) -> Result<Charge, BudgetError> {
    let b = primary().unwrap_or_else(|| {
        crate::loud::invariant("budget: a charge before the renderer's device registered", || format!("{bytes} B for {account}"));
        unregistered()
    });
    b.charge(account, bytes, kind)
}

/// The console profile every device's books check (set before the title starts).
pub fn set_console_profile(console: &'static str, title_bytes: u64) {
    let p = Some(Profile { console, title_bytes });
    *profile_slot() = p;
    for b in registry().books.iter() {
        b.set_profile(p);
    }
}

/// Whether allocations carry a priority (`VK_EXT_memory_priority` enabled with its feature).
pub(crate) static MEMORY_PRIORITY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The residency priority of an account's memory (larp City's tiers, `larp-audit.md`): what the
/// card reads every frame and cannot rebuild first, transfer memory last. None: the title's own
/// memory (imported host pages and chunks keep the driver's default).
pub fn priority(account: Account) -> Option<f32> {
    match account {
        Account::Descriptor => Some(1.0),
        Account::RtStructure => Some(0.9),
        Account::TextureCopy => Some(0.7),
        // Below the renderer's images and targets: a copy evicted reads RAM, slower and never wrong.
        Account::CardCopy => Some(0.65),
        Account::RtScratch => Some(0.6),
        Account::Upload => Some(0.4),
        Account::Staging => Some(0.2),
        Account::Other(_) => Some(0.5),
        Account::PoolPages | Account::Chunk(_) => None,
    }
}

/// `vkAllocateMemory` with the account's priority chained in front of `info`'s own chain.
fn allocate_with_priority(device: &ash::Device, info: &vk::MemoryAllocateInfo<'_>, account: Account) -> ash::prelude::VkResult<vk::DeviceMemory> {
    match priority(account).filter(|_| MEMORY_PRIORITY.load(std::sync::atomic::Ordering::Relaxed)) {
        Some(p) => {
            let mut prio = vk::MemoryPriorityAllocateInfoEXT::default().priority(p);
            prio.p_next = info.p_next;
            let mut chained = *info;
            chained.p_next = (&prio as *const vk::MemoryPriorityAllocateInfoEXT).cast();
            // SAFETY: `prio` and the rest of `info`'s chain outlive the call.
            unsafe { device.allocate_memory(&chained, None) }
        }
        None => unsafe { device.allocate_memory(info, None) },
    }
}

/// `vkAllocateMemory`, booked to `account` first. The callers of this wrapper cannot evict, so a
/// charge over a limit keeps the memory as an overrun (rule 32, [`BudgetError::overrun`]); a failed
/// allocation releases its charge (the memory never existed).
#[track_caller]
pub fn allocate_memory(device: &ash::Device, info: &vk::MemoryAllocateInfo<'_>, account: Account) -> ash::prelude::VkResult<vk::DeviceMemory> {
    let books = books_of(device.handle());
    let c = match books.charge_type(account, info.allocation_size, info.memory_type_index) {
        Ok(c) => c,
        Err(e) => e.overrun(),
    };
    match allocate_with_priority(device, info, account) {
        Ok(m) => {
            books.record(m, c);
            Ok(m)
        }
        Err(e) => {
            books.refused(c, e);
            Err(e)
        }
    }
}

/// `vkAllocateMemory` for memory no work needs yet (a block made ahead of its first use): made only
/// within the limits as the books read them when it is made. Over a limit it is not made and books
/// nothing (`Ok(None)`): a prediction never passes a limit and never evicts. The allocation that a
/// piece of work does need goes through the caller's reclaimer and [`allocate_memory`].
#[track_caller]
pub fn allocate_memory_within(device: &ash::Device, info: &vk::MemoryAllocateInfo<'_>, account: Account) -> ash::prelude::VkResult<Option<vk::DeviceMemory>> {
    let books = books_of(device.handle());
    let Ok(c) = books.charge_type(account, info.allocation_size, info.memory_type_index) else {
        // (The BudgetError dropped: nothing booked, nothing made.)
        return Ok(None);
    };
    match allocate_with_priority(device, info, account) {
        Ok(m) => {
            books.record(m, c);
            Ok(Some(m))
        }
        Err(e) => {
            books.refused(c, e);
            Err(e)
        }
    }
}

/// `vkFreeMemory` (the GPU no longer uses the memory: Vulkan's own rule), and its booking leaves the
/// books. Memory the budget never booked is an invariant error (it is freed all the same).
#[track_caller]
pub fn free_memory(device: &ash::Device, mem: vk::DeviceMemory) {
    if mem == vk::DeviceMemory::null() {
        return;
    }
    let books = books_of(device.handle());
    match books.take_record(mem) {
        Some(b) => books.unbook(b),
        None => {
            crate::loud::invariant("budget: device memory freed that the budget never booked", || format!("memory {:#x}", vk::Handle::as_raw(mem)));
        }
    }
    unsafe { device.free_memory(mem, None) };
}

/// Memory whose `vkFreeMemory` happens later, in code that frees it once the GPU passed
/// `reader_after` on the reader timeline (umem's buried chunks): its booking retires with it.
#[track_caller]
pub fn retire_memory(device: vk::Device, mem: vk::DeviceMemory, reader_after: u64) {
    if mem == vk::DeviceMemory::null() {
        return;
    }
    let books = books_of(device);
    match books.take_record(mem) {
        Some(b) => books.retire_later(b, reader_after),
        None => {
            crate::loud::invariant("budget: device memory retired that the budget never booked", || format!("memory {:#x}", vk::Handle::as_raw(mem)));
        }
    }
}

/// The reader timeline of `device` passed `done` ([`Accounts::retire`]).
pub fn retire(device: vk::Device, done: u64) -> u64 {
    for_device(device).map_or(0, |b| b.retire(done))
}

/// The renderer's report as one line (limits read again first), or None before a device registered.
pub fn report_line() -> Option<String> {
    let b = primary()?;
    b.refresh_limits();
    Some(b.report().to_string())
}

/// The check behind "every allocation site reports to the budget" (umem's and vkback's tests): the
/// raw `.allocate_memory(` / `.free_memory(` calls in the `.rs` files under `dir` (budget.rs and budget/ aside;
/// a line naming `budget::` is the wrapper), listed when a file has more or fewer of them than
/// `allowed` (`(file name, call, count)`) says.
#[doc(hidden)]
pub fn unbooked_calls(dir: &std::path::Path, allowed: &[(&str, &str, usize)]) -> Vec<String> {
    let mut out = vec![];
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            out.push(format!("{}: not readable", d.display()));
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                // The budget module itself (its tests name the calls they look for).
                if p.file_name().is_none_or(|n| n != "budget") {
                    stack.push(p);
                }
                continue;
            }
            if p.extension().is_none_or(|x| x != "rs") || p.file_name().is_some_and(|n| n == "budget.rs") {
                continue;
            }
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            let Ok(text) = std::fs::read_to_string(&p) else {
                out.push(format!("{}: not readable", p.display()));
                continue;
            };
            for call in [".allocate_memory(", ".free_memory("] {
                let lines: Vec<String> = text
                    .lines()
                    .enumerate()
                    .filter(|(_, l)| l.contains(call) && !l.contains("budget::") && !l.trim_start().starts_with("//"))
                    .map(|(i, l)| format!("{}:{}: {}", p.display(), i + 1, l.trim()))
                    .collect();
                let ok = allowed.iter().find(|a| a.0 == name && a.1 == call).map_or(0, |a| a.2);
                if lines.len() != ok {
                    out.push(format!("{name}: {} raw {call} calls, {ok} allowed", lines.len()));
                    out.extend(lines);
                }
            }
        }
    }
    out
}

// --- umem's own sources ------------------------------------------------------------------------

impl crate::Memory {
    /// A chunk's memory is buried (`binds::bury`): its booking retires once the reader passed what
    /// was recorded so far, or now if the reader already passed it (or none is registered: nothing
    /// records against umem's memory then).
    pub(crate) fn budget_bury(&self, memory: vk::DeviceMemory) {
        let after = if self.order.can_reap_now(&self.device) { 0 } else { self.order_reader_reserved() };
        retire_memory(self.device.handle(), memory, after);
        if after == 0 {
            if let Some(b) = for_device(self.device.handle()) {
                b.retire(0);
            }
        }
    }

    /// Pushes the fragmentation of umem's chunks (by account) to the books.
    pub fn note_budget_fragments(&self) {
        let Some(books) = for_device(self.device.handle()) else { return };
        let mut by: HashMap<Account, Fragments> = HashMap::new();
        {
            let st = crate::lockwait::lock(&self.state).unwrap();
            for c in st.chunks.values() {
                by.entry(c.account).or_default().add_unit(c.size, c.free.free_bytes());
            }
        }
        for (a, f) in by {
            books.note_fragments("umem chunks", a, f);
        }
    }
}

#[cfg(test)]
mod tests;
