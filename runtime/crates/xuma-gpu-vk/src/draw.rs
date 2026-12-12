//! The draw state of a title list, for vkback: what the title set that decides which descriptor
//! slots a draw, dispatch or indirect execution reads (pipeline, descriptor heaps, root
//! arguments, topology). At each such call the slots its shaders read through their tables go to
//! vkback with the call (`record::slot`), as the title's words at that point; vkback runs the
//! work itself. (The D3D12 path that bound all of this on a host list went on 2026-11-29.)

use std::sync::atomic::{AtomicU64, Ordering};

use xuma_vkshader::RootType;
#[cfg(feature = "translate")]
use xuma_vkshader::{ResourceType, UsedResource};

use crate::object::This;
use crate::pipeline::host::HostPipeline;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view (its address goes to vkback with the call; no slot read follows from it).
    View,
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

/// The console's own topology for rectangle lists.
const RECTANGLES: u32 = 17;

/// A table of more slots than this is not read: a sanity bound on the slot count a shader's
/// constant offset or root-indexed views make (2^18, the dynamic slots the D3D12 path had for
/// such tables; no table of the title comes near it).
const TABLE_MOST: u32 = 1 << 18;

/// Draws (and mesh dispatches, indirect draws) that read their slots, so far.
static DRAWN: AtomicU64 = AtomicU64::new(0);
/// Dispatches (and indirect dispatches) that read their slots, so far.
static DISPATCHED: AtomicU64 = AtomicU64::new(0);
/// Draws and dispatches that read no slots (no pipeline yet, another kind of pipeline, the
/// structure builder resting) since [`take_dropped`].
static DROPPED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

pub(crate) fn dispatched() -> u64 {
    DISPATCHED.load(Ordering::Relaxed)
}



/// A hash for addresses of ours: the bits that tell them apart, spread (the table it serves is
/// asked at every draw).
#[derive(Default)]
struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
}

/// A table a list read, for the dedupe of repeated table reads ([`State::reads`]).
struct FreshTable {
    /// No entry acts on a depth twin: a repeat may be left out.
    twin_free: bool,
    /// The list's epoch ([`State::changed`]) when it was read.
    epoch: u64,
}

/// What one title list has set.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    /// The title's primitive topology.
    topology: u32,
    /// Tables read in this recording: (table, slot count, contents).
    fresh_tables: std::collections::HashMap<(u64, u32, u64), FreshTable, std::hash::BuildHasherDefault<AddressHash>>,
    /// Another number each time something changes in the recording that a repeated table read
    /// depends on (a barrier, a copy, a pipeline sync: [`State::changed`]); the dedupe in
    /// [`State::reads`] leaves out a table only when it was read at the same epoch.
    epoch: u64,
    /// Buffers of [`State::reads`], kept from draw to draw and list to list (vk409, ETW: their
    /// allocation, growth and the roots' deep copy were a quarter of `bind` on the title's
    /// threads): the bound tables' addresses, the reads, the reads left out.
    table_buf: Vec<Option<u64>>,
    out_buf: Vec<u64>,
    left_buf: Vec<u64>,
    /// The last draw's sent reads: (list, sends counted after it), when all of them were
    /// dedupable (`record::draw_unchanged`), with their handles and words, compared exactly.
    last_reads: Option<(u64, u64)>,
    last_words: Vec<(u64, [u32; 3])>,
    now_words: Vec<(u64, [u32; 3])>,
    /// `XUMA_RANGE_STUDY=1` (pass B v2 step 2's measure): the ranges this list sent, by (first
    /// slot, count), with their words' hash.
    range_seen: std::collections::HashMap<(u64, u32), u64, std::hash::BuildHasherDefault<AddressHash>>,
}

impl State {
    pub(crate) fn reset(&mut self, pipeline: This) {
        // A new recording: its state, with the allocations of the last kept.
        let mut fresh = std::mem::take(&mut self.fresh_tables);
        fresh.clear();
        let (t, o, l) = (std::mem::take(&mut self.table_buf), std::mem::take(&mut self.out_buf), std::mem::take(&mut self.left_buf));
        *self = State::default();
        (self.fresh_tables, self.table_buf, self.out_buf, self.left_buf) = (fresh, t, o, l);
        self.pipeline = pipeline as usize;
    }

    /// The title's topology (rectangles decide which draws read their slots).
    pub(crate) fn set_topology(&mut self, topology: u32) {
        self.topology = topology;
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        self.pipeline = pipeline as usize;
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    pub(crate) fn set_table(&mut self, compute: bool, slot: u32, handle: u64) {
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64) {
        let _ = address;
        set(self.roots(compute), slot, Root::View);
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table outside the bound heaps"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // A value the translation computes itself: no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "a shader reads a root argument the title did not set"
                );
                0
            }
        }
    }

}

/// Pass B item 4: table reads of calls not sent because the shaders read the view directly and
/// the renderer does nothing at the read (`descriptor::read_is_sent`); for the frame line.
pub(crate) static READS_NOT_SENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl State {
    /// Something a repeated table read depends on changed (a barrier, a copy, a sync).
    pub(crate) fn changed(&mut self) {
        self.epoch += 1;
    }

    /// The slot reads of the tables the shaders of `p` read go to vkback (`record::slot`), as
    /// the title's words now; repeated tables are left out (`record::slot_left_out`).
    fn bind(&mut self, p: &HostPipeline, compute: bool) {
        // The new render core reads no slot reads (`xuma_render`).
        if crate::xuma_render() {
            return;
        }
        self.reads(p, compute);
        let (reads, left_out) = (std::mem::take(&mut self.out_buf), std::mem::take(&mut self.left_buf));
        // The same reads as the last draw's, with nothing sent since: all repeats (vk409: 1.36
        // billion reads a run left out one by one by the dedupe, 82 % of them).
        #[cfg(all(windows, feature = "vklive"))]
        let at = crate::record::draw_unchanged();
        #[cfg(all(windows, feature = "vklive"))]
        if let Some((list, sent)) = at {
            let mut now = std::mem::take(&mut self.now_words);
            now.clear();
            let mut dedupable = true;
            for &handle in &reads {
                // SAFETY: a descriptor slot in a title heap (`reads` checks).
                let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                dedupable &= words[0] != crate::descriptor::view_tag() || crate::descriptor::slot_dedupable(words);
                now.push((handle, words));
            }
            let same = dedupable && !reads.is_empty() && self.last_reads == Some((list, sent)) && now == self.last_words;
            if same {
                self.now_words = now;
                crate::record::DRAWS_LEFT_OUT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::record::DRAWS_LEFT_OUT[1].fetch_add(reads.len() as u64, std::sync::atomic::Ordering::Relaxed);
                crate::record::DEDUPED_READS.fetch_add(reads.len() as u64, std::sync::atomic::Ordering::Relaxed);
                for &handle in &left_out {
                    // SAFETY: as above.
                    let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
                    crate::record::slot_left_out(handle, words);
                }
                (self.out_buf, self.left_buf) = (reads, left_out);
                return;
            }
            self.last_reads = dedupable.then_some((list, 0));
            // (The words compared next time: these.)
            self.now_words = std::mem::replace(&mut self.last_words, now);
        }
        if range_study() {
            self.range_study(&reads);
        }
        for &handle in &reads {
            // SAFETY: a descriptor slot in a title heap (`reads` checks).
            let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            // Pass B item 4: a view the shaders read from the record alone, at whose read the
            // renderer has nothing to do, is not sent (`descriptor::read_is_sent`).
            #[cfg(all(windows, feature = "vklive"))]
            if !crate::descriptor::read_is_sent(words) {
                READS_NOT_SENT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                continue;
            }
            crate::record::slot(handle, words);
        }
        for &handle in &left_out {
            // SAFETY: as above.
            let words = unsafe { (handle as *const [u32; 3]).read_unaligned() };
            crate::record::slot_left_out(handle, words);
        }
        // What a next draw with the same reads compares against: the sends after these.
        #[cfg(all(windows, feature = "vklive"))]
        if let (Some(last), Some((_, sent))) = (self.last_reads.as_mut(), crate::record::draw_unchanged()) {
            last.1 = sent;
        }
        (self.out_buf, self.left_buf) = (reads, left_out);
    }

    /// Standalone: the slot handles a draw's shaders read through tables, as `tables` reads them:
    /// each used entry of a title table; the whole range of a constant-buffer table (made afresh
    /// on the host), with the entries picked by index; the entries host words take the address
    /// of (`USER_VIEW_ADDRESS`).
    /// `seen`: the list's epoch; a constant-buffer table this list read before with the same
    /// contents since its last change is left out (as `tables` makes it once, `fresh_tables`).
    #[cfg(feature = "vklive")]
    fn reads(&mut self, p: &HostPipeline, compute: bool) {
        let seen = Some(self.epoch);
        let mut out = std::mem::take(&mut self.out_buf);
        out.clear();
        // The entries of repeated tables left out (`seen`): counted, and checked in the dedupe's
        // check mode (`record::slot_left_out`).
        let mut left_out = std::mem::take(&mut self.left_buf);
        left_out.clear();
        // The bound tables' addresses only (before: the roots cloned whole, root constants
        // included, at every draw).
        let mut tables_at = std::mem::take(&mut self.table_buf);
        tables_at.clear();
        tables_at.extend(self.roots_ref(compute).iter().map(|r| match r {
            Root::Table(table) => Some(*table),
            _ => None,
        }));
        let table_of = |slot: u8| tables_at.get(usize::from(slot)).copied().flatten();
        // What the pipeline's stages read, worked out once per pipeline (`ReadPlan`; vk409: the
        // walk of every stage's resources at every draw was most of `bind`'s own time).
        let plan = p.read_plan.get_or_init(|| ReadPlan::of(p));
        for item in &plan.0 {
            match item {
                &PlanItem::Direct { slot, offset } => {
                    if let Some(table) = table_of(slot) {
                        out.push(table + u64::from(offset));
                    }
                }
                PlanItem::Constants { slot, used, indexed } => {
                    let Some(table) = table_of(*slot) else { continue };
                    let selected = indexed
                        .iter()
                        .map(|index| {
                            let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                            index.byte_offset.wrapping_add(constant << index.shift) / 32
                        })
                        .max();
                    let n = used.iter().copied().chain(selected).max().unwrap_or(0) + 1;
                    if n > TABLE_MOST {
                        continue;
                    }
                    if let Some(epoch) = seen {
                        let mut h = RecordHash::default();
                        for k in 0..n {
                            // SAFETY: a descriptor slot in title memory.
                            h.add(unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() });
                        }
                        let key = (table, n, h.0);
                        // (`twin_free`: no entry acts on a depth twin, so a repeat may be left out, as
                        // the slot-read dedupe does, `record::slot`.)
                        if self.fresh_tables.get(&key).is_some_and(|f| f.epoch == epoch && f.twin_free) {
                            left_out.extend((0..n).map(|k| table + u64::from(k) * 32));
                            continue;
                        }
                        let twin_free = (0..n).all(|k| {
                            // SAFETY: as above.
                            let w = unsafe { ((table + u64::from(k) * 32) as *const [u32; 3]).read_unaligned() };
                            w[0] != crate::descriptor::view_tag() || crate::descriptor::slot_dedupable(w)
                        });
                        self.fresh_tables.insert(key, FreshTable { twin_free, epoch });
                    }
                    out.extend((0..n).map(|k| table + u64::from(k) * 32));
                }
                &PlanItem::User { slot, dword } => {
                    if let Some(table) = table_of(slot) {
                        out.push(table + u64::from(dword) * 4);
                    }
                }
            }
        }
        // Only slots of the title's heaps.
        out.retain(|&h| self.heap_of(h).is_some());
        left_out.retain(|&h| self.heap_of(h).is_some());
        (self.out_buf, self.left_buf, self.table_buf) = (out, left_out, tables_at);
    }

    /// A draw (`mesh` false) or mesh dispatch: its slot reads, if the bound pipeline is one of
    /// that kind. False if it reads none.
    fn prepare_for(&mut self, mesh: bool) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "a draw or mesh dispatch with another kind of pipeline");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("a rectangle pipeline drawn with another topology");
        }
        self.bind(p, false);
        true
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    pub(crate) fn draw(&mut self) {
        // Render mode: no slot reads, so no draw read or dropped here (`xuma_render`).
        if crate::xuma_render() {
            return;
        }
        if self.prepare_for(false) {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn draw_indexed(&mut self) {
        if crate::xuma_render() {
            return;
        }
        // Indexed rectangles are drawn by the rectangle geometry stage alone: without it, the
        // draw reads no slots.
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("indexed rectangles without the rectangle stage: no slot reads");
        }
        if !lost && self.prepare_for(false) {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(crate) fn dispatch(&mut self) {
        if crate::xuma_render() {
            return;
        }
        // The ray-tracing structure builder's dispatches read no slots here (`pipeline::of_builder`).
        if crate::pipeline::is_builder(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            if self.pipeline == 0 {
                once!("a dispatch without a pipeline: no slot reads");
            } else if crate::pipeline::host_pipeline_failed(self.pipeline as This) {
                once!(pipeline = format_args!("{:#x}", self.pipeline), "a dispatch whose pipeline failed to translate: no slot reads");
            }
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        };
        if !p.compute {
            once!("a dispatch with a graphics pipeline");
            return;
        }
        self.bind(p, true);
        DISPATCHED.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn dispatch_mesh(&mut self) {
        if crate::xuma_render() {
            return;
        }
        if self.prepare_for(true) {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        } else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// An indirect execution of `kind` (`list::execute_indirect`): its slot reads, if the bound
    /// pipeline is one of that kind. False if it reads none.
    pub(crate) fn execute_indirect(&mut self, kind: u32) -> bool {
        if crate::pipeline::is_builder(self.pipeline as This) {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256 indirect draws a frame, makes
        // their corners from the vertex number) are completed by the pipeline's geometry stage.
        // In a pipeline without that stage, a rectangle with no per-vertex inputs still reads its
        // slots; one with vertex buffers does not.
        let made_rects = !p.rects && kind == DRAW && self.topology == RECTANGLES && !p.per_vertex;
        let matches_kind = match kind {
            DRAW | INDEXED => (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh,
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            return false;
        }
        self.bind(p, kind == DISPATCH);
        if kind == DISPATCH {
            DISPATCHED.fetch_add(1, Ordering::Relaxed);
        } else {
            DRAWN.fetch_add(1, Ordering::Relaxed);
        }
        true
    }
}


/// A few things, up to `N` of them without memory of the heap: the root slots of the
/// constant-buffer tables a stage reads.
#[cfg(feature = "translate")]
struct Few<T, const N: usize> {
    few: [T; N],
    len: usize,
    /// All of them, if they are more.
    many: Vec<T>,
}

#[cfg(feature = "translate")]
impl<T: Copy + Default, const N: usize> Default for Few<T, N> {
    fn default() -> Self {
        Few { few: [T::default(); N], len: 0, many: Vec::new() }
    }
}

#[cfg(feature = "translate")]
impl<T: Copy, const N: usize> Few<T, N> {
    fn push(&mut self, what: T) {
        if self.many.is_empty() && self.len < N {
            self.few[self.len] = what;
            self.len += 1;
        } else {
            if self.many.is_empty() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(what);
        }
    }
}

#[cfg(feature = "translate")]
impl<T, const N: usize> std::ops::Deref for Few<T, N> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        if self.many.is_empty() { &self.few[..self.len] } else { &self.many }
    }
}

#[cfg(feature = "translate")]
impl<T, const N: usize> std::ops::DerefMut for Few<T, N> {
    fn deref_mut(&mut self) -> &mut [T] {
        if self.many.is_empty() { &mut self.few[..self.len] } else { &mut self.many }
    }
}

/// A hash of records' words: 64 bits, two multiplications a record. (The
/// standard library's took 3 % of the recording threads' time.)
#[derive(Default)]
struct RecordHash(u64);

impl RecordHash {
    fn add(&mut self, [a, b, c]: [u32; 3]) {
        let fold = |x: u64, y: u64| {
            let p = u128::from(x) * u128::from(y);
            p as u64 ^ (p >> 64) as u64
        };
        let words = u64::from(a) << 32 | u64::from(b);
        let first = fold(self.0 ^ words ^ 0x2d35_8dcc_aa6c_78a5, 0x8bb8_4b93_962e_acc9 ^ u64::from(c));
        self.0 = fold(first ^ 0x4b33_a62e_d433_d4a3, 0x4d5a_2da5_1de1_aa47 ^ self.0.rotate_left(23)) ^ first;
    }
}

#[cfg(test)]
#[cfg(test)]
mod record_hash_tests {
    use super::RecordHash;

    #[cfg(feature = "translate")]
    #[test]
    fn a_few_things_are_kept_in_order_however_many() {
        use super::Few;
        for n in 0..10u32 {
            let mut few: Few<u32, 4> = Few::default();
            (0..n).for_each(|i| few.push(n - i));
            assert_eq!(few.to_vec(), (0..n).map(|i| n - i).collect::<Vec<_>>());
            few.sort_unstable();
            assert_eq!(few.to_vec(), (1..=n).collect::<Vec<_>>());
        }
    }

    #[test]
    fn records_that_differ_hash_apart() {
        let of = |records: &[[u32; 3]]| {
            let mut h = RecordHash::default();
            records.iter().for_each(|r| h.add(*r));
            h.0
        };
        let mut seen = std::collections::HashSet::new();
        // One record, one word or two of it different; runs of zeros; order.
        for a in 0..64u32 {
            for b in 0..64u32 {
                for c in [0, 1, 0x8000_0000, u32::MAX] {
                    assert!(seen.insert(of(&[[a, b, c]])));
                    assert!(seen.insert(of(&[[1, 2, 3], [a, b, c]])));
                    assert!(seen.insert(of(&[[a, b, c], [1, 2, 3], [0, 0, 0]])));
                }
            }
        }
        assert!(seen.insert(of(&[])));
        // (One record of zeros is among the above.)
        let zeros: Vec<u64> = (2..100).map(|n| of(&vec![[0; 3]; n])).collect();
        assert!(zeros.iter().all(|h| seen.insert(*h)));
    }
}

/// What a pipeline's stages read through tables, in the order [`State::reads`] reads it, worked
/// out once per pipeline (`HostPipeline::read_plan`): per stage, the table entries its views
/// read (constant-buffer tables apart), then its constant-buffer tables (read whole up to the
/// last entry used or picked by a root constant: those picks are worked out per draw), then the
/// entries host words take the address of (`USER_VIEW_ADDRESS`).
#[derive(Default)]
pub(crate) struct ReadPlan(Vec<PlanItem>);

// (Planned only from the title side's translation: never in a build without it.)
#[cfg_attr(not(feature = "translate"), allow(dead_code))]
pub(crate) enum PlanItem {
    /// The entry at `offset` bytes into table `slot`.
    Direct { slot: u8, offset: u32 },
    /// Constant-buffer table `slot`: the last entry the stage uses, and its entries picked by
    /// root constants.
    Constants { slot: u8, used: Option<u32>, indexed: Vec<xuma_vkshader::resource::RootIndexedView> },
    /// The entry at `dword` of table `slot`, whose address a host word takes.
    User { slot: u8, dword: u32 },
}

impl ReadPlan {
    /// Without the title side's translation no host pipeline is made, so none is planned.
    #[cfg(not(feature = "translate"))]
    pub(crate) fn of(_p: &HostPipeline) -> ReadPlan {
        ReadPlan(Vec::new())
    }

    #[cfg(feature = "translate")]
    pub(crate) fn of(p: &HostPipeline) -> ReadPlan {
        let mut items = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            let tables = |u: &&UsedResource| u.root == RootType::Table;
            let mut fresh: Few<u8, 16> = Few::default();
            for u in t.used.iter().filter(tables).filter(|u| u.kind == ResourceType::Cbv) {
                if !fresh.contains(&u.slot) {
                    fresh.push(u.slot);
                }
            }
            for u in t.used.iter().filter(tables).filter(|u| !fresh.contains(&u.slot)) {
                items.push(PlanItem::Direct { slot: u.slot, offset: u.table_offset_dwords * 4 });
            }
            for &slot in fresh.iter() {
                let used = t.used.iter().filter(|u| tables(u) && u.slot == slot).map(|u| u.table_offset_dwords / 8).max();
                let indexed = t.host.root_indexed_views.iter().filter(|index| index.table_slot == slot).cloned().collect();
                items.push(PlanItem::Constants { slot, used, indexed });
            }
            for u in &t.host.user_data {
                if let RootType::Other(kind) = u.root
                    && (kind == xuma_vkshader::emit::USER_VIEW_ADDRESS || kind == xuma_vkshader::emit::USER_VIEW_ADDRESS + 1)
                {
                    items.push(PlanItem::User { slot: u.slot, dword: u.dword });
                }
            }
        }
        ReadPlan(items)
    }
}

/// `XUMA_RANGE_STUDY=1`: a draw's reads as contiguous ranges (handles 32 bytes apart), each
/// counted as sent or left out under a dedupe by range (the same first slot, count and words as
/// a range this list sent before), against the dedupe by slot of today (`record::slot`):
/// [`RANGE_STUDY`] = ranges, their slots, ranges left out, slots left out, bytes a range copy
/// would take (12 a slot).
pub(crate) static RANGE_STUDY: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn range_study() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_RANGE_STUDY").is_ok_and(|v| v.trim() == "1"))
}

impl State {
    fn range_study(&mut self, reads: &[u64]) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut i = 0;
        while i < reads.len() {
            let mut j = i + 1;
            while j < reads.len() && reads[j] == reads[j - 1] + 32 {
                j += 1;
            }
            let n = (j - i) as u32;
            let mut h = RecordHash::default();
            for &handle in &reads[i..j] {
                // SAFETY: a descriptor slot in a title heap (`reads` checks).
                h.add(unsafe { (handle as *const [u32; 3]).read_unaligned() });
            }
            let key = (reads[i], n);
            RANGE_STUDY[0].fetch_add(1, Relaxed);
            RANGE_STUDY[1].fetch_add(u64::from(n), Relaxed);
            if self.range_seen.get(&key) == Some(&h.0) {
                RANGE_STUDY[2].fetch_add(1, Relaxed);
                RANGE_STUDY[3].fetch_add(u64::from(n), Relaxed);
            } else {
                RANGE_STUDY[4].fetch_add(u64::from(n) * 12, Relaxed);
                self.range_seen.insert(key, h.0);
            }
            i = j;
        }
    }
}
