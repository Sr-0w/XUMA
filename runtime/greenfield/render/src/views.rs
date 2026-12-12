//! Views made once.
//!
//! A title record is three words `[tag, i, generation]` (frame `views`): a view-table entry `i`
//! valid while its generation is `generation`, or a constant or placed view carried inline. The
//! old renderer wrote a host descriptor at every slot whose words changed, ~84,000 a frame at the
//! boat, each through a per-slot state machine. Here:
//!
//! * an **entry**'s descriptor lives at a fixed slot, `entries_base + i`, the slot the translated
//!   shaders index for that record. It is written when the entry is made or changed
//!   ([`ViewCache::entry_changed`]), once, whatever the number of slots that name it;
//! * an **inline** view is made once per distinct content (the three words are its content) at a
//!   slot of an arena ([`ViewCache::inline_slot`]), and let go when no work named it for a while
//!   ([`ViewCache::sweep`]), after the GPU is done with it. A slot that comes back is made null
//!   before it is free: what it showed (an image) may be destroyed right after.
//!
//! The title only reuses an entry once the GPU completed every reader of its old generation
//! (contract C4, the view table's deferred free on the title side), so an entry's slot is written
//! in place without a retire step.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use frame::views::{ResolvedRef, View, ViewTable};

use crate::arena::SlotArena;

/// A view as the descriptor writer gets it: borrowed, nothing allocated.
#[derive(Clone, Copy, Debug)]
pub enum ViewRef<'a> {
    /// A view-table entry's view.
    Entry(&'a View),
    /// A constant buffer view named whole.
    Constant { address: u64, size: u32 },
    /// A view of placed memory: its shape's words and its address.
    Placed { unordered: bool, resource: &'a [u32; 14], rest: &'a [u32; 14], address: u64 },
}

/// Writes host descriptors (the device side: descriptor buffer bytes). Implemented over Vulkan by
/// the backend, by a recorder in tests.
pub trait DescriptorWriter {
    /// Writes `view`'s descriptors at `slot`. False when it cannot be made now (its resource is
    /// not there yet): the slot is left null and the view is made again at its next use.
    fn write(&mut self, slot: u32, view: ViewRef<'_>) -> bool;
    /// Null descriptors at `slot`.
    fn null(&mut self, slot: u32);
}

/// What a record's words come to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lookup {
    /// The view is at this slot.
    Slot(u32),
    /// The record names no view (another tag, a stale or unknown entry, a bad shape): reads null.
    Null,
    /// The view could not be made now (no free slot, or its resource is missing): reads null,
    /// made again at its next use.
    NotNow,
}

/// FxHash (rustc's mix): the inline map is looked up per record; no adversary feeds it.
#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

impl Hasher for Fx {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(4) {
            let mut a = [0u8; 4];
            a[..c.len()].copy_from_slice(c);
            self.write_u32(u32::from_le_bytes(a));
        }
    }
    #[inline]
    fn write_u32(&mut self, x: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(x)).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

/// An inline view's slot and the last timeline value of work that named it.
#[derive(Clone, Copy, Debug)]
struct Inline {
    slot: u32,
    last_use: u64,
}

/// No generation made at an entry's slot.
const NONE: u32 = u32::MAX;

pub struct ViewCache {
    entries_base: u32,
    entry_count: u32,
    /// Per entry: the generation whose descriptor its slot holds (`NONE`: null).
    entry_made: Vec<u32>,
    inline: FxMap<[u32; 3], Inline>,
    /// The words of each inline slot (`inline` by slot): letting slots go costs what leaves.
    inline_words: FxMap<u32, [u32; 3]>,
    arena: SlotArena,
    /// Entries whose view could not be made yet (`retry_pending`).
    pending: Vec<u32>,
    /// Counters (rule 5): entries written, inline views made, inline lookups that found theirs.
    pub stats: Stats,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub entries_written: u64,
    pub entries_nulled: u64,
    pub inline_made: u64,
    pub inline_hits: u64,
    pub inline_let_go: u64,
    /// Inline slots made null as they came back (free slots show nothing).
    pub inline_nulled: u64,
    pub not_now: u64,
}

impl ViewCache {
    /// Entry `i` at slot `entries_base + i` for `i < entry_count`; inline views at
    /// `[inline_base, inline_base + inline_count)`.
    pub fn new(entries_base: u32, entry_count: u32, inline_base: u32, inline_count: u32) -> Self {
        debug_assert!(
            inline_base >= entries_base + entry_count || inline_base + inline_count <= entries_base,
            "the entry and inline ranges overlap"
        );
        Self {
            entries_base,
            entry_count,
            entry_made: Vec::new(),
            inline: FxMap::default(),
            inline_words: FxMap::default(),
            arena: SlotArena::new(inline_base, inline_count),
            pending: Vec::new(),
            stats: Stats::default(),
        }
    }

    /// The slot that holds entry `i`'s descriptor.
    #[inline]
    pub fn entry_slot(&self, i: u32) -> Option<u32> {
        (i < self.entry_count).then(|| self.entries_base + i)
    }

    /// The title made or changed entry `i` (a view-table event, in stream order): its descriptor
    /// is written now, the one time for this generation.
    pub fn entry_changed(&mut self, i: u32, generation: u32, view: &View, w: &mut impl DescriptorWriter) {
        let Some(slot) = self.entry_slot(i) else {
            // The shaders read a null for it (the translator's `VIEW_ENTRIES`): rule 32, loud.
            umem::loud::fail("xuma-render: a view-table entry beyond the heap's entries", || format!("entry {i}, {} entries", self.entry_count));
            return;
        };
        let made = self.made_mut(i);
        if *made == generation {
            return;
        }
        if w.write(slot, ViewRef::Entry(view)) {
            *self.made_mut(i) = generation;
            self.stats.entries_written += 1;
            // No longer waiting (an earlier generation of it was).
            if !self.pending.is_empty() {
                self.pending.retain(|&p| p != i);
            }
        } else {
            // Not makeable yet: null now, made when its resource appears (`retry_pending`).
            w.null(slot);
            *self.made_mut(i) = NONE;
            self.stats.not_now += 1;
            if !self.pending.contains(&i) {
                self.pending.push(i);
            }
        }
    }

    /// Entries whose view could not be made at their event (its resource not there yet), by entry:
    /// the generation to make. The front retries them when resources appear (`retry_pending`).
    pub fn pending_entries(&self) -> impl Iterator<Item = u32> + '_ {
        self.pending.iter().copied()
    }

    /// Whether entry `i` waits for its resource.
    /// The generation whose descriptor entry `i`'s slot holds, if any (diagnostics).
    pub fn entry_generation(&self, i: u32) -> Option<u32> {
        self.entry_made.get(i as usize).copied().filter(|&g| g != NONE)
    }

    pub fn is_pending(&self, i: u32) -> bool {
        self.pending.contains(&i)
    }

    /// Makes entry `i` again if it is still pending and `table` still has its generation.
    pub fn retry(&mut self, i: u32, table: &frame::views::ViewTable, w: &mut impl DescriptorWriter) {
        let Some(at) = self.pending.iter().position(|&p| p == i) else { return };
        self.pending.swap_remove(at);
        if let Some((view, generation)) = table.entries.get(i as usize) {
            let (view, generation) = (view.clone(), *generation);
            self.entry_changed(i, generation, &view, w);
        }
    }

    /// Makes again the entries left pending whose generation `table` still has.
    pub fn retry_pending(&mut self, table: &frame::views::ViewTable, w: &mut impl DescriptorWriter) {
        let pending = std::mem::take(&mut self.pending);
        for i in pending {
            match table.entries.get(i as usize) {
                Some((view, generation)) => {
                    let (view, generation) = (view.clone(), *generation);
                    self.entry_changed(i, generation, &view, w);
                }
                None => {}
            }
        }
    }

    /// The title let entry `i` go (or moved its generation on without a view): its slot reads null.
    pub fn entry_forgotten(&mut self, i: u32, w: &mut impl DescriptorWriter) {
        let Some(slot) = self.entry_slot(i) else { return };
        // A forgotten entry waits for nothing.
        if !self.pending.is_empty() {
            self.pending.retain(|&p| p != i);
        }
        if *self.made_mut(i) != NONE {
            w.null(slot);
            *self.made_mut(i) = NONE;
            self.stats.entries_nulled += 1;
        }
    }

    /// Entry `i`'s slot was made null under it: the image it showed ended while the title kept
    /// the entry. It holds no generation any more and waits for its resource like an entry made
    /// before it (`retry`).
    pub fn entry_lost(&mut self, i: u32) {
        if self.entry_slot(i).is_none() {
            return;
        }
        *self.made_mut(i) = NONE;
        if !self.pending.contains(&i) {
            self.pending.push(i);
        }
    }

    #[inline]
    fn made_mut(&mut self, i: u32) -> &mut u32 {
        let i = i as usize;
        if self.entry_made.len() <= i {
            self.entry_made.resize(i + 1, NONE);
        }
        &mut self.entry_made[i]
    }

    /// The slot of the view a record's words name, made if it is not yet; `use_value` is the
    /// timeline value of the work that names it now (an inline view lives at least until then).
    #[inline]
    pub fn slot_of(&mut self, words: [u32; 3], table: &ViewTable, use_value: u64, w: &mut impl DescriptorWriter) -> Lookup {
        match table.resolve_ref(words) {
            ResolvedRef::Borrowed(view) => {
                let i = words[1];
                let Some(slot) = self.entry_slot(i) else { return Lookup::Null };
                if self.entry_made.get(i as usize) == Some(&words[2]) {
                    return Lookup::Slot(slot);
                }
                // Made late: its event came while its resource was missing.
                if w.write(slot, ViewRef::Entry(view)) {
                    *self.made_mut(i) = words[2];
                    self.stats.entries_written += 1;
                    if !self.pending.is_empty() {
                        self.pending.retain(|&p| p != i);
                    }
                    Lookup::Slot(slot)
                } else {
                    self.stats.not_now += 1;
                    Lookup::NotNow
                }
            }
            ResolvedRef::Constant { address, size } => self.inline_slot(words, ViewRef::Constant { address, size }, use_value, w),
            ResolvedRef::Placed { unordered, resource, rest, address } => {
                self.inline_slot(words, ViewRef::Placed { unordered, resource, rest, address }, use_value, w)
            }
            ResolvedRef::NotAView(_) | ResolvedRef::BeyondTable | ResolvedRef::Stale | ResolvedRef::BadShape => Lookup::Null,
        }
    }

    /// An inline view's slot: found by its words, else made once.
    #[inline]
    pub fn inline_slot(&mut self, words: [u32; 3], view: ViewRef<'_>, use_value: u64, w: &mut impl DescriptorWriter) -> Lookup {
        if let Some(e) = self.inline.get_mut(&words) {
            e.last_use = e.last_use.max(use_value);
            self.stats.inline_hits += 1;
            return Lookup::Slot(e.slot);
        }
        let Some(slot) = self.arena.alloc() else {
            self.stats.not_now += 1;
            return Lookup::NotNow;
        };
        if !w.write(slot, view) {
            // Never named by work: back at the next sweep (after what was released before it).
            self.arena.release(slot, 0);
            self.stats.not_now += 1;
            return Lookup::NotNow;
        }
        self.inline.insert(words, Inline { slot, last_use: use_value });
        self.inline_words.insert(slot, words);
        self.stats.inline_made += 1;
        Lookup::Slot(slot)
    }

    /// The slot of a view of placed memory (`words`, its record), made once and pinned: the host
    /// does not see the shaders' lookups of it (they find it in the placed table), so it is kept
    /// until [`ViewCache::release_placed`], never let go by [`ViewCache::sweep`]. `None` when it
    /// cannot be made now or no slot is free.
    pub fn placed_slot(&mut self, words: [u32; 3], view: ViewRef<'_>, w: &mut impl DescriptorWriter) -> Option<u32> {
        if let Some(e) = self.inline.get(&words) {
            self.stats.inline_hits += 1;
            return Some(e.slot);
        }
        let Some(slot) = self.arena.alloc() else {
            self.stats.not_now += 1;
            return None;
        };
        if !w.write(slot, view) {
            self.arena.release(slot, 0);
            self.stats.not_now += 1;
            return None;
        }
        self.inline.insert(words, Inline { slot, last_use: u64::MAX });
        self.inline_words.insert(slot, words);
        self.stats.inline_made += 1;
        Some(slot)
    }

    /// A placed view's record is no longer looked up by work that runs after now (its row left
    /// the placed table, which work in flight reads as it is); work up to timeline value
    /// `last_use` (the last submitted) may have read the row before and still read the slot.
    pub fn release_placed(&mut self, words: [u32; 3], last_use: u64) {
        if let Some(e) = self.inline.remove(&words) {
            self.inline_words.remove(&e.slot);
            self.arena.release(e.slot, last_use);
            self.stats.inline_let_go += 1;
        }
    }

    /// Lets go of the inline views no work named after `idle_before` (a timeline value), each
    /// slot reusable once the GPU completed the work that last named it; then takes back the
    /// slots whose work the GPU completed (`completed`), each made null through `w` first.
    pub fn sweep(&mut self, idle_before: u64, completed: u64, w: &mut impl DescriptorWriter) {
        let arena = &mut self.arena;
        let by_slot = &mut self.inline_words;
        let mut gone = 0;
        self.inline.retain(|_, e| {
            if e.last_use < idle_before {
                by_slot.remove(&e.slot);
                arena.release(e.slot, e.last_use);
                gone += 1;
                false
            } else {
                true
            }
        });
        self.stats.inline_let_go += gone;
        let nulled = &mut self.stats.inline_nulled;
        self.arena.completed(completed, |slot| {
            w.null(slot);
            *nulled += 1;
        });
    }

    /// Inline slots made null because the image they showed ended (images.rs): their views are
    /// forgotten (made again from their words when next named) and the slots go back to the
    /// arena once the GPU passed `last_use`. Kept, a later lookup of the same words found the null
    /// slot (`stale_inline`, xr76).
    pub fn forget_slots(&mut self, slots: &[u32], last_use: u64) {
        if slots.is_empty() {
            return;
        }
        // By the slots that leave (each slot shows one view's words): no walk of the cache.
        for slot in slots {
            let Some(words) = self.inline_words.remove(slot) else { continue };
            if self.inline.remove(&words).is_some() {
                self.arena.release(*slot, last_use);
                self.stats.inline_let_go += 1;
            }
        }
    }

    /// Inline views alive (made and not let go).
    pub fn inline_views(&self) -> usize {
        self.inline.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use frame::views::VIEW_TAG;

    /// Counts the writes, refuses the views it is told to.
    #[derive(Default)]
    struct Rec {
        writes: Vec<u32>,
        nulls: Vec<u32>,
        refuse: bool,
    }

    impl DescriptorWriter for Rec {
        fn write(&mut self, slot: u32, _view: ViewRef<'_>) -> bool {
            if self.refuse {
                return false;
            }
            self.writes.push(slot);
            true
        }
        fn null(&mut self, slot: u32) {
            self.nulls.push(slot);
        }
    }

    fn table_with(i: u32, generation: u32) -> ViewTable {
        let mut t = ViewTable::default();
        t.entries.resize((i + 1) as usize, (View::Constant { address: 0, size: 0 }, u32::MAX));
        t.entries[i as usize] = (View::Shader { resource: 7, desc: None }, generation);
        t
    }

    #[test]
    fn an_entry_is_written_once_whatever_the_slots_that_name_it() {
        let t = table_with(3, 5);
        let mut c = ViewCache::new(1000, 16, 2000, 16);
        let mut w = Rec::default();
        c.entry_changed(3, 5, &t.entries[3].0, &mut w);
        for v in 0..1000 {
            assert_eq!(c.slot_of([VIEW_TAG, 3, 5], &t, v, &mut w), Lookup::Slot(1003));
        }
        assert_eq!(w.writes, [1003]);
        // The same generation again: nothing.
        c.entry_changed(3, 5, &t.entries[3].0, &mut w);
        assert_eq!(w.writes.len(), 1);
    }

    /// The entries waiting for their resource are a state: an entry made later, or forgotten,
    /// waits no more.
    #[test]
    fn waiting_entries_are_those_not_made_now() {
        let mut c = ViewCache::new(1000, 100, 2000, 10);
        let mut w = Rec { refuse: true, ..Default::default() };
        let v = View::Shader { resource: 7, desc: None };
        c.entry_changed(3, 1, &v, &mut w);
        c.entry_changed(4, 1, &v, &mut w);
        assert_eq!(c.pending_entries().count(), 2);
        // Entry 3's next generation is made; entry 4 is forgotten.
        w.refuse = false;
        c.entry_changed(3, 2, &v, &mut w);
        c.entry_forgotten(4, &mut w);
        assert_eq!(c.pending_entries().count(), 0);
    }

    /// An entry whose image ended under it (its slot made null by the image's end) is made
    /// again when its resource is there again, though its generation did not change: the title
    /// side sends no event for a view it already has. (Before, the cache kept the generation
    /// as made and the slot stayed null for good.)
    #[test]
    fn an_entry_lost_with_its_image_is_made_again_with_its_resource() {
        let t = table_with(3, 5);
        let mut c = ViewCache::new(1000, 16, 2000, 16);
        let mut w = Rec::default();
        c.entry_changed(3, 5, &t.entries[3].0, &mut w);
        assert_eq!(w.writes, [1003]);
        // The image ends; its end makes slot 1003 null and tells the cache.
        c.entry_lost(3);
        assert_eq!(c.entry_generation(3), None);
        assert!(c.is_pending(3));
        // The resource is not there: the entry waits.
        w.refuse = true;
        c.retry(3, &t, &mut w);
        assert!(c.is_pending(3) && w.writes.len() == 1);
        // It is made again under its id: the same generation is written again.
        w.refuse = false;
        c.retry(3, &t, &mut w);
        assert_eq!(w.writes, [1003, 1003]);
        assert_eq!(c.entry_generation(3), Some(5));
        assert!(!c.is_pending(3));
        // An entry beyond the heap's entries is nobody's.
        c.entry_lost(999);
        assert!(!c.is_pending(999));
    }

    #[test]
    fn a_stale_record_reads_null() {
        let t = table_with(3, 6);
        let mut c = ViewCache::new(1000, 16, 2000, 16);
        let mut w = Rec::default();
        assert_eq!(c.slot_of([VIEW_TAG, 3, 5], &t, 1, &mut w), Lookup::Null);
        assert_eq!(c.slot_of([0, 3, 6], &t, 1, &mut w), Lookup::Null);
        assert!(w.writes.is_empty());
    }

    #[test]
    fn an_entry_not_makeable_at_its_event_is_made_at_its_use() {
        let t = table_with(2, 1);
        let mut c = ViewCache::new(0, 8, 100, 8);
        let mut w = Rec { refuse: true, ..Default::default() };
        c.entry_changed(2, 1, &t.entries[2].0, &mut w);
        assert_eq!(w.nulls, [2]);
        assert_eq!(c.slot_of([VIEW_TAG, 2, 1], &t, 1, &mut w), Lookup::NotNow);
        w.refuse = false;
        assert_eq!(c.slot_of([VIEW_TAG, 2, 1], &t, 2, &mut w), Lookup::Slot(2));
        assert_eq!(c.slot_of([VIEW_TAG, 2, 1], &t, 3, &mut w), Lookup::Slot(2));
        assert_eq!(w.writes, [2]);
    }

    #[test]
    fn an_inline_view_is_made_once_and_let_go_after_the_gpu() {
        let mut c = ViewCache::new(0, 8, 100, 1);
        let mut w = Rec::default();
        let words = [VIEW_TAG, 0x1234, 0x4000_0001];
        let v = ViewRef::Constant { address: 0x1000, size: 256 };
        assert_eq!(c.inline_slot(words, v, 5, &mut w), Lookup::Slot(100));
        assert_eq!(c.inline_slot(words, v, 9, &mut w), Lookup::Slot(100));
        assert_eq!(w.writes, [100]);
        assert_eq!(c.stats.inline_hits, 1);
        // Another content: no slot left until the first goes and the GPU passes its last use (9).
        let other = [VIEW_TAG, 0x5678, 0x4000_0001];
        assert_eq!(c.inline_slot(other, v, 10, &mut w), Lookup::NotNow);
        c.sweep(10, 8, &mut w);
        assert_eq!(c.inline_views(), 0);
        assert_eq!(c.inline_slot(other, v, 11, &mut w), Lookup::NotNow, "the GPU may still read slot 100");
        assert!(w.nulls.is_empty(), "work in flight still reads its descriptor");
        c.sweep(10, 9, &mut w);
        assert_eq!(w.nulls, [100], "free: it shows nothing");
        assert_eq!(c.inline_slot(other, v, 11, &mut w), Lookup::Slot(100));
    }

    /// An inline view whose image ended (its slot made null by the image's retirement) is
    /// forgotten: the next lookup of its words makes it again, never finds the null slot (the
    /// `stale_inline` of xr76).
    #[test]
    fn an_inline_view_whose_image_ended_is_made_again() {
        let mut c = ViewCache::new(0, 8, 100, 2);
        let mut w = Rec::default();
        let words = [VIEW_TAG, 0x1234, 0x4000_0001];
        let v = ViewRef::Constant { address: 0x1000, size: 256 };
        assert_eq!(c.inline_slot(words, v, 5, &mut w), Lookup::Slot(100));
        c.forget_slots(&[100], 6);
        assert_eq!(c.inline_views(), 0);
        assert_eq!(c.inline_slot(words, v, 7, &mut w), Lookup::Slot(101), "made again in another slot");
        assert_eq!(w.writes, [100, 101]);
        // The forgotten slot comes back once the GPU passed 6; nothing else is forgotten.
        c.forget_slots(&[], 9);
        c.sweep(0, 6, &mut w);
        assert_eq!(w.nulls, [100]);
        assert_eq!(c.inline_slot(words, v, 8, &mut w), Lookup::Slot(101));
    }

    /// Forgetting slots goes by the slots (the cache's slot index), and the index follows every
    /// other way a view leaves (a sweep, a placed release): only the named slots' views go.
    #[test]
    fn forgetting_slots_takes_only_their_views_through_the_slot_index() {
        let mut c = ViewCache::new(0, 8, 100, 8);
        let mut w = Rec::default();
        let v = ViewRef::Constant { address: 0x1000, size: 256 };
        let words = |k: u32| [VIEW_TAG, 0x1000 + k, 0x4000_0001];
        for k in 0..4 {
            assert_eq!(c.inline_slot(words(k), v, 5, &mut w), Lookup::Slot(100 + k));
        }
        c.forget_slots(&[101, 103, 107], 6);
        assert_eq!(c.inline_views(), 2);
        assert_eq!(c.inline_words.len(), 2, "the index follows the views");
        assert_eq!(c.inline_slot(words(0), v, 7, &mut w), Lookup::Slot(100), "untouched");
        // A sweep lets the idle one go and the index with it; forgetting its slot then is nothing.
        c.inline_slot(words(0), v, 20, &mut w);
        c.sweep(10, 0, &mut w);
        assert_eq!((c.inline_views(), c.inline_words.len()), (1, 1));
        c.forget_slots(&[102], 21);
        assert_eq!(c.stats.inline_let_go, 3);
    }

    /// A placed view's slot is pinned; released, it keeps its descriptor while the work
    /// submitted so far may read it, then reads null before anything else takes it. (What it
    /// showed is destroyed after that work too: an image found no descriptor of its own left
    /// in a free slot, where 52,537 of 58,912 ended images did in xr73.)
    #[test]
    fn a_released_placed_slot_reads_null_once_the_gpu_passed_its_readers() {
        let mut c = ViewCache::new(0, 8, 100, 2);
        let mut w = Rec::default();
        let key = [0x1234, 1, 0];
        let view = View::Shader { resource: 7, desc: None };
        assert_eq!(c.placed_slot(key, ViewRef::Entry(&view), &mut w), Some(100));
        // Never swept, however long it idles.
        c.sweep(1_000, 1_000, &mut w);
        assert_eq!(c.placed_slot(key, ViewRef::Entry(&view), &mut w), Some(100));
        assert_eq!((w.writes.len(), w.nulls.len()), (1, 0));
        // Released with 1,005 the last submitted.
        c.release_placed(key, 1_005);
        c.sweep(0, 1_004, &mut w);
        assert!(w.nulls.is_empty());
        c.sweep(0, 1_005, &mut w);
        assert_eq!(w.nulls, [100]);
        assert_eq!(c.stats.inline_nulled, 1);
    }
}
