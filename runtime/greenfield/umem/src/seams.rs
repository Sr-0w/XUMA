//! Seams: GPU ranges over a window border (docs/xuma/umem-conformance-study.md, "B in detail").
//!
//! Title memory is reached on the GPU through windows of `WIN_SIZE` bytes (2 GiB: maxBufferSize on
//! the target driver, VUID-VkBufferCreateInfo-size-06409), back to back at `bias + a`. A load by
//! address needs nothing more: the device range is flat. A buffer range handed to a command
//! (vertex, index, indirect, copy, texel and storage views) must lie in one buffer. A range over a
//! border is given a seam instead: one sparse buffer of a window's size, centred on border k
//! (`[k*S - S/2, k*S + S/2)`), bound to the SAME pages as the windows. It is a second GPU view of
//! the pages, never a copy (C1).
//!
//! A seam is made at the window bind that first leaves its range bound on both sides of its border
//! (`queue_bind` -> `Memory::make_seams`, on the mapping thread, under the state lock): only then
//! can a title range cross the border. Recording only reads the published seams, without a lock
//! (`seam_for`); a range over a border with no seam (one side never bound) gets no seam. A seam
//! gets every later bind of its range (`mirror`, from `queue_bind`, the single path of window
//! binds). At its creation it gets what the windows hold, from the window binding book (`Book`):
//! what each title range is bound to, as queued, which is what the windows show once the flushes
//! ran.
//!
//! Seams take fixed addresses by capture-replay from their own region below the windows, in the
//! order they are made, so a seam made late never takes an address a window will ask for.

use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

/// Half a seam: a range over a border fits a seam when it reaches at most this far on each side.
pub(crate) const HALF: u64 = WIN_SIZE / 2;

/// Where seams' capture-replay addresses start (below `BIAS_REQUEST`, above what the driver gives
/// buffers without a chosen address), and how many fit before the windows.
const SEAM_REGION: u64 = 0x1000_0000_0000;
const SEAM_CAP: u64 = (BIAS_REQUEST - SEAM_REGION) / WIN_SIZE;

/// Seam index of title address `a` (the border it is nearest to).
#[inline]
pub(crate) fn seam_of(a: u64) -> u64 {
    (a + HALF) >> WIN_SHIFT
}

/// First title address of seam `k`.
#[inline]
pub(crate) fn seam_base(k: u64) -> u64 {
    (k << WIN_SHIFT) - HALF
}

/// The seam that holds `[a, a + len)` when the range crosses a window border and fits one; None if
/// it does not cross. `Err(k)`: it crosses border k but is longer than a seam reaches.
pub(crate) fn crossing(a: u64, len: u64) -> Option<std::result::Result<u64, u64>> {
    let end = a.checked_add(len)?;
    let next = ((a >> WIN_SHIFT) + 1) << WIN_SHIFT;
    if len == 0 || end <= next {
        return None;
    }
    let k = next >> WIN_SHIFT;
    Some(if a >= seam_base(k) && end <= seam_base(k) + WIN_SIZE { Ok(k) } else { Err(k) })
}

/// The borders whose seams a bind of `[s, e)` may complete: those whose seam range it touches, with
/// bound bytes in that range on both sides of the border (`book` as it is after the bind).
pub(crate) fn borders_bound_both_sides(book: &Book, s: u64, e: u64) -> impl Iterator<Item = u64> + '_ {
    let (first, last) = (seam_of(s), seam_of(e.max(s + 1) - 1));
    (first.max(1)..=last).filter(move |&k| {
        let border = k << WIN_SHIFT;
        book.any(seam_base(k), border) && book.any(border, seam_base(k) + WIN_SIZE)
    })
}

/// The window binding book: what each title range is bound to (memory, offset in it), as queued.
/// Unbound ranges are absent. Disjoint entries keyed by start.
#[derive(Default)]
pub(crate) struct Book {
    map: BTreeMap<u64, (u64, vk::DeviceMemory, u64)>,
}

impl Book {
    /// `[s, e)` is now bound to `memory` at `moff` (null: unbound).
    pub(crate) fn set(&mut self, s: u64, e: u64, memory: vk::DeviceMemory, moff: u64) {
        if s >= e {
            return;
        }
        // An entry starting before s that reaches into [s, e): keep its head, and its tail past e.
        if let Some((&a, &(b, m, o))) = self.map.range(..s).next_back() {
            if b > s {
                self.map.insert(a, (s, m, o));
                if b > e {
                    self.map.insert(e, (b, m, o + (e - a)));
                }
            }
        }
        // Entries starting in [s, e): gone, except a tail past e.
        let inside: Vec<u64> = self.map.range(s..e).map(|(&a, _)| a).collect();
        for a in inside {
            let (b, m, o) = self.map.remove(&a).unwrap();
            if b > e {
                self.map.insert(e, (b, m, o + (e - a)));
            }
        }
        if memory != vk::DeviceMemory::null() {
            self.map.insert(s, (e, memory, moff));
        }
    }

    /// Whether anything in `[lo, hi)` is bound (no allocation: asked at every window bind).
    pub(crate) fn any(&self, lo: u64, hi: u64) -> bool {
        lo < hi && (self.map.range(..lo).next_back().is_some_and(|(_, &(b, _, _))| b > lo) || self.map.range(lo..hi).next().is_some())
    }

    /// The bound pieces within `[lo, hi)`: (start, end, memory, offset of start).
    pub(crate) fn within(&self, lo: u64, hi: u64) -> Vec<(u64, u64, vk::DeviceMemory, u64)> {
        let mut out = Vec::new();
        let first = self.map.range(..lo).next_back().filter(|(_, &(b, _, _))| b > lo).map(|(&a, _)| a);
        let iter = first.into_iter().chain(self.map.range(lo..hi).map(|(&a, _)| a));
        for a in iter {
            let (b, m, o) = self.map[&a];
            let (s, e) = (a.max(lo), b.min(hi));
            if s < e {
                out.push((s, e, m, o + (s - a)));
            }
        }
        out
    }

    #[cfg(test)]
    fn entries(&self) -> Vec<(u64, u64, u64)> {
        self.map.iter().map(|(&a, &(b, _, o))| (a, b, o)).collect()
    }
}

/// The seams made so far, published for the lock-free lookup: entry k holds seam k's buffer (raw;
/// 0: not made). Title and host addresses lie below 2^47, so 2^(47 - WIN_SHIFT) entries.
pub(crate) struct Published(Box<[AtomicU64]>);

impl Published {
    pub(crate) fn new() -> Published {
        Published((0..1u64 << (47 - WIN_SHIFT)).map(|_| AtomicU64::new(0)).collect())
    }
    #[inline]
    pub(crate) fn get(&self, k: u64) -> Option<vk::Buffer> {
        let raw = self.0.get(k as usize)?.load(Ordering::Acquire);
        (raw != 0).then(|| <vk::Buffer as vk::Handle>::from_raw(raw))
    }
    fn set(&self, k: u64, b: vk::Buffer) {
        self.0[k as usize].store(vk::Handle::as_raw(b), Ordering::Release);
    }
}

impl Memory {
    /// Seam `k`, made (and given what the windows hold over its range) if it is not yet.
    pub(crate) fn seam(&self, st: &mut State, k: u64) -> Result<vk::Buffer> {
        if let Some(&b) = st.seams.get(&k) {
            return Ok(b);
        }
        if k == 0 || k as usize >= self.seam_pub.0.len() {
            return Err(Error::Invalid("no seam for this border"));
        }
        let n = st.seams.len() as u64;
        if n >= SEAM_CAP {
            return Err(Error::Setup(format!("the seam region is full ({SEAM_CAP} seams)")));
        }
        let want = SEAM_REGION + n * WIN_SIZE;
        let mut cap = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(want);
        let buffer = unsafe {
            self.device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(WIN_SIZE)
                    .flags(
                        vk::BufferCreateFlags::SPARSE_BINDING
                            | vk::BufferCreateFlags::SPARSE_RESIDENCY
                            | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY
                            | if self.sparse_aliased() { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() },
                    )
                    .usage(TITLE_BUFFER_USAGE)
                    .push_next(&mut cap),
                None,
            )
        }
        .map_err(|e| {
            crate::loud::fail("a seam buffer could not be made", || format!("umem: seam {k} at {want:#x}: {e:?}"));
            Error::from(e)
        })?;
        // What is queued goes into its own flush first: the seam's replay binds are then the only
        // ones of their title ranges in the batch they join (a range bound twice in one batch is
        // undefined), and every later bind of the range is mirrored after them.
        self.flush_binds(st);
        let base = seam_base(k);
        for (s, e, m, o) in st.book.within(base, base + WIN_SIZE) {
            st.pending.push((buffer, vk::SparseMemoryBind { resource_offset: s - base, size: e - s, memory: m, memory_offset: o, flags: vk::SparseMemoryBindFlags::empty() }));
            st.pending_ranges.insert(s, e);
        }
        st.seams.insert(k, buffer);
        st.stats.seams_made += 1;
        self.seam_pub.set(k, buffer);
        self.order().mark_dirty();
        crate::bindlog::line(format_args!("seam {k} made at {want:#x} over {base:#x}..{:#x}", base + WIN_SIZE));
        Ok(buffer)
    }

    /// After the window bind of `[s, e)` (queued, in the book): the seams it completes are made now,
    /// on the binding thread, so that recording only reads them (`seam_for`).
    pub(crate) fn make_seams(&self, st: &mut State, s: u64, e: u64) {
        let ks: Vec<u64> = borders_bound_both_sides(&st.book, s, e).filter(|k| !st.seams.contains_key(k)).collect();
        for k in ks {
            // (A seam that cannot be made is said aloud in `seam`; ranges over its border are then
            // refused by their callers.)
            let _ = self.seam(st, k);
        }
    }

    /// The window bind `[s, e)` -> (`memory`, `moff`) also goes to every made seam over it.
    pub(crate) fn mirror(&self, st: &mut State, s: u64, e: u64, memory: vk::DeviceMemory, moff: u64) {
        if st.seams.is_empty() {
            return;
        }
        let mut at = s;
        while at < e {
            let k = seam_of(at);
            let hi = e.min(seam_base(k) + WIN_SIZE);
            if let Some(&b) = st.seams.get(&k) {
                st.pending.push((b, vk::SparseMemoryBind {
                    resource_offset: at - seam_base(k),
                    size: hi - at,
                    memory,
                    memory_offset: if memory == vk::DeviceMemory::null() { 0 } else { moff + (at - s) },
                    flags: vk::SparseMemoryBindFlags::empty(),
                }));
            }
            at = hi;
        }
    }

    /// Pending seam binds overlapping `[s, e)` trimmed (as the windows' are in `clip_pending_overlap`).
    pub(crate) fn clip_seams(st: &mut State, s: u64, e: u64) {
        if st.seams.is_empty() {
            return;
        }
        let mut at = s;
        while at < e {
            let k = seam_of(at);
            let hi = e.min(seam_base(k) + WIN_SIZE);
            if let Some(&b) = st.seams.get(&k) {
                binds::clip_window_binds(&mut st.pending, b, at - seam_base(k), hi - seam_base(k));
            }
            at = hi;
        }
    }

    /// The seam buffer for `[a, a + len)` over a border, read without a lock (seams are made by the
    /// binds, `make_seams`). `Err(k)`: it crosses border k but no seam holds it (longer than a seam
    /// reaches, or one side of the border was never bound).
    pub(crate) fn seam_for(&self, a: u64, len: u64) -> Option<std::result::Result<(vk::Buffer, u64), u64>> {
        let k = match crossing(a, len)? {
            Ok(k) => k,
            Err(k) => return Some(Err(k)),
        };
        Some(self.seam_pub.get(k).map(|b| (b, a - seam_base(k))).ok_or(k))
    }

    /// The bind cost and what it depends on, one line: `vkQueueBindSparse` calls, ranges sent, time
    /// per call (mean, max) and per range; the ranges bound now (window binding book): in all, and
    /// in the window holding most (the driver's cost per bind grows with the latter).
    pub fn bind_report(&self) -> String {
        use crate::binds::bind_cost::*;
        use std::sync::atomic::Ordering::Relaxed;
        let (calls, ranges, ns, max) = (CALLS.load(Relaxed), RANGES.load(Relaxed), NS.load(Relaxed), MAX_NS.load(Relaxed));
        let (total, windows, most, at) = {
            let st = crate::lockwait::lock(&self.state).unwrap();
            let mut per: HashMap<u64, usize> = HashMap::new();
            for (s, _, _, _) in st.book.within(0, u64::MAX) {
                *per.entry(s >> WIN_SHIFT).or_default() += 1;
            }
            let (at, most) = per.iter().max_by_key(|(_, &n)| n).map_or((0, 0), |(&w, &n)| (w, n));
            (per.values().sum::<usize>(), per.len(), most, at)
        };
        format!(
            "umem binds: {calls} vkQueueBindSparse, {ranges} ranges, {:.3} ms per call (max {:.1}), {:.4} ms per range | bound now: {total} ranges in {windows} windows, most {most} in window {at}",
            ns as f64 / 1e6 / calls.max(1) as f64,
            max as f64 / 1e6,
            ns as f64 / 1e6 / ranges.max(1) as f64
        )
    }

    /// Seams made so far.
    pub fn seams_made(&self) -> usize {
        self.lock_state().seams.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(x: u64) -> vk::DeviceMemory {
        <vk::DeviceMemory as vk::Handle>::from_raw(x)
    }

    #[test]
    fn crossing_names_the_border_and_whether_a_seam_holds_the_range() {
        let s = WIN_SIZE;
        assert_eq!(crossing(0, s), None, "a whole window does not cross");
        assert_eq!(crossing(s - 4, 4), None, "ending at the border does not cross");
        assert_eq!(crossing(s - 4, 8), Some(Ok(1)));
        assert_eq!(crossing(5 * s - HALF, WIN_SIZE), Some(Ok(5)), "a seam's own range");
        assert_eq!(crossing(5 * s - HALF - 1, 2), None, "inside window 4");
        assert_eq!(crossing(5 * s - HALF - 1, HALF + 2), Some(Err(5)), "starts before the seam");
        assert_eq!(crossing(5 * s - 8, HALF + 8), Some(Ok(5)), "ends at the seam's end");
        assert_eq!(crossing(5 * s - 8, HALF + 9), Some(Err(5)), "ends past the seam");
        assert_eq!(seam_of(5 * s - HALF), 5);
        assert_eq!(seam_of(5 * s - HALF - 1), 4);
    }

    /// A seam is due at the bind that leaves its range bound on both sides of its border, never
    /// before, and a bind far from any border completes none.
    #[test]
    fn a_seam_is_due_once_both_sides_of_its_border_are_bound() {
        let s = WIN_SIZE;
        let mut b = Book::default();
        b.set(3 * s - 0x20000, 3 * s, m(1), 0);
        assert_eq!(borders_bound_both_sides(&b, 3 * s - 0x20000, 3 * s).count(), 0, "one side only");
        b.set(3 * s, 3 * s + 0x10000, m(1), 0x20000);
        assert_eq!(borders_bound_both_sides(&b, 3 * s, 3 * s + 0x10000).collect::<Vec<_>>(), [3]);
        // Both sides bound, but far apart: still inside the seam's range, so still due.
        b.set(4 * s - HALF, 4 * s - HALF + 0x10000, m(2), 0);
        b.set(4 * s + HALF - 0x10000, 4 * s + HALF, m(2), 0x10000);
        assert_eq!(borders_bound_both_sides(&b, 4 * s + HALF - 0x10000, 4 * s + HALF).collect::<Vec<_>>(), [4]);
        // A bind in the middle of a window (past both seams' ranges) completes none.
        b.set(7 * s + HALF + 0x10000, 7 * s + HALF + 0x20000, m(3), 0);
        assert_eq!(borders_bound_both_sides(&b, 7 * s + HALF + 0x10000, 7 * s + HALF + 0x20000).count(), 0);
        // One bind over a border completes it by itself; border 0 has no seam.
        let mut c = Book::default();
        c.set(s - 0x10000, s + 0x10000, m(4), 0);
        assert_eq!(borders_bound_both_sides(&c, s - 0x10000, s + 0x10000).collect::<Vec<_>>(), [1]);
        c.set(0, 0x10000, m(4), 0);
        assert_eq!(borders_bound_both_sides(&c, 0, 0x10000).count(), 0);
        assert!(c.any(s - 1, s) && !c.any(0x10000, s - 0x10000) && !c.any(5, 5));
    }

    #[test]
    fn the_book_keeps_disjoint_ranges_with_their_offsets() {
        let mut b = Book::default();
        b.set(0x10000, 0x50000, m(1), 0x1000_0000);
        b.set(0x20000, 0x30000, m(2), 0);
        assert_eq!(b.entries(), vec![(0x10000, 0x20000, 0x1000_0000), (0x20000, 0x30000, 0), (0x30000, 0x50000, 0x1002_0000)]);
        b.set(0x18000, 0x38000, vk::DeviceMemory::null(), 0);
        assert_eq!(b.entries(), vec![(0x10000, 0x18000, 0x1000_0000), (0x38000, 0x50000, 0x1002_8000)]);
        let w = b.within(0x14000, 0x40000);
        assert_eq!(w.len(), 2);
        assert_eq!((w[0].0, w[0].1, w[0].3), (0x14000, 0x18000, 0x1000_4000));
        assert_eq!((w[1].0, w[1].1, w[1].3), (0x38000, 0x40000, 0x1002_8000));
        b.set(0, 0x100000, vk::DeviceMemory::null(), 0);
        assert!(b.entries().is_empty());
    }
}
