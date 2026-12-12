//! Stale bindings: title pages unbound on the GPU only once the work that may read them completed, sampled for the reads that come too late.

use super::*;

impl Memory {
    /// `UMEM_LAZY_UNBIND`: unbinds the stale ranges (`State::stale`) that name chunk `id` between
    /// `from` and `to`, before that memory is freed or handed to another allocation. Queued like any
    /// unbind, so they go in a flush numbered before the chunk's burial (`bury` forces one after them).
    pub(super) fn unbind_stale(&self, st: &mut State, id: u32, from: u64, to: u64) {
        if st.stale.is_empty() { return; }
        let hit: Vec<usize> = st.stale.iter()
            .filter(|(&s, v)| v.chunk == id && v.chunk_off < to && v.chunk_off + (v.end - s) as u64 > from)
            .map(|(&s, _)| s).collect();
        for s in hit {
            // A whole entry is unbound: a part of it outside [from, to) names memory that stays, but
            // nothing reads an unviewed range, so unbinding more than needed is safe.
            self.retire_stale(st, s);
        }
    }

    /// Unbinds the stale entry at `s` (queued), checking its content sample first if it has one.
    pub(super) fn retire_stale(&self, st: &mut State, s: usize) {
        let Some(v) = st.stale.remove(&s) else { return };
        st.stats.unbinds_late += 1;
        if let Some(before) = v.sample {
            self.check_sample(st, s, &v, before);
        }
        let _ = self.queue_bind(st, s, (v.end - s) as u64, vk::DeviceMemory::null(), 0, false);
    }

    /// The stray-write detector: the range's bytes, read through a temporary CPU view of its chunk,
    /// against the hash taken at the unview. A change while no view shows those bytes is a write
    /// through the stale GPU binding (or another GPU write to that memory): counted and logged. It sees
    /// writes only (and only in sampled ranges), never reads through a stale binding.
    pub(super) fn check_sample(&self, st: &mut State, s: usize, v: &Stale, before: u64) {
        let Some(c) = st.chunks.get(&v.chunk) else { return };
        let len = v.end - s;
        let Some(now) = (unsafe { os::hash_sample(&c.handle, v.chunk_off, len) }) else {
            st.stats.stale_checks_failed += 1;
            return;
        };
        st.stats.stale_checks += 1;
        if now == before { return; }
        // Shown at another address meanwhile (the title may write it there): not a stray write.
        let (lo, hi) = (v.chunk_off, v.chunk_off + len as u64);
        let elsewhere = st.maps.values().any(|m| m.chunk == v.chunk && m.chunk_off < hi && m.chunk_off + m.len > lo);
        if elsewhere {
            st.stats.stale_changed_viewed += 1;
        } else {
            st.stats.stale_strays += 1;
            if st.stats.stale_strays <= 16 {
                self.log(&format!("umem: UMEM_LAZY_UNBIND stray-write detector: {s:#x}+{len:#x} changed while unviewed and shown nowhere ({:.0} ms after its unview): a GPU write through a stale binding?", v.made.elapsed().as_secs_f64() * 1e3));
            }
        }
    }

    /// `UMEM_LAZY_UNBIND`: unbinds the stale ranges older than the window (`UMEM_LAZY_UNBIND_MS`):
    /// an unview is undone on the GPU within that bound, unless a bind of the range replaced it first.
    pub(crate) fn expire_stale(&self, st: &mut State) {
        let window = crate::binds::lazy_unbind_window();
        let now = std::time::Instant::now();
        while let Some(&(t, s)) = st.stale_age.front() {
            if now.duration_since(t) < window { break; }
            st.stale_age.pop_front();
            // Gone (replaced, unbound) or made again since (then a younger queue entry stands for it).
            if st.stale.get(&s).is_some_and(|v| v.made == t) {
                self.retire_stale(st, s);
            }
        }
    }
}
