//! Resolution of the accesses the renderer builds to replicas (replica.rs; ARCHITECTURE.md 13.2,
//! the resolver's role for this comparison mode): where the renderer resolves a title range for a
//! read, a replica that holds the range whole gives its own address, as larp's shadow buffers do ("a
//! title GPU address inside the buffer is the same offset in its copy"). Writes always get the
//! title window. Resolved when the access is built, never per shader read.
//!
//! The places (the hooks one resolver would replace):
//! * **Slot buffer views** (`descjob::BufJob`, made in three places: `write_buffer_at`
//!   (bufview.rs), the fast aside path (`write_aligned_buf_aside`, slotwrite.rs), the parallel slot
//!   commit (`commit_prepared_chunks`, live/slots.rs)): `replica_buf_job` before the job goes. A
//!   read-only view (SRV, CBV) a replica holds whole carries the replica's address
//!   (`BufJob::replica`); an unordered view ends the replicas under it and gets the window.
//! * **Vertex and index buffers, root constant views, copy sources**: `replica_read` on the serial
//!   path (draw.rs, opwatch.rs), `Table::cover` in the parallel recorders (live/execworker.rs).
//!
//! The slots' views are kept (`Replicas::slots`, the last buffer view written at each slot, through
//! `run_job` and the fast paths; a null slot forgets it): the resolution token of this mode. A
//! replica made or let go resolves again, in queue order (`run_job`: the slot scopes of C9.4),
//! every view its range concerns: onto a new replica at the selection, back to the window at
//! `replica_settle` before the piece is given back. The live slot cache keeps the title's words;
//! what the slot shows is the job written last. Rule 32 under STRICT (`replica_check_views`): no
//! view names an address no live replica gives.
use super::replica::{PAGE, Replica};
use crate::descjob::{BufJob, Job};
use ash::vk;
use std::sync::atomic::AtomicU64;
use umem::replica::Evict;

/// Reads of the lists recorded in parallel retargeted to a copy, since the start.
pub(crate) static WORKER_READS: AtomicU64 = AtomicU64::new(0);

/// As much as a constant view can hold (4,096 four-word constants): what a root constant view may
/// read, so what a copy must cover for one to be retargeted.
pub(crate) const ROOT_CBV: u64 = 64 << 10;

/// Whether a buffer view only reads: a shader view or a constant view, the kinds a copy may serve.
#[inline]
pub(crate) fn reads(j: &BufJob) -> bool {
    j.cbv || j.kind == 0
}

/// The copies as the recorders look them up (an immutable snapshot, remade when copies change).
#[derive(Default)]
pub(crate) struct Table {
    /// (start, end, buffer, offset, device address), by start; copies do not overlap.
    spans: Vec<(u64, u64, vk::Buffer, u64, u64)>,
    /// (device address, length, start), by device address.
    by_da: Vec<(u64, u64, u64)>,
}

impl Table {
    pub(crate) fn of<'a>(copies: impl Iterator<Item = &'a Replica>) -> Table {
        let spans: Vec<_> = copies.map(|c| (c.start, c.end, c.piece.buffer, c.piece.offset, c.piece.device_address)).collect();
        let mut by_da: Vec<_> = spans.iter().map(|s| (s.4, s.1 - s.0, s.0)).collect();
        by_da.sort_unstable();
        Table { spans, by_da }
    }

    /// The copy's location of `[addr, addr + len)` when one copy holds it whole.
    #[inline]
    pub(crate) fn cover(&self, addr: u64, len: u64) -> Option<umem::GpuLocation> {
        if self.spans.is_empty() {
            return None;
        }
        let k = self.spans.partition_point(|s| s.0 <= addr);
        let s = self.spans.get(k.checked_sub(1)?)?;
        (addr.checked_add(len.max(1))? <= s.1).then(|| umem::GpuLocation { buffer: s.2, offset: s.3 + (addr - s.0), device_address: s.4 + (addr - s.0), remaining: s.1 - addr })
    }

    /// Whether a copy holds a byte of `[addr, addr + len)`.
    pub(crate) fn overlaps(&self, addr: u64, len: u64) -> bool {
        let end = addr.saturating_add(len);
        let k = self.spans.partition_point(|s| s.0 < end);
        k > 0 && self.spans[k - 1].1 > addr
    }

    /// The start of the copy whose memory holds device address `da`.
    pub(crate) fn start_of(&self, da: u64) -> Option<u64> {
        let k = self.by_da.partition_point(|s| s.0 <= da);
        let s = self.by_da.get(k.checked_sub(1)?)?;
        (da < s.0 + s.1).then_some(s.2)
    }
}

impl super::replica::Replicas {
    /// The slots' buffer views are tracked: copies may exist.
    #[inline]
    pub(crate) fn tracking(&self) -> bool {
        self.on || umem::replica::replicas_on()
    }
}

impl crate::VulkanBackend {
    /// A buffer view about to be written at its slot (module note): an unordered one ends the
    /// copies under it, a read-only one a copy covers whole is pointed at the copy; the slot's view
    /// is kept.
    #[inline]
    pub(crate) fn replica_buf_job(&mut self, j: &mut BufJob) {
        if self.derived.replicas.tracking() {
            self.replica_buf_job_kept(j);
        }
    }

    fn replica_buf_job_kept(&mut self, j: &mut BufJob) {
        j.replica = 0;
        j.replica_len = 0;
        if !reads(j) {
            self.replica_hazard(j.addr, j.len, Evict::Unordered);
        } else if let Some(l) = self.derived.replicas.table.cover(j.addr, j.len) {
            j.replica = l.device_address;
            j.replica_len = l.remaining;
            self.derived.replicas.stats.retargeted[0] += 1;
        }
        self.derived.replicas.slots.insert(j.index, *j);
    }

    /// `run_job`'s part: a buffer view is what its slot shows now; a null slot shows none.
    pub(crate) fn replica_slot_job(&mut self, job: &Job) {
        match job {
            Job::Buf(b) => {
                self.derived.replicas.slots.insert(b.index, *b);
            }
            Job::Null { index, .. } => {
                self.derived.replicas.slots.remove(index);
            }
            // (A slot the card expands is forgotten at its expansion, expand.rs `xp_slot`.)
            Job::Bytes { .. } | Job::Expand { .. } | Job::Row { .. } | Job::Expands { .. } | Job::Ask { .. } => {}
        }
    }

    /// An image's descriptor was written at slot `index` (bindings 0 and 1): a buffer view on the
    /// window there is forgotten. One on a copy is kept: its bindings (4 to 6) still name the copy,
    /// and are written back to the window when the copy goes.
    pub(crate) fn replica_slot_image(&mut self, index: u32) {
        if self.derived.replicas.tracking() && self.derived.replicas.slots.get(&index).is_some_and(|j| j.replica == 0) {
            self.derived.replicas.slots.remove(&index);
        }
    }

    /// Writes again, in queue order (`run_job`), the slots' views `which` selects, onto `to(view)`
    /// (a copy's address and the bytes it holds from there; None: the window). The stride entries
    /// are left alone (they name the title address either way). How many were written.
    pub(crate) fn replica_rewrite_slots(&mut self, which: impl Fn(&BufJob) -> bool, to: impl Fn(&BufJob) -> Option<(u64, u64)>) -> u64 {
        let jobs: Vec<BufJob> = self.derived.replicas.slots.values().filter(|j| which(j)).copied().collect();
        let mut n = 0;
        for j in jobs {
            let (replica, replica_len) = to(&j).unwrap_or((0, 0));
            if replica == j.replica {
                continue;
            }
            self.run_job(Job::Buf(BufJob { replica, replica_len, entry: None, ..j }), false);
            n += 1;
        }
        n
    }

    /// A read of `[addr, addr + len)` a copy covers whole (vertex and index buffers `kind` 1, root
    /// constant views 2, copy sources 3): the copy's location, counted, the pages noted as read
    /// (usage.rs, the history the selection reads).
    pub(crate) fn replica_read(&mut self, addr: u64, len: u64, kind: usize) -> Option<umem::GpuLocation> {
        if self.derived.replicas.live.is_empty() {
            return None;
        }
        let l = self.derived.replicas.table.cover(addr, len)?;
        crate::maporder::check(addr, len);
        crate::usage::note(addr, len);
        self.derived.replicas.stats.retargeted[kind] += 1;
        Some(l)
    }

    /// A root constant view at `addr`: the copy's address when a copy holds what it may read.
    pub(crate) fn replica_root_cbv(&mut self, addr: u64) -> Option<u64> {
        self.replica_read(addr, ROOT_CBV, 2).map(|l| l.device_address)
    }

    /// A vertex or index buffer: `span`, on a copy that covers it whole.
    pub(crate) fn read_span(&mut self, addr: u64, len: u64, what: &'static str) -> Option<umem::GpuLocation> {
        match self.replica_read(addr, len, 1) {
            Some(l) => Some(l),
            None => self.span(addr, len, what),
        }
    }

    /// Title memory `[addr, addr + len)` as one GPU range (`TitleMemory::locate_span`). When the range runs past the
    /// run of its buffer object, the bytes past the run are not the title's next bytes: counted as `what` (rule 5).
    /// The caller must then bind or use at most `remaining` bytes, or refuse the operation; a caller that reads by
    /// raw device address past the run reads another object's bytes (spans review #8, #9).
    pub(crate) fn span(&mut self, addr: u64, len: u64, what: &'static str) -> Option<umem::GpuLocation> {
        let l = self.tm.as_ref().and_then(|t| t.locate_span(addr, len))?;
        if l.remaining < len {
            self.note(what, || format!("{addr:#x}+{len:#x} run {:#x}", l.remaining));
        }
        Some(l)
    }

    /// A parallel chunk's pre-pass (`live/execpar.rs`): a root view set in its list at `addr`, slot
    /// `slot`, that a program of the list (`pipes`) takes as an unordered view, ends the copies under
    /// it before the chunk is recorded (its recorders cannot end one).
    pub(crate) fn replica_list_root_view(&mut self, slot: u32, addr: u64, pipes: &[u64]) {
        if addr == 0 || !self.derived.replicas.table.overlaps(addr, PAGE) {
            return;
        }
        let uav = pipes.iter().filter_map(|p| self.built.get(p)).any(|b| b.trs.iter().any(|t| t.roots.iter().any(|&(c, s)| c == 'u' && s == slot)));
        if uav {
            self.replica_hazard(addr, PAGE, Evict::Unordered);
        }
    }

    /// Rule 32 (STRICT): every slot view on a copy names the address a live copy gives for the
    /// view's range (none names a copy that left or a piece given back).
    pub(crate) fn replica_check_views(&mut self, _gone: &[(u64, u64)]) {
        let table = &self.derived.replicas.table;
        let mut bad = 0u64;
        let mut first = None;
        for j in self.derived.replicas.slots.values().filter(|j| j.replica != 0) {
            if table.cover(j.addr, j.len).is_none_or(|l| l.device_address != j.replica) {
                bad += 1;
                first.get_or_insert(*j);
            }
        }
        if let Some(j) = first {
            umem::loud::fail("replicas: a slot view names a replica that left or does not hold the view", || format!("{bad} views; slot {} {:#x}+{:#x} at {:#x}", j.index, j.addr, j.len, j.replica));
        }
    }
}
