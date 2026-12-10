//! Descriptor bytes made aside: the port of boxon-gpu-vk's heap sync thread (descriptor/sync.rs
//! `begin_sync_heaps` / `SyncedHeaps`, `sync_aside`: the per-slot `HostHeap::make_at` work of a
//! submission on a thread of its own, beside the preparing, waited for before the lists go to the
//! queue).
//!
//! `write_view` is split in two. The state part (what the slot shows: `slot_set`, `show_image`,
//! twins, exact homes, the stride table's `buffer_slots` and `view_addr`, placed images made,
//! superseded or refused, `uncache`) stays on the renderer, in slot order. The bytes part becomes
//! a [`Job`]: a descriptor written as given, a slot nulled in every binding, or a buffer view to
//! locate in umem's lookup (`locate_span`, lock-free), cut (`view_range`) and make with
//! vkGetDescriptorEXT. While an Execute's index slots are written (`aside_begin` ..
//! `aside_hand_off`) the jobs are collected; the helper thread runs them while the renderer
//! records the Execute's lists. Every write the renderer makes after that (in-list slots,
//! supersedes, whatever comes between Executes) is collected behind them and goes to the helper
//! as the next batch with the next submission (`flush_held`, every submission goes through it),
//! so the descriptor buffer gets the writes in the renderer's order. The submission thread waits
//! for the helper's round before vkQueueSubmit (`Ticket`); the renderer waits (`aside_join`) only
//! without a submission thread, when the descriptor buffers change, and at teardown. A first try
//! that joined on the renderer at `flush_held` gained little: an Execute records ~0.6 ms after
//! its index slots, the helper took 2.3 ms (perf-8 n1: 9 ms a present waited).
//!
//! The order rule: from the first hand-off on, nothing is written straight into the mapped
//! buffers until a join (`Aside::collecting` goes off only in `aside_join`). The jobs hold bytes
//! made earlier (a snapshot), so a later write that ran ahead of the helper would be overwritten
//! by the batch's older bytes for the same slot. Until 2026-11-28 a submission turned collecting
//! off (`aside_send(false)`), and a setup flush in the middle of an Execute (the fill ring or the
//! setup job full while textures stream in) left the rest of that Execute's slot writes to
//! overtake the helper (audit A0: 619 jobs and 4,282 byte writes in 135 s). boxon-gpu-vk
//! needs no such rule: its sync thread and its recording threads each make a host slot from the
//! title's record as it is at that moment, under the slot's lock (`HostHeap::mirror`,
//! descriptor/host.rs:3131, `self.made.lock(index)` at 3170), so whoever writes last writes the
//! newest. vkback's jobs are not made from the record at run time, so the order is kept by one
//! stream instead; joining the helper before each direct write would keep it too, but puts the
//! helper's time back on the renderer in exactly the Executes that stream textures.
//!
//! Guards carried over from boxon-gpu-vk: the work is done before the submission that reads it
//! (`SyncedHeaps::drop` waits for the round); nothing of the recording reads the bytes (as there:
//! "nothing of the preparing looks at them"). Left out: boxon-gpu-vk's early rounds
//! (`BOXON_HEAP_SYNC_EARLY`): vkback gets the slots with the Execute, there is nothing to make
//! before it. Image descriptors are made on the renderer (the job holds their bytes): an image
//! view is destroyed by the renderer, a job holding only its handle could outlive it.
//!
//! Only with direct descriptors (`use_direct_descriptors`) and batched submission.
//!
//! Where the bytes go (2026-12-06, contract C4, slotstore.rs): not into the buffers the GPU reads
//! but into the slot store, the host copy with a dirty bit per block. A batch for the helper that
//! belongs to a submission asks for a **gather** after its jobs: the changed blocks go to staging
//! and come back to the submission through its `Ticket` as the slot update the submission begins
//! with. The order rule above is about the store now (a snapshot run late would put older bytes
//! over newer ones in the store); it is unchanged.

use crate::*;
use std::sync::{Arc, Condvar, Mutex};

/// The located part of a buffer view (`write_buffer` after its stride table, address-0 and
/// alignment checks).
#[derive(Clone, Copy)]
pub(crate) struct BufJob {
    pub index: u32,
    /// 0 SRV, 1 UAV (ignored for a CBV).
    pub kind: u32,
    pub cbv: bool,
    /// The raw twin (`write_twin`): buffer views, not CBVs.
    pub twin: bool,
    pub addr: u64,
    pub len: u64,
    /// The texel form (`write_texel`): SRV or UAV, DXGI format.
    pub texel: Option<(bool, u32)>,
    /// The slot's t255 stride entry, written with its view address (`addr`, 0 for a CBV) into
    /// the stride table (`write_buffer`): one job, not two byte jobs beside this one.
    pub entry: Option<u32>,
    /// A read-only view (SRV, CBV) a replica holds whole (derived/resolve.rs): the replica's
    /// device address of `addr` and the bytes it holds from there. 0: the title window (every
    /// unordered view, every view no replica holds, and always with `UMEM_CARD_COPY_MB=0`).
    /// Resolved by the renderer in queue order when it makes the job, so the job's content
    /// (`job_print`) says which.
    pub replica: u64,
    pub replica_len: u64,
}

#[derive(Clone, Copy)]
pub(crate) enum Job {
    /// Bytes at an offset of buffer `sel` (0 resources, 1 samplers, 2 stride table).
    Bytes { sel: u8, len: u8, off: u64, data: [u8; crate::DESC_MAX] },
    /// Null descriptors in every binding of the slot and its raw twin (`write_null_slot`),
    /// optionally zeroing its t255 stride and view-address entries in the same job.
    Null { index: u32, zero_stride: bool },
    Buf(BufJob),
    /// Pass B v2: title slot `slot` is expanded on the card from `rec` (slotstore/rows.rs `OP_*`).
    Expand { slot: u32, rec: [u32; 4] },
    /// Pass B v2: the row of view-table entry `entry` changes state.
    Row { entry: u32, op: crate::slotstore::rows::RowOp },
    /// Pass B v2 step F: `n` entry records, each (slot, entry, generation), of slots of one
    /// shard, in the order made (`Aside::collect_expand`: the route scan's records, a sixth of
    /// the jobs and no copy of a job's bytes per record).
    Expands { n: u8, recs: [[u32; 3]; 6] },
    /// Pass B v2 step F: the stream reached the renderer's question of `round` about rows' slot
    /// counts (slotstore/rows.rs `Asks`): the next gather answers it.
    Ask { round: u32 },
}

/// What a buffer job found.
#[derive(PartialEq, Eq)]
pub(crate) enum Located {
    Yes,
    /// Over memory that is not committed: nulled.
    Uncommitted,
    /// Nothing left after the cut: nulled.
    Short,
}

/// The kind a buffer view over memory umem does not back is counted as (one place for the
/// renderer's `write_buffer` and the jobs made aside): readable memory (CPU-attribute allocations,
/// which would need boxon-gpu-vk's shadow copy) or no memory at all (stale words, unfilled
/// descriptors: boxon-gpu-vk `buffer_srv` finds no shadow and nulls them too; parity-4 7edb71ad).
pub(crate) fn uncommitted_kind(addr: u64) -> &'static str {
    if crate::live::peek_small(addr, &mut [0u8; 4]) {
        "buffer view over memory umem does not back (CPU memory, null)"
    } else {
        "buffer view over no memory (null)"
    }
}

/// A job that found its memory not committed (`Located::Uncommitted`): counted by kind, with the
/// view's address, length and slot (`where`: made aside, collected).
fn note_uncommitted(notes: &mut Notes, j: &Job, at: &str) {
    if let Job::Buf(b) = j {
        let what = if b.cbv { "CBV" } else if b.kind == 0 { "SRV" } else { "UAV" };
        let tl = umem::timeline::hole("buffer view over no title memory (made aside)", b.addr);
        notes.note(uncommitted_kind(b.addr), || format!("{what} {:#x} len {} slot {} ({at}) {tl}", b.addr, b.len, b.index));
    }
}

/// Issues found off the renderer, merged into `issues` later (`aside_begin`).
#[derive(Default)]
pub(crate) struct Notes(Vec<(&'static str, u64, String)>);

impl Notes {
    pub fn note(&mut self, cat: &'static str, ex: impl FnOnce() -> String) {
        match self.0.iter_mut().find(|e| std::ptr::eq(e.0, cat)) {
            Some(e) => e.1 += 1,
            None => self.0.push((cat, 1, ex())),
        }
    }

    fn add(&mut self, other: Notes) {
        for (k, c, d) in other.0 {
            match self.0.iter_mut().find(|e| std::ptr::eq(e.0, k)) {
                Some(e) => e.1 += c,
                None => self.0.push((k, c, d)),
            }
        }
    }
}

/// What the bytes part needs of the backend: fixed once descriptors are direct.
pub(crate) struct Ctx {
    /// The slot store: the host copies of the resource and sampler descriptor buffers and the
    /// stride table (slotstore.rs). None without direct descriptors: jobs then run on the
    /// renderer only, their bytes staged (`queue_write`).
    store: Option<Arc<crate::slotstore::Store>>,
    boff: [u64; 7],
    dsz: [u64; 7],
    /// Slots per binding (`desc_counts`).
    cnt: [u32; 7],
    null: [Blob; 7],
    dbx: ash::ext::descriptor_buffer::Device,
    /// maxStorageBufferRange, maxUniformBufferRange, maxTexelBufferElements.
    lim: [u64; 3],
}

/// `binding`: 2 UTB, 3 STB, 4/5 SSBO, 6 UBO. `addr` 0 gives the null descriptor.
pub(crate) fn buf_blob(dbx: &ash::ext::descriptor_buffer::Device, dsz: &[u64; 7], binding: u32, addr: u64, range: u64, format: vk::Format) -> Blob {
    let ai = vk::DescriptorAddressInfoEXT::default().address(addr).range(range).format(format);
    let (ty, data) = match binding {
        2 => (vk::DescriptorType::UNIFORM_TEXEL_BUFFER, vk::DescriptorDataEXT { p_uniform_texel_buffer: &ai }),
        3 => (vk::DescriptorType::STORAGE_TEXEL_BUFFER, vk::DescriptorDataEXT { p_storage_texel_buffer: &ai }),
        4 | 5 => (vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorDataEXT { p_storage_buffer: &ai }),
        _ => (vk::DescriptorType::UNIFORM_BUFFER, vk::DescriptorDataEXT { p_uniform_buffer: &ai }),
    };
    let mut out = Blob::new(dsz[binding as usize]);
    let g = vk::DescriptorGetInfoEXT::default().ty(ty).data(data);
    unsafe { dbx.get_descriptor(&g, &mut out) };
    out
}

type Sink<'a> = dyn FnMut(u8, u64, &[u8]) + 'a;

impl Ctx {
    fn desc(&self, out: &mut Sink, binding: u32, index: u32, blob: &[u8]) {
        // As `queue_desc`: not past the binding's slots (counted, desccheck.rs).
        if !crate::desccheck::check_slot(binding, index, self.cnt[binding as usize]) {
            return;
        }
        crate::note_virtual_desc(index);
        out(0, self.boff[binding as usize] + u64::from(index) * self.dsz[binding as usize], blob);
    }

    /// Into the slot store (direct descriptors only).
    fn write(&self, sel: u8, off: u64, bytes: &[u8]) {
        match &self.store {
            Some(s) => s.write(sel, off, bytes),
            None => {
                umem::loud::invariant("descriptor job made aside without a slot store (bytes not written)", || format!("vkback: buffer {sel} +{off:#x} len {}", bytes.len()));
            }
        }
    }

    /// Runs `job`, its bytes going to `out`.
    pub(crate) fn run(&self, job: &Job, mem: Option<&umem::Memory>, out: &mut Sink, notes: &mut Notes) -> Located {
        match job {
            Job::Bytes { sel, len, off, data } => out(*sel, *off, &data[..*len as usize]),
            &Job::Null { index, zero_stride } => {
                if zero_stride {
                    out(2, u64::from(index) * 4, &0u32.to_le_bytes());
                    out(2, VIEW_ADDRESSES + u64::from(index) * 8, &0u64.to_le_bytes());
                }
                self.null_slot(out, index);
            }
            Job::Buf(b) => {
                // `XUMA_WRING`: a view a program can store through, by title address.
                if b.kind == 1 && !b.cbv && umem::wring::on() {
                    umem::wring::note(umem::wring::STORE_VIEW, b.addr, b.len, u64::from(b.index), 0);
                }
                // Pass B v2 step C: built on the card from one record, where the card can.
                if self.buf_on_card(b, mem, notes) {
                    return Located::Yes;
                }
                if let Some(e) = b.entry {
                    let va = if b.cbv { 0 } else { b.addr };
                    out(2, u64::from(b.index) * 4, &e.to_le_bytes());
                    out(2, VIEW_ADDRESSES + u64::from(b.index) * 8, &va.to_le_bytes());
                    if let Some(at) = crate::view_size_at(b.index) {
                        out(2, at, &crate::view_size_word(b.len).to_le_bytes());
                    }
                }
                return self.buf_view(b, mem, out, notes);
            }
            // (Not bytes: the store's records and row table, which exist only with the store.)
            &Job::Expand { slot, rec } => match &self.store {
                Some(s) => s.expand(slot, rec),
                None => {
                    umem::loud::invariant("slot expansion job without a slot store (not applied)", || format!("vkback: slot {slot} {rec:x?}"));
                }
            },
            &Job::Row { entry, op } => match &self.store {
                Some(s) => s.row(entry, op),
                None => {
                    umem::loud::invariant("slot expansion job without a slot store (not applied)", || format!("vkback: entry {entry} {op:?}"));
                }
            },
            Job::Expands { n, recs } => match &self.store {
                Some(s) => {
                    for r in &recs[..usize::from(*n)] {
                        s.expand(r[0], crate::slotstore::rows::entry_record(r[1], r[2]));
                    }
                }
                None => {
                    umem::loud::invariant("slot expansion job without a slot store (not applied)", || format!("vkback: {n} records"));
                }
            },
            &Job::Ask { round } => {
                if let Some(s) = &self.store {
                    s.ask_reached(round);
                }
            }
        }
        Located::Yes
    }

    /// Pass B v2 step C (slotstore/rows.rs `OP_BUFFER`): the buffer view of `j` as one record
    /// the card builds its descriptors from, instead of the driver's calls and the store's
    /// writes here. Only a view the card's descriptor says whole: of a title slot, on the window
    /// (no replica), committed and not cut at its run's or the device's end, in whole dwords,
    /// with the raw twin and no texel form. What this job decides stays decided here (the
    /// lookup); every other view keeps the bytes path below, counted by cause.
    fn buf_on_card(&self, j: &BufJob, mem: Option<&umem::Memory>, notes: &mut Notes) -> bool {
        let Some((store, (window, slots))) = self.store.as_ref().and_then(|s| Some((s, s.expands_buffers()?))) else { return false };
        if j.index >= slots {
            return false;
        }
        let entry = j.entry.unwrap_or(0);
        if j.replica != 0 || j.texel.is_some() || (!j.cbv && !j.twin) || j.len % 4 != 0 || j.len < 4 || entry > 0xffff || (j.cbv && entry != 0) {
            notes.note("slot expansion: buffer view kept on the renderer's job (a replica, a texel form, no raw twin, or not in whole dwords)", || format!("slot {} {:#x}+{:#x}", j.index, j.addr, j.len));
            return false;
        }
        let limit = if j.cbv { self.lim[0].min(self.lim[1]) } else { self.lim[0] };
        let Some(loc) = mem.and_then(|m| m.locate_span(j.addr as usize, j.len)) else {
            // (Not committed: the bytes path nulls the slot and says so.)
            return false;
        };
        if loc.remaining < j.len || j.len > limit || j.len >> 31 != 0 {
            notes.note("slot expansion: buffer view kept on the renderer's job (cut at its run's end or the device's limit)", || format!("slot {} {:#x}+{:#x} run {:#x}", j.index, j.addr, j.len, loc.remaining));
            return false;
        }
        if loc.device_address != window.wrapping_add(j.addr) {
            // The card would build another address than the lookup's: never sent, said aloud.
            umem::loud::invariant("slot expansion: a buffer view's device address is not the title window's plus its address (kept on the renderer's job)", || format!("vkback: {:#x} at {:#x}, window {window:#x}", j.addr, loc.device_address));
            return false;
        }
        crate::maporder::check(j.addr, j.len);
        let kind = if j.cbv { 0 } else if j.kind == 0 { 1 } else { 2 };
        store.expand(j.index, crate::slotstore::rows::buffer_record(kind, entry, j.addr, j.len as u32));
        true
    }

    /// `write_null_slot`'s bytes: null descriptors in every binding (and the raw twin's).
    fn null_slot(&self, out: &mut Sink, index: u32) {
        for b in 0..7u32 {
            let blob = self.null[b as usize];
            self.desc(out, b, index, &blob);
            if b == 4 || b == 5 {
                self.desc(out, b, index + RAW_TWIN, &blob);
            }
        }
    }

    /// `write_buffer` from `locate_span` on, then `write_twin` and `write_texel` (moved here from
    /// bufview.rs unchanged but for the sink).
    fn buf_view(&self, j: &BufJob, mem: Option<&umem::Memory>, out: &mut Sink, notes: &mut Notes) -> Located {
        let (index, addr, len) = (j.index, j.addr, j.len);
        crate::maporder::check(addr, len);
        // A replica holds the view whole: its address, nothing of the window (derived/resolve.rs).
        let replica = (j.replica != 0).then_some(umem::GpuLocation { buffer: vk::Buffer::null(), offset: 0, device_address: j.replica, remaining: j.replica_len });
        let Some(loc) = replica.or_else(|| mem.and_then(|m| m.locate_span(addr as usize, len))) else {
            // Null, not the slot's previous view.
            self.null_slot(out, index);
            return Located::Uncommitted;
        };
        // Cut at the run and the device's limit, counted (`view_range`); nothing left: null.
        let Some(range) = self.view_range(notes, index, addr, len, &loc, RangeKind::Storage) else {
            self.null_slot(out, index);
            return Located::Short;
        };
        // The view's descriptors, each made once: an SRV is one storage-buffer descriptor (slot), a
        // UAV the same bytes in bindings 5 and 4 (and its raw twin's, `write_twin`), a CBV a
        // uniform-buffer descriptor plus the storage-buffer one of its raw twin. Bindings 4 and 5
        // are both STORAGE_BUFFER of one size (`dsz`), so their descriptors are the same bytes.
        let ssbo = buf_blob(&self.dbx, &self.dsz, 4, loc.device_address, range, vk::Format::UNDEFINED);
        if j.cbv {
            // (maxUniformBufferRange may be below the storage limit: its own cut.)
            let urange = self.view_range(notes, index, addr, len, &loc, RangeKind::Uniform).unwrap_or(0);
            let ubo = if urange == 0 { self.null[6] } else { buf_blob(&self.dbx, &self.dsz, 6, loc.device_address, urange, vk::Format::UNDEFINED) };
            self.desc(out, 6, index, &ubo);
            self.desc(out, 4, index + RAW_TWIN, &ssbo);
        } else if j.kind == 0 {
            self.desc(out, 4, index, &ssbo);
        } else {
            self.desc(out, 5, index, &ssbo);
            self.desc(out, 4, index, &ssbo);
        }
        if j.twin {
            // `write_twin`: the twin views the same bytes.
            self.desc(out, 4, index + RAW_TWIN, &ssbo);
            let rw = if j.kind == 1 { ssbo } else { self.null[5] };
            self.desc(out, 5, index + RAW_TWIN, &rw);
        }
        if let Some((srv, format)) = j.texel {
            // `write_texel` (the view is on 4 bytes and committed).
            if let Some((vf, bytes)) = fmt::dxgi(format, false) {
                let b = if srv { 2 } else { 3 };
                let blob = match self.view_range(notes, index, loc.device_address, len, &loc, RangeKind::Texel(bytes)) {
                    Some(range) => buf_blob(&self.dbx, &self.dsz, b, loc.device_address, range, vf),
                    None => self.null[b as usize],
                };
                self.desc(out, b, index, &blob);
            }
        }
        Located::Yes
    }

    /// The range a buffer view of `len` bytes at `addr` (located at `loc`, `locate_span`) is bound with: cut at the end
    /// of its run, then at the device's limit for its descriptor kind (as vkd3d-proton's resource.c:8401 and 6353).
    /// Every cut is counted (rule 5): past the run the view reads 0 (robustness2), the console's view would read the
    /// title's next bytes; past a device limit it cannot be expressed at all. `None` when nothing is left (a view
    /// shorter than one element): the caller writes a null descriptor, since a range of 0 or one widened to 4 bytes
    /// would read the next object's bytes (spans review #1, #3). The raw twin shares the view's storage descriptor.
    fn view_range(&self, notes: &mut Notes, index: u32, addr: u64, len: u64, loc: &umem::GpuLocation, kind: RangeKind) -> Option<u64> {
        let mut range = len.min(loc.remaining);
        if len > loc.remaining && !matches!(kind, RangeKind::Uniform) {
            let what = match (kind, len > 4 << 20) {
                (RangeKind::Texel(_), _) => "buffer view cut at the end of its buffer object (texel view)",
                (_, true) => "buffer view cut at the end of its buffer object (view over 4 MiB)",
                _ => "buffer view cut at the end of its buffer object",
            };
            notes.note(what, || format!("slot {index} {addr:#x}+{len:#x} kept {:#x}", loc.remaining));
        }
        let (limit, unit) = match kind {
            RangeKind::Storage => (self.lim[0], 4),
            RangeKind::Uniform => (self.lim[1], 4),
            RangeKind::Texel(b) => (self.lim[2] * u64::from(b), u64::from(b)),
        };
        if range > limit {
            notes.note("buffer view clamped to the device's range limit", || format!("slot {index} {addr:#x}+{range:#x} {kind:?} limit {limit:#x}"));
            range = limit - limit % unit;
        }
        if range < unit {
            if !matches!(kind, RangeKind::Uniform) {
                notes.note("buffer view shorter than one element after the cut (null)", || format!("slot {index} {addr:#x}+{len:#x} run {:#x} {kind:?}", loc.remaining));
            }
            return None;
        }
        Some(range)
    }
}

enum BatchJobs {
    Flat(Vec<Job>),
    Sharded([Vec<Job>; DESC_SHARDS]),
}

impl BatchJobs {
    fn len(&self) -> usize {
        match self {
            BatchJobs::Flat(v) => v.len(),
            BatchJobs::Sharded(s) => s.iter().map(Vec::len).sum(),
        }
    }
}

/// One Execute's jobs for the helper.
struct Batch {
    ctx: Arc<Ctx>,
    mem: Option<Arc<umem::Memory>>,
    jobs: BatchJobs,
    /// After the jobs: the slot update of the submission with this serial is gathered from the
    /// store (`Shared::updates`, taken through the round's `Ticket`).
    gather: Option<u64>,
}

#[derive(Default)]
struct Shared {
    queue: std::collections::VecDeque<Batch>,
    sent: u64,
    done: u64,
    notes: Notes,
    /// The helper's time on jobs (ns) and the jobs, since the last `aside_begin`.
    busy: (u64, u64),
    /// Emptied job vectors, for the next batch.
    spare: Vec<Vec<Job>>,
    /// Emptied pre-sharded job vector arrays, for the next sharded batch.
    spare_sharded: Vec<[Vec<Job>; DESC_SHARDS]>,
    /// Microseconds submissions waited for the helper (`Ticket::wait`).
    waited: u64,
    /// Slot updates gathered and not taken yet, by round, oldest first.
    updates: std::collections::VecDeque<(u64, Vec<crate::slotstore::Update>)>,
}

type Helper = Arc<(Mutex<Shared>, Condvar)>;

/// A round of the helper a submission waits for (boxon-gpu-vk `SyncedHeaps`).
pub(crate) struct Ticket(Helper, u64);

/// C9-10: a slot scope begins at `at` (a position among the submission's command buffers); the
/// update of the scope before it is what the round of `ticket` gathered, after `ready` (gathered
/// on the renderer).
pub(crate) struct SlotCut {
    pub(crate) at: usize,
    pub(crate) ticket: Option<Ticket>,
    pub(crate) ready: Vec<crate::slotstore::Update>,
}

/// C9-10: what a job writes, as one number (a slot whose job changes gets other bytes).
/// A fingerprint of `job`'s content (C9.4's scope check: whether a slot's write changes it). A
/// multiply-xorshift mix with a final avalanche: no adversary, and far cheaper than SipHash,
/// which with the map it fed cost 17 ms a frame at the boat (vk269, about three writes a slot).
fn job_print(job: &Job) -> u64 {
    #[inline(always)]
    fn add(h: u64, w: u64) -> u64 {
        let x = (h ^ w).wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^ (x >> 33)
    }
    let h = match job {
        Job::Bytes { sel, len, off, data } => {
            let mut h = add(add(0x5157_0001, u64::from(*sel) << 8 | u64::from(*len)), *off);
            for c in data[..*len as usize].chunks(8) {
                let mut a = [0u8; 8];
                a[..c.len()].copy_from_slice(c);
                h = add(h, u64::from_le_bytes(a));
            }
            h
        }
        Job::Null { index, zero_stride } => add(0x5157_0002, u64::from(*index) << 1 | u64::from(*zero_stride)),
        Job::Buf(b) => {
            let flags = u64::from(b.kind) | u64::from(b.cbv) << 8 | u64::from(b.twin) << 9;
            let texel = b.texel.map_or(0, |(signed, f)| 1 << 40 | u64::from(signed) << 32 | u64::from(f));
            let entry = b.entry.map_or(0, |e| 1 << 32 | u64::from(e));
            let h = add(add(add(0x5157_0003, u64::from(b.index) << 16 | flags), b.addr), b.len);
            let h = add(add(h, texel), entry);
            // (A view on a replica is other content than the same view on the window.)
            if b.replica != 0 { add(add(h, b.replica), b.replica_len) } else { h }
        }
        Job::Expand { slot, rec } => add(add(add(0x5157_0004, u64::from(*slot)), u64::from(rec[0]) << 32 | u64::from(rec[1])), u64::from(rec[2]) << 32 | u64::from(rec[3])),
        Job::Expands { n, recs } => recs[..usize::from(*n)].iter().fold(0x5157_0006, |h, r| add(add(h, u64::from(r[0])), u64::from(r[1]) << 32 | u64::from(r[2]))),
        Job::Ask { round } => add(0x5157_0007, u64::from(*round)),
        Job::Row { entry, op } => {
            use crate::slotstore::rows::RowOp;
            let (k, g) = match op {
                RowOp::Reset => (1u64, 0),
                RowOp::Ready(g) => (2, *g),
                RowOp::Generation(g) => (3, *g),
            };
            add(add(0x5157_0005, u64::from(*entry)), k << 32 | u64::from(g))
        }
    };
    let mut x = h ^ (h >> 33);
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    // (`SlotLast::UNSET` is no content.)
    x.min(SlotLast::UNSET - 1)
}

/// The content last written at each slot and kind of write (C9.4's scope check): flat arrays by
/// slot for the three kinds every slot write makes (its descriptor, by fingerprint; its stride
/// and view address, by value), a map for the rare rest (samplers, entry sizes, shape rows).
#[derive(Default)]
pub(crate) struct SlotLast {
    flat: [Vec<u64>; 3],
    other: crate::fx::HashMap<u64, u64>,
}

impl SlotLast {
    const UNSET: u64 = u64::MAX;

    /// (slot, class) now holds `v`; true when that differs from what it held (or nothing was
    /// written there yet).
    #[inline]
    fn set(&mut self, slot: u32, class: u64, v: u64) -> bool {
        if class < 3 {
            let a = &mut self.flat[class as usize];
            let i = slot as usize;
            if a.len() <= i {
                a.resize((i + 1).next_power_of_two().max(1 << 16), Self::UNSET);
            }
            std::mem::replace(&mut a[i], v) != v
        } else {
            self.other.insert(u64::from(slot) << 3 | class, v) != Some(v)
        }
    }
}

impl Ticket {
    /// Waits until the helper has run the round; the slot updates gathered up to it and not
    /// taken yet, in order (the submission that holds the ticket begins with them).
    pub(crate) fn wait(&self) -> Vec<crate::slotstore::Update> {
        let t0 = std::time::Instant::now();
        let mut s = lock(&self.0);
        while s.done < self.1 {
            s = self.0.1.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.waited += t0.elapsed().as_micros() as u64;
        let mut out = vec![];
        while s.updates.front().is_some_and(|u| u.0 <= self.1) {
            out.extend(s.updates.pop_front().expect("checked").1);
        }
        out
    }
}

/// The renderer's side (`VulkanBackend::aside`).
#[derive(Default)]
pub(crate) struct Aside {
    /// Jobs go to `jobs` instead of being run: from `aside_begin` to the join, across every
    /// batch sent in between (the order rule in the module's text).
    collecting: bool,
    /// A batch is with the helper.
    sent: bool,
    jobs: Vec<Job>,
    /// Pre-sharded queues populated directly during batched slot preparation.
    sharded: [Vec<Job>; DESC_SHARDS],
    /// Route incoming collected jobs directly into `sharded`.
    sharding: bool,
    /// Active caller-local batch nesting depth (`begin_aside_batch` / `flush_aside_batch`).
    batch_depth: u32,
    /// Caller-local buffer used when `begin_aside_batch` runs with `!collecting`.
    batch_local: Vec<Job>,
    ctx: Option<Arc<Ctx>>,
    helper: Option<Helper>,
    /// The helper could not be started: everything runs on the renderer.
    failed: bool,
    /// Issues of the jobs run at the join, merged at the next `aside_begin`.
    notes: Notes,
}

impl Aside {
    #[inline(always)]
    pub(crate) fn is_collecting(&self) -> bool {
        self.collecting
    }

    #[inline(always)]
    pub(crate) fn push_buf(&mut self, b: BufJob) {
        if self.sharding {
            self.sharded[(b.index as usize) & (DESC_SHARDS - 1)].push(Job::Buf(b));
        } else {
            self.jobs.push(Job::Buf(b));
        }
    }

    #[inline(always)]
    pub(crate) fn push_buf_sharded(&mut self, b: BufJob) {
        if self.sharding {
            self.sharded[(b.index as usize) & (DESC_SHARDS - 1)].push(Job::Buf(b));
        } else {
            self.jobs.push(Job::Buf(b));
        }
    }

    #[inline]
    pub(crate) fn reserve_sharded(&mut self, per_shard: usize) {
        if per_shard == 0 || !self.sharding {
            return;
        }
        for v in &mut self.sharded {
            v.reserve(per_shard);
        }
    }

    fn enable_sharding(&mut self, boff: &[u64; 7], dsz: &[u64; 7]) {
        self.sharding = true;
        if !self.jobs.is_empty() {
            for j in self.jobs.drain(..) {
                let s = (slot_key(boff, dsz, &j) as usize) & (DESC_SHARDS - 1);
                self.sharded[s].push(j);
            }
        }
    }

    fn begin_batch(&mut self) {
        self.batch_depth += 1;
        if self.collecting {
            if let Some(ctx) = self.ctx.clone() {
                self.enable_sharding(&ctx.boff, &ctx.dsz);
            }
        }
    }

    fn has_pending(&self) -> bool {
        !self.jobs.is_empty() || (self.sharding && self.sharded.iter().any(|v| !v.is_empty()))
    }

    /// Whether entry records may be collected compactly (`collect_expand`): jobs are collected
    /// by shard.
    #[inline]
    pub(crate) fn compact(&self) -> bool {
        self.collecting && self.sharding && self.ctx.is_some()
    }

    /// The entry record `rec` (slot, entry, generation) is collected behind every job of its
    /// slot's shard made so far: appended to the shard's last job when that is a run of such
    /// records with room, else a new run. Only while `compact`.
    #[inline]
    pub(crate) fn collect_expand(&mut self, rec: [u32; 3]) {
        let v = &mut self.sharded[(rec[0] as usize) & (DESC_SHARDS - 1)];
        if let Some(Job::Expands { n, recs }) = v.last_mut()
            && usize::from(*n) < recs.len()
        {
            recs[usize::from(*n)] = rec;
            *n += 1;
            return;
        }
        let mut recs = [[0u32; 3]; 6];
        recs[0] = rec;
        v.push(Job::Expands { n: 1, recs });
    }

    /// `job` is collected (true) or the caller runs it now.
    pub(crate) fn collect(&mut self, job: Job) -> bool {
        if self.collecting {
            if self.sharding {
                if let Some(ctx) = &self.ctx {
                    let s = (slot_key(&ctx.boff, &ctx.dsz, &job) as usize) & (DESC_SHARDS - 1);
                    self.sharded[s].push(job);
                    return true;
                }
            }
            self.jobs.push(job);
        }
        self.collecting
    }

    /// The collected jobs as the next batch for the helper (`into`: an emptied vector to collect
    /// into from here on), None when there is nothing to send. Collecting stays as it is: what
    /// is written while the helper has this batch must come after it.
    fn take_batch(&mut self, into: impl FnOnce() -> Vec<Job>) -> Option<Vec<Job>> {
        if !self.collecting || self.jobs.is_empty() {
            return None;
        }
        self.sent = true;
        Some(std::mem::replace(&mut self.jobs, into()))
    }

    fn take_batch_jobs(
        &mut self,
        into_flat: impl FnOnce() -> Vec<Job>,
        into_sharded: impl FnOnce() -> [Vec<Job>; DESC_SHARDS],
    ) -> Option<BatchJobs> {
        if !self.collecting {
            return None;
        }
        if self.sharding {
            if self.sharded.iter().all(Vec::is_empty) {
                return None;
            }
            self.sent = true;
            return Some(BatchJobs::Sharded(std::mem::replace(&mut self.sharded, into_sharded())));
        }
        self.take_batch(into_flat).map(BatchJobs::Flat)
    }
}


fn lock(h: &Helper) -> std::sync::MutexGuard<'_, Shared> {
    umem::lockwait::lock(&h.0).unwrap_or_else(|e| e.into_inner())
}

const DESC_SHARDS: usize = 4;
const PARALLEL_MIN: usize = 256;

/// Maps any descriptor job to the logical resource slot index it affects so jobs targeting the
/// same slot (primary binding, raw twin, stride entry, view address, or null) always stay on one
/// shard in FIFO order while distinct slots run in parallel with disjoint byte writes.
fn slot_key(boff: &[u64; 7], dsz: &[u64; 7], job: &Job) -> u32 {
    match job {
        Job::Null { index, .. } => *index,
        Job::Buf(b) => b.index,
        Job::Expand { slot, .. } => *slot,
        // (Its records are of one shard: `collect_expand`.)
        Job::Expands { recs, .. } => recs[0][0],
        // (A question touches no slot: any thread.)
        Job::Ask { .. } => 0,
        // (With the row's own descriptor writes: one thread, in order.)
        Job::Row { entry, .. } => crate::VIEWS_AT + *entry,
        Job::Bytes { sel, off, .. } => match sel {
            0 => {
                for b in (0..7).rev() {
                    if dsz[b] > 0 && *off >= boff[b] {
                        let idx = ((*off - boff[b]) / dsz[b]) as u32;
                        if (b == 4 || b == 5) && idx >= RAW_TWIN {
                            return idx - RAW_TWIN;
                        }
                        return idx;
                    }
                }
                0
            }
            2 => {
                if *off >= crate::VIEW_SHAPES {
                    ((*off - crate::VIEW_SHAPES) / 16) as u32
                } else if *off >= crate::VIEW_SIZES {
                    crate::VIEWS_AT + ((*off - crate::VIEW_SIZES) / 4) as u32
                } else if *off >= VIEW_ADDRESSES {
                    ((*off - VIEW_ADDRESSES) / 8) as u32
                } else {
                    (*off / 4) as u32
                }
            }
            _ => 0,
        },
    }
}

#[derive(Default)]
struct ShardPool {
    epoch: u64,
    ctx: Option<Arc<Ctx>>,
    mem: Option<Arc<umem::Memory>>,
    shards: [Vec<Job>; DESC_SHARDS - 1],
    notes: [Notes; DESC_SHARDS - 1],
    panicked: [bool; DESC_SHARDS - 1],
    done: usize,
}

fn run_jobs_slice(jobs: &[Job], ctx: &Ctx, mem: Option<&umem::Memory>, notes: &mut Notes) -> bool {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        for j in jobs {
            if ctx.run(j, mem, &mut |s, o, b| ctx.write(s, o, b), notes) == Located::Uncommitted {
                note_uncommitted(notes, j, "made aside");
            }
        }
    }))
    .is_err()
}

fn start_helper() -> Option<Helper> {
    let h: Helper = Arc::new((Mutex::new(Shared::default()), Condvar::new()));
    let h2 = h.clone();
    std::thread::Builder::new()
        .name("vkback-desc".into())
        .spawn(move || {
            let pool: Arc<(Mutex<ShardPool>, Condvar)> = Arc::new((Mutex::new(ShardPool::default()), Condvar::new()));
            for worker in 0..(DESC_SHARDS - 1) {
                let pool_w = pool.clone();
                let _ = std::thread::Builder::new()
                    .name(format!("vkback-desc{}", worker + 1))
                    .spawn(move || {
                        crate::prio::raise();
                        let mut seen = 0u64;
                        loop {
                            let (ctx, mem, mut jobs) = {
                                let mut p = umem::lockwait::lock(&pool_w.0).unwrap_or_else(|e| e.into_inner());
                                while p.epoch == seen {
                                    p = pool_w.1.wait(p).unwrap_or_else(|e| e.into_inner());
                                }
                                seen = p.epoch;
                                (
                                    p.ctx.clone().expect("shard ctx"),
                                    p.mem.clone(),
                                    std::mem::take(&mut p.shards[worker]),
                                )
                            };
                            let mut notes = Notes::default();
                            let panicked = run_jobs_slice(&jobs, &ctx, mem.as_deref(), &mut notes);
                            jobs.clear();
                            let mut p = umem::lockwait::lock(&pool_w.0).unwrap_or_else(|e| e.into_inner());
                            p.shards[worker] = jobs;
                            p.notes[worker] = notes;
                            p.panicked[worker] = panicked;
                            p.done += 1;
                            if p.done == DESC_SHARDS - 1 {
                                pool_w.1.notify_all();
                            }
                        }
                    });
            }
            let mut shard0: Vec<Job> = Vec::new();
            let mut local_shards: [Vec<Job>; DESC_SHARDS - 1] = Default::default();
            loop {
                let batch = {
                    let mut s = lock(&h2);
                    loop {
                        if let Some(b) = s.queue.pop_front() {
                            break b;
                        }
                        s = h2.1.wait(s).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let t0 = std::time::Instant::now();
                let mut notes = Notes::default();
                let ctx = &batch.ctx;
                let mem = batch.mem.as_deref();
                let n = batch.jobs.len() as u64;
                let gather = batch.gather;
                let store = batch.ctx.store.clone();
                let mut panicked = false;
                let mut spare_flat: Option<Vec<Job>> = None;
                let mut spare_sharded: Option<[Vec<Job>; DESC_SHARDS]> = None;

                let run_sharded = |local: &mut [Vec<Job>; DESC_SHARDS - 1], shard0: &[Job], notes: &mut Notes| -> bool {
                    let mut pan = false;
                    {
                        let mut p = umem::lockwait::lock(&pool.0).unwrap_or_else(|e| e.into_inner());
                        p.ctx = Some(ctx.clone());
                        p.mem = batch.mem.clone();
                        for (dst, src) in p.shards.iter_mut().zip(local.iter_mut()) {
                            std::mem::swap(dst, src);
                        }
                        p.panicked = [false; DESC_SHARDS - 1];
                        p.done = 0;
                        p.epoch += 1;
                        pool.1.notify_all();
                    }
                    pan |= run_jobs_slice(shard0, ctx, mem, notes);
                    let mut p = umem::lockwait::lock(&pool.0).unwrap_or_else(|e| e.into_inner());
                    while p.done < DESC_SHARDS - 1 {
                        p = pool.1.wait(p).unwrap_or_else(|e| e.into_inner());
                    }
                    for w in 0..(DESC_SHARDS - 1) {
                        pan |= p.panicked[w];
                        notes.add(std::mem::take(&mut p.notes[w]));
                    }
                    p.ctx = None;
                    p.mem = None;
                    pan
                };

                match batch.jobs {
                    BatchJobs::Flat(mut jobs) => {
                        if jobs.len() < PARALLEL_MIN {
                            panicked = run_jobs_slice(&jobs, ctx, mem, &mut notes);
                        } else {
                            shard0.clear();
                            for v in &mut local_shards {
                                v.clear();
                            }
                            for j in &jobs {
                                let s = (slot_key(&ctx.boff, &ctx.dsz, j) as usize) & (DESC_SHARDS - 1);
                                if s == 0 {
                                    shard0.push(*j);
                                } else {
                                    local_shards[s - 1].push(*j);
                                }
                            }
                            panicked |= run_sharded(&mut local_shards, &shard0, &mut notes);
                        }
                        jobs.clear();
                        spare_flat = Some(jobs);
                    }
                    BatchJobs::Sharded(mut shards) => {
                        if (n as usize) < PARALLEL_MIN {
                            for s in &shards {
                                if !s.is_empty() {
                                    panicked |= run_jobs_slice(s, ctx, mem, &mut notes);
                                }
                            }
                        } else {
                            let (s0, rest) = shards.split_first_mut().unwrap();
                            let rest_arr: &mut [Vec<Job>; DESC_SHARDS - 1] = rest.try_into().unwrap();
                            panicked |= run_sharded(rest_arr, s0, &mut notes);
                        }
                        for v in &mut shards {
                            v.clear();
                        }
                        spare_sharded = Some(shards);
                    }
                }
                if panicked {
                    notes.note("descriptor bytes aside: the helper panicked (batch cut short)", String::new);
                }
                // The round's jobs are in the store: the submission's slot update is what changed.
                let update = gather.zip(store).map(|(serial, store)| store.gather(serial)).filter(|u| !u.is_empty());
                let mut s = lock(&h2);
                if let Some(u) = update {
                    let round = s.done + 1;
                    s.updates.push_back((round, u));
                }
                s.notes.add(notes);
                s.busy.0 += t0.elapsed().as_nanos() as u64;
                s.busy.1 += n;
                if let Some(jobs) = spare_flat {
                    s.spare.push(jobs);
                }
                if let Some(shards) = spare_sharded {
                    s.spare_sharded.push(shards);
                }
                s.done += 1;
                h2.1.notify_all();
            }
        })
        .ok()?;
    Some(h)
}

impl VulkanBackend {
    fn desc_ctx(&mut self) -> Arc<Ctx> {
        if let Some(c) = &self.aside.borrow().ctx {
            return c.clone();
        }
        let l = &self.d.limits;
        let ctx = Arc::new(Ctx {
            store: self.slots.clone(),
            boff: std::array::from_fn(|i| self.boff.get(i).copied().unwrap_or(0)),
            dsz: self.dsz,
            cnt: crate::desc_counts(self.cfg.heap_slots),
            null: self.null_blobs,
            dbx: self.dbx.clone(),
            lim: [u64::from(l.max_storage_buffer_range), u64::from(l.max_uniform_buffer_range), u64::from(l.max_texel_buffer_elements)],
        });
        self.aside.borrow_mut().ctx = Some(ctx.clone());
        ctx
    }

    /// The descriptor buffers or null blobs changed: the next `desc_ctx` is made anew.
    pub(crate) fn desc_ctx_reset(&mut self) {
        self.aside_join();
        self.aside.borrow_mut().ctx = None;
    }

    /// Whether a write goes to the jobs (collected, run aside or at the join).
    #[inline]
    pub(crate) fn collecting(&self) -> bool {
        self.aside.borrow().collecting
    }

    /// Buffer `buf`'s place in `Ctx::ptr` (direct descriptors).
    pub(crate) fn sel_of(&self, buf: vk::Buffer) -> Option<u8> {
        if buf == self.dbuf0.buf {
            Some(0)
        } else if buf == self.dbuf1.buf {
            Some(1)
        } else {
            self.strides.as_ref().filter(|b| b.buf == buf).map(|_| 2)
        }
    }

    /// Whether the helper still has a batch to run (one sent, not done): a write made straight
    /// into the mapped buffers now could be overwritten by that batch's older bytes.
    pub(crate) fn aside_in_flight(&self) -> bool {
        let a = self.aside.borrow();
        if !a.sent {
            return false;
        }
        let Some(h) = &a.helper else { return false };
        let s = lock(h);
        s.done < s.sent
    }

    /// Runs `job` now, or collects it while an Execute's slots are made aside.
    pub(crate) fn desc_job(&mut self, job: Job) -> Located {
        self.run_job(job, false)
    }

    /// Pass B v2: title slot `slot` takes the row of entry `e` at `generation` on the card. As
    /// `desc_job(Job::Expand)`, the record collected compactly where jobs are collected by
    /// shard (the route scan's batch): the same slot scope check, the same place in the stream.
    #[inline]
    pub(crate) fn desc_expand(&mut self, slot: u32, e: u32, generation: u32) {
        let job = Job::Expand { slot, rec: crate::slotstore::rows::entry_record(e, generation) };
        if !self.aside.get_mut().compact() || self.derived.replicas.tracking() {
            self.desc_job(job);
            return;
        }
        // (It may open a slot scope, which hands what was collected to the helper: the record
        // is collected behind it.)
        self.slot_scope_check(&job);
        self.aside.get_mut().collect_expand([slot, e, generation]);
    }

    /// C9-10 (contract C9.4): `job` is about to change a slot. If ops of the submission were
    /// recorded since the current slot scope began, they read the slot's earlier content: a new
    /// scope begins here. What was written before goes to the store now and is the earlier scope's
    /// update (`SlotCut`), applied at that scope's start; the command buffer is cut so that the
    /// new scope's update runs between the ops before and after.
    pub(crate) fn slot_scope_check(&mut self, job: &Job) {
        if !self.direct || self.slots.is_none() {
            return;
        }
        // One key per slot and kind of write: its descriptor (a view, a null, the bytes of an image
        // or a sampler), its stride entry, its view address (several writes make one slot).
        let slot = slot_key(&std::array::from_fn(|i| self.boff.get(i).copied().unwrap_or(0)), &self.dsz, job);
        // (Classes: 0 the descriptor, 1 the stride, 2 the view address, 3 a sampler, 4 a
        // view-table entry's size, 5 a shape's row. A stride or a view address is its own value.)
        let value = |data: &[u8; crate::DESC_MAX], len: u8| {
            let mut a = [0u8; 8];
            let n = usize::from(len).min(8);
            a[..n].copy_from_slice(&data[..n]);
            u64::from_le_bytes(a).min(SlotLast::UNSET - 1)
        };
        let (slot, class, v) = match job {
            // Pass B v2: the card writes the slot whole (descriptors, stride, view address): a
            // change of any of the three, and none of them is a value the renderer wrote.
            Job::Expand { slot, .. } => {
                // (No stride or view address is this value: they have 32 and 47 bits.)
                let on_card = SlotLast::UNSET - 1;
                let changed = self.slot_last.set(*slot, 0, job_print(job)) | self.slot_last.set(*slot, 1, on_card) | self.slot_last.set(*slot, 2, on_card);
                if changed && self.scope_ops > 0 {
                    self.open_slot_scope();
                }
                return;
            }
            Job::Bytes { sel: 1, off, .. } => ((off / 32) as u32, 3, job_print(job)),
            Job::Bytes { sel: 2, off, .. } if *off >= crate::VIEW_SHAPES => (slot, 5, job_print(job)),
            Job::Bytes { sel: 2, off, .. } if *off >= crate::VIEW_SIZES => (slot, 4, job_print(job)),
            Job::Bytes { sel: 2, off, data, len } if *off >= VIEW_ADDRESSES => (slot, 2, value(data, *len)),
            Job::Bytes { sel: 2, data, len, .. } => (slot, 1, value(data, *len)),
            _ => (slot, 0, job_print(job)),
        };
        if self.slot_last.set(slot, class, v) && self.scope_ops > 0 {
            self.open_slot_scope();
        }
        // Pass B v2: a slot the card expanded is released before the renderer writes it, in the
        // scope of that write (the scope before it still follows the slot's row); a row written
        // outside its own making is to be made again (expand.rs).
        if self.xp.on && class <= 2 && !matches!(job, Job::Row { .. }) {
            self.xp_cpu_write(slot);
        }
    }

    fn open_slot_scope(&mut self) {
        // The writes so far (the scope that ends here): to the helper with a gather, or gathered now.
        let (ticket, ready) = self.aside_send(Some(self.serial + 1));
        if let Some(cb) = self.cb.take() {
            self.end_pass(cb);
            self.mark(cb, "end");
            self.ts(cb);
            self.vk.end(cb);
            self.ended.push(cb);
            let body = self.vk.new_cb();
            self.bound.0 = vk::CommandBuffer::null();
            self.cb = Some(body);
            self.ts(body);
            self.cb_gen += 1;
            self.mark(body, "other (list start, non-op commands)");
        }
        self.slot_cuts.push(SlotCut { at: self.ended.len(), ticket, ready });
        self.scope_ops = 0;
        self.sync_stats.slot_scopes += 1;
    }

    /// `desc_job`; `now`: run here even while collecting (its bytes are still collected, in order).
    pub(crate) fn run_job(&mut self, job: Job, now: bool) -> Located {
        // What each slot's buffer view is, for the replicas' re-resolution (derived/resolve.rs).
        if self.derived.replicas.tracking() {
            self.replica_slot_job(&job);
        }
        // (A job run here writes through `queue_write`, which checks each write; a record for
        // the card writes no bytes and is checked here either way.)
        if !now && (self.collecting() || matches!(job, Job::Expand { .. } | Job::Row { .. })) && !matches!(job, Job::Ask { .. }) {
            self.slot_scope_check(&job);
        }
        if !now && self.aside.get_mut().collect(job) {
            return Located::Yes;
        }
        // The order rule's check (audit A0): a job run here while the helper still has a batch can
        // be overwritten by that batch's older bytes for the same slot. (A `now` job while
        // collecting: its bytes are collected by `queue_write`.) 0 since collecting stays on
        // across batches.
        if !self.collecting() && self.aside_in_flight() {
            let (index_slots, in_list) = (self.index_slots, self.cb.is_some());
            self.note("descriptor job run on the renderer while a helper batch is in flight (order lost)", || {
                let what = match &job {
                    Job::Bytes { sel, off, .. } => format!("bytes buffer {sel} +{off:#x}"),
                    Job::Null { index, .. } => format!("null slot {index}"),
                    Job::Buf(b) => format!("buffer view slot {}", b.index),
                    Job::Expand { slot, .. } => format!("expansion of slot {slot}"),
                    Job::Row { entry, .. } => format!("row of entry {entry}"),
                    Job::Expands { n, .. } => format!("{n} expansions"),
                    Job::Ask { round } => format!("question {round} about rows' slot counts"),
                };
                format!("{what}; index slots {index_slots}, in a list {in_list}")
            });
        }
        // Without cloning the context's and umem's `Arc`s per job: a locked increment right after
        // descriptor bytes went into the BAR mapping waits for those write-combined stores to
        // drain (perf-9 f2, VKB_DESC_ASIDE=0: 28 ms a present in `lock inc/dec` here; the index
        // slots took 48 ms, twice the code before the helper).
        if self.aside.borrow().ctx.is_none() {
            self.desc_ctx();
        }
        let ctx = self.aside.borrow_mut().ctx.take().expect("made just above");
        // SAFETY: `queue_write` (the sink) neither replaces nor drops `self.tm`: the Memory
        // outlives the call.
        let mem: Option<&umem::Memory> = self.tm.as_ref().map(|t| unsafe { &*Arc::as_ptr(&t.m) });
        let mut notes = Notes::default();
        let bufs = [self.dbuf0.buf, self.dbuf1.buf, self.strides.as_ref().map_or(vk::Buffer::null(), |b| b.buf)];
        let r = ctx.run(&job, mem, &mut |s, o, b| self.queue_write(bufs[s as usize], o, b), &mut notes);
        let mut a = self.aside.borrow_mut();
        if a.ctx.is_none() {
            a.ctx = Some(ctx);
        }
        drop(a);
        if !notes.0.is_empty() {
            self.merge_notes(notes);
        }
        r
    }

    fn merge_notes(&mut self, notes: Notes) {
        for (k, c, d) in notes.0 {
            match self.issues.get_mut(k) {
                Some(e) => e.add(c, d),
                None => self.issues.entry(k.to_owned()).or_default().add(c, d),
            }
        }
    }

    /// Live: an Execute's index slots begin (`index_slots`); their bytes are made aside.
    pub fn index_slots_begin(&mut self) {
        self.index_slots = true;
        self.aside_begin();
    }

    /// Live: the Execute's index slots are written; their bytes go to the helper.
    pub fn index_slots_end(&mut self) {
        self.index_slots = false;
        self.aside_hand_off();
    }

    /// Before an Execute's index slots: their jobs are collected from here on.
    fn aside_begin(&mut self) {
        let (mine, theirs) = {
            let mut a = self.aside.borrow_mut();
            let theirs = a.helper.as_ref().map(|h| {
                let mut s = lock(h);
                let busy = (std::mem::take(&mut s.busy), std::mem::take(&mut s.waited));
                (std::mem::take(&mut s.notes), busy)
            });
            (std::mem::take(&mut a.notes), theirs)
        };
        self.merge_notes(mine);
        if let Some((n, busy)) = theirs {
            self.merge_notes(n);
            if busy.0.1 > 0 {
                self.pf_add("aside: descriptor bytes on the helper thread (not the renderer's time)", std::time::Duration::from_nanos(busy.0.0));
                self.pf_add("aside: the submission thread's wait for them (not the renderer's time)", std::time::Duration::from_micros(busy.1));
            }
        }
        if !(self.direct && self.batch) || self.aside.borrow().failed {
            return;
        }
        // (Made now: the join runs collected jobs with it.)
        self.desc_ctx();
        self.aside.borrow_mut().collecting = true;
    }

    /// Begins a caller-local batched descriptor-job pass (`flush_aside_batch` ends it).
    /// When collecting aside, routes jobs straight into pre-sharded per-worker queues.
    #[doc(hidden)]
    pub fn begin_aside_batch(&mut self) {
        let need_ctx = {
            let a = self.aside.borrow();
            a.collecting && a.ctx.is_none()
        };
        if need_ctx {
            self.desc_ctx();
        }
        self.aside.get_mut().begin_batch();
    }

    /// Ends a batched descriptor-job pass and flushes any locally buffered jobs when not aside.
    #[doc(hidden)]
    pub fn flush_aside_batch(&mut self) {
        let local = {
            let a = self.aside.get_mut();
            a.batch_depth = a.batch_depth.saturating_sub(1);
            if a.batch_depth > 0 || a.batch_local.is_empty() {
                return;
            }
            std::mem::take(&mut a.batch_local)
        };
        if self.aside.borrow().ctx.is_none() {
            self.desc_ctx();
        }
        let ctx = self.aside.borrow_mut().ctx.take().expect("made just above");
        let mem: Option<&umem::Memory> = self.tm.as_ref().map(|t| unsafe { &*Arc::as_ptr(&t.m) });
        let mut notes = Notes::default();
        let bufs = [self.dbuf0.buf, self.dbuf1.buf, self.strides.as_ref().map_or(vk::Buffer::null(), |b| b.buf)];
        for job in &local {
            let _ = ctx.run(job, mem, &mut |s, o, b| self.queue_write(bufs[s as usize], o, b), &mut notes);
        }
        let mut local = local;
        local.clear();
        let mut a = self.aside.borrow_mut();
        if a.ctx.is_none() {
            a.ctx = Some(ctx);
        }
        if a.batch_local.capacity() == 0 {
            a.batch_local = local;
        }
        drop(a);
        if !notes.0.is_empty() {
            self.merge_notes(notes);
        }
    }

    /// The collected jobs go to the helper now, ahead of the submission that will ask for their
    /// update (no gather: the blocks they change wait in the store).
    fn aside_hand_over(&self) {
        let has_helper = self.aside.borrow().helper.is_some();
        if has_helper {
            let _ = self.aside_send(None);
        } else {
            self.aside_join();
        }
    }

    /// Live, after an Execute's index slots: their jobs go to the helper; later writes are
    /// collected behind them and follow with the next submission (`aside_send`).
    fn aside_hand_off(&mut self) {
        {
            let mut a = self.aside.borrow_mut();
            if !a.collecting || !a.has_pending() || a.helper.is_some() {
                drop(a);
                self.aside_hand_over();
                return;
            }
            a.helper = start_helper();
            if a.helper.is_some() {
                drop(a);
                self.aside_hand_over();
                return;
            }
            a.failed = true;
        }
        self.note("descriptor bytes aside: no helper thread (made on the renderer)", String::new);
        self.aside_join();
    }

    /// What is collected goes to the helper as a batch; later writes are collected behind it
    /// (the order rule). `gather`: the serial of the submission being handed over, whose slot
    /// update is what the store holds changed once these jobs ran. The update comes back through
    /// the ticket (the submission thread waits for the round, `flush_held`), or at once when the
    /// helper has nothing to run and the renderer gathers here.
    pub(crate) fn aside_send(&self, gather: Option<u64>) -> (Option<Ticket>, Vec<crate::slotstore::Update>) {
        let mut a = self.aside.borrow_mut();
        let Some(h) = a.helper.clone() else {
            // No helper yet (no Execute brought index slots so far): what was collected runs now.
            drop(a);
            self.aside_join();
            return (None, self.gather_now(gather));
        };
        if !a.sent && !a.has_pending() {
            // The helper is idle (joined, or never given a batch) and nothing is collected: the
            // store is as the renderer wrote it.
            drop(a);
            return (None, self.gather_now(gather));
        }
        let mut s = lock(&h);
        let jobs = if !a.has_pending() {
            None
        } else if a.sharding {
            let spare = s.spare_sharded.pop();
            a.take_batch_jobs(Vec::new, || spare.unwrap_or_default())
        } else {
            let spare = s.spare.pop();
            a.take_batch_jobs(|| spare.unwrap_or_default(), Default::default)
        };
        if jobs.is_some() || gather.is_some() {
            let ctx = a.ctx.clone().expect("jobs are collected after desc_ctx");
            let mem = self.tm.as_ref().map(|t| t.m.clone());
            s.queue.push_back(Batch { ctx, mem, jobs: jobs.unwrap_or(BatchJobs::Flat(vec![])), gather });
            s.sent += 1;
            a.sent = true;
            h.1.notify_all();
        }
        let round = a.sent.then_some(s.sent);
        drop(s);
        (round.map(|r| Ticket(h, r)), vec![])
    }

    /// The slot update of the submission with serial `gather`, gathered on the renderer (no
    /// helper round is under way: `aside_send`, `aside_join`).
    pub(crate) fn gather_now(&self, gather: Option<u64>) -> Vec<crate::slotstore::Update> {
        match (gather, &self.slots) {
            (Some(serial), Some(store)) => store.gather(serial),
            _ => vec![],
        }
    }

    /// Without a submission thread: the slot update of the submission with `serial`, recorded,
    /// to be its first command buffer (the helper joined first).
    pub(crate) fn slot_update_cb(&self, serial: u64) -> Option<vk::CommandBuffer> {
        let store = self.slots.as_ref()?;
        self.aside_join();
        let mut updates = self.aside_take_updates();
        updates.extend(store.gather(serial));
        store.record(&updates, serial)
    }

    /// `aside_take_updates` for the submission path with slot scopes.
    pub(crate) fn aside_take_updates_pub(&self) -> Vec<crate::slotstore::Update> {
        self.aside_take_updates()
    }

    /// Updates gathered by the helper that no ticket took (none in practice: every gather round
    /// has its submission's ticket): applied by the next submission rather than lost.
    fn aside_take_updates(&self) -> Vec<crate::slotstore::Update> {
        let a = self.aside.borrow();
        let Some(h) = &a.helper else { return vec![] };
        let mut s = lock(h);
        s.updates.drain(..).flat_map(|u| u.1).collect()
    }

    /// Waits for the helper and runs what was collected behind its batch on the renderer:
    /// without a submission thread, when the descriptor buffers change, at teardown.
    pub(crate) fn aside_join(&self) {
        let mut a = self.aside.borrow_mut();
        if !a.collecting && !a.sent {
            return;
        }
        if a.sent {
            let t0 = crate::tick::Tick::now();
            let h = a.helper.clone().unwrap();
            let mut s = lock(&h);
            while s.done < s.sent {
                s = h.1.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            drop(s);
            a.sent = false;
            self.pf("aside: wait for the descriptor bytes (join)", t0);
        }
        a.collecting = false;
        a.sharding = false;
        a.batch_depth = 0;
        let has_sharded = a.sharded.iter().any(|v| !v.is_empty());
        if a.jobs.is_empty() && !has_sharded {
            return;
        }
        let jobs = std::mem::take(&mut a.jobs);
        let sharded = std::mem::take(&mut a.sharded);
        let ctx = a.ctx.clone();
        drop(a);
        // Collected only with direct descriptors: into the slot store, as the helper does.
        let ctx = ctx.expect("jobs are collected after desc_ctx");
        let mem = self.tm.as_ref().map(|t| t.m.clone());
        let mut notes = Notes::default();
        for j in &jobs {
            if ctx.run(j, mem.as_deref(), &mut |s, o, b| ctx.write(s, o, b), &mut notes) == Located::Uncommitted {
                note_uncommitted(&mut notes, j, "collected");
            }
        }
        for shard in &sharded {
            for j in shard {
                if ctx.run(j, mem.as_deref(), &mut |s, o, b| ctx.write(s, o, b), &mut notes) == Located::Uncommitted {
                    note_uncommitted(&mut notes, j, "collected");
                }
            }
        }
        let mut jobs = jobs;
        jobs.clear();
        let mut sharded = sharded;
        for v in &mut sharded {
            v.clear();
        }
        let mut a = self.aside.borrow_mut();
        if a.jobs.capacity() == 0 {
            a.jobs = jobs;
        }
        for (dst, src) in a.sharded.iter_mut().zip(sharded) {
            if dst.capacity() == 0 {
                *dst = src;
            }
        }
        a.notes.add(notes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(off: u64) -> Job {
        Job::Bytes { sel: 0, len: 1, off, data: [0; crate::DESC_MAX] }
    }

    /// Audit A0: a batch sent in the middle of an Execute (a setup flush) must not send the
    /// writes after it straight to the mapped buffers, ahead of the helper.
    #[test]
    fn writes_after_a_batch_is_sent_are_collected_behind_it() {
        let mut a = Aside { collecting: true, ..Default::default() };
        assert!(a.collect(bytes(0)));
        let first = a.take_batch(Vec::new).expect("the index slots' batch");
        assert_eq!(first.len(), 1);
        assert!(a.sent);
        // The flush inside the Execute: nothing new to send, and collecting stays on.
        assert!(a.take_batch(Vec::new).is_none());
        assert!(a.collect(bytes(32)), "a write after the flush overtakes the helper's batch");
        assert!(a.collect(bytes(64)));
        let second = a.take_batch(Vec::new).expect("the next submission's batch");
        assert!(matches!(second[..], [Job::Bytes { off: 32, .. }, Job::Bytes { off: 64, .. }]));
        assert!(a.collecting);
    }

    /// Step F: entry records are collected in compact runs, each behind every job of its
    /// slot's shard made before it (a slot's records and writes keep one order, S2).
    #[test]
    fn entry_records_are_collected_in_runs_behind_the_jobs_of_their_shard() {
        let mut a = Aside { collecting: true, sharding: true, ..Default::default() };
        let shard = DESC_SHARDS as u32;
        for k in 0..3 {
            a.collect_expand([k * shard, 7, 1]);
        }
        a.collect_expand([1, 8, 1]);
        // A write of the renderer to slot `shard` (the same shard), then that slot's next record.
        a.sharded[0].push(Job::Null { index: shard, zero_stride: false });
        a.collect_expand([shard, 9, 2]);
        for k in 0..7 {
            a.collect_expand([1 + k * shard, 8, 1]);
        }
        let runs = |v: &[Job]| -> Vec<Vec<[u32; 3]>> {
            v.iter().map(|j| if let Job::Expands { n, recs } = j { recs[..usize::from(*n)].to_vec() } else { vec![] }).collect()
        };
        assert_eq!(runs(&a.sharded[0]), vec![vec![[0, 7, 1], [shard, 7, 1], [2 * shard, 7, 1]], vec![], vec![[shard, 9, 2]]], "a record made after a write of its slot was collected before it");
        let one = runs(&a.sharded[1]);
        assert_eq!(one.iter().map(Vec::len).collect::<Vec<_>>(), vec![6, 2], "eight records of one shard: a full run and the rest");
        assert_eq!((one[0][0], one[1][1]), ([1, 8, 1], [1 + 6 * shard, 8, 1]), "the records' order");
    }

    #[test]
    fn nothing_is_collected_before_an_execute_brought_index_slots() {
        let mut a = Aside::default();
        assert!(!a.collect(bytes(0)));
        assert!(a.take_batch(Vec::new).is_none());
        assert!(!a.sent && a.jobs.is_empty());
    }

    #[test]
    fn slot_last_says_a_change_once_and_tells_contents_apart() {
        let mut l = SlotLast::default();
        let a = Job::Buf(BufJob { index: 7, kind: 0, cbv: false, twin: true, addr: 0x1000, len: 64, texel: None, entry: Some(4), replica: 0, replica_len: 0 });
        let b = Job::Buf(BufJob { index: 7, kind: 0, cbv: false, twin: true, addr: 0x1000, len: 68, texel: None, entry: Some(4), replica: 0, replica_len: 0 });
        assert!(l.set(7, 0, job_print(&a)), "a first write is a change");
        assert!(!l.set(7, 0, job_print(&a)), "the same content again is none");
        assert!(l.set(7, 0, job_print(&b)), "another length is a change");
        let on_replica = Job::Buf(BufJob { index: 7, kind: 0, cbv: false, twin: true, addr: 0x1000, len: 68, texel: None, entry: Some(4), replica: 0x7000_0000, replica_len: 0x1_0000 });
        assert!(l.set(7, 0, job_print(&on_replica)), "the same view resolved to a replica is a change");
        assert_ne!(job_print(&Job::Null { index: 7, zero_stride: false }), job_print(&Job::Null { index: 7, zero_stride: true }));
        // The stride and the view address by value, per slot; the rare classes in the map.
        assert!(l.set(7, 1, 16) && !l.set(7, 1, 16) && l.set(7, 1, 0));
        assert!(l.set(9_000_000, 2, 0x1234) && !l.set(9_000_000, 2, 0x1234));
        assert!(l.set(3, 3, 1) && !l.set(3, 3, 1) && l.set(3, 4, 1));
    }

    #[test]
    fn slot_key_keeps_all_writes_for_a_slot_together() {
        let boff = [0, 0x800_0000, 0x1000_0000, 0x1800_0000, 0x2000_0000, 0x2800_0000, 0x3000_0000];
        let dsz = [32; 7];
        let slot = 42u32;
        let buf = Job::Buf(BufJob { index: slot, kind: 0, cbv: false, twin: true, addr: 0x1000, len: 64, texel: None, entry: Some(1), replica: 0, replica_len: 0 });
        assert_eq!(slot_key(&boff, &dsz, &buf), slot);
        assert_eq!(slot_key(&boff, &dsz, &Job::Null { index: slot, zero_stride: false }), slot);
        // Primary resource bindings and RAW_TWIN offsets on bindings 4/5 map to the same slot.
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[0] + u64::from(slot) * 32)), slot);
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[4] + u64::from(slot) * 32)), slot);
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[4] + u64::from(slot + RAW_TWIN) * 32)), slot);
        assert_eq!(slot_key(&boff, &dsz, &bytes(boff[5] + u64::from(slot + RAW_TWIN) * 32)), slot);
        // Stride-table entry and view address both map to `slot`.
        assert_eq!(slot_key(&boff, &dsz, &Job::Bytes { sel: 2, len: 4, off: u64::from(slot) * 4, data: [0; crate::DESC_MAX] }), slot);
        assert_eq!(slot_key(&boff, &dsz, &Job::Bytes { sel: 2, len: 8, off: VIEW_ADDRESSES + u64::from(slot) * 8, data: [0; crate::DESC_MAX] }), slot);
        // Sampler buffer writes always pin to shard 0.
        assert_eq!(slot_key(&boff, &dsz, &Job::Bytes { sel: 1, len: 32, off: u64::from(slot) * 32, data: [0; crate::DESC_MAX] }), 0);
    }

    #[test]
    fn batched_sharded_flushing_preserves_per_slot_fifo_order() {
        let boff = [0, 0x800_0000, 0x1000_0000, 0x1800_0000, 0x2000_0000, 0x2800_0000, 0x3000_0000];
        let dsz = [32; 7];
        let mut a = Aside { collecting: true, ..Default::default() };
        // Pre-existing flat jobs before batching starts.
        assert!(a.collect(Job::Null { index: 5, zero_stride: true }));
        assert!(a.collect(Job::Null { index: 6, zero_stride: false }));
        a.enable_sharding(&boff, &dsz);
        assert!(a.jobs.is_empty());
        // Batched sharded pushes land behind earlier flat writes for the same slot.
        a.push_buf_sharded(BufJob { index: 5, kind: 0, cbv: true, twin: false, addr: 0x1000, len: 64, texel: None, entry: None, replica: 0, replica_len: 0 });
        a.push_buf_sharded(BufJob { index: 7, kind: 0, cbv: false, twin: true, addr: 0x2000, len: 128, texel: None, entry: Some(1), replica: 0, replica_len: 0 });
        assert!(a.has_pending());
        let batch = a.take_batch_jobs(Vec::new, Default::default).expect("sharded batch");
        assert!(a.sent);
        assert!(!a.has_pending());
        let BatchJobs::Sharded(shards) = batch else { panic!("expected sharded batch") };
        // Slot 5 -> shard 1 (Null then Buf in FIFO order), slot 6 -> shard 2, slot 7 -> shard 3.
        assert!(matches!(shards[5 & 3][..], [Job::Null { index: 5, .. }, Job::Buf(BufJob { index: 5, addr: 0x1000, .. })]));
        assert!(matches!(shards[6 & 3][..], [Job::Null { index: 6, .. }]));
        assert!(matches!(shards[7 & 3][..], [Job::Buf(BufJob { index: 7, addr: 0x2000, .. })]));
        assert!(shards[0].is_empty());
        assert!(a.take_batch_jobs(Vec::new, Default::default).is_none());
    }
}
