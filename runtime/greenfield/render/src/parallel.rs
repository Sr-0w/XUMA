//! The lists of an Execute built and recorded on the workers (design rule 3).
//!
//! Each worker has its own list builder, scratch and command pool. For list `i` it builds the
//! tape from the list's recording, records it into a command buffer of its own pool (descriptor
//! buffers bound first), and hands both back by index. The front submits the command buffers in
//! the lists' order. The worker frees its command buffers itself once the timeline passed them: a
//! Vulkan command pool belongs to one thread.
//!
//! The job borrows the front's tables and the intake's recordings for the length of the round:
//! `Pool::run` returns only once every index is done, and the front changes neither meanwhile.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use ash::vk;
use frame::decode;
use vicrec::Entry;

use crate::front::{Catalog, ListBuilder};
use crate::gpu::Gpu;
use crate::stream::ListRec;
use crate::tape::{Scratch, Tape};
use crate::workers::Job;

/// A worker's own state, kept across rounds.
pub struct Worker {
    builder: ListBuilder,
    scratch: Scratch,
    pool: vk::CommandPool,
    /// Command buffers recorded, with the timeline value of their submission.
    in_flight: VecDeque<(u64, vk::CommandBuffer)>,
}

// SAFETY: a command pool and its command buffers are used by the worker's thread only.
unsafe impl Send for Worker {}

impl Worker {
    pub fn new(g: &Arc<Gpu>, report: &Arc<crate::indirect::Report>) -> Result<Worker, String> {
        // SAFETY: object creation on a live device.
        let pool = unsafe { g.dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(g.family).flags(vk::CommandPoolCreateFlags::TRANSIENT), None) }.map_err(|e| format!("worker pool: {e}"))?;
        let mut builder = ListBuilder::default();
        // ExecuteIndirect's signatures need device-generated commands: no worker without them.
        builder.dgc = Some(crate::indirect::Dgc::new(g, report.clone())?);
        Ok(Worker { builder, scratch: Scratch::default(), pool, in_flight: VecDeque::new() })
    }

    /// Frees the command buffers the GPU completed (timeline value `done`).
    fn retire(&mut self, g: &Gpu, done: u64) {
        while let Some(&(v, cb)) = self.in_flight.front() {
            if v > done {
                break;
            }
            // SAFETY: the command buffer completed; this thread owns its pool.
            unsafe { g.dev.free_command_buffers(self.pool, &[cb]) };
            self.in_flight.pop_front();
        }
    }
}

/// Whether part `i` of a submission is the first list of its Execute (`sent`: each part's
/// Execute, its position in the stream): a part from its first call whose Execute is not the
/// previous part's.
fn starts_execute(sent: &[u64], i: usize, from: usize) -> bool {
    let at = |k: usize| sent.get(k).copied().unwrap_or(u64::MAX);
    from == 0 && (i == 0 || at(i) != at(i - 1))
}

#[cfg(test)]
mod tests {
    /// One barrier an Execute: at its first list, not at its other lists nor at a part resumed
    /// after a value wait.
    #[test]
    fn an_execute_starts_with_its_first_list_only() {
        let sent = [10, 10, 10, 20, 20];
        let starts: Vec<bool> = (0..5).map(|i| super::starts_execute(&sent, i, 0)).collect();
        assert_eq!(starts, [true, false, false, true, false]);
        assert!(!super::starts_execute(&sent, 0, 7), "a part after a cut");
    }
}

/// A built list: its tape (for the pool) and its command buffer (null when it failed).
pub struct Built {
    pub tape: Tape,
    pub cb: vk::CommandBuffer,
    pub stats: crate::front::ListStats,
    pub undecoded: u64,
    /// The list's timestamps (`ListBuilder::stamps`).
    pub stamps: Vec<(u64, u8, u32, u64)>,
    /// The first reason an ExecuteIndirect of the list was refused or failed.
    pub indirect_error: Option<String>,
    /// Title memory the list's copies write.
    pub gpu_writes: Vec<(u64, u64)>,
    /// The list's image writes (alias census).
    pub writes: crate::coherence::Writes,
    /// The probe frame's squares (probe.rs).
    pub probe_sites: Vec<crate::probe::ProbeSite>,
}

/// One round: the lists of an Execute.
pub struct ListJob {
    pub g: Arc<Gpu>,
    pub mesh: ash::ext::mesh_shader::Device,
    /// Recording RT records (None: no hardware RT).
    pub rt: Option<crate::rt::RtCtx>,
    /// GPU breadcrumbs (`VKB_BREADCRUMB=1`).
    pub crumbs: Option<crate::crumbs::Crumbs>,
    pub bindings: [vk::DescriptorBufferBindingInfoEXT<'static>; 2],
    tables: *const (dyn Catalog + 'static),
    /// Each list with the range of its calls to build (a part when the list was cut at a value wait).
    lists: Vec<(u64, *const ListRec, std::ops::Range<usize>)>,
    /// The position of the title's stream each list was sent at (its Execute): the in-flight
    /// book checks the pages a list names against what the title did since (umem inflight.rs).
    sent: Vec<u64>,
    tapes: Vec<Mutex<Option<Tape>>>,
    /// The timeline value the submission will signal.
    pub value: u64,
    /// The timeline value the GPU has completed (for the workers' retirement).
    pub done: u64,
    /// A probe frame's request (probe.rs), for every list of the round.
    pub probe: Option<Arc<crate::probe::ProbeCfg>>,
}

// SAFETY: the pointers are the front's tables and the intake's recordings, alive and unchanged for
// the round (`Pool::run` returns once every index is done); the rest is plain data.
unsafe impl Send for ListJob {}
// SAFETY: as above; the job is only read, each tape slot taken once by its index.
unsafe impl Sync for ListJob {}

impl ListJob {
    /// # Safety
    /// `tables` and every list must stay alive and unchanged until the round that runs this job
    /// has returned.
    pub unsafe fn new(g: Arc<Gpu>, mesh: ash::ext::mesh_shader::Device, rt: Option<crate::rt::RtCtx>, crumbs: Option<crate::crumbs::Crumbs>, bindings: [vk::DescriptorBufferBindingInfoEXT<'static>; 2], tables: &dyn Catalog, lists: Vec<(u64, &ListRec, std::ops::Range<usize>)>, sent: Vec<u64>, tapes: Vec<Tape>, value: u64, done: u64) -> ListJob {
        // SAFETY: the lifetime is erased; the caller keeps the borrow alive for the round.
        let tables: *const (dyn Catalog + 'static) = unsafe { std::mem::transmute::<*const dyn Catalog, *const (dyn Catalog + 'static)>(tables as *const dyn Catalog) };
        ListJob {
            g,
            mesh,
            rt,
            crumbs,
            bindings,
            tables,
            lists: lists.into_iter().map(|(id, l, r)| (id, l as *const ListRec, r)).collect(),
            sent,
            tapes: tapes.into_iter().map(|t| Mutex::new(Some(t))).collect(),
            value,
            done,
            probe: None,
        }
    }

    /// The round's probe frame request (probe.rs).
    pub fn with_probe(mut self, probe: Option<Arc<crate::probe::ProbeCfg>>) -> ListJob {
        self.probe = probe;
        self
    }

    pub fn len(&self) -> usize {
        self.lists.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }
}

impl Job for ListJob {
    type Ctx = Worker;
    type Out = Built;

    fn run(&self, w: &mut Worker, i: usize) -> Built {
        w.retire(&self.g, self.done);
        if let Some(d) = w.builder.dgc.as_mut() {
            d.round(self.value, self.done);
        }
        // SAFETY: alive for the round (`ListJob::new`).
        let (tables, (id, list)) = unsafe { (&*self.tables, (self.lists[i].0, &*self.lists[i].1)) };
        let range = self.lists[i].2.clone();
        w.builder.probe = self.probe.clone();
        w.builder.probe_sites.clear();
        // What this thread locates in title memory from here on is this list's.
        umem::inflight::recording(self.sent.get(i).copied().unwrap_or(u64::MAX));
        let tape = self.tapes[i].lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let initial = list.calls.first().filter(|c| c.entry == Entry::ListReset as u16).map_or(0, |c| frame::rd::u64_at(list.args(c), 8));
        let mut undecoded = 0;
        if range.start > 0 {
            // A part after a cut: the earlier calls give the state, their work is dropped.
            w.builder.begin(Tape::default(), initial, i as u32);
            for (k, c) in list.calls[..range.start.min(list.calls.len())].iter().enumerate() {
                if let Ok(rec) = decode::decode_call(c.entry, id, list.args(c)) {
                    w.builder.at = k as u32;
                    w.builder.call(&rec.call, tables, Some(list));
                }
            }
            drop(w.builder.resume(tape));
        } else {
            w.builder.begin(tape, initial, i as u32);
        }
        // An Execute's first list starts behind everything submitted before it: D3D12 completes
        // an ExecuteCommandLists' work (its states decay) before the queue's next one, and a fence
        // Wait of the title, which sits between Executes, orders what follows it behind the
        // signalling queue's work (one Vulkan queue: submission order alone orders nothing). The
        // lists of one Execute are ordered by the title's own barriers only; a part resumed after
        // a value wait is ordered at the wait (`front`, `WaitValue`).
        if starts_execute(&self.sent, i, range.start) {
            w.builder.boundary();
        }
        let first = range.start.min(list.calls.len());
        for (k, c) in list.calls[first..range.end.min(list.calls.len())].iter().enumerate() {
            match decode::decode_call(c.entry, id, list.args(c)) {
                Ok(rec) => {
                    w.builder.at = (first + k) as u32;
                    w.builder.call(&rec.call, tables, Some(list))
                }
                Err(_) => undecoded += 1,
            }
        }
        let stats = w.builder.stats;
        let stamps = std::mem::take(&mut w.builder.stamps);
        let indirect_error = w.builder.indirect_error.take();
        let gpu_writes = std::mem::take(&mut w.builder.gpu_writes);
        let writes = std::mem::take(&mut w.builder.writes);
        let probe_sites = std::mem::take(&mut w.builder.probe_sites);
        let tape = w.builder.finish();
        // SAFETY: a command buffer of this worker's pool, recorded on this thread from a tape whose
        // handles stay alive until it completes.
        let cb = unsafe {
            match self.g.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(w.pool).command_buffer_count(1)) {
                Ok(v) => {
                    let cb = v[0];
                    let _ = self.g.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT));
                    self.g.db.cmd_bind_descriptor_buffers(cb, &self.bindings);
                    let base = crate::crumbs::base(self.value, i as u32);
                    let crumbs = self.crumbs.as_ref().map(|c| (c, base));
                    if let Some((c, b)) = crumbs {
                        c.mark(cb, b, crate::crumbs::phase::LIST, false);
                    }
                    tape.record(&self.g.dev, &self.g.db, &self.mesh, w.builder.dgc.as_ref().map(|d| &d.f), self.rt.as_ref(), crumbs, cb, &mut w.scratch);
                    if let Some((c, b)) = crumbs {
                        c.mark(cb, b, crate::crumbs::phase::LIST, true);
                    }
                    let _ = self.g.dev.end_command_buffer(cb);
                    w.in_flight.push_back((self.value, cb));
                    cb
                }
                Err(_) => vk::CommandBuffer::null(),
            }
        };
        Built { tape, cb, stats, undecoded, stamps, indirect_error, gpu_writes, writes, probe_sites }
    }
}
