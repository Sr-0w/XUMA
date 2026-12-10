//! Submissions to the queue: the setup job (image init, uploads, texture fills) and the batches
//! `submit` holds back, through the submission thread (`start_submitter`) or, without one, here.
//! Moved out of lib.rs (2026-11-27, streaming agent; rule 4).

use crate::dev::{self, Buf};
use crate::{lat, VulkanBackend, LAT_QUERIES};
use ash::vk;

/// What the submission thread is handed, in queue order.
pub(crate) enum Job {
    /// Command buffers, signalling the timeline at the serial (merged with the batches next to them).
    /// The ticket, when present, is the descriptor helper round these lists read (`descjob`).
    /// Taped command buffers come with the batches that record them (`tape::resolve`).
    /// `slots`: the batch's slot update (slotstore.rs), gathered already or to come with the
    /// ticket; the submission thread records it as the batch's first command buffer.
    Batch(Vec<vk::CommandBuffer>, u64, Option<crate::descjob::Ticket>, Vec<std::sync::Arc<crate::tape::Batch>>, SlotWork),
    /// Queue work of its own, run in order with the batches: the present's blit and
    /// vkQueuePresent (vkd3d-proton's `VKD3D_SUBMISSION_QUEUE_USING_CALLBACK`, `queue_call`).
    Call(Box<dyn FnOnce() + Send>),
}

/// A batch's slot update on its way to the queue: the pieces gathered on the renderer (the rest
/// comes with the batch's ticket) and the store that records them.
pub(crate) struct SlotWork {
    pub(crate) ready: Vec<crate::slotstore::Update>,
    pub(crate) store: Option<std::sync::Arc<crate::slotstore::Store>>,
    /// C9-10: the batch's slot scopes after the first (positions among its command buffers).
    pub(crate) cuts: Vec<crate::descjob::SlotCut>,
}

/// C9-10 (contract C9.4): the slot updates of a batch's scopes, each recorded and put at the start
/// of its scope among `cbs`: scope 0 at the head, scope k at cut k. Cut k carries the update of
/// scope k - 1 (what was written before the cut); `last` is the update of the last scope.
pub(crate) fn place_slot_scopes(store: &crate::slotstore::Store, serial: u64, cbs: &mut Vec<vk::CommandBuffer>, cuts: Vec<crate::descjob::SlotCut>, last: Vec<crate::slotstore::Update>) {
    let mut starts = vec![0usize];
    starts.extend(cuts.iter().map(|c| c.at));
    let mut updates: Vec<Vec<crate::slotstore::Update>> = Vec::with_capacity(cuts.len() + 1);
    for c in cuts {
        let mut u = c.ready;
        if let Some(t) = c.ticket {
            u.extend(t.wait());
        }
        updates.push(u);
    }
    updates.push(last);
    // From the last scope to the first, so that earlier positions stay valid.
    for (at, u) in starts.into_iter().zip(updates).rev() {
        if let Some(cb) = store.record(&u, serial) {
            cbs.insert(at.min(cbs.len()), cb);
        }
    }
}

/// The submission thread's handle (`VulkanBackend::start_submitter`).
pub(crate) struct Submitter {
    pub(crate) tx: std::sync::mpsc::Sender<Job>,
    pub(crate) state: std::sync::Arc<(std::sync::Mutex<SubState>, std::sync::Condvar)>,
}

#[derive(Default)]
pub(crate) struct SubState {
    /// Handed over and not submitted yet.
    pending: usize,
    submits: u64,
    pub(crate) failed: bool,
    /// Calls run and their time on the submission thread (the profile line reads and resets them).
    pub(crate) calls: u64,
    pub(crate) call_time: std::time::Duration,
    /// The thread's own time since the profile line last asked: in `dev::submit_on` (umem's bind
    /// flush and vkQueueSubmit; count: submissions) and waiting for the taped lists' replay
    /// (`tape::resolve`; count: batches). Its wait for the descriptor bytes made aside has its own
    /// label (descjob.rs). What delays a submission after the renderer handed it over (cpu-perf-1:
    /// each of the ~18 a present reaches the GPU 1.5-4 ms after its Execute ended, and the title
    /// waits for some).
    pub(crate) own: [(u64, std::time::Duration); 2],
}

impl VulkanBackend {
    /// Ends the setup command buffer for a submission: (command buffers in submission order, their temporary
    /// buffers). The fills go into the setup buffer, or into a taped command buffer after it, which the
    /// recording threads replay while the renderer goes on. A setup job's texture fills (a detile dispatch and
    /// a buffer-to-image copy each, up to 256) recorded into Vulkan on the renderer at the job's flush cost
    /// 3.2 ms a flush, ~360 ms per 45 s of stream-in and up to 40 ms in one Execute (image-create
    /// r1/r2, `take_setup`), most of it RADV's copy emission; taped, the recording threads replay them as the
    /// lists' commands (VKB_REC_THREADS), the same commands in the same order. It was the A/B switch
    /// `VKB_FILL_TAPE`, removed in the merge (rule 28; image-create ABBA: take_setup 15-16 against 423-460 ms).
    pub(crate) fn take_setup(&mut self) -> Option<(Vec<vk::CommandBuffer>, Vec<Buf>)> {
        self.flush_pending_img_barriers().ok()?;
        // The guards of what was watched since the last submission, before its fills can run.
        self.stream_arm();
        if self.setup.is_none() && self.setup_fills.is_empty() {
            return None;
        }
        let fills = std::mem::take(&mut self.setup_fills);
        self.setup_bytes = 0;
        let taped = self.submitter.is_some() && self.batch && self.vk.taping(true);
        let mut out = vec![];
        if !fills.is_empty() && !taped && self.setup.is_none() {
            self.record_setup(|_, _| {}).ok()?;
        }
        if let Some(cb) = self.setup.take() {
            if !fills.is_empty() && !taped {
                let q = self.fill_clock_start(cb);
                self.record_fill_phases(cb, &fills);
                if let Some(q) = q {
                    self.fill_clock_end(cb, q, fills.len() as u32);
                }
            }
            self.barrier_all(cb);
            unsafe { self.d.dev.end_command_buffer(cb) }.ok()?;
            out.push(cb);
        }
        if !fills.is_empty() && taped {
            let fcb = self.vk.store.open();
            let q = self.fill_clock_start(fcb);
            self.record_fill_phases(fcb, &fills);
            if let Some(q) = q {
                self.fill_clock_end(fcb, q, fills.len() as u32);
            }
            let b = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            unsafe { self.vk.cmd_pipeline_barrier2(fcb, &vk::DependencyInfo::default().memory_barriers(&b)) };
            self.vk.end(fcb);
            out.push(fcb);
            self.pf_count("rec:  setup flush: fills taped (count only)");
        }
        Some((out, std::mem::take(&mut self.setup_temps)))
    }

    /// The next timeline serial, for the batch about to be submitted. What is recorded from now on
    /// goes with the serial after it at the latest (`retire_image` and the temps rely on the same),
    /// so umem keeps the memory of a chunk that dies from now on until the timeline passes that
    /// value (`umem::Memory::reader_reserve`): recorded work that reaches a chunk's own memory
    /// (linear textures in place, the t255 copies) may still sit on the submission thread when the
    /// chunk's unbinding flush runs (umem binds.rs, devlost-3).
    pub(crate) fn bump_serial(&mut self) {
        self.serial += 1;
        self.batch_gpu_writes.clear();
        umem::inflight::seal(self.serial);
        umem::texpath::submitted(self.serial);
        if let Some(m) = &self.d.keep {
            m.reader_reserve(self.serial + 1);
        }
    }

    /// Live: submits the setup work now (no wait), ordered on the timeline like a batch. With the
    /// submission thread it goes there, behind what it holds, as `submit`'s batches do (vkd3d-proton
    /// sends every submission through its queue's worker, `d3d12_command_queue_submission_worker_main`):
    /// a setup job on the renderer first waited for that thread to drain and then spent ~2.5 ms in
    /// vkQueueSubmit, ~90 times per 5 s while textures stream in (streaming.md, b1).
    pub fn flush_setup(&mut self) {
        let t0 = crate::tick::Tick::now();
        let taken = self.take_setup();
        self.pf("rec:  setup flush: take_setup (fill phases recorded, ended)", t0);
        let Some((cbs, temps)) = taken else { return };
        if self.submitter.is_some() && self.batch {
            self.bump_serial();
            // A taped fill buffer goes to the recording threads now (as `submit`'s lists).
            let tapes = self.vk.take(&cbs, self.serial, self.timeline);
            self.vk.pending.borrow_mut().extend(tapes);
            {
                let mut h = self.held.borrow_mut();
                h.0.extend_from_slice(&cbs);
                h.1 = self.serial;
            }
            let t0 = crate::tick::Tick::now();
            self.flush_held();
            self.pf("rec:  setup flush: flush_held (to the submission thread)", t0);
            self.vk.ledger.submitted(&cbs, self.serial);
            self.inflight.push((self.serial, cbs));
            self.inflight_temps.push((self.serial, temps));
            return;
        }
        let t0 = crate::tick::Tick::now();
        self.flush_held();
        self.drain_submits();
        self.pf("wait: setup flush drains the submission thread", t0);
        self.bump_serial();
        // (Never taped here: `take_setup` tapes only with the submission thread.)
        let t0 = crate::tick::Tick::now();
        let mut with_slots = cbs.clone();
        // (Not while an Execute's slot scopes wait for its submission: `flush_held`.)
        if self.slot_cuts.is_empty()
            && let Some(cb) = self.slot_update_cb(self.serial)
        {
            with_slots.insert(0, cb);
        }
        let r = self.d.submit(&with_slots, Some((self.timeline, self.serial)), vk::Fence::null());
        self.pf("rec: vkQueueSubmit (setup)", t0);
        if let Err(e) = r {
            self.note("setup submit failed (device lost?)", || e.to_string());
            self.lost = true;
            // As in `submit`: no serial the timeline never reaches.
            self.serial -= 1;
            return;
        }
        self.vk.ledger.submitted(&cbs, self.serial);
        self.inflight.push((self.serial, cbs));
        self.inflight_temps.push((self.serial, temps));
    }

    /// Notes what the command-buffer ledger refused or found out of order (`cbpool.rs`, rule 5).
    pub(crate) fn cb_notes(&mut self) {
        for (kind, detail) in self.vk.ledger.take_bad() {
            self.note(kind, || detail);
        }
        for (kind, n, first) in crate::desccheck::take_notes() {
            self.note(kind, || format!("{first} ({n} so far)"));
        }
    }

    /// Submits what `submit` held back (one submission for all of it).
    pub fn flush_held(&self) {
        // The descriptor bytes made aside go first (`descjob`, boxon-gpu-vk `SyncedHeaps::drop`):
        // the submission thread waits for them; without it, the renderer. Writes made after
        // this are collected behind them, whether or not an Execute is under way (a setup flush
        // comes in the middle of one: descjob's order rule). With a submission to hand over, its
        // slot update is gathered once those bytes are in the store (slotstore.rs).
        // C9.4: while an Execute has slot scopes waiting for its submission (`slot_cuts`), a
        // submission made in its middle (a setup flush) carries no slot update. What the store
        // holds then was written after those scopes ended: applied by the flush it would reach
        // the device before them, and the Execute's submission would then put the older scopes'
        // content over it for good. It stays in the store for the Execute's last scope. (Setup
        // work reads no descriptor.)
        let submission = {
            let h = self.held.borrow();
            (!h.0.is_empty() && self.slot_cuts.is_empty()).then_some(h.1)
        };
        let (ticket, ready) = if self.submitter.is_some() { self.aside_send(submission) } else {
            self.aside_join();
            (None, vec![])
        };
        let (cbs, serial) = {
            let mut h = self.held.borrow_mut();
            if h.0.is_empty() {
                return;
            }
            (std::mem::take(&mut h.0), h.1)
        };
        let mut cbs = cbs;
        let tapes = std::mem::take(&mut *self.vk.pending.borrow_mut());
        let n = cbs.len() as u64;
        if self.lat_pool != vk::QueryPool::null() {
            // GPU start and end of this submission (timestamps in two small command buffers
            // around it), read in `retire`.
            let q = (self.lat_next.get() % (LAT_QUERIES / 2)) * 2;
            self.lat_next.set(self.lat_next.get() + 1);
            unsafe {
                let ta = crate::tick::Tick::now();
                let two = [self.vk.alloc_real().unwrap(), self.vk.alloc_real().unwrap()];
                self.pf("rec:  latency pair allocated and begun", ta);
                self.vk.cmd_reset_query_pool(two[0], self.lat_pool, q, 2);
                self.vk.cmd_write_timestamp2(two[0], vk::PipelineStageFlags2::TOP_OF_PIPE, self.lat_pool, q);
                self.d.dev.end_command_buffer(two[0]).unwrap();
                self.vk.cmd_write_timestamp2(two[1], vk::PipelineStageFlags2::ALL_COMMANDS, self.lat_pool, q + 1);
                self.d.dev.end_command_buffer(two[1]).unwrap();
                self.vk.ledger.submitted(&two, serial);
                cbs.insert(0, two[0]);
                // (C9-10: the scopes' cuts move with the command buffers.)
                for c in self.held_cuts.borrow_mut().iter_mut() {
                    c.at += 1;
                }
                cbs.push(two[1]);
                self.lat_pending.borrow_mut().push((serial, q, [two[0], two[1]]));
            }
        }
        if let Some(sub) = &self.submitter {
            // The submission thread takes it (merging what queues up meanwhile).
            umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending += 1;
            let cuts = std::mem::take(&mut *self.held_cuts.borrow_mut());
            let slots = SlotWork { ready, store: self.slots.clone(), cuts };
            if sub.tx.send(Job::Batch(cbs, serial, ticket, tapes, slots)).is_err() {
                self.held_failed.set(true);
            }
            return;
        }
        let t0 = crate::tick::Tick::now();
        crate::tape::resolve(&mut cbs, &tapes);
        if let Some(cb) = self.slot_update_cb(serial) {
            cbs.insert(0, cb);
        }
        let r = self.d.submit(&cbs, Some((self.timeline, serial)), vk::Fence::null());
        self.pf("rec: vkQueueSubmit", t0);
        lat::ev("submit", serial, n);
        umem::bindlog_line(format_args!("submitted {serial}"));
        if r.is_err() {
            self.held_failed.set(true);
        }
    }

    /// Live: submissions go to a thread of their own, as vkd3d-proton's queues have one
    /// (`d3d12_command_queue_submission_worker_main`): a vkQueueSubmit costs about 1.5 ms here,
    /// mostly in the kernel, and off the renderer every Execute's work reaches the GPU at once.
    /// The thread merges what queues up while it is in a submission. Measured against merging on
    /// the renderer and against one submit per Execute: learnings vkback-live-cpu.md (p17, p24,
    /// p25).
    pub fn start_submitter(&mut self) {
        if self.submitter.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let state: std::sync::Arc<(std::sync::Mutex<SubState>, std::sync::Condvar)> = Default::default();
        let (dev, queue, timeline, st, mem) = (self.d.dev.clone(), self.d.queue, self.timeline, state.clone(), self.d.keep.clone());
        let spawned = std::thread::Builder::new().name("vkback-submit".into()).spawn(move || {
            umem::runtime_thread::mark();
            crate::prio::raise();
            while let Ok(first) = rx.recv() {
                let mut jobs = vec![first];
                while let Ok(j) = rx.try_recv() {
                    jobs.push(j);
                }
                let n = jobs.len();
                let (mut cbs, mut serial, mut failed, mut submits) = (Vec::<vk::CommandBuffer>::new(), 0u64, false, 0u64);
                let (mut calls, mut call_time) = (0u64, std::time::Duration::ZERO);
                let own = std::cell::Cell::new([(0u64, std::time::Duration::ZERO); 2]);
                let add = |i: usize, t0: std::time::Instant| {
                    let mut o = own.get();
                    o[i] = (o[i].0 + 1, o[i].1 + t0.elapsed());
                    own.set(o);
                };
                // Lists and setup jobs alike: after umem's queued binds, publishing the serial (`dev::submit_on`).
                let mut submit = |cbs: &mut Vec<vk::CommandBuffer>, serial: u64| {
                    if cbs.is_empty() {
                        return;
                    }
                    let t0 = std::time::Instant::now();
                    let r = dev::submit_on(&dev, queue, mem.as_deref(), cbs, Some((timeline, serial)), vk::Fence::null());
                    add(0, t0);
                    lat::ev("submit", serial, cbs.len() as u64);
                    umem::bindlog_line(format_args!("submitted {serial}"));
                    failed |= r.is_err();
                    submits += 1;
                    cbs.clear();
                };
                for j in jobs {
                    match j {
                        Job::Batch(mut c, s, t, tapes, slots) => {
                            // The descriptor bytes these read, made aside (`descjob`), are in the
                            // store once the batch's round ran; what they changed is the batch's
                            // slot update, its first command buffer (slotstore.rs, contract C4).
                            let mut updates = slots.ready;
                            // C9-10: the cuts' rounds come before the batch's own (in order).
                            let mut cuts = slots.cuts;
                            let mut early: Vec<Vec<crate::slotstore::Update>> = vec![];
                            for cut in &mut cuts {
                                let mut u = std::mem::take(&mut cut.ready);
                                if let Some(t) = cut.ticket.take() {
                                    u.extend(t.wait());
                                }
                                early.push(u);
                            }
                            if let Some(t) = t {
                                updates.extend(t.wait());
                            }
                            if let Some(st) = slots.store.as_ref() {
                                if cuts.is_empty() {
                                    if let Some(cb) = st.record(&updates, s) {
                                        cbs.push(cb);
                                    }
                                } else {
                                    for (cut, u) in cuts.iter_mut().zip(early) {
                                        cut.ready = u;
                                    }
                                    place_slot_scopes(st, s, &mut c, cuts, updates);
                                }
                            }
                            // (After the scopes are placed: resolving may drop empty taped buffers.)
                            let t0 = std::time::Instant::now();
                            crate::tape::resolve(&mut c, &tapes);
                            add(1, t0);
                            cbs.extend(c);
                            serial = serial.max(s);
                        }
                        // What came before it goes first (one submission), then the call.
                        Job::Call(f) => {
                            submit(&mut cbs, serial);
                            let t0 = std::time::Instant::now();
                            f();
                            calls += 1;
                            call_time += t0.elapsed();
                        }
                    }
                }
                submit(&mut cbs, serial);
                let mut g = umem::lockwait::lock(&st.0).unwrap_or_else(|p| p.into_inner());
                g.pending -= n;
                g.submits += submits;
                g.calls += calls;
                g.call_time += call_time;
                for (a, b) in g.own.iter_mut().zip(own.get()) {
                    *a = (a.0 + b.0, a.1 + b.1);
                }
                if failed {
                    g.failed = true;
                }
                st.1.notify_all();
            }
        });
        match spawned {
            Ok(_) => self.submitter = Some(Submitter { tx, state }),
            // Deliberate fallback: submissions stay on the renderer (one per Execute), slower
            // but correct.
            Err(e) => self.note("no submission thread (submits stay on the renderer)", || e.to_string()),
        }
    }

    /// Runs `f` on the queue after everything submitted so far: on the submission thread when there
    /// is one (in order with the batches, without waiting for it), here otherwise. The port of
    /// vkd3d-proton's present (swapchain.c `dxgi_vk_swap_chain_Present` hands
    /// `dxgi_vk_swap_chain_present_callback` to the queue's submission worker with
    /// `d3d12_command_queue_enqueue_callback`, command.c:26432; the worker runs it at
    /// `VKD3D_SUBMISSION_QUEUE_USING_CALLBACK`, command.c:26653): the renderer no longer waits for
    /// the submission thread at every present, nor submits and presents under the queue lock.
    pub fn queue_call(&self, f: Box<dyn FnOnce() + Send>) {
        self.flush_held();
        if let Some(sub) = &self.submitter {
            umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending += 1;
            match sub.tx.send(Job::Call(f)) {
                Ok(()) => return,
                Err(std::sync::mpsc::SendError(job)) => {
                    // The thread is gone (it never is while the backend lives): run it here.
                    umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner()).pending -= 1;
                    if let Job::Call(f) = job {
                        f();
                    }
                    return;
                }
            }
        }
        f();
    }

    /// The submission thread's time since the last ask, as profile entries (label, (seconds,
    /// count)); not the renderer's time: the presents' blit submit and vkQueuePresent
    /// (`queue_call`), and its own by kind (`SubState::own`).
    pub(crate) fn submit_thread_prof(&self, v: &mut Vec<(&'static str, (f64, u64))>) {
        let Some(sub) = &self.submitter else { return };
        let mut g = umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner());
        let calls = (std::mem::take(&mut g.calls), std::mem::take(&mut g.call_time));
        let [submits, tapes] = std::mem::take(&mut g.own);
        drop(g);
        let labels = ["submit thread: present calls (blit submit, vkQueuePresent)", "submit thread: vkQueueSubmit (with umem's bind flush)", "submit thread: wait for the taped lists' replay"];
        for (k, (n, t)) in labels.into_iter().zip([calls, submits, tapes]) {
            if n > 0 {
                v.push((k, (t.as_secs_f64(), n)));
            }
        }
    }

    /// Waits until the submission thread has submitted everything handed to it (before any
    /// other submission to the queue, which must come after it).
    pub fn drain_submits(&self) {
        if let Some(sub) = &self.submitter {
            let mut g = umem::lockwait::lock(&sub.state.0).unwrap_or_else(|p| p.into_inner());
            while g.pending > 0 {
                g = sub.state.1.wait(g).unwrap_or_else(|p| p.into_inner());
            }
            if g.failed {
                self.held_failed.set(true);
            }
        }
    }
}
