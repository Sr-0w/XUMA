//! Pipelines built on threads of their own: the front never waits for the driver.
//!
//! A pipeline first used by a list is asked for here (its translations and layout ready); the
//! build runs on a compile thread (`vkCreate*Pipelines` on the shared cache, which Vulkan
//! synchronises), and the front takes the made pipelines before it builds the next lists. A draw or
//! dispatch whose pipeline is not made yet is left out and counted. A cold build takes the driver
//! about a second (xr3: 95 of them in a row on the front stopped the title's fences long enough for
//! its watchdog); once the driver's cache holds them they take under a millisecond.

use std::collections::HashSet;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use ash::vk;
use frame::gfx::GraphicsState;

use crate::front::PipelineEntry;
use crate::pipelines::Translation;

/// One pipeline to build.
pub struct Job {
    pub id: u64,
    /// The cache part the pipeline is made with (`Pipelines::cache_for`).
    pub cache: vk::PipelineCache,
    pub layout: vk::PipelineLayout,
    pub stages: Vec<Translation>,
    pub graphics: Option<Box<GraphicsState>>,
}

/// What a pipeline is, for the timings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Vertex,
    Mesh,
    /// With the rectangle geometry stage.
    Rect,
    Compute,
}

impl Kind {
    fn of(job: &Job) -> Kind {
        let has = |s: vk::ShaderStageFlags| job.stages.iter().any(|t| t.stage == s);
        match job.graphics {
            None => Kind::Compute,
            Some(_) if has(vk::ShaderStageFlags::MESH_EXT) => Kind::Mesh,
            Some(_) if has(vk::ShaderStageFlags::GEOMETRY) => Kind::Rect,
            Some(_) => Kind::Vertex,
        }
    }
}

/// One build on a compile thread: which thread, what it built, and where its time went.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    pub id: u64,
    pub worker: u8,
    pub kind: Kind,
    /// Waiting for the job queue's lock (another thread holds it while it waits for a job).
    pub lock_us: u64,
    /// Waiting for a job once the lock was taken (the queue empty).
    pub recv_us: u64,
    /// The driver's `vkCreate*Pipelines`.
    pub build_us: u64,
    /// The driver found it in the cache.
    pub cached: bool,
}

pub struct Compiler {
    tx: Sender<Job>,
    rx: Receiver<(u64, Result<PipelineEntry, String>, Timing)>,
    requested: HashSet<u64>,
    pub in_flight: usize,
    /// The builds' timings, kept when asked (`keep_timings`: the warm), else dropped.
    timings: Option<Vec<Timing>>,
}

impl Compiler {
    /// `threads` compile threads on `dev`, sharing `cache`.
    pub fn new(dev: ash::Device, threads: usize) -> std::io::Result<Compiler> {
        let (tx, jobs) = channel::<Job>();
        let (done, rx) = channel();
        let jobs = Arc::new(Mutex::new(jobs));
        for k in 0..threads.max(1) {
            let (jobs, done, dev) = (jobs.clone(), done.clone(), dev.clone());
            std::thread::Builder::new().name(format!("xuma-pipe-{k}")).spawn(move || {
                loop {
                    let t_lock = std::time::Instant::now();
                    let queue = jobs.lock().unwrap_or_else(|e| e.into_inner());
                    let lock_us = t_lock.elapsed().as_micros() as u64;
                    let t_recv = std::time::Instant::now();
                    let job = match queue.recv() {
                        Ok(j) => j,
                        Err(_) => return,
                    };
                    drop(queue);
                    let recv_us = t_recv.elapsed().as_micros() as u64;
                    let kind = Kind::of(&job);
                    let t_build = std::time::Instant::now();
                    let refs: Vec<&Translation> = job.stages.iter().collect();
                    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &job.graphics {
                        Some(g) => crate::gfx::build_graphics(&dev, job.cache, job.layout, &refs, g),
                        None => crate::pipelines::build_compute(&dev, job.cache, job.layout, refs[0]),
                    }))
                    .unwrap_or_else(|_| Err("the pipeline build panicked".into()));
                    let cached = made.as_ref().is_ok_and(|p| p.cached);
                    let timing = Timing { id: job.id, worker: k as u8, kind, lock_us, recv_us, build_us: t_build.elapsed().as_micros() as u64, cached };
                    if done.send((job.id, made, timing)).is_err() {
                        return;
                    }
                }
            })?;
        }
        Ok(Compiler { tx, rx, requested: HashSet::new(), in_flight: 0, timings: None })
    }

    /// Keeps every build's timing from now on (`take_timings`).
    pub fn keep_timings(&mut self) {
        self.timings.get_or_insert_with(Vec::new);
    }

    /// The timings kept since the last call.
    pub fn take_timings(&mut self) -> Vec<Timing> {
        self.timings.as_mut().map(std::mem::take).unwrap_or_default()
    }

    fn note(&mut self, t: Timing) {
        if let Some(v) = self.timings.as_mut() {
            v.push(t);
        }
    }

    /// Whether pipeline `id` was asked for (made, failed or on its way).
    pub fn asked(&self, id: u64) -> bool {
        self.requested.contains(&id)
    }

    pub fn request(&mut self, job: Job) {
        if self.requested.insert(job.id) && self.tx.send(job).is_ok() {
            self.in_flight += 1;
        }
    }

    /// The pipelines made since the last call (never waits).
    pub fn ready(&mut self, mut f: impl FnMut(u64, Result<PipelineEntry, String>)) {
        while let Ok((id, r, t)) = self.rx.try_recv() {
            self.in_flight -= 1;
            self.note(t);
            f(id, r);
        }
    }

    /// Waits for the next pipeline made (None when nothing is on its way).
    pub fn wait_one(&mut self) -> Option<(u64, Result<PipelineEntry, String>)> {
        if self.in_flight == 0 {
            return None;
        }
        let (id, r, t) = self.rx.recv().ok()?;
        self.in_flight -= 1;
        self.note(t);
        Some((id, r))
    }

    /// The title let pipeline `id` go: asked for again if made again.
    pub fn forget(&mut self, id: u64) {
        self.requested.remove(&id);
    }
}
