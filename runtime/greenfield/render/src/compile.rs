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

pub struct Compiler {
    tx: Sender<Job>,
    rx: Receiver<(u64, Result<PipelineEntry, String>)>,
    requested: HashSet<u64>,
    pub in_flight: usize,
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
                    let job = match jobs.lock().unwrap_or_else(|e| e.into_inner()).recv() {
                        Ok(j) => j,
                        Err(_) => return,
                    };
                    let refs: Vec<&Translation> = job.stages.iter().collect();
                    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &job.graphics {
                        Some(g) => crate::gfx::build_graphics(&dev, job.cache, job.layout, &refs, g),
                        None => crate::pipelines::build_compute(&dev, job.cache, job.layout, refs[0]),
                    }))
                    .unwrap_or_else(|_| Err("the pipeline build panicked".into()));
                    if done.send((job.id, made)).is_err() {
                        return;
                    }
                }
            })?;
        }
        Ok(Compiler { tx, rx, requested: HashSet::new(), in_flight: 0 })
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
        while let Ok((id, r)) = self.rx.try_recv() {
            self.in_flight -= 1;
            f(id, r);
        }
    }

    /// Waits for the next pipeline made (None when nothing is on its way).
    pub fn wait_one(&mut self) -> Option<(u64, Result<PipelineEntry, String>)> {
        if self.in_flight == 0 {
            return None;
        }
        let r = self.rx.recv().ok()?;
        self.in_flight -= 1;
        Some(r)
    }

    /// The title let pipeline `id` go: asked for again if made again.
    pub fn forget(&mut self, id: u64) {
        self.requested.remove(&id);
    }
}
