//! The legacy renderer's side of the shader store (xuma-shaderstore store.rs holds the store
//! itself: its layout, entries and recording, shared with the render core).
//!
//! Warm-up, two steps:
//! 1. Before the run, `vk-store warm` translates every shader the store names with the run's
//!    translate-dir and dxil-probe into the translator key's database, keyed as the live renderer
//!    keys it (`shader::cache_folder`: every translator switch, tool build).
//! 2. In the run, at renderer start, every recorded pipeline is queued (read on a translation
//!    thread, `read_start`; the renderer takes the result at a present); at each present
//!    `store_warm_step` starts them on the pipeline workers (all of them while it lasts) and drops
//!    each once made: the point is the driver's caches (Mesa's disk cache, vkback's
//!    `VkPipelineCache`) and the warm-up list (`warm.rs`), so the title's own pipeline objects are
//!    made from cache, early, when the title creates them.
//!
//! Why in the run and not an offline tool: `warm.rs` starts pipelines inside the run, on the
//! renderer's device, through `build_pipeline_inner` and the same workers. The pipelines Mesa caches
//! must be the very create infos the run makes later, on a device with the same features and
//! extensions (`Dev::from_umem`); an offline device made another way would key Mesa's cache
//! differently, and a second copy of the pipeline builder would drift (rule 3).
use crate::fx::{FxMap, FxSet};
use crate::shader::Tools;
use crate::shaderdb::{self, Kind, Write};
use crate::VulkanBackend;
use frame::objects::PipelineInfo;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
pub use xuma_shaderstore::store::{db_base, dir, entries, entries_with_legacy, hash16, hex, is_warm_id, legacy_dir, legacy_source_for, source_path, wanted_shaders, wanted_shaders_with_legacy, write_created, Entry, WARM_TAG};
use xuma_shaderstore::store::same_path;


/// One recorded pipeline as the start read found it: its shaders (stage, hash, container length)
/// and its state.
pub struct StartPipe {
    pub shaders: Vec<(String, [u8; 16], u32)>,
    pub graphics: Option<Box<frame::gfx::GraphicsState>>,
}

/// What a run reads of the databases at its start (`read_start`).
pub struct StartData {
    pub pipes: Vec<StartPipe>,
    /// Keys of the recorded pipelines (`Entry::key`).
    pub known: Vec<[u8; 16]>,
    pub recorded: usize,
    pub no_container: u64,
    pub no_state: u64,
    /// Translations whose interface is in memory now, containers the store has.
    pub interfaces: usize,
    pub containers: usize,
    /// The pipeline warm-up list (warm.rs): `warm::key_of` each recorded pipeline.
    pub warm: Vec<[u8; 16]>,
    /// Scratch folders of killed runs removed.
    pub swept: usize,
    pub errors: Vec<String>,
    pub took: Duration,
}

/// The start read, on a translation thread (xlate.rs): every translation's interface and the
/// store's container list into memory (`shader::Mem`), the recorded pipelines with their
/// states, and their keys for the pipeline warm-up list (warm.rs). The renderer takes the result at a present (`Live::store_poll`); until then it treats
/// every shader as not known yet, which costs a job each and no more.
pub fn read_start(tools: &Tools, source: Option<&Path>) -> StartData {
    let t0 = Instant::now();
    let mut s = StartData { pipes: vec![], known: vec![], recorded: 0, no_container: 0, no_state: 0, interfaces: 0, containers: 0, warm: vec![], swept: tools.sweep_scratch(), errors: vec![], took: Duration::ZERO };
    match tools.preload() {
        Ok(n) => s.interfaces = n,
        Err(e) => s.errors.push(e),
    }
    let Some(source) = source else {
        s.took = t0.elapsed();
        return s;
    };
    let legacy = tools.legacy_source.as_deref().filter(|p| p.is_file() && !same_path(p, source));
    let (leg_containers, leg_lines, leg_states) = match legacy {
        Some(leg) => match shaderdb::with_readonly(leg, Kind::Source, |d| Ok((d.containers()?, d.pipelines()?, d.states()?))) {
            Ok(r) => r,
            Err(e) => {
                s.errors.push(e);
                Default::default()
            }
        },
        None => Default::default(),
    };
    let (pri_containers, pri_lines, pri_states) = if source.is_file() || legacy.is_none() {
        match shaderdb::with(source, Kind::Source, |d| Ok((d.containers()?, d.pipelines()?, d.states()?))) {
            Ok(r) => r,
            Err(e) => {
                s.errors.push(e);
                Default::default()
            }
        }
    } else {
        Default::default()
    };
    let mut len_of: FxMap<(&str, &str), u32> = FxMap::default();
    for (st, h, n) in leg_containers.iter().chain(pri_containers.iter()) {
        len_of.insert((st.as_str(), h.as_str()), *n);
    }
    s.containers = len_of.len();
    let mut state_of: FxMap<&str, &[u8]> = FxMap::default();
    for (h, b) in leg_states.iter().chain(pri_states.iter()) {
        state_of.insert(h.as_str(), b.as_slice());
    }
    tools.mem.containers_known(len_of.keys().map(|(st, h)| format!("{st}-{h}")));
    let mut seen_keys = FxSet::default();
    'entries: for e in leg_lines.iter().chain(pri_lines.iter()).filter_map(|l| Entry::parse(l)) {
        let key = e.key();
        if !seen_keys.insert(key) {
            continue;
        }
        s.recorded += 1;
        s.known.push(key);
        let mut shaders = Vec::with_capacity(e.shaders.len());
        for (stage, hash) in &e.shaders {
            let Some(&len) = len_of.get(&(stage.as_str(), hash.as_str())) else {
                s.no_container += 1;
                continue 'entries;
            };
            let mut h = [0u8; 16];
            for (i, b) in h.iter_mut().enumerate() {
                *b = u8::from_str_radix(&hash[2 * i..2 * i + 2], 16).unwrap_or(0);
            }
            shaders.push((stage.clone(), h, len));
        }
        let graphics = match &e.state {
            None => None,
            Some(st) => match state_of.get(st.as_str()).and_then(|b| frame::gfx::GraphicsState::parse(b)) {
                Some(g) => Some(Box::new(g)),
                None => {
                    s.no_state += 1;
                    continue;
                }
            },
        };
        s.warm.push(crate::warm::key_of(e.shaders.iter().map(|(st, h)| (st.as_str(), h.as_str())), graphics.as_deref()));
        s.pipes.push(StartPipe { shaders, graphics });
    }
    s.took = t0.elapsed();
    s
}

/// The store's part of the backend: recording and the warm-up.
#[derive(Default)]
pub struct Store {
    dir: Option<PathBuf>,
    /// Keys of the recorded pipelines (`Entry::key`): those the start read found and those this
    /// run handed to the writer.
    known: FxSet<[u8; 16]>,
    /// The start read's result, until the renderer has taken it (`Live::store_poll`).
    pub(crate) start: Option<std::sync::mpsc::Receiver<StartData>>,
    /// The state blob's hash of each graphics pipeline the title created (by object id).
    state_of: FxMap<u64, [u8; 16]>,
    /// Warm-up: pipelines to start, those on the workers, made, failed, not startable, all.
    todo: std::collections::VecDeque<(u64, u32)>,
    inflight: FxSet<u64>,
    pub made: u64,
    failed: u64,
    skipped: u64,
    total: usize,
    began: Option<Instant>,
    took: Option<Duration>,
    next_id: u64,
}

impl Store {
    /// The store at `dir` (none: nothing recorded). Reads nothing: its pipelines come with the
    /// start read (`read_start`, `started`).
    pub fn open(dir: Option<PathBuf>) -> Store {
        Store { dir, ..Default::default() }
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// The start read found these pipelines recorded.
    pub fn started(&mut self, known: Vec<[u8; 16]>) {
        self.known.extend(known);
    }

    /// The title created graphics pipeline `id` with state blob `state` (hashed).
    pub fn created(&mut self, id: u64, state: [u8; 16]) {
        if self.dir.is_some() {
            self.state_of.insert(id, state);
        }
    }

    /// The title released object `id`.
    pub fn gone(&mut self, id: u64) {
        self.state_of.remove(&id);
    }

    /// The warm-up's line for the 5-second report.
    pub fn report(&self) -> String {
        if self.total == 0 {
            return format!("shader store: {} pipelines recorded, no warm-up", self.known.len());
        }
        let state = match (self.took, self.began) {
            (Some(t), _) => format!("done in {:.1} s", t.as_secs_f64()),
            (None, Some(b)) => format!("running {:.0} s", b.elapsed().as_secs_f64()),
            _ => "not started".into(),
        };
        format!("shader store: {} pipelines recorded; warm-up {} of {} made, {} failed, {} not startable, {state}", self.known.len(), self.made, self.total, self.failed, self.skipped)
    }
}

impl VulkanBackend {
    /// A draw or dispatch wants pipeline `id`: recorded in the store if it is new there.
    pub(crate) fn store_used(&mut self, id: u64) {
        if self.sstore.dir.is_none() || is_warm_id(id) {
            return;
        }
        let Some(info) = self.pipelines.get(&id) else { return };
        let mut shaders = Vec::with_capacity(info.shaders.len());
        for (stage, idx) in &info.shaders {
            let Some((_, hash)) = self.cfg.shaders.get(*idx as usize) else { return };
            shaders.push((stage.clone(), hash.clone()));
        }
        let state = match (&info.graphics, self.sstore.state_of.get(&id)) {
            (None, _) => None,
            (Some(_), Some(h)) => Some(hex(h)),
            // A graphics pipeline whose blob was not seen (not from a CREATE event): not recordable.
            (Some(_), None) => return,
        };
        let e = Entry { shaders, state };
        let key = e.key();
        if self.sstore.known.insert(key) {
            // To the writer thread (the renderer appended to a file here at each present). Before
            // the start read is in, a pipeline the store has is handed over again and ignored there.
            if let Err(err) = self.cfg.tools.store(Write::Pipeline { key, line: e.line() }) {
                self.note("shader store: pipelines not recorded", || err);
            }
        }
    }

    /// Live, at renderer start: the store's pipelines to warm up (`infos`: built from the store
    /// by `Live`, which owns the shader table).
    pub fn store_warm_queue(&mut self, infos: Vec<PipelineInfo>) {
        let s = &mut self.sstore;
        s.total = infos.len();
        for info in infos {
            s.next_id += 1;
            let id = WARM_TAG | s.next_id;
            self.pipelines.insert(id, info);
            s.todo.push_back((id, 0));
        }
    }

    /// Live, at each present: starts warm-up pipelines for up to 8 ms.
    /// Whether the warm-up still runs (then every worker works).
    pub(crate) fn store_warm_step(&mut self) -> bool {
        if self.sstore.todo.is_empty() && self.sstore.inflight.is_empty() {
            if self.sstore.total > 0 && self.sstore.took.is_none() {
                self.sstore.took = self.sstore.began.map(|b| b.elapsed());
            }
            return false;
        }
        let began = crate::tick::Tick::now();
        self.sstore.began.get_or_insert_with(Instant::now);
        let mut again = vec![];
        while let Some((id, tries)) = self.sstore.todo.pop_front() {
            if began.elapsed() > Duration::from_millis(8) {
                self.sstore.todo.push_front((id, tries));
                break;
            }
            match self.build_pipeline_inner(id, false) {
                Ok(()) if self.making.contains_key(&id) => {
                    self.sstore.inflight.insert(id);
                }
                // Made on the renderer (no workers): already dropped by `store_warm_made`.
                Ok(()) => {}
                // Shaders still translating in the background (not in the store's pre-run warm
                // step's cache): tried again at a later present, for at most ~10 s of presents.
                Err(crate::pipewait::NotMade::Being(b)) if b != crate::pipewait::Being::Stuck && tries < 600 => again.push((id, tries + 1)),
                Err(e) => {
                    self.sstore.skipped += 1;
                    self.pipelines.remove(&id);
                    self.pipe_failed.remove(&id);
                    self.note("shader store: recorded pipeline not startable", || e.to_string());
                }
            }
        }
        self.sstore.todo.extend(again);
        true
    }

    /// A warm-up pipeline is made (or failed): dropped, its key on the warm-up list.
    pub(crate) fn store_warm_made(&mut self, id: u64, r: Result<ash::vk::Pipeline, String>, part: crate::PartPipe) {
        self.sstore.inflight.remove(&id);
        match r {
            Ok(p) => {
                self.sstore.made += 1;
                unsafe { self.d.dev.destroy_pipeline(p, None) };
                if let Some(k) = self.pipelines.get(&id).and_then(|info| crate::warm::key(info, &self.cfg.shaders)) {
                    self.warm_used(k);
                }
            }
            Err(e) => {
                self.sstore.failed += 1;
                self.note("shader store: recorded pipeline failed", || e);
            }
        }
        unsafe {
            self.d.dev.destroy_pipeline_layout(part.layout, None);
            self.d.dev.destroy_descriptor_set_layout(part.set2_layout, None);
            for s in part.samplers {
                self.d.dev.destroy_sampler(s, None);
            }
        }
        self.pipelines.remove(&id);
        self.rect_refused.remove(&id);
    }

    pub fn store_report(&self) -> String {
        self.sstore.report()
    }
}

