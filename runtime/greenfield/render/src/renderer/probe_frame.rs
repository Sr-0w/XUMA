//! The probe frame's life on the renderer (probe.rs): armed by the control channel's
//! `probe x y [win]; x y [win] ...` at a Present, it covers the Executes up to the next Present,
//! then waits for the GPU (a debug frame: labelled invasive) and writes
//! `XUMA_DEBUG_DIR/probe-<present>.txt` in the reference renderer's line format.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use ash::vk;

use super::Renderer;
use crate::gpu::{Buffer, Place};
use crate::probe::{ProbeCfg, ProbeSite, WriteRec, Wrote};
use frame::decode::Call;


#[derive(Default)]
pub(super) struct ProbeFrame {
    /// Requests read at Presents, each armed in turn once the probe before it ended (`AskQueue`).
    asked: crate::probe::AskQueue<Vec<(f32, f32, u32)>>,
    /// The readback, kept between probes (made once: a 256 MiB allocation under memory pressure
    /// failed at the later asks, xr94).
    kept: Option<Buffer>,
    /// A probe's objects the GPU may still use (its wait timed out): released once the timeline
    /// passes the value.
    later: Vec<(u64, Buffer, [vk::QueryPool; 2])>,
    /// The frame being probed: its request and buffer, the squares, the last submission's value.
    on: Option<(Arc<ProbeCfg>, Buffer, Vec<ProbeSite>, u64, u64)>,
    /// What the frame's draws read (diag.rs `trace_draws`), by Execute.
    inputs: Vec<String>,
    /// The watched draws' buffers (`XUMA_PROBE_SHADERS`, probe.rs "Watched draws").
    watch: Watch,
}

/// The watched draws of a probe frame: the writes seen in it, the lines, the ranges read again
/// at its end and one frame later.
#[derive(Default)]
struct Watch {
    log: Vec<WriteRec>,
    lines: Vec<String>,
    /// Watched calls with lines so far, by pipeline (`WATCH_CALLS`).
    calls: std::collections::HashMap<u64, u32>,
    /// Title address, bytes read, those bytes at the draw.
    ranges: Vec<(u64, usize, Vec<u8>)>,
    /// After a probe frame: its Present, its file, the views and their bytes at its end through
    /// the CPU and through the GPU.
    next: Option<(u64, std::path::PathBuf, NextReads)>,
    /// GPU copies asked at the draws' queue positions (`ByteAsks`): tag -> what, address, the
    /// bytes the CPU read there at the draw.
    asked: Vec<(String, u64, Vec<u8>)>,
}

/// The dwords and indexed reads of a watched draw (`XUMA_PROBE_DWORDS`, `XUMA_PROBE_INDEXED`),
/// read once.
fn watch_reads() -> &'static (Vec<crate::probe::Dwords>, Vec<crate::probe::Indexed>) {
    static R: std::sync::OnceLock<(Vec<crate::probe::Dwords>, Vec<crate::probe::Indexed>)> = std::sync::OnceLock::new();
    R.get_or_init(|| {
        let v = |k: &str| std::env::var(k).unwrap_or_default();
        (crate::probe::parse_dwords(&v("XUMA_PROBE_DWORDS")), crate::probe::parse_indexed(&v("XUMA_PROBE_INDEXED")))
    })
}

/// Bytes of a root view read through its aliases (the head a mesh program reads first).
const ALIAS_BYTES: u64 = 0x60;

/// Bytes of an indexed read at most (a palette's 16 bones of 48 bytes: 768).
const INDEXED_BYTES: u64 = 4096;

/// The views read again one frame later: title address, bytes, bytes through the CPU and the GPU.
type NextReads = Vec<(u64, usize, Option<Vec<u8>>, Option<Vec<u8>>)>;

/// Writes kept in one probe frame, watched lines and ranges.
const WRITES: usize = 200_000;
const WATCH_LINES: usize = 8000;
/// Watched calls of one pipeline given lines in a probe frame: a program dispatched hundreds of
/// times (skinning) took the whole line budget before the mesh draws that read its output.
/// Its later calls still join the write log.
const WATCH_CALLS: u32 = 8;
const WATCH_RANGES: usize = 256;
/// Bytes read of each watched range: 12 float4 (4 bones of 3 rows, in a palette).
const WATCH_BYTES: u64 = 192;

/// The shader prefixes of `XUMA_PROBE_SHADERS`, read once.
fn watch_filter() -> &'static [String] {
    static F: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    F.get_or_init(|| std::env::var("XUMA_PROBE_SHADERS").map(|v| crate::probe::watch_filter(&v)).unwrap_or_default())
}

impl ProbeFrame {
    pub(super) fn active(&self) -> bool {
        self.on.is_some()
    }

    /// A probe frame with watched shaders: its writes are followed.
    pub(super) fn watching(&self) -> bool {
        self.on.is_some() && !watch_filter().is_empty()
    }
}

/// A list's state the watch follows while the trace walks it (compute tables and root views,
/// the pipeline set last, the call's index).
#[derive(Default)]
pub(super) struct ListWatch {
    pipeline: u64,
    tables: std::collections::BTreeMap<u32, u64>,
    roots: std::collections::BTreeMap<u32, u64>,
}

/// A buffer view of a table record: its index, whether unordered, its title range and the
/// extent of the buffer it shows.
struct BufView {
    index: u32,
    unordered: bool,
    range: (u64, u64),
    extent: (u64, u64),
    /// Bytes per element (4 for a constant buffer's dwords).
    element: u64,
    /// The record's words and the view the renderer makes of them (`ViewSpan`), for the watch.
    words: String,
}

/// The input lines kept for one frame (a world frame has thousands of draws).
const INPUT_LINES: usize = 4000;
/// Images whose contents are read back at most.
const IMAGES: usize = 256;

impl Renderer {
    /// A `probe ...` line of the control channel: the frame after the next Present is probed.
    pub(super) fn probe_ask(&mut self, line: &str) -> String {
        let points = crate::probe::parse(line.trim_start_matches("probe"));
        if points.is_empty() {
            return format!("{line}: no points (probe x y [win]; x y [win] ...)");
        }
        let n = points.len();
        self.pixprobe.asked.push(points);
        let ahead = self.pixprobe.asked.len() - 1 + usize::from(self.pixprobe.active());
        format!("{line}: {n} points, queued behind {ahead} (each probes one frame; invasive: every draw ends its pass)")
    }

    /// The inputs of a list's draws, kept for the probed frame's file.
    pub(super) fn probe_inputs(&mut self, lines: &[String], watched: &[String]) {
        if !self.pixprobe.active() {
            return;
        }
        let e = self.counts.executes;
        if self.pixprobe.inputs.len() < INPUT_LINES {
            self.pixprobe.inputs.extend(lines.iter().map(|l| format!("in e{e} {l}")));
        }
        // The watched draws' lines are kept whatever the cap (the draws under investigation come
        // late in a world frame).
        self.pixprobe.inputs.extend(watched.iter().map(|l| format!("in e{e} {l}")));
    }

    /// Whether `pipeline` is one of the watched programs (`XUMA_PROBE_SHADERS`).
    pub(super) fn is_watched(&self, pipeline: u64) -> bool {
        self.pixprobe.watching() && self.sources.get(&pipeline).is_some_and(|s| crate::probe::watched(watch_filter(), &s.shaders))
    }

    /// The round's request for the workers (None outside a probe frame).
    pub(super) fn probe_cfg(&self) -> Option<Arc<ProbeCfg>> {
        self.pixprobe.on.as_ref().map(|p| p.0.clone())
    }

    /// The squares of a built list, at Execute `value` (its submission's timeline value).
    pub(super) fn probe_take(&mut self, sites: &mut Vec<ProbeSite>, value: u64) {
        let execute = self.counts.executes;
        if let Some(p) = self.pixprobe.on.as_mut() {
            p.2.extend(sites.drain(..).map(|mut s| {
                s.execute = execute;
                s
            }));
            p.3 = value;
        }
    }

    /// A probe's objects set aside under a GPU wait that timed out, released once the timeline
    /// passed their frame.
    fn probe_release_later(&mut self) {
        if self.pixprobe.later.is_empty() {
            return;
        }
        // SAFETY: a timeline query on a live semaphore.
        let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        let (now, keep): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pixprobe.later).into_iter().partition(|l| l.0 <= done);
        self.pixprobe.later = keep;
        for (_, buf, pools) in now {
            self.g.destroy(buf);
            for p in pools {
                // SAFETY: the timeline passed every submission that used it.
                unsafe { self.g.dev.destroy_query_pool(p, None) };
            }
        }
    }

    /// The statistics lines of the probed frame's vertex and mesh draws.
    fn probe_statistics(&self, cfg: &ProbeCfg, mut stats: Vec<ProbeSite>, waited: bool) -> String {
        use std::fmt::Write as _;
        let mut text = String::new();
        if cfg.mesh_queries == vk::QueryPool::null() {
            text.push_str("stats: the device has no mesh shader queries (mesh draws without statistics)
");
        }
        stats.sort_by_key(|s| (s.execute, s.list, s.step));
        for s in stats.iter().filter(|_| waited) {
            let q = s.query.unwrap_or(0);
            let (pool, index) = cfg.pool_of(q);
            let mut v = [[0u64; 5]; 1];
            let shaders = self.sources.get(&s.pipeline).map(|s| s.shaders.iter().map(|(st, h)| format!("{st}:{h}")).collect::<Vec<_>>().join(" ")).unwrap_or_default();
            let head = format!("stats e{} l{} d{} {shaders}", s.execute, s.list, s.draw);
            if crate::probe::query_place(q).0 {
                // SAFETY: a query whose submission completed (waited for by the caller).
                let r = unsafe { self.g.dev.get_query_pool_results(pool, index, &mut v, vk::QueryResultFlags::TYPE_64) };
                let [into, out, fragments, task, mesh] = v[0];
                let _ = writeln!(text, "{head}: mesh draw: task invocations {task}, mesh invocations {mesh}, primitives {into} clipped to {out}, fragments {fragments}{}", if r.is_ok() { "" } else { " (not available)" });
            } else {
                let mut w = [[0u64; 4]; 1];
                // SAFETY: as above.
                let r = unsafe { self.g.dev.get_query_pool_results(pool, index, &mut w, vk::QueryResultFlags::TYPE_64) };
                let [vertices, into, out, fragments] = w[0];
                let _ = writeln!(text, "{head}: vertices {vertices}, primitives {into} clipped to {out}, fragments {fragments}{}", if r.is_ok() { "" } else { " (not available)" });
            }
        }
        text
    }

    /// Whether the device answers mesh pipeline statistics (the renderer device enables every
    /// feature it supports, umem create.rs: supported is enabled).
    fn mesh_queries_supported(&self) -> bool {
        let mut mesh = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut mesh);
        // SAFETY: a query on the live physical device; the chain lives across the call.
        unsafe { self.g.instance.get_physical_device_features2(self.g.pdev, &mut f2) };
        mesh.mesh_shader_queries == vk::TRUE
    }

    /// At a Present: ends the probed frame (writes its history), then arms a request.
    pub(super) fn probe_at_present(&mut self) {
        self.watch_next_frame();
        if let Some((cfg, buf, mut sites, value, present)) = self.pixprobe.on.take() {
            let sem = [self.timeline];
            let vals = [value];
            // SAFETY: a wait on the renderer's live timeline (a debug frame: the stall is the probe's).
            let waited = value == 0 || unsafe { self.g.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sem).values(&vals), 10_000_000_000) }.is_ok();
            let used = cfg.next.load(std::sync::atomic::Ordering::Relaxed).min(cfg.size) as usize;
            let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
            let mut text = format!("probe frame: present {present}, unix {unix}, points {:?}, {} squares, {} of {} bytes{}\n", cfg.points, sites.len(), used, cfg.size, if waited { "" } else { " (GPU wait timed out: values may be partial)" });
            if !buf.ptr.is_null() {
                // SAFETY: the mapped readback buffer; the GPU finished the frame (waited above).
                let data = unsafe { std::slice::from_raw_parts(buf.ptr, used) };
                let mut names: std::collections::HashMap<vk::Image, u64> = Default::default();
                for s in &sites {
                    names.entry(s.image).or_insert_with(|| self.images.id_of(s.image).unwrap_or(0));
                }
                // The bytes copied at watched draws, then the draws' statistics, in order.
                let (bytes, rest): (Vec<ProbeSite>, Vec<ProbeSite>) = sites.drain(..).partition(|s| s.what == "bytes");
                for l in self.asked_lines(&bytes, data) {
                    text.push_str(&l);
                    text.push('\n');
                }
                let (stats, squares): (Vec<ProbeSite>, Vec<ProbeSite>) = rest.into_iter().partition(|s| s.query.is_some());
                sites = squares;
                text.push_str(&self.probe_statistics(&cfg, stats, waited));
                let lines = crate::probe::lines(&mut sites, data, &|i| names.get(&i).copied().unwrap_or(0), &|p| self.sources.get(&p).map(|s| s.shaders.iter().map(|(st, h)| format!("{st}:{h}")).collect()).unwrap_or_default());
                for l in lines {
                    text.push_str(&l);
                    text.push('\n');
                }
            }
            // What the images the draws name hold (each once, by its id in the input lines).
            let inputs = std::mem::take(&mut self.pixprobe.inputs);
            let mut named: Vec<u64> = Vec::new();
            for id in inputs.iter().flat_map(|l| l.split([' ', '[', ','])).filter_map(|w| w.strip_prefix("0x")).filter_map(|h| u64::from_str_radix(h, 16).ok()) {
                if named.len() < IMAGES && !named.contains(&id) && self.images.get(id).is_some() {
                    named.push(id);
                }
            }
            let mut contents = if waited { self.image_contents(&named) } else { Vec::new() };
            // The placed records the draws name, looked up and sampled by a shader.
            let mut records: Vec<(u32, u32)> = Vec::new();
            for r in inputs.iter().flat_map(|l| l.split("placed at ").skip(1)).filter_map(|t| t.split('(').nth(1)) {
                let mut w = r.split(' ').filter_map(|h| u32::from_str_radix(h.strip_prefix("0x")?, 16).ok());
                if let (Some(a), Some(b)) = (w.next(), w.next()) {
                    if records.len() < IMAGES && !records.contains(&(a, b)) {
                        records.push((a, b));
                    }
                }
            }
            if waited {
                contents.extend(self.gpu_lookups(&records));
                contents.extend(self.sampler_lines());
            }
            // The title's state of each graphics pipeline the draws name: in their inputs
            // (`pipeline 0x..`) and in the probed squares (`pipe 0x..`, indirect draws included).
            let mut states: Vec<String> = Vec::new();
            let named_pipes = inputs.iter().filter_map(|l| l.split(" pipeline 0x").nth(1)).chain(text.lines().filter_map(|l| l.split(" pipe 0x").nth(1)));
            for id in named_pipes.filter_map(|t| u64::from_str_radix(t.split(' ').next()?, 16).ok()).collect::<Vec<_>>() {
                let key = format!("state {id:#x} ");
                if states.iter().any(|s| s.starts_with(&key)) {
                    continue;
                }
                if let Some(g) = self.sources.get(&id).and_then(|s| s.graphics.as_ref()) {
                    states.push(format!("{key}{g:?}"));
                }
            }
            let path = self.control.as_ref().map(|c| c.dir().join(format!("probe-{present}.txt")));
            let watched = self.watch_frame_end(waited, path, present);
            for l in inputs.iter().chain(&contents).chain(&states).chain(&watched) {
                text.push_str(l);
                text.push('\n');
            }
            text.push_str(&format!("end: {} squares\n", sites.len()));
            if waited {
                // Kept for the next probe.
                self.pixprobe.kept = Some(buf);
                // SAFETY: the pools' queries were in submissions waited for above.
                unsafe {
                    self.g.dev.destroy_query_pool(cfg.queries, None);
                    self.g.dev.destroy_query_pool(cfg.mesh_queries, None);
                }
            } else {
                // The GPU may still write them: released once it passed the frame (never under it).
                self.pixprobe.later.push((value, buf, [cfg.queries, cfg.mesh_queries]));
            }
            if let Some(c) = self.control.as_ref() {
                let path = c.dir().join(format!("probe-{present}.txt"));
                let ok = std::fs::write(&path, text).is_ok();
                c.log(&format!("probe frame of present {present} written to {} ({ok})", path.display()));
            }
        }
        self.probe_release_later();
        if self.pixprobe.on.is_some() || self.pixprobe.asked.is_empty() {
            return;
        }
        // The readback: the one kept, else made, smaller when a size is refused.
        let mut refused = String::new();
        if self.pixprobe.kept.is_none() {
            for size in crate::probe::READBACK_SIZES {
                match self.g.buffer(umem::budget::Account::Other("xuma probe"), size, vk::BufferUsageFlags::TRANSFER_DST, Place::Host) {
                    Ok(b) => {
                        self.pixprobe.kept = Some(b);
                        break;
                    }
                    Err(e) => refused = e,
                }
            }
        }
        let ready = self.pixprobe.kept.is_some();
        let points = match self.pixprobe.asked.attempt(ready) {
            crate::probe::Attempt::Armed(p) => p,
            crate::probe::Attempt::Empty => return,
            crate::probe::Attempt::Later(tries) => {
                if tries == 1 {
                    if let Some(c) = self.control.as_ref() {
                        c.log(&format!("probe: no readback buffer now ({refused}); tried again at each Present"));
                    }
                }
                return;
            }
            crate::probe::Attempt::Dropped(_, tries) => {
                if let Some(c) = self.control.as_ref() {
                    c.log(&format!("probe: given up after {tries} Presents without a readback buffer ({refused})"));
                }
                return;
            }
        };
        match self.pixprobe.kept.take().ok_or_else(|| "no readback".to_owned()) {
            Ok(buf) => {
                let pool = |flags| {
                    // SAFETY: object creation on a live device.
                    unsafe { self.g.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::PIPELINE_STATISTICS).query_count(crate::probe::QUERIES).pipeline_statistics(flags), None) }.unwrap_or(vk::QueryPool::null())
                };
                // (A null pool: none taken, a probe without those statistics.)
                let queries = pool(crate::probe::STATISTICS);
                let mesh_queries = if self.mesh_queries_supported() { pool(crate::probe::MESH_STATISTICS) } else { vk::QueryPool::null() };
                // A query is reset before its first use (VUID-vkCmdBeginQuery-None-00807).
                let pools: Vec<vk::QueryPool> = [queries, mesh_queries].into_iter().filter(|p| *p != vk::QueryPool::null()).collect();
                let reset = self.run_now(|d, cb| {
                    for &p in &pools {
                        // SAFETY: a pool of QUERIES queries made above, recorded outside any pass.
                        unsafe { d.cmd_reset_query_pool(cb, p, 0, crate::probe::QUERIES) };
                    }
                });
                let next = |p: vk::QueryPool| if p == vk::QueryPool::null() || reset.is_err() { crate::probe::QUERIES } else { 0 };
                let cfg = Arc::new(ProbeCfg { points, buffer: buf.buf, size: buf.size, next: AtomicU64::new(0), queries, next_query: next(queries).into(), mesh_queries, next_mesh_query: next(mesh_queries).into(), asks: Default::default(), any_asks: Default::default() });
                self.pixprobe.on = Some((cfg, buf, Vec::new(), 0, self.presents));
            }
            Err(e) => {
                if let Some(c) = self.control.as_ref() {
                    c.log(&format!("probe: no readback buffer ({e})"));
                }
            }
        }
    }
}

/// Records of a table read for its buffer views: a draw's and a dispatch's. A program reads a
/// table's record k at handle + 32 k with no bound but its own declarations (a skinning
/// dispatch's outputs are records 24 and 25), so 16 left programs' later views, and their
/// unordered writes, out of the watch and its write log ("last writer: none").
const DRAW_RECORDS: u32 = 128;
const DISPATCH_RECORDS: u32 = 128;

impl Renderer {
    /// The title's stores the page guards saw (a `WRITTEN` batch at stream position `seq`), kept
    /// in a watched probe frame (one test otherwise).
    pub(super) fn probe_written(&mut self, ranges: &[(u64, u64)], seq: u64) {
        if !self.pixprobe.watching() {
            return;
        }
        let log = &mut self.pixprobe.watch.log;
        for &(at, len) in ranges.iter().take(WRITES.saturating_sub(log.len())) {
            log.push(WriteRec { at, len, what: Wrote::CpuStore { seq }, execute: 0, list: 0, call: 0 });
        }
    }

    /// Title memory as umem shows it now (else as the process reads it).
    fn read_title(&self, at: u64, out: &mut [u8]) -> bool {
        self.g.mem.read_backing(at as usize, out).is_ok() || crate::selfread::read(at, out)
    }

    fn shader_names(&self, pipeline: u64) -> String {
        self.sources.get(&pipeline).map(|s| s.shaders.iter().map(|(st, h)| format!("{st}:{h}")).collect::<Vec<_>>().join(" ")).unwrap_or_else(|| format!("pipeline {pipeline:#x}"))
    }

    pub(super) fn is_compute(&self, pipeline: u64) -> bool {
        self.sources.get(&pipeline).is_some_and(|s| s.graphics.is_none())
    }

    /// The buffer views among the first `n` records of the table at title address `handle`.
    fn table_buffers(&self, handle: u64, n: u32) -> Vec<BufView> {
        (0..n).filter_map(|index| self.record_view(handle + 32 * u64::from(index), index)).collect()
    }

    /// The buffer or constant-buffer view of the descriptor record at title address `at` (a
    /// table's record, or a view heap's entry the program picks by index), as `index`.
    fn record_view(&self, at: u64, index: u32) -> Option<BufView> {
        use frame::views::{ResolvedRef, View, VIEW_TAG};
        let mut b = [0u8; 12];
        if !crate::selfread::read(at, &mut b) {
            return None;
        }
        let w = |i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        if w(0) != VIEW_TAG {
            return None;
        }
        let (unordered, base, size, words, record) = match self.table.resolve_ref([w(0), w(1), w(2)]) {
            ResolvedRef::Borrowed(View::Shader { resource, desc: Some(d) }) => {
                let r = self.t.res.buffer(*resource)?;
                (false, r.address, r.size, *d, format!("entry {} resource {resource:#x}", w(1)))
            }
            ResolvedRef::Borrowed(View::Unordered { resource, desc: Some(d), .. }) => {
                let r = self.t.res.buffer(*resource)?;
                (true, r.address, r.size, *d, format!("entry {} resource {resource:#x}", w(1)))
            }
            ResolvedRef::Placed { unordered, resource, rest, address } if resource[0] == crate::desc::DIM_BUFFER => {
                (unordered, address, u64::from(resource[4]) | u64::from(resource[5]) << 32, rest[..10].try_into().expect("a placed description has 14 words"), format!("placed ({:#x} {:#x}) resource {:x?}", w(1), w(2), &resource[..6]))
            }
            // A constant buffer: read by address, its dwords.
            ResolvedRef::Constant { address, size } | ResolvedRef::Borrowed(&View::Constant { address, size }) => {
                let words = format!("[constant ({:#x} {:#x}) {address:#x}+{size:#x}]", w(1), w(2));
                return Some(BufView { index, unordered: false, range: (address, u64::from(size)), extent: (address, u64::from(size)), element: 4, words });
            }
            _ => return None,
        };
        let span = crate::probe::buffer_view_span(base, size, unordered, &words)?;
        let words = format!("[{record} buffer {base:#x}+{size:#x} desc (decimal) {words:?}: {span}]");
        Some(BufView { index, unordered, range: (span.at, span.len), extent: (base, size), element: span.element, words })
    }

    fn watch_log(&mut self, recs: Vec<WriteRec>) {
        let log = &mut self.pixprobe.watch.log;
        let room = WRITES.saturating_sub(log.len());
        log.extend(recs.into_iter().take(room));
    }

    /// A call of a list in a watched probe frame (diag.rs `trace_draws`, call `ix` of list
    /// `list_id`): the compute state it sets, the title memory it writes.
    pub(super) fn watch_call(&mut self, w: &mut ListWatch, list_id: u64, ix: u32, call: &Call<'_>) {
        let out = self.call_writes(w, list_id, ix, call);
        self.watch_log(out);
    }

    /// What call `ix` of list `list_id` writes in title memory, outside the draws (their
    /// unordered views: [`Renderer::draw_uav_writes`]), with the compute state it sets.
    fn call_writes(&self, w: &mut ListWatch, list_id: u64, ix: u32, call: &Call<'_>) -> Vec<WriteRec> {
        let execute = self.counts.executes;
        let rec = |at: u64, len: u64, what: Wrote| WriteRec { at, len, what, execute, list: list_id, call: ix };
        let buffer = |id: u64| self.t.res.buffer(id);
        let mut out = Vec::new();
        match call {
            Call::SetPipeline(p) => w.pipeline = *p,
            Call::ComputeTable { slot, handle } => {
                w.tables.insert(*slot, *handle);
            }
            Call::ComputeView { slot, address } => {
                w.roots.insert(*slot, *address);
            }
            Call::Dispatch { .. } | Call::DispatchX(_) | Call::ExecuteIndirect { .. } if self.is_compute(w.pipeline) => {
                let shaders = self.shader_names(w.pipeline);
                for (&table, &handle) in &w.tables {
                    for v in self.table_buffers(handle, DISPATCH_RECORDS).into_iter().filter(|v| v.unordered) {
                        out.push(rec(v.range.0, v.range.1, Wrote::Uav { shaders: shaders.clone(), table, index: v.index }));
                    }
                }
                for (&slot, &a) in &w.roots {
                    out.push(rec(a, 0, Wrote::RootView { shaders: shaders.clone(), slot }));
                }
            }
            Call::CopyBufferRegion { dst, dst_offset, src, src_offset, len } => {
                if let Some(d) = buffer(*dst) {
                    out.push(rec(d.address + dst_offset, *len, Wrote::Copy { src: buffer(*src).map_or(0, |s| s.address + src_offset) }));
                }
            }
            Call::CopyResource { dst, src } => {
                if let Some(d) = buffer(*dst) {
                    out.push(rec(d.address, d.size, Wrote::Copy { src: buffer(*src).map_or(0, |s| s.address) }));
                }
            }
            Call::CopyMemory { dst, src, len, .. } => out.push(rec(*dst, *len, Wrote::Copy { src: *src })),
            Call::CopyTextureRegion { dst: Some(d), src, .. } => {
                if let (frame::d3d::TexLocKind::Placed { offset, format, height, depth, row_pitch, .. }, Some(b)) = (d.what, buffer(d.resource)) {
                    // Whole rows of blocks (an unknown format: rows of texels, a cover).
                    let block = frame::tiling::format(format).map_or(1, |f| f.block.max(1));
                    let len = u64::from(row_pitch) * u64::from(height.div_ceil(block)) * u64::from(depth.max(1));
                    out.push(rec(b.address + offset, len.max(1), Wrote::TextureToBuffer { texture: src.as_ref().map_or(0, |s| s.resource) }));
                }
            }
            Call::Write32 { address, .. } => out.push(rec(*address, 4, Wrote::Label)),
            Call::Write64 { address, .. } => out.push(rec(*address, 8, Wrote::Label)),
            Call::ResolveQueries { kind, count, buffer: b, offset, .. } => {
                // The bytes each query resolves to (front.rs `resolve_queries`).
                let each = match kind {
                    0..=2 => 8,
                    3 => 88,
                    _ => 16,
                };
                if let Some(b) = buffer(*b) {
                    out.push(rec(b.address + offset, u64::from(*count) * each, Wrote::Immediate));
                }
            }
            _ => {}
        }
        out
    }

    /// The unordered buffer views of a draw's tables, as writes of call `ix` (none for a
    /// compute pipeline's indirect dispatch: [`Renderer::call_writes`] has it).
    fn draw_uav_writes(&self, list_id: u64, ix: u32, pipeline: u64, tables: &std::collections::BTreeMap<u32, u64>) -> Vec<WriteRec> {
        if self.is_compute(pipeline) {
            return Vec::new();
        }
        let shaders = self.shader_names(pipeline);
        let execute = self.counts.executes;
        tables
            .iter()
            .flat_map(|(&table, &h)| self.table_buffers(h, DRAW_RECORDS).into_iter().filter(|v| v.unordered).map(move |v| (table, v)))
            .map(|(table, v)| WriteRec { at: v.range.0, len: v.range.1, what: Wrote::Uav { shaders: shaders.clone(), table, index: v.index }, execute, list: list_id, call: ix })
            .collect()
    }

    /// The range history (`XUMA_WATCH_RANGES`, xuma-debug watch.rs), at each list of a submission:
    /// the writes no other reporter sees (labels, unordered views of dispatches and draws, root
    /// views of dispatches). Copies and query resolves reach the derived registry, whose entry
    /// reports them. Off: one test a list.
    pub(super) fn watch_ranges_list(&self, list_id: u64, list: &crate::stream::ListRec) {
        if !xuma_debug::watch::on() {
            return;
        }
        let mut w = ListWatch::default();
        let mut tables: std::collections::BTreeMap<u32, u64> = Default::default();
        for (ix, c) in list.calls.iter().enumerate() {
            let Ok(rec) = frame::decode::decode_call(c.entry, list_id, list.args(c)) else { continue };
            let ix = ix as u32;
            let mut out = self.call_writes(&mut w, list_id, ix, &rec.call);
            match rec.call {
                Call::GraphicsTable { slot, handle } => {
                    tables.insert(slot, handle);
                }
                Call::Draw { .. } | Call::DrawIndexed { .. } | Call::ExecuteIndirect { .. } | Call::DispatchMesh { .. } | Call::DispatchMeshX { .. } => {
                    out.extend(self.draw_uav_writes(list_id, ix, w.pipeline, &tables));
                }
                _ => {}
            }
            for r in out.iter().filter(|r| matches!(r.what, Wrote::Label | Wrote::Uav { .. } | Wrote::RootView { .. })) {
                xuma_debug::watch::note(r.at, r.len, "gpu", || r.to_string());
            }
        }
    }

    /// A draw of a watched probe frame (diag.rs `trace_draws`): when its shaders are watched,
    /// each buffer view of its tables and each root view, with the last write over it seen in
    /// the frame, its pages' marks, the derived objects over it and its first bytes; then the
    /// draw's own unordered writes join the log.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn watch_draw(&mut self, at: (u32, bool), list_id: u64, ix: u32, draw: u32, pipeline: u64, tables: &std::collections::BTreeMap<u32, u64>, roots: &std::collections::BTreeMap<u32, u64>, heap: Option<u64>) {
        // (A compute program's dispatch comes here with its compute tables and roots: watched, it
        // gets the same lines; its unordered writes are `watch_call`'s.)
        let views: Vec<(u32, BufView)> = tables.iter().flat_map(|(&t, &h)| self.table_buffers(h, DRAW_RECORDS).into_iter().map(move |v| (t, v))).collect();
        let shaders = self.shader_names(pipeline);
        let execute = self.counts.executes;
        let first_calls = {
            let n = self.pixprobe.watch.calls.entry(pipeline).or_default();
            *n += 1;
            *n <= WATCH_CALLS
        };
        if first_calls && self.sources.get(&pipeline).is_some_and(|s| crate::probe::watched(watch_filter(), &s.shaders)) {
            const ROOT_BYTES: u64 = 0x80;
            let named = views
                .iter()
                .map(|(t, v)| (format!("t{t}[{}] {} {}", v.index, if v.unordered { "uav" } else { "srv" }, v.words), v.range, v.extent))
                .chain(roots.iter().map(|(s, &a)| (format!("rv{s} root {}", Self::alias_reads(a, ALIAS_BYTES)), (a, ROOT_BYTES), (a, ROOT_BYTES))));
            let mut lines = Vec::new();
            let mut ranges = Vec::new();
            for (name, range, extent) in named {
                // The memory agent's draw-keyed page watch (umem pagewatch): this view's page, sampled from now on.
                let _ = umem::pagewatch::request(range.0);
                let writer = crate::probe::last_writer(&self.pixprobe.watch.log, range, extent).map_or_else(|| "none seen in the frame before the draw".to_owned(), ToString::to_string);
                // Every write over it in the frame before the draw (a pre-skinning pass's UAV over
                // the range a mesh reads, with its program), and the buffer the view lies in (a
                // pool tells itself by its size).
                let writers = crate::probe::writers_over(&self.pixprobe.watch.log, range, extent);
                let all = if writers.is_empty() { String::new() } else { format!(" | {} writes over it in the frame, from the first: {}", writers.len(), writers.iter().map(|w| w.to_string()).collect::<Vec<_>>().join("; ")) };
                let buffer = format!("in buffer {:#x}+{:#x} ({} MiB) at offset {:#x}", extent.0, extent.1, extent.1 >> 20, range.0.saturating_sub(extent.0));
                let page = umem::pagesync::state(range.0);
                let derived = umem::derived::over(range.0, range.1.max(1)).len();
                let mut b = vec![0u8; range.1.min(WATCH_BYTES) as usize];
                let bytes = if b.is_empty() {
                    "empty".to_owned()
                } else if self.read_title(range.0, &mut b) {
                    ranges.push((range.0, b.len(), b.clone()));
                    crate::probe::float4_rows(&b)
                } else {
                    "unreadable".to_owned()
                };
                lines.push(format!(
                    "watch e{execute} list {list_id:#x} draw {draw} call {ix} {shaders}: {name} {:#x}+{:#x} {buffer} | last writer: {writer}{all} | page {:#x} written {} early {:?} views {} | derived over it {derived} | at draw {bytes}",
                    range.0, range.1, page.number, page.written, page.early, page.views
                ));
            }
            // Root views: their head as the GPU reads it at the draw (`ByteAsks`), against the CPU.
            for (&s, &a) in roots {
                self.ask_at_draw(at, ix, format!("e{execute} list {list_id:#x} call {ix} rv{s} {a:#x}+{ROOT_BYTES:#x}"), a, ROOT_BYTES);
            }
            lines.extend(self.watch_reads_at(at, execute, list_id, ix, &views, tables, heap, &shaders, &mut ranges));
            let watch = &mut self.pixprobe.watch;
            watch.lines.extend(lines.into_iter().take(WATCH_LINES.saturating_sub(watch.lines.len())));
            for r in ranges {
                if watch.ranges.len() < WATCH_RANGES && !watch.ranges.iter().any(|x| x.0 == r.0) {
                    watch.ranges.push(r);
                }
            }
        }
        let out = self.draw_uav_writes(list_id, ix, pipeline, tables);
        self.watch_log(out);
    }

    /// Title bytes through the title's CPU address only (`selfread`): what the title's CPU sees.
    fn read_cpu(at: u64, n: usize) -> Option<Vec<u8>> {
        let mut b = vec![0u8; n];
        crate::selfread::read(at, &mut b).then_some(b)
    }

    /// Title bytes as the GPU reads them: copied from the title window by a GPU copy into a
    /// readback (a debug submission, waited for). `None` for a range the window does not hold.
    fn read_gpu(&self, ranges: &[(u64, usize)]) -> Vec<Option<Vec<u8>>> {
        use crate::front::Catalog as _;
        let total: usize = ranges.iter().map(|r| r.1).sum();
        if total == 0 {
            return vec![None; ranges.len()];
        }
        let Ok(buf) = self.g.buffer(umem::budget::Account::Other("xuma probe"), total as u64, vk::BufferUsageFlags::TRANSFER_DST, Place::Host) else {
            return vec![None; ranges.len()];
        };
        let mut at = 0u64;
        let copies: Vec<Option<(vk::Buffer, vk::BufferCopy)>> = ranges
            .iter()
            .map(|&(a, n)| {
                let dst = at;
                at += n as u64;
                self.t.locate(a, n as u64).map(|(src, off)| (src, vk::BufferCopy { src_offset: off, dst_offset: dst, size: n as u64 }))
            })
            .collect();
        let done = self.run_now(|d, cb| {
            for (src, region) in copies.iter().flatten() {
                // SAFETY: a window buffer and the readback, the region inside both.
                unsafe { d.cmd_copy_buffer(cb, *src, buf.buf, &[*region]) };
            }
        });
        let mut out = Vec::new();
        let mut at = 0usize;
        for (&(_, n), c) in ranges.iter().zip(&copies) {
            // SAFETY: the mapped readback buffer, written by the copies waited for above.
            let bytes = unsafe { std::slice::from_raw_parts(buf.ptr.add(at), n) }.to_vec();
            out.push((c.is_some() && done.is_ok()).then_some(bytes));
            at += n;
        }
        self.g.destroy(buf);
        out
    }

    /// One line of a watched view's bytes through the CPU and through the GPU, each against what
    /// it was before (`before`: the bytes at the draw or at the probed frame's end).
    fn cpu_gpu_line(head: &str, cpu: Option<&Vec<u8>>, gpu: Option<&Vec<u8>>, before: Option<(&Option<Vec<u8>>, &Option<Vec<u8>>)>) -> String {
        let side = |now: Option<&Vec<u8>>, was: Option<&Option<Vec<u8>>>| match (now, was) {
            (None, _) => "not read".to_owned(),
            (Some(b), Some(Some(w))) => format!("{} {}", if b == w { "same" } else { "changed" }, crate::probe::float4_rows(b)),
            (Some(b), _) => crate::probe::float4_rows(b),
        };
        let agree = match (cpu, gpu) {
            (Some(c), Some(g)) if c == g => "cpu and gpu SAME",
            (Some(_), Some(_)) => "cpu and gpu DIFFER",
            _ => "cpu or gpu not read",
        };
        format!("{head}: cpu {} | gpu {} | {agree}", side(cpu, before.map(|b| b.0)), side(gpu, before.map(|b| b.1)))
    }

    /// The range history (`XUMA_WATCH_RANGES`): each range's writes and mapping changes since
    /// startup, then its bytes now through every address that shows its pages (the ledger's
    /// views), page by page, with the number of distinct physical pages.
    fn range_lines() -> Vec<String> {
        let mut out = Vec::new();
        for (i, &(at, len)) in xuma_debug::watch::ranges().iter().enumerate() {
            let history = xuma_debug::watch::history(i);
            out.push(format!("range {i} {at:#x}+{len:#x}: {} notes since startup", history.len()));
            out.extend(history.into_iter().map(|l| format!("range {i} {l}")));
            let mut pages = std::collections::BTreeSet::new();
            for (base, off, n) in crate::probe::page_parts(at, len, umem::ledger::PAGE) {
                let state = umem::pagesync::state(base);
                pages.insert(state.number);
                let views = umem::pagesync::views_at(base);
                let reads: Vec<(u64, Option<Vec<u8>>)> = views.iter().map(|&v| (v, Self::read_cpu(v + off, n as usize))).collect();
                let prints: std::collections::BTreeSet<Option<u64>> = reads.iter().map(|(_, b)| b.as_ref().map(|b| crate::probe::print(b))).collect();
                out.push(format!(
                    "range {i} page at {base:#x} (bytes {off:#x}+{n:#x}): physical page {} written {} early {:?}, shown at {} addresses, {}",
                    state.number,
                    state.written,
                    state.early,
                    views.len(),
                    if prints.len() <= 1 { "every read the same" } else { "READS DIFFER" }
                ));
                for (v, b) in reads {
                    let first = b.as_ref().map_or("unreadable".to_owned(), |b| crate::probe::float4_rows(&b[..b.len().min(32)]));
                    out.push(format!("range {i}   through {v:#x}: print {:x?} first {first}", b.as_ref().map(|b| crate::probe::print(b))));
                }
            }
            out.push(format!("range {i}: {} distinct physical pages under it", pages.len()));
        }
        out
    }

    /// Every other address that shows the physical pages of `[a, a + len)` (the ledger's views),
    /// with the CPU's read of the same bytes through each: an alias that reads otherwise than the
    /// address the draw names is a defect of identity.
    fn alias_reads(a: u64, len: u64) -> String {
        let mut out = Vec::new();
        for (base, off, n) in crate::probe::page_parts(a, len, umem::ledger::PAGE) {
            let page = umem::pagesync::state(base).number;
            let own = Self::read_cpu(base + off, n as usize);
            let views: Vec<u64> = umem::pagesync::views_at(base).into_iter().filter(|&v| v != base).collect();
            let reads: Vec<String> = views
                .iter()
                .map(|&v| {
                    let b = Self::read_cpu(v + off, n as usize);
                    let same = if b == own { "same" } else { "OTHER BYTES" };
                    format!("via {:#x} {same}: {}", v + off, b.as_ref().map_or("unreadable".to_owned(), |b| crate::probe::float4_rows(b)))
                })
                .collect();
            out.push(format!("[page {page} at {base:#x}, {} other addresses{}{}]", views.len(), if reads.is_empty() { "" } else { ": " }, reads.join("; ")));
        }
        out.join(" ")
    }

    /// A GPU copy of `[a, a + len)` asked right after call `ix` of the list at position `at.0` (when
    /// that call is in the part being built, `at.1`), with the CPU's bytes there now to compare.
    fn ask_at_draw(&mut self, at: (u32, bool), ix: u32, what: String, a: u64, len: u64) {
        let Some(cfg) = self.probe_cfg().filter(|_| at.1 && len > 0) else { return };
        let tag = self.pixprobe.watch.asked.len() as u32;
        let cpu = Self::read_cpu(a, len as usize).unwrap_or_default();
        self.pixprobe.watch.asked.push((what, a, cpu));
        cfg.ask(self.counts.executes, at.0, ix, (tag, a, len));
    }

    /// The draw's dwords and indexed reads (`XUMA_PROBE_DWORDS`, `XUMA_PROBE_INDEXED`) over its
    /// table views `views` (root table slot, view): lines; each indexed range is also followed to
    /// the frame's end and the next frame (`ranges`) and copied on the GPU at the draw.
    #[allow(clippy::too_many_arguments)]
    fn watch_reads_at(&mut self, at: (u32, bool), execute: u64, list_id: u64, ix: u32, views: &[(u32, BufView)], tables: &std::collections::BTreeMap<u32, u64>, heap: Option<u64>, shaders: &str, ranges: &mut Vec<(u64, usize, Vec<u8>)>) -> Vec<String> {
        use crate::probe::IndexedInto;
        let (dwords, indexed) = watch_reads();
        let view = |t: crate::probe::TableView| views.iter().find(|(s, v)| *s == t.table && v.index == t.index).map(|(_, v)| v.range);
        let read = |d: &crate::probe::Dwords| -> Option<Vec<u32>> {
            let (a, n) = view(d.view)?;
            let off = 4 * u64::from(d.dword);
            if off + 4 * u64::from(d.count) > n {
                return None;
            }
            let b = Self::read_cpu(a + off, 4 * d.count as usize)?;
            Some(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
        };
        let one = |d: &crate::probe::Dwords| read(&crate::probe::Dwords { count: 1, ..*d }).and_then(|w| w.first().copied());
        let mut out = Vec::new();
        let head = format!("watch e{execute} list {list_id:#x} call {ix}");
        for d in dwords {
            let name = format!("t{}[{}] dword {}+{}", d.view.table, d.view.index, d.dword, d.count);
            out.push(match read(d) {
                Some(w) => format!("{head} {name}: {}", w.iter().map(|&x| format!("{x:#x} ({})", x as i32)).collect::<Vec<_>>().join(" ")),
                None => {
                    // Not a buffer view of the table: the record's own words, as the program reads them.
                    let raw = tables.get(&d.view.table).map(|&h| {
                        let mut b = [0u8; 32];
                        let at = h + 32 * u64::from(d.view.index);
                        if crate::selfread::read(at, &mut b) {
                            format!("record at {at:#x}: {}", crate::probe::dword_rows(&b))
                        } else {
                            format!("record at {at:#x} unreadable")
                        }
                    });
                    format!("{head} {name}: not read (no buffer view there, or past its end); {}", raw.unwrap_or_else(|| "no such table".to_owned()))
                }
            });
        }
        let mut writes = Vec::new();
        for x in indexed {
            let src = format!("t{}[{}] dword {}", x.from.view.table, x.from.view.index, x.from.dword);
            let Some(index) = one(&x.from) else {
                out.push(format!("{head} {src}: the index not read"));
                continue;
            };
            // The view the dword picks, the element it starts at and the element size.
            let (name, range, first, element, unordered) = match x.into {
                IndexedInto::View { view: v, stride } => {
                    let name = format!("{src} -> t{}[{}] stride {stride} x{}", v.table, v.index, x.count);
                    let Some(r) = view(v) else {
                        out.push(format!("{head} {name}: no such view"));
                        continue;
                    };
                    (name, r, index, stride, false)
                }
                IndexedInto::Heap { base } => {
                    let Some(h) = heap else {
                        out.push(format!("{head} {src} -> heap entry {index}: no view heap bound"));
                        continue;
                    };
                    let Some(v) = self.record_view(h + 32 * u64::from(index), index) else {
                        out.push(format!("{head} {src} -> heap entry {index} at {:#x}: not a buffer view (or not readable)", h + 32 * u64::from(index)));
                        continue;
                    };
                    let first = match base {
                        Some(b) => match one(&b) {
                            Some(f) => f,
                            None => {
                                out.push(format!("{head} {src} -> heap entry {index}: the base t{}[{}] dword {} not read", b.view.table, b.view.index, b.dword));
                                continue;
                            }
                        },
                        None => 0,
                    };
                    let name = format!("{src} -> heap entry {index} {} {} from element {first} x{}", if v.unordered { "uav" } else { "srv" }, v.words, x.count);
                    if v.unordered {
                        // The program writes through it: the frame's writes over its range say so.
                        writes.push(WriteRec { at: v.range.0, len: v.range.1, what: Wrote::HeapUav { shaders: shaders.to_owned(), index }, execute, list: list_id, call: ix });
                    }
                    (name, v.range, first, v.element, v.unordered)
                }
            };
            let Some(range) = crate::probe::element_range(range, first, element, x.count) else {
                out.push(format!("{head} {name}: element {first:#x} ({}) not in the view", first as i32));
                continue;
            };
            let len = range.1.min(INDEXED_BYTES);
            let cpu = Self::read_cpu(range.0, len as usize);
            let rows = |b: &Vec<u8>| match element { 4 => crate::probe::dword_rows(b), 2 => format!("u16 {}", crate::probe::u16_rows(b)), _ => crate::probe::float4_rows(b) };
            out.push(format!("{head} {name}: at {:#x}+{len:#x}{} | cpu at the call {}", range.0, if unordered { " (written by the call)" } else { "" }, cpu.as_ref().map_or("unreadable".to_owned(), rows)));
            if let Some(b) = cpu {
                ranges.push((range.0, len as usize, b));
            }
            self.ask_at_draw(at, ix, format!("e{execute} list {list_id:#x} call {ix} {name}"), range.0, len);
        }
        self.watch_log(writes);
        out
    }

    /// The bytes copied on the GPU at the draws' queue positions (`ByteAsks`), against what the
    /// CPU read there at the draw.
    fn asked_lines(&self, sites: &[ProbeSite], data: &[u8]) -> Vec<String> {
        let asked = &self.pixprobe.watch.asked;
        let mut out: Vec<String> = sites
            .iter()
            .filter_map(|s| {
                let (what, a, cpu) = asked.get(s.draw as usize)?;
                let gpu = data.get(s.offset as usize..s.offset as usize + s.w as usize)?;
                // An empty CPU read is one the title's CPU address could not serve (GPU-only
                // memory): not a difference.
                let agree = if cpu.is_empty() { "cpu UNREADABLE (gpu only)" } else if gpu == &cpu[..] { "cpu and gpu SAME" } else { "cpu and gpu DIFFER" };
                Some(format!("watch gpu at draw {what} ({a:#x}): {agree} | gpu {} | cpu {}", crate::probe::float4_rows(gpu), crate::probe::float4_rows(cpu)))
            })
            .collect();
        let copied: std::collections::BTreeSet<u32> = sites.iter().map(|s| s.draw).collect();
        out.extend(asked.iter().enumerate().filter(|(t, _)| !copied.contains(&(*t as u32))).map(|(_, (what, a, _))| format!("watch gpu at draw {what} ({a:#x}): NOT COPIED (not in the window, or past one buffer of it)")));
        out
    }

    /// The end of a watched probe frame (the GPU waited for): the watch lines; each watched view
    /// read through the CPU and through the GPU, against its bytes at the draw; the range
    /// history. The views are read again one frame later ([`Renderer::watch_next_frame`]).
    fn watch_frame_end(&mut self, waited: bool, path: Option<std::path::PathBuf>, present: u64) -> Vec<String> {
        let watch = std::mem::take(&mut self.pixprobe.watch);
        let mut out = watch.lines;
        let mut kept = Vec::new();
        if waited {
            let asked: Vec<(u64, usize)> = watch.ranges.iter().map(|r| (r.0, r.1)).collect();
            let gpu = self.read_gpu(&asked);
            for ((at, n, at_draw), gpu) in watch.ranges.into_iter().zip(gpu) {
                let cpu = Self::read_cpu(at, n);
                let draw = Some(at_draw);
                out.push(Self::cpu_gpu_line(&format!("watch view {at:#x} at frame end (against the draw)"), cpu.as_ref(), gpu.as_ref(), Some((&draw, &draw))));
                kept.push((at, n, cpu, gpu));
            }
        } else {
            out.push("watch views: not read at frame end (GPU wait timed out)".into());
        }
        out.extend(Self::range_lines());
        self.pixprobe.watch.next = path.filter(|_| !kept.is_empty()).map(|p| (present, p, kept));
        out
    }

    /// One frame after a watched probe frame, at the Present: the GPU waited for (a debug frame),
    /// each watched view read again through the CPU and the GPU and compared with the probed
    /// frame's end, appended to its file. An animated buffer changes; one that does not is the
    /// same bytes every frame.
    fn watch_next_frame(&mut self) {
        let Some((present, path, ranges)) = self.pixprobe.watch.next.take() else { return };
        let sem = [self.timeline];
        let vals = [self.serial];
        // SAFETY: a wait on the renderer's live timeline (a debug frame: the stall is the probe's).
        let waited = self.serial == 0 || unsafe { self.g.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&sem).values(&vals), 10_000_000_000) }.is_ok();
        let mut text = format!("watch next frame: present {}, after the probed frame's present {present}{}\n", self.presents, if waited { "" } else { " (GPU wait timed out)" });
        let asked: Vec<(u64, usize)> = ranges.iter().map(|r| (r.0, r.1)).collect();
        let gpu = self.read_gpu(&asked);
        let (mut changed, mut same) = (0, 0);
        for ((at, n, cpu_end, gpu_end), gpu) in ranges.into_iter().zip(gpu) {
            let cpu = Self::read_cpu(at, n);
            match (&cpu, &cpu_end) {
                (Some(a), Some(b)) if a == b => same += 1,
                (Some(_), Some(_)) => changed += 1,
                _ => {}
            }
            text.push_str(&Self::cpu_gpu_line(&format!("watch next {at:#x} (against the probed frame's end)"), cpu.as_ref(), gpu.as_ref(), Some((&cpu_end, &gpu_end))));
            text.push('\n');
        }
        text.push_str(&format!("watch end: through the CPU {changed} changed (animated), {same} the same\n"));
        let ok = std::fs::OpenOptions::new().append(true).open(&path).and_then(|mut f| std::io::Write::write_all(&mut f, text.as_bytes())).is_ok();
        if let Some(c) = self.control.as_ref() {
            c.log(&format!("probe watch of present {present}: next frame appended to {} ({ok})", path.display()));
        }
    }
}
