//! The probe frame's life on the renderer (probe.rs): armed by the control channel's
//! `probe x y [win]; x y [win] ...` at a Present, it covers the Executes up to the next Present,
//! then waits for the GPU (a debug frame: labelled invasive) and writes
//! `XUMA_DEBUG_DIR/probe-<present>.txt` in the reference renderer's line format.

use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use ash::vk;

use super::Renderer;
use crate::gpu::{Buffer, Place};
use crate::probe::{ProbeCfg, ProbeSite};

/// The readback buffer of one probe frame (a frame's draws times its targets and points).
const BYTES: u64 = 256 << 20;

#[derive(Default)]
pub(super) struct ProbeFrame {
    /// A request read at a Present, armed at the next one.
    asked: Option<Vec<(f32, f32, u32)>>,
    /// The frame being probed: its request and buffer, the squares, the last submission's value.
    on: Option<(Arc<ProbeCfg>, Buffer, Vec<ProbeSite>, u64, u64)>,
    /// What the frame's draws read (diag.rs `trace_draws`), by Execute.
    inputs: Vec<String>,
}

impl ProbeFrame {
    pub(super) fn active(&self) -> bool {
        self.on.is_some()
    }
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
        self.pixprobe.asked = Some(points);
        format!("{line}: {n} points, the next frame is probed (invasive: every draw ends its pass)")
    }

    /// The inputs of a list's draws, kept for the probed frame's file.
    pub(super) fn probe_inputs(&mut self, lines: &[String]) {
        if self.pixprobe.active() && self.pixprobe.inputs.len() < INPUT_LINES {
            let e = self.counts.executes;
            self.pixprobe.inputs.extend(lines.iter().map(|l| format!("in e{e} {l}")));
        }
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

    /// The statistics lines of the probed frame's vertex draws.
    fn probe_statistics(&self, cfg: &ProbeCfg, mut stats: Vec<ProbeSite>, waited: bool) -> String {
        use std::fmt::Write as _;
        let mut text = String::new();
        stats.sort_by_key(|s| (s.execute, s.list, s.step));
        for s in stats.iter().filter(|_| waited) {
            let mut v = [[0u64; 4]; 1];
            // SAFETY: a query whose submission completed (waited for by the caller).
            let r = unsafe { self.g.dev.get_query_pool_results(cfg.queries, s.query.unwrap_or(0), &mut v, vk::QueryResultFlags::TYPE_64) };
            let shaders = self.sources.get(&s.pipeline).map(|s| s.shaders.iter().map(|(st, h)| format!("{st}:{h}")).collect::<Vec<_>>().join(" ")).unwrap_or_default();
            let [vertices, into, out, fragments] = v[0];
            let _ = writeln!(text, "stats e{} l{} d{} {shaders}: vertices {vertices}, primitives {into} clipped to {out}, fragments {fragments}{}", s.execute, s.list, s.draw, if r.is_ok() { "" } else { " (not available)" });
        }
        text
    }

    /// At a Present: ends the probed frame (writes its history), then arms a request.
    pub(super) fn probe_at_present(&mut self) {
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
                // The draws' statistics, in order.
                let (stats, squares): (Vec<ProbeSite>, Vec<ProbeSite>) = sites.drain(..).partition(|s| s.query.is_some());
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
            for l in inputs.iter().chain(&contents).chain(&states) {
                text.push_str(l);
                text.push('\n');
            }
            text.push_str(&format!("end: {} squares\n", sites.len()));
            self.g.destroy(buf);
            // SAFETY: the pool's queries were in submissions waited for above.
            unsafe { self.g.dev.destroy_query_pool(cfg.queries, None) };
            if let Some(c) = self.control.as_ref() {
                let path = c.dir().join(format!("probe-{present}.txt"));
                let ok = std::fs::write(&path, text).is_ok();
                c.log(&format!("probe frame of present {present} written to {} ({ok})", path.display()));
            }
        }
        let Some(points) = self.pixprobe.asked.take() else { return };
        match self.g.buffer(umem::budget::Account::Other("xuma probe"), BYTES, vk::BufferUsageFlags::TRANSFER_DST, Place::Host) {
            Ok(buf) => {
                // SAFETY: object creation on a live device.
                let queries = unsafe { self.g.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::PIPELINE_STATISTICS).query_count(crate::probe::QUERIES).pipeline_statistics(crate::probe::STATISTICS), None) };
                let (queries, next_query) = match queries {
                    Ok(q) => (q, 0.into()),
                    // (None taken: a probe without statistics.)
                    Err(_) => (vk::QueryPool::null(), crate::probe::QUERIES.into()),
                };
                let cfg = Arc::new(ProbeCfg { points, buffer: buf.buf, size: buf.size, next: AtomicU64::new(0), queries, next_query });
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
