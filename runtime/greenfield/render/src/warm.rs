//! Warming the pipeline cache: every pipeline the title recorded (the store's source database),
//! made exactly as a run makes it (the same translations database, layouts, rectangle stages,
//! create infos and cache part), on every core, then the cache parts written to disk.
//!
//! Runs as `xuma xuma-warm` (later `xuma warm`): the AMD Windows driver keys its pipeline cache
//! entries by the executable's name (STATE.md vk25), so a cache warmed by another executable is
//! not the run's. A pipeline the run finds in the cache takes well under a millisecond; a cold one
//! about a second, and the Execute that needs it waits for it.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::compile::{Compiler, Job};
use crate::gpu::Gpu;
use crate::heap::Heap;
use crate::pipelines::{CACHE_PARTS, Pipelines, STATIC_SAMPLERS, Translation};
use crate::sampler::SamplerLimits;
use crate::translation;

/// A checkpoint every this long: one part of the cache (in turn) read from the driver and written
/// on a thread of its own, so that a warm cut short resumes from what it compiled. One part at a
/// time: the driver may hold a part while it serializes it (xr75 slowed eightfold with all eight
/// written every five minutes; the timeline shows whether one part does).
const CHECKPOINT_EVERY: std::time::Duration = std::time::Duration::from_secs(60);
/// A line of the timeline every this long.
const WINDOW: std::time::Duration = std::time::Duration::from_secs(30);

/// The driver's limit on one part's data (~1.43 GiB, STATE.md vk24): a part near it is said aloud.
const PART_LIMIT: u64 = 1_400 << 20;

/// Warms every recorded pipeline of `store` with the translations of `db`, which states the
/// contract named `contract`.
pub fn run(mem: Arc<umem::Memory>, store: &Path, db: &Path, contract: &str) -> Result<(), String> {
    // The shared cache is the run's pipelines: under the validation layer GPU-assisted checks
    // instrument every shader (the cache would hold pipelines no plain run makes), and the others
    // only slow the warm down.
    refuse_under_validation(umem::validation::requested())?;
    let rect_tool = xuma_translate::contract::translator_source()[..16].to_owned();
    let flags = rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY;
    let src = rusqlite::Connection::open_with_flags(store.join("source.sqlite"), flags).map_err(|e| format!("source database: {e}"))?;
    let tr = rusqlite::Connection::open_with_flags(db, flags).map_err(|e| format!("translations database {}: {e}", db.display()))?;
    println!("xuma-warm: source {}, translations {}, rect-gs {rect_tool}", store.join("source.sqlite").display(), db.display());

    let g = Arc::new(Gpu::new(mem));
    // The same target formats as the run's pipelines (images.rs).
    crate::images::alpha8_native(&g);
    crate::gfx::raster_native(&g);
    let heap = Heap::new(&g)?;
    let lim = SamplerLimits { max_aniso: g.limits.max_sampler_anisotropy, max_bias: g.limits.max_sampler_lod_bias, custom_border: true };
    for l in crate::pipelines::claim_cache(&g, contract)? {
        println!("xuma-warm: {l}");
    }
    let mut pipes = Pipelines::new(&g.dev, heap.sets, lim)?;
    println!("xuma-warm: cache read at start: {} MiB in {CACHE_PARTS} parts", pipes.cache_loaded >> 20);
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).saturating_sub(1).max(1);
    let mut compiler = Compiler::new(g.dev.clone(), threads).map_err(|e| format!("compile threads: {e}"))?;

    let lines: Vec<String> = src.prepare("SELECT line FROM pipelines").and_then(|mut q| q.query_map([], |r| r.get(0)).map(|it| it.filter_map(Result::ok).collect())).map_err(|e| format!("pipelines: {e}"))?;
    let mut state_q = src.prepare("SELECT blob FROM states WHERE hash = ?1").map_err(|e| e.to_string())?;
    let mut tr_q = tr.prepare("SELECT s.meta, c.code FROM shaders s JOIN spirv c ON c.hash = s.hash AND c.base = s.base WHERE s.hash = ?1 AND s.base = ?2").map_err(|e| e.to_string())?;
    let mut rect_q = tr.prepare("SELECT spirv FROM rectgs WHERE tool = ?1 AND vs = ?2 AND ps = ?3").map_err(|e| e.to_string())?;
    // `XUMA_WARM_PROGRESS=1`: progress lines for the loading screen (`progress 1 <done> <total>`).
    let progress = std::env::var_os("XUMA_WARM_PROGRESS").is_some_and(|v| v == "1");
    // The count of pipelines finished (made, failed or without translations), one by one, at most
    // every 100 ms: the screen moves with every pipeline the driver completes.
    let total = lines.len();
    let mut last = Instant::now();
    let mut tell = |done: usize, force: bool| {
        if progress && (force || last.elapsed().as_millis() >= 100) {
            println!("progress 1 {done} {}", total.max(done));
            last = Instant::now();
        }
    };
    let t0 = Instant::now();
    // The timeline (`xuma-render-warm.log` beside the cache): compile rate per window, build
    // times by kind, the workers' waits, the checkpoints' read and write times.
    let mut tl = Timeline::new(store.join("xuma-render-warm.log"), threads);
    compiler.keep_timings();
    let mut part_of: Vec<u8> = Vec::with_capacity(lines.len());
    let mut checkpoints = Checkpoints::new();
    let (mut asked, mut untranslated, mut made, mut hits, mut cold, mut failed) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut first_error: Option<String> = None;
    // Each pipeline is let go as soon as it is counted: the cache keeps its data, and 88k live
    // pipelines held ~19 GB and slowed the warm to a crawl (2026-12-11).
    let dev = g.dev.clone();
    let take = |r: Result<crate::front::PipelineEntry, String>, made: &mut usize, hits: &mut usize, cold: &mut usize, failed: &mut usize, first: &mut Option<String>| match r {
        Ok(p) => {
            *made += 1;
            if p.cached { *hits += 1 } else { *cold += 1 }
            // SAFETY: nothing uses the pipeline; it was only made for the cache.
            unsafe { dev.destroy_pipeline(p.pipeline, None) };
        }
        Err(e) => {
            *failed += 1;
            first.get_or_insert(e);
        }
    };
    for (n, line) in lines.iter().enumerate() {
        let Ok(v) = serde_json::from_str::<serde_json::Value>(line) else { continue };
        let shaders: Vec<(String, String)> = v["shaders"].as_array().into_iter().flatten().filter_map(|s| Some((s[0].as_str()?.to_owned(), s[1].as_str()?.to_owned()))).collect();
        let graphics = v["state"].as_str().and_then(|h| state_q.query_row([h], |r| r.get::<_, Vec<u8>>(0)).ok()).and_then(|b| frame::gfx::GraphicsState::parse(&b)).map(Box::new);
        let mut stages = Vec::new();
        for (stage, hash) in &shaders {
            let base = if stage == "pixel" || stage == "PS" { 32 } else { 0 };
            if let Some(t) = tr_q.query_row(rusqlite::params![hash, base], |r| Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, Vec<u8>>(1)?))).ok().and_then(|(m, c)| translation::parse(&m, &c, base).ok()) {
                stages.push(t);
            }
        }
        if stages.len() != shaders.len() || (graphics.is_none() && stages.len() != 1) {
            untranslated += 1;
            continue;
        }
        // The rectangle stage, as `Renderer::pipeline` adds it.
        if graphics.as_ref().is_some_and(|g| g.topology == 19) {
            let of = |st: &str| shaders.iter().find(|(s, _)| s == st).map(|(_, h)| h.clone());
            let gs: Option<Vec<u8>> = match (Some(&rect_tool), of("vertex")) {
                (Some(tool), Some(vs)) => rect_q.query_row(rusqlite::params![tool, vs, of("pixel").unwrap_or_else(|| "none".into())], |r| r.get(0)).ok(),
                _ => None,
            };
            let Some(b) = gs.filter(|b| b.len() % 4 == 0 && b.len() >= 20) else {
                failed += 1;
                first_error.get_or_insert_with(|| format!("no rectangle stage of {shaders:?}"));
                continue;
            };
            stages.push(Translation {
                spirv: b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                stage: ash::vk::ShaderStageFlags::GEOMETRY,
                push_base: 0,
                roots: Vec::new(),
                user_words: Vec::new(),
                user_dwords: 0,
                static_samplers: [None; STATIC_SAMPLERS],
                threads: [1, 1, 1],
                wave: None,
                inputs: Vec::new(),
                needs: 0,
            });
        }
        let refs: Vec<&Translation> = stages.iter().collect();
        let layout = match pipes.layout_for(&g.dev, &refs) {
            Ok(l) => l,
            Err(e) => {
                failed += 1;
                first_error.get_or_insert(e);
                continue;
            }
        };
        let cache = pipes.cache_for(shaders.iter().map(|(s, h)| (s.as_str(), h.as_str())));
        part_of.resize(n + 1, 0);
        part_of[n] = crate::pipelines::cache_part(shaders.iter().map(|(s, h)| (s.as_str(), h.as_str()))) as u8;
        compiler.request(Job { id: n as u64, cache, layout, stages, graphics });
        asked += 1;
        // A short queue: the pipelines made are taken as they come.
        while compiler.in_flight > threads * 4 {
            if let Some((_, r)) = compiler.wait_one() {
                take(r, &mut made, &mut hits, &mut cold, &mut failed, &mut first_error);
                tell(made + failed + untranslated, false);
            }
        }
        tl.add(compiler.take_timings(), &part_of);
        if tl.due() {
            tl.window(n, lines.len(), &checkpoints.take_done());
        }
        if checkpoints.due() {
            checkpoints.start(&pipes, &g.dev, &mut tl);
        }
        if !progress && n % 5000 == 0 {
            println!("xuma-warm: {n}/{} recorded: {made} made ({hits} from the cache, {cold} cold), {failed} failed, {untranslated} untranslated, {:.0} s", lines.len(), t0.elapsed().as_secs_f64());
        }
    }
    while let Some((_, r)) = compiler.wait_one() {
        take(r, &mut made, &mut hits, &mut cold, &mut failed, &mut first_error);
        tell(made + failed + untranslated, false);
    }
    tell(made + failed + untranslated, true);
    tl.add(compiler.take_timings(), &part_of);
    tl.window(lines.len(), lines.len(), &checkpoints.finish());
    tl.summary(lines.len());
    println!("xuma-warm: timeline {}", tl.path.display());
    println!(
        "xuma-warm: done: {asked} asked, {made} made ({hits} from the cache, {cold} cold), {failed} failed, {untranslated} untranslated, in {:.0} s; first error: {}",
        t0.elapsed().as_secs_f64(),
        first_error.as_deref().unwrap_or("none")
    );
    let parts = pipes.save_cache(&g.dev)?;
    for (k, bytes) in &parts {
        let warn = if *bytes >= PART_LIMIT { " (near the driver's limit: its data may come back cut)" } else { "" };
        println!("xuma-warm: cache part {k}: {} MiB{warn}", bytes >> 20);
    }
    if failed > 0 || untranslated > 0 {
        return Err(format!("{failed} pipelines failed, {untranslated} untranslated"));
    }
    // What this warm covered: the loading screen skips the step while it still holds.
    let _ = std::fs::write(store.join("xuma-render-warm.txt"), stamp(lines.len(), db, rect_stages(&tr).map_err(|e| format!("rectangle stages: {e}"))?));
    Ok(())
}

/// The warm's marker: the recorded pipelines, the translations database and the rectangle stages
/// in it that it covered (the database gets those after its translations), and the rules the
/// states were read with.
pub fn stamp(pipelines: usize, db: &Path, rect_stages: usize) -> String {
    format!("{pipelines} {} {rect_stages} rules {}", db.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(), crate::gfx::STATE_RULES)
}

/// How many rectangle stages of this translator the translations database `tr` has.
fn rect_stages(tr: &rusqlite::Connection) -> rusqlite::Result<usize> {
    tr.query_row("SELECT COUNT(*) FROM rectgs WHERE tool = ?1", [&xuma_translate::contract::translator_source()[..16]], |r| r.get::<_, i64>(0)).map(|n| n as usize)
}

/// Whether the cache already covers the store's recorded pipelines with `db`: its parts are on
/// disk, made for the contract named `contract` on this machine's GPU and driver.
pub fn current(store: &Path, db: &Path, contract: &str) -> bool {
    let holds = crate::contract::pipelines_of_this_machine(contract).ok().zip(crate::pipelines::cache_files()).is_some_and(|(want, files)| files.differences(&want).is_empty());
    if !holds {
        return false;
    }
    let Ok(src) = rusqlite::Connection::open_with_flags(store.join("source.sqlite"), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY) else { return false };
    let Ok(n) = src.query_row("SELECT COUNT(*) FROM pipelines", [], |r| r.get::<_, i64>(0)) else { return false };
    let Ok(rects) = rusqlite::Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).and_then(|tr| rect_stages(&tr)) else { return false };
    let parts = (0..CACHE_PARTS).all(|k| crate::pipelines::cache_file(k).is_some_and(|p| p.is_file()));
    parts && std::fs::read_to_string(store.join("xuma-render-warm.txt")).ok().as_deref() == Some(stamp(n as usize, db, rects).as_str())
}

/// A warm made under `XUMA_VK_VALIDATION` is refused (`run`).
fn refuse_under_validation(v: Option<umem::validation::Mode>) -> Result<(), String> {
    match v {
        Some(m) => Err(format!("xuma-warm: refused under XUMA_VK_VALIDATION ({m:?}): warm the pipeline cache without the validation layer")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod validation_tests {
    use umem::validation::Mode;

    #[test]
    fn no_warm_under_the_validation_layer() {
        assert!(super::refuse_under_validation(None).is_ok());
        assert!(super::refuse_under_validation(Some(Mode { core: false, sync: false, gpuav: true })).is_err());
        assert!(super::refuse_under_validation(Some(Mode { core: true, sync: false, gpuav: false })).is_err());
    }
}

/// The checkpoints: one part at a time read from the driver here and written on a thread of its
/// own (whole or not at all: `pipelines::write_part`), the next part only once the last is written.
struct Checkpoints {
    next: usize,
    last: Instant,
    writing: Option<std::thread::JoinHandle<(usize, u64, Result<u64, String>)>>,
    done: Vec<(usize, u64, Result<u64, String>)>,
}

impl Checkpoints {
    fn new() -> Checkpoints {
        Checkpoints { next: 0, last: Instant::now(), writing: None, done: Vec::new() }
    }

    fn due(&mut self) -> bool {
        if self.writing.as_ref().is_some_and(|h| h.is_finished()) {
            if let Ok(r) = self.writing.take().unwrap().join() {
                self.done.push(r);
            }
        }
        self.writing.is_none() && self.last.elapsed() >= CHECKPOINT_EVERY
    }

    /// Reads the next part (timed: the driver may hold the part meanwhile) and starts its write.
    fn start(&mut self, pipes: &Pipelines, dev: &ash::Device, tl: &mut Timeline) {
        let k = self.next % CACHE_PARTS;
        self.next += 1;
        self.last = Instant::now();
        let t = Instant::now();
        match pipes.part_data(dev, k) {
            Ok(data) => {
                let read_us = t.elapsed().as_micros() as u64;
                tl.line(&format!("checkpoint part {k}: {} MiB read from the driver in {:.0} ms", data.len() >> 20, read_us as f64 / 1e3));
                self.writing = std::thread::Builder::new()
                    .name("xuma-warm-write".into())
                    .spawn(move || {
                        let t = Instant::now();
                        let r = crate::pipelines::write_part(k, &data).map(|()| t.elapsed().as_micros() as u64);
                        (k, data.len() as u64, r)
                    })
                    .ok();
            }
            Err(e) => tl.line(&format!("checkpoint part {k}: {e}")),
        }
    }

    fn take_done(&mut self) -> Vec<(usize, u64, Result<u64, String>)> {
        std::mem::take(&mut self.done)
    }

    /// Waits for the write on its way.
    fn finish(&mut self) -> Vec<(usize, u64, Result<u64, String>)> {
        if let Some(h) = self.writing.take() {
            if let Ok(r) = h.join() {
                self.done.push(r);
            }
        }
        self.take_done()
    }
}

/// The warm's timeline: what the compile threads did, window by window, and in all.
struct Timeline {
    path: std::path::PathBuf,
    file: Option<std::fs::File>,
    t0: Instant,
    last: Instant,
    /// This window's builds, and all of them.
    window: Vec<crate::compile::Timing>,
    all: Vec<(crate::compile::Timing, u8)>,
    /// Per worker: lock and queue waits since the start, in microseconds.
    waits: Vec<(u64, u64)>,
}

impl Timeline {
    fn new(path: std::path::PathBuf, workers: usize) -> Timeline {
        let file = std::fs::File::create(&path).ok();
        Timeline { path, file, t0: Instant::now(), last: Instant::now(), window: Vec::new(), all: Vec::new(), waits: vec![(0, 0); workers] }
    }

    fn line(&mut self, s: &str) {
        use std::io::Write;
        if let Some(f) = self.file.as_mut() {
            let _ = writeln!(f, "{:7.1} s  {s}", self.t0.elapsed().as_secs_f64());
        }
    }

    fn add(&mut self, timings: Vec<crate::compile::Timing>, part_of: &[u8]) {
        for t in timings {
            if let Some(w) = self.waits.get_mut(t.worker as usize) {
                w.0 += t.lock_us;
                w.1 += t.recv_us;
            }
            self.all.push((t, part_of.get(t.id as usize).copied().unwrap_or(0)));
            self.window.push(t);
        }
    }

    fn due(&self) -> bool {
        self.last.elapsed() >= WINDOW
    }

    /// One window's line: rate, cold builds, build times by kind, waits, checkpoints written.
    fn window(&mut self, at: usize, total: usize, written: &[(usize, u64, Result<u64, String>)]) {
        let secs = self.last.elapsed().as_secs_f64().max(1e-3);
        self.last = Instant::now();
        let w = std::mem::take(&mut self.window);
        let cold: Vec<&crate::compile::Timing> = w.iter().filter(|t| !t.cached).collect();
        let mut by_kind = String::new();
        for kind in KINDS {
            let mut b: Vec<u64> = cold.iter().filter(|t| t.kind == kind).map(|t| t.build_us).collect();
            if !b.is_empty() {
                b.sort_unstable();
                by_kind.push_str(&format!(" {kind:?} {} p50 {:.0} p99 {:.0} max {:.0} ms;", b.len(), pct(&b, 50), pct(&b, 99), pct(&b, 100)));
            }
        }
        let busy: u64 = w.iter().map(|t| t.build_us).sum();
        let (lock, recv): (u64, u64) = w.iter().fold((0, 0), |a, t| (a.0 + t.lock_us, a.1 + t.recv_us));
        let mut s = format!(
            "{at}/{total}: {:.1} pipelines/s ({} built, {} cold); compile threads busy {:.0} %, waiting for the queue's lock {:.1} s, for a job {:.1} s;{by_kind}",
            w.len() as f64 / secs,
            w.len(),
            cold.len(),
            100.0 * busy as f64 / 1e6 / (secs * self.waits.len() as f64),
            lock as f64 / 1e6,
            recv as f64 / 1e6
        );
        for (k, bytes, r) in written {
            match r {
                Ok(us) => s.push_str(&format!(" part {k} written ({} MiB in {:.0} ms);", bytes >> 20, *us as f64 / 1e3)),
                Err(e) => s.push_str(&format!(" part {k} NOT written: {e};")),
            }
        }
        self.line(&s);
    }

    /// The whole warm: cold build times by kind, by tenth of the warm (later pipelines harder, or
    /// the cache slower as it fills?), by cache part, and each worker's waits.
    fn summary(&mut self, total: usize) {
        let mut out = vec![format!("summary of {} builds", self.all.len())];
        let cold: Vec<&(crate::compile::Timing, u8)> = self.all.iter().filter(|(t, _)| !t.cached).collect();
        let stats = |v: &mut Vec<u64>| -> String {
            v.sort_unstable();
            let sum: u64 = v.iter().sum();
            format!("{} cold, p50 {:.0} p90 {:.0} p99 {:.0} max {:.0} ms, {:.0} s in all", v.len(), pct(v, 50), pct(v, 90), pct(v, 99), pct(v, 100), sum as f64 / 1e6)
        };
        for kind in KINDS {
            let mut b: Vec<u64> = cold.iter().filter(|(t, _)| t.kind == kind).map(|(t, _)| t.build_us).collect();
            if !b.is_empty() {
                out.push(format!("  {kind:?}: {}", stats(&mut b)));
            }
        }
        for tenth in 0..10 {
            let (lo, hi) = (total * tenth / 10, total * (tenth + 1) / 10);
            for kind in KINDS {
                let mut b: Vec<u64> = cold.iter().filter(|(t, _)| t.kind == kind && (lo..hi).contains(&(t.id as usize))).map(|(t, _)| t.build_us).collect();
                if !b.is_empty() {
                    out.push(format!("  pipelines {lo}..{hi} {kind:?}: {}", stats(&mut b)));
                }
            }
        }
        for part in 0..CACHE_PARTS as u8 {
            let mut b: Vec<u64> = cold.iter().filter(|(_, p)| *p == part).map(|(t, _)| t.build_us).collect();
            out.push(format!("  cache part {part}: {}", stats(&mut b)));
        }
        for (k, (lock, recv)) in self.waits.clone().iter().enumerate() {
            out.push(format!("  worker {k}: waited {:.1} s for the queue's lock, {:.1} s for a job", *lock as f64 / 1e6, *recv as f64 / 1e6));
        }
        for l in out {
            self.line(&l);
        }
    }
}

const KINDS: [crate::compile::Kind; 4] = [crate::compile::Kind::Vertex, crate::compile::Kind::Mesh, crate::compile::Kind::Rect, crate::compile::Kind::Compute];

/// The `p`th percentile of sorted microseconds, in milliseconds.
fn pct(sorted: &[u64], p: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted[((sorted.len() - 1) * p / 100).min(sorted.len() - 1)] as f64 / 1e3
}
