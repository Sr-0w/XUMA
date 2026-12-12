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

/// How often a warm writes the cache compiled so far: rarely, as the driver holds the cache while
/// it writes its data (8 parts of about 650 MB), and every five minutes the compiles slowed
/// eightfold (xr75).
const SAVE_EVERY: std::time::Duration = std::time::Duration::from_secs(1200);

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
    let mut last_save = Instant::now();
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
        compiler.request(Job { id: n as u64, cache, layout, stages, graphics });
        asked += 1;
        // A short queue: the pipelines made are taken as they come.
        while compiler.in_flight > threads * 4 {
            if let Some((_, r)) = compiler.wait_one() {
                take(r, &mut made, &mut hits, &mut cold, &mut failed, &mut first_error);
                tell(made + failed + untranslated, false);
            }
        }
        // What is compiled so far is kept on disk now and then: a warm cut short (a run's time
        // limit, xr74: 40 min lost at 96 %) starts the next time from there, not from nothing.
        if last_save.elapsed() >= SAVE_EVERY {
            pipes.save_cache(&g.dev)?;
            last_save = Instant::now();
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
