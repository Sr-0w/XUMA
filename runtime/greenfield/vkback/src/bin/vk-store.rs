//! The shader store's tool (`xuma_shaderstore::cli`, its shared commands) with the legacy
//! renderer's pipeline-cache bakers:
//!
//! `vk-store bake-compute [--jobs N] [--db <tr-*.sqlite>] [--limit N]`: pre-compiles every
//! compute shader in the store into the active device's `VkPipelineCache` using the exact same
//! `umem` device and `pipejob` pipeline layout/builder as live runs.
//!
//! `vk-store bake-pipelines [--jobs N] [--db <tr-*.sqlite>] [--merge <source.sqlite>] [--limit N]`:
//! optionally merges recorded entries from another `source.sqlite`, then pre-compiles every
//! recorded graphics and compute pipeline into `VkPipelineCache`.
//!
//! The shared commands (`warm`, `seed`, `import`, `stat`, `gc`, `canon`) are `xuma_shaderstore::cli`'s.
//!
//! The store is `VKB_SHADER_STORE` or `~/.local/share/xuma/shader-store` (with legacy read-only fallback).
use ash::vk;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use vkback::pipejob::{self, Code, Gfx, Job};
use vkback::shader::{Containers, Tools};
use vkback::{layout, pipestate, shaderstore};
use xuma_shaderstore::cli::{legacy_fallbacks, merge_source, merged_containers, merged_states, resolve_tr_db, RECT_PIPELINE};

fn main() {
    xuma_translate::dispatch();
    run(std::env::args().skip(1).collect());
}

/// The commands, from `args` (also `xuma vk-store <args>`: the AMD Windows driver keys its
/// pipeline cache entries by the executable's name, so a bake meant for the run has to run as
/// xuma.exe; 2026-12-04, the same binary on the same cache: 1,500 of 1,500 hits as vk-store.exe,
/// 42 as xuma.exe). Exits the process when done.
pub fn run(args: Vec<String>) {
    xuma_shaderstore::cli::run_with(args, &[
        ("bake-compute", "vk-store bake-compute [--jobs N] [--db <tr-*.sqlite>] [--limit N]", bake_compute),
        ("bake-pipelines", "vk-store bake-pipelines [--jobs N] [--db <tr-*.sqlite>] [--merge <source.sqlite>] [--limit N]", bake_pipelines),
    ]);
}

struct BakeArgs {
    jobs: usize,
    db: Option<PathBuf>,
    merge: Option<PathBuf>,
    limit: Option<usize>,
    /// `--from N`: the recorded pipelines from the N-th (a slow stretch looked at alone).
    from: usize,
}

fn parse_bake_args(args: &[String], allow_merge: bool) -> Result<BakeArgs, String> {
    let mut out = BakeArgs { jobs: pipejob::busy_threads().max(1), db: None, merge: None, limit: None, from: 0 };
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let val = args.get(i + 1).ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--jobs" => out.jobs = val.parse::<usize>().map_err(|_| format!("bad --jobs: {val}"))?.max(1),
            "--db" => out.db = Some(PathBuf::from(val)),
            "--limit" => out.limit = Some(val.parse::<usize>().map_err(|_| format!("bad --limit: {val}"))?),
            "--from" => out.from = val.parse::<usize>().map_err(|_| format!("bad --from: {val}"))?,
            "--merge" if allow_merge => out.merge = Some(PathBuf::from(val)),
            other => return Err(format!("unknown option: {other}")),
        }
        i += 2;
    }
    Ok(out)
}


struct BakeDevice {
    _mem: Arc<umem::Memory>,
    dev: vkback::dev::Dev,
    base_layout: layout::Layout,
    pcache: vk::PipelineCache,
    pcache_path: PathBuf,
    before_bytes: u64,
}

impl BakeDevice {
    fn open() -> Result<Self, String> {
        if let Some(reason) = pipejob::cache_skip_reason(
            std::env::var("MESA_VK_TRACE").ok().as_deref(),
            std::env::var("ENABLE_VULKAN_RENDERDOC_CAPTURE").ok().as_deref(),
        ) {
            return Err(format!("refusing to bake pipeline cache: {reason}"));
        }
        let mem = Arc::new(
            umem::Memory::new(umem::Config {
                full_features: true,
                vram_headroom: 512 << 20,
                ..Default::default()
            })
            .map_err(|e| format!("umem: {e}"))?,
        );
        let dev = vkback::dev::Dev::from_umem(mem.clone())?;
        let props = unsafe { dev.instance.get_physical_device_properties(dev.phys) };
        let pcache_path = pipejob::cache_path(&props).ok_or("cannot determine pipeline cache path ($HOME/$XDG_CACHE_HOME)")?;
        let (pcache, how) = pipejob::load_cache(&dev.dev, Some(&pcache_path), None);
        let before_bytes = match how {
            pipejob::CacheLoad::Loaded(n) => n,
            pipejob::CacheLoad::TooBig(n) => {
                eprintln!(
                    "vk-store: warning: existing pipeline cache {} is {:.1} MB (> {} MB limit); rebuilding fresh cache",
                    pcache_path.display(),
                    n as f64 / 1048576.0,
                    pipejob::MAX_CACHE_BYTES >> 20
                );
                0
            }
            pipejob::CacheLoad::Empty | pipejob::CacheLoad::Skipped(_) => 0,
        };
        let heap_slots = std::env::var("VKB_HEAP_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1_245_184);
        let base_layout = layout::make(&dev, heap_slots)?;
        Ok(Self { _mem: mem, dev, base_layout, pcache, pcache_path, before_bytes })
    }

    fn save_and_close(self) -> Result<usize, String> {
        let bytes = pipejob::save_cache(&self.dev.dev, self.pcache, &self.pcache_path)?;
        unsafe {
            self.dev.dev.destroy_pipeline_cache(self.pcache, None);
            self.dev.dev.destroy_pipeline_layout(self.base_layout.pipe, None);
            for s in self.base_layout.sets {
                self.dev.dev.destroy_descriptor_set_layout(s, None);
            }
        }
        Ok(bytes)
    }
}

fn destroy_part(dev: &ash::Device, layout: vk::PipelineLayout, set2: vk::DescriptorSetLayout, samplers: Vec<vk::Sampler>) {
    unsafe {
        dev.destroy_pipeline_layout(layout, None);
        dev.destroy_descriptor_set_layout(set2, None);
        for s in samplers {
            dev.destroy_sampler(s, None);
        }
    }
}

fn bake_compute(store: &Path, raw_args: &[String]) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let args = parse_bake_args(raw_args, false)?;
    let (db, probe) = resolve_tr_db(store, args.db.as_deref())?;
    let source = shaderstore::source_path(store);
    let (legacy_source, legacy_db) = legacy_fallbacks(&source, &db, args.db.is_none());
    let tools = Tools::offline(Containers::Store(Some(source.clone())), db.clone(), probe)
        .with_legacy(legacy_source.clone(), legacy_db);
    tools.preload()?;
    let mut hashes: Vec<String> = merged_containers(&source, legacy_source.as_deref())?
        .into_iter()
        .filter(|(st, _, _)| st == "compute")
        .map(|(_, h, _)| h)
        .collect();
    hashes.sort();
    hashes.dedup();
    if let Some(limit) = args.limit {
        hashes.truncate(limit);
    }
    let bd = BakeDevice::open()?;
    let pcache_path = bd.pcache_path.clone();
    let before_mb = bd.before_bytes as f64 / 1048576.0;
    let total = hashes.len();
    let (next, compiled, untranslated, failed) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    eprintln!("vk-store bake-compute: {} ({total} compute shaders, {} jobs, cache {:.1} MB)", bd.dev.name, args.jobs, before_mb);

    std::thread::scope(|s| {
        for _ in 0..args.jobs {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                let Some(hash) = hashes.get(i) else { break };
                let Some(tr) = tools.ready("compute", hash) else {
                    untranslated.fetch_add(1, Relaxed);
                    continue;
                };
                match layout::pipeline_layout_for(&bd.dev, bd.base_layout.sets, &[(*tr).clone()]) {
                    Ok((pipe_layout, set2, samplers)) => {
                        let job = Job {
                            id: 0,
                            n: 0,
                            stages: vec![(vk::ShaderStageFlags::COMPUTE, Code::Db(tools.clone(), "compute".into(), hash.clone()), tr.waves)],
                            layout: pipe_layout,
                            gfx: None,
                        };
                        match pipejob::make(&bd.dev.dev, bd.pcache, &job) {
                            Ok(p) => {
                                unsafe { bd.dev.dev.destroy_pipeline(p, None) };
                                compiled.fetch_add(1, Relaxed);
                            }
                            Err(e) => {
                                failed.fetch_add(1, Relaxed);
                                first_err.lock().unwrap().get_or_insert_with(|| format!("{hash}: {e}"));
                            }
                        }
                        destroy_part(&bd.dev.dev, pipe_layout, set2, samplers);
                    }
                    Err(e) => {
                        failed.fetch_add(1, Relaxed);
                        first_err.lock().unwrap().get_or_insert_with(|| format!("{hash}: {e}"));
                    }
                }
                if (i + 1) % 250 == 0 {
                    eprintln!("vk-store bake-compute: {}/{total}", i + 1);
                }
            });
        }
    });

    let after_bytes = bd.save_and_close()?;
    if let Some(err) = first_err.into_inner().unwrap() {
        eprintln!("vk-store bake-compute: first failure: {err}");
    }
    println!(
        "vk-store bake-compute: {total} compute shaders -> {} compiled, {} untranslated, {} failed; cache {}: {:.1} -> {:.1} MB in {:.1} s",
        compiled.load(Relaxed),
        untranslated.load(Relaxed),
        failed.load(Relaxed),
        pcache_path.display(),
        before_mb,
        after_bytes as f64 / 1048576.0,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn vk_stage_of(stage: &str) -> Result<vk::ShaderStageFlags, String> {
    match stage {
        "compute" => Ok(vk::ShaderStageFlags::COMPUTE),
        "vertex" => Ok(vk::ShaderStageFlags::VERTEX),
        "pixel" => Ok(vk::ShaderStageFlags::FRAGMENT),
        "mesh" => Ok(vk::ShaderStageFlags::MESH_EXT),
        "amplification" | "task" => Ok(vk::ShaderStageFlags::TASK_EXT),
        other => Err(format!("stage {other} not supported")),
    }
}

fn bake_pipelines(store: &Path, raw_args: &[String]) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let args = parse_bake_args(raw_args, true)?;
    if let Some(ref other) = args.merge {
        merge_source(store, other)?;
    }
    let (db, probe) = resolve_tr_db(store, args.db.as_deref())?;
    let source = shaderstore::source_path(store);
    let (legacy_source, legacy_db) = legacy_fallbacks(&source, &db, args.db.is_none());
    let tools = Tools::offline(Containers::Store(Some(source.clone())), db, probe)
        .with_legacy(legacy_source.clone(), legacy_db);
    tools.preload()?;
    let mut entries = shaderstore::entries(&source)?;
    entries.drain(..args.from.min(entries.len()));
    if let Some(limit) = args.limit {
        entries.truncate(limit);
    }
    let state_map = merged_states(&source, legacy_source.as_deref())?;
    let bd = BakeDevice::open()?;
    let pcache_path = bd.pcache_path.clone();
    let before_mb = bd.before_bytes as f64 / 1048576.0;
    let total = entries.len();
    let (next, gfx_ok, cs_ok, untranslated, failed) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    // Each pipeline form once (`pipejob::form_key`): the recorded pipelines that differ only in
    // state set per draw are one pipeline (docs/xuma/pipeline-compile.md).
    let forms: Mutex<std::collections::HashSet<[u8; 16]>> = Mutex::new(Default::default());
    let same_form = AtomicUsize::new(0);
    eprintln!("vk-store bake-pipelines: {} ({total} recorded pipelines, {} jobs, cache {:.1} MB)", bd.dev.name, args.jobs, before_mb);
    vkback::shader::progress_step(3, total);

    std::thread::scope(|s| {
        for _ in 0..args.jobs {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                vkback::shader::PROGRESS[1].store(i.min(entries.len()), Relaxed);
                let Some(entry) = entries.get(i) else { break };
                let mut trs = Vec::with_capacity(entry.shaders.len());
                let mut stages = Vec::with_capacity(entry.shaders.len() + 1);
                let mut missing = false;
                let mut bad_stage = None;
                for (st_name, hash) in &entry.shaders {
                    let Some(tr) = tools.ready(st_name, hash).or_else(|| tools.obtain(st_name, hash).ok()) else {
                        missing = true;
                        break;
                    };
                    match vk_stage_of(st_name) {
                        Ok(flag) => {
                            stages.push((flag, Code::Db(tools.clone(), st_name.clone(), hash.clone()), tr.waves));
                            trs.push((*tr).clone());
                        }
                        Err(e) => {
                            bad_stage = Some(e);
                            break;
                        }
                    }
                }
                if missing {
                    untranslated.fetch_add(1, Relaxed);
                    continue;
                }
                if let Some(e) = bad_stage {
                    failed.fetch_add(1, Relaxed);
                    first_err.lock().unwrap().get_or_insert(e);
                    continue;
                }
                let gfx = match &entry.state {
                    None => None,
                    Some(st_hash) => {
                        let Some(g) = state_map.get(st_hash).and_then(|b| frame::gfx::GraphicsState::parse(b)) else {
                            failed.fetch_add(1, Relaxed);
                            first_err.lock().unwrap().get_or_insert_with(|| format!("missing or bad state {st_hash}"));
                            continue;
                        };
                        if g.topology == RECT_PIPELINE {
                            if let Some((_, vs_hash)) = entry.shaders.iter().find(|(st, _)| st == "vertex") {
                                let ps_hash = entry.shaders.iter().find(|(st, _)| st == "pixel").map(|(_, h)| h.as_str());
                                let rect = tools.rect_ready(vs_hash, ps_hash).or_else(|| {
                                    tools.rect_gs(("vertex", vs_hash), ps_hash.map(|p| ("pixel", p))).ok()
                                });
                                if let Some(gs) = rect {
                                    stages.push((vk::ShaderStageFlags::GEOMETRY, Code::Shared(gs), None));
                                }
                            }
                        }
                        let vs_sig = entry
                            .shaders
                            .iter()
                            .position(|(st, _)| st == "vertex")
                            .and_then(|idx| trs.get(idx)?.inputs.as_deref());
                        let (vbinds, vattrs, _, _) = pipestate::vertex_input_from(&g, vs_sig);
                        let (g, _) = pipestate::host_state(&g, bd.dev.depth_bounds, bd.dev.conservative);
                        Some(Gfx { g, vbinds, vattrs })
                    }
                };
                let is_gfx = gfx.is_some();
                let mut job = Job { id: 0, n: 0, stages, layout: vk::PipelineLayout::null(), gfx };
                if !forms.lock().unwrap().insert(pipejob::form_key(&job)) {
                    same_form.fetch_add(1, Relaxed);
                    continue;
                }
                match layout::pipeline_layout_for(&bd.dev, bd.base_layout.sets, &trs) {
                    Ok((pipe_layout, set2, samplers)) => {
                        let has_rect = job.stages.iter().any(|(f, _, _)| *f == vk::ShaderStageFlags::GEOMETRY);
                        job.layout = pipe_layout;
                        let t_make = std::time::Instant::now();
                        let made = pipejob::make(&bd.dev.dev, bd.pcache, &job).or_else(|e| {
                            if is_gfx && has_rect {
                                job.stages.retain(|(f, _, _)| *f != vk::ShaderStageFlags::GEOMETRY);
                                pipejob::make(&bd.dev.dev, bd.pcache, &job)
                            } else {
                                Err(e)
                            }
                        });
                        // A compile past 20 s, named (the direct mode's slow stretch).
                        if t_make.elapsed().as_secs() >= 20 {
                            let names: Vec<String> = entry.shaders.iter().map(|(st, h)| format!("{st}:{h}")).collect();
                            eprintln!("vk-store bake-pipelines: entry {} took {:.1} s: {}", args.from + i, t_make.elapsed().as_secs_f64(), names.join(" "));
                        }
                        match made {
                            Ok(p) => {
                                unsafe { bd.dev.dev.destroy_pipeline(p, None) };
                                if is_gfx { gfx_ok.fetch_add(1, Relaxed); } else { cs_ok.fetch_add(1, Relaxed); }
                            }
                            Err(e) => {
                                failed.fetch_add(1, Relaxed);
                                first_err.lock().unwrap().get_or_insert(e);
                            }
                        }
                        destroy_part(&bd.dev.dev, pipe_layout, set2, samplers);
                    }
                    Err(e) => {
                        failed.fetch_add(1, Relaxed);
                        first_err.lock().unwrap().get_or_insert(e);
                    }
                }
                if (i + 1) % 250 == 0 {
                    eprintln!("vk-store bake-pipelines: {}/{total}", i + 1);
                }
            });
        }
    });

    let after_bytes = bd.save_and_close()?;
    if let Some(err) = first_err.into_inner().unwrap() {
        eprintln!("vk-store bake-pipelines: first failure: {err}");
    }
    println!(
        "vk-store bake-pipelines: {total} recorded pipelines -> {} graphics + {} compute compiled, {} the same form as another, {} untranslated, {} failed; cache {}: {:.1} -> {:.1} MB in {:.1} s",
        gfx_ok.load(Relaxed),
        cs_ok.load(Relaxed),
        same_form.load(Relaxed),
        untranslated.load(Relaxed),
        failed.load(Relaxed),
        pcache_path.display(),
        before_mb,
        after_bytes as f64 / 1048576.0,
        t0.elapsed().as_secs_f64()
    );
    let c = &vkback::pipejob::CACHE_STATS;
    println!("vk-store bake-pipelines: pipeline cache hits {}, misses {} ({:.1} s compiling)", c[0].load(Relaxed), c[1].load(Relaxed), c[2].load(Relaxed) as f64 / 1e6);
    Ok(())
}

