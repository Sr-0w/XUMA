//! Warms the driver's pipeline cache for the render core: every pipeline the title recorded
//! (source database) made exactly as the core makes it in a run (the same translations, layouts,
//! rectangle stages and create infos), on every core. A pipeline the driver has in its cache takes
//! under a millisecond in a run; a cold one about a second, and the draws that need it wait.
//!
//! `xr-warm [STORE_DIR] [TRANSLATE_DIR]` (default: ~/.local/share/boxon/shader-store, and
//! TRANSLATE_DIR for the rect-gs tool's key). Run with no game running.

use std::sync::Arc;
use std::time::Instant;

use xuma_render::compile::{Compiler, Job};
use xuma_render::gpu::Gpu;
use xuma_render::heap::Heap;
use xuma_render::pipelines::{Pipelines, STATIC_SAMPLERS, Translation};
use xuma_render::sampler::SamplerLimits;
use xuma_render::translation;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
    let store = args.get(1).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| format!("{home}/.local/share/boxon/shader-store"));
    let rect_tool = args.get(2).and_then(|d| std::fs::read(std::path::Path::new(d).with_file_name(format!("rect-gs{}", std::env::consts::EXE_SUFFIX))).ok()).map(|b| blake3::hash(&b).to_hex()[..16].to_owned());
    let src = rusqlite::Connection::open_with_flags(format!("{store}/source.sqlite"), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).expect("source db");
    let trp = translation::newest_database(std::path::Path::new(&format!("{store}/db"))).expect("translation db");
    let tr = rusqlite::Connection::open_with_flags(&trp, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).expect("translation db");
    println!("source {store}/source.sqlite, translations {}, rect-gs {}", trp.display(), rect_tool.as_deref().unwrap_or("unknown"));

    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem);
    let heap = Heap::new(&g).expect("heap");
    let lim = SamplerLimits { max_aniso: g.limits.max_sampler_anisotropy, max_bias: g.limits.max_sampler_lod_bias, custom_border: true };
    let mut pipes = Pipelines::new(&g.dev, heap.sets, lim).expect("pipelines");
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).saturating_sub(1).max(1);
    let mut compiler = Compiler::new(g.dev.clone(), pipes.cache(), threads).expect("compile threads");

    let lines: Vec<String> = src.prepare("SELECT line FROM pipelines").expect("pipelines").query_map([], |r| r.get(0)).expect("rows").filter_map(Result::ok).collect();
    let mut state_q = src.prepare("SELECT blob FROM states WHERE hash = ?1").expect("states");
    let mut tr_q = tr.prepare("SELECT s.meta, c.code FROM shaders s JOIN spirv c ON c.hash = s.hash AND c.base = s.base WHERE s.hash = ?1 AND s.base = ?2").expect("tr");
    let mut rect_q = tr.prepare("SELECT spirv FROM rectgs WHERE tool = ?1 AND vs = ?2 AND ps = ?3").expect("rectgs");
    let t0 = Instant::now();
    let (mut asked, mut skipped, mut made, mut failed) = (0usize, 0usize, 0usize, 0usize);
    let mut first_error: Option<String> = None;
    let mut made_pipes = Vec::new();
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
            skipped += 1;
            continue;
        }
        if graphics.as_ref().is_some_and(|g| g.topology == 19) {
            let of = |st: &str| shaders.iter().find(|(s, _)| s == st).map(|(_, h)| h.clone());
            let gs: Option<Vec<u8>> = match (rect_tool.as_ref(), of("vertex")) {
                (Some(tool), Some(vs)) => rect_q.query_row(rusqlite::params![tool, vs, of("pixel").unwrap_or_else(|| "none".into())], |r| r.get(0)).ok(),
                _ => None,
            };
            if let Some(b) = gs.filter(|b| b.len() % 4 == 0) {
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
        }
        let refs: Vec<&Translation> = stages.iter().collect();
        let Ok(layout) = pipes.layout_for(&g.dev, &refs) else {
            failed += 1;
            continue;
        };
        compiler.request(Job { id: n as u64, layout, stages, graphics });
        asked += 1;
        // Keep the queue short: the made pipelines are taken as they come.
        while compiler.in_flight > threads * 4 {
            compiler.ready(|_, r| match r {
                Ok(p) => {
                    made += 1;
                    made_pipes.push(p.pipeline);
                }
                Err(e) => {
                    failed += 1;
                    first_error.get_or_insert(e);
                }
            });
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        if n % 2000 == 0 {
            println!("{n}/{} recorded: {made} made, {failed} failed, {skipped} without translations, {:.0} s", lines.len(), t0.elapsed().as_secs_f64());
        }
    }
    while compiler.in_flight > 0 {
        compiler.ready(|_, r| match r {
            Ok(p) => {
                made += 1;
                made_pipes.push(p.pipeline);
            }
            Err(e) => {
                failed += 1;
                first_error.get_or_insert(e);
            }
        });
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    println!("done: {asked} asked, {made} made, {failed} failed, {skipped} without translations, in {:.0} s; first error: {}", t0.elapsed().as_secs_f64(), first_error.as_deref().unwrap_or("none"));
    // SAFETY: nothing uses the pipelines.
    unsafe { made_pipes.iter().for_each(|&p| g.dev.destroy_pipeline(p, None)) };
}
