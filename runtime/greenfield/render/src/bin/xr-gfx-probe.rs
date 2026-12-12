//! The title's recorded graphics pipelines through the render core: each recorded pipeline's
//! state blob (source database) parsed, its stages' translations read (translation database),
//! the pipeline made on umem's device. Prints counts and the first failures by kind.
//!
//! `xr-gfx-probe [STORE_DIR] [MAX] TRANSLATIONS` (default: ~/.local/share/xuma/shader-store, 200).
//!
//! `XR_GFX_SELECT=changed`: only the pipelines whose state uses what `gfx.rs` changed last
//! (dual-source blending, conservative rasterization, depth clip off, depth or stencil writes,
//! which the read-only depth-stencil views make dynamic), plus every `XR_GFX_SAMPLE`-th of the
//! rest (default 200). Pipelines whose only such use is depth or stencil writes (two dynamic
//! states, the same for all) are taken one in `XR_GFX_WRITES_SAMPLE` (default 20). Progress and the summary so far (made and failed by feature) every 500
//! pipelines tried, and at the end; `XR_GFX_SUMMARY=<file>` keeps the latest summary there too,
//! so an interrupted run leaves it.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use ash::vk;
use xuma_render::gpu::Gpu;
use xuma_render::heap::Heap;
use xuma_render::pipelines::Pipelines;
use xuma_render::sampler::SamplerLimits;
use xuma_render::translation;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
    let store = args.get(1).filter(|s| !s.is_empty()).cloned().unwrap_or_else(|| format!("{home}/.local/share/xuma/shader-store"));
    let max: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(200);
    let src = rusqlite::Connection::open_with_flags(format!("{store}/source.sqlite"), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).expect("source db");
    // (Named, never guessed: several translators' databases live side by side.)
    let trp = std::path::PathBuf::from(args.get(3).expect("usage: xr-gfx-probe <store or \"\"> <max> <translations tr-*.sqlite>"));
    let tr = rusqlite::Connection::open_with_flags(&trp, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).expect("translation db");
    println!("source {store}/source.sqlite, translations {}", trp.display());

    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem);
    xuma_render::gfx::raster_native(&g);
    let heap = Heap::new(&g).expect("heap");
    let lim = SamplerLimits { max_aniso: g.limits.max_sampler_anisotropy, max_bias: g.limits.max_sampler_lod_bias, custom_border: true };
    let mut pipes = Pipelines::new(&g.dev, heap.sets, lim).expect("pipelines");

    let mut q = src.prepare("SELECT line FROM pipelines").expect("pipelines");
    let lines: Vec<String> = q.query_map([], |r| r.get(0)).expect("rows").filter_map(Result::ok).collect();
    let mut state_q = src.prepare("SELECT blob FROM states WHERE hash = ?1").expect("states");
    let mut tr_q = tr.prepare("SELECT s.meta, c.code FROM shaders s JOIN spirv c ON c.hash = s.hash AND c.base = s.base WHERE s.hash = ?1 AND s.base = ?2").expect("tr");
    let (mut graphics, mut made, mut no_state, mut no_tr, mut rects) = (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut fails: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let t0 = Instant::now();
    let changed_only = std::env::var("XR_GFX_SELECT").is_ok_and(|v| v == "changed");
    let sample: usize = std::env::var("XR_GFX_SAMPLE").ok().and_then(|v| v.parse().ok()).unwrap_or(200).max(1);
    let summary_file = std::env::var_os("XR_GFX_SUMMARY").map(std::path::PathBuf::from);
    // Feature -> (made, failed).
    let mut by_feature: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut rest_seen = 0usize;
    let writes_sample: usize = std::env::var("XR_GFX_WRITES_SAMPLE").ok().and_then(|v| v.parse().ok()).unwrap_or(20).max(1);
    let mut writes_seen = 0usize;
    let summary = |graphics: usize, made: usize, by_feature: &BTreeMap<&'static str, (usize, usize)>, fails: &BTreeMap<String, (usize, String)>, end: bool| {
        let mut out = format!("{} tried {graphics}, made {made}, failed {} in {:.1} s{}", if end { "summary:" } else { "progress:" }, fails.values().map(|f| f.0).sum::<usize>(), t0.elapsed().as_secs_f64(), "
");
        for (k, (m, f)) in by_feature {
            out += &format!("  feature {k}: made {m}, failed {f}
");
        }
        for (k, (n, ex)) in fails {
            out += &format!("  FAIL {n} x {k}: {ex}
");
        }
        print!("{out}");
        use std::io::Write;
        let _ = std::io::stdout().flush();
        if let Some(p) = &summary_file {
            let _ = std::fs::write(p, &out);
        }
    };
    for line in &lines {
        if graphics >= max {
            break;
        }
        let v: serde_json::Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let Some(state_hash) = v["state"].as_str() else { continue };
        let shaders: Vec<(String, String)> = v["shaders"].as_array().into_iter().flatten().filter_map(|s| Some((s[0].as_str()?.to_owned(), s[1].as_str()?.to_owned()))).collect();
        graphics += 1;
        let blob: Option<Vec<u8>> = state_q.query_row([state_hash], |r| r.get(0)).ok();
        let Some(state) = blob.as_deref().and_then(frame::gfx::GraphicsState::parse) else {
            no_state += 1;
            continue;
        };
        let mut features: Vec<&'static str> = Vec::new();
        if xuma_render::dualsrc::is_dual_source(&state.blend[0]) {
            features.push("dual-source blend");
        }
        if state.conservative != 0 {
            features.push("conservative raster");
        }
        if !state.depth_clip {
            features.push("depth clip off");
        }
        if (state.depth_enable && state.depth_write_mask != 0) || (state.stencil_enable && state.stencil_write_mask != 0) {
            features.push("depth or stencil writes (dynamic)");
        }
        if changed_only && features == ["depth or stencil writes (dynamic)"] {
            writes_seen += 1;
            if writes_seen % writes_sample != 0 {
                graphics -= 1;
                continue;
            }
        }
        if features.is_empty() {
            rest_seen += 1;
            if changed_only && rest_seen % sample != 0 {
                graphics -= 1;
                continue;
            }
            features.push("other (sample)");
        }
        if graphics % 500 == 0 {
            summary(graphics, made, &by_feature, &fails, false);
        }
        if state.topology == 17 || state.topology == 0 {
            rects += 1;
        }
        let mut stages = Vec::new();
        let mut missing = false;
        for (stage, hash) in &shaders {
            let base = if stage == "pixel" || stage == "PS" { 32 } else { 0 };
            let row: Option<(Vec<u8>, Vec<u8>)> = tr_q.query_row(rusqlite::params![hash, base], |r| Ok((r.get(0)?, r.get(1)?))).ok();
            match row.and_then(|(m, c)| translation::parse(&m, &c, base).ok()) {
                Some(t) => stages.push(t),
                None => missing = true,
            }
        }
        if missing {
            no_tr += 1;
            continue;
        }
        let refs: Vec<_> = stages.iter().collect();
        match pipes.graphics(&g.dev, &refs, &state) {
            Ok(p) => {
                made += 1;
                // Checked by being made: destroyed at once, so a full run holds one pipeline at a
                // time (keeping them all, with the validation layer's state per pipeline, grew to
                // 19 GB after 7,000 and slowed creation to one every 2 s).
                // SAFETY: nothing uses the pipeline.
                unsafe { g.dev.destroy_pipeline(p.pipeline, None) };
                features.iter().for_each(|f| by_feature.entry(f).or_default().0 += 1);
            }
            Err(e) => {
                features.iter().for_each(|f| by_feature.entry(f).or_default().1 += 1);
                let kind = e.split(':').next().unwrap_or("").to_owned();
                let ent = fails.entry(kind).or_insert((0, String::new()));
                ent.0 += 1;
                if ent.1.is_empty() {
                    ent.1 = format!("{e} (stages {:?}, topology type {}, rt {} {:?} depth {})", shaders.iter().map(|s| &s.0).collect::<Vec<_>>(), state.topology, state.rt_count, &state.rt_formats[..state.rt_count as usize], state.depth_format);
                }
            }
        }
    }
    println!("recorded pipelines {}: graphics tried {graphics}, made {made}; no state {no_state}, translation missing {no_tr}; in {:.1} s", lines.len(), t0.elapsed().as_secs_f64());
    println!("  of them rectangle or unknown topology types: {rects}");
    summary(graphics, made, &by_feature, &fails, true);
    pipes.destroy(&g.dev);
    heap.destroy(&g);
    let _ = vk::Pipeline::null();
    std::process::exit(i32::from(!fails.is_empty()));
}
