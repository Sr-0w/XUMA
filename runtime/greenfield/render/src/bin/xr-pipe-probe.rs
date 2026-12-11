//! Every translation of the newest translator build through the render core's pipeline path:
//! the meta parsed, the push program compiled (the translator's contract), and the compute
//! pipelines made on umem's device with the heap's layout. Prints the counts and the first
//! failures; exit code 0 when nothing failed.
//!
//! `xr-pipe-probe [DB_DIR] [MAX_COMPUTE]` (default: ~/.local/share/boxon/shader-store/db, 400).

use std::sync::Arc;
use std::time::Instant;

use xuma_render::gpu::Gpu;
use xuma_render::heap::Heap;
use xuma_render::pipelines::Pipelines;
use xuma_render::push::{PushProgram, StageInterface};
use xuma_render::sampler::SamplerLimits;
use xuma_render::translation;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
    let dir = args.get(1).cloned().unwrap_or_else(|| format!("{home}/.local/share/boxon/shader-store/db"));
    let max_compute: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(400);
    let db = translation::newest_database(std::path::Path::new(&dir)).expect("no translation database");
    println!("database {}", db.display());
    let conn = rusqlite::Connection::open_with_flags(&db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).expect("open");
    let mut q = conn.prepare("SELECT s.hash, s.base, s.meta, c.code FROM shaders s JOIN spirv c ON c.hash = s.hash AND c.base = s.base").expect("query");
    let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, u32>(1)?, r.get::<_, Vec<u8>>(2)?, r.get::<_, Vec<u8>>(3)?))).expect("rows");

    let mem = Arc::new(umem::Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).expect("umem device"));
    let g = Gpu::new(mem);
    let heap = Heap::new(&g).expect("heap");
    let lim = SamplerLimits { max_aniso: g.limits.max_sampler_anisotropy, max_bias: g.limits.max_sampler_lod_bias, custom_border: true };
    let mut pipes = Pipelines::new(&g.dev, heap.sets, lim).expect("pipelines");

    let (mut total, mut parsed, mut pushed, mut unsupported_words, mut computes, mut made) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let mut failures: Vec<String> = Vec::new();
    let mut made_entries = Vec::new();
    let t0 = Instant::now();
    let mut build_ms = 0.0;
    for r in rows {
        let Ok((hash, base, meta, code)) = r else { continue };
        total += 1;
        let t = match translation::parse(&meta, &code, base) {
            Ok(t) => t,
            Err(e) => {
                failures.push(format!("{hash}/{base}: parse: {e}"));
                continue;
            }
        };
        parsed += 1;
        match PushProgram::compile(&[StageInterface { push_base: t.push_base, roots: &t.roots, user_words: &t.user_words, user_dwords: t.user_dwords }]) {
            Ok(p) => {
                pushed += 1;
                unsupported_words += usize::from(!p.unsupported.is_empty());
            }
            Err(e) => failures.push(format!("{hash}/{base}: push: {e}")),
        }
        if t.stage == ash::vk::ShaderStageFlags::COMPUTE && computes < max_compute {
            computes += 1;
            let tb = Instant::now();
            match pipes.compute(&g.dev, &t) {
                Ok(p) => {
                    made += 1;
                    made_entries.push(p.pipeline);
                }
                Err(e) => failures.push(format!("{hash}/{base}: compute pipeline: {e}")),
            }
            build_ms += tb.elapsed().as_secs_f64() * 1e3;
        }
    }
    println!("translations {total}: parsed {parsed}, push programs {pushed} ({unsupported_words} with host words 0x101/0x102)");
    println!("compute pipelines {made}/{computes} made, {:.1} ms each on average; all in {:.1} s", build_ms / computes.max(1) as f64, t0.elapsed().as_secs_f64());
    println!("{} failure(s)", failures.len());
    for f in failures.iter().take(12) {
        println!("  {f}");
    }
    // SAFETY: nothing uses the pipelines.
    unsafe { made_entries.iter().for_each(|&p| g.dev.destroy_pipeline(p, None)) };
    pipes.destroy(&g.dev);
    heap.destroy(&g);
    std::process::exit(i32::from(!failures.is_empty()));
}
