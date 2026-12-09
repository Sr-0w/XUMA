//! loop-census IN_DIR: the loops of every `<stage>-<hash>.bin` console container in IN_DIR as
//! the default lowering takes them (docs/xuma/xlaudit.md, `XUMA_LOWER` COUNTED_LOOPS): one line
//! per program with loops, `stage hash limited counted passes...`, where `limited` loops keep
//! the iteration limit and each counted loop gives the passes the code states; then the sums,
//! and how many counted loops run past the shortcut limit of their stage (128 pixel, 256 vertex
//! and mesh, 4,096 compute): the loops the limit cut short before. A separate binary, so that
//! translate-dir's bytes (part of the shader cache's key) stay as they are.
use std::{fs, path::PathBuf};

use boxon_vkshader::emit;
use rayon::prelude::*;

fn main() {
    let Some(dir) = std::env::args().nth(1) else {
        eprintln!("usage: loop-census IN_DIR");
        std::process::exit(2);
    };
    emit::set_vkback_host();
    emit::set_early_depth(true);
    let mut files: Vec<PathBuf> = fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    files.sort();
    // Per program: stage, hash, and its loops (None: not translated).
    let rows: Vec<(String, String, Option<emit::Loops>)> = files
        .par_iter()
        .filter_map(|p| {
            let name = p.file_stem()?.to_string_lossy().to_string();
            let (stage, hash) = name.split_once('-')?;
            let bytes = fs::read(p).ok()?;
            // (the translation and its loop report are this thread's)
            let loops = emit::translate(&bytes).is_ok().then(emit::last_loops);
            Some((stage.to_string(), hash.to_string(), loops))
        })
        .collect();
    let (mut programs, mut failed, mut limited, mut counted, mut past, mut past_programs) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    for (stage, hash, loops) in &rows {
        let Some(l) = loops else {
            failed += 1;
            continue;
        };
        programs += 1;
        if l.limited == 0 && l.counted.is_empty() {
            continue;
        }
        let cut = match stage.as_str() {
            "pixel" => 128,
            "compute" => 4096,
            _ => 256,
        };
        let over = l.counted.iter().filter(|&&n| n > cut).count() as u32;
        limited += l.limited;
        counted += l.counted.len() as u32;
        past += over;
        past_programs += u32::from(over > 0);
        let passes: Vec<String> = l.counted.iter().map(|n| n.to_string()).collect();
        println!("{stage} {hash} {} {} {}", l.limited, l.counted.len(), passes.join(" "));
    }
    println!("programs {programs} failed {failed} loops_limited {limited} loops_counted {counted} counted_past_stage_limit {past} in_programs {past_programs}");
}
