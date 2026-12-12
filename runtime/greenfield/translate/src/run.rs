//! The translator's subcommands (`<executable> translate-dir ...`, `<executable> rect-gs ...`).
//!
//! translate-dir IN_DIR OUT_DIR: every `<stage>-<hash>.bin` console container in IN_DIR is translated with
//! xuma-vkshader; OUT/<STAGE>/<hash>.dxil + .meta.json (same schema as tools/extract_corpus.py) on success,
//! OUT/failures.tsv (hash, stage, error) otherwise. Settings as the host sets them on an RX 9070 XT.
//!
//! translate-dir --fingerprint: xuma-vkshader's `emit::translation_fingerprint()` in hex, with this
//! tool's settings and the environment's switches applied: everything a translation made by this
//! process environment depends on besides the container. vkback keys its shader cache on it
//! (`shader::cache_folder`), so every switch the translator reads is in the key (audit A24).
//!
//! rect-gs VS.dxil PS.dxil|- OUT.dxil: the geometry stage a pipeline made for rectangle lists
//! gets (topology 17): xuma-vkshader's `rect_list_gs` over the translated vertex shader and, if the
//! pipeline has one, the translated pixel shader.

use rayon::prelude::*;
use std::{fmt::Write as _, fs, path::PathBuf};
use xuma_vkshader::emit::{self, stage_name, vkback_meta as meta};

/// A compute container's group size (xuma-gpu-vk `pipeline::translate`).
fn cs_threads(container: &[u8]) -> Option<[u32; 3]> {
    let c = xuma_vkshader::Container::parse(container).ok()?;
    let part = c.part(xuma_vkshader::FourCC::DXIL).or(c.part(xuma_vkshader::FourCC::ACCC))?;
    xuma_vkshader::native_programs(part.data).ok()?.iter().find_map(|p| match &p.io {
        xuma_vkshader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    })
}

/// `translate-dir <args>` (see the module's doc): the exit code.
pub fn translate_dir(args: Vec<String>) -> i32 {
    let mut a = args.into_iter();
    let Some(first) = a.next() else {
        eprintln!("usage: translate-dir IN_DIR OUT_DIR | --fingerprint | --spilled IN_DIR");
        return 2;
    };
    if first == "--spilled" {
        // translate-dir --spilled IN_DIR: hashes of the compute containers whose programs read a spilled
        // user-data table, i.e. the console's ray-tracing structure builder (xuma-gpu-vk's `of_builder`).
        let Some(inp) = a.next().map(PathBuf::from) else { return 2 };
        for e in fs::read_dir(&inp).unwrap().filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().to_string();
            let Some(hash) = name.strip_prefix("compute-").and_then(|n| n.strip_suffix(".bin")) else { continue };
            let Ok(bytes) = fs::read(e.path()) else { continue };
            let Ok(c) = xuma_vkshader::Container::parse(&bytes) else { continue };
            let spilled = c.part(xuma_vkshader::FourCC::DXIL).and_then(|part| xuma_vkshader::native_programs(part.data).ok()).is_some_and(|ps| ps.iter().any(xuma_vkshader::spill::is_spilled));
            if spilled {
                println!("{hash}");
            }
        }
        return 0;
    }
    // vkback's host settings (one definition, shared with the PE side's translation).
    emit::set_vkback_host();
    // Pixel programs whose DB_SHADER_CONTROL has DEPTH_BEFORE_SHADER get the early depth-stencil
    // test, as the console runs them (xuma-vkshader `early_depth`). Was
    // VKB_EARLY_DEPTH=1; on for good since validate1 (2026-11-28: hair seam artifact gone).
    emit::set_early_depth(true);
    if first == "--fingerprint" {
        // After every setting above: the fingerprint reads them.
        println!("{}", emit::translation_fingerprint().iter().map(|b| format!("{b:02x}")).collect::<String>());
        return 0;
    }
    let (inp, Some(out)) = (PathBuf::from(first), a.next().map(PathBuf::from)) else { return 2 };
    let mut files: Vec<_> = fs::read_dir(&inp).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    // The longest programs first: one of them takes minutes, alone at the end of the batch.
    files.sort_by_key(|p| std::cmp::Reverse(fs::metadata(p).map_or(0, |m| m.len())));
    // Per program with traversal loops: hash, found, lifted, why (pass E's offline statistics).
    let rq_rows = std::sync::Mutex::new(Vec::<String>::new());
    // Per program: each unproven substitution of its lifts (`XUMA_RT_LIFT` pragmatic), one row each.
    let rq_heuristics = std::sync::Mutex::new(Vec::<String>::new());
    let results: Vec<(String, String, Result<(), String>)> = files.par_iter().with_max_len(1).map(|p| {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let (stage, hash) = name.split_once('-').map(|(s, h)| (s.to_string(), h.to_string())).unwrap_or_default();
        let bytes = fs::read(p).unwrap();
        let r = std::panic::catch_unwind(|| emit::translate(&bytes));
        let r = match r {
            Ok(Ok(h)) => {
                let d = out.join(stage_name(h.stage));
                fs::create_dir_all(&d).unwrap();
                fs::write(d.join(format!("{hash}.dxil")), &h.dxil).unwrap();
                fs::write(d.join(format!("{hash}.meta.json")), meta(&h, cs_threads(&bytes))).unwrap();
                let q = &h.ray_queries;
                if q.found() > 0 {
                    let why = q.why.as_deref().unwrap_or("").replace(['\t', '\n'], " ");
                    rq_rows.lock().unwrap().push(format!("{hash}\t{}\t{}\t{}\t{}\t{}\t{}\t{why}", q.found[0], q.found[1], q.lifted[0], q.lifted[1], q.heuristic, q.merge_heuristic));
                    rq_heuristics.lock().unwrap().extend(q.heuristics.iter().map(|h| format!("{hash}\t{}", h.replace(['\t', '\n'], " "))));
                }
                Ok(())
            }
            Ok(Err(e)) => Err(format!("{e}")),
            Err(_) => Err("PANIC".to_string()),
        };
        (hash, stage, r)
    }).collect();
    let mut tsv = String::new();
    let (mut ok, mut bad) = (0, 0);
    for (h, s, r) in &results { match r { Ok(()) => ok += 1, Err(e) => { bad += 1; writeln!(tsv, "{h}\t{s}\t{}", e.replace('\n', " ")).unwrap(); } } }
    fs::write(out.join("failures.tsv"), tsv).unwrap();
    println!("translated {ok}, failed {bad}");
    let mut rows = rq_rows.into_inner().unwrap();
    if !rows.is_empty() {
        rows.sort();
        let (mut full, mut part, mut none, mut loops, mut heuristic, mut merges) = (0, 0, 0, 0, 0, 0);
        for r in &rows {
            let f: Vec<u32> = r.split('\t').skip(1).take(6).map(|x| x.parse().unwrap_or(0)).collect();
            let (found, lifted) = (f[0] + f[1], f[2] + f[3]);
            if lifted == found { full += 1 } else if lifted > 0 { part += 1 } else { none += 1 }
            loops += lifted;
            heuristic += f[4];
            merges += f[5];
        }
        let mut text = String::from("hash\tfound_bvh64\tfound_pair\tlifted_bvh64\tlifted_pair\theuristic\tmerge_heuristic\twhy\n");
        text += &rows.join("\n");
        text.push('\n');
        fs::write(out.join("ray_queries.tsv"), text).unwrap();
        println!("ray queries: programs with traversal loops {}, lifted fully {full}, partly {part}, fell back {none}; loops lifted {loops}, on a heuristic substitution {heuristic}, cross-query merges on a heuristic {merges}", rows.len());
        let mut h = rq_heuristics.into_inner().unwrap();
        h.sort();
        fs::write(out.join("ray_query_heuristics.tsv"), h.join("\n") + "\n").unwrap();
    }
    0
}

/// `rect-gs <args>`: the exit code.
pub fn rect_gs(args: Vec<String>) -> i32 {
    let [vs, ps, out] = args.as_slice() else {
        eprintln!("usage: rect-gs VS.dxil PS.dxil|- OUT.dxil");
        return 2;
    };
    let made = fs::read(vs)
        .map_err(|e| format!("{vs}: {e}"))
        .and_then(|v| if ps == "-" { Ok((v, None)) } else { fs::read(ps).map(|p| (v, Some(p))).map_err(|e| format!("{ps}: {e}")) })
        .and_then(|(v, p)| emit::rect_list_gs(&v, p.as_deref()).map_err(|e| format!("rect_list_gs: {e}")))
        .and_then(|gs| fs::write(out, gs).map_err(|e| format!("{out}: {e}")));
    match made {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}
