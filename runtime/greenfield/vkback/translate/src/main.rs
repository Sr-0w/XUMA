//! translate-dir IN_DIR OUT_DIR: every `<stage>-<hash>.bin` console container in IN_DIR is translated with
//! boxon-vkshader; OUT/<STAGE>/<hash>.dxil + .meta.json (same schema as tools/extract_corpus.py) on success,
//! OUT/failures.tsv (hash, stage, error) otherwise. Settings as the host sets them on an RX 9070 XT.
//!
//! translate-dir --fingerprint: boxon-vkshader's `emit::translation_fingerprint()` in hex, with this
//! tool's settings and the environment's switches applied: everything a translation made by this
//! process environment depends on besides the container. vkback keys its shader cache on it
//! (`shader::cache_folder`), so every switch the translator reads is in the key (audit A24).
use std::{fmt::Write as _, fs, path::PathBuf};
use rayon::prelude::*;
use boxon_vkshader::{HwStage, RootType};
use boxon_vkshader::emit::{self, HostShader};

fn stage_name(s: HwStage) -> &'static str {
    match s { HwStage::Ls => "LS", HwStage::Hs => "HS", HwStage::Es => "ES", HwStage::Gs => "GS", HwStage::Vs => "VS", HwStage::Ps => "PS", HwStage::Ms => "MS", HwStage::Cs => "CS" }
}
fn root_code(r: RootType) -> u32 {
    match r { RootType::Constants => 0, RootType::Descriptor => 1, RootType::Table => 2, RootType::ImmediateSampler => 3, RootType::ResourceHeap => 4, RootType::SamplerHeap => 5, RootType::Other(x) => 6 + x }
}
fn list(v: &[u8]) -> String { format!("[{}]", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")) }
fn meta(s: &HostShader, threads: Option<[u32; 3]>) -> String {
    let mut o = String::new();
    write!(o, "{{\"stage\":\"{}\",\"user_data\":[", stage_name(s.stage)).unwrap();
    o += &s.user_data.iter().map(|u| format!("[{},{},{},{}]", u.index, u.slot, root_code(u.root), u.dword)).collect::<Vec<_>>().join(",");
    write!(o, "],\"user_dwords\":{},\"root_cbvs\":{},\"root_srvs\":{},\"root_uavs\":{},\"root_indexed_views\":[", s.user_data_dwords(), list(&s.root_cbvs), list(&s.root_srvs), list(&s.root_uavs)).unwrap();
    o += &s.root_indexed_views.iter().map(|v| format!("[{},{},{},{},{}]", v.table_slot, v.constant_slot, v.constant_dword, v.byte_offset, v.shift)).collect::<Vec<_>>().join(",");
    write!(o, "],\"static_samplers\":{},\"samplers\":[", s.static_samplers.len()).unwrap();
    o += &s.static_samplers.iter().map(|q| format!("{{\"filter\":{},\"address\":[{},{},{}],\"bias\":{},\"aniso\":{},\"cmp\":{},\"border\":{},\"min_lod\":{},\"max_lod\":{}}}", q.filter_for_host(true), q.address[0], q.address[1], q.address[2], q.mip_lod_bias, q.max_anisotropy, q.comparison, q.border, q.min_lod, q.max_lod)).collect::<Vec<_>>().join(",");
    o += "]";
    // A compute program's group size: a dispatch counted in threads (`DispatchX` flag 0x20) runs
    // the groups that hold them, as boxon-gpu-vk's `dispatch_groups` does. Taken from the native
    // programs as boxon-gpu-vk's `pipeline::translate` takes it.
    if let Some([x, y, z]) = threads {
        write!(o, ",\"threads\":[{x},{y},{z}]").unwrap();
    }
    // Lane branches the console runs for every lane that stayed per lane, and why (boxon-vkshader
    // `HostShader::kept_per_lane`): vkback counts the pipeline (rule 32).
    if let Some(why) = s.kept_per_lane {
        write!(o, ",\"kept_per_lane\":{}", json_str(why)).unwrap();
    }
    // Pass E (`BOXON_HW_RT=1`): the traversal loops found and lifted to `RayQuery`, and the root
    // acceleration-structure SRVs the host fills (boxon-vkshader `HostShader::ray_queries`):
    // `[tlas_root_slot, table_root_slot, table_dword]`; the TLAS slot is also in `root_srvs`, so
    // dxil-probe gives it a push-block root address (OpConvertUToAccelerationStructureKHR).
    let q = &s.ray_queries;
    if q.found() > 0 || !q.tlas_srvs.is_empty() {
        let tlas = q.tlas_srvs.iter().map(|(t, b, d)| format!("[{t},{b},{d}]")).collect::<Vec<_>>().join(",");
        write!(o, ",\"ray_queries\":{{\"tlas\":[{tlas}],\"found\":[{},{}],\"lifted\":[{},{}]", q.found[0], q.found[1], q.lifted[0], q.lifted[1]).unwrap();
        if let Some(why) = &q.why {
            write!(o, ",\"why\":{}", json_str(why)).unwrap();
        }
        o += "}";
    }
    o += "}";
    o
}
/// `text` as a JSON string (the refusal texts are plain ASCII; quotes and backslashes escaped).
fn json_str(text: &str) -> String {
    format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\""))
}
/// A compute container's group size (boxon-gpu-vk `pipeline::translate`).
fn cs_threads(container: &[u8]) -> Option<[u32; 3]> {
    let c = boxon_vkshader::Container::parse(container).ok()?;
    let part = c.part(boxon_vkshader::FourCC::DXIL).or(c.part(boxon_vkshader::FourCC::ACCC))?;
    boxon_vkshader::native_programs(part.data).ok()?.iter().find_map(|p| match &p.io {
        boxon_vkshader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    })
}

fn main() {
    let mut a = std::env::args().skip(1);
    let first = a.next().unwrap();
    if first == "--spilled" {
        // translate-dir --spilled IN_DIR: hashes of the compute containers whose programs read a spilled
        // user-data table, i.e. the console's ray-tracing structure builder (boxon-gpu-vk's `of_builder`).
        let inp = PathBuf::from(a.next().unwrap());
        for e in fs::read_dir(&inp).unwrap().filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().to_string();
            let Some(hash) = name.strip_prefix("compute-").and_then(|n| n.strip_suffix(".bin")) else { continue };
            let Ok(bytes) = fs::read(e.path()) else { continue };
            let Ok(c) = boxon_vkshader::Container::parse(&bytes) else { continue };
            let spilled = c.part(boxon_vkshader::FourCC::DXIL).and_then(|part| boxon_vkshader::native_programs(part.data).ok()).is_some_and(|ps| ps.iter().any(boxon_vkshader::spill::is_spilled));
            if spilled {
                println!("{hash}");
            }
        }
        return;
    }
    // vkback's host settings (one definition, shared with the PE side's translation).
    emit::set_vkback_host();
    // Pixel programs whose DB_SHADER_CONTROL has DEPTH_BEFORE_SHADER get the early depth-stencil
    // test, as the console runs them (boxon-vkshader `early_depth`). Was
    // VKB_EARLY_DEPTH=1; on for good since validate1 (2026-11-28: hair seam artifact gone).
    emit::set_early_depth(true);
    if first == "--fingerprint" {
        // After every setting above: the fingerprint reads them.
        println!("{}", emit::translation_fingerprint().iter().map(|b| format!("{b:02x}")).collect::<String>());
        return;
    }
    let (inp, out) = (PathBuf::from(first), PathBuf::from(a.next().unwrap()));
    let files: Vec<_> = fs::read_dir(&inp).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    // Per program with traversal loops: hash, found, lifted, why (pass E's offline statistics).
    let rq_rows = std::sync::Mutex::new(Vec::<String>::new());
    let results: Vec<(String, String, Result<(), String>)> = files.par_iter().map(|p| {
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
                    rq_rows.lock().unwrap().push(format!("{hash}\t{}\t{}\t{}\t{}\t{why}", q.found[0], q.found[1], q.lifted[0], q.lifted[1]));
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
        let (mut full, mut part, mut none) = (0, 0, 0);
        for r in &rows {
            let f: Vec<u32> = r.split('\t').skip(1).take(4).map(|x| x.parse().unwrap_or(0)).collect();
            let (found, lifted) = (f[0] + f[1], f[2] + f[3]);
            if lifted == found { full += 1 } else if lifted > 0 { part += 1 } else { none += 1 }
        }
        let mut text = String::from("hash\tfound_bvh64\tfound_pair\tlifted_bvh64\tlifted_pair\twhy\n");
        text += &rows.join("\n");
        text.push('\n');
        fs::write(out.join("ray_queries.tsv"), text).unwrap();
        println!("ray queries: programs with traversal loops {}, lifted fully {full}, partly {part}, fell back {none}", rows.len());
    }
}
