//! Translations as the translator stores them: one SQLite database per translator build
//! (`shaders`: hash, push base, meta; `spirv`: hash, push base, code), the meta a JSON object.
//!
//! **The meta's contract** (translate-dir): `stage` ("VS", "PS", "CS", ...), `user_data` rows of
//! four numbers (index, slot, kind, dword), `user_dwords`, `root_cbvs` / `root_srvs` /
//! `root_uavs` (slots, pushed in that order), `samplers` (static samplers: filter, address[3],
//! bias, aniso, cmp, border, min_lod, max_lod), `threads` (a compute group), `waves` (`wave`:
//! declared min, max, preferred; `hwave`: the converter's heuristic min, max).

use ash::vk;

use crate::pipelines::{STATIC_SAMPLERS, Translation};
use crate::sampler::SamplerDesc;

/// A translation's stage from the meta's name.
pub fn stage_of(name: &str) -> Option<vk::ShaderStageFlags> {
    use vk::ShaderStageFlags as S;
    Some(match name {
        "VS" | "vertex" => S::VERTEX,
        "PS" | "pixel" => S::FRAGMENT,
        "CS" | "compute" => S::COMPUTE,
        "GS" | "geometry" => S::GEOMETRY,
        "MS" | "mesh" => S::MESH_EXT,
        "AS" | "amplification" | "task" => S::TASK_EXT,
        _ => return None,
    })
}

/// The wave sizes the converter read from the program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Waves {
    pub min: u32,
    pub max: u32,
    pub preferred: u32,
}

/// The subgroup size a compute stage runs at: the size the console ran it at (AGENTS.md rule 29).
/// A declared `[WaveSize]` gives it (its preferred size, else the top of its range on a device of
/// 32 to 64 lanes); without a declaration the console ran 64 lanes.
pub fn compute_wave(w: Option<Waves>) -> u32 {
    let Some(w) = w.filter(|w| w.min != 0) else { return 64 };
    let max = if w.max == 0 { w.min } else { w.max };
    if (32..=64).contains(&w.preferred) {
        w.preferred
    } else if max < 32 {
        // A range below the device's: no size required, the driver's 64.
        64
    } else if w.min > 32 || max < 64 {
        max.min(64)
    } else {
        64
    }
}

/// The traversal loops a translation keeps on the software walk: its meta's `ray_queries.found`
/// beyond `ray_queries.lifted`, both kinds.
fn software_loops(meta: &serde_json::Value) -> u64 {
    let q = &meta["ray_queries"];
    let sum = |k: &str| q[k].as_array().into_iter().flatten().filter_map(|v| v.as_u64()).sum::<u64>();
    sum("found").saturating_sub(sum("lifted"))
}

/// Parses a meta and its SPIR-V into a translation.
pub fn parse(meta: &[u8], spirv_bytes: &[u8], push_base: u32) -> Result<Translation, String> {
    let m: serde_json::Value = serde_json::from_slice(meta).map_err(|e| format!("meta: {e}"))?;
    let stage_name = m["stage"].as_str().ok_or("meta: no stage")?;
    // With hardware RT every traversal loop is lifted to a ray query: a loop left on the software
    // walk would read console structures nobody writes (the title's builder is not called). A
    // rule-32 error, never a silent fallback (as the title side's translator said it, xuma-gpu-vk
    // hwrt `note_translation`, which does not run in render mode).
    let software = software_loops(&m);
    if software > 0 && umem::hw_rt_requested() {
        umem::loud::fail("xuma-render: a translation keeps traversal loops on the software walk (no software fallback: its rays would read console structures nobody writes)", || format!("{stage_name} translation, {software} software loops, ray_queries {}", m["ray_queries"]));
    }
    let stage = stage_of(stage_name).ok_or_else(|| format!("meta: stage {stage_name} unknown"))?;
    let num = |v: &serde_json::Value, what: &str| v.as_u64().map(|x| x as u32).ok_or_else(|| format!("meta: {what} is not a number"));
    let mut user_words = Vec::new();
    let mut max_index = 0;
    for row in m["user_data"].as_array().ok_or("meta: no user_data list")? {
        let w = (num(&row[0], "user index")?, num(&row[1], "user slot")?, num(&row[2], "user kind")?, num(&row[3], "user dword")?);
        max_index = max_index.max(w.0 + 1);
        user_words.push(w);
    }
    let user_dwords = m["user_dwords"].as_u64().map_or(max_index.div_ceil(4) * 4, |v| v as u32);
    let mut roots = Vec::new();
    for (key, class) in [("root_cbvs", 'c'), ("root_srvs", 's'), ("root_uavs", 'u')] {
        for s in m[key].as_array().into_iter().flatten() {
            roots.push((class, num(s, key)?));
        }
    }
    let mut static_samplers: [Option<SamplerDesc>; STATIC_SAMPLERS] = [None; STATIC_SAMPLERS];
    for (i, q) in m["samplers"].as_array().into_iter().flatten().enumerate().take(STATIC_SAMPLERS) {
        let f = |v: &serde_json::Value, what: &str| v.as_f64().map(|x| x as f32).ok_or_else(|| format!("meta: sampler {what} missing"));
        static_samplers[i] = Some(SamplerDesc {
            filter: num(&q["filter"], "sampler filter")?,
            address: [num(&q["address"][0], "sampler address")?, num(&q["address"][1], "sampler address")?, num(&q["address"][2], "sampler address")?],
            bias: f(&q["bias"], "bias")?,
            aniso: num(&q["aniso"], "sampler aniso")?,
            cmp: num(&q["cmp"], "sampler cmp")?,
            border: num(&q["border"], "sampler border")?,
            border_rgba: None,
            min_lod: f(&q["min_lod"], "min_lod")?,
            max_lod: f(&q["max_lod"], "max_lod")?,
        });
    }
    let threads = match m["threads"].as_array() {
        Some(t) if t.len() == 3 => [num(&t[0], "threads")?, num(&t[1], "threads")?, num(&t[2], "threads")?],
        _ => [1, 1, 1],
    };
    let waves = m["waves"]["wave"].as_array().filter(|a| a.len() == 3).map(|a| Waves {
        min: a[0].as_u64().unwrap_or(0) as u32,
        max: a[1].as_u64().unwrap_or(0) as u32,
        preferred: a[2].as_u64().unwrap_or(0) as u32,
    });
    if spirv_bytes.len() % 4 != 0 || spirv_bytes.len() < 20 {
        return Err(format!("SPIR-V of {} bytes", spirv_bytes.len()));
    }
    let spirv: Vec<u32> = spirv_bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let wave = match stage {
        vk::ShaderStageFlags::COMPUTE => Some(compute_wave(waves)),
        vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TASK_EXT => Some(64),
        _ => None,
    };
    let inputs = m["vs_inputs"]
        .as_array()
        .map(|rows| rows.iter().filter_map(|r| Some((r[0].as_str()?.to_owned(), r[1].as_u64()? as u32, r[2].as_u64()? as u32, r[3].as_u64()? as u32))).collect())
        .unwrap_or_default();
    // Writer sets describe the program; they never decide whether it runs. One that does not
    // read is said aloud (rule 32) and taken as unknown (C9.5: may store anywhere, counted).
    let stores = crate::stores::StoreSet::parse(&m).unwrap_or_else(|e| {
        umem::loud::fail("xuma-render: a translation's writer sets do not read (taken as unknown)", || e);
        crate::stores::StoreSet::default()
    });
    Ok(Translation { spirv, stage, push_base, roots, user_words, user_dwords, static_samplers, threads, wave, inputs, stores })
}

#[cfg(test)]
mod tests {

    #[test]
    fn software_loops_are_the_found_ones_not_lifted() {
        let m = |v: serde_json::Value| software_loops(&v);
        assert_eq!(m(serde_json::json!({})), 0, "no ray queries");
        assert_eq!(m(serde_json::json!({"ray_queries": {"found": [2, 1], "lifted": [2, 1]}})), 0, "all lifted");
        assert_eq!(m(serde_json::json!({"ray_queries": {"found": [3, 1], "lifted": [2, 0]}})), 2);
    }
    use super::*;

    /// Offline check of a translation store (`XUMA_TR_DB=<db/tr-<key>.sqlite>`; nothing without
    /// it): every row the renderer would read parses. A meta field read in a shape the store does
    /// not write refuses every translation (0 pipelines in a run); this finds that on the CPU.
    #[test]
    fn every_row_of_a_translation_store_parses() {
        let Ok(path) = std::env::var("XUMA_TR_DB") else { return };
        let db = rusqlite::Connection::open_with_flags(&path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).expect("the store opens");
        let mut q = db.prepare("SELECT s.hash, s.base, s.meta, c.code FROM shaders s JOIN spirv c ON c.hash = s.hash AND c.base = s.base").expect("the renderer's query");
        let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, u32>(1)?, r.get::<_, Vec<u8>>(2)?, r.get::<_, Vec<u8>>(3)?))).expect("rows");
        let (mut ok, mut failed) = (0usize, Vec::new());
        for row in rows {
            let (hash, base, meta, code) = row.expect("a row");
            match super::parse(&meta, &code, base) {
                Ok(_) => ok += 1,
                Err(e) => failed.push(format!("{hash} base {base}: {e}")),
            }
        }
        eprintln!("{path}: {ok} rows parse, {} do not", failed.len());
        assert!(ok > 0 && failed.is_empty(), "{} rows do not parse, first: {:?}", failed.len(), &failed[..failed.len().min(5)]);
    }

    #[test]
    fn a_meta_as_the_translator_writes_it() {
        let meta = br#"{"stage":"CS","user_data":[[0,0,0,0],[1,2,2,0],[2,0,262,0]],"user_dwords":4,"root_cbvs":[],"root_srvs":[255,3],"root_uavs":[1],"samplers":[{"filter":21,"address":[1,1,3],"bias":0.0,"aniso":1,"cmp":8,"border":0,"min_lod":0.0,"max_lod":3.4e38}],"threads":[64,1,1],"waves":{"wave":[32,32,32],"hwave":[0,0]}}"#;
        let spirv = [0x07230203u32, 0x10000, 0, 1, 0].map(u32::to_le_bytes).concat();
        let t = parse(meta, &spirv, 0).unwrap();
        assert_eq!(t.stage, vk::ShaderStageFlags::COMPUTE);
        assert_eq!(t.roots, [('s', 255), ('s', 3), ('u', 1)]);
        assert_eq!(t.user_words[2], (2, 0, 262, 0));
        assert_eq!(t.threads, [64, 1, 1]);
        assert_eq!(t.wave, Some(32));
        assert_eq!(t.static_samplers[0].unwrap().filter, 21);
        assert!(t.static_samplers[1].is_none());
    }

    /// A translation of the v15 store (tr-7db8cc5948110798, every one of its 25,750 metas carries
    /// "stores" as a number: the kinds mask before the writer sets). Its meta as stored, verbatim:
    /// it is a valid translation whose stores are unknown (C9.5: counted per op, never refused).
    /// Before 660d5bc it failed to parse and every pipeline was refused (xr81, xr82: 0 made).
    #[test]
    fn a_v15_meta_without_writer_sets_is_a_translation() {
        let meta = br#"{"root_cbvs":[],"root_indexed_views":[],"root_srvs":[255],"root_uavs":[],"samplers":[{"address":[3,3,3],"aniso":1,"bias":0,"border":0,"cmp":1,"filter":21,"max_lod":12,"min_lod":0},{"address":[1,1,1],"aniso":1,"bias":0,"border":0,"cmp":1,"filter":20,"max_lod":12,"min_lod":0},{"address":[3,3,3],"aniso":1,"bias":0,"border":0,"cmp":1,"filter":0,"max_lod":12,"min_lod":0}],"stage":"CS","static_samplers":3,"stores":2,"threads":[4,4,4],"user_data":[[4,0,2,0],[5,1,2,0],[7,0,269,0],[8,0,270,0],[9,0,262,0]],"user_dwords":12,"waves":{"hwave":[0,0],"wave":[0,0,0]}}"#;
        let spirv = [0x07230203u32, 0x10000, 0, 1, 0].map(u32::to_le_bytes).concat();
        let t = parse(meta, &spirv, 0).expect("a v15 translation parses");
        assert_eq!(t.stage, vk::ShaderStageFlags::COMPUTE);
        assert_eq!(t.threads, [4, 4, 4]);
        assert!(!t.stores.known && t.stores.any(), "its stores are unknown: may store anywhere, counted");
        // Writer sets that do not read never refuse the program either.
        let bad = br#"{"stage":"CS","user_data":[],"user_dwords":0,"root_cbvs":[],"root_srvs":[],"root_uavs":[],"samplers":[],"threads":[1,1,1],"stores":{"roots":5,"tables":[],"address":false}}"#;
        let t = parse(bad, &spirv, 0).expect("malformed writer sets: still a translation");
        assert!(!t.stores.known);
    }

    #[test]
    fn waves_follow_the_console() {
        assert_eq!(compute_wave(None), 64);
        assert_eq!(compute_wave(Some(Waves { min: 0, max: 0, preferred: 0 })), 64);
        assert_eq!(compute_wave(Some(Waves { min: 32, max: 32, preferred: 32 })), 32);
        assert_eq!(compute_wave(Some(Waves { min: 32, max: 64, preferred: 0 })), 64);
    }
}
