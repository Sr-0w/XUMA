//! The shader store's tool, its renderer-independent commands (xuma-shaderstore shaderstore.rs,
//! shaderdb.rs): run as `xuma vk-store <args>`, and as the `vk-store` binary with the legacy
//! renderer's pipeline-cache bakers added (`vkback/src/bin/vk-store.rs`, [`run_with`]).
//!
//! `vk-store warm`: translates every shader the store names (recorded pipelines and the `wanted`
//! list) into the translator key's database, with the translate-dir and dxil-probe the run uses
//! (`VKB_TRANSLATE_DIR`, `VKB_DXIL_PROBE`) and the switches it runs with (every one the translator
//! reads, through `translate-dir --fingerprint`): the database's name comes from
//! `shader::cache_folder`, the function the live renderer names it with, and the translations from
//! `Tools::prepare`. Nothing is linked or copied into a run folder: the run reads the same
//! database. Safe beside a running game (shaderdb.rs). Pipelines themselves are made in the run
//! (shaderstore.rs says why). A run folder given after `warm` is ignored (scripts from before
//! 2026-11-28 pass one).
//!
//! `vk-store seed <dir>...`: adds every console shader container found under each `<dir>` (any
//! `containers/` folder below it: old run folders' `vk/containers/`) to the store, and names the
//! shaders those runs translated (`*.meta.json` in any `shader-cache/<folder>/` beside them) in
//! the `wanted` list, so the warm step translates them too.
//!
//! `vk-store import [<cache folder>... | -]`: the store's files from before 2026-11-28
//! (`containers/`, `states/`, `pipelines.jsonl`, `shaders.txt`, `cache/<folder>/`) into the
//! databases. The translations of the named cache folders, of every `tr-*` folder when none is
//! named, of none for `-` (the `loop-*` folders are keyed by a rule no build uses any more). The
//! files stay; what is in the databases already is left alone, so it can be run again.
//!
//! `vk-store stat [--check]`: what the databases hold; with `--check`, SQLite's integrity check.
//!
//! `vk-store gc [--dry-run]`: removes the translations databases of other contracts.
//!
//! `vk-store canon [--dry-run]`: rewrites the recorded pipelines canonically (canon.rs).
//!
//! The store is `VKB_SHADER_STORE` or `~/.local/share/xuma/shader-store` (with legacy read-only fallback).
use crate::shader::{Containers, Tools};
use crate::shaderdb::{self, Db, Kind, Write};
use crate::store as shaderstore;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

/// A command a tool adds to the shared ones: its name, its usage, and what runs it.
pub type Extra = (&'static str, &'static str, fn(&Path, &[String]) -> Result<(), String>);

/// The shared commands, from `args`. Exits the process when done.
pub fn run(args: Vec<String>) {
    run_with(args, &[])
}

/// The commands, from `args` (also `xuma vk-store <args>`: the AMD Windows driver keys its
/// pipeline cache entries by the executable's name, so a bake meant for the run has to run as
/// xuma.exe; 2026-12-04, the same binary on the same cache: 1,500 of 1,500 hits as vk-store.exe,
pub fn run_with(args: Vec<String>, extra: &[Extra]) {
    let Some(store) = shaderstore::dir() else {
        eprintln!("vk-store: VKB_SHADER_STORE=0: no store");
        std::process::exit(2);
    };
    // `VKS_PROGRESS=1`: "progress <step> <done> <total>" lines on stdout while it works (the
    // run's shader loading screen reads them; `shader::PROGRESS`).
    if std::env::var_os("VKS_PROGRESS").is_some_and(|v| v == "1") {
        std::thread::spawn(|| loop {
            use std::io::Write as _;
            let p = &crate::shader::PROGRESS;
            let (st, done, total) = (p[0].load(Relaxed), p[1].load(Relaxed), p[2].load(Relaxed));
            if st != 0 {
                let mut o = std::io::stdout().lock();
                let _ = writeln!(o, "progress {st} {done} {total}");
                let _ = o.flush();
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
        });
    }
    let first = args.first().map(String::as_str);
    let r = match first {
        Some("seed") if args.len() > 1 => seed(&store, &args[1..]),
        Some("warm") if args.len() <= 2 => warm(&store),
        Some("import") => import(&store, &args[1..]),
        Some("stat") => stat(&store, args.get(1).is_some_and(|a| a == "--check")),
        Some("gc") => gc(&store, &args[1..]),
        Some("canon") => canon(&store, args.get(1).is_some_and(|a| a == "--dry-run")),
        Some(c) if extra.iter().any(|e| e.0 == c) => (extra.iter().find(|e| e.0 == c).unwrap().2)(&store, &args[1..]),
        _ => {
            let more: String = extra.iter().map(|e| format!(" | {}", e.1)).collect();
            eprintln!(
                "usage: vk-store warm | vk-store seed <dir>... | vk-store import [<cache folder>... | -] | vk-store stat [--check] | \
                 vk-store gc [--dry-run] | vk-store canon [--dry-run]{more}"
            );
            std::process::exit(2);
        }
    };
    if let Err(e) = r {
        eprintln!("vk-store: {e}");
        std::process::exit(1);
    }
}

/// A container's file name: `<stage>-<32 hex>.bin`.
fn container_name(name: &str) -> Option<(&str, &str)> {
    let (stage, hash) = name.strip_suffix(".bin")?.split_once('-')?;
    (is_hash(hash) && stage.bytes().all(|b| b.is_ascii_alphanumeric())).then_some((stage, hash))
}

fn is_hash(h: &str) -> bool {
    h.len() == 32 && h.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Collects writes and writes them some MB a transaction: a kill loses little, and another
/// process's writes get their turn.
struct Batch {
    db: Db,
    waiting: Vec<Write>,
    bytes: usize,
}

impl Batch {
    fn new(path: &Path, kind: Kind) -> Result<Batch, String> {
        Ok(Batch { db: Db::open(path, kind)?, waiting: vec![], bytes: 0 })
    }

    fn add(&mut self, w: Write, bytes: usize) -> Result<(), String> {
        self.waiting.push(w);
        self.bytes += bytes;
        if self.bytes >= 8 << 20 || self.waiting.len() >= 512 { self.flush() } else { Ok(()) }
    }

    fn flush(&mut self) -> Result<(), String> {
        self.db.write(&self.waiting)?;
        self.waiting.clear();
        self.bytes = 0;
        Ok(())
    }
}

fn seed(store: &Path, dirs: &[String]) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let mut out = Batch::new(&shaderstore::source_path(store), Kind::Source)?;
    let mut stage_of: HashMap<String, String> = out.db.containers()?.into_iter().map(|(st, h, _)| (h, st)).collect();
    let (mut added, mut seen_files) = (0u64, 0u64);
    let mut translated: BTreeSet<String> = BTreeSet::new();
    let mut seeded: Vec<(String, String)> = vec![];
    let mut stack: Vec<PathBuf> = dirs.iter().map(PathBuf::from).collect();
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let name = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let in_containers = name == "containers";
        let in_cache = d.parent().and_then(|p| p.file_name()).is_some_and(|n| n == "shader-cache");
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            let fname = e.file_name().to_string_lossy().into_owned();
            if ft.is_dir() {
                // Not into a store, translator scratch, or saves (<scratch>/saves/user is the user's).
                if !fname.starts_with('.') && fname != "shader-store" && fname != "saves" && fname != "dxil" && !fname.starts_with("rectgs-") {
                    stack.push(e.path());
                }
                continue;
            }
            if in_containers {
                if let Some((st, h)) = container_name(&fname) {
                    seen_files += 1;
                    // Every container seeded is wanted: `warm` translates it before any run
                    // (a game's whole shader set, `xuma shader-info --export`; lead 2026-12-04:
                    // precompile, not compile as the game goes).
                    seeded.push((st.to_owned(), h.to_owned()));
                    if !stage_of.contains_key(h) {
                        if let Ok(code) = std::fs::read(e.path()) {
                            let n = code.len();
                            out.add(Write::Container { stage: st.to_owned(), hash: h.to_owned(), code: Arc::new(code) }, n)?;
                            stage_of.insert(h.to_owned(), st.to_owned());
                            added += 1;
                        }
                    }
                }
            } else if in_cache {
                if let Some(h) = fname.strip_suffix(".meta.json").filter(|h| h.len() == 32) {
                    translated.insert(h.to_owned());
                }
            }
        }
    }
    let mut have: HashSet<(String, String)> = out.db.wanted()?.into_iter().collect();
    let (mut newly, mut no_container) = (0, 0);
    for (st, h) in seeded {
        if have.insert((st.clone(), h.clone())) {
            out.add(Write::Wanted { stage: st, hash: h }, 0)?;
            newly += 1;
        }
    }
    for h in &translated {
        match stage_of.get(h) {
            Some(st) if !have.contains(&(st.clone(), h.clone())) => {
                out.add(Write::Wanted { stage: st.clone(), hash: h.clone() }, 0)?;
                newly += 1;
            }
            Some(_) => {}
            None => no_container += 1,
        }
    }
    out.flush()?;
    println!(
        "vk-store seed: {seen_files} container files seen, {added} new in the store ({} in all); {} translated shaders found, {newly} new in the wanted list ({} in all, {no_container} without a container); {:.1} s",
        stage_of.len(),
        translated.len(),
        have.len() + newly,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Where the translations databases are: `VKB_LIVE_CACHE` as the live renderer reads it
/// (vkback-bridge), else the store's.
pub fn db_base(store: &Path) -> PathBuf {
    std::env::var_os("VKB_LIVE_CACHE").filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| shaderstore::db_base(store))
}

pub fn legacy_fallbacks(source: &Path, db: &Path, allow_legacy_db: bool) -> (Option<PathBuf>, Option<PathBuf>) {
    let legacy = shaderstore::legacy_dir();
    let legacy_source = legacy.as_deref().map(shaderstore::source_path).filter(|p| p.is_file() && *p != source);
    let legacy_db = if allow_legacy_db && std::env::var_os("VKB_LIVE_CACHE").is_none_or(|v| v.is_empty()) {
        legacy.as_deref().and_then(|l| db.file_name().map(|f| shaderstore::db_base(l).join(f))).filter(|p| p.is_file() && *p != db)
    } else {
        None
    };
    (legacy_source, legacy_db)
}

pub fn merged_containers(source: &Path, legacy_source: Option<&Path>) -> Result<Vec<(String, String, u32)>, String> {
    let mut out = Vec::new();
    if let Some(leg) = legacy_source.filter(|p| p.is_file()) {
        if let Ok(c) = shaderdb::with_readonly(leg, Kind::Source, |d| d.containers()) {
            out.extend(c);
        }
    }
    if source.is_file() || legacy_source.is_none() {
        out.extend(shaderdb::with(source, Kind::Source, |d| d.containers())?);
    }
    Ok(out)
}

pub fn merged_states(source: &Path, legacy_source: Option<&Path>) -> Result<HashMap<String, Vec<u8>>, String> {
    let mut out = HashMap::new();
    if let Some(leg) = legacy_source.filter(|p| p.is_file()) {
        if let Ok(st) = shaderdb::with_readonly(leg, Kind::Source, |d| d.states()) {
            out.extend(st);
        }
    }
    if source.is_file() || legacy_source.is_none() {
        out.extend(shaderdb::with(source, Kind::Source, |d| d.states())?);
    }
    Ok(out)
}

/// The console's topology type of a pipeline that draws rectangle lists.
pub const RECT_PIPELINE: u32 = 19;

fn warm(store: &Path) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    // No default: the live renderer's is a path compiled into vkback-bridge; the run scripts pass it.
    let probe = std::env::var_os("VKB_DXIL_PROBE").map(PathBuf::from).ok_or("warm: VKB_DXIL_PROBE not set")?;
    let contract = crate::shader::store_contract(&probe).map_err(|e| format!("warm: no shader contract: {e}"))?;
    let source = shaderstore::source_path(store);
    let db = shaderdb::tr_path(&db_base(store), &crate::shader::store_name(&contract));
    for d in shaderdb::claim(&db, &contract)? {
        println!("vk-store warm: {} set aside and made again: {d}", db.display());
    }
    let (legacy_source, legacy_db) = legacy_fallbacks(&source, &db, true);
    let legacy_db = legacy_db.filter(|p| shaderdb::check(p, &contract).is_ok());
    let tools = Tools::offline(Containers::Store(Some(source.clone())), db.clone(), probe)
        .with_legacy(legacy_source.clone(), legacy_db);
    let missing = tools.missing();
    if !missing.is_empty() {
        return Err(format!("warm: {}", missing.join("; ")));
    }
    let swept = tools.sweep_scratch();
    let wanted = shaderstore::wanted_shaders(&source)?;
    let recorded = shaderstore::entries(&source)?.len();
    let containers = merged_containers(&source, legacy_source.as_deref())?;
    tools.mem.containers_known(containers.iter().map(|(st, h, _)| format!("{st}-{h}")));
    let mut all_wanted: BTreeSet<(String, String)> = wanted.into_iter().collect();
    for (st, h, _) in &containers {
        all_wanted.insert((st.clone(), h.clone()));
    }
    let have: Vec<(String, String)> = all_wanted.iter().filter(|(st, h)| tools.container_written(st, h)).cloned().collect();
    let no_container = all_wanted.len() - have.len();
    let cached = have.iter().filter(|(st, h)| tools.usable(st, h)).count();
    let ok = tools.prepare(&have);
    let t_translate = t0.elapsed();
    let rect = warm_rect_stages(&tools, &source, legacy_source.as_deref())?;
    let failed = have.iter().filter(|(st, h)| !tools.usable(st, h)).count();
    println!(
        "vk-store warm: {} shaders wanted ({recorded} pipelines recorded), {no_container} without a container; {cached} already translated in {}, {ok} translated now ({:.1} s), {failed} not translatable; cache entries unusable and made again {}; database reads or writes failed {}; {swept} scratch folders of killed runs removed; {:.1} s in all",
        all_wanted.len(),
        db.display(),
        t_translate.as_secs_f64(),
        crate::shader::cache_remade_report(),
        crate::shader::DB_ERRORS.load(std::sync::atomic::Ordering::Relaxed),
        t0.elapsed().as_secs_f64()
    );
    println!("vk-store warm: {rect}");
    Ok(())
}

/// The geometry stages of the recorded rectangle pipelines, made where the database has none:
/// what was done, in words. Part of the translation step, since both renderers read them from the
/// database (xuma-render only reads: run xr66 drew every rectangle as its first triangle from a
/// new database, whose stages only the other renderer's pipeline bake made).
fn warm_rect_stages(tools: &Tools, source: &Path, legacy_source: Option<&Path>) -> Result<String, String> {
    let states = merged_states(source, legacy_source)?;
    let mut pairs: BTreeSet<(String, Option<String>)> = BTreeSet::new();
    for e in shaderstore::entries(source)? {
        let rect = e.state.as_ref().and_then(|h| states.get(h)).and_then(|b| frame::gfx::GraphicsState::parse(b)).is_some_and(|g| g.topology == RECT_PIPELINE);
        let of = |stage: &str| e.shaders.iter().find(|(st, _)| st == stage).map(|(_, h)| h.clone());
        if let (true, Some(vs)) = (rect, of("vertex")) {
            pairs.insert((vs, of("pixel")));
        }
    }
    let pairs: Vec<_> = pairs.into_iter().collect();
    tools.preload()?;
    let had = pairs.iter().filter(|(vs, ps)| tools.rect_ready(vs, ps.as_deref()).is_some()).count();
    let next = AtomicUsize::new(0);
    let failed: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some((vs, ps)) = pairs.get(next.fetch_add(1, Relaxed)) {
                    if let Err(e) = tools.rect_gs(("vertex", vs), ps.as_deref().map(|p| ("pixel", p))) {
                        failed.lock().unwrap().push(format!("{vs}-{}: {e}", ps.as_deref().unwrap_or("none")));
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    let first = failed.first().map(|f| format!(" (first: {f})")).unwrap_or_default();
    Ok(format!("{} rectangle stages wanted, {had} already made, {} made now, {} failed{first}", pairs.len(), pairs.len() - had - failed.len(), failed.len()))
}

fn import(store: &Path, folders: &[String]) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let source = shaderstore::source_path(store);
    let mut out = Batch::new(&source, Kind::Source)?;
    // Containers and states: a file each.
    let known: HashSet<(String, String)> = out.db.containers()?.into_iter().map(|(st, h, _)| (st, h)).collect();
    let (mut containers, mut states, mut unreadable) = (0u64, 0u64, 0u64);
    let mut vertex: HashSet<String> = known.iter().filter(|(st, _)| st == "vertex").map(|(_, h)| h.clone()).collect();
    for e in std::fs::read_dir(store.join("containers")).into_iter().flatten().flatten() {
        let fname = e.file_name().to_string_lossy().into_owned();
        let Some((st, h)) = container_name(&fname) else { continue };
        if st == "vertex" {
            vertex.insert(h.to_owned());
        }
        if known.contains(&(st.to_owned(), h.to_owned())) {
            continue;
        }
        match std::fs::read(e.path()) {
            // The name is the content's hash: a file that does not match it is not that container.
            Ok(code) if shaderstore::hex(&shaderstore::hash16(&code)) == h => {
                let n = code.len();
                out.add(Write::Container { stage: st.to_owned(), hash: h.to_owned(), code: Arc::new(code) }, n)?;
                containers += 1;
            }
            _ => unreadable += 1,
        }
    }
    let known_states: HashSet<String> = out.db.states()?.into_iter().map(|(h, _)| h).collect();
    for e in std::fs::read_dir(store.join("states")).into_iter().flatten().flatten() {
        let fname = e.file_name().to_string_lossy().into_owned();
        let Some(h) = fname.strip_suffix(".bin").filter(|h| is_hash(h) && !known_states.contains(*h)) else { continue };
        match std::fs::read(e.path()) {
            Ok(blob) if shaderstore::hex(&shaderstore::hash16(&blob)) == h => {
                let n = blob.len();
                out.add(Write::State { hash: h.to_owned(), blob }, n)?;
                states += 1;
            }
            _ => unreadable += 1,
        }
    }
    let (mut pipelines, mut wanted) = (0u64, 0u64);
    for line in std::fs::read_to_string(store.join("pipelines.jsonl")).unwrap_or_default().lines() {
        if let Some(e) = shaderstore::Entry::parse(line) {
            out.add(Write::Pipeline { key: e.key(), line: e.line() }, line.len())?;
            pipelines += 1;
        }
    }
    for line in std::fs::read_to_string(store.join("shaders.txt")).unwrap_or_default().lines() {
        if let Some((st, h)) = line.trim().split_once('-').filter(|(_, h)| is_hash(h)) {
            out.add(Write::Wanted { stage: st.to_owned(), hash: h.to_owned() }, 0)?;
            wanted += 1;
        }
    }
    out.flush()?;
    println!(
        "vk-store import: {} read: {containers} containers and {states} states new ({unreadable} files unreadable or not their name's content), {pipelines} pipeline lines and {wanted} wanted shaders offered; now {} containers, {} states, {} pipelines, {} wanted; {:.1} s",
        store.display(),
        out.db.count("containers")?,
        out.db.count("states")?,
        out.db.count("pipelines")?,
        out.db.count("wanted")?,
        t0.elapsed().as_secs_f64()
    );
    // Translations: the named cache folders, every tr-* one, or none.
    let cache = store.join("cache");
    let names: Vec<String> = match folders {
        [one] if one == "-" => vec![],
        [] => std::fs::read_dir(&cache).into_iter().flatten().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.starts_with("tr-")).collect(),
        named => named.to_vec(),
    };
    for folder in names {
        import_translations(&cache.join(&folder), &shaderdb::tr_path(&shaderstore::db_base(store), &folder), &source, &vertex)?;
    }
    Ok(())
}

/// One cache folder of files (`<hash>.meta.json`, `<hash>.spv` or `<hash>.b32.spv`,
/// `dxil/<hash>.dxil`, `rectgs-<tool>/<vs>-<ps>.spv`) into the database `db`. Each entry is checked
/// as the renderer checks it; a vertex shader's meta gets its container's input signature, as a
/// translation made now has it (`shader::checked_meta`).
fn import_translations(dir: &Path, db: &Path, source: &Path, vertex: &HashSet<String>) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let mut out = Batch::new(db, Kind::Translations)?;
    let src = Db::open(source, Kind::Source)?;
    let (mut shaders, mut bad, mut have, mut rect) = (0u64, 0u64, 0u64, 0u64);
    let mut first_bad = None;
    for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten() {
        let fname = e.file_name().to_string_lossy().into_owned();
        if let Some(tool) = fname.strip_prefix("rectgs-") {
            for f in std::fs::read_dir(e.path()).into_iter().flatten().flatten() {
                let name = f.file_name().to_string_lossy().into_owned();
                let Some((vs, ps)) = name.strip_suffix(".spv").and_then(|n| n.split_once('-')) else { continue };
                // Not the stages' temporary files (`<tag>.<pid>.tmp.spv`).
                if !is_hash(vs) || !(is_hash(ps) || ps == "none") {
                    continue;
                }
                match std::fs::read(f.path()).map_err(|e| e.to_string()).and_then(|b| crate::shader::spirv_words(&b).map(|_| b)) {
                    Ok(b) => {
                        let n = b.len();
                        out.add(Write::RectGs { tool: tool.to_owned(), vs: vs.to_owned(), ps: ps.to_owned(), spirv: Arc::new(b) }, n)?;
                        rect += 1;
                    }
                    Err(_) => bad += 1,
                }
            }
            continue;
        }
        let Some(hash) = fname.strip_suffix(".meta.json").filter(|h| is_hash(h)) else { continue };
        let Ok(meta) = std::fs::read(e.path()) else { continue };
        for (base, spv) in [(0u32, dir.join(format!("{hash}.spv"))), (32, dir.join(format!("{hash}.b32.spv")))] {
            let Ok(spirv) = std::fs::read(&spv) else { continue };
            if out.db.interface(hash, base)?.is_some() {
                have += 1;
                continue;
            }
            let container = if base == 0 && vertex.contains(hash) { src.container("vertex", hash)? } else { None };
            match crate::shader::checked_meta(&meta, &spirv, container.as_deref()) {
                Ok(meta) => {
                    let dxil = std::fs::read(dir.join("dxil").join(format!("{hash}.dxil"))).ok();
                    let n = meta.len() + spirv.len() + dxil.as_ref().map_or(0, Vec::len);
                    out.add(Write::Shader { hash: hash.to_owned(), base, meta, spirv: Arc::new(spirv), dxil }, n)?;
                    shaders += 1;
                }
                Err(why) => {
                    bad += 1;
                    first_bad.get_or_insert(format!("{hash}: {why}"));
                }
            }
        }
    }
    out.flush()?;
    println!(
        "vk-store import: {} -> {}: {shaders} translations and {rect} rectangle stages offered, {have} already there, {bad} unusable left out{}; now {} translations, {} DXIL, {} rectangle stages; {:.1} s",
        dir.display(),
        db.display(),
        first_bad.map(|b| format!(" (first: {b})")).unwrap_or_default(),
        out.db.count("shaders")?,
        out.db.count("dxil")?,
        out.db.count("rectgs")?,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn stat(store: &Path, check: bool) -> Result<(), String> {
    let size = |p: &Path| std::fs::metadata(p).map_or(0, |m| m.len()) as f64 / (1 << 20) as f64;
    let checked = |d: &Db| if check { d.integrity().map(|r| format!(", integrity check: {r}")) } else { Ok(String::new()) };
    let source = shaderstore::source_path(store);
    if source.exists() {
        let d = Db::open(&source, Kind::Source)?;
        println!("{}: {:.1} MB, {} containers, {} states, {} pipelines, {} wanted{}", source.display(), size(&source), d.count("containers")?, d.count("states")?, d.count("pipelines")?, d.count("wanted")?, checked(&d)?);
    } else {
        println!("{}: not there", source.display());
    }
    let base = db_base(store);
    let mut files: Vec<PathBuf> = std::fs::read_dir(&base).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "sqlite")).collect();
    files.sort();
    for p in files {
        let d = Db::open(&p, Kind::Translations)?;
        println!("{}: {:.1} MB, {} translations, {} DXIL, {} rectangle stages{}", p.display(), size(&p), d.count("shaders")?, d.count("dxil")?, d.count("rectgs")?, checked(&d)?);
    }
    Ok(())
}

/// The translations database (`--db`, else the one of this executable's contract, checked) and the
/// converter.
pub fn resolve_tr_db(store: &Path, explicit_db: Option<&Path>) -> Result<(PathBuf, PathBuf), String> {
    let probe: PathBuf = std::env::var_os("VKB_DXIL_PROBE")
        .filter(|v| !v.is_empty())
        .map(Into::into)
        .or_else(|| crate::shader::installed_tool("dxil-probe"))
        .unwrap_or_else(|| crate::shader::default_tool_path("dxil-probe"));
    if let Some(p) = explicit_db {
        return Ok((p.to_path_buf(), probe));
    }
    let contract = crate::shader::store_contract(&probe)?;
    let db = shaderdb::tr_path(&db_base(store), &crate::shader::store_name(&contract));
    shaderdb::check(&db, &contract)?;
    Ok((db, probe))
}

fn merge_dbs(dst_path: &Path, src_path: &Path) -> Result<(u64, u64, u64, u64), String> {
    let src = Db::open(src_path, Kind::Source)?;
    let mut dst = Batch::new(dst_path, Kind::Source)?;
    let known_c: HashSet<(String, String)> = dst.db.containers()?.into_iter().map(|(st, h, _)| (st, h)).collect();
    let known_s: HashSet<String> = dst.db.states()?.into_iter().map(|(h, _)| h).collect();
    let mut known_p: HashSet<[u8; 16]> = dst.db.pipelines()?.iter().filter_map(|l| shaderstore::Entry::parse(l)).map(|e| e.key()).collect();
    let known_w: HashSet<(String, String)> = dst.db.wanted()?.into_iter().collect();

    let (mut ac, mut as_, mut ap, mut aw) = (0u64, 0u64, 0u64, 0u64);
    for (st, h, _) in src.containers()? {
        if known_c.contains(&(st.clone(), h.clone())) {
            continue;
        }
        if let Some(code) = src.container(&st, &h)? {
            let n = code.len();
            dst.add(Write::Container { stage: st, hash: h, code: Arc::new(code) }, n)?;
            ac += 1;
        }
    }
    for (h, blob) in src.states()? {
        if !known_s.contains(&h) {
            let n = blob.len();
            dst.add(Write::State { hash: h, blob }, n)?;
            as_ += 1;
        }
    }
    for line in src.pipelines()? {
        if let Some(e) = shaderstore::Entry::parse(&line) {
            let k = e.key();
            if known_p.insert(k) {
                let n = line.len();
                dst.add(Write::Pipeline { key: k, line: e.line() }, n)?;
                ap += 1;
            }
        }
    }
    for (st, h) in src.wanted()? {
        if !known_w.contains(&(st.clone(), h.clone())) {
            dst.add(Write::Wanted { stage: st, hash: h }, 0)?;
            aw += 1;
        }
    }
    dst.flush()?;
    Ok((ac, as_, ap, aw))
}

pub fn merge_source(store: &Path, other: &Path) -> Result<(), String> {
    let source = shaderstore::source_path(store);
    let (ac, as_, ap, aw) = merge_dbs(&source, other)?;
    println!(
        "vk-store merge: {} -> {}: +{ac} containers, +{as_} states, +{ap} pipelines, +{aw} wanted",
        other.display(),
        source.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_dbs_adds_only_missing_entries() {
        let dir = std::env::temp_dir().join(format!("vk-store-merge-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src_p = dir.join("src.sqlite");
        let dst_p = dir.join("dst.sqlite");

        let h1 = "0123456789abcdef0123456789abcdef".to_string();
        let h2 = "fedcba9876543210fedcba9876543210".to_string();
        let st = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".to_string();
        let e_shared = shaderstore::Entry { shaders: vec![("compute".into(), h1.clone())], state: None };
        let e_new = shaderstore::Entry { shaders: vec![("vertex".into(), h2.clone())], state: Some(st.clone()) };

        {
            let mut b = Batch::new(&dst_p, Kind::Source).unwrap();
            b.add(Write::Container { stage: "compute".into(), hash: h1.clone(), code: Arc::new(vec![1, 2, 3, 4]) }, 4).unwrap();
            b.add(Write::Pipeline { key: e_shared.key(), line: e_shared.line() }, e_shared.line().len()).unwrap();
            b.add(Write::Wanted { stage: "compute".into(), hash: h1.clone() }, 0).unwrap();
            b.flush().unwrap();
        }
        {
            let mut b = Batch::new(&src_p, Kind::Source).unwrap();
            b.add(Write::Container { stage: "compute".into(), hash: h1.clone(), code: Arc::new(vec![1, 2, 3, 4]) }, 4).unwrap();
            b.add(Write::Container { stage: "vertex".into(), hash: h2.clone(), code: Arc::new(vec![5, 6, 7, 8]) }, 4).unwrap();
            b.add(Write::State { hash: st.clone(), blob: vec![9; 16] }, 16).unwrap();
            b.add(Write::Pipeline { key: e_shared.key(), line: e_shared.line() }, e_shared.line().len()).unwrap();
            b.add(Write::Pipeline { key: e_new.key(), line: e_new.line() }, e_new.line().len()).unwrap();
            b.add(Write::Wanted { stage: "compute".into(), hash: h1.clone() }, 0).unwrap();
            b.add(Write::Wanted { stage: "vertex".into(), hash: h2.clone() }, 0).unwrap();
            b.flush().unwrap();
        }

        let (ac, as_, ap, aw) = merge_dbs(&dst_p, &src_p).unwrap();
        assert_eq!((ac, as_, ap, aw), (1, 1, 1, 1));
        assert_eq!(merge_dbs(&dst_p, &src_p).unwrap(), (0, 0, 0, 0));

        let dst_db = Db::open(&dst_p, Kind::Source).unwrap();
        assert_eq!(dst_db.count("containers").unwrap(), 2);
        assert_eq!(dst_db.count("states").unwrap(), 1);
        assert_eq!(dst_db.count("pipelines").unwrap(), 2);
        assert_eq!(dst_db.count("wanted").unwrap(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn plan_gc_keeps_active_db_and_sidecars_only() {
        let dir = std::env::temp_dir().join(format!("vk-store-gc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("tmp")).unwrap();
        let active = dir.join("tr-aaaa111122223333.sqlite");
        for name in [
            "tr-aaaa111122223333.sqlite",
            "tr-aaaa111122223333.sqlite-wal",
            "tr-aaaa111122223333.sqlite-shm",
            "tr-bbbb444455556666.sqlite",
            "tr-bbbb444455556666.sqlite-wal",
            "tr-bbbb444455556666.sqlite-shm",
            "unrelated.txt",
        ] {
            std::fs::write(dir.join(name), vec![1u8; 16]).unwrap();
        }
        std::fs::write(dir.join("tmp/stale.spv"), vec![2u8; 32]).unwrap();

        let (remove_files, total_bytes) = plan_gc(&dir, &active);
        let names: BTreeSet<String> = remove_files.iter().map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
        assert_eq!(names, BTreeSet::from([
            "stale.spv".to_string(),
            "tr-bbbb444455556666.sqlite".to_string(),
            "tr-bbbb444455556666.sqlite-shm".to_string(),
            "tr-bbbb444455556666.sqlite-wal".to_string(),
        ]));
        assert_eq!(total_bytes, 3 * 16 + 32);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

fn plan_gc(base: &Path, active_db: &Path) -> (Vec<(PathBuf, u64)>, u64) {
    let keep_prefix = active_db.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let mut out = Vec::new();
    let mut total = 0u64;
    for ent in std::fs::read_dir(base).into_iter().flatten().flatten() {
        let p = ent.path();
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else { continue };
        if name.starts_with("tr-")
            && (name.ends_with(".sqlite") || name.ends_with(".sqlite-wal") || name.ends_with(".sqlite-shm"))
            && name != keep_prefix
            && !name.starts_with(&format!("{keep_prefix}-"))
        {
            let bytes = ent.metadata().map_or(0, |m| m.len());
            total += bytes;
            out.push((p, bytes));
        }
    }
    let tmp = base.join("tmp");
    for ent in std::fs::read_dir(&tmp).into_iter().flatten().flatten() {
        let p = ent.path();
        if p.is_file() {
            let bytes = ent.metadata().map_or(0, |m| m.len());
            total += bytes;
            out.push((p, bytes));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    (out, total)
}

/// `vk-store canon [--dry-run]`: the store's states in their canonical form and its pipelines merged
/// by them (canon.rs). Run when no run writes the store.
fn canon(store: &Path, dry_run: bool) -> Result<(), String> {
    let c = crate::canon::canon(&store.join("source.sqlite"), dry_run)?;
    println!(
        "vk-store canon{}: states {} -> {}, pipelines {} -> {} ({} lines that did not parse kept)",
        if dry_run { " (dry run)" } else { "" },
        c.states_before,
        c.states_after,
        c.pipelines_before,
        c.pipelines_after,
        c.unparsed
    );
    Ok(())
}

fn gc(store: &Path, raw_args: &[String]) -> Result<(), String> {
    let mut dry_run = false;
    for a in raw_args {
        match a.as_str() {
            "--dry-run" => dry_run = true,
            other => return Err(format!("unknown option for gc: {other}")),
        }
    }
    let (active_db, _) = resolve_tr_db(store, None)?;
    let base = db_base(store);
    let (targets, total) = plan_gc(&base, &active_db);
    println!(
        "vk-store gc: active db {} ({} obsolete files, {:.1} MB)",
        active_db.display(),
        targets.len(),
        total as f64 / 1048576.0
    );
    for (p, bytes) in &targets {
        if dry_run {
            println!("  would remove {} ({:.1} MB)", p.display(), *bytes as f64 / 1048576.0);
        } else {
            std::fs::remove_file(p).map_err(|e| format!("remove {}: {e}", p.display()))?;
            println!("  removed {} ({:.1} MB)", p.display(), *bytes as f64 / 1048576.0);
        }
    }
    Ok(())
}
