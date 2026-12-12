//! The shader store: every console shader and every pipeline a draw used, kept in their original
//! form, independent of the build, the run and the version of XUMA, so a new build's caches can
//! be filled before (and while) it runs. Like Fossilize for D3D12/Vulkan titles, but one level
//! earlier: the console's own shader containers and the title's pipeline descriptions, not
//! SPIR-V or Vulkan state, so a changed translator or renderer still uses all of it.
//! User request 2026-11-27 ("like fossilize ... store all the shaders we come across in their
//! original form somewhere independent of the build and run and version of XUMA and then we can
//! warm up the cache before each run").
//!
//! Layout (`VKB_SHADER_STORE`, default `~/.local/share/xuma/shader-store/`), two kinds of
//! SQLite file (shaderdb.rs; until 2026-11-28 a file per container, state and translation, and
//! every run folder hard-linked ~12,000 of them):
//! - `source.sqlite`, what the title gave, independent of the translator, the renderer and the
//!   driver:
//!   - `containers`: each console shader container the title created, as it came, by stage and
//!     hash (the first 16 bytes of its BLAKE3, hex).
//!   - `states`: each graphics pipeline description the title passed (the PE side's
//!     graphics-state blob, `frame::gfx::GraphicsState::parse` reads it), by BLAKE3 too.
//!   - `pipelines`: one line per pipeline a draw or dispatch used, added by every run:
//!     `{"shaders":[["vertex","<hash>"],["pixel","<hash>"]],"state":"<hash>"}` (`state` null for
//!     compute).
//!   - `wanted`: shaders older runs translated (`vk-store seed`, for stores seeded from run
//!     caches that had no pipeline list).
//! - `db/<folder>.sqlite`, one per translator key (`shader::cache_folder`): the translations.
//!   Derived data, deletable.
//!
//! Why the containers are in a database of their own and not in the translator's or left as
//! files (user question 2026-11-28): a file each is what the store was (19,112 containers and
//! 20,552 states: 40,000 inodes before any run linked them), and a copy in every translator's
//! database would be a second copy of the one thing a translator does not change (rule 3; 15
//! translator keys were on disk that day). So: one file for what only the game can give, one per
//! key for what is made of it.
//!
//! A run reads and writes the store directly: no run folder holds containers or a shader cache.
//!
//! Warm-up, two steps:
//! 1. Before the run, `vk-store warm` translates every shader the store names with the run's
//!    translate-dir and dxil-probe into the translator key's database, keyed as the live renderer
//!    keys it (`shader::cache_folder`: every translator switch, tool build).
//! 2. In the run, the renderer warms its pipelines from the recorded ones (the legacy renderer:
//!    vkback shaderstore.rs, which says how and why in the run).
use crate::fx::FxSet;
use crate::shader::Tools;
use crate::shaderdb::{self, Kind, Write};
use std::path::{Path, PathBuf};

/// The store's warm-up pipelines carry ids with this tag in the top 16 bits (title object ids are
/// user-space addresses, below 2^48).
pub const WARM_TAG: u64 = 0xC0DE_0000_0000_0000;

pub fn is_warm_id(id: u64) -> bool {
    id & 0xFFFF_0000_0000_0000 == WARM_TAG
}

fn resolve_host_path(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(s) = p.to_str()
        && s.starts_with('/')
    {
        return PathBuf::from(format!("Z:{}", s.replace('/', "\\")));
    }
    p
}

/// The store's folder: `VKB_SHADER_STORE` (`0`: no store, nothing recorded or warmed), else
/// `$XDG_DATA_HOME/xuma/shader-store` or `~/.local/share/xuma/shader-store`.
/// Owner: cold-cache agent (2026-11-27). Reason: runs that must start cold (a cold-cache test)
/// and tools pointed at another store. Removal: not planned (a path, not an A/B switch).
pub fn dir() -> Option<PathBuf> {
    let vkb = std::env::var_os("VKB_SHADER_STORE");
    let xdg = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    let out = dir_from(vkb.as_deref(), xdg.as_deref(), home.as_deref());
    #[cfg(windows)]
    let out = out.or_else(|| {
        (vkb.as_deref() != Some(std::ffi::OsStr::new("0")))
            .then(|| std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(|l| PathBuf::from(l).join("XUMA/shader-store")))
            .flatten()
    });
    out
}

fn dir_from(vkb_shader_store: Option<&std::ffi::OsStr>, xdg_data_home: Option<&Path>, home: Option<&Path>) -> Option<PathBuf> {
    match vkb_shader_store {
        Some(v) if v == "0" => None,
        Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
        _ => xdg_data_home
            .map(Path::to_path_buf)
            .or_else(|| home.map(|h| h.join(".local/share")))
            .map(|d| d.join("xuma/shader-store")),
    }
}

/// Optional read-only legacy store when `VKB_SHADER_STORE` is unset.
/// Checks `$XDG_DATA_HOME` then `$HOME/.local/share` legacy directories
/// and returns the first existing directory.
pub fn legacy_dir() -> Option<PathBuf> {
    let vkb = std::env::var_os("VKB_SHADER_STORE");
    let xdg = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    let home = std::env::var_os("HOME").filter(|v| !v.is_empty()).map(|v| resolve_host_path(PathBuf::from(v)));
    legacy_dir_from(vkb.as_deref(), xdg.as_deref(), home.as_deref())
}

fn legacy_dir_from(vkb_shader_store: Option<&std::ffi::OsStr>, xdg_data_home: Option<&Path>, home: Option<&Path>) -> Option<PathBuf> {
    if vkb_shader_store.is_some_and(|v| !v.is_empty()) {
        return None;
    }
    [
        xdg_data_home.map(|d| d.join("victory/shader-store")),
        home.map(|h| h.join(".local/share/victory/shader-store")),
    ]
    .into_iter()
    .flatten()
    .find(|p| p.is_dir())
}

pub fn same_path(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(ca), Ok(cb)) if ca == cb)
}

/// Returns the legacy `source.sqlite` path corresponding to `primary` when `primary` is the
/// default `dir()` store and a legacy `source.sqlite` exists on disk.
pub fn legacy_source_for(primary: &Path) -> Option<PathBuf> {
    let expected = dir().map(|d| source_path(&d))?;
    if expected != primary {
        return None;
    }
    legacy_dir()
        .map(|d| source_path(&d))
        .filter(|p| p.is_file() && !same_path(p, primary))
}

pub fn hex(h: &[u8]) -> String {
    h.iter().map(|b| format!("{b:02x}")).collect()
}

/// The content address of a container or a state blob.
pub fn hash16(bytes: &[u8]) -> [u8; 16] {
    blake3::hash(bytes).as_bytes()[..16].try_into().unwrap()
}

/// One recorded pipeline: (stage, container hash) of each shader and its state blob's hash.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub shaders: Vec<(String, String)>,
    pub state: Option<String>,
}

impl Entry {
    pub fn key(&self) -> [u8; 16] {
        let mut h = blake3::Hasher::new();
        for (st, x) in &self.shaders {
            h.update(st.as_bytes());
            h.update(b":");
            h.update(x.as_bytes());
            h.update(b";");
        }
        h.update(self.state.as_deref().unwrap_or("-").as_bytes());
        h.finalize().as_bytes()[..16].try_into().unwrap()
    }

    pub fn line(&self) -> String {
        let sh: Vec<serde_json::Value> = self.shaders.iter().map(|(a, b)| serde_json::json!([a, b])).collect();
        serde_json::json!({ "shaders": sh, "state": self.state }).to_string()
    }

    pub fn parse(line: &str) -> Option<Entry> {
        let v: serde_json::Value = serde_json::from_str(line.trim()).ok()?;
        let hexok = |s: &str| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit());
        let mut shaders = vec![];
        for s in v["shaders"].as_array()? {
            let (st, x) = (s[0].as_str()?, s[1].as_str()?);
            if st.is_empty() || !st.bytes().all(|b| b.is_ascii_alphanumeric()) || !hexok(x) {
                return None;
            }
            shaders.push((st.to_owned(), x.to_owned()));
        }
        let state = match &v["state"] {
            serde_json::Value::Null => None,
            s => Some(s.as_str().filter(|s| hexok(s))?.to_owned()),
        };
        (!shaders.is_empty()).then_some(Entry { shaders, state })
    }
}

/// The store's translator-independent database (`shaderdb::Kind::Source`).
pub fn source_path(dir: &Path) -> PathBuf {
    dir.join(shaderdb::SOURCE_FILE)
}

/// Where the store keeps the translations databases, one per translator key.
pub fn db_base(dir: &Path) -> PathBuf {
    dir.join("db")
}

/// The recorded pipelines of the store whose database is `source` (merging read-only legacy
/// fallback when `source` is the default primary store). Reads it: not on the renderer.
pub fn entries(source: &Path) -> Result<Vec<Entry>, String> {
    entries_with_legacy(source, legacy_source_for(source).as_deref())
}

/// Like [`entries`], with an explicit optional read-only `legacy` `source.sqlite` fallback.
pub fn entries_with_legacy(source: &Path, legacy: Option<&Path>) -> Result<Vec<Entry>, String> {
    let legacy = legacy.filter(|p| p.is_file() && !same_path(p, source));
    let mut seen = FxSet::default();
    let mut out = vec![];
    if let Some(leg) = legacy {
        match shaderdb::with_readonly(leg, Kind::Source, |d| d.pipelines()) {
            Ok(lines) => {
                for e in lines.iter().filter_map(|l| Entry::parse(l)) {
                    if seen.insert(e.key()) {
                        out.push(e);
                    }
                }
            }
            Err(e) => crate::shader::tools::db_error(&e),
        }
    }
    if source.is_file() || legacy.is_none() {
        for e in shaderdb::with(source, Kind::Source, |d| d.pipelines())?.iter().filter_map(|l| Entry::parse(l)) {
            if seen.insert(e.key()) {
                out.push(e);
            }
        }
    }
    Ok(out)
}

/// Every shader the store wants translated: those of the recorded pipelines and of the `wanted`
/// list, each once, as (stage, hash).
pub fn wanted_shaders(source: &Path) -> Result<Vec<(String, String)>, String> {
    wanted_shaders_with_legacy(source, legacy_source_for(source).as_deref())
}

/// Like [`wanted_shaders`], with an explicit optional read-only `legacy` `source.sqlite` fallback.
pub fn wanted_shaders_with_legacy(source: &Path, legacy: Option<&Path>) -> Result<Vec<(String, String)>, String> {
    let legacy = legacy.filter(|p| p.is_file() && !same_path(p, source));
    let mut seen = FxSet::default();
    let mut out = vec![];
    let mut listed = vec![];
    if let Some(leg) = legacy {
        match shaderdb::with_readonly(leg, Kind::Source, |d| d.wanted()) {
            Ok(w) => listed.extend(w),
            Err(e) => crate::shader::tools::db_error(&e),
        }
    }
    if source.is_file() || legacy.is_none() {
        listed.extend(shaderdb::with(source, Kind::Source, |d| d.wanted())?);
    }
    for s in entries_with_legacy(source, legacy)?.into_iter().flat_map(|e| e.shaders).chain(listed) {
        if seen.insert(s.clone()) {
            out.push(s);
        }
    }
    Ok(out)
}

/// Live, on the container thread at a pipeline's creation: its containers (`jobs`: stage, bytes)
/// are hashed; those the run does not know yet are kept in memory for the translation that reads
/// them (`shader::Mem`) and handed to the writer for the store, its state blob (hash, bytes) too.
/// No file is touched here; `record` is off in a run without a store.
pub fn write_created(tools: &Tools, record: bool, jobs: Vec<(String, Vec<u8>)>, state: Option<([u8; 16], Vec<u8>)>) {
    // Every pipeline the title creates is recorded, not only those a draw used: the title creates
    // its pipelines (some 60,000) long before it draws with them, so a store filled at creation lets
    // `vk-store warm` + `bake-pipelines` compile all of them before a run, and the run compiles
    // nothing as it goes (lead 2026-12-04: precompile, not compile on the fly). Same key as
    // `store_used`, so a pipeline is one line whichever way it came.
    let entry = Entry {
        shaders: jobs.iter().map(|(stage, code)| (stage.clone(), hex(&hash16(code)))).collect(),
        state: state.as_ref().map(|(h, _)| hex(h)),
    };
    if record && !entry.shaders.is_empty() && tools.mem.pipeline_new(entry.key()) {
        let _ = tools.store(Write::Pipeline { key: entry.key(), line: entry.line() });
    }
    for (stage, code) in jobs {
        let hash = hex(&hash16(&code));
        if let Some(code) = tools.mem.container_new(&stage, &hash, code) {
            if record {
                // Dropped when the writer is behind (counted there): the bytes stay in memory.
                let _ = tools.store(Write::Container { stage, hash, code });
            }
        }
    }
    if let (true, Some((h, blob))) = (record, state) {
        if tools.mem.state_new(h) {
            let _ = tools.store(Write::State { hash: hex(&h), blob });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_survives_its_line() {
        let e = Entry { shaders: vec![("vertex".into(), "0123456789abcdef0123456789abcdef".into()), ("pixel".into(), "fedcba9876543210fedcba9876543210".into())], state: Some("00112233445566778899aabbccddeeff".into()) };
        assert_eq!(Entry::parse(&e.line()), Some(e.clone()));
        let c = Entry { shaders: vec![("compute".into(), "0123456789abcdef0123456789abcdef".into())], state: None };
        assert_eq!(Entry::parse(&c.line()), Some(c.clone()));
        assert_ne!(e.key(), c.key());
        // Not a path: a stage or hash that could name another file is refused.
        assert_eq!(Entry::parse(r#"{"shaders":[["../x","0123456789abcdef0123456789abcdef"]],"state":null}"#), None);
        assert_eq!(Entry::parse(r#"{"shaders":[["vertex","nothex"]],"state":null}"#), None);
        assert_eq!(Entry::parse("garbage"), None);
    }

    #[test]
    fn warm_ids_are_not_title_ids() {
        assert!(is_warm_id(WARM_TAG | 7));
        assert!(!is_warm_id(0x7fff_1234_5678));
    }
}