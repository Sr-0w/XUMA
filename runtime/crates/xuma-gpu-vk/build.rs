//! Fingerprints the shader translator, so that cached translations
//! (`src/shader_cache.rs`) last until the translator itself changes and not
//! only until the next build of anything. What it is made of: build_key.rs.

use std::path::{Path, PathBuf};

include!("build_key.rs");

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn main() {
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let crates = here.join("..");
    let root = crates.join("..");
    // The translator and what it is built from (build_key.rs).
    let mut all: Vec<PathBuf> = TRANSLATOR_FILES.iter().map(|f| root.join(f)).collect();
    let source = root.join(TRANSLATOR_SOURCES);
    println!("cargo:rerun-if-changed=build_key.rs");
    println!("cargo:rerun-if-changed={}", source.display());
    files(&source, &mut all);
    all.sort();
    let mut hash = blake3::Hasher::new();
    for path in &all {
        println!("cargo:rerun-if-changed={}", path.display());
        // Names and line endings as they are in every checkout.
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let bytes: Vec<u8> = std::fs::read(path).unwrap_or_default().into_iter().filter(|&b| b != 13).collect();
        hash.update(name.as_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    // The locked versions of what the translator is built from: the translator's own dependency
    // closure in Cargo.lock, not the whole file (a dependency added to any other crate of the
    // workspace changed the key and translated every shader again, 28 minutes: xr1, 2026-12-11).
    let lock = root.join("Cargo.lock");
    println!("cargo:rerun-if-changed={}", lock.display());
    for block in translator_closure(&std::fs::read_to_string(&lock).unwrap_or_default()) {
        hash.update(block.as_bytes());
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-env=XUMA_TRANSLATOR={}", hash.finalize().to_hex());
}

/// The `[[package]]` blocks of Cargo.lock in the dependency closure of `xuma-vkshader` (the
/// translator), sorted, line endings removed.
fn translator_closure(lock: &str) -> Vec<String> {
    struct Pkg {
        name: String,
        version: String,
        deps: Vec<String>,
        text: String,
    }
    let mut pkgs = Vec::new();
    for block in lock.split("[[package]]").skip(1) {
        let text: String = block.chars().filter(|&c| c != '\r').collect();
        let field = |k: &str| text.lines().find_map(|l| l.strip_prefix(k).map(|v| v.trim().trim_start_matches('=').trim().trim_matches('"').to_owned())).unwrap_or_default();
        let deps = match text.find("dependencies = [") {
            Some(at) => text[at..].split_once(']').map_or(String::new(), |(d, _)| d.to_owned()).lines().skip(1).map(|l| l.trim().trim_end_matches(',').trim_matches('"').to_owned()).filter(|l| !l.is_empty()).collect(),
            None => Vec::new(),
        };
        pkgs.push(Pkg { name: field("name "), version: field("version "), deps, text });
    }
    let mut keep = vec![false; pkgs.len()];
    let mut todo: Vec<String> = vec![TRANSLATOR_PACKAGE.into()];
    while let Some(want) = todo.pop() {
        // A dependency is "name" or "name version".
        let (name, version) = want.split_once(' ').map_or((want.as_str(), None), |(n, v)| (n, Some(v)));
        for (i, p) in pkgs.iter().enumerate() {
            if p.name == name && version.is_none_or(|v| v == p.version) && !keep[i] {
                keep[i] = true;
                todo.extend(p.deps.iter().cloned());
            }
        }
    }
    let mut out: Vec<String> = pkgs.into_iter().zip(keep).filter(|(_, k)| *k).map(|(p, _)| p.text).collect();
    out.sort();
    out
}
