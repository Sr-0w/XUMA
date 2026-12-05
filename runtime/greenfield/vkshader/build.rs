//! Fingerprint of the translator's own source, for the shader cache key
//! (`boxon-gpu-vk`'s `shader_cache`): a rebuilt executable whose translator did
//! not change keeps its cached translations. Also lists every `BOXON_*`
//! switch the translator reads, whose values join the key at run time.
//! Reads only this crate's `src` folder, without its test modules (`*_tests.rs`, each checked to be
//! declared for tests only); writes nothing but cargo directives.

use std::path::{Path, PathBuf};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let p = e.path();
        if p.is_dir() {
            files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

/// FNV-1a, 64 bits, two lanes with different offsets: a mismatch only costs
/// a cache miss, so this need not be cryptographic.
fn fnv(state: &mut [u64; 2], bytes: &[u8]) {
    for &b in bytes {
        for (i, s) in state.iter_mut().enumerate() {
            *s ^= u64::from(b) ^ (i as u64 * 0x9e);
            *s = s.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn main() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
    let mut list = Vec::new();
    files(&src, &mut list);
    list.sort();
    // Test modules (`*_tests.rs`) are not the translator: a change to a test (the Vulkan test host
    // of docs/xuma/shader-harness.md, a new case) keeps the cached translations. Each must be
    // declared under a `cfg(... test ...)` attribute, checked here, so none can carry translator
    // code into a build whose key ignores it.
    let texts: Vec<String> = list.iter().map(|p| String::from_utf8_lossy(&std::fs::read(p).unwrap_or_default()).into_owned()).collect();
    for p in &list {
        let Some(stem) = p.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".rs")).filter(|n| n.ends_with("_tests")) else { continue };
        let declared_for_tests = texts.iter().any(|t| {
            let lines: Vec<&str> = t.lines().map(str::trim).collect();
            lines.windows(2).any(|w| w[0].starts_with("#[cfg(") && w[0].contains("test") && w[1].ends_with(&format!("mod {stem};")))
        });
        assert!(declared_for_tests, "{}: a `*_tests.rs` module must be declared under #[cfg(test)] (it is left out of the source hash)", p.display());
    }
    list.retain(|p| !p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.ends_with("_tests.rs")));
    let mut state = [0xcbf2_9ce4_8422_2325u64, 0x8422_2325_cbf2_9ce4u64];
    let mut switches = std::collections::BTreeSet::new();
    for p in &list {
        let rel = p.strip_prefix(&src).unwrap_or(p).to_string_lossy().replace('\\', "/");
        let text = std::fs::read(p).unwrap_or_default();
        fnv(&mut state, rel.as_bytes());
        fnv(&mut state, &(text.len() as u64).to_le_bytes());
        fnv(&mut state, &text);
        let s = String::from_utf8_lossy(&text);
        let mut rest = &s[..];
        while let Some(at) = rest.find("\"BOXON_") {
            let tail = &rest[at + 1..];
            let end = tail
                .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                .unwrap_or(tail.len());
            if tail[end..].starts_with('"') && end > "BOXON_".len() {
                switches.insert(tail[..end].to_string());
            }
            rest = &tail[end..];
        }
    }
    println!("cargo:rustc-env=BOXON_SHADER_SOURCE_HASH={:016x}{:016x}", state[0], state[1]);
    let joined: Vec<_> = switches.into_iter().collect();
    println!("cargo:rustc-env=BOXON_SHADER_SWITCHES={}", joined.join(","));
}
