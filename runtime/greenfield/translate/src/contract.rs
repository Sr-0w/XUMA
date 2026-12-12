//! The shader contract: what must agree for a stored shader to mean what its readers think.
//!
//! Four parties: the translator (console code to DXIL, in this executable), the converter (DXIL to
//! SPIR-V: `dxil-probe` with the `dxil-spirv` library, C++ tools beside the runtime), the store of
//! translations, and the renderer (its descriptor layout and its pipeline cache). Each states a
//! [`Contract`]: named rows of versions, fingerprints and numbers.
//!
//! * [`shaders`]: the contract of a store of translations. Its [`Contract::key`] names the store's
//!   file, and the file carries the rows: a store whose rows are not these is not read.
//! * [`descriptors`]: the binding numbers and table offsets the translated code uses. The renderer
//!   and the converter state theirs from their own code; [`Contract::agree`] compares them.
//! * The renderer adds the device and driver for its pipeline cache (xuma-render `pipelines.rs`).

use std::path::Path;

use sha2::Digest;
use xuma_vkshader::emit as tr;

/// Raised when the meaning of a row changes: every store of another number is set aside.
pub const VERSION: u32 = 1;

/// Named rows, in the order they were stated.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Contract(Vec<(String, String)>);

impl Contract {
    pub fn set(&mut self, name: impl Into<String>, value: impl std::fmt::Display) -> &mut Self {
        let (name, value) = (name.into(), value.to_string());
        match self.0.iter_mut().find(|r| r.0 == name) {
            Some(r) => r.1 = value,
            None => self.0.push((name, value)),
        }
        self
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.0.iter().find(|r| r.0 == name).map(|r| r.1.as_str())
    }

    pub fn rows(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0.iter().map(|r| (r.0.as_str(), r.1.as_str()))
    }

    /// `name = value` lines.
    pub fn text(&self) -> String {
        self.0.iter().map(|(n, v)| format!("{n} = {v}\n")).collect()
    }

    pub fn parse(text: &str) -> Contract {
        let mut c = Contract::default();
        for (n, v) in text.lines().filter_map(|l| l.split_once('=')) {
            c.set(n.trim(), v.trim());
        }
        c
    }

    /// 16 hex digits naming these rows, whatever their order.
    pub fn key(&self) -> String {
        let mut rows: Vec<&(String, String)> = self.0.iter().collect();
        rows.sort();
        let mut h = blake3::Hasher::new();
        for (n, v) in rows {
            h.update(n.as_bytes());
            h.update(&[0]);
            h.update(v.as_bytes());
            h.update(&[0]);
        }
        h.finalize().to_hex()[..16].to_owned()
    }

    /// What differs from `found`, one line a row: empty when they are the same contract.
    pub fn differences(&self, found: &Contract) -> Vec<String> {
        let mut out: Vec<String> = self.0.iter().filter(|(n, v)| found.get(n) != Some(v)).map(|(n, v)| format!("{n}: expected {v}, found {}", found.get(n).unwrap_or("nothing"))).collect();
        out.extend(found.0.iter().filter(|(n, _)| self.get(n).is_none()).map(|(n, v)| format!("{n}: {v} found, not expected")));
        out
    }

    /// Every row `other` states must be stated here with the same value (a party states only the
    /// rows it uses). `Err`: the rows that are not, named for both.
    pub fn agree(&self, who: &str, other: &Contract, other_who: &str) -> Result<(), String> {
        let bad: Vec<String> = other.0.iter().filter(|(n, v)| self.get(n) != Some(v)).map(|(n, v)| format!("{n}: {who} {}, {other_who} {v}", self.get(n).unwrap_or("has none"))).collect();
        if bad.is_empty() { Ok(()) } else { Err(bad.join("; ")) }
    }
}

/// The translator's own source (vkshader's build.rs hashes it).
pub fn translator_source() -> String {
    String::from_utf8_lossy(&tr::translation_fingerprint()[..32]).into_owned()
}

/// What translated code assumes of the host's descriptors: set and binding numbers (the
/// converter's), the tables' offsets and probes (the translator's), the push block.
pub fn descriptors() -> Contract {
    let mut c = Contract::default();
    for (n, v) in [
        ("set.resources", 0),
        ("set.samplers", 1),
        ("set.static_samplers", 2),
        ("binding.sampled_image", 0),
        ("binding.storage_image", 1),
        ("binding.uniform_texel_buffer", 2),
        ("binding.storage_texel_buffer", 3),
        ("binding.storage_buffer_read", 4),
        ("binding.storage_buffer_write", 5),
        ("binding.uniform_buffer", 6),
        ("binding.acceleration_structures", 7),
    ] {
        c.set(n, v);
    }
    for (n, v) in [
        ("tables.root_srv", u32::from(tr::SLOT_STRIDES)),
        ("tables.bytes", tr::SLOT_STRIDES_BYTES),
        ("tables.strides", tr::SLOT_STRIDES_COUNT),
        ("tables.addresses_at", tr::VIEW_ADDRESSES),
        ("tables.tlas_at", tr::TLAS_KEYS),
        ("tables.tlas_entries", tr::TLAS_TABLE_ENTRIES),
        ("tables.tlas_probes", tr::TLAS_PROBES),
        ("tables.sizes_at", tr::VIEW_SIZES),
        ("tables.shapes_at", tr::VIEW_SHAPES),
        ("tables.shape_rows", tr::VIEW_SHAPE_ROWS),
        ("tables.placed_at", tr::PLACED_KEYS),
        ("tables.placed_entries", tr::PLACED_TABLE_ENTRIES),
        ("tables.placed_probes", tr::PLACED_PROBES),
        ("views.at", tr::VIEWS_AT),
        ("views.entries", tr::VIEW_ENTRIES),
        ("views.inline", tr::INLINE_VIEWS),
        ("views.null_run", tr::NULL_RUN),
        ("views.tag", tr::VIEW_TAG_WORD),
        ("heap.raw_twin", tr::VKBACK_RAW_VIEWS),
        ("push.bytes", 256),
    ] {
        c.set(n, v);
    }
    // The functions both sides run: their values at fixed arguments.
    let placed: Vec<String> = [(0u32, 0x8000_0000u32), (0x4380_0000, 0x801d_870c), (0xffff_f000, 0xbfff_ffff)].iter().map(|&(a, b)| tr::placed_hash(a, b)).map(|(f, s)| format!("{f:x}/{s:x}")).collect();
    c.set("tables.placed_hash", placed.join(","));
    c.set("tables.tlas_hash", format!("{:x},{:x}", tr::tlas_hash(0x100, 0xb), tr::tlas_hash(0xffff_ff00, 0xd)));
    c
}

/// The converter's sources this runtime was built with: `dxil-probe`'s own, and what makes
/// `dxil-spirv` (the upstream commit and our patch).
const PROBE_SOURCE: &[u8] = include_bytes!("../../vkback/tools/probe.cpp");
const DXIL_SPIRV_BASE: &str = include_str!("../../../third_party/dxil-spirv/BASE");
const DXIL_SPIRV_PATCH: &[u8] = include_bytes!("../../../third_party/dxil-spirv/xuma.patch");

/// SHA-256 of a text whatever its line endings, 16 hex digits (the converter's build script makes
/// the same: `third_party/dxil-spirv/build-dxil-probe.ps1`).
fn source_hash(bytes: &[u8]) -> String {
    let text: Vec<u8> = bytes.iter().copied().filter(|&b| b != b'\r').collect();
    hex16(&sha2::Sha256::digest(&text))
}

fn hex16(d: &[u8]) -> String {
    d[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// SHA-256 of a file, 16 hex digits.
fn file_hash(p: &Path) -> Result<String, String> {
    Ok(hex16(&sha2::Sha256::digest(std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?)))
}

/// The converter at `probe` checked against this runtime's sources: its rows. `Err`: it was built
/// from others, its library is not the one it was built with, or it uses other bindings.
fn converter(probe: &Path) -> Result<Contract, String> {
    const REMEDY: &str = "rebuild it: runtime/third_party/dxil-spirv/build-dxil-probe.ps1";
    let o = std::process::Command::new(probe).arg("--contract").output().map_err(|e| format!("{}: {e}", probe.display()))?;
    let said = Contract::parse(&String::from_utf8_lossy(&o.stdout));
    if !o.status.success() || said.get("dxil-probe.source").is_none() {
        return Err(format!("{} does not state its contract (an old build); {REMEDY}", probe.display()));
    }
    let library = probe.with_file_name("dxil-spirv-c-shared.dll");
    let mut want = Contract::default();
    want.set("dxil-probe.source", source_hash(PROBE_SOURCE));
    want.set("dxil-spirv.base", DXIL_SPIRV_BASE.trim());
    want.set("dxil-spirv.patch", source_hash(DXIL_SPIRV_PATCH));
    want.set("dxil-spirv.library", file_hash(&library)?);
    let bad: Vec<String> = want.rows().filter(|(n, v)| said.get(n) != Some(v)).map(|(n, v)| format!("{n}: expected {v}, the tool says {}", said.get(n).unwrap_or("nothing"))).collect();
    if !bad.is_empty() {
        return Err(format!("{} is not this runtime's ({}); {REMEDY}", probe.display(), bad.join("; ")));
    }
    let mut uses = Contract::default();
    for (n, v) in said.rows().filter(|(n, _)| n.starts_with("set.") || n.starts_with("binding.")) {
        uses.set(n, v);
    }
    if uses.rows().count() == 0 {
        return Err(format!("{} states no bindings; {REMEDY}", probe.display()));
    }
    descriptors().agree("the translator", &uses, "dxil-probe").map_err(|e| format!("descriptor contract broken: {e}"))?;
    want.set("dxil-probe.binary", file_hash(probe)?);
    Ok(want)
}

/// The contract of the translations this process makes and reads. `interface`: the fingerprint of
/// the code that writes the interface kept beside each shader (vkback `shader`), `title_base`: the
/// title space's GPU address, a constant of every host shader. `Err`: a part is not this
/// runtime's; nothing may be translated or read then.
pub fn shaders(probe: &Path, interface: &str, title_base: u64) -> Result<Contract, String> {
    // In a child: the host settings the translator is keyed by are per process.
    let o = crate::translator().and_then(|mut c| c.arg("--fingerprint").output()).map_err(|e| format!("translator: {e}"))?;
    let said = String::from_utf8_lossy(&o.stdout).trim().to_owned();
    let source = translator_source();
    let hex: String = source.bytes().map(|b| format!("{b:02x}")).collect();
    if !o.status.success() || !said.starts_with(&hex) {
        return Err(format!("this executable does not answer as the translator (xuma_translate::dispatch not called at its start?): {}", String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("another source")));
    }
    let mut c = Contract::default();
    c.set("contract", VERSION);
    c.set("translator.version", xuma_vkshader::TRANSLATOR_VERSION);
    c.set("translator.source", source);
    c.set("translator.settings", &blake3::hash(&said.as_bytes()[hex.len()..]).to_hex()[..16]);
    c.set("translator.descriptor_use_marks", tr::use_marks());
    c.set("interface.source", interface);
    c.set("descriptors", descriptors().key());
    c.set("title.base", format!("{title_base:#x}"));
    for (n, v) in converter(probe)?.rows() {
        c.set(n, v);
    }
    Ok(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(r: &[(&str, &str)]) -> Contract {
        let mut c = Contract::default();
        for (n, v) in r {
            c.set(*n, v);
        }
        c
    }

    #[test]
    fn a_contract_survives_its_text_and_its_key_ignores_the_order() {
        let a = rows(&[("translator.version", "15"), ("descriptors", "ab = cd")]);
        assert_eq!(Contract::parse(&a.text()), a);
        assert_eq!(a.key(), rows(&[("descriptors", "ab = cd"), ("translator.version", "15")]).key());
        assert_ne!(a.key(), rows(&[("descriptors", "ab = cd"), ("translator.version", "16")]).key());
        assert_ne!(rows(&[("a", "bc")]).key(), rows(&[("ab", "c")]).key());
    }

    #[test]
    fn every_difference_is_named() {
        let want = rows(&[("a", "1"), ("b", "2"), ("c", "3")]);
        assert!(want.differences(&want).is_empty());
        let d = want.differences(&rows(&[("a", "1"), ("b", "9"), ("d", "4")]));
        assert_eq!(d, ["b: expected 2, found 9", "c: expected 3, found nothing", "d: 4 found, not expected"]);
    }

    #[test]
    fn a_party_agrees_on_the_rows_it_uses_only() {
        let t = rows(&[("binding.a", "0"), ("binding.b", "1")]);
        assert!(t.agree("t", &rows(&[("binding.b", "1")]), "r").is_ok());
        let e = t.agree("t", &rows(&[("binding.b", "2"), ("binding.z", "7")]), "r").unwrap_err();
        assert_eq!(e, "binding.b: t 1, r 2; binding.z: t has none, r 7");
    }

    #[test]
    fn a_source_is_the_same_in_every_checkout() {
        assert_eq!(source_hash(b"a\r\nb\r\n"), source_hash(b"a\nb\n"));
        assert_ne!(source_hash(b"a\nb\n"), source_hash(b"a\nc\n"));
    }

    #[test]
    fn a_converter_that_states_nothing_is_refused() {
        // Any program that is not the converter (here: this test's own executable).
        let e = converter(&std::env::current_exe().unwrap()).unwrap_err();
        assert!(e.contains("does not state its contract"), "{e}");
    }
}
