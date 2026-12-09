use super::*;

/// A folder of its own under the system's temporary folder.

/// An executable shell script standing in for a tool.

/// `f` again while the kernel says a script just written is still open for writing (another
/// test's fork inherited the descriptor for a moment).

/// Audit A24: the cache's name follows what the translator itself says a translation depends on
/// (`translate-dir --fingerprint`), not a list of switches kept here.

const META: &str = r#"{"stage":"VS","user_data":[[8,0,2,0],[9,1,2,0]],"user_dwords":16,"root_cbvs":[],"root_srvs":[255,3],"root_uavs":[],"static_samplers":0,"samplers":[]}"#;

/// Stand-ins for translate-dir and dxil-probe in a new folder: translate-dir's path, the probe's.
/// The probe fails while `<dir>/probe-fails` exists; each translate-dir run adds a line to
/// `<dir>/runs`.

/// Offline tools over a folder with one container (`vertex-<HASH>.bin`).

/// The same files and database as `t`, nothing in memory: what another run starts with.

/// A translation is one row (and its DXIL's); no file stays, in the scratch folder or elsewhere.
/// A later run reads the row instead of translating.

/// Audit A25: an entry of another shape, or cut, is made again and counted; it failed its shader
/// for good while entries were files (and `unwrap`s panicked the thread).

/// Live: the title's container and the translation are in memory at once and reach the databases
/// through the writer thread; the caller's thread writes nothing, and what was written leaves
/// memory.

/// A run without a store (`VKB_SHADER_STORE=0`): containers stay in memory, translations go to
/// the run's own database.

/// The import's check of an entry kept as files: what the renderer would refuse is refused, and a
/// vertex shader's meta gets the signature a new translation has.
#[test]
fn an_imported_entry_is_checked_and_gets_its_signature() {
    let whole: Vec<u8> = [SPIRV_MAGIC, 0x10000, 0, 8, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
    assert_eq!(checked_meta(META.as_bytes(), &whole, None).unwrap(), META.as_bytes());
    let with = checked_meta(META.as_bytes(), &whole, Some(b"not DXBC")).unwrap();
    assert_eq!(parse("vertex", &with).unwrap().inputs, Some(vec![]));
    assert_eq!(parse("vertex", META.as_bytes()).unwrap().inputs, None);
    assert!(checked_meta(b"null", &whole, None).is_err());
    assert!(checked_meta(META.as_bytes(), &whole[..7], None).is_err());
}

#[test]
fn spirv_that_is_not_whole_words_is_an_error() {
    let mut b = vec![0x03, 0x02, 0x23, 0x07];
    b.extend([0u8; 16]);
    assert_eq!(spirv_words(&b).unwrap().len(), 5);
    assert!(spirv_words(&b[..19]).is_err());
    assert!(spirv_words(&b[..16]).is_err());
    b[0] = 0;
    assert!(spirv_words(&b).is_err());
    assert!(spirv_words(&[]).is_err());
}

/// dxil-spirv's library beside the probe holds the translation: a rebuilt one is another key, and
/// a probe without it is refused, naming the file (2026-12-05: the SignedZeroInfNanPreserve
/// rebuild of the DLL alone kept the cache key).
#[test]
fn the_translators_library_beside_the_probe_keys_the_cache() {
    let d = std::env::temp_dir().join(format!("vkback-shader-test-{}-library", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let (tool, probe) = (d.join("translate-dir.exe"), d.join("dxil-probe.exe"));
    std::fs::write(&tool, b"translate-dir").unwrap();
    std::fs::write(&probe, b"dxil-probe").unwrap();
    let lib = probe_library(&probe).expect("a library on Windows");
    assert_eq!(lib, d.join("dxil-spirv-c-shared.dll"));
    let e = tools_fingerprint(&tool, &probe).unwrap_err();
    assert!(e.contains("dxil-spirv-c-shared.dll"), "{e}");
    std::fs::write(&lib, b"one build").unwrap();
    let a = tools_fingerprint(&tool, &probe).unwrap();
    std::fs::write(&lib, b"another build").unwrap();
    let b = tools_fingerprint(&tool, &probe).unwrap();
    assert_ne!(a, b, "a rebuilt library, the same key");
    let _ = std::fs::remove_dir_all(&d);
}
