//! lowering-poc IN_DIR OUT_DIR BITS...: the shader lowering PoC (docs/xuma/shader-chain-study.md
//! section 8, docs/xuma/lowering-poc.md). Every `compute-<hash>.bin` console container in IN_DIR
//! is translated once per `XUMA_LOWER` value BITS (decimal or 0x hex; 0 is today's lowering),
//! with translate-dir's host settings, into OUT_DIR/x<BITS>/CS/<hash>.dxil + .meta.json, and
//! OUT_DIR/census.tsv gets one row per program and value: the module's instruction census
//! (`BOXON_SHADER_CENSUS`), the finiteness pass's counts and whether the wave-wide form was
//! taken. A separate binary, so that translate-dir's bytes (part of the shader cache's key
//! through vkback's `tools_fingerprint`) stay as they are.
use std::{fmt::Write as _, fs, path::PathBuf};

use boxon_vkshader::emit::{self, census, stage_name, vkback_meta as meta};

/// A compute container's group size (as translate-dir's).
fn cs_threads(container: &[u8]) -> Option<[u32; 3]> {
    let c = boxon_vkshader::Container::parse(container).ok()?;
    let part = c.part(boxon_vkshader::FourCC::DXIL).or(c.part(boxon_vkshader::FourCC::ACCC))?;
    boxon_vkshader::native_programs(part.data).ok()?.iter().find_map(|p| match &p.io {
        boxon_vkshader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => Some(cs.threads),
        _ => None,
    })
}

fn parse(v: &str) -> u32 {
    match v.strip_prefix("0x") {
        Some(h) => u32::from_str_radix(h, 16).expect("bits"),
        None => v.parse().expect("bits"),
    }
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 3 {
        eprintln!("usage: lowering-poc IN_DIR OUT_DIR BITS...");
        std::process::exit(2);
    }
    // SAFETY: set before any thread starts; read once by the translator.
    unsafe { std::env::set_var("BOXON_SHADER_CENSUS", "1") };
    emit::set_vkback_host();
    emit::set_early_depth(true);
    let (inp, out) = (PathBuf::from(&a[0]), PathBuf::from(&a[1]));
    let variants: Vec<u32> = a[2..].iter().map(|v| parse(v)).collect();
    let mut files: Vec<PathBuf> = fs::read_dir(&inp).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "bin")).collect();
    files.sort();
    let mut tsv = String::from("hash\tbits\tstatus");
    for k in census::KINDS {
        write!(tsv, "\t{k}").unwrap();
    }
    tsv += "\tlegacy_tests\tlegacy_plain\tlegacy_one\twave\n";
    for p in &files {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let Some(hash) = name.strip_prefix("compute-") else { continue };
        let bytes = fs::read(p).unwrap();
        for &bits in &variants {
            let r = emit::with_lowering(bits, || emit::translate(&bytes));
            let proved = emit::last_proved();
            let wave = match emit::wave_taken() {
                None => "-".to_string(),
                Some(Ok(n)) => format!("{n}"),
                Some(Err(e)) => format!("failed: {}", e.replace(['\t', '\n'], " ")),
            };
            match r {
                Ok(h) => {
                    let d = out.join(format!("x{bits}")).join(stage_name(h.stage));
                    fs::create_dir_all(&d).unwrap();
                    fs::write(d.join(format!("{hash}.dxil")), &h.dxil).unwrap();
                    fs::write(d.join(format!("{hash}.meta.json")), meta(&h, cs_threads(&bytes))).unwrap();
                    write!(tsv, "{hash}\t{bits}\tok").unwrap();
                    let c = census::take(&h.dxil).unwrap_or_default();
                    for n in c.counts {
                        write!(tsv, "\t{n}").unwrap();
                    }
                }
                Err(e) => {
                    write!(tsv, "{hash}\t{bits}\terror: {}", e.to_string().replace(['\t', '\n'], " ")).unwrap();
                    for _ in census::KINDS {
                        tsv += "\t";
                    }
                }
            }
            writeln!(tsv, "\t{}\t{}\t{}\t{wave}", proved.tests, proved.plain, proved.one).unwrap();
        }
    }
    fs::create_dir_all(&out).unwrap();
    fs::write(out.join("census.tsv"), &tsv).unwrap();
    print!("{tsv}");
}
