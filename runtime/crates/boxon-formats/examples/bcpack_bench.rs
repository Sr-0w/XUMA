//! bcpack_bench <dir> [rounds]: decodes the pairs `XUMA_BCPACK_DUMP` wrote (`<n>-bc<k>.in` and
//! `.out`), checks every output byte for byte against the recorded one, and reports throughput
//! (MB of decoded output a second, one thread) by format. The pairs are the title's data: a local
//! directory, never the repository.
use boxon_formats::bcpack::{decode, Tables};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = args.next().expect("usage: bcpack_bench <dir> [rounds]");
    let rounds: u32 = args.next().and_then(|r| r.parse().ok()).unwrap_or(5);
    let tables = Tables::builtin().expect("tables");
    boxon_formats::bcpack::PHASES_ON.store(true, std::sync::atomic::Ordering::Relaxed);
    let mut pairs = vec![];
    for e in std::fs::read_dir(&dir).expect("dir").flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "in") {
            let name = p.file_stem().unwrap().to_string_lossy().to_string();
            // (zlib pairs, `<n>-z`, are for a zlib decoder's comparison: skipped here.)
            let Some(bc) = name.rsplit("-bc").next().filter(|_| name.contains("-bc")).and_then(|b| b.parse::<u8>().ok()) else { continue };
            let input = std::fs::read(&p).unwrap();
            let output = std::fs::read(p.with_extension("out")).unwrap();
            pairs.push((bc, input, output));
        }
    }
    pairs.sort_by_key(|p| p.0);
    let mut by: std::collections::BTreeMap<u8, (u64, f64, usize)> = Default::default();
    let mut wrong = 0;
    for (bc, input, output) in &pairs {
        let mut dst = vec![0u8; output.len()];
        let t = Instant::now();
        for _ in 0..rounds {
            decode(*bc, input, &mut dst, &tables).expect("decode");
        }
        let secs = t.elapsed().as_secs_f64() / f64::from(rounds);
        if dst != *output {
            wrong += 1;
        }
        let e = by.entry(*bc).or_default();
        e.0 += output.len() as u64;
        e.1 += secs;
        e.2 += 1;
    }
    let (mut bytes, mut secs) = (0u64, 0f64);
    for (bc, (b, s, n)) in &by {
        println!("BC{bc}: {n} streams, {:.1} MB, {:.1} MB/s", *b as f64 / 1e6, *b as f64 / 1e6 / s);
        bytes += b;
        secs += s;
    }
    println!("all: {} streams, {:.1} MB, {:.1} MB/s; outputs differing from the recorded ones: {wrong}", pairs.len(), bytes as f64 / 1e6, bytes as f64 / 1e6 / secs);
    let ph = |i: usize| boxon_formats::bcpack::PHASES[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
    println!("time in the lanes (rANS) {:.3} s, in the blocks {:.3} s", ph(0), ph(1));
    if wrong != 0 {
        std::process::exit(1);
    }
}
