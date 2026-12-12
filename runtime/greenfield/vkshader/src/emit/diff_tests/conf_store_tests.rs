//! Tools of the conformance suite that read a store of title programs (the local shader store,
//! read-only): which console instructions the corpus covers of those the store's programs have,
//! and what a change of the translator does to the store's translations. Ignored tests: run by
//! name with `--ignored`.

use std::path::PathBuf;

use super::conf_tests::{Tools, container, corpus, opcodes, tools};
use crate::emit::translate;

/// A tool: the console instructions of a store of title programs (`XUMA_CENSUS_STORE`, else the
/// local shader store, opened read-only) against those of the corpus's fixtures: per instruction
/// name, how many the store has in how many containers, and how many cases of the corpus have it.
/// Written as a TSV to `XUMA_CONF_CENSUS`; the summary on stderr.
#[test]
#[ignore = "a tool: reads the local shader store"]
fn the_corpus_against_a_store() {
    use std::collections::BTreeMap;
    let dir = std::env::var_os("XUMA_CENSUS_STORE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join(".local/share/boxon/shader-store")))
        .expect("a store");
    // name -> (instructions, containers)
    let mut store: BTreeMap<&'static str, (usize, usize)> = BTreeMap::new();
    let mut containers = 0usize;
    vkback::shaderdb::with_readonly(&dir.join("source.sqlite"), vkback::shaderdb::Kind::Source, |db| {
        for (stage, hash, _) in db.containers()? {
            let Some(bytes) = db.container(&stage, &hash)? else { continue };
            containers += 1;
            let mut here: BTreeMap<&'static str, usize> = BTreeMap::new();
            let progs = crate::Container::parse(&bytes).ok().and_then(|c| c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC)).map(|p| crate::native_programs(p.data)));
            for p in progs.into_iter().flatten().flatten() {
                for name in crate::gfx10::decode(&p.code).into_iter().flatten().filter_map(|i| i.name()) {
                    *here.entry(name).or_default() += 1;
                }
            }
            for (name, n) in here {
                let e = store.entry(name).or_default();
                e.0 += n;
                e.1 += 1;
            }
        }
        Ok(())
    })
    .expect("the store's source database");
    let t = Tools { console: None, pc: None, fixtures: tools().fixtures };
    let mut corpus_ops: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (family, cases) in corpus() {
        for case in &cases {
            if let Ok(c) = container(&t, &family, case, "console") {
                for name in opcodes(&c).0 {
                    *corpus_ops.entry(name).or_default() += 1;
                }
            }
        }
    }
    // What the crate's other tests lowered (hand-written console programs), from a run of them
    // with `XUMA_CONF_SEEN=<file>`: counted as covered too, apart.
    let tests: std::collections::BTreeSet<String> =
        std::env::var_os("XUMA_CONF_SEEN").and_then(|p| std::fs::read_to_string(p).ok()).map(|t| t.lines().map(str::to_owned).collect()).unwrap_or_default();
    if !tests.is_empty() {
        let either = |n: &str| corpus_ops.contains_key(n) || tests.contains(n);
        let all: usize = store.values().map(|v| v.0).sum();
        let both: usize = store.iter().filter(|(n, _)| either(n)).map(|(_, v)| v.0).sum();
        eprintln!(
            "with the hand-written tests ({} names): {} of the store's {} names, {:.2}% of its instructions",
            tests.len(),
            store.keys().filter(|n| either(n)).count(),
            store.len(),
            100.0 * both as f64 / all.max(1) as f64
        );
        for (n, v) in store.iter().filter(|(n, _)| !either(n)).filter(|(_, v)| v.0 >= 1000) {
            eprintln!("in neither: {n} ({} instructions, {} containers)", v.0, v.1);
        }
    }
    let total: usize = store.values().map(|v| v.0).sum();
    let covered: usize = store.iter().filter(|(n, _)| corpus_ops.contains_key(*n)).map(|(_, v)| v.0).sum();
    let names = store.keys().filter(|n| corpus_ops.contains_key(*n)).count();
    eprintln!("{containers} containers, {} instruction names, {total} instructions; the corpus has {names} of the names, {:.2}% of the instructions; {} names of the corpus are not in the store", store.len(), 100.0 * covered as f64 / total.max(1) as f64, corpus_ops.keys().filter(|n| !store.contains_key(*n)).count());
    let mut rows: Vec<(&str, usize, usize, usize)> = store.iter().map(|(n, v)| (*n, v.0, v.1, corpus_ops.get(n).copied().unwrap_or(0))).collect();
    rows.extend(corpus_ops.iter().filter(|(n, _)| !store.contains_key(*n)).map(|(n, c)| (*n, 0, 0, *c)));
    rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    if let Some(path) = std::env::var_os("XUMA_CONF_CENSUS") {
        let mut out = String::from("instruction\tin the store\tcontainers\tcases of the corpus\n");
        for (n, i, c, k) in &rows {
            out.push_str(&format!("{n}\t{i}\t{c}\t{k}\n"));
        }
        std::fs::write(path, out).expect("the census file");
    }
    for (n, i, c, _) in rows.iter().filter(|r| r.3 == 0).take(40) {
        eprintln!("not in the corpus: {n} ({i} instructions, {c} containers)");
    }
}

/// A tool: every program of a store (`XUMA_CENSUS_STORE`, else the local shader store, opened
/// read-only) translated with vkback's host conventions, one line per container in
/// `XUMA_CONF_TRANSLATIONS` (stage, container hash, then a hash of the translated DXIL and its
/// size, or the refusal). Two such files, of two builds of the translator, compared line by line
/// say which translations a change touched and by how much (`diff`, or the summary of
/// `the_translations_of_two_builds_compared`). `XUMA_CONF_THREADS` (default 4) threads, two while
/// the file `XUMA_CONF_LOCK` names exists.
#[test]
#[ignore = "a tool: reads the local shader store and translates all of it"]
fn the_store_translated() {
    let dir = std::env::var_os("XUMA_CENSUS_STORE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("USERPROFILE").map(|h| PathBuf::from(h).join(".local/share/boxon/shader-store")))
        .expect("a store");
    let out = PathBuf::from(std::env::var_os("XUMA_CONF_TRANSLATIONS").expect("XUMA_CONF_TRANSLATIONS"));
    let mut all: Vec<(String, String, Vec<u8>)> = Vec::new();
    vkback::shaderdb::with_readonly(&dir.join("source.sqlite"), vkback::shaderdb::Kind::Source, |db| {
        for (stage, hash, _) in db.containers()? {
            if let Some(bytes) = db.container(&stage, &hash)? {
                all.push((stage.to_string(), hash.to_string(), bytes));
            }
        }
        Ok(())
    })
    .expect("the store's source database");
    let threads: usize = std::env::var("XUMA_CONF_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let lines = std::sync::Mutex::new(Vec::with_capacity(all.len()));
    std::thread::scope(|scope| {
        for t in 0..threads {
            let (next, lines, all) = (&next, &lines, &all);
            scope.spawn(move || loop {
                // While the file `XUMA_CONF_LOCK` names exists (a game run on this machine) two
                // threads go on, the others wait.
                while t >= 2 && std::env::var_os("XUMA_CONF_LOCK").is_some_and(|l| std::path::Path::new(&l).exists()) {
                    std::thread::sleep(std::time::Duration::from_secs(2));
                }
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some((stage, hash, bytes)) = all.get(i) else { break };
                let r = std::panic::catch_unwind(|| crate::emit::lower::with_vkback_host(|| translate(bytes)));
                let line = match r {
                    Ok(Ok(t)) => format!("{stage}\t{hash}\t{}\t{}", &blake3::hash(&t.dxil).to_hex()[..16], t.dxil.len()),
                    Ok(Err(e)) => format!("{stage}\t{hash}\tREFUSED\t{e}"),
                    Err(_) => format!("{stage}\t{hash}\tPANIC\t"),
                };
                lines.lock().unwrap().push(line);
            });
        }
    });
    let mut lines = lines.into_inner().unwrap();
    lines.sort();
    let refused = lines.iter().filter(|l| l.contains("\tREFUSED\t") || l.contains("\tPANIC\t")).count();
    eprintln!("{} containers, {refused} not translated", lines.len());
    std::fs::write(out, lines.join("\n") + "\n").expect("the translations file");
}

/// A tool: two files of [`the_store_translated`] (`XUMA_CONF_BEFORE`, `XUMA_CONF_AFTER`) compared:
/// how many translations are the same, changed (and their sizes' sum before and after), newly
/// translated or newly refused.
#[test]
#[ignore = "a tool: compares two translation lists"]
fn the_translations_of_two_builds_compared() {
    let read = |var: &str| -> std::collections::BTreeMap<String, (String, String)> {
        let text = std::fs::read_to_string(std::env::var_os(var).unwrap_or_else(|| panic!("{var}"))).expect("a translations file");
        text.lines().filter_map(|l| {
            let mut c = l.split('\t');
            Some((format!("{}-{}", c.next()?, c.next()?), (c.next()?.to_owned(), c.next().unwrap_or_default().to_owned())))
        }).collect()
    };
    let (before, after) = (read("XUMA_CONF_BEFORE"), read("XUMA_CONF_AFTER"));
    let (mut same, mut changed, mut gained, mut lost, mut b0, mut b1) = (0, 0, 0, 0, 0u64, 0u64);
    let bad = |h: &str| h == "REFUSED" || h == "PANIC";
    let mut examples = Vec::new();
    for (k, (h0, x0)) in &before {
        let Some((h1, x1)) = after.get(k) else { continue };
        match (bad(h0), bad(h1)) {
            (true, false) => gained += 1,
            (false, true) => {
                lost += 1;
                examples.push(format!("{k}: now {x1}"));
            }
            (false, false) if h0 != h1 => {
                changed += 1;
                b0 += x0.parse::<u64>().unwrap_or(0);
                b1 += x1.parse::<u64>().unwrap_or(0);
            }
            _ => same += 1,
        }
    }
    eprintln!("{same} the same, {changed} changed ({b0} bytes of DXIL before, {b1} after), {gained} newly translated, {lost} newly refused");
    for e in examples.iter().take(20) {
        eprintln!("  {e}");
    }
    assert_eq!(lost, 0, "translations lost");
}
