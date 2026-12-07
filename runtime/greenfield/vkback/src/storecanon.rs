//! `vk-store canon`: the shader store's states in their canonical form (`frame::gfx::canonical`),
//! and its pipelines keyed by them, merged where they become one.
//!
//! Why: the graphics-state blobs were stored as the title's memory had them, padding included; a
//! state the title made again in another run had other padding bytes, so another hash, and its
//! pipelines were recorded again: 24,268 states that were 1,533, and 1,225,501 pipelines that were
//! 88,579 (2026-12-07), each one a driver compile of the bake. New blobs are canonical at their
//! entry (`live.rs`); this rewrites what is stored. Run when no run writes the store.

use crate::shaderstore::{hash16, hex, Entry};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// What `canon` found and did.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Canon {
    pub states_before: usize,
    pub states_after: usize,
    pub pipelines_before: usize,
    pub pipelines_after: usize,
    /// Pipeline lines that did not parse: kept as they are.
    pub unparsed: usize,
}

/// Rewrites `source.sqlite` at `path` (`dry_run`: counts only, nothing written), in one transaction.
pub fn canon(path: &Path, dry_run: bool) -> Result<Canon, String> {
    let mut db = rusqlite::Connection::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    db.busy_timeout(std::time::Duration::from_secs(30)).map_err(|e| e.to_string())?;
    let tx = db.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate).map_err(|e| e.to_string())?;
    let mut out = Canon::default();
    // Each state's canonical blob and hash.
    let mut renamed: HashMap<String, String> = HashMap::new();
    let mut states: HashMap<String, Vec<u8>> = HashMap::new();
    {
        let mut q = tx.prepare("SELECT hash, blob FROM states").map_err(|e| e.to_string())?;
        let rows = q.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Vec<u8>>(1)?))).map_err(|e| e.to_string())?;
        for row in rows {
            let (h, blob) = row.map_err(|e| e.to_string())?;
            out.states_before += 1;
            let c = frame::gfx::canonical(&blob);
            let nh = hex(&hash16(&c));
            renamed.insert(h, nh.clone());
            states.entry(nh).or_insert(c);
        }
    }
    out.states_after = states.len();
    // Each pipeline keyed by its canonical state (a state the table does not hold keeps its name).
    let mut pipelines: Vec<([u8; 16], String)> = Vec::new();
    let mut seen: HashSet<[u8; 16]> = HashSet::new();
    let mut kept: Vec<(Vec<u8>, String)> = Vec::new();
    {
        let mut q = tx.prepare("SELECT key, line FROM pipelines").map_err(|e| e.to_string())?;
        let rows = q.query_map([], |r| Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, String>(1)?))).map_err(|e| e.to_string())?;
        for row in rows {
            let (key, line) = row.map_err(|e| e.to_string())?;
            out.pipelines_before += 1;
            let Some(mut e) = Entry::parse(&line) else {
                out.unparsed += 1;
                kept.push((key, line));
                continue;
            };
            if let Some(s) = e.state.as_ref().and_then(|s| renamed.get(s)) {
                e.state = Some(s.clone());
            }
            let k = e.key();
            if seen.insert(k) {
                pipelines.push((k, e.line()));
            }
        }
    }
    out.pipelines_after = pipelines.len() + kept.len();
    if dry_run {
        return Ok(out);
    }
    let run = |sql: &str| tx.execute(sql, []).map_err(|e| e.to_string());
    run("DELETE FROM states")?;
    run("DELETE FROM pipelines")?;
    {
        let mut s = tx.prepare("INSERT INTO states (hash, blob) VALUES (?1, ?2)").map_err(|e| e.to_string())?;
        for (h, b) in &states {
            s.execute(rusqlite::params![h, b]).map_err(|e| e.to_string())?;
        }
        let mut p = tx.prepare("INSERT OR IGNORE INTO pipelines (key, line) VALUES (?1, ?2)").map_err(|e| e.to_string())?;
        for (k, l) in &pipelines {
            p.execute(rusqlite::params![k.as_slice(), l]).map_err(|e| e.to_string())?;
        }
        for (k, l) in &kept {
            p.execute(rusqlite::params![k, l]).map_err(|e| e.to_string())?;
        }
    }
    tx.commit().map_err(|e| e.to_string())?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A store whose two states differ only in bytes that carry no state becomes one state, and
    /// the two pipelines naming them one pipeline; a state that differs in a meaningful byte stays
    /// apart; a second pass changes nothing.
    #[test]
    fn states_that_differ_only_in_padding_become_one_with_their_pipelines() {
        let dir = std::env::temp_dir().join(format!("xuma-canon-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("source.sqlite");
        let _ = std::fs::remove_file(&path);
        let db = rusqlite::Connection::open(&path).unwrap();
        db.execute_batch("CREATE TABLE states (hash TEXT NOT NULL PRIMARY KEY, blob BLOB NOT NULL); CREATE TABLE pipelines (key BLOB NOT NULL PRIMARY KEY, line TEXT NOT NULL);").unwrap();
        // A blob long enough: blend (328) + sample mask + rasterizer + depth-stencil + more.
        let mut a = vec![0u8; 600];
        a[4] = 1; // independent blending on
        let mut b = a.clone();
        b[8 + 37] = 0x55; // padding after target 0's write mask
        let mut m = a.clone();
        m[8 + 36] = 0x0f; // a write mask: meaningful
        let vs = "00112233445566778899aabbccddeeff";
        let add = |blob: &[u8]| {
            let h = hex(&hash16(blob));
            db.execute("INSERT INTO states (hash, blob) VALUES (?1, ?2)", rusqlite::params![h, blob]).unwrap();
            let e = Entry { shaders: vec![("vertex".into(), vs.into())], state: Some(h) };
            db.execute("INSERT INTO pipelines (key, line) VALUES (?1, ?2)", rusqlite::params![e.key().as_slice(), e.line()]).unwrap();
        };
        add(&a);
        add(&b);
        add(&m);
        drop(db);
        let dry = canon(&path, true).unwrap();
        assert_eq!((dry.states_before, dry.states_after, dry.pipelines_before, dry.pipelines_after), (3, 2, 3, 2));
        let done = canon(&path, false).unwrap();
        assert_eq!(done, dry);
        let again = canon(&path, false).unwrap();
        assert_eq!((again.states_before, again.states_after, again.pipelines_before, again.pipelines_after), (2, 2, 2, 2));
        // Every stored pipeline names a stored state.
        let db = rusqlite::Connection::open(&path).unwrap();
        let lines: Vec<String> = db.prepare("SELECT line FROM pipelines").unwrap().query_map([], |r| r.get(0)).unwrap().map(Result::unwrap).collect();
        for l in lines {
            let s = Entry::parse(&l).unwrap().state.unwrap();
            let n: i64 = db.query_row("SELECT count(*) FROM states WHERE hash = ?1", [s], |r| r.get(0)).unwrap();
            assert_eq!(n, 1);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
