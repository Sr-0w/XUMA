//! Range history (`XUMA_WATCH_RANGES=0xADDR+0xLEN,...`): every write and every mapping change
//! that touches one of the given title ranges, from startup, in the order they were seen. The
//! writers that report here:
//! * the title's side, before its bytes land (kernel reads, DirectStorage, the runtime's own
//!   copies: xuma-gpu-vk `title_write`, `title_write_pages`);
//! * the guards' notes of the title's stores (the renderer's `WRITTEN` batches);
//! * the renderer's GPU work into title memory (copies, labels, query resolves, unordered views);
//! * the ledger's mapping changes (an address shows a page, stops showing it, the page is freed),
//!   with the page, its generation and every address that shows it.
//!
//! Off (no variable), every hook is one relaxed atomic load. On, a note that misses every range
//! costs a scan of the ranges (at most [`RANGES`]); a hit takes a lock and keeps a line. Each range
//! keeps its first [`FIRST`] notes and its last [`LAST`] (the start of the story and its end), and
//! counts the ones between.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

/// Ranges watched at most.
pub const RANGES: usize = 16;
/// Notes kept per range: the first ones and the last ones.
pub const FIRST: usize = 512;
pub const LAST: usize = 3584;

/// 0: not read yet; 1: off; 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);
static WATCHED: std::sync::OnceLock<Vec<(u64, u64)>> = std::sync::OnceLock::new();
static SEQ: AtomicU64 = AtomicU64::new(0);
static LOGS: Mutex<Vec<Log>> = Mutex::new(Vec::new());

#[derive(Default)]
struct Log {
    first: Vec<String>,
    last: VecDeque<String>,
    between: u64,
}

impl Log {
    fn push(&mut self, line: String) {
        if self.first.len() < FIRST {
            self.first.push(line);
            return;
        }
        if self.last.len() == LAST {
            self.last.pop_front();
            self.between += 1;
        }
        self.last.push_back(line);
    }

    fn lines(&self) -> Vec<String> {
        let mut out = self.first.clone();
        if self.between > 0 {
            out.push(format!("... {} notes not kept ...", self.between));
        }
        out.extend(self.last.iter().cloned());
        out
    }
}

/// The ranges of `text`: `0xADDR+0xLEN` (or decimal) separated by commas, spaces or semicolons;
/// empty or malformed ones left out, at most [`RANGES`].
pub fn parse(text: &str) -> Vec<(u64, u64)> {
    let num = |s: &str| {
        let s = s.trim();
        match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(h) => u64::from_str_radix(h, 16).ok(),
            None => s.parse().ok(),
        }
    };
    text.split([',', ' ', ';'])
        .filter_map(|r| {
            let (a, n) = r.split_once('+')?;
            Some((num(a)?, num(n)?)).filter(|&(a, n)| n > 0 && a.checked_add(n).is_some())
        })
        .take(RANGES)
        .collect()
}

/// The indices of `ranges` that `[at, at + len)` overlaps (a zero length is one byte).
pub fn hits(ranges: &[(u64, u64)], at: u64, len: u64) -> impl Iterator<Item = usize> + '_ {
    let end = at.saturating_add(len.max(1));
    ranges.iter().enumerate().filter(move |(_, r)| at < r.0 + r.1 && r.0 < end).map(|(i, _)| i)
}

/// Whether ranges are watched (reads `XUMA_WATCH_RANGES` once).
#[inline]
pub fn on() -> bool {
    match STATE.load(Ordering::Relaxed) {
        2 => true,
        1 => false,
        _ => init(),
    }
}

#[cold]
fn init() -> bool {
    let r = WATCHED.get_or_init(|| std::env::var("XUMA_WATCH_RANGES").map(|v| parse(&v)).unwrap_or_default());
    if !r.is_empty() {
        let mut logs = LOGS.lock().unwrap_or_else(|e| e.into_inner());
        if logs.is_empty() {
            logs.resize_with(r.len(), Log::default);
        }
    }
    let on = !r.is_empty();
    STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    on
}

/// The watched ranges (empty when off).
pub fn ranges() -> &'static [(u64, u64)] {
    if on() { WATCHED.get().map_or(&[], Vec::as_slice) } else { &[] }
}

/// A write or a mapping change over `[at, at + len)`: `what` names its kind, `detail` says the
/// rest (asked only when a watched range is hit).
#[inline]
pub fn note(at: u64, len: u64, what: &str, detail: impl FnOnce() -> String) {
    if on() {
        note_on(at, len, what, detail);
    }
}

fn note_on(at: u64, len: u64, what: &str, detail: impl FnOnce() -> String) {
    let ranges = ranges();
    let mut hit = hits(ranges, at, len).peekable();
    if hit.peek().is_none() {
        return;
    }
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let line = format!("#{seq} {what} {at:#x}+{len:#x} {}", detail());
    let mut logs = LOGS.lock().unwrap_or_else(|e| e.into_inner());
    for i in hit {
        if let Some(l) = logs.get_mut(i) {
            l.push(line.clone());
        }
    }
}

/// The history of range `i`: its notes, oldest first.
pub fn history(i: usize) -> Vec<String> {
    LOGS.lock().unwrap_or_else(|e| e.into_inner()).get(i).map(Log::lines).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_parsed() {
        assert_eq!(parse("0xc88765230+0x10000, 4096+16;bad,0x10+0"), [(0xc8_8765_230, 0x10000), (4096, 16)]);
        assert!(parse("").is_empty());
        assert_eq!(parse(&"0x1000+0x10,".repeat(40)).len(), RANGES);
    }

    #[test]
    fn a_note_hits_the_ranges_it_overlaps() {
        let r = [(0x1000, 0x100), (0x2000, 0x10)];
        assert_eq!(hits(&r, 0x10f0, 0x20).collect::<Vec<_>>(), [0]);
        assert_eq!(hits(&r, 0x0, 0x3000).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(hits(&r, 0x1100, 0x10).count(), 0, "the end is outside");
        assert_eq!(hits(&r, 0x200f, 0).collect::<Vec<_>>(), [1], "a zero length is its byte");
    }

    #[test]
    fn a_log_keeps_its_first_and_last_notes() {
        let mut l = Log::default();
        for k in 0..FIRST + LAST + 10 {
            l.push(k.to_string());
        }
        let lines = l.lines();
        assert_eq!(lines.len(), FIRST + 1 + LAST);
        assert_eq!(lines[0], "0");
        assert_eq!(lines[FIRST], "... 10 notes not kept ...");
        assert_eq!(lines[FIRST + 1], (FIRST + 10).to_string());
        assert_eq!(lines.last().unwrap(), &(FIRST + LAST + 9).to_string());
    }
}
