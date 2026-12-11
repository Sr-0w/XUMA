//! The control channel (`XUMA_DEBUG_DIR/ctl`): a CLI or a script writes command lines there during
//! a run; the renderer polls at each Present ([`Control::poll`]), applies them and appends the
//! outcome to `log`. Categories are applied here; renderer commands (`capture`, `viz`, `select`)
//! are handed back.

use std::path::PathBuf;
use std::time::SystemTime;

/// A command for the renderer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// A capture of the next frame, with an optional label.
    Capture(String),
    /// Dump the ring now.
    Ring,
    /// Anything else (a later tool's), passed through as written.
    Other(String),
}

pub struct Control {
    dir: PathBuf,
    seen: Option<SystemTime>,
    done: usize,
}

impl Control {
    /// The channel under `XUMA_DEBUG_DIR`, if set.
    pub fn from_env() -> Option<Control> {
        let dir = crate::dir()?;
        let _ = std::fs::create_dir_all(&dir);
        Some(Control { dir, seen: None, done: 0 })
    }

    pub fn dir(&self) -> &std::path::Path {
        &self.dir
    }

    /// The new lines of `ctl` since the last poll: category switches applied, the rest returned.
    pub fn poll(&mut self) -> Vec<Command> {
        let path = self.dir.join("ctl");
        let Ok(meta) = std::fs::metadata(&path) else { return Vec::new() };
        let m = meta.modified().ok();
        if m.is_some() && m == self.seen {
            return Vec::new();
        }
        self.seen = m;
        let Ok(text) = std::fs::read_to_string(&path) else { return Vec::new() };
        let lines: Vec<&str> = text.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
        // A file rewritten shorter: start over.
        if lines.len() < self.done {
            self.done = 0;
        }
        let mut out = Vec::new();
        for line in &lines[self.done..] {
            let mut w = line.split_whitespace();
            let cmd = w.next().unwrap_or("");
            let arg = w.collect::<Vec<_>>().join(" ");
            let outcome = match cmd {
                "on" | "off" => match crate::Cat::from_name(&arg) {
                    Some(c) => {
                        crate::enable(c, cmd == "on");
                        format!("{cmd} {arg}: done")
                    }
                    None => format!("{cmd} {arg}: no such category"),
                },
                "capture" => {
                    out.push(Command::Capture(arg.clone()));
                    format!("capture {arg}: asked")
                }
                "ring" => {
                    out.push(Command::Ring);
                    "ring: asked".to_owned()
                }
                _ => {
                    out.push(Command::Other(line.to_string()));
                    format!("{line}: passed on")
                }
            };
            self.log(&outcome);
        }
        self.done = lines.len();
        out
    }

    /// Appends a line to `log`.
    pub fn log(&self, line: &str) {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(self.dir.join("log")) {
            let _ = writeln!(f, "{line}");
        }
    }
}
