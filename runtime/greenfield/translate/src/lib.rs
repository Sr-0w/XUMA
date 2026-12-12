//! The shader translator as part of the runtime's executable, and the contract that ties what it
//! makes to what reads it.
//!
//! **Why one executable.** The translator used to be a tool of its own (`translate-dir.exe`), built
//! apart from the runtime. A day of runs (2026-12-11, xr30-xr63) rendered with shaders of a
//! translator the sources no longer described, and nothing said so. It now runs as
//! `<this executable> translate-dir ...` ([`dispatch`], [`command`]): the translator that makes the
//! host's shaders is the one linked into the runtime, whatever the executable is called.
//!
//! **The contract** ([`contract`]) names everything a stored shader depends on, with versions and
//! fingerprints of the sources: the store is named by it, carries it and is checked against it, and
//! what does not match is set aside or refuses the start.

pub mod contract;
pub mod run;

use std::process::Command;

/// The subcommands this crate answers.
const TRANSLATE: &str = "translate-dir";
const RECT: &str = "rect-gs";

/// Runs the subcommand when the process was started as one (the first thing `main` does), and
/// exits. Returns when it was not.
pub fn dispatch() {
    let mut args = std::env::args().skip(1);
    let code = match args.next().as_deref() {
        Some(TRANSLATE) => run::translate_dir(args.collect()),
        Some(RECT) => run::rect_gs(args.collect()),
        _ => return,
    };
    std::process::exit(code);
}

/// `translate-dir` of this executable, to run as a child: a process of its own because the
/// translator's host settings are per process, and the runtime translates with others.
pub fn translator() -> std::io::Result<Command> {
    command(TRANSLATE)
}

/// `rect-gs` of this executable.
pub fn rect_tool() -> std::io::Result<Command> {
    command(RECT)
}

fn command(sub: &str) -> std::io::Result<Command> {
    let mut c = Command::new(std::env::current_exe()?);
    c.arg(sub);
    Ok(c)
}
