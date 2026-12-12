//! `xuma`: the command-line front end.
//!
//! Every command reads the user's own files and writes only to stdout or to
//! the user's cache directory (outside the repository).

mod census;
mod inspect;
mod precompile;
mod run;
mod shader;
#[cfg(all(windows, feature = "diagnostics"))]
mod title_patch;

use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
#[command(
    name = "xuma",
    version,
    about = "Custom Software Runtime and proving ground for homebrew D3D12.X / RDNA2 workloads on Windows"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Summarise one PE image: headers, sections, imports, TLS, build id.
    Inspect {
        file: PathBuf,
        /// List every imported function.
        #[arg(long)]
        imports: bool,
        /// List every exported function.
        #[arg(long)]
        exports: bool,
    },
    /// Aggregate the imports of every PE image under the given paths and
    /// show which ones our runtime covers. Defaults to the configured
    /// target software and homebrew test-workload directories.
    Census {
        paths: Vec<PathBuf>,
        /// Do not count host pass-through as covered.
        #[arg(long)]
        strict: bool,
        /// List every missing `dll!function`, most used first.
        #[arg(long)]
        missing: bool,
    },
    /// List the `dll!export` pairs an import library describes.
    LibExports {
        lib: PathBuf,
        /// List every export, not just per-DLL counts.
        #[arg(long)]
        list: bool,
    },
    /// Find shader containers in files or directories (also inside engine
    /// archives, if uncompressed) and report their layout.
    ShaderInfo {
        paths: Vec<PathBuf>,
        /// Print one line per container found.
        #[arg(long)]
        verbose: bool,
        /// Also list the decoded native instructions (implies --verbose).
        #[arg(long)]
        disasm: bool,
        /// Write each container to `<dir>/containers/<stage>-<hash>.bin` (the shader store's
        /// naming: `vk-store seed <dir>` takes them in, so every shader of the game is translated
        /// before a run).
        #[arg(long)]
        export: Option<PathBuf>,
    },
    /// Compile every shader and pipeline of a title before running it (Vulkan backend), with the
    /// loading screen: what `run --execute` does first.
    Precompile {
        /// The title's folder (holds `shaders.rpf`).
        title_dir: PathBuf,
    },
    /// Prepare, map and bind a title executable; with --execute, run it.
    Run {
        exe: PathBuf,
        /// What unimplemented imports do when called.
        #[arg(long, value_enum, default_value_t = Unimplemented::Trap)]
        unimplemented: Unimplemented,
        /// Disable host pass-through (everything must be implemented by us).
        #[arg(long)]
        strict: bool,
        /// Actually start the title. Without it, stop after binding.
        #[arg(long)]
        execute: bool,
        /// The hardware profile exposed to the target binary (device type, memory).
        #[arg(long, value_enum, default_value_t = Console::SeriesX)]
        console: Console,
        /// Arguments for the title, after `--` (it reads the whole command
        /// line; a title that relaunches itself passes some).
        #[arg(last = true)]
        title_args: Vec<String>,
    },
    /// Show the resolved configuration and check it.
    Config,
}

#[derive(Clone, Copy, ValueEnum)]
enum Unimplemented {
    Trap,
    Zero,
}

#[derive(Clone, Copy, ValueEnum)]
enum Console {
    SeriesX,
    SeriesS,
}

/// The shader store's tool (greenfield/vkback/src/bin/vk-store.rs), run as `xuma vk-store <args>`.
#[cfg(feature = "vkback")]
#[path = "../../../greenfield/vkback/src/bin/vk-store.rs"]
#[allow(dead_code, clippy::all)]
mod vkstore;

fn main() -> Result<()> {
    // `xuma translate-dir|rect-gs ...`: the shader translator, as a child of the precompile and
    // of the renderer. Under whatever name this executable has.
    xuma_translate::dispatch();
    // The new render core (`XUMA_RENDER=1`) writes no title slot: its shaders read the title's
    // records and index the view-table entries themselves, which they do only when translated with
    // direct descriptors (`XUMA_DIRECT_DESC`, part of the translation keys). Without it every
    // descriptor they read is null: a black picture (xr2-xr4).
    let warm = std::env::args().nth(1).as_deref() == Some("xuma-warm");
    // Built without the legacy renderer (no `vkback` feature): the render core is the only
    // renderer, and every part that reads `XUMA_RENDER` (xuma-gpu-vk, the precompile) sees it so.
    // Asking for another renderer is refused, not ignored.
    if !cfg!(feature = "vkback") {
        if std::env::var_os("XUMA_RENDER").is_some_and(|v| v != "1") {
            eprintln!("xuma: ERROR XUMA_RENDER={:?}: this build has only the render core (built without the `vkback` feature)", std::env::var_os("XUMA_RENDER").unwrap_or_default());
            std::process::exit(2);
        }
        // SAFETY: the first thing the process does, before any other thread exists.
        unsafe { std::env::set_var("XUMA_RENDER", "1") };
    }
    if (warm || std::env::var_os("XUMA_RENDER").is_some_and(|v| v == "1")) && std::env::var_os("XUMA_DIRECT_DESC").is_none() {
        // SAFETY: the first thing the process does, before any other thread exists.
        unsafe { std::env::set_var("XUMA_DIRECT_DESC", "1") };
    }
    // `xuma xuma-warm`: the render core's pipeline cache warmed under this executable's name
    // (the AMD driver keys its cache by executable). Later `xuma warm`.
    // The loading screen's child does the work; a plain `xuma xuma-warm` shows the screen.
    if warm && std::env::var_os("XUMA_WARM_CHILD").is_none() {
        match precompile::xuma_warm_gui() {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("xuma-warm: {e}");
                std::process::exit(1);
            }
        }
    }
    if warm {
        match vkback_bridge::xuma_warm() {
            Ok(()) => std::process::exit(0),
            Err(e) => {
                eprintln!("xuma-warm: {e}");
                std::process::exit(1);
            }
        }
    }
    // `xuma contract`: the shader contract of this executable, checked, without a run.
    if std::env::args().nth(1).as_deref() == Some("contract") {
        std::process::exit(match precompile::contract() {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("{e:#}");
                1
            }
        });
    }
    // `xuma vk-store ...`: the store's tool under this executable's name (precompile.rs).
    if std::env::args().nth(1).as_deref() == Some("vk-store") {
        let args: Vec<String> = std::env::args().skip(2).collect();
        #[cfg(feature = "vkback")]
        vkstore::run(args);
        #[cfg(not(feature = "vkback"))]
        xuma_shaderstore::cli::run(args);
        std::process::exit(0);
    }
    xuma_core::logging::init("info");
    // The audio recorder `run` starts for `XUMA_AUDIO_CAPTURE`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if xuma_hle::modules::audio::capture::child() {
        return Ok(());
    }
    let cli = Cli::parse();
    match cli.command {
        Command::Inspect {
            file,
            imports,
            exports,
        } => inspect::run(&file, imports, exports),
        Command::Census {
            paths,
            strict,
            missing,
        } => census::run(paths, strict, missing),
        Command::LibExports { lib, list } => inspect::lib_exports(&lib, list),
        Command::Precompile { title_dir } => {
            let cfg = xuma_core::Config::load()?;
            xuma_hle::modules::vk_hle::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?);
            precompile::run(&title_dir)
        }
        Command::ShaderInfo {
            paths,
            verbose,
            disasm,
            export,
        } => shader::run(paths, verbose || disasm, disasm, export),
        Command::Run {
            exe,
            unimplemented,
            strict,
            execute,
            console,
            title_args,
        } => run::run(&exe, unimplemented, strict, execute, console, &title_args),
        Command::Config => show_config(),
    }
}

/// `MIN-MAX` lanes per wave, or one size `N`.
fn parse_lanes(s: &str) -> Result<(u32, u32), String> {
    let (a, b) = s.split_once('-').unwrap_or((s, s));
    let n = |x: &str| {
        x.trim()
            .parse::<u32>()
            .ok()
            .filter(|n| n.is_power_of_two() && (4..=128).contains(n))
            .ok_or_else(|| format!("{x:?} is not a wave size (4 to 128, a power of two)"))
    };
    let (a, b) = (n(a)?, n(b)?);
    if a > b {
        return Err(format!("{a} is more than {b}"));
    }
    Ok((a, b))
}

fn show_config() -> Result<()> {
    let cfg = xuma_core::Config::load()?;
    let status = |p: &Option<PathBuf>| match p {
        Some(p) if p.exists() => format!("{}", p.display()),
        Some(p) => format!("{}  (does not exist)", p.display()),
        None => "(not set)".to_owned(),
    };
    println!(
        "config file : {}",
        cfg.source
            .as_ref()
            .map_or("(none)".into(), |p| p.display().to_string())
    );
    println!("game_dir    : {}", status(&cfg.game_dir));
    println!("cache_dir   : {}", cfg.cache_dir.display());
    println!("data_dir    : {}", cfg.data_dir.display());
    for t in &cfg.test_titles {
        println!("test_title  : {}", status(&Some(t.clone())));
    }
    for p in cfg
        .game_dir
        .iter()
        .chain(&cfg.test_titles)
        .chain([&cfg.cache_dir, &cfg.data_dir])
    {
        if let Err(e) = xuma_core::ensure_outside_repo(p) {
            println!("POLICY VIOLATION: {e}");
        }
    }
    Ok(())
}

/// Paths given on the command line, or the configured target software + test workloads.
pub(crate) fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    if !paths.is_empty() {
        return Ok(paths);
    }
    let cfg = xuma_core::Config::load()?;
    let all: Vec<PathBuf> = cfg.game_dir.into_iter().chain(cfg.test_titles).collect();
    anyhow::ensure!(
        !all.is_empty(),
        "no paths given and none configured (see xuma.example.toml)"
    );
    Ok(all)
}
