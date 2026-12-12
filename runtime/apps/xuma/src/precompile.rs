//! Shaders and pipelines compiled before the title starts, with a loading screen (lead
//! 2026-12-04: "précompile les shaders plutôt que de les compiler as we go", a shader loading
//! screen that shows how far it is, fullscreen with `XUMA_FULLSCREEN=1` like the game).
//!
//! Before the title's code runs (so nothing of the title waits, no watchdog runs), in order:
//! 1. **The game's shaders.** Every console shader container in the title's `shaders.rpf` (all
//!    of them: 26,503 on 2026-12-04, where runs had met 19,112) is written to
//!    `<store>/rpf-containers/containers/<stage>-<hash>.bin` and seeded into the shader store
//!    (`vk-store seed`), once per archive (its size and time in `source.txt`).
//! 2. **The PE side's translations** (console code to DXIL with the console resources it reads,
//!    `xuma-gpu-vk` `shader_cache`): each container, from the cache when it is there. Not in
//!    render mode (`XUMA_RENDER=1`), where nothing on the title side reads them.
//! 3. **The renderer's translations** (DXIL to SPIR-V, `vk-store warm`: translate-dir, then
//!    dxil-probe, into the translator key's database).
//! 4. **Pipelines** (`vk-store bake-pipelines`: every pipeline the store recorded, which is every
//!    pipeline the title created in an earlier run, compiled by the driver into vkback's
//!    `VkPipelineCache` on the run's own device setup).
//!
//! A missing tool stops the run loudly (Native Only: no silent fallback to compiling in game).
//! `XUMA_PRECOMPILE=0` skips it all (a debugging switch, not a mode).

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use anyhow::{Context, Result, bail};

/// One step of the loading screen: its name, what it is doing, done of total.
#[derive(Clone, Default)]
struct Step {
    name: &'static str,
    note: String,
    done: usize,
    total: usize,
    finished: bool,
}

static STEPS: Mutex<Vec<Step>> = Mutex::new(Vec::new());
static CLOSED: AtomicBool = AtomicBool::new(false);
/// The steps are done: the screen goes at the title's first Present (or after `LINGER`).
static DONE: AtomicBool = AtomicBool::new(false);
/// How long the screen waits for the title's first Present once the steps are done.
const LINGER: std::time::Duration = std::time::Duration::from_secs(180);

fn set(i: usize, f: impl FnOnce(&mut Step)) {
    let mut s = STEPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(st) = s.get_mut(i) {
        f(st);
    }
}

/// The shader store's folder (vkback `shaderstore::dir`'s default; `VKB_SHADER_STORE`).
fn store_dir() -> Result<PathBuf> {
    if let Some(d) = std::env::var_os("VKB_SHADER_STORE").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(d));
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).context("precompile: no home folder for the shader store")?;
    Ok(PathBuf::from(home).join(".local").join("share").join("xuma").join("shader-store"))
}

/// A tool of its own (`dxil-probe`; the others are this executable): beside xuma.exe, then where the
/// live renderer looks (`~/.local/share/xuma/vkback`).
fn tool(name: &str) -> Result<PathBuf> {
    let bin = format!("{name}{}", std::env::consts::EXE_SUFFIX);
    let mut dirs = vec![];
    if let Some(d) = std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf)) {
        dirs.push(d);
    }
    if let Some(h) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        dirs.push(PathBuf::from(h).join(".local").join("share").join("xuma").join("vkback"));
    }
    dirs.iter().map(|d| d.join(&bin)).find(|p| p.is_file()).with_context(|| format!("precompile: {bin} not found (looked in {dirs:?}); the run stops rather than compile shaders in game"))
}

/// The run renders with the new core (`XUMA_RENDER=1`; always set in a build without `vkback`,
/// main.rs): its pipelines are warmed instead of vkback's (whose layouts it does not use).
fn xuma_render() -> bool {
    std::env::var_os("XUMA_RENDER").is_some_and(|v| v == "1")
}

/// `xuma xuma-warm` (later `xuma warm`) with the loading screen: the render core's pipeline cache
/// warmed by a child `xuma xuma-warm` (this executable's name: the driver keys its cache by it),
/// its progress on the screen.
pub fn xuma_warm_gui() -> Result<()> {
    let t0 = Instant::now();
    *STEPS.lock().unwrap() = vec![Step { name: "Render core pipelines (xuma-render cache)", ..Default::default() }];
    #[cfg(windows)]
    let ui = std::thread::Builder::new().name("precompile-ui".into()).spawn(ui::window)?;
    let r = warm_child(0, true);
    #[cfg(windows)]
    {
        CLOSED.store(true, Relaxed);
        let _ = ui.join();
    }
    let summary = r?;
    println!("xuma-warm      {summary}");
    println!("xuma-warm      done in {:.1} s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// Runs `xuma xuma-warm` as a child (`XUMA_WARM_CHILD=1`), its progress on step `ui`; `force`
/// warms even when the marker says the cache is current.
fn warm_child(ui: usize, force: bool) -> Result<String> {
    use std::io::BufRead;
    if !force && vkback_bridge::xuma_warm_current() {
        set(ui, |s| {
            s.done = 1;
            s.total = 1;
            s.finished = true;
            s.note = "already in the cache".into();
        });
        return Ok("render core pipelines already in the cache".into());
    }
    set(ui, |s| s.note = "opening the Vulkan device".into());
    let mut child = std::process::Command::new(std::env::current_exe()?)
        .arg("xuma-warm")
        .env("XUMA_WARM_CHILD", "1")
        .env("XUMA_WARM_PROGRESS", "1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    let stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let err_reader = std::thread::spawn(move || {
        let mut b = Vec::new();
        let _ = std::io::Read::read_to_end(&mut stderr, &mut b);
        b
    });
    let mut summary = String::new();
    for line in std::io::BufReader::new(stdout).lines().map_while(Result::ok) {
        let w: Vec<&str> = line.split_whitespace().collect();
        if let ["progress", _, done, total] = w[..] {
            let (done, total) = (done.parse().unwrap_or(0), total.parse().unwrap_or(0));
            set(ui, |s| {
                s.done = done;
                s.total = total;
                s.note = "compiling into the render core's pipeline cache".into();
            });
        } else if line.starts_with("xuma-warm: done") || line.starts_with("xuma-warm: cache part") || line.starts_with("xuma-warm: timeline") {
            if !summary.is_empty() {
                summary.push_str("\n");
            }
            summary.push_str(&line);
        }
    }
    let status = child.wait()?;
    let err = err_reader.join().unwrap_or_default();
    if !status.success() {
        bail!("xuma-warm failed: {}", String::from_utf8_lossy(&err).lines().filter(|l| !l.contains("umem: window")).last().unwrap_or(""));
    }
    set(ui, |s| {
        s.done = s.total.max(1);
        s.total = s.total.max(1);
        s.finished = true;
        s.note = "all compiled".into();
    });
    Ok(summary)
}

/// Runs the four steps with the loading screen up. Returns once everything is compiled.
pub fn run(title_dir: &Path) -> Result<()> {
    if std::env::var_os("XUMA_PRECOMPILE").is_some_and(|v| v == "0") {
        println!("precompile     skipped (XUMA_PRECOMPILE=0)");
        return Ok(());
    }
    let t0 = Instant::now();
    *STEPS.lock().unwrap() = vec![
        Step { name: "Extracting the game's shaders", ..Default::default() },
        Step { name: "Title interface (console code → DXIL)", ..Default::default() },
        Step { name: "Host shaders (DXIL → SPIR-V)", ..Default::default() },
        Step { name: if xuma_render() { "Render core pipelines (xuma-render cache)" } else { "Pipelines (driver compile)" }, ..Default::default() },
    ];
    #[cfg(windows)]
    let ui = std::thread::Builder::new().name("precompile-ui".into()).spawn(ui::window)?;
    let r = steps(title_dir);
    // The loading screen stays up over the title's start (`ui::window` closes it at the title's first
    // Present, or after LINGER): no desktop between the two. A failed precompile closes it now.
    #[cfg(windows)]
    if r.is_err() {
        CLOSED.store(true, Relaxed);
        let _ = ui.join();
    } else {
        DONE.store(true, Relaxed);
        drop(ui);
    }
    r?;
    println!("precompile     done in {:.1} s", t0.elapsed().as_secs_f64());
    Ok(())
}

/// What the shaders of a run are made by and read with, checked and printed before any work: a
/// part that is not this runtime's stops the run here, named with what to rebuild. The converter.
fn contract_parts() -> Result<PathBuf> {
    let probe = tool("dxil-probe")?;
    println!("precompile     runtime {} (sources {})", env!("XUMA_COMMIT"), env!("XUMA_SOURCES"));
    let contract = xuma_shaderstore::shader::store_contract(&probe).map_err(|e| anyhow::anyhow!("precompile: shader contract: {e}"))?;
    for (n, v) in contract.rows() {
        println!("precompile     shader contract {}: {n} = {v}", contract.key());
    }
    #[cfg(feature = "vkback")]
    {
        let (version, source) = xuma_gpu_vk::shader_cache::translator();
        println!("precompile     title side shader cache: translator version {version}, source {}", &source[..16]);
    }
    Ok(probe)
}

/// `xuma contract`: [`contract_parts`], then whether the render core finds its translations and
/// its pipeline cache under it.
pub fn contract() -> Result<()> {
    contract_parts()?;
    match vkback_bridge::xuma_translations() {
        Ok((_, db, _)) => println!("precompile     translations {}: of this contract; pipeline cache {}", db.display(), if vkback_bridge::xuma_warm_current() { "current" } else { "to be warmed" }),
        Err(e) => println!("precompile     translations to be made: {e}"),
    }
    Ok(())
}

/// How containers are taken out of the archive (`crate::shader::sources`, `export_container`):
/// raised when that changes, so the archive is read again.
const EXTRACTION: u32 = 2;

fn steps(title_dir: &Path) -> Result<()> {
    let store = store_dir()?;
    // The store's tool runs as this executable (`xuma vk-store`): the AMD driver keys pipeline
    // cache entries by the executable's name, so the bake must be xuma.exe's to serve the run.
    let me = std::env::current_exe()?;
    let probe = contract_parts()?;
    let export = store.join("rpf-containers");

    // 1. The game's shaders into the store, once per archive.
    let rpf = title_dir.join("shaders.rpf");
    if rpf.is_file() {
        let meta = std::fs::metadata(&rpf)?;
        let stamp = format!("{} {:?} v{EXTRACTION}", meta.len(), meta.modified().ok());
        let marker = export.join("source.txt");
        if std::fs::read_to_string(&marker).ok().as_deref() != Some(stamp.as_str()) {
            set(0, |s| s.note = "reading shaders.rpf".into());
            let data = std::fs::read(&rpf).with_context(|| format!("reading {}", rpf.display()))?;
            let dir = export.join("containers");
            std::fs::create_dir_all(&dir)?;
            let sources = crate::shader::sources(&data);
            set(0, |s| {
                s.total = sources.len();
                s.note = "extracting containers".into();
            });
            for (i, src) in sources.iter().enumerate() {
                if let Some(bytes) = src.bytes()
                    && let Ok(c) = xuma_vkshader::Container::parse(&bytes)
                {
                    crate::shader::export_container(&dir, &bytes, &c)?;
                }
                if i % 64 == 0 {
                    set(0, |s| s.done = i);
                }
            }
            set(0, |s| s.note = "adding them to the shader store".into());
            let out = std::process::Command::new(&me).arg("vk-store").arg("seed").arg(&export).output()?;
            if !out.status.success() {
                bail!("precompile: vk-store seed failed: {}", String::from_utf8_lossy(&out.stderr));
            }
            std::fs::write(&marker, &stamp)?;
        }
    }
    // The longest programs first: one of them takes minutes, alone at the end of the step.
    let mut files: Vec<PathBuf> = std::fs::read_dir(export.join("containers")).into_iter().flatten().flatten().map(|e| e.path()).collect();
    files.sort_by_cached_key(|p| std::cmp::Reverse(std::fs::metadata(p).map_or(0, |m| m.len())));
    set(0, |s| {
        s.done = files.len();
        s.total = files.len();
        s.note = format!("{} shaders", files.len());
        s.finished = true;
    });

    // 2. The PE side's translations, from its cache where they are. Not in render mode: the render
    // core translates in step 3 and the title side reads no slot reads, so it translates nothing
    // (xuma-gpu-vk `host_pipeline`), and a change of its cache's key costs nothing.
    if xuma_render() || !cfg!(feature = "vkback") {
        set(1, |s| {
            s.note = "render: not applicable".into();
            s.finished = true;
        });
    } else {
        set(1, |s| s.total = files.len());
        let (next, made, failed) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, Relaxed);
                    let Some(f) = files.get(i) else { break };
                    if let Ok(bytes) = std::fs::read(f) {
                        #[cfg(feature = "vkback")]
                        let warmed = xuma_hle::modules::vk_hle::d3d12x::warm_shader(&bytes);
                        #[cfg(not(feature = "vkback"))]
                        let warmed: Result<bool, String> = {
                            let _ = bytes;
                            Ok(false)
                        };
                        match warmed {
                            Ok(true) => {
                                made.fetch_add(1, Relaxed);
                            }
                            Ok(false) => {}
                            Err(_) => {
                                failed.fetch_add(1, Relaxed);
                            }
                        }
                    }
                    if i % 32 == 0 {
                        set(1, |s| {
                            s.done = i;
                            s.note = format!("{} translated now, {} not translatable", made.load(Relaxed), failed.load(Relaxed));
                        });
                    }
                });
            }
        });
        set(1, |s| {
            s.done = s.total;
            s.note = format!("{} translated now, {} not translatable", made.load(Relaxed), failed.load(Relaxed));
            s.finished = true;
        });
    }

    // 3 and 4: vk-store, its progress read from its output.
    let store_step = |args: &[&str], steps: &[(usize, usize, &'static str)]| -> Result<String> {
        use std::io::BufRead;
        let mut child = std::process::Command::new(&me)
            .arg("vk-store")
            .args(args)
            .env("VKS_PROGRESS", "1")
            .env("VKB_DXIL_PROBE", &probe)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()?;
        let stdout = child.stdout.take().unwrap();
        // Drained on a thread of its own while stdout is read: a child that writes more than a
        // pipe's buffer to stderr blocked on it while we waited for stdout's end (vk87's bake stuck
        // at 410,999 of 424,730 pipelines).
        let mut stderr = child.stderr.take().unwrap();
        let err_reader = std::thread::spawn(move || {
            let mut b = Vec::new();
            let _ = std::io::Read::read_to_end(&mut stderr, &mut b);
            b
        });
        let mut summary = String::new();
        for line in std::io::BufReader::new(stdout).lines().map_while(Result::ok) {
            let w: Vec<&str> = line.split_whitespace().collect();
            if let ["progress", st, done, total] = w[..] {
                let (st, done, total) = (st.parse().unwrap_or(0), done.parse().unwrap_or(0), total.parse().unwrap_or(0));
                if let Some(&(_, ui, note)) = steps.iter().find(|(k, _, _)| *k == st) {
                    set(ui, |s| {
                        s.done = done;
                        s.total = total;
                        s.note = note.into();
                    });
                }
            } else {
                if !summary.is_empty() {
                    summary.push_str("
precompile     ");
                }
                summary.push_str(&line);
            }
        }
        let status = child.wait()?;
        let err_bytes = err_reader.join().unwrap_or_default();
        if !status.success() {
            bail!("precompile: vk-store {} failed: {}", args.join(" "), String::from_utf8_lossy(&err_bytes));
        }
        let err = String::from_utf8_lossy(&err_bytes);
        Ok(if summary.is_empty() { err.lines().last().unwrap_or("").to_owned() } else { summary })
    };
    set(2, |s| s.note = "reading the shader store".into());
    let warm = store_step(&["warm"], &[(1, 2, "translate-dir: console code → DXIL"), (2, 2, "dxil-probe: DXIL → SPIR-V")])?;
    println!("precompile     {warm}");
    set(2, |s| {
        s.done = s.total;
        s.finished = true;
        s.note = "all translated".into();
    });
    if xuma_render() {
        let summary = warm_child(3, false)?;
        println!("precompile     {summary}");
        return Ok(());
    }
    set(3, |s| s.note = "opening the Vulkan device".into());
    let bake = store_step(&["bake-pipelines"], &[(3, 3, "compiling into the VkPipelineCache")])?;
    println!("precompile     {bake}");
    set(3, |s| {
        s.done = s.total;
        s.finished = true;
        s.note = "all compiled".into();
    });
    Ok(())
}

#[cfg(windows)]
mod ui {
    //! The loading screen (lead's mock-up 2026-12-04, `brand/xuma/`): the cosmic-horizon
    //! background, the XUMA logo and its tagline, the current step's line, a green bar with the
    //! overall percent, the step's detail, and the four project badges. Drawn with GDI+ (PNG with
    //! alpha, antialiased text and strokes) in a plain Win32 window: no GPU device yet (the
    //! renderer's comes after). Fullscreen with `XUMA_FULLSCREEN=1`.
    use super::{CLOSED, DONE, LINGER, STEPS};
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::*;
    use windows_sys::Win32::Graphics::GdiPlus::*;
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::*;

    const BACKGROUND: &[u8] = include_bytes!("../../../brand/xuma/background.png");
    const LOGO: &[u8] = include_bytes!("../../../brand/xuma/logo.png");
    /// GDI+'s `PixelFormat32bppPARGB`.
    const PARGB: i32 = 0x000E_200B;
    const GREEN: u32 = 0xff6c_e23a;

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    struct Art {
        background: *mut GpImage,
        logo: *mut GpImage,
        logo_size: (u32, u32),
        /// Background, logo and badges drawn once at the window's size.
        cache: *mut GpBitmap,
        cache_size: (i32, i32),
    }

    static mut ART: Option<Art> = None;
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

    /// An image from embedded PNG bytes (through a file in the temp folder: GDI+ reads files).
    unsafe fn image(name: &str, bytes: &[u8]) -> *mut GpImage {
        let path = std::env::temp_dir().join(format!("xuma-{name}-{}.png", &blake3::hash(bytes).to_hex()[..16]));
        if !path.is_file() {
            let _ = std::fs::write(&path, bytes);
        }
        let w = wide(&path.to_string_lossy());
        let mut img = std::ptr::null_mut();
        // SAFETY: a NUL-terminated path; `img` receives the image or stays null.
        unsafe { GdipLoadImageFromFile(w.as_ptr(), &mut img) };
        img
    }

    pub(super) fn window() {
        START.get_or_init(std::time::Instant::now);
        let full = std::env::var_os("XUMA_FULLSCREEN").is_some_and(|v| v == "1");
        // SAFETY: GDI+ started once on this thread; plain Win32 window and message loop on this
        // thread; every handle is this thread's own.
        unsafe {
            let mut token = 0usize;
            let input = GdiplusStartupInput { GdiplusVersion: 1, DebugEventCallback: 0, SuppressBackgroundThread: 0, SuppressExternalCodecs: 0 };
            if GdiplusStartup(&mut token, &input, std::ptr::null_mut()) != 0 {
                return;
            }
            let logo = image("logo", LOGO);
            let (mut lw, mut lh) = (0, 0);
            GdipGetImageWidth(logo, &mut lw);
            GdipGetImageHeight(logo, &mut lh);
            ART = Some(Art { background: image("background", BACKGROUND), logo, logo_size: (lw, lh), cache: std::ptr::null_mut(), cache_size: (0, 0) });
            let inst = GetModuleHandleW(std::ptr::null());
            let class = wide("XumaPrecompile");
            let wc = WNDCLASSW {
                style: CS_HREDRAW | CS_VREDRAW,
                lpfnWndProc: Some(proc_),
                hInstance: inst,
                hCursor: LoadCursorW(std::ptr::null_mut(), IDC_ARROW),
                lpszClassName: class.as_ptr(),
                ..std::mem::zeroed()
            };
            RegisterClassW(&wc);
            let (style, x, y, w, h) = if full {
                (WS_POPUP | WS_VISIBLE, 0, 0, GetSystemMetrics(SM_CXSCREEN), GetSystemMetrics(SM_CYSCREEN))
            } else {
                (WS_OVERLAPPEDWINDOW | WS_VISIBLE, CW_USEDEFAULT, CW_USEDEFAULT, 1600, 900)
            };
            let title = wide("XUMA - preparing shaders");
            // Fullscreen: on top of the title's window until its first Present (no flash between).
            let ex = if full { WS_EX_TOPMOST } else { 0 };
            let hwnd = CreateWindowExW(ex, class.as_ptr(), title.as_ptr(), style, x, y, w, h, std::ptr::null_mut(), std::ptr::null_mut(), inst, std::ptr::null());
            if !hwnd.is_null() {
                SetTimer(hwnd, 1, 100, None);
                let mut msg: MSG = std::mem::zeroed();
                while GetMessageW(&mut msg, std::ptr::null_mut(), 0, 0) > 0 {
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
            }
            #[allow(static_mut_refs)]
            if let Some(a) = ART.take() {
                for i in [a.background, a.logo, a.cache.cast()] {
                    if !i.is_null() {
                        GdipDisposeImage(i);
                    }
                }
            }
            GdiplusShutdown(token);
        }
    }

    unsafe extern "system" fn proc_(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
        // SAFETY: called by the system with this window's own messages.
        unsafe {
            match msg {
                WM_TIMER => {
                    static DONE_AT: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
                    let done_for = DONE.load(Relaxed).then(|| DONE_AT.get_or_init(std::time::Instant::now).elapsed());
                    if CLOSED.load(Relaxed) || done_for.is_some_and(|t| xuma_gpu_vk::PRESENTED.load(Relaxed) || t > LINGER) {
                        DestroyWindow(hwnd);
                    } else {
                        InvalidateRect(hwnd, std::ptr::null(), 0);
                    }
                    0
                }
                WM_ERASEBKGND => 1,
                WM_PAINT => {
                    paint(hwnd);
                    0
                }
                WM_DESTROY => {
                    PostQuitMessage(0);
                    0
                }
                _ => DefWindowProcW(hwnd, msg, wp, lp),
            }
        }
    }

    /// Text centred in the band `x..x+w` at `y`, `px` high.
    unsafe fn text(g: *mut GpGraphics, s: &str, x: f32, y: f32, w: f32, px: f32, bold: bool, argb: u32, align: i32) {
        // SAFETY: GDI+ objects made and deleted here, on `g`.
        unsafe {
            let face = wide("Segoe UI");
            let (mut fam, mut font, mut fmt, mut brush) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
            GdipCreateFontFamilyFromName(face.as_ptr(), std::ptr::null_mut(), &mut fam);
            GdipCreateFont(fam, px, if bold { FontStyleBold } else { FontStyleRegular }, UnitPixel, &mut font);
            GdipCreateStringFormat(0, 0, &mut fmt);
            GdipSetStringFormatAlign(fmt, align);
            GdipCreateSolidFill(argb, &mut brush);
            let t: Vec<u16> = s.encode_utf16().collect();
            let r = RectF { X: x, Y: y, Width: w, Height: px * 1.6 };
            GdipDrawString(g, t.as_ptr(), t.len() as i32, font, &r, fmt, brush.cast());
            GdipDeleteBrush(brush.cast());
            GdipDeleteStringFormat(fmt);
            GdipDeleteFont(font);
            GdipDeleteFontFamily(fam);
        }
    }

    /// A duration as people read it: "45 s", "2 min 03 s", "1 h 05 min".
    fn clock(secs: f64) -> String {
        let s = secs.max(0.0).round() as u64;
        match s {
            0..60 => format!("{s} s"),
            60..3600 => format!("{} min {:02} s", s / 60, s % 60),
            _ => format!("{} h {:02} min", s / 3600, s % 3600 / 60),
        }
    }

    unsafe fn pen(argb: u32, width: f32, round: bool) -> *mut GpPen {
        let mut p = std::ptr::null_mut();
        // SAFETY: a new pen.
        unsafe {
            GdipCreatePen1(argb, width, UnitPixel, &mut p);
            if round {
                GdipSetPenStartCap(p, LineCapRound);
                GdipSetPenEndCap(p, LineCapRound);
            }
        }
        p
    }

    /// The static part at `w` x `h`: background (cover), logo, tagline, badges.
    unsafe fn draw_static(a: &Art, g: *mut GpGraphics, w: i32, h: i32) {
        // SAFETY: drawing on `g` with this module's images and pens.
        unsafe {
            GdipSetInterpolationMode(g, InterpolationModeHighQualityBicubic);
            GdipSetSmoothingMode(g, SmoothingModeAntiAlias);
            GdipSetTextRenderingHint(g, TextRenderingHintAntiAlias);
            // Background: cover the window keeping 16:9.
            let (bw, bh) = if w * 9 >= h * 16 { (w, w * 9 / 16) } else { (h * 16 / 9, h) };
            GdipDrawImageRectI(g, a.background, (w - bw) / 2, (h - bh) / 2, bw, bh);
            let u = h as f32 / 941.0; // the mock-up's height
            let (lw, lh) = a.logo_size;
            let logo_w = 750.0 * u;
            let logo_h = logo_w * lh as f32 / lw.max(1) as f32;
            let cx = w as f32 / 2.0;
            GdipDrawImageRectI(g, a.logo, (cx - logo_w / 2.0) as i32, (325.0 * u) as i32, logo_w as i32, logo_h as i32);
            text(g, "X B O X     U N I F I E D     M E M O R Y     A R C H I T E C T U R E", 0.0, 466.0 * u, w as f32, 17.0 * u, false, 0xffd8_dcd8, StringAlignmentCenter);
            // The badges: chip, triangle, layers, gauge; thin separators between.
            let labels = ["Unified memory", "Vulkan", "Native translation", "High performance"];
            let centres = [512.0, 712.0, 908.0, 1147.0];
            let sx = w as f32 / 1672.0 * (h as f32 * 1672.0 / 941.0 / w as f32).min(1.0) * (w as f32 / (h as f32 * 1672.0 / 941.0)).max(1.0);
            let off = cx - 836.0 * sx;
            let icon = pen(GREEN, 2.2 * u, true);
            let white = pen(0xfff0_f0f0, 2.0 * u, true);
            for (i, (&c, l)) in centres.iter().zip(labels).enumerate() {
                let x = off + c * sx;
                let y = 850.0 * u;
                let s = 18.0 * u;
                match i {
                    0 => {
                        GdipDrawRectangleI(g, white, (x - s * 0.8) as i32, (y - s * 0.8) as i32, (s * 1.6) as i32, (s * 1.6) as i32);
                        GdipDrawRectangleI(g, icon, (x - s * 0.4) as i32, (y - s * 0.4) as i32, (s * 0.8) as i32, (s * 0.8) as i32);
                        for k in 0..4 {
                            let d = -s * 0.5 + k as f32 * s / 3.0;
                            GdipDrawLineI(g, white, (x + d) as i32, (y - s * 0.8) as i32, (x + d) as i32, (y - s * 1.1) as i32);
                            GdipDrawLineI(g, white, (x + d) as i32, (y + s * 0.8) as i32, (x + d) as i32, (y + s * 1.1) as i32);
                            GdipDrawLineI(g, white, (x - s * 0.8) as i32, (y + d) as i32, (x - s * 1.1) as i32, (y + d) as i32);
                            GdipDrawLineI(g, white, (x + s * 0.8) as i32, (y + d) as i32, (x + s * 1.1) as i32, (y + d) as i32);
                        }
                    }
                    1 => {
                        let p = [Point { X: x as i32, Y: (y - s) as i32 }, Point { X: (x + s * 1.2) as i32, Y: (y + s) as i32 }, Point { X: (x - s * 1.2) as i32, Y: (y + s) as i32 }];
                        GdipDrawPolygonI(g, icon, p.as_ptr(), 3);
                        GdipDrawLineI(g, icon, x as i32, (y - s) as i32, (x + s * 0.2) as i32, (y + s * 0.4) as i32);
                        GdipDrawLineI(g, icon, (x + s * 0.2) as i32, (y + s * 0.4) as i32, (x - s * 1.2) as i32, (y + s) as i32);
                    }
                    2 => {
                        for k in 0..3 {
                            let yy = y - s * 0.6 + k as f32 * s * 0.45;
                            let p = [Point { X: x as i32, Y: (yy - s * 0.45) as i32 }, Point { X: (x + s * 1.1) as i32, Y: yy as i32 }, Point { X: x as i32, Y: (yy + s * 0.45) as i32 }, Point { X: (x - s * 1.1) as i32, Y: yy as i32 }];
                            GdipDrawPolygonI(g, if k == 0 { white } else { icon }, p.as_ptr(), 4);
                        }
                    }
                    _ => {
                        GdipDrawArcI(g, white, (x - s) as i32, (y - s) as i32, (s * 2.0) as i32, (s * 2.0) as i32, 150.0, 240.0);
                        GdipDrawLineI(g, white, x as i32, y as i32, (x + s * 0.6) as i32, (y - s * 0.6) as i32);
                        let mut b = std::ptr::null_mut();
                        GdipCreateSolidFill(0xfff0_f0f0, &mut b);
                        GdipFillEllipseI(g, b.cast(), (x - s * 0.15) as i32, (y - s * 0.15) as i32, (s * 0.3) as i32, (s * 0.3) as i32);
                        GdipDeleteBrush(b.cast());
                    }
                }
                text(g, l, x - 150.0 * u, 874.0 * u, 300.0 * u, 18.0 * u, false, 0xffe8_ece8, StringAlignmentCenter);
                if i < 3 {
                    let mid = off + (c + centres[i + 1]) / 2.0 * sx;
                    let sep = pen(0x60c0_c0c0, 1.0, false);
                    GdipDrawLineI(g, sep, mid as i32, (832.0 * u) as i32, mid as i32, (894.0 * u) as i32);
                    GdipDeletePen(sep);
                }
            }
            GdipDeletePen(icon);
            GdipDeletePen(white);
        }
    }

    unsafe fn paint(hwnd: HWND) {
        // SAFETY: BeginPaint/EndPaint pair on this window; GDI+ objects made here are deleted here.
        unsafe {
            let mut ps: PAINTSTRUCT = std::mem::zeroed();
            let screen = BeginPaint(hwnd, &mut ps);
            let mut rc: RECT = std::mem::zeroed();
            GetClientRect(hwnd, &mut rc);
            let (w, h) = (rc.right - rc.left, rc.bottom - rc.top);
            #[allow(static_mut_refs)]
            let Some(a) = ART.as_mut() else {
                EndPaint(hwnd, &ps);
                return;
            };
            if w <= 0 || h <= 0 {
                EndPaint(hwnd, &ps);
                return;
            }
            if a.cache.is_null() || a.cache_size != (w, h) {
                if !a.cache.is_null() {
                    GdipDisposeImage(a.cache.cast());
                }
                GdipCreateBitmapFromScan0(w, h, 0, PARGB, std::ptr::null(), &mut a.cache);
                let mut g = std::ptr::null_mut();
                GdipGetImageGraphicsContext(a.cache.cast(), &mut g);
                draw_static(a, g, w, h);
                GdipDeleteGraphics(g);
                a.cache_size = (w, h);
            }
            // Off screen, then one copy: no flicker.
            let dc = CreateCompatibleDC(screen);
            let bmp = CreateCompatibleBitmap(screen, w, h);
            let old = SelectObject(dc, bmp);
            let mut g = std::ptr::null_mut();
            GdipCreateFromHDC(dc, &mut g);
            GdipSetSmoothingMode(g, SmoothingModeAntiAlias);
            GdipSetTextRenderingHint(g, TextRenderingHintAntiAlias);
            GdipDrawImageRectI(g, a.cache.cast(), 0, 0, w, h);

            let steps = STEPS.lock().unwrap_or_else(|e| e.into_inner()).clone();
            let n = steps.len().max(1);
            let frac = |s: &super::Step| if s.finished { 1.0 } else if s.total > 0 { (s.done as f64 / s.total as f64).min(1.0) } else { 0.0 };
            let overall = steps.iter().map(frac).sum::<f64>() / n as f64;
            let current = steps.iter().position(|s| !s.finished).unwrap_or(n - 1);
            let elapsed = START.get().map_or(0.0, |s| s.elapsed().as_secs_f64());
            let u = h as f32 / 941.0;
            let cx = w as f32 / 2.0;
            if let Some(st) = steps.get(current) {
                let count = if st.total > 0 { format!("   {} / {}", st.done.min(st.total), st.total) } else { String::new() };
                text(g, &format!("{}…{count}", st.name), 0.0, 662.0 * u, w as f32, 22.0 * u, false, 0xfff4_f4f4, StringAlignmentCenter);
            }
            // The bar: a round-capped track, its glow, the fill.
            let (x0, x1, y) = (cx - 322.0 * u, cx + 272.0 * u, 719.0 * u);
            let track = pen(0xff2a_302c, 10.0 * u, true);
            GdipDrawLineI(g, track, x0 as i32, y as i32, x1 as i32, y as i32);
            GdipDeletePen(track);
            if overall > 0.0 {
                let xe = x0 + (x1 - x0) * overall as f32;
                let glow = pen(0x406c_e23a, 22.0 * u, true);
                GdipDrawLineI(g, glow, x0 as i32, y as i32, xe as i32, y as i32);
                GdipDeletePen(glow);
                let fill = pen(GREEN, 10.0 * u, true);
                GdipDrawLineI(g, fill, x0 as i32, y as i32, xe as i32, y as i32);
                GdipDeletePen(fill);
            }
            text(g, &format!("{:.0} %", overall * 100.0), x1 + 18.0 * u, y - 13.0 * u, 120.0 * u, 19.0 * u, false, 0xfff0_f0f0, 0);
            if let Some(st) = steps.get(current) {
                // Remaining: from the current step's own rate (steps differ by orders of magnitude:
                // 83,668 pipelines after four quick steps), once it has run a few seconds.
                static STEP_T: std::sync::Mutex<Option<(usize, std::time::Instant, usize)>> = std::sync::Mutex::new(None);
                let mut t = STEP_T.lock().unwrap_or_else(|e| e.into_inner());
                if t.is_none_or(|(i, _, _)| i != current) {
                    *t = Some((current, std::time::Instant::now(), st.done));
                }
                let (_, since, d0) = t.unwrap();
                let (secs, made) = (since.elapsed().as_secs_f64(), st.done.saturating_sub(d0));
                let left = if st.total > 0 && !st.finished && secs > 3.0 && made > 0 {
                    format!("  ·  about {} left", clock(secs / made as f64 * st.total.saturating_sub(st.done) as f64))
                } else {
                    String::new()
                };
                text(g, &format!("Step {} of {}  ·  {}  ·  {} elapsed{left}", current + 1, n, st.note, clock(elapsed)), 0.0, 742.0 * u, w as f32, 15.0 * u, false, 0xffe4_ece4, StringAlignmentCenter);
            }
            GdipDeleteGraphics(g);
            BitBlt(screen, 0, 0, w, h, dc, 0, 0, SRCCOPY);
            SelectObject(dc, old);
            DeleteObject(bmp);
            DeleteDC(dc);
            EndPaint(hwnd, &ps);
        }
    }
}
