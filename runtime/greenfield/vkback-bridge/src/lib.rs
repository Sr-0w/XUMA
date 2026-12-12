//! The in-process bridge between the runtime (xuma-gpu-vk, xuma-hle) and umem + vkback:
//! umem with its own Vulkan device, and vkback rendering the title's GPU calls live on that same
//! device (`OP_LIVE_EVENTS`, a renderer thread; see `vkback::live`). Callers reach it through
//! [`dispatch`] with a call code and a [`Call`] block ([`codes`]: one definition for both sides).
//! All entries are thread safe and do not care which thread calls them.
use ash::vk;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use umem::{Block, Config, Error, Kind, Memory, Pool, Prot};

pub mod codes;
use codes::*;

pub type Entry = extern "C" fn(*mut c_void) -> i32;

struct Gpu { queue: vk::Queue, pool: vk::CommandPool }

static MEM: OnceLock<std::sync::Arc<Memory>> = OnceLock::new();
static BLOCKS: Mutex<Option<HashMap<u64, Block>>> = Mutex::new(None);
static GPU: Mutex<Option<Gpu>> = Mutex::new(None);
static LAST_ERROR: Mutex<String> = Mutex::new(String::new());
static INIT: Mutex<()> = Mutex::new(());

fn kind_of(v: u64) -> Option<Kind> {
    Some(match v { 0 => Kind::Vram, 1 => Kind::GttCached, 2 => Kind::GttWriteCombined, _ => return None })
}
fn kind_code(k: Kind) -> u64 { match k { Kind::Vram => 0, Kind::GttCached => 1, Kind::GttWriteCombined => 2 } }
fn prot_of(v: u64) -> Prot { match v { 0 => Prot::None, 1 => Prot::Read, _ => Prot::ReadWrite } }

fn fail(e: Error) -> i64 {
    *LAST_ERROR.lock().unwrap_or_else(|p| p.into_inner()) = format!("{e}");
    match e {
        Error::Invalid(_) => -22,
        Error::Overlap => -17,
        Error::UnknownBlock => -2,
        Error::NoMemoryType(_) => -19,
        Error::OutOfMemory(_) => -12,
        Error::Vulkan(r) => -1000 - r.as_raw() as i64 * -1,
        Error::Os(e) => -(e.raw_os_error().unwrap_or(5) as i64),
        Error::Setup(_) => -5,
    }
}

fn mem() -> Option<&'static Memory> { MEM.get().map(|a| &**a) }

/// The process's umem once `OP_INIT` made it (None before): for in-process callers that hold Rust types
/// rather than call codes (xuma-hle's integration tests compare umem's lookup with the page ledger and
/// the OS, docs/xuma/step5-tests.md).
pub fn memory() -> Option<&'static Memory> {
    mem()
}

/// Run `f` with the call block; unwinding must not cross the `extern "C"` entry.
fn entry(args: *mut c_void, f: impl FnOnce(&mut Call, &'static Memory) -> i64) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match mem() {
        Some(m) => f(c, m),
        None => { *LAST_ERROR.lock().unwrap_or_else(|p| p.into_inner()) = "not initialised".into(); -1001 }
    }));
    c.ret = r.unwrap_or(-999);
    0
}

fn blocks() -> std::sync::MutexGuard<'static, Option<HashMap<u64, Block>>> {
    let mut g = BLOCKS.lock().unwrap_or_else(|p| p.into_inner());
    if g.is_none() { *g = Some(HashMap::new()); }
    g
}

extern "C" fn init(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let _g = INIT.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(m) = MEM.get() {
        c.o[0] = m.device_bias();
        c.ret = 0;
        return 0;
    }
    let mut cfg = Config::default();
    // vkback renders on this device: every feature, and the surface extensions.
    cfg.full_features = true;
    if c.a[1] != 0 { cfg.vram_limit = Some(c.a[1]); }
    if c.a[2] != 0 { cfg.chunk_size = c.a[2]; }
    cfg.log = std::sync::Arc::new(|s| eprintln!("umem: {s}"));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Memory::new(cfg)));
    c.ret = match r {
        Ok(Ok(m)) => {
            unsafe {
                let d = m.device();
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default()
                    .queue_family_index(m.queue_family()).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None);
                let pool = match pool { Ok(p) => p, Err(e) => { c.ret = fail(e.into()); return 0; } };
                let queue = d.get_device_queue(m.queue_family(), 0);
                *GPU.lock().unwrap() = Some(Gpu { queue, pool });
            }
            c.o[1] = m.has_capture_replay() as u64;
            c.o[0] = m.device_bias();
            let _ = MEM.set(std::sync::Arc::new(m));
            // umem's bind sender (binds.rs `start_bind_sender`): sparse binds go out beside the renderer, not inside a submission.
            if let Some(m) = MEM.get() { m.start_bind_sender(); }
            0
        }
        Ok(Err(e)) => fail(e),
        Err(_) => -999,
    };
    0
}

fn out_block(c: &mut Call, b: &Block) {
    c.o[0] = b.id;
    c.o[1] = kind_code(b.kind);
    c.o[2] = b.device_address();
    c.o[3] = vk::Handle::as_raw(b.buffer());
    c.o[4] = vk::Handle::as_raw(b.memory());
    c.o[5] = b.extents[0].buffer_offset;
}

extern "C" fn commit(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = kind_of(c.a[0]) else { return -22 };
        match m.commit_prot(k, c.a[1] as usize, c.a[2], prot_of(c.a[3])) {
            Ok(b) => { out_block(c, &b); blocks().as_mut().unwrap().insert(b.id, b); 0 }
            Err(e) => fail(e),
        }
    })
}

extern "C" fn commit_attr(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        // Placed by the protection's CPU and GPU bits (umem protection.rs): GPU-only memory is native
        // VRAM (no host import, no CPU view); memory both see is a host page; no GPU access: not ours.
        let placed = match umem::protection::placement(c.a[0] as u32) {
            None => return 1,
            Some(umem::Placement::GpuOnly) => m.commit_gpu_only(c.a[1] as usize, c.a[2]),
            Some(umem::Placement::Host(k)) => m.commit_prot(k, c.a[1] as usize, c.a[2], prot_of(c.a[3])),
        };
        match placed {
            Ok(b) => { out_block(c, &b); blocks().as_mut().unwrap().insert(b.id, b); 0 }
            Err(e) => fail(e),
        }
    })
}

extern "C" fn view(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let b = match blocks().as_ref().unwrap().get(&c.a[0]) { Some(b) => b.clone(), None => return fail(Error::UnknownBlock) };
        m.view(&b, c.a[1], c.a[2], c.a[3] as usize).map_or_else(fail, |_| 0)
    })
}

extern "C" fn unview(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        if c.a[2] & UNVIEW_FAILED_REMAP != 0 {
            umem::timeline::left_by_failed_remap(c.a[0], c.a[1]);
            return 0;
        }
        m.unview(c.a[0] as usize, c.a[1]).map_or_else(fail, |_| 0)
    })
}

extern "C" fn decommit(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let b = match blocks().as_mut().unwrap().remove(&c.a[0]) { Some(b) => b, None => return fail(Error::UnknownBlock) };
        m.decommit(&b).map_or_else(fail, |_| 0)
    })
}

extern "C" fn protect(args: *mut c_void) -> i32 {
    entry(args, |c, m| m.protect(c.a[0] as usize, c.a[1], prot_of(c.a[2])).map_or_else(fail, |_| 0))
}

extern "C" fn pool_create(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = kind_of(c.a[0]) else { return -22 };
        let p = match m.create_pool(k, c.a[1], c.a[2]) { Ok(p) => p, Err(e) => return fail(e) };
        if c.a[3] & POOL_TITLE_PAGES != 0 {
            if let Err(e) = m.pool_title_pages(p, umem::ledger::Backing::Pool(0)) {
                return fail(e);
            }
        }
        c.o[0] = p.0;
        0
    })
}
extern "C" fn pool_view(args: *mut c_void) -> i32 {
    // a[4]: 0 = the pool's kind for chunks this view backs, else kind code + 1 (`pool_view_as`).
    // a[5] bits: `POOL_VIEW_HOST_RANGE`, `POOL_VIEW_GPU_ONLY`, `POOL_VIEW_GPU_ONLY_BATCH`,
    // `POOL_VIEW_CPU_BATCH` (`a[1] = *const GpuPoolOp`, `a[2] = count`).
    entry(args, |c, m| {
        let gpu_batch = c.a[5] & POOL_VIEW_GPU_ONLY_BATCH != 0;
        let cpu_batch = c.a[5] & POOL_VIEW_CPU_BATCH != 0;
        if gpu_batch && cpu_batch {
            return -22;
        }
        if gpu_batch || cpu_batch {
            let n = c.a[2] as usize;
            if n == 0 {
                return 0;
            }
            let ptr = c.a[1] as *const GpuPoolOp;
            if ptr.is_null() {
                return -22;
            }
            let raw = unsafe { std::slice::from_raw_parts(ptr, n) };
            let ops: Vec<(u64, u64, usize, Option<Kind>)> = raw
                .iter()
                .map(|op| (op.offset, op.len, op.at as usize, op.want.checked_sub(1).and_then(kind_of)))
                .collect();
            let r = if gpu_batch {
                m.pool_view_gpu_only_batch(Pool(c.a[0]), &ops)
            } else {
                m.pool_view_cpu_batch(Pool(c.a[0]), &ops, c.a[5] & POOL_VIEW_HOST_RANGE != 0)
            };
            return r.map_or_else(fail, |_| 0);
        }
        if c.a[5] & POOL_VIEW_HOST_RANGE != 0 {
            m.host_range(c.a[3] as usize, c.a[2]);
        }
        let want = c.a[4].checked_sub(1).and_then(kind_of);
        let r = if c.a[5] & POOL_VIEW_GPU_ONLY != 0 {
            m.pool_view_gpu_only(Pool(c.a[0]), c.a[1], c.a[2], c.a[3] as usize, want)
        } else {
            m.pool_view_as(Pool(c.a[0]), c.a[1], c.a[2], c.a[3] as usize, want)
        };
        r.map_or_else(fail, |_| 0)
    })
}
extern "C" fn pool_release(args: *mut c_void) -> i32 {
    entry(args, |c, m| m.pool_release(Pool(c.a[0]), c.a[1], c.a[2]).map_or_else(fail, |_| 0))
}
extern "C" fn pool_destroy(args: *mut c_void) -> i32 {
    entry(args, |c, m| m.destroy_pool(Pool(c.a[0])).map_or_else(fail, |_| 0))
}
extern "C" fn pool_kind(args: *mut c_void) -> i32 {
    entry(args, |c, m| m.pool_chunk_kind(Pool(c.a[0]), c.a[1]).map_or(-1, |k| kind_code(k) as i64))
}

extern "C" fn locate(args: *mut c_void) -> i32 {
    entry(args, |c, m| match m.locate(c.a[0] as usize) {
        Some(l) => {
            c.o[0] = vk::Handle::as_raw(l.buffer);
            c.o[1] = l.offset;
            c.o[2] = l.device_address;
            c.o[3] = l.remaining;
            0
        }
        None => 1,
    })
}

extern "C" fn stats(args: *mut c_void) -> i32 {
    entry(args, |c, m| { let s = m.stats(); c.o[0] = s.spills; c.o[1] = s.chunks_created; c.o[2] = s.chunks_freed; c.o[3] = m.device_bias(); 0 })
}
extern "C" fn budget(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(k) = kind_of(c.a[0]) else { return -22 };
        let b = m.budget(k);
        c.o[0] = b.heap_budget; c.o[1] = b.heap_usage; c.o[2] = b.held; c.o[3] = b.used;
        0
    })
}

/// Record and run one command buffer on the shared queue (serialised: queues need external sync).
fn gpu_run(m: &Memory, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> std::result::Result<(), Error> {
    let g = GPU.lock().unwrap_or_else(|p| p.into_inner());
    let g = g.as_ref().ok_or(Error::Setup("no gpu context".into()))?;
    let d = m.device();
    unsafe {
        let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(g.pool).command_buffer_count(1))?[0];
        d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        f(d, cb);
        let mb = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ);
        d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(), &[mb], &[], &[]);
        d.end_command_buffer(cb)?;
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        // The renderer and its submission thread use the same queue; after umem's queued binds.
        let r = xuma_liveproto::queue::submit_on(d, g.queue, Some(m), &[cb], None, fence);
        // (Bounded steps: at the process's end, `ending`, nobody waits for the GPU any more.)
        let r = r.and_then(|_| loop {
            match d.wait_for_fences(&[fence], true, 100_000_000) {
                Err(vk::Result::TIMEOUT) if !STOPPED.load(Relaxed) => continue,
                other => break other,
            }
        });
        d.destroy_fence(fence, None);
        d.free_command_buffers(g.pool, &[cb]);
        r?;
    }
    Ok(())
}

extern "C" fn gpu_copy(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let (Some(s), Some(d)) = (m.locate(c.a[0] as usize), m.locate(c.a[1] as usize)) else { return fail(Error::Invalid("address not mapped")) };
        if s.remaining < c.a[2] || d.remaining < c.a[2] { return fail(Error::Invalid("range crosses mapping")); }
        gpu_run(m, |dev, cb| unsafe {
            dev.cmd_copy_buffer(cb, s.buffer, d.buffer, &[vk::BufferCopy { src_offset: s.offset, dst_offset: d.offset, size: c.a[2] }]);
        }).map_or_else(fail, |_| 0)
    })
}

extern "C" fn gpu_fill(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        let Some(d) = m.locate(c.a[0] as usize) else { return fail(Error::Invalid("address not mapped")) };
        if d.remaining < c.a[1] { return fail(Error::Invalid("range crosses mapping")); }
        gpu_run(m, |dev, cb| unsafe { dev.cmd_fill_buffer(cb, d.buffer, d.offset, c.a[1], c.a[2] as u32) }).map_or_else(fail, |_| 0)
    })
}

extern "C" fn last_error(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    // a2 != 0 (crash reports only): umem's GPU bindings of the chunk byte under title address a2.
    let s = if c.a[2] != 0 {
        mem().and_then(|m| m.crash_bound_with(c.a[2] as usize)).unwrap_or_else(|| "umem: no binding or state busy".into())
    } else {
        LAST_ERROR.lock().unwrap_or_else(|p| p.into_inner()).clone()
    };
    let n = s.len().min((c.a[1] as usize).saturating_sub(1));
    unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), c.a[0] as *mut u8, n); *(c.a[0] as *mut u8).add(n) = 0; }
    c.ret = n as i64;
    0
}

const FUNCS: [Entry; OP_COUNT] = [
    init, commit, commit_attr, view, unview, decommit, protect,
    pool_create, pool_view, pool_release, pool_destroy, pool_kind, locate, stats,
    budget, gpu_copy, gpu_fill, last_error, live_events, live_stats, live_done, live_guards, cpu_read_slow, live_window, live_remap, live_remaps, live_hotkey, live_frame, live_overlay, live_sync, live_arm, c0_check, write_native,
];

extern "C" fn write_native(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        // SAFETY: the caller passes `a2` readable bytes at `a1` (xuma-hle xmem `write_title`).
        let data = unsafe { std::slice::from_raw_parts(c.a[1] as *const u8, c.a[2] as usize) };
        m.write_native(c.a[0] as usize, data).map_or_else(fail, |_| 0)
    })
}

extern "C" fn c0_check(args: *mut c_void) -> i32 {
    entry(args, |c, m| { c.ret = m.c0_check_sample(c.a[0] as usize) as i64; 0 })
}


pub fn dispatch(op: u32, call: *mut Call) -> i32 {
    if call.is_null() {
        return -1073741811;
    }
    match FUNCS.get(op as usize) {
        Some(f) => f(call.cast()),
        None => -1073741811,
    }
}

// ---- vkback live --------------------------------------------------------------------------

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

static LIVE_TX: Mutex<Option<std::sync::mpsc::Sender<Vec<u8>>>> = Mutex::new(None);
static QUEUED: AtomicU64 = AtomicU64::new(0);
static HANDLED: AtomicU64 = AtomicU64::new(0);
static STOPPED: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "vkback")]
fn env_path(name: &str, default: std::path::PathBuf) -> std::path::PathBuf {
    std::env::var_os(name).map(Into::into).unwrap_or(default)
}

/// A line for vk.log and stderr, written by a thread of its own: the renderer's per-60-frames
/// summary (about 50 lines) written in place took hundreds of ms when the disk was busy
/// (greenfield/main-cpu g27/g28, latency trace).
fn log_line(s: &str) {
    static TX: std::sync::OnceLock<Mutex<std::sync::mpsc::Sender<String>>> = std::sync::OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let _ = std::thread::Builder::new().name("vkback-log".into()).spawn(move || {
            use std::io::Write;
            let mut file = std::env::var_os("VKB_LIVE_LOG").and_then(|p| std::fs::OpenOptions::new().create(true).append(true).open(p).ok());
            while let Ok(line) = rx.recv() {
                let _ = writeln!(std::io::stderr(), "{line}");
                if let Some(f) = file.as_mut() {
                    let _ = writeln!(f, "{line}");
                }
            }
        });
        Mutex::new(tx)
    });
    let _ = tx.lock().unwrap_or_else(|p| p.into_inner()).send(s.to_owned());
}

fn renderer(rx: std::sync::mpsc::Receiver<Vec<u8>>) {
    umem::runtime_thread::mark();
    // umem comes up with the title's first GPU allocation, usually before any GPU call.
    let m = loop {
        if let Some(m) = MEM.get() {
            break m.clone();
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    umem::set_warn_sink(Box::new(|s: &str| log_line(s)));
    #[cfg(not(feature = "vkback"))]
    {
        return renderer_xuma(rx, m);
    }
    #[cfg(feature = "vkback")]
    {
        if std::env::var_os("XUMA_RENDER").is_some_and(|v| v == "1") {
            return renderer_xuma(rx, m);
        }
        renderer_vkback(rx, m);
    }
}

#[cfg(feature = "vkback")]
fn renderer_vkback(rx: std::sync::mpsc::Receiver<Vec<u8>>, m: std::sync::Arc<Memory>) {
    vkback::hotkey::set_sink(Box::new(|s: &str| log_line(s)));
    let dir = env_path("VKB_LIVE_DIR", std::env::temp_dir().join("vkback-live"));
    let _ = std::fs::create_dir_all(&dir);
    // The translations live in the shader store (xuma-shaderstore shaderdb.rs: one SQLite file per
    // translator key, `<store>/db/`), read and written there directly: the run folder holds no shader
    // cache and no containers. Without a store (VKB_SHADER_STORE=0, a cold-cache run) the database is
    // the run's own, one file in its folder.
    // VKB_LIVE_CACHE names another folder for the translations databases (`vk-store warm` reads it
    // too). Owner: shader-db agent (2026-11-28; the variable is older, it named the run's cache
    // folder). Reason: a run with a cold translation cache that still has the store's containers
    // and recorded pipelines (the cold-cache test), and tests beside a store in use. Removal: not
    // planned (a path, not an A/B switch).
    let store = xuma_shaderstore::store::dir();
    let legacy = xuma_shaderstore::store::legacy_dir();
    let live_cache = std::env::var_os("VKB_LIVE_CACHE").filter(|v| !v.is_empty()).map(std::path::PathBuf::from);
    let db_base = live_cache.clone().unwrap_or_else(|| store.as_deref().map_or_else(|| dir.join("shader-db"), xuma_shaderstore::store::db_base));
    // The translator is this executable (xuma-translate); dxil-probe (greenfield/vkback/tools/
    // probe.cpp): VKB_DXIL_PROBE, else where it is installed.
    let probe = installed_probe();
    // The database is the one of this runtime's shader contract (translator, converter,
    // descriptors, every switch the translator reads), and states it. A part that is not this
    // runtime's, or a database that cannot be had under it: no start.
    let claimed = xuma_shaderstore::shader::store_contract(&probe).and_then(|c| {
        let db = xuma_shaderstore::shaderdb::tr_path(&db_base, &xuma_shaderstore::shader::store_name(&c));
        xuma_shaderstore::shaderdb::claim(&db, &c).map(|aside| (c, aside))
    });
    let (contract, aside) = match claimed {
        Ok(k) => k,
        Err(e) => {
            log_line(&format!("vkback live: renderer did not start: shader contract: {e}"));
            eprintln!("vkback live: ERROR renderer did not start: shader contract: {e}");
            { STOPPED.store(true, Relaxed); xuma_liveproto::cpusync::stop(); }
            return;
        }
    };
    log_contract(&contract);
    for d in aside {
        log_line(&format!("vkback live: translations database set aside and made again: {d}"));
    }
    let folder = xuma_shaderstore::shader::store_name(&contract);
    let db = xuma_shaderstore::shaderdb::tr_path(&db_base, &folder);
    let legacy_source = legacy.as_deref().map(xuma_shaderstore::store::source_path).filter(|p| p.is_file());
    let legacy_db = if live_cache.is_none() && store.is_some() {
        legacy.as_deref().map(|d| xuma_shaderstore::shaderdb::tr_path(&xuma_shaderstore::store::db_base(d), &folder)).filter(|p| p.is_file() && xuma_shaderstore::shaderdb::check(p, &contract).is_ok())
    } else {
        None
    };
    log_line(&format!("vkback live: shader cache {folder}: {}", db.display()));
    // Opens no file here: the databases are read on the translation threads and written on the
    // writer thread this starts (xuma-shaderstore shaderdb.rs names the thread of every access).
    let tools = xuma_shaderstore::shader::Tools::live(store.as_deref().map(xuma_shaderstore::store::source_path), db, probe)
        .with_legacy(legacy_source, legacy_db);
    // Fail closed: a run without one of the tools gives a wrong picture that looks like a renderer
    // bug, so the renderer refuses to start, loudly
    // in vk.log and on stderr (the run's log.txt), instead of a run that wastes its GPU minutes.
    let missing = tools.missing();
    if !missing.is_empty() {
        for l in &missing {
            log_line(&format!("vkback live: renderer did not start: {l}"));
            eprintln!("vkback live: ERROR renderer did not start: {l}");
        }
        { STOPPED.store(true, Relaxed); xuma_liveproto::cpusync::stop(); }
        return;
    }
    let heap_slots = std::env::var("VKB_HEAP_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(1_245_184);
    let cfg = vkback::Config { tools, capture: dir.clone(), shaders: vec![], skip_upload: Default::default(), heap_slots, heap_addrs: Default::default() };
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<vkback::live::Live, String> {
        let dev = vkback::dev::Dev::from_umem(m.clone())?;
        let tm = vkback::tmem::TitleMemory::new(m.clone());
        let be = vkback::VulkanBackend::with_dev(cfg, dev, Some(tm))?;
        Ok(vkback::live::Live::new(be, Box::new(|s: &str| log_line(s))))
    }));
    let mut live = match made {
        Ok(Ok(l)) => l,
        Ok(Err(e)) => {
            log_line(&format!("vkback live: renderer did not start: {e}"));
            { STOPPED.store(true, Relaxed); xuma_liveproto::cpusync::stop(); }
            return;
        }
        Err(_) => {
            log_line("vkback live: renderer panicked while starting");
            { STOPPED.store(true, Relaxed); xuma_liveproto::cpusync::stop(); }
            return;
        }
    };
    {
        // The title waits for our fences: nothing may be dropped, the title is the brake.
        live.lag_limit = u64::MAX;
        live.on_submit = Some(Box::new(|serial| {
            fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).submits.push_back((serial, std::time::Instant::now()));
            fence_state().1.notify_all();
        }));
        live.on_stamps = Some(Box::new(|serial, stamps| {
            fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).stamps.extend(stamps.into_iter().map(|s| (serial, s)));
        }));
        live.on_signal = Some(Box::new(|serial, fence, value| {
            SIGNALS.fetch_add(1, Relaxed);
            fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).signals.push_back((serial, fence, value));
            fence_state().1.notify_all();
        }));
        let dev = live.be.d.dev.clone();
        let timeline = live.be.timeline();
        std::thread::Builder::new().name("vkback-fences".into()).spawn(move || watcher(dev, timeline)).ok();
        log_line("vkback live: the title's fences are answered from the timeline");
    }
    xuma_liveproto::cpusync::set_timeline(live.be.d.dev.clone(), live.be.timeline());
    log_line(&format!("vkback live: renderer up on {} (events from the title follow)", live.be.d.name));
    // The list stage on a thread of its own (vkback live/liststage.rs): the title's batches go through
    // it in order, the renderer gets them as `Decoded` and hands each back when it is done with it.
    let (dtx, drx) = std::sync::mpsc::channel::<vkback::live::Decoded>();
    let (btx, brx) = std::sync::mpsc::channel::<vkback::live::Decoded>();
    let Some(dec) = live.take_decoder() else { return };
    if let Err(e) = std::thread::Builder::new().name("vkback-decode".into()).spawn(move || decoder(dec, rx, dtx, brx)) {
        log_line(&format!("vkback live: renderer did not start: no thread for the list stage: {e}"));
        { STOPPED.store(true, Relaxed); xuma_liveproto::cpusync::stop(); }
        return;
    }
    loop {
        // A queue held behind a page-mapping copy goes on once it is mapped, also while no event
        // comes (xuma-liveproto maporder.rs): an idle tick every 2 ms.
        let d = match drx.recv_timeout(std::time::Duration::from_millis(2)) {
            Ok(d) => d,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| live.poll_held())).is_err() {
                    log_line("vkback live: renderer panicked in its idle tick; it stops (the title goes on)");
                    { STOPPED.store(true, Relaxed); xuma_liveproto::cpusync::stop(); }
                    xuma_liveproto::maporder::stop();
                    while let Ok(d) = drx.recv() {
                        QUEUED.fetch_sub(d.len() as u64, Relaxed);
                    }
                    return;
                }
                continue;
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        };
        let n = d.len() as u64;
        live.lag = QUEUED.load(Relaxed).saturating_sub(n);
        xuma_liveproto::lat::ev("bstart", n, live.lag);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| live.run(&d)));
        xuma_liveproto::lat::ev("bend", n, 0);
        DRAWS.store(live.be.draws, Relaxed);
        DISPATCHES.store(live.be.dispatches, Relaxed);
        BUSY_US.store(live.busy_us, Relaxed);
        QUEUED.fetch_sub(n, Relaxed);
        HANDLED.fetch_add(1, Relaxed);
        let _ = btx.send(d);
        if r.is_err() {
            log_line("vkback live: renderer panicked on a batch; it stops (the title goes on)");
            { STOPPED.store(true, Relaxed); xuma_liveproto::cpusync::stop(); }
            xuma_liveproto::maporder::stop();
            // Keep draining so the title never waits on us.
            while let Ok(d) = drx.recv() {
                QUEUED.fetch_sub(d.len() as u64, Relaxed);
            }
            return;
        }
    }
}

/// The new render core (`XUMA_RENDER=1`, docs/xuma/render-core.md): the title's batches straight
/// into `xuma_render::renderer::Renderer` on this thread; the title's fences answered from its
/// timeline by the same watcher as vkback's.
/// `dxil-probe`: `VKB_DXIL_PROBE`, else where it is installed.
fn installed_probe() -> std::path::PathBuf {
    std::env::var_os("VKB_DXIL_PROBE").filter(|v| !v.is_empty()).map(std::path::PathBuf::from).unwrap_or_else(|| xuma_shaderstore::shader::installed_tool("dxil-probe").unwrap_or_else(|| xuma_shaderstore::shader::default_tool_path("dxil-probe")))
}

/// The shader contract in the run's log: what is really in use, version by version.
fn log_contract(c: &xuma_translate::contract::Contract) {
    for (n, v) in c.rows() {
        log_line(&format!("shader contract {}: {n} = {v}", c.key()));
    }
}

/// The render core's inputs: the shader store and the translations database of this runtime's
/// shader contract, checked: the database states it, and the render core's descriptors are the
/// ones the shaders assume. `Err` names what is not. The run and `xuma xuma-warm` take the same.
pub fn xuma_translations() -> Result<(std::path::PathBuf, std::path::PathBuf, xuma_translate::contract::Contract), String> {
    let store = xuma_shaderstore::store::dir().ok_or("no shader store")?;
    xuma_translate::contract::descriptors().agree("the translator", &xuma_render::contract::descriptors(), "the renderer").map_err(|e| format!("descriptor contract broken: {e}"))?;
    let contract = xuma_shaderstore::shader::store_contract(&installed_probe())?;
    let db = xuma_shaderstore::shaderdb::tr_path(&xuma_shaderstore::store::db_base(&store), &xuma_shaderstore::shader::store_name(&contract));
    xuma_shaderstore::shaderdb::check(&db, &contract)?;
    Ok((store, db, contract))
}

/// Whether the render core's pipeline cache covers every recorded pipeline already.
pub fn xuma_warm_current() -> bool {
    xuma_translations().is_ok_and(|(s, d, c)| xuma_render::warm::current(&s, &d, &c.key()))
}

/// `xuma xuma-warm`: every recorded pipeline made into the render core's pipeline cache, under
/// this executable's name (the AMD driver keys its cache entries by executable). Later `xuma warm`.
pub fn xuma_warm() -> Result<(), String> {
    let (store, db, contract) = xuma_translations()?;
    let mem = Memory::new(umem::Config { full_features: true, vram_headroom: 512 << 20, ..Default::default() }).map_err(|e| format!("umem device: {e:?}"))?;
    xuma_render::warm::run(std::sync::Arc::new(mem), &store, &db, &contract.key())
}

fn renderer_xuma(rx: std::sync::mpsc::Receiver<Vec<u8>>, m: std::sync::Arc<Memory>) {
    log_line("xuma-render: the new render core renders this run (XUMA_RENDER=1)");
    let (_, db, contract) = match xuma_translations() {
        Ok(t) => t,
        Err(e) => {
            log_line(&format!("xuma-render: did not start: shader contract: {e}"));
            eprintln!("xuma-render: ERROR did not start: shader contract: {e}");
            STOPPED.store(true, Relaxed);
            xuma_liveproto::cpusync::stop();
            return;
        }
    };
    log_contract(&contract);
    log_line(&format!("xuma-render: translations {}", db.display()));
    let mut r = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| xuma_render::renderer::Renderer::new(m.clone(), &db, &contract.key()))) {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => {
            log_line(&format!("xuma-render: did not start: {e}"));
            STOPPED.store(true, Relaxed);
            xuma_liveproto::cpusync::stop();
            return;
        }
        Err(_) => {
            log_line("xuma-render: panicked while starting");
            STOPPED.store(true, Relaxed);
            xuma_liveproto::cpusync::stop();
            return;
        }
    };
    // Page guards over the texture copies (the PE side reports the title's stores there).
    r.on_guard = Some(Box::new(|v| xuma_liveproto::texwatch::request_guards(v)));
    r.on_stamps = Some(Box::new(|serial, stamps| {
        fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).stamps.extend(stamps.into_iter().map(|s| (serial, s)));
    }));
    r.on_submit = Some(Box::new(|serial| {
        fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).submits.push_back((serial, std::time::Instant::now()));
        fence_state().1.notify_all();
    }));
    r.on_signal = Some(Box::new(|serial, fence, value| {
        SIGNALS.fetch_add(1, Relaxed);
        fence_state().0.lock().unwrap_or_else(|p| p.into_inner()).signals.push_back((serial, fence, value));
        fence_state().1.notify_all();
    }));
    // A title thread that waits before a store (`OP_LIVE_SYNC`, xuma_liveproto::cpusync) is answered.
    r.on_sync = Some(Box::new(|token, serial| xuma_liveproto::cpusync::done(token, serial)));
    xuma_liveproto::cpusync::set_timeline(r.g.dev.clone(), r.timeline());
    // Page mappings in queue order (xuma_liveproto::maporder, the protocol shared with the PE side):
    // released to the remapper when the render queue reaches them, waited for before what follows.
    r.on_remap = Some(Box::new(|seq| {
        if xuma_liveproto::maporder::is_deferred(seq) && !xuma_liveproto::maporder::release_and_wait(seq) {
            log_line(&format!("xuma-render: ERROR page-mapping copy {seq} not done after 5 s; the queue goes on without it (map-order)"));
        }
        xuma_liveproto::maporder::reached(seq);
    }));
    let (dev, timeline) = (r.g.dev.clone(), r.timeline());
    std::thread::Builder::new().name("xuma-fences".into()).spawn(move || watcher(dev, timeline)).ok();
    log_line("xuma-render: up; the title's fences are answered from its timeline");
    let mut last_report = std::time::Instant::now();
    loop {
        // A queue held behind a value wait is looked at again between events: the title's CPU
        // may store the value and send nothing (it may itself wait for that queue).
        let data = if r.holding() {
            match rx.recv_timeout(std::time::Duration::from_millis(1)) {
                Ok(d) => d,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| r.poll_held())).is_err() {
                        log_line("xuma-render: panicked while releasing held work; it stops (the title goes on)");
                        STOPPED.store(true, Relaxed);
                        xuma_liveproto::cpusync::stop();
                        xuma_liveproto::maporder::stop();
                        return;
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(d) => d,
                Err(_) => break,
            }
        };
        let t0 = std::time::Instant::now();
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| r.batch(&data))).is_ok();
        BUSY_US.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
        QUEUED.fetch_sub(data.len() as u64, Relaxed);
        HANDLED.fetch_add(1, Relaxed);
        if !ok {
            log_line("xuma-render: panicked on a batch; it stops (the title goes on)");
            STOPPED.store(true, Relaxed);
            xuma_liveproto::cpusync::stop();
            xuma_liveproto::maporder::stop();
            while let Ok(d) = rx.recv() {
                QUEUED.fetch_sub(d.len() as u64, Relaxed);
            }
            return;
        }
        if last_report.elapsed() >= std::time::Duration::from_secs(5) {
            log_line(&r.report());
            last_report = std::time::Instant::now();
        }
    }
}

/// The list stage's thread: each batch of the title through `Decoder::decode`, on to the renderer;
/// the batches the renderer is done with come back for their buffers (`Decoder::reuse`).
#[cfg(feature = "vkback")]
fn decoder(mut dec: vkback::live::Decoder, rx: std::sync::mpsc::Receiver<Vec<u8>>, tx: std::sync::mpsc::Sender<vkback::live::Decoded>, back: std::sync::mpsc::Receiver<vkback::live::Decoded>) {
    umem::runtime_thread::mark();
    while let Ok(b) = rx.recv() {
        let n = b.len() as u64;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            while let Ok(d) = back.try_recv() {
                dec.reuse(d);
            }
            dec.decode(b)
        }));
        let sent = match r {
            Ok(d) => tx.send(d).is_ok(),
            Err(_) => {
                log_line("vkback live: the list stage panicked on a batch; the renderer stops (the title goes on)");
                false
            }
        };
        if !sent {
            // The renderer is gone, or this stage is: keep draining so the title never waits on us.
            { STOPPED.store(true, Relaxed); xuma_liveproto::cpusync::stop(); }
            QUEUED.fetch_sub(n, Relaxed);
            while let Ok(b) = rx.recv() {
                QUEUED.fetch_sub(b.len() as u64, Relaxed);
            }
            return;
        }
    }
}

extern "C" fn live_events(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if STOPPED.load(Relaxed) {
            return 1;
        }
        let data = unsafe { std::slice::from_raw_parts(c.a[0] as *const u8, c.a[1] as usize) }.to_vec();
        // Bounded: past 1 GiB queued the title waits (the renderer drops lists long before that).
        while QUEUED.load(Relaxed) > (1 << 30) && !STOPPED.load(Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut tx = LIVE_TX.lock().unwrap_or_else(|p| p.into_inner());
        if tx.is_none() {
            let (t, rx) = std::sync::mpsc::channel();
            std::thread::Builder::new().name("vkback-live".into()).spawn(move || {
                xuma_liveproto::prio::raise();
                renderer(rx)
            }).ok();
            *tx = Some(t);
        }
        QUEUED.fetch_add(data.len() as u64, Relaxed);
        xuma_liveproto::frec::add(xuma_liveproto::frec::C::RecvBytes, data.len() as u64);
        xuma_liveproto::lat::ev("recv", data.len() as u64, QUEUED.load(Relaxed));
        let _ = tx.as_ref().unwrap().send(data);
        c.o[0] = QUEUED.load(Relaxed);
        0
    }));
    c.ret = r.unwrap_or(-999);
    0
}

/// A page-mapping copy registered, or about to be mapped (`OP_LIVE_REMAP`, xuma_liveproto::maporder).
extern "C" fn live_remap(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let seq = c.a[0];
    c.ret = 0;
    match c.a[3] {
        REMAP_APPLYING => xuma_liveproto::maporder::applied(seq),
        what => {
            let n = c.a[2] as usize;
            let ranges: Vec<(u64, u64)> = if n == 0 || c.a[1] == 0 {
                vec![]
            } else {
                let p = unsafe { std::slice::from_raw_parts(c.a[1] as *const u64, 2 * n) };
                p.chunks_exact(2).map(|r| (r[0], r[1])).collect()
            };
            // Deferred only while a renderer runs to release it.
            let deferred = what == REMAP_DEFERRED && LIVE_TX.lock().unwrap_or_else(|p| p.into_inner()).is_some() && !STOPPED.load(Relaxed);
            if !xuma_liveproto::maporder::register(seq, ranges, deferred) || !deferred || what != REMAP_DEFERRED {
                c.ret = 1;
            }
        }
    }
    0
}

/// The caller's remapper wait for released page-mapping copies (`OP_LIVE_REMAPS`).
extern "C" fn live_remaps(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    if STOPPED.load(Relaxed) {
        xuma_liveproto::maporder::stop();
    }
    let out = unsafe { std::slice::from_raw_parts_mut(c.a[0] as *mut u64, c.a[1] as usize) };
    c.ret = xuma_liveproto::maporder::take_released(out, std::time::Duration::from_millis(c.a[2]), c.a[3]) as i64;
    0
}

fn fill_overlay_outputs(c: &mut Call) {
    #[cfg(feature = "vkback")]
    {
        c.o[0] = vkback::config_overlay::is_open() as u64;
        let (scale_bits, fps_limit, upscaler) = vkback::config_overlay::live_pe_outputs();
        c.o[1] = scale_bits;
        c.o[2] = fps_limit;
        c.o[3] = upscaler;
    }
    // Without the legacy renderer there is no overlay: closed, and every live value "no change"
    // (xuma-gpu-vk `sync_overlay_outputs`: scale 0, fps limit u32::MAX, upscaler 0), so the PE
    // side keeps its own settings.
    #[cfg(not(feature = "vkback"))]
    {
        c.o[0] = 0;
        c.o[1] = 0;
        c.o[2] = u64::from(u32::MAX);
        c.o[3] = 0;
    }
}

/// A hotkey went down in the HLE (`vkback::hotkey`): only counts a request, never waits.
extern "C" fn live_hotkey(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    #[cfg(feature = "vkback")]
    vkback::hotkey::key(c.a[0] as u32);
    fill_overlay_outputs(c);
    c.ret = 0;
    0
}

/// Synchronisation on CPU access (`OP_LIVE_SYNC`, xuma_liveproto::cpusync): waits for the answer to
/// the `SYNC` event of token a0 and for the GPU to have run its write-backs.
extern "C" fn live_sync(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    // A renderer that stopped (or never took the event) answers nothing.
    c.ret = if STOPPED.load(Relaxed) || !xuma_liveproto::cpusync::wait(c.a[0]) { 1 } else { 0 };
    0
}

/// xuma-gpu-vk's entry for guard requests taken at once (`OP_LIVE_ARM`).
extern "C" fn live_arm(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    if c.a[0] != 0 {
        // SAFETY: xuma-gpu-vk passes the address of a function of that type, in this process.
        xuma_liveproto::texwatch::set_arm_now(unsafe { std::mem::transmute::<usize, extern "C" fn(*const u64, usize)>(c.a[0] as usize) });
    }
    c.ret = 0;
    0
}

/// Overlay navigation/toggle and live config sync (`OP_LIVE_OVERLAY`).
extern "C" fn live_overlay(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    #[cfg(feature = "vkback")]
    match c.a[0] {
        1 => vkback::config_overlay::nav(c.a[1]),
        2 if c.a[1] != 0 && c.a[2] > 0 && c.a[2] <= 4096 => {
            let bytes = unsafe { std::slice::from_raw_parts(c.a[1] as *const u8, c.a[2] as usize) };
            if let Ok(s) = std::str::from_utf8(bytes) {
                vkback::config_overlay::set_storage_hint(s);
            }
        }
        _ => {}
    }
    fill_overlay_outputs(c);
    c.ret = 0;
    0
}

/// xuma-gpu-vk's note of a title present (`OP_LIVE_FRAME`, xuma_liveproto::frec): stored, never waits.
extern "C" fn live_frame(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    // The id of the title's presenting thread (this call runs on it).
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
    xuma_liveproto::frec::pe_frame(c.a[0], [c.a[1], c.a[2], c.a[3], c.a[4], c.a[5], tid]);
    c.ret = 0;
    0
}

/// The title's window, to present into (`vkback::present` and `xuma_render::present`).
extern "C" fn live_window(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    log_line(&format!("vkback live: the title's window {:#x} (client {}x{})", c.a[0], c.a[1], c.a[2]));
    #[cfg(feature = "vkback")]
    vkback::present::set_game_window(c.a[0]);
    xuma_render::present::set_window(c.a[0]);
    c.ret = 0;
    0
}

extern "C" fn cpu_read_slow(args: *mut c_void) -> i32 {
    entry(args, |c, m| {
        m.kinds_in(c.a[0] as usize, c.a[1]).iter().any(|k| matches!(k, Kind::Vram | Kind::GttWriteCombined)) as i64
    })
}

/// The ranges the renderer wants guarded (`xuma_liveproto::texwatch::GUARD_REQUESTS`).
extern "C" fn live_guards(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let out = c.a[0] as *mut u64;
    let v = xuma_liveproto::texwatch::take_requests(c.a[1] as usize);
    for (i, &(a, n)) in v.iter().enumerate() {
        unsafe {
            *out.add(2 * i) = a;
            *out.add(2 * i + 1) = n;
        }
    }
    c.ret = v.len() as i64;
    0
}

extern "C" fn live_stats(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    c.o[0] = QUEUED.load(Relaxed);
    c.o[1] = HANDLED.load(Relaxed);
    c.o[2] = STOPPED.load(Relaxed) as u64;
    c.o[3] = DRAWS.load(Relaxed);
    c.o[4] = BUSY_US.load(Relaxed);
    c.o[5] = GPU_BUSY_US.load(Relaxed) | (DISPATCHES.load(Relaxed) << 40);
    c.ret = 0;
    0
}

// ---- standalone: fences from the timeline -----------------------------------------------------

static DRAWS: AtomicU64 = AtomicU64::new(0);
static SIGNALS: AtomicU64 = AtomicU64::new(0);
static REACHED: AtomicU64 = AtomicU64::new(0);
static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static BUSY_US: AtomicU64 = AtomicU64::new(0);
/// Time with GPU work outstanding: the sum over submits of (done - max(submitted, previous done)).
static GPU_BUSY_US: AtomicU64 = AtomicU64::new(0);


#[derive(Default)]
struct Fences {
    /// Submits not seen done yet: (serial, when).
    submits: std::collections::VecDeque<(u64, std::time::Instant)>,
    /// Queue signals not reached yet: (serial, fence, value), in order.
    signals: std::collections::VecDeque<(u64, u64, u64)>,
    /// Reached, not yet handed to the title's side: (fence, value).
    ready: Vec<(u64, u64)>,
    /// Timestamps to write once the timeline reaches their serial (vkback `stamps`).
    stamps: std::collections::VecDeque<(u64, (u64, u8, u32, u64))>,
    done: u64,
}

/// The process is ending (xuma-gpu-vk `bridge::close`, before it waits for the calls under way):
/// every wait a call can be in inside the bridge ends now. Events are refused from here on
/// (`STOPPED`), the title's CPU-sync and remap waits are released (their stops), and the fence
/// waiters are woken. The renderer's own thread is not a call: it goes on, and nobody waits for it.
pub fn ending() {
    STOPPED.store(true, Relaxed);
    xuma_liveproto::cpusync::stop();
    xuma_liveproto::maporder::stop();
    fence_state().1.notify_all();
}

fn fence_state() -> &'static (Mutex<Fences>, std::sync::Condvar) {
    static S: OnceLock<(Mutex<Fences>, std::sync::Condvar)> = OnceLock::new();
    S.get_or_init(Default::default)
}

/// Waits for each submit's serial on the timeline; moves the signals it reaches to `ready`.
fn watcher(dev: ash::Device, timeline: vk::Semaphore) {
    let (m, cv) = fence_state();
    let mut last_done = std::time::Instant::now();
    loop {
        let next = {
            let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                let done = f.done;
                // Timestamps of completed work first, then the fences behind it: xuma-gpu-vk writes
                // them (as the D3D12 path does when a list has run, with its clocks) before it moves
                // the fences that follow in `ready`. A stamp is the pair (DONE_STAMP_GPU or
                // DONE_STAMP_SYSTEM, address).
                while f.stamps.front().is_some_and(|s| s.0 <= done) {
                    let (_, (address, kind, count, stride)) = f.stamps.pop_front().unwrap();
                    let tag = if kind == 2 { DONE_STAMP_SYSTEM } else { DONE_STAMP_GPU };
                    for i in 0..u64::from(count) {
                        f.ready.push((tag, address + i * stride));
                    }
                }
                // C0's in-flight book follows the timeline before a fence is answered: when the
                // title sees its fence, the work behind it is no longer "submitted, not
                // completed" (the title may free its memory at once; the renderer's own
                // retirement comes at its next submission).
                if f.signals.front().is_some_and(|s| s.0 <= done) && done != u64::MAX {
                    umem::inflight::retire(done);
                }
                while f.signals.front().is_some_and(|s| s.0 <= done) {
                    let (_, fence, value) = f.signals.pop_front().unwrap();
                    REACHED.fetch_add(1, Relaxed);
                    f.ready.push((fence, value));
                }
                if !f.ready.is_empty() {
                    cv.notify_all();
                }
                if let Some(&(s, _)) = f.submits.front() {
                    break s;
                }
                f = cv.wait_timeout(f, std::time::Duration::from_millis(5)).unwrap_or_else(|p| p.into_inner()).0;
            }
        };
        let sems = [timeline];
        let vals = [next];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
        match unsafe { dev.wait_semaphores(&info, 50_000_000) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => continue,
            Err(e) => {
                log_line(&format!("vkback live: timeline wait failed ({e}); fences are answered at once from now on"));
                let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
                f.done = u64::MAX;
                f.submits.clear();
                continue;
            }
        }
        let now = std::time::Instant::now();
        let reached = unsafe { dev.get_semaphore_counter_value(timeline) }.unwrap_or(next).max(next);
        xuma_liveproto::lat::ev("reached", reached, next);
        // C9.4 (vkback slotstable.rs): the records the completed submissions' calls read are
        // compared with title memory before the title can learn of the completion (`f.done`
        // moves the fences behind it).
        #[cfg(feature = "vkback")]
        vkback::slotstable::completed(reached);
        let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
        while let Some(&(s, at)) = f.submits.front() {
            if s > reached {
                break;
            }
            f.submits.pop_front();
            let from = at.max(last_done);
            GPU_BUSY_US.fetch_add(now.saturating_duration_since(from).as_micros() as u64, Relaxed);
            last_done = now;
        }
        f.done = f.done.max(reached);
        cv.notify_all();
    }
}

extern "C" fn live_done(args: *mut c_void) -> i32 {
    let c = unsafe { &mut *(args as *mut Call) };
    let (m, cv) = fence_state();
    let out = c.a[0] as *mut u64;
    let cap = c.a[1] as usize;
    let wait = std::time::Duration::from_millis(c.a[2]);
    let mut f = m.lock().unwrap_or_else(|p| p.into_inner());
    if cap == 0 {
        // Counters: signals seen, reached, submits pending, last serial done.
        c.o[0] = SIGNALS.load(Relaxed);
        c.o[1] = REACHED.load(Relaxed);
        c.o[2] = f.submits.len() as u64;
        c.o[3] = f.done;
        c.o[4] = f.signals.len() as u64;
        c.ret = 0;
        return 0;
    }
    if f.ready.is_empty() {
        f = cv.wait_timeout(f, wait).unwrap_or_else(|p| p.into_inner()).0;
    }
    let n = f.ready.len().min(cap);
    if n > 0 {
        xuma_liveproto::lat::ev("handed", n as u64, f.ready[0].0);
    }
    for (i, (fence, value)) in f.ready.drain(..n).enumerate() {
        unsafe {
            *out.add(2 * i) = fence;
            *out.add(2 * i + 1) = value;
        }
    }
    c.ret = n as i64;
    0
}
