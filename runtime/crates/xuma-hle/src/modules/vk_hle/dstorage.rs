//! The console's DirectStorage (`XCRDAPI.dll`): a factory that opens files
//! and creates request queues and status arrays the title polls. Its
//! interfaces have grown since 2020 (new interface ids, new slots); the
//! slots here are the ones the title calls, read from its call
//! sites. Slots nobody has needed yet log their offset.
//!
//! A request starts once it is submitted, not before: the title maps the
//! pages a batch is read into, and fills in their page lists, in its own
//! submit (`submit`).
//!
//! Submitted requests of every queue run on one pool of workers, as the
//! console's hardware runs them: in parallel, started in queue order,
//! queues served by weighted round robin over their priorities (about 10x
//! per level, counted in bytes), with at most the staging buffer's worth of
//! compressed source in flight. Each request reads its source (a file or
//! memory), inflates zlib data and/or unpacks BCPack data, and writes the
//! destination (an address, or physical pages). Completion is what stays
//! in order: a status entry is written once every request enqueued before
//! it on its queue has finished, with the first failure (in queue order)
//! since the previous status entry, or success.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::windows::fs::FileExt;
use std::os::windows::io::FromRawHandle;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use xuma_formats::bcpack::{self, Tables};

use crate::modules::files;
use crate::modules::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use crate::modules::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};

/// The factory interface the title asks for.
const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)`: the source ends early.
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INVALID_DATA)`: a bad compressed stream.
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub extern "system" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

/// One of our objects with state: the runtime's object header (method
/// table first), a reference count, then `T`.
#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "system" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "system" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

/// `HRESULT_FROM_WIN32` of a host error.
fn from_win32(error: &std::io::Error) -> HRESULT {
    error
        .raw_os_error()
        .map_or(E_INVALIDARG, |e| (0x8007_0000 | (e as u32 & 0xffff)) as i32)
}

// The factory.

type Factory = *const Object;

/// Opens `path` for reading; the file object owns the handle.
extern "system" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    // Goes through `files`, so paths on our virtual drives work too.
    let handle = files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let error = std::io::Error::last_os_error();
        tracing::warn!(path = name, %error, "dstorage: opening a file failed");
        return from_win32(&error);
    }
    let kept = name.clone();
    tracing::info!(path = name, iid = iid_text(iid), "dstorage: file opened");
    // SAFETY: a handle we just opened and nobody else owns.
    let file = unsafe { std::fs::File::from_raw_handle(handle) };
    let files = Files::new(file, Io::chosen());
    let file = Instance::create(Object::new("dstorage file", &FILE_VTABLE), File { files });
    if stream_log::on() {
        stream_log::line(format_args!("F\t{:x}\t{kept}", file as usize));
    }
    WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner()).push((file as usize, kept));
    put(out, file)
}

/// `(capacity, name, iid, out)`.
extern "system" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::info!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let written = (0..capacity).map(|_| AtomicU64::new(0)).collect();
    let uses = (0..capacity).map(|_| AtomicU32::new(0)).collect();
    let failed = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries, written, uses, failed },
    );
    put(out, array)
}

/// The queue's description: as in 2020 (source type, capacity, priority,
/// name), plus a field the title sets to 1.
#[repr(C)]
#[derive(Clone, Copy)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "system" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id, desc: *desc }),
    )
}

/// The title asks for 32 MiB and stops if this fails.
extern "system" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    tracing::info!(size, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = u64::from(size);
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

// Files.

struct File {
    files: Files,
}

/// How files are read (`XUMA_DSTORAGE_IO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Io {
    /// `one`: all workers through the one handle, as before. The host does
    /// the reads of a handle one after the other.
    One,
    /// `handles`: a handle for each worker.
    Handles,
    /// `overlapped`: one handle, whose reads the host does side by side.
    Overlapped,
    /// `direct`: a handle for each worker, past the host's file cache.
    Direct,
}

impl Io {
    fn chosen() -> Io {
        static CHOSEN: OnceLock<Io> = OnceLock::new();
        *CHOSEN.get_or_init(|| {
            let io = match xuma_core::env::var("XUMA_DSTORAGE_IO").as_deref().map(str::trim) {
                Some("one") => Io::One,
                Some("handles") => Io::Handles,
                Some("overlapped") => Io::Overlapped,
                Some("direct") => Io::Direct,
                _ => Io::DEFAULT,
            };
            tracing::info!(?io, "dstorage: how files are read (XUMA_DSTORAGE_IO)");
            io
        })
    }

    const DEFAULT: Io = Io::Handles;
}

/// A file as the workers read it: the handle the title opened, and those
/// made from it when a worker first reads.
struct Files {
    first: std::fs::File,
    others: Box<[OnceLock<Option<std::fs::File>>]>,
    io: Io,
}

impl Files {
    fn new(first: std::fs::File, io: Io) -> Files {
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let others = match io {
            Io::One => 0,
            Io::Overlapped => 1,
            Io::Handles | Io::Direct => workers,
        };
        Files { first, others: (0..others).map(|_| OnceLock::new()).collect(), io }
    }

    #[cfg(test)]
    fn open_for_test(path: &str, io: Io) -> Files {
        Files::new(std::fs::File::open(path).unwrap(), io)
    }

    /// Reads at `offset`; as [`FileExt::seek_read`].
    fn read_at(&self, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
        use windows_sys::Win32::Storage::FileSystem::{FILE_FLAG_NO_BUFFERING, FILE_FLAG_OVERLAPPED};
        let flags = match self.io {
            Io::One | Io::Handles => 0,
            Io::Overlapped => FILE_FLAG_OVERLAPPED,
            Io::Direct => FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING,
        };
        let other = match self.others.len() {
            0 => None,
            n => self.others[this_thread() % n].get_or_init(|| reopen(&self.first, flags)).as_ref(),
        };
        match (other, self.io) {
            (Some(file), Io::Overlapped) => read_overlapped(file, out, offset),
            (Some(file), Io::Direct) => read_direct(file, out, offset),
            (file, _) => file.unwrap_or(&self.first).seek_read(out, offset),
        }
    }
}

/// A number for this thread: 0 for the first that asks, and so on.
fn this_thread() -> usize {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    thread_local! {
        static NUMBER: usize = NEXT.fetch_add(1, Ordering::Relaxed) as usize;
    }
    NUMBER.with(|n| *n)
}

/// Another handle to `file`, for reading; `None` if the host gives none
/// (then the first one is used).
fn reopen(file: &std::fs::File, flags: u32) -> Option<std::fs::File> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{GENERIC_READ, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{FILE_SHARE_READ, ReOpenFile};
    // SAFETY: a file we hold open.
    let handle = unsafe { ReOpenFile(file.as_raw_handle(), GENERIC_READ, FILE_SHARE_READ, flags) };
    if handle == INVALID_HANDLE_VALUE {
        tracing::warn!(error = %std::io::Error::last_os_error(), flags, "dstorage: a file could not be opened again");
        return None;
    }
    // SAFETY: a handle just opened, ours alone.
    Some(unsafe { std::fs::File::from_raw_handle(handle) })
}

/// A read through a handle opened for overlapped reads, waited for.
fn read_overlapped(file: &std::fs::File, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{CloseHandle, ERROR_HANDLE_EOF, ERROR_IO_PENDING, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::ReadFile;
    use windows_sys::Win32::System::IO::{GetOverlappedResult, OVERLAPPED};
    use windows_sys::Win32::System::Threading::CreateEventW;
    /// Set when this thread's read is done.
    struct Event(HANDLE);
    impl Drop for Event {
        fn drop(&mut self) {
            // SAFETY: our own event.
            unsafe { CloseHandle(self.0) };
        }
    }
    thread_local! {
        static DONE: Event =
            // SAFETY: a plain manual-reset event.
            Event(unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) });
    }
    DONE.with(|done| {
        if done.0.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let mut overlapped = OVERLAPPED { hEvent: done.0, ..Default::default() };
        overlapped.Anonymous.Anonymous.Offset = offset as u32;
        overlapped.Anonymous.Anonymous.OffsetHigh = (offset >> 32) as u32;
        let len = out.len().min(1 << 30) as u32;
        let mut n = 0;
        // SAFETY: `out` and `overlapped` stay until the read is done, which
        // is waited for.
        let mut read = unsafe {
            ReadFile(file.as_raw_handle(), out.as_mut_ptr(), len, std::ptr::null_mut(), &mut overlapped)
        } != 0;
        let mut error = std::io::Error::last_os_error();
        if read || error.raw_os_error() == Some(ERROR_IO_PENDING as i32) {
            // SAFETY: as above.
            read = unsafe { GetOverlappedResult(file.as_raw_handle(), &overlapped, &mut n, 1) } != 0;
            error = std::io::Error::last_os_error();
        }
        match error.raw_os_error() {
            _ if read => Ok(n as usize),
            Some(code) if code == ERROR_HANDLE_EOF as i32 => Ok(0),
            _ => Err(error),
        }
    })
}

/// A read past the file cache: of the whole sectors around the bytes, into
/// a buffer of this thread's, unless `out` takes them as they are.
fn read_direct(file: &std::fs::File, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
    /// Every disk's sectors are at most this; offsets, sizes and addresses
    /// are multiples of it.
    const SECTOR: usize = 4096;
    /// Read at a time.
    const MOST: usize = 1 << 20;
    let sector = SECTOR as u64;
    if offset % sector == 0 && out.len() % SECTOR == 0 && out.as_ptr() as usize % SECTOR == 0 {
        return read_overlapped(file, out, offset);
    }
    thread_local! {
        static BUFFER: std::cell::RefCell<Vec<u8>> = std::cell::RefCell::new(vec![0; MOST + SECTOR]);
    }
    BUFFER.with_borrow_mut(|buffer| {
        let skip = buffer.as_ptr().align_offset(SECTOR);
        let before = (offset % sector) as usize;
        let len = (before + out.len()).next_multiple_of(SECTOR).min(MOST);
        let aligned = &mut buffer[skip..skip + len];
        let read = read_overlapped(file, aligned, offset - before as u64)?;
        let n = read.saturating_sub(before).min(out.len());
        out[..n].copy_from_slice(&aligned[before..before + n]);
        Ok(n)
    })
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);

// Status arrays.

struct StatusArray {
    entries: Box<[AtomicI32]>,
    /// For the log: when each entry was written ([`stream_log::now`]); 0
    /// once the title has seen it.
    written: Box<[AtomicU64]>,
    /// M3 (memory-architecture-study.md 2.4, test T8.3): enqueued uses of each entry not written yet.
    /// An entry enqueued again while pending stays pending until its last use is written, so the
    /// title never reads it complete while a request before that use is still landing.
    uses: Box<[AtomicU32]>,
    /// The first failure of an earlier use, carried to the last one.
    failed: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

/// The result of the requests before entry `index`: pending, the first
/// failure, or success.
extern "system" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never
/// reads the result itself.
extern "system" fn is_complete(this: Array, index: u32) -> bool {
    let done = status_result(this, index) != E_PENDING;
    if done && stream_log::on() {
        // SAFETY: as above.
        let written = &unsafe { &*this }.state.written;
        if let Some(at) = written.get(index as usize).map(|w| w.swap(0, Ordering::Relaxed)).filter(|&at| at != 0) {
            stream_log::line(format_args!("P\t{:x}\t{at}\t{}", this as usize, stream_log::now()));
        }
    }
    done
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);

// Queues.

/// A queue object: its lane in the scheduler.
struct Queue {
    id: u64,
    /// DS-4: its description, for `Query`.
    desc: QueueDesc,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

/// Every queue's requests, run by a pool of workers.
struct Scheduler {
    lanes: Mutex<Lanes>,
    /// Requests to start, or staging space freed.
    work: Condvar,
    /// A request finished (for full queues and `close`).
    finished: Condvar,
}

/// Priority weights per class (low, normal, high and real-time), as the
/// console's: about 10x per level, counted against request sizes.
const COST: [u64; 3] = [100, 10, 1];
/// The console's default staging buffer.
const STAGING: u64 = 32 << 20;

struct Lanes {
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    /// Submission order over all queues.
    next_seq: u64,
    /// Bytes of staging held by running requests, and the limit.
    staged: u64,
    staging: u64,
    /// A start waited for staging space since the last finish.
    starved: bool,
    /// Weighted round robin: each class's virtual time (bytes × cost), and
    /// the time of the last start; within a class, the lane clock of the
    /// last start.
    clock: [u64; 3],
    now: u64,
    lane_now: [u64; 3],
    /// Since the last debug summary: requests, bytes written, time spent
    /// running them.
    done: (u64, u64, std::time::Duration),
    refused: u64,
    /// BCPack bytes written and time spent on them.
    bcpack: (u64, std::time::Duration),
    since: Option<std::time::Instant>,
}

/// A queue's requests in the scheduler.
struct Lane {
    class: usize,
    capacity: usize,
    /// Bytes started, for round robin among the lanes of a class.
    clock: u64,
    /// Enqueued, not yet submitted.
    unsubmitted: Vec<Command>,
    /// Submitted, by sequence number: reads not started, status entries
    /// not written, reads running, and failures not yet reported.
    reads: VecDeque<(u64, Read)>,
    statuses: VecDeque<(u64, Status)>,
    /// DS-3: fence signals and events, in the same order as the status entries (by sequence).
    marks: VecDeque<(u64, Mark)>,
    /// DS-3: failed requests since the error record was last retrieved, the first of them, and the
    /// queue's error event (made at the first failure; set at each).
    error_count: u32,
    first_error: Option<(HRESULT, Request)>,
    error_event: usize,
    running: BTreeSet<u64>,
    /// M3 (study 2.4, test T8.2): the address destinations running requests write, by sequence: a read
    /// over bytes an earlier read of the queue still writes waits for it (requests of one queue land
    /// in enqueue order where they overlap).
    writing: BTreeMap<u64, (usize, usize)>,
    /// DS-2: the physical footprint of each submitted read (`footprint`, made at the title's Submit,
    /// where its page list is valid), until it is done.
    prints: HashMap<u64, admit::Print>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
}

/// The bytes an address-destination request writes (None: page lists, which are not by address).
fn destination_range(request: &Request) -> Option<(usize, usize)> {
    if request.options & PAGE_DESTINATION != 0 || request.destination.is_null() {
        return None;
    }
    let s = request.destination as usize;
    Some((s, s + request.destination_size.max(request.source_size) as usize))
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

/// A read a worker runs.
struct Job {
    lane: u64,
    /// Its queue's priority class (0 low, 1 normal, 2 high).
    class: usize,
    seq: u64,
    request: Request,
    note: Note,
    staging: u64,
    /// For the log: workers running a request, and reads waiting, when this
    /// one started.
    running: u32,
    waiting: u32,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

/// The scheduler, with its workers started on first use; `None` if not
/// even one worker could start.
fn scheduler() -> Option<&'static Scheduler> {
    static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes {
                    lanes: HashMap::new(),
                    next_id: 0,
                    next_seq: 0,
                    staged: 0,
                    staging: STAGING,
                    starved: false,
                    clock: [0; 3],
                    now: 0,
                    lane_now: [0; 3],
                    done: Default::default(),
                    refused: 0,
                    bcpack: Default::default(),
                    since: None,
                }),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get());
        let started = (0..workers)
            .filter(|i| {
                std::thread::Builder::new()
                    .name(format!("dstorage {i}"))
                    .spawn(|| work(scheduler))
                    .is_ok()
            })
            .count();
        tracing::info!(workers = started, "dstorage: workers");
    });
    Some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The walls trace (`XUMA_WALLS_TRACE`): 0 or unset: off; 1: a line for
/// every read request that fails, with its file; 2: for every request (the
/// list of a launch's reads, by file and offset, is what a launch with the
/// first room's walls and one without are compared by).
fn walls_trace() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| xuma_core::env::parse::<u8>("XUMA_WALLS_TRACE").unwrap_or(0))
}

/// The files opened, by the address of our file object, with their paths
/// (for the walls trace: a request names its file by that address).
static WALLS_FILES: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

/// The walls trace's line for a request that is done.
fn walls_request(request: &Request, result: &Result<(), HRESULT>, started: std::time::Instant) {
    let level = walls_trace();
    if level == 0 || (level == 1 && result.is_ok()) {
        return;
    }
    let file = if request.options & MEMORY_SOURCE != 0 {
        "memory".to_string()
    } else {
        let files = WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner());
        let source = request.source as usize;
        files.iter().find(|f| f.0 == source).map_or_else(|| "?".to_string(), |f| f.1.clone())
    };
    let hr = match result {
        Ok(()) => 0,
        Err(hr) => *hr as u32,
    };
    tracing::info!(
        file,
        offset = request.offset,
        source_size = request.source_size,
        destination_size = request.destination_size,
        to_pages = request.options & PAGE_DESTINATION != 0,
        options = format_args!("{:#x}", request.options),
        ms = started.elapsed().as_millis() as u64,
        ok = result.is_ok(),
        hr = format_args!("{hr:#010x}"),
        "walls trace: a read request is done"
    );
}

pub(crate) mod stream_log;
mod admit;
use stream_log::{Stage, timed};

/// A worker: runs the next read of the most deserving queue.
fn work(scheduler: &'static Scheduler) {
    let mut lanes = scheduler.lock();
    loop {
        let Some(job) = lanes.start() else {
            lanes = scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner());
            continue;
        };
        drop(lanes);
        let started = std::time::Instant::now();
        let waits_before = if stream_log::on() { xuma_gpu_vk::lock_waits() } else { [0; 2] };
        let traced = Traced::start(&job);
        let reading = xuma_gpu_vk::timeline::span("streaming: a request");
        kept::current(job.lane, job.seq);
        check_destination_identity(&job.request, &job.note);
        let result = execute(&job.request);
        reading.end();
        if result.is_ok() && let Some((s, e)) = destination_range(&job.request) {
            super::e1watch::after_ds_write(s, e - s);
        }
        // Contract C8 (docs/xuma/CONTRACTS.md): the bytes were reported where they were written, by
        // the pre-write entry's publication (`into_destination`, `into_pages`: every object
        // derived from them learns it by the bytes written and through every address that shows
        // those pages; a request that failed part way is reported for its whole destination).
        // `XUMA_TEXPATH=1` notes when the request was enqueued, started and done.
        {
            let bytes = u64::from(job.request.destination_size);
            match destination_range(&job.request) {
                Some((s, e)) => {
                    umem::texpath::ds_done(job.note.enqueued, started, umem::texpath::Dest::Range(s as u64, (e - s) as u64), bytes, job.class);
                }
                None if !job.request.destination.is_null() => {
                    let offset = (job.request.page_offset & 0xffff) as usize;
                    let pages = read_list(job.request.destination.cast(), offset, job.request.destination_size as usize);
                    umem::texpath::ds_done(job.note.enqueued, started, umem::texpath::Dest::Pages(&pages), bytes, job.class);
                }
                None => {}
            }
        }
        walls_request(&job.request, &result, started);
        if let Some(traced) = traced {
            traced.end(&job, &result);
        }
        let ok = result;
        lanes = timed(Stage::Lock, || scheduler.lock());
        lanes.finish(&job, result);
        lanes.count(&job, started);
        // Staging freed, or a read that waited for this one's bytes (M3 order) may start now.
        let waited = lanes.lanes.values().any(|l| !l.reads.is_empty());
        if std::mem::take(&mut lanes.starved) | waited {
            scheduler.work.notify_all();
        }
        scheduler.finished.notify_all();
        let stages = stream_log::take_stages(waits_before);
        if stream_log::on() {
            // Not under the scheduler's lock.
            drop(lanes);
            stream_log::request(&job, started, &ok, &stages);
            lanes = scheduler.lock();
        }
    }
}

impl Lanes {
    /// Counts a finished request; every 5 s a debug line sums them up.
    fn count(&mut self, job: &Job, started: std::time::Instant) {
        let (requests, bytes, busy) = &mut self.done;
        *requests += 1;
        *bytes += u64::from(job.request.destination_size);
        *busy += started.elapsed();
        if job.request.options & BCPACK != 0 {
            self.bcpack.0 += u64::from(job.request.destination_size);
            self.bcpack.1 += started.elapsed();
        }
        let since = *self.since.get_or_insert(started);
        let elapsed = since.elapsed();
        if elapsed.as_secs() >= 5 {
            let waiting: usize = self.lanes.values().map(|l| l.reads.len()).sum();
            let reading = READING.swap(0, Ordering::Relaxed) as f64 / 1e9;
            tracing::debug!(
                requests = *requests,
                mb_per_s = format_args!("{:.1}", *bytes as f64 / elapsed.as_secs_f64() / 1e6),
                busy_workers = format_args!("{:.2}", busy.as_secs_f64() / elapsed.as_secs_f64()),
                reading_workers = format_args!("{:.2}", reading / elapsed.as_secs_f64()),
                staging_waits = std::mem::take(&mut self.refused),
                bcpack_mb = self.bcpack.0 / 1_000_000,
                bcpack_workers = format_args!("{:.2}", self.bcpack.1.as_secs_f64() / elapsed.as_secs_f64()),
                waiting,
                "dstorage: last {:.1} s",
                elapsed.as_secs_f64()
            );
            self.done = Default::default();
            self.bcpack = Default::default();
            self.since = None;
        }
    }

    /// Starts the next read of the class with the least virtual time, from
    /// its lane that has started the fewest bytes, if the staging buffer
    /// has room for it (or nothing else holds any).
    fn start(&mut self) -> Option<Job> {
        // DS-2: across all queues by physical footprint (`admit::startable_across`).
        let waiting: Vec<(u64, Vec<(u64, &admit::Print)>)> = self.lanes.iter().filter(|(_, l)| !l.reads.is_empty()).map(|(&id, l)| (id, l.reads.iter().take(admit::SCAN).filter_map(|(s, _)| Some((*s, l.prints.get(s)?))).collect())).collect();
        let running: Vec<&admit::Print> = self.lanes.values().flat_map(|l| l.running.iter().filter_map(|s| l.prints.get(s))).collect();
        let can: HashMap<u64, usize> = admit::startable_across(&waiting, &running).into_iter().collect();
        drop(waiting);
        drop(running);
        let busy = || self.lanes.iter().filter_map(|(id, l)| Some((id, l, *can.get(id)?)));
        let (_, class) = busy().map(|(_, l, _)| (self.clock[l.class], l.class)).min()?;
        let (_, _, id, at) = busy()
            .filter(|(_, l, _)| l.class == class)
            .filter_map(|(&id, l, at)| Some((l.clock, l.reads.get(at)?.0, id, at)))
            .min()?;
        // DS-0: two queues writing the same bytes at once land in no defined order (DS-2 orders them
        // by physical identity); until then, said aloud.
        if let Some((s, e)) = self.lanes.get(&id).and_then(|l| l.reads.get(at)).and_then(|(_, r)| destination_range(&r.request)) {
            let other = self.lanes.iter().filter(|(l, _)| **l != id).flat_map(|(&l, ln)| ln.writing.values().map(move |&(os, oe)| (l, os, oe))).find(|&(_, os, oe)| os < e && s < oe);
            if let Some((l, os, oe)) = other {
                crate::loud::fail("DS-0: two DirectStorage queues write the same bytes at once", || format!("queue {id:#x} {s:#x}..{e:#x}, queue {l:#x} {os:#x}..{oe:#x}"));
            }
        }
        let lane = self.lanes.get_mut(&id)?;
        let &(seq, Read { request, note }) = lane.reads.get(at)?;
        let staging = staging_bytes(&request);
        if self.staged > 0 && self.staged + staging > self.staging {
            self.starved = true;
            self.refused += 1;
            stream_log::REFUSED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        lane.reads.remove(at);
        lane.running.insert(seq);
        if let Some(r) = destination_range(&request) {
            lane.writing.insert(seq, r);
        }
        self.staged += staging;
        let running = stream_log::RUNNING.fetch_add(1, Ordering::Relaxed);
        let waiting = stream_log::WAITING.fetch_sub(1, Ordering::Relaxed).saturating_sub(1);
        stream_log::STAGED.store(self.staged, Ordering::Relaxed);
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        Some(Job {
            lane: id,
            class,
            seq,
            request,
            note,
            staging,
            running,
            waiting,
        })
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) {
        release_source(&job.request);
        self.staged -= job.staging;
        stream_log::RUNNING.fetch_sub(1, Ordering::Relaxed);
        stream_log::STAGED.store(self.staged, Ordering::Relaxed);
        if let Some(lane) = self.lanes.get_mut(&job.lane) {
            lane.running.remove(&job.seq);
            lane.writing.remove(&job.seq);
            if let Some(print) = lane.prints.remove(&job.seq) {
                umem::ledger::lock().unlease(&leased_pages(&print));
            }
            if let Err(hr) = result {
                lane.failures.insert(job.seq, hr);
                // DS-3: the error record and event.
                lane.error_count += 1;
                if lane.first_error.is_none() {
                    lane.first_error = Some((hr, job.request));
                }
                if lane.error_event == 0 {
                    // SAFETY: a manual-reset event of ours.
                    lane.error_event = unsafe { windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) } as usize;
                }
                // SAFETY: our own event.
                unsafe { windows_sys::Win32::System::Threading::SetEvent(lane.error_event as windows_sys::Win32::Foundation::HANDLE) };
            }
            lane.flush();
        }
    }

    /// Moves a queue's enqueued commands to the workers; `early` when the
    /// title has not asked for it ([`queue`]).
    fn submit(&mut self, id: u64, early: bool) {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return;
        };
        if lane.reads.is_empty() {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        trace_batch(id, &lane.unsubmitted, early);
        for command in std::mem::take(&mut lane.unsubmitted) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(mut read) => {
                    read.note.submitted(&read.request, early);
                    let print = footprint(&read.request);
                    // DS-2 (C0): its pages are under a write lease until its report.
                    umem::ledger::lock().lease(&leased_pages(&print));
                    lane.prints.insert(seq, print);
                    lane.reads.push_back((seq, read));
                    stream_log::WAITING.fetch_add(1, Ordering::Relaxed);
                }
                Command::Status(status) => lane.statuses.push_back((seq, status)),
                Command::Mark(mark) => lane.marks.push_back((seq, mark)),
            }
        }
        lane.flush();
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 1).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            marks: VecDeque::new(),
            error_count: 0,
            first_error: None,
            error_event: 0,
            running: BTreeSet::new(),
            writing: BTreeMap::new(),
            prints: HashMap::default(),
            failures: BTreeMap::new(),
            closed: false,
        }
    }

    /// DS-4: reads not started whose `tag & mask == value` are dropped: unsubmitted ones vanish (no
    /// status covers them yet), submitted ones are dropped too; their file references and write
    /// leases go. The console's contract: a cancelled request may or may not do its read, and is
    /// counted as a failure neither in a status entry nor in the error record, so the status after
    /// it reports the other requests only. Returns how many submitted reads were dropped.
    fn cancel(&mut self, mask: u64, value: u64) -> u32 {
        let matches = |r: &Request| r.tag & mask == value;
        self.unsubmitted.retain(|c| match c {
            Command::Read(r) if matches(&r.request) => {
                release_source(&r.request);
                false
            }
            _ => true,
        });
        let mut dropped = 0u32;
        let mut kept = VecDeque::new();
        for (seq, r) in std::mem::take(&mut self.reads) {
            if matches(&r.request) {
                release_source(&r.request);
                if let Some(print) = self.prints.remove(&seq) {
                    umem::ledger::lock().unlease(&leased_pages(&print));
                }
                dropped += 1;
            } else {
                kept.push_back((seq, r));
            }
        }
        self.reads = kept;
        stream_log::WAITING.fetch_sub(dropped, Ordering::Relaxed);
        self.flush();
        dropped
    }

    /// Requests and status entries held, submitted or not.
    fn entries(&self) -> usize {
        self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.marks.len() + self.running.len()
    }

    /// Writes the status entries whose earlier reads have all finished.
    fn flush(&mut self) {
        loop {
            // DS-3: status entries and marks in one order (their sequence), each once every read
            // before it landed and was reported.
            let (s, m) = (self.statuses.front().map(|x| x.0), self.marks.front().map(|x| x.0));
            let seq = match (s, m) {
                (None, None) => return,
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (Some(a), Some(b)) => a.min(b),
            };
            let waiting = self.reads.front().map(|r| r.0);
            if waiting.into_iter().chain(self.running.first().copied()).any(|s| s < seq) {
                return;
            }
            if m == Some(seq) {
                let (_, mark) = self.marks.pop_front().expect("front");
                mark.fire();
                continue;
            }
            let Some((_, mut status)) = self.statuses.pop_front() else {
                return;
            };
            // (Its use is given back below.)
            status.counted = false;
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            if stream_log::on() {
                let at = stream_log::now();
                stream_log::line(format_args!("S\t{:x}\t{seq}\t{}\t{at}", status.array as usize, status.enqueued));
                status.written().store(at, Ordering::Relaxed);
            }
            // SAFETY: we hold a reference to the array.
            let state = &unsafe { &*status.array }.state;
            let i = status.index as usize;
            if let Some(hr) = first {
                let _ = state.failed[i].compare_exchange(S_OK, hr, Ordering::AcqRel, Ordering::Acquire);
            }
            // Every status reaches the lanes through `enqueue_status`, which counts its use: a use not
            // counted is a broken invariant, said aloud, and the entry is left as it is.
            let prev = state.uses[i].fetch_sub(1, Ordering::AcqRel);
            if prev == 0 {
                state.uses[i].store(0, Ordering::Release);
                crate::loud::fail("dstorage: a status entry written that no enqueue counted", || format!("entry {i}"));
            } else if prev == 1 {
                status.entry().store(state.failed[i].load(Ordering::Acquire), Ordering::Release);
            }
        }
    }
}

/// Staging bytes a request holds while it runs: what it buffers between
/// the file and the destination. Raw reads go straight to their
/// destination, memory sources need none (as on the console).
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: what was not started is dropped, and this waits for the
/// reads already running (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    for c in &lane.unsubmitted {
        if let Command::Read(r) = c {
            release_source(&r.request);
        }
    }
    lane.unsubmitted.clear();
    stream_log::WAITING.fetch_sub(lane.reads.len() as u32, Ordering::Relaxed);
    for (_, r) in &lane.reads {
        release_source(&r.request);
    }
    lane.reads.clear();
    let dropped: Vec<u64> = lane.prints.keys().filter(|s| !lane.running.contains(s)).copied().collect();
    for s in dropped {
        if let Some(print) = lane.prints.remove(&s) {
            umem::ledger::lock().unlease(&leased_pages(&print));
        }
    }
    lane.statuses.clear(); // releases their arrays
    lane.marks.clear();
    if lane.error_event != 0 {
        // SAFETY: the queue's own event; the queue goes.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(lane.error_event as windows_sys::Win32::Foundation::HANDLE) };
        lane.error_event = 0;
    }
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    lanes.lanes.remove(&id);
    scheduler.finished.notify_all();
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

// Request options.
/// Inflate zlib (RFC 1950) data.
const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

const PAGE: usize = 64 * 1024;

enum Command {
    Read(Read),
    Status(Status),
    /// DS-3: `EnqueueSignal` / `EnqueueSetEvent`.
    Mark(Mark),
}

/// DS-3: a fence to set to a value, or an event to set, once every read enqueued before it on its
/// queue landed and was reported (C8), in the order of the queue's status entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mark {
    Signal { fence: usize, value: u64 },
    Event(usize),
}

impl Mark {
    fn fire(self) {
        match self {
            // ID3D12Fence::Signal (slot 0x50), the title's fence object: XUMA's fence path.
            Mark::Signal { fence, value } => {
                // SAFETY: a fence object the title passed (non-null, checked at enqueue) and holds.
                let signal: extern "system" fn(*mut c_void, u64) -> HRESULT = unsafe { std::mem::transmute(*(*(fence as *const *const usize)).add(10)) };
                let hr = signal(fence as *mut c_void, value);
                if hr != S_OK {
                    crate::loud::fail("DS-3: a DirectStorage fence signal failed", || format!("fence {fence:#x} value {value}: {hr:#010x}"));
                }
            }
            // SAFETY: an event handle the title passed (non-null, checked at enqueue).
            Mark::Event(h) => unsafe {
                windows_sys::Win32::System::Threading::SetEvent(h as windows_sys::Win32::Foundation::HANDLE);
            },
        }
    }
}

/// An enqueued request, and what the trace knows of it.
#[derive(Clone, Copy)]
struct Read {
    request: Request,
    note: Note,
}

/// The streaming trace (`XUMA_DSTORAGE_TRACE`): 0 or unset: off; 1: a
/// line for every batch, and for every request whose page list, or whose
/// pages' mapping, changed when it should not have, or whose bytes another
/// running request writes too; 2: a line for every request.
fn trace() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| xuma_core::env::parse::<u8>("XUMA_DSTORAGE_TRACE").unwrap_or(0))
}

/// When a request was enqueued and submitted, and what its page list held
/// then (a hash; 0 without a list). Only filled in for the trace, but for
/// `early`.
#[derive(Clone, Copy, Default)]
struct Note {
    /// Streaming log only: what title memory showed at an address destination when it was enqueued.
    ids_enqueued: Option<(u64, [(usize, usize); 4])>,
    /// DS-0 (C0): the ledger's identity of an address destination's pages at the title's Submit (a
    /// hash of their page numbers, and how many pages it knew), checked at the write.
    ledger_at_submit: Option<(u64, u32)>,
    enqueued: Option<std::time::Instant>,
    at_enqueue: u64,
    submitted: Option<std::time::Instant>,
    at_submit: u64,
    /// Started before the title's submit.
    early: bool,
}

impl Note {
    fn enqueued(request: &Request) -> Note {
        let mut note = Note::enqueued_times(request);
        if stream_log::on() && request.options & PAGE_DESTINATION == 0 {
            note.ids_enqueued = Some(ids_print(&super::xmem::identities_at(request.destination as usize, request.destination_size as usize)));
        }
        note
    }

    fn enqueued_times(request: &Request) -> Note {
        match trace() {
            0 if stream_log::on() || umem::texpath::on() => Note { enqueued: Some(std::time::Instant::now()), ..Note::default() },
            0 => Note::default(),
            _ => Note {
                enqueued: Some(std::time::Instant::now()),
                at_enqueue: list_hash(request),
                ..Note::default()
            },
        }
    }

    fn submitted(&mut self, request: &Request, early: bool) {
        self.early = early;
        if request.options & PAGE_DESTINATION == 0 && !request.destination.is_null() {
            self.ledger_at_submit = Some(ledger_print(&ledger_ids(request.destination as usize, request.destination_size.max(request.source_size) as usize)));
        }
        if trace() > 0 || stream_log::on() {
            self.submitted = Some(std::time::Instant::now());
        }
        if trace() > 0 {
            self.at_submit = list_hash(request);
        }
    }
}

/// DS-0 (C0: identity is the ledger's): page number and generation of each 64 KiB page of
/// `[addr, addr + len)` as the ledger shows them now; None for a page it does not know.
fn ledger_ids(addr: usize, len: usize) -> Vec<Option<(u64, u32)>> {
    let base = addr & !0xffff;
    let n = (addr - base + len.max(1)).div_ceil(0x10000);
    let l = umem::ledger::lock();
    (0..n).map(|i| l.shown_at((base + i * 0x10000) as u64).map(|(num, p)| (num, p.r#gen))).collect()
}

/// DS-0: an address destination against its identity at the title's Submit, right before the write:
/// a page the ledger knew at Submit that is gone or shows another page now is a rule-32 error (the
/// bytes would go where the title no longer has its destination). Pages the ledger knows at neither
/// moment are memory it does not track (the title's plain CPU memory).
///
/// The same page shown again at the same address (unmapped and mapped again: its generation is one
/// higher) is the same destination: the console's transfer writes through the address at the write
/// and finds the same page there. vk207-vk209 reported 20-24 such remaps a run as violations.
fn check_destination_identity(request: &Request, note: &Note) {
    let Some((was, known)) = note.ledger_at_submit else { return };
    if known == 0 {
        return;
    }
    let (at, len) = (request.destination as usize, request.destination_size.max(request.source_size) as usize);
    let now = ledger_ids(at, len);
    let (h, k) = ledger_print(&now);
    if h != was {
        crate::loud::fail("DS-0 (C0): a DirectStorage destination's pages changed between the title's Submit and the write", || format!("{at:#x}+{len:#x}: {known} pages known at Submit, {k} now; now {now:?}"));
    }
}

/// A hash of a destination's ledger identities (a page the ledger does not know counts as 0) and how
/// many pages it knows.
fn ledger_print(ids: &[Option<(u64, u32)>]) -> (u64, u32) {
    let h = ids.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, id| {
        let n = id.map_or(0, |(n, _)| n);
        (h ^ n).wrapping_mul(0x0100_0000_01b3)
    });
    (h, ids.iter().filter(|i| i.is_some()).count() as u32)
}

/// DS-2: the request's physical footprint (`admit::Print`): for each page it writes, the page's
/// identity and the bytes written in it. Address destinations: the ledger's page number of each
/// page (an address it does not know stands for itself); page lists: the title's page numbers.
fn footprint(request: &Request) -> admit::Print {
    let mut out = vec![];
    if request.destination.is_null() {
        return out;
    }
    if request.options & PAGE_DESTINATION != 0 {
        let (offset, len) = Traced::bytes(request);
        let pages = read_list(request.destination.cast(), offset, len);
        let (mut at, end) = (offset, offset + len);
        while at < end {
            let i = at / PAGE;
            let hi = ((i + 1) * PAGE).min(end);
            if let Some(&n) = pages.get(i).filter(|&&n| n != 0) {
                out.push((n as u64, (at - i * PAGE) as u32, (hi - i * PAGE) as u32));
            }
            at = hi;
        }
        return out;
    }
    let s = request.destination as usize;
    let end = s + request.destination_size.max(request.source_size) as usize;
    let l = umem::ledger::lock();
    let mut at = s;
    while at < end {
        let page = at & !(PAGE - 1);
        let hi = (page + PAGE).min(end);
        let key = l.shown_at(page as u64).map_or(admit::UNTRACKED | page as u64, |(n, _)| n);
        out.push((key, (at - page) as u32, (hi - page) as u32));
        at = hi;
    }
    out
}

/// DS-2: the pages of a footprint the ledger knows (its leases).
fn leased_pages(print: &admit::Print) -> Vec<u64> {
    let mut v: Vec<u64> = print.iter().map(|p| p.0).filter(|k| k & admit::UNTRACKED == 0).collect();
    v.dedup();
    v
}

/// A hash of the page numbers a request's list holds now; 0 without one.
fn list_hash(request: &Request) -> u64 {
    list_of(request).map_or(0, |pages| {
        // FNV-1a; never 0.
        pages.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, &p| (h ^ p as u64).wrapping_mul(0x100_0000_01b3)) | 1
    })
}

/// The page numbers a request's list holds now.
fn list_of(request: &Request) -> Option<Vec<usize>> {
    (request.options & PAGE_DESTINATION != 0 && !request.destination.is_null()).then(|| {
        let (offset, len) = Traced::bytes(request);
        read_list(request.destination.cast(), offset, len)
    })
}

/// The trace's line for a batch: how much of it goes to pages, and how many
/// of those lists the title filled in since it enqueued them (its protocol:
/// most of them; a batch started `early` runs on what they held before).
fn trace_batch(queue: u64, commands: &[Command], early: bool) {
    if trace() == 0 {
        return;
    }
    let reads = || {
        commands.iter().filter_map(|c| match c {
            Command::Read(read) => Some(read),
            Command::Status(_) | Command::Mark(_) => None,
        })
    };
    let (mut to_pages, mut filled, mut empty) = (0, 0, 0);
    for read in reads().filter(|r| r.request.options & PAGE_DESTINATION != 0) {
        to_pages += 1;
        filled += usize::from(list_hash(&read.request) != read.note.at_enqueue);
        empty += usize::from(list_of(&read.request).is_some_and(|l| l.contains(&0)));
    }
    tracing::info!(
        queue,
        early,
        commands = commands.len(),
        to_pages,
        lists_filled_since_enqueued = filled,
        lists_not_filled = empty,
        oldest_ms = reads().next().and_then(|r| r.note.enqueued).map_or(0, |t| t.elapsed().as_millis() as u64),
        "dstorage trace: a batch"
    );
}

/// The bytes of pages that running requests write, for the trace: by page
/// number, the request and its bytes in the page.
type Writers = HashMap<usize, Vec<(u64, usize, usize)>>;
static WRITERS: Mutex<Option<Writers>> = Mutex::new(None);

/// A running request in the trace.
struct Traced {
    pages: Vec<usize>,
    at_start: u64,
    shown: Vec<(usize, usize)>,
}

impl Traced {
    fn start(job: &Job) -> Option<Traced> {
        if trace() == 0 {
            return None;
        }
        let at_start = list_hash(&job.request);
        let pages = list_of(&job.request).unwrap_or_default();
        let (offset, len) = Traced::bytes(&job.request);
        {
            let mut writers = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
            let writers = writers.get_or_insert_with(Writers::new);
            for (i, &page) in pages.iter().enumerate().filter(|(_, p)| **p != 0) {
                let from = offset.max(i * PAGE) - i * PAGE;
                let to = (offset + len).min((i + 1) * PAGE) - i * PAGE;
                let others = writers.entry(page).or_default();
                for &(other, a, b) in others.iter().filter(|&&(_, a, b)| a < to && from < b) {
                    tracing::warn!(
                        page,
                        from,
                        to,
                        seq = job.seq,
                        other,
                        other_from = a,
                        other_to = b,
                        "dstorage trace: two running requests write the same bytes of a page"
                    );
                }
                others.push((job.seq, from, to));
            }
        }
        let shown = super::xmem::pages_shown(&pages, offset, len);
        Some(Traced { pages, at_start, shown })
    }

    /// Where in its first page a request's destination starts, and its size.
    fn bytes(request: &Request) -> (usize, usize) {
        ((request.page_offset & 0xffff) as usize, request.destination_size as usize)
    }

    fn end(self, job: &Job, result: &Result<(), HRESULT>) {
        let (offset, len) = Traced::bytes(&job.request);
        let at_end = list_hash(&job.request);
        let moved = super::xmem::pages_shown(&self.pages, offset, len) != self.shown;
        {
            let mut writers = WRITERS.lock().unwrap_or_else(|e| e.into_inner());
            let writers = writers.get_or_insert_with(Writers::new);
            for page in &self.pages {
                if let Some(others) = writers.get_mut(page) {
                    others.retain(|w| w.0 != job.seq);
                    if others.is_empty() {
                        writers.remove(page);
                    }
                }
            }
        }
        let note = &job.note;
        // A request of the title's submit: its list is filled in by then,
        // and stays.
        let late = note.at_submit != self.at_start || self.at_start != at_end;
        if trace() < 2 && !late && !moved && !note.early && result.is_ok() {
            return;
        }
        let since = |t: Option<std::time::Instant>| t.map_or(0, |t| t.elapsed().as_millis() as u64);
        tracing::info!(
            seq = job.seq,
            queue = job.lane,
            early = note.early,
            list = format_args!("{:p}", job.request.destination),
            page_offset = job.request.page_offset,
            size = len,
            enqueued_ms_ago = since(note.enqueued),
            submitted_ms_ago = since(note.submitted),
            at_enqueue = format_args!("{:016x}", note.at_enqueue),
            at_submit = format_args!("{:016x}", note.at_submit),
            at_start = format_args!("{:016x}", self.at_start),
            at_end = format_args!("{at_end:016x}"),
            list_changed_late = late,
            mapping_changed = moved,
            first_page = self.pages.first().copied().unwrap_or(0),
            ok = result.is_ok(),
            "dstorage trace: a request"
        );
    }
}

/// A status entry to write, holding a reference on its array.
struct Status {
    array: Array,
    index: u32,
    /// For the log.
    enqueued: u64,
    /// Its entry's use is counted (`enqueue_status`) and not given back yet (`Lane::flush` writes it).
    counted: bool,
}

impl Drop for Status {
    fn drop(&mut self) {
        // DS-1: a status dropped unwritten (its queue closed) gives its use back: otherwise a later
        // use of the entry never completes.
        if self.counted {
            // SAFETY: we hold a reference to the array.
            let state = &unsafe { &*self.array }.state;
            let _ = state.uses[self.index as usize].fetch_update(Ordering::AcqRel, Ordering::Acquire, |u| u.checked_sub(1));
        }
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }

    fn written(&self) -> &AtomicU64 {
        // SAFETY: as above.
        &unsafe { &*self.array }.state.written[self.index as usize]
    }
}

extern "system" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&request) = (unsafe { request.as_ref() }) else {
        return;
    };
    let note = Note::enqueued(&request);
    // Frame flight recorder (vkback frec.rs): requests and bytes of this frame.
    xuma_gpu_vk::FRAME_IO[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    xuma_gpu_vk::FRAME_IO[1].fetch_add(u64::from(request.destination_size), std::sync::atomic::Ordering::Relaxed);
    // DS-1 (C4): a queued read holds its file until it is done or dropped (`release_source`).
    hold_source(&request);
    queue(this, Command::Read(Read { request, note }));
}

/// DS-1: a read from a file holds a reference on the file object while it is queued or running.
fn hold_source(r: &Request) {
    if r.options & MEMORY_SOURCE == 0 && !r.source.is_null() {
        add_ref_instance::<File>(r.source.cast());
    }
}

/// DS-1: the reference `hold_source` took (the read is done or dropped).
fn release_source(r: &Request) {
    if r.options & MEMORY_SOURCE == 0 && !r.source.is_null() {
        release::<File>(r.source.cast_mut().cast());
    }
}

extern "system" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    // SAFETY: as above.
    let state = &unsafe { &*array }.state;
    if state.uses[index as usize].fetch_add(1, Ordering::AcqRel) > 0 {
        static REUSED: AtomicU64 = AtomicU64::new(0);
        let n = REUSED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 10 || n.is_power_of_two() {
            tracing::info!(n, index, "dstorage: a status entry enqueued again while pending: it stays pending until its last use");
        }
    } else {
        state.failed[index as usize].store(S_OK, Ordering::Relaxed);
    }
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    let enqueued = stream_log::now();
    queue(this, Command::Status(Status { array, index, enqueued, counted: true }));
}

/// Whether a queue submits itself once half of it is enqueued
/// (`XUMA_DSTORAGE_HALF=1`), as DirectStorage for the PC does and as ours
/// did. The title's batches (up to 4,095 requests, in queues of 4,159) hold
/// more than half now and then, and it maps the pages they go to and fills
/// in their page lists in its own submit, after it has enqueued them all
/// (first the batch's mapping list, which writes the page lists, then the
/// status entry, then our submit). So 2,079 requests, three or four times
/// a load, ran on lists of page 0, or, worse, of the pages the addresses
/// had shown before: their data went into whatever those pages belonged to
/// by then, and the pages it was for stayed as they were.
fn half_submits() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| xuma_core::env::flag("XUMA_DSTORAGE_HALF"))
}

/// Adds a command to the queue; blocks while the queue is full. A queue
/// that is full of commands nobody submitted submits itself, since nothing
/// else could make room.
fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            // DS-1: a command on a closed (or unknown) queue is dropped, said aloud (a status releases
            // its array and its use; a read its file).
            crate::loud::fail("DS-1: a command enqueued on a closed DirectStorage queue (dropped)", || format!("queue {id:#x}"));
            if let Command::Read(r) = &command {
                release_source(&r.request);
            }
            return;
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        if !lane.unsubmitted.is_empty() && lane.reads.is_empty() && lane.running.is_empty() {
            let n = lane.unsubmitted.len();
            crate::loud::fail("DS-2: a DirectStorage queue full of commands the title did not submit submits itself", || format!("queue {id:#x}, {n} commands"));
            lanes.submit(id, true);
            scheduler.work.notify_all();
            continue;
        }
        lanes = scheduler
            .finished
            .wait(lanes)
            .unwrap_or_else(|e| e.into_inner());
    }
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.unsubmitted.push(command);
    if half_submits() && lane.unsubmitted.len() >= (lane.capacity / 2).max(1) {
        lanes.submit(id, true);
        scheduler.work.notify_all();
    }
}

/// The title's submit, where its page lists become valid ([`half_submits`]):
/// the pages are mapped just before, also those under addresses without a
/// list (memory only the CPU sees).
extern "system" fn submit(this: QueueRef) {
    let _called = xuma_gpu_vk::timeline::span("the title's DirectStorage Submit");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let pending = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len());
    tracing::debug!(commands = pending, "dstorage: submit");
    lanes.submit(id, false);
    scheduler.work.notify_all();
}

/// Ends the queue whatever its reference count: what was not started never
/// completes, and this returns once the reads already running have
/// finished. The title calls this, not `Release`.
extern "system" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

/// Reads, inflates and/or unpacks, and writes one request.
fn execute(request: &Request) -> Result<(), HRESULT> {
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| {
        tracing::warn!(
            options = format_args!("{options:#x}"),
            offset = request.offset,
            source_size = request.source_size,
            destination_size = request.destination_size,
            intermediate_size = request.intermediate_size,
            tag = request.tag,
            name = text(request.name),
            hr = format_args!("{:#010x}", hr as u32),
            "dstorage: request failed: {why}"
        );
        hr
    };
    if options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        if request.source_size < request.destination_size {
            crate::loud::fail("dstorage: a request wrote fewer bytes than its destination", || {
                format!("raw source of {:#x} bytes for a destination of {:#x}: the tail keeps older bytes", request.source_size, request.destination_size)
            });
        }
        into_destination(request, size, |out| read_into(request, out).map(|()| size)).map_err(|hr| fail(hr, "copying"))?;
        if kept::ledger_on() && request.options & PAGE_DESTINATION == 0 {
            // The ledger's own copy of what the read put there: the file read again into RAM (the
            // destination may be GPU memory, slow to read back).
            let mut again = vec![0u8; size];
            if read_into(request, &mut again).is_ok() {
                let kind = if request.options & MEMORY_SOURCE != 0 { kept::Kind::Memory } else { kept::Kind::Raw };
                kept::record(request.destination as usize, &again, kind);
            }
        }
        return Ok(());
    }
    let tables = if bc != 0 { Some(bcpack_tables()?) } else { None };
    let mut scratch = Scratch::take();
    let result = (|| {
        let source = read_source(request, &mut scratch.source).map_err(|hr| fail(hr, "reading the source"))?;
        // The console's order: zlib first, then BCPack.
        let source = if bc != 0 && options & ZLIB != 0 {
            let packed = Scratch::sized(&mut scratch.packed, request.intermediate_size as usize);
            let n = timed(Stage::Decode, || inflate(source, packed)).map_err(|hr| fail(hr, "zlib"))?;
            stream_dump("z", source, &packed[..n]);
            &packed[..n]
        } else {
            source
        };
        // Decoded in RAM, then copied: the destination may be GPU memory (umem: VRAM or
        // write-combined), which reads back at 0.02-0.16 GB/s, and zlib's matches read earlier
        // output (the boot's requests took minutes decoding in place on vkback standalone).
        into_destination(request, size, |out| {
            let plain = Scratch::sized(&mut scratch.plain, out.len());
            let n = timed(Stage::Decode, || match tables {
                Some(tables) => bcpack::decode(bc, source, plain, tables)
                    .map(|()| plain.len())
                    .map_err(|e| fail(INVALID_DATA, &e.to_string())),
                None => inflate(source, plain).map_err(|hr| fail(hr, "zlib")),
            })?;
            if tables.is_some() {
                stream_dump(&format!("bc{bc}"), source, &plain[..n]);
            } else {
                stream_dump("z", source, &plain[..n]);
            }
            timed(Stage::Copy, || out[..n].copy_from_slice(&plain[..n]));
            if n < size {
                crate::loud::fail("dstorage: a request wrote fewer bytes than its destination", || {
                    format!("decoded stream of {n:#x} bytes for a destination of {size:#x} (options {options:#x}): the tail keeps older bytes")
                });
            }
            if request.options & PAGE_DESTINATION == 0 {
                kept::keep(request.destination as usize, &plain[..n], size);
                kept::record(request.destination as usize, &plain[..n], kept::Kind::Decoded(options));
            }
            Ok(n)
        })
    })();
    scratch.give_back();
    result?;
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(())
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream
/// that ends short of `out` passes: the title's chunks fill it exactly, and
/// nothing says that is required.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    // zlib's matches read earlier output: `out` must be RAM, not VRAM or write-combined GTT.
    super::umem::cpu_read_ok(out.as_ptr() as usize, out.len(), "dstorage zlib decode destination");
    thread_local! {
        static INFLATE: std::cell::RefCell<zlib_rs::Inflate> =
            std::cell::RefCell::new(zlib_rs::Inflate::new(true, 15));
    }
    INFLATE.with_borrow_mut(|state| {
        state.reset(true);
        // `Inflate::decompress` cannot distinguish a valid empty stream from
        // an insufficient buffer when `avail_out == 0`, so use a 1-byte scratch
        // destination and verify `written <= out_len` afterward.
        let out_len = out.len();
        let mut scratch = [0u8; 1];
        let dest = if out_len == 0 { &mut scratch[..] } else { out };
        let (mut in_pos, mut out_pos) = (0usize, 0usize);
        let status = loop {
            match state.decompress(
                &source[in_pos..],
                &mut dest[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            ) {
                Ok(zlib_rs::Status::StreamEnd) => break Ok(zlib_rs::Status::StreamEnd),
                Ok(zlib_rs::Status::Ok) => {
                    let next_in = state.total_in() as usize;
                    let next_out = state.total_out() as usize;
                    if next_in == in_pos && next_out == out_pos {
                        break Ok(zlib_rs::Status::BufError);
                    }
                    in_pos = next_in;
                    out_pos = next_out;
                }
                other => break other,
            }
        };
        let written = state.total_out() as usize;
        match status {
            Ok(zlib_rs::Status::StreamEnd) if written <= out_len => Ok(written),
            other => {
                tracing::debug!(?other, "dstorage: zlib stream");
                Err(INVALID_DATA)
            }
        }
    })
}

/// The BCPack format's constant tables, parsed once for the process. If
/// they do not parse every BCPack request fails: one warning, then debug.
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

/// The format's tables, from `XUMA_BCPACK_TABLES`, falling back to built-in tables.
#[cfg(not(test))]
fn load_bcpack_tables() -> Result<Tables, String> {
    if let Some(path) = xuma_core::env::var_os("XUMA_BCPACK_TABLES") {
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", std::path::Path::new(&path).display()))?;
        return Tables::parse(&bytes).map_err(|e| e.to_string());
    }
    Tables::builtin().map_err(|e| e.to_string())
}

/// Tests decode streams made against tables of their own, from this folder.
#[cfg(test)]
static BCPACK_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();

#[cfg(test)]
fn use_bcpack_tables(dir: std::path::PathBuf) {
    let _ = BCPACK_DIR.set(dir);
}

#[cfg(test)]
fn load_bcpack_tables() -> Result<Tables, String> {
    let dir = BCPACK_DIR.get().ok_or("no folder set for the test tables")?;
    let bytes = std::fs::read(dir.join("tables.bin")).map_err(|e| e.to_string())?;
    Tables::parse(&bytes).map_err(|e| e.to_string())
}

/// A compressed request's source: borrowed from memory, or read from the
/// file into `buffer`.
fn read_source<'a>(request: &'a Request, buffer: &'a mut Vec<u8>) -> Result<&'a [u8], HRESULT> {
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        return Ok(unsafe { std::slice::from_raw_parts(request.source.cast(), size) });
    }
    let bytes = Scratch::sized(buffer, size);
    read_into(request, bytes)?;
    Ok(bytes)
}

/// A worker's buffers for a compressed request: the source read from the
/// file, zlib's output ahead of BCPack, and the decoded bytes before they are
/// copied into the destination. Kept from one request to the next, as
/// upstream fbfe80ed2
/// (`WorkerScratch`) does for its source and intermediate buffers; here the
/// decoded bytes' buffer too, which upstream decodes into the destination
/// directly and ours may not (see [`execute`]). A fresh buffer per request
/// costs an allocation (for big ones a host mapping and its unmapping) and a
/// page fault per 4 KiB the read or the decode first touches, on a worker
/// that should be reading or decoding. A buffer past [`Scratch::KEEP`] is let
/// go after its request, so one large request does not pin memory on every
/// worker.
///
/// Scratch buffers kept per worker (`XUMA_DSTORAGE_SCRATCH`).
#[derive(Default)]
struct Scratch {
    source: Vec<u8>,
    packed: Vec<u8>,
    plain: Vec<u8>,
}

thread_local! {
    /// This worker's [`Scratch`] between requests.
    static SCRATCH_KEPT: std::cell::Cell<Option<Box<Scratch>>> = const { std::cell::Cell::new(None) };
}

impl Scratch {
    /// The largest buffer kept after a request.
    const KEEP: usize = 8 << 20;

    /// This worker's buffers.
    fn take() -> Box<Scratch> {
        SCRATCH_KEPT.with(|k| k.take()).unwrap_or_default()
    }

    fn give_back(mut self: Box<Scratch>) {
        for buffer in [&mut self.source, &mut self.packed, &mut self.plain] {
            if buffer.capacity() > Scratch::KEEP {
                *buffer = Vec::new();
            }
        }
        SCRATCH_KEPT.with(|k| k.set(Some(self)));
    }

    /// `buffer`'s first `len` bytes, grown with zeros where it is shorter
    /// (what it held before stays; every use writes what it reads back).
    fn sized(buffer: &mut Vec<u8>, len: usize) -> &mut [u8] {
        if buffer.len() < len {
            buffer.resize(len, 0);
        }
        &mut buffer[..len]
    }
}

/// Nanoseconds workers spent reading files, for the debug summary.
static READING: AtomicU64 = AtomicU64::new(0);

/// How often a read the host refuses is tried again (about 0.25 s in all).
const READ_RETRIES: u32 = 8;

/// Fills `out` (the source size) from the request's file or memory.
fn read_into(request: &Request, out: &mut [u8]) -> Result<(), HRESULT> {
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe { std::slice::from_raw_parts(request.source.cast(), out.len()) });
        return Ok(());
    }
    // SAFETY: a file object we created; the title keeps it open.
    let files = &unsafe { &*request.source.cast::<Instance<File>>() }
        .state
        .files;
    let started = std::time::Instant::now();
    let (mut done, mut tries) = (0, 0);
    let result = loop {
        if done == out.len() {
            break Ok(());
        }
        let error = match stream_log::file_read(|| files.read_at(&mut out[done..], request.offset + done as u64)) {
            Ok(0) => break Err(END_OF_FILE),
            Ok(n) => {
                done += n;
                continue;
            }
            Err(error) => error,
        };
        // Title memory the GPU side guards again in the moment between our
        // opening it and the kernel's write fails the read (and a busy host
        // can refuse one): opened again and tried again, since the title
        // never learns of a failed read.
        tracing::warn!(
            %error,
            offset = request.offset,
            size = out.len(),
            done,
            tries,
            "dstorage: a read of the file failed"
        );
        // DS-2: no timing: said aloud, tried again at once once the destination is opened again.
        crate::loud::fail("DS-2: a DirectStorage read of its file failed (tried again)", || format!("{error} at offset {}, {} bytes, try {tries}", request.offset, out.len()));
        if tries == READ_RETRIES {
            break Err(from_win32(&error));
        }
        tries += 1;
        // (The destination was authorised for the kernel's write by the pre-write entry and is
        // left alone until its publication; opened again all the same before the next try.)
        xuma_gpu_vk::title_write_reopen(out.as_ptr() as usize + done, out.len() - done);
    };
    READING.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    result
}

/// Runs `fill` on the destination's first `len` bytes; `fill` returns how
/// many it produced. GPU-visible destinations are host memory like the
/// rest (GPU address = CPU address), so an address is written in place;
/// physical pages are too when they are consecutive pages of one
/// allocation, and otherwise go through a buffer.
fn into_destination(
    request: &Request,
    len: usize,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    if request.options & PAGE_DESTINATION == 0 {
        super::xmem::history_address_write(request.destination as usize, len);
        // Diagnostic (corruption G, 2026-12-04): an address destination under a queue-ordered remap still
        // to come (maporder): the bytes go to the pages the address shows now, not those it will show.
        static UNDER: AtomicU64 = AtomicU64::new(0);
        if let Some(seq) = xuma_gpu_vk::remap_pending_over(request.destination as u64, len as u64) {
            let n = UNDER.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 20 || n.is_power_of_two() {
                tracing::warn!(n, seq, at = format_args!("{:#x}", request.destination as u64), len, "dstorage: an address destination written before a pending page-mapping copy over it");
            }
        }
    }
    if request.options & PAGE_DESTINATION == 0 && super::xmem::no_cpu_touched(request.destination as usize, len) {
        // An address in a no-CPU view space (xmem `no_cpu_space`): nothing is mapped there for the CPU,
        // as on the console, where DirectStorage's hardware writes it. The bytes are made beside and go in
        // through the one entry point, `write_title` (the pool window), then are noted as below.
        let at = request.destination as usize;
        let mut data = vec![0u8; len];
        let n = fill(&mut data)?.min(len);
        // (`write_title` passes the pre-write entry and publishes the bytes.)
        let written = timed(Stage::Notice, || super::xmem::write_title(at, &data[..n]));
        return if written { Ok(()) } else { Err(windows_sys::Win32::Foundation::E_FAIL) };
    }
    if request.options & PAGE_DESTINATION == 0 {
        // Raw reads land through the kernel, which does not fault into the
        // GPU side's guard on title buffers; open them first, and until the
        // bytes are there. Decoded bytes are copied in by this thread, whose
        // writes fault into the guard like the title's own.
        // A request whose bytes this worker copies into a destination address
        // (decoded ones, or a memory source) skips `kernel_writing`. That call is for the kernel's
        // writes (a raw read lands through `pread`, which fails on a guarded block
        // instead of faulting into the guard); a copy by this thread faults into the
        // guard as the title's writes do, so it needs no note that keeps the renderer
        // from guarding the range again meanwhile; its guarded blocks are opened
        // ahead without one ([`xuma_gpu_vk::kernel_will_write`]: a lock-free look,
        // the guards' lock only when a block there is guarded).
        // Both take the guards' lock, which the renderer holds while it guards blocks
        // again: the workers waited 0.45 ms a request for it in the stream-in (dstor
        // m3), more than they spent decoding. The bytes are noted written after the
        // copy as before. Upstream and the D3D12 path open every address destination
        // User-space copy path for compressed/memory-source reads (`XUMA_DSTORAGE_USER_COPY`).
        let kernel = request.options & (ZLIB | BCPACK | MEMORY_SOURCE) == 0;
        // C8 step 5: the one pre-write entry, before the bytes: synchronised by page, then the
        // guarded blocks opened (for the kernel's write until the publication; for the worker's
        // copy ahead, under one take of the guards' lock, instead of a fault into the guard per
        // block during the copy: dstor n1, 0.29 ms a request).
        let by = if kernel { xuma_gpu_vk::TitleWriteBy::Kernel } else { xuma_gpu_vk::TitleWriteBy::Copy };
        let writing = timed(Stage::Notice, || xuma_gpu_vk::title_write(request.destination as usize, len, by));
        xuma_debug::watch::note(request.destination as u64, len as u64, "DirectStorage read", || format!("{by:?}, options {:#x}", request.options));
        // SAFETY: the title's destination holds `destination_size` bytes, at
        // least `len`, and nothing else writes it until completion.
        // Pass A (umem homes): the file read below is the kernel's write into title memory, which a
        // parked or watched page refuses: a user-mode read of each page first faults it home.
        let base = request.destination as usize;
        let mut a = base & !0xffff;
        while a < base + len {
            // SAFETY: the title's destination, `len` bytes from `base`.
            unsafe { std::ptr::read_volatile(a.max(base) as *const u8) };
            a += 0x10000;
        }
        let out = unsafe { std::slice::from_raw_parts_mut(request.destination.cast::<u8>(), len) };
        let filled = fill(out).map(drop);
        // Publication (a request that failed too: part of it may be there, audit P1-5d): the
        // bytes reported where they are, the guards told they landed, the renderer told the
        // write is over.
        timed(Stage::Notice, || writing.published(len));
        return filled;
    }
    let offset = (request.page_offset & 0xffff) as usize;
    let list = request.destination.cast();
    let mut pages = timed(Stage::List, || page_list(list, offset, len));
    // The title sees its destination through the pages its list names: if
    // it names others by the time the data is written, they get it as well.
    // (Said aloud: by the title's protocol a submitted request's list stays
    // as it is.)
    for _ in 0..3 {
        into_pages(&pages, offset, len, &mut fill)?;
        let now = read_list(list, offset, len);
        if now == pages || !super::xmem::pages_known(&now, offset, len) {
            break;
        }
        tracing::warn!(
            list = format_args!("{list:p}"),
            offset,
            len,
            first = pages.first(),
            first_now = now.first(),
            "dstorage: a destination's page list changed during the write; written to its new pages too"
        );
        pages = now;
    }
    Ok(())
}

/// Runs `fill` on `len` bytes of `pages`, from `offset` into the first.
fn into_pages(
    pages: &[usize],
    offset: usize,
    len: usize,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Result<(), HRESULT> {
    // C8 steps 2 and 5: the one pre-write entry, before the bytes change: synchronised by page
    // (the pages' numbers: whatever addresses show them, or none). Published when the bytes are
    // there; dropped on a failure, it publishes the whole destination (part may be written).
    let writing = timed(Stage::Notice, || super::xmem::pages_write(pages, offset, len));
    // Consecutive pages of one allocation (the usual case): written in
    // place through one view.
    if let Some(mut window) = timed(Stage::Map, || super::xmem::page_window(pages, offset, len)) {
        let filled = fill(window.bytes()).map(drop);
        timed(Stage::Map, || drop(window));
        timed(Stage::Notice, || writing.published(len));
        return filled;
    }
    let mut data = vec![0; len];
    let n = fill(&mut data)?;
    // A page the title has just made, or a view the host refuses for a moment (commit
    // or address space short while a load maps many at once), can come right a little
    // later: tried again before the request fails (`XUMA_DSTORAGE_RETRIES`, default 12,
    // about 1.5 s in all).
    static RETRIES: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let retries = *RETRIES.get_or_init(|| {
        xuma_core::env::parse::<u32>("XUMA_DSTORAGE_RETRIES").unwrap_or(12)
    });
    let written = timed(Stage::Copy, || super::xmem::write_physical(pages, offset, &data[..n]));
    let tries = 0;
    let _ = retries;
    if !written {
        // DS-2: no timed retries: a page list whose pages cannot be written is a rule-32 error and
        // the request fails (the title's protocol makes its list valid at Submit).
        crate::loud::fail("DS-2: a DirectStorage destination's physical pages could not be written", || format!("{} pages from offset {offset}, {len} bytes", pages.len()));
    }
    if written {
        timed(Stage::Notice, || writing.published(n));
        if tries > 0 {
            tracing::info!(offset, len, tries, "dstorage: a destination's physical pages written after a retry");
        }
        Ok(())
    } else {
        let known = super::xmem::pages_known(pages, offset, len);
        tracing::warn!(known, last_error = std::io::Error::last_os_error().raw_os_error(), "dstorage: retries used up");
        // Said aloud: the title never reads a request's result
        // (it only polls for completion), so a destination left unwritten
        // is a model or texture that silently holds whatever its pages
        // held before.
        tracing::warn!(
            offset,
            len,
            pages = pages.len(),
            "dstorage: a destination's physical pages could not be written (unknown page or a host failure); its request fails"
        );
        Err(E_INVALIDARG)
    }
}

/// The page numbers `list` holds now, one per 64 KiB of destination.
fn read_list(list: *const usize, offset: usize, len: usize) -> Vec<usize> {
    (0..(offset + len).div_ceil(PAGE))
        // SAFETY: the title passes a page number per 64 KiB of
        // destination, which holds at least `len` bytes from `offset`;
        // it may be writing them.
        .map(|i| unsafe { list.add(i).read_volatile() })
        .collect()
}

/// The request's page numbers. A list is the part of the title's own page
/// table (one number per 64 KiB of its address range) that describes the
/// destination, filled in when the title submits the batch, so it is valid
/// here. It is only ever overwritten: an address the title unmapped keeps
/// the number of the page it had, which the title maps elsewhere soon after,
/// so a number the title owns says nothing about whether it is the right
/// one ([`half_submits`]). Page 0 does (an address never mapped yet): a list
/// with a page the title does not own is read again for a while, up to
/// 1.5 s; what it holds then is used as it is.
/// The streaming log's destination field: `a<address>+<bytes>`, or for page destinations the
/// title addresses that show the pages (`p<first page number>:` then `<address>+<bytes>` runs).
/// A hash of page identities and the first four (the streaming log's "was" of an address destination).
fn ids_print(ids: &[(usize, usize)]) -> (u64, [(usize, usize); 4]) {
    let mut first = [(0, 0); 4];
    for (f, &id) in first.iter_mut().zip(ids) {
        *f = id;
    }
    let h = ids.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &(s, i)| (h ^ s as u64 ^ (i as u64) << 40).wrapping_mul(0x0100_0000_01b3));
    (h, first)
}

fn destination_note(request: &Request, note: &Note) -> String {
    let len = request.destination_size as usize;
    if request.options & PAGE_DESTINATION == 0 {
        let now = super::xmem::identities_at(request.destination as usize, len);
        let ids: Vec<String> = now.iter().map(|(s, i)| format!("{s:x}/{i}")).collect();
        let moved = if note.ids_enqueued.is_none_or(|(h, _)| h == ids_print(&now).0) { "" } else { " MOVED" };
        let was: Vec<String> = note.ids_enqueued.filter(|_| !moved.is_empty()).map_or(vec![], |(_, f)| f.iter().filter(|x| x.0 != 0).map(|(s, i)| format!("{s:x}/{i}")).collect());
        return format!("a{:x}+{len:x} ids:{}{moved}{}", request.destination as usize, ids.join(","), if moved.is_empty() { String::new() } else { format!(" was:{}", was.join(",")) });
    }
    let offset = (request.page_offset & 0xffff) as usize;
    let pages = read_list(request.destination.cast(), offset, len);
    let runs: Vec<String> = super::xmem::pages_shown(&pages, offset, len).iter().take(16).map(|(a, n)| format!("{a:x}+{n:x}")).collect();
    let wanted = pages.get(offset / PAGE..(offset + len).div_ceil(PAGE)).unwrap_or_default();
    let ids: Vec<String> = super::xmem::page_identities(wanted).iter().map(|(s, i)| format!("{s:x}/{i}")).collect();
    format!("p{:x}:{} ids:{}", pages.first().copied().unwrap_or(0), runs.join(","), ids.join(","))
}

fn page_list(list: *const usize, offset: usize, len: usize) -> Vec<usize> {
    let mut pages = read_list(list, offset, len);
    if super::xmem::pages_known(&pages, offset, len) {
        return pages;
    }
    // Timed from here: what took long before was the lock on the page table
    // (which the title's mapping calls hold), not the list.
    // DS-2: no polling: a list read after the title's Submit names its pages (its protocol); one
    // that does not is a rule-32 error, used as it is.
    pages = read_list(list, offset, len);
    let known = super::xmem::pages_known(&pages, offset, len);
    if !known {
        crate::loud::fail("DS-2: a DirectStorage destination's page list names pages the title does not own", || format!("{} pages from offset {offset}, {len} bytes", pages.len()));
    }
    pages
}

/// Slots by the 2020 order, which the argument shapes at
/// the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<14> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (),   // 0x18
    enqueue_status as *const (),    // 0x20
    enqueue_signal as *const (),    // 0x28 EnqueueSignal (DS-3)
    submit as *const (),            // 0x30
    cancel_with_tag as *const (),   // 0x38 CancelRequestsWithTag (DS-4)
    close as *const (),             // 0x40
    error_event as *const (),       // 0x48 GetErrorEvent (DS-3)
    error_record as *const (),      // 0x50 RetrieveErrorRecord (DS-3)
    query as *const (),             // 0x58 Query (DS-4)
    enqueue_set_event as *const (), // 0x60 EnqueueSetEvent (DS-3)
    query1 as *const (),            // 0x68 Query1 (DS-4)
]);

/// DS-4 `CancelRequestsWithTag`: reads not started whose `tag & mask == value` are dropped (not
/// failures: their status entries report the other requests only; their file references and write
/// leases go); running ones complete (a cancelled request may or may not do its read).
extern "system" fn cancel_with_tag(this: QueueRef, mask: u64, value: u64) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(s) = scheduler() else { return };
    let mut lanes = s.lock();
    if let Some(lane) = lanes.lanes.get_mut(&id) {
        lane.cancel(mask, value);
    }
    drop(lanes);
    s.work.notify_all();
}

/// `DSTORAGE_QUEUE_INFO` counts: empty slots, and requests the title may enqueue before it must
/// submit. Layout from Darner (tyr0nsur/Darner 3eb0f986, `queue_info`, `query`, `query1`, GPL-3.0).
fn queue_info(this: QueueRef) -> (QueueDesc, u16, u16) {
    // SAFETY: a queue we created and the title still holds.
    let queue = &unsafe { &*this }.state;
    let (mut empty, mut until) = (0, 0);
    if let Some(scheduler) = scheduler()
        && let Some(lane) = scheduler.lock().lanes.get(&queue.id)
    {
        empty = lane.capacity.max(2).saturating_sub(lane.entries() + 1);
        until = if half_submits() { (lane.capacity / 2).max(1).saturating_sub(lane.unsubmitted.len()) } else { empty + 1 };
    }
    let clamp = |n: usize| u16::try_from(n).unwrap_or(u16::MAX);
    (queue.desc, clamp(empty), clamp(until))
}

/// DS-4 `Query`: `DSTORAGE_QUEUE_INFO` (the 2020 description, then the counts at 0x18 and 0x1a).
extern "system" fn query(this: QueueRef, out: *mut u8) {
    if out.is_null() {
        crate::loud::fail("DS-4: Query without room for the answer", String::new);
        return;
    }
    let (desc, empty, until) = queue_info(this);
    // SAFETY: the title passes room for the 0x20-byte structure.
    unsafe {
        out.cast::<u64>().write_unaligned(desc.source_type);
        out.add(8).cast::<u16>().write_unaligned(desc.capacity);
        out.add(10).cast::<i8>().write(desc.priority);
        out.add(16).cast::<*const c_char>().write_unaligned(desc.name);
        out.add(0x18).cast::<u16>().write_unaligned(empty);
        out.add(0x1a).cast::<u16>().write_unaligned(until);
    }
}

/// DS-4 `Query1`: `DSTORAGE_QUEUE_INFO1` (the description with its last field, then the counts at
/// 0x20 and 0x22).
extern "system" fn query1(this: QueueRef, out: *mut u8) {
    if out.is_null() {
        crate::loud::fail("DS-4: Query1 without room for the answer", String::new);
        return;
    }
    let (desc, empty, until) = queue_info(this);
    // SAFETY: the title passes room for the 0x28-byte structure.
    unsafe {
        out.cast::<QueueDesc>().write_unaligned(desc);
        out.add(0x20).cast::<u16>().write_unaligned(empty);
        out.add(0x22).cast::<u16>().write_unaligned(until);
    }
}

/// DS-3 `EnqueueSignal`: sets the fence to `value` once every read enqueued before it landed and was
/// reported, in order with the status entries.
extern "system" fn enqueue_signal(this: QueueRef, fence: *mut c_void, value: u64) {
    if fence.is_null() {
        crate::loud::fail("DS-3: EnqueueSignal without a fence", String::new);
        return;
    }
    queue(this, Command::Mark(Mark::Signal { fence: fence as usize, value }));
}

/// DS-3 `EnqueueSetEvent`: sets the event in the same order.
extern "system" fn enqueue_set_event(this: QueueRef, event: windows_sys::Win32::Foundation::HANDLE) {
    if event.is_null() {
        crate::loud::fail("DS-3: EnqueueSetEvent without an event", String::new);
        return;
    }
    queue(this, Command::Mark(Mark::Event(event as usize)));
}

/// `DSTORAGE_ERROR_RECORD`, its `FirstFailure` flattened (the HRESULT, the command type, then its
/// union's arm for a request, the only command that fails here). Layout from Darner
/// (tyr0nsur/Darner 3eb0f986, crates/darner-hle/src/modules/dstorage.rs `ErrorRecord`, GPL-3.0),
/// checked by `error_record_layout_is_the_consoles`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ErrorRecord {
    failure_count: u32,
    _pad: u32,
    hresult: HRESULT,
    /// `DSTORAGE_COMMAND_TYPE`: -1 none, 0 request.
    command_type: i32,
    options: u64,
    destination: *mut c_void,
    destination_size: u32,
    filename: [u16; 260],
    file_offset: u64,
    source: *const c_void,
    source_size: u32,
    tag: u64,
    name: [u8; 64],
}

/// DS-3 `GetErrorEvent`: the queue's error event, set at each failure until the record is retrieved
/// (made now if no failure made it yet).
extern "system" fn error_event(this: QueueRef) -> windows_sys::Win32::Foundation::HANDLE {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(s) = scheduler() else { return std::ptr::null_mut() };
    let mut lanes = s.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else { return std::ptr::null_mut() };
    if lane.error_event == 0 {
        // SAFETY: a manual-reset event of ours.
        lane.error_event = unsafe { windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) } as usize;
    }
    lane.error_event as windows_sys::Win32::Foundation::HANDLE
}

/// DS-3 `RetrieveErrorRecord`: the failures since the last call, their count and the first, then none
/// again (the event reset).
extern "system" fn error_record(this: QueueRef, out: *mut ErrorRecord) {
    if out.is_null() {
        crate::loud::fail("DS-3: RetrieveErrorRecord without a record", String::new);
        return;
    }
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let (count, first) = scheduler()
        .and_then(|s| {
            let mut lanes = s.lock();
            let lane = lanes.lanes.get_mut(&id)?;
            if lane.error_event != 0 {
                // SAFETY: the queue's own event, under the lock.
                unsafe { windows_sys::Win32::System::Threading::ResetEvent(lane.error_event as windows_sys::Win32::Foundation::HANDLE) };
            }
            Some((std::mem::take(&mut lane.error_count), lane.first_error.take()))
        })
        .unwrap_or_default();
    // SAFETY: plain data; zero (null pointers) is a valid value.
    let mut record: ErrorRecord = unsafe { std::mem::zeroed() };
    record.failure_count = count;
    record.command_type = -1;
    if let Some((hr, r)) = first {
        record.hresult = hr;
        record.command_type = 0;
        record.options = r.options;
        record.destination = r.destination;
        record.destination_size = r.destination_size;
        record.file_offset = r.offset;
        if r.options & MEMORY_SOURCE != 0 {
            record.source = r.source;
            record.source_size = r.source_size;
        } else {
            let files = WALLS_FILES.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, path)) = files.iter().find(|f| f.0 == r.source as usize) {
                for (d, c) in record.filename.iter_mut().zip(path.encode_utf16().take(259)) {
                    *d = c;
                }
            }
        }
        record.tag = r.tag;
    }
    // SAFETY: checked non-null; the title passes room for the record.
    unsafe { out.write_unaligned(record) };
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::os::windows::ffi::OsStrExt;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
        let open: extern "system" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "system" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type,
            capacity: 0x80,
            priority: 0,
            name: c"test".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "system" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "system" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "system" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "system" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    /// Polls as the title does, then returns the entry's result.
    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "system" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    /// DS-0 (C0): a destination page the ledger knew at the title's Submit that shows another page
    /// at the write is a rule-32 error; memory the ledger does not track (here the test's own) is
    /// not checked.
    #[test]
    fn ds0_a_destination_whose_pages_changed_since_submit_is_loud() {
        const KIND: &str = "DS-0 (C0): a DirectStorage destination's pages changed between the title's Submit and the write";
        // A page of the title's at an address of the test's own (never written: the check reads the ledger only).
        let at: usize = 0x7d00_0000_0000;
        let (first, second) = {
            let mut l = umem::ledger::lock();
            let a = l.allocate(1, |_| umem::ledger::Backing::Pool(0x7d00_0000_0000)).unwrap();
            let b = l.allocate(1, |_| umem::ledger::Backing::Pool(0x7d00_0001_0000)).unwrap();
            l.map(at as u64, &[a]).unwrap();
            (a, b)
        };
        let r = request(0, at as *mut c_void, 0x100, std::ptr::null(), 0, 0x100);
        let mut note = Note::default();
        note.submitted(&r, false);
        let before = crate::loud::count(KIND);
        check_destination_identity(&r, &note);
        assert_eq!(crate::loud::count(KIND), before, "an unchanged destination was reported");
        // The same page unmapped and mapped again at the same address (a new generation): the same
        // destination, not reported.
        {
            let mut l = umem::ledger::lock();
            l.unmap(at as u64, 0x10000).unwrap();
            l.map(at as u64, &[first]).unwrap();
        }
        check_destination_identity(&r, &note);
        assert_eq!(crate::loud::count(KIND), before, "DS-0: the same page mapped again at the destination was reported");
        // The title shows another page there before the write.
        umem::ledger::lock().map(at as u64, &[second]).unwrap();
        check_destination_identity(&r, &note);
        assert_eq!(crate::loud::count(KIND), before + 1, "DS-0: a destination whose page changed since Submit was not reported");
        // Memory the ledger does not track: not checked.
        let mut own = vec![0u8; 0x100];
        let r2 = request(0, own.as_mut_ptr().cast(), 0x100, std::ptr::null(), 0, 0x100);
        let mut note2 = Note::default();
        note2.submitted(&r2, false);
        check_destination_identity(&r2, &note2);
        assert_eq!(crate::loud::count(KIND), before + 1, "memory the ledger does not track was reported");
        let mut l = umem::ledger::lock();
        l.unmap(at as u64, 0x10000).unwrap();
        l.free(&[first, second]).unwrap();
    }

    /// DS-1 (C4): a queued read holds its file: the title letting the file go before it submits does
    /// not take the file from under the read (before: the last release closed its handles).
    #[test]
    fn ds1_a_queued_read_holds_its_file() {
        let plain = pattern(4096);
        let (_dir, file) = file_with(&plain);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = vec![0u8; 4096];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 4096, file, 0, 4096));
        enqueue_status(queue, array, 0);
        let release_file: extern "system" fn(*mut c_void) -> u32 = call(file, 0x10);
        release_file(file);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK, "DS-1: the read failed once the title let its file go");
        assert_eq!(out, plain);
        void(queue, 0x40);
    }

    /// DS-1: a status entry enqueued on a queue closed before it was written gives its use back: the
    /// same entry used on another queue completes (before: the closed queue's use stayed counted
    /// and the entry never completed).
    #[test]
    fn ds1_a_status_dropped_by_close_gives_its_use_back() {
        let array = status_array(1);
        let closed = new_queue(1);
        enqueue_status(closed, array, 0);
        void(closed, 0x40);
        let queue = new_queue(1);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        void(queue, 0x40);
    }

    /// DS-3: an event and a fence signal enqueued after a read come after its bytes, in queue order.
    #[test]
    fn ds3_marks_come_after_the_reads_before_them() {
        use std::sync::atomic::AtomicU64;
        static SIGNALLED: AtomicU64 = AtomicU64::new(0);
        extern "system" fn fake_signal(_: *mut c_void, value: u64) -> HRESULT {
            SIGNALLED.store(value, Ordering::SeqCst);
            S_OK
        }
        // A fence object: its method table's slot 10 (0x50) is Signal.
        let table: [usize; 11] = std::array::from_fn(|i| if i == 10 { fake_signal as *const () as usize } else { 0 });
        let fence_object: [usize; 1] = [table.as_ptr() as usize];
        let plain = pattern(64 * 1024);
        let (_dir, file) = file_with(&plain);
        let queue = new_queue(0);
        let mut out = vec![0u8; plain.len()];
        // SAFETY: a manual-reset event of the test's.
        let event = unsafe { windows_sys::Win32::System::Threading::CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), out.len(), file, 0, plain.len()));
        let signal: extern "system" fn(*mut c_void, *mut c_void, u64) = call(queue, 0x28);
        signal(queue, fence_object.as_ptr() as *mut c_void, 7);
        let set_event: extern "system" fn(*mut c_void, windows_sys::Win32::Foundation::HANDLE) = call(queue, 0x60);
        set_event(queue, event);
        void(queue, 0x30);
        // SAFETY: our event.
        assert_eq!(unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(event, 10_000) }, 0, "DS-3: the event was never set");
        assert_eq!(out, plain, "DS-3: the event was set before the read's bytes landed");
        assert_eq!(SIGNALLED.load(Ordering::SeqCst), 7, "DS-3: the fence was not signalled before the event enqueued after it");
        void(queue, 0x40);
        // SAFETY: our event.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(event) };
    }

    /// DS-3: a failed request sets the queue's error event and is in its error record (count, HRESULT,
    /// the request); retrieving the record resets both. The record's layout is the console's.
    #[test]
    fn ds3_a_failed_request_is_in_the_error_record() {
        assert_eq!(size_of::<ErrorRecord>(), 656);
        assert_eq!(std::mem::offset_of!(ErrorRecord, hresult), 8);
        assert_eq!(std::mem::offset_of!(ErrorRecord, options), 16);
        assert_eq!(std::mem::offset_of!(ErrorRecord, filename), 36);
        assert_eq!(std::mem::offset_of!(ErrorRecord, file_offset), 560);
        assert_eq!(std::mem::offset_of!(ErrorRecord, name), 592);
        let plain = pattern(4096);
        let (_dir, file) = file_with(&plain);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = vec![0u8; 4096];
        // Past the end of the file: the request fails.
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 4096, file, 1 << 20, 4096));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_ne!(wait(array, 0), S_OK);
        let get_event: extern "system" fn(*mut c_void) -> windows_sys::Win32::Foundation::HANDLE = call(queue, 0x48);
        let event = get_event(queue);
        // SAFETY: the queue's event.
        assert_eq!(unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(event, 0) }, 0, "DS-3: the error event was not set");
        let retrieve: extern "system" fn(*mut c_void, *mut ErrorRecord) = call(queue, 0x50);
        // SAFETY: plain data.
        let mut record: ErrorRecord = unsafe { std::mem::zeroed() };
        retrieve(queue, &mut record);
        assert_eq!((record.failure_count, record.command_type, record.file_offset), (1, 0, 1 << 20));
        assert_ne!(record.hresult, S_OK);
        // SAFETY: as above.
        assert_ne!(unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(event, 0) }, 0, "DS-3: the error event stayed set after the record was retrieved");
        retrieve(queue, &mut record);
        assert_eq!((record.failure_count, record.command_type), (0, -1));
        void(queue, 0x40);
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, unknown), 0x18);
    }

    fn compress_zlib(plain: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (packed, rc) =
            zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        packed.to_vec()
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = compress_zlib(&plain);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    #[test]
    fn memory_sources_inflate_too() {
        let plain = pattern(70_000);
        let packed = compress_zlib(&plain);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut out = vec![0u8; plain.len()];
        let options = ZLIB | MEMORY_SOURCE;
        let r = request(
            options,
            out.as_mut_ptr().cast(),
            out.len(),
            packed.as_ptr().cast(),
            0,
            packed.len(),
        );
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, plain);
    }

    #[test]
    fn statuses_complete_in_order_with_the_first_failure() {
        let contents = pattern(4096);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(3));
        // Requests in flight together run in any order, so none of them
        // shares a destination (failed ones leave theirs undefined).
        let mut buffers = [[0u8; 16]; 5];
        let [failed, failed_too, out, other, bcpack] = buffers.each_mut().map(|b| b.as_mut_ptr().cast());

        // Segment 0: a read past the end, then a bad stream; the first wins.
        enqueue(queue, &request(0, failed, 16, file, 4090, 16));
        enqueue(queue, &request(ZLIB, failed_too, 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        // Segment 1: two reads.
        enqueue(queue, &request(0, other, 16, file, 0, 16));
        enqueue(queue, &request(0, out, 16, file, 100, 16));
        enqueue_status(queue, array, 1);
        void(queue, 0x30);
        // Segment 2: a BCPack request (BC7) whose stream is empty fails.
        with_test_tables();
        enqueue(queue, &request(7 << 1, bcpack, 16, file, 0, 0));
        enqueue_status(queue, array, 2);
        void(queue, 0x30);

        assert_eq!(wait(array, 2), INVALID_DATA);
        assert_eq!(result(array, 0), END_OF_FILE);
        assert_eq!(result(array, 1), S_OK);
        assert_eq!(buffers[2], contents[100..116]);
        assert_eq!(buffers[3], contents[..16]);
    }

    #[test]
    fn half_a_queue_waits_for_the_submit() {
        use crate::modules::vk_hle::xmem;
        struct CloseQueue(*mut c_void);
        impl Drop for CloseQueue {
            fn drop(&mut self) {
                void(self.0, 0x40);
            }
        }
        // Two pages the title owns: the one its list still names from
        // earlier, and the one it maps for this batch when it submits.
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let [stale, right] = pages;
        let plain = pattern(64);
        let mut list = [stale];
        let (queue, array) = (new_queue(1), status_array(1));
        let _close_queue = CloseQueue(queue);
        // More than half of the queue's 128.
        for i in 0..100 {
            let mut r = request(
                PAGE_DESTINATION | MEMORY_SOURCE,
                list.as_mut_ptr().cast(),
                plain.len(),
                plain.as_ptr().cast(),
                0,
                plain.len(),
            );
            r.page_offset = i * 64;
            enqueue(queue, &r);
        }
        std::thread::sleep(Duration::from_millis(50));
        // SAFETY: our own list, which a worker may be reading.
        unsafe { std::ptr::write_volatile(list.as_mut_ptr(), right) };
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        let bytes = |page: usize| -> Vec<u8> {
            xmem::page_window(&[page], 0, 6400).unwrap().bytes().to_vec()
        };
        assert!(bytes(stale) == [0; 6400], "written to the page the list named before");
        assert!(bytes(right) == plain.repeat(100), "not written to the page the list names");
    }

    #[test]
    fn a_full_queue_submits_itself() {
        let (_dir, file) = file_with(&pattern(64));
        let create: extern "system" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type: 0,
            capacity: 4,
            priority: 1,
            name: c"small".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        let array = status_array(1);
        let mut outs = [[0u8; 16]; 4];
        for out in &mut outs[..2] {
            enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        }
        enqueue_status(queue, array, 0);
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!(result(array, 0), E_PENDING, "three of four: not submitted");
        // One more than fits: would wait for good.
        for out in &mut outs[2..] {
            enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 8, 16));
        }
        assert_eq!(wait(array, 0), S_OK);
        void(queue, 0x40);
        assert!(outs[..2].iter().all(|out| out[..] == pattern(64)[8..24]));
    }

    #[test]
    fn a_list_that_changes_during_the_write_has_its_new_pages_written() {
        use crate::modules::vk_hle::xmem;
        let mut pages = [0usize; 4];
        let mut n = 4;
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        // In place (consecutive pages) and through a buffer.
        for old in [[pages[0], pages[1]], [pages[1], pages[0]]] {
            let new = [pages[3], pages[2]];
            let mut list = old;
            let at = list.as_mut_ptr();
            let len = PAGE + 100;
            let r = request(PAGE_DESTINATION, at.cast(), len, std::ptr::null(), 0, len);
            let mut runs = 0;
            let written = into_destination(&r, len, |out| {
                runs += 1;
                out.fill(0xa5);
                // SAFETY: our own list.
                unsafe { at.cast::<[usize; 2]>().write_volatile(new) };
                Ok(out.len())
            });
            assert_eq!((written, runs), (Ok(()), 2));
            assert!(xmem::page_window(&new[..1], 0, PAGE).unwrap().bytes().iter().all(|&b| b == 0xa5));
            assert!(xmem::page_window(&new[1..], 0, 100).unwrap().bytes().iter().all(|&b| b == 0xa5));
            for page in new {
                xmem::page_window(&[page], 0, PAGE).unwrap().bytes().fill(0);
            }
        }
    }

    /// DS-2 (no timing): a read into memory that stays guarded (not by our own write watch, which
    /// `kernel_will_write` opens before the read is tried again) fails, each failed try a rule-32
    /// error; nothing waits for the guard to go away. (Before DS-2: tries 1, 2, 4 .. ms apart until a
    /// thread opened the page after 20 ms.)
    #[test]
    fn a_read_into_memory_that_stays_guarded_fails_loudly_without_waiting() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, PAGE_READONLY, VirtualAlloc, VirtualProtect,
        };
        const KIND: &str = "DS-2: a DirectStorage read of its file failed (tried again)";
        let plain = pattern(3 * 4096);
        let (_dir, file) = file_with(&plain);
        // SAFETY: a fresh allocation; its middle page read-only for the whole test.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), plain.len(), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(at, 0);
        let mut old = 0;
        // SAFETY: as above.
        assert_ne!(unsafe { VirtualProtect((at + 4096) as *const _, 4096, PAGE_READONLY, &mut old) }, 0);
        let before = crate::loud::count(KIND);
        let started = Instant::now();
        let r = request(0, at as *mut c_void, plain.len(), file, 0, plain.len());
        assert!(execute(&r).is_err(), "a read into memory that stays guarded succeeded");
        assert!(crate::loud::count(KIND) > before, "DS-2: a failed read was not said aloud");
        assert!(started.elapsed() < Duration::from_millis(200), "DS-2: the failing read waited ({:?})", started.elapsed());
    }

    /// What ways of reading a file give, at `XUMA_BENCH_FILE` (a file of
    /// the title's, only read): 24 threads, requests of 48 KiB at random,
    /// first from places nobody read lately, then the same once more.
    /// `XUMA_BENCH_FILE=... cargo test --release -p xuma-hle --lib
    /// read_bench -- --ignored --nocapture`
    #[test]
    #[ignore = "a benchmark"]
    fn read_bench() {
        const THREADS: usize = 24;
        const SIZE: usize = 48 << 10;
        const READS: usize = 12_000;
        let path = xuma_core::env::var_result("XUMA_BENCH_FILE").expect("XUMA_BENCH_FILE");
        let len = std::fs::metadata(&path).unwrap().len();
        let mut seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 | 1;
        let mut random = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..2 {
            for mode in [Io::One, Io::Handles, Io::Overlapped, Io::Direct] {
                let file = Files::open_for_test(&path, mode);
                let at: Vec<u64> = (0..READS).map(|_| random() % (len - SIZE as u64) & !15).collect();
                for pass in ["cold", "again"] {
                    let next = std::sync::atomic::AtomicUsize::new(0);
                    let busy = AtomicU64::new(0);
                    let start = Instant::now();
                    std::thread::scope(|s| {
                        for _ in 0..THREADS {
                            s.spawn(|| {
                                let mut out = vec![0u8; SIZE];
                                while let Some(&at) = at.get(next.fetch_add(1, Ordering::Relaxed)) {
                                    let began = Instant::now();
                                    let mut done = 0;
                                    while done < SIZE {
                                        done += file.read_at(&mut out[done..], at + done as u64).unwrap();
                                    }
                                    busy.fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
                                }
                            });
                        }
                    });
                    let took = start.elapsed().as_secs_f64();
                    println!(
                        "{round} {mode:?} {pass}: {:.0} MB/s, {:.2} ms a read",
                        (READS * SIZE) as f64 / took / 1e6,
                        busy.load(Ordering::Relaxed) as f64 / READS as f64 / 1e3
                    );
                }
            }
        }
    }

    /// Every way of reading a file gives its bytes, also past its end.
    #[test]
    fn every_way_of_reading_gives_the_same_bytes() {
        let plain = pattern(300_001);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, &plain).unwrap();
        for mode in [Io::One, Io::Handles, Io::Overlapped, Io::Direct] {
            let file = Files::open_for_test(path.to_str().unwrap(), mode);
            for (at, len) in [(0, 4096), (1, 100), (4095, 2), (8192, 200_000), (12_345, 250_000), (299_990, 11), (300_000, 1)] {
                let mut out = vec![0u8; len];
                let mut done = 0;
                while done < len {
                    let n = file.read_at(&mut out[done..], (at + done) as u64).unwrap();
                    assert_ne!(n, 0, "{mode:?} {at} {len}");
                    done += n;
                }
                assert!(out == plain[at..at + len], "{mode:?} {at} {len}");
            }
            let mut out = [0u8; 16];
            assert_eq!(file.read_at(&mut out, 299_999).unwrap(), 2, "{mode:?}");
            assert_eq!(file.read_at(&mut out, 300_001).unwrap(), 0, "{mode:?}");
            assert_eq!(file.read_at(&mut out, 400_000).unwrap(), 0, "{mode:?}");
        }
    }

    /// Lanes without workers: what `start` picks, and when statuses land.
    fn lanes(staging: u64) -> Lanes {
        Lanes {
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            clock: [0; 3],
            now: 0,
            lane_now: [0; 3],
            done: Default::default(),
            refused: 0,
            bcpack: Default::default(),
            since: None,
        }
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        let note = Note::default();
        lane.unsubmitted.push(Command::Read(Read { request: r, note }));
    }

    #[test]
    fn priorities_share_by_bytes_about_tenfold() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 4096));
        l.lanes.insert(1, Lane::new(1, 4096));
        l.lanes.insert(2, Lane::new(2, 4096)); // real-time: as high
        for _ in 0..400 {
            for id in 0..3 {
                read(&mut l, id, 0, 4096);
            }
        }
        (0..3).for_each(|id| l.submit(id, false));
        let mut started = [0u32; 3];
        for _ in 0..330 {
            let job = l.start().unwrap();
            started[job.lane as usize] += 1;
            l.finish(&job, Ok(()));
        }
        // Normal gets about a tenth of what high and real-time get together.
        assert_eq!(started[1] + started[2], 300, "{started:?}");
        assert_eq!(started[0], 30, "{started:?}");
        assert!(started[1].abs_diff(started[2]) <= 1, "{started:?}");
    }

    #[test]
    fn staging_bounds_compressed_bytes_in_flight() {
        let mut l = lanes(100);
        l.lanes.insert(0, Lane::new(0, 64));
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, ZLIB, 60);
        read(&mut l, 0, 0, 1000); // raw: straight to its destination
        l.submit(0, false);
        let first = l.start().unwrap();
        assert!(l.start().is_none(), "60 + 60 > 100");
        l.finish(&first, Ok(()));
        let second = l.start().unwrap();
        let raw = l.start().unwrap();
        assert_eq!((second.staging, raw.staging), (60, 0));
        // Alone, a request larger than the buffer still runs.
        read(&mut l, 0, ZLIB, 500);
        l.submit(0, false);
        assert!(l.start().is_none());
        l.finish(&second, Ok(()));
        assert!(l.start().is_some());
    }

    /// DS-4: a submitted read not started yet whose tag matches is cancelled, and is no failure
    /// (the console's contract: neither the status nor the error record counts it): the status
    /// after it reports success; a read of another tag still runs.
    #[test]
    fn ds4_cancel_by_tag_drops_unstarted_reads_without_a_failure() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(1).cast::<Instance<StatusArray>>();
        add_ref_instance(array);
        // SAFETY: an array we created.
        let state = unsafe { &(*array).state };
        state.uses[0].fetch_add(1, Ordering::AcqRel);
        state.entries[0].store(E_PENDING, Ordering::Release);
        let mut tagged = request(0, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (tagged.destination_size, tagged.source_size, tagged.tag) = (16, 16, 0x51);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(Command::Read(Read { request: tagged, note: Note::default() }));
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(Command::Status(Status { array, index: 0, enqueued: 0, counted: true }));
        read(&mut l, 0, 0, 16);
        l.submit(0, false);
        let lane = l.lanes.get_mut(&0).unwrap();
        assert_eq!(lane.cancel(0xff, 0x51), 1, "DS-4: the tagged read was not cancelled");
        assert_eq!(lane.reads.len(), 1, "DS-4: a read of another tag was cancelled");
        assert_eq!(state.entries[0].load(Ordering::Acquire), S_OK, "DS-4: a cancelled read counted as a failure in the status after it");
        assert_eq!(lane.error_count, 0, "DS-4: a cancelled read counted in the error record");
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        // As `enqueue_status`: a reference, the entry's use counted, the entry pending.
        let status = |index: u32| {
            add_ref_instance(array);
            // SAFETY: an array we created.
            let state = unsafe { &(*array).state };
            state.uses[index as usize].fetch_add(1, Ordering::AcqRel);
            state.entries[index as usize].store(E_PENDING, Ordering::Release);
            Command::Status(Status { array, index, enqueued: 0, counted: true })
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        l.submit(0, false);
        let jobs: Vec<Job> = (0..3).map(|_| l.start().unwrap()).collect();
        // The last read and the first finish; the second then fails.
        l.finish(&jobs[2], Ok(()));
        l.finish(&jobs[0], Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        l.finish(&jobs[1], Err(INVALID_DATA));
        assert_eq!(results(), (INVALID_DATA, S_OK));
    }

    #[test]
    fn zlib_then_bcpack() {
        with_test_tables();
        let packed = compress_zlib(&BC4_STREAM);
        let (_dir, file) = file_with(&packed);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        let options = ZLIB | 4 << 1;
        let mut r = request(options, out.as_mut_ptr().cast(), 16, file, 0, packed.len());
        r.intermediate_size = BC4_STREAM.len() as u32;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    /// BCPack tables we made (uniform models; BC4 index pairs: low 3 bits,
    /// next 3 bits), in a folder kept for the test process.
    fn with_test_tables() {
        static DIR: OnceLock<()> = OnceLock::new();
        DIR.get_or_init(|| {
            let mut t = Vec::new();
            for m in 0..128 {
                let g = m / 16;
                for b in 0..9 {
                    let f: u16 = if b < g + 2 { 1 << (15 - g) } else { 0 };
                    t.extend_from_slice(&f.to_le_bytes());
                }
            }
            t.extend([0; 256 + 64 + 256]);
            t.extend((0..64u8).map(|v| (v & 7) | (v >> 3) << 4));
            t.resize(bcpack::TABLES_SIZE, 0);
            let dir = tempfile::tempdir().unwrap().keep();
            std::fs::write(dir.join("tables.bin"), t).unwrap();
            use_bcpack_tables(dir);
        });
    }

    /// Two BC4 blocks from the format's test encoder: endpoints 10, -3 with
    /// indices p -> p & 7, then the same block plus 1 everywhere.
    const BC4_STREAM: [u8; 88] = [
        0, 0, 0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 4, 4, 4, 4, 1, 1, 1, 1, 0x10, 0x10, 0x10, 0x10, 2, 1,
        0, 0, 0, 0, 0, 0, 0, 0, 0x14, 5, 0x20, 0x68, 0xb0, 0xf8, 3, 3, 2, 2, 0x24, 0x24, 0x24,
        0x24, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 0x10, 0x10, 0x10, 0x10, 0, 0, 0, 0,
        0x20, 0x68, 0xb0, 0xf8, 0x24, 0x24, 0x24, 0x24, 0, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What `BC4_STREAM` unpacks to.
    fn bc4_blocks() -> [u8; 16] {
        let code = [0u64, 2, 3, 4, 5, 6, 7, 1];
        let block = |e0: u64, e1: u64, add: usize| {
            let bits = (0..16).fold(0, |a, p| a | code[(p + add) & 7] << (16 + 3 * p));
            (e0 | e1 << 8 | bits).to_le_bytes()
        };
        let mut out = [0; 16];
        out[..8].copy_from_slice(&block(138, 125, 0));
        out[8..].copy_from_slice(&block(139, 126, 1));
        out
    }

    #[test]
    fn bcpack_requests_unpack_into_the_destination() {
        with_test_tables();
        let mut contents = pattern(100);
        contents.extend_from_slice(&BC4_STREAM);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(4 << 1, out.as_mut_ptr().cast(), 16, file, 100, 88));
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(out, bc4_blocks());
    }

    #[test]
    fn a_closed_queue_completes_nothing() {
        let (_dir, file) = file_with(&pattern(64));
        let (queue, array) = (new_queue(0), status_array(1));
        let mut out = [0u8; 16];
        enqueue(queue, &request(0, out.as_mut_ptr().cast(), 16, file, 0, 16));
        enqueue_status(queue, array, 0);
        void(queue, 0x40);
        void(queue, 0x30);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(result(array, 0), E_PENDING);
        assert_eq!(out, [0; 16]);
    }

    #[test]
    fn physical_page_destinations() {
        use crate::modules::vk_hle::xmem;
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(
            xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()),
            1
        );
        // Where the title would see them: a reservation of 64 KiB pages.
        let mapped = xmem::XMemVirtualAlloc(
            std::ptr::null_mut(),
            2 * PAGE,
            0x2000 | 0x2040_0000, // reserve, 64 KiB pages
            0,
            0x04,
        );
        assert!(!mapped.is_null());
        assert_eq!(
            xmem::XMemMapPhysicalPages(mapped, 2, pages.as_ptr()),
            mapped
        );

        let plain = pattern(100);
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(
            PAGE_DESTINATION | MEMORY_SOURCE,
            pages.as_mut_ptr().cast(),
            plain.len(),
            plain.as_ptr().cast(),
            0,
            plain.len(),
        );
        r.page_offset = (PAGE - 40) as u64; // across the page boundary
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        // SAFETY: both pages are mapped read-write.
        let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>().add(PAGE - 40), 100) };
        assert_eq!(seen, plain);
    }
    /// C8 step 2 (data integrity): a page-list destination shown at two addresses (an alias), a
    /// partial write across a page boundary. Every address that shows the pages is announced to the
    /// pre-write entry (synchronisation) while it still holds the old bytes, and after the request
    /// both show exactly the new ones, the bytes around them unchanged.
    #[test]
    fn page_list_writes_are_announced_at_every_view_before_their_bytes() {
        use crate::modules::vk_hle::xmem;
        static SEEN: std::sync::Mutex<Vec<(usize, usize, u8)>> = std::sync::Mutex::new(Vec::new());
        fn seen(at: usize, len: usize) {
            // SAFETY: an address the title shows, read before the write (the test's own pages).
            let first = unsafe { std::ptr::read_volatile(at as *const u8) };
            SEEN.lock().unwrap().push((at, len, first));
        }
        let mut pages = [0usize; 2];
        let mut n = 2;
        assert_eq!(xmem::XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let view = |pages: &[usize; 2]| {
            let at = xmem::XMemVirtualAlloc(std::ptr::null_mut(), 2 * PAGE, 0x2000 | 0x2040_0000, 0, 0x04);
            assert!(!at.is_null());
            assert_eq!(xmem::XMemMapPhysicalPages(at, 2, pages.as_ptr()), at);
            at as usize
        };
        let (one, two) = (view(&pages), view(&pages));
        // SAFETY: both views show the two pages, read-write.
        unsafe { std::ptr::write_bytes(one as *mut u8, 0x11, 2 * PAGE) };
        let plain = pattern(100);
        let start = PAGE - 40;
        SEEN.lock().unwrap().clear();
        xuma_gpu_vk::see_pre_writes(Some(seen));
        let (queue, array) = (new_queue(1), status_array(1));
        let mut r = request(PAGE_DESTINATION | MEMORY_SOURCE, pages.as_mut_ptr().cast(), plain.len(), plain.as_ptr().cast(), 0, plain.len());
        r.page_offset = start as u64;
        enqueue(queue, &r);
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        xuma_gpu_vk::see_pre_writes(None);
        let seen: Vec<(usize, usize, u8)> = SEEN.lock().unwrap().iter().copied().filter(|&(at, _, _)| (one..one + 2 * PAGE).contains(&at) || (two..two + 2 * PAGE).contains(&at)).collect();
        for view in [one, two] {
            let covered: usize = seen.iter().filter(|&&(at, _, _)| (view..view + 2 * PAGE).contains(&at)).map(|&(at, len, _)| (at + len).min(view + start + 100).saturating_sub(at.max(view + start))).sum();
            assert_eq!(covered, 100, "the view at {view:#x} was not announced for the whole write before it: {seen:x?}");
        }
        assert!(seen.iter().all(|&(_, _, first)| first == 0x11), "a view was announced after its bytes changed: {seen:x?}");
        for view in [one, two] {
            // SAFETY: as above.
            let bytes = unsafe { std::slice::from_raw_parts(view as *const u8, 2 * PAGE) };
            assert_eq!(&bytes[start..start + 100], &plain[..], "the view at {view:#x} does not show the written bytes");
            assert!(bytes[..start].iter().chain(&bytes[start + 100..]).all(|&b| b == 0x11), "bytes beside the write changed at {view:#x}");
        }
    }

    #[test]
    fn zlib_into_pages_in_place_and_across_allocations() {
        use crate::modules::vk_hle::xmem;
        let allocate = |n: usize| {
            let (mut pages, mut given) = (vec![0usize; n], n);
            assert_eq!(
                xmem::XMemAllocatePhysicalPages(0, &mut given, pages.as_mut_ptr()),
                1
            );
            pages
        };
        let (a, b) = (allocate(3), allocate(1));
        let plain = pattern(2 * PAGE + 100);
        let packed = compress_zlib(&plain);
        // One allocation's pages in order (one window), then pages of two
        // (through a buffer), both from 50 bytes into the first.
        let mut destinations = [a.clone(), vec![a[0], a[1], b[0]]];
        let (queue, array) = (new_queue(1), status_array(1));
        for pages in &mut destinations {
            let mut r = request(
                ZLIB | PAGE_DESTINATION | MEMORY_SOURCE,
                pages.as_mut_ptr().cast(),
                plain.len(),
                packed.as_ptr().cast(),
                0,
                packed.len(),
            );
            r.page_offset = 50;
            enqueue(queue, &r);
        }
        enqueue_status(queue, array, 0);
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        for pages in &destinations {
            let mapped = xmem::XMemVirtualAlloc(
                std::ptr::null_mut(),
                3 * PAGE,
                0x2000 | 0x2040_0000, // reserve, 64 KiB pages
                0,
                0x04,
            );
            assert!(!mapped.is_null());
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, pages.as_ptr()),
                mapped
            );
            // SAFETY: all three pages are mapped read-write.
            let seen = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 3 * PAGE) };
            assert!(seen[..50].iter().all(|&b| b == 0));
            assert_eq!(seen[50..50 + plain.len()], plain);
            assert_eq!(
                xmem::XMemMapPhysicalPages(mapped, 3, std::ptr::null()),
                mapped
            );
        }
        assert_eq!(xmem::XMemFreePhysicalPages(3, a.as_ptr()), 1);
        assert_eq!(xmem::XMemFreePhysicalPages(1, b.as_ptr()), 1);
    }

    #[test]
    fn zlib_inflate_handles_short_exact_empty_and_bad_streams() {
        let plain = pattern(65_537);
        let packed = compress_zlib(&plain);

        // Exact fit.
        let mut exact = vec![0u8; plain.len()];
        assert_eq!(inflate(&packed, &mut exact), Ok(plain.len()));
        assert_eq!(exact, plain);

        // Short stream into a larger buffer passes and returns bytes written;
        // guard bytes outside the slice passed to `inflate` stay untouched.
        let mut larger = vec![0xAA; plain.len() + 64];
        assert_eq!(
            inflate(&packed, &mut larger[..plain.len() + 32]),
            Ok(plain.len())
        );
        assert_eq!(&larger[..plain.len()], &plain[..]);
        assert!(larger[plain.len() + 32..].iter().all(|&b| b == 0xAA));

        // Empty valid stream passes for empty or non-empty destinations.
        let empty = compress_zlib(&[]);
        assert_eq!(inflate(&empty, &mut []), Ok(0));
        let mut scratch = [0x55u8; 4];
        assert_eq!(inflate(&empty, &mut scratch), Ok(0));

        // Oversized stream (destination too small, including empty) fails.
        let mut small = vec![0u8; plain.len() - 1];
        assert_eq!(inflate(&packed, &mut small), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut []), Err(INVALID_DATA));

        // Truncated stream (missing trailer or payload bytes) fails.
        let mut out = vec![0u8; plain.len()];
        assert_eq!(
            inflate(&packed[..packed.len() - 1], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(
            inflate(&packed[..packed.len() / 2], &mut out),
            Err(INVALID_DATA)
        );
        assert_eq!(inflate(&[], &mut out), Err(INVALID_DATA));

        // Corrupt Adler-32 trailer fails.
        let mut bad_adler = packed.clone();
        *bad_adler.last_mut().unwrap() ^= 1;
        assert_eq!(inflate(&bad_adler, &mut out), Err(INVALID_DATA));

        // Corrupt header/payload fails, and subsequent valid inflate on the
        // same thread still succeeds (verifies thread-local state reset).
        let mut bad_body = packed.clone();
        bad_body[2] ^= 0xFF;
        assert_eq!(inflate(&bad_body, &mut out), Err(INVALID_DATA));
        assert_eq!(inflate(&packed, &mut out), Ok(plain.len()));
        assert_eq!(out, plain);
    }
}

/// Corruption G (`XUMA_DS_KEEP=<MiB>`, diagnostics, off by default): the bytes each decoded
/// address request wrote, newest kept up to MiB in total. At a crash, `note` compares them with what
/// the memory holds now: the same bytes mean the title used the file's data as written (a pointer
/// in it was never linked, or the file holds it); other bytes mean a later write (the title's own
/// link step, or a corruption), and the crash address says which bytes.
pub(crate) mod kept {
    use std::collections::VecDeque;
    use std::sync::{Mutex, OnceLock};

    struct Entry {
        at: usize,
        /// Destination size asked (a stream may end short: `bytes.len() < size`).
        size: usize,
        when: std::time::Instant,
        seq: u64,
        bytes: Box<[u8]>,
    }

    struct Ring {
        list: VecDeque<Entry>,
        total: usize,
        cap: usize,
        seq: u64,
        short: u64,
    }

    fn ring() -> Option<&'static Mutex<Ring>> {
        static R: OnceLock<Option<Mutex<Ring>>> = OnceLock::new();
        R.get_or_init(|| {
            let mib: usize = std::env::var("XUMA_DS_KEEP").ok()?.parse().ok()?;
            tracing::info!(mib, "dstorage: keeping the bytes of address requests for crash comparison");
            Some(Mutex::new(Ring { list: VecDeque::new(), total: 0, cap: mib << 20, seq: 0, short: 0 }))
        })
        .as_ref()
    }

    /// How a ledger record's bytes were made.
    #[derive(Clone, Copy)]
    pub(crate) enum Kind {
        Raw,
        Memory,
        /// zlib and/or BCPack (the request's options).
        Decoded(u64),
    }

    /// One address request of the whole run (`XUMA_DS_LEDGER=<MiB of hashes>`): where it wrote, when,
    /// and a hash of every 256-byte block it wrote, so a crash tells, for the exact bytes read, whether
    /// DirectStorage wrote them, which request, and whether they changed since (no ring: kept until the
    /// cap, then the oldest go).
    struct Rec {
        seq: u64,
        /// The request's queue and its enqueue order there.
        lane: u64,
        enqueued: u64,
        len: usize,
        when: std::time::Instant,
        kind: Kind,
        blocks: Box<[u32]>,
    }

    struct Ledger {
        by_start: std::collections::BTreeMap<usize, Vec<Rec>>,
        order: VecDeque<usize>,
        bytes: usize,
        cap: usize,
        longest: usize,
        seq: u64,
        /// Overlapping requests of one queue that landed against their enqueue order (E3).
        out_of_order: u64,
        /// Overlapping requests of different queues (no order between them here).
        cross_lane: u64,
    }

    thread_local! {
        static CURRENT: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    }

    /// The queue and enqueue order of the request this worker runs now (the ledger's records).
    pub(super) fn current(lane: u64, seq: u64) {
        CURRENT.with(|c| c.set((lane, seq)));
    }

    fn ledger() -> Option<&'static Mutex<Ledger>> {
        static L: OnceLock<Option<Mutex<Ledger>>> = OnceLock::new();
        L.get_or_init(|| {
            let mib: usize = std::env::var("XUMA_DS_LEDGER").ok()?.parse().ok()?;
            tracing::info!(mib, "dstorage: ledger of every address request (block hashes) for crash comparison");
            Some(Mutex::new(Ledger {
                by_start: Default::default(),
                order: VecDeque::new(),
                bytes: 0,
                cap: mib << 20,
                longest: 0,
                seq: 0,
                out_of_order: 0,
                cross_lane: 0,
            }))
        })
        .as_ref()
    }

    pub(super) fn ledger_on() -> bool {
        ledger().is_some()
    }

    fn block_hash(b: &[u8]) -> u32 {
        // FNV-1a over 8-byte words, then the tail: a diagnostic identity, not a security hash.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut words = b.chunks_exact(8);
        for w in &mut words {
            h = (h ^ u64::from_le_bytes(w.try_into().unwrap())).wrapping_mul(0x0000_0100_0000_01b3);
        }
        for &x in words.remainder() {
            h = (h ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        (h ^ (h >> 32)) as u32
    }

    pub(super) fn record(at: usize, bytes: &[u8], kind: Kind) {
        let Some(l) = ledger() else { return };
        let blocks: Box<[u32]> = bytes.chunks(256).map(block_hash).collect();
        let mut l = l.lock().unwrap_or_else(|p| p.into_inner());
        l.seq += 1;
        let seq = l.seq;
        let (lane, enqueued) = CURRENT.with(|c| c.get());
        // E3 (memory-architecture-study.md 3.5): an earlier-enqueued request of the same queue landing
        // after a later one over shared bytes; and overlaps across queues.
        let end = at + bytes.len();
        let lo = at.saturating_sub(l.longest);
        let (mut late, mut cross) = (None, 0u64);
        for (&s, v) in l.by_start.range(lo..end) {
            for r in v.iter().filter(|r| s + r.len > at) {
                if r.lane != lane {
                    cross += 1;
                } else if r.enqueued > enqueued {
                    late = Some((r.seq, r.enqueued, s, r.len));
                }
            }
        }
        l.cross_lane += cross;
        if let Some((rseq, renq, rs, rlen)) = late {
            l.out_of_order += 1;
            let n = l.out_of_order;
            if n <= 50 || n.is_power_of_two() {
                tracing::warn!(n, lane, enqueued, at = format_args!("{at:#x}"), len = bytes.len(), later = rseq, later_enqueued = renq, later_at = format_args!("{rs:#x}"), later_len = rlen, "dstorage: a request landed after a later-enqueued request of its queue over the same bytes (E3)");
            }
        }
        if cross > 0 {
            let n = l.cross_lane;
            if n <= 20 || (n.is_power_of_two() && n >= 1024) {
                tracing::info!(n, lane, at = format_args!("{at:#x}"), len = bytes.len(), "dstorage: overlap with another queue's earlier request (E3)");
            }
        }
        l.bytes += blocks.len() * 4 + 64;
        l.longest = l.longest.max(bytes.len());
        l.by_start.entry(at).or_default().push(Rec { seq, lane, enqueued, len: bytes.len(), when: std::time::Instant::now(), kind, blocks });
        l.order.push_back(at);
        while l.bytes > l.cap {
            let Some(old) = l.order.pop_front() else { break };
            let mut freed = 0;
            if let Some(v) = l.by_start.get_mut(&old) {
                if !v.is_empty() {
                    freed = v.remove(0).blocks.len() * 4 + 64;
                }
                if v.is_empty() {
                    l.by_start.remove(&old);
                }
            }
            l.bytes -= freed;
        }
    }

    /// Every ledger request over `at` (newest first, at most 4): when, how, and whether the 256-byte
    /// block holding `at`, and each block of the request's range, still hash as written.
    pub(crate) fn ledger_note(at: usize, readable: impl Fn(usize, usize) -> bool) -> Option<String> {
        let l = ledger()?.try_lock().ok()?;
        let lo = at.saturating_sub(l.longest);
        let mut hits: Vec<(usize, &Rec)> = l
            .by_start
            .range(lo..=at)
            .flat_map(|(&s, v)| v.iter().map(move |r| (s, r)))
            .filter(|(s, r)| at < s + r.len)
            .collect();
        if hits.is_empty() {
            return Some(format!(" | DS ledger: no kept request wrote this byte ({} kept, #{} last)", l.order.len(), l.seq));
        }
        hits.sort_by_key(|(_, r)| std::cmp::Reverse(r.seq));
        let mut out = format!(" | DS ledger: {} request(s) wrote this byte", hits.len());
        for (s, r) in hits.into_iter().take(4) {
            let i = (at - s) / 256;
            let blk = s + i * 256;
            let n = (r.len - i * 256).min(256);
            let here = if readable(blk, n) {
                // SAFETY: committed and readable just now (`readable`).
                let now = block_hash(unsafe { std::slice::from_raw_parts(blk as *const u8, n) });
                if now == r.blocks[i] { "SAME" } else { "CHANGED" }
            } else {
                "n/a"
            };
            let mut changed = 0;
            if readable(s, r.len) {
                for (j, h) in r.blocks.iter().enumerate() {
                    let m = (r.len - j * 256).min(256);
                    // SAFETY: as above, the whole range.
                    if block_hash(unsafe { std::slice::from_raw_parts((s + j * 256) as *const u8, m) }) != *h {
                        changed += 1;
                    }
                }
            }
            let kind = match r.kind {
                Kind::Raw => "raw".to_string(),
                Kind::Memory => "memory".to_string(),
                Kind::Decoded(o) => format!("decoded {o:#x}"),
            };
            out += &format!(
                "; #{} [{s:#x}+{:#x}) {kind} {} ms ago: block +{:#x} {here}, {changed} of {} blocks changed",
                r.seq,
                r.len,
                r.when.elapsed().as_millis(),
                i * 256,
                r.blocks.len()
            );
        }
        Some(out)
    }

    pub(super) fn keep(at: usize, bytes: &[u8], size: usize) {
        let Some(r) = ring() else { return };
        let mut r = r.lock().unwrap_or_else(|p| p.into_inner());
        r.seq += 1;
        if bytes.len() < size {
            r.short += 1;
            let n = r.short;
            if n <= 20 || n.is_power_of_two() {
                tracing::warn!(n, at = format_args!("{at:#x}"), written = bytes.len(), size, "dstorage: zlib stream ended short of its destination (the tail keeps older bytes)");
            }
        }
        let seq = r.seq;
        r.total += bytes.len();
        r.list.push_back(Entry { at, size, when: std::time::Instant::now(), seq, bytes: bytes.into() });
        while r.total > r.cap {
            let Some(e) = r.list.pop_front() else { break };
            r.total -= e.bytes.len();
        }
    }

    /// The newest kept request over `at`: when it wrote, the bytes it wrote at `at` against the
    /// memory's now, and how many 256-byte blocks of its range differ now.
    pub(crate) fn note(at: usize, readable: impl Fn(usize, usize) -> bool) -> Option<String> {
        let r = ring()?.try_lock().ok()?;
        let e = r.list.iter().rev().find(|e| at >= e.at && at < e.at + e.size)?;
        let ago = e.when.elapsed().as_millis();
        let off = at - e.at;
        if off >= e.bytes.len() {
            return Some(format!(" | DS #{} wrote [{:#x}+{:#x}) {ago} ms ago, stream ENDED SHORT at +{:#x}: crash byte +{off:#x} not written by it", e.seq, e.at, e.size, e.bytes.len()));
        }
        let hex = |b: &[u8]| b.iter().map(|x| format!("{x:02x}")).collect::<String>();
        let k = (e.bytes.len() - off).min(16);
        let was = hex(&e.bytes[off..off + k]);
        let now = if readable(at, k) {
            // SAFETY: committed and readable just now (`readable`).
            hex(unsafe { std::slice::from_raw_parts(at as *const u8, k) })
        } else {
            "n/a".into()
        };
        let mut changed = 0;
        let mut blocks = 0;
        if readable(e.at, e.bytes.len()) {
            for (i, b) in e.bytes.chunks(256).enumerate() {
                blocks += 1;
                // SAFETY: as above, the whole range.
                let m = unsafe { std::slice::from_raw_parts((e.at + i * 256) as *const u8, b.len()) };
                if m != b {
                    changed += 1;
                }
            }
        }
        let same = if was == now { "SAME" } else { "CHANGED" };
        Some(format!(" | DS #{} wrote [{:#x}+{:#x}) {ago} ms ago: at crash address DS {was} now {now} ({same}); {changed} of {blocks} 256-byte blocks changed since", e.seq, e.at, e.bytes.len()))
    }
}
#[cfg(test)] mod contract_tests;

/// `XUMA_BCPACK_DUMP=<dir>` (diagnostic, decoder benchmarks): every 16th decode's input and
/// output (BCPack `bc<k>`, zlib `z`), up to 2,000 pairs in all, as `<n>-<kind>.in` /
/// `.out` in `<dir>`, for xuma-formats' `bcpack_bench` (throughput, bit-exactness of a faster
/// decoder). The files are the title's data: a local directory, never the repository.
fn stream_dump(kind: &str, input: &[u8], output: &[u8]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static DIR: std::sync::OnceLock<Option<std::path::PathBuf>> = std::sync::OnceLock::new();
    static SEEN: AtomicU64 = AtomicU64::new(0);
    let Some(dir) = DIR.get_or_init(|| std::env::var_os("XUMA_BCPACK_DUMP").map(std::path::PathBuf::from).filter(|d| std::fs::create_dir_all(d).is_ok())) else { return };
    let n = SEEN.fetch_add(1, Ordering::Relaxed);
    if n % 16 != 0 || n / 16 >= 2000 {
        return;
    }
    let base = dir.join(format!("{:05}-{kind}", n / 16));
    let _ = std::fs::write(base.with_extension("in"), input);
    let _ = std::fs::write(base.with_extension("out"), output);
}
