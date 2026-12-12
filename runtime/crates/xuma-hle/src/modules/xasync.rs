//! XTaskQueue and XAsync: the runtime's callback queues and async-call
//! blocks, served as the task-queue provider's object from `QueryApiImpl`.
//!
//! As documented for the public API: a queue has a work port and a
//! completion port, each dispatched manually (the title calls dispatch),
//! on a thread pool, serialised on one thread, or immediately on the
//! submitting thread. A null queue handle means the process queue. An
//! async block's system area holds its status and result size, so both
//! stay readable after our state for the call is gone.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard};
use std::time::Duration;

use super::xgameruntime::{Guid, HRESULT, Interface, Methods, Object, S_OK, add_ref, missing};

/// The task-queue provider; it is also the interface id titles ask for.
pub const PROVIDER: Guid = Guid {
    data1: 0x073b_7dcb,
    data2: 0x1fcf,
    data3: 0x4030,
    data4: [0x94, 0xbe, 0xe3, 0xc9, 0xeb, 0x62, 0x34, 0x28],
};

pub const E_PENDING: HRESULT = 0x8000_000A_u32 as i32;
pub const E_ABORT: HRESULT = 0x8000_4004_u32 as i32;
pub const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
pub const E_INVALIDARG: HRESULT = 0x8007_0057_u32 as i32;
pub const E_NOT_SUFFICIENT_BUFFER: HRESULT = 0x8007_007A_u32 as i32;
pub const E_ILLEGAL_METHOD_CALL: HRESULT = 0x8000_000E_u32 as i32;

const WORK: u32 = 0;
const COMPLETION: u32 = 1;
const INFINITE: u32 = u32::MAX;

type Callback = extern "system" fn(*mut c_void, bool);
type MonitorCallback = extern "system" fn(*mut c_void, *const Queue, u32);
type TerminatedCallback = extern "system" fn(*mut c_void);
type CompletionRoutine = extern "system" fn(*mut AsyncBlock);
type Provider = extern "system" fn(u32, *const ProviderData) -> HRESULT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Manual,
    ThreadPool,
    Serialized,
    Immediate,
}

impl Mode {
    fn from_raw(mode: u32) -> Option<Mode> {
        [
            Mode::Manual,
            Mode::ThreadPool,
            Mode::Serialized,
            Mode::Immediate,
        ]
        .get(mode as usize)
        .copied()
    }
}

/// A title callback and its context (addresses, so tasks can cross threads).
#[derive(Clone, Copy)]
struct Task {
    context: usize,
    callback: usize,
}

impl Task {
    fn new(context: *mut c_void, callback: Callback) -> Task {
        Task {
            context: context as usize,
            callback: callback as usize,
        }
    }

    fn run(self, canceled: bool) {
        // SAFETY: built from a `Callback` in `new`.
        let callback: Callback = unsafe { std::mem::transmute(self.callback) };
        callback(self.context as *mut c_void, canceled);
    }
}

struct Port {
    mode: Mode,
    tasks: Mutex<VecDeque<Task>>,
    pending: AtomicUsize,
    ready: Condvar,
}

impl Port {
    fn new(mode: Mode) -> Arc<Port> {
        let port = Arc::new(Port {
            mode,
            tasks: Mutex::default(),
            pending: AtomicUsize::new(0),
            ready: Condvar::new(),
        });
        if mode == Mode::Serialized {
            // The worker ends once it holds the last reference (every queue
            // using the port is closed) and nothing is left to run.
            let worker = port.clone();
            std::thread::spawn(move || {
                loop {
                    match worker.take(1000) {
                        Some(task) => task.run(false),
                        None if Arc::strong_count(&worker) == 1 => break,
                        None => {}
                    }
                }
            });
        }
        port
    }

    fn submit(&self, task: Task) {
        match self.mode {
            Mode::Immediate => task.run(false),
            Mode::ThreadPool => POOL.submit(task),
            Mode::Manual | Mode::Serialized => {
                {
                    let mut tasks = lock(&self.tasks);
                    tasks.push_back(task);
                    self.pending.fetch_add(1, Ordering::Release);
                }
                self.ready.notify_one();
            }
        }
    }

    /// The next queued task, waiting up to `timeout_ms`.
    fn take(&self, timeout_ms: u32) -> Option<Task> {
        if timeout_ms == 0 && self.pending.load(Ordering::Acquire) == 0 {
            return None;
        }
        if timeout_ms == 0 {
            let task = lock(&self.tasks).pop_front();
            if task.is_some() {
                self.pending.fetch_sub(1, Ordering::Relaxed);
            }
            return task;
        }
        let tasks = lock(&self.tasks);
        let mut tasks = if timeout_ms == INFINITE {
            self.ready
                .wait_while(tasks, |t| t.is_empty())
                .unwrap_or_else(|e| e.into_inner())
        } else {
            let timeout = Duration::from_millis(timeout_ms.into());
            self.ready
                .wait_timeout_while(tasks, timeout, |t| t.is_empty())
                .unwrap_or_else(|e| e.into_inner())
                .0
        };
        let task = tasks.pop_front();
        if task.is_some() {
            self.pending.fetch_sub(1, Ordering::Relaxed);
        }
        task
    }
}

/// The thread pool behind thread-pool ports: idle workers are reused, and a
/// new one starts whenever more tasks wait than workers idle, so a callback
/// that blocks on another never starves it. Workers stay for reuse.
struct Pool {
    /// Queued tasks and the number of idle workers.
    state: Mutex<(VecDeque<Task>, usize)>,
    ready: Condvar,
}

static POOL: Pool = Pool {
    state: Mutex::new((VecDeque::new(), 0)),
    ready: Condvar::new(),
};

impl Pool {
    fn submit(&'static self, task: Task) {
        let mut state = lock(&self.state);
        state.0.push_back(task);
        if state.0.len() > state.1 {
            drop(state);
            std::thread::spawn(move || self.work());
        } else {
            drop(state);
            self.ready.notify_one();
        }
    }

    fn work(&self) {
        let mut state = lock(&self.state);
        loop {
            while state.0.is_empty() {
                state.1 += 1;
                state = self.ready.wait(state).unwrap_or_else(|e| e.into_inner());
                state.1 -= 1;
            }
            let task = state.0.pop_front();
            drop(state);
            if let Some(task) = task {
                task.run(false);
            }
            state = lock(&self.state);
        }
    }
}

/// A queue handle is `Arc::into_raw` of this; duplicating and closing a
/// handle add and drop a reference.
pub struct Queue {
    ports: [Arc<Port>; 2],
    monitors: Mutex<Vec<(u64, usize, usize)>>,
    monitor_count: AtomicUsize,
    terminated: AtomicBool,
}

impl Queue {
    fn new(ports: [Arc<Port>; 2]) -> Arc<Queue> {
        Arc::new(Queue {
            ports,
            monitors: Mutex::default(),
            monitor_count: AtomicUsize::new(0),
            terminated: AtomicBool::new(false),
        })
    }

    fn submit(self: &Arc<Self>, port: u32, delay_ms: u32, task: Task) -> HRESULT {
        if port > COMPLETION {
            return E_INVALIDARG;
        }
        if self.terminated.load(Ordering::Acquire) {
            return E_ABORT;
        }
        if delay_ms == 0 {
            self.deliver(port, task);
        } else {
            let queue = self.clone();
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(delay_ms.into()));
                queue.deliver(port, task);
            });
        }
        S_OK
    }

    fn deliver(self: &Arc<Self>, port: u32, task: Task) {
        self.ports[port as usize].submit(task);
        if self.monitor_count.load(Ordering::Acquire) == 0 {
            return;
        }
        // Copied out: a monitor may unregister itself.
        let mut inline = [(0usize, 0usize); 8];
        let mut count = 0usize;
        let overflow = {
            let monitors = lock(&self.monitors);
            if monitors.len() <= inline.len() {
                for &(_, context, callback) in monitors.iter() {
                    inline[count] = (context, callback);
                    count += 1;
                }
                Vec::new()
            } else {
                monitors.clone()
            }
        };
        if overflow.is_empty() {
            for &(context, callback) in &inline[..count] {
                // SAFETY: stored from a `MonitorCallback` in `register_monitor`.
                let callback: MonitorCallback = unsafe { std::mem::transmute(callback) };
                callback(context as *mut c_void, Arc::as_ptr(self), port);
            }
        } else {
            for (_, context, callback) in overflow {
                // SAFETY: stored from a `MonitorCallback` in `register_monitor`.
                let callback: MonitorCallback = unsafe { std::mem::transmute(callback) };
                callback(context as *mut c_void, Arc::as_ptr(self), port);
            }
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The process queue: `None` until first used (then a thread-pool queue),
/// `Some(None)` once the title clears it.
static PROCESS_QUEUE: Mutex<Option<Option<Arc<Queue>>>> = Mutex::new(None);

fn process_queue() -> Option<Arc<Queue>> {
    lock(&PROCESS_QUEUE)
        .get_or_insert_with(|| {
            Some(Queue::new([
                Port::new(Mode::ThreadPool),
                Port::new(Mode::ThreadPool),
            ]))
        })
        .clone()
}

/// A new reference to the queue behind `handle` (null: the process queue).
fn queue(handle: *const Queue) -> Option<Arc<Queue>> {
    if handle.is_null() {
        return process_queue();
    }
    // SAFETY: a handle we returned, which the title has not closed.
    unsafe {
        Arc::increment_strong_count(handle);
        Some(Arc::from_raw(handle))
    }
}

pub fn XTaskQueueCreate(work: u32, completion: u32, out: *mut *const Queue) -> HRESULT {
    let (Some(work), Some(completion)) = (Mode::from_raw(work), Mode::from_raw(completion)) else {
        return E_INVALIDARG;
    };
    if out.is_null() {
        return E_INVALIDARG;
    }
    let queue = Queue::new([Port::new(work), Port::new(completion)]);
    // SAFETY: checked non-null; the title passes room for a handle.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

/// A port handle points at the port, which its queue keeps alive.
pub fn XTaskQueueGetPort(handle: *const Queue, port: u32, out: *mut *const c_void) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    if port > COMPLETION || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::as_ptr(&queue.ports[port as usize]).cast()) };
    S_OK
}

pub fn XTaskQueueCreateComposite(
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    if work.is_null() || completion.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let port = |p: *const c_void| {
        // SAFETY: a port handle from `XTaskQueueGetPort`, whose queue is open.
        unsafe {
            Arc::increment_strong_count(p.cast::<Port>());
            Arc::from_raw(p.cast::<Port>())
        }
    };
    let queue = Queue::new([port(work), port(completion)]);
    // SAFETY: checked non-null.
    unsafe { out.write(Arc::into_raw(queue)) };
    S_OK
}

pub fn XTaskQueueDuplicateHandle(handle: *const Queue, out: *mut *const Queue) -> HRESULT {
    match queue(handle) {
        Some(queue) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(Arc::into_raw(queue)) };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

pub fn XTaskQueueCloseHandle(handle: *const Queue) {
    if !handle.is_null() {
        // SAFETY: a handle we returned; this drops its reference.
        unsafe { Arc::decrement_strong_count(handle) };
    }
}

/// Runs one queued callback of a manual port; false if none came in time.
pub fn XTaskQueueDispatch(handle: *const Queue, port: u32, timeout_ms: u32) -> bool {
    let owned;
    let queue: &Queue = if handle.is_null() {
        let Some(pq) = process_queue() else {
            return false;
        };
        owned = pq;
        &owned
    } else {
        // SAFETY: a handle we returned, which the title has not closed.
        unsafe { &*handle }
    };
    let Some(port) = queue.ports.get(port as usize) else {
        return false;
    };
    if port.mode != Mode::Manual {
        return false;
    }
    match port.take(timeout_ms) {
        Some(task) => {
            task.run(false);
            true
        }
        None => false,
    }
}

pub fn XTaskQueueSubmitDelayedCallback(
    handle: *const Queue,
    port: u32,
    delay_ms: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    match (queue(handle), callback) {
        (Some(queue), Some(callback)) => queue.submit(port, delay_ms, Task::new(context, callback)),
        _ => E_INVALIDARG,
    }
}

/// Cancels what is still queued (callbacks see `canceled`), refuses new
/// work, then calls `callback`.
pub fn XTaskQueueTerminate(
    handle: *const Queue,
    _wait: bool,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    let Some(queue) = queue(handle) else {
        return E_INVALIDARG;
    };
    queue.terminated.store(true, Ordering::Release);
    for port in &queue.ports {
        let pending: Vec<Task> = {
            let mut tasks = lock(&port.tasks);
            port.pending.store(0, Ordering::Release);
            tasks.drain(..).collect()
        };
        for task in pending {
            task.run(true);
        }
    }
    if let Some(callback) = callback {
        callback(context);
    }
    S_OK
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

pub fn XTaskQueueRegisterMonitor(
    handle: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    let (Some(queue), Some(callback)) = (queue(handle), callback) else {
        return E_INVALIDARG;
    };
    if token.is_null() {
        return E_INVALIDARG;
    }
    let id = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed);
    {
        let mut monitors = lock(&queue.monitors);
        monitors.push((id, context as usize, callback as usize));
        queue.monitor_count.store(monitors.len(), Ordering::Release);
    }
    // SAFETY: checked non-null.
    unsafe { token.write(id) };
    S_OK
}

pub fn XTaskQueueUnregisterMonitor(handle: *const Queue, token: u64) {
    if let Some(queue) = queue(handle) {
        let mut monitors = lock(&queue.monitors);
        monitors.retain(|m| m.0 != token);
        queue.monitor_count.store(monitors.len(), Ordering::Release);
    }
}

/// A new handle to the process queue, if there is one.
pub fn XTaskQueueGetCurrentProcessTaskQueue(out: *mut *const Queue) -> bool {
    let found = process_queue();
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(found.clone().map_or(std::ptr::null(), Arc::into_raw)) };
    }
    found.is_some()
}

pub fn XTaskQueueSetCurrentProcessTaskQueue(handle: *const Queue) {
    let new = if handle.is_null() {
        None
    } else {
        queue(handle)
    };
    *lock(&PROCESS_QUEUE) = Some(new);
}

/// An async block: what the title fills in, then the system area.
#[repr(C)]
pub struct AsyncBlock {
    pub queue: *const Queue,
    pub context: *mut c_void,
    pub callback: Option<CompletionRoutine>,
    /// Ours: [unused, status, result size, unused].
    pub internal: [usize; 4],
}

#[repr(C)]
pub struct ProviderData {
    pub block: *mut AsyncBlock,
    pub buffer_size: usize,
    pub buffer: *mut c_void,
    pub context: *mut c_void,
}

const OP_BEGIN: u32 = 0;
const OP_DO_WORK: u32 = 1;
const OP_GET_RESULT: u32 = 2;
const OP_CANCEL: u32 = 3;
const OP_CLEANUP: u32 = 4;

/// One call begun on a block. Tasks, workers and waiters hold the call
/// itself, never only the block's address: a call that is over never acts
/// on its block again, even once the title has begun a new call there (the
/// generation tells the two apart in logs).
struct Call {
    generation: u64,
    block: usize,
    provider: Provider,
    context: usize,
    identity: usize,
    /// The block's queue (a reference of ours, as the runtime keeps a
    /// duplicate handle) and completion routine, captured by `XAsyncBegin`
    /// while the block is the title's to read; a completion never reads them
    /// from the block again.
    queue: Option<Arc<Queue>>,
    routine: Option<CompletionRoutine>,
    phase: Mutex<Phase>,
    signaled: Condvar,
}

/// Where a call stands, in order: pending; completing (the first completion
/// claimed it); result published in the block (the call leaves `CALLS` then
/// if it has no payload, or once `XAsyncGetResult` takes the payload);
/// signaled (its completion routine has returned, or it has none: waiters
/// go). The provider's cleanup runs once, never while one of its begin,
/// do-work or cancel operations runs on the call, and never before the call
/// is completing.
#[derive(Default)]
struct Phase {
    completing: bool,
    /// A completion that claimed the call while a provider operation ran
    /// on another thread: the last operation to return publishes it.
    deferred: Option<(HRESULT, usize)>,
    /// Provider operations running on the call (begin, do-work, cancel).
    active: usize,
    /// Cleanup asked for while an operation ran: the last one runs it.
    cleanup_pending: bool,
    /// The result, once published in the block.
    result: Option<HRESULT>,
    signaled: bool,
    cancel_requested: bool,
}

impl Call {
    fn provider(&self, op: u32, size: usize, buffer: *mut c_void) -> HRESULT {
        let data = ProviderData {
            block: self.block as *mut AsyncBlock,
            buffer_size: size,
            buffer,
            context: self.context as *mut c_void,
        };
        (self.provider)(op, &data)
    }

    /// Runs the provider's cleanup now, or when its last running operation
    /// returns.
    fn clean_up(&self) {
        {
            let mut phase = lock(&self.phase);
            if phase.active > 0 {
                phase.cleanup_pending = true;
                return;
            }
        }
        self.provider(OP_CLEANUP, 0, std::ptr::null_mut());
    }
}

#[derive(Default)]
struct Registry {
    /// The call that owns each block: begun, and its payload not yet taken
    /// (a call without one leaves when its result is published).
    calls: HashMap<usize, Arc<Call>>,
    /// Blocks whose last call ended after `XAsyncCancel`, until a call is
    /// begun on them again: the provider may still acknowledge the cancel
    /// with a completion of its own.
    canceled: HashSet<usize>,
}

impl Registry {
    fn forget(&mut self, call: &Arc<Call>) {
        if self
            .calls
            .get(&call.block)
            .is_some_and(|owner| Arc::ptr_eq(owner, call))
        {
            self.calls.remove(&call.block);
        }
    }
}

/// Calls by block address. Results are published under this lock, so a
/// lookup either finds the call or sees its result in the block.
static CALLS: LazyLock<Mutex<Registry>> = LazyLock::new(Default::default);

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Generations of the calls whose provider operations run on this
    /// thread, nested ones included.
    static ACTIVE: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    /// The generation whose completion routine runs on this thread (0: none).
    static IN_ROUTINE: Cell<u64> = const { Cell::new(0) };
}

/// The call that owns `block`.
fn owner(block: *mut AsyncBlock) -> Option<Arc<Call>> {
    lock(&CALLS).calls.get(&(block as usize)).cloned()
}

/// The block's status and result-size words.
fn words(block: *mut AsyncBlock) -> (&'static AtomicUsize, &'static AtomicUsize) {
    // SAFETY: the title's block outlives the call; its system area is ours.
    unsafe {
        let internal = std::ptr::addr_of_mut!((*block).internal).cast::<AtomicUsize>();
        (&*internal.add(1), &*internal.add(2))
    }
}

fn status(block: *mut AsyncBlock) -> HRESULT {
    words(block).0.load(Ordering::Acquire) as u32 as i32
}

/// Starts a provider operation on `call`; false once the call is
/// completing, when no operation may start on it any more.
fn enter(call: &Call) -> bool {
    {
        let mut phase = lock(&call.phase);
        if phase.completing {
            return false;
        }
        phase.active += 1;
    }
    ACTIVE.with(|a| a.borrow_mut().push(call.generation));
    true
}

/// Ends a provider operation. The last one out publishes a completion
/// deferred meanwhile, or runs a cleanup asked for meanwhile.
fn leave(call: &Arc<Call>) {
    ACTIVE.with(|a| {
        let mut a = a.borrow_mut();
        if let Some(i) = a.iter().rposition(|g| *g == call.generation) {
            a.remove(i);
        }
    });
    let (deferred, cleanup) = {
        let mut phase = lock(&call.phase);
        phase.active -= 1;
        if phase.active > 0 {
            (None, false)
        } else {
            (
                phase.deferred.take(),
                std::mem::take(&mut phase.cleanup_pending),
            )
        }
    };
    if let Some((result, size)) = deferred {
        publish(call, result, size);
    } else if cleanup {
        call.provider(OP_CLEANUP, 0, std::ptr::null_mut());
    }
}

/// Who completes a call, for what a completion that comes too late means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    /// The provider, through `XAsyncComplete`.
    Provider,
    /// The result of a do-work operation.
    Work,
    /// The worker thread of [`pending_with`].
    Worker,
    /// `XAsyncCancel`.
    Cancel,
    /// A failed begin.
    Begin,
}

/// Completions that came for a call already completing (the first one
/// wins); none of them touches the block.
static LATE_COMPLETIONS: AtomicU64 = AtomicU64::new(0);

/// Completes `call` (the first completion wins). Its result is published at
/// once unless a provider operation runs on another thread: then the last
/// one to return publishes it, so the title never sees the call over (and
/// frees or reuses the block) while the provider still works on it.
fn complete(call: &Arc<Call>, result: HRESULT, size: usize, source: Source) {
    if result == E_PENDING {
        return;
    }
    {
        let mut phase = lock(&call.phase);
        if phase.completing {
            let canceled = phase.cancel_requested;
            drop(phase);
            late(call, result, source, canceled);
            return;
        }
        phase.completing = true;
        let mine = ACTIVE.with(|a| a.borrow().iter().filter(|g| **g == call.generation).count());
        if phase.active > mine {
            phase.deferred = Some((result, size));
            return;
        }
    }
    publish(call, result, size);
}

/// A completion for a call already completing.
fn late(call: &Call, result: HRESULT, source: Source, canceled: bool) {
    LATE_COMPLETIONS.fetch_add(1, Ordering::Relaxed);
    let now = lock(&CALLS).calls.get(&call.block).map(|c| c.generation);
    let detail = || {
        format!(
            "call {} on block {:#x} ({source:?}, result {result:#x}); the block's call now: {now:?}",
            call.generation, call.block
        )
    };
    match source {
        // Only the worker completes these calls, unless they are canceled.
        Source::Worker if !canceled => {
            crate::loud::invariant(
                "xasync: a call's worker found it completed by something else",
                detail,
            );
        }
        Source::Worker => tracing::warn!(
            "xasync: the work of a canceled call finished after the cancel; its result is dropped: {}",
            detail()
        ),
        _ => tracing::trace!(
            "xasync: a later completion of a call is ignored: {}",
            detail()
        ),
    }
}

/// Publishes the result of a call that `complete` claimed, then signals it:
/// at once without a completion routine, else once the routine returned.
fn publish(call: &Arc<Call>, result: HRESULT, size: usize) {
    extern "system" fn routine(context: *mut c_void, _canceled: bool) {
        // SAFETY: `Arc::into_raw` below; a task runs once.
        let call = unsafe { Arc::from_raw(context.cast_const().cast::<Call>()) };
        if let Some(routine) = call.routine {
            let outer = IN_ROUTINE.replace(call.generation);
            routine(call.block as *mut AsyncBlock);
            IN_ROUTINE.set(outer);
        }
        let mut phase = lock(&call.phase);
        phase.signaled = true;
        call.signaled.notify_all();
    }
    let block = call.block as *mut AsyncBlock;
    let release = result < 0 || size == 0;
    if release {
        // Before the result is published: the block is still the title's
        // and its waiters still wait.
        call.clean_up();
    }
    {
        let mut registry = lock(&CALLS);
        let mut phase = lock(&call.phase);
        let (status, required) = words(block);
        required.store(size, Ordering::Release);
        status.store(result as u32 as usize, Ordering::Release);
        phase.result = Some(result);
        if release {
            registry.forget(call);
            if phase.cancel_requested {
                registry.canceled.insert(call.block);
            }
        }
        if call.routine.is_none() {
            phase.signaled = true;
            call.signaled.notify_all();
        }
    }
    // From here on the title may free or reuse the block.
    if call.routine.is_some() {
        let task = Task::new(Arc::into_raw(call.clone()).cast_mut().cast(), routine);
        match &call.queue {
            Some(queue) if queue.submit(COMPLETION, 0, task) == S_OK => {}
            _ => task.run(true),
        }
    }
}

pub fn XAsyncBegin(
    block: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    _identity_name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    let Some(provider) = provider else {
        return E_INVALIDARG;
    };
    if block.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's block, valid while it begins a call on it.
    let (handle, routine) = unsafe { ((*block).queue, (*block).callback) };
    let call = Arc::new(Call {
        generation: NEXT_GENERATION.fetch_add(1, Ordering::Relaxed),
        block: block as usize,
        provider,
        context: context as usize,
        identity: identity as usize,
        queue: queue(handle),
        routine,
        // The begin operation runs from the start.
        phase: Mutex::new(Phase {
            active: 1,
            ..Phase::default()
        }),
        signaled: Condvar::new(),
    });
    {
        let mut registry = lock(&CALLS);
        if registry.calls.contains_key(&(block as usize)) {
            return E_INVALIDARG;
        }
        registry.canceled.remove(&(block as usize));
        let (status, size) = words(block);
        status.store(E_PENDING as u32 as usize, Ordering::Release);
        size.store(0, Ordering::Release);
        registry.calls.insert(block as usize, call.clone());
    }
    ACTIVE.with(|a| a.borrow_mut().push(call.generation));
    let hr = call.provider(OP_BEGIN, 0, std::ptr::null_mut());
    leave(&call);
    // A failed begin fails the call, so the completion routine still runs.
    if hr < 0 {
        complete(&call, hr, 0, Source::Begin);
    }
    S_OK
}

/// Queues the provider's `DoWork` on the call's work port.
pub fn XAsyncSchedule(block: *mut AsyncBlock, delay_ms: u32) -> HRESULT {
    extern "system" fn work(context: *mut c_void, canceled: bool) {
        // SAFETY: `Arc::into_raw` below; a task runs once.
        let call = unsafe { Arc::from_raw(context.cast_const().cast::<Call>()) };
        if !enter(&call) {
            // Over (canceled, say): nothing is left to do.
            return;
        }
        let hr = if canceled {
            E_ABORT
        } else {
            call.provider(OP_DO_WORK, 0, std::ptr::null_mut())
        };
        leave(&call);
        if hr != E_PENDING {
            complete(&call, hr, 0, Source::Work);
        }
    }
    if block.is_null() {
        return E_INVALIDARG;
    }
    let Some(call) = owner(block) else {
        return E_INVALIDARG;
    };
    let Some(queue) = call.queue.clone() else {
        return E_INVALIDARG;
    };
    let context = Arc::into_raw(call);
    let hr = queue.submit(WORK, delay_ms, Task::new(context.cast_mut().cast(), work));
    if hr != S_OK {
        // Refused, so the task never runs.
        // SAFETY: still ours.
        drop(unsafe { Arc::from_raw(context) });
    }
    hr
}

/// Records the result of the call on `block` (the first one wins), then
/// runs or queues its completion routine on the call's completion port.
pub fn XAsyncComplete(block: *mut AsyncBlock, result: HRESULT, required_size: usize) {
    if result == E_PENDING {
        return;
    }
    let found = {
        let registry = lock(&CALLS);
        match registry.calls.get(&(block as usize)) {
            Some(call) => Ok(call.clone()),
            None => Err(registry.canceled.contains(&(block as usize))),
        }
    };
    match found {
        Ok(call) => complete(&call, result, required_size, Source::Provider),
        // A provider acknowledging a cancel that already ended the call.
        Err(true) => tracing::debug!(
            "xasync: a completion for block {block:p} after its call was canceled is ignored (result {result:#x})"
        ),
        Err(false) => {
            crate::loud::fail(
                "xasync: a completion for a block with no call in flight",
                || format!("block {block:p}, result {result:#x}, size {required_size}; ignored"),
            );
        }
    }
}

/// The call's status; with `wait`, a call in flight is waited for until
/// its completion routine has returned (the documented contract), and its
/// own result returned.
pub fn XAsyncGetStatus(block: *mut AsyncBlock, wait: bool) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    if wait && let Some(call) = owner(block) {
        if IN_ROUTINE.get() == call.generation {
            // Its own completion routine waits for it: it could never end.
            let result = lock(&call.phase).result;
            tracing::debug!(
                "xasync: a wait from the call's own completion routine returns at once"
            );
            return result.unwrap_or(E_PENDING);
        }
        let phase = call
            .signaled
            .wait_while(lock(&call.phase), |p| !p.signaled)
            .unwrap_or_else(|e| e.into_inner());
        // The call's own result: the block may hold a new call by now.
        return phase.result.unwrap_or(E_PENDING);
    }
    status(block)
}

pub fn XAsyncGetResultSize(block: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    if block.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    let hr = status(block);
    // Any nonnegative completion carries a result, not just S_OK: S_FALSE
    // is a success code too and a provider may return data with it.
    if hr >= 0 {
        // SAFETY: checked non-null.
        unsafe { out.write(words(block).1.load(Ordering::Acquire)) };
    }
    hr
}

/// Asks the provider to cancel; the call fails with `E_ABORT` unless the
/// provider completed it first. Nothing happens once the call is completing.
pub fn XAsyncCancel(block: *mut AsyncBlock) {
    let Some(call) = owner(block) else { return };
    if !enter(&call) {
        return;
    }
    lock(&call.phase).cancel_requested = true;
    call.provider(OP_CANCEL, 0, std::ptr::null_mut());
    leave(&call);
    complete(&call, E_ABORT, 0, Source::Cancel);
}

/// Has the provider write the result into `buffer`, then ends the call.
pub fn XAsyncGetResult(
    block: *mut AsyncBlock,
    identity: *const c_void,
    buffer_size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    if block.is_null() {
        return E_INVALIDARG;
    }
    // Checked and taken under one lock: one caller gets the payload, and a
    // call refused for a retriable reason stays.
    let (call, size) = {
        let mut registry = lock(&CALLS);
        let hr = status(block);
        let size = words(block).1.load(Ordering::Acquire);
        if hr < 0 || size == 0 {
            drop(registry);
            if hr >= 0 && !used.is_null() {
                // SAFETY: checked non-null.
                unsafe { used.write(0) };
            }
            return hr;
        }
        // A published result with a payload: the owner, if any, is its call.
        let Some(call) = registry.calls.get(&(block as usize)) else {
            return E_ILLEGAL_METHOD_CALL;
        };
        if call.identity != identity as usize {
            return E_INVALIDARG;
        }
        if buffer_size < size || buffer.is_null() {
            return E_NOT_SUFFICIENT_BUFFER;
        }
        let call = call.clone();
        registry.forget(&call);
        (call, size)
    };
    let hr = call.provider(OP_GET_RESULT, buffer_size, buffer);
    if !used.is_null() {
        // SAFETY: checked non-null.
        unsafe { used.write(size) };
    }
    call.clean_up();
    hr
}

/// Starts a call on `block` that is already over: it completes with `hr`
/// and no result data, through the block's completion port as usual.
pub fn finished(block: *mut AsyncBlock, identity: *const c_void, hr: HRESULT) -> HRESULT {
    finished_with(
        block,
        identity,
        if hr < 0 { Err(hr) } else { Ok(Vec::new()) },
    )
}

/// Like [`finished`], with the bytes `XAsyncGetResult` hands out for
/// `identity` (an error has none).
pub fn finished_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    result: Result<Vec<u8>, HRESULT>,
) -> HRESULT {
    type Data = Result<Vec<u8>, HRESULT>;
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // boxed result until cleanup frees it.
        let data = unsafe { &*data };
        let result = data.context.cast::<Data>();
        match op {
            // SAFETY: boxed in `finished_with`; nothing runs after cleanup.
            OP_CLEANUP => drop(unsafe { Box::from_raw(result) }),
            OP_BEGIN => {
                // SAFETY: as above; cleanup waits for this operation.
                let (hr, len) = match unsafe { &*result } {
                    Ok(bytes) => (S_OK, bytes.len()),
                    Err(hr) => (*hr, 0),
                };
                XAsyncComplete(data.block, hr, len);
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                if let Ok(bytes) = &*result {
                    data.buffer
                        .cast::<u8>()
                        .copy_from(bytes.as_ptr(), bytes.len());
                }
            },
            _ => {}
        }
        S_OK
    }
    let context = Box::into_raw(Box::new(result));
    let hr = XAsyncBegin(
        block,
        context.cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // Refused before the call existed, so no cleanup will come.
        // SAFETY: still ours.
        drop(unsafe { Box::from_raw(context) });
    }
    hr
}

/// Like [`finished_with`], but the result comes from `work`, run on a
/// thread of ours; the call stays pending until it returns (a dialog, say).
/// A cancel ends the call at once; the work's result, when it comes, is
/// dropped without touching the block.
pub fn pending_with(
    block: *mut AsyncBlock,
    identity: *const c_void,
    work: impl FnOnce() -> Result<Vec<u8>, HRESULT> + Send + 'static,
) -> HRESULT {
    type WorkFn = Box<dyn FnOnce() -> Result<Vec<u8>, HRESULT> + Send>;
    /// Shared by the call (its provider context, released at cleanup) and
    /// the worker, so neither outlives what it uses.
    struct Pending {
        work: Mutex<Option<WorkFn>>,
        bytes: Mutex<Vec<u8>>,
    }
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data; the context is the
        // call's reference to the shared state until cleanup releases it.
        let data = unsafe { &*data };
        let pending = data.context.cast_const().cast::<Pending>();
        match op {
            // SAFETY: from `Arc::into_raw` in `pending_with`, released once.
            OP_CLEANUP => drop(unsafe { Arc::from_raw(pending) }),
            OP_BEGIN => {
                // SAFETY: the call's reference lives until cleanup, which
                // waits for this operation; the worker gets its own.
                let pending = unsafe {
                    Arc::increment_strong_count(pending);
                    Arc::from_raw(pending)
                };
                let call = owner(data.block).filter(|c| c.context == data.context as usize);
                let Some(call) = call else {
                    crate::loud::invariant(
                        "xasync: a call being begun is not its block's owner",
                        || format!("block {:p}", data.block),
                    );
                    return E_ABORT;
                };
                let work = lock(&pending.work).take();
                std::thread::spawn(move || {
                    let result = work.map_or(Err(E_ABORT), |work| work());
                    let (hr, len) = match &result {
                        Ok(bytes) => (S_OK, bytes.len()),
                        Err(hr) => (*hr, 0),
                    };
                    if let Ok(bytes) = result {
                        *lock(&pending.bytes) = bytes;
                    }
                    // The call itself, not its block: after a cancel the
                    // block may hold a new call.
                    complete(&call, hr, len, Source::Worker);
                });
            }
            // SAFETY: as above; the runtime checked the buffer's size.
            OP_GET_RESULT => unsafe {
                let bytes = lock(&(*pending).bytes);
                data.buffer
                    .cast::<u8>()
                    .copy_from(bytes.as_ptr(), bytes.len());
            },
            _ => {}
        }
        S_OK
    }
    let pending = Arc::new(Pending {
        work: Mutex::new(Some(Box::new(work))),
        bytes: Mutex::default(),
    });
    let context = Arc::into_raw(pending);
    let hr = XAsyncBegin(
        block,
        context.cast_mut().cast(),
        identity,
        std::ptr::null(),
        Some(provider),
    );
    if hr < 0 {
        // SAFETY: refused before the call existed; still ours.
        drop(unsafe { Arc::from_raw(context) });
    }
    hr
}

/// The result of a call begun with [`finished_with`] for `identity`, as a
/// `T` written through `out`.
pub fn result<T>(block: *mut AsyncBlock, identity: *const c_void, out: *mut T) -> HRESULT {
    XAsyncGetResult(
        block,
        identity,
        size_of::<T>(),
        out.cast(),
        std::ptr::null_mut(),
    )
}

/// The bytes of a value, for [`finished_with`].
pub fn bytes<T: Copy>(value: T) -> Vec<u8> {
    // SAFETY: a `Copy` value is plain data; padding bytes are never read.
    unsafe { std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<T>()) }.to_vec()
}

type Work = extern "system" fn(*mut AsyncBlock) -> HRESULT;

/// Runs `work` on the block's work port as an async call of its own; its
/// return value is the call's result.
pub fn XAsyncRun(block: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                // SAFETY: the context is the `Work` given to `XAsyncRun`.
                let work = unsafe { std::mem::transmute::<*mut c_void, Work>(data.context) };
                work(data.block)
            }
            _ => S_OK,
        }
    }
    let Some(work) = work else {
        return E_INVALIDARG;
    };
    let identity = XAsyncRun as *const c_void;
    XAsyncBegin(
        block,
        work as *mut c_void,
        identity,
        std::ptr::null(),
        Some(provider),
    )
}

// The object `QueryApiImpl` returns. Each method takes the object first,
// then the API's arguments; slot offsets as titles call them.

pub static OBJECT: Object = Object::new("task queue", &VTABLE);

/// Its interface id is the provider's.
pub const INTERFACES: &[Interface] = &[(PROVIDER, PROVIDER, &OBJECT)];

type This = *const Object;
extern "system" fn m_get_status(_: This, b: *mut AsyncBlock, wait: u8) -> HRESULT {
    XAsyncGetStatus(b, wait != 0)
}
extern "system" fn m_get_result_size(_: This, b: *mut AsyncBlock, out: *mut usize) -> HRESULT {
    XAsyncGetResultSize(b, out)
}
extern "system" fn m_cancel(_: This, b: *mut AsyncBlock) {
    XAsyncCancel(b)
}
extern "system" fn m_run(_: This, b: *mut AsyncBlock, work: Option<Work>) -> HRESULT {
    XAsyncRun(b, work)
}
extern "system" fn m_begin(
    _: This,
    b: *mut AsyncBlock,
    context: *mut c_void,
    identity: *const c_void,
    name: *const u8,
    provider: Option<Provider>,
) -> HRESULT {
    XAsyncBegin(b, context, identity, name, provider)
}
extern "system" fn m_schedule(_: This, b: *mut AsyncBlock, delay: u32) -> HRESULT {
    XAsyncSchedule(b, delay)
}
extern "system" fn m_complete(_: This, b: *mut AsyncBlock, hr: HRESULT, size: usize) {
    XAsyncComplete(b, hr, size)
}
extern "system" fn m_get_result(
    _: This,
    b: *mut AsyncBlock,
    identity: *const c_void,
    size: usize,
    buffer: *mut c_void,
    used: *mut usize,
) -> HRESULT {
    XAsyncGetResult(b, identity, size, buffer, used)
}
extern "system" fn m_create(
    _: This,
    work: u32,
    completion: u32,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreate(work, completion, out)
}
extern "system" fn m_create_composite(
    _: This,
    work: *const c_void,
    completion: *const c_void,
    out: *mut *const Queue,
) -> HRESULT {
    XTaskQueueCreateComposite(work, completion, out)
}
extern "system" fn m_get_port(
    _: This,
    q: *const Queue,
    port: u32,
    out: *mut *const c_void,
) -> HRESULT {
    XTaskQueueGetPort(q, port, out)
}
extern "system" fn m_duplicate(_: This, q: *const Queue, out: *mut *const Queue) -> HRESULT {
    XTaskQueueDuplicateHandle(q, out)
}
extern "system" fn m_dispatch(_: This, q: *const Queue, port: u32, timeout: u32) -> bool {
    XTaskQueueDispatch(q, port, timeout)
}
extern "system" fn m_close(_: This, q: *const Queue) {
    XTaskQueueCloseHandle(q)
}
extern "system" fn m_submit(
    _: This,
    q: *const Queue,
    port: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, 0, context, callback)
}
extern "system" fn m_submit_delayed(
    _: This,
    q: *const Queue,
    port: u32,
    delay: u32,
    context: *mut c_void,
    callback: Option<Callback>,
) -> HRESULT {
    XTaskQueueSubmitDelayedCallback(q, port, delay, context, callback)
}
extern "system" fn m_terminate(
    _: This,
    q: *const Queue,
    wait: u8,
    context: *mut c_void,
    callback: Option<TerminatedCallback>,
) -> HRESULT {
    XTaskQueueTerminate(q, wait != 0, context, callback)
}
extern "system" fn m_register_monitor(
    _: This,
    q: *const Queue,
    context: *mut c_void,
    callback: Option<MonitorCallback>,
    token: *mut u64,
) -> HRESULT {
    XTaskQueueRegisterMonitor(q, context, callback, token)
}
extern "system" fn m_unregister_monitor(_: This, q: *const Queue, token: u64) {
    XTaskQueueUnregisterMonitor(q, token)
}
extern "system" fn m_get_process_queue(_: This, out: *mut *const Queue) -> bool {
    XTaskQueueGetCurrentProcessTaskQueue(out)
}
extern "system" fn m_set_process_queue(_: This, q: *const Queue) {
    XTaskQueueSetCurrentProcessTaskQueue(q)
}
/// The runtime's debug check that the caller is not a time-critical thread,
/// which every runtime call in a title makes first.
extern "system" fn m_check_thread(_: This) {}

static VTABLE: Methods<31> = Methods([
    missing::<0> as *const (),         // 0x00 QueryInterface
    add_ref as *const (),              // 0x08 AddRef
    add_ref as *const (),              // 0x10 Release: the object is static
    m_get_status as *const (),         // 0x18
    m_get_result_size as *const (),    // 0x20
    m_cancel as *const (),             // 0x28
    m_run as *const (),                // 0x30
    m_begin as *const (),              // 0x38
    missing::<8> as *const (),         // 0x40
    m_schedule as *const (),           // 0x48
    m_complete as *const (),           // 0x50
    m_get_result as *const (),         // 0x58
    m_create as *const (),             // 0x60
    m_create_composite as *const (),   // 0x68
    m_get_port as *const (),           // 0x70
    m_duplicate as *const (),          // 0x78
    m_dispatch as *const (),           // 0x80
    m_close as *const (),              // 0x88
    m_submit as *const (),             // 0x90
    m_submit_delayed as *const (),     // 0x98
    missing::<20> as *const (),        // 0xa0 register a wait handle
    missing::<21> as *const (),        // 0xa8 unregister it
    m_terminate as *const (),          // 0xb0
    m_register_monitor as *const (),   // 0xb8
    m_unregister_monitor as *const (), // 0xc0
    m_get_process_queue as *const (),  // 0xc8
    m_set_process_queue as *const (),  // 0xd0
    missing::<27> as *const (),        // 0xd8 thread time-sensitivity
    missing::<28> as *const (),        // 0xe0
    m_check_thread as *const (),       // 0xe8
    missing::<30> as *const (),        // 0xf0
]);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    fn slot<F: Copy>(offset: usize) -> F {
        crate::modules::xgameruntime::method(&OBJECT, offset)
    }

    static RAN: AtomicU32 = AtomicU32::new(0);
    extern "system" fn count(context: *mut c_void, canceled: bool) {
        RAN.fetch_add(
            if canceled { 100 } else { context as u32 },
            Ordering::SeqCst,
        );
    }

    #[test]
    fn manual_ports_run_callbacks_when_dispatched() {
        type Create = extern "system" fn(This, u32, u32, *mut *const Queue) -> HRESULT;
        type Submit = extern "system" fn(This, *const Queue, u32, *mut c_void, Callback) -> HRESULT;
        type Dispatch = extern "system" fn(This, *const Queue, u32, u32) -> bool;
        type Close = extern "system" fn(This, *const Queue);
        let this: This = &OBJECT;
        let mut q = std::ptr::null();
        assert_eq!(slot::<Create>(0x60)(this, 0, 0, &mut q), S_OK);
        assert_eq!(
            slot::<Submit>(0x90)(this, q, COMPLETION, 5 as *mut c_void, count),
            S_OK
        );
        assert_eq!(RAN.load(Ordering::SeqCst), 0, "manual: nothing runs yet");
        assert!(
            !slot::<Dispatch>(0x80)(this, q, WORK, 0),
            "work port is empty"
        );
        assert!(slot::<Dispatch>(0x80)(this, q, COMPLETION, 0));
        assert_eq!(RAN.load(Ordering::SeqCst), 5);
        assert!(!slot::<Dispatch>(0x80)(this, q, COMPLETION, 0));
        slot::<Close>(0x88)(this, q);
    }

    /// A provider that schedules its work and returns a u64 result.
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: the runtime passes valid provider data.
        let data = unsafe { &*data };
        match op {
            OP_BEGIN => XAsyncSchedule(data.block, 0),
            OP_DO_WORK => {
                XAsyncComplete(data.block, S_OK, 8);
                S_OK
            }
            OP_GET_RESULT => {
                // SAFETY: at least 8 bytes, checked by the runtime.
                unsafe { data.buffer.cast::<u64>().write(data.context as u64) };
                S_OK
            }
            _ => S_OK,
        }
    }

    static COMPLETED: AtomicU32 = AtomicU32::new(0);
    extern "system" fn completed(_: *mut AsyncBlock) {
        COMPLETED.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn async_calls_complete_and_return_results() {
        let mut q = std::ptr::null();
        // Work on a thread pool, completion dispatched by hand.
        assert_eq!(XTaskQueueCreate(1, 0, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: Some(completed),
            internal: [0; 4],
        };
        let identity = 0x1d as *const c_void;
        assert_eq!(
            XAsyncBegin(
                &mut block,
                42 as *mut c_void,
                identity,
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        // This thread dispatches the completion port, and a wait returns only
        // once the completion routine has run: dispatch (it waits for the
        // completion to come), then wait.
        assert_eq!(COMPLETED.load(Ordering::SeqCst), 0, "completion is manual");
        assert!(XTaskQueueDispatch(q, COMPLETION, INFINITE));
        assert_eq!(COMPLETED.load(Ordering::SeqCst), 1);
        assert_eq!(XAsyncGetStatus(&mut block, true), S_OK);
        let mut size = 0;
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), S_OK);
        assert_eq!(size, 8);

        let mut value = 0u64;
        let mut small = 0u32;
        let out = (&mut small as *mut u32).cast();
        assert_eq!(
            XAsyncGetResult(&mut block, identity, 4, out, std::ptr::null_mut()),
            E_NOT_SUFFICIENT_BUFFER
        );
        let out = (&mut value as *mut u64).cast();
        let mut used = 0;
        assert_eq!(
            XAsyncGetResult(&mut block, identity, 8, out, &mut used),
            S_OK
        );
        assert_eq!((value, used), (42, 8));
        assert!(owner(&mut block).is_none(), "the call ends with its result");
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn a_nonnegative_completion_still_returns_its_payload() {
        const S_FALSE: HRESULT = 1;
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            match op {
                OP_BEGIN => XAsyncSchedule(data.block, 0),
                OP_DO_WORK => {
                    XAsyncComplete(data.block, S_FALSE, 8);
                    S_OK
                }
                OP_GET_RESULT => {
                    // SAFETY: the caller checked eight bytes.
                    unsafe { data.buffer.cast::<u64>().write(0x1234) };
                    S_OK
                }
                _ => S_OK,
            }
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        let identity = 0x77 as *const c_void;
        assert_eq!(
            XAsyncBegin(&mut block, std::ptr::null_mut(), identity, std::ptr::null(), Some(provider)),
            S_OK
        );
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(XAsyncGetStatus(&mut block, false), S_FALSE);
        let mut size = 0;
        assert_eq!(XAsyncGetResultSize(&mut block, &mut size), S_FALSE);
        assert_eq!(size, 8);
        let mut value = 0u64;
        let mut used = 0;
        assert_eq!(
            XAsyncGetResult(&mut block, identity, 8, (&mut value as *mut u64).cast(), &mut used),
            S_OK
        );
        assert_eq!((value, used), (0x1234, 8));
        assert!(owner(&raw mut block).is_none(), "the call ends with its result");
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn run_returns_the_work_result() {
        extern "system" fn work(_: *mut AsyncBlock) -> HRESULT {
            E_ABORT
        }
        let mut block = AsyncBlock {
            queue: std::ptr::null(),
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        };
        assert_eq!(
            slot::<extern "system" fn(This, *mut AsyncBlock, Option<Work>) -> HRESULT>(0x30)(
                &OBJECT,
                &mut block,
                Some(work)
            ),
            S_OK
        );
        assert_eq!(XAsyncGetStatus(&mut block, true), E_ABORT);
    }

    #[test]
    fn pool_callbacks_may_wait_for_each_other() {
        static SECOND: AtomicBool = AtomicBool::new(false);
        static FIRST: AtomicBool = AtomicBool::new(false);
        extern "system" fn waits(_: *mut c_void, _: bool) {
            let start = std::time::Instant::now();
            while !SECOND.load(Ordering::SeqCst) && start.elapsed().as_secs() < 5 {
                std::thread::yield_now();
            }
            FIRST.store(SECOND.load(Ordering::SeqCst), Ordering::SeqCst);
        }
        extern "system" fn releases(_: *mut c_void, _: bool) {
            SECOND.store(true, Ordering::SeqCst);
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(1, 1, &mut q), S_OK);
        let none = std::ptr::null_mut();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, none, Some(waits)),
            S_OK
        );
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, none, Some(releases)),
            S_OK
        );
        let start = std::time::Instant::now();
        while !FIRST.load(Ordering::SeqCst) && start.elapsed().as_secs() < 10 {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(FIRST.load(Ordering::SeqCst));
        XTaskQueueCloseHandle(q);
    }

    #[test]
    fn terminate_cancels_what_is_queued() {
        static TERMINATED: AtomicBool = AtomicBool::new(false);
        extern "system" fn terminated(_: *mut c_void) {
            TERMINATED.store(true, Ordering::SeqCst);
        }
        extern "system" fn note(context: *mut c_void, canceled: bool) {
            // SAFETY: the test passes a pointer to its flag.
            unsafe { *context.cast::<bool>() = canceled };
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut canceled = false;
        let flag = (&mut canceled as *mut bool).cast();
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, flag, Some(note)),
            S_OK
        );
        assert_eq!(
            XTaskQueueTerminate(q, true, std::ptr::null_mut(), Some(terminated)),
            S_OK
        );
        assert!(canceled && TERMINATED.load(Ordering::SeqCst));
        assert_eq!(
            XTaskQueueSubmitDelayedCallback(q, WORK, 0, flag, Some(note)),
            E_ABORT
        );
        XTaskQueueCloseHandle(q);
    }

    // The interleavings below are forced with channels: a provider
    // operation parks until the test lets it go, so each test puts the
    // racing call exactly inside the window it targets.

    use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};

    /// Parks a provider operation: it says it entered, then waits for leave.
    struct Gate {
        entered: Mutex<Option<Sender<()>>>,
        release: Mutex<Option<Receiver<()>>>,
        in_work: AtomicBool,
        overlap: AtomicBool,
        get_results: AtomicU32,
        cleanups: AtomicU32,
        do_works: AtomicU32,
    }

    impl Gate {
        fn new() -> (Box<Gate>, Receiver<()>, Sender<()>) {
            let (entered, entered_rx) = channel();
            let (release_tx, release) = channel();
            let gate = Box::new(Gate {
                entered: Mutex::new(Some(entered)),
                release: Mutex::new(Some(release)),
                in_work: AtomicBool::new(false),
                overlap: AtomicBool::new(false),
                get_results: AtomicU32::new(0),
                cleanups: AtomicU32::new(0),
                do_works: AtomicU32::new(0),
            });
            (gate, entered_rx, release_tx)
        }
        /// Parks the first caller only.
        fn park(&self) {
            // Taken out first: no lock is held while parked. No panics
            // either: this runs inside a provider (`extern "system"`).
            let entered = lock(&self.entered).take();
            if let Some(tx) = entered {
                let _ = tx.send(());
                let release = lock(&self.release).take();
                if let Some(rx) = release {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }
        }
        fn context(&self) -> *mut c_void {
            (self as *const Gate).cast_mut().cast()
        }
    }

    fn gate(data: &ProviderData) -> &Gate {
        // SAFETY: the tests pass a `Gate` they keep alive as the context.
        unsafe { &*data.context.cast::<Gate>() }
    }

    fn new_block(queue: *const Queue, callback: Option<CompletionRoutine>) -> Box<AsyncBlock> {
        Box::new(AsyncBlock {
            queue,
            context: std::ptr::null_mut(),
            callback,
            internal: [0; 4],
        })
    }

    /// (a) A wait during the cleanup of a completing call waits for its
    /// result; it never returns `E_PENDING` (which let the title free the
    /// block under the completion).
    #[test]
    fn a_wait_during_cleanup_waits_for_the_result() {
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            if op == OP_CLEANUP {
                gate(data).park();
            }
            S_OK
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        for terminal in [S_OK, E_ABORT] {
            let mut block = new_block(q, None);
            let (gate, entered, release) = Gate::new();
            let none = std::ptr::null();
            assert_eq!(
                XAsyncBegin(
                    &mut *block,
                    gate.context(),
                    none,
                    none.cast(),
                    Some(provider)
                ),
                S_OK
            );
            let at = &raw mut *block as usize;
            let completer =
                std::thread::spawn(move || XAsyncComplete(at as *mut AsyncBlock, terminal, 0));
            entered.recv_timeout(Duration::from_secs(10)).unwrap();
            assert_eq!(
                XAsyncGetStatus(&mut *block, false),
                E_PENDING,
                "not published during cleanup"
            );
            let (tx, rx) = channel();
            let waiter = std::thread::spawn(move || {
                tx.send(XAsyncGetStatus(at as *mut AsyncBlock, true))
                    .unwrap()
            });
            match rx.recv_timeout(Duration::from_millis(300)) {
                Err(RecvTimeoutError::Timeout) => {}
                got => panic!("the wait returned {got:x?} while the completion still ran"),
            }
            release.send(()).unwrap();
            assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap(), terminal);
            waiter.join().unwrap();
            completer.join().unwrap();
        }
        XTaskQueueCloseHandle(q);
    }

    /// (c) A wait returns once the completion routine has returned, as the
    /// contract says: after a wait the title may free what its routine uses.
    #[test]
    fn a_wait_returns_after_the_completion_routine() {
        static ROUTINE_RAN: AtomicBool = AtomicBool::new(false);
        extern "system" fn routine(_: *mut AsyncBlock) {
            ROUTINE_RAN.store(true, Ordering::SeqCst);
        }
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            if op == OP_GET_RESULT {
                // SAFETY: valid provider data; eight bytes checked by the runtime.
                unsafe { (*data).buffer.cast::<u64>().write(7) };
            }
            S_OK
        }
        let mut q = std::ptr::null();
        // Completion dispatched by hand, so the routine runs when the test says.
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = new_block(q, Some(routine));
        let identity = 0xc0 as *const c_void;
        let none = std::ptr::null_mut();
        assert_eq!(
            XAsyncBegin(&mut *block, none, identity, none.cast(), Some(provider)),
            S_OK
        );
        let at = &raw mut *block as usize;
        let (tx, rx) = channel();
        let waiter = std::thread::spawn(move || {
            let hr = XAsyncGetStatus(at as *mut AsyncBlock, true);
            tx.send((hr, ROUTINE_RAN.load(Ordering::SeqCst))).unwrap();
        });
        XAsyncComplete(&mut *block, S_OK, 8);
        assert_eq!(XAsyncGetStatus(&mut *block, false), S_OK);
        match rx.recv_timeout(Duration::from_millis(300)) {
            Err(RecvTimeoutError::Timeout) => {}
            got => panic!("the wait returned {got:x?} before the completion routine ran"),
        }
        assert!(XTaskQueueDispatch(q, COMPLETION, 0));
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            (S_OK, true)
        );
        waiter.join().unwrap();
        let mut value = 0u64;
        let out = (&raw mut value).cast();
        assert_eq!(
            XAsyncGetResult(&mut *block, identity, 8, out, std::ptr::null_mut()),
            S_OK
        );
        assert_eq!(value, 7);
        XTaskQueueCloseHandle(q);
    }

    /// (b) The worker of a canceled `pending_with` call finishes after the
    /// title began a new call on the same block: it neither touches the
    /// freed state nor completes the new call.
    #[test]
    fn a_canceled_pending_call_never_completes_the_next_call_on_its_block() {
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = new_block(q, None);
        let (first, first_rx) = channel::<()>();
        let (first_done, first_done_rx) = channel::<()>();
        let one = 0x11 as *const c_void;
        let hr = pending_with(&mut *block, one, move || {
            first_rx.recv().unwrap();
            first_done.send(()).unwrap();
            Ok(vec![1, 2, 3, 4])
        });
        assert_eq!(hr, S_OK);
        XAsyncCancel(&mut *block);
        assert_eq!(XAsyncGetStatus(&mut *block, true), E_ABORT);

        let (second, second_rx) = channel::<()>();
        let two = 0x22 as *const c_void;
        let hr = pending_with(&mut *block, two, move || {
            second_rx.recv().unwrap();
            Ok(vec![9, 8])
        });
        assert_eq!(hr, S_OK);
        first.send(()).unwrap();
        first_done_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        // The first worker completes right after it signals; give it time.
        let start = std::time::Instant::now();
        while start.elapsed() < Duration::from_millis(500) {
            assert_eq!(
                XAsyncGetStatus(&mut *block, false),
                E_PENDING,
                "the old worker completed the new call"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        second.send(()).unwrap();
        assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);
        let mut out = [0u8; 2];
        let mut used = 0;
        assert_eq!(
            XAsyncGetResult(&mut *block, two, 2, out.as_mut_ptr().cast(), &mut used),
            S_OK
        );
        assert_eq!((out, used), ([9, 8], 2));
        XTaskQueueCloseHandle(q);
    }

    /// (b) Two callers race for one payload: one gets it, the other is told
    /// the result is gone; the provider hands it out and cleans up once.
    #[test]
    fn get_result_hands_the_payload_to_one_caller() {
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            let gate = gate(data);
            match op {
                OP_GET_RESULT => {
                    gate.get_results.fetch_add(1, Ordering::SeqCst);
                    gate.park();
                    // SAFETY: eight bytes checked by the runtime.
                    unsafe { data.buffer.cast::<u64>().write(5) };
                }
                OP_CLEANUP => {
                    gate.cleanups.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
            S_OK
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = new_block(q, None);
        let (gate, entered, release) = Gate::new();
        let identity = 0x33 as *const c_void;
        assert_eq!(
            XAsyncBegin(
                &mut *block,
                gate.context(),
                identity,
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        XAsyncComplete(&mut *block, S_OK, 8);
        let (at, id) = (&raw mut *block as usize, identity as usize);
        let first = std::thread::spawn(move || {
            let mut value = 0u64;
            let hr = XAsyncGetResult(
                at as *mut AsyncBlock,
                id as *const c_void,
                8,
                (&raw mut value).cast(),
                std::ptr::null_mut(),
            );
            (hr, value)
        });
        entered.recv_timeout(Duration::from_secs(10)).unwrap();
        let mut value = 0u64;
        let second = XAsyncGetResult(
            &mut *block,
            identity,
            8,
            (&raw mut value).cast(),
            std::ptr::null_mut(),
        );
        release.send(()).unwrap();
        assert_eq!(first.join().unwrap(), (S_OK, 5));
        assert_eq!(second, E_ILLEGAL_METHOD_CALL);
        assert_eq!(gate.get_results.load(Ordering::SeqCst), 1);
        assert_eq!(gate.cleanups.load(Ordering::SeqCst), 1);
        XTaskQueueCloseHandle(q);
    }

    /// A cancel while the provider's work runs on another thread: the call
    /// is over (and its cleanup runs) only once that work has returned.
    #[test]
    fn a_cancel_never_ends_a_call_under_its_running_work() {
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            let gate = gate(data);
            match op {
                OP_BEGIN => return XAsyncSchedule(data.block, 0),
                OP_DO_WORK => {
                    gate.in_work.store(true, Ordering::SeqCst);
                    gate.park();
                    gate.in_work.store(false, Ordering::SeqCst);
                    return E_PENDING;
                }
                OP_CLEANUP => {
                    if gate.in_work.load(Ordering::SeqCst) {
                        gate.overlap.store(true, Ordering::SeqCst);
                    }
                    gate.cleanups.fetch_add(1, Ordering::SeqCst);
                }
                _ => {}
            }
            S_OK
        }
        let mut q = std::ptr::null();
        // Work on the pool, completion by hand.
        assert_eq!(XTaskQueueCreate(1, 0, &mut q), S_OK);
        let mut block = new_block(q, None);
        let (gate, entered, release) = Gate::new();
        assert_eq!(
            XAsyncBegin(
                &mut *block,
                gate.context(),
                std::ptr::null(),
                std::ptr::null(),
                Some(provider)
            ),
            S_OK
        );
        entered.recv_timeout(Duration::from_secs(10)).unwrap();
        XAsyncCancel(&mut *block);
        assert_eq!(
            XAsyncGetStatus(&mut *block, false),
            E_PENDING,
            "over while its work still runs"
        );
        assert_eq!(gate.cleanups.load(Ordering::SeqCst), 0);
        release.send(()).unwrap();
        assert_eq!(XAsyncGetStatus(&mut *block, true), E_ABORT);
        assert!(
            !gate.overlap.load(Ordering::SeqCst),
            "cleanup ran under the work"
        );
        assert_eq!(gate.cleanups.load(Ordering::SeqCst), 1);
        XTaskQueueCloseHandle(q);
    }

    /// Work scheduled for a call that was canceled never runs for the next
    /// call begun on the same block.
    #[test]
    fn work_of_a_canceled_call_never_runs_for_the_next_call() {
        extern "system" fn schedules(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            if op == OP_BEGIN {
                return XAsyncSchedule(data.block, 0);
            }
            S_OK
        }
        extern "system" fn counts(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: the runtime passes valid provider data.
            let data = unsafe { &*data };
            if op == OP_DO_WORK {
                gate(data).do_works.fetch_add(1, Ordering::SeqCst);
            }
            S_OK
        }
        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = new_block(q, None);
        let none: *const c_void = std::ptr::null();
        assert_eq!(
            XAsyncBegin(
                &mut *block,
                none.cast_mut(),
                none,
                none.cast(),
                Some(schedules)
            ),
            S_OK
        );
        XAsyncCancel(&mut *block);
        assert_eq!(XAsyncGetStatus(&mut *block, true), E_ABORT);
        let (gate, _entered, _release) = Gate::new();
        assert_eq!(
            XAsyncBegin(&mut *block, gate.context(), none, none.cast(), Some(counts)),
            S_OK
        );
        // The first call's work task, still queued.
        assert!(XTaskQueueDispatch(q, WORK, 0));
        assert_eq!(
            gate.do_works.load(Ordering::SeqCst),
            0,
            "the old work ran for the new call"
        );
        assert_eq!(XAsyncGetStatus(&mut *block, false), E_PENDING);
        XAsyncComplete(&mut *block, S_OK, 0);
        assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);
        XTaskQueueCloseHandle(q);
    }

    /// A completion for a block with no call in flight is a rule-32 error;
    /// a provider's late acknowledgment of a cancel is not.
    #[test]
    fn a_completion_without_a_call_is_said_aloud() {
        const KIND: &str = "xasync: a completion for a block with no call in flight";
        extern "system" fn provider(_: u32, _: *const ProviderData) -> HRESULT {
            S_OK
        }
        let mut stray = new_block(std::ptr::null(), None);
        let before = crate::loud::count(KIND);
        XAsyncComplete(&mut *stray, S_OK, 0);
        assert_eq!(crate::loud::count(KIND), before + 1);

        let mut q = std::ptr::null();
        assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
        let mut block = new_block(q, None);
        let none: *const c_void = std::ptr::null();
        assert_eq!(
            XAsyncBegin(
                &mut *block,
                none.cast_mut(),
                none,
                none.cast(),
                Some(provider)
            ),
            S_OK
        );
        XAsyncCancel(&mut *block);
        let before = crate::loud::count(KIND);
        XAsyncComplete(&mut *block, E_ABORT, 0);
        assert_eq!(
            crate::loud::count(KIND),
            before,
            "a late cancel acknowledgment is legitimate"
        );
        XTaskQueueCloseHandle(q);
    }
}
