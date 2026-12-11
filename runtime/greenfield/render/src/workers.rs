//! Lists recorded in parallel on persistent workers.
//!
//! A round is "run job `i` for every `i < n`": the workers and the calling thread take indices
//! from one atomic counter (the cheapest balancing: a long list does not hold up the others), each
//! with a context of its own (its command pool: a Vulkan pool is used by one thread at a time).
//! The outputs come back indexed by `i`, so the caller hands them on in the title's order
//! whatever the order they finished in.
//!
//! The threads live as long as the pool: a round costs one wake-up, not a thread start. A job that
//! panics does not hang the round: its index is reported and the others complete.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// The work of a round.
pub trait Job: Send + Sync + 'static {
    /// What a thread works with (its command pool), kept across rounds.
    type Ctx: Send + 'static;
    type Out: Send + 'static;
    fn run(&self, ctx: &mut Self::Ctx, index: usize) -> Self::Out;
}

struct Round<J: Job> {
    job: Arc<J>,
    n: usize,
    next: AtomicUsize,
    out: Vec<Mutex<Option<J::Out>>>,
    left: AtomicUsize,
    finished: (Mutex<bool>, Condvar),
}

impl<J: Job> Round<J> {
    /// Takes indices until none is left.
    fn work(&self, ctx: &mut J::Ctx) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.n {
                return;
            }
            // A panic leaves the index without an output; the round still completes.
            if let Ok(o) = catch_unwind(AssertUnwindSafe(|| self.job.run(ctx, i))) {
                *self.out[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(o);
            }
            if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
                let (m, cv) = &self.finished;
                *m.lock().unwrap_or_else(|e| e.into_inner()) = true;
                cv.notify_all();
            }
        }
    }
}

struct Shared<J: Job> {
    round: Option<Arc<Round<J>>>,
    epoch: u64,
    stop: bool,
}

pub struct Pool<J: Job> {
    shared: Arc<(Mutex<Shared<J>>, Condvar)>,
    threads: Vec<JoinHandle<()>>,
}

/// The indices whose job panicked.
#[derive(Debug, PartialEq, Eq)]
pub struct Panicked(pub Vec<usize>);

impl<J: Job> Pool<J> {
    /// One worker per context (the calling thread brings its own to [`Pool::run`]).
    pub fn new(contexts: Vec<J::Ctx>, name: &str) -> std::io::Result<Self> {
        let shared: Arc<(Mutex<Shared<J>>, Condvar)> = Arc::new((Mutex::new(Shared { round: None, epoch: 0, stop: false }), Condvar::new()));
        let mut threads = Vec::with_capacity(contexts.len());
        for (k, mut ctx) in contexts.into_iter().enumerate() {
            let s = shared.clone();
            threads.push(std::thread::Builder::new().name(format!("{name}-{k}")).spawn(move || {
                let mut seen = 0;
                loop {
                    let round = {
                        let (m, cv) = &*s;
                        let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
                        while g.epoch == seen && !g.stop {
                            g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                        }
                        if g.stop {
                            return;
                        }
                        seen = g.epoch;
                        g.round.clone()
                    };
                    if let Some(r) = round {
                        r.work(&mut ctx);
                    }
                }
            })?);
        }
        Ok(Self { shared, threads })
    }

    /// Runs `job` for `0..n` on the workers and the calling thread (with `ctx`); the outputs by
    /// index, or the indices that panicked.
    pub fn run(&self, job: Arc<J>, n: usize, ctx: &mut J::Ctx) -> Result<Vec<J::Out>, Panicked> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let round = Arc::new(Round {
            job,
            n,
            next: AtomicUsize::new(0),
            out: (0..n).map(|_| Mutex::new(None)).collect(),
            left: AtomicUsize::new(n),
            finished: (Mutex::new(false), Condvar::new()),
        });
        // Only wake the workers when there is more than the caller's share.
        if n > 1 && !self.threads.is_empty() {
            let (m, cv) = &*self.shared;
            let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
            g.round = Some(round.clone());
            g.epoch += 1;
            cv.notify_all();
        }
        round.work(ctx);
        {
            let (m, cv) = &round.finished;
            let mut done = m.lock().unwrap_or_else(|e| e.into_inner());
            while !*done {
                done = cv.wait(done).unwrap_or_else(|e| e.into_inner());
            }
        }
        // The round no longer needs the workers.
        self.shared.0.lock().unwrap_or_else(|e| e.into_inner()).round = None;
        let mut out = Vec::with_capacity(n);
        let mut panicked = Vec::new();
        for (i, o) in round.out.iter().enumerate() {
            match o.lock().unwrap_or_else(|e| e.into_inner()).take() {
                Some(v) => out.push(v),
                None => panicked.push(i),
            }
        }
        if panicked.is_empty() { Ok(out) } else { Err(Panicked(panicked)) }
    }

    pub fn workers(&self) -> usize {
        self.threads.len()
    }
}

impl<J: Job> Drop for Pool<J> {
    fn drop(&mut self) {
        {
            let (m, cv) = &*self.shared;
            m.lock().unwrap_or_else(|e| e.into_inner()).stop = true;
            cv.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Square;
    impl Job for Square {
        type Ctx = u32;
        type Out = (usize, u32);
        fn run(&self, ctx: &mut u32, i: usize) -> (usize, u32) {
            *ctx += 1;
            (i * i, *ctx)
        }
    }

    #[test]
    fn outputs_come_back_by_index() {
        let pool = Pool::new(vec![0; 3], "test").unwrap();
        let mut mine = 0;
        for round in 0..50 {
            let n = round * 7 % 40;
            let out = pool.run(Arc::new(Square), n, &mut mine).unwrap();
            assert_eq!(out.len(), n);
            for (i, (sq, _)) in out.iter().enumerate() {
                assert_eq!(*sq, i * i);
            }
        }
    }

    struct Boom;
    impl Job for Boom {
        type Ctx = ();
        type Out = usize;
        fn run(&self, _: &mut (), i: usize) -> usize {
            assert!(i != 3, "job 3 fails");
            i
        }
    }

    #[test]
    fn a_panicking_job_is_reported_and_the_round_completes() {
        let pool = Pool::new(vec![(); 2], "boom").unwrap();
        assert_eq!(pool.run(Arc::new(Boom), 8, &mut ()), Err(Panicked(vec![3])));
        assert_eq!(pool.run(Arc::new(Boom), 3, &mut ()).unwrap(), [0, 1, 2]);
    }
}
