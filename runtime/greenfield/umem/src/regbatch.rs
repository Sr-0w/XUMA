//! Registrations and page guards by the batch (docs/xuma/streaming.md sections 2 and 5): an owner
//! that makes copies of title memory by the thousand (the title's streamed textures) collects
//! them here and settles them once per Execute, ahead of the submission that holds their fills:
//! * **one arm**: every guard request of the batch (and every guard release since the last one)
//!   goes to the guard layer in one call;
//! * **one registry round**: every copy is registered at the owner's position under one round of
//!   the registry's and the ledger's locks ([`crate::derived::register_at`]).
//!
//! Per copy, on the owner's thread, each of the two was a call into another component with its
//! locks: 123 us and 46 us a texture in vk309, twice each; with the render core a scene load
//! held the renderer past the title's frame watchdog.
//!
//! What the batch keeps (the guard invariant, streaming.md section 5): for every fill of a copy,
//! the guards over the copy's memory are armed before the fill's submission is handed to the
//! queue. A store before the arm is in what the fill reads (the fill reads title memory when it
//! is recorded or executed, after the settle); a store after the arm faults and is reported. So
//! the owner settles **before it records or submits the fills of the copies it added**; a copy
//! that ended before the settle ([`Batch::cancel`]) was never registered or guarded, and no fill
//! of it exists.
//!
//! Nothing here calls Vulkan or the OS; the arm is the owner's (the guard layer's entry).

use crate::derived::{DerivedId, Kind, Registry};
use crate::ledger::Ledger;

/// Bit 63 of a guard request's length: the guard over the range stops (the guard layer's
/// convention: it counts the ranges of each block).
pub const UNGUARD: u64 = 1 << 63;

struct Item<T> {
    tag: T,
    kind: Kind,
    range: (u64, u64),
    holes: bool,
    guarded: bool,
}

/// Copies to register and guards to arm or release at the next settle. `T` names a copy for its
/// owner (its image id).
pub struct Batch<T> {
    items: Vec<Item<T>>,
    releases: Vec<(u64, u64)>,
    stats: Stats,
}

/// Counters, since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Settles that had something to do, the copies they registered, the guard requests they
    /// sent (arms and releases) and the arm calls made (one per settle with a request).
    pub settles: u64,
    pub registered: u64,
    pub guard_requests: u64,
    pub arms: u64,
    /// Copies that ended before their settle.
    pub cancelled: u64,
    /// The largest batch.
    pub largest: u64,
}

impl<T> Default for Batch<T> {
    fn default() -> Self {
        Batch { items: Vec::new(), releases: Vec::new(), stats: Stats::default() }
    }
}

impl<T: PartialEq> Batch<T> {
    pub fn new() -> Batch<T> {
        Batch::default()
    }

    /// A copy made from `range` (title address, length), to be registered as `kind` at the next
    /// settle; `holes`: it may cover addresses that show nothing ([`Registry::register_over_holes`]);
    /// `guarded`: its range is guarded (the title's stores there are reported).
    pub fn add(&mut self, tag: T, kind: Kind, range: (u64, u64), holes: bool, guarded: bool) {
        self.items.push(Item { tag, kind, range, holes, guarded });
    }

    /// The copy `tag` ended before its settle: it is not registered and not guarded. False: no
    /// such copy waits (it was settled: its owner unregisters it and releases its guard).
    pub fn cancel(&mut self, tag: &T) -> bool {
        let before = self.items.len();
        self.items.retain(|i| i.tag != *tag);
        self.stats.cancelled += (before - self.items.len()) as u64;
        before != self.items.len()
    }

    /// The guard over `range` stops (a settled copy ended): sent with the next settle's arm. A
    /// guard held a little longer reports a store nobody is registered for: no effect.
    pub fn release_guard(&mut self, range: (u64, u64)) {
        self.releases.push(range);
    }

    /// Whether copy `tag` waits for the next settle.
    pub fn waits(&self, tag: &T) -> bool {
        self.items.iter().any(|i| i.tag == *tag)
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty() && self.releases.is_empty()
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    /// Settles the batch at the owner's `position` on `registry`: the guard requests in one
    /// `arm` call (the releases first, then the new ranges, each `(address, length)`, a release
    /// with [`UNGUARD`] set), then the registrations in the order they were added. Returns each
    /// copy's tag with its range and its registration.
    pub fn settle_on(&mut self, registry: &mut Registry, ledger: &mut Ledger, position: u64, arm: impl FnOnce(&[(u64, u64)])) -> Vec<(T, (u64, u64), DerivedId)> {
        let Some(what) = self.arm(arm) else { return Vec::new() };
        registry.advance(ledger, position);
        let ids: Vec<DerivedId> = what.iter().map(|&(kind, range, holes)| if holes { registry.register_over_holes(ledger, kind, &[range]) } else { registry.register(ledger, kind, &[range]) }).collect();
        self.items.drain(..).zip(ids).map(|(i, id)| (i.tag, i.range, id)).collect()
    }

    /// [`Self::settle_on`] on the process's registry: one round of its lock and the ledger's.
    pub fn settle(&mut self, position: u64, arm: impl FnOnce(&[(u64, u64)])) -> Vec<(T, (u64, u64), DerivedId)> {
        let Some(what) = self.arm(arm) else { return Vec::new() };
        let ids = if what.is_empty() { Vec::new() } else { crate::derived::register_at(position, &what) };
        self.items.drain(..).zip(ids).map(|(i, id)| (i.tag, i.range, id)).collect()
    }

    /// The batch's one arm call; what is to register. `None`: nothing to do.
    fn arm(&mut self, arm: impl FnOnce(&[(u64, u64)])) -> Option<Vec<(Kind, (u64, u64), bool)>> {
        if self.is_empty() {
            return None;
        }
        let mut requests: Vec<(u64, u64)> = self.releases.drain(..).map(|(a, n)| (a, n | UNGUARD)).collect();
        requests.extend(self.items.iter().filter(|i| i.guarded).map(|i| i.range));
        self.stats.settles += 1;
        self.stats.registered += self.items.len() as u64;
        self.stats.largest = self.stats.largest.max(self.items.len() as u64);
        if !requests.is_empty() {
            self.stats.guard_requests += requests.len() as u64;
            self.stats.arms += 1;
            arm(&requests);
        }
        Some(self.items.iter().map(|i| (i.kind, i.range, i.holes)).collect())
    }
}
