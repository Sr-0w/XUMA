//! XUMA's memory and synchronisation conformance suite (docs/xuma/memory-conformance.md).
//!
//! CPU only, independent of any title, reproducible: every generative test runs a fixed list of
//! seeds and prints the seed and step of a failure. Each part checks umem's real code (the page
//! ledger, the derived-object registry, the in-flight book, the budget, the batch front) against
//! a small executable model of the contract it implements (docs/xuma/CONTRACTS.md C0-C9), written
//! from the contract and not from the code.
//!
//! Run: `cargo test --release -p umem --test conformance`.
//! * `XUMA_CONFORMANCE_SEED=0x1234[,0x5678...]`: these seeds instead of the fixed ones;
//! * `XUMA_CONFORMANCE_RUNS=n`: `n` more seeds drawn from the clock (each printed);
//! * `XUMA_CONFORMANCE_STEPS=n`: steps per seed (default per test).

mod concurrent_tests;
mod derived_tests;
mod ledger_model;
mod ledger_tests;
mod rng;
mod sync_tests;

pub use rng::{seeds, steps, Rng};
