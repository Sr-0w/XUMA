//! Evidence for contract C9 (GPU -> GPU order and visibility; docs/xuma/gpu-coherence-audit.md,
//! remediation item C9-0): how often the renderer meets the situations the audit found unguarded.
//! Counters only, per run; no per-access trace. The slot-rewrite count needs a per-submission map
//! of the bytes written (`XUMA_C9_EVIDENCE=1`); the others are a test at a point that runs anyway.

/// Counts since the start of the run.
#[derive(Default, Debug, Clone, Copy)]
pub struct C9Evidence {
    /// P1-A: a copy registered while a GPU write of its source bytes is recorded in the open batch
    /// (the fill runs ahead of that write: the copy holds the bytes from before it).
    pub registered_after_batch_write: u64,
    /// A1/P1-K: a copy ahead of its title memory (the GPU wrote it) dropped and made again from title
    /// memory with other levels or another description (`hold_lower`, `supersede_placed`).
    pub ahead_replaced: u64,
    /// A1/P1-K: a copy ahead of its title memory filled again from title memory (`upload`).
    pub ahead_refilled: u64,
    /// P2-F: a queue's fence wait given up at a present (its value not reached).
    pub fence_waits_given_up: u64,
}

impl C9Evidence {
    pub fn report(&self, slots_rewritten: Option<(u64, u64)>, value_waits_given_up: u64) -> String {
        let slots = slots_rewritten.map_or("not counted (XUMA_C9_EVIDENCE=1)".to_string(), |(n, same)| format!("{n} (both for the same Execute {same})"));
        format!(
            "C9 evidence: copies registered after a GPU write of their source in the open batch {}; copies ahead of title memory replaced {}, refilled {}; slot bytes rewritten with other bytes within one submission {slots}; waits given up at a present: fence {}, value {value_waits_given_up}",
            self.registered_after_batch_write, self.ahead_replaced, self.ahead_refilled, self.fence_waits_given_up
        )
    }
}

/// Whether the costlier counters run (`XUMA_C9_EVIDENCE=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XUMA_C9_EVIDENCE").is_ok_and(|v| v == "1"))
}
