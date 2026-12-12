//! Shared in-process protocols between the title side (`vkback-bridge`) and any renderer
//! (`xuma-render` or `vkback`):
//!
//! - [`cpusync`]: CPU-access synchronisation (`SYNC` events and timeline waits).
//! - [`maporder`]: Queue-ordered page mappings (`CopyPageMappingsBatchX` remapper handoff).
//! - [`texwatch`]: Texture page-guard request channel between renderer and title side.
//! - [`queue`]: Serialised submission to the shared Vulkan device queue.
//! - [`prio`]: Renderer thread priority.
//! - [`lat`]: Latency event trace (`VKB_LAT`).
//! - [`frec`]: Frame flight recorder (`OP_LIVE_FRAME` and per-frame counters).
//! - [`threadcpu`]: Every thread's CPU time by group, for the frame record.

pub mod cpusync;
pub mod frec;
pub mod lat;
pub mod maporder;
pub mod prio;
pub mod queue;
pub mod texwatch;
pub mod threadcpu;
