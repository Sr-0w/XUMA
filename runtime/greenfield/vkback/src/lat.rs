//! The latency trace (xuma-liveproto lat.rs, shared with the render core), with vkback's own
//! line added to the per-thread report: the renderer's reads of title memory (`selfread`).

pub use xuma_liveproto::lat::*;

/// [`xuma_liveproto::lat::thread_lines`] with [`crate::selfread::line`].
pub fn thread_lines() -> Vec<String> {
    xuma_liveproto::lat::thread_lines_with(crate::selfread::line())
}
