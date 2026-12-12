//! The render core's frame record, in the latency trace (`VKB_LAT=<file>`, xuma-liveproto lat.rs):
//! what `fpsstats.py` and `frames.py` read to measure frame times in render mode, where vkback's
//! renderer, which wrote them before, does not run.
//!
//! - At each Present, one `frec` line (xuma-liveproto frec.rs `Rec`): the title's frame time and
//!   its other words from the PE side's note (`tframeus`, `hsyncus`, ...), then the render core's
//!   own: its present-to-present time (`rframeus`) and the counts behind its profile line since the
//!   last Present (Executes, lists, submissions, pipelines made, the front's microseconds).
//! - The GPU time of each frame, from two timestamps per submission (the first command and the last
//!   of the submission): once its submissions completed, one `frgpu <present> busyus=.. spanus=..
//!   subs=..` line (`busy`: the sum of the submissions' times; `span`: from the first start to the
//!   last end).
//!
//! The trace is flushed at each Present (its own writer thread writes the file). Off (no `VKB_LAT`):
//! one relaxed load per submission and per Present, nothing per draw.

use std::collections::{BTreeMap, VecDeque};

use ash::vk;

use super::{Counts, Renderer};

/// Submissions whose timestamps are kept at once (a ring of query pairs).
const SLOTS: u32 = 512;

/// A frame's GPU time, accumulated from its submissions' timestamps (ticks).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FrameGpu {
    pub busy: u64,
    pub first: u64,
    pub last: u64,
    pub subs: u32,
}

impl FrameGpu {
    /// A submission that ran from tick `start` to tick `end`.
    pub(crate) fn add(&mut self, start: u64, end: u64) {
        let end = end.max(start);
        self.busy += end - start;
        self.first = if self.subs == 0 { start } else { self.first.min(start) };
        self.last = self.last.max(end);
        self.subs += 1;
    }

    /// From the first start to the last end.
    pub(crate) fn span(&self) -> u64 {
        self.last.saturating_sub(self.first)
    }
}

/// The frame record's state on the renderer.
#[derive(Default)]
pub(super) struct FrameRec {
    rec: Option<xuma_liveproto::frec::Rec>,
    pool: vk::QueryPool,
    next: u32,
    /// Submissions whose timestamps are not read yet: (timeline value, Present they belong to, slot).
    pending: VecDeque<(u64, u64, u32)>,
    /// Frames being accumulated, by Present.
    frames: BTreeMap<u64, FrameGpu>,
    last_present_ns: u64,
    /// The counts at the last Present.
    last: [u64; COUNTS],
}

/// How many counts a frame record carries.
const COUNTS: usize = 20;

/// The counts a frame record carries, with their names: the renderer's, then the frame's draws
/// (direct and indirect) and the title bytes its fills staged (KiB). A loading stretch shows as
/// many fill bytes and few draws, whatever the title.
fn counts(c: &Counts, draws: u64, fill_bytes: u64) -> [(&'static str, u64); COUNTS] {
    [
        ("exec", c.executes),
        ("lists", c.lists),
        ("subs", c.submits),
        ("pipes", c.pipelines_made),
        ("frontus", c.submit_us),
        ("setupus", c.setup_us),
        ("recus", c.record_us),
        ("fillus", c.fill_us),
        ("pipewaitus", c.pipeline_wait_us),
        ("placedus", c.placed_us),
        ("imgus", c.image_make_us),
        ("regus", c.register_us),
        ("copyus", c.setup_copies_us),
        ("rtus", c.setup_rt_us),
        ("prepus", c.setup_prepare_us),
        ("fillsetus", c.setup_fill_us),
        ("queueus", c.queue_us),
        ("backus", c.back_us),
        ("draws", draws),
        ("fillkb", fill_bytes >> 10),
    ]
}

/// The render core's words of a frame record: its present-to-present time and what each count
/// moved since the last record (`last` updated).
pub(crate) fn render_words(rframe_ns: u64, now: [(&'static str, u64); COUNTS], last: &mut [u64; COUNTS]) -> String {
    use std::fmt::Write as _;
    let mut s = format!("rframeus={}", rframe_ns / 1000);
    for (k, (name, v)) in now.iter().enumerate() {
        let _ = write!(s, " {name}={}", v.saturating_sub(last[k]));
        last[k] = *v;
    }
    s
}

impl Renderer {
    /// At the start of a submission's first command buffer (`cb`, recording): its start timestamp.
    pub(super) fn frame_rec_begin(&mut self, cb: vk::CommandBuffer, value: u64) {
        if !xuma_liveproto::lat::on() {
            return;
        }
        let f = &mut self.frame_rec;
        if f.pool == vk::QueryPool::null() {
            // SAFETY: object creation on a live device.
            match unsafe { self.g.dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * SLOTS), None) } {
                Ok(p) => f.pool = p,
                Err(_) => return,
            }
        }
        // A slot still pending (more than SLOTS submissions in flight): its frame goes without it.
        let slot = f.next;
        f.next = (f.next + 1) % SLOTS;
        f.pending.retain(|p| p.2 != slot);
        f.pending.push_back((value, self.presents, slot));
        // SAFETY: a recording command buffer, outside any pass; the queries are this slot's.
        unsafe {
            self.g.dev.cmd_reset_query_pool(cb, f.pool, 2 * slot, 2);
            self.g.dev.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::TOP_OF_PIPE, f.pool, 2 * slot);
        }
    }

    /// After a submission's last command buffer: a command buffer that writes its end timestamp
    /// (submitted last; freed with the submission). None when the record is off.
    pub(super) fn frame_rec_end(&mut self) -> Option<vk::CommandBuffer> {
        if !xuma_liveproto::lat::on() || self.frame_rec.pool == vk::QueryPool::null() {
            return None;
        }
        let slot = self.frame_rec.pending.back()?.2;
        // SAFETY: a command buffer of the renderer's pool, recorded here and submitted by the caller.
        unsafe {
            let d = &self.g.dev;
            let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1)).ok()?[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).ok()?;
            d.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, self.frame_rec.pool, 2 * slot + 1);
            d.end_command_buffer(cb).ok()?;
            Some(cb)
        }
    }

    /// At a Present: the frame record of Present `self.presents`, the GPU time of the frames whose
    /// submissions completed, and the trace flushed.
    pub(super) fn frame_rec_at_present(&mut self) {
        if !xuma_liveproto::lat::on() {
            return;
        }
        // SAFETY: a timeline query on a live semaphore.
        let done = unsafe { self.g.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        let period = f64::from(self.g.limits.timestamp_period);
        let f = &mut self.frame_rec;
        while let Some(&(value, present, slot)) = f.pending.front() {
            if value > done {
                break;
            }
            f.pending.pop_front();
            let mut t = [0u64; 2];
            // SAFETY: the submission completed (the timeline passed its value): both queries were written.
            if unsafe { self.g.dev.get_query_pool_results(f.pool, 2 * slot, &mut t, vk::QueryResultFlags::TYPE_64) }.is_ok() {
                f.frames.entry(present).or_default().add(t[0], t[1]);
            }
        }
        // Frames none of whose submissions is pending any more are whole.
        let oldest_pending = f.pending.front().map_or(u64::MAX, |p| p.1);
        let whole: Vec<u64> = f.frames.keys().copied().filter(|&p| p < oldest_pending && p < self.presents).collect();
        for p in whole {
            if let Some(g) = f.frames.remove(&p) {
                let us = |ticks: u64| (ticks as f64 * period / 1000.0) as u64;
                xuma_liveproto::lat::ev_text("frgpu", &format!("{p} busyus={} spanus={} subs={}", us(g.busy), us(g.span()), g.subs));
            }
        }
        let now = xuma_liveproto::lat::now_ns();
        let rframe = if f.last_present_ns == 0 { 0 } else { now - f.last_present_ns };
        f.last_present_ns = now;
        let draws = self.list_stats.draws + self.list_stats.indirect;
        let words = render_words(rframe, counts(&self.counts, draws, self.fills.stats.bytes), &mut f.last);
        let rec = f.rec.get_or_insert_with(xuma_liveproto::frec::Rec::new);
        rec.at_present_with(self.presents, self.counts.submit_us, Default::default(), &words);
        xuma_liveproto::lat::flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_sums_its_submissions_and_spans_them() {
        let mut g = FrameGpu::default();
        g.add(100, 150);
        g.add(400, 480);
        g.add(90, 95);
        assert_eq!((g.busy, g.first, g.last, g.subs, g.span()), (50 + 80 + 5, 90, 480, 3, 390));
        // An end before its start (a reset raced): nothing negative.
        let mut h = FrameGpu::default();
        h.add(10, 5);
        assert_eq!((h.busy, h.span()), (0, 0));
    }

    #[test]
    fn render_words_say_what_moved_since_the_last_present() {
        let mut last = [0u64; COUNTS];
        let c = Counts { executes: 10, lists: 40, submits: 12, submit_us: 9000, ..Default::default() };
        let w = render_words(33_400_000, counts(&c, 500, 4 << 20), &mut last);
        assert!(w.starts_with("rframeus=33400 exec=10 lists=40 subs=12 pipes=0 frontus=9000"), "{w}");
        assert!(w.ends_with("draws=500 fillkb=4096"), "{w}");
        let c2 = Counts { executes: 13, lists: 52, submits: 15, submit_us: 9800, ..Default::default() };
        let w = render_words(16_700_000, counts(&c2, 520, 4 << 20), &mut last);
        assert!(w.starts_with("rframeus=16700 exec=3 lists=12 subs=3 pipes=0 frontus=800"), "{w}");
        assert!(w.ends_with("draws=20 fillkb=0"), "{w}");
    }
}
