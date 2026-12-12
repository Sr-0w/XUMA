//! GPU breadcrumbs (`VKB_BREADCRUMB=1`, diagnostics; umem enables VK_AMD_buffer_marker with it):
//! around each list and each phase of an RT record, the step's id is written at the top of the
//! pipe when it starts and at the bottom when it finishes. After a device loss the two words say
//! which step the GPU had started and not finished.
//!
//! Inside a list every draw, dispatch, copy and generated execution is a [`Step`] of its own, with
//! its pipeline, in a second pair of words: the report names the commands between the last one
//! finished and the last one started.
//!
//! Id: the submission's value (low 16 bits) << 16 | the list's position (8 bits, 0xFF the setup)
//! << 8 | the phase ([`phase`]).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, Mutex};

use ash::vk;

pub mod phase {
    pub const LIST: u8 = 1;
    pub const RT_INPUTS: u8 = 0x10;
    pub const RT_BOTTOM: u8 = 0x11;
    pub const RT_TOP: u8 = 0x12;
    pub const RT_COMPACT: u8 = 0x13;
    pub const RT_TABLE: u8 = 0x14;
    pub const SETUP: u8 = 0x20;
}

/// One command that does work on the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    /// Its place in the list's tape.
    pub op: u32,
    pub what: &'static str,
    /// The pipeline bound for it (0: none).
    pub pipeline: u64,
    pub args: [u64; 3],
}

/// The steps of one list: ids `first..first + steps.len()`.
struct ListSteps {
    value: u64,
    pos: u32,
    first: u32,
    steps: Vec<Step>,
}

/// The steps of the lists recorded last, for the report.
#[derive(Default)]
pub struct Steps {
    next: AtomicU32,
    lists: Mutex<VecDeque<ListSteps>>,
}

/// Lists kept: more than the submissions in flight hold.
const LISTS: usize = 4096;
/// Steps named in a report at most.
const REPORTED: usize = 80;

impl Steps {
    /// Keeps the steps of list `pos` of submission `value`; the id of the first one.
    pub fn keep(&self, value: u64, pos: u32, steps: Vec<Step>) -> u32 {
        let first = self.next.fetch_add(steps.len() as u32, Relaxed) + 1;
        let mut lists = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        if lists.len() == LISTS {
            lists.pop_front();
        }
        lists.push_back(ListSteps { value, pos, first, steps });
        first
    }

    /// The commands the GPU had begun and not finished, from the ids it wrote last, in the order
    /// the GPU runs them (by submission, then list). `name` says a pipeline in words.
    pub fn report(&self, started: u32, finished: u32, name: impl Fn(u64) -> String) -> Vec<String> {
        let lists = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        // The setup (position 0xFF) runs before the lists of its submission.
        let mut order: Vec<&ListSteps> = lists.iter().collect();
        order.sort_by_key(|l| (l.value, if l.pos == 0xFF { 0 } else { l.pos + 1 }));
        let all: Vec<(&ListSteps, usize)> = order.iter().flat_map(|l| (0..l.steps.len()).map(move |k| (*l, k))).collect();
        let at = |id: u32| all.iter().position(|(l, k)| l.first.wrapping_add(*k as u32) == id);
        let (Some(b), a) = (at(started), at(finished)) else {
            return vec![format!("command ids started {started}, finished {finished}: not among the {} lists kept", order.len())];
        };
        let from = a.map_or(b.saturating_sub(REPORTED - 1), |a| a + 1);
        let mut out = vec![format!("{} commands started and not finished (ids {finished}..{started})", (b + 1).saturating_sub(from))];
        for (l, k) in all.iter().take(b + 1).skip(from).take(REPORTED) {
            let s = l.steps[*k];
            out.push(format!("value {} list {} op {} {} {:?} {}", l.value, l.pos, s.op, s.what, s.args, if s.pipeline == 0 { String::new() } else { name(s.pipeline) }));
        }
        out
    }
}

/// What a recording thread needs to write breadcrumbs.
#[derive(Clone)]
pub struct Crumbs {
    f: ash::amd::buffer_marker::Device,
    buffer: vk::Buffer,
    pub steps: Arc<Steps>,
}

impl Crumbs {
    pub fn new(instance: &ash::Instance, dev: &ash::Device, buffer: vk::Buffer) -> Option<Crumbs> {
        umem::buffer_marker_enabled().then(|| Crumbs { f: ash::amd::buffer_marker::Device::new(instance, dev), buffer, steps: Arc::default() })
    }

    /// The step `base | phase` starts (`end` false) or has finished (`end` true).
    ///
    /// # Safety
    /// `cb` is recording.
    pub unsafe fn mark(&self, cb: vk::CommandBuffer, base: u32, phase: u8, end: bool) {
        let (stage, offset) = if end { (vk::PipelineStageFlags::BOTTOM_OF_PIPE, 4) } else { (vk::PipelineStageFlags::TOP_OF_PIPE, 0) };
        // SAFETY: the caller's contract; the buffer lives as long as the renderer.
        unsafe { self.f.cmd_write_buffer_marker(cb, stage, self.buffer, offset, base | u32::from(phase)) };
    }

    /// The step of id `id` starts (`end` false) or has finished (`end` true).
    ///
    /// # Safety
    /// `cb` is recording.
    pub unsafe fn step(&self, cb: vk::CommandBuffer, id: u32, end: bool) {
        let (stage, offset) = if end { (vk::PipelineStageFlags::BOTTOM_OF_PIPE, 12) } else { (vk::PipelineStageFlags::TOP_OF_PIPE, 8) };
        // SAFETY: the caller's contract; the buffer lives as long as the renderer.
        unsafe { self.f.cmd_write_buffer_marker(cb, stage, self.buffer, offset, id) };
    }
}

/// The id base of list `pos` of the submission of value `value`.
pub fn base(value: u64, pos: u32) -> u32 {
    ((value as u32 & 0xFFFF) << 16) | ((pos & 0xFF) << 8)
}

/// A breadcrumb id said in words.
pub fn describe(id: u32) -> String {
    let what = match id as u8 {
        phase::LIST => "list",
        phase::RT_INPUTS => "rt inputs",
        phase::RT_BOTTOM => "rt bottom-level builds",
        phase::RT_TOP => "rt top-level builds",
        phase::RT_COMPACT => "rt compacting copies",
        phase::RT_TABLE => "rt table",
        phase::SETUP => "setup",
        _ => "?",
    };
    format!("value ..{:04x} list {} {what}", id >> 16, (id >> 8) & 0xFF)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(op: u32) -> Step {
        Step { op, what: "dispatch", pipeline: 7, args: [1, 1, 1] }
    }

    #[test]
    fn the_report_names_what_started_and_did_not_finish() {
        let s = Steps::default();
        // Recorded out of the GPU's order, as the workers do.
        let late = s.keep(5, 1, vec![step(0), step(1)]);
        let early = s.keep(5, 0, vec![step(10), step(11)]);
        let setup = s.keep(5, 0xFF, vec![step(20)]);
        let r = s.report(late, setup, |p| format!("pipe {p}"));
        assert_eq!(r.len(), 4, "{r:?}");
        assert!(r[1].contains("list 0 op 10") && r[2].contains("list 0 op 11") && r[3].contains("list 1 op 0 dispatch [1, 1, 1] pipe 7"), "{r:?}");
        assert!(s.report(early + 1, early + 1, |_| String::new())[0].starts_with("0 commands"));
        assert!(s.report(999, 0, |_| String::new())[0].contains("not among"));
    }
}
