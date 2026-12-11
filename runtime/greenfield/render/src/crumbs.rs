//! GPU breadcrumbs (`VKB_BREADCRUMB=1`, diagnostics; umem enables VK_AMD_buffer_marker with it):
//! around each list and each phase of an RT record, the step's id is written at the top of the
//! pipe when it starts and at the bottom when it finishes. After a device loss the two words say
//! which step the GPU had started and not finished.
//!
//! Id: the submission's value (low 16 bits) << 16 | the list's position (8 bits, 0xFF the setup)
//! << 8 | the phase ([`phase`]).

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

/// What a recording thread needs to write breadcrumbs.
#[derive(Clone)]
pub struct Crumbs {
    f: ash::amd::buffer_marker::Device,
    buffer: vk::Buffer,
}

impl Crumbs {
    pub fn new(instance: &ash::Instance, dev: &ash::Device, buffer: vk::Buffer) -> Option<Crumbs> {
        umem::buffer_marker_enabled().then(|| Crumbs { f: ash::amd::buffer_marker::Device::new(instance, dev), buffer })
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
