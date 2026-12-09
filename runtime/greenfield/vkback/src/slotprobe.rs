//! A list op that reads one heap slot as the title's shaders do (shaders/slotprobe.comp): the
//! renderer's descriptor buffers bound as for a title dispatch, the slot's sampled image (or buffer
//! view) read at its index, the word stored in title memory. For the memory contract tests
//! (`tests/memory_contracts.rs`, contract C4): what a batch reads at a slot is what the queue held
//! for it there, which no CPU-side state shows.

use crate::VulkanBackend;
use ash::vk;

impl VulkanBackend {
    fn slot_probe_pipeline(&mut self) -> Result<vk::Pipeline, String> {
        if self.slot_probe != vk::Pipeline::null() {
            return Ok(self.slot_probe);
        }
        let code: Vec<u32> = include_bytes!(concat!(env!("OUT_DIR"), "/slotprobe.spv")).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        // SAFETY: plain object creation on the live device; the create infos outlive the calls.
        unsafe {
            let m = self.d.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(|e| e.to_string())?;
            let ci = vk::ComputePipelineCreateInfo::default()
                .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
                .stage(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main"))
                .layout(self.pipe_layout);
            let made = self.d.dev.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None).map_err(|(_, e)| e.to_string());
            self.d.dev.destroy_shader_module(m, None);
            self.slot_probe = made?[0];
        }
        Ok(self.slot_probe)
    }

    /// Records, in the list being recorded, a dispatch that reads texel (0, 0) of the texture slot
    /// `index` shows and stores it (RGBA8, one word) at title address `out`, followed by the word
    /// 0x600d600d. False: not recorded (no list, `out` not in title memory, no pipeline).
    #[doc(hidden)]
    pub fn probe_slot(&mut self, index: u32, out: u64) -> bool {
        self.probe(index, out, 0)
    }

    /// As `probe_slot`, for a buffer view: word 0 of the shader view (`constant` false: binding 4)
    /// or constant view (true: binding 6) slot `index` shows, then the probe's mark.
    #[doc(hidden)]
    pub fn probe_buffer_slot(&mut self, index: u32, out: u64, constant: bool) -> bool {
        self.probe(index, out, if constant { 2 } else { 1 })
    }

    fn probe(&mut self, index: u32, out: u64, mode: u32) -> bool {
        let Some(cb) = self.cb else { return false };
        let Some(loc) = self.span(out, 8, "slot probe output past its buffer object run") else { return false };
        let pipeline = match self.slot_probe_pipeline() {
            Ok(p) => p,
            Err(e) => {
                self.note("slot probe pipeline not made", || e);
                return false;
            }
        };
        let cb = self.pre_op(cb, "op: dispatch");
        self.end_pass(cb);
        let layout = self.pipe_layout;
        let mut pc = [0u8; 16];
        pc[..8].copy_from_slice(&loc.device_address.to_le_bytes());
        pc[8..12].copy_from_slice(&index.to_le_bytes());
        pc[12..].copy_from_slice(&mode.to_le_bytes());
        // SAFETY: `cb` is the list's command buffer, being recorded on this thread.
        unsafe {
            self.vk.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.bind_descriptors(cb, vk::PipelineBindPoint::COMPUTE, layout);
            self.vk.cmd_push_constants(cb, layout, vk::ShaderStageFlags::ALL, 0, &pc);
            self.vk.cmd_dispatch(cb, 1, 1, 1);
        }
        // The bind cache does not know about this pipeline; the store into title memory is a write
        // later ops may read.
        self.bound.0 = vk::CommandBuffer::null();
        self.barrier_all(cb);
        self.need_barrier = true;
        true
    }
}
