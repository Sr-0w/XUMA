//! Title memory read in place by the renderer: the device memory behind a title address (C1: an
//! image bound there is that page). The pages stay where umem placed them; nothing is pinned or
//! moved (the VRAM homes of pass A v1 are gone, E3 S6: placement by use is a pass H capability,
//! through ledger transactions only).
use crate::Memory;
use ash::vk;

impl Memory {
    /// The Vulkan memory and offset that title address `cpu` is backed by now (an image bound in
    /// place checks it still matches its binding).
    pub fn memory_at(&self, cpu: usize) -> Option<(vk::DeviceMemory, u64)> {
        let d = self.lookup.get(cpu as u64)?;
        Some((<vk::DeviceMemory as vk::Handle>::from_raw(d.memory), d.memory_off + (cpu as u64 - d.start)))
    }
}
