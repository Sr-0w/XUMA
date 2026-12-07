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

    /// The device memory behind `[cpu, cpu + len)` for an image bound in place over it, from the
    /// mapping book (the state lock: what is mapped now, not a lookup record that may be stale;
    /// vk229: a lock-free record named a page the ledger no longer knew): (memory, offset, bytes
    /// that follow in the same mapping and chunk, memory type), or None when the range is not
    /// wholly inside one current mapping.
    pub fn memory_in_place(&self, cpu: usize, len: u64) -> Option<(vk::DeviceMemory, u64, u64, u32)> {
        {
            let st = self.lock_state();
            let (&ms, m) = st.maps.range(..=cpu).next_back()?;
            if cpu + len as usize > ms + m.len as usize {
                return None;
            }
        }
        self.memory_of(cpu)
    }
}
