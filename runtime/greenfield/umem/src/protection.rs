//! The console's page protection word, decoded bit by bit, and where umem places title memory
//! committed with it (docs/xuma/umem-conformance-study.md, "The console contract").
//!
//! The word is the CPU protection (the low byte, as on any Windows: no access, read-only,
//! read-write, write-copy, and their execute forms; plus no-cache 0x200 and write-combine 0x400)
//! with the GPU protection above it: 0x800 GPU no access, 0x1000 GPU read-only, 0x2000 GPU
//! read-write, 0x4000 / 0x8000 / 0x10000 the GPU execute forms, plus GPU coherent 0x20000 and GPU
//! no-cache 0x40000. 0x800 is "no GPU access"; it never says anything about the CPU.

use crate::Kind;

const CPU_READ: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
const CPU_WRITE: u32 = 0x04 | 0x08 | 0x40 | 0x80;
const CPU_NOCACHE: u32 = 0x200;
const CPU_WRITE_COMBINE: u32 = 0x400;
const GPU_NOACCESS: u32 = 0x800;
const GPU_READ: u32 = 0x1000 | 0x2000 | 0x8000 | 0x10000;
const GPU_WRITE: u32 = 0x2000 | 0x10000;
const GPU_EXECUTE: u32 = 0x4000 | 0x8000 | 0x10000;
const GPU_COHERENT: u32 = 0x20000;
const GPU_NOCACHE: u32 = 0x40000;

/// What a protection word grants each processor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Protection {
    pub cpu_read: bool,
    pub cpu_write: bool,
    pub cpu_write_combine: bool,
    pub cpu_nocache: bool,
    /// The GPU no-access bit (0x800) is set.
    pub gpu_noaccess: bool,
    pub gpu_read: bool,
    pub gpu_write: bool,
    pub gpu_execute: bool,
    pub gpu_coherent: bool,
    pub gpu_nocache: bool,
}

impl Protection {
    pub fn decode(word: u32) -> Protection {
        let cpu = word & 0xff;
        Protection {
            cpu_read: cpu & CPU_READ != 0,
            cpu_write: cpu & CPU_WRITE != 0,
            cpu_write_combine: word & CPU_WRITE_COMBINE != 0,
            cpu_nocache: word & CPU_NOCACHE != 0,
            gpu_noaccess: word & GPU_NOACCESS != 0,
            gpu_read: word & GPU_READ != 0,
            gpu_write: word & GPU_WRITE != 0,
            gpu_execute: word & GPU_EXECUTE != 0,
            gpu_coherent: word & GPU_COHERENT != 0,
            gpu_nocache: word & GPU_NOCACHE != 0,
        }
    }
    /// The CPU may read or write.
    pub fn cpu_access(&self) -> bool {
        self.cpu_read || self.cpu_write
    }
    /// The GPU may read, write or execute.
    pub fn gpu_access(&self) -> bool {
        self.gpu_read || self.gpu_write || self.gpu_execute
    }
}

/// Where title memory committed with a protection word goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// The CPU and the GPU both reach it: a host page (a Windows section imported into Vulkan),
    /// seen by the CPU at the title address; the kind picks the host memory type and the books.
    Host(Kind),
    /// The GPU alone reaches it: memory Vulkan allocates in VRAM, bound at `bias + a`; the CPU range
    /// keeps no page (`Memory::commit_gpu_only`).
    GpuOnly,
}

/// The placement of title memory committed with protection `word`. None: the GPU has no access,
/// so it is not GPU memory (it stays ordinary memory).
pub fn placement(word: u32) -> Option<Placement> {
    let p = Protection::decode(word);
    if !p.gpu_access() {
        return None;
    }
    if !p.cpu_access() {
        return Some(Placement::GpuOnly);
    }
    // Write-combined for the CPU: the CPU writes it and does not read it back (the kind umem has
    // always given it; host memory either way).
    Some(Placement::Host(if p.cpu_write_combine { Kind::Vram } else { Kind::GttCached }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_protection_words_of_the_reference_title_decode_by_their_bits() {
        // Commits (XMemVirtualAlloc): CPU read-write, GPU read-write; cached, coherent, write-combined.
        let p = Protection::decode(0x2004);
        assert!(p.cpu_read && p.cpu_write && p.gpu_read && p.gpu_write && !p.gpu_noaccess && !p.cpu_write_combine);
        let p = Protection::decode(0x22004);
        assert!(p.cpu_access() && p.gpu_write && p.gpu_coherent);
        let p = Protection::decode(0x2404);
        assert!(p.cpu_access() && p.cpu_write_combine && p.gpu_write);
        let p = Protection::decode(0x42404);
        assert!(p.cpu_access() && p.cpu_write_combine && p.gpu_write && p.gpu_nocache);
        // CPU only.
        let p = Protection::decode(0x4);
        assert!(p.cpu_access() && !p.gpu_access());
        // 0x801: CPU no access AND GPU no access (0x800 is GRAPHICS_NOACCESS, not "GPU without CPU").
        let p = Protection::decode(0x801);
        assert!(!p.cpu_access() && !p.gpu_access() && p.gpu_noaccess);
        // A true GPU-only word: CPU no access, GPU read-write.
        let p = Protection::decode(0x2001);
        assert!(!p.cpu_access() && p.gpu_access());
    }

    #[test]
    fn placement_follows_cpu_and_gpu_access() {
        assert_eq!(placement(0x2004), Some(Placement::Host(Kind::GttCached)));
        assert_eq!(placement(0x22004), Some(Placement::Host(Kind::GttCached)));
        assert_eq!(placement(0x2404), Some(Placement::Host(Kind::Vram)));
        assert_eq!(placement(0x42404), Some(Placement::Host(Kind::Vram)));
        assert_eq!(placement(0x4), None, "CPU only: not GPU memory");
        assert_eq!(placement(0x801), None, "no access at all: not GPU memory");
        assert_eq!(placement(0x800), None);
        assert_eq!(placement(0x2001), Some(Placement::GpuOnly));
        assert_eq!(placement(0x1001), Some(Placement::GpuOnly), "GPU read-only, CPU none");
        assert_eq!(placement(0x22001), Some(Placement::GpuOnly));
        assert_eq!(placement(0x2002), Some(Placement::Host(Kind::GttCached)), "CPU read-only is a CPU view");
    }

    #[test]
    fn the_kind_of_an_attribute_follows_the_placement() {
        assert_eq!(Kind::from_xbox_attributes(0x2404), Some(Kind::Vram));
        assert_eq!(Kind::from_xbox_attributes(0x2004), Some(Kind::GttCached));
        assert_eq!(Kind::from_xbox_attributes(0x22004), Some(Kind::GttCached));
        assert_eq!(Kind::from_xbox_attributes(0x4), None);
        assert_eq!(Kind::from_xbox_attributes(0x801), None, "GPU no access: not GPU memory (was read as GPU-only VRAM)");
        assert_eq!(Kind::from_xbox_attributes(0x2001), Some(Kind::Vram), "GPU-only memory is booked in VRAM");
    }
}
