//! Identity of the hardware-RT structures: the bytes a console structure covers and its registration
//! (rt-architecture-audit.md 4.2), and what follows the title's pages (moved out of hwrt.rs, AGENTS.md
//! rule 4).

use super::*;

/// What the game-independent tests read of the manager (rt-architecture-audit.md section 6).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwRtCounts {
    /// Host structures named by a console address now (the empty top level is not one).
    pub structures: usize,
    pub blas: u64,
    pub tlas: u64,
    pub forgotten: u64,
    pub ended_by_write: u64,
    pub respanned: u64,
    pub unresolved_instances: u64,
    pub altered: [u64; 4],
    pub refits: u64,
}

impl VulkanBackend {
    /// The manager's counters (`None`: no hardware RT on this device).
    pub fn hwrt_counts(&self) -> Option<HwRtCounts> {
        self.hwrt.as_ref().map(|h| {
            let s = &h.stats;
            HwRtCounts { structures: h.map.len(), blas: s.blas, tlas: s.tlas, forgotten: s.forgotten, ended_by_write: s.ended_by_write, respanned: s.respanned, unresolved_instances: s.unresolved_instances, altered: s.altered, refits: s.refits }
        })
    }

    /// The host structure's device address the console address `dest` names (`None`: none):
    /// which structure an address shows, for the tests of copies and refits.
    pub fn hwrt_host_address(&self, dest: u64) -> Option<u64> {
        self.hwrt.as_ref().and_then(|h| h.map.get(&dest)).map(|a| a.addr)
    }

    /// The bytes the console structure at `dest` is registered over (`None`: no host structure
    /// there).
    pub fn hwrt_registered_span(&self, dest: u64) -> Option<u64> {
        self.hwrt.as_ref().filter(|h| h.map.contains_key(&dest)).and_then(|h| h.dest_registration(dest)).map(|r| r.1)
    }

    /// (RT audit F1, rt-architecture-audit.md 4.2) The bytes of the console structure at
    /// `b.dest`: what its registration covers. `told` is the size estimate the title was answered
    /// for its own builds (exact for those: the title sized them from it). A streamed structure
    /// (rehydrated) was sized by the title without our answer: its console size is in its header
    /// once unpacked (`0x80020006` at +0, node count `n` at +4, `(n + 1) * 64` bytes: rtcheck.rs
    /// `classify`, struct-writer.md); `told` reaches past it into the next allocation, whose
    /// change ended the structure (vk228: every unresolved instance a rehydrated structure whose
    /// differing pages lie past its header size). Never above `told`.
    pub(crate) fn hwrt_footprint(&mut self, b: &Build) -> u64 {
        if !b.rehydrate {
            return b.told;
        }
        let mut hdr = [0u8; 8];
        let read = crate::selfread::read_self(b.dest, &mut hdr);
        {
            // (Diagnostic, RT audit step 1: what the destination and the packed source hold at the
            // call; the first 24 calls.)
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 24 {
                let mut src = [0u8; 16];
                let sread = b.source != 0 && crate::selfread::read_self(b.source, &mut src);
                let w = |x: &[u8], i: usize| u32::from_le_bytes(x[i * 4..i * 4 + 4].try_into().unwrap());
                eprintln!("RT footprint: rehydrate dest {:#x} told {:#x}: dest {} {:#010x} {:#010x}; source {:#x} {} {:#010x} {:#010x} {:#010x} {:#010x}", b.dest, b.told, if read { "read" } else { "unreadable" }, w(&hdr, 0), w(&hdr, 1), b.source, if sread { "read" } else { "unreadable" }, w(&src, 0), w(&src, 1), w(&src, 2), w(&src, 3));
            }
        }
        if !read {
            return b.told;
        }
        let (w0, n) = (u32::from_le_bytes(hdr[..4].try_into().unwrap()), u32::from_le_bytes(hdr[4..].try_into().unwrap()));
        // The streamed structure is rehydrated in place (no source: vk230): at the call its bytes are
        // the packed form (`0x81020006`), whose node count at +4 is the unpacked structure's (the
        // unpacked form, `0x80020006`, keeps it: vk228); the title made room for the unpacked
        // `(n + 1) * 64` bytes there.
        const UNPACKED: u32 = 0x8002_0006;
        const PACKED: u32 = 0x8102_0006;
        if !(w0 == UNPACKED || w0 == PACKED) || n == 0 {
            return b.told;
        }
        let size = (u64::from(n) + 1) * 64;
        if size < b.told {
            if let Some(h) = self.hwrt.as_mut() {
                h.stats.footprint_exact += 1;
            }
        }
        size.min(b.told)
    }

    /// The console structure at `dest` (`span` bytes of title memory) has a host structure: its
    /// registration over those pages, made if there is none (one invalidated left with `forget`).
    /// (RT audit F11) A rebuild at a registered destination whose footprint is another (a larger
    /// structure built where a smaller one was, or a smaller one) is registered again over the
    /// new one: the old registration covered the first build's bytes only, so a change of the
    /// pages past them was missed, or one of pages no longer the structure's ended it.
    pub(crate) fn hwrt_dest(&mut self, dest: u64, span: u64) {
        match self.hwrt.as_ref().map(|h| h.dest_registration(dest)) {
            None => return,
            Some(Some((_, registered))) if registered == span => return,
            Some(Some((id, _))) => {
                self.derived_drop(id);
                if let Some(h) = self.hwrt.as_mut() {
                    h.stats.respanned += 1;
                }
            }
            Some(None) => {}
        }
        // `span` is the build's size bound, above what the title maps for the structure (vk149: 16 builds
        // over partly unmapped destinations): pages showing nothing are holes, and a page appearing there
        // later invalidates the structure like any other change.
        let id = self.derived_register(umem::derived::Kind::RtStructure, &[(dest, span)], crate::derived::Owner::RtStructure(dest), true);
        if let Some(h) = self.hwrt.as_mut() {
            h.set_dest_registration(dest, id, span);
        }
    }
}
