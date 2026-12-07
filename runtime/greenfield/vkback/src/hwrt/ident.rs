//! Identity of the hardware-RT structures: the bytes a console structure covers and its registration
//! (rt-architecture-audit.md 4.2), and what follows the title's pages (moved out of hwrt.rs, AGENTS.md
//! rule 4).

use super::*;

impl VulkanBackend {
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

    /// (P2-H, gpu-coherence-audit.md) A raw copy of title memory `[src, src + len)` to `dst`: the
    /// console bytes of each bottom level that starts in the source now also lie at the same offset
    /// from `dst`; the structure exists there (the title relocates structures by copying their bytes
    /// and then showing the new pages at the old address: vk204-vk211 "now: other pages"). The host
    /// structure follows, as a clone copy (mode 0) would make it.
    pub(crate) fn hwrt_relocate(&mut self, dst: u64, src: u64, len: u64) {
        let Some(h) = self.hwrt.as_ref() else { return };
        if dst == src || len == 0 {
            return;
        }
        let moved: Vec<u64> = h.map.iter().filter(|&(&d, a)| !a.top && d >= src && d < src + len).map(|(&d, _)| d).collect();
        for d in moved {
            let to = dst + (d - src);
            if let Some(h) = self.hwrt.as_mut() {
                h.stats.relocated += 1;
                // (Counted as a relocation, not as a title copy call.)
                h.stats.copies = h.stats.copies.saturating_sub(1);
            }
            self.hwrt_copy(to, d, 0);
        }
    }

    /// (A2) Suspended bottom levels whose pages are back are restored (and registered again) before
    /// the instance table is made.
    pub(crate) fn hwrt_revalidate(&mut self) {
        let serial = self.serial + 1;
        let back = match self.hwrt.as_mut() {
            Some(h) if !h.suspended.is_empty() => h.revalidate(shown_pages, serial),
            _ => return,
        };
        for dest in back {
            let span = self.hwrt.as_ref().and_then(|h| h.built_pages.get(&dest)).map_or(0, |p| p.0);
            if let Some(h) = self.hwrt.as_mut() {
                h.dests.remove(&dest);
            }
            self.hwrt_dest(dest, span.max(1));
        }
    }

    /// The console structure at `dest` (`span` bytes of title memory) has a host structure: its
    /// registration over those pages, made if there is none (one invalidated left with `forget`).
    pub(crate) fn hwrt_dest(&mut self, dest: u64, span: u64) {
        if self.hwrt.as_ref().is_none_or(|h| h.dest_registration(dest).is_some()) {
            return;
        }
        // `span` is the build's size bound, above what the title maps for the structure (vk149: 16 builds
        // over partly unmapped destinations): pages showing nothing are holes, and a page appearing there
        // later invalidates the structure like any other change.
        let id = self.derived_register(umem::derived::Kind::RtStructure, &[(dest, span)], crate::derived::Owner::RtStructure(dest), true);
        let pages = shown_pages(dest, ((dest & (umem::ledger::PAGE - 1)) + span).div_ceil(umem::ledger::PAGE) as usize);
        if let Some(h) = self.hwrt.as_mut() {
            h.set_dest_registration(dest, id, span);
            h.built_pages.insert(dest, (span, pages));
            // A structure built there again replaces a suspended one.
            if let Some((old, s)) = h.suspended.remove(&dest) {
                h.bury(s, old);
            }
        }
    }
}
