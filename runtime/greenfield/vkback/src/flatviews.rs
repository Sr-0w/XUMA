//! Title memory by address (boxon-vkshader `emit::shader` `TITLE_ADDRESS_BITS`, `TITLE_SPACE`).
//!
//! Since 2026-12-04 (lead: true BDA) shaders reach the window through one root whose base is the
//! window's device address, a constant of each host shader (dxil-spirv's wide root space): no
//! views are written any more. What follows describes the slot layout they had, kept so the
//! past-the-window count stays at `mem_base + FLAT_PAST`.
//!
//! umem binds every title mapping below `1 << umem::TITLE_ADDRESS_BITS` into one sparse buffer,
//! the title window, at byte = title address (device address = bias + title address, as buffer
//! views and root views already were). Shaders that read or write title memory by a 40-bit address
//! (the structure builder through its root views, the `global_*` walkers, the BVH node reads) pick
//! view `address >> FLAT_SLICE_BITS` at heap slot `mem_base + k` and read byte `address & (slice -
//! 1)` in it; slot `mem_base + FLAT_VIEWS` stays the null view (an address past the window), and
//! slot `mem_base + FLAT_PAST` is a small host-visible buffer where shaders count such accesses
//! with a recent address, per shader (`past_report`, every `PAST_EVERY` presents: rule 5/32). The window never moves, so
//! the views are written once, at setup.
//!
//! This replaces the t254 directory (title page -> copy number and offset), the copies' views (one
//! per umem chunk, rewritten as chunks came and went), the u253 missing-page notes and the
//! bounded-stores guard (flatimpl, 2026-11-29; learnings flatva.md and flatimpl.md). Mirror note
//! (rule 9): boxon-gpu-vk's `memory.rs` kept host copies of title memory with a directory because
//! D3D12 had no title-address view of its memory; the console's GPU reads the title's addresses
//! directly, which the window does too. A page nothing is bound to reads zeros and drops writes
//! (residencyNonResidentStrict, measured in flatva).

use crate::VulkanBackend;
use ash::vk;

/// Title bytes per view (2 GiB): a view's byte offset is a 32-bit number and a view is at most
/// 4 GiB long (boxon-vkshader `FLAT_SLICE_BITS`; `tests::flat_views_match_the_translator`).
pub(crate) const FLAT_SLICE_BITS: u32 = 31;
/// Views over the title window.
pub(crate) const FLAT_VIEWS: u32 = 1 << (umem::TITLE_ADDRESS_BITS - FLAT_SLICE_BITS);
/// Slot (after `mem_base`) of the past-the-window count (boxon-vkshader `FLAT_PAST`).
pub(crate) const FLAT_PAST: u32 = FLAT_VIEWS + 1;
/// The count's per-shader table (boxon-vkshader `FLAT_PAST_TABLE`, `FLAT_PAST_ENTRIES`): from this byte,
/// entries of four dwords by container id: count, id, a recent address (low, high).
pub(crate) const FLAT_PAST_TABLE: u32 = 64;
pub(crate) const FLAT_PAST_ENTRIES: u32 = 1024;
/// Presents between two reports of the count (one line each, so the log stays small).
const PAST_EVERY: u64 = 150;
/// With the diagnostic page bitmap after the table (boxon-vkshader `PAGE_USAGE_AT`, `PAGE_USAGE_BYTES`).
/// Two bitmaps: pages read by address, then pages written by address (G investigation).
/// Then the last writer of each page (a shader's container id, one dword per 64 KiB page).
const FLAT_PAST_BYTES: u64 = RT_PARITY_AT + RT_PARITY_BYTES;
const PAGE_WRITER_BYTES: u64 = 4 << (umem::TITLE_ADDRESS_BITS - 16);
pub(crate) const PAGE_USAGE_AT: u64 = FLAT_PAST_TABLE as u64 + FLAT_PAST_ENTRIES as u64 * 16;
pub(crate) const PAGE_USAGE_BYTES: u64 = 1 << (umem::TITLE_ADDRESS_BITS - 16 - 3);
/// The material tracker's level 3 (`XUMA_MATTRACK_SPV=1` translations; boxon-vkshader
/// `MATTRACK_WATCH_AT`, `MATTRACK_SAMPLED_AT`, `MATTRACK_SAMPLED_BYTES`): after the last writers, a
/// watch header of four dwords (the host index watched, u32::MAX for none; its hits; the last
/// sampling shader's container id; unused), then one bit per host heap index below the raw twins
/// (2^21) that an image read used since the host last took the bits (`mattrack.rs`).
pub(crate) const SAMPLED_WATCH_AT: u64 = PAGE_USAGE_AT + 2 * PAGE_USAGE_BYTES + PAGE_WRITER_BYTES;
pub(crate) const SAMPLED_AT: u64 = SAMPLED_WATCH_AT + 16;
pub(crate) const SAMPLED_BYTES: u64 = (crate::RAW_TWIN as u64) / 8;
/// XUMA_RT_PARITY (G2; boxon-vkshader `RT_PARITY_AT`, `rt_parity_word`): after the material
/// tracker's bits, one entry of `RT_PARITY_WORDS` dwords per (program, lifted loop).
pub(crate) const RT_PARITY_AT: u64 = SAMPLED_AT + SAMPLED_BYTES;
const RT_PARITY_ENTRIES: usize = 4096;
const RT_PARITY_WORDS: usize = 23;
const RT_PARITY_BYTES: u64 = (RT_PARITY_ENTRIES * RT_PARITY_WORDS * 4) as u64;
/// Heap slots from `mem_base` on: the views, the null view and the count.
pub(crate) const SLOTS: u32 = FLAT_PAST + 1;

impl VulkanBackend {
    /// Writes the views over the title window into both raw-buffer bindings (4 read-only, 5
    /// writable: a program that never stores by address loads through binding 4, a load the host
    /// compiler may reorder). Without umem's title window (no title memory, or umem not in sparse
    /// mode) nothing is written: every access by address then reads the null descriptors the heap
    /// was filled with, which is a rule-32 error, logged.
    pub(crate) fn write_flat_views(&mut self) {
        let Some((_, da)) = self.tm.as_ref().and_then(|t| t.m.title_window()) else {
            if self.tm.is_some() {
                self.fail("no title window: title memory by address reads zeros", || "umem has no sparse title window".into());
            }
            return;
        };
        // The shaders' title root is the window's device address as a constant: it must be the
        // one they were translated for.
        if da != umem::BIAS_REQUEST {
            self.fail("the title window is not at the shaders' title base", || format!("window at {da:#x}, shaders built for {:#x}", umem::BIAS_REQUEST));
        }
        let base = self.mem_base;
        match self.d.buffer_readback(umem::budget::Account::Other("flat view report"), FLAT_PAST_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER) {
            Ok(b) => {
                // SAFETY: host-visible and FLAT_PAST_BYTES long; no GPU work names it yet.
                unsafe { std::ptr::write_bytes(b.ptr, 0, FLAT_PAST_BYTES as usize) };
                // No slot watched (mattrack level 3): index 0 is a slot like any other.
                // SAFETY: inside the buffer, as above.
                unsafe { std::ptr::write_volatile(b.ptr.add(SAMPLED_WATCH_AT as usize) as *mut u32, u32::MAX) };
                let blob = self.buf_blob(5, b.addr, FLAT_PAST_BYTES, vk::Format::UNDEFINED);
                self.queue_desc(5, base + FLAT_PAST, &blob);
                // SAFETY: inside the buffer, which lives as long as the renderer.
                umem::set_gpu_writer_table(unsafe { b.ptr.add((PAGE_USAGE_AT + 2 * PAGE_USAGE_BYTES) as usize) } as *mut u32, PAGE_WRITER_BYTES / 4);
                self.flat_past = Some(b);
            }
            Err(e) => self.fail("no past-the-window count buffer: such accesses go uncounted", || e),
        }
    }

    /// Every `PAST_EVERY` presents (live.rs): accesses by address at or past the title window's end since
    /// the last report (a 40-bit pointer past 2^37: stale or corrupt title data, title-crash.md), with a recent
    /// address, and per shader (the first 8 hex digits of its shader-store key) since the last report,
    /// the eight with the most. A rule-32 error (`umem::loud`: logged, counted, an abort under
    /// VKB_STRICT=1).
    /// Diagnostic `BOXON_PAGE_USAGE=1`: the pages the shaders marked since the last present, taken and
    /// cleared (the marks of work still running land in the next frame's set).
    pub(crate) fn take_page_marks(&mut self) -> Vec<u64> {
        self.take_marks_at(PAGE_USAGE_AT)
    }

    /// Pages the shaders wrote by address since the last take (second bitmap; G investigation).
    pub(crate) fn take_store_marks(&mut self) -> Vec<u64> {
        self.take_marks_at(PAGE_USAGE_AT + PAGE_USAGE_BYTES)
    }

    /// The last shader (container id bytes, a prefix of its hash) that wrote page `page` by address.
    /// The last writer id of `page` (see [`Self::page_writer`]).
    pub(crate) fn page_writer_id(&self, page: u64) -> Option<u32> {
        let p = self.flat_past.as_ref().map(|b| b.ptr)?;
        if page >= PAGE_WRITER_BYTES / 4 {
            return None;
        }
        // SAFETY: as `page_writer`.
        Some(unsafe { std::ptr::read_volatile((p.add((PAGE_USAGE_AT + 2 * PAGE_USAGE_BYTES) as usize) as *const u32).add(page as usize)) })
    }

    pub(crate) fn page_writer(&self, page: u64) -> Option<String> {
        let p = self.flat_past.as_ref().map(|b| b.ptr)?;
        if page >= PAGE_WRITER_BYTES / 4 {
            return None;
        }
        // SAFETY: host-visible, FLAT_PAST_BYTES long; a torn read only mislabels one page.
        let id = unsafe { std::ptr::read_volatile((p.add((PAGE_USAGE_AT + 2 * PAGE_USAGE_BYTES) as usize) as *const u32).add(page as usize)) };
        Some(id.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect())
    }

    fn take_marks_at(&mut self, at: u64) -> Vec<u64> {
        let Some(p) = self.flat_past.as_ref().map(|b| b.ptr) else { return vec![] };
        let mut out = vec![];
        // SAFETY: host-visible and coherent, FLAT_PAST_BYTES long; the GPU only ors bits in.
        unsafe {
            let words = p.add(at as usize) as *mut u32;
            for w in 0..(PAGE_USAGE_BYTES / 4) as usize {
                let v = std::ptr::read_volatile(words.add(w));
                if v != 0 {
                    std::ptr::write_volatile(words.add(w), 0);
                    let mut bits = v;
                    while bits != 0 {
                        let b = bits.trailing_zeros();
                        out.push(w as u64 * 32 + u64::from(b));
                        bits &= bits - 1;
                    }
                }
            }
        }
        out
    }

    /// XUMA_RT_PARITY, every `PAST_EVERY` presents: per (program, loop) the lanes compared since
    /// the last report and the divergences, told apart (rt_parity.rs): functional (hit status,
    /// front face, an attribute that differs at a different T, a callback accumulator) are rule-32
    /// errors, once per loop; numeric (T or barycentric bits of the same hit), ties (another hit
    /// at the same T), console walks stopped early and structures the host had not are counted. A loop no lane reached is not listed (not validated).
    pub(crate) fn rt_parity_report(&mut self, present: u64) -> Vec<String> {
        use boxon_vkshader::emit::rt_parity_word as w;
        static SEEN: std::sync::Mutex<Option<(Vec<[u32; RT_PARITY_WORDS]>, std::collections::HashSet<(u32, u32)>)>> = std::sync::Mutex::new(None);
        if present % PAST_EVERY != 0 || !boxon_vkshader::emit::rt_parity() {
            return vec![];
        }
        let Some(p) = self.flat_past.as_ref().map(|b| b.ptr as *const u32) else { return vec![] };
        let mut g = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let (prev, failed) = g.get_or_insert_with(|| (vec![[0; RT_PARITY_WORDS]; RT_PARITY_ENTRIES], Default::default()));
        let mut out = vec![];
        let (mut loops, mut lanes, mut functional) = (0u32, 0u64, 0u64);
        for e in 0..RT_PARITY_ENTRIES {
            let mut now = [0u32; RT_PARITY_WORDS];
            for (i, x) in now.iter_mut().enumerate() {
                // SAFETY: host-visible and coherent, FLAT_PAST_BYTES long (RT_PARITY_AT + RT_PARITY_BYTES).
                *x = unsafe { std::ptr::read_volatile(p.add(RT_PARITY_AT as usize / 4 + e * RT_PARITY_WORDS + i)) };
            }
            if now[w::LANES as usize] == 0 {
                continue;
            }
            loops += 1;
            let d = |i: u32| now[i as usize].wrapping_sub(prev[e][i as usize]);
            let (id, q) = (now[w::ID as usize], now[w::QUERY as usize]);
            lanes += u64::from(d(w::LANES));
            let bad = d(w::STATUS) + d(w::FRONT_FACE) + d(w::ATTR_DIFF) + d(w::ACC_DIFF);
            functional += u64::from(bad);
            if d(w::LANES) != 0 {
                let line = format!(
                    "vkback live: rt parity {} loop {q}: lanes {} (all {}), status {} front face {} attributes {} of {} (ties {}) callback accumulators {} of {}, numeric: T {} barycentrics {} of {} values, triangle vertex words differing {} of {} (quantised console words differ by design), console walk stopped early {}, no host structure {}, spill register lanes left otherwise by the walk {} of {} (not reproduced by design), reaching an observable use {} (last at {:#x}); last divergence walk {:#x} query {:#x}",
                    id.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect::<String>(),
                    d(w::LANES), now[w::LANES as usize], d(w::STATUS), d(w::FRONT_FACE), d(w::ATTR_DIFF), d(w::ATTR_LOADS), d(w::ATTR_TIE), d(w::ACC_DIFF), d(w::ACC_VALUES),
                    d(w::T_BITS), d(w::BARY_BITS), d(w::VALUES), d(w::VERTEX_DIFF), d(w::VERTEX_WORDS), d(w::OVERFLOW), d(w::NO_STRUCTURE), d(w::SPILL_DIFF), d(w::SPILL_VALUES), d(w::SPILL_OBS), now[w::SPILL_SITE as usize],
                    now[w::SAMPLE_SW as usize], now[w::SAMPLE_HW as usize],
                );
                if bad != 0 && failed.insert((id, q)) {
                    umem::loud::fail("ray-query parity: a lifted loop's query diverges from its walk (C10)", || line.clone());
                }
                out.push(line);
            }
            prev[e] = now;
        }
        if loops != 0 {
            out.push(format!("vkback live: rt parity: {loops} loops reached so far, {lanes} lanes compared and {functional} functional divergences in the last {PAST_EVERY} presents"));
        }
        out
    }

    pub(crate) fn past_report(&mut self, present: u64) -> Option<String> {
        if present % PAST_EVERY != 0 {
            return None;
        }
        let p = self.flat_past.as_ref().map(|b| b.ptr as *const u32)?;
        // SAFETY: host-visible and coherent, FLAT_PAST_BYTES long; the GPU writes it with atomics and
        // plain stores (a torn sample only mislabels one address).
        let rd = |i: usize| unsafe { std::ptr::read_volatile(p.add(i)) };
        let (n, lo, hi) = (rd(0), rd(1), rd(2));
        if n == self.flat_past_seen {
            return None;
        }
        let new = n.wrapping_sub(self.flat_past_seen);
        self.flat_past_seen = n;
        self.flat_past_counts.resize(FLAT_PAST_ENTRIES as usize, 0);
        let mut per: Vec<(u32, u32, u64)> = vec![];
        for e in 0..FLAT_PAST_ENTRIES as usize {
            let w = FLAT_PAST_TABLE as usize / 4 + e * 4;
            let c = rd(w);
            let d = c.wrapping_sub(self.flat_past_counts[e]);
            if d != 0 {
                self.flat_past_counts[e] = c;
                per.push((d, rd(w + 1), u64::from(rd(w + 3)) << 32 | u64::from(rd(w + 2))));
            }
        }
        per.sort_by(|a, b| b.0.cmp(&a.0));
        let shaders: Vec<String> = per
            .iter()
            .take(8)
            .map(|(d, id, a)| format!("{} +{d} ({a:#x})", id.to_le_bytes().iter().map(|b| format!("{b:02x}")).collect::<String>()))
            .collect();
        let line = format!(
            "vkback live: past the title window: {new} accesses in the last {PAST_EVERY} presents ({n} in all), a recent address {:#x}; by shader ({} with any): {}",
            u64::from(hi) << 32 | u64::from(lo),
            per.len(),
            shaders.join(", ")
        );
        umem::loud::fail("title memory by address at or past the title window's end (shaders read 0, stores dropped)", || line.clone());
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One address scheme, one set of facts (rule 3): the translator's, umem's and these agree.
    #[test]
    fn flat_views_match_the_translator() {
        use boxon_vkshader::emit as e;
        assert_eq!(umem::TITLE_ADDRESS_BITS, e::TITLE_ADDRESS_BITS);
        assert_eq!(FLAT_SLICE_BITS, e::FLAT_SLICE_BITS);
        assert_eq!(FLAT_VIEWS, e::FLAT_VIEWS);
        assert_eq!(FLAT_PAST, e::FLAT_PAST);
        assert_eq!(FLAT_PAST_TABLE, e::FLAT_PAST_TABLE);
        assert_eq!(FLAT_PAST_ENTRIES, e::FLAT_PAST_ENTRIES);
    }

    /// The material tracker's level 3 (docs/xuma/material-tracker.md section 8): the bitmap and
    /// the watch header are where the translations mark them, inside the buffer.
    #[test]
    fn mattrack_marks_match_the_translator() {
        use boxon_vkshader::emit as e;
        assert_eq!(PAGE_USAGE_AT, u64::from(e::PAGE_USAGE_AT));
        assert_eq!(PAGE_USAGE_BYTES, u64::from(e::PAGE_USAGE_BYTES));
        assert_eq!(PAGE_WRITER_BYTES, u64::from(e::PAGE_WRITER_BYTES));
        assert_eq!(SAMPLED_WATCH_AT, u64::from(e::MATTRACK_WATCH_AT));
        assert_eq!(SAMPLED_AT, u64::from(e::MATTRACK_SAMPLED_AT));
        assert_eq!(SAMPLED_BYTES, u64::from(e::MATTRACK_SAMPLED_BYTES));
        assert!(SAMPLED_AT + SAMPLED_BYTES <= FLAT_PAST_BYTES);
    }

    /// The spaces dxil-probe gives special meanings name the translator's (tools/probe.cpp).
    #[test]
    fn probe_spaces_match_the_translator() {
        let probe = include_str!("../tools/probe.cpp");
        let space = |name: &str| -> u32 {
            let at = probe.find(&format!("static const unsigned {name} = ")).unwrap_or_else(|| panic!("{name} in probe.cpp"));
            let rest = &probe[at..];
            rest[rest.find('=').expect("=") + 1..rest.find(';').expect(";")].trim().parse().expect("a number")
        };
        assert_eq!(space("TITLE_SPACE"), boxon_vkshader::emit::TITLE_SPACE);
        assert_eq!(space("RT_POSITIONS_SPACE"), boxon_vkshader::emit::RT_POSITIONS_SPACE);
    }

    /// XUMA_RT_PARITY's table is where the translations count into it, inside the buffer.
    #[test]
    fn rt_parity_table_matches_the_translator() {
        use boxon_vkshader::emit as e;
        assert_eq!(RT_PARITY_AT, u64::from(e::RT_PARITY_AT));
        assert_eq!(RT_PARITY_ENTRIES, e::RT_PARITY_ENTRIES as usize);
        assert_eq!(RT_PARITY_WORDS, e::RT_PARITY_WORDS as usize);
        assert!(RT_PARITY_AT + RT_PARITY_BYTES <= FLAT_PAST_BYTES);
    }
}
