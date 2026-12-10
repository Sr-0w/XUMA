//! Title memory read in place by the renderer: the device memory behind a title address (C1: an
//! image bound there is that page). The pages stay where umem placed them; nothing is pinned or
//! moved (the VRAM homes of pass A v1 are gone, E3 S6: placement by use is a pass H capability,
//! through ledger transactions only).
use crate::{derived, ledger, Memory};
use ash::vk;

/// [`Memory::in_place`]'s answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InPlace {
    /// The pages of the range at the owner's position are this device memory: (memory, offset,
    /// bytes that follow in the same mapping and chunk, memory type).
    Memory(vk::DeviceMemory, u64, u64, u32),
    /// The title changed pages of the range after the event the owner handles: what the address
    /// shows now is not that event's memory.
    Pending,
    /// The range is not wholly inside one mapping.
    No,
}

/// Why [`Memory::in_place`] answered [`InPlace::No`], counted since the start: no mapping at the
/// address; the range goes past its mapping, on into mappings contiguous in the same chunk; past it
/// otherwise; the book and the ledger name other pages; no device memory there. (Which of them an
/// image over the title's pages could still take: vk395, 6,230 linear textures declined so.)
pub static IN_PLACE_NO: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

fn no(why: usize) -> InPlace {
    IN_PLACE_NO[why].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    InPlace::No
}

impl Memory {
    /// The Vulkan memory and offset that title address `cpu` is backed by now (an image bound in
    /// place checks it still matches its binding).
    pub fn memory_at(&self, cpu: usize) -> Option<(vk::DeviceMemory, u64)> {
        let d = self.lookup.get(cpu as u64)?;
        Some((<vk::DeviceMemory as vk::Handle>::from_raw(d.memory), d.memory_off + (cpu as u64 - d.start)))
    }

    /// The one question an owner asks before it makes an object of the pages at `[cpu, cpu + len)`
    /// (an image bound in place): the device memory of those pages **at the owner's position**
    /// (contract C0, docs/xuma/ledger-publication-audit.md). Answered under the derived registry's
    /// lock, the state lock and the ledger's, so the mapping book, the ledger and the changes
    /// pending for the owner are one consistent state: the book says where the memory is, the
    /// ledger which pages they are, and the two must name the same pages. A mapping of the book
    /// whose pages the ledger does not show at the position, with no change pending, breaks the
    /// publication contract (umem publishes both in one critical section): a rule-32 invariant,
    /// and no object is made.
    ///
    /// (Before: `pending_over`, then `unknown_over`, then the book alone, three states read apart;
    /// vk229, a stale lookup record; vk233, a page in the book before its ledger record.)
    pub fn in_place(&self, cpu: usize, len: u64) -> InPlace {
        derived::with_between(
            || self.lock_state(),
            |registry, ledger, st| {
                let Some((&ms, m)) = st.maps.range(..=cpu).next_back() else { return no(0) };
                if cpu + len as usize > ms + m.len as usize {
                    // Does the range go on in the mappings that follow, contiguous in the same chunk
                    // (the title maps one allocation in several runs)?
                    let (mut end, mut off) = (ms + m.len as usize, m.chunk_off + m.len);
                    let mut contiguous = false;
                    for (&s2, m2) in st.maps.range(end..) {
                        if s2 != end || m2.chunk != m.chunk || m2.chunk_off != off {
                            break;
                        }
                        end = s2 + m2.len as usize;
                        off = m2.chunk_off + m2.len;
                        if end >= cpu + len as usize {
                            contiguous = true;
                            break;
                        }
                    }
                    return no(if contiguous { 1 } else { 2 });
                }
                let range = [(cpu as u64, len)];
                if registry.pending_over(ledger, &range) {
                    return InPlace::Pending;
                }
                // The backing the book's mapping stands for: a title view's pages, or committed memory.
                // (A mapping off the ledger's 64 KiB pages has no page there: refused below.)
                let page = cpu as u64 & !(ledger::PAGE - 1);
                let delta = page.saturating_sub(ms as u64) / ledger::PAGE;
                let first = match m.title {
                    _ if ms as u64 % ledger::PAGE != 0 => None,
                    Some(t) => Some(t.nth(delta)),
                    None if !st.pools.values().any(|p| p.block == m.block) => Some(ledger::Backing::Chunk(m.chunk, m.chunk_off).nth(delta)),
                    None => None,
                };
                let seen = registry.backings_at_position(ledger, &range);
                let differ = seen.iter().enumerate().find(|(k, (_, b))| first.map(|f| f.nth(*k as u64)) != *b || b.is_none());
                if let Some((k, (at, shown))) = differ {
                    crate::loud::invariant("C0: umem's book maps title memory whose pages the ledger does not show", || {
                        format!("in place over {cpu:#x}+{len:#x}: at {at:#x} the book maps {:?}, the ledger shows {shown:?} (mapping {ms:#x}+{:#x})", first.map(|f| f.nth(k as u64)), m.len)
                    });
                    return no(3);
                }
                // The lookup's records change under the state lock only: this is the mapping looked at.
                match self.memory_of(cpu) {
                    Some((memory, offset, remaining, ty)) => InPlace::Memory(memory, offset, remaining, ty),
                    None => no(4),
                }
            },
        )
    }
}
