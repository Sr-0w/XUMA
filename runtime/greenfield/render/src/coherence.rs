//! The alias census (docs/xuma/alias-coherence.md): which of the title's GPU writes land on bytes
//! that another identity of title memory (another texture, a copy, a buffer view) also covers.
//!
//! On the console the memory is the texture (CONTRACTS.md C1): a texture placed over the bytes
//! another one's work wrote shows those bytes. Here a texture the GPU writes lives in an image of
//! its own, so another identity over its bytes does not see its writes (C9.3: one authority per
//! byte). This module measures that gap before it is closed. It changes no behaviour.
//!
//! The list side ([`Writes`]) notes, per list, the resources its work writes: targets bound, the
//! resources its barriers say were written, the destinations of its copies, and the title's own
//! aliasing declarations (aliasing barriers, discards). The renderer side (renderer/census.rs's
//! sibling, `renderer/coherence.rs`) looks each written texture's bytes up in the derived
//! registry, which resolves them through the ledger: every address that shows the same pages,
//! partial overlaps included.

use frame::d3d::{BarrierGroup, GroupBarrier, ResBarrier};

/// `D3D12_RESOURCE_STATES` that write: render target, unordered access, depth write, stream
/// output, copy destination, resolve destination.
const STATES_WRITTEN: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000;
/// `D3D12_BARRIER_ACCESS` bits that write: render target, unordered access, depth-stencil write,
/// stream output, copy destination, resolve destination.
const ACCESS_WRITTEN: u32 = 0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000;
/// `D3D12_BARRIER_ACCESS_NO_ACCESS`.
const NO_ACCESS: u32 = 0x8000_0000;
/// `D3D12_BARRIER_LAYOUT_UNDEFINED`.
const LAYOUT_UNDEFINED: u32 = 0xffff_ffff;

/// A list's image writes and aliasing declarations, in call order.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct Writes {
    /// Resources the list's work writes (deduplicated in order).
    pub written: Vec<u64>,
    /// The title's aliasing barriers: (resource before, resource after).
    pub aliasing: Vec<(u64, u64)>,
    /// Resources whose earlier content the title gives up (layout before undefined, or no
    /// access before): what is there is not read.
    pub discarded: Vec<u64>,
}

impl Writes {
    pub fn clear(&mut self) {
        self.written.clear();
        self.aliasing.clear();
        self.discarded.clear();
    }

    fn write(&mut self, resource: u64) {
        if resource != 0 && self.written.last() != Some(&resource) && !self.written.contains(&resource) {
            self.written.push(resource);
        }
    }

    /// A resource bound as a render or depth target.
    pub fn target(&mut self, resource: u64) {
        self.write(resource);
    }

    /// The destination of a copy or resolve.
    pub fn copy(&mut self, resource: u64) {
        self.write(resource);
    }

    /// Legacy barriers: a transition out of a writing state, an unordered access barrier, an
    /// aliasing barrier.
    pub fn barriers(&mut self, list: &[ResBarrier]) {
        for b in list {
            match *b {
                ResBarrier::Transition { resource, before, .. } if before & STATES_WRITTEN != 0 => self.write(resource),
                ResBarrier::Uav { resource } => self.write(resource),
                ResBarrier::Aliasing { before, after } => self.aliasing.push((before, after)),
                _ => {}
            }
        }
    }

    /// Enhanced barriers: a texture written before the barrier, or given up.
    pub fn groups(&mut self, groups: &[BarrierGroup]) {
        for g in groups {
            for b in &g.barriers {
                if let GroupBarrier::Texture { resource, access, layout, .. } = *b {
                    if access[0] & ACCESS_WRITTEN != 0 {
                        self.write(resource);
                    }
                    if (layout[0] == LAYOUT_UNDEFINED || access[0] == NO_ACCESS) && !self.discarded.contains(&resource) {
                        self.discarded.push(resource);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_are_the_targets_copies_and_written_states_of_a_list() {
        let mut w = Writes::default();
        w.target(5);
        w.target(5);
        w.copy(6);
        w.barriers(&[
            ResBarrier::Transition { resource: 7, subresource: 0, before: 0x8, after: 0x80, flags: 0 },
            // Read state before: not a write.
            ResBarrier::Transition { resource: 8, subresource: 0, before: 0x80, after: 0x8, flags: 0 },
            ResBarrier::Uav { resource: 9 },
            ResBarrier::Aliasing { before: 10, after: 11 },
        ]);
        w.groups(&[BarrierGroup {
            kind: 1,
            barriers: vec![
                GroupBarrier::Texture { resource: 12, sync: [0; 2], access: [0x20, 0x80], layout: [0; 2], subresources: [0; 6] },
                GroupBarrier::Texture { resource: 13, sync: [0; 2], access: [NO_ACCESS, 0x8], layout: [LAYOUT_UNDEFINED, 0], subresources: [0; 6] },
                // Shader resource before: neither written nor given up.
                GroupBarrier::Texture { resource: 14, sync: [0; 2], access: [0x80, 0x10], layout: [0; 2], subresources: [0; 6] },
            ],
        }]);
        assert_eq!(w.written, vec![5, 6, 7, 9, 12]);
        assert_eq!(w.aliasing, vec![(10, 11)]);
        assert_eq!(w.discarded, vec![13]);
    }
}
