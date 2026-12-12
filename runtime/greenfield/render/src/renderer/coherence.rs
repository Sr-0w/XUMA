//! The alias census, renderer side (crate::coherence; docs/xuma/alias-coherence.md). With
//! `XUMA_ALIAS_CENSUS=1`, every texture the GPU writes is registered in the derived registry
//! (`Kind::GpuImage`) by the title bytes it stands for. Then:
//! * at each Execute, the bytes of each texture its lists write are looked up in the registry,
//!   which resolves them through the ledger (every address showing the same pages, partial
//!   overlaps included). Each other object found is an identity over the written bytes that does
//!   not see the write: GPU -> GPU (another written texture), GPU -> copy (a texture filled from
//!   title memory), GPU -> other (a buffer view, an RT input...);
//! * a title-side write over a written texture's bytes (CPU, DirectStorage, a copy) comes back as
//!   its invalidation: CPU -> GPU;
//! * the title's own aliasing declarations (aliasing barriers, discards) are counted with them, so
//!   a reuse of memory whose content the title gives up is told apart from a reinterpretation.
//!
//! Measurement only: nothing is filled, converted or waited for here.

use std::collections::{HashMap, HashSet};

use super::Renderer;

/// Distinct kinds of overlap named in the review.
const KINDS_NAMED: usize = 16;
/// Distinct (written texture, other object) pairs kept for the count of pairs.
const PAIRS_KEPT: usize = 1 << 17;

#[derive(Default, Debug, Clone, Copy)]
pub(super) struct CoherenceStats {
    /// Written textures registered by their title bytes, and those without bytes to register
    /// (no address or no console size).
    pub registered: u64,
    pub unregistrable: u64,
    /// Lookups of a written texture's bytes (one per texture per list that writes it).
    pub lookups: u64,
    /// Objects found over written bytes, by kind, and the distinct pairs among them.
    pub gpu_gpu: u64,
    pub gpu_gpu_same_shape: u64,
    pub gpu_gpu_partial: u64,
    pub gpu_copy: u64,
    pub gpu_copy_partial: u64,
    pub gpu_other: u64,
    pub pairs: u64,
    /// Overlaps whose other texture the same list declared given up (discard) or as the
    /// aliasing barrier's later resource.
    pub declared: u64,
    /// Title-side writes over a written texture's bytes (CPU -> GPU), and remaps under one.
    pub title_wrote_over: u64,
    pub remapped: u64,
    /// The title's aliasing barriers and discards seen.
    pub aliasing_barriers: u64,
    pub discards: u64,
}

#[derive(Default)]
pub(super) struct Coherence {
    on: bool,
    /// Written texture -> its registry id and title range.
    by_texture: HashMap<u64, (umem::derived::DerivedId, (u64, u64))>,
    by_derived: HashMap<umem::derived::DerivedId, u64>,
    pairs: HashSet<(u64, umem::derived::DerivedId)>,
    pub(super) stats: CoherenceStats,
    pub(super) kinds: Vec<String>,
}

impl Coherence {
    pub(super) fn new() -> Coherence {
        Coherence { on: std::env::var("XUMA_ALIAS_CENSUS").is_ok_and(|v| v == "1"), ..Default::default() }
    }

    fn name(&mut self, kind: String) {
        if self.kinds.len() < KINDS_NAMED && !self.kinds.contains(&kind) {
            self.kinds.push(kind);
        }
    }
}

fn shape(d: &frame::d3d::ResourceDesc) -> String {
    format!("fmt {} {}x{}x{} mips {} flags {:#x}", d.format, d.width, d.height, d.depth_or_array, d.mips, d.flags)
}

impl Renderer {
    /// Texture `id`, which the GPU writes, has its image: registered by its title bytes.
    pub(super) fn coherence_made(&mut self, id: u64) {
        if !self.coherence.on {
            return;
        }
        let Some(i) = self.images.get(id) else { return };
        if i.info.desc.flags & 7 == 0 {
            return;
        }
        let (Some(address), Some(len)) = (i.info.address.filter(|&a| a != 0), i.info.tiled_bytes.filter(|&n| n != 0)) else {
            self.coherence.stats.unregistrable += 1;
            return;
        };
        if self.coherence.by_texture.contains_key(&id) {
            return;
        }
        let d = umem::derived::register_over_holes(umem::derived::Kind::GpuImage, &[(address, len)]);
        self.coherence.by_texture.insert(id, (d, (address, len)));
        self.coherence.by_derived.insert(d, id);
        self.coherence.stats.registered += 1;
    }

    /// Texture `id` went.
    pub(super) fn coherence_gone(&mut self, id: u64) {
        if let Some((d, _)) = self.coherence.by_texture.remove(&id) {
            self.coherence.by_derived.remove(&d);
            umem::derived::unregister(d);
        }
    }

    /// An invalidation of a written texture's registration: true when it was one (counted; a
    /// remap registers it again over what its address shows now).
    pub(super) fn coherence_invalidated(&mut self, inv: &umem::derived::Invalidation) -> bool {
        let Some(&id) = self.coherence.by_derived.get(&inv.id) else { return false };
        if inv.cause == umem::derived::Cause::Mapping {
            self.coherence.stats.remapped += 1;
            self.coherence_gone(id);
            self.coherence_made(id);
        } else {
            self.coherence.stats.title_wrote_over += 1;
            let what = self.images.get(id).map_or("gone".to_owned(), |i| shape(&i.info.desc));
            self.coherence.name(format!("title wrote over GPU texture {what} at {:#x}+{:#x} ({:?})", inv.at.0, inv.at.1, inv.cause));
        }
        true
    }

    /// The image writes of a list built for this Execute.
    pub(super) fn coherence_list(&mut self, w: &crate::coherence::Writes) {
        self.gpu_wrote(&w.written);
        if !self.coherence.on {
            return;
        }
        self.coherence.stats.aliasing_barriers += w.aliasing.len() as u64;
        self.coherence.stats.discards += w.discarded.len() as u64;
        for &id in &w.written {
            let Some(&(d, (address, len))) = self.coherence.by_texture.get(&id) else { continue };
            self.coherence.stats.lookups += 1;
            // Through every address that shows the same pages at the renderer's position.
            for other in umem::derived::over_at_position(address, len) {
                if other == d {
                    continue;
                }
                let first = self.coherence.pairs.len() < PAIRS_KEPT && self.coherence.pairs.insert((id, other));
                if first {
                    self.coherence.stats.pairs += 1;
                }
                let mine = self.images.get(id).map(|i| i.info.desc);
                if let Some(&b) = self.coherence.by_derived.get(&other) {
                    let (_, rb) = self.coherence.by_texture[&b];
                    let theirs = self.images.get(b).map(|i| i.info.desc);
                    let same = mine.zip(theirs).is_some_and(|(x, y)| super::alias::Shape::of(&x).is_some() && super::alias::Shape::of(&x) == super::alias::Shape::of(&y) && x.format == y.format);
                    let partial = rb != (address, len);
                    let declared = w.discarded.contains(&b) || w.aliasing.iter().any(|&(_, after)| after == b);
                    let s = &mut self.coherence.stats;
                    s.gpu_gpu += 1;
                    s.gpu_gpu_same_shape += u64::from(same);
                    s.gpu_gpu_partial += u64::from(partial);
                    s.declared += u64::from(declared);
                    if first {
                        let kind = format!(
                            "GPU->GPU {} over {} ({}, {}{})",
                            mine.map_or("?".to_owned(), |x| shape(&x)),
                            theirs.map_or("gone".to_owned(), |x| shape(&x)),
                            if partial { format!("partial {:#x}+{:#x} vs {:#x}+{:#x}", address, len, rb.0, rb.1) } else { "same bytes".to_owned() },
                            if same { "same shape" } else { "other shape" },
                            if declared { ", declared" } else { "" }
                        );
                        self.coherence.name(kind);
                    }
                } else if let Some(&copy) = self.derived.get(&other) {
                    let partial = self.derived_of.get(&copy).is_some_and(|&(_, r)| r != (address, len));
                    self.coherence.stats.gpu_copy += 1;
                    self.coherence.stats.gpu_copy_partial += u64::from(partial);
                    if first {
                        let theirs = self.images.get(copy).map(|i| i.info.desc);
                        let kind = format!("GPU->copy {} over {}{}", mine.map_or("?".to_owned(), |x| shape(&x)), theirs.map_or("gone".to_owned(), |x| shape(&x)), if partial { " (partial)" } else { "" });
                        self.coherence.name(kind);
                    }
                } else {
                    self.coherence.stats.gpu_other += 1;
                }
            }
        }
    }

    /// The census for the review line.
    pub(super) fn coherence_line(&self) -> String {
        if !self.coherence.on {
            return String::new();
        }
        format!(" | alias census {:?} kinds {:?}", self.coherence.stats, self.coherence.kinds)
    }
}
