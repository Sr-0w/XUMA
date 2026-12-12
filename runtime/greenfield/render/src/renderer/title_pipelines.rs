//! The title's pipelines on the render core: compiled from their translations when first named, waited for before the lists that bind them, ended with their last use.

use super::*;

impl Renderer {
    /// Pipeline `id` ended (let go, or made again): it is destroyed once the GPU completed the
    /// submission being built, the last that may bind it (it was dropped and never destroyed).
    /// Its layout is the cache's, shared by content.
    pub(super) fn pipeline_gone(&mut self, id: u64) {
        if let Some(p) = self.t.entries.remove(&id) {
            self.dead_pipelines.push(self.serial + 1, p.pipeline);
            self.counts.pipelines_destroyed += 1;
        }
    }

    /// The pipeline `id`, made on first use from its translations.
    pub(super) fn pipeline(&mut self, id: u64) {
        if self.t.entries.contains_key(&id) || self.compiler.asked(id) {
            return;
        }
        let Some(src) = self.sources.get(&id) else { return };
        let db = &self.translations;
        let mut stages = Vec::with_capacity(src.shaders.len());
        for (stage, hash) in &src.shaders {
            let base = if stage == "pixel" || stage == "PS" { 32 } else { 0 };
            let row: Option<(Vec<u8>, Vec<u8>)> = db
                .query_row("SELECT s.meta, c.code FROM shaders s JOIN spirv c ON c.hash = s.hash AND c.base = s.base WHERE s.hash = ?1 AND s.base = ?2", rusqlite::params![hash, base], |r| Ok((r.get(0)?, r.get(1)?)))
                .ok();
            match row.and_then(|(m, c)| crate::translation::parse(&m, &c, base).ok()) {
                Some(t) => stages.push(t),
                None => {
                    self.counts.pipelines_untranslated += 1;
                    return;
                }
            }
        }
        // A rectangle pipeline (the console's topology type 19) gets the geometry stage that
        // completes each rectangle from its three vertices, made for its vertex and pixel shaders.
        const RECT_PIPELINE: u32 = 19;
        if src.graphics.as_ref().is_some_and(|g| g.topology == RECT_PIPELINE) {
            let hash_of = |st: &str| src.shaders.iter().find(|(s, _)| s == st).map(|(_, h)| h.clone());
            let gs: Option<Vec<u8>> = match (Some(&self.rect_tool), hash_of("vertex")) {
                (Some(tool), Some(vs)) => {
                    let ps = hash_of("pixel").unwrap_or_else(|| "none".into());
                    db.query_row("SELECT spirv FROM rectgs WHERE tool = ?1 AND vs = ?2 AND ps = ?3", rusqlite::params![tool, vs, ps], |r| r.get(0)).ok()
                }
                _ => None,
            };
            match gs {
                Some(b) if b.len() % 4 == 0 && b.len() >= 20 => stages.push(crate::pipelines::Translation {
                    spirv: b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                    stage: vk::ShaderStageFlags::GEOMETRY,
                    push_base: 0,
                    roots: Vec::new(),
                    user_words: Vec::new(),
                    user_dwords: 0,
                    static_samplers: [None; crate::pipelines::STATIC_SAMPLERS],
                    threads: [1, 1, 1],
                    wave: None,
                    inputs: Vec::new(),
                    stores: crate::stores::StoreSet::none(),
                }),
                // Without it the rectangle would be half a rectangle: not drawn, and named.
                _ => {
                    self.counts.rect_stages_missing += 1;
                    umem::loud::fail("a rectangle pipeline without its geometry stage (its draws are left out)", || format!("xuma-render: {:?}, maker {}", src.shaders, self.rect_tool));
                    return;
                }
            }
        }
        let refs: Vec<&crate::pipelines::Translation> = stages.iter().collect();
        let layout = match &src.graphics {
            Some(_) => self.pipes.layout_for(&self.g.dev, &refs),
            None if stages.len() == 1 => self.pipes.layout_for(&self.g.dev, &refs),
            None => Err("a pipeline without state of several stages".into()),
        };
        match layout {
            Ok(layout) => {
                let graphics = src.graphics.clone();
                let cache = self.pipes.cache_for(src.shaders.iter().map(|(s, h)| (s.as_str(), h.as_str())));
                self.compiler.request(crate::compile::Job { id, cache, layout, stages, graphics });
            }
            Err(_) => self.counts.pipelines_failed += 1,
        }
    }

    /// The pipelines the compile threads made since the last Execute.
    pub(super) fn take_made(&mut self) {
        let (entries, counts, first, failed) = (&mut self.t.entries, &mut self.counts, &mut self.first_pipeline_error, &mut self.pipelines_failed_ids);
        self.compiler.ready(|id, r| Self::made(entries, counts, first, failed, id, r));
    }

    pub(super) fn made(entries: &mut FxMap<u64, PipelineEntry>, counts: &mut Counts, first: &mut Option<String>, failed: &mut std::collections::HashSet<u64>, id: u64, r: Result<PipelineEntry, String>) {
        match r {
            Ok(p) => {
                counts.pipelines_made += 1;
                if p.cached {
                    counts.pipelines_cache_hits += 1;
                } else {
                    counts.pipelines_cold += 1;
                }
                if !p.push.unsupported.is_empty() {
                    counts.pipelines_unserved_words += 1;
                }
                entries.insert(id, p);
            }
            Err(e) => {
                counts.pipelines_failed += 1;
                failed.insert(id);
                first.get_or_insert_with(|| format!("pipeline {id:#x}: {e}"));
            }
        }
    }

    /// Waits until every pipeline the Execute's lists set is made or failed: no draw or dispatch
    /// is left out because its pipeline was still being built.
    pub(super) fn wait_pipelines(&mut self, lists: &[&crate::stream::ListRec]) {
        let t0 = std::time::Instant::now();
        let mut waited = false;
        loop {
            let pending = lists.iter().any(|r| {
                r.calls.iter().any(|c| {
                    if c.entry != Entry::SetPipeline as u16 && c.entry != Entry::ListReset as u16 {
                        return false;
                    }
                    let a = r.args(c);
                    let id = if c.entry == Entry::SetPipeline as u16 { frame::rd::u64_at(a, 0) } else { frame::rd::u64_at(a, 8) };
                    id != 0 && self.compiler.asked(id) && !self.t.entries.contains_key(&id) && !self.pipelines_failed_ids.contains(&id)
                })
            });
            if !pending {
                break;
            }
            let Some((id, r)) = self.compiler.wait_one() else { break };
            waited = true;
            Self::made(&mut self.t.entries, &mut self.counts, &mut self.first_pipeline_error, &mut self.pipelines_failed_ids, id, r);
        }
        if waited {
            self.counts.pipeline_waits += 1;
            self.counts.pipeline_wait_us += t0.elapsed().as_micros() as u64;
        }
    }
}
