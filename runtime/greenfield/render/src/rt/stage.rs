//! A title build staged on the host: bottom levels from its geometry (triangles into the round's ring), top levels from its instances.

use super::*;

impl Rt {
    /// Prepares a bottom level: its inputs' jobs, its structure, scratch and size query.
    pub(super) fn stage_bottom(&mut self, sp: &mut Space<'_>, b: &Build, bias: u64, call: &mut Call) -> Result<Sid, (Option<Sid>, String)> {
        let aabbs = b.geometries.iter().any(|x| x.kind == 1);
        let mut geoms = Vec::with_capacity(b.geometries.len());
        let mut counts = Vec::with_capacity(b.geometries.len());
        let dummy = self.lease(sp, 64, 16).map_err(|e| (None, e))?;
        // A geometry that cannot be given keeps its place empty: GeometryIndex stays the title's.
        let empty = |aabbs: bool| if aabbs { Geom::Aabbs { flags: 0, data: dummy, stride: 24 } } else { Geom::Triangles { flags: 0, vertices: dummy, max_vertex: 0, indices: 0, transform: 0 } };
        for x in &b.geometries {
            let flags = x.flags & 3;
            match (x.kind, aabbs) {
                (0, false) => match self.triangles(sp, x, flags, bias, &mut call.jobs).map_err(|e| (None, e))? {
                    Some((geom, tris)) => {
                        geoms.push(geom);
                        counts.push(tris);
                    }
                    None => {
                        geoms.push(empty(false));
                        counts.push(0);
                    }
                },
                (1, true) => {
                    let (n, start, stride) = x.aabbs();
                    if n == 0 || start == 0 || start % 8 != 0 || stride < 24 || stride % 8 != 0 || n > MAX_ELEMENTS {
                        if n != 0 {
                            self.stats.geometries_refused += 1;
                        }
                        geoms.push(empty(true));
                        counts.push(0);
                    } else {
                        // Copied out of title memory by the inputs pass: the build reads only
                        // our memory (a count or stride past the title's range reads zeros there,
                        // not an unbound page).
                        let data = self.lease(sp, n * 24, 16).map_err(|e| (None, e))?;
                        call.jobs.push(Job { src: start + bias, dst: data, count: n as u32, limit: stride as u32, mode: mode::AABBS, ..Default::default() });
                        geoms.push(Geom::Aabbs { flags, data, stride: 24 });
                        counts.push(n as u32);
                    }
                }
                _ => {
                    if x.kind != NULL_GEOMETRY {
                        self.stats.geometries_refused += 1;
                    }
                    geoms.push(empty(aabbs));
                    counts.push(0);
                }
            }
        }
        // Position fetch reads the hit triangle's vertices from the structure. A bottom level the
        // title builds updatable keeps `ALLOW_UPDATE` (its updates refit it); any other may be
        // compacted (the title's copy, or ours once it stays unchanged), as the old renderer did.
        type F = vk::BuildAccelerationStructureFlagsKHR;
        let mut flags = F::from_raw(b.flags & 0x1F) | F::ALLOW_DATA_ACCESS;
        let updatable = flags.contains(F::ALLOW_UPDATE);
        if !updatable {
            flags |= F::ALLOW_COMPACTION;
        }
        let want = shape(flags, &geoms, &counts);
        // `PERFORM_UPDATE`: a refit of the source's structure when it was built updatable with the
        // same shape in an earlier submission (the update reads it); else built whole. Into a new
        // structure: work already submitted keeps tracing the source, which lives until this one.
        let src = if b.is_update() {
            let from = self.book.named(b.source).filter(|&x| self.book.is_live(x) && !self.book.slot(x).top && self.book.slot(x).built < self.value && self.hosts.get(&x).is_some_and(|h| h.updatable.as_ref() == Some(&want)));
            if from.is_none() {
                self.stats.updates_built_whole += 1;
            }
            from
        } else {
            None
        };
        let (size, build_scratch, update_scratch) = self.sizes3(&geoms, &counts, false, flags);
        // In place, as the console updates: the title's update into its own source, which no other
        // address names (a clone shares the structure and keeps its content: a snapshot). Work
        // submitted before traces the old content first (one queue, the build's barrier); top
        // levels keep naming the same structure (the title builds them again after an update).
        // No structure made, no memory doubled, the books' version unchanged (no new instance
        // table).
        if let Some(x) = src.filter(|&x| b.source == b.dest && self.book.named(b.dest) == Some(x) && self.book.slot(x).names == 1) {
            let sc = self.scratch(sp, update_scratch).map_err(|e| (None, e))?;
            self.book.rebuilt(x, self.value);
            self.stats.refits += 1;
            self.stats.refits_in_place += 1;
            self.stats.blas += 1;
            let accel = self.hosts[&x].accel;
            call.rec.builds.push(AsBuild { top: false, flags, dst: accel, scratch: sc, geoms, counts, query: None, src: accel, serial: None });
            return Ok(x);
        }
        let s = self.create(sp, size, false, false).map_err(|e| (None, e))?;
        let sc = self.scratch(sp, if src.is_some() { update_scratch } else { build_scratch }).map_err(|e| (Some(s), e))?;
        let query = if flags.contains(F::ALLOW_COMPACTION) { self.free_queries.pop() } else { None };
        let src_accel = match src {
            Some(x) => {
                self.book.used(x, self.value);
                self.stats.refits += 1;
                self.hosts[&x].accel
            }
            None => vk::AccelerationStructureKHR::null(),
        };
        let h = self.hosts.get_mut(&s).unwrap();
        h.query = query;
        h.updatable = updatable.then_some(want);
        call.rec.builds.push(AsBuild { top: false, flags, dst: h.accel, scratch: sc, geoms, counts, query, src: src_accel, serial: None });
        self.stats.blas += 1;
        Ok(s)
    }

    /// A triangle geometry's inputs: the jobs that make them and the geometry, or `None` for an
    /// empty one (counted when the title gave a format the console builder does not take).
    pub(super) fn triangles(&mut self, sp: &mut Space<'_>, x: &Geometry, flags: u32, bias: u64, jobs: &mut Vec<Job>) -> Result<Option<(Geom, u32)>, String> {
        let (vcount, icount) = (x.vertex_count(), x.index_count());
        let tris = if icount > 0 { icount / 3 } else { vcount / 3 };
        let vfmt = x.vertex_format();
        let kind = if vfmt == VFMT_QUANT24 { Some(u32::MAX) } else { vertex_kind(vfmt) };
        let imode = match x.index_format() {
            _ if icount == 0 => Some(None),
            IFMT_R16_UINT => Some(Some(mode::IB16)),
            IFMT_R32_UINT | IFMT_R32_TYPELESS => Some(Some(mode::IB32)),
            IFMT_MESHLET => Some(Some(mode::MESHLET)),
            _ => None,
        };
        let (Some(kind), Some(imode)) = (kind, imode) else {
            self.stats.geometries_refused += 1;
            return Ok(None);
        };
        if vcount == 0 || tris == 0 || x.vertex_buffer() == 0 || (icount > 0 && x.index_buffer() == 0) {
            return Ok(None);
        }
        if u64::from(vcount) > MAX_ELEMENTS || u64::from(tris) > MAX_ELEMENTS {
            self.stats.geometries_refused += 1;
            return Ok(None);
        }
        let stride = (x.vertex_stride() & 0x7FFF) as u32;
        let vb = self.lease(sp, u64::from(vcount) * 12, 16)?;
        jobs.push(if kind == u32::MAX {
            Job { src: x.vertex_buffer() + bias, dst: vb, count: vcount, limit: stride.max(8), mode: mode::QUANT24, ..Default::default() }
        } else {
            Job { src: x.vertex_buffer() + bias, dst: vb, count: vcount, limit: stride, mode: mode::POSITIONS, fmt: kind, ..Default::default() }
        });
        let mut indices = 0;
        if let Some(m) = imode {
            let ib = self.lease(sp, u64::from(tris) * 12, 16)?;
            jobs.push(Job { src: x.index_buffer() + bias, dst: ib, count: tris, limit: vcount, mode: m, ..Default::default() });
            indices = ib;
        }
        let mut transform = 0;
        if x.transform() != 0 {
            let t = self.lease(sp, 48, 16)?;
            jobs.push(Job { src: x.transform() + bias, dst: t, count: 12, mode: mode::TRANSFORM, ..Default::default() });
            transform = t;
        }
        Ok(Some((Geom::Triangles { flags, vertices: vb, max_vertex: vcount - 1, indices, transform }, tris)))
    }

    /// Prepares a top level: the bottom levels' table it resolves against, its instances' job
    /// (with the bitmap of rows named), its structure and scratch.
    pub(super) fn stage_top(&mut self, sp: &mut Space<'_>, b: &Build, bias: u64, call: &mut Call) -> Result<Sid, (Option<Sid>, String)> {
        let n = if b.instances == 0 { 0 } else { b.num_descs };
        let (k, table, entries) = self.snapshot(sp).map_err(|e| (None, e))?;
        let out = self.lease(sp, u64::from(n.max(1)) * 64, 16).map_err(|e| (None, e))?;
        let words = entries.div_ceil(32).max(1);
        let (bi, bo) = self.upload.alloc_within(sp, u64::from(words) * 4, 16, u32::MAX, self.value, self.done).map_err(|e| (None, e))?;
        let bits = self.upload.buffer(bi);
        // SAFETY: a mapped chunk no running work reads.
        unsafe { std::ptr::write_bytes(bits.ptr.add(bo as usize), 0, words as usize * 4) };
        let (bits_addr, bits_ptr) = (bits.addr + bo, bits.ptr.wrapping_add(bo as usize) as *const u32);
        let flags = vk::BuildAccelerationStructureFlagsKHR::from_raw(b.flags & 0x1F) & !vk::BuildAccelerationStructureFlagsKHR::ALLOW_UPDATE;
        if b.flags & 0x20 != 0 {
            self.stats.updates_built_whole += 1;
        }
        let geoms = vec![Geom::Instances { data: out }];
        let (size, scratch) = self.sizes(&geoms, &[n], true, flags);
        let s = self.create(sp, size, true, false).map_err(|e| (None, e))?;
        let sc = self.scratch(sp, scratch).map_err(|e| (Some(s), e))?;
        if n > 0 {
            call.jobs.push(Job { src: b.instances + bias, dst: out, aux: table, count: n, limit: entries, mode: mode::INSTANCES, bits: bits_addr, ..Default::default() });
        }
        self.book.built_from(s, k);
        let h = self.hosts.get_mut(&s).unwrap();
        h.bits = Some((bits_ptr, words));
        call.rec.builds.push(AsBuild { top: true, flags, dst: h.accel, scratch: sc, geoms, counts: vec![n], query: None, src: vk::AccelerationStructureKHR::null(), serial: None });
        self.stats.tlas += 1;
        Ok(s)
    }
}
