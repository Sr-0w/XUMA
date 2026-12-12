//! GPU-only title memory in the card's own memory (native VRAM): committed and shown with no CPU view, written through the device.

use super::*;

impl Memory {
    /// Title memory whose protection gives the GPU access and the CPU none ([`crate::Placement::GpuOnly`]):
    /// VRAM Vulkan allocates (`os::make_native_chunk`), bound sparse at `bias + addr` like every title
    /// page, with no host import and no CPU view. The CPU range keeps no page: if the caller committed
    /// it (its own private memory), its pages are given back and it stays reserved with no access, as
    /// the console's CPU has none there. One VRAM page per title page (C1): an alias at another
    /// address is [`Self::view_gpu_only`] of the same block; a remap is a decommit and a new commit.
    /// Booked as umem's VRAM kind on the device-local heap (budget.rs, `Account::Chunk(Vram)`).
    pub fn commit_gpu_only(&self, addr: usize, len: u64) -> Result<Block> {
        let _send = self.send_after(); // binds this prepared go out after the lock (binds.rs `send`)
        Self::check_range(addr, len)?;
        let end = addr + len as usize;
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| st.range_free(addr, end));
        if st.maps.range(..end).next_back().is_some_and(|(&s, m)| s + m.len as usize > addr) {
            return Err(Error::Overlap);
        }
        let claim = st.claim(vec![(addr, end)], vec![]);
        let id = st.next_block;
        st.next_block += 1;
        drop(st);
        // The device memory, outside the state lock (as `commit_external`).
        let mut raws = Vec::new();
        let mut off = 0;
        let mut res = Ok(());
        while off < len {
            let size = (len - off).min(self.max_bo);
            let pending: u64 = raws.iter().map(|(_, s): &(crate::RawChunk, u64)| *s).sum();
            if !self.can_grow_pending(Kind::Vram, size, pending) {
                res = Err(Error::OutOfMemory(Kind::Vram));
                break;
            }
            match unsafe { os::make_native_chunk(self, size, crate::budget::Account::Chunk(Kind::Vram)) } {
                Ok(raw) => raws.push((raw, size)),
                Err(e) => {
                    res = Err(e);
                    break;
                }
            }
            off += size;
        }
        if res.is_ok() && os::is_committed_private(addr, len) {
            res = unsafe { os::decommit_private(addr, len) };
        }
        let mut st = self.lock_state();
        self.unclaim(&mut st, claim);
        if let Err(e) = res {
            drop(st);
            for (raw, _) in raws {
                unsafe { self.free_raw_chunk(raw) };
            }
            return Err(e);
        }
        let mut extents = Vec::new();
        let mut off = 0;
        for (raw, size) in raws {
            let chunk = self.enter_chunk(&mut st, Kind::Vram, size, true, raw);
            st.chunks.get_mut(&chunk).unwrap().free.alloc(size, PAGE).unwrap();
            self.used[Kind::Vram.index()].fetch_add(size, Relaxed);
            extents.push(crate::ExtentState { block_off: off, len: size, chunk, chunk_off: 0 });
            off += size;
        }
        st.blocks.insert(id, BlockState { kind: Kind::Vram, extents: Vec::new(), mappings: BTreeSet::new() });
        let mut out = Vec::new();
        for x in &extents {
            let t = (addr + x.block_off as usize) as u64;
            self.insert_mapping(&mut st, t as usize, x.len, id, x.chunk, 0, true, false, false)?;
            let c = &st.chunks[&x.chunk];
            let w = st.windows[&(t >> WIN_SHIFT)];
            out.push(Extent { block_offset: x.block_off, len: x.len, memory: c.memory, memory_offset: 0, buffer: w.buffer, buffer_offset: t & (WIN_SIZE - 1), device_address: w.da + (t & (WIN_SIZE - 1)) });
        }
        st.blocks.get_mut(&id).unwrap().extents = extents;
        st.stats.gpu_only_commits += 1;
        st.stats.gpu_only_bytes += len;
        Ok(Block { id, kind: Kind::Vram, requested: Kind::Vram, addr, len, extents: out })
    }

    /// `[offset, offset + len)` of a GPU-only block shown for the GPU alone at `at` too: the same VRAM
    /// pages bound at a second title address (an alias; no CPU view, as at the first).
    pub fn view_gpu_only(&self, block: &Block, offset: u64, len: u64, at: usize) -> Result<()> {
        let _send = self.send_after();
        Self::check_range(at, len)?;
        if offset % PAGE != 0 || offset.checked_add(len).map_or(true, |e| e > block.len) {
            return Err(Error::Invalid("view outside block / unaligned offset"));
        }
        let st = self.lock_state();
        let mut st = self.wait_for(st, |st| st.range_free(at, at + len as usize));
        let Some(bs) = st.blocks.get(&block.id) else { return Err(Error::UnknownBlock) };
        let mut pieces = vec![];
        for x in &bs.extents {
            let lo = offset.max(x.block_off);
            let hi = (offset + len).min(x.block_off + x.len);
            if lo >= hi {
                continue;
            }
            let h = st.chunks[&x.chunk].handle.clone();
            if !h.is_native() {
                return Err(Error::Invalid("view_gpu_only of memory that is not GPU-only"));
            }
            pieces.push((at + (lo - offset) as usize, hi - lo, x.chunk, x.chunk_off + (lo - x.block_off), h));
        }
        let claim = st.claim(vec![(at, at + len as usize)], pieces.iter().map(|p| p.2).collect());
        drop(st);
        self.map_pieces(block.id, &pieces, claim, false, false)
    }

    /// Whether every page of `[cpu, cpu + len)` is GPU-only title memory in native VRAM.
    pub fn is_native(&self, cpu: usize, len: u64) -> bool {
        let st = self.lock_state();
        let end = cpu + len.max(1) as usize;
        let mut at = cpu;
        while at < end {
            let Some((&s, m)) = st.maps.range(..=at).next_back().filter(|(&s, m)| at < s + m.len as usize) else { return false };
            if !st.chunks.get(&m.chunk).is_some_and(|c| c.handle.is_native()) {
                return false;
            }
            at = s + m.len as usize;
        }
        true
    }

    /// Our own write (an emulated GPU or DMA write: DirectStorage destinations) into GPU-only title
    /// memory, through the VRAM's mapping at the driver's address (BAR). Err: not GPU-only memory,
    /// not in one mapping, or the VRAM has no host-visible mapping (no BAR type).
    pub fn write_native(&self, at: usize, data: &[u8]) -> Result<()> {
        let st = self.lock_state();
        let Some((&s, m)) = st.maps.range(..=at).next_back().filter(|(&s, m)| at < s + m.len as usize) else { return Err(Error::Invalid("not mapped")) };
        if at + data.len() > s + m.len as usize {
            return Err(Error::Invalid("write past one mapping"));
        }
        let Some(c) = st.chunks.get(&m.chunk) else { return Err(Error::UnknownBlock) };
        let os::OsHandle::Native { ptr, len } = &c.handle else { return Err(Error::Invalid("not GPU-only memory")) };
        let off = m.chunk_off + (at - s) as u64;
        if ptr.is_null() || off + data.len() as u64 > *len {
            return Err(Error::Invalid("GPU-only memory without a host-visible mapping"));
        }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(off as usize), data.len()) };
        Ok(())
    }
}
