//! Rings of memory chunks for transient GPU data (generated command streams, RT build inputs and
//! scratch): a worker or the front owns its rings (no lock); a chunk is reused once the timeline
//! passed the last submission that used it.

use ash::vk;

use crate::gpu::{Buffer, Gpu, Place};

/// A ring of chunks of one kind of memory, reused by timeline value.
pub(crate) struct Ring {
    account: &'static str,
    usage: vk::BufferUsageFlags,
    extra: vk::BufferUsageFlags2KHR,
    place: Place,
    chunk: u64,
    /// Chunks with the timeline value of the last work that used them.
    chunks: Vec<(Buffer, u64)>,
    cur: usize,
    used: u64,
}

impl Ring {
    pub(crate) fn new(account: &'static str, usage: vk::BufferUsageFlags, extra: vk::BufferUsageFlags2KHR, place: Place, chunk: u64) -> Ring {
        Ring { account, usage, extra, place, chunk, chunks: Vec::new(), cur: usize::MAX, used: 0 }
    }

    /// `size` bytes aligned to `align`, in a memory type of `type_bits`, for work of timeline
    /// value `value`, the GPU having done `done`: (chunk, offset).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alloc(&mut self, g: &Gpu, size: u64, align: u64, type_bits: u32, value: u64, done: u64) -> Result<(usize, u64), String> {
        let align = align.max(16);
        let fits = |b: &Buffer| type_bits & (1 << b.ty) != 0;
        if self.cur != usize::MAX && fits(&self.chunks[self.cur].0) {
            let at = self.used.next_multiple_of(align);
            if at + size <= self.chunks[self.cur].0.size {
                self.used = at + size;
                self.chunks[self.cur].1 = value;
                return Ok((self.cur, at));
            }
        }
        let need = size.max(self.chunk);
        let reuse = (0..self.chunks.len()).find(|&i| i != self.cur && self.chunks[i].1 <= done && self.chunks[i].0.size >= need && fits(&self.chunks[i].0));
        let i = match reuse {
            Some(i) => i,
            None => {
                let b = g.buffer_with(umem::budget::Account::Other(self.account), need, self.usage, self.extra, self.place, type_bits)?;
                self.chunks.push((b, 0));
                self.chunks.len() - 1
            }
        };
        // A chunk's base is aligned far past any requirement (a whole allocation).
        self.cur = i;
        self.used = size;
        self.chunks[i].1 = value;
        Ok((i, 0))
    }

    /// [`Ring::alloc`] for work the round needs, under the budget authority (the RT rings): a new
    /// chunk goes to its place within the limit, then there after the reclaimer made room, then to
    /// the PC's memory, else the allocation is refused; never past the limit
    /// (`rt::place_chunk`). Only rings of plain usages and any memory type take this path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn alloc_within(&mut self, sp: &mut crate::rt::Space<'_>, size: u64, align: u64, type_bits: u32, value: u64, done: u64) -> Result<(usize, u64), String> {
        debug_assert!(self.extra.is_empty() && type_bits == u32::MAX, "a ring under the budget takes plain usages, any memory type");
        let align = align.max(16);
        if self.cur != usize::MAX {
            let at = self.used.next_multiple_of(align);
            if at + size <= self.chunks[self.cur].0.size {
                self.used = at + size;
                self.chunks[self.cur].1 = value;
                return Ok((self.cur, at));
            }
        }
        let need = size.max(self.chunk);
        // An idle whole chunk first, then an idle chunk made for one request under pressure that
        // holds this one (such chunks are never given back: reusing them keeps their count to
        // the pressure's worst moment; no chunk is removed, the round's leases name them by index).
        let idle = |i: usize, n: u64| i != self.cur && self.chunks[i].1 <= done && self.chunks[i].0.size >= n;
        let reuse = (0..self.chunks.len()).find(|&i| idle(i, need)).or_else(|| (0..self.chunks.len()).find(|&i| idle(i, size)));
        let i = match reuse {
            Some(i) => i,
            None => {
                // (The RT rings: build inputs, scratch, jobs and instance tables, charged as such.)
                let (g, account, usage, place) = (sp.g, umem::budget::Account::RtScratch, self.usage, self.place);
                let room = &mut *sp.room;
                let why = std::cell::RefCell::new(String::new());
                // A whole chunk first, then the request alone when no place holds a chunk
                // (`rt::chunk_sizes`).
                let (b, _, _) = crate::rt::place_sized(size, need, |n| {
                    crate::rt::place_chunk(
                        || g.buffer_within(account, n, usage, place).map_err(|e| why.borrow_mut().push_str(&format!("{n} B: {e}; "))).ok().flatten(),
                        || room(umem::Kind::Vram, n),
                        || g.buffer_within(account, n, usage, Place::Host).map_err(|e| why.borrow_mut().push_str(&format!("{n} B in the PC's memory: {e}; "))).ok().flatten(),
                    )
                })
                .ok_or_else(|| format!("{}: {size} B: no room on the card after the reclaimer, none in the PC's memory {}", self.account, why.borrow()))?;
                self.chunks.push((b, 0));
                self.chunks.len() - 1
            }
        };
        self.cur = i;
        self.used = size;
        self.chunks[i].1 = value;
        Ok((i, 0))
    }

    pub(crate) fn buffer(&self, i: usize) -> &Buffer {
        &self.chunks[i].0
    }
}

