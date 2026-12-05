//! Buffers suballocated from large blocks: one `vkAllocateMemory` (and one `VkBuffer`) per block,
//! not per object. The AMD Windows driver allows a few thousand live allocations
//! (`maxMemoryAllocationCount`); hardware RT made one per acceleration structure and per lease and
//! ran out (vk130: 104,495 builds dropped on "device memory allocation has failed" with 9,662
//! structures). The free ranges are umem's [`umem::freelist::FreeList`] (one implementation).
//!
//! A [`Sub`] is a range of a block: its `buf` is the block's buffer and every use passes `offset`
//! (or uses `addr`/`ptr`, already offset). Freed ranges go back at once: the caller frees a range
//! only after the GPU work using it completed (CONTRACTS.md C4; hwrt frees at retire).
use crate::dev::{Buf, Dev};
use ash::vk;
use umem::freelist::FreeList;

/// A range of a block.
#[derive(Clone, Copy, Debug)]
pub struct Sub {
    pub buf: vk::Buffer,
    pub offset: u64,
    pub size: u64,
    /// Device address of the range (block address + offset).
    pub addr: u64,
    /// Host pointer to the range (host heaps), null otherwise.
    pub ptr: *mut u8,
    block: u32,
}

// SAFETY: `ptr` is into a mapping kept for the block's life; accesses are ordered by the timeline.
unsafe impl Send for Sub {}
unsafe impl Sync for Sub {}

struct Block {
    buf: Buf,
    free: FreeList,
    used: u64,
}

/// A heap of one usage and one memory kind (device local, or host visible and mapped).
pub struct BufHeap {
    /// The budget account of its blocks.
    account: umem::budget::Account,
    usage: vk::BufferUsageFlags,
    host: bool,
    block: u64,
    blocks: Vec<Option<Block>>,
}

impl BufHeap {
    /// `block`: bytes of a block; an object larger than half a block gets a block of its own size.
    pub fn new(account: umem::budget::Account, usage: vk::BufferUsageFlags, host: bool, block: u64) -> BufHeap {
        BufHeap { account, usage, host, block, blocks: vec![] }
    }

    /// A range of `size` bytes aligned to `align` (a power of two).
    pub fn alloc(&mut self, d: &Dev, size: u64, align: u64) -> Result<Sub, String> {
        let size = size.max(1).next_multiple_of(align.max(1));
        if size <= self.block / 2 {
            for (i, b) in self.blocks.iter_mut().enumerate() {
                let Some(b) = b else { continue };
                if let Some(off) = b.free.alloc(size, align) {
                    b.used += size;
                    return Ok(sub(&b.buf, i as u32, off, size));
                }
            }
        }
        let cap = if size <= self.block / 2 { self.block } else { size.next_multiple_of(align) };
        let buf = d.buffer(self.account, cap, self.usage, self.host)?;
        let mut free = FreeList::new(cap);
        let off = free.alloc(size, align).ok_or("bufheap: a fresh block does not hold the range")?;
        let b = Block { buf, free, used: size };
        let i = match self.blocks.iter().position(Option::is_none) {
            Some(i) => {
                self.blocks[i] = Some(b);
                i
            }
            None => {
                self.blocks.push(Some(b));
                self.blocks.len() - 1
            }
        };
        Ok(sub(&self.blocks[i].as_ref().unwrap().buf, i as u32, off, size))
    }

    /// Gives `s` back (the GPU no longer uses it).
    pub fn free(&mut self, s: Sub) {
        if let Some(Some(b)) = self.blocks.get_mut(s.block as usize) {
            b.free.free(s.offset, s.size);
            b.used -= s.size;
        }
    }

    /// Frees empty blocks beyond `keep` empty ones (memory back to the driver).
    pub fn trim(&mut self, d: &Dev, keep: usize) {
        let mut kept = 0;
        for slot in self.blocks.iter_mut() {
            if slot.as_ref().is_some_and(|b| b.used == 0) {
                if kept < keep {
                    kept += 1;
                } else if let Some(b) = slot.take() {
                    d.free_buf(b.buf);
                }
            }
        }
    }

    /// Free bytes in partly used blocks (the budget's fragmentation report).
    pub fn fragments(&self) -> umem::budget::Fragments {
        let mut f = umem::budget::Fragments::default();
        for b in self.blocks.iter().flatten() {
            f.add_unit(b.buf.size, b.buf.size - b.used);
        }
        f
    }

    pub fn account(&self) -> umem::budget::Account { self.account }

    /// (blocks, bytes held, bytes in use).
    pub fn usage(&self) -> (usize, u64, u64) {
        let live = self.blocks.iter().flatten();
        (live.clone().count(), live.clone().map(|b| b.buf.size).sum(), live.map(|b| b.used).sum())
    }

    /// Every block back to the driver (the device is idle).
    pub fn destroy(&mut self, d: &Dev) {
        for b in self.blocks.drain(..).flatten() {
            d.free_buf(b.buf);
        }
    }
}

fn sub(b: &Buf, block: u32, off: u64, size: u64) -> Sub {
    let ptr = if b.ptr.is_null() { std::ptr::null_mut() } else { unsafe { b.ptr.add(off as usize) } };
    Sub { buf: b.buf, offset: off, size, addr: b.addr + off, ptr, block }
}
