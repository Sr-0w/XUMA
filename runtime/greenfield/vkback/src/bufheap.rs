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
    /// A block given by the renderer from the image arena (closure E2): its memory is the arena's
    /// piece, given back to the arena (`trim`/`destroy` return it), never freed here.
    piece: Option<crate::arena::Piece>,
}

/// A heap of one usage and one memory kind (device local, or host visible and mapped).
pub struct BufHeap {
    /// The budget account of its blocks.
    account: umem::budget::Account,
    usage: vk::BufferUsageFlags,
    host: bool,
    block: u64,
    blocks: Vec<Option<Block>>,
    /// Whether `alloc` may make a block of memory of its own when none has room. False for a heap
    /// whose blocks are arena pieces given by its owner ahead of the allocation (the RT structure
    /// store: `VulkanBackend::hwrt_provision_for`, through the budget's reclaimer): memory of its
    /// own would pass the budget's limit without the reclaimer (vk239: a compacted structure of
    /// 20.4 MiB above the 16 MiB blocks, rule-32 overruns at the VRAM limit).
    grows: bool,
}

/// `BufHeap::alloc` of a heap that does not grow found no room: the owner provisions and asks again.
pub const NO_ROOM: &str = "bufheap: no block has room (the owner provisions first)";

impl BufHeap {
    /// `block`: bytes of a block; an object larger than half a block gets a block of its own size.
    pub fn new(account: umem::budget::Account, usage: vk::BufferUsageFlags, host: bool, block: u64) -> BufHeap {
        BufHeap { account, usage, host, block, blocks: vec![], grows: true }
    }

    /// A heap that holds only the blocks its owner gives it (`add_piece`), never memory of its own.
    pub fn provisioned(mut self) -> BufHeap {
        self.grows = false;
        self
    }

    /// A range of `size` bytes aligned to `align` (a power of two).
    pub fn alloc(&mut self, d: &Dev, size: u64, align: u64) -> Result<Sub, String> {
        let size = size.max(1).next_multiple_of(align.max(1));
        // Any block with room, whatever the size (a block made for one large object, from an arena
        // piece of its size, holds it).
        for (i, b) in self.blocks.iter_mut().enumerate() {
            let Some(b) = b else { continue };
            if b.free.largest() < size {
                continue;
            }
            if let Some(off) = b.free.alloc(size, align) {
                b.used += size;
                return Ok(sub(&b.buf, i as u32, off, size));
            }
        }
        if !self.grows {
            return Err(NO_ROOM.to_string());
        }
        let cap = if size <= self.block / 2 { self.block } else { size.next_multiple_of(align) };
        let buf = d.buffer(self.account, cap, self.usage, self.host)?;
        let mut free = FreeList::new(cap);
        let off = free.alloc(size, align).ok_or("bufheap: a fresh block does not hold the range")?;
        let b = Block { buf, free, used: size, piece: None };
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

    /// The longest free range of any block (closure E2: the renderer keeps it at least a block).
    pub fn largest_free(&self) -> u64 {
        self.blocks.iter().flatten().map(|b| b.free.largest()).max().unwrap_or(0)
    }

    /// Bytes of a block.
    pub fn block_size(&self) -> u64 {
        self.block
    }

    pub fn usage_flags(&self) -> vk::BufferUsageFlags {
        self.usage
    }

    pub fn is_host(&self) -> bool {
        self.host
    }

    /// A block the renderer made from an arena piece (`buf` bound at the piece; `buf.mem` null).
    pub fn add_block(&mut self, buf: Buf, piece: crate::arena::Piece) {
        let b = Block { free: FreeList::new(buf.size), buf, used: 0, piece: Some(piece) };
        match self.blocks.iter().position(Option::is_none) {
            Some(i) => self.blocks[i] = Some(b),
            None => self.blocks.push(Some(b)),
        }
    }

    /// Gives `s` back (the GPU no longer uses it).
    pub fn free(&mut self, s: Sub) {
        if let Some(Some(b)) = self.blocks.get_mut(s.block as usize) {
            b.free.free(s.offset, s.size);
            b.used -= s.size;
        }
    }

    /// Frees empty blocks beyond `keep` empty ones (memory back to the driver; arena pieces back to
    /// the caller, to destroy their buffer and give the piece to the arena).
    pub fn trim(&mut self, d: &Dev, keep: usize) -> Vec<(vk::Buffer, crate::arena::Piece)> {
        let mut kept = 0;
        let mut pieces = vec![];
        for slot in self.blocks.iter_mut() {
            if slot.as_ref().is_some_and(|b| b.used == 0) {
                if kept < keep {
                    kept += 1;
                } else if let Some(b) = slot.take() {
                    match b.piece {
                        Some(p) => pieces.push((b.buf.buf, p)),
                        None => d.free_buf(b.buf),
                    }
                }
            }
        }
        pieces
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

    /// Every block back to the driver (the device is idle); arena pieces returned as `trim` does.
    pub fn destroy(&mut self, d: &Dev) -> Vec<(vk::Buffer, crate::arena::Piece)> {
        let mut pieces = vec![];
        for b in self.blocks.drain(..).flatten() {
            match b.piece {
                Some(p) => pieces.push((b.buf.buf, p)),
                None => d.free_buf(b.buf),
            }
        }
        pieces
    }
}

fn sub(b: &Buf, block: u32, off: u64, size: u64) -> Sub {
    let ptr = if b.ptr.is_null() { std::ptr::null_mut() } else { unsafe { b.ptr.add(off as usize) } };
    Sub { buf: b.buf, offset: off, size, addr: b.addr + off, ptr, block }
}
