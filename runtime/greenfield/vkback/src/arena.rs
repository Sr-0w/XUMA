//! Image memory suballocated from large device-local blocks: one `vkAllocateMemory` per block,
//! not per image. The title places thousands of textures anew a second during the intro, and an
//! allocation each was most of an image's creation (tex-r10).
use ash::vk;
use std::collections::BTreeMap;

/// Size of one block; images larger than a quarter of it get memory of their own. 256 MiB;
/// `VKB_ARENA_BLOCK_MB` sets it (stress toggle, owner devlost-3: small blocks make many fresh
/// allocations mid-world, the moment the 2026-11-27 device losses followed (devlost-3.md); removed
/// once six stressed runs of the fresh-block rule ran clean and it merged).
/// The flags of an arena block's memory: device addresses (closure E2: buffers with device
/// addresses, RT structures and scratch, are bound inside blocks beside images).
fn block_flags() -> vk::MemoryAllocateFlagsInfo<'static> {
    vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS)
}

pub fn block() -> u64 {
    static B: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *B.get_or_init(|| crate::envc!("VKB_ARENA_BLOCK_MB").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&m| m >= 4).unwrap_or(256) << 20)
}

/// What a block's pieces hold (E3 S3, pass-a-reassessment.md R2): pieces of one lifetime and size
/// together, so that a hole serves the next piece of its class and a block empties whole. vk207
/// (S0): every block made past the limit was a 64 MiB RT heap block asked while the arena's blocks
/// held ~2 GB free whose largest range was 52 MiB, cut by texture copies of every size and age.
/// A block is of the class of the piece that first took it; once empty it is anyone's again.
///
/// Classes are a preference, not a wall (vk208): with copies kept out of RT blocks and RT pieces
/// kept out of copy blocks, overruns went from 10 to 52, all RT heap blocks: copy blocks never
/// empty whole (each holds copies slots show) and their holes (1.7 GB, at most 53 MiB long) served
/// nobody else. A piece goes in its class's blocks, else an empty block, else any block's free range
/// long enough for it (a real contiguous range, aligned), and only then a new block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    /// Hardware-RT heap blocks (structures, scratch: `arena::block() / 4` each, given back whole).
    Rt,
    /// Images the GPU writes (render targets, depth, unordered access): made with the title's
    /// placed resources, kept while it uses them, never evicted.
    Written,
    /// Copies of title textures (conversions): short-lived, evicted least recently used first.
    Copy,
}

impl Class {
    pub const ALL: [Class; 3] = [Class::Rt, Class::Written, Class::Copy];

    pub fn name(self) -> &'static str {
        match self {
            Class::Rt => "RT heap blocks",
            Class::Written => "GPU-written images",
            Class::Copy => "texture copies",
        }
    }
}

struct Block {
    memory: vk::DeviceMemory,
    ty: u32,
    /// The class of its pieces (meaningless while it is empty).
    class: Class,
    /// Free ranges: offset -> length.
    free: BTreeMap<u64, u64>,
    /// The same ranges' lengths, counted: the largest free range without a scan.
    sizes: BTreeMap<u64, u32>,
    /// The free ranges' bytes, kept as pieces are taken and given back: a block's use without a
    /// scan of its ranges (the budget's reserve asked it for every candidate image at every
    /// present, summing thousands of ranges each time: 35 ms a frame at the boat, vk260).
    free_bytes: u64,
    /// Pieces taken from it and not given back (`Arena::block_pieces`).
    pieces: u32,
}

impl Block {
    fn largest(&self) -> u64 {
        self.sizes.last_key_value().map_or(0, |(&l, _)| l)
    }

    fn live(&self) -> bool {
        self.memory != vk::DeviceMemory::null()
    }

    fn empty(&self) -> bool {
        self.live() && self.free.get(&0) == Some(&block())
    }
}

/// Free range lengths counted per block (`Block::sizes`): every image's memory asked for the largest free
/// range of every block (`Arena::alloc`'s "next block" check) by scanning all their free ranges, and the
/// first fit scanned blocks that could not hold it: 13 us of an image's 44 us in stream-in runs,
/// ~800 ms per 45 s on the renderer (image-create m1). Now each block counts its free ranges by
/// length (largest in O(log n)) and the first fit skips blocks whose largest range is too short. The
/// placement is the same first fit by address (boxon-gpu-vk pool.rs `Ranges::take`). It was the A/B switch
/// `VKB_ARENA_SIZES`, removed in the merge (rule 28; image-create ABBA: arena + bind 180-222 against
/// 927-970 ms per 45 s of stream-in, learnings image-create.md).

/// Free ranges by offset and their lengths counted (`Block::sizes`), kept together.
fn size_add(sizes: &mut Option<&mut BTreeMap<u64, u32>>, len: u64) {
    if let Some(sizes) = sizes {
        *sizes.entry(len).or_insert(0) += 1;
    }
}

fn size_sub(sizes: &mut Option<&mut BTreeMap<u64, u32>>, len: u64) {
    let Some(sizes) = sizes else { return };
    if let Some(n) = sizes.get_mut(&len) {
        *n -= 1;
        if *n == 0 {
            sizes.remove(&len);
        }
    }
}

#[derive(Default)]
pub struct Arena {
    blocks: Vec<Block>,
    /// The thread that makes blocks ahead ([`Maker`]), started at the first block asked for ahead.
    maker: Option<Maker>,
    /// Memory types of blocks asked of the maker and not taken yet.
    pending: Vec<u32>,
    /// Last time a block of each memory type was allocated or adopted (for burst 2-spare pre-warming).
    last_new_block: std::collections::HashMap<u32, std::time::Instant>,
    /// Pieces given back since the start (`frees`).
    frees: u64,
}

/// Blocks made ahead on thread `vkback-arena` (2026-11-29): a 256 MiB vkAllocateMemory took
/// the renderer ~57 ms in GTT (the kernel clears the pages on the CPU; b2-b1: 514 ms in 9 slow frames of
/// stream-in, "img:    of which a new arena block in GTT"), and the spare block was
/// made on the renderer inside the image creation that asked for it. Now the spare is asked of this
/// thread and taken (`adopt`) at a later `alloc`. Mirror:
/// boxon-gpu-vk pool.rs grows its 64 MiB blocks inline in `Ranges::take`'s caller (no thread); vkd3d-proton
/// allocates heaps at the application's CreateHeap, which the title calls off its render thread. Making
/// them ahead off the renderer is the console-like order (the title's memory exists before a descriptor
/// names it).
struct Maker {
    ask: std::sync::mpsc::Sender<u32>,
    made: std::sync::mpsc::Receiver<(u32, Option<vk::DeviceMemory>)>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Maker {
    fn start(dev: &ash::Device) -> Option<Maker> {
        let (ask, asked) = std::sync::mpsc::channel::<u32>();
        let (done, made) = std::sync::mpsc::channel();
        let dev = dev.clone();
        let thread = std::thread::Builder::new()
            .name("vkback-arena".into())
            .spawn(move || {
                for ty in asked {
                    let _tag = umem::memreport::tag("vkback arena block");
                    // A block ahead: no work needs it yet, so it is made only within the limit
                    // as the books read it now (`allocate_memory_within`); over it, none is made
                    // and the image that needs memory takes the reclaimer's path at its `alloc`.
                    let mut flags = block_flags();
                    let m = umem::budget::allocate_memory_within(&dev, &vk::MemoryAllocateInfo::default().allocation_size(block()).memory_type_index(ty).push_next(&mut flags), umem::budget::Account::TextureCopy).ok().flatten();
                    if done.send((ty, m)).is_err() {
                        if let Some(m) = m {
                            umem::budget::free_memory(&dev, m);
                        }
                        return;
                    }
                }
            })
            .ok()?;
        Some(Maker { ask, made, thread: Some(thread) })
    }
}

impl Arena {
    /// Blocks held and bytes free in them (diagnostics).
    pub fn usage(&self) -> (usize, u64) {
        (self.blocks(), self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null()).map(|b| b.free_bytes).sum())
    }

    /// Free bytes in partly used blocks (the budget's fragmentation report).
    pub fn fragments(&self) -> umem::budget::Fragments {
        let mut f = umem::budget::Fragments::default();
        for b in self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null()) {
            f.add_unit(block(), b.free_bytes);
        }
        f
    }

    /// The longest free range among the blocks whose memory type `keep` takes (E3 S0).
    pub fn largest_where(&self, keep: impl Fn(u32) -> bool) -> u64 {
        self.blocks.iter().filter(|b| b.live() && keep(b.ty)).map(Block::largest).max().unwrap_or(0)
    }

    /// The free bytes a piece of `class` can take among the blocks whose memory type `keep` takes:
    /// its class's blocks and the empty ones (`None`: every block's).
    pub fn free_where(&self, class: Option<Class>, keep: impl Fn(u32) -> bool) -> u64 {
        self.blocks.iter().filter(|b| b.live() && keep(b.ty) && class.is_none_or(|c| b.class == c || b.empty())).map(|b| b.free_bytes).sum()
    }

    /// Per class, the blocks that hold its pieces, their free bytes and their longest free range
    /// (the census, E3 S3), then the empty blocks: `(class or None for empty, blocks, free, largest)`.
    pub fn by_class(&self) -> Vec<(Option<Class>, usize, u64, u64)> {
        let mut out: Vec<(Option<Class>, usize, u64, u64)> = Class::ALL.iter().map(|&c| (Some(c), 0, 0, 0)).collect();
        out.push((None, 0, 0, 0));
        for b in self.blocks.iter().filter(|b| b.live()) {
            let i = if b.empty() { Class::ALL.len() } else { Class::ALL.iter().position(|&c| c == b.class).unwrap_or(0) };
            let e = &mut out[i];
            e.1 += 1;
            e.2 += b.free_bytes;
            e.3 = e.3.max(b.largest());
        }
        out
    }

    /// Blocks with nothing in them, and the largest free range of any block (diagnostics: what
    /// freeing empty blocks would give back, and how fragmented the free bytes are).
    /// The cheapest room of `size` at `align` among the live blocks of memory type `ty`, made by
    /// evicting the pieces `evictable` lists (block -> offset -> length): `(block, bytes evicted,
    /// offsets)` (`cheapest_window`).
    pub fn cheapest_room(&self, ty: u32, size: u64, align: u64, evictable: &std::collections::HashMap<usize, BTreeMap<u64, u64>>) -> Option<(usize, u64, Vec<u64>)> {
        let none = BTreeMap::new();
        self.blocks.iter().enumerate().filter(|(_, b)| b.live() && b.ty == ty).filter_map(|(i, b)| cheapest_window(&b.free, evictable.get(&i).unwrap_or(&none), block(), size, align).map(|(c, o)| (i, c, o))).min_by_key(|w| w.1)
    }

    pub fn empty_and_largest(&self) -> (usize, u64) {
        let empty = self.blocks.iter().filter(|b| b.empty()).count();
        let largest = self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null()).flat_map(|b| b.free.values().copied()).max().unwrap_or(0);
        (empty, largest)
    }
}

/// Where an image's memory came from: (block, offset, length).
pub type Piece = (usize, u64, u64);

/// The cheapest room of `size` bytes at `align` in one block of `len` bytes made by evicting
/// pieces: `free` the block's free ranges, `evictable` the pieces that may go (offset -> length).
/// Anything else in the block (pieces in use, RT heap blocks, pieces retired and not freed yet)
/// stays. Among the runs of free ranges and evictable pieces with nothing that stays between
/// them, the window whose evicted bytes are fewest. `(bytes evicted, offsets of the pieces)`;
/// None when no window is long enough.
pub fn cheapest_window(free: &BTreeMap<u64, u64>, evictable: &BTreeMap<u64, u64>, len: u64, size: u64, align: u64) -> Option<(u64, Vec<u64>)> {
    // Segments by offset: (start, end, cost) (cost 0: free).
    let mut seg: Vec<(u64, u64, u64)> = free.iter().map(|(&o, &l)| (o, o + l, 0)).chain(evictable.iter().map(|(&o, &l)| (o, o + l, l))).filter(|s| s.1 <= len && s.0 < s.1).collect();
    seg.sort_unstable();
    let align = align.max(1);
    let mut best: Option<(u64, usize, usize)> = None;
    let (mut i, mut cost) = (0usize, 0u64);
    for j in 0..seg.len() {
        // A gap before `j` (something that stays): the window restarts at `j`.
        if j > 0 && seg[j].0 != seg[j - 1].1 {
            i = j;
            cost = 0;
        }
        cost += seg[j].2;
        // Shrink from the left while the window without its first segment still holds `size`.
        while i < j && seg[j].1.saturating_sub(seg[i + 1].0.next_multiple_of(align)) >= size {
            cost -= seg[i].2;
            i += 1;
        }
        let start = seg[i].0.next_multiple_of(align);
        if seg[j].1 >= start && seg[j].1 - start >= size && best.is_none_or(|b| cost < b.0) {
            best = Some((cost, i, j));
        }
    }
    let (cost, i, j) = best?;
    Some((cost, seg[i..=j].iter().filter(|s| s.2 > 0).map(|s| s.0).collect()))
}

/// What `Arena::alloc` found.
pub enum Got {
    /// (memory, offset, piece).
    Piece(vk::DeviceMemory, u64, Piece),
    /// Too large for a block, or no block could be had: memory of its own.
    Own,
    /// No block has room and a new one may not be made (`grow` false: it would pass the budget):
    /// the caller makes room (`VulkanBackend::reclaim`) and asks again.
    Full,
}

/// First fit in `free` for `size` bytes at `align`; the offset, taken out of `free` (and its length
/// out of `sizes`, the remainders' in).
pub fn take(free: &mut BTreeMap<u64, u64>, size: u64, align: u64) -> Option<u64> {
    take_counted(free, &mut None, size, align)
}

/// `take`, with the lengths counted in `sizes` (`Block::sizes`) when given.
pub fn take_counted(free: &mut BTreeMap<u64, u64>, sizes: &mut Option<&mut BTreeMap<u64, u32>>, size: u64, align: u64) -> Option<u64> {
    let align = align.max(1);
    let (start, len, at) = free.iter().find_map(|(&s, &l)| {
        let at = s.next_multiple_of(align);
        (at + size <= s + l).then_some((s, l, at))
    })?;
    free.remove(&start);
    size_sub(sizes, len);
    if at > start {
        free.insert(start, at - start);
        size_add(sizes, at - start);
    }
    if at + size < start + len {
        free.insert(at + size, start + len - at - size);
        size_add(sizes, start + len - at - size);
    }
    Some(at)
}

/// Gives `[off, off + size)` back to `free`, joined with its neighbours (`sizes` kept with it).
pub fn give(free: &mut BTreeMap<u64, u64>, off: u64, size: u64) {
    give_counted(free, &mut None, off, size)
}

/// `give`, with the lengths counted in `sizes` when given.
pub fn give_counted(free: &mut BTreeMap<u64, u64>, sizes: &mut Option<&mut BTreeMap<u64, u32>>, off: u64, size: u64) {
    let (mut s, mut l) = (off, size);
    if let Some((&ps, &pl)) = free.range(..s).next_back() {
        if ps + pl == s {
            free.remove(&ps);
            size_sub(sizes, pl);
            (s, l) = (ps, pl + l);
        }
    }
    if let Some(nl) = free.remove(&(off + size)) {
        size_sub(sizes, nl);
        l += nl;
    }
    free.insert(s, l);
    size_add(sizes, l);
}

impl Arena {
    /// Memory for `req` (memory type `ty`), from a block with room, else a new block.
    ///
    /// Until 2026-12-06 a block's memory was handed out only once the GPU had passed a submission
    /// made after its allocation (`Block::ready`, `Got::Wait`: a wait on the renderer). The reason:
    /// a fresh vkAllocateMemory is mapped in the GPU's page tables by an asynchronous kernel job,
    /// only command buffers submitted after it are ordered behind it, and work submitted before
    /// read the descriptor buffer in place, so it could reach an image made in the new block at
    /// once (devlost3/bt1, devlost-3.md). Slots now change only with a submission's slot update
    /// (slotstore.rs): the first work that can reach an image is submitted after the image, its
    /// memory and its block were made. The rule and its wait are gone with the in-place writes.
    ///
    /// `grow`: a new block may be made (it stays within the budget, or the caller found nothing
    /// to evict and the image is needed: the books then say the overrun aloud). `ahead`: the next
    /// block may be asked of the maker (made only within the limit when it is made:
    /// `budget::allocate_memory_within`).
    ///
    /// `class` (E3 S3): the piece goes into a block of its class, else into an empty block (which
    /// takes the class), else into another class's block with a range long enough, else a new block.
    pub fn alloc(&mut self, dev: &ash::Device, ty: u32, class: Class, req: vk::MemoryRequirements, grow: bool, forced: bool, ahead: bool) -> Got {
        if req.size > block() / 4 {
            return Got::Own;
        }
        let fit = |a: &mut Arena| a.fit(ty, class, req);
        let mut got = fit(self);
        if got.is_none() {
            // The block asked ahead, if any (waited for rather than a second one made here), else a new one.
            if !(self.pending.contains(&ty) && self.adopt(Some(ty))) {
                if !grow {
                    return Got::Full;
                }
                // A block not forced is made only within the limit, checked as it is made (the
                // caller's check came earlier, and the maker may have taken the room since: vk332
                // passed the limit with the reclaimer never called); refused, the caller reclaims.
                match self.new_block(dev, ty, forced) {
                    Some(true) => {}
                    Some(false) => return Got::Full,
                    None => return Got::Own,
                }
            }
            got = fit(self);
        }
        let Some((m, off, piece)) = got else { return Got::Own };
        // The next block(s), asked of the maker while this one still has room. During an active
        // burst (a block allocated/adopted for `ty` within 2 s), allow up to 2 spares ahead. (A
        // spare is empty: any class takes it.)
        let room: u64 = self.blocks.iter().filter(|b| b.live() && b.ty == ty && b.class == class && !b.empty()).map(Block::largest).max().unwrap_or(0);
        let burst = self.last_new_block.get(&ty).is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(2));
        let max_spares = if burst { 2 } else { 1 };
        let empty_spares = self.blocks.iter().filter(|b| b.empty() && b.ty == ty).count();
        let pending_spares = self.pending.iter().filter(|&&t| t == ty).count();
        if ahead && room < block() * 3 / 4 && empty_spares + pending_spares < max_spares {
            if self.maker.is_none() {
                self.maker = Maker::start(dev);
            }
            match &self.maker {
                Some(mk) if mk.ask.send(ty).is_ok() => self.pending.push(ty),
                // No thread (spawn failed): made here, within the limit as the maker does.
                _ => {
                    self.new_block_ahead(dev, ty);
                }
            }
        }
        Got::Piece(m, off, piece)
    }

    /// First fit of `req` for a piece of `class` in memory type `ty`, among the blocks of that class
    /// (by address, in block order), else in the first empty block, which takes the class, else in
    /// any block with a free range long enough. No block is made here.
    fn fit(&mut self, ty: u32, class: Class, req: vk::MemoryRequirements) -> Option<(vk::DeviceMemory, u64, Piece)> {
        // (A block whose largest free range is shorter than the piece is passed: the first fit
        // would scan all its ranges for nothing.)
        let take = |i: usize, b: &mut Block| {
            let off = take_counted(&mut b.free, &mut Some(&mut b.sizes), req.size, req.alignment)?;
            b.pieces += 1;
            b.free_bytes -= req.size;
            Some((b.memory, off, (i, off, req.size)))
        };
        for (i, b) in self.blocks.iter_mut().enumerate() {
            if b.live() && b.ty == ty && b.class == class && !b.empty() && b.largest() >= req.size {
                if let Some(got) = take(i, b) {
                    return Some(got);
                }
            }
        }
        if let Some((i, b)) = self.blocks.iter_mut().enumerate().find(|(_, b)| b.empty() && b.ty == ty) {
            b.class = class;
            return take(i, b);
        }
        for (i, b) in self.blocks.iter_mut().enumerate() {
            if b.live() && b.ty == ty && b.largest() >= req.size {
                if let Some(got) = take(i, b) {
                    return Some(got);
                }
            }
        }
        None
    }

    /// Takes the blocks the maker made. With `wait_for`: blocks until that memory type's block
    /// came. Whether a block of `wait_for` was taken.
    fn adopt(&mut self, wait_for: Option<u32>) -> bool {
        let Some(mk) = &self.maker else { return false };
        let mut got = Vec::new();
        while let Ok(x) = mk.made.try_recv() {
            got.push(x);
        }
        if let Some(ty) = wait_for {
            while !got.iter().any(|g| g.0 == ty) {
                match mk.made.recv() {
                    Ok(x) => got.push(x),
                    Err(_) => break,
                }
            }
        }
        let mut found = false;
        for (ty, m) in got {
            if let Some(pos) = self.pending.iter().position(|&t| t == ty) {
                self.pending.swap_remove(pos);
            }
            if let Some(memory) = m {
                found |= Some(ty) == wait_for;
                self.push_block(memory, ty);
            }
        }
        found
    }

    /// Takes what the maker finished, without waiting (`VulkanBackend::arena_memory`, before a fit).
    pub fn take_made(&mut self) {
        if !self.pending.is_empty() {
            self.adopt(None);
        }
    }

    fn push_block(&mut self, memory: vk::DeviceMemory, ty: u32) {
        self.last_new_block.insert(ty, std::time::Instant::now());
        let mut free = BTreeMap::new();
        free.insert(0, block());
        let b = Block { memory, ty, class: Class::Copy, free, sizes: BTreeMap::from([(block(), 1)]), pieces: 0, free_bytes: block() };
        if let Some(slot) = self.blocks.iter_mut().find(|b| b.memory == vk::DeviceMemory::null()) {
            *slot = b;
        } else {
            self.blocks.push(b);
        }
    }

    /// A new block of memory type `ty`. `forced`: past the limit if need be (the caller found
    /// nothing to reclaim; the books say the overrun aloud); else only within it. Some(false):
    /// refused by the limit; None: the device refused.
    fn new_block(&mut self, dev: &ash::Device, ty: u32, forced: bool) -> Option<bool> {
        let _tag = umem::memreport::tag("vkback arena block");
        let mut flags = block_flags();
        let info = vk::MemoryAllocateInfo::default().allocation_size(block()).memory_type_index(ty).push_next(&mut flags);
        let memory = if forced {
            umem::budget::allocate_memory(dev, &info, umem::budget::Account::TextureCopy).ok()?
        } else {
            match umem::budget::allocate_memory_within(dev, &info, umem::budget::Account::TextureCopy) {
                Ok(Some(m)) => m,
                Ok(None) => return Some(false),
                Err(_) => return None,
            }
        };
        self.push_block(memory, ty);
        Some(true)
    }

    /// A block ahead of its use, made here (no maker thread): within the limit or not at all.
    fn new_block_ahead(&mut self, dev: &ash::Device, ty: u32) {
        let _tag = umem::memreport::tag("vkback arena block");
        let mut flags = block_flags();
        if let Ok(Some(memory)) = umem::budget::allocate_memory_within(dev, &vk::MemoryAllocateInfo::default().allocation_size(block()).memory_type_index(ty).push_next(&mut flags), umem::budget::Account::TextureCopy) {
            self.push_block(memory, ty);
        }
    }

    pub fn free(&mut self, p: Piece) {
        if let Some(b) = self.blocks.get_mut(p.0).filter(|b| b.memory != vk::DeviceMemory::null()) {
            give_counted(&mut b.free, &mut Some(&mut b.sizes), p.1, p.2);
            b.free_bytes += p.2;
            match b.pieces.checked_sub(1) {
                Some(n) => b.pieces = n,
                None => {
                    umem::loud::invariant("arena: a piece given back to a block that counts none taken", || format!("block {} piece at {:#x}+{:#x}", p.0, p.1, p.2));
                }
            }
            self.frees += 1;
        }
    }

    /// The pieces taken from block `block` and not given back: images' memory (freed when the
    /// timeline passed them, `retire`) and RT heap blocks. Kept as they are taken and given, so
    /// the budget's reclaimer need not count every piece of the arena to know whether a block is
    /// its candidates' alone (residency.rs `evict_for`; until 2026-12-07 it did, at every present
    /// with memory short).
    pub fn block_pieces(&self, block: usize) -> usize {
        self.blocks.get(block).filter(|b| b.live()).map_or(0, |b| b.pieces as usize)
    }

    /// Pieces given back since the start: a block may have become its candidates' alone
    /// (residency.rs `ReserveStamp`).
    pub fn frees(&self) -> u64 {
        self.frees
    }

    /// Frees excess empty blocks, keeping at most 1 per memory type (or 2 if a block of that type
    /// was allocated within the last 2 s); with `spares` false none is kept (the budget's
    /// reclaimer: memory is short). A block is empty once every image in it was freed,
    /// which the timeline decides (`retire`): nothing submitted reads it. Tombstones freed slots so
    /// existing `Piece.0` indices remain stable. Returns how many blocks were freed.
    pub fn reclaim_empty(&mut self, dev: &ash::Device, spares: bool) -> usize {
        self.reclaim_empty_with(spares, |m| umem::budget::free_memory(dev, m))
    }

    /// The memory type of block `block` and the bytes in use in it (None: no such block).
    pub fn block_use(&self, block: usize) -> Option<(u32, u64)> {
        let b = self.blocks.get(block).filter(|b| b.memory != vk::DeviceMemory::null())?;
        Some((b.ty, self::block() - b.free_bytes))
    }

    /// The class of block `block`'s pieces (None: no such block, or it is empty).
    pub fn block_class(&self, block: usize) -> Option<Class> {
        self.blocks.get(block).filter(|b| b.live() && !b.empty()).map(|b| b.class)
    }

    fn reclaim_empty_with(&mut self, spares: bool, mut free_mem: impl FnMut(vk::DeviceMemory)) -> usize {
        let mut kept: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut freed = 0usize;
        for b in &mut self.blocks {
            if !b.empty() {
                continue;
            }
            let max_keep = if !spares {
                0
            } else if self.last_new_block.get(&b.ty).is_some_and(|t| t.elapsed() < std::time::Duration::from_secs(2)) {
                2
            } else {
                1
            };
            let count = kept.entry(b.ty).or_insert(0);
            if *count < max_keep {
                *count += 1;
                continue;
            }
            let mem = std::mem::replace(&mut b.memory, vk::DeviceMemory::null());
            b.free.clear();
            b.sizes.clear();
            b.free_bytes = 0;
            free_mem(mem);
            freed += 1;
        }
        freed
    }

    /// Frees the blocks (every image in them must be gone).
    pub fn destroy(&mut self, dev: &ash::Device) {
        if let Some(mut mk) = self.maker.take() {
            drop(mk.ask);
            if let Some(t) = mk.thread.take() {
                let _ = t.join();
            }
            while let Ok((_, m)) = mk.made.try_recv() {
                if let Some(m) = m {
                    umem::budget::free_memory(dev, m);
                }
            }
        }
        self.pending.clear();
        for b in self.blocks.drain(..) {
            if b.memory != vk::DeviceMemory::null() {
                umem::budget::free_memory(dev, b.memory);
            }
        }
    }

    pub fn blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.memory != vk::DeviceMemory::null()).count()
    }
}

/// A ring of offsets in one persistent buffer (the fills' linear staging): pieces are handed out
/// in order and come back in order, when the timeline passes the serial they were tagged with.
pub struct Ring {
    pub size: u64,
    head: u64,
    /// Pieces in use, oldest first: (start, end, serial).
    live: std::collections::VecDeque<(u64, u64, u64)>,
    /// Bytes in use now, the most ever in use, and how often a piece found no room (E3 S2: rings
    /// sized by their need, not by a guess).
    used: u64,
    pub peak: u64,
    pub full: u64,
}

impl Ring {
    pub fn new(size: u64) -> Ring {
        Ring { size, head: 0, live: Default::default(), used: 0, peak: 0, full: 0 }
    }

    /// `len` bytes (aligned to 256) for work done by serial `tag`; `None` when the ring is full.
    pub fn alloc(&mut self, len: u64, tag: u64) -> Option<u64> {
        let len = len.max(1).next_multiple_of(256);
        if len > self.size {
            self.full += 1;
            return None;
        }
        let tail = self.live.front().map(|p| p.0);
        let start = match tail {
            None => {
                self.head = 0;
                0
            }
            // Not wrapped (head past the tail: pieces are never empty): room after head, else
            // from 0 up to the tail. head == tail with pieces in use is a full, wrapped ring.
            Some(t) if self.head > t => {
                if self.head + len <= self.size {
                    self.head
                } else if len <= t {
                    0
                } else {
                    self.full += 1;
                    return None;
                }
            }
            // Wrapped: room between head and the tail.
            Some(t) => {
                if self.head + len <= t {
                    self.head
                } else {
                    self.full += 1;
                    return None;
                }
            }
        };
        self.head = start + len;
        self.live.push_back((start, start + len, tag));
        self.used += len;
        self.peak = self.peak.max(self.used);
        Some(start)
    }

    /// The serial the oldest piece in use waits for.
    pub fn oldest(&self) -> Option<u64> {
        self.live.front().map(|p| p.2)
    }

    /// The timeline passed `done`.
    pub fn retire(&mut self, done: u64) {
        while self.live.front().is_some_and(|p| p.2 <= done) {
            if let Some(p) = self.live.pop_front() {
                self.used -= p.1 - p.0;
            }
        }
    }
}

impl crate::VulkanBackend {
    /// Device-local memory of its own for an image (images too large for a block, depth twins).
    /// Past the budget the reclaimer makes room first (`reclaim`); an allocation that still passes
    /// the limit is the books' overrun (rule 32).
    pub(crate) fn own_memory(&mut self, req: vk::MemoryRequirements) -> Result<vk::DeviceMemory, String> {
        if let Some(ty) = self.d.find_mem(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            if !self.budget_fits(req.size, ty) {
                self.reclaim(req, ty, None);
            }
        }
        let t0 = crate::tick::Tick::now();
        let mem = {
            let _tag = umem::memreport::tag_default("vkback image own memory");
            self.d.alloc(umem::budget::Account::TextureCopy, req, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)?
        };
        self.pf("img:    of which memory of its own (vkAllocateMemory)", t0);
        Ok(mem)
    }

    /// Cached read of `self.timeline` counter value (monotonically non-decreasing).
    #[inline]
    pub(crate) fn refresh_done_serial(&mut self) -> u64 {
        let done = unsafe { self.d.dev.get_semaphore_counter_value(self.timeline) }.unwrap_or(0);
        self.done_serial = self.done_serial.max(done);
        self.done_serial
    }

    /// The slots to write again at this Execute: `retry_slots`, and those left null for a cause
    /// that can pass whose next try is due (`slotwrite::Exit::Retry`: uncached here; the caller
    /// empties `uncache` before it reads them).
    pub(crate) fn take_retry_slots(&mut self) -> Vec<u64> {
        if !self.slot_retry.is_empty() {
            let due = self.slot_retry.due(self.frame_no);
            self.uncache.extend_from_slice(&due);
            self.retry_slots.extend(due);
        }
        let retry = std::mem::take(&mut self.retry_slots);
        // (Whatever an evacuation at the limit released is read again now.)
        self.reclaimed.released_open = 0;
        self.count_remade(crate::remade::Why::Retry, retry.len());
        crate::mattrack::texpresence::ev(crate::mattrack::texpresence::Ev::RetrySlots, retry.len() as u64);
        retry
    }

    /// Image memory from the arena (`arena::Arena::alloc`). `None`: memory of its own.
    ///
    /// The budget (audit P1-11): a new block is made only while it stays within the heap's limit
    /// (the books, `umem::budget`). Past it the reclaimer makes room (`reclaim`: copies no slot
    /// shows are evicted, the GPU waited for, their pieces and empty blocks freed) and the fit is
    /// tried again; when nothing is left to evict the block is made all the same, because the
    /// image is needed, and the books say the overrun aloud (rule 32).
    ///
    /// `class` (E3 S3): the block class the piece prefers (`Arena::fit`). At the limit the
    /// reclaimer evicts the idle copies of the cheapest contiguous window that makes room for the
    /// piece (`Arena::cheapest_room`), else whole blocks.
    pub(crate) fn arena_memory(&mut self, ty: u32, class: Class, req: vk::MemoryRequirements, who: &'static str) -> Option<(vk::DeviceMemory, u64, Piece)> {
        self.arena_memory_in(ty, class, req, who, true)
    }

    /// `arena_memory`; `pass`: false, the limit is never passed (None when the reclaimer found
    /// nothing: the caller places the piece in another heap, `hwrt_provision`).
    pub(crate) fn arena_memory_in(&mut self, ty: u32, class: Class, req: vk::MemoryRequirements, who: &'static str, pass: bool) -> Option<(vk::DeviceMemory, u64, Piece)> {
        let mut grow = None;
        loop {
            // Split for the frame flight recorder (frec): a block made here is a 256 MiB vkAllocateMemory
            // (GTT blocks are cleared by the CPU in the kernel) or the wait for the maker's, the rest is the
            // first fit (and asking the maker ahead).
            self.arena.take_made();
            let (t0, n0) = (crate::tick::Tick::now(), self.arena.blocks());
            let may = grow.unwrap_or_else(|| self.budget_fits(block(), ty));
            let ahead = grow.is_none() && may && self.budget_fits(2 * block(), ty);
            let got = self.arena.alloc(&self.d.dev, ty, class, req, may, grow == Some(true), ahead);
            if self.arena.blocks() > n0 {
                self.pf(if self.device_local(ty) { "img:    of which a new arena block in VRAM (vkAllocateMemory)" } else { "img:    of which a new arena block in GTT (vkAllocateMemory)" }, t0);
            } else {
                self.pf("img:    of which the arena's first fit", t0);
            }
            match got {
                Got::Piece(m, off, piece) => return Some((m, off, piece)),
                Got::Own => return None,
                Got::Full => {
                    if !self.reclaim(req, ty, Some(class)) {
                        if !pass {
                            return None;
                        }
                        grow = Some(true);
                        // E3 S0 (audit U1): who asks a block past the limit, and what the type's blocks
                        // hold free then (the largest range against the sum).
                        let (largest, free) = (self.arena.largest_where(|t| t == ty), self.arena.free_where(None, |t| t == ty));
                        let e = self.arena_past.entry(who).or_default();
                        e.0 += 1;
                        e.1 += req.size;
                        if e.0 <= 8 {
                            eprintln!("E3 census: an arena block past the limit for {who}: {} KB (alignment {}), memory type {ty}; its blocks hold {} MB free, the largest range {} KB", req.size >> 10, req.alignment, free >> 20, largest >> 10);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The room a piece needs is made by evicting the fewest bytes of one contiguous window, never
    /// across a piece that stays, with the free ranges beside it counted and the alignment kept.
    #[test]
    fn the_cheapest_window_evicts_only_what_the_piece_needs() {
        let m = |v: &[(u64, u64)]| v.iter().copied().collect::<BTreeMap<u64, u64>>();
        // [0,100) free, [100,150) evictable, [150,200) stays, [200,260) evictable, [260,300) free,
        // [300,400) evictable.
        let free = m(&[(0, 100), (260, 40)]);
        let ev = m(&[(100, 50), (200, 60), (300, 100)]);
        // Already room: nothing evicted.
        assert_eq!(cheapest_window(&free, &ev, 400, 90, 1), Some((0, vec![])));
        // 140: the free 100 and the piece beside it (50), not the 160 on the other side.
        assert_eq!(cheapest_window(&free, &ev, 400, 140, 1), Some((50, vec![100])));
        // 190: never across [150,200); [200,400) costs 160.
        assert_eq!(cheapest_window(&free, &ev, 400, 190, 1), Some((160, vec![200, 300])));
        // 210: no run is long enough.
        assert_eq!(cheapest_window(&free, &ev, 400, 210, 1), None);
        // Alignment: 151 fits [200,400) at 1, not at 256 (the run starts at 256 then: 144 bytes).
        assert_eq!(cheapest_window(&free, &ev, 400, 151, 1), Some((160, vec![200, 300])));
        assert_eq!(cheapest_window(&free, &ev, 400, 151, 256), None);
        assert_eq!(cheapest_window(&free, &ev, 400, 145, 256), Some((50, vec![100])));
        // Nothing evictable, nothing free.
        assert_eq!(cheapest_window(&BTreeMap::new(), &BTreeMap::new(), 400, 1, 1), None);
    }

    #[test]
    fn first_fit_with_alignment_and_joining() {
        let mut f = BTreeMap::new();
        let mut z = BTreeMap::from([(1000, 1)]);
        f.insert(0, 1000);
        assert_eq!(take_counted(&mut f, &mut Some(&mut z), 100, 1), Some(0));
        assert_eq!(take_counted(&mut f, &mut Some(&mut z), 100, 256), Some(256));
        assert_eq!(f, BTreeMap::from([(100, 156), (356, 644)]));
        assert_eq!(z, BTreeMap::from([(156, 1), (644, 1)]));
        give_counted(&mut f, &mut Some(&mut z), 256, 100);
        give_counted(&mut f, &mut Some(&mut z), 0, 100);
        assert_eq!(f, BTreeMap::from([(0, 1000)]));
        assert_eq!(z, BTreeMap::from([(1000, 1)]));
        assert_eq!(take_counted(&mut f, &mut Some(&mut z), 2000, 1), None);
    }

    /// The counted lengths stay the free ranges' lengths through a pseudo-random run of takes and gives.
    #[test]
    fn the_counted_lengths_follow_the_free_ranges() {
        let mut f = BTreeMap::from([(0u64, 1u64 << 20)]);
        let mut z = BTreeMap::from([(1u64 << 20, 1u32)]);
        let (mut held, mut x) = (vec![], 12345u64);
        for _ in 0..4000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            if x >> 63 == 0 || held.is_empty() {
                let size = 256 + (x >> 40) % 8192;
                if let Some(at) = take_counted(&mut f, &mut Some(&mut z), size, 1 << ((x >> 20) % 9)) {
                    held.push((at, size));
                }
            } else {
                let (at, size) = held.swap_remove(((x >> 32) as usize) % held.len());
                give_counted(&mut f, &mut Some(&mut z), at, size);
            }
            let mut want = BTreeMap::new();
            for &l in f.values() {
                *want.entry(l).or_insert(0u32) += 1;
            }
            assert_eq!(z, want);
        }
    }

    #[test]
    fn the_ring_wraps_and_waits_for_the_timeline() {
        let mut r = Ring::new(1024);
        assert_eq!(r.alloc(512, 1), Some(0));
        assert_eq!(r.alloc(256, 1), Some(512));
        assert_eq!(r.alloc(512, 2), None);
        r.retire(1);
        assert_eq!(r.alloc(512, 2), Some(0));
        assert_eq!(r.alloc(256, 2), Some(512));
        assert_eq!(r.alloc(256, 3), Some(768));
        assert_eq!(r.alloc(256, 3), None);
        r.retire(3);
        assert_eq!(r.alloc(1024, 4), Some(0));
    }

    #[test]
    fn a_wrapped_ring_with_head_at_the_tail_is_full() {
        let mut r = Ring::new(1024);
        assert_eq!(r.alloc(512, 1), Some(0));
        assert_eq!(r.alloc(512, 2), Some(512));
        r.retire(1);
        assert_eq!(r.alloc(512, 3), Some(0));
        // head == tail == 512, both halves in use.
        assert_eq!(r.alloc(256, 4), None);
        r.retire(2);
        assert_eq!(r.alloc(256, 4), Some(512));
    }

    /// E3 S3: pieces of interleaved lifetimes and sizes do not cut the RT heap blocks' room. Texture
    /// copies of mixed sizes come and go beside RT heap blocks (a quarter block each, given back
    /// whole); afterwards the RT heap blocks still find their pieces without a new block, a copy
    /// never lands in an RT block, and a block emptied of one class serves another.
    #[test]
    fn s3_classes_keep_whole_ranges_for_rt_heap_blocks_among_interleaved_copies() {
        use ash::vk::Handle;
        let mut a = Arena::default();
        for m in 1..=3u64 {
            a.push_block(vk::DeviceMemory::from_raw(200 + m), 0);
        }
        let q = block() / 4;
        let req = |size: u64, alignment: u64| vk::MemoryRequirements { size, alignment, memory_type_bits: 1 };
        // Two RT heap blocks first: they take one block, which becomes the RT class's.
        let rt1 = a.fit(0, Class::Rt, req(q, 4)).expect("an RT heap block in an empty block").2;
        let rt2 = a.fit(0, Class::Rt, req(q, 4)).expect("a second RT heap block beside it").2;
        assert_eq!(rt1.0, rt2.0);
        let rt_block = rt1.0;
        // Copies of mixed sizes and lifetimes (a deterministic sequence): about half freed again,
        // in another order than made.
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut live: Vec<Piece> = vec![];
        for i in 0..150 {
            let size = [64 << 10, 256 << 10, 1 << 20, 4 << 20, 11 << 20][(next() % 5) as usize];
            if let Some((_, _, p)) = a.fit(0, Class::Copy, req(size, 4096)) {
                assert_ne!(p.0, rt_block, "a texture copy landed in an RT heap block's block");
                live.push(p);
            }
            if i % 3 == 0 && !live.is_empty() {
                let k = (next() as usize) % live.len();
                a.free(live.swap_remove(k));
            }
            // Each block's count of free bytes is its free ranges' sum (`Block::free_bytes`).
            for b in a.blocks.iter().filter(|b| b.live()) {
                assert_eq!(b.free_bytes, b.free.values().sum::<u64>(), "a block's free bytes drifted from its ranges");
            }
        }
        // The copies cut their own blocks, never the RT class's: two more RT heap blocks fit
        // without a new block.
        let rt3 = a.fit(0, Class::Rt, req(q, 4)).expect("S3: the third RT heap block needed a new block");
        let rt4 = a.fit(0, Class::Rt, req(q, 4)).expect("S3: the fourth RT heap block needed a new block");
        assert_eq!((rt3.2.0, rt4.2.0), (rt_block, rt_block));
        // Its block emptied, it serves the copies.
        for p in [rt1, rt2, rt3.2, rt4.2] {
            a.free(p);
        }
        assert_eq!(a.block_class(rt_block), None, "an emptied block keeps no class");
        let big = a.fit(0, Class::Copy, req(q, 4096)).expect("S3: an emptied block serves another class");
        assert_eq!(a.block_class(big.2.0), Some(Class::Copy));
    }

    /// Audit C3: a block's pieces are counted as they are taken and given back, RT heap blocks
    /// and images alike, so the reclaimer knows a block is its candidates' alone without counting
    /// every piece of the arena.
    #[test]
    fn c3_a_blocks_pieces_are_counted_as_they_are_taken_and_given_back() {
        use ash::vk::Handle;
        let mut a = Arena::default();
        a.push_block(vk::DeviceMemory::from_raw(201), 0);
        a.push_block(vk::DeviceMemory::from_raw(202), 0);
        let req = |size: u64| vk::MemoryRequirements { size, alignment: 4096, memory_type_bits: 1 };
        let p1 = a.fit(0, Class::Copy, req(8192)).expect("a piece").2;
        let p2 = a.fit(0, Class::Copy, req(4096)).expect("a piece").2;
        let p3 = a.fit(0, Class::Rt, req(4096)).expect("a piece of another class takes the empty block").2;
        assert_eq!((p1.0, p2.0), (0, 0));
        assert_ne!(p3.0, 0);
        assert_eq!((a.block_pieces(0), a.block_pieces(p3.0), a.frees()), (2, 1, 0));
        a.free(p1);
        assert_eq!((a.block_pieces(0), a.frees()), (1, 1));
        a.free(p2);
        a.free(p3);
        assert_eq!((a.block_pieces(0), a.block_pieces(p3.0), a.frees()), (0, 0, 3));
        assert_eq!(a.block_pieces(7), 0, "no such block");
    }

    #[test]
    fn reclaim_empty_tombstones_preserve_piece_indices_and_keep_one_spare() {
        use ash::vk::Handle;
        let mut a = Arena::default();
        let m1 = vk::DeviceMemory::from_raw(101);
        let m2 = vk::DeviceMemory::from_raw(102);
        let m3 = vk::DeviceMemory::from_raw(103);
        let m4 = vk::DeviceMemory::from_raw(104);
        a.push_block(m1, 0);
        a.push_block(m2, 0);
        a.push_block(m3, 0);
        // Backdate last_new_block so burst (2 spares) is inactive -> keep 1 spare empty block.
        a.last_new_block.insert(0, std::time::Instant::now() - std::time::Duration::from_secs(5));
        // Allocate a piece out of block 1 (index 1), leaving blocks 0 and 2 empty.
        let off = {
            let b1 = &mut a.blocks[1];
            // (As `fit` takes one: the range and the block's count of pieces.)
            b1.pieces += 1;
            b1.free_bytes -= 4096;
            take_counted(&mut b1.free, &mut Some(&mut b1.sizes), 4096, 1).unwrap()
        };
        let piece = (1usize, off, 4096u64);
        let mut freed = Vec::new();
        assert_eq!(a.reclaim_empty_with(true, |m| freed.push(m)), 1);
        // Keeps block 0 (1 spare), tombstones block 2.
        assert_eq!(freed, vec![m3]);
        assert_eq!(a.blocks(), 2);
        assert_eq!(a.usage().0, 2);
        assert_eq!(a.empty_and_largest().0, 1);
        assert_eq!(a.blocks[2].memory, vk::DeviceMemory::null());
        // New block reuses tombstone slot 2; piece index 1 remains valid.
        a.push_block(m4, 0);
        assert_eq!(a.blocks.len(), 3);
        assert_eq!(a.blocks[2].memory, m4);
        a.free(piece);
        assert_eq!(a.blocks[1].free.get(&0), Some(&block()));
        // Now all 3 blocks are empty; during active burst (<2s) 2 spares are kept, 1 is freed.
        let mut freed_burst = Vec::new();
        assert_eq!(a.reclaim_empty_with(true, |m| freed_burst.push(m)), 1);
        assert_eq!(a.blocks(), 2);
        assert_eq!(freed_burst, vec![m4]);
        // Memory short (the budget's reclaimer): no spare is kept.
        assert_eq!(a.block_use(1), Some((0, 0)));
        assert_eq!(a.reclaim_empty_with(false, |_| {}), 2);
        assert_eq!(a.blocks(), 0);
    }
}
