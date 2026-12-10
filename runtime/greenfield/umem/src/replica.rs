//! Replicas of title memory (ARCHITECTURE.md 13.2; docs/xuma/pass-a.md, "Card-side copies, second
//! design: copies at their own address, as larp"): the memory of the read caches the renderer
//! keeps, in the card's own memory, of title ranges the card reads steadily. The A/B of larp's
//! model behind `UMEM_CARD_COPY_MB` (cardcopy.rs; 0 = off, nothing here runs), not yet the
//! architecture's one resolver.
//!
//! A replica lives at a device address of its own: a piece of a block of device-local memory, with
//! a buffer over the block that the renderer's views, vertex and index bindings and copies can
//! name. The title window is not touched: every title address stays bound to its home, the page
//! the ledger shows there in RAM, and the home stays the one authority (contract C0: one physical
//! identity per page). A replica is a derived object the renderer owns (vkback
//! derived/replica.rs): it registers it with the derived registry over its title range, fills it
//! from the window, refreshes it after the writes the registry reports, and resolves read-only
//! accesses it builds to the replica's address (derived/resolve.rs; as larp's shadow buffers: "a
//! title GPU address inside the buffer is the same offset in its copy"). Nothing is rebound, so a
//! replica costs no drain of the queue and a remap of its addresses does not end it (the renderer
//! fills the remapped pages again from the window).
//!
//! What this module owns, under umem's state lock:
//! * the blocks: device-local memory of a type the replicas' buffer accepts, booked to the budget
//!   (`Account::CardCopy`, priority below the renderer's images) and made only within its limits
//!   (`allocate_memory_within`), never past `UMEM_CARD_COPY_MB`;
//! * the pieces: contiguous ranges of a block, 64 KiB aligned ([`Memory::replica_alloc`]);
//! * their retirement ([`Memory::replica_free`]): a piece goes back to its block only once the
//!   reader passed the value reserved for the work recorded so far (`reader_reserve`), since a
//!   descriptor, a vertex binding or a copy recorded before the renderer let the replica go may
//!   read it until then.
use crate::freelist::FreeList;
use crate::ledger::PAGE;
use crate::cardcopy::LIMIT_MB;
use crate::{Memory, State};
use ash::vk;
use std::collections::HashMap;


/// Replicas are on: `UMEM_CARD_COPY_MB` is set and the window-rebinding copies (cardcopy.rs,
/// `UMEM_CARD_REBIND`) are not.
pub fn replicas_on() -> bool {
    LIMIT_MB.get() != 0 && crate::cardcopy::REBIND.get() == 0
}

/// One block of copies' memory; also the largest copy.
pub const BLOCK: u64 = 64 << 20;

/// Why a copy went.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Evict {
    /// One of its addresses shows nothing any more, or its pages change after the renderer's
    /// position (a remap to another page is filled again, not an eviction).
    Mapping = 0,
    /// Our own GPU work writes it (a copy into title memory, a label, a read-back, a write-back).
    GpuWrite = 1,
    /// An unordered view, a root UAV or a buffer with unordered access covers it.
    Unordered = 2,
    /// An image in place with unordered access covers it.
    InPlace = 3,
    /// The CPU writes it too often for a copy to pay.
    CpuHot = 4,
    /// Room: the limit was lowered, or a colder copy made way.
    Room = 5,
    /// STRICT: a sample found the copy different from title memory (rule 32 said it).
    Differs = 6,
}

pub const EVICT_KINDS: usize = 7;
pub const EVICT_NAMES: [&str; EVICT_KINDS] = ["mapping", "GPU write", "unordered access", "image in place", "CPU-hot", "room", "STRICT difference"];

/// Why a piece was not given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// `UMEM_CARD_COPY_MB` is 0, or the setup found no device-local type for the copies' buffer.
    Off,
    /// Longer than a block, or 0.
    TooLong,
    /// No room within `UMEM_CARD_COPY_MB` or the budget.
    NoRoom,
}

/// A piece of the copies' memory: where a copy lives. `buffer` covers the piece's block; the copy's
/// bytes are at `offset` in it, and at `device_address` for the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplicaPiece {
    pub id: u64,
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub device_address: u64,
    pub len: u64,
}

/// Counters since the start, and the state now.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReplicaStats {
    /// Pieces given and not freed, and their bytes.
    pub live: u64,
    pub live_bytes: u64,
    /// Bytes of copies' memory held (blocks).
    pub held: u64,
    pub made: u64,
    pub freed: [u64; EVICT_KINDS],
    /// `replica_alloc` refusals for room (limit or budget).
    pub no_room: u64,
    /// Pieces retiring now (the reader not past the work that may read them yet), and their bytes.
    pub retiring: u64,
    pub retiring_bytes: u64,
}

struct ReplicaBlock {
    memory: vk::DeviceMemory,
    size: u64,
    buffer: vk::Buffer,
    address: u64,
    free: FreeList,
}

pub(crate) struct Retire {
    pub(crate) reader_after: u64,
    block: usize,
    off: u64,
    len: u64,
}

/// The copies' memory (in `State`).
#[derive(Default)]
pub(crate) struct Replicas {
    /// The memory type copies are made of, once set up; `failed`: the setup found none (said once).
    mem_type: Option<u32>,
    failed: bool,
    blocks: Vec<ReplicaBlock>,
    /// Live pieces: id -> (block, offset, length).
    live: HashMap<u64, (usize, u64, u64)>,
    next: u64,
    pub(crate) retiring: Vec<Retire>,
    stats: ReplicaStats,
}

impl Replicas {
    /// Bytes in use or retiring (what counts against the limit).
    fn used(&self) -> u64 {
        self.live.values().map(|p| p.2).sum::<u64>() + self.retiring.iter().map(|r| r.len).sum::<u64>()
    }
}

/// The copies' buffer usage: everything a read of title memory through the window can be (the
/// window's own usage), and transfers for the fills and uploads.
fn usage() -> vk::BufferUsageFlags {
    use vk::BufferUsageFlags as U;
    U::TRANSFER_SRC | U::TRANSFER_DST | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER | U::UNIFORM_BUFFER | U::VERTEX_BUFFER | U::INDEX_BUFFER | U::INDIRECT_BUFFER | U::UNIFORM_TEXEL_BUFFER
}

impl Memory {
    /// Whether copies may be made: `UMEM_CARD_COPY_MB` is set and the setup found a memory type.
    /// The first call with the switch set makes the setup: a device-local type the copies' buffer
    /// accepts, else a rule-32 error and the feature stays off (said once).
    pub fn replica_on(&self) -> bool {
        if !replicas_on() {
            return false;
        }
        let mut st = self.lock_state();
        self.replica_setup(&mut st)
    }

    fn replica_setup(&self, st: &mut State) -> bool {
        if st.replicas.mem_type.is_some() {
            return true;
        }
        if st.replicas.failed {
            return false;
        }
        let probe = unsafe { self.device.create_buffer(&vk::BufferCreateInfo::default().size(PAGE).usage(usage()), None) };
        let req = match probe {
            Ok(b) => {
                let r = unsafe { self.device.get_buffer_memory_requirements(b) };
                unsafe { self.device.destroy_buffer(b, None) };
                r
            }
            Err(e) => {
                st.replicas.failed = true;
                crate::loud::fail("replicas: the replicas' buffer cannot be made (the feature stays off)", || format!("{e}"));
                return false;
            }
        };
        let props = unsafe { self.instance.get_physical_device_memory_properties(self.pdev) };
        let local = |i: u32| props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let host = |i: u32| props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        let fits = |i: u32| req.memory_type_bits & (1 << i) != 0;
        let types = 0..props.memory_type_count;
        // Device-local memory the CPU does not map first (no BAR window used for nothing).
        let pick = types.clone().find(|&i| fits(i) && local(i) && !host(i)).or_else(|| types.clone().find(|&i| fits(i) && local(i)));
        match pick {
            Some(t) => {
                st.replicas.mem_type = Some(t);
                self.log(&format!("umem: replicas: up to {} MiB in memory type {t} (device local), blocks of {} MiB, each at its own address", LIMIT_MB.get(), BLOCK >> 20));
                true
            }
            None => {
                st.replicas.failed = true;
                crate::loud::fail("replicas: no device-local memory type for the replicas' buffer (the feature stays off)", || format!("memory types {:#x}", req.memory_type_bits));
                false
            }
        }
    }

    /// The copies' bytes most: `UMEM_CARD_COPY_MB`.
    fn replica_limit() -> u64 {
        LIMIT_MB.get().saturating_mul(1 << 20)
    }

    /// A piece of `len` bytes (64 KiB aligned, at most a block) for a copy, within the limit and
    /// the budget. The caller fills it, writes its address where it retargets reads, and gives it
    /// back with [`Self::replica_free`].
    pub fn replica_alloc(&self, len: u64) -> Result<ReplicaPiece, Refusal> {
        let len = len.div_ceil(PAGE) * PAGE;
        if len == 0 || len > BLOCK {
            return Err(Refusal::TooLong);
        }
        let mut grown = false;
        loop {
            let mut st = self.lock_state();
            if !replicas_on() || !self.replica_setup(&mut st) {
                return Err(Refusal::Off);
            }
            self.reap(&mut st);
            if st.replicas.used() + len > Self::replica_limit() {
                st.replicas.stats.no_room += 1;
                return Err(Refusal::NoRoom);
            }
            let piece = st.replicas.blocks.iter_mut().enumerate().find_map(|(b, k)| k.free.alloc(len, PAGE).map(|o| (b, o)));
            let Some((block, off)) = piece else {
                // A block more, made without the state lock (a Vulkan allocation), within the limit.
                let held: u64 = st.replicas.blocks.iter().map(|b| b.size).sum();
                let room = Self::replica_limit().saturating_sub(held);
                if grown || room < len {
                    st.replicas.stats.no_room += 1;
                    return Err(Refusal::NoRoom);
                }
                let ty = st.replicas.mem_type.expect("set up above");
                drop(st);
                // The last block holds no more than the limit asks for.
                let made = self.replica_block(ty, BLOCK.min(room));
                let mut st = self.lock_state();
                match made {
                    Some(b) => {
                        st.replicas.stats.held += b.size;
                        st.replicas.blocks.push(b);
                    }
                    None => {
                        st.replicas.stats.no_room += 1;
                        return Err(Refusal::NoRoom);
                    }
                }
                grown = true;
                continue;
            };
            let c = &mut st.replicas;
            c.next += 1;
            let id = c.next;
            c.live.insert(id, (block, off, len));
            c.stats.made += 1;
            let b = &c.blocks[block];
            return Ok(ReplicaPiece { id, buffer: b.buffer, offset: off, device_address: b.address + off, len });
        }
    }

    /// One block of copies' memory and its buffer, within the budget.
    fn replica_block(&self, ty: u32, size: u64) -> Option<ReplicaBlock> {
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut flags);
        let memory = match crate::budget::allocate_memory_within(&self.device, &info, crate::budget::Account::CardCopy) {
            Ok(Some(m)) => m,
            Ok(None) => return None,
            Err(e) => {
                self.log(&format!("umem: replicas: a block of {} MiB was not made ({e})", size >> 20));
                return None;
            }
        };
        let made = unsafe { self.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage()), None) };
        let buffer = match made.and_then(|b| unsafe { self.device.bind_buffer_memory(b, memory, 0) }.map(|_| b)) {
            Ok(b) => b,
            Err(e) => {
                crate::budget::free_memory(&self.device, memory);
                self.log(&format!("umem: replicas: a block's buffer was not made ({e})"));
                return None;
            }
        };
        let address = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer)) };
        Some(ReplicaBlock { memory, buffer, size, address, free: FreeList::new(size) })
    }

    /// Piece `id` is no longer the copy of anything the renderer writes from now on: it goes back
    /// to its block once the reader passed the value reserved for the work recorded so far (which
    /// may read it). False: no such piece (a rule-32 invariant error: freed twice).
    pub fn replica_free(&self, id: u64, why: Evict) -> bool {
        let reader_after = self.order_reader_reserved();
        let mut st = self.lock_state();
        let Some((block, off, len)) = st.replicas.live.remove(&id) else {
            crate::loud::invariant("replicas: a piece freed that is not live", || format!("piece {id}"));
            return false;
        };
        st.replicas.retiring.push(Retire { reader_after, block, off, len });
        st.replicas.stats.freed[why as usize] += 1;
        true
    }

    /// Pieces whose reader work is done go back to their blocks.
    pub(crate) fn replica_reap(&self, st: &mut State, _done: u64, read: u64) {
        if st.replicas.retiring.is_empty() {
            return;
        }
        let (ready, wait): (Vec<Retire>, Vec<Retire>) = std::mem::take(&mut st.replicas.retiring).into_iter().partition(|r| r.reader_after <= read);
        st.replicas.retiring = wait;
        for r in ready {
            st.replicas.blocks[r.block].free.free(r.off, r.len);
        }
    }

    pub(crate) fn replica_retiring(st: &State) -> bool {
        !st.replicas.retiring.is_empty()
    }

    pub fn replica_stats(&self) -> ReplicaStats {
        let st = self.lock_state();
        let c = &st.replicas;
        ReplicaStats {
            live: c.live.len() as u64,
            live_bytes: c.live.values().map(|p| p.2).sum(),
            retiring: c.retiring.len() as u64,
            retiring_bytes: c.retiring.iter().map(|r| r.len).sum(),
            ..c.stats
        }
    }

    /// Teardown (the device idle): the copies' memory goes.
    pub(crate) fn replica_teardown(&self, st: &mut State) {
        st.replicas.live.clear();
        st.replicas.retiring.clear();
        st.replicas.stats.held = 0;
        for b in st.replicas.blocks.drain(..) {
            unsafe { self.device.destroy_buffer(b.buffer, None) };
            crate::budget::free_memory(&self.device, b.memory);
        }
    }
}
