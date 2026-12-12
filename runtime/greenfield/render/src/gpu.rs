//! The device the render core draws with: umem's (one memory authority), with the functions and
//! properties the core needs, and its buffers charged to umem's budget.

use std::sync::Arc;

use ash::vk;

/// Where a buffer lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Card memory, not mapped.
    Device,
    /// Mapped and written by the CPU, read by the GPU: card memory the CPU can reach (resizable
    /// BAR) where there is, else host memory.
    Upload,
    /// Mapped, in host memory (not the card's): tables the GPU reads once in a while and that
    /// must not take the card's memory from textures (the detile run tables: 1.5 GB of them
    /// sat in card memory in xr56).
    Host,
}

/// A buffer with its memory, device address and (when mapped) CPU pointer.
#[derive(Debug)]
pub struct Buffer {
    pub buf: vk::Buffer,
    pub mem: vk::DeviceMemory,
    pub ptr: *mut u8,
    pub size: u64,
    pub addr: vk::DeviceAddress,
    /// Its memory type.
    pub ty: u32,
}

// SAFETY: a handle, a device address and a pointer to mapped memory; whoever writes through the
// pointer says which bytes it owns (the heap writes disjoint slots).
unsafe impl Send for Buffer {}
// SAFETY: as above.
unsafe impl Sync for Buffer {}

impl Buffer {
    /// Writes `bytes` at `offset` of a mapped buffer.
    ///
    /// # Safety
    /// The buffer is mapped, `offset + bytes.len() <= size`, and no GPU work that may still run
    /// reads these bytes expecting their old value.
    #[inline]
    pub unsafe fn write(&self, offset: u64, bytes: &[u8]) {
        debug_assert!(!self.ptr.is_null() && offset + bytes.len() as u64 <= self.size);
        // SAFETY: the caller's contract.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(offset as usize), bytes.len()) };
    }
}

pub struct Gpu {
    pub mem: Arc<umem::Memory>,
    pub dev: ash::Device,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub family: u32,
    pub db: ash::ext::descriptor_buffer::Device,
    pub db_props: vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static>,
    pub limits: vk::PhysicalDeviceLimits,
    mem_props: vk::PhysicalDeviceMemoryProperties,
}

// SAFETY: Vulkan handles and function tables; the properties hold no live pointer (their `p_next`
// is null once queried).
unsafe impl Send for Gpu {}
// SAFETY: as above.
unsafe impl Sync for Gpu {}

impl Gpu {
    /// The render core on umem's device.
    pub fn new(mem: Arc<umem::Memory>) -> Self {
        let (dev, instance, pdev, family) = (mem.device().clone(), mem.instance().clone(), mem.physical_device(), mem.queue_family());
        let db = ash::ext::descriptor_buffer::Device::new(&instance, &dev);
        let mut db_props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
        let limits;
        // SAFETY: queries on a live physical device; the chain lives across the call.
        unsafe {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut db_props);
            instance.get_physical_device_properties2(pdev, &mut p2);
            limits = p2.properties.limits;
        }
        db_props.p_next = std::ptr::null_mut();
        // SAFETY: as above.
        let mem_props = unsafe { instance.get_physical_device_memory_properties(pdev) };
        Self { mem, dev, instance, pdev, family, db, db_props, limits, mem_props }
    }

    /// The property flags of memory type `i` (empty past the device's types).
    pub fn memory_type_flags(&self, i: u32) -> vk::MemoryPropertyFlags {
        if i < self.mem_props.memory_type_count { self.mem_props.memory_types[i as usize].property_flags } else { vk::MemoryPropertyFlags::empty() }
    }

    /// The first memory type in `bits` with all of `want`.
    fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.mem_props.memory_type_count).find(|&i| bits & (1 << i) != 0 && self.mem_props.memory_types[i as usize].property_flags.contains(want))
    }

    /// A buffer charged to `account`, with a device address.
    pub fn buffer(&self, account: umem::budget::Account, size: u64, usage: vk::BufferUsageFlags, place: Place) -> Result<Buffer, String> {
        self.buffer_with(account, size, usage, vk::BufferUsageFlags2KHR::empty(), place, u32::MAX)
    }

    /// [`Gpu::buffer`] with usages only `VkBufferUsageFlags2` has (`extra`, through
    /// `VkBufferUsageFlags2CreateInfo`), in a memory type of `type_bits` as well as the buffer's.
    pub fn buffer_with(&self, account: umem::budget::Account, size: u64, usage: vk::BufferUsageFlags, extra: vk::BufferUsageFlags2KHR, place: Place, type_bits: u32) -> Result<Buffer, String> {
        self.make_buffer(account, size, usage, extra, place, type_bits, false).map(|b| b.expect("made past the limit when needed"))
    }

    /// [`Gpu::buffer`] only within the budget's limit: `Ok(None)` when its memory would pass it
    /// (nothing booked, nothing made, never an overrun). The caller then makes room (the
    /// renderer's reclaimer) or places it elsewhere.
    pub fn buffer_within(&self, account: umem::budget::Account, size: u64, usage: vk::BufferUsageFlags, place: Place) -> Result<Option<Buffer>, String> {
        self.make_buffer(account, size, usage, vk::BufferUsageFlags2KHR::empty(), place, u32::MAX, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_buffer(&self, account: umem::budget::Account, size: u64, usage: vk::BufferUsageFlags, extra: vk::BufferUsageFlags2KHR, place: Place, type_bits: u32, within: bool) -> Result<Option<Buffer>, String> {
        let e = |x: vk::Result| format!("vulkan: {x}");
        let usage = usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        // SAFETY: object creation on a live device; every handle made here is destroyed on failure.
        unsafe {
            let mut usage2 = vk::BufferUsageFlags2CreateInfoKHR::default().usage(vk::BufferUsageFlags2KHR::from_raw(u64::from(usage.as_raw())) | extra);
            let mut ci = vk::BufferCreateInfo::default().size(size.max(4)).usage(usage);
            if !extra.is_empty() {
                ci = ci.push_next(&mut usage2);
            }
            let buf = self.dev.create_buffer(&ci, None).map_err(e)?;
            let req = self.dev.get_buffer_memory_requirements(buf);
            let bits = req.memory_type_bits & type_bits;
            type F = vk::MemoryPropertyFlags;
            let ty = match place {
                Place::Device => self.memory_type(bits, F::DEVICE_LOCAL).or_else(|| self.memory_type(bits, F::empty())),
                Place::Upload => self
                    .memory_type(bits, F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT)
                    .or_else(|| self.memory_type(bits, F::HOST_VISIBLE | F::HOST_COHERENT)),
                // (The first host-visible type that is not the card's; a device with one heap
                // only has the card's.)
                Place::Host => (0..self.mem_props.memory_type_count)
                    .find(|&i| bits & (1 << i) != 0 && {
                        let f = self.mem_props.memory_types[i as usize].property_flags;
                        f.contains(F::HOST_VISIBLE | F::HOST_COHERENT) && !f.contains(F::DEVICE_LOCAL)
                    })
                    .or_else(|| self.memory_type(bits, F::HOST_VISIBLE | F::HOST_COHERENT)),
            };
            let Some(ty) = ty else {
                self.dev.destroy_buffer(buf, None);
                return Err(format!("no memory type for a {place:?} buffer of {size} B"));
            };
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let ai = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags);
            let got = if within { umem::budget::allocate_memory_within(&self.dev, &ai, account) } else { umem::budget::allocate_memory(&self.dev, &ai, account).map(Some) };
            let mem = match got {
                Ok(Some(m)) => m,
                Ok(None) => {
                    self.dev.destroy_buffer(buf, None);
                    return Ok(None);
                }
                Err(x) => {
                    self.dev.destroy_buffer(buf, None);
                    return Err(format!("allocate {} B: {x}", req.size));
                }
            };
            if let Err(x) = self.dev.bind_buffer_memory(buf, mem, 0) {
                self.dev.destroy_buffer(buf, None);
                umem::budget::free_memory(&self.dev, mem);
                return Err(e(x));
            }
            let ptr = if place != Place::Device {
                match self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) {
                    Ok(p) => p.cast::<u8>(),
                    Err(x) => {
                        self.dev.destroy_buffer(buf, None);
                        umem::budget::free_memory(&self.dev, mem);
                        return Err(e(x));
                    }
                }
            } else {
                std::ptr::null_mut()
            };
            let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            Ok(Some(Buffer { buf, mem, ptr, size, addr, ty }))
        }
    }

    /// Destroys `b` (no GPU work may use it any more).
    pub fn destroy(&self, b: Buffer) {
        // SAFETY: the caller's contract; the handles are this device's.
        unsafe {
            self.dev.destroy_buffer(b.buf, None);
            umem::budget::free_memory(&self.dev, b.mem);
        }
    }
}
