//! Native Windows (`VirtualAlloc2` placeholders + `CreateFileMapping2`/`MapViewOfFile3` +
//! `VK_EXT_external_memory_host`) platform backend for `umem`.

use crate::{memreport, os_err, Error, Kind, Memory, Prot, RawChunk, Result};
use ash::vk;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::{Arc, Mutex, OnceLock};
use windows_sys::Win32::Foundation::{
    CloseHandle, GetLastError, SetLastError, ERROR_INVALID_ADDRESS, ERROR_NOT_ENOUGH_MEMORY, HANDLE,
    INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, MapViewOfFile3, UnmapViewOfFile, UnmapViewOfFile2, VirtualAlloc2,
    VirtualFree, VirtualProtect, VirtualQuery, FILE_MAP_ALL_ACCESS, MEM_COMMIT, MEM_DECOMMIT,
    MEM_EXTENDED_PARAMETER, MEM_PRESERVE_PLACEHOLDER, MEM_PRIVATE, MEM_RELEASE,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION,
    MEMORY_MAPPED_VIEW_ADDRESS, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY,
    PAGE_READWRITE, SEC_COMMIT,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Windows allocation / placeholder granularity (64 KiB).
pub(crate) const WIN_GRAN: u64 = 64 * 1024;
const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;

#[link(name = "vulkan-1", kind = "raw-dylib")]
extern "system" {
    fn vkGetInstanceProcAddr(
        instance: vk::Instance,
        p_name: *const std::ffi::c_char,
    ) -> vk::PFN_vkVoidFunction;
}

pub(crate) struct ExtDev {
    pub(crate) dev: ash::ext::external_memory_host::Device,
    pub(crate) mapped_host_ok: bool,
}

pub(crate) struct SectionHandle(pub(crate) HANDLE);
// SAFETY: Windows section HANDLEs are process-wide kernel object handles safe to send/share across threads.
unsafe impl Send for SectionHandle {}
unsafe impl Sync for SectionHandle {}
impl Drop for SectionHandle {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: owned section handle created by CreateFileMapping2 / CreateFileMappingW.
            unsafe { CloseHandle(self.0) };
        }
    }
}

#[derive(Clone)]
pub(crate) enum OsHandle {
    Section {
        section: Arc<SectionHandle>,
        host_ptr: *mut u8,
        len: u64,
    },
    Private {
        ptr: *mut u8,
        len: u64,
    },
    PlaceholderPrivate {
        addr: usize,
        len: u64,
    },
    External {
        ptr: *mut u8,
        len: u64,
    },
    /// Memory Vulkan allocates in VRAM for GPU-only title memory (`make_native_chunk`): no OS
    /// object, no CPU view at a title address. `ptr`: its mapping at the driver's address when the
    /// type is host-visible (BAR), for our own writers only; null otherwise.
    Native {
        ptr: *mut u8,
        len: u64,
    },
    #[cfg(test)]
    Fake(i32),
}

// SAFETY: pointers inside `OsHandle` refer to process-wide virtual mappings whose lifetimes are
// synchronized by `Memory::state`, `Claim`, and `binds::Order`.
unsafe impl Send for OsHandle {}
unsafe impl Sync for OsHandle {}

#[cfg(test)]
impl PartialEq for OsHandle {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Fake(a), Self::Fake(b)) => a == b,
            _ => false,
        }
    }
}

#[cfg(test)]
impl std::fmt::Debug for OsHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Section { len, .. } => write!(f, "Section({len:#x})"),
            Self::Private { len, .. } => write!(f, "Private({len:#x})"),
            Self::PlaceholderPrivate { addr, len } => write!(f, "PlaceholderPrivate({addr:#x}, {len:#x})"),
            Self::External { len, .. } => write!(f, "External({len:#x})"),
            Self::Native { len, .. } => write!(f, "Native({len:#x})"),
            Self::Fake(id) => write!(f, "Fake({id})"),
        }
    }
}

impl OsHandle {
    pub(crate) fn dummy() -> Self {
        Self::External { ptr: null_mut(), len: 0 }
    }

    /// Memory Vulkan allocates for GPU-only title memory (no CPU view at a title address).
    pub(crate) fn is_native(&self) -> bool {
        matches!(self, Self::Native { .. })
    }

    pub(crate) fn can_alias(&self) -> bool {
        matches!(self, Self::Section { .. })
    }

    pub(crate) fn needs_sync_reap(&self) -> bool {
        matches!(self, Self::PlaceholderPrivate { .. } | Self::External { .. })
    }

    #[cfg(test)]
    pub(crate) fn fake(id: i32) -> Self {
        Self::Fake(id)
    }
}

fn prot_flags(p: Prot) -> PAGE_PROTECTION_FLAGS {
    match p {
        Prot::None => PAGE_NOACCESS,
        Prot::Read => PAGE_READONLY,
        Prot::ReadWrite => PAGE_READWRITE,
    }
}

pub(crate) unsafe fn load_entry() -> Result<ash::Entry> {
    Ok(ash::Entry::from_static_fn(ash::StaticFn {
        get_instance_proc_addr: vkGetInstanceProcAddr,
    }))
}

pub(crate) fn instance_surface_exts() -> [&'static std::ffi::CStr; 2] {
    [ash::khr::surface::NAME, ash::khr::win32_surface::NAME]
}

pub(crate) fn create_ext_dev(instance: &ash::Instance, device: &ash::Device) -> ExtDev {
    ExtDev {
        dev: ash::ext::external_memory_host::Device::new(instance, device),
        mapped_host_ok: true,
    }
}

unsafe fn probe_host_ptr_import(
    device: &ash::Device,
    dev: &ash::ext::external_memory_host::Device,
    types: &[Option<u32>; 3],
    host_ptr: *mut c_void,
    size: u64,
) -> std::result::Result<(), vk::Result> {
    use vk::BufferUsageFlags as U;
    let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
    let buffer = device.create_buffer(
        &vk::BufferCreateInfo::default()
            .size(size)
            .usage(U::TRANSFER_SRC | U::TRANSFER_DST | U::STORAGE_BUFFER)
            .push_next(&mut ext_buf),
        None,
    )?;
    let req = device.get_buffer_memory_requirements(buffer);
    let mut hp_props = vk::MemoryHostPointerPropertiesEXT::default();
    if let Err(e) = (dev.fp().get_memory_host_pointer_properties_ext)(
        dev.device(),
        vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        host_ptr,
        &mut hp_props,
    )
    .result()
    {
        device.destroy_buffer(buffer, None);
        return Err(e);
    }
    let allowed = hp_props.memory_type_bits & req.memory_type_bits;
    let pick = |cand: Option<u32>| cand.filter(|&i| allowed & (1 << i) != 0);
    let ty = pick(types[Kind::GttCached.index()])
        .or_else(|| pick(types[Kind::GttWriteCombined.index()]))
        .or_else(|| pick(types[Kind::Vram.index()]))
        .or_else(|| (allowed != 0).then(|| allowed.trailing_zeros()));
    let Some(ty) = ty else {
        device.destroy_buffer(buffer, None);
        return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
    };
    let mut imp = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
        .host_pointer(host_ptr);
    let res = crate::budget::allocate_memory(
        device,
        &vk::MemoryAllocateInfo::default()
            .allocation_size(req.size.max(size))
            .memory_type_index(ty)
            .push_next(&mut imp),
        crate::budget::Account::Other("umem import probe"),
    );
    if let Ok(m) = res {
        crate::budget::free_memory(device, m);
    }
    device.destroy_buffer(buffer, None);
    res.map(|_| ())
}

pub(crate) fn probe_device(device: &ash::Device, ext: &mut ExtDev, types: &[Option<u32>; 3]) {
    unsafe {
        let Ok(section) = create_section(WIN_GRAN) else {
            return;
        };
        let view = MapViewOfFile3(
            section.0,
            GetCurrentProcess(),
            null(),
            0,
            WIN_GRAN as usize,
            0,
            PAGE_READWRITE,
            null_mut(),
            0,
        );
        if view.Value.is_null() {
            return;
        }
        let sec_res = probe_host_ptr_import(device, &ext.dev, types, view.Value, WIN_GRAN);
        UnmapViewOfFile(view);
        drop(section);
        match sec_res {
            Ok(()) => ext.mapped_host_ok = true,
            Err(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE | vk::Result::ERROR_OUT_OF_HOST_MEMORY) => {
                let priv_ptr = windows_sys::Win32::System::Memory::VirtualAlloc(
                    null(),
                    WIN_GRAN as usize,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                );
                if !priv_ptr.is_null() {
                    let priv_res = probe_host_ptr_import(device, &ext.dev, types, priv_ptr, WIN_GRAN);
                    VirtualFree(priv_ptr, 0, MEM_RELEASE);
                    if priv_res.is_ok() {
                        ext.mapped_host_ok = false;
                    }
                }
            }
            Err(_) => {}
        }
    }
}

pub(crate) fn supports_host_alias(mem: &Memory) -> bool {
    mem.ext.mapped_host_ok
}

type CreateFileMapping2Fn = unsafe extern "system" fn(
    file: HANDLE,
    security_attributes: *const SECURITY_ATTRIBUTES,
    desired_access: u32,
    page_protection: PAGE_PROTECTION_FLAGS,
    allocation_attributes: u32,
    maximum_size: u64,
    name: *const u16,
    extended_parameters: *mut MEM_EXTENDED_PARAMETER,
    parameter_count: u32,
) -> HANDLE;

fn resolve_create_file_mapping2() -> Option<CreateFileMapping2Fn> {
    static FN: OnceLock<Option<CreateFileMapping2Fn>> = OnceLock::new();
    *FN.get_or_init(|| unsafe {
        let kb = GetModuleHandleA(c"kernelbase.dll".as_ptr().cast());
        if kb.is_null() {
            return None;
        }
        let p = GetProcAddress(kb, c"CreateFileMapping2".as_ptr().cast())?;
        Some(std::mem::transmute::<_, CreateFileMapping2Fn>(p))
    })
}

unsafe fn create_section(size: u64) -> Result<Arc<SectionHandle>> {
    let h = if let Some(cfm2) = resolve_create_file_mapping2() {
        cfm2(
            INVALID_HANDLE_VALUE,
            null(),
            FILE_MAP_ALL_ACCESS,
            PAGE_READWRITE,
            SEC_COMMIT,
            size,
            null(),
            null_mut(),
            0,
        )
    } else {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            null(),
            PAGE_READWRITE,
            (size >> 32) as u32,
            size as u32,
            null(),
        )
    };
    if h.is_null() || h == INVALID_HANDLE_VALUE {
        return Err(os_err());
    }
    Ok(Arc::new(SectionHandle(h)))
}

#[derive(Clone, Copy)]
struct Placeholder {
    end: usize,
    alloc_base: usize,
}

#[derive(Clone)]
struct MappedView {
    end: usize,
    alloc_base: usize,
    section: Arc<SectionHandle>,
    off: u64,
    prot: Prot,
}

#[derive(Clone, Copy)]
struct PrivateAlloc {
    end: usize,
    alloc_base: usize,
    vk_owned: bool,
}

#[derive(Default)]
struct VmTracker {
    placeholders: BTreeMap<usize, Placeholder>,
    views: BTreeMap<usize, MappedView>,
    privates: BTreeMap<usize, PrivateAlloc>,
}

fn tracker() -> &'static Mutex<VmTracker> {
    static T: OnceLock<Mutex<VmTracker>> = OnceLock::new();
    T.get_or_init(|| Mutex::new(VmTracker::default()))
}

fn check_64k_aligned(at: usize, len: u64, off: u64) -> Result<()> {
    if len == 0 || (at as u64) % WIN_GRAN != 0 || len % WIN_GRAN != 0 || off % WIN_GRAN != 0 {
        return Err(Error::Invalid(
            "Windows placeholder operations require 64 KiB alignment",
        ));
    }
    Ok(())
}

impl VmTracker {
    fn overlaps_any(&self, start: usize, end: usize) -> bool {
        let ph_hit = self
            .placeholders
            .range(..end)
            .next_back()
            .is_some_and(|(_, p)| p.end > start);
        let vw_hit = self
            .views
            .range(..end)
            .next_back()
            .is_some_and(|(_, v)| v.end > start);
        let pv_hit = self
            .privates
            .range(..end)
            .next_back()
            .is_some_and(|(_, p)| p.end > start);
        ph_hit || vw_hit || pv_hit
    }

    /// Ensures `[dst, dst + len)` is an exact unreplaced placeholder, splitting an enclosing
    /// placeholder with `VirtualFree(..., MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)` if necessary,
    /// and removes `[dst, dst + len)` from `placeholders` so `MapViewOfFile3` can replace it.
    /// Returns the `alloc_base` of the placeholder on success.
    unsafe fn take_placeholder(&mut self, dst: usize, len: usize) -> Result<usize> {
        check_64k_aligned(dst, len as u64, 0)?;
        let end = dst.checked_add(len).ok_or(Error::Invalid("address overflow"))?;
        // The OS's regions are the truth: callers (xmem) split placeholders with VirtualFree
        // themselves. Walk the placeholders that cover [dst, end), back to back.
        let query = |at: usize| -> Result<MEMORY_BASIC_INFORMATION> {
            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            if VirtualQuery(at as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
                return Err(os_err());
            }
            if mbi.State != MEM_RESERVE || mbi.Type != MEM_PRIVATE {
                return Err(Error::Invalid("target range is not a placeholder"));
            }
            Ok(mbi)
        };
        let first = query(dst)?;
        // The placeholder's start is its AllocationBase (each split placeholder is an allocation of its
        // own); BaseAddress is only the queried page (tests/placeholder_probe.rs). Taking BaseAddress
        // left a view that ends where its placeholder ends unsplit at the front: MapViewOfFile3 then
        // failed with error 487 (memory-tests.md, T11).
        let reg_s = first.AllocationBase as usize;
        let alloc_base = first.AllocationBase as usize;
        // RegionSize counts from the queried page (BaseAddress), not from the placeholder's start.
        let mut reg_e = (first.BaseAddress as usize).saturating_add(first.RegionSize);
        let mut pieces = 1;
        while reg_e < end {
            let next = query(reg_e)?;
            reg_e = (next.BaseAddress as usize).saturating_add(next.RegionSize);
            pieces += 1;
        }
        // The tracker forgets what it knew of [reg_s, reg_e); it learns the result below.
        let stale: Vec<usize> = self
            .placeholders
            .range(..reg_e)
            .rev()
            .take_while(|(_, p)| p.end > reg_s)
            .map(|(&k, _)| k)
            .collect();
        for k in stale {
            self.placeholders.remove(&k);
        }
        if traced(dst, len) {
            eprintln!("umem trace: take {dst:#x}+{len:#x}: regions {reg_s:#x}..{reg_e:#x} pieces {pieces} alloc_base {alloc_base:#x} first {:#x}+{:#x}", first.BaseAddress as usize, first.RegionSize);
        }
        if pieces > 1 && VirtualFree(reg_s as *mut c_void, reg_e - reg_s, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) == 0 {
            return Err(os_err());
        }
        if (reg_s < dst || end < reg_e) && VirtualFree(dst as *mut c_void, len, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) == 0 {
            return Err(os_err());
        }
        if traced(dst, len) {
            let after = query(dst);
            eprintln!("umem trace: after split: {:x?}", after.map(|m| (m.BaseAddress as usize, m.RegionSize, m.AllocationBase as usize, m.State, m.Type)));
        }
        if reg_s < dst {
            self.placeholders.insert(reg_s, Placeholder { end: dst, alloc_base });
        }
        if end < reg_e {
            self.placeholders.insert(end, Placeholder { end: reg_e, alloc_base });
        }
        Ok(alloc_base)
    }

    unsafe fn insert_placeholder_and_coalesce(&mut self, start: usize, end: usize, alloc_base: usize) {
        self.placeholders.insert(start, Placeholder { end, alloc_base });

        // Find contiguous placeholders sharing `alloc_base` around `[start, end)`.
        let mut lo = start;
        while let Some((&ps, &p)) = self.placeholders.range(..lo).next_back() {
            if p.end == lo && p.alloc_base == alloc_base {
                lo = ps;
            } else {
                break;
            }
        }
        let mut hi = end;
        while let Some(&p) = self.placeholders.get(&hi) {
            if p.alloc_base == alloc_base {
                hi = p.end;
            } else {
                break;
            }
        }
        if lo < start || hi > end {
            if VirtualFree(lo as *mut c_void, hi - lo, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0 {
                let keys: Vec<usize> = self.placeholders.range(lo..hi).map(|(&k, _)| k).collect();
                for k in keys {
                    self.placeholders.remove(&k);
                }
                self.placeholders.insert(lo, Placeholder { end: hi, alloc_base });
            }
        }
    }

    unsafe fn map_view_internal(
        &mut self,
        section: &Arc<SectionHandle>,
        off: u64,
        len: usize,
        dst: usize,
        prot: Prot,
    ) -> Result<()> {
        if traced(dst, len) {
            eprintln!("umem trace: view {dst:#x}+{len:#x} off {off:#x}");
        }
        let alloc_base = self.take_placeholder(dst, len)?;
        // `osfault` (P1-13 tests): the call's failure made in place of its result; the error path below
        // is the real one.
        let res = if crate::osfault::fails(crate::osfault::Call::MapView) {
            SetLastError(ERROR_NOT_ENOUGH_MEMORY);
            MEMORY_MAPPED_VIEW_ADDRESS { Value: null_mut() }
        } else {
            MapViewOfFile3(
                section.0,
                GetCurrentProcess(),
                dst as *const c_void,
                off,
                len,
                MEM_REPLACE_PLACEHOLDER,
                // Mapped read-write, then given its protection: a view mapped no-access takes no access as
                // its maximum, and opening it later fails (Windows error 87; the title commits no-access
                // and opens later, memory-tests.md).
                PAGE_READWRITE,
                null_mut(),
                0,
            )
        };
        if res.Value.is_null() {
            let err = os_err();
            if traced(dst, len) {
                eprintln!("umem trace: MapViewOfFile3 {dst:#x}+{len:#x} failed: {err}");
            }
            self.insert_placeholder_and_coalesce(dst, dst + len, alloc_base);
            return Err(err);
        }
        if prot != Prot::ReadWrite {
            let mut old: PAGE_PROTECTION_FLAGS = 0;
            if VirtualProtect(dst as *const c_void, len, prot_flags(prot), &mut old) == 0 {
                let err = os_err();
                let _ = UnmapViewOfFile2(GetCurrentProcess(), res, MEM_PRESERVE_PLACEHOLDER);
                self.insert_placeholder_and_coalesce(dst, dst + len, alloc_base);
                return Err(err);
            }
        }
        self.views.insert(
            dst,
            MappedView {
                end: dst + len,
                alloc_base,
                section: Arc::clone(section),
                off,
                prot,
            },
        );
        Ok(())
    }

    unsafe fn unmap_overlapping(&mut self, at: usize, len: usize) -> Result<()> {
        check_64k_aligned(at, len as u64, 0)?;
        let end = at.checked_add(len).ok_or(Error::Invalid("address overflow"))?;
        let hits: Vec<usize> = self
            .views
            .range(..end)
            .rev()
            .take_while(|(_, v)| v.end > at)
            .map(|(&s, _)| s)
            .collect();

        for vs in hits {
            let mv = self.views.remove(&vs).unwrap();
            if traced(vs, mv.end - vs) {
                eprintln!("umem trace: unview {vs:#x}..{:#x} for {at:#x}+{len:#x}
{}", mv.end, std::backtrace::Backtrace::force_capture());
            }
            let addr = MEMORY_MAPPED_VIEW_ADDRESS { Value: vs as *mut c_void };
            // `osfault` (P1-13 tests): the call's failure made in place of its result.
            let unmapped = if crate::osfault::fails(crate::osfault::Call::UnmapView) {
                SetLastError(ERROR_NOT_ENOUGH_MEMORY);
                0
            } else {
                UnmapViewOfFile2(GetCurrentProcess(), addr, MEM_PRESERVE_PLACEHOLDER)
            };
            if unmapped == 0 {
                let err = os_err();
                self.views.insert(vs, mv);
                return Err(err);
            }
            self.insert_placeholder_and_coalesce(vs, mv.end, mv.alloc_base);
            if vs < at {
                self.map_view_internal(&mv.section, mv.off, at - vs, vs, mv.prot)?;
            }
            if end < mv.end {
                let suf_off = mv.off + (end - vs) as u64;
                self.map_view_internal(&mv.section, suf_off, mv.end - end, end, mv.prot)?;
            }
        }
        let p_hits: Vec<usize> = self
            .privates
            .range(..end)
            .rev()
            .take_while(|(_, p)| p.end > at)
            .map(|(&s, _)| s)
            .collect();
        for ps in p_hits {
            let pv = *self.privates.get(&ps).unwrap();
            if pv.vk_owned {
                // Defer VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) until
                // `release_handle` runs after `vkDestroyBuffer` + `vkFreeMemory`, preventing
                // `amdgpu` HMM userptr invalidation from racing with `vkFreeMemory`.
                continue;
            }
            self.privates.remove(&ps);
            if at <= ps && pv.end <= end {
                if VirtualFree(ps as *mut c_void, pv.end - ps, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) == 0 {
                    let err = os_err();
                    self.privates.insert(ps, pv);
                    return Err(err);
                }
                self.insert_placeholder_and_coalesce(ps, pv.end, pv.alloc_base);
            } else {
                let ds = ps.max(at);
                let de = pv.end.min(end);
                if de > ds {
                    VirtualFree(ds as *mut c_void, de - ds, MEM_DECOMMIT);
                }
                self.privates.insert(ps, pv);
            }
        }
        Ok(())
    }
}

/// `XUMA_TRACE_AT=<hex>`: every CPU map/unmap that covers that address is printed.
fn traced(at: usize, len: usize) -> bool {
    static T: OnceLock<usize> = OnceLock::new();
    let t = *T.get_or_init(|| std::env::var("XUMA_TRACE_AT").ok().and_then(|v| usize::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0));
    t != 0 && at <= t && t < at + len
}

pub(crate) unsafe fn map_view(handle: &OsHandle, off: u64, len: u64, at: usize, prot: Prot) -> Result<()> {
    let _t = crate::span!("sys MapViewOfFile3");
    if traced(at, len as usize) {
        eprintln!("umem trace: map_view {at:#x}+{len:#x} off {off:#x}");
    }
    let OsHandle::Section { section, .. } = handle else {
        return Err(Error::Invalid("cannot map view of non-section handle"));
    };
    check_64k_aligned(at, len, off)?;
    let len_usize = usize::try_from(len).map_err(|_| Error::Invalid("length overflow"))?;
    let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    tr.unmap_overlapping(at, len_usize)?;
    // One view per 64 KiB page, as the console maps: a later change of one page (hide, migrate,
    // alias) unmaps that page's view alone, never its neighbours (unmapping a run and mapping
    // its rest again left a moment, and on failure a lasting hole, the title faulted in).
    let mut k = 0usize;
    while k < len_usize {
        tr.map_view_internal(section, off + k as u64, WIN_GRAN as usize, at + k, prot)?;
        k += WIN_GRAN as usize;
    }
    Ok(())
}

/// Unmaps what umem mapped over `[at, at + len)` (placeholders again). A failure is a broken C0
/// invariant (the view stays while the books say unmapped): loud, and returned to the caller so the
/// title's call reports it (audit step 5, D2: the error was discarded).
pub(crate) unsafe fn map_none(at: usize, len: u64) -> Result<()> {
    let _t = crate::span!("sys UnmapViewOfFile2");
    if traced(at, len as usize) {
        eprintln!("umem trace: map_none {at:#x}+{len:#x}");
    }
    if len == 0 {
        return Ok(());
    }
    let Ok(len_usize) = usize::try_from(len) else { return Err(Error::Invalid("unmap length")) };
    let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    let has_view = tr
        .views
        .range(..at.saturating_add(len_usize))
        .next_back()
        .is_some_and(|(_, v)| v.end > at);
    let has_private = tr
        .privates
        .range(..at.saturating_add(len_usize))
        .next_back()
        .is_some_and(|(_, p)| p.end > at);
    if has_view || has_private {
        if let Err(e) = tr.unmap_overlapping(at, len_usize) {
            crate::loud::invariant("C0: an OS unmap failed (the view stays mapped while the books say unmapped)", || format!("{at:#x}+{len:#x}: {e:?}"));
            return Err(e);
        }
    }
    Ok(())
}

pub(crate) unsafe fn protect_range(at: usize, len: usize, prot: Prot) -> Result<()> {
    let _t = crate::span!("sys VirtualProtect");
    // One VirtualProtect cannot span two allocations, and every 64 KiB view is one (`map_view`): the
    // range is changed allocation by allocation (a single call over a run of views failed with
    // Windows error 487: memory-tests.md).
    let end = at.checked_add(len).ok_or(Error::Invalid("address overflow"))?;
    let mut cur = at;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(cur as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
            return Err(os_err());
        }
        let piece_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize).min(end);
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        if VirtualProtect(cur as *const c_void, piece_end - cur, prot_flags(prot), &mut old) == 0 {
            return Err(os_err());
        }
        cur = piece_end;
    }
    Ok(())
}

pub(crate) unsafe fn read_backing(handle: &OsHandle, off: u64, out: &mut [u8]) -> Result<()> {
    let _t = crate::span!("sys read_backing");
    let (ptr, len) = match handle {
        OsHandle::Section { host_ptr, len, .. } => (*host_ptr, *len),
        OsHandle::Private { ptr, len } => (*ptr, *len),
        OsHandle::PlaceholderPrivate { addr, len } => (*addr as *mut u8, *len),
        OsHandle::External { ptr, len } => (*ptr, *len),
        OsHandle::Native { ptr, len } => (*ptr, *len),
        #[cfg(test)]
        OsHandle::Fake(_) => return Err(Error::Invalid("fake handle")),
    };
    if ptr.is_null() || off.checked_add(out.len() as u64).is_none_or(|e| e > len) {
        return Err(Error::Invalid("read_backing out of chunk bounds"));
    }
    std::ptr::copy_nonoverlapping(ptr.add(off as usize), out.as_mut_ptr(), out.len());
    Ok(())
}

pub(crate) unsafe fn hash_sample(handle: &OsHandle, off: u64, len: usize) -> Option<u64> {
    let (ptr, total) = match handle {
        OsHandle::Section { host_ptr, len, .. } => (*host_ptr, *len),
        OsHandle::Private { ptr, len } => (*ptr, *len),
        OsHandle::PlaceholderPrivate { addr, len } => (*addr as *mut u8, *len),
        OsHandle::External { ptr, len } => (*ptr, *len),
        OsHandle::Native { ptr, len } => (*ptr, *len),
        #[cfg(test)]
        OsHandle::Fake(_) => return None,
    };
    if ptr.is_null() || off.checked_add(len as u64).is_none_or(|e| e > total) {
        return None;
    }
    Some(crate::content_hash(ptr.add(off as usize), len))
}

pub(crate) unsafe fn release_handle(handle: OsHandle) {
    match handle {
        OsHandle::Section { host_ptr, .. } => {
            if !host_ptr.is_null() {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: host_ptr as *mut c_void,
                });
            }
        }
        OsHandle::Private { ptr, .. } => {
            if !ptr.is_null() {
                VirtualFree(ptr as *mut c_void, 0, MEM_RELEASE);
            }
        }
        OsHandle::PlaceholderPrivate { addr, len } => {
            let len_usize = usize::try_from(len).unwrap_or(0);
            if len_usize > 0 {
                let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pv) = tr.privates.remove(&addr) {
                    if VirtualFree(addr as *mut c_void, len_usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0 {
                        tr.insert_placeholder_and_coalesce(addr, addr + len_usize, pv.alloc_base);
                    } else {
                        tr.privates.insert(addr, pv);
                    }
                }
            }
        }
        OsHandle::External { .. } => {}
        // Its mapping goes with the memory (vkFreeMemory).
        OsHandle::Native { .. } => {}
        #[cfg(test)]
        OsHandle::Fake(_) => {}
    }
}

/// Reserve address space (`MEM_RESERVE | MEM_RESERVE_PLACEHOLDER`). With `at`, exactly there or fail.
pub fn reserve(at: Option<usize>, len: u64) -> Result<usize> {
    if len == 0 || len % WIN_GRAN != 0 {
        return Err(Error::Invalid("Windows reserve length must be 64 KiB aligned and > 0"));
    }
    if let Some(a) = at {
        if (a as u64) % WIN_GRAN != 0 {
            return Err(Error::Invalid("Windows reserve address must be 64 KiB aligned"));
        }
    }
    let len_usize = usize::try_from(len).map_err(|_| Error::Invalid("length overflow"))?;
    let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(a) = at {
        if tr.overlaps_any(a, a.saturating_add(len_usize)) {
            return Err(Error::Overlap);
        }
    }
    let base_arg = at.map_or(null(), |a| a as *const c_void);
    let p = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            base_arg,
            len_usize,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            null_mut(),
            0,
        )
    };
    if p.is_null() {
        let err = unsafe { GetLastError() };
        if at.is_some() && err == ERROR_INVALID_ADDRESS {
            return Err(Error::Overlap);
        }
        return Err(os_err());
    }
    let addr = p as usize;
    if let Some(a) = at {
        if addr != a {
            unsafe { VirtualFree(p, 0, MEM_RELEASE) };
            return Err(Error::Overlap);
        }
    }
    tr.placeholders.insert(
        addr,
        Placeholder {
            end: addr + len_usize,
            alloc_base: addr,
        },
    );
    Ok(addr)
}

pub(crate) fn now_ns() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    let epoch = EPOCH.get_or_init(std::time::Instant::now);
    epoch.elapsed().as_nanos() as u64
}

pub(crate) fn abort_process() {
    unsafe {
        windows_sys::Win32::System::Threading::TerminateProcess(GetCurrentProcess(), 0xc000_0409);
    }
    std::process::abort();
}

/// Returns `true` when `[addr, addr + len)` is an already-committed private Win32 allocation
/// (e.g. from `XMemVirtualAlloc`) rather than a `umem` placeholder or section view.
/// Gives back the pages of the caller's own committed private range `[addr, addr + len)`, keeping it
/// reserved with no access (GPU-only title memory has no page on the CPU side).
pub(crate) unsafe fn decommit_private(addr: usize, len: u64) -> Result<()> {
    let len_usize = usize::try_from(len).map_err(|_| Error::Invalid("length overflow"))?;
    if VirtualFree(addr as *mut c_void, len_usize, MEM_DECOMMIT) == 0 {
        return Err(os_err());
    }
    Ok(())
}

pub(crate) fn is_committed_private(addr: usize, len: u64) -> bool {
    let Ok(len_usize) = usize::try_from(len) else { return false };
    let Some(end) = addr.checked_add(len_usize) else { return false };
    if len == 0 {
        return false;
    }
    let tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    if tr.overlaps_any(addr, end) {
        return false;
    }
    drop(tr);

    let mut cur = addr;
    while cur < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe {
            VirtualQuery(
                cur as *const c_void,
                &mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if got == 0 || mbi.State != MEM_COMMIT || mbi.Type != MEM_PRIVATE {
            return false;
        }
        let reg_end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
        if reg_end <= cur {
            return false;
        }
        cur = reg_end;
    }
    true
}

/// Whether Windows shows committed memory at `at` (C0 check: a CPU view is committed, a GPU-only
/// view and an unmapped page are not).
pub(crate) fn committed(at: usize) -> bool {
    // SAFETY: plain query of our own address space.
    let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = unsafe { VirtualQuery(at as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) };
    n != 0 && mbi.State == MEM_COMMIT
}

pub(crate) fn check_cpu_view_range(addr: usize, len: u64, off: u64) -> Result<()> {
    check_64k_aligned(addr, len, off)?;
    // A view call changes nothing unless it can map every page (C0; test T10): the whole range must be
    // our reserved address space (a placeholder, or a view or private memory standing in one). A range
    // reaching free address space is refused before any page is unmapped or any book changes.
    let end = addr.checked_add(usize::try_from(len).map_err(|_| Error::Invalid("length overflow"))?).ok_or(Error::Invalid("address overflow"))?;
    // Under the tracker's lock, which every mapping change holds: another thread's transition of a
    // view (unmapped to a placeholder, then mapped) is never seen half done.
    let _tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    let mut at = addr;
    while at < end {
        // SAFETY: plain query of our own address space.
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(at as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return Err(os_err());
        }
        if mbi.State == windows_sys::Win32::System::Memory::MEM_FREE {
            return Err(Error::Invalid("view range reaches address space that is not reserved"));
        }
        at = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize).max(at + 1);
    }
    Ok(())
}

pub(crate) fn needs_64k_suballoc() -> bool {
    true
}

/// Host-pointer imports made so far (every chunk of host memory; none for GPU-only memory).
pub(crate) static HOST_IMPORTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A chunk of VRAM Vulkan allocates, for GPU-only title memory (`Memory::commit_gpu_only`): a
/// device-local type, host-visible (BAR) when the device has one so our own writers (DirectStorage
/// destinations) reach it at the driver's address; bound sparse into the windows like every chunk.
/// No host import: nothing here is the subject of VUID-VkSparseMemoryBind-memory-02731.
pub(crate) unsafe fn make_native_chunk(mem: &Memory, size: u64, account: crate::budget::Account) -> Result<RawChunk> {
    let _t = crate::span!("vk new_native_chunk");
    let _tag = memreport::tag("umem chunk native vram");
    let buffer = mem.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(crate::TITLE_BUFFER_USAGE), None).map_err(Error::from)?;
    let req = mem.device.get_buffer_memory_requirements(buffer);
    let mp = mem.instance.get_physical_device_memory_properties(mem.pdev);
    type F = vk::MemoryPropertyFlags;
    let find = |want: F, not: F| (0..mp.memory_type_count).find(|&i| {
        let f = mp.memory_types[i as usize].property_flags;
        req.memory_type_bits & (1 << i) != 0 && f.contains(want) && !f.intersects(not)
    });
    let amd = F::from_raw(0x40 | 0x80); // DEVICE_COHERENT_AMD | DEVICE_UNCACHED_AMD: not for title memory
    let ty = find(F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, amd).or_else(|| find(F::DEVICE_LOCAL, amd | F::HOST_VISIBLE));
    let Some(ty) = ty else {
        mem.device.destroy_buffer(buffer, None);
        return Err(Error::NoMemoryType(Kind::Vram));
    };
    let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let memory = match crate::budget::allocate_memory(&mem.device, &vk::MemoryAllocateInfo::default().allocation_size(req.size.max(size)).memory_type_index(ty).push_next(&mut flags), account) {
        Ok(m) => m,
        Err(e) => {
            mem.device.destroy_buffer(buffer, None);
            return Err(if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY { Error::OutOfMemory(Kind::Vram) } else { e.into() });
        }
    };
    let fail = |e: vk::Result| {
        mem.device.destroy_buffer(buffer, None);
        crate::budget::free_memory(&mem.device, memory);
        Error::from(e)
    };
    mem.device.bind_buffer_memory(buffer, memory, 0).map_err(fail)?;
    let visible = mp.memory_types[ty as usize].property_flags.contains(F::HOST_VISIBLE);
    let ptr = if visible { mem.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(fail)? as *mut u8 } else { null_mut() };
    let da = mem.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
    Ok(RawChunk { memory, buffer, handle: OsHandle::Native { ptr, len: size }, device_address: da, mem_type: ty, account })
}

unsafe fn import_host_pointer_chunk(
    mem: &Memory,
    kind: Kind,
    size: u64,
    host_ptr: *mut c_void,
    handle: OsHandle,
    account: crate::budget::Account,
) -> Result<RawChunk> {
    use vk::BufferUsageFlags as U;
    let mut ext_buf = vk::ExternalMemoryBufferCreateInfo::default()
        .handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
    let buffer = mem
        .device
        .create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size)
                .usage(
                    U::TRANSFER_SRC
                        | U::TRANSFER_DST
                        | U::SHADER_DEVICE_ADDRESS
                        | U::STORAGE_BUFFER
                        | U::UNIFORM_BUFFER
                        | U::VERTEX_BUFFER
                        | U::INDEX_BUFFER
                        | U::INDIRECT_BUFFER
                        | U::STORAGE_TEXEL_BUFFER
                        | U::UNIFORM_TEXEL_BUFFER,
                )
                .push_next(&mut ext_buf),
            None,
        )
        .map_err(Error::from)?;

    HOST_IMPORTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let req = mem.device.get_buffer_memory_requirements(buffer);
    let mut hp_props = vk::MemoryHostPointerPropertiesEXT::default();
    if let Err(e) = (mem.ext.dev.fp().get_memory_host_pointer_properties_ext)(
        mem.ext.dev.device(),
        vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        host_ptr,
        &mut hp_props,
    )
    .result()
    {
        mem.device.destroy_buffer(buffer, None);
        release_handle(handle);
        return Err(e.into());
    }

    let allowed = hp_props.memory_type_bits & req.memory_type_bits;
    let pick = |cand: Option<u32>| cand.filter(|&i| allowed & (1 << i) != 0);
    let ty = pick(mem.types[kind.index()])
        .or_else(|| match kind {
            Kind::Vram | Kind::GttWriteCombined => {
                pick(mem.types[Kind::GttWriteCombined.index()])
                    .or_else(|| pick(mem.types[Kind::GttCached.index()]))
            }
            Kind::GttCached => pick(mem.types[Kind::GttCached.index()])
                .or_else(|| pick(mem.types[Kind::GttWriteCombined.index()])),
        })
        .or_else(|| (allowed != 0).then(|| allowed.trailing_zeros()));

    let Some(ty) = ty else {
        mem.device.destroy_buffer(buffer, None);
        release_handle(handle);
        return Err(Error::NoMemoryType(kind));
    };

    let alloc_size = req.size.max(size);
    let mut flags = vk::MemoryAllocateFlagsInfo::default()
        .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let mut imp = vk::ImportMemoryHostPointerInfoEXT::default()
        .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT)
        .host_pointer(host_ptr);
    let memory = match crate::budget::allocate_memory(
        &mem.device,
        &vk::MemoryAllocateInfo::default()
            .allocation_size(alloc_size)
            .memory_type_index(ty)
            .push_next(&mut imp)
            .push_next(&mut flags),
        account,
    ) {
        Ok(m) => m,
        Err(e) => {
            mem.device.destroy_buffer(buffer, None);
            release_handle(handle);
            return Err(
                if e == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                    || e == vk::Result::ERROR_OUT_OF_HOST_MEMORY
                {
                    Error::OutOfMemory(kind)
                } else {
                    e.into()
                },
            );
        }
    };

    if let Err(e) = mem.device.bind_buffer_memory(buffer, memory, 0) {
        mem.device.destroy_buffer(buffer, None);
        crate::budget::free_memory(&mem.device, memory);
        release_handle(handle);
        return Err(e.into());
    }
    let da = mem
        .device
        .get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
    Ok(RawChunk {
        memory,
        buffer,
        handle,
        device_address: da,
        mem_type: ty,
        account,
    })
}

/// The start-up probe of the one declared deviation (CONTRACTS C1; VUID-VkSparseMemoryBind-memory-02731):
/// host memory (a section view, as every umem chunk on Windows) bound sparse must show the same bytes to
/// the CPU, through another view of the section (an alias), and to the GPU, both ways, and a remap of
/// the sparse page must show the new page. The driver does not report this as supported (no handle type
/// is compatible with sparse buffers) but implements it; this proves it on the device in hand, before
/// any title page depends on it. Err: what differed. Runs before the renderer exists: it uses the main
/// queue (family `queue_family`, index 0) alone, and the sparse queue.
pub(crate) unsafe fn probe_host_sparse(mem: &Memory) -> std::result::Result<(), String> {
    const PAGE: u64 = WIN_GRAN;
    let dev = &mem.device;
    let section = create_section(2 * PAGE).map_err(|e| format!("section: {e}"))?;
    let view = |_: ()| MapViewOfFile3(section.0, GetCurrentProcess(), null(), 0, (2 * PAGE) as usize, 0, PAGE_READWRITE, null_mut(), 0);
    let (v1, v2) = (view(()), view(()));
    if v1.Value.is_null() || v2.Value.is_null() {
        return Err(format!("section views: error {}", GetLastError()));
    }
    let (p1, p2) = (v1.Value as *mut u32, v2.Value as *mut u32);
    let words = (PAGE / 4) as usize;
    let pat = |tag: u32, i: usize| tag.wrapping_mul(0x9e37_79b9) ^ (i as u32).wrapping_mul(0x85eb_ca6b);

    let mut objs: (vk::Buffer, vk::Buffer, vk::DeviceMemory, vk::DeviceMemory, vk::CommandPool, vk::Fence) = Default::default();
    let r = (|| -> std::result::Result<(), String> {
        let e = |what: &str| { let w = what.to_string(); move |x: vk::Result| format!("{w}: {x}") };
        // The sparse buffer, flagged like the windows.
        let fl = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY
            | if mem.sparse_aliased() { vk::BufferCreateFlags::SPARSE_ALIASED } else { vk::BufferCreateFlags::empty() };
        objs.0 = dev.create_buffer(&vk::BufferCreateInfo::default().size(16 * PAGE).flags(fl).usage(crate::TITLE_BUFFER_USAGE), None).map_err(e("sparse buffer"))?;
        let req = dev.get_buffer_memory_requirements(objs.0);
        // The section imported as host memory, as a chunk is.
        let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
        (mem.ext.dev.fp().get_memory_host_pointer_properties_ext)(dev.handle(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, v1.Value, &mut hp)
            .result().map_err(e("host pointer properties"))?;
        let allowed = hp.memory_type_bits & req.memory_type_bits;
        let ty = mem.types[Kind::GttCached.index()].filter(|&t| allowed & (1 << t) != 0)
            .or_else(|| (allowed != 0).then(|| allowed.trailing_zeros()))
            .ok_or_else(|| format!("no memory type both imports and binds sparse (host {:#x}, sparse {:#x})", hp.memory_type_bits, req.memory_type_bits))?;
        let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT).host_pointer(v1.Value);
        objs.2 = crate::budget::allocate_memory(dev, &vk::MemoryAllocateInfo::default().allocation_size(2 * PAGE).memory_type_index(ty).push_next(&mut imp), crate::budget::Account::Staging)
            .map_err(e("host import"))?;
        // The GPU side: a plain host-visible buffer the GPU copies to and from.
        objs.1 = dev.create_buffer(&vk::BufferCreateInfo::default().size(PAGE).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST), None).map_err(e("readback buffer"))?;
        let rq = dev.get_buffer_memory_requirements(objs.1);
        let rty = mem.types[Kind::GttCached.index()].filter(|&t| rq.memory_type_bits & (1 << t) != 0).ok_or("no host-cached type for the readback")?;
        objs.3 = crate::budget::allocate_memory(dev, &vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(rty), crate::budget::Account::Staging).map_err(e("readback memory"))?;
        dev.bind_buffer_memory(objs.1, objs.3, 0).map_err(e("readback bind"))?;
        let rb = dev.map_memory(objs.3, 0, PAGE, vk::MemoryMapFlags::empty()).map_err(e("readback map"))? as *mut u32;
        objs.4 = dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(mem.queue_family), None).map_err(e("command pool"))?;
        objs.5 = dev.create_fence(&vk::FenceCreateInfo::default(), None).map_err(e("fence"))?;
        let queue = dev.get_device_queue(mem.queue_family, 0);
        let (sparse, readback, host, pool, fence) = (objs.0, objs.1, objs.2, objs.4, objs.5);

        let bind = |moff: u64| -> std::result::Result<(), String> {
            let b = [vk::SparseMemoryBind::default().resource_offset(3 * PAGE).size(PAGE).memory(host).memory_offset(moff)];
            let bb = [vk::SparseBufferMemoryBindInfo::default().buffer(sparse).binds(&b)];
            dev.reset_fences(&[fence]).map_err(e("fence reset"))?;
            dev.queue_bind_sparse(mem.sparse_queue, &[vk::BindSparseInfo::default().buffer_binds(&bb)], fence).map_err(e("vkQueueBindSparse"))?;
            dev.wait_for_fences(&[fence], true, 5_000_000_000).map_err(e("bind wait"))
        };
        let copy = |to_sparse: bool| -> std::result::Result<(), String> {
            let cb = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(e("command buffer"))?[0];
            dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(e("begin"))?;
            let host_to_gpu = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::HOST_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &host_to_gpu, &[], &[]);
            if to_sparse {
                dev.cmd_copy_buffer(cb, readback, sparse, &[vk::BufferCopy { src_offset: 0, dst_offset: 3 * PAGE, size: PAGE }]);
            } else {
                dev.cmd_copy_buffer(cb, sparse, readback, &[vk::BufferCopy { src_offset: 3 * PAGE, dst_offset: 0, size: PAGE }]);
            }
            let gpu_to_host = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &gpu_to_host, &[], &[]);
            dev.end_command_buffer(cb).map_err(e("end"))?;
            dev.reset_fences(&[fence]).map_err(e("fence reset"))?;
            let cbs = [cb];
            let r = dev.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).map_err(e("submit"))
                .and_then(|_| dev.wait_for_fences(&[fence], true, 5_000_000_000).map_err(e("copy wait")));
            dev.free_command_buffers(pool, &cbs);
            r
        };
        let check = |got: *const u32, tag: u32, what: &str| -> std::result::Result<(), String> {
            for i in 0..words {
                let g = std::ptr::read_volatile(got.add(i));
                if g != pat(tag, i) {
                    return Err(format!("{what}: word {i} is {g:#010x}, expected {:#010x}", pat(tag, i)));
                }
            }
            Ok(())
        };

        // 1. CPU write through the alias view -> GPU read through the sparse buffer.
        bind(0)?;
        for i in 0..words { std::ptr::write_volatile(p2.add(i), pat(1, i)); }
        copy(false)?;
        check(rb, 1, "CPU (alias view) -> GPU")?;
        // 2. GPU write through the sparse buffer -> CPU read through the first view.
        for i in 0..words { std::ptr::write_volatile(rb.add(i), pat(2, i)); }
        copy(true)?;
        check(p1, 2, "GPU -> CPU (first view)")?;
        // 3. Remap: the same sparse page bound to the section's second page.
        for i in 0..words { std::ptr::write_volatile(p1.add(words + i), pat(3, i)); }
        bind(PAGE)?;
        copy(false)?;
        check(rb, 3, "after the remap, CPU -> GPU")?;
        Ok(())
    })();
    // Unbound before the memory goes; then everything made here.
    if objs.0 != vk::Buffer::null() && objs.5 != vk::Fence::null() {
        let b = [vk::SparseMemoryBind::default().resource_offset(3 * PAGE).size(PAGE)];
        let bb = [vk::SparseBufferMemoryBindInfo::default().buffer(objs.0).binds(&b)];
        let _ = dev.reset_fences(&[objs.5]);
        if dev.queue_bind_sparse(mem.sparse_queue, &[vk::BindSparseInfo::default().buffer_binds(&bb)], objs.5).is_ok() {
            let _ = dev.wait_for_fences(&[objs.5], true, 5_000_000_000);
        }
    }
    let _ = dev.device_wait_idle();
    if objs.5 != vk::Fence::null() { dev.destroy_fence(objs.5, None); }
    if objs.4 != vk::CommandPool::null() { dev.destroy_command_pool(objs.4, None); }
    if objs.1 != vk::Buffer::null() { dev.destroy_buffer(objs.1, None); }
    if objs.0 != vk::Buffer::null() { dev.destroy_buffer(objs.0, None); }
    if objs.3 != vk::DeviceMemory::null() { crate::budget::free_memory(dev, objs.3); }
    if objs.2 != vk::DeviceMemory::null() { crate::budget::free_memory(dev, objs.2); }
    UnmapViewOfFile(v1);
    UnmapViewOfFile(v2);
    drop(section);
    r
}

pub(crate) unsafe fn make_chunk(mem: &Memory, kind: Kind, size: u64, account: crate::budget::Account) -> Result<RawChunk> {
    let _t = crate::span!("vk new_chunk");
    let _tag = memreport::tag(["umem chunk vram", "umem chunk gtt", "umem chunk gttwc"][kind.index()]);
    let size_usize = usize::try_from(size).map_err(|_| Error::Invalid("chunk size overflow"))?;
    if !mem.ext.mapped_host_ok {
        let ptr = windows_sys::Win32::System::Memory::VirtualAlloc(
            null(),
            size_usize,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        );
        if ptr.is_null() {
            return Err(os_err());
        }
        let handle = OsHandle::Private {
            ptr: ptr as *mut u8,
            len: size,
        };
        return import_host_pointer_chunk(mem, kind, size, ptr, handle, account);
    }
    let section = create_section(size)?;
    let view = MapViewOfFile3(
        section.0,
        GetCurrentProcess(),
        null(),
        0,
        size_usize,
        0,
        PAGE_READWRITE,
        null_mut(),
        0,
    );
    if view.Value.is_null() {
        return Err(os_err());
    }
    let host_ptr = view.Value as *mut u8;
    let handle = OsHandle::Section {
        section,
        host_ptr,
        len: size,
    };
    import_host_pointer_chunk(mem, kind, size, host_ptr as *mut c_void, handle, account)
}

pub(crate) unsafe fn make_private_placeholder_chunk(
    mem: &Memory,
    kind: Kind,
    addr: usize,
    len: u64,
    prot: Prot,
    account: crate::budget::Account,
) -> Result<RawChunk> {
    let _t = crate::span!("vk new_priv_chunk");
    let _tag = memreport::tag(["umem chunk vram", "umem chunk gtt", "umem chunk gttwc"][kind.index()]);
    check_64k_aligned(addr, len, 0)?;
    let len_usize = usize::try_from(len).map_err(|_| Error::Invalid("chunk size overflow"))?;
    let alloc_base = {
        let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
        tr.take_placeholder(addr, len_usize)?
    };
    let p = VirtualAlloc2(
        GetCurrentProcess(),
        addr as *const c_void,
        len_usize,
        MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
        PAGE_READWRITE,
        null_mut(),
        0,
    );
    if p.is_null() || p as usize != addr {
        let err = if p.is_null() {
            os_err()
        } else {
            VirtualFree(p, 0, MEM_RELEASE);
            Error::Overlap
        };
        let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
        tr.insert_placeholder_and_coalesce(addr, addr + len_usize, alloc_base);
        return Err(err);
    }

    let handle = OsHandle::PlaceholderPrivate { addr, len };
    let raw = match import_host_pointer_chunk(mem, kind, len, addr as *mut c_void, handle, account) {
        Ok(raw) => raw,
        Err(e) => {
            VirtualFree(addr as *mut c_void, len_usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
            tr.insert_placeholder_and_coalesce(addr, addr + len_usize, alloc_base);
            return Err(e);
        }
    };

    if prot != Prot::ReadWrite {
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        if VirtualProtect(addr as *const c_void, len_usize, prot_flags(prot), &mut old) == 0 {
            let err = os_err();
            mem.device.destroy_buffer(raw.buffer, None);
            crate::budget::free_memory(&mem.device, raw.memory);
            VirtualFree(addr as *mut c_void, len_usize, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
            tr.insert_placeholder_and_coalesce(addr, addr + len_usize, alloc_base);
            return Err(err);
        }
    }

    let mut tr = tracker().lock().unwrap_or_else(|e| e.into_inner());
    tr.privates.insert(
        addr,
        PrivateAlloc {
            end: addr + len_usize,
            alloc_base,
            vk_owned: true,
        },
    );
    Ok(raw)
}

pub(crate) unsafe fn make_external_chunk(
    mem: &Memory,
    kind: Kind,
    addr: usize,
    len: u64,
    account: crate::budget::Account,
) -> Result<RawChunk> {
    let _t = crate::span!("vk new_ext_chunk");
    let _tag = memreport::tag(["umem chunk vram", "umem chunk gtt", "umem chunk gttwc"][kind.index()]);
    let handle = OsHandle::External {
        ptr: addr as *mut u8,
        len,
    };
    import_host_pointer_chunk(mem, kind, len, addr as *mut c_void, handle, account)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, Memory, MIB};
    use windows_sys::Win32::System::Memory::{MEM_FREE, VirtualAlloc};

    #[test]
    fn test_virtualalloc2_placeholder_split_map_unmap_coalesce() {
        let base = reserve(None, 4 * WIN_GRAN).expect("reserve 256 KiB placeholder");
        let section = unsafe { create_section(4 * WIN_GRAN) }.expect("CreateFileMapping2");
        let mid = base + WIN_GRAN as usize;

        unsafe {
            let mut tr = tracker().lock().unwrap();
            tr.map_view_internal(&section, WIN_GRAN, WIN_GRAN as usize, mid, Prot::ReadWrite)
                .expect("split + MapViewOfFile3 middle");
            assert!(tr.views.contains_key(&mid));
            assert!(tr.placeholders.contains_key(&base));
            assert!(tr.placeholders.contains_key(&(mid + WIN_GRAN as usize)));

            std::ptr::write_volatile(mid as *mut u32, 0xCAFE_BABE);
            assert_eq!(std::ptr::read_volatile(mid as *const u32), 0xCAFE_BABE);

            // Alias the same section offset at `base` (prefix placeholder).
            tr.map_view_internal(&section, WIN_GRAN, WIN_GRAN as usize, base, Prot::ReadWrite)
                .expect("MapViewOfFile3 prefix alias");
            assert_eq!(std::ptr::read_volatile(base as *const u32), 0xCAFE_BABE);

            // Unmap both and verify placeholders coalesce back into one 4 * WIN_GRAN placeholder.
            tr.unmap_overlapping(base, (4 * WIN_GRAN) as usize)
                .expect("unmap + coalesce placeholders");
            assert!(tr.views.range(base..base + (4 * WIN_GRAN) as usize).next().is_none());
            let ph = tr.placeholders.get(&base).expect("coalesced placeholder at base");
            assert_eq!(ph.end, base + (4 * WIN_GRAN) as usize);

            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(
                VirtualQuery(base as *const c_void, &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()),
                0
            );
            assert_eq!(mbi.State, MEM_RESERVE);
            assert!(mbi.RegionSize >= (4 * WIN_GRAN) as usize);

            tr.placeholders.remove(&base);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn test_virtualalloc2_unaligned_placeholder_split_error() {
        let base = reserve(None, 2 * WIN_GRAN).expect("reserve 128 KiB placeholder");
        let section = unsafe { create_section(2 * WIN_GRAN) }.expect("create_section");

        unsafe {
            let mut tr = tracker().lock().unwrap();
            let err_off_addr = tr.map_view_internal(&section, 0, WIN_GRAN as usize, base + 4096, Prot::ReadWrite);
            assert!(matches!(err_off_addr, Err(Error::Invalid(_))), "unaligned address must error");

            let err_len = tr.map_view_internal(&section, 0, 4096, base, Prot::ReadWrite);
            assert!(matches!(err_len, Err(Error::Invalid(_))), "unaligned length must error");

            let err_split = tr.take_placeholder(base + 4096, WIN_GRAN as usize);
            assert!(matches!(err_split, Err(Error::Invalid(_))), "unaligned placeholder split must error");

            tr.placeholders.remove(&base);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }

        let err_res_addr = reserve(Some(base + 4096), WIN_GRAN);
        assert!(matches!(err_res_addr, Err(Error::Invalid(_))), "unaligned reserve addr must error");
        let err_res_len = reserve(None, 4096);
        assert!(matches!(err_res_len, Err(Error::Invalid(_))), "unaligned reserve len must error");
    }

    #[test]
    fn test_create_file_mapping2_and_map_view_of_file3_aliasing() {
        let size = 3 * WIN_GRAN;
        let section = unsafe { create_section(size) }.expect("create_section");
        let host = unsafe {
            MapViewOfFile3(
                section.0,
                GetCurrentProcess(),
                null(),
                0,
                size as usize,
                0,
                PAGE_READWRITE,
                null_mut(),
                0,
            )
        };
        assert!(!host.Value.is_null(), "canonical MapViewOfFile3 failed");
        let host_ptr = host.Value as *mut u32;

        let p1 = reserve(None, size).expect("reserve p1");
        let p2 = reserve(None, WIN_GRAN).expect("reserve p2");
        let handle = OsHandle::Section {
            section: Arc::clone(&section),
            host_ptr: host_ptr.cast(),
            len: size,
        };

        unsafe {
            map_view(&handle, 0, size, p1, Prot::ReadWrite).expect("map 192 KiB view");
            map_view(&handle, WIN_GRAN, WIN_GRAN, p2, Prot::ReadWrite).expect("map 64 KiB alias");

            std::ptr::write_volatile(host_ptr.add((WIN_GRAN as usize) / 4), 0x1357_2468);
            assert_eq!(std::ptr::read_volatile(p2 as *const u32), 0x1357_2468);
            assert_eq!(
                std::ptr::read_volatile((p1 + WIN_GRAN as usize) as *const u32),
                0x1357_2468
            );

            std::ptr::write_volatile(p2 as *mut u32, 0xABCD_EF01);
            assert_eq!(
                std::ptr::read_volatile(host_ptr.add((WIN_GRAN as usize) / 4)),
                0xABCD_EF01
            );

            // Unview the middle 64 KiB of the 192 KiB view; prefix and suffix remain mapped!
            std::ptr::write_volatile(p1 as *mut u32, 0x1111_2222);
            std::ptr::write_volatile((p1 + 2 * WIN_GRAN as usize) as *mut u32, 0x3333_4444);
            map_none(p1 + WIN_GRAN as usize, WIN_GRAN).expect("unview p1 + WIN_GRAN as usize, WIN_GRAN");
            assert_eq!(std::ptr::read_volatile(p1 as *const u32), 0x1111_2222);
            assert_eq!(
                std::ptr::read_volatile((p1 + 2 * WIN_GRAN as usize) as *const u32),
                0x3333_4444
            );
            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(
                (p1 + WIN_GRAN as usize) as *const c_void,
                &mut mbi,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            );
            assert_eq!(mbi.State, MEM_RESERVE);

            map_none(p1, size).expect("unview p1, size");
            map_none(p2, WIN_GRAN).expect("unview p2, WIN_GRAN");
            let mut tr = tracker().lock().unwrap();
            tr.placeholders.remove(&p1);
            tr.placeholders.remove(&p2);
            assert_ne!(VirtualFree(p1 as *mut c_void, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(p2 as *mut c_void, 0, MEM_RELEASE), 0);
            UnmapViewOfFile(host);
            let mut mbi2: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(p1 as *const c_void, &mut mbi2, size_of::<MEMORY_BASIC_INFORMATION>());
            assert_eq!(mbi2.State, MEM_FREE);
        }
    }

    #[test]
    fn test_commit_prot_imported_private_allocation() {
        let mem = Memory::new(Config {
            chunk_size: 16 * MIB,
            vram_headroom: 256 * MIB,
            ..Default::default()
        })
        .expect("Memory::new");
        let len = WIN_GRAN;
        let ptr = unsafe {
            VirtualAlloc(null(), len as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
        } as usize;
        assert_ne!(ptr, 0);
        assert!(is_committed_private(ptr, len));
        mem.host_range(ptr, len);

        let blk = mem
            .commit_prot(Kind::GttCached, ptr, len, Prot::ReadWrite)
            .expect("commit_prot on committed private allocation");
        assert!(mem.gpu_address_of(ptr).is_some());
        unsafe { std::ptr::write_volatile(ptr as *mut u32, 0xFEED_FACE) };
        let mut buf = [0u8; 4];
        mem.read_backing(ptr, &mut buf).expect("read_backing external");
        assert_eq!(u32::from_le_bytes(buf), 0xFEED_FACE);

        // Aliasing a non-section allocation is cleanly rejected.
        let alias = reserve(None, len).unwrap();
        assert!(matches!(mem.view(&blk, 0, len, alias), Err(Error::Invalid(_))));
        unsafe {
            tracker().lock().unwrap().placeholders.remove(&alias);
            VirtualFree(alias as *mut c_void, 0, MEM_RELEASE);
        }

        mem.decommit(&blk).expect("decommit external");
        assert!(mem.gpu_address_of(ptr).is_none());
        // Caller's private Win32 allocation stays valid until the caller calls VirtualFree.
        unsafe {
            assert_eq!(std::ptr::read_volatile(ptr as *const u32), 0xFEED_FACE);
            assert_ne!(VirtualFree(ptr as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }


    #[test]
    fn placeholder_separate_reservations_do_not_coalesce_across_alloc_base() {
        let (a, b) = (0x1800_0000_0000usize..0x2000_0000_0000usize)
            .step_by(0x100_0000)
            .find_map(|cand| {
                let a = reserve(Some(cand), WIN_GRAN).ok()?;
                match reserve(Some(cand + WIN_GRAN as usize), WIN_GRAN) {
                    Ok(b) => Some((a, b)),
                    Err(_) => {
                        unsafe {
                            tracker().lock().unwrap().placeholders.remove(&a);
                            VirtualFree(a as *mut c_void, 0, MEM_RELEASE);
                        }
                        None
                    }
                }
            })
            .expect("reserve two adjacent independent 64 KiB placeholders");
        let sec = unsafe { create_section(WIN_GRAN) }.expect("create_section");
        let h = OsHandle::Section { section: sec, host_ptr: null_mut(), len: WIN_GRAN };
        unsafe {
            map_view(&h, 0, WIN_GRAN, a, Prot::ReadWrite).expect("map first");
            map_view(&h, 0, WIN_GRAN, b, Prot::ReadWrite).expect("map second");
            map_none(a, WIN_GRAN).expect("unview a, WIN_GRAN");
            map_none(b, WIN_GRAN).expect("unview b, WIN_GRAN");
            let mut tr = tracker().lock().unwrap();
            assert_eq!(tr.placeholders.get(&a).map(|p| (p.end, p.alloc_base)), Some((b, a)));
            assert_eq!(tr.placeholders.get(&b).map(|p| (p.end, p.alloc_base)), Some((b + WIN_GRAN as usize, b)));
            tr.placeholders.remove(&a);
            tr.placeholders.remove(&b);
            assert_ne!(VirtualFree(a as *mut c_void, 0, MEM_RELEASE), 0);
            assert_ne!(VirtualFree(b as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn placeholder_private_replace_release_and_coalesce() {
        let base = reserve(None, 3 * WIN_GRAN).expect("reserve 192 KiB placeholder");
        let mid = base + WIN_GRAN as usize;
        unsafe {
            {
                let mut tr = tracker().lock().unwrap();
                let alloc_base = tr.take_placeholder(mid, WIN_GRAN as usize).expect("take middle");
                let p = VirtualAlloc2(
                    GetCurrentProcess(),
                    mid as *const c_void,
                    WIN_GRAN as usize,
                    MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    null_mut(),
                    0,
                );
                assert_eq!(p as usize, mid);
                tr.privates.insert(
                    mid,
                    PrivateAlloc { end: mid + WIN_GRAN as usize, alloc_base, vk_owned: false },
                );
            }
            std::ptr::write_volatile(mid as *mut u32, 0x55AA_1234);
            assert_eq!(std::ptr::read_volatile(mid as *const u32), 0x55AA_1234);

            map_none(mid, WIN_GRAN).expect("unview mid, WIN_GRAN");
            let mut tr = tracker().lock().unwrap();
            assert!(!tr.privates.contains_key(&mid));
            let ph = tr.placeholders.get(&base).expect("coalesced back into base");
            assert_eq!(ph.end, base + (3 * WIN_GRAN) as usize);
            tr.placeholders.remove(&base);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn placeholder_private_vk_owned_defers_virtualfree_until_release_handle() {
        let base = reserve(None, 3 * WIN_GRAN).expect("reserve 192 KiB placeholder");
        let mid = base + WIN_GRAN as usize;
        unsafe {
            {
                let mut tr = tracker().lock().unwrap();
                let alloc_base = tr.take_placeholder(mid, WIN_GRAN as usize).expect("take middle");
                let p = VirtualAlloc2(
                    GetCurrentProcess(),
                    mid as *const c_void,
                    WIN_GRAN as usize,
                    MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    null_mut(),
                    0,
                );
                assert_eq!(p as usize, mid);
                tr.privates.insert(
                    mid,
                    PrivateAlloc { end: mid + WIN_GRAN as usize, alloc_base, vk_owned: true },
                );
            }
            std::ptr::write_volatile(mid as *mut u32, 0xCAFE_55AA);
            map_none(mid, WIN_GRAN).expect("unview mid, WIN_GRAN");
            // Must remain committed until `release_handle` runs (after vkFreeMemory).
            assert_eq!(std::ptr::read_volatile(mid as *const u32), 0xCAFE_55AA);
            assert!(tracker().lock().unwrap().privates.contains_key(&mid));

            release_handle(OsHandle::PlaceholderPrivate { addr: mid, len: WIN_GRAN });
            let mut tr = tracker().lock().unwrap();
            assert!(!tr.privates.contains_key(&mid));
            let ph = tr.placeholders.get(&base).expect("coalesced back into base");
            assert_eq!(ph.end, base + (3 * WIN_GRAN) as usize);
            tr.placeholders.remove(&base);
            assert_ne!(VirtualFree(base as *mut c_void, 0, MEM_RELEASE), 0);
        }
    }
}
