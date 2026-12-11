//! Reading title memory from the host side without faulting: the title shares the process, and
//! a page may be unmapped or guarded, so the bytes are read through `ReadProcessMemory`, which
//! fails instead of faulting.

/// Copies `out.len()` bytes at title address `address`; false when they cannot all be read.
pub fn read(address: u64, out: &mut [u8]) -> bool {
    if address == 0 || out.is_empty() {
        return false;
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut read = 0usize;
        // SAFETY: the destination is `out`; the source is only read by the system call, which
        // fails on an unreadable page.
        let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), address as *const core::ffi::c_void, out.as_mut_ptr().cast(), out.len(), &mut read) };
        ok != 0 && read == out.len()
    }
    #[cfg(not(windows))]
    {
        false
    }
}
