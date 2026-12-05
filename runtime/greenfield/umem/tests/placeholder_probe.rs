//! What VirtualQuery reports for split placeholders (the start of a placeholder is what
//! MapViewOfFile3(MEM_REPLACE_PLACEHOLDER) needs; os_win.rs take_placeholder). Prints, asserts the
//! facts the code relies on.
#![cfg(windows)]
use std::ffi::c_void;
use windows_sys::Win32::System::Memory::*;

unsafe fn q(at: usize) -> (usize, usize, usize, u32) {
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    assert!(VirtualQuery(at as *const c_void, &mut m, size_of::<MEMORY_BASIC_INFORMATION>()) != 0);
    (m.BaseAddress as usize, m.AllocationBase as usize, m.RegionSize, m.State)
}

#[test]
fn split_placeholder_regions() {
    const K: usize = 64 << 10;
    unsafe {
        let base = VirtualAlloc2(std::ptr::null_mut(), std::ptr::null(), 8 * K, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, std::ptr::null_mut(), 0) as usize;
        assert!(base != 0);
        // Split [base+2K, base+4K) off as its own placeholder.
        assert!(VirtualFree((base + 2 * K) as *mut c_void, 2 * K, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0);
        for at in [base, base + K, base + 2 * K, base + 3 * K, base + 4 * K, base + 7 * K] {
            let (b, a, r, s) = q(at);
            println!("query {:#x}: base {:#x} alloc {:#x} size {:#x} state {s:#x}", at - base, b - base, a.wrapping_sub(base), r);
        }
        let (b, a, r, _) = q(base + 3 * K);
        assert_eq!(b, base + 3 * K, "BaseAddress is the queried page");
        assert_eq!(a, base + 2 * K, "AllocationBase is the split placeholder's own start");
        assert_eq!(b + r, base + 4 * K, "RegionSize runs to the placeholder's end");
        let (_, a0, r0, _) = q(base + K);
        assert_eq!(a0, base, "the first part keeps the original start");
        assert_eq!(base + K + r0, base + 2 * K);
        VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
    }
}
