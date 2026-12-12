//! Function names and source lines of a crash report's frames (dbghelp, with the .pdb beside each
//! module: xuma.exe's own frames, and the other modules' exports where dbghelp finds them), with
//! the functions inlined at each address. Asked at crash time only: dbghelp is initialised at the
//! first report, never before (nothing of it runs in a process that does not crash).
//!
//! A return address is resolved one byte back (the call itself): a call that ends its function
//! returns to the first byte of the next one, which would name the wrong function.

use windows_sys::Win32::System::Diagnostics::Debug::{
    IMAGEHLP_LINEW64, SYMBOL_INFOW, SYMOPT_DEFERRED_LOADS, SYMOPT_LOAD_LINES, SYMOPT_UNDNAME, SymAddrIncludeInlineTrace,
    SymFromAddrW, SymFromInlineContextW, SymGetLineFromAddrW64, SymGetLineFromInlineContextW, SymInitializeW, SymQueryInlineTrace,
    SymSetOptions,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// A resolved address: the function (with the functions inlined there, innermost first) and its
/// source line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Place {
    pub function: String,
    pub file: Option<String>,
    pub line: u32,
}

/// The frame as the report writes it: `name (file:line)`, the file by its last two components.
pub(crate) fn describe(p: &Place) -> String {
    match &p.file {
        Some(f) => {
            let short: Vec<&str> = f.rsplit(['\\', '/']).take(2).collect();
            let short: Vec<&str> = short.into_iter().rev().collect();
            format!("{} ({}:{})", p.function, short.join("/"), p.line)
        }
        None => p.function.clone(),
    }
}

/// The places at `address` (the function, then what is inlined there, innermost first); empty
/// when dbghelp knows nothing of it. `ret`: `address` is a return address (resolved one byte back).
pub(crate) fn places(address: usize, ret: bool) -> Vec<Place> {
    let at = (address - usize::from(ret && address > 0)) as u64;
    if !init() {
        return Vec::new();
    }
    let mut out = Vec::new();
    // SAFETY: dbghelp on this process, initialised above; structures sized as dbghelp asks; one
    // thread at a time (a crash report).
    unsafe {
        let process = GetCurrentProcess();
        let inlined = SymAddrIncludeInlineTrace(process, at);
        if inlined > 0 {
            let (mut ctx, mut index) = (0u32, 0u32);
            if SymQueryInlineTrace(process, at, 0, at, at, &mut ctx, &mut index) != 0 {
                for k in 0..inlined {
                    if let Some(p) = one(process, at, Some(ctx + k)) {
                        out.push(p);
                    }
                }
            }
        }
        if let Some(p) = one(process, at, None) {
            out.push(p);
        }
    }
    out
}

/// dbghelp initialised for this process, once (false when it refuses).
fn init() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        // The .pdb files are looked for beside our executable (a null path would mean the current
        // directory and `_NT_SYMBOL_PATH` only), then where each module's own record says.
        let dir: Vec<u16> = std::env::current_exe()
            .ok()
            .and_then(|e| e.parent().map(|d| d.as_os_str().to_owned()))
            .map(|d| std::os::windows::ffi::OsStrExt::encode_wide(d.as_os_str()).chain([0]).collect())
            .unwrap_or_else(|| vec![0]);
        // SAFETY: plain dbghelp setup of the current process, with a NUL-terminated search path.
        unsafe {
            SymSetOptions(SYMOPT_UNDNAME | SYMOPT_LOAD_LINES | SYMOPT_DEFERRED_LOADS);
            SymInitializeW(GetCurrentProcess(), dir.as_ptr(), 1) != 0
        }
    })
}

/// One place at `at`: the function holding it (`ctx` None) or the one inlined in context `ctx`.
///
/// # Safety
/// dbghelp initialised for `process`.
unsafe fn one(process: windows_sys::Win32::Foundation::HANDLE, at: u64, ctx: Option<u32>) -> Option<Place> {
    const NAME: usize = 512;
    #[repr(C)]
    struct Sym {
        info: SYMBOL_INFOW,
        rest: [u16; NAME],
    }
    // SAFETY: plain data, zeroed as dbghelp expects before it fills it.
    let mut s: Sym = unsafe { std::mem::zeroed() };
    s.info.SizeOfStruct = std::mem::size_of::<SYMBOL_INFOW>() as u32;
    s.info.MaxNameLen = NAME as u32;
    let mut disp = 0u64;
    // SAFETY: the caller's contract; `s` holds the name's room after the structure.
    let named = unsafe {
        match ctx {
            Some(c) => SymFromInlineContextW(process, at, c, &mut disp, &mut s.info),
            None => SymFromAddrW(process, at, &mut disp, &mut s.info),
        }
    } != 0;
    if !named {
        return None;
    }
    let len = (s.info.NameLen as usize).min(NAME);
    // SAFETY: dbghelp wrote `NameLen` characters from `Name` on, into the room that follows.
    let name = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(s.info.Name.as_ptr(), len) });
    // SAFETY: plain data for dbghelp to fill.
    let mut line: IMAGEHLP_LINEW64 = unsafe { std::mem::zeroed() };
    line.SizeOfStruct = std::mem::size_of::<IMAGEHLP_LINEW64>() as u32;
    let mut d32 = 0u32;
    // SAFETY: the caller's contract.
    let lined = unsafe {
        match ctx {
            Some(c) => SymGetLineFromInlineContextW(process, at, c, 0, &mut d32, &mut line),
            None => SymGetLineFromAddrW64(process, at, &mut d32, &mut line),
        }
    } != 0;
    let file = (lined && !line.FileName.is_null()).then(|| {
        // SAFETY: a NUL-terminated wide string dbghelp keeps for the module.
        let n = (0..).take_while(|&k| unsafe { *line.FileName.add(k) } != 0).count();
        String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(line.FileName, n) })
    });
    Some(Place { function: name, file, line: if lined { line.LineNumber } else { 0 } })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[inline(never)]
    fn a_function_to_find() -> usize {
        a_function_to_find as *const () as usize
    }

    #[test]
    fn our_own_frames_are_named_with_their_line() {
        let at = a_function_to_find();
        let p = places(at, false);
        let outer = p.last().expect("the test binary's .pdb is beside it");
        assert!(outer.function.contains("a_function_to_find"), "{p:?}");
        assert!(outer.file.as_deref().is_some_and(|f| f.ends_with("symbols.rs")), "{p:?}");
        assert!(describe(outer).contains("src/symbols.rs:"), "{}", describe(outer));
    }

    #[test]
    fn a_place_is_written_with_its_short_file() {
        let p = Place { function: "xuma_render::tape::Tape::record".into(), file: Some(r"C:\x\runtime\greenfield\render\src\tape.rs".into()), line: 508 };
        assert_eq!(describe(&p), "xuma_render::tape::Tape::record (src/tape.rs:508)");
        assert_eq!(describe(&Place { function: "f".into(), file: None, line: 0 }), "f");
    }
}
