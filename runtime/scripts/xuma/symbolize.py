"""Symbolize the xuma.exe frames of a crash report offline, with the executable and its .pdb.

usage: python symbolize.py <xuma.exe> <offset> [<offset> ...]
       python symbolize.py <xuma.exe> --report <err.log> [--from-line N]

Offsets are the `xuma.exe+0x...` of the report's frames (hexadecimal). With --report, every
`xuma.exe+0x...` in the crash block of the log (from line N, default the first "unhandled
exception") is resolved. Windows only: dbghelp.dll (SymInitialize, SymLoadModuleExW, SymFromAddrW,
SymGetLineFromAddrW64), the .pdb found beside the executable.
"""
import ctypes
import ctypes.wintypes as wt
import os
import re
import sys

BASE = 0x1_4000_0000
MAX_NAME = 512


class SYMBOL_INFOW(ctypes.Structure):
    _fields_ = [
        ("SizeOfStruct", wt.ULONG), ("TypeIndex", wt.ULONG), ("Reserved", ctypes.c_uint64 * 2),
        ("Index", wt.ULONG), ("Size", wt.ULONG), ("ModBase", ctypes.c_uint64), ("Flags", wt.ULONG),
        ("Value", ctypes.c_uint64), ("Address", ctypes.c_uint64), ("Register", wt.ULONG),
        ("Scope", wt.ULONG), ("Tag", wt.ULONG), ("NameLen", wt.ULONG), ("MaxNameLen", wt.ULONG),
        ("Name", wt.WCHAR * MAX_NAME),
    ]


class IMAGEHLP_LINEW64(ctypes.Structure):
    _fields_ = [("SizeOfStruct", wt.DWORD), ("Key", ctypes.c_void_p), ("LineNumber", wt.DWORD),
                ("FileName", wt.LPWSTR), ("Address", ctypes.c_uint64)]


def symbolizer(exe):
    d = ctypes.WinDLL("dbghelp.dll")
    h = wt.HANDLE(0x5EED)  # any unique value: no process, files only
    d.SymSetOptions.argtypes = [wt.DWORD]
    d.SymInitializeW.argtypes = [wt.HANDLE, wt.LPCWSTR, wt.BOOL]
    d.SymLoadModuleExW.argtypes = [wt.HANDLE, wt.HANDLE, wt.LPCWSTR, wt.LPCWSTR, ctypes.c_uint64, wt.DWORD, ctypes.c_void_p, wt.DWORD]
    d.SymLoadModuleExW.restype = ctypes.c_uint64
    d.SymFromAddrW.argtypes = [wt.HANDLE, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(SYMBOL_INFOW)]
    d.SymGetLineFromAddrW64.argtypes = [wt.HANDLE, ctypes.c_uint64, ctypes.POINTER(wt.DWORD), ctypes.POINTER(IMAGEHLP_LINEW64)]
    d.SymSetOptions(0x2 | 0x10)  # UNDNAME | LOAD_LINES
    if not d.SymInitializeW(h, os.path.dirname(os.path.abspath(exe)), False):
        sys.exit("SymInitialize failed")
    base = d.SymLoadModuleExW(h, None, os.path.abspath(exe), None, BASE, 0, None, 0)
    if not base:
        sys.exit(f"SymLoadModuleEx failed for {exe}")

    d.SymAddrIncludeInlineTrace.argtypes = [wt.HANDLE, ctypes.c_uint64]
    d.SymAddrIncludeInlineTrace.restype = wt.DWORD
    d.SymQueryInlineTrace.argtypes = [wt.HANDLE, ctypes.c_uint64, wt.DWORD, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(wt.DWORD), ctypes.POINTER(wt.DWORD)]
    d.SymFromInlineContextW.argtypes = [wt.HANDLE, ctypes.c_uint64, wt.ULONG, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(SYMBOL_INFOW)]
    d.SymGetLineFromInlineContextW.argtypes = [wt.HANDLE, ctypes.c_uint64, wt.ULONG, ctypes.c_uint64, ctypes.POINTER(wt.DWORD), ctypes.POINTER(IMAGEHLP_LINEW64)]

    def one(addr, ctx):
        # SizeOfStruct is the C struct's, with its one-character name (88 bytes on x64).
        s = SYMBOL_INFOW(SizeOfStruct=88, MaxNameLen=MAX_NAME)
        disp = ctypes.c_uint64(0)
        ok = d.SymFromInlineContextW(h, addr, ctx, ctypes.byref(disp), ctypes.byref(s)) if ctx else d.SymFromAddrW(h, addr, ctypes.byref(disp), ctypes.byref(s))
        name = s.Name if ok else "?"
        line = IMAGEHLP_LINEW64(SizeOfStruct=ctypes.sizeof(IMAGEHLP_LINEW64))
        d32 = wt.DWORD(0)
        got = d.SymGetLineFromInlineContextW(h, addr, ctx, 0, ctypes.byref(d32), ctypes.byref(line)) if ctx else d.SymGetLineFromAddrW64(h, addr, ctypes.byref(d32), ctypes.byref(line))
        where = f"{line.FileName}:{line.LineNumber}" if got else ""
        return name, where

    def resolve(off):
        addr = base + off
        out = []
        # The functions inlined at the address, innermost first, then the one that holds them.
        n = d.SymAddrIncludeInlineTrace(h, addr)
        if n:
            ctx, idx = wt.DWORD(0), wt.DWORD(0)
            if d.SymQueryInlineTrace(h, addr, 0, addr, addr, ctypes.byref(ctx), ctypes.byref(idx)):
                for k in range(n):
                    name, where = one(addr, ctx.value + k)
                    out.append(f"    (inlined) {name}  {where}")
        name, where = one(addr, 0)
        return "\n".join([f"xuma.exe+{off:#x}  {name}  {where}"] + out)

    return resolve


def offsets_in_report(path, first_line):
    lines = open(path, errors="ignore").read().splitlines()
    start = first_line - 1 if first_line else next((i for i, l in enumerate(lines) if "unhandled exception" in l), 0)
    out = []
    for l in lines[start:start + 80]:
        # A frame names its module once; the frames after it in the same module give +0x... only.
        for m in re.finditer(r"(?:(\S+?\.(?:exe|dll))\+|#\d+ \+)(0x[0-9a-fA-F]+)", l):
            out.append((m.group(1), int(m.group(2), 16)))
    return out


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    resolve = symbolizer(a[0])
    if a[1] == "--report":
        first = int(a[a.index("--from-line") + 1]) if "--from-line" in a else 0
        module = None
        for mod, off in offsets_in_report(a[2], first):
            module = mod or module
            print(resolve(off) if module and module.lower() == "xuma.exe" else f"{module}+{off:#x}")
    else:
        for o in a[1:]:
            print(resolve(int(o, 16)))


if __name__ == "__main__":
    main()
