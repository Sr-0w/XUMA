# The xmem memory model on Windows with AMD's own Vulkan driver (2026-12-04)

Question (lead, 2026-12-04): can the title's memory be one GPU address space on Windows, RAM and
VRAM pages reached directly by address, with AMD's official Vulkan driver only (no kernel driver,
no driver patch, no VKD3D-Proton)? If yes, start a direct Vulkan backend on a separate branch.

**Answer: yes, measured.** `greenfield/vk-poc` (standalone, `cargo run --release`, needs `glslc`
through `GLSLC`), output in `poc-2026-12-04.txt`, ISA in `poc-kernel-gfx1101.isa`.

Machine: RX 7800 XT (gfx1101), Ryzen 7 3700X, Adrenalin 26.11.2 (Vulkan driver 2.0.416, API
1.4.359), Windows 11 26300.

## What the driver does (tested, not read off the extension list)

| Need | Result |
|---|---|
| Sparse buffer, no chosen address | up to 1 TiB, 64 KiB pages, memory types 0xf |
| Sparse buffer at a **chosen** address (capture/replay) | 0x2000_0000_0000, 0x4000_0000_0000, 0x7f00_0000_0000: exact |
| Chosen address at or above 2^48 | **refused** (VK_ERROR_UNKNOWN) |
| Capture/replay sparse buffer > 16 GiB | **refused** (32 GiB and up: VK_ERROR_UNKNOWN) |
| 128 GiB title space as 8 back-to-back 16 GiB windows | made; one dispatch reads across a window boundary |
| Title RAM at a fixed address (VirtualAlloc), imported (VK_EXT_external_memory_host) | imported, plain buffer r/w coherent with the CPU |
| ... bound into the window at its title address | GPU at `bias + title`, CPU at `title`: same bytes |
| Section view at a fixed address (MapViewOfFileEx), imported, bound | works (title memory with several addresses) |
| VRAM (device-local, not host-visible) bound in the same window | works; RAM -> VRAM -> RAM by title address |
| Migration RAM -> VRAM -> RAM at an unchanged GPU address | copy + rebind + CPU protect: ~0.5-1.1 ms per MiB (unbatched, fence per step); GPU write seen by the CPU after the move back |
| Unbound page | reads 0, write dropped, device alive (residencyNonResidentStrict) |
| Same RAM at two title addresses (alias) | works, one physical copy |
| ISA of a by-address kernel | `global_load_b32 v, v[a:b], off`: address = bias (SGPR) + title address; no descriptor, no `v_readfirstlane`, no waterfall |
| Read cost through the window vs a plain buffer | stream 387 vs 386 GB/s; random 12976 vs 12943 us (same) |
| Pages bound 64 KiB-shuffled | stream 221 GB/s (-43 %), random x4.4 slower: placement should keep runs contiguous |
| Imported RAM streamed by the GPU through the window | 26.4 GB/s (PCIe 4.0 x16) |

What is **not** possible: a VRAM page at the title's CPU address (no `VK_EXT_map_memory_placed`
on this driver; the CPU can map VRAM only where the driver chooses). So on Windows a page has one
physical home and the CPU reaches it at the title address only while that home is RAM. A
VRAM-placed page is GPU-only: its CPU range is a placeholder or NOACCESS, and a CPU touch moves it
back to RAM (copy, rebind, protect off), place by use. That is the native-like rule, not a
duplicate: one physical page at a time, one GPU address forever.

## The directory disappears

Victory's D3D12 shaders read title memory through the directory (page row, slot, heap view,
per-lane view choice = waterfall; `ACCESS_STATS`: 556k compute / 139k mesh / 101k pixel lookup
sites in the corpus). With the window, a by-address access is one 64-bit add and one global load;
the GPU's page tables do the translation the directory did.

## Existing code (audit, all GPL-3)

* **VKtory greenfield** (vkback + umem, Linux/RADV): the model above with dma-buf BOs at title CPU
  addresses (`mmap MAP_FIXED`), one 128 GiB window at `0xffff_a000_0000_0000`, shaders console ISA
  -> DXIL (our `victory-shader`) -> dxil-spirv (MIT), flat views (64 x 2 GiB descriptors) over the
  window. Most mature renderer.
* **Boxon** = VKtory greenfield repackaged + a native Windows umem (`os_win.rs`: VirtualAlloc2
  placeholders, CreateFileMapping2/MapViewOfFile3, host-pointer import). All its Windows memory is
  host RAM (VRAM kinds included): not place-by-use.
* **VIlkan**: native Vulkan, graphics not implemented. **xmem-Nvidia**: Linux kernel modules.

### Boxon on this machine (`boxon-windows-fixes.patch`, in the audit clone only)

Builds on Windows (MSVC BuildTools for dxil-spirv/dxil-probe, glslc from MSYS2). Unpatched, every
title commit fails `VK_ERROR_UNKNOWN`: it asks for one 128 GiB window above 2^48, both refused by
this driver (table above). Patched:

1. windows of 16 GiB (`WIN_SHIFT` 34), bias `0x2000_0000_0000` on Windows, all 8 made at once;
2. `take_placeholder` reads the OS's regions (xmem splits placeholders itself) and coalesces a run
   of 64 KiB placeholders before one `MapViewOfFile3`.

Result: title memory committed into the windows, vkback starts, **4 title frames presented**
(draws executed) through direct Vulkan on Windows. Then the title crashes in DirectStorage
(`dstorage::into_destination` writes a destination page that is a placeholder, GPU-only pool
memory with no CPU view): exactly the Windows rule above, the CPU touch of a non-RAM page must
bring the page home. Not patched further: it is the design point of our backend, not a Boxon
tweak.

## Direction (branch `vulkan/xmem-windows`, D3D12 branch untouched)

* Base: VKtory/Boxon greenfield renderer (vkback) and translator path (victory-shader -> DXIL ->
  dxil-spirv), the most complete Vulkan renderer of the set, already ours in origin.
* Memory: one title space of 8 x 16 GiB capture/replay sparse windows at 0x2000_0000_0000; every
  page one physical home (imported title RAM, or VRAM), bound at `bias + title`; CPU view only
  for RAM homes; CPU fault on a VRAM home = migrate home (batched, fence-reused); placement by
  use (GPU-only -> VRAM, CPU-touched -> RAM). No Legacy, no permanent duplicate.
* Native Only STRICT invariants carried over (one identity per page, loud failure on anything
  missing, budget/residency accounting).
