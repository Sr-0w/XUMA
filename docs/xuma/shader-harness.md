# Shader execution harness (design, 2026-12-05)

Step 1 of the shader lowering redesign (PLAN.md, "Shader lowering redesign (architecture C)"):
run translated shaders on Vulkan outside the game and compare two translations bit for bit
(A: current chain, A+ / C: redesigned lowering). Today the translator's semantic tests run DXIL on
D3D12, not the chain XUMA uses (shader-chain-study.md); the frame capture and `vk-replay` predate
the current memory architecture (capture to file removed 2026-11-29, record.rs header).

## Two levels

1. **Instruction-family tests on Vulkan** (unit level, no game data). Small RDNA2 programs per
   family (VALU float/legacy multiply, SALU/scalar branches, EXEC-masked regions, LDS, buffer and
   by-address loads/stores, atomics, subgroup ops, image sample/load/store), translated by both
   lowerings, run through dxil-probe (A) or the SPIR-V backend (C) on the real device with a small
   title window (one buffer as the window, `bias` = its device address), inputs random, outputs
   compared bit for bit, also against a CPU reference where the family has one. Lives in vkback
   (it owns the device, layout.rs, pipejob.rs), as `vk-shtest`.

   Implementation path: the translator's semantic tests (~8.6k lines: valu, waterfall, permlane,
   intersect, rayquery, cube_lod, probe, diff) all go through `emit::host` (`Host::new`,
   `root_signature_for`, `compute_pipeline`, `dispatch(roots, views, samplers, groups)`), which is
   D3D12 (types in the signatures: `ID3D12RootSignature`, `D3D12_SAMPLER_DESC`, `DXGI_FORMAT`). A
   Vulkan host with the same interface (root signature -> vkback layout + push block, views ->
   descriptor buffer / BDA, DXIL -> dxil-probe -> SPIR-V, later the SPIR-V backend) makes every
   existing test run on the chain XUMA uses, and on both lowerings. vkshader dev-depends on vkback
   for it (vkback depends on vkshader; a dev-dependency cycle is allowed). The tests translate with
   the D3D12-host conventions today; on the Vulkan host they translate with `set_vkback_host()`.

2. **Dispatch replay with real inputs** (the PoC shaders). A dispatch reads title memory by address
   anywhere, so a full memory snapshot is out of reach; the page-usage marks give exactly the pages
   one dispatch reads and writes (`BOXON_PAGE_USAGE=1` translation, `VKB_USAGE=1`: read and store
   bitmaps per 64 KiB page, usage.rs, flatviews.rs). Capture, in a diagnostic run, for a watched
   pipeline (container hash): the push block words, the bound descriptor slots' records (and the
   view-table entries they name), and, after the dispatch completes, the read pages' contents
   **as they were before it** (copied in the same submission, before the dispatch) and the stored
   pages after it. Offline: map the read pages into a sparse window at their title addresses,
   rebuild the descriptors, run variant X, compare the stored pages with the captured ones (A must
   reproduce them bit for bit: the check of the harness itself), then run C and compare with A.
   Pages a dispatch reads that another queue writes concurrently are flagged (the capture runs the
   watched dispatch alone, `VKB_SYNC_OPS`-style, in that diagnostic run only).

## Measures per shader (A vs A+ vs C)
Bit-exact outputs (level 1 per family, level 2 per dispatch), `spirv-val`, RGA gfx1101 ISA at the
pipeline's real wave size (wave32 for the compute shaders of the profile), instruction count by
class, VGPR/SGPR and spills, occupancy, then GPU time in game (gpuprof) for the retained variant.

## Order
Level 1 first (no game run, no bake: it gates any lowering change), then level 2's capture in one
diagnostic run grouped with other diagnostics, then the PoC on a5dcdb5a, a47d0bb7, 2dc364df,
e8c96235, c4183d3c, f22a76fc, 6d7fe774.
