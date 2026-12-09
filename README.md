<p align="center">
  <img src="runtime/brand/xuma/logo.png" alt="XUMA" width="520">
</p>

<p align="center">
  <b>Xbox Unified Memory Architecture</b><br>
  An independent compatibility layer that runs a retail Xbox Series title <b>natively on Windows</b>,<br>
  with its own <b>Vulkan</b> renderer, hardware ray tracing and no upscaling.
</p>

<p align="center">
  <img alt="Platform" src="https://img.shields.io/badge/platform-Windows%20x64-0078d4">
  <img alt="Renderer" src="https://img.shields.io/badge/renderer-Vulkan_1.3-ac162c?logo=vulkan&logoColor=white">
  <img alt="Ray tracing" src="https://img.shields.io/badge/ray%20tracing-hardware-76b900">
  <img alt="Language" src="https://img.shields.io/badge/written%20in-Rust-dea584">
  <img alt="License" src="https://img.shields.io/badge/license-GPL--3.0-blue">
  <img alt="Status" src="https://img.shields.io/badge/status-in%20active%20development-orange">
</p>

---

## Why XUMA

A console title is written for one machine: unified memory shared by CPU and GPU, a known GPU
ISA, a known driver, fixed timings. A PC has none of that. XUMA bridges the gap **without
touching the title**:

| | |
|---|---|
| **Native** | The title's own x64 code runs directly on the PC. No emulation of the CPU, no interpreter. |
| **Independent** | Nothing proprietary of the title is in this repository or its artifacts. You bring your own copy; XUMA brings the platform. |
| **Generic** | No per-title hooks, no shader replaced by hash, no hand-made patches. Every fix is a fix of the platform. |
| **Faithful** | The picture is judged against the console, frame by frame. A speed-up that degrades the image does not count. |
| **Correct, visibly** | Every unexpected case is loud and counted. A STRICT mode turns any of them into a hard stop. |

## The goal

> **30 fps or more, stable (P95/P99 too), in real gameplay**
> at native **2560×1440**, the **Xbox Series X** profile, **hardware ray tracing on**,
> **no upscaling, no frame generation**, on a mid-range PC.
>
> 30 fps is the floor, not the ceiling.

Reference machine: AMD Ryzen 7 3700X, AMD Radeon RX 7800 XT, Windows 11.

---

## Architecture

```mermaid
flowchart LR
    subgraph Title["The title (your copy)"]
        T["x64 game code"]
    end

    subgraph Boxon["boxon.exe"]
        L["Loader<br/><sub>boxon-loader</sub>"]
        H["Platform services<br/><sub>boxon-hle: OS, GDK, XAsync,<br/>storage, input, audio</sub>"]
        G["GPU front end<br/><sub>boxon-gpu-vk: command lists,<br/>heaps, fences</sub>"]
    end

    subgraph Renderer["vkback, the Vulkan renderer"]
        R["Recording<br/><sub>parallel list recording,<br/>precise sync</sub>"]
        D["Descriptors<br/><sub>slot store, pass B</sub>"]
        RT["Ray tracing<br/><sub>hardware BVH, RT tables</sub>"]
        P["Present<br/><sub>swapchain, HUD, shots</sub>"]
    end

    U[("umem<br/>the memory ledger<br/><sub>one authority for every page</sub>")]

    subgraph Shaders["Shader chain (offline + cache)"]
        S1["Console GPU ISA"] --> S2["vkshader<br/><sub>structuriser, lowering</sub>"] --> S3["DXIL"] --> S4["dxil-spirv"] --> S5["SPIR-V"] --> S6["Driver ISA"]
    end

    T --> L --> H
    T --> G --> R
    R --> D
    R --> RT
    R --> P
    H <--> U
    G <--> U
    R <--> U
    S5 -.-> R
```

### Key ideas

- **One logical memory, physically optimised.** The console has one pool shared by CPU and GPU.
  XUMA keeps that model for the title. The `umem` ledger is the single authority for every page.
  Underneath, data lives where the PC needs it: system RAM, VRAM, or derived copies with
  generation tokens. Coherence holds by construction, not by polling
  ([ARCHITECTURE.md §13](docs/xuma/ARCHITECTURE.md)).
- **Shaders translated, not replaced.** Each console GPU program is lifted from its ISA,
  structured, lowered to DXIL and compiled to SPIR-V by our patched dxil-spirv, then cached. The
  console's semantics are kept: lane masks, wave behaviour, NaN and signed zeros.
- **Contracts and evidence.** Behaviour is pinned by written contracts
  ([CONTRACTS.md](docs/xuma/CONTRACTS.md)) and integration tests on the real GPU. Every run is
  measured and recorded ([docs/xuma/runs/](docs/xuma/runs/)).

---

## Where we are

### Performance at the reference scene

The reference is a demanding outdoor gameplay scene: open water, ray-traced lighting and
reflections, about 4,000 draws a frame.

```
fps   13.5 ████████████████████████████                                   vk266 (2026-12-08)
      15.3 ████████████████████████████████                               vk274: reserve device skip
      15.7 █████████████████████████████████                              vk285: precise clamp reach
      17.7 █████████████████████████████████████                          vk288: parallel list recording
      30.0 ███████████████████████████████████████████████████████████████ goal
```

| | Now | Goal |
|---|---|---|
| Frame rate | **≈ 17.6 fps** | **≥ 30 fps** |
| CPU per frame | ≈ 52 ms | ≤ 33 ms |
| GPU per frame | ≈ 56 ms (P95 ≈ 58 ms) | ≤ 33 ms |
| Resolution | 2560×1440 native | 2560×1440 native |
| Ray tracing | hardware, on | hardware, on |
| Upscaling / frame generation | none | none |

The title is **playable from boot to gameplay** with hardware RT. STRICT validation runs are clean.

### What works

| Area | State |
|---|---|
| Boot, loading, cinematics, gameplay | ✅ |
| Hardware ray tracing (BVH build, traversal) | ✅ |
| Shader translation (≈ 25,000 programs, all stages) | ✅ cached, re-baked on translator change |
| Memory ledger, derived copies, residency | ✅ |
| Parallel command-list recording | ✅ default |
| DirectStorage-style streaming and BCPack | ✅ |
| In-game HUD (`mini_hud`) and F10 menu | ✅ |
| STRICT mode (every anomaly is fatal) | ✅ clean on the reference scene |

### Being worked on

| Topic | Status |
|---|---|
| **Stability**: an intermittent crash in the title's own code ("crash G") | Narrowed down: label release, parallel pre-pass and XAsync completion races fixed. Being measured. |
| **Stutter**: a long frame every few seconds | The stats line was cut down. A per-frame latency trace is locating the rest. |

---

## What comes next

```mermaid
flowchart TD
    A["Stability<br/>crash G, stutter"] --> B["Pass B v2<br/>descriptors expanded on the GPU<br/><sub>−19 to 21 ms CPU / frame</sub>"]
    A --> C["GPU sync and overlap<br/>fewer barriers, dispatches in parallel"]
    A --> D["Translator efficiency<br/>CARE (done), heavy compute families, wave64"]
    B --> E["Pass A<br/>resolver and placement:<br/>RAM / VRAM / ReBAR aware"]
    C --> F["RT traversal cost"]
    D --> F
    E --> G(["≥ 30 fps, then more"])
    F --> G
```

| Lever | Expected effect | Where |
|---|---|---|
| **Pass B v2.** The card expands the title's descriptor records itself (≈ 72,000 a frame). | CPU −19 to −21 ms / frame | [pass-b.md](docs/xuma/pass-b.md) |
| **GPU overlap.** The title issues ≈ 0.09 barriers per op, XUMA ≈ 0.21. Small dispatches run one after another. | GPU: a third of dispatch time is latency | [xlaudit.md](docs/xuma/xlaudit.md) |
| **Translator.** Lane-mask lowering (CARE, merged), then the heavy compute family and wave64 programs. | GPU: −2 to −8 % on hot programs per step | [xlaudit.md](docs/xuma/xlaudit.md) |
| **Pass A.** One resolver for every access, placement by real use, topology aware. | Memory traffic, CPU | [ARCHITECTURE.md §13](docs/xuma/ARCHITECTURE.md) |

The full plan and its order: [PLAN.md](docs/xuma/PLAN.md). Day-to-day state: [STATE.md](docs/xuma/STATE.md).

---

## Repository layout

| Path | What |
|---|---|
| [`runtime/apps/boxon`](runtime/apps/boxon) | The executable |
| [`runtime/crates/`](runtime/crates) | Loader, platform services (HLE), GPU front end, formats, pipeline |
| [`runtime/greenfield/vkback`](runtime/greenfield/vkback) | The Vulkan renderer, and `translate/`, the offline shader translator |
| [`runtime/greenfield/vkshader`](runtime/greenfield/vkshader) | Console shader translation: structuriser, lowering, DXIL emission |
| [`runtime/greenfield/umem`](runtime/greenfield/umem) | The memory ledger |
| [`runtime/greenfield/tools`](runtime/greenfield/tools) | Profiling and analysis tools (gpuprof, frame recorder) |
| [`runtime/scripts/xuma`](runtime/scripts/xuma) | Run, watch and comparison scripts |
| [`runtime/third_party/dxil-spirv`](runtime/third_party/dxil-spirv) | XUMA's patch to dxil-spirv (MIT) |
| [`docs/xuma`](docs/xuma) | Architecture, contracts, passes, audits, run reports |

## Build and test

Requirements: Windows 11, Rust (stable), the Vulkan SDK's `glslc`, and a GPU with Vulkan 1.3 and
hardware ray tracing.

```sh
# the runtime
cd runtime && GLSLC=<path to glslc.exe> cargo build --release -p boxon

# the offline shader translator
cd runtime/greenfield/vkback/translate && cargo build --release

# tests (renderer, ledger, shader translation; some run on the GPU)
cd runtime/greenfield && GLSLC=<path to glslc.exe> cargo test --release -p vkback -p umem -p boxon-vkshader

# repository policy (nothing proprietary may be committed)
cd runtime && cargo test -p xtask
```

To run, point `runtime/scripts/xuma/run.sh` at your own copy of the title (see
[CLAUDE.md](CLAUDE.md), "Working on XUMA").

## Licence and provenance

GPL-3.0-or-later ([LICENSE](LICENSE)). XUMA is built from open-source bases (Victory, Boxon,
VKtory, xcl). Their licences, copyrights and attributions are kept in
[runtime/CREDITS.md](runtime/CREDITS.md). dxil-spirv is © Hans-Kristian Arntzen for Valve
Corporation, MIT ([licence](runtime/third_party/dxil-spirv/LICENSE-MIT)).

XUMA is not affiliated with or endorsed by Microsoft or by any game publisher. It contains no
game code, assets or keys. You need your own legally obtained copy of the title.

XUMA was developed in the Victory-Native repository and imported here with its history, keeping
only XUMA's files ([migration.md](docs/xuma/migration.md)).
