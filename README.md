# XUMA

XUMA (Xbox Unified Memory Architecture) runs a retail Xbox Series title natively on Windows with a
Vulkan renderer: an independent compatibility layer. Nothing of the title is in this repository:
the user supplies the title's files at run time.

* Goal, principles and how to work: [CLAUDE.md](CLAUDE.md) and [AGENTS.md](AGENTS.md).
* State, plan, architecture and contracts: [docs/xuma/](docs/xuma/).

## Layout

| Path | What |
|---|---|
| `runtime/` | The runtime's Cargo workspace: `apps/boxon` (the executable), `crates/boxon-*` (loader, HLE, GPU front end, formats, pipeline), `xtask` (asset policy) |
| `runtime/greenfield/` | Its own workspace: `vkback` (Vulkan renderer, `translate/`: the offline translator), `vkshader` (console shader translation), `umem` (the memory ledger), `frame`, `vicrec`, `vkback-bridge` (the in-process call bridge to umem and vkback), `tools/` |
| `runtime/scripts/xuma/` | Run, watch and comparison scripts |
| `runtime/third_party/dxil-spirv/` | XUMA's patch to dxil-spirv (MIT) and its build script |
| `docs/xuma/` | Design, passes, audits and run reports |

## Build and test

```sh
cd runtime && GLSLC=<glslc.exe> cargo build --release -p boxon
cd runtime/greenfield && GLSLC=<glslc.exe> cargo test --release -p vkback -p umem -p boxon-vkshader --target-dir <dir>
cd runtime/greenfield/vkback/translate && cargo build --release
```

## Licence and provenance

GPL-3.0-or-later ([LICENSE](LICENSE), [runtime/LICENSE](runtime/LICENSE)). XUMA is built from
open-source bases (Victory, Boxon, VKtory, xcl) whose licences, copyrights and attributions it keeps:
[runtime/CREDITS.md](runtime/CREDITS.md). dxil-spirv is by Hans-Kristian Arntzen, MIT licence
([runtime/third_party/dxil-spirv/README.md](runtime/third_party/dxil-spirv/README.md)).

XUMA was developed in the Victory-Native repository and imported here with its history, limited to
XUMA's files: [docs/xuma/migration.md](docs/xuma/migration.md).
