# dxil-spirv (XUMA's version)

XUMA translates DXIL to SPIR-V with [dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv)
(Hans-Kristian Arntzen for Valve Corporation; MIT licence: `LICENSE-MIT` here, upstream `LICENSE.MIT` at the commit in `BASE`, copyright notice kept), with our changes on top: `xuma.patch`
against the upstream commit in `BASE` (submodules at that commit's pins). The change: the wide
root space (`DXIL_SPV_OPTION_WIDE_ROOT_SPACE`: title memory by 64-bit address through one root,
for buffer loads/stores, atomic binop and cmpxchg), used by `xuma-vkshader`'s by-address code
(CONTRACTS.md C2/C7); and every module declares `SignedZeroInfNanPreserve` (NaN, infinities and
signed zeros kept, as on the console's GPU: found by the Vulkan test host, shader-harness.md).

The tool XUMA runs is `dxil-probe` (`runtime/greenfield/vkback/tools/probe.cpp`), linked against
this build and installed with `dxil-spirv-c-shared.dll` in `%USERPROFILE%\.local\share\boxon\vkback\`.

Rebuild (Windows, VS 2022 Build Tools, CMake, Ninja):
1. `git clone --recursive https://github.com/HansKristian-Work/dxil-spirv <dir>`, then in `<dir>`:
   check out the commit in `BASE`, `git submodule update --init --recursive`,
   `git apply <this folder>/xuma.patch`;
2. `pwsh build-dxil-probe.ps1 -Source <dir>`: checks that `<dir>` is `BASE` plus `xuma.patch` and
   nothing else, builds dxil-spirv then dxil-probe, and installs both. The tool carries the
   hashes of its sources and of its library (`dxil-probe --contract`); the runtime refuses to
   start with one built from other sources (`greenfield/translate`, `contract.rs`).

A change to the patch or to probe.cpp changes every translation: the next run re-bakes.
