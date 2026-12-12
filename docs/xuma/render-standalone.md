# Render core standalone (`xuma-render` without `vkback`)

The new render core (`runtime/greenfield/render`, crate `xuma-render`, selected with `XUMA_RENDER=1`)
replaces the legacy renderer (`runtime/greenfield/vkback`). `xuma-render` itself never depended on
`vkback`, but `greenfield/vkback-bridge` and `apps/xuma` did, pulling `vkback` into every build of
`xuma`.

This change extracts the protocols and shader-store infrastructure shared by both renderers into two
neutral crates (`xuma-liveproto` and `xuma-shaderstore`), re-exports them from `vkback` so the
legacy renderer builds unchanged, and gates `vkback` behind an opt-out Cargo feature (`vkback`, on
by default). A render-only build (`--no-default-features`) compiles and links `xuma` with no
`vkback` crate in its dependency graph.

## 1. Dependency map (before this change)

Neither `crates/xuma-gpu-vk` nor `crates/xuma-hle` depended on `vkback` directly; both reached it
only transitively through `greenfield/vkback-bridge`. Every direct `vkback` reference in the `xuma`
binary's dependency graph came from `greenfield/vkback-bridge` and `apps/xuma`:

| Item | Users | Kind | Disposition |
|---|---|---|---|
| `vkback::cpusync` (`wait`, `done`, `stop`, `set_timeline`, `parse`, `payload`, `what`, `Request`) | `vkback-bridge` (`renderer_xuma`, `renderer_vkback`, `live_sync`, `decoder`), `vkback` | Shared protocol | Moved via `git mv` to `xuma_liveproto::cpusync`; re-exported by `vkback`. |
| `vkback::maporder` (`register`, `applied`, `is_deferred`, `release_and_wait`, `reached`, `take_released`, `stop`, `check`) | `vkback-bridge` (`renderer_xuma`, `renderer_vkback`, `live_remap`, `live_remaps`), `vkback` | Shared protocol | Moved via `git mv` to `xuma_liveproto::maporder`; re-exported by `vkback`. |
| `vkback::texwatch` guard channel (`PAGE`, `UNGUARD`, `GUARD_REQUESTS`, `set_arm_now`, `request_guards`, `take_requests`) | `vkback-bridge` (`renderer_xuma`, `live_arm`, `live_guards`), `vkback` (`TexWatch`) | Shared protocol | Channel extracted to `xuma_liveproto::texwatch`; `vkback::texwatch` re-exports it and keeps `TexWatch`. |
| `vkback::dev::{submit_on, queue_lock}` | `vkback-bridge` (`gpu_run` for `OP_GPU_COPY`/`OP_GPU_FILL`), `vkback` | Shared protocol | Extracted to `xuma_liveproto::queue`; re-exported by `vkback::dev`. |
| `vkback::prio::raise` | `vkback-bridge` (`live_events` renderer thread start), `vkback` | Shared protocol | Moved via `git mv` to `xuma_liveproto::prio`; re-exported by `vkback`. |
| `vkback::lat` (`ev`, `ev_text`, `on`, `now_ns`, `Prof`, `Snap`, `Label`, `thread_lines_with`) | `vkback-bridge` (`live_events`, `watcher`, `live_done`, `renderer_vkback`), `xuma_liveproto::maporder`, `xuma_liveproto::frec`, `vkback` | Shared protocol | Moved via `git mv` to `xuma_liveproto::lat`; `vkback::lat` re-exports it and wires `selfread::line()` into `thread_lines()`. |
| `vkback::frec` (`C`, `add`, `pe_frame`, `Rec`, `Arm`) | `vkback-bridge` (`live_events`, `live_frame`), `vkback` | Shared protocol | Moved via `git mv` to `xuma_liveproto::frec`; re-exported by `vkback`. |
| `vkback::shader` (`store_contract`, `store_name`, `installed_tool`, `default_tool_path`, `Tools`, `Containers`, `PROGRESS`, `checked_meta`, `spirv_words`, etc.) | `apps/xuma` (`precompile`, `vk-store`), `vkback-bridge` (`xuma_translations`, `installed_probe`, `renderer_vkback`), `vkback` | Shader store | Moved via `git mv` (byte-for-byte unchanged) to `xuma_shaderstore::shader`; re-exported by `vkback`. |
| `vkback::fmt` (`input_signature`, DXGI-to-Vulkan tables) | `xuma_shaderstore::shader` (hashed in `interface_source()` and calls `input_signature`), `vkback` | Shader store | Moved via `git mv` (byte-for-byte unchanged) to `xuma_shaderstore::fmt`; re-exported by `vkback`. |
| `vkback::fx` (`FxMap`, `FxSet`, `HashMap`, `HashSet`) | `xuma_shaderstore::{shader, store}`, `vkback` | Shader store | Moved via `git mv` to `xuma_shaderstore::fx`; re-exported by `vkback`. |
| `vkback::shaderdb` (`tr_path`, `check`, `claim`, `Db`, `Kind`, `Write`, `Writer`, `with`, `with_readonly`) | `vkback-bridge` (`xuma_translations`, `renderer_vkback`), `xuma_shaderstore::{shader, store, cli}`, `vkback` | Shader store | Moved via `git mv` to `xuma_shaderstore::shaderdb`; re-exported by `vkback`. |
| `vkback::shaderstore` neutral store API (`dir`, `legacy_dir`, `db_base`, `source_path`, `Entry`, `entries`, `wanted_shaders`, `hash16`, `hex`, `write_created`) | `vkback-bridge` (`xuma_translations`, `renderer_vkback`), `xuma_shaderstore::{canon, cli}`, `vkback` | Shader store | Extracted to `xuma_shaderstore::store`; `vkback::shaderstore` re-exports it and keeps vkback's runtime warm-up (`StartData`, `read_start`, `impl VulkanBackend`). |
| `vkback::storecanon::canon` | `vk-store canon`, `vkback` | Shader store | Moved via `git mv` to `xuma_shaderstore::canon`; re-exported as `vkback::storecanon`. |
| `vkback/src/bin/vk-store.rs` (`seed`, `warm` + `warm_rect_stages`, `import`, `stat`, `gc`, `canon`) | `apps/xuma` (`xuma vk-store`, `precompile`) | Shader store | Extracted to `xuma_shaderstore::cli`. `vk-store.rs` delegates those commands to `xuma_shaderstore::cli` and keeps only `bake-compute` and `bake-pipelines`. |
| `vkback/src/bin/vk-store.rs` (`bake-compute`, `bake-pipelines`) | `apps/xuma` (`xuma vk-store`, `precompile` when `XUMA_RENDER!=1`) | `vkback`-only | Stays in `vkback/src/bin/vk-store.rs` behind `#[cfg(feature = "vkback")]`. Render-only builds use `xuma xuma-warm`. |
| `vkback::live::{Live, Decoder, Decoded}`, `vkback::tmem::TitleMemory`, `vkback::dev::Dev`, `vkback::VulkanBackend`, `vkback::Config` | `vkback-bridge` (`renderer_vkback`, `decoder`) | `vkback`-only | Stays in `vkback`, gated behind `#[cfg(feature = "vkback")]`. `xuma-render` decodes batches directly via `Renderer::batch` and reads `Arc<umem::Memory>`. |
| `vkback::present::set_game_window` | `vkback-bridge` (`live_window`) | `vkback`-only | Stays in `vkback`, gated behind `#[cfg(feature = "vkback")]`. `xuma-render` already uses `xuma_render::present::set_window`. |
| `vkback::slotstable::completed` | `vkback-bridge` (`watcher`) | `vkback`-only | Stays in `vkback`, gated behind `#[cfg(feature = "vkback")]`. `xuma-render` never populates `slotstable`. |
| `vkback::hotkey` (`set_sink`, `key`) | `vkback-bridge` (`renderer_vkback`, `live_hotkey`), `vkback` | `vkback`-only | Stays in `vkback`, gated behind `#[cfg(feature = "vkback")]`. See section 3. |
| `vkback::config_overlay` (`is_open`, `live_pe_outputs`, `nav`, `set_storage_hint`) | `vkback-bridge` (`fill_overlay_outputs`, `live_overlay`), `vkback` | `vkback`-only | Stays in `vkback`, gated behind `#[cfg(feature = "vkback")]`. See section 3. |

## 2. What moved where

Whole files were moved with `git mv` (history kept, `git log --follow`); for files split in two
(`vk-store.rs`, `shaderstore.rs`, `texwatch.rs`, `dev.rs`), `git blame -C` finds the old lines. Moved code is
the old code: no reformatting, comments kept, only `crate::`/`vkback::` paths changed.

### `runtime/greenfield/liveproto` (crate `xuma-liveproto`)

The protocols between the title side (vkback-bridge, xuma-gpu-vk) and a renderer, either one.
Depends on `ash`, `umem`, `windows-sys`.

| File | From | Change |
|---|---|---|
| `cpusync.rs` | `vkback/src/cpusync.rs` | none |
| `maporder.rs` | `vkback/src/maporder.rs` | none |
| `prio.rs` | `vkback/src/prio.rs` | none |
| `lat.rs` | `vkback/src/lat.rs` | `crate::envc!` (vkback's cached env read) replaced by `std::env::var` inside the existing `OnceLock`; `notes::DENSE` is `lat::NOTE_DENSE` (vkback `notes::DENSE` re-exports it); `thread_lines_with(extra)` so vkback's `lat::thread_lines` still adds its `selfread::line()` |
| `frec.rs` | `vkback/src/frec.rs` | `crate::envc!("VKB_FREC_ARM")` replaced by the same once-read in a local `OnceLock` |
| `texwatch.rs` | part of `vkback/src/texwatch.rs` | the guard-request channel (`PAGE`, `UNGUARD`, `GUARD_REQUESTS`, `ARM_NOW`, `set_arm_now`, `request_guards`, `take_requests`, new `arm_now()` getter for vkback's `TexWatch::publish`); `TexWatch` stays in vkback |
| `queue.rs` | part of `vkback/src/dev.rs` | `submit_on`, `queue_lock` (the one queue lock) |

### `runtime/greenfield/shaderstore` (crate `xuma-shaderstore`)

The shader store, its databases, the shader contract, the tools, and the shared `vk-store`
commands. Depends on `ash`, `frame`, `umem`, `xuma-translate`, `blake3`, `rusqlite`, `serde_json`,
`windows-sys`.

| File | From | Change |
|---|---|---|
| `shader.rs`, `shader/tools.rs`, `shader/tests.rs` | `vkback/src/shader*` | none (byte for byte: `interface_source()` hashes `shader.rs`, `shader/tools.rs`, `fmt.rs` into the contract) |
| `fmt.rs` | `vkback/src/fmt.rs` | none (same reason) |
| `fx.rs` | `vkback/src/fx.rs` | none |
| `shaderdb.rs`, `shaderdb/tests.rs` | `vkback/src/shaderdb*` | the writer thread's panic guard was `vkback::xlate::guarded` (counted in xlate's `PANICS`); now the same `catch_unwind`, said through the writer's own `error` (its first error, in its report line) |
| `canon.rs` | `vkback/src/storecanon.rs` | import path |
| `store.rs` | part of `vkback/src/shaderstore.rs` | the store's paths, `Entry`, `entries*`, `wanted_shaders*`, `write_created`, `hash16`, `hex`, `WARM_TAG`, `is_warm_id`, its tests. vkback's `shaderstore.rs` was written back with what is vkback's: `read_start`, `StartData`, `Store`, the `impl VulkanBackend` warm-up, re-exporting the rest |
| `cli.rs` | part of `vkback/src/bin/vk-store.rs` | `seed`, `warm` (with the rectangle stages), `import`, `stat`, `gc`, `canon`, `merge_source`, `resolve_tr_db`, their tests; `run_with(args, extra)` lets a tool add commands |

`vkback/src/bin/vk-store.rs` keeps `bake-compute` and `bake-pipelines` (vkback's pipeline layouts
and builder) and registers them through `cli::run_with`; the shared commands are the module's.
vkback re-exports every moved module under its old path (`vkback::shader`, `vkback::shaderdb`,
`vkback::storecanon`, `vkback::lat`, ...), so vkback and its tools build unchanged.

On disk nothing changes: the same files (`source.sqlite`, `db/tr-<key>.sqlite`), schemas,
`application_id`s and contract key, since the code that names and writes them moved unchanged.

### The feature

- `greenfield/vkback-bridge`: `vkback` is an optional dependency, feature `vkback` (default).
  Without it `renderer()` runs `renderer_xuma`; vkback-only calls are compiled out (see section 3).
- `crates/xuma-gpu-vk`, `crates/xuma-hle` (dev): depend on the bridge with
  `default-features = false`, so the feature is decided by `apps/xuma` alone.
- `apps/xuma`: `default = ["vkback"]`, `vkback = ["dep:vkback", "vkback-bridge/vkback"]`.
  Without it:
  - `main` sets `XUMA_RENDER=1` first thing (xuma-gpu-vk and the precompile read it; they must
    agree that the render core renders) and refuses any other value of `XUMA_RENDER`;
    `XUMA_DIRECT_DESC=1` follows as for any `XUMA_RENDER=1` run;
  - `xuma vk-store` is `xuma_shaderstore::cli::run` (no `bake-*`: usage error);
  - the precompile warms the render core's pipelines (`xuma xuma-warm`), as with `XUMA_RENDER=1`.

Render-only build: `cargo build --release -p xuma --no-default-features`.

## 3. What only vkback has, and what is left to remove it

Compiled out of a render-only build, with what the render path loses:

| Item | Bridge call site | Render-only behaviour | Proposal |
|---|---|---|---|
| `vkback::live::{Live, Decoder, Decoded}`, `vkback::tmem::TitleMemory`, `vkback::dev::Dev`, `vkback::VulkanBackend`, `vkback::Config` | `renderer_vkback`, `decoder` | not built; the render core decodes its batches itself (`Renderer::batch`) and reads `umem::Memory` | none: vkback's own |
| `vkback::present::set_game_window` | `live_window` | only `xuma_render::present::set_window` | none |
| `vkback::slotstable::completed` (C9.4 check) | `watcher` | not called; the render core records nothing into it | if C9.4 is still wanted after vkback, a render-core version of the check, fed by the render core's own reads |
| `vkback::hotkey` (F9 mark, screenshot) | `live_hotkey` | the key is answered, nothing counts it | move the counters to xuma-liveproto and let the render core's present take them, if the hotkeys are wanted |
| `vkback::config_overlay` (F10 overlay, live render scale, fps limit, upscaler) | `fill_overlay_outputs`, `live_overlay` | overlay closed, every value "no change" (scale 0, fps `u32::MAX`, upscaler 0), so the PE side keeps its own settings. With vkback and `XUMA_RENDER=1` today, vkback's overlay state is still read (upscaler 6 by default, `XUMA_UPSCALER`/`XUMA_RENDER_SCALE` overrides): with the defaults the PE side's values are the same | decide whether the render core gets an overlay; until then nothing |

Left before deleting vkback:
1. Parity of the render core (the condition of the whole removal).
2. The items above that are still wanted (hotkeys, overlay, C9.4), each as a render-core design.
3. `greenfield/vkshader` has `vkback` as a dev-dependency for `emit::vkhost_tests` (`vkback::shtest`):
   move that harness onto the render core or a small test host.
4. Then delete `greenfield/vkback`, the feature, the `#[cfg(feature = "vkback")]` branches in
   vkback-bridge and apps/xuma, and the `vk-store` bakers; rename vkback-bridge.

Seen while doing this, not changed (not this work's files):
- `renderer_xuma` answers `SYNC` with `cpusync::done` but never calls `cpusync::set_timeline`
  (vkback does): if the render core ever answers with a non-zero serial, `cpusync::wait` has no
  timeline to wait on.
- The render core submits to the device queue without `xuma_liveproto::queue::queue_lock`, while
  the bridge's `gpu_run` (`OP_GPU_COPY`/`OP_GPU_FILL`) takes it. If both use the same `VkQueue`,
  submissions are not externally synchronised. Not verified which queue each uses.

## 4. Verification (2026-12-12)

- `cargo build --release -p xuma` (default, with vkback) and
  `cargo build --release -p xuma --no-default-features` (render core only) both build.
- `cargo tree -p xuma --no-default-features -i vkback`: "package ID specification `vkback` did
  not match any packages"; `cargo tree -p xuma --no-default-features -e all --target all` lists
  no vkback.
- `xuma contract`: the default build with `XUMA_RENDER=1` and the render-only build both print
  shader contract `7db8cc5948110798` (the key before this change) and find
  `db/tr-7db8cc5948110798.sqlite` of this contract. The render-only build refuses `XUMA_RENDER=0`.
- Tests, `--release`, all pass: xuma-liveproto 5, xuma-shaderstore 20, vkback-bridge (with and
  without `vkback`), vkback lib 204 and its integration tests (budget_sites, direct_contracts,
  live_contracts, memory_contracts 46, vk_replay_cli 5, policy), xuma-gpu-vk 146, xuma-hle 171
  and its integration tests (ledger_publication, no_dll_planting, xmem_pool, xmem_pool_pressure),
  xuma 3. One failure, not from this change: vkback `policy::file_size` reports
  `render/src/front.rs` at 1517 lines, over the 1500 limit (the file is the same on the base).
- Not done: no game run (render-only behaviour in a run, the overlay calls, the precompile through
  `xuma vk-store warm` with the shared `cli`, are checked by build and unit tests only).
