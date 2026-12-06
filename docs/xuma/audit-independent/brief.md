# Independent memory-architecture audit: brief

## Goal of XUMA
XUMA runs a console title (Xbox Series X build) natively on Windows with a Vulkan renderer: the
title's x64 code runs on the PC, its system calls are implemented (HLE), and its GPU work is
translated to Vulkan. Target: faithful to the console's semantics (memory, GPU, DirectStorage,
Present), 30 fps stable in real gameplay at 2560x1440, Xbox Series X profile, ray tracing on, on an
AMD RX 7800 XT (Windows, AMD driver), with no frame generation and no graphical compromise.
"STRICT Native Only": with `VKB_STRICT=1` every violation of a contract that the code detects (a
"rule-32 error") aborts the run.

## Functional and technical constraints
* Universal, not title-specific: no workaround keyed to this title; no legacy fallback path.
* Faithful to the console: the title's memory (physical pages, virtual mappings, page recycling),
  its GPU work order, DirectStorage requests and completion signals, and Present pacing behave as on
  the console, as far as the title can observe them.
* One physical identity and one source of truth per page of title memory; direct access; no
  permanent copies; explicit migrations; coherence by construction.
* No polling fallback, fixed delay, frame-count or time-based substitute for a real dependency; no
  per-frame budget that shows nothing in place of required data; no global GPU synchronisation
  without justification.
* Never loosen a production invariant to make a test pass; tests should exercise the production
  paths. A broken invariant is loud (rule-32), never silently absorbed.
* Platform: Windows 11, Vulkan 1.3 on the AMD driver (sparse binding, timeline semaphores,
  acceleration structures, descriptor buffers), Windows placeholders and file mapping views
  (MapViewOfFile3/UnmapViewOfFile2/VirtualAlloc2) for the title's address space.

## Contracts
`contracts-statement.md` (this folder): the contracts C0-C8 the implementation is meant to satisfy,
as stated by the project (contract text and owner only).

## Code
`runtime/` of this worktree. The memory chain lives mainly in:
* `runtime/greenfield/umem/` (title memory: pools, chunks, views, sparse binds, ledger, derived
  registry, in-flight tracking, budget, homes);
* `runtime/crates/boxon-hle/src/modules/vk_hle/` (the title's memory calls: xmem, umem glue,
  DirectStorage);
* `runtime/crates/boxon-gpu-vk/` (the title's GPU command stream, queues, Present, descriptors,
  page-mapping copies);
* `runtime/greenfield/vkback/` (the Vulkan renderer: recording, submission, timeline, textures and
  their fills/refreshes/watch, in-place images, descriptors/slots, arena, RT structures, write-back,
  derived-object owners) and its tests (`runtime/greenfield/vkback/tests/`, `umem/tests/`).
Follow the code wherever the chain leads (other crates included).
