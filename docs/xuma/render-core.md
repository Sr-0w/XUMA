# XUMA render core (`runtime/greenfield/render`, crate `xuma-render`)

A render core written from scratch for XUMA, to replace the imported renderer (`vkback`). It
implements the same boundary, `frame::backend::Backend`, so it plugs in where `vkback` does today.
The old renderer stays wired as the reference until the new one reaches parity; then it is
deleted.

## Why (measured, vk452 at the boat, 2026-12-11)

The renderer thread was busy for the whole frame, about 58 ms for a 57 ms frame:

| Work on the renderer thread | ms a frame |
|---|---|
| Execute, in all | ~41 |
| of which descriptor slots of the Execute (index slots) | ~15 |
| of which recording the title's lists (`run_list`) | ~21 |
| Signal (submission) | ~10 |
| Present (of which pipeline warm-up ~5.8) | ~6 |
| Ray-tracing build plan | ~4.5 |

Descriptors: about 238,000 slot reads a frame reached the renderer after the title-side dedupe.
About 154,000 of them were unchanged and about 84,000 were real writes: the title rewrites its
per-draw tables each frame. Each write ran a per-slot state machine. Making that state machine
parallel did not help (vk292: 1,580 ms against 976 ms serial), because the per-slot state is
written serially.

The comparison layer renders the same scene at about 26 ms of GPU work with the GPU idle 5 %.
It makes every view once and does nothing per slot. That is the design this core adopts.

**Method rule.** As long as the renderer thread is the bottleneck, a GPU-side change cannot show
in fps. GPU changes are judged by GPU time (RGP), never by fps. The tests set aside that way
(pool in VRAM, barriers, compaction) are to be judged again under this rule.

## Architecture

1. **A view is made once** (`views.rs`). A record `[tag, i, generation]` names view-table entry
   `i`. The entry's descriptor lives at a fixed slot, `entries_base + i`, the one the translated
   shaders index. It is written when the entry is made or changed, a view-table event, once per
   generation. Slot reads cost nothing. Inline records (constant and placed views) are made once
   per distinct content, in an arena (`arena.rs`). They are let go when idle and reused only after
   the GPU completed their last reader (`retire.rs`). The title reuses an entry only after the GPU
   completed the readers of its old generation (contract C4), so entry slots are written in place.
2. **Lists are recorded in parallel** (`tape.rs`, `workers.rs`). Without per-slot state, a title
   list depends on no other. It becomes a tape of plain Vulkan-level ops (`Send`, payloads in side
   vectors, no allocation while recording). Persistent workers record the tapes, each with its
   own command pool. The calling thread works too, and indices are balanced through one atomic.
   A panic is reported by index and never hangs a round.
3. **Submissions keep the title's order** (`order.rs`). Recording finishes in any order. A
   reorder ring hands the command buffers on in the title's submission order.

Shader contract: the translator's direct-descriptor mode already reads the record and indexes
`VIEWS_AT + i` for entries. **Target change:** every record names an entry. The title side then
makes constant and placed views as table entries too, so no shader reads a view by address.
In the old direct mode, those by-address reads were the GPU cost (about 50x the by-address
operations) and the hang.

## State

* Built and tested (14 unit tests): `retire`, `arena`, `views` (entries once, inline content
  cache with GPU-safe reuse), `tape` (ops and replay into a command buffer), `workers`
  (persistent pool, ordered outputs, panic isolation), `order`.
* Not built yet, in order:
  1. **Device and descriptor buffers.** Create the device on umem, then a `DescriptorWriter` over
     `VK_EXT_descriptor_buffer` with the translator's set layout.
  2. **The `Backend` front.** Title calls become tapes per list: state tracking per list
     (pipeline, root constants, tables and views as push constants, targets, viewports), passes
     opened and closed from target changes, and barriers from the title's barrier calls. Each list
     keeps its own state only.
  3. **Pipelines.** The translator's SPIR-V, the pipeline cache and background compiles.
  4. **Memory and images.** Title buffers through umem's window; textures, tiling, and render
     targets aliased through the ledger.
  5. **Queues and synchronisation.** Fences, waits and title value waits as GPU-side timeline
     waits; the sparse binds ordered against readers. Nothing is held on the CPU at a present
     (the old C6 release is gone).
  6. **Present, ray tracing, indirect execution, copies, queries.**
  7. **Parity.** Same image as `vkback` (vmatch sheets), STRICT clean. Then switch the default
     and delete `vkback`.
* Every step is measured at the cut scenes and the boat, CPU by the profile and GPU by RGP.
