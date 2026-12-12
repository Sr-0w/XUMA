# xuma-debug: diagnostics as an architectural component

Lead, 2026-12-11: diagnostics are a permanent part of XUMA, at the level of umem and the memory
ledger, not a pile of temporary probes. The renderer is still being built: the infrastructure goes
in now, and every new subsystem reports through it from its first line.

What prompted it: one afternoon of frame dumps and contents audits found what days of blind runs
had not (the null placed-texture descriptors behind the black scene, the empty materials, the
exposure running to white). The old corruption G showed its consequences seconds after its cause;
the aim is to reach the **first violation of an invariant**, not the symptom.

## Principles

1. **Never change the renderer's semantics.** With every diagnostic off, the renderer does exactly
   what it does without xuma-debug. Passive diagnostics (traces, rings, counters, captures that
   copy) never alter what the title sees; their only effect may be time, and even that is bounded
   (captures are asynchronous: no queue wait, no encoding on the renderer's thread). The first
   capture implementation blocked the renderer for seconds per dump and the title's 10 s frame
   watchdog crashed it (xr41, xr45): such a diagnostic is a defect.
2. **Invasive diagnostics are labelled.** A visualisation that replaces the picture (wireframe,
   overdraw, magenta for invalid textures, debug views of targets) is flagged `INVASIVE` in its
   switch, in the HUD badge and in every capture it produces.
3. **Near-zero cost when off.** A disabled category costs one relaxed atomic load at the call
   site (`xuma_debug::on(Cat::X)`); records are built only behind it. No allocation, no lock.
4. **Facts and inferences are kept apart.** The title's draw calls, resources, descriptors,
   memory and queue operations are facts. A render target's role (G-buffer albedo, normals,
   lighting), a mesh's LOD, an object's bounding box are **inferences** (from formats, sizes,
   usage order, shader inputs): every report says which it is, and an inference names its rule.
5. **First violation first.** Every invariant check (rule 32, umem's loud failures, the RT book
   audit, the derived registry's checks, validation-layer messages) records into the ring; the
   first violation of a run triggers a ring dump and a capture of the state around it, once.
6. **Modular and independent.** Each category and each tool is enabled on its own, at start
   (environment) or during the run (control channel).

## Components

| Component | What it is | State |
|---|---|---|
| Event ring | Per-category records (time, stream position, timeline value, object ids, a short payload) in a fixed circular buffer; dumped on crash, device loss, first violation, or on request | foundation now |
| Control channel | `XUMA_DEBUG_DIR/ctl`: lines written by a CLI or a script (`capture`, `on <cat>`, `off <cat>`, `viz <mode>`, `select <resource>`), polled at each Present; results and captures written beside it | foundation now |
| Captures | Asynchronous readbacks of render targets, compute outputs, presented image, sampled textures: copies recorded in the submission, a worker waits for the timeline, decodes, writes PNG + statistics (min/max/mean, NaN, Inf), within a memory cap | now (replaces the blocking dumps) |
| Contents audit | Texture contents vs title memory (fingerprints at fill and at capture; empty, stale, unreadable; copies in, fills) | built (dump.rs, audit.rs) |
| Resource tracing | Lifetimes of images, placed textures, buffers, RT structures: made, filled, registered, invalidated (cause), ended; per resource on request (`select`) | next |
| Descriptor tracing | Which descriptors each draw/dispatch read (translated-shader instrumentation into a GPU buffer), null or invalid ones flagged | next (the black loading screens need it) |
| Command and sync tracing | Executes, cuts and holds at value waits, fence waits, signals, presents, with timeline values; GPU breadcrumbs (built: `VKB_BREADCRUMB`) | partial (counters, breadcrumbs) |
| Crash and device-lost dumps | On device loss (built: fault report, in-flight submissions, breadcrumbs), panic, title exception: the ring, the in-flight work, the last captures | foundation now |
| Visualisation modes (INVASIVE) | Present a chosen target or a debug view: depth, normals (inferred), G-buffer targets (inferred roles), render target by id, invalid textures magenta, wireframe, overdraw, bounding boxes (inferred), LOD colour (inferred), BLAS/TLAS and ray hits | later, by need |
| Overlays | CPU/GPU time, memory (umem budget), streaming, synchronisation (holds, waits), on the HUD | later |
| In-game panel | Developer Options in the game window | at the end |

## Control channel

`XUMA_DEBUG_DIR` (a directory) enables the channel. Every Present, the renderer reads `ctl` if it
changed, applies each line, and appends the outcome to `log`. Commands:

* `capture [label]`: an asynchronous capture of the next frame;
* `on <category>` / `off <category>`: event ring categories (`exec`, `wait`, `fill`, `placed`,
  `rt`, `mem`, `present`, `violation`);
* `ring`: dump the ring now;
* later: `viz <mode>`, `select <resource>`, `overlay <name>`.

A run script can drive it with no human: `echo capture boat > $XUMA_DEBUG_DIR/ctl`.

## Differential

The old renderer (vkback) and other translation layers show the title's frames correctly on this
machine. They are a functional reference: the first place where xuma-render's render chain parts
from the reference's, on the same frame of the title, is where the cause is.

* **Pixel history, same format on both sides.**
  * xuma-render: the control line `probe x y [win]; x y [win] ...` probes the next frame
    (render/src/probe.rs, renderer/probe_frame.rs). After every draw, the squares around the
    points of the draw's targets are copied back, and the squares that changed are written to
    `XUMA_DEBUG_DIR/probe-<present>.txt`, op by op. Each op names its pipeline and the pipeline's
    shader hashes.
  * vkback: `<VKB_LIVE_SHOT>.probe` (pixprobe.rs) writes the same lines.
  * The probe is invasive and labelled as such: every draw ends its pass, and the frame is slower.
  * **Watched draws** (`XUMA_PROBE_SHADERS=<hash prefix>,...`, xuma-render): in a probe frame,
    each draw whose shaders match gets `watch ...` lines after the `in e...` and `state ...`
    lines. Each line covers one buffer view among the first 8 records of each bound table, and
    each root view (its first 0x80 bytes). It gives:
    * the title range;
    * the last write over that range in the frame, before the draw, in the order the renderer
      reached the work. A write is one of:
      * a CPU store the page guards saw (guarded blocks only);
      * a buffer or memory copy, with its source address;
      * a texture copy into the buffer's footprint;
      * an immediate write or query resolve;
      * a dispatch or draw through an unordered view over the range;
      * a compute root view inside the same buffer (a candidate: class and length are the
        shader's).
    * the page's synchronisation marks and the derived objects over the range;
    * the first 12 float4 at the draw.

    At the frame's end the same bytes are read again (`watch bytes`: changed since the draw or
    not). One frame later, after a GPU wait, they are read once more and appended to the file
    (`watch next`: changed means animated). With no write seen in the frame, the bytes come
    from an unguarded CPU store or an earlier frame; `watch next` tells which. Off, the
    renderer pays one test per traced list and per `WRITTEN` batch.
  * **CPU against GPU** (watched draws): at the probed frame's end and one frame later, each
    watched view is read through the title's CPU address (`selfread`) and through the GPU (a
    copy from the title window into a readback). `watch view` and `watch next` lines print both,
    each `same`/`changed` against before, and `cpu and gpu SAME` or `DIFFER`.
  * **Statistics.** `stats` lines cover vertex draws (vertices, primitives in and out of the
    clipper, fragments) and mesh draws (task and mesh invocations, primitives, fragments) where
    the device has mesh shader queries; console mesh dispatches (`DispatchMeshX`) are probed too.
  * **Range history** (`XUMA_WATCH_RANGES=0xADDR+0xLEN,...`, greenfield/debug watch.rs): from
    startup, every write and mapping change that touches a range. The reporters:
    * DirectStorage reads and kernel reads (xuma-hle), with the writer's kind;
    * the derived registry's writes: the title side, the guards' notes, the renderer's GPU
      copies and write-backs;
    * the renderer's labels and unordered-view writes, from its lists;
    * the ledger's mapping changes: page, generation, backing, every address that shows it.

    A range keeps its first 512 notes and its last 3584. The probe file prints them (`range i`
    lines), then each page under the range: its physical page, its marks, and its bytes read
    through every address that shows it (`READS DIFFER` when they do not agree), and the number
    of distinct physical pages. Off, every hook is one relaxed atomic load.
* **The comparison.** `runtime/scripts/xuma/probediff.py REFERENCE TEST` matches the two
  histories by shader hashes and target format family; pipeline ids and image ids differ between
  renderers, shader hashes do not. For each point it prints the first reference write the test
  lacks or writes with other values.
* **Next steps.**
  * The divergent op's inputs (views, textures with their title addresses and contents) on both
    sides.
  * A capture of the title's stream and memory, replayed into both renderers offline, so that
    the frame is the same to the byte, not only the same scene.

## Roadmap (in PLAN.md)

1. Now: asynchronous captures; ring with dumps on device loss, panic and first violation;
   control channel; the existing dump, audit and texture check moved onto it.
2. Next, driven by the current problems: descriptor tracing per draw (black loading screens),
   resource lifetime tracing (placed textures, refills), sync tracing (holds, waits).
3. Then visualisation modes and overlays, each when a problem needs it; the in-game panel last.
