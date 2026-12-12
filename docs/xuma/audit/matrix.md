# Completeness audit: master index (2026-12-12)

Every decoded call (`frame::decode::Call`), every creation (`frame::decode::Create`) and every
other event of the title's stream, with where xuma-render receives it, what runs it, the domain
document that owns it, the reference (what vkback does, lead's scope of 2026-12-12) and the
status. Domain documents: [commands](commands.md), [descriptors](descriptors.md),
[pipelines](pipelines.md), [memory](memory.md), [streaming-rt](streaming-rt.md).

Status: **complete** (runs as the console means it, at parity with vkback or beyond),
**fixed** (a gap found by this audit, fixed on `xuma/audit-commands`, commit in the domain
document), or the owning domain's word.

Receivers: `front` = `render/src/front.rs` `ListBuilder::call_inner` (on a worker, per list);
`renderer` = `render/src/renderer.rs` `Renderer::call` / `create` (front thread, stream order);
`sched` = `render/src/sched.rs` (queue order); `stream` = `render/src/stream.rs` (intake).

## List calls (recorded into a list, built by `front` on the workers)

| Call | Executes on Vulkan | Owner | vkback | Status |
|---|---|---|---|---|
| `ListReset`, `ListResetX` | list begins (initial pipeline); stream restarts the recording | commands | same | complete (ListResetX explicit, 3386fa9) |
| `ListClose` | pass ended | commands | same | complete |
| `Draw`, `DrawIndexed` | `vkCmdDraw(Indexed)` in a dynamic-rendering pass | commands | same | complete |
| `Dispatch` | `vkCmdDispatch`, threads in x pushed (host word 0x106) | commands | same | complete |
| `DispatchX` | groups, or threads (flag 0x20) as whole groups | commands | `dispatch_x` | **fixed** (was dropped) |
| `DispatchMesh` | `vkCmdDrawMeshTasksEXT(x, 1, 1)` | commands | same | complete |
| `DispatchMeshX` | direct: mesh draw of `groups`; count in GPU memory: not run, rule 32 | commands | same | **fixed** (was only counted) |
| `ExecuteIndirect` | draw-only signatures and one plain dispatch native; others: GPU rewrite (sizes held) at the epoch start, then indirect draws/dispatches or generated commands | commands | clamp prologue per epoch | **fixed** (rewrite no longer breaks the pass) |
| `CopyBufferRegion`, `CopyTextureRegion`, `CopyResource`, `Resolve`, `CopyMemory` | copies, ordered by the title's transitions and the Execute boundary | commands (copies' derived side: memory) | copy class: full barriers around | complete (no console ordering behind vkback's bracket) |
| `CopyTextureRegionX`, `CopyResourceX` | nothing: the plain record beside them runs | commands | same | complete |
| `Barrier` | one global memory barrier per call from the D3D12 states; BEGIN_ONLY halves skipped | commands | full barrier | complete (split halves **fixed**) |
| `BarrierGroupsFull` | one global barrier from the sync/access bits; SPLIT halves | commands | full barrier | complete (SPLIT **fixed**) |
| `BarrierGroups` (count only) | full barrier (recordings before the full form only; live always records the full form) | commands | full barrier | complete |
| `Sync` (SyncTop/BottomOfPipeX) | full barrier | commands | full barrier | complete |
| `Write32`, `Write64` | label: every earlier command to the copy and the host, update, copy to the host; timestamps rewritten by the CPU after the list ran | commands | `write_label`, `label_release` | **fixed** (host domain; Write32 with flags wrote nothing) |
| `WaitValue`, `WaitValue64` | `sched` cuts the list at an unmet wait (GPU-side order); a full barrier at the wait | commands | CPU hold released at a present (the hang design) | **fixed** (no barrier at a met wait) |
| `QueryMark` | nothing; results made at the resolve | commands | nothing | complete (parity) |
| `ResolveQueries` | stand-in results (occlusion all passed, statistics 0), timestamps from the clock | commands | same | complete (parity, counted `queries_not_measured`) |
| `Topology`, `Viewports`, `Scissors`, `BlendFactor`, `StencilRef`, `DepthBounds` | dynamic state, on change only | commands | same | complete |
| `IndexBuffer`, `VertexBuffers` | bound on change through the title window | commands | same | complete |
| `Targets` | attachments from target records; one range expanded a descriptor apart | commands | expands the range | **fixed** (only the first target of a range was bound) |
| `ClearRtv`, `ClearDsv` | image clear, or attachment clear in a pass, between attachment/clear-stage barriers | commands | full barriers | **fixed** (narrowed) |
| `SetPipeline` | bound at the next draw/dispatch, on change | commands / pipelines | same | complete |
| `Heaps` | the view heap's start for table offsets | descriptors | same | see descriptors.md |
| `Compute/GraphicsTable`, `Compute/GraphicsConstant(s)`, `Compute/GraphicsView` | the push program fills the block, written on change | commands (push) / descriptors (what a table names) | slot reads | complete (push); descriptors.md |
| `HwRtBuild`, `HwRtCopy` | planned in list order (`rt.rs`), recorded at their place; postbuild answers as labels | streaming-rt | `hwrt_build` | see streaming-rt.md |
| `AllocateUpload` | nothing | commands | nothing | complete (explicit, 3386fa9) |

## Queue and device calls (front thread, stream order)

| Call | Received | Executes | Owner | vkback | Status |
|---|---|---|---|---|---|
| `Execute` | `stream` -> `sched` -> `submit_parts` | lists built in parallel, one submission per run of parts, timeline value; an Execute's first list starts with a full barrier | commands | barrier at every list start | **fixed** (no barrier between Executes) |
| `Signal` | `sched::signal` | title fence answered when the timeline reaches the submission | commands | same | complete |
| `Wait` | `sched::wait` | the queue is held until the fence is met; the next part starts with a barrier | commands | CPU hold released at a present | complete (new design, `sched` tests) |
| `FenceSignal` | `sched::fence_signal` | CPU signal; held queues looked at again | commands | same | complete |
| `Present` | `sched::present` -> `present.rs` | blit of the present plane to the swapchain after the frame's work, paced on completed frames | commands | same | complete (planes and rects: review counts 0 in xr76) |
| `CopyPageMappings`, `CopyPageMappingsRanges` | `renderer::call` -> `on_remap` | page remap released in queue order (map-order protocol) | memory | same protocol | see memory.md |
| `CreateCbv/Srv/Uav/Rtv/Dsv`, `CreateSampler(X)`, `CreatePlacedSrv/Uav`, `CopyDescriptors(Simple)` | ignored by `renderer::call` | the view-table events below carry them | descriptors | slot mirror | see descriptors.md |
| `ViewEntry`, `ViewForget`, `ViewShape`, `ViewPlaced` | `renderer::call` (`table.apply`) | descriptor written once per entry generation; placed table | descriptors | slot mirror | see descriptors.md |
| `PipelineBuilder` | ignored | the creation carries it | pipelines | builder dispatches | see pipelines.md |
| `UnregisterPagePool` | pending (counted) | — | memory | — | see memory.md |

## Creations (`renderer::create`)

| Create | Owner | Status |
|---|---|---|
| `Queue`, `Allocator`, `List`, `ListX`, `Fence` | commands | complete: one Vulkan queue, title fences answered from the timeline |
| `QueryHeap` | commands | complete (parity: results are stand-ins, no pool) |
| `Signature` | commands | complete: decoded to `indirect::Signature`, refused types said aloud |
| `Root` | pipelines | see pipelines.md |
| `Pipeline` | pipelines | see pipelines.md |
| `DescriptorHeap` | descriptors | see descriptors.md |
| `Heap`, `Committed`, `Committed3`, `Placed`, `AtAddress`, `RegisterPagePool` | memory | see memory.md |

## Other events of the stream (`stream.rs`)

| Event | Owner | Status |
|---|---|---|
| `GONE` (an object's last reference) | memory (resources), pipelines (pipelines) | see their documents |
| `MEMORY` / `WRITTEN` (title stores reported) | memory | see memory.md |
| `SYNC` (a CPU store waiting for the GPU) | memory | see memory.md |
| `SLOTS` (slot reads) | descriptors | ignored by design (render-core.md: no slot reads) |
| `FRAME`, `START`, `END` | commands | marks only |

## PE-side list methods (xuma-gpu-vk `list.rs`) not captured

The title's command list table maps every method the title calls; an unmapped one answers
`E_NOTIMPL` and logs "method not implemented". No such line in xr75-xr77 (gameplay). Unmapped
methods include ClearUnorderedAccessView*, SetPredication, FlushPipelineX, FillMemoryWith*X,
Write*TopOfPipeX, Write*BottomOfPipe2X, ResourceBarrierX, OMSetFrontAndBackStencilRef: none is
called by the title (no log line), and vkback had none of them either. `OMSetSampleMaskX` is taken
and ignored, as for vkback (the lead's scope: parity with vkback).
