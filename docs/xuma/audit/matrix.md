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

Console references: H = the console's D3D12 header, D = the kit's reference documentation,
G = the title in Ghidra (read only), R = run counters. Details in [commands.md](commands.md).

| Call | Executes on Vulkan | Owner | Console reference | Status |
|---|---|---|---|---|
| `ListReset`, `ListResetX` | list begins; ResetX flags 2/4: no-sync clears/copies | commands | H, D (reset flags) | **fixed** (flags never reached the list) |
| `ListClose` | pass ended | commands | D3D12 | complete |
| `Draw`, `DrawIndexed`, `DispatchMesh` | draws, mesh draw (x, 1, 1) | commands | D (mesh programs one-dimensional) | complete |
| `Dispatch` | dispatch, threads in x pushed | commands | D3D12 | complete |
| `DispatchX` | groups, or threads (flag 0x20) as whole groups | commands | H, D (dispatch flags) | **fixed** (was dropped) |
| `DispatchMeshX` | plain form: mesh draw; amplification / payload forms refused aloud | commands | H, D (argument meaning); R (never called) | **fixed** (plain form) |
| `ExecuteIndirect` | draw-only and plain dispatch signatures native; others GPU rewrite at the epoch start | commands | D (min(count, max), records as written) | **fixed** (pass no longer broken, no op moved) |
| `CopyBufferRegion`, `CopyTextureRegion`, `CopyResource`, `Resolve`, `CopyMemory` | serialised (full barrier before and after) outside the no-sync copy mode | commands (derived side: memory) | D (driver hints: clears and copies serialised), G (title uses no-sync clears) | **fixed** |
| `CopyTextureRegionX`, `CopyResourceX` | the plain record beside them runs | commands | capture (both recorded) | complete |
| `Barrier` | global barrier from the console's states; split: at BEGIN_ONLY | commands | H (states), D (split barriers immediate at the near side; aliasing) | **fixed** |
| `BarrierGroupsFull` | global barrier from the sync/access bits; SPLIT at its first call | commands | H (sync enum), D | **fixed** |
| `BarrierGroups` (count only) | not captured live; pending in old recordings | commands | capture | complete |
| `Sync` (SyncTop/BottomOfPipeX) | waits for the work its flushes name; IDLE: everything; caches alone: nothing | commands | H (sync flags), D (order of operations) | **fixed** |
| `DriverHint` (DriverHintX) | no-sync clear/copy modes; barrier at each hint | commands | H, D, G | **fixed** (not captured before) |
| `Write32`, `Write64` | label: waits for earlier work; write-back to the host with flush 0x800; timestamps rewritten after the list ran | commands | D (bottom of pipe), H (flags), G (title passes 0x800) | **fixed** |
| `WaitValue`, `WaitValue64` | `sched` cuts at an unmet wait; mask applied; full barrier at the wait | commands | H, D (`(value & mask) cmp ref`) | **fixed** (mask dropped) |
| `QueryMark`, `ResolveQueries` | results as vkback writes them, counted | commands | parity | complete |
| `Topology`, `Viewports`, `Scissors`, `BlendFactor`, `StencilRef`, `DepthBounds` | dynamic state on change | commands | D3D12 | complete |
| `IndexBuffer`, `VertexBuffers` | bound on change through the title window | commands | D3D12 | complete |
| `Targets` | attachments; a range expanded 128 bytes apart | commands | D (single handle range), device increment | **fixed** |
| `ClearRtv`, `ClearDsv` | serialised outside the no-sync clear mode | commands | D (driver hints), G | **fixed** |
| `SetPipeline` | bound at the next draw/dispatch, on change | commands / pipelines | D3D12 | complete |
| `Heaps`, tables, constants, root views | push program, written on change | commands (push) / descriptors | D3D12 | complete |
| `HwRtBuild`, `HwRtCopy` | planned in list order, recorded at their place | streaming-rt | see streaming-rt.md | see streaming-rt.md |
| `AllocateUpload` | nothing | commands | H (allocator call) | complete |

## Queue and device calls (front thread, stream order)

| Call | Executes | Owner | Console reference | Status |
|---|---|---|---|---|
| `Execute` | lists in parallel, one submission per run of parts; no barrier at its boundary | commands | D (no boundary flush on the console) | complete |
| `Signal` | fence answered when the timeline reaches it | commands | D | complete |
| `Wait` | queue held until the fence is met; its next run ordered behind everything submitted | commands | D (queue executes nothing until met) | **fixed** |
| `FenceSignal` | CPU signal; held queues looked at again | commands | D | complete |
| `Present` | blit after the frame's work | commands | D3D12 | complete |
| `CopyPageMappings`, `CopyPageMappingsRanges` | remap released in queue order | memory | see memory.md | see memory.md |
| `CreateCbv/Srv/Uav/Rtv/Dsv`, `CreateSampler(X)`, `CreatePlacedSrv/Uav`, `CopyDescriptors(Simple)`, `ViewEntry`, `ViewForget`, `ViewShape`, `ViewPlaced` | view-table events | descriptors | see descriptors.md | see descriptors.md |
| `PipelineBuilder` | the creation carries it | pipelines | see pipelines.md | see pipelines.md |
| `UnregisterPagePool` | pending | memory | see memory.md | see memory.md |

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
Write*TopOfPipeX, Write*BottomOfPipe2X, ResourceBarrierX, OMSetFrontAndBackStencilRef,
RSSetDepthBiasX: none is called by the title (no log line; for RSSetDepthBiasX also Ghidra: no
call through its table slot loads its float arguments). `OMSetSampleMaskX` is taken
and ignored, as for vkback (the lead's scope: parity with vkback).
