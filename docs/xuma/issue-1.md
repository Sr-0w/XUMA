# Issue #1: optimizations of other layers, assessed against XUMA

Source: issue #1, "Investigate measured CPU/streaming optimizations from Bogdy and upstream forks".
References are victory-bogdy at 93467101 and MiniXS b33d725. Ideas only: no title hook, no
replaced shader. For each candidate: XUMA's equivalent, the measured bottleneck, and the
decision. Measures are from vk336, main with streaming by default (2026-12-10).

| Candidate | XUMA's equivalent | Measured | Decision |
|---|---|---|---|
| Title thread priorities (MiniXS b33d725; Bogdy `TITLE_PRIO_CLAMP`, `TITLE_PRIORITIES`) | none: the title's `SetThreadPriority` went straight to the system | to measure in game: which priorities the title asks for, and starvation | **built**: `boxon-hle` kernel `SetThreadPriority`. A priority above *above normal* is held there (time critical passes), and *idle* or *lowest* is lifted to *below normal*. `XUMA_TITLE_PRIORITIES=0` keeps the title's values. Default decided by an A/B on long frames and P95/P99. |
| BCPack AVX2 (Bogdy V1.3, about 1.6x in an isolated benchmark) | the scalar decoder in `boxon-formats` | to measure: the decoder alone, then the DirectStorage threads' CPU time and streaming smoothness (long frames, P95/P99) | open |
| Upload allocation ahead of demand (larp #2578) | the arena's block maker, which makes blocks ahead on its own thread, and the fill ring | fill ring full: 0.05 s per run; 2 new VRAM blocks in a run; reclaim waits: 0.22 s in 3 | **rejected**: no allocation stall to remove |
| Single-flight compilation (Bogdy V1.7) | the bake (every pipeline before the title) and the pipeline cache | in game: 84,206 cache hits, 0 misses, 0 s compiling; "pipeline being made": 0.01 s | **rejected**: nothing to gain in game; cold preparation is the bake's |
| Wait-loop overhead (Bogdy `WAIT_SPIN_CHEAP`) | the title's waits go to the system; no spin layer of ours | no spin in the HLE's wait paths | **rejected**: the cost does not exist here |
| Audio convolution (Bogdy DSP, real FFT) | none: XUMA's DSP does not implement convolution | fidelity, not frame time | **deferred** to the fidelity pass (lead, 2026-12-10) |
| Memory and synchronization review | lifetime.rs ("no predicted serials", umem `reader_open`/`reader_seal`), contract C11 L1-L8, evacuation by fence, block arms in order with GPU writes | the root causes found here (setup flushes taking serials ahead of recorded lists, staging, sparse burial) go beyond what is described there | **done** on main (ea59f5d, ddd84ba, 830da80) |
