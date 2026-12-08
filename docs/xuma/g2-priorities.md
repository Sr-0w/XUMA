# G2: which traversals to lift first (2026-12-08)

The aim is the frame rate: rank the store's 64 programs with traversal loops by what lifting
them would save on the GPU, then prove those first.

## Measured so far

Source: vk159 (2026-12-05), three `gpuprof` frames in the boat scene, every walk on the software
path. The profile's dispatches are serialised by its timestamps, so the numbers rank programs;
they are not totals. The translator has changed since, so the absolute numbers are dated.

| Program | GPU per frame | Dispatches per frame | Loops lifted now (default, C10) |
|---|---|---|---|
| 3592426e | 3.39 ms | 1 | 0 of 8 (2 of 8 with the z3 PoC) |
| f22a76fc | 1.67 ms | 1 | 3 of 5 |
| 6d7fe774 | 0.36 ms | 2 | 0 of 7 (1 of 7 with the z3 PoC) |
| 0873f80d | 0.13 ms | 1 | 3 of 3 |

These four make 5.6 ms of the 16 ms of dispatches the profile lists, and the frame's GPU time
was about 65 ms. 3592426e alone is the costliest compute program of the frame: it is the first
target.

## Limits

* `gpuprof` lists only the costliest pipelines (about 16 compute programs per frame, all above
  0.38 ms). The other RT programs either do not run in the boat scene or cost less; this
  profile cannot tell which.
* One scene. Interiors, night and the city run other programs (the parity run vk251 reached 4
  lifted loops in this route).

## To complete the ranking

One profiling run per scene (the boat save, and saves at other places when the lead provides
them), `gpuprof` listing every dispatch of the 64 RT programs. Each program's row then gives:
* its GPU time per frame and its dispatches;
* its loops lifted.

The lift's own gain per program is measured after it, by the same frames.
