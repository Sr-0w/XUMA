# A DirectStorage path without added queueing latency: design (2026-12-06)

vk150 (`XUMA_TEXPATH=1`, docs/xuma/texture-latency.md) located the texture latency upstream of the
renderer: the renderer's share is about 0 ms, while a request waits in our DirectStorage queue a
median of 11 ms, P95 157 ms, max 834 ms before a worker starts it, and a texture's bytes are spread
over its requests (first started -> last done P95 41 s, part of it the title's own progressive
streaming). This file says where that queueing can come from in `boxon-hle dstorage.rs`, what the
console does instead, and the design that removes what we add. **Nothing here is measured beyond
vk150's figures; each cause below has the measurement that confirms or clears it.**

## 1. What the console does, and what we do

| | Console | XUMA today (`dstorage.rs`) |
|---|---|---|
| Decode (zlib, BCPack) | hardware block beside the SSD controller: no title CPU, a fixed pipeline rate | on CPU worker threads (`execute`: `inflate`, `bcpack::decode`) |
| Parallelism | requests run in parallel in the hardware, bounded by the staging buffer | one pool of `available_parallelism()` threads, every stage of a request on one worker (read, inflate, unpack, write, notice) |
| Order | requests of a queue complete in order for status purposes | status in queue order; reads start from the queue's head only; overlapping address destinations in enqueue order (M3) |
| Priority | queues by priority (about 10x per level) | weighted round robin over three classes, counted in bytes (`COST`) |
| Staging | 32 MiB by default, the title can set it | the same gate: a start is refused while the compressed bytes in flight would pass it (`staged`, `refused`) |

Where a request can wait before it starts, in the code:
1. **Every worker is busy decoding.** The pool is as wide as the machine, and the same cores run the
   title's threads, the renderer, the list stage, the bind sender and the fence watcher. A BCPack
   stream is decoded serially (12 or 16 interleaved rANS lanes with a fixed byte schedule and
   back references to the last 256 blocks: `boxon-formats/src/bcpack.rs`), so one large stream holds
   one worker for its whole length. On the console this work costs the title nothing.
2. **The staging gate.** `Lanes::start` refuses a start when `staged + staging > self.staging`
   (32 MiB unless the title set it). The console's gate bounds hardware memory; ours bounds nothing
   real (a worker buffers in host memory) and serialises large requests.
3. **Head-of-line blocking in a queue** (M3's order). Only the head of a queue's waiting reads was
   looked at (`front_free`): one read waiting for bytes a running read still writes held every read
   behind it, whatever they write. **Fixed here** (section 3).
4. **Polls.** `page_list` waits up to 1.5 s in 1 ms steps for a page list "not filled in yet";
   `write_physical` retries with sleeps up to about 1.5 s. A worker held in a poll is a worker less.
5. **Class weights.** A burst of normal-priority bytes delays nothing of a higher class by more
   than one running request per worker, but nothing is kept free for it either.

What separates them in a run: the instrument now reports queue and read latency **per priority
class**, and per texture the title's own pacing against ours (section 4). The scheduler's own debug
summary already counts `staging_waits` and `bcpack_workers` (workers' time on BCPack per second).
Missing, to add with the scheduler change: for each start, why it was not earlier (no free worker,
staging gate, overlap), as three counters and three wait-time sums.

## 2. The design

One rule: a request's latency is its I/O plus its decode at a rate that does not depend on what the
title's CPU is doing, as on the console. Queueing that the console does not have is removed; order
that the console has is kept.

### 2.1 Stages with their own executors
A request is three pieces of work with different resources: read (the SSD: asynchronous, many in
flight), decode (CPU or GPU), write + notice (memory, the ledger). Today one worker carries a request
through all three, so a worker waiting on the disk or in a poll is not decoding, and a worker
decoding cannot start a read.
* **Read**: overlapped reads (`ReadFile` with `OVERLAPPED` on a completion port; the files are opened
  for it), as many in flight as the staging allows. No thread per read.
* **Decode**: a pool sized for decode alone (2.2), fed by completed reads, by class.
* **Write and notice**: where the destination is ready. A destination that is not (page list not
  filled in, pages not mapped) **waits for the ledger's transition for those pages**, not in a 1 ms
  poll on a worker: the request parks, its worker goes on, the transition wakes it (the same stream
  the derived registry reads; the lease of M3 is taken when it lands).

### 2.2 Workers and priority by request class
* The decode pool is not "all logical cores": the title's hot threads and the renderer need theirs.
  Its width is a setting derived from the machine (physical cores minus the title's measured busy
  threads), and its threads run below the title's threads in OS priority for the low and normal
  classes: on the console decode never preempts the title.
* A high-priority queue (the title's own choice: `priority` of the queue's description) gets **reserved
  capacity**: low and normal requests never occupy the last R decode workers. A high request then
  waits for no running bulk decode. R comes from the measured share of high-class bytes.
* Within a class the lanes keep their byte round robin; between classes the 10x weights stay (they
  are the console's).
* The staging gate is kept **as the title set it** for the read stage (compressed bytes in flight),
  because the title sizes its batches on it; it no longer delays decode.

### 2.3 Decoding on the GPU
The console has hardware decode; the PC's equivalent for texture data is the GPU.
* **BCPack.** One stream is serial (the lanes share one input through a fixed schedule, and a block
  refers to the 256 before it), so a stream is one thread of work. The gain on a GPU is across
  streams: a scene change queues thousands of requests (vk150: 357,771 requests in 16 minutes,
  50,717 textures in one scene change), each an independent stream. A compute pass with one
  invocation per stream, the static models and dictionaries (`bcpack-tables.bin`, 128 models) in a
  buffer, the compressed bytes read from a staging buffer and the BC blocks written **straight into
  the destination pages through the title window**, decodes them in parallel and never moves the
  bytes through the CPU. The destination is title memory (C1): the texture is still filled from
  there by the renderer (or is the image, in place), so nothing changes downstream.
  What decides it: a GPU thread is far slower than a CPU core on a serial loop, so the pass wins
  only above some number of streams in flight; small bursts stay on the CPU pool. The crossover is
  to be measured offline on recorded streams (a `vk-` tool over a dump of requests), not guessed.
  The pass is ordered like any other writer of title memory: its submission holds the lease on the
  destination pages, and the status entry is written when the timeline passes it.
* **zlib.** A deflate stream is serial too and its matches reach back 32 KiB; the same "one
  invocation per stream" applies, with a lower gain (bit-serial Huffman decoding, data-dependent
  loops). The console's order is zlib first, then BCPack: where both are set, the CPU inflates and
  the GPU unpacks, or the CPU does both. zlib stays on the CPU pool unless the offline measurement
  says otherwise.
* Translate, don't fake (AGENTS.md): the pass must give the bytes the CPU decoder gives, checked by
  a differential test over recorded streams before it runs in the game.

### 2.4 The ordering rules M3 added, kept and tightened
* **Status in queue order** (a status entry is written once every earlier request of its queue has
  finished): unchanged; it is the contract the title polls.
* **Overlapping address destinations land in enqueue order**: kept, per range instead of per queue
  head (section 3).
* **A status entry enqueued again while pending** and **a request shorter than its destination**:
  unchanged (rule-32 errors).
* Page-list destinations are not ordered by address today (`destination_range` is `None` for them).
  Two requests of one queue over the same physical pages are ordered only by the head rule's side
  effect. With the ledger they can be: the pages' numbers are the key. To do with the write stage's
  move to ledger waits (2.1).

## 3. Done here (not built; to build and test before any merge)

* `dstorage/admit.rs` `next_startable`: the first waiting read of a queue, in queue order, whose
  address destination overlaps neither a running read's nor an earlier waiting read's. Wired in
  `Lane::startable` / `Lanes::start` in place of `front_free`. Unit tests: the head starts when
  nothing overlaps; a read over other bytes passes a blocked head; overlapping requests keep their
  order, transitively. T8.2 (`contract_tests.rs`, overlapping requests in enqueue order) is the
  existing check that the order is kept.
* The scheduler's job carries its queue's class; the instrument reports queue and read latency per
  class.

Not done here: 2.1-2.3 are a redesign of `dstorage.rs`, which belongs to the M3 owner; this file is
its proposal. None of it preloads, delays or refreshes anything.

## 4. The title's pacing against ours, in the instrument

Per texture (`texpath.txt`, section "Stages" and each scene change; columns `ds_requests`,
`ds_last_enqueued`, `ds_gap_max`, `ds_delay_max`, `ds_delay_sum`):
* **title**: first request enqueued -> last request enqueued, and the largest time between two
  consecutive requests the title issued for the texture (its progressive mip streaming: time we do
  not add);
* **ours**: the largest and the summed enqueue -> done of the texture's requests (queue, read,
  decode: time we add over the console's hardware rate).

A request over several pages of a texture counts once; at most 8 requests are kept per page between
two fills. vk150's "first started -> last done, P95 41 s" splits into these two: if the title's span
carries it, the title streams the mips over that time and the console shows the same; if ours does,
it is this file's subject.
