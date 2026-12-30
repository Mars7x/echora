<h1 align="center">Echora</h1>

<p align="center">A native recompilation of the Switch 2 release of The Legend of Zelda: Ocarina of Time for Linux.</p>

Echora reads your own copy of the game, translates its ARM code into Rust
and builds it for your PC. The first build takes about an hour. After that,
the launcher opens the game directly.

I work on Echora in my spare time, with help from AI. It runs on x86-64
Linux and uses [Skaera 0.1.0](docs/design.md) for the launcher,
Vulkan for graphics and PipeWire for sound.

## Status

You can start a new game, load a save and walk through Kokiri Forest into
the village. **Expect slowdowns, rendering errors and occasional hangs or
crashes.** A full playthrough is still unverified. Please hold off on
reporting gameplay bugs for now.

The opening movie reaches 60 pictures per second. **Gameplay still
falls short of 60 FPS.** These [headless gameplay runs](docs/research.md#extending-foreground-profile-feedback-to-200-regions)
used a Ryzen 7 5800X3D and Radeon RX 9070 XT at 1280 × 720.

| Saved route | Average FPS | 95th percentile frame time |
| --- | ---: | ---: |
| Starting room after the cutscene | 35.40–35.59 | 33.36–33.70 ms |
| Kokiri Forest ladder | 33.51–33.95 | 39.74–41.04 ms |

Each range covers two [benchmark runs](docs/development.md#repeatable-gameplay-benchmarks)
on checkpoint copies. Every measured interval exceeded the 16.67 ms
budget. Neither route skipped GPU operations. The forest averaged
35.75–36.00 FPS after its first 100 frames.

These results use a locally tuned translation. We trained the compiler on
both routes for the [host](docs/codegen-speed.md#profile-guided-host-builds)
and [200 translated regions](docs/codegen-speed.md#profiling-translated-regions).
A fresh installation does not include those profiles. Performance in
other scenes may differ. See [which optimizations carry over to other games](docs/development.md#reusing-optimizations-across-games).

On Linux, Echora can [reuse a GPU memory import](docs/research.md#reusing-dma-buf-imports-after-pool-release)
when the same physical pages survive a pool release. A [fourth texture descriptor set](docs/research.md#four-texture-pool-sets)
also reduced descriptor waits, and the CPU translator now speeds up
[more byte comparisons](docs/research.md#byte-comparisons-with-separate-sign-branches).

**Radeon stability** remains unresolved. Two earlier [room runs](docs/research.md#room-device-loss-during-loading)
lost the device during loading. Subsequent fixes have passed software
Vulkan tests. If Vulkan runs out of [descriptor pool space](docs/research.md#replacing-a-full-descriptor-pool)
during a draw, Echora now preserves that draw’s data. We haven’t
linked this failure to the Radeon crashes. Both routes completed on
the Radeon this time.

[Guest CPU handoffs](docs/research.md#passing-guest-cpu-state-to-the-scheduler)
now swap pointers while the scheduler holds the machine lock. In a
processor query benchmark, six workers took 377 ns per call, down
from 461 ns. A single worker took 167 ns, up from 162 ns. The gameplay
runs above include this change alongside other optimizations.

The scheduler also skips deadline lookups when the next time slice
already ends within the timer interval. This follow-up had no measurable
effect on the processor query benchmark with no pending timers.

[Replaying texture and buffer bindings](docs/research.md#single-slot-binding-replay)
took 16.6% less CPU time in a test of 65,536 mixed commands.
[Tracking texture changes by stage](docs/research.md#tracking-texture-changes-by-stage)
cut another 6.9% from replay time in a separate run of that test.
[Recording and replaying a 16 KiB uniform update](docs/research.md#capturing-uniform-updates)
fell from 8.32 to 1.71 µs. [Binding eight textures at once](docs/research.md#reading-deferred-binding-arrays)
took 49 ns, down from 150 ns.
[Checking 512 cached bindings](docs/research.md#checking-changed-texture-bindings)
after one texture changed took 2.69 µs, down from 3.92 µs in a CPU test.

[Recording visibility reports](docs/research.md#reusing-visible-buffers-for-counter-writes)
took 13–19% less CPU time on software Vulkan. In a separate test,
[checking for a pending report](docs/research.md#looking-up-pending-visibility-reports)
in a batch of 512 ordered writes fell from 231 ns to 10 ns.
When one of those writes [reused a destination](docs/research.md#repeated-visibility-report-destinations),
recording the batch took 14 µs, down from 192 µs. The gameplay figures
above predate these CPU tests.

[Combining adjacent texture reads](docs/research.md#combining-adjacent-texture-reads)
reduced the number of gather instructions in 28 captured shaders from
832 to 547. [Keeping unchanged offsets across conditional instructions](docs/research.md#keeping-unchanged-offsets-across-conditional-instructions)
brought that down to 382. Translating all 7,679 captured stages took
4.12 seconds, down from 4.87 seconds. The effect on gameplay FPS is
still unknown.

<details>
<summary>Earlier benchmarks, rendering fixes and Radeon diagnostics</summary>

The [guest scheduler](docs/research.md#choosing-which-workers-to-wake)
now reuses its scan of runnable threads. In a six-worker CPU test,
choosing which workers to wake took 43 ns instead of 155 ns with
five idle workers and 26 ns instead of 25 ns with none idle.

[Mesh draws now prefer the fragment shader bound for that stage](docs/research.md#program-bindings-by-stage).
This prevents a previous combined program from overriding a fragment-only
change. In a CPU replay test with a program change every 32 commands,
the batch took 1.000 ms, down from 1.318 ms.

[Indexing vertex buffers by stream](docs/research.md#vertex-buffer-bindings-by-stream)
cut replay time from 1.305 to 0.925 ms in a CPU test with 8,192 vertex
buffer binds among 65,536 commands. The saved routes use fewer vertex
binds per command.

Replay [reuses storage for texture pool lists](docs/research.md#reusing-texture-pool-list-storage)
and releases the references after each draw, including interrupted draws.

In a CPU test with nine textures, [rechecking a list after unrelated GPU
writes](docs/research.md#rechecking-texture-bindings) took 8.8% less time.
Rebuilding it with a different handle took 21.6% less time.

[Replaying vertex and raster state](docs/research.md#replaying-recorded-graphics-state)
took 18–29% less CPU time in batches of 65,536 state changes. Two
mixed command tests improved by 1–3%. These tests exclude GPU waits.

Echora also [remembers vertex layouts](docs/research.md#remembering-parsed-vertex-layouts)
across draws. In a CPU test cycling through 48 layouts, preparing three
attributes took 34 ns per draw, down from 352 ns.
[Caching the shader format](docs/research.md#encoding-vertex-formats-once-per-layout)
then reduced setup from 33 to 24 ns in a separate comparison. With 256
layouts, caching the format initially slowed setup by 5.4%. A follow-up
[reused storage after eviction](docs/research.md#recycling-evicted-vertex-layouts)
and brought setup down from 342 to 275 ns in that test. Gameplay timing
is still pending.

[Reusing the vertex fetch table](docs/research.md#building-the-vertex-fetch-table)
cut CPU setup from 37.4 to 29.0 ns per draw for three inputs in a
seven-slot layout. The renderer still checks the current buffer address
and size on each draw.

[Reusing unchanged index bindings and shader constants](docs/research.md#repeated-indexed-draws)
cut the CPU time to record a repeated draw from 5.30 to 5.09 µs in a
software Vulkan test.

Echora [checks index ranges](docs/research.md#checking-indexed-draw-ranges)
before recording a draw and uploads only the selected indices. A software
Vulkan test drew a strip with a 16-byte read from a 128 MiB range.

[Quad conversion](docs/research.md#converting-quads-to-triangles) now
keeps 16-bit indices, halving the upload for those draws. We haven't
measured how often gameplay uses quads.

Echora now [locks the texture cache once per draw](docs/research.md#recording-draws-with-uploaded-textures).
Recording a draw with five uploaded textures took 1.71 µs, down from
1.77 µs in a software Vulkan benchmark. Gameplay timing is pending.

Texture cache checks now keep [readable bytes beside a gap](docs/research.md#texture-changes-beside-unreadable-pages).
A regression test caught a four-byte texture whose first two bytes
could change without invalidating the cached image.

Software Vulkan tests have verified fixes for
[texture gather coordinates and integer formats](docs/research.md#per-tap-gathers-from-the-texture-pool),
[texture bindings](docs/research.md#first-writes-to-bindless-texture-slots),
[counter writes](docs/research.md#ordering-counter-reports-before-buffer-writes)
and [stale visibility reports](docs/research.md#visibility-reports-used-by-shaders)
in shader buffers and GPU page table reads.
[Incremental page table updates](docs/research.md#overlapping-pools-in-incremental-page-tables)
preserve the mapping order of a full rebuild when pools overlap.
If replay cannot look up a pool’s backing file, Echora now
[retries missing pages](docs/research.md#retrying-missing-gpu-pages)
when guest mappings become available. It also tracks temporary
mappings so a released buffer’s address cannot survive through an alias.
[Private GPU buffers](docs/research.md#mapping-private-buffers-in-one-pass)
now populate their page addresses in one pass. Mapping an existing
129 MiB buffer took 7.52 µs in a software Vulkan test, down from 22.94 µs.
[Recycling a page table](docs/research.md#copying-changed-page-table-entries)
now skips unchanged blocks. Replacing one mapping in a 2 MiB table
took 35.5 µs on software Vulkan, down from 77.6 µs.
Before recording a draw or dispatch, Echora now checks that the
[page table binding](docs/research.md#reusing-an-empty-page-table)
matches the current table.
[Indirect draws and dispatches](docs/research.md#indirect-counts-in-overlapping-buffers)
now use the buffer that supplied the counts. When separate buffers
supply different words of a complete dispatch grid, Echora can combine
them on the GPU without waiting for a CPU readback.
When a second buffer starts sharing memory after a visibility report,
Echora copies the pending report on the GPU and uploads only the
surrounding guest data.
[Indirect compute dispatches](docs/research.md#checking-workgroup-counts)
now use one fewer barrier when preparing a grid. Direct mesh draws and
dispatches check workgroup counts against the GPU's limits.
[Recording reports](docs/research.md#recording-repeated-visibility-reports),
[checking visibility](docs/research.md#binding-resident-visibility-counters)
and [copying results back](docs/research.md#copying-completed-reports-back)
got faster in isolated tests. [Adjacent visibility reports](docs/research.md#adjacent-visibility-reports)
can now share a single write to guest memory. Copying 512 adjacent reports
took 7.20 µs on software Vulkan, down from 24.66 µs.
In a separate test, [looking up completed reports once](docs/research.md#looking-up-completed-reports-once)
saved 4.8–5.7% of copy time for spaced reports and 16.1% for adjacent
reports after the GPU finished.

[Reusing unchanged guest memory mappings](docs/research.md#reusing-the-guest-memory-index)
cut the time to replay 400,000 recorded forest lookups from 4.38 to
2.47 ms, including index updates. [Pool release](docs/research.md#releasing-imported-buffer-ranges)
now keeps the surviving imports in place. The [GPU address index](docs/research.md#sorting-updated-gpu-pool-ranges)
reuses the previous sort order when rebuilding from changed pools.
[Counting aligned pool starts](docs/research.md#counting-aligned-gpu-pool-starts)
cut lookup time from 5.03 to 3.66 ns in a recorded forest trace.

The opening movie reaches 60 pictures per second. A recent
[opening forest test](docs/research.md#opening-forest-cross-check)
averaged 28.5 FPS before the player gains control. On a longer
[forest route](docs/limitations.md#direct-launch-on-wayland), a Ryzen 7
5800X3D and Radeon RX 9070 XT averaged 14.96 FPS, or 17.14 FPS with
profile feedback.

I'm working toward sustained 60 FPS in gameplay, or 16.67 ms per frame.
The table below records an [earlier comparison](docs/research.md#checking-global-shader-accesses) on the same PC. The latest tuned results are at the top of this page.

| Gameplay at 1280 × 720 | Early FPS | Repeat average FPS | Gain |
| --- | ---: | ---: | ---: |
| [Starting room after the cutscene](docs/research.md#movement-in-the-starting-room) | 20.83 | [23.29](docs/research.md#checking-global-shader-accesses) | +2.46 |
| [Kokiri Forest ladder after the autosave](docs/research.md#kokiri-forest-ladder-after-the-autosave) | 20.69 | [22.20](docs/research.md#checking-global-shader-accesses) | +1.51 |

The room test includes movement and time standing still. The early run
used a larger command budget and skipped 21 draws, now fixed. Each repeat
figure averages two repeats after a first pass on each route.
The early forest figure also averages two runs.
The first forest pass averaged 16.98 FPS while the driver cache filled.
A [separate forest test](docs/research.md#shader-creation-on-the-forest-approach)
measured 9.59 seconds creating programs on the first visit and 0.29
seconds on the next.
The two forest repeats in the table reached about 23.8 FPS after the first 100 frames.
These comparisons span several changes, including [worker placement](docs/research.md#separate-physical-cores-for-guest-workers)
and [shorter GPU waits](docs/research.md#compute-writes-in-the-starting-room).
The [GPU profiler](docs/research.md#timing-draws-across-submissions)
adds overhead, so these figures use runs without per-command timestamps.
Tracking [which memory pools back each render target](docs/research.md#updating-targets-only-for-related-memory-pools)
cut index update time by 93–96%. The room ran faster, while the forest
average barely changed. All 4,800 measured intervals exceeded 16.67 ms.

[Vertex shaders now read each input word once](docs/research.md#reading-vertex-data-once).
A four-component, 32-bit floating-point position at an odd address takes
five data reads instead of eight in the shader simulator. Gameplay
timings for this change are pending.
The shader also [loads each attribute’s metadata in two vector reads](docs/research.md#loading-vertex-attributes-in-two-vectors)
instead of six scalar reads.
[Reusing an unchanged vertex table within a submission](docs/research.md#reusing-vertex-uploads)
cut CPU recording time by 4.9% for repeated draws on software Vulkan.
Changing the table every draw gave similar timings to the previous build.

[Vertex inputs spanning two pages](docs/research.md#sharing-page-checks-for-vertex-inputs)
now share one page table setup. Inputs crossing the end of the address
space no longer read unrelated data from page zero.

The vertex shader [skips integer division](docs/research.md#skipping-division-for-direct-vertex-inputs)
for inputs that advance once per vertex or once per instance.

An earlier [vertex input experiment](docs/research.md#reusing-vertex-input-tables)
sped up setup in isolation. The forest held at 21.88 FPS and the room
fell to 22.61 FPS, so we reverted the experiment.
In [ten room runs](docs/research.md#why-the-starting-room-instruction-count-varies),
longer waits to release GPU memory pools tracked slower frame rates.
On the [ladder approach](docs/research.md#grouping-consecutive-bindings-during-replay),
the replay thread was active during 98% of thread 6’s waits for replay.
Grouping consecutive bindings left both routes within their earlier FPS ranges.
[Sharing uniform uploads](docs/research.md#sharing-uniform-uploads-within-one-draw)
saved about 600,000 copies per run without improving frame rates, so
we kept the previous upload path.
[Caching draw input checks](docs/research.md#reusing-draw-input-checks)
eliminated about 60% of shared memory lookups. Neither route showed
a repeatable FPS gain, so we removed the cache.

[Large tiled textures](docs/research.md#unpacking-large-textures-during-loading)
now use up to four CPU workers to prepare upload rows. In a software
Vulkan test matching the room’s 288 MiB depth upload, conversion took
29.54 ms, down from 39.56 ms. This measures loading work.

Echora now [retries missing texture views](docs/research.md#retrying-unavailable-texture-pool-views)
when the image data arrives. The renderer also [counts only newly allocated
descriptor sets](docs/research.md#counting-allocated-descriptor-sets) against
Vulkan pool capacity. [Checking each large texture range once](docs/research.md#checking-the-texture-range-once)
brought texture checks from 3.00 to 2.75 µs in the forest and from
3.01 to 2.75 µs in the room.
[Moving Vulkan submission to a spare core](docs/research.md#vulkan-submission-on-the-spare-core)
reduced time per submission by 12% in a forest comparison with matching
memory range counts. The two forest runs with this placement averaged
22.37 FPS. The room reached 23.59 FPS. Overall frame rates changed little.

**Radeon stability** — Two [room diagnostics](docs/research.md#room-device-loss-during-loading)
lost the device during loading. A [texture lifetime fix](docs/research.md#images-referenced-by-later-texture-pool-users)
keeps views alive for later users of the same descriptor set. The
second crash occurred with this fix in place. The cause remains open.

A [second texture fix](docs/research.md#first-writes-to-bindless-texture-slots)
keeps an earlier shader from seeing a texture bound by a later command.
Software Vulkan reproduced the wrong result before the fix. Radeon
stability and gameplay speed with this change remain unverified.

[Diagnostic runs](docs/development.md#checking-gpu-page-mappings) now
compare Radeon fault addresses with live and recently retired buffer
ranges when the renderer can save a failure report.

[Texture pool rotation](docs/research.md#tracking-changed-texture-slots)
now checks only slots that may have changed since a spare set was used.
With one change among 1,024 slots, a software Vulkan benchmark went
from 15.99 to 1.37 µs per bind and rotation.

When a draw names the [same texture slot twice](docs/research.md#repeated-texture-slots),
Echora now keeps the final view and avoids switching sets if the draw
restores the current binding. A single change among 1,024 slots took
1.27 µs per bind and rotation in the latest software Vulkan test.

[Multi-entry texture binds](docs/research.md#binding-several-textures)
took 14–35% less CPU time on software Vulkan after removing two sorts.
The effect on gameplay FPS remains unmeasured.

[Fixed shader constant loads](docs/research.md#fixed-shader-constant-loads)
now request only the prefix through the last word they read. A two-word
test at offset 28 reduced the requested range from 64 KiB to 36 bytes.
Variable indices retain full bank coverage.

[Texture handle evaluation](docs/research.md#texture-handle-evaluation)
now skips calculations that cannot affect the sampled texture. Evaluating
a short shader took 32% less CPU time in a synthetic test. The effect
on gameplay remains unmeasured.

[GPU submission tests](docs/research.md#waiting-for-gpu-submissions)
took 1–2% less time on software Vulkan after skipping unused descriptor
pool resets and disabled logging checks. Gameplay impact is unmeasured.

[Restoring archived images](docs/research.md#decoding-archives-into-the-upload-ring)
now avoids a full image copy on CPU-cached upload buffers. Three image
sizes took 9–12% less CPU time to restore on software Vulkan.

[Packed buffer lookups](docs/research.md#matching-overlapping-packed-ranges)
now check the exact address selected by the shader when multiple
imports cover the same bytes. Searches through gaps also stop earlier.

[Visibility counters](docs/research.md#ordering-counter-reports-before-buffer-writes)
now preserve later clears and uploads that overwrite part of a pending
report. Software Vulkan reproduced the lost clear before the fix.

[Storage buffer bindings](docs/research.md#storage-buffer-offset-alignment)
now use the device’s offset alignment. Replay copies the data when no
direct binding meets that limit.

The previous [completed Radeon runs](docs/research.md#shared-uniform-descriptor-bounds)
averaged **21.93 FPS in the forest** and **23.59 FPS in the post-cutscene
room**. Echora now checks the full range a shared uniform exposes to
Vulkan and uses a zero-padded copy when the final vector doesn't fit.

The [shared buffer clear tests](docs/research.md#waiting-for-the-requested-fence-after-a-shared-clear)
measured **22.04–22.78 FPS in the forest** and **23.46–23.57 FPS in the
post-cutscene room** across two runs per route. Both room runs improved
on 22.79 FPS. The forest repeat matched the earlier 22.05 FPS. After
the first 100 frames the forest ran at 23.53–24.32 FPS. Echora now clears
eligible shared buffers on the GPU. Waiting for a fence lets later
clears continue in the background. The intermittent Radeon crash
remains under investigation.

Earlier [Radeon runs](docs/research.md#private-pages-and-larger-host-visible-mirrors)
measured **22.42 FPS in the forest** and **23.87 FPS in the post-cutscene
room** with diagnostics off. The first 100 forest frames averaged
16.03 FPS and the next 700 averaged 23.77 FPS.

[Textures inside a single virtual mapping](docs/research.md#textures-inside-a-single-virtual-mapping)
now skip a temporary allocation. Both Radeon routes together avoided
385,613 allocations. With page checks and frame capture enabled, the
forest ran at **22.24 FPS** and the room at **23.33 FPS**, close to the
previous diagnostic runs.

[Reusing draw input write checks](docs/research.md#reusing-draw-input-write-checks)
avoided 43–45% of shared memory range searches. Two runs per route
measured **22.45–22.52 FPS in the forest** and **23.59–23.72 FPS in the post-cutscene
room**. Frame rates stayed within the previous range. We kept
[six Vulkan submission slots](docs/research.md#six-or-eight-submission-slots)
after testing eight on both routes.

Earlier Radeon runs averaged **22.87 FPS in the forest** and
**24.04 FPS in the post-cutscene room**. [Rotating up to three texture pool sets](docs/research.md#rotating-three-texture-pool-sets)
reduced time waiting to rewrite descriptors by over 97% on both routes.
The busiest guest thread also ran fewer instructions. Replay still took
27.96–28.42 ms per forest frame and 19.09–19.52 ms per room frame.
The 60 FPS budget is 16.67 ms.

[Deferring texture upload setup](docs/research.md#draw-setup-and-submission-slot-waits)
keeps Vulkan format and transfer work off the cache hit path. Those
runs measured **22.72 FPS in the forest** and **24.20 FPS in the room**,
within the earlier range. The benchmark now separates submission thread
and fence waits from the rest of slot reuse.

A [GPU address cache experiment](docs/research.md#caching-gpu-address-translations)
nearly halved isolated lookup time, but the forest fell to 22.51 and
22.07 FPS. We kept the original search, which reached 22.93 FPS on
a repeat run. Draw calls alone took 16.25 ms per frame in that run.

[Keeping texture addresses across unrelated pool changes](docs/research.md#keeping-texture-addresses-across-unrelated-pool-changes)
avoided over 70% of address resolutions on both routes in earlier tests.

[Removing command list cache scans](docs/research.md#command-list-eviction-without-cache-scans)
cut the time for 4.2 million isolated lookups by about a third.
Gameplay stayed within the previous range.

Earlier [counter report tests](docs/research.md#avoiding-redundant-work-on-counter-reports)
measured **21.41 and 22.62 FPS in the forest** and **23.50 FPS in the room**.
Counter reports cost about 4% less per call on both routes. Frame
rates still varied more than those savings. Forest draw recording
alone averaged 16.70–17.00 ms against the 16.67 ms frame budget.
[Prefetching texture samples on AVX2](docs/research.md#reading-texture-samples-ahead-on-avx2)
reduced average check time by 2.7% in the forest and 1.5% in the room.
[Sampling 8 and 16 MiB textures](docs/research.md#sampling-larger-textures-on-avx2)
took about 9% less time in a separate CPU test. Gameplay timing for
these sizes is pending.
[Draw timing](docs/research.md#draw-timing-and-the-frame-budget)
keeps fractional microseconds until the report.
[Draw recording](docs/research.md#writing-texture-descriptors-once)
now writes resolved textures directly into the descriptor list.
Only buffer bindings need a second pass after reserving upload space.
[Reusing descriptor update storage](docs/research.md#reusing-vulkan-descriptor-update-storage)
showed no consistent gain, so we dropped that change.

Use the [benchmark script](docs/development.md#repeatable-gameplay-benchmarks)
with `--room` to replay a copy of a post-cutscene save. Use `--leave-room`
to reach the next autosave and `--forest` to benchmark the ladder outside
Link’s house from that checkpoint. The forest report breaks out the first
100 frames so you can see the slowdown on approach. The presets report
guest instructions, draw cost, GPU replay time, worker lock waits and
the cost of Vulkan submissions. [Testing smaller and larger batches](docs/research.md#vulkan-batch-sizes-on-the-saved-routes)
left the default at 100 draws or dispatches.
They check for skipped GPU work, stale submissions and sync timeouts.
Two builds encountered a [Radeon GPU memory fault](docs/research.md#private-pool-page-bounds-and-the-second-forest-fault)
at forest present 3,893. A [third failure during load](docs/research.md#forest-device-loss-before-the-timing-window)
occurred at present 3,314. A [fourth fault](docs/research.md#buffer-lifetime-during-draw-preparation)
occurred at 2,704. Echora now holds replaced buffers while a draw or
dispatch prepares its inputs. Both [guarded Radeon runs](docs/research.md#radeon-checks-after-the-buffer-lifetime-fix)
completed. A [loading profile](docs/research.md#replay-costs-and-buffer-retirement-during-loading)
recorded one forest submission while buffers were held.
[Texture views now survive intervening submissions](docs/research.md#texture-view-lifetime-during-command-preparation)
as well. The room load recorded one submission while replaced textures
were held. [Fence polling](docs/research.md#collecting-readbacks-in-submission-order)
now collects deferred reads in submission order, even when the GPU
finishes several batches during a poll. A [Radeon regression test](docs/research.md#private-pages-and-larger-host-visible-mirrors)
also caught a stale page address when a larger CPU-visible pool shared
storage with a private pool. Echora now preserves the private data
when growing that buffer. Echora also [checks the last shared page](docs/research.md#shared-pages-at-unaligned-file-offsets)
before giving a shader access to it. A short final page without enough
backing stays unmapped. The cause of the earlier Radeon faults
remains open. The
[page table check](docs/development.md#checking-gpu-page-mappings)
can stop a diagnostic run if a new table points outside known allocations.
[Both saved routes](docs/research.md#page-table-checks-on-radeon) completed
with all 2,653 table builds in the measured windows checked.
A separate
[windowed submission fix](docs/research.md#submission-failures-before-presentation)
stops recording after a failed submission and saves
[GPU progress](docs/development.md#radeon-progress-markers) when enabled.
The benchmark keeps
failed reports separate from FPS results. Both routes completed with
[stable page mappings for recorded draws](docs/research.md#page-mappings-before-submission).
A Radeon test also caught a [retired buffer address](docs/research.md#private-pools-sharing-a-storage-base)
when two private pools shared storage. Neither route exercised that
layout during the fix’s benchmark runs.
[Overlapping host-visible pools](docs/research.md#overlapping-host-visible-memory-pools)
now keep the full live mapping when a shorter pool shares its start.
Those Radeon tests measured **21.50–22.63 FPS in the forest** and
**23.73–23.76 FPS in the room**. Neither route exercised this layout
during the timed windows.
On x86-64, [three-byte comparisons](docs/research.md#three-byte-comparisons)
can use one load per input when both loads stay within their pages.
Their effect on gameplay remains unmeasured.
See the
[frame trace](docs/research.md#guest-and-replay-overlap) for how much
time guest code and GPU replay spend running together.

</details>

Water, fog and ground cover still differ from the console. Echora translates
34,264 of 34,275 captured GPU programs. It skips and reports draws that
use an unsupported program. See the [known limitations](docs/limitations.md)
and [roadmap](docs/roadmap.md) for details.

## Building

### Requirements

- Linux x86-64 with 4 KiB pages, PipeWire for host audio and a Wayland session for the launcher
- Your own dump of the game (update 1.1.1), as a NUP file or a folder
- A Vulkan GPU, about 16 GB of RAM and about 30 GB of free disk space
- On AMD GPUs, the Mesa RADV driver 26.1.4 or newer (older versions hang the
  GPU in 3D scenes, so Echora refuses to start on them)
- Rust 1.98 or newer for the full workspace (CI builds with 1.99.1), `git`, C and C++ compilers, NASM,
  `pkg-config` and these system libraries:

```sh
# Ubuntu
sudo apt install build-essential nasm pkg-config libclang-dev libpipewire-0.3-dev libudev-dev libxkbcommon-x11-dev libwayland-dev libfontconfig-dev libfreetype-dev libx11-xcb-dev libvulkan-dev
# Fedora
sudo dnf install gcc gcc-c++ nasm pkgconf-pkg-config clang-devel pipewire-devel systemd-devel libxkbcommon-x11-devel wayland-devel fontconfig-devel freetype-devel libxcb-devel vulkan-loader-devel
```

The C and C++ compilers build the native libraries, including libzstd and
the software sRGB ASTC decoder. NASM builds the AV1 decoder's assembly.

### Getting started

```sh
git clone https://github.com/Mars7x/echora.git
cd echora
cargo build --release
target/release/echora-launcher
```

Choose your game to install it. Echora translates and builds the whole
game on first use, which takes about an hour. It then opens the game.
Later starts go straight to the game. If an update requires another
build, progress appears automatically.

Use `echora-launcher --show` to open setup, change games or adjust
settings before you play. Select Play to close setup and start the game.

During play, press **Esc** or hold **+ and −** together on a controller
to open **System Options**. Use the arrows or D-pad to change settings,
then press Enter or A to save and resume. Esc or B discards edits.
The menu marks changes that take effect the next time the game starts.

For optional optimizations on your machine, see
[code layout on Linux](docs/codegen-speed.md#profile-guided-code-layout)
and [profile-guided host builds](docs/codegen-speed.md#profile-guided-host-builds).
The [research notes](docs/research.md#sizing-the-code-copied-onto-huge-pages)
cover startup costs, GPU synchronization and the results of compiler experiments.

Developers can [time translated byte comparisons](docs/development.md#timing-byte-comparisons)
without a game package or GPU.

## How it works

1. Echora reads your NUP file or dump, verifies it and loads the game's
   executables.
2. It discovers the game's ARM code and emits it as Rust, one crate per 64 KiB
   region, which is then compiled to native code.
3. The running game talks to Echora's implementation of the Switch kernel and
   system services.
4. NVN graphics calls are replayed on Vulkan, with the console's shaders
   translated to SPIR-V by Echora's own translator, and movies are decoded on
   the GPU's video engine.

See the [architecture notes](docs/architecture.md) for how the crates fit
together.

## Documentation

- [Architecture](docs/architecture.md): the crates and how they fit together
- [Development](docs/development.md): command-line tools and test runs
- [Setup and System Options](docs/design.md) covers Skaera, navigation and in-game settings
- [Content input](docs/content.md): NUP files and dumps
- [Roadmap](docs/roadmap.md): milestones and next steps
- [Research notes](docs/research.md): prior work Echora builds on
- [Testing](docs/testing.md): the test suites
- [Known limitations](docs/limitations.md): what does not work yet

## Legal

Echora is an independent project and is not affiliated with or endorsed by
Nintendo or NVIDIA. This repository contains only original source code, tests
and documentation. It does not include or download game files, keys or
firmware, so please do not open issues or pull requests that contain them or
code generated from them. Translated game code stays on your machine.

You can use Echora's original code and documentation under either the
[MIT License](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE).
See [NOTICE.md](NOTICE.md) for third-party material.
