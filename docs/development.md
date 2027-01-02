# Development

Notes for working on Echora from the command line. To build Echora and start
the game, see the [README](../README.md#building).

## Command line

The launcher's steps are commands of their own:

```sh
target/release/echora prepare /path/to/game.nup   # translate and build (-j N, --force, --check)
target/release/echora inspect /path/to/game.nup   # packages, versions, build ID
target/release/echora verify /path/to/game.nup    # hash-check every file
target/release/echora import /path/to/game.nup    # validate and cache the program's ExeFS
target/release/echora load /path/to/game.nup      # decompress and verify every module
target/release/echora analyze /path/to/game.nup --limit 20000000   # code discovery (~6 GB RAM)
target/release/echora boot /path/to/game.nup      # create the game process without running it
target/release/echora lift /path/to/game.nup      # only translate (several GiB of Rust)
target/release/echora extract /path/to/game.nup out --subtree romfs
target/release/echora shaders /path/to/game.nup   # count every GPU program the game ships (--dump DIR writes them)
```

See [content input](content.md) for the formats Echora reads.

`prepare` reuses a runner after this build of Echora stamps it. It
rebuilds unstamped runners so the launcher picks up changes to generated
code. To manage a translation by hand, use `echora lift` and then
`cargo build --release -p echora-run` in the translation folder it prints.

`echora run` starts the built translation directly, which is how the game
is tested:

```sh
ECHORA_WINDOW=1 ECHORA_AUDIO=1 target/release/echora run /path/to/game.nup
```

Without `ECHORA_WINDOW=1` it runs headless (still drawing on the GPU);
without `ECHORA_AUDIO=1` it is silent. It stops after `--budget` guest
instructions, a billion by default (a few seconds of play), so give longer
test runs a larger budget; the launcher passes no limit. Settings are read
from `~/.config/echora/settings.toml` (`ECHORA_SETTINGS` overrides the
path), `ECHORA_CACHE_DIR` moves the cache and `ECHORA_LOG=debug` adds
logging.

In a window, Esc or the controller's + and − together open
[System Options](design.md#system-options-during-play). The presenter
stops at a frame boundary and holds the machine's physical counter while
the menu is open. One reduced copy of the scene supplies the backdrop.
Subsequent menu updates use a separate Vulkan image. They do not advance
the game's present count. A headless run retains its normal clock.
Environment overrides for window mode and resolution still take priority.

`cargo test --workspace` runs the tests, which need no game files
([testing](testing.md)). Tests that need the real game are ignored by
default:

```sh
ECHORA_TEST_NUP=/path/to/game.nup cargo test --workspace --release -- --include-ignored
```

### Testing quad conversion

```sh
cargo test --offline --locked -p echora-runtime --lib quad_
cargo test --offline --locked --config 'profile.test.package.echora-runtime.opt-level=3' --config 'profile.test.package.echora-gpu.opt-level=3' -p echora-runtime --lib quad_conversion_cost -- --ignored --nocapture
```

The CPU benchmark converts 4,194,304 input vertices per case. Compare
four and 4,096 vertices separately for arrays and each index width.
The gameplay report counts `stat: converted quad draws` and
`stat: quad index bytes saved` against 32-bit output, before ring
alignment. The older combined counter includes instanced draws of
other topologies.

### Checking index buffers

Supply `Indices::Shared::bytes` as the number of readable bytes starting
at `offset`. Limit it to the imported span, even when the underlying
buffer is larger. Pass `first` in indices. The renderer applies it once
when selecting the bytes and records a zero first index.

```sh
cargo test --offline --locked -p echora-gpu --lib draw_index_ranges
ECHORA_GPU=1 cargo test --offline --locked -p echora-runtime --lib copied_indices_keep
```

The pixel test below also covers exact-end shared draws and a guest
reader that checks the address and length of its only read.

### Timing texture descriptors

```sh
cargo test --offline --locked -p echora-gpu --lib cached_texture_slots
ECHORA_SUBMIT_ITEMS=1000 cargo test --offline --locked --config 'profile.test.package.echora-gpu.opt-level=3' -p echora-gpu --lib texture_descriptor_recording_cost -- --ignored --nocapture
```

The [mixed binding test](research.md#writing-texture-descriptors-once)
uses a storage value to halve the green channel and checks that a
texel buffer leaves the expected gap in the sampled image cache.
Repeat `cached_texture_slots` with `ECHORA_DYNAMIC_UNIFORMS=0` to
exercise fixed offsets as well. The timed draws omit these extra bindings.

Run the same benchmark with `indexed_draw_recording_cost` as the
zero-texture control. Use the same Vulkan driver, CPU affinity and
submission limit for both binaries. The larger batch reduces time
spent waiting for software rendering during each timed loop. Leave
the default submission limit in place for gameplay measurements.

Run `cargo test -p echora-runtime --lib clearing_draw_bindings` to check
that an interrupted draw releases its texture pool lists and keeps the
outer vector's capacity.

### Timing texture pool lists

Run the following with a Vulkan driver available. Lavapipe works for
both tests. The benchmark times CPU replay without submitting draws.

```sh
ECHORA_GPU=1 cargo test --offline --locked -p echora-runtime --lib pool_list_is_reused
ECHORA_GPU=1 cargo test --offline --locked \
  --config 'profile.test.package.echora-runtime.opt-level=3' \
  --config 'profile.test.package.echora-gpu.opt-level=3' \
  -p echora-runtime --lib pool_list_cost -- --ignored --nocapture
```

The three rows give median nanoseconds per list with unchanged bindings,
an unrelated pending write and a changing ninth handle. The regression
test also checks missing handles, duplicates and overlapping writes.

### Checking guest memory layout reuse

Run the index tests after changing pool publication or lookup order.

```sh
cargo test --frozen -p echora-runtime --lib -- shared_span returning_layout
```

The [previous layout](research.md#reusing-a-returning-guest-memory-layout)
can save a sort when a pool disappears and returns. Test alias order
and changed offsets even when the number of spans matches. A layout
hit must still invalidate cached write results. When profiling a new
game, count exact returns separately from unchanged layouts and
compare replay time in both run orders.

### Checking GPU write projection

Run the page mapping and write overlap tests after changing import
searches or page runs.

```sh
cargo test --frozen -p echora-runtime --lib -- writer_ranges::tests
```

Keep the prefix maximum of import ends in the lower bound search.
A short nested import can end before the run starts while an earlier
import still covers it. For the upper bound, a start exactly at the
end of the run is already outside it. Compare both dense and sparse
tables using the [projection measurements](research.md#finding-the-last-overlapping-import-during-projection).

### Checking packed matrix scratch space

Run the [matrix layout](research.md#padding-packed-matrix-rows) tests
with `spirv-val` on the search path.

```sh
cargo test --frozen -p echora-shader --lib -- packed_matrix_stride packed_cooperative chained_packed warp_matrix_multiplies
```

The budget test checks the exact 16 KiB boundary, a larger guest
allocation, mixed accumulator types and a partial fifth subgroup.
The simulator compares both packed strides with the unpacked path
on two subgroups with different inputs. To measure the change, compare
the same dispatch key and item count with `ECHORA_GPU_TIME=items`.
Turn off timestamps for the separate gameplay comparison.

### Checking fixed shader constant loads

```sh
cargo test --offline --locked -p echora-shader --lib fixed_bank_loads
cargo test --offline --locked -p echora-shader --lib indexed_constant_loads
```

The translator checks the end of the last accessed word, including
a two-word load that crosses a vector boundary. The simulator checks
signed extraction and negative displacements. Use `spirv-val` on the
search path for SPIR-V validation. Compare [bank sizes](research.md#fixed-shader-constant-loads)
separately from timings on the saved routes.

### Timing texture handle evaluation

```sh
cargo test --locked --offline --config 'profile.test.package.echora-shader.opt-level=3' -p echora-shader --lib handle_evaluation_cost -- --ignored --nocapture
```

Each line gives the number of overwritten register assignments and
elapsed nanoseconds for 65,536 evaluations. The shader loads one
texture handle from a storage buffer using a changing material index.
The test compiles each plan once, discards one warm-up batch and
checks the sum of the reported handles after each timed batch.
Divide the median of eight batches by 65,536 for nanoseconds per
evaluation. See the [paired results](research.md#texture-handle-evaluation).

### Timing submission flushes

Run on the same driver with validation disabled for timing.

```sh
ECHORA_GPU=1 cargo test --offline --locked --config 'profile.test.package.echora-gpu.opt-level=3' -p echora-gpu --lib submission_flush_cost -- --ignored --nocapture
```

Each row gives the number of submissions and mean nanoseconds per
group. Each submission fills four bytes and schedules a read. The
last one flushes the group. The test checks every value outside the
timer. After one warm-up batch it prints eight batches of 64 groups
per size. Compare the medians with the submit thread enabled and
again with `ECHORA_SUBMIT_THREAD=0`. Run the `partial_flush` tests
under synchronization validation to check read ordering separately.

### Timing render queue switches

```sh
cargo test --frozen -p echora-runtime --lib \
  --config 'profile.test.package.echora-runtime.opt-level=3' \
  render_queue_switch_cost -- --ignored --nocapture
```

The benchmark rotates between four queues and checks that each queue
recovers its own color target. It omits GPU work and initial allocations.
Each process discards the first pass and reports nine passes of 100,000
switches. Use the median per process and alternate build order on the
same CPU. See [the comparison](research.md#switching-render-queues-by-pointer).

### Timing indexed draws

Use the same Vulkan driver for both builds. Run without validation
layers for timings, then check the pixels with validation enabled.

```sh
cargo test --offline --locked --release -p echora-gpu --lib indexed_draw_recording_cost -- --ignored --nocapture
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation cargo test --offline --locked -p echora-gpu --lib a_triangle_draws_with_a_uniform_color
```

The benchmark discards one warm-up batch and prints ten measurements
in nanoseconds per draw. Each batch starts with one untimed draw, times
1,024 more and flushes after the timer stops. Compare the medians across
alternating runs. See the [recording results](research.md#repeated-indexed-draws).

Set `ECHORA_BENCH_INDEX_OFFSETS=1` to alternate between two copies
of the strip at byte offsets 0 and 16. The default repeats the first
strip. The gameplay report counts Vulkan index buffer binds in
`nvn.gpu_notes["stat: graphics index binds"]`. A new command buffer,
a different buffer or index type, or a change in the required binding
base can cause a bind. See the [offset comparison](research.md#reusing-index-bindings-across-offsets).

To repeat the same two uniform bindings across draws, set
`ECHORA_BENCH_SHARED_UNIFORMS=1` on the indexed draw benchmark.
The default benchmark copies both uniforms into the ring on every
draw. Compare both modes with the same device. See the
[descriptor binding results](research.md#reusing-graphics-descriptor-bindings).

### Timing vertex layout setup

Run the [layout benchmark](research.md#remembering-parsed-vertex-layouts)
to measure CPU work before vertex table uploads. No Vulkan device is
needed. Each row gives the number of layouts, consecutive draws per
layout and median nanoseconds per draw.

```sh
cargo test --offline --locked --config 'profile.test.package.echora-runtime.opt-level=3' \
  --config 'profile.test.package.echora-gpu.opt-level=3' -p echora-runtime --lib \
  vertex_layout_cost -- --ignored --nocapture
```

Run `cargo test -p echora-runtime --lib vertex_layouts_reuse` to check
snapshot changes, eviction, rebinding and unbinding. It holds layouts
through two cache clears, checks that spare allocations release their
snapshots and verifies the combined 128-slot limit. The test
`all_vertex_format_codes_match_the_decoder` checks the decoded format and
cached shader encoding for all 1,024 codes. It also checks that the
decoder rejects two out-of-range codes.

### Timing vertex fetch table setup

Run this CPU test to measure how long it takes to build the table from
a parsed layout and a live buffer binding.

```sh
cargo test --offline --locked --config 'profile.test.package.echora-runtime.opt-level=3' \
  -p echora-runtime --lib vertex_fetch_setup_cost -- --ignored --nocapture
```

Each row reports the hexadecimal input mask and elapsed nanoseconds for
32,768 draws. The test skips the first batch for each mask and prints
eight more. Divide the median by 32,768 for nanoseconds per draw.
The regular test `vertex_fetch_reuses_only_storage_across_draws` covers
binding changes, missing inputs and recovery after a failed lookup.

### Timing vertex table uploads

Run the [vertex table comparison](research.md#reusing-vertex-uploads)
with buffer device addresses enabled. Leave `ECHORA_SUBMIT_ITEMS`
at its default in both builds. The first series uses the same seven
entries throughout. The second changes the first entry’s size every
draw. The test prints ns and staged bytes per draw.

```sh
cargo test --offline --locked --config 'profile.test.package.echora-gpu.opt-level=3' \
  -p echora-gpu --lib vertex_table_recording_cost -- --ignored --nocapture
```

The triangle test above checks that changing only the first instance
preserves the table address, changing a stream size requires a new
upload and submitting the command buffer clears the cache. Run
`cargo test -p echora-gpu --lib stream_reservation` to check local
fallback data with a missing guest reader or a zero-length guest range.

### Testing descriptor pool recovery

The triangle test simulates a full descriptor pool after the draw
uploads uniforms. It checks that the submission number stays fixed,
draws again with the original program and reads pixels from all three
draws. With dynamic uniforms enabled it also checks reuse of a set from
the original pool.

```sh
for mode in 0 1; do
  ECHORA_DYNAMIC_UNIFORMS=$mode VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    cargo test --offline --locked -p echora-gpu --lib a_triangle_draws_with_a_uniform_color -- --nocapture
done
```

Check that a Vulkan device is available before running this test.
The test skips if device creation fails. To exercise descriptor allocation
on every timed draw, run the indexed benchmark above with
`ECHORA_DYNAMIC_UNIFORMS=0`.

## Notes

- The translation is built against the clone's sources and links to the
  Rust toolchain that built it: after changing either, run
  `echora prepare --force`. Any change to `echora-guest` recompiles all
  1,111 region crates; a change to how a SIMD/FP operation works belongs in
  `echora-simd`, which rebuilds alone (generated code reaches it through
  `echora_guest::simd`'s declarations) before the bundles relink.
- `prepare` runs as many build jobs as the processors and memory allow
  (about 1.5 GB each); `-j N` overrides it.
- Keep the cache on disk: on systems where `/tmp` is a RAM-backed tmpfs,
  do not point `ECHORA_CACHE_DIR` there.
- `ECHORA_GAMEPAD_LAYOUT=labels` maps face buttons by label instead of
  position. Saves go to `~/.local/share/echora/save` (`ECHORA_SAVE_DIR`
  overrides it).

## Switches for test runs

These environment variables are read by `echora run`, or by `lift` where noted. The
others in the source are narrow debugging aids, described where they are
read.

**Running**

| Variable | Effect |
|---|---|
| `ECHORA_WINDOW=1`, `ECHORA_AUDIO=1` | Show the game in a window, and play its sound. |
| `ECHORA_RUN_REPORT=always` or `=on-error` | A normal launcher session writes a JSON report only if the guest stops with an error. The CLI, timed runs and captures keep their usual reports. Set `always` to keep successful play sessions too. Existing reports are left in place. |
| `ECHORA_STOP_PRESENT=N` | End the run, with its report, at presented frame N. |
| `ECHORA_WALL_SECONDS=N` | End an idle run after N host seconds, so the report shows what every thread waits on. |
| `ECHORA_AUTO_PRESS=N`, `ECHORA_AUTO_KEYS=A,PLUS,...` | Press the listed buttons in turn, one every N frames. The script replaces the keyboard and gamepads, so a windowed run (`ECHORA_WINDOW=1`) can follow the same route. Use `STICK_L_UP`, `STICK_L_DOWN`, `STICK_L_LEFT` or `STICK_L_RIGHT` to move and `NONE` for an idle interval. |
| `ECHORA_GPU=0` | Run without the GPU backend. |
| `vk_require_astc=false` | Disable the Linux runner’s request for [Mesa RADV’s ASTC emulation](https://docs.mesa3d.org/drivers/radv.html). Echora checks sampled image support for each shape and format. Where compressed uploads are unavailable the CPU decodes the texture. This switch has no effect on native ASTC support. |
| `ECHORA_ALLOW_OLD_RADV=1` | Run on a Mesa RADV driver older than 26.1.4, which Echora otherwise refuses at start: those versions hang the GPU on the game's task shader draws, and after the kernel resets the GPU every later run hangs until a reboot. For debugging the driver only. |
| `ECHORA_UNBOUNDED_WRITE_WAITS=1` | CPU reads of guest memory wait for every pending shader store through the GPU page table, not only for the dispatches whose analysed write ranges overlap the read. For checking whether a stale read comes from those ranges. |
| `ECHORA_LOCAL_REDUCTIONS=0` or `=bounds` | For eligible compute shaders, the default copies only the proven interval into device-local memory, dispatches the original shader, and copies the result back in queue order. `bounds` keeps the precise write range but skips the local copy. `0` disables both parts for comparisons. |
| `ECHORA_UNIFORMS_IN_PLACE=0`, `=pending` or `=all` | The default keeps aligned shared draw uniforms on the GPU for tracked overlapping writes. Banks used to resolve texture handles on the CPU still use synchronized copies in every mode. `0` forces copies. `pending` also allows pending stores with unknown bounds and can increase frame time variation. `all` can share inputs with no pending writer and has produced incorrect foliage textures. Use it only for diagnosis. |
| `ECHORA_GPU_WORD_CONDITIONS=0` | Disable GPU comparisons between a sample counter and a word in memory. This can force replay to wait for pending writes. |
| `ECHORA_RECYCLE_GPU_ADDRESSES=0` | Issue a new GPU address even for an identical physical pool mapping whose last submission has completed. Use this to check regressions involving pool lifetimes. |
| `ECHORA_REPLAY_CORE=0` | Leave placement to the scheduler. By default on Linux, when the calling thread can use at least eight logical CPUs, Echora reserves one core for GPU replay and runs the workers on the other allowed CPUs. Both stay within the inherited affinity mask. |
| `ECHORA_WORKER_CORES=0` | Keep guest workers on the shared CPU mask while retaining the replay reservation. By default on Linux, when the replay core and enough complete pairs of hardware threads share an L3 cache, each guest worker gets one physical core. This requires one additional core for helpers. Missing topology or incomplete pairs keep the shared mask. [Room measurements](research.md#separate-physical-cores-for-guest-workers). |
| `ECHORA_SUBMIT_CORE=0` | Let the Vulkan submission thread inherit its creator’s CPU mask. When Linux worker placement finds a spare physical core in the same L3 cache, the default assigns submission to that core’s hardware threads. Synchronous submission and hosts without a spare pair keep their existing behavior. [Measurements](research.md#vulkan-submission-on-the-spare-core). |
| `ECHORA_AUDIO_THREAD=0` | Mix the game's sound on the game's own threads under the machine lock, as before, instead of on a host thread of its own. For comparing the two. |
| `ECHORA_NO_DMA_BUF=1` | Copy draws' storage buffers for the GPU instead of sharing guest memory with it through udmabuf (Linux). Sharing is used when `/dev/udmabuf` and the driver allow it. |
| `ECHORA_PACK_DMA_SPANS=0` | Keep individual Linux DMA-BUF imports when rebuilding the GPU page table. Packing discontiguous ranges into fewer imports is enabled by default when the kernel and driver accept them. |
| `ECHORA_DYNAMIC_UNIFORMS=0` | Use ordinary uniform descriptors for graphics. By default, graphics programs within the Vulkan device's dynamic uniform limit can reuse a descriptor set while changing uniform offsets. |
| `ECHORA_SUBMIT_ITEMS=adaptive` | Opt in to [adaptive Vulkan batching](research.md#adaptive-vulkan-batching). Adjust the batch limit between 100 and 128 and the [minimum for early uniform submissions](research.md#submitting-bounded-uniform-writes-earlier) between 16 and 32 based on how often batches fill. |
| `ECHORA_SUBMIT_ITEMS=N` | Change the maximum draws and dispatches per Vulkan submission. The default is 100 so the GPU can start processing work before the CPU finishes recording the frame. [Testing 128](research.md#testing-128-items-per-vulkan-submission) reduced forest replay time but increased room input waits. |
| `ECHORA_REPLAY_CPU=1` | On Linux, compare thread CPU time with elapsed time inside [dedicated replay pieces](research.md#cpu-time-inside-replay-pieces). Adds four system calls per piece. |
| `ECHORA_REPLAY_INLINE=1` | Replay submitted GPU work on the submitting guest thread instead of a thread of its own. |
| `ECHORA_REPLAY_CHUNK=N` | Let other threads access NVN state after at most N replayed commands. The default is 96. By default a waiting caller can take the lock after the first quarter of the chunk, rounded up. Zero disables this budget. |
| `ECHORA_REPLAY_HANDOVER=N` | For profiling, set the earliest handoff to a waiting caller independently of the [chunk limit](research.md#separating-the-replay-handoff-from-the-chunk-limit). Zero permits handoff after one command. Values at or above the limit disable early handoff. This has no effect when the budget or early handoff is disabled. |
| `ECHORA_REPLAY_NO_HANDOVER=1` | Disable early handoff to waiting callers while keeping the chunk limit. Dependencies can still stop a replay. |
| `ECHORA_CPU_INDIRECT=1` | Read indirect draw and dispatch arguments back on the CPU instead of letting the GPU read them (debugging). |
| `ECHORA_PAGE_TABLE=0` | Give translated programs an empty GPU page table, so their global memory reads return zeros (debugging). The page table is on by default. |
| `ECHORA_KEEP_PAGE_TABLE_EXTENT=0` | Shrink the GPU page table to the rounded size of the live pools on every rebuild. The default retains up to 32 MiB of empty tail entries per table to reduce repeated resizing. |

**Translation**

| Variable | Effect |
|---|---|
| `ECHORA_LIFT_OPTIONS=a,b` | Replace the CLI's default set for `lift`: `inline-vector,fused-flags,whole-vector-checks,fp-status-locals,window-memory,untagged-blocks,split-ticks,float-runs`. Use `flat` to turn off the set. See [codegen speed](codegen-speed.md) for measured options. |
| `ECHORA_LIFT_OPTIONS_REGIONS=regions` | Comma-separated region IDs (the hex suffix of `gen-r-<id>`) or a file listing them. Apply `ECHORA_LIFT_OPTIONS` on top of the defaults for those regions only. |
| `ECHORA_LIFT_REPORT=vector-float` | `lift` prints what keeps vector float operations out of runs (`echora_lift::vector_float_report`): run forms in runs and singles, the gaps between them by length and by instruction class, and how many would be in a run under looser rules. Over the regions of `ECHORA_LIFT_OPTIONS_REGIONS` when that is set. Nothing emitted changes. |
| `ECHORA_LIFT_REPORT=sizes` | `lift` prints the 30 largest emitted crates (`echora_lift::size_report`), each with its Rust bytes, the bytes of its structured functions, its functions, the guest instructions its blocks hold, an estimate of rustc's peak memory and its largest function (bytes, blocks, instructions), and writes every crate to `lift-sizes.txt` in the output directory. The estimate (about 120 MiB plus 175 bytes per byte of window code and 300 per byte of structured functions) fits the measured crates within about 20%. Combine with `vector-float` by a comma. Nothing emitted changes. |
| `ECHORA_LIFT_REPORT_WEIGHTS=file` | With `ECHORA_LIFT_REPORT`: weight each block by its window's line `WEIGHT REGIONHEX run_window_NAME` in the file (a profile's samples); windows not listed count nothing. |
| `ECHORA_SHADER_CACHE=dir` | Keep the driver's compiled shader binaries in this folder between runs, so later runs skip compiling them. `echora run` sets it to `shader-cache` in the translation folder. |
| `ECHORA_SHADER_DIR=dir` | Dump every shader stage the game creates, for the `survey` example in `echora-shader` and `shader-check` in `echora-gpu`. |
| `ECHORA_SHADER_TRANSLATOR=plugin\|compare` | Use an installed shader plugin instead of Echora's own translator, or compare the two. `ECHORA_SHADER_PLUGIN=path` names the plugin; see [shader plugins](shader-plugin.md). |
| `ECHORA_HMMA=exact\|subgroup\|coop16` | How the matrix multiplies translate. By default cooperative matrices with 32-bit fragment staging where the device has them, else the subgroup path. |

**Measuring**

To inspect several renderer settings at one camera position, boot once with
`ECHORA_CAPTURE_FRAME=N`, `ECHORA_REPLAY_DIR=DIR` and
`ECHORA_REPLAY_BATCH=1`. Before launch, put a `request-NAME.env` file in
`DIR` for each check. An empty file repeats the frame with the current
settings. Other files can set replay switches, one `NAME=VALUE` per line.
Echora saves the original as `original-N.png`, runs the requests in
filename order, writes each PNG and timing report, renames finished
requests to `done-NAME.env` and resumes the game.
Set `ECHORA_REPLAY_NO_IMAGE=1` in a request to collect timings alone.
The replays share end-of-frame guest memory and GPU resources. Even two
replays with identical settings can produce different images. For visual
comparisons, leave replay disabled and use `ECHORA_CAPTURE_PRESENTS`.
Select adjacent presents to inspect flicker. Measure gameplay FPS on a
moving scene with image capture disabled.

| Variable | Effect |
|---|---|
| `ECHORA_VIDEO_DECODE=cpu` | Decode the movies with rav1d on the CPU (`rav1d` works too). By default they decode on the GPU's video engine (Vulkan Video), and a movie the GPU cannot decode continues on rav1d. See [av1-decode.md](av1-decode.md). |
| `ECHORA_MOVIE_RATE=1` | Every 60 movie pictures, print how many have been decoded, the rate per second and the time since boot. This is the speed measure for the movie; presented frames per second are not comparable there, because loading presents black frames at a load-dependent rate. In the 3D scene, use `ECHORA_PRESENT_RATE`. |
| `ECHORA_PRESENT_RATE=N` | Every N presents, print the count and the rate over those N. |
| `ECHORA_AUDIO_STATS=file` | Every 100 ms, write the host audio counts: samples the game submitted, the device played, silence played for want of samples, samples dropped as a stall's backlog or beyond the one-second bound, and samples queued. Queued samples are the delay the host adds between the game's mixing and the speaker; it should stay within a device period plus 10 ms. |
| `ECHORA_PRESENT_INTERVALS=1` | Include every guest present's timestamp in microseconds from the first present under `nvn.present_timestamps_us` in the run report. Use this for frame-time percentiles and counts of frames over budget. |
| `ECHORA_FRAME_THREAD=ID` | With GPU replay and `ECHORA_PRESENT_INTERVALS=1`, log a [counter snapshot](research.md#guest-work-between-presents) to stderr at each present once the guest thread exists. Use a decimal thread ID from the run report. The benchmark script already enables present intervals. |
| `ECHORA_TIMELINE=file` | Write each thread's guest runs, lock waits, NVN calls and replay pieces over a few presents. Address waits record `park_ADDRESS_KIND_PC` on entry and `wake_THREAD` on a successful signal, both on the waiting thread. Draw-input waits identify uniforms or conditional counters and whether the GPU writer's range was known. |
| `ECHORA_GPU_TIME=1` | Compare time covered by GPU submission intervals with wall time and CPU fence waits. Include per-phase draw recording timings in the run report. |
| `ECHORA_GPU_TIME=items` | Rank draw and dispatch timestamp intervals. Shader labels survive submissions during draw preparation without enabling verbose command logging. Intervals can overlap and include waits for earlier commands. Each item is also charged the time from the previous item's end to its own, which does not overlap and sums to the submission's time. |
| `ECHORA_GPU_TIME_REPORT=file` | With `ECHORA_GPU_TIME=items`, write those totals every few seconds by draw shaders and targets or dispatch program, with the presents covered; recorded layout transitions (`transition`), full barriers (`memory_barrier`) and each submission's end (`submit: ...`) have keys of their own, and `after items` is what remains after a submission's last item. At `ECHORA_PROFILE_FROM`, the file report excludes earlier items even if their timestamps arrive later. See [the counter check](research.md#timing-draws-across-submissions). |
| `ECHORA_COMMAND_LIMIT=N` | Set the replay cache budget in commands, from 1 to 1,600,000. The default is 400,000. Restoring old lists can temporarily use twice the budget. Reports record the active budget in `nvn.command_limit`. |
| `ECHORA_PROFILE_FROM=N` | Reset runtime and GPU statistics at present N to measure a specific part of a run. In parallel runs this includes CPU decoder hooks and [command list publications](research.md#counting-lists-within-the-measured-window) in `nvn.calls`. Guest PC counts, call stacks and the sampling interval restart together. The list cache and present timestamps carry over. |
| `ECHORA_PROFILE_CORE_QUERY=1` | In parallel runs, report each guest thread’s GetCurrentProcessorNumber calls, preemption requests pending at entry, scheduler handoffs, worker parks and machine-lock time in nanoseconds under `thread_model.scheduler.processor_queries`. `ECHORA_PROFILE_FROM` restarts these counts. |
| `ECHORA_ZSTD_CACHE=0` | Decode repeated streams from scratch. By default one completed sequence of matching inputs and outputs can be reused. |
| `ECHORA_REUSE_IMPORTS=0` | On Linux, discard GPU imports when pools are released. Leaves guest page reuse unchanged. |
| `ECHORA_REUSE_PAGES=0` | On Linux, return the storage for every unmapped buffer, including repeated dense mappings. |
| `ECHORA_PROFILE_ZSTD=1` | Report host decoder call counts, requested input bytes and elapsed time by guest thread and size under `thread_model.scheduler.zstd_profile`. Frame and wrapper calls are grouped by output capacity, and streaming calls by input size. Each bucket is rounded up to the next power of two. For parallel stream calls, `parallel_calls` counts calls that release the machine lock. `guest_memory_held_ns` totals lock ownership during checked guest memory access. `machine_lock_wait_ns` includes reacquisition for those accesses and the final return to the scheduler. It excludes the initial boundary wait. The benchmark prints both in ms/frame, summed across threads. `ECHORA_PROFILE_FROM` restarts the measurements. |
| `ECHORA_NVN_PROFILE=1` | Time NVN calls and replay commands. In `nvn.replay_microseconds` each command name maps to its call count and total elapsed microseconds. The total now includes fractions accumulated across calls. Profiling changes command publication and adds overhead. |
| `ECHORA_HOST_PROFILE=file` | Sample the host instruction pointer of every runtime thread and write the samples with the process's memory map, for offline symbolization (no `perf` needed). |
| `ECHORA_PC_STACKS=LO-HI` | Record up to 16 frames per sample for guest PCs in the hexadecimal range `LO <= PC < HI`. The report lists the 32 most frequent chains in `pc_stacks`. The first two entries are the sampled PC and link register, followed by saved return addresses. |
| `ECHORA_PC_SAMPLES_FROM=N` | Sample guest PCs and stacks only from presented frame N on. Every sixteenth host boundary contributes 16 hits. These counts do not measure elapsed time. |

## Timing byte comparisons

Run the synthetic eight-byte comparison without game files or a GPU.

```sh
cargo test --offline --locked --config 'profile.test.package.echora-aot-tests.opt-level=1' \
  -p echora-aot-tests --test byte_runs byte_comparison_cost -- --ignored --nocapture
```

Each row gives nanoseconds per translated call, retired guest instructions
and a checksum of the result and flags. The test computes the expected
totals with the interpreter before timing 2,048 passes over 256 pairs.
Compare the same row across builds with identical compiler settings.
Run the regular `byte_runs` tests too for individual exits and slicing.

Use `byte_search_cost` in place of `byte_comparison_cost` to time
[dependent comparisons](research.md#testing-the-other-word-for-a-terminator).
Each translated comparison selects the next probe in a binary search
over 262,144 synthetic eight-byte keys spaced 64 bytes apart. The
host drives the search and checks every insertion point, including
both ends of the table. Each row covers 128 passes over 256 queries.
The label names the side holding the fixed search key. The time is
nanoseconds per complete search, including dispatch and the host loop.

Use `branched_byte_cost` for the [eight-byte form with separate sign
branches](codegen-speed.md#byte-comparisons-with-separate-sign-branches).
It times window dispatch across a window boundary. Run the ordinary
`byte_runs` tests to check both the branch targets and the register state.

For the [three-byte comparison](research.md#three-byte-comparisons),
replace `byte_comparison_cost` with `three_byte_cost`. The plain comparison
has no terminator test, so it reports four rows. The interpreter test
includes inputs with a different fourth byte and cases with exactly
three accessible bytes at the end of either mapping.

## Timing processor queries

```sh
cargo test --offline --locked -p echora-runtime --lib processor_queries_preserve
cargo test --offline --locked -p echora-runtime --lib \
  --config 'profile.test.package.echora-runtime.opt-level=3' \
  processor_query_cost -- --ignored --nocapture
```

The first test forces two equal-priority threads through worker zero.
It checks handoffs with and without a preemption request, the processor
number, optional profiling and the address of the core used by the
fault watcher. The benchmark pins one guest thread to guest core zero.
It prints worker count and nanoseconds for 50,000 calls. Discard the
untimed output about core size. The first pass of eight is omitted.
Use the median of the remaining seven and alternate build order.
Keep scheduler overrides and tracing disabled for the
[comparison](research.md#passing-guest-cpu-state-to-the-scheduler).

`Machine::core` is now a `Box<Core>`. Generated dispatch still accepts
`&mut Core`. Callers that take ownership of the field can keep the box
or move out its value with `*machine.core`.

To check the deadline and tracing paths, run the following tests.

```sh
cargo test --offline --locked -p echora-runtime --lib worker_slices_and_timers
cargo test --offline --locked -p echora-runtime --lib startup_and_recent_svc_histories
cargo test --offline --locked -p echora-runtime --test wait_timeouts --test sync_stress --test folded_cores --test fault_hook
```

The processor query benchmark has no outstanding timers. Use the
deadline tests to check long slices and the serial path.

## Timing waiting thread counts

Run the [count comparison](research.md#counting-waiting-children-under-the-machine-lock)
with three quarters of the child threads waiting.

```sh
cargo test --frozen -p echora-runtime --lib \
  --config 'profile.test.package.echora-runtime.opt-level=3' \
  parked_worker_count_cost -- --ignored --nocapture
```

Each method counts waiting children 100,000 times per batch. The
benchmark reverses the order each pair and reports the median of
eleven batches per method after two warmups each. Use
`started_counts_match_child_states` to compare all three counts
with the individual thread states across waits and terminations.

## Timing scheduler yields

Use the [buffer benchmark](#timing-concurrent-buffer-calls) command
with the filter `scheduler_yield_cost`. It measures the scheduling
boundary of a SleepThread(-1) call on one host worker. Each call
advances the instruction count by one wake-check interval. The first
case has one runnable thread and the second alternates two. Each
reports the median nanoseconds per call over nine batches of 20,000
after one warmup. Run `idle_yields_share_the_wake_scan_and_resume_once`
to check two waits that complete together.

## Testing worker scheduling

Run `cargo test -p echora-runtime --lib worker_wakes_match` to compare
the wake mask with an individual scheduling check for every idle worker.
Run each diagnostic placement setting in a fresh process because the
scheduler reads some settings once at startup.

The [notification test](research.md#one-targeted-notification-per-worker-wait)
runs with `cargo test -p echora-runtime --lib each_sleeping_worker`.
The route benchmark reports targeted worker notifications sent and
avoided. Under `thread_model.scheduler`, `worker_notifications` counts
workers selected for notification and `worker_notifications_avoided`
counts eligible workers that had already been selected or had yet to
start waiting. Both reset at the profile boundary. Audio and shutdown
broadcasts are excluded. These counters do not measure kernel wakeups.

The [locked renderer measurement](research.md#swapping-the-renderer-at-host-boundaries)
appears when a worker takes the machine lock and swaps in the renderer.
`thread_model.scheduler.locked_renderer` reports `calls` and total
`held_us`. Divide the latter by 1,000 and by the number of measured
intervals for ms/frame. The timer includes waiting for the NVN lock,
the call and subsequent worker selection. It excludes time waiting
for the machine lock. This time already contributes to the host call
and machine lock totals. Calls handled by the recorder or directly
under the NVN lock alone do not contribute. The counters reset at
`ECHORA_PROFILE_FROM`. A present that resets them contributes its
completed boundary time and one call to the new window.

For the [timing comparison](research.md#choosing-which-workers-to-wake),
leave the scheduling overrides unset. Disable debug assertions in the
runtime for this benchmark because they recheck the runnable list
against the full thread table on every scan.

```sh
cargo test --offline --locked -p echora-runtime --lib \
  --config 'profile.test.package.echora-runtime.opt-level=3' \
  --config 'profile.test.package.echora-runtime.debug-assertions=false' \
  --config 'profile.test.package.echora-gpu.opt-level=3' \
  worker_scheduling_cost -- --ignored --nocapture --test-threads=1
```

The filter runs both the wakeup and [busy worker](research.md#selecting-workers-for-preemption)
benchmarks. The latter reports the guest affinity mask in decimal.
With `clear true` it clears each request flag before the next decision.
For correctness run `cargo test -p echora-runtime --lib preemption_targets_only`
with default placement and again with `ECHORA_CORE_MAP=2,2,1,0,3,4`.

For [runnable thread selection](research.md#selecting-the-next-runnable-thread),
replace the filter above with `runnable_thread_selection_cost`. Each
`select` line gives the worker count, waiting thread affinity mask
and median nanoseconds for 50,000 choices. Each decision checks which
thread wins. With default placement, run
`cargo test -p echora-runtime --lib single_core_selection_matches_grouped_order`
to compare direct and grouped selection on all six cores across priority,
affinity, exclusion, spin backoff and round-robin positions.
Use the filter `runnable_index_matches_full_thread_records_at_capacity`
to compare the [contiguous index](research.md#scanning-runnable-children-in-id-order)
with the full records as children start, block, change affinity and
priority, and wake. Run the selection, worker scheduling and yield
benchmarks together to include the cost of changing the runnable set.

## Timing repeated streaming packets

Run the [buffer benchmark](#timing-concurrent-buffer-calls) command
with the filter `stream_cost`. The `repeated_stream_cost` test compresses
a 2,360,000-byte payload. The `expanded_stream_cost` test adds a
compressible suffix for a total of 11,620,352 bytes before compression.
Both feed three packets of up to 1 MiB per iteration. Each test checks
the output and cursor outside the timer and confirms cache use.
It reports median nanoseconds
over 50 iterations following five warmups. Run
`cargo test -p echora-runtime --lib hle::tests` for the dictionary,
changed packet, interleaved stream and inaccessible page cases.

## Timing scratch mappings

On Linux, choose an available logical CPU and pin the test to it.

```sh
taskset -c 4 cargo test --release --frozen -p echora-guest --lib \
  dense_scratch_cost -- --ignored --nocapture --test-threads=1
```

The test keeps 32,768 unrelated written pages live. It maps 11,616,256
bytes, checks the first word for zero, writes 11,339,576 bytes in chunks
of up to 1 MiB and unmaps the buffer. Each reported time is the median
in nanoseconds over 50 cycles after ten warmups. The write time includes
mapping and the zero check.

Check the generated code in the gameplay library before using these
timings to predict a frame rate change. In the [page order trial](research.md#scratch-page-order-and-machine-lock-waits)
the standalone build combined clears that remained separate in the
shared library. To compare the actual libraries, compile the body of
`dense_scratch_cost` as a local executable with
`use echora_guest_shared::memory::*` and `-C prefer-dynamic`. Point
`--extern echora_guest_shared` at the generated release library and
`-L dependency` at its sibling `deps` directory. Use the same Rust
toolchain and dependency features as the runner. Select each matching
library directory via `LD_LIBRARY_PATH` and confirm the path with
`ldd` before timing.

To include guest reads and a separately released last page, run

```sh
taskset -c 4 cargo test --release --frozen -p echora-guest --lib \
  split_scratch_view_cost -- --ignored --nocapture --test-threads=1
```

This maps 11,620,352 bytes and checks the first word through the
guest view. After copying the payload it reads one guest byte every
64 pages, every 16 pages or every page. Stride zero skips these
additional reads. Each cycle makes the last page read-only, unmaps
it and then unmaps the remaining 11,616,256 bytes. The four medians
cover mapping and writing, guest reads, releasing both parts and
the full cycle. Each uses 60 measurements after 20 warmups. Compare
[guest mapping reuse](research.md#reusing-linux-guest-mappings-across-split-unmaps)
at the same stride.

## Timing shared atomic operations

On Linux use the Rust toolchain and dependency features that built the
runner. Set `release` to the absolute path of its generated
`target/release` directory. Choose an available logical CPU.

```sh
mkdir -p work
rustc --edition=2024 -C opt-level=3 -C target-cpu=native -C prefer-dynamic \
    --extern echora_guest_shared="$release/libechora_guest_shared.so" \
    -L dependency="$release/deps" scripts/bench-atomics.rs -o work/bench-atomics
export LD_LIBRARY_PATH="$release:$(rustc --print target-libdir)"
ldd work/bench-atomics | grep libechora_guest_shared
taskset -c 4 work/bench-atomics
```

The columns give the byte offset from an aligned address, operation and
median ns per call over nine batches of 200,000 calls. All operands are
32 bits. The address and width pass through `black_box` each time.
`cas` matches on every call and `miss` never matches. Addition, swap and
compare-and-swap use acquire-release ordering. The acquire load requires
natural alignment. Each batch checks both the sum of returned values and
the final memory word. To compare matching library builds, alternate
their release directories in `LD_LIBRARY_PATH` with the same executable.
See the [atomic helper measurements](research.md#streamlining-guest-atomic-checks).

## Timing shared vector operations

On Linux set `release` to the absolute path of the generated
translation’s `target/release` directory. Use the Rust toolchain that
built the runner and choose an available logical CPU.

```sh
mkdir -p work
rustc --edition=2024 -C opt-level=3 -C target-cpu=native -C prefer-dynamic \
    --extern echora_guest_shared="$release/libechora_guest_shared.so" \
    -L dependency="$release/deps" scripts/bench-simd.rs -o work/bench-simd
export LD_LIBRARY_PATH="$release:$(rustc --print target-libdir)"
ldd work/bench-simd | grep libechora_guest_shared
taskset -c 4 work/bench-simd words
taskset -c 4 work/bench-simd integer
taskset -c 4 work/bench-simd float
taskset -c 4 work/bench-simd transfers
taskset -c 4 work/bench-simd replicate
taskset -c 4 work/bench-simd roots
```

Each line gives a case, total nanoseconds and a checksum. Divide by
500,000 calls for `words`, [`float`](research.md#scalar-conversions-and-pairwise-sums), [`integer`](research.md#integer-vector-operations-on-words) or [`roots`](research.md#vector-square-roots-on-positive-normal-inputs)
and 250,000 for `transfers` or [`replicate`](research.md#replicating-loaded-elements-across-vector-lanes).
Float cases give source and destination precision (S or D) and a flag
for an exact input set. The mixed set divides integers by eleven.
Pairwise Add cases use exactly representable sums and give the
full-width flag and starting FPSR (16 means IXC set). The checksum
includes the final FPSR.
Integer cases report the full-width flag for unary operations. NOT
uses bytes and the other unary operations use 32-bit words. ADDW uses
16-bit addends and reports the signed and upper-half flags in order.
Replicate cases give the register count, element width in bits and
full-width flag. The checksum includes every destination register and
the byte count returned for writeback. For roots, false selects two lanes and
true selects four. The number after the checksum is the final FPSR.
The inputs are positive normal single-precision values. Transfer names
give register count, interleave, element bits, full-width flag and
load flag in order. For a comparison, confirm the resolved library
path and compare checksums before timing. Use matching compiler and
crate versions. Alternate run order, discard two warmup pairs and
compare medians across 12 pairs. These tests exclude GPU work.

## Timing concurrent buffer calls

Run the [buffer registry benchmark](research.md#parallel-buffer-registration)
with the same set of CPUs available to each build.

```sh
cargo test --frozen -p echora-runtime --lib \
  --config 'profile.test.package.echora-runtime.opt-level=3' \
  --config 'profile.test.package.echora-runtime.debug-assertions=false' \
  --config 'profile.test.package.echora-gpu.opt-level=3' \
  buffer_registry_cost -- --ignored --nocapture --test-threads=1
```

Each worker sets the builder device, resets the builder, sets storage,
initializes a buffer, checks its GPU address and finalizes it 32,768
times. The reported nanoseconds divide elapsed time, including worker
startup and shutdown, by the total number of iterations across workers.
Each worker rotates through 256 addresses. All share one pool and the
test verifies its final buffer count. No GPU is required.

## Classifying missed 60 Hz intervals

Set `ECHORA_FRAME_THREAD` to a guest thread ID from a previous run.
After running the benchmark, use the trial directory printed at startup.
For example, the forest window uses

```sh
python3 scripts/frame-work.py TRIAL/run.log 3800 4600 --budget
```

For the room use 4000 and 5600. The optional section counts intervals
longer than 16,667 µs, then groups those intervals by which execution
counters also exceeded that threshold. Guest covers the selected thread.
Replay measures elapsed time inside replay pieces. Lock waits appear
separately. Neither means both execution counters fit individually.
They can overlap and work crossing a present can be credited later.
Use the [route measurements](research.md#execution-counters-in-late-intervals)
to choose what to trace. Run `python3 scripts/test-frame-work.py` to
check the cutoff and counter handling.

## Measuring replay gaps

Collect a short `ECHORA_TIMELINE` during a repeatable run. Set
`ECHORA_TIMELINE_FROM` to the first present and
`ECHORA_TIMELINE_PRESENTS` to the number of intervals. The trace is
written when that window ends. Use a separate run for FPS measurements.
Pass the relevant foreground guest thread IDs from your own run.
For the [two measured routes](research.md#foreground-recording-between-replay-pieces)
we used the following command.

```sh
python3 scripts/replay-gaps.py trace.txt 1 62 63 64 65 66 67 68 69 70 71 72
```

A gap is time outside replay pieces and replay lock waits. All gaps
include trace boundaries. The remaining rows cover gaps bounded by
replay on both sides lasting at least 1,000 µs (change with
`--min-us`). GPU pre-waits take priority over other traced NVN calls,
lock waits and replay observation. The script divides the remaining
time by the number of foreground guest runs active at once.

The last row counts solo time inside `guest-with-recorder` spans.
Each marks an entire guest run with one or more successful recorder
calls. Older traces lack this marker and report zero for that row.
Run `python3 scripts/test-replay-gaps.py` to check overlap accounting.

## Timing short command buffer recordings

Use the [buffer benchmark](#timing-concurrent-buffer-calls) command
with the filter `short_recording_cost`. One worker repeatedly replaces
a single draw at the same control address. The script initializes the
buffer, sets both callback properties, adds command and control memory,
records and publishes a draw, queries both used sizes and the callback
data, then finalizes the buffer. It reports the median time per script
over nine batches of 8,192 iterations. The draw never reaches a GPU.
Leave room for the cleanup thread when comparing CPU placements.

Run `cargo test -p echora-runtime --lib command_buffers_record_concurrently`
to exercise eight workers. The test checks memory use, handle reuse
and command contents. The `publishing_at_reused_control_memory` test
checks that replacement preserves the commands held by a prior submit.

## Timing command list lookups

Use the [buffer benchmark](#timing-concurrent-buffer-calls) command
with the filter `list_touch_cost`. The test looks up handles in a
registry of 4,096, 65,536 or 262,144 live lists. Each lookup refreshes
the use order, takes a shared reference and releases it. The lists
contain no commands. No GPU or game data is required.

For each size, discard the first two of nine batches and divide the
median remaining batch time by 131,072 to get ns/lookup. Use the same
logical CPU across builds and alternate their order. See the
[layout comparisons](research.md#replay-lookups-for-nested-command-lists).
To check eviction and reuse separately, run the regular tests with
filters `command_order_matches_clock_scan` and `command_budget_archives`.

For [nested calls](research.md#separating-live-command-list-lookups-from-archive-restores),
use the same command with the filter `nested_list_replay_cost`. Run
without command logging, capture, profiling or timelines. A permutation
visits 32,768 single-scissor lists. Each caller command references one
or eight lists. Replay pauses every 96 commands including caller
commands. The test checks the final scissor, use clock and queue drain
after each pass. Take the median of the ten reported times per group
and divide by 32,768 for ns per called list. The three warmups are
excluded. Also check [short recording](#timing-short-command-buffer-recordings)
to measure the cost of publishing new lists.

## Timing register command recording

Use the [buffer benchmark](#timing-concurrent-buffer-calls) command
with the filter `register_recording_cost`. Keep call tracing and
command logging disabled. A single producer writes 8,192 groups
of eight commands to one buffer in each of four workloads.

* The register batch binds two textures, a uniform, storage, a vertex
  buffer and a program, then sets a scissor and records an instanced
  indexed draw.
* The counter and state batch records a deferred texture array, reports
  and resets a counter, sets conditional and unconditional rendering,
  then sets polygon offset clamping, depth clamping and depth range.
* The packed batch binds blend, color, channel mask, polygon and
  depth/stencil states, then repeats blend, color and polygon. It
  reuses one checked guest address and checks the last packed word.
* The array batch repeats a viewport, scissor, depth range and another
  scissor twice per group. Each command reads one entry from checked
  guest memory. The benchmark checks the captured words.

For each workload the benchmark reports median nanoseconds for all
65,536 commands over eleven passes after two warmups. It reuses capacity
and excludes list publication and replay. Compare with the
[short recording benchmark](#timing-short-command-buffer-recordings)
because [separating the recording path](research.md#separating-command-recording-from-object-calls)
had opposite effects on the two workloads. Use
`register_recordings_match_full_capture` to compare the recorded
arguments and command memory use against the full path. Run
`packed_recordings_capture_each_word_before_replay` to check read
widths at a page boundary, changes to the source after binding,
null pointers and faults without a partial command.

## Timing render target changes

Use the [buffer benchmark](#timing-concurrent-buffer-calls) command
with the filter `render_target_cost`. Disable tracing and command
logging. The test records and replays 16,384 target changes for each
of one, four and eight color targets. It then classifies a mix of
floating, signed and unsigned fragment outputs the same number of
times. No GPU or game data is required.

Each line after the target count reports batch nanoseconds for
recording, replay and output classification in that order. Take the
median of each column over the nine printed passes and divide by
16,384. The first three passes are excluded. See the
[paired results](research.md#recording-and-replaying-render-targets).

Run `cargo test --frozen -p echora-runtime --lib render_target_capture`
to check sparse color slots, depth tracing, view snapshots, invalid
counts, page faults and clearing old slots when the target count falls.

## Timing recorded graphics state

Run with GPU execution, profiling, command logging, frame capture and
timelines disabled. Use the same CPU for each build.

```sh
cargo test --offline --locked --config 'profile.test.package.echora-runtime.opt-level=3' \
  -p echora-runtime --lib snapshot_binding_cost -- --ignored --nocapture
```

Each group of ten lines gives nanoseconds per 65,536-command batch
after three warmups. In order, the groups change snapshot allocations
every bind, every other bind and once per state for the whole batch.
Properties are empty to isolate command routing and ownership costs.
The benchmark checks the final snapshot and both argument arrays for
every state. Run `equal_vertex_arrays_share_snapshots` to check changed
guest bytes and captured arguments. Compare the [measurements](research.md#replaying-recorded-graphics-state)
with the two mixed workloads below.

Run `replay_applies_state_changes_one_budget_unit_at_a_time` with
and without `ECHORA_NVN_PROFILE=1`. It alternates vertex and raster
bindings, replacing the snapshots and clearing captured words in
later commands. Each pause checks the latest arguments, snapshot
identity and descriptor epoch. See the [queue comparisons](research.md#routing-state-changes-during-queue-replay).

For [packed raster states](research.md#replaying-packed-raster-state-directly)
use the same CPU and logging settings. Each batch replays the same
640-command list 100 times. Each five-command group binds depth and
stencil, blend, color, channel masks and polygon state. The values
alternate between groups. The test checks the latest snapshots and
arguments after each batch. Recording is outside the timed loop.

```sh
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo test --release --frozen -p echora-runtime --lib packed_raster_binding_cost \
  -- --ignored --nocapture
```

Run `packed_raster_binds_match_named_snapshots_without_expanding_them`
to compare all decoded fields with the named property path.

## Checking repeated DMA-BUF imports

On a Linux GPU with DMA-BUF import and access to `/dev/udmabuf`, run
the following tests. The environment flag makes a missing device or
unavailable import fail the test.

```sh
ECHORA_REQUIRE_PACKED_DMA=1 cargo test --frozen -p echora-gpu --lib spare_import_requires_the_same_live_pages
ECHORA_REQUIRE_PACKED_DMA=1 ECHORA_GPU=1 cargo test --frozen -p echora-runtime --lib repeated_pool_only_reuses_imports_while_guest_pages_survive
```

The renderer test replaces the backing pages under the same file offset.
The runtime test cycles through five pools with dense and sparse CPU
writes and checks the GPU result through guest memory each time.
Use the default settings for both reuse switches. The benchmark reports bytes imported and
bytes restored across pool releases. These count mapped spans, including repeated
uses of the same pages. They do not measure data transfer volume.

## Timing uniform checks before a draw

Run either gameplay preset with `ECHORA_GPU_TIME=1`. The benchmark
prints two [replay timings](research.md#timing-uniform-checks-before-a-draw)
when a pending GPU write prompted replay to check a draw's uniforms.

- `Replay uniform program` measures program lookup, including vertex
  layout selection for non-mesh draws.
- `Replay uniform dependencies` measures the search for the latest
  GPU write affecting the bound uniform ranges.

Both cover completed checks, including repeated checks when replay
resumes. They exclude submission and waiting. The report stores
`stat: replay uniform checks` and the totals in
`stat: replay uniform program ns` and
`stat: replay uniform dependencies ns`. The benchmark divides each
total by the check count for ns/check and by the number of present
intervals and one million for ms/frame. These times are inside GPU
replay and outside the draw timer. A timeline also enables them.
Leave both timing options off for FPS comparisons.

When moving uniform checks, compare the sum of both
early timers and total draw time. Program lookup and buffer binding
can [move into the draw](research.md#predicting-uniform-waits-by-program).
Run `ECHORA_GPU=1 cargo test -p echora-runtime --lib replay_input_wait_tests::copied_uniform_waits`
on a Vulkan host to check synchronization when a draw reaches the copy
without an early check. The test returns early without a GPU backend.

## Timing graphics program allocations

Use the [queued binding command](#timing-queued-bindings) with
`bound_program_cost` as the filter. For the [inline storage trials](research.md#storing-translated-stages-inside-graphics-programs)
also pass `--config 'profile.test.package.echora-runtime.debug-assertions=false'`
before the filter. Each batch constructs and drops 64 groups of 512
shared programs with two translated stages, empty descriptors and
default layouts. The test prints ten batch times in ns after three
warmups. Compare medians and keep the allocator settings identical
within a pair. On glibc, repeat with `MALLOC_TRIM_THRESHOLD_=16777216`
set only for the test process to check sensitivity to heap trimming.

Use the same flags with `program_pair_cost` to compare construction
and reuse within one process. Pin the test to one CPU and add
`--test-threads=1` after `--`. Each line gives the format change
period, whether reuse was enabled and ns per 32,768 programs. Period
zero keeps all formats stable. Period five changes every fifth pair
on each round. Period one changes all pairs. The test alternates
order and prints 16 pairs per period after two warmups. Divide batch
times by 32,768 before taking the median. For coverage of the cache
key, alternating formats, eviction and retained draws run
`cargo test --frozen -p echora-runtime --lib program_pair`. The
[four-slot comparison](research.md#keeping-four-program-variants-per-shader-pair)
uses only the `true` lines from each executable. For periods five
and one the benchmark alternates two formats per changing pair, so
both variants fit after warmup. It does not measure eviction pressure
from five or more variants.

## Timing queued bindings

Run this with command logging, frame capture, timelines and NVN
profiling disabled to measure ordinary replay.

```sh
cargo test --offline --locked --config 'profile.test.package.echora-runtime.opt-level=3' \
  --config 'profile.test.package.echora-gpu.opt-level=3' -p echora-runtime --lib \
  replay_binding_cost -- --ignored --nocapture
```

The benchmark discards three warmups and prints ten timings in ns for
a complete batch. It checks the last texture, buffer and scissor values.
For a paired comparison, pin both binaries to the same CPU, alternate
the order of builds and compare the medians of the ten timings.

Use `replay_blend_color_cost` to measure 65,536 changes to the four
constant blend channels. Each command has its own captured words
and guest pointer. The check reads back all four words and the last
pointer after replay. Recording and guest memory reads are outside
the timed interval.

Use `replay_mixed_binding_cost` to test the same queue with more
state changes. Each group of 16 commands has seven single-slot
bindings, seven fresh state snapshots, one program bind and one
scissor. The snapshots have empty property maps. The test checks
programs, buffer and texture slots, snapshot identities and scissors
after each batch. It measures dispatch and state replacement without
draws or GPU waits. Compare it with the binding-heavy case before
[testing a decoder change in gameplay](research.md#matching-single-slot-command-names-during-replay).

For [program binding replay](research.md#program-bindings-by-stage),
replace `replay_binding_cost` with `replay_program_binding_cost`. This
changes one texture bind per 32 commands to a program bind and checks
the resulting handles in four slots. Run
`cargo test -p echora-runtime --lib mesh_fragment_rebind` to check
fragment selection with synthetic stage headers. With
`ECHORA_WORK_LOG=FROM-TO`, draw and dispatch lines now list the bound
program handle for each occupied stage bit.

Replace `replay_binding_cost` with `replay_vertex_binding_cost` to
include [one vertex buffer bind per eight commands](research.md#vertex-buffer-bindings-by-stream).
Run `cargo test -p echora-runtime --lib vertex_bindings_survive` with
and without `ECHORA_NVN_PROFILE=1` to check that a paused queue retains
the right vertex stream and that a zero address clears the binding.

See [single-slot replay](research.md#single-slot-binding-replay) and
[texture change tracking](research.md#tracking-texture-changes-by-stage).
Run `cargo test -p echora-runtime --lib texture_changes_are_independent`
to check that a change in one stage leaves other stages untouched.
Run `cargo test -p echora-runtime --lib replay_resumes_mixed_bindings`
with and without `ECHORA_NVN_PROFILE=1` to check both execution paths
with a two-command budget.

To measure [deferred texture arrays](research.md#reading-deferred-binding-arrays),
substitute `deferred_texture_cost` for `replay_binding_cost`. It prints
the mean ns per command over 32,768 changes at each array size.
Run `cargo test -p echora-runtime --lib array_bindings_read_all` to
check capture timing, unreadable arrays and the 32-slot limit. With
Vulkan available, `ECHORA_GPU=1 cargo test -p echora-runtime --lib deferred_texture_bind_reads`
checks that two GPU-written handles reach the right slots while the
next handle stays on the GPU.

## Testing guest uniform reuse

With a Vulkan device available, run the renderer tests for
[uniform upload reuse](research.md#choosing-a-uniform-upload-by-address-and-length)
and verify the rendered colors after guest memory changes.

```sh
for dynamic in 1 0; do
  ECHORA_DYNAMIC_UNIFORMS=$dynamic cargo test --frozen -p echora-gpu --lib -- \
    uniform_cache_distinguishes guest_uniform_reuse short_uniform_reuse a_triangle_draws --test-threads=1
done
```

These tests return early without a device. The collision test also
requires a CPU-cached ring. The triangle test changes the color at the
same address between draws for 12-byte and 512-byte bindings. The
short uniform test changes the last byte of each binding and checks
zero padding through the end of the descriptor range. Compare `stat: ring upload bytes` and
`stat: uniform upload bytes reused` per draw across matching routes.
The first counts all ring uploads. The second measures avoided uniform
copies including padding. Hits still read guest memory for comparison.
When [testing cache capacity](research.md#measuring-uniform-cache-conflicts),
check the cost of repeated hits as well as upload traffic. Compare
presents 3,900–4,600 separately from the first 100 forest intervals
to see whether a change also helps after the approach.

### Timing uniform cache hits

On a Vulkan device with a CPU-cached ring, use an optimized test build.

```sh
cargo test --frozen --config 'profile.test.package.echora-gpu.opt-level=3' \
  -p echora-gpu --lib uniform_hit_cost -- --ignored --nocapture --test-threads=1
```

Each line gives the guest length in bytes and median nanoseconds for
131,072 hits over eleven passes after two warmups. The benchmark checks
the padded byte count after each pass and rejects fresh uploads. It
uses a matching host slice for the comparison, excluding guest address
translation and Vulkan draw submission.

## Testing uniform updates

Run `cargo test -p echora-runtime --lib uniform_update` to check the
recorded words, padding and write boundaries. Use a Vulkan device for
`a_queued_uniform_update_waits_for_an_aliased_read_only`. That test can
skip without the required GPU features.

With timeline semaphores available, run
`ECHORA_GPU=1 cargo test -p echora-runtime --lib uniform_update_yields`
with inline replay disabled. A semaphore holds back a read of an alias.
The test checks that a write touching that span only through padding
can proceed. Extending the write by one byte must leave it queued until
the reader finishes. Resuming replay must update exactly five bytes.

## Testing mapped reads on Linux

Run
`ECHORA_GPU=1 cargo test --frozen -p echora-runtime --lib invalidate_stops_at_the_last_alias_writer -- --nocapture`
with threaded replay. Look for `checked earlier writer on imported guest memory`.
The test can return early if the driver cannot import the backing pages.
With timeline semaphores, it checks that waiting through an alias can
finish at the first batch while a second batch remains unsubmitted.
A marker inside a batch still uses the earlier event check.
The report counter `stat: mapped reads waiting on the submission timeline`
counts wait attempts, including retries after the one millisecond timeout.

For [earlier writes with unknown bounds](research.md#waiting-through-earlier-writes-with-unknown-bounds),
use the filter `invalidate_waits_for_an_unbounded_writer` with the same
command. Check for `checked earlier unbounded writer on imported guest memory`.
The test keeps the first submission as a dependency for every byte.
A later disjoint write can stay unsubmitted. Extending the read by
one byte into the later write or adding a new unbounded write must
restore the full dependency.

The [benchmark](research.md#submitting-mapped-writes-at-guest-signals)
reports GPU pre-waits by call (mapped read or blocking sync) and
target (marker or submission). Each check counts one selected target,
even if already complete on the first poll. A single call may check
up to three targets if replay progresses between checks. Calls with
no target do not contribute. Timings include selecting the target,
waiting and reacquiring the NVN lock. They exclude the actual NVN
call afterward. Durations can overlap across threads. Reports store
nanoseconds under `stat: mapped read marker ns` and the corresponding
keys for the other three cases. The benchmark divides by the measured
present count to report ms/frame.

## Stress testing uniform updates

For a [stress comparison](research.md#queueing-uniform-updates-behind-shared-readers)
set `ECHORA_UNIFORMS_IN_PLACE=all` on the forest benchmark. This
increases the chance of sharing a buffer with a pending GPU read.
The shared update count measures transfers recorded behind active
readers. The deferred count measures pauses. One command can pause more
than once. Leave this override unset for ordinary gameplay measurements.

To reproduce the [CPU measurements](research.md#capturing-uniform-updates),
replace `replay_binding_cost` in the preceding benchmark command with
`uniform_update_cost`. Each line reports the size in bytes and the
mean elapsed nanoseconds per capture and replay over about 4 MiB.
The test uses checked guest memory with the GPU backend disabled.

## Testing vertex reads

Run `cargo test -p echora-shader --lib vertex_pulling_decodes` with
`spirv-val` installed. The simulator checks the decoded components and
counts the two vector loads from the attribute table, up to two page table reads and
up to five data reads for a [partial vertex element](research.md#reading-vertex-data-once).
The test maps adjacent guest pages to separate allocations and also
checks each page missing in turn.

The same test counts executed unsigned divisions with five stream
divisors and a nonzero base instance. It compares packed 11/11/10
floating-point inputs against the CPU decoder, including NaN payloads.

The simulator also checks [both ends of a one-page table](research.md#sharing-page-checks-for-vertex-inputs)
and verifies that address overflow causes no page or data reads.
Run `cargo test -p echora-runtime --lib vertex_layouts_reuse` to check
attribute offsets at and beyond the last representable byte.

Run `cargo test -p echora-gpu --lib a_triangle_draws_with_a_uniform_color`
on a Vulkan device with buffer device addresses and shader objects.
The vertex test compares pixels from aligned positions with those from
an unaligned stream crossing a page. Unsupported devices can skip it.

## Timing texture source lookups

Run the [source lookup benchmark](research.md#ruling-out-render-targets-before-decoding-texture-properties)
with a Vulkan device. The fixture first samples a 32 × 32 cached upload,
then clears a render target for the same texture and checks that the
next sample selects that target. Each result is the median of eleven
batches of 100,000 lookups. The benchmark times CPU source selection
without recording draws.

```sh
ECHORA_GPU=1 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo test --release --frozen -p echora-runtime --lib texture_source_lookup_cost \
  -- --ignored --nocapture
```

## Timing texture binding eviction

Run the [binding eviction benchmark](research.md#checking-changed-texture-bindings)
without a Vulkan device.

```sh
cargo test --offline --locked --config 'profile.test.package.echora-runtime.opt-level=3' \
  -p echora-runtime --lib binding_eviction_cost -- --ignored --nocapture
```

Each row reports the number of changed objects and nanoseconds for
256 scans. Take the median of the eight batches after warmup and
divide by 256. Run `cargo test -p echora-runtime --lib an_invalidated_texture`
to check matching objects, views and shared storage across two queues.

## Timing descriptor registration

Run the [eviction command](#timing-texture-binding-eviction) with the
filter `descriptor_registration_cost`. The test keeps 512 bindings
and uses an uninitialized pool to isolate the registration scan from
descriptor storage. Each row reports the first slot ID and total
nanoseconds for 4,096 registrations. Take the median of eight measured
batches and divide by 4,096. Slot ranges starting at 512 are absent.
Those starting at 4,096 collide with the cached slots. The range
starting at zero evicts and reinserts each matching handle.
Run `cargo test -p echora-runtime --lib registrations_evict_exact_slots`
for texture and sampler updates across active and idle queues.

## Testing texture cache checks

Run `cargo test --frozen -p echora-runtime --lib texture_cache_policy_follows`
to check pool handle reuse with different CPU access flags. It covers
the builder fallback, published allocation and finalization without a GPU.
On a Vulkan host, also run the following to check writes between draws
and after many unchanged frames.

```sh
ECHORA_GPU=1 cargo test --frozen -p echora-runtime --lib -- \
  uncached_texture large_uncached_upload sampled_storage_is_rechecked --test-threads=1
```

Run `cargo test -p echora-runtime --lib texture_sample` to check
[changes beside unmapped pages](research.md#texture-changes-beside-unreadable-pages)
and compare the live sampler with individual reads. To time cache
checks without launching the game, optimize the guest memory and
hashing code as well as the runtime.

```sh
cargo test --offline --locked \
  --config 'profile.test.package.echora-runtime.opt-level=3' \
  --config 'profile.test.package.echora-guest.opt-level=3' \
  --config 'profile.test.package.twox-hash.opt-level=3' \
  -p echora-runtime --lib texture_sample_cost -- --ignored --nocapture
```

Each row gives the memory mode, texture size in bytes and median ns
per check over nine batches. The `true` rows keep the 64 MiB
rotation with 2,048 checks per batch. The `wide` rows visit 4,096
different starting pages in a 256 MiB mapping, cycling through all
64 offsets within a cache line. Both modes include 48 KiB and
72 KiB to bracket the [AVX2 prefetch threshold](research.md#skipping-prefetch-on-short-texture-strides),
256 KiB and 512 KiB textures, and the fallback one byte above
16 MiB. On x86-64 with AVX2 the contiguous gather prefetches
16 reads ahead only for storage larger than 64 KiB through 1 MiB.
The `false` rows use checked memory with the second half
missing. The benchmark allocates the mapping once per run.

The reference test compares unaligned reads through the last byte
of the mapping on both sides of the 16 MiB boundary. It checks all
64 offsets for eight sizes from 16,385 bytes through 16 MiB,
including 65,535, 65,536 and 65,537 bytes. Guest
addresses can be unaligned even with an [aligned scratch buffer](research.md#aligning-the-texture-sample-buffer).
Compare both rotations and check gameplay before adopting a change.
[Hashing during the read](research.md#hashing-live-texture-samples-during-the-read)
saved time per check but reduced room FPS in most comparisons.

For a GPU replay, look under `nvn.gpu_notes` in the trial's
`report.json`. The `stat: texture checks` and `stat: texture check
microseconds` totals also appear with a suffix for each nonempty
storage size range. The suffixes are `up to 16 KiB`, `16-64 KiB`,
`64-256 KiB`, `256-1024 KiB`, `1-16 MiB` and `over 16 MiB`. Each
finite upper bound belongs to the smaller range. Sizes refer to raw
storage, including mip levels and padding. The timer includes checks
against shadows and chunk hashes. A hit that returns a texture already
checked this frame bypasses the timer.

Divide each range's time by the number of measured frame intervals
to find the cost per frame. Counts sum exactly. Each duration rounds
down to whole microseconds after accumulation, so the sum of the six
times can fall as much as five microseconds below the overall total.
Run `cargo test -p echora-runtime --lib texture_check_sizes` for a
CPU-only check of the boundaries and rounding. See the
[storage size measurements](research.md#texture-check-time-by-storage-size).

## Testing large tiled uploads

Run `cargo test -p echora-runtime --lib parallel_unpack` to compare
parallel and serial output byte for byte. It covers nonzero rows,
partial bands, a volume slice, short storage and the 8 MiB threshold.
For the [288 MiB depth upload](research.md#unpacking-large-textures-during-loading),
use a Vulkan device supporting 12,288 × 12,288 D16 images.

```sh
cargo test --offline --locked \
  --config 'profile.test.package.echora-runtime.opt-level=3' \
  --config 'profile.test.package.echora-gpu.opt-level=3' \
  -p echora-runtime --lib tiled_depth_upload_cost -- --ignored --nocapture
```

Each `depth-upload` line gives the pair number, worker count, conversion
time and total upload time through the final flush, both in microseconds.
Pair zero warms the renderer. The test creates a fresh image per upload
and uses synthetic data. It explicitly compares one and four workers.

## Testing texture gathers

Run `cargo test -p echora-shader --lib bindless_per_tap` with
`spirv-val` on the path to validate the generated shader and check all
four texture reads in the simulator. Run
`cargo test -p echora-gpu --lib compute_texture_reads_match` on a
Vulkan device with shader objects, buffer device addresses, texture pool
support and extended image gathers. The GPU test can skip unsupported
cases. The 4×4 test image has a common base at (1, 1). Left, right,
up and down must read indices 4, 6, 1 and 9 in order. Distinct signed
and unsigned values catch swapped taps. The normalized case also
checks two packed pairs of half-precision results. For the
[2×2 square](research.md#combining-adjacent-texture-reads), the expected
indices are 5, 6, 9 and 10. Run
`cargo test -p echora-shader --lib compute_fetch_and_per_tap` to verify
that the simulator sees one gather and returns those four corners
in row order on a 2×2 image.

Run `cargo test -p echora-shader --lib guarded_writes_invalidate` for
[conditional register writes](research.md#keeping-unchanged-offsets-across-conditional-instructions).
A write to another register must still allow one gather. A conditional
change to an offset must keep four gathers and return the right texels
whether the condition holds or fails.

To inspect a local set of captured stages, supply its directory as
`$stages` and an existing private output directory as `$out`.

```sh
SURVEY_KEYS='*' SURVEY_SPV_DIR="$out" cargo run -p echora-shader --example survey -- "$stages"
for module in "$out"/*.spv; do
  spirv-val --target-env vulkan1.3 "$module" || exit 1
  spirv-dis "$module" | grep -c ' OpImageGather '
done
```

To time translation alone, leave `SURVEY_SPV_DIR` unset. Pin both
builds to the same CPU and alternate their order. The survey prints
the total time spent in the translator, excluding file reads.

```sh
SURVEY_TIME=1 SURVEY_KEYS='*' cargo run --offline --locked \
  --config 'profile.dev.package.echora-shader.opt-level=3' \
  --config 'profile.dev.package.echora-shader.debug-assertions=false' \
  -p echora-shader --example survey -- "$stages"
```

See the [readback comparison](research.md#per-tap-gathers-from-the-texture-pool).

## Testing indirect counts

Run the GPU tests with Vulkan synchronization validation enabled.

```sh
cargo test --offline --locked -p echora-gpu --lib workgroup_limits
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT cargo test --offline --locked -p echora-gpu --lib indirect
```

The grid test checks both buffer device addresses and the transfer
fallback. It reads back the dispatch dimensions and the driver uniform
for two different grids. The first follows a compute write directly.
A transfer replaces the second grid's Z count before the read and
forces a new dependency. Both paths require a barrier between preparing
the grid and consuming it. Run the same command with the test filter
`a_dispatch_stores_a_uniform` to check consecutive dispatches, distinct
host uploads, the following guest barrier and a fresh submission.
The mesh test checks that the output barrier
remains in place even when a preceding barrier orders the count source.
The range tests cover alignment and arithmetic overflow. Callers still
need to supply a live buffer with four bytes for a mesh count or
twelve for a compute grid at the given offset.

Run `ECHORA_GPU=1 cargo test -p echora-runtime --lib indirect_arguments_follow`
with Vulkan available. It checks the selected buffer and offset by reading
the count bytes back for [overlapping allocations](research.md#indirect-counts-in-overlapping-buffers).
Run `ECHORA_GPU=1 cargo test -p echora-runtime --lib new_report_supersedes`
for overlapping counter writes and `cargo test -p echora-gpu --lib resident_copies`
for copy bounds and pending source and destination reports. These tests
can skip without a GPU backend.

Run `ECHORA_GPU=1 cargo test -p echora-runtime --lib late_alias` to check
a buffer created after a pending report. The test reads a 64-byte buffer
and checks timestamp 42 between guest words 7 and 9. It also checks that
the original buffer still owns writeback and binding completes without
waiting for a submission.

In gameplay reports, `stat: indirect grids gathered on GPU` counts
complete grids assembled by GPU copies. The separate counter
`stat: indirect arguments gathered across mirrors` records fallbacks
to the guest memory path.

## Testing visibility counter order

Run `cargo test -p echora-gpu --lib pending_reports_precede` with a
Vulkan device that supports buffer device addresses. The test can skip
without that feature. It checks a clear crossing the first four bytes
of a count and an upload crossing the last four bytes of a timestamp.
Adjacent writes must leave the counter pending. See the
[ordering regression](research.md#ordering-counter-reports-before-buffer-writes).

Run `cargo test -p echora-gpu --lib dispatch_sees_pending` with shader
objects and buffer device addresses enabled. The test skips if either is
unavailable. It checks [storage and indirect reads](research.md#visibility-reports-used-by-shaders)
and confirms that disjoint reads leave the batch open.
Run `ECHORA_GPU=1 cargo test -p echora-runtime --lib page_table_publishes`
on a device with buffer addresses to check first mapping, cached reuse
and readback of two private reports.

To measure [counter recording](research.md#recording-repeated-visibility-reports)
and [copy-back](research.md#copying-completed-reports-back) on a Vulkan
device, run the manual test below. It reports recording time per pair and
copy time per 512-report batch. By default the test flushes before
timing copy-back. Set `ECHORA_BENCH_PENDING_REPORTS=1` to enter
copy-back with the reports still pending. Both modes subtract the
nanoseconds spent inside the renderer flush using a test-only counter.
The remaining time includes bookkeeping. Each pass checks all timestamps
and rejects mirror transfers outside the timed section. Spacing 32
leaves a 16-byte gap between reports. Spacing 16 exercises a single
merged range. Use the same driver for comparisons.

```sh
ECHORA_GPU=1 cargo test --offline --locked \
  --config 'profile.test.package.echora-runtime.opt-level=3' \
  --config 'profile.test.package.echora-gpu.opt-level=3' \
  -p echora-runtime --lib sample_report_cost -- --ignored --nocapture
```

Run `ECHORA_GPU=1 cargo test -p echora-runtime --lib adjacent_reports_use_history`
to check a mixture of adjacent and isolated reports both with queued
work and after a flush. Each case runs with intact history and then
with the middle ID removed. The latter must copy the whole batch from
the mirror. To reproduce the [completed report comparison](research.md#looking-up-completed-reports-once),
omit the GPU crate optimization override in the benchmark above.

To measure [pending report lookups](research.md#looking-up-pending-visibility-reports)
on a device with buffer addresses, run the command below. Each row gives
the batch size, write stride and median nanoseconds per lookup. Stride 1
writes in order and stride 47 visits the same slots in a different order.
The timer excludes recording, submission and readback.

```sh
ECHORA_GPU=1 cargo test --offline --locked \
  --config 'profile.test.package.echora-gpu.opt-level=3' \
  -p echora-gpu --lib pending_lookup_cost -- --ignored --nocapture
```

Replace `pending_lookup_cost` with `report_resolve_cost` to measure
[repeated destinations](research.md#repeated-visibility-report-destinations).
Each row gives the number of distinct destinations and median nanoseconds
to record 512 resets, reports and their combined resolve. The test reads
back every destination after each batch, outside the timer.

Run `cargo test -p echora-gpu --lib resident_reports_store` to check
out-of-bounds and retired destinations, repeated stores, partial overlap
and buffer replacement. This test can skip without buffer device addresses.

Run `ECHORA_GPU=1 cargo test -p echora-runtime --lib repeated_report_preserves`
to verify [repeated writes](research.md#reusing-visible-buffers-for-counter-writes)
in cached and uncached pools. The test writes 48 bytes from the CPU,
replaces the middle 16 with a GPU report and reads the entire binding
back from Vulkan. It can skip when the GPU backend is unavailable.

To time [visibility checks](research.md#binding-resident-visibility-counters),
replace `sample_report_cost` with `sample_condition_cost` in the command
above. The benchmark requires conditional rendering. Run
`ECHORA_GPU=1 cargo test -p echora-runtime --lib resident_bindings_keep`
to check partial CPU writes with cached and uncached memory.

Run `cargo test -p echora-runtime --lib resident_hint_rechecks`
to compare the [resident pool hint](research.md#rechecking-the-last-resident-memory-pool)
with a full scan after removal, replacement and overlap. This test
runs without Vulkan and includes empty bindings at shared endpoints.

## Testing packed GPU buffers

Run `cargo test -p echora-gpu --lib releasing_part_of_an_import` to
check [partial release](research.md#releasing-imported-buffer-ranges)
with Vulkan allocations. The test needs buffer device addresses and
skips when unavailable. It exercises retirement during draw preparation
without a DMA import.

On Linux, run the two DMA tests on a Vulkan device with access to
`/dev/udmabuf`. The flag makes missing device or import support fail
the tests. They check that a GPU write reaches the backing file and
that packed ranges retain their offsets until release.

```sh
ECHORA_REQUIRE_PACKED_DMA=1 cargo test -p echora-gpu --lib dma_spans
```

Run `cargo test -p echora-gpu --lib packed_lookup_matches_reverse_search`
without a GPU to check both lookup directions. A file lookup prefers the
last covering range. A page table lookup must accept any single range
that maps the requested file bytes at the supplied device address.
The test covers gaps, nested spans, boundary offsets and mismatched
files. The two DMA tests above exercise actual imports separately.

## Checking GPU page mappings

Run `cargo test -p echora-runtime --lib pool_range_updates` to check
[GPU address ordering](research.md#sorting-updated-gpu-pool-ranges)
against a stable sort. Run `cargo test -p echora-runtime --lib pool_lookup_preserves`
to verify address translation after a remap. Run
`cargo test -p echora-runtime --lib pool_starts_match` to compare the
[pool start index](research.md#counting-aligned-gpu-pool-starts) with
a full binary search across gaps, duplicate starts, unaligned offsets,
empty layouts and the 8 GiB cutoff. These tests run on the CPU.

Run `cargo test -p echora-runtime --lib shared_span` to check the
[guest memory index](research.md#reusing-the-guest-memory-index).
The refresh test checks alias priority, cache invalidation, changes to
file offsets and removal of the last mapping. It runs without a GPU.

Run `ECHORA_GPU=1 cargo test -p echora-runtime --lib page_table_patch_matches`
on a Vulkan device with buffer device addresses. This compares a patch
with a fresh build after adding an [overlapping pool](research.md#overlapping-pools-in-incremental-page-tables).
Both possible addresses can be live, so a backing range check alone
would miss a change of owner. The test skips without a suitable device.

Run `ECHORA_GPU=1 cargo test -p echora-runtime --lib page_table_` with
software Vulkan to check [missing page retries](research.md#retrying-missing-gpu-pages).
The retry test carries a gap through a rebuild and expects exactly one
retry with checked guest memory. The release test seeds four addresses
using a resident buffer. It checks the file identity, invalidation and
cleanup without issuing a shader read. These tests can skip when the
backend or buffer device addresses are unavailable.

`stat: page table retries with checked memory` counts rebuilds that would
otherwise have hit the cache. A retry can still leave pages unmapped if
their backing cannot be shared.

Run `cargo test -p echora-runtime --lib page_runs_clip` for the CPU
boundary checks. The Vulkan test `page_table_private_mapping` checks a
virtual subrange with a partial final page, clipped output and a stale
tail. To [time private mappings](research.md#mapping-private-buffers-in-one-pass)
on a Vulkan device with buffer addresses, run

```sh
ECHORA_GPU=1 cargo test --offline --locked --config 'profile.test.package.echora-runtime.opt-level=3' --config 'profile.test.package.echora-gpu.opt-level=3' -p echora-runtime --lib private_mapping_cost -- --ignored --nocapture
```

Each `private-map` line reports bytes mapped and median nanoseconds
per call. The benchmark reserves a 130 MiB buffer before timing.

The `page_table_replacement_tracks_only_changed_runs_across_reuse` test
checks the old buffer before submission, then reads the recycled buffer
after two disjoint patches. For the [replacement timing](research.md#copying-changed-page-table-entries)
use a Vulkan device with buffer addresses and run

```sh
cargo test --offline --locked --config 'profile.test.package.echora-gpu.opt-level=3' -p echora-gpu --lib page_table_patch_cost -- --ignored --nocapture
```

Each `patch-cost` line gives the patch length in entries and median time
in nanoseconds. The test changes the first address, flushes outside the
timed section and checks the CPU table and the first word on the device.

Run `cargo test -p echora-gpu --lib page_table` with Vulkan buffer
device addresses available to check table reuse. Draws and dispatches
must use the current table address, first page and page count, or a
null address with zero pages. Refresh a saved binding after replacing
or resizing the table. The renderer checks these fields even when the
diagnostic scan is disabled. The local reduction path checks the guest
binding before substituting its own one-page table.

Run `cargo test -p echora-gpu --lib shared_page_tail` to check
[unaligned file offsets](research.md#shared-pages-at-unaligned-file-offsets).
The arithmetic test covers all 4,096 starting offsets. The Vulkan test
needs buffer device addresses and uses a local allocation to stand in
for an import. It skips when the device is unavailable. The counter
`stat: short shared page tails omitted` counts attempts to map a range
whose last shader page would exceed the rounded file span.

Set `ECHORA_CHECK_PAGE_TABLE=1` for a diagnostic run. After each NVN
page table build, Echora checks every nonzero entry against the active
resident buffers, individual imports, retained imports and packed
ranges. A page must fit within one range. On failure the runtime
rejects the binding and reports the first uncovered GPU page and device
address. The `stat: page tables checked` counter tracks successful checks.
With this option enabled, benchmark presets print the number checked
and the number built in the measured window. They exit with an error
if no builds were recorded or the counts differ. A successful check
covers the CPU table at build time. It cannot establish which addresses
a shader later accessed.

Scanning the table can affect frame times. Leave the option unset for
performance comparisons.

The renderer also checks its current CPU copy on the first command
failure, even with the option unset. Look for `GPU command failure,
current page table` in the private run log. This check never queries a
failed device. A discrepancy can reflect changes since the failed
submission. A clean check cannot rule out an invalid shader access or
an error in an older table.

With `ECHORA_CHECK_PAGE_TABLE=1`, the benchmark also sets
`ECHORA_GPU_FAULT_MAP` to a private `gpu-fault-map.txt` in the trial
directory. Outside the benchmark, set it to an unused file path to
enable tracking independently. The first command failure writes CPU
records without querying the failed device or copying guest bytes.
An abrupt exit can leave no map or an incomplete one. Keep device
addresses private and compare only files from the same run.

The header gives submission and completion counts. Each row lists a
buffer category, hexadecimal base and decimal byte length. Retired
rows add the submission count at retirement. The benchmark numbers
distinct RADV GPUVM fault addresses in ascending order and prints all
matching categories and byte offsets on failure. An address at the end
of a range falls outside it. The original exit status is preserved.

Run the range tests with `cargo test -p echora-gpu --lib page_address_check`.
The retirement case requires a Vulkan device with buffer device addresses.
It checks the stale entry on the CPU without dispatching through it.

For same-base host-visible pools, run
`ECHORA_GPU=1 ECHORA_CHECK_PAGE_TABLE=1 cargo test -p echora-runtime --lib shared_aliases_ -- --nocapture`.
These tests require guest file backing and Vulkan DMA-BUF import.
Look for `checking imported pages through the replay view` in **both**
tests to confirm that the device address checks ran. They also verify
a hole that must stay zero. The general page table check skips zero
entries. The counters `stat: shorter pool aliases covered` and
`stat: pool shares extended` identify new registrations that exercise
these cases. The timer `stat: present us processing new pools` replaces
`stat: present us scanning pools` and includes file offset resolution.

For a private pool sharing storage with a larger CPU-visible pool, run
`ECHORA_GPU=1 ECHORA_CHECK_PAGE_TABLE=1 cargo test -p echora-runtime --lib larger_host_mirror`
on a Vulkan device supporting buffer addresses. The test compares
the live buffer address with the cached entry after a report binding.
In a gameplay report, `stat: private bindings reserving a larger alias`
counts private bindings that need extra capacity. The counter
`stat: resident mirrors extended` counts actual buffer growth.

## Buffer lifetime during command preparation

A draw or dispatch can resolve an input before a later binding replaces
the buffer or a page table rebuild supersedes its import. If preparation
submits a batch, the selected buffer must live through the command that
uses it. NVN brackets both operations with `begin_buffer_bindings` and
`end_buffer_bindings`, including the error path. The renderer transfers
held resources to the recording slot at the end of preparation.
This includes replaced texture images, their views and texel buffers.
Direct renderer draws and dispatches open their own scope if NVN has
not already opened one. Staging buffers used only by an upload stay
with the batch that recorded the copy.

The counter `stat: buffers retired while preparing bindings` includes
all held buffers. The `stat: submissions with held binding buffers` and
`stat: flushes with held binding buffers` counters count attempts that
started with at least one such buffer. A flush may submit work too.
The counter `stat: textures retired while preparing bindings` counts
images and texel buffers transferred to the recording slot.
`stat: submissions with held binding textures` counts submission
attempts while any of those resources were held.
The report preserves all five totals from before the timing window
in `nvn.gpu_notes` under the same keys prefixed with `before profile: `.
They cannot tell which resources the command selected. Run these tests on a Vulkan device
with buffer device addresses to exercise both paths.

```sh
cargo test -p echora-gpu --lib prepared_buffer_survives_a_flush_before_recording
cargo test -p echora-gpu --lib prepared_texture_views_survive_a_flush_before_recording
cargo test -p echora-gpu --lib equal_offsets_in_separate_files_keep_their_own_imports
```

## Radeon progress markers

On hardware with `VK_AMD_buffer_marker`, use a separate diagnostic run
to capture progress at a stall or command failure. From the checkout
root, choose a fresh directory so an earlier report cannot be mistaken
for a new failure.

```sh
mkdir -p work
markers=$(mktemp -d "$PWD/work/markers-XXXXXXXX") || exit 1
echo "$markers"
ECHORA_HANG_MARKERS="$markers/progress.log" \
  ECHORA_HANG_MARKER_STAGE=top ECHORA_HANG_MARKER_IN_PASS=1 \
  scripts/benchmark.sh --forest /path/to/game.nup work/checkpoints/forest
```

A clean run normally leaves no progress file. With these settings the
GPU writes the marker when it reaches the command. Previous work can
still be running. The surrounding labels help locate the part of the
frame to investigate. They cannot identify which instruction failed.
Omit the two marker options to order markers after preceding work and
close open rendering passes. Keep both modes out of timing comparisons.

## Reusing optimizations across games

The common runtime and translator contain the following 51 examples
from the performance work. Each applies when a game
exercises the relevant path. Some require a particular platform or
memory layout. Only one title supplied the gameplay measurements.

| Area | Shared behavior | When it helps |
| --- | --- | --- |
| Scheduling | [Scan runnable children in ID order](research.md#scanning-runnable-children-in-id-order), [reuse wake scans](research.md#scanning-waits-after-a-yield), [count waiting children](research.md#counting-waiting-children-under-the-machine-lock), [select eligible workers](research.md#selecting-workers-for-preemption), [avoid repeat notifications](research.md#one-targeted-notification-per-worker-wait), [interrupt pool waits](research.md#preempting-guest-threads-during-memory-pool-waits) | Frequent yields, priority changes or a worker waiting for replay |
| Guest memory | [Group written pages](research.md#tracking-host-writes-in-groups-of-64-pages), [use native aligned additions and swaps](research.md#native-aligned-atomic-additions-and-swaps), [streamline atomic checks](research.md#streamlining-guest-atomic-checks) | Bulk mappings or shared counters and locks |
| SIMD | [Compare four 32-bit lanes together](research.md#comparing-four-32-bit-lanes-together), [process unary operations and widening adds](research.md#integer-vector-operations-on-words), [replicate loaded elements](research.md#replicating-loaded-elements-across-vector-lanes), [transfer consecutive registers and interleaved elements](research.md#transferring-multiple-vector-registers) | Integer comparisons, bit operations, ADDW, LD1R–LD4R, LD1–LD4 or ST1–ST4 through shared vector helpers |
| Translation | [Recognize byte comparisons with separate sign branches](research.md#byte-comparisons-with-separate-sign-branches) | The guest compiler emits the matching instruction sequence |
| NVN recording and replay | [Streamline nested calls](research.md#replaying-single-handles-and-prefetching-sibling-commands), [separate command recording from object calls](research.md#separating-command-recording-from-object-calls), [read arguments from registers](research.md#recording-register-arguments-directly), [borrow recorded commands](research.md#borrowing-commands-during-replay), [reuse command list entries](research.md#replacing-recorded-command-lists-in-place), [replay packed raster state](research.md#replaying-packed-raster-state-directly), [update state entries in place](research.md#updating-recorded-state-entries-in-place), [reuse captured blend colors](research.md#reusing-blend-color-storage), [separate live lookups from archive restores](research.md#separating-live-command-list-lookups-from-archive-restores) | Large command batches, short recordings, nested calls, repeated list handles or frequent vertex and raster state changes |
| Draw setup | [Skip short-stride prefetch on AVX2](research.md#skipping-prefetch-on-short-texture-strides), [reuse index bindings across offsets](research.md#reusing-index-bindings-across-offsets), [share decoded vertex layouts](research.md#sharing-the-decoded-vertex-layout-with-shader-setup), [reuse resolved graphics programs](research.md#reusing-resolved-graphics-programs), [index texture descriptors in blocks](research.md#indexing-texture-descriptors-in-blocks), [reuse texture storage lookups](research.md#reusing-texture-storage-within-one-sample), [read flags from live texture pools](research.md#looking-up-texture-pool-flags), [rule out unrelated render targets](research.md#ruling-out-render-targets-before-decoding-texture-properties) | Multiple slices of one index buffer, repeated vertex layouts, translated stage pairs or texture sampling |
| GPU submissions | [Adjust the batch limit](research.md#adaptive-vulkan-batching) and [submit uniform writes earlier](research.md#submitting-bounded-uniform-writes-earlier) (both opt-in) | Long sequences of draws that fill batches or compute writes followed by CPU reads |
| GPU memory | [Reuse returning guest layouts](research.md#reusing-a-returning-guest-memory-layout), [stop at the last overlapping import](research.md#finding-the-last-overlapping-import-during-projection), [reuse imports on Linux](research.md#reusing-dma-buf-imports-after-pool-release), [wait for the last overlapping writer](research.md#waiting-for-the-last-writer-of-the-mapped-bytes), [pad partial uniforms on the GPU](research.md#padding-gpu-written-uniforms-without-a-cpu-wait), [reuse unchanged guest uniforms](research.md#reusing-short-guest-uniforms), [inline visibility report lookups](research.md#inlining-the-visibility-history-lookup), [recheck the last resident pool](research.md#rechecking-the-last-resident-memory-pool), [check packed imports earlier](research.md#checking-packed-imports-before-a-long-reverse-scan) | Alternating pool layouts, frequent page table rebuilds, repeated pool accesses, packed imports, live DMA-BUF pages, overlapping submissions, short GPU uniforms, repeated nonempty guest uniforms in a CPU-cached ring or visibility report reads |
| Vulkan synchronization | [Reuse dispatch barriers](research.md#sharing-full-barriers-across-compute-dispatches) | Consecutive compute work or a full barrier next to a dispatch |
| Shader translation | [Write SPIR-V results directly](research.md#writing-spir-v-results-directly), [use constant zero accumulators](research.md#zero-accumulators-in-packed-cooperative-matrices), [reuse right matrix operands](research.md#reusing-the-right-operand-of-packed-cooperative-matrices), [reuse either eight-column half](research.md#reusing-eight-columns-of-a-packed-matrix), [pad packed matrix rows](research.md#padding-packed-matrix-rows), [cache zero page entries](research.md#caching-zero-page-table-entries), [look up floating-point atomic addresses directly](research.md#direct-page-lookups-for-floating-point-atomic-additions) | Generating SPIR-V, packed cooperative matrices, repeated unmapped pages or global FP32 atomic additions |
| Streaming | [Compare repeated packets in guest memory](research.md#comparing-repeated-streaming-packets-in-guest-memory) | Repeated inputs to the streaming decoder |

Two additional [translator options](codegen-speed.md#direct-register-access-in-calling-windows-opt-in)
are opt-in. Select regions separately for each executable. The 250 regions
chosen for direct register access and forward dispatch can overlap the
200 chosen for compiler feedback. These are two different selections.

For a new title, start with a fresh translation and baseline. Identify
the foreground threads from that run, collect representative gameplay
profiles, then measure both training scenes and a scene held out of
training. Recreate the [layout](codegen-speed.md#profile-guided-code-layout),
[host profile](codegen-speed.md#profile-guided-host-builds) and
[region profiles](codegen-speed.md#profiling-translated-regions) for
the new build. Keep game-specific input sequences and save checkpoints
in the benchmark setup. Record any title-specific workaround separately
so its effect can be measured independently of shared changes.

## Repeatable gameplay benchmarks

From the checkout root, prepare the game once and build the timing tool.
Use the same cache for preparation and playback.

```sh
cargo build --release --locked -p echora
target/release/echora prepare /path/to/game.nup
cargo build --locked -p echora-runtime --example frame_times
scripts/benchmark.sh /path/to/game.nup 10500 10700
```

The script runs headless for up to 30 minutes. It starts with an empty
save directory, uses the opening inputs below and keeps the save, log,
report and frame statistics together in a new private `work/trial-*`
directory. It leaves your normal saves alone. The numbers are the first
and last presents to measure. A short report fails the trial.
If the runner exits with an error and leaves a report, the script saves
it as `failed-report.json` next to `run.log` and returns the failure
status without calculating frame statistics. Check `stop` and
`nvn.presented_frames` in that report before comparing results.

For a checkpoint, let the game finish saving after the cutscene and exit
the run. Keep that trial's entire `save` directory. Pass it as the fourth
argument to copy it into each new trial. Check that Continue loads the
expected scene and adjust the inputs and present range for that save.
For example, to test an existing route with a capture before timing begins:

```sh
ECHORA_AUTO_KEYS=A,PLUS,A,PLUS,A,B,A ECHORA_CAPTURE_PRESENTS=3600 \
  scripts/benchmark.sh /path/to/game.nup 3800 4655 work/trial-XXXXXXXX/save
```

Check the image in `frames/` before comparing results. Keep captures out
of timed runs. Finishing a run alone does not guarantee a gameplay save.
Run `scripts/test-benchmark.sh` to test isolation with synthetic data.

For a repeatable movement test from the starting room, use the same
sample spacing and input sequence on each copy. The first 450 groups
reproduce the opening menu inputs once every 120 samples. Movement starts
at sample 3,600 and ends at 4,520. Loading times can shift the picture
relative to the script. Replace the final path with your own checkpoint.

```sh
scripts/benchmark.sh --room /path/to/game.nup work/checkpoints/post-cutscene
```

For an outdoor checkpoint, start from a copy of the same room save.
The following run opens the door, advances dialogue and waits for
the autosave after the Kokiri Forest introduction.

```sh
ECHORA_CAPTURE_PRESENTS=6300,7100 scripts/benchmark.sh --leave-room /path/to/game.nup work/checkpoints/post-cutscene
```

The script checks that a nonempty `progress.sav` was added or changed
in the trial. Inspect the captures for the outdoor HUD and the deck by
the ladder. Use the printed trial's `save` directory as the checkpoint
for the next command. Keep the original room save.

```sh
scripts/benchmark.sh --forest /path/to/game.nup work/trial-XXXXXXXX/save
```

The forest preset measures presents 3,800–4,600. It moves toward the
ladder, climbs back up and waits on the deck. The first row of
`pacing.txt` covers the full run after warmup. Two more rows split
the same intervals at present 3,900 to show the slower approach.
Only the frame timings are split. The other counters cover all 800
intervals. Verify a new checkpoint
in a separate run with `ECHORA_CAPTURE_PRESENTS=3500,3900,4600`.
The route stays near the house. Loading times and earlier game progress
can affect which save loads and where the inputs take the player.

To measure all counters for just one section, start from the same
outdoor checkpoint and use either of these commands.

```sh
scripts/benchmark.sh --forest-approach /path/to/game.nup work/checkpoints/forest
scripts/benchmark.sh --forest-steady /path/to/game.nup work/checkpoints/forest
```

Both presets replay the full input sequence from the start. The first
measures 3,800–3,900 and exits at 3,900. The second resets the counters
at 3,900 and measures through 4,600. Each produces one timing row.
These are independent runs, so draw counts and timings can differ
from the corresponding rows of a single `--forest` run. Set
`ECHORA_GPU_TIME=1` to compare [draw phases](research.md#separating-the-forest-approach-from-the-deck).

All presets require Python 3 and set the input timing independently
of inherited start, end and hold settings. They fail on skipped GPU
operations, stale command submissions or sync timeouts. The pacing file
and report remain available for diagnosis. The general range mode still
accepts runs with these diagnostics.

When the counters are available, the presets also print the number of
deferred uniform reads and total seconds spent on GPU replay, waiting
for replay before freeing a memory pool or texture, recycling a submission slot,
checking textures and waiting for the machine lock across all workers.
Texture checks can run during replay, and several workers can wait at
once. Compare each counter across runs of the same length. Adding them
would count some time more than once.

The retained image count records images whose original fence completed
while a later batch still held their views in a bindless texture set.
The wait count records explicit waits before binding the pool again.
Several images can share a wait. The loading line covers work before
the profiling reset. The next line covers the measured window. Run
`cargo test -p echora-gpu --lib a_later_pool_user -- --nocapture` and
look for `checking pool lifetime` to confirm that the Vulkan device
supports the test.

To check [storage buffer alignment](research.md#storage-buffer-offset-alignment),
run `ECHORA_GPU=1 cargo test -p echora-gpu --lib storage_array_length -- --nocapture`.
Look for `checking storage descriptor bounds` and the device name.
The test requires shader objects. It simulates a 256-byte minimum
alignment, then checks the shader-visible array lengths of copied
and directly bound storage.

For shared uniform changes, run
`ECHORA_GPU=1 cargo test -p echora-runtime --lib shared_uniform_covers -- --nocapture`.
Check for `checking shared uniform vector coverage` in the output.
The CPU-only test `descriptor_tail_cannot_switch_to_a_longer_alias`
covers mapping precedence even on hosts without DMA-BUF import.
The [padded GPU copy](research.md#padding-gpu-written-uniforms-without-a-cpu-wait)
test checks the last protected byte and the first unbound byte.
Run `cargo test -p echora-gpu --lib a_triangle_draws_with_a_uniform_color`
to check that the transfer sees a preceding GPU fill and the shader
reads zero in the unbound tail. The benchmark prints the number of
padded GPU copies when the route uses this path.

The shared buffer line counts clears recorded directly into imported
guest memory and the total bytes filled. CPU reads waiting for shared
transfers count storage resolutions that require a pending clear or
uniform update.
An ordinary sync wait uses its own fence for visibility. To check
the ordering on Linux, run
`ECHORA_GPU=1 ECHORA_CHECK_PAGE_TABLE=1 cargo test -p echora-runtime --lib shared_clear_follows -- --nocapture`.
Look for `checked captured uniform update on imported guest memory`
to confirm the hardware test reached both the clear and update checks.

Replay input wait measures wall time the replay thread spends waiting
for GPU inputs outside the NVN lock. It excludes lock acquisition,
other workers and work inside replay. The counter updates when the
worker reacquires the lock. These waits can overlap guest execution.

The queued GPU read line reports how many CPU writes waited for an
earlier submission to finish reading the same file bytes, followed by
the total wait in seconds. The breakdown counts waits by the command
making the write. It covers CPU-side queue stores and dispatch copy-back.
Some of that time is included in replay. Deferred buffer clears count
pauses before a clear, when the worker can release the replay lock
while the GPU finishes. A zero synchronous wait count can therefore
still mean a clear had to wait. To exercise the shared input
path on Linux, run
`ECHORA_GPU=1 cargo test -p echora-runtime --lib shared_indices_and_indirect_inputs -- --nocapture`.
Look for `checking shared index and indirect input ranges` to confirm
that DMA-BUF import succeeded.

The virtual mapping line counts texture storage lookups that fit in one
live virtual mapping. Each avoids building a temporary vector of physical
ranges. A texture may have several lookups per frame. Direct physical
pools and contiguous ranges assembled from multiple mappings are excluded.
The counter resets at `ECHORA_PROFILE_FROM`.

The shared span line shows searches for guest ranges overlapping file
mappings and draw input checks that reused a previous result. Searches
include callers outside draw preparation. The two counters together
measure demand for overlap searches, so the ratio of reused checks to
their sum estimates the fraction of searches avoided. It is not a
per-draw hit rate. The cache holds no GPU handles or guest data.

The 128 slots are [indexed by both endpoints](research.md#indexing-draw-input-dependencies-by-both-endpoints).
An exact range match can survive a GPU completion. Replay raises the
cached serial to at least the completed submission. A new write or
projection invalidates mapped results. An unmapped result lasts until
the slot is replaced or a mapping refresh clears the cache.
Run `cargo test -p echora-runtime --lib gpu::pool_tests` with
`ECHORA_GPU=1` on a Vulkan host to check changes to write ranges,
completion, mappings and table extensions.

The texture address line counts lookups that needed a fresh resolution
(`nvn.texture_address_resolutions`, including failures) and repeat
resolutions avoided (`nvn.texture_address_retained_hits`). Only the
first use of a retained address after a pool change counts toward the
second total. Further uses would also have hit the old cache. Both
counters reset at `ECHORA_PROFILE_FROM` while the cache stays warm.
These counts describe address translation. Texture content checks
still run independently.

The benchmark reports texture binding cache hits and misses per
present interval and the hit rate over all recorded lookups. Compare
both counts alongside draw volume. A high hit rate can still mean
[thousands of lookups per frame](research.md#copying-cached-texture-bindings-into-the-draw).
A binding hit says nothing about whether the underlying pixels changed.

The presets divide the busiest guest thread's execution time, replay
time and draw time by the number of present intervals in the window.
Compare each with 16.667 ms at 60 Hz. Draw recording runs inside replay,
and guest execution can overlap it. With `ECHORA_GPU_TIME=1` the
summary also lists draw and renderer phases in descending order within
each group. The report accumulates `stat: draw ns` counters in
nanoseconds. For program, bindings, uniform reads, texture sources,
geometry, setup and renderer, the corresponding `stat: draw us` fields
truncate the total to whole microseconds once per report. Older builds
truncated each draw separately, undercounting short phases.

Uniform reads and texture sources fall inside bindings. The renderer
breakdown covers work inside the draw's renderer phase. Adding these
nested measurements counts time twice. Leave timing and host sampling
off for FPS comparisons.

With `ECHORA_REPLAY_CPU=1` on Linux, check that the sampled piece
count matches `Replay pieces`. The option samples
`CLOCK_THREAD_CPUTIME_ID` around each piece and reads context switch
counters with `getrusage(RUSAGE_THREAD)` outside the clock pair. Only
pieces with four successful calls contribute. The CPU clock brackets
the elapsed timer, so CPU time can slightly exceed elapsed time.
A switch during instrumentation can land outside the elapsed timer.

The second line isolates pieces with at least one context switch.
Each contributes its full CPU and elapsed times once, even if several
switches occurred. Subtract CPU from elapsed time to estimate time
off CPU in those pieces. This cannot identify the cause of each
switch. Both lines exclude waiting to acquire the NVN lock and
waiting for GPU inputs outside it. Leave the option unset when
comparing FPS.

When the main guest thread differs from the busiest one, the presets
also report its execution time, machine lock wait and instruction rate
when available. The runner identifies the main thread in each report.
For example, [repeated searches](research.md#repeated-searches-on-a-lower-priority-thread)
can dominate a worker's instruction count while the main thread waits
on other work. Each lock wait belongs to the named thread. The three
largest lock hold totals group all threads by boundary type.
For example, SVC 0x2d includes [physical memory unmapping](research.md#splitting-a-scratch-clear-between-two-threads).
Hold and wait times can overlap. Use a timeline to establish which
calls actually blocked a particular thread.

The machine lock summary divides boundary hold time and the combined
waits of all workers by the number of measured intervals. A single
hold can delay multiple workers. The two columns cannot be added to
recover frame time. Boundary holds now include preemption checks and
selection of workers to wake. They end before the worker swaps out its
core, records the timing and unlocks. Parked worker rechecks remain
separate under thread IDs 10000 plus the worker index, with the recheck
count in the guest field.

Guest execution, machine lock waits and boundary hold times accumulate
in nanoseconds. The report converts each total to whole microseconds,
so the per-thread and per-kind sums can differ from the combined totals
by rounding. Earlier builds truncated each boundary and stopped the hold
timer before worker selection. Compare frame times across that change.
Check frame times alongside combined waits. Both [polling before
sleep](research.md#checking-for-work-before-sleeping) and [changing
the machine mutex](research.md#changing-the-machine-mutex-and-worker-condition-variables)
changed wait times without a consistent FPS gain. See also the
[spin measurements](research.md#measuring-machine-lock-contention).

Draw timing now sums durations before converting the total to whole
microseconds. Earlier builds discarded up to a microsecond per draw.
For example, three draws of 1.8 µs each used to report 3 µs combined
and now report 5 µs. Use present timestamps to compare FPS across
this change.

The submission summary gives the number of batches, average shared
memory ranges held per batch and, for threaded submission, elapsed time
per batch including the queue lock. The worker reports completed calls
when the next batch is handed off, so the average can include work
across the timing boundary. Compare runs with similar range counts.
See [Vulkan submission on the spare core](research.md#vulkan-submission-on-the-spare-core).

The rotation line reports switches to an idle set and the number of
descriptor writes needed to bring those sets up to date. It excludes
numeric flag words and the new bindings applied after each switch.
The texture pool rewrite line measures time waiting for a descriptor
set before replacing an entry. The active count includes waits for the
currently bound set, which can submit the batch still being recorded.
The older spare count includes waits for earlier submissions that leave
newer work running. Both counts exclude rotations to an idle set. The
timer excludes descriptor synchronization after a wait. See the
[texture pool comparison](research.md#rotating-three-texture-pool-sets).

First writes to null images and default samplers also count as
replacements when a pending shader can see those entries. Requesting
the current default leaves the set untouched. Run
`cargo test -p echora-gpu --lib texture_pool_` and
`cargo test -p echora-gpu --lib pool::tests` on a Vulkan device with
texture pool support to check the shader results and set reuse.
The GPU tests can skip devices that lack the required features.

To measure the CPU cost of changing one slot and rotating to an idle
set, run the manual benchmark on a Vulkan device with a spare set.
Use the same driver and optimization level for both builds.

```sh
cargo test --offline --locked --config 'profile.test.package.echora-gpu.opt-level=3' \
  -p echora-gpu --lib texture_pool_rotation_cost -- --ignored --nocapture
```

It prints five passes at each pool size. The [rotation measurements](research.md#tracking-changed-texture-slots)
exclude submissions and fence waits.

Run `cargo test -p echora-gpu --lib repeated_pool_slots` with
`ECHORA_GPU=1` on a device with texture pool support. The test changes
a float texture to an integer texture and back within one bind. Check
that the original set and command serial survive. It also checks that
a final null removes earlier views without losing a separate sampler.
The [single-slot benchmark](research.md#repeated-texture-slots) measures
the common case separately from this regression.

For [multi-entry texture binds](research.md#binding-several-textures),
run the following on the same Vulkan driver for both builds.

```sh
ECHORA_GPU=1 cargo test --offline --locked --config 'profile.test.package.echora-gpu.opt-level=3' \
  -p echora-gpu --lib texture_pool_list_cost -- --ignored --nocapture
```

Each `list` line gives the number of requests, the number of distinct
texture slots and nanoseconds per bind. The two input lists alternate
one target so the whole-list cache cannot skip the work.

The program creation lines report successful Vulkan program creations
and elapsed seconds by source. Each linked group counts once. A binary
hit requires the driver to accept the cached binaries. The SPIR-V line
includes calls that fall back after a cache miss, damaged file or driver
rejection. Both timers include cache lookup and driver work. The SPIR-V
timer also includes writing the cache. They exclude guest shader
translation and reset at `ECHORA_PROFILE_FROM`. To measure a first visit,
set `ECHORA_SHADER_CACHE` to a new empty directory and use the same
directory for the repeat. See the [forest results](research.md#shader-creation-on-the-forest-approach).

The replay piece count measures how often the replay thread resumed
work. The replay lock timer measures time acquiring the NVN lock on
that thread, including attempts that find no work. The runtime sums
both replay and lock durations before rounding each total to whole
microseconds. Earlier builds dropped fractional microseconds on every
piece and lock attempt. The resulting undercount depends on chunk size.

The three `NVN lock held during` lines rank guest calls by total time
holding the NVN state lock, divided by the number of measured frame
intervals. The runtime subtracts time spent outside the lock and waiting
to reacquire it, then rounds down to whole microseconds per call. These
durations may overlap the replay thread's lock wait. They do not show
how often replay needed the lock during a particular call.

Texture checks include sampling and comparisons with cached data.
The reported cost per check divides total check time by the number
of checks. The current runtime rounds the total to whole microseconds.
Reports before the [buffer reuse experiment](research.md#reusing-the-texture-sampling-buffer)
rounded down each individual check.

Each preset also reports the thread with the most elapsed time in guest
execution, using the scheduler's `thread_time_us` and
`thread_window_instructions`. This includes time descheduled during guest
execution and omits the subsequent machine lock wait. Thread IDs and
instruction counts can vary across runs. Compare counts alongside FPS
to spot changes in workload. The rate counts guest instructions per
microsecond of elapsed guest time. Draw cost divides the time spent in
`gpu_draw` by its call count and can include waits. Submission slot reuse covers
the switch to the oldest slot and finishing its previous submission,
including cleanup. It overlaps replay time. The breakdown separates
waiting for the submission thread to release the fence, waiting for
Vulkan to signal that fence, and all other work such as switching slots,
resetting pools, collecting reads and retiring resources. Fence time
measures the host wait, so it can include scheduling delays. An explicit
flush or a poll outside slot rotation contributes to none of these three
numbers. Older reports show only the total.

GPU submissions per frame divides the measured Vulkan submissions by
the number of present intervals. When the renderer reports early GPU
submissions for CPU dependencies, the percentage uses all measured
submissions as its denominator. A compute dispatch with bounded uniform
writes can submit a batch early so a later CPU read has less work to
wait for. The minimum is 32 items by default and for numeric limits.
An early submission can finish before the read.
The batch limit set by `ECHORA_SUBMIT_ITEMS` applies separately.
A submission at the item limit held as many draws and dispatches as
the current limit allowed.

In adaptive mode, 56 or fewer full batches out of 128 at the 100-item
limit lower the minimum to 16. At least 64 full batches restore 32.
A window at the 128-item limit can return the limit to 100 but cannot
lower the minimum on the same transition. The two adaptive counters
report all batches recorded with the corresponding setting, including
batches that ended for other reasons. The script omits missing counters.
To check transitions and readback, run
`cargo test -p echora-gpu --lib submission_batch` and
`cargo test -p echora-gpu --lib adaptive_dependency_minimum`.
The readback test needs a Vulkan device.
Compare input waits, pool waits and frame times alongside these counters.

For a before-and-after graphics measurement, use the same game data,
driver, settings and warmed shader cache. Run each build through the same
scene, alternating builds on the same boot. For the forest in the supported
1.1.1 dump, automated input with `ECHORA_AUTO_PRESS=120` and
`ECHORA_AUTO_KEYS=A,PLUS,A,PLUS,A,B,A` has reached the scene by present
10,500. Use `ECHORA_PROFILE_FROM=10500`, `ECHORA_STOP_PRESENT=10700` and
`ECHORA_PRESENT_RATE=100`, and confirm each run reached the scene. Compare
the present rate and divide `nvn.gpu_notes` timing totals by their draw
count to check changes in CPU work per draw. Movie decoding is measured
separately with `ECHORA_MOVIE_RATE`.

Set `ECHORA_PRESENT_INTERVALS=1` when recording the report. Compare frame
pacing over the same scene in each run. Check that loading and gameplay
start at the same presents before reusing a range. This example separates
two parts of the opening.

```sh
cargo run -p echora-runtime --example frame_times -- report.json 10400 10500 10500 10700
```

Each pair of present numbers measures the time between those presents.
Omit the ranges for the whole run. The example reports the rate over
elapsed time, median, 95th and 99th percentile intervals, the slowest
interval and its ending present, and the count longer than 16,667 µs.
This rounds the 60 Hz budget up to the timestamp resolution.
These are guest presents. A repeated picture can still count as a present.
Check captures separately for repeated or missing frames.

On a Radeon RX 9070 XT with RADV 26.2.7, two runs in each mode averaged
16.67 FPS with individual DMA-BUF imports and 16.95 FPS with packed imports.
The number of shared buffers per submission fell from 846–849 to 97–99.
Draw counts varied from 201,301 to 208,081 across the four runs.

**Memory traffic**

Use `ECHORA_PROFILE_FROM=N` with `ECHORA_STOP_PRESENT=M` on the same
route. Divide each total in `nvn.gpu_notes` by the actual number of
presents after N. Start with captures off. The counters describe logical
work requested by replay. Neither the staging buffer's memory type nor
the number of bytes reaching a physical bus can be inferred from them.

| Counter | Meaning |
|---|---|
| `stat: ring uploads` | Successful writes into the staging ring. A large upload may need several writes. |
| `stat: ring upload bytes` | Bytes supplied by the CPU, including initialized padding inside descriptors. Gaps between allocations are excluded. |
| `stat: uniform upload bytes reused` | Bytes saved by matching complete guest uniform ranges in the current recording slot, including descriptor padding. The benchmark prints these separately from actual ring uploads. |
| `stat: resident upload bytes` | Portion of ring uploads destined for resident pool buffers. |
| `stat: ring readback bytes` | Bytes queued for the CPU through the ring. Includes captures and archive requests that may later be canceled. |
| `stat: resident readback bytes` | Portion of ring readbacks from resident buffers. Packed batches count the requested ranges, including repeated ranges. |
| `stat: target archive readback bytes` | Portion of ring readbacks requested for inactive targets, before compression. |
| `stat: target archive bytes decoded in ring` | Restored bytes decoded directly into a CPU-cached staging buffer. These bytes still count as ring uploads. |
| `stat: dma-buf bytes imported` | Size of successful Linux imports. Mapping the same pages twice counts twice. Sharing pages does not itself copy their contents. |

The rows for resident data and archives are subsets of the ring totals.
A pool flush only notifies the runtime about a range. A wait for
copy-back can include previously queued GPU work. Check resident memory
and paging separately when investigating a slowdown.

#### Restoring archived images

To reproduce the [archive restore timings](research.md#decoding-archives-into-the-upload-ring),
run the following on a Vulkan device.

```sh
ECHORA_GPU=1 cargo test --offline --locked --config 'profile.test.package.echora-gpu.opt-level=3' \
  -p echora-gpu --lib archive_restore_cost -- --ignored --nocapture
```

Check that the benchmark reports a cached upload ring. Each `restore`
line gives decoded bytes and elapsed nanoseconds. Readback checks all
pixels outside the timer. Run `failed_archive_decode` and
`retiring_an_image` separately without `--ignored` for retry behavior
and scaled image coverage.

**GPU heap budgets**

For a snapshot every 60 presents, set `ECHORA_CACHE_SIZES` to a new log
file and `ECHORA_CACHE_SIZES_EVERY=60`. The log includes the image
allocations still owned by the renderer. On devices supporting
[`VK_EXT_memory_budget`](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceMemoryBudgetPropertiesEXT.html)
it also includes a group for each Vulkan heap. The heap index comes first.
`local 1` denotes device-local memory. A unified device may also let the
host access that memory. `size` is heap capacity, `budget` is the driver's
current allowance for this process and `usage` is its estimate of process
allocations. All three sizes are in bytes.

Compare usage with the budget on the same heap, over time. A budget can
shrink when another application allocates memory. It can be lower than
current usage. These values do not measure page residency or transfer
volume. A missing heap group means the driver did not report a budget.

**Capturing**

| Variable | Effect |
|---|---|
| `ECHORA_CAPTURE_EVERY=N` | Save the first and every N-th presented frame as PNGs in `run-<time>-frames/` beside the report (`0` turns it off). |
| `ECHORA_CAPTURE_PRESENTS=10400,10499,10500,10501` | Save only these live presents. This overrides periodic capture and can collect multiple camera positions or adjacent frames in one run. |
| `ECHORA_CAPTURE_ASYNC=file` | Append every presented frame from `ECHORA_CAPTURE_FROM` on to the file as a small RGBA8 thumbnail (`ECHORA_CAPTURE_ASYNC_SIZE=WxH`, default `320x180`), each after a 16-byte header: the present number (u64) and the width and height (u32, little-endian). The GPU copies each frame in order with its work and the bytes are written once it finishes, so no capture waits for the GPU. Use it to look for black or flickering frames that depend on timing; the PNG captures above wait for each frame. A windowed run also counts its queued and out-of-date window presents and its swapchain rebuilds by cause in the report's `gpu_notes`. |
| `ECHORA_GPU_DUMP=dir`, `ECHORA_GPU_DUMP_FROM=N` | Every 300th present, write each colour target as an image, starting at present N. |
| `ECHORA_DRAW_LOG=file`, `ECHORA_DRAW_LOG_FROM=N` | Append a JSON line for every draw, with its targets, to the file, starting at present N. |

**Threads and scheduling**

| Variable | Effect |
|---|---|
| `ECHORA_WORKERS=N` or `auto` | Run guest threads on N host threads; `auto` (the default) is one per host CPU, at most 6, and `ECHORA_WORKERS=1` forces one worker. Overrides the settings' `[cpu] workers` (`"auto"` or 1-6, default `"auto"`: `echora_config::DEFAULT_WORKERS`). Each worker owns the application cores `c` with `c % N` equal to its index. |
| `ECHORA_PARALLEL_SLICE=N` | Guest instructions per slice when several workers run (default 50,000). Each slice end takes the global machine lock. With adaptive submissions, [test 100,000](research.md#parallel-slices-with-adaptive-and-fixed-gpu-batches) to reduce lock traffic. Longer slices can increase guest polling work. |
| `ECHORA_SCHEDULER_SLICE=N` | Guest instructions per scheduling slice (default 1,000). |
| `ECHORA_SERIAL_GUEST`, `ECHORA_ONE_CORE`, `ECHORA_ANY_CORE`, `ECHORA_FLAT_PRIORITY`, `ECHORA_PARALLEL_THREADS`, `ECHORA_EXCLUSIVE_THREADS`, `ECHORA_NO_TIMESLICE`, `ECHORA_TRACE_WORKERS`, `ECHORA_CORE_MAP` | Diagnostics for narrowing down multi-worker faults. |
| `ECHORA_VIRTUAL_CLOCK` | A timing experiment. |
| `ECHORA_NO_HLE` | When set during `lift`, keeps the game's zlib and zstd routines translated instead of replacing them with host code. |

Keep game files out of the repository: `.gitignore` excludes `*.nup`, NSO
and NPDM files, and `exefs/` and `romfs/` at the root.
