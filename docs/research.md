# Research notes and reuse audit

Audit performed 2026-11-06. Paths and commits are recorded so the work is not
repeated.

## Checked input

| Item | Value |
|---|---|
| Container | NUP v1, one package, 25,020,741,061 bytes |
| Package | `update`, `standalone_update` flag set (no base in container) |
| Title ID | `0400486024DEC000` |
| Version | 131072 (`0x20000`); display version TLV `1.1.1` |
| Meta records | NPDM, icon (JPEG), display version, title name, source dump name; no build-ID record |
| `main` build ID | `e0f3ccfaf50065ae4ea01eb5aeb13b1a45da3348` |
| ExeFS SHA-256 | `main` `7db9ddfd…`, `main.npdm` `94c154d8…`, `rtld` `219f25ef…`, `sdk` `3ae3cd4c…`, `subsdk0` `0d32c4bd…` |
| `main` NSO | flags `0xff`; text `0x3c461d0`, rodata `0xc05080`, data `0x4f9b80`, bss `0x159480` (memory sizes) |
| Other NSOs | flags `0x3f` (classic LZ4 + hash) |
| RomFS | 186,587 files, 24.43 GiB; top-level directories include `Phive`, `Bake`, `Banc`, `AISchedule`, `RSDB`, `agl`, `gsys` |

The RomFS layout is that of Nintendo EPD's recent in-house engine, not the
N64 codebase, so N64 decompilation projects contribute game knowledge only.

The ExeFS hashes above were cross-checked against files extracted by the
NUP reference tool (`a55uka/nup` `d40d9cf`).

## Reuse matrix

| Source | License | What exists | Decision |
|---|---|---|---|
| [a55uka/nup](https://github.com/a55uka/nup) `d40d9cf` | MIT | Format spec and Python reference (pack, info, extract, verify). | Used for format rules and cross-validation. A Rust reader was still needed: the runtime must read RomFS files in place (24 GiB) without extraction or a Python dependency. |
| [ly05010419/MacNativeGames](https://github.com/ly05010419/MacNativeGames) issue #1773 | MIT | OoT bring-up on the same build (v131072) on a direct-execution Apple-silicon runtime. Branch `MD5Visual/MacNativeGames` `feat/oot-boot` (`2e7e6036`) reaches the first presented frame, then stalls before frame 2; a later report aborts in `InitializeAv1DecoderByTransferMemory`. | Checklist of required behavior (below). Their architecture runs guest ARM64 code directly and is a reference for a future ARM64-host backend, not for the x86-64 path. |
| [seedds/nxnative](https://github.com/seedds/nxnative) | MIT | NSO rewriter, Horizon HLE host, NVN→Metal, AV1 backend; PRs #599 (clock_gettime ifunc), #1283 (socket event counters). | Reference for SDK 22 behavior and the Metal backend. |
| [LNPANDY/NX2Apple](https://github.com/LNPANDY/NX2Apple) | MIT | Packaging front end for nxnative-style builds. | Not needed now. |
| [Djihads80/Eglantine](https://github.com/Djihads80/Eglantine), [zortos293/Lichii](https://github.com/zortos293/Lichii) | GPL-3.0 | Switch 2 emulators; OoT issues Lichii #87, #112, Eglantine #567 cover WaitForAddress type 3, mesh/task pipelines, Ampere shader forms (`TLD4.SCR`). | Reference for shader and SVC behaviour. |
| [zortos293/Lichii](https://github.com/zortos293/Lichii) `c215653` Ampere front end | GPL-3.0-or-later | Decodes the Ampere forms the game uses (its lowering to Maxwell). | The main reference for `echora-shader`'s decoder: encodings and semantics only; the architecture is Echora's own (see docs/shader-translator.md). |
| Mesa NAK `979c6d1` (`src/nouveau/compiler/nak`) | MIT | SM70+ encoder with clean bit layouts. | Second reference for `echora-shader`: bit layouts cross-checked against `sm70_encode.rs`, facts only. |
| [kinnay/zbic](https://github.com/kinnay/zbic) `11b08f2` | GPLv2-only | ZBIC compression (zstd variant introduced with Switch firmware 22.0.0), bundling Atmosphère's zstd sources. | Used only to learn the format; no code taken. Echora's decoder is an independent transcoder (see below). |
| zeldaret/oot, Shipwright, Zelda64Recomp | various | N64 decompilation and ports. | Gameplay knowledge only; no code or execution design transfers. |

## OoT requirements reported by other projects

From MacNativeGames #1773 (game-agnostic fixes that title forced), to be
confirmed against Echora's own runs rather than assumed:

- ZBIC-compressed NSO segments in `main`.
- Dynamic symbol tables with `DT_GNU_HASH` only (no `DT_HASH`).
- Thread ID seeded at TLR+0x110 at thread creation.
- SDK 22 `clock_gettime` bound to `nn::time` shared memory.
- `IAudioDevice` commands 15–18, `IAudioRenderer` 12/13, `auddmg:u`.
- RomFS directory listing and multiple mount aliases (`content`, `_npln`).
- `nvnDeviceGetInteger` reporting minor version ≥ 40.
- `nn::socket` event counters; gRPC aborts at boot without them.
- SVC 0x34/0x35 WaitForAddress/SignalToAddress arbitration type 3 (64-bit).
- NVN2 mesh/task pipelines (`DrawMeshTasksIndirect` in the opening), AV1 and
  NDVE movie decoding, resolution-dependent `TLD4.SCR` gathers.

Confirmed in Echora so far: ZBIC segments in `main` (see below), symbol
tables reached only through `DT_GNU_HASH`, and AV1 for the intro movie
(decoded on the GPU's video engine, with rav1d as the fallback). The mesh
and task pipelines are translated by Echora's own shader translator and
drawn through `VK_EXT_mesh_shader`, not yet checked against the console's
output.

## ZBIC format

Studied from `kinnay/zbic` (`src/zstd.c`, the code under
`ZSTD_ZBIC_SUPPORT`). ZBIC differs from Zstandard in two places only:

- The frame magic is `ZBIC` (`0x4349425A`).
- FSE table descriptions (Huffman weight tables and the literal-length,
  offset and match-length tables) use binary interpolative coding. Byte 0
  holds the description length minus one (low 7 bits) and a
  low-probability flag (bit 7). The remaining bytes, read from the end
  toward the start into a state kept at 40 bits or more, encode mixed-radix
  digits: max symbol minus one (radix 52), table log minus 5 (radix 8), the
  final cumulative value, then one digit per step of an interpolative walk
  over cumulative counts. The walk order is a right-first preorder traversal
  of [0, 256] plus a terminal step; Echora generates it instead of storing
  the reference's table.

Echora decodes each description, re-encodes it in standard form, adjusts the
enclosing Huffman header, literals size and block size, and decompresses the
result with libzstd. With standard coding on both sides the same transcoder
reproduces libzstd's own frames byte for byte. On the checked input all three
`main` segments match their header SHA-256 values.

`main` has NSO flags `0xff`: bits 0-5 as usual, bit 7 ZBIC, bit 6 unknown.

## Module metadata

From `echora load` on the checked input. Every module has MOD0 and a dynamic
section, and every symbol table is indexed by `DT_GNU_HASH` only (no
`DT_HASH`). Relative relocations are packed as RELR.

| Module | soname / needs | Symbols (defined/undefined) | RELA (ABS64, GLOB_DAT) | RELR | JUMP_SLOT | init_array |
|---|---|---|---|---|---|---|
| `rtld` | `nnrtld.nss` | 3 (0/2) | 1 (0, 1) | 2 | 1 | 0 |
| `main` | needs `movie.nss`, `nnSdk.nss` | 1,249 (65/1,183) | 2,051 (2,004, 47) | 10,138 | 1,110 | 9,783 |
| `subsdk0` | `movie.nss` | 1,083 (824/258) | 462 (420, 42) | 16 | 506 | 0 |
| `sdk` | `nnSdk.nss` | 28,707 (28,698/8) | 10,857 (9,414, 1,443) | 531 | 10,082 | 96 |

The guest rtld applies these relocations at startup; the host only validates
and reports them.

## Code discovery on the checked input

`echora analyze game.nup --limit 20000000` (2026-11-06, release build,
Ryzen 7 5800X3D). Modules are placed from `0x7100000000`; roots are the
rtld entry and every module's `init_array` targets; deferred roots are
relative-relocation targets (RELA and RELR) and `PACIBSP` prologues; jump
tables are followed through rodata.

| Module | Constructors | Relocation targets | Prologues | Discovered / text words |
|---|---|---|---|---|
| `rtld` | 0 | 5 | 18 | 2,336 / 2,512 (93.0%) |
| `main` | 9,783 | 151,750 | 161,622 | 15,256,834 / 15,800,436 (96.6%) |
| `subsdk0` | 0 | 67 | 722 | 129,184 / 135,644 (95.2%) |
| `sdk` | 96 | 7,633 | 20,524 | 1,955,604 / 2,226,708 (87.8%) |

17,343,958 instructions in 3,727,283 blocks, 1,255 jump tables (37,327
targets), no unresolved indirect targets, 13.6 s for discovery and a peak
of 6.2 GB resident (about 340 bytes per discovered instruction).

The first run found 19 instruction forms the ported lifter did not
support. Implemented since, each with native execution tests:

| Instruction | Sites | Implementation |
|---|---|---|
| `fmaxv`, `fminv`, `fmaxnmv`, `fminnmv` (4S) | 601 | tree reduction over the exact FP lane operations |
| `crc32b/h/w/x`, `crc32cb/cx` | 325 | reflected bitwise CRC32 / CRC32C |
| `mrs Xt, NZCV`, `msr NZCV, Xt` | 16 + 16 | flags in bits 31:28 |
| `casp`, `caspa`, `caspl`, `caspal` | 6 | 64-bit or 128-bit host compare-and-swap (`portable-atomic`) |
| `sabal` (and `sabdl`/`uabal`/`uabdl`) | 2 | widening absolute difference |
| `udot` (and `sdot`), vector form | 1 | 32-bit lane dot products |
| `udf` | 8,515 | `Trap::UndefinedInstruction`; execution does not continue past it |

Still unsupported: one `stg` (memory tagging). Without MTE it is an
undefined instruction; it stays an explicit stop until a path that reaches
it is found.

## Translation size and compile cost

`echora lift game.nup` (2026-11-06) writes the translation to
`<cache>/translations/<ExeFS key>/`: a dispatch crate and one crate per
64 KiB guest region (1 KiB dispatch windows inside each).

| Measure | Value |
|---|---|
| Instructions | 17,343,958 |
| Region crates | 1,111 |
| Generated Rust | 4,220 MiB (0.57 MB to 5.3 MB per region, median 4.0 MB) |
| Emission time / peak memory | 197 s / 6.2 GB (discovery dominates; regions stream to disk) |

Compiling single regions in release mode (`opt-level = 1`, one job):

| Region | Source | Time | Peak memory |
|---|---|---|---|
| `710000` (rtld) | 0.57 MB | 2.4 s | 0.24 GB |
| `710335` (median) | 4.0 MB | 14.9 s | 0.81 GB |
| `71050a` (largest) | 5.3 MB | 24.2 s | 1.12 GB |

`cargo check --release -j 6` over the whole translation (1,111 regions
plus the dispatch crate) passes with no errors or warnings in 15 min 6 s;
the largest single process peaks at 3.8 GB. Every emitted instruction form
therefore type-checks against `echora-guest`.

Extrapolated, a full build is about 4.5 CPU-hours of region compilation;
at six parallel jobs it needs roughly 7 GB of memory. Generated output
belongs on disk: `/tmp` is a RAM-backed tmpfs on the development machine.

## ASTC upload time on Radeon

On Linux, `echora run` requests [RADV ASTC emulation](https://docs.mesa3d.org/drivers/radv.html)
through `vk_require_astc` unless the parent process chose a value. It sets
the option on the game process only. The existing Vulkan feature and image
format checks still apply, including limits on array layers, mip counts
and mutable linear/sRGB views. The driver version check stays in place.
A driver that cannot accept a particular image still gets decoded RGBA.

Two paired saved-game runs used a Ryzen 7 5800X3D and Radeon RX 9070 XT
with Mesa 26.2.7, a fixed experimental translation, the same starting
save and scripted inputs, audio on, 2560×1440 headless and no frame cap.
Pair A recorded a thumbnail at each present from 3,800. Pair B reversed
the order and ran without thumbnails. Upload times cover the entire run
to 4,655 and include other formats. Each run with emulation uploaded
645 compressed images (496,579,456 bytes).

| Pair | ASTC decode | Upload time | Interval ending at 3,941 | FPS from 3,800 to 4,600 | FPS from 4,200 to 4,600 |
|---|---|---:|---:|---:|---:|
| A | CPU | 21.44 s | 3,423 ms | 9.46 | 9.48 |
| A | Driver | 0.76 s | 514 ms | 9.75 | 9.50 |
| B | CPU | 21.37 s | 3,414 ms | 8.87 | 8.80 |
| B | Driver | 0.83 s | 444 ms | 9.28 | 8.92 |

Most of the benefit occurs while loading. Both thumbnail streams contained
855 frames with no blanks or consecutive duplicates. Their largest image
change occurred at 3,941. Draw counts and the timing of earlier transitions
varied, so the small differences in steady play need more samples.

In the opening sequence the largest interval near present 10,225 fell
from 10.19 s to 1.56 and 1.62 s in two runs with emulation. From 10,500 to
10,700 the CPU run averaged 22.19 FPS and the driver runs 22.60 and 21.74.
Identical settings did not produce identical frames at 10,400, 10,546
or 10,690. To test sampling independently of game timing, run the
`compressed_astc_uploads_sample_partial_blocks_layers_and_mips` GPU test
with `vk_require_astc=true` and `--nocapture`. It prints sampled values for
each supported format. The local Mesa build printed a Vulkan conformance
warning with emulation both on and off.

## Command replay on the saved route

NVN records full commands. Replay now keeps just the bound arguments in the
slots for textures, uniform buffers and storage buffers. It decodes fixed
raster state when a state object is bound and tracks each queue separately.
A draw borrows scratch tables and clears the entries before reusing their
capacity. Texture properties follow the texture object's lifetime.

A single-core test replayed 400 lists of 104 commands each, with six stage
numbers, 16 slots and a mixture of direct and deferred bindings. Each run
omitted five warmups. The median of four runs fell from 3.75 to 1.92 ms for
the mixed lists and from 2.47 to 0.92 ms for buffer bindings only. The final
334 named bindings and arguments matched. This isolates state handling and
excludes the cost of drawing.

On the same hardware and route as the ASTC tests, both versions requested
driver decoding. The first comparison recorded thumbnails. The second ran
in reverse order without capture. The 95th percentile is the interval
between presents, in milliseconds.

| Pair | State handling | FPS from 3,800 to 4,600 | 95th percentile | FPS from 4,200 to 4,600 |
|---|---|---:|---:|---:|
| A | Original | 9.75 | 124.6 | 9.50 |
| A | Revised | 10.04 | 121.9 | 9.81 |
| B | Original | 9.70 | 126.7 | 9.41 |
| B | Revised | 10.28 | 120.8 | 10.06 |

Both streams of 855 thumbnails had their largest change at 3,941. Neither
had blank frames or identical consecutive images. Motion varied between
runs, so this is a visual check with no claim of pixel identity. An earlier
loading transition varied by hundreds of presents between runs. The table
uses only the later interval with a shared transition at 3,941.

## Recording and replay on different threads

The recording worker publishes a finished list under the same locks
as the renderer, in buffer then registry order. A submitted list keeps
its command array even if a new list later reuses its control address.
Inline replay, list logs and call profiling still use the renderer's
path. A worker reports successful publications at its next scheduler
boundary.

Some calls need the entire queue to drain. When the replay thread is
running, the caller can park until replay finishes. Competing to execute
the next chunk moved render state between cores and repeatedly left
another worker waiting for the same lock. An interval of 8 ms without
progress allows the caller to help. The replay thread signals completion
and errors, so a normal wait can end immediately. Calls that must cross
a machine boundary, such as presenting a frame, retain their earlier
stopping conditions.

On a saved outdoor route, two trials on the same executable varied
whether waiting callers helped drain the queue. Both published finished
lists on the recording worker. Over presents 4,200–4,600 throughput
rose from 10.73 to 11.56 FPS and the 95th percentile fell from 110.8 to
101.0 ms. In a trace of 24 presents within this interval, the replay
thread spent 27.8 and 4.2 ms per present waiting for the graphics lock.
It also ran more of the queue itself. The reduction in lock time
therefore exceeds the change in frame time.

A second pair included both the publication and waiting changes. Over
presents 3,800–4,600 throughput rose from 10.92 to 12.17 FPS. The 95th
percentile fell from 109.3 to 97.3 ms. Both recordings had 855 thumbnails
with the largest change at 3,941, no blank frames and no identical
consecutive frames. This checks broad visual continuity. Thread timing
can still change the number of draws and the motion between frames.
Neither run met a 16.67 ms frame budget during this interval.

The first 3D scene of the opening gave essentially the same results
with both waiting policies. In the same-executable comparison over
presents 10,400–10,900, throughput was 25.70 and 25.76 FPS, and the
95th percentile was 43.7 and 43.9 ms. This interval excludes the movie
and the transition to the forest.

### Registering samplers during recording

A worker can now set up a sampler builder, snapshot its properties and
retire the sampler without taking the renderer lock. The registry checks
device lifetime and duplicate handles under its write lock. A later change
to the builder cannot change a live sampler. Registering the sampler in
a pool still takes the renderer lock. It can change a descriptor the GPU
uses, and the registry alone cannot order that update.

On the saved outdoor route one worker called the renderer under its
lock 23,928 times across 24 presents. Moving sampler setup to the worker
reduced that count to 168. Time waiting for that lock on the worker fell
from 8.97 to 0.47 ms per present. Replay was already running alongside
the worker. Its own time changed from 67.73 to 67.02 ms per present.
In those traced runs the interval from 4,200 to 4,600 averaged 11.56
and 11.87 FPS, with 95th percentiles of 101.0 and 99.2 ms.

With tracing off and thumbnails on, presents 3,800–4,600 averaged
12.17 and 12.32 FPS. The 95th percentile went from 97.3 to 97.7 ms.
The difference in throughput is small and neither trial held 60 FPS.
Both runs produced 855 distinct consecutive thumbnails without blank
frames. Their largest scene change occurred at present 3,941.

## Shader boundaries during replay

NVN supplies an address inside a memory pool. A window of up to 256 KiB
can include neighboring stages. The built-in translator reads the header
and a sequence of instructions ending at a control-flow boundary. The
runtime includes the header bytes in the cache key and starts scanning
after them. As in the [Mesa NAK branch encoder](https://android.googlesource.com/platform/external/mesa3d/%2B/d82a5d0f59c001b7bb52ca8f7155fb6ff36f115a/src/nouveau/compiler/nak/encode_sm70.rs#2257),
the displacement in BRA starts at bit 34. Counting the two mode bits as
part of the displacement made valid destinations appear misaligned.

An EXIT must be unconditional and past all outstanding forward targets,
including calls. If a call extends beyond the main EXIT, a subsequent
unconditional RET past those targets can finish the scan. Ambiguous
windows retain the full key. The same applies with an external translator
installed, since it can inspect the whole window even on fallback.
The cache checks the keyed bytes and at least the first 512 available
bytes when comparing a window against memory.

On 6,215 cached windows, including 5,467 graphics stages, every end matched
the built-in decoder. Removing the final byte of each program prevented
recognition of a complete program in all 6,215 tests. Of the 1,736 shorter
windows, 140 duplicated programs under a different old key. Each duplicate
was checked byte for byte. A single pass over the collection hashed
75.05 MiB, down from 423.46 MiB. Frame costs depend on the set of programs
actually looked up and the number of cache hits within a submission.

The same saved route on Radeon improved from 12.73 to 12.85 FPS over
presents 3,800–4,600. The 95th percentile fell from 95.57 to 89.78 ms.
Of 32 consecutive groups of 25 intervals, 23 were faster. Neither run had
a blank or repeated frame in that interval, and the long frame at 3,941
remained (373.5 and 370.9 ms). Both runs captured thumbnails and used
the built-in translator. This pair tests the boundary change in isolation.
A subsequent test of the external translator path checks that a change
beyond the built-in program still invalidates a plugin's window.

## Looking up shared memory during replay

Many draws read a few bytes from one of thousands of allocations. Replay
now narrows its search by the starting address, then checks all spans
that could overlap the request. The GPU page table carries forward
unchanged mappings in memory-pool order. Replacing one mapping also
invalidates any other mapping over the cleared pages. Two levels of bits
mark the starts of runs of consecutive pages and unmapped holes, so we
can project a sparse page table back to the files a shader may write
without scanning each page. A patch also updates the page after its end.

Draws can also reuse the result of resolving a color or depth attachment
at a given mip level. Changes to the renderer, texture objects, memory
pools, views and replay options invalidate those results.

Single-core tests used the same inputs for both implementations. The
search and merge tests used 4,524 allocations. The sparse projection
test changed and restored one entry in a table of 16,777,216 pages and ran
the projection after each change. Both implementations returned the
same results. The times are medians in milliseconds.

| Operation | Before | After |
|---|---:|---:|
| Search 14,400 random addresses | 0.318 | 0.161 |
| Rebuild the search index | 0.049 | 0.078 |
| Replace a mapping and restore it | 0.267 | 0.103 |
| Replace 88 mappings and restore them | 2.697 | 0.164 |
| Project the sparse table twice | 2.203 | 0.700 |
| Build the index for 4,194,304 pages | 0.848 | 1.691 |

Both indexes take longer to construct. Applications that repeatedly
replace a whole table and rarely look it up may see a regression.

In a saved-route run without thumbnails the revised build averaged 10.70 FPS
over presents 3,800–4,600 with a 95th-percentile interval of 115.0 ms.
The earlier replay build reached 10.28 FPS and 120.8 ms in its run without
thumbnails. Over presents 4,200–4,600 the averages were 10.42 and 10.06 FPS
respectively. The earlier load occurred at different times. This is a
single comparison of the combined changes.

### Pool lifetimes and reads ordered by the queue

The dense page table starts at the lowest live GPU address. Assigning a
fresh address to the same short-lived mapping on each allocation can grow
the table even when the set of live pools stays the same. A retired
physical address is now eligible only for the same guest storage, size
and flags, after its last recorded submission finishes. Retirement drops
old sample reports. A bounded history holds the mapping details, with no
buffer ownership. Virtual pools still receive fresh addresses.

A conditional draw can compare an eight-byte sample report with another
word on the GPU while a previous store to that word is pending. This
requires the entire report to be current on the GPU and an aligned,
shared comparison operand. Otherwise replay retains its CPU fallback.
Later queued CPU writes check in-flight reads by backing file and byte
range. Reading through one mapping and writing through another must
preserve the same order.

A trial of address reuse and GPU comparisons before adding the last
reader check measured 10.95 FPS and 111.2 ms at the 95th percentile over
presents 3,800–4,600. The preceding build measured 10.70 FPS and 115.0 ms.
Both runs omitted thumbnails. This small difference needs repetition.

A second trial also kept uniforms in place when a preceding shader store
had unknown bounds. With thumbnails and the streaming cache enabled,
it reached 10.70 FPS with a median interval of 91.1 ms over 3,800–4,600.
All 855 frames captured over the full route segment
were distinct and nonblank, and the largest scene change still occurred
at 3,941. The 95th percentile rose to 133.1 ms, compared with 121.9 ms
in the earlier replay build with thumbnails. Other changes between
these runs prevent a direct attribution. This mode remains opt-in.

In a separate instrumented trial, all 2,549 waits for outstanding uniform
reads between 3,800 and 4,655 came from 4-byte and 16-byte updates. They
took 6.01 ms per present on average. Comparing intervals at a lag of one
present also revealed a relationship hidden by same-frame measurements.
Over 4,000–4,400 the correlation of one worker's instruction count with
frame duration was 0.10 for the current frame and 0.76 for the next.
This suggests measuring work across present boundaries. It does not
establish which operation caused the delay.

## Memory pressure and replay cost

The Linux test system had 32 GiB of RAM, a Ryzen 7 5800X3D and
a Radeon RX 9070 XT with 15.92 GiB of usable VRAM. A controller sequence
from a second copied save ran from a ladder through a village and onto
a trail. Each build used the same inputs at resolution scale 1 with
captures off. The table covers all 2,464 intervals between presents
3,696 and 6,160. FPS is the number of intervals divided by elapsed time.
Percentiles use inclusive linear interpolation. Each row is a single run
of a whole build. No interval in these runs met the 60 Hz budget.

| Build | FPS | p95 ms | p99 ms | Worst ms | Village FPS | Trail FPS |
|---|---:|---:|---:|---:|---:|---:|
| Earlier prepared build at `c07d0383` | 13.03 | 104.78 | 111.56 | 265.8 | 10.50 | 12.93 |
| `d8c343fe` | 15.06 | 93.41 | 111.15 | 140.1 | 12.04 | 14.08 |
| `d8c343fe` with host profile feedback | 16.34 | 84.07 | 100.62 | 132.2 | 13.33 | 15.45 |

The first and last runs included six groups of process and GPU client
samples at two-second intervals. Device memory and system headroom were
also sampled every half second over the full run. Device peaks include
both sources. Sizes are in GiB.

| Measurement | Earlier build | Host profile feedback |
|---|---:|---:|
| Process samples | 59 | 60 |
| Maximum process RSS | 13.23 | 12.81 |
| Maximum client resident VRAM | 13.40 | 13.16 |
| Peak VRAM use across the device | 14.46 | 14.27 |
| Least system memory available | 14.41 | 14.68 |

All 119 client samples showed equal total and resident VRAM. The
village section (4,296–4,600) ran slower than the trail (5,624–6,048)
in both runs. Device VRAM in the village readings stayed below 11.7 GiB.
Trail readings reached 14.46 and 14.21 GiB respectively.

Process `VmSwap` stayed at zero. System-wide swap writes over the
sampling windows were about 10 MiB and zero respectively. Time with
[at least one task stalled on memory](https://docs.kernel.org/accounting/psi.html)
was around 0.04% in both.

Another experimental build with changes to occlusion reports reached
14.68 GiB on the device and 84 KiB of private process swap. System
swap writes reached 125 MiB over its measurement window, with 0.12%
memory stall time and no new major faults in the runner. The village
again ran slower than the trail (12.21 and 14.73 FPS respectively).

Sustained paging appears unlikely to explain these slow sections. The
samples cannot rule out short evictions. These results cover one machine
and one route, with little margin on the GPU at the busiest points.

To repeat the check, keep these accounting boundaries separate.

- [Linux process statistics](https://docs.kernel.org/filesystems/proc.html)
  distinguish address space (`VmSize`) from resident pages (`VmRSS`).
  The guest address map and its backing view account for about a TiB of
  virtual space on this run. `VmSwap` excludes shared memory.
- Compare [DRM client totals and residency](https://docs.kernel.org/gpu/drm-usage-stats.html)
  in the runner's GPU file descriptor information. Roughly 4.4 GiB of
  the 4.8 GiB of resident GTT was shared. Adding that to RSS can count
  the same backing pages twice. [AMDGPU memory use](https://docs.kernel.org/gpu/amdgpu/driver-misc.html)
  in `mem_info_vram_used` covers the whole device.
- Windows [reserves virtual addresses](https://learn.microsoft.com/en-us/windows/win32/memory/page-state)
  separately from committing storage. The Windows guest memory backend
  uses placeholders and creates [committed mappings](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-createfilemappinga)
  for 2 MiB backing chunks on demand. This test did not measure Windows
  memory pressure.

### What the transfer numbers count

The forest route at `d8c343fe` was profiled separately for 855 present
intervals (3,800–4,655). These averages describe requested work or
completed operations. They overlap and should be read separately.

| Operation | Amount per interval |
|---|---:|
| Guest-backed uniform bytes requested by draws | 18.39 MiB |
| Uncompressed image bytes in successful archives | 11.86 MiB |
| Restored image data | 0.98 MiB |
| Resident buffer ranges copied to the guest | 2,003 ranges |
| Waits for the resident readbacks | 2.76 ms |

The 6,689 resident batches averaged 256 ranges apiece. A range has no
fixed size. Readback waits include previously queued GPU work. Archive
reads run asynchronously, and a cancelled archive can still incur a
transfer without adding to the successful archive total.

The guest also notified the runtime of 47.4 MiB of flushed ranges per
interval. The GPU can access some of these bytes in place. Hardware
caching, repeated shader reads and driver work all affect actual bus
traffic. This device exposed
[AMDGPU metrics version 1.3](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/include/kgd_pp_interface.h),
with PCIe link width and speed but no byte counter in that structure.

### Waiting for small reads and moving large images

In four more runs of the same forest interval, **over 99.7% of staged
readback bytes were images queued for archiving**. The remainder
was about 31 KiB per present from resident GPU buffers. Waiting for
those small reads took 2.57–2.92 ms per present. The wait can include
earlier work on the queue. Image transfers had no such immediate wait.

For example, in the first run the GPU queued 10,618,703,540 bytes of
readbacks. Of those, 10,591,383,684 were for images. The remaining
27,319,856 bytes, in 5,794 batches, exactly matched the bytes returned
to the guest. Across 1,707,491 ranges, the mean was 16 bytes per range.
The process also imported 10.50 MiB of dma-buf ranges per present. Those
imports let the GPU access host pages directly.

The table follows run order. Age is the number of inactive presents
before a retired target becomes eligible for archiving. Upload, archive
readback and restore are in MiB per present. Restore counts decoded image
bytes and can overlap uploads. The wait column covers resident reads.
Peak VRAM covers the whole device, sampled every half second over the run.

| Age | FPS | p95 ms | Upload | Archive readback | Restore | Wait ms | Peak VRAM MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 24 | 15.85 | 80.82 | 23.63 | 11.81 | 0.83 | 2.57 | 12,111 |
| 8 | 15.69 | 82.69 | 23.74 | 11.57 | 1.38 | 2.72 | 11,971 |
| 36 | 15.64 | 80.39 | 23.13 | 11.55 | 0.55 | 2.88 | 12,516 |
| 24 | 15.65 | 81.89 | 24.06 | 11.54 | 1.14 | 2.92 | 12,695 |

At eight presents, restore volume was higher than in either control.
At 36, it was lower than in either control. Neither change consistently
improved frame times. Peak VRAM varied by 584 MiB between controls alone. In
all 80 process samples, resident VRAM equaled total client VRAM and
`VmSwap` was zero. These runs support keeping the default of 24 on
this machine. They do not establish an ideal delay for smaller GPUs.

The test used a diagnostic build from `d8c343fe`, varying only
`ARCHIVE_AFTER_PRESENTS` at runtime. The normal build has a constant
delay. To compare the [transfer counters](development.md) on another
build, use `ECHORA_PROFILE_FROM=3800` and `ECHORA_STOP_PRESENT=4655`
on the same route. Divide totals by 855. Check the route before
comparing timings. Loading duration varied across these runs, but each
had its longest measured frame at present 3,941.

### Copying inactive images once on the host

An experiment changed where the GPU wrote an inactive image. In the
usual path the GPU writes into a readback ring, then the CPU copies the
bytes to a vector for the compression worker. The alternative gave that
worker a cached, mapped transfer buffer once the GPU completed the copy.
It recycled the buffer after compression or cancellation. This saves
one host copy. Both paths still transfer the image from the GPU.

One diagnostic executable based on `d8c343fe` ran the same inputs four
times, starting the counters at present 3,800. The first pair stopped
at 6,032. The second stopped at 4,655 and reversed the order. The
readback column counts bytes queued for image archives per present,
including copies subsequently cancelled. Flush is the time per present
inside `Renderer::flush` to obtain resident buffer results. The flush
can also wait for earlier image work. Its duration is already included
in the frame timings.

| Intervals | Path | Readback MiB | Flush ms | FPS | p95 ms | Maximum ms |
|---:|---|---:|---:|---:|---:|---:|
| 2,232 | Ring | 7.94 | 2.16 | 18.31 | 80.61 | 244.47 |
| 2,232 | Direct | 7.80 | 1.23 | 18.19 | 79.50 | 1,151.40 |
| 855 | Direct | 11.45 | 1.77 | 16.05 | 80.69 | 188.11 |
| 855 | Ring | 11.75 | 2.55 | 15.69 | 81.40 | 209.09 |

The direct path spent less time in the flush in both pairs, with mixed
results for throughput. The 1,151 ms interval ended at present 3,866
and did not recur on the shorter run. Its cause is unresolved. Across
all four runs, none of the 800 village intervals from 3,800 to 4,600
met the 16.67 ms budget. These measurements support keeping the ring.

### Preserving newer CPU writes

When a GPU write through the page table might overlap a resident buffer,
the runtime excludes bytes the CPU has changed since the last upload.
Previously it repeatedly split temporary vectors for every newer write.
The runtime now searches the sorted write list for the first possible
overlap, then yields the remaining gaps in order without allocating.

The `uncovered_ranges_keep_exactly_the_bytes_without_newer_writes` test
checks all 256 write masks over eight bytes and all 45 ordered subranges,
including empty requests, against a byte-by-byte reference.

A local optimized Rust test compared the old and new functions in
alternating order over ten rounds during compilation. Each write occupied
the first 16 bytes of a 32-byte stride. The request covered all strides
and 16 more bytes. Both functions produced the same gaps. With 16 writes,
the upper median time per operation fell from 5,642 ns to 30 ns. With
64 writes it fell from 70,051 ns to 106 ns. These synthetic timings
exclude GPU waits and guest memory transfers. The frequency of this
pattern in gameplay remains unmeasured.

### Decoding archives into the upload ring

Two earlier Radeon reports counted 98 target restores totaling
561,361,028 decoded bytes over 1,600 room frames and 21 restores
totaling 110,592,000 bytes over 800 forest frames. Restoring an image
used to allocate a temporary buffer, decompress into it and copy the
full image into the staging ring.

Zstd now decodes directly into a reserved range when the ring was
allocated with host caching. On uncached memory it still uses the
temporary buffer because decompression can read its own output.
A failed fill rolls back the ring cursor, including alignment padding.
A short or truncated frame leaves the archive available for retry.
Only a complete image can reach the transfer command.

The [restore benchmark](development.md#restoring-archived-images)
used Lavapipe with a CPU-cached ring, echora-gpu at optimization level
3 and CPUs 4–7. Twelve pairs alternated build order. Each process
restored a repeating RGBA8 row twice to warm up and eleven times for
measurement at each size. The timer includes image creation, decode and
transfer recording. Every readback matched the input bytes. GPU completion
and readback are outside the timer.

| Image | Previous median µs | Direct median µs | Median paired reduction |
| --- | ---: | ---: | ---: |
| 512 × 512 | 193.89 | 171.20 | 11.7% |
| 1280 × 720 | 696.47 | 636.82 | 9.1% |
| 1920 × 1080 | 1,480.89 | 1,306.94 | 11.9% |

The revised build was faster in all twelve pairs at each size.
The workload is synthetic. The frequency of restores varies by scene,
and these measurements do not establish a gameplay FPS gain.

### Cancelled image readbacks

When a target is reused or discarded, the renderer cancels its pending
archive. If the read is still in the recording slot or a submitted slot,
the renderer now sets the host copy length to zero. The GPU transfer,
fence, token and reserved byte count stay intact. After the fence signals,
the empty result lets the archive release its budget normally. Cancellation
after the host copy receives no credit for bytes saved.

Run `cargo test -p echora-gpu --lib archive` with a Vulkan device. On
Radeon, both cancellation tests avoided a 1 MiB host copy. The submitted
case also read the same image through a separate token and checked every
byte. All 137 GPU library tests passed. To measure how often this helps,
divide `stat: cancelled archive host copy bytes avoided` in the GPU notes
by the number of profiled intervals. The existing ring and archive counters
still include queued transfers. Gameplay timings remain unmeasured for
this change.

### From a fresh game to a repeatable checkpoint

The December 28 Linux run used update 1.1.1 at 1280 × 720 with the
default code generator. With the scripted opening inputs in
[development](development.md#repeatable-gameplay-benchmarks), the first
16,000 presents ended during the cutscene. In a longer run, the HUD and
movement prompt were visible at 18,500. The game saved progress in slot
00. All four files matched the copy made during play when that run exited
normally at 26,000. A fresh copy loaded into the same room by present
3,500 with a different camera direction.

These are diagnostic runs with captures, including loading and shader
compilation where applicable. The first two rows use the same run.
The third includes host sampling. The last used the copied save.

| Presents | Scene | FPS | p95 ms | Worst ms | Intervals over 16,667 µs |
|---|---|---:|---:|---:|---:|
| 10,500–10,700 | Opening forest | 24.81 | 47.20 | 157.95 | 200/200 |
| 10,500–16,000 | Forest through bedroom cutscene | 20.46 | 55.63 | 3,389.95 | 5,500/5,500 |
| 20,000–24,000 | Standing in the room | 16.25 | 67.59 | 89.74 | 4,000/4,000 |
| 3,800–4,600 | Room after reload | 23.43 | 51.09 | 61.64 | 800/800 |

The two room views have different workloads. Across 839,573 host samples
from present 16,500, 55.6% landed in translated bundles and 20.4% in
the host executable. The run restored 891,380 command lists. The shorter
reload restored none. Neither report counted stale submissions or sync
timeouts. Both reported skipped draws for mip 8 on an eight-level
attachment. The fresh run reported 29 and the reload reported 21.
Neither reported an avoided archive copy. The runner SHA-256 was
`c756baec99eb4ccfa00126cc2bc0c56e5413440aa9655ba308ea93d13c95a7a9`.

### Movement in the starting room

The [movement script](development.md#repeatable-gameplay-benchmarks)
loads the private post-cutscene save, moves down, up and right, then
waits. The measured window covers presents 4,000–5,600 including the
stationary tail. A separate capture run confirmed movement.

| Run | FPS | p95 ms | Skipped draws |
| --- | ---: | ---: | ---: |
| Capture check | 20.671 | 56.405 | 21 |
| 1,200,000 command budget, no captures | 20.834 | 55.477 | 21 |
| Full mip chain, default budget, no captures | 20.999 | 55.569 | 0 |

The capture run restored five lists. Both uncaptured runs restored none,
so the default remains 400,000 commands. The different capture settings
and builds prevent attributing a speed change to either adjustment.
The last run had no stale submissions or sync timeouts. All 1,600
intervals exceeded 16.67 ms. Its runner SHA-256 was
`f12efb38fe8c69aadba16f0ad23672ade3a7fb0fec77c7396bae39f54ecc6c7f`.

#### Profile feedback on the same route

I trained the host on one room replay with a capture at present 4,400
and excluded that instrumented run from timing. The capture matched
the earlier player position and HUD. The timed runs used the same
translated game, checkpoint, input sequence and default command budget
without captures. The first row repeats the last measurement above.

| Run in order | FPS | Median ms | p95 ms | p99 ms |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 20.999 | 47.590 | 55.569 | 63.353 |
| Profile-guided | 22.081 | 45.140 | 52.367 | 58.392 |
| Profile-guided repeat | 20.884 | 47.803 | 55.272 | 63.000 |
| Ordinary after reset | 20.960 | 47.885 | 55.538 | 63.578 |

The profile-guided runner SHA-256 was
`dc1763c4a58038470335b2e33e51a744f2b7068214bb4b7a926fd91dcc9f2e83`.
Reset reproduced the original binary. Every one of the 6,400 intervals
exceeded the frame budget. All four reports had zero recorded GPU skips,
stale submissions and sync timeouts. The checkpoint checksum stayed
unchanged. The two tuned results span both ordinary results, so this
comparison does not establish a repeatable speedup.

### Sizing the code copied onto huge pages

On the same saved-room route, 58.69% of 114,953 host samples landed
in the six translated bundles. Eighteen source regions accounted for
half of the generated guest code samples. A first [ordered build](codegen-speed.md#profile-guided-code-layout)
averaged 20.824 FPS with the old 128 MiB limit per mapping and 20.910
with remapping off. We collected a fresh profile of this build, then
linked again with the new size estimates. The measurements below use
that one new build with profiling and image capture disabled.

| Copy limit | Copied MiB | Copy phase ms | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Per library | 226 | 42 | 20.661 | 57.406 |
| Fixed | 778 | 137 | 20.960 | 55.235 |
| Fixed | 778 | 140 | 21.295 | 54.499 |
| Per library | 226 | 43 | 21.525 | 55.247 |

The per-library limits saved 552 MiB of startup copying. The times
cover remapping alone. They do not measure total launch time or peak
resident memory. The mean FPS difference was under 0.04 and the order
of the faster result reversed. Every measured interval exceeded the
60 Hz budget. All four replays completed without recorded GPU skips,
stale submissions or sync timeouts. The checkpoint checksum held.
The runner SHA-256 was
`8d623eb7384bdecd768e7069823cb8be2ce8b6aab4942dc452d918094da656f4`.

### Higher optimization on frequently executed regions

The room profile selected 18 of 1,111 source regions at 50% coverage
with [hot-regions](codegen-speed.md#select-regions-from-a-local-run).
A local Cargo profile set `opt-level = 3` for just those 18 packages.
The build took 125 seconds. The first replay averaged 21.127 FPS, but
changing the compiler settings changed symbol names. The most sampled
function had moved out of the ordered prefix. We took a fresh host
profile, regenerated the order and size files and relinked in 7.39 s.
Frame 4,400 of the profiling run showed the same room, position and HUD
as the control capture.

| Saved-room replay | FPS | Median ms | p95 ms |
| --- | ---: | ---: | ---: |
| Level 1 before, last per-library run above | 21.525 | 46.388 | 55.247 |
| Level 3 on 18 regions, refreshed layout | 21.386 | 46.962 | 53.911 |
| Level 3 repeat | 21.606 | 46.175 | 54.867 |
| Level 1 restored | 21.161 | 47.180 | 55.281 |

The level 3 runner SHA-256 was
`6a2befa3190019588c5108b24d0988cdabb55720b415c4ff71688e2de190e381`.
The restored runner and all six bundle hashes matched the original
control. All four timed runs passed the room replay checks and missed
the 60 Hz budget on every interval. The results overlap and the layouts
were trained separately. The default region optimization stays at level 1.

### Structured code on the room route

Using the same 18 regions selected at 50% coverage, we kept the ordinary
compiler optimization level and enabled the following extra lift options
for those regions only.

```text
functions,function-table,call-summaries,transitive-summaries,regalloc,regalloc-loop-inlining,regalloc-resume-loops,regalloc-vector-locals,regalloc-lazy-pc,regalloc-summarized-entries,direct-q-pairs,inline-fp-scalar
```

The first incremental build took 11 min 17 s alongside test compilation.
After [limiting fallback size](codegen-speed.md#bounding-generated-functions),
three regions changed. Their incremental rebuild took 3 min 13 s. These
times cover different work. We refreshed the code layout with a new profile
and excluded that run from timing. Its capture at present 4,400 matched
the control's player position and HUD.

| Run in order | FPS | p95 ms | Replay thread s | Pool cleanup waits s |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 21.334 | 53.727 | 34.12 | 12.47 |
| Ordinary repeat | 21.172 | 55.285 | 34.33 | 12.21 |
| Structured | 21.073 | 55.230 | 34.15 | 14.82 |
| Structured repeat | 20.286 | 57.581 | 34.96 | 18.18 |
| Ordinary restored | 18.610 | 63.105 | 38.84 | 22.34 |
| Restored repeat | 21.286 | 54.727 | 34.22 | 11.41 |

Replay time and waits before `nvnMemoryPoolFinalize` overlap. Each row
covers presents 4,000–5,600. All six runs passed the replay checks and
missed the 60 Hz budget on every interval. The checkpoint checksum
remained unchanged. The ordinary runner and all six translated
library hashes matched after restoration. The control varied too much to
establish a gain. The experimental options remain off by default.

- Ordinary runner SHA-256 `d175589e9bb20dda0486a6b3e8c126ed5b9293b9eb76a80b28f00d1832971224`
- Structured runner SHA-256 `fc325c61ef85a37b8a4929d850f559616f9290b1363eb876d02a8b0fa97e2a24`

### Worker scheduling in the starting room

We varied `ECHORA_PARALLEL_SLICE` on the restored runner above. The value
limits guest instructions between scheduler checks. A pending timer can
still force a check after 100,000 instructions, and service calls can
return to the scheduler earlier.

| Slice limit | FPS | p95 ms | Host boundaries | Worker lock waits s | Pool cleanup waits s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 200,000 | 20.841 | 55.860 | 1,577,558 | 18.68 | 15.26 |
| 50,000 (default) | 21.167 | 55.886 | 2,409,552 | 20.36 | 12.22 |

Both runs passed the room checks. All 1,600 intervals in each exceeded
16.67 ms. The larger slice reduced host boundaries by 35% without a
clear improvement in frame pacing. The default stays at 50,000.

The host scheduler added little delay in these runs. We sampled
[Linux scheduler counters](https://docs.kernel.org/scheduler/sched-stats.html)
twice a second from each thread's `schedstat` file. Between the first
sample tagged with present 4,000 and the last tagged with 5,500, each
guest worker spent 25–41 ms runnable but waiting for a CPU. GPU replay
spent 9.3 ms waiting with the larger slice and 6.9 ms with the default.
These windows are approximate because the progress log advances by
100 presents at a time. The counters exclude time asleep on locks.
We did not sample the earlier 18.610 FPS run, so its cause remains open.

### Sampling small textures

The texture cache reads 256 chunks of 64 bytes when sampling large
linear textures. Up to 16 KiB the chunks touch or overlap. A single
read covers every byte in that range. The previous cutoff was 4 KiB.
We kept a separate 4 KiB buffer for small reads because clearing a
16 KiB buffer for a 256-byte texture doubled its cost. If a complete
read fails, the chunk reader still records which chunks were readable.

A local optimized harness called each version 50,000 times per size on
the same flat guest mapping. The table gives nanoseconds per call in
run order. It includes the copy and hash with the input already in cache.

| Bytes | Original | Single read | Single read | Original |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 72 | 72 | 72 | 72 |
| 4,096 | 174 | 171 | 172 | 172 |
| 4,097 | 731 | 255 | 255 | 725 |
| 8,192 | 725 | 352 | 350 | 726 |
| 12,288 | 726 | 451 | 451 | 727 |
| 16,384 | 729 | 554 | 553 | 730 |
| 16,385 | 731 | 730 | 729 | 731 |
| 65,536 | 779 | 776 | 775 | 781 |

The room benchmark includes other texture checks such as comparisons
with cached copies. The first row reuses the default slice run above.

| Full read limit | Checks | Check time s | FPS | p95 ms |
| ---: | ---: | ---: | ---: | ---: |
| 4 KiB | 668,446 | 1.670 | 21.167 | 55.886 |
| 16 KiB | 629,992 | 1.615 | 20.586 | 55.756 |
| 16 KiB | 629,100 | 1.629 | 21.161 | 55.628 |
| 4 KiB | 637,474 | 1.644 | 21.099 | 55.789 |

All four runs passed the room checks. Each missed the 60 Hz budget
on all 1,600 intervals. The isolated savings did not translate into
a repeatable frame rate improvement. Even eliminating the entire
texture check time in the first run would save at most about 1 ms
per frame if all of that work delayed the next present.

### Guest and replay overlap

A separate run on the starting room route captured 30 presents with
`ECHORA_TIMELINE_FROM=4600` and `ECHORA_TIMELINE_PRESENTS=30`. The
recording covered 1.461 seconds. These spans measure wall time and
include tracing overhead. The trace was written at present 4,630, so
we excluded this run from speed comparisons.

| Span | Mean ms per frame |
| --- | ---: |
| Thread 85 running guest code and inline host calls | 28.99 |
| GPU replay thread running command batches | 23.47 |
| Time inside both spans | 16.18 |
| Time inside either span, counting overlap once | 36.28 |
| Replay thread waiting for inputs outside batches | 3.85 |

To reproduce the overlap calculation, merge the intervals marked
`guest` on thread 85 and `replay` on thread 18446744073709551615.
Subtract the merged duration from the sum of the two individual
durations, then divide by 30. Guest thread IDs can change between
runs. These are CPU-side intervals. The GPU can execute concurrently.
Both threads individually exceed the 16.67 ms target here.

### Allocating command lists

A diagnostic build grouped finished lists by their first command,
length and capacity over all 5,600 presents of the room route. The
1,511,859 nonempty lists held 41,435,132 commands. The previous list
on the same buffer was a poor predictor in a separate trace because
most buffers had no history.

| First command | Lists | Observed lengths | Initial slots |
| --- | ---: | --- | ---: |
| DrawElementsInstanced | 754,064 | Always one | 1 |
| SetScissor | 247,302 | At least five | 8 |
| CallCommands | 364,984 | 325,412 exceeded four | 8 |

Other commands keep the allocator's default growth. The hints apply
only at the first push. An empty list still allocates no command slots
and a longer list can grow as needed. Calls that copy an array of
handles also reserve space for the validated count before reading it.

We replayed the histogram using Rust vectors of Echora's 176-byte
`Command` type. The original capacities matched every recorded group.
Counting expansions after the first allocation, the hints reduced
growths from 1,534,402 to 961,688 (37%). The combined unused capacity
at publication fell by 2,103,904 slots (353 MiB summed over all lists).
This measures neither peak memory nor bytes physically copied, since
allocations can grow in place. It excludes the separate handle arrays.

| Room run in order | FPS | p95 ms | p99 ms |
| --- | ---: | ---: | ---: |
| Hints | 20.956 | 55.424 | 63.571 |
| Original | 21.243 | 54.852 | 61.313 |
| Original | 21.129 | 55.009 | 63.732 |
| Hints | 21.048 | 54.704 | 61.703 |

Both comparisons favored the original for average FPS. All four runs
passed the room checks and missed the budget for every interval. We
left the hints out. The original runner was `35c0225b`, the test runner
`8a814f82`, with identical translated libraries.

### Counting lists within the measured window

Earlier parallel reports could include worker calls before the start
of the profile. A present cleared the renderer's call table, while
workers accumulated CPU hook and command list calls in a separate
table that was merged later. The histogram above observed publication
directly over the entire run. It does not use the affected counts.

Echora now counts fast-path command list publications under the same
lock that publishes the handle. Reset clears that counter. Calls made
through the renderer are counted separately and added once at report
time. Workers merge CPU hook counts before a present can reset them.
This also removes the per-worker publication tally and the string
lookup at machine lock boundaries. Present timestamps are unchanged.

We checked two runs of the same input sequence with
`ECHORA_PROFILE_FROM=4000` and different stop presents on runner
`bc73ad79`. Both passed the GPU and synchronization checks.

| Stop present | Present calls | EndRecording calls | Streaming decoder calls |
| ---: | ---: | ---: | ---: |
| 4,010 | 10 | 6,062 | 30 |
| 5,600 | 1,600 | 998,559 | 4,803 |

The longer run averaged 21.130 FPS with a 55.944 ms 95th percentile.
All 1,600 intervals missed the 60 Hz budget. The ten-frame window
checks accounting only.

### Passing guest CPU state to the scheduler

A room profile recorded 793,972 processor queries on guest thread 85.
Of the 22,073 calls that handed execution to another guest thread,
9,104 did so without a pending preemption request. Answering those
calls outside the scheduler would miss those handoffs.

Each parallel worker now owns a boxed core. Entering and leaving the
scheduler exchanges pointers under the machine lock. Previously both
exchanges moved the 2,128-byte core, including the CPU registers and
recent instruction history. The worker keeps the same core address
throughout the exchange. Scheduling, trace recording and guest step
accounting still run on each call.

The [processor query benchmark](development.md#timing-processor-queries)
ran 12 alternating pairs with CPUs 2–7 available. The runtime used
optimization level 3 with test assertions enabled. Each batch includes
worker startup and shutdown as well as the calls. Only one guest thread
was runnable, so the test excludes contention from other active guests.

| Workers | Previous ns/call | Boxed ns/call | Faster pairs |
| ---: | ---: | ---: | ---: |
| 1 | 162.2 | 167.0 | 0/12 |
| 2 | 497.6 | 374.1 | 12/12 |
| 6 | 461.1 | 377.5 | 12/12 |

One worker runs the serial path and never exchanges cores. It took
2.8% longer. Median paired time fell by 24.8% with two workers and
18.1% with six. The change favors parallel gameplay. These timings
do not predict the frame rate or account for Radeon stability.

The default parallel slice ends after 50,000 instructions. A pending
timer limits the interval to 100,000 instructions, so checking for one
cannot shorten that slice. The scheduler now skips those lookups for
short slices and still checks for expired waits at the same boundaries.
Once the first 4,096 service calls have been recorded, only the rolling
2,048-call history needs the event. Moving it there avoids a clone.

A follow-up comparison with the boxed build found no consistent speed
change over 12 pairs at any worker count. That test had no pending
timers. Separate tests checked the earlier of the slice and timer
limits, both service histories and races between signals and timeouts.

### Choosing which workers to wake

After a guest thread returns to the scheduler, the worker holding the
machine lock checks for higher-priority threads waiting on other cores.
Previously it then scanned runnable threads again for each idle worker.
It now remembers which cores have waiting threads during the priority
check. It maps each core to its worker and removes busy workers. Core
holds and diagnostic placement rules still use individual checks.

The [CPU benchmark](development.md#testing-worker-scheduling) models six
workers with one runnable thread pinned to each guest core. Each idle
worker has work available. Times are median ns per decision over 15
pairs of runs in alternating order on the same CPU. Each run takes the
median of 11 passes of 20,000 decisions per row.

| Idle workers | Separate scans | Shared scan |
| ---: | ---: | ---: |
| 0 | 25 | 26 |
| 1 | 82 | 71 |
| 2 | 95 | 64 |
| 3 | 112 | 58 |
| 4 | 132 | 50 |
| 5 | 155 | 43 |

With at least one idle worker the shared scan was faster in every pair.
The test checks the wake mask and excludes actual thread wake-up, lock
acquisition and guest execution. The number of idle workers at each
scheduling decision in gameplay is unknown.

### Scanning waits after a yield

When an idle worker wakes a thread, it now records the instruction
count of that scan. The following readiness check can use the normal
5,000-instruction interval instead of immediately scanning again.
A zero scheduler slice still checks at every boundary. If a scan wakes
only one thread, its completion stays on the stack. Further completions
use a vector in scan order.

The [yield benchmark](development.md#timing-scheduler-yields) ran on
CPU 4 in twelve alternating pairs after two warmup pairs. Median cost
per call fell from 414.5 to 368.5 ns for the same thread and from 388.5
to 377 ns for alternating threads. Both cases improved in every pair.

A temporary profile timed nonpositive SleepThread requests that took
the machine lock over forest presents 3,800–4,600. Calls handled
locally without the lock are excluded. The original build resumed
the same thread 158,331 times and switched threads 247,267 times.
The revised build did so 157,667 and 251,942 times respectively.
Mean lock hold time fell from 2,426 to 2,252 ns for the same thread
and from 1,224 to 1,205 ns for handoffs. Total worker lock waits
grew from 6.56 to 6.85 s. FPS rose from 25.326 to 25.482 while guest
thread 85 ran 1.48 billion fewer instructions. These two profiled
runs do not establish a gameplay gain.

### Counting waiting children under the machine lock

When a worker parks or rechecks an empty queue, it can need the number
of waiting guest threads while it holds the machine lock. Walking all
the child records scales with the number of threads, including those
that have never started or that exited with a handle still open.

Each started child is either runnable or waiting. The scheduler now
tracks successful starts and terminations and subtracts the length
of the runnable index. Closing a running thread's handle does
not affect this count. A failed termination leaves the count intact.
The main thread still contributes separately.

The [count benchmark](development.md#timing-waiting-thread-counts)
ran three times on logical CPU 4 during a translation build. Values
are medians of the three process medians for 100,000 queries.

| Children | Full scan ms | From started and runnable counts ms |
| ---: | ---: | ---: |
| 8 | 2.123 | 0.106 |
| 64 | 18.469 | 0.106 |
| 128 | 38.467 | 0.108 |

This measures only the query, excluding work to change thread state,
contention and time spent waiting for the next runnable thread.

### Measuring machine lock contention

Parallel workers made about 3,400–3,600 trips through the scheduler
per frame on the two saved routes. The old timers discarded fractional
microseconds at each boundary and stopped before deciding which workers
to wake. The new [benchmark summary](development.md#repeatable-gameplay-benchmarks)
uses totals rounded once per reported field and includes worker selection
in hold time. This leaves the separate NVN timers unchanged.

We tried three limits on machine lock acquisition with one diagnostic
executable. Each failed attempt issued eight spin hints. After the last
attempt the worker blocked on the mutex. We kept 100 items per GPU
submission. Each row shows one run in order. Times are ms per measured
interval. Combined waits include overlapping waits across workers.

| Route | Attempts | Boundaries/frame | Held | Combined waits | Main wait | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 8 | 3442 | 6.213 | 8.224 | 0.741 | 35.978 | 36.684 |
| Forest | 32 | 3447 | 6.234 | 7.400 | 0.684 | 36.433 | 36.993 |
| Forest | 96 | 3526 | 6.334 | 7.108 | 0.646 | 35.573 | 37.346 |
| Room | 96 | 3559 | 6.278 | 7.290 | 0.545 | 36.452 | 32.044 |
| Room | 32 | 3557 | 6.339 | 7.732 | 0.593 | 35.901 | 32.722 |
| Room | 8 | 3598 | 6.312 | 8.633 | 0.666 | 35.218 | 33.064 |

Eight attempts increased wait time on both routes. At 96 attempts
both main thread waits fell but forest p95 and frame rate worsened.
We kept the limit at 32.

A second diagnostic kept the 32-attempt limit. We compared eight hints
after every failed attempt with one, two, four and then eight hints
for all later attempts. The forest ran the increasing delays first,
the room second. Columns run from fixed to increasing delays.

| Route | Combined waits ms/frame | Main wait ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Forest | 6.678 → 6.797 | 0.584 → 0.615 | 36.113 → 36.146 | 39.239 → 39.041 |
| Room | 7.688 → 7.424 | 0.582 → 0.568 | 36.160 → 35.828 | 32.436 → 32.524 |

The smaller initial delays had no consistent advantage. We retained
the fixed delay. Both diagnostic binaries reused compiler feedback,
each with 17 control-flow mismatch warnings. All six translated bundles
and the guest library matched. Compare settings within each binary.
There were no double dispatches, skipped GPU operations, stale
submissions or sync timeouts. Both checkpoint hashes matched.
All 12,000 intervals exceeded 16.67 ms.

On the first diagnostic at 32 attempts, 1,065,300 host boundaries
held the lock for 1.221 ms per forest frame. Just 4,441 NVN and HLE
host calls held it for another 1.098 ms per frame. Their mean holds
were 0.92 and 198 µs respectively. The latter timer includes waiting
for the NVN state while holding the machine lock.

### Changing the machine mutex and worker condition variables

After [testing short waits before sleep](#checking-for-work-before-sleeping)
we restored the condition variables and changed only the machine mutex
and its per-worker condition variables from `std::sync` to `parking_lot`.
Both versions tried the lock 32 times with eight pause hints per miss
before calling the blocking lock method. Worker selection, notification
masks and deadlines stayed the same.

The table compares `05f05b2a` → trial with 100 items per submission.
Both runners used feedback from both routes. The guest library and
six translated libraries matched by hash. The first trial-first
forest pair compiled a shader in 93 ms on the trial (37.225 → 36.204
FPS). We repeated that pair in the same order. The table uses only
warm runs. Held and combined wait times cover the machine lock at
guest boundaries in ms/frame. Individual workers can wait concurrently.

| Route | Trial ran | Held | Combined wait | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 5.788 → 5.762 | 6.985 → 7.090 | 35.742 → 36.046 | 44.758 → 42.373 |
| Forest | First | 5.683 → 5.654 | 6.906 → 6.868 | 36.915 → 36.296 | 36.242 → 40.190 |
| Room | First | 5.739 → 5.666 | 7.775 → 7.614 | 39.276 → 38.265 | 30.420 → 30.967 |
| Room | Second | 5.758 → 5.698 | 7.755 → 7.568 | 38.641 → 38.401 | 30.760 → 30.964 |

Time holding the lock fell by 0.026–0.073 ms/frame in all four
pairs. Both room runs lost FPS and increased p95 despite lower
combined waits. Forest results changed direction with run order.
We retained the standard library mutex and condition variables.
All 11,200 release intervals missed the 60 Hz budget. Both checkpoint
hashes matched. The two training and ten release runs reported zero
skipped GPU operations, stale submissions, sync timeouts and double
dispatches.

### Indexing scheduler timing counters by thread ID

Each machine boundary looks up one thread's timing counters before
and after scheduling. A trial indexed the first 128 IDs directly,
keeping a tree for larger IDs and parked workers. A private CPU test
replayed thread IDs in the order of the machine lock wait records
from the [60-present traces](#guest-work-between-presents). This
includes decoder reacquisitions. The test updated guest and wait time,
passed the table through a compiler barrier and updated hold time.
It compared the final totals for every thread after each pair.

On CPU 4, after two warmups, direct indexing won all 20 alternating
pairs per route. Median time per pair of lookups fell from 18.52 to
1.69 ns for the 220,523 forest records and from 17.38 to 1.64 ns for
the 216,164 room records. At 3,500 boundaries per frame that difference
amounts to about 0.06 ms in isolation.

A single Radeon executable used either 0 or 128 direct slots with
100 items per submission. The compiler reported 77 mismatches with
the reused host profile. The six translated bundles and guest library
matched. Each row shows tree → indexed. Lock times are ms/frame and
combined waits can overlap across workers.

| Route | Indexed ran | Lock held | Combined waits | Thread 85 wait | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest A | First | 5.921 → 6.094 | 6.879 → 7.171 | 2.296 → 2.440 | 36.243 → 35.404 | 36.848 → 39.819 |
| Room A | Second | 6.075 → 6.022 | 7.429 → 7.429 | 2.258 → 2.274 | 36.711 → 36.804 | 31.902 → 32.467 |
| Forest B | Second | 5.970 → 6.037 | 6.978 → 7.181 | 2.324 → 2.388 | 35.981 → 35.769 | 38.862 → 39.051 |
| Room B | First | 6.017 → 6.105 | 7.424 → 7.524 | 2.251 → 2.320 | 36.784 → 36.297 | 32.104 → 32.573 |

Thread 85 waited longer and p95 increased in all four pairs. We kept
the tree. No measured window compiled programs from SPIR-V. All 9,600
intervals exceeded 16.667 ms. There were no double dispatches, skipped
GPU operations, stale submissions or sync timeouts. Both saves retained
their original hashes.

In the same 60-present traces, thread 85's machine lock waits overlapped
checked decoder memory access by 1.027 ms/frame in the forest and
0.666 in the room. Physical unmaps accounted for another 0.716 and
0.540 ms/frame respectively. These intersections use microsecond spans
and include tracing overhead. They point to longer lock holders worth
investigating, without predicting how much time a change would save.

### Machine lock time by host call

We grouped machine-bound host calls by entry point in a temporary
diagnostic. The timer counts lock ownership through worker selection.
For streaming it includes guest memory access and excludes time spent
decoding outside the lock or waiting to reacquire it. The NVN wait is
the portion of the total spent acquiring the renderer lock.

| Route | Host calls ms/frame | Stream calls | Stream ms/frame | NVN wait ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest 3800–4600 | 1.102 | 2,163 | 1.023 | 0.046 | 35.772 | 39.077 |
| Room 4000–5600 | 1.211 | 4,785 | 1.156 | 0.021 | 35.627 | 33.282 |

Streaming accounted for 93–95% of this category. The decoder uses
shared guest memory routines, but its entry point depends on recognizing
a specific guest build. Other games need their own profile before
assuming the same bottleneck. Lock ownership can overlap useful work
on other cores, so the table cannot predict a frame time reduction.

The diagnostic reused compiler feedback with 173 control-flow mismatch
warnings. The guest library and six translated bundles matched the
control. Both checkpoint hashes passed. There were no double dispatches,
skipped GPU operations, stale submissions or sync timeouts. All 2,400
intervals exceeded the frame budget.

### Splitting large decoder writes

We tested smaller writes inside the same machine lock on CPU 4 using
the [expanded stream benchmark](development.md#timing-repeated-streaming-packets).
The trial checked the full destination first so a fault in a later
page could never leave a partial write. Each piece then went through
the ordinary checked write path. We shuffled all nine settings each
round, discarded two warmup rounds and took the median of twelve
process medians per setting.

| Maximum piece size | Median µs per three packets |
| --- | ---: |
| Original decoder output chunks | 282.7 |
| 512 KiB | 292.3 |
| 256 KiB | 310.6 |
| 128 KiB | 338.0 |
| 64 KiB | 386.4 |
| 32 KiB | 472.9 |
| 16 KiB | 627.8 |
| 8 KiB | 907.0 |
| 4 KiB | 1322.8 |

The original path won every round. We kept it. The synthetic test
reuses a resident destination on one core. It excludes guest scheduling
and scratch remapping, so its timings cannot replace gameplay profiles.

### Giving a blocked worker time between decoder accesses

The parallel decoder releases the machine lock after each checked
guest memory access. It can reacquire it while another worker is
still waking. In a private build we counted callers entering the
blocking lock path after spinning. After a decoder access lasting at
least 10 µs with blocked callers, the trial dropped the lock and
checked the count up to 64 times, with eight spin hints between
checks. A drop in the count ended the pause. This does not guarantee
which worker acquires the lock next.

Both settings used the same executable and counters. Its host profile
had 180 control-flow mismatches. The guest library and six translated
bundles matched the control. The table follows run order. Eligible
accesses met both conditions above. Wait measures guest thread 85's
machine lock wait in ms/frame. The host column measures lock ownership
for all machine-bound host calls in ms/frame, including decoder memory
accesses.

| Route | Pause | Eligible accesses | Wait | Host | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Off | 11,717 | 2.411 | 1.121 | 34.844 | 42.651 |
| Forest | On | 11,179 | 2.279 | 1.068 | 35.352 | 37.711 |
| Room | On | 23,946 | 2.107 | 1.066 | 36.799 | 31.898 |
| Room | Off | 22,693 | 1.870 | 0.822 | 36.874 | 31.781 |
| Forest | On | 10,718 | 1.968 | 0.780 | 35.642 | 37.495 |
| Forest | Off | 11,682 | 2.324 | 1.009 | 34.986 | 38.301 |
| Room | Off | 24,411 | 2.139 | 1.065 | 38.158 | 30.507 |
| Room | On | 22,963 | 2.105 | 1.038 | 36.756 | 31.965 |

Forest throughput rose in both pairs. Room throughput fell in both,
including a 1.402 FPS drop in the second pair. Host lock ownership
also varied substantially. We dropped the pause and the contention
counter. All 9,600 intervals exceeded budget. Both checkpoint hashes
matched. No run reported double dispatches, GPU skips, stale submissions
or sync timeouts.

### Separating decoder lock ownership from waiting

With `ECHORA_PROFILE_ZSTD=1` we now report the time that parallel
stream calls hold the machine lock for guest memory and the time
they wait to reacquire it. These reuse the worker's existing clock
readings. Waiting includes the final reacquisition before returning to
the guest. The initial boundary wait precedes the stream timer. Times
sum across calls, in ms/frame.

| Route | Calls | Stream elapsed | Held for memory | Wait | All host calls held | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 2,217 | 1.081 | 1.045 | 0.006 | 1.135 | 34.966 |
| Room | 4,704 | 1.109 | 1.074 | 0.004 | 1.139 | 36.096 |

Checked guest memory access accounted for about 97% of streaming
time on both routes. The wait column measures delays to the decoder.
It cannot tell how long other workers waited for the decoder. The
stream hook depends on recognizing the guest build. Other titles need
independent measurements.

The benchmark totals matched the raw profile buckets on both routes.
This diagnostic reused a host profile with 195 control-flow mismatches.
The guest library and six bundles matched the control. Both saves
passed their checksum checks. All 2,400 intervals exceeded 16.67 ms.
There were no double dispatches, skipped GPU operations, stale
submissions or sync timeouts.

### Copying large guest writes on x86-64

A startup sample included five completely zero 1 MiB decoder chunks.
In the room, a second diagnostic sampled 28 large chunks per 4,096
during streams with 620,000–903,000 input bytes. None of the 140
samples between the 4,000 and 5,600 progress messages contained even one
zero 4 KiB page. A typical 1 MiB checked write took about 80 µs.
Scanning these outputs for large zero runs would add work.

On the Ryzen 7 5800X3D we timed synthetic copies on logical CPU 4.
Using one 11,339,576-byte source in chunks up to 1 MiB, clearing
11,616,256 bytes before each pass, the standard copy took a median
231 µs on the host. An explicit 256-bit vector loop also took 231 µs.
`REP MOVSB` took 537 µs and raised the following clear from 140 to
426 µs. Each method ran in ten batches, with eight warmups and ten
measurements each. Mixing methods on successive passes can charge one
method for the cache state another leaves behind.

A separate test rotated through 189 pairs of 1 MiB buffers, exceeding
the 96 MiB last-level cache. Over 200 samples per method the standard
copy took a median 92.1 µs and `REP MOVSB` took 67.9 µs. We therefore
tested a private switch for guest backing writes of at least 128 KiB
on Linux. Both modes passed 42 size and alignment cases with guard
bytes and a fault across the mapping end. The executable and six
translated bundles matched across trials. The executable reused host
feedback with 195 control-flow mismatches.

The table follows run order. The lock column covers checked decoder
memory access. Physical unmap includes clearing retained scratch
pages. Both columns are ms/frame.

| Route | Copy | Lock | Physical unmap | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | REP | 0.833 | 0.704 | 35.438 | 38.147 |
| Forest | Standard | 0.698 | 0.633 | 34.873 | 38.364 |
| Room | Standard | 1.013 | 0.691 | 37.135 | 31.743 |
| Room | REP | 0.890 | 0.720 | 37.301 | 31.544 |
| Forest | Standard | 0.956 | 0.683 | 35.466 | 37.664 |
| Forest | REP | 0.844 | 0.697 | 35.175 | 38.636 |
| Room | REP | 0.871 | 0.712 | 37.634 | 30.936 |
| Room | Standard | 0.991 | 0.704 | 36.529 | 31.990 |

Room throughput rose in both pairs, but reversing order reversed the
forest result. Physical unmap took longer with REP in every pair.
We kept the standard copy. Both checkpoint hashes passed. All 9,600
intervals missed 16.67 ms and no run reported GPU skips, stale
submissions, double dispatches or sync timeouts.

### Selecting waiters for SignalToAddress

We tested keeping a lone waiter on the stack. When several threads
waited and the signal requested one, a single pass selected the best
effective priority and then the earliest arrival. The trial still
counted the full queue for signals that modify the addressed word.
For larger wakes it sorted by priority and arrival order. Tests covered
zero, one and multiple waiters, ties, limited wakes and neighboring
addresses.

A private switch selected either implementation in one executable with
208 control-flow mismatches against its compiler profile. Times include
the timer overhead. Selection covers the address lookup and ordering.
The lock column covers the entire scheduler boundary including selection.

| Route | Selector | Signals | Lone waiter | Selection µs/frame | Lock µs/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Trial | 341,462 | 326,983 | 71.82 | 679.15 | 34.496 | 44.943 |
| Forest | Original | 341,749 | 327,016 | 76.75 | 692.16 | 35.163 | 38.598 |
| Room | Original | 691,029 | 660,703 | 74.65 | 691.12 | 36.885 | 31.776 |
| Room | Trial | 690,235 | 659,776 | 69.14 | 686.26 | 36.329 | 32.461 |

Only two signals had multiple waiters across all four runs. Neither
requested a single wake. Selection saved about 5 µs per frame while
both routes ran slower in these pairs. We kept the original selector.
The guest library and six translated bundles matched the control.
Both checkpoint hashes passed. All 4,800 intervals exceeded 16.67 ms
with no skipped GPU operations, stale submissions, double dispatches
or sync timeouts.

### Selecting the next runnable thread

We tried the existing `ECHORA_NO_TIMESLICE=1` diagnostic, which can
keep the current thread when another candidate has equal priority.
We enabled `ECHORA_PROFILE_CORE_QUERY=1` in both modes. The table
counts thread 85's processor queries and subsequent handoffs, including
the subset where no preemption request was pending.

| Route | Time slicing | Queries | Handoffs | Without request | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Room | Diagnostic | 784,226 | 35,830 | 17,403 | 36.144 | 32.296 |
| Room | Normal | 777,302 | 34,018 | 16,032 | 36.743 | 31.902 |
| Forest | Normal | 363,568 | 31,202 | 17,925 | 35.339 | 37.822 |
| Forest | Diagnostic | 367,040 | 33,096 | 19,592 | 34.942 | 37.663 |

We kept normal time slicing. The diagnostic lost average FPS on
both routes and still handed off thousands of times without a request.
The runs used the [descriptor registration trial](#skipping-unrelated-descriptor-registrations)
with its filter enabled, 100 items per submission and 180 control-flow
mismatches against reused compiler feedback. All 4,800 intervals missed
the 60 Hz budget. Both checkpoint hashes passed, with no double dispatches,
skipped GPU operations, stale submissions or sync timeouts.

The scheduler now computes the worker's guest core mask once for the
candidate scan. When exactly one core is assigned and no guest holds
a core with dispatch disabled, it can rank eligible threads directly.
Folded cores, holds and placement overrides that merge scheduling groups
still use the general selection logic. Both paths rank by priority,
spin backoff and round-robin thread ID. Processor queries still reach
the scheduler.

We ran the [selection benchmark](development.md#testing-worker-scheduling)
on CPU 4. For each of 16 alternating pairs after two warmup pairs, each
process took the median of 11 batches of 50,000 decisions. Values below
are median nanoseconds per decision. The waiting thread can run on
core zero (mask 1), core one (2) or any application core (63).
With one worker both cores belong to the same worker.

| Workers | Mask | Previous ns | New ns | Faster pairs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 89.98 | 84.96 | 16/16 |
| 1 | 2 | 89.31 | 87.58 | 15/16 |
| 1 | 63 | 89.94 | 84.77 | 16/16 |
| 3 | 1 | 89.25 | 85.40 | 16/16 |
| 3 | 2 | 81.09 | 77.77 | 16/16 |
| 3 | 63 | 89.19 | 85.40 | 16/16 |
| 6 | 1 | 88.58 | 62.82 | 16/16 |
| 6 | 2 | 82.88 | 55.55 | 16/16 |
| 6 | 63 | 88.41 | 62.66 | 16/16 |

The regression compares the direct and grouped paths on six workers
with 64 masks, three priorities, three previous threads, four exclusions
and two backoff states (27,648 decisions). Wakeup tests also passed
with one-core, any-core, split-thread and remapped placement.

For gameplay both modes used the same private executable and reused
the worker mask. Only the direct path was switched on and off. We
kept normal time slicing, processor query profiling and 100 items per
submission. The lock column gives mean machine lock ownership per
thread 85 processor query, including scheduling.

| Route | Selector | Queries | Lock ns/query | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Grouped | 374,480 | 583.34 | 35.044 | 39.595 |
| Forest | Direct | 361,584 | 543.97 | 34.940 | 38.251 |
| Room | Direct | 778,578 | 471.55 | 36.117 | 32.662 |
| Room | Grouped | 781,257 | 502.18 | 36.093 | 32.302 |

The direct path shortened average lock ownership per query by 6–7%
in both routes. The FPS differences were small and opposite in sign.
The compiler reported 186 control-flow mismatches with reused profile
data. All six translated bundles and the guest library matched the
control. Both checkpoint hashes passed. All 4,800 intervals exceeded
16.67 ms. We saw zero double dispatches, skipped GPU operations,
stale submissions or sync timeouts. The installed runner is unchanged.

### Scanning runnable children in ID order

The scheduler now keeps the runnable children's IDs, affinity masks
and effective priorities in a sorted vector. Scans read consecutive
entries under the machine lock. A start, wake or block can shift up to
127 entries at the current child limit. The full thread records stay
in their original tree. For a worker serving one guest core without
holds, we rank the main thread separately before scanning the slice.
Both use the same eligibility and ranking rules as before.

Changing just the container slowed six-worker selection by about 1 ns.
Separating the main thread from the loop made the larger difference.
We ran the [worker benchmarks](development.md#testing-worker-scheduling)
on CPU 4 in 16 alternating pairs after two warmup pairs. Times are
median ns per decision or yield. Selection masks 1, 2 and 63 allow
the waiting child on core zero, core one or all application cores.

| Operation | Original | Revised | Faster pairs |
| --- | ---: | ---: | ---: |
| Select, six workers, mask 1 | 61.30 | 25.96 | 16/16 |
| Select, six workers, mask 2 | 54.60 | 21.37 | 16/16 |
| Select, six workers, mask 63 | 61.16 | 25.95 | 16/16 |
| Preemption, mask 63, clear flags each pass | 56 | 49 | 16/16 |
| Schedule with three parked workers | 41 | 35 | 16/16 |
| Yield and resume the same thread | 378.5 | 384 | 1/16 |
| Yield to another thread | 399 | 362 | 16/16 |

The capacity test checks the index against all 128 child records
through reverse starts, alternating blocks, affinity and priority
updates and reverse wakes. The direct and grouped selection comparison
also passed. We trained the host on both routes without profile
warnings and compared against ab6b9158 with adaptive submissions.
The second pair on each route reverses the order. Lock times are
ms/frame across the machine and for guest thread 85 respectively.

| Route and pair | Machine lock held | Thread 85 wait | FPS | p95 frame ms |
| --- | ---: | ---: | ---: | ---: |
| Forest 1 | 5.801 → 5.579 | 2.399 → 2.287 | 36.625 → 37.718 | 37.312 → 35.877 |
| Forest 2 | 5.696 → 5.572 | 2.342 → 2.298 | 36.994 → 36.903 | 38.297 → 38.245 |
| Room 1 | 5.696 → 5.472 | 2.199 → 2.072 | 38.957 → 39.060 | 30.306 → 30.365 |
| Room 2 | 5.172 → 5.401 | 1.790 → 2.050 | 39.250 → 39.255 | 29.775 → 29.886 |

We kept the faster selection and worker scans. Lock ownership fell in
three pairs but rose in the last room pair, and the first forest FPS
gain did not repeat. Both room p95 times rose slightly. All 9,600
intervals exceeded 16.67 ms. The eight runs had no double dispatches,
skipped GPU operations, stale submissions, sync timeouts or SPIR-V
builds. Both checkpoint hashes and all seven guest and translated
library hashes matched. The installed runner stayed unchanged.

### Selecting workers for preemption

An ordinary forest run with [host feedback](#host-feedback-after-queue-changes)
counted 1,465,751 preemptions by the end of the route. A separate
timeline over presents 4,170–4,230 showed thread 85 waiting 2.94 ms
per frame for the machine lock. The run included 409,372 processor
queries on that thread in the profiling window. Of 18,462 queries
that changed threads, 9,094 did so without a preemption request.
The processor queries still go through the scheduler.

The scheduler has already computed which guest cores have a waiting
thread. With one worker per core it now checks the running priority
only on those workers. When all other workers are parked it proceeds
straight to wakeups. Folded and remapped workers still consider each
core they serve. The machine lock protects the request flag from
other writers, so a pending request needs no further atomic stores.
The initial request still sets the flag before clearing the block limit.

We ran the [worker scheduling tests](development.md#testing-worker-scheduling)
on one logical CPU, alternating order for 20 pairs after two warmup
pairs. The table shows median nanoseconds per decision with all six
workers busy. One additional runnable thread has priority 28. Worker 1
has equal priority and workers 2–5 have priority 40. Worker 0 makes the
decision. The fresh case includes clearing the flags before each check.

| Eligible guest cores | Earlier pending | Revised pending | Earlier fresh | Revised fresh |
| --- | ---: | ---: | ---: | ---: |
| 2 | 72 | 36 | 74 | 39 |
| 3–5 | 74 | 44 | 77 | 49 |
| 0–5 | 76 | 50 | 79 | 56 |

Each busy case improved in all 20 pairs. The separate wakeup benchmark
took 25 ns with no idle workers in both builds. With one through five
idle workers it fell from 70, 64, 57, 51 and 43 ns to 37, 39, 40, 42
and 40 ns respectively. These tests exclude acquiring the machine lock,
waking host threads and actually running the game.

We trained the revised host on a separate forest run and used the
same seven translated libraries as the earlier host feedback runs.
The table covers the normal benchmark windows with profiling off.
Worker waits are summed across workers and overlap other work.

| Route | FPS | p95 ms | Worker lock waits s | Pool waits s | Replay ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Room | 25.653 | 47.183 | 16.062 | 7.602 | 15.745 |
| Forest | 24.197 | 58.505 | 8.023 | 6.656 | 22.913 |

Room worker waits fell from 16.726–17.878 s while pool waits rose
from 6.396–6.466 s. Forest worker waits rose from 7.520–7.623 s.
The room fell slightly below the earlier range and the forest stayed
inside it. The host profiles also differed. This does not establish
a gameplay speedup. All 2,400 intervals exceeded 16.67 ms, with no
skipped operations, stale submissions or sync timeouts. Both source
checkpoints kept their checksums.

### Parallel buffer registration

Temporary counters on the forest route recorded 44,360,744 NVN calls
on the recorder path. Those included 1,632,596 buffer initializations,
1,611,498 finalizations and 1,999,592 buffer address queries. We removed
the counters before timing the changes.

An experiment had buffer calls hold the registry read lock and lock one of 16 maps by
buffer address. The registry write lock used by pool removal excludes
those calls. A pool's atomic count combines updates from different maps.
Two workers trying to initialize the same address still serialize on
the same map. The trial also kept the device entry in place
when resetting a builder and dropped all other properties. The test checks that a reset removes
storage without changing the range of an already initialized buffer.

In a first [buffer benchmark](development.md#timing-concurrent-buffer-calls),
splitting the locks reduced time per iteration from 591 to 247.5 ns with
six workers but increased it from 344.5 to 362 ns with one. We repeated
the comparison with both the lock and builder changes. We allowed
CPUs 1–6, alternated order, discarded two warmup pairs and took the
median of twelve more pairs.

| Workers | Original ns/iteration | Both changes ns/iteration | Faster pairs |
| ---: | ---: | ---: | ---: |
| 1 | 342 | 328.5 | 12/12 |
| 3 | 461 | 246 | 12/12 |
| 6 | 591 | 250.5 | 12/12 |

These numbers measure aggregate throughput under continuous buffer
traffic. Guest threads also execute translated code between calls.

Both gameplay builds used compiler feedback from the forest route.
The revised build also counted time spent outside the replay lock
waiting for inputs. Results are in run order.

| Route | Build | FPS | p95 ms | Guest thread 85 ms/frame | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Revised | 24.476 | 60.293 | 24.417 | 23.528 |
| Forest | Previous | 25.333 | 55.267 | 22.726 | 22.475 |
| Room | Previous | 25.794 | 46.688 | 22.338 | 15.222 |
| Room | Revised | 26.374 | 43.124 | 21.878 | 15.171 |
| Forest | Previous | 25.114 | 56.507 | 23.174 | 22.649 |
| Forest | Revised | 25.110 | 59.544 | 23.430 | 23.347 |

The room improved in one pair. The forest lost throughput in the first
pair and tied on repeat. Both forest p95 results favored the previous
build. Thread 85 executed 37.87 and 35.63 billion instructions on the
revised forest runs versus 31.47 and 32.46 billion previously. The
isolated speedup did not carry consistently into gameplay. All 6,400
intervals exceeded 16.67 ms. No run reported GPU skips, stale
submissions or sync timeouts. Both checkpoints retained their checksums.

### Short command buffer recordings

The [forest recorder trace](#parallel-buffer-registration) counted
380,494 calls each to initialize, begin, end and finalize a command
buffer on thread 85. Each command buffer now owns its active recording
under its existing mutex. A cached buffer can record again after a new
begin. Finalizing clears its recording before its address can be reused.
This removes the separate recording map and its lock from management
calls. Callback arguments live in two fixed slots. When a list contains
a single command without captured storage or a state snapshot, replacing
it drops the old reference locally. A submission retaining that list
continues to own its original commands.

We ran the [short recording benchmark](development.md#timing-short-command-buffer-recordings)
with one producer, alternating build order for twelve pairs after two
warmup pairs. The earlier build included parallel buffer registration.
With CPU 4 alone, moving the recording into the buffer reduced median
time per script from 1,991 to 1,924.5 ns in one series. The table
compares all three changes together with the earlier build. Restricting
the cleanup thread to the producer's CPU amplified the difference.

| CPUs allowed | Previous ns/script | Revised ns/script | Faster pairs |
| --- | ---: | ---: | ---: |
| 4 | 2,001 | 498 | 12/12 |
| 1–6 | 1,374.5 | 508.5 | 12/12 |

We collected fresh compiler feedback for two builds. Both ran the
forest and room checks. The first included the experimental registry
and builder changes, while the second used the original registry and
builder. Both included the new recording path and input wait timer.

| Route | Registry | FPS | p95 ms | Replay ms/frame | CPU waits before uniform updates |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Split | 23.910 | 67.068 | 25.717 | 322 in 1.383 s |
| Room | Split | 25.713 | 46.470 | 15.009 | 0 |
| Forest | Original | 25.307 | 56.770 | 23.005 | 0 |
| Room | Original | 26.102 | 46.172 | 15.021 | 0 |

All four runs missed the budget on every frame with zero skipped GPU
operations, stale submissions and sync timeouts. Both checkpoint
checksums matched. The forest controls before these trials reached
25.114–25.333 FPS. Separate training runs and variable guest workloads
prevent attributing the difference to lock placement alone. We kept
the simpler recording path, the buffer benchmark and its tests, and
restored the original registry and builder logic.

### Recording register arguments directly

The worker classifies ten commands when it caches their entry points.
Single texture, uniform, storage and vertex buffer bindings, program
bindings, scissors and four direct draw forms only need registers.
The worker still copies all eight scalar and eight vector arguments,
takes the buffer lock, runs the call watch and charges the same command
memory. Record logging retains the full path. Array binds, state
snapshots, nested lists and unrecognized calls keep the usual capture
checks.

On CPU 4 we alternated twelve pairs after two warmup pairs. Median
time in the [register benchmark](development.md#timing-register-command-recording)
fell from 3.065 to 1.905 ms for 65,536 commands. The short recording
script above fell from 497.5 to 475.5 ns. Both improved in every pair.
The first test uses only commands eligible for the shorter path.

One executable with a temporary switch ran the Radeon presets in
opposite orders. The forest control waited 1.099 s for queued reads
before 255 uniform updates. The other three trials had no such waits.

| Route | Recording | FPS | p95 ms | Thread 85 instructions (billions) |
| --- | --- | ---: | ---: | ---: |
| Forest | Full | 24.668 | 64.097 | 38.04 |
| Forest | Registers | 25.400 | 56.543 | 35.23 |
| Room | Registers | 25.679 | 46.429 | 70.89 |
| Room | Full | 25.599 | 46.808 | 67.12 |

Excluding the first hundred forest intervals, FPS went from 26.893
to 27.110. The variation in waits and guest work prevents isolating
the effect of recording alone. All 4,800 intervals exceeded 16.67 ms
and the reports showed no skipped GPU work, stale lists or sync timeouts.
The source checkpoint hashes matched after the four trials.

### Separate physical cores for guest workers

On the Ryzen 7 5800X3D, the six workers previously shared a mask of
14 logical CPUs. The replay thread kept CPUs 7 and 15. Restricting each
worker to one pair of hardware threads on the same physical core after
present 3,300 gave 22.505 FPS in a first room run. Its control reached
20.902 FPS but spent unusually long waiting for CPU time. We repeated
the comparison from startup using the same new binary for both settings.

| Run in order | FPS | p50 ms | p95 ms | p99 ms | Worker migrations | Worker CPU s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 21.259 | 47.270 | 54.789 | 62.129 | 11,880 | 261.57 |
| Separate | 22.094 | 45.168 | 52.325 | 59.158 | 1,214 | 243.50 |
| Separate | 21.937 | 45.689 | 51.796 | 58.865 | 1,246 | 244.04 |
| Shared | 21.234 | 47.121 | 55.290 | 62.800 | 12,061 | 265.23 |

Mean frame rate rose from 21.25 to 22.02 FPS (+3.6%) on this route.
Both pairs improved the median and the 95th and 99th percentiles. The
longest interval in the second pair was worse with separate cores
(80.50 versus 74.84 ms). All four runs passed the room checks. Every
one of the 6,400 measured intervals exceeded the 60 Hz budget.

Frame times cover presents 4,000–5,600. We sampled Linux thread
`sched` and `schedstat` counters every half second, summing changes
in migrations and CPU time across the six workers from the first sample
tagged 4,000 to the last tagged 5,500. The progress log updates every
100 presents. These approximate windows exclude the GPU replay thread.
Migration between the two hardware threads on one core still counts.
The separate masks were 1/9, 2/10, 3/11, 4/12, 5/13 and 6/14. Replay
kept its original pair and the audio and archive threads retained
access to all 14 other CPUs.

Reproduce the shared runs with `ECHORA_WORKER_CORES=0` and the separate
runs with the default settings on a qualifying host. All four used
`scripts/benchmark.sh --room` and runner SHA-256
`1fe063420d6072e4e93356d0553f9783657797eddbcebb44f1f320ed53c91996`.

The earliest uncaptured starting room run averaged 20.834 FPS. The
two separate-core runs averaged 22.0155 FPS, a difference of 1.18 FPS
(5.7%). The earlier build skipped 21 draws and used a larger command
budget. Only the four runs above isolate the worker placement change.
These results cover the starting room after the cutscene and say
nothing about performance on the longer route through the village.

#### Opening forest cross-check

Two fresh starts used the same executable, the default opening keys
and one capture each at present 10,450. Both showed the opening forest,
but the camera positions differed. The fixed window from 10,500 to
11,100 averaged 27.253 FPS with the shared mask and 28.611 FPS on
separate cores. The transition had occurred about 242 presents later
on the second run.

For an approximate alignment we searched from present 9,700 for the
first 50 consecutive intervals longer than 20 ms. The first such
interval ended at 9,976 and 10,218 respectively. We compared 350
intervals starting 524 presents after each estimate. That keeps both
captures outside the windows.

| Worker placement | Presents | FPS | p95 ms | p99 ms |
| --- | --- | ---: | ---: | ---: |
| Shared | 10,500–10,850 | 27.339 | 42.659 | 47.018 |
| Separate | 10,742–11,092 | 28.515 | 39.565 | 42.477 |

Both reports had zero recorded GPU skips, stale submissions and sync
timeouts. All 700 aligned intervals exceeded 16.67 ms. This single pair
is a preliminary check. Timing alone cannot establish identical camera
motion. The scene occurs before the player gains control and differs
from the longer playable forest route.

### Compute writes in the starting room

In one trace, 21 direct dispatches used 13 compute programs in a single
submission. A register offset could make a small dispatch appear to
write over 4 GiB. That range included unrelated uniform buffers, so the
CPU waited for the GPU before reading them.

The shader analysis now follows forward branches and keeps only register
values shared by all incoming paths. It uses the dispatch dimensions to
bound writes. Unknown addresses, loops and arithmetic overflow retain
the conservative fallback. Texture handle evaluation also tracks only
the constant banks reachable from a handle, including both sides of a
selection. A simulator test checks the writes on both branch paths.

| Starting room run | FPS | p95 ms | p99 ms | Deferred uniform reads |
| --- | ---: | ---: | ---: | ---: |
| Separate cores, first | 22.094 | 52.325 | 59.158 | 5,139 |
| Separate cores, second | 21.937 | 51.796 | 58.865 | 5,209 |
| Handle dependencies only | 22.025 | 52.148 | 57.742 | 5,112 |
| Both changes, first | 23.138 | 49.454 | 55.522 | 1,817 |
| Both changes, second | 22.864 | 49.684 | 56.344 | 1,817 |

The last two runs averaged 23.00 FPS, up 0.99 FPS from the earlier
separate-core pair. These runs used the same translated game libraries
and the same private save. The handle-only run and first combined run
captured present 3,700 before timing presents 4,000–5,600. Both captures
showed the same room and character position. The two combined runs
reported no skipped GPU work, stale submissions or sync timeouts.
All 3,200 measured intervals missed the 60 Hz budget. Runner SHA-256
`9455c875e05183b5a7994b4ba54f6c934e811374fbcbaed056f4d12f56a7b0e0`.

### Kokiri Forest ladder after the autosave

The [outdoor preset](development.md#repeatable-gameplay-benchmarks)
starts from a private copy of the autosave created after opening the
door and watching the Kokiri Forest introduction. In a capture run the
door opened by present 4,200, the title appeared at 4,800 and the game
was still showing the introduction at 5,300. A longer run showed the
HUD and saving indicator at 6,300. Slot 01 appeared alongside slot 00.
Reloading showed the deck at 3,500, Link on the ladder at 3,900 and
the deck again at 4,200 and 4,600.

We timed four headless reloads without captures on the 5800X3D and
RX 9070 XT at 1280 × 720. All used the same six translated libraries,
checkpoint and worker placement. The previous runner was `2c6efd7`
and the current one was `72cc3aa`. Their hashes are recorded in the
room tests above. Each row covers presents 3,800–4,600.

| Runner in order | FPS | p50 ms | p95 ms | p99 ms | Worst ms | Deferred uniform reads |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 21.619 | 44.070 | 65.213 | 74.484 | 108.980 | 746 |
| Previous | 20.699 | 45.730 | 68.543 | 95.826 | 333.554 | 1,974 |
| Previous | 20.673 | 45.755 | 70.719 | 86.973 | 118.955 | 1,858 |
| Current | 21.289 | 44.094 | 71.989 | 89.697 | 103.956 | 729 |

Mean throughput rose from 20.69 to 21.45 FPS (+3.7%). Deferred reads
fell by 61.5%. Both pairs improved the median. The second pair regressed
at p95 and p99. All four runs reported zero skipped GPU operations,
stale submissions and sync timeouts. All 3,200 intervals missed 60 Hz.

In the two current runs the first 100 intervals averaged 15.48 and
13.86 FPS. The remaining 700 reached 22.92 and 23.05 FPS. The worst
interval ended at present 3,885 in three runs and 3,892 in the fourth.
Draw counts varied from 1.10 to 1.12 million per run. This short route
includes time standing still. The [older windowed forest tests](limitations.md#direct-launch-on-wayland)
used a different save, display settings and audio.

#### Ladder approach trace

On a separate current run, set `ECHORA_GPU_TIME=1`,
`ECHORA_TIMELINE=work/ladder-spans`, `ECHORA_TIMELINE_FROM=3850`
and `ECHORA_TIMELINE_PRESENTS=70` with the forest preset. The following
times are milliseconds per interval, clipping spans to each window.
The worker and replay spans overlap. The observer wait is inside the
pool finalization call. The trace ends before writing the file, so
the table excludes the cost of writing it.

| Presents | Frame | Thread 85 guest | Replay | Thread 6 replay observer | Replay input wait |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,850–3,875 | 72.00 | 49.82 | 43.47 | 30.87 | 0.41 |
| 3,885–3,886 | 122.87 | 78.47 | 88.30 | 71.34 | 0.45 |
| 3,900–3,920 | 50.16 | 29.96 | 33.10 | 10.35 | 0.33 |

Input waits explain little of this slowdown. Across the entire 800
intervals, texture binding took 4.07 seconds with 4,752,947 cache hits
and 531,920 misses. The runtime checked texture contents 460,785 times.
These totals include diagnostic overhead and do not isolate the cause
of the slowest frame.

### Reusing texture layouts during replay

A separate ladder run with `ECHORA_HOST_PROFILE` recorded 56,379
samples in the timed window. Guest thread 85 accounted for 15,161.
Two translated functions together accounted for 21.1% of that thread's
samples. On the replay thread, texture sampling alone accounted for
4.05% of 7,679 samples. The [draw timings](#ladder-approach-trace)
also showed substantial time in texture binding.

A storage query used to cache the byte count alone. Checking an upload
then repeated the row pitch, block shape and mip size calculations.
Echora now keeps the row pitch and layer layout alongside the size.
Reusing a texture address clears the cached layout. The upload computes
a separate layout if its layer count differs, for example when rounding
a cube to complete faces. Pool mappings, flushes and uncached writes
still require live checks.

A local optimized Rust harness cycled through 1,024 builders in steps
of 31. It used 256 × 256 RGBA8 textures, every fourth with a 1,024-byte
pitch. Across 15 passes of 100,000 calls, the median cost of calculating
the layout was 94–95 ns for one level and 119 ns for eight. Reading a
warm entry and checking the generation and layer count took about 3 ns
in both cases. This measures the isolated lookup with warm data. It
excludes texture sampling, cold entries and the rest of the draw.

| Ladder run in order | FPS | p95 ms | Draws | µs per draw | Deferred uniform reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cached layout | 21.270 | 67.488 | 1,101,202 | 12.439 | 811 |
| Previous | 20.129 | 66.289 | 1,103,283 | 13.266 | 1,206 |
| Cached layout | 21.612 | 67.566 | 1,103,369 | 12.356 | 692 |

Divide `stat: draw microseconds` by `stat: draws` for each run. The
first run captured present 3,500 before timing. All three used the same
translated libraries and checkpoint and passed the replay checks.
The intervening control had unusually many deferred reads. The two
earlier runs of that same control averaged 21.45 FPS and measured
12.831 and 12.515 µs per draw. The cached runs averaged 21.44 FPS.
This establishes a cheaper layout lookup with no demonstrated overall
FPS gain. The cached runner SHA-256 was
`8236d625cdf7ebd2ba4598cd9275e024519cc5a23d7435937727d44aa54b0933`.

### Byte comparisons with separate sign branches

Two adjacent dispatch windows accounted for 7.84% and 6.63% of thread
85's samples in the earlier forest profile. They include a comparison
that chooses a sign with a branch and copies it on a mismatch. The
[window emitter](codegen-speed.md#byte-comparisons-with-separate-sign-branches)
now recognizes seven such sequences in four translated regions.

The synthetic test ran 524,288 calls per input class at optimization
level 1 on one logical CPU. We alternated build order, discarded two
warm-up pairs and kept ten pairs. Every pair matched on instruction
counts and checksums. During this test a game process was loading.

| Input | Previous ns/call | Word comparison ns/call |
| --- | ---: | ---: |
| Fixed | 254.1 | 97.5 |
| Mixed | 247.9 | 94.7 |
| Equal | 298.5 | 98.7 |
| Early mismatch | 192.1 | 90.3 |
| Matching terminator | 199.2 | 92.9 |

The following forest runs used four texture sets and differed in just
the four rebuilt guest regions. The time and instruction counts refer
to guest thread 85. Replay runs concurrently.

| Build | FPS | p95 ms | Guest ms/frame | Billion instructions | Instructions/µs | Replay ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Word comparison | 22.229 | 63.450 | 27.231 | 43.09 | 1,978 | 27.741 |
| Previous | 22.430 | 65.655 | 27.139 | 38.15 | 1,757 | 28.312 |

The first two runs placed 204 and 226 MiB of code on huge pages.
Neither compiled any programs from SPIR-V. The higher guest throughput
came with more guest work. For example, weighted samples at 0x71005afc70
rose from 55,904 to 66,688. That address belongs to one of the
[other comparison loops](#why-the-starting-room-instruction-count-varies).
The sample counts measure guest boundaries and cannot establish time
spent in the loop. These runs show no clear gameplay speedup.

The room preset with the new comparison averaged 23.905 FPS over
1,600 intervals with a 48.108 ms p95. Thread 85 averaged 24.45 ms
and replay 18.64 ms per frame. All intervals on both routes exceeded
16.67 ms. All three runs reported zero skipped GPU operations, stale
submissions and sync timeouts. Both save checksums matched.

In a later host profile the two dispatch windows accounted for 4.37%
and 3.39% of thread 85's samples. Profiling disables huge text pages
and compilation overlapped the end of that run. We exclude it from
frame time comparisons.

### Reusing texture storage within one sample

Checking a sampled texture for pending writes already resolves its
physical ranges. An upload can now borrow those ranges until the end
of the same call. Resolving writes can change the contents but leaves
the mappings intact. When the upload rounds the layer count and needs
a different byte count it still resolves its own ranges.

The software Vulkan test
`sampling_resolves_virtual_storage_once_and_rechecks_different_sizes`
counts a single lookup for an upload fully covered by one virtual
mapping. Passing a shorter range forces another lookup. The tests
for partial virtual mappings and changes to uncached memory also passed.

The forest preset reached 21.655 FPS with a 67.770 ms p95 and replay
time of 28.91 ms per frame. It compiled one program in 111 ms and
spent 688 ms waiting before uniform updates. The counter for lookups
covered by one virtual mapping was 138,029 against 137,317 before.
It counts all such lookups, including ones unrelated to uploads.
This run shows no overall improvement. All 800 intervals exceeded
16.67 ms and the benchmark reported no skipped GPU operations, stale
submissions or sync timeouts.

### Checking both page offsets

The two most sampled translated functions on guest thread 85 in the forest
capture accounted for 11.82% and 8.82% of that thread's samples. Both
contain eight-byte comparisons. Those shares include the rest of each
function.

We tried adding seven to each page offset and testing the combined high
bits in place of two independent bounds checks. We compiled the synthetic
test at optimization level 1 with debug assertions and overflow checks off,
alternated order on one CPU and discarded two warm-up pairs. Over 20 pairs
the median time reduction was 2.05% for matching terminators but only 0.32%
for early mismatches and 0.08% for equal keys. Fixed and rotating mixed
inputs took 0.16% and 0.22% longer respectively. Instruction totals and
result checksums matched the interpreter. We kept the existing checks.
These timings measure translated calls in isolation.

### Three-byte comparisons

A survey of the cached game translation found nine plain three-pair
comparisons still using byte loads. This is a count of generated sites.
The forest samples for the two heavily used eight-byte functions do
not tell us how often the shorter sequences run.

On x86-64 the plain three-byte path can now read a word from each page
and ignore the spare byte. Either address in the last three bytes of a
page keeps the scalar path. The interpreter test covers both emitters,
mismatches in each lane, instruction budgets, host checks and the page
edge. It also checks that two matching triples with different fourth
bytes take the equal path.

We timed the [synthetic calls](development.md#timing-byte-comparisons)
at optimization level 1 with debug assertions and overflow checks off.
After two warm-up pairs, 20 pairs alternated build order on CPU 4.
Each process checked the instruction totals and result digest against
the interpreter. Median nanoseconds per translated call follow.

| Inputs | Scalar | Word |
| --- | ---: | ---: |
| Fixed left address | 34.35 | 28.98 |
| Rotating addresses | 34.34 | 28.92 |
| Equal | 33.76 | 28.69 |
| Early mismatch | 34.83 | 29.56 |

An exploratory layout that also contained a five-byte fixture gave
only 0.8–1.6% median paired savings on the three-byte rows. The final
fixture gave 14.9–15.7%. Code layout and the surrounding dispatch
affect these timings. Neither measures gameplay. The five-byte variant
showed no consistent gain. Two SSE2 variants for eight-byte comparisons
were slower across all input groups, so those paths remain unchanged.

### Selecting the last byte of an equal word

We tested a change to the [short-circuit comparison](codegen-speed.md#short-circuit-byte-comparisons)
used by both heavily sampled functions on thread 85. When comparing
four or eight bytes, setting one bit in the last byte of the exit mask
always selects the first mismatch, a tested terminator or the final
pair. This removes the explicit branch for a completely equal word.
Only five of 1,111 regions changed, at nine sites. The generated code
passed the interpreter checks for flags, instruction budgets and page
boundaries. In an isolated eight-byte test the change helped mostly
unequal inputs and cost time when most words matched.

The forest preset measured presents 3,800–4,600. The original rows
before the change are the cached layout runs above. Guest counts and
times refer to thread 85. Slot time includes the work needed to finish
and reuse the oldest submission slot.

| Run | FPS | Guest instructions (billions) | Guest seconds | Instructions/µs | Slot seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 21.270 | 40.77 | 22.852 | 1,784 | 0.303 |
| Original | 21.612 | 39.01 | 22.188 | 1,758 | 0.260 |
| Last byte marked | 21.559 | 37.73 | 22.317 | 1,690 | 0.264 |
| Last byte marked | 21.579 | 40.89 | 22.648 | 1,805 | 0.253 |
| Original restored | 19.807 | 46.10 | 25.144 | 1,834 | 1.803 |
| Original restored | 21.105 | 41.08 | 23.022 | 1,784 | 0.326 |

All runs passed the replay checks. Draw counts stayed between 1.098
and 1.120 million. The two restored runs recorded 14.57 and 14.19 FPS
on approach, then 20.88 and 22.68 FPS over the remaining 700 frames.
The first had a higher instruction count and spent an extra 1.48 seconds
reusing submission slots. The experiment showed no consistent
gain in guest throughput, so we kept the original emitter. All six
translated libraries and the shared guest library matched their initial
hashes after restoration. The rebuilt runner's executable section
matched too, though its full file hash changed.

### Looking up packed GPU buffers

The forest profile attributed 1.26% of replay samples to
`Renderer::import_file`. It searches the packed groups before checking
individual buffers. Each group now stores its lowest file offset and
highest end so unrelated requests can skip the group's binary search.
An earlier range can extend beyond the last. Overlapping ranges and
holes inside those bounds still use the original search order.

An isolated release build ran 200,000 lookups of 64 bytes each. Each
group held 64 half-MiB ranges spaced 1 MiB apart. The requests were
distributed across the full file, including gaps. Both versions gave
the same sum of offsets.

| Groups | Original ns/lookup | With bounds ns/lookup |
| ---: | ---: | ---: |
| 1 | 23.0 | 22.1 |
| 8 | 78.8 | 24.5 |
| 32 | 189.5 | 41.5 |
| 128 | 763.9 | 79.8 |

The ladder runs below cover presents 3,800–4,600. The first two are
the restored runs above. We also tried lowering the submission limit
from 100 to 80 on the original build.

| Lookup | Items | FPS | Submissions | µs/draw | Replay s | Slot reuse s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 100 | 19.807 | 15,203 | 13.242 | 26.156 | 1.803 |
| Original | 100 | 21.105 | 15,152 | 12.499 | 25.384 | 0.326 |
| Original | 80 | 21.623 | 17,152 | 12.487 | 24.346 | 0.443 |
| With bounds | 100 | 21.611 | 14,986 | 12.302 | 24.193 | 0.325 |
| With bounds | 100 | 21.974 | 14,813 | 12.074 | 23.847 | 0.270 |

Both runs with bounds passed the replay checks and exceeded 16.67 ms
on all 800 intervals. Thread 85 executed 40.41 and 36.76 billion guest
instructions. That variation makes it hard to isolate a gameplay gain.
We kept the cheaper lookup and left the limit at 100. The single run
at 80 required more submissions and fell within the range of earlier
100-item runs. The forest checkpoint still matched its checksum.

In the starting room, the same runner averaged 23.113 FPS with a
51.050 ms 95th percentile. All 1,600 intervals exceeded 16.67 ms. The
run passed the replay checks and preserved the post-cutscene checkpoint.

The [packed buffer tests](development.md#testing-packed-gpu-buffers)
passed on the Radeon. The measured runner's SHA-256 was
`69746297b99647246ec37378d404adee8a2fe5426f5e7fa4a7f93aba61085dc9`.

### Repeated guest memory lookups

The second packed buffer run made 14,622,385 overlap queries. Its
final index contained 4,518 imported spans. Many requests have nearby
addresses. Each guest memory index now remembers 32 search positions
selected by 64 KiB address bands. The runtime checks both adjacent
mapping starts before using a position. A miss uses the existing
bucket search. Rebuilding the index discards all hints. Both paths
still check the requested interval and preserve alias order.

A separate local forest trace starting at present 3,800 captured
314,804 overlap queries and 85,196 requests for a single covering
mapping across 13 index generations. Replaying all 400,000 queries
returned identical ranges in identical order. In a native optimized
build, the median time over 25 passes fell from 11.48 to 5.84 ns per
query. Reversing the test order gave the same medians. The test
`shared_span_hints_match_full_search_across_collisions_and_aliases`
checks duplicate starts, address bands sharing one slot, empty indexes
and queries past the last mapping.

The first two controls are the packed buffer runs above. We repeated
the forest route with the hints enabled and then ran the original
binary again. These gameplay measurements exclude tracing.

| Lookup | FPS | p95 ms | Replay s | Guest thread 85 s |
| --- | ---: | ---: | ---: | ---: |
| Original | 21.611 | 65.877 | 24.193 | 22.303 |
| Original | 21.974 | 66.046 | 23.847 | 21.575 |
| With hints | 21.580 | 65.704 | 24.601 | 22.409 |
| With hints | 21.697 | 66.386 | 24.477 | 22.290 |
| Original | 21.122 | 64.938 | 24.874 | 23.001 |

The faster lookup did not produce a clear gameplay gain. Both new runs
fell within the control range, passed replay checks and missed the
60 Hz budget on all 800 intervals. The checkpoint checksum matched.
The runner with hints had SHA-256
`511b499c06a0ef27a1a8f112328894023b14fa84f4937524bffe69e4cc13f90b`.

### Reusing the guest memory index

All 13 generations in the [forest trace](#repeated-guest-memory-lookups)
contained the same 4,518 guest-to-file mappings in the same lookup order.
Echora now compares guest address, length, file and offset in the
original lookup order before rebuilding the index. A change to any tuple or
to alias priority triggers a rebuild. Every generation clears cached
write results. The index contains no GPU handles and does not change
the wait before finalizing a pool.

An optimized CPU harness replayed all 400,000 queries and checked the
ordered answers byte for byte against the saved results. All matched.
The table shows medians across eight paired runs in alternating order.
Each run timed 51 passes for the 12 refreshes after the first build
and 25 passes for the entire trace, including the initial build.

| Work | Previous | Revised |
| --- | ---: | ---: |
| 12 refreshes with identical mappings | 1,994.90 µs | 38.36 µs |
| Queries including all index updates | 10.94 ns/query | 6.18 ns/query |

The harness supplied mappings from arrays. It excludes live pool
enumeration, GPU work and waits. The extra ordered copy uses about
141 KiB of tuple data at this size. The timing does not predict FPS
or the cost when mappings change on every update.

### Replay chunk size at the ladder

The replay thread gives other NVN callers a chance to run between
pieces of submitted work. With the default limit of 96 commands, a
waiting caller can get the lock after 24 commands. With a limit of
48, it can get the lock after 12. Both settings still honor pending
inputs and queue dependencies.

An initial run at 48 on `ad52b8c` reached 22.118 FPS with 529,568
pieces. That build rounded down to whole microseconds after every
piece and lock acquisition. The error grows with the number of pieces,
so the following runs use a new build that rounds only the totals.
The replay loop also now copies a precomputed handoff threshold for
each piece. This avoids repeated settings checks and prevents overflow
at large chunk sizes.

Each row covers presents 3,800–4,600 of the forest preset in run order.
Lock time counts the replay thread acquiring the NVN lock. Pool time
counts other threads waiting for replay before finalizing memory pools.
These measurements overlap.

| Limit | FPS | p95 ms | Pieces | Replay s | Lock s | Pool s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 21.838 | 68.268 | 282,461 | 24.434 | 0.966 | 7.555 |
| 48 | 21.933 | 63.801 | 526,955 | 24.204 | 0.936 | 7.762 |
| 48 | 21.630 | 70.338 | 524,782 | 24.209 | 0.914 | 8.482 |
| 96 | 21.783 | 67.007 | 277,223 | 24.324 | 0.909 | 7.838 |

The shorter limit increased the mean number of pieces by 88%. The
default averaged 21.81 FPS and the shorter limit averaged 21.78 FPS.
The order reversed between pairs. We kept 96. All four runs passed
the replay checks and missed the 60 Hz budget on all 800 intervals.
The forest checkpoint checksum was unchanged. Runner SHA-256 was
`6858da0b07931bd9a056bf3c86cbd90097b6aa08499fe265e36d70d56d4e6002`.

### Shader translation on the ladder approach

Two separate runs of `4f50d6b` with host sampling enabled measured
neighboring segments of the same forest route. The second window
starts when the approach ends.

| Presents | FPS | Draws | Thread 85 instructions (billions) | Stages translated | Replay s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3,800–3,900 | 15.228 | 213,447 | 8.80 | 188 | 4.423 |
| 3,900–4,000 | 21.729 | 128,870 | 4.58 | 5 | 3.061 |

The approach had 66% more draws and 92% more guest instructions on
thread 85. Shader translation also contributed. The emitter's
`remember` and `known` methods accounted for 3.44% of the 1,511 host
samples on the replay thread during the approach. They store and
retrieve values that can be reused in a shader.

The emitter now indexes those values with `FxHashMap` from
`rustc-hash`, already present in the workspace lockfile. We compared
the old and new implementations using all 7,679 locally dumped
stages and the [survey](shader-translator.md) parameters. An optimized
harness timed just `translate_with_needs`. In new, old, old, new order,
the times were 4.566, 7.163, 7.116 and 4.549 seconds. Mean translation
time fell by 36%. The SPIR-V words and the debug output of the remaining
`Translated` fields matched for every stage. A separate release survey
wrote 7,679 modules that also matched the original words byte for byte.

The following full forest runs used the default replay settings
without host sampling. The first two are the 96-command runs above.

| Emitter | Approach FPS | Approach p95 ms | Full route FPS | Full route p99 ms |
| --- | ---: | ---: | ---: | ---: |
| Original | 14.979 | 82.616 | 21.838 | 79.241 |
| Original | 14.738 | 93.911 | 21.783 | 86.220 |
| Hash table | 15.961 | 78.005 | 21.488 | 72.886 |
| Hash table | 15.324 | 84.740 | 20.796 | 83.588 |
| Original | 15.492 | 89.453 | 22.133 | 85.484 |
| Hash table | 15.800 | 89.859 | 21.906 | 85.679 |

Across three runs per build, the first 100 intervals averaged 15.03
FPS before and 15.70 after. Over all 800 intervals the mean fell from
21.92 to 21.40 FPS. The first two new runs had 1,096 and 1,212 deferred
uniform reads, compared with 732–772 in the controls. The third had 746
and reached 21.91 FPS. We kept the faster translator. The full route
remains a regression to watch, and these runs cannot establish its cause.

All six runs passed replay checks, with every interval above 16.67 ms.
The starting checkpoint retained its checksum. The runner with the new
emitter had SHA-256
`8703862fdfab1bbd2bb0bd1ffdbe7c199146a3f0df118cfbfaf4470facd5106c`.

### Reusing the texture sampling buffer

On `ce9d3fe`, a host profile of presents 3,900–4,600 recorded 22.40
FPS with 885,008 draws. Only eight shader stages were translated in
that window. Texture sampling accounted for 4.43% of 6,095 samples on
the replay thread. The two busiest translated functions on thread 85
still accounted for 19.53% of its samples.

For linear textures, each sampling thread now reuses 16,416 bytes of
scratch space. A successful read replaces every byte it hashes.
Larger textures still use all 256 sample positions. The runtime resets
the readability mask and clears failed chunks, including partial reads.
Segmented storage keeps its zero-filled buffer because a successful
read there can fill only part of a chunk.

A local optimized harness compared hashes on unaligned inputs across
eight sizes and two address patterns. Timings below are nanoseconds
per call over 12,000 calls in each pass. The fixed address stays hot.
The rotating addresses advance by 256 KiB within a 64 MiB window.

| Bytes | Address | Original | Reuse | Reuse | Original |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | Fixed | 72 | 24 | 25 | 70 |
| 4,096 | Fixed | 171 | 104 | 103 | 170 |
| 16,384 | Fixed | 563 | 367 | 365 | 562 |
| 16,385 | Fixed | 759 | 485 | 481 | 741 |
| 65,536 | Rotating | 1,022 | 811 | 806 | 974 |
| 262,144 | Rotating | 1,058 | 818 | 817 | 1,003 |
| 1,048,576 | Rotating | 1,073 | 877 | 877 | 1,049 |
| 8,388,608 | Rotating | 1,013 | 815 | 811 | 976 |

The full forest preset includes the approach. The first three rows
are the hash table runs above. The timer includes other texture checks
and rounds each check down to whole microseconds.

| Buffer | FPS | Checks | Check time s | Deferred uniform reads |
| --- | ---: | ---: | ---: | ---: |
| Original | 21.488 | 447,996 | 1.163 | 1,096 |
| Original | 20.796 | 449,561 | 1.144 | 1,212 |
| Original | 21.906 | 444,934 | 1.174 | 746 |
| Reuse | 20.995 | 451,823 | 1.150 | 935 |
| Reuse | 21.900 | 449,925 | 1.128 | 758 |

Dropping less than one microsecond from each of 450,000 checks
can lose up to 0.45 seconds. We repeated the experiment with both
versions summing durations before rounding. The per-check averages
below include storage comparisons and the cost of the memory reads.

| Buffer | FPS | Checks | Check time s | µs/check | Deferred uniform reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 19.661 | 445,782 | 1.343 | 3.013 | 1,336 |
| Original | 21.425 | 459,610 | 1.415 | 3.078 | 737 |
| Reuse | 21.599 | 457,076 | 1.358 | 2.971 | 724 |
| Reuse | 22.204 | 456,352 | 1.351 | 2.961 | 769 |

Mean time per check fell about 2.6%. The two reuse runs averaged
21.90 FPS, but other costs varied by more than the sampling savings.
The first control spent 2.935 seconds reusing submission slots and
ran 45.56 billion instructions on guest thread 85. The last run spent
0.240 seconds on slot reuse and ran 35.84 billion instructions there.
The overall FPS difference cannot be attributed to buffer reuse alone.

All four runs passed replay checks and exceeded the frame budget on
every interval. The forest checkpoint still matched its checksum.

- Original with revised timer SHA-256 `947e2d983c464bbfe4768f8e5d709b66deadb67ad7d086df1c20ddb70051e2cb`
- Reuse with revised timer SHA-256 `56c8cb459b1bc8cd9f846280c8bf0735fe94f266b5c8772bfa5edf72708d9cfb`

### Timing draws across submissions

On the forest ladder route, draw preparation can submit a command buffer
before the draw starts. The profiler used to lose shader labels when that
submission cleared the debug log. It now keeps the next shader label until
the timestamp starts. Restarting the file report also excludes earlier
items from batches that finish after the restart.

Two runs used `--forest`, `ECHORA_GPU_TIME=items` and a separate
`ECHORA_GPU_TIME_REPORT` file each, covering presents 3,800–4,600.

| Profiler | Named draws / runtime draws | Named dispatches / runtime dispatches | Missing labels | FPS with timing |
| --- | ---: | ---: | ---: | ---: |
| `fd4eba3` | 1,095,361 / 1,103,778 | 87,053 / 87,178 | 8,434 | 18.948 |
| Revised | 1,097,548 / 1,097,548 | 87,054 / 87,054 | 0 | 20.022 |

The old blank entries accounted for 400 ms. In the revised run, draws
accounted for 11.57 ms per frame, dispatches 7.54 ms and memory barriers
0.94 ms. The largest single dispatch program, `da6df3e54c716df2`, took
0.92 ms per frame. These intervals include waits and profiling overhead.
The workload changed between runs, so the difference in instrumented FPS
does not measure a gameplay speedup.

With GPU timing off, the revised runner averaged 21.424 FPS, with
15.117 FPS over the first 100 intervals and 22.781 over the next 700.
The 95th percentile was 64.964 ms. All 800 intervals exceeded 16.67 ms.
Both revised runs had zero skipped GPU operations, stale submissions
and sync timeouts. The forest checkpoint retained its checksum.

Including the two preceding [texture buffer runs](#reusing-the-texture-sampling-buffer)
at 21.599 and 22.204 FPS gives a mean of 21.742 FPS across two builds.
The [early ladder runs](#kokiri-forest-ladder-after-the-autosave)
averaged 20.686 FPS, a difference of 1.056 FPS (5.1%).

### Checking for pending GPU writes

A guest read needs to know if a resident GPU buffer has newer bytes.
The runtime keeps a sorted list of disjoint ranges for this check.
Temporary counters on the forest route sampled totals every million
lookups. Between the first sample after present 3,800 and the last
before 4,600, there were 13 million checks against an average of 620
ranges. In 9,950,449 checks the read started at or beyond the end of
the last range, including 5,257 checks with an empty list. Another
1,337,593 reads ended before or at the first range. Together these
accounted for 86.8% of lookups.

The runtime now rules out overlap with endpoint comparisons and
keeps the binary search for the rest. It also reuses the index storage
when rebuilding after a write is removed. A test compares the result
with a linear scan across all 256 patterns of eight dirty bytes, plus
reads at the limits of the address space.

A local optimized Rust test used 650 disjoint two-byte ranges spaced
four bytes apart. Each pass made ten million one-byte queries outside
the list or in gaps. Times are nanoseconds per lookup in run order.

| Outside the list | Original | Bounds | Bounds | Original |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 9.99 | 10.19 | 10.20 | 9.93 |
| 87% | 11.63 | 2.22 | 2.22 | 10.77 |
| 100% | 10.48 | 0.84 | 0.84 | 10.44 |

With temporary counters removed, the same forest preset gave these
single runs. The control is the timing-off run above.

| Build | FPS | p95 ms | Replay s | Thread 85 instructions | Deferred reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| `d85be9f` | 21.424 | 64.964 | 23.902 | 39.16 billion | 939 |
| Bounds | 21.679 | 65.111 | 23.920 | 37.48 billion | 761 |

The revised run averaged 15.248 FPS on the approach and 23.069 FPS
over the remaining 700 intervals. Replay time barely changed and the
guest did less work. These results cannot isolate a gameplay gain.
Both runs exceeded 16.67 ms on all 800 intervals and reported zero
skipped GPU operations, stale submissions or sync timeouts. The private
checkpoint retained its checksum. The revised runner had SHA-256
`84ccf14c441a571dcefc559e98447f2384d52d8da8e6e5834ec078e1fb19a0cd`.

### Keeping byte comparisons with different exits together

Two neighboring dispatch windows accounted for 2,109 of 15,161 host
samples on guest thread 85 in the [earlier forest profile](#reusing-texture-layouts-during-replay).
The loop compares byte pairs, but different mismatch branches have
different effects. We tried a [structured layout](codegen-speed.md#loops-around-comparisons)
that kept this 112-block loop together without widening the loads.
It selected loops crossing a window boundary with at least four blocks
starting with byte loads at matching offsets from different bases and
a comparison of the destination registers. The experiment affected
24 of 1,111 generated regions.

On the same forest preset with host sampling, the two windows accounted
for 502 samples and the new function for 451 out of 14,887 on thread 85.
Their combined share fell from 13.91% to 6.40%. These runs used different
runtime revisions. The sample counts confirm the new function ran, but
cannot isolate the change in CPU time.

The following forest runs had host sampling disabled. The control is
the bounds run above. The instruction rate counts guest instructions
per microsecond of guest execution on thread 85.

| Layout | FPS | p95 ms | Guest instructions (billions) | Guest s | Instructions/µs | Replay s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 21.679 | 65.111 | 37.48 | 21.953 | 1,707 | 23.920 |
| Structured | 21.706 | 64.923 | 43.38 | 21.641 | 2,005 | 23.889 |

The instruction mix varied. The higher instruction rate came with
nearly unchanged frame times. The approach ran at 15.62 FPS and the
last 700 intervals at 22.99 FPS. All 800 exceeded 16.67 ms.

We then ran the starting room preset twice per build on the same
runtime, covering presents 4,000–5,600. Slot time measures how long
the renderer spent finishing and reusing submission slots.

| Layout in run order | FPS | p95 ms | Thread 85 instructions (billions) | Slot s | Deferred uniform reads |
| --- | ---: | ---: | ---: | ---: | ---: |
| Structured | 21.205 | 55.656 | 92.78 | 1.290 | 3,996 |
| Structured | 22.783 | 51.393 | 75.78 | 0.120 | 1,768 |
| Previous | 23.140 | 49.616 | 64.44 | 0.128 | 1,778 |
| Previous | 22.894 | 50.569 | 66.73 | 0.116 | 1,937 |

The first run had unusually long slot waits. Even the faster
experimental run trailed both controls. With no clear forest gain,
we restored the previous layout and kept the interpreter regression
test. The two controls averaged 23.017 FPS. All four room runs missed
the 16.67 ms budget on every interval. Neither preset reported skipped
GPU operations, stale submissions or sync timeouts. Both checkpoints
retained their checksums.

The experimental runner SHA-256 was
`fa0c52072b717830ed01a2ce9aba3bb127ef823a1b8d62045742a2f906bb0634`.
After restoration all generated region sources, six translated libraries,
the shared guest library and the runner matched their original hashes.

### Replaying recorded graphics state

A forest profile ending at present 4,600 recorded 3,089,890 bindings
of vertex attribute, vertex stream and six raster states. Replay now
handles those immutable snapshots and single scissor rectangles before
the general command handler. Vertex binds reuse the recorded snapshot
when its allocation is unchanged, while updating scalar arguments,
vector arguments and captured data. Queue budgets, descriptor selection,
frame capture and memory pool waits still apply.

The [CPU test](development.md#timing-recorded-graphics-state) used
512 lists of 128 commands and a budget of 96 commands per piece.
We alternated builds for 12 pairs on CPU 4. Times are medians of the
per-run medians in milliseconds per batch. The first three cases use
empty property maps and vary how often each snapshot changes.

| Workload | Previous ms | Revised ms | Faster pairs |
| --- | ---: | ---: | ---: |
| New snapshot every bind | 4.396 | 3.621 | 12/12 |
| Same snapshot twice | 3.871 | 2.969 | 12/12 |
| Same snapshot throughout | 3.166 | 2.241 | 12/12 |
| Mixed bindings and scissors | 0.956 | 0.932 | 12/12 |
| Mixed with program changes | 1.003 | 0.982 | 9/12 |

Routing only the eight snapshot commands this way slowed both mixed
tests by about 4%. Handling single scissors here as well removed that
regression. The measurements exclude drawing and waiting for replay.
They cannot establish how much time the saved routes spend waiting
for memory pool finalization after this change.

### Routing state changes during queue replay

We compared three cumulative changes against the original replay loop.
The first classified single slots, scissor, vertex layout and raster
state together before the checks for queue waits and nested commands.
The second updated existing command entries in place, including the
argument arrays and any captured words. It retained the snapshot when
the allocation matched. The third handled array bindings and ordinary
program binds before the general draw and memory checks. Deferred arrays
still resolve GPU writes before reading any handles. Program binds with
work logging enabled still go through the logger.

We ran the [queue](development.md#timing-queued-bindings) and
[state](development.md#timing-recorded-graphics-state) benchmarks on
CPU 4. Each trial had two warmup and 16 measured process pairs in
alternating order. We optimized the runtime and GPU crates at level
3 with debug assertions off. Percentages are median paired reductions
in time per command against each trial's own control. The last three
columns give median ns/command and wins for the third comparison.

| Batch | Routing | With in-place update | With early binds | Control ns | Third trial ns | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed bindings | 1.04% | 1.38% | 1.87% | 12.94 | 12.66 | 15 |
| With program changes | 1.21% | 0.99% | 2.71% | 13.49 | 13.18 | 16 |
| With vertex bindings | 4.36% | 4.21% | 4.36% | 12.73 | 12.15 | 16 |
| Changing packed raster states | 1.03% | 9.80% | 10.94% | 40.05 | 35.66 | 15 |
| Fresh snapshot each bind | 2.61% | 12.49% | 12.93% | 41.42 | 36.09 | 16 |
| Same snapshot twice | 2.33% | 8.96% | 8.91% | 36.37 | 33.14 | 15 |
| Same snapshot throughout | 3.81% | 4.66% | 4.71% | 29.56 | 28.19 | 16 |

The third trial also reduced median time for deferred texture arrays
of 1, 4, 8, 16 and 32 handles from 42, 42.5, 46, 54 and 69 ns to
30, 32, 36, 44 and 58 ns respectively. Each size improved in all 16
pairs. This test uses guest memory without pending GPU writes.

The combined trial used 100 items per submission and the same six
translated libraries and shared guest library as the control built
from `e5cf3fce`. Reusing the same host profile produced 152 control
flow mismatches in the control and 153 in the trial. The table shows
control → trial in both run orders.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Second | 36.196 → 35.503 | 37.397 → 37.868 | 21.035 → 21.520 |
| Forest | First | 36.096 → 35.048 | 37.167 → 38.127 | 20.848 → 21.539 |
| Room | First | 38.281 → 37.675 | 30.658 → 31.649 | 13.615 → 14.110 |
| Room | Second | 37.860 → 37.937 | 31.565 → 31.528 | 14.174 → 14.576 |

Despite the faster isolated bindings, replay took 0.402–0.691 ms
longer per frame in all four comparisons. The trial issued fewer
draws than its control in each pair. We dropped the routing changes.

### Updating recorded state entries in place

We kept the existing command routing and isolated the update to
`replace_snapshot`. For an occupied vertex or raster binding, replay
now writes the latest arguments into the existing command and replaces
only the snapshot if its allocation changed. A previous nonempty
capture is still cleared when the new command has no captured words.
The render state remains local to the queue.

Using the same CPU and benchmark protocol, changing packed states fell
from 40.03 to 37.27 ns/command (16 faster pairs). Fresh snapshots fell
from 41.23 to 38.27 ns (15), two uses per snapshot from 36.43 to 34.72 ns
(15) and constant snapshots from 29.55 to 29.26 ns (13). The three
mixed workloads changed by less than 0.1 ns in either direction.

We repeated gameplay against the same control with 153 profile control
flow mismatches in the trial. Values show control → in-place update.

| Route | Update ran | FPS | p95 ms | Replay ms/frame | Draws |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 35.959 → 36.750 | 38.763 → 37.038 | 21.128 → 20.402 | 1,122,918 → 1,101,679 |
| Forest | Second | 36.434 → 36.099 | 37.097 → 39.382 | 20.695 → 21.097 | 1,095,442 → 1,113,372 |
| Room | Second | 38.212 → 38.174 | 30.863 → 31.070 | 13.665 → 13.606 | 1,372,286 → 1,373,889 |
| Room | First | 38.299 → 39.146 | 30.805 → 30.363 | 13.781 → 13.553 | 1,374,837 → 1,355,011 |

The first run of each pair had higher FPS and fewer draws. We kept
the small update for the repeatable reduction in CPU time on changing
snapshots. These runs do not establish a gameplay FPS gain. Across
both experiments all 19,200 intervals exceeded 16.667 ms. Checkpoint
hashes matched and the reports showed no skipped GPU operations, stale
submissions, sync timeouts or double dispatches.

### Reusing blend color storage

A temporary probe sampled one in roughly 1,024 Rust allocations and
reallocations during replay of the two saved routes on `31901d60`.
Of 5,102 forest samples, 325 came from `SetBlendColor`. The room had
595 of 7,221 there. All requested 32 bytes. Replay cloned the four
captured words into a fresh vector each time it replaced the queue's
constant color.

Replay now updates that entry with [the existing state helper](#updating-recorded-state-entries-in-place).
Recording still copies all four channels from the guest. The test
alternates two recorded colors with unmapped guest pointers and checks
that the stored allocation stays in place while the register arguments
and exact channel bits change.

We pinned optimized [queue benchmarks](development.md#timing-queued-bindings)
to CPU 4. We discarded two warmup pairs and alternated the binary
order across 16 pairs. Each value is the median of per-run medians.

| Workload | Control ns/command | Reuse ns/command | Faster pairs |
| --- | ---: | ---: | ---: |
| Blend colors | 53.74 | 31.92 | 15/16 |
| Mixed bindings | 24.50 | 24.62 | 4/16 |
| Single slots and scissors | 13.34 | 13.33 | 9/16 |

At the sampled frequency the isolated saving amounts to about
0.01 ms per frame. The mixed workload slowed slightly.

The gameplay trial used fresh host feedback from both routes. The
seven translated libraries matched the control and both builds used
adaptive submissions. The first forest control compiled a program
from SPIR-V in 111 ms. We repeated that pair and report only warm
comparisons below, control → reuse.

| Route | Reuse ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | First | 36.511 → 36.864 | 38.035 → 38.574 | 20.592 → 20.216 |
| Forest | Second | 36.828 → 37.355 | 37.815 → 36.240 | 20.586 → 20.107 |
| Room | First | 39.258 → 38.781 | 29.840 → 30.329 | 13.872 → 14.012 |
| Room | Second | 39.117 → 38.753 | 30.441 → 30.299 | 13.498 → 13.509 |

Forest FPS rose in both orders and room FPS fell in both. The
differences exceed the isolated saving and include compiler feedback
and code layout effects. We kept the cheaper color update in source
and left the installed runner unchanged. All 9,600 warm intervals
exceeded 16.667 ms. Both checkpoint hashes matched. No run skipped
GPU work, submitted stale commands, timed out on sync or dispatched
a thread twice concurrently.

### Reusing decoded raster settings

On the first room control above, 1,523 of 1,604 memory pool
finalizations waited for pending replay. The waits totaled 9.34 s,
overlapping replay. Removing a pool can invalidate memory needed by
queued commands. We kept that ordering and looked for repeated work
in the commands themselves.

Each queue already stores the latest raster commands and their decoded
settings. When a command binds the same immutable snapshot to the same
key again, replay now updates the recorded arguments and keeps the
decoded fields. The command name, scalar and vector arguments and
captured data still follow the latest call. Each blend target has its
own key. Color enables and channel masks remain independent of the
blend factors.

Temporary counters sampled every 100,000 raster binds on the forest
route. Between the first sample after present 3,800 and the last before
4,600, 733,066 of 1.4 million binds (52.4%) reused the current snapshot.

A local optimized Rust harness ran the two binding implementations over
1,000 passes of 256 groups of six commands. Each group bound color,
channel mask, depth/stencil, blend, polygon and multisample settings.
The table shows nanoseconds per bind in run order. Distinct snapshots
held equal values so only the shared allocation could trigger reuse.

| Consecutive copies per group | Original | Reuse | Reuse | Original |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 113.24 | 106.78 | 105.56 | 107.57 |
| 2 | 102.73 | 63.37 | 63.43 | 106.56 |
| 256 | 96.59 | 18.51 | 18.57 | 96.61 |

With counters removed, the two presets gave the following results.
The controls are the previous layout runs above.

| Route | Binding | FPS | p95 ms | Replay s | Pool wait s |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Original | 21.679 | 65.111 | 23.920 | 7.531 |
| Forest | Reuse | 21.842 | 67.556 | 23.245 | 7.839 |
| Room | Original | 23.140 | 49.616 | 33.906 | 9.342 |
| Room | Original | 22.894 | 50.569 | 34.262 | 9.915 |
| Room | Reuse | 22.902 | 50.380 | 34.134 | 9.889 |

The forest run spent less time in replay but had a higher 95th
percentile frame time. The room results overlap. We saw a cheaper
repeated bind without a clear change in overall gameplay speed.
Both new runs missed the frame budget on every interval and reported
zero skipped GPU operations, stale submissions and sync timeouts.
Both checkpoints retained their checksums. The runner SHA-256 was
`fdfcc7a0cdd1ba179c2acec7f3ae55fe05d494eadbc1f7d35f7436d2acdd78b6`.

### Updating targets only for related memory pools

The render target index matches a texture's storage to the image and
mip level drawn there. Creating or releasing a pool used to mark
every target in virtual memory for another lookup. A diagnostic run
counted 1,556 pool changes between presents 3,800 and 4,600 on the
forest route. Of 1,026,326 target marks before deduplication, none
named the changed pool directly or through a virtual mapping.

The index now records which physical pool handles each virtual pool
maps. It tracks all mappings, including those covering later mip levels.
A mapping still names its physical handle while the pool is missing,
so recreating it triggers another lookup. Remapping the virtual pool
discards its saved dependencies. The next refresh reads the new mappings.
A Radeon test checks unrelated pool changes, removal, recreation at a
different address and remapping to another pool.

The controls below are the [raster reuse runs](#reusing-decoded-raster-settings)
on `93d7615`. The index column sums incremental update time, recorded in
whole microseconds per refresh. Each row covers 800 forest intervals or
1,600 room intervals. The diagnostic counters were off for all rows.

| Route | Pool tracking | FPS | p95 ms | Index ms | Replay s | Pool wait s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Previous | 21.842 | 67.556 | 541.7 | 23.245 | 7.839 |
| Forest | Related | 21.877 | 65.028 | 22.5 | 23.549 | 7.696 |
| Forest | Related | 21.895 | 66.957 | 24.2 | 23.679 | 7.776 |
| Room | Previous | 22.902 | 50.380 | 697.2 | 34.134 | 9.889 |
| Room | Related | 23.613 | 48.389 | 27.6 | 33.087 | 8.619 |
| Room | Related | 23.481 | 48.931 | 47.9 | 33.384 | 8.793 |

Index time fell by 93–96%. The room averaged 23.55 FPS, up 0.65 FPS
from the control. Thread 85 also ran fewer instructions in both room
runs, so the index change may explain only part of the gain. The forest
averaged 21.89 FPS, within 0.05 FPS of the control. Forest replay time
rose slightly and the two new runs recorded 7,356 and 9,539 more draws.

All 4,800 new intervals exceeded 16.67 ms. The runs reported zero
skipped GPU operations, stale submissions and sync timeouts. Both
checkpoints retained their checksums. The new runner SHA-256 was
`90b813da03db8a810815b9213f4b862c310b341993467c4859f62ed27e4f7739`.

### Reusing texture pool list storage

Replay collects a shared list of texture pool entries for each shader
stage that reads the pool. A draw with one such stage passes its list
straight through. Replay now keeps the outer vector's capacity between
draws. Clearing the bindings releases any lists left by an early return.

A local optimized CPU test collected empty shared slices of `PoolEntry`,
checked allocation identity for one stage and checked reference counts
after each pass. We alternated order on one CPU for 20 measured pairs
after two warm-ups, with 500,000 iterations per pass.

| Stages reading the pool | Fresh vector, median ns | Reused vector, median ns |
| ---: | ---: | ---: |
| 0 | 3.84 | 4.09 |
| 1 | 16.01 | 5.64 |
| 2 | 41.58 | 31.97 |

This isolates list management. It excludes resolving handles, copying
nonempty entries, moving the full binding state and rendering. The
[vertex table experiment](#reusing-vertex-input-tables) remains reverted.
Gameplay impact is unmeasured.

### Rechecking texture bindings

The forest profile recorded 4,669,830 texture binding cache hits and
518,460 misses across 800 frames. After a GPU write, replay now checks
the pending ranges and updates the cached binding in one lookup.
If the write overlaps the texture, replay still resolves the binding
again. When a stage needs a new list, it reuses the two private handle
arrays and removes unresolved handles in place. Earlier draws retain
their shared entries.

The [pool list benchmark](development.md#timing-texture-pool-lists) uses
eight fixed handles and one additional handle. We compared against
`eec92c4` with Lavapipe on one CPU, alternating order for 12 pairs
after two warm-up pairs. Each run used nine passes of 8,192 calls and
checked the list length and sum of final texture IDs.

| Operation | Previous median ns | Revised median ns | Faster pairs |
| --- | ---: | ---: | ---: |
| Reuse an unchanged list | 24.24 | 23.94 | 8/12 |
| Recheck after an unrelated GPU write | 236.70 | 216.22 | 12/12 |
| Alternate the ninth handle | 504.38 | 395.05 | 12/12 |

The median paired reductions were 8.8% for rechecks and 21.6% for
changing handles. These are CPU costs for synthetic bindings. The
profile counts include other paths, and gameplay impact remains unmeasured.

### Reusing vertex input tables

In a diagnostic forest run starting at present 3,800, 942,157 of the
first million draws reaching vertex setup built a nonempty fetch table.
The shader needed 2,769,290 attributes across 6,696,076 slots, including
gaps. Both input snapshots repeated on 630,554 draws.

The experiment kept the table allocation and cleared its entries between
draws. It decoded attribute formats when the attribute snapshot changed
and updated stream strides and divisors independently. Each draw still
read the current buffer address and size. All 567 runtime tests passed,
including tests for changing one snapshot, rebinding a buffer and
clearing leftover entries.

A local benchmark cycled through eight layouts with seven attributes
and one bound stream. It fetched locations 0, 3 and 6 for 500,000 draws
per pass. The checksums for format, stride and address matched. These
timings cover setup alone and exclude vertex memory reads and rendering.

| Layout change | Previous ns/draw, two passes | Revised ns/draw, two passes |
| --- | ---: | ---: |
| Every draw | 274.57, 266.48 | 260.39, 259.35 |
| Every third draw | 170.45, 170.58 | 134.13, 134.18 |
| Unchanged | 117.73, 118.29 | 72.15, 71.73 |

The saved routes gave a different picture. The controls are the two
runs per route on `d8eccad` in the preceding section. All runs here had
the diagnostic counters disabled.

| Route | Build | FPS | p95 ms | Replay s | Pool wait s |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Control mean | 21.886 | 65.993 | 23.614 | 7.736 |
| Forest | Experiment | 21.875 | 65.129 | 23.876 | 7.810 |
| Room | Control mean | 23.547 | 48.660 | 33.236 | 8.706 |
| Room | Experiment | 22.372 | 51.279 | 33.488 | 12.515 |
| Room | Experiment repeat | 22.848 | 49.130 | 32.944 | 10.779 |

The forest changed by just 0.011 FPS. The room averaged 22.61 FPS,
down 0.94 FPS. Thread 85 executed 74.1 and 68.5 billion instructions
in the room compared with 64.5 and 63.8 billion in the controls.
Pool waits also grew and overlap replay. The measurements cannot
isolate the cause of the slowdown. We restored the previous code
because neither route showed a gain.
The rebuilt runner matched the control SHA-256.

All 4,000 experimental intervals exceeded 16.67 ms. The runs reported zero
skipped GPU operations, stale submissions and sync timeouts. Both
checkpoint checksums matched. The experimental runner SHA-256 was
`fd000e74ed2e4c05d04dda2c9bbfeebbbf3f671bd9017d2157d11f72c79923f6`.

### Remembering parsed vertex layouts

The [earlier experiment](#reusing-vertex-input-tables) reused a mutable
fetch table and saw slower room runs. This version keeps the normal
per-draw table. It remembers up to 128 pairs of immutable attribute and
stream snapshots, so switching from one layout to another and back can
reuse both. Each entry retains its snapshots to prevent reuse of their
addresses. Inserting a new pair at capacity clears the cache. Draws
still read current buffer addresses and sizes, including zero bindings.

The ten-bit format field now indexes a table built once with the same
decoder used before. An unsupported format remains distinct from a
zero format. The renderer avoids cloning both input snapshots on hits.

We compared the [CPU setup benchmark](development.md#timing-vertex-layout-setup)
with `17871a2` over eight pairs in alternating order on one CPU. Each
pass looked up 24,576 layouts and built the fetch entries for locations
0, 3 and 6 out of seven attributes. The table gives median ns per draw
across runs, each using the median of nine passes.

| Layouts | Consecutive draws per layout | Previous ns | Revised ns |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 81.5 | 33.0 |
| 8 | 3 | 166.8 | 32.2 |
| 8 | 1 | 332.3 | 32.0 |
| 48 | 1 | 351.6 | 33.5 |
| 256 | 1 | 397.9 | 327.2 |

The last case cycles through twice the cache capacity. These timings
start with existing snapshots and exclude command replay, table uploads,
GPU execution and waits. Given the earlier room slowdown, both saved
routes still need a hardware comparison before attributing an FPS
change to this work.

### Encoding vertex formats once per layout

Replay now stores the shader's 13-bit format alongside the original NVN
format in each parsed attribute. An unsupported format still reports an
error only if a shader uses that attribute. Stream addresses and sizes
still come from the current binding.

The [vertex layout benchmark](development.md#timing-vertex-layout-setup)
ran against `c24e42d` on one CPU in 12 alternating pairs. Each result
is the median of the per-run medians, in nanoseconds per draw. The test
includes the layout lookup and three fetch entries.

| Layouts | Consecutive draws per layout | Previous ns | Cached encoding ns |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 32.50 | 24.08 |
| 8 | 3 | 32.19 | 23.49 |
| 8 | 1 | 32.17 | 23.59 |
| 48 | 1 | 32.88 | 24.20 |
| 256 | 1 | 320.82 | 337.46 |

A captured forest frame used fewer than 50 layouts over more than a
thousand draws. The 48-layout case took about 26% less time. Cycling
through 256 layouts repeatedly clears the 128-entry cache and took
5.4% longer. A cache miss encodes all seven attributes even though
this shader only reads three. The test excludes rendering and cannot
measure the overall FPS change.

### Recycling evicted vertex layouts

When the 128-entry layout cache fills, replay releases the snapshots and
keeps the storage for layouts with no other readers. It clears and refills
the attribute and stream arrays on reuse. Draws that still hold a layout
keep their original data. Live entries and spare allocations together
stay within the same 128-slot limit.

We repeated the [layout benchmark](development.md#timing-vertex-layout-setup)
against `019b925` in 12 alternating pairs on one CPU. The table gives
median nanoseconds per draw. Precomputing the 1,024 shader format codes
in a separate experiment saved only 1.9% in the 256-layout case, so we
kept the existing encoding path.

| Layouts | Consecutive draws per layout | Previous ns | Recycled ns |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 23.83 | 24.29 |
| 8 | 3 | 23.63 | 23.69 |
| 8 | 1 | 23.67 | 23.53 |
| 48 | 1 | 24.32 | 24.25 |
| 256 | 1 | 341.65 | 274.86 |

The median paired reduction was 19.2% with 256 layouts. All smaller
sets changed by less than half a nanosecond per draw. This addresses
the earlier slowdown under repeated eviction. The captured forest frame
fits in the cache, so this test gives no evidence of a gameplay FPS gain.

### Reusing vertex uploads

When two draws use identical vertex fetch entries, the renderer now
reuses the table already in the current command buffer’s upload ring.
The comparison includes guest addresses, strides, divisors, formats,
sizes and reserved words. Each draw supplies its own first instance.
A submission clears the cached address and entries. Space for a fresh
table is reserved before checking for reuse because that reservation
can itself cause a submission. Each entry is 32 bytes and new tables
start on a 32-byte boundary.

We [timed draw recording](development.md#timing-vertex-table-uploads)
on Lavapipe with seven entries and one position attribute. These are
medians of ten timed batches per run, then medians over 12 pairs in
alternating order. Each batch times 1,024 draws. The final flush is
outside the timer.

| Table | Previous ns per draw | Revised ns per draw | Faster pairs |
| --- | ---: | ---: | ---: |
| Unchanged | 5,033 | 4,787 | 11 of 12 |
| Alternating stream size | 5,007 | 5,013 | 6 of 12 |

The unchanged case staged about 34 bytes per draw including uniforms,
down from 256. The alternating case still staged 256 bytes. The earlier
forest profile counted matching input state snapshots, which can still
produce different table entries. The gameplay reuse rate is unknown.

Fixed vertex streams also had a reservation mismatch. With no guest
reader, the triangle test supplied a 128 MiB guest range but only 32
bytes of local positions. The renderer rejected the draw as too large
despite using the local bytes. In the other direction, reserving too
little could force a flush between uploads. Both steps now select the
same source. We have no evidence linking this case to the Radeon fault.

### Building the vertex fetch table

For shaders that fetch their own vertex data, Echora now reuses the
table allocation across draws. It walks the bits set in the shader's
input mask and looks up current buffer addresses and sizes each time.
Unused slots start empty, so a new shader cannot inherit an old
binding. Diagnostic captures read the same table as the renderer.

The [CPU benchmark](development.md#timing-vertex-fetch-table-setup)
compared the previous allocation and scan with the new setup in 12
pairs, alternating which build ran first. Times are medians in
nanoseconds per draw. Percentages use the median reduction within
each pair. All four cases improved in every pair.

| Layout slots | Inputs read | Before | After | Time saved |
| ---: | :--- | ---: | ---: | ---: |
| 7 | 0, 3, 6 | 37.4 | 29.0 | 22.5% |
| 8 | All | 77.3 | 70.2 | 9.3% |
| 32 | 0, 31 | 51.0 | 25.6 | 49.8% |
| 32 | All | 286.5 | 273.4 | 4.5% |

These synthetic layouts isolate setup. They exclude uploads, GPU
execution and presentation. The distribution of masks in gameplay
has not been measured.

### Reading vertex data once

The vertex shader used to fetch each component separately. Components
can share an aligned word, especially when a position starts at an odd
address or when several values are packed together. The shader now
limits each fetch to complete components inside the stream, resolves
only the pages they occupy and reads each aligned word once. It then
shifts the words into place and decodes the components. Four 32-bit
components starting at an odd address need five data reads instead of
eight. Four aligned bytes packed into one word need one instead of four.

The [simulator test](development.md#testing-vertex-reads) starts three
bytes before a page boundary and varies the remaining stream length
from zero through 16 bytes for 21 formats. All 357 combinations matched
the CPU decoder and expected read counts. With no bytes left, the old
shader still read both page entries for four 8-bit components. The new
shader reads neither entry. Lavapipe produced identical pixels from
aligned and unaligned position streams.

All 7,679 saved stages translated. The 1,862 changed modules passed
Vulkan 1.3 validation and shrank from 39,415,306 to 38,768,314 SPIR-V
words in total. Shader read counts exclude driver optimizations and
caching. These tests do not establish a frame rate gain or link the
previous reads to the Radeon fault.

### Loading vertex attributes in two vectors

Each 32-byte attribute table entry has 24 bytes of input data and eight
reserved bytes. The vertex shader now loads the address, stride and
divisor together, then the format and size together. Both vector loads
keep the four-byte alignment guarantee. The table layout and the number
of bytes read are unchanged.

The [vertex simulator test](development.md#testing-vertex-reads) counted
two physical loads per listed attribute in place of six across 357 format
and stream-length combinations. An unbound entry with just 24 accessible
bytes returned the default vector. On Lavapipe the aligned and unaligned
page-crossing position tests produced the same pixels.

All 7,679 saved stages translated. The 1,862 changed modules passed
`spirv-val --target-env vulkan1.3` and shrank from 38,768,314 to
38,691,515 SPIR-V words in total. Drivers can combine or split loads
during compilation. Radeon instruction counts, frame times and stability
remain unverified.

### Sharing page checks for vertex inputs

A vertex element can span two guest pages. The fetch helper now reads
the table address, first page and page count once. It checks each page
independently and uses the page base directly. This preserves the visible
half of a word at either edge of the table. It also avoids two branches
that checked for unmapped pages before the individual word reads made
the same checks.

A simulator test placed a four-byte unsigned component at the last two
bytes of the 64-bit address space. Only guest page zero was mapped, with
every byte set to `0xab`. The previous helper wrapped its second lookup
to page zero and returned `0xabab0000`. Advancing the page number keeps
the second page out of range and the result is zero. The shader also
checks for overflow when applying the stride. Replay leaves the input
unbound if adding the attribute offset to the stream address overflows.

All 7,679 saved stages translated. Compared with `505eb59`, each of the
1,862 changed modules had four fewer SPIR-V loads and two fewer conditional
branches. Total SPIR-V size for those modules fell from 38,691,515 to
38,446,539 words. All changed modules passed Vulkan 1.3 validation.
These counts precede driver optimization. Neither the frequency of the
overflow case in gameplay nor its relevance to Radeon faults is known.

### Skipping division for direct vertex inputs

The vertex fetch helper used to divide the relative instance index on
every bound input, even when it selected the vertex index afterward.
A divisor of zero now selects the vertex index directly. A divisor of
one selects the instance index, which already includes the base instance.
For larger divisors the shader still subtracts the base before dividing
and adds it back afterward. The branch condition is constant across a
draw for each attribute.

The [simulator](development.md#testing-vertex-reads) counted zero unsigned
divisions for divisors zero and one and one each for 2, 3 and 4,294,967,295.
With vertex index 9, instance index 7 and base instance 2, the five inputs
read elements 9, 7, 4, 3 and 2 respectively.

The translator also uses the fixed mantissa widths of the packed 11/11/10
format and omits its absent fourth channel's conversion. Fifteen packed
values matched the CPU decoder bit for bit, including subnormals,
infinities and NaNs. All 7,679 saved shader stages translated. Compared
with `9d71cb2`, the 1,862 changed modules shrank from 38,446,539 to
38,100,563 SPIR-V words and passed Vulkan 1.3 validation. Driver
optimization and gameplay frame times remain unmeasured.

### Why the starting room instruction count varies

Across ten runs of presents 4,000–5,600, thread 85 executed 63.77 to
92.78 billion instructions. We counted samples at the 14 locations in
two byte comparison loops present in all ten reports. Their weighted
hits rose from 603,216 to 945,392 between those extremes. The runs
include the four [layout tests](#keeping-byte-comparisons-with-different-exits-together),
the bounds and raster builds, two pool tracking runs and two vertex
input experiments.

Two diagnostic runs sampled the guest return chain with
`ECHORA_PC_STACKS=71005afb00-71005b2100` and the room preset. The
first also set `ECHORA_PC_SAMPLES_FROM=4000` to exclude startup.
Previously the profile reset cleared PC counts but kept earlier stacks.
It now restarts both counts and sampling cadence. Repeated stacks reuse
their existing entry without allocating a new vector.

| Profile | FPS | Hits via main + 0x14254 | Hits via main + 0x14234 | Pool wait s |
| --- | ---: | ---: | ---: | ---: |
| Explicit sampling start | 23.417 | 376,080 | 336,496 | 9.464 |
| Profile reset alone | 23.242 | 349,360 | 338,848 | 9.059 |

Both reports' top 32 stacks led through two calls in the same loop.
Each sample counts for 16 host boundaries. Short boundaries and long
ones have the same weight, so these numbers cannot measure CPU time.
Neither trace reported skipped GPU operations, stale submissions or
sync timeouts. All 3,200 intervals exceeded 16.67 ms. The checkpoint
checksum matched after both runs.

In the ten earlier runs, pool finalization waits varied from 8.619 to
16.731 seconds. Subtracting that counter from the duration of each run
left a much narrower range of 58.72 to 59.97 seconds. Thread 6 ran
229.5 to 230.3 million instructions while its reported guest time
ranged from 10.92 to 18.84 seconds. That timer includes NVN calls and
their waits. The [ladder trace](#ladder-approach-trace) shows how other
guest work overlaps these waits. This correlation motivates looking
at what replay still has to finish when a pool is released. It does
not establish that removing a wait is safe or predict the FPS gain.

### Replay during memory pool waits

A diagnostic forest run tagged each replay piece according to whether
a worker was waiting inside `nvnMemoryPoolFinalize` when the piece began.
The sampler counted 2,471 host instruction pointers in pieces that
started during a wait and 4,222 in other pieces. The table shows the
share of each group's samples. These are CPU samples, and a piece can
outlast a wait.

| Replay work | During wait | Other pieces |
| --- | ---: | ---: |
| Draw with bindings | 4.53% | 4.71% |
| Texture sampling | 4.41% | 4.03% |
| Queue processing | 4.29% | 4.88% |
| Renderer draw | 3.52% | 2.08% |
| Guest memory comparisons | 2.02% | 1.28% |
| Texture pool binding | 2.02% | 0.78% |

The diagnostic run covered presents 3,800–4,600. It recorded 7.070 s
of pool waits and 23.634 s of replay. The categories overlap. We removed
the sampling tags before testing program reuse.

We tried reusing a graphics program within one submission when vertex
attribute snapshots differed but the first 32 formats matched. The
experiment also retained the program maps' allocations between flushes.
One forest run recorded 70,217 extra cache hits and 21.973 FPS. One
room run recorded 67,368 hits and 22.560 FPS.

The second forest trial stopped at present 3,893 after 198,650 draws
in the measurement window. RADV reported a GPU virtual memory read
fault and device loss. Echora received the error from `vkQueueSubmit`
while processing `nvnSyncWait`. This identifies where the error surfaced.
The faulting operation and cause remain unknown. We stopped the series,
excluded the incomplete trial from frame timings and reverted the
experiment. Both checkpoint checksums matched. The rebuilt runner
matched the original SHA-256
`ce0cc4ebb958c5e05cd93465dd7162d6d7c9acddb8c30152630aa7d115be1843`.
The experimental runner SHA-256 was
`314dbf0be85a23d0b87263a15754401b3650e86518ccdbcc2a27248259816b40`.

### Checking global shader accesses

While investigating the [forest device loss](#replay-during-memory-pool-waits),
we reproduced a separate problem in the shader simulator. A 16-byte
global load starting eight bytes before the end of a mapped guest page
could read into the next device allocation. A half-word access starting
at the final byte could also request a bit field past the end of a word.
The failed game report contains no instruction trace linking these
cases to the Radeon fault.

The simulator test places distinct bytes beyond the mapped page. It
compares a valid load ending at the page boundary with a misaligned
load and store for each width from two through sixteen bytes. It also
checks an uncached atomic and a valid store. The translator checks the
address on every access, including hits in the page cache. Misaligned
loads and atomics return zero and leave memory unchanged. The shader
still uses aligned word reads for individual bytes.

Run `cargo test -p echora-shader --lib global_alignment` to repeat the
test. The generated modules passed `spirv-val` for Vulkan 1.3. A local
survey translated all 7,679 captured stages, including 131 mesh and six
task stages. The survey checks translation coverage only.

We alternated the forest and room presets three times on the same
runner. The first pair populated the shader cache after the SPIR-V
change. The files column counts shader binary files with modification
times during the entire run, including startup. It gives an indication
of cache activity without attributing any particular hitch to a compile.

| Route | Pass | FPS | p95 ms | Max ms | Replay s | Pool wait s | Files |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | First | 16.981 | 72.655 | 1,086.615 | 33.514 | 17.507 | 640 |
| Room | First | 23.084 | 50.400 | 125.385 | 32.960 | 9.920 | 38 |
| Forest | Repeat 1 | 22.548 | 62.374 | 95.248 | 22.912 | 6.798 | 0 |
| Room | Repeat 1 | 23.148 | 49.874 | 64.445 | 33.117 | 9.529 | 0 |
| Forest | Repeat 2 | 21.854 | 65.744 | 381.710 | 23.725 | 7.634 | 5 |
| Room | Repeat 2 | 23.438 | 49.228 | 66.738 | 32.451 | 8.670 | 0 |

The two repeats averaged 22.20 FPS in the forest and 23.29 FPS in the
room. Compared with the [previous averages](#updating-targets-only-for-related-memory-pools),
the forest rose 0.31 FPS and the room fell 0.25 FPS. These small changes
do not establish a speedup from the guard. Over the first 100 forest
intervals the three runs averaged 6.241, 16.473 and 13.979 FPS
respectively. Over the last 700 they reached 22.516, 23.801 and
23.767 FPS.

All six trials finished with zero skipped GPU operations, stale
submissions or sync timeouts. All 7,200 intervals missed 16.67 ms.
Both checkpoint checksums matched. The device loss did not recur in
these runs. Its cause remains unresolved. Runner SHA-256 was
`a97da5a4beb4e0f7121987367e1c774ea9efba0c63e8bae76c757945293dd86d`.

### Shader creation on the forest approach

We started with a new empty Echora shader cache, repeated the forest
preset and then ran the room preset with the same cache. Driver settings
were unchanged. The counters start at present 3,800 in the forest and
4,000 in the room. Programs created before those points are excluded,
even when their binaries remain in the cache.

| Route | FPS | Binary programs | Binary s | SPIR-V programs | SPIR-V s | Replay s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest first visit | 17.292 | 0 | 0.000 | 114 | 9.585 | 33.192 |
| Forest repeat | 21.876 | 115 | 0.019 | 3 | 0.274 | 24.140 |
| Room | 23.654 | 17 | 0.003 | 1 | 0.086 | 32.357 |

The first 100 forest intervals went from 6.327 to 14.255 FPS. The
longest interval fell from 1,199.978 to 234.941 ms. Over the final
700 intervals throughput changed from 22.982 to 23.684 FPS. Programs
can differ between runs. The timings cover program creation across
the full window and overlap replay. The 9.292 seconds saved in program
creation explain much of the first-visit delay. They do not explain
the remaining frame time on the deck.

The three runs recorded no skipped GPU operations, stale submissions or
sync timeouts. Both saves retained their checksums. All 3,200 measured
intervals exceeded 16.67 ms. Runner SHA-256 was
`c5f9f9cf02bd38af99c6c0d4681301c808fb575f02371592c8a72ed4e9096679`.

### Repeated indexed draws

The forest capture counted 783,987 draws with indices read in place.
It did not count how often consecutive draws used the same binding.
Echora now skips a Vulkan index bind when the buffer, byte offset and
index type all match. It also compares the rescaling and shader ABI
push constants separately. Changing programs invalidates both constant
ranges. Starting a new command buffer invalidates all three values.
Each draw still records its page table dependencies.

The [indexed draw benchmark](development.md#timing-indexed-draws)
repeats the same four-index strip. Over 20 pairs of release builds on
Lavapipe, alternating which ran first, the median of the per-run medians
fell from 5,300 to 5,093.5 ns per draw. The updated build was faster in
19 pairs. This measures a favorable case for reuse. Changing vertex
fetch addresses or index offsets can reduce the savings in gameplay.

The rendering test checks the pixels and counts one index bind and
one push per range across the first three draws. It checks a fresh
submission, changes each part of the index binding independently,
changes the page table and switches programs.

### Reusing index bindings across offsets

We counted Vulkan index binds with the [exact offset check](#repeated-indexed-draws)
on both routes. Of 681,934 forest binds, 472,659 changed only the byte
offset. In the room 585,270 of 868,693 binds changed only the offset.
The private counter build reused compiler feedback with one control
flow mismatch.

The shared renderer now binds at byte zero when the first element
and exclusive end fit in 32 bits. It passes the first element to
`vkCmdDrawIndexed`. Larger ranges keep the exact binding offset
and use first index zero. The [validated range](#checking-indexed-draw-ranges)
already accounts for the guest's first index. This works for both
shared memory and uploads, which can begin anywhere in the ring.

Tests cover all three index widths and the 32-bit boundary. On
Lavapipe with validation enabled and on RADV we drew a full strip
and a degenerate strip at different offsets with one binding. The
second color left the first strip's pixels intact. Changing type
or buffer still issued a bind.

We ran the [indexed draw benchmark](development.md#timing-indexed-draws)
on CPU 4 with two warmup pairs and 16 measured pairs per case,
alternating order. Times are medians of process medians in ns/draw.
Lavapipe used one software worker.

| Driver | Offset | Exact binding | Common base | Faster pairs |
| --- | --- | ---: | ---: | ---: |
| Lavapipe | Fixed | 5,085.25 | 5,079.25 | 9/16 |
| Lavapipe | Alternating | 5,129.25 | 5,065.25 | 13/16 |
| RADV | Fixed | 980.50 | 972.00 | 8/16 |
| RADV | Alternating | 988.00 | 984.25 | 9/16 |

The alternating case improved on Lavapipe. RADV recording was close
in both cases. For gameplay we trained on both routes. Host feedback
applied without warnings and all seven translated libraries matched
by hash. Both builds used adaptive submissions and warm shader caches.
The table shows `1acc1f97` → common base. The last column counts binds
per frame on the new build only.

| Route | Common base ran | FPS | p95 ms | µs/draw | Binds/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 37.030 → 37.153 | 35.848 → 36.269 | 8.383 → 8.279 | 256.34 |
| Forest | First | 36.779 → 36.887 | 37.195 → 35.655 | 8.356 → 8.275 | 253.26 |
| Room | First | 38.635 → 38.518 | 30.643 → 30.696 | 8.600 → 8.414 | 181.31 |
| Room | Second | 38.837 → 39.045 | 30.336 → 29.975 | 8.509 → 8.433 | 176.16 |

The earlier probe averaged 852.42 and 542.93 binds per frame in
the forest and room respectively. Draw counts vary between runs.
We kept the change for fewer commands and lower draw time in all
four comparisons. Forest FPS increased slightly in both orders.
Room FPS and both routes' p95 moved in both directions. Only one
title was tested. The installed runner stayed unchanged.

All 9,600 comparison intervals exceeded 16.667 ms. Both checkpoint
hashes matched. No measured window compiled programs from SPIR-V,
skipped GPU operations, submitted stale work, timed out on sync or
dispatched a thread twice concurrently.

### Recording draws with uploaded textures

One instrumented forest run spent [4.35 ms per frame on texture
binding](#buffer-lifetime-during-draw-preparation). This includes
runtime work outside the renderer. A separate forest report counted
4,715,638 binding cache hits and 529,093 misses. The
[recording benchmark](development.md#timing-texture-descriptors) uses
five uploaded textures to approximate the number of bindings on a draw.
The shader does not sample them, so it measures descriptor preparation
and draw recording without adding texture fetches.

The renderer now takes the program's texture cache lock on the first
upload and releases it after resolving the descriptors. It also keeps
the descriptor set lock through replacement. Draws without sampled
render targets skip the second scan for pending writes and the lookups
for resolution scaling. Bindless lists still order their own targets.
A Lavapipe test changes one sampler and replaces a different upload
with a scaled target, then restores both. It checks the sampler cache,
the scale bit and the output color.

An initial version paired each borrowed cache with a texture revision.
That version took 2.5% longer in 24 paired trials. Keeping the revision
separate gave these results against `3d81686` with the benchmark added.

| Layout | Pairs | Before ns/draw | After ns/draw | Median paired reduction | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five textures | 24 | 1,766 | 1,709 | 2.9% | 19 |
| No textures | 12 | 1,546 | 1,527 | 2.1% | 8 |

Each pair alternated build order on CPUs 4–7 using Lavapipe with
`ECHORA_SUBMIT_ITEMS=1000`. Each sample was the median of ten batches
of 1,024 draws after a warm-up batch. The no-texture case shares the
descriptor set change. These results cannot isolate the texture lock's
contribution or establish an FPS gain on either saved route.

### Writing texture descriptors once

A graphics draw used to collect resolved textures in a temporary vector
and walk all stage descriptors again to assemble the writes. Vulkan
writes identify each binding explicitly. The renderer can append sampled
images and texel buffers directly to the final list in stage order.
Texture uploads still finish before ring reservation. The second pass
handles only uniform and storage buffers. Dynamic offsets keep Vulkan
binding order even when the stage lists them in a different order.

The [pixel test](development.md#timing-texture-descriptors) interleaves
two uniforms, a storage buffer, five sampled textures and one texel
buffer. A storage value of 0.5 halves the green channel. The test also
checks the sampler cache, the gap left by the texel buffer and the scale
bit when an upload changes to a render target.

We ran the five-texture and zero-texture recording tests on Lavapipe
with echora-gpu at optimization level 3 and `ECHORA_SUBMIT_ITEMS=1000`.
Each comparison alternated build order for 20 pairs on CPUs 4–7. Each
process measured ten batches of 1,024 draws after one warm-up batch.
The table gives the median of the process medians in ns per draw.

| Buffer metadata | Textures | Original | Revised | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Per draw | 5 | 1,699.25 | 1,666.25 | 15 |
| Per draw | 0 | 1,512.25 | 1,526.75 | 7 |
| Per program | 5 | 1,683.25 | 1,650.50 | 16 |
| Per program | 0 | 1,525.25 | 1,514.00 | 11 |

We kept the per-program version. It records stage, binding and storage
write-back requirements when linking the shaders. Each draw only plans
where to get the current bytes. Median paired time fell 2.8% with five
textures. The zero-texture control changed little at 0.4%. Six draw
tests passed with dynamic uniforms enabled and disabled under Vulkan
synchronization validation. Neither benchmark establishes a change in
frame rate or Radeon stability.

### Converting quads to triangles

Echora emits triangles ABC and ACD directly from each complete quad.
It used to collect every corner in a temporary 32-bit array first.
Copied indices retain their width. For draws without an index buffer,
the last vertex of the final complete quad determines whether 16 bits
suffice. The conversion rejects a vertex range that would wrap past
the end of the 32-bit addressable vertex set.

The first attempt appended six indices per quad. It took about five
times as long as the old code for large batches. Collecting fixed-size
arrays and flattening the allocation removed that regression for
indexed draws. Writing three pairs of 16-bit indices per quad did the
same for sequential vertices.

| Input | Vertices | Earlier ns/draw | Revised ns/draw |
| --- | ---: | ---: | ---: |
| Sequential from zero | 4 | 34.8 | 22.0 |
| 16-bit | 4 | 36.5 | 17.0 |
| 32-bit | 4 | 35.9 | 16.5 |
| Sequential from zero | 4,096 | 1,024 | 951 |
| 16-bit | 4,096 | 1,033 | 602 |
| 32-bit | 4,096 | 1,060 | 785 |

These are medians from 12 alternating pairs on one CPU core after a
warm-up pair. The [benchmark](development.md#testing-quad-conversion)
compares the conversion from `7c7ee2e` extracted into the same helper
with the revised implementation. It excludes guest reads, statistics,
bounds checks on the resulting triangles and Vulkan recording. Older
forest reports grouped instanced draws and quads together, so the
effect on frame time is unknown.

### Checking indexed draw ranges

The renderer used to reserve and upload the full supplied array and
pass the first index to Vulkan. A short array could let the draw run
into the next upload. Echora now checks the selected interval against
the supplied byte length before recording, including for shared
buffers. It advances the binding or copy source once and retains the
base vertex. A Lavapipe pixel test selects four 32-bit indices from a
declared 128 MiB guest range, verifies the 16-byte read and draws from
the last 16 bytes of a separate 32-byte shared buffer.

NVN usually supplies an exact range with first index zero. When it
must copy indices after checking for pending GPU writes, it now keeps
the writer serial for the wait. A test splits the input across two
files and puts the pending write in the second piece.

In 12 alternating pairs against `825bf98`, median shared draw recording
time was 4.96 µs before and 4.91 µs after on Lavapipe. The new version
won seven pairs with a median paired improvement of 0.07%, effectively
flat. This measures renderer recording only. It excludes the NVN lookup
and gives no evidence of a gameplay gain or a fix for Radeon device loss.

### Sharing uniform uploads within one draw

A diagnostic forest run counted 4,281,738 requests for 9,701,666,356
bytes of guest uniforms. Exact duplicate bindings accounted for
98,824,216 bytes. Another 458,671,204 bytes came from shorter bindings
that started at the same address as a longer one.

We tested one upload per identical range in a draw. A shorter binding
could share the longer upload only if the shorter length was a positive
multiple of 16. Otherwise the shader could see data where it expected
zero padding. The test on the Radeon changed the uniform between draws
and checked the pixel color and number of guest reads.

| Route | FPS | p95 ms | Uploads avoided | Total ring uploads | Ring bytes per draw |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.052 | 65.258 | 607,554 | 6,302,479 | 10,465 |
| Forest repeat | 22.082 | 63.571 | 618,552 | 6,353,346 | 10,502 |
| Room | 23.174 | 49.513 | 593,145 | 7,001,463 | 9,304 |
| Room repeat | 23.335 | 49.608 | 582,081 | 6,950,653 | 9,248 |

The [earlier repeats](#checking-global-shader-accesses) averaged
10,656 ring bytes per draw in the forest and 9,365 in the room. Ring
totals include other uploads. Most avoided copies were small. The new
averages of 22.07 and 23.25 FPS trailed the previous 22.20 and 23.29.
We restored the previous implementation because the additional work
to plan shared uploads did not produce a measurable gameplay gain.
All four runs used cached binaries throughout the measured windows
and recorded zero skipped GPU operations, stale submissions or sync
timeouts. Both checkpoints retained their checksums.

### Grouping consecutive bindings during replay

We intersected thread 6's `replay-observer` intervals with replay
and guest execution in three earlier diagnostic timelines. We used
the union of guest spans for threads 1 and 62–72 so simultaneous work
only counts once. The percentages refer to time inside those observer
intervals. Columns overlap and the traces include instrumentation costs.

| Route and presents | Observer ms | Replay active | Thread 85 in guest code | No guest code on 1 or 62–72 |
| --- | ---: | ---: | ---: | ---: |
| Forest 3,850–3,920 | 1,962.6 | 98.3% | 85.0% | 85.9% |
| Forest 3,900–3,930, separate run | 294.9 | 86.3% | 83.9% | 73.8% |
| Room 4,600–4,630 | 235.2 | 79.3% | 85.1% | 77.1% |

The [approach trace](#ladder-approach-trace) shows little overlap
between these waits and the main thread's guest code. Threads can
still be busy in host calls. We tested reducing queue lookups during
replay by advancing a local cursor across adjacent texture, uniform
and storage bindings. Each command still consumed its usual budget.

| Route | FPS | p95 ms | Replay s | Pool wait s |
| --- | ---: | ---: | ---: | ---: |
| Forest | 21.965 | 64.376 | 23.407 | 7.669 |
| Room | 23.297 | 49.932 | 33.276 | 8.687 |

Both runs fell within the [earlier FPS ranges](#checking-global-shader-accesses).
The forest reached 14.947 FPS on approach and 23.544 FPS thereafter.
All 2,400 intervals exceeded 16.67 ms. Neither run skipped GPU work,
submitted stale lists or timed out on sync. We removed the extra queue
path and kept the regression test for resuming mixed bindings across
two-command budgets.

### Borrowing commands during replay

In a forest timeline covering presents 4,170–4,230, replay occupied
29.01 ms per frame and guest execution on thread 85 occupied 26.72 ms.
They overlapped for 18.57 ms. Thread 6 spent 9.64 ms per frame waiting
for replay, including 7.96 ms while replay ran. These are intersections
of wall-clock intervals. Tracing changes the binding path, so we used
separate runs for throughput.

Replay now takes the queue's work list once per piece and borrows
commands directly from it. Nested lists still need to keep their caller
alive while inserting work at the front. A pending wait checks the
current list as well as other queues for a later fence. The queue gets
its remaining work back on a pause, a blocked wait or an error.

The [binding benchmarks](development.md#timing-queued-bindings) used
20 alternating pairs on one logical CPU after two warmup pairs. Each
entry is the median of the process medians for 65,536 commands. The
last column uses paired reductions. All three workloads were faster
in every pair.

| Bindings | Earlier µs | Borrowed µs | Median reduction |
| --- | ---: | ---: | ---: |
| Mixed | 933.9 | 788.7 | 15.4% |
| Vertex | 904.2 | 776.0 | 14.2% |
| Program | 973.7 | 834.2 | 13.7% |

The [previous Radeon runs](#reusing-dma-buf-imports-after-pool-release)
and the new runs used the same checkpoints.

| Route | Queue | FPS | p95 ms | Replay ms/frame | Thread 85 ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Earlier | 22.665 | 67.056 | 27.904 | 26.769 |
| Forest | Borrowed | 22.586 | 63.430 | 27.652 | 26.471 |
| Room | Earlier | 24.268 | 48.895 | 18.270 | 24.081 |
| Room | Borrowed | 24.414 | 46.849 | 18.420 | 23.748 |

The two changes in throughput were under 1% and in opposite directions.
Both p95 times fell in this pair. The new runs missed the 60 Hz budget
on all 2,400 intervals, with no skipped operations, stale submissions
or sync timeouts.

### Host feedback after queue changes

We used [host profile feedback](codegen-speed.md#profile-guided-host-builds)
from one forest run through present 4,600. We excluded collection from
the timings. The compiler optimized the runner, runtime and GPU crates.
We paired the new executable with the original translated libraries for
all four timed runs. The room was outside the training route.

| Route in run order | FPS | p95 ms | µs/draw | Replay ms/frame | Thread 85 ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Room | 25.768 | 46.611 | 9.610 | 15.798 | 22.220 |
| Forest | 24.113 | 60.126 | 9.326 | 23.136 | 25.014 |
| Forest | 24.338 | 59.186 | 9.328 | 23.289 | 24.663 |
| Room | 25.823 | 45.903 | 9.478 | 15.700 | 22.399 |

Against the [ordinary queue build](#borrowing-commands-during-replay),
mean FPS rose 5.7% in the room and 7.3% in the forest. Draw time fell
from 11.606 and 11.420 µs respectively. Guest workload also changed.
Thread 85 ran 60.16–60.36 billion instructions in the room compared
with 67.84 billion before. On the forest approach the two runs averaged
16.729 and 16.491 FPS, then 25.736 and 26.113 over the next 700 frames.

Room replay alone fit in 16.67 ms on average. All 4,800 complete frame
intervals exceeded that budget. No GPU operations were skipped and no
stale submissions or sync timeouts were reported. Both saved checkpoints
retained their checksums. The first forest run imported 22,339,584 new
DMA-BUF bytes during measurement. The other three reused existing imports
throughout their measured intervals.

### Feedback on selected guest regions

With the same profile-guided host, we tried compiler optimization
level 3 and profile feedback on eleven translated regions in the first
library. We selected the first eleven distinct regions in that library's
local symbol order. We collected counters for 721 functions on a separate
forest run and replaced only that library for timing.

| Route | FPS | p95 ms | Thread 85 instructions (billions) | Instructions/µs | Thread 85 ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Room | 24.664 | 47.540 | 75.975 | 1,989 | 23.878 |
| Forest | 23.891 | 60.658 | 42.659 | 2,116 | 25.206 |

Thread 85 ran more instructions per microsecond and more instructions
per frame on both routes. The room spent 10.016 s waiting before pool
release, up from 6.396–6.466 s. In the forest, 43 uniform updates waited
0.162 s in total for queued GPU reads. Both runs passed the replay
checks and missed the 60 Hz budget on every interval. Neither improved
on the host-only timings. We kept the original guest libraries.

### Single-slot binding replay

Two saved Radeon profiles ending at presents 4,600 and 5,600 counted
8,930,682 of 20,876,736 timed forest commands and 13,623,815 of
32,121,178 room commands binding one texture, uniform buffer or storage
buffer. These commands use six integer arguments at most. Replay now
copies the arguments directly from the queue and applies the binding
before taking a reference to the full list or checking for input waits.
Each command still consumes its own budget unit and selects the current
descriptor epoch. Array binds, profiling and frame capture retain their
usual processing. Memory pool finalization still waits for replay.

The [queue benchmark](development.md#timing-queued-bindings) runs
512 lists of 128 commands with 96 commands per piece. Each group of
eight contains three texture bindings, three uniform bindings, one
storage binding and one scissor. This deliberately exercises bindings
more often than gameplay. In 20 alternating pairs, the median of the
per-run medians fell from 1.194 to 0.996 ms per batch, with the revised
path faster in every pair. The benchmark excludes draws and GPU waits.
Gameplay FPS remains unmeasured on this build.

### Program bindings by stage

Each queue now keeps eight program slots. A bind updates only the
bits it names and stores the handle, original mask and command buffer
for diagnostics. Previously each selected bit copied the full command
into a string-keyed map. Draws and dispatches now index slots directly.
The program cache still checks the present, flush epoch and graphics
layout as before.

When a combined program stays bound to other graphics slots after a
fragment-only change, two programs may contain a fragment stage. The
old mesh resolver chose the last matching header in map iteration order.
It now visits the explicit fragment binding first, checks each remaining
graphics program once in slot order and keeps the first fragment stage.
A compute-only binding stays out of the search.

The [regression test](development.md#timing-queued-bindings) binds
all slots, replaces the graphics slots, then replaces the fragment
slot alone. It checks the actual selected mesh and fragment addresses
and restores the earlier queue state. A mask with only bit 8 set
leaves all eight slots unchanged. This verifies stage selection with
synthetic headers. We have no evidence tying it to a particular visual
defect or the Radeon fault.

Saved replay profiles recorded 515,067 program binds among 20,719,129
forest commands and 895,538 among 32,121,178 room commands. The CPU
benchmark uses 2,048 binds among 65,536 commands, cycling through masks
`0xff`, `0xdf`, `0x03` and `0x02`. The mask distribution is synthetic.
For each build we took the median of ten timed batches after three
warmups, then the median across 20 pairs in alternating order on one CPU.

| Replay mix | `ec854f0` ms | Revised ms | Faster pairs |
| --- | ---: | ---: | ---: |
| Program change every 32 commands | 1.318 | 1.000 | 20 of 20 |
| Original mix without program changes | 0.947 | 0.956 | 5 of 20 |

The control slowed by about 1%. These timings exclude shader
translation, draw execution and GPU waits. The net effect on gameplay
remains unmeasured.

### Vertex buffer bindings by stream

Two saved replay profiles counted 824,708 vertex buffer binds in
20,719,129 commands in the forest and 1,095,253 in 32,121,178 commands
in the starting room. Each bind cloned a command into a map. Draws
looked up a string key for each stream or each pulled attribute.

The queue now keeps the six integer arguments used by draws and
diagnostic dumps in a table indexed by stream. Slots 0 through 127
use a vector that grows on demand. Larger slot numbers use a sparse
map. The stream table belongs to the queue's render state. A regression
test pauses replay after two commands, switches queues, checks the
attribute address and extent, then resumes with an explicit zero
binding. It checks the saved state and dump arguments for both a
normal slot and slot 128.

We compared the [queued binding tests](development.md#timing-queued-bindings)
with `57b091d` on the same CPU over 20 pairs in alternating order.
Each entry is the median of 20 runs, each using ten timed batches of
65,536 commands after three warmups. The vertex variant replaces the
third texture bind in each group of eight with a vertex buffer bind.

| Batch | Previous ms | Revised ms | Faster pairs |
| --- | ---: | ---: | ---: |
| 8,192 vertex binds | 1.305 | 0.925 | 20 of 20 |
| Original mix without vertex binds | 0.953 | 0.949 | 13 of 20 |

Vertex binds make up 12.5% of the first test and about 3–4% of the
saved profiles. Neither test includes draw execution or GPU waits.
The effect on frame time and Radeon stability remains unmeasured.

### Tracking texture changes by stage

A texture handle change tells replay to rebuild the cached texture pool
entries for that shader stage. Looking up the counter used to require a
hash table both when updating a binding and when checking the cached
list. Stages 0 through 7 now use an array, matching their binding slots.
Other stage IDs retain independent counters in a map. Rebinding the
same handle with different trailing arguments leaves the counter alone.

We ran the [mixed replay benchmark](development.md#timing-queued-bindings)
on one CPU with the build order alternating over 25 pairs. The median
of the per-run medians fell from 964,845 to 897,906 ns per batch
(6.9%). The new build was faster in all 25 pairs. This measures the
counter updates during replay. The benchmark has no draws, so it
excludes the cache checks and gives no gameplay FPS estimate.

A separate 25-pair run of the deferred array test below changed median
times for 1, 4, 8, 16 and 32 handles from 48, 48, 51, 57 and 69 ns to
47, 46, 49, 56 and 67 ns per command, respectively.

### Reading deferred binding arrays

The forest and room profiles above counted 1,134,113 and 1,892,064
`BindTexturesDeferred` commands. Replay now waits for the requested
range, reads the whole array into space for up to 64 words and then
updates the slots. The common case checks the slot bounds once and
counts changed handles with one update per stage. Arrays that cross
slot 127 still use the extended slot map. Immediate commands retain
the values copied at recording time.

The [CPU benchmark](development.md#timing-queued-bindings) alternates
two arrays of different handles in a live guest view. Each row gives
median ns per command over 21 pairs with alternating build order.

| Handles | Previous ns | Revised ns | Faster pairs |
| ---: | ---: | ---: | ---: |
| 1 | 58 | 48 | 20 |
| 4 | 94 | 46 | 21 |
| 8 | 150 | 49 | 21 |
| 16 | 269 | 55 | 21 |
| 32 | 494 | 69 | 21 |

This isolates command execution with no pending GPU writes. The
profiles do not give the array lengths or the fraction of handles
that change in gameplay. A separate Vulkan test reads two distinct
handles from a pending buffer and leaves a third pending.

### Capturing uniform updates

One forest profile recorded 64,732 `UpdateUniformBuffer` calls.
Each command saved its data as little-endian words. Recording used
a temporary byte vector and replay rebuilt the bytes one at a time.
Echora now reads directly into zero-padded words. On little-endian
hosts replay borrows the requested bytes from those words. The
existing queue read wait still precedes the write and overlapping GPU
copies are still invalidated afterward.

The [CPU benchmark](development.md#testing-uniform-updates) captures
and executes each command using the same unaligned guest addresses.
The table gives median ns per update across 21 alternating pairs.
The revised build took less time in every pair at each size.

| Bytes | Previous ns | Revised ns |
| ---: | ---: | ---: |
| 256 | 264 | 124 |
| 4,095 | 2,630 | 912 |
| 16,384 | 8,324 | 1,713 |
| 65,536 | 32,174 | 5,641 |

The test changes the source after recording and checks both neighbors
of the destination. It also checks zero-length updates, the last word’s
padding, truncated captures and address overflow. The benchmark omits
GPU waits and does not establish the distribution of sizes in gameplay.

### Per-tap gathers from the texture pool

A `TLD4.PTP` instruction reads one component from four texels, each
with its own offset. The translator emitted these reads before checking
the numeric format of a texture selected by a runtime handle. That
always used the floating-point view. Echora now decodes the offsets
once and gathers from the selected view with its matching sampler.

In the [simulator test](development.md#testing-texture-gathers), the old
shader read the floating-point view
when the handle selected an unsigned image. The test now checks all
four words for unsigned, signed and floating-point images.
A separate Vulkan test on Lavapipe returned zero for a one-texel
`R16G16_UINT` image before the change and the expected `0x4321`
afterward. Signed and normalized readbacks also passed.

We scanned 7,679 saved shader windows through the end identified by
`sass::program_length`. Twenty-eight contained per-tap gathers, all
directly bound. The 208 instructions included 184 with half-precision
results and 24 with full-precision results.

A second error affected both binding modes.
[Mesa’s NAK compiler](https://raw.githubusercontent.com/chaotic-cx/mesa-mirror/main/src/nouveau/compiler/nak_nir_lower_tex.c)
packs the four displacements unchanged. As in
[Mesa’s NIR implementation](https://raw.githubusercontent.com/chaotic-cx/mesa-mirror/main/src/compiler/nir/nir_lower_tex.c),
Echora now takes component 3 of each separate
[Vulkan gather](https://docs.vulkan.org/spec/latest/chapters/textures.html#textures-gather).
That keeps all displacements relative to the same texel. Selecting
successive components had moved the first three samples twice.

On a 4×4 unsigned image with four marked texels, Lavapipe initially
returned zero for the first three and 0x4321 for the fourth. The fix
returned 0x4321 for all four. The regression test now varies integer
values by position to catch ordering errors too. The simulator returns
104, 106, 101 and 109 for the unsigned case with a base value of 100.
Both full and packed half-precision Vulkan readbacks passed.

These tests do not explain the forest lighting difference or device loss.

### Combining adjacent texture reads

The four offsets in a per-tap gather sometimes describe a 2×2 square
in row order. When the translator can prove both packed words are
exactly those constants, it emits one ordinary gather and reads lanes
3, 2, 0 and 1. For other offsets it keeps the four separate gathers.
An integer multiply-add with both factors zero now preserves the
addend's value directly, so an immediate loaded this way can also
establish the pattern. Any carry is still added afterward.

We translated the same 28 saved windows before and after the change.
Of 208 per-tap gathers, 95 used the square pattern and 113 retained
separate reads. The generated modules contained 547 `OpImageGather`
instructions in total, down from 832. All 28 modules passed
`spirv-val --target-env vulkan1.3` in both builds. The
[readback tests](development.md#testing-texture-gathers) check the
order of all four texels on Lavapipe.

The counts describe the emitted shaders. They do not account for how
often the game runs each instruction or what the driver optimizes.
We have no gameplay timing for this change.

### Keeping unchanged offsets across conditional instructions

A conditional instruction used to make the translator forget all known
register values, including texture offsets it left alone. Echora now
keeps the values that the instruction cannot change. A conditional
write still forces a reload after the two paths meet. The translator
tags cached values with the scope in which they were computed, so it
can resume an earlier scope without walking the whole table.

On the same 28 stages, 150 of 208 per-tap gathers now use a single
gather. The other 58 still issue four each. This reduced the emitted
gather count from 547 to 382. A version that walked the table after
each conditional produced byte-identical modules for these stages.
Median translation times over 12 runs in rotating order were 145.6 ms
on `1e4d74b`, 212.7 ms with the table walk and 113.0 ms with scopes.

All 7,679 captured stages translated and passed SPIR-V validation for
Vulkan 1.3. Across six [paired runs](development.md#testing-texture-gathers)
in alternating order on one CPU, median translation time for this set
fell from 4.872 to 4.119 seconds (15.4%). The revised build was faster
in all six pairs. Total output fell from 320,180,341 to 315,729,297
SPIR-V words. This excludes file I/O and driver compilation. It does
not measure shader execution time, gameplay FPS or device stability.

### Packing texture scaling flags directly

Graphics and compute shaders read up to 128 texture scaling flags
from the first 16 bytes of a 32-byte push constant block. We now
write the bits directly as we visit each binding. This removes the
temporary vector and stops texture lookups at the end of the mask.
The regression test checks the word boundaries, the 128th flag,
the untouched image bits, the scale factor at byte 24 and the first
unused binding.

| Saved route | FPS | p95 ms | Draws | Replay s | Pool wait s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.158 | 63.546 | 1,104,264 | 23.356 | 7.364 |
| Room | 23.316 | 49.390 | 1,373,647 | 32.929 | 8.543 |

These are single runs after removing the grouped binding experiment.
Both are within the earlier range. The first 100 forest intervals
averaged 15.783 FPS and the remaining 700 averaged 23.515 FPS.
Both windows used cached shader binaries throughout. All 2,400
intervals exceeded 16.67 ms. There were zero skipped GPU operations,
stale submissions or sync timeouts. Both save checksums matched.

The replay thread alone spent about 29.2 ms per forest interval and
20.6 ms per room interval in replay pieces, including time waiting
inside those pieces. At 60 FPS the entire 800-frame forest window
would take 13.33 seconds and the 1,600-frame room window 26.67 seconds.
Guest work overlaps replay, so adding pool waits to replay time would
count some time twice.

### Comparing shader windows on AVX2

The runtime compares guest memory with cached shader code and texture
shadows. In the [replay profile](#replay-during-memory-pool-waits),
guest memory comparisons accounted for 2.02% of samples during pool
waits. The AVX2 path now tests four 32-byte comparisons with one mask.
It still checks every byte, including the last partial vector, and
never loads beyond the requested range. The test changes each of the
first 257 bytes in turn and checks unaligned ranges crossing pages.

A local release harness compared matching buffers at offsets 3 and 7.
Each pass compared 128 MiB. Rotating inputs advance by 256 KiB in
64 MiB. Times are nanoseconds per comparison in run order.

| Address | Bytes | Previous | Grouped | Grouped | Previous |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 4,096 | 65.2 | 49.7 | 51.2 | 62.4 |
| Fixed | 262,144 | 4,343.5 | 4,095.4 | 4,113.5 | 4,404.8 |
| Rotating | 4,096 | 125.8 | 113.7 | 117.8 | 121.4 |
| Rotating | 262,144 | 14,009.1 | 10,295.3 | 10,252.9 | 11,579.2 |

The forest ran at 22.091 FPS with a 64.713 ms p95 and 23.501 seconds
of replay. The room reached 23.526 FPS with a 48.825 ms p95 and
31.667 seconds of replay. Both windows used cached shader binaries.
Neither run skipped GPU work, submitted stale lists or timed out on
sync. All 2,400 intervals exceeded 16.67 ms. One pair cannot establish
a gameplay speedup.

### Retrying unavailable texture pool views

Texture pool cache keys include the image revision and layout. They
deliberately omit the upload bytes so the host can release them once
Vulkan has the image. On a cold renderer a reference with released
texels could leave both the 2D and array views null. The pool cached
that incomplete descriptor list and the corresponding entry. Supplying
the same revision with its bytes then left the 2D descriptor missing.

We reproduced this sequence on Radeon in
`resolved_pool_entry_reuses_descriptors_without_retaining_host_texels`.
After the fix it counts two initial failures, creates the missing 2D
descriptor on the next bind and still releases the host bytes. Neither
cache stores an incomplete result. Other fully resolved entries remain
eligible for reuse. The initial bind still leaves unavailable views null.

| Route | FPS | p95 ms | Replay s | Entries reused | Views unavailable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.280 | 63.829 | 23.073 | 977,643 | 0 |
| Room | 23.495 | 49.453 | 32.440 | 1,012,460 | 0 |

These single runs used cached shader binaries in both windows. The
forest ran at 15.647 FPS on approach and 23.717 FPS thereafter. Across
2,479,925 draws neither window hit the failure tracked by
`stat: texture pool views unavailable`. The test establishes the
correction, but the routes show no evidence linking this failure to
the reported foliage defects. All 2,400 intervals exceeded 16.67 ms.
Neither route skipped GPU work, submitted stale lists or timed out on
sync. Both checkpoint checksums matched.

### Counting allocated descriptor sets

The renderer used to charge a descriptor set and all its bindings
when reserving space before a draw. If the draw reused a set, that
reservation still counted toward the pool limit. If allocation needed
a new submission slot, the previous slot got the charge. We now check
capacity before uploads and count a set in the slot that allocates it.

Compute dispatches used to resolve texture and texel buffer views twice.
The first pass now prepares all image and texel buffer descriptors,
including layer selection and swizzles. The renderer allocates the set
before copying uniforms and storage into the ring, so an image upload
or allocation that flushes work cannot split those copies across slots.

The Radeon triangle test checks that two reuses leave the allocation
counts unchanged. The compute readback test checks one set with one
uniform and one storage buffer, the reset after submission and the
resulting bytes.

We also tried holding the graphics program's texture cache lock across
the descriptor walk and keeping its last-set lock through replacement.
The two trials below label that version “Longer locks”. Both versions
include the accounting and compute changes.

| Route | Locks | FPS | p95 ms | Sets reused | Replay s | Pool wait s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Longer locks | 21.844 | 63.529 | 646,907 | 23.863 | 7.633 |
| Forest | Longer locks, repeat | 21.980 | 67.286 | 647,189 | 23.680 | 7.855 |
| Forest | Original | 22.100 | 67.064 | 646,427 | 23.216 | 7.841 |
| Room | Longer locks | 23.415 | 48.338 | 739,442 | 32.552 | 8.473 |
| Room | Longer locks, repeat | 23.392 | 48.112 | 737,953 | 32.782 | 8.509 |
| Room | Original | 23.181 | 49.506 | 738,354 | 32.357 | 9.095 |

Three SPIR-V programs took 311 ms to create in the first forest window.
All other measured windows used cached binaries throughout. The original
lock scope gave 14.801 FPS over the first 100 forest intervals and
23.775 FPS over the last 700. The lock experiment showed no consistent
benefit across routes, so we kept the original scope. The [previous
build](#retrying-unavailable-texture-pool-views) reached 22.280 and
23.495 FPS. These results establish no gameplay speedup.

Across all six windows we saw zero mid-draw descriptor pool overflows,
unavailable pool views, skipped GPU operations, stale submissions or
sync timeouts. All 7,200 intervals exceeded 16.67 ms. Both checkpoint
checksums matched.

### Replacing a full descriptor pool

A graphics draw uploads uniforms and storage before it knows whether
it can reuse the previous descriptor set. If Vulkan reported a full or
fragmented pool despite the initial capacity check, the renderer flushed
and retried allocation. That flush could reset the upload ring while
the draw still held offsets into it.

A [forced allocation failure](development.md#testing-descriptor-pool-recovery)
on Lavapipe advanced the recording serial from 6 to 7 before the fix.
Echora now replaces just the descriptor pool. The old pool stays live
until the submission finishes. Both pools count against the same
submission budget, and a second exhaustion returns an error. The test
keeps the serial unchanged and verifies pixels drawn with both pools,
with dynamic uniforms enabled and disabled. The six Radeon windows
above recorded no such failures. This test establishes no connection
to the device losses.

We also revisited the longer texture and descriptor cache locks above.
For six unchanged uploaded textures, median recording time dropped
from 1,226 to 1,221.5 ns on Lavapipe and improved in 12 of 20 pairs.
We kept the original lock scope.

Disabling dynamic uniforms forced new sets in the indexed draw test.
Writing a single descriptor set handle directly into a stack variable
instead of allocating a vector took 6,555 versus 6,570 ns per draw
and won 11 of 20 pairs. Keeping up to 12 descriptor writes on the stack
as well took 6,574 versus 6,584 ns and won 13 of 20 pairs. Both trials
alternated run order. Neither result justified changing the normal
allocation path.

### Private pool page bounds and the second forest fault

A diagnostic build of `d09c6c9` recorded memory pool lifetimes and
address lookups during replay waits. It stopped at present 3,893
on the ladder route with a Radeon GPU virtual memory read fault.
The [previous failure](#replay-during-memory-pool-waits) occurred
at the same present on a different build. The shader alignment checks
were active in this run and the earlier program reuse experiment was
absent. We stopped the series and excluded the failed run from FPS
comparisons. The rebuilt control matched its previous SHA-256.

| At device loss | First run | Second run |
| --- | ---: | ---: |
| Guest thread reporting the error | 1 | 62 |
| Draws since present 3,800 | 198,650 | 199,578 |
| Dispatches | 13,990 | 13,969 |
| Submissions | 2,468 | 2,472 |
| Page table pools mapped | 92 | 92 |
| Page table pools unmapped | 91 | 89 |

Both errors surfaced at queue submission. Neither report identifies
the GPU command responsible. In 92 complete wait records from presents
3,800 through 3,892 on the second run, each pool had 11,169,792 bytes,
flags 0x24 and a lifetime of one present. We saw no direct address
lookup through `pool_for` into those pools during the waits. This
does not cover indirect shader accesses through the GPU page table,
so the runtime still waits before retiring a pool.

We separately reproduced a page size mismatch with a private pool.
The shader page table exposes 4,096 bytes at a time. The renderer
allocated only 32 bytes for a 17-byte pool. A bounded Radeon readback
returned 32 bytes before the fix. We now round private GPU storage up
to the next page boundary while keeping the guest allocation size.
The same test reads 4,096 bytes with the first 17 intact and all
remaining bytes zero, even when adjacent guest memory contains nonzero
bytes. The host-visible pools observed during the waits are already
page aligned and use a different path.

After removing the diagnostic counters and fixing private pool sizes,
the new runner completed both routes. The new `private pool padding bytes`
counter recorded zero in both windows. The readback test demonstrates
the fix, but the device loss remains unexplained.

| Route | FPS | p95 ms | Draws | Replay s | Pool wait s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Room | 22.805 | 50.009 | 1,376,027 | 33.676 | 10.002 |
| Forest | 22.101 | 64.201 | 1,098,812 | 23.410 | 7.747 |

The forest reached 15.202 FPS over the first 100 intervals and 23.633
over the last 700. The [previous room pass](#counting-allocated-descriptor-sets)
averaged 23.181 FPS and recorded 9.095 seconds of pool waits. There
was no measurable speedup. All 2,400 intervals exceeded 16.67 ms.
Neither route recorded skipped GPU work, stale submissions, sync
timeouts or unavailable pool views. Both save checksums matched.

### Page mappings before submission

A Radeon test recorded a page table read, then filled an unmapped slot
before submission. The old path modified the same buffer, so an earlier
draw could see the new allocation. The renderer now gives later commands
a new table in this case. The test checks that the original slot stays
zero and that an unchanged mapping still reuses the table.

| Route | FPS | p95 ms | Tables copied for recorded reads | Replay s | Pool wait s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Room | 23.283 | 49.295 | 3 | 33.523 | 8.846 |
| Forest | 21.889 | 65.951 | 115 | 23.610 | 7.779 |

The forest averaged 14.983 FPS for the first 100 intervals and 23.432
for the remaining 700. Present 3,893 took 99.171 ms. The earlier failed
runs recorded zero and four in-place extensions respectively during
their measured windows. The test confirms the mapping change but does
not establish the cause of either fault. Both routes completed without
skipped GPU operations, stale submissions, sync timeouts or missing
texture views. Both save checksums matched.

With `ECHORA_HANG_MARKERS` set to a file path on supported hardware,
the first command failure now records marker context and the last
completed submission even if the error arrives before a fence timeout.
A test simulates a submission error followed by a teardown error and
checks that the first report survives. Markers indicate GPU progress
and cannot identify the faulting instruction. They were off for both
timed runs.

### Reusing draw input checks

We tried caching the newest submission that might write each draw input.
The cache held 32 exact guest ranges. Mapping changes discarded all
entries, and every new write invalidated the answers even within one
submission. The baseline was `8afcb74`. Each repeat used the same
experimental binary as the preceding cached run.

| Route | Build | FPS | p95 ms | Replay s | Cache hits | Shared span lookups |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Room | Baseline | 23.283 | 49.295 | 33.523 | 0 | 17,952,495 |
| Room | Cached | 22.914 | 50.266 | 34.105 | 10,826,409 | 7,232,985 |
| Room | Repeat | 23.209 | 50.567 | 32.888 | 10,762,702 | 7,218,216 |
| Forest | Baseline | 21.889 | 65.951 | 23.610 | 0 | 14,634,829 |
| Forest | Cached | 22.186 | 63.806 | 23.321 | 8,964,183 | 5,626,581 |
| Forest | Repeat | 21.668 | 70.757 | 23.757 | 9,133,813 | 5,597,233 |

The first cached forest run spent 85 ms compiling one program from
SPIR-V. The repeat compiled none and still ran slower than the baseline.
The room repeat saved 0.635 seconds of replay time but ended slightly
below baseline FPS. Both routes avoided about 60% of shared span
lookups without a consistent frame time improvement. We removed the
cache. All four experimental runs finished without skipped GPU work,
stale submissions, sync timeouts or missing texture views.

### Private pools sharing a storage base

A Radeon regression test maps one page followed by two pages from the
same guest storage at different GPU addresses. Mapping the second pool
retired the first buffer. The first entry in the new table still pointed
at that retired buffer. The test inspects the addresses without running
a shader through them.

The pool index now chooses the largest private backing size at each
storage base before emitting any addresses. Each direct or virtual
mapping retains its own length. When the common size changes, the
affected mappings are rebuilt. The page table now binds the allocation
by its own base instead of searching for any pool covering those bytes.
The test confirms that both mappings start at the live buffer and the
second page follows it by 4,096 bytes.

| Route | FPS | p95 ms | Draws | Replay s | Pool wait s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Room | 23.178 | 49.718 | 1,371,270 | 32.960 | 9.321 |
| Forest | 22.022 | 65.107 | 1,096,511 | 23.192 | 7.820 |

Neither measured window recorded a private mapping sharing a larger
buffer. This leaves the Radeon fault at present 3,893 unresolved.
The forest reached 15.124 FPS on approach and 23.557 afterward. Its
slowest frame took 108.117 ms at present 3,890. All 2,400 intervals
exceeded 16.67 ms. Replay alone averaged 20.60 ms per room frame and
28.99 ms per forest frame. Pool waits overlap replay and cannot be
added to those times. Neither run recorded skipped GPU work, stale
submissions, sync timeouts, missing views or SPIR-V compilations.
Both save checksums matched.

### Alternating graphics descriptor sets

We compared `2733fcb` with a cache holding four sets per program during
one submission. A Radeon test changed a uniform range from 16 bytes to
32 and back to 16 with a different color. The third draw reused the
first set with new dynamic offsets and produced the expected pixel.

| Route | Extra hits beyond the last set | Baseline µs/draw | Four sets µs/draw | Baseline FPS | Four sets FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 29,189 | 11.721 | 12.173 | 22.022 | 21.690 |
| Room | 31,230 | 12.920 | 13.322 | 23.178 | 23.329 |

Replay time increased by 0.47 seconds in the forest and 0.31 seconds
in the room. We restored the single-set path before the texture tests.

### Checking the texture range once

For live contiguous textures larger than 16 KiB, the replay worker now
checks the guest address range once before copying the same 256 chunks
of 64 bytes. It still reads the texture each time. Short reads, checked
memory and ranges outside the live view retain their previous handling.
A test compares the resulting hashes against individual reads at three
unaligned starts, including a texture ending at the mapping boundary.
The tests for unreadable chunks and stale scratch data also passed.

The baseline used `2733fcb`. The new build ran forest then room, followed
by room then forest. Texture time is part of replay. Pool waits overlap
replay on another thread.

| Route | Build | FPS | p95 ms | Texture checks | µs/check | Texture s | Replay s | Pool wait s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Baseline | 22.022 | 65.107 | 448,033 | 3.000 | 1.344 | 23.192 | 7.820 |
| Forest | One check | 22.284 | 63.931 | 450,607 | 2.747 | 1.238 | 22.976 | 7.109 |
| Forest | Repeat | 21.167 | 75.261 | 464,838 | 2.755 | 1.280 | 24.765 | 9.081 |
| Room | Baseline | 23.178 | 49.718 | 629,728 | 3.010 | 1.895 | 32.960 | 9.321 |
| Room | One check | 23.279 | 48.549 | 630,108 | 2.743 | 1.729 | 32.531 | 9.620 |
| Room | Repeat | 23.246 | 49.463 | 632,098 | 2.757 | 1.743 | 32.611 | 9.145 |

The forest repeat recorded 1,142,592 draws and 41.65 billion guest
instructions on thread 85, up from 1,095,217 draws and 36.13 billion
instructions in the first run. The approach fell from 15.509 to 13.299
FPS even as time per texture check stayed within 0.01 µs. The change
consistently reduced texture check costs but showed no reliable FPS
gain across both routes.

All six runs completed without skipped GPU operations, stale submissions,
sync timeouts, missing texture views or SPIR-V compilations in the timed
windows. The save checksums matched. Pool waits and draw counts vary
between runs, so changes in average FPS cannot be attributed to the
texture checks alone. The intermittent Radeon fault remains open.

### Submission failures before presentation

The windowed renderer waits for the submission worker to return before
presenting the frame. When that wait reported an error, the renderer
returned it to the presenter but could still begin recording another
command buffer. It now preserves the first failure immediately, stops
further recording and reports GPU progress when markers are enabled.

A Radeon test submitted a real marker, waited for completion and then
simulated a worker failure. Before the change, the next recording call
succeeded. Afterward it returned the original failure and the report
included marker 1 of 1 with the expected draw label. No actual device
loss was induced. The earlier forest failures were headless and did
not use this presentation path.

A separate headless forest run with [progress markers](development.md#radeon-progress-markers)
at the top of the pipeline completed through present 4,600 without a
stall report, skipped operations, stale submissions or sync timeouts.
We excluded that diagnostic from the FPS averages.

### Vulkan submission on the spare core

On a Ryzen 7 5800X3D running the saved forest route, Linux showed
`guest-worker-0`, `echora-submit` and `nvn-release` all restricted to
CPUs 1 and 9. Those are two hardware threads on one physical core.
The [worker placement](#separate-physical-cores-for-guest-workers)
already left CPUs 0 and 8 available for helpers. The Vulkan submission
thread now starts on that pair. Guest workers, command list cleanup
and replay retain their previous placement. We checked the effective
masks in the host's thread status files. Replay stayed on CPUs 7 and 15.

The table follows run order on one binary with the RX 9070 XT.
`ECHORA_SUBMIT_CORE=0` restores inherited placement. The approach covers
the first 100 forest intervals. Spans count shared memory ranges held
per submission. Submission time includes waiting for the queue lock
and the call to `vkQueueSubmit` on the submission thread. It overlaps
replay and cannot be added to frame time.

| Route | Placement | FPS | p95 ms | Approach FPS | Submissions | Spans/submit | µs/submit | Replay s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Spare | 22.397 | 62.702 | 16.038 | 14,825 | 97.0 | 314.5 | 23.519 |
| Room | Spare | 23.585 | 48.692 | — | 21,443 | 95.0 | 259.9 | 33.004 |
| Room | Inherited | 23.616 | 48.330 | — | 21,326 | 99.0 | 288.9 | 32.394 |
| Forest | Inherited | 22.213 | 64.324 | 15.253 | 14,777 | 97.0 | 357.6 | 23.268 |
| Forest | Inherited | 22.321 | 63.082 | 15.662 | 14,737 | 140.0 | 412.7 | 23.038 |
| Forest | Spare | 22.342 | 64.650 | 15.549 | 15,002 | 98.0 | 325.3 | 23.655 |

With 97 shared spans per submission in both runs, the forest cost fell
from 357.6 to 314.5 µs per submission. The inherited run also compiled
one shader in 113 ms. Neither forest repeat compiled a shader, but
their span counts differed, so the larger timing difference cannot be
ascribed to placement alone. The room cost fell from 288.9 to 259.9 µs
per submission. The room frame rate barely changed and replay took
longer in all three pairs. We kept the placement for the reduction in
submission time. The forest repeat still took 95.668 ms at present
3,893, where two earlier builds lost the Radeon device.

All six comparisons finished without skipped GPU operations, stale
submissions, missing texture views or sync timeouts. Both checkpoint
checksums matched. No interval met the 16.67 ms budget.

### Vulkan batch sizes on the saved routes

We changed `ECHORA_SUBMIT_ITEMS` with the submission thread on the
spare core. The limit counts draws and dispatches. A dependency or a
full upload buffer can still end a batch earlier. The 100-item rows use
the first runs from the [placement comparison](#vulkan-submission-on-the-spare-core).
The same binary then ran both routes at 160 and both at 64.

| Route | Limit | FPS | p95 ms | Submissions | Spans/submit | Slot reuse s | Pool waits s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 64 | 22.209 | 66.160 | 20,573 | 117.0 | 0.644 | 7.654 |
| Forest | 100 | 22.397 | 62.702 | 14,825 | 97.0 | 0.250 | 7.539 |
| Forest | 160 | 21.566 | 66.552 | 11,259 | 100.0 | 0.028 | 8.596 |
| Room | 64 | 23.396 | 48.439 | 28,142 | 96.0 | 0.941 | 9.047 |
| Room | 100 | 23.585 | 48.692 | 21,443 | 95.0 | 0.120 | 8.227 |
| Room | 160 | 23.680 | 48.016 | 17,472 | 96.9 | 0.007 | 9.201 |

At 160, the room gained 0.095 FPS but the forest lost 0.831 FPS.
The forest spent 0.22 seconds less waiting to recycle submission slots
and 1.06 seconds more waiting for replay before releasing memory pools.
These waits overlap other work. At 64, both routes spent longer waiting
for slots and neither improved average FPS. The forest also held more
memory ranges per submission in that run. We kept the default of 100.

The four additional runs finished with no shader compilations from
SPIR-V, skipped GPU operations, stale submissions, missing views or
sync timeouts in the measured windows. Both save checksums matched.

### Forest device loss before the timing window

A forest diagnostic on `e1cf0a7` with `ECHORA_SPAN_LOG=1` recorded 75
samples from present 3,800 onward. Four showed 117 individual imports
and 71 showed 118. The submission counter averaged 159 shared ranges
including packed groups. The run completed at 22.503 FPS. Logging was
enabled, so this run is separate from the placement comparisons.

We tried allowing a page table rebuild when 12 imports of at most
16 MiB each had survived 2,048 submissions. The existing threshold
was 128 long-lived imports. The Radeon import test preserved offsets
and kept a newer range independent. The gameplay run then stopped
at present 3,314 with a GPU virtual memory read fault. Device loss
surfaced at queue submission while handling an instanced indexed draw.
The reporting call does not identify the faulting command.

The failed report recorded 424 table builds, including 404 patches.
The 20 full builds comprised one initial build, three after a dropped
span and 16 after joining spans. None was attributed to packing stable
imports. Other builds packed 742 imports into 34 groups. The counters
do not establish that the changed threshold caused the fault. The two
[earlier failures](#private-pool-page-bounds-and-the-second-forest-fault)
occurred at present 3,893, after the profiling reset. Their counters
cover different intervals.

We stopped the series before the room run and excluded the failed trial
from FPS comparisons. Reverting the experiment and rebuilding restored
the earlier runner's SHA-256. Both checkpoint checksums matched.
The [page table check](development.md#checking-gpu-page-mappings)
was added afterward. Tests on software Vulkan checked retired buffers
and the CPU tests covered holes, overlapping allocations, short ranges,
adjacent ranges and address overflow. The failure remains unresolved.

### Page table checks on Radeon

On `86b6a18`, we enabled `ECHORA_CHECK_PAGE_TABLE=1` and top-of-pipe
progress markers inside render passes on the RX 9070 XT. We compared
the counters after the profiling reset on each route.

| Route | Presents | Tables checked / built | Diagnostic FPS |
| --- | --- | ---: | ---: |
| Forest | 3,800–4,600 | 1,026 / 1,026 | 20.796 |
| Room | 4,000–5,600 | 1,627 / 1,627 | 23.109 |

Both runs completed without device loss, skipped operations, stale
submissions or sync timeouts. No check found an uncovered page.
The check cannot detect a later change to a submitted mapping or
prove that a shader used a valid offset. The intermittent fault remains
open. We exclude these runs from performance comparisons because both
the table scans and the markers add work.

### Reusing Vulkan descriptor update storage

We tried keeping the temporary vector of Vulkan descriptor writes
between draws. A test verified that the allocation survived even a
draw with no writes and that no old bindings survived. The first pair
ran forest then room. The second ran room then forest.

| Route | Trial | FPS | p95 ms | Replay s | µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 22.473 | 64.046 | 23.515 | 11.915 |
| Forest | Repeat | 22.271 | 68.783 | 24.096 | 11.649 |
| Room | First | 23.397 | 49.134 | 33.698 | 13.217 |
| Room | Repeat | 23.284 | 49.810 | 33.707 | 13.304 |

The forest average of 22.372 FPS matched the earlier spare-core
average. Both room runs took longer per draw than the earlier
12.953 µs and fell below 23.585 FPS. The runs differ in draw count
and guest work. We dropped the experiment for lack of a consistent
gain. All these draw timings used the old per-call rounding.

### Draw timing and the frame budget

Draws now increment a counter and add elapsed time directly, avoiding
two map updates and a second backend lookup after recording each draw.
The report converts the total to microseconds once. Three 1.8 µs calls
now contribute 5 µs instead of 3. The Radeon timing test also verified
that a reset discards the previous fractional time and draw count.

With normal settings and the single-set path, both routes missed the
16.667 ms budget on every measured frame. The last three columns are
milliseconds per frame. Draw time is part of replay. The busiest guest
thread overlaps replay and its elapsed time includes descheduling.

| Route | FPS | p95 ms | Guest | Replay | Draws |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.371 | 64.807 | 26.485 | 29.006 | 16.791 |
| Room | 23.217 | 49.336 | 25.090 | 20.413 | 11.291 |

The forest approach averaged 15.519 FPS for 100 intervals, followed
by 23.877 FPS for 700. Across the full window the renderer handled
1,094,229 draws. Even eliminating all other replay costs would leave
draw recording alone just over budget. In the room the busiest guest
thread exceeded the budget by 8.42 ms per frame. Relative to the
earlier spare-core comparison, forest FPS was flat and room FPS was
lower by 0.368. This pair establishes a timing baseline without
demonstrating a frame rate improvement.

Neither run reported skipped GPU work, stale submissions, sync
timeouts or SPIR-V compilations. Both checkpoint checksums matched.

### Buffer lifetime during draw preparation

We profiled the forest on `11778e3` with `ECHORA_GPU_TIME=1`. Texture
binding was the largest measured draw phase at 4.352 ms per frame.
Recording renderer commands took 2.092 ms and uniform binding took
1.270 ms. The instrumented run reached 21.897 FPS. These timers add
overhead, so use the [normal run](#draw-timing-and-the-frame-budget)
for FPS comparisons.

We tried skipping target shape and format checks when the current
index showed no target or mip at the sampled address. The Radeon
tests passed, including an upload that became a target alias. The
profile run then lost the device at present 2,704, before the 3,800
start. RADV reported a GPU virtual memory read fault from TCP.
Queue submission reported device loss during an instanced indexed
draw. The report contained 426 table builds, 408 of them patches.
The current CPU table check printed no discrepancy. Per-build checks
and progress markers were off. We stopped hardware runs, reverted
the experiment and excluded the failed trial from timing results.

Inspection found a separate lifetime problem. Resolving later inputs
can replace an earlier buffer or supersede an import. A submission
during preparation could then free the original buffer before the
consumer was recorded. The regression test reproduced early retirement
on software Vulkan by replacing a 4 KiB allocation with an 8 KiB one
and completing an intervening batch. It inspected ownership without
issuing a command against the released buffer.

The renderer now holds these buffers until it can retire them with
the consumer's slot. A second test covers an import superseded during
preparation and an idle flush. The [tests and counter](development.md#buffer-lifetime-during-command-preparation)
track this specific lifetime issue. The failed run does not establish
that it caused the Radeon fault. The follow-up runs are below.

### Radeon checks after the buffer lifetime fix

Both lifetime tests passed on the RX 9070 XT at `60a9209`. We ran the
room then the forest with page checks and top-of-pipe progress markers
inside rendering passes. Both routes finished without device loss,
skipped GPU operations, stale submissions or sync timeouts.

| Route | Diagnostic FPS | Page tables checked / built | Buffers held during preparation |
| --- | ---: | ---: | ---: |
| Room | 22.801 | 1,631 / 1,631 | 0 |
| Forest | 21.003 | 997 / 997 | 0 |

These counters cover the timing windows. The profiling reset discards
the loading phase, including presents 2,704 and 3,314 where two earlier
runs failed. A clean run cannot establish whether the fix prevented
a failure there. Leave diagnostics off for performance comparisons.

### Texture changes beside unreadable pages

The upload reader fills missing pages with zeroes. The cache check
used to discard an entire 64-byte sample when any of its bytes were
unreadable. On `cd84c77`, changing the last readable byte of a four-byte
texture starting two bytes before a gap left its fingerprint unchanged.

After a failed full read of at most 16 KiB, Echora now reads only the
requested bytes, one page fragment at a time. It hashes those bytes
with a readability bit per 64 bytes. For larger textures, a failed
sample straddling a page boundary retries the two parts separately.
The regression checks both sides of a gap for six sizes from 4 bytes
to 64 KiB. It also restores the changed byte and checks the old hash.

The fully mapped AVX2 path still reads all 256 positions. For textures
through 1 MiB, the largest offset numerator fits in 32 bits. Using that
width reduces the arithmetic for both prefetches and reads. Here are
median ns per check in an optimized standalone harness compiled from
the two sampling functions with release dependencies. Eight pairs
alternated order on one CPU. Each run used the [manual benchmark's](development.md#testing-texture-cache-checks)
nine passes of 2,048 live or 128 checked reads.

| Storage | Size | Previous ns | Revised ns |
| --- | ---: | ---: | ---: |
| Live | 4 KiB | 144 | 145.5 |
| Live | 16 KiB | 482 | 479.5 |
| Live | 64 KiB | 685 | 672.5 |
| Live | 128 KiB | 707 | 697.5 |
| Live | 1 MiB | 713 | 703 |
| Half missing | 64 B | 5,792.5 | 66 |
| Half missing | 4 KiB | 3,469 | 165 |
| Half missing | 16 KiB | 3,440 | 561 |

The large savings apply to failed reads in checked memory. The
fully mapped results are close. Neither the frequency of partial
reads in gameplay nor a connection to a visible artifact or the Radeon
fault has been established.

### Checking changed texture bindings

When one texture changes, replay compares its key directly with each
cached texture and render target. When both have the same key, one
comparison suffices. A single changed storage address needs only a
range check. Multiple addresses still use a sorted search, including
the old and new locations of mip levels. All queues discard bindings
that refer to a changed object or cover one of those addresses.

The [CPU benchmark](development.md#timing-texture-binding-eviction)
compared this change with `bb87266` in 12 pairs, alternating run
order. Each scan started with 512 bindings whose target and texture
keys matched. One changed address overlapped a binding. The benchmark
checked and replaced that binding after every scan. Times include
preparing the changes and restoring the cache.

| Changed objects | Before (µs) | After (µs) | Median paired reduction | Faster pairs |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.92 | 2.69 | 31.5% | 12/12 |
| 2 | 4.00 | 3.70 | 7.5% | 10/12 |
| 8 | 4.68 | 4.43 | 5.2% | 10/12 |
| 64 | 7.05 | 6.51 | 7.7% | 10/12 |

The [forest profile](#buffer-lifetime-during-draw-preparation) measures
the whole texture binding phase. It does not isolate these scans or
establish how often the texture and target keys match in gameplay.

### Reading texture samples ahead on AVX2

Texture binding took 4.352 ms per frame in the [forest profile](#buffer-lifetime-during-draw-preparation).
A contiguous guest texture larger than 16 KiB is sampled in 256
evenly spaced chunks of 64 bytes. On x86-64 with AVX2, for textures
up to 1 MiB, we now ask the CPU to fetch the cache lines at both ends
of a chunk 16 iterations before copying it. The last 16 copies issue
no prefetch. All 256 offsets, the readability mask and the hash stay
the same. The reference test compares individual reads at unaligned
starts and at the end of the mapping, including exactly 1 MiB and
one byte above.

On the Ryzen 7 5800X3D a local harness cycled through a 256 MiB array
of synthetic textures, rotating the order of eight variants over
eight passes of 4,096 samples each. At 128 KiB the median copy and
hash time fell from 1,309 to 1,120 ns. At 4 MiB it rose from 989 to
1,087 ns, so larger strides keep the existing path. A single texture
repeatedly read from cache also behaved differently from a rotating
set. We measured the complete check on both saved routes.

| Route | Build | FPS | p95 ms | Checks | µs/check | Replay ms/frame | Guest instructions (billions) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Prefetch | 22.679 | 62.151 | 456,247 | 2.688 | 28.970 | 34.140 |
| Room | Prefetch | 23.522 | 49.602 | 631,777 | 2.706 | 20.398 | 61.296 |
| Room | Control | 23.372 | 49.895 | 637,835 | 2.747 | 20.653 | 63.677 |
| Forest | Control | 22.028 | 64.311 | 452,100 | 2.763 | 28.736 | 38.710 |

The table follows run order. Both builds include the buffer lifetime
fix. The control used `b03fff7`. Checks averaged 2.7% less time in
the forest and 1.5% less in the room. At the prefetch run's check
counts those differences amount to about 0.043 and 0.016 ms per frame.
Forest replay took slightly longer overall. Guest instruction counts
on the busiest thread differed enough that we cannot attribute the
FPS differences to prefetching.

All four runs completed without device loss, skipped GPU operations,
stale submissions or sync timeouts. Every measured interval exceeded
16.67 ms. Both save checksums matched.

### Sampling larger textures on AVX2

The live sampler now uses 32-bit offsets for contiguous textures through
16 MiB on AVX2 hosts. The largest numerator, 255 times the distance from
the first to the last chunk, fits in 32 bits. A compile-time check ties
that bound to the sample count. The two loops compile separately so only
the one for textures through 1 MiB prefetches. Both read the same 256
chunks of 64 bytes. Larger textures above 16 MiB keep the 64-bit path.

We compared the [sampling benchmark](development.md#testing-texture-cache-checks)
against `ddaf63c` in a standalone optimized harness using the runtime
functions and release dependencies. Each of 16 pairs alternated order on
one CPU. Each run used the median of nine passes of 2,048 checks rotating
through a 64 MiB mapping. Times are median nanoseconds per check.

| Live size | Previous | Revised |
| --- | ---: | ---: |
| 64 KiB | 685.5 | 682.0 |
| 1 MiB | 707.0 | 704.0 |
| 2 MiB | 790.5 | 773.5 |
| 4 MiB | 800.0 | 793.5 |
| 8 MiB | 813.5 | 738.5 |
| 16 MiB | 795.5 | 724.5 |
| 16 MiB + 1 byte | 796.0 | 795.5 |

The median paired reduction was 9.3% at 8 MiB and 9.0% at 16 MiB.
The reference test checks the hash against individual reads with an
unaligned start and a final chunk ending at the mapping boundary.
The frequency of checks at these sizes on the saved routes is unknown.


### Replay costs and buffer retirement during loading

We ran both saves with `ECHORA_NVN_PROFILE=1` after changing replay
timing to round the sum for each command name once. Previously each
call lost its fractional microseconds. In the forest 4,594,961 uniform
binds took 0.207 seconds combined, about 45 ns per call. The report
still stores a count and whole microseconds per name.

| Route | Total timed commands | ReportCounter calls | ReportCounter seconds | SetRenderEnableConditional seconds |
| --- | ---: | ---: | ---: | ---: |
| Forest | 20,876,736 | 873,469 | 0.968 | 0.328 |
| Room | 31,965,571 | 1,052,799 | 1.095 | 0.375 |

Counter reports were the most expensive command group outside draws
and dispatches in both windows. The profiler changes publication and
adds timing overhead. We exclude its FPS from normal comparisons.

Before the reset at present 3,800 the forest run held 3,357 retiring
buffers during binding preparation. One queue submission started with
buffers held. The room held 3,324 buffers before present 4,000 with
no such submission. Neither route flushed synchronously with buffers
held or recorded retirements during preparation in the timed window.
Both completed without device loss, skipped work, stale submissions
or sync timeouts. These observations establish that a submission can
intervene during loading. They do not show that the submitted batch
would have released a buffer still needed by a draw.

### Avoiding redundant work on counter reports

A samples-passed report overwrites all 16 bytes of its destination.
The GPU path now resolves the guest address once. For host-visible
pools it removes the overwritten range from pending uploads and
returns without looking for older data there. The private mirror
still receives pending bytes elsewhere in the pool. The Radeon
regression writes adjacent reports out of order and checks pending
ranges in private, CPU-cached and CPU-uncached pools.

The profiler ran forest then room on `24d0623` and room then forest
after the change. The timings include all ReportCounter commands.

| Route | Earlier calls | Earlier ns/call | Revised calls | Revised ns/call |
| --- | ---: | ---: | ---: | ---: |
| Forest | 873,469 | 1,108 | 849,910 | 1,069 |
| Room | 1,052,799 | 1,040 | 1,052,181 | 999 |

At the revised counts the difference amounts to about 0.042 ms per
forest frame and 0.027 ms per room frame. During the revised room
load, one submission started with buffers held. The revised forest
load recorded none. Both routes have now exercised this sequence
across the two builds.

With command profiling disabled we observed the following runs in order.

| Route | FPS | p95 ms | Draws | Replay ms/frame | Shared ranges/submit | Guest instructions (billions) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 21.409 | 74.079 | 1,137,501 | 30.437 | 152 | 39.678 |
| Room | 23.497 | 48.520 | 1,374,235 | 20.480 | 96 | 61.077 |
| Forest repeat | 22.620 | 63.190 | 1,098,224 | 29.180 | 99 | 34.789 |

The first 100 forest intervals averaged 13.567 and 16.078 FPS.
The remaining 700 averaged 23.337 and 24.016 FPS. The two trials
differ in guest work, draw count and shared ranges. The per-call
savings do not establish an overall frame rate gain. Every measured
interval exceeded the 60 Hz budget. All seven runs finished without
device loss, skipped GPU operations, stale submissions or sync
timeouts. Both checkpoint checksums matched.

### Command list eviction without cache scans

Recording and replay share a lock on the command list cache. Previously
each submission added an entry to one of two queues. Once their combined
length exceeded twice the number of live lists plus 256, the caller
checked every entry against the handle map while holding the lock.
A single idle handle could keep older entries in the queue.

Each live handle now has one reusable slot. Recording and replay move
that slot to the tail of its size class. Finalizing, replacing or
archiving a handle returns its slot to a free list. Command pressure
still favors evicting large lists, handle pressure compares both queues
by age, and reused lists still get a second chance.

An isolated optimized Rust benchmark populated 58,536 six-command lists
and timed 8,192 batches of 512 cache hits. Each lookup advanced by 97
handles modulo the working set, cloned the command reference and dropped
it. The test ran twice per build in old/new/new/old order.

| Working set | Build | Total ms | Median batch µs | p99 µs | Slowest batch µs |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,048 | Previous | 107–108 | 8 | 15–16 | 748–803 |
| 2,048 | Indexed queues | 76–79 | 9 | 12–13 | 18–32 |
| 58,536 | Previous | 127–129 | 9 | 16–17 | 676–710 |
| 58,536 | Indexed queues | 86–89 | 10 | 14–15 | 26–44 |

The median batch cost rose slightly. Removing the intermittent scans
reduced total time and the longest observed pauses. This test isolates
cache hits and excludes contention, recording and Vulkan work.

The same release build ran both saved routes on Radeon.

| Route | FPS | p95 ms | Draws | Replay ms/frame | Shared ranges/submit | Guest instructions (billions) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.647 | 62.854 | 1,095,506 | 28.762 | 137 | 35.542 |
| Room | 23.559 | 48.688 | 1,375,595 | 20.896 | 99 | 62.721 |

The first 100 forest intervals averaged 16.041 FPS and the remaining
700 averaged 24.063 FPS. Compared with the previous forest repeat,
replay fell by 0.418 ms per frame. Room replay rose by 0.416 ms.
The workloads differed and neither result establishes a frame rate
gain. Forest draw recording alone took 16.704 ms per frame. All 2,400
intervals exceeded the 60 Hz budget. Both runs finished without device
loss, skipped GPU operations, stale submissions or sync timeouts.
The checkpoint checksums matched. The intermittent Radeon fault
remains unconfirmed as fixed.

### Keeping texture addresses across unrelated pool changes

In a sampled forest replay on `12d5c37`, texture storage lookup
accounted for 0.98% of 6,448 replay thread samples. Each memory pool
initialization, finalization or virtual mapping change discarded every
cached address. The previous normal runs recorded 1,552 pool creations
and releases in the forest and 3,202 in the room.

A texture backed directly by a physical pool gets its address from
that pool's base and the texture's offset. We now index these textures
by pool handle so changing a different pool leaves their addresses
intact, even if the pools share a base. Replacing a texture removes
its old association. Virtual mappings may depend on other pools and
overlapping GPU ranges. We still clear virtual, unresolved and retired
lookups on every pool change. This cache holds no texels or GPU handles.

| Route | Fresh resolutions | Repeat resolutions avoided | Share avoided |
| --- | ---: | ---: | ---: |
| Forest | 164,001 | 478,442 | 74.5% |
| Room | 293,643 | 702,586 | 70.5% |

The second count includes the first reuse of each retained address
after one or more pool changes. The denominator is the sum of both
counts, the work the previous policy would have required on this
same sequence. Ordinary cache hits are excluded.

| Route | Build | FPS | p95 ms | Draws | Draw ms/frame | Replay ms/frame | Shared ranges/submit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Previous | 22.647 | 62.854 | 1,095,506 | 16.704 | 28.762 | 137 |
| Forest | By pool | 22.427 | 63.552 | 1,100,758 | 16.882 | 28.857 | 99 |
| Room | Previous | 23.559 | 48.688 | 1,375,595 | 12.019 | 20.896 | 99 |
| Room | By pool | 23.798 | 48.160 | 1,372,018 | 10.931 | 19.903 | 160 |

The approach averaged 16.127 FPS and the remaining forest section
23.753 FPS. Room replay fell by 0.993 ms per frame while forest replay
rose by 0.095 ms. Submission range counts differed on both routes.
These single runs show less repeated work but no consistent FPS gain.
All 2,400 intervals exceeded 16.67 ms. Both routes finished without
device loss, skipped GPU operations, stale submissions or sync timeouts.

A separate Radeon run captured 800 consecutive 160×90 RGBA thumbnails
asynchronously, covering presents 3,800–4,599. We computed mean display
luma with BT.709 weights on the RGB bytes. The lowest mean was 32.36
on a 0–255 scale, well above the near-black threshold of 5. The largest
drop below both immediate neighbors was 0.17 levels. This check cannot
exclude local flicker or an intermittent fault. The capture run finished
without device loss, and both original checkpoint checksums matched.

### Texture view lifetime during command preparation

A draw or dispatch can select an image view or texel buffer view before
a subsequent binding replaces the resource under the same key. If an
intervening batch completes, its slot could release the old view before
the consumer was recorded. On software Vulkan, the regression test
selected both views of a four-texel upload, replaced it with an eight-texel
upload and completed a batch. Both views were gone. The test checked
ownership without submitting a command against either released view.

The renderer now holds replaced images and texel buffers until preparation
ends, then transfers them to the slot that covers the consumer. Upload
staging buffers still retire with their copies. The same regression passed
on software Vulkan and Radeon and verified release after the next flush.
See the [lifetime tests and counters](development.md#buffer-lifetime-during-command-preparation).

| Route | Textures held during loading | Submissions while held | Textures held in gameplay | Submissions while held |
| --- | ---: | ---: | ---: | ---: |
| Forest | 131 | 0 | 37 | 0 |
| Room | 61 | 1 | 17 | 0 |

One submission during room loading overlapped texture retirement.
The counters include all replaced resources during preparation. They
cannot establish which views an earlier binding selected or whether
an earlier Radeon fault involved one of them.

| Route | FPS | p95 ms | Guest ms/frame | Draw ms/frame | Replay ms/frame | Pool wait s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.313 | 63.840 | 26.465 | 16.976 | 29.378 | 7.033 |
| Room | 23.518 | 48.547 | 24.695 | 11.642 | 20.782 | 8.125 |

The forest approach averaged 15.410 FPS and the remaining 700 intervals
averaged 23.838 FPS. Both full runs were slightly slower than the
previous pair. All 2,400 intervals exceeded the 60 Hz budget. Neither
run reported device loss, skipped GPU operations, stale submissions or
sync timeouts. Both checkpoint checksums matched.

### Rotating three texture pool sets

Each draw or dispatch that uses bindless textures can read descriptors
from a shared Vulkan set. Rewriting an entry while earlier work uses
the set risks changing what that work sees. Echora first tries to
synchronize an idle set with the active one and apply the changes there.

On `2e4b4de`, when both sets were busy, Echora waited for the active
one. The first experiment waited for the older submission when the
spare could be reclaimed sooner. This left newer work in progress but
still stalled when both sets belonged to the same batch.

Echora now allows up to three sets. It allocates a spare only on demand,
within the device's update-after-bind descriptor limit. Each additional
set uses 860,161 descriptors and a 256 KiB numeric flags buffer. The
driver determines descriptor memory usage. Allocation failure leaves
the existing sets in service. When all sets are busy we wait for the
earliest last use. All copies participate in image view retirement.

A software Vulkan regression reproduced an unnecessary submission
with two sets before the fix. It now checks the single-set fallback,
two sets used in one batch or separate batches, and three sets when
supported. Alternating the same slot between two images must preserve
the shader's readbacks of 0, 1 and 0 across consecutive dispatches.

| Route | Policy | Active waits | Spare waits | Rewrite wait ms | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Previous | 153 | 0 | 415.2 | 22.313 | 63.840 | 29.378 |
| Room | Previous | 342 | 0 | 1,460.2 | 23.518 | 48.547 | 20.782 |
| Forest | Two sets, older first | 126 | 25 | 388.7 | 22.467 | 62.522 | 29.668 |
| Room | Two sets, older first | 315 | 48 | 1,525.4 | 23.761 | 49.166 | 20.354 |
| Forest | Three sets | 3 | 2 | 11.6 | 22.862 | 61.675 | 28.415 |
| Room | Three sets | 2 | 0 | 5.2 | 23.919 | 45.915 | 19.516 |
| Room | Three sets, repeat | 0 | 0 | 0 | 24.155 | 45.386 | 19.086 |
| Forest | Three sets, repeat | 1 | 2 | 6.8 | 22.878 | 62.530 | 27.956 |

Wait times cover 800 forest or 1,600 room intervals. The third set
roughly doubled descriptor synchronization work, from 11,368 entries
to 22,678–23,478 in the forest and from 22,640 to 45,164–47,053 in
the room. Time waiting for rewrites fell by over 97% on both routes.
The first 100 forest intervals averaged 16.406 and 15.854 FPS.
The remaining 700 averaged 24.223 and 24.424 FPS.

The two-set forest experiment compiled two programs from SPIR-V in
224 ms. All four three-set runs used cached binaries throughout their
timing windows. Guest thread 85 executed 34.27–34.62 billion forest
instructions and 57.94–58.69 billion room instructions, down from
36.08 and 62.24 billion on the previous build. The change in guest
work limits how much of the FPS gain we can attribute to the reduced
waits. Every interval exceeded the 16.67 ms budget.

All six experimental runs completed without device loss, skipped GPU
operations, stale submissions or sync timeouts. Both original checkpoint
checksums matched. The intermittent Radeon crash remains unresolved.

### Caching GPU address translations

The guest-file index searches by guest address. Replay also searches
by GPU address to find the guest bytes and the remaining pool length.
An experiment cached 256 results in an 8 KiB table indexed by 64 KiB address
bands. A hit must fall within the cached pool and before the next start.
This lets a shorter overlapping pool win without shortening the byte
count returned for its parent. A miss still checks earlier overlapping
pools. Each rebuild clears the table, including when all pools disappear.

A local trace starting at forest present 3,800 contained 400,000 lookups
across 15 pool layouts. The existing and experimental searches returned the
same result on every query. In an optimized harness with prebuilt indexes,
31 alternating measurements gave medians of 5.2 and 2.7 ns per query,
including hint resets. Keeping the fallback search out of line mattered.
The first combined implementation took 5.9 ns. These measurements exclude
the cost of acquiring the index and rebuilding its sorted ranges.

| Route | Build | FPS | p95 ms | Replay ms/frame | µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Cache | 22.512 | 65.007 | 28.999 | 12.065 |
| Room | Cache | 23.995 | 45.940 | 19.477 | 12.178 |
| Room | Cache, repeat | 23.919 | 45.847 | 19.775 | 12.464 |
| Forest | Cache, repeat | 22.067 | 70.397 | 29.792 | 12.012 |
| Forest | Original rebuilt | 22.934 | 60.613 | 28.565 | 11.798 |

The rebuilt runner matched the original binary byte for byte. Its first
100 forest intervals averaged 16.523 FPS versus 15.051 and 14.669 with
the cache. Its remaining 700 averaged 24.279 versus 24.227 and 23.780.
Guest thread 85 ran 34.50 billion instructions on the rebuilt runner
and 35.67–36.22 billion with the cache. Work varied between runs, but
both forest trials were slower than all three controls and the room
showed no gain. We dropped the cache and kept the regression test for
overlap precedence, remaining lengths, remapping and removal.

All five runs completed without device loss, skipped GPU operations,
stale submissions or sync timeouts. Every interval missed 16.67 ms.
The earlier Radeon faults remain unexplained.

We revisited address reuse with the aligned index and a private
build from `9730b9fa`. We checked 28 layouts against the full lookup,
comparing the guest address and remaining length on every hit.
The table uses the last complete 50,000-query block of cumulative
counts in each sample window. Each column uses the low bits of the
64 KiB page number. Rebuilding the index discards all entries.

| Window | Queries | 1 slot | 32 slots | 64 slots | 256 slots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest 4160–4220 | 1,300,000 | 33.6% | 87.3% | 91.2% | 94.8% |
| Room 4600–4660 | 1,800,000 | 37.7% | 86.7% | 90.7% | 94.1% |

All checked hits agreed. Reuse was high with the same 256-slot
layout that lost the earlier gameplay comparison. These counts
alone give no reason to restore it.

### Counting aligned GPU pool starts

All 15 layouts in the [forest trace](#caching-gpu-address-translations)
had distinct starts spaced in multiples of 64 KiB. Echora groups these
positions into 2 MiB intervals relative to the first start. Each interval
stores a count of earlier starts and a 32-bit mask of occupied positions.
Counting set bits through the queried position gives the upper bound
for the existing overlap search. The index stores no translated addresses.

The masks take at most 32 KiB. Layouts with fewer than 64 entries,
duplicate positions, inconsistent alignment or starts spanning 8 GiB
or more use the previous search. The [layout test](development.md#checking-gpu-page-mappings)
switches back and forth between the two paths on the same index.

All 400,000 translations matched the previous implementation, including
the number of bytes remaining. Each pass rebuilt the search index for
each sorted layout. The table gives median nanoseconds per query across
three runs of 31 alternating pairs pinned to one CPU.

| Rust compiler options | Previous | With masks |
| --- | ---: | ---: |
| `-O` | 5.033 | 3.662 |
| `-O -Ctarget-cpu=native` | 4.799 | 2.699 |

Keeping the fallback search out of line mattered. The first version
took 6.45 ns per query with `-O`. The harness excludes pool sorting,
acquiring the index, rendering and synchronization. The earlier cache
experiment shows why gameplay still needs a separate comparison.

### Sorting updated GPU pool ranges

In the [forest lookup trace](#caching-gpu-address-translations), 4,518
GPU ranges stayed constant across 15 layouts. Only the final range
moved or disappeared. The runtime now starts with the previous order
of registry positions, sorts those positions by current GPU address
and uses current registry order to break ties. Already sorted inputs
skip this step. It rebuilds the range ends and search buckets each time.

The trace retained sorted ranges, so the original registry order is
unknown. A CPU harness used both the captured order and a synthetic
shuffle keyed by guest address. All 400,000 lookups agreed with the
original implementation in both cases, including remaining lengths.
The [unit test](development.md#checking-gpu-page-mappings) also checks
duplicate starts and changes in the number of pools.

| Input order | Earlier µs for 15 builds | Revised µs for 15 builds |
| --- | ---: | ---: |
| Sorted by GPU address | 171.82 | 173.07 |
| Shuffled by guest address | 1,076.13 | 683.81 |

Each figure is the median of five runs of 31 alternating comparisons
in a native optimized build. Timing includes loading the ranges from
arrays, ordering them and building the search index. It excludes pool
enumeration and lookups. The extra range and position arrays hold
about 177 KiB of data for 4,519 entries. The shuffled case took 36%
less time. Sorted input changed by less than 1%. The effect on
gameplay remains unmeasured.

### Draw setup and submission slot waits

A forest control recorded 1,101,752 draws, including 652,131 that
reused a graphics descriptor set. We tried building a Vulkan descriptor
update template per program for the other draws. On Radeon, the uniform
color readback passed with all four combinations of templates and
dynamic offsets. In the same release binary, enabling templates gave
20.810 versus 22.482 FPS in the forest and 22.892 versus 23.508 in the
room. In separate forest runs with `ECHORA_GPU_TIME=1`, the descriptor
phase fell from 0.566 to 0.495 ms/frame. We dropped the experiment.

Binding textures took 4.192–4.249 ms/frame in those instrumented runs.
The ordinary descriptor path checked 454,212 textures and uploaded 259.
We tried reusing each sampled texture's backing from its GPU write check
and deferring Vulkan format and transfer setup until an upload was needed.
The forest reached 22.480 and 22.733 FPS. Room performance varied with
the time spent waiting to reuse submission slots.

| Room build | FPS | Guest thread 85, billion instructions | Slot reuse s | Deferred uniform reads |
| --- | ---: | ---: | ---: | ---: |
| Both changes | 20.971 | 83.61 | 3.551 | 5,010 |
| Both changes, repeat | 22.216 | 70.75 | 1.226 | 3,956 |
| Original restored | 23.877 | 59.28 | 0.132 | 1,888 |
| Deferred upload setup only | 24.202 | 58.81 | 0.139 | 1,723 |

We removed the mapping reuse experiment. The renderer now determines
the Vulkan format, image limit, stencil handling and copy alignment only
after the cached upload fails validation. It still resolves the live
mapping and checks the same guest bytes. A test writes the same pixel
twice across presents and then changes it. Only the change produces a
new upload generation.

We also split asynchronous slot reuse into time waiting for the
submission thread, time in the fence wait, and everything else including
rotation, pool resets and resource cleanup. Polls and explicit flushes
outside the rotation are excluded. The figures below cover each whole
measurement window. The submitter column rounds to the nearest ms.

| Route | FPS | p95 ms | Replay ms/frame | Submitter ms | Fence ms | Other ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.721 | 65.467 | 28.795 | 0 | 22 | 240 |
| Room | 24.202 | 45.185 | 19.624 | 0 | 8 | 131 |

These two runs did not reproduce the long waits. We cannot assign the
earlier slowdown to a specific phase. Neither route shows a consistent
FPS improvement over the previous build. The forest averaged 15.765 FPS
over the first 100 intervals and 24.249 over the next 700. Every measured
interval on both routes exceeded 16.67 ms. Neither route reported device
loss, skipped GPU operations, stale submissions or sync timeouts.

In a separate forest run, all 960 GPU page tables passed validation.
We captured all 800 consecutive presents from 3,800 through 4,599 at
160 × 90. Mean frame luma reached a minimum of 31.63 on a 0–255 scale.
No frame fell below the near-black threshold of 5. This check cannot
exclude localized flicker or an intermittent Radeon fault. Both original
save checksums matched after testing.

### Overlapping host-visible memory pools

Two NVN memory pools can start at the same guest address and expose
different lengths at different GPU addresses. The replay worker sees
a memory view without the guest page table. It relies on the file offsets
recorded under the machine lock. A shorter pool could overwrite the
record for a longer one. Growing a contiguous share across an unmapped
page could leave a stale whole span beside a split record, and later
growth could leave the last pages missing.

Both new tests failed on Radeon before the fix. The first lost the
fourth page of a contiguous pool when a one-page pool followed it.
The second found both records after growth across a hole. Echora now
tracks the scanned extent with the share generation. It checks each
request against the latest extent, even within a single batch. A larger
request replaces the old representation and advances the generation.
A shorter one leaves the mapping alone. Draining the queue in place
also avoids allocating a second list of requests.

Both tests then checked the imported addresses through a replay view
on Radeon. The last page of the larger pool and the first page of the
shorter one matched the expected file bytes, and the hole remained
unmapped. Finalization discarded the old records. The next scan under
the machine lock covered only surviving pools.

| Route | FPS | p95 ms | Replay ms/frame | Slot fence wait s | Pools scanned |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 21.503 | 67.217 | 29.558 | 1.068 | 786 |
| Room | 23.725 | 46.497 | 19.448 | 0.008 | 1,603 |
| Room repeat | 23.764 | 45.995 | 19.566 | 0.007 | 1,601 |
| Forest repeat | 22.633 | 63.095 | 28.614 | 0.024 | 758 |

All four timed windows recorded only whole shares and no extensions or
shorter aliases. The first forest run spent an extra 1.044 seconds
waiting for slot fences and executed 37.99 billion instructions on guest
thread 85 versus 35.10 billion on repeat. The repeat averaged 16.104 FPS
over the first 100 frames and 24.025 over the next 700. All 4,800
intervals missed the 16.67 ms budget. These results establish neither a
gameplay speedup nor a connection to the earlier Radeon faults.

Separate diagnostic runs validated 932 of 932 forest and 1,607 of 1,607
room page tables. We captured all 800 forest and 1,600 room presents at
160 × 90. The lowest mean frame luma on a 0–255 scale was 31.66 in the
forest and 32.34 in the room. For each non-overlapping 10 × 10 tile,
we checked for a mean below 5 between two means of at least 30, or
above 250 between two means of at most 220. No tile met either condition.
The largest single-frame tile dip below both neighbors was 62.79 in
the forest and 12.64 in the room. Motion can cause such dips. These
thresholds miss subtler flicker and smaller regions.

All six runs completed without device loss, skipped GPU operations,
stale submissions or sync timeouts. Both checkpoint checksums matched.

### Six or eight submission slots

Each slot holds its own 64 MiB upload ring, command and descriptor
pools, deferred reads and resources awaiting retirement. Two more slots
allow two more batches to be outstanding before reuse and allocate
another 128 MiB of rings. We kept the limit of 100 work items per batch.

| Route | Slots | FPS | p95 ms | Slot fence wait ms | Deferred uniform reads | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 8 | 22.056 | 61.828 | 12 | 1,281 | 10,460.7 |
| Room | 8 | 23.533 | 47.817 | <1 | 2,126 | 10,302.1 |
| Room | 6 | 23.334 | 47.836 | 8 | 2,242 | 10,340.3 |
| Forest | 6 | 22.256 | 64.071 | 180 | 814 | 10,479.2 |

The six-slot runner matched the original binary byte for byte.
Peak RSS is the Linux child-process high-water mark for each full
trial, including startup. It excludes device-only memory and need not
rise with the amount of allocated ring space. Fence waits cover only
slot rotation during the timed windows. Eight slots shortened those
waits, but the forest deferred more uniform reads. The two routes
moved by about 0.2 FPS in opposite directions. We kept six slots.

### Reusing draw input write checks

Before a draw, the replay worker checks whether it should give up the
lock while a GPU write to a uniform finishes. Preparing the draw then
asks about many of the same byte ranges. Each query used to search the
guest memory mappings and then find the most recent submission that
could write any overlapping file bytes.

The guest file index now remembers 128 results, including unmapped
ranges. Reuse requires the same start and end, completed submission
and write revision. Each recorded store advances the revision even
if it belongs to the same submission. Extending a page table can
project pending stores onto additional bytes and also advances the
revision. Publishing or dropping a shared pool rebuilds the index
before the next lookup. These checks reuse only the dependency
calculation. The draw still reads the current data.

| Route | Build | Searches | Checks reused | µs/draw | Replay ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Control | 14,802,143 | 0 | 12.063 | 29.410 | 22.256 | 64.071 |
| Forest | Reuse | 8,297,909 | 6,441,830 | 11.667 | 28.062 | 22.447 | 63.799 |
| Forest | Repeat | 8,447,750 | 6,376,921 | 11.703 | 28.960 | 22.523 | 67.604 |
| Room | Control | 18,170,306 | 0 | 12.620 | 20.144 | 23.334 | 47.836 |
| Room | Reuse | 9,983,559 | 8,239,071 | 12.136 | 19.499 | 23.717 | 46.899 |
| Room | Repeat | 9,939,633 | 8,233,218 | 12.273 | 19.544 | 23.592 | 46.568 |

Controls are the six-slot runs above. Searches include all guest file
overlap queries. In the four optimized runs, 43–45% of the combined
searches and reused checks avoided a walk. The first pair ran forest
then room. The repeat reversed the order. Mean draw time was about 3%
lower than these controls, but guest work varied. Thread 85 ran 35.35
and 36.31 billion forest instructions versus 37.75 billion in the control.
The earlier [mapping runs](#overlapping-host-visible-memory-pools)
also reached similar FPS. The consistent result is the reduction in
searches. Every interval still exceeded the 16.67 ms budget.

A separate diagnostic build repeated the original overlap search on
every hit and asserted that the newest writer matched. All 6,353,354
forest and 8,218,379 room comparisons in the measured windows agreed.
All 946 forest and 1,608 room page tables passed validation. We removed
the extra searches before rebuilding the release runner.

The same runs captured 800 forest and 1,600 room frames. No frame or
tile met the [earlier blackout or flash criteria](#overlapping-host-visible-memory-pools).
The largest forest tile dip, 61.65 luma units at present 3,888,
occurred during a camera sweep. Inspection of presents 3,886–3,890
showed scenery moving through the tile. We could not identify the dip
as a rendering error. These checks cannot exclude subtle flicker.

All ten runs including the slot comparison finished without device
loss, skipped GPU operations, stale submissions or sync timeouts.
Both saves retained their checksums.

### Reusing dependency checks as GPU work completes

The [draw input cache](#reusing-draw-input-write-checks) originally
repeated the guest mapping search whenever another submission completed.
For each overlapping file range the answer is the maximum of three
serials, the latest unbounded write, the latest overlapping bounded
write and the completed submission. With no new writes or projections,
only the last term can increase. Taking the maximum of the cached answer
and current completion gives the same result across all aliases.
An empty search stays empty until a mapping change, even after new
writes. Republishing a pool clears both kinds of result.

A private runner switched between the two policies with the same
translated libraries, 100 items per submission and 152 control-flow
mismatches against reused host feedback. The forest trial went first
and compiled one shader in 106 ms. The room control went first.
The other three windows had no SPIR-V compilations. Searches include
other users of the shared span index. We divide by the draw count to
account for some of the variation in work.

| Route | Policy | Searches/draw | Reused/draw | Replay ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Original | 7.634 | 5.552 | 21.431 | 35.486 | 39.253 |
| Forest | Updated | 7.597 | 5.673 | 21.619 | 35.401 | 37.370 |
| Room | Original | 7.443 | 5.816 | 13.864 | 38.632 | 30.497 |
| Room | Updated | 7.399 | 5.859 | 13.955 | 38.624 | 30.464 |

Searches per draw fell slightly and both runs lost a little FPS. We
instrumented the original policy to compare every additional hit with
a fresh search. The 34,451 forest and 53,450 room results all matched.
The diagnostic showed a much larger source of repeated work.

### Indexing draw input dependencies by both endpoints

The original slot calculation used the starting address. A longer
binding at that address could overlap a later GPU store, so replay had
to check its end too. Alternating lengths kept replacing one another.
Both the preflight and the draw can use the same cache and still miss.

We replayed each request into five additional tables during the same
diagnostic. All five used both endpoints to pick a slot and retained
the original revision and completion checks. The counts below include
only draw input dependency queries. A length miss means that the slot
held the same start and a different end, regardless of revision.

| Route | Queries | Length misses in original | Original hits | 128 slots | 256 slots | 512 slots | 1,024 slots | 2,048 slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 14,445,261 | 5,344,728 | 6,196,454 | 10,701,041 | 11,050,777 | 11,186,785 | 11,275,452 | 11,313,162 |
| Room | 18,044,914 | 6,171,669 | 8,119,817 | 13,483,230 | 13,882,418 | 13,999,391 | 14,094,098 | 14,124,157 |

Keeping 128 slots captured over 87% of the additional hits seen with
2,048 slots on each route. We mixed the high bits of two products
to distinguish aligned addresses and short tails. Reuse still needs
an exact byte range match. The tests alternate eight and nine bytes
across a write boundary and force a collision with a 30-byte request.
They also cover a newly published alias, a new store within the same
submission and a pending writer surviving an earlier completion.

We compared the combined changes with the original policy in one
executable, reversing order for pass B. The trial went first in forest
A and room B. All eight windows used cached programs. The submission
limit stayed at 100 items and the same guest and translation libraries
were used throughout. The host build had 152 control-flow mismatches
with reused feedback. The table shows original → combined.

| Route | Searches/draw | Reused/draw | Replay ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest A | 7.598 → 3.582 | 5.612 → 9.637 | 21.195 → 21.448 | 35.854 → 35.475 | 38.528 → 38.110 |
| Forest B | 7.644 → 3.526 | 5.576 → 9.741 | 21.089 → 20.910 | 36.248 → 36.448 | 37.031 → 36.451 |
| Room A | 7.436 → 3.524 | 5.826 → 9.727 | 13.958 → 13.516 | 38.506 → 38.548 | 30.695 → 30.617 |
| Room B | 7.373 → 3.570 | 5.891 → 9.703 | 13.831 → 13.827 | 38.416 → 38.618 | 30.937 → 30.600 |

The combined policy reduced searches per draw by 52–54% and p95 by
0.078–0.580 ms in these pairs. Average FPS and replay time improved
in three of four pairs. The forest results changed direction with
run order. The repeatable reduction in searches justified keeping
the shared change. The installed runner stayed unchanged.

A separate verification build repeated the full overlap search on
every hit. All 10,701,144 forest and 13,427,351 room results matched.
All 1,374 forest and 2,049 room page tables passed validation. The
160×90 captures covered presents 3800–4599 and 4000–5599 without gaps.
None met the [blackout or flash criteria](#overlapping-host-visible-memory-pools).
These checks cannot rule out subtler artifacts.

Across the four completion trials, two diagnostic runs, eight combined
comparisons and two verification runs, all 19,200 intervals exceeded
16.667 ms. Both save hashes matched. No runs recorded skipped GPU
operations, stale submissions, sync timeouts or double dispatches.

### Collecting readbacks in submission order

A nonblocking fence poll can see the first submission still running
and the next one already done if the GPU catches up between the two
probes. Previously the renderer collected the second readback and
advanced the completed serial past the first. A subsequent wait for
either serial could then return with the first readback still pending.

The regression test submits two different four-byte values and queues
a read after each write. It reports the first fence as pending and
waits for any subsequent probe to signal. Before the fix the completed
serial jumped from zero to two. Polling now stops at the first pending
submission. Waiting for the second serial then returns both values in
their original tokens. The test also passed on Radeon. We have no
evidence that this race caused the earlier device losses.

Radeon runs with page checks and asynchronous 160×90 capture enabled
gave the following results. Guest execution and replay can overlap.

| Route | FPS | p95 ms | Guest thread 85 ms/frame | Replay ms/frame | Tables checked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.304 | 63.829 | 26.692 | 29.495 | 915 of 915 |
| Room | 23.303 | 46.739 | 24.803 | 20.918 | 1,607 of 1,607 |

The first 100 forest frames averaged 16.067 FPS and the next 700
averaged 23.613 FPS. No interval on either route met the 60 Hz budget.
Both runs completed without device loss, skipped operations, stale
submissions or sync timeouts. None of the 2,400 captures triggered the
blackout or tile flash checks. The largest forest dip again occurred
at present 3,888. Both checkpoint checksums matched.

### Textures inside a single virtual mapping

A forest diagnostic counted 130,512 virtual texture storage lookups
and 130,512 physical mapping checks in the measured window. This gave
little reason to build another index. Each lookup used to allocate a
list on its first matching piece, then convert the list back to a
linear range when that piece covered the texture.

The lookup now checks the requested end against the pool size, skips
mappings ending at or before the requested start and resolves the live
physical allocation. A single mapping covering the request can return
the linear range immediately. MapVirtual splits older mappings on
overlap. The segmented path still merges adjacent pieces and preserves
gaps. The Radeon test checks a nonzero offset ending at a mapping
boundary, an unmapped page, a two-byte read crossing a gap and the new
physical address after remapping.

With page checks and capture enabled as in the preceding runs, the
benchmark counted each lookup that avoided allocating the list.

| Route | Lists avoided | FPS | p95 ms | Replay ms/frame | Tables checked |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 130,567 | 22.239 | 62.968 | 29.759 | 925 of 925 |
| Room | 255,046 | 23.332 | 47.312 | 20.704 | 1,603 of 1,603 |

The earlier runs measured 22.304 and 23.303 FPS respectively. This
change removed 385,613 allocations without a measurable speedup on
either route. Both runs finished without device loss, skipped work,
stale submissions or sync timeouts. The 2,400 thumbnails showed no
blackouts or tile flashes under the existing tests. The saves retained
their checksums. Every interval still exceeded 16.67 ms.

### Reusing DMA-BUF imports after pool release

A forest replay profile put 458 of 6,540 instruction samples in the
host ioctl wrapper. Stack scans suggested that creating DMA-BUFs for
the GPU page table was a frequent caller. A separate run with
`ECHORA_MEMORY_LOG=1` recorded 762 unmaps and 762 maps of the same
11.08 MiB range during presents 3,800–4,599.

Linux can [clear a repeated scratch mapping in place](#remapping-scratch-memory-on-linux).
The guest memory backend now watches one page-aligned file range at
a time. It drops its identity before punching a hole in any part of
that range. Changing the watch or closing the file also drops it.
An unchanged identity says nothing about the contents of the pages.

When a pool goes away, replay still finishes pending uses and removes
the mapping from lookup. It can keep one standalone import of at most
16 MiB alive. A new whole-pool share must supply a fresh observation
of the same live identity, file, offset and size before the import
becomes visible again. Partial releases, packed imports and joined
imports covering extra bytes retain their previous retirement path.

Both [Radeon readback tests](development.md#checking-repeated-dma-buf-imports)
passed. The runtime test used five pool lifetimes with dense and sparse
writes. Three required new imports and two reused live pages. A GPU
write reached guest memory in every lifetime.

We rebuilt all 1,111 regions with the current emitter. Each pair below
used one binary, the forest preset and the same save. We reversed
the order after relinking the bundles with the local layout profile.
The byte counts sum the spans across 800 intervals, including repeated
imports. They measure neither VRAM consumption nor copy bandwidth.

| Huge text MiB | Reuse | FPS | p95 ms | Replay ms/frame | New imports MB | Reused MB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | On | 22.185 | 65.633 | 27.468 | 22 | 8,601 |
| 2 | Off | 20.498 | 67.002 | 29.849 | 8,735 | 0 |
| 226 | Off | 22.116 | 63.827 | 28.356 | 8,735 | 0 |
| 226 | On | 22.493 | 67.239 | 28.523 | 0 | 8,590 |

In the first pair the control spent 1.140 s waiting on slot fences,
compared with 0.024 s with reuse. With the normal layout, the control
spent 0.077 s and reuse 0.021 s. The aligned run with reuse waited
0.411 s before uniform updates. No run compiled programs from SPIR-V.
The reduction in new imports repeated. The size of the FPS change varied
and p95 got worse in the aligned pair. Over the last 700 intervals the
aligned pair averaged 23.349 FPS without reuse and 24.239 FPS with it.

The first room diagnostic disabled reuse when recording a fault map.
It checked 1,609 tables and imported 17,860 MB. The map already
records the history of retired ranges and the current live ranges, so
we removed that restriction and repeated both routes with page checks.

| Checked route | FPS | p95 ms | Checked tables | New imports MB | Reused MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Starting room | 23.698 | 47.085 | 1,609 / 1,609 | 0 | 17,928 |
| Forest | 21.453 | 71.890 | 955 / 955 | 0 | 8,735 |

With page checks off, the prepared runner measured the following times.
Guest execution on thread 85 can overlap replay. The forest approach
averaged 15.357 FPS for 100 intervals and the rest averaged 24.318 FPS
for 700. Neither route needed a new DMA-BUF import during measurement.

| Route | FPS | p95 ms | Guest ms/frame | Replay ms/frame | Reused MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.665 | 67.056 | 26.769 | 27.904 | 8,813 |
| Starting room | 24.268 | 48.895 | 24.081 | 18.270 | 17,939 |

All 2,400 intervals exceeded 16.67 ms. Both ordinary runs and both
checked runs reported zero skipped GPU operations, stale submissions
and sync timeouts. The checkpoint hashes matched.

### Repeated forest pool finalization

A temporary trace over forest presents 3,800–4,599 recorded 770
finalizations of the same 10.65 MiB CPU-cached pool. Each had a
matching initialization at the same storage address in the same
present. The guest submission counter advanced between finalization
and initialization in 193 cases. The counter also advanced between
619 of the 770 initializations and their following finalizations,
including the last release at 4,600.

The run reached 22.591 FPS and the benchmark reported 5.760 seconds
waiting for replay before pool finalization. An identical guest
address does not establish that the underlying pages are still the
same or that queued work no longer needs them. We kept the wait and
removed the tracing before the next tests.

### Shared pages at unaligned file offsets

File imports round their ends up to a 4,096-byte file boundary. The
shader reads a full page starting at the requested byte offset. For
example, a pool starting at byte 24 and ending at byte 8,192 has
8,168 bytes. Its second shader page would end at byte 8,216, beyond
the allocation. On Lavapipe the page table checker rejected this
second entry before the fix. The [regression test](development.md#checking-gpu-page-mappings)
uses a Vulkan buffer in place of a completed file import.

Echora now maps the longest prefix whose shader pages fit the rounded
file span. A short final page stays mapped if the import covers it.
Otherwise that entry stays zero and shader reads there return zero,
including reads of any valid bytes in that partial page. Byte-range
bindings still use their exact lengths. The guard applies to whole
pools, recorded pieces and contiguous runs found during replay.

The earlier Radeon failures passed their table checks. This example
establishes a separate bounds issue. Its frequency in gameplay and
effect on device loss remain unknown.

### Releasing imported buffer ranges

Finalizing a pool previously built fresh lists of removed and surviving
imports. Echora now extracts matching entries in place. For the sorted
list of file offsets, a binary search excludes starts too
early to overlap even a 64 MiB import and starts at or after the end.
Joining spans also limits the search to starts within the new span.
Superseded and ordinary binding lists keep their original order.

A local CPU harness compared the old and revised lists after 3,600
joins followed by releases, including duplicate starts and different
files. Every retained, superseded and retired entry matched in order.
The table times removal from the sorted list alone for 4 KiB releases,
taking the median of 51 alternating batches of 128 operations.

| Synthetic entries | Previous ns per release | Revised ns per release |
| ---: | ---: | ---: |
| 16 | 170 | 45 |
| 128 | 857 | 314 |
| 1,024 | 3,773 | 985 |

The [software Vulkan regression](development.md#testing-packed-gpu-buffers)
checks partial removal, neighboring ranges, the same offset in another
file and a flush during binding preparation. It uses allocated buffers.
Hardware DMA imports, Radeon stability and gameplay speed still need
verification. The wait for pending replay remains in place.

### Private pages and larger host-visible mirrors

A separate Radeon test found a stale GPU address without dispatching
a shader through it. Two memory pools start at the same guest address.
The first maps one private page. A report in the second page of a
larger CPU-visible pool needs a device buffer too. Previously that
binding replaced the private buffer while the cached table still
pointed to its old address. A check at table construction could pass
before the later replacement.

The runtime now reserves enough room for both uses when a private
page needs a buffer. Increasing the required capacity invalidates the
old mapping. The renderer resolves pending reports, orders the copy
after earlier writes and copies the old buffer into the larger one
before retiring it. Only the private range contributes private pages.
The regression test also adds the second pool after the first table
build, checks that the adjacent page stays unmapped and reads back
four bytes written before growth.

We ran the saved routes with page checks and asynchronous 160×90
capture, then reversed the order with both options off.

| Route | Checks and capture | FPS | p95 ms | Guest thread 85 ms/frame | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | On | 21.573 | 66.587 | 27.874 | 30.450 |
| Room | On | 23.309 | 47.520 | 25.014 | 21.367 |
| Room | Off | 23.867 | 47.684 | 24.252 | 19.354 |
| Forest | Off | 22.415 | 62.816 | 26.153 | 28.696 |

All 910 forest and 1,604 room tables passed. None of the 2,400
thumbnails met the blackout or tile flash thresholds. All four runs
completed without device loss, skipped GPU work, stale submissions or
sync timeouts. Both saves retained their checksums. Neither route
recorded a private binding reserving a larger alias or an extension
of a live mirror during measurement. The regression test establishes
the address error and its fix, but the earlier Radeon device losses
remain unexplained.

The ordinary forest run measured 16.028 FPS on approach and 23.768
over the remaining 700 intervals. Guest execution and replay overlap.
Each took longer per frame than the 16.67 ms budget on both routes.
No measured interval met that budget.

### Longer replay pieces without contention

We tested a dedicated replay worker that could execute 384 commands
between lock releases while retaining the first handoff at 24 commands
when another caller was waiting. Calls outside that worker kept their
normal budget. The control used the same binary with a limit of 96.
Input dependencies could stop either version earlier. The two stop
counts below exclude completed pieces and waits for GPU inputs.

| Route | Limit | Pieces | Hit limit | Early handoffs | CPU writes waiting for reads | Wait s | Replay s | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 96 | 279,700 | 217,327 | 60,836 | 0 | 0 | 23.173 | 22.660 |
| Forest | 384 | 128,715 | 47,189 | 80,354 | 436 | 1.752 | 24.639 | 22.008 |
| Room | 384 | 104,080 | 85,134 | 16,312 | 888 | 3.947 | 35.055 | 23.050 |
| Room | 96 | 372,644 | 357,850 | 11,276 | 0 | 0 | 31.472 | 23.717 |

The table follows run order. Replay ran in 54% fewer pieces in the
forest and 72% fewer in the room. Both longer runs spent more time
in replay and had lower frame rates. The waits for earlier GPU reads
can occur during replay, so adding those times would double count them.
We removed the experiment and kept the 96-command limit.

### Checking workgroup counts

An earlier forest report counted 40,573 indirect argument reads in
place. This includes mesh draws and compute dispatches. It does not
give the number of compute barriers saved.

For an indirect dispatch, a shader bounds the grid or a transfer copies
it into the driver uniform on devices without buffer addresses. Both
paths issued a barrier for the indirect read immediately before the
dispatch barrier. The latter already covers shader and transfer writes
and both consumers of the grid. Echora now relies on that barrier.
At that point the [grid test](development.md#testing-indirect-counts)
counted one barrier in argument preparation after the producer, down
from two. [Sharing dispatch barriers](#sharing-full-barriers-across-compute-dispatches)
also removes that dependency when the producer already covers it.
Lavapipe returned (2, 3, 1) and (1, 2, 4) through both the uniform and
the shader's workgroup count on each path. Mesh draws keep their own
barrier before rendering.

The renderer also rejects null, misaligned and overflowing indirect
argument locations. Direct compute dispatches check each axis against
the device limit. Direct mesh draws, including counts read back by
the CPU, check both the individual axes and their product using the
limits for the first stage, task or mesh. Synthetic tests include a
product that would wrap to zero in 32 bits. These checks do not show
that an invalid count caused either Radeon fault. Gameplay timing and
hardware mesh execution remain unverified.

### Sharing full barriers across compute dispatches

A dispatch needs earlier writes visible to its shaders and indirect
argument reader. It also needs to make its own writes visible to later
work and host reads. Previously, even a full barrier immediately before
a dispatch left the renderer recording another dependency.

First we included host writes in full barriers and checked for one
after preparing textures, descriptors and indirect arguments. That
saved about 35 pre-dispatch barriers per frame. In a single executable
with GPU item timestamps, dispatch time changed from 5.140 to 5.110
ms/frame in the forest and 4.972 to 4.988 in the room.

We then extended the existing post-dispatch dependency to cover all
earlier commands and host uploads. It still covers host reads. A
following dispatch, indirect count reader or guest barrier can reuse
it until another command requests the buffer or the submission ends.
This also orders earlier attachment writes. Preparing an indirect grid
consumes the dependency, so the dispatch still orders the resulting
grid writes before both the indirect read and the uniform read.

The [grid and uniform tests](development.md#testing-indirect-counts)
passed on Radeon and with synchronization validation on Lavapipe.
They check direct reuse and a transfer changing the grid, with buffer
device addresses enabled and disabled, and verify the returned bytes.

We compared the combined change with `cda42a57` on Radeon with adaptive
submissions. All seven translated libraries matched. The reused host
profile had one control flow mismatch in dispatch recording. Each row
shows a single instrumented pair, control → shared dependencies. The
standalone column counts explicit full barriers outside dispatches.
GPU times are exclusive ms/frame and include timestamp overhead.

| Route | Dispatches reusing a barrier/frame | Standalone barriers/frame | Standalone GPU ms | Dispatch GPU ms | All items GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 82.69 | 262.73 → 215.48 | 0.797 → 0.723 | 5.255 → 5.097 | 17.016 → 16.659 |
| Room | 82.53 | 227.03 → 184.58 | 0.698 → 0.638 | 4.986 → 4.975 | 14.204 → 14.111 |

The room trial executed 2,033 more dispatches across 1,600 intervals.
One program accounted for 2,010 of those, taking 19.618 ms in total
against 1.378 ms. Earlier trials also saw both low and high counts
for this program. The forest control had about 1.15 extra dispatches
per frame. These comparisons include different workloads.

Without timestamps the separate executables gave the following FPS,
again control → shared dependencies. Both orders lost FPS in the
forest, despite the lower instrumented GPU total.

| Route | Trial first | Trial second |
| --- | ---: | ---: |
| Forest | 37.133 → 36.726 | 37.204 → 36.979 |
| Room | 39.421 → 39.048 | 39.124 → 39.138 |

To check for differences from code placement, a second private build
selected the original or combined dependencies in one executable.
The reused host profile had two control flow mismatches. The first
pass favored sharing on both routes. Reversing the order reversed
both results. One room control interval met the 60 Hz budget.

| Route | Trial first | Trial second | Reused pre-dispatch barriers/frame | Fewer standalone barriers/frame |
| --- | ---: | ---: | ---: | ---: |
| Forest | 36.063 → 36.922 | 36.857 → 36.466 | 82.47–82.58 | 42.80–42.94 |
| Room | 39.103 → 38.789 | 38.557 → 38.954 | 81.24–81.73 | 42.17–42.22 |

Finally we trained the combined build on both routes. The profile
applied without warnings. The translated libraries again matched.
These pairs used normal timing and the same adaptive submission mode.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Second | 36.536 → 37.103 | 38.227 → 36.476 | 20.528 → 20.257 |
| Forest | First | 37.497 → 37.149 | 35.538 → 37.111 | 20.080 → 20.260 |
| Room | First | 39.323 → 38.912 | 29.712 → 30.228 | 14.041 → 13.760 |
| Room | Second | 39.213 → 39.127 | 30.012 → 30.133 | 13.763 → 13.714 |

The trained build saved about 125 barrier calls per frame across the
two categories above. It showed no consistent FPS gain. Room FPS fell
in both pairs despite lower replay time, with 1.2–1.3 more dispatches
per frame. We retained the reduction in recorded dependencies in
source and kept the installed runner unchanged. All 4,800 trial
intervals and 4,799 of 4,800 control intervals exceeded 16.667 ms.
Both checkpoint hashes matched. No measured run skipped GPU work,
submitted stale commands, timed out on sync or dispatched a thread
twice concurrently.

### Indirect counts in overlapping buffers

Two GPU copies can cover the same guest address. The runtime checked
whether either had newer bytes, then selected the first covering copy.
On Lavapipe the selected buffer held a mesh count of 1 even though the
other copy had received 3. This can change how much work runs.

Echora now searches the sorted dirty ranges in each overlapping pool.
When a single writer covers the binding, the runtime binds that exact
allocation. If different copies supply different words of a dispatch
grid, the runtime first checks that each byte has exactly one source
and that one aligned buffer can hold the grid. It copies the missing
pieces into that buffer on the GPU. Gaps, conflicting sources or a
missing destination still require the guest memory path.

A new visibility report replaces all 16 bytes at its destination. An
older overlapping mirror used to claim those bytes for CPU writeback
too. The runtime now records a GPU copy to each overlapping mirror and
keeps a single owner for writeback. It checks for possible aliases on
allocation and growth, so unrelated reports can stay batched.

A buffer created after the report missed that copy. On software Vulkan,
a new 64-byte binding read timestamp zero from guest memory even though
a smaller buffer already held timestamp 42. Before staging guest data,
Echora now checks overlapping buffers for pending GPU writes. It copies
each uncontested span directly between buffers and removes it from the
upload list. The original writer retains responsibility for CPU writeback.
Spans with competing writers keep the previous guest upload behavior.

The [regression](development.md#testing-indirect-counts) reads the
selected four-byte mesh count and twelve-byte compute grid back from
Vulkan buffers. It verifies 3 and (3, 3, 3), then (5, 3, 3) when the
first word comes from a separate writer. The completed submission
serial and guest bytes stayed unchanged during assembly. Another test
replaces the middle 16 bytes of a 32-byte write and verifies both
neighbors on the GPU and in guest memory. Ordering between arbitrary
overlapping shader stores remains unverified. The effect on Radeon
stability and gameplay FPS remains unknown.

### Queued writes after shared draw and dispatch inputs

When a command writes guest memory on the CPU, an earlier GPU command
may still be reading it through a different mapping of the same file.
The runtime already checked shared uniforms and condition words. It
now includes shared indices, read-only graphics storage buffers, mesh
group counts and indirect compute arguments. Each imported buffer
carries the exact file range to the point where the command is recorded.
A submission during preparation can change the required serial.
Copies and resident buffers do not add shared ranges.

The Linux test imports a real guest mapping, checks index alignment,
four-byte mesh counts and twelve-byte dispatch arguments, and checks a
write through a second mapping. A write between two spans leaves the
submission pending. A write touching the last byte waits for it.

With those ranges tracked, one buffer clear per frame waited for an
earlier GPU read. We tested leaving the clear at the head of the queue
and releasing the replay lock while the GPU finishes. Replay checks the
range again on resumption. Inline replay and submissions without a
timeline signal still wait synchronously. A Vulkan test holds a submission
behind a semaphore and verifies that replay yields with the queue cursor
unchanged, then releases the submission and checks that the wait clears.

| Route | Clear wait | FPS | p95 ms | Replay ms/frame | Synchronous waits | Pauses |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Under lock | 21.457 | 66.237 | 31.522 | 800 | 0 |
| Forest | Lock released | 22.045 | 65.452 | 29.156 | 0 | 1,430 |
| Room | Under lock | 22.190 | 50.975 | 24.615 | 1,600 | 0 |
| Room | Lock released | 22.787 | 51.105 | 20.443 | 0 | 4,123 |

Synchronous waits took 2.260 s in the forest and 7.534 s in the room.
The worker checks again after at most 1 ms of requested semaphore wait,
so the same clear can pause several times. Each row is a single run.
Both routes remained below the earlier 96-command controls. Neither
route reported skipped GPU operations, stale submissions or sync timeouts.

A diagnostic repeat of `be24d98` checked all 1,023 forest and 1,706
room page tables. Capture at 160 × 90 covered every present from 3,800
through 4,599 in the forest and 4,000 through 5,599 in the room.
No thumbnail met the blackout threshold or the isolated black or white
tile criteria. The diagnostic runs averaged 21.616 and 22.589 FPS,
respectively. Both checkpoint hashes matched. The Radeon crash did
not recur in these runs. Its cause remains unconfirmed.

### Waiting outside the lock before uniform updates

The [recording comparison](#recording-register-arguments-directly)
included a forest run with 255 uniform updates blocked on earlier GPU
reads for 1.099 s. An update now checks the exact captured byte count
and destination before consuming its queue entry. If a prior shared
read overlaps and a submission wait is available, replay yields the
NVN lock with that entry still at the head. It resolves the address
again on resumption. Synchronous execution retains the final check.
An [alias test](development.md#testing-uniform-updates) covers the
difference between an overlapping final byte and overlapping padding.

At default settings, the forest reached 25.102 FPS with a 61.112 ms
p95 and the room reached 25.583 FPS with a 47.055 ms p95. Neither
needed to defer a uniform update or wait synchronously for a queued
reader. These runs used earlier compiler feedback.

We then set `ECHORA_UNIFORMS_IN_PLACE=all` to stress the forest route.
An initial control compiled 115 programs from SPIR-V for 9.646 s and
is excluded. With matching shader caches neither run below compiled
a program from SPIR-V.

| Wait location | FPS | p95 ms | Synchronous uniform waits | Replay pauses for updates | All replay input waits s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under lock | 20.111 | 72.066 | 23,958 | 0 | 1.696 |
| Outside lock | 21.412 | 71.961 | 0 | 26,731 | 10.354 |

The total synchronous read wait for CPU stores fell from 12.420 to
2.574 s. The remaining 799 waits preceded counter reports. Multiple
pauses can belong to one update. Guest thread 85 ran 60.01 and 51.85
billion instructions, respectively. This diagnostic changes the
workload and cannot predict a gain at default settings. Both normal
and stress runs exceeded 16.67 ms on every interval and reported no
GPU skips, stale submissions or sync timeouts.

### Comparing the combined changes with the installed runner

A new forest training run covered the scheduler, recording, package
read, guest memory and uniform update changes together. We compared it
with the [installed build](#padding-gpu-written-uniforms-without-a-cpu-wait)
using the normal Radeon presets. No measured window compiled programs
from SPIR-V. Worker waits sum across threads and can overlap.

| Route | Build | FPS | p95 ms | Replay ms/frame | Worker waits s | Thread 85 instructions (billions) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Combined | 25.361 | 57.065 | 22.646 | 6.989 | 34.69 |
| Forest | Installed | 25.381 | 54.599 | 22.882 | 7.741 | 32.03 |
| Room | Installed | 25.909 | 46.339 | 15.317 | 15.823 | 63.04 |
| Room | Combined | 25.598 | 46.924 | 15.620 | 15.368 | 66.45 |

The combined forest run paused 109 times for uniform updates. No
trial waited synchronously for a queued GPU read before a CPU write.
All 4,800 intervals exceeded 16.67 ms, both checkpoints retained their
checksums and neither route reported skipped operations, stale
submissions or sync timeouts. With no overall gain we left the installed
runner in place. The combined runner SHA-256 was
`aec90b48f9b0ad07cc8de95bcf9b1485d449fc207d168cfec9c4b7597f140df0`.

### Preempting guest threads during memory pool waits

In a forest trace over presents 4,160–4,250, the main thread spent
22.9 ms per frame parked in address waits. We temporarily marked
successful parks and the thread completing each wait. From the wake
to the next guest span on the main thread took just 0.31 ms per
frame in total. After command submission, worker 62 signaled 13.65 ms
of the main thread's waits per frame. Worker 62 itself often needed
worker 67. During waits signaled by 62, guest thread 6 spent 3.22 ms
per frame waiting for replay on the core that 62 needed. These times
overlap and include instrumentation.

While a memory pool destructor waits for the replay thread, the worker
now checks for preemption at 100 µs intervals. A request returns control
to the normal scheduler with the PC still at the NVN thunk. Dispatch
checks replay again on resumption. No destructor has run at the point
of interruption. The fallback to helping after 8 ms without progress
remains. The preemption counter counts interruptions, which can occur
several times during a single call. The wait timer includes each
interrupted wait and excludes time spent running other guest threads.

The first trial at 250 µs reached 26.675 FPS in the forest and 26.613
in the room. We then compared the shorter interval with the combined
build above on the same translated libraries and Radeon presets.

| Route in run order | Poll interval | FPS | p95 ms | Pool wait s | Interruptions |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | 100 µs | 27.291 | 46.042 | 2.396 | 12,878 |
| Forest | Original | 24.423 | 65.751 | 6.445 | 0 |
| Room | Original | 25.621 | 46.900 | 9.478 | 0 |
| Room | 100 µs | 26.664 | 40.878 | 5.568 | 23,820 |

The forest control was unusually slow. Thread 85 ran 37.11 billion
instructions there and 29.63 billion with interruptions. The two room
runs also differed in guest work (71.24 and 60.72 billion respectively).
The comparison cannot isolate the effect of shortening the poll interval.

After installing the runner and its matching libraries locally, the
forest repeated at 27.304 FPS (46.401 ms p95) and the room at 26.469
FPS (41.400 ms p95). Both repeated runs passed the GPU checks and
all 2,400 intervals exceeded 16.67 ms. Replay averaged 23.775 ms in
the forest and 15.690 ms in the room. The runner SHA-256 was
`b354a12312c294fcb72a83477fe0df8e395b63d88394a3bfddb129a6ea32b722`.

### Replacing recorded command lists in place

A forest profile of the [interruptible wait build](#preempting-guest-threads-during-memory-pool-waits)
sampled queue execution 638 times among 5,906 replay thread samples.
Several frequent sites were handle lookups and reference count updates
when entering called lists. Publication also touches the same registry.

Replacing a handle now retains its map entry and order slot. The
previous commands can still be in use by queued submissions. Only an
exclusively owned reference to a single command without allocated
captures or state can be recycled. Otherwise the new list gets its
own allocation. A recorder that only returns the handle no longer
takes a second reference for diagnostics.

The [short recording benchmark](development.md#timing-short-command-buffer-recordings)
ran in alternating order on one logical CPU. After two warmup pairs,
the median of 20 process medians fell from 480 to 428 ns per recording,
with the revised code faster in all 20 pairs. Reading commands three
entries ahead improved three binding benchmarks by at most 0.5% by
paired median. We removed that experiment.

We also tested sharing a single reference to a texture and sampler
between the cache and each draw. The profile spent 3.975 ms per frame
binding textures, including revalidation. The shared version kept
the checks but added allocations on misses. We removed it after both
routes took longer per draw and in replay than list reuse alone.

| Route | Build | FPS | p95 ms | µs/draw | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Installed | 27.304 | 46.401 | 9.456 | 23.775 |
| Forest | List reuse | 26.907 | 47.411 | 9.626 | 23.811 |
| Forest | List reuse and shared textures | 27.179 | 45.832 | 9.919 | 24.309 |
| Room | Installed | 26.469 | 41.400 | 9.475 | 15.690 |
| Room | List reuse | 26.600 | 41.042 | 9.431 | 15.430 |
| Room | List reuse and shared textures | 26.482 | 41.172 | 9.857 | 15.930 |

The installed results are the verification runs above. The test
builds used the same host profile, with some changed functions losing
profile feedback. Neither change demonstrated an overall FPS gain.
We retained the publication change in source and left the installed
build untouched. All four new runs passed the GPU checks, with every
interval longer than 16.67 ms. The original saves kept their checksums.

### Replay lookups for nested command lists

After [changing atomic address lookups](#direct-page-lookups-for-floating-point-atomic-additions),
queue execution accounted for 884 of 5,686 replay worker samples in
the forest and 921 of 5,954 in the room. The instruction reading the
command name length had 90 and 108 samples. The branch immediately
after incrementing a list's reference count had 47 and 61. Sampling
can attribute a stall to a nearby instruction. Both sites motivated
a closer look at fetching a list under the publication lock.

| Profiled route | Live lists at end | Replay ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Forest | 57,851 | 21.379 | 35.420 | 38.965 |
| Room | 53,648 | 14.024 | 37.525 | 31.684 |

Both runs used 100 items per submission. All 2,400 intervals exceeded
16.667 ms. The checkpoint hashes matched and neither run recorded
skipped GPU operations, stale submissions, sync timeouts or double
dispatches.

We isolated the live lookup, use-order update and reference acquisition
and release on CPU 4. Each batch visited 131,072 pseudorandom handles
at multiples of 64 with an empty command vector per handle. We checked
the final list clock. Each process used the median of seven batches
after two warmups. For each trial we reversed process order on alternate
pairs and measured 16 pairs after two warmup pairs. Values below are
control → trial medians in ns/lookup, with faster pairs in parentheses.

| Trial | 4,096 lists | 65,536 lists | 262,144 lists |
| --- | ---: | ---: | ---: |
| Smaller records | 14.12 → 17.20 (2) | 30.19 → 41.47 (0) | 32.15 → 47.15 (0) |
| Separate handles | 14.23 → 15.06 (6) | 29.95 → 41.37 (0) | 32.14 → 43.15 (0) |
| Read tail first | 13.98 → 14.15 (7) | 28.54 → 31.83 (5) | 31.80 → 32.30 (7) |
| Prefetch vector header | 14.15 → 14.70 (1) | 32.34 → 33.93 (6) | 31.87 → 34.25 (4) |

On x86-64 the original list value and order node occupy 24 and 32 bytes.
Narrowing the indices and reuse counter reduced those to 16 and 24.
Keeping the full counter and moving handles into a separate array
produced a 24-byte value and 16-byte node. Both compact layouts slowed
every pair at the two larger sizes. The other trials kept the original
sizes. One checked whether the list was already newest before unlinking
it. Another prefetched the vector header before updating the order.

We dropped all four changes. The [lookup benchmark](development.md#timing-command-list-lookups)
isolates one step of replay. These results do not measure command
execution, contention with publishers or the cost of archive eviction.

### Separating live command list lookups from archive restores

We sampled the replay worker of `5f623333` from presents 3,800–4,600
in the forest and 4,000–5,600 in the room. Queue execution accounted
for 685 of 5,413 and 829 of 5,720 host samples. Both routes had 77
samples at the instruction reading the command name length and 48
and 47 respectively at the branch after taking a list reference.
Nearby instructions may account for some stalls. The reports counted
25 archive restores in the forest and zero in the room.

We added a [nested replay benchmark](development.md#timing-command-list-lookups)
to measure lookup together with queuing and running a short list.
It uses 32,768 distinct handles and one scissor per list. One caller
names either one or eight handles at a time. Calls still execute every
child in the requested order. The lookup-only test visits empty lists.
The short recording test publishes one draw at a reused control address.

We compared three trials against the same control on CPU 4. The first
stored the reference count and commands together in a shared slice.
The second kept the vector and used a direct mutable lookup for a live
handle. A miss enters a separate cold function to check the archive.
The third also borrowed the registry for nested calls and cached the
list logging switch alongside the other replay switches. Replay still
holds the caller across deque growth and takes a reference to each
child while holding the publication lock.

Each column shows control → trial median ns for 16 alternating pairs
after two warmup pairs. Parentheses count faster pairs. Nested timings
are per child and include the caller's work.

| Workload | Shared slice | Separate restore | With borrowed registry |
| --- | ---: | ---: | ---: |
| Lookup, 4,096 lists | 18.41 → 18.88 (7) | 18.21 → 10.76 (16) | 18.33 → 11.06 (16) |
| Lookup, 65,536 lists | 42.67 → 42.05 (13) | 42.88 → 20.38 (16) | 42.83 → 20.37 (16) |
| Lookup, 262,144 lists | 48.16 → 47.64 (12) | 48.23 → 24.07 (16) | 48.13 → 24.09 (16) |
| Nested, one handle | 81.98 → 80.21 (16) | 81.70 → 80.70 (14) | 81.67 → 75.25 (16) |
| Nested, eight handles | 50.90 → 49.13 (15) | 50.67 → 46.50 (16) | 50.79 → 40.74 (16) |
| Short recording | 443.5 → 475.5 (0) | 446 → 452 (2) | 444.5 → 443.5 (7) |

We discarded the shared slice because every recording pair slowed down.
We tested the borrowed registry build against `5f623333` at 100 items per
submission. The six translated libraries and shared guest library matched
by hash. The same saved host profile produced 153 control flow mismatches
in the control and 182 in the trial, including the queue and lookup
functions in the trial. The table gives control → trial in run order.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest, cold control | First | 35.893 → 36.339 | 37.186 → 37.045 | 21.245 → 20.843 |
| Room | Second | 38.420 → 38.230 | 30.621 → 30.778 | 13.946 → 14.557 |
| Forest | Second | 36.612 → 33.679 | 35.996 → 57.284 | 20.820 → 22.281 |
| Room | First | 38.287 → 38.256 | 30.571 → 30.699 | 13.618 → 13.973 |
| Forest, warm repeat | First | 36.506 → 35.611 | 39.037 → 37.947 | 20.713 → 21.376 |

The first forest control built three programs from SPIR-V in 297 ms.
We repeated the pair after warming the cache. The slowest trial spent
the first 100 forest intervals at 18.256 FPS and the last 700 at
38.301 FPS. Its control ran at 26.090 and 38.850 FPS respectively.
All four warm comparisons favored the control for FPS and replay.

We then collected compiler feedback on both complete routes. The
two training runs recorded roughly nine million list lookups and 26
visits to the restore function. The resulting build had no profile
warnings or instrumentation sections. We repeated both orders against
the same warm control. Values show control → retrained trial.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | Draws |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 36.353 → 37.002 | 36.590 → 37.597 | 20.886 → 20.394 | 1,099,108 → 1,123,864 |
| Forest | First | 36.540 → 37.108 | 39.786 → 37.061 | 20.798 → 20.223 | 1,121,256 → 1,117,536 |
| Room | First | 38.482 → 38.720 | 30.477 → 30.641 | 13.760 → 13.743 | 1,373,430 → 1,381,387 |
| Room | Second | 38.215 → 38.458 | 30.445 → 30.486 | 13.584 → 13.443 | 1,372,897 → 1,376,528 |

The retrained trial improved average FPS and replay time in every pair.
Room p95 increased slightly in both orders. The control retained its
earlier compiler profile, so these comparisons measure the combined
build. They cannot isolate a gameplay benefit from the source changes
or predict results on another title. We kept the shorter live path and
borrowed registry for the repeatable nested replay savings.

Across the 18 comparison runs all 20,800 intervals exceeded 16.667 ms.
The checkpoints matched their hashes. We observed no skipped GPU
operations, stale submissions, sync timeouts or double dispatches.
The profiling and training runs are excluded from the FPS comparisons.

### Direct returns on foreground guest threads

The [host profile](codegen-speed.md#select-regions-from-a-local-run)
of the installed build recorded 22,077 samples on guest threads 1 and
62–72 in the forest. Of these, 15,102 landed in translated libraries.
Samples on thread 85 concentrated in two comparison functions while
samples on the foreground workers were spread over many functions.
Selecting the foreground workers with `hot-regions --guest-threads
1,62,63,64,65,66,67,68,69,70,71,72 --coverage 0.495` gave 36 regions.
A separate ranking by symbol yielded the same set.

We enabled [known returns](codegen-speed.md#long-windows-and-known-returns-opt-in)
in these regions only. After a call, the generated code checks whether
execution reached the expected return address. A match gives the next
block a constant address. A mismatch returns to the dispatcher.
The two builds used the same list reuse code, layout files and host
profile. Rates below divide total guest instructions on the selected
threads by their summed guest time, including inline host work. These
times overlap and exclude waits for the machine lock.

| Route in order | Return path | FPS | p95 ms | Guest instructions/µs | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Known | 27.334 | 46.437 | 175.24 | 23.969 |
| Forest | Ordinary | 27.039 | 46.334 | 174.41 | 23.570 |
| Room | Ordinary | 26.779 | 40.585 | 174.28 | 15.511 |
| Room | Known | 26.860 | 40.380 | 174.35 | 15.586 |

Neither difference was large enough to change the default. All 4,800
intervals exceeded 16.67 ms. All four runs completed without skipped
GPU operations, stale submissions or sync timeouts.

### Subtraction flags in foreground regions

In a private translation we changed 20,925 flag-setting subtractions
and comparisons in the same 36 regions. The replacement computes
the result and signed overflow with Rust's signed `overflowing_sub`
and sets carry by comparing the unsigned operands. The result and all
four flags matched the existing add-with-carry implementation on pairs
of boundary and pseudorandom inputs at both widths.

At optimization level 1 a dependent chain of 64-bit subtractions
fell from 2.86 to 1.96 ms per 1,228,800 operations. The 32-bit version
fell from 2.03 to 2.00 ms. Most of the changed sites (13,753) used
32-bit operands. The six libraries saved only 390,592 bytes of text.

The forest measured 27.052 FPS with a 45.964 ms p95. The room measured
26.601 FPS with a 40.974 ms p95. Foreground throughput was 174.49 and
173.67 guest instructions/µs respectively, close to the ordinary return
runs above. Both passed replay checks and missed the budget throughout.
We kept the existing arithmetic.

### Smaller machine code in foreground regions

We rebuilt the same 36 packages with Cargo's `opt-level = "s"`.
Changing the compilation settings renamed symbols. A local script
matched the generated region and function names across builds and
recalculated the size of the ordered text from the linked symbols.
It retained 5,921 of 5,932 entries in their previous relative order,
including 1,139 renamed symbols. The six text sections together shrank
from 2,538,716,943 to 2,520,327,711 bytes.

| Route | FPS | p95 ms | Foreground guest instructions/µs | Replay ms/frame |
| --- | ---: | ---: | ---: | ---: |
| Forest | 26.713 | 47.320 | 171.43 | 23.426 |
| Room | 26.396 | 42.526 | 172.33 | 15.575 |

Both runs passed replay checks. Neither met the frame budget on any
interval. The smaller code did not improve foreground throughput or
frame times relative to level 1, so the compiler settings stay unchanged.

### Sharing the decoded vertex layout with shader setup

A fresh forest profile on the RX 9070 XT recorded 5,109 replay
samples. Of these, 49 landed directly in `generic_input_types`. Shader
setup walked the recorded attribute maps to classify integer inputs,
then read them again for vertex format specialization. Geometry setup
already decodes the same immutable snapshot.

Both paths now use the same parsed attributes. A table classifies the
ten-bit NVN format by name, even for codes without a vertex fetch
decoder. The program cache still requires the same attribute snapshot,
program handles, fragment output types, present and flush epoch. The
queue keeps a reference to its parsed layout until either snapshot
changes. Buffer addresses and lengths still come from the current draw.
Tests cover all 1,024 codes, missing and excess locations, rebinding the
same snapshot, queue changes and clearing the attribute state.

A local variant of `vertex_layout_cost` classified seven input slots,
read three specialization formats and fetched the corresponding buffer
entries. Each batch processed 24,576 draws on CPU 4. The table gives
the middle times of 18 batches per path with alternating order. It
includes the layout map lookup on both paths and excludes the queue's
new shortcut.

| Layouts cycled each draw | Separate passes ns/draw | Shared layout ns/draw |
| ---: | ---: | ---: |
| 1 | 105.57 | 31.15 |
| 8 | 110.07 | 30.89 |
| 48 | 114.86 | 31.95 |
| 256 | 367.81 | 273.94 |

The first four gameplay runs used opposite orders on the two routes.
The last two added the queue reference to avoid looking up the layout
twice when checking for a possible uniform wait before the draw.

| Route | Layout | FPS | p95 ms | µs/draw | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Shared | 27.007 | 47.141 | 9.505 | 23.853 |
| Forest | Separate | 27.036 | 46.574 | 9.571 | 23.750 |
| Room | Separate | 26.396 | 41.940 | 9.587 | 15.533 |
| Room | Shared | 26.517 | 41.415 | 9.537 | 15.782 |
| Forest | Shared with queue reference | 26.994 | 46.621 | 9.527 | 23.502 |
| Room | Shared with queue reference | 26.463 | 41.243 | 9.479 | 15.520 |

The isolated gain was clear. The difference in gameplay FPS was small
and inconsistent across routes. All 7,200 intervals exceeded 16.67 ms.
The six runs reported no skipped GPU operations, stale submissions or
sync timeouts. Both checkpoint checksums matched. The final trial
runner SHA-256 was
`8cb40157f94a103c8557bca07d843640586d18cfe4ba806e0dd78dfb98fc8c3a`.

### Waking a pool destructor on a scheduler request

We tried checking for a pending switch before entering the replay
wait. One variant also signaled a separate condition variable for the
worker when the scheduler requested preemption. Completion and failure
woke all observers. The scheduler signaled without acquiring the NVN
lock, so the worker retained a 500 µs timeout for a notification that
raced entry into the wait. All versions kept the fallback to helping
after 8 ms without replay progress.

The controls used the [queue's decoded vertex layout](#sharing-the-decoded-vertex-layout-with-shader-setup).
The last column gives the time guest thread 6 waited to acquire the
NVN lock on its calls. The pool counter covers time inside the replay
wait, including interrupted attempts. Both are totals for each window.

| Route | Check | FPS | p95 ms | Interruptions | Pool wait s | Thread 6 lock wait s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | After 100 µs | 26.994 | 46.621 | 12,095 | 2.240 | 0.367 |
| Forest | Before 25 µs | 26.949 | 50.068 | 31,120 | 2.013 | 0.765 |
| Forest | Before wait with wakeup | 26.901 | 47.435 | 32,017 | 1.384 | 0.874 |
| Forest | Before 100 µs | 26.748 | 48.830 | 21,312 | 2.121 | 0.568 |
| Room | After 100 µs | 26.463 | 41.243 | 24,107 | 5.603 | 0.635 |
| Room | Before 25 µs | 26.271 | 41.698 | 55,603 | 4.272 | 1.374 |
| Room | Before wait with wakeup | 26.673 | 41.580 | 36,896 | 3.213 | 0.959 |
| Room | Before 100 µs | 26.245 | 42.308 | 36,442 | 4.432 | 0.947 |

Targeted wakeups cut pool wait time by 38% and 43%, respectively,
but increased the number of retries and time acquiring the NVN lock.
Neither route showed a consistent frame time improvement. The two
forest trials with early checks alone also recorded 627 and 649
deferred uniform updates and 1.153 and 1.235 s of replay input waits.
The control and targeted wakeup runs recorded 37 and 43 updates and
0.311 and 0.325 s of input waits. These runs cannot establish why
the update counts changed. All 9,600 intervals exceeded 16.67 ms.
All runs passed the replay checks and both checkpoint hashes matched.
We retained the original 100 µs poll and check after waiting.

### Queueing uniform updates behind shared readers

Two ordinary forest traces logged potential conflicts between captured
uniform updates and outstanding GPU reads. One had none during the
measurement window. In the other, all 221 conflicts covered 16 bytes at
the start of a 64 KiB binding. All matched the GPU page table and shared
file mapping. Replay paused 150 times. A conflict can disappear before
a wait is needed, and an update can encounter it again on resumption.

Under contention, replay now records a transfer into the shared buffer
in GPU order when the mapping matches, no separate copy holds pending
writes and the transfer fits in 64 KiB of whole words. It orders pending
counter resolves first, invalidates caches for the exact destination
and tracks the write by file range for CPU access through aliases.
Other updates retain the CPU path. The [Radeon test](development.md#testing-uniform-updates)
overlaps a reader by one word, drops the captured data and resolves
through an alias of the last byte. All 16 bytes and both neighbors
matched.

The forest stress test used `ECHORA_UNIFORMS_IN_PLACE=all`. The two
controls used the queue layout cache and the CPU update path. The
last run used the final build with separate benchmark reporting of
shared updates. No run compiled a shader from SPIR-V in the window.

| Path in run order | FPS | p95 ms | GPU updates | Update pauses | Replay input waits s | Submissions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared | 26.486 | 48.108 | 57,377 | 18 | 1.487 | 15,254 |
| CPU | 21.877 | 59.983 | 0 | 27,102 | 10.022 | 37,916 |
| CPU | 22.010 | 56.179 | 0 | 27,012 | 10.122 | 37,943 |
| Shared | 26.302 | 47.731 | 57,399 | 10 | 1.354 | 15,292 |

Both shared runs still had 800 synchronous waits for readers before
counter reports. The stress setting changes which uniforms use direct
descriptors. The improvement cannot be extrapolated to normal play.

At default settings the first build reached 26.976 FPS in the forest
and 26.428 FPS in the room. The final build reached 26.840 and 26.283
FPS with p95 intervals of 48.528 and 42.805 ms. Neither build queued or
deferred a uniform update in those four windows. All eight timed runs
passed replay checks and exceeded 16.67 ms on every interval. The
checkpoints retained their original hashes. Final trial runner SHA-256
was `27ce79ccacf4e5a69445c828584719e63c3b145e2e33dbc67df34e1fdbcf1d2c`.

### Direct register access in calling windows

A prototype applied [direct register access](codegen-speed.md#direct-register-access-in-calling-windows-opt-in)
to 2,124 windows in the same [36 foreground regions](#direct-returns-on-foreground-guest-threads).
Editing the generated Rust removed 901,924 register assignments around
calls, helpers and exits. The six text sections shrank from 2,538,716,943
to 2,519,756,255 bytes. All 5,932 ordered symbols kept their order.
Both builds used the same host profile and uniform update code.

| Route | Registers | FPS | p95 ms | Foreground guest instructions/µs | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Locals | 26.840 | 48.528 | 173.48 | 24.713 |
| Forest | Direct | 27.838 | 46.450 | 180.11 | 23.914 |
| Room | Locals | 26.283 | 42.805 | 174.48 | 15.914 |
| Room | Direct | 27.128 | 40.710 | 178.77 | 15.887 |
| Forest repeat | Direct | 27.809 | 46.461 | 179.93 | 23.882 |
| Forest repeat | Locals | 27.169 | 47.126 | 174.20 | 23.681 |
| Room repeat | Locals | 26.543 | 41.151 | 173.16 | 15.990 |
| Room repeat | Direct | 27.385 | 39.745 | 177.28 | 15.724 |

The first comparison used earlier control runs. The repeat ran the
four tests consecutively in table order. Direct access improved FPS by
2.4% in the forest and 3.2% in the room on repeat. All intervals still
exceeded 16.67 ms. Replay checks passed and the original checkpoint
checksums matched.

At 70% coverage the compiler selected 79 regions and changed 78.
One contained no direct or indirect Core calls. Text shrank to
2,498,932,975 bytes. This build reached 27.541 FPS in the forest
(47.312 ms p95) and 27.260 FPS in the room (40.281 ms p95). Extending
coverage did not consistently improve the result.

We returned to 36 regions and extended the removal of overwritten PC
stores to recognize constant writes to in-bounds general registers.
This removed 16,257 extra PC assignments in the generated Rust and
matched the prototype apart from whitespace. The installed runner
(`3fde077a33a8cc2b20dbdbdfa328fc5b4a58327fad5fc381d4fa355a93a7a3b3`)
reached 27.634 FPS in the forest (45.899 ms p95, 23.960 ms replay)
and 27.103 FPS in the room (40.747 ms p95, 15.824 ms replay).
Both routes passed the GPU checks. All 2,400 intervals exceeded the
60 Hz budget. The option remains off by default for fresh translations.

### Additional SIMD inlining with direct registers

We added `inline-vector-unary,inline-vector-int,inline-vector-pairwise,inline-fp-scalar,inline-vector-misc,direct-q-pairs,vector-float-runs,float-run-loads`
to the 36 regions using `direct-call-regs`. The ordered code grew
from 218,657,801 to 221,501,986 bytes, retaining 5,921 of 5,932 entries.
The first run reached 28.002 FPS in the forest and 27.509 in the room.
A consecutive comparison followed.

| Route in run order | Extra inlining | FPS | p95 ms |
| --- | --- | ---: | ---: |
| Forest | Yes | 27.739 | 44.278 |
| Forest | No | 27.983 | 45.235 |
| Room | No | 27.466 | 39.774 |
| Room | Yes | 27.572 | 40.289 |

The small changes in FPS and p95 went in opposite directions in each
scene. We kept the installed direct-register build. All six trials
passed replay checks and missed the 60 Hz budget on every interval.

### Checking mapped reads against pending page-table writes

An 80-present timeline starting at forest present 4,170 showed thread
1 frequently waiting on address signals from thread 62. Some of these
waits included several milliseconds inside
`nvnMemoryPoolInvalidateMappedRange`. A second trace classified 112
mapped reads that spent over 50 µs in the GPU pre-wait. Of those, 21
had no pending writer to the requested file bytes. All 311 disjoint
pre-waits together occupied 41.065 ms across the workers.

Before releasing the NVN lock to wait, the worker now checks whether
the whole range matches one imported file span in the current page
table. A separate resident mirror, unknown write bounds or a pending
write to any of the same file bytes keeps the original wait. The
invalidate repeats the check under the lock and still resolves transfers
and deferred storage. `ECHORA_UNBOUNDED_WRITE_WAITS=1` disables this
shortcut. A Radeon test checked adjacent bytes, a write through an
alias, invalid ranges and a new unbounded write before the actual call.

| Route in run order | Range check | Disjoint reads | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: |
| Forest | Yes | 2,413 | 27.843 | 45.985 |
| Forest | No | — | 27.503 | 44.638 |
| Room | No | — | 26.989 | 40.399 |
| Room | Yes | 18 | 27.364 | 40.003 |

The counter counts disjoint reads while work is pending. A fence
marker may already have passed, so these are not all blocking waits.
The small number in the room makes the FPS difference there unlikely
to come from this change alone. The forest p95 increased. Replay checks
passed on both routes and every interval exceeded the 60 Hz budget.

### Waiting for the last writer of the mapped bytes

In a second 80-present forest trace, 70 pre-waits over 50 µs had a
matching writer in a submission earlier than the global wait target.
The runtime uses that submission's fence when it can prove that all
later writes are disjoint using the same checks as above. A strictly
earlier submission is already queued. The marker for the later batch
does not apply. Both the pre-wait loop and the invalidate check for
new writes when they regain the NVN lock. The global pending state
stays intact for subsequent reads.

A Radeon test recorded writes to adjacent bytes in two submissions
through an alias. Reading only the first range left the second batch
unsubmitted. Extending the read one byte into the second range kept
the original wait. A separate test recorded an unbounded write before
the invalidate and verified completion.

| Route in run order | Build | FPS | p95 ms | Earlier fence selections |
| --- | --- | ---: | ---: | ---: |
| Forest | Earlier writer | 28.365 | 46.404 | 391 |
| Forest | Original global wait | 27.115 | 52.419 | — |
| Room | Original global wait | 27.247 | 40.443 | — |
| Room | Earlier writer | 27.217 | 40.077 | 36 |

The forest control had a slow opening. Over presents 3,900–4,600
the comparison was 29.710 versus 29.028 FPS. Room performance was
essentially unchanged. The installed runner
(`6ae31cf9aecb7ddabfc713e3c29160bb09599f7bcec78882a371a08d9be5f05e`)
repeated at 28.138 FPS in the forest and 27.218 in the room. The p95
times were 47.042 and 40.457 ms. All replay checks passed, the
checkpoint checksums matched and every interval exceeded 16.67 ms.

### Submitting mapped writes at guest signals

A private diagnostic timed waits before the actual mapped read or
blocking sync call. The duration includes selecting a writer, releasing
the NVN lock, waiting for GPU progress and reacquiring the lock.
One call can check multiple writers if replay advances. Times below
sum across workers, so they can overlap. A marker can signal before
the batch ends. A whole submission can instead use its timeline signal.

| Route | Wait target | Checks | Poll sleeps | Timeline waits | µs/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Sync marker | 448 | 6,016 | 0 | 836 |
| Forest | Mapped read marker | 397 | 6,031 | 0 | 914 |
| Forest | Mapped read submission | 1,167 | 0 | 858 | 1,200 |
| Room | Sync marker | 1 | 6 | 0 | 0.3 |
| Room | Mapped read marker | 2,055 | 59,404 | 0 | 3,842 |
| Room | Mapped read submission | 1,595 | 0 | 1,473 | 1,233 |

A trial submitted a recording when a guest sync or event marked new
page-table writes in that recording. The CPU still waited for the
required marker or batch and rechecked the dependencies. We compared
both policies in the same binary with the usual 100-item limit.
The two wait columns include only mapped reads and are ms/frame.

| Route in run order | At signal | Submissions/frame | Marker | Batch | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Room | Yes | 19.81 | 3.805 | 0.545 | 37.390 | 31.529 |
| Room | No | 13.36 | 3.796 | 1.258 | 36.393 | 32.021 |
| Forest | No | 18.44 | 0.872 | 1.283 | 35.422 | 37.204 |
| Forest | Yes | 25.14 | 1.273 | 0.402 | 34.958 | 38.890 |
| Forest | Yes | 25.45 | 1.241 | 0.436 | 34.663 | 42.689 |
| Forest | No | 18.66 | 0.949 | 1.223 | 34.942 | 38.525 |
| Room | No | 13.34 | 3.797 | 1.233 | 36.713 | 31.843 |
| Room | Yes | 19.79 | 3.939 | 0.477 | 37.143 | 31.858 |

Early submission shortened whole-batch waits on both routes. The room
gained 0.43–1.00 FPS, while the forest lost 0.28–0.46 FPS and its
p95 rose in both pairs. The broad rule added over six submissions per
frame. We dropped it.

The diagnostic and trial reused compiler feedback with 175 and 176
control-flow mismatches respectively. All six translated bundles
and the guest library matched the control. The ten runs missed the
frame budget on all 12,000 intervals. We saw no double dispatches,
skipped GPU operations, stale submissions or sync timeouts. Both
checkpoint hashes matched.

To identify a smaller set of signals, we traced presents 4,160–4,219
on each route. For each batch containing a mapped write followed by
a signal we recorded the marker, event or sync kind, item count and
whether the batch contained unbounded writes. We matched the serial
to later waits, including batches with multiple signals. Batches
with just one qualifying signal, a guest event after one item with
bounded writes, accounted for 31.61 of 93.86 ms of whole-batch waits
in the forest and 40.74 of 72.47 ms in the room. These times exclude
selecting the writer. They include waits on batches with no signal
in the trace window in the totals. This diagnostic had 179 compiler
feedback mismatches. Both routes passed the same integrity checks.

We tried submitting only at guest events after one work item with
new mapped writes. This trial kept sync fences and longer batches on
the original path. The averages below count submissions and sum wait
durations per frame. The sync column adds both kinds of sync pre-wait.
The marker and batch columns again refer to mapped reads.

| Route | One item | Submissions | Marker ms | Batch ms | Sync ms | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Yes | 19.97 | 0.918 | 1.025 | 1.197 | 34.708 | 38.388 |
| Forest | No | 18.54 | 0.922 | 1.111 | 0.829 | 35.208 | 40.700 |
| Room | No | 13.33 | 4.143 | 1.353 | 0.000 | 36.134 | 32.608 |
| Room | Yes | 15.44 | 3.896 | 1.038 | 0.005 | 36.867 | 31.662 |

The room gained 0.73 FPS. In the forest additional sync wait time
exceeded the reduction in whole-batch waits. The forest lost 0.50 FPS.
We kept ordinary batching. The build had 175 compiler feedback mismatches.
All six bundles and the guest library matched. Both checkpoint hashes
passed and all 4,800 intervals exceeded the budget. No run reported
double dispatches, skipped operations, stale submissions or sync timeouts.

### Waiting through earlier writes with unknown bounds

Previously any pending write with unknown bounds forced the mapped
read to use the global wait target. The shared file lookup already
includes the last such batch as a minimum. A later batch can be
excluded if its writes are all bounded and disjoint from the full
read through every alias. Unknown writes at or beyond the target,
incomplete mappings and separate resident mirrors retain the original
path. The worker checks again after reacquiring the NVN lock.

On Radeon the [mapped read test](development.md#testing-mapped-reads-on-linux)
first failed because an unbounded writer in batch two prevented the
lookup from returning that batch when the next one touched only
adjacent bytes. The revised test passed on imported guest memory.
A one-byte overlap or a new unbounded write in the later batch still
prevents taking the earlier fence. The earlier batch must finish even
when no bounded write overlaps.

A temporary counter found the additional opportunity in five of
1,112 earlier-writer selections over the forest route. None of the
1,350 selections in the room used it. We kept the narrower wait for
other workloads that mix bounded and unbounded writes. The diagnostic
ran at 35.101 FPS in the forest and 36.695 FPS in the room. With
176 control-flow mismatches against the host profile, this run
measures coverage only. The guest libraries matched. Both sessions
passed the integrity checks and all 2,400 intervals exceeded budget.

The benchmark now reports completed pre-wait checks and elapsed time
by call and target. We verified the output with a synthetic report
and two runs of the final source. This build reused feedback with
253 control-flow mismatches. These runs check the counters, and are
unsuitable for attributing a throughput change across builds.

| Route | Mapped marker ms/frame | Mapped batch ms/frame | Sync marker ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 0.876 | 1.298 | 1.012 | 34.562 | 41.850 |
| Room | 3.979 | 1.344 | 0.002 | 36.046 | 32.740 |

Neither run selected a whole-batch sync target. All 2,400 intervals
exceeded 16.67 ms. The guest library and six translated bundles matched
the control. Both save hashes matched. No run had double dispatches,
skipped GPU operations, stale submissions or sync timeouts.

### What keeps marker waits open?

We timed the last unsuccessful poll through the first successful one,
charging the entire wait if the first poll succeeded. This puts an upper
bound on the time lost to late detection. The room spent 3.823 ms/frame
waiting for mapped read markers, with just 0.149 ms in those final
intervals. The corresponding forest numbers were 0.867 and 0.076 ms
for mapped reads and 0.980 and 0.080 ms for syncs. In the room we
usually observed the Vulkan submit call return within the first few
polls. More aggressive polling has little room to help here.

A separate build recorded GPU item times and marked the positions of
wait targets. For frames 4160–4219 we matched each distinct marker
with a wait over 50 µs to its batch and summed the GPU items up to that
marker. The 82 room mapped read targets covered 1.806 ms/frame of
GPU work. Just two compute programs contributed 0.746 and 0.302 ms.
For 57 forest sync targets the corresponding figures were 1.635,
0.786 and 0.258 ms. These sums help locate expensive programs. Two
markers can share a prefix, work can start before the wait and earlier
batches may still be queued.

Across the entire routes each program ran once per frame. The matrix
program took 0.817 ms in the forest and 0.857 ms in the room. The
second program took 0.776 and 0.872 ms respectively. Item timestamps
add overhead and the two diagnostic builds had 166 and 208 control-flow
mismatches with the host profile. Use these figures for prioritization
only.

### Preemption during mapped read waits

After the [guest and replay measurements](#execution-counters-in-late-intervals),
we checked whether guest workers waiting for GPU results could give
their core to a higher-priority guest thread sooner. A private probe
timed each pre-wait from the first unsuccessful poll with a preemption
request to completion of that wait. We summed those remaining times
across workers. They can overlap. The probe reused host feedback with
51 control flow mismatches.

| Route | Mapped marker waits with requests | Remaining ms/frame | Submission waits with requests | Remaining ms/frame |
| --- | ---: | ---: | ---: | ---: |
| Forest | 43 | 0.067 | 31 | 0.026 |
| Room | 284 | 0.321 | 29 | 0.016 |

No sync wait saw a request. All 284 room marker waits still had a
request at a failed poll after at least one sleep. We tried yielding
after two sleeps when the marker was still pending. The guest PC
stayed at the invalidate thunk so the worker rechecked the writer
on resumption. Submission and sync waits kept their existing paths.

The trial used fresh host feedback from both routes with no warnings.
All seven translated libraries matched the control by hash. Both used
adaptive submissions. Values show `1acc1f97` → trial. The marker
column sums mapped read pre-waits across threads, including interrupted
portions. One call can yield multiple times.

| Route | Trial ran | Yields | Marker ms/frame | Replay ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Second | 36 | 0.842 → 0.894 | 20.009 → 20.511 | 37.108 → 37.346 | 37.539 → 35.951 |
| Forest | First | 31 | 0.812 → 0.887 | 20.015 → 20.371 | 37.031 → 36.983 | 38.188 → 38.279 |
| Room | First | 290 | 3.042 → 2.921 | 13.584 → 13.800 | 39.109 → 39.072 | 30.129 → 30.070 |
| Room | Second | 303 | 2.899 → 2.978 | 13.775 → 13.820 | 39.335 → 39.118 | 29.681 → 29.974 |

Both room comparisons lost FPS, and replay took longer in all four
pairs. We dropped the change. Every interval in the two probe runs
and eight comparison runs exceeded 16.667 ms. Both checkpoint hashes
matched. No measured window compiled programs from SPIR-V, skipped
GPU operations, submitted stale work, timed out on sync or double
dispatched.

### Zero accumulators in packed cooperative matrices

Of 125 cooperative matrix products in the captured compute shader, 92
started from zero in every live column. Supplying C as a constant kept
all 125 multiply-adds and result stores. Matrix loads fell from 326 to
234, barriers from 381 to 289 and ordinary stores from 3,162 to 2,874.
Both modules passed SPIR-V validation for Vulkan 1.3. The compiler uses
the source registers alone to make this decision.

A private switch toggled the change in one release executable with
254 control-flow mismatches against the host profile. The guest library
and all six translated bundles matched the control. We warmed the new
shader in the room, then ran the forest with the change first and the
room with the control first. GPU item timestamps include barriers around
the dispatch. Each row covers one dispatch per frame.

| Route | Frames | Control ms/frame | Constant C ms/frame | Control FPS with timing | Constant C FPS with timing |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 800 | 0.820 | 0.698 | 30.455 | 28.269 |
| Room | 1,600 | 0.860 | 0.704 | 35.780 | 35.733 |

With item timing off we reversed the order on both routes.

| Route | Control FPS | Constant C FPS | Control p95 ms | Constant C p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Forest | 35.487 | 35.476 | 38.442 | 38.923 |
| Room | 36.817 | 37.528 | 31.743 | 31.042 |

The measured matrix dispatch took 15–18% less GPU time. Forest
throughput was effectively unchanged without timestamps and one room
pair cannot establish a repeatable gain. All 4,800 gameplay intervals
missed the 16.67 ms budget. Both saves retained their hashes. The
timed and ordinary pairs had no skipped GPU operations, stale
submissions, sync timeouts or double dispatches. We kept the compiler
change and left the installed runner untouched.

### Reusing the right operand of packed cooperative matrices

The [matrix dispatch before GPU waits](#what-keeps-marker-waits-open)
repeatedly multiplied different A fragments by the same B. The
translator now retains the two most recently loaded B values within
one basic block. It checks the inner dimension, the ordered groups
of eight columns and the write version of every source word. It takes
this snapshot before writing D because the output can overwrite an
input. A hit uses the previous matrix value directly and skips staging
B in workgroup memory. This applies to the packed cooperative path
for any shader with matching inputs. Other matrix paths are unchanged.

The workgroup simulator compares all 32 lanes against forced reloads
with half and single precision accumulators. Tests cover alternating
groups, rewriting each word, swapping the columns, padding a single
group, switching between K=8 and K=16, and overwriting an input with
the product. Run the focused test with
`cargo test --frozen -p echora-shader --features sim --lib chained_packed`.

We validated 75 compute modules for each trial at room present 4,160
and the 78 from the [earlier capture](#caching-zero-page-table-entries)
with `spirv-val --target-env vulkan1.3`. Of 69 matching keys in each
comparison with the earlier capture, only the matrix program changed.
All three versions kept 125 multiply-adds, 125 matrix stores and
289 control barriers.

| B values retained | Matrix loads | Ordinary stores | SPIR-V bytes |
| ---: | ---: | ---: | ---: |
| 0 | 234 | 2,874 | 427,452 |
| 1 | 208 | 2,770 | 421,420 |
| 2 | 199 | 2,734 | 419,332 |

Each comparison used one executable and 100 items per submission.
Compiler feedback had 150 control-flow mismatches in the first build
and 170 in the second. Guest libraries and translated bundles matched.
The table shows exclusive GPU time for one matrix dispatch per frame
and all compute dispatches in ms/frame. The two-slot comparison also
captured modules in the room. The first forest control's timing file
ended at present 4,599 and contained all 800 matrix dispatches.

| Route | Slots | Matrix | All compute |
| --- | --- | ---: | ---: |
| Forest | 0 → 1 | 0.655 → 0.597 | 6.053 → 6.002 |
| Room | 0 → 1 | 0.705 → 0.663 | 6.149 → 6.152 |
| Forest | 1 → 2 | 0.586 → 0.576 | 6.036 → 5.903 |
| Room | 1 → 2 | 0.659 → 0.642 | 6.031 → 6.031 |

With GPU timing and capture off, we compared the original translation
directly with two slots in one executable (150 profile mismatches).
The rows show original → two slots.

| Route | Two slots ran | Draws | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: |
| Forest A | First | 1,099,599 → 1,111,420 | 36.819 → 35.019 | 36.586 → 40.090 |
| Room A | Second | 1,372,474 → 1,374,133 | 36.463 → 37.158 | 32.104 → 31.389 |
| Forest B | Second | 1,101,633 → 1,119,700 | 35.233 → 35.914 | 37.893 → 38.189 |
| Room B | First | 1,378,612 → 1,384,368 | 36.602 → 36.983 | 31.796 → 31.449 |

We kept two slots. Each additional slot reduced the measured matrix
time on both routes. Room FPS rose by 1.0–1.9% and p95 fell in both
orders. Forest FPS favored the second run and p95 rose with two slots
in both pairs. Only one title was tested. All 19,200 measured intervals
exceeded 16.667 ms. No measured window compiled programs from SPIR-V.
All runs finished without skipped GPU operations, stale submissions,
sync timeouts or double dispatches. Both save hashes matched.

### Writing SPIR-V results directly

A temporary Rust allocator probe counted allocations, zeroed allocations
and reallocations during queue replay. It sampled about one call in
1,024 for a stack trace. The forest averaged 10,236 calls per frame
and the room 4,904. The stack included `Function::value` in 3,165 of
8,109 forest samples and 546 of 7,784 room samples. These fractions
measure call frequency. They include bursts of translation even when
the driver can load the resulting programs from its binary cache.

The SPIR-V writer used to allocate a vector for the result type and
ID, grow it for the operands, then copy it into the instruction stream.
It now reserves the full instruction in the output and appends the
fixed fields and remaining operands separately.

A local optimized Rust harness replayed the instruction streams of
77 captured compute modules on CPU 4. It supplied the original result
IDs for 490,707 selected value instructions per batch and passed the
other instructions through the ordinary emitter. Both writers reproduced
every stream byte for byte. Across four runs per version in alternating
order, each with one check and eight timed batches, the median fell
from 13.586 to 3.614 ms per batch. This isolates instruction writing
and excludes decoding, driver compilation and execution.

A first version shared a helper across instructions, composite
constants and function variables. It took 3.849 ms per batch against
13.598 ms for the control. In paired gameplay runs against `88f2f8a2`
it lost 0.396 and 0.516 FPS in the room. Forest FPS changed by
−0.234 and +0.811. We narrowed the change to `Function::value` alone.

The narrower version used the same host profile, seven identical
translated libraries, adaptive submissions and warm shaders. Each
pair shows control → direct writer.

| Route | Writer ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Second | 36.863 → 36.421 | 36.883 → 38.365 | 20.393 → 20.702 |
| Forest | First | 37.131 → 37.207 | 37.454 → 37.683 | 20.125 → 20.097 |
| Room | First | 38.468 → 38.777 | 30.669 → 30.311 | 13.632 → 13.736 |
| Room | Second | 38.897 → 38.443 | 30.364 → 30.730 | 14.105 → 13.636 |

The writer saves translation work. Neither route showed a repeatable
FPS gain, and forest p95 increased in both pairs. All 9,600 intervals
exceeded 16.667 ms. Both checkpoint hashes matched. No GPU operations
were skipped, no submissions were stale, no sync timed out and no
thread was dispatched twice concurrently.

### Reusing eight columns of a packed matrix

One HMMA instruction consumes eight columns of B. The packed
cooperative path can combine two instructions into one 16-column
multiply. A later single instruction can use either half of that
cached B if the inner dimension, register numbers and write versions
match. The other eight columns contribute only to discarded results.
The translator places C in the selected half and reads D back from
the same half. Reusing D as C also requires the same column position.
A request for both halves still requires the entire ordered pair.

The simulator compared all 32 lanes against forced reloads with half
and single precision accumulators. Tests exercise both halves, zero
and nonzero C, matching and mismatched product positions, K=8 and
K=16, and individual register rewrites. One overwrite test keeps
the second B outside the first destination so an identity copy in the
reference cannot change which instructions pair. A second case checks
the result when the copy does change the pairing.

At room present 4,160 all 77 captured compute modules passed
`spirv-val --target-env vulkan1.3`. Comparing with 77 earlier modules
by key, only the matrix shader changed. It shrank from 419,332 to
417,244 bytes, with 199 → 190 matrix loads and 2,734 → 2,698 ordinary
stores. It retained 125 matrix multiply-adds, 125 matrix stores and
289 barriers. The private capture build reused host feedback with
control flow warnings. The measured builds applied the same feedback
without warnings and matched all six translated libraries and the
guest library by hash.

We used adaptive submissions and compared `91328911` → trial. With
`ECHORA_GPU_TIME=items`, the matrix dispatch ran once per interval.
Times are exclusive GPU ms/frame.

| Route | Trial ran | Matrix | All dispatches |
| --- | --- | ---: | ---: |
| Forest | First | 0.6469 → 0.6399 | 5.1727 → 5.2112 |
| Forest | Second | 0.6520 → 0.6263 | 5.1909 → 5.1367 |
| Room | Second | 0.6523 → 0.6386 | 5.0461 → 4.9977 |
| Room | First | 0.6525 → 0.6393 | 5.0331 → 4.9814 |

The dispatch took 7–26 µs less per frame. We then disabled item
timestamps. Separate executables showed longer CPU replay in all
four pairs despite the shorter GPU dispatch. To check for variation
from the host build, a private executable selected either translation
at shader compilation time.

| Executables | Route | Trial ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | --- | ---: | ---: | ---: |
| Separate | Forest | Second | 37.326 → 36.748 | 36.235 → 36.302 | 20.079 → 20.578 |
| Separate | Forest | First | 36.187 → 36.763 | 42.203 → 38.399 | 20.631 → 20.886 |
| Separate | Room | First | 39.100 → 38.597 | 30.394 → 30.642 | 13.538 → 13.801 |
| Separate | Room | Second | 38.785 → 39.028 | 30.435 → 30.265 | 13.430 → 14.048 |
| Same | Forest | Second | 36.870 → 37.101 | 38.328 → 37.283 | 20.333 → 20.397 |
| Same | Forest | First | 37.071 → 37.151 | 36.562 → 37.601 | 20.352 → 20.096 |
| Same | Room | First | 39.166 → 39.210 | 30.004 → 30.132 | 14.016 → 13.632 |
| Same | Room | Second | 39.262 → 39.166 | 29.910 → 29.867 | 13.895 → 14.015 |

We kept the translation because it removed loads and reduced the
matrix dispatch time in all four timed pairs. The CPU replay slowdown
did not repeat consistently in one executable. The gameplay results
do not establish a repeatable overall FPS gain. Only one title was
tested. All 28,800 measured intervals exceeded 16.667 ms. No run
reported skipped GPU operations, stale submissions, sync timeouts
or double dispatches. Both checkpoint hashes matched.

### Parallel slices with adaptive and fixed GPU batches

The [earlier slice comparison](#worker-scheduling-in-the-starting-room)
used a 200,000-instruction trial on a much slower build. We retested
on `457d8b8a` using 100,000 instructions, the existing upper limit for
checking timed waits when a deadline is pending. Service calls and
preemption requests can end either slice earlier. Every run used the
same runner and translated libraries. We varied only the slice and
submission settings between runs.

Each cell gives **50,000 / 100,000** in that order. The first-run
column identifies which slice ran first in the pair. Host returns
count only the scheduler's `host boundary` events per frame. Held
time covers all measured machine lock boundaries. Wait time sums
workers and can include simultaneous waits. Times are ms per frame.

| GPU batch | Route | First run | FPS | p95 | Host returns | Lock held | Combined wait |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Adaptive | Forest | 50k | 37.377 / 37.896 | 38.164 / 36.048 | 1392 / 840 | 5.591 / 5.295 | 6.829 / 6.380 |
| Adaptive | Room | 100k | 39.293 / 39.392 | 29.955 / 29.853 | 1215 / 767 | 5.640 / 5.398 | 7.625 / 7.137 |
| Adaptive | Forest | 100k | 37.349 / 37.590 | 35.807 / 35.542 | 1354 / 855 | 5.592 / 5.260 | 6.794 / 6.350 |
| Adaptive | Room | 50k | 39.544 / 40.026 | 30.038 / 29.767 | 1212 / 755 | 5.642 / 5.370 | 7.582 / 7.210 |
| 100 | Forest | 100k | 37.859 / 37.381 | 34.739 / 35.795 | 1347 / 876 | 5.484 / 5.243 | 6.708 / 6.293 |
| 100 | Room | 50k | 38.960 / 39.185 | 30.415 / 30.323 | 1245 / 782 | 5.578 / 5.420 | 7.418 / 7.210 |
| 100 | Forest | 50k | 36.584 / 37.468 | 40.982 / 35.109 | 1317 / 840 | 5.476 / 5.400 | 6.665 / 6.716 |
| 100 | Room | 100k | 39.175 / 39.269 | 30.329 / 30.432 | 1226 / 780 | 5.572 / 5.393 | 7.431 / 7.150 |

The longer slice reduced host returns by 35–40% and lock ownership by
0.076–0.332 ms/frame. With adaptive submissions, FPS and p95 improved
in all four pairs. With fixed batches the forest results reversed
between orders, and the room p95 changed by about 0.1 ms in either
direction. Thread 85 executed more instructions in every longer-slice
run. In the fixed-batch forest pair that slowed down, it went from
37.8 to 43.8 million instructions per frame and its guest execution
time rose from 15.88 to 17.00 ms/frame. That exceeded the reduction in
lock time. The default stays at 50,000.

Both checkpoint hashes matched. All 19,200 intervals exceeded 16.667 ms.
No run reported skipped GPU operations, stale submissions, sync timeouts
or double dispatches. These measurements cover one title on one host.

### Reusing a returning guest memory layout

A diagnostic build recorded the sizes of consecutive guest-to-file
mapping lists and the lengths of their matching prefixes and suffixes.
The final 1,728 forest changes alternated between 4,517 and 4,518
entries, with the same 3,937 before the change and 580 after it.
The room ended with 2,785 changes between 4,524 and 4,525 entries,
with 1,419 before and 3,105 after. Those counts suggested that the
same temporary pool kept returning. They cannot establish that the
returning file bytes are identical.

The shared index now retains one previous layout alongside the current
one. On a change, it compares every guest address, length, file and
offset in original lookup order before reusing a layout. This preserves
priority between aliases. Search hints stay with their own sorted
spans and buckets. Cached write results, including misses, are cleared
on every generation change even when a layout matches. The extra
storage is one mapping list, span vector, bucket table and 32 hints.
A workload with constantly changing layouts can pay for another
comparison without saving a sort.

The training build recorded these counts over the full processes,
including startup. Each row accounts for every refresh in that run.

| Route | Refreshes | Current layout | Previous layout | Rebuild |
| --- | ---: | ---: | ---: | ---: |
| Forest | 2,928 | 350 | 1,776 | 802 |
| Room | 3,798 | 1,015 | 1,942 | 841 |

The production runs used adaptive submission, the same checkpoints
and separate profile training for the baseline at `a5317c47` and the
trial. Replay and p95 frame times are in milliseconds per frame.

| Route | Ran first | Baseline FPS | Trial FPS | Baseline replay | Trial replay | Baseline p95 | Trial p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Baseline | 37.181 | 37.758 | 19.898 | 19.788 | 37.143 | 34.969 |
| Forest | Trial | 36.977 | 37.622 | 20.376 | 20.134 | 38.568 | 35.916 |
| Room | Trial | 38.758 | 39.342 | 13.530 | 13.433 | 30.599 | 30.462 |
| Room | Baseline | 39.089 | 39.036 | 13.994 | 13.393 | 30.019 | 30.675 |

Replay decreased in all four comparisons. Forest FPS and p95 improved
in both orders. Room FPS and p95 moved in both directions. All 9,600
intervals exceeded 16.667 ms. Both checkpoint hashes matched. No run
reported skipped GPU operations, stale submissions, sync timeouts or
double dispatches. Only one title supplied the gameplay measurements.

### Finding the last overlapping import during projection

For each nonempty page run, the replay worker searches the prefix
maximum of import ends to find the first possible overlap. This keeps
long imports visible even when a shorter nested import has ended.
The worker already visits each candidate to clip it to the run. Since
imports are sorted by start, that walk can stop as soon as a start is
at or beyond the exclusive end. This saves a second binary search per
run and requires no cache invalidation.

A pinned single-core test compared the projection function at
`b3cb1aba` with the same function after this change. Each cell is the
median of ten process medians, alternating order, in microseconds.
Each process timed 101 projections including cloning and sorting the
imports, with run hints built before timing. Both used optimized native
Rust builds. Each of 4,524 imports covered one 4 KiB page at four-page
intervals. Entry `i * spacing` referenced import `i` in order or
`(1973 * i) % 4524` in the shuffled case. Other entries were zero.

| Spacing in pages | Device order | Two searches | One search |
| ---: | --- | ---: | ---: |
| 1 | Ordered | 149.9 | 104.6 |
| 1 | Shuffled | 239.9 | 182.7 |
| 3,500 | Ordered | 193.7 | 143.7 |
| 3,500 | Shuffled | 294.2 | 229.2 |

The complete projected spans matched the previous implementation on
10,000 randomized tables with holes, overlaps and multiple files.
Projection runs on demand when the mapping needs rebuilding. These
savings apply only to that work.

Both production builds used adaptive submission and separate training
on the same routes. Each pair below lists the baseline first in the
columns, regardless of execution order.

| Route | Ran first | Baseline FPS | Trial FPS | Baseline replay ms/frame | Trial replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Baseline | 37.032 | 37.392 | 20.470 | 20.073 |
| Forest | Trial | 35.758 | 37.061 | 20.887 | 20.188 |
| Room | Trial | 39.103 | 38.986 | 13.830 | 13.465 |
| Room | Baseline | 39.293 | 39.476 | 13.876 | 13.693 |

Replay time fell in all four pairs. Forest FPS rose in both pairs,
though the slower baseline also had more submissions per frame.
Room FPS moved in both directions. All 9,600 intervals exceeded
16.667 ms. Both checkpoint hashes matched and no run reported skipped
GPU operations, stale submissions, sync timeouts or double dispatches.
The search is shared across titles. Only one game supplied these runs.

### Padding packed matrix rows

In the packed cooperative path, each group of four lanes stages four
adjacent words. With eight words per line, the eight groups start at
offsets 0, 8, 16 and 24 modulo 32 words, repeated twice. At twelve
words the starts are 0, 12, 24, 4, 16, 28, 8 and 20. Together the
writes cover all 32 offsets. This applies to rows of A, columns of B
and rows of half-precision C and D. The float accumulator layout stays
the same. For a single HMMA, lanes zero the unused B columns using the
two four-word groups in each padded line.

The [translator](development.md#checking-packed-matrix-scratch-space)
chooses twelve words only when the guest shared array and matrix
scratch together fit within a 16 KiB budget. Each 32-lane subgroup
needs 2,304 bytes for three padded tiles and another 1,024 bytes if
any HMMA uses a float accumulator. Beyond this budget the translator
keeps the original eight-word stride. The budget limits when padding
is added. It does not cap the guest allocation. The measured shader
uses 6,688 guest bytes and four subgroups, totaling 15,904 bytes with
padding. No title, shader identifier or address selects the change.

We first tried dropping the barrier before writing a nonzero C when
no product was reused. Barriers fell from 289 to 256. The dispatch
saved 1.2 and 1.3 µs in the room and cost another 1.5 and 2.0 µs in
the forest. We retained the original barriers for the stride tests.

With GPU item timestamps enabled we switched layouts in one private
executable and reversed the order for pair 2. This probe used adaptive
submissions and reused host feedback with 127 control flow mismatches.
The table gives exclusive GPU ms/frame, compact → padded. The matrix
dispatch ran once per interval.

| Route and pair | Matrix | All dispatches |
| --- | ---: | ---: |
| Forest 1 | 0.6337 → 0.4870 | 5.1258 → 5.1409 |
| Forest 2 | 0.6318 → 0.4924 | 5.1101 → 4.9623 |
| Room 1 | 0.6348 → 0.5006 | 4.9168 → 4.8634 |
| Room 2 | 0.6407 → 0.4972 | 4.9620 → 4.7527 |

The final budget check produced the same matrix module byte for byte
and measured 0.5027 ms in another room run. All 78 control and 75
budgeted compute modules captured at present 4,160 passed Vulkan 1.3
validation. Only the matrix module changed among the 75 matching keys.
It retained 190 cooperative loads, 125 multiply-adds, 125 cooperative
stores and 289 barriers. Both strides matched the unpacked reference
across 64 simulated lanes for half and float accumulators.

With timestamps off we compared the separately trained release against
fc6ee43a, then switched layouts in a single executable with the new
profile. Neither build reported profile mismatches. Pair 2 reverses
each order. Replay measures CPU work in ms/frame.

| Build | Route and pair | FPS | p95 frame ms | Replay |
| --- | --- | ---: | ---: | ---: |
| Separate | Forest 1 | 37.168 → 36.744 | 37.026 → 37.578 | 20.099 → 20.381 |
| Separate | Forest 2 | 37.332 → 37.289 | 35.326 → 36.477 | 20.011 → 20.379 |
| Separate | Room 1 | 38.986 → 39.286 | 30.118 → 29.948 | 13.405 → 13.727 |
| Separate | Room 2 | 39.169 → 38.934 | 30.060 → 29.883 | 13.602 → 13.528 |
| Same | Forest 1 | 36.371 → 37.417 | 39.209 → 35.563 | 20.815 → 20.012 |
| Same | Forest 2 | 36.688 → 34.795 | 39.453 → 52.568 | 20.424 → 20.987 |
| Same | Room 1 | 39.014 → 39.350 | 30.044 → 29.831 | 13.734 → 13.875 |
| Same | Room 2 | 39.595 → 40.072 | 29.310 → 29.590 | 13.716 → 13.338 |

In the second same-build forest pair the first 100 intervals fell
from 25.117 to 18.934 FPS. The next 700 rose from 39.273 to 39.525.
We kept padding for the repeatable 134–147 µs reduction per dispatch.
Overall FPS varied, and the two separate forest comparisons lost
throughput. The results cover one game on one Radeon.

Of 19,200 intervals without item timing, only the room interval ending
at present 4,176 in the first same-build padded run met the budget
(16.618 ms). The seven guest and translated library hashes and both
checkpoint hashes matched. No comparison compiled a program from
SPIR-V, skipped GPU work, submitted stale commands, timed out on sync
or double-dispatched a guest thread. The installed runner stayed unchanged.

### Pairing matrix operations across one instruction

The [packed matrix path](#reusing-eight-columns-of-a-packed-matrix)
normally pairs adjacent HMMA instructions with the same A. A private
trial also paired across one independent move or arithmetic instruction
in the same basic block. Both HMMAs had to be unconditional, use the
same dimensions and accumulator type and pass the existing dependency
checks. The middle instruction could neither write any input of the
second HMMA nor read or write its destination.

The simulator checked the result on all 32 lanes with half and single
precision accumulators. A copy of an unrelated register allowed pairing.
Rewriting each word of the second operation's inputs or destination in
turn prevented it, as did reading the destination. We used two copies
in a separate K=8 test to keep its multiplies unpaired while checking
B reuse. All 212 active shader tests passed.

All 75 compute modules captured at room present 4,160 passed Vulkan
1.3 validation. Only the matrix shader differed among the 75 matching
keys from the previous capture. It shrank from 417,244 to 416,020 bytes.
Matrix multiply-adds and matrix stores each fell from 125 to 122,
matrix loads from 190 to 187, ordinary stores from 2,698 to 2,686 and
barriers from 289 to 283.

We timed both translations in one executable with adaptive submissions
and GPU item timestamps. The host profile applied without warnings and
the seven translated libraries matched by hash. The matrix program ran
once per interval. Each column shows exclusive GPU ms/frame for adjacent
pairing → pairing across one instruction.

| Route | Trial ran | Matrix | All dispatches | All items |
| --- | --- | ---: | ---: | ---: |
| Forest | Second | 0.6013 → 0.6136 | 5.0234 → 5.0767 | 16.2607 → 16.6124 |
| Forest | First | 0.6307 → 0.6190 | 5.0935 → 5.1284 | 16.5145 → 16.5449 |
| Room | First | 0.6416 → 0.6320 | 4.9807 → 5.0003 | 14.1904 → 14.2968 |
| Room | Second | 0.6380 → 0.6406 | 4.9455 → 4.9494 | 14.1242 → 14.1499 |

The matrix time moved in both directions. Total compute time increased
in all four pairs, so we dropped the change before ordinary FPS tests.
For comparison, the two [shuffle-heavy programs](#selecting-the-result-of-a-predicated-floating-point-add)
together used 0.575–0.577 ms/frame in the forest controls and
0.668–0.673 in the room controls. Exclusive timings include delays
from earlier work. They do not measure the savings possible from a
particular instruction.

All 9,600 timed intervals exceeded 16.667 ms. No window compiled
programs from SPIR-V, skipped GPU operations, submitted stale commands,
timed out on sync or double dispatched. Both checkpoint hashes matched.

### Caching zero page table entries

The [marker trace](#what-keeps-marker-waits-open) highlighted a
compute shader that performs 73 global accesses. For 69 of those
accesses, the translator generated a branch to update a last-page
cache only when the device address was nonzero. The table stays
fixed throughout the invocation. We can cache the page and result
after the lookup, including a zero result, without that branch.
The table read still requires a valid index and a bound table.
The data access still requires a nonzero device address, natural
alignment and any applicable predicate.

The shader went from 215 to 146 conditional branches and from
150,092 to 145,124 bytes. All 78 compute modules captured during
one room frame passed Vulkan 1.3 validation. Of the 77 modules with
a matching key in the earlier capture, 51 changed, saving 164,736
bytes in total. Simulator tests cover repeated misses inside and
outside the table, returning to a valid page and dropping stores
on cached zero entries. The simulator now labels the diagnostic
as failed lookups because a cached zero avoids another entry read.

A private switch selected either translation in the same executable.
Compiler feedback produced 198 control-flow mismatch warnings. The
six translated bundles and guest library matched the previous build.
We used 100 items per submission. With per-item GPU timestamps, the
first trial runs compiled 62 programs during the forest window and
five during the room window. We repeated both. The repeats compiled
one program in the forest (84 ms) and none in the room. Both controls
had zero compilations. Times below use exclusive GPU intervals in
ms/frame. Each pair shows control → repeat.

| Route | Highlighted dispatch | All compute dispatches | All items |
| --- | ---: | ---: | ---: |
| Forest | 0.774 → 0.773 | 6.192 → 6.084 | 17.781 → 17.588 |
| Room | 0.870 → 0.867 | 6.192 → 6.094 | 15.371 → 15.277 |

The highlighted dispatch barely changed. The larger difference
came from other programs. One looping shader took 0.482 ms/frame
on the first room trial and 0.183 ms/frame on repeat, against
0.197 ms/frame in the control. The first trial alone would have
suggested a substantial regression.

With timestamps off, the first forest trial went first and the
second went last. The trials compiled one program each in 173 ms
and 9 ms respectively. Both controls and both room runs used
cached programs throughout the measured windows.

| Route | Control FPS | Cached zero FPS | Control p95 ms | Cached zero p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Forest A | 35.284 | 34.438 | 37.818 | 40.301 |
| Forest B | 34.965 | 34.837 | 40.392 | 38.733 |
| Room | 36.865 | 37.149 | 31.799 | 31.440 |

The smaller shaders and lower aggregate compute time justified
keeping the shared translator change. The two forest comparisons
lost FPS and the room gained slightly. These runs establish no
overall frame rate gain. The installed runner stayed unchanged.

Across the capture run, six timestamp runs and six ordinary runs,
all 15,200 intervals exceeded 16.667 ms. Neither checkpoint changed.
No run skipped GPU work, submitted stale lists, timed out on a sync
or recorded a double dispatch.

### Direct page lookups for floating-point atomic additions

Two compute programs in the [page cache experiment](#caching-zero-page-table-entries)
perform four and one global FP32 atomic additions respectively. We tried
bypassing the last-page cache in straight-line code. In the warmed
comparison, exclusive compute time fell from 5.982 to 5.139 ms/frame in
the forest and from 6.079 to 5.125 in the room. Those two programs
accounted for nearly all the savings. A matrix dispatch got slower by
0.039 and 0.021 ms/frame respectively. The initial trials compiled
62 forest and ten room programs. Even the forest repeat compiled three.

The narrower change uses a direct page table lookup just for global
FP32 atomic adds, including operations that discard the old value.
It leaves the last page available to surrounding loads. This removes
a dependency on the preceding lookup. We have not established why the
driver executes these particular additions faster. No game, shader
identifier or GPU model selects this path.

We timed both paths in one private executable on RADV with a limit
of 100 items per submission. Both used the same translated libraries
and host profile. Each program below ran once per frame. No program
compiled from SPIR-V in these four measured windows. Values are
exclusive GPU ms/frame, control → direct lookup.

| Route | Four adds | One add | All compute | All items |
| --- | ---: | ---: | ---: | ---: |
| Forest 3800–4600 | 0.774 → 0.057 | 0.199 → 0.018 | 6.005 → 5.230 | 17.318 → 16.955 |
| Room 4000–5600 | 0.868 → 0.064 | 0.224 → 0.020 | 6.089 → 5.073 | 15.328 → 14.351 |

All 77 modules captured in a room frame passed Vulkan 1.3 validation.
Of 75 with keys matching the earlier capture, five changed, saving
4,376 bytes. The broad experiment changed 48. The five retained all
22 atomic additions, their scope and memory semantics, and the same
sequence of physical pointer types and aligned accesses. The simulator
checks 32 lanes' returned values, sums, neighboring bytes, misalignment,
unmapped and out-of-range pages, and cache reuse across the additions.

Two private Radeon tests used 96 workgroups per dispatch, alternating
between two pages on a resident buffer and on a shared file. Both
matched the expected sums and every surrounding byte.

With GPU timestamps off, we reversed each pair for the second pass.
The first forest run used direct lookup and the first room run used
the control. All eight runs used cached programs throughout the window.

| Route | Control FPS | Direct FPS | Control p95 ms | Direct p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Forest A | 35.575 | 35.945 | 37.602 | 41.098 |
| Forest B | 36.259 | 35.318 | 36.764 | 43.900 |
| Room A | 36.868 | 38.266 | 31.487 | 31.469 |
| Room B | 36.666 | 38.312 | 31.885 | 30.670 |

In the room, combined waits for mapped read markers and submissions
fell from 5.509 to 3.992 and from 5.551 to 4.137 ms/frame. These
waits can overlap other work. Both room pairs gained FPS. The forest
had mixed averages and worse p95 in both pairs. Its replay worker
still took 21.110 and 21.479 ms/frame with direct lookup. We kept the
shared shader change for the lower compute cost on both routes and
the repeatable room gain. The installed runner stayed unchanged.

Across six broad trials, four narrow timing runs and eight ordinary
runs, all 21,600 intervals exceeded 16.667 ms. Both checkpoint hashes
passed. No runs recorded skipped GPU operations, stale submissions,
sync timeouts or double dispatches.

### Selecting the result of a predicated floating-point add

Two compute programs using subgroup shuffles branch repeatedly around
one FP32 addition. We tried executing register and immediate additions
unconditionally and selecting the sum's bits or the old destination
using the guest predicate. The trial kept the original path for constant
buffer reads, directed rounding, saturation, denormal emulation and
register tracing. The additions retained the no-contraction decoration.

All 77 compute modules captured at room present 4,160 passed Vulkan 1.3
validation. Compared with the [float atomic build](#direct-page-lookups-for-floating-point-atomic-additions),
20 changed and lost 886 conditional branches and 39,128 bytes in total.
The 16×16 and 32×32 workgroups lost 20 and 60 branches respectively.

We used one executable with 100 items per submission and timed GPU
items individually. The first trial compiled 63 programs in 6.149 s
in the forest and 11 in 1.216 s in the room. The forest repeat compiled
three in 382 ms. The room repeat and both controls compiled none.
Values below are exclusive GPU ms/frame, control → repeat. The changed
column sums dispatches with the 20 matching keys on each route.

| Route | 16×16 | 32×32 | Changed | All compute |
| --- | ---: | ---: | ---: | ---: |
| Forest | 0.2974 → 0.2965 | 0.2849 → 0.2840 | 2.4134 → 2.4146 | 5.1441 → 5.1420 |
| Room | 0.3749 → 0.3770 | 0.3108 → 0.3129 | 2.4795 → 2.4828 | 5.0618 → 5.0812 |

The smaller modules did not reduce aggregate time for those programs.
We dropped the trial.

### Checking direct lookups for integer atomics

We separately tried extending direct address lookup to every global
atomic. Nine of 77 compute modules at the same room present changed,
saving 9,756 bytes. All passed Vulkan 1.3 validation. The sequence
of atomic instructions, physical pointer types and aligned accesses
matched after removing numeric SPIR-V identifiers. No shader compiled
from SPIR-V in the four measured windows.

| Route | Nine changed programs, ms/frame | All compute, ms/frame |
| --- | ---: | ---: |
| Forest | 0.8293 → 0.8165 | 5.1848 → 5.1599 |
| Room | 0.8313 → 0.8342 | 5.0528 → 5.0289 |

Each changed program ran equally often on the two paths within each
route. The small difference reversed in the room. We kept the direct
lookup exception limited to global FP32 additions.

Both shader experiments used matching translated libraries. Each
host build had 171 control-flow mismatches with reused feedback.
Across the ten instrumented runs all 12,000 intervals exceeded
16.667 ms. Neither save changed. No run skipped GPU operations,
submitted stale work, timed out on a sync or recorded a double dispatch.

### Direct forward jumps in split windows

[Forward dispatch](codegen-speed.md#forward-dispatch-opt-in) on the 36
foreground regions produced 64,903 direct paths across 72,889 arms in
2,294 windows. The prototype increased the six text sections from
2,519,756,255 to 2,520,451,503 bytes. The layout retained 5,931 of
5,932 ordered symbols. Both builds used direct register access in
calling windows and the [earlier writer wait](#waiting-for-the-last-writer-of-the-mapped-bytes).

| Route in run order | Dispatch | FPS | p95 ms | Foreground guest instructions/µs |
| --- | --- | ---: | ---: | ---: |
| Forest | Forward | 28.766 | 45.743 | 191.73 |
| Forest | Original | 28.126 | 48.523 | 186.63 |
| Room | Original | 27.100 | 40.317 | 178.18 |
| Room | Forward | 27.408 | 40.159 | 179.03 |

The initial prototype reached 28.730 and 27.581 FPS before the paired
runs above. The compiler's output matched the prototype in all 36
regions after removing whitespace and an unreachable-code lint
annotation. The build reused the previous host profile. LLVM reported
control-flow mismatches in the runtime, so the profile only applies to
the functions that still match.

The compiler build repeated at 28.364 FPS in the forest (48.755 ms
p95) and 27.069 in the room (41.268 ms p95). The forest improved to
30.117 FPS after the first 100 intervals. The room result was below
the paired runs for both builds.

### Refreshing the host profile after forward dispatch

We collected [host profiles](codegen-speed.md#profile-guided-host-builds)
on both routes, excluding those two runs from the timings. The compiler
reported no profile mismatch on this build. All seven guest libraries
were byte-identical across the comparison.

| Route in run order | Host profile | FPS | p95 ms | µs/draw | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Refreshed | 29.360 | 43.755 | 9.258 | 23.006 |
| Forest | Previous | 29.337 | 43.169 | 9.674 | 23.941 |
| Room | Previous | 27.534 | 40.416 | 9.777 | 16.001 |
| Room | Refreshed | 27.945 | 39.580 | 9.185 | 15.138 |

The lower replay time coincided with little change in forest FPS.
The installed runner
(`03ce0783e72ff44eac3d9d10d6c60fab683db4e8f9456a66ce22e5b415047936`)
repeated at 28.651 FPS in the forest (49.469 ms p95) and 27.834 FPS
in the room (39.746 ms p95). Forest presents 3,900–4,600 averaged
30.512 FPS. The full windows still missed 16.67 ms on all 2,400
intervals. Replay checks passed and both checkpoint checksums matched.

### Loop edges in forward dispatch

A prototype extended [forward dispatch](#direct-forward-jumps-in-split-windows)
in the same 36 regions with labelled loops. A backward jump set a flag
for its target and continued to the enclosing loop. The flag let it
bypass dispatch on the next iteration. A jump back to the same arm
could instead repeat the arm directly. The original block charges and
boundary checks stayed in place. This covered 8,203 loop heads in
1,871 windows. The six text sections shrank by 819,008 bytes.

Forest and room averages were 29.129 and 27.980 FPS. Foreground guest
throughput was 190.02 and 181.42 instructions/µs, against 191.60 and
181.52 in the preceding installed runs. The averages varied within
the range of earlier trials and CPU throughput did not improve. We
left the loop changes out.

### Selecting regions from both gameplay routes

We collected a fresh host profile of each route on the installed
[36-region build](#refreshing-the-host-profile-after-forward-dispatch).
For each route, we computed each region's share of translated samples
on threads 1 and 62–72 and its share on threads 1 and 67 alone. The
latter two share a guest core. We added those four fractions with equal
weight, kept the original 36 regions and added the highest-scoring
remaining regions. The profiles were excluded from FPS comparisons.

| Selected regions | Forest foreground | Forest 1 and 67 | Room foreground | Room 1 and 67 |
| ---: | ---: | ---: | ---: | ---: |
| 36 | 42.6% | 39.3% | 41.1% | 40.7% |
| 140 | 83.0% | 81.8% | 83.4% | 82.8% |
| 250 | 95.7% | 95.8% | 95.7% | 95.2% |

We used `direct-call-regs,forward-dispatch` on all selected regions.
At 140 regions, 103 new sources changed, adding 184,526 direct paths
in 6,408 windows. The six text sections shrank from 2,520,451,503 to
2,469,642,447 bytes. We retained 5,930 of the original 5,932 ordered
functions, with the same host profile as the 36-region build.

| Route in run order | Regions | FPS | Median ms | p95 ms | Foreground instructions/µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 140 | 30.491 | 30.976 | 45.418 | 204.16 |
| Forest | 36 | 28.928 | 33.456 | 43.751 | 189.11 |
| Room | 36 | 27.735 | 35.843 | 39.802 | 183.23 |
| Room | 140 | 28.716 | 34.799 | 38.318 | 186.05 |

The forest comparison included stalls of 168.749 ms with 140 regions
and 340.926 ms with 36. The first trial with 140 regions reached
30.336 FPS in the forest and 28.313 in the room. After installation,
the runner (`2e6063758dda4a3544337a665cfa71a2147f8874c4819fec4f832efcc0becedd`)
repeated at 30.744 and 28.618 FPS with p95 times of 43.639 and
38.247 ms. Both routes passed the replay checks. All 2,400 intervals
exceeded 16.67 ms and the checkpoint checksums matched.

### Extending forward dispatch to 250 regions

The next 110 regions reduced the six text sections to 2,407,667,727
bytes with the same profile and 5,930 ordered functions. The initial
trial reached 30.594 FPS in the forest and 28.844 in the room. Its
forest average trailed the installed 140-region result despite a
lower median of 30.679 ms. We repeated both builds in opposite order
on the two routes.

| Route in run order | Regions | FPS | Median ms | p95 ms | Foreground instructions/µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 250 | 31.419 | 30.349 | 41.383 | 208.83 |
| Forest | 140 | 30.897 | 31.099 | 42.207 | 204.81 |
| Room | 140 | 28.523 | 34.841 | 38.822 | 187.01 |
| Room | 250 | 28.890 | 34.502 | 38.393 | 193.34 |

The 250-region build improved foreground throughput in both trials
and both routes. In the paired forest run the first 100 intervals
averaged 23.306 FPS versus 23.240. The remaining 700 averaged 33.063
versus 32.423. All four runs passed the replay checks.

We installed the 250-region runner
(`f0b1dcc78a0e2b27b55c2fdbd2477d2878230981897449754c7d330943f6aa6c`)
and repeated both routes using checkpoint copies.

| Route | FPS | Median ms | p95 ms | Replay ms/frame | Within 16.67 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 31.061 | 30.773 | 43.133 | 23.139 | 0/800 |
| Room | 28.999 | 34.378 | 38.129 | 14.940 | 0/1,600 |

Neither run skipped GPU operations, submitted stale work or timed out
on sync. The checkpoint checksums matched. Replay alone still exceeds
the forest budget. In the room replay fits within that budget, but
the median frame still takes over twice the available time.

### Prefetching called lists and storing single draws inline

In a profile from the 36-region runner, 10.86% of 5,376 forest replay
thread samples fell in queue execution. Samples clustered around loads
of command names, nested handles, registry entries and list reference
counts. We tested two changes separately on the [250-region build](#extending-forward-dispatch-to-250-regions).

* On x86-64 we prefetched the name and integer arguments of the first
  command in a called list and of the command three positions ahead.
* A separate build stored one command inline in the recording and
  published list. The second push reserved space for four commands.
  The new dependency changed the runtime's symbol names. We updated
  the crate identifiers in a copy of the host profile, keeping the
  same counts. LLVM reported 119 control flow mismatches, including
  queue execution. This comparison measures the resulting build and
  cannot isolate the cost of storage alone.

| Route | Build | FPS | Median ms | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Installed | 31.061 | 30.773 | 43.133 | 23.139 |
| Forest | Prefetch | 31.065 | 30.941 | 41.479 | 22.816 |
| Forest | Inline | 30.776 | 31.190 | 42.474 | 23.728 |
| Room | Installed | 28.999 | 34.378 | 38.129 | 14.940 |
| Room | Prefetch | 28.739 | 34.554 | 39.586 | 15.712 |
| Room | Inline | 28.927 | 34.189 | 39.280 | 15.952 |

Both trials passed 95 NVN tests with nine ignored. All four gameplay
runs passed the replay checks and missed every 60 Hz interval. The
checkpoint hashes matched. Neither trial improved average FPS on
both routes, so we removed both changes.

### Placing foreground functions by sample density

We collected new profiles on the installed 250-region runner. We
retained the previous order files' 5,930 bundle symbols and added
functions with at least two samples across the two routes. We divided
weighted sample counts by estimated function size plus 256 bytes to
limit the preference for very small functions. Threads 1 and 67 had
twice the weight of the other foreground threads, which in turn had
eight times the weight of other guest threads. We halved room weights
because its measured window has twice as many intervals.

All 6,406 named functions were present after relinking. The runner
hash stayed the same. Using the new symbol positions and each sample's
offset within its original function, we counted how many sampled
instructions would fall near the start of the six code segments.

| Sample group | Total | First 2 MiB per library before | After | First 8 MiB before | After |
| --- | ---: | ---: | ---: | ---: | ---: |
| Threads 1 and 67 | 8,100 | 2,550 | 3,342 | 4,581 | 5,473 |
| Foreground including 1 and 67 | 37,084 | 12,442 | 15,306 | 22,315 | 25,216 |
| Other guest threads | 28,709 | 23,806 | 19,307 | 26,455 | 22,450 |

In unprofiled runs, forest throughput rose from 207.99 to 208.82
foreground instructions/µs and room throughput fell from 192.46 to
189.81. Average FPS changed from 31.061 to 31.149 in the forest and
from 28.999 to 28.912 in the room. The new layout used 196 and 200
MiB of huge pages respectively. Neither run skipped GPU work, submitted
stale lists or timed out on sync. All 2,400 intervals missed the frame
budget and both checkpoint hashes matched. We retained the installed
layout because the improved placement did not consistently improve
throughput.

### Native aligned atomic additions and swaps

On the [250-region build](#extending-forward-dispatch-to-250-regions),
the shared guest library accounted for 8.54% of forest foreground
samples and 9.59% in the room. Atomic addition accounted for 0.72%
and 0.67% respectively, with the compare-and-swap helper taking
another 0.65% and 0.69% across all callers. Disassembly showed an
integer divide for alignment and a load followed by compare-and-swap
for an aligned addition.

The live guest view now checks alignment with a mask after validating
the element width. Aligned additions and swaps use the corresponding
host atomic operations at the original width and memory order. An
unaligned access within a 16-byte block keeps the 128-bit fallback.
Crossing that boundary still traps. The new test covers every fitting
byte offset for all four widths and all four ordering combinations,
checking returned values, wraparound, truncation and adjacent bytes.
The native instruction and memory-fault tests also passed.

An optimized local harness used 32-bit operands, passing the width
and address through `black_box` at each call. Each process reported
the median of nine batches of 200,000 calls on CPU 4. These are the
medians of 12 alternating pairs after two warm-up pairs. The address
was fixed within each batch. Add, swap and CAS used acquire-release.

| Operation | Before ns | After ns | Faster pairs |
| --- | ---: | ---: | ---: |
| Aligned add | 9.47 | 4.96 | 12 |
| Aligned swap | 9.85 | 4.59 | 12 |
| Aligned CAS | 7.12 | 6.88 | 12 |
| Aligned acquire load | 3.31 | 3.38 | 4 |
| Add at offset one | 15.02 | 14.17 | 12 |
| Swap at offset one | 15.89 | 15.45 | 12 |

We rebuilt the shared guest library with the runner's dependency
features and checked that its 377 exported symbol names and symbol classes
matched. The translated libraries and runner stayed fixed. The initial
forest trial ran at 30.846 FPS. The room reached 29.140 FPS but issued
1,633,310 draws and compiled three shaders in 425 ms. We repeated
the comparison with warm caches in the following order.

| Route | Library | FPS | Median ms | p95 ms | Draws | Foreground instructions/µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Native | 31.186 | 30.815 | 41.674 | 1,098,238 | 209.32 |
| Forest | Previous | 31.033 | 30.680 | 42.977 | 1,102,366 | 208.23 |
| Room | Previous | 28.874 | 34.563 | 38.132 | 1,373,104 | 188.94 |
| Room | Native | 29.000 | 34.361 | 37.930 | 1,371,829 | 191.08 |

The paired differences were small. The forest median was slightly
slower with native operations. We kept the change for the repeatable
local improvement and the higher foreground throughput in both pairs.
After installing the shared library
(`5eba467501613accac1b285c14b4f67943fc5284734b15b7bf53fc86084794a1`),
the routes reached 31.097 and 29.119 FPS. Median intervals were
30.538 and 34.282 ms. Replay averaged 23.475 and 15.205 ms per frame.
The paired and verification runs had zero SPIR-V compilations, skipped
GPU operations, stale submissions or sync timeouts. All 2,400 installed
intervals exceeded 16.67 ms. Both checkpoint checksums matched.

### Profile feedback on foreground guest code

The [eleven-region trial](#feedback-on-selected-guest-regions) covered
only 12.92% of foreground region samples in the forest and 12.99% in
the room. To focus on the threads doing frame work, we ranked regions
by adding four sample fractions. Each route contributed one fraction
for threads 1 and 62–72 together and one for threads 1 and 67 together.
The top 48 covered 55.88% and 56.26% of the foreground samples and
54.48% and 54.24% of the samples for threads 1 and 67.

We kept the host profile and the 250-region dispatch selection fixed.
For the 48 regions we appended `-Copt-level=3` and
`-Cprofile-generate` to rustc, also passing the latter flag at link
time for the five affected libraries. One run per route yielded five
raw profiles with 3,125 functions in total. We merged them with the
toolchain's `llvm-profdata`, replaced generation with `-Cprofile-use`
and checked that the final libraries had no profile counter sections.
The host runner's machine code matched the previous build.

The first run gave 32.934 FPS in the forest and 31.480 in the room.
After refreshing the symbol lists and byte counts, we ran the trial
first in the forest and second in the room.

| Route | Build | FPS | p95 ms | Foreground instructions/µs | GPU replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Previous | 30.906 | 45.506 | 209.02 | 23.410 |
| Forest | 48 regions | 32.570 | 40.841 | 225.15 | 23.492 |
| Room | Previous | 28.872 | 38.237 | 190.78 | 15.163 |
| Room | 48 regions | 31.685 | 36.675 | 226.53 | 15.111 |

Foreground instruction counts differed by less than 0.3% within each
pair. Both routes improved, though all 2,400 trial intervals exceeded
16.67 ms. No GPU operations were skipped and there were no stale
submissions or sync timeouts. We kept the optimized local cache.
The profiles are local build inputs and a normal clean build does
not reproduce this tuning.

### Extending foreground profile feedback to 120 regions

We retained the first 48 optimized regions and repeated the procedure
for the next 72 in the same ranking. They added 4,680 profiled
functions across all six libraries. The combined selection covered
80.91% of forest and 81.14% of room foreground samples.

| Route | Regions | FPS | p95 ms | Foreground instructions/µs | GPU replay ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 48 | 32.744 | 42.188 | 224.36 | 23.418 |
| Forest | 120 | 33.635 | 38.641 | 235.49 | 23.016 |
| Room | 48 | 31.022 | 36.622 | 216.29 | 14.672 |
| Room | 120 | 34.203 | 34.650 | 254.19 | 14.990 |

Thread 67 guest execution fell from 6.844 to 6.096 ms per forest
frame and from 7.066 to 6.263 ms in the room. The forest trial had a
177.854 ms interval at present 3,895. Repeating after installation gave
a maximum of 79.034 ms at 3,892 and a mean of 33.668 FPS for the full
window. The room repeated at 33.644 FPS. All 2,400 intervals still
missed the budget, with no skipped GPU operations, stale submissions
or sync timeouts. Both checkpoint manifests passed verification.

### Extending foreground profile feedback to 200 regions

The next 80 regions added 5,189 profiled functions. Together the 200
regions covered 92.05% and 92.10% of foreground samples. The combined
size of the functions in the six library order files fell from
182,582,303 to 178,917,303 bytes.

| Route | Regions | FPS | p95 ms | Foreground instructions/µs | GPU replay ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 120 | 33.952 | 39.502 | 236.21 | 22.601 |
| Forest | 200 | 33.947 | 39.741 | 239.17 | 22.674 |
| Room | 120 | 33.583 | 35.278 | 247.90 | 14.867 |
| Room | 200 | 35.396 | 33.700 | 270.72 | 15.028 |

The forest was essentially unchanged. The room gained 5.4% and spent
4.649 s waiting for memory pools, down from 5.587 s. The installed
build repeated at 33.505 FPS in the forest (35.745 after present
3,900) and 35.590 in the room. GPU replay took 22.600 and 14.860
ms/frame respectively. There were no skipped GPU operations, stale
submissions or sync timeouts. Every interval still exceeded 16.67 ms.

### Draw costs with 200 profiled regions

The [200-region build](#extending-foreground-profile-feedback-to-200-regions)
used [separate compiler profiles for three batches](codegen-speed.md#profiling-translated-regions).
On the installed build, the full forest window spent 12.821 of its
22.600 ms/frame of replay in draws. The first 100 intervals averaged
23.288 FPS. The following 700 averaged 35.745 FPS.

Separate runs with `ECHORA_GPU_TIME=1` gave the following breakdown in
ms/frame. Texture source resolution is included in texture binding,
which is included in all bindings. Replay includes the renderer and
bindings. Instrumentation adds overhead.

| Route | Replay | Renderer | All bindings | Texture binding | Texture sources |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 24.330 | 5.299 | 5.485 | 3.986 | 2.444 |
| Room | 16.081 | 3.083 | 3.366 | 2.563 | 1.684 |

We also tried compiling the runtime as one code generation unit
instead of 16. The previous host profile gave 335 compiler warnings.
Training again on both routes eliminated the warnings. Without timing
instrumentation the trial reached 34.052 FPS in the forest and 35.428
in the room, with 22.392 and 14.707 ms/frame of replay respectively.
The small changes in opposite directions did not justify switching
the installed runner.

### Looking up initialized NVN objects by address

We tried replacing the ordered object table with the same hash map
used for cached bindings. Device fallback still chose the lowest
address. Serialization and diagnostic dumps sorted objects explicitly.
The runtime suite passed 637 tests with 24 ignored. We collected new
host profiles on both routes to account for the changed code.

| Route | Object table | Draws | µs/draw | Replay ms/frame | FPS |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Hash map | 1,100,187 | 9.298 | 22.453 | 34.003 |
| Forest | Tree | 1,136,819 | 9.239 | 22.859 | 33.231 |
| Room | Tree | 1,374,074 | 8.960 | 14.657 | 35.105 |
| Room | Hash map | 1,375,176 | 9.045 | 14.662 | 35.352 |

The forest runs differed by 36,632 draws. After the first 100 frames
they averaged 36.180 and 36.082 FPS respectively. Neither route
improved per-draw cost. With different amounts of work and a refreshed
profile, we could not attribute the FPS differences to the lookup.
We retained the tree. All four runs passed replay checks and the
original checkpoint hashes matched.

### Replay overlap after foreground tuning

We captured 40 presents starting at 4,160 in the forest and 4,600 in
the room on the 200-region build. We merged intervals on each thread
before measuring intersections as in the [earlier trace](#guest-and-replay-overlap).
The foreground column counts time inside guest spans on thread 1 or
62–72 once, even when multiple threads were running. All times are
ms/frame and include instrumentation overhead.

| Route | Thread 85 guest | Replay | Both | Either | Foreground | Foreground and replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 18.940 | 23.528 | 15.021 | 27.446 | 28.768 | 21.818 |
| Room | 16.089 | 16.674 | 9.339 | 23.423 | 25.531 | 14.843 |

The replay worker waited 3.011 and 0.899 ms/frame for the NVN lock.
Much of replay already overlaps guest execution. Saving a millisecond
in replay alone may leave the end of the frame unchanged.

### Matching shader inputs by vertex format

A trial replaced the program cache's attribute snapshot identity
check with a comparison of the first 32 formats. Stream numbers and
offsets still came from each current layout. With a fresh host profile
it ran at 33.922 FPS against 34.263 for the installed build in the
forest, and 35.501 against 35.284 in the room. Draw time changed from
9.112 to 9.213 µs and from 9.223 to 9.200 µs respectively. We kept the
original snapshot check.

### Reusing graphics descriptor bindings

A trial reused the previous binding of graphics descriptor set zero
when the set handle and the complete ordered vector of dynamic
offsets matched. Changing programs or starting a command buffer reset
the binding. The texture pool stayed independent. Draw calls,
page table tracking and resource lifetime checks still ran.

The [indexed draw benchmark](development.md#timing-indexed-draws)
ran on Lavapipe with one software worker on CPU 4. After two warm-up
pairs we alternated run order for 16 pairs. Both builds included the
same benchmark option. Each value is the median of 16 process medians.

| Uniform source | Previous ns/draw | Reuse ns/draw | Faster pairs |
| --- | ---: | ---: | ---: |
| Same shared buffer and offsets | 5,026.5 | 1,191.5 | 16/16 |
| Fresh ring offsets every draw | 5,045.5 | 5,046.0 | 6/16 |

A trial pixel test drew twice with the same binding, then changed the
first uniform's offset and drew into one column. It checked for two
binds and read back both colors. It passed with Vulkan validation
and with dynamic uniforms enabled and disabled. The microbenchmark
measures CPU recording time on a software driver.

On the RX 9070 XT, ten alternating pairs after two warm-up pairs gave
963.75 versus 840.25 ns/draw for stable offsets (10/10 faster) and
980 versus 978 for moving offsets (3/10 faster). In gameplay, each
descriptor set can be reused with different dynamic offsets. We
counted how often the complete binding matched in separate runs.

| Route | Draws | Set reused | Bind avoided | Previous FPS | Trial FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 1,098,034 | 647,666 | 62 | 34.204 | 34.122 |
| Room | 1,372,623 | 734,538 | 0 | 35.517 | 35.209 |

The timing runs had no counter for avoided binds. They used the same
guest machine code and a fresh host profile for the trial. Both routes
passed replay checks. We retained the shared uniform benchmark and
removed the extra graphics state tracking. A different workload with
frequent repeated offsets could benefit from this approach.

### Switching render queues by pointer

The active queue's render state occupied 1,656 bytes on the test host.
A prototype boxed each state so the queue switch moved pointers. Frame
captures still cloned the state. In the [four-queue benchmark](development.md#timing-render-queue-switches)
on CPU 4, 18 alternating pairs after two warm-up pairs gave medians of
115.18 ns per switch before and 31.99 ns after. The prototype was faster
in every pair. The benchmark excludes GPU condition changes.

| Route | State | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Boxed | 33.766 | 38.974 | 22.878 |
| Forest | Inline | 34.434 | 39.260 | 22.168 |
| Room | Inline | 35.463 | 33.547 | 14.970 |
| Room | Boxed | 34.922 | 33.775 | 14.508 |

The prototype used a fresh host profile. The isolated gain did not
translate to faster frames on either route. We kept the inline state
and the benchmark.

### Filtering drained queues during replay

A paused replay can leave an empty queue in the pending map. We tried
excluding those queues from each pass until new work arrived. A test
drained one queue, paused another twice, then added new commands to
the first. Each queue recovered the expected scissor rectangle. The
trial retained inline queue state and used a new host profile.

| Route | Queue selection | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Nonempty | 33.606 | 43.242 | 22.611 |
| Forest | All | 34.376 | 39.128 | 22.179 |
| Room | All | 35.450 | 33.058 | 14.916 |
| Room | Nonempty | 35.490 | 33.513 | 14.717 |

There were no stale submissions, sync timeouts or skipped GPU
operations. Every interval exceeded 16.67 ms. The room scarcely
changed and the forest slowed down. We left queue selection unchanged.

### Local step counts with forward dispatch

The translator can now combine [forward dispatch](codegen-speed.md#forward-dispatch-opt-in)
with [local step counts](codegen-speed.md#the-step-count-in-a-window-local-opt-in).
The block still publishes its PC and runs the finish check before a
forward jump. The two dispatch paths share a window exit that writes
back the instruction count even on early returns. Tests compare
registers, budgets, traps, host boundaries and calls with ordinary
charging. Neither option is on by default.

We added `steps-local` to the first 48 regions from the
[foreground ranking](#profile-feedback-on-foreground-guest-code) of
the 200-region profile build. The trial retained all 3,011 forward
dispatch loops in those regions. We trained those 48 regions again
on both routes, refreshed the layout sizes and placed the five changed
libraries beside an identical copy of the installed host runner.
Ordered code grew from 178,917,303 to 180,417,273 bytes.

| Route | Trial order | Previous FPS | Local FPS | Previous foreground instructions/µs | Local foreground instructions/µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 33.803 | 33.990 | 242.26 | 242.89 |
| Forest | Second | 33.658 | 33.549 | 241.25 | 237.41 |
| Room | Second | 35.014 | 35.549 | 264.85 | 270.43 |
| Room | First | 35.335 | 35.534 | 268.50 | 269.47 |

Both room comparisons improved slightly. The forest gain did not
repeat. None of the eight runs skipped GPU work, reported stale
submissions or timed out on synchronization. Every frame exceeded
16.67 ms. The checkpoint hashes matched and the installed translation
kept its previous options.

### Splitting cold machine code in profiled regions

We rebuilt the first 48 regions from the
[200-region build](#extending-foreground-profile-feedback-to-200-regions)
using their original 3,125-function [profile](codegen-speed.md#profiling-translated-regions).
We passed `-enable-split-machine-functions`, `-split-machine-functions`
and `-mfs-count-threshold=1` as separate rustc `-Cllvm-args` options.
The five changed libraries ran beside a byte-identical host runner.

LLVM separated 2,188 cold fragments totaling 44,430,728 bytes.
The functions on the order lists shrank from 178,917,303 to
150,507,391 bytes. Total library text grew by 66,304 bytes.
The table follows run order.

| Route | Build | FPS | p95 ms | Foreground instructions/µs | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Split | 34.145 | 40.442 | 239.31 | 22.302 |
| Forest | Installed | 33.915 | 40.786 | 241.20 | 22.648 |
| Room | Installed | 35.186 | 33.799 | 267.17 | 15.119 |
| Room | Split | 35.297 | 33.889 | 268.19 | 14.950 |

Both mean FPS changes were under 1%. Foreground throughput fell in
the forest and rose in the room. A single pair per route gives little
evidence for adopting the flags. Every interval exceeded 16.67 ms.
All runs reported zero skipped GPU operations, stale submissions and
sync timeouts. Both checkpoint manifests passed. We retained the
installed build.

### Direct register access in windows without calls

Host samples from the installed build placed the busiest foreground
window at about 2% on both routes. It made no Core calls, so it still
used register locals under [direct-call-regs](#direct-register-access-in-calling-windows).
We tried accessing general registers directly in all windows of the
first 48 foreground regions. Stack pointer and flag handling stayed
the same. Source comparison found changes only in 335 of 338 windows
without calls. Those 335 windows had 4,683 general register loads in
their entry code before optimization.

We collected fresh profiles on both routes for the 39 affected regions
and checked all 39 were represented in the 2,539-function profile.
The 335 linked functions shrank from 27,444,223 to 26,090,304 bytes.
The busiest one shrank from 63,425 to 49,648 bytes. The host runner
matched the installed binary.

| Route | Register access | FPS | p95 ms | Foreground instructions/µs | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | All windows | 33.048 | 43.261 | 238.38 | 23.138 |
| Forest | Calling windows | 33.197 | 44.897 | 239.73 | 22.716 |
| Room | Calling windows | 35.095 | 33.800 | 264.16 | 15.038 |
| Room | All windows | 35.335 | 33.643 | 270.40 | 14.852 |

Mean FPS and foreground throughput improved in the room and declined
in the forest. We kept the existing calling-window rule. Every frame
missed the 16.67 ms budget. All four runs passed the GPU checks and
both original checkpoint manifests verified.

### Sharing call dispatch within a region

In the first 48 [foreground regions](#profile-feedback-on-foreground-guest-code)
we redirected 29,762 generated `m.call(return_to)` sites through one
`#[inline(never)]` wrapper per region. Each wrapper ran the existing
`Core::call` with the same machine and return PC. The trial retained
the caller's register transfers, depth limit, window lookup and trap
handling. Both training routes together produced 3,173 profiled
functions. The 48 wrappers occupied 7,476 bytes and total library text
fell by 4,444,672 bytes. Both builds used the same host binary.

| Route | Dispatch | FPS | p95 ms | Foreground instructions/µs | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Shared | 33.681 | 41.142 | 240.26 | 22.574 |
| Forest | Installed | 33.873 | 39.530 | 239.81 | 22.690 |
| Room | Installed | 35.436 | 33.629 | 269.98 | 15.281 |
| Room | Shared | 35.640 | 33.625 | 269.34 | 14.915 |

From presents 3,900 to 4,600 the forest ran at 36.005 and 36.002 FPS
respectively. Neither full route moved by 1% and the changes were in
opposite directions. We kept the existing dispatch path. All runs
passed the GPU checks, every interval exceeded 16.67 ms and both
checkpoint manifests verified.

### Profiling five more regions for thread 85

On the installed [200-region build](#extending-foreground-profile-feedback-to-200-regions)
we sampled host user time over the benchmark windows. The sampler
restarts at the profile boundary, excluding startup.
Among samples in generated region functions on guest thread 85,
5,545 of 6,782 in the forest and 10,607 of 14,049 in the room landed
in the 200 selected regions. The next five regions for that thread
accounted for 1,143 and 3,224 samples respectively, bringing coverage
to 98.6% and 98.4%. We trained those five regions on both routes
(325 functions) and replaced only the first translated library and
its ordered byte count in a copy of the installed build.

| Route | Regions | FPS | p95 ms | Thread 85 billion instructions | Instructions/µs | Guest ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 205 | 33.589 | 41.295 | 38.182 | 2,717 | 17.568 |
| Forest | 200 | 34.150 | 38.578 | 34.284 | 2,525 | 16.974 |
| Room | 200 | 35.335 | 33.651 | 67.520 | 2,542 | 16.603 |
| Room | 205 | 35.623 | 33.668 | 66.642 | 2,582 | 16.134 |

The forest thread executed 7.6% more instructions per microsecond
but ran 11.4% more instructions, as in [earlier trials](#feedback-on-selected-guest-regions).
The room improved by less than 1% in mean FPS. We retained 200 regions.
All intervals exceeded 16.67 ms. Both original checkpoints verified
and all runs reported zero skips, stale submissions and sync timeouts.

### Ruling out render targets before decoding texture properties

After refreshing the target index, the runtime checks the texture's
own live or archived target, storage base and mip addresses. If none
can name a target, it goes straight to the normal guest upload path.
This still checks dirty ranges, backing changes and texture revisions.
A possible match retains format, shape, initialization and alias checks.
The initial target lookup also supplies the object's information to
those checks.

We ran the [source lookup benchmark](development.md#timing-texture-source-lookups)
on Lavapipe in release mode with 16 code generation units and LTO off.
Each build ran six times in three groups of previous, new, new, previous.
The table gives the median of the six run medians in ns per lookup.

| Case | Previous | New |
| --- | ---: | ---: |
| Cached upload | 80.93 | 32.57 |
| Render target | 25.17 | 23.38 |

The 42 render target tests passed with Lavapipe enabled. For gameplay,
we trained a fresh host profile on both Radeon routes and verified
the six translated libraries had identical text and read-only data
sections across builds. Each pair ran in both orders.

| Route | New build ran | Previous FPS | New FPS | Previous replay ms/frame | New replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 34.100 | 34.169 | 22.241 | 22.322 |
| Forest | Second | 33.393 | 34.356 | 22.640 | 22.174 |
| Room | Second | 35.443 | 35.573 | 15.003 | 14.978 |
| Room | First | 35.379 | 35.529 | 15.021 | 14.947 |

The FPS direction repeated, though the forest control varied by more
than the gain in the first pair. Replay time improved in three of the
four pairs. The lookup benchmark isolates a much larger relative change
than the one seen in a full frame. We kept the change in the common
runtime. It uses no game or thread identifiers.

The installed runner
(`57ef88c173c60335e91c212e96a0d2af76b1748847d023045987709eb04cd91d`)
reached 33.845 FPS in the forest (36.305 after present 3,900) and
36.115 FPS in the room. Replay took 22.411 and 14.134 ms/frame.
All ten comparison and verification runs reported zero skipped GPU
operations, stale submissions and synchronization timeouts. Every
interval exceeded 16.67 ms. Both original checkpoint hashes matched.

### Longer replay pieces after foreground tuning

On the [texture lookup build](#ruling-out-render-targets-before-decoding-texture-properties)
we doubled `ECHORA_REPLAY_CHUNK` from 96 to 192. This also raised the
earliest handoff to another waiting NVN caller from 24 to 48 commands.
The same runner processed all commands. Times below cover the full
800 forest intervals or 1,600 room intervals.

| Route | Limit | FPS | Pieces | Replay lock wait s | Combined worker lock wait s | CPU writes waiting for reads | Write wait s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 192 | 33.615 | 208,097 | 1.827 | 5.671 | 113 | 0.362 |
| Forest | 96 | 33.930 | 351,658 | 1.947 | 5.495 | 0 | 0 |
| Room | 96 | 35.384 | 431,036 | 1.174 | 11.724 | 0 | 0 |
| Room | 192 | 34.968 | 235,910 | 1.142 | 11.240 | 263 | 0.787 |

The longer pieces reduced replay lock wait, but both runs encountered
writes waiting for queued GPU reads and lost about 1% in mean FPS.
We kept 96. Every interval exceeded 16.67 ms. All four runs reported
zero skipped GPU operations, stale submissions and sync timeouts.

### Command timings on the texture lookup build

On the same runner, `ECHORA_NVN_PROFILE=1` timed 20,886,302 replayed
commands in the forest and 31,978,350 in the room. The timer starts
inside `execute`, so the totals exclude queue traversal, descriptor
selection and the cost of recording timings. Profiling routes single
bindings through the general command handler. Compare times within
these runs. They include instrumentation overhead.

| Command or group | Forest ms/frame | Room ms/frame |
| --- | ---: | ---: |
| Replay pieces including queue work | 24.420 | 16.370 |
| All timed commands | 18.291 | 12.017 |
| DrawElementsInstanced | 10.418 | 6.030 |
| DispatchCompute | 1.302 | 1.135 |
| DispatchComputeIndirect | 0.430 | 0.328 |
| ReportCounter | 0.967 | 0.513 |
| BindDepthStencilState | 0.204 | 0.182 |
| BindBlendState | 0.150 | 0.140 |

The forest averaged 588 ns per depth and stencil bind and 322 ns
per blend bind. The room averaged 566 and 320 ns respectively.
Both profiles passed the replay checks.

### Replaying packed raster state directly

Recording a polygon, depth and stencil, blend, color or channel mask
bind now retains the guest word from that call. Replay decodes it
directly. A later read for diagnostics or capture builds the original
named properties once per immutable snapshot. Named snapshots still
use their original path. A test compares every decoded raster field
after 1,280 binds and checks that replay leaves the property maps
unbuilt. The test includes separate stencil faces, all eight blend
slots, unknown factors and changes to independent fields.

For the [replay benchmarks](development.md#timing-recorded-graphics-state)
we pinned release builds to CPU 4 with 16 code generation units and
LTO disabled. We alternated order over 12 pairs. The table reports
medians of run medians, in milliseconds per batch. The packed case
uses 64,000 binds. The other cases use 65,536 commands.

| Batch | Previous | Packed path |
| --- | ---: | ---: |
| Changing packed states | 7.876 | 2.492 |
| Empty named snapshots changing every bind | 2.546 | 2.656 |
| Empty named snapshots changing every other bind | 2.138 | 2.216 |
| Empty named snapshots reused throughout | 1.832 | 1.844 |
| Mixed bindings and scissors | 0.756 | 0.756 |

All 12 packed pairs improved. The empty named cases cost up to 1.7 ns
more per command. The mixed test stayed within 0.1%. Recording time
and GPU work are outside these measurements.

We collected a new host profile on both Radeon routes. The six
translated libraries retained identical text and read-only data.
Runs below used no profiling counters.

| Route | New build ran | Previous FPS | New FPS | Previous replay ms/frame | New replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 33.923 | 34.780 | 22.704 | 21.735 |
| Room | Second | 35.740 | 34.592 | 14.840 | 14.072 |
| Forest | Second | 33.937 | 34.741 | 22.470 | 21.769 |
| Room | First | 35.305 | 35.506 | 14.692 | 14.827 |
| Room repeat | Second | 35.101 | 35.205 | 14.409 | 14.216 |
| Room repeat | First | 35.034 | 35.269 | 14.621 | 14.140 |

The two forest runs averaged 34.761 FPS, up 2.4% from 33.930.
From presents 3,900 to 4,600 the new runs reached 37.223 and
36.908 FPS. Forest p95 rose from 39.168 to 40.695 ms in the first
pair and fell from 40.714 to 38.828 ms in the second.

The room results were mixed. Three pairs improved slightly, but
the mean across four runs went from 35.295 to 35.143 FPS. In the
first pair, aggregate foreground guest time increased from 69.358
to 72.667 ms/frame across threads while replay time fell. Pool
waits increased from 4.631 to 5.877 s over the same 1,600 frames.
We kept the change for the repeatable forest and packed state gains.
All twelve comparison runs passed the replay checks. Every interval
exceeded 16.67 ms.

The installed runner
(`0070e39501d5b8cfb01d701a1a492e541f8955e92aca665c7a595e9485b0e063`)
verified at 34.911 FPS in the forest (37.056 after present 3,900)
and 35.446 FPS in the room. Replay took 21.741 and 14.499 ms/frame.
All 2,400 intervals exceeded 16.67 ms.

We repeated the [command profiling runs](#command-timings-on-the-texture-lookup-build)
separately. Across the five affected commands, mean host time per
bind fell by 69% in the forest and 70% in the room. Command counts
vary between runs. These times include profiling overhead.

| Route | Build | Binds | ns/bind | ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Previous | 1,547,225 | 327.39 | 0.633 |
| Forest | Packed | 1,532,161 | 101.86 | 0.195 |
| Room | Previous | 2,861,912 | 320.94 | 0.574 |
| Room | Packed | 2,917,281 | 97.53 | 0.178 |

All verification and profiling runs reported zero skipped GPU work,
stale submissions and sync timeouts. The checkpoint hashes matched.

### Sampling the replay worker after packed state changes

With the [packed state build](#replaying-packed-raster-state-directly)
we set `ECHORA_GPU_TIME=1` and `ECHORA_HOST_PROFILE` on each saved
route. These runs include timing overhead. The forest profile recorded
6,163 CPU samples on the replay worker and the room profile 6,922.
The guest texture upload and validation function accounted for 381
and 432 samples respectively. In both runs its four most frequently
sampled host instructions read the second half of a 64-byte chunk in
the AVX2 texture sampling loop.

| Phase | Forest ms/frame | Room ms/frame |
| --- | ---: | ---: |
| Replay | 23.008 | 15.588 |
| Texture binding | 3.844 | 2.494 |
| Texture pool entries | 0.470 | 0.250 |
| Renderer commands | 1.728 | 1.440 |
| Renderer uniforms, storage and textures | 1.041 | 0.604 |
| Renderer views and sizes | 0.796 | 0.480 |
| Renderer descriptor set | 0.517 | 0.362 |

Each phase is part of replay. The table lists selected phases only.
Both profiles passed replay checks and missed the frame budget on
every interval.

### Grouping live texture sample reads

An x86-64 AVX2 trial prefetched four pairs of 64-byte chunks together for
contiguous textures over 16 KiB through 16 MiB. Sample bytes and readability
masks matched across 14 sizes and 64 alignments. In ten alternating pairs
of 8,192 checks over a 512 MiB buffer, the median 2 MiB check fell from
2,079 to 1,966 ns. The runtime saw much less benefit.

| Route | Baseline → grouped µs/check | Baseline → grouped FPS |
| --- | ---: | ---: |
| Forest | 2.720 → 2.700 | 34.909 → 35.022 |
| Room | 2.686 → 2.668 | 35.281 → 35.086 |

At the observed check counts the saving was about 0.01 ms per frame.
Both routes missed every 60 Hz deadline. Keep the existing loop and
extend the unaligned sampling tests above 1 MiB.

### Spinning briefly on the NVN lock

The forest CPU profile included 197 samples returning from
`sched_yield` in the slow path of the NVN mutex on guest threads 1
and 62–72. We let the first waiter announce itself to replay and try
the lock up to 32 more times, with eight processor pauses between
attempts. Another waiter ended the spin. We trained the host build
on both routes and kept all six translated libraries' code identical.

| Route | Build | FPS | p95 ms | Replay lock wait ms/frame | Combined worker NVN wait ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Spin | 35.026 | 38.828 | 2.211 | 5.518 |
| Forest | Baseline | 34.656 | 38.582 | 2.391 | 5.594 |
| Room | Baseline | 35.285 | 33.920 | 0.673 | 1.731 |
| Room | Spin | 35.187 | 33.514 | 0.647 | 1.804 |

Worker waits use `parallel_lock.nvn_wait_us` and can overlap. Replay
waited less on both routes but mean FPS and worker waits moved in
opposite directions across routes. We kept the existing lock behavior.
All 4,800 intervals exceeded 16.67 ms. Both checkpoint hashes verified
and all four runs reported zero skips, stale submissions and sync timeouts.

### Recording counters, deferred textures and render settings

Eight more commands use the [register path](#recording-register-arguments-directly).
The deferred texture bind stores the guest pointer until replay. Its
immediate counterpart still captures the array while recording.
Counter reports and resets, both render enable calls, polygon offset
clamping, depth clamping and a single depth range also need only the
register snapshot. The equivalence test compares all 18 commands with
full capture and checks that array and pointer inputs such as
`SetDepthRanges` and `SetBlendColor` still use full capture.

On CPU 4, after two warmup pairs, we alternated 20 pairs of the
[recording benchmark](development.md#timing-register-command-recording).
For 65,536 calls to the eight newly classified commands the median
fell from 3.081 to 1.860 ms, faster in every pair. The original batch
went from 1.855 to 1.857 ms. Both batches exclude replay and publication.

We trained a fresh host profile on both routes. The code and read-only
data of all six translated libraries matched the installed build.
We reversed the order for the second pair on each route.

| Route | First pair, baseline → extended FPS | Second pair, baseline → extended FPS |
| --- | ---: | ---: |
| Forest | 34.825 → 34.680 | 34.628 → 34.986 |
| Room | 34.954 → 34.492 | 34.288 → 34.912 |

Each route changed winner when we reversed the order. The differences
in the two-run averages do not establish a gameplay improvement.
Keep the cheaper recording path in source. The installed local runner
remains the packed raster build. All 9,600 intervals exceeded 16.67 ms,
both saves verified, and no run skipped GPU work, submitted stale
commands or timed out on sync.

### Waiting for mapped reads and counting parked workers

When a mapped read needs a submitted batch with a tracked timeline
signal, the guest worker can release the NVN lock and wait for the
signal. The worker still checks completion under the lock after waking
and checks for shutdown after a timeout of one millisecond. A marker
can pass before its batch finishes, so reads that depend on a marker
keep polling. A Radeon test checked the earlier writer through an
alias while a later batch stayed unsubmitted.

We compared the installed packed raster build with a fresh build at
`534b3d6a`. The fresh build also included the [extended recorder](#recording-counters-deferred-textures-and-render-settings)
and [scheduler counts](#counting-waiting-children-under-the-machine-lock).
Moving the workspace changed Rust symbol names. We checked the generated
source for all 200 profiled regions, updated the three batches of
compiler feedback to match the new symbols, refreshed the library
order files and trained the host on both routes. These comparisons
include the build and layout differences.

| Route | Run order | FPS | p95 ms | Parked worker lock time µs/frame | Timeline waits |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Fresh | 34.230 | 38.019 | 135 | 974 |
| Forest | Installed | 34.437 | 40.158 | 213 | — |
| Room | Installed | 35.053 | 33.932 | 206 | — |
| Room | Fresh | 34.867 | 33.617 | 134 | 1,353 |
| Forest | Installed | 35.133 | 38.542 | 207 | — |
| Forest | Fresh | 34.959 | 40.414 | 135 | 761 |
| Room | Fresh | 35.264 | 33.583 | 133 | 1,203 |
| Room | Installed | 34.963 | 33.779 | 208 | — |

The lock column sums `thread_time_us.lock_held` for parked workers
10000–10005. They rechecked queues 395–408 times per frame. Their
lock time fell in every comparison. The fresh build lost 0.17–0.21 FPS
in the forest and the room changed winner with run order. The installed
runner remains unchanged. Every one of 9,600 intervals exceeded 16.67 ms.
Both checkpoint hashes matched and all runs recorded zero skipped GPU
operations, stale submissions and sync timeouts.

### Indexing texture descriptors in blocks

The forest and room CPU profiles both showed samples in the texture
descriptor lookup during draw setup. Within each pool we now group
indices below 65,536 in blocks of 32. An absent block takes one
directory pointer. A populated block costs 1,792 bytes on this host,
even for one registration. Sparse low indices can therefore use more
memory. Larger indices still use a hash table. Replacing a slot still
records the previous descriptor for work submitted before the write.

We timed ten passes per implementation on CPU 4. Each pass read the
first argument of 4,194,304 registered descriptors using a repeated
sequence of 65,536 multiplicatively shuffled indices. The sums matched.
These medians exclude pool selection, registration and history checks.

| Registrations | Index stride | Hash ns/read | Blocks ns/read |
| ---: | ---: | ---: | ---: |
| 4,096 | 1 | 2.11 | 0.87 |
| 4,096 | 13 | 1.89 | 1.39 |
| 16,384 | 1 | 2.89 | 1.80 |
| 4,096 | 32 | 1.86 | 1.85 |

The Radeon comparison used the fresh build at `71c619ae` and a new
host profile trained on both routes. Code and read-only data matched
in all six translated bundles. Each row lists the control first in
the timing columns. Run order refers to the build with blocks.

| Route | Blocks ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | First | 33.932 → 34.810 | 43.187 → 40.678 | 21.871 → 22.011 |
| Forest | Second | 34.207 → 34.551 | 38.338 → 43.403 | 22.277 → 21.772 |
| Room | Second | 35.521 → 36.205 | 33.333 → 33.014 | 14.570 → 14.489 |
| Room | First | 35.039 → 35.058 | 33.804 → 33.666 | 14.315 → 14.047 |

The faster dense lookup and four positive FPS comparisons support
keeping the change. The second room difference was negligible and
forest p95 worsened in one pair. Host profiles and scheduling varied,
so the full FPS differences cannot be attributed to lookup alone.
All 9,600 intervals exceeded 16.67 ms. Both checkpoint hashes matched.
All runs reported zero skipped GPU operations, stale submissions and
sync timeouts. The installed runner remains unchanged.

### Resolving single nested calls without retaining the caller

A trial copied one captured handle before growing the replay deque.
It borrowed the command registry until the lookup finished and cached
the list logging switch with the other replay switches. Calls with
multiple handles and calls with logging enabled kept the original path.

An optimized test on CPU 4 replayed 4,096 calls to separate scissor
lists 16 times per pass. Across ten alternating pairs, the median of
the ten measured pass medians fell from 49.05 to 43.26 ns per call
and scissor. The LLVM profile for both training routes recorded
8,759,471 visits to the single-handle path over 10,200 presents.
At the isolated rate that would save about 5 µs per present.

| Route | Build in run order | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Single handle | 34.547 | 38.899 | 21.933 |
| Forest | `a7487d43` | 35.149 | 37.743 | 21.541 |
| Room | `a7487d43` | 35.424 | 33.300 | 14.354 |
| Room | Single handle | 35.094 | 33.863 | 14.170 |

Both FPS comparisons favored the existing path. The projected savings
were small relative to run variation, so we dropped the extra branch.
The six translated bundles matched in code and read-only data. All
4,800 intervals exceeded 16.67 ms. Both checkpoint hashes matched and
no run skipped GPU operations, used stale submissions or timed out
on synchronization.

### Replaying single handles and prefetching sibling commands

We revisited the [single-handle trial](#resolving-single-nested-calls-without-retaining-the-caller)
after changing the [registry lookup](#separating-live-command-list-lookups-from-archive-restores).
A single handle fits on the stack across deque growth. Longer calls
retain the caller and still resolve each child under the publication
lock. On x86-64 only, we also request the cache line containing the
first command name of each nonempty child in a group. Neither change
requires a title profile. Calls and copies share the same path.

We alternated optimized runtime test binaries on CPU 4, with two
warmup pairs and 16 measured pairs. The `nested_list_replay_cost`
test visits 32,768 scissor lists in a fixed permutation and checks
the visit count and final scissor. Times are median ns per child,
including the caller.

| Handles per call | `7a9165ab` | Trial | Faster pairs |
| ---: | ---: | ---: | ---: |
| 1 | 82.49 | 73.08 | 16/16 |
| 8 | 44.19 | 41.09 | 16/16 |

We trained the host on both routes and compared warm runs with
adaptive submissions. All seven translated libraries matched by hash.
Values show control → trial. Replay measures CPU time per frame.

| Route | Trial ran | FPS | p95 ms | Replay ms |
| --- | --- | ---: | ---: | ---: |
| Forest | Second | 36.886 → 36.589 | 36.818 → 37.075 | 20.673 → 20.564 |
| Forest | First | 36.617 → 37.291 | 38.724 → 36.123 | 20.701 → 20.002 |
| Room | First | 39.027 → 39.142 | 29.865 → 30.207 | 14.007 → 13.736 |
| Room | Second | 38.820 → 38.852 | 30.236 → 30.306 | 13.806 → 14.180 |

We kept the change for the repeatable nested replay improvement.
Forest FPS depended on run order and room p95 rose in both pairs.
These runs do not establish a consistent gameplay improvement. The
installed runner stayed unchanged. All 9,600 intervals exceeded
16.667 ms. Both checkpoint hashes matched. No run compiled programs
from SPIR-V, skipped GPU operations, submitted stale work, timed out
on sync or dispatched a guest thread twice concurrently.

### Scratch page order and machine lock waits

On `a7487d43` we recorded 40 presents starting at 4,160 in the
forest and 4,600 in the room. We [merged overlapping spans](#guest-and-replay-overlap)
before taking intersections. All values are ms/frame including
instrumentation. The last two columns measure the portion of thread
85's machine lock wait coinciding with the decoder accessing guest
memory or SVC 0x2d unmapping physical memory.

| Route | Replay | Foreground guest | Both | Thread 85 wait | Decoder | Unmap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 22.955 | 27.760 | 21.306 | 2.889 | 1.009 | 0.708 |
| Room | 16.557 | 25.096 | 14.867 | 2.277 | 0.725 | 0.427 |

We tried clearing retained scratch pages from high addresses to low.
The [scratch benchmark](development.md#timing-scratch-mappings) ran
on CPU 4 with native code generation. Each cell gives the median of
12 run medians in µs after two warmup pairs, alternating order.

| Build | Order | Map and write | Unmap | Total |
| --- | --- | ---: | ---: | ---: |
| Standalone release | Forward | 636 | 478 | 1,112 |
| Standalone release | Reverse | 228 | 158 | 387 |
| Gameplay library | Forward | 232 | 158 | 390 |
| Gameplay library | Reverse | 230 | 170 | 400 |

The standalone release used thin LTO and one code generation unit.
Its forward loop became a single large memset. The shared guest
library used 16 code generation units and called memset for each
4 KiB page in both directions. One test executable dynamically loaded
each gameplay library in turn. Forward won all 12 such pairs.

The Radeon runs used identical runner and translated bundle code.
Only the guest library changed. Both checkpoint hashes matched and
all runs recorded zero skipped GPU operations, stale submissions and
sync timeouts. All 4,800 intervals exceeded 16.67 ms.

| Route | Order | FPS | SVC 0x2d µs/frame | Thread 85 lock wait µs/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Reverse | 34.894 | 742 | 2,233 |
| Forest | Forward | 34.494 | 634 | 2,016 |
| Room | Forward | 34.925 | 705 | 2,195 |
| Room | Reverse | 35.115 | 772 | 2,198 |

FPS rose slightly with reverse order in these two pairs, but both
unmap times increased. We retained forward order and added a Linux
test covering both reuse thresholds and an odd page count. It checks
every remapped byte and the live mappings on either side.

### Splitting a scratch clear between two threads

We tested clearing 11,616,256 bytes and rewriting 11,339,576 bytes
on a Ryzen 7 5800X3D. A synthetic test on CPU 4 using a repeated
source buffer took a median 368 µs for both operations with one
memset per page. CLZERO with a store fence took 1,096 µs. Rotating
among 19 sources gave 1,209 and 1,318 µs respectively.

In a separate Rust test on CPUs 3 and 4, a scoped helper cleared the
first half while the calling thread cleared the second. Over two
runs with 200 timed cycles per variant, the median for clearing and
rewriting fell from 386–388 to 332–334 µs with one source buffer
and from 537–538 to 483–484 µs with 19.

We then tried this split on Linux for retained mappings of at least
8 MiB. The caller waited for the helper before returning. Both builds
used the same runner and six translated libraries. Only the shared
guest library changed. The last two columns are µs per interval.
SVC 0x2d includes all physical unmaps. Thread 85 can wait on other
calls too.

| Route | Clear | FPS | p95 ms | SVC 0x2d lock held | Thread 85 lock wait |
| --- | --- | ---: | ---: | ---: | ---: |
| Room | Split | 35.944 | 32.562 | 680 | 2,179 |
| Room | Single | 36.149 | 32.537 | 676 | 2,123 |
| Forest | Single | 36.020 | 39.225 | 680 | 2,318 |
| Forest | Split | 36.120 | 37.923 | 655 | 2,228 |

The isolated savings did not carry over consistently. We kept the
single-threaded clear. A regression test now covers the exact 75%
host-written threshold and one page below it, with guest-only writes
interspersed across bitmap boundaries. All 4,800 intervals exceeded
16.67 ms. Both checkpoint hashes matched and no run reported skipped
GPU operations, stale submissions or sync timeouts.

### Clearing retained pages after releasing the scheduler lock

On Linux a private trial unmapped scratch pages, invalidated the TLB
and removed residency under the machine lock. The same worker cleared
retained backing after unlocking and before resuming guest execution.
A one-time completion guard let a competing mapping, release or teardown
finish the clear first. The test raced a partial remap with clearing and
checked that a late completion left new writes intact. The decoder kept
its checked writes under the lock, including reservation and alias checks.

We compared both timings within one executable using the same completion
guard, guest library and six translated bundles. The private runner linked
the existing translation dispatch directly. The compiler reported 39
profile mismatches. Each row shows inside → outside the lock, at 100
items per submission. Times are ms/frame except p95 in ms. Unmap covers
lock ownership during SVC 0x2d, so it excludes the deferred clear.

| Route | Outside ran | Unmap | Thread 85 lock wait | Thread 85 billion instructions per window | Replay | FPS | p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest A | First | 0.654 → 0.119 | 2.370 → 1.811 | 32.49 → 34.56 | 20.841 → 21.498 | 35.901 → 35.185 | 39.260 → 40.865 |
| Room A | Second | 0.703 → 0.114 | 2.299 → 1.842 | 64.02 → 66.08 | 13.560 → 13.825 | 36.322 → 36.845 | 32.230 → 31.904 |
| Forest B | Second | 0.686 → 0.117 | 2.336 → 1.711 | 32.74 → 35.16 | 21.048 → 21.412 | 35.693 → 36.029 | 41.923 → 37.074 |
| Room B | First | 0.707 → 0.115 | 2.129 → 1.510 | 62.63 → 70.96 | 13.981 → 14.074 | 37.101 → 36.534 | 31.472 → 32.473 |

The second run had better FPS and p95 in every pair. Even though thread
85 waited less, it ran more instructions and replay took longer in all
four comparisons. We dropped the deferred clear. All 9,600 intervals
exceeded 16.667 ms. No measured window compiled programs from SPIR-V.
Both saves retained their checksums. No run reported double dispatches,
skipped GPU operations, stale submissions or sync timeouts.

### GPU waits between replay pieces

In the [60-present traces](#guest-work-between-presents) we merged the
dedicated worker's replay and replay lock wait spans. We measured the
gaps between them, excluding gaps touching either trace boundary for
the 1 ms cutoff. A gap can include scheduling and tracing overhead.
It does not establish that the GPU was idle.

For threads 1 and 62–72 we associated each GPU pre-wait with its
enclosing NVN call on the same thread. We took the union across threads
before intersecting with gaps of at least 1 ms. Times are ms/frame,
including tracing overhead. The last two columns are subsets of all
foreground pre-waits within long gaps.

| Route | All gaps | Interior gaps ≥1 ms | Foreground pre-waits | Sync waits | Mapped invalidations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 4.729 | 4.157 | 2.223 | 2.222 | 0.001 |
| Room | 11.020 | 10.402 | 2.825 | 0.038 | 2.787 |

The main thread accounted for 2.222 ms/frame of forest pre-waits.
Room pre-waits spanned several workers, including 1.096 ms/frame on
thread 62. These intervals help prioritize the GPU work preceding
[marker waits](#what-keeps-marker-waits-open). They include polling and
lock reacquisition and cannot predict the saving from any one shader.

### Foreground recording between replay pieces

After [indexing dependencies by both endpoints](#indexing-draw-input-dependencies-by-both-endpoints),
we traced 60 presents from 4,160 in the forest and 4,600 in the room.
A private build logged guest program counters and recorder call counts
at scheduler boundaries. A second build marked only whether each guest
run made at least one recorder call. Both used 100 items per submission,
the same translated libraries and reused host feedback with 152
control-flow mismatches each. Timing includes tracing overhead.

The [gap analysis](development.md#measuring-replay-gaps) uses threads
1 and 62–72 here. The table shows ms/frame for the second build.
The five rows after interior gaps partition that time. The last row
is a subset of solo time.

| Activity | Forest | Room |
| --- | ---: | ---: |
| All replay gaps | 4.4371 | 10.3140 |
| Interior gaps ≥1 ms | 3.8327 | 9.9066 |
| GPU pre-wait | 1.9517 | 2.9735 |
| Other traced NVN work or waits | 0.7331 | 1.5269 |
| One foreground guest run | 0.3558 | 2.9164 |
| Multiple foreground guest runs | 0.0288 | 1.3161 |
| No foreground guest run | 0.7634 | 1.1738 |
| Solo time in runs with recorder calls | 0.2985 | 2.7277 |

The private trace measured 0.296 and 2.769 ms/frame in the last row.
In the second room trace thread 62 contributed 0.864 ms/frame,
thread 1 contributed 0.599 and thread 64 contributed 0.522. The
recorder handles commands, buffer management and some queries. Those
guest runs also include translated instructions, scheduling delays and
other calls. The total identifies where to profile next. It cannot tell
how much time the recorder itself takes or whether the GPU was idle.

An independent calculation using a mask for each microsecond matched
all categories in both second-build traces. Across the four gameplay
runs all 4,800 intervals exceeded 16.667 ms. Both checkpoint hashes
matched. No run recorded skipped GPU operations, stale submissions,
sync timeouts or duplicate dispatches. Writing each trace produced a
long frame, so these runs are unsuitable for comparing frame rates.

### Sampling foreground work while replay waits

We repeated the [foreground trace](#foreground-recording-between-replay-pieces)
on `136c12af` with adaptive submissions. We used 60 presents starting
at 4,160 in the forest and 4,600 in the room, selecting guest threads
1 and 62–72. A separate calculation with one mask per microsecond
matched the [gap report](development.md#measuring-replay-gaps). Times
are ms per frame including tracing overhead. Solo with recording is
a subset of solo.

| Route | Interior gaps ≥1 ms | GPU pre-wait | Other NVN | Solo | Parallel | No foreground run | Solo with recording |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 3.6313 | 1.9369 | 0.7319 | 0.2837 | 0.0233 | 0.6555 | 0.2413 |
| Room | 9.6748 | 2.6603 | 1.5144 | 2.9155 | 1.1762 | 1.4084 | 2.7212 |

To locate the code running in those periods, a temporary build tagged
CPU samples with the replay worker's state. We set a flag immediately
before waiting on the work condition variable and cleared it on return.
The flag includes short waits and wake latency. An already pending
notification can return immediately. We sampled both full gameplay
windows independently of the timeline runs.

| Route | Foreground samples with flag | Inside Recorder::call | Foreground samples without flag | Inside Recorder::call |
| --- | ---: | ---: | ---: | ---: |
| Forest | 1,194 | 79 | 13,868 | 598 |
| Room | 9,996 | 835 | 20,494 | 398 |

The recorder handles object and management calls as well as recording.
Its share in the room rose from 1.9% to 8.4% while replay waited.
Samples count CPU activity across workers and cannot establish how
much a faster recorder would shorten the frame. The private build
reused compiler feedback and included control flow mismatches.

### Separating command recording from object calls

We prevented the compiler from inlining `record_known` into the shared
recorder entry point. Capture rules, command buffer locking and the
per-thread buffer cache stayed the same. We alternated optimized test
binaries on CPU 4 for two warmup pairs and 16 measured pairs. The
[recording batches](development.md#timing-register-command-recording)
contain 65,536 commands. The short script includes buffer management
and publication.

| Workload | Control | Separate function | Faster pairs |
| --- | ---: | ---: | ---: |
| Registers | 2.023 ms | 1.952 ms | 16/16 |
| Counters and state | 2.005 ms | 1.944 ms | 16/16 |
| Packed states | 4.135 ms | 4.006 ms | 16/16 |
| Arrays | 5.933 ms | 5.360 ms | 16/16 |
| Short recording | 436 ns | 448 ns | 3/16 |

In the trained control the symbol for `Recorder::call` occupied
106.1 KiB. With separate recording the two symbols occupied 74.7 and
29.2 KiB. The change preserves the same recorded commands. Its
performance depends on the compiler and the mix of recordings.

We trained the trial on both routes. The host profile applied without
warnings. All seven translated libraries matched the control. Both
builds used adaptive submissions and warm shader caches. The table
shows control → separate recording.

| Route | Trial ran | FPS | p95 ms | Main guest execution ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Second | 37.194 → 37.244 | 37.494 → 35.959 | 10.134 → 10.355 |
| Forest | First | 37.044 → 37.209 | 36.678 → 36.553 | 10.288 → 10.262 |
| Room | First | 39.244 → 39.198 | 29.785 → 29.860 | 7.851 → 7.913 |
| Room | Second | 39.013 → 39.030 | 30.010 → 30.045 | 7.908 → 7.870 |

Forest FPS and p95 improved slightly in both orders. Room FPS moved
by less than 0.05 in either direction. Main guest execution varied
in both directions. We kept the faster batch recording path in source
and left the installed runner unchanged. All 9,600 intervals exceeded
16.667 ms and both checkpoint checksums matched. No run skipped GPU
work, submitted stale commands, timed out on sync or dispatched a
thread twice concurrently.

### Reusing graphics program tables after a flush

A private build cleared the graphics and mesh program maps on changes
to the present or flush epoch, retaining allocations with capacity up
to 2,048 entries. It still dropped all entries and required the same
attribute snapshot. A test verified that each generation change released
old references and that oversized tables released their storage.

On CPU 4 we alternated fresh and retained tables in one optimized test
binary. Each batch inserted 65,536 graphics bindings with aligned
handles and a shared program, resetting after 32, 256 or 512 entries.
After two warmup pairs, median time per insertion fell from 24.89 to
9.88 ns, 20.77 to 7.79 ns and 21.83 to 9.50 ns respectively. Retaining
storage won all 16 pairs at each size. These timings exclude shader
lookup and translation.

With adaptive submissions and warm shader caches we compared
`1acc1f97` → trial. Both builds used feedback from both routes. The
trial applied without warnings and all seven translated libraries
matched by hash.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | Draws |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 37.101 → 36.321 | 36.661 → 41.743 | 20.186 → 20.425 | 1,101,570 → 1,131,854 |
| Forest | First | 36.959 → 37.251 | 38.588 → 37.310 | 20.260 → 20.157 | 1,117,646 → 1,109,788 |
| Room | First | 38.960 → 38.968 | 30.046 → 30.157 | 13.635 → 13.684 | 1,370,184 → 1,379,008 |
| Room | Second | 38.761 → 38.476 | 30.231 → 30.895 | 13.336 → 13.810 | 1,374,647 → 1,372,918 |

The forest result changed direction with the draw count. Both room
pairs increased replay time and p95. We dropped the change. All
9,600 intervals exceeded 16.667 ms. Both checkpoint hashes matched.
No run compiled programs from SPIR-V, skipped GPU operations, submitted
stale commands, timed out on sync or double dispatched.

### Scanning combined shader headers once

On both routes every successful graphics program resolution after a
memo miss used the same handle for vertex and fragment stages. A
private probe on `57dcd881` counted the following over 800 forest
and 1,600 room intervals with adaptive batching.

| Route | Misses | Same key, changed attributes | Earlier snapshot found | Stage selection ms/frame | Shader byte comparisons ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 408,391 | 210,668 | 77,251 | 0.674 | 0.516 |
| Room | 575,639 | 254,284 | 96,544 | 0.488 | 0.389 |

The probe tracked the eight most recent distinct attribute snapshots
per handle pair and output types on misses. It required exact snapshot
identity within the same frame, flush epoch and nonzero submission.
Only 19% and 17% of misses respectively found a previous snapshot.
The byte timer includes other shader lookups and overlaps stage
selection. Do not add these times. The probe reused control profiles
with control flow warnings, so the timings only indicate scale.

We tried walking the headers of a combined program once, stopping at
the first match for each stage. Separate handles still selected their
own stages. The trial kept shader byte validation and the existing
snapshot cache. Both release builds used feedback from both routes
without warnings and identical guest and translation libraries.
Each pair used adaptive batching and warm shaders. Values show
`57dcd881` → trial.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | Second | 36.590 → 36.668 | 36.816 → 38.767 | 20.574 → 20.464 |
| Forest | First | 36.131 → 37.013 | 40.233 → 36.119 | 21.031 → 20.381 |
| Room | First | 38.697 → 38.519 | 30.411 → 30.645 | 13.724 → 14.044 |
| Room | Second | 39.810 → 39.136 | 29.891 → 30.079 | 13.543 → 13.691 |

Both room runs lost FPS and increased replay time and p95. We kept
the existing lookup and added a regression test for stage order,
duplicate headers, single-stage programs and missing fragment stages.
All 9,600 measured intervals exceeded 16.667 ms. No run skipped GPU
operations, reported stale submissions, timed out on sync, double
dispatched or compiled a program from SPIR-V.

### Looking up programs after shader validation

A vertex/fragment program can reach the [four-slot cache](#keeping-four-program-variants-per-shader-pair)
after two translation lookups, three scans of vertex descriptors
and another classification of fragment outputs. During submission
replay we tried looking up the stage pair as soon as both shader
windows had passed the existing code checks.

The new index uses both code keys, the 32 generic input types and
the eight fragment output types. It covers initial vertex and
fragment translations only. The vertex translation determines the
fragment binding base and previous stores. The runtime still compares
the selected vertex formats and both stage arguments. Mesh draws,
specialized translations, native pointer stages, shader dumps and
calls outside submission replay keep their existing paths. A miss
uses the full lookup. A retry that changes the shader key cannot
populate the original request. Both tables clear together.

We compared the trained `05f05b2a` control and trial on warm shaders
at 100 items per submission. Both applied feedback from both routes
without warnings. The six translated libraries and guest library
matched by hash. Values show control → trial.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 36.883 → 37.254 | 37.901 → 35.077 | 20.539 → 20.225 | 8.323 → 8.341 |
| Forest | First | 36.660 → 36.575 | 36.443 → 39.928 | 20.562 → 20.304 | 8.484 → 8.331 |
| Room | First | 38.516 → 38.000 | 30.718 → 31.156 | 13.613 → 13.098 | 8.360 → 8.169 |
| Room | Second | 38.241 → 38.095 | 30.861 → 30.962 | 13.423 → 13.392 | 8.338 → 8.299 |

Replay took less time in all four pairs. FPS fell in three, including
both room comparisons. The forest p95 moved in opposite directions.
With `ECHORA_GPU_TIME=1` in four separate runs the draw program timer
fell from 0.1730 to 0.1723 ms/frame in the forest and from 0.0919 to
0.0894 in the room. That timer excludes the earlier program lookup
that checks for pending GPU writes to uniforms.

We therefore timed the resolution function directly on misses in
the first program memo. In a private build we chose the path on each
call using the high bit of a deterministic pseudorandom sequence.
After timing an early hit we also ran the full translation lookups
and checked that both paths returned the same shared object. Each
path included stage selection and guest code validation. Both paths
shared the caches. The extra checks could warm them for later calls.
The build reused the trial feedback with one control-flow mismatch.
The table shows mean ns per successful resolution.

| Route | Caller | Full calls | Early calls | Full ns | Early ns |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Uniform dependency | 213,723 | 214,158 | 1,990 | 1,825 |
| Forest | Draw | 5,534 | 5,688 | 4,136 | 2,451 |
| Room | Uniform dependency | 294,581 | 295,579 | 1,990 | 1,788 |
| Room | Draw | 1,787 | 1,781 | 2,865 | 2,388 |

The early path hit on 219,009 of 219,846 forest requests and 296,115
of 297,360 room requests. All 515,124 hits matched. Over 97% of
these resolutions ran during the uniform dependency check on each
route. The draw timer alone misses most of the work.

We repeated both orders with the same executables, starting with the
room. One forest control built two shaders from SPIR-V in 67 ms
(36.501 FPS against 36.682 for the trial). We repeated that pair
in the same order with warm caches. The table uses the warm repeat.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Room | First | 38.397 → 38.013 | 30.696 → 31.229 | 13.540 → 13.268 | 8.376 → 8.217 |
| Forest | Second | 36.653 → 36.566 | 36.447 → 39.282 | 20.722 → 20.574 | 8.500 → 8.220 |
| Room | Second | 38.337 → 38.233 | 30.766 → 31.034 | 13.460 → 13.352 | 8.285 → 8.297 |
| Forest | First | 36.794 → 37.192 | 36.497 → 36.653 | 20.684 → 19.946 | 8.521 → 8.214 |

Across the eight warm pairs replay time fell every time. The forest
split two wins and two losses. The room lost 0.104–0.516 FPS in all
four pairs and its p95 rose in all four. Room waits for GPU markers
before mapped reads grew by 0.085–0.401 ms/frame. The waits can
overlap other work. They do not establish why the frames took longer.
We dropped the early lookup and added timing at the dependency check.

### Timing uniform checks before a draw

With the original lookup restored we measured [both parts of the
uniform check](development.md#timing-uniform-checks-before-a-draw)
over the full forest and room windows. The runner reused the
`05f05b2a` profile with one control-flow mismatch. Times are ms per
present interval with profiling overhead. The last column comes from
the existing timer inside draw recording.

| Route | Checks | Program before draw | Uniform dependencies | Program inside draw |
| --- | ---: | ---: | ---: | ---: |
| Forest | 1,059,679 | 1.547 | 0.987 | 0.184 |
| Room | 1,346,519 | 1.063 | 0.682 | 0.097 |

These counts include mesh draws, first memo hits and retries.
Program lookup before the draw took over eight times the time
inside the draw on both routes. In particular, checking which
writes affect uniforms remains a separate cost even on a program
cache hit. The raw nanosecond totals reproduced all four new timings
and their per-check averages. Neither the counters nor the summary
lines appeared with timing disabled. The two untimed runs averaged
36.238 and 38.545 FPS respectively.

Across the 16 warm gameplay runs, two runs in the pair with shader
compilation, four draw timing runs, two split-path runs and four
uniform timing checks, all 32,800 intervals exceeded 16.667 ms.
Both checkpoint hashes matched. No run reported skipped GPU work,
stale submissions, sync timeouts or concurrent double dispatches.

### Checking uniforms at draw time

The [early check](#timing-uniform-checks-before-a-draw) lets replay
release the NVN lock while waiting for GPU writes. Recording a draw
also checks the current ranges before copying uniforms. We measured
the tradeoff by doing just the latter in a private trial. Checks for
conditional rendering, clears and uniform updates stayed in place.

Each pair used one release executable trained with both settings on
both routes, adaptive batching and warm shaders. Values show early
check → draw only. The last two columns show time waiting outside
the lock for all replay inputs with early checks and time waiting
inside the lock for uniform copies with draw-only checks, in ms/frame.
The latter is included in replay. The draw timer also includes program
resolution when the early check is off.

| Route | Draw only ran | FPS | p95 ms | Replay ms/frame | Outside | Inside |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Second | 36.674 → 37.511 | 38.002 → 35.465 | 20.378 → 20.109 | 0.203 | 0.512 |
| Forest | First | 37.098 → 37.287 | 36.268 → 36.491 | 20.223 → 20.339 | 0.184 | 0.508 |
| Room | First | 38.700 → 38.911 | 30.356 → 30.461 | 14.026 → 13.928 | 0.390 | 0.625 |
| Room | Second | 39.511 → 39.405 | 29.828 → 29.647 | 13.572 → 13.933 | 0.414 | 0.624 |

The forest gained FPS in both orders. Room results split. The trial
waited synchronously 1,083–1,123 times in the forest and 2,881–2,910
times in the room. The control had no synchronous uniform waits.
This led us to test early checks only for programs that had already
encountered a wait.

### Predicting uniform waits by program

A second trial recorded a bit in a 256-byte table when copying a
uniform required a synchronous GPU wait. The bit came from a hash of
the two program handles. Subsequent draws with that bit set used the
early check. Reused handles and collisions could add unnecessary early
checks. Draw recording still checked every copied range.

We trained another executable with both settings on both routes.
The six translated libraries and guest library matched the previous
experiment by hash. Both builds applied compiler feedback without
warnings. One forest training run compiled a shader. None of the
measured runs did. Values show normal → selective early checks.

| Route | Selective ran | FPS | p95 ms | Replay ms/frame | Deferred uniform reads |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 36.056 → 36.712 | 39.570 → 38.258 | 20.932 → 20.335 | 579 → 559 |
| Forest | First | 37.102 → 36.978 | 36.998 → 35.721 | 20.139 → 20.338 | 579 → 574 |
| Room | First | 38.986 → 38.881 | 30.342 → 30.305 | 13.828 → 13.831 | 1,622 → 1,616 |
| Room | Second | 38.889 → 39.219 | 30.793 → 30.132 | 13.855 → 13.569 | 1,633 → 1,629 |

Selective checks left one synchronous uniform wait per forest run and
none in the room. Forest p95 improved by about 1.3 ms in both orders.
FPS and replay time moved in opposite directions between orders on
both routes.

We repeated each setting once with `ECHORA_GPU_TIME=1`. Early time
combines program and dependency checks. The draw timer includes
program lookup and binding uniform buffers. Times are ms/frame.

| Route | Early checks | Early time | Draw program | Bind uniforms | All drawing | Early + drawing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 1,094,255 → 59,948 | 2.495 → 0.080 | 0.171 → 1.635 | 0.790 → 1.385 | 13.158 → 15.567 | 15.653 → 15.647 |
| Room | 1,357,311 → 19,371 | 1.695 → 0.038 | 0.100 → 1.115 | 0.472 → 0.879 | 8.245 → 9.858 | 9.940 → 9.896 |

Most of the work moved into the draw. The combined saving was under
0.05 ms/frame on both routes. We kept the original policy and added
a test that exercises the draw-time fallback on adjacent bytes with
and without an outstanding GPU write.

Across both trials and the four timing runs, all 24,000 measured
intervals exceeded 16.667 ms. Both checkpoint hashes matched.
There were no skipped GPU operations, stale submissions, sync
timeouts or double dispatches.

### Reusing resolved graphics programs

After a present, shader flush or change of vertex attributes the
runtime still resolves the vertex and fragment programs and looks
up both translations. It can now reuse the resulting immutable pair
instead of allocating both arrays, recounting descriptors and creating
another shared object. The earlier memo still requires the same
attribute snapshot. Mesh draws keep their own path.

The first version held one program per pair of translated stage
addresses. It retained both stages so their addresses stayed valid.
A hit also required matching shader keys, vertex formats, stage
arguments and layouts. A mismatch replaced the entry. After 2,048
distinct pairs the next miss cleared the table. Draws kept their
own references. We later [retained more than one format per pair](#keeping-four-program-variants-per-shader-pair).

We ran the [program pair benchmark](development.md#timing-graphics-program-allocations)
on CPU 4 with the host's glibc 2.44. Each batch cycles through 512
distinct vertex/fragment pairs 64 times. These synthetic stages
have no descriptors. The table gives median ns per program from 16
alternating pairs after two warmups. The last two columns use a
16 MiB trim threshold to check [allocator sensitivity](#storing-translated-stages-inside-graphics-programs).

| Formats changing | Fresh | Reuse | Fresh, 16 MiB | Reuse, 16 MiB |
| --- | ---: | ---: | ---: | ---: |
| None | 274.34 | 40.52 | 82.66 | 40.08 |
| Every fifth pair | 275.02 | 49.85 | 83.85 | 49.18 |
| Every pair | 273.67 | 76.52 | 82.60 | 76.10 |

Reuse won all 16 pairs in each case. The last row replaces all
programs. The cache spreads the release of those objects across the
following round. These times exclude shader lookups and rendering.

For gameplay we used default allocator settings, 100 items per
submission and warm shaders. The trained `5dd6565d` control and trial
used the same six translated libraries and guest library. Both
applied feedback from both routes without warnings. Values show
control → trial.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 36.610 → 36.955 | 35.915 → 37.335 | 20.432 → 20.397 | 8.364 → 8.310 |
| Forest | First | 37.219 → 36.602 | 35.950 → 40.045 | 20.101 → 20.658 | 8.286 → 8.188 |
| Room | First | 38.388 → 38.265 | 30.643 → 31.180 | 13.891 → 13.406 | 8.514 → 8.249 |
| Room | Second | 38.218 → 38.582 | 30.900 → 30.309 | 13.515 → 13.328 | 8.340 → 8.209 |

Time per draw fell in all four comparisons. FPS changed direction
with run order. Both forest p95 times increased. In the slower
forest trial draw count rose from 1,099,898 to 1,141,739. We kept
the change for lower setup cost. These results do not establish an
increase in gameplay FPS.

A separate diagnostic build reconstructed each hit and compared
shader keys, the pipeline key, both stage identities, both entries
and layouts, and uniform and texture counts. It reused the trial
profile with 85 warnings. We excluded these runs from timing.
The table counts calls after the first program memo missed in the
measured windows. Format misses can also differ in other fields.

| Route | Verified hits | Absent pair | Format miss | Other miss | Hit rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 360,198 | 74 | 81,478 | 976 | 81.36% |
| Room | 502,089 | 15 | 93,940 | 6 | 84.24% |

All reconstructed hits matched. Across the eight timed and two
diagnostic runs all 12,000 intervals exceeded 16.667 ms. No GPU
operations were skipped, no submissions were stale, no sync timed
out and no thread was dispatched twice concurrently. Both checkpoint
hashes matched.

### Keeping four program variants per shader pair

The single-entry cache missed on 175,418 format changes across the
two earlier diagnostic runs. We tried adding all 32 vertex formats
to the hash key. That helped when every pair alternated between
formats but slowed stable lookups. A second design kept the original
two stage addresses as the key and compared up to four programs in
insertion order, newest first. A fifth distinct variant displaces the
oldest. Hits do not move entries. The global limit remains 2,048
programs with a full clear on the next miss at the limit.

For each [program pair benchmark](development.md#timing-graphics-program-allocations)
we took the median of the 16 reuse batches on CPU 4. We reversed the
order of the three executables on alternate passes and discarded two
warmup passes. The table gives median ns per program over ten passes.
The four-slot design beat the single-entry control in all ten passes
for each workload.

| Formats alternating | Single entry | Formats in key | Four slots |
| --- | ---: | ---: | ---: |
| None | 40.03 | 52.97 | 33.21 |
| Every fifth pair | 49.21 | 55.39 | 35.62 |
| Every pair | 76.14 | 62.02 | 39.86 |

We compared the trained `9016f4e3` control with the four-slot build.
Both used fresh host feedback from the same routes, the same six
translated libraries and guest library, warm shaders and 100 items
per submission. Values show single entry → four slots.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 36.527 → 37.027 | 37.983 → 36.264 | 20.805 → 20.284 | 8.445 → 8.353 |
| Forest | First | 37.308 → 36.871 | 36.148 → 36.393 | 20.395 → 20.466 | 8.363 → 8.431 |
| Room | First | 38.486 → 38.613 | 30.836 → 30.697 | 13.870 → 14.134 | 8.513 → 8.677 |
| Room | Second | 38.397 → 37.368 | 30.672 → 31.387 | 13.602 → 13.509 | 8.400 → 8.391 |

Both FPS differences reversed with run order. The slower room trial
spent 3.432 ms/frame waiting on mapped read markers against 3.345
for the control. Guest thread 85 waited 2.248 ms/frame for the
machine lock against 1.844. These waits can overlap. The runs give
no clear evidence of a gameplay speedup.

In a separate diagnostic build we ran the old cache alongside
the new one on identical requests and constructed a fresh program
on every call. We checked the shader and pipeline keys, stage
identities, entries, layouts and descriptor counts. The diagnostic
build reused the four-slot profile with 56 warnings. Its timings are
excluded above. All 1,020,999 results matched fresh construction.

| Route | Requests | Single hit rate | Four-slot hit rate | Format misses recovered | Other misses recovered | Hits lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 436,158 | 80.87% | 99.63% | 80,877 | 974 | 0 |
| Room | 584,841 | 83.87% | 99.57% | 91,825 | 6 | 0 |

The fourth slot supplied 9,988 forest hits and 1,829 room hits.
We kept the four slots for the reduction in repeated program setup.
The measured windows had 4,100 misses combined against 177,782
with one slot. Across eight timed and two diagnostic runs all 12,000
intervals exceeded 16.667 ms. Both checkpoint hashes matched. No GPU
operations were skipped, no submissions were stale, no sync timed out
and no thread was dispatched twice concurrently.

### Shader comparison overlap and prefetch distance

A private trace recorded the guest range and alignment for each
[shader window comparison](#comparing-shader-windows-on-avx2) over
60 presents from 4,160 in the forest and 4,600 in the room. All
58,626 comparisons matched. Each used a prefix of the saved window
with the built-in translator. We merged the ranges within each
submission to estimate how many bytes were checked more than once.

| Route | Comparisons | Bytes/frame | Repeated bytes/frame | Guest starts aligned to 64 bytes |
| --- | ---: | ---: | ---: | ---: |
| Forest | 31,394 | 5,676,380 | 256 | 100% |
| Room | 27,232 | 4,263,520 | 256 | 100% |

Even merging all ranges in each present would remove less than
0.04% of the bytes. Writes between submissions can change the code,
so the runtime still compares each window on first use per submission.

A local AVX2 harness replayed the sizes and order against matching
synthetic buffers on CPU 4. It kept guest offsets within a page and
reference offsets within a cache line. It used separate allocations
for the two sides and repeated the trace without intervening draws.
We tested prefetching both lines of each 128-byte group on both sides
at distances of 1, 2, 4, 8, 12 and 16 groups. We reversed the order
each pass and dropped two warmups before 16 measured passes.

Eight groups ahead was fastest on both routes, reducing the median
from 116.2 to 114.5 µs per forest frame and 88.9 to 87.5 µs per room
frame. Aligning only the reference to 64 bytes saved under 1 µs per
frame. Neither result justifies extra work in the shared comparison
loop. These timings exclude cache pressure from other frame activity.

### Storing translated stages inside graphics programs

A graphics program owns two arrays, one for translated stage
references and one for entries and layouts. Vertex programs use two
slots and mesh programs use two or three. We tested fixed capacity
storage for three slots using the [program allocation benchmark](development.md#timing-graphics-program-allocations)
on glibc 2.39.
We pinned both builds to CPU 4 and reversed the order each pair.
After two warmup pairs each cell gives the median batch time in ms
for 16 pairs. The controls were measured separately for each trial.

| Inline arrays | Default control | Default trial | 16 MiB trim control | 16 MiB trim trial |
| --- | ---: | ---: | ---: | ---: |
| Both | 2.736 | 11.220 | 2.720 | 2.403 |
| Stage references | 2.741 | 8.780 | 2.728 | 2.305 |

Both changes lost all 16 pairs with default allocator settings.
With `MALLOC_TRIM_THRESHOLD_=16777216` they won 16 and 12 pairs
respectively. This workload releases 512 programs together and
immediately allocates another batch. It exposes sensitivity to heap
trimming. Real draws mix these allocations with other activity.
We kept the existing storage and tested the allocator separately.

### Allocator settings during gameplay

We tested the original program storage on the glibc 2.44 host. All
runs used the same trained `5dd6565d` executable, warm shaders, both
route presets and 100 items per submission. Each pair shows the
default → trial. We set each variable only for the benchmark command.
Peak resident memory and minor faults come from Linux
`getrusage(RUSAGE_CHILDREN)` in a fresh parent for each run. Those
values include startup and loading. Peak memory reports the largest
child maximum. FPS, p95 and replay use only the measured intervals.

First we set `MALLOC_TRIM_THRESHOLD_=16777216`.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | Peak MiB | Minor faults (M) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Second | 36.933 → 34.687 | 36.313 → 44.934 | 20.337 → 21.392 | 10,325 → 10,091 | 3.418 → 6.536 |
| Room | First | 38.303 → 36.914 | 30.718 → 32.219 | 13.237 → 13.794 | 10,143 → 9,961 | 2.884 → 6.408 |
| Forest | First | 36.618 → 35.432 | 40.874 → 39.248 | 20.425 → 21.004 | 10,324 → 10,120 | 2.857 → 7.187 |
| Room | Second | 38.244 → 37.047 | 30.566 → 32.518 | 13.307 → 13.534 | 10,144 → 9,960 | 2.851 → 6.163 |

The trial used less peak memory in all four pairs but incurred
3.1–4.3 million additional minor faults per run. FPS dropped by
1.19–2.25 in the forest and 1.20–1.39 in the room. The whole-run
fault counts cannot identify which phases slowed.

Next we left trimming at the default and set
`GLIBC_TUNABLES=glibc.malloc.tcache_count=128`. On the host the
last three batches of the program benchmark took 6.33–6.53 ms with
this setting and 8.75–8.77 ms with an explicit count of seven.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | Peak MiB | Minor faults (M) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Second | 37.419 → 36.821 | 36.776 → 36.761 | 20.338 → 20.269 | 10,285 → 10,412 | 2.907 → 2.979 |
| Room | First | 38.320 → 38.992 | 31.018 → 29.973 | 13.347 → 13.669 | 10,253 → 10,211 | 2.961 → 2.975 |
| Forest | First | 37.265 → 37.205 | 35.322 → 36.190 | 20.022 → 20.446 | 10,276 → 10,306 | 2.988 → 2.926 |
| Room | Second | 38.265 → 38.228 | 31.432 → 30.803 | 13.425 → 13.693 | 10,161 → 10,172 | 2.925 → 2.921 |

The larger thread cache lost FPS in both forest pairs. One room
pair gained 0.672 FPS, but the other lost 0.037 FPS and replay took
longer in both. We kept the default settings. Across the two tables
all 19,200 intervals exceeded 16.667 ms. Both checkpoint hashes
matched. No GPU operations were skipped, no submissions were stale,
no sync timed out and no thread was dispatched twice concurrently.

### Comparing system allocators

We ran the same trained `88f2f8a2` executable with adaptive submissions
and warm shaders. Each trial preloaded a local Linux library only for
the launcher and its children. The control used glibc. Each row shows
one pair, control → trial, with the same whole-run resource accounting
as [the glibc settings test](#allocator-settings-during-gameplay).

| Trial | Route | Trial ran | FPS | p95 ms | Replay ms/frame | Peak MiB | Minor faults (M) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| mimalloc 2.1.2 | Forest | Second | 36.544 → 35.945 | 37.649 → 42.019 | 20.553 → 20.494 | 10,268 → 10,275 | 2.843 → 5.250 |
| mimalloc 2.1.2 | Room | First | 39.133 → 36.689 | 29.822 → 32.698 | 13.652 → 13.653 | 10,156 → 10,077 | 2.864 → 5.560 |
| jemalloc 5.3.0 | Forest | First | 37.006 → 36.920 | 36.207 → 38.451 | 20.327 → 19.834 | 10,326 → 10,235 | 2.918 → 6.025 |
| jemalloc 5.3.0 | Room | Second | 38.891 → 38.335 | 30.407 → 30.818 | 13.788 → 13.172 | 10,169 → 10,044 | 2.951 → 5.632 |

Jemalloc reduced replay time on both routes. Neither library improved
FPS or p95 in these pairs. Both incurred at least 2.4 million extra
minor faults per run. Major faults varied widely, including 18,398
in the first forest control, so these single pairs only screen for a
promising change. We kept the system allocator.

### Matching single-slot command names during replay

The [single-slot path](#single-slot-binding-replay) first removed the
command buffer prefix and then checked for a texture, uniform, storage
or vertex buffer binding. We tried matching the complete name first
and only stripping the prefix for other commands. The trial also
accepted short names and kept the same per-command budget, descriptor
epoch and logging paths.

We ran the [queue benchmarks](development.md#timing-queued-bindings)
on CPU 4 in alternating order. Each batch replayed 65,536 commands
(64,000 for packed state). We took the median of the last ten of
13 batches for each workload in each process, discarded two
warmup pairs and used 16 measured pairs. Times below are medians in
ms per batch. The final column uses the median of the paired savings.

| Commands | Control ms | Trial ms | Faster pairs | Saving |
| --- | ---: | ---: | ---: | ---: |
| Single-slot mix and scissors | 0.830 | 0.763 | 16 | 8.72% |
| With program changes | 0.878 | 0.828 | 16 | 5.78% |
| With vertex buffers | 0.822 | 0.744 | 16 | 9.69% |
| Packed raster state | 2.359 | 2.405 | 2 | −1.69% |
| Fresh snapshots | 2.454 | 2.529 | 0 | −3.14% |
| Snapshots used twice | 2.265 | 2.295 | 0 | −1.34% |
| Same snapshots throughout | 1.937 | 1.924 | 16 | 0.63% |

We compared the trial to the trained `5dd6565d` control with 100 items
per submission. The trial included the depth tracing correction from
`6ab46521` with logging off. Both used fresh host feedback from both
routes, identical translated and guest libraries and warm shaders.
Values show control → trial.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 36.674 → 37.340 | 39.817 → 35.886 | 20.555 → 20.334 | 8.273 → 8.338 |
| Forest | First | 36.550 → 35.670 | 40.373 → 39.984 | 20.475 → 21.294 | 8.256 → 8.808 |
| Room | First | 38.100 → 38.602 | 31.107 → 30.582 | 13.376 → 13.652 | 8.213 → 8.441 |
| Room | Second | 38.783 → 38.311 | 30.295 → 31.032 | 13.450 → 13.793 | 8.307 → 8.499 |

The FPS difference reversed on both routes. The first forest trial
issued 1,102,539 draws against 1,127,003 for the control. Time per
draw increased in all four pairs and replay took longer in three.
All 9,600 intervals exceeded 16.667 ms. Both checkpoint hashes matched.
No GPU operations were skipped, no submissions were stale and no sync
timed out. No thread was dispatched twice concurrently. We kept the
original decoder.

We then ran the same paired CPU procedure with seven single-slot
commands in every 16. This approximates the binding share in the
earlier profiles. We chose the remaining commands to exercise state
changes. The trial lost all 16 pairs, with a median paired slowdown
of 3.83% (1.613 → 1.677 ms per batch). This mixed case can expose
regressions hidden by the binding-heavy benchmark. It cannot predict
the cost of draws, GPU waits or guest execution.

### Recording and replaying render targets

The recorder allocated separate arrays for texture handles, view
pointers, resolved levels and layers, and formats. The trial allocated
the final record once, resolved the pointers in place and reused the
queue's three color arrays across target changes. A separate lookup
table decoded the first 256 NVN format codes once. Higher codes still
use the name decoder. ASTC selection remains separate.

We ran the [render target benchmark](development.md#timing-render-target-changes)
on CPU 4. Both builds used optimization level 3 for the runtime and
GPU crates with debug assertions off. After two warmup pairs we used
16 measured pairs in alternating order. The table gives median ns per
operation. A format check classifies all fragment outputs for one draw.

| Targets | Phase | Control ns | Trial ns | Faster pairs |
| ---: | --- | ---: | ---: | ---: |
| 1 | Record | 172.17 | 49.33 | 16 |
| 1 | Replay | 47.52 | 22.84 | 16 |
| 1 | Formats | 8.14 | 4.45 | 16 |
| 4 | Record | 222.88 | 50.41 | 16 |
| 4 | Replay | 57.34 | 31.57 | 15 |
| 4 | Formats | 28.61 | 10.99 | 16 |
| 8 | Record | 302.33 | 85.03 | 16 |
| 8 | Replay | 76.02 | 48.12 | 16 |
| 8 | Formats | 56.34 | 21.56 | 16 |

The recording benchmark uses null view pointers. Nonzero views also
require property lookups. The format test uses explicit view formats.
A draw inheriting the texture format still needs the target shape.

For gameplay we trained the host profile for each build on the same
two routes. Both the `5dd6565d` control and trial applied their profiles
without warnings. The trial training runs counted roughly 6.37 million
Vulkan format lookups in the forest and 4.83 million in the room,
including loading. All six translated libraries and the guest library
matched by hash. Both builds used 100 items per submission. Values
show control → trial.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | First | 36.954 → 36.648 | 35.742 → 36.341 | 20.361 → 20.682 |
| Forest | Second | 36.645 → 36.169 | 39.769 → 44.161 | 20.566 → 20.591 |
| Room | Second | 38.581 → 38.536 | 30.450 → 30.723 | 13.299 → 13.498 |
| Room | First | 37.799 → 38.876 | 31.071 → 30.271 | 13.195 → 13.592 |

Both forest pairs lost FPS. Replay took longer in all four comparisons.
We dropped the format table and tested allocation changes alone.

We trained a fresh host profile for the allocation-only build. The first
forest control compiled three programs from SPIR-V in 301 ms and had
a 334 ms frame (36.158 FPS against 36.801 for the trial). We repeated
that pair in the same order. All pairs below used warm caches.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | First | 37.248 → 36.864 | 35.982 → 36.404 | 20.182 → 20.658 |
| Forest | Second | 36.681 → 36.643 | 40.363 → 38.366 | 20.581 → 20.736 |
| Room | Second | 38.544 → 38.303 | 30.396 → 30.682 | 13.366 → 13.336 |
| Room | First | 38.916 → 38.652 | 30.233 → 30.577 | 13.692 → 13.839 |

The allocation-only trial lost 0.038–0.384 FPS in all four warm
pairs. The differences are small and draw counts vary. Neither
trial showed a repeatable gameplay gain, so we kept the existing
allocation and format paths. Across both tables all 19,200 intervals
exceeded 16.667 ms. There were no skipped GPU operations, stale
submissions, sync timeouts or double dispatches.

The regression test exposed a separate logging issue. When tracing
a depth view the recorder now prints the depth texture handle.
Previously it read the first color view pointer or printed zero.
This diagnostic change is outside the timed trials.

### Recording packed raster state directly

We sampled every 31st attempt per host thread in the recorder, timing
successful calls on guest threads 1 and 62–72. We used the same windows,
submission limit and [gap definitions](#foreground-recording-between-replay-pieces)
as above. A separate mask per microsecond reproduced all gap totals.
The forest supplied 81,482 samples and the room 76,530. The sampling
build had 61 control flow mismatches with the host profile.

Times below are sums of elapsed microseconds per frame scaled by 31.
The solo columns select calls starting in a long interior gap with one
foreground guest run, outside pre-waits and other traced NVN calls.
Sums include timing overhead, contention and descheduling. Concurrent
calls overlap, and the periodic sample can favor particular sequences.

| Sample | Forest | Forest solo | Room | Room solo |
| --- | ---: | ---: | ---: | ---: |
| All successful calls | 5,910 | 77 | 6,333 | 944 |
| Buffer initialization and finalization | 1,741 | 0.8 | 2,376 | 3.5 |
| Five packed state binds | 260 | 4.8 | 273 | 97.6 |

Buffer lifetime calls led overall, but just four forest and twenty
room samples started in solo intervals. The five packed state binds
had 69 and 1,411 samples there. We tested classifying blend, color,
channel mask, depth/stencil and polygon bindings when caching a thunk.
Each bind still reads its four or eight bytes from guest memory at
record time. Logging uses full capture.

We alternated [recording benchmarks](development.md#timing-register-command-recording)
on CPU 4. Each comparison used two warmup pairs and 16 measured pairs.
Times are median milliseconds per 65,536 commands. The first trial
created a common command before checking whether to read packed state.
The second gave register commands and packed binds separate branches.

| Batch | First control | Common command | Second control | Separate branches | Second trial faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Register | 1.837 | 2.365 | 1.837 | 1.824 | 13 |
| Counter and state | 1.826 | 2.361 | 1.825 | 1.815 | 13 |
| Packed | 3.986 | 3.152 | 3.976 | 2.709 | 16 |
| Array | 5.636 | 5.448 | 5.577 | 5.322 | 16 |

Only the separate branches advanced to gameplay. The same executable
chose full capture or the shortcut at thunk classification. It reused
the host profile with 178 control flow mismatches. All six translated
libraries matched by hash. Both paths submitted up to 100 items per
batch. Values show control → shortcut.

| Route | Shortcut ran | FPS | p95 ms | Replay ms/frame | Draws |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 35.518 → 36.531 | 39.934 → 37.025 | 21.055 → 20.701 | 1,110,371 → 1,093,913 |
| Forest | Second | 35.868 → 35.704 | 38.939 → 41.482 | 20.937 → 21.260 | 1,102,869 → 1,131,420 |
| Room | Second | 38.352 → 37.861 | 30.897 → 30.864 | 13.715 → 13.761 | 1,376,763 → 1,374,194 |
| Room | First | 38.363 → 38.076 | 30.584 → 30.776 | 14.000 → 13.718 | 1,373,780 → 1,372,916 |

The shortcut cut the isolated packed batch by 32%. In the forest
the faster run in each pair also issued fewer draws. Both room pairs
lost FPS. We dropped the shortcut and retained the benchmark and
page-boundary tests. Across the eight runs all 9,600 intervals exceeded
16.667 ms. Both checkpoint hashes matched. No run reported skipped GPU
operations, stale submissions, sync timeouts or double dispatches.

### Comparing four 32-bit lanes together

In a local build we sampled every 4,093rd call per host thread to
each of three shared helpers for integer vectors, unary floating-point
vectors and multiple-register transfers. We used present progress
messages to select the benchmark windows. Signed minimum and maximum
on four words accounted for 4,632 of 13,351 samples in the forest
and 12,663 of 34,474 in the room. These fractions cover only the
three sampled helpers.

For 32-bit elements we now select the comparison once per vector
and operate on four fixed-width chunks. The compiler emitted packed
minimum, maximum and comparison instructions on the Ryzen 7 5800X3D.
The lane implementation remains the reference for 11,520 checks of
source and destination aliasing, signed limits, comparison masks,
upper bits and the cumulative saturation flag.

We timed 500,000 calls per operation through the actual guest shared
libraries on CPU 4. The benchmark cycled through 31 source registers
and summed each output. After two warmup pairs, all 12 alternating
pairs favored the new comparisons and the sums matched. Times include
the loop and checksum.

| Operation | Previous ns/call | Packed ns/call |
| --- | ---: | ---: |
| Signed minimum | 28.59 | 6.30 |
| Signed maximum | 27.45 | 6.31 |
| Equal | 27.34 | 6.48 |
| Signed greater | 27.34 | 6.46 |
| Signed greater or equal | 27.35 | 6.68 |
| Add (unchanged path) | 27.33 | 26.72 |

Only the guest shared library changed between the Radeon runs.
Throughput divides total guest instructions by total guest execution
time for threads 1 and 62–72. Timing columns show previous → packed.

| Route | Packed ran | FPS | p95 ms | Foreground instructions/µs | Threads 68–72 instructions/µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 34.811 → 34.696 | 40.738 → 40.687 | 245.51 → 246.15 | 336.98 → 340.00 |
| Forest | Second | 34.703 → 34.362 | 39.910 → 40.954 | 243.37 → 244.09 | 338.12 → 342.20 |
| Room | Second | 35.137 → 35.304 | 33.715 → 33.861 | 264.10 → 265.37 | 341.33 → 351.61 |
| Room | First | 35.547 → 36.455 | 33.112 → 31.581 | 268.87 → 273.16 | 349.94 → 358.01 |

We kept the change for faster shared operations and higher foreground
throughput in all four pairs. Both forest runs lost FPS. Both room runs
gained FPS, though the last packed room run included a 452.881 ms
interval at present 4,372. Its cause is unknown. The installed runner
remains unchanged. All 9,600 intervals exceeded 16.67 ms. Both saves
matched their hashes. No run skipped GPU operations, used stale
submissions or timed out on synchronization.

### Reading cached decoder output before locking

The [lock traces](#scratch-page-order-and-machine-lock-waits) prompted
a trial prefetching each immutable 1 MiB output chunk before the
checked guest write. We ran the scratch mapping test through the same
shared library on CPU 4, rotating among no prefetch and T0 hints at
64, 128 or 256 byte intervals. Each variant had 150 measured cycles.
With one source buffer the median sum of write durations went from
222 µs to 219–220 µs. Including prefetch raised the duration from
222 µs to 234–264 µs. Rotating among 20 buffers raised the baseline
to 371 µs and the prefetch cases to 386–423 µs including hints.
The decoder keeps its original write path.

### Transferring multiple vector registers

The shared SIMD helper now copies consecutive registers directly
for LD1/ST1. For interleaved transfers, each register takes one
column of fixed-width elements. Each instruction still makes a
single checked guest memory access. Tests cover the 53 valid
combinations of register count, interleave, element size and vector
width in both directions. They check unaligned page crossings,
register wraparound, clearing upper bits and adjacent bytes. Separate
range fault tests check that neither registers nor memory change.

The [shared library benchmark](development.md#timing-shared-vector-operations)
ran on CPU 4. All 12 alternating pairs agreed on checksums and favored
the new helper for each case. Times are median ns/call.

| Layout | Previous load | New load | Previous store | New store |
| --- | ---: | ---: | ---: | ---: |
| Four interleaved registers of four words | 120.63 | 19.93 | 46.31 | 15.44 |
| Three interleaved registers of two words | 52.16 | 15.42 | 26.52 | 12.78 |
| Four consecutive registers of four words | 120.25 | 18.47 | 48.41 | 12.20 |
| One register of eight bytes | 66.84 | 11.33 | 27.33 | 7.51 |
| Two interleaved registers of eight halfwords | 135.01 | 15.74 | 47.44 | 14.72 |

The control used the [packed comparisons](#comparing-four-32-bit-lanes-together)
from `170e014f`. The same runner and six translated libraries loaded
the two versions of the guest library. The last column sums guest
execution on threads 1 and 62–72. The threads run concurrently.

| Route | New ran | FPS | p95 ms | Foreground CPU ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | First | 35.040 → 34.946 | 38.021 → 37.687 | 73.846 → 72.724 |
| Forest | Second | 34.284 → 33.998 | 41.715 → 45.344 | 75.012 → 73.708 |
| Room | Second | 35.756 → 36.016 | 33.258 → 33.223 | 70.317 → 69.314 |
| Room | First | 35.705 → 36.107 | 33.260 → 32.551 | 69.408 → 68.918 |

We kept the change for consistent CPU savings. Forest FPS fell in
both comparisons and room FPS rose in both. All 9,600 intervals
exceeded 16.67 ms. Checkpoint hashes matched. The eight runs reported
zero skipped GPU operations, stale submissions and sync timeouts.
The installed runner remains unchanged.

### Reusing draw setup after the uniform dependency check

Replay resolves the shader program to check for unfinished uniform
writes. We tried passing that program and its decoded vertex layout to
the same draw when its inputs were ready. A wait or queue handoff
discarded the result. The change applied to the shared NVN path.

We rebuilt all 1,111 regions at `7866cfd5` and checked that the code and
read-only data matched across all six bundles in both builds. The trial
used fresh host profiles from both routes. We reversed the order of
each pair for the second pass. Each cell lists control → trial.

| Route | Pass | FPS | Replay ms/frame | p95 ms |
| --- | --- | ---: | ---: | ---: |
| Forest | 1 | 34.647 → 34.399 | 22.035 → 22.029 | 41.491 → 39.600 |
| Forest | 2 | 35.357 → 34.996 | 21.500 → 21.507 | 37.860 → 40.298 |
| Room | 1 | 35.394 → 36.416 | 14.152 → 14.203 | 33.439 → 32.916 |
| Room | 2 | 35.805 → 35.483 | 14.254 → 14.223 | 32.874 → 33.317 |

The room gain reversed and the forest slowed both times. Replay time
changed by at most 0.051 ms per frame. We kept the existing code.
Every measured interval exceeded 16.667 ms. No run reported skipped
GPU operations, stale submissions or sync timeouts.

### Vector square roots on positive normal inputs

The [operation samples](#comparing-four-32-bit-lanes-together) included
1,695 two-lane square roots and 1,056 reciprocal square-root estimates
in the forest, and 3,202 and 1,713 in the room. We tested a shared
helper that checked all active lanes for positive normal inputs before
computing the result. It squared each root in double precision to check
the inexact flag and used the existing estimate table for FRSQRTE.
Other inputs used the general path. Scalar comparisons of values and
flags covered every normal exponent and table bucket, exceptional
inputs and inactive lanes.

The [library benchmark](development.md#timing-shared-vector-operations)
used CPU 4 and alternating order. All 12 measured pairs had matching
checksums and flags and favored the trial. Times are median ns/call.

| Operation | Lanes | Control | Trial |
| --- | ---: | ---: | ---: |
| FSQRT | 2 | 22.28 | 10.36 |
| FSQRT | 4 | 32.65 | 12.04 |
| FRSQRTE | 2 | 20.77 | 10.43 |
| FRSQRTE | 4 | 30.08 | 12.30 |

Only the guest shared library changed for gameplay. Each cell shows
control → trial. Foreground time sums guest execution on threads 1
and 62–72, which can overlap.

| Route | Trial ran | FPS | p95 ms | Foreground ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | First | 35.421 → 34.999 | 39.021 → 37.992 | 72.820 → 73.789 |
| Forest | Second | 35.299 → 35.078 | 38.678 → 38.293 | 73.351 → 73.720 |
| Room | Second | 35.736 → 35.728 | 32.889 → 32.963 | 70.077 → 69.215 |
| Room | First | 36.011 → 36.184 | 33.073 → 32.583 | 68.997 → 68.231 |

We retained the benchmark and dropped the implementation. Foreground
time improved in the room but increased in the forest, where both runs
also lost FPS. All 9,600 intervals exceeded 16.667 ms. Both checkpoints
matched their hashes and all runs reported zero skipped GPU operations,
stale submissions and sync timeouts.

### Large pages for shared guest memory on Linux

Two [comparison functions](#checking-both-page-offsets) accounted for
2,158 of 7,867 host samples on guest thread 85 in the forest and 3,882
of 17,028 in the room after the rebuild at `7866cfd5`. In the hotter
function three instructions immediately after 64-bit guest loads
accounted for 581 and 1,054 samples respectively. These samples alone
cannot distinguish address translation costs from data cache misses or
other delays. Both guest views had a base misaligned for 2 MiB pages.

In an isolated test Linux promoted all 32 MiB of a shared memfd with
`MADV_COLLAPSE`. We then aligned the guest view in a private build and
used `mincore` to select fully resident 2 MiB spans of writable guest
RAM. We scanned mappings once in ascending or descending address order,
visiting spans within each mapping from low to high. Ascending runs
stopped at 1,536 spans and descending runs at 1,024. Scan-only controls
used ascending order. The setup column includes checking residency and
reading process mapping statistics. It occurred before the FPS window
in every run. Mapped sizes are process-wide `ShmemPmdMapped` totals.

| Route | Setup | Promoted spans | Mapped MiB | Setup ms | FPS | Thread 85 instructions/µs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Scan only | — | 0 | 160 | 34.249 | 2,484 |
| Forest | Ascending | 0 | 0 | 401 | 35.054 | 2,460 |
| Forest | Descending | 28 | 56 | 7,524 | 35.077 | 2,489 |
| Room | Scan only | — | 0 | 172 | 35.806 | 2,540 |
| Room | Ascending | 178 | 356 | 275 | 35.862 | 2,634 |
| Room | Descending | 227 | 454 | 4,248 | 35.941 | 2,547 |

We dropped the experiment. The forest FPS increase occurred even when
no pages were promoted. The room gained at most 0.135 FPS in single
runs. Failed requests returned EAGAIN or ENOMEM. We did not establish
why each failed. A concurrent build overlapped part of the forest
scan-only run, so its timing is unsuitable for a speedup claim.
All 7,200 measured intervals exceeded 16.667 ms. The saves retained
their checksums. No run reported skipped GPU work, stale submissions
or sync timeouts.

### Prefetching pointers in comparison loops

After the [guest memory measurements](#large-pages-for-shared-guest-memory-on-linux)
we tried an x86-64 T0 prefetch in two structured comparison loops.
Both loaded a pointer from an indexed table and later used it as the
base of a load. The trial looked up the guest reservation once at loop
entry and checked the pointer against its length before each hint.
We kept guest loads, stores and their permission checks in order.
The first prototype called the address lookup inside the loop.
We moved it out before timing and verified both hints in the assembly.

We collected fresh compiler feedback for the two changed functions on
both routes and retained the existing profiles for other functions.
We refreshed the ordered byte count and checked that only the first
of six translated libraries changed among the executable and shared
libraries. The timed library had no profiling counters. Each cell
shows control → trial. Guest work and rates refer to thread 85.

| Route | Trial ran | FPS | p95 ms | Billion instructions | Instructions/µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 35.044 → 34.122 | 39.413 → 43.901 | 33.54 → 36.93 | 2,509 → 2,657 |
| Forest | Second | 35.042 → 34.490 | 38.387 → 42.968 | 33.61 → 34.97 | 2,526 → 2,564 |
| Room | Second | 35.264 → 35.806 | 33.367 → 33.065 | 71.22 → 68.64 | 2,663 → 2,635 |
| Room | First | 35.547 → 35.587 | 33.250 → 33.147 | 64.20 → 70.42 | 2,428 → 2,671 |

Both forest runs executed more instructions and took longer on
thread 85 despite higher instruction rates. Room FPS gains ranged
from 0.040 to 0.542. We left the translator unchanged. All 9,600
intervals exceeded 16.667 ms. The saves matched their checksums.
No run reported skipped GPU work, stale submissions or sync timeouts.

### Testing 128 items per Vulkan submission

After the [earlier batch size tests](#vulkan-batch-sizes-on-the-saved-routes),
we compared `ECHORA_SUBMIT_ITEMS=128` with the default of 100 on
the [rebuilt translation](#reusing-draw-setup-after-the-uniform-dependency-check).
The same binaries ran all twelve trials. We reversed the order for
the second pair and ran the room before the forest for the third pair.
Each cell shows 100 → 128. Early submissions are the percentage of
all submissions triggered by potential CPU dependencies after bounded
uniform writes. Input wait is total replay time waiting for inputs
across 800 forest or 1,600 room intervals.

| Route | 128 ran | FPS | p95 ms | Replay ms/frame | Submissions/frame | Early % | Input wait s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | First | 34.575 → 35.524 | 38.949 → 39.668 | 22.119 → 21.358 | 18.72 → 16.08 | 29.9 → 35.7 | 0.155 → 0.124 |
| Forest | Second | 35.128 → 35.790 | 38.399 → 37.184 | 21.752 → 21.065 | 18.43 → 16.03 | 29.7 → 36.1 | 0.135 → 0.131 |
| Forest | First | 35.079 → 35.449 | 37.891 → 40.196 | 21.958 → 21.729 | 18.44 → 16.12 | 29.7 → 35.8 | 0.129 → 0.130 |
| Room | Second | 36.096 → 35.943 | 32.526 → 32.894 | 14.168 → 14.253 | 13.36 → 11.84 | 43.7 → 48.5 | 0.659 → 0.884 |
| Room | First | 35.258 → 36.110 | 33.769 → 32.531 | 14.090 → 14.145 | 13.30 → 11.82 | 43.5 → 48.6 | 0.736 → 0.904 |
| Room | Second | 35.354 → 35.262 | 33.113 → 33.264 | 13.914 → 13.971 | 13.34 → 11.84 | 43.5 → 48.6 | 0.742 → 1.035 |

The larger limit saved 0.229–0.761 ms of replay per forest frame
and improved average FPS in all three forest pairs. Forest p95
increased twice. In the room, replay took 0.055–0.085 ms longer
per frame and input waits rose in every pair. Room FPS fell slightly
twice and rose once. Keep 100 as the default. For a draw-heavy scene
where replay exceeds the frame budget, test 128 alongside 100 and
check the effect on scenes with frequent CPU reads of GPU results.
All 14,400 intervals exceeded 16.667 ms. Both saves retained their
checksums. The runs reported no skipped GPU operations, stale
submissions or sync timeouts.

### Adaptive Vulkan batching

The [fixed limit comparison](#testing-128-items-per-vulkan-submission)
favored larger batches in the forest but found longer input waits in
the room. To try adjusting to the workload, set
`ECHORA_SUBMIT_ITEMS=adaptive` when starting the runner. Each renderer
starts at 100 draws or dispatches per submission. Every 128 submissions
it counts how many reached the current limit. At least 72 full batches
select 128 items for the next group. At most 56 select 100. Between
those thresholds the limit stays unchanged. The gap reduces switching
when raising the limit makes full batches less common.

The [early submission minimum](#submitting-bounded-uniform-writes-earlier)
now adapts using the same window. The comparisons below predate that
change. The rule uses no title, address or scene identifiers. It leaves capacity
checks, early submissions for CPU dependencies and synchronization in
place. The setting is read at renderer creation. Numeric limits remain
fixed and the default stays at 100. The profile reset clears reported
counts while the renderer keeps its current limit and history.

The first two pairs per route used the same executable at fixed 100
and adaptive settings in opposite orders. The last pair used the
unmodified runner as the fixed control. We trained the adaptive build
on both routes and verified that all six translated libraries matched
the control in code and read-only data. Expanded gives the percentage
of adaptive submissions that used the 128-item limit. Timing and
submission columns show fixed → adaptive.

| Route | Control build | Adaptive ran | Expanded | FPS | p95 ms | Replay ms/frame | Submissions/frame |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Same | First | 100.0% | 34.187 → 34.921 | 38.775 → 40.887 | 22.489 → 21.592 | 18.50 → 16.05 |
| Forest | Same | Second | 100.0% | 35.507 → 35.790 | 38.142 → 37.858 | 21.413 → 21.350 | 18.39 → 15.96 |
| Forest | Original | First | 100.0% | 34.976 → 35.126 | 39.332 → 38.136 | 21.437 → 21.956 | 18.45 → 15.93 |
| Room | Same | Second | 0.0% | 34.649 → 35.752 | 34.040 → 33.226 | 14.010 → 14.171 | 13.36 → 13.36 |
| Room | Same | First | 1.8% | 36.101 → 36.096 | 33.104 → 33.371 | 14.417 → 14.753 | 13.62 → 13.70 |
| Room | Original | Second | 0.0% | 35.478 → 35.779 | 33.401 → 33.141 | 14.274 → 14.257 | 13.37 → 13.36 |

Forest throughput rose by 0.150–0.734 FPS. Replay time rose in the
comparison with the original build, and p95 increased in the first
pair. Both room runs in the first pair used 100 throughout the measured
window, yet differed by 1.103 FPS. The data support a reduction in
forest submissions. They do not establish a room speedup or a benefit
on other titles. All 14,400 timed intervals exceeded 16.667 ms. Both
checkpoint hashes matched. No timed run reported skipped GPU work,
stale submissions or synchronization timeouts.

### Submitting bounded uniform writes earlier

A compute dispatch that writes a bounded range of uniform data
can submit the current batch before a draw needs the result on
the CPU. The ordinary minimum is 32 draws or dispatches. A private
build varied this minimum and counted the number of items already
recorded at each such dispatch. The upper limit stayed at 100.
The CPU still checked the last writer before reading the bytes.

At 32, the forest averaged 5.52–5.58 early submissions per frame
and the room 5.82–5.88. The forest reached 100 items in about 60%
of submissions and the room in about 44%. Values show 32 → trial
in the same executable with warm shaders. Counts and replay time
are per frame. The mapped column sums worker time waiting for
mapped read markers and whole submissions in ms/frame. Workers
can wait concurrently.

| Route | Minimum | Trial ran | Submissions | Mapped | Replay ms | FPS | p95 ms |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 64 | Second | 18.37 → 17.11 | 1.624 → 2.220 | 20.573 → 20.507 | 36.306 → 36.278 | 40.047 → 38.372 |
| Room | 64 | First | 13.39 → 11.79 | 3.932 → 4.629 | 13.788 → 13.576 | 38.770 → 37.850 | 30.321 → 31.382 |
| Forest | 16 | First | 18.52 → 20.25 | 1.932 → 1.476 | 20.796 → 21.191 | 36.602 → 36.255 | 36.599 → 38.731 |
| Room | 16 | Second | 13.38 → 15.33 | 4.238 → 3.591 | 13.374 → 13.751 | 38.448 → 39.423 | 30.789 → 29.839 |
| Room | 16 | First | 13.36 → 15.38 | 4.142 → 3.585 | 13.814 → 13.299 | 38.460 → 39.180 | 30.654 → 30.251 |
| Forest | 16 | Second | 18.52 → 20.17 | 1.833 → 1.418 | 20.480 → 20.904 | 36.783 → 36.257 | 35.869 → 41.232 |

Raising the minimum saved submissions but increased mapped waits.
Lowering it reduced those waits on both routes. Room throughput
rose 0.72–0.98 FPS. Forest replay took about 0.4 ms longer and
throughput fell 0.35–0.53 FPS. These differences motivated testing
the lower minimum only after a window with fewer full batches.

In `ECHORA_SUBMIT_ITEMS=adaptive`, we reused the 128-submission
window from [adaptive batching](#adaptive-vulkan-batching). The minimum
starts at 32. A window with at most 56 full batches at the ordinary
100-item limit selects 16 for the next window. A window with at least
64 full batches restores 32. The expanded limit can make full batches
less common, so returning from 128 to 100 items requires another window
at 100 before selecting 16. Numeric settings and the default keep 32.
Draws still check their input writers and wait for unfinished work.

We trained the new build on both routes in adaptive mode. In the same
executable we compared fixed 100 → adaptive. Every measured adaptive
forest batch used the 128-item limit with the normal minimum. Every
adaptive room batch used the 100-item limit and the lower minimum.
The benchmark counts all submissions under each setting, regardless
of the reason they ended.

| Route | Adaptive ran | Submissions/frame | Mapped ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 18.50 → 16.19 | 2.055 → 2.032 | 36.042 → 36.183 | 38.832 → 39.249 |
| Forest | First | 18.30 → 15.98 | 2.054 → 1.850 | 36.311 → 36.397 | 37.054 → 37.883 |
| Room | First | 13.37 → 15.35 | 3.997 → 3.638 | 38.529 → 39.054 | 30.523 → 29.967 |
| Room | Second | 13.39 → 15.38 | 3.892 → 3.588 | 38.727 → 38.931 | 30.251 → 30.185 |

Forest FPS rose slightly while p95 increased in both orders. Room
FPS and p95 improved even though replay rose from 13.745 to 13.813
and from 13.715 to 14.232 ms/frame. Mapped waits fell by 0.30–0.36
ms/frame in the room.

We also compared the previous adaptive mode at `642c7180` → the
revised adaptive mode. The previous executable trained on both routes
at fixed 100. Both builds used the same guest and translated libraries.
The previous room runs stayed at 100 with the 32-item minimum.
The revised room runs stayed at 100 with the 16-item minimum.

| Route | Revised ran | Submissions/frame | Mapped ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 16.08 → 15.94 | 1.769 → 1.954 | 36.727 → 36.940 | 40.487 → 36.432 |
| Forest | First | 15.92 → 15.94 | 1.884 → 2.108 | 37.114 → 35.860 | 36.290 → 37.799 |
| Room | First | 13.34 → 15.36 | 3.908 → 3.613 | 38.745 → 38.851 | 30.555 → 30.424 |
| Room | Second | 13.36 → 15.40 | 3.879 → 3.385 | 38.484 → 39.315 | 30.606 → 29.749 |

The revised mode reduced mapped waits and improved both FPS and p95
in both room pairs. Forest results varied even though both builds used
the 128-item limit and 32-item minimum throughout. This variability and
the single title tested support keeping the change opt-in. The policy
uses only recent batch counts. It reads no guest identifiers or addresses.

All three release builds applied feedback without warnings. No measured
release window compiled shaders from SPIR-V. Of 33,600 intervals in the
28 release runs, only one met the 16.67 ms budget. The four training
and 28 release runs recorded no skipped GPU operations, stale submissions,
sync timeouts or double dispatches. Both checkpoint hashes matched.
The [submission tests](development.md#repeatable-gameplay-benchmarks)
also checked GPU readback across both early submission thresholds
on the Radeon RX 9070 XT.

### Swapping the renderer at host boundaries

On the x86-64 release build the NVN state occupies 14,168 bytes.
A worker handling a locked renderer call swaps this state with
the machine's entry table and swaps it back after the call. We
tried keeping each in a separate allocation and swapping pointers.
Both runners used compiler feedback from both routes, 100 items
per submission and warm shaders. All seven guest and translated
libraries matched by hash. Values show `05f05b2a` → trial.
Host time covers all host calls under the machine lock in ms/frame.

| Route | Trial ran | FPS | p95 ms | Host time | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 36.705 → 36.150 | 36.985 → 39.196 | 0.819 → 1.017 | 20.968 → 21.036 |
| Forest | First | 36.893 → 36.707 | 35.934 → 36.945 | 1.117 → 1.012 | 20.489 → 20.621 |
| Room | First | 38.811 → 38.739 | 30.432 → 30.328 | 1.125 → 0.865 | 13.699 → 14.020 |
| Room | Second | 38.541 → 38.983 | 30.733 → 30.208 | 1.134 → 1.075 | 13.643 → 13.687 |

Host time fell in three pairs. Both forest trials lost FPS and
increased p95. Room FPS moved in opposite directions. Replay took
longer in all four trials. We kept the original state layout.
All 9,600 intervals exceeded the 60 Hz budget.

With the original layout we then [counted the calls that swap
the renderer](development.md#testing-worker-scheduling). The build
reused the control profile with 49 control-flow mismatches. Use
these runs to locate work only. Both time columns are ms/frame.

| Route | Intervals | Locked renderer calls | Locked renderer time | All host call time |
| --- | ---: | ---: | ---: | ---: |
| Forest | 800 | 1,540 | 0.076 | 1.090 |
| Room | 1,600 | 3,151 | 0.062 | 1.169 |

Fewer than two calls per frame used the swap path on either route.
The entire boundary including scheduling and waiting for the NVN
lock accounted for about 7% and 5% of host call time respectively.
The two training, eight comparison and two measurement runs reported
zero skipped GPU operations, stale submissions, sync timeouts and
double dispatches. Both checkpoint hashes matched.

### One targeted notification per worker wait

On guest threads 1 and 62–72 the [host sampler](codegen-speed.md#select-regions-from-a-local-run)
recorded 1,222 of 17,199 forest samples and 2,052 of 32,871 room
samples at the return from the C library system call wrapper. Stack
words pointed to several callers including the Rust condition variable
wait and the scheduler's worker notification loop.

A worker now sets its bit under the machine lock just before waiting
on its condition variable. The scheduler clears that bit when it
selects the worker for notification. The worker also clears it when
it regains the lock, covering timeouts and spurious wakes. It checks
for runnable work before waiting again. Deadlock detection still uses
all eligible workers, including those whose notification is in flight.
Audio and shutdown still notify all workers.

The first two pairs used [adaptive batching](#adaptive-vulkan-batching)
in opposite orders. The third used the default 100-item limit. Both
builds used compiler feedback from both routes. The code and read-only
data matched in all six translated libraries. Each timing cell shows
the control at `44c532f9` → the new scheduler. Lock time sums the
reported microseconds for parked workers (IDs 10000 and above) per
frame. These counters truncate each interval to whole microseconds.
The last column gives the percentage of targeted notifications avoided.

| Route | Batching | New ran | FPS | p95 ms | Parked lock µs/frame | Avoided |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Forest | Adaptive | First | 35.241 → 34.103 | 39.593 → 47.715 | 134.4 → 39.6 | 71.1% |
| Forest | Adaptive | Second | 35.057 → 35.589 | 40.567 → 40.447 | 125.6 → 34.1 | 71.1% |
| Forest | Fixed | First | 35.348 → 35.338 | 37.660 → 38.197 | 125.2 → 39.1 | 71.3% |
| Room | Adaptive | Second | 34.910 → 35.247 | 33.457 → 33.272 | 129.6 → 28.5 | 71.2% |
| Room | Adaptive | First | 35.019 → 35.480 | 33.495 → 32.991 | 132.6 → 32.9 | 71.2% |
| Room | Fixed | Second | 34.996 → 35.504 | 33.540 → 33.290 | 133.1 → 33.1 | 71.3% |

We kept the change for lower parked lock time in every pair and
higher room FPS in all three. Forest results varied. In the first
pair the new scheduler processed 38,179 more draws across the window.
The first 100 intervals fell from 23.920 to 20.613 FPS and the next
700 from 37.797 to 37.620. The draw count alone cannot explain the
difference. All 14,400 measured intervals exceeded 16.667 ms. No run
reported duplicate guest dispatches, skipped GPU work, stale submissions
or sync timeouts. Both checkpoint hashes matched.

### Checking for work before sleeping

A trial armed a per-worker flag under the machine lock, released
the lock and checked for notification for up to six microseconds
or the remaining timeout, whichever was shorter. A signal before
the worker committed to parking let it skip the sleep. A later
signal used the worker's thread handle to unpark it. The worker
reacquired the machine lock and checked the runnable set after
either path, including timeouts and spurious wakes.

We compared `05f05b2a` → trial at 100 items per submission with warm
shaders and host feedback from both routes. Early wakes count waits
that saw a notification before parking per frame, including broadcasts.
Combined wait sums the time workers spent acquiring the machine lock
at guest boundaries. Workers can wait concurrently.

| Route | Trial ran | Early wakes/frame | Combined wait ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 108.7 | 6.833 → 7.427 | 36.497 → 35.589 | 37.127 → 42.373 |
| Forest | First | 110.1 | 6.943 → 7.307 | 36.603 → 36.345 | 37.952 → 36.982 |
| Room | First | 111.0 | 7.565 → 7.819 | 38.536 → 38.605 | 30.456 → 30.642 |
| Room | Second | 113.5 | 7.617 → 7.804 | 38.570 → 38.557 | 30.722 → 30.564 |

The trial skipped many sleeps but raised combined lock waits in
all four pairs. Both forest runs lost FPS. Room FPS changed by
less than 0.1 in either direction. We dropped the extra polling.
All 9,600 intervals exceeded 16.67 ms. Both checkpoints and all
seven library hashes matched. Neither training nor comparison runs
reported skips, stale submissions, sync timeouts or double dispatches.

### Holding the machine lock until a worker parks

A trial kept the machine lock from a blocking boundary through the
first parked check. Parallel idle dispatch also left deadline lookup
to the parking loop. Both builds used adaptive submissions and host
profiles from both routes. All six translated libraries matched in
code and read-only data. Each cell shows `9be74e6f` → trial.

| Route | Trial ran | FPS | p95 ms | Parked rechecks/frame | Targeted notifications/frame |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 34.439 → 35.297 | 43.475 → 39.206 | 399 → 416 | 368 → 386 |
| Forest | Second | 35.580 → 35.007 | 38.684 → 44.743 | 398 → 417 | 367 → 385 |
| Room | Second | 34.979 → 36.091 | 34.006 → 32.893 | 395 → 417 | 368 → 391 |
| Room | First | 35.694 → 35.546 | 33.085 → 33.039 | 398 → 418 | 371 → 390 |

The second forest comparison included a test build during the control
run. Reversing order changed the sign of both FPS differences. Every
pair showed more notifications and rechecks. We discarded the change
and kept a two-worker test for resuming a timed wait exactly once.
All 9,600 intervals exceeded 16.667 ms. No run reported duplicate
dispatches, skipped GPU operations, stale submissions or sync timeouts.
Both save checksums matched.

### Caching the record filter and grouping command reads

The recorder checks `ECHORA_RECORD_LOG` before taking the register-only
path. In this trial each thread remembered the filter across command
buffers until a replay override changed the debug generation.
A non-Unicode setting still selected full capture. For viewports,
scissors, depth ranges, colors and copy regions we read adjacent words
together when they fit on one page. Across pages the original word
reads preserved the address of the first fault.

We alternated optimized test binaries on CPU 4, discarded two warmup
pairs and took the median of 16 pairs. Caching the filter alone slowed
the [array batch](development.md#timing-register-command-recording)
from 5.303 to 5.732 ms. With grouped reads as well, the following
workloads improved in all 16 pairs. Each batch contains 65,536 calls.

| Workload | Control | Combined | Time saved |
| --- | ---: | ---: | ---: |
| Registers | 1.842 ms | 1.789 ms | 2.9% |
| Counters and state | 1.835 ms | 1.778 ms | 3.1% |
| Arrays | 5.315 ms | 4.776 ms | 10.1% |
| One short recording | 448 ns | 440 ns | 1.8% |

We trained each host build on both routes, kept the same translated
libraries and used 100 items per submission. The second pair reversed
the order on each route. Each cell shows control → trial.

| Route and pair | FPS | p95 frame ms | Main guest ms/frame | Replay ms/frame |
| --- | ---: | ---: | ---: | ---: |
| Forest 1 | 36.044 → 36.392 | 37.525 → 37.285 | 10.776 → 9.962 | 21.133 → 20.580 |
| Forest 2 | 36.031 → 36.423 | 37.404 → 36.641 | 10.387 → 10.271 | 20.857 → 20.716 |
| Room 1 | 36.764 → 35.804 | 31.663 → 32.700 | 8.294 → 8.779 | 14.113 → 13.539 |
| Room 2 | 36.509 → 35.991 | 32.162 → 32.517 | 8.326 → 8.570 | 13.929 → 13.593 |

The checkpoint checksums matched. All 9,600 measured intervals exceeded
16.667 ms. No GPU operations were skipped and there were no stale
submissions or sync timeouts. Replay was faster in each comparison,
but room main thread time and p95 frame time rose in both orders.
These runs cannot separate code layout and compiler feedback effects
from the recorder changes. We kept the array benchmark and left the
runtime unchanged.

### Contention on NVN object tables

Foreground samples in the recorder showed repeated lookups with a
56-byte table entry. We tested two independent changes against
`d9477b79`. The first moved buffer debug labels to a separate map,
kept the pool reference through initialization and inserted each range
through a vacant entry. The second kept the original layout and used
`parking_lot::RwLock` for the registry, command buffer map and property
shards. It left individual command buffer locks and the replay lock alone.

We ran the [buffer benchmark](development.md#timing-concurrent-buffer-calls)
on CPUs 1–6 in alternating order with two warmup pairs and 16 measured
pairs for each trial. Times are median ns per iteration across workers.
The last column counts pairs where the trial took less time.

| Trial | Workers | Control | Trial ns | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Smaller entry | 1 | 352.5 | 358 | 2 |
| Smaller entry | 3 | 470 | 461 | 11 |
| Smaller entry | 6 | 586 | 602 | 0 |
| Table locks | 1 | 353.5 | 346 | 13 |
| Table locks | 3 | 469.5 | 317 | 15 |
| Table locks | 6 | 590.5 | 535.5 | 16 |

Only the lock change advanced to gameplay. Both builds used compiler
feedback from both routes. Code and read-only data matched in all six
translated libraries. Each comparison shows control → trial.

| Route | Batching | Trial ran | FPS | p95 ms |
| --- | --- | --- | ---: | ---: |
| Forest | Fixed | First | 34.279 → 34.793 | 44.728 → 38.882 |
| Forest | Fixed | Second | 35.173 → 34.925 | 38.823 → 39.070 |
| Room | Fixed | Second | 35.319 → 35.474 | 33.556 → 32.889 |
| Room | Fixed | First | 35.223 → 35.719 | 33.167 → 33.245 |
| Forest | Adaptive, sampled | First | 34.669 → 35.134 | 44.009 → 38.353 |
| Room | Adaptive, sampled | Second | 35.690 → 34.913 | 33.193 → 33.566 |

With adaptive batching we sampled guest threads 1 and 62–72. The
share of samples at the return from the C library system call wrapper
fell from 879/15,440 to 774/15,622 in the forest and from 1,822/31,204
to 1,434/30,070 in the room. These samples do not establish
the number of calls or elapsed wait time.

The two faster full forest trials processed 41,061 and 27,928 fewer
draws. Over the final 700 intervals the trial lost all three comparisons
(37.378 → 36.947, 37.540 → 37.130 and 37.661 → 37.389 FPS). Room
results varied. We kept the original locks and buffer layout. All
14,400 intervals exceeded 16.667 ms. No run reported duplicate dispatches,
skipped GPU operations, stale submissions or sync timeouts. Both save
checksums matched.

### Replicating loaded elements across vector lanes

LD1R through LD4R read one element per destination register and
repeat it across that register. The trial specialized the read by
element size and multiplied each element by a constant with a one
in every lane of a 64-bit word. The products occupy disjoint bits.
A 128-bit result uses two copies of the word. A 64-bit result clears
the high half. The entire structure must be readable before any
register changes.

The [shared library benchmark](development.md#timing-shared-vector-operations)
ran on CPU 4 with two warmup pairs and 12 measured pairs in alternating
order. All 32 cases matched checksums and ran faster in all 12 pairs.
Selected median times in ns/call follow. The benchmark includes the
checksum loop over all written registers.

| Instruction | Element bits | Vector bits | Control | Trial |
| --- | ---: | ---: | ---: | ---: |
| LD1R | 32 | 128 | 21.44 | 6.00 |
| LD1R | 64 | 64 | 9.26 | 5.53 |
| LD2R | 16 | 128 | 46.07 | 10.15 |
| LD3R | 32 | 64 | 32.71 | 10.81 |
| LD4R | 8 | 128 | 142.58 | 13.68 |

The runner and all six translated libraries had identical hashes
between builds. Only the guest shared library changed, with the same
exported symbols. Each cell shows `6000b392` → trial.

| Route | Trial ran | FPS | p95 ms | Forest final 700 FPS |
| --- | --- | ---: | ---: | ---: |
| Forest | First | 34.990 → 33.120 | 37.755 → 54.800 | 37.099 → 37.458 |
| Room | Second | 35.348 → 36.093 | 33.501 → 32.752 | |
| Forest | Second | 35.238 → 35.072 | 40.667 → 39.197 | 37.792 → 37.302 |
| Room | First | 35.458 → 35.988 | 33.020 → 32.790 | |
| Forest, sampled | First | 35.077 → 34.466 | 42.654 → 42.170 | 37.878 → 37.217 |
| Room, sampled | Second | 35.576 → 35.005 | 33.353 → 33.526 | |

The sampled runs used adaptive batching. All other runs used the
default 100-item limit. On threads 1 and 62–72, samples in the helper
and its exported wrapper fell from 50/15,332 to 4/15,383 in the forest
and from 125/29,902 to 32/31,205 in the room. The first forest trial
processed 52,509 extra draws and its opening 100 intervals fell from
25.031 to 18.293 FPS. We dropped that implementation after all three
full forest comparisons favored the control.

A second version reads the whole structure at one call site and
selects the element width after the read. On this build the compiled
helper occupied 3,066 bytes, down from 4,739 originally and 3,572 in
the first trial. It also won all 12 pairs for all 32 cases with matching
checksums. Median LD1R time for four 32-bit lanes went from 21.47 to
8.25 ns and LD4R for sixteen byte lanes from 142.40 to 13.46 ns.

| Route | Second version ran | FPS | p95 ms | Forest final 700 FPS |
| --- | --- | ---: | ---: | ---: |
| Forest | Second | 34.818 → 35.203 | 38.756 → 40.460 | 37.059 → 37.832 |
| Forest | First | 34.877 → 35.802 | 41.904 → 37.733 | 37.600 → 38.019 |
| Room | First | 35.542 → 36.437 | 33.168 → 32.445 | |
| Room | Second | 35.468 → 36.140 | 33.375 → 32.577 | |

We kept the second version. Both orders favored it on both routes,
including the final 700 forest intervals. Forest p95 varied. These
pairs cannot isolate the contribution of code placement or changes
in the workload. Across both experiments all 24,000 measured intervals
exceeded 16.667 ms. No run reported duplicate dispatches, skipped GPU
operations, stale submissions or sync timeouts. Both save checksums
matched.

### Integer vector operations on words

We sampled every 4,093rd call per worker to eight shared helpers.
The forest and room windows contained 869 and 2,295 samples of byte
inversion, 933 and 2,122 of four-word equality against zero and 692
and 3,587 of UADDW with low halfword inputs. These counts describe
call frequency. Different operations can take very different times.

The trial inverted a register at once, reused the word comparisons
with a zero operand and rotated the words within each 64-bit half for
REV64. It extended four halfwords for ADDW and wrapped the additions
at 32 bits. ADDW2 selects the upper half of the narrow operand only.
An initial version slowed the two-word CLZ benchmark from 10.81 to
11.56 ns, so the next version also counted leading zeros at fixed
word offsets.

The [integer benchmark](development.md#timing-shared-vector-operations)
used CPU 4 and alternating order. After two warmup pairs all 20 cases
matched checksums and favored the revised version in all 12 pairs.
Selected median times include the loop and checksum.

| Operation | Vector bits | Control ns/call | Trial ns/call |
| --- | ---: | ---: | ---: |
| NOT | 128 | 47.72 | 4.29 |
| CMEQ against zero | 128 | 16.75 | 5.58 |
| REV64 on words | 64 | 13.76 | 4.63 |
| CLZ on words | 64 | 10.82 | 5.74 |
| UADDW | 128 | 23.31 | 6.48 |
| SADDW2 | 128 | 24.11 | 6.40 |

The runner and all six translated libraries matched by hash. Only
the guest shared library changed. Each cell shows `cd7607e5` → trial.
Foreground time sums guest execution on threads 1 and 62–72. Their
work can overlap.

| Route | Trial ran | FPS | p95 ms | Foreground ms/frame |
| --- | --- | ---: | ---: | ---: |
| Forest | First | 35.057 → 35.326 | 37.976 → 37.815 | 73.541 → 73.277 |
| Room | Second | 35.846 → 35.828 | 32.876 → 33.163 | 70.192 → 69.423 |
| Forest | Second | 35.233 → 35.318 | 39.322 → 40.506 | 73.202 → 73.362 |
| Room | First | 35.571 → 36.163 | 33.039 → 32.739 | 70.194 → 68.374 |

We kept the revised version for the consistent operation timings,
lower room foreground time and small forest throughput gains. The
last 700 forest intervals improved from 37.271 to 37.574 FPS and
from 37.665 to 37.883 FPS. Room FPS was essentially tied in the
first pair and improved in the second. Frame time at p95 varied on
both routes. All 9,600 intervals exceeded 16.667 ms. No run reported
duplicate dispatches, skipped GPU operations, stale submissions or
sync timeouts. Both save checksums matched.

### Scalar conversions and pairwise sums

The [operation samples](#integer-vector-operations-on-words) included
4,732 single-to-double conversions in the forest and 12,680 in the
room. The reverse direction produced 3,340 and 9,348 samples.
Two-lane single-precision FADDP accounted for another 7,030 and
18,026 samples. These samples did not record the inexact flag (IXC).

A trial widened normal singles and signed zeros directly. Within the
normal single range, a double is exactly representable as a single
if its low 29 fraction bits are zero. The trial used this check for
IXC and left tiny, overflowing and special inputs to the exact helper.
A test compared full CPU state for 12,192 narrowings around rounding
boundaries across all 254 normal single exponents.

On x86-64 the trial also evaluated the scalar addition rounding
error calculation (TwoSum) on packed pairs when IXC was clear.
It kept the existing checks for special values, denormals and
overflow. With IXC already set the calculation is unnecessary.

We ran [the shared library benchmark](development.md#timing-shared-vector-operations)
on CPU 4 in alternating order. After two warmup pairs, checksums and
final FPSR matched for all 12 measured pairs. The additions used exact
sums so a clear IXC stayed clear for all 500,000 calls.

| Operation | Control ns/call | Trial ns/call | Faster pairs |
| --- | ---: | ---: | ---: |
| Single to double | 5.59 | 4.19 | 12 |
| Double to single, exact inputs | 6.18 | 4.22 | 12 |
| Double to single, mixed inputs | 6.22 | 4.59 | 12 |
| FADDP, two lanes, IXC clear | 34.65 | 8.20 | 12 |
| FADDP, four lanes, IXC clear | 62.68 | 8.61 | 12 |
| FADDP, two lanes, IXC set | 7.94 | 7.94 | 3 |
| FADDP, four lanes, IXC set | 8.16 | 8.16 | 6 |

The executable and six translated libraries matched by hash. Only
the guest shared library changed. Each comparison shows `abe16007`
→ trial, with default GPU batching.

| Route | Trial ran | FPS | p95 ms | Forest final 700 FPS |
| --- | --- | ---: | ---: | ---: |
| Forest | First | 35.705 → 35.054 | 38.585 → 42.375 | 38.063 → 37.787 |
| Room | Second | 35.724 → 36.104 | 33.200 → 32.296 | |
| Forest | Second | 35.052 → 35.246 | 41.190 → 38.235 | 37.668 → 37.439 |
| Room | First | 36.476 → 36.031 | 32.246 → 32.542 | |

Reversing order reversed both FPS differences. The final 700 forest
intervals favored the control in both pairs. We then tested scalar
conversions alone with the original pairwise implementation.

| Route | Conversion trial ran | FPS | p95 ms | Forest final 700 FPS |
| --- | --- | ---: | ---: | ---: |
| Forest | Second | 35.323 → 35.248 | 40.223 → 38.751 | 37.773 → 37.518 |
| Room | First | 36.177 → 36.231 | 32.307 → 32.625 | |
| Forest, sampled | First | 35.292 → 34.610 | 37.990 → 43.064 | 37.441 → 37.495 |
| Room, sampled | Second | 35.188 → 35.256 | 32.855 → 33.230 | |

On guest threads 1 and 62–72 the host sampler found the scalar
conversion entry and its exact fallback in 71/15,602 → 53/15,540
forest samples and 207/31,099 → 116/30,703 room samples. Despite
fewer samples the room gained less than 0.07 FPS in either order
and both full forest runs lost throughput. The sampled forest trial
also processed 30,206 more draws. We kept the benchmark and tests
and dropped both implementation changes. All 19,200 intervals exceeded
16.667 ms. No run reported duplicate dispatches, skipped GPU operations,
stale submissions or sync timeouts. Both save checksums matched.

In the sampled controls, the [two comparison loops](#why-the-starting-room-instruction-count-varies)
together accounted for 5,933 of 19,862 samples in translated libraries
on thread 85. The top individual function on threads 1 and 62–72
accounted for 452 of 27,702 such samples. These counts exclude time
outside translated libraries and include work overlapping replay.

### Repeated searches on a lower-priority thread

We traced the caller of the [two comparison loops](#why-the-starting-room-instruction-count-varies)
in a private translation. An initial trace split scans across host workers
when the guest migrated. A second trace followed guest thread 85 across
workers. It started a new scan when the slot index stopped increasing
and printed every eighth scan and any scan whose length changed. We
grouped samples between the runner's progress messages. Counts at
window edges are approximate.

| Presents | Sampled scans | Estimated scans per interval | Sampled slots |
| --- | ---: | ---: | ---: |
| Forest 3800–3900 | 106 | 8.48 | 90,312 |
| Forest 3900–4600 | 282 | 3.22 | 240,264 |
| Room 4000–5600 | 746 | 3.73 | 635,592 |

All 1,134 sampled scans covered 852 slots. Both calls returned nonzero
addresses for every slot. The slot address, key pointer, two table
pointers and both result addresses matched the previous observation
at the same index. Pointer equality cannot establish that the bytes
or the calls' side effects are unchanged.

We tried x86-64 cache hints in the two translated comparison functions.
Each kept the last four pairs of addresses in a 2,048-entry table
indexed by bits of the key pointer. At the first comparison the next
search could prefetch those addresses within the guest reservation.
All guest loads, comparisons and writes still ran. We trained those
functions on both routes. Only the first translated library changed.
Each pair below shows control → trial with the default 100-item limit.
Execution times include inline host work, in ms per interval.

| Route | Trial ran | FPS | p95 ms | Thread 85 instructions/µs | Main execution ms | Thread 85 execution ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | First | 36.031 → 35.230 | 37.479 → 41.186 | 2,548 → 2,473 | 10.377 → 10.753 | 16.243 → 16.687 |
| Room | Second | 35.751 → 36.272 | 32.805 → 32.491 | 2,573 → 2,513 | 8.858 → 8.611 | 16.427 → 16.154 |

Thread 85 executed 67.62 → 64.94 billion instructions in the room.
Its instruction rate fell in both pairs and forest p95 rose 3.71 ms.
We dropped the hints. The four reports showed effective priority 55
for thread 85 and 44 for the main thread, which has higher priority.
The control runs recorded 57.54 and 111.55 seconds of combined execution
on guest threads ending at priority 44 versus 12.99 and 26.28 seconds
on thread 85. These times overlap. Neither the single busiest thread
nor a sum across workers identifies the critical path by itself.

All 4,800 release intervals exceeded 16.67 ms. The four trace runs,
two training runs and four release runs reported zero skipped GPU
operations, stale submissions and sync timeouts. Both checkpoint
checksums matched.

### Testing the other word for a terminator

On thread 85 in an earlier room capture, two translated functions
accounted for 3,939 of 16,582 host samples. Both compared an indexed
value on the left with a search key on the right. We tested the right
word for a zero byte so that computation could overlap the indexed
load. Either operand identifies the same first exit when combined
with the difference mask. Before the first mismatch both inputs
agree, and a mismatch already stops the comparison. The selected
left and right bytes still determine the flags and instruction count.

We ran the [comparison tests](development.md#timing-byte-comparisons)
on CPU 4 with 14 alternating pairs after two warmup pairs. Both
operands passed interpreter checks, and both builds retired the same
guest instruction counts. Each search checked its insertion point.
These are medians across measured runs.

| Fixed key | Original ns/search | Trial ns/search | Trial faster |
| --- | ---: | ---: | ---: |
| Left | 993.06 | 998.69 | 0/14 |
| Right | 989.96 | 987.16 | 10/14 |

The five independent eight-byte cases each took 0.06–0.24 ns longer
per comparison in the trial. For gameplay we changed only the two
sampled functions in a private translation. Both builds reused the
same compiler feedback without warnings. Ten bytes differed in the
first translated library's text section, all in the two functions.
The other five libraries, shared guest library and runner matched.

Each pair shows original → trial. Instruction counts and rates refer
to thread 85. The GPU submission limit was 100 items.

| Route | Trial ran | FPS | p95 ms | Billion instructions | Instructions/µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 35.417 → 35.568 | 39.773 → 38.005 | 35.757 → 33.447 | 2,652 → 2,519 |
| Forest | Second | 35.599 → 36.517 | 37.893 → 38.383 | 35.525 → 33.161 | 2,662 → 2,580 |
| Room | Second | 36.818 → 35.665 | 32.011 → 33.084 | 66.426 → 68.600 | 2,596 → 2,610 |
| Room | First | 36.721 → 35.956 | 31.724 → 32.345 | 64.010 → 66.070 | 2,519 → 2,525 |

Forest throughput rose with fewer guest instructions per run and a
lower instruction rate. Both room pairs lost FPS and had higher p95.
We kept the original emitter. All 9,600 intervals exceeded 16.67 ms.
Both checkpoints matched their checksums. No run skipped GPU operations,
submitted stale commands or timed out on synchronization.

### Reusing the comparison exit mask

The [two hot comparison functions](#scalar-conversions-and-pairwise-sums)
already test an eight-byte word for differences and zero bytes.
The original code tests the selected bytes again to branch. A trial
carried the first decision alongside the selected bytes, instruction
count and flags. The first loop's compiled exit used one conditional
branch in place of two. On the scalar path an early exit always
takes the branch. Only the last pair needs a test at the end.
For three-byte runs the trial ignored the spare fourth byte when
testing for differences.

Both [interpreter checks](development.md#timing-byte-comparisons)
passed for the generated code. We timed the three- and eight-byte
cases on CPU 4 in alternating order. After two warmup pairs, all 12
measured pairs matched the reference step count and digest. Each cell
gives median ns per comparison for the control → trial.

| Inputs | Three bytes | Eight bytes |
| --- | ---: | ---: |
| Fixed left | 43.52 → 41.86 | 50.54 → 49.82 |
| Mixed | 42.34 → 40.91 | 50.26 → 49.64 |
| Equal | 43.37 → 43.10 | 49.20 → 48.18 |
| Early mismatch | 38.38 → 37.93 | 49.78 → 49.02 |
| Terminator | | 50.50 → 49.70 |

For gameplay we applied the eight-byte change only to the two hot
structured functions in a private translation. We collected fresh
compiler feedback for them from both routes and reused the original
profiles elsewhere. Only the first translated library changed among
the executable and shared libraries. Timing used the default GPU
batch limit. Rates and counts below refer to guest thread 85.

| Route | Trial ran | FPS | Instructions/µs | Billion instructions | Guest seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | First | 35.436 → 34.417 | 2,552 → 2,627 | 33.94 → 35.68 | 13.299 → 13.583 |
| Forest | Second | 35.406 → 35.403 | 2,500 → 2,615 | 32.81 → 34.83 | 13.122 → 13.321 |
| Room | Second | 36.493 → 36.165 | 2,416 → 2,604 | 60.99 → 67.21 | 25.247 → 25.814 |
| Room | First | 35.703 → 35.448 | 2,567 → 2,601 | 67.37 → 68.49 | 26.246 → 26.327 |

Thread 85 executed instructions faster in every pair. Its instruction
count and guest seconds also rose in every pair. The counts vary
[between runs of the same build](#why-the-starting-room-instruction-count-varies),
so these measurements cannot establish why the work increased.
Both final 700-interval forest windows lost throughput (37.569 →
36.955 and 37.891 → 37.659 FPS). We kept the original emitter.
All 9,600 measured intervals exceeded 16.667 ms. No run reported
duplicate dispatches, skipped GPU work, stale submissions or sync
timeouts. Both checkpoint checksums matched.

### Guest work between presents

Set `ECHORA_FRAME_THREAD=85` on the benchmark command to trace the guest
thread used in these runs. Check the thread ID for each game and run.
For a direct GPU run also set `ECHORA_PRESENT_INTERVALS=1`. Each
`frame-work` line in the trial's `run.log` contains the present number,
timestamp in µs from the first timed present, decimal thread ID, lifetime
guest instructions, guest execution µs, machine lock wait µs, replay
thread execution µs, replay lock wait µs, pool finalization replay wait
µs, pool wait preemptions and draws. The last five counters cover the
whole runtime. Times overlap.

Use `python3 scripts/frame-work.py TRIAL/run.log 3900 4600` to subtract
adjacent snapshots and compare the lowest and highest quarters by pool
wait, breaking ties in present order. Start at or after
`ECHORA_PROFILE_FROM`, which resets the timing, preemption and draw
counters before logging that present. Workers credit instructions at
host boundaries. A span crossing a present may count in the next interval.
Replay can continue between the last snapshot and the final report.

The forest and room runs below used 100 items per submission. Thread 85
instruction deltas matched the scheduler totals of 32,900,269,421 over
800 forest intervals and 65,920,449,099 over 1,600 room intervals.
Timestamps, guest execution, machine lock wait, pool wait and preemption
totals also matched. The six translated libraries retained identical
code and read-only data. The diagnostic build reused a host profile with
147 control-flow mismatch warnings, so compare groups within each run.
Every interval exceeded 16.67 ms. Neither run skipped GPU operations,
reported stale submissions or timed out on synchronization.

| Window | Pool wait group | Pool ms | Million steps | Guest ms | Replay ms | Draws | Frame ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest 3900–4600 | Lowest 175 | 0.00 | 28.29 | 14.30 | 19.67 | 1246 | 26.58 |
| Forest 3900–4600 | Highest 175 | 5.57 | 52.18 | 16.93 | 20.57 | 1312 | 27.24 |
| Room 4000–5600 | Lowest 400 | 0.31 | 31.96 | 16.44 | 13.92 | 828 | 27.14 |
| Room 4000–5600 | Highest 400 | 6.38 | 53.50 | 17.39 | 14.63 | 897 | 30.39 |

The high-wait groups also drew more. The instruction difference alone
cannot tell us how much faster a frame would finish if this thread ran
faster. In the steady forest window replay alone averaged 20.07 ms per
interval, above the entire 60 Hz budget. In the room it averaged 14.05 ms.

We also recorded separate timelines from present 4160 to 4220 with
`ECHORA_TIMELINE_FROM=4160` and `ECHORA_TIMELINE_PRESENTS=60`. Intersecting
the union of thread 85's `guest` spans with the replay worker's `replay`
spans gave 14.59 of 18.44 ms per interval in the forest and 10.24 of
17.79 ms in the room. Thread 85 also overlapped 3.06 of 3.43 ms and
1.68 of 2.33 ms of thread 6's `replay-observer` waits respectively.
These are elapsed spans, including any host work inside guest dispatch.
Observer spans do not identify the waiting API. Tracing adds overhead,
including a file write at the last present. These overlaps help explain
why guest throughput alone is an unreliable predictor of frame rate.

### Execution counters in late intervals

We logged [per-present counters](#guest-work-between-presents) for
thread 85 on `1acc1f97` with adaptive submissions. The forest ran at
37.186 FPS and the room at 39.057 FPS with logging enabled. All 2,400
intervals exceeded 16.667 ms. The [budget report](development.md#classifying-missed-60-hz-intervals)
groups them by which execution counters also exceeded 16.667 ms.
The two forest sections partition the full forest run.

| Presents | Both | Replay only | Guest only | Neither | Mean wall ms | Mean replay ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest 3800–4600 | 222 | 509 | 0 | 69 | 26.89 | 20.11 |
| Approach 3800–3900 | 98 | 2 | 0 | 0 | 37.39 | 29.14 |
| Deck 3900–4600 | 124 | 507 | 0 | 69 | 25.39 | 18.83 |
| Room 4000–5600 | 19 | 10 | 205 | 1,366 | 25.60 | 13.88 |

Replay exceeded the budget in 731 forest intervals, including all 100
on the approach. In the room the 1,366 intervals in the last group
averaged 25.31 ms despite guest execution averaging 14.66 ms and
replay 13.72 ms. These times overlap. A counter can include work
that started in the preceding interval. The results suggest measuring
the [gaps between replay pieces](#gpu-waits-between-replay-pieces)
alongside guest scheduling in the room. They do not identify a single
cause for each missed frame.

Timestamps and guest instruction deltas matched the run reports.
Replay continued briefly after the last snapshot, adding less than
0.2 ms total on each route. Both checkpoint hashes matched. Neither
run compiled programs from SPIR-V, skipped GPU operations, submitted
stale commands, timed out on sync or double dispatched.

### CPU time inside replay pieces

We sampled the dedicated worker on Linux with
[`ECHORA_REPLAY_CPU=1`](development.md) and 100 items per submission.
A first version differenced the user and system time counters in
`getrusage`. They were too coarse for individual pieces. For example,
the forest pieces with context switches appeared to consume 1.491 ms
of CPU time in 0.598 ms/frame. We dropped those timings and kept
only the switch counts from that interface in the revised probe.

The thread CPU clock now brackets the elapsed timer. Its system call
overhead can make total CPU time slightly higher than elapsed time.
Every piece had successful readings. Times are ms/frame. The last two
columns cover only pieces with at least one context switch.

| Route | Pieces | CPU | Elapsed | Voluntary switches | Involuntary switches | Switched pieces | CPU | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 341,925 | 21.908 | 21.783 | 5,076 | 22 | 3,834 | 0.351 | 0.448 |
| Room | 427,697 | 14.970 | 14.877 | 2,889 | 22 | 2,572 | 0.087 | 0.111 |

Even the entire duration of the switched pieces is small compared
with the 5.116 ms by which forest replay exceeded the 60 Hz budget.
The worker also spent 2.700 and 0.889 ms/frame respectively acquiring
the NVN lock outside these pieces. This favors reducing work inside
replay over further changes to CPU placement.

The revised probe reused compiler feedback with 284 control-flow
mismatches. The translated libraries matched the control. The forest
ran at 33.585 FPS and the room at 37.127 FPS with profiling overhead.
Across both probes all 4,800 intervals exceeded 16.667 ms. Save
hashes matched. There were no double dispatches, skipped GPU
operations, stale submissions or sync timeouts.

### Keeping draw binding tables in one allocation

On x86-64 the optimized draw path copied a 440-byte collection of
table headers three times per nonempty draw. Moving the tables out
of NVN also constructed empty replacements. The runtime now allocates
the collection on the first nonempty draw and moves a single pointer.
The same clearing code runs on success and on error. The empty draw
test also checks that a failed draw leaves the same allocation ready
for reuse with no guest uniforms left over.

On CPU 4 a private test filled eight guest uniform bindings, cleared
the tables and returned them to their owner 65,536 times per batch.
It checked that the maps were empty with matching capacity. After two
warmup pairs we alternated order over 24 pairs. The median went from
116.34 to 85.38 ns per iteration. The pointer version took less time
in all 24 pairs. This excludes drawing and the Vulkan driver.

A private switch selected the original or boxed tables within one
runner, with 188 control-flow mismatches against the reused compiler
profile. The six translated bundles and guest library matched the
control. Both paths used 100 items per submission. No programs
compiled from SPIR-V in the measured windows. Each row shows
original → boxed. The boxed path ran first in forest A and room B.

| Route | Draws | µs/draw | Replay ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest A | 1,098,443 → 1,123,534 | 8.661 → 8.715 | 21.409 → 21.989 | 35.402 → 34.346 | 37.399 → 43.488 |
| Room A | 1,386,108 → 1,376,209 | 8.554 → 8.452 | 14.190 → 14.013 | 36.798 → 36.531 | 31.906 → 31.977 |
| Forest B | 1,123,854 → 1,099,656 | 8.652 → 8.623 | 21.763 → 21.328 | 34.868 → 35.100 | 41.804 → 40.275 |
| Room B | 1,372,620 → 1,372,330 | 8.742 → 8.516 | 14.488 → 14.022 | 37.272 → 36.722 | 31.528 → 31.858 |

Replay and draw time fell in three pairs. FPS fell in three pairs,
including both room comparisons. We kept the reduction in table
handling work and left the installed runner unchanged. All 9,600
intervals exceeded 16.667 ms. Both saves retained their hashes. There
were no double dispatches, skipped GPU operations, stale submissions
or sync timeouts.

### Refreshing host feedback after the draw binding changes

At `10190fdd` the compiler reported 207 control-flow mismatches with
the previous host profile. We collected one new profile per route
and merged both with the Rust toolchain's LLVM tools. Those training
runs are excluded below. Applying the new profile produced no
warnings. The source, six translated bundles, guest library and
100-item submission limit matched across builds. This compares
host feedback on its own training routes. The installed runner
uses different guest libraries and stayed unchanged.

Each row shows previous → fresh feedback. The fresh runner went
first in forest A and room B. Times are ms/frame for replay and
milliseconds for the 95th percentile of present intervals.

| Route | Replay | FPS | p95 |
| --- | ---: | ---: | ---: |
| Forest A | 21.579 → 20.674 | 35.177 → 36.386 | 38.122 → 37.270 |
| Room A | 14.173 → 14.119 | 36.759 → 37.190 | 31.842 → 31.800 |
| Forest B | 21.755 → 21.079 | 34.927 → 35.768 | 38.805 → 37.413 |
| Room B | 14.499 → 13.993 | 37.373 → 37.143 | 31.270 → 31.637 |

Replay time fell in all four pairs. Forest FPS improved by 2.4–3.4%.
The room changed by less than 1.2% in either direction. Forest B
with fresh feedback compiled two programs from SPIR-V in 199 ms
and had the longest frame at 228.894 ms. All other measured windows
used cached programs throughout.

All 9,600 comparison intervals exceeded 16.667 ms. Both checkpoint
hashes matched. The two training runs and eight comparison runs
reported no skipped GPU operations, stale submissions, sync timeouts
or double dispatches.

### Reading command arguments ahead of replay

The x86-64 runner stored each command in 176 bytes. The direct binding
path reads its name and the first six integer registers. We prefetched
the name and sixth register three commands ahead within the same list.
On CPU 4 we alternated builds for 16 pairs after two warm-up pairs,
using the [binding benchmarks](development.md#timing-queued-bindings).
Each process checked the final bindings and measured ten batches of
65,536 commands after three warmups.

| Mix | Original ns/command | Prefetch ns/command | Faster pairs |
| --- | ---: | ---: | ---: |
| Texture, uniform, storage and scissor | 12.22 | 12.31 | 6/16 |
| With vertex buffers | 12.05 | 12.25 | 5/16 |
| With program changes | 12.85 | 14.38 | 0/16 |

The median of the process medians rose for all three mixes. We dropped
the prefetch and traced copies in the draw path instead.

### Moving frequently read command fields

On this x86-64 build the name and first six integer registers span
64 bytes starting at offset 24. With a 16-byte aligned allocation
that span always crosses a 64-byte cache line. We tried three explicit
layouts that let one command in four fit those reads into a single
line. All kept the 176-byte stride and recorded the full command.

On CPU 4, each layout ran against the original for 16 pairs after two
warm-up pairs, reversing order each time. The table shows median paired
time savings per command. Negative numbers indicate slower execution.

| Field order | Binding replay | Replay with program changes | Register recording | Array recording |
| --- | ---: | ---: | ---: | ---: |
| Name, integers, captures, states, vectors | 1.96% | 2.42% | −3.05% | −2.30% |
| Name, integers, vectors, captures, states | 1.81% | 1.97% | 1.86% | −16.57% |
| Captures, states, name, integers, vectors | −0.25% | −0.24% | 1.17% | −0.78% |

The second layout slowed array recording in all 16 pairs. The third
helped replay with snapshots but lost on the common binding mix in
12 pairs. We kept the compiler's layout.

### Measuring short draw phases

Truncating each phase to whole microseconds on each draw hid the
cost of short operations. For example, three 800 ns measurements
now contribute 2,400 ns and appear as 2 µs in the compatibility
field. Previously they contributed zero. Both presets reproduced
all seven totals from the raw nanosecond counters, and the legacy
fields matched each total divided by 1,000 with the remainder dropped.

We used 100 items per submission with GPU timing and host sampling
enabled. The six translated bundles and guest library matched the
control. The reused compiler profile had 195 control-flow mismatch
warnings. These runs locate costs and include instrumentation overhead.

| CPU work in ms/frame | Forest 3800–4600 | Room 4000–5600 |
| --- | ---: | ---: |
| Replay worker | 23.630 | 15.522 |
| Draws within replay | 13.855 | 8.496 |
| Program | 0.190 | 0.102 |
| Bindings | 5.899 | 3.615 |
| Geometry | 1.010 | 0.692 |
| Setup | 0.641 | 0.370 |
| Renderer | 5.596 | 3.396 |
| Uniform reads within bindings | 0.175 | 0.106 |
| Texture bindings within bindings | 3.750 | 2.395 |
| Texture sources within texture bindings | 2.386 | 1.639 |

Texture bindings took 64% and 66% of binding time. Memo hits covered
89.9% and 87.0% of requests. Resolving sources on misses alone took
64% and 68% of texture binding time. On the replay worker,
`guest_texture_with_backing` accounted for 5.48% of 6,640 forest
samples and 6.41% of 6,410 room samples. The room spent less than
16.667 ms/frame in replay on average and still missed the frame
budget on every interval. Replay alone cannot explain that gap.

The forest recorded 1,094,889 draws at 32.239 FPS (43.531 ms p95)
and the room 1,381,281 at 36.421 FPS (32.138 ms p95). All 2,400
intervals exceeded 16.667 ms. Both checkpoint hashes passed. There
were no double dispatches, skipped GPU operations, stale submissions
or sync timeouts. The installed runner stayed unchanged.

### Rechecking guest uniforms across draws

In the forest and room host profiles, 195 of 5,627 and 162 of 5,786
replay worker samples respectively landed in libc with a return address
at the draw's guest reader copy. The forest control uploaded 11.90 GB to
the ring in 800 intervals. The [earlier experiment](#sharing-uniform-uploads-within-one-draw)
looked for duplicates among descriptors in one draw. This experiment
compares the same guest address across draws within a submission.

Each recording slot initially remembered up to 128 uploads to a CPU-cached ring.
Only guest uniforms of at least 512 bytes qualified.
[Shorter bindings](#reusing-short-guest-uniforms) now have their own entries.
Address and length select a candidate.
The guest reader compares every byte against the
previous upload, even when the address and length match. A mismatch or
a failed comparison takes the original upload path. Matching lengths
preserve zero padding. A successful upload enters the table only after
any slot change. Recycling the ring clears the table. Storage buffers,
GPU-produced uniforms and vertex data stay on their existing paths.

The slot test changed the last byte, shortened the range, forced a read
failure and checked zero padding, uncached fallback and recycling. The
triangle test drew two rows in one color and changed the bytes at the
same address for the third row. Readback preserved both colors on the
Radeon with dynamic uniforms enabled and disabled.

We trained the host profile on both routes and verified identical code
and read-only data across all six translated libraries. Each comparison
used 100 items per submission. The first pair ran reuse first in the
forest and control first in the room. The second reversed those orders.
Values run from the control to the new build. Ring bytes include all
uploads and descriptor padding, averaged over the draw count.

| Route | Pair | Ring bytes/draw | Replay ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 1 | 10,873 → 5,023 | 21.577 → 21.183 | 35.062 → 35.459 | 39.170 → 38.204 |
| Forest | 2 | 10,913 → 5,115 | 21.753 → 21.367 | 34.930 → 35.202 | 40.538 → 43.034 |
| Room | 1 | 9,513 → 4,422 | 13.992 → 13.714 | 36.120 → 35.846 | 32.497 → 32.354 |
| Room | 2 | 9,537 → 4,564 | 14.224 → 13.969 | 36.110 → 36.191 | 32.651 → 32.690 |

The renderer avoided 52–54% of the combined uploaded and reused bytes.
Replay and time per draw fell in every pair. Room FPS and forest p95
varied in direction. The second forest trial drew 1,139,470 times
against 1,125,218 for its control. All 9,600 intervals exceeded 16.67 ms.
Both checkpoint hashes matched. No run skipped GPU work, used stale
submissions or timed out on synchronization.

### Choosing a uniform upload by address and length

After [uniform reuse](#rechecking-guest-uniforms-across-draws), a
private diagnostic kept the latest successful CPU upload for each
guest address, length and kind within a recording slot. It compared
the newly uploaded bytes with the previous copy. It checked only
remaining uploads to CPU-cached rings. Counts exclude cache hits
already served by the renderer. The comparison adds work, so we used
these runs only to measure opportunities.

| Route | Upload kind | Uploads | Same range | Equal contents | Equal payload bytes |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Uniform ≥512 bytes | 827,127 | 457,736 | 457,736 | 2,507,744,636 |
| Room | Uniform ≥512 bytes | 684,111 | 360,218 | 360,218 | 2,564,164,620 |
| Forest | Uniform <512 bytes | 2,737,673 | 1,491,958 | 1,461,633 | 211,861,424 |
| Room | Uniform <512 bytes | 2,900,444 | 1,679,884 | 1,619,089 | 235,508,504 |
| Forest | Guest indices | 252,762 | 128,226 | 128,226 | 80,269,655 |
| Room | Guest indices | 164,315 | 129,073 | 129,073 | 22,528,075 |

The larger uniforms accounted for most of the duplicate bytes.
The two routes repeated 78.4% and 77.9% of the remaining payload
bytes in that group. The original index selected seven bits from
the XOR of three shifted addresses. Addresses 32 KiB apart could
pick the same entry and different lengths at one address always did.
We tried the renderer's existing `FastHasher` on the address and length
together. The table still has 128 entries. The index only selects a
candidate. Reuse requires the exact address, length and a comparison
of every byte. Neither the 512-byte cutoff nor padding rules changed.

One diagnostic executable switched between the two lookups. Reusing
compiler feedback produced 208 control-flow mismatch warnings. Both
settings used 100 items per submission and the same translated libraries.
We measured presents 3800–4600 in the forest and 4000–5600 in the room.
Ring bytes include all uploads. Reused bytes count matching uniform
ranges including padding. Both columns are per draw.

| Route | Index | Draws | Ring bytes | Reused bytes | Uploads/draw | µs/draw | Replay ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | Hash | 1,113,155 | 3071 | 7917 | 4.775 | 8.799 | 21.519 | 35.315 | 38.786 |
| Forest | XOR | 1,119,637 | 4987 | 5873 | 5.152 | 8.729 | 21.38 | 35.216 | 39.907 |
| Room | XOR | 1,380,056 | 4426 | 5015 | 4.411 | 8.725 | 13.975 | 36.171 | 32.213 |
| Room | Hash | 1,374,706 | 2691 | 6678 | 4.162 | 8.833 | 14.253 | 36.325 | 32.203 |
| Room | Hash | 1,373,803 | 2790 | 6705 | 4.158 | 8.618 | 13.775 | 35.953 | 32.779 |
| Room | XOR | 1,372,515 | 4458 | 4989 | 4.408 | 8.677 | 13.825 | 35.968 | 32.566 |
| Forest | XOR | 1,113,800 | 5069 | 5937 | 5.164 | 8.868 | 21.644 | 35.082 | 39.606 |
| Forest | Hash | 1,093,258 | 3042 | 7786 | 4.736 | 8.672 | 20.857 | 35.984 | 37.344 |

The new index cut ring bytes per draw by 37–40% in all four pairs.
It also reduced the number of uploads per draw. Replay duration and
time per draw rose in the first two pairs and fell in the reversed
pairs. The second forest trial drew 1.8% fewer times than its control.
We kept the lower upload traffic. These tests do not establish a
frame-rate gain. All 12,000 intervals across the probe and comparisons
exceeded 16.67 ms. No GPU operations were skipped, no submissions were
stale and no sync timed out. Both checkpoint checksums matched.

The [cache tests](development.md#testing-guest-uniform-reuse) cover
the two formerly conflicting addresses, two lengths at one address
and an actual collision under the new index. These and the triangle
readback test passed on the Radeon with dynamic uniforms enabled and
disabled.

The release build without the switch uploaded 3,012 bytes per draw
in the forest and 2,798 in the room. Its reused profile generated
207 mismatch warnings. The forest drew 1,141,751 times and averaged
34.820 FPS, with 21.407 FPS over the first 100 intervals and 38.244
over the next 700. The room averaged 36.708 FPS. Replay averaged
21.296 and 13.884 ms per frame respectively. All 2,400 intervals
exceeded 16.67 ms. No GPU operations were skipped, no submissions
were stale and no sync timed out. Both save hashes matched.

### Reusing short guest uniforms

The [upload probe](#choosing-a-uniform-upload-by-address-and-length)
found over a million repeated short uniforms on each route. We added
64 entries for lengths 1–511 alongside the existing 128 entries for
longer bindings. This costs 1,536 bytes per recording slot on a 64-bit
host. Short bindings cannot displace long ones. An empty binding always
gets a fresh padded allocation. Both groups require a CPU-cached ring,
the same guest address and length, and a match on every byte. Recycling
a slot clears both groups.

We trained each host build on both routes and checked that the six
translated bundles and shared guest library matched. Submissions used
a limit of 100 items. Pair 1 ran the new build first in the forest and
second in the room. Pair 2 reversed both orders. Each cell shows
control → short uniform reuse. Counts and bytes include all ring
uploads per draw, with padding and without alignment gaps.

| Route and pair | Uploads | Bytes | Replay ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest 1 | 4.714 → 3.509 | 2941 → 2864 | 20.643 → 21.183 | 36.268 → 35.740 | 36.818 → 37.912 |
| Forest 2 | 4.748 → 3.509 | 2976 → 2790 | 20.927 → 20.779 | 35.865 → 36.690 | 39.509 → 36.659 |
| Room 1 | 4.170 → 3.058 | 2796 → 2671 | 13.872 → 14.162 | 35.984 → 36.488 | 32.477 → 32.244 |
| Room 2 | 4.158 → 3.033 | 2777 → 2675 | 13.715 → 13.695 | 35.943 → 36.096 | 32.635 → 32.486 |

Uploads per draw fell 25.6–27.1% and bytes fell 2.6–6.3%. Replay
took longer on both routes in pair 1 and less time in pair 2.
Forest pair 2 also drew 1,099,100 times against 1,110,089 for the
control. We kept the lower upload count. These results establish
no consistent frame-rate gain. All 9,600 measured intervals exceeded
16.67 ms. Both checkpoint checksums matched. No GPU operations were
skipped, no submissions were stale and no synchronization timed out.

The [Radeon tests](development.md#testing-guest-uniform-reuse) passed
with dynamic uniforms on and off. They cover last-byte changes, padding,
slot recycling and pixel readback after changing a binding in place.

### Measuring uniform cache conflicts

We kept the existing single candidate per bucket after testing two
ways to double the [uniform cache](#reusing-short-guest-uniforms).
Both alternatives cost another 4,608 bytes per recording slot on x86-64.
Each required an exact guest address, length and full byte comparison
on a CPU-cached ring. Recycling the slot cleared all candidates.

A private probe tracked the last successful upload for every distinct
address and length in each bucket until the recording slot reset.
On a miss it compared the new copy with the previous one for that
range. The table gives matching bytes including padding, grouped by
how recently that range was used. The current entry already serves
exact hits. The second entry alone covered 98% of the remaining
matching bytes in the forest and 99% in the room, rounded to the
nearest percent. The probe reused host feedback with 52 control flow
mismatches. We excluded its frame times.

| Route | Second entry | Third and fourth | Older |
| --- | ---: | ---: | ---: |
| Forest | 183,836,480 | 3,023,296 | 281,104 |
| Room | 176,174,544 | 1,879,680 | 62,288 |

The two-way trial retained the two most recently used distinct ranges
per bucket. The wide trial doubled the bucket counts to 256 for large
uniforms and 128 for short ones, still checking one candidate. We ran
the [uniform hit benchmark](development.md#timing-uniform-cache-hits)
on the Radeon with release builds pinned to CPU 4. Each trial had
its own control runs. Values are median ns/hit over 24 alternating
pairs after two warmup pairs. Every hit in this test uses the most
recent entry.

| Bytes | Control → two-way | Control → wide |
| ---: | ---: | ---: |
| 12 | 8.581 → 8.824 | 8.577 → 8.528 |
| 128 | 8.542 → 9.462 | 8.538 → 8.588 |
| 512 | 10.891 → 11.699 | 10.897 → 10.909 |
| 4,096 | 38.171 → 45.856 | 37.628 → 44.752 |

Both releases trained separately on both routes with no profile
warnings. We compared each with fc6ee43a using adaptive submissions,
reversing the order for pair 2. Bytes include all ring uploads per
draw. Replay and p95 frame times are in ms.

| Trial | Route and pair | Bytes/draw | Replay | FPS | p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Two-way | Forest 1 | 2673 → 2439 | 21.332 → 21.000 | 33.925 → 36.272 | 58.482 → 41.893 |
| Two-way | Forest 2 | 2584 → 2421 | 20.579 → 20.476 | 36.889 → 36.607 | 43.254 → 36.925 |
| Two-way | Room 1 | 2509 → 2487 | 14.004 → 13.790 | 38.499 → 38.403 | 31.244 → 30.820 |
| Two-way | Room 2 | 2687 → 2521 | 14.197 → 13.835 | 38.833 → 38.535 | 30.448 → 31.852 |
| Wide | Forest 1 | 2619 → 2502 | 20.385 → 20.111 | 37.506 → 37.455 | 36.294 → 35.104 |
| Wide | Forest 2 | 2569 → 2554 | 20.158 → 20.397 | 36.842 → 36.602 | 37.788 → 42.103 |
| Wide | Room 1 | 2491 → 2487 | 13.506 → 13.750 | 39.228 → 39.267 | 29.484 → 29.947 |
| Wide | Room 2 | 2488 → 2523 | 13.446 → 13.642 | 39.274 → 39.097 | 29.862 → 30.028 |

Two-way reduced replay time in all four pairs. Its only FPS win came
from the forest approach, where the control averaged 17.643 FPS over
the first 100 intervals against 24.202 for the trial. Over the last
700 the pairs went from 39.076 to 39.055 and 40.126 to 38.751 FPS.
Wide increased replay time in three pairs. We dropped both changes.

All 19,200 release intervals exceeded 16.667 ms. The seven guest and
translated library hashes and both checkpoint hashes matched. No
release run compiled a program from SPIR-V, skipped GPU work, submitted
stale commands, timed out on sync or dispatched a thread twice at once.
Both builds passed the Radeon uniform and triangle tests with dynamic
uniforms enabled and disabled. The installed runner stayed unchanged.

### Counting reused uniform bytes

Each hit on a [guest uniform](#reusing-short-guest-uniforms) used to
look up a statistics entry by the address of its name. The renderer
now increments a dedicated byte count and publishes it when collecting
statistics. A report containing only hits still includes the padded
bytes saved, even if there were no fresh uploads.

We alternated [optimized test binaries](development.md#timing-uniform-cache-hits)
on CPU 4. In an initial 16 pairs the direct counter won 11 pairs at
4 KiB but its median batch took 5.9% longer. We repeated the experiment
with two warmup pairs and 48 measured pairs. The times below are medians
for 131,072 consecutive hits. Savings per hit use the median difference
within pairs.

| Bytes | Map ms | Direct ms | Faster pairs | Saved ns/hit |
| ---: | ---: | ---: | ---: | ---: |
| 12 | 1.430 | 1.126 | 48/48 | 2.34 |
| 128 | 1.501 | 1.140 | 48/48 | 2.74 |
| 512 | 1.893 | 1.425 | 48/48 | 3.56 |
| 4096 | 5.369 | 4.906 | 38/48 | 3.48 |

We trained each host build on both routes. The six translated bundles
and shared guest library matched. With 100 items per submission we
ran the direct counter first in the forest and second in the room.
Replay wait measures acquisition of the NVN lock. The copy-back column
times the flush before publishing resident results. These durations
can overlap and should not be added.

| Route | Counter | FPS | p95 ms | Replay ms/frame | Replay wait ms/frame | Copy-back ms/frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Direct | 34.939 | 40.533 | 21.519 | 2.277 | 0.636 |
| Forest | Map | 35.065 | 41.003 | 21.541 | 2.323 | 0.402 |
| Room | Map | 36.181 | 32.856 | 13.855 | 0.696 | 0.255 |
| Room | Direct | 36.514 | 31.994 | 13.791 | 0.678 | 0.268 |

The direct counter saved time in isolation. One pair per route with
opposite FPS changes gives no clear gameplay result. All 4,800 measured
intervals exceeded 16.67 ms. Both checkpoints retained their checksums.
No GPU operations were skipped, no submissions were stale and no sync
timed out.

The largest guest NVN lock holders on the direct build were
`nvnSyncWait` in the forest (0.854 ms/frame) and
`nvnMemoryPoolInvalidateMappedRange` in the room (0.588 ms/frame).
The renderer recovered all 830,488 forest and 990,717 room resident
ranges from completed visibility reports, with zero mirror readback
batches. The counters record completion after flushing. They do not
show how many reports were already available before the flush.

### Separating the forest approach from the deck

We used the [uniform index build](#choosing-a-uniform-upload-by-address-and-length)
with 100 items per submission and `ECHORA_FRAME_THREAD=85`. We split
the counters at present 3,900 in the same run. The last 20 approach
intervals are included in the first row. Times are ms per interval.
The guest, replay and pool finalization waits overlap.

| Presents | Frame | Thread 85 guest | Replay | Replay lock wait | Pool wait | Draws |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3800–3900 | 38.87 | 24.22 | 30.45 | 3.13 | 8.38 | 2,119 |
| 3880–3900 | 49.74 | 32.00 | 40.04 | 3.10 | 14.06 | 2,390 |
| 3900–4600 | 26.26 | 15.05 | 19.59 | 2.19 | 1.65 | 1,267 |

The approach ran at 25.726 FPS and the deck at 38.086. The slowest
interval ended at present 3,892. It lasted 71.211 ms with 2,649 draws,
51.70 ms of replay and 28.22 ms of pool waits.

We then ran the [two sections separately](development.md#repeatable-gameplay-benchmarks)
with `ECHORA_GPU_TIME=1`. Timing the draw phases adds overhead. Compare
the columns within this table. The renderer and texture phases are
part of drawing, which itself is part of replay. The waits are on
other threads.

| Per interval | Approach | Deck |
| --- | ---: | ---: |
| Draws | 2,265 | 1,264 |
| Time per draw, µs | 9.422 | 9.853 |
| Drawing, ms | 21.340 | 12.457 |
| Binding textures, ms | 5.182 | 3.466 |
| Renderer commands, ms | 2.270 | 1.698 |
| Renderer views and sizes, ms | 1.443 | 0.700 |
| Replay, ms | 34.263 | 20.957 |
| Wait before releasing a memory pool, ms | 10.265 | 2.473 |
| Wait before releasing a texture, ms | 5.260 | 0.097 |

The approach issued 79% more draws at a slightly lower cost per draw.
Drawing accounted for 8.883 ms of the 13.306 ms replay difference.
The 114 programs loaded from binary on approach took 17 ms over all
100 intervals. Neither section created a program from SPIR-V.

We tried the [pool wait preemption policy](#preempting-guest-threads-during-memory-pool-waits)
during texture finalization. Both settings ran in one diagnostic
executable with 87 control-flow mismatch warnings from the reused
profile. The full forest trial ran first with polling and then
without. Room order was reversed.

| Route | Texture polling | Texture waits | Interruptions during texture waits | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | On | 90 | 0 | 36.465 | 37.916 |
| Forest | Off | 87 | 0 | 36.542 | 37.581 |
| Room | Off | 0 | 0 | 36.123 | 32.540 |
| Room | On | 0 | 0 | 35.974 | 32.501 |

The forest trial interrupted 4,846 memory pool waits and no texture
waits. We removed texture polling. The pool regression now checks
that an initialized pool survives two interruptions, its argument
and return address remain intact and dispatch releases it exactly
once on retry. All 6,400 intervals across the seven runs exceeded
16.67 ms. No run skipped GPU operations, submitted stale lists or
timed out on synchronization. Both checkpoint checksums matched.

### Keeping bindings across descriptor changes

When a queue selects a new descriptor epoch it clears its cached
bindings. A private probe compared the texture and sampler slots in
each discarded handle against the registrations replaced between the
two epochs. It retained the last 512 replacements and ignored pool
identity when testing for overlap. The history covered every
transition with entries. The 3,871 forest transitions dropped
521,574 entries and the 6,439 room transitions dropped 784,826.
None of those handles named a changed slot.

We tried retaining current bindings on forward transitions within a
frame. Reading any older registration marked the queue for a full
clear at its next transition. Slot registration still evicted matching
handles on every queue. Uploads still needed their first check in
each new frame. In separate diagnostic runs the fraction of ordinary
binding requests that missed went from 10.07% to 10.08% in the forest
and 12.93% to 13.01% in the room. The builds reused compiler feedback
with 294 and three control flow warnings respectively. We dropped the
change based on the lack of extra hits. The number of entries discarded
overstates how many would be useful again.

### Looking up texture pool flags

A CPU-uncached texture must reflect guest writes even between draws
in the same frame. Upload validation and binding reuse both consult
the pool flags. We tried adding the pool handle to the decoded texture
properties and looking up flags in the live allocation record. Pools
without a published allocation still used the object builder.

Each pair below used adaptive submissions and warm shaders. We trained
the trial and control on both routes. Both applied profiles without
warnings and used identical guest and translation libraries. The
control is the release runner from `57dcd881`. Values show control → trial.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 36.147 → 36.815 | 37.935 → 38.759 | 21.083 → 20.685 | 8.614 → 8.410 |
| Forest | First | 36.603 → 36.848 | 37.160 → 37.571 | 20.791 → 20.347 | 8.437 → 8.304 |
| Room | First | 39.147 → 38.182 | 30.170 → 31.209 | 13.852 → 13.932 | 8.521 → 8.445 |
| Room | Second | 39.428 → 38.907 | 29.736 → 30.461 | 13.854 → 13.615 | 8.470 → 8.323 |

Draws took less time in all four pairs. Room FPS fell twice and p95
increased in all four pairs. We removed the extra field and tested
just the change to the pool lookup.

The smaller version keeps the existing texture storage lookup. It
reads the flags from the allocation indexed by the current pool
handle, falling back to the pool builder until the allocation is
published. It retains no flags across lookups. We trained this version
on both routes without warnings and repeated the comparison against
the same control with matching guest and translation libraries.

| Route | Trial ran | FPS | p95 ms | Replay ms/frame | µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 36.578 → 36.725 | 36.534 → 36.616 | 20.432 → 20.538 | 8.341 → 8.236 |
| Forest | First | 35.977 → 36.709 | 39.731 → 36.309 | 21.163 → 20.440 | 8.435 → 8.272 |
| Room | First | 38.815 → 38.652 | 30.231 → 30.732 | 14.079 → 13.781 | 8.591 → 8.454 |
| Room | Second | 39.047 → 39.099 | 29.971 → 29.967 | 14.146 → 13.942 | 8.631 → 8.477 |

We kept the smaller change. Mean time per draw fell 1.3–1.9% in
all four pairs. Forest FPS improved in both orders, though the second
control also issued about 25,000 more draws than the trial. Replay
time fell in both room pairs with under 0.2% difference in draw count.
Room FPS and p95 were mixed. These comparisons cover one title.

All 19,200 intervals in the two release comparisons exceeded 16.667 ms.
Both checkpoint hashes matched. All measured runs used warm shaders
and reported zero skipped GPU operations, stale submissions, sync
timeouts and double dispatches.

### Why texture bindings miss

A private host build classified ordinary draw binding misses before
resolving the requested texture. We counted another miss on the same
texture object within a present on the same host thread as a repeat,
even if the handle or view changed. Repeats overlap the other columns.

| Route | Misses | Handle absent | Upload from earlier present | Pending writes | Repeats |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 529,580 | 529,061 | 519 | 0 | 26,884 |
| Room | 768,441 | 768,441 | 0 | 0 | 37,345 |

Of these misses, 452,978 forest and 634,321 room resolutions produced
cacheable uploads. Only 13 in the forest and none in the room produced
CPU-uncached uploads. These are binding resolutions. An existing
renderer upload can still pass its texture checks without copying pixels.
At most 5.1% of misses repeated a texture within the measured scope.

With 100 items per submission the diagnostic reached 35.755 FPS in
the forest and 35.902 FPS in the room. All intervals exceeded 16.67 ms.
The compiler reported 110 control-flow mismatches against reused host
feedback. The guest library and all six translated bundles matched
the control. Both checkpoint hashes passed, with zero double dispatches,
skipped GPU operations, stale submissions or sync timeouts.

### Skipping unrelated descriptor registrations

A second diagnostic counted entries inspected by descriptor registration
across all queues. Descriptor visibility changed about four to five
times per frame, clearing the active queue's resolved bindings. These
clears account for most removals. They remain necessary for submissions
that refer to older descriptors.

| Route | Registrations | Entries scanned | Removed by registration | Removed by visibility changes | Removed by invalidation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 90,670 | 42,662,883 | 0 | 515,679 | 23,395 |
| Room | 178,372 | 86,049,549 | 0 | 780,184 | 311 |

Each queue now allocates a 1 KiB bitmap on its first binding. Half
tracks texture IDs modulo 4,096 and half tracks the 12-bit sampler
IDs. Insertion sets both bits. A missing bit rules out any matching
handle. A set bit still requires the exact scan, including after a
collision or removal. Only clearing or replacing the whole memo
resets its bits. Descriptor history and pool invalidation still run.

We alternated [registration benchmarks](development.md#timing-descriptor-registration)
on CPU 4 for two warmup pairs and 16 measured pairs. Values are
median nanoseconds per registration with 512 cached handles.

| Slot | Full scan | Bitmap | Faster pairs |
| --- | ---: | ---: | ---: |
| Absent, bit clear | 477.7 | 10.2 | 16/16 |
| Absent, bit collision | 475.2 | 488.5 | 2/16 |
| Match with reinsertion | 505.7 | 520.8 | 5/16 |

We ran one private executable with and without the early return,
reversing order for the second pair on each route. Both settings
maintained the bitmap and counted candidate and inspected entries.
The lock column measures NVN ownership during texture registration.

| Route in run order | Scan | Entries inspected/frame | Lock µs/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Full | 53,367 | 338.1 | 34.800 | 41.541 |
| Forest | Filtered | 6,500 | 244.6 | 34.462 | 41.664 |
| Room | Filtered | 5,751 | 102.4 | 35.992 | 32.706 |
| Room | Full | 54,618 | 183.5 | 36.442 | 32.536 |
| Forest | Filtered | 6,480 | 264.6 | 35.246 | 37.582 |
| Forest | Full | 53,439 | 339.0 | 35.054 | 38.913 |
| Room | Full | 53,483 | 181.2 | 36.265 | 32.333 |
| Room | Filtered | 5,632 | 101.2 | 36.243 | 32.348 |

The filter skipped 88–90% of candidate entries and shortened lock
ownership in every pair. FPS fell in three pairs, with the largest
drop at 0.450 FPS. We kept the reduction in registration work. These
runs establish no overall frame rate gain. The installed runner stays
unchanged.

The diagnostic counting removals reused compiler feedback with 63
control-flow mismatches and the paired build had 180. Translated bundles
and the guest library matched the control. Across these ten runs all
12,000 intervals exceeded 16.67 ms. Both checkpoint hashes passed.
There were no double dispatches, skipped GPU operations, stale
submissions or sync timeouts.

### Copying cached texture bindings into the draw

The [approach and deck](#separating-the-forest-approach-from-the-deck)
recorded 9,991.53 and 5,375.63 texture binding cache hits per interval,
respectively. We tried inserting the source and sampler directly into
the draw table while borrowing the validated entry. We also moved
eviction into a separate function called only for changed targets or
pending evictions. Both variants kept the same GPU write checks.

A reused compiler profile produced 207 control-flow mismatch warnings
in the baseline and 212 in the trial, including the trial draw function.
We trained each host build on both routes with identical translated
libraries. Both applied builds had zero warnings. We used 100 items
per submission and reversed the run order for the second pass.
Replay and p95 are milliseconds per interval. Each pair shows baseline
then trial, regardless of run order.

| Route | First run | µs/draw | Replay | FPS | p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Trial | 8.818 → 8.446 | 21.434 → 21.048 | 35.501 → 35.424 | 37.376 → 42.277 |
| Forest | Baseline | 8.622 → 8.562 | 20.962 → 20.797 | 36.100 → 35.935 | 36.721 → 38.474 |
| Room | Baseline | 8.561 → 8.332 | 13.815 → 13.366 | 36.170 → 36.011 | 32.568 → 32.493 |
| Room | Trial | 8.644 → 8.530 | 13.994 → 13.839 | 36.287 → 37.173 | 32.611 → 31.500 |

Replay saved 0.155–0.449 ms per interval. Work varied even on the
same route. The first forest trial issued 1,132,278 draws against
1,098,653 in the baseline. The second issued 1,096,697 against
1,102,102. Forest p95 rose both times and only one room run gained
FPS, so we kept the existing binding path. All 9,600 measured
intervals exceeded 16.67 ms. No GPU operations were skipped, no
submissions were stale and no sync waits timed out. Both checkpoint
checksums matched.

### Comparing graphics inputs before encoding push constants

The [uniform reuse build](#rechecking-guest-uniforms-across-draws)
recorded 42 of 5,309 forest replay worker samples and 45 of 7,142 room
samples at the same vector store in a 128-byte block copy in draw setup.
The room sample collection overlapped a build. We used these profiles
to locate the copy and ran the timing comparisons separately.

We tried comparing the vertex fetch parameters, the page table and the
resolution scale's exact bits before encoding the graphics ABI block.
The translator prefix stays zero in this block. Texture rescaling keeps
its own push range. A new program or command buffer still invalidates
both ranges. Each draw still records its page table use.

The byte test covered both halves of the device addresses, the instance
base, attribute mask, five scales and their inverses, the page range
and all 80 prefix bytes. The triangle test passed on the Radeon and
on Lavapipe with Vulkan validation enabled.

On CPU 4 and the Radeon, we alternated the order of the two release
builds for 16 pairs after two warmup pairs. Each value is the median of
the process medians from the [indexed draw benchmark](development.md#timing-indexed-draws).

| Uniform source | Original ns/draw | Trial ns/draw | Faster pairs |
| --- | ---: | ---: | ---: |
| Fresh ring offsets | 980.75 | 971.0 | 12/16 |
| Shared offsets | 945.0 | 929.0 | 11/16 |

We trained a fresh host profile on both routes. Code and read-only data
matched the control in all six translated libraries. The first two rows
cover 800 forest intervals each, the last two 1,600 room intervals each.

| Route | Build in run order | FPS | p95 ms | Replay ms/frame | Draw µs/draw |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Trial | 34.940 | 41.387 | 21.557 | 8.752 |
| Forest | Control | 35.238 | 39.223 | 21.310 | 8.712 |
| Room | Control | 35.666 | 33.488 | 13.959 | 8.774 |
| Room | Trial | 35.857 | 32.744 | 13.927 | 8.715 |

The steady forest section ran at 37.620 versus 37.552 FPS. Room replay
cost 16.259 versus 16.247 µs per draw, with 4,138 fewer draws in the
trial. The isolated improvement did not carry through consistently.
We dropped the new representation and kept the byte comparison. The
triangle test now isolates page table changes from stream stride changes
and checks that changing, repeating and restoring the first instance
requires exactly two ABI pushes.

All 4,800 intervals exceeded 16.67 ms. Both save checksums matched.
No run skipped GPU work, used stale submissions or timed out on sync.

### Querying texture flags without waiting for replay

In the [60-interval timelines](#guest-work-between-presents) we paired
each worker's `nvn-lock-wait` span with its next NVN call. The workers
called `nvnTextureGetFlags` 111 times per interval in the forest and
111.3 in the room. Their combined waits before this getter averaged
625 and 73 µs per interval respectively. These spans include tracing
overhead and can overlap each other.

A trial published the two return registers for flags with the texture's
entry in the object registry. This let workers read the immutable value
without waiting for the replay lock. Finalization removed the entry.
A test checked unset flags, a duplicate initialization, a pending replay,
a new texture at the same address and a different object at that address.

We trained the changed runtime on both routes. All six translated
libraries matched in code and read-only data. The controls recorded
89,649 and 175,113 calls to the getter under the NVN lock. The trial
handled them through the recorder, outside the locked call counts.
Wait times below are ms per interval. Worker wait sums across threads.

| Route | Build in run order | FPS | p95 ms | Worker NVN wait | Replay lock wait | Replay ms/frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Registry | 35.022 | 38.398 | 4.809 | 2.391 | 21.827 |
| Forest | Control | 35.722 | 39.523 | 5.112 | 2.222 | 21.309 |
| Room | Control | 35.979 | 32.953 | 1.672 | 0.682 | 13.963 |
| Room | Registry | 35.887 | 32.836 | 1.731 | 0.720 | 14.223 |

Forest worker waits fell by 0.303 ms per interval. Replay lock wait
and replay time rose on both routes, and neither route improved mean
FPS. We dropped the extra registry state. Every measured interval
exceeded 16.67 ms. No GPU operations were skipped and neither route
reported stale submissions or sync timeouts. Both save checksums matched.

### Separating the replay handoff from the chunk limit

`ECHORA_REPLAY_HANDOVER=N` changes how soon replay can yield the NVN
lock to another caller. It leaves the maximum piece length unchanged.
We kept that maximum at 96 commands and used 100 items per GPU submission.
The default minimum is 24 commands. Input dependencies can always stop
replay sooner. The option is read once when the runtime builds the budget.

We used one diagnostic binary for all ten runs. Its reused host profile
gave 12 control-flow mismatch warnings. Code and read-only data in all
six guest libraries matched the control. Compare rows within this table.
Worker wait sums the time guest workers spent acquiring the NVN lock.
Replay wait measures the replay thread acquiring that lock. The two
columns use ms per interval and overlap other work.

| Route in run order | Minimum | Pieces | Worker wait | Replay wait | Replay ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 8 | 455,289 | 4.327 | 2.374 | 21.570 | 35.415 | 39.695 |
| Forest | 24 | 340,224 | 5.015 | 2.230 | 20.844 | 35.869 | 37.788 |
| Room | 24 | 424,596 | 1.665 | 0.688 | 13.631 | 35.940 | 32.462 |
| Room | 8 | 475,935 | 1.532 | 0.679 | 13.732 | 35.989 | 33.071 |
| Room | 48 | 392,271 | 1.829 | 0.625 | 13.514 | 37.002 | 32.224 |
| Forest | 48 | 293,455 | 6.165 | 2.045 | 21.023 | 35.345 | 39.101 |
| Room | 48 | 399,763 | 2.014 | 0.673 | 13.850 | 36.353 | 32.523 |
| Room | 24 | 427,505 | 1.663 | 0.694 | 13.940 | 36.517 | 32.307 |
| Forest | 24 | 343,974 | 5.038 | 2.242 | 21.080 | 35.848 | 37.375 |
| Forest | 48 | 291,162 | 6.181 | 2.113 | 20.905 | 35.687 | 37.442 |

Earlier handoff shortened worker waits on both routes but cost replay
more pieces. Later handoff reduced replay lock waits at the expense of
worker waits. The first room run at 48 drew 1,354,082 times versus
1,374,995 at 24. Its FPS gain did not repeat when we reversed the room
order. Both forest comparisons favored 24. We retained the default.

All 12,000 intervals exceeded 16.67 ms. The first forest run recorded
one CPU write waiting 3 ms for queued GPU reads. All others recorded
none. There were no skipped GPU operations, stale submissions or sync
timeouts. Both checkpoint hashes matched.

### Streamlining guest atomic checks

In both [uniform reuse](#rechecking-guest-uniforms-across-draws)
profiles, compare-and-swap, fetch-add and acquire loads appeared among
the shared guest library's busiest helpers on threads 62–66. The room
profile overlapped compiler activity. We used it only to identify
functions and measured gameplay separately.

The compiler prepared formatting arguments on the successful path of
width and alignment checks. The error cases now construct the same traps
in cold functions. The compare-and-swap entry point inlines the native
operation. Native casts truncate the operands to the element width.
The unaligned path masks the expected value before comparing it with
the extracted lane and masks the replacement before merging it. The
access widths, memory orders and 16-byte boundary check are unchanged.

The [shared library benchmark](development.md#timing-shared-atomic-operations)
ran on CPU 4 of the Ryzen 7 5800X3D. After two warmup pairs, we alternated
order for 16 pairs. Values are medians of the process medians. Each case
ran faster in all 16 pairs.

| 32-bit operation | Aligned ns before → after | Offset one ns before → after |
| --- | ---: | ---: |
| Successful compare-and-swap | 6.79 → 4.72 | 9.88 → 8.17 |
| Failed compare-and-swap | 6.75 → 4.70 | 8.34 → 5.96 |
| Fetch-add | 5.59 → 4.74 | 11.58 → 9.05 |
| Swap | 5.66 → 4.72 | 12.35 → 11.25 |
| Acquire load | 3.09 → 2.43 | Requires alignment |

We compared the original uniform reuse runner with a copy in which
only the shared guest library changed. All six translation bundles
and the runner matched byte for byte. Both builds used the same
linker order files. Only 25 of the 100 guest library entries matched
symbols in each build, so the intended profile layout was incomplete.

We used 100 items per submission and measured presents 3800–4600 in
the forest and 4000–5600 in the room. Guest throughput counts millions
of guest instructions per second of guest execution summed across
threads 1 and 62–72. Those threads can overlap.

| Route in run order | Library | Draws | Guest MIPS | Replay ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | New | 1,101,645 | 252.94 | 21.307 | 35.433 | 38.303 |
| Forest | Original | 1,104,773 | 248.84 | 21.420 | 35.526 | 37.214 |
| Room | Original | 1,374,783 | 273.06 | 13.782 | 36.012 | 32.536 |
| Room | New | 1,374,865 | 275.63 | 14.262 | 36.242 | 32.150 |
| Room | New | 1,379,780 | 272.54 | 13.934 | 36.019 | 33.083 |
| Room | Original | 1,384,028 | 274.15 | 13.885 | 35.956 | 32.608 |
| Forest | Original | 1,095,309 | 249.23 | 20.989 | 35.450 | 38.554 |
| Forest | New | 1,130,947 | 248.68 | 22.014 | 35.162 | 39.099 |

Both forest pairs lost FPS and had longer p95 intervals. The larger
loss coincided with 3.3% more draws and 1.025 ms more replay per frame.
Both room pairs gained slightly in mean FPS, with mixed p95 results.
Guest throughput improved in the first two pairs and fell in the
reversed pairs. We kept the cheaper individual operations in the shared
library. These runs do not establish a gameplay speedup.

All 9,600 intervals exceeded 16.67 ms. No GPU operations were skipped,
no submissions were stale and no sync timed out. Both save hashes matched.

### Refreshing guest library symbol order

Only 25 of the 100 names in the [guest library order file](codegen-speed.md#profile-guided-code-layout)
matched the build with streamlined atomics. In a private copy we matched
53 more by ignoring the Rust crate disambiguator on Echora crates when
there was exactly one candidate. We used the current symbol names in
the original rank order and omitted the 22 unresolved entries. This
controlled experiment kept the old ranking. For routine builds use a
fresh profile instead.

The same 78 functions occupied 71,363 bytes in each build. Their
address ranges touched 32 distinct 4 KiB pages before relinking and
18 after. The first ten went from 13 pages to four. These are static
counts from symbol addresses and sizes. The executable mapping was
smaller than a whole 2 MiB page. The runner, six translated libraries
and exported guest symbol names and types matched.

All eight Radeon runs moved 180 MiB from seven mappings to huge
pages. The submission limit, windows and guest instruction rate
calculation follow the [atomic helper trials](#streamlining-guest-atomic-checks).

| Route in run order | Order | Draws | Guest MIPS | Replay ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Forest | Refreshed | 1,094,786 | 248.33 | 21.331 | 35.359 | 39.047 |
| Forest | Original | 1,118,878 | 247.63 | 21.444 | 35.565 | 39.632 |
| Room | Original | 1,377,890 | 269.84 | 14.023 | 35.717 | 33.103 |
| Room | Refreshed | 1,372,931 | 274.62 | 13.920 | 36.186 | 32.197 |
| Room | Refreshed | 1,375,455 | 277.15 | 14.029 | 36.360 | 32.224 |
| Room | Original | 1,371,782 | 269.93 | 13.883 | 35.800 | 32.664 |
| Forest | Original | 1,116,405 | 247.91 | 21.470 | 35.526 | 39.539 |
| Forest | Refreshed | 1,093,887 | 252.68 | 20.958 | 36.236 | 37.077 |

The room gained 0.469 and 0.560 FPS in opposite run orders. The
forest lost 0.206 FPS and gained 0.710 FPS. Both refreshed forest
runs drew about 2% fewer times than their controls. Guest throughput
rose and p95 fell in all four pairs, although the first forest
throughput change was under 0.3%. We retained the private build for
further comparisons. With only two pairs per route and variable
draw counts, these results cannot establish a forest FPS gain or
predict the effect of regenerating the entire layout on another title.

Every one of the 9,600 intervals exceeded 16.67 ms. Neither route
skipped GPU operations, submitted stale lists or timed out on
synchronization. Both checkpoint checksums matched.

### Prefetching the first texture samples

The AVX2 loop for contiguous live storage above 16 KiB through 1 MiB
[prefetches 16 chunks ahead](#reading-texture-samples-ahead-on-avx2).
We also tried prefetching both ends of the first 16 chunks before
the loop. A standalone check compared all sample bytes and the
readability mask for 64 starting offsets and eleven storage sizes
from 16,385 bytes through 16 MiB. All matched the original.

We switched the extra prefetch on and off in one private runner.
It reused compiler feedback with 176 control-flow mismatch warnings.
The six translated bundles and shared library matched the
[refreshed layout](#refreshing-guest-library-symbol-order). We used
the same submission limit of 100 and the same present windows.
The time per check includes all storage sizes.

| Route in run order | Extra prefetch | Draws | Checks | µs/check | Check ms/frame | Replay ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | On | 1,120,707 | 458,971 | 2.760 | 1.583 | 21.103 | 35.432 | 39.914 |
| Forest | Off | 1,094,783 | 448,212 | 2.711 | 1.519 | 20.666 | 36.183 | 36.771 |
| Room | Off | 1,374,017 | 631,958 | 2.676 | 1.057 | 13.661 | 35.715 | 32.673 |
| Room | On | 1,373,471 | 632,441 | 2.675 | 1.058 | 13.859 | 36.081 | 32.805 |

The forest trial did more work and cost more per check. Room check
time barely changed. Both routes spent longer in replay. We dropped
the extra prefetch. All 4,800 intervals exceeded 16.67 ms. There were
no skipped GPU operations, stale submissions or sync timeouts. Both
save hashes matched.

### Texture check time by storage size

We split the [existing timer](development.md#testing-texture-cache-checks)
by storage size without adding clock reads. Each check contributes to
one range. We sum its duration with the other checks before rounding
the overall total. This includes complete shadow comparisons and
chunk hash checks, so a size range alone cannot identify the sampler.

A separate runner with the original prefetch schedule produced the
following counts and times. The compiler reported 207 control-flow
mismatches against the reused host profile. We used these runs to
locate costs within each route. The previous table used a different
executable. Each upper bound below is inclusive.

| Raw storage | Forest checks | Forest ms/frame | Room checks | Room ms/frame |
| --- | ---: | ---: | ---: | ---: |
| Up to 16 KiB | 69,089 | 0.0671 | 91,520 | 0.0430 |
| 16–64 KiB | 75,128 | 0.2309 | 120,424 | 0.1823 |
| 64–256 KiB | 151,219 | 0.5790 | 186,234 | 0.3529 |
| 256–1024 KiB | 117,938 | 0.4625 | 165,222 | 0.3174 |
| 1–16 MiB | 40,495 | 0.1829 | 64,452 | 0.1389 |
| Over 16 MiB | 2,412 | 0.0187 | 4,801 | 0.0181 |
| Total | 456,281 | 1.5411 | 632,653 | 1.0527 |

The counts matched the totals. Summing the reported whole microseconds
by range lost 1 µs in the forest and 3 µs in the room over the full
windows. Storage above 64 KiB through 1 MiB accounted for 67.6% and
63.7% of check time respectively. Even saving all 1.541 ms of forest
checks would leave 19.640 ms of the observed 21.181 ms of replay if
other work stayed constant. Draws alone occupied 12.040 ms in the
forest and 7.374 ms in the room. The timers can overlap.

The forest averaged 35.457 FPS with a 42.114 ms p95. The room averaged
36.132 FPS with a 32.280 ms p95 and 13.717 ms of replay per interval.
All 2,400 intervals exceeded 16.67 ms. No GPU operations were skipped,
no submissions were stale and no sync timed out. Both save hashes matched.

### Aligning the texture sample buffer

The AVX2 sampler writes two 32-byte halves per chunk. Aligning the
thread-local buffer to 32 bytes keeps each store within a cache line
on the Ryzen 7 5800X3D. The source addresses, readability mask, hash
and number of bytes read stay the same. The reference test now covers
all 64 guest address offsets within a line for a 256 KiB texture.

On CPU 4 we rotated the destination in eight-byte steps within a line.
Each batch gathered and hashed 2,048 samples. After two warmups, the
median of 16 batches for 256 KiB textures in a 64 MiB working set was
811 and 816 ns for the two aligned positions and 828–836 ns for the
other six. Results varied more with a 512 MiB working set.

We compared an eight-byte offset with an aligned buffer in the same
private executable. Each pair shows offset → aligned. We ran aligned
first in forest A and room B. Both paths used 100 items per submission
and the same six translated libraries and guest library. Reusing host
compiler feedback gave 190 control-flow mismatch warnings.

| Route | Checks | µs/check | Replay ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest A | 461,075 → 454,518 | 2.618 → 2.549 | 21.911 → 20.980 | 34.626 → 35.987 | 39.549 → 38.769 |
| Room A | 633,141 → 630,007 | 2.651 → 2.608 | 14.283 → 13.953 | 36.188 → 36.148 | 32.440 → 32.408 |
| Forest B | 466,884 → 459,475 | 2.582 → 2.581 | 21.524 → 21.356 | 35.120 → 35.411 | 38.689 → 37.885 |
| Room B | 644,591 → 637,825 | 2.583 → 2.604 | 14.312 → 14.130 | 36.848 → 35.705 | 31.886 → 32.877 |

Every aligned run had fewer checks. Applying each aligned run's
mean time per size range to the corresponding offset run's counts
gives estimated savings of 44, 20, 12 and −3 µs/frame in table order.
This controls for the six size ranges only. The workload also varies
within each range. We kept the alignment for the lower sampling cost
in the isolated test and three of four comparisons. The FPS changes
went in opposite directions between routes. The installed runner
stayed unchanged.

All 9,600 intervals exceeded 16.667 ms. Both checkpoints matched their
hashes and no run reported double dispatches, skipped GPU operations,
stale submissions or sync timeouts.

### Hashing live texture samples during the read

On x86-64 with AVX2 we tested folding each 64-byte stripe directly
into XXH3-64 for contiguous live textures over 16 KiB through 16 MiB.
The 256 stripes form 16 full blocks. The remaining 32 bytes are the
all-readable mask. The final overlapping stripe uses the last 32
bytes already loaded from the guest and the mask. This avoids writing
and rereading 16,416 bytes of scratch per check. The sampled offsets,
shape contribution and hash stay the same. Partial mappings, segmented
textures, other sizes and other hosts keep their existing checks.

We compared the fused and two-pass implementations over 64 offsets
and ten sizes, then 4,096 pseudorandom sizes and offsets. All hashes
matched. A standalone harness on CPU 4 rotated three variants through
a 256 MiB buffer for 15 passes of 4,096 checks each. After three
warmups the median 256 KiB check took 1,490 ns with scratch and
1,168 ns with fusion and prefetch. Without prefetch the fused check
took 1,934 ns. The 2 MiB check took 1,476, 1,142 and 2,242 ns
respectively. The first gameplay trial therefore issued prefetches
through 16 MiB.

The first control, `05f05b2a`, predates the uniform and locked renderer
timers. Across four warm pairs per route, mean µs/check fell from
2.671 to 2.485 in the forest and 2.664 to 2.417 in the room. Mean
FPS went from 36.537 to 36.544 and 38.848 to 38.690 respectively.
We then trained a new control at `642c7180` with both timers. Rows
show this control → trial. Replay and p95 are in ms/frame.

| Route | Trial ran | µs/check | Replay | FPS | p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Second | 2.834 → 2.473 | 20.920 → 20.436 | 36.344 → 37.118 | 40.563 → 35.968 |
| Forest | First | 2.701 → 2.445 | 20.797 → 20.621 | 36.613 → 36.807 | 36.272 → 38.270 |
| Room | First | 2.609 → 2.391 | 13.831 → 13.503 | 38.874 → 38.747 | 30.266 → 30.841 |
| Room | Second | 2.633 → 2.494 | 14.051 → 14.109 | 38.663 → 38.113 | 30.617 → 30.629 |

Both forest pairs improved FPS. In the room both lost FPS and p95
rose. The last room trial recorded 1,505,547 draws against 1,382,405
in its control. Draw time per call fell from 8.604 to 7.795 µs but
the difference in work limits what the per-frame times can tell us.

We repeated the comparison with the original 1 MiB prefetch cutoff,
still hashing directly for all eligible sizes. Both versions used
the same `642c7180` control and the same 100-item submission limit.

| Route | Trial ran | µs/check | Replay | FPS | p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Room | First | 2.664 → 2.624 | 13.601 → 13.930 | 38.517 → 38.124 | 30.531 → 31.177 |
| Forest | Second | 2.644 → 2.544 | 21.002 → 20.847 | 36.214 → 36.378 | 40.057 → 41.560 |
| Room | Second | 2.638 → 2.551 | 13.637 → 13.535 | 38.591 → 38.250 | 30.702 → 30.967 |
| Forest | First | 2.616 → 2.526 | 20.624 → 20.649 | 36.673 → 36.455 | 37.398 → 38.344 |

Both versions cut time per check in every pair. Across the eight
room pairs, seven lost FPS and all eight increased p95. We kept the
two-pass sampler and expanded the [reference test and benchmark](development.md#testing-texture-cache-checks).
All releases applied compiler feedback without warnings and matched
the seven guest and translated library hashes. No release compiled a
shader from SPIR-V. All 38,400 release intervals exceeded 16.67 ms.
All 32 comparison and six training runs passed the checks for skipped
GPU operations, stale submissions, sync timeouts and double dispatches.
Both save hashes matched.

With the retained sampler we ran the expanded benchmark three times
on CPU 4. The median of the three batch medians at 256 KiB rose
from 1,355 ns in the 64 MiB rotation to 2,105 ns across 4,096
starting pages in 256 MiB. At 2 MiB it rose from 1,590 to 3,734 ns.
Both the working set and the address sequence change between modes.
Use the same mode and CPU when comparing implementations.

### Skipping prefetch on short texture strides

On x86-64 with AVX2, the shared contiguous texture sampler now issues
software prefetch hints only above 64 KiB through 1 MiB of raw storage.
It still reads the same 256 evenly spaced 64-byte chunks and uses the
same readability mask and XXH3 hash. The cutoff depends on storage
size alone. We measured one host and one game.

We first randomized the prefetch distance per check across both routes.
With hints disabled, checks above 16 KiB through 64 KiB took 2,292 ns
in the forest and 2,189 ns in the room, compared with 2,452 and 2,449 ns
at the original lead of 16 reads. Above 256 KiB through 1 MiB the
16-read lead saved 334 and 287 ns respectively. A second probe used a
new seed and split checks evenly in expectation between those two paths.
Ordinary reads won in all six 8 KiB bins through 64 KiB on both routes.
Prefetch won in the next three through 88 KiB. These mixed runs shared
cache state and included selection overhead. Reusing the old profile
produced 299 and 246 profile mismatch warnings in the two probe builds.

A standalone comparison on CPU 4 matched hashes for ten sizes at all
64 alignments. At 48 KiB, omitting hints won all 16 alternating pairs
in each rotation. Median gather and hash time fell from 804 to 782 ns
in 64 MiB and from 1,435 to 1,316 ns in 256 MiB. At 72 KiB it rose
from 789 to 793 ns and from 1,473 to 1,496 ns respectively.

We trained the release build on both routes with no profile warnings.
Each pair below compares b0d064d0 with the new build using adaptive
submission. The second pair per route reverses execution order.
Check times cover storage above 16 KiB through 64 KiB.

| Route and pair | µs/check | ms/frame in bucket | FPS | p95 frame ms |
| --- | ---: | ---: | ---: | ---: |
| Forest 1 | 2.457 → 2.273 | 0.2331 → 0.2105 | 36.662 → 37.014 | 37.275 → 37.209 |
| Forest 2 | 2.412 → 2.235 | 0.2294 → 0.2171 | 36.732 → 36.765 | 37.374 → 36.694 |
| Room 1 | 2.376 → 2.201 | 0.1782 → 0.1673 | 39.176 → 39.295 | 29.806 → 29.733 |
| Room 2 | 2.398 → 2.200 | 0.1799 → 0.1654 | 38.560 → 39.247 | 30.338 → 30.220 |

We kept the change for the repeatable reduction in check time. The
11–23 µs saved per frame explain little of the larger FPS swings.
Replay time rose in three pairs and all 9,600 intervals exceeded
16.67 ms. The eight runs recorded no skipped GPU operations, stale
submissions, sync timeouts, double dispatches or SPIR-V builds. Both
save hashes and all seven guest and translated library hashes matched.
The installed runner stayed unchanged.

### Moving eight-byte clears onto the Radeon

We tested a Vulkan fill when a pending GPU read overlapped a clear
and every page mapped to the same shared file range. Both routes
cleared eight bytes per frame this way. A first implementation used
the existing in-place storage write list. This made later CPU reads
flush the queue once per forest frame. A second tracked the submission
of each transfer by file offset, so a CPU read could wait just through
the last overlapping fill, including through an alias.

| Route | Method | Submissions | Replay ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Release lock | 15,546 | 29.156 | 22.045 | 65.452 |
| Forest | GPU fill | 14,825 | 29.416 | 21.994 | 64.164 |
| Room | Release lock | 22,858 | 20.443 | 22.787 | 51.105 |
| Room | GPU fill | 21,309 | 19.290 | 22.984 | 50.754 |

These runs used normal release settings. The second implementation
eliminated pauses at the clear but still had 766 CPU reads waiting for
a fill over 800 forest frames and 1,561 over 1,600 room frames.
It saved 4.6% and 6.8% of submissions respectively. The small changes
in FPS went in opposite directions. We removed the GPU fill experiment
and retained the replay lock change. The next experiment traced those waits to the fence path.

### Waiting for the requested fence after a shared clear

A trace of the previous GPU fill experiment found 1,574 waits for
shared clears in the room window. All came from the general storage
resolution step before an NVN call. The only call taking that path
in the window was `nvnSyncWait` (1,600 calls). Those waits took
431 ms altogether. The median was 352 µs. The trace changed timing,
so the table below uses separate release runs without tracing.

A shared fill writes the imported file directly. Replay invalidates
overlapping bindings and updates resident copies when recording the
clear. A fence marker already makes preceding writes visible to the
host. When there is no marker, the submission barrier includes the
transfer even if there are no shader writes. Waiting for the latest
clear before checking the requested fence could submit later work.

We now keep aligned clears on the GPU when they overlap a pending
reader, the page table matches the file bytes and no separate copy
needs resolving. Explicit CPU reads and queued stores still check
overlapping file ranges, including aliases. A sync wait resolves
outstanding copy-backs and relies on its own marker or submission for
shared fills. On Radeon the regression test waits on an earlier sync
and checks that a newer fill remains unsubmitted. A disjoint alias read
can proceed. An overlapping alias read waits and sees the cleared words
with both neighbors intact.

| Route | Version | Submissions | Replay ms/frame | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Release lock | 15,546 | 29.156 | 22.045 | 65.452 |
| Forest | Fence-aware fill | 14,806 | 28.120 | 22.784 | 62.508 |
| Room | Release lock | 22,858 | 20.443 | 22.787 | 51.105 |
| Room | Fence-aware fill | 21,349 | 19.430 | 23.459 | 47.542 |

The release runs recorded 800 and 1,600 shared clears, respectively,
with no pauses at the clear and no CPU reads waiting for a fill.
Fourteen forest uniform updates waited a total of 47 ms for earlier
GPU reads. Forest frames 3,800–3,899 averaged 15.795 FPS and the
next 700 averaged 24.321 FPS. Guest execution took 25.948 ms/frame
in the forest and 24.821 in the room. It overlaps replay. Both exceed
the 16.67 ms target on each route.

We repeated the release runs in reverse order on `e0cd00c`. The room
reached 23.571 FPS (p95 46.496 ms) with 21,302 submissions and 19.598 ms
of replay per frame. The forest reached 22.037 FPS (p95 69.349 ms) with
14,832 submissions and 29.193 ms of replay per frame. Its last 700
frames averaged 23.530 FPS. Neither repeat paused at a clear or waited
for GPU readers or shared fills. The room improved in both runs compared
with the lock-release control. The forest repeat matched that control,
so the forest gain is uncertain. Neither repeat reported skipped GPU
operations, stale submissions or sync timeouts.

Diagnostic repeats checked all 986 forest and 1,608 room page tables.
None of the 2,400 consecutive thumbnails triggered the blackout or
isolated black or white tile checks. With these diagnostics enabled
the forest averaged 21.162 FPS and the room 22.980 FPS. The forest
had 73 waits for GPU readers totaling 245 ms. Both saves retained
their original hashes. All four runs finished without skipped operations,
stale submissions or sync timeouts. These runs did not reproduce the
intermittent Radeon crash.

### Fixed shader constant loads

An indexed LDC with RZ or indexed ULDC with URZ has a fixed address.
Echora used to reserve the whole constant bank for these instructions.
It now emits direct word loads and tracks the highest byte they need.
Negative signed displacements return zero and keep the descriptor
layout intact. Any genuinely variable access to the same bank still
requires coverage of all 65,536 bytes, regardless of instruction order.

In the [translator regression](development.md#checking-fixed-shader-constant-loads),
a 64-bit load at offset 28 in bank 3 followed by EXIT changed from
274 to 182 SPIR-V words. The recorded bank extent fell from 65,536
to 36 bytes. A fully bound guest buffer therefore requires only a
36-byte copy and 12 bytes of zero padding on the upload path. The
frequency of this pattern on either saved route is unknown. These
checks establish neither a gameplay speedup nor a Radeon fault fix.

### Shared uniform descriptor bounds

The translator records the last word a shader uses. A shader that uses
20 bytes can therefore need two 16-byte vectors. Previously the runtime
could import and protect just 20 bytes while the renderer described
32 bytes to Vulkan. The extra 12 bytes could fall outside the binding
or the selected mapping, or be overwritten by a later CPU command
while the GPU was still using the descriptor.

Replay still checks for producers using the bytes the shader needs.
It selects a shared mapping for those bytes, then checks the entire
vector extent against that same mapping, the binding and the memory
pool. Only a complete range can be shared. The recorded GPU read
covers that range and the renderer uses its exact length. If the tail
is unavailable the runtime copies the used bytes and zeroes the rest
of the vector in the upload ring. This change addresses an ordering
and bounds mismatch. Its connection to the Radeon fault is unknown.

The alias test covers two files starting at the same guest address.
The shorter one wins for 20 bytes and cannot be silently replaced by
the longer one to accommodate a 32-byte descriptor. On the Radeon,
bindings of 20, 21 and 31 bytes took the copy path. A 32-byte binding
protected byte 31 and left the next byte available to the CPU.

With page checks and capture enabled, the forest averaged 21.226 FPS
and the room 22.797 FPS. All 926 forest and 1,610 room page tables
passed. None of the 2,400 thumbnails met the blackout or isolated
black or white tile thresholds. Both routes recorded one shared clear
per frame and zero CPU reads waiting for those clears.

| Normal release run | FPS | p95 ms | Guest ms/frame | Replay ms/frame | Draw ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forest | 21.925 | 64.699 | 27.338 | 29.203 | 16.647 |
| Room | 23.586 | 46.156 | 24.542 | 19.235 | 10.503 |

The forest ran 0.112 FPS below the preceding repeat and averaged
23.264 FPS over its last 700 frames. The room changed by +0.015 FPS.
These single runs show no clear speedup. Draws alone consumed nearly
the entire forest frame budget. Guest execution and replay overlap.
No frame met the 60 Hz budget. All four runs finished without a device
loss, skipped operations, stale submissions or sync timeouts. The
checkpoint hashes matched after the runs.

### Padding GPU-written uniforms without a CPU wait

A temporary forest trace recorded 1,858 deferred uniform reads. We
matched each deferral to the last candidate logged for that submission.
Of these, 1,249 involved a 244-byte binding in bank 8. The shader used
244 bytes, but a direct uniform descriptor would expose 256. Another
549 matched writes with unknown bounds and 60 matched constant banks
used to evaluate texture handles on the CPU.

For a pending bounded write, replay can now keep the last partial vector
on the GPU. It reserves a padded descriptor in the upload ring and clears
only the tail on the CPU. A Vulkan transfer copies exactly the bound
words, ordered after the producer and before the draw. For the 244-byte
case the source is protected for 244 bytes and the other 12 bytes in the
ring are zero. Direct bindings still need full vector coverage. Inputs
needed to compute texture handles, partial words and unsupported mappings
retain the CPU fallback when direct sharing is unavailable.

The [range and pixel tests](development.md#testing-packed-gpu-buffers)
passed on the Radeon. The pixel test also passed with Vulkan synchronization
validation on Lavapipe. During a separate compiler training run,
all 1,027 forest page tables passed their checks. The timings below use
the original guest libraries with a new host profile trained on the forest.

| Route | FPS | p95 ms | GPU copies | Deferred uniform reads | Pool wait s | Replay ms/frame |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Forest | 25.529 | 55.933 | 1,510 | 786 | 4.852 | 22.858 |
| Room | 25.690 | 46.078 | 0 | 2,109 | 6.628 | 15.640 |
| Room repeat | 26.055 | 44.837 | 0 | 2,184 | 5.758 | 15.155 |
| Forest repeat | 25.221 | 62.035 | 1,334 | 781 | 5.002 | 22.971 |

The [preceding scheduler build](#selecting-workers-for-preemption)
recorded 2,272 deferrals, 6.656 seconds of pool waits and 24.197 FPS
in the forest. The new runs averaged 4.9% higher throughput there.
After the first 100 intervals they reached 27.294 and 27.350 FPS.
The repeat also had 82 CPU uniform updates waiting a combined 0.310 s
for queued GPU reads. The other three runs had none. Guest work varied
and the room did not use the new transfers, so these numbers do not
establish a general speedup. All 4,800 intervals exceeded 16.67 ms.
Neither route recorded skipped work, stale submissions or sync timeouts.
Both checkpoint hashes matched.

### Submitting compute writes with unknown bounds early

Tracing producer serials linked 1,415 of 1,744 room waits and 540 of
589 forest waits to one compute program with data-dependent addresses.
The remaining dependencies still need ordering. A trial submitted
unbounded writes immediately on the replay thread while preserving
the wait before the CPU read.

On the same instrumented executable, room presents 4,000–5,600 spent
1.163 s waiting for inputs with ordinary submission and 0.960 s with
early submission. Throughput changed from 26.021 to 26.076 FPS and
p95 from 45.364 to 46.266 ms. Forest presents 3,800–4,600 spent 0.334
and 0.145 s waiting respectively. Throughput changed from 25.338 to
25.282 FPS and p95 from 54.870 to 55.298 ms. The shorter waits failed
to improve frame pacing in this pair. Keep ordinary submission and
report replay input waits independently of lock contention.

### Checking nearby file bytes for pending GPU writes

A trial grouped shared file offsets into 16 KiB ranges. When a range
had no pending bounded writer, reads inside it could use the latest
unbounded or completed submission. Any possible overlap still used
the exact byte lookup. A new write or a change to its file projection
invalidated the result.

The same executable ran the forest route first with this check off,
then on. The second pass reused 4,365,433 checks. Replay time fell from
23.346 to 22.815 ms per frame, but the second run also issued 7,795 fewer
draw calls. FPS changed from 24.881 to 24.893 and p95 from 59.114 to
60.042 ms. Both runs missed every 60 Hz interval and reported no
skipped GPU operations, stale submissions or sync timeouts. The forest
checkpoint checksum matched. We left this extra cache out.

### Room device loss during loading

A lookup experiment remembered positions of imported buffers by file
and page interval. It reused 2,881,696 of 3,543,271 lookups in the forest
and 4,694,324 of 5,671,033 in the room. Normal runs reached 21.974 and
23.812 FPS, compared with 21.925 and 23.586 on `05a7705`. Both p95 times
increased. The forest diagnostic passed 1,009 page checks and the scan
of 800 thumbnails, then the room diagnostic stopped at present 2,715
before the measured window. RADV reported a TCP GPU virtual memory
read fault and device loss. The error surfaced at queue submission
during an instanced indexed draw. It does not identify the offending
command.

All 435 table builds passed CPU address checks, including 417 patches.
This check covers the current table at build time. It cannot establish
the lifetime of every descriptor or identify the table used by a
faulting command. An [earlier forest trial](#buffer-lifetime-during-draw-preparation)
had failed at 2,704 without the lookup experiment. We removed the
experiment, kept the failed report locally and excluded that run from
FPS comparisons.

### Mapping private buffers in one pass

File imports use chunks just under 64 MiB. A private pool already has
one contiguous device buffer. Replay used to repeat binding and report
preparation per chunk, zero every entry before writing and scan the
result for holes. It now prepares the buffer once, clips the run to the
available table slots and clears only the uncovered tail. File imports
keep their chunk limit and use the same bounded address writer.
Split file mappings now borrow the recorded pieces during the walk.

A [Lavapipe benchmark](development.md#checking-gpu-page-mappings)
mapped subranges starting one page into an existing private buffer.
Each batch checked every generated address. These are median times
over 12 pairs pinned to one CPU with alternating build order. Each
sample used the median of 21 batches.

| Mapped bytes | Previous µs | Revised µs |
| --- | ---: | ---: |
| 4 KiB | 0.065 | 0.062 |
| 8 MiB | 1.460 | 0.530 |
| 129 MiB | 22.943 | 7.520 |

The test excludes initial allocation, guest uploads, table publication
and shader execution. Gameplay performance remains unmeasured.

### Retrying missing GPU pages

A queue replay view cannot look up file offsets in the guest page
table. Replay marked incomplete mappings for retry, but a matching
pool and share generation returned the cached table before the retry
could run. The forest's task shaders can loop on zero-filled headers,
so keeping a gap after the file becomes available can be expensive.

Each build now remembers whether any host-visible mapping needs a
checked lookup. Repeated replay calls reuse that table. The next call
with access to guest mappings retries the incomplete rows once, even
when another replay build carried them forward. A failed checked
lookup waits for a mapping change before trying again.

A checked lookup can also find a file range before a pool has published
its offsets. The runtime now records these temporary ranges for whole
chunks and individual runs. Releasing overlapping file bytes invalidates
the affected rows before the next incremental build. Publishing a pool's
offsets removes its temporary records.

Two [software Vulkan tests](development.md#checking-gpu-page-mappings)
reproduced the missed retry and four stale addresses. The latter used
a resident allocation in place of an imported buffer and inspected the
table without dispatching a shader. After the fix, releasing the same
offset in another file preserved the mapping. Releasing the alias
cleared all four entries. Actual DMA imports, the connection to Radeon
device loss and the effect on gameplay timing remain unverified.

### Copying changed page table entries

When a mapping changed from one device address to another, replay
stopped comparing entries and copied every supplied patch into the CPU
table. It also marked the entire patch for upload to recycled buffers.
A full table supplied as one patch could therefore cause megabytes of
writes for one changed address.

For an unchanged table extent and first page, replay now compares
blocks of 512 entries and merges adjacent changed blocks within each
patch. Only those runs update the CPU table and the dirty ranges of
retired buffers. A single short patch uses its original slice. Newly
allocated buffers still receive the entire table. The rules for keeping
old buffers alive through submission and completion are unchanged.

The [Lavapipe benchmark](development.md#checking-gpu-page-mappings)
alternates the first entry between two live addresses in a table of
262,144 entries. Each run took the median of 41 replacements after
two warmups. These are medians over 12 pairs pinned to one CPU with
alternating build order, excluding flushes and verification.

| Supplied entries | Previous µs | Revised µs |
| ---: | ---: | ---: |
| 1 | 0.215 | 0.210 |
| 4,096 | 1.410 | 0.900 |
| 262,144 | 77.605 | 35.515 |

An additional test keeps a recorded reader on the old table and checks
the untouched middle and partial final block after recycling. The timing
covers sparse changes. Dense replacements, gameplay FPS and Radeon
stability remain unmeasured for this change.

### Reusing an empty page table

Vulkan buffers have a minimum allocation of one word in Echora's page
table code. Empty tables and one-page tables therefore share a recycling
bucket. On Lavapipe we seeded the unused word of an empty table with
`0xdead0000`, switched to two pages, flushed, then requested one page
without supplying a patch. The CPU entry was zero but the recycled
Vulkan buffer still held the seeded address. No shader accessed it.

Retiring an empty table now marks the unused word for rewriting.
The same test reads zero after reuse. NVN rounds nonempty tables to
multiples of 262,144 pages, so this one-page case does not explain
the observed room failures.

A separate check rejects a replaced table address or mismatched page
bounds before recording a new draw or dispatch. Tests change the first
page for a vertex fetch and the page count for a compute shader, then
restore the binding and check the rendered pixels or output word.
Previously recorded commands retain their original allocation. The
check cannot distinguish a recycled address with identical bounds
or verify the lifetime of each allocation referenced by the table.

### Overlapping pools in incremental page tables

On Lavapipe an incremental update gave one of four GPU pages a different
device address from a full rebuild. Both buffers were live. A new pool
appeared before two existing pools in registry order. Writing its pages
overwrote an entry belonging to the next pool, whose unchanged storage
signature let it skip remapping.

The mapping loop now checks each carried pool against pages cleared or
rewritten so far. Restoring one pool can overwrite a later pool, so each
write extends the sorted set of changed pages. This folds the previous
separate invalidation pass into the mapping loop. The [regression test](development.md#checking-gpu-page-mappings)
checks the winning addresses and compares all four pages after a full
rebuild. Whether this case occurs in the Radeon crashes is unknown.

An isolated CPU timing moved one of 4,096 disjoint one-page pools to
the adjacent page. With the middle pool moving, four runs measured
18.60–18.81 µs before and 17.58–17.66 µs after. Each run alternated
build order over 16 pairs, taking the median of 80 iterations per
sample and the upper median across pairs. Moving the first or last
pool showed more variation, including one slower run. This measures
carrying mappings and selecting changed pages with synthetic signatures.
It excludes driver calls, uploads and gameplay.

### Images referenced by later texture pool users

An image could outlive its last explicit binding. A later batch using
the same bindless texture set can still see descriptors outside the
subset it supplied. On software Vulkan we bound two images, retired
the first in one batch, then bound only the second image in a later
batch. Completing the first fence cleared the first descriptor while
the later set was still in use. The test examined the set's bookkeeping
without asking a shader to sample released memory.

The renderer checks the active and spare sets for references to any
view of a retiring image. It keeps that image until those uses finish.
After each fence it rechecks held images. If the next pool bind would
keep them alive, it waits for their users before reusing the set.
The test now covers both a later recording and a submitted batch.
Both software Vulkan and Radeon passed. This establishes a lifetime
bug independently of the driver fault. The failed report cannot tell
us whether its shaders used a retired view.

The first room diagnostic after the lifetime fix, without the lookup
experiment, also lost the device while loading. The script stopped
before running the forest. Both failures occurred after two logged
920 MiB device-local allocations and before the room window starts
at present 4,000. In the view lifetime build, the location logged for
both allocations (`renderer.rs:7716` at `a80ecbe`) allocates memory for
a Vulkan image. The log does not identify its format, dimensions or
role in the failure. RADV reported a TCP read fault in both cases.

| Room failure | Present | Draws | Dispatches | Tables checked | Patches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lookup experiment | 2,715 | 41,961 | 9,914 | 435 / 435 | 417 |
| View lifetime fix alone | 2,777 | 42,738 | 9,690 | 430 / 430 | 411 |

Neither run produced a gameplay frame rate. The second report had no
counter for a view retained by a later pool user. Both saves kept their
checksums. The lookup experiment was absent from the second failure
and the new guard did not prevent it. We stopped hardware runs after
the recurrence. The benchmark now separates retention counts before
and after the profiling reset, so loading events survive a complete run.

### Unpacking large textures during loading

Both room failures logged a 12,288 × 12,288 D16 upload before the
two 920 MiB allocations. The upload itself contains 301,989,888 bytes
(288 MiB). The same allocation sizes also occurred in 300 local logs
without a failure report. Their presence alone cannot identify the
faulting command.

For uncompressed block-linear texture bands of at least 8 MiB, up to
four CPU workers now read the same tiled input and write separate rows
of the staging buffer. The calling thread handles the first group.
Group sizes round up to eight rows so a band starting on a tile boundary
keeps whole tiles together. All workers finish before recording the copy.
Compressed textures retain their existing decoder scheduling.

The [software Vulkan benchmark](development.md#testing-large-tiled-uploads)
used synthetic D16 data at the logged dimensions. Three runs each
discarded a warmup pair and alternated the order over six measured
pairs. Four workers were faster in all 18 pairs for both measures.

| Median time | One worker | Four workers |
| --- | ---: | ---: |
| Converting tiled rows | 39.56 ms | 29.54 ms |
| Upload including conversion, image creation and final wait | 139.40 ms | 129.83 ms |

A separate experiment rotated staging buffers between bands. Over six
alternating pairs with already linear D16 data, the median first upload
fell from 221.79 to 208.93 ms, but repeated uploads rose from 36.04 to
52.90 ms. We discarded that experiment and kept the submission order
and waits unchanged. These loading tests do not measure gameplay FPS
or verify Radeon stability.

### Matching Radeon faults to buffer ranges

Neither room failure has a buffer map. Future page table diagnostics
can [record one](development.md#checking-gpu-page-mappings) at the first
command failure. It covers addressable rings, the current page table,
resident buffers, individual and superseded imports, packed subranges
and the last 4,096 recorded retirements. Retirement marks an ownership
change. The GPU may still be using the allocation, and addresses can
be reused. A match alone cannot establish a use after free. Images,
driver allocations and imports used only for binding without a recorded
device address are outside this inventory.

A simulated command failure on software Vulkan checked that the first
snapshot survives a second error. Synthetic benchmark failures checked
overlapping live and retired ranges, exclusive end addresses, malformed
rows and preservation of the runner exit code. These checks did not
reproduce the hardware fault.

### First writes to bindless texture slots

A shader can use a computed handle to read a slot the current list
omits. The original rotation check protected populated slots and
numeric flag changes. It allowed a later command to fill a null slot
in the same descriptor set while an earlier command still referenced it.

On Lavapipe, two compute dispatches both fetched the red channel of
slot 1. The first supplied only slot 2. The second assigned a red
texture to slot 1. Before the fix, the first dispatch returned 1
instead of 0. Afterward, the two results were 0 and 1, both when
recording with a spare set and when submitting the first dispatch
without a spare.

Any changed descriptor now requires an idle set. To avoid needless
rotations, the renderer tracks only differences from each slot's
initial value. A test names another default sampler without changing
sets or submitting the batch, switches it to nearest filtering, then
restores the default. This also reduces the entries copied to spares.
The shader test reproduces a rendering error and does not establish
the cause of the Radeon device loss.

### Four texture pool sets

Protecting [first writes](#first-writes-to-bindless-texture-slots) means
a previously null descriptor can force a rotation. When three versions
were busy, updating the same slot again could end a batch and wait for
the GPU. The renderer now allocates a fourth set on demand if the device
budget allows it. That costs up to 860,161 additional descriptors and a
256 KiB flags buffer. Allocation failure keeps the existing wait path.

The compute test alternates two textures in one slot. With four sets it
checks that the first four dispatches stay in one batch and that the
fifth waits before reusing a set. The five red-channel values must be
0, 1, 0, 1 and 0. It also checks smaller limits and the case where an
older submission releases its set first.

These are headless Radeon RX 9070 XT runs using the saved forest route
at presents 3,800–4,600. Both builds used the same translated code and
shader cache. Timings in seconds cover all 800 intervals. Replay includes
waits and shader compilation, and overlaps guest work.

| Sets | FPS | p95 ms | Descriptor waits s | Slot fence waits s | Replay s | SPIR-V compilation s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 21.291 | 66.104 | 1.823 | 0.061 | 24.626 | 0.796 |
| 4 | 19.981 | 67.811 | 0.023 | 1.318 | 24.111 | 0.000 |
| 4 | 21.942 | 66.492 | 0.017 | 0.121 | 23.390 | 0.084 |
| 3 | 21.779 | 64.231 | 1.933 | 0.060 | 23.870 | 0.185 |

Both four-set runs spent about 99% less time waiting for descriptor
rewrites. They synchronized 34,482 and 34,836 descriptors, up from
22,736 and 23,400 with three sets. The first four-set run spent much
of the saved time waiting on submission fences. Guest thread 85 took
31.20 and 27.89 ms per frame with four sets, against 29.09 and
28.24 ms with three. There is no consistent improvement in overall FPS.

The table excludes a cold run that compiled 112 programs from SPIR-V
in 9.046 s and a control that placed only 2 MiB of code on huge pages.
All four listed runs placed 226 MiB on huge pages.

The four-set starting room run averaged 23.950 FPS over 1,600 intervals
with a 47.128 ms p95 and 0.027 s of descriptor waits. Guest thread 85
averaged 24.52 ms per frame and replay 19.07 ms. There was no paired
room control. All measured intervals in both scenes exceeded 16.67 ms.
The benchmark reported zero skipped GPU operations, stale submissions
or sync timeouts. Both checkpoint hashes matched. These successful runs
do not rule out another device loss.

### Repeated texture slots

Comparing each request with the live set could discard a final request
that restored its original value. The software Vulkan regression test
left integer views and a different sampler bound where the draw had
requested the original float texture. A final null could also leave
views from an earlier request in the same list.

Uploads still resolve in command order. For multiple requests the
renderer keeps the final numeric flags and view mask per texture and
the last descriptor per array element. It discards superseded views
before comparing with the live set. Samplers have independent indices.
A single request skips sorting and no longer builds a hash set.

On Lavapipe, 12 alternating pairs pinned to CPU 3 gave the following
median times per bind and rotation. Each process reported five batches
of 4,096 iterations. We took the median of each process before comparing
builds with echora-gpu at optimization level 3.

| Populated slots | Before | After |
| ---: | ---: | ---: |
| 32 | 746 ns | 669 ns |
| 256 | 911.5 ns | 827.5 ns |
| 1,024 | 1,351 ns | 1,269.5 ns |

These timings cover one changed slot. They exclude sorting longer lists,
GPU execution and gameplay. Nine pool tests passed with synchronization
validation enabled. Whether either saved route encounters conflicting
requests or this affects Radeon stability remains unknown.

### Binding several textures

The first fix for repeated slots sorted both the texture requests and
their descriptors. A bind now reserves space for the requests and the
usual sampler and two views per texture. Each request records where its
descriptors begin. After resolving uploads in order, the renderer walks
the requests backwards. It keeps the first occurrence it sees of each
texture and each sampler slot independently. Removing a duplicate can
move an already processed descriptor without disturbing unread ranges.

The renderer allocates 72 KiB of slot marks on its first multi-entry
bind. Each bind with multiple valid entries advances a byte counter.
After 255 such binds the renderer clears the marks before reusing them.
A regression test leaves boundary slots untouched until the counter wraps
and checks that a null texture preserves the independent integer sampler.

We compared the sorted implementation at `437e742` with the backward
pass on Lavapipe at optimization level 3 for echora-gpu. Ten pairs
alternated build order on CPU 3. Each number is the median of ten process
medians. Each process ran five batches of 32,768 requests per case.
Times are nanoseconds per bind, with two sampler indices and one target
changing between lists.

| Requests | Distinct textures | Sorted | Backward pass |
| ---: | ---: | ---: | ---: |
| 2 | 2 | 623.5 | 536 |
| 2 | 1 | 630.5 | 527 |
| 8 | 8 | 1,783.5 | 1,446 |
| 8 | 4 | 1,793 | 1,418 |
| 32 | 32 | 6,230 | 5,014.5 |
| 32 | 16 | 6,485 | 4,894.5 |
| 128 | 128 | 24,982.5 | 18,679.5 |
| 128 | 64 | 28,100 | 18,230 |

The single-change rotation benchmark at 1,024 populated slots measured
1,266.5 and 1,255.5 ns across twelve pairs. Neither benchmark measures
the frequency of these binds in gameplay or Radeon frame time.

### Tracking changed texture slots

Rotating a bindless set used to scan every populated descriptor in
both sets, even for a single update. Each spare now remembers which
slots changed while it was idle or in flight. When the set becomes
available, the renderer reads the current values for those slots.
Remembering only indices prevents a delayed update from restoring a
retired image view. A new spare starts with all nondefault slots.
Removing views from every set leaves equal slots equal.

The [manual benchmark](development.md#repeatable-gameplay-benchmarks)
alternates two render targets at slot 1 and rotates to an idle spare
after each bind. The other slots reference the first target. Values
are median nanoseconds per bind and rotation over five passes of
4,096 iterations each on Lavapipe, with the GPU crate at opt-level 3.
The control used the same benchmark on `8da7899`.

| Texture slots | Full scan | Changed slots |
| ---: | ---: | ---: |
| 32 | 1,204 | 764 |
| 256 | 4,530 | 927 |
| 1,024 | 15,990 | 1,371 |

This isolates a single update pattern. The result depends on the
number of changed slots and aliases. Gameplay also includes submission,
fence waits and shader execution. A separate regression compares
descriptor handles, view masks, numeric classes and mapped flag bytes
across rotations, including null bindings and view retirement.

### Matching overlapping packed ranges

A packed buffer can hold the same file bytes at two offsets. The
previous page table check found the last covering file span and tested
only that span against the shader's device address. In the CPU test,
file byte 20 appeared at packed offsets 8 and 28. A two-byte request
at offset 8 was rejected even though all its bytes were present. This
could prevent use of a shared mapping. It does not establish the cause
of the Radeon fault.

The renderer now searches by packed offset when it knows the device
address, then checks the file, start and length against that range.
The [CPU test](development.md#testing-packed-gpu-buffers) compares
55,296 queries with an exhaustive search. For ordinary file lookups
and releases, the longest span in each group bounds the reverse scan.
An earlier span may cover a gap left by a shorter one.

An optimized local Rust harness queried groups of 4 KiB spans at 8 KiB
intervals, advancing 47 slots per query. These are median nanoseconds
per 64-byte lookup across seven passes of 500,000 calls, with 128
ranges. The benchmark excludes memory transfers and rendering.

| Request | Previous | Revised |
| --- | ---: | ---: |
| Covered file bytes | 9.53 | 9.03 |
| Gap between spans | 51.72 | 8.76 |
| Matching device address | 10.40 | 10.31 |

The software Vulkan test environment lacks `/dev/udmabuf`. The two
hardware import tests remain outstanding for this change.

### Ordering counter reports before buffer writes

The forest profile on `05a7705` recovered 816,218 resident ranges from
finished sample reports over 800 frames. All 916,909,256 bytes counted
as ring readbacks came from archiving render targets. The counter
results came from the existing host-visible sums.

A queued visibility report writes an eight-byte count followed by an
eight-byte timestamp. Previously a buffer clear could run before the
renderer recorded the pending report. A barrier on the clear could
only order commands already recorded. On Lavapipe, a clear covering
the first four bytes of a count left zero there after readback instead
of the requested `0xaabbccdd`.

Before a fill or upload, the renderer now resolves the pending batch
if any report overlaps the destination. A transfer ending exactly
where a report starts or beginning exactly where it ends leaves the
batch open. The comparison shader checks each eight-byte operand in
one pass over pending reports. The [regression](development.md#testing-visibility-counter-order)
covers a direct shader store and a four-byte-aligned destination that
requires ordered transfers. The result establishes command ordering
in this test. Its effects on gameplay and Radeon stability remain
unmeasured.

### Recording repeated visibility reports

The forest run on `05a7705` tracked 816,484 samples-passed reports
across 800 frames. Each aligned report replaces at most one previous
record. Echora now replaces it directly, appends consecutive writes to
the end of the sorted range list and skips updating the combined index
when its next reader must rebuild it anyway. Unaligned reports still
invalidate every record they overlap.

The [manual benchmark](development.md#testing-visibility-counter-order)
records 512 reset and report pairs per batch, with destinations 32 bytes
apart. Each step advances by the listed number of slots modulo 512.
Every timestamp was checked after completion. Values are nanoseconds
per pair on Lavapipe, taking the median of 41 batches and then the
median across eight paired runs with alternating build order.

| Step | Previous | Revised |
| ---: | ---: | ---: |
| 1 | 131 | 95 |
| 47 | 163.5 | 133 |
| 511 | 173 | 144 |

This times the runtime calls on a single pool. It excludes command
decoding, draws, submission, waits and readback. A separate regression
checks updates before and after index invalidation, adjacent writes,
replacement at the same address and a partial overwrite of two reports.
The effect on gameplay remains unmeasured.

### Reusing visible buffers for counter writes

Each visibility report overwrites all 16 bytes of its count and
timestamp. When a host-visible pool already has a buffer covering
those bytes, replay now gets the live handle directly and drops only
that interval from the pending CPU uploads. Overlapping mirrors and
private page reservations still go through the full allocation checks.
A [Vulkan readback test](development.md#testing-visibility-counter-order)
checks both neighbors and the report after binding all three together.

We compared the same recording benchmark against `48cca30` on Lavapipe
with both builds pinned to the same CPU. Each row gives median ns per
reset and report over 16 pairs in alternating order, with 41 batches
of 512 reports per sample. Every timestamp matched. Each access pattern
was faster in all 16 pairs.

| Step | Previous ns | Revised ns |
| ---: | ---: | ---: |
| 1 | 93 | 75.5 |
| 47 | 130 | 109 |
| 511 | 141 | 122 |

The separate benchmark for reading 512 conditions changed by less
than 1% for both pending and completed reports. The recording timings
exclude draws and GPU waits. Neither benchmark measures gameplay FPS
or reproduces the Radeon fault.

### Looking up pending visibility reports

When a batch writes disjoint 16-byte reports in increasing order in one
buffer, a binary search finds the last report starting before the end
of a read. If that report ends before the read begins, every earlier
one does too. Echora scans batches below 16 entries and falls back to
scanning on a repeated, overlapping, out-of-order or mixed-buffer write.
Ordered batches also skip hashing destination addresses at resolve.
Every address must still qualify for a direct store.

We ran the [lookup benchmark](development.md#testing-visibility-counter-order)
against `8ce8d67` on Lavapipe, pinned to one CPU for 12 pairs with
alternating run order. Each sample took the median of 11 passes over
8,192 eight-byte reads. Half read timestamps and half read the adjacent
gap. Times are median nanoseconds per lookup.

| Reports | Ordered before | Ordered after | Stride 47 before | Stride 47 after |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4.27 | 4.18 | 4.06 | 4.08 |
| 128 | 58.39 | 7.76 | 65.29 | 64.99 |
| 512 | 231.28 | 10.07 | 266.07 | 237.43 |

A regression test compares every byte position in two buffers against
direct interval intersection as a batch grows and loses ordering. It
also checks empty and overflowing ranges and reuse after submission.
The distribution of batch sizes in gameplay and the effect on frame
time remain unmeasured.

### Repeated visibility report destinations

One repeated address used to force a whole batch through separate
count copies and timestamp updates. For aligned 16-byte reports, two
destinations are identical or disjoint. Echora now scans backwards
when order alone cannot prove uniqueness. Only the final report for
each address stores its result there. The shader still computes every
sum for callers holding earlier report IDs. Any intervening use that
requires a resolve ends the batch. Partial overlaps still use ordered
transfers.

The previous range check selected between shader stores and copies.
A truncated or retired destination could therefore reach the copy path.
Recording now requires a live resident allocation with room for the
whole pair before it changes query state. Already queued reports keep
their allocation through fence completion. This check covers a renderer
API error. We have no evidence the game passed such a destination or
that this explains the Radeon read faults.

We compared the [recording benchmark](development.md#testing-visibility-counter-order)
with `e4409f8` on Lavapipe, pinned to one CPU over 12 alternating pairs.
Each sample used the median of 31 batches of 512 resets and reports
followed by one resolve. Every count and final timestamp matched on
readback. Times exclude submission, execution and readback.

| Distinct destinations | Previous µs | Revised µs |
| ---: | ---: | ---: |
| 512 | 12.06 | 11.67 |
| 511 | 191.63 | 13.58 |
| 128 | 149.57 | 13.21 |

The benchmark uses zero counts. The draw test also checks that a
nonzero count remains available by ID after a zero report replaces it.
The frequency of repeated addresses per resolve in gameplay remains
unknown.

### Binding resident visibility counters

The room profile recorded 460,609 sample conditions. When a host-visible
buffer already has the requested bytes, Echora now asks the renderer for
its current handle and checks the range directly. Uncached memory needs
a pending GPU result covering the entire request. CPU changes, overlapping
mirrors and reservations for private pages still use the full binding path.

The [manual benchmark](development.md#testing-visibility-counter-order)
checks 512 counters in a CPU-cached pool, stepping by 47 slots and
alternating the two comparison modes. Each pass checks the number
of draws rejected on the CPU. It must be zero with pending reports and
256 after the reports complete. The table shows medians across 16 paired
runs on Lavapipe in alternating order, using 101 passes per sample.

| Time per 512 checks | Previous | Revised |
| --- | ---: | ---: |
| Pending reports | 73.22 µs | 63.16 µs |
| Completed reports | 75.24 µs | 64.91 µs |

The revised path took about 14% less CPU time in both cases. This excludes
drawing and the wait for the reports. A separate experiment removing
duplicate condition checks gave mixed timings and was dropped. Gameplay
FPS and Radeon stability remain unverified for this change.

### Rechecking the last resident memory pool

The [host profile](#refreshing-host-feedback-after-the-draw-binding-changes)
showed frequent scans for an existing mirror containing a binding.
The runtime now remembers only the last matching guest base. For a
nonempty range it looks up the current pool at that base and checks
its extent and alias status. A miss, a possible alias or an empty
binding uses the original iteration order. Empty bindings at a shared
endpoint can belong to either neighbor. The hint never retains a
Vulkan handle or bypasses dirty range checks.

A private CPU benchmark used 64 disjoint 16 KiB mirrors. It moved by
47 pools after each run of consecutive requests, cycling through 512
positions at 32-byte intervals and looking up 16 bytes at each. Every
batch checked the sum of selected bases. We alternated the two paths
on CPU 4 for 20 measured pairs after two warmups. Each time is the
median over batches of 65,536 lookups.

| Requests per pool | Scan ns/lookup | Hint ns/lookup | Faster pairs |
| ---: | ---: | ---: | ---: |
| 1 | 37.45 | 34.99 | 16/20 |
| 4 | 38.04 | 11.99 | 20/20 |
| 32 | 31.80 | 5.84 | 20/20 |
| 512 | 30.76 | 4.21 | 20/20 |

The one-request case cannot reuse a base. Its timing difference
does not measure a hit. The test excludes the renderer and uses a
fixed pool population. Separate tests on Lavapipe checked CPU writes
on both sides of a GPU counter, pending and completed conditions,
uncached reads and a larger alias sharing a reservation.

A single executable selected either path. Its compiler reported 148
control-flow mismatches with the refreshed profile, including the
modified binding function. The six translated bundles and guest library
matched. We used 100 items per submission and no programs compiled
from SPIR-V in the measured windows. Each pair shows scan → hint.

| Route | Draws | Replay ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Forest, hint first | 1,098,202 → 1,116,852 | 21.482 → 21.074 | 35.815 → 35.737 | 38.222 → 39.289 |
| Room, scan first | 1,377,545 → 1,375,999 | 13.685 → 14.258 | 36.213 → 37.284 | 32.858 → 31.470 |

We retained the faster repeated lookups. Neither route showed an
improvement in both replay time and throughput. All 4,800 intervals
exceeded 16.667 ms. There were no double dispatches, skipped GPU
operations, stale submissions or sync timeouts. Both save hashes
matched. The installed runner stayed unchanged.

### Checking packed imports before a long reverse scan

A page table may still point to an old import of the same guest bytes.
For validation, any live span matching the file, byte range and device
address suffices. The renderer now tries the nearest ordinary span and
then the packed groups before scanning earlier ordinary spans and
superseded imports. Commands that need a buffer handle still search
all ordinary and superseded spans first. No handles are cached.

A test compares the two searches for 136,080 combinations of file,
offset, length and device address, including overlapping ranges, empty
queries and overflowing lengths. It also removes old and packed imports
and checks that their addresses stop matching.

A private optimized CPU harness used the final lookup functions with
4 KiB spans, an overlapping ordinary import and one packed group of
128 ranges. Queries read 64 bytes and advanced by 47 slots. On CPU 4,
we alternated order for ten pairs after two warmups. Each cell shows
median ns per lookup over batches of 65,536, handle search → validation.

| Ordinary 4 KiB spans | Nearest hit | Packed hit | Earlier overlapping hit | Miss |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 5.96 → 5.98 | 25.34 → 13.34 | 14.18 → 15.33 | 15.47 → 16.11 |
| 128 | 10.45 → 10.61 | 146.07 → 18.44 | 85.78 → 77.90 | 88.67 → 78.63 |
| 512 | 13.31 → 13.26 | 494.19 → 21.20 | 261.74 → 230.31 | 263.71 → 231.21 |

Packed hits improved in every pair. With few ordinary spans, checking
a packed group can add work on misses or older aliases. The harness
does not measure the cost of scanning many packed groups.

A private Radeon build selected either order before the final helper
extraction. Both used page table diagnostics, 100 items per submission
and identical translated libraries. The compiler reported 149 profile
mismatches, including both lookup functions. Each pair shows original
→ packed earlier.

| Route | Draws | Replay ms/frame | FPS | p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Forest, trial first | 1,120,347 → 1,097,902 | 23.409 → 23.272 | 32.146 → 32.225 | 41.412 → 39.886 |
| Room, control first | 1,386,680 → 1,379,246 | 15.887 → 15.617 | 34.900 → 34.457 | 33.509 → 34.343 |

All 6,364 page table checks passed. No programs compiled from SPIR-V
during the measured windows. Draw counts varied, throughput was mixed
and 4,799 of 4,800 intervals exceeded 16.667 ms. The evidence supports
a cheaper packed lookup. It does not establish an overall FPS gain.

The final build passed another 3,137 page table checks. With asynchronous
160×90 captures it reached 31.776 FPS in the forest and 33.969 in the
room. The files covered presents 3801–4599 and 4001–5599, ending one
present before each stop. None of the 2,398 thumbnails had a mean RGB
below 5. No interior frame had a 10×10 tile below 5 with both neighbors
above 60 or above 250 with both neighbors below 195. This screen for
flashes cannot establish pixel equivalence.

All six runs completed without skipped GPU operations, stale submissions,
sync timeouts or double dispatches. Both save hashes matched. The
installed runner stayed unchanged.

### Texture handle evaluation

Echora follows the inputs of bindless texture handles backwards when
it translates a shader. It removes unrelated expressions and renumbers
the remaining ones in dependency order. Both sides of a selection
remain available, and only the selected side reads memory at draw time.
The smallest plans now initialize 16 cache entries instead of 128.
Plans with more than 128 live expressions still allocate a larger cache.

The [CPU benchmark](development.md#timing-texture-handle-evaluation)
inserts unused assignments into a six-instruction shader. Median times
below come from 12 paired runs with alternating order on CPUs 4–7.
Every pair improved at each size.

| Overwritten assignments | Before, ns per evaluation | After, ns per evaluation |
| ---: | ---: | ---: |
| 0 | 39.9 | 27.5 |
| 96 | 39.9 | 27.2 |
| 192 | 91.8 | 27.2 |
| 480 | 123.7 | 26.9 |

The last two cases previously needed a heap allocation on every
evaluation. The test excludes shader compilation, guest memory
synchronization and drawing. The distribution of these plan sizes
on the saved routes is unknown, so the results do not establish
a gameplay FPS gain.

### Waiting for GPU submissions

In a [transfer test](development.md#timing-submission-flushes) on
Lavapipe, waiting for all fences together made groups of three and
six submissions 5% and 8% slower with the submit thread enabled.
Echora retains individual waits so it can retire earlier work while
later submissions finish.

Skipping descriptor pool resets for slots that allocated no sets and
avoiding environment lookups when submission logging is disabled gave
these median elapsed times across 20 alternating pairs on CPUs 4–7.

| Submissions per flush | Before | After | Faster pairs |
| --- | ---: | ---: | ---: |
| 1 | 18.38 µs | 17.99 µs | 20/20 |
| 3 | 31.38 µs | 30.73 µs | 20/20 |
| 6 | 50.56 µs | 49.92 µs | 17/20 |

With the submit thread disabled, the median paired reduction was
2.0–2.4%. These tiny transfers measure submission overhead only.
Partial waits also check the requested serial before retiring the
current slot. Tests cover both a newly submitted slot and the oldest
slot after rotation. Neither saved route has a new Radeon result.

### Copying completed reports back

A saved room profile recorded 989,753 resident ranges copied from
completed visibility reports and zero texture invalidations. The forest
profile recorded 816,218 such ranges. Echora now checks the span from
the first write to the end of the last against cached texture storage.
When the span misses, it skips individual texture checks. On a possible
hit it still checks the exact writes. A regression covers a texture in
a gap, a one-byte overlap and a texture starting just after a write.

The [manual benchmark](development.md#testing-visibility-counter-order)
uses a pool with no cached textures. Copying a batch of 512 reports
after the GPU flush took about 21% less CPU time on Lavapipe. The table
shows the median of 12 paired runs in alternating order, each using
the median of 41 batches. Both builds checked every timestamp.

| Recording stride | Earlier µs per batch | Revised µs per batch |
| ---: | ---: | ---: |
| 1 | 16.75 | 13.27 |
| 47 | 17.07 | 13.42 |
| 511 | 16.62 | 13.02 |

GPU waits are unchanged. This test does not measure frame rate.

### Adjacent visibility reports

A visibility report occupies 16 bytes. Dirty range tracking merges
adjacent reports, so two intact reports used to look like a single
32-byte write and require a transfer from the GPU mirror. Replay now
checks each 16-byte slot. It waits for the same fence and collects the
counts and timestamps before writing any guest bytes. If any slot is
partial, missing or expired, the whole request uses the mirror. Intact
runs use one guest write per merged range. Statistics count ranges,
so a single range can represent several reports.

The [copy benchmark](development.md#testing-visibility-counter-order)
ran on one CPU with Lavapipe against `946da52`. We alternated order for
12 measured pairs after two warm-up pairs. Each run used the median
of 41 batches and verified every timestamp. Times are microseconds per
512 completed reports, starting after the initial GPU flush.

| Spacing in bytes | Recording stride | Previous | Revised |
| ---: | ---: | ---: | ---: |
| 32 | 1 | 11.87 | 11.43 |
| 32 | 47 | 11.86 | 11.41 |
| 32 | 511 | 11.82 | 11.36 |
| 16 | 1 | 24.66 | 7.20 |

Gathering IDs in a separate array first made the spaced cases about 21%
slower. Keeping a separate loop for spaced reports and reserving space
for all the results reduced time by 3.7–4.0% in those cases. The median
paired reduction for adjacent reports was 70.8%. An earlier forest run
recovered all 815,046 ranges from history with no readback batches.
There is no evidence that adjacent reports dominated that route or that
these savings translate directly to higher FPS.

### Looking up completed reports once

When work is outstanding, checking each report ID before waiting lets
Echora queue a read from the GPU mirror in the same submission if any
ID is missing. Once the queue has finished, that check duplicates the
lookup that collects each count and timestamp. Echora now skips the
first lookup in that case. It still gathers all results before writing
guest memory. A missing or expired ID sends the whole batch to the mirror.

The [copy benchmark](development.md#testing-visibility-counter-order)
compared this change with `d6d9465` on one CPU using Lavapipe. Only
the runtime crate used optimization level 3. After two warmup pairs,
12 pairs alternated execution order. Each run verified every timestamp
and reported the median of 41 batches of 512 reports after a flush.

| Spacing in bytes | Recording stride | Before (µs) | After (µs) | Median paired reduction |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 1 | 13.88 | 13.24 | 5.3% |
| 32 | 47 | 14.08 | 13.45 | 4.8% |
| 32 | 511 | 13.99 | 13.19 | 5.7% |
| 16 | 1 | 9.65 | 8.12 | 16.1% |

All 12 pairs improved in every case. The saved profiles count ranges
recovered from history but do not distinguish how often the queue had
already finished. Gameplay impact remains unmeasured.

### Visibility results before the copy-back flush

A private probe checked every requested report against completed
history before the usual flush. A batch counted as ready only when
work remained on the queue and every report
was already available. Idle batches had no outstanding work.

| Route | Ready | Missing at least one result | Idle | Flush ms/frame for ready batches |
| --- | ---: | ---: | ---: | ---: |
| Forest | 405 | 374 | 21 | 0.221 |
| Room | 1,589 | 10 | 1 | 0.257 |

A trial allowed early publication only for complete batches with no
aliased or page-table-bound mirrors and no shared memory in the span
of destination bytes. It avoided zero flushes. A second probe found
shared memory in all 395 ready forest batches and all 1,595 ready room
batches. In the forest 76 of those spans also had a possible GPU writer.
A finished count alone cannot establish that overwriting the guest
destination is safe. We retained the original waits.

All three diagnostic builds used the same translated libraries and
reused compiler feedback from the direct uniform counter build. The
probes each produced one control-flow mismatch warning and the early
publication trial produced 18. All 7,200 intervals exceeded 16.67 ms.
No run skipped GPU operations, submitted stale lists or timed out on
synchronization. The extra checks affect these timings.

### Inlining the visibility history lookup

The runtime checks report IDs before waiting so a missing ID can send
the entire request to the mirror in the same submission. An experiment
copied IDs and timestamps into a temporary vector to avoid looking
them up again. In 12 alternating pairs it lost every comparison with
both pending and completed reports. The extra pass cost more than
the saved lookups. We dropped the vector.

We marked the renderer lookup and history access for inlining across
the GPU and runtime crates. The report ID still has to match the
history entry. The flush, expiration check and mirror fallback are
unchanged.

We ran the [copy benchmark](development.md#testing-visibility-counter-order)
on CPU 4 on the Radeon. Both crates used optimization level 3 and the
runtime had debug assertions disabled. We alternated binaries for two
warmup pairs and 12 measured pairs per queue state. Each run took
the median of 41 batches, checking all 512 timestamps and confirming
zero mirror transfers. Times below are medians in nanoseconds per batch
after subtracting time inside the flush with the test-only timer.

| Spacing (bytes) | Recording stride | Pending before | Pending inlined | Completed before | Completed inlined |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1 | 8,990 | 8,280 | 8,215 | 7,595 |
| 32 | 47 | 9,050 | 8,405 | 8,315 | 7,700 |
| 32 | 511 | 8,819.5 | 8,210 | 8,135 | 7,529.5 |
| 16 | 1 | 4,290 | 3,935 | 3,255 | 2,910 |

All 12 pairs improved for every layout in both states. Savings ranged
from 345 to 710 ns per batch (6.9–10.6%). The tests cover CPU work in
isolation. They do not establish a change in gameplay frame rate.

### Storage buffer offset alignment

NVN starts storage bindings at a 16-byte guest boundary. Vulkan applies
the device’s minimum storage offset alignment to the offset within the
actual buffer. A host import, a file span and a resident mirror can
each have a different starting address.

Replay checks each candidate offset before choosing a direct binding.
When none qualifies, the existing copy path handles the read and any
write-back. Draws and dispatches also reject misaligned storage offsets,
empty descriptor ranges, overflowing ends and lengths above the device
limit before sending a descriptor to Vulkan. These checks do not establish
the backing buffer’s lifetime or size.

On Lavapipe the compute test used a simulated 256-byte alignment and
rejected an offset of 16. A subsequent copied 12-byte binding returned
three words through the shader’s array length query. Both paths returned
the expected lengths for 4, 12, 16 and 20 bytes. Synchronization validation
reported no errors. This test exercises the renderer directly. The saved
routes have not established whether replay encounters misaligned offsets
or whether they contributed to a Radeon fault.

### Visibility reports used by shaders

On Lavapipe a compute shader read the initial value 1 from a storage
buffer after a visibility report should have written timestamp 42 there.
The report was still queued on the CPU when the shader ran. A Vulkan
memory barrier cannot make a write visible until it has been recorded.

Draws and dispatches now check in-place storage ranges and indirect
counts against pending 16-byte reports. An overlap records the resolve
before the consumer without waiting for the CPU to read the result.
When all reports target one buffer, other buffers skip the range scan.

The compute regression now reads 42. A disjoint dispatch leaves the
next report queued, then an indirect dispatch reads three workgroups
from its timestamp.

A shader can also reach a private mirror through the GPU page table
without binding it explicitly. Before the fix the first mapping returned
with a pending report and no recorded resolve. Echora now checks the
mirror when mapping it and remembers which mapped mirrors receive
subsequent reports. The next table lookup checks only those mirrors,
including on a cache hit. Unmapped pools add no entries to this set.

The Lavapipe test records one resolve for each of two reports, builds
the table once and checks both counts and timestamps after submission.
The effect on gameplay speed and Radeon device loss remains unknown.

### Where the image memory went

A diagnostic build of `d8c343fe` sampled the two saved routes every ten
presents from 3,700 onward. The table shows the largest sampled total of
uploads, targets and images awaiting retirement on each route. The
Vulkan columns refer to the largest device-local heap at that instant.
All sizes are MiB.

| Route | Samples | Present | Images | Uploads | Targets | Retired | Heap usage | Budget | Budget remaining |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Forest | 234 | 5,860 | 11,148.8 | 5,324.2 | 5,817.2 | 7.5 | 12,298.1 | 15,161.8 | 2,863.8 |
| Village and trail | 247 | 5,700 | 11,910.8 | 5,527.7 | 6,383.1 | 0.0 | 13,061.6 | 15,177.1 | 2,115.4 |

The heap includes other allocations. Adding its usage to the images
would count the same memory twice. These are driver estimates and
occasional snapshots. A shorter spike between samples could be missed.

On this GPU, storing ASTC textures accounted for most of the upload
allocations. At the two peaks, 454.4 and 477.2 MiB of source layouts
corresponded to 4,657.7 and 4,857.8 MiB of GPU allocations respectively.
These figures describe the size of stored images. They do not measure
traffic over PCIe or the amount decoded each frame.

The probe also grouped uploads by generation, dimensions, shape, mip
count, format, source length and allocation size. Counting the second
and subsequent images in each group, the candidates at the peaks
totalled 17.0 and 24.4 MiB. Matching metadata alone cannot prove the
images contain the same pixels. This test can miss reuse across
different formats or generations and does not compare uploads against
render targets. It gives little reason to expect large savings from
merging uploads on metadata alone.

Another forest run timed creation and destruction on the host between
presents 3,800 and 6,000. Across 2,200 intervals the image paths took
0.284 and 0.131 ms per present respectively. Of that time, allocating
and freeing device memory accounted for 0.267 and 0.106 ms. A simulation
kept up to eight recently freed blocks, with a 128 MiB cap. Matching by
allocation size and memory type mask covered just 0.106 ms per present
of the recorded allocation and free calls combined. Even that assumes
an eligible block can be safely reused at no extra cost. The renderer
does not reserve this memory.

### Continuing past the trail

The earlier observation of full VRAM residency ends at present 6,160.
We continued the second route with the trained `d8c343fe` host at
scale 1, advancing the dialogue through ordinary button presses. The
interval from present 8,000 to 8,100 took about 11.9 seconds. No frame
capture was scheduled in that interval. The preceding 100 presents took
about 6.1 seconds and included a capture.

Five of eleven process samples around the transition showed less
resident VRAM than requested. The largest difference was 413.4 MiB.
At that instant, resident GTT exceeded requested GTT by the same
amount, consistent with GPU allocations moving to system memory.
The process had zero swap in all eleven samples. The test harness
stopped the run after present 8,200 when RSS exceeded its 14 GiB limit.
The machine still had 13.5 GiB available. These are partial-run results
from the game's progress log and independent samples. They establish
a residency change during a slowdown, without identifying how much of
the frame time it cost.

For another GPU, compare the process's requested and resident bytes
in [Linux DRM client statistics](https://docs.kernel.org/gpu/drm-usage-stats.html)
with the [Vulkan memory budget](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceMemoryBudgetPropertiesEXT.html)
over the same interval. The driver can change the budget as other
applications use memory.

### Distinguishing VRAM placement from migration

A repeat with the same trained runner and checkpoint reached 9,472
presents. We raised the test harness's RSS ceiling to 18 GiB while
requiring at least 8 GiB available system memory. The game advanced
through the conversation and wrote an autosave to the disposable
copy. Later button presses started another conversation. This route
does not establish performance in the next area.

Over the final 1,872 intervals, the mean was 15.93 FPS and the 95th
percentile was 87.01 ms. None met 16.67 ms. The slowest took 845.6 ms
at present 8,733. The earlier dip at 8,000–8,100 did not recur
there. That interval reached 15.33 FPS this time.

We sampled the runner's GPU client and host memory every half second.
Separately, from about present 5,850 to exit, we sampled two
[AMDGPU device counters](https://codebrowser.dev/linux/linux/drivers/gpu/drm/amd/amdgpu/amdgpu_kms.c.html#757)
and Linux memory statistics every 200 ms. We aligned the monotonic
clock to the game's present times using progress messages every 100
presents. Counter differences include the samples just outside each
interval. They can include work by other processes. The two slowest
windows below contained no scheduled captures.

| Presents | FPS | Worst interval (ms) | TTM migration (MiB) | Compaction stalls | Memory pressure (ms) |
|---|---:|---:|---:|---:|---:|
| 7,600–8,200 | 17.54 | 112.5 | 0 | 0 | 0.0 |
| 8,200–8,300 | 11.19 | 374.2 | 0 | 207 | 337.4 |
| 8,300–8,600 | 16.52 | 127.1 | 0 | 0 | 0.2 |
| 8,600–8,700 | 16.96 | 94.1 | 0 | 0 | 0.0 |
| 8,700–8,800 | 9.63 | 845.6 | 21 | 254 | 1,187.7 |
| 8,800–9,400 | 16.68 | 121.0 | 0 | 0 | 0.2 |

The largest gap between requested and resident VRAM was 1,563.9 MiB
near present 8,748. At that sample the runner requested 15,597.4 MiB
and had 14,033.5 MiB resident. Resident GTT exceeded requested GTT by
1,584.9 MiB. The gap was positive in 118 of 712 readings and the
client's AMD evicted VRAM field stayed at zero. Process swap peaked at
2.54 MiB, RSS at 15.87 GiB. Available system memory stayed above
11 GiB.

The [driver's TTM counters](https://codebrowser.dev/linux/linux/drivers/gpu/drm/amd/amdgpu/amdgpu_ttm.c.html#587)
recorded 21 MiB of migration and zero new eviction events across
the entire 210-second observation. These counters exclude ordinary
uploads, readbacks and GPU access to system memory. A residency gap
alone cannot quantify PCIe traffic.

Both slow windows coincided with a rise in
[Linux compaction stalls](https://docs.kernel.org/admin-guide/mm/transhuge.html)
and [memory pressure](https://docs.kernel.org/accounting/psi.html).
The latter is the increase in the system-wide memory `some` total,
converted to milliseconds. It measures time with at least one task
stalled on memory. We cannot assign that time to the game's main
thread or add it to frame time.

A separate instrumented run with the same guest code saw upload
allocations near 5.4 GiB while render targets grew from 3.55 GiB at
present 7,800 to 8.73 GiB at 8,710. Its worst interval took 3.97 s
at 8,236. All eight client samples inside that interval showed full
VRAM residency. Reducing peak live images is worth testing, but a
second source of long stalls remains possible.

### CPU placement during image compression

On Linux a [new thread inherits its creator’s CPU mask](https://man7.org/linux/man-pages/man3/pthread_setaffinity_np.3.html).
When the replay thread started the image compressor, both could run
only on the core set aside for replay. The compressor now starts on
the other CPUs already allowed for guest workers. Hosts without a
reserved core keep the scheduler’s placement. `ECHORA_REPLAY_CORE=0`
still disables reservation.

We ran the saved forest route eight times on the Ryzen 7 5800X3D.
Each pair used the same executable with the compressor either inheriting
the creator’s mask or using the worker mask. A and B reverse the order
of the two runs within each CPU configuration. Results cover the 800
intervals from present 3,800 to 4,600. The restricted configuration
allowed one logical CPU on each of the eight physical cores.

| Allowed CPUs | Pair | FPS inherited → worker | 95th percentile (ms) | 99th percentile (ms) | Replay ready but waiting (ms per present) |
| --- | --- | ---: | ---: | ---: | ---: |
| All 16 | A | 15.82 → 15.95 | 81.23 → 78.16 | 91.95 → 93.93 | 0.023 → 0.023 |
| All 16 | B | 15.39 → 15.56 | 84.18 → 83.58 | 99.52 → 97.45 | 0.030 → 0.017 |
| One per core | A | 14.68 → 15.68 | 96.80 → 80.96 | 127.43 → 94.45 | 7.317 → 0.024 |
| One per core | B | 15.13 → 15.87 | 93.72 → 82.74 | 116.26 → 97.44 | 6.996 → 0.015 |

The last column estimates time on the run queue. We sampled the replay
thread’s [scheduler counters](https://docs.kernel.org/scheduler/sched-stats.html)
about once a second inside the interval and multiplied the fraction
spent runnable by the mean frame time. Sleeping on locks and waiting
for the GPU are separate from this measure.

Across the four controls, both threads last ran on the same physical
core in 208 of 208 paired samples. With the worker mask they shared a
core in 0 of 202. With all 16 CPUs available the timing changes were
small. The clearest benefit came when the two threads had been taking
turns on a single logical CPU. All eight runs still had their longest
interval at present 3,941.

### Archiving smaller inactive targets

Two trials with a lower size cutoff kept all requested VRAM resident
at every sample. They reduced the longest late stall, with little
change in sustained frame rate.

We ran the same instrumented build of `d8c343fe` three times on the
Radeon, with a fresh copy of the same save, the same inputs and five
scheduled captures. We tested 256 KiB first, then the original 1 MiB,
then 128 KiB. These sizes refer to a packed copy. Tiling and alignment
can consume more device memory. All runs used the same delay of 24
presents and the same limit of 64 MiB for pending archive work.

We sampled memory every half second from about present 3,400 through
9,472. The gap is requested VRAM minus resident VRAM for the process.
RSS and available RAM are separate measures. All sizes are in MiB.

| Minimum | Peak requested VRAM | Largest gap | Samples with a gap | Peak RSS | Least available RAM | TTM migration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 MiB | 15,666 | 1,348 | 95 / 767 | 16,375 | 11,232 | 21 |
| 256 KiB | 13,630 | 0 | 0 / 779 | 17,325 | 10,581 | 0 |
| 128 KiB | 13,632 | 0 | 0 / 755 | 16,668 | 11,208 | 0 |

The device eviction counter never advanced. Process swap stayed at zero.
The cutoff changes how much image data we copy to system memory. At
256 KiB, 4,507 snapshots smaller than 1 MiB accounted for 3,531 MiB
before compression and 298 MiB afterwards, summed over the run. The
renderer restored 967 MiB from 1,298 such snapshots. At 128 KiB, it
saved 4,563 and restored 1,044 MiB from 1,384. Canceled readbacks can
also move data.

For each run we measured the 1,872 intervals after present 7,600 and
excluded those ending within two presents of a capture. This left
1,852 intervals per run.

| Minimum | FPS | 95th percentile (ms) | 99th percentile (ms) | Worst (ms) | Intervals over 200 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 MiB | 15.38 | 88.52 | 108.94 | 597.96 | 3 |
| 256 KiB | 15.18 | 88.67 | 109.58 | 230.74 | 1 |
| 128 KiB | 15.39 | 87.27 | 102.92 | 218.46 | 1 |

The largest improvement came between presents 8,600 and 8,800, with
no scheduled capture. The worst interval dropped from 598 ms to 113
and 110 ms. The stall at 8,236 remained in all three runs. Including
the scheduled captures puts the 128 KiB run's worst late interval at
287 ms, one present after a capture.

Across the 5,647 measured intervals after present 3,800, throughput
was 16.31, 15.89 and 16.25 FPS in table order. The total draw count
varied from 11.31 to 12.63 million over the complete runs. There was
only one trial per cutoff and the timing differences do not establish
an optimal size. None of the three trials met the 16.67 ms budget in
any of the 1,852 late intervals.

## Counting samples through empty intervals

A reset starts guest counting. A Vulkan query starts only when the next
draw can add samples. Echora [resets query slots outside rendering](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdResetQueryPool.html)
and [ends each query](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdEndQuery.html)
inside the pass that began it. A report ends the current segment. With
no intervening draw, the next report gets the same total and its own
timestamp. Internal clear draws do not contribute. Counting continues
across passes and submissions.

One local Radeon check issued 13,700 reports with 4,800 draws, repeated
reports without a draw, and a reset. Readback matched all the expected
counts and timestamps through query and submission rollover.

The following runs used the same saved forest route and `d8c343fe`
translation on the RX 9070 XT. Only the query scheduling changed. With
`ECHORA_GPU_TIME=items` from present 4,000 through 4,655, the sum of
non-overlapping GPU intervals fell from 23.58 to 21.68 ms per present.
The intervals attributed to draws fell from 11.81 to 10.62 ms, with
2,427 and 2,431 timed draw items per present. These timestamps cover
submission work, including waits for prior commands. They add overhead
and do not measure the full frame.

| Forest presents 3,800–4,600 | Intervals | FPS before → after | p95 ms before → after | p99 ms before → after |
| --- | ---: | ---: | ---: | ---: |
| Excluding a trace and its write | 775 | 15.18 → 15.71 | 81.64 → 81.20 | 99.18 → 95.17 |
| With thumbnails | 800 | 15.72 → 15.71 | 80.01 → 81.65 | 94.68 → 92.70 |

Movie playback ended at different present numbers in the opening.
Aligning each run to the longest interval between presents 9,000 and
10,400 put the same hitch at offset 318 in a repeat pair. It lasted
181.2 and 178.1 ms. The 500 intervals from offset 150 to 650 averaged
24.04 and 24.05 FPS. None of the intervals in the table or this opening
window met 16.67 ms.

## Skipping draws after an occlusion report

An occlusion report writes a sample count followed by a timestamp. The
renderer keeps a bounded history of the counts available when a
submission finishes. Each entry identifies one report, even when a later report
uses the same address. Reading an entry never waits for the GPU.

The queue still sets the [Vulkan rendering condition](https://docs.vulkan.org/refpages/latest/refpages/source/VkConditionalRenderingBeginInfoEXT.html).
For a comparison against zero, a completed count that fits in the
32-bit predicate can sometimes establish that the draw will fail.
The queue checks that the corresponding aligned report is still the
last writer of that word at the condition and at the draw. It excludes
pools reachable by page-table writes, and invalidates reports on
overlapping uploads or GPU writes. If a condition is already active,
the GPU may have sampled an earlier value and keeps making the decision.

A diagnostic run copied back the predicate at 18,826 decisions across
11 intervals on the saved route. Every prediction agreed with the GPU
word. Comparing upload contents with and without early rejection, all
80 omitted ASTC uploads (38,926,688 bytes) had belonged to rejected
draws. A texture required later by a visible draw still gets uploaded
on first use. Timing below comes from separate runs with these checks
disabled.

On the same Radeon system with the same saved input and thumbnail
capture, presents 3,800–4,600 improved from 12.73 to 13.88 FPS. The
95th percentile fell from 95.57 to 88.69 ms, and the longest interval
at 3,941 fell from 373.54 to 214.15 ms. Of 32 groups of 25 intervals,
29 were faster. None of the 800 intervals met 16.67 ms in either run.
The route was visible throughout that window. Motion, lighting and
the timing of later scene changes varied across runs.

## Returning completed counters to guest memory

The saved forest route issues many small CPU reads after graphics work.
A diagnostic build kept the original Vulkan copies and compared each
result with the completed sample count and the timestamp supplied to
the resolve shader. Across 6,032 presents, **all 2,993,997 ranges matched
byte for byte**, including the high halves of both words. Each range
covered one 16-byte report. Only 2,797,069 results were available before
the existing waits. The renderer still waits for those submissions.

When a submission finishes, the renderer publishes its counts to a
bounded history. Each resident mirror keeps the matching report ID and
timestamp until a conflicting write invalidates it. If every requested
range is a complete report, the runtime waits for completion and gathers
all the results before writing guest memory. A partial read, overlapping
write, missing record or expired count sends the batch through the usual
packed transfers. Both paths update the same guest bytes and invalidate
the same texture bindings.

The candidate served 3,022,112 ranges this way in a separate 6,032-present
run. The renderer queued zero resident-buffer readback batches. CPU writes
to guest RAM, GPU writes to the original report destinations and transfers
of large images all remain.

| Forest presents 3,800–4,600 | FPS | p95 ms | p99 ms | Longest ms |
| --- | ---: | ---: | ---: | ---: |
| Original readback | 15.29 | 83.24 | 97.29 | 187.84 |
| Completed reports | 15.61 | 83.73 | 98.61 | 205.18 |

Both runs used the same checkpoint at 1× render scale without timeline tracing
or frame captures. The candidate was faster in 19 of 32 groups of 25
intervals. Both longest intervals ended at present 3,941, and neither
run met 16.67 ms once in this window. The candidate removed these extra copies
while the frame-time results were mixed.

## Writing occlusion reports in the resolve shader

The compute pass that adds the query results can also write the count
and timestamp straight into a resident buffer. The renderer records the
[Vulkan buffer device address](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetBufferDeviceAddress.html)
while it still owns the buffer. A retired allocation stays alive until
the recording slot's fence signals.

A dispatch gives no ordering guarantee between invocations. The
original implementation required separate aligned 16-byte blocks with
known addresses inside their allocations. It used ordered transfers
for all other batches. A [later change](#repeated-visibility-report-destinations)
also handles identical destinations in the shader. This preserves the order of
writes when one report starts inside another. The barrier
also covers earlier GPU readers, including conditional rendering.

A local Radeon test replayed nine sequences of destination offsets
containing 27,917 reports in total. Each report followed a counter
reset and had a distinct timestamp. Readback of the entire buffer
checked the reports and the gaps. With markers every 16, 80 or 384
reports, the direct path saved 3.92, 4.30 and 4.29 ms respectively
per sequence, using the median paired difference over 18 rounds.
These times include recording and waiting for completion. The test
isolates report overhead with zero counts.

On a saved game with thumbnail capture, the first paired run improved
from 13.88 to 14.48 FPS over presents 3,800–4,600. The 95th percentile
fell from 88.69 to 84.24 ms. The longest frame grew from 214 to 230 ms,
and the later 5,100–6,000 segment ran at 21.80 FPS against 22.02 before.
Frame times still vary with the scene.

## Repeated file page lookups

A saved-room trace recorded 1,482 waits before finalizing the same
GPU-visible 10.65 MiB pool, totaling 12.07 seconds over 1,600 intervals.
This is elapsed time on the waiting thread. It overlaps replay work.
The wait is still necessary because pending commands may read the pool.

On the replay thread, 2.68% of the earlier room profile's CPU samples
landed in `FilePageIndex::intersects`. It checks whether a queued GPU
write through any alias may change a requested range of file bytes.
Each immutable index now keeps 128 starting positions for the search,
selected by 64 KiB offset bands. Each hit must satisfy both sides of
the partition for the requested file and offset. A miss searches the
whole index. Both paths check the current submission's write ranges.

We saved 150,001 queries across 13 indexes on the room route and replayed
them locally. All results matched, including 46,207 positive answers.
In a native optimized build the median over 25 passes was 29 ns per
query before and 7 ns after, with the same medians in reverse order.
The test `lookup_hints_survive_collisions_aliases_and_changing_writes`
compares against forward projection, including queries past the last
mapping and files competing for one slot.

Two uninstrumented runs reached 21.334 and 21.172 FPS. Their 95th
percentiles were 53.727 and 55.285 ms. Both passed the replay checks
and missed the 60 Hz budget on every interval. These rates overlap
earlier results. The isolated measurement establishes a cheaper lookup
without establishing a gameplay speedup.

## Bounding shader writes through the guest page table

A GPU store through the guest page table can force the CPU to wait
before copying a uniform buffer. When the address comes from constants,
the translator can often prove which ranges the store might touch.
Echora then waits only for possible writers of the underlying bytes.
The check uses the file backing the mapping, so two virtual addresses
for the same memory still conflict.

The proof follows both halves of a pointer, including a carry into the
upper word. It keeps a definition at a control-flow join only when all
incoming paths agree. A second pass handles addresses built from
constant-bank words with integer sums and products. It drops its
register facts at loop headers. Conditional stores contribute their
whole possible range. For a computed branch, the analysis uses the
same switch table snapshot as the compute translation.

A draw needs bounds for every stage that can write. The analysis sees
the draw's captured constants after the driver patches its storage
addresses. It never fetches a pointer by reading an in-flight binding
on the CPU. Unknown addresses, unsupported control flow, arithmetic
overflow in a bound or a changed mapping keep the conservative wait.
Tests execute emitted SPIR-V in the simulator and check the observed
destination against the proposed bounds, including a carry across
4 GiB and a low result that overwrites its own high input.

On a local Radeon run, a 24-present trace beginning at present 4,250
showed 349 waits for uniform data in the control and 25 with the new
analysis. The mean wait per present dropped from 11.37 to 0.66 ms.
Replay still occupied about 68 ms per present. Across the 775 intervals
outside tracing and its file write in presents 3,800–4,600, throughput
rose from 12.79 to 13.97 FPS. The 95th percentile fell from 94.11 to
90.07 ms. This comparison includes the corresponding switch recognition
and indirect dispatch guard. It used an earlier build of the analysis,
before the register overlap regression test and module split.

## Small compute reductions

A saved outdoor route ran one compute program about once a frame. Four
adjacent words received many atomic additions from the GPU. Those words
lived in imported system memory. On a Radeon, repeating a synthetic
four-word floating-point reduction over 96 invocations took 239–264 µs
per dispatch in system memory and 37–49 µs in local memory, including
the copies. Each timed batch contained 24 dispatches and ended with a
wait and a check of all four sums.

The built-in translator recognizes a contiguous run of 32-bit integer
or floating-point additions. Each operation must discard its return
value. Its address comes from an unconditional constant-buffer load
and an optional 64-bit addition with a checked carry chain. Branches
cannot enter between the load and the last addition. Other global
accesses, unknown operations, unresolved jumps and calls disqualify a
program. Indirect dispatches and writable resource descriptors also
keep the ordinary path.

The runtime resolves the interval from the bound uniform bytes and
checks the page table against the imported file. The renderer copies
a single aligned interval to device-local memory, executes the original
shader with a private one-page mapping and copies the result back.
The two [buffer copies](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdCopyBuffer.html)
and the dispatch use [memory barriers](https://docs.vulkan.org/guide/latest/synchronization_examples.html)
in the same queue. Crossing a page, changing a mapping or failing to
allocate the local page leaves the original dispatch in place. The CPU
still waits for the submission that contains the final write.

On the saved route with detailed GPU timestamps between presents 4,000
and 4,655, that program went from 2.101 to 0.255 ms per present. The
total exclusive GPU time fell from 28.22 to 26.27 ms. The runs averaged
2,798 and 2,819 draws per present. Over 3,800–4,600, throughput rose
from 9.24 to 9.52 FPS with timing enabled. These measurements include
the experimental mode for uniform reads after stores of unknown size.
The CPU still limits performance, and shader timings alone cannot
predict the frame rate.

With the default bounds checks and GPU timestamps off, one pair on the
same executable measured 10.72 FPS with local reductions disabled and
10.96 with them enabled over presents 3,800–4,600. The 95th percentile
fell from 112.48 to 110.87 ms. The loading transitions before this
window occurred more than 400 presents apart. The shared transition at
3,941 took 436 and 421 ms. More pairs would help estimate the size of
the throughput gain.

The synthetic integer and floating-point dispatches passed on RADV
with the Khronos 1.4.313 layer and [synchronization validation](https://vulkan.lunarg.com/doc/view/1.4.313.0/linux/antora/guide/latest/validation_overview.html)
enabled. The integer test also checked the bytes around the sums and
the original page table. The distribution's 1.3.275 layer crashed in
shader object creation on the same hardware, before execution. The
backtrace ended in the layer during `vkCreateShadersEXT`. The tests
also ran with a software Vulkan device.

## Repeated package reads

A temporary trace of reads of at least 256 KiB recorded 1,829 groups
of three reads from the same raw package file. The forest window between
the progress messages at presents 3,800 and 4,600 included 778 groups.
The three requests were 902,912, 902,912 and 623,388 bytes, starting
at consecutive offsets from zero. Together they match the compressed
length in the [streaming trace](#repeated-streaming-decompression).

The mounted package now keeps the last four distinct reads of 256 KiB
to 1 MiB in insertion order, up to 4 MiB of payload. Hits require an
exact image offset and length. The runtime still writes the destination
and updates the storage counters on every call. Failed reads leave the
cache alone. Host directories bypass it so edits remain visible. The
cache assumes a read-only package for the life of the mount, as does
the existing cache for compressed files.

One Radeon executable with a temporary switch ran both orders on each
route. SVC 0x21 includes all synchronous service calls, measured as
seconds holding the machine lock. The final column reports billions
of instructions executed by guest thread 85.

| Route | Cache | FPS | p95 ms | SVC 0x21 s | Instructions |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Off | 25.087 | 58.259 | 0.644 | 33.75 |
| Forest | On | 25.782 | 54.300 | 0.436 | 31.84 |
| Room | Off | 25.543 | 47.308 | 1.250 | 65.32 |
| Room | On | 25.327 | 46.643 | 0.795 | 74.23 |
| Forest | On | 25.493 | 59.055 | 0.409 | 35.49 |
| Forest | Off | 25.243 | 55.951 | 0.661 | 32.92 |
| Room | On | 25.370 | 47.562 | 0.824 | 70.70 |
| Room | Off | 25.594 | 47.171 | 1.256 | 64.70 |

Mean service lock time fell 35% on each route. Mean FPS rose 1.9% in
the forest and fell 0.9% in the room. The room also ran more of the
[comparison loops](#why-the-starting-room-instruction-count-varies).
All 9,600 intervals missed the 60 Hz budget. No run reported skipped
GPU work, stale submissions or sync timeouts. Both saves retained
their checksums.

A separate diagnostic sampled the comparison routines during room
presents 4,200–4,259. Both guest registers used as byte pointers in
the inner loops were outside the 11,620,352-byte scratch range in all
2,383 samples. The sample window includes nearby instructions where
those registers may have other roles. The two call stacks led through
the same pair of callers found in the earlier starting room trace.
The trace provides no evidence that these loops scan the scratch
allocation directly. It does not rule out indirect scheduling effects.

## Repeated streaming decompression

With the saved route and profiling starting at present 3,800, the host
repeatedly received the same three streaming packets. Together they hold
2,429,212 bytes and expand to 11,339,576 bytes with a 131,072-byte
dictionary. The streaming decoder now remembers one successful sequence
of inputs, output buffer sizes, consumed positions and results. A short
prefix decides when to start recording. Reuse requires byte equality of
the dictionary and every packet so far. If the next packet or available
room differs, the real decoder advances through the matching steps in
scratch memory and continues from there. This preserves guest writes,
cursor changes, partial reads and faults. The record holds at most 24 MiB
of payload and 256 input or output steps.

In two runs of the same experimental binary, the original path handled
790 complete groups at 17.54 ms per group. With reuse enabled, it handled
835 at 7.75 ms per group. Each timing includes writes to guest memory.
The route averaged 9.59 and 9.49 FPS respectively over presents
3,800–4,600. Decoding can overlap GPU replay, so the savings in the
decoder do not transfer directly to frame time.

### Comparing repeated streaming packets in guest memory

A forest timeline covered presents 4,170–4,230. In 48 intervals with
one submission by thread 1 and one later pool finalization by thread 6,
the first submission started 12.96 ms after the previous present on
average. Replay ran for only 0.10 ms during that time. Across all 60
intervals, thread 85's machine lock waits overlapped the decoder's
guest memory accesses for 0.69 ms per frame and physical unmapping
for 0.65 ms. The timeline adds overhead, including a file write at
the end. These overlaps cannot be added to predict a speedup.

The decoder used to copy a guest packet into scratch space and then
compare it with the last successful sequence. It now validates the
entire guest range and compares the packet in place when its length
matches. A match retains the immutable recorded packet until decoding
finishes, even if the history changes. A mismatch uses a fresh read.
The dictionary, cursor and output capacity checks still apply.

On CPU 4 we alternated the [streaming benchmark](development.md#timing-repeated-streaming-packets)
for twelve pairs after two warmup pairs. Median time for three
packets fell from 219.45 to 110.68 µs. All twelve pairs favored
checking in place. The test uses synthetic input and includes guest
output writes. It excludes lock contention and physical unmapping.

A fresh host profile with this change gave 24.706 FPS in the forest
and 25.267 in the room. The previous build trained separately reached
25.307 and 26.102 respectively. To isolate the input path we ran a
second comparison using one executable with a temporary switch and
`ECHORA_PROFILE_ZSTD=1`. The table follows run order. Streaming time
includes guest memory access and time spent waiting on locks.

| Route | Input path | Stream calls | Streaming s | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Room | Compare first | 4,827 | 1.594 | 25.823 | 46.744 |
| Room | Copy first | 4,839 | 2.272 | 25.201 | 47.977 |
| Forest | Copy first | 2,346 | 0.927 | 25.145 | 59.296 |
| Forest | Compare first | 2,364 | 0.811 | 25.288 | 54.843 |

Streaming took less time on both routes. The forest control also spent
0.330 s on 89 CPU writes waiting for queued reads. The other forest run
had none. Excluding the first hundred forest intervals, throughput was
27.131 FPS when copying and 26.954 when comparing first. The gameplay
results do not establish a consistent gain. All 4,800 intervals in
the second comparison exceeded 16.67 ms. No GPU skips, stale submissions
or sync timeouts were reported. The checkpoint checksums matched.

### Remapping scratch memory on Linux

Repeatedly unmapping the output buffer discarded its physical pages.
Writing the next buffer then incurred a page fault for each page touched.
For one repeated mapping between 256 KiB and 16 MiB, the Linux memory
backend now keeps the backing pages if host writes touched at least three
quarters of the pages. It clears every byte after removing guest access,
including bytes written only by the guest. It checks for live mappings
before releasing a previous range. Sparse buffers still release storage
on unmap. Mapping and alias checks now look up the last mapping that
starts before the proposed end in the ordered map of disjoint ranges.

A pinned single-core test mapped 11,620,352 bytes, decoded the three
packets above, checked the cursors and unmapped the buffer. The test also
compared the output with a full decode. In four paired runs in alternating
order, each with five warmups and 20 measured iterations, the median of
run medians fell from 16.39 ms to 1.39 ms with both changes. Minor page
faults in a steady iteration fell from 2,769 to zero. This test isolates
the repeated operation and excludes the rest of the game.

### Tracking host writes in groups of 64 pages

The memory backend stores a sparse bitmap of host-written backing
pages. One ordered map entry covers 64 pages. Bulk writes set a mask
per entry and invalidate only newly written guest pages in the TLB.
Unmapping removes empty entries and retains bits outside the range.
The threshold for keeping scratch storage still counts individual pages.

The [scratch benchmark](development.md#timing-scratch-mappings) ran on
one logical CPU in rotating order. After two warmup rounds, the median
of 12 run medians fell from 1.246 to 1.112 ms. The bitmap was faster
in all 12 rounds. Mapping and writing fell from 727 to 635 µs and
unmapping fell from 519 to 477 µs. Using one contiguous clear instead
of clearing each page changed the total by less than 1 µs. In a separate
two-CPU comparison, spawning a helper for the clear raised the total
from 1.113 to 1.138 ms. We kept the page clear. These tests exclude
decompression, GPU work and contention with other guest threads.

The bitmap build and the preceding build each used compiler feedback
from the forest and the same Radeon checkpoints. SVC 0x2d is the
physical unmap call. Its column reports total time holding the machine
lock inside the call over 800 forest or 1,600 room intervals.

| Route | Tracking | FPS | p95 ms | SVC 0x2d s | Thread 85 lock wait s |
| --- | --- | ---: | ---: | ---: | ---: |
| Forest | Bitmap | 24.980 | 57.870 | 0.591 | 1.855 |
| Forest | Individual pages | 25.014 | 59.737 | 0.729 | 2.130 |
| Room | Bitmap | 25.748 | 46.372 | 1.206 | 3.867 |
| Room | Individual pages | 25.574 | 47.572 | 1.481 | 4.435 |

The lock times fell on both routes. FPS moved by less than 1% in
opposite directions. Each build had its own training run and we tested
each route once per build, so these results show no clear throughput
gain. Every interval exceeded 16.67 ms. Neither build skipped GPU work,
submitted stale commands or timed out on sync.

### Replacing partially reused mappings

A live allocation inside a previous scratch buffer could prevent reuse
of a new buffer elsewhere indefinitely. When switching buffers, the
Linux backend now walks the gaps between mappings. It releases only the
free parts of the old buffer outside the new one. A live page, its aliases
and any overlapping part of the new buffer remain intact.

A trace of physical unmaps on the saved route recorded 1,035 buffers
of 11,616,256 bytes. Applying the old selection rule to that trace
gave 60 first uses and 975 repeated uses blocked by the same 100 KiB
of live memory in an older 356 KiB buffer.

A pinned test used those buffer sizes and checked the values on all 25
live pages through an alias after each cycle. As above, the test decoded
three packets and checked the output and cursors. Across four pairs with
the same warmup and sample counts, the median of run medians fell from
7.67 ms to 1.39 ms. Median minor faults per iteration fell from 2,769 to
zero. The test isolates the streaming work that can overlap rendering.

### Reusing Linux guest mappings across split unmaps

The physical and guest views of the same backing have distinct page
tables. Keeping physical pages resident can still leave faults on
the first guest reads through a newly created mapping. We tested
changing guest protections with `mprotect` while keeping the file
mapping. A release still removed guest access before clearing or
discarding backing.

An initial exact-range check rarely matched. In the room, between
the 4,000 and 5,600 progress messages, we saw 1,556 mappings of
11,620,352 bytes and 1,556 releases of 11,616,256 bytes. The guest
typically released the last page separately. A second trial allowed
subranges wholly inside a known direct file mapping. Replacing any
overlapping mapping invalidated the record. A private test checked
the inaccessible ranges, core dump exclusion and replacement with
an alias followed by remapping at the original offset.

We timed the [split scratch test](development.md#timing-scratch-mappings)
on CPU 4 against the same gameplay library with the switch off and
on. Each cell gives the median of 12 process medians in µs after
two warmup pairs, alternating order. Write includes mapping and the
initial guest zero check. Stride zero skips guest reads after writing.
The phase medians need not sum to the median cycle time.

| Stride in pages | Write, off → on | Read, off → on | Unmap, off → on | Total, off → on |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 231.65 → 225.17 | 0.02 → 0.02 | 166.88 → 158.34 | 402.30 → 385.13 |
| 64 | 231.51 → 275.29 | 80.07 → 0.21 | 227.14 → 210.09 | 542.29 → 488.94 |
| 16 | 231.66 → 418.97 | 312.15 → 0.62 | 408.68 → 356.50 | 957.31 → 779.04 |
| 1 | 231.72 → 419.33 | 344.24 → 7.40 | 409.96 → 357.31 | 989.76 → 787.62 |

Reuse won all 12 pairs at each stride. In gameplay we measured
physical unmap lock time in ms/frame. Minor faults cover all benchmark
child processes including startup, so the counts can include unrelated
work outside the FPS window. The same runner and six translated
bundles were used throughout. The runner had 195 control-flow
mismatches with the host profile.

| Route | Reuse | Minor faults | Unmap | FPS | p95 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| Room | On | 2,780,326 | 0.669 | 36.716 | 32.076 |
| Room | Off | 2,928,022 | 0.707 | 36.373 | 32.321 |
| Forest | Off | 2,886,421 | 0.682 | 35.346 | 38.302 |
| Forest | On | 3,220,916 | 0.664 | 34.738 | 42.583 |
| Forest | On | 3,301,372 | 0.673 | 35.190 | 39.063 |
| Forest | Off | 2,873,001 | 0.682 | 35.286 | 40.177 |
| Room | Off | 2,899,128 | 0.688 | 36.654 | 32.135 |
| Room | On | 2,740,932 | 0.671 | 36.916 | 31.472 |

Unmap time fell in all four pairs. Room throughput improved slightly
in both orders and forest throughput fell in both. We kept the
existing mapping behavior and added a regression test for the split
release. Both checkpoint hashes matched and there were no GPU skips,
stale submissions, sync timeouts or double dispatches. All 9,600
intervals exceeded the 60 Hz budget.

## Mesh and task shaders

Historical: this is the C++ shader recompiler Echora used before its own
translator. It is no longer part of the repository (it can still be loaded
as a plugin).

The game's NVN table includes the whole `DrawMeshTasks` family, and the OoT
bring-up notes say the opening uses `DrawMeshTasksIndirect`. The shader
recompiler was first pinned to PokeDinner, which has no task or mesh
stages. Eglantine (GPL-3.0, branch `nx2`) added them in `310dd59`
("translate Switch 2 task and mesh programs", for VK_EXT_mesh_shader): task
programs write a payload, mesh programs write vertex and primitive groups,
and the two mesh instructions sirit lacks are patched in after assembly.
The RX 9070 XT (RADV) exposes task and mesh stages with subgroup size
control 32-64.

## Recompiler pin: Lichii

Historical: this is the C++ shader recompiler Echora used before its own
translator. It is no longer part of the repository (it can still be loaded
as a plugin).

The pin moved from PokeDinner (`c3ce9bc`) to Lichii (`809fb3a`), an
Eglantine fork that carries the task and mesh work and lowers more of OoT's
Ampere code. The two diverge from a common Eglantine base of 2026-10-30.
Measured with `translate-dump` and `shader-check` (translate, then compile
on RADV) over every stage OoT reached in a 3001-frame run through the title
and intro movie (6074 stages, `EDEN_NX2_TENSOR=1`):

| Pin | Translated | Compiled on the driver |
|---|---|---|
| PokeDinner `c3ce9bc` + 9 patches | 4472 | 4472 |
| Lichii `809fb3a` + 5 patches | 5960 | 5960 |

No stage translates with PokeDinner and fails with Lichii. The compute
stages PokeDinner skipped in that run (LEA op 291, op 4a4, a USHF form
op 899) all translate with Lichii. Over a further 10,044 captured Switch 2
programs from another title, Lichii translates and compiles 8485 against
PokeDinner's 7830, again with none lost.

Five of PokeDinner's patches are upstream in Lichii in more general forms
(TXQ second destination, TLDS x/z pairs, FSETP with a uniform source,
undefined registers as zero, UIMAD.WIDE with an immediate) and were
dropped. Patch `0010` keeps the uniform clamp idiom (UISETP then USEL)
foldable to IMNMX through any UPn, as PokeDinner did; Lichii accepted only
UP0, so indirect-branch tables guarded through another UPn failed to track.
The 87 stage-buffer reads were mesh (81) and task (6) programs translated
as vertex programs: classified as at draw time (`translate-dump` does), all
translate. Patches `0011` (register shadowing for P2R, FMNMX with an
immediate and indexed LDC) and `0012` (FSEL with a uniform source) fix 11
more; the remaining 16 are per-tap gathers whose offsets are not provably
constant (op b63, 15) and one return linkage mode (op 950).

## Licensing decision

Echora offers its original code under [MIT](../LICENSE-MIT) or
[Apache 2.0](../LICENSE-APACHE). The historical references above keep
their own licenses. See [the notices](../NOTICE.md) for provenance.
