# Testing

`cargo test --workspace` needs no game files. It covers:

| Crate | Coverage |
|---|---|
| `echora-nup` | Synthetic archives built by a test-only writer (`tests/common`): raw and zstd extents, shared extents, navigation and lookup, meta records, extraction, parallel verification; rejection of a tampered TOC, UUID mismatch, truncated or extended files, unknown codecs, out-of-bounds or misaligned extents, names outside the pool, path-traversal names, and an update without a base. Corrupted extent bytes are detected by both verification and reads. |
| `echora-content` | NSO and NPDM header parsing; flat and layered dump directories; numeric update ordering; program-package selection; content-addressed ExeFS caching, reuse, repair of a damaged entry and re-keying on changed input. |
| `echora-loader` | ZBIC step-table generation; hand-derived BIC descriptions (including low-probability counts); standard table descriptions read back unchanged; byte-identical re-transcoding of libzstd frames at four levels over seven inputs (raw, RLE, compressed and treeless literals, FSE, RLE, predefined and repeat sequence modes); truncated and trailing-data frames. NSO parsing: LZ4 modules, hash mismatch, bad sizes, overlapping segments, header overlap, image budget, flag handling, ExeFS load order and required modules. MOD0: signed relative offsets, unterminated dynamic tables, out-of-range relocation tables, bounded GNU-hash chain walks, GNU-only symbol tables with RELR and exported-symbol lookup, unknown tags. |
| `echora-simd` | SIMD/FP semantics and fast paths (each fast path against the exact one). |
| `echora-guest` | CPU register/flag helpers, PAuth stripping, guest memory mappings, permissions, aliases, atomics and the guest view. Tests verify that every guest view mapping is excluded from core dumps. |
| `echora-lift` | Decoding, discovery, jump tables, block construction and emitted Rust for each instruction family; register def/use per instruction; spin-loop detection, call targets, structured control flow and the indirect-branch audit (`dispatch`) on assembled programs; `written_register` (the jump-table walk's view of writes) against the decoder over random words; a differential test of the decoder against yaxpeax-arm (see [Differential and semantic tests](#differential-and-semantic-tests)). |
| `echora-aot-tests` | Programs lifted at build time and executed natively: CRC32/CRC32C against zlib-derived values, MRS/MSR NZCV, FP across-lane reductions with NaNs and signed zeros, CASP (X and W forms, aliasing, misalignment), SABAL/UABDL, UDOT/SDOT against independently computed results, integer and flag results, call/return with and without PAuth hints, step budget, unsupported system registers, undiscovered indirect targets, calls across dispatch windows and holes inside them, CAS/LDADD at every width including register aliasing and SP forms, load/store-exclusive loops and monitor clearing, LDAR/LDAPR/STLR, alignment faults, and a store to an unmapped page ending the process with the guest address (in a child process with core dumps disabled). Also the semantic differential tests below. |
| `echora-resolution` | Non-integer scales, internal resolution independent of output, exact-size aspect checks, ultrawide pillarboxing and view expansion (21:9, 32:9), 16:10, seamless viewport tiling at 1366x768, fixed versus screen-relative targets, change impact, degenerate sizes. |
| `echora-config` | Round trip, partial files, unknown-field and range rejection, future schema rejection, change classification, requested-versus-effective resolution, atomic save. |
| `echora-runtime` | IPC framing and the system services, threads, scheduling and synchronization, NPDM capabilities, content metadata and RomFS, file systems, display and HID, the NVIDIA driver, NVN formats and SASS program lengths, the audio renderer, AV1 decoding, logging. |
| `echora-gpu` | Vulkan on the host's driver: a triangle draw, a compute dispatch into a storage buffer, whole and partial clears read back; the shader library's ABI layout and short-program rejection; loop guards on SPIR-V; rational resolution scales and aspect-preserving presentation. |
| `echora-runtime` menu | Navigation and controller repeat, release of game input, help text bounds, blurred backgrounds, applying or discarding edits and preserving hidden or newer settings. |
| `echora-launcher` | Installation, selection, supported builds, preparation progress, desktop controls, starting a prepared game without a display server, environment overrides and report policy. The ignored installation test uses `ECHORA_TEST_NUP`. See [setup checks](design.md#maintenance). |
| `echora` | Preparation progress and failure propagation across processes, matching the runner to its build stamp, job counts, counting samples by source region, selecting only host packages for tuning and limiting profile collection to the active directory. |
| `echora-shader` | Instruction decoding from known fields; translations run in the simulator against models written apart from the translator (texture, half-float and branch forms, matrix multiplies on each path). |
| `echora-shader-abi` | The push-constant block's field offsets, the descriptor layout and vertex formats. |
| `echora-av1` | Header elements on hand-written bitstreams, and every picture checked against rav1d ([AV1 decoding](av1-decode.md#tests)). |
| `echora-input` | evdev capability words, button mapping by position (with the xpad north/west swap), triggers, hats and sticks within the circle. |
| `echora-audio` | Volume scaling and clamping; a bounded queue that plays silence on underrun; a stall's backlog is dropped while steady playback keeps every sample. |

Ignored tests, run with `ECHORA_TEST_NUP` set, open the real archive, verify
every ExeFS file, and check that NUP and directory inputs produce the same
ExeFS key and build ID. With `ECHORA_TEST_EXEFS` set to a cached ExeFS
directory, the loader test decompresses every module, requires every
segment to be hash-checked and every module to carry MOD0 dynamic metadata
with a counted symbol table.

Shader translation is checked offline against the stages a run dumps
(`ECHORA_SHADER_DIR`): `cargo run -p echora-shader --example survey -- DIR`
translates each one with the Rust translator and ranks what it refuses
(`SURVEY_KEYS=KEY,...` with `SURVEY_SPV_DIR=DIR` also writes those programs'
SPIR-V there for `spirv-dis`), and
`shader-check --compare` in `echora-gpu` also compiles them on the host's
Vulkan driver. `translate-dump` and plain `shader-check` need a plugin.

The running game is checked from its run reports and from presented frames
saved with `ECHORA_CAPTURE_EVERY` ([development](development.md)). These
checks need the game and are not part of CI.

For a renderer comparison, record the commit and SHA-256 of each runner
alongside the guest library hashes, save checkpoint and timed present range.
When different source snapshots mount at the same path and share a Cargo
target directory, older source timestamps can leave a previous runner in
place. Use separate build outputs or force the changed host crates and
runner to recompile and verify the compiler log before measuring.

To trace a color difference, set `ECHORA_GPU_PIXEL_WATCH=first:end:key:x,y`
with decimal pixel coordinates in the guest render target. Use a hexadecimal
target key or `@storage` with a hexadecimal guest storage address. Join
multiple targets or coordinate pairs with `+`. For example,
`ECHORA_GPU_PIXEL_WATCH=10600:10601:12+@ab:64,32+96,48` watches both
points on both matching targets at present 10,600. Each point records its
first value and subsequent changes independently for the bound mip and layer.
Use `end = first + 1` to inspect one present. Longer ranges sample multiples
of 60 and exclude the end. Scaled targets use the same nearest-filter
conversion as a full readback. Each sampled point transfers 16 bytes to the CPU.

Set `ECHORA_DRAW_LOG` to a JSONL path and `ECHORA_DRAW_LOG_FROM` to the
first present to log. Indexed instanced draws include the first instance and
instance count as the final two elements of `args`. Older captures recorded
only the first five arguments, so their instance ranges are unknown.

The vertex stream range tests cover the fixed-function input path. One draw
starts at instance 7 with a divisor of 3, so its first four instances use
stream elements 7, 7, 7 and 8. A second draw has an attribute that extends
beyond one stride. Both tests check the exclusive end of the bytes supplied
to Vulkan. [Vulkan vertex input address calculation](https://docs.vulkan.org/spec/latest/chapters/fxvertex.html#fxvertex-input-extraction)

## Differential and semantic tests

These need no game and run with `cargo test --workspace`. They compare the
decoder with an independent one, and lifted code with reference
interpreters written from the Arm pseudocode in the tests themselves. Each
test runs on its own with `cargo test -p <crate> --test <name>`; add
`-- --nocapture` to see the counts it logs. Every one was checked by
breaking its reference on purpose and seeing it fail.

| Test | Checks |
|---|---|
| `echora-lift` `decoder_differential` | Random operand fields of every encoding class the decoder accepts, decoded by it and by yaxpeax-arm: opcode, registers (SP versus zero register), immediates, targets, addressing, system registers, and for SIMD/FP the scalar sizes, arrangements, lanes and register groups. A million random words: every accepted word must be valid. Known name differences are listed in the test. |
| `echora-aot-tests` `semantics` | About 3,000 random encodings of the integer classes (ALU in every operand form, flags, bitfield, multiply, divide, shifts, bit operations, loads and stores in every addressing mode, pairs, conditional branches, CRC32, CAS/CASP and the other LSE atomics, acquire/release, exclusives, MRS/MSR NZCV), each from 24 random states: registers, SP, NZCV, memory and branch outcome. |
| `simd_semantics` | About 3,900 integer SIMD encodings: vector and scalar arithmetic, compares, shifts (saturating and rounding included), pairwise and across-lanes, widening and narrowing, dot products, PMULL, permutes, EXT, TBL/TBX, DUP, INS, UMOV/SMOV, MOVI, vector logic, AES and SHA-1/SHA-256. |
| `fp_semantics` | About 5,300 scalar and vector FP encodings, sampled per operation, on inputs with NaNs, infinities, zeros and denormals, with FPCR.FZ and DN at random: NaN propagation, default NaN, flush to zero, fused forms, FMAX/FMIN and NM, conversions in every rounding mode, half precision, FRECPE/FRSQRTE and the step forms, and the FPSR flags IOC, DZC, OFC and IDC. A known runtime difference (the sign of a NaN through FNMUL, FRECPS and FRSQRTS) is accepted and counted. |
| `simd_memory_semantics` | SIMD loads and stores: LDR/STR B to Q in every addressing mode, LDP/STP S/D/Q, LD1-4/ST1-4 (multiple and single), LD1R-4R, post-indexing. |
| `sequences` | 600 random sequences of 4 to 12 integer, flag and memory instructions with forward branches: interactions inside a block, straight and with one- to three-instruction slices (resuming through the dispatcher after host boundaries). |
| `loops` | Counted loops with mid-loop entries, ADR + BR to blocks reached only through a register, ADRP + ADD + BLR into leaves mid-window and mid-block; straight and sliced. |
| `switches` | 200 jump tables (2 to 8 ways, halfword and byte entries) recovered by discovery; straight and sliced. |
| `kernel_calls` | The call-shaped benchmark kernels (calls, calls2, gamecalls, crossing, gamefn, vcalls) as the benchmark lifts them, at small iteration counts against the reference interpreter, whole and sliced into host boundaries: registers, SP, NZCV, objects and stack. |
| `calls` | 300 callers using BL and BLR into leaf functions in other windows, some nesting calls behind STP/LDP of X29/X30: registers, memory and stack. |
| `byte_runs` | Short-circuit comparisons and searches against the interpreter, including page boundaries, early exits, short budgets and resumption through a nested loop. |
| `window_calls` | Window calls (`EmitOptions::window_calls`) against the build's own emission: 63 game-shaped callers and 40 functions (frames, BL and BLR, B tail calls, a jump through BR, BR X30 and RETAA, early returns to another window, SVCs, recursion, UDF faults, PLT stubs, float and SIMD bodies, a window fallthrough, a missing block, a switch through a jump table, a function over the block limit, a game-shaped function) lifted in pairs without and with window calls (one region, the table, every other region, early exits, audited; deferred charges, steps-local, dense dispatch, direct calls, stub windows) and with lifted functions with summaries (64 KiB and 1 KiB regions, audited, direct calls, deferred charges, steps-local), each lift in a child process; whole, sliced and budgeted runs must match in every general and vector register, SP, NZCV, FPCR, FPSR, PC, step and boundary count, trap, data memory and stack. The table must be installed and used (recent-PC ring), and an integer twin matches the reference interpreter. The semantic suites also check `echora_lift::defuse`'s register effects against each sampled instruction's lifted code (`tests/common/effects.rs`). |
| `exclusives` | LDXR/STXR pairs on one context, sliced, and on two contexts interleaved on one memory, against the runtime's local and global monitor model (a successful STXR on one context fails the other's pending pair). |
| `spin_kernels`, `spin_semantics` | The spin-loop detector on the benchmark kernels (only the polling loop spins) and on 400 random loop candidates and every generated program: each reported loop, run from random states, never exits once it has come back to its head, and every pure poll is found. |
| `stress` | The patterns a job system uses (`src/stress.rs`: claims from a shared index by CASAL, LDAXR/STLXR and LDADDAL; a ticket lock with LDAR, STLR, SEVL, WFE and SEV; a seqlock; message passing by STLR/LDAR and by DMB; a Treiber stack pushed and popped with CASPAL on a {pointer, tag} head; 64-bit halves of STP/LDP and STR/LDR Q pairs) on two to four Cores sharing one Memory on host threads, plain and preempted (slices end every 1 to 64 instructions, clearing the monitor and yielding the host thread). Each checks its invariant: every item claimed once, no torn pair inside the lock or in a seqlock read, every message whole, every stack node present once and never owned twice, no torn 64-bit half. `ECHORA_STRESS_SCALE=N` multiplies the work. |
| `concurrency` | Plain guest loads and stores against another host thread: two Cores on one Memory, each on its own thread. A polling loop on a plain LDR (pure, and with a counter so it gets no spin hint) must end once the other thread stores to the flag, with no host boundary in between, so a load the compiler hoisted out of the loop would hang. A store then a load, and two loads of one address, are checked for their single-threaded meaning; their machine code shows the compiler keeps the store and load in order but merges the two loads into one (allowed by Arm's memory model). |
| `echora-runtime` `folded_cores` | The parallel scheduler with guest cores folded onto fewer workers (two to five), and at six: a worse-priority thread on another core of the worker must run while a better one spins; equal priorities on one folded core take turns; a thread with its DisableCount set holds only its own core, with nothing else (not even a better priority) run there meanwhile. |
| `sync_stress` | Twelve guest threads on all six cores with mixed priorities, through the real Machine and scheduler at one to six workers: each round a counter increment under a user mutex (ArbitrateLock/Unlock, with a yield inside the section every other round), a turn in a ring on one address (WaitForAddress / SignalToAddress) and a barrier on a condition variable (WaitProcessWideKeyAtomic / SignalProcessWideKey). Checks every count exactly, the ring's order, that condition waits return with the mutex owned, and that the run ends (no lost wake-up). Two more modes add SetThreadCoreMask each round: threads moving themselves (then told the new core, by the one worker that serves it; thread 0 moves with its DisableCount set and must stay on its worker until it re-enables), and threads moving the next thread, often while it waits. |
| `wait_timeouts` | At one to six workers, for WaitForAddress, WaitProcessWideKeyAtomic and WaitSynchronization: a thread times out (TimedOut, index -1 for handles, without the mutex for a condition variable) and leaves the queue, so a later signal for one waiter finds and wakes only the next waiter (the address signal's waiter count, the cleared key word, the exiting thread's handle), and nothing writes the timed-out thread's registers again. A condition waiter signaled while another thread holds the mutex still times out at its deadline (TimedOut, without the mutex, which its holder still owns). Then signals racing timeouts over 120 rounds of varying deadlines and delays: on an address the signal woke the waiter exactly when its wait returned 0; on a condition variable a wait returns 0 owning the mutex (only once the signaler releases it) or TimedOut without it. CancelSynchronization as Atmosphere's KThread::WaitCancel: a thread in WaitSynchronization returns Cancelled (index -1); a running thread, or one in an address or condition-variable wait, is not woken, and its next WaitSynchronization returns Cancelled once; and over 120 rounds of cancels racing timeouts, each cancel ends exactly one wait (the raced one or the next). |
| `structure_semantics` | Every window's structured tree from `echora_lift::structure` (blocks, loops, ifs, dispatch, irreducible regions and their switches) run on the reference, against plain execution of the window: straight from every entry, and sliced, with every block an entry and the tree left and re-entered after a third of the blocks. |
| `memory_faults` | Every plain load and store form (each size, sign extension, writeback, S/D/Q, LDP/STP), the exclusive, ordered, LSE atomic and SP-based forms and an exclusive pair, from aligned, misaligned, 16-byte- and page-crossing addresses, read-only, unmapped and translated-code pages, the address space's end and outside it, against a model: completed accesses as the reference interpreter computes them, alignment and SP traps by kind and address with nothing changed, the panic of an address outside the space, and (in child processes) accesses to bytes the guest may not access ending the process by SIGSEGV with the handler naming one of them. |
| `mxcsr_groups` | Vector FADD, FSUB, FMUL, FDIV, FMLA and FMLS (4S, 2S, 2D, by element), FABD, FMULX, FMAX, FMIN, FMAXNM, FMINNM, FRECPS, FRSQRTS and the pairwise FADDP, FMAXP, FMINNMP and FMAXNMP (4S) alone, in a chain reusing registers and in groups shaped like the vnorm, fpairs and misc kernels (with FRSQRTE, scalar FADDP and FMAXV), and the scalar FADD, FSUB, FMUL, FDIV, FNMUL, the four fused forms, FSQRT, FCVT between single and double alone and in chains, SCVTF, UCVTF, FCVT{N,P,M,Z,A}{S,U} to a general register, FCMP and FCMPE (after an FMUL, in a chain reading a converted general register back and feeding a branch), lifted with `mxcsr_groups` (native arithmetic checked by MXCSR's flags and a test of every result), against the helpers alone: 276,000 runs, X0-X4 holding integers at every width's edges and the general registers and NZCV compared, from normal, inexact, denormal, smallest normal, values rounding to it, zero, infinite, quiet and signalling NaN, overflowing and underflowing lanes under FZ, DN, round toward minus infinity and FPSR with and without IXC. x86-64 only. |
| `special_lanes` | Vector FADD, FSUB, FMUL, FDIV, FMLA and FMLS (4S, 2S, 2D, by element) alone and in a chain, lifted with `special_lanes` (lanes with infinite or quiet NaN operands taken natively when the result is exact), against the helpers alone: 64,000 runs from the same lane classes and statuses as `mxcsr_groups`. |
| `mxcsr_forms` | Every form an MXCSR group admits (`mxcsr_group_op` or `run_other_op`, 649 found by decoding the SIMD space), alone, after an FMUL and before an FADD, and a game-shaped angle-wrap block (FRINTM, FMUL by element, FSUB, FCMGT, BSL, FMAX, FCMEQ, FMOV, TBZ) in 2S and 4S, lifted with `mxcsr_groups`, against the helpers alone: 389,800 runs from normal operands with IXC set, so the groups commit. x86-64 only. |
| `golden` | The default emission's hash, so a change to it is seen. |
| `fp_status` | FPCR and FPSR in window locals against the plain path. |
| `fused_flags` | Flag setters fused with their B.cond (`EmitOptions::fused_flags`, lifted with it on whatever the features): SUBS, CMP, CMN, ADDS (shifted, immediate, extended; 32 and 64 bits) and ANDS/TST before every condition, with successors that overwrite NZCV (must fuse) or need it: a CSEL in a successor, the SVC ending the program, a CCMP before the branch or in a successor, an indirect branch to a block reading NZCV (must not fuse). About 20,000 runs from states at every condition's edges, straight and sliced, against the reference. |

The generated programs come from `build.rs` in `echora-aot-tests`, with
fixed seeds. Memory instructions in them use X28 as their base and X27 as
their index, which nothing else writes, so every access stays inside the
data area: an unmapped guest access ends the process by design.

## Codegen speed without the game

`echora-aot-tests` has a benchmark of lifted code. It needs no game and runs
in seconds, so codegen changes can be compared before a game run:

```
cargo bench -p echora-aot-tests --bench kernels
cargo bench -p echora-aot-tests --bench kernels -- calls --scale 4 --runs 5
```

`build.rs` lifts the kernels from `crates/echora-aot-tests/src/kernels.rs`
through split emission, the layout real builds use, and the benchmark runs
them natively, reporting guest instructions per second (best and median of
`--runs`):

| Kernel | What it exercises |
|---|---|
| `arith` | A tight integer loop: add, shifted EOR, MADD, ROR, flags and a back-edge. |
| `memcpy` | 64 KiB copies with LDP/STP of Q registers and post-indexing. |
| `memset` | 64 KiB fills with STP of X registers. |
| `calls` | Two BLs per iteration to leaf functions in another dispatch window. |
| `calls2` | A BL per iteration to a function that keeps a frame and calls both leaves. |
| `gamecalls` | A game-shaped update loop: state in callee-saved registers, per object a call of an update function (frame, saved X19/X20, loads and stores, a clamp leaf and a flag getter in another window) and a hash leaf. |
| `crossing` | A game-shaped update loop calling a function laid across a window edge: its first 24 instructions end one window and its four-round inner loop runs on into the next. |
| `gamefn` | A game-shaped update loop calling, per object, a long function: a frame saving X19-X22, loads, compares and branches, a four-way switch through a jump table, calls of two leaves, stores back. |
| `vcalls` | Virtual calls: an update loop calling, per object, one of two small functions through a table of function pointers (BLR), alternating. |
| `switch` | An eight-way switch through a halfword jump table (BR). |
| `vector` | FMLA, FADD and FMUL on 4S vectors loaded with post-indexing. |
| `poll` | An LDAR/CBZ polling loop; the host ends it after 500 slices of 100,000 instructions, as another thread setting the flag would. |
| `scalar` | Single-precision loads, FMUL, FMADD, FCMP, FCSEL and a store, with flush-to-zero. |
| `ldst` | A 64-bit LDR, an ADD and an STR per word: the cost of plain guest loads and stores. |

A positional argument filters kernels by name, and `--scale` multiplies each
kernel's work. The kernels are original code, written in Rust with the
dynasm-rs assembler macros (`src/kernels.rs`, and the stress programs in
`src/stress.rs`), so no external assembler is needed; a unit test checks
that each entry in the entry table is where its label is. `cargo test`
builds the kernels but does not run the benchmark.

To compare a change, save a run before it and compare after it:

```
cargo bench -p echora-aot-tests --bench kernels -- --runs 5 --save /tmp/before.txt
cargo bench -p echora-aot-tests --bench kernels -- --runs 5 --compare /tmp/before.txt
```

The second run prints each kernel's best and median rate before and after,
with the change. Single runs vary by several percent, so use several runs.

The cost of the runtime's machine lock across workers is modelled by a
third benchmark, without the runtime or the game:

```
cargo bench -p echora-aot-tests --bench lock [-- [--workers 1,2,4,6] [--hold US] [--nvn-lock global|own|recording|split|none] [--fast F]]
```

The other options are listed in `benches/lock.rs`.

W workers on host threads run the arith kernel in slices, and after each
slice do `--hold` microseconds of host work, split as the game's is
measured: 62% NVN, 1.3% slice-end scheduling, the rest SVCs and IPC.
NVN work runs under the global lock, under its own lock or under none
(`--nvn-lock`), and `--fast` makes a share of the scheduling lock-free.
The benchmark prints the aggregate guest rate, the speedup over one
worker and the shares of time running, waiting and holding the global
lock.

Codegen choices that are off by default have features on `echora-aot-tests`
that lift with them on: `inline-vector` (common vector operations as native
code), `fused-flags`, `whole-vector-checks`, `fp-status-locals` and
`structured` (each window's entries from its structured tree).
Run the semantic suites with the feature to check a choice
(`cargo test -p echora-aot-tests --release --features structured`; this one
builds more slowly than the flat default), and the benchmark with it to
measure it. `structured-kernels` structures only the benchmark kernels and
builds quickly:

```
cargo bench -p echora-aot-tests --bench kernels -- --runs 5 --save /tmp/flat.txt
cargo bench -p echora-aot-tests --bench kernels --features structured-kernels -- --runs 5 --compare /tmp/flat.txt
```

The size of the generated Rust and its compile time, per emission mode
(flat, structured, inline_vector), come from a second benchmark:

```
cargo bench -p echora-aot-tests --features codesize --bench codesize [-- [MODE] [--opt N] [--runs N]]
```

With the `codesize` feature, `build.rs` also writes every program it lifts
through split emission once per mode, each as a crate of its own. The
benchmark compiles each with rustc as cargo compiles a region of the game
build (an rlib at `opt-level` 1 with 16 codegen units) and prints the
bytes of Rust per guest instruction and the compile time. Compiling every
mode takes several minutes, so pass a mode to measure only that one.

CI checks formatting, runs Clippy with warnings denied and runs the
workspace tests on Linux x86-64. Game runs and hardware validation use
separate local tests.

## Rendering with gaps between attachments

The renderer keeps up to eight color bindings, image views and Vulkan
attachment descriptions inline. The sparse pass test checks that a gap
at location 1 leaves location 2 intact, that the common render area
matches the smaller image, and that rejecting an invalid mip leaves the
previous pass usable. Run it with a Vulkan device.

```sh
cargo test -p echora-gpu --lib sparse_render_pass
```

An invalid mip report now includes the target dimensions, format, layer
and level count. The saved-room run identified 21 skipped draws requesting
level 8 from a 260 × 260 R8G8_UNORM attachment with eight levels.

At two-thirds scale, a 260-pixel side shrinks below 256 and can no
longer hold nine levels. The renderer keeps guest dimensions in that
case. Run `cargo test -p echora-gpu downscaling_keeps_the_last_guest_mip`
on a Vulkan device to cover both initial allocation and extending a
shorter chain with existing pixels. Replay the [movement test](development.md#repeatable-gameplay-benchmarks)
and check the entire report for skipped draws. The corrected run had none.
