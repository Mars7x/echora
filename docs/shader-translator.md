# Shader translator (`echora-shader`)

The game's GPU programs are NVN2 programs: NVIDIA Ampere (SM 8.x, the
Switch 2's T239) machine code with a control section. `echora-shader` is
Echora's own translator, in Rust. It translates every program the game has
used so far, and is the default. An external translator plugin can still
be loaded ([shader-plugin.md](shader-plugin.md)): by default it gets only
a program this translator refuses, `ECHORA_SHADER_TRANSLATOR=plugin` sends
it every program, and `ECHORA_SHADER_TRANSLATOR=compare` compares the two.

## Design stance

- **Our own architecture.** References are used for facts only (instruction
  encodings and exact semantics), never for structure or code: Lichii's
  Ampere front end (GPL-3.0-or-later, the main reference, because it already
  handles the forms the game uses) and Mesa's NAK (MIT, for clean bit
  layouts). Both are credited in NOTICE.md and docs/research.md and in the
  headers of files that use their facts.
- **Ampere straight into our IR.** No lowering to Maxwell first.
- **A GPU page table for global memory** (guest GPU virtual address to
  device address, set up by the runtime and renderer), in place of tracking
  where storage buffers are: no heuristic search of driver tables.
- **Safety built in**: one shared per-invocation loop budget for every loop,
  and memory accesses outside mapped pages reading zero and dropping writes,
  rather than hangs or device loss.

## Ahead-of-time translation

`echora shaders` inventories the GPU programs in RomFS and found 34,275
unique stages in the supported game. The plan is to translate them at the
first start and fill the driver's cache to avoid compilation during play.
That makes three goals first-class, next to correctness:

1. **No runtime state in a translation** wherever possible. Storage-image
   integer-ness, texture view types, render-target formats, vertex input
   types and the resolution scale are runtime inputs (specialization
   constants, push constants, or paths chosen by descriptors), not baked-in
   variants. The page table removes buffer tracking entirely; texture and
   image handles index descriptor arrays at run time.
2. **Explicit, enumerable variants.** Where a variant cannot be avoided, the
   translation reports it, and the runtime records the variants it meets so
   the next start precompiles them too.
3. **Throughput.** Translation is a pure function of its inputs, so stages
   can be prepared in parallel.

## Interface (agreed with the GPU side)

- `echora-shader-abi`, a small dependency-free crate, holds the shared
  types (translation result, descriptors, stages, the push-constant block
  and `ABI_VERSION`, which is part of every shader cache key). The plugin
  interface fills the same types.
- `echora_shader::translate(program, &Parameters) -> Result<Translated,
  Unsupported>`: pure, no callbacks. `Parameters` carries what the program
  does not: the stage slot a task or mesh program is bound as, the mesh
  state, compute sizes the control section leaves out, and how HMMA
  translates;
  `Unsupported` names the first unhandled instruction or feature and its
  offset. `Translated` lists the specialization constants and push
  constants it reads.
- `ECHORA_SHADER_TRANSLATOR` selects `rust` (the default, with fallback to
  an installed plugin), `plugin` or `compare`.
- **Page table**: 4 KiB pages (`PAGE_SHIFT` 12, the granularity of NVN
  memory pools, so no page spans two pools); a buffer of u64 device
  addresses (0 unmapped) for `[va_base, va_base + pages * 4 KiB)`; the
  table's address, `va_base >> 12` and the page count in bytes 112-128 of
  the push-constant block. A global access reads
  `table[(va >> 12) - base] + (va & 0xfff)`
  through PhysicalStorageBuffer64. The built-in translator checks
  natural alignment on global loads, stores and atomics, including
  cached lookups and 16-byte copies to shared memory. With 4 KiB pages
  and access widths of 1, 2, 4, 8 or 16 bytes, an aligned access stays
  within the starting page. Echora treats a misaligned address like an
  unmapped page. Reads return zero and writes have no effect. This
  models a guest fault conservatively without raising an exception.
  See the [page boundary test](research.md#checking-global-shader-accesses).
  Repeated global accesses through one base can reuse the last page
  and its device address within an invocation. The page table stays
  fixed, so the [cache can also retain zero](research.md#caching-zero-page-table-entries)
  for an unmapped page. Each access still checks its predicate and
  alignment. The simulator's `unmapped_pages` counts failed bounds
  checks and reads of zero entries. Two accesses that share one zero
  entry lookup contribute one miss. Two out-of-range accesses still
  fail the bounds check twice.
- **Vertex pulling**: a vertex program fetches its generic inputs from
  guest memory itself, through the page table, so one translation serves
  every attribute format. Bytes 80-96 of the push-constant block
  (`VertexFetch`) hold the address of the draw's table of
  `VertexAttribute`s (one per input location: guest address, stride,
  instance divisor, format, readable size), the base instance and a mask
  of present entries. The format is decoded in the shader
  (`VertexFormat`: component count, 8/16/32-bit or packed layout, and
  normalized, integer, float or scaled numbers), bit-exact for integers.
  Index buffers stay fixed-function.

## Order of work (done)

1. **Decoder**: 128-bit words into typed instructions; unsupported forms are
   `Op::Unknown` with the raw bits, never a panic.
2. **IR** and lowering of the common ALU, memory and control forms.
3. **SPIR-V** for simple compute programs (a structurizer for the control
   flow; an emitter, `rspirv` or a small hand-written writer).
4. **Graphics stages** and textures.
5. **HMMA**: a subgroup path, VK_KHR_cooperative_matrix, and an exact tensor-core model.
6. **Task and mesh programs** (VK_EXT_mesh_shader), with the stage buffer.

**Textures.** A texture whose handle is a constant-bank word becomes a
combined image sampler, one per handle word, view type and depth
comparison, reported as a descriptor naming that word; the runtime binds
the texture and sampler the word names. Bindings follow the uniform
buffers. A bindless form (0xf60, 0xf63, 0xf66, 0xf6f: the handle in the
uniform register at bits 40-45) binds the same way when that register
only ever holds one constant-bank word (every write a ULDC of it); a
handle computed at run time indexes the texture pool instead: set 1, an
unsized array of sampled images per view type (bindings 1-7) and one of
samplers (binding 0), by the handle's low 20 bits and high 12, with
non-uniform indexing where the handle can differ across the warp (a
register; a uniform register's handle is the same for all lanes, so its
accesses are plain); `Translated::texture_pool_bindings` names the
bindings a program reads. A texture index at or past the pool's capacity
(the specialization constant `SpecMeaning::TexturePoolCapacity`, id 31,
by default 2^20, every index a handle carries) reads entry 0 and gives
zeros, as an unwritten entry does, so the arrays are never indexed past
their size. The samplers' 12-bit index needs 4096 entries. A 2D, 2D
array or 3D pool texture may be integer: bit 0 of its word in the
flags buffer (binding 14, one u32 per texture index) says so at run
time, and the read (fetch, sample or gather, not a depth comparison or
a per-tap gather) then goes through its uint view (bindings 11-13).

The runtime also prepares descriptors for handles a shader reads from
uniform inputs. It analyzes a straight-line prefix, follows the integer
address calculation, and reads global words from the stage's bound
storage buffers. Invocation-dependent values and unsupported control
flow leave descriptor preparation to the explicit texture bindings.
For compute shaders with provable global write bounds, it waits only
for submissions that can modify those handle bytes. The active page
table must map both ranges to verified shared file offsets, so aliases
of the same guest memory are ordered together. The runtime waits for all
earlier page-table writes when it cannot establish those bounds or
verify the memory mapping.

Texel buffers and storage images through the pool (bindings 8-10) are
not used yet: the decoder knows no buffer textures or bindless surfaces. TEX.B (0x361) has the handle among its values,
after the coordinates (all coordinates in Ra unless packed, bit 60, with
four values or fewer), and always reads the pool. Programs without derivatives sample at an explicit level (a
bias over level zero is that level). Vulkan takes only constant texel
offsets for a sample, so a sample adds the offsets divided by the
level's size to its coordinates; a fetch adds them to its integer
coordinates, and a gather passes them on.

**Graphics programs.** A graphics program is a 128-byte header (the
first 0x50 bytes the shader program header, SPH: its type at bits 0-4,
the stage at 10-13) and the code. ALD, AST and IPA address the attribute
space: 0x6c point size, 0x70-0x7c position (the fragment coordinate in a
fragment program, scaled back to the guest's resolution by the push
constants' inverse resolution scale), 0x80 + 16n generic vector n,
0x2f8 the instance id (without the draw's base instance) and 0x2fc the
vertex id (with the base vertex, GL's gl_VertexID, as NAK and yuzu read
the hardware's),
0x3fc front facing (all ones or zero); writes to 0x5c (a per-primitive
hint) are dropped.
Generic vectors between stages are `vec4`s at location n; a fragment
input's interpolation comes from the SPH's input map (two bits per
component: constant, perspective, screen-linear), centroid from IPA. A
vector whose used components the map interpolates in more than one way
is declared as one scalar input per component (Location and Component),
each with its own interpolation. IPA hands a perspective input (or one
the map leaves unused) over as the hardware does, multiplied by 1/w
(Vulkan's FragCoord.w): the hardware interpolates attr/w and the program
divides by a[0x7c] itself (IPA a[0x7c], MUFU.RCP, FMUL), as NAK on SM70+
and yuzu read it; without it every perspective attribute of a 3D draw
came out multiplied by w. The position output (vertex and mesh programs)
is decorated Invariant, and every guest FMUL and FADD is NoContraction
(FFMA fused): the same guest position math in two programs, a depth
prepass and its lit pass, gives the same depth, as on the console.
A compute program's constant bank 0 starts with the dispatch's workgroup
counts (x, y, z at bytes 0, 4 and 8), which the runtime writes; each
stage's storage buffer table follows at its own base (see task and mesh
programs below).
Vertex inputs are fetched by the program from its vertex buffers through
the page table, by the draw's fetch table (`VertexFetch` at push constant
80, one `VertexAttribute` per location: address, stride, divisor, format
and size), so translations do not depend on attribute formats: a helper
function decodes any format at run time (8-, 16- and 32-bit components,
10/10/10/2 and 11/11/10 float; normalized, integer, float and scaled;
BGRA order), each word through its own page lookup and reading zero past
the stream's size, and the program's prologue fetches each location it
reads once. A
fragment program leaves its outputs in R0.. at exit: four registers per
render target the SPH enables (four component bits each at bits
576-607), then a register for the sample mask (bit 608) and the depth
(bit 609). With `Options::dual_source_blend` (translated through
`translate_with_options`, for a pipeline whose render target 0 blends with
a SRC1 factor) colour output 1 is target 0's second source: the output at
Location 0, Index 1, as the hardware takes it (Mesa's NAK stores
dual-source index 1 of location 0 in colour 1's registers; yuzu declares
colour 1 so), with no Location 1 output and `frag_colors` bit 1 clear; a
program that writes no colour 1 gives zeros there (what the hardware reads
then is not documented). KILL demotes the invocation to a helper. A graphics program's local memory size is the SPH's ShaderLocalMemoryLowSize (common word 1, bits 0-23); a nonzero high size (common word 2, bits 32 and up of the size) is refused. `stores` has bit
(address / 4) set for every attribute word written.

**Texture size queries.** TXQ's dimension query gives textureSize's
components first (width, height, then an array's layers, a 3D texture's
depth or a cube array's cube count; a 1D array's layers second), 1 where
the texture has none, and the level count in component 3 (NAK's
build_txq_size and build_txq_levels). The instruction names no view type,
so a bound handle is queried through the view the program's other texture
instructions on the same handle use (the same constant-bank word, or a
uniform register holding only that word), sharing their descriptor; a
handle no other instruction uses, or used with different dimensions, is
queried through a 2D array view. Runtime contract for that fallback: the
descriptor says 2D array (`texture_type` 3), and the runtime binds the
handle's texture as a 2D array view of all its layers: a 2D texture as one
layer, an array as itself, a 3D texture as its depth slices (which needs
the image created 2D_ARRAY_COMPATIBLE; that view holds one level, so the
level count reads 1), a cube as its six faces per cube (which gives 6 or 6n
where the hardware gives 1 or n). A bindless TXQ.B is queried as 2D (its
pool entry's view type is not known). The survey example counts the two
kinds over a dump.

When replaying a recorded shader on the CPU, the simulator selects a cube
face and projects the three-component sample direction onto it. Six image
layers make one cube. The simulator projects gradients before choosing a mip
and takes linear filtering taps across face edges. At a three-face corner
it picks one incident face consistently. These rules apply to offline
reflection comparisons. The live renderer uses the GPU's cube sampler.

**Storage images.** A formatted image access (SULD.P, SUST.P) leaves the
SPIR-V image format unspecified. When the runtime resolves a storage image
view, the compute translation declares one image with the view's numeric
type (float, signed integer, or unsigned integer). Without a resolved view,
the translation declares float and unsigned views at one binding and a
boolean specialization constant (`SpecMeaning::IntegerFormat(binding)`, IDs
from 32) selects the view. SURED reduces into a texel
through a descriptor and binding of its own (even for a handle SULD or
SUST also uses), an R32ui image declared R32_UINT in the descriptor's
format bits (flags 8-11 = 5): Vulkan's image atomics require a format,
and the runtime views a 4-byte-texel image as R32_UINT for it. The operation numbering is inferred from a Maxwell lowering,
not measured.

**Task and mesh programs.** NVN binds a task program in the vertex slot
and a mesh program in the vertex or tessellation evaluation slot; the
runtime says which (`Parameters::stage_slot`) and passes the mesh
registers (`Parameters::mesh`), from which come the workgroup size (at
most 32 threads: the hardware runs one warp), the output limits (at most
256 vertices and primitives), the topology and the task payload's size
(the larger of the line counts in SET_MESH_INIT_SHADER bits 12-20 and
22-30, times 128 bytes). The field widths are Lichii's decoding.

Each stage reads its storage buffer table (16 bytes a slot: address, size)
from constant bank 0 at its own base, which the runtime fills: vertex
0x110, tessellation control 0x210, evaluation 0x310, geometry 0x410,
fragment 0x510, task 0x670, mesh 0x770 (measured over every cached
program by header type; a mesh table at 0x310 left mesh programs a null
pointer and an early EXIT).

The programs talk through the internal stage buffer, which ISBERD and
ISBEWR address by byte, laid out as Mesa's NAK lays it out. A task
program's output attributes become the task payload (the mesh workgroup
count at byte 4, then the counts per dimension and the payload proper);
its function returns, a barrier follows, and `OpEmitMeshTasksEXT` emits
that many mesh workgroups in x. A program's input attributes give its
workgroup index at byte 0; a mesh program after a task program reads the
payload at the other bytes, and one without a task program reads the
draw's workgroup counts at bytes 4-16. A mesh program's output attributes
are a workgroup array: per-vertex lines, then per-primitive lines, in
groups of 32 elements, one 128-byte line per output word its header's
output map lists (the primitive header, a pass-through geometry
program's, lists the per-primitive ones). Its map holds the primitive
count at byte 3 and the vertex indices as bytes from byte 4; a map write
at byte 3 (of any size, also through a register address) sets the count,
and a 16- or 32-bit write elsewhere sets two or four index bytes, low
byte first. A mesh program can also read back an individual index byte
from its output map using the register address plus an immediate offset
of four or more. At the end, after a barrier, the program sets its outputs (all its
`max_vertices` vertices, the written primitive count capped at
`max_primitives`) and copies the lines to the position, point size (for
points) and generic vector arrays and to the per-primitive id, layer and
viewport index, and the indices to the primitive index built-in.
Per-primitive generic vectors are refused, as the fragment program would
have to declare them per-primitive; so are 16-bit stage buffer accesses
and outputs past the generic vectors. The `.SKEW` bit is ignored (NAK
computes linear addresses with it set). The simulator runs task and mesh
programs (their function inlined; a mesh program's outputs shared by the
workgroup) and reports the mesh output counts, indices and positions or
the emitted task groups.

**Matrix multiply.** The cooperative path needs 32-lane compute subgroups,
half arithmetic and non-saturating 16×16×16 matrix products with both half
and 32-bit accumulators. A shader using this path declares the
[Vulkan memory model](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_vulkan_memory_model.html)
as required by [SPV_KHR_cooperative_matrix](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_cooperative_matrix.html).
The device must support Device scope too, since a guest program can issue
atomics or barriers in the same shader. The addressing model still depends
on the use of physical pointers. Programs without cooperative matrix
instructions keep their existing memory model.

When the device lacks the required features, or with
`ECHORA_HMMA=subgroup`, each lane gathers its A
row from its own quad and its B columns from the quads of lanes 8t and
8t + 4. Half products are exact in 32-bit floats and are summed in k
order with 32-bit round-to-nearest; a half result is rounded once at the
end. Published measurements of NVIDIA's tensor cores (Fasi, Higham,
Mikaitis and Pranesh, 2021) show an internal summation that aligns and
truncates, so the last bits of a long sum can differ from the hardware.
With cooperative matrices (`MatrixPath::Cooperative`,
VK_KHR_cooperative_matrix at 16x16x16 and subgroup scope), HMMA
instead writes the lanes' fragments to per-warp workgroup scratch in the
PTX layout (B's upper eight columns zero; for HMMA.1688 A's columns 8-15
and B's rows 8-15 zero too, which leaves the 16x8x8 product exactly),
multiplies with
OpCooperativeMatrixMulAddKHR (a half or 32-bit accumulator) and reads D
back; the device's matrix units then decide the summation's rounding.
Two HMMAs in a row (both HMMA.16816 or both HMMA.1688) that share A and the accumulator type (both
unguarded, in one block, the second reading nothing the first writes)
run as one multiply: the second's B and C fill columns 8-15 and its D is
read from there, halving the multiplies and the scratch traffic.
Scratch addresses are a per-lane base (computed once where it reaches)
plus a constant. `MatrixPath::Cooperative32` (`MatrixMode::Cooperative32`,
the default where the device has cooperative matrices; ECHORA_HMMA=coop16
stages halves instead) stores each fragment register
whole: a register's two halves are adjacent in A's rows and B's columns,
so A goes row-major and B column-major into a word scratch, 8 words a
line, and the half matrices are loaded through word pointers (the stride
counts the pointer's elements, as Mesa's lowering reads the extension); a
half C and D go as A does. A simulator test checks it gives the same D
bits as `Cooperative`, and the movie's pictures came out identical on the
GPU.

When all live C fragments read the zero register, the packed path
constructs a cooperative matrix constant from one positive zero of the
accumulator type. This avoids staging C in scratch, waiting before
overwriting the previous D and loading C back. The barrier after staging
A and B still separates the previous D reads from the next D write.
A pair with just one zero fragment keeps the normal staging path.
The simulator expands the constant to every matrix element and compares
all lanes against explicit zero registers at both precisions.

CPU replays with workgroup memory advance lanes one instruction per round
between collectives. On 6,400 samples from a captured 1440p forest resolve,
this reduced mean absolute RGB error against the Radeon outputs from
7.89 to 0.17 display levels with stock sharpening and from 7.42 to 0.14
with sharpening disabled, on an 8-bit scale. This affects offline replay.

With `MatrixPath::Exact` (`Parameters::matrix_mode` `MatrixMode::Exact`)
the subgroup path sums like the A100's tensor cores as published (Fasi,
Higham, Mikaitis and Pranesh, 2021; Khattak and Mikaitis, 2025): each
block of eight k adds its products and the accumulator in one step, every
addend aligned to the largest exponent and truncated to 24 bits below its
leading bit, the exact sum normalised once by truncation (a half result's
last block rounded to the nearest half instead, through a round-to-odd
32-bit value). It is done in integers from the addends' bits, in one
loop per multiply over its outputs and blocks (operands picked from the
shuffled registers), so the long block sum is written once per HMMA (a
program of about 1,900 HMMAs was some 24 million words unrolled). The
papers do not settle the sign-magnitude truncation, the chaining of the
two blocks of HMMA.16816 through a 32-bit value, the results past the
32-bit range (the largest finite value) and below it (truncated
subnormals), or blocks with an infinity or NaN (their plain sum); these
are inferred, and none of it has been compared with hardware results. On the subgroup path such a pair shares A's
shuffles, and each product is summed with a fused multiply-add: a product
of two halves is exact in 32 bits, so it rounds exactly as the add after
a multiply would.

**Dispatch loop reconvergence.** A program the structurizer cannot
handle runs as one loop over a switch on the next block; each time round
the subgroup runs the lowest pending block among its invocations
(lowest-PC first), so they reconverge at joins as a warp's threads do
before barriers and warp-wide operations.

**Loop tracing.** With the environment variable ECHORA_LOOP_TRACE set at
translation (debugging only: the translation then depends on the
environment), each structured loop counts, by atomics on a buffer at the
device address the specialization constants `LoopTraceLow` and
`LoopTraceHigh` (ids 29 and 30) give, its iterations, the most of one
invocation, the times the loop budget ran out there, and its header's
byte offset plus one (four words per loop, in emission order; nothing
while the address is 0).

Routine loop and vertex trace reports wait for pending GPU writes before
reading their counters. If a fence stalls or fails, the emergency loop report
uses the last completed snapshot and names its submission. It records loops
that reached 256 iterations in one invocation or hit the loop budget. A
stall before the first snapshot is reported explicitly.

**Vertex tracing.** With ECHORA_VERTEX_TRACE set at translation
(debugging only, as loop tracing), vertex and mesh programs record what
their first invocations computed in a buffer at the device address the
specialization constants `VertexTraceLow` and `VertexTraceHigh` (ids 27
and 28) give; nothing is written while the address is 0, the default.
Launch the runtime with `ECHORA_VERTEX_TRACE_PROGRAMS=<key>[,...]` to trace
only the listed hexadecimal stage keys. This overrides `ECHORA_VERTEX_TRACE`
in the runtime. With `ECHORA_VERTEX_TRACE_REPORT` set, use
`ECHORA_VERTEX_TRACE_REPORT_FROM=N` to print records starting at present N.
Each texture instruction retains its last sample across draws and presents.
The first report establishes a baseline. Later reports show how many times
the instruction ran since the previous report, or that its count is unchanged.
The buffer is 64 records of 128 u32 words (32 KiB), zeroed by the
runtime. A vertex program writes record `VertexIndex - BaseVertex` (the
index the draw read; an index of 64 or more is not traced) from the
draw's first instance (`InstanceIndex == BaseInstance`); a mesh program
writes record n from invocation n of workgroup (0, 0, 0). Record words:

| words | contents |
|---|---|
| 0 | bit 0: the invocation reached its end; bit 1 (mesh): the workgroup wrote its outputs |
| 1 | flags: bit 0 the position has a NaN component, bit 1 an infinite one, bit 8 + k texture entry k's result has a NaN word (as a float) |
| 2, 3 | vertex: VertexIndex and InstanceIndex (raw); mesh: LocalInvocationIndex and WorkgroupId.x |
| 4..8 | the position as written (x, y, z, w float bits); mesh: output vertex n's, from the stage buffer |
| 8 + 6k .. 14 + 6k | texture entry k (k < 16): the instruction's byte offset in the code (after the 128-byte program header) plus one (0: no entry), the times the invocation ran it, and the four result words of its last run (before the mask picks the written components; integer bits) |
| 108..124 | Raw handle of the last sample for each bindless texture entry |
| 124 | Bit k says entry k used a bindless handle |
| 125..128 | Fragment register watch site (instruction index shifted left eight bits, with the register in the low byte), cumulative execution count, and last raw register word |

To watch a fragment's incoming general register, launch with
`ECHORA_FRAGMENT_TRACE_PIXEL=X,Y` and `ECHORA_FRAGMENT_TRACE_REGISTER=0xacc0:r14`
alongside the stage selection and reporting options above. The byte offset
starts after the program header. The register is sampled before the selected
data instruction executes and only when its predicate passes. The report
prints the offset, register, execution count and raw hexadecimal value. An
unchanged execution count means the value is from an earlier draw.

Entries are numbered by texture instruction (TEX, TLD, TLD4, TXD, TXQ,
TMML) in the order the translation emits them, which is the same for
every invocation of a program; the offset in each entry says which
instruction it is. Writes are atomics on the invocation's own record, so
later draws with the same program overwrite earlier ones. Stores from a
vertex stage need the device feature vertexPipelineStoresAndAtomics (and
bufferDeviceAddress, as loop tracing).

**Exits and barriers.** On the hardware an exited thread stops counting
toward BAR.SYNC and the others synchronise; in SPIR-V a barrier must sit
in uniform control flow. So in a program with BAR, an exit whose other
arm goes on (`@P EXIT` then more code) sets a per-invocation `exited`
flag instead of returning, and the program goes on at the same level:
every run of instructions between barriers is skipped by an exited
invocation, the barriers are not, so every invocation that has not
returned reaches each one. A subgroup whose invocations have all exited
returns at once (a subgroup vote), and an exited invocation leaves any
loop at its next iteration, so stale state cannot keep it looping. An
exited invocation's later stores and shuffles do not happen; a shuffle
that reads one gets whatever it last held (the hardware's value there is
undefined too). Exits anywhere else return as before.

**Simulator.** `echora_shader::sim` (the `sim` feature; the tests use it
too) runs every invocation of a workgroup of a translated compute
program on the CPU: invocations run one at a time to each barrier or
subgroup operation, which completes when every running invocation of its
scope is there; shared memory is the workgroup's, global memory the
dumped device memory reached through the program's own page table. It
reports runaway loops, barriers reached at different places (a
deadlock) or after other invocations returned, reads and writes outside
the dumped memory (faults), indices past an array, shuffles from lanes
not running there, and uses of what SPIR-V leaves undefined. The
`simulate` example runs it on a dump directory (its documentation gives
the format). Several workgroups run in sequence over one memory image
(a valid schedule; last-workgroup patterns complete). `watch=` lists every
store and atomic into a guest or device range; each invocation's guest
EXIT is reported (the translation marks each EXIT taken with an OpLine,
file "guest", line its byte offset); and `--registers=` prints chosen
invocations' registers as they ended (the translation names its register
variables R0.., P0.., UR0.., UP0..). Bound textures and images come from dumped level-0 texels:
fetches and storage reads and writes are exact, samples are nearest at
level 0 (enough for control flow), gathers take the four texels around
the point; texture pool entries come from `Inputs::image_arrays` (by
set, binding and element) and the pool's flags buffer from the buffer
inputs (a runtime array is as long as its bytes). Depth comparisons
(samples and gathers) test the reference against component 0 by the
sampler's compare op (`Sampler::compare`, else `Inputs::compare_op`).
Levels past 0 come from
`Inputs::mips`: an explicit level, a fetch's level, or the level TXD's
gradients give picks the nearest one, and queries report the chain. A
fragment program runs as a 2x2 quad when `Inputs::quad` gives four
pixels (their FragCoord, attributes and whether each is a helper): one
subgroup, whose derivatives (DPdx, DPdy, Fwidth; fine from a lane's row
or column neighbour, coarse from lanes 0-2) and implicit levels (log2 of
the coordinates' coarse derivatives in level-0 texels, plus a bias; LOD
queries too) come from each other; a helper (or a demoted invocation)
runs on but its buffer, memory and image writes are dropped. Without a
quad an implicit level is 0. Each sample takes its sampler's state: a
sampled image carries its sampler's handle, so a texture pool sample
reads `Inputs::sampler_arrays` by the sampler array element its handle
names, and a combined image sampler (or a sampler variable) reads
`Inputs::samplers` by its set and binding; others take
`Inputs::sampler`. A sample's λ (the quad's, with the shader's bias; an
explicit Lod; the gradients') gets the sampler's LOD bias and is then
clamped to its minimum and maximum LOD, as Vulkan computes it; λ ≤ 0
(or no λ: level 0) magnifies, by the mag filter, λ > 0 minifies, by the
min filter. A state gives each filter (bilinear texels, components as
floats, or the nearest), linearly blended levels (trilinear) or the
nearest, each axis's VkSamplerAddressMode (repeat, mirrored repeat,
clamp to the edge, clamp to the border, mirror clamp to the edge; an
array's layer is clamped), the border texel and the compare op; the
default is the nearest texel of the nearest level, clamped to the edge,
without bias or clamps. A depth comparison by a bilinear filter weights
its four texels' results bilinearly (PCF), a gather takes them apart; it
reads level 0. Anisotropy is only recorded (`max_anisotropy`, with a
note): samples stay isotropic. Reference tests check the opcodes the game uses
most against models written apart from the translator: TEX's mask order,
second destination and packed halves; TEX.B's pool entry, integer view
and capacity; TXQ; divergent BRA loops against a per-invocation model;
HADD2, HMUL2 and HFMA2 (swizzles, modifiers, saturation, a single
rounding) against halves rounded by search rather than by conversion.

**Exactness.** Float multiplies and adds are marked NoContraction, as
the hardware rounds each one. Directed rounding (`.RM`, `.RP`, `.RZ`) is
exact: the nearest result's error is computed without rounding (two-sum
for an add, a fused multiply-add for a product) and the result steps one
ulp where its sign says the exact value lies. Lane ids, lane masks and the
warp operations assume 32-lane subgroups, which the runtime requests
(VK_EXT_subgroup_size_control) for every translated program.

**Device requirements.** `translate_with_requirements` also returns what
the program needs of the device beyond core Vulkan 1.3
(`requirements::Requirement`: the `VkPhysicalDevice*Features` member, or
the `subgroupSupportedOperations` bit, what needs it, and the guest
instruction first needing it, by byte offset from the program's start).
Each SPIR-V capability the translation declares is recorded with the
instruction being translated then (MinLod: shaderResourceMinLod; Float64:
shaderFloat64; SampledCubeArray: imageCubeArray; the typeless storage
image capabilities; DemoteToHelperInvocation; DrawParameters; the
subgroup operations; ...), as is the first buffer or image store or
atomic (vertexPipelineStoresAndAtomics, fragmentStoresAndAtomics), and
`Options::dual_source_blend` needs dualSrcBlend. `requirements::missing`
turns the first feature a device lacks into a refusal naming it, so the
runtime can refuse such a program before pipeline creation instead of
failing validation (it does not use this yet); the survey example totals the requirements over a
dump.

**Denormals.** The hardware keeps 32-bit denormals in float operations
without `.FTZ` (bit 80) and flushes operands and results to a zero of their
sign with it. Hosts that declare no float-controls mode flush 32-bit
denormals: RADV (ACO starts with `denorm32` flushed) and NVK (NAK's
"default FTZ on fp32"); the proprietary NVIDIA driver documents nothing.
The translation declares no mode, so the 99.98% of the game's FADD, FMUL
and FFMA that carry `.FTZ` (42.8M of 42.8M + 9,201, in 1,409 of 6,215
programs) are exact on those hosts. With `Layout::float64` (the device runs
64-bit floats) the others keep denormals: each is computed in 32 bits as
before, and where an operand is a denormal (tested on its bits) or the
result is below the smallest normal (or zero) again exactly through f64:
denormal operands from their bits (mantissa times 2^-149), FMUL exact in
f64, FADD rounded in f64 then to 32 bits (innocuous double rounding: 53 >=
2 x 24 + 2), FFMA as the exact product plus c rounded to odd in f64 (by the
two-sum's error) then to 32 bits (Boldo and Melquiond), the result below
the smallest normal rounded to the 2^-149 grid with integers and `.SAT`
applied to the bits, so no 32-bit float operation meets a denormal. FMUL
with a scale, `.DNZ` and directed rounding stay as before. Each such
instruction adds about 70 (FADD, FMUL) or 110 (FFMA) SPIR-V instructions,
of which only the 32-bit operation and about 20 integer tests run without
denormals. The runtime does not turn the flag on yet. The simulator models a flushing host with
`Inputs::flush_denormals32` and runs 64-bit floats.

**`.DNZ` multiplies.** FMUL and FFMA with `.DNZ` (NAK's `fmulz`/`ffmaz`)
give +0 (FFMA: `+0 + c`) when a factor is zero, whatever the other (Inf,
NaN). Without a rounding mode or an FMUL scale they are written in the
shapes Mesa's `nir_opt_algebraic` turns into its `fmulz` and `ffmaz` (RADV:
`has_fmulz` always, `has_ffmaz_no_denorms` from GFX10.3; AMD's
`v_mul_legacy_f32`/`v_fma_legacy_f32`): FMUL as
`NMin(|a|, |b|) == 0 ? +0 : a * b`, FFMA as
`Fma(b == 0 ? 0 : a, a == 0 ? 0 : b, c + 0)` (`c + 0` is `c` but for -0, so
a zero factor gives `+0 + c` exactly; the other operands and the fused sum
are unchanged). Without `.FTZ` both are exact as IEEE arithmetic. With
`.FTZ` a subnormal factor must count as zero, which the `== 0` tests give
only where 32-bit denormals are flushed: they are used only with
`Options::denorm_flush_32` (the runtime sets it from the device's
shaderDenormFlushToZeroFloat32, with denormBehaviorIndependence
32_BIT_ONLY or ALL; RADV reports both), and the module then declares
`OpExecutionMode DenormFlushToZero 32` (capability DenormFlushToZero; core
in SPIR-V 1.4), so it is exact on any such driver rather than through
RADV's default. Without the option, or in a program with a non-`.FTZ`
operation that keeps denormals through f64 (`Options::float64`), `.FTZ`
`.DNZ` multiplies keep the explicit `|x| < smallest normal` select. The
declaration also flushes the program's rare non-`.FTZ` 32-bit operations
(0.02% of the game's), which RADV and NVK already flush by default. Those
with a rounding mode or a scale keep a select on the result. The simulator
flushes 32-bit denormals in a module that declares it.
`Needs::dnz` counts them (the survey example totals them; `SURVEY_KEYS`
prints them per program). That the patterns fire is read from Mesa's source
(the FMUL shape needs no fast-math flag; the FFMA one needs `nsz`, which
SPIR-V without `SignedZeroInfNanPreserve` gives), not measured on a device.
GLSL.std.450 `Fma` itself is NIR's `ffma_weak`: fused where the GPU has no
MAD32 (GFX10.3 and later, RDNA2 such as the Steam Deck), split into a
multiply and an add on older AMD GPUs or with RADV's `split_fma`
workaround; `OpFmaKHR` (VK_KHR_shader_fma, which RADV exposes) would be
fused everywhere.

**Page lookups.** A global access looks its page up in the page table
(bounds, a 64-bit entry load, the mapped test). The last page looked up
through each base (a uniform register, else the general register the
address starts from) and its device base are kept in function variables:
an access whose page is that page reuses them, compared at run time, so
the reuse is exact for any address and the key only decides which accesses
share a cache. Only accesses whose base serves at least two global
accesses in their block (each counted twice in a block that loops to its
own start) use it: for a lone access the cache's load, compare, select and
store cost more than the lookup it might save (measured in game: one
draw's fragment and vertex programs 8% slower with the cache on every
access).

**Emission quality.** The driver's optimiser (NIR, ACO) does best on
plain structured code, so the output aims for that:

- structured control flow: real if/else, loops and merges, built after
  Ramsey's "Beyond Relooper" over the dominator tree (exits to outer
  constructs pass a target through each merge); the block dispatcher (a
  switch inside one loop) is kept for irreducible graphs and computed
  branches (BRX, RET). A compute program's small leaf routines are copied
  into each call site first, so their RET becomes a branch: whether RET
  reads a copy of the caller's link or the register the caller set
  shortly before CALL, for one routine or several, with unreachable copies
  of a routine left out. On the saved forest route this took a
  5,211-instruction compute program from 3.0 to 0.08 ms of GPU time per
  frame;
- native subgroup operations for SHFL, VOTE and friends; a butterfly
  SHFL by a constant lane across the whole warp is SPIR-V's XOR shuffle,
  which RADV performs as a lane swizzle instead of an LDS permute;
- fp16 types where the source works on halves;
- PhysicalStorageBuffer pointers through the page table;
- cooperative matrices for HMMA, with a subgroup fallback;
- specialization constants for run-time settings;
- few loads: a register's, predicate's or uniform register's value is
  loaded once and reused while the blocks that follow are dominated by
  where it was loaded or stored: through predicated bodies, branch arms
  and the selections the translator makes itself, but not into a loop
  or block construct, which a later pass may enter with another value.
  A texture pool handle's index, sampler, float view and integer flag
  are reused in the same way across samples through that handle.

The emitter uses a hash table for values it can reuse. It checks each
value's defining block before reuse. Traversing the table only changes
block ownership when passing values into a dominated block. Emission
order is independent of table order.

To measure translation on a local dump from `echora shaders --dump`, run

```sh
SURVEY_TIME=1 cargo run --release -p echora-shader --example survey -- DIR
```

This sums the time in `translate_with_needs` across all readable stages,
including refusals. To compare outputs across builds, also set
`SURVEY_KEYS='*'` and `SURVEY_SPV_DIR` to a different empty directory for
each run. Compare the directories with `diff -qr` and check the translated
and unread counts. Keep the dump and generated modules local.

An optional spirv-opt pass (its performance recipe) is planned, to be
measured against the unoptimised output before it becomes a default.

**Verification.** Unit tests per form (words built from known fields,
decoded and compared); on the user's machine, nvdisasm (CUDA toolkit) as a
decode oracle, and a differential translation of the dumped game
stages against a plugin translator (`shader-check --compare`; spirv-val, a driver compile, and where the two
differ, finding out which is right). No game data is in the repository.

## Decoded so far

Field layout: bits 0-8 the operation, 9-11 the operand form, 12-15 the
guard predicate (15 negates; 7 is PT), 16-23 the destination (255 RZ),
24-31 the first source. The form places the wide operand: forms 4, 5 and 6
put an immediate (bits 32-63), a constant (bank 54-58, byte offset 38-53)
or a uniform register (32-37, with bit 91) in the second source; forms 2, 3 and 7 in the
third; register sources sit in 64-71, or the second in 32-39 in form 1. A
constant form with bit 91 takes its buffer from a uniform register (32-37)
instead of a bank. Banks 18 and up are never bound and read zero (fullscreen
programs read bank 24). The layouts were cross-checked against NAK's encoder.

| Operation | Opcodes (bits 0-11) | Notes |
|---|---|---|
| MOV | 0x202, 0x802, 0xa02, 0xc02 | register, immediate, constant, uniform; quad-lane write mask 72-75 (lane n of each quad written when bit n is set, 0xf in ordinary code; UMOV has none) |
| IADD3 | 0x010 in forms 1-7 | carry outputs 81-86, inputs 87-90 and 77-80 |
| IMAD | 0x024 in forms 1-7 | low word |
| LOP3.LUT | 0x012 in forms 1-7 | table 72-79, `.PAND` 80, predicate output 81-83 |
| FFMA, FMUL, FADD | 0x023, 0x020, 0x021 | saturate 77, rounding 78-79, FTZ 80; FFMA and FMUL `.FMZ` 76; FMUL scale 84-86 (1-3 divide by 8, 4, 2; 4 none; 5-7 multiply by 2, 4, 8) |
| FSETP, ISETP | 0x00b, 0x00c in forms 1, 4, 5, 6 | compare 76-79/76-78, outputs 81 and 84, accumulator 87-90, combine 74-75, ISETP signed 73 and `.EX` 72 |
| S2R | 0x919 | special register 72-79 |
| BRA | 0x947 | 50-bit byte offset 32-81 (low two bits the convergence mode), condition 87-90 |
| EXIT | 0x94d | condition 87-90, combined with the instruction guard |
| NOP | 0x918 | |
| BRX, BRXU | 0x949, 0x958 | to the byte offset from the code's start in register 24 (BRXU: a uniform register); blocks start after every unconditional transfer, and the dispatcher selects blocks by their first instruction's index |
| CALL, RET | 0x944, 0x950 | CALL.REL to its 50-bit offset at 32-81 (the return address put in a register by a MOV before it); RET.REL to the byte offset (from the code's start) in register 24, like BRX. A program ends at an unconditional EXIT or RET that no earlier branch or call reaches past |
| FSWZADD | 0x822 | a 24, b 64, pattern 32-39: quad lane n (0 upper left, 1 upper right, 2 lower left, 3 lower right) at bits 6 - 2n gives 0 a + b, 1 a - b, 2 b - a, 3 b. The lane order is NAK's SM70 encoding and Mesa codegen's on GM107 and GV100 (NAK's SM50 encoder and yuzu put lane n at bits 2n, which only differs for codes 0 and 3); the codes are codegen's QOP_ADD, QOP_SUB, QOP_SUBR and QOP_MOV2, its GV100 emitter swapping 1 and 2 against SM50, as its fine derivatives (0x66, 0x5a) and manual TXD (ADD and MOV2: 0xcc, 0xf0) use them |
| IADD3 carries | 0x010 | `.X` 74: negation is inversion and the carries at 87-90, 77-80 add in |
| IMAD.WIDE, IMAD.HI | 0x025, 0x027 in forms 1-7 | signed 73; C a register pair; carry out 81-83 |
| IABS | 0x013 | the source in the second slot |
| HADD2, HMUL2, HFMA2, HMNMX2 | 0x030 (forms 1-3), 0x032 (1, 4, 5), 0x031 (1-5), 0x040 (1, 4) | half pairs on SPIR-V's 16-bit floats; A at 24 (swizzle 74-75, abs 73, neg 72), B at 32 (swizzle 60-61, abs 62, neg 63) or 64 (81-82, 83, 84) in forms 2 and 3, or wide; swizzle 0 the pair, 1 a float in both, 2 the low half, 3 the high; saturate 77; HFMA2 `.RELU` (79) clamps each lane, where the predicate at 87-90 holds, negative to +0 and NaN to 0x7fff; HMNMX2's minimum predicate 87-90; HADD2's second source in the third slot in forms 2 and 3; HADD2.F32 (78) adds the lane-0 halves as one float; `.FTZ` (80, HADD2, HMUL2, HFMA2) flushes subnormal inputs and results to zeros of their sign; `.BF16_V2` (85) is refused |
| HSETP2 | 0x034 (forms 1, 2) | P (81-83) lane 0's comparison, Q (84-86) lane 1's, each combined (69-70) with the accumulator (87-90); compare 76-79; not `.H_AND` (71) |
| UFLO, UBREV, UPOPC | 0x0bd, 0x0be, 0x0bf | uniform forms of FLO, BREV, POPC |
| F2FP.PACK_AB | 0x03e (forms 1, 5) | b's half low, a's high, or with MERGE_C (78) register 64's low half high; rounding 79-80 (nearest even, down, up, toward zero: the nearest half stepped back where it went past the value, so an overflow toward zero gives the largest finite half); other modifiers (81-90) refused |
| POPC, FLO, BREV | 0x109, 0x100, 0x101 | invert 63 (form 1); FLO signed 73, shift amount 74 |
| SHFL | 0x389, 0x589, 0x989, 0xf89 | lane register 32 or immediate 53-57, clamp and segment mask register 64 or immediate 40-52, mode 58-59, in-range predicate 81-83 |
| REDUX | 0x3c4 | uniform destination 16-21, register 24, operation 78-80 (AND, OR, XOR, SUM, MIN, MAX), signed 73 |
| VOTEU | 0x886 | as VOTE, into a uniform register and uniform predicate |
| BREAK, WARPSYNC | 0x942, 0x948 | no effect per invocation |
| VOTE | 0x806 | mode 72-73 (ALL, ANY, EQ), condition 87-90, vote predicate 81-83, ballot in the destination |
| P2R, R2P, UP2UR | 0x803, 0x804, 0x883 | immediate mask 32-63 (P0-P6), byte 76-77; UP2UR is P2R of the uniform predicates into a uniform register |
| LEA | 0x011 in forms 1-7 | shift 75-79, `.HI` 80, negate shifted 72, `.X` 74, carry out 81, in 87-90 |
| SHF | 0x019 in forms 1-7 | type 73-74 (S64, U64, S32, U32), wrap 75, right 76, high word 80 |
| PRMT, SGXT | 0x016, 0x01a | PRMT mode 72-74 (0 indexed; 1-6 f4e, b4e, rc8, ecl, ecr, rc16 by the selector's low two bits, as PTX's prmt); SGXT signed 73, wrap 75 |
| SEL, FSEL | 0x007, 0x008 | condition 87-90 |
| FMNMX, IMNMX | 0x009, 0x017 | minimum when the predicate at 87-90 holds; IMNMX signed 73 |
| MUFU | 0x108 | function 74-79; .F16 73 (register source, lane 60-61; the 32-bit result rounded toward zero to a half in the low 16 bits, as NAK's hardware test finds); SIN and COS take turns, reduced exactly to [-0.5, 0.5] before 2 pi scales them (GLSL's precision holds in [-pi, pi]); IEEE's limits where GLSL.std.450 and OpFDiv leave the result undefined: RCP(±0) = ±Inf, RCP of |x| > 2^126 (±Inf too) = ±0, RSQ(±0) = ±Inf, RSQ(+Inf) = +0, SQRT(±0) = ±0, LG2(±0) = -Inf, LG2(+Inf) = +Inf, RSQ, SQRT and LG2 of a negative NaN, TANH of |x| >= 10 = ±1, any NaN NaN. The simulator marks results Vulkan leaves undefined (`Report::undefined`) |
| F2I, I2F, I2FP, FRND | 0x105, 0x106, 0x045, 0x107 | sizes 75-76 and 84-85 (log2 bytes), rounding 78-79, F2I signed 72, I2F 74 |
| F2IP | 0x243 | `.U8.F32` with the third source RZ and bit 74 set (other mode bits refused); b and a rounded by 78-79, saturated to 0-255 with NaN to 0, packed as b in bits 0-7 and a in 8-15. The saturation and NaN results are inferred from F2I, not measured |
| FSET.BF | 0x00a | as FSETP, with 1.0 or 0.0 in a register |
| PLOP3 | 0x81c | inputs 87-90, 77-80, 68-71 (the third a uniform predicate with bit 67, as NAK encodes it); tables 64-66 with 72-76, and 16-23 |
| CS2R | 0x805 | special register 72-79 (255 SRZ), pair 80 |
| S2R specials | | 0x13 THREAD_KILL (helper or demoted: 1, else 0), 0x84 VARIABLE_RATE (X rate in bits 8-15, Y in 16-23; always 1x1 here), 0 lane id, 0x21-0x23 thread id, 0x25-0x27 workgroup id, 0x38-0x3c lane masks (EQ, LT, LE, GT, GE, mapped to SPIR-V's Subgroup{Eq,Lt,Le,Gt,Ge}Mask, which SPIR-V numbers eq, ge, gt, le, lt), 0x50-0x51 clock |
| LDC, ULDC | 0xb82, 0xab9, 0xabb (ULDC indexed by a uniform register) | index register 24, bank 54-58, offset 38-53, size 73-75, LDC mode 78-79; ULDC destination 16-21 |
| LDG, STG | 0x381, 0x981, 0x386, 0x986 | address register 24 (pair: bit 72 in 0x3xx, 90 in 0x9xx), uniform register 32 (loads) or 64 (stores) with bit 91 (pair 72), offset 40-63 signed, type 73-75, data 32; 0x981's condition at 64-66 stored as 7 - P (negate 67); memory order 77-80: .STRONG.GPU (7) and .STRONG.SYS (0xa) as Volatile accesses, so they reach memory other workgroups see; .STRONG.SM (5, what compilers emit for ordinary accesses), weak (0) and constant (4) as plain ones |
| Byte and half-word stores | STG, STS, STL types 0-3 | into the word holding them: global and shared memory clear and set the bytes with an atomic AND and OR, so neighbouring bytes written by others survive; local memory reads, merges and writes |
| LDS, STS, LDL, STL | 0x984, 0x388/0x988, 0x983, 0x387/0x987 | as global, 32-bit; shared register scale 78-79 (1, 4, 8, 16) |
| RED, ATOMG, ATOMS | 0x98e, 0x9a8/0x3a8, 0x38c/0x98c; CAS 0x3a9, 0x38d | operation 87-90 (RED 87-89), type 73-75; address as loads (ATOMG 0x9a8's pair flag at 70; RED's at 72 with a register address alone, at 90 with a uniform register, bit 91, whose own pair flag is 72); data 32, or compare 32 and data 64 for CAS |
| TXD | 0xb6c | 1D, 2D, 3D, cube and their arrays (NAK's layout): the coordinates then an array's layer (bits 0-15) from Ra, each coordinate's d/dx and d/dy in turn from Rb; results as TEX. With offsets (which share the layer's register, bits 16-31) it is refused: they move the sample by texels of the level the gradients pick, which Vulkan only takes as constant offsets |
| TEX, TLD.SCR, TLD4, TXQ, TMML | 0xb60, 0xb66, 0xb63, 0xb6f, 0xb69 (bindless 0xf6x) | handle word c[54-58][40-53 × 4], dimension 61-63 (1D, 2D, 3D, cube, 1D array, 2D array, -, cube array), level mode 87-89 (implicit, zero, bias, explicit, implicit with a least level .LC, biased with one .LB.LC: NAK's SM70 numbering 0-5; the least level is 8.8 fixed point in bits 16-31 of the register an array's layer takes, bits 0-15, or of its own before the coordinates, unpacked as NAK lays it out, a MinLod operand in fragment programs and the floor of the level elsewhere), TLD4 component 87-88, offsets 76 (TLD4 per-tap with 76-77 = 2: signed 6-bit x, y per tap in the bytes of two registers, one gather per tap), TXQ and TMML have no fault predicate at 81-83, TXQ's query type 62-63 must be 0 (the dimension query; NAK's encoding: 1 texture type, 2 sampler position), TMML only in fragment programs (an array's layer first, left out of the query), TXQ only the dimension query (76-89 clear), depth compare 78, half results 79, mask 72-75, second destination 64; values (array index first, coordinates, level, offsets, reference): packed (bit 60 set, NAK's SM70 scalar form) half in Ra and half in Rb up to four, else four and the rest; unpacked (bit 60 clear) the array index and coordinates in Ra and the rest in Rb, as NAK lays them out (the game's one unpacked form, a 3D TEX.LL with offsets, writes its level and offsets to Rb and nothing to Ra's fourth register) |
| TXQ.B | 0x370 | as Lichii decodes it: bit 59 alone of 59-63, nothing at 32-58, 76-89 or 91; the handle in Ra, the level in Ra+1, through the texture pool; the dimensions of a 2D view (width, height, 1, levels), as TXQ |
| SULD.P, SUST.P | 0xb97, 0xb9b | handle word c[54-58][40-53 × 4], dimension 61-63 (1D, buffer, 1D array, 2D, 2D array, 3D), component mask 72-75, coordinates from register 24, SULD destination 16, SUST data 32 |
| SURED | 0x59f | `.D.U32` (bits 64-95 other than the operation exactly `0x0010e000`), buffer or 2D; handle and coordinates as SULD, data 32, operation 87-89 (0 add, 1 min, 2 max, 5 and, 6 or, 7 xor; 3 and 4 refused); an atomic on its own R32_UINT descriptor |
| ALD, AST | 0x321, 0x322 | address 40-49, words 74-75 (plus one), index register 24, vertex register 32 (ALD) or 64 (AST), patch 76, ALD output 79; AST data 32 |
| IPA | 0x326, 0x526 (address plus the uniform register at 24: a select over the generic components the SPH uses) | address 64-71 (× 4), location 76-77 (default, centroid, offset), mode 78-79 (interpolated, constant), offset register 32 |
| KILL | 0x95b | condition 87-90 |
| LDSM | 0x83b | matrices 1 << 72-73, `.MT88` 78; address register 24, uniform register 32 with bit 91, offset 40-63; row addresses shuffled from the lanes that supply them, shared words read (halves for `.MT88`) |
| MOVM | 0x23a | `.16.MT88` only (bits 32-95 zero); the 8x8 half matrix transposed in the same lane layout: two subgroup shuffles from lanes 8(t%4) + t/8 and +4, the half picked by (t/4)%2 |
| ISBERD, ISBEWR | 0x923, 0x927 | NAK's fields: address register 24, offset 40-55 (56-73 must be clear), size 74-75, region 76-77 (0 the map, 3 attributes), `.SKEW` 78, `.O` 79; ISBERD destination 16, ISBEWR data 32. 32-bit attribute reads and writes, U8 index map reads, packed map writes and the primitive count; see Task and mesh programs |
| HMMA | 0x23c | d 16, a 24, b 32, c 64; m16n8k16 with bit 75 (else m16n8k8; 78 the k4 form, not decoded), 32-bit accumulator with bit 76 (else halves), half sources (82-83 zero); PTX fragment layout per lane, rows and columns gathered by subgroup shuffles |
| BAR.SYNC | 0xb1d | mode 77-78 (0 SYNC); a workgroup control barrier that orders uniform (buffer and physical), workgroup and image memory, as bar.sync orders all memory for the CTA |
| MEMBAR | 0x992 | scope 76-78 (0 CTA, 1 SM, 2 GPU, 3 system; .MMIO 72 and other bits but .SC 80 refused); OpMemoryBarrier over all memory at the workgroup (CTA, SM) or the device (GPU, system: Vulkan has nothing wider) |
| ERRBAR | 0x9ab | no operands; nothing (it orders no memory) |
| LDGSTS, LDGDEPBAR | 0xfae, 0x9af | as Lichii decodes it (NAK has none): 16 bytes from [R24.64 + bits 32-43] to shared [R16 + bits 48-63 × 16], or zeros where the enable predicate (87-89, negated by 90, or by 70 in the form with a cache-policy descriptor at 64-69) fails; copied at once, so LDGDEPBAR and DEPBAR wait for nothing |
| Uniform ALU | 0x082, 0x087, 0x08c, 0x090-0x092, 0x096, 0x099, 0x09a, 0x0a4, 0x0a5 in forms 1, 2, 4 (UMOV 4, 6); UPLOP3 0x89c | the per-thread operation 0x080 lower, on uniform registers (63 URZ) and uniform predicates (7 UPT), the guard included; ULDC and S2UR (0x9c3) are uniform too |
| R2UR | 0x3c2 | uniform destination 16-21, register 24; the first active invocation's value (OpGroupNonUniformBroadcastFirst), one value for the warp as on the hardware |
| ISETP.EX | 0x00c bit 72 | the low words' result at 68-71 decides when the high words are equal |
| BSSY, BSYNC, DEPBAR | 0x945, 0x941, 0x91a | no effect per invocation |
