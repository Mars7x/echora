//! A SPIR-V simulator for translated compute programs: it runs every
//! invocation of a workgroup on the CPU, over the subset of SPIR-V the
//! translator emits, and reports what would go wrong on a GPU: loops that
//! run away, barriers some invocations miss or that invocations reach at
//! different places (a deadlock), reads and writes of device memory no
//! dumped region covers (a fault), indices past an array, shuffles from
//! lanes that are not running there, and anything SPIR-V leaves undefined
//! that a program uses (a shift by the width or more, a float conversion
//! out of range). It also gives every invocation's final variables, which
//! the tests use as the registers.
//!
//! Invocations that share workgroup memory advance one instruction per
//! round. Other invocations can run through to the next collective. A
//! subgroup operation completes when every running invocation of its
//! subgroup is at it, a barrier when every running invocation of its
//! scope is. Programs with unsynchronized accesses can depend on the
//! chosen instruction order. Global memory is the dumped regions of
//! device memory, addressed through physical pointers as the program
//! computes them (its page table is in those regions too).

// The unordered comparisons are the negated ordered ones: true on NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::spirv::{
    execution, glsl,
    op::{self, DPDX, DPDY},
    storage,
};

/// Opcodes not in `op`.
const F_CONVERT: u16 = 115;
const PHI: u16 = 245;
const VECTOR_SHUFFLE: u16 = 79;
const I_ADD_CARRY: u16 = 149;
const I_SUB_BORROW: u16 = 150;
const U_MUL_EXTENDED: u16 = 151;
const S_MUL_EXTENDED: u16 = 152;

/// Decorations read here.
const DECORATION_SPEC_ID: u32 = 1;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_BUILT_IN: u32 = 11;
const DECORATION_LOCATION: u32 = 30;
const DECORATION_INDEX: u32 = 32;
/// Derivatives (OpDPdx .. OpFwidthCoarse).
const FWIDTH: u16 = 209;
const DPDX_FINE: u16 = 210;
const DPDY_FINE: u16 = 211;
const FWIDTH_FINE: u16 = 212;
const DPDX_COARSE: u16 = 213;
const DPDY_COARSE: u16 = 214;
const FWIDTH_COARSE: u16 = 215;
/// Fragment built-ins.
const BUILTIN_FRAG_COORD: u32 = 15;
const BUILTIN_HELPER_INVOCATION: u32 = 23;
/// OpCopyObject (inlined calls deliver their results with it).
const COPY_OBJECT: u16 = 83;
const DECORATION_COMPONENT: u32 = 31;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;

/// Built-ins the simulator provides.
const BUILTIN_NUM_WORKGROUPS: u32 = 24;
const BUILTIN_WORKGROUP_ID: u32 = 26;
const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const BUILTIN_LOCAL_INVOCATION_INDEX: u32 = 29;
const BUILTIN_SUBGROUP_SIZE: u32 = 36;
const BUILTIN_NUM_SUBGROUPS: u32 = 38;
const BUILTIN_SUBGROUP_ID: u32 = 40;
const BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
const BUILTIN_SUBGROUP_EQ_MASK: u32 = 4416;

/// The execution mode LocalSize.
const EXECUTION_LOCAL_SIZE: u32 = 17;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Ty {
    Void,
    Bool,
    Int {
        width: u32,
        signed: bool,
    },
    Float {
        width: u32,
    },
    Vector {
        component: u32,
        count: u32,
    },
    Array {
        element: u32,
        length: u32,
    },
    RuntimeArray {
        element: u32,
    },
    Struct {
        members: Vec<u32>,
    },
    Pointer {
        pointee: u32,
    },
    /// A cooperative matrix: its component type, rows and columns.
    Matrix {
        component: u32,
        rows: u32,
        columns: u32,
    },
    /// An image (dim 0 1D, 1 2D, 2 3D, 3 cube, 5 buffer), a sampled image
    /// of one, a sampler.
    Image {
        dim: u32,
        arrayed: bool,
    },
    SampledImage {
        image: u32,
    },
    Sampler,
    Other,
}

/// A value: one 64-bit slot per scalar (its bits), flattened.
pub type Value = Vec<u64>;

/// A pointer: slots of a variable, or bytes of device memory.
#[derive(Clone, Copy, Debug)]
enum Pointer {
    Logical {
        variable: u32,
        offset: usize,
        pointee: u32,
    },
    Physical {
        address: u64,
        pointee: u32,
    },
}

#[derive(Clone, Debug)]
struct Instruction {
    opcode: u16,
    operands: Vec<u32>,
}

/// What a workgroup runs with.
#[derive(Clone, Debug, Default)]
pub struct Inputs {
    /// The workgroup's id and the dispatch's workgroup counts.
    pub workgroup_id: [u32; 3],
    pub workgroup_count: [u32; 3],
    /// Invocations per subgroup (32 when 0).
    pub subgroup_size: u32,
    /// The push constants' bytes.
    pub push: Vec<u8>,
    /// Uniform buffers' bytes by (descriptor set, binding).
    pub uniforms: HashMap<(u32, u32), Vec<u8>>,
    /// Device memory: regions by their first address.
    pub memory: BTreeMap<u64, Vec<u8>>,
    /// Bound textures and images by (descriptor set, binding).
    pub images: HashMap<(u32, u32), Image>,
    /// Elements of image arrays (the texture pool) by (descriptor set,
    /// binding, element), sampled and queried only.
    pub image_arrays: HashMap<(u32, u32, u32), Image>,
    /// Specialization constants' values by SpecId (else their defaults).
    pub specialization: HashMap<u32, u32>,
    /// Iterations of one loop by one invocation that count as running
    /// away (1 << 16 when 0).
    pub loop_limit: u32,
    /// More built-in inputs, by BuiltIn (e.g. 15, FragCoord, as f32 bits),
    /// for every invocation: what a fragment program reads of its pixel.
    pub builtins: HashMap<u32, Vec<u64>>,
    /// Input variables' values by Location (a fragment program's
    /// interpolated attributes, as 32-bit words).
    pub locations: HashMap<u32, Vec<u64>>,
    /// A mesh program's task payload (bytes) from its task program.
    pub payload: Vec<u8>,
    /// A fragment program's 2x2 quad (top left, top right, bottom left,
    /// bottom right): four invocations, one subgroup, whose derivatives
    /// and implicit levels come from each other. Empty: one invocation as
    /// the other inputs give it.
    pub quad: Vec<QuadPixel>,
    /// Bound textures' levels past 0 (1, 2, ...), by (descriptor set,
    /// binding): explicit, gradient and fetch levels read them.
    pub mips: HashMap<(u32, u32), Vec<Image>>,
    /// The sampler state of samples whose binding `samplers` or
    /// `sampler_arrays` does not give.
    pub sampler: Sampler,
    /// Sampler state by the (descriptor set, binding) of a combined image
    /// sampler or a sampler variable.
    pub samplers: HashMap<(u32, u32), Sampler>,
    /// Sampler state by (descriptor set, binding, element) of a sampler
    /// array's element (the sampler pool).
    pub sampler_arrays: HashMap<(u32, u32, u32), Sampler>,
    /// Depth comparisons' VkCompareOp where the sampler state has none (0
    /// never, 1 less, 2 equal, 3 less or equal, 4 greater, 5 not equal, 6
    /// greater or equal, 7 always): `None` takes less or equal, with a
    /// note.
    pub compare_op: Option<u32>,
    /// Address ranges (device addresses, or guest addresses through the
    /// page table) whose stores and atomics `Report::writes` lists.
    pub watch: Vec<std::ops::Range<u64>>,
    /// An invocation (local index) and a variable (a register's id) whose
    /// every store `Report::traced` lists.
    pub trace: Option<(usize, u32)>,
    /// 32-bit float operations flush denormal operands and results to a
    /// zero of their sign, as RADV and NVK do in a module that declares no
    /// denormal mode (else they are kept, IEEE's results). A module that
    /// declares DenormFlushToZero for 32 bits is flushed either way.
    pub flush_denormals32: bool,
}

/// A sampler's state (`Inputs::sampler`, `samplers`, `sampler_arrays`);
/// the default is nearest filtering and mips, clamped to the edge, without
/// a compare op, bias or level clamps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    /// Bilinear (else nearest) texels when magnifying (λ ≤ 0, or no λ),
    /// components read as floats; a depth comparison's 2x2 results
    /// weighted alike (PCF).
    pub mag_linear: bool,
    /// Likewise when minifying (λ > 0).
    pub min_linear: bool,
    /// Blending the two nearest levels (else the nearest level).
    pub mip_linear: bool,
    /// The sampler's LOD bias, added to every sample's λ (with a shader
    /// bias, an explicit Lod or the gradients').
    pub lod_bias: f32,
    /// The λ range a sample's λ is clamped to (after the bias).
    pub min_lod: f32,
    pub max_lod: f32,
    /// Anisotropic filtering's maxAnisotropy (above 1: enabled). Only
    /// recorded: samples stay isotropic, with a note.
    pub max_anisotropy: f32,
    /// The address modes of u, v and w.
    pub address: [Address; 3],
    /// The texel a `ClampToBorder` coordinate outside the image reads, as
    /// the shader reads texels (float bits, or integers).
    pub border: [u32; 4],
    /// Depth comparisons' VkCompareOp (compare enabled), else
    /// `Inputs::compare_op`.
    pub compare: Option<u32>,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            mag_linear: false,
            min_linear: false,
            mip_linear: false,
            lod_bias: 0.0,
            min_lod: 0.0,
            max_lod: f32::INFINITY,
            max_anisotropy: 0.0,
            address: [Address::ClampToEdge; 3],
            border: [0; 4],
            compare: None,
        }
    }
}

impl Sampler {
    /// Bilinear filtering for magnification and minification.
    pub fn linear(self) -> Self {
        Self {
            mag_linear: true,
            min_linear: true,
            ..self
        }
    }

    /// A sample's λ (`base`, its level of detail before the sampler)
    /// with the sampler's bias and clamps, as Vulkan computes it.
    fn lod(&self, base: f64) -> f64 {
        (base + f64::from(self.lod_bias))
            .max(f64::from(self.min_lod))
            .min(f64::from(self.max_lod))
    }

    /// Whether a sample at `lod` (none: magnified) filters bilinearly.
    fn filters_linearly(&self, lod: Option<f64>) -> bool {
        match lod {
            Some(lod) if lod > 0.0 => self.min_linear,
            _ => self.mag_linear,
        }
    }

    /// Repeat addressing on every axis.
    pub fn repeat(self) -> Self {
        Self {
            address: [Address::Repeat; 3],
            ..self
        }
    }
}

/// A sampler address mode (VkSamplerAddressMode).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Address {
    Repeat,
    MirroredRepeat,
    #[default]
    ClampToEdge,
    ClampToBorder,
    MirrorClampToEdge,
}

impl Address {
    /// Texel `i` of `extent` by this mode: the index read, or `None` for
    /// the border.
    fn apply(self, i: i64, extent: u32) -> Option<i64> {
        let n = i64::from(extent.max(1));
        Some(match self {
            Address::Repeat => i.rem_euclid(n),
            Address::MirroredRepeat => {
                let m = i.rem_euclid(2 * n);
                if m >= n { 2 * n - 1 - m } else { m }
            }
            Address::ClampToEdge => i.clamp(0, n - 1),
            Address::ClampToBorder if !(0..n).contains(&i) => return None,
            Address::ClampToBorder => i,
            Address::MirrorClampToEdge => (if i < 0 { -1 - i } else { i }).clamp(0, n - 1),
        })
    }
}

/// One pixel of a fragment quad (`Inputs::quad`).
#[derive(Clone, Debug, Default)]
pub struct QuadPixel {
    /// FragCoord (x, y, z, 1/w).
    pub frag_coord: [f32; 4],
    /// Its interpolated inputs by Location, as `Inputs::locations`.
    pub locations: HashMap<u32, Vec<u64>>,
    /// A helper invocation: it runs (for derivatives) but writes nothing.
    pub helper: bool,
}

/// A store or atomic into a watched range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Write {
    /// The invocation (local index) and the instruction (index in the
    /// entry function, as `Report::ends`) that wrote, and its opcode.
    pub invocation: usize,
    pub instruction: usize,
    pub opcode: u16,
    /// The device address, and the guest address when the page table
    /// maps the page.
    pub device: u64,
    pub guest: Option<u64>,
    /// The bytes before and after.
    pub old: Vec<u8>,
    pub new: Vec<u8>,
}

/// Writes past this many are not listed (a note says so).
const WRITE_LIMIT: usize = 1 << 20;

/// A texture's or image's level 0: `layers` layers (or a 3D image's
/// `depth` slices) of `width` x `height` texels, each the four components
/// as the shader reads them (float bits, or integers).
#[derive(Clone, Debug, Default)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub layers: u32,
    pub texels: Texels,
}

/// An image's texels (x fastest, then y, then z or the layer), four words
/// each: in memory, shared by the copies of the image and copied on its
/// first write, or read from a dump file block by block as they are
/// touched (`Texels::from_file`), so that a run reads only what it
/// samples.
#[derive(Clone)]
pub struct Texels(TexelStore);

#[derive(Clone)]
enum TexelStore {
    Memory(std::sync::Arc<Vec<[u32; 4]>>),
    File(std::sync::Arc<FileTexels>),
}

struct FileTexels {
    file: std::sync::Mutex<std::fs::File>,
    count: usize,
    blocks: std::sync::Mutex<HashMap<usize, std::sync::Arc<Vec<[u32; 4]>>>>,
}

/// Texels read from a file at a time.
const TEXEL_BLOCK: usize = 4096;

impl Texels {
    /// The texels of a dump file (16 little-endian bytes each), read as
    /// they are touched.
    pub fn from_file(path: &std::path::Path) -> std::io::Result<Self> {
        let file = std::fs::File::open(path)?;
        let count = (file.metadata()?.len() / 16) as usize;
        Ok(Self(TexelStore::File(std::sync::Arc::new(FileTexels {
            file: std::sync::Mutex::new(file),
            count,
            blocks: std::sync::Mutex::new(HashMap::new()),
        }))))
    }

    pub fn len(&self) -> usize {
        match &self.0 {
            TexelStore::Memory(texels) => texels.len(),
            TexelStore::File(file) => file.count,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Texel `index`.
    pub fn get(&self, index: usize) -> Option<[u32; 4]> {
        match &self.0 {
            TexelStore::Memory(texels) => texels.get(index).copied(),
            TexelStore::File(file) => {
                if index >= file.count {
                    return None;
                }
                let block = file.block(index / TEXEL_BLOCK);
                block.get(index % TEXEL_BLOCK).copied()
            }
        }
    }

    /// Texel `index` to write (a file's texels are read in first).
    pub fn get_mut(&mut self, index: usize) -> Option<&mut [u32; 4]> {
        if let TexelStore::File(_) = self.0 {
            self.0 = TexelStore::Memory(std::sync::Arc::new(self.to_vec()));
        }
        match &mut self.0 {
            TexelStore::Memory(texels) => std::sync::Arc::make_mut(texels).get_mut(index),
            TexelStore::File(_) => unreachable!("read into memory above"),
        }
    }

    /// Every texel, in order.
    pub fn to_vec(&self) -> Vec<[u32; 4]> {
        (0..self.len())
            .filter_map(|index| self.get(index))
            .collect()
    }
}

impl FileTexels {
    /// Block `n` of the file's texels, read once.
    fn block(&self, n: usize) -> std::sync::Arc<Vec<[u32; 4]>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut blocks = self.blocks.lock().expect("texel blocks");
        if let Some(block) = blocks.get(&n) {
            return block.clone();
        }
        let first = n * TEXEL_BLOCK;
        let count = TEXEL_BLOCK.min(self.count - first);
        let mut bytes = vec![0u8; count * 16];
        let mut file = self.file.lock().expect("texel file");
        let read = file
            .seek(SeekFrom::Start(first as u64 * 16))
            .and_then(|_| file.read_exact(&mut bytes));
        if let Err(error) = read {
            panic!("reading texels {first}..{}: {error}", first + count);
        }
        let block: Vec<[u32; 4]> = bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|texel| {
                std::array::from_fn(|n| {
                    u32::from_le_bytes([
                        texel[4 * n],
                        texel[4 * n + 1],
                        texel[4 * n + 2],
                        texel[4 * n + 3],
                    ])
                })
            })
            .collect();
        let block = std::sync::Arc::new(block);
        blocks.insert(n, block.clone());
        block
    }
}

impl Default for Texels {
    fn default() -> Self {
        Self::from(Vec::new())
    }
}

impl From<Vec<[u32; 4]>> for Texels {
    fn from(texels: Vec<[u32; 4]>) -> Self {
        Self(TexelStore::Memory(std::sync::Arc::new(texels)))
    }
}

impl FromIterator<[u32; 4]> for Texels {
    fn from_iter<I: IntoIterator<Item = [u32; 4]>>(iter: I) -> Self {
        Self::from(iter.into_iter().collect::<Vec<_>>())
    }
}

impl PartialEq for Texels {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && (0..self.len()).all(|n| self.get(n) == other.get(n))
    }
}

impl std::fmt::Debug for Texels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.0 {
            TexelStore::Memory(texels) => write!(f, "Texels({} in memory)", texels.len()),
            TexelStore::File(file) => write!(f, "Texels({} from a file)", file.count),
        }
    }
}

/// Signed axes for (s, t, positive major coordinate) on each Vulkan cube
/// face, in image-layer order +X, -X, +Y, -Y, +Z, -Z.
const CUBE_AXES: [[(usize, f64); 3]; 6] = [
    [(2, -1.0), (1, -1.0), (0, 1.0)],
    [(2, 1.0), (1, -1.0), (0, -1.0)],
    [(0, 1.0), (2, 1.0), (1, 1.0)],
    [(0, 1.0), (2, -1.0), (1, -1.0)],
    [(0, 1.0), (1, -1.0), (2, 1.0)],
    [(0, -1.0), (1, -1.0), (2, -1.0)],
];

fn float3(words: &[u64]) -> [f64; 3] {
    std::array::from_fn(|i| f64::from(f32::from_bits(words.get(i).copied().unwrap_or(0) as u32)))
}

#[derive(Clone, Copy)]
struct CubeProjection {
    face: usize,
    uv: [f64; 2],
    major: f64,
}

impl CubeProjection {
    fn new(direction: [f64; 3]) -> Self {
        let [x, y, z] = direction.map(f64::abs);
        // Break major-axis ties in Z, Y, X order.
        let axis = if z >= x && z >= y {
            2
        } else if y >= x {
            1
        } else {
            0
        };
        let face = axis * 2 + usize::from(direction[axis] < 0.0);
        let major = direction[axis].abs();
        let uv = std::array::from_fn(|i| {
            let (axis, sign) = CUBE_AXES[face][i];
            if major == 0.0 {
                0.5
            } else {
                0.5 + 0.5 * sign * direction[axis] / major
            }
        });
        Self { face, uv, major }
    }

    fn gradient(self, gradient: [f64; 3]) -> [f64; 2] {
        let [ds, dt, dm] = CUBE_AXES[self.face].map(|(axis, sign)| sign * gradient[axis]);
        if self.major == 0.0 {
            return [0.0; 2];
        }
        std::array::from_fn(|i| ([ds, dt][i] - (2.0 * self.uv[i] - 1.0) * dm) / (2.0 * self.major))
    }

    /// A filtering tap across a seam belongs to the adjacent face. At a
    /// corner select one incident face deterministically, a choice allowed
    /// by Vulkan. Point sampling clamps to the selected face.
    fn texel(self, image: &Image, cube: i64, i: i64, j: i64, filtered: bool) -> [u32; 4] {
        let w = i64::from(image.width.max(1));
        let h = i64::from(image.height.max(1));
        if !filtered || ((0..w).contains(&i) && (0..h).contains(&j)) {
            return image.texel(i, j, cube * 6 + self.face as i64);
        }
        let face_coordinates = [
            (2 * i + 1) as f64 / w as f64 - 1.0,
            (2 * j + 1) as f64 / h as f64 - 1.0,
            1.0,
        ];
        let mut direction = [0.0; 3];
        for ((axis, sign), component) in CUBE_AXES[self.face].into_iter().zip(face_coordinates) {
            direction[axis] = sign * component;
        }
        let adjacent = Self::new(direction);
        image.texel(
            (adjacent.uv[0] * w as f64).floor() as i64,
            (adjacent.uv[1] * h as f64).floor() as i64,
            cube * 6 + adjacent.face as i64,
        )
    }
}

impl Image {
    fn gradient_length(&self, gradient: [f64; 3], cube: Option<CubeProjection>) -> f64 {
        let [du, dv] = cube.map_or([gradient[0], gradient[1]], |projection| {
            projection.gradient(gradient)
        });
        (du * f64::from(self.width.max(1))).hypot(dv * f64::from(self.height.max(1)))
    }

    fn slices(&self) -> u32 {
        self.depth.max(1) * self.layers.max(1)
    }

    fn index(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.height.max(1) as usize + y) * self.width.max(1) as usize + x
    }

    /// The texel at (x, y, z), each clamped to the image.
    fn texel(&self, x: i64, y: i64, z: i64) -> [u32; 4] {
        let clamp = |value: i64, size: u32| value.clamp(0, i64::from(size.max(1)) - 1) as usize;
        let (x, y, z) = (
            clamp(x, self.width),
            clamp(y, self.height),
            clamp(z, self.slices()),
        );
        self.texels.get(self.index(x, y, z)).unwrap_or([0, 0, 0, 0])
    }

    fn texel_mut(&mut self, x: i64, y: i64, z: i64) -> Option<&mut [u32; 4]> {
        let inside = |value: i64, size: u32| (0..i64::from(size.max(1))).contains(&value);
        if !(inside(x, self.width) && inside(y, self.height) && inside(z, self.slices())) {
            return None;
        }
        let at = self.index(x as usize, y as usize, z as usize);
        self.texels.get_mut(at)
    }
}

/// What a workgroup's run left.
#[derive(Debug)]
pub struct Report {
    /// Each invocation's variables, by id.
    pub invocations: Vec<HashMap<u32, Value>>,
    /// The workgroup barriers passed: the instruction's index in the entry
    /// function and the invocations still running.
    pub barriers: Vec<(usize, usize)>,
    /// What went wrong, in order.
    pub problems: Vec<String>,
    /// What is worth knowing but works on the hardware (a barrier met
    /// after whole subgroups returned).
    pub notes: Vec<String>,
    /// Device memory after the run.
    pub memory: BTreeMap<u64, Vec<u8>>,
    /// The images after the run.
    pub images: HashMap<(u32, u32), Image>,
    #[cfg(test)]
    physical_reads: usize,
    #[cfg(test)]
    unsigned_divisions: usize,
    /// The uniform buffer bytes the run read: (descriptor set, binding,
    /// byte offset), each a 4-byte word.
    pub uniform_reads: std::collections::BTreeSet<(u32, u32, u32)>,
    /// Failed page lookups by guest page. Count each failed bounds
    /// check and each zero table entry read. Reusing a cached zero
    /// requires no table read. Loads return zero and stores are dropped.
    pub unmapped_pages: BTreeMap<u64, u32>,
    /// Where each invocation ended: the index of the instruction (in the
    /// entry function) it returned at, or stopped at on a problem.
    pub ends: Vec<usize>,
    /// The stores and atomics into `Inputs::watch`, in the order they ran.
    pub writes: Vec<Write>,
    /// A mesh program's OpSetMeshOutputsEXT (vertices, primitives), and a
    /// task program's OpEmitMeshTasksEXT group counts.
    pub mesh_outputs: Option<(u32, u32)>,
    pub mesh_tasks: Option<[u32; 3]>,
    /// Each invocation's variables holding an undefined value at its end:
    /// from a result Vulkan leaves undefined (InverseSqrt or Log2 of x <= 0,
    /// Sqrt of x < 0, Sin and Cos outside [-pi, pi], OpFDiv by a divisor
    /// outside [2^-126, 2^126]) or a shuffle from a lane not running.
    pub undefined: Vec<HashSet<u32>>,
    /// The workgroup's own outputs after the run, by variable id: a mesh
    /// program's output arrays (shared by the workgroup), a task
    /// program's payload.
    pub workgroup_outputs: HashMap<u32, Value>,
    /// Each invocation's guest EXIT (byte offset), the first it took; none
    /// when it ran off the end or stopped on a problem.
    pub exits: Vec<Option<u32>>,
    /// Each invocation's first NaN float result: the guest instruction
    /// (byte offset) it came from, when the translation marks them
    /// (ECHORA_GUEST_LINES), the SPIR-V opcode and the instruction's index
    /// in the entry function.
    pub first_nan: Vec<Option<(Option<u32>, u16, usize)>>,
    /// Likewise its first infinite one (often legitimate: a reciprocal of
    /// zero later selected away or multiplied by zero with .DNZ).
    pub first_infinite: Vec<Option<(Option<u32>, u16, usize)>>,
    /// The stores `Inputs::trace` names, in order: the guest instruction
    /// (byte offset, when marked) and the value stored.
    pub traced: Vec<(Option<u32>, Value)>,
}

/// A loaded module.
#[derive(Debug)]
pub struct Machine {
    /// 32-bit float operations flush denormal operands and results
    /// (`Inputs::flush_denormals32`, for the run in progress).
    flush32: std::cell::Cell<bool>,
    /// The module declares DenormFlushToZero for 32 bits: 32-bit
    /// denormals are flushed whatever `Inputs::flush_denormals32` says.
    declared_flush32: bool,
    types: HashMap<u32, Ty>,
    /// The result type of each constant.
    result_types: HashMap<u32, u32>,
    constants: HashMap<u32, Value>,
    /// Decorations: built-ins, descriptor sets and bindings by variable;
    /// array strides by type; member offsets by (struct, member).
    builtins: HashMap<u32, u32>,
    /// SpecIds by constant.
    spec_ids: HashMap<u32, u32>,
    sets: HashMap<u32, u32>,
    bindings: HashMap<u32, u32>,
    strides: HashMap<u32, u32>,
    offsets: HashMap<(u32, u32), u32>,
    /// Module-level variables: (id, pointer type, storage class).
    globals: Vec<(u32, u32, u32)>,
    /// The entry function's instructions and its labels' places.
    body: Vec<Instruction>,
    labels: HashMap<u32, usize>,
    glsl: u32,
    /// The workgroup size (LocalSize).
    pub local_size: [u32; 3],
    cooperative: bool,
    /// Debug names (OpName) and the ids they name: the translation names
    /// its register variables R0.., P0.., UR0.., UP0...
    pub names: BTreeMap<String, u32>,
    /// Input and output variables' Locations (a fragment program's
    /// attributes and colours), by variable id.
    pub locations: HashMap<u32, u32>,
    /// Output variables' Index decorations (1: a dual-source blend's second
    /// colour), by variable id.
    pub indices: HashMap<u32, u32>,
    /// The entry point's execution model.
    model: u32,
    /// Their first Components (a scalar input of one component of a
    /// location), by variable id.
    components: HashMap<u32, u32>,
    /// The OpString of the translation's guest instruction lines.
    step_file: Option<u32>,
}

/// One invocation's state.
struct Invocation {
    /// Its local index.
    number: usize,
    at: usize,
    /// The instruction running (`at` moves on before it runs).
    current: usize,
    /// The guest EXIT it took first (an OpLine's line), if any.
    exit: Option<u32>,
    /// A helper invocation (demoted, or a quad's helper): its stores and
    /// image writes are dropped.
    helper: bool,
    /// The guest instruction running (its line), when marked.
    step: Option<u32>,
    /// The first NaN and infinite float results (see
    /// `Report::first_nan`).
    first_nan: Option<(Option<u32>, u16, usize)>,
    first_infinite: Option<(Option<u32>, u16, usize)>,
    values: HashMap<u32, Value>,
    value_types: HashMap<u32, u32>,
    pointers: HashMap<u32, Pointer>,
    /// Its own variables (function, private, input, output).
    variables: HashMap<u32, Value>,
    /// Loop headers passed, by instruction.
    loops: HashMap<usize, u32>,
    /// Values that are the page table's page count (for page misses).
    page_counts: HashSet<u32>,
    /// Values, and variables holding them, that come from a shuffle of a
    /// lane not running there (undefined on a GPU): a branch on one is
    /// reported.
    tainted: HashSet<u32>,
    tainted_variables: HashSet<u32>,
    /// Starting values of function variables, replacing their
    /// initializers.
    initial: HashMap<u32, Value>,
    done: bool,
    steps: u64,
}

/// What a workgroup shares: its shared, uniform and push-constant
/// variables, device memory and the problems found.
struct Shared {
    variables: HashMap<u32, Value>,
    memory: BTreeMap<u64, Vec<u8>>,
    images: HashMap<(u32, u32), Image>,
    image_arrays: HashMap<(u32, u32, u32), Image>,
    problems: Vec<String>,
    notes: Vec<String>,
    loop_limit: u32,
    #[cfg(test)]
    physical_reads: usize,
    #[cfg(test)]
    unsigned_divisions: usize,
    /// Uniform buffer words read: (set, binding, byte offset).
    uniform_reads: std::collections::BTreeSet<(u32, u32, u32)>,
    /// The uniform buffer variables, with their set and binding.
    uniforms: HashMap<u32, (u32, u32)>,
    /// The page table from the push constants: its address, first page and
    /// page count.
    page_table: Option<(u64, u64, u64)>,
    unmapped_pages: BTreeMap<u64, u32>,
    compare_op: Option<u32>,
    mips: HashMap<(u32, u32), Vec<Image>>,
    sampler: Sampler,
    samplers: HashMap<(u32, u32), Sampler>,
    sampler_arrays: HashMap<(u32, u32, u32), Sampler>,
    watch: Vec<std::ops::Range<u64>>,
    trace: Option<(usize, u32)>,
    traced: Vec<(Option<u32>, Value)>,
    /// Guest pages by the device page they map to (when watching).
    guest_pages: HashMap<u64, u64>,
    writes: Vec<Write>,
    mesh_outputs: Option<(u32, u32)>,
    mesh_tasks: Option<[u32; 3]>,
}

impl Shared {
    fn note(&mut self, note: &str) {
        if !self.notes.iter().any(|known| known == note) {
            self.notes.push(note.to_string());
        }
    }

    fn problem(&mut self, problem: String) {
        if self.problems.len() < 64 && !self.problems.contains(&problem) {
            self.problems.push(problem);
        }
    }

    /// The region holding `count` bytes at `address`, and the offset there.
    fn region(&mut self, address: u64, count: usize) -> Option<(u64, usize)> {
        let (&base, bytes) = self.memory.range(..=address).next_back()?;
        let offset = (address - base) as usize;
        (offset + count <= bytes.len()).then_some((base, offset))
    }

    fn read(&mut self, address: u64, count: usize) -> Vec<u8> {
        match self.region(address, count) {
            Some((base, offset)) => self.memory[&base][offset..offset + count].to_vec(),
            None => {
                self.problem(format!(
                    "read of {count} bytes at {address:#x}, outside the dumped memory (a fault)"
                ));
                vec![0; count]
            }
        }
    }

    /// The guest address `address` (a device address) is mapped from.
    fn guest(&self, address: u64) -> Option<u64> {
        use echora_shader_abi::PAGE_SHIFT;
        let page = self.guest_pages.get(&(address >> PAGE_SHIFT))?;
        Some(page << PAGE_SHIFT | address & ((1 << PAGE_SHIFT) - 1))
    }

    /// Lists a write of `new` at `address` when it is watched.
    fn watch_write(&mut self, at: (usize, usize, u16), address: u64, new: &[u8]) {
        let guest = self.guest(address);
        let end = new.len() as u64;
        let watched = |start: u64| {
            self.watch
                .iter()
                .any(|range| start < range.end && range.start < start + end)
        };
        if !(watched(address) || guest.is_some_and(watched)) {
            return;
        }
        if self.writes.len() == WRITE_LIMIT {
            self.note("more watched writes than are listed");
            return;
        }
        let old = match self.region(address, new.len()) {
            Some((base, offset)) => self.memory[&base][offset..offset + new.len()].to_vec(),
            None => Vec::new(),
        };
        self.writes.push(Write {
            invocation: at.0,
            instruction: at.1,
            opcode: at.2,
            device: address,
            guest,
            old,
            new: new.to_vec(),
        });
    }

    fn write(&mut self, address: u64, bytes: &[u8]) {
        match self.region(address, bytes.len()) {
            Some((base, offset)) => {
                if let Some(region) = self.memory.get_mut(&base) {
                    region[offset..offset + bytes.len()].copy_from_slice(bytes);
                }
            }
            None => self.problem(format!(
                "write of {} bytes at {address:#x}, outside the dumped memory (a fault)",
                bytes.len()
            )),
        }
    }
}

/// The records of a trace buffer (ECHORA_VERTEX_TRACE, `Layout::
/// vertex_trace`) as the runtime's ECHORA_VERTEX_TRACE_REPORT prints them
/// after its program and stage names (" | out [...]" for a fragment
/// program's r0..r3, " | tex at OFFSET xTIMES W0 W1 W2 W3" per texture
/// instruction), so a run on the GPU and a simulation compare field by
/// field.
pub fn trace_lines(bytes: &[u8]) -> Vec<String> {
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| u32::from_le_bytes(word))
        .collect();
    let mut lines = Vec::new();
    for (record, entry) in words.as_chunks::<128>().0.iter().enumerate() {
        if entry.iter().all(|&word| word == 0) {
            continue;
        }
        let position: Vec<f32> = entry[4..8]
            .iter()
            .map(|&bits| f32::from_bits(bits))
            .collect();
        let mut line = format!(
            "record {record}: done {:#x} flags {:#x} ids {} {} position {position:?}",
            entry[0], entry[1], entry[2], entry[3]
        );
        if entry[104..108].iter().any(|&word| word != 0) {
            let out: Vec<f32> = entry[104..108]
                .iter()
                .map(|&bits| f32::from_bits(bits))
                .collect();
            line += &format!(" | out {out:?}");
        }
        for (index, texture) in entry[8..8 + 6 * 16].as_chunks::<6>().0.iter().enumerate() {
            if texture[0] != 0 {
                line += &format!(
                    " | tex at {:#x} x{} {:08x} {:08x} {:08x} {:08x}",
                    texture[0] - 1,
                    texture[1],
                    texture[2],
                    texture[3],
                    texture[4],
                    texture[5]
                );
                if entry[echora_shader_abi::VERTEX_TRACE_HANDLE_MASK] & (1 << index) != 0 {
                    let handle = entry[echora_shader_abi::VERTEX_TRACE_HANDLE_WORD + index];
                    line += &format!(" handle {handle:#010x}");
                }
            }
        }
        echora_shader_abi::append_fragment_register_trace(&mut line, entry);
        lines.push(line);
    }
    lines
}

/// `value` with a denormal flushed to a zero of its sign, when `flush`.
fn flushed(value: f32, flush: bool) -> f32 {
    if flush && value.is_subnormal() {
        0.0f32.copysign(value)
    } else {
        value
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from(bits >> 10 & 0x1f);
    let fraction = u32::from(bits & 0x3ff);
    let value = match (exponent, fraction) {
        (0, 0) => sign,
        (0, _) => {
            // Subnormal: normalise.
            let mut e = 127 - 15 + 1;
            let mut f = fraction;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e as u32) << 23 | (f & 0x3ff) << 13
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, _) => sign | 0x7fc0_0000 | fraction << 13,
        _ => sign | (exponent + 127 - 15) << 23 | fraction << 13,
    };
    f32::from_bits(value)
}

/// `value` rounded once to the nearest half (ties to even).
pub(crate) fn f64_to_f16(value: f64) -> u16 {
    let sign: u16 = if value.is_sign_negative() { 0x8000 } else { 0 };
    if value.is_nan() {
        return sign | 0x7e00;
    }
    let magnitude = value.abs();
    // The largest finite half rounds up to infinity from 65520.
    if magnitude >= 65520.0 {
        return sign | 0x7c00;
    }
    // The largest half not above the magnitude (halves order as their
    // bits), then the nearer of it and the next, ties to the even one.
    let (mut low, mut high) = (0u16, 0x7bff);
    while low < high {
        let middle = (low + high).div_ceil(2);
        if f64::from(f16_to_f32(middle)) <= magnitude {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    let below = f64::from(f16_to_f32(low));
    let above = f64::from(f16_to_f32(low + 1));
    let chosen = if magnitude - below < above - magnitude
        || (magnitude - below == above - magnitude && low & 1 == 0)
    {
        low
    } else {
        low + 1
    };
    sign | chosen
}

/// Round to nearest even, as Vulkan's float conversions do by default.
fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    if value.is_nan() {
        return sign | 0x7e00;
    }
    let magnitude = value.abs();
    if magnitude >= 65520.0 {
        return sign | 0x7c00;
    }
    if magnitude < f32::from_bits(0x3880_0000) {
        // Below the smallest normal half: a multiple of 2^-24, rounded.
        let scaled = magnitude * 16_777_216.0;
        let rounded = scaled.round_ties_even() as u16;
        return sign | rounded;
    }
    let exponent = (bits >> 23 & 0xff) as i32 - 127 + 15;
    let fraction = bits & 0x7f_ffff;
    let mut half = (exponent as u32) << 10 | fraction >> 13;
    let rest = fraction & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && half & 1 == 1) {
        half += 1;
    }
    sign | half as u16
}

impl Machine {
    pub fn new(words: &[u32]) -> Self {
        let mut machine = Self {
            types: HashMap::new(),
            result_types: HashMap::new(),
            constants: HashMap::new(),
            builtins: HashMap::new(),
            spec_ids: HashMap::new(),
            sets: HashMap::new(),
            bindings: HashMap::new(),
            strides: HashMap::new(),
            offsets: HashMap::new(),
            globals: Vec::new(),
            body: Vec::new(),
            labels: HashMap::new(),
            glsl: 0,
            local_size: [1, 1, 1],
            cooperative: false,
            names: BTreeMap::new(),
            locations: HashMap::new(),
            indices: HashMap::new(),
            components: HashMap::new(),
            model: 0,
            step_file: None,
            flush32: std::cell::Cell::new(false),
            declared_flush32: false,
        };
        let mut entry = 0;
        let mut functions: Vec<(u32, Vec<Instruction>)> = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let opcode = (words[at] & 0xffff) as u16;
            let count = ((words[at] >> 16) as usize).max(1);
            let operands = words[at + 1..(at + count).min(words.len())].to_vec();
            at += count;
            match opcode {
                op::EXT_INST_IMPORT => machine.glsl = operands[0],
                op::STRING if operands.get(1) == Some(&u32::from_le_bytes(*b"step")) => {
                    machine.step_file = Some(operands[0]);
                }
                op::NAME if !operands.is_empty() => {
                    let bytes: Vec<u8> = operands[1..]
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .take_while(|&byte| byte != 0)
                        .collect();
                    machine
                        .names
                        .insert(String::from_utf8_lossy(&bytes).into_owned(), operands[0]);
                }
                op::ENTRY_POINT => {
                    machine.model = operands[0];
                    entry = operands[1];
                }
                op::EXECUTION_MODE
                    if operands[1] == execution::DENORM_FLUSH_TO_ZERO
                        && operands.get(2) == Some(&32) =>
                {
                    machine.declared_flush32 = true;
                }
                op::EXECUTION_MODE if operands[1] == EXECUTION_LOCAL_SIZE => {
                    machine.local_size = [operands[2], operands[3], operands[4]];
                }
                op::DECORATE => {
                    let (target, value) = (operands[0], operands.get(2).copied().unwrap_or(0));
                    match operands[1] {
                        DECORATION_BUILT_IN => {
                            machine.builtins.insert(target, value);
                        }
                        DECORATION_SPEC_ID => {
                            machine.spec_ids.insert(target, value);
                        }
                        DECORATION_DESCRIPTOR_SET => {
                            machine.sets.insert(target, value);
                        }
                        DECORATION_BINDING => {
                            machine.bindings.insert(target, value);
                        }
                        DECORATION_LOCATION => {
                            machine.locations.insert(target, value);
                        }
                        DECORATION_INDEX => {
                            machine.indices.insert(target, value);
                        }
                        DECORATION_COMPONENT => {
                            machine.components.insert(target, value);
                        }
                        DECORATION_ARRAY_STRIDE => {
                            machine.strides.insert(target, value);
                        }
                        _ => {}
                    }
                }
                op::MEMBER_DECORATE if operands[2] == DECORATION_OFFSET => {
                    machine
                        .offsets
                        .insert((operands[0], operands[1]), operands[3]);
                }
                op::TYPE_VOID => {
                    machine.types.insert(operands[0], Ty::Void);
                }
                op::TYPE_BOOL => {
                    machine.types.insert(operands[0], Ty::Bool);
                }
                op::TYPE_INT => {
                    machine.types.insert(
                        operands[0],
                        Ty::Int {
                            width: operands[1],
                            signed: operands[2] != 0,
                        },
                    );
                }
                op::TYPE_FLOAT => {
                    machine
                        .types
                        .insert(operands[0], Ty::Float { width: operands[1] });
                }
                op::TYPE_VECTOR => {
                    machine.types.insert(
                        operands[0],
                        Ty::Vector {
                            component: operands[1],
                            count: operands[2],
                        },
                    );
                }
                op::TYPE_ARRAY => {
                    let length = machine.constants[&operands[2]][0] as u32;
                    machine.types.insert(
                        operands[0],
                        Ty::Array {
                            element: operands[1],
                            length,
                        },
                    );
                }
                op::TYPE_RUNTIME_ARRAY => {
                    machine.types.insert(
                        operands[0],
                        Ty::RuntimeArray {
                            element: operands[1],
                        },
                    );
                }
                op::TYPE_STRUCT => {
                    machine.types.insert(
                        operands[0],
                        Ty::Struct {
                            members: operands[1..].to_vec(),
                        },
                    );
                }
                op::TYPE_POINTER => {
                    machine.types.insert(
                        operands[0],
                        Ty::Pointer {
                            pointee: operands[2],
                        },
                    );
                }
                op::TYPE_COOPERATIVE_MATRIX => {
                    machine.cooperative = true;
                    let rows = machine.constants[&operands[3]][0] as u32;
                    let columns = machine.constants[&operands[4]][0] as u32;
                    machine.types.insert(
                        operands[0],
                        Ty::Matrix {
                            component: operands[1],
                            rows,
                            columns,
                        },
                    );
                }
                op::TYPE_IMAGE => {
                    machine.types.insert(
                        operands[0],
                        Ty::Image {
                            dim: operands[2],
                            arrayed: operands[4] != 0,
                        },
                    );
                }
                op::TYPE_SAMPLED_IMAGE => {
                    machine
                        .types
                        .insert(operands[0], Ty::SampledImage { image: operands[1] });
                }
                op::TYPE_SAMPLER => {
                    machine.types.insert(operands[0], Ty::Sampler);
                }
                op::TYPE_FUNCTION => {
                    machine.types.insert(operands[0], Ty::Other);
                }
                op::CONSTANT | op::SPEC_CONSTANT => {
                    let value = operands[2..]
                        .iter()
                        .enumerate()
                        .fold(0u64, |value, (n, &word)| {
                            value | u64::from(word) << (32 * n)
                        });
                    machine.constants.insert(operands[1], vec![value]);
                    machine.result_types.insert(operands[1], operands[0]);
                }
                op::CONSTANT_TRUE | op::CONSTANT_FALSE | op::SPEC_CONSTANT_FALSE => {
                    let value = u64::from(opcode == op::CONSTANT_TRUE);
                    machine.constants.insert(operands[1], vec![value]);
                    machine.result_types.insert(operands[1], operands[0]);
                }
                op::CONSTANT_COMPOSITE => {
                    let mut value: Vec<_> = operands[2..]
                        .iter()
                        .flat_map(|id| machine.constants[id].clone())
                        .collect();
                    if matches!(machine.ty(operands[0]), Ty::Matrix { .. }) {
                        assert_eq!(value.len(), 1);
                        value.resize(machine.size(operands[0]), value[0]);
                    }
                    machine.constants.insert(operands[1], value);
                    machine.result_types.insert(operands[1], operands[0]);
                }
                op::VARIABLE if functions.is_empty() => {
                    machine
                        .globals
                        .push((operands[1], operands[0], operands[2]));
                }
                op::FUNCTION => functions.push((operands[1], Vec::new())),
                _ => {
                    if let Some((_, body)) = functions.last_mut() {
                        body.push(Instruction { opcode, operands });
                    }
                }
            }
        }
        // Calls run inline: the callee's instructions in place of the call
        // (its labels renamed per copy, its parameters replaced by the
        // arguments), each return a branch to a label after them (a
        // returned value copied into the call's result first).
        let callees: HashMap<u32, Vec<Instruction>> = functions
            .iter()
            .map(|(id, body)| (*id, body.clone()))
            .collect();
        let (_, mut body) = functions
            .into_iter()
            .find(|(id, _)| *id == entry)
            .expect("the entry function");
        let mut next_label = u32::MAX;
        for _ in 0..8 {
            if !body.iter().any(|i| i.opcode == op::FUNCTION_CALL) {
                break;
            }
            let mut inlined = Vec::with_capacity(body.len());
            for instruction in body {
                let callee = (instruction.opcode == op::FUNCTION_CALL)
                    .then(|| callees.get(&instruction.operands[2]))
                    .flatten();
                let Some(callee) = callee else {
                    inlined.push(instruction);
                    continue;
                };
                let (result_type, result) = (instruction.operands[0], instruction.operands[1]);
                let arguments = &instruction.operands[3..];
                let after = next_label;
                next_label -= 1;
                // This copy's labels fresh (renamed only where an operand
                // is a label, as literals may take any value); its
                // parameters copies of the arguments.
                let mut labels: HashMap<u32, u32> = HashMap::new();
                let mut parameter = 0;
                for inner in callee {
                    match inner.opcode {
                        op::LABEL => {
                            labels.insert(inner.operands[0], next_label);
                            next_label -= 1;
                        }
                        op::FUNCTION_PARAMETER => {
                            inlined.push(Instruction {
                                opcode: COPY_OBJECT,
                                operands: vec![
                                    inner.operands[0],
                                    inner.operands[1],
                                    arguments[parameter],
                                ],
                            });
                            parameter += 1;
                        }
                        _ => {}
                    }
                }
                let rename = |id: u32| labels.get(&id).copied().unwrap_or(id);
                for inner in callee {
                    if inner.opcode == op::FUNCTION_PARAMETER {
                        continue;
                    }
                    let mut operands = inner.operands.clone();
                    let label_slots: Vec<usize> = match inner.opcode {
                        op::LABEL | op::BRANCH => vec![0],
                        op::SELECTION_MERGE => vec![0],
                        op::LOOP_MERGE => vec![0, 1],
                        op::BRANCH_CONDITIONAL => vec![1, 2],
                        // Selector, default, then (literal, label) pairs.
                        op::SWITCH => std::iter::once(1)
                            .chain((3..operands.len()).step_by(2))
                            .collect(),
                        // Type, result, then (value, parent label) pairs.
                        PHI => (3..operands.len()).step_by(2).collect(),
                        _ => Vec::new(),
                    };
                    for slot in label_slots {
                        operands[slot] = rename(operands[slot]);
                    }
                    match inner.opcode {
                        op::RETURN => inlined.push(Instruction {
                            opcode: op::BRANCH,
                            operands: vec![after],
                        }),
                        op::RETURN_VALUE => {
                            inlined.push(Instruction {
                                opcode: COPY_OBJECT,
                                operands: vec![result_type, result, operands[0]],
                            });
                            inlined.push(Instruction {
                                opcode: op::BRANCH,
                                operands: vec![after],
                            });
                        }
                        opcode => inlined.push(Instruction { opcode, operands }),
                    }
                }
                inlined.push(Instruction {
                    opcode: op::LABEL,
                    operands: vec![after],
                });
            }
            body = inlined;
        }
        for (n, instruction) in body.iter().enumerate() {
            if instruction.opcode == op::LABEL {
                machine.labels.insert(instruction.operands[0], n);
            }
        }
        machine.body = body;
        machine
    }

    /// The level an image access reads: a query's or a fetch's level, a
    /// sample's explicit Lod or the level its Grad operands give (log2 of
    /// the larger gradient's length in level-0 texels), rounded to the
    /// nearest (mipmapMode nearest); an implicit level from `lambda` (the
    /// quad's derivatives), else 0.
    fn image_level(
        &self,
        opcode: u16,
        invocation: &Invocation,
        args: &[u32],
        base: &Image,
        lambda: Option<f64>,
    ) -> usize {
        let value = |n: usize| args.get(n).and_then(|id| invocation.values.get(id));
        let float = |words: &Value, n: usize| {
            f64::from(f32::from_bits(words.get(n).copied().unwrap_or(0) as u32))
        };
        let from_lambda = |lambda: f64| (lambda + 0.5).floor().max(0.0) as usize;
        if let Some(lambda) = lambda {
            return from_lambda(lambda);
        }
        match opcode {
            op::IMAGE_QUERY_SIZE_LOD => value(1).map_or(0, |words| words[0] as usize),
            op::IMAGE_FETCH | op::IMAGE_SAMPLE_EXPLICIT_LOD if args.len() > 2 => {
                let mask = args[2];
                let mut at = 3;
                if mask & 1 != 0 {
                    at += 1;
                }
                if mask & 2 != 0 {
                    let Some(lod) = value(at) else { return 0 };
                    return if opcode == op::IMAGE_FETCH {
                        lod[0] as usize
                    } else {
                        from_lambda(float(lod, 0))
                    };
                }
                if mask & 4 != 0
                    && let (Some(dx), Some(dy)) = (value(at), value(at + 1))
                {
                    let sizes = [f64::from(base.width.max(1)), f64::from(base.height.max(1))];
                    let length = |gradient: &Value| {
                        (0..gradient.len().min(2))
                            .map(|n| (float(gradient, n) * sizes[n]).powi(2))
                            .sum::<f64>()
                            .sqrt()
                    };
                    let rho = length(dx).max(length(dy));
                    return if rho > 0.0 {
                        from_lambda(rho.log2())
                    } else {
                        0
                    };
                }
                0
            }
            _ => 0,
        }
    }

    /// An image access by `invocation` (a sample, fetch, gather, read,
    /// query or depth comparison), its implicit level (if any) `lambda`.
    #[allow(clippy::too_many_lines)]
    fn image_access(
        &self,
        invocation: &Invocation,
        shared: &mut Shared,
        opcode: u16,
        ty: u32,
        args: &[u32],
        lambda: Option<f64>,
    ) -> Value {
        let value = |n: usize| invocation.values[&args[n]].clone();
        match opcode {
            op::IMAGE_SAMPLE_IMPLICIT_LOD
            | op::IMAGE_SAMPLE_EXPLICIT_LOD
            | op::IMAGE_FETCH
            | op::IMAGE_GATHER
            | op::IMAGE_READ
            | op::IMAGE_QUERY_SIZE_LOD
            | op::IMAGE_QUERY_LEVELS => {
                let image_type = invocation.value_types[&args[0]];
                let handle = value(0);
                let sampler = self.sampler_of(shared, &handle);
                let key = self.bound_image(&handle);
                let image = match key {
                    Some(key) => shared.images.get(&key).cloned(),
                    None => self
                        .array_element(&handle)
                        .and_then(|key| shared.image_arrays.get(&key).cloned()),
                };
                // Its level chain: level 0, then `Inputs::mips`.
                let chain: Vec<Image> = image
                    .iter()
                    .cloned()
                    .chain(
                        key.and_then(|key| shared.mips.get(&key))
                            .into_iter()
                            .flatten()
                            .cloned(),
                    )
                    .collect();
                if opcode == op::IMAGE_QUERY_LEVELS && !chain.is_empty() {
                    vec![chain.len() as u64]
                } else {
                    match image {
                        Some(base) => {
                            let sample = matches!(
                                opcode,
                                op::IMAGE_SAMPLE_IMPLICIT_LOD | op::IMAGE_SAMPLE_EXPLICIT_LOD
                            );
                            // A sample's λ: the quad's, an explicit Lod or
                            // the gradients', with the sampler's bias and
                            // clamps; none without them (level 0,
                            // magnified).
                            let lod = if sample {
                                self.sample_lambda(
                                    opcode == op::IMAGE_SAMPLE_EXPLICIT_LOD,
                                    invocation,
                                    args,
                                    2,
                                    &base,
                                    lambda,
                                )
                                .map(|base| sampler.lod(base))
                            } else {
                                None
                            };
                            let linear = sample && sampler.filters_linearly(lod);
                            if sample && sampler.max_anisotropy > 1.0 {
                                shared.note(
                                    "anisotropic samplers are sampled isotropically \
                                     (Sampler::max_anisotropy is only recorded)",
                                );
                            }
                            let level = match lod {
                                Some(lod) => (lod + 0.5).floor().max(0.0) as usize,
                                None => self.image_level(opcode, invocation, args, &base, lambda),
                            };
                            // Linear mips: the two levels around λ, blended.
                            if sampler.mip_linear
                                && let Some(lambda_value) = lod
                            {
                                let lambda_value = lambda_value.max(0.0);
                                let low = (lambda_value.floor() as usize).min(chain.len() - 1);
                                let high = (low + 1).min(chain.len() - 1);
                                let t = (lambda_value - lambda_value.floor()) as f32;
                                let coordinate = value(1);
                                let read = |image: &Image| {
                                    self.image_read(
                                        opcode,
                                        image_type,
                                        image,
                                        &coordinate,
                                        0,
                                        [0; 2],
                                        (sampler, linear),
                                        ty,
                                    )
                                };
                                let (a, b) = (read(&chain[low]), read(&chain[high]));
                                return a
                                    .iter()
                                    .zip(&b)
                                    .map(|(&a, &b)| {
                                        let (a, b) =
                                            (f32::from_bits(a as u32), f32::from_bits(b as u32));
                                        u64::from((a + (b - a) * t).to_bits())
                                    })
                                    .collect();
                            }
                            let image = chain[level.min(chain.len() - 1)].clone();
                            let coordinate = if args.len() > 1 { value(1) } else { Vec::new() };
                            let component = if opcode == op::IMAGE_GATHER {
                                value(2)[0] as usize
                            } else {
                                0
                            };
                            let offset = if opcode == op::IMAGE_GATHER {
                                self.gather_offset(invocation, args)
                            } else {
                                [0; 2]
                            };
                            self.image_read(
                                opcode,
                                image_type,
                                &image,
                                &coordinate,
                                component,
                                offset,
                                (sampler, linear),
                                ty,
                            )
                        }
                        None => {
                            shared.note("reads of textures without dumped data give zeros");
                            vec![0; self.size(ty)]
                        }
                    }
                }
            }
            // Depth comparisons: the reference against component 0 of
            // the nearest texel (a sample) or of the four a gather takes,
            // by the sampler's compare op: 1.0 where it holds.
            op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
            | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
            | op::IMAGE_DREF_GATHER => {
                let image_type = invocation.value_types[&args[0]];
                let handle = value(0);
                let sampler = self.sampler_of(shared, &handle);
                let image = match self.bound_image(&handle) {
                    Some(key) => shared.images.get(&key).cloned(),
                    None => self
                        .array_element(&handle)
                        .and_then(|key| shared.image_arrays.get(&key).cloned()),
                };
                let compare = match sampler.compare.or(shared.compare_op) {
                    Some(op) => op,
                    None => {
                        shared.note(
                            "depth comparisons without a compare op (Sampler::compare, \
                             Inputs::compare_op): less or equal",
                        );
                        3
                    }
                };
                match image {
                    Some(image) => {
                        let coordinate = value(1);
                        let reference = f32::from_bits(value(2)[0] as u32);
                        let gather = opcode == op::IMAGE_DREF_GATHER;
                        let holds = |bits: u64| {
                            let depth = f32::from_bits(bits as u32);
                            let holds = match compare {
                                0 => false,
                                1 => reference < depth,
                                2 => reference == depth,
                                3 => reference <= depth,
                                4 => reference > depth,
                                5 => reference != depth,
                                6 => reference >= depth,
                                _ => true,
                            };
                            if holds { 1.0f32 } else { 0.0 }
                        };
                        // A sample's filter by its λ (as a sample's; level
                        // 0 is read): bilinear weights the 2x2 results
                        // (PCF), nearest takes one.
                        let lod = if gather {
                            None
                        } else {
                            self.sample_lambda(
                                opcode == op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD,
                                invocation,
                                args,
                                3,
                                &image,
                                lambda,
                            )
                            .map(|base| sampler.lod(base))
                        };
                        let linear = !gather && sampler.filters_linearly(lod);
                        let offset = if gather {
                            self.gather_offset(invocation, args)
                        } else {
                            [0; 2]
                        };
                        if gather || linear {
                            // The four texels around the point, in a
                            // gather's order: (i0, j1), (i1, j1), (i1, j0),
                            // (i0, j0).
                            let texels = self.image_read(
                                op::IMAGE_GATHER,
                                image_type,
                                &image,
                                &coordinate,
                                0,
                                offset,
                                (sampler, false),
                                ty,
                            );
                            let results: Vec<f32> =
                                texels.iter().map(|&bits| holds(bits)).collect();
                            if gather {
                                results.iter().map(|r| u64::from(r.to_bits())).collect()
                            } else {
                                let [u, v, _] = float3(&coordinate);
                                let [u, v] = self
                                    .cube_projection(image_type, &coordinate)
                                    .map_or([u, v], |cube| cube.uv);
                                let fraction = |uv: f64, extent: u32| {
                                    let x = uv * f64::from(extent.max(1)) - 0.5;
                                    (x - x.floor()) as f32
                                };
                                let (a, b) = (fraction(u, image.width), fraction(v, image.height));
                                let weights =
                                    [(1.0 - a) * b, a * b, a * (1.0 - b), (1.0 - a) * (1.0 - b)];
                                let filtered: f32 =
                                    results.iter().zip(weights).map(|(r, w)| r * w).sum();
                                let mut words = vec![u64::from(filtered.to_bits())];
                                words.resize(self.size(ty).max(1), 0);
                                words.truncate(self.size(ty).max(1));
                                words
                            }
                        } else {
                            let texels = self.image_read(
                                op::IMAGE_SAMPLE_EXPLICIT_LOD,
                                image_type,
                                &image,
                                &coordinate,
                                0,
                                offset,
                                (sampler, false),
                                ty,
                            );
                            texels
                                .into_iter()
                                .take(1)
                                .map(|bits| u64::from(holds(bits).to_bits()))
                                .collect()
                        }
                    }
                    None => {
                        shared.note("reads of textures without dumped data give zeros");
                        vec![0; self.size(ty)]
                    }
                }
            }
            op::IMAGE_QUERY_LOD => {
                shared.note("level queries give zeros");
                vec![0; self.size(ty)]
            }
            _ => unreachable!("not an image access"),
        }
    }

    /// A sample's λ before rounding: the quad's (`lambda`), an explicit Lod,
    /// or the one its Grad operands give; `None` otherwise.
    fn sample_lambda(
        &self,
        explicit: bool,
        invocation: &Invocation,
        args: &[u32],
        mask_at: usize,
        base: &Image,
        lambda: Option<f64>,
    ) -> Option<f64> {
        if lambda.is_some() || !explicit {
            return lambda;
        }
        let value = |n: usize| args.get(n).and_then(|id| invocation.values.get(id));
        let float = |words: &Value, n: usize| {
            f64::from(f32::from_bits(words.get(n).copied().unwrap_or(0) as u32))
        };
        let mask = *args.get(mask_at)?;
        let at = mask_at + 1 + usize::from(mask & 1 != 0);
        if mask & 2 != 0 {
            return value(at).map(|lod| float(lod, 0));
        }
        if mask & 4 != 0 {
            let (dx, dy) = (value(at)?, value(at + 1)?);
            let cube = self.cube_projection(invocation.value_types[&args[0]], value(1)?);
            let length = |gradient: &Value| base.gradient_length(float3(gradient), cube);
            let rho = length(dx).max(length(dy));
            return Some(if rho > 0.0 {
                rho.log2()
            } else {
                f64::NEG_INFINITY
            });
        }
        None
    }

    /// A gather's texel offset: its image operands after the component or
    /// reference (Bias, Lod, Grad (two), then ConstOffset or Offset).
    fn gather_offset(&self, invocation: &Invocation, args: &[u32]) -> [i64; 2] {
        let mut offset = [0i64; 2];
        if args.len() > 3 {
            let mask = args[3];
            let mut at = 4;
            for (bit, count) in [(1u32, 1usize), (2, 1), (4, 2)] {
                if mask & bit != 0 {
                    at += count;
                }
            }
            if mask & (0x8 | 0x10) != 0
                && let Some(words) = args.get(at).and_then(|id| invocation.values.get(id))
            {
                for (n, slot) in offset.iter_mut().enumerate() {
                    *slot = i64::from(words.get(n).copied().unwrap_or(0) as u32 as i32);
                }
            }
        }
        offset
    }

    /// The BuiltIn a variable is decorated with.
    pub fn builtin(&self, variable: u32) -> Option<u32> {
        self.builtins.get(&variable).copied()
    }

    /// Whether the module has cooperative matrix types (not simulated).
    pub fn uses_cooperative_matrices(&self) -> bool {
        self.cooperative
    }

    fn ty(&self, id: u32) -> Ty {
        self.types.get(&id).cloned().unwrap_or(Ty::Other)
    }

    /// The scalar type of a value of type `ty` (its components').
    fn scalar(&self, ty: u32) -> Ty {
        match self.ty(ty) {
            Ty::Vector { component, .. } => self.ty(component),
            other => other,
        }
    }

    /// The slots a value of type `ty` takes (0 for a runtime array).
    fn size(&self, ty: u32) -> usize {
        match self.ty(ty) {
            Ty::Vector { count, .. } => count as usize,
            Ty::Array { element, length } => self.size(element) * length as usize,
            Ty::RuntimeArray { .. } => 0,
            Ty::Struct { members } => members.iter().map(|&member| self.size(member)).sum(),
            Ty::Matrix { rows, columns, .. } => (rows * columns) as usize,
            _ => 1,
        }
    }

    /// Bytes of a scalar of type `ty`.
    fn scalar_bytes(&self, ty: u32) -> usize {
        match self.ty(ty) {
            Ty::Int { width, .. } | Ty::Float { width } => width as usize / 8,
            _ => 4,
        }
    }

    /// The byte size of a value of type `ty` laid out in memory.
    fn byte_size(&self, ty: u32) -> usize {
        match self.ty(ty) {
            Ty::Vector { component, count } => self.scalar_bytes(component) * count as usize,
            Ty::Array { element, length } => self.stride(ty, element) * length as usize,
            Ty::Struct { members } => members
                .iter()
                .enumerate()
                .map(|(n, &member)| self.member_offset(ty, n as u32) + self.byte_size(member))
                .max()
                .unwrap_or(0),
            Ty::RuntimeArray { .. } => 0,
            _ => self.scalar_bytes(ty),
        }
    }

    fn stride(&self, array: u32, element: u32) -> usize {
        self.strides
            .get(&array)
            .map_or_else(|| self.byte_size(element), |&stride| stride as usize)
    }

    fn member_offset(&self, ty: u32, member: u32) -> usize {
        self.offsets
            .get(&(ty, member))
            .map_or(0, |&offset| offset as usize)
    }

    /// The slots of a value of type `ty` read from `bytes` at `at` (zeros
    /// past their end; a runtime array as long as they reach).
    fn fill(&self, ty: u32, bytes: &[u8], at: usize, slots: &mut Value) {
        match self.ty(ty) {
            Ty::Vector { component, count } => {
                let size = self.scalar_bytes(component);
                for n in 0..count as usize {
                    self.fill(component, bytes, at + n * size, slots);
                }
            }
            Ty::Array { element, length } => {
                let stride = self.stride(ty, element);
                for n in 0..length as usize {
                    self.fill(element, bytes, at + n * stride, slots);
                }
            }
            Ty::Struct { members } => {
                for (n, &member) in members.iter().enumerate() {
                    self.fill(member, bytes, at + self.member_offset(ty, n as u32), slots);
                }
            }
            // As many elements as the bytes hold.
            Ty::RuntimeArray { element } => {
                let stride = self.stride(ty, element).max(1);
                for n in 0..bytes.len().saturating_sub(at).div_ceil(stride) {
                    self.fill(element, bytes, at + n * stride, slots);
                }
            }
            _ => {
                let size = self.scalar_bytes(ty);
                let mut value = 0u64;
                for n in 0..size {
                    value |= u64::from(*bytes.get(at + n).unwrap_or(&0)) << (8 * n);
                }
                slots.push(value);
            }
        }
    }

    /// A value of type `ty` as bytes in memory (scalars and vectors).
    fn bytes_of(&self, ty: u32, value: &Value) -> Vec<u8> {
        let size = self.scalar_bytes(match self.ty(ty) {
            Ty::Vector { component, .. } => component,
            _ => ty,
        });
        value
            .iter()
            .flat_map(|&slot| slot.to_le_bytes()[..size].to_vec())
            .collect()
    }

    /// Runs the entry point alone with built-in inputs `builtins`: its
    /// variables.
    #[cfg(test)]
    fn run(&self, builtins: &HashMap<u32, Value>) -> HashMap<u32, Value> {
        let builtins = builtins.clone();
        let mut report = self.run_workgroup(1, 1, |_| builtins.clone());
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        report.invocations.remove(0)
    }

    /// Runs `count` invocations of a workgroup in subgroups of `subgroup`,
    /// invocation n with built-ins `builtins(n)`, nothing bound.
    pub fn run_workgroup(
        &self,
        count: usize,
        subgroup: usize,
        builtins: impl Fn(usize) -> HashMap<u32, Value>,
    ) -> Report {
        self.run_group(
            count,
            subgroup,
            builtins,
            |_| HashMap::new(),
            &Inputs::default(),
        )
    }

    /// As `run_workgroup`, invocation n's function variables starting
    /// with the values `initial(n)` gives (by variable id) instead of
    /// their initializers.
    #[cfg(test)]
    fn run_workgroup_with(
        &self,
        count: usize,
        subgroup: usize,
        builtins: impl Fn(usize) -> HashMap<u32, Value>,
        initial: impl Fn(usize) -> HashMap<u32, Value>,
    ) -> Report {
        self.run_group(count, subgroup, builtins, initial, &Inputs::default())
    }

    /// Runs workgroup `inputs.workgroup_id` of a dispatch.
    /// Whether the module declares a specialization constant with SpecId
    /// `id`.
    pub fn has_spec_id(&self, id: u32) -> bool {
        self.spec_ids.values().any(|&spec_id| spec_id == id)
    }

    /// Whether an operation's result is one Vulkan leaves undefined (or
    /// without its precision guarantee) for these operands: 32-bit
    /// InverseSqrt or Log2 of x <= 0, Sqrt of x < 0, Sin or Cos outside
    /// [-pi, pi], OpFDiv by a divisor outside [2^-126, 2^126].
    fn undefined_math(
        &self,
        opcode: u16,
        ty: u32,
        args: &[u32],
        values: &HashMap<u32, Value>,
    ) -> bool {
        if !matches!(self.scalar(ty), Ty::Float { width: 32 }) {
            return false;
        }
        let floats = |id: u32| -> Vec<f32> {
            values
                .get(&id)
                .map(|value| value.iter().map(|&w| f32::from_bits(w as u32)).collect())
                .unwrap_or_default()
        };
        match opcode {
            op::F_DIV => floats(args[1])
                .iter()
                .any(|&y| !(2f32.powi(-126)..=2f32.powi(126)).contains(&y.abs())),
            op::EXT_INST if args.len() >= 3 && args[0] == self.glsl => {
                let x = floats(args[2]);
                match args[1] {
                    glsl::INVERSE_SQRT | glsl::LOG2 => x.iter().any(|&v| !(v > 0.0)),
                    glsl::SQRT => x.iter().any(|&v| v < 0.0 || v.is_nan()),
                    glsl::SIN | glsl::COS => x
                        .iter()
                        .any(|&v| !(v.abs() <= std::f32::consts::PI * (1.0 + 1.0e-6))),
                    _ => false,
                }
            }
            _ => false,
        }
    }

    /// An invocation's output variables with a Location (a fragment
    /// program's colours) by (Location, Index), from `Report::invocations`.
    pub fn located_outputs(&self, variables: &HashMap<u32, Value>) -> BTreeMap<(u32, u32), Value> {
        self.globals
            .iter()
            .filter(|&&(_, _, class)| class == storage::OUTPUT)
            .filter_map(|&(variable, _, _)| {
                let location = *self.locations.get(&variable)?;
                let index = self.indices.get(&variable).copied().unwrap_or(0);
                Some(((location, index), variables.get(&variable)?.clone()))
            })
            .collect()
    }

    pub fn simulate(&self, inputs: &Inputs) -> Report {
        self.flush32
            .set(inputs.flush_denormals32 || self.declared_flush32);
        let [x, y, z] = self.local_size;
        let quad = inputs.quad.len() == 4;
        let count = if quad { 4 } else { (x * y * z) as usize };
        let subgroup = if quad {
            4
        } else if inputs.subgroup_size == 0 {
            32
        } else {
            inputs.subgroup_size as usize
        };
        let id = inputs.workgroup_id;
        let groups = inputs.workgroup_count;
        self.run_group(
            count,
            subgroup,
            |n| {
                let n32 = n as u32;
                let local = [n32 % x, n32 / x % y, n32 / (x * y)];
                let global: Vec<u64> = (0..3)
                    .map(|axis| u64::from(id[axis] * self.local_size[axis] + local[axis]))
                    .collect();
                let lane = (n % subgroup) as u64;
                let mut builtins = HashMap::from([
                    (
                        BUILTIN_LOCAL_INVOCATION_ID,
                        local.iter().map(|&v| u64::from(v)).collect(),
                    ),
                    (BUILTIN_LOCAL_INVOCATION_INDEX, vec![n as u64]),
                    (
                        BUILTIN_WORKGROUP_ID,
                        id.iter().map(|&v| u64::from(v)).collect(),
                    ),
                    (
                        BUILTIN_NUM_WORKGROUPS,
                        groups.iter().map(|&v| u64::from(v)).collect(),
                    ),
                    (BUILTIN_GLOBAL_INVOCATION_ID, global),
                    (BUILTIN_SUBGROUP_SIZE, vec![subgroup as u64]),
                    (BUILTIN_NUM_SUBGROUPS, vec![count.div_ceil(subgroup) as u64]),
                    (BUILTIN_SUBGROUP_ID, vec![(n / subgroup) as u64]),
                    (BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID, vec![lane]),
                ]);
                // The eq, ge, gt, le and lt masks.
                for (k, mask) in [
                    1u128 << lane,
                    !0u128 << lane,
                    !0u128 << lane << 1,
                    !(!0u128 << lane << 1),
                    !(!0u128 << lane),
                ]
                .into_iter()
                .enumerate()
                {
                    let mask = mask
                        & if subgroup >= 128 {
                            !0
                        } else {
                            (1u128 << subgroup) - 1
                        };
                    let words = (0..4).map(|w| (mask >> (32 * w)) as u32 as u64).collect();
                    builtins.insert(BUILTIN_SUBGROUP_EQ_MASK + k as u32, words);
                }
                builtins.extend(inputs.builtins.clone());
                if let Some(pixel) = inputs.quad.get(n).filter(|_| quad) {
                    builtins.insert(
                        BUILTIN_FRAG_COORD,
                        pixel
                            .frag_coord
                            .iter()
                            .map(|v| u64::from(v.to_bits()))
                            .collect(),
                    );
                    builtins.insert(BUILTIN_HELPER_INVOCATION, vec![u64::from(pixel.helper)]);
                }
                builtins
            },
            |_| HashMap::new(),
            inputs,
        )
    }

    fn run_group(
        &self,
        count: usize,
        subgroup: usize,
        builtins: impl Fn(usize) -> HashMap<u32, Value>,
        initial: impl Fn(usize) -> HashMap<u32, Value>,
        inputs: &Inputs,
    ) -> Report {
        let mut shared = Shared {
            variables: HashMap::new(),
            memory: inputs.memory.clone(),
            images: inputs.images.clone(),
            image_arrays: inputs.image_arrays.clone(),
            problems: Vec::new(),
            notes: Vec::new(),
            #[cfg(test)]
            physical_reads: 0,
            #[cfg(test)]
            unsigned_divisions: 0,
            uniform_reads: std::collections::BTreeSet::new(),
            page_table: {
                let at = echora_shader_abi::PUSH_PAGE_TABLE_OFFSET as usize;
                let word = |n: usize| {
                    inputs.push.get(at + 4 * n..at + 4 * n + 4).map(|bytes| {
                        u64::from(u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
                    })
                };
                match (word(0), word(1), word(2), word(3)) {
                    (Some(low), Some(high), Some(first), Some(count)) if low | high != 0 => {
                        Some((low | high << 32, first, count))
                    }
                    _ => None,
                }
            },
            unmapped_pages: BTreeMap::new(),
            compare_op: inputs.compare_op,
            mips: inputs.mips.clone(),
            sampler: inputs.sampler,
            samplers: inputs.samplers.clone(),
            sampler_arrays: inputs.sampler_arrays.clone(),
            watch: inputs.watch.clone(),
            trace: inputs.trace,
            traced: Vec::new(),
            guest_pages: HashMap::new(),
            writes: Vec::new(),
            mesh_outputs: None,
            mesh_tasks: None,
            uniforms: self
                .globals
                .iter()
                .filter(|&&(_, _, class)| class == storage::UNIFORM)
                .map(|&(variable, _, _)| {
                    (
                        variable,
                        (
                            self.sets.get(&variable).copied().unwrap_or(0),
                            self.bindings.get(&variable).copied().unwrap_or(0),
                        ),
                    )
                })
                .collect(),
            loop_limit: if inputs.loop_limit == 0 {
                1 << 16
            } else {
                inputs.loop_limit
            },
        };
        // Guest pages by device page, for the watched writes' guest
        // addresses.
        if let (false, Some((table, first, count))) = (shared.watch.is_empty(), shared.page_table) {
            use echora_shader_abi::PAGE_SHIFT;
            for n in 0..count {
                if let Some((base, offset)) = shared.region(table + 8 * n, 8) {
                    let bytes = &shared.memory[&base][offset..offset + 8];
                    let entry = u64::from_le_bytes(bytes.try_into().expect("8 bytes"));
                    if entry != 0 {
                        shared.guest_pages.insert(entry >> PAGE_SHIFT, first + n);
                    }
                }
            }
        }
        // The workgroup's variables.
        for &(variable, pointer, class) in &self.globals {
            let Ty::Pointer { pointee } = self.ty(pointer) else {
                continue;
            };
            let bytes = match class {
                storage::UNIFORM | storage::STORAGE_BUFFER => {
                    let key = (
                        self.sets.get(&variable).copied().unwrap_or(0),
                        self.bindings.get(&variable).copied().unwrap_or(0),
                    );
                    inputs.uniforms.get(&key).cloned().unwrap_or_default()
                }
                storage::PUSH_CONSTANT => inputs.push.clone(),
                storage::WORKGROUP => Vec::new(),
                storage::TASK_PAYLOAD_WORKGROUP_EXT => inputs.payload.clone(),
                // A mesh program's outputs belong to the workgroup.
                storage::OUTPUT if self.model == execution::MESH_EXT => Vec::new(),
                _ => continue,
            };
            let mut slots = Vec::new();
            self.fill(pointee, &bytes, 0, &mut slots);
            shared.variables.insert(variable, slots);
        }
        let mut invocations: Vec<Invocation> = (0..count)
            .map(|n| {
                let pixel = inputs.quad.get(n).filter(|_| inputs.quad.len() == 4);
                let locations = pixel.map_or(&inputs.locations, |pixel| &pixel.locations);
                let mut invocation = self.start(&builtins(n), locations);
                invocation.helper = pixel.is_some_and(|pixel| pixel.helper);
                invocation.number = n;
                invocation.initial = initial(n);
                for (&constant, spec_id) in &self.spec_ids {
                    if let Some(&value) = inputs.specialization.get(spec_id) {
                        invocation.values.insert(constant, vec![u64::from(value)]);
                    }
                }
                invocation
            })
            .collect();
        let mut barriers = Vec::new();
        let interleave = count > 1
            && self.globals.iter().any(|&(_, _, class)| {
                matches!(
                    class,
                    storage::WORKGROUP | storage::TASK_PAYLOAD_WORKGROUP_EXT
                ) || (class == storage::OUTPUT && self.model == execution::MESH_EXT)
            });
        loop {
            let mut progress = false;
            for invocation in invocations.iter_mut().filter(|lane| !lane.done) {
                if interleave {
                    if Self::collective(self.body[invocation.at].opcode) {
                        continue;
                    }
                    progress = true;
                }
                self.advance(invocation, &mut shared, interleave);
            }
            if invocations.iter().all(|invocation| invocation.done) {
                break;
            }
            // Subgroup operations: every running invocation of the
            // subgroup at the same one.
            for first in (0..count).step_by(subgroup) {
                let mut members =
                    (first..(first + subgroup).min(count)).filter(|&n| !invocations[n].done);
                let Some(lead) = members.next() else {
                    continue;
                };
                let at = invocations[lead].at;
                if self.body[at].opcode == op::CONTROL_BARRIER
                    || !Self::collective(self.body[at].opcode)
                    || members.clone().any(|n| invocations[n].at != at)
                {
                    continue;
                }
                let members: Vec<_> = std::iter::once(lead).chain(members).collect();
                self.subgroup_operation(&mut invocations, first, &members, &mut shared);
                progress = true;
            }
            // Subgroup barriers: every subgroup whose running invocations
            // all wait at one passes it, all such subgroups in the same
            // round (their warps run at once on the hardware, so one
            // warp's memory traffic interleaves with another's).
            let scope_of = |at: usize| {
                let scope_id = self.body[at].operands[0];
                self.constants.get(&scope_id).map_or(2, |value| value[0])
            };
            for first in (0..count).step_by(subgroup) {
                let end = (first + subgroup).min(count);
                let mut members = (first..end).filter(|&n| !invocations[n].done);
                let Some(lead) = members.next() else {
                    continue;
                };
                let at = invocations[lead].at;
                if self.body[at].opcode == op::CONTROL_BARRIER
                    && scope_of(at) == 3
                    && members.all(|n| invocations[n].at == at)
                {
                    for lane in invocations[first..end].iter_mut().filter(|lane| !lane.done) {
                        lane.at += 1;
                    }
                    progress = true;
                }
            }
            if progress {
                continue;
            }
            // Workgroup barriers: every running invocation at the same one.
            let running: Vec<usize> = (0..count).filter(|&n| !invocations[n].done).collect();
            let at = invocations[running[0]].at;
            let is_barrier = self.body[at].opcode == op::CONTROL_BARRIER;
            if is_barrier && scope_of(at) != 3 && running.iter().all(|&n| invocations[n].at == at) {
                if running.len() < count && shared.notes.len() < 64 {
                    shared.notes.push(format!(
                        "barrier at instruction {at} reached with {} of {count} invocations \
                         still running (the others returned)",
                        running.len()
                    ));
                }
                barriers.push((at, running.len()));
                for &n in &running {
                    invocations[n].at += 1;
                }
                continue;
            }
            let mut places: Vec<(usize, usize)> =
                running.iter().map(|&n| (n, invocations[n].at)).collect();
            places.dedup_by_key(|place| place.1);
            shared.problem(format!(
                "deadlock: running invocations wait at different barriers or subgroup \
                 operations; (first invocation, instruction): {places:?}"
            ));
            break;
        }
        let ends = invocations.iter().map(|invocation| invocation.at).collect();
        let exits = invocations
            .iter()
            .map(|invocation| invocation.exit)
            .collect();
        let first_nan = invocations
            .iter()
            .map(|invocation| invocation.first_nan)
            .collect();
        let first_infinite = invocations
            .iter()
            .map(|invocation| invocation.first_infinite)
            .collect();
        let undefined = invocations
            .iter()
            .map(|invocation| invocation.tainted_variables.clone())
            .collect();
        Report {
            undefined,
            ends,
            exits,
            first_nan,
            first_infinite,
            writes: shared.writes,
            traced: shared.traced,
            invocations: invocations
                .into_iter()
                .map(|invocation| invocation.variables)
                .collect(),
            barriers,
            problems: shared.problems,
            notes: shared.notes,
            memory: shared.memory,
            images: shared.images,
            #[cfg(test)]
            physical_reads: shared.physical_reads,
            #[cfg(test)]
            unsigned_divisions: shared.unsigned_divisions,
            uniform_reads: shared.uniform_reads,
            unmapped_pages: shared.unmapped_pages,
            mesh_outputs: shared.mesh_outputs,
            mesh_tasks: shared.mesh_tasks,
            workgroup_outputs: self
                .globals
                .iter()
                .filter(|&&(_, _, class)| {
                    class == storage::TASK_PAYLOAD_WORKGROUP_EXT
                        || (class == storage::OUTPUT && self.model == execution::MESH_EXT)
                })
                .filter_map(|&(variable, _, _)| {
                    shared
                        .variables
                        .get(&variable)
                        .map(|value| (variable, value.clone()))
                })
                .collect(),
        }
    }

    /// An invocation about to start, with its built-in inputs.
    fn start(&self, builtins: &HashMap<u32, Value>, locations: &HashMap<u32, Value>) -> Invocation {
        let mut variables = HashMap::new();
        let mut pointers = HashMap::new();
        for &(variable, pointer, class) in &self.globals {
            let Ty::Pointer { pointee } = self.ty(pointer) else {
                continue;
            };
            pointers.insert(
                variable,
                Pointer::Logical {
                    variable,
                    offset: 0,
                    pointee,
                },
            );
            let shared_output = class == storage::OUTPUT && self.model == execution::MESH_EXT;
            if matches!(class, storage::INPUT | storage::OUTPUT | storage::PRIVATE)
                && !shared_output
            {
                let located = (class == storage::INPUT)
                    .then(|| self.locations.get(&variable))
                    .flatten()
                    .and_then(|location| locations.get(location))
                    .map(|value| {
                        let first = self.components.get(&variable).copied().unwrap_or(0);
                        value.get(first as usize..).unwrap_or_default().to_vec()
                    });
                let mut value = self
                    .builtins
                    .get(&variable)
                    .and_then(|builtin| builtins.get(builtin))
                    .cloned()
                    .or(located)
                    .unwrap_or_else(|| vec![0; self.size(pointee)]);
                value.resize(self.size(pointee), 0);
                variables.insert(variable, value);
            }
        }
        Invocation {
            at: 0,
            values: self.constants.clone(),
            value_types: self.result_types.clone(),
            pointers,
            variables,
            loops: HashMap::new(),
            tainted: HashSet::new(),
            tainted_variables: HashSet::new(),
            page_counts: HashSet::new(),
            initial: HashMap::new(),
            number: 0,
            current: 0,
            exit: None,
            helper: false,
            step: None,
            first_nan: None,
            first_infinite: None,
            done: false,
            steps: 0,
        }
    }

    /// Whether `opcode` needs the other invocations (a barrier, or a
    /// subgroup operation).
    fn collective(opcode: u16) -> bool {
        opcode == op::CONTROL_BARRIER
            || (333..=366).contains(&opcode)
            || Self::quad_wide(opcode)
            || matches!(
                opcode,
                op::COOPERATIVE_MATRIX_LOAD
                    | op::COOPERATIVE_MATRIX_STORE
                    | op::COOPERATIVE_MATRIX_MUL_ADD
            )
    }

    /// Operations across a fragment quad: derivatives and implicit levels.
    fn quad_wide(opcode: u16) -> bool {
        (DPDX..=FWIDTH_COARSE).contains(&opcode)
            || matches!(
                opcode,
                op::IMAGE_SAMPLE_IMPLICIT_LOD
                    | op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
                    | op::IMAGE_QUERY_LOD
            )
    }

    /// A derivative or implicit-level access the quad's running invocations
    /// (`members`, of the quad starting at `first`) have all reached: a
    /// lane's derivative from its row or column neighbour (fine; coarse
    /// from lanes 0, 1 and 2), a sample's level from the coarse derivatives
    /// of its coordinates. A missing neighbour (a lane not running) gives
    /// 0 and an undefined result.
    fn quad_operation(
        &self,
        invocations: &mut [Invocation],
        first: usize,
        members: &[usize],
        shared: &mut Shared,
    ) {
        let at = invocations[members[0]].at;
        let instruction = &self.body[at];
        let (opcode, operands) = (instruction.opcode, &instruction.operands);
        let (ty, id, args) = (operands[0], operands[1], &operands[2..]);
        let lane = |m: usize| (m - first) % 4;
        let mut by_lane: [Option<usize>; 4] = [None; 4];
        for &m in members {
            by_lane[lane(m)] = Some(m);
        }
        let operand =
            |n: usize, l: usize| by_lane[l].map(|m| invocations[m].values[&args[n]].clone());
        let floats = |value: &Value| -> Vec<f32> {
            value.iter().map(|&w| f32::from_bits(w as u32)).collect()
        };
        let difference = |a: Option<Value>, b: Option<Value>| -> Option<Vec<f32>> {
            let (a, b) = (floats(&a?), floats(&b?));
            Some(a.iter().zip(&b).map(|(a, b)| a - b).collect())
        };
        // What is differenced: a derivative's operand, an image access's
        // coordinate.
        let p = if (DPDX..=FWIDTH_COARSE).contains(&opcode) {
            0
        } else {
            1
        };
        let mut results = Vec::new();
        for &m in members {
            let l = lane(m);
            let (fine_x, fine_y) = (
                difference(operand(p, l | 1), operand(p, l & 2)),
                difference(operand(p, l | 2), operand(p, l & 1)),
            );
            let (coarse_x, coarse_y) = (
                difference(operand(p, 1), operand(p, 0)),
                difference(operand(p, 2), operand(p, 0)),
            );
            let width = |x: &Option<Vec<f32>>, y: &Option<Vec<f32>>| -> Option<Vec<f32>> {
                Some(
                    x.as_ref()?
                        .iter()
                        .zip(y.as_ref()?)
                        .map(|(x, y)| x.abs() + y.abs())
                        .collect(),
                )
            };
            let derivative = match opcode {
                DPDX | DPDX_FINE => Some(fine_x.clone()),
                DPDY | DPDY_FINE => Some(fine_y.clone()),
                FWIDTH | FWIDTH_FINE => Some(width(&fine_x, &fine_y)),
                DPDX_COARSE => Some(coarse_x.clone()),
                DPDY_COARSE => Some(coarse_y.clone()),
                FWIDTH_COARSE => Some(width(&coarse_x, &coarse_y)),
                _ => None,
            };
            let (value, undefined) = match derivative {
                Some(Some(values)) => (
                    values.iter().map(|v| u64::from(v.to_bits())).collect(),
                    false,
                ),
                Some(None) => (vec![0; self.size(ty)], true),
                None => {
                    // An implicit level: the coordinates' coarse derivatives
                    // in level-0 texels, plus a bias operand.
                    let dref = opcode == op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD;
                    let invocation = &invocations[m];
                    let lambda = self.implicit_lambda(
                        invocation,
                        shared,
                        args,
                        coarse_x.as_deref(),
                        coarse_y.as_deref(),
                        if dref { 3 } else { 2 },
                    );
                    let value = if opcode == op::IMAGE_QUERY_LOD {
                        // (The level used, clamped at 0; the unclamped one.)
                        let lambda = lambda.unwrap_or(0.0) as f32;
                        vec![
                            u64::from(lambda.max(0.0).to_bits()),
                            u64::from(lambda.to_bits()),
                        ]
                    } else {
                        self.image_access(invocation, shared, opcode, ty, args, lambda)
                    };
                    (value, lambda.is_none() && opcode == op::IMAGE_QUERY_LOD)
                }
            };
            results.push((value, undefined));
        }
        for (&m, (value, undefined)) in members.iter().zip(results) {
            let invocation = &mut invocations[m];
            invocation.values.insert(id, value);
            invocation.value_types.insert(id, ty);
            if undefined {
                invocation.tainted.insert(id);
            } else {
                invocation.tainted.remove(&id);
            }
            invocation.at += 1;
        }
    }

    /// λ of an implicit-level access: log2 of the larger of the
    /// coordinates' x and y derivatives in the image's level-0 texels,
    /// plus the Bias operand (its mask at `mask_at`); `None` without both
    /// derivatives or an image.
    fn implicit_lambda(
        &self,
        invocation: &Invocation,
        shared: &Shared,
        args: &[u32],
        dx: Option<&[f32]>,
        dy: Option<&[f32]>,
        mask_at: usize,
    ) -> Option<f64> {
        let handle = invocation.values.get(&args[0])?;
        let image = match self.bound_image(handle) {
            Some(key) => shared.images.get(&key),
            None => self
                .array_element(handle)
                .and_then(|key| shared.image_arrays.get(&key)),
        }?;
        let cube = self.cube_projection(
            invocation.value_types[&args[0]],
            invocation.values.get(&args[1])?,
        );
        let length = |d: &[f32]| {
            let gradient = std::array::from_fn(|i| f64::from(d.get(i).copied().unwrap_or(0.0)));
            image.gradient_length(gradient, cube)
        };
        let rho = length(dx?).max(length(dy?));
        let mut lambda = if rho > 0.0 {
            rho.log2()
        } else {
            f64::NEG_INFINITY
        };
        if let Some(&mask) = args.get(mask_at)
            && mask & 1 != 0
            && let Some(bias) = args
                .get(mask_at + 1)
                .and_then(|id| invocation.values.get(id))
        {
            lambda += f64::from(f32::from_bits(bias[0] as u32));
        }
        // MinLod (0x80): after the operands of the lower mask bits (Bias,
        // Lod, Grad (two), ConstOffset, Offset, ConstOffsets, Sample).
        if let Some(&mask) = args.get(mask_at)
            && mask & 0x80 != 0
        {
            let before: usize = [
                (1u32, 1usize),
                (2, 1),
                (4, 2),
                (8, 1),
                (0x10, 1),
                (0x20, 1),
                (0x40, 1),
            ]
            .iter()
            .filter(|&&(bit, _)| mask & bit != 0)
            .map(|&(_, count)| count)
            .sum();
            if let Some(least) = args
                .get(mask_at + 1 + before)
                .and_then(|id| invocation.values.get(id))
            {
                lambda = lambda.max(f64::from(f32::from_bits(least[0] as u32)));
            }
        }
        Some(lambda)
    }

    /// The subgroup operation `members` (running invocations of the
    /// subgroup starting at `first`) have all reached.
    fn subgroup_operation(
        &self,
        invocations: &mut [Invocation],
        first: usize,
        members: &[usize],
        shared: &mut Shared,
    ) {
        let at = invocations[members[0]].at;
        let instruction = &self.body[at];
        let (opcode, operands) = (instruction.opcode, &instruction.operands);
        if Self::quad_wide(opcode) {
            self.quad_operation(invocations, first, members, shared);
            return;
        }
        // Cooperative matrix operations run once for the subgroup (each
        // invocation's operands are the same), as on the hardware.
        if matches!(
            opcode,
            op::COOPERATIVE_MATRIX_LOAD
                | op::COOPERATIVE_MATRIX_STORE
                | op::COOPERATIVE_MATRIX_MUL_ADD
        ) {
            let lead = members[0];
            invocations[lead].current = at;
            let result = self.matrix_operation(&mut invocations[lead], shared);
            for &n in members {
                let invocation = &mut invocations[n];
                if let Some((id, ty, value)) = &result {
                    invocation.values.insert(*id, value.clone());
                    invocation.value_types.insert(*id, *ty);
                }
                invocation.at += 1;
            }
            return;
        }
        let (ty, id) = (operands[0], operands[1]);
        let input = |invocation: &Invocation, n: usize| invocation.values[&operands[n]].clone();
        let all = |n: usize| -> Vec<Value> {
            members.iter().map(|&m| input(&invocations[m], n)).collect()
        };
        let same = |value: Value| vec![value; members.len()];
        // A result is undefined where it reads an undefined value, or (a
        // shuffle) a lane not running there.
        let any_undefined = members.iter().any(|&m| {
            operands[2..]
                .iter()
                .any(|a| invocations[m].tainted.contains(a))
        });
        let mut undefined: Vec<bool> = vec![any_undefined; members.len()];
        let results: Vec<Value> = match opcode {
            op::GROUP_NON_UNIFORM_ALL => same(vec![u64::from(all(3).iter().all(|v| v[0] != 0))]),
            op::GROUP_NON_UNIFORM_ANY => same(vec![u64::from(all(3).iter().any(|v| v[0] != 0))]),
            op::GROUP_NON_UNIFORM_BROADCAST_FIRST => same(all(3)[0].clone()),
            op::GROUP_NON_UNIFORM_ALL_EQUAL => {
                let values = all(3);
                same(vec![u64::from(values.iter().all(|v| *v == values[0]))])
            }
            op::GROUP_NON_UNIFORM_BALLOT => {
                let mut mask = 0u128;
                for (&m, vote) in members.iter().zip(all(3)) {
                    if vote[0] != 0 {
                        mask |= 1 << (m - first);
                    }
                }
                same((0..4).map(|w| (mask >> (32 * w)) as u32 as u64).collect())
            }
            op::GROUP_NON_UNIFORM_SHUFFLE | op::GROUP_NON_UNIFORM_SHUFFLE_XOR => members
                .iter()
                .enumerate()
                .map(|(k, &n)| {
                    let mut lane = input(&invocations[n], 4)[0] as usize;
                    if opcode == op::GROUP_NON_UNIFORM_SHUFFLE_XOR {
                        lane ^= n - first;
                    }
                    match members.iter().find(|&&m| m == first + lane) {
                        Some(&source) => {
                            undefined[k] = invocations[source].tainted.contains(&operands[3])
                                || invocations[n].tainted.contains(&operands[4]);
                            input(&invocations[source], 3)
                        }
                        None => {
                            undefined[k] = true;
                            shared.problem(format!(
                                "instruction {at}: invocation {n} shuffles from lane {lane}, \
                                 which is not running there"
                            ));
                            vec![0; input(&invocations[n], 3).len()]
                        }
                    }
                })
                .collect(),
            op::GROUP_NON_UNIFORM_I_ADD
            | op::GROUP_NON_UNIFORM_U_MIN
            | op::GROUP_NON_UNIFORM_U_MAX
            | op::GROUP_NON_UNIFORM_S_MIN
            | op::GROUP_NON_UNIFORM_S_MAX
            | op::GROUP_NON_UNIFORM_BITWISE_AND
            | op::GROUP_NON_UNIFORM_BITWISE_OR
            | op::GROUP_NON_UNIFORM_BITWISE_XOR => {
                assert_eq!(operands[3], 0, "only reductions are simulated");
                let values: Vec<u32> = all(4).iter().map(|v| v[0] as u32).collect();
                let signed = |v: u32| v as i32;
                let result = values
                    .iter()
                    .copied()
                    .reduce(|x, y| match opcode {
                        op::GROUP_NON_UNIFORM_I_ADD => x.wrapping_add(y),
                        op::GROUP_NON_UNIFORM_U_MIN => x.min(y),
                        op::GROUP_NON_UNIFORM_U_MAX => x.max(y),
                        op::GROUP_NON_UNIFORM_S_MIN => signed(x).min(signed(y)) as u32,
                        op::GROUP_NON_UNIFORM_S_MAX => signed(x).max(signed(y)) as u32,
                        op::GROUP_NON_UNIFORM_BITWISE_AND => x & y,
                        op::GROUP_NON_UNIFORM_BITWISE_OR => x | y,
                        _ => x ^ y,
                    })
                    .unwrap_or(0);
                same(vec![u64::from(result)])
            }
            _ => panic!("the simulator has no subgroup opcode {opcode}"),
        };
        for ((&n, result), undefined) in members.iter().zip(results).zip(undefined) {
            let invocation = &mut invocations[n];
            invocation.values.insert(id, result);
            invocation.value_types.insert(id, ty);
            if undefined {
                invocation.tainted.insert(id);
            } else {
                invocation.tainted.remove(&id);
            }
            invocation.at += 1;
        }
    }

    /// The value at `pointer`.
    fn load(&self, invocation: &Invocation, shared: &mut Shared, pointer: Pointer) -> Value {
        match pointer {
            Pointer::Logical {
                variable,
                offset,
                pointee,
            } => {
                let size = self.size(pointee);
                if let Some(&(set, binding)) = shared.uniforms.get(&variable) {
                    // Uniform blocks hold 32-bit scalars: a slot is 4 bytes.
                    for slot in offset..offset + size {
                        shared.uniform_reads.insert((set, binding, slot as u32 * 4));
                    }
                }
                let slots = invocation
                    .variables
                    .get(&variable)
                    .or_else(|| shared.variables.get(&variable))
                    .unwrap_or_else(|| panic!("a load of %{variable}, which holds nothing"));
                match slots.get(offset..offset + size) {
                    Some(slots) => slots.to_vec(),
                    None => {
                        shared.problem(format!(
                            "read past %{variable} ({} slots) at slot {offset}",
                            slots.len()
                        ));
                        vec![0; size]
                    }
                }
            }
            Pointer::Physical { address, pointee } => {
                #[cfg(test)]
                {
                    shared.physical_reads += 1;
                }
                let bytes = shared.read(address, self.byte_size(pointee));
                let mut slots = Vec::new();
                self.fill(pointee, &bytes, 0, &mut slots);
                // A page table entry of 0: an unmapped guest page.
                if let Some((table, first, count)) = shared.page_table {
                    let inside = address >= table && address < table + 8 * count;
                    if inside && bytes.len() == 8 && slots == [0] {
                        let page = first + (address - table) / 8;
                        *shared.unmapped_pages.entry(page).or_insert(0) += 1;
                    }
                }
                slots
            }
        }
    }

    fn store(
        &self,
        invocation: &mut Invocation,
        shared: &mut Shared,
        pointer: Pointer,
        value: &Value,
    ) {
        match pointer {
            Pointer::Logical {
                variable, offset, ..
            } => {
                // A helper's stores to shared variables (buffers) are dropped.
                if invocation.helper && !invocation.variables.contains_key(&variable) {
                    return;
                }
                let slots = match invocation.variables.get_mut(&variable) {
                    Some(slots) => slots,
                    None => shared
                        .variables
                        .get_mut(&variable)
                        .unwrap_or_else(|| panic!("a store to %{variable}, which holds nothing")),
                };
                let length = slots.len();
                match slots.get_mut(offset..offset + value.len()) {
                    Some(target) => target.copy_from_slice(value),
                    None => shared.problem(format!(
                        "write past %{variable} ({length} slots) at slot {offset}"
                    )),
                }
            }
            Pointer::Physical { .. } if invocation.helper => {}
            Pointer::Physical { address, pointee } => {
                let bytes = self.bytes_of(pointee, value);
                if !shared.watch.is_empty() {
                    let at = invocation.current;
                    let opcode = self
                        .body
                        .get(at)
                        .map_or(0, |instruction| instruction.opcode);
                    shared.watch_write((invocation.number, at, opcode), address, &bytes);
                }
                shared.write(address, &bytes);
            }
        }
    }

    /// Where element `n` (row-major order) of a matrix of type `ty` lies
    /// for a load or store at `pointer` with `layout` (0 row-major, 1
    /// column-major) and `stride` (in the pointer's elements, which may
    /// hold several of the matrix's): the element's pointer, and the
    /// element's bit shift and width within it.
    fn matrix_element(
        &self,
        pointer: Pointer,
        ty: u32,
        layout: u64,
        stride: usize,
        n: usize,
    ) -> (Pointer, u64, u64) {
        let Ty::Matrix {
            columns, component, ..
        } = self.ty(ty)
        else {
            panic!("not a matrix: {ty}");
        };
        let pointee = match pointer {
            Pointer::Logical { pointee, .. } | Pointer::Physical { pointee, .. } => pointee,
        };
        let bits = 8 * self.scalar_bytes(component);
        let per = 8 * self.scalar_bytes(pointee) / bits;
        let (row, column) = (n / columns as usize, n % columns as usize);
        let (line, along) = match layout {
            0 => (row, column),
            1 => (column, row),
            other => panic!("cooperative matrix layout {other}"),
        };
        let at = line * stride * per + along;
        (
            self.offset(pointer, at / per),
            (at % per * bits) as u64,
            bits as u64,
        )
    }

    /// A cooperative matrix operation, run by `invocation` for its
    /// subgroup: the result (id, type, value), if it has one.
    fn matrix_operation(
        &self,
        invocation: &mut Invocation,
        shared: &mut Shared,
    ) -> Option<(u32, u32, Value)> {
        let instruction = &self.body[invocation.at];
        let (opcode, operands) = (instruction.opcode, &instruction.operands);
        if opcode == op::COOPERATIVE_MATRIX_STORE {
            let pointer = invocation.pointers[&operands[0]];
            let matrix = invocation.values[&operands[1]].clone();
            let ty = invocation.value_types[&operands[1]];
            let layout = invocation.values[&operands[2]][0];
            let stride = invocation.values[&operands[3]][0] as usize;
            for (n, &element) in matrix.iter().enumerate() {
                let (at, shift, bits) = self.matrix_element(pointer, ty, layout, stride, n);
                let mask = (1u64 << bits) - 1;
                let old = self.load(invocation, shared, at)[0];
                let new = old & !(mask << shift) | (element & mask) << shift;
                self.store(invocation, shared, at, &vec![new]);
            }
            return None;
        }
        let (ty, id, args) = (operands[0], operands[1], &operands[2..]);
        let value = |n: usize| invocation.values[&args[n]].clone();
        let result = if opcode == op::COOPERATIVE_MATRIX_LOAD {
            let pointer = invocation.pointers[&args[0]];
            let layout = invocation.values[&args[1]][0];
            let stride = invocation.values[&args[2]][0] as usize;
            let (rows, columns) = match self.ty(ty) {
                Ty::Matrix { rows, columns, .. } => (rows as usize, columns as usize),
                other => panic!("a matrix load of {other:?}"),
            };
            (0..rows * columns)
                .map(|n| {
                    let (at, shift, bits) = self.matrix_element(pointer, ty, layout, stride, n);
                    self.load(invocation, shared, at)[0] >> shift & ((1u64 << bits) - 1)
                })
                .collect()
        } else {
            // A x B + C, each element's sum exact, rounded once to the
            // result's component type.
            let (a, b, c) = (value(0), value(1), value(2));
            let a_type = invocation.value_types[&args[0]];
            let k = self.matrix_columns(a_type);
            let columns = self.matrix_columns(ty);
            let rows = a.len() / k;
            let element = |matrix: u32| match self.ty(matrix) {
                Ty::Matrix { component, .. } => component,
                _ => matrix,
            };
            let read = |bits: u64, component: u32| match self.ty(component) {
                Ty::Float { width: 16 } => f64::from(f16_to_f32(bits as u16)),
                _ => f64::from(f32::from_bits(bits as u32)),
            };
            let (a_component, b_component) =
                (element(a_type), element(invocation.value_types[&args[1]]));
            let c_component = element(invocation.value_types[&args[2]]);
            let result_component = element(ty);
            (0..rows * columns)
                .map(|n| {
                    let (row, column) = (n / columns, n % columns);
                    let sum = (0..k).fold(read(c[n], c_component), |sum, index| {
                        sum + read(a[row * k + index], a_component)
                            * read(b[index * columns + column], b_component)
                    });
                    match self.ty(result_component) {
                        Ty::Float { width: 16 } => u64::from(f64_to_f16(sum)),
                        _ => u64::from((sum as f32).to_bits()),
                    }
                })
                .collect()
        };
        Some((id, ty, result))
    }

    /// The byte offset of slot `offset` of push-constant variable
    /// `variable` (a block of scalars), if it is one.
    fn push_word(&self, variable: u32, offset: usize) -> Option<u32> {
        let &(_, pointer, _) = self
            .globals
            .iter()
            .find(|&&(id, _, class)| id == variable && class == storage::PUSH_CONSTANT)?;
        let Ty::Pointer { pointee } = self.ty(pointer) else {
            return None;
        };
        let Ty::Struct { members } = self.ty(pointee) else {
            return None;
        };
        // Slots of scalar members, in order.
        let mut slot = 0;
        for (n, &member) in members.iter().enumerate() {
            if slot == offset {
                return Some(self.member_offset(pointee, n as u32) as u32);
            }
            slot += self.size(member);
        }
        None
    }

    /// The (descriptor set, binding) of a handle's bound texture or image
    /// (not a texture pool entry).
    fn bound_image(&self, handle: &Value) -> Option<(u32, u32)> {
        let variable = *handle.first()? as u32;
        if self.is_array_variable(variable) {
            return None;
        }
        Some((
            self.sets.get(&variable).copied().unwrap_or(0),
            *self.bindings.get(&variable)?,
        ))
    }

    /// The (set, binding, element) of an image array's element: its
    /// handle is the array variable and the element's index.
    fn array_element(&self, handle: &Value) -> Option<(u32, u32, u32)> {
        let variable = *handle.first()? as u32;
        let element = *handle.get(1)? as u32;
        Some((
            self.sets.get(&variable).copied().unwrap_or(0),
            *self.bindings.get(&variable)?,
            element,
        ))
    }

    /// The sampler state of a sample through `handle`: its sampler's
    /// (words 2 and 3 of a sampled image's handle: a sampler variable or a
    /// sampler array's element), else its combined image sampler's binding,
    /// else `Inputs::sampler`.
    fn sampler_of(&self, shared: &Shared, handle: &Value) -> Sampler {
        let binding = |variable: u32| {
            Some((
                self.sets.get(&variable).copied().unwrap_or(0),
                *self.bindings.get(&variable)?,
            ))
        };
        let state = match handle.get(2..4) {
            Some(&[variable, element]) => {
                let variable = variable as u32;
                if self.is_array_variable(variable) {
                    binding(variable).and_then(|(set, binding)| {
                        shared
                            .sampler_arrays
                            .get(&(set, binding, element as u32))
                            .copied()
                    })
                } else {
                    binding(variable).and_then(|key| shared.samplers.get(&key).copied())
                }
            }
            _ => self
                .bound_image(handle)
                .and_then(|key| shared.samplers.get(&key).copied()),
        };
        state.unwrap_or(shared.sampler)
    }

    /// Whether `variable` is an array (of images or samplers).
    fn is_array_variable(&self, variable: u32) -> bool {
        self.globals.iter().any(|&(id, pointer, _)| {
            id == variable
                && matches!(self.ty(pointer), Ty::Pointer { pointee }
                    if matches!(self.ty(pointee), Ty::RuntimeArray { .. } | Ty::Array { .. }))
        })
    }

    /// An image type's dimension and arrayed flag (through a sampled
    /// image type).
    fn image_shape(&self, ty: u32) -> (u32, bool) {
        match self.ty(ty) {
            Ty::Image { dim, arrayed } => (dim, arrayed),
            Ty::SampledImage { image } => self.image_shape(image),
            _ => (1, false),
        }
    }

    fn cube_projection(&self, image_type: u32, coordinate: &[u64]) -> Option<CubeProjection> {
        (self.image_shape(image_type).0 == 3).then(|| CubeProjection::new(float3(coordinate)))
    }

    /// Integer coordinates (x, y, then z or the layer).
    fn integer_coordinates(&self, image_type: u32, coordinate: &Value) -> [i64; 3] {
        let get = |n: usize| coordinate.get(n).map_or(0, |&v| i64::from(v as u32 as i32));
        match self.image_shape(image_type) {
            (0 | 5, false) => [get(0), 0, 0],
            (0, true) => [get(0), 0, get(1)],
            (1, false) => [get(0), get(1), 0],
            _ => [get(0), get(1), get(2)],
        }
    }

    /// A read of `image`: a fetch, a sample (nearest or bilinear, clamped
    /// to the edge or repeated, by `sampler`), a gather of `component`, a
    /// storage read, or a query.
    #[allow(clippy::too_many_arguments)]
    fn image_read(
        &self,
        opcode: u16,
        image_type: u32,
        image: &Image,
        coordinate: &Value,
        component: usize,
        offset: [i64; 2],
        (sampler, linear): (Sampler, bool),
        ty: u32,
    ) -> Value {
        let (dim, arrayed) = self.image_shape(image_type);
        let size = self.size(ty);
        let words = |texel: [u32; 4]| texel.iter().take(size).map(|&w| u64::from(w)).collect();
        let float = |n: usize| {
            f64::from(f32::from_bits(
                coordinate.get(n).copied().unwrap_or(0) as u32
            ))
        };
        match opcode {
            op::IMAGE_QUERY_SIZE_LOD => {
                let mut sizes = vec![u64::from(image.width)];
                if dim != 0 && dim != 5 {
                    sizes.push(u64::from(image.height));
                }
                if dim == 2 {
                    sizes.push(u64::from(image.depth));
                }
                if arrayed {
                    sizes.push(u64::from(if dim == 3 {
                        image.layers / 6
                    } else {
                        image.layers
                    }));
                }
                sizes.truncate(size.max(1));
                sizes
            }
            op::IMAGE_QUERY_LEVELS => vec![1],
            op::IMAGE_FETCH | op::IMAGE_READ => {
                let [x, y, z] = self.integer_coordinates(image_type, coordinate);
                words(image.texel(x, y, z))
            }
            _ => {
                // Normalized coordinates; an array's layer is a float index.
                let scaled = |n: usize, extent: u32| float(n) * f64::from(extent.max(1));
                let cube = self.cube_projection(image_type, coordinate);
                let (u, v) = match cube {
                    Some(cube) => (
                        cube.uv[0] * f64::from(image.width.max(1)),
                        cube.uv[1] * f64::from(image.height.max(1)),
                    ),
                    None => (scaled(0, image.width), scaled(1, image.height)),
                };
                // An array's layer is clamped; a 3D texture's w addressed.
                let z = match (dim, arrayed) {
                    (1, true) => Some(float(2).round_ties_even() as i64),
                    (0, true) => Some(float(1).round_ties_even() as i64),
                    (2, _) => {
                        sampler.address[2].apply(scaled(2, image.depth).floor() as i64, image.depth)
                    }
                    (3, true) => Some(
                        (float(3).round_ties_even() as i64)
                            .clamp(0, i64::from((image.layers / 6).saturating_sub(1))),
                    ),
                    _ => Some(0),
                };
                // A texel by the sampler's address modes: the border's
                // outside the image where a mode clamps to it.
                let at = |i: i64, j: i64| {
                    if let Some(cube) = cube {
                        return cube.texel(
                            image,
                            z.unwrap_or(0),
                            i,
                            j,
                            linear || opcode == op::IMAGE_GATHER,
                        );
                    }
                    let u = sampler.address[0].apply(i, image.width);
                    let v = if dim == 0 {
                        Some(0)
                    } else {
                        sampler.address[1].apply(j, image.height)
                    };
                    match (u, v, z) {
                        (Some(i), Some(j), Some(z)) => image.texel(i, j, z),
                        _ => sampler.border,
                    }
                };
                let (i0, j0) = ((u - 0.5).floor() as i64, (v - 0.5).floor() as i64);
                if opcode == op::IMAGE_GATHER {
                    let (i0, j0) = (i0 + offset[0], j0 + offset[1]);
                    [(i0, j0 + 1), (i0 + 1, j0 + 1), (i0 + 1, j0), (i0, j0)]
                        .iter()
                        .map(|&(i, j)| u64::from(at(i, j)[component.min(3)]))
                        .collect()
                } else if linear {
                    // Bilinear: the four texels around the point, weighted
                    // by its fractions (as floats).
                    let (a, b) = (
                        ((u - 0.5) - (u - 0.5).floor()) as f32,
                        ((v - 0.5) - (v - 0.5).floor()) as f32,
                    );
                    let corner = |i, j| at(i, j).map(f32::from_bits);
                    let (t00, t10, t01, t11) = (
                        corner(i0, j0),
                        corner(i0 + 1, j0),
                        corner(i0, j0 + 1),
                        corner(i0 + 1, j0 + 1),
                    );
                    let texel: [u32; 4] = std::array::from_fn(|c| {
                        let top = t00[c] + (t10[c] - t00[c]) * a;
                        let bottom = t01[c] + (t11[c] - t01[c]) * a;
                        (top + (bottom - top) * b).to_bits()
                    });
                    words(texel)
                } else {
                    words(at(u.floor() as i64, v.floor() as i64))
                }
            }
        }
    }

    fn matrix_columns(&self, ty: u32) -> usize {
        match self.ty(ty) {
            Ty::Matrix { columns, .. } => columns as usize,
            other => panic!("not a matrix: {other:?}"),
        }
    }

    /// `pointer` (to an array element) moved on by `elements` elements.
    fn offset(&self, pointer: Pointer, elements: usize) -> Pointer {
        match pointer {
            Pointer::Logical {
                variable,
                offset,
                pointee,
            } => Pointer::Logical {
                variable,
                offset: offset + elements * self.size(pointee),
                pointee,
            },
            Pointer::Physical { address, pointee } => Pointer::Physical {
                address: address + (elements * self.byte_size(pointee)) as u64,
                pointee,
            },
        }
    }

    /// The pointer `base` indexed by `indices` (values).
    fn chain(&self, base: Pointer, indices: &[u64], shared: &mut Shared) -> Pointer {
        let mut pointer = base;
        for &index in indices {
            pointer = match pointer {
                Pointer::Logical {
                    variable,
                    offset,
                    pointee,
                } => {
                    let (step, element, length) = match self.ty(pointee) {
                        Ty::Struct { members } => {
                            let skip: usize = members[..index as usize]
                                .iter()
                                .map(|&member| self.size(member))
                                .sum();
                            (skip, members[index as usize], None)
                        }
                        Ty::Array { element, length } => {
                            (self.size(element) * index as usize, element, Some(length))
                        }
                        Ty::RuntimeArray { element } => {
                            (self.size(element) * index as usize, element, None)
                        }
                        Ty::Vector { component, count } => (index as usize, component, Some(count)),
                        other => panic!("an access chain into {other:?}"),
                    };
                    if length.is_some_and(|length| index >= u64::from(length)) {
                        shared.problem(format!(
                            "index {index} past an array of {} in %{variable}",
                            length.unwrap_or(0)
                        ));
                    }
                    Pointer::Logical {
                        variable,
                        offset: offset + step,
                        pointee: element,
                    }
                }
                Pointer::Physical { address, pointee } => {
                    let (step, element) = match self.ty(pointee) {
                        Ty::Struct { members } => (
                            self.member_offset(pointee, index as u32) as u64,
                            members[index as usize],
                        ),
                        Ty::Array { element, .. } | Ty::RuntimeArray { element } => {
                            (self.stride(pointee, element) as u64 * index, element)
                        }
                        Ty::Vector { component, .. } => {
                            (self.scalar_bytes(component) as u64 * index, component)
                        }
                        other => panic!("an access chain into {other:?}"),
                    };
                    Pointer::Physical {
                        address: address.wrapping_add(step),
                        pointee: element,
                    }
                }
            };
        }
        pointer
    }

    /// Runs one ordinary instruction when interleaving, otherwise runs
    /// until the invocation ends or reaches a collective.
    fn advance(&self, invocation: &mut Invocation, shared: &mut Shared, interleave: bool) {
        let start = invocation.steps;
        loop {
            if interleave && invocation.steps != start {
                return;
            }
            invocation.steps += 1;
            if invocation.steps > 1 << 28 {
                shared.problem("an invocation ran 2^28 instructions".to_string());
                invocation.done = true;
                return;
            }
            let at = invocation.at;
            let instruction = &self.body[at];
            if Self::collective(instruction.opcode) {
                return;
            }
            invocation.current = at;
            invocation.at += 1;
            let operands = &instruction.operands;
            let opcode = instruction.opcode;
            match opcode {
                op::LABEL | op::SELECTION_MERGE | op::MEMORY_BARRIER => continue,
                op::SET_MESH_OUTPUTS_EXT => {
                    let count = |n: usize| invocation.values[&operands[n]][0] as u32;
                    shared.mesh_outputs = Some((count(0), count(1)));
                    continue;
                }
                op::EMIT_MESH_TASKS_EXT => {
                    let count = |n: usize| invocation.values[&operands[n]][0] as u32;
                    shared.mesh_tasks = Some([count(0), count(1), count(2)]);
                    invocation.done = true;
                    return;
                }
                // The translation marks each guest EXIT taken with a line.
                // KILL: the invocation goes on as a helper.
                op::DEMOTE_TO_HELPER_INVOCATION => {
                    invocation.helper = true;
                    continue;
                }
                op::LINE => {
                    if self.step_file.is_some() && operands.first() == self.step_file.as_ref() {
                        invocation.step = operands.get(1).copied();
                    } else if invocation.exit.is_none() {
                        invocation.exit = operands.get(1).copied();
                    }
                    continue;
                }
                op::LOOP_MERGE => {
                    let passes = invocation.loops.entry(at).or_insert(0);
                    *passes += 1;
                    if *passes > shared.loop_limit {
                        let label = self.body[at - 1].operands[0];
                        shared.problem(format!(
                            "loop with header %{label} (instruction {at}) ran {} times in one \
                             invocation (runaway)",
                            shared.loop_limit
                        ));
                        invocation.done = true;
                        return;
                    }
                    continue;
                }
                op::VARIABLE => {
                    let Ty::Pointer { pointee } = self.ty(operands[0]) else {
                        panic!("a variable of a non-pointer type");
                    };
                    let value = match invocation.initial.get(&operands[1]) {
                        Some(value) => value.clone(),
                        None => operands.get(3).map_or_else(
                            || vec![0; self.size(pointee)],
                            |id| invocation.values[id].clone(),
                        ),
                    };
                    invocation.variables.insert(operands[1], value);
                    invocation.pointers.insert(
                        operands[1],
                        Pointer::Logical {
                            variable: operands[1],
                            offset: 0,
                            pointee,
                        },
                    );
                    continue;
                }
                op::BRANCH => {
                    invocation.at = self.labels[&operands[0]];
                    continue;
                }
                op::BRANCH_CONDITIONAL => {
                    if invocation.tainted.contains(&operands[0]) {
                        shared.problem(format!(
                            "instruction {at}: a branch depends on a shuffle from a lane not \
                             running there (undefined on a GPU)"
                        ));
                    }
                    let taken = invocation.values[&operands[0]][0] != 0;
                    invocation.at = self.labels[&operands[if taken { 1 } else { 2 }]];
                    continue;
                }
                op::SWITCH => {
                    if invocation.tainted.contains(&operands[0]) {
                        shared.problem(format!(
                            "instruction {at}: a switch depends on a shuffle from a lane not \
                             running there (undefined on a GPU)"
                        ));
                    }
                    let selector = invocation.values[&operands[0]][0] as u32;
                    let mut target = operands[1];
                    for pair in operands[2..].chunks(2) {
                        if pair[0] == selector {
                            target = pair[1];
                        }
                    }
                    invocation.at = self.labels[&target];
                    continue;
                }
                op::RETURN => {
                    invocation.done = true;
                    return;
                }
                op::UNREACHABLE => {
                    shared.problem(format!("OpUnreachable reached at instruction {at}"));
                    invocation.done = true;
                    return;
                }
                op::STORE => {
                    let pointer = invocation.pointers[&operands[0]];
                    let value = invocation.values[&operands[1]].clone();
                    if let Pointer::Logical { variable, .. } = pointer {
                        if shared.trace == Some((invocation.number, variable)) {
                            shared.traced.push((invocation.step, value.clone()));
                        }
                        if invocation.tainted.contains(&operands[1]) {
                            invocation.tainted_variables.insert(variable);
                        } else if invocation.variables.get(&variable).map(Vec::len)
                            == Some(value.len())
                        {
                            invocation.tainted_variables.remove(&variable);
                        }
                    }
                    self.store(invocation, shared, pointer, &value);
                    continue;
                }
                op::FUNCTION_CALL => panic!("the simulator does not call functions"),
                // A helper writes nothing.
                op::IMAGE_WRITE if invocation.helper => continue,
                op::IMAGE_WRITE => {
                    let coordinate = invocation.values[&operands[1]].clone();
                    let texel = invocation.values[&operands[2]].clone();
                    let image_type = invocation.value_types[&operands[0]];
                    let handle = invocation.values[&operands[0]].clone();
                    match self.bound_image(&handle) {
                        Some(key) if shared.images.contains_key(&key) => {
                            let [x, y, z] = self.integer_coordinates(image_type, &coordinate);
                            let image = shared.images.get_mut(&key).expect("checked");
                            match image.texel_mut(x, y, z) {
                                Some(target) => {
                                    for (n, slot) in target.iter_mut().enumerate() {
                                        *slot = texel.get(n).copied().unwrap_or(0) as u32;
                                    }
                                }
                                None => {
                                    let guest =
                                        invocation.step.map_or_else(String::new, |offset| {
                                            format!(" (guest {offset:#06x})")
                                        });
                                    shared.problem(format!(
                                        "image write at ({x}, {y}, {z}) outside the image at \
                                         {key:?}{guest}"
                                    ))
                                }
                            }
                        }
                        _ => shared.note("writes to images without dumped data are dropped"),
                    }
                    continue;
                }
                _ => {}
            }
            #[cfg(test)]
            if opcode == op::U_DIV {
                shared.unsigned_divisions += 1;
            }
            // Instructions with a result.
            let (ty, id, args) = (operands[0], operands[1], &operands[2..]);
            let values = &invocation.values;
            let value = |n: usize| values[&args[n]].clone();
            let result: Value = match opcode {
                // Images, samplers and sampled images: a handle, the
                // variable and the element (a texture pool's entry).
                op::LOAD
                    if matches!(
                        self.ty(ty),
                        Ty::Image { .. } | Ty::SampledImage { .. } | Ty::Sampler | Ty::Other
                    ) =>
                {
                    match invocation.pointers[&args[0]] {
                        Pointer::Logical {
                            variable, offset, ..
                        } => vec![u64::from(variable), offset as u64],
                        Pointer::Physical { .. } => vec![0, 0],
                    }
                }
                // A sampled image: the image's handle, then the sampler's.
                op::SAMPLED_IMAGE => [value(0), value(1)].concat(),
                op::IMAGE => value(0).into_iter().take(2).collect(),
                COPY_OBJECT => value(0),
                op::IS_HELPER_INVOCATION => vec![u64::from(invocation.helper)],
                op::IMAGE_SAMPLE_IMPLICIT_LOD
                | op::IMAGE_SAMPLE_EXPLICIT_LOD
                | op::IMAGE_FETCH
                | op::IMAGE_GATHER
                | op::IMAGE_READ
                | op::IMAGE_QUERY_SIZE_LOD
                | op::IMAGE_QUERY_LEVELS
                | op::IMAGE_SAMPLE_DREF_IMPLICIT_LOD
                | op::IMAGE_SAMPLE_DREF_EXPLICIT_LOD
                | op::IMAGE_DREF_GATHER
                | op::IMAGE_QUERY_LOD => {
                    self.image_access(invocation, shared, opcode, ty, args, None)
                }
                op::LOAD => {
                    let pointer = invocation.pointers[&args[0]];
                    self.load(invocation, shared, pointer)
                }
                op::ACCESS_CHAIN => {
                    let base = invocation.pointers[&args[0]];
                    let indices: Vec<u64> = args[1..].iter().map(|a| values[a][0]).collect();
                    let pointer = self.chain(base, &indices, shared);
                    invocation.pointers.insert(id, pointer);
                    continue;
                }
                // An image texel for an atomic: a word of its own (no image
                // data), starting at zero.
                op::IMAGE_TEXEL_POINTER => {
                    shared.note("image atomics act on scratch words (no image data)");
                    let Ty::Pointer { pointee } = self.ty(ty) else {
                        panic!("ImageTexelPointer to a non-pointer type");
                    };
                    invocation.variables.insert(id, vec![0]);
                    invocation.pointers.insert(
                        id,
                        Pointer::Logical {
                            variable: id,
                            offset: 0,
                            pointee,
                        },
                    );
                    continue;
                }
                op::CONVERT_U_TO_PTR => {
                    let Ty::Pointer { pointee } = self.ty(ty) else {
                        panic!("ConvertUToPtr to a non-pointer type");
                    };
                    invocation.pointers.insert(
                        id,
                        Pointer::Physical {
                            address: value(0)[0],
                            pointee,
                        },
                    );
                    continue;
                }
                op::ATOMIC_I_ADD
                | op::ATOMIC_U_MIN
                | op::ATOMIC_U_MAX
                | op::ATOMIC_S_MIN
                | op::ATOMIC_S_MAX
                | op::ATOMIC_AND
                | op::ATOMIC_OR
                | op::ATOMIC_XOR
                | op::ATOMIC_EXCHANGE
                | op::ATOMIC_F_ADD
                | op::ATOMIC_COMPARE_EXCHANGE => {
                    let pointer = invocation.pointers[&args[0]];
                    let old = self.load(invocation, shared, pointer)[0] as u32;
                    let operand = |n: usize| invocation.values[&args[n]][0] as u32;
                    let new = match opcode {
                        op::ATOMIC_I_ADD => old.wrapping_add(operand(3)),
                        op::ATOMIC_U_MIN => old.min(operand(3)),
                        op::ATOMIC_U_MAX => old.max(operand(3)),
                        op::ATOMIC_S_MIN => (old as i32).min(operand(3) as i32) as u32,
                        op::ATOMIC_S_MAX => (old as i32).max(operand(3) as i32) as u32,
                        op::ATOMIC_AND => old & operand(3),
                        op::ATOMIC_OR => old | operand(3),
                        op::ATOMIC_XOR => old ^ operand(3),
                        op::ATOMIC_EXCHANGE => operand(3),
                        op::ATOMIC_F_ADD => {
                            (f32::from_bits(old) + f32::from_bits(operand(3))).to_bits()
                        }
                        _ => {
                            // Value, then comparator, after two semantics.
                            if old == operand(5) { operand(4) } else { old }
                        }
                    };
                    self.store(invocation, shared, pointer, &vec![u64::from(new)]);
                    vec![u64::from(old)]
                }
                // The clock as a uvec2 (or u64): the steps run so far.
                op::READ_CLOCK => match self.ty(ty) {
                    Ty::Vector { .. } => {
                        vec![invocation.steps & 0xffff_ffff, invocation.steps >> 32]
                    }
                    _ => vec![invocation.steps],
                },
                // Components of the two vectors by literal index (0xffffffff:
                // undefined, here 0).
                VECTOR_SHUFFLE => {
                    let both: Value = [value(0), value(1)].concat();
                    args[2..]
                        .iter()
                        .map(|&n| both.get(n as usize).copied().unwrap_or(0))
                        .collect()
                }
                op::BITCAST => self.bitcast(invocation.value_types[&args[0]], ty, &value(0)),
                op::COMPOSITE_CONSTRUCT => args.iter().flat_map(|a| values[a].clone()).collect(),
                op::COMPOSITE_EXTRACT => {
                    // Flat: the slot of the index path (vectors and flat
                    // structs of scalars).
                    vec![value(0)[args[1] as usize]]
                }
                op::EXT_INST => {
                    assert_eq!(args[0], self.glsl, "an unknown extended instruction set");
                    let inputs: Vec<Value> = args[2..].iter().map(|a| values[a].clone()).collect();
                    self.extended(ty, args[1], &inputs)
                }
                // Two results in a struct: the low word or sum, then the high
                // word or carry (or borrow).
                I_ADD_CARRY | I_SUB_BORROW | U_MUL_EXTENDED | S_MUL_EXTENDED => {
                    let (x, y) = (value(0)[0] as u32, value(1)[0] as u32);
                    let (low, high) = match opcode {
                        I_ADD_CARRY => {
                            let (sum, carry) = x.overflowing_add(y);
                            (sum, u32::from(carry))
                        }
                        I_SUB_BORROW => {
                            let (difference, borrow) = x.overflowing_sub(y);
                            (difference, u32::from(borrow))
                        }
                        U_MUL_EXTENDED => {
                            let product = u64::from(x) * u64::from(y);
                            (product as u32, (product >> 32) as u32)
                        }
                        _ => {
                            let product = i64::from(x as i32) * i64::from(y as i32);
                            (product as u32, (product >> 32) as u32)
                        }
                    };
                    vec![u64::from(low), u64::from(high)]
                }
                _ => {
                    if let Some(missing) = args.iter().find(|a| !values.contains_key(a)) {
                        panic!(
                            "the simulator does not run opcode {opcode} (instruction {at}: operand \
                             {missing} is no value)"
                        );
                    }
                    let inputs: Vec<Value> = args.iter().map(|a| values[a].clone()).collect();
                    let operand_type = args
                        .iter()
                        .rev()
                        .find_map(|a| invocation.value_types.get(a).copied())
                        .unwrap_or(ty);
                    self.arithmetic(opcode, ty, operand_type, &inputs)
                }
            };
            self.check(ty, &result);
            // The page count, and the comparison with it that finds a page
            // outside the table.
            match opcode {
                op::LOAD => {
                    if let Some(Pointer::Logical {
                        variable, offset, ..
                    }) = invocation.pointers.get(&args[0])
                        && self.push_word(*variable, *offset)
                            == Some(echora_shader_abi::PUSH_PAGE_TABLE_OFFSET + 12)
                    {
                        invocation.page_counts.insert(id);
                    }
                }
                op::U_CONVERT if invocation.page_counts.contains(&args[0]) => {
                    invocation.page_counts.insert(id);
                }
                op::U_GREATER_THAN
                    if invocation.page_counts.contains(&args[0]) && result == [0] =>
                {
                    if let Some((_, first, _)) = shared.page_table {
                        let relative = invocation.values[&args[1]][0];
                        let page = relative.wrapping_add(first);
                        *shared.unmapped_pages.entry(page).or_insert(0) += 1;
                    }
                }
                _ => {}
            }
            let undefined = if opcode == op::LOAD {
                matches!(invocation.pointers.get(&args[0]), Some(Pointer::Logical { variable, .. })
                    if invocation.tainted_variables.contains(variable))
            } else if opcode == op::SELECT && args.len() == 3 {
                // The operand chosen (a scalar condition) decides.
                let chosen = match invocation.values.get(&args[0]) {
                    Some(condition) if condition.len() == 1 && condition[0] != 0 => args[1],
                    Some(condition) if condition.len() == 1 => args[2],
                    _ => 0,
                };
                invocation.tainted.contains(&args[0])
                    || if chosen == 0 {
                        args[1..].iter().any(|a| invocation.tainted.contains(a))
                    } else {
                        invocation.tainted.contains(&chosen)
                    }
            } else {
                args.iter().any(|a| invocation.tainted.contains(a))
                    || self.undefined_math(opcode, ty, args, &invocation.values)
            };
            if undefined {
                invocation.tainted.insert(id);
            } else {
                invocation.tainted.remove(&id);
            }
            let site = Some((invocation.step, opcode, invocation.current));
            let (nan, infinite) = self.nonfinite(ty, &result);
            if nan && invocation.first_nan.is_none() {
                invocation.first_nan = site;
            }
            if infinite && invocation.first_infinite.is_none() {
                invocation.first_infinite = site;
            }
            invocation.values.insert(id, result);
            invocation.value_types.insert(id, ty);
        }
    }

    /// Whether a float result holds a NaN, and whether an Inf.
    fn nonfinite(&self, ty: u32, value: &Value) -> (bool, bool) {
        let (exponent, shift) = match self.scalar(ty) {
            Ty::Float { width: 16 } => (0x1f, 10),
            Ty::Float { width: 32 } => (0xff, 23),
            Ty::Float { width: 64 } => (0x7ff, 52),
            _ => return (false, false),
        };
        let mantissa = (1u64 << shift) - 1;
        let special = |component: u64| component >> shift & exponent == exponent;
        (
            value
                .iter()
                .any(|&component| special(component) && component & mantissa != 0),
            value
                .iter()
                .any(|&component| special(component) && component & mantissa == 0),
        )
    }

    /// The bits of `value` (of type `from`) as type `to`.
    fn bitcast(&self, from: u32, to: u32, value: &Value) -> Value {
        let width = |ty: u32| match self.scalar(ty) {
            Ty::Int { width, .. } | Ty::Float { width } => width,
            _ => 32,
        };
        let (from_width, to_width) = (width(from), width(to));
        let mut bits: u128 = 0;
        for (n, &component) in value.iter().enumerate() {
            bits |= u128::from(component) << (n as u32 * from_width);
        }
        let total = value.len() as u32 * from_width;
        (0..total / to_width)
            .map(|n| (bits >> (n * to_width) & ((1u128 << to_width) - 1)) as u64)
            .collect()
    }

    /// A result's components fit its type.
    fn check(&self, ty: u32, value: &Value) {
        let width = match self.scalar(ty) {
            Ty::Bool => 1,
            Ty::Int { width, .. } | Ty::Float { width } => width,
            _ => return,
        };
        for &component in value {
            assert!(
                width == 64 || component >> width == 0,
                "a {width}-bit result with bits beyond it"
            );
        }
    }

    fn arithmetic(&self, opcode: u16, ty: u32, operand: u32, inputs: &[Value]) -> Value {
        let scalar = self.scalar(ty);
        let width = match scalar {
            Ty::Int { width, .. } | Ty::Float { width } => width,
            _ => 32,
        };
        // Half operands: computed exactly in f64, rounded once.
        if matches!(self.scalar(operand), Ty::Float { width: 16 })
            && !matches!(opcode, F_CONVERT | op::SELECT)
        {
            return self.half_arithmetic(opcode, ty, inputs);
        }
        let mask = if width == 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let operand_width = match self.scalar(operand) {
            Ty::Int { width, .. } | Ty::Float { width } => width,
            _ => 32,
        };
        if (matches!(scalar, Ty::Float { width: 64 })
            || matches!(self.scalar(operand), Ty::Float { width: 64 }))
            && !matches!(opcode, op::BITCAST | op::SELECT)
        {
            return self.double_arithmetic(opcode, width, operand, inputs);
        }
        let lanes = inputs.first().map_or(1, Vec::len);
        let mut result = Vec::with_capacity(lanes);
        let flush = self.flush32.get();
        for lane in 0..lanes {
            let x = |n: usize| inputs[n][lane.min(inputs[n].len() - 1)];
            let f = |n: usize| flushed(f32::from_bits(x(n) as u32), flush);
            let i = |n: usize| x(n) as u32 as i32;
            // An operand as a signed integer of its own width.
            let signed = |value: u64| -> i64 {
                if operand_width == 64 {
                    value as i64
                } else {
                    i64::from(value as u32 as i32)
                }
            };
            let fb = |v: f32| u64::from(flushed(v, flush).to_bits());
            let b = |v: bool| u64::from(v);
            let value = match opcode {
                op::I_ADD => x(0).wrapping_add(x(1)) & mask,
                op::I_SUB => x(0).wrapping_sub(x(1)) & mask,
                op::I_MUL => x(0).wrapping_mul(x(1)) & mask,
                op::U_DIV => {
                    assert!(x(1) != 0, "UDiv by zero (undefined)");
                    x(0) / x(1)
                }
                op::S_NEGATE => x(0).wrapping_neg() & mask,
                op::BITWISE_AND => x(0) & x(1),
                op::BITWISE_OR => x(0) | x(1),
                op::BITWISE_XOR => x(0) ^ x(1),
                op::NOT => !x(0) & mask,
                op::SHIFT_LEFT_LOGICAL => {
                    assert!(
                        x(1) < u64::from(width),
                        "a shift by {} of {width} bits",
                        x(1)
                    );
                    (x(0) << x(1)) & mask
                }
                op::SHIFT_RIGHT_LOGICAL => {
                    assert!(
                        x(1) < u64::from(width),
                        "a shift by {} of {width} bits",
                        x(1)
                    );
                    x(0) >> x(1)
                }
                op::SHIFT_RIGHT_ARITHMETIC => {
                    assert!(
                        x(1) < u64::from(width),
                        "a shift by {} of {width} bits",
                        x(1)
                    );
                    let signed = ((x(0) << (64 - width)) as i64) >> (64 - width);
                    ((signed >> x(1)) as u64) & mask
                }
                op::BIT_REVERSE => u64::from((x(0) as u32).reverse_bits()),
                op::BIT_COUNT => u64::from((x(0) as u32).count_ones()),
                op::BIT_FIELD_U_EXTRACT | op::BIT_FIELD_S_EXTRACT => {
                    let (offset, count) = (x(1), x(2));
                    assert!(offset + count <= 32, "a bit field past the word");
                    if count == 0 {
                        0
                    } else {
                        let field = (x(0) >> offset) & ((1u64 << count) - 1);
                        if opcode == op::BIT_FIELD_S_EXTRACT && field >> (count - 1) & 1 == 1 {
                            (field | !((1u64 << count) - 1)) & mask
                        } else {
                            field
                        }
                    }
                }
                201 => {
                    let (offset, count) = (x(2), x(3));
                    assert!(offset + count <= 32, "a bit field past the word");
                    let field = ((1u64 << count) - 1) << offset;
                    (x(0) & !field | (x(1) << offset) & field) & mask
                }
                op::SELECT => {
                    if inputs[0][lane.min(inputs[0].len() - 1)] != 0 {
                        x(1)
                    } else {
                        x(2)
                    }
                }
                op::I_EQUAL | op::LOGICAL_EQUAL => b(x(0) == x(1)),
                op::I_NOT_EQUAL | op::LOGICAL_NOT_EQUAL => b(x(0) != x(1)),
                op::U_LESS_THAN => b(x(0) < x(1)),
                op::U_LESS_THAN_EQUAL => b(x(0) <= x(1)),
                op::U_GREATER_THAN => b(x(0) > x(1)),
                op::U_GREATER_THAN_EQUAL => b(x(0) >= x(1)),
                op::S_LESS_THAN => b(signed(x(0)) < signed(x(1))),
                op::S_LESS_THAN_EQUAL => b(signed(x(0)) <= signed(x(1))),
                op::S_GREATER_THAN => b(signed(x(0)) > signed(x(1))),
                op::S_GREATER_THAN_EQUAL => b(signed(x(0)) >= signed(x(1))),
                op::LOGICAL_AND => b(x(0) != 0 && x(1) != 0),
                op::LOGICAL_OR => b(x(0) != 0 || x(1) != 0),
                op::LOGICAL_NOT => b(x(0) == 0),
                op::BITCAST => x(0),
                op::U_CONVERT => x(0) & mask,
                op::S_CONVERT => {
                    let signed = (x(0) as u32 as i32) as i64 as u64;
                    signed & mask
                }
                op::F_ADD => fb(f(0) + f(1)),
                op::F_SUB => fb(f(0) - f(1)),
                op::F_MUL => fb(f(0) * f(1)),
                op::F_DIV => fb(f(0) / f(1)),
                op::F_NEGATE => fb(-f(0)),
                op::IS_NAN => b(f(0).is_nan()),
                op::IS_INF => b(f(0).is_infinite()),
                op::F_ORD_EQUAL => b(f(0) == f(1)),
                op::F_ORD_NOT_EQUAL => b(!f(0).is_nan() && !f(1).is_nan() && f(0) != f(1)),
                op::F_ORD_LESS_THAN => b(f(0) < f(1)),
                op::F_ORD_LESS_THAN_EQUAL => b(f(0) <= f(1)),
                op::F_ORD_GREATER_THAN => b(f(0) > f(1)),
                op::F_ORD_GREATER_THAN_EQUAL => b(f(0) >= f(1)),
                // Unordered (either NaN) or equal.
                op::F_UNORD_EQUAL => b(f(0).is_nan() || f(1).is_nan() || f(0) == f(1)),
                op::F_UNORD_NOT_EQUAL => b(f(0) != f(1)),
                op::F_UNORD_LESS_THAN => b(!(f(0) >= f(1))),
                op::F_UNORD_LESS_THAN_EQUAL => b(!(f(0) > f(1))),
                op::F_UNORD_GREATER_THAN => b(!(f(0) <= f(1))),
                op::F_UNORD_GREATER_THAN_EQUAL => b(!(f(0) < f(1))),
                // To the result's width (32 or 64 bits); out of range is
                // undefined in SPIR-V.
                op::CONVERT_F_TO_U => {
                    let v = f(0);
                    let end = if width == 64 {
                        18_446_744_073_709_551_616.0
                    } else {
                        4_294_967_296.0
                    };
                    assert!(v.is_finite() && v > -1.0 && v < end, "ConvertFToU of {v}");
                    if width == 64 {
                        v as u64
                    } else {
                        u64::from(v as u32)
                    }
                }
                op::CONVERT_F_TO_S => {
                    let v = f(0);
                    let end = if width == 64 {
                        9_223_372_036_854_775_808.0
                    } else {
                        2_147_483_648.0
                    };
                    assert!(
                        v.is_finite() && (-end..end).contains(&v),
                        "ConvertFToS of {v}"
                    );
                    if width == 64 {
                        v as i64 as u64
                    } else {
                        u64::from(v as i32 as u32)
                    }
                }
                op::CONVERT_U_TO_F => fb(x(0) as u32 as f32),
                op::CONVERT_S_TO_F => fb(i(0) as f32),
                F_CONVERT => match width {
                    16 => u64::from(f32_to_f16(f(0))),
                    _ => fb(f16_to_f32(x(0) as u16)),
                },
                _ => panic!("the interpreter has no opcode {opcode}"),
            };
            result.push(value);
        }
        if matches!(opcode, op::SELECT) && inputs[0].len() == 1 {
            // A scalar condition picks whole vectors.
            return if inputs[0][0] != 0 {
                inputs[1].clone()
            } else {
                inputs[2].clone()
            };
        }
        result
    }

    /// An operation on or to 64-bit floats (a 32-bit float operand or
    /// result, as `arithmetic`'s, flushed by `Inputs::flush_denormals32`).
    fn double_arithmetic(&self, opcode: u16, width: u32, operand: u32, inputs: &[Value]) -> Value {
        let flush = self.flush32.get();
        let operand_float = match self.scalar(operand) {
            Ty::Float { width } => Some(width),
            _ => None,
        };
        let lanes = inputs.first().map_or(1, Vec::len);
        (0..lanes)
            .map(|lane| {
                let x = |n: usize| inputs[n][lane.min(inputs[n].len() - 1)];
                let d = |n: usize| match operand_float {
                    Some(64) => f64::from_bits(x(n)),
                    _ => f64::from(flushed(f32::from_bits(x(n) as u32), flush)),
                };
                let out = |v: f64| {
                    if width == 64 {
                        v.to_bits()
                    } else {
                        u64::from(flushed(v as f32, flush).to_bits())
                    }
                };
                let b = |v: bool| u64::from(v);
                match opcode {
                    op::F_ADD => out(d(0) + d(1)),
                    op::F_SUB => out(d(0) - d(1)),
                    op::F_MUL => out(d(0) * d(1)),
                    op::F_DIV => out(d(0) / d(1)),
                    op::F_NEGATE => out(-d(0)),
                    F_CONVERT => out(d(0)),
                    op::CONVERT_U_TO_F => out(f64::from(x(0) as u32)),
                    op::CONVERT_S_TO_F => out(f64::from(x(0) as u32 as i32)),
                    op::CONVERT_F_TO_U => {
                        let v = d(0);
                        assert!(
                            v.is_finite() && v > -1.0 && v < 4_294_967_296.0,
                            "ConvertFToU of {v}"
                        );
                        u64::from(v as u32)
                    }
                    op::IS_NAN => b(d(0).is_nan()),
                    op::IS_INF => b(d(0).is_infinite()),
                    op::F_ORD_EQUAL => b(d(0) == d(1)),
                    op::F_ORD_NOT_EQUAL => b(!d(0).is_nan() && !d(1).is_nan() && d(0) != d(1)),
                    op::F_ORD_LESS_THAN => b(d(0) < d(1)),
                    op::F_ORD_LESS_THAN_EQUAL => b(d(0) <= d(1)),
                    op::F_ORD_GREATER_THAN => b(d(0) > d(1)),
                    op::F_ORD_GREATER_THAN_EQUAL => b(d(0) >= d(1)),
                    _ => panic!("the interpreter has no 64-bit float opcode {opcode}"),
                }
            })
            .collect()
    }

    fn half_arithmetic(&self, opcode: u16, ty: u32, inputs: &[Value]) -> Value {
        let lanes = inputs[0].len();
        let half_result = matches!(self.scalar(ty), Ty::Float { width: 16 });
        (0..lanes)
            .map(|lane| {
                let h = |n: usize| f64::from(f16_to_f32(inputs[n][lane] as u16));
                let b = |v: bool| u64::from(v);
                let r = |v: f64| u64::from(f64_to_f16(v));
                let value = match opcode {
                    op::F_ADD => r(h(0) + h(1)),
                    op::F_SUB => r(h(0) - h(1)),
                    op::F_MUL => r(h(0) * h(1)),
                    op::F_NEGATE => r(-h(0)),
                    op::IS_NAN => b(h(0).is_nan()),
                    op::IS_INF => b(h(0).is_infinite()),
                    op::F_ORD_EQUAL => b(h(0) == h(1)),
                    op::F_ORD_LESS_THAN => b(h(0) < h(1)),
                    op::F_ORD_LESS_THAN_EQUAL => b(h(0) <= h(1)),
                    op::F_ORD_GREATER_THAN => b(h(0) > h(1)),
                    op::F_ORD_GREATER_THAN_EQUAL => b(h(0) >= h(1)),
                    op::F_ORD_NOT_EQUAL => b(!h(0).is_nan() && !h(1).is_nan() && h(0) != h(1)),
                    op::F_UNORD_NOT_EQUAL => b(h(0) != h(1)),
                    op::F_UNORD_LESS_THAN => b(!(h(0) >= h(1))),
                    op::F_UNORD_GREATER_THAN => b(!(h(0) <= h(1))),
                    op::F_UNORD_EQUAL => b(h(0).is_nan() || h(1).is_nan() || h(0) == h(1)),
                    op::F_UNORD_LESS_THAN_EQUAL => b(!(h(0) > h(1))),
                    op::F_UNORD_GREATER_THAN_EQUAL => b(!(h(0) < h(1))),
                    op::SELECT => unreachable!("handled with whole values"),
                    _ => panic!("the interpreter has no half opcode {opcode}"),
                };
                let _ = half_result;
                value
            })
            .collect()
    }

    fn extended(&self, ty: u32, instruction: u32, inputs: &[Value]) -> Value {
        let lanes = inputs[0].len();
        let half = matches!(self.scalar(ty), Ty::Float { width: 16 });
        let mut result = Vec::new();
        if instruction == glsl::UNPACK_HALF_2X16 {
            let word = inputs[0][0] as u32;
            return vec![
                u64::from(f16_to_f32(word as u16).to_bits()),
                u64::from(f16_to_f32((word >> 16) as u16).to_bits()),
            ];
        }
        if instruction == glsl::PACK_HALF_2X16 {
            let low = f32_to_f16(f32::from_bits(inputs[0][0] as u32));
            let high = f32_to_f16(f32::from_bits(inputs[0][1] as u32));
            return vec![u64::from(low) | u64::from(high) << 16];
        }
        if half {
            return (0..lanes)
                .map(|lane| {
                    let h = |n: usize| f64::from(f16_to_f32(inputs[n][lane] as u16));
                    let r = |v: f64| u64::from(f64_to_f16(v));
                    match instruction {
                        // Fused: the exact a * b + c, rounded once.
                        glsl::FMA => r(h(0) * h(1) + h(2)),
                        glsl::F_ABS => r(h(0).abs()),
                        glsl::N_MIN => r(h(0).min(h(1))),
                        glsl::N_MAX => r(h(0).max(h(1))),
                        glsl::F_CLAMP | glsl::F_MIN | glsl::F_MAX => {
                            assert!(
                                (0..inputs.len()).all(|n| !h(n).is_nan()),
                                "FMin/FMax/FClamp of NaN (undefined)"
                            );
                            match instruction {
                                glsl::F_MIN => r(h(0).min(h(1))),
                                glsl::F_MAX => r(h(0).max(h(1))),
                                _ => r(h(0).max(h(1)).min(h(2))),
                            }
                        }
                        _ => panic!(
                            "the interpreter has no half GLSL.std.450 instruction {instruction}"
                        ),
                    }
                })
                .collect();
        }
        if matches!(self.scalar(ty), Ty::Float { width: 64 }) {
            return (0..lanes)
                .map(|lane| {
                    let d = |n: usize| f64::from_bits(inputs[n][lane.min(inputs[n].len() - 1)]);
                    match instruction {
                        glsl::F_ABS => d(0).abs().to_bits(),
                        glsl::N_MIN => d(0).min(d(1)).to_bits(),
                        glsl::ROUND_EVEN => d(0).round_ties_even().to_bits(),
                        glsl::FMA => d(0).mul_add(d(1), d(2)).to_bits(),
                        _ => panic!(
                            "the interpreter has no 64-bit GLSL.std.450 instruction {instruction}"
                        ),
                    }
                })
                .collect();
        }
        let flush = self.flush32.get();
        for lane in 0..lanes {
            let x = |n: usize| inputs[n][lane.min(inputs[n].len() - 1)] as u32;
            let f = |n: usize| flushed(f32::from_bits(x(n)), flush);
            let fb = |v: f32| u64::from(flushed(v, flush).to_bits());
            let value = match instruction {
                glsl::ROUND_EVEN => fb(f(0).round_ties_even()),
                glsl::TRUNC => fb(f(0).trunc()),
                glsl::FLOOR => fb(f(0).floor()),
                glsl::CEIL => fb(f(0).ceil()),
                glsl::F_ABS => fb(f(0).abs()),
                glsl::S_ABS => u64::from((x(0) as i32).wrapping_abs() as u32),
                glsl::FMA => fb(f(0).mul_add(f(1), f(2))),
                glsl::SQRT => fb(f(0).sqrt()),
                glsl::INVERSE_SQRT => fb(1.0 / f(0).sqrt()),
                glsl::EXP2 => fb(f(0).exp2()),
                glsl::SIN => fb(f(0).sin()),
                glsl::COS => fb(f(0).cos()),
                glsl::TANH => fb(f(0).tanh()),
                glsl::LOG2 => fb(f(0).log2()),
                glsl::U_MIN => u64::from(x(0).min(x(1))),
                glsl::U_MAX => u64::from(x(0).max(x(1))),
                glsl::S_MIN => u64::from((x(0) as i32).min(x(1) as i32) as u32),
                glsl::S_MAX => u64::from((x(0) as i32).max(x(1) as i32) as u32),
                glsl::F_MIN | glsl::F_MAX | glsl::F_CLAMP => {
                    assert!(
                        (0..inputs.len()).all(|n| !f(n).is_nan()),
                        "FMin/FMax/FClamp of NaN (undefined)"
                    );
                    match instruction {
                        glsl::F_MIN => fb(f(0).min(f(1))),
                        glsl::F_MAX => fb(f(0).max(f(1))),
                        _ => fb(f(0).max(f(1)).min(f(2))),
                    }
                }
                glsl::N_MIN => fb(f(0).min(f(1))),
                glsl::N_MAX => fb(f(0).max(f(1))),
                glsl::FIND_U_MSB => u64::from(if x(0) == 0 {
                    u32::MAX
                } else {
                    31 - x(0).leading_zeros()
                }),
                glsl::FIND_S_MSB => {
                    let v = x(0) as i32;
                    let v = if v < 0 { !v } else { v } as u32;
                    u64::from(if v == 0 {
                        u32::MAX
                    } else {
                        31 - v.leading_zeros()
                    })
                }
                _ => panic!("the simulator does not run GLSL.std.450 instruction {instruction}"),
            };
            result.push(value);
        }
        result
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::compute::{Layout, translate_with_registers};
    use crate::decode::decode;

    const EXIT: u128 = 0x94d | 7 << 12 | 7 << 87;

    /// A word with `fields` (bit offset, width, value) set and a PT guard.
    fn word(fields: &[(u32, u32, u128)]) -> u128 {
        let mut raw = 7u128 << 12;
        for &(offset, _, value) in fields {
            raw |= value << offset;
        }
        raw
    }

    /// MOV Rd, value.
    fn mov(d: u128, value: u32) -> u128 {
        word(&[
            (0, 12, 0x802),
            (16, 8, d),
            (32, 32, u128::from(value)),
            (72, 4, 0xf),
        ])
    }

    /// Runs `words` (after MOVs of `inputs` into R0..): the general
    /// registers' and predicates' final values.
    fn run(inputs: &[u32], words: &[u128]) -> (HashMap<u8, u32>, HashMap<u8, bool>) {
        let mut program: Vec<u128> = inputs
            .iter()
            .enumerate()
            .map(|(n, &value)| mov(n as u128, value))
            .collect();
        program.extend_from_slice(words);
        program.push(EXIT);
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, predicates) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        let variables = Machine::new(&translated.spirv).run(&HashMap::new());
        let registers = registers
            .iter()
            .map(|(&n, variable)| (n, variables[variable][0] as u32))
            .collect();
        let predicates = predicates
            .iter()
            .map(|(&n, variable)| (n, variables[variable][0] != 0))
            .collect();
        (registers, predicates)
    }

    #[test]
    fn multiply_add_extended_consumes_the_carry_predicate() {
        // LEA R5, P0, R0, R2, 0. The following IMAD.X builds the high word
        // of the same address from R1 and P0.
        let lea = word(&[
            (0, 12, 0x211),
            (16, 8, 5),
            (24, 8, 0),
            (32, 8, 2),
            (64, 8, 255),
            (81, 3, 0),
        ]);
        let imad_negated = |opcode, target, a, b, c, carry, negated| {
            word(&[
                (0, 12, opcode),
                (16, 8, target),
                (24, 8, a),
                (32, 8, b),
                (64, 8, c),
                (74, 1, 1),
                (75, 1, negated),
                (81, 3, 7),
                (87, 4, carry),
            ])
        };
        let imad = |opcode, target, a, b, c, carry| imad_negated(opcode, target, a, b, c, carry, 0);
        for (low, high, offset, a, b) in [
            (0, 2, 8, 13, 17),
            (u32::MAX, 2, 8, 0, 17),
            (u32::MAX, u32::MAX, 8, 0, 17),
            (u32::MAX, u32::MAX, 0, u32::MAX, u32::MAX),
        ] {
            let (r, predicates) = run(
                &[low, high, offset, a, b],
                &[
                    lea,
                    imad(0x224, 6, 255, 255, 1, 0),
                    imad(0x224, 7, 255, 255, 1, 8),
                    imad(0x225, 8, 3, 4, 0, 0),
                    imad(0x227, 10, 3, 4, 0, 0),
                    // IMAD.X R11, RZ, RZ, ~R1, P0: a negated addend of the
                    // chain is inverted, not negated.
                    imad_negated(0x224, 11, 255, 255, 1, 0, 1),
                ],
            );
            let (low_sum, carry) = low.overflowing_add(offset);
            assert_eq!(r[&5], low_sum);
            assert_eq!(predicates[&0], carry);
            assert_eq!(r[&6], high.wrapping_add(u32::from(carry)));
            assert_eq!(r[&7], high.wrapping_add(u32::from(!carry)));
            let result = (u64::from(a) * u64::from(b))
                .wrapping_add(u64::from(high) << 32 | u64::from(low))
                .wrapping_add(u64::from(carry));
            assert_eq!(r[&8], result as u32);
            assert_eq!(r[&9], (result >> 32) as u32);
            assert_eq!(r[&10], r[&9]);
            assert_eq!(r[&11], (!high).wrapping_add(u32::from(carry)), "IMAD.X ~c");
        }
    }

    /// Deterministic test values: edge cases, then a linear congruential
    /// sequence.
    fn values(count: usize) -> Vec<u32> {
        let mut list = vec![0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 0x1234_5678];
        let mut state = 0x9e37_79b9u32;
        while list.len() < count {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            list.push(state);
        }
        list
    }

    #[test]
    fn integer_adds_multiplies_and_logic_match_the_hardware() {
        let list = values(24);
        for window in list.windows(3) {
            let (a, b, c) = (window[0], window[1], window[2]);
            // IADD3 R3, R0, -R1, R2
            let (r, _) = run(
                &[a, b, c],
                &[word(&[
                    (0, 12, 0x210),
                    (16, 8, 3),
                    (24, 8, 0),
                    (32, 8, 1),
                    (63, 1, 1),
                    (64, 8, 2),
                    (77, 3, 7),
                    (81, 3, 7),
                    (84, 3, 7),
                    (87, 3, 7),
                ])],
            );
            assert_eq!(
                r[&3],
                a.wrapping_sub(b).wrapping_add(c),
                "IADD3 {a:#x} {b:#x} {c:#x}"
            );
            // IMAD R3, R0, R1, R2
            let (r, _) = run(
                &[a, b, c],
                &[word(&[
                    (0, 12, 0x224),
                    (16, 8, 3),
                    (24, 8, 0),
                    (32, 8, 1),
                    (64, 8, 2),
                ])],
            );
            assert_eq!(r[&3], a.wrapping_mul(b).wrapping_add(c), "IMAD");
            // LOP3.LUT R3, R0, R1, R2 for some tables (PT result)
            for lut in [0x96u32, 0xe8, 0xca, 0x3c, 0x80, 0xfe, 0x01, 0x5a] {
                let (r, _) = run(
                    &[a, b, c],
                    &[word(&[
                        (0, 12, 0x212),
                        (16, 8, 3),
                        (24, 8, 0),
                        (32, 8, 1),
                        (64, 8, 2),
                        (72, 8, u128::from(lut)),
                        (81, 3, 7),
                    ])],
                );
                let expected = (0..32).fold(0u32, |out, k| {
                    let index = (a >> k & 1) << 2 | (b >> k & 1) << 1 | (c >> k & 1);
                    out | (lut >> index & 1) << k
                });
                assert_eq!(r[&3], expected, "LOP3 {lut:#x}");
            }
            // ISETP.{LT,GE}.{U32,S32}.AND P0, PT, R0, R1, PT
            for (compare, signed) in [(1u128, false), (6, false), (1, true), (6, true)] {
                let (_, p) = run(
                    &[a, b],
                    &[word(&[
                        (0, 12, 0x20c),
                        (24, 8, 0),
                        (32, 8, 1),
                        (73, 1, u128::from(signed)),
                        (76, 3, compare),
                        (81, 3, 0),
                        (84, 3, 7),
                        (87, 3, 7),
                    ])],
                );
                let less = if signed {
                    (a as i32) < (b as i32)
                } else {
                    a < b
                };
                let expected = if compare == 1 { less } else { !less };
                assert_eq!(p[&0], expected, "ISETP {compare} {signed} {a:#x} {b:#x}");
            }
        }
    }

    #[test]
    fn carries_wide_compares_and_lea_match_nak_s_hardware_checked_folds() {
        // NAK's `fold` for IADD3, IADD3.X, ISETP and LEA(.X) (ir.rs), which
        // its hw_tests check against a GPU, with its SM70 encodings.
        let mut state = 0x2545_f491u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        // ISETP.NE.U32.AND P(p), PT, R(a), RZ, PT: P = R != 0.
        let nonzero = |p: u128, a: u128| {
            word(&[
                (0, 12, 0x20c),
                (24, 8, a),
                (32, 8, 255),
                (68, 3, 7),
                (76, 3, 5),
                (81, 3, p),
                (84, 3, 7),
                (87, 3, 7),
            ])
        };
        let edges = [0u32, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff];
        for round in 0..48u32 {
            let mut pick = || {
                let n = next();
                if n % 4 == 0 {
                    edges[(n >> 8) as usize % edges.len()]
                } else {
                    next()
                }
            };
            let (a, b, c) = (pick(), pick(), pick());
            let flags = next();
            // IADD3 R3, (-)R0, (-)R1, (-)R2 with both carry outputs (P0,
            // P1); a and b not both negated.
            let negate = [
                flags & 1 != 0,
                flags & 2 != 0 && flags & 1 == 0,
                flags & 4 != 0,
            ];
            let iadd3 = word(&[
                (0, 12, 0x210),
                (16, 8, 3),
                (24, 8, 0),
                (32, 8, 1),
                (63, 1, u128::from(negate[1])),
                (64, 8, 2),
                (72, 1, u128::from(negate[0])),
                (75, 1, u128::from(negate[2])),
                (77, 3, 7),
                (80, 1, 1),
                (81, 3, 0),
                (84, 3, 1),
                (87, 3, 7),
                (90, 1, 1),
            ]);
            let sum: u64 = [a, b, c]
                .iter()
                .zip(negate)
                .map(|(&x, n)| if n { u64::from(!x) + 1 } else { u64::from(x) })
                .sum();
            let (r, p) = run(&[a, b, c], &[iadd3]);
            let label = format!("IADD3 {a:#x} {b:#x} {c:#x} negate {negate:?}");
            assert_eq!(r[&3], sum as u32, "{label}");
            assert_eq!(p[&0], sum >= 1 << 32, "{label}");
            assert_eq!(p[&1], sum >= 2 << 32, "{label}");
            // IADD3.X R3, (~)R0, (~)R1, (~)R2, P2, P3 (P2 = R4 != 0, P3 =
            // R5 != 0), both carry outputs.
            let (carry0, carry1) = (flags & 8 != 0, flags & 16 != 0);
            let invert = [
                flags & 32 != 0,
                flags & 64 != 0 && flags & 32 == 0,
                flags & 128 != 0,
            ];
            let iadd3x = word(&[
                (0, 12, 0x210),
                (16, 8, 3),
                (24, 8, 0),
                (32, 8, 1),
                (63, 1, u128::from(invert[1])),
                (64, 8, 2),
                (72, 1, u128::from(invert[0])),
                (74, 1, 1),
                (75, 1, u128::from(invert[2])),
                (77, 3, 3),
                (81, 3, 0),
                (84, 3, 1),
                (87, 3, 2),
            ]);
            let sum: u64 = [a, b, c]
                .iter()
                .zip(invert)
                .map(|(&x, n)| u64::from(if n { !x } else { x }))
                .sum::<u64>()
                + u64::from(carry0)
                + u64::from(carry1);
            let (r, p) = run(
                &[a, b, c, 0, u32::from(carry0), u32::from(carry1)],
                &[nonzero(2, 4), nonzero(3, 5), iadd3x],
            );
            let label =
                format!("IADD3.X {a:#x} {b:#x} {c:#x} invert {invert:?} carries {carry0} {carry1}");
            assert_eq!(r[&3], sum as u32, "{label}");
            assert_eq!(p[&0], sum >= 1 << 32, "{label}");
            assert_eq!(p[&1], sum >= 2 << 32, "{label}");
            // ISETP.cmp(.S32)(.EX).set P0, PT, R0, R1, P2 (accumulator, R4
            // != 0), P3 (low compare, R5 != 0). With .EX, equal (high)
            // words take the low compare.
            let (x, y) = if round % 3 == 0 { (a, a) } else { (a, b) };
            for code in 0..8u32 {
                let signed = flags >> (8 + code) & 1 != 0;
                let ex = flags >> (16 + code) & 1 != 0;
                let set = (flags >> (24 + code % 4)) % 3;
                let (accumulate, low) = (next() & 1 != 0, next() & 1 != 0);
                let isetp = word(&[
                    (0, 12, 0x20c),
                    (24, 8, 0),
                    (32, 8, 1),
                    (68, 3, 3),
                    (72, 1, u128::from(ex)),
                    (73, 1, u128::from(signed)),
                    (74, 2, u128::from(set)),
                    (76, 3, u128::from(code)),
                    (81, 3, 0),
                    (84, 3, 7),
                    (87, 3, 2),
                ]);
                let ordering = if signed {
                    (x as i32).cmp(&(y as i32))
                } else {
                    x.cmp(&y)
                };
                use std::cmp::Ordering::{Equal, Greater, Less};
                let compare = match code {
                    0 => false,
                    1 => ordering == Less,
                    2 => ordering == Equal,
                    3 => ordering != Greater,
                    4 => ordering == Greater,
                    5 => ordering != Equal,
                    6 => ordering != Less,
                    _ => true,
                };
                let compare = if ex && x == y && !matches!(code, 0 | 7) {
                    low
                } else {
                    compare
                };
                let expected = match set {
                    0 => compare && accumulate,
                    1 => compare || accumulate,
                    _ => compare != accumulate,
                };
                let (_, p) = run(
                    &[x, y, 0, 0, u32::from(accumulate), u32::from(low)],
                    &[nonzero(2, 4), nonzero(3, 5), isetp],
                );
                assert_eq!(
                    p[&0], expected,
                    "ISETP code {code} signed {signed} ex {ex} set {set} {x:#x} {y:#x} \
                     accumulate {accumulate} low {low}"
                );
            }
            // LEA(.HI) R3, P0, R0, (-)R1, R2 (high word), shift, with the
            // shifted value or b negated (not both); LEA.HI.X with ~ and a
            // carry in (P2).
            for x_form in [false, true] {
                let shift = next() % 32;
                let high = next() & 1 != 0;
                let (inner, outer) = match next() % 3 {
                    0 => (false, false),
                    1 => (true, false),
                    _ => (false, true),
                };
                let carry = next() & 1 != 0;
                let lea = word(&[
                    (0, 12, 0x211),
                    (16, 8, 3),
                    (24, 8, 0),
                    (32, 8, 1),
                    (63, 1, u128::from(outer)),
                    (64, 8, if high { 2 } else { 255 }),
                    (72, 1, u128::from(inner)),
                    (74, 1, u128::from(x_form)),
                    (75, 5, u128::from(shift)),
                    (80, 1, u128::from(high)),
                    (81, 3, 0),
                    (87, 3, if x_form { 2 } else { 7 }),
                ]);
                let mut shifted = if high {
                    ((u64::from(c) << 32 | u64::from(a)) >> (32 - shift)) as u32
                } else {
                    a << shift
                };
                let mut addend = b;
                let mut overflow = false;
                if x_form {
                    if inner {
                        shifted = !shifted;
                    }
                    if outer {
                        addend = !addend;
                    }
                } else {
                    if inner {
                        let o;
                        (shifted, o) = (!shifted).overflowing_add(1);
                        overflow |= o;
                    }
                    if outer {
                        let o;
                        (addend, o) = (!addend).overflowing_add(1);
                        overflow |= o;
                    }
                }
                let (mut result, o) = shifted.overflowing_add(addend);
                overflow |= o;
                if x_form {
                    let o;
                    (result, o) = result.overflowing_add(u32::from(carry));
                    overflow |= o;
                }
                let (r, p) = run(&[a, b, c, 0, u32::from(carry)], &[nonzero(2, 4), lea]);
                let label = format!(
                    "LEA x {x_form} high {high} shift {shift} negate {inner} {outer} \
                     carry {carry}: {a:#x} {b:#x} {c:#x}"
                );
                assert_eq!(r[&3], result, "{label}");
                assert_eq!(p[&0], overflow, "{label}");
            }
        }
    }

    #[test]
    fn predicate_lookups_follow_nak_s_lut_order_for_both_outputs() {
        // PLOP3.LUT P3, P4, (!)P0, (!)P1, (!)P2, lut0, lut1 (NAK's SM70
        // encoding: sources at 87, 77 and 68, each with its not bit; lut0
        // in 64-66 and 72-76 for the first output, lut1 in 16-23 for the
        // second); bit x*4 + y*2 + z of a table is its value (LogicOp3).
        let nonzero = |p: u128, a: u128| {
            word(&[
                (0, 12, 0x20c),
                (24, 8, a),
                (32, 8, 255),
                (68, 3, 7),
                (76, 3, 5),
                (81, 3, p),
                (84, 3, 7),
                (87, 3, 7),
            ])
        };
        let mut state = 0x6c07_8965u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state >> 8
        };
        for _ in 0..12 {
            let (lut0, lut1) = (next() & 0xff, next() & 0xff);
            let not = [next() & 1 != 0, next() & 1 != 0, next() & 1 != 0];
            let plop3 = word(&[
                (0, 12, 0x81c),
                (16, 8, u128::from(lut1)),
                (64, 3, u128::from(lut0 & 7)),
                (68, 3, 2),
                (71, 1, u128::from(not[2])),
                (72, 5, u128::from(lut0 >> 3)),
                (77, 3, 1),
                (80, 1, u128::from(not[1])),
                (81, 3, 3),
                (84, 3, 4),
                (87, 3, 0),
                (90, 1, u128::from(not[0])),
            ]);
            for inputs in 0..8u32 {
                let bits = [inputs >> 2 & 1, inputs >> 1 & 1, inputs & 1];
                let (_, p) = run(&bits, &[nonzero(0, 0), nonzero(1, 1), nonzero(2, 2), plop3]);
                let [x, y, z] = [0, 1, 2].map(|n| (bits[n] != 0) != not[n]);
                let entry = u32::from(x) * 4 + u32::from(y) * 2 + u32::from(z);
                let label = format!("luts {lut0:#04x} {lut1:#04x} not {not:?} inputs {inputs:03b}");
                assert_eq!(p[&3], lut0 >> entry & 1 != 0, "{label}");
                assert_eq!(p[&4], lut1 >> entry & 1 != 0, "{label}");
            }
        }
    }

    /// A half's bits as a float, exactly.
    fn half_to_f32(half: u16) -> f32 {
        let sign = if half & 0x8000 != 0 { -1.0f32 } else { 1.0 };
        let exponent = i32::from(half >> 10 & 0x1f);
        let fraction = f32::from(half & 0x3ff);
        sign * match exponent {
            0 => fraction * 2f32.powi(-24),
            31 if fraction == 0.0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15),
        }
    }

    /// A float as a half's bits, rounded toward zero (a NaN as the NaN
    /// with the float's sign and top fraction bits, or 0x7e00 if those are
    /// zero).
    fn f32_to_half_toward_zero(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = (bits >> 16 & 0x8000) as u16;
        if x.is_nan() {
            return sign | 0x7c00 | ((bits >> 13 & 0x3ff) as u16).max(0x200);
        }
        if x.is_infinite() {
            return sign | 0x7c00;
        }
        let magnitude = x.abs();
        if magnitude > 65504.0 {
            return sign | 0x7bff;
        }
        // Count of 2^-24 steps (the smallest subnormal), truncated, below
        // 2^-14; else the exponent and 10 fraction bits, truncated.
        if magnitude < 2f32.powi(-14) {
            return sign | (magnitude * 2f32.powi(24)) as u16;
        }
        let exponent = magnitude.log2().floor() as i32;
        let exponent = if 2f32.powi(exponent) > magnitude {
            exponent - 1
        } else {
            exponent
        };
        let fraction = ((magnitude / 2f32.powi(exponent) - 1.0) * 1024.0) as u16;
        sign | ((exponent + 15) as u16) << 10 | fraction
    }

    #[test]
    fn half_mufu_is_the_float_result_rounded_toward_zero() {
        // MUFU.fn.F16 R1, (-)(|)R0.lane(|) (NAK's SM70 encoding: .F16 at
        // 73, the lane at 60-61, abs 62, neg 63); MUFU.fn R3, R2 with R2
        // the widened half. NAK's test_op_mufu_f16_down finds the half
        // result equal to F2F.F16.RZ of the 32-bit one.
        let halves: [u16; 12] = [
            0x0000, 0x8000, 0x0001, 0x03ff, 0x3c00, 0x3555, 0x4248, 0xc000, 0x7bff, 0x7c00, 0xfc00,
            0x2e66,
        ];
        let mufu = |d: u128, a: u128, function: u128, half: Option<(u128, bool, bool)>| {
            let mut fields = vec![(0, 12, 0x308), (16, 8, d), (32, 8, a), (74, 6, function)];
            if let Some((lane, abs, neg)) = half {
                fields.extend([
                    (60, 2, lane),
                    (62, 1, u128::from(abs)),
                    (63, 1, u128::from(neg)),
                    (73, 1, 1),
                ]);
            }
            word(&fields)
        };
        for function in [0u128, 1, 2, 3, 4, 5, 8, 9] {
            for (n, &half) in halves.iter().enumerate() {
                let (lane, abs, neg) = (n as u128 % 2, n % 3 == 1, n % 4 == 2);
                let other = halves[(n + 5) % halves.len()];
                let register = if lane == 0 {
                    u32::from(other) << 16 | u32::from(half)
                } else {
                    u32::from(half) << 16 | u32::from(other)
                };
                let mut widened = half_to_f32(half);
                if abs {
                    widened = widened.abs();
                }
                if neg {
                    widened = -widened;
                }
                let (r, _) = run(
                    &[register, 0, widened.to_bits()],
                    &[
                        mufu(1, 0, function, Some((lane, abs, neg))),
                        mufu(3, 2, function, None),
                    ],
                );
                let float = f32::from_bits(r[&3]);
                let expected = f32_to_half_toward_zero(float);
                let label = format!(
                    "function {function} half {half:#06x} lane {lane} abs {abs} neg {neg}: \
                     {float:e}"
                );
                if float.is_nan() {
                    assert!(
                        r[&1] & 0x7c00 == 0x7c00 && r[&1] & 0x3ff != 0 && r[&1] >> 16 == 0,
                        "{label}: {:#x}",
                        r[&1]
                    );
                } else {
                    assert_eq!(r[&1], u32::from(expected), "{label}");
                }
            }
        }
    }

    #[test]
    fn float_adds_multiplies_and_fused_multiply_adds_round_once() {
        let floats = [
            1.0f32,
            -2.5,
            3.0e-39,
            1.0e30,
            0.1,
            -0.0,
            65504.0,
            1.0 + f32::EPSILON,
        ];
        for &a in &floats {
            for &b in &floats {
                for &c in &floats[..3] {
                    let bits = [a.to_bits(), b.to_bits(), c.to_bits()];
                    // FFMA R3, R0, R1, R2; FADD R4, R0, R1; FMUL R5, R0, R1
                    let (r, _) = run(
                        &bits,
                        &[
                            word(&[
                                (0, 12, 0x223),
                                (16, 8, 3),
                                (24, 8, 0),
                                (32, 8, 1),
                                (64, 8, 2),
                            ]),
                            word(&[(0, 12, 0x221), (16, 8, 4), (24, 8, 0), (32, 8, 1)]),
                            word(&[
                                (0, 12, 0x220),
                                (16, 8, 5),
                                (24, 8, 0),
                                (32, 8, 1),
                                (84, 3, 4),
                            ]),
                        ],
                    );
                    // The hardware flushes no denormals without .FTZ.
                    assert_eq!(r[&3], a.mul_add(b, c).to_bits(), "FFMA {a} {b} {c}");
                    assert_eq!(r[&4], (a + b).to_bits(), "FADD {a} {b}");
                    assert_eq!(r[&5], (a * b).to_bits(), "FMUL {a} {b}");
                }
            }
        }
    }

    #[test]
    fn non_ftz_float_operations_keep_denormals_on_a_host_that_flushes_them() {
        // FFMA R3, R0, R1, R2; FADD R4, R0, R1; FMUL R5, R0, R1; FADD.SAT
        // R7, R0, R1; and the same with .FTZ (bit 80) into R8-R10. Translated with f64
        // (`Layout::float64`) and run on a host that flushes 32-bit
        // denormals: without .FTZ, IEEE results (denormals kept, one
        // rounding); with it, operands and results flushed.
        let ops = |ftz: u128, base: u128| {
            vec![
                word(&[
                    (0, 12, 0x223),
                    (16, 8, base),
                    (24, 8, 0),
                    (32, 8, 1),
                    (64, 8, 2),
                    (80, 1, ftz),
                ]),
                word(&[
                    (0, 12, 0x221),
                    (16, 8, base + 1),
                    (24, 8, 0),
                    (32, 8, 1),
                    (80, 1, ftz),
                ]),
                word(&[
                    (0, 12, 0x220),
                    (16, 8, base + 2),
                    (24, 8, 0),
                    (32, 8, 1),
                    (80, 1, ftz),
                    (84, 3, 4),
                ]),
            ]
        };
        let mut program: Vec<u128> = ops(0, 3);
        program.push(word(&[
            (0, 12, 0x221),
            (16, 8, 7),
            (24, 8, 0),
            (32, 8, 1),
            (77, 1, 1),
        ]));
        program.extend(ops(1, 8));
        let run_with = |inputs: [u32; 3], float64: bool| {
            let mut words: Vec<u128> = inputs
                .iter()
                .enumerate()
                .map(|(n, &value)| mov(n as u128, value))
                .collect();
            words.extend_from_slice(&program);
            words.push(EXIT);
            let code: Vec<_> = words.iter().map(|&raw| decode(raw)).collect();
            let layout = Layout {
                float64,
                ..Layout::workgroup([1, 1, 1])
            };
            let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                flush_denormals32: true,
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            move |n: u8| report.invocations[0][&registers[&n]][0] as u32
        };
        let flush = |x: f32| {
            if x.is_subnormal() {
                0.0f32.copysign(x)
            } else {
                x
            }
        };
        let same = |got: u32, expected: f32| {
            if expected.is_nan() {
                f32::from_bits(got).is_nan()
            } else {
                got == expected.to_bits()
            }
        };
        let values = [
            f32::from_bits(1),
            -f32::from_bits(3),
            f32::from_bits(0x007f_ffff),
            -f32::from_bits(0x0040_0001),
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            2f32.powi(-75),
            -3.0e-20,
            0.5,
            -1.0,
            1.0 + f32::EPSILON,
            3.0,
            0.0,
            -0.0,
            1.0e30,
            f32::INFINITY,
        ];
        let mut lost = 0;
        for (n, &a) in values.iter().enumerate() {
            for &b in &values {
                let c = values[(n * 7 + 3) % values.len()];
                let r = run_with([a.to_bits(), b.to_bits(), c.to_bits()], true);
                let label = format!("{a:e} {b:e} {c:e}");
                assert!(same(r(3), a.mul_add(b, c)), "FFMA {label}: {:#x}", r(3));
                assert!(same(r(4), a + b), "FADD {label}: {:#x}", r(4));
                assert!(same(r(5), a * b), "FMUL {label}: {:#x}", r(5));
                let saturated = {
                    let sum = a + b;
                    if sum.is_nan() || sum <= 0.0 {
                        0.0
                    } else {
                        sum.min(1.0)
                    }
                };
                assert!(same(r(7), saturated), "FADD.SAT {label}: {:#x}", r(7));
                let (fa, fb, fc) = (flush(a), flush(b), flush(c));
                assert!(same(r(8), flush(fa.mul_add(fb, fc))), "FFMA.FTZ {label}");
                assert!(same(r(9), flush(fa + fb)), "FADD.FTZ {label}");
                assert!(same(r(10), flush(fa * fb)), "FMUL.FTZ {label}");
                // Without f64 the host's flush shows where denormals meet.
                let old = run_with([a.to_bits(), b.to_bits(), c.to_bits()], false);
                if old(4) != r(4) || old(5) != r(5) {
                    lost += 1;
                }
            }
        }
        assert!(
            lost > 0,
            "the old path should lose some denormals on this host"
        );
        // Random FFMAs near the denormal range and near rounding ties: one
        // rounding of the exact a * b + c.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..400 {
            let bits = |exponent: u64, word: u64| {
                (word & 0x8000_0000) as u32
                    | ((exponent as u32) << 23)
                    | (word as u32 & 0x007f_ffff)
            };
            let w = next();
            let a = f32::from_bits(bits(40 + w % 40, next()));
            let b = f32::from_bits(bits(40 + (w >> 8) % 40, next()));
            // c near -a*b (cancellation) or tiny (exponent 0..3).
            let c = if w >> 16 & 1 == 0 {
                -(a * b) * (1.0 + f32::EPSILON * ((w >> 20) % 8) as f32)
            } else {
                f32::from_bits(bits((w >> 24) % 3, next()))
            };
            let r = run_with([a.to_bits(), b.to_bits(), c.to_bits()], true);
            assert!(
                same(r(3), a.mul_add(b, c)),
                "FFMA {a:e} {b:e} {c:e}: {:#x}",
                r(3)
            );
        }
    }

    #[test]
    fn half_fused_multiply_adds_round_once_and_relu_clamps() {
        let halves: Vec<u16> = vec![
            0x3c00, 0xbc00, 0x3555, 0x0001, 0x8001, 0x7bff, 0x4000, 0xc400, 0x0000, 0x8000, 0x3e00,
            0x2e66, 0xb800, 0x5640,
        ];
        let reference = |a: u16, b: u16, c: u16, relu: bool| {
            let h = |x: u16| f64::from(f16_to_f32(x));
            let result = f64_to_f16(h(a) * h(b) + h(c));
            if !relu {
                result
            } else if result & 0x7fff > 0x7c00 {
                0x7fff
            } else if result & 0x8000 != 0 {
                0
            } else {
                result
            }
        };
        for (n, &a0) in halves.iter().enumerate() {
            for (m, &b0) in halves.iter().enumerate() {
                let (a1, b1) = (
                    halves[(n + 3) % halves.len()],
                    halves[(m + 5) % halves.len()],
                );
                let (c0, c1) = (
                    halves[(n + m) % halves.len()],
                    halves[(n * m + 1) % halves.len()],
                );
                let pack = |low: u16, high: u16| u32::from(low) | u32::from(high) << 16;
                for relu in [false, true] {
                    // HFMA2(.RELU) R3, R0, R1, R2
                    let mut fields = vec![
                        (0, 12, 0x231),
                        (16, 8, 3),
                        (24, 8, 0),
                        (32, 8, 1),
                        (64, 8, 2),
                    ];
                    if relu {
                        fields.extend([(79, 1, 1), (87, 3, 7)]);
                    }
                    let (r, _) = run(
                        &[pack(a0, a1), pack(b0, b1), pack(c0, c1)],
                        &[word(&fields)],
                    );
                    let expected = pack(reference(a0, b0, c0, relu), reference(a1, b1, c1, relu));
                    assert_eq!(
                        r[&3], expected,
                        "HFMA2 relu {relu}: {a0:#x}*{b0:#x}+{c0:#x}, {a1:#x}*{b1:#x}+{c1:#x}"
                    );
                }
            }
        }
    }

    /// BRA from instruction `from` to `to` (indices in the whole program,
    /// MOVs included) under `guard` (index, plus 8 when negated).
    fn bra(from: usize, to: usize, guard: u128) -> u128 {
        let offset = (to as i64 - from as i64 - 1) * 16;
        let field = (offset as u64 & ((1 << 50) - 1)) as u128;
        let mut raw = word(&[(0, 12, 0x947), (32, 50, field), (87, 3, 7)]);
        raw &= !(0xf << 12);
        raw | guard << 12
    }

    /// IADD3 Rd, Ra, imm, RZ.
    fn add(d: u128, a: u128, imm: u32) -> u128 {
        word(&[
            (0, 12, 0x810),
            (16, 8, d),
            (24, 8, a),
            (32, 32, u128::from(imm)),
            (64, 8, 255),
            (77, 3, 7),
            (81, 3, 7),
            (84, 3, 7),
            (87, 3, 7),
        ])
    }

    /// ISETP.LT.U32.AND Pp, PT, Ra, Rb, PT.
    fn less(p: u128, a: u128, b: u128) -> u128 {
        word(&[
            (0, 12, 0x20c),
            (24, 8, a),
            (32, 8, b),
            (76, 3, 1),
            (81, 3, p),
            (84, 3, 7),
            (87, 3, 7),
        ])
    }

    const BAR: u128 = 0xb1d | 7 << 12;

    #[test]
    fn exit_checks_the_guard_and_the_embedded_condition() {
        for guard in [0, 7] {
            for condition in [1, 9] {
                let exit = 0x94d | guard << 12 | condition << 87;
                for a in [0, 1] {
                    for b in [0, 1] {
                        let (registers, _) = run(
                            &[a, b, 1, 0],
                            &[less(0, 0, 2), less(1, 1, 2), exit, mov(3, 42)],
                        );
                        let guard_holds = guard == 7 || a == 0;
                        let condition_holds = (b == 0) != (condition == 9);
                        assert_eq!(
                            registers[&3],
                            if guard_holds && condition_holds {
                                0
                            } else {
                                42
                            }
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn loops_run_their_iterations_and_stop() {
        // R0 = 0, R1 = 10 (the MOVs are instructions 0 and 1).
        // 2: IADD3 R0, R0, 1; 3: BAR; 4: ISETP.LT P0, R0, R1; 5: @P0 BRA 2
        let (r, _) = run(&[0, 10], &[add(0, 0, 1), BAR, less(0, 0, 1), bra(5, 2, 0)]);
        assert_eq!(r[&0], 10);
        // An EXIT inside the loop: R2 counts, leaving at R2 == 3.
        // 3: IADD3 R2, R2, 1; 4: ISETP.LT P1, R2, R1 (R1 = 3);
        // 5: @!P1 EXIT; 6: IADD3 R0, R0, 1; 7: BRA 3
        let exit = |guard: u128| EXIT & !(0xf << 12) | guard << 12;
        let (r, _) = run(
            &[0, 3, 0],
            &[
                add(2, 2, 1),
                less(1, 2, 1),
                exit(1 | 8),
                add(0, 0, 1),
                bra(7, 3, 7),
            ],
        );
        assert_eq!((r[&2], r[&0]), (3, 2));
        // Nested: the inner loop 4 times for each of 3 outer iterations.
        // R0 outer, R1 inner, R2 total; R3 = 3, R4 = 4.
        // 5: MOV R1, 0; 6: IADD3 R1, R1, 1; 7: IADD3 R2, R2, 1;
        // 8: ISETP.LT P0, R1, R4; 9: @P0 BRA 6; 10: IADD3 R0, R0, 1;
        // 11: ISETP.LT P1, R0, R3; 12: @P1 BRA 5
        let (r, _) = run(
            &[0, 0, 0, 3, 4],
            &[
                mov(1, 0),
                add(1, 1, 1),
                add(2, 2, 1),
                less(0, 1, 4),
                bra(9, 6, 0),
                add(0, 0, 1),
                less(1, 0, 3),
                bra(12, 5, 1),
            ],
        );
        assert_eq!((r[&0], r[&2]), (3, 12));
    }

    /// Each invocation's general registers, the barriers passed and the
    /// problems found.
    type GroupRun = (Vec<HashMap<u8, u32>>, Vec<(usize, usize)>, Vec<String>);

    /// Runs `words` (after MOVs of `inputs` into R0..) as a workgroup of
    /// `count` invocations in subgroups of 32 (invocation n has local id
    /// (n, 0, 0)): each invocation's general registers, the barriers passed
    /// and the problems found.
    fn run_group(count: usize, inputs: &[u32], words: &[u128]) -> GroupRun {
        run_group_with_shared(count, None, inputs, words)
    }

    /// `run_group` with `shared_bytes` of shared memory.
    fn run_group_with_shared(
        count: usize,
        shared_bytes: Option<u32>,
        inputs: &[u32],
        words: &[u128],
    ) -> GroupRun {
        let mut program: Vec<u128> = inputs
            .iter()
            .enumerate()
            .map(|(n, &value)| mov(n as u128, value))
            .collect();
        program.extend_from_slice(words);
        program.push(EXIT);
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let layout = Layout {
            shared_bytes,
            ..Layout::workgroup([count as u32, 1, 1])
        };
        let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
        let machine = Machine::new(&translated.spirv);
        let group = machine.run_workgroup(count, 32, |n| {
            let lane = (n % 32) as u32;
            // The eq, ge, gt, le and lt masks (SPIR-V's order).
            let masks = [
                1u32 << lane,
                !0u32 << lane,
                (!0u32 << lane) << 1,
                !((!0u32 << lane) << 1),
                !(!0u32 << lane),
            ];
            let mut builtins =
                HashMap::from([(27, vec![n as u64, 0, 0]), (41, vec![u64::from(lane)])]);
            for (k, mask) in masks.into_iter().enumerate() {
                builtins.insert(4416 + k as u32, vec![u64::from(mask), 0, 0, 0]);
            }
            builtins
        });
        let registers = group
            .invocations
            .iter()
            .map(|variables| {
                registers
                    .iter()
                    .map(|(&n, variable)| (n, variables[variable][0] as u32))
                    .collect()
            })
            .collect();
        (registers, group.barriers, group.problems)
    }

    #[test]
    fn invocations_that_exit_early_still_meet_the_barriers() {
        // R1 = the threshold; S2R R0, SR_TID.X; ISETP.GE.U32 P0, R0, R1;
        // @P0 EXIT; IADD3 R2, R2, 1; BAR; IADD3 R2, R2, 1; BAR
        let s2r = word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0x21)]);
        let at_least = word(&[
            (0, 12, 0x20c),
            (24, 8, 0),
            (32, 8, 1),
            (76, 3, 6),
            (81, 3, 0),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        let exit = EXIT & !(0xf << 12);
        let body = [s2r, at_least, exit, add(2, 2, 1), BAR, add(2, 2, 1), BAR];
        // Invocations 40-63 exit: the second subgroup goes on partly, its
        // exited invocations reaching the barriers and doing nothing else.
        let (registers, barriers, problems) = run_group(64, &[0, 40, 0], &body);
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(barriers.len(), 2);
        assert!(barriers.iter().all(|&(_, running)| running == 64));
        for (n, registers) in registers.iter().enumerate() {
            assert_eq!(registers[&2], if n < 40 { 2 } else { 0 }, "invocation {n}");
        }
        // Invocations 32-63 exit: the second subgroup has all exited and
        // returns; the first meets the barriers alone.
        let (registers, barriers, problems) = run_group(64, &[0, 32, 0], &body);
        assert!(problems.is_empty(), "{problems:?}");
        assert!(barriers.iter().all(|&(_, running)| running == 32));
        assert_eq!(registers[31][&2], 2);
        assert_eq!(registers[32][&2], 0);
    }

    #[test]
    fn shared_memory_replay_interleaves_lanes_at_each_instruction() {
        // Four lanes write their lane numbers plus 100 and then read from
        // their partner. On the simulator's instruction-interleaved
        // schedule, every store runs before the first load.
        let lane = word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0x21)]);
        let address = word(&[
            (0, 12, 0x824),
            (16, 8, 1),
            (24, 8, 0),
            (32, 32, 4),
            (64, 8, 255),
        ]);
        let partner = word(&[
            (0, 12, 0x812),
            (16, 8, 3),
            (24, 8, 1),
            (32, 32, 4),
            (64, 8, 255),
            (72, 8, 0x3c),
            (81, 3, 7),
        ]);
        let store = word(&[(0, 12, 0x388), (24, 8, 1), (32, 8, 2), (73, 3, 4)]);
        let load = word(&[(0, 12, 0x984), (16, 8, 4), (24, 8, 3), (73, 3, 4)]);
        let (registers, _, problems) = run_group_with_shared(
            4,
            Some(16),
            &[],
            &[lane, address, add(2, 0, 100), partner, store, load],
        );
        assert!(problems.is_empty(), "{problems:?}");
        assert_eq!(
            registers.iter().map(|r| r[&4]).collect::<Vec<_>>(),
            [101, 100, 103, 102]
        );
    }

    #[test]
    fn workgroups_share_memory_across_barriers_and_read_global_memory_through_the_page_table() {
        use echora_shader_abi::{PAGE_SHIFT, PUSH_PAGE_TABLE_OFFSET};
        let s2r = word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0x21)]);
        // IMAD R1, R0, 4, RZ (a byte offset); IADD3 R4, R1, 0x10000, RZ
        let scale = word(&[
            (0, 12, 0x824),
            (16, 8, 1),
            (24, 8, 0),
            (32, 32, 4),
            (64, 8, 255),
        ]);
        let address = add(4, 1, 0x10000);
        // LDG.E R2, [R4.64]; IADD3 R2, R2, 1; STS [R1], R2; BAR
        let load = word(&[
            (0, 12, 0x381),
            (16, 8, 2),
            (24, 8, 4),
            (72, 1, 1),
            (73, 3, 4),
        ]);
        let store_shared = word(&[(0, 12, 0x388), (24, 8, 1), (32, 8, 2), (73, 3, 4)]);
        // LOP3.LUT R6, R1, 0x80, RZ, 0x3c (xor: the other subgroup's
        // word); LDS R3, [R6]; STG.E [R4.64], R3
        let other = word(&[
            (0, 12, 0x812),
            (16, 8, 6),
            (24, 8, 1),
            (32, 32, 0x80),
            (64, 8, 255),
            (72, 8, 0x3c),
            (81, 3, 7),
        ]);
        let load_shared = word(&[(0, 12, 0x984), (16, 8, 3), (24, 8, 6), (73, 3, 4)]);
        let store = word(&[
            (0, 12, 0x386),
            (24, 8, 4),
            (32, 8, 3),
            (72, 1, 1),
            (73, 3, 4),
        ]);
        let program = [
            mov(5, 0),
            s2r,
            scale,
            address,
            load,
            add(2, 2, 1),
            store_shared,
            BAR,
            other,
            load_shared,
            store,
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let layout = Layout {
            shared_bytes: Some(256),
            ..Layout::workgroup([64, 1, 1])
        };
        let translated = crate::compute::translate(&code, &layout).unwrap();
        // Guest page 0x10 at device 0x3000_0000; the table at 0x2000_0000.
        let (table, page) = (0x2000_0000u64, 0x3000_0000u64);
        let words: Vec<u8> = (0..1024u32).flat_map(u32::to_le_bytes).collect();
        let mut push = vec![0u8; 128];
        let at = PUSH_PAGE_TABLE_OFFSET as usize;
        push[at..at + 8].copy_from_slice(&table.to_le_bytes());
        push[at + 8..at + 12].copy_from_slice(&(0x10000u32 >> PAGE_SHIFT).to_le_bytes());
        push[at + 12..at + 16].copy_from_slice(&1u32.to_le_bytes());
        let inputs = Inputs {
            workgroup_count: [1, 1, 1],
            push,
            memory: BTreeMap::from([(table, page.to_le_bytes().to_vec()), (page, words)]),
            // Guest words 2-3, and device word 40.
            watch: vec![0x10008..0x10010, page + 160..page + 161],
            ..Inputs::default()
        };
        let machine = Machine::new(&translated.spirv);
        assert_eq!(machine.local_size, [64, 1, 1]);
        let report = machine.simulate(&inputs);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert_eq!(report.barriers.len(), 1);
        // The watched stores: invocations 2, 3 and 40, each its word.
        let listed: Vec<_> = report
            .writes
            .iter()
            .map(|w| {
                (
                    w.invocation,
                    w.device,
                    w.guest,
                    w.old.clone(),
                    w.new.clone(),
                )
            })
            .collect();
        let expected: Vec<_> = [2u32, 3, 40]
            .iter()
            .map(|&n| {
                let at = 4 * u64::from(n);
                (
                    n as usize,
                    page + at,
                    Some(0x10000 + at),
                    n.to_le_bytes().to_vec(),
                    ((n ^ 32) + 1).to_le_bytes().to_vec(),
                )
            })
            .collect();
        assert_eq!(listed, expected);
        assert!(report.writes.iter().all(|w| w.opcode == op::STORE));
        let memory = &report.memory[&page];
        for n in 0..64usize {
            let word = u32::from_le_bytes(memory[4 * n..4 * n + 4].try_into().unwrap());
            assert_eq!(word, (n as u32 ^ 32) + 1, "invocation {n}");
        }
        // Outside the dumped memory: a fault, reported.
        let mut missing = inputs.clone();
        missing.memory.remove(&page);
        let report = machine.simulate(&missing);
        assert!(
            report
                .problems
                .iter()
                .any(|problem| problem.contains("outside the dumped memory"))
        );
    }

    #[test]
    fn runaway_loops_are_reported() {
        // 1: IADD3 R0, R0, 1; 2: BRA 1 (forever)
        let code: Vec<_> = [mov(0, 0), add(0, 0, 1), bra(2, 1, 7), EXIT]
            .iter()
            .map(|&raw| decode(raw))
            .collect();
        let translated = crate::compute::translate(&code, &Layout::workgroup([32, 1, 1])).unwrap();
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            loop_limit: 100,
            ..Inputs::default()
        });
        assert!(
            report
                .problems
                .iter()
                .any(|problem| problem.contains("runaway")),
            "{:?}",
            report.problems
        );
    }

    #[test]
    fn warp_matrix_multiplies_match_the_ptx_layout_on_every_path() {
        use crate::compute::MatrixPath;
        // A (16x16) shared by two HMMA.16816.F32s with their own B (16x8)
        // and C (16x8): small integers, exact in halves and in any sum.
        let a = |row: usize, k: usize, warp: usize| ((row * 3 + k * 5 + warp) % 7) as f64 - 3.0;
        let b = |n: usize, k: usize, column: usize| ((k * 2 + column * 3 + n) % 5) as f64 - 2.0;
        // Warp w's C is 100 w more (two warps: their scratch must not
        // overlap).
        let c = |n: usize, row: usize, column: usize, warp: usize| {
            (row + 2 * column + n + 100 * warp) as f64
        };
        let half = |value: f64| u64::from(f64_to_f16(value));
        let pair = |low: f64, high: f64| half(low) | half(high) << 16;
        for k16 in [true, false] {
            let depth = if k16 { 16 } else { 8 };
            let hmma = |d: u128, b: u128, c: u128| {
                word(&[
                    (0, 12, 0x23c),
                    (16, 8, d),
                    (24, 8, 0),
                    (32, 8, b),
                    (64, 8, c),
                    (75, 1, u128::from(k16)),
                    (76, 1, 1),
                ])
            };
            // A in R0-R3; B in R4-R5 and R6-R7; C in R8-R11 and R12-R15
            // (HMMA.1688: A in R0-R1, B in R4 and R6).
            let program = [hmma(16, 4, 8), hmma(20, 6, 12), EXIT];
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            for matrices in [
                MatrixPath::Subgroup,
                MatrixPath::Cooperative,
                MatrixPath::Cooperative32,
                MatrixPath::Exact,
            ] {
                let layout = Layout {
                    matrices,
                    ..Layout::workgroup([64, 1, 1])
                };
                let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
                let machine = Machine::new(&translated.spirv);
                // Lane l's fragments, by the PTX layout (g = l / 4, t = l % 4).
                let initial = |invocation: usize| {
                    let (lane, warp) = (invocation % 32, invocation / 32);
                    let (g, t) = (lane / 4, lane % 4);
                    let mut values: HashMap<u8, u64> = HashMap::new();
                    for j in 0..depth / 4 {
                        let row = g + 8 * (j & 1);
                        let k = 2 * t + 8 * (j >> 1);
                        values.insert(j as u8, pair(a(row, k, warp), a(row, k + 1, warp)));
                    }
                    for n in 0..2 {
                        for j in 0..depth / 8 {
                            let k = 2 * t + 8 * j;
                            values.insert((4 + 2 * n + j) as u8, pair(b(n, k, g), b(n, k + 1, g)));
                        }
                        for i in 0..4 {
                            let (row, column) = (g + 8 * (i >> 1), 2 * t + (i & 1));
                            let value = (c(n, row, column, warp) as f32).to_bits();
                            values.insert((8 + 4 * n + i) as u8, u64::from(value));
                        }
                    }
                    values
                        .into_iter()
                        .filter_map(|(register, value)| {
                            registers
                                .get(&register)
                                .map(|&variable| (variable, vec![value]))
                        })
                        .collect()
                };
                let report = machine.run_workgroup_with(
                    64,
                    32,
                    |n| {
                        HashMap::from([
                            (27, vec![n as u64, 0, 0]),
                            (29, vec![n as u64]),
                            (40, vec![n as u64 / 32]),
                            (41, vec![n as u64 % 32]),
                        ])
                    },
                    initial,
                );
                assert!(
                    report.problems.is_empty(),
                    "{matrices:?}: {:?}",
                    report.problems
                );
                for (invocation, variables) in report.invocations.iter().enumerate() {
                    let (lane, warp) = (invocation % 32, invocation / 32);
                    let (g, t) = (lane / 4, lane % 4);
                    for n in 0..2 {
                        for i in 0..4 {
                            let (row, column) = (g + 8 * (i >> 1), 2 * t + (i & 1));
                            let expected = (0..depth).fold(c(n, row, column, warp), |sum, k| {
                                sum + a(row, k, warp) * b(n, k, column)
                            }) as f32;
                            let register = (16 + 4 * n + i) as u8;
                            let got = f32::from_bits(variables[&registers[&register]][0] as u32);
                            assert_eq!(
                                got, expected,
                                "{matrices:?} k16 {k16} warp {warp} lane {lane} D{n}[{i}]"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn storage_images_read_and_write_the_dumped_texels() {
        // Copy x=1 to x=3 on row or layer 2, using the same coordinate
        // registers for a 2D image and a one-dimensional array.
        for (dimension, texture_type, height, layers) in [(3, 2, 4, 1), (2, 1, 1, 4)] {
            let surface = |store: bool, data: u128| {
                word(&[
                    (0, 12, if store { 0xb9b } else { 0xb97 }),
                    (16, 8, if store { 0 } else { data }),
                    (24, 8, 0),
                    (32, 8, if store { data } else { 0 }),
                    (40, 14, 0x18),
                    (54, 5, 0),
                    (61, 3, dimension),
                    (72, 4, 0xf),
                    (81, 3, if store { 0 } else { 7 }),
                ])
            };
            let program = [
                mov(0, 1),
                mov(1, 2),
                surface(false, 4),
                mov(0, 3),
                surface(true, 4),
                EXIT,
            ];
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let translated =
                crate::compute::translate(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            let image = translated.descriptors.iter().find(|d| d.kind == 5).unwrap();
            assert_eq!(image.texture_type, texture_type);
            let texels = (0..16u32).map(|n| [n, n + 100, n + 200, n + 300]).collect();
            let inputs = Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([(
                    (0, image.binding),
                    Image {
                        width: 4,
                        height,
                        depth: 1,
                        layers,
                        texels,
                    },
                )]),
                ..Inputs::default()
            };
            let report = Machine::new(&translated.spirv).simulate(&inputs);
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let result = &report.images[&(0, image.binding)];
            assert_eq!(result.texels.get(2 * 4 + 3), Some([9, 109, 209, 309]));
        }
    }

    #[test]
    fn uniform_registers_take_the_first_active_lane_s_value() {
        // S2R R0, SR_LANEID; R2UR UR4, R0; MOV R1, UR4
        let lane = word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0)]);
        let to_uniform = word(&[(0, 12, 0x3c2), (16, 6, 4), (24, 8, 0)]);
        let back = word(&[(0, 12, 0xc02), (72, 4, 0xf), (16, 8, 1), (32, 6, 4)]);
        let (registers, _, problems) = run_group(32, &[], &[lane, to_uniform, back]);
        assert!(problems.is_empty(), "{problems:?}");
        assert!(registers.iter().all(|registers| registers[&1] == 0));
    }

    #[test]
    fn swizzled_adds_give_nak_s_fine_derivatives() {
        // NAK's fine ddx and ddy on SM70+: SHFL.BFLY R3, R1, 1 (or 2),
        // 0x1c03; FSWZADD R4, R3, R1 with ops [SubLeft, SubRight, SubLeft,
        // SubRight] (ddx) or [SubLeft, SubLeft, SubRight, SubRight] (ddy),
        // lane i's op at bits 6 - 2i (SubLeft 1, SubRight 2): 0x66 and
        // 0x5a. Lane n holds 2^n (R1 = n * 2^23 + 1.0's bits).
        let lane = word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0)]);
        let value = word(&[
            (0, 12, 0x824),
            (16, 8, 1),
            (24, 8, 0),
            (32, 32, 0x80_0000),
            (64, 8, 2),
        ]);
        for (distance, pattern) in [(1u32, 0x66u128), (2, 0x5a)] {
            let butterfly = word(&[
                (0, 12, 0xf89),
                (16, 8, 3),
                (24, 8, 1),
                (40, 13, 0x1c03),
                (53, 5, u128::from(distance)),
                (58, 2, 3),
                (81, 3, 7),
            ]);
            let swizzle = word(&[
                (0, 12, 0x822),
                (16, 8, 4),
                (24, 8, 3),
                (32, 8, pattern),
                (64, 8, 1),
            ]);
            let (registers, _, problems) = run_group(
                8,
                &[0, 0, 1.0f32.to_bits()],
                &[lane, value, butterfly, swizzle],
            );
            assert!(problems.is_empty(), "{problems:?}");
            for (n, r) in registers.iter().enumerate() {
                let x = |m: usize| 2f32.powi(m as i32);
                let expected = x(n | distance as usize) - x(n & !(distance as usize));
                assert_eq!(
                    f32::from_bits(r[&4]),
                    expected,
                    "distance {distance} lane {n}"
                );
            }
        }
        // Mesa codegen's manual TXD on GV100 (GM107LoweringPass, emitted by
        // CodeEmitterGV100 with codes 1 and 2 swapped, lane 0 at bits 6-7):
        // QUADOP(MOV2, ADD, MOV2, ADD) 0xcc and QUADOP(MOV2, MOV2, ADD, ADD)
        // 0xf0, ADD a + b and MOV2 b; then the game's other patterns.
        // FSWZADD R4, R5 (a = 0.5), R1.
        for pattern in [0xccu32, 0xf0, 0xeb, 0x1e, 0x4a, 0x9f] {
            let swizzle = word(&[
                (0, 12, 0x822),
                (16, 8, 4),
                (24, 8, 5),
                (32, 8, u128::from(pattern)),
                (64, 8, 1),
            ]);
            let (registers, _, problems) = run_group(
                8,
                &[0, 0, 1.0f32.to_bits(), 0, 0, 0.5f32.to_bits()],
                &[lane, value, swizzle],
            );
            assert!(problems.is_empty(), "{problems:?}");
            for (n, r) in registers.iter().enumerate() {
                let (a, b) = (0.5f32, 2f32.powi(n as i32));
                let expected = match pattern >> (6 - 2 * (n % 4)) & 3 {
                    0 => a + b,
                    1 => a - b,
                    2 => b - a,
                    _ => b,
                };
                assert_eq!(
                    f32::from_bits(r[&4]),
                    expected,
                    "pattern {pattern:#x} lane {n}"
                );
            }
        }
    }

    #[test]
    fn branches_on_shuffles_from_lanes_not_running_are_reported() {
        // S2R R0, SR_LANEID; ISETP.GE P0, R0, R1 (R1 = 16); @P0 EXIT;
        // SHFL.IDX R2, R0, R3 (R3 = 20), 0x1f; ISETP.LT P1, R2, R1;
        // @P1 BRA past the next instruction
        let lane = word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0)]);
        let at_least = word(&[
            (0, 12, 0x20c),
            (24, 8, 0),
            (32, 8, 1),
            (76, 3, 6),
            (81, 3, 0),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        let exit = EXIT & !(0xf << 12);
        let shuffle = word(&[
            (0, 12, 0x589),
            (16, 8, 2),
            (24, 8, 0),
            (32, 8, 3),
            (40, 13, 0x1f),
            (81, 3, 7),
        ]);
        let below = word(&[
            (0, 12, 0x20c),
            (24, 8, 2),
            (32, 8, 1),
            (76, 3, 1),
            (81, 3, 1),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        // MOVs of R0, R1, R2, R3 are instructions 0-3.
        let body = [
            lane,
            at_least,
            exit,
            shuffle,
            below,
            bra(9, 11, 1),
            add(4, 4, 1),
        ];
        let (_, _, problems) = run_group(32, &[0, 16, 0, 20], &body);
        assert!(
            problems
                .iter()
                .any(|problem| problem.contains("a branch depends on a shuffle")),
            "{problems:?}"
        );
        // From a running lane: nothing to report.
        let (_, _, problems) = run_group(32, &[0, 16, 0, 5], &body);
        assert!(problems.is_empty(), "{problems:?}");
    }

    #[test]
    fn traced_loops_count_their_iterations_in_the_trace_buffer() {
        use echora_shader_abi::{LOOP_TRACE_HIGH_SPEC_ID, LOOP_TRACE_LOW_SPEC_ID};
        // R1 = 10; 2: IADD3 R0, R0, 1; 3: ISETP.LT P0, R0, R1; 4: @P0 BRA 2
        let program = [
            mov(0, 0),
            mov(1, 10),
            add(0, 0, 1),
            less(0, 0, 1),
            bra(4, 2, 0),
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let layout = Layout {
            loop_trace: true,
            vertex_trace: false,
            fragment_register_trace: None,
            float64: false,
            dual_source_blend: false,
            ..Layout::workgroup([32, 1, 1])
        };
        let translated = crate::compute::translate(&code, &layout).unwrap();
        if let Some(problem) = crate::spirv::tests::validate(&translated.spirv) {
            panic!("{problem}");
        }
        let buffer = 0x5000u64;
        let inputs = Inputs {
            workgroup_count: [1, 1, 1],
            memory: BTreeMap::from([(buffer, vec![0; 64])]),
            specialization: HashMap::from([
                (LOOP_TRACE_LOW_SPEC_ID, buffer as u32),
                (LOOP_TRACE_HIGH_SPEC_ID, 0),
            ]),
            ..Inputs::default()
        };
        let report = Machine::new(&translated.spirv).simulate(&inputs);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let words: Vec<u32> = report.memory[&buffer]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| u32::from_le_bytes(word))
            .collect();
        // 32 invocations x 10 iterations, 10 at most, the budget never
        // out, the header at instruction 2 (byte 0x20).
        assert_eq!(words[..4], [320, 10, 0, 0x21]);
        // Untraced (address 0): nothing written, nothing read.
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
    }

    #[test]
    fn predicate_logic_reads_a_uniform_predicate_with_bit_67() {
        // UPLOP3.LUT UP0, UPT, UPT, UPT, UPT, 0xff, 0x0 (UP0 = true);
        // PLOP3.LUT P0, PT, PT, PT, UP0, 0x80, 0x0 (P0 = UP0)
        let set_uniform = word(&[
            (0, 12, 0x89c),
            (64, 3, 7),
            (68, 3, 7),
            (72, 5, 0x1f),
            (77, 3, 7),
            (81, 3, 0),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        let from_uniform = word(&[
            (0, 12, 0x81c),
            (67, 1, 1),
            (68, 3, 0),
            (72, 5, 0x10),
            (77, 3, 7),
            (81, 3, 0),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        let (_, predicates) = run(&[], &[set_uniform, from_uniform]);
        assert!(predicates[&0], "P0 takes UP0's value");
    }

    #[test]
    fn float_to_half_packing_rounds_by_its_mode() {
        // The halves just below and above a value, from every finite half.
        let around = |value: f32| -> (u16, u16) {
            let mut finite: Vec<u16> = (0u16..0x7c00).chain(0x8001..0xfc00).collect();
            finite.sort_by(|&x, &y| f16_to_f32(x).total_cmp(&f16_to_f32(y)));
            let below = finite
                .iter()
                .rev()
                .copied()
                .find(|&h| f16_to_f32(h) <= value)
                .unwrap_or(0xfc00);
            let above = finite
                .iter()
                .copied()
                .find(|&h| f16_to_f32(h) >= value)
                .unwrap_or(0x7c00);
            (below, above)
        };
        let reference = |value: f32, rounding: u32| -> u16 {
            let (below, above) = around(value);
            match rounding {
                0 => f64_to_f16(f64::from(value)),
                1 => below,
                2 => above,
                _ => {
                    if value >= 0.0 {
                        below
                    } else {
                        above
                    }
                }
            }
        };
        let values = [
            1.0001f32, -1.0001, 3.17, -0.1, 65519.0, 70000.0, -70000.0, 1.0e-6, -1.0e-6, 2.0,
        ];
        for rounding in 0..4u32 {
            for pair in values.chunks(2) {
                let (high, low) = (pair[0], pair[1]);
                // F2FP.PACK_AB R2, R0, R1 (R1 into the low half)
                let pack = word(&[
                    (0, 12, 0x23e),
                    (16, 8, 2),
                    (24, 8, 0),
                    (32, 8, 1),
                    (79, 2, u128::from(rounding)),
                ]);
                let (registers, _) = run(&[high.to_bits(), low.to_bits()], &[pack]);
                let expected = u32::from(reference(low, rounding))
                    | u32::from(reference(high, rounding)) << 16;
                assert_eq!(
                    registers[&2], expected,
                    "rounding {rounding}: {high}, {low}"
                );
            }
        }
    }

    /// The half nearest `value` (ties to an even significand), found among
    /// the finite halves rather than by the simulator's own conversion.
    fn nearest_half(halves: &[(f64, u16)], value: f64) -> u16 {
        if value.is_nan() {
            return 0x7e00;
        }
        // Beyond 65504 + half an ulp (32) rounds to infinity.
        if value.abs() >= 65520.0 {
            return if value > 0.0 { 0x7c00 } else { 0xfc00 };
        }
        let at = halves.partition_point(|&(h, _)| h < value);
        let candidates = [at.checked_sub(1), Some(at)];
        let mut best: Option<(f64, u16)> = None;
        for &(h, bits) in candidates.iter().flatten().filter_map(|&i| halves.get(i)) {
            let distance = (h - value).abs();
            best = match best {
                Some((d, b)) if d < distance || (d == distance && b & 1 == 0) => Some((d, b)),
                _ => Some((distance, bits)),
            };
        }
        let bits = best.unwrap().1;
        // Zero keeps the sign of what rounded to it.
        if bits & 0x7fff == 0 && value.is_sign_negative() {
            0x8000
        } else {
            bits
        }
    }

    #[test]
    fn half_adds_multiplies_and_fused_multiply_adds_round_once() {
        // Every finite half but -0, sorted.
        let mut halves: Vec<(f64, u16)> = (0u16..0x7c00)
            .chain(0x8001..0xfc00)
            .map(|bits| (f64::from(f16_to_f32(bits)), bits))
            .collect();
        halves.sort_by(|x, y| x.0.total_cmp(&y.0));
        let value = |bits: u16| f64::from(f16_to_f32(bits));
        // Halves whose magnitudes lie in [2^-10, 2^10] (so a * b + c is
        // exact in f64), zeros, and halves near the top of the range.
        let mut state = 0x2545_f491u32;
        let mut list: Vec<u16> = vec![0x0000, 0x8000, 0x3c00, 0xbc00, 0x7bff, 0x3555, 0xc0f3];
        while list.len() < 40 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let exponent = 5 + (state >> 8) % 21; // biased 5..=25
            list.push(((state >> 16) & 0x8000 | exponent << 10 | state & 0x3ff) as u16);
        }
        // A source's two halves after its swizzle, absolute value and
        // negation: the pair (0), the low half (2) or the high half (3).
        let operand = |word: u32, swizzle: u32, abs: bool, neg: bool| -> [f64; 2] {
            let (low, high) = (word as u16, (word >> 16) as u16);
            let pair = match swizzle {
                0 => [low, high],
                2 => [low, low],
                _ => [high, high],
            };
            pair.map(|h| {
                let h = if abs { h & 0x7fff } else { h };
                value(if neg { h ^ 0x8000 } else { h })
            })
        };
        let pack = |pair: [u16; 2]| u32::from(pair[0]) | u32::from(pair[1]) << 16;
        let mut case = 0u32;
        for window in list.windows(6).step_by(2) {
            let a = pack([window[0], window[1]]);
            let b = pack([window[2], window[3]]);
            let c = pack([window[4], window[5]]);
            for (swizzles, modifiers) in [
                (0u32, 0u32),
                (0x2_3, 0b01_10),
                (0x3_2, 0b10_01),
                (0x0_0, 0b11_11),
            ] {
                case += 1;
                let (sa, sb) = (swizzles >> 4 & 3, swizzles & 3);
                let (abs_a, neg_a) = (modifiers & 8 != 0, modifiers & 4 != 0);
                let (abs_b, neg_b) = (modifiers & 2 != 0, modifiers & 1 != 0);
                let saturate = case.is_multiple_of(3);
                let x = operand(a, sa, abs_a, neg_a);
                let y = operand(b, sb, abs_b, neg_b);
                let z = operand(c, 0, false, case.is_multiple_of(2));
                let fields = |opcode: u128| {
                    vec![
                        (0, 12, opcode),
                        (16, 8, 3),
                        (24, 8, 0),
                        (32, 8, 1),
                        (60, 2, u128::from(sb)),
                        (62, 1, u128::from(abs_b)),
                        (63, 1, u128::from(neg_b)),
                        (72, 1, u128::from(neg_a)),
                        (73, 1, u128::from(abs_a)),
                        (74, 2, u128::from(sa)),
                        (77, 1, u128::from(saturate)),
                    ]
                };
                let finish = |exact: [f64; 2]| {
                    pack(exact.map(|v| {
                        let v = if saturate { v.clamp(0.0, 1.0) } else { v };
                        // Saturation sends -0 (and NaN) to +0.
                        let v = if saturate && (v == 0.0 || v.is_nan()) {
                            0.0
                        } else {
                            v
                        };
                        nearest_half(&halves, v)
                    }))
                };
                let mut fma = fields(0x231);
                fma.extend([(64, 8, 2), (84, 1, u128::from(case.is_multiple_of(2)))]);
                let checks = [
                    (
                        "HADD2",
                        word(&fields(0x230)),
                        finish([x[0] + y[0], x[1] + y[1]]),
                    ),
                    (
                        "HMUL2",
                        word(&fields(0x232)),
                        finish([x[0] * y[0], x[1] * y[1]]),
                    ),
                    (
                        "HFMA2",
                        word(&fma),
                        finish([x[0] * y[0] + z[0], x[1] * y[1] + z[1]]),
                    ),
                ];
                for (name, instruction, expected) in checks {
                    let (registers, _) = run(&[a, b, c], &[instruction]);
                    assert_eq!(
                        registers[&3], expected,
                        "{name} {a:#010x} {b:#010x} {c:#010x} swizzles {swizzles:#x} \
                         modifiers {modifiers:#06b} saturate {saturate}"
                    );
                }
            }
        }
        // (1 + 2^-10)^2 - (1 + 2^-9) is 2^-20 fused, 0 if the product
        // were rounded first.
        let fma = word(&[
            (0, 12, 0x231),
            (16, 8, 3),
            (24, 8, 0),
            (32, 8, 1),
            (64, 8, 2),
        ]);
        let (registers, _) = run(&[0x3c01_3c01, 0x3c01_3c01, 0xbc02_bc02], &[fma]);
        assert_eq!(registers[&3], 0x0010_0010);
    }

    #[test]
    fn texture_samples_write_their_components_in_mask_order() {
        // TEX.LZ (2D, handle c[0x0][0x40]) with x in R0, y in R1, d = R4,
        // a second destination R8 (or RZ), a mask and packed halves.
        let sample = |mask: u8, d2: u8, half: bool| {
            word(&[
                (0, 12, 0xb60),
                (16, 8, 4),
                (24, 8, 0),
                (32, 8, 1),
                (40, 14, 0x10),
                (54, 5, 0),
                (61, 3, 1),
                (64, 8, u128::from(d2)),
                (72, 4, u128::from(mask)),
                (79, 1, u128::from(half)),
                (81, 3, 7),
                (87, 3, 1),
            ])
        };
        // A 4 x 4 texture whose texel (x, y) holds 1 + x + 4y + 0.25c in
        // component c (exact in halves).
        let component = |x: u32, y: u32, c: u32| 1.0 + (x + 4 * y) as f32 + 0.25 * c as f32;
        let texels: Vec<[u32; 4]> = (0..16u32)
            .map(|n| [0, 1, 2, 3].map(|c| component(n % 4, n / 4, c).to_bits()))
            .collect();
        for mask in 1..16u8 {
            for d2 in [255u8, 8] {
                for half in [false, true] {
                    let program = [
                        mov(0, 0.625f32.to_bits()),
                        mov(1, 0.375f32.to_bits()),
                        sample(mask, d2, half),
                        EXIT,
                    ];
                    let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
                    let layout = Layout::workgroup([1, 1, 1]);
                    let (translated, registers, _) =
                        translate_with_registers(&code, &layout).unwrap();
                    let texture = translated
                        .descriptors
                        .iter()
                        .find(|d| d.cbuf_offset == 0x40)
                        .unwrap();
                    let inputs = Inputs {
                        workgroup_count: [1, 1, 1],
                        images: HashMap::from([(
                            (0, texture.binding),
                            Image {
                                width: 4,
                                height: 4,
                                depth: 1,
                                layers: 1,
                                texels: texels.clone().into(),
                            },
                        )]),
                        ..Inputs::default()
                    };
                    let machine = Machine::new(&translated.spirv);
                    let report = machine.simulate(&inputs);
                    assert!(report.problems.is_empty(), "{:?}", report.problems);
                    let variables = &report.invocations[0];
                    let register = |n: u8| registers.get(&n).map(|v| variables[v][0] as u32);
                    // Texel (2, 1): the components in mask order, packed
                    // in pairs when half; components 2-3 (the third and
                    // fourth words, or the second packed word) go to R8 when
                    // it is a destination.
                    let mut words: Vec<u32> = (0..4u32)
                        .filter(|c| mask >> c & 1 != 0)
                        .map(|c| component(2, 1, c).to_bits())
                        .collect();
                    if half {
                        words = words
                            .chunks(2)
                            .map(|pair| {
                                let h = |bits: u32| u32::from(f32_to_f16(f32::from_bits(bits)));
                                h(pair[0]) | pair.get(1).map_or(0, |&b| h(b)) << 16
                            })
                            .collect();
                    }
                    let per_register = if half { 1 } else { 2 };
                    for (n, &expected) in words.iter().enumerate() {
                        let target = if d2 == 255 || n < per_register {
                            4 + n as u8
                        } else {
                            d2 + (n - per_register) as u8
                        };
                        assert_eq!(
                            register(target),
                            Some(expected),
                            "mask {mask:#x} d2 {d2} half {half}: word {n}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn divergent_branches_match_a_per_invocation_model() {
        // LOP3.LUT Rd, Ra, imm, RZ, a & b.
        let and = |d: u128, a: u128, imm: u32| {
            word(&[
                (0, 12, 0x812),
                (16, 8, d),
                (24, 8, a),
                (32, 32, u128::from(imm)),
                (64, 8, 255),
                (72, 8, 0xc0),
                (81, 3, 7),
            ])
        };
        let program = [
            // 0: S2R R0, SR_TID.X; 1: R2 = R0 & 7
            word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0x21)]),
            and(2, 0, 7),
            // 2: ISETP.LT P0, R1, R2; 3: @!P0 BRA 7
            less(0, 1, 2),
            bra(3, 7, 8),
            // 4: R1 += 1; 5: R3 += 3; 6: BRA 2
            add(1, 1, 1),
            add(3, 3, 3),
            bra(6, 2, 7),
            // 7: R4 = R0 & 1; 8: ISETP.LT P1, RZ, R4; 9: @P1 BRA 11
            and(4, 0, 1),
            less(1, 255, 4),
            bra(9, 11, 1),
            // 10: R3 += 100; 11: R3 += 1
            add(3, 3, 100),
            add(3, 3, 1),
        ];
        // Two subgroups, the second partly filled.
        let (registers, _, problems) = run_group(40, &[], &program);
        assert!(problems.is_empty(), "{problems:?}");
        for (n, registers) in registers.iter().enumerate() {
            let n = n as u32;
            // The same control flow, run for one invocation.
            let mut r3 = 0;
            for _ in 0..n & 7 {
                r3 += 3;
            }
            if n & 1 == 0 {
                r3 += 100;
            }
            r3 += 1;
            assert_eq!(registers[&1], n & 7, "invocation {n}: iterations");
            assert_eq!(registers[&3], r3, "invocation {n}");
        }
    }

    #[test]
    fn texture_queries_take_the_view_of_the_handle_s_other_uses() {
        // TEX.LZ R8, R1 (dimension d, handle c[0x0][0x40]) then TXQ R4,
        // level R0 = 0, mask 0xf: the size in the view the sample uses
        // (layers or depth third, a 1D array's layers second) and the
        // level count; without a sample, as a 2D array.
        let tex = |dimension: u128| {
            word(&[
                (0, 12, 0xb60),
                (16, 8, 8),
                (24, 8, 1),
                (32, 8, 255),
                (40, 14, 0x10),
                (61, 3, dimension),
                (64, 8, 255),
                (72, 4, 1),
                (81, 3, 7),
                (87, 3, 1),
            ])
        };
        let txq = word(&[
            (0, 12, 0xb6f),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 255),
            (40, 14, 0x10),
            (64, 8, 255),
            (72, 4, 0xf),
        ]);
        let image = |width: u32, height: u32, depth: u32, layers: u32| Image {
            width,
            height,
            depth,
            layers,
            texels: vec![[0; 4]; (width * height * depth * layers) as usize].into(),
        };
        // (the sample's dimension, if any; level 0; further levels; the
        // query's results).
        type Case = (Option<u128>, Image, Vec<Image>, [u32; 4]);
        let cases: [Case; 6] = [
            (
                Some(5),
                image(4, 2, 1, 3),
                vec![image(2, 1, 1, 3)],
                [4, 2, 3, 2],
            ),
            (Some(2), image(4, 2, 5, 1), Vec::new(), [4, 2, 5, 1]),
            (Some(4), image(8, 1, 1, 3), Vec::new(), [8, 3, 1, 1]),
            (Some(3), image(4, 4, 1, 6), Vec::new(), [4, 4, 1, 1]),
            (Some(7), image(4, 4, 1, 12), Vec::new(), [4, 4, 2, 1]),
            (None, image(4, 2, 1, 3), Vec::new(), [4, 2, 3, 1]),
        ];
        for (dimension, base, mips, expected) in cases {
            let mut program = vec![mov(0, 0), mov(1, 0), mov(2, 0), mov(3, 0)];
            program.extend(dimension.map(tex));
            program.extend([txq, EXIT]);
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let bindings: Vec<u32> = translated
                .descriptors
                .iter()
                .filter(|d| d.cbuf_offset == 0x40)
                .map(|d| d.binding)
                .collect();
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: bindings.iter().map(|&b| ((0, b), base.clone())).collect(),
                mips: bindings.iter().map(|&b| ((0, b), mips.clone())).collect(),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let got: Vec<u32> = (4..8u8)
                .map(|n| report.invocations[0][&registers[&n]][0] as u32)
                .collect();
            assert_eq!(got, expected, "dimension {dimension:?}");
        }
    }

    #[test]
    fn texture_queries_give_the_bound_texture_s_dimensions() {
        // TXQ R4, (handle c[0x0][0x40]), level R0 = 0, a mask.
        let query = |mask: u8| {
            word(&[
                (0, 12, 0xb6f),
                (16, 8, 4),
                (24, 8, 0),
                (32, 8, 255),
                (40, 14, 0x10),
                (54, 5, 0),
                (64, 8, 255),
                (72, 4, u128::from(mask)),
            ])
        };
        // Width, height, depth (1 for a 2D texture) and level count.
        let expected = [6u32, 8, 1, 1];
        for mask in 1..16u8 {
            let code: Vec<_> = [mov(0, 0), query(mask), EXIT]
                .iter()
                .map(|&raw| decode(raw))
                .collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            let texture = translated
                .descriptors
                .iter()
                .find(|d| d.cbuf_offset == 0x40)
                .unwrap();
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([(
                    (0, texture.binding),
                    Image {
                        width: 6,
                        height: 8,
                        depth: 1,
                        layers: 1,
                        texels: vec![[0; 4]; 48].into(),
                    },
                )]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let written: Vec<u32> = (0..4)
                .filter(|c| mask >> c & 1 != 0)
                .map(|c| expected[c])
                .collect();
            for (n, &value) in written.iter().enumerate() {
                let variable = registers[&(4 + n as u8)];
                assert_eq!(
                    report.invocations[0][&variable][0] as u32, value,
                    "mask {mask:#x}: word {n}"
                );
            }
        }
    }

    #[test]
    fn bindless_per_tap_gathers_select_the_bound_numeric_view() {
        use echora_shader_abi::{TEXTURE_POOL_SET, texture_pool};
        // UMOV UR4, 1. TLD4.PTP.G uses four separate offsets:
        // (-1, 0), (1, 0), (0, -1), (0, 1).
        let program = [
            word(&[(0, 12, 0x882), (16, 8, 4), (32, 32, 1)]),
            mov(0, 0.5f32.to_bits()),
            mov(1, 0.5f32.to_bits()),
            mov(2, 0x0001_003f),
            mov(3, 0x0100_3f00),
            word(&[
                (0, 12, 0xf63),
                (16, 8, 12),
                (24, 8, 0),
                (32, 8, 2),
                (40, 6, 4),
                (61, 3, 1),
                (64, 8, 14),
                (72, 4, 15),
                (76, 2, 2),
                (81, 3, 7),
                (87, 2, 1),
                (91, 1, 1),
            ]),
            EXIT,
        ];
        let code: Vec<_> = program.into_iter().map(decode).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1; 3])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let image = |base: u32| Image {
            width: 4,
            height: 4,
            depth: 1,
            layers: 1,
            texels: (0..16).map(|i| [0, base + i, 0, 0]).collect(),
        };
        for (flags, base) in [
            (0, 1.0f32.to_bits()),
            (texture_pool::FLAG_INTEGER, 100),
            (
                texture_pool::FLAG_INTEGER | texture_pool::FLAG_SIGNED,
                (-100i32) as u32,
            ),
        ] {
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1; 3],
                image_arrays: HashMap::from([
                    (
                        (TEXTURE_POOL_SET, texture_pool::SAMPLED_2D, 1),
                        image(1.0f32.to_bits()),
                    ),
                    ((TEXTURE_POOL_SET, texture_pool::UINT_2D, 1), image(base)),
                ]),
                uniforms: HashMap::from([(
                    (TEXTURE_POOL_SET, texture_pool::FLAGS),
                    [0, flags].into_iter().flat_map(u32::to_le_bytes).collect(),
                )]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let actual = std::array::from_fn(|n| {
                report.invocations[0][&registers[&(12 + n as u8)]][0] as u32
            });
            // The common base is (1, 1) in this four-wide image.
            assert_eq!(actual, [4, 6, 1, 9].map(|i| base + i), "flags {flags}");
        }
    }

    #[test]
    fn bindless_queries_read_the_selected_numeric_view() {
        use echora_shader_abi::{TEXTURE_POOL_SET, texture_pool};

        // TXQ.B R4, R0 (handle), R1 (level 0), xyzw.
        let query = word(&[
            (0, 12, 0x370),
            (16, 8, 4),
            (24, 8, 0),
            (59, 1, 1),
            (64, 8, 255),
            (72, 4, 0xf),
        ]);
        let program = [mov(0, 1), mov(1, 0), query, EXIT];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let image = |width, height| Image {
            width,
            height,
            depth: 1,
            layers: 1,
            texels: vec![[0; 4]; (width * height) as usize].into(),
        };
        let image_arrays = HashMap::from([
            ((TEXTURE_POOL_SET, texture_pool::SAMPLED_2D, 1), image(6, 8)),
            ((TEXTURE_POOL_SET, texture_pool::UINT_2D, 1), image(12, 16)),
        ]);
        for (flags, expected) in [
            (0, [6, 8, 1, 1]),
            (texture_pool::FLAG_INTEGER, [12, 16, 1, 1]),
            (
                texture_pool::FLAG_INTEGER | texture_pool::FLAG_SIGNED,
                [12, 16, 1, 1],
            ),
        ] {
            let uniforms = HashMap::from([(
                (TEXTURE_POOL_SET, texture_pool::FLAGS),
                [0, flags].into_iter().flat_map(u32::to_le_bytes).collect(),
            )]);
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1; 3],
                image_arrays: image_arrays.clone(),
                uniforms,
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let actual =
                std::array::from_fn(|n| report.invocations[0][&registers[&(4 + n as u8)]][0]);
            assert_eq!(actual, expected, "numeric flags {flags}");
        }
    }

    #[test]
    fn bindless_samples_read_the_texture_pool_entry_their_handle_names() {
        use echora_shader_abi::{
            SAMPLER_INDEX_SHIFT, TEXTURE_POOL_CAPACITY_SPEC_ID, TEXTURE_POOL_SET, texture_pool,
        };
        // TEX.B.LZ R4, R0 (x, y in R0 and R1), R2 (the handle), 2D, xyzw.
        let sample = word(&[
            (0, 12, 0x361),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 2),
            (59, 1, 1),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 0xf),
            (81, 3, 7),
            (87, 3, 1),
        ]);
        // Entries 5 and 6 of the pool's 2D views: 2 x 2 textures whose
        // texel (x, y) holds the entry, x, y and 7 as floats.
        let entry = |index: u32| Image {
            width: 2,
            height: 2,
            depth: 1,
            layers: 1,
            texels: (0..4u32)
                .map(|n| [index as f32, (n % 2) as f32, (n / 2) as f32, 7.0].map(f32::to_bits))
                .collect(),
        };
        let image_arrays = HashMap::from([
            ((TEXTURE_POOL_SET, texture_pool::SAMPLED_2D, 5), entry(5)),
            ((TEXTURE_POOL_SET, texture_pool::SAMPLED_2D, 6), entry(6)),
            // Entry 6's unsigned view, read when its flag says integer.
            (
                (TEXTURE_POOL_SET, texture_pool::UINT_2D, 6),
                Image {
                    width: 2,
                    height: 2,
                    depth: 1,
                    layers: 1,
                    texels: (0..4u32).map(|n| [60, 61, 62, 60 + n]).collect(),
                },
            ),
        ]);
        let float = |values: [f32; 4]| values.map(f32::to_bits);
        // (handle, the pool's capacity, whether entry 6 is integer, the
        // texel expected at (1, 0)).
        let cases = [
            (
                5 | 3 << SAMPLER_INDEX_SHIFT,
                16,
                false,
                float([5.0, 1.0, 0.0, 7.0]),
            ),
            (6, 16, false, float([6.0, 1.0, 0.0, 7.0])),
            (6, 16, true, [60, 61, 62, 61]),
            // Past the capacity: zeros.
            (6, 6, false, [0; 4]),
        ];
        for (handle, capacity, integer, expected) in cases {
            // The flags buffer: a word per entry, bit 0 for integer.
            let flags: Vec<u8> = (0..16u32)
                .flat_map(|n| u32::from(integer && n == 6).to_le_bytes())
                .collect();
            let program = [
                mov(0, 0.75f32.to_bits()),
                mov(1, 0.25f32.to_bits()),
                mov(2, handle),
                sample,
                EXIT,
            ];
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                image_arrays: image_arrays.clone(),
                uniforms: HashMap::from([((TEXTURE_POOL_SET, texture_pool::FLAGS), flags)]),
                specialization: HashMap::from([(TEXTURE_POOL_CAPACITY_SPEC_ID, capacity)]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            for (n, value) in expected.iter().enumerate() {
                let variable = registers[&(4 + n as u8)];
                assert_eq!(
                    report.invocations[0][&variable][0] as u32, *value,
                    "handle {handle:#x} capacity {capacity} integer {integer}: component {n}"
                );
            }
        }
        // The sampler the handle names (its high 12 bits, an element of the
        // pool's sampler array) by `Inputs::sampler_arrays`: sampler 3
        // clamps to a border of 9.0, sampler 4 has no state of its own
        // (clamped to the edge). Past the right edge (x 1.25).
        for (sampler, expected) in [(3u32, [9.0f32; 4]), (4, [5.0, 1.0, 0.0, 7.0])] {
            let program = [
                mov(0, 1.25f32.to_bits()),
                mov(1, 0.25f32.to_bits()),
                mov(2, 5 | sampler << SAMPLER_INDEX_SHIFT),
                sample,
                EXIT,
            ];
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                image_arrays: image_arrays.clone(),
                sampler_arrays: HashMap::from([(
                    (TEXTURE_POOL_SET, texture_pool::SAMPLERS, 3),
                    Sampler {
                        address: [Address::ClampToBorder; 3],
                        border: [9.0f32.to_bits(); 4],
                        ..Sampler::default()
                    },
                )]),
                uniforms: HashMap::from([((TEXTURE_POOL_SET, texture_pool::FLAGS), vec![0; 64])]),
                specialization: HashMap::from([(TEXTURE_POOL_CAPACITY_SPEC_ID, 16)]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let got: Vec<f32> = (4..8u8)
                .map(|n| f32::from_bits(report.invocations[0][&registers[&n]][0] as u32))
                .collect();
            assert_eq!(got, expected, "sampler {sampler}");
        }
    }

    #[test]
    fn samples_through_one_handle_share_its_pool_loads() {
        use echora_shader_abi::{TEXTURE_POOL_SET, texture_pool};
        // Four TEX.B.LZ R4.., R0 (x, y in R0 and R1), R2 (the handle), each
        // at x += 0.5 (as a MOV to R0 between them).
        let sample = word(&[
            (0, 12, 0x361),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 2),
            (59, 1, 1),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 0xf),
            (81, 3, 7),
            (87, 3, 1),
        ]);
        // R8 accumulates each sample's first component.
        let accumulate = word(&[
            (0, 12, 0x210),
            (16, 8, 8),
            (24, 8, 8),
            (32, 8, 4),
            (64, 8, 255),
            (77, 3, 7),
            (81, 3, 7),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        let mut program = vec![mov(1, 0.25f32.to_bits()), mov(2, 3)];
        for x in [0.25f32, 0.75, 0.25, 0.75] {
            program.extend([mov(0, x.to_bits()), sample, accumulate]);
        }
        program.push(EXIT);
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        // The handle's float sampler, float view and flags are loaded
        // once. Each integer branch loads its sampler and chooses between
        // the signed and unsigned views.
        let chains = {
            let words = &translated.spirv;
            let mut at = 5;
            let mut count = 0;
            while at < words.len() {
                count += usize::from(words[at] & 0xffff == u32::from(op::ACCESS_CHAIN));
                at += (words[at] >> 16) as usize;
            }
            count
        };
        assert_eq!(chains, 3 + 4 * 3);
        // An integer entry 3 holding x + 10 in its first component.
        let image = Image {
            width: 2,
            height: 2,
            depth: 1,
            layers: 1,
            texels: (0..4u32).map(|n| [n % 2 + 10, 0, 0, 0]).collect(),
        };
        let flags: Vec<u8> = (0..4u32)
            .flat_map(|n| u32::from(n == 3).to_le_bytes())
            .collect();
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            image_arrays: HashMap::from([((TEXTURE_POOL_SET, texture_pool::UINT_2D, 3), image)]),
            uniforms: HashMap::from([((TEXTURE_POOL_SET, texture_pool::FLAGS), flags)]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert_eq!(
            report.invocations[0][&registers[&8]][0] as u32,
            10 + 11 + 10 + 11
        );
    }

    #[test]
    fn a_loop_inside_a_branch_reads_its_registers_afresh_each_pass() {
        // R0 = 0, R1 = 3 (instructions 0 and 1).
        // 2: ISETP.LT P0, R0, R1; 3: @!P0 BRA 8;
        // 4: IADD3 R2, R2, R0 (R0 read before this pass writes it);
        // 5: R0 += 1; 6: ISETP.LT P1, R0, R1; 7: @P1 BRA 4
        let body = [
            less(0, 0, 1),
            bra(3, 8, 8),
            word(&[
                (0, 12, 0x210),
                (16, 8, 2),
                (24, 8, 2),
                (32, 8, 0),
                (64, 8, 255),
                (77, 3, 7),
                (81, 3, 7),
                (84, 3, 7),
                (87, 3, 7),
            ]),
            add(0, 0, 1),
            less(1, 0, 1),
            bra(7, 4, 1),
        ];
        let (r, _) = run(&[0, 3], &body);
        assert_eq!((r[&0], r[&2]), (3, 3));
        let (r, _) = run(&[5, 3], &body);
        assert_eq!((r[&0], r[&2]), (5, 0));
    }

    #[test]
    fn chained_packed_multiplies_reuse_inputs_and_the_accumulator_bit_for_bit() {
        use crate::compute::MatrixPath;
        // A chain as the upscaler's: pairs of HMMA.16816 sharing A (R0-R3)
        // with B from R4/R6 and then R24/R26, accumulating in place in
        // R16 and R20 after a first pair from C in R8 and R12. Run as is
        // with reuse of A, B and previous D as C, then with identity
        // moves after each HMMA to force fresh loads. The D bits must
        // agree, and the chain must load fewer matrices.
        let halves = |lane: usize, register: u8| {
            let mut state = 0x5eed ^ (lane as u32) << 8 ^ u32::from(register) << 16;
            let mut half = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let exponent = 11 + (state >> 8) % 6;
                (state >> 16) & 0x8000 | exponent << 10 | state & 0x3ff
            };
            u64::from(half() | half() << 16)
        };
        let copy = |r: u128| word(&[(0, 12, 0x202), (16, 8, r), (32, 8, r), (72, 4, 0xf)]);
        for single in [false, true] {
            let hmma = |d: u128, b: u128, c: u128| {
                word(&[
                    (0, 12, 0x23c),
                    (16, 8, d),
                    (24, 8, 0),
                    (32, 8, b),
                    (64, 8, c),
                    (75, 1, 1),
                    (76, 1, u128::from(single)),
                ])
            };
            let mut chain = vec![hmma(16, 4, 8), hmma(20, 6, 12)];
            for step in 0..6 {
                let b = if step % 2 == 0 { (24, 26) } else { (4, 6) };
                chain.push(hmma(16, b.0, 16));
                chain.push(hmma(20, b.1, 20));
            }
            // Rewrite D and the first register of each input.
            let width = if single { 4 } else { 2 };
            let mut defeated = Vec::new();
            for &instruction in &chain {
                defeated.push(instruction);
                let d = (instruction >> 16) & 0xff;
                for n in 0..width {
                    defeated.push(copy(d + n));
                }
                defeated.push(copy(0));
                defeated.push(copy((instruction >> 32) & 0xff));
            }
            let run = |program: &[u128]| {
                let mut program = program.to_vec();
                program.push(EXIT);
                let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
                let layout = Layout {
                    matrices: MatrixPath::Cooperative32,
                    ..Layout::workgroup([32, 1, 1])
                };
                let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
                assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
                let mut loads = 0;
                let mut at = 5;
                while at < translated.spirv.len() {
                    let word = translated.spirv[at];
                    if word as u16 == op::COOPERATIVE_MATRIX_LOAD {
                        loads += 1;
                    }
                    at += ((word >> 16) as usize).max(1);
                }
                let report = Machine::new(&translated.spirv).run_workgroup_with(
                    32,
                    32,
                    |lane| {
                        HashMap::from([
                            (27, vec![lane as u64, 0, 0]),
                            (29, vec![lane as u64]),
                            (40, vec![0]),
                            (41, vec![lane as u64]),
                        ])
                    },
                    |lane| {
                        (0..32u8)
                            .filter_map(|n| {
                                let value = if single && (8..16).contains(&n) {
                                    let bits = halves(lane, n) as u16;
                                    u64::from(f16_to_f32(bits).to_bits())
                                } else {
                                    halves(lane, n)
                                };
                                registers.get(&n).map(|&variable| (variable, vec![value]))
                            })
                            .collect()
                    },
                );
                assert!(report.problems.is_empty(), "{:?}", report.problems);
                let d: Vec<Vec<u32>> = (0..32)
                    .map(|lane| {
                        (16..36u8)
                            .filter_map(|n| registers.get(&n))
                            .map(|v| report.invocations[lane][v][0] as u32)
                            .collect()
                    })
                    .collect();
                (d, loads)
            };
            // Compare RZ with explicit zero registers for a single HMMA,
            // a packed pair and a pair with one nonzero accumulator.
            for upper in [None, Some(255), Some(12)] {
                let mut direct = vec![hmma(16, 4, 255)];
                let end = if upper == Some(255) { 16 } else { 12 };
                let mut explicit: Vec<_> = (8..end)
                    .map(|r| word(&[(0, 12, 0x202), (16, 8, r), (32, 8, 255), (72, 4, 0xf)]))
                    .collect();
                explicit.push(hmma(16, 4, 8));
                if let Some(c) = upper {
                    direct.push(hmma(20, 6, c));
                    explicit.push(hmma(20, 6, 12));
                }
                let (actual, loads) = run(&direct);
                let (reference, baseline) = run(&explicit);
                assert_eq!(actual, reference, "single {single}, upper {upper:?}");
                assert_eq!(baseline - loads, if upper == Some(12) { 0 } else { 1 });
            }
            let ((reused, fewer), (stored, all)) = (run(&chain), run(&defeated));
            assert_eq!(reused, stored, "single {single}");
            assert!(
                fewer < all,
                "single {single}: {fewer} loads, {all} without reuse"
            );

            // Alternating B groups hit the second slot after the
            // first two pairs. A write to either group blocks its reuse.
            let (alternating, loads) = run(&chain[..8]);
            for (at, b) in [(4, 4), (6, 24)] {
                let mut rewritten = chain[..8].to_vec();
                rewritten.insert(at, copy(b));
                let (actual, reloads) = run(&rewritten);
                assert_eq!(actual, alternating);
                assert_eq!(loads + 1, reloads);
            }

            // Two accumulations use disjoint registers. The intervening
            // multiply preserves the first product and vice versa.
            let interleaved = [
                hmma(16, 4, 8),
                hmma(20, 6, 12),
                hmma(28, 4, 8),
                hmma(32, 6, 12),
                hmma(16, 24, 16),
                hmma(20, 26, 20),
                hmma(28, 24, 28),
                hmma(32, 26, 32),
            ];
            let rematerialized = [
                interleaved[0],
                interleaved[1],
                copy(16),
                interleaved[2],
                interleaved[3],
                copy(28),
                interleaved[4],
                interleaved[5],
                interleaved[6],
                interleaved[7],
            ];
            let (cached, count) = run(&interleaved);
            let (uncached, all) = run(&rematerialized);
            assert_eq!(cached, uncached, "interleaved single {single}");
            assert_eq!(all - count, 2, "interleaved C loads for single {single}");

            // A pair shares B with the next pair. Rewriting any word,
            // even with its old value, must force the matrix to reload.
            let (first, second) = interleaved.split_at(2);
            let (expected, reused_loads) = run(&interleaved[..4]);
            for b in 4..8 {
                let (actual, loads) = run(&[first, &[copy(b)], &second[..2]].concat());
                assert_eq!(actual, expected, "B register {b}, single {single}");
                assert_eq!(loads, reused_loads + 1);
            }
            // A pair must match both halves in order.
            let swapped = [hmma(28, 6, 8), hmma(32, 4, 12)];
            let (actual, loads) = run(&[first, &swapped].concat());
            let (reference, reloads) = run(&[first, &[copy(4)], &swapped].concat());
            assert_eq!(actual, reference);
            assert_eq!(loads, reloads);

            // A single group can use either half. Rewrite each live word
            // to force a fresh, low-half load for the reference result.
            for b in [4, 6] {
                for c in [8, 255] {
                    let next = [hmma(28, b, c)];
                    let (actual, loads) = run(&[first, &next].concat());
                    for r in b..b + 2 {
                        let (reference, reloads) = run(&[first, &[copy(r)], &next].concat());
                        assert_eq!(actual, reference);
                        assert_eq!(loads + 1, reloads);
                    }
                }
            }
            // Reuse an upper-half product only in that same half.
            for b in [4, 6] {
                let next = [hmma(28, 6, 8), copy(0), hmma(32, b, 28)];
                let (actual, loads) = run(&[first, &next].concat());
                let forced = [next[0], next[1], copy(28), next[2]];
                let (reference, reloads) = run(&[first, &forced].concat());
                assert_eq!(actual, reference);
                assert_eq!(loads + usize::from(b == 6), reloads);
            }
            // K=8 uses only the first word per group. K=16 must
            // reload the second word even when no register changed.
            let narrow = |insn: u128| insn & !(1 << 75);
            // The high half of a K=8 pair ignores the second word too.
            let pair = [narrow(first[0]), narrow(first[1])];
            let upper = narrow(hmma(28, 6, 8));
            let (actual, loads) = run(&[pair[0], pair[1], copy(7), upper]);
            let (reference, reloads) = run(&[pair[0], pair[1], copy(6), upper]);
            assert_eq!(actual, reference);
            assert_eq!(loads + 1, reloads);
            let left = narrow(hmma(16, 4, 8));
            let right = narrow(hmma(28, 4, 8));
            let (actual, loads) = run(&[left, copy(5), right]);
            let (reference, reloads) = run(&[left, copy(4), right]);
            assert_eq!(actual, reference);
            assert_eq!(loads + 1, reloads);
            let (actual, loads) = run(&[left, hmma(28, 4, 8)]);
            let (reference, reloads) = run(&[left, copy(4), hmma(28, 4, 8)]);
            assert_eq!(actual, reference);
            assert_eq!(loads, reloads);

            // The result overwrites a B source. Keying on versions
            // after the result write would incorrectly reuse stale B.
            // Put the second B outside R4-R7 so both precisions keep
            // the same pairs with or without the intervening copy.
            let overwrite = [hmma(4, 4, 8), hmma(20, 24, 12)];
            let following = [hmma(28, 4, 8), hmma(32, 24, 12)];
            let (actual, loads) = run(&[&overwrite[..], &following].concat());
            let (reference, reloads) = run(&[&overwrite[..], &[copy(4)], &following].concat());
            assert_eq!(actual, reference);
            assert_eq!(loads, reloads);

            // With FP32 outputs, R4-R7 overlap the next B. The middle
            // two instructions pair and the last uses their first half.
            // Inserting a copy changes that pairing and costs one load.
            let overlap_b = [hmma(4, 4, 8), hmma(20, 6, 12)];
            let (actual, loads) = run(&[&overlap_b[..], &second[..2]].concat());
            let (reference, reloads) = run(&[&overlap_b[..], &[copy(4)], &second[..2]].concat());
            assert_eq!(actual, reference);
            assert_eq!(loads + usize::from(single), reloads);

            // Overlapping destinations leave the second product's words in
            // the shared registers. The following pair reads those words.
            let overlapping = [
                hmma(16, 4, 8),
                hmma(17, 6, 12),
                hmma(28, 24, 16),
                hmma(32, 26, 17),
            ];
            let staged = [
                overlapping[0],
                overlapping[1],
                copy(16),
                overlapping[2],
                overlapping[3],
            ];
            let (result, loads) = run(&overlapping);
            let (reference, reference_loads) = run(&staged);
            assert_eq!(result, reference, "overlapping outputs for single {single}");
            assert_eq!(loads, reference_loads);

            let partial = [hmma(254, 4, 8), hmma(16, 24, 254)];
            let staged = [partial[0], copy(254), partial[1]];
            let (result, loads) = run(&partial);
            let (reference, reference_loads) = run(&staged);
            assert_eq!(result, reference, "discarded outputs for single {single}");
            assert_eq!(loads, reference_loads);
        }
    }

    #[test]
    fn packed_cooperative_multiplies_give_the_same_results() {
        use crate::compute::MatrixPath;
        // Halves with magnitudes in [2^-4, 2^4] from a sequence, as each
        // lane's register bits.
        let halves = |seed: u32, lane: usize, register: u8| {
            let mut state = seed ^ (lane as u32) << 8 ^ u32::from(register) << 16;
            let mut half = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let exponent = 11 + (state >> 8) % 9;
                (state >> 16) & 0x8000 | exponent << 10 | state & 0x3ff
            };
            u64::from(half() | half() << 16)
        };
        for (k16, single, pair) in [
            (true, true, true),
            (true, false, true),
            (true, true, false),
            (false, false, false),
            (false, true, true),
        ] {
            let hmma = |d: u128, b: u128, c: u128| {
                word(&[
                    (0, 12, 0x23c),
                    (16, 8, d),
                    (24, 8, 0),
                    (32, 8, b),
                    (64, 8, c),
                    (75, 1, u128::from(k16)),
                    (76, 1, u128::from(single)),
                ])
            };
            // A in R0-R3, B in R4-R5 (and R6-R7), C from R8 (and R12), D
            // from R16 (and R20).
            let mut program = vec![hmma(16, 4, 8)];
            if pair {
                program.push(hmma(20, 6, 12));
            }
            program.push(EXIT);
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let run = |matrices, shared_bytes| {
                let layout = Layout {
                    matrices,
                    shared_bytes,
                    ..Layout::workgroup([64, 1, 1])
                };
                let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
                let report = Machine::new(&translated.spirv).run_workgroup_with(
                    64,
                    32,
                    |lane| {
                        HashMap::from([
                            (27, vec![lane as u64, 0, 0]),
                            (29, vec![lane as u64]),
                            (40, vec![(lane / 32) as u64]),
                            (41, vec![(lane % 32) as u64]),
                        ])
                    },
                    |lane| {
                        (0..16u8)
                            .filter_map(|n| {
                                let value = if single && n >= 8 {
                                    // A float C: a half's value widened.
                                    let bits = halves(7, lane, n) as u16;
                                    u64::from(f16_to_f32(bits).to_bits())
                                } else {
                                    halves(7, lane, n)
                                };
                                registers.get(&n).map(|&variable| (variable, vec![value]))
                            })
                            .collect()
                    },
                );
                assert!(
                    report.problems.is_empty(),
                    "{matrices:?}: {:?}",
                    report.problems
                );
                (0..64)
                    .map(|lane| {
                        (16..24u8)
                            .map(|n| {
                                registers
                                    .get(&n)
                                    .map(|v| report.invocations[lane][v][0] as u32)
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            };
            // Give the two subgroups different data. A large guest array
            // selects the compact fallback without changing the arithmetic.
            let plain = run(MatrixPath::Cooperative, None);
            assert_ne!(plain[0], plain[32]);
            assert!(plain[0][0].is_some());
            for shared in [None, Some(16 * 1024)] {
                let packed = run(MatrixPath::Cooperative32, shared);
                assert_eq!(
                    plain, packed,
                    "k16 {k16} single {single} pair {pair} shared {shared:?}"
                );
            }
        }
    }

    #[test]
    fn sixty_four_bit_arithmetic_carries_like_the_hardware() {
        /// IADD3 Rd, Pp, Pq, Ra, (-)Rb, Rc with carries in Pr, Ps (.X when
        /// `extended`; negation bits as given; 15 = !PT).
        #[allow(clippy::too_many_arguments)]
        fn iadd3(
            d: u128,
            p: u128,
            q: u128,
            a: u128,
            b: u128,
            negate_b: bool,
            c: u128,
            extended: bool,
            r: u128,
            s: u128,
        ) -> u128 {
            word(&[
                (0, 12, 0x210),
                (16, 8, d),
                (24, 8, a),
                (32, 8, b),
                (63, 1, u128::from(negate_b)),
                (64, 8, c),
                (74, 1, u128::from(extended)),
                (77, 4, s),
                (81, 3, p),
                (84, 3, q),
                (87, 4, r),
            ])
        }
        let pair = |r: &HashMap<u8, u32>, n: u8| u64::from(r[&n]) | u64::from(r[&(n + 1)]) << 32;
        let list = values(16);
        for window in list.windows(6).step_by(2) {
            let inputs = [
                window[0], window[1], window[2], window[3], window[4], window[5],
            ];
            let x = u64::from(inputs[0]) | u64::from(inputs[1]) << 32;
            let y = u64::from(inputs[2]) | u64::from(inputs[3]) << 32;
            let z = u64::from(inputs[4]) | u64::from(inputs[5]) << 32;
            // x + y: IADD3 R6, P0, PT, R0, R2, RZ; IADD3.X R7, R1, R3, RZ,
            // P0, !PT.
            let (r, _) = run(
                &inputs,
                &[
                    iadd3(6, 0, 7, 0, 2, false, 255, false, 7, 7),
                    iadd3(7, 7, 7, 1, 3, false, 255, true, 0, 15),
                ],
            );
            assert_eq!(pair(&r, 6), x.wrapping_add(y), "{x:#x} + {y:#x}");
            // x - y: IADD3 R6, P0, PT, R0, -R2, RZ; IADD3.X R7, R1, ~R3, RZ,
            // P0, !PT.
            let (r, _) = run(
                &inputs,
                &[
                    iadd3(6, 0, 7, 0, 2, true, 255, false, 7, 7),
                    iadd3(7, 7, 7, 1, 3, true, 255, true, 0, 15),
                ],
            );
            assert_eq!(pair(&r, 6), x.wrapping_sub(y), "{x:#x} - {y:#x}");
            // x + y + z: IADD3 R6, P0, P1, R0, R2, R4; IADD3.X R7, R1, R3,
            // R5, P0, P1.
            let (r, _) = run(
                &inputs,
                &[
                    iadd3(6, 0, 1, 0, 2, false, 4, false, 7, 7),
                    iadd3(7, 7, 7, 1, 3, false, 5, true, 0, 1),
                ],
            );
            assert_eq!(
                pair(&r, 6),
                x.wrapping_add(y).wrapping_add(z),
                "{x:#x} + {y:#x} + {z:#x}"
            );
            // y + (x << s): LEA R6, P0, R0, R2, s; LEA.HI.X R7, R0, R3, R1,
            // s, P0.
            for shift in [0u128, 1, 3, 17, 31] {
                let lea = |d: u128, b: u128, c: u128, high: bool, p: u128, carry: u128| {
                    word(&[
                        (0, 12, 0x211),
                        (16, 8, d),
                        (24, 8, 0),
                        (32, 8, b),
                        (64, 8, c),
                        (74, 1, u128::from(high)),
                        (75, 5, shift),
                        (80, 1, u128::from(high)),
                        (81, 3, p),
                        (87, 4, carry),
                    ])
                };
                let (r, _) = run(
                    &inputs,
                    &[lea(6, 2, 255, false, 0, 7), lea(7, 3, 1, true, 7, 0)],
                );
                assert_eq!(
                    pair(&r, 6),
                    y.wrapping_add(x << shift),
                    "{y:#x} + {x:#x} << {shift}"
                );
            }
            // IMAD.WIDE(.U32) R6, R0, R2, R4 and IMAD.HI(.U32) R6, R0, R2,
            // R4: a * b + R5:R4, the pair or its high word.
            for signed in [false, true] {
                let imad = |opcode: u128| {
                    word(&[
                        (0, 12, opcode),
                        (16, 8, 6),
                        (24, 8, 0),
                        (32, 8, 2),
                        (64, 8, 4),
                        (73, 1, u128::from(signed)),
                        (81, 3, 7),
                    ])
                };
                let product = if signed {
                    i64::from(inputs[0] as i32).wrapping_mul(i64::from(inputs[2] as i32)) as u64
                } else {
                    u64::from(inputs[0]) * u64::from(inputs[2])
                };
                let expected = product.wrapping_add(z);
                let (r, _) = run(&inputs, &[imad(0x225)]);
                assert_eq!(pair(&r, 6), expected, "IMAD.WIDE signed {signed}");
                let (r, _) = run(&inputs, &[imad(0x227)]);
                assert_eq!(r[&6], (expected >> 32) as u32, "IMAD.HI signed {signed}");
            }
        }
        // Division by 7 as a compiler writes it: q = hi(n * 0x24924925),
        // then (((n - q) >> 1) + q) >> 2. Here only the high multiply:
        // IMAD.HI.U32 R1, R0, 0x24924925 (immediate form), RZ.
        let high = word(&[
            (0, 12, 0x827),
            (16, 8, 1),
            (24, 8, 0),
            (32, 32, 0x2492_4925),
            (64, 8, 255),
            (81, 3, 7),
        ]);
        for n in values(32) {
            let (r, _) = run(&[n], &[high]);
            let q = r[&1];
            assert_eq!(q, ((u64::from(n) * 0x2492_4925) >> 32) as u32);
            assert_eq!((((n - q) >> 1) + q) >> 2, n / 7, "{n} / 7");
        }
    }

    #[test]
    fn votes_and_reductions_count_only_the_lanes_still_running() {
        // `raw` under guard predicate `guard` (index, plus 8 negated).
        let guarded = |raw: u128, guard: u128| raw & !(0xf << 12) | guard << 12;
        let and = |d: u128, a: u128, imm: u32| {
            word(&[
                (0, 12, 0x812),
                (16, 8, d),
                (24, 8, a),
                (32, 32, u128::from(imm)),
                (64, 8, 255),
                (72, 8, 0xc0),
                (81, 3, 7),
            ])
        };
        // ISETP.EQ.U32.AND P2, PT, R1, R5, PT
        let equal = word(&[
            (0, 12, 0x20c),
            (24, 8, 1),
            (32, 8, 5),
            (76, 3, 2),
            (81, 3, 2),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        // VOTE.mode Rd, Pp, P0
        let vote = |d: u128, p: u128, mode: u128| {
            word(&[
                (0, 12, 0x806),
                (16, 8, d),
                (72, 2, mode),
                (81, 3, p),
                (87, 3, 0),
            ])
        };
        // REDUX.op URd, R0; MOV Rd, URd
        let redux = |d: u128, operation: u128| {
            word(&[(0, 12, 0x3c4), (16, 6, d), (24, 8, 0), (78, 3, operation)])
        };
        let from_uniform =
            |d: u128, u: u128| word(&[(0, 12, 0xc02), (72, 4, 0xf), (16, 8, d), (32, 6, u)]);
        let program = [
            // S2R R0, SR_TID.X; R1 = R0 & 7; @(R1 == 5) EXIT
            word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0x21)]),
            and(1, 0, 7),
            equal,
            guarded(EXIT, 2),
            // P0 = R0 odd
            and(2, 0, 1),
            less(0, 255, 2),
            // VOTE.ANY R6, P1, P0; @P1 R7 += 1; VOTE.ALL R8, P3, P0;
            // @P3 R9 += 1
            vote(6, 1, 1),
            guarded(add(7, 7, 1), 1),
            vote(8, 3, 0),
            guarded(add(9, 9, 1), 3),
            // REDUX.SUM, .MAX, .MIN, .OR of R0 into R10-R13
            redux(4, 3),
            from_uniform(10, 4),
            redux(5, 5),
            from_uniform(11, 5),
            redux(6, 4),
            from_uniform(12, 6),
            redux(7, 1),
            from_uniform(13, 7),
        ];
        let (registers, _, problems) = run_group(40, &[0, 0, 0, 0, 0, 5], &program);
        assert!(problems.is_empty(), "{problems:?}");
        for (n, r) in registers.iter().enumerate() {
            if n & 7 == 5 {
                // Exited before voting.
                assert_eq!((r[&6], r[&10]), (0, 0), "invocation {n}");
                continue;
            }
            // The invocations of n's subgroup still running.
            let running: Vec<u32> = (n / 32 * 32..(n / 32 * 32 + 32).min(40))
                .map(|m| m as u32)
                .filter(|m| m & 7 != 5)
                .collect();
            let ballot = running
                .iter()
                .filter(|&&m| m & 1 == 1)
                .fold(0u32, |mask, &m| mask | 1 << (m % 32));
            assert_eq!(r[&6], ballot, "invocation {n}: VOTE.ANY's ballot");
            assert_eq!(r[&8], ballot, "invocation {n}: VOTE.ALL's ballot");
            assert_eq!(r[&7], u32::from(ballot != 0), "invocation {n}: any");
            let all = running.iter().all(|m| m & 1 == 1);
            assert_eq!(r[&9], u32::from(all), "invocation {n}: all");
            assert_eq!(r[&10], running.iter().sum::<u32>(), "invocation {n}: sum");
            assert_eq!(
                r[&11],
                *running.iter().max().unwrap(),
                "invocation {n}: max"
            );
            assert_eq!(
                r[&12],
                *running.iter().min().unwrap(),
                "invocation {n}: min"
            );
            let or = running.iter().fold(0, |x, m| x | m);
            assert_eq!(r[&13], or, "invocation {n}: or");
        }
    }

    #[test]
    fn matches_compare_values_across_the_running_lanes() {
        let guarded = |raw: u128, guard: u128| raw & !(0xf << 12) | guard << 12;
        let and = |d: u128, a: u128, imm: u32| {
            word(&[
                (0, 12, 0x812),
                (16, 8, d),
                (24, 8, a),
                (32, 32, u128::from(imm)),
                (64, 8, 255),
                (72, 8, 0xc0),
                (81, 3, 7),
            ])
        };
        // ISETP.EQ.U32.AND P2, PT, R1, R5, PT (R5 = 5)
        let equal = word(&[
            (0, 12, 0x20c),
            (24, 8, 1),
            (32, 8, 5),
            (76, 3, 2),
            (81, 3, 2),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        // MATCH.ANY / .ALL Rd, Pp, Ra (.U64 with `wide`)
        let matching = |d: u128, p: u128, a: u128, wide: u128, any: u128| {
            word(&[
                (0, 12, 0x3a1),
                (16, 8, d),
                (24, 8, a),
                (73, 1, wide),
                (79, 1, any),
                (81, 3, p),
            ])
        };
        let program = [
            // S2R R0, SR_TID.X; R1 = R0 & 7; @(R1 == 5) EXIT
            word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0x21)]),
            and(1, 0, 7),
            equal,
            guarded(EXIT, 2),
            // R2 = R0 & 3: MATCH.ANY R3, R2
            and(2, 0, 3),
            matching(3, 7, 2, 0, 1),
            // MATCH.ALL R4, P1, R2 (lanes differ); @P1 R6 += 1
            matching(4, 1, 2, 0, 0),
            guarded(add(6, 6, 1), 1),
            // R7 = 9 in every lane: MATCH.ALL R8, P3, R7; @P3 R9 += 1
            mov(7, 9),
            matching(8, 3, 7, 0, 0),
            guarded(add(9, 9, 1), 3),
            // R10:R11 = (R0 & 1, R0 & 4): MATCH.ANY.U64 R12, R10
            and(10, 0, 1),
            and(11, 0, 4),
            matching(12, 7, 10, 1, 1),
        ];
        let (registers, _, problems) = run_group(40, &[0, 0, 0, 0, 0, 5], &program);
        assert!(problems.is_empty(), "{problems:?}");
        for (n, r) in registers.iter().enumerate() {
            let n = n as u32;
            if n & 7 == 5 {
                continue;
            }
            let running: Vec<u32> = (n / 32 * 32..(n / 32 * 32 + 32).min(40))
                .filter(|m| m & 7 != 5)
                .collect();
            let mask = |same: &dyn Fn(u32) -> bool| {
                running
                    .iter()
                    .filter(|&&m| same(m))
                    .fold(0u32, |mask, &m| mask | 1 << (m % 32))
            };
            assert_eq!(
                r[&3],
                mask(&|m| m & 3 == n & 3),
                "invocation {n}: MATCH.ANY"
            );
            assert_eq!(
                (r[&4], r[&6]),
                (0, 0),
                "invocation {n}: MATCH.ALL of differing values"
            );
            assert_eq!(
                r[&8],
                mask(&|_| true),
                "invocation {n}: MATCH.ALL of one value"
            );
            assert_eq!(r[&9], 1, "invocation {n}: MATCH.ALL's predicate");
            assert_eq!(
                r[&12],
                mask(&|m| m & 5 == n & 5),
                "invocation {n}: MATCH.ANY.U64"
            );
        }
    }

    #[test]
    fn population_increments_add_one_per_lane_in_lane_order() {
        let guarded = |raw: u128, guard: u128| raw & !(0xf << 12) | guard << 12;
        let and = |d: u128, a: u128, imm: u32| {
            word(&[
                (0, 12, 0x812),
                (16, 8, d),
                (24, 8, a),
                (32, 32, u128::from(imm)),
                (64, 8, 255),
                (72, 8, 0xc0),
                (81, 3, 7),
            ])
        };
        // ISETP.EQ.U32.AND P2, PT, R1, R5, PT (R5 = 5)
        let equal = word(&[
            (0, 12, 0x20c),
            (24, 8, 1),
            (32, 8, 5),
            (76, 3, 2),
            (81, 3, 2),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        // ATOMS.POPC.INC R2, [R10+URZ]
        let increment = word(&[
            (0, 12, 0xf8c),
            (16, 8, 2),
            (24, 8, 10),
            (64, 8, 0x3f),
            (87, 4, 10),
            (91, 1, 1),
        ]);
        let program = [
            // S2R R0, SR_TID.X; R1 = R0 & 7; @(R1 == 5) EXIT
            word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0x21)]),
            and(1, 0, 7),
            equal,
            guarded(EXIT, 2),
            // R10 = R0 & 4: two shared words, lanes alternating in fours.
            and(10, 0, 4),
            increment,
        ];
        let (registers, _, problems) =
            run_group_with_shared(40, Some(64), &[0, 0, 0, 0, 0, 5], &program);
        assert!(problems.is_empty(), "{problems:?}");
        let running: Vec<u32> = (0..40).filter(|n| n & 7 != 5).collect();
        for word in [0, 4] {
            let lanes: Vec<u32> = running.iter().copied().filter(|n| n & 4 == word).collect();
            // Every running lane added one: they received distinct old
            // values covering 0 to their count.
            let mut olds: Vec<u32> = lanes.iter().map(|&n| registers[n as usize][&2]).collect();
            olds.sort_unstable();
            assert_eq!(
                olds,
                (0..lanes.len() as u32).collect::<Vec<_>>(),
                "word {word}"
            );
            // Within a subgroup the lanes sharing an address count up in
            // lane order from one old value.
            for subgroup in [0, 1] {
                let group: Vec<u32> = lanes
                    .iter()
                    .copied()
                    .filter(|n| n / 32 == subgroup)
                    .collect();
                let first = group.first().map(|&n| registers[n as usize][&2]);
                for (rank, &n) in group.iter().enumerate() {
                    assert_eq!(
                        Some(registers[n as usize][&2]),
                        first.map(|old| old + rank as u32),
                        "lane {n}: rank {rank}"
                    );
                }
            }
        }
    }

    #[test]
    fn float_adds_check_the_table_directly_between_cached_loads() {
        use echora_shader_abi::PUSH_PAGE_TABLE_OFFSET;
        let load = |d| {
            word(&[
                (0, 12, 0x381),
                (16, 8, d),
                (24, 8, 4),
                (72, 1, 1),
                (73, 3, 4),
            ])
        };
        let add = |d, offset| {
            word(&[
                (0, 12, if d == 255 { 0x98e } else { 0x3a8 }),
                (16, 8, d),
                (24, 8, 4),
                (32, 8, 6),
                (40, 24, offset),
                (72, 1, 1),
                (73, 3, 3),
            ])
        };
        let code = [
            mov(4, 0x10000),
            mov(5, 0),
            mov(6, 1.5f32.to_bits()),
            load(10),
            add(2, 4),
            add(255, 8),
            add(3, 4094),
            add(7, 4096),
            add(9, 8192),
            load(11),
            EXIT,
        ]
        .map(decode);
        let (shader, regs, _) =
            translate_with_registers(&code, &Layout::workgroup([32, 1, 1])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&shader.spirv), None);
        let (table, page) = (0x2000_0000u64, 0x3000_0000u64);
        let mut push = vec![0; 128];
        let at = PUSH_PAGE_TABLE_OFFSET as usize;
        push[at..at + 8].copy_from_slice(&table.to_le_bytes());
        push[at + 8..at + 12].copy_from_slice(&16u32.to_le_bytes());
        push[at + 12..at + 16].copy_from_slice(&2u32.to_le_bytes());
        let mut data = vec![0; 4100];
        data[..4].copy_from_slice(&123u32.to_le_bytes());
        data[4092..].fill(0x5a);
        let mut inputs = Inputs {
            workgroup_count: [1, 1, 1],
            push,
            memory: BTreeMap::from([
                (table, [page, 0].map(u64::to_le_bytes).concat()),
                (page, data.clone()),
            ]),
            ..Inputs::default()
        };
        let machine = Machine::new(&shader.spirv);
        let report = machine.simulate(&inputs);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        for offset in [4, 8] {
            data[offset..offset + 4].copy_from_slice(&48f32.to_le_bytes());
        }
        assert_eq!(report.memory[&page], data);
        let mut old = Vec::new();
        for lane in &report.invocations {
            let reg = |r| lane[&regs[&r]][0] as u32;
            assert_eq!((reg(10), reg(11)), (123, 123));
            assert_eq!((reg(3), reg(7), reg(9)), (0, 0, 0));
            old.push(reg(2));
        }
        old.sort_unstable();
        assert_eq!(
            old,
            (0..32)
                .map(|i| (i as f32 * 1.5).to_bits())
                .collect::<Vec<_>>()
        );
        // A zero entry makes the table reads observable. The two loads
        // share a lookup. Each aligned in-range addition reads its own.
        inputs.memory.insert(table, vec![0; 16]);
        let report = machine.simulate(&inputs);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert_eq!(report.physical_reads, 32 * 4);
        assert_eq!(report.memory, inputs.memory);
    }

    #[test]
    fn global_atomics_return_each_invocation_its_own_old_value() {
        use echora_shader_abi::{PAGE_SHIFT, PUSH_PAGE_TABLE_OFFSET};
        // R4:R5 = guest 0x10_0001_0000 (past 32 bits).
        // ATOMG.E.ADD.STRONG.GPU R2, [R4.64+0x8], R6 (R6 = 3), then
        // RED.E.ADD.STRONG.GPU [R4.64+0xc], R6, register address (bit 91
        // clear: .E is bit 72).
        let atom = word(&[
            (0, 12, 0x3a8),
            (16, 8, 2),
            (24, 8, 4),
            (32, 8, 6),
            (40, 24, 8),
            (72, 1, 1),
            (87, 4, 0),
        ]);
        let red = word(&[
            (0, 12, 0x98e),
            (24, 8, 4),
            (32, 8, 6),
            (40, 24, 0xc),
            (72, 1, 1),
            (87, 3, 0),
        ]);
        let guest = 0x10_0001_0000u64;
        let program = [
            mov(4, guest as u32),
            mov(5, (guest >> 32) as u32),
            mov(6, 3),
            atom,
            red,
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([64, 1, 1])).unwrap();
        // The guest page at device 0x3000_0000; words 2 and 3 start at 100
        // and 1000.
        let (table, page) = (0x2000_0000u64, 0x3000_0000u64);
        let mut words = vec![0u8; 64];
        words[8..12].copy_from_slice(&100u32.to_le_bytes());
        words[12..16].copy_from_slice(&1000u32.to_le_bytes());
        let mut push = vec![0u8; 128];
        let at = PUSH_PAGE_TABLE_OFFSET as usize;
        push[at..at + 8].copy_from_slice(&table.to_le_bytes());
        push[at + 8..at + 12].copy_from_slice(&((guest >> PAGE_SHIFT) as u32).to_le_bytes());
        push[at + 12..at + 16].copy_from_slice(&1u32.to_le_bytes());
        let inputs = Inputs {
            workgroup_count: [1, 1, 1],
            push,
            memory: BTreeMap::from([(table, page.to_le_bytes().to_vec()), (page, words)]),
            ..Inputs::default()
        };
        let report = Machine::new(&translated.spirv).simulate(&inputs);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert!(
            report.unmapped_pages.is_empty(),
            "{:?}",
            report.unmapped_pages
        );
        let memory = &report.memory[&page];
        let word = |n: usize| u32::from_le_bytes(memory[4 * n..4 * n + 4].try_into().unwrap());
        assert_eq!((word(2), word(3)), (100 + 64 * 3, 1000 + 64 * 3));
        // Each invocation's old value: 100, 103, ..., in some order.
        let mut olds: Vec<u32> = report
            .invocations
            .iter()
            .map(|variables| variables[&registers[&2]][0] as u32)
            .collect();
        olds.sort_unstable();
        assert_eq!(olds, (0..64).map(|n| 100 + 3 * n).collect::<Vec<u32>>());
    }

    #[test]
    fn each_invocation_s_guest_exit_is_reported() {
        // 0: MOV R1, 40; 1: S2R R0, SR_TID.X; 2: ISETP.GE.U32 P0, R0, R1;
        // 3: @P0 EXIT; 4: (BAR or nothing); 5: EXIT.
        let s2r = word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0x21)]);
        let at_least = word(&[
            (0, 12, 0x20c),
            (24, 8, 0),
            (32, 8, 1),
            (76, 3, 6),
            (81, 3, 0),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        let early = EXIT & !(0xf << 12);
        // NOP (0x918) where there is no barrier.
        for (fourth, flag) in [(BAR, true), (0x918 | 7 << 12, false)] {
            let program = [mov(1, 40), s2r, at_least, early, fourth, EXIT];
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let translated =
                crate::compute::translate(&code, &Layout::workgroup([64, 1, 1])).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            for (n, &exit) in report.exits.iter().enumerate() {
                let expected = if n >= 40 { 3 * 16 } else { 5 * 16 };
                assert_eq!(exit, Some(expected), "barrier {flag}: invocation {n}");
            }
        }
    }

    #[test]
    fn dnz_multiplies_match_the_hardware_rule_on_every_special_operand() {
        // FMUL.DNZ R3, R0, R1 and FFMA.DNZ R4, R0, R1, R2, with and without
        // .FTZ: a zero factor gives +0 (+0 + c), whatever the other; .FTZ
        // flushes subnormal operands and results to zeros of their sign.
        // Without .FTZ on an IEEE host; with it on an IEEE host where the
        // module declares the flush (`Options::denorm_flush_32`), else on a
        // flushing host.
        let program = |ftz: u128| {
            vec![
                word(&[
                    (0, 12, 0x220),
                    (16, 8, 3),
                    (24, 8, 0),
                    (32, 8, 1),
                    (76, 1, 1),
                    (80, 1, ftz),
                    (84, 3, 4),
                ]),
                word(&[
                    (0, 12, 0x223),
                    (16, 8, 4),
                    (24, 8, 0),
                    (32, 8, 1),
                    (64, 8, 2),
                    (76, 1, 1),
                    (80, 1, ftz),
                ]),
            ]
        };
        let specials: Vec<f32> = [
            0.0,
            -0.0,
            1.0,
            -2.5,
            f32::MIN_POSITIVE,
            -f32::from_bits(1),
            f32::from_bits(0x0040_0000),
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-30,
        ]
        .into();
        for (ftz, declared) in [(false, false), (false, true), (true, true), (true, false)] {
            let host_flush = ftz && !declared;
            let words: Vec<u128> = program(u128::from(ftz));
            let mut cases = Vec::new();
            for &a in &specials {
                for &b in &specials {
                    for &c in &[0.0f32, -0.0, 1.5, -f32::from_bits(3), f32::INFINITY] {
                        cases.push((a, b, c));
                    }
                }
            }
            let flush = |x: f32| {
                if ftz && x.is_subnormal() {
                    0.0f32.copysign(x)
                } else {
                    x
                }
            };
            let mut mismatches = Vec::new();
            for &(a, b, c) in &cases {
                let mut code: Vec<u128> = [a, b, c]
                    .iter()
                    .enumerate()
                    .map(|(n, x)| mov(n as u128, x.to_bits()))
                    .collect();
                code.extend_from_slice(&words);
                code.push(EXIT);
                let decoded: Vec<_> = code.iter().map(|&raw| decode(raw)).collect();
                let layout = Layout {
                    denorm_flush_32: declared,
                    ..Layout::workgroup([1, 1, 1])
                };
                let (translated, registers, _) =
                    translate_with_registers(&decoded, &layout).unwrap();
                let report = Machine::new(&translated.spirv).simulate(&Inputs {
                    workgroup_count: [1, 1, 1],
                    flush_denormals32: host_flush,
                    ..Inputs::default()
                });
                assert!(report.problems.is_empty(), "{:?}", report.problems);
                let got = |n: u8| report.invocations[0][&registers[&n]][0] as u32;
                let (fa, fb, fc) = (flush(a), flush(b), flush(c));
                let zero = fa == 0.0 || fb == 0.0;
                let product = flush(if zero { 0.0 } else { fa * fb });
                let sum = flush(if zero { 0.0 + fc } else { fa.mul_add(fb, fc) });
                for (register, expected, name) in [(3, product, "FMUL"), (4, sum, "FFMA")] {
                    let value = got(register);
                    let same = if expected.is_nan() {
                        f32::from_bits(value).is_nan()
                    } else {
                        value == expected.to_bits()
                    };
                    if !same {
                        mismatches.push(format!(
                            "{name}.DNZ ftz {ftz} declared {declared}: {a:e} {b:e} {c:e} gave {value:#x}, expected {:#x}",
                            expected.to_bits()
                        ));
                    }
                }
            }
            assert!(mismatches.is_empty(), "{mismatches:#?}");
        }
    }

    #[test]
    fn dnz_multiplies_take_the_shapes_mesa_turns_into_fmulz_and_ffmaz() {
        // FMUL.DNZ.FTZ R3, R0, R1; FFMA.DNZ.FTZ R4, R0, R1, R2; with
        // `extra`, an FADD without .FTZ (R5 = R0 + R1) before them.
        let dnz = [
            word(&[
                (0, 12, 0x220),
                (16, 8, 3),
                (24, 8, 0),
                (32, 8, 1),
                (76, 1, 1),
                (80, 1, 1),
                (84, 3, 4),
            ]),
            word(&[
                (0, 12, 0x223),
                (16, 8, 4),
                (24, 8, 0),
                (32, 8, 1),
                (64, 8, 2),
                (76, 1, 1),
                (80, 1, 1),
            ]),
        ];
        let fadd = word(&[(0, 12, 0x221), (16, 8, 5), (24, 8, 0), (32, 8, 1)]);
        // (needs.dnz, GLSL extended instructions by number, opcodes, the
        // module's DenormFlushToZero 32 execution modes, the Fma's operand
        // kinds).
        let translate = |flush: bool, float64: bool, extra: bool| {
            let mut words = Vec::new();
            if extra {
                words.push(fadd);
            }
            words.extend(dnz);
            words.push(EXIT);
            let code: Vec<_> = words.iter().map(|&raw| decode(raw)).collect();
            let layout = Layout {
                denorm_flush_32: flush,
                float64,
                ..Layout::workgroup([1, 1, 1])
            };
            let (translated, needs) = crate::compute::translate_with_needs(&code, &layout).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let words = &translated.spirv;
            let mut at = 5;
            let (mut opcodes, mut extended, mut modes) = (Vec::new(), Vec::new(), 0);
            let mut definitions: HashMap<u32, (u16, Vec<u32>)> = HashMap::new();
            while at < words.len() {
                let count = (words[at] >> 16) as usize;
                let opcode = words[at] as u16;
                let operands = words[at + 1..at + count].to_vec();
                if opcode == op::EXT_INST {
                    extended.push(operands[3]);
                }
                if opcode == op::EXECUTION_MODE
                    && operands[1] == crate::spirv::execution::DENORM_FLUSH_TO_ZERO
                    && operands[2] == 32
                {
                    modes += 1;
                }
                if matches!(
                    opcode,
                    op::EXT_INST | op::SELECT | op::F_ORD_EQUAL | op::F_ADD
                ) {
                    definitions.insert(operands[1], (opcode, operands.clone()));
                }
                opcodes.push(opcode);
                at += count;
            }
            let fma = definitions
                .values()
                .find(|(opcode, operands)| *opcode == op::EXT_INST && operands[3] == glsl::FMA)
                .expect("an Fma");
            let kinds: Vec<u16> = fma.1[4..]
                .iter()
                .map(|id| definitions.get(id).map_or(0, |d| d.0))
                .collect();
            (needs.dnz, extended, opcodes, modes, kinds)
        };
        // With the declared flush: fmulz as select(NMin(FAbs a, FAbs b) ==
        // 0, 0, a * b) and ffmaz as Fma(select, select, c + 0), no
        // subnormal test, and the module flushes 32-bit denormals.
        let (dnz_counts, extended, opcodes, modes, kinds) = translate(true, false, false);
        assert_eq!(dnz_counts, [1, 1, 0]);
        assert_eq!(extended.iter().filter(|&&n| n == glsl::N_MIN).count(), 1);
        assert_eq!(extended.iter().filter(|&&n| n == glsl::F_ABS).count(), 2);
        assert!(!opcodes.contains(&op::F_ORD_LESS_THAN));
        assert!(!opcodes.contains(&op::LOGICAL_OR));
        assert_eq!(modes, 1);
        assert_eq!(kinds, [op::SELECT, op::SELECT, op::F_ADD]);
        // Without it: the explicit subnormal tests, nothing declared.
        let (dnz_counts, _, opcodes, modes, _) = translate(false, false, false);
        assert_eq!(dnz_counts, [0, 0, 2]);
        assert!(opcodes.contains(&op::F_ORD_LESS_THAN));
        assert_eq!(modes, 0);
        // A non-.FTZ FADD that keeps denormals through f64: no flush is
        // declared, so the explicit tests stay; without float64 it does
        // not keep them and the flush is declared.
        let (dnz_counts, _, _, modes, _) = translate(true, true, true);
        assert_eq!((dnz_counts, modes), ([0, 0, 2], 0));
        let (dnz_counts, _, _, modes, _) = translate(true, false, true);
        assert_eq!((dnz_counts, modes), ([1, 1, 0], 1));
    }

    #[test]
    fn multiplies_with_dnz_make_zero_factors_give_plus_zero() {
        let (inf, nan) = (f32::INFINITY.to_bits(), f32::NAN.to_bits());
        let float = |x: f32| x.to_bits();
        // FMUL(.DNZ) R3, R0, R1 and FFMA(.DNZ) R3, R0, R1, R2.
        let fmul = |dnz: u128| {
            word(&[
                (0, 12, 0x220),
                (16, 8, 3),
                (24, 8, 0),
                (32, 8, 1),
                (76, 1, dnz),
                (84, 3, 4),
            ])
        };
        let ffma = |dnz: u128| {
            word(&[
                (0, 12, 0x223),
                (16, 8, 3),
                (24, 8, 0),
                (32, 8, 1),
                (64, 8, 2),
                (76, 1, dnz),
            ])
        };
        // (a, b, c, a*b with DNZ, a*b + c with DNZ)
        let cases = [
            (0, inf, float(2.5), 0, float(2.5)),
            (inf, float(-0.0), float(-0.0), 0, 0),
            (0, nan, float(-1.0), 0, float(-1.0)),
            (float(-0.0), float(3.0), float(1.0), 0, float(1.0)),
            (
                float(1.5),
                float(-2.0),
                float(0.5),
                float(-3.0),
                float(-2.5),
            ),
            (inf, float(2.0), float(1.0), inf, inf),
        ];
        for (a, b, c, product, sum) in cases {
            let (r, _) = run(&[a, b, c], &[fmul(1)]);
            assert_eq!(r[&3], product, "FMUL.DNZ {a:#x} {b:#x}");
            let (r, _) = run(&[a, b, c], &[ffma(1)]);
            assert_eq!(r[&3], sum, "FFMA.DNZ {a:#x} {b:#x} {c:#x}");
        }
        // Without DNZ, 0 * Inf is NaN.
        let (r, _) = run(&[0, inf], &[fmul(0)]);
        assert!(f32::from_bits(r[&3]).is_nan());
        // HMUL2.DNZ / HFMA2.DNZ R3, R0, R1(, R2), lane by lane: low lanes 0 *
        // Inf (+ 1.0), high lanes 2.0 * 3.0 (+ 1.0).
        let pack = |low: u32, high: u32| low | high << 16;
        let (a, b, c) = (
            pack(0x0000, 0x4000),
            pack(0x7c00, 0x4200),
            pack(0x3c00, 0x3c00),
        );
        let hmul = word(&[
            (0, 12, 0x232),
            (16, 8, 3),
            (24, 8, 0),
            (32, 8, 1),
            (76, 1, 1),
        ]);
        let (r, _) = run(&[a, b, c], &[hmul]);
        assert_eq!(r[&3], pack(0, 0x4600), "HMUL2.DNZ");
        let hfma = word(&[
            (0, 12, 0x231),
            (16, 8, 3),
            (24, 8, 0),
            (32, 8, 1),
            (64, 8, 2),
            (76, 1, 1),
        ]);
        let (r, _) = run(&[a, b, c], &[hfma]);
        assert_eq!(r[&3], pack(0x3c00, 0x4700), "HFMA2.DNZ");
        let code: Vec<_> = [hmul, hfma, ffma(1), fmul(1), EXIT]
            .iter()
            .map(|&raw| decode(raw))
            .collect();
        let translated = crate::compute::translate(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
    }

    #[test]
    fn saturation_sends_nan_to_zero_and_packing_keeps_specials() {
        let (inf, nan) = (f32::INFINITY.to_bits(), f32::NAN.to_bits());
        // FADD.SAT R2, R0, R1.
        let fadd = word(&[
            (0, 12, 0x221),
            (16, 8, 2),
            (24, 8, 0),
            (32, 8, 1),
            (77, 1, 1),
        ]);
        for (a, b, expected) in [
            (inf, (-f32::INFINITY).to_bits(), 0),
            (nan, 0, 0),
            ((-0.0f32).to_bits(), 0, 0),
            ((-2.0f32).to_bits(), 0, 0),
            (inf, 0, 1.0f32.to_bits()),
            (0.25f32.to_bits(), 0, 0.25f32.to_bits()),
        ] {
            let (r, _) = run(&[a, b], &[fadd]);
            assert_eq!(r[&2], expected, "FADD.SAT {a:#x} + {b:#x}");
        }
        // HADD2.SAT R2, R0, R1: a NaN lane and an Inf lane.
        let hadd = word(&[
            (0, 12, 0x230),
            (16, 8, 2),
            (24, 8, 0),
            (32, 8, 1),
            (77, 1, 1),
        ]);
        let (r, _) = run(&[0x7c00_7e00, 0], &[hadd]);
        assert_eq!(r[&2], 0x3c00_0000, "HADD2.SAT");
        // F2FP.PACK_AB R2, R0, R1 (round to nearest): NaN stays NaN, ±Inf
        // stay, 65520 rounds to +Inf, -1e9 to -Inf.
        let pack = word(&[(0, 12, 0x23e), (16, 8, 2), (24, 8, 0), (32, 8, 1)]);
        for (high, low, expected_high, expected_low) in [
            (inf, (-f32::INFINITY).to_bits(), 0x7c00, 0xfc00),
            (65520.0f32.to_bits(), (-1.0e9f32).to_bits(), 0x7c00, 0xfc00),
        ] {
            let (r, _) = run(&[high, low], &[pack]);
            assert_eq!(
                r[&2],
                expected_low | expected_high << 16,
                "F2FP {high:#x} {low:#x}"
            );
        }
        let (r, _) = run(&[nan, 0], &[pack]);
        assert!(
            r[&2] >> 16 & 0x7c00 == 0x7c00 && r[&2] >> 16 & 0x3ff != 0,
            "{:#x}",
            r[&2]
        );
    }

    #[test]
    fn texel_offsets_move_the_sample_and_never_divide_by_zero() {
        // TEX.LZ (2D, offsets) R4, R0 (x, y), R2 (packed offsets: x in bits
        // 0-3, y in 4-7), handle c[0x0][0x40].
        let sample = word(&[
            (0, 12, 0xb60),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 2),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 0xf),
            (76, 1, 1),
            (81, 3, 7),
            (87, 3, 1),
        ]);
        // Texel (2, 1), offset by (+1, -1): texel (3, 0).
        let program = [
            mov(0, 0.625f32.to_bits()),
            mov(1, 0.375f32.to_bits()),
            mov(2, 0x01 | 0xf << 4),
            sample,
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let texture = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap();
        let texels = (0..16u32).map(|n| [n, 0, 0, 0]).collect();
        let machine = Machine::new(&translated.spirv);
        let image = Image {
            width: 4,
            height: 4,
            depth: 1,
            layers: 1,
            texels,
        };
        let report = machine.simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            images: HashMap::from([((0, texture.binding), image)]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert_eq!(report.invocations[0][&registers[&4]][0], 3);
        // Unbound (size 0): no NaN coordinate.
        let report = machine.simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            ..Inputs::default()
        });
        assert_eq!(report.first_nan, vec![None]);
    }

    #[test]
    fn mufu_flushes_subnormal_inputs_and_logs_zero_to_minus_infinity() {
        // MUFU.function R1, R0.
        let mufu =
            |function: u128| word(&[(0, 12, 0x308), (16, 8, 1), (32, 8, 0), (74, 4, function)]);
        let tiny = 1.0e-40f32.to_bits();
        let negative_tiny = (-1.0e-40f32).to_bits();
        let cases = [
            (3, 0, f32::NEG_INFINITY),
            (3, (-0.0f32).to_bits(), f32::NEG_INFINITY),
            (3, tiny, f32::NEG_INFINITY),
            (3, 8.0f32.to_bits(), 3.0),
            (4, tiny, f32::INFINITY),
            (4, negative_tiny, f32::NEG_INFINITY),
            (4, 4.0f32.to_bits(), 0.25),
            (5, tiny, f32::INFINITY),
            (2, tiny, 1.0),
        ];
        for (function, input, expected) in cases {
            let (r, _) = run(&[input], &[mufu(function)]);
            assert_eq!(
                f32::from_bits(r[&1]),
                expected,
                "MUFU {function} of {input:#x}"
            );
        }
    }

    #[test]
    fn exact_matrix_accumulates_each_time_its_instruction_runs() {
        use crate::compute::MatrixPath;

        // Every A and B element is 1 and 2, respectively. Each HMMA adds
        // 32 to all outputs. The guest loop runs the same instruction three times.
        let inputs = [
            0x3c00_3c00,
            0x3c00_3c00,
            0x3c00_3c00,
            0x3c00_3c00,
            0x4000_4000,
            0x4000_4000,
            0,
            0,
            0,
            3,
        ];
        let mut program: Vec<_> = inputs
            .into_iter()
            .enumerate()
            .map(|(register, value)| mov(register as u128, value))
            .collect();
        let multiply = word(&[
            (0, 12, 0x23c),
            (16, 8, 6),
            (24, 8, 0),
            (32, 8, 4),
            (64, 8, 6),
            (75, 1, 1),
            (76, 1, 0),
        ]);
        let repeat = program.len();
        program.extend([
            multiply,
            add(8, 8, 1),
            less(0, 8, 9),
            bra(repeat + 3, repeat, 0),
            EXIT,
        ]);
        let code: Vec<_> = program.into_iter().map(decode).collect();
        let layout = Layout {
            matrices: MatrixPath::Exact,
            ..Layout::workgroup([32, 1, 1])
        };
        let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
        let report = Machine::new(&translated.spirv).run_workgroup(32, 32, |n| {
            HashMap::from([(27, vec![n as u64, 0, 0]), (41, vec![n as u64])])
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let result = u64::from(f64_to_f16(96.0));
        for values in &report.invocations {
            assert_eq!(values[&registers[&8]][0], 3);
            assert_eq!(values[&registers[&6]][0], result | result << 16);
            assert_eq!(values[&registers[&7]][0], result | result << 16);
        }
    }

    #[test]
    fn exact_matrix_multiplies_match_the_tensor_core_model() {
        use crate::compute::MatrixPath;
        use crate::compute::matrix::tests::block_sum;
        // Halves with exponents from 2^-10 to 2^10 (so alignment truncates)
        // from a sequence, by matrix and position.
        let half = |seed: u64, at: u64| -> u16 {
            let mut state =
                seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ at.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            state ^= state >> 29;
            state = state.wrapping_mul(0x94d0_49bb_1331_11eb);
            state ^= state >> 32;
            let exponent = 5 + (state >> 20) % 21;
            ((state >> 8) as u16 & 0x8000) | (exponent as u16) << 10 | (state as u16 & 0x3ff)
        };
        let value = |h: u16| f16_to_f32(h);
        for k16 in [true, false] {
            for single in [true, false] {
                let depth = if k16 { 16 } else { 8 };
                let a = |row: usize, k: usize| half(1, (row * 16 + k) as u64);
                let b =
                    |n: usize, k: usize, column: usize| half(2 + n as u64, (k * 8 + column) as u64);
                let c = |n: usize, row: usize, column: usize| {
                    half(4 + n as u64, (row * 8 + column) as u64)
                };
                let hmma = |d: u128, b: u128, c: u128| {
                    word(&[
                        (0, 12, 0x23c),
                        (16, 8, d),
                        (24, 8, 0),
                        (32, 8, b),
                        (64, 8, c),
                        (75, 1, u128::from(k16)),
                        (76, 1, u128::from(single)),
                    ])
                };
                // A in R0-R3; B in R4-R5 and R6-R7; C from R8 and R12; D
                // from R16 and R20.
                let program = [hmma(16, 4, 8), hmma(20, 6, 12), EXIT];
                let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
                let layout = Layout {
                    matrices: MatrixPath::Exact,
                    ..Layout::workgroup([32, 1, 1])
                };
                let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
                let pair = |low: u16, high: u16| u64::from(low) | u64::from(high) << 16;
                let initial = |lane: usize| {
                    let (g, t) = (lane / 4, lane % 4);
                    let mut values: HashMap<u8, u64> = HashMap::new();
                    for j in 0..depth / 4 {
                        let row = g + 8 * (j & 1);
                        let k = 2 * t + 8 * (j >> 1);
                        values.insert(j as u8, pair(a(row, k), a(row, k + 1)));
                    }
                    for n in 0..2 {
                        for j in 0..depth / 8 {
                            let k = 2 * t + 8 * j;
                            values.insert((4 + 2 * n + j) as u8, pair(b(n, k, g), b(n, k + 1, g)));
                        }
                        for i in 0..4 {
                            let (row, column) = (g + 8 * (i >> 1), 2 * t + (i & 1));
                            let h = c(n, row, column);
                            if single {
                                values.insert((8 + 4 * n + i) as u8, u64::from(value(h).to_bits()));
                            } else {
                                let register = (8 + 4 * n + i / 2) as u8;
                                let old = values.get(&register).copied().unwrap_or(0);
                                values.insert(register, old | u64::from(h) << (16 * (i & 1)));
                            }
                        }
                    }
                    values
                        .into_iter()
                        .filter_map(|(register, value)| {
                            registers
                                .get(&register)
                                .map(|&variable| (variable, vec![value]))
                        })
                        .collect()
                };
                let report = Machine::new(&translated.spirv).run_workgroup_with(
                    32,
                    32,
                    |lane| {
                        HashMap::from([
                            (27, vec![lane as u64, 0, 0]),
                            (29, vec![lane as u64]),
                            (40, vec![0]),
                            (41, vec![lane as u64]),
                        ])
                    },
                    initial,
                );
                assert!(report.problems.is_empty(), "{:?}", report.problems);
                for (lane, variables) in report.invocations.iter().enumerate() {
                    let (g, t) = (lane / 4, lane % 4);
                    let register = |n: u8| variables[&registers[&n]][0] as u32;
                    for n in 0..2 {
                        for i in 0..4 {
                            let (row, column) = (g + 8 * (i >> 1), 2 * t + (i & 1));
                            let blocks = depth / 8;
                            let mut sum = value(c(n, row, column));
                            for m in 0..blocks {
                                let products: Vec<f32> = (8 * m..8 * m + 8)
                                    .map(|k| value(a(row, k)) * value(b(n, k, column)))
                                    .collect();
                                sum = block_sum(sum, &products, !single && m + 1 == blocks);
                            }
                            let (got, expected) = if single {
                                (register((16 + 4 * n + i) as u8), sum.to_bits())
                            } else {
                                let word = register((16 + 4 * n + i / 2) as u8);
                                (
                                    word >> (16 * (i & 1)) & 0xffff,
                                    u32::from(f64_to_f16(f64::from(sum))),
                                )
                            };
                            assert_eq!(
                                got, expected,
                                "k16 {k16} single {single} lane {lane} D{n}[{i}]"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn interpolated_attributes_read_as_the_hardware_hands_them_over() {
        use crate::header::{Header, Interpolation};
        use echora_shader_abi::Stage;
        // IPA R0, a[0x7c] (1/w); MUFU.RCP R0, R0 (w); IPA R1, a[0x80];
        // FMUL R1, R1, R0: the program's own perspective division.
        let ipa = |d: u128, address: u128| {
            word(&[
                (0, 12, 0x326),
                (16, 8, d),
                (24, 8, 255),
                (32, 8, 255),
                (64, 8, address / 4),
                (81, 3, 7),
            ])
        };
        let rcp = word(&[(0, 12, 0x308), (16, 8, 0), (32, 8, 0), (74, 4, 4)]);
        let multiply = word(&[
            (0, 12, 0x220),
            (16, 8, 1),
            (24, 8, 1),
            (32, 8, 0),
            (84, 3, 4),
        ]);
        let code: Vec<_> = [ipa(0, 0x7c), rcp, ipa(1, 0x80), multiply, EXIT]
            .iter()
            .map(|&raw| decode(raw))
            .collect();
        // Attribute 0's x is 2.0 (Vulkan's perspective-corrected value), 1/w
        // is 0.25: perspective gives 2.0 back, screen-linear 2.0 * 4.
        for (mode, expected) in [
            (Interpolation::Perspective, 2.0f32),
            (Interpolation::ScreenLinear, 8.0),
        ] {
            let mut imap = [Interpolation::Unused; 128];
            imap[..4].fill(mode);
            let header = Header {
                stage: Stage::Fragment,
                imap,
                targets: 0,
                writes_depth: false,
                writes_sample_mask: false,
                local_bytes: Some(0),
                outputs: [0; 5],
                outputs_beyond: false,
            };
            let layout = Layout {
                stage: Stage::Fragment,
                header: Some(header),
                ..Layout::workgroup([1, 1, 1])
            };
            let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let bits = |values: [f32; 4]| values.iter().map(|v| u64::from(v.to_bits())).collect();
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                builtins: HashMap::from([(15, bits([10.5, 20.5, 0.5, 0.25]))]),
                locations: HashMap::from([(0, bits([2.0, 0.0, 0.0, 0.0]))]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let r1 = report.invocations[0][&registers[&1]][0] as u32;
            assert_eq!(f32::from_bits(r1), expected, "{mode:?}");
        }
    }

    #[test]
    fn missing_fragment_varyings_keep_the_guest_fourth_component_default() {
        use crate::header::{Header, Interpolation};
        use echora_shader_abi::Stage;

        let ipa = |d: u128, address: u128| {
            decode(word(&[
                (0, 12, 0x326),
                (16, 8, d),
                (24, 8, 255),
                (32, 8, 255),
                (64, 8, address / 4),
                (81, 3, 7),
            ]))
        };
        let code = [ipa(1, 0x80), ipa(2, 0x8c), decode(EXIT)];
        let bits =
            |coordinates: [f32; 4]| coordinates.map(|value| u64::from(value.to_bits())).to_vec();
        for (mode, default_w, written_w) in [
            (Interpolation::Constant, 1.0, 0.5),
            (Interpolation::ScreenLinear, 1.0, 0.5),
            (Interpolation::Perspective, 0.25, 0.125),
        ] {
            let mut imap = [Interpolation::Unused; 128];
            imap[0] = mode;
            imap[3] = mode;
            let header = Header {
                stage: Stage::Fragment,
                imap,
                targets: 0,
                writes_depth: false,
                writes_sample_mask: false,
                local_bytes: Some(0),
                outputs: [0; 5],
                outputs_beyond: false,
            };
            for (w_written, expected) in [(false, default_w), (true, written_w)] {
                let mut stores = [0u64; 8];
                stores[0] = u64::from(w_written) << (0x8c / 4);
                let layout = Layout {
                    stage: Stage::Fragment,
                    header: Some(header),
                    previous_stores: Some(stores),
                    ..Layout::workgroup([1, 1, 1])
                };
                let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
                assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
                let report = Machine::new(&translated.spirv).simulate(&Inputs {
                    workgroup_count: [1, 1, 1],
                    builtins: HashMap::from([(15, bits([10.5, 20.5, 0.5, 0.25]))]),
                    locations: HashMap::from([(0, bits([2.0, 0.0, 0.0, 0.5]))]),
                    ..Inputs::default()
                });
                assert!(report.problems.is_empty(), "{:?}", report.problems);
                let read =
                    |reg: u8| f32::from_bits(report.invocations[0][&registers[&reg]][0] as u32);
                assert_eq!((read(1), read(2)), (0.0, expected), "{mode:?}, {w_written}");
            }
        }
    }

    #[test]
    fn a_vector_mixing_interpolations_reads_each_component_as_its_own() {
        use crate::header::{Header, Interpolation};
        use echora_shader_abi::Stage;
        // IPA R1, a[0x80]; IPA R2, a[0x84]: x perspective, y screen-linear.
        let ipa = |d: u128, address: u128| {
            word(&[
                (0, 12, 0x326),
                (16, 8, d),
                (24, 8, 255),
                (32, 8, 255),
                (64, 8, address / 4),
                (81, 3, 7),
            ])
        };
        let code: Vec<_> = [ipa(1, 0x80), ipa(2, 0x84), EXIT]
            .iter()
            .map(|&raw| decode(raw))
            .collect();
        let mut imap = [Interpolation::Unused; 128];
        imap[0] = Interpolation::Perspective;
        imap[1] = Interpolation::ScreenLinear;
        let layout = Layout {
            stage: Stage::Fragment,
            header: Some(Header {
                stage: Stage::Fragment,
                imap,
                targets: 0,
                writes_depth: false,
                writes_sample_mask: false,
                local_bytes: Some(0),
                outputs: [0; 5],
                outputs_beyond: false,
            }),
            ..Layout::workgroup([1, 1, 1])
        };
        let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        // Two scalar inputs at location 0, components 0 and 1, the second
        // NoPerspective.
        let machine = Machine::new(&translated.spirv);
        assert_eq!(machine.locations.values().filter(|&&l| l == 0).count(), 2);
        let bits = |values: [f32; 4]| values.iter().map(|v| u64::from(v.to_bits())).collect();
        let report = machine.simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            builtins: HashMap::from([(15, bits([0.5, 0.5, 0.5, 0.25]))]),
            locations: HashMap::from([(0, bits([2.0, 3.0, 0.0, 0.0]))]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let read = |n: u8| f32::from_bits(report.invocations[0][&registers[&n]][0] as u32);
        // x: 2.0 * 1/w; y: as delivered.
        assert_eq!((read(1), read(2)), (0.5, 3.0));
    }

    #[test]
    fn inlined_calls_rename_labels_only_where_operands_are_labels() {
        // A compute module whose entry calls a function with label %4 that
        // computes FAbs (GLSL.std.450 instruction 4) of -2.0 into a private
        // variable: inlining must not take the literal 4 for the label.
        let string = |text: &str| crate::spirv::string(text);
        let instruction = |opcode: u32, operands: &[u32]| {
            let mut words = vec![((operands.len() as u32 + 1) << 16) | opcode];
            words.extend_from_slice(operands);
            words
        };
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 14, 0];
        words.extend(instruction(17, &[1])); // Capability Shader
        words.extend(instruction(11, &[vec![1], string("GLSL.std.450")].concat()));
        words.extend(instruction(14, &[0, 1])); // MemoryModel Logical GLSL450
        words.extend(instruction(15, &[vec![5, 9], string("main")].concat()));
        words.extend(instruction(16, &[9, 17, 1, 1, 1])); // LocalSize 1 1 1
        words.extend(instruction(19, &[2])); // %2 void
        words.extend(instruction(33, &[3, 2])); // %3 fn void
        words.extend(instruction(22, &[5, 32])); // %5 float
        words.extend(instruction(43, &[5, 6, (-2.0f32).to_bits()])); // %6 -2.0
        words.extend(instruction(32, &[7, 6, 5])); // %7 Private float pointer
        words.extend(instruction(59, &[7, 8, 6])); // %8 Private variable
        // %10: the callee, its label %4.
        words.extend(instruction(54, &[2, 10, 0, 3]));
        words.extend(instruction(248, &[4]));
        words.extend(instruction(12, &[5, 11, 1, 4, 6])); // %11 = FAbs %6
        words.extend(instruction(62, &[8, 11]));
        words.extend(instruction(253, &[]));
        words.extend(instruction(56, &[]));
        // %9: main, calling %10.
        words.extend(instruction(54, &[2, 9, 0, 3]));
        words.extend(instruction(248, &[12]));
        words.extend(instruction(57, &[2, 13, 10]));
        words.extend(instruction(253, &[]));
        words.extend(instruction(56, &[]));
        assert_eq!(crate::spirv::tests::validate(&words), None);
        let report = Machine::new(&words).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert_eq!(f32::from_bits(report.invocations[0][&8][0] as u32), 2.0);
    }

    #[test]
    fn dual_source_blending_makes_colour_one_target_zero_s_second_source() {
        use crate::header::{Header, Interpolation};
        use echora_shader_abi::Stage;
        // R0-R3 colour 0 (1, 2, 3, 4), R4-R7 colour 1 (5, 6, 7, 8).
        let mut program: Vec<u128> = (0..8u32)
            .map(|n| mov(u128::from(n), (n as f32 + 1.0).to_bits()))
            .collect();
        program.push(EXIT);
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let run = |targets: u32, dual_source_blend: bool| {
            let header = Header {
                stage: Stage::Fragment,
                imap: [Interpolation::Unused; 128],
                targets,
                writes_depth: false,
                writes_sample_mask: false,
                local_bytes: Some(0),
                outputs: [0; 5],
                outputs_beyond: false,
            };
            let layout = Layout {
                stage: Stage::Fragment,
                header: Some(header),
                dual_source_blend,
                ..Layout::workgroup([1, 1, 1])
            };
            let translated = crate::compute::translate(&code, &layout).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let machine = Machine::new(&translated.spirv);
            let report = machine.simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let outputs: BTreeMap<(u32, u32), Vec<f32>> = machine
                .located_outputs(&report.invocations[0])
                .into_iter()
                .map(|(key, value)| {
                    (
                        key,
                        value.iter().map(|&w| f32::from_bits(w as u32)).collect(),
                    )
                })
                .collect();
            (outputs, translated.frag_colors)
        };
        let (colour, second) = (vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]);
        // Two targets: Locations 0 and 1.
        let (outputs, colours) = run(0xff, false);
        assert_eq!(
            outputs,
            BTreeMap::from([((0, 0), colour.clone()), ((1, 0), second.clone())])
        );
        assert_eq!(colours, 0b11);
        // Dual-source: colour 1 is Location 0's Index 1, no Location 1.
        let (outputs, colours) = run(0xff, true);
        assert_eq!(
            outputs,
            BTreeMap::from([((0, 0), colour.clone()), ((0, 1), second)])
        );
        assert_eq!(colours, 0b1);
        // No colour 1 written: a second source of zeros.
        let (outputs, _) = run(0xf, true);
        assert_eq!(
            outputs,
            BTreeMap::from([((0, 0), colour), ((0, 1), vec![0.0; 4])])
        );
    }

    #[test]
    fn a_mesh_program_draws_the_primitives_its_map_counts() {
        use crate::compute::MeshLayout;
        use echora_shader_abi::Stage;
        // ISBEWR.O [Ra + offset], Rdata, with a size and region.
        let isbewr = |a: u128, data: u128, offset: u128, size: u128, region: u128| {
            word(&[
                (0, 12, 0x927),
                (24, 8, a),
                (32, 8, data),
                (40, 16, offset),
                (74, 2, size),
                (76, 2, region),
                (79, 1, 1),
            ])
        };
        // R0 = lane; R1 = lane * 4 (the vertex's word in each line);
        // position (lane, 2, 0, 1); lane 0 writes the count as a byte at
        // map byte 3 and the three indices as one word at byte 4.
        let s2r = word(&[(0, 12, 0x919), (16, 8, 0), (72, 8, 0x21)]);
        let times_four = word(&[
            (0, 12, 0x824),
            (16, 8, 1),
            (24, 8, 0),
            (32, 32, 4),
            (64, 8, 255),
        ]);
        let to_float = word(&[
            (0, 12, 0x306),
            (16, 8, 2),
            (32, 8, 0),
            (75, 2, 2),
            (84, 2, 2),
        ]);
        let first_lane = word(&[
            (0, 12, 0x20c),
            (24, 8, 0),
            (32, 8, 255),
            (76, 3, 2),
            (81, 3, 1),
            (84, 3, 7),
            (87, 3, 7),
        ]);
        let only_first = |raw: u128| raw & !(0xf << 12) | 1 << 12;
        let program = [
            s2r,
            times_four,
            to_float,
            mov(3, 2.0f32.to_bits()),
            mov(4, 0),
            mov(5, 1.0f32.to_bits()),
            isbewr(1, 2, 0x000, 2, 3),
            isbewr(1, 3, 0x080, 2, 3),
            isbewr(1, 4, 0x100, 2, 3),
            isbewr(1, 5, 0x180, 2, 3),
            first_lane,
            mov(6, 1),
            mov(7, 0x0002_0100),
            only_first(isbewr(255, 6, 3, 0, 0)),
            only_first(isbewr(255, 7, 4, 2, 0)),
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let layout = Layout {
            stage: Stage::Mesh,
            mesh: Some(MeshLayout {
                task: false,
                has_task: false,
                threads: 32,
                max_vertices: 3,
                max_primitives: 1,
                vertices_per_primitive: 3,
                payload_words: 32,
                local_words: 0,
                // Position (0x70-0x7c: bits 28-31).
                vertex_outputs: [0xf000_0000, 0, 0, 0, 0],
                primitive_outputs: None,
            }),
            ..Layout::workgroup([32, 1, 1])
        };
        let translated = crate::compute::translate(&code, &layout).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let machine = Machine::new(&translated.spirv);
        // The position is Invariant (OpDecorate %position Invariant).
        let position = machine
            .builtins
            .iter()
            .find(|&(_, &builtin)| builtin == 0)
            .map(|(&variable, _)| variable)
            .unwrap();
        let words = &translated.spirv;
        assert!(words.windows(3).any(|w| {
            w[0] == (3 << 16 | u32::from(op::DECORATE)) && w[1] == position && w[2] == 18
        }));
        let report = machine.simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        // One triangle of three vertices, indices 0, 1, 2.
        assert_eq!(report.mesh_outputs, Some((3, 1)));
        let output = |builtin: u32| {
            let (&variable, _) = machine
                .builtins
                .iter()
                .find(|&(&variable, &b)| {
                    b == builtin && report.workgroup_outputs.contains_key(&variable)
                })
                .unwrap();
            report.workgroup_outputs[&variable].clone()
        };
        assert_eq!(output(5296), vec![0, 1, 2]);
        let positions: Vec<f32> = output(0)
            .iter()
            .map(|&w| f32::from_bits(w as u32))
            .collect();
        assert_eq!(
            positions,
            vec![0.0, 2.0, 0.0, 1.0, 1.0, 2.0, 0.0, 1.0, 2.0, 2.0, 0.0, 1.0]
        );
        // Traced (ECHORA_VERTEX_TRACE): record n holds invocation n's end
        // and output vertex n's position, read from the stage buffer.
        use echora_shader_abi::{VERTEX_TRACE_HIGH_SPEC_ID, VERTEX_TRACE_LOW_SPEC_ID};
        let traced = crate::compute::translate(
            &code,
            &Layout {
                vertex_trace: true,
                ..layout
            },
        )
        .unwrap();
        assert_eq!(crate::spirv::tests::validate(&traced.spirv), None);
        let buffer = 0x8000u64;
        let report = Machine::new(&traced.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            memory: BTreeMap::from([(buffer, vec![0; 64 * 512])]),
            specialization: HashMap::from([
                (VERTEX_TRACE_LOW_SPEC_ID, buffer as u32),
                (VERTEX_TRACE_HIGH_SPEC_ID, 0),
            ]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let words: Vec<u32> = report.memory[&buffer]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| u32::from_le_bytes(word))
            .collect();
        for n in 0..32usize {
            let record = &words[n * 128..n * 128 + 8];
            let position: Vec<f32> = if n < 3 {
                vec![n as f32, 2.0, 0.0, 1.0]
            } else {
                vec![0.0; 4]
            };
            let expected: Vec<u32> = [3, 0, n as u32, 0]
                .into_iter()
                .chain(position.iter().map(|value| value.to_bits()))
                .collect();
            assert_eq!(record, expected, "record {n}");
        }
        assert!(words[32 * 128..].iter().all(|&word| word == 0));
    }

    #[test]
    fn shifts_permutes_and_bit_counts_match_nak_s_hardware_checked_folds() {
        // NAK's `fold` for each op (ir.rs), which its hw_tests check
        // against a GPU, written out for SM70+.
        let list = values(40);
        let mut state = 0x1234_5678u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state
        };
        for _ in 0..24 {
            let (low, high) = (next(), next());
            let shift = next() % 128;
            // SHF: the 32 forms of (type, right, wrap, high word).
            for form in 0..32u32 {
                let kind = form & 3; // 0 I64, 1 U64, 2 I32, 3 U32
                let (right, wrap, high_word) = (form & 4 != 0, form & 8 != 0, form & 16 != 0);
                let bits = if kind < 2 { 64 } else { 32 };
                let amount = if wrap {
                    shift & (bits - 1)
                } else {
                    shift.min(bits)
                };
                let x = u64::from(low) | u64::from(high) << 32;
                let signed = kind == 0 || kind == 2;
                let shifted = if right {
                    if signed {
                        (x as i64).checked_shr(amount).unwrap_or((x as i64) >> 63) as u64
                    } else {
                        x.checked_shr(amount).unwrap_or(0)
                    }
                } else {
                    x.checked_shl(amount).unwrap_or(0)
                };
                let expected = if high_word {
                    (shifted >> 32) as u32
                } else {
                    shifted as u32
                };
                for (opcode, operand) in [(0x219, 2), (0x819, u128::from(shift))] {
                    let shf = word(&[
                        (0, 12, opcode),
                        (16, 8, 3),
                        (24, 8, 0),
                        (32, 32, operand),
                        (64, 8, 1),
                        (73, 2, u128::from(kind)),
                        (75, 1, u128::from(wrap)),
                        (76, 1, u128::from(right)),
                        (80, 1, u128::from(high_word)),
                    ]);
                    let (r, _) = run(&[low, high, shift], &[shf]);
                    assert_eq!(
                        r[&3], expected,
                        "SHF {opcode:#x} kind {kind} right {right} wrap {wrap} high {high_word}: \
                         {low:#x} {high:#x} by {shift}"
                    );
                }
            }
            // PRMT (index mode): byte n from nibble n of the selector (a's
            // bytes 0-3, c's 4-7; bit 3 replicates the byte's sign).
            let selector = next();
            let prmt = word(&[
                (0, 12, 0x216),
                (16, 8, 3),
                (24, 8, 0),
                (32, 8, 2),
                (64, 8, 1),
            ]);
            let source = u64::from(low) | u64::from(high) << 32;
            let expected = (0..4).fold(0u32, |out, n| {
                let nibble = selector >> (4 * n) & 0xf;
                let byte = (source >> (8 * (nibble & 7))) as u8;
                let byte = if nibble & 8 != 0 {
                    if byte & 0x80 != 0 { 0xff } else { 0 }
                } else {
                    byte
                };
                out | u32::from(byte) << (8 * n)
            });
            let (r, _) = run(&[low, high, selector], &[prmt]);
            assert_eq!(r[&3], expected, "PRMT {low:#x} {high:#x} {selector:#x}");
        }
        for &x in &list {
            // FLO(.S32)(.SH) R3, (~)R0; POPC R3, (~)R0.
            for (signed, shift_amount, invert) in
                (0..8).map(|n| (n & 1 != 0, n & 2 != 0, n & 4 != 0))
            {
                let flo = word(&[
                    (0, 12, 0x300),
                    (16, 8, 3),
                    (32, 8, 0),
                    (63, 1, u128::from(invert)),
                    (73, 1, u128::from(signed)),
                    (74, 1, u128::from(shift_amount)),
                ]);
                let src = if invert { !x } else { x };
                let leading = if signed && src & 0x8000_0000 != 0 {
                    (!src).leading_zeros()
                } else {
                    src.leading_zeros()
                };
                // No bit found: all ones in both forms. NAK's fold gives 32
                // with .SH, but its lowering of find_lsb (FLO.SH of the
                // reversed value) relies on all ones, which the Vulkan CTS
                // checks; its hardware test never feeds 0 or -1.
                let expected = if leading == 32 {
                    u32::MAX
                } else if shift_amount {
                    leading
                } else {
                    31 - leading
                };
                let (r, _) = run(&[x], &[flo]);
                assert_eq!(
                    r[&3], expected,
                    "FLO {signed} {shift_amount} {invert} {x:#x}"
                );
                let popc = word(&[
                    (0, 12, 0x309),
                    (16, 8, 3),
                    (32, 8, 0),
                    (63, 1, u128::from(invert)),
                ]);
                let (r, _) = run(&[x], &[popc]);
                assert_eq!(r[&3], src.count_ones(), "POPC {invert} {x:#x}");
            }
        }
        for window in list.windows(2) {
            let (a, b) = (window[0], window[1]);
            // IMNMX(.U32) R3, R0, R1, (!)PT: min where PT, max where !PT.
            for (signed, min) in [(false, true), (false, false), (true, true), (true, false)] {
                let imnmx = word(&[
                    (0, 12, 0x217),
                    (16, 8, 3),
                    (24, 8, 0),
                    (32, 8, 1),
                    (73, 1, u128::from(signed)),
                    (87, 4, if min { 7 } else { 15 }),
                ]);
                let expected = match (signed, min) {
                    (false, true) => a.min(b),
                    (false, false) => a.max(b),
                    (true, true) => (a as i32).min(b as i32) as u32,
                    (true, false) => (a as i32).max(b as i32) as u32,
                };
                let (r, _) = run(&[a, b], &[imnmx]);
                assert_eq!(
                    r[&3], expected,
                    "IMNMX signed {signed} min {min} {a:#x} {b:#x}"
                );
            }
            // SGXT(.U32) R3, R0, bits (0-40).
            for signed in [false, true] {
                let bits = b % 41;
                let sgxt = word(&[
                    (0, 12, 0x21a),
                    (16, 8, 3),
                    (24, 8, 0),
                    (32, 8, 1),
                    (73, 1, u128::from(signed)),
                ]);
                let expected = if bits >= 32 {
                    a
                } else if bits == 0 {
                    0
                } else {
                    let shift = 32 - bits;
                    if signed {
                        (((a << shift) as i32) >> shift) as u32
                    } else {
                        (a << shift) >> shift
                    }
                };
                let (r, _) = run(&[a, bits], &[sgxt]);
                assert_eq!(r[&3], expected, "SGXT signed {signed} {a:#x} {bits}");
            }
        }
    }

    #[test]
    fn preserving_fsetp_survives_a_flushing_entry_point_or_device() {
        // FMUL.FTZ.DNZ in the same program can select a flush mode for the
        // entire entry point, independently of the following FSETP.
        let dnz = word(&[
            (0, 12, 0x220),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 1),
            (76, 1, 1),
            (80, 1, 1),
            (84, 3, 4),
        ]);
        let cmp = |opcode, b, code, modifiers| {
            word(&[
                (0, 12, opcode),
                (24, 8, 0),
                (32, 32, b),
                (72, 2, modifiers),
                (76, 4, code),
                (81, 3, 0),
                (84, 3, 7),
                (87, 3, 7),
            ])
        };
        for (bits, other, op, b, code, modifiers, expected) in [
            (1, 0, 0x20b, 1, 4, 0, true),                     // +min > +0
            (0x8000_0002, 0x8000_0001, 0x20b, 1, 1, 0, true), // -2 ulp < -1 ulp
            (0x007f_ffff, 0x0080_0000, 0x20b, 1, 1, 0, true),
            (1, 0, 0x20b, 255, 2, 0, false),         // RZ
            (0x8000_0001, 0, 0x80b, 0, 4, 2, true),  // |-min| > 0
            (1, 0, 0x80b, 0, 1, 1, true),            // -min < 0
            (0x8000_0000, 0, 0x80b, 0, 2, 0, true),  // -0 == +0
            (0x7f80_0001, 0, 0x80b, 0, 12, 0, true), // NaN GTU 0
        ] {
            let code = [
                mov(0, bits),
                mov(1, other),
                dnz,
                cmp(op, b, code, modifiers),
                EXIT,
            ]
            .map(decode);
            for declared in [false, true] {
                let layout = Layout {
                    denorm_flush_32: declared,
                    ..Layout::workgroup([1, 1, 1])
                };
                let (translated, _, predicates) = translate_with_registers(&code, &layout).unwrap();
                let machine = Machine::new(&translated.spirv);
                assert_eq!(machine.declared_flush32, declared);
                let report = machine.simulate(&Inputs {
                    workgroup_count: [1; 3],
                    flush_denormals32: !declared,
                    ..Inputs::default()
                });
                assert!(report.problems.is_empty(), "{:?}", report.problems);
                assert_eq!(
                    report.invocations[0][&predicates[&0]][0] != 0,
                    expected,
                    "{bits:#x} vs {other:#x}, declared flush {declared}"
                );
            }
        }
    }

    #[test]
    fn float_compares_follow_all_sixteen_codes_with_nan_and_ftz() {
        let specials = [
            0.0f32,
            -0.0,
            1.0,
            -2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            f32::from_bits(1),
            -f32::from_bits(1),
        ];
        for flush in [false, true] {
            let operand = |x: f32| {
                if flush && x.is_subnormal() {
                    0.0f32.copysign(x)
                } else {
                    x
                }
            };
            for &left in &specials {
                for &right in &specials {
                    let (a, b) = (operand(left), operand(right));
                    for code in 0..16u32 {
                        // Both RZ and dynamic operands, including register -0.
                        let fsetp = word(&[
                            (0, 12, 0x20b),
                            (24, 8, 0),
                            (32, 8, if right.to_bits() == 0 { 255 } else { 1 }),
                            (76, 4, u128::from(code)),
                            (80, 1, u128::from(flush)),
                            (81, 3, 0),
                            (84, 3, 7),
                            (87, 3, 7),
                        ]);
                        let unordered = a.is_nan() || b.is_nan();
                        let relation = match code & 7 {
                            0 => false,
                            1 => a < b,
                            2 => a == b,
                            3 => a <= b,
                            4 => a > b,
                            5 => a != b && !unordered,
                            6 => a >= b,
                            _ => !unordered,
                        };
                        // Codes 8-15: the unordered forms (NAN, LTU .. GEU, T).
                        let expected = match code {
                            0..=7 => relation,
                            8 => unordered,
                            15 => true,
                            _ => unordered || relation,
                        };
                        let (_, p) = run(&[left.to_bits(), right.to_bits()], &[fsetp]);
                        assert_eq!(
                            p[&0], expected,
                            "FSETP code {code}, FTZ={flush}: {left} vs {right}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn float_min_max_takes_the_number_and_set_writes_one_or_zero() {
        // FMNMX R2, R0, R1, (!)PT: min where PT, max where !PT; the hardware
        // takes the operand that is a number when one is NaN (IEEE minNum,
        // maxNum; SPIR-V NMin and NMax). FSET.code.AND R3, R0, R1, PT: 1.0
        // where the compare holds, else 0.0 (NAK's fsign adds two FSETs as
        // floats).
        let specials = [
            0.0f32,
            1.0,
            -2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
        ];
        for &a in &specials {
            for &b in &specials {
                for max in [false, true] {
                    let fmnmx = word(&[
                        (0, 12, 0x209),
                        (16, 8, 2),
                        (24, 8, 0),
                        (32, 8, 1),
                        (87, 3, 7),
                        (90, 1, u128::from(max)),
                    ]);
                    let (r, _) = run(&[a.to_bits(), b.to_bits()], &[fmnmx]);
                    let expected = if max { a.max(b) } else { a.min(b) };
                    let got = f32::from_bits(r[&2]);
                    assert!(
                        got == expected || (got.is_nan() && expected.is_nan()),
                        "FMNMX max {max}: {a} {b} gave {got}"
                    );
                }
                for code in 0..16u32 {
                    let fset = word(&[
                        (0, 12, 0x20a),
                        (16, 8, 3),
                        (24, 8, 0),
                        (32, 8, 1),
                        (76, 4, u128::from(code)),
                        (87, 3, 7),
                    ]);
                    let unordered = a.is_nan() || b.is_nan();
                    let relation = match code & 7 {
                        0 => false,
                        1 => a < b,
                        2 => a == b,
                        3 => a <= b,
                        4 => a > b,
                        5 => a != b && !unordered,
                        6 => a >= b,
                        _ => !unordered,
                    };
                    let holds = match code {
                        0..=7 => relation,
                        8 => unordered,
                        15 => true,
                        _ => unordered || relation,
                    };
                    let (r, _) = run(&[a.to_bits(), b.to_bits()], &[fset]);
                    let expected = if holds { 1.0f32 } else { 0.0 };
                    assert_eq!(r[&3], expected.to_bits(), "FSET code {code}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn forms_without_a_translation_are_refused() {
        use crate::decode::Op;
        use crate::header::{Header, Interpolation};
        use echora_shader_abi::Stage;
        let unknown = |raw: u128| matches!(decode(raw).op, Op::Unknown { .. });
        // IMNMX: the 64-bit form (bit 74).
        let imnmx = word(&[
            (0, 12, 0x217),
            (16, 8, 3),
            (24, 8, 0),
            (32, 8, 1),
            (87, 3, 7),
        ]);
        assert!(!unknown(imnmx));
        assert!(unknown(imnmx | 1 << 74));
        // IPA: a predicate output.
        let ipa = |frequency: u128| {
            word(&[
                (0, 12, 0x326),
                (16, 8, 1),
                (24, 8, 255),
                (32, 8, 255),
                (64, 8, 0x80 / 4),
                (78, 2, frequency),
                (81, 3, 7),
            ])
        };
        assert!(!unknown(ipa(0)));
        assert!(unknown(ipa(0) & !(7 << 81)));
        // IPA.CONSTANT: only of a flat input; IPA.STATE not at all.
        let layout = |mode| {
            let mut imap = [Interpolation::Unused; 128];
            imap[0] = mode;
            Layout {
                stage: Stage::Fragment,
                header: Some(Header {
                    stage: Stage::Fragment,
                    imap,
                    targets: 0,
                    writes_depth: false,
                    writes_sample_mask: false,
                    local_bytes: Some(0),
                    outputs: [0; 5],
                    outputs_beyond: false,
                }),
                ..Layout::workgroup([1, 1, 1])
            }
        };
        let translate = |frequency, mode| {
            let code: Vec<_> = [ipa(frequency), EXIT]
                .iter()
                .map(|&raw| decode(raw))
                .collect();
            crate::compute::translate(&code, &layout(mode))
        };
        assert!(translate(1, Interpolation::Constant).is_ok());
        assert!(translate(1, Interpolation::Perspective).is_err());
        assert!(translate(2, Interpolation::Constant).is_err());
        assert!(translate(0, Interpolation::Perspective).is_ok());
    }

    #[test]
    fn integer_and_float_conversions_round_and_saturate_by_their_modes() {
        // An exact value rounded to f32 by mode (0 nearest even, 1 down, 2
        // up, 3 toward zero).
        let round = |x: f64, mode: u32| -> f32 {
            let nearest = x as f32;
            let step = |v: f32, up: bool| {
                if up {
                    if v == 0.0 {
                        f32::from_bits(1)
                    } else if v > 0.0 {
                        f32::from_bits(v.to_bits() + 1)
                    } else {
                        f32::from_bits(v.to_bits() - 1)
                    }
                } else if v == 0.0 {
                    -f32::from_bits(1)
                } else if v > 0.0 {
                    f32::from_bits(v.to_bits() - 1)
                } else {
                    f32::from_bits(v.to_bits() + 1)
                }
            };
            let n = f64::from(nearest);
            match mode {
                1 if n > x => step(nearest, false),
                2 if n < x => step(nearest, true),
                3 if n.abs() > x.abs() => step(nearest, x < 0.0),
                _ => nearest,
            }
        };
        let list = values(48);
        for &value in &list {
            // I2F(.S/.U)(.size).rounding R1, R0 to F32.
            for (signed, size) in [
                (false, 2u32),
                (true, 2),
                (false, 1),
                (true, 1),
                (false, 0),
                (true, 0),
            ] {
                for mode in 0..4u32 {
                    let i2f = word(&[
                        (0, 12, 0x306),
                        (16, 8, 1),
                        (32, 8, 0),
                        (74, 1, u128::from(signed)),
                        (75, 2, 2),
                        (78, 2, u128::from(mode)),
                        (84, 2, u128::from(size)),
                    ]);
                    let bits = 8 << size;
                    let raw = if bits == 32 {
                        value
                    } else {
                        value & ((1 << bits) - 1)
                    };
                    let exact = if signed {
                        f64::from(((raw << (32 - bits)) as i32) >> (32 - bits))
                    } else {
                        f64::from(raw)
                    };
                    let (r, _) = run(&[value], &[i2f]);
                    assert_eq!(
                        r[&1],
                        round(exact, mode).to_bits(),
                        "I2F signed {signed} size {size} mode {mode}: {value:#x}"
                    );
                }
            }
        }
        // F2I(.S32/.U32).rounding R1, R0 from F32: rounded, saturated, NaN 0.
        let floats = [
            0.5f32,
            1.5,
            2.5,
            -0.5,
            -1.5,
            -2.7,
            3.9,
            1.0e10,
            -1.0e10,
            4_294_967_040.0,
            -2_147_483_648.0,
            2_147_483_520.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -0.0,
            123_456.78,
        ];
        for &x in &floats {
            for signed in [false, true] {
                for mode in 0..4u32 {
                    let f2i = word(&[
                        (0, 12, 0x305),
                        (16, 8, 1),
                        (32, 8, 0),
                        (72, 1, u128::from(signed)),
                        (75, 2, 2),
                        (78, 2, u128::from(mode)),
                        (84, 2, 2),
                    ]);
                    let rounded = match mode {
                        0 => x.round_ties_even(),
                        1 => x.floor(),
                        2 => x.ceil(),
                        _ => x.trunc(),
                    };
                    // Rust's `as` saturates and sends NaN to 0.
                    let expected = if signed {
                        rounded as i32 as u32
                    } else {
                        rounded as u32
                    };
                    let (r, _) = run(&[x.to_bits()], &[f2i]);
                    assert_eq!(r[&1], expected, "F2I signed {signed} mode {mode}: {x}");
                }
            }
        }
    }

    #[test]
    fn wide_conversions_saturate_and_rounding_keeps_the_sign_of_zero() {
        // F2I(.S64/.U64).rounding R2 (and R3), R0: rounded, saturated at
        // both ends, NaN 0 (Rust's `as`).
        let floats = [
            2.5f32,
            -2.5,
            1.0e19,
            -1.0e19,
            9.3e18,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -0.0,
        ];
        for &x in &floats {
            for signed in [false, true] {
                for mode in 0..4u32 {
                    let f2i = word(&[
                        (0, 12, 0x305),
                        (16, 8, 2),
                        (32, 8, 0),
                        (72, 1, u128::from(signed)),
                        (75, 2, 3),
                        (78, 2, u128::from(mode)),
                        (84, 2, 2),
                    ]);
                    let rounded = match mode {
                        0 => x.round_ties_even(),
                        1 => x.floor(),
                        2 => x.ceil(),
                        _ => x.trunc(),
                    };
                    let expected = if signed {
                        rounded as i64 as u64
                    } else {
                        rounded as u64
                    };
                    let (r, _) = run(&[x.to_bits()], &[f2i]);
                    let got = u64::from(r[&2]) | u64::from(r[&3]) << 32;
                    assert_eq!(got, expected, "F2I.64 signed {signed} mode {mode}: {x}");
                }
            }
        }
        // FRND.rounding R1, R0: an integral float, the sign of a zero kept.
        for &x in &[
            2.5f32,
            -2.5,
            3.5,
            -0.4,
            0.4,
            -0.0,
            1.0e30,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            for mode in 0..4u32 {
                let frnd = word(&[
                    (0, 12, 0x307),
                    (16, 8, 1),
                    (32, 8, 0),
                    (75, 2, 2),
                    (78, 2, u128::from(mode)),
                    (84, 2, 2),
                ]);
                let expected = match mode {
                    0 => x.round_ties_even(),
                    1 => x.floor(),
                    2 => x.ceil(),
                    _ => x.trunc(),
                };
                let (r, _) = run(&[x.to_bits()], &[frnd]);
                let got = f32::from_bits(r[&1]);
                assert!(
                    got.to_bits() == expected.to_bits() || (got.is_nan() && expected.is_nan()),
                    "FRND mode {mode}: {x} gave {got}"
                );
            }
        }
    }

    #[test]
    fn mufu_gives_ieee_s_limits_where_glsl_leaves_them_undefined() {
        // MUFU.fn R1, R0 (functions 0 COS, 1 SIN in turns, 3 LG2, 4 RCP,
        // 5 RSQ, 8 SQRT, 9 TANH) on its edges.
        let inf = f32::INFINITY;
        let cases: [(u128, f32, f32); 36] = [
            (4, 0.0, inf),
            (4, -0.0, -inf),
            (4, inf, 0.0),
            (4, -inf, -0.0),
            (4, 2f32.powi(127), 0.0),
            (4, -2f32.powi(127), -0.0),
            (4, 4.0, 0.25),
            (5, 0.0, inf),
            (5, -0.0, -inf),
            (5, -1.0, f32::NAN),
            (5, inf, 0.0),
            (5, 4.0, 0.5),
            (8, 0.0, 0.0),
            (8, -0.0, -0.0),
            (8, -4.0, f32::NAN),
            (8, inf, inf),
            (8, 4.0, 2.0),
            (3, 0.0, -inf),
            (3, -0.0, -inf),
            (3, -1.0, f32::NAN),
            (3, inf, inf),
            (3, 8.0, 3.0),
            // Turns: whole turns land on 0 however large.
            (1, 0.25, 1.0),
            (1, 1.0e9, 0.0),
            (0, 1.0e9, 1.0),
            (0, -3.0, 1.0),
            (1, 2.75, -1.0),
            (1, inf, f32::NAN),
            (0, -inf, f32::NAN),
            (1, f32::NAN, f32::NAN),
            (9, 20.0, 1.0),
            (9, -20.0, -1.0),
            (9, 1.0e30, 1.0),
            (9, 0.0, 0.0),
            (9, f32::NAN, f32::NAN),
            (2, -inf, 0.0),
        ];
        for (function, x, expected) in cases {
            let mufu = word(&[(0, 12, 0x308), (16, 8, 1), (32, 8, 0), (74, 6, function)]);
            let program = [mov(0, x.to_bits()), mufu, EXIT];
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            let machine = Machine::new(&translated.spirv);
            let report = machine.simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                ..Inputs::default()
            });
            // Log2, reciprocal and roots receive defined operands even
            // for inputs whose guest result comes from a separate case.
            let extended = match function {
                3 => Some(glsl::LOG2),
                5 => Some(glsl::INVERSE_SQRT),
                8 => Some(glsl::SQRT),
                _ => None,
            };
            if function == 4 || extended.is_some() {
                let operand = machine
                    .body
                    .iter()
                    .find_map(|instruction| match instruction.operands.as_slice() {
                        [_, _, _, divisor] if function == 4 && instruction.opcode == op::F_DIV => {
                            Some(*divisor)
                        }
                        [_, _, _, opcode, input]
                            if instruction.opcode == op::EXT_INST && Some(*opcode) == extended =>
                        {
                            Some(*input)
                        }
                        _ => None,
                    })
                    .unwrap();
                assert!(
                    machine.body.iter().any(|instruction| {
                        instruction.opcode == op::SELECT
                            && instruction.operands[1] == operand
                            && instruction.operands[3..].iter().any(|value| {
                                machine.constants.get(value).is_some_and(|bits| {
                                    bits.as_slice() == [u64::from(1.0_f32.to_bits())]
                                })
                            })
                    }),
                    "MUFU {function} of {x}: unguarded host operand"
                );
            }
            assert!(
                !report.undefined[0].contains(&registers[&1]),
                "MUFU {function} of {x}: an undefined result"
            );
            let got = f32::from_bits(report.invocations[0][&registers[&1]][0] as u32);
            let ok = if expected.is_nan() {
                got.is_nan()
            } else if expected == 0.0 || expected.is_infinite() {
                got.to_bits() == expected.to_bits()
            } else {
                (got - expected).abs() <= 1.0e-6 * expected.abs()
            };
            assert!(ok, "MUFU {function} of {x}: {got} (expected {expected})");
        }
    }

    #[test]
    fn vertex_pulling_decodes_every_format_as_the_abi_defines() {
        use echora_shader_abi::{
            PAGE_SHIFT, PUSH_PAGE_TABLE_OFFSET, PUSH_VERTEX_FETCH_OFFSET, Stage, VertexAttribute,
            VertexFormat, VertexLayout as L, VertexNumeric as N,
        };
        use echora_shader_abi::{VERTEX_FORMAT_ALIGNED, VERTEX_FORMAT_SPEC_BASE};
        // ALD R0..R3, a[0x80]: location 0's four words.
        let ald = word(&[
            (0, 12, 0x321),
            (16, 8, 0),
            (24, 8, 255),
            (32, 8, 255),
            (40, 10, 0x80),
            (74, 2, 3),
        ]);
        let code: Vec<_> = [ald, EXIT].iter().map(|&raw| decode(raw)).collect();
        let layout = Layout {
            stage: Stage::Vertex,
            ..Layout::workgroup([1, 1, 1])
        };
        let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let machine = Machine::new(&translated.spirv);
        // Consecutive guest pages are mapped to separate device regions.
        let (page_table, page, table) = (0x2000_0000u64, 0x3000_0000u64, 0x4000_0000u64);
        let next_page = page + 0x20000;
        let guest = 0x10u64 << PAGE_SHIFT;
        let data: Vec<u8> = (0..8192u32)
            .map(|n| (n.wrapping_mul(0x9e) ^ n >> 3) as u8)
            .collect();
        let stride = 24u32;
        let vertex = 5u32;
        // The CPU decode of the ABI's rules.
        let half = |bits: u32| f16_to_f32(bits as u16);
        let small = |raw: u32, mantissa: u32| -> f32 {
            let (e, m) = (raw >> mantissa, raw & ((1 << mantissa) - 1));
            match e {
                0 => m as f32 * 2f32.powi(-14 - mantissa as i32),
                31 => f32::from_bits(0x7f80_0000 | m << (23 - mantissa)),
                _ => f32::from_bits((e + 112) << 23 | m << (23 - mantissa)),
            }
        };
        let expected = |format: VertexFormat, element: &[u8]| -> [u32; 4] {
            let word_at = |at: usize| u32::from_le_bytes(element[at..at + 4].try_into().unwrap());
            let integer = format.integer();
            let mut out = [0, 0, 0, if integer { 1 } else { 1.0f32.to_bits() }];
            for c in 0..format.components as usize {
                let (raw, bits) = match format.layout {
                    L::Bits8 => (u32::from(element[c]), 8),
                    L::Bits16 => (
                        u32::from(u16::from_le_bytes([element[2 * c], element[2 * c + 1]])),
                        16,
                    ),
                    L::Bits32 => (word_at(4 * c), 32),
                    L::Packed1010102 => {
                        let (shift, bits) = [(0, 10), (10, 10), (20, 10), (30, 2)][c];
                        (word_at(0) >> shift & ((1u64 << bits) - 1) as u32, bits)
                    }
                    L::Packed111110 => {
                        let (shift, bits) = [(0, 11), (11, 11), (22, 10), (0, 0)][c];
                        (word_at(0) >> shift & ((1u32 << bits) - 1), bits)
                    }
                };
                let signed = if bits == 32 {
                    raw as i32
                } else {
                    ((raw << (32 - bits)) as i32) >> (32 - bits)
                };
                let largest = |b: u32| ((1u64 << b) - 1) as f32;
                out[c] = match (format.layout, format.numeric) {
                    (L::Packed111110, _) => small(raw, bits - 5).to_bits(),
                    (_, N::Unorm) => (raw as f32 / largest(bits)).to_bits(),
                    (_, N::Snorm) => (signed as f32 / largest(bits - 1)).max(-1.0).to_bits(),
                    (_, N::Uint) => raw,
                    (_, N::Sint) => signed as u32,
                    (_, N::Uscaled) => (raw as f32).to_bits(),
                    (_, N::Sscaled) => (signed as f32).to_bits(),
                    (L::Bits16, N::Float) => half(raw).to_bits(),
                    (_, N::Float) => raw,
                };
            }
            if format.bgra {
                out.swap(0, 2);
            }
            out
        };
        let formats = [
            (L::Bits8, N::Unorm, 4, false),
            (L::Bits8, N::Unorm, 4, true),
            (L::Bits8, N::Snorm, 3, false),
            (L::Bits8, N::Uint, 2, false),
            (L::Bits8, N::Sint, 4, false),
            (L::Bits8, N::Uscaled, 2, false),
            (L::Bits8, N::Sscaled, 3, false),
            (L::Bits16, N::Unorm, 2, false),
            (L::Bits16, N::Snorm, 4, false),
            (L::Bits16, N::Float, 4, false),
            (L::Bits16, N::Float, 3, false),
            (L::Bits16, N::Sint, 2, false),
            (L::Bits16, N::Uscaled, 4, false),
            (L::Bits32, N::Float, 3, false),
            (L::Bits32, N::Float, 1, false),
            (L::Bits32, N::Uint, 4, false),
            (L::Bits32, N::Sint, 2, false),
            (L::Packed1010102, N::Unorm, 4, false),
            (L::Packed1010102, N::Snorm, 4, false),
            (L::Packed1010102, N::Uint, 4, true),
            (L::Packed111110, N::Float, 3, false),
        ];
        for (layout, numeric, components, bgra) in formats {
            let format = VertexFormat {
                components,
                layout,
                numeric,
                bgra,
            };
            let mut attribute = VertexAttribute {
                address: guest,
                stride,
                divisor: 0,
                format: format.encode(),
                size: 4096,
                reserved: [0; 2],
            };
            let mut push = vec![0u8; 128];
            let at = PUSH_VERTEX_FETCH_OFFSET as usize;
            push[at..at + 8].copy_from_slice(&table.to_le_bytes());
            push[at + 12..at + 16].copy_from_slice(&1u32.to_le_bytes());
            let at = PUSH_PAGE_TABLE_OFFSET as usize;
            push[at..at + 8].copy_from_slice(&page_table.to_le_bytes());
            push[at + 8..at + 12].copy_from_slice(&0x10u32.to_le_bytes());
            push[at + 12..at + 16].copy_from_slice(&2u32.to_le_bytes());
            let mut inputs = Inputs {
                workgroup_count: [1, 1, 1],
                push,
                builtins: HashMap::from([(42, vec![u64::from(vertex)]), (43, vec![0])]),
                memory: BTreeMap::from([
                    (page_table, [page, next_page].map(u64::to_le_bytes).concat()),
                    (page, data[..4096].to_vec()),
                    (next_page, data[4096..].to_vec()),
                    (table, attribute.to_bytes().to_vec()),
                ]),
                ..Inputs::default()
            };
            let original = (vertex * stride) as usize;
            if layout == L::Packed111110 {
                // Zero, subnormal limits, normal limits, infinity and NaN.
                // Give each channel a different mantissa and compare bits.
                for exponent in [0u32, 1, 15, 30, 31] {
                    for fraction in [0, 1, 31] {
                        let r = (exponent << 6) | (fraction * 2);
                        let g = r | 1;
                        let b = (exponent << 5) | fraction;
                        let packed = (r | (g << 11) | (b << 22)).to_le_bytes();
                        inputs.memory.get_mut(&page).unwrap()[original..original + 4]
                            .copy_from_slice(&packed);
                        let report = machine.simulate(&inputs);
                        assert!(report.problems.is_empty(), "{:?}", report.problems);
                        let got =
                            [0, 1, 2, 3].map(|n| report.invocations[0][&registers[&n]][0] as u32);
                        assert_eq!(got, expected(format, &packed));
                    }
                }
                inputs.memory.insert(page, data[..4096].to_vec());
            }
            let both = [page, next_page];
            for (at, pages, stream_stride) in [
                (original, both, stride),
                (original + 1, both, stride),
                (original + 3, both, stride),
                (original + 3, both, stride - 1),
                (4092, both, stride),
                (4093, both, stride),
                (4094, both, stride),
                (4093, [page, 0], stride),
                (4093, [0, next_page], stride),
            ] {
                attribute.stride = stream_stride;
                attribute.address = guest + (at - (vertex * stream_stride) as usize) as u64;
                inputs.memory.insert(table, attribute.to_bytes().to_vec());
                inputs
                    .memory
                    .insert(page_table, pages.map(u64::to_le_bytes).concat());
                let element: [u8; 16] = std::array::from_fn(|i| {
                    let pos = at + i;
                    if pages[pos / 4096] == 0 { 0 } else { data[pos] }
                });
                let specialized = attribute
                    .aligned_components()
                    .then_some(format.encode() | u32::from(VERTEX_FORMAT_ALIGNED));
                for preferred in [0, format.encode()].into_iter().chain(specialized) {
                    inputs
                        .specialization
                        .insert(VERTEX_FORMAT_SPEC_BASE, preferred);
                    let report = machine.simulate(&inputs);
                    assert!(
                        report.problems.is_empty(),
                        "{format:?} at {at}: {:?}",
                        report.problems
                    );
                    let got: Vec<u32> = (0..4u8)
                        .map(|n| report.invocations[0][&registers[&n]][0] as u32)
                        .collect();
                    assert_eq!(
                        got,
                        expected(format, &element),
                        "{format:?} at {at} with pages {pages:x?}, specialization {preferred}"
                    );
                }
            }
            // Only complete components are visible. A partial element
            // starting three bytes before a page boundary may need neither,
            // one or both page entries, and up to five aligned data words.
            let at = 4093;
            attribute.address = guest + (at - original) as u64;
            inputs
                .memory
                .insert(page_table, both.map(u64::to_le_bytes).concat());
            let (unit, count) = match layout {
                L::Bits8 => (1, components as usize),
                L::Bits16 => (2, components as usize),
                L::Bits32 => (4, components as usize),
                _ => (4, 1),
            };
            for available in 0..=16 {
                attribute.size = (original + available) as u32;
                inputs.memory.insert(table, attribute.to_bytes().to_vec());
                let used = (available / unit).min(count) * unit;
                let mut element = [0; 16];
                element[..used].copy_from_slice(&data[at..at + used]);
                let report = machine.simulate(&inputs);
                assert!(report.problems.is_empty(), "{:?}", report.problems);
                let got = [0, 1, 2, 3].map(|n| report.invocations[0][&registers[&n]][0] as u32);
                assert_eq!(
                    got,
                    expected(format, &element),
                    "{format:?}, {available} bytes"
                );
                let pages = usize::from(used > 0) + usize::from(used > 3);
                let words = if used == 0 { 0 } else { (1 + used).div_ceil(4) };
                assert_eq!(
                    report.physical_reads,
                    2 + pages + words,
                    "{format:?}, {available} bytes"
                );
            }
            // Only the first 24 bytes of the table entry are live.
            inputs.memory.insert(table, vec![0; 24]);
            let unbound = machine.simulate(&inputs);
            assert_eq!(unbound.physical_reads, 2);
            let got: Vec<u32> = (0..4u8)
                .map(|n| unbound.invocations[0][&registers[&n]][0] as u32)
                .collect();
            assert!(unbound.problems.is_empty(), "{:?}", unbound.problems);
            assert_eq!(got, [0, 0, 0, 1.0f32.to_bits()]);
        }
        // Per instance: base 2, InstanceIndex 7, divisor 3: element 3 (a
        // 32-bit uint, the first word of element 3).
        let format = VertexFormat {
            components: 1,
            layout: L::Bits32,
            numeric: N::Uint,
            bgra: false,
        };
        let attribute = VertexAttribute {
            address: guest,
            stride,
            divisor: 3,
            format: format.encode(),
            size: 4096,
            reserved: [0; 2],
        };
        let mut push = vec![0u8; 128];
        let at = PUSH_VERTEX_FETCH_OFFSET as usize;
        push[at..at + 8].copy_from_slice(&table.to_le_bytes());
        push[at + 8..at + 12].copy_from_slice(&2u32.to_le_bytes());
        push[at + 12..at + 16].copy_from_slice(&1u32.to_le_bytes());
        let at = PUSH_PAGE_TABLE_OFFSET as usize;
        push[at..at + 8].copy_from_slice(&page_table.to_le_bytes());
        push[at + 8..at + 12].copy_from_slice(&0x10u32.to_le_bytes());
        push[at + 12..at + 16].copy_from_slice(&1u32.to_le_bytes());
        let mut inputs = Inputs {
            workgroup_count: [1, 1, 1],
            push,
            builtins: HashMap::from([(42, vec![9]), (43, vec![7])]),
            memory: BTreeMap::from([
                (page_table, page.to_le_bytes().to_vec()),
                (page, data[..4096].to_vec()),
                (table, attribute.to_bytes().to_vec()),
            ]),
            ..Inputs::default()
        };
        // Divisor zero uses VertexIndex, one uses InstanceIndex directly.
        for (divisor, element, divisions) in
            [(0, 9, 0), (1, 7, 0), (2, 4, 1), (3, 3, 1), (u32::MAX, 2, 1)]
        {
            let entry = VertexAttribute {
                divisor,
                ..attribute
            };
            inputs.memory.insert(table, entry.to_bytes().to_vec());
            let report = machine.simulate(&inputs);
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let at = (element * stride) as usize;
            let expected = u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
            assert_eq!(report.invocations[0][&registers[&0]][0] as u32, expected);
            assert_eq!(report.unsigned_divisions, divisions, "divisor {divisor}");
        }

        // Only one page is in the table. The low or high half of a
        // straddling word can still be visible. Never wrap to page zero.
        let first = PUSH_PAGE_TABLE_OFFSET as usize + 8;
        inputs.memory.insert(page, vec![0xab; 4096]);
        for (first_page, address, stride, expected, reads) in [
            (1u32, 4094, 0, 0xabab0000u32, 4),
            (0, 4094, 0, 0x0000abab, 4),
            (0, u64::MAX - 1, 0, 0, 2),
            (0, u64::MAX - 2, 1, 0, 2),
        ] {
            inputs.push[first..first + 4].copy_from_slice(&first_page.to_le_bytes());
            let entry = VertexAttribute {
                address,
                stride,
                ..attribute
            };
            inputs.memory.insert(table, entry.to_bytes().to_vec());
            let report = machine.simulate(&inputs);
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            assert_eq!(report.invocations[0][&registers[&0]][0] as u32, expected);
            assert_eq!(report.physical_reads, reads);
        }
    }

    #[test]
    fn vertex_ids_include_the_base_vertex_and_instance_ids_exclude_the_base_instance() {
        use echora_shader_abi::Stage;
        // ALD R0, a[0x2fc] (vertex id); ALD R1, a[0x2f8] (instance id).
        let ald = |d: u128, address: u128| {
            word(&[
                (0, 12, 0x321),
                (16, 8, d),
                (24, 8, 255),
                (32, 8, 255),
                (40, 10, address),
            ])
        };
        let code: Vec<_> = [ald(0, 0x2fc), ald(1, 0x2f8), EXIT]
            .iter()
            .map(|&raw| decode(raw))
            .collect();
        let layout = Layout {
            stage: Stage::Vertex,
            ..Layout::workgroup([1, 1, 1])
        };
        let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        // Index 10 of an indexed draw with base vertex 5494 (Vulkan's
        // VertexIndex 5504), the first instance of base instance 3.
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            builtins: HashMap::from([
                (42, vec![5504]),
                (4424, vec![5494]),
                (43, vec![3]),
                (4425, vec![3]),
            ]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let read = |n: u8| report.invocations[0][&registers[&n]][0] as u32;
        assert_eq!((read(0), read(1)), (5504, 0));
    }

    #[test]
    fn vertex_positions_default_unwritten_components() {
        use crate::decode::{Instruction, Op, Pred, Reg};
        use echora_shader_abi::Stage;

        let ast = |data, address, count, guard| Instruction {
            raw: 0,
            guard,
            op: Op::Ast {
                data: Reg(data),
                offset: Reg::ZERO,
                vertex: Reg::ZERO,
                address,
                count,
                patch: false,
            },
            uniform: false,
        };
        let layout = Layout {
            stage: Stage::Vertex,
            ..Layout::workgroup([1, 1, 1])
        };
        let mut shader = vec![
            decode(mov(0, (-0.75f32).to_bits())),
            decode(mov(1, 0.25f32.to_bits())),
            decode(mov(2, 0.5f32.to_bits())),
            decode(mov(3, 2.0f32.to_bits())),
        ];
        for (stores, expected) in [
            (vec![ast(0, 0x70, 2, Pred::TRUE)], [-0.75, 0.25, 0.0, 1.0]),
            (
                vec![
                    ast(0, 0x70, 1, Pred::TRUE),
                    ast(
                        0,
                        0x7c,
                        1,
                        Pred {
                            index: 7,
                            negated: true,
                        },
                    ),
                ],
                [-0.75, 0.0, 0.0, 1.0],
            ),
            (vec![ast(0, 0x70, 4, Pred::TRUE)], [-0.75, 0.25, 0.5, 2.0]),
            (
                vec![ast(0, 0x70, 2, Pred::TRUE), ast(3, 0x7c, 1, Pred::TRUE)],
                [-0.75, 0.25, 0.0, 2.0],
            ),
        ] {
            shader.truncate(4);
            shader.extend(stores);
            shader.push(decode(EXIT));
            let translated = crate::compute::translate(&shader, &layout).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let machine = Machine::new(&translated.spirv);
            let report = machine.simulate(&Inputs::default());
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let actual = report.invocations[0]
                .iter()
                .find_map(|(&id, value)| (machine.builtin(id) == Some(0)).then_some(value))
                .unwrap();
            assert_eq!(
                actual,
                &expected.map(|value: f32| u64::from(value.to_bits()))
            );
        }
    }

    #[test]
    fn traced_vertex_programs_record_their_position_and_texture_results() {
        use echora_shader_abi::{Stage, VERTEX_TRACE_HIGH_SPEC_ID, VERTEX_TRACE_LOW_SPEC_ID};
        // TLD4.R (2D, handle c[0x0][0x40]) R4, R0; AST.128 a[0x70], R4;
        // AST a[0x7c], R8 (w = NaN).
        let gather = word(&[
            (0, 12, 0xb63),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 1),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 0xf),
            (81, 3, 7),
        ]);
        let ast = |data: u128, address: u128, count: u128| {
            word(&[
                (0, 12, 0x322),
                (24, 8, 255),
                (32, 8, data),
                (40, 10, address),
                (64, 8, 255),
                (74, 2, count - 1),
            ])
        };
        let program = [
            mov(0, 0.5f32.to_bits()),
            mov(1, 0.25f32.to_bits()),
            mov(8, f32::NAN.to_bits()),
            gather,
            ast(4, 0x70, 4),
            ast(8, 0x7c, 1),
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let layout = Layout {
            stage: Stage::Vertex,
            vertex_trace: true,
            ..Layout::workgroup([1, 1, 1])
        };
        let translated = crate::compute::translate(&code, &layout).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let texture = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap();
        let texels: Vec<[u32; 4]> = (0..16u32).map(|n| [n, 0, 0, 0]).collect();
        let buffer = 0x8000u64;
        let run = |instance: u64| {
            Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([(
                    (0, texture.binding),
                    Image {
                        width: 4,
                        height: 4,
                        depth: 1,
                        layers: 1,
                        texels: texels.clone().into(),
                    },
                )]),
                // Index 10 of a draw with base vertex 5494.
                builtins: HashMap::from([
                    (42, vec![5504]),
                    (4424, vec![5494]),
                    (43, vec![instance]),
                    (4425, vec![3]),
                ]),
                memory: BTreeMap::from([(buffer, vec![0; 64 * 512])]),
                specialization: HashMap::from([
                    (VERTEX_TRACE_LOW_SPEC_ID, buffer as u32),
                    (VERTEX_TRACE_HIGH_SPEC_ID, 0),
                ]),
                ..Inputs::default()
            })
        };
        let report = run(3);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let words: Vec<u32> = report.memory[&buffer]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| u32::from_le_bytes(word))
            .collect();
        let record = &words[10 * 128..11 * 128];
        // Component 0 of the texels around (2.0, 1.0): (1,1) (2,1) (2,0)
        // (1,0), texel n = 4y + x.
        let gathered = [5, 6, 2, 1];
        assert_eq!(record[..4], [1, 1, 5504, 3]);
        assert_eq!(record[4..7], gathered[..3]);
        assert!(f32::from_bits(record[7]).is_nan());
        // The gather at instruction 3 (byte 0x30), run once.
        assert_eq!(record[8..14], [0x31, 1, 5, 6, 2, 1]);
        assert!(record[14..].iter().all(|&word| word == 0));
        assert!(words[..10 * 128].iter().all(|&word| word == 0));
        // Another instance: not traced.
        let report = run(4);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert!(report.memory[&buffer].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn permutes_in_the_fixed_order_modes_pick_bytes_by_the_selector_s_low_bits() {
        // PRMT.mode R4, R0, R2 (selector), R1 and PRMT.mode R5, R0, imm, R1,
        // c:a = bytes 0x77..0x00 (byte n is 0x11 * n). The orders: d byte
        // k = c:a byte orders[selector & 3][k] (PTX's prmt modes).
        let orders: [[[u32; 4]; 4]; 6] = [
            [[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]],
            [[0, 7, 6, 5], [1, 0, 7, 6], [2, 1, 0, 7], [3, 2, 1, 0]],
            [[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]],
            [[0, 1, 2, 3], [1, 1, 2, 3], [2, 2, 2, 3], [3, 3, 3, 3]],
            [[0, 0, 0, 0], [0, 1, 1, 1], [0, 1, 2, 2], [0, 1, 2, 3]],
            [[0, 1, 0, 1], [2, 3, 2, 3], [0, 1, 0, 1], [2, 3, 2, 3]],
        ];
        for (mode, table) in (1u128..).zip(orders) {
            for low in 0..4u32 {
                // High selector bits do not matter in these modes.
                let selector = 0x8765_43f0 | low;
                let program = [
                    mov(0, 0x3322_1100),
                    mov(1, 0x7766_5544),
                    mov(2, selector),
                    word(&[
                        (0, 12, 0x216),
                        (16, 8, 4),
                        (24, 8, 0),
                        (32, 8, 2),
                        (64, 8, 1),
                        (72, 3, mode),
                    ]),
                    word(&[
                        (0, 12, 0x816),
                        (16, 8, 5),
                        (24, 8, 0),
                        (32, 32, u128::from(selector)),
                        (64, 8, 1),
                        (72, 3, mode),
                    ]),
                    EXIT,
                ];
                let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
                let (translated, registers, _) =
                    translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
                assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
                let report = Machine::new(&translated.spirv).simulate(&Inputs {
                    workgroup_count: [1, 1, 1],
                    ..Inputs::default()
                });
                assert!(report.problems.is_empty(), "{:?}", report.problems);
                let expected = table[low as usize]
                    .iter()
                    .enumerate()
                    .fold(0u32, |word, (k, &byte)| word | (0x11 * byte) << (8 * k));
                for register in [4u8, 5] {
                    let got = report.invocations[0][&registers[&register]][0] as u32;
                    assert_eq!(got, expected, "mode {mode} selector {low} R{register}");
                }
            }
        }
    }

    #[test]
    fn unpacked_samples_take_their_coordinates_from_ra_and_the_rest_from_rb() {
        // TEX.LL with offsets, 3D, bit 60 clear (unpacked) R4, R16, R20:
        // Ra the coordinates alone (R16-R18; R19 a decoy), Rb the level
        // (R20) then the packed 4-bit offsets (R21: x + 1), as NAK lays out
        // unpacked texture operands (and the game's one unpacked form reads
        // them).
        let tex = word(&[
            (0, 12, 0xb60),
            (16, 8, 4),
            (24, 8, 16),
            (32, 8, 20),
            (40, 14, 0x10),
            (61, 3, 2),
            (64, 8, 255),
            (72, 4, 1),
            (76, 1, 1),
            (81, 3, 7),
            (87, 3, 3),
        ]);
        let program = [
            mov(16, 0.25f32.to_bits()),
            mov(17, 0.25f32.to_bits()),
            mov(18, 0.25f32.to_bits()),
            mov(19, 3.0f32.to_bits()),
            mov(20, 1.0f32.to_bits()),
            mov(21, 0x1),
            tex,
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let binding = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap()
            .binding;
        // Level l of a 3D texture (4 >> l on a side): texel n holds
        // 100 l + n.
        let level = |l: u32| {
            let side = 4 >> l;
            Image {
                width: side,
                height: side,
                depth: side,
                layers: 1,
                texels: (0..side * side * side)
                    .map(|n| [((100 * l + n) as f32).to_bits(), 0, 0, 0])
                    .collect(),
            }
        };
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            images: HashMap::from([((0, binding), level(0))]),
            mips: HashMap::from([((0, binding), vec![level(1), level(2)])]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        // Level 1 (2 x 2 x 2): (0.25, 0.25, 0.25) is texel (0, 0, 0), one
        // to the right texel 1.
        let got = f32::from_bits(report.invocations[0][&registers[&4]][0] as u32);
        assert_eq!(got, 101.0);
    }

    #[test]
    fn texels_read_from_a_file_as_touched_equal_those_read_up_front() {
        // 10,000 texels (past two 4096-texel blocks), as a dump writes them.
        let texels: Vec<[u32; 4]> = (0..10_000u32)
            .map(|n| {
                [
                    n,
                    n.wrapping_mul(2_654_435_761),
                    !n,
                    (n as f32 * 0.5).to_bits(),
                ]
            })
            .collect();
        let bytes: Vec<u8> = texels
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let path = std::env::temp_dir().join(format!(
            "echora-texels-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, bytes).unwrap();
        let lazy = Texels::from_file(&path).unwrap();
        let eager = Texels::from(texels.clone());
        assert_eq!(lazy.len(), 10_000);
        for n in [0, 1, 4095, 4096, 8191, 8192, 9999] {
            assert_eq!(lazy.get(n), Some(texels[n]), "texel {n}");
        }
        assert_eq!(lazy.get(10_000), None);
        assert_eq!(lazy, eager);
        // A sample through each gives the same result: TEX.LL R4, R0 (x,
        // y), R2 (level 0) of a 100 x 100 texture.
        let tex = word(&[
            (0, 12, 0xb60),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 2),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 0xf),
            (81, 3, 7),
            (87, 3, 3),
        ]);
        let program = [
            mov(0, 0.735f32.to_bits()),
            mov(1, 0.415f32.to_bits()),
            mov(2, 0),
            tex,
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        let binding = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap()
            .binding;
        let run = |texels: Texels| {
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([(
                    (0, binding),
                    Image {
                        width: 100,
                        height: 100,
                        depth: 1,
                        layers: 1,
                        texels,
                    },
                )]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            (4..8u8)
                .map(|n| report.invocations[0][&registers[&n]][0])
                .collect::<Vec<u64>>()
        };
        let expected: Vec<u64> = texels[41 * 100 + 73]
            .iter()
            .map(|&w| u64::from(w))
            .collect();
        assert_eq!(run(lazy.clone()), expected);
        assert_eq!(run(eager), expected);
        // A write reads the file's texels into memory first.
        let mut written = lazy;
        *written.get_mut(5000).unwrap() = [1, 2, 3, 4];
        assert_eq!(written.get(5000), Some([1, 2, 3, 4]));
        assert_eq!(written.get(4999), Some(texels[4999]));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn a_traced_fragment_program_s_record_prints_as_the_runtime_s_report() {
        use crate::header::{Header, Interpolation};
        use echora_shader_abi::{
            FRAGMENT_TRACE_PIXEL_SPEC_ID, Stage, TEXTURE_POOL_SET, VERTEX_TRACE_HIGH_SPEC_ID,
            VERTEX_TRACE_LOW_SPEC_ID, texture_pool,
        };
        // IPA R0, a[0x80]; IPA R1, a[0x84] (flat inputs given as words);
        // TEX.LZ R4, R0, R1 (2D, handle c[0x0][0x40]) xyzw; R0-R3 = R4-R7:
        // colour 0. Traced at pixel (10, 20).
        let ipa = |d: u128, address: u128| {
            word(&[
                (0, 12, 0x326),
                (16, 8, d),
                (24, 8, 255),
                (32, 8, 255),
                (64, 8, address / 4),
                (76, 2, 1),
                (81, 3, 7),
            ])
        };
        let tex = word(&[
            (0, 12, 0xb60),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 1),
            (40, 14, 0x10),
            (60, 1, 1),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 0xf),
            (81, 3, 7),
            (87, 3, 1),
        ]);
        let handle = 0x0030_0005;
        let bindless = word(&[
            (0, 12, 0x361),
            (16, 8, 16),
            (24, 8, 12),
            (32, 8, 14),
            (59, 1, 1),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 0xf),
            (81, 3, 7),
            (87, 3, 1),
        ]);
        let copy = |d: u128, a: u128| word(&[(0, 12, 0x202), (16, 8, d), (32, 8, a), (72, 4, 0xf)]);
        let program = [
            ipa(0, 0x80),
            ipa(1, 0x84),
            tex,
            copy(0, 4),
            copy(1, 5),
            copy(2, 6),
            copy(3, 7),
            mov(12, 0.625f32.to_bits()),
            mov(13, 0.375f32.to_bits()),
            mov(14, handle),
            bindless,
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let mut imap = [Interpolation::Unused; 128];
        imap[..2].fill(Interpolation::Constant);
        let layout = Layout {
            stage: Stage::Fragment,
            header: Some(Header {
                stage: Stage::Fragment,
                imap,
                targets: 0xf,
                writes_depth: false,
                writes_sample_mask: false,
                local_bytes: Some(0),
                outputs: [0; 5],
                outputs_beyond: false,
            }),
            vertex_trace: true,
            fragment_register_trace: Some((0x30, 0)),
            ..Layout::workgroup([1, 1, 1])
        };
        let translated = crate::compute::translate(&code, &layout).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let machine = Machine::new(&translated.spirv);
        assert!(machine.has_spec_id(VERTEX_TRACE_LOW_SPEC_ID));
        let binding = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap()
            .binding;
        let buffer = 0x7e00_0000_0000u64;
        let texels: Vec<[u32; 4]> = (0..16u32).map(|n| [n, 2 * n, 3 * n, 0x3f80_0000]).collect();
        let image = Image {
            width: 4,
            height: 4,
            depth: 1,
            layers: 1,
            texels: texels.into(),
        };
        let mut inputs = Inputs {
            workgroup_count: [1, 1, 1],
            builtins: HashMap::from([(
                15,
                [10.5f32, 20.5, 0.5, 1.0]
                    .map(|v| u64::from(v.to_bits()))
                    .to_vec(),
            )]),
            // Location 0 as the stage reads it: (0.625, 0.375) as words.
            locations: HashMap::from([(0, vec![0x3f20_0000, 0x3ec0_0000, 0, 0])]),
            images: HashMap::from([((0, binding), image.clone())]),
            image_arrays: HashMap::from([((TEXTURE_POOL_SET, texture_pool::SAMPLED_2D, 5), image)]),
            uniforms: HashMap::from([((TEXTURE_POOL_SET, texture_pool::FLAGS), vec![0; 24])]),
            memory: BTreeMap::from([(buffer, vec![0; 64 * 512])]),
            specialization: HashMap::from([
                (VERTEX_TRACE_LOW_SPEC_ID, buffer as u32),
                (VERTEX_TRACE_HIGH_SPEC_ID, (buffer >> 32) as u32),
                (FRAGMENT_TRACE_PIXEL_SPEC_ID, 10 | 20 << 16),
            ]),
            ..Inputs::default()
        };
        let report = machine.simulate(&inputs);
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let lines = trace_lines(&report.memory[&buffer]);
        // Texel (2, 1), number 6: 6, 12, 18 and 1.0; the TEX at 0x20.
        assert_eq!(lines.len(), 1, "{lines:?}");
        assert!(
            lines[0].ends_with(concat!(
                " | out [8e-45, 1.7e-44, 2.5e-44, 1.0] | tex at 0x20 x1 00000006 0000000c 00000012 3f800000",
                " | tex at 0xa0 x1 00000006 0000000c 00000012 3f800000 handle 0x00300005",
                " | before 0x30 r0 x1 3f200000",
            )),
            "{}",
            lines[0]
        );
        assert!(lines[0].starts_with("record 0: done 0x1 "), "{}", lines[0]);
        // A predicated-off instruction never observed the register, even
        // though the rest of the fragment wrote its texture trace.
        let mut skipped = code;
        skipped[3].guard = crate::decode::Pred {
            index: 7,
            negated: true,
        };
        let skipped = crate::compute::translate(&skipped, &layout).unwrap();
        let skipped = Machine::new(&skipped.spirv).simulate(&inputs);
        let skipped_lines = trace_lines(&skipped.memory[&buffer]);
        assert_eq!(skipped_lines.len(), 1);
        assert!(!skipped_lines[0].contains(" | before "));
        // Moving the watch to a different pixel excludes this invocation.
        inputs
            .specialization
            .insert(FRAGMENT_TRACE_PIXEL_SPEC_ID, 11 | 20 << 16);
        let missed = machine.simulate(&inputs);
        assert!(trace_lines(&missed.memory[&buffer]).is_empty());
    }

    #[test]
    fn gathers_pick_their_component_and_offset() {
        // TLD4.c (2D, handle c[0x0][0x40]) R4, R0 (x, then y, or x and y
        // then the packed offsets in R2): component c of the four texels
        // around the point, in Vulkan's order (i0,j1) (i1,j1) (i1,j0)
        // (i0,j0).
        let gather = |component: u128, offsets: bool| {
            word(&[
                (0, 12, 0xb63),
                (16, 8, 4),
                (24, 8, 0),
                (32, 8, if offsets { 2 } else { 1 }),
                (40, 14, 0x10),
                (61, 3, 1),
                (64, 8, 255),
                (72, 4, 0xf),
                (76, 1, u128::from(offsets)),
                (81, 3, 7),
                (87, 2, component),
            ])
        };
        // Texel (x, y), component c: 100c + 10y + x.
        let texels: Vec<[u32; 4]> = (0..16u32)
            .map(|n| [0, 1, 2, 3].map(|c| 100 * c + 10 * (n / 4) + n % 4))
            .collect();
        // (2.0, 1.0) in texels: i0 = 1, j0 = 0.
        let (x, y) = (0.5f32, 0.25f32);
        for (component, offsets, (dx, dy)) in [
            (1u32, false, (0i64, 0i64)),
            (2, false, (0, 0)),
            (1, true, (1, -1)),
        ] {
            let packed = (dx as u32 & 0xff) | (dy as u32 & 0xff) << 8;
            let program = [
                mov(0, x.to_bits()),
                mov(1, y.to_bits()),
                mov(2, packed),
                gather(u128::from(component), offsets),
                EXIT,
            ];
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let texture = translated
                .descriptors
                .iter()
                .find(|d| d.cbuf_offset == 0x40)
                .unwrap();
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([(
                    (0, texture.binding),
                    Image {
                        width: 4,
                        height: 4,
                        depth: 1,
                        layers: 1,
                        texels: texels.clone().into(),
                    },
                )]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let (i0, j0) = (1 + dx, dy);
            let value = |i: i64, j: i64| {
                let (i, j) = (i.clamp(0, 3) as u32, j.clamp(0, 3) as u32);
                100 * component + 10 * j + i
            };
            let expected = [
                value(i0, j0 + 1),
                value(i0 + 1, j0 + 1),
                value(i0 + 1, j0),
                value(i0, j0),
            ];
            let got: Vec<u32> = (4..8u8)
                .map(|n| report.invocations[0][&registers[&n]][0] as u32)
                .collect();
            assert_eq!(got, expected, "component {component} offsets ({dx}, {dy})");
        }
    }

    #[test]
    fn explicit_gradient_samples_read_their_coordinates() {
        // TXD (2D, handle c[0x0][0x40]) R4, R0 (x, y), R2 (dx/dx, dx/dy,
        // dy/dx, dy/dy): the simulator samples level 0 nearest, so the
        // texel at the coordinates whatever the gradients.
        let txd = word(&[
            (0, 12, 0xb6c),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 2),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 0x3),
            (81, 3, 7),
        ]);
        let texels: Vec<[u32; 4]> = (0..16u32)
            .map(|n| [n, n + 100, 0, 0].map(|v| (v as f32).to_bits()))
            .collect();
        let gradient = (1.0f32 / 4.0).to_bits();
        let program = [
            mov(0, 0.875f32.to_bits()),
            mov(1, 0.125f32.to_bits()),
            mov(2, gradient),
            mov(3, 0),
            mov(5, 0),
            mov(6, gradient),
            txd,
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let texture = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap();
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            images: HashMap::from([(
                (0, texture.binding),
                Image {
                    width: 4,
                    height: 4,
                    depth: 1,
                    layers: 1,
                    texels: texels.into(),
                },
            )]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        // Texel (3, 0): 3.0 and 103.0 in components 0 and 1 (mask 0x3).
        let read = |n: u8| f32::from_bits(report.invocations[0][&registers[&n]][0] as u32);
        assert_eq!((read(4), read(5)), (3.0, 103.0));
    }

    #[test]
    fn gradient_samples_of_every_dimension_read_their_coordinates() {
        // TXD R4, R0 (coordinates, then the layer), R8 (each coordinate's
        // d/dx and d/dy), handle c[0x0][0x40]: 1D (dimension 0), 3D (2) and
        // 2D array (5), on textures whose texel holds its index, sampled
        // nearest at level 0.
        let txd = |dimension: u128| {
            word(&[
                (0, 12, 0xb6c),
                (16, 8, 4),
                (24, 8, 0),
                (32, 8, 8),
                (40, 14, 0x10),
                (61, 3, dimension),
                (64, 8, 255),
                (72, 4, 0x1),
                (81, 3, 7),
            ])
        };
        let small = 0.01f32.to_bits();
        // (dimension, Ra values, image (width, height, depth, layers), the
        // texel expected).
        let cases: [(u128, Vec<u32>, [u32; 4], f32); 3] = [
            (0, vec![0.625f32.to_bits()], [4, 1, 1, 1], 2.0),
            (
                2,
                vec![0.75f32.to_bits(), 0.25f32.to_bits(), 0.75f32.to_bits()],
                [2, 2, 2, 1],
                5.0,
            ),
            (
                5,
                vec![0.75f32.to_bits(), 0.75f32.to_bits(), 1],
                [2, 2, 1, 2],
                7.0,
            ),
        ];
        for (dimension, a, [width, height, depth, layers], expected) in cases {
            let mut program: Vec<u128> = a
                .iter()
                .enumerate()
                .map(|(n, &value)| mov(n as u128, value))
                .collect();
            program.extend((8..14).map(|n| mov(n, small)));
            program.push(txd(dimension));
            program.push(EXIT);
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let texture = translated
                .descriptors
                .iter()
                .find(|d| d.cbuf_offset == 0x40)
                .unwrap();
            let count = width * height * depth * layers;
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([(
                    (0, texture.binding),
                    Image {
                        width,
                        height,
                        depth,
                        layers,
                        texels: (0..count)
                            .map(|n| [(n as f32).to_bits(), 0, 0, 0])
                            .collect(),
                    },
                )]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let got = f32::from_bits(report.invocations[0][&registers[&4]][0] as u32);
            assert_eq!(got, expected, "dimension {dimension}");
        }
    }

    #[test]
    fn linear_depth_compares_weight_the_four_results() {
        // TEX.LZ.DC R4, R0 (x, y), R2 (reference): level 0 (λ 0, the mag
        // filter). Texel (x, y) of a 4 x 4 depth texture: 0.1 (x + y). At
        // (0.5, 0.25), texel coordinates (2, 1): the four around are (1, 0)
        // 0.1, (2, 0) 0.2, (1, 1) 0.2 and (2, 1) 0.3, each weighted 1/4;
        // reference 0.25 by less or equal holds for (2, 1) only.
        let depth = |x: u32, y: u32| 0.1 * (x + y) as f32;
        let texels: Vec<[u32; 4]> = (0..16u32)
            .map(|n| [depth(n % 4, n / 4).to_bits(), 0, 0, 0])
            .collect();
        let sample = word(&[
            (0, 12, 0xb60),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 2),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 0x1),
            (78, 1, 1),
            (81, 3, 7),
            (87, 3, 1),
        ]);
        let program = [
            mov(0, 0.5f32.to_bits()),
            mov(1, 0.25f32.to_bits()),
            mov(2, 0.25f32.to_bits()),
            sample,
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        let binding = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap()
            .binding;
        let run = |sampler: Sampler| {
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([(
                    (0, binding),
                    Image {
                        width: 4,
                        height: 4,
                        depth: 1,
                        layers: 1,
                        texels: texels.clone().into(),
                    },
                )]),
                samplers: HashMap::from([((0, binding), sampler)]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            f32::from_bits(report.invocations[0][&registers[&4]][0] as u32)
        };
        let compare = Sampler {
            compare: Some(3),
            ..Sampler::default()
        };
        // Nearest: texel (2, 1) alone.
        assert_eq!(run(compare), 1.0);
        // Bilinear (PCF): a quarter.
        let pcf = Sampler {
            mag_linear: true,
            ..compare
        };
        assert_eq!(run(pcf), 0.25);
        // A minimum λ of 1 minifies: the (nearest) min filter.
        assert_eq!(
            run(Sampler {
                min_lod: 1.0,
                ..pcf
            }),
            1.0
        );
        assert_eq!(
            run(Sampler {
                min_lod: 1.0,
                min_linear: true,
                ..pcf
            }),
            0.25
        );
    }

    #[test]
    fn depth_compares_test_the_reference_by_the_sampler_s_op() {
        // Texel (x, y) of a 4 x 4 depth texture: 0.1 (x + y).
        let depth = |x: u32, y: u32| 0.1 * (x + y) as f32;
        let texels: Vec<[u32; 4]> = (0..16u32)
            .map(|n| [depth(n % 4, n / 4).to_bits(), 0, 0, 0])
            .collect();
        // TEX.LZ.DC R4, R0 (x, y), R2 (reference); TLD4.DC R4, R0, R2.
        let sample = |gather: bool| {
            word(&[
                (0, 12, if gather { 0xb63 } else { 0xb60 }),
                (16, 8, 4),
                (24, 8, 0),
                (32, 8, 2),
                (40, 14, 0x10),
                (61, 3, 1),
                (64, 8, 255),
                (72, 4, if gather { 0xf } else { 0x1 }),
                (78, 1, 1),
                (81, 3, 7),
                (87, 3, if gather { 0 } else { 1 }),
            ])
        };
        let reference = 0.35f32;
        // (2.0, 1.0) in texels: nearest (2, 1) = 0.3; the gather's (1,1)
        // (2,1) (2,0) (1,0) = 0.2 0.3 0.2 0.1.
        let (x, y) = (0.625f32, 0.375f32);
        for compare in [3u32, 4] {
            let holds = |d: f32| {
                let holds = if compare == 3 {
                    reference <= d
                } else {
                    reference > d
                };
                if holds { 1.0f32 } else { 0.0 }
            };
            for gather in [false, true] {
                let (x, y) = if gather { (0.5f32, 0.25f32) } else { (x, y) };
                let program = [
                    mov(0, x.to_bits()),
                    mov(1, y.to_bits()),
                    mov(2, reference.to_bits()),
                    sample(gather),
                    EXIT,
                ];
                let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
                let (translated, registers, _) =
                    translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
                assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
                let texture = translated
                    .descriptors
                    .iter()
                    .find(|d| d.cbuf_offset == 0x40)
                    .unwrap();
                let report = Machine::new(&translated.spirv).simulate(&Inputs {
                    workgroup_count: [1, 1, 1],
                    images: HashMap::from([(
                        (0, texture.binding),
                        Image {
                            width: 4,
                            height: 4,
                            depth: 1,
                            layers: 1,
                            texels: texels.clone().into(),
                        },
                    )]),
                    compare_op: Some(compare),
                    ..Inputs::default()
                });
                assert!(report.problems.is_empty(), "{:?}", report.problems);
                let read = |n: u8| f32::from_bits(report.invocations[0][&registers[&n]][0] as u32);
                if gather {
                    let expected = [depth(1, 1), depth(2, 1), depth(2, 0), depth(1, 0)].map(holds);
                    assert_eq!(
                        [read(4), read(5), read(6), read(7)],
                        expected,
                        "gather, op {compare}"
                    );
                } else {
                    assert_eq!(read(4), holds(depth(2, 1)), "sample, op {compare}");
                }
            }
        }
    }

    #[test]
    fn cube_samples_project_directions_into_their_face_and_mip() {
        // Each face labels its own (x,y) texels. The two cubes and both
        // mip levels have distinct values even at coincident coordinates.
        let image = |side, mip: u32, layers| Image {
            width: side,
            height: side,
            depth: 1,
            layers,
            texels: (0..side * side * layers)
                .map(|i| {
                    let label =
                        1000 * mip + 100 * (i / (side * side)) + 10 * (i / side % side) + i % side;
                    [(label as f32).to_bits(), 0, 0, 0]
                })
                .collect(),
        };
        let sample = |direction: [f32; 3], cube: Option<u32>, lod: f32, sampler| {
            // TEX.LL with the guest's direction (and optional leading cube
            // index) in Ra, explicit level in Rb.
            let mut words: Vec<_> = cube
                .into_iter()
                .chain(direction.map(f32::to_bits))
                .enumerate()
                .map(|(i, w)| mov(i as u128, w))
                .collect();
            words.extend([
                mov(8, lod.to_bits()),
                word(&[
                    (0, 12, 0xb60),
                    (16, 8, 4),
                    (32, 8, 8),
                    (40, 14, 0x10),
                    (61, 3, if cube.is_some() { 7 } else { 3 }),
                    (64, 8, 255),
                    (72, 4, 1),
                    (81, 3, 7),
                    (87, 3, 3),
                ]),
                EXIT,
            ]);
            let code: Vec<_> = words.into_iter().map(decode).collect();
            let (stage, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            let binding = stage
                .descriptors
                .iter()
                .find(|d| d.cbuf_offset == 0x40)
                .unwrap()
                .binding;
            let layers = if cube.is_some() { 12 } else { 6 };
            let result = Machine::new(&stage.spirv).simulate(&Inputs {
                workgroup_count: [1; 3],
                sampler,
                images: HashMap::from([((0, binding), image(4, 0, layers))]),
                mips: HashMap::from([((0, binding), vec![image(2, 1, layers)])]),
                ..Inputs::default()
            });
            assert!(result.problems.is_empty(), "{:?}", result.problems);
            f32::from_bits(result.invocations[0][&registers[&4]][0] as u32)
        };
        let nearest = Sampler::default();
        // Derivatives in the major direction change UV off-axis but a
        // scaled copy of the whole direction leaves UV unchanged.
        let projection = CubeProjection::new([2.0, 1.0, -1.0]);
        assert_eq!(projection.gradient([2.0, 1.0, -1.0]), [0.0; 2]);
        assert_eq!(projection.gradient([1.0, 0.0, 0.0]), [-0.125, 0.125]);
        for (face, (axis, off_axis)) in [
            ([1., 0., 0.], [2., 1., -1.]),
            ([-1., 0., 0.], [-2., 1., 1.]),
            ([0., 1., 0.], [1., 2., -1.]),
            ([0., -1., 0.], [1., -2., 1.]),
            ([0., 0., 1.], [1., 1., 2.]),
            ([0., 0., -1.], [-1., 1., -2.]),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(sample(axis, None, 0., nearest), (100 * face + 22) as f32);
            assert_eq!(
                sample(off_axis, None, 0., nearest),
                (100 * face + 13) as f32
            );
        }
        assert_eq!(sample([0., 0., -1.], Some(1), 1., nearest), 2111.);
        assert_eq!(sample([0., 0., -1.], Some(7), 1., nearest), 2111.);
        let linear = Sampler {
            mag_linear: true,
            mip_linear: true,
            ..nearest
        };
        // +Z's right edge meets +X's left edge. Both adjacent face rows
        // contribute even when the sampler asks for ordinary repeat wrapping.
        assert_eq!(sample([1., 0., 1.], None, 0., linear.repeat()), 216.5);
        assert_eq!(
            sample(
                [1., 0., 0.],
                None,
                0.5,
                Sampler {
                    mip_linear: true,
                    ..nearest
                }
            ),
            516.5
        );
    }

    #[test]
    fn explicit_and_gradient_levels_pick_their_mip() {
        // Level l of a 4 x 4 texture: (4 >> l)^2 texels, texel n holding
        // 1000 l + n.
        let level = |l: u32| {
            let side = 4 >> l;
            Image {
                width: side,
                height: side,
                depth: 1,
                layers: 1,
                texels: (0..side * side).map(|n| [1000 * l + n, 0, 0, 0]).collect(),
            }
        };
        let texture = |raw: u128, registers: &[u32]| {
            let mut program: Vec<u128> = registers
                .iter()
                .enumerate()
                .map(|(n, &value)| mov(n as u128, value))
                .collect();
            program.extend([raw, EXIT]);
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let binding = translated
                .descriptors
                .iter()
                .find(|d| d.cbuf_offset == 0x40)
                .unwrap()
                .binding;
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([((0, binding), level(0))]),
                mips: HashMap::from([((0, binding), vec![level(1), level(2)])]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            (0..4u8)
                .map(|n| {
                    registers
                        .get(&(4 + n))
                        .map_or(0, |v| report.invocations[0][v][0] as u32)
                })
                .collect::<Vec<u32>>()
        };
        let common = |opcode: u128, mask: u128, lod: u128| {
            word(&[
                (0, 12, opcode),
                (16, 8, 4),
                (24, 8, 0),
                (32, 8, 2),
                (40, 14, 0x10),
                (61, 3, 1),
                (64, 8, 255),
                (72, 4, mask),
                (81, 3, 7),
                (87, 3, lod),
            ])
        };
        let (x, y) = (0.6f32.to_bits(), 0.6f32.to_bits());
        // TEX.LL R4, R0 (x, y), R2 (level): 1.4 is level 1's texel (1, 1),
        // 1.6 level 2's only texel.
        assert_eq!(
            texture(common(0xb60, 1, 3), &[x, y, 1.4f32.to_bits()])[0],
            1003
        );
        assert_eq!(
            texture(common(0xb60, 1, 3), &[x, y, 1.6f32.to_bits()])[0],
            2000
        );
        // TXD R4, R0 (x, y), R2.. (gradients of 0.5: two level-0 texels,
        // level 1).
        let txd = word(&[
            (0, 12, 0xb6c),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 2),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 1),
            (81, 3, 7),
        ]);
        let half = 0.5f32.to_bits();
        assert_eq!(texture(txd, &[x, y, half, 0, 0, half])[0], 1003);
        // TLD.LL R4, R0 (x, y integer), R2 (level 1): texel (1, 0) there.
        assert_eq!(texture(common(0xb66, 1, 3), &[1, 0, 1])[0], 1001);
        // TXQ R4, level R0 = 1: 2 x 2, three levels.
        let txq = word(&[
            (0, 12, 0xb6f),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 255),
            (40, 14, 0x10),
            (64, 8, 255),
            (72, 4, 0xf),
        ]);
        assert_eq!(texture(txq, &[1]), vec![2, 2, 1, 3]);
    }

    #[test]
    fn level_queries_of_arrays_drop_the_layer() {
        use crate::header::{Header, Interpolation};
        use echora_shader_abi::Stage;
        // R0 = layer 1; IPA R1, a[0x80]; IPA R2, a[0x84]; TMML R4 (2D array,
        // handle c[0x0][0x40]), R0 (layer, x, y), mask 0x3: the level as 8.8
        // fixed point, clamped and not, from the coordinates alone.
        let ipa = |d: u128, address: u128| {
            word(&[
                (0, 12, 0x326),
                (16, 8, d),
                (24, 8, 255),
                (32, 8, 255),
                (64, 8, address / 4),
                (81, 3, 7),
            ])
        };
        let tmml = word(&[
            (0, 12, 0xb69),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 255),
            (40, 14, 0x10),
            (61, 3, 5),
            (64, 8, 255),
            (72, 4, 3),
            (81, 3, 7),
        ]);
        let code: Vec<_> = [mov(0, 1), ipa(1, 0x80), ipa(2, 0x84), tmml, EXIT]
            .iter()
            .map(|&raw| decode(raw))
            .collect();
        let mut imap = [Interpolation::Unused; 128];
        imap[..2].fill(Interpolation::ScreenLinear);
        let layout = Layout {
            stage: Stage::Fragment,
            header: Some(Header {
                stage: Stage::Fragment,
                imap,
                targets: 0,
                writes_depth: false,
                writes_sample_mask: false,
                local_bytes: Some(0),
                outputs: [0; 5],
                outputs_beyond: false,
            }),
            ..Layout::workgroup([1, 1, 1])
        };
        let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let binding = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap()
            .binding;
        // An 8 x 8 array of two layers, sampled 0.25 apart in x and 0.5 in
        // y (four level-0 texels a pixel): level 2 (with the layer taken as
        // a coordinate, y would be lost and the level 1).
        let quad: Vec<QuadPixel> = (0..4u32)
            .map(|n| {
                let (u, v) = (0.125 + (n % 2) as f32 * 0.25, 0.125 + (n / 2) as f32 * 0.5);
                QuadPixel {
                    frag_coord: [10.5 + (n % 2) as f32, 20.5 + (n / 2) as f32, 0.5, 1.0],
                    locations: HashMap::from([(
                        0,
                        vec![u64::from(u.to_bits()), u64::from(v.to_bits()), 0, 0],
                    )]),
                    helper: false,
                }
            })
            .collect();
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            images: HashMap::from([(
                (0, binding),
                Image {
                    width: 8,
                    height: 8,
                    depth: 1,
                    layers: 2,
                    texels: vec![[0; 4]; 128].into(),
                },
            )]),
            quad,
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        for (n, invocation) in report.invocations.iter().enumerate().take(4) {
            let read = |r: u8| invocation[&registers[&r]][0] as u32;
            assert_eq!((read(4), read(5)), (512, 512), "pixel {n}");
        }
    }

    #[test]
    fn a_quad_s_coordinates_pick_its_implicit_level() {
        use crate::header::{Header, Interpolation};
        use echora_shader_abi::Stage;
        // IPA R0, a[0x80]; IPA R1, a[0x84] (screen-linear); TEX R4, R0, R1
        // (2D, implicit level, handle c[0x0][0x40]), x only.
        let ipa = |d: u128, address: u128| {
            word(&[
                (0, 12, 0x326),
                (16, 8, d),
                (24, 8, 255),
                (32, 8, 255),
                (64, 8, address / 4),
                (81, 3, 7),
            ])
        };
        let tex = word(&[
            (0, 12, 0xb60),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 1),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 1),
            (81, 3, 7),
        ]);
        let code: Vec<_> = [ipa(0, 0x80), ipa(1, 0x84), tex, EXIT]
            .iter()
            .map(|&raw| decode(raw))
            .collect();
        let mut imap = [Interpolation::Unused; 128];
        imap[..2].fill(Interpolation::ScreenLinear);
        let layout = Layout {
            stage: Stage::Fragment,
            header: Some(Header {
                stage: Stage::Fragment,
                imap,
                targets: 0,
                writes_depth: false,
                writes_sample_mask: false,
                local_bytes: Some(0),
                outputs: [0; 5],
                outputs_beyond: false,
            }),
            ..Layout::workgroup([1, 1, 1])
        };
        let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
        let binding = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap()
            .binding;
        let machine = Machine::new(&translated.spirv);
        // Level l of an 8 x 8 texture: texel n holds 1000 l + n.
        let level = |l: u32| {
            let side = 8 >> l;
            Image {
                width: side,
                height: side,
                depth: 1,
                layers: 1,
                texels: (0..side * side).map(|n| [1000 * l + n, 0, 0, 0]).collect(),
            }
        };
        // Pixel (i, j) of the quad samples (0.125 + i step, 0.125 + j step);
        // the bottom right one is a helper.
        let run_with = |step: f32, sampler: Sampler| {
            let quad: Vec<QuadPixel> = (0..4u32)
                .map(|n| {
                    let (i, j) = ((n % 2) as f32, (n / 2) as f32);
                    let (u, v) = (0.125 + i * step, 0.125 + j * step);
                    QuadPixel {
                        frag_coord: [10.5 + i, 20.5 + j, 0.5, 1.0],
                        locations: HashMap::from([(
                            0,
                            vec![u64::from(u.to_bits()), u64::from(v.to_bits()), 0, 0],
                        )]),
                        helper: n == 3,
                    }
                })
                .collect();
            let report = machine.simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([((0, binding), level(0))]),
                mips: HashMap::from([((0, binding), vec![level(1), level(2)])]),
                quad,
                sampler,
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let values = (0..4)
                .map(|n| report.invocations[n][&registers[&4]][0] as u32)
                .collect::<Vec<u32>>();
            (values, report.notes)
        };
        let run = |step: f32| run_with(step, Sampler::default()).0;
        // 0.5 apart: 4 level-0 texels, λ = 2: level 2 (2 x 2), one texel a
        // pixel.
        assert_eq!(run(0.5), vec![2000, 2001, 2002, 2003]);
        // 0.25 apart: λ = 1, level 1 (4 x 4): texels by (u, v) * 4.
        let level_one = |u: f32, v: f32| 1000 + (v * 4.0) as u32 * 4 + (u * 4.0) as u32;
        assert_eq!(
            run(0.25),
            vec![
                level_one(0.125, 0.125),
                level_one(0.375, 0.125),
                level_one(0.125, 0.375),
                level_one(0.375, 0.375)
            ]
        );
        // 1/16 apart: λ < 0, level 0.
        let level_zero = |u: f32, v: f32| (v * 8.0) as u32 * 8 + (u * 8.0) as u32;
        assert_eq!(run(0.0625)[0], level_zero(0.125, 0.125));
        // The sampler's bias and clamps on the implicit λ: 0.25 apart (λ 1)
        // biased by 1 reads level 2; 0.5 apart (λ 2) held to 1 reads level
        // 1.
        let biased = Sampler {
            lod_bias: 1.0,
            ..Sampler::default()
        };
        assert_eq!(run_with(0.25, biased).0, vec![2000, 2000, 2000, 2000]);
        let held = Sampler {
            max_lod: 1.0,
            ..Sampler::default()
        };
        assert_eq!(
            run_with(0.5, held).0,
            vec![
                level_one(0.125, 0.125),
                level_one(0.625, 0.125),
                level_one(0.125, 0.625),
                level_one(0.625, 0.625)
            ]
        );
        // Anisotropy is only recorded: the same texels, and a note.
        let anisotropic = Sampler {
            max_anisotropy: 16.0,
            ..Sampler::default()
        };
        let (values, notes) = run_with(0.5, anisotropic);
        assert_eq!(values, vec![2000, 2001, 2002, 2003]);
        assert!(
            notes.iter().any(|note| note.contains("anisotropic")),
            "{notes:?}"
        );
    }

    #[test]
    fn guarded_writes_invalidate_only_the_touched_gather_offsets() {
        // LEA sets P0 from the carry of R6 + 1. Under P0, replace
        // either the first pair of offsets or an unrelated register.
        for (target, carry) in [(8, true), (2, false), (2, true)] {
            let program = [
                mov(0, 0.5f32.to_bits()),
                mov(1, 0.5f32.to_bits()),
                mov(2, 0x0001_0000),
                mov(3, 0x0101_0100),
                mov(6, if carry { u32::MAX } else { 0 }),
                mov(7, 1),
                word(&[
                    (0, 12, 0x211),
                    (16, 8, 9),
                    (24, 8, 6),
                    (32, 8, 7),
                    (64, 8, 255),
                    (81, 3, 0),
                ]),
                mov(target, 0) & !(7 << 12),
                word(&[
                    (0, 12, 0xb63),
                    (16, 8, 12),
                    (24, 8, 0),
                    (32, 8, 2),
                    (40, 14, 0x10),
                    (60, 1, 1),
                    (61, 3, 1),
                    (64, 8, 14),
                    (72, 4, 15),
                    (76, 2, 2),
                    (81, 3, 7),
                ]),
                EXIT,
            ];
            let code: Vec<_> = program.into_iter().map(decode).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1; 3])).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let machine = Machine::new(&translated.spirv);
            let gathers = machine
                .body
                .iter()
                .filter(|i| i.opcode == op::IMAGE_GATHER)
                .count();
            assert_eq!(gathers, if target == 2 { 4 } else { 1 });
            let image = Image {
                width: 2,
                height: 2,
                depth: 1,
                layers: 1,
                texels: (1..=4).map(|i| [(i as f32).to_bits(), 0, 0, 0]).collect(),
            };
            let report = machine.simulate(&Inputs {
                workgroup_count: [1; 3],
                images: [((0, translated.descriptors[0].binding), image)].into(),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let actual = [12, 13, 14, 15]
                .map(|r| f32::from_bits(report.invocations[0][&registers[&r]][0] as u32));
            let second = if target == 2 && carry { 1.0 } else { 2.0 };
            assert_eq!(actual, [1.0, second, 3.0, 4.0]);
        }
    }

    #[test]
    fn compute_fetch_and_per_tap_gather_follow_the_bound_texture_format() {
        use crate::compute::{SampleType, SampledTexture};
        let fetch = word(&[
            (0, 12, 0xb66),
            (16, 8, 10),
            (24, 8, 0),
            (32, 8, 1),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 1),
            (81, 3, 7),
            (87, 3, 1),
        ]);
        let gather = word(&[
            (0, 12, 0xb63),
            (16, 8, 12),
            (24, 8, 2),
            (32, 8, 4),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 14),
            (72, 4, 0xf),
            (76, 2, 2),
            (81, 3, 7),
        ]);
        let program = [
            mov(0, 0),
            mov(1, 0),
            mov(2, 0.5f32.to_bits()),
            mov(3, 0.5f32.to_bits()),
            // The same row-major offsets loaded by MOV and IMAD R5, RZ, RZ, imm.
            mov(4, 0x0001_0000),
            word(&[
                (0, 12, 0x424),
                (16, 8, 5),
                (24, 8, 255),
                (32, 32, 0x0101_0100),
                (64, 8, 255),
            ]),
            fetch,
            gather,
            EXIT,
        ];
        let code: Vec<_> = program.into_iter().map(decode).collect();
        for (sample_type, value) in [
            (SampleType::Float, 0.25f32.to_bits()),
            (SampleType::Unsigned, 0x4321),
            (SampleType::Signed, (-123i32) as u32),
        ] {
            let layout = Layout {
                sampled_textures: &[SampledTexture {
                    bank: 0,
                    offset: 0x40,
                    view: 2,
                    sample_type,
                }],
                ..Layout::workgroup([1, 1, 1])
            };
            let (program, registers, _) = translate_with_registers(&code, &layout).unwrap();
            assert_eq!(crate::spirv::tests::validate(&program.spirv), None);
            let [descriptor] = program.descriptors.as_slice() else {
                panic!("one resource must supply both instructions");
            };
            let machine = Machine::new(&program.spirv);
            assert_eq!(
                machine
                    .body
                    .iter()
                    .filter(|i| i.opcode == op::IMAGE_GATHER)
                    .count(),
                1
            );
            let image = Image {
                width: 2,
                height: 2,
                depth: 1,
                layers: 1,
                texels: (0..4).map(|i| [value + i, 0, 0, 0]).collect(),
            };
            let report = machine.simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: [((0, descriptor.binding), image)].into(),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            for (register, offset) in [(10, 0), (12, 0), (13, 1), (14, 2), (15, 3)] {
                assert_eq!(
                    report.invocations[0][&registers[&register]][0],
                    u64::from(value + offset)
                );
            }
        }
    }

    #[test]
    fn vertex_programs_sample_at_explicit_levels_and_fetch_texels_exactly() {
        use echora_shader_abi::Stage;
        // An R32F 2 x 2 texture (texel (x, y) = x + 2y; level 1 holds 10)
        // bound with a bilinear sampler, read by a vertex program:
        // TEX (implicit level) R10 and TEX.LZ R11 at (0.5, 0.5) (x in R0,
        // y in R1); TEX.LL R12 at (0.5, 0.5) level 1.0 (R2); TLD.LZ R13
        // and TLD.LL R14 (level 1 in R8) at texel (1, 0) (R6, R7). Outside
        // fragment programs an implicit level is level 0 (an explicit Lod
        // of 0, not an implicit sample), and a fetch never filters.
        let tex = |opcode: u128, d: u128, a: u128, b: u128, lod: u128| {
            word(&[
                (0, 12, opcode),
                (16, 8, d),
                (24, 8, a),
                (32, 8, b),
                (40, 14, 0x10),
                (61, 3, 1),
                (64, 8, 255),
                (72, 4, 1),
                (81, 3, 7),
                (87, 3, lod),
            ])
        };
        let program = [
            mov(0, 0.5f32.to_bits()),
            mov(1, 0.5f32.to_bits()),
            mov(2, 1.0f32.to_bits()),
            mov(6, 1),
            mov(7, 0),
            mov(8, 1),
            tex(0xb60, 10, 0, 1, 0),
            tex(0xb60, 11, 0, 1, 1),
            tex(0xb60, 12, 0, 2, 3),
            tex(0xb66, 13, 6, 7, 1),
            tex(0xb66, 14, 6, 8, 3),
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let layout = Layout {
            stage: Stage::Vertex,
            ..Layout::workgroup([1, 1, 1])
        };
        let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        // No implicit-level sample in a vertex program.
        let words = &translated.spirv;
        let mut at = 5;
        while at < words.len() {
            let (count, opcode) = ((words[at] >> 16) as usize, words[at] as u16);
            assert_ne!(opcode, op::IMAGE_SAMPLE_IMPLICIT_LOD);
            at += count.max(1);
        }
        let binding = translated
            .descriptors
            .iter()
            .find(|d| d.cbuf_offset == 0x40)
            .unwrap()
            .binding;
        let image = |side: u32, values: &[f32]| Image {
            width: side,
            height: side,
            depth: 1,
            layers: 1,
            texels: values.iter().map(|&v| [v.to_bits(), 0, 0, 0]).collect(),
        };
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            images: HashMap::from([((0, binding), image(2, &[0.0, 1.0, 2.0, 3.0]))]),
            mips: HashMap::from([((0, binding), vec![image(1, &[10.0])])]),
            samplers: HashMap::from([((0, binding), Sampler::default().linear())]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let read = |n: u8| f32::from_bits(report.invocations[0][&registers[&n]][0] as u32);
        // Bilinear at the centre of level 0: the mean; level 1's one texel.
        assert_eq!(read(10), 1.5);
        assert_eq!(read(11), 1.5);
        assert_eq!(read(12), 10.0);
        // Fetches: the texel itself, at its level.
        assert_eq!(read(13), 1.0);
        assert_eq!(read(14), 10.0);
    }

    #[test]
    fn least_level_samples_take_their_clamp_from_the_layer_register() {
        use crate::header::{Header, Interpolation};
        use echora_shader_abi::Stage;
        // TEX.LC (mode 4) and TEX.LB.LC (mode 5) R4, Ra, Rb (unpacked, as
        // NAK lays them out): Ra the least level (8.8 fixed point, bits
        // 16-31; an array's layer in bits 0-15), then the coordinates; Rb
        // the bias. A vertex program samples at max(bias or 0, least).
        let tex = |dimension: u128, lod: u128, b: u128| {
            word(&[
                (0, 12, 0xb60),
                (16, 8, 4),
                (24, 8, 0),
                (32, 8, b),
                (40, 14, 0x10),
                (61, 3, dimension),
                (64, 8, 255),
                (72, 4, 1),
                (81, 3, 7),
                (87, 3, lod),
            ])
        };
        let level = |side: u32, value: f32, layers: u32| Image {
            width: side,
            height: side,
            depth: 1,
            layers,
            texels: (0..side * side * layers)
                .map(|n| {
                    [
                        (value + (n / (side * side)) as f32 * 100.0).to_bits(),
                        0,
                        0,
                        0,
                    ]
                })
                .collect(),
        };
        let fixed = |least: f32| ((least * 256.0) as u32) << 16;
        // (dimension, mode, Ra values, bias, expected).
        let cases: [(u128, u128, Vec<u32>, f32, f32); 4] = [
            (
                1,
                4,
                vec![fixed(1.0), 0.5f32.to_bits(), 0.5f32.to_bits()],
                0.0,
                10.0,
            ),
            (
                1,
                5,
                vec![fixed(1.0), 0.5f32.to_bits(), 0.5f32.to_bits()],
                0.25,
                10.0,
            ),
            (
                1,
                5,
                vec![fixed(1.0), 0.5f32.to_bits(), 0.5f32.to_bits()],
                2.0,
                20.0,
            ),
            // 2D array, layer 1 of each level (texel + 100).
            (
                5,
                4,
                vec![fixed(2.0) | 1, 0.5f32.to_bits(), 0.5f32.to_bits()],
                0.0,
                120.0,
            ),
        ];
        for (dimension, mode, a, bias, expected) in cases {
            let mut program: Vec<u128> = a
                .iter()
                .enumerate()
                .map(|(n, &value)| mov(n as u128, value))
                .collect();
            program.push(mov(8, bias.to_bits()));
            program.push(tex(dimension, mode, if mode == 5 { 8 } else { 255 }));
            program.push(EXIT);
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let layout = Layout {
                stage: Stage::Vertex,
                ..Layout::workgroup([1, 1, 1])
            };
            let (translated, registers, _) = translate_with_registers(&code, &layout).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let binding = translated
                .descriptors
                .iter()
                .find(|d| d.cbuf_offset == 0x40)
                .unwrap()
                .binding;
            let layers = if dimension == 5 { 2 } else { 1 };
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([((0, binding), level(4, 0.0, layers))]),
                mips: HashMap::from([(
                    (0, binding),
                    vec![level(2, 10.0, layers), level(1, 20.0, layers)],
                )]),
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let got = f32::from_bits(report.invocations[0][&registers[&4]][0] as u32);
            assert_eq!(
                got, expected,
                "dimension {dimension} mode {mode} bias {bias}"
            );
        }
        // A fragment program samples implicitly with a MinLod operand.
        let program = [
            mov(0, fixed(1.0)),
            mov(1, 0.5f32.to_bits()),
            mov(2, 0.5f32.to_bits()),
            tex(1, 4, 255),
            EXIT,
        ];
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let layout = Layout {
            stage: Stage::Fragment,
            header: Some(Header {
                stage: Stage::Fragment,
                imap: [Interpolation::Unused; 128],
                targets: 0,
                writes_depth: false,
                writes_sample_mask: false,
                local_bytes: Some(0),
                outputs: [0; 5],
                outputs_beyond: false,
            }),
            ..Layout::workgroup([1, 1, 1])
        };
        let translated = crate::compute::translate(&code, &layout).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
    }

    #[test]
    fn each_binding_samples_by_its_own_sampler_state() {
        // TEX.LL R4 / R8 / R12, R0 (x, y), R2 (level 0) through handles
        // c[0x0][0x40], 0x44 and 0x48, each a binding of the same 2 x 2
        // texture (texel (x, y) = x + 2y). 0x40: bilinear, repeated; 0x44:
        // nearest, clamped to a border of 7.0; 0x48 has no state of its
        // own: `Inputs::sampler`, nearest, mirrored.
        let tex = |d: u128, handle: u128| {
            word(&[
                (0, 12, 0xb60),
                (16, 8, d),
                (24, 8, 0),
                (32, 8, 2),
                (40, 14, handle),
                (61, 3, 1),
                (64, 8, 255),
                (72, 4, 1),
                (81, 3, 7),
                (87, 3, 3),
            ])
        };
        let image = Image {
            width: 2,
            height: 2,
            depth: 1,
            layers: 1,
            texels: [0.0f32, 1.0, 2.0, 3.0]
                .iter()
                .map(|&v| [v.to_bits(), 0, 0, 0])
                .collect(),
        };
        let sample = |x: f32, y: f32| {
            let program = [
                mov(0, x.to_bits()),
                mov(1, y.to_bits()),
                mov(2, 0),
                tex(4, 0x10),
                tex(8, 0x11),
                tex(12, 0x12),
                EXIT,
            ];
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            let binding = |offset: u32| {
                translated
                    .descriptors
                    .iter()
                    .find(|d| d.cbuf_offset == offset)
                    .unwrap()
                    .binding
            };
            let (a, b, c) = (binding(0x40), binding(0x44), binding(0x48));
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: [a, b, c].map(|n| ((0, n), image.clone())).into(),
                samplers: HashMap::from([
                    ((0, a), Sampler::default().linear().repeat()),
                    (
                        (0, b),
                        Sampler {
                            address: [Address::ClampToBorder; 3],
                            border: [7.0f32.to_bits(), 0, 0, 0],
                            ..Sampler::default()
                        },
                    ),
                ]),
                sampler: Sampler {
                    address: [Address::MirroredRepeat; 3],
                    ..Sampler::default()
                },
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            [4u8, 8, 12].map(|n| f32::from_bits(report.invocations[0][&registers[&n]][0] as u32))
        };
        // The left edge: bilinear and repeated blends texels 0 and 1 (0.5);
        // nearest reads texel 0 in both others.
        assert_eq!(sample(0.0, 0.25), [0.5, 0.0, 0.0]);
        // Past the right edge (u 2.5, texel 2): repeated, texel 0 (its
        // weight is all on it); the border; mirrored, texel 1.
        assert_eq!(sample(1.25, 0.25), [0.0, 7.0, 1.0]);
        // Inside: bilinear at the centre is the mean, nearest texel 3.
        assert_eq!(sample(0.5, 0.5), [1.5, 3.0, 3.0]);
    }

    #[test]
    fn samplers_filter_bilinearly_and_between_levels() {
        // TEX.LL R4, R0 (x, y), R2 (level): component 0.
        let tex = word(&[
            (0, 12, 0xb60),
            (16, 8, 4),
            (24, 8, 0),
            (32, 8, 2),
            (40, 14, 0x10),
            (61, 3, 1),
            (64, 8, 255),
            (72, 4, 1),
            (81, 3, 7),
            (87, 3, 3),
        ]);
        // Level 0: 2 x 2, texel (x, y) = x + 2y; level 1: 10.
        let float_texels =
            |values: &[f32]| values.iter().map(|&v| [v.to_bits(), 0, 0, 0]).collect();
        let base = Image {
            width: 2,
            height: 2,
            depth: 1,
            layers: 1,
            texels: float_texels(&[0.0, 1.0, 2.0, 3.0]),
        };
        let one = Image {
            width: 1,
            height: 1,
            depth: 1,
            layers: 1,
            texels: float_texels(&[10.0]),
        };
        let sample = |x: f32, y: f32, level: f32, sampler: Sampler| {
            let program = [
                mov(0, x.to_bits()),
                mov(1, y.to_bits()),
                mov(2, level.to_bits()),
                tex,
                EXIT,
            ];
            let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            let binding = translated
                .descriptors
                .iter()
                .find(|d| d.cbuf_offset == 0x40)
                .unwrap()
                .binding;
            let report = Machine::new(&translated.spirv).simulate(&Inputs {
                workgroup_count: [1, 1, 1],
                images: HashMap::from([((0, binding), base.clone())]),
                mips: HashMap::from([((0, binding), vec![one.clone()])]),
                sampler,
                ..Inputs::default()
            });
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            f32::from_bits(report.invocations[0][&registers[&4]][0] as u32)
        };
        let linear = Sampler::default().linear();
        // Nearest, then bilinear at the centre (the four texels' mean) and
        // at texel (0, 0)'s centre.
        assert_eq!(sample(0.5, 0.5, 0.0, Sampler::default()), 3.0);
        assert_eq!(sample(0.5, 0.5, 0.0, linear), 1.5);
        assert_eq!(sample(0.25, 0.25, 0.0, linear), 0.0);
        // At the left edge: clamped, x blends texel 0 with itself; repeated,
        // with texel 1.
        assert_eq!(sample(0.0, 0.25, 0.0, linear), 0.0);
        let repeat = Sampler {
            address: [Address::Repeat; 3],
            ..linear
        };
        assert_eq!(sample(0.0, 0.25, 0.0, repeat), 0.5);
        // The mag filter at λ 0, the min filter above it (level 0 either
        // way below λ 0.5).
        let mag_only = Sampler {
            mag_linear: true,
            ..Sampler::default()
        };
        let min_only = Sampler {
            min_linear: true,
            ..Sampler::default()
        };
        assert_eq!(sample(0.5, 0.5, 0.0, mag_only), 1.5);
        assert_eq!(sample(0.5, 0.5, 0.25, mag_only), 3.0);
        assert_eq!(sample(0.5, 0.5, 0.0, min_only), 3.0);
        assert_eq!(sample(0.5, 0.5, 0.25, min_only), 1.5);
        // The sampler's bias moves λ (Lod 0 + 1: level 1; Lod 1 - 1: level
        // 0), then its clamps hold it (min 1: level 1; max 0: level 0, and
        // magnified).
        let biased = |lod_bias: f32| Sampler {
            lod_bias,
            ..Sampler::default()
        };
        assert_eq!(sample(0.5, 0.5, 0.0, biased(1.0)), 10.0);
        assert_eq!(sample(0.5, 0.5, 1.0, biased(-1.0)), 3.0);
        let at_least_one = Sampler {
            min_lod: 1.0,
            ..Sampler::default()
        };
        assert_eq!(sample(0.5, 0.5, 0.0, at_least_one), 10.0);
        let at_most_zero = Sampler {
            max_lod: 0.0,
            ..mag_only
        };
        assert_eq!(sample(0.5, 0.5, 1.0, at_most_zero), 1.5);
        // Trilinear at level 0.5: halfway between 1.5 and 10.
        let trilinear = Sampler {
            mip_linear: true,
            ..linear
        };
        assert_eq!(sample(0.5, 0.5, 0.5, trilinear), 5.75);
        // Nearest mips at 0.5 round up to level 1.
        assert_eq!(sample(0.5, 0.5, 0.5, linear), 10.0);
    }

    #[test]
    fn half_adds_flush_subnormals_with_ftz() {
        // HADD2(.FTZ) R2, R0, R1: R0 = a subnormal and a normal half, R1 = 0.
        let add = |ftz: u128| {
            word(&[
                (0, 12, 0x230),
                (16, 8, 2),
                (24, 8, 0),
                (32, 8, 1),
                (80, 1, ftz),
            ])
        };
        let input = 0x3c00_8001u32;
        let (registers, _) = run(&[input, 0], &[add(0)]);
        assert_eq!(registers[&2], input);
        // The subnormal flushes to -0, and -0 + +0 is +0.
        let (registers, _) = run(&[input, 0], &[add(1)]);
        assert_eq!(registers[&2], 0x3c00_0000);
    }

    #[test]
    fn fixed_bank_loads_keep_signed_subwords_and_cross_vector_pairs() {
        let load = |opcode, dest, base, offset, size| {
            word(&[
                (0, 12, opcode),
                (16, 8, dest),
                (24, 8, base),
                (38, 16, offset),
                (54, 5, 4),
                (73, 3, size),
            ])
        };
        let raw = [
            load(0xb82, 2, 255, 12, 5),
            load(0xb82, 4, 255, 15, 1),
            load(0xabb, 6, 63, 18, 3),
            word(&[(0, 12, 0xc02), (16, 8, 6), (32, 6, 6), (72, 4, 15)]),
            load(0xb82, 8, 255, 0xfffc, 5),
            EXIT,
        ];
        let code: Vec<_> = raw.into_iter().map(decode).collect();
        let (translated, regs, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        assert_eq!(translated.cbuf_used_sizes[4], 20);
        let binding = translated.descriptors[0].binding;
        let mut bytes = vec![0u8; 32];
        bytes[12..16].copy_from_slice(&0x8123_4567u32.to_le_bytes());
        bytes[16..20].copy_from_slice(&0xabcd_0123u32.to_le_bytes());
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            uniforms: [((0, binding), bytes)].into(),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let read = |reg| report.invocations[0][&regs[&reg]][0] as u32;
        assert_eq!(
            [2, 3, 4, 6, 8, 9].map(read),
            [0x8123_4567, 0xabcd_0123, 0xffff_ff81, 0xffff_abcd, 0, 0]
        );
    }

    #[test]
    fn indexed_constant_loads_add_signed_byte_displacements() {
        let load = |opcode, dest, base, offset: i16, size| {
            word(&[
                (0, 12, opcode),
                (16, 8, dest),
                (24, 8, base),
                (38, 16, u128::from(offset as u16)),
                (54, 5, 4),
                (73, 3, size),
            ])
        };
        let raw = [
            mov(0, 0x801e),
            load(0xb82, 1, 0, -30, 2),      // LDC.U16 at 0x8000
            load(0xb82, 2, 0, 1, 0),        // LDC.U8 at 0x801f
            load(0xb82, 3, 0, i16::MIN, 2), // LDC.U16 at 0x1e
            load(0xb82, 5, 255, -4, 4),     // RZ - 4 is outside the bank
            word(&[(0, 12, 0x3c2), (16, 6, 4), (24, 8, 0)]), // R2UR UR4, R0
            load(0xabb, 6, 4, -30, 4),      // indexed ULDC
            word(&[(0, 12, 0xc02), (16, 8, 6), (32, 6, 6), (72, 4, 15)]),
            word(&[
                (0, 12, 0xab9),
                (16, 6, 7),
                (38, 16, 0xfffc),
                (54, 5, 4),
                (73, 3, 4),
            ]),
            word(&[(0, 12, 0xc02), (16, 8, 7), (32, 6, 7), (72, 4, 15)]),
            EXIT,
        ];
        let code: Vec<_> = raw.into_iter().map(decode).collect();
        let (translated, regs, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        let binding = translated
            .descriptors
            .iter()
            .find(|d| d.index == 4)
            .unwrap()
            .binding;
        let mut bytes = vec![0u8; 0x10000];
        bytes[0x8000..0x8004].copy_from_slice(&0x1122_abcfu32.to_le_bytes());
        bytes[0x801f] = 0x31;
        bytes[0x1e..0x20].copy_from_slice(&0xa234u16.to_le_bytes());
        bytes[0xfffc..].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            uniforms: [((0, binding), bytes)].into(),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let read = |reg| report.invocations[0][&regs[&reg]][0] as u32;
        assert_eq!(
            [read(1), read(2), read(3), read(5), read(6), read(7)],
            [0xabcf, 0x31, 0xa234, 0, 0x1122_abcf, 0xdead_beef]
        );
    }

    #[test]
    fn the_uniform_words_read_are_reported() {
        // MOV R0, c[0x3][0x10]
        let read = word(&[
            (0, 12, 0xa02),
            (16, 8, 0),
            (38, 16, 0x10),
            (54, 5, 3),
            (72, 4, 0xf),
        ]);
        let code: Vec<_> = [read, EXIT].iter().map(|&raw| decode(raw)).collect();
        let translated = crate::compute::translate(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        let bank = translated.descriptors.iter().find(|d| d.kind == 0).unwrap();
        assert_eq!(bank.index, 3);
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            ..Inputs::default()
        });
        assert!(report.uniform_reads.contains(&(0, bank.binding, 0x10)));
    }

    #[test]
    fn lane_masks_match_the_hardware_s_numbering() {
        // S2R R1, SR_EQMASK .. R5, SR_GEMASK (0x38-0x3c)
        let masks: Vec<u128> = (0..5u128)
            .map(|n| word(&[(0, 12, 0x919), (16, 8, 1 + n), (72, 8, 0x38 + n)]))
            .collect();
        let (registers, _, problems) = run_group(32, &[], &masks);
        assert!(problems.is_empty(), "{problems:?}");
        let lane = 5;
        let r = &registers[lane];
        assert_eq!(r[&1], 1 << lane, "eq");
        assert_eq!(r[&2], (1 << lane) - 1, "lt");
        assert_eq!(r[&3], (1 << (lane + 1)) - 1, "le");
        assert_eq!(r[&4], !((1u32 << (lane + 1)) - 1), "gt");
        assert_eq!(r[&5], !((1u32 << lane) - 1), "ge");
    }

    #[test]
    fn loads_relative_to_a_uniform_base_reuse_the_last_page_s_lookup_exactly() {
        use echora_shader_abi::{PAGE_SHIFT, PUSH_PAGE_TABLE_OFFSET};
        // Loads through UR4 first fill the cache, hit, then change pages.
        // Repeat a zero table entry and an out-of-range page. Return
        // to a mapped page after each pair to check cache replacement.
        let base = 0x10u32 << PAGE_SHIFT;
        let offsets = [
            0x0u32, 0x8, 0x1004, 0x10, 0x2000, 0x2004, 0x14, 0x3000, 0x3004, 0x18,
        ];
        let r2ur = word(&[(0, 12, 0x3c2), (16, 8, 4), (24, 8, 10)]);
        let mut program = vec![mov(10, base), r2ur];
        for (n, &offset) in offsets.iter().enumerate() {
            program.push(mov(0, offset));
            program.push(word(&[
                (0, 12, 0x981),
                (16, 8, 12 + n as u128),
                (24, 8, 0),
                (32, 6, 4),
                (73, 3, 4),
                (91, 1, 1),
            ]));
        }
        program.push(EXIT);
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        let table = 0x2000_0000u64;
        let device = [0x3000_0000u64, 0x3000_1000];
        let mut push = vec![0u8; 128];
        let at = PUSH_PAGE_TABLE_OFFSET as usize;
        push[at..at + 8].copy_from_slice(&table.to_le_bytes());
        push[at + 8..at + 12].copy_from_slice(&0x10u32.to_le_bytes());
        push[at + 12..at + 16].copy_from_slice(&3u32.to_le_bytes());
        let entries: Vec<u8> = [device[0], device[1], 0]
            .iter()
            .flat_map(|e| e.to_le_bytes())
            .collect();
        // Device word at byte b of page p: 0x1000 p + b.
        let page = |p: u64| -> Vec<u8> {
            (0..0x400u32)
                .flat_map(|w| (0x1000 * p as u32 + 4 * w).to_le_bytes())
                .collect()
        };
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            push,
            memory: BTreeMap::from([(table, entries), (device[0], page(0)), (device[1], page(1))]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let expected = [0x0u32, 0x8, 0x1004, 0x10, 0, 0, 0x14, 0, 0, 0x18];
        for (n, &value) in expected.iter().enumerate() {
            let got = report.invocations[0][&registers[&(12 + n as u8)]][0] as u32;
            assert_eq!(got, value, "load {n} at offset {:#x}", offsets[n]);
        }
        assert_eq!(
            report.unmapped_pages,
            BTreeMap::from([(0x12, 1), (0x13, 2)])
        );
        // Six table reads and six mapped data reads.
        assert_eq!(report.physical_reads, 12);
    }

    #[test]
    fn global_alignment_guards_the_last_guest_page_even_on_cache_hits() {
        use echora_shader_abi::PUSH_PAGE_TABLE_OFFSET;

        // Map one guest page. The following device bytes belong to
        // another allocation and must never be read or overwritten.
        let (table, page) = (0x2000_0000u64, 0x3000_0000u64);
        let mut push = vec![0u8; 128];
        let at = PUSH_PAGE_TABLE_OFFSET as usize;
        push[at..at + 8].copy_from_slice(&table.to_le_bytes());
        push[at + 8..at + 12].copy_from_slice(&0x10u32.to_le_bytes());
        push[at + 12..at + 16].copy_from_slice(&1u32.to_le_bytes());
        let mut bytes = vec![0x55; 4096 + 16];
        bytes[4096..].fill(0xaa);
        let inputs = Inputs {
            workgroup_count: [1, 1, 1],
            push,
            memory: BTreeMap::from([(table, page.to_le_bytes().to_vec()), (page, bytes)]),
            ..Inputs::default()
        };

        for (size, width) in [(6, 16), (5, 8), (4, 4), (2, 2)] {
            let load = |dst, offset| {
                word(&[
                    (0, 12, 0x381),
                    (16, 8, dst),
                    (24, 8, 4),
                    (40, 24, offset),
                    (72, 1, 1),
                    (73, 3, size),
                ])
            };
            let store = |offset| {
                word(&[
                    (0, 12, 0x386),
                    (24, 8, 4),
                    (32, 8, 8),
                    (40, 24, offset),
                    (72, 1, 1),
                    (73, 3, size),
                ])
            };
            let last = 4096 - width;
            let bad = 4096 - width / 2;
            let program = [
                mov(4, 0x10000),
                mov(5, 0),
                mov(8, 1),
                mov(9, 2),
                mov(10, 3),
                mov(11, 4),
                // A separate base used only once exercises an uncached atomic.
                mov(6, 0x10ffe),
                mov(7, 0),
                word(&[
                    (0, 12, 0x3a8),
                    (16, 8, 20),
                    (24, 8, 6),
                    (32, 8, 8),
                    (72, 1, 1),
                ]),
                load(12, last),
                load(16, bad),
                store(bad),
                store(0),
                EXIT,
            ];
            let code: Vec<_> = program.into_iter().map(decode).collect();
            let (translated, registers, _) =
                translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            let report = Machine::new(&translated.spirv).simulate(&inputs);
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            let reg = |r| report.invocations[0][&registers[&r]][0] as u32;
            assert_eq!(reg(20), 0, "misaligned atomic");
            for lane in 0..width.div_ceil(4) as u8 {
                assert_eq!(reg(12 + lane), if width == 2 { 0x5555 } else { 0x55555555 });
                assert_eq!(reg(16 + lane), 0, "width {width}, word {lane}");
            }
            let mut expected = inputs.memory[&page].clone();
            let values: Vec<_> = (1..=4u32).flat_map(u32::to_le_bytes).collect();
            expected[..width as usize].copy_from_slice(&values[..width as usize]);
            assert!(report.memory[&page] == expected, "store width {width}");

            // The same loads and stores now see an unmapped page. In
            // particular the aligned store at offset zero hits cached zero.
            let mut unmapped = inputs.clone();
            unmapped.memory.insert(table, vec![0; 8]);
            let report = Machine::new(&translated.spirv).simulate(&unmapped);
            assert!(report.problems.is_empty(), "{:?}", report.problems);
            assert_eq!(report.memory, unmapped.memory);
            assert_eq!(report.physical_reads, 1);
            for lane in 0..width.div_ceil(4) as u8 {
                assert_eq!(report.invocations[0][&registers[&(12 + lane)]][0], 0);
            }
        }
    }

    #[test]
    fn loads_relative_to_a_register_base_reuse_the_last_page_s_lookup_exactly() {
        use echora_shader_abi::{PAGE_SHIFT, PUSH_PAGE_TABLE_OFFSET};
        // MOV R4, base (0x10 pages up); MOV R5, 0; then LDG.E.64-address
        // R(12 + n), [R4.64 + offset]: pages 0x10, 0x10, 0x11, 0x10 again,
        // 0x12 (unmapped: zero), 0x10. Each word is the device word at its
        // page's base plus the offset within it, whether the lookup was
        // reused or made.
        let base = 0x10u32 << PAGE_SHIFT;
        let offsets = [0x0u32, 0x8, 0x1004, 0x10, 0x2000, 0x14];
        let mut program = vec![mov(4, base), mov(5, 0)];
        for (n, &offset) in offsets.iter().enumerate() {
            program.push(word(&[
                (0, 12, 0x381),
                (16, 8, 12 + n as u128),
                (24, 8, 4),
                (40, 24, u128::from(offset)),
                (72, 1, 1),
                (73, 3, 4),
            ]));
        }
        program.push(EXIT);
        let code: Vec<_> = program.iter().map(|&raw| decode(raw)).collect();
        let (translated, registers, _) =
            translate_with_registers(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
        // The cache's "no page yet" (u64::MAX) is in the module: the loads
        // went through it.
        assert!(
            translated
                .spirv
                .windows(2)
                .any(|pair| pair == [u32::MAX, u32::MAX])
        );
        let table = 0x2000_0000u64;
        let device = [0x3000_0000u64, 0x3000_1000];
        let mut push = vec![0u8; 128];
        let at = PUSH_PAGE_TABLE_OFFSET as usize;
        push[at..at + 8].copy_from_slice(&table.to_le_bytes());
        push[at + 8..at + 12].copy_from_slice(&0x10u32.to_le_bytes());
        push[at + 12..at + 16].copy_from_slice(&3u32.to_le_bytes());
        let entries: Vec<u8> = [device[0], device[1], 0]
            .iter()
            .flat_map(|e| e.to_le_bytes())
            .collect();
        let page = |p: u64| -> Vec<u8> {
            (0..0x400u32)
                .flat_map(|w| (0x1000 * p as u32 + 4 * w).to_le_bytes())
                .collect()
        };
        let report = Machine::new(&translated.spirv).simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            push,
            memory: BTreeMap::from([(table, entries), (device[0], page(0)), (device[1], page(1))]),
            ..Inputs::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        let expected = [0x0u32, 0x8, 0x1004, 0x10, 0, 0x14];
        for (n, &value) in expected.iter().enumerate() {
            let got = report.invocations[0][&registers[&(12 + n as u8)]][0] as u32;
            assert_eq!(got, value, "load {n} at offset {:#x}", offsets[n]);
        }
        assert_eq!(report.unmapped_pages, BTreeMap::from([(0x12, 1)]));
    }

    #[test]
    fn the_page_cache_is_kept_only_for_bases_used_again_in_their_block() {
        // LDG.E R12, [R4.64]: once in a straight block (no cache), and in a
        // block that loops to itself (cached: its next pass hits).
        let load = word(&[
            (0, 12, 0x381),
            (16, 8, 12),
            (24, 8, 4),
            (72, 1, 1),
            (73, 3, 4),
        ]);
        let caches = |words: &[u128]| {
            let code: Vec<_> = words.iter().map(|&raw| decode(raw)).collect();
            let translated =
                crate::compute::translate(&code, &Layout::workgroup([1, 1, 1])).unwrap();
            assert_eq!(crate::spirv::tests::validate(&translated.spirv), None);
            // The cache's "no page yet" (u64::MAX).
            translated
                .spirv
                .windows(2)
                .any(|pair| pair == [u32::MAX, u32::MAX])
        };
        assert!(!caches(&[mov(4, 0x10000), mov(5, 0), load, EXIT]));
        // 0-3: MOVs (R0 = 0, R1 = 3, R4/R5 the address); 4: LDG; 5: IADD3
        // R0, R0, 1; 6: ISETP.LT P0, R0, R1; 7: @P0 BRA 4.
        assert!(caches(&[
            mov(0, 0),
            mov(1, 3),
            mov(4, 0x10000),
            mov(5, 0),
            load,
            add(0, 0, 1),
            less(0, 0, 1),
            bra(7, 4, 0),
            EXIT,
        ]));
    }

    #[test]
    fn accesses_to_pages_the_table_does_not_map_are_counted() {
        use echora_shader_abi::{PAGE_SHIFT, PUSH_PAGE_TABLE_OFFSET};
        // MOV R4, 0x10000; MOV R5, 0; LDG.E R2, [R4.64]
        let load = word(&[
            (0, 12, 0x381),
            (16, 8, 2),
            (24, 8, 4),
            (72, 1, 1),
            (73, 3, 4),
        ]);
        let code: Vec<_> = [mov(4, 0x10000), mov(5, 0), load, EXIT]
            .iter()
            .map(|&raw| decode(raw))
            .collect();
        let translated = crate::compute::translate(&code, &Layout::workgroup([1, 1, 1])).unwrap();
        let machine = Machine::new(&translated.spirv);
        let table = 0x2000_0000u64;
        let push = |first: u32, count: u32| {
            let mut push = vec![0u8; 128];
            let at = PUSH_PAGE_TABLE_OFFSET as usize;
            push[at..at + 8].copy_from_slice(&table.to_le_bytes());
            push[at + 8..at + 12].copy_from_slice(&first.to_le_bytes());
            push[at + 12..at + 16].copy_from_slice(&count.to_le_bytes());
            push
        };
        let page = 0x10000u64 >> PAGE_SHIFT;
        // Outside the table (it covers the page after).
        let report = machine.simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            push: push(page as u32 + 1, 1),
            memory: BTreeMap::from([(table, vec![0; 8])]),
            ..Inputs::default()
        });
        assert_eq!(report.unmapped_pages, BTreeMap::from([(page, 1)]));
        // In the table with a zero entry.
        let report = machine.simulate(&Inputs {
            workgroup_count: [1, 1, 1],
            push: push(page as u32, 1),
            memory: BTreeMap::from([(table, vec![0; 8])]),
            ..Inputs::default()
        });
        assert_eq!(report.unmapped_pages, BTreeMap::from([(page, 1)]));
    }
}
