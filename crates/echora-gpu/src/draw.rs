//! Draws: linked shader objects for a vertex/fragment pair and the dynamic
//! state, buffers and descriptors one draw needs.
//!
//! Everything a draw reads is copied into a host-visible ring at record time,
//! so the guest may change its memory before the work is submitted.

use std::sync::Arc;

use ash::vk;

use crate::renderer::{Renderer, Scale, descriptor_buffer_range, has_stencil};
use crate::shader::{Descriptor, DescriptorKind, SampleType, Stage, Translated};
use crate::vulkan::stage_flags;

/// A vertex/fragment pair, translated so its bindings share set 0.
pub struct Program {
    pub stages: Vec<Arc<Translated>>,
    pub(crate) layout: vk::DescriptorSetLayout,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) shaders: Vec<vk::ShaderEXT>,
    shader_stages: Vec<vk::ShaderStageFlags>,
    frag_color_components: u32,
    /// With resolution scaling: the stages given the rescaling push
    /// constants, and each texture binding's (stage index, binding) by its
    /// scaling bit (the recompiler numbers texture descriptors in binding
    /// order across the stages).
    pub(crate) push_stages: vk::ShaderStageFlags,
    pub(crate) texture_bits: Vec<(usize, u32)>,
    /// The stages that read the GPU page table (bytes 112..128 of the push
    /// constants, `echora_shader_abi::PageTable`).
    /// Stages that read the ABI push-constant fields (`PUSH_ABI_FIELDS`):
    /// they take the whole block; `push_stages` excludes them.
    pub(crate) abi_stages: vk::ShaderStageFlags,
    writes_page_table: bool,
    /// A stage reads the texture pool: set 1 is the renderer's pool set
    /// (`Renderer::bind_pool`).
    pub(crate) pool: bool,
    /// Dynamic offset positions in the order uniforms occur in stages.
    dynamic_uniforms: Vec<usize>,
    /// Buffer destinations in the same order the draw plans their uploads.
    buffer_bindings: Vec<BufferBinding>,
    /// Each texture binding's (in descriptor order) last guest texture
    /// upload and its resolved descriptor (`TextureMemo`).
    texture_memo: std::sync::Mutex<Vec<Option<TextureMemo>>>,
    /// The descriptor set last written for this program, while the
    /// submission it was allocated for is recorded: a draw with the same
    /// descriptors binds it again.
    last_set: std::sync::Mutex<Option<DynamicSet>>,
}

/// A texture binding's upload, sampler state and the descriptor they
/// resolved to: the same again resolves to it while the renderer's
/// `texture_epoch` is unchanged (an upload's views and samplers live as
/// long as its image, and an image holds one key's texels while its
/// generation is unchanged).
struct TextureMemo {
    epoch: u64,
    upload: TextureRevision,
    sampler: Sampler,
    info: vk::DescriptorImageInfo,
}

/// Vulkan consumes the offsets of a set in increasing binding order.
/// The descriptor walk follows stage order instead. Keep the destination
/// of each uniform in that walk, regardless of the gaps between bindings.
fn uniform_slots(bindings: &[u32]) -> Vec<usize> {
    let mut sorted = bindings.to_vec();
    sorted.sort_unstable();
    bindings
        .iter()
        .map(|binding| {
            sorted
                .binary_search(binding)
                .expect("binding belongs to this set")
        })
        .collect()
}

/// Bytes of the recompiler's rescaling push constants (RescalingLayout:
/// texture bits at 0, image bits at 16, the down factor at 24).
pub(crate) const RESCALING_BYTES: u32 = 32;

/// The rescaling push constants: bit `i` of the texture words set when
/// texture binding `i` samples a scaled target.
pub(crate) fn rescaling_constants(
    scaled_textures: impl Iterator<Item = bool>,
    down_factor: f32,
) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    // The next 16 bytes are reserved for images, the factor and padding.
    for (bit, scaled) in scaled_textures.take(128).enumerate() {
        bytes[bit / 8] |= u8::from(scaled) << (bit % 8);
    }
    bytes[24..28].copy_from_slice(&down_factor.to_le_bytes());
    bytes
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttribute {
    pub location: u32,
    pub stream: u32,
    pub offset: u32,
    pub format: vk::Format,
}

#[derive(Clone, Debug, Default)]
pub struct VertexStream {
    pub stride: u32,
    pub divisor: u32,
    pub data: Vec<u8>,
    /// Guest bytes (address, length) read straight into the ring through
    /// the draw's `read_guest`, instead of copied into `data` first.
    pub guest: Option<(u64, usize)>,
}

impl VertexStream {
    /// Reservation and recording must agree even when only the local copy
    /// is usable. Flushing between uploads would invalidate this draw's set.
    fn guest_source(&self, has_reader: bool) -> Option<(u64, usize)> {
        self.guest.filter(|&(_, length)| has_reader && length != 0)
    }

    fn upload_len(&self, has_reader: bool) -> usize {
        self.guest_source(has_reader)
            .map_or(self.data.len(), |(_, length)| length)
    }

    /// The stream's length in bytes.
    pub fn len(&self) -> usize {
        self.guest.map_or(self.data.len(), |(_, length)| length)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Blend {
    pub enable: bool,
    pub color: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub alpha: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub write_mask: vk::ColorComponentFlags,
}

impl Default for Blend {
    fn default() -> Self {
        Self {
            enable: false,
            color: (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD,
            ),
            alpha: (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::ADD,
            ),
            write_mask: vk::ColorComponentFlags::RGBA,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Fixed {
    pub topology: vk::PrimitiveTopology,
    pub primitive_restart: bool,
    pub cull: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
    pub polygon_mode: vk::PolygonMode,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    /// x, y, width, height, min depth, max depth.
    pub viewport: [f32; 6],
    /// x, y, width, height.
    pub scissor: [i32; 4],
    /// Front and back stencil state; None disables the test.
    pub stencil: Option<[StencilFace; 2]>,
    /// Clip-space Z runs from -1 to 1 (OpenGL style) instead of 0 to 1;
    /// honored when the device has depth clip control.
    pub depth_minus_one_to_one: bool,
    /// Polygon offset: constant (units), clamp and slope factors; None
    /// leaves depth unbiased.
    pub depth_bias: Option<[f32; 3]>,
    /// The depth target is a D24 format held as D32F: polygon offset
    /// units are D24 steps (2^-24) where the device can force that.
    pub depth_bias_d24: bool,
    /// Alpha to coverage (MultisampleState): with one sample a fragment
    /// is kept where its target 0 alpha covers it (leaf and grass cards'
    /// cut-out).
    pub alpha_to_coverage: bool,
    pub logic_op: Option<vk::LogicOp>,
    /// The blend constant (SetBlendColor) the CONSTANT factors read.
    pub blend_constants: [f32; 4],
}

/// The graphics state written to the current Vulkan command buffer.
#[derive(Default)]
pub(crate) struct GraphicsState {
    program: Option<vk::PipelineLayout>,
    raster: Option<RasterState>,
    blends: Vec<Blend>,
    pool_set: Option<vk::DescriptorSet>,
    // These graphics push ranges are independent of compute pushes.
    rescaling: Option<[u8; RESCALING_BYTES as usize]>,
    abi: Option<[u8; echora_shader_abi::PUSH_CONSTANTS_SIZE as usize]>,
    index: Option<((vk::Buffer, u64), vk::IndexType)>,
    // Dynamic vertex input remains set across shader object bindings.
    vertex_input: Option<VertexInput>,
    // Immutable table bytes in this command buffer's upload ring.
    fetch_entries: Vec<echora_shader_abi::VertexAttribute>,
    fetch_address: u64,
    /// At least one draw in this submission may write mapped guest memory.
    pub(crate) guest_writes: bool,
    // Per-draw working space, kept to reuse its allocations.
    scratch: DrawScratch,
}

#[derive(Default)]
struct DrawScratch {
    /// The draw's descriptors by binding.
    writes: Vec<(u32, DescriptorSource)>,
    dynamic_offsets: Vec<u32>,
    vertex_buffers: Vec<vk::Buffer>,
    vertex_offsets: Vec<u64>,
    /// Buffer bindings' sources (`BufferPlan`), emptied between draws.
    plans: Vec<BufferPlan<'static>>,
}

enum BufferBinding {
    Uniform {
        binding: u32,
    },
    Storage {
        stage: usize,
        binding: u32,
        written: bool,
    },
}

/// Where a uniform or storage buffer binding's contents come from, as the
/// draw's maps give them (looked up once per draw).
#[derive(Clone, Copy)]
enum BufferPlan<'a> {
    /// Read by the GPU in place: buffer, offset and length.
    InPlace(vk::Buffer, u64, u64),
    /// Copied into the ring.
    Bytes(&'a [u8]),
    /// Read from guest memory (address, length) into the ring.
    Guest(u64, usize),
}

/// An empty vector of another lifetime's plans, keeping the allocation
/// (collecting a mapped vector of a same-sized type reuses it).
fn relifetime<'b>(mut plans: Vec<BufferPlan<'_>>) -> Vec<BufferPlan<'b>> {
    plans.clear();
    plans
        .into_iter()
        .map(|_| unreachable!("the vector is empty"))
        .collect()
}

impl GraphicsState {
    pub(crate) fn reset(&mut self) {
        self.program = None;
        self.raster = None;
        self.blends.clear();
        self.guest_writes = false;
        self.vertex_input = None;
        self.fetch_entries.clear();
        self.fetch_address = 0;
        self.index = None;
        self.reset_program_bindings();
    }

    fn reset_program_bindings(&mut self) {
        self.pool_set = None;
        self.rescaling = None;
        self.abi = None;
    }
}

#[derive(Default)]
struct VertexInput {
    attributes: Vec<VertexAttribute>,
    streams: Vec<(u32, u32)>,
}

struct DynamicSet {
    /// The submission (`Renderer::flushes`) whose descriptor pool holds it.
    flush: u64,
    set: vk::DescriptorSet,
    bindings: Vec<(u32, DescriptorSource)>,
}

enum DescriptorSource {
    Buffer(vk::DescriptorType, vk::DescriptorBufferInfo),
    Image(vk::DescriptorImageInfo),
    TexelBuffer(vk::BufferView),
}

impl DescriptorSource {
    fn same_as(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Buffer(a_kind, a), Self::Buffer(b_kind, b)) => {
                (a_kind, a.buffer, a.offset, a.range) == (b_kind, b.buffer, b.offset, b.range)
            }
            (Self::Image(a), Self::Image(b)) => {
                (a.sampler, a.image_view, a.image_layout)
                    == (b.sampler, b.image_view, b.image_layout)
            }
            (Self::TexelBuffer(a), Self::TexelBuffer(b)) => a == b,
            _ => false,
        }
    }

    fn write(&self, set: vk::DescriptorSet, binding: u32) -> vk::WriteDescriptorSet<'_> {
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding);
        match self {
            Self::Buffer(kind, info) => write
                .descriptor_type(*kind)
                .buffer_info(std::slice::from_ref(info)),
            Self::Image(info) => write
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(std::slice::from_ref(info)),
            Self::TexelBuffer(view) => write
                .descriptor_type(vk::DescriptorType::UNIFORM_TEXEL_BUFFER)
                .texel_buffer_view(std::slice::from_ref(view)),
        }
    }
}

#[derive(PartialEq, Eq)]
struct RasterState {
    viewport: [u32; 6],
    scissor: [i32; 4],
    topology: vk::PrimitiveTopology,
    primitive_restart: bool,
    cull: vk::CullModeFlags,
    front_face: vk::FrontFace,
    polygon_mode: vk::PolygonMode,
    depth_test: bool,
    depth_write: bool,
    depth_compare: vk::CompareOp,
    stencil: Option<[StencilFace; 2]>,
    depth_minus_one_to_one: bool,
    depth_bias: Option<([u32; 3], bool)>,
    alpha_to_coverage: bool,
    logic_op: Option<vk::LogicOp>,
    blend_constants: [u32; 4],
}

/// One face's stencil test and update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StencilFace {
    pub fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub compare: vk::CompareOp,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

/// What a texture binding samples.
#[derive(Clone, Debug)]
pub enum TextureSource {
    /// The null image in reserved guest texture-pool slot zero.
    Null,
    /// A render target, by its key.
    Target(u64),
    /// Mip levels `base_level`.. (`level_count` of them, 0: the rest) of a
    /// render target, as a texture view selects them.
    TargetView {
        key: u64,
        base_level: u32,
        level_count: u32,
        /// Array layers (or cube faces) `base_layer`.. (`layer_count` of
        /// them, 0: the rest).
        base_layer: u32,
        layer_count: u32,
    },
    /// A guest texture: texels already untiled and decoded to `format`,
    /// cached under `key` while `generation` is unchanged. `levels` gives
    /// each (mip level, layer) region's place in `texels`, level 0 first.
    Upload {
        key: u64,
        generation: u64,
        width: u32,
        height: u32,
        shape: ImageShape,
        format: vk::Format,
        texels: Arc<Vec<u8>>,
        levels: std::sync::Arc<[UploadRegion]>,
    },
}

type UploadIdentity = (u64, u64, u32, u32, ImageShape, vk::Format);

#[derive(Clone, Copy, PartialEq, Eq)]
enum TextureIdentity {
    Null,
    Target(u64),
    TargetView {
        key: u64,
        base_level: u32,
        level_count: u32,
        base_layer: u32,
        layer_count: u32,
    },
    Upload(UploadIdentity),
}

/// Cache the subresource layout alongside the image revision. Reading a
/// binding borrows the layout; only a newly cached binding increments its Arc.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureRevision<L = Arc<[UploadRegion]>> {
    image: TextureIdentity,
    levels: Option<L>,
}

impl TextureRevision<&Arc<[UploadRegion]>> {
    pub(crate) fn retained(self) -> TextureRevision {
        TextureRevision {
            image: self.image,
            levels: self.levels.cloned(),
        }
    }
}

impl TextureRevision {
    pub(crate) fn matches(&self, revision: TextureRevision<&Arc<[UploadRegion]>>) -> bool {
        self.image == revision.image && self.levels.as_ref() == revision.levels
    }
}

impl TextureSource {
    /// The image revision or subresource a descriptor names, without its
    /// CPU-side upload bytes.
    pub(crate) fn revision(&self) -> TextureRevision<&Arc<[UploadRegion]>> {
        let image = match *self {
            Self::Null => TextureIdentity::Null,
            Self::Target(key) => TextureIdentity::Target(key),
            Self::TargetView {
                key,
                base_level,
                level_count,
                base_layer,
                layer_count,
            } => TextureIdentity::TargetView {
                key,
                base_level,
                level_count,
                base_layer,
                layer_count,
            },
            Self::Upload {
                key,
                generation,
                width,
                height,
                shape,
                format,
                ..
            } => TextureIdentity::Upload((key, generation, width, height, shape, format)),
        };
        let levels = match self {
            Self::Upload { levels, .. } => Some(levels),
            _ => None,
        };
        TextureRevision { image, levels }
    }

    pub(crate) fn upload_revision(&self) -> Option<TextureRevision<&Arc<[UploadRegion]>>> {
        matches!(self, Self::Upload { .. }).then(|| self.revision())
    }

    pub(crate) fn same_as(&self, other: &Self) -> bool {
        self.revision() == other.revision()
    }
}

/// The dimensionality of an image and its layers (or depth).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageShape {
    D1 {
        layers: u32,
    },
    D2 {
        layers: u32,
    },
    D3 {
        depth: u32,
    },
    /// Six layers per cube.
    Cube {
        layers: u32,
    },
}

impl ImageShape {
    pub fn layers(self) -> u32 {
        match self {
            Self::D1 { layers } | Self::D2 { layers } | Self::Cube { layers } => layers.max(1),
            Self::D3 { .. } => 1,
        }
    }

    pub fn depth(self) -> u32 {
        match self {
            Self::D3 { depth } => depth.max(1),
            _ => 1,
        }
    }
}

/// One mip level of one layer of an upload and the byte offset of its
/// texels. Slices of a 3D level follow each other. For combined depth and
/// stencil, the depth plane uses four bytes per texel, followed by a
/// one-byte-per-texel stencil plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UploadRegion {
    pub level: u32,
    pub layer: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Sampler {
    pub min_filter: vk::Filter,
    pub mag_filter: vk::Filter,
    pub mipmap: vk::SamplerMipmapMode,
    /// How filtered texels are combined, including across mip levels.
    pub reduction: vk::SamplerReductionMode,
    /// Sample only level 0 (filters without mipmapping).
    pub base_level_only: bool,
    pub address: [vk::SamplerAddressMode; 3],
    /// Level of detail clamp (minimum, maximum) and bias.
    pub lod: [f32; 3],
    /// Requested anisotropy; 1 disables it. Clamped to the host limit at creation.
    pub max_anisotropy: f32,
    /// Depth comparison (a shadow-map sampler): the reference is compared
    /// with the texel by this function, giving 0 or 1.
    pub compare: Option<vk::CompareOp>,
    /// RGBA border words, interpreted according to the sampled numeric type.
    pub border: [u32; 4],
    /// Channel sources (a texture view's swizzle); not part of the
    /// Vulkan sampler.
    pub components: vk::ComponentMapping,
    /// A texture view's format, when it differs from the texture's (its
    /// sRGB twin); not part of the Vulkan sampler.
    pub format: Option<vk::Format>,
    /// A texture view's mip levels (base, count; zero count means the
    /// remaining levels) of an upload; not part of the Vulkan sampler.
    pub view_levels: Option<(u32, u32)>,
    /// An upload's view of array layers (base, count; zero means the rest).
    pub view_layers: Option<(u32, u32)>,
}

impl PartialEq for Sampler {
    fn eq(&self, other: &Self) -> bool {
        let components =
            |mapping: vk::ComponentMapping| [mapping.r, mapping.g, mapping.b, mapping.a];
        (
            self.min_filter,
            self.mag_filter,
            self.mipmap,
            self.base_level_only,
            self.address,
            self.lod.map(f32::to_bits),
            self.max_anisotropy.to_bits(),
            self.compare,
            self.border,
            components(self.components),
            self.format,
            self.view_levels,
        ) == (
            other.min_filter,
            other.mag_filter,
            other.mipmap,
            other.base_level_only,
            other.address,
            other.lod.map(f32::to_bits),
            other.max_anisotropy.to_bits(),
            other.compare,
            other.border,
            components(other.components),
            other.format,
            other.view_levels,
        ) && self.view_layers == other.view_layers
            && self.reduction == other.reduction
    }
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            min_filter: vk::Filter::LINEAR,
            mag_filter: vk::Filter::LINEAR,
            mipmap: vk::SamplerMipmapMode::NEAREST,
            reduction: vk::SamplerReductionMode::WEIGHTED_AVERAGE,
            base_level_only: true,
            address: [vk::SamplerAddressMode::CLAMP_TO_EDGE; 3],
            lod: [0.0, vk::LOD_CLAMP_NONE, 0.0],
            max_anisotropy: 1.0,
            compare: None,
            border: [0; 4],
            components: vk::ComponentMapping::default(),
            format: None,
            view_levels: None,
            view_layers: None,
        }
    }
}

pub enum Indices {
    None,
    U16(Vec<u8>),
    U32(Vec<u8>),
    /// Unmodified indices uploaded directly from guest memory.
    Guest {
        address: u64,
        bytes: u64,
        kind: vk::IndexType,
    },
    /// Unmodified indices the GPU wrote, read where they are (a buffer
    /// over shared guest memory): ordered after the writing work by its
    /// barrier, so the draw does not wait for that work to finish.
    Shared {
        buffer: vk::Buffer,
        offset: u64,
        /// Validated length of the shared span beginning at offset.
        bytes: u64,
        kind: vk::IndexType,
    },
}

/// Validated bytes used by a nonempty draw. Uploaded slices begin at
/// the first selected index. The binding uses the resulting buffer offset.
enum IndexPlan<'a> {
    None,
    Upload(&'a [u8], vk::IndexType),
    Guest(u64, u64, vk::IndexType),
    Shared(vk::Buffer, u64, vk::IndexType),
}

/// Split a validated, aligned byte offset into the Vulkan binding
/// offset and firstIndex. Use a common base for slices of the same
/// buffer when the entire index range fits in 32-bit element offsets.
fn index_binding(offset: u64, kind: vk::IndexType, count: u32) -> (u64, u32) {
    let first = match kind {
        vk::IndexType::UINT8_KHR => offset,
        vk::IndexType::UINT16 => offset / 2,
        vk::IndexType::UINT32 => offset / 4,
        _ => unreachable!("validated by Indices::plan"),
    };
    if first <= u64::from(u32::MAX - count) {
        (0, first as u32)
    } else {
        (offset, 0)
    }
}

impl Indices {
    fn plan(&self, first: u32, count: u32, uint8: bool) -> Result<IndexPlan<'_>, String> {
        let (kind, available) = match self {
            Self::None => return Ok(IndexPlan::None),
            Self::U16(data) => (vk::IndexType::UINT16, data.len() as u64),
            Self::U32(data) => (vk::IndexType::UINT32, data.len() as u64),
            Self::Guest { bytes, kind, .. } | Self::Shared { bytes, kind, .. } => (*kind, *bytes),
        };
        let width = match kind {
            vk::IndexType::UINT8_KHR if uint8 => 1,
            vk::IndexType::UINT16 => 2,
            vk::IndexType::UINT32 => 4,
            _ => return Err("unsupported draw index type".into()),
        };
        let start = u64::from(first) * width;
        let len = u64::from(count) * width;
        let end = start + len;
        if end > available {
            return Err(format!(
                "draw needs index bytes {start}..{end} in {available} bytes"
            ));
        }
        match self {
            Self::None => unreachable!(),
            Self::U16(data) | Self::U32(data) => {
                Ok(IndexPlan::Upload(&data[start as usize..end as usize], kind))
            }
            Self::Guest { address, .. } => {
                address
                    .checked_add(end)
                    .ok_or("guest index range overflows")?;
                Ok(IndexPlan::Guest(address + start, len, kind))
            }
            Self::Shared { buffer, offset, .. } => {
                if *buffer == vk::Buffer::null()
                    || !offset.is_multiple_of(width)
                    || offset.checked_add(end).is_none()
                {
                    return Err("invalid shared index range".into());
                }
                Ok(IndexPlan::Shared(*buffer, offset + start, kind))
            }
        }
    }
}

pub struct Draw<'a> {
    pub program: &'a Program,
    pub colors: &'a [u64],
    /// The mip level each color target renders into.
    pub color_levels: &'a [u32],
    /// The array layer (or cube face) each color target renders into.
    pub color_layers: &'a [u32],
    /// The format each color target is rendered as, when its view names
    /// one (the target's sRGB or UNORM twin: an sRGB view encodes what is
    /// written).
    pub color_formats: &'a [Option<vk::Format>],
    pub depth: Option<u64>,
    /// The mip level and array layer the depth target renders into.
    pub depth_level: u32,
    pub depth_layer: u32,
    pub attributes: Vec<VertexAttribute>,
    pub streams: Vec<VertexStream>,
    pub indices: Indices,
    pub count: u32,
    pub first: u32,
    pub base_vertex: i32,
    pub instances: u32,
    pub first_instance: u32,
    /// Bytes for each uniform buffer binding, by (stage index in the
    /// program, binding).
    pub uniforms: &'a crate::FastMap<(usize, u32), Vec<u8>>,
    /// Uniform buffer bindings read from guest memory (address, length)
    /// straight into the upload ring as the draw is recorded, through
    /// `read_guest`, instead of copied into `uniforms` first.
    pub guest_uniforms: &'a crate::FastMap<(usize, u32), (u64, usize)>,
    /// Reads guest memory for `guest_uniforms` and guest vertex streams.
    pub read_guest: Option<&'a dyn Fn(u64, &mut [u8]) -> Result<(), String>>,
    /// Texture bindings by (stage index, binding).
    pub textures: &'a crate::FastMap<(usize, u32), (TextureSource, Sampler)>,
    /// Storage buffer contents by (stage index, binding). What a stage
    /// writes into them comes back (`Renderer::draw`).
    pub storage: &'a crate::FastMap<(usize, u32), Vec<u8>>,
    /// Storage buffers shared with the GPU in place instead (see
    /// `Renderer::import_file`): buffer, offset and length.
    pub storage_in_place: &'a crate::FastMap<(usize, u32), (vk::Buffer, u64, u64)>,
    /// GPU-written guest uniforms as (buffer, offset, length). Whole vectors
    /// bind directly at `uniform_offset_alignment`. For a partial final vector
    /// the buffer must support TRANSFER_SRC and the range must cover whole
    /// words. The GPU copies only those words into a padded ring allocation.
    pub uniforms_in_place: &'a crate::FastMap<(usize, u32), (vk::Buffer, u64, u64)>,
    pub fixed: Fixed,
    pub blends: &'a [Blend],
    /// A task/mesh pipeline's workgroups (the program's first stages are
    /// task and mesh): drawn with vkCmdDrawMeshTasks*EXT, with no vertex
    /// input.
    pub mesh: Option<MeshGroups>,
    /// The GPU page table, for stages that read it.
    pub page_table: echora_shader_abi::PageTable,
    /// Vertex pulling (`PUSH_VERTEX_FETCH`): the fetch table entries, one
    /// per generic input location, uploaded with the draw.
    pub vertex_fetch: Vec<echora_shader_abi::VertexAttribute>,
    /// The texture pool entries a program reading the pool may name.
    pub pool: std::sync::Arc<[crate::pool::PoolEntry]>,
}

/// The workgroups of a mesh draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeshGroups {
    /// X, Y and Z group counts.
    Direct([u32; 3]),
    /// One NVN task count at this byte offset. The renderer supplies Y and Z.
    Indirect { buffer: vk::Buffer, offset: u64 },
}

fn vk_error(context: &'static str) -> impl Fn(vk::Result) -> String {
    move |error| format!("{context}: {error}")
}

/// Stages for a fullscreen clear. A stencil clear has no color output.
fn clear_stage(stage: crate::shader::Stage, output: Option<SampleType>) -> Arc<Translated> {
    use echora_shader::spirv::{
        Function, Module, Type, capability, decoration, execution, op, storage,
    };

    let mut module = Module::new();
    module.capability(capability::SHADER);
    module.memory_model(0, 1);
    let void = module.void();
    let signature = module.ty(Type::Function {
        result: void,
        parameters: Vec::new(),
    });
    let mut main = Function::new(&mut module, void, signature);
    let mut descriptors = Vec::new();
    if stage == crate::shader::Stage::Vertex {
        let index_type = module.u32();
        let index_pointer = module.pointer(storage::INPUT, index_type);
        let index = module.global_variable(index_pointer, storage::INPUT);
        const VERTEX_INDEX: u32 = 42;
        module.decorate(index, decoration::BUILT_IN, &[VERTEX_INDEX]);
        let float = module.f32();
        let vector = module.ty(Type::Vector {
            component: float,
            count: 4,
        });
        let position_pointer = module.pointer(storage::OUTPUT, vector);
        let position = module.global_variable(position_pointer, storage::OUTPUT);
        const POSITION: u32 = 0;
        module.decorate(position, decoration::BUILT_IN, &[POSITION]);
        module.entry_point(execution::VERTEX, main.id, "main", &[index, position]);
        let index = main.value(&mut module, op::LOAD, index_type, &[index]);
        let bool_type = module.bool();
        let neg = module.constant(float, (-1.0f32).to_bits());
        let edge = module.constant(float, 3.0f32.to_bits());
        let zero = module.constant(float, 0);
        let one = module.constant(float, 1.0f32.to_bits());
        let [x, y] = [1, 2].map(|corner| {
            let corner = module.u32_constant(corner);
            let outer = main.value(&mut module, op::I_EQUAL, bool_type, &[index, corner]);
            main.value(&mut module, op::SELECT, float, &[outer, edge, neg])
        });
        let vertex = main.value(
            &mut module,
            op::COMPOSITE_CONSTRUCT,
            vector,
            &[x, y, zero, one],
        );
        main.emit(op::STORE, &[position, vertex]);
    } else {
        let mut interface = Vec::new();
        if let Some(output) = output {
            let component = match output {
                SampleType::Float => module.f32(),
                SampleType::Signed => module.ty(Type::Int {
                    width: 32,
                    signed: true,
                }),
                SampleType::Unsigned => module.u32(),
            };
            let vector = module.ty(Type::Vector {
                component,
                count: 4,
            });
            let block = module.ty(Type::Struct {
                members: vec![vector],
            });
            module.decorate(block, decoration::BLOCK, &[]);
            module.member_decorate(block, 0, decoration::OFFSET, &[0]);
            let uniform = module.pointer(storage::UNIFORM, block);
            let color = module.global_variable(uniform, storage::UNIFORM);
            module.decorate(color, decoration::DESCRIPTOR_SET, &[0]);
            module.decorate(color, decoration::BINDING, &[0]);
            let output = module.pointer(storage::OUTPUT, vector);
            let attachment = module.global_variable(output, storage::OUTPUT);
            const LOCATION: u32 = 30;
            module.decorate(attachment, LOCATION, &[0]);
            let pointer = module.pointer(storage::UNIFORM, vector);
            let zero = module.u32_constant(0);
            let color_value = main.value(&mut module, op::ACCESS_CHAIN, pointer, &[color, zero]);
            let color_value = main.value(&mut module, op::LOAD, vector, &[color_value]);
            main.emit(op::STORE, &[attachment, color_value]);
            interface.extend([color, attachment]);
            descriptors.push(Descriptor {
                count: 1,
                ..Descriptor::default()
            });
        }
        module.entry_point(execution::FRAGMENT, main.id, "main", &interface);
        module.execution_mode(main.id, execution::ORIGIN_UPPER_LEFT, &[]);
    }
    main.emit(op::RETURN, &[]);
    main.finish(&mut module);
    Arc::new(Translated {
        abi_version: crate::shader::ABI_VERSION,
        stage,
        spirv: module.finish(),
        frag_colors: u32::from(!descriptors.is_empty()),
        frag_color_components: u32::MAX,
        descriptors,
        loaded_generics: 0,
        stored_generics: 0,
        stores: [0; 8],
        cbuf_used_sizes: [0; 18],
        spec_constants: Vec::new(),
        push_fields: 0,
        texture_pool_bindings: 0,
    })
}

pub(crate) enum ShaderClear {
    Color {
        format: vk::Format,
        words: [u32; 4],
        mask: vk::ColorComponentFlags,
    },
    Stencil(StencilFace),
}

impl Renderer {
    /// Link translated stages (vertex first) into shader objects sharing one
    /// set-0 layout. Each stage must have been translated with its binding
    /// base after the previous stage's bindings.
    pub fn create_program(&self, stages: Vec<Arc<Translated>>) -> Result<Program, String> {
        self.create_program_specialized(stages, &[])
    }

    /// `create_program`, with specialization constants: for each stage (by
    /// index; missing stages take none), its (constant id, value) pairs.
    pub fn create_program_specialized(
        &self,
        stages: Vec<Arc<Translated>>,
        specialization: &[Vec<(u32, u32)>],
    ) -> Result<Program, String> {
        let objects = self.gpu.shader_objects()?;
        let mut descriptors: Vec<(Descriptor, vk::ShaderStageFlags)> = Vec::new();
        let mut buffer_bindings = Vec::new();
        for (index, stage) in stages.iter().enumerate() {
            for descriptor in &stage.descriptors {
                descriptors.push((*descriptor, stage_flags(stage.stage)));
                let binding = descriptor.binding;
                match descriptor.kind() {
                    DescriptorKind::UniformBuffer => {
                        buffer_bindings.push(BufferBinding::Uniform { binding })
                    }
                    DescriptorKind::StorageBuffer => buffer_bindings.push(BufferBinding::Storage {
                        stage: index,
                        binding,
                        written: descriptor.flags & 1 != 0,
                    }),
                    _ => {}
                }
            }
        }
        let mut dynamic_uniforms = Vec::new();
        if stages
            .iter()
            .all(|stage| stage.stage != echora_shader_abi::Stage::Compute)
            && !std::env::var_os("ECHORA_DYNAMIC_UNIFORMS").is_some_and(|value| value == "0")
        {
            let bindings: Vec<_> = descriptors
                .iter()
                .filter_map(|(descriptor, _)| {
                    (descriptor.kind() == DescriptorKind::UniformBuffer)
                        .then_some(descriptor.binding)
                })
                .collect();
            if bindings.len() <= self.gpu.dynamic_uniform_limit as usize {
                dynamic_uniforms = uniform_slots(&bindings);
            }
        }
        let layout = self
            .gpu
            .descriptor_layout(&descriptors, !dynamic_uniforms.is_empty())?;
        let pool = stages.iter().any(|stage| stage.texture_pool_bindings != 0);
        let mut layouts = vec![layout];
        if pool {
            match self.gpu.texture_pool_layout {
                Some(pool_layout) => layouts.push(pool_layout),
                None => {
                    // SAFETY: the layout is not used.
                    unsafe { self.gpu.device.destroy_descriptor_set_layout(layout, None) };
                    return Err("the device cannot hold the texture pool".into());
                }
            }
        }
        let push_stages = if !self.resolution_scale().is_one() {
            stages
                .iter()
                .fold(vk::ShaderStageFlags::empty(), |flags, stage| {
                    flags | stage_flags(stage.stage)
                })
        } else {
            vk::ShaderStageFlags::empty()
        };
        let mut texture_bits = Vec::new();
        for (index, stage) in stages.iter().enumerate() {
            let mut bindings: Vec<u32> = stage
                .descriptors
                .iter()
                .filter(|descriptor| descriptor.kind() == DescriptorKind::Texture)
                .map(|descriptor| descriptor.binding)
                .collect();
            bindings.sort_unstable();
            texture_bits.extend(bindings.into_iter().map(|binding| (index, binding)));
        }
        let abi_stages = stages
            .iter()
            .filter(|stage| stage.push_fields & echora_shader_abi::PUSH_ABI_FIELDS != 0)
            .fold(vk::ShaderStageFlags::empty(), |flags, stage| {
                flags | stage_flags(stage.stage)
            });
        // One range per stage (Vulkan allows no more): the whole ABI block
        // for stages that read its fields, the rescaling words for the
        // others.
        let push_stages = push_stages & !abi_stages;
        let mut push_ranges = Vec::new();
        if !abi_stages.is_empty() {
            push_ranges.push(vk::PushConstantRange {
                stage_flags: abi_stages,
                offset: 0,
                size: echora_shader_abi::PUSH_CONSTANTS_SIZE,
            });
        }
        if !push_stages.is_empty() {
            push_ranges.push(vk::PushConstantRange {
                stage_flags: push_stages,
                offset: 0,
                size: RESCALING_BYTES,
            });
        }
        let push_ranges = push_ranges.as_slice();
        let pipeline_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(push_ranges);
        // SAFETY: valid create info; destroyed with the program.
        let pipeline_layout =
            unsafe { self.gpu.device.create_pipeline_layout(&pipeline_info, None) }
                .map_err(vk_error("vkCreatePipelineLayout"))?;
        let codes: Vec<&[u8]> = stages
            .iter()
            .map(|stage| words_as_bytes(&stage.spirv))
            .collect();
        // Each stage's constants as 4-byte entries in one data block, with
        // the texture pool's capacity where a stage reads the pool.
        let specialization: Vec<Vec<(u32, u32)>> = stages
            .iter()
            .enumerate()
            .map(|(index, stage)| {
                let mut values = specialization.get(index).cloned().unwrap_or_default();
                if stage.spec_constants.iter().any(|constant| {
                    constant.meaning == echora_shader_abi::SpecMeaning::TexturePoolCapacity
                }) {
                    values.push((
                        echora_shader_abi::TEXTURE_POOL_CAPACITY_SPEC_ID,
                        echora_shader_abi::TEXTURE_POOL_CAPACITY,
                    ));
                }
                values
            })
            .collect();
        let constants: Vec<(Vec<vk::SpecializationMapEntry>, Vec<u8>)> = (0..stages.len())
            .map(|index| {
                let values = specialization.get(index).map_or(&[][..], Vec::as_slice);
                let entries = values
                    .iter()
                    .enumerate()
                    .map(|(at, &(id, _))| vk::SpecializationMapEntry {
                        constant_id: id,
                        offset: at as u32 * 4,
                        size: 4,
                    })
                    .collect();
                let data = values
                    .iter()
                    .flat_map(|(_, value)| value.to_le_bytes())
                    .collect();
                (entries, data)
            })
            .collect();
        let specialization_infos: Vec<_> = constants
            .iter()
            .map(|(entries, data)| {
                vk::SpecializationInfo::default()
                    .map_entries(entries)
                    .data(data)
            })
            .collect();
        let mut subgroup_sizes = vec![
            vk::ShaderRequiredSubgroupSizeCreateInfoEXT::default()
                .required_subgroup_size(32);
            stages.len()
        ];
        let compute_32 = self.gpu.compute_subgroup_32
            && stages.len() == 1
            && stages[0].stage == crate::shader::Stage::Compute;
        let has_task = stages
            .iter()
            .any(|stage| stage.stage == crate::shader::Stage::Task);
        let infos: Vec<_> = stages
            .iter()
            .zip(&mut subgroup_sizes)
            .enumerate()
            .map(|(index, (stage, subgroup))| {
                let next = stages
                    .get(index + 1)
                    .map_or(vk::ShaderStageFlags::empty(), |next| {
                        stage_flags(next.stage)
                    });
                let mut flags = vk::ShaderCreateFlagsEXT::empty();
                if stages.len() > 1 {
                    flags |= vk::ShaderCreateFlagsEXT::LINK_STAGE;
                }
                if stage.stage == crate::shader::Stage::Mesh && !has_task {
                    flags |= vk::ShaderCreateFlagsEXT::NO_TASK_SHADER;
                }
                if compute_32
                    && self.gpu.compute_full_subgroups
                    && crate::vulkan::whole_subgroups(&stage.spirv)
                {
                    flags |= vk::ShaderCreateFlagsEXT::REQUIRE_FULL_SUBGROUPS;
                }
                let info = vk::ShaderCreateInfoEXT::default()
                    .flags(flags)
                    .stage(stage_flags(stage.stage))
                    .next_stage(next)
                    .code_type(vk::ShaderCodeTypeEXT::SPIRV)
                    .code(codes[index])
                    .name(c"main")
                    .set_layouts(&layouts)
                    .push_constant_ranges(push_ranges)
                    .specialization_info(&specialization_infos[index]);
                if self.gpu.require_subgroup_32(stage) {
                    info.push_next(subgroup)
                } else {
                    info
                }
            })
            .collect();
        let mut cache_layout = format!(
            "{descriptors:?} {push_ranges:?} {compute_32} {specialization:?} {pool}{}",
            if dynamic_uniforms.is_empty() {
                ""
            } else {
                " dynamic uniforms"
            },
        );
        if pool {
            use std::fmt::Write as _;
            write!(
                cache_layout,
                " texture pool {} {} {}",
                echora_shader_abi::texture_pool::COUNT,
                echora_shader_abi::texture_pool::SAMPLER_DESCRIPTORS,
                echora_shader_abi::TEXTURE_POOL_CAPACITY,
            )
            .expect("writing to a String");
        }
        let started = std::time::Instant::now();
        let (mut shaders, source) = crate::shader_cache::create_shaders(
            objects,
            self.shader_cache.as_deref(),
            self.gpu.shader_binary_version,
            &infos,
            &cache_layout,
        )?;
        let elapsed = started.elapsed();
        let mut totals = self.shader_creation.get();
        match source {
            crate::shader_cache::Source::Binary => {
                totals.binary_count += 1;
                totals.binary_time += elapsed;
            }
            crate::shader_cache::Source::Spirv => {
                totals.spirv_count += 1;
                totals.spirv_time += elapsed;
            }
        }
        self.shader_creation.set(totals);
        let mut shader_stages: Vec<_> = stages
            .iter()
            .map(|stage| stage_flags(stage.stage))
            .collect();
        let graphics_stages = [
            vk::ShaderStageFlags::VERTEX,
            vk::ShaderStageFlags::TESSELLATION_CONTROL,
            vk::ShaderStageFlags::TESSELLATION_EVALUATION,
            vk::ShaderStageFlags::GEOMETRY,
            vk::ShaderStageFlags::TASK_EXT,
            vk::ShaderStageFlags::MESH_EXT,
        ];
        let enabled = if self.gpu.mesh_shader.is_some() { 6 } else { 4 };
        if shader_stages != [vk::ShaderStageFlags::COMPUTE] {
            // Bind all graphics stages in one command, unbinding any
            // stages a previous program used and this program does not.
            for &stage in &graphics_stages[..enabled] {
                if !shader_stages.contains(&stage) {
                    shader_stages.push(stage);
                    shaders.push(vk::ShaderEXT::null());
                }
            }
        }
        Ok(Program {
            writes_page_table: stages.iter().any(|stage| stage.may_write_page_table()),
            frag_color_components: stages
                .iter()
                .find(|stage| stage.stage == Stage::Fragment)
                .map_or(u32::MAX, |stage| stage.frag_color_components),
            stages,
            layout,
            pipeline_layout,
            shaders,
            shader_stages,
            push_stages,
            texture_bits,
            abi_stages,
            pool,
            dynamic_uniforms,
            buffer_bindings,
            texture_memo: Default::default(),
            last_set: Default::default(),
        })
    }

    pub fn destroy_program(&mut self, program: Program) -> Result<(), String> {
        self.destroy_programs(std::iter::once(program))
    }

    /// Release several programs after their last queued use completes.
    pub fn destroy_programs(
        &mut self,
        programs: impl IntoIterator<Item = Program>,
    ) -> Result<(), String> {
        let mut programs = programs.into_iter().peekable();
        if programs.peek().is_none() {
            return Ok(());
        }
        self.flush()?;
        self.destroy_idle_programs(programs)
    }

    /// Release programs whose last queued use has already completed.
    pub(crate) fn destroy_idle_programs(
        &self,
        programs: impl IntoIterator<Item = Program>,
    ) -> Result<(), String> {
        let objects = self.gpu.shader_objects()?;
        for program in programs {
            // SAFETY: flushed, so nothing uses this program.
            unsafe {
                for shader in program.shaders {
                    if shader != vk::ShaderEXT::null() {
                        objects.destroy_shader(shader, None);
                    }
                }
                self.gpu
                    .device
                    .destroy_pipeline_layout(program.pipeline_layout, None);
                self.gpu
                    .device
                    .destroy_descriptor_set_layout(program.layout, None);
            }
        }
        Ok(())
    }

    /// Replace only the requested stencil bits inside a depth attachment.
    pub fn clear_stencil_masked(
        &mut self,
        key: u64,
        layer: u32,
        rect: Option<[i32; 4]>,
        value: u32,
        mask: u8,
    ) -> Result<(), String> {
        self.clear_stencil_masked_level(key, (0, layer), rect, value, mask)
    }

    /// Replace stencil bits at a particular mip and array layer.
    pub fn clear_stencil_masked_level(
        &mut self,
        key: u64,
        (level, layer): (u32, u32),
        rect: Option<[i32; 4]>,
        value: u32,
        mask: u8,
    ) -> Result<(), String> {
        let target = self.target_info(key).ok_or("no such stencil target")?;
        if level >= target.levels {
            return Err(format!(
                "mip level {level} of a {}-level stencil target",
                target.levels
            ));
        }
        if mask == 0 || !has_stencil(target.format) {
            return Ok(());
        }
        let width = (target.scale.apply(target.width) >> level).max(1);
        let height = (target.scale.apply(target.height) >> level).max(1);
        let whole = [0, 0, width as i32, height as i32];
        let rect = rect.map(|rect| target.scale.rect(rect));
        let scissor = crate::renderer::clip(rect.unwrap_or(whole), whole);
        if scissor[2] <= 0 || scissor[3] <= 0 {
            return Ok(());
        }
        let face = StencilFace {
            fail: vk::StencilOp::KEEP,
            pass: vk::StencilOp::REPLACE,
            depth_fail: vk::StencilOp::KEEP,
            compare: vk::CompareOp::ALWAYS,
            compare_mask: u32::MAX,
            write_mask: u32::from(mask),
            reference: value & 0xff,
        };
        self.stat("stat: masked stencil clears", 1);
        self.clear_with_shader(
            (key, level, layer),
            (width, height),
            scissor,
            ShaderClear::Stencil(face),
        )
    }

    pub(crate) fn clear_with_shader(
        &mut self,
        (key, level, layer): (u64, u32, u32),
        (width, height): (u32, u32),
        scissor: [i32; 4],
        clear: ShaderClear,
    ) -> Result<(), String> {
        let mut uniforms = crate::FastMap::default();
        let (format, stencil, blend) = match clear {
            ShaderClear::Color {
                format,
                words,
                mask,
            } => {
                uniforms.insert(
                    (1, 0),
                    words.iter().flat_map(|word| word.to_le_bytes()).collect(),
                );
                (
                    Some(format),
                    None,
                    Some(Blend {
                        write_mask: mask,
                        ..Default::default()
                    }),
                )
            }
            ShaderClear::Stencil(face) => (None, Some([face; 2]), None),
        };
        let output = format.map(crate::renderer::sampled_texture_type);
        let slot = match output {
            None => 0,
            Some(SampleType::Float) => 1,
            Some(SampleType::Signed) => 2,
            Some(SampleType::Unsigned) => 3,
        };
        let program = match self.shader_clear_programs[slot].take() {
            Some(program) => program,
            None => self.create_program(vec![
                clear_stage(crate::shader::Stage::Vertex, None),
                clear_stage(crate::shader::Stage::Fragment, output),
            ])?,
        };
        let color_target = format.map(|_| key);
        let color_level = format.map(|_| level);
        let color_layer = format.map(|_| layer);
        let color_format = format.map(Some);
        let draw = Draw {
            program: &program,
            colors: color_target.as_slice(),
            color_levels: color_level.as_slice(),
            color_layers: color_layer.as_slice(),
            color_formats: color_format.as_slice(),
            depth: stencil.map(|_| key),
            depth_level: level,
            depth_layer: layer,
            attributes: Vec::new(),
            streams: Vec::new(),
            indices: Indices::None,
            count: 3,
            first: 0,
            base_vertex: 0,
            instances: 1,
            first_instance: 0,
            uniforms: &uniforms,
            guest_uniforms: &crate::FastMap::default(),
            read_guest: None,
            textures: &crate::FastMap::default(),
            storage: &crate::FastMap::default(),
            storage_in_place: &crate::FastMap::default(),
            uniforms_in_place: &crate::FastMap::default(),
            fixed: Fixed {
                topology: vk::PrimitiveTopology::TRIANGLE_LIST,
                primitive_restart: false,
                cull: vk::CullModeFlags::NONE,
                front_face: vk::FrontFace::COUNTER_CLOCKWISE,
                polygon_mode: vk::PolygonMode::FILL,
                depth_test: false,
                depth_write: false,
                depth_compare: vk::CompareOp::ALWAYS,
                viewport: [0.0, 0.0, width as f32, height as f32, 0.0, 1.0],
                scissor,
                stencil,
                depth_minus_one_to_one: false,
                depth_bias: None,
                depth_bias_d24: false,
                alpha_to_coverage: false,
                logic_op: None,
                blend_constants: [0.0; 4],
            },
            blends: blend.as_slice(),
            mesh: None,
            page_table: Default::default(),
            vertex_fetch: Vec::new(),
            pool: Default::default(),
        };
        let result = self.without_occlusion_count(|renderer| {
            renderer.draw_with_raster_scale(&draw, Some(Scale::ONE), None)?;
            Ok(())
        });
        self.shader_clear_programs[slot] = Some(program);
        result
    }

    /// Record one draw.
    /// Record `draw`. Returns, for each copied storage buffer a stage
    /// writes, its (stage index, binding) and the token of its contents
    /// after the next flush (`take_reads`).
    pub fn draw(&mut self, draw: &Draw) -> Result<Vec<((usize, u32), u64)>, String> {
        self.with_bindings(|renderer| renderer.draw_with_raster_scale(draw, None, None))
    }

    /// Record a draw with a full byte comparison for guest uniform uploads.
    /// A failed comparison always falls back to the normal guest reader.
    pub fn draw_checking_uniforms(
        &mut self,
        draw: &Draw,
        equal: &dyn Fn(u64, &[u8]) -> bool,
    ) -> Result<Vec<((usize, u32), u64)>, String> {
        self.with_bindings(|renderer| renderer.draw_with_raster_scale(draw, None, Some(equal)))
    }

    /// The draw has reserved its ring space. Never expose the source's
    /// unbound tail to a vector load, or wait for its producer on the CPU.
    fn copy_partial_uniform(
        &mut self,
        source: vk::Buffer,
        offset: u64,
        length: u64,
    ) -> Result<(vk::Buffer, u64, u64), String> {
        self.prepare_report_inputs(std::iter::once((source, offset, length)))?;
        let range = descriptor_buffer_range(length as usize);
        let (ring, at) = self.ring_upload_with(range, 256, |bytes| {
            bytes[length as usize..].fill(0);
            Ok(())
        })?;
        self.memory_barrier()?;
        let commands = self.commands()?;
        let copy = vk::BufferCopy {
            src_offset: offset,
            dst_offset: at,
            size: length,
        };
        // SAFETY: the held source supports transfers. The fresh destination
        // is disjoint, covers the full descriptor and lives through submission.
        unsafe {
            self.device()
                .cmd_copy_buffer(commands, source, ring, &[copy])
        };
        self.memory_barrier()?;
        self.stat("stat: padded GPU uniform copies", 1);
        Ok((ring, at, range))
    }

    fn draw_with_raster_scale(
        &mut self,
        draw: &Draw,
        raster_scale: Option<Scale>,
        equal: Option<&dyn Fn(u64, &[u8]) -> bool>,
    ) -> Result<Vec<((usize, u32), u64)>, String> {
        let empty = match draw.mesh {
            Some(MeshGroups::Direct(groups)) => groups.contains(&0),
            Some(MeshGroups::Indirect { .. }) => false,
            None => draw.count == 0 || draw.instances == 0,
        };
        if empty {
            return Ok(Vec::new());
        }
        if let Some(mesh) = draw.mesh {
            if self.gpu.mesh_shader.is_none() {
                return Err("the device has no task and mesh stages".into());
            }
            match mesh {
                MeshGroups::Direct(groups) => {
                    let limits = if draw
                        .program
                        .stages
                        .iter()
                        .any(|stage| stage.stage == Stage::Task)
                    {
                        self.gpu.task_groups
                    } else {
                        self.gpu.mesh_groups
                    };
                    limits.check(groups)?;
                }
                MeshGroups::Indirect { buffer, offset } => {
                    crate::mesh_count::IndirectCounts::Mesh.check_source(buffer, offset)?;
                }
            }
        }
        self.validate_page_table_binding(draw.page_table)?;
        let index_plan =
            draw.indices
                .plan(draw.first, draw.count, self.supports_uint8_indices())?;
        if matches!(index_plan, IndexPlan::Guest(..)) && draw.read_guest.is_none() {
            return Err("no reader for guest indices".into());
        }
        if draw.fixed.logic_op.is_some() {
            if !self.gpu.logic_op {
                return Err("logic operations require Vulkan logicOp".into());
            }
            self.stat("stat: color logic operation draws", 1);
        }
        // Attachments render at one scale (before anything is recorded:
        // keeping a target unscaled flushes).
        static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let profile = *PROFILE.get_or_init(|| {
            std::env::var_os("ECHORA_GPU_TIME").is_some_and(|mode| mode != "0")
                || std::env::var_os("ECHORA_TIMELINE").is_some()
        });
        let mut since = profile.then(std::time::Instant::now);
        let scale = self.attachment_scale(draw.colors, draw.depth)?;
        self.bound_submission()?;
        if !draw.storage_in_place.is_empty()
            || matches!(draw.mesh, Some(MeshGroups::Indirect { .. }))
        {
            let indirect = match draw.mesh {
                Some(MeshGroups::Indirect { buffer, offset }) => Some((buffer, offset, 4)),
                _ => None,
            };
            self.prepare_report_inputs(draw.storage_in_place.values().copied().chain(indirect))?;
        }
        self.lap("stat: renderer ns submission", &mut since);
        let program = draw.program;
        // The texture pool's entries (writing them may flush).
        let pool = if program.pool {
            Some(self.bind_pool(&draw.pool)?)
        } else {
            None
        };
        self.lap("stat: renderer ns texture pool", &mut since);
        // Textures first: an upload may flush. Then room for everything
        // else, so nothing flushes while this draw is recorded.
        // Writes name their destination binding. Keep resolved textures
        // first, then append buffers in stage order after reservation.
        let mut scratch = std::mem::take(&mut self.graphics.scratch);
        let mut writes = std::mem::take(&mut scratch.writes);
        writes.clear();
        let mut samples_targets = false;
        // Uploaded images share one program cache. Acquire it lazily so
        // draws sampling only targets never have to lock it.
        let mut texture_memo = None;
        let mut plans: Vec<BufferPlan<'_>> = relifetime(std::mem::take(&mut scratch.plans));
        let mut bytes = 0;
        let mut descriptors = [0u32; 4];
        for (stage_index, stage) in program.stages.iter().enumerate() {
            for descriptor in &stage.descriptors {
                let key = (stage_index, descriptor.binding);
                match descriptor.kind() {
                    DescriptorKind::Texture => {
                        let Some((source, sampler)) = draw.textures.get(&key) else {
                            return Err(format!(
                                "no texture for stage {stage_index} binding {}",
                                descriptor.binding
                            ));
                        };
                        samples_targets |= matches!(
                            source,
                            TextureSource::Target(_) | TextureSource::TargetView { .. }
                        );
                        let slot = writes.len();
                        let upload = source.upload_revision();
                        let memoized = upload.and_then(|upload| {
                            let memo = texture_memo
                                .get_or_insert_with(|| program.texture_memo.lock().unwrap());
                            memo.get(slot)?
                                .as_ref()
                                .filter(|memo| {
                                    memo.epoch == self.texture_epoch
                                        && memo.upload.matches(upload)
                                        && memo.sampler == *sampler
                                })
                                .map(|memo| memo.info)
                        });
                        let info = match memoized {
                            Some(info) => info,
                            None => {
                                let view = self.texture_view_swizzled(
                                    source,
                                    descriptor.texture_type,
                                    sampler,
                                )?;
                                self.check_sampler_view(sampler, view)?;
                                let info = vk::DescriptorImageInfo {
                                    sampler: self.sampler(
                                        sampler,
                                        descriptor.flags & Descriptor::INTEGER != 0,
                                    )?,
                                    image_view: view,
                                    image_layout: vk::ImageLayout::GENERAL,
                                };
                                if let Some(upload) = upload {
                                    let memo =
                                        texture_memo.as_mut().expect("upload cache acquired above");
                                    if memo.len() <= slot {
                                        memo.resize_with(slot + 1, || None);
                                    }
                                    memo[slot] = Some(TextureMemo {
                                        epoch: self.texture_epoch,
                                        upload: upload.retained(),
                                        sampler: *sampler,
                                        info,
                                    });
                                }
                                info
                            }
                        };
                        writes.push((descriptor.binding, DescriptorSource::Image(info)));
                        descriptors[1] += 1;
                    }
                    DescriptorKind::TextureBuffer => {
                        let Some((source, _)) = draw.textures.get(&key) else {
                            return Err(format!(
                                "no texel buffer for stage {stage_index} binding {}",
                                descriptor.binding
                            ));
                        };
                        writes.push((
                            descriptor.binding,
                            DescriptorSource::TexelBuffer(self.texel_buffer_view(source)?),
                        ));
                        descriptors[1] += 1;
                    }
                    DescriptorKind::StorageBuffer => {
                        let plan = match draw.storage_in_place.get(&key) {
                            Some(&(buffer, offset, length)) => {
                                BufferPlan::InPlace(buffer, offset, length)
                            }
                            None => BufferPlan::Bytes(
                                draw.storage.get(&key).map_or(&[0; 16], Vec::as_slice),
                            ),
                        };
                        if let BufferPlan::Bytes(data) = plan {
                            bytes += descriptor_buffer_range(data.len()) + 256;
                        }
                        plans.push(plan);
                        descriptors[2] += 1;
                    }
                    DescriptorKind::UniformBuffer => {
                        let plan = match draw.uniforms_in_place.get(&key) {
                            Some(&(buffer, offset, length)) => {
                                if length == 0 || length > 64 << 10 || !length.is_multiple_of(4) {
                                    return Err(format!("invalid shared uniform length {length}"));
                                }
                                if !length.is_multiple_of(16) {
                                    if !offset.is_multiple_of(4) {
                                        return Err("unaligned uniform transfer".into());
                                    }
                                    bytes += descriptor_buffer_range(length as usize) + 256;
                                }
                                BufferPlan::InPlace(buffer, offset, length)
                            }
                            None => match draw.uniforms.get(&key) {
                                Some(data) => BufferPlan::Bytes(data),
                                None => match draw.guest_uniforms.get(&key) {
                                    Some(&(guest, length)) => {
                                        bytes += descriptor_buffer_range(length) + 256;
                                        if draw.read_guest.is_some() {
                                            BufferPlan::Guest(guest, length)
                                        } else {
                                            BufferPlan::Bytes(&[])
                                        }
                                    }
                                    None => BufferPlan::Bytes(&[]),
                                },
                            },
                        };
                        if let BufferPlan::Bytes(data) = plan {
                            bytes += descriptor_buffer_range(data.len()) + 256;
                        }
                        plans.push(plan);
                        descriptors[0] += 1;
                    }
                    other => return Err(format!("{other:?} bindings are not modeled")),
                }
            }
        }
        drop(texture_memo);
        bytes += draw
            .streams
            .iter()
            .map(|stream| stream.upload_len(draw.read_guest.is_some()) as u64 + 16)
            .sum::<u64>();
        bytes += match &index_plan {
            IndexPlan::None | IndexPlan::Shared(..) => 0,
            IndexPlan::Upload(data, _) => data.len() as u64 + 16,
            IndexPlan::Guest(_, len, _) => len + 16,
        };
        let vertex_fetch_bytes = draw.vertex_fetch.len() as u64 * 32;
        // Reserve even on a potential hit. A submission here invalidates
        // the previous table, and the new slot must have room to upload it.
        if vertex_fetch_bytes != 0 {
            bytes += vertex_fetch_bytes + 32;
        }
        if matches!(draw.mesh, Some(MeshGroups::Indirect { .. })) {
            bytes += 32;
        }
        self.lap("stat: renderer ns views and sizes", &mut since);
        self.reserve(bytes, descriptors)?;
        self.lap("stat: renderer ns reserve", &mut since);
        // Uploads and descriptor writes first: they record copies that must
        // precede rendering.
        let mut written = Vec::new();
        let mut dynamic_offsets = std::mem::take(&mut scratch.dynamic_offsets);
        dynamic_offsets.clear();
        dynamic_offsets.resize(program.dynamic_uniforms.len(), 0);
        let mut slots = program.dynamic_uniforms.iter();
        debug_assert_eq!(program.buffer_bindings.len(), plans.len());
        for (destination, plan) in program.buffer_bindings.iter().zip(plans.drain(..)) {
            let (binding, source) = match *destination {
                BufferBinding::Uniform { binding } => {
                    let (buffer, offset, range) = match (plan, draw.read_guest) {
                        (BufferPlan::InPlace(buffer, offset, length), _) => {
                            if length.is_multiple_of(16) {
                                (buffer, offset, length)
                            } else {
                                self.copy_partial_uniform(buffer, offset, length)?
                            }
                        }
                        (BufferPlan::Bytes(bytes), _) => self.ring_upload_padded(bytes)?,
                        (BufferPlan::Guest(guest, length), Some(read)) => {
                            self.upload_guest_uniform(guest, length, read, equal)?
                        }
                        (BufferPlan::Guest(..), None) => self.ring_upload_padded(&[])?,
                    };
                    let mut info = vk::DescriptorBufferInfo {
                        buffer,
                        offset,
                        range,
                    };
                    let source = if dynamic_offsets.is_empty() {
                        DescriptorSource::Buffer(vk::DescriptorType::UNIFORM_BUFFER, info)
                    } else {
                        let &slot = slots
                            .next()
                            .expect("program layout includes this uniform binding");
                        dynamic_offsets[slot] = offset as u32;
                        info.offset = 0;
                        DescriptorSource::Buffer(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, info)
                    };
                    (binding, source)
                }
                BufferBinding::Storage {
                    stage,
                    binding,
                    written: copy_back,
                } => {
                    let (buffer, offset, range) =
                        if let BufferPlan::InPlace(buffer, offset, length) = plan {
                            self.check_storage_descriptor(offset, length)?;
                            (buffer, offset, length)
                        } else {
                            let BufferPlan::Bytes(bytes) = plan else {
                                unreachable!("storage is in place or copied");
                            };
                            let (buffer, offset, range) = self.ring_upload_storage(bytes)?;
                            // Only buffers the stage writes come back
                            // (flags bit 0).
                            if copy_back {
                                written.push(((stage, binding), offset, bytes.len()));
                            }
                            (buffer, offset, range)
                        };
                    (
                        binding,
                        DescriptorSource::Buffer(
                            vk::DescriptorType::STORAGE_BUFFER,
                            vk::DescriptorBufferInfo {
                                buffer,
                                offset,
                                range,
                            },
                        ),
                    )
                }
            };
            writes.push((binding, source));
        }
        scratch.plans = relifetime(plans);
        self.lap("stat: renderer ns uniforms storage textures", &mut since);
        let mut last_set = program.last_set.lock().unwrap();
        let matching = last_set
            .as_ref()
            .filter(|previous| {
                previous.flush == self.flushes
                    && previous.bindings.len() == writes.len()
                    && previous.bindings.iter().zip(&writes).all(
                        |((old_binding, old), (binding, source))| {
                            binding == old_binding && source.same_as(old)
                        },
                    )
            })
            .map(|previous| previous.set);
        let set = if let Some(set) = matching {
            self.stat("stat: dynamic graphics descriptor sets reused", 1);
            set
        } else {
            let set = self.descriptor_set(program.layout, descriptors)?;
            let updates: Vec<_> = writes
                .iter()
                .map(|(binding, source)| source.write(set, *binding))
                .collect();
            // SAFETY: the allocated set and its resources are live.
            unsafe { self.gpu.device.update_descriptor_sets(&updates, &[]) };
            drop(updates);
            // The replaced set's list is the next draw's to fill.
            let replaced = last_set.replace(DynamicSet {
                flush: self.flushes,
                set,
                bindings: std::mem::take(&mut writes),
            });
            if let Some(old) = replaced {
                writes = old.bindings;
            }
            set
        };
        drop(last_set);
        self.lap("stat: renderer ns descriptor set", &mut since);
        // Vertex streams and indices.
        scratch.vertex_buffers.clear();
        scratch.vertex_offsets.clear();
        for stream in &draw.streams {
            let (buffer, offset) = match (
                stream.guest_source(draw.read_guest.is_some()),
                draw.read_guest,
            ) {
                (Some((guest, length)), Some(read)) => {
                    self.ring_upload_with(length as u64, 16, |bytes| read(guest, bytes))?
                }
                _ => self.ring_upload(&stream.data, 16)?,
            };
            scratch.vertex_buffers.push(buffer);
            scratch.vertex_offsets.push(offset);
        }
        let index = match index_plan {
            IndexPlan::None => None,
            IndexPlan::Upload(data, kind) => Some((self.ring_upload(data, 16)?, kind)),
            IndexPlan::Guest(address, bytes, kind) => {
                let read = draw.read_guest.expect("validated guest index reader");
                Some((
                    self.ring_upload_with(bytes, 16, |ring| read(address, ring))?,
                    kind,
                ))
            }
            IndexPlan::Shared(buffer, offset, kind) => Some(((buffer, offset), kind)),
        };

        // Targets this draw samples were maybe rendered just before.
        let sampled = draw
            .textures
            .values()
            .filter_map(|(source, _)| match source {
                TextureSource::Target(key) | TextureSource::TargetView { key, .. } => {
                    self.existing_target(*key).map(|target| target.image)
                }
                TextureSource::Null | TextureSource::Upload { .. } => None,
            });
        if samples_targets && self.rendering_pending(sampled) {
            self.memory_barrier()?;
        }
        // An indirect mesh draw's record holds one group count (NVN mesh
        // draws are one-dimensional: DrawMeshTasks(first, count)), not
        // Vulkan's three: the count is copied, on the GPU, into a ring slot
        // whose y and z are 1, before the rendering pass.
        let mesh_arguments = match draw.mesh {
            Some(MeshGroups::Indirect { buffer, offset }) => {
                let words = [0u32, 1, 1].map(u32::to_le);
                let (ring, at) = self.ring_upload(words_as_bytes(&words), 16)?;
                // Bounded by the device's limit on the GPU (`mesh_count`);
                // copied as it is where buffers have no addresses.
                if !self.bounded_indirect(
                    (buffer, offset),
                    (ring, at),
                    crate::mesh_count::IndirectCounts::Mesh,
                )? {
                    self.stat("stat: mesh counts copied unbounded", 1);
                    self.copy_indirect_counts(
                        (buffer, offset),
                        (ring, at),
                        crate::mesh_count::IndirectCounts::Mesh,
                    )?;
                }
                Some((ring, at))
            }
            _ => None,
        };
        let area = draw.fixed.scissor;
        // Reports a condition reads resolve outside the pass; the condition
        // then begins inside it (a pass change ends one begun there).
        self.prepare_condition()?;
        self.prepare_sample_draw();
        self.begin_rendering(
            draw.colors,
            draw.color_levels,
            draw.color_layers,
            draw.color_formats,
            draw.depth
                .map(|key| (key, draw.depth_level, draw.depth_layer)),
            area,
        )?;
        let commands = self.recording_commands()?;
        self.begin_sample_draw(commands)?;
        self.apply_condition()?;
        // The device's function tables by reference (cloning them copies
        // hundreds of pointers per draw).
        // SAFETY: `self.gpu` stays in place for this call.
        let gpu = unsafe { self.detached_gpu() };
        let objects = gpu.shader_objects()?;
        let device = &gpu.device;
        let fixed = &draw.fixed;
        let [x, y, width, height, near, far] = fixed.viewport;
        // A negative height (Vulkan 1.1) flips Y; the caller decides.
        // Guest draws scale their viewport and scissor to image texels.
        // Attachment clear draws specify them directly in image texels.
        let factor = scale.factor();
        let raster_factor = raster_scale.map_or(factor, Scale::factor);
        let raster_scale = raster_scale.unwrap_or(scale);
        let viewport = vk::Viewport {
            x: x * raster_factor,
            y: y * raster_factor,
            width: width * raster_factor,
            height: height * raster_factor,
            min_depth: near,
            max_depth: far,
        };
        let area = raster_scale.rect(area.map(|value| value.max(0)));
        let scissor = vk::Rect2D {
            offset: vk::Offset2D {
                x: area[0],
                y: area[1],
            },
            extent: vk::Extent2D {
                width: area[2] as u32,
                height: area[3] as u32,
            },
        };
        let raster = RasterState {
            viewport: [
                viewport.x,
                viewport.y,
                viewport.width,
                viewport.height,
                near,
                far,
            ]
            .map(f32::to_bits),
            scissor: area,
            topology: fixed.topology,
            primitive_restart: fixed.primitive_restart,
            cull: fixed.cull,
            front_face: fixed.front_face,
            polygon_mode: fixed.polygon_mode,
            depth_test: fixed.depth_test && draw.depth.is_some(),
            depth_write: fixed.depth_write && draw.depth.is_some(),
            depth_compare: fixed.depth_compare,
            stencil: fixed.stencil.filter(|_| {
                draw.depth
                    .and_then(|key| self.existing_target(key))
                    .is_some_and(|target| has_stencil(target.format))
            }),
            depth_minus_one_to_one: fixed.depth_minus_one_to_one,
            depth_bias: fixed.depth_bias.map(|[constant, clamp, slope]| {
                let clamp = if self.gpu.depth_bias_clamp {
                    clamp
                } else {
                    0.0
                };
                (
                    [constant, clamp, slope].map(f32::to_bits),
                    fixed.depth_bias_d24,
                )
            }),
            alpha_to_coverage: fixed.alpha_to_coverage,
            logic_op: fixed.logic_op,
            blend_constants: fixed.blend_constants.map(f32::to_bits),
        };
        let rescaling = (!program.push_stages.is_empty()).then(|| {
            // Uploads and null descriptors have no render scale. Avoid
            // looking every texture up again for upload-only draws.
            let bits = if samples_targets {
                program.texture_bits.as_slice()
            } else {
                &[]
            };
            let scaled = bits.iter().map(|key| {
                draw.textures
                    .get(key)
                    .is_some_and(|(source, _)| self.samples_scaled(source))
            });
            rescaling_constants(scaled, 1.0 / factor)
        });
        // The ABI block: the vertex fetch table (uploaded now, before
        // rendering is recorded), the resolution scale and the page table.
        let abi = if program.abi_stages.is_empty() {
            None
        } else {
            let mut fetch = echora_shader_abi::VertexFetch {
                base_instance: draw.first_instance,
                ..Default::default()
            };
            if !draw.vertex_fetch.is_empty() {
                if self.graphics.fetch_entries != draw.vertex_fetch {
                    let (buffer, offset) =
                        self.ring_upload_with(vertex_fetch_bytes, 32, |ring| {
                            for (entry, attribute) in ring
                                .as_chunks_mut::<32>()
                                .0
                                .iter_mut()
                                .zip(&draw.vertex_fetch)
                            {
                                *entry = attribute.to_bytes();
                            }
                            Ok(())
                        })?;
                    self.graphics.fetch_address = self
                        .buffer_address(buffer)
                        .ok_or("vertex pulling needs buffer device addresses")?
                        + offset;
                    self.graphics.fetch_entries.clone_from(&draw.vertex_fetch);
                }
                fetch.table = self.graphics.fetch_address;
                let count = draw
                    .vertex_fetch
                    .len()
                    .min(echora_shader_abi::VERTEX_ATTRIBUTES);
                fetch.attributes = if count == 32 {
                    u32::MAX
                } else {
                    (1 << count) - 1
                };
            }
            Some(
                echora_shader_abi::PushConstants {
                    vertex_fetch: fetch,
                    resolution_scale: [factor, factor, 1.0 / factor, 1.0 / factor],
                    page_table: draw.page_table,
                    ..Default::default()
                }
                .to_bytes(),
            )
        };
        self.lap("stat: renderer ns geometry pass state", &mut since);
        self.time_item(true);
        if pool.is_some() {
            self.record_texture_pool_use();
        }
        if abi.is_some() {
            self.record_page_table_read(draw.page_table.address);
            self.graphics.guest_writes |= program.writes_page_table && draw.page_table.address != 0;
        }
        // SAFETY: recording inside rendering; every handle is live.
        unsafe {
            if self.graphics.program != Some(program.pipeline_layout) {
                objects.cmd_bind_shaders(commands, &program.shader_stages, &program.shaders);
                self.graphics.program = Some(program.pipeline_layout);
                self.graphics.reset_program_bindings();
            }
            device.cmd_bind_descriptor_sets(
                commands,
                vk::PipelineBindPoint::GRAPHICS,
                program.pipeline_layout,
                0,
                &[set],
                &dynamic_offsets,
            );
            if let Some(pool) = pool
                && self.graphics.pool_set != Some(pool)
            {
                device.cmd_bind_descriptor_sets(
                    commands,
                    vk::PipelineBindPoint::GRAPHICS,
                    program.pipeline_layout,
                    echora_shader_abi::TEXTURE_POOL_SET,
                    &[pool],
                    &[],
                );
                self.graphics.pool_set = Some(pool);
                self.stat("stat: graphics texture pool binds", 1);
            }
            if let Some(constants) = &rescaling
                && self.graphics.rescaling.as_ref() != Some(constants)
            {
                self.graphics.rescaling = rescaling;
                #[cfg(test)]
                self.stat("stat: graphics rescaling pushes", 1);
                // Both stage ranges include this prefix.
                device.cmd_push_constants(
                    commands,
                    program.pipeline_layout,
                    program.push_stages | program.abi_stages,
                    0,
                    constants,
                );
            }
            if let Some(block) = &abi
                && self.graphics.abi.as_ref() != Some(block)
            {
                self.graphics.abi = abi;
                #[cfg(test)]
                self.stat("stat: graphics ABI pushes", 1);
                let start = if rescaling.is_some() {
                    RESCALING_BYTES
                } else {
                    0
                };
                device.cmd_push_constants(
                    commands,
                    program.pipeline_layout,
                    program.abi_stages,
                    start,
                    &block[start as usize..],
                );
            }
            if draw.mesh.is_none() {
                self.set_vertex_input(commands, objects, draw);
            }
            if !scratch.vertex_buffers.is_empty() {
                device.cmd_bind_vertex_buffers(
                    commands,
                    0,
                    &scratch.vertex_buffers,
                    &scratch.vertex_offsets,
                );
            }
            if self.graphics.raster.is_none() {
                objects.cmd_set_rasterizer_discard_enable(commands, false);
                objects.cmd_set_depth_clamp_enable(commands, false);
                objects.cmd_set_depth_bounds_test_enable(commands, false);
                objects.cmd_set_rasterization_samples(commands, vk::SampleCountFlags::TYPE_1);
                objects.cmd_set_sample_mask(commands, vk::SampleCountFlags::TYPE_1, &[u32::MAX]);
                // Shader objects need the line width set for any draw that
                // rasterizes lines (wideLines is not enabled: always 1).
                device.cmd_set_line_width(commands, 1.0);
            }
            if self.graphics.raster.as_ref() != Some(&raster) {
                // Dynamic state remains set for this command buffer. Emit
                // only the groups that changed.
                let previous = self.graphics.raster.as_ref();
                macro_rules! changed {
                    ($($field:ident),+) => {
                        previous.is_none_or(|last| $(last.$field != raster.$field)||+)
                    };
                }
                if changed!(viewport, scissor) {
                    objects.cmd_set_viewport_with_count(commands, &[viewport]);
                    objects.cmd_set_scissor_with_count(commands, &[scissor]);
                }
                if changed!(topology, primitive_restart) {
                    objects.cmd_set_primitive_topology(commands, raster.topology);
                    objects.cmd_set_primitive_restart_enable(commands, raster.primitive_restart);
                }
                if changed!(cull, front_face, polygon_mode) {
                    objects.cmd_set_cull_mode(commands, raster.cull);
                    objects.cmd_set_front_face(commands, raster.front_face);
                    let mode = if self.gpu.fill_mode_non_solid {
                        raster.polygon_mode
                    } else {
                        vk::PolygonMode::FILL
                    };
                    objects.cmd_set_polygon_mode(commands, mode);
                }
                if self.gpu.depth_clip_control && changed!(depth_minus_one_to_one) {
                    objects.cmd_set_depth_clip_negative_one_to_one(
                        commands,
                        raster.depth_minus_one_to_one,
                    );
                }
                if self.gpu.logic_op && changed!(logic_op) {
                    objects.cmd_set_logic_op_enable(commands, raster.logic_op.is_some());
                    if let Some(op) = raster.logic_op {
                        objects.cmd_set_logic_op(commands, op);
                    }
                }
                if changed!(alpha_to_coverage) {
                    objects.cmd_set_alpha_to_coverage_enable(commands, raster.alpha_to_coverage);
                }
                if changed!(blend_constants) {
                    device.cmd_set_blend_constants(commands, &fixed.blend_constants);
                }
                if changed!(depth_bias) {
                    objects.cmd_set_depth_bias_enable(commands, raster.depth_bias.is_some());
                }
                if changed!(depth_bias)
                    && let Some((bias, force_unorm)) = raster.depth_bias
                {
                    let [constant, clamp, slope] = bias.map(f32::from_bits);
                    match self.gpu.depth_bias_control.as_ref() {
                        Some(control) if force_unorm => {
                            let mut representation = vk::DepthBiasRepresentationInfoEXT::default()
                                .depth_bias_representation(
                                    vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM,
                                )
                                .depth_bias_exact(true);
                            let info = vk::DepthBiasInfoEXT::default()
                                .depth_bias_constant_factor(constant)
                                .depth_bias_clamp(clamp)
                                .depth_bias_slope_factor(slope)
                                .push_next(&mut representation);
                            (control.fp().cmd_set_depth_bias2_ext)(commands, &info);
                        }
                        _ => device.cmd_set_depth_bias(commands, constant, clamp, slope),
                    }
                }
                if changed!(depth_test, depth_write, depth_compare) {
                    objects.cmd_set_depth_test_enable(commands, raster.depth_test);
                    objects.cmd_set_depth_write_enable(commands, raster.depth_write);
                    objects.cmd_set_depth_compare_op(commands, raster.depth_compare);
                }
                if changed!(stencil) {
                    objects.cmd_set_stencil_test_enable(commands, raster.stencil.is_some());
                }
                if changed!(stencil)
                    && let Some(faces) = raster.stencil
                {
                    for (flags, face) in [
                        (vk::StencilFaceFlags::FRONT, faces[0]),
                        (vk::StencilFaceFlags::BACK, faces[1]),
                    ] {
                        objects.cmd_set_stencil_op(
                            commands,
                            flags,
                            face.fail,
                            face.pass,
                            face.depth_fail,
                            face.compare,
                        );
                        device.cmd_set_stencil_compare_mask(commands, flags, face.compare_mask);
                        device.cmd_set_stencil_write_mask(commands, flags, face.write_mask);
                        device.cmd_set_stencil_reference(commands, flags, face.reference);
                    }
                }
                self.graphics.raster = Some(raster);
            }
            let blends = (0..draw.colors.len().max(1)).map(|index| {
                let mut blend = draw.blends.get(index).copied().unwrap_or_default();
                // Logical operations replace blending for all attachments.
                blend.enable &= fixed.logic_op.is_none();
                // The shader's output map suppresses writes to its disabled
                // components even when the attachment allows those writes.
                let components = draw
                    .program
                    .frag_color_components
                    .checked_shr(4 * index as u32)
                    .unwrap_or(0)
                    & 0xf;
                blend.write_mask &= vk::ColorComponentFlags::from_raw(components);
                blend
            });
            if !self.graphics.blends.iter().copied().eq(blends.clone()) {
                self.graphics.blends.clear();
                self.graphics.blends.extend(blends);
                let blends = &self.graphics.blends;
                let enables: Vec<_> = blends.iter().map(|blend| u32::from(blend.enable)).collect();
                let equations: Vec<_> = blends
                    .iter()
                    .map(|blend| vk::ColorBlendEquationEXT {
                        src_color_blend_factor: blend.color.0,
                        dst_color_blend_factor: blend.color.1,
                        color_blend_op: blend.color.2,
                        src_alpha_blend_factor: blend.alpha.0,
                        dst_alpha_blend_factor: blend.alpha.1,
                        alpha_blend_op: blend.alpha.2,
                    })
                    .collect();
                let masks: Vec<_> = blends.iter().map(|blend| blend.write_mask).collect();
                objects.cmd_set_color_blend_enable(commands, 0, &enables);
                objects.cmd_set_color_blend_equation(commands, 0, &equations);
                objects.cmd_set_color_write_mask(commands, 0, &masks);
            }
            if let Some(groups) = draw.mesh {
                let mesh = self.gpu.mesh_shader.as_ref().expect("checked above");
                match groups {
                    MeshGroups::Direct([x, y, z]) => mesh.cmd_draw_mesh_tasks(commands, x, y, z),
                    MeshGroups::Indirect { .. } => {
                        let (buffer, offset) = mesh_arguments.expect("prepared above");
                        mesh.cmd_draw_mesh_tasks_indirect(commands, buffer, offset, 1, 12);
                    }
                }
            } else if let Some(((buffer, offset), kind)) = index {
                // The plan already applied draw.first to the source range.
                let (base, first) = index_binding(offset, kind, draw.count);
                let binding = Some(((buffer, base), kind));
                if self.graphics.index != binding {
                    device.cmd_bind_index_buffer(commands, buffer, base, kind);
                    self.graphics.index = binding;
                    self.stat("stat: graphics index binds", 1);
                }
                device.cmd_draw_indexed(
                    commands,
                    draw.count,
                    draw.instances,
                    first,
                    draw.base_vertex,
                    draw.first_instance,
                );
            } else {
                device.cmd_draw(
                    commands,
                    draw.count,
                    draw.instances,
                    draw.first,
                    draw.first_instance,
                );
            }
            // The pass stays open for the next draw into the same targets.
        }
        // ECHORA_PASS_PER_DRAW (debugging): end the pass after every draw,
        // as hang markers before each draw did (they kept the forest load
        // from hanging), without the markers' cache flushes and events.
        static PASS_PER_DRAW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *PASS_PER_DRAW.get_or_init(|| std::env::var_os("ECHORA_PASS_PER_DRAW").is_some()) {
            self.end_pass();
        }
        scratch.writes = writes;
        scratch.dynamic_offsets = dynamic_offsets;
        self.graphics.scratch = scratch;
        self.time_item(false);
        self.lap("stat: renderer ns commands", &mut since);
        Ok(written
            .into_iter()
            .map(|(key, offset, length)| (key, self.defer_ring_read(offset, length)))
            .collect())
    }
}

impl Renderer {
    fn set_vertex_input(
        &mut self,
        commands: vk::CommandBuffer,
        objects: &ash::ext::shader_object::Device,
        draw: &Draw<'_>,
    ) {
        let streams = draw
            .streams
            .iter()
            .map(|stream| (stream.stride, stream.divisor));
        if self.graphics.vertex_input.as_ref().is_some_and(|last| {
            last.attributes == draw.attributes && last.streams.iter().copied().eq(streams.clone())
        }) {
            return;
        }
        let bindings: Vec<_> = streams
            .clone()
            .enumerate()
            .map(|(index, (stride, divisor))| {
                vk::VertexInputBindingDescription2EXT::default()
                    .binding(index as u32)
                    .stride(stride)
                    .input_rate(if divisor == 0 {
                        vk::VertexInputRate::VERTEX
                    } else {
                        vk::VertexInputRate::INSTANCE
                    })
                    .divisor(divisor.max(1))
            })
            .collect();
        let attributes: Vec<_> = draw
            .attributes
            .iter()
            .map(|attribute| {
                vk::VertexInputAttributeDescription2EXT::default()
                    .location(attribute.location)
                    .binding(attribute.stream)
                    .format(attribute.format)
                    .offset(attribute.offset)
            })
            .collect();
        // SAFETY: commands is recording with live vertex bindings.
        unsafe { objects.cmd_set_vertex_input(commands, &bindings, &attributes) };
        let last = self
            .graphics
            .vertex_input
            .get_or_insert_with(VertexInput::default);
        last.attributes.clone_from(&draw.attributes);
        last.streams.clear();
        last.streams.extend(streams);
        self.stat("stat: graphics vertex input sets", 1);
    }

    /// Count the time since `since` under `name` and restart it (the
    /// draw's phases, in the statistics).
    fn lap(&mut self, name: &'static str, since: &mut Option<std::time::Instant>) {
        if let Some(since) = since {
            let now = std::time::Instant::now();
            self.stat(name, (now - *since).as_nanos() as u64);
            *since = now;
        }
    }
}

pub(crate) fn words_as_bytes(words: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and u8 has alignment 1.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), words.len() * 4) }
}

impl Renderer {
    /// Copy indirect arguments after their producer on devices without buffer addresses.
    pub(crate) fn copy_indirect_counts(
        &mut self,
        (buffer, offset): (vk::Buffer, u64),
        (ring, at): (vk::Buffer, u64),
        kind: crate::mesh_count::IndirectCounts,
    ) -> Result<(), String> {
        let commands = self.count_commands(crate::renderer::CountReader::Copy)?;
        let copy = vk::BufferCopy {
            src_offset: offset,
            dst_offset: at,
            size: kind.bytes(),
        };
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ);
        // SAFETY: recording, outside rendering; both ranges exist.
        unsafe {
            self.gpu
                .device
                .cmd_copy_buffer(commands, buffer, ring, &[copy]);
            // Dispatches already publish transfer writes in record_dispatch.
            if matches!(kind, crate::mesh_count::IndirectCounts::Mesh) {
                *self.stats.entry("stat: barriers in draw").or_default() += 1;
                self.gpu.device.cmd_pipeline_barrier(
                    commands,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::DRAW_INDIRECT,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::shader::Stage;
    use crate::vulkan::Gpu;

    pub(crate) fn spirv(source: &str, stage: naga::ShaderStage) -> Vec<u32> {
        let module = naga::front::wgsl::parse_str(source).unwrap();
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::TEXTURE_AND_SAMPLER_BINDING_ARRAY
                | naga::valid::Capabilities::IMMEDIATES,
        )
        .validate(&module)
        .unwrap();
        let options = naga::back::spv::Options {
            lang_version: (1, 3),
            ..Default::default()
        };
        let pipeline = naga::back::spv::PipelineOptions {
            shader_stage: stage,
            entry_point: "main".into(),
        };
        naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline)).unwrap()
    }

    pub(crate) fn translated(
        stage: Stage,
        spirv: Vec<u32>,
        descriptors: Vec<Descriptor>,
    ) -> Arc<Translated> {
        Arc::new(Translated {
            stage,
            spirv,
            descriptors,
            loaded_generics: 0,
            stored_generics: 0,
            stores: [0; 8],
            frag_colors: 1,
            frag_color_components: u32::MAX,
            cbuf_used_sizes: [0; 18],
            abi_version: crate::shader::ABI_VERSION,
            spec_constants: Vec::new(),
            push_fields: 0,
            texture_pool_bindings: 0,
        })
    }

    #[test]
    fn index_binding_preserves_the_selected_range_without_wrapping() {
        for (kind, width) in [
            (vk::IndexType::UINT8_KHR, 1),
            (vk::IndexType::UINT16, 2),
            (vk::IndexType::UINT32, 4),
        ] {
            let limit = u64::from(u32::MAX - 4);
            for start in [0, 1, 256, limit, limit + 1, 1 << 32, 1 << 49] {
                let offset = start * width;
                let (base, first) = super::index_binding(offset, kind, 4);
                assert_eq!(base + u64::from(first) * width, offset);
                assert!(first.checked_add(4).is_some());
                assert_eq!(base, if start <= limit { 0 } else { offset });
            }
        }
    }

    #[test]
    fn draw_index_ranges_are_checked_before_upload() {
        use ash::vk::Handle;
        for (kind, width) in [
            (vk::IndexType::UINT8_KHR, 1),
            (vk::IndexType::UINT16, 2),
            (vk::IndexType::UINT32, 4),
        ] {
            let buffer = vk::Buffer::from_raw(1);
            let shared = |offset, bytes| Indices::Shared {
                buffer,
                offset,
                bytes,
                kind,
            };
            let guest = |address, bytes| Indices::Guest {
                address,
                bytes,
                kind,
            };
            let length = 6 * width;
            assert!(matches!(shared(16, length).plan(2, 4, true),
                Ok(IndexPlan::Shared(b, at, ty)) if b == buffer && at == 16 + 2 * width && ty == kind));
            assert!(matches!(guest(3, length).plan(2, 4, true),
                Ok(IndexPlan::Guest(at, size, ty)) if at == 3 + 2 * width && size == width * 4 && ty == kind));
            for input in [
                shared(16, length - 1),
                guest(3, length - 1),
                shared(u64::MAX - 3, length),
                guest(u64::MAX - 3, length),
            ] {
                assert!(input.plan(2, 4, true).is_err());
            }
            assert!(guest(0, length).plan(u32::MAX, 2, true).is_err());
            assert_eq!(shared(1, length).plan(0, 1, true).is_ok(), width == 1);
            assert_eq!(guest(3, length).plan(0, 1, false).is_ok(), width != 1);
        }
        for (input, width) in [
            (Indices::U16((0..16).collect()), 2),
            (Indices::U32((0..16).collect()), 4),
        ] {
            let Ok(IndexPlan::Upload(bytes, _)) = input.plan(1, 2, false) else {
                panic!("expected selected indices")
            };
            assert_eq!(bytes, &(width..3 * width).collect::<Vec<_>>());
            assert!(input.plan(1, 16 / u32::from(width), false).is_err());
        }
    }

    #[test]
    fn rescaling_preserves_texture_word_boundaries_and_skips_excess_bindings() {
        let mut bits = (0..130).map(|i| matches!(i, 0 | 31 | 32 | 63 | 64 | 127 | 128));
        let bytes = super::rescaling_constants(&mut bits, 0.5);
        assert_eq!(bits.next(), Some(true));
        let mut expected = [0u8; 32];
        for i in [0, 4, 8] {
            expected[i] = 1;
        }
        for i in [3, 7, 15] {
            expected[i] = 0x80;
        }
        expected[24..28].copy_from_slice(&0.5f32.to_le_bytes());
        assert_eq!(bytes, expected);
        expected[..16].fill(0);
        assert_eq!(
            super::rescaling_constants(std::iter::empty(), 0.5),
            expected
        );
    }

    #[test]
    fn dynamic_offsets_follow_binding_order_across_stages() {
        assert!(super::uniform_slots(&[]).is_empty());
        // Different stages can interleave and leave gaps.
        let slots = super::uniform_slots(&[19, 2, 0, u32::MAX, 5]);
        let mut offsets = [0; 5];
        for (slot, offset) in slots.into_iter().zip([256, 512, 768, 1024, 1280]) {
            offsets[slot] = offset;
        }
        assert_eq!(offsets, [768, 512, 1280, 256, 1024]);
    }

    #[test]
    fn stream_reservation_uses_the_selected_source() {
        let mut stream = VertexStream {
            data: vec![0; 4096],
            guest: Some((0x1000, 16)),
            ..Default::default()
        };
        assert_eq!(stream.upload_len(false), 4096);
        assert_eq!(stream.upload_len(true), 16);
        stream.guest = Some((0x1000, 0));
        assert_eq!(stream.upload_len(true), 4096);
        stream.guest = None;
        assert_eq!(stream.upload_len(true), 4096);
    }

    #[test]
    fn a_triangle_draws_with_a_uniform_color() {
        triangle(false, false, 0);
    }

    #[test]
    #[ignore = "manual indexed draw recording benchmark"]
    fn indexed_draw_recording_cost() {
        triangle(true, false, 0);
    }

    #[test]
    #[ignore = "manual vertex table upload benchmark"]
    fn vertex_table_recording_cost() {
        triangle(true, true, 0);
    }

    #[test]
    fn cached_texture_slots_follow_sampler_and_target_changes() {
        triangle(false, false, 5);
    }

    #[test]
    #[ignore = "manual texture descriptor recording benchmark"]
    fn texture_descriptor_recording_cost() {
        triangle(true, false, 5);
    }

    fn triangle(benchmark: bool, pulled: bool, texture_count: u32) {
        let Ok(gpu) = Gpu::new() else {
            assert!(!benchmark, "benchmark requires Vulkan");
            return; // No device (CI).
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer.set_resolution_scale(crate::renderer::Scale::new(2, 1).unwrap());
        renderer.keep_unscaled(7).unwrap();
        let vertex = spirv(
            "struct Rescaling { words: array<vec4<f32>, 2>, };
            var<immediate> scaling: Rescaling;
            @vertex fn main(@location(0) position: vec2<f32>) -> @builtin(position) vec4<f32> {
                return vec4<f32>(position * scaling.words[1].z, 0.0, 1.0);
            }",
            naga::ShaderStage::Vertex,
        );
        let mixed_bindings = !benchmark && texture_count != 0;
        let fragment = "@group(0) @binding(0) var<uniform> color: vec4<f32>;
            @group(0) @binding(3) var<uniform> tint: vec4<f32>;
            struct Abi { words: array<vec4<u32>, 8>, };
            var<immediate> abi: Abi;
            @fragment fn main() -> @location(0) vec4<f32> {
                let blue = max(color.b, f32(abi.words[7].z) / 255.0);
                return vec4<f32>(color.r, tint.g * factor, blue, tint.a);
            }";
        let factor = if mixed_bindings {
            "@group(0) @binding(1) var<storage, read> factor: f32;"
        } else {
            "const factor: f32 = 1.0;"
        };
        let fragment = spirv(
            &format!("{factor}\n{fragment}"),
            naga::ShaderStage::Fragment,
        );
        let uniform = Descriptor {
            kind: 0,
            binding: 0,
            count: 1,
            index: 3,
            ..Default::default()
        };
        let mut fragment = translated(
            Stage::Fragment,
            fragment,
            vec![
                Descriptor {
                    binding: 3,
                    index: 4,
                    ..uniform
                },
                uniform,
            ],
        );
        let has_pool = renderer.gpu.texture_pool_layout.is_some();
        let fragment_data = Arc::get_mut(&mut fragment).unwrap();
        // Extra layout bindings exercise descriptor preparation independently
        // of fragment shader sampling cost.
        let mut textures = crate::FastMap::default();
        for binding in 4..4 + texture_count {
            fragment_data.descriptors.push(Descriptor {
                kind: DescriptorKind::Texture as u32,
                binding,
                count: 1,
                texture_type: 2,
                ..Default::default()
            });
            let source = TextureSource::Upload {
                key: 1000 + u64::from(binding),
                generation: 1,
                width: 1,
                height: 1,
                shape: ImageShape::D2 { layers: 1 },
                format: vk::Format::R8G8B8A8_UNORM,
                texels: Arc::new(vec![binding as u8; 4]),
                levels: Arc::from([UploadRegion {
                    level: 0,
                    layer: 0,
                    width: 1,
                    height: 1,
                    depth: 1,
                    offset: 0,
                }]),
            };
            textures.insert((1, binding), (source, Sampler::default()));
        }
        let mut storage = crate::FastMap::default();
        if mixed_bindings {
            // Interleave both kinds of buffer with sampled and texel views.
            fragment_data.descriptors.swap(1, 2);
            fragment_data.descriptors.insert(
                4,
                Descriptor {
                    kind: DescriptorKind::StorageBuffer as u32,
                    binding: 1,
                    count: 1,
                    flags: 2,
                    ..Default::default()
                },
            );
            storage.insert((1, 1), 0.5_f32.to_le_bytes().to_vec());
            fragment_data.descriptors.insert(
                6,
                Descriptor {
                    kind: DescriptorKind::TextureBuffer as u32,
                    binding: 2,
                    count: 1,
                    ..Default::default()
                },
            );
            textures.insert((1, 2), textures[&(1, 4)].clone());
        }
        fragment_data.texture_pool_bindings = u32::from(has_pool);
        fragment_data.push_fields =
            echora_shader_abi::PUSH_PAGE_TABLE | echora_shader_abi::PUSH_PAGE_TABLE_READ_ONLY;
        let program = renderer
            .create_program(vec![translated(Stage::Vertex, vertex, vec![]), fragment])
            .unwrap();
        renderer
            .target(7, 4, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        renderer
            .clear_color(7, None, vk::ClearColorValue { float32: [0.0; 4] })
            .unwrap();
        // A triangle covering the left half: (-1,-1), (0,-1)... in NDC.
        let positions: [f32; 8] = [-1.0, -1.0, 0.0, -1.0, -1.0, 1.0, 0.0, 1.0];
        let tint: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
        let red_only = [Blend {
            write_mask: vk::ColorComponentFlags::R,
            ..Blend::default()
        }];
        let blend = [Blend::default()];
        let make_uniforms = |color: Option<[f32; 4]>| {
            let bytes = |rgba: [f32; 4]| rgba.into_iter().flat_map(f32::to_le_bytes).collect();
            let mut uniforms = crate::FastMap::from_iter([((1, 3), bytes(tint))]);
            if let Some(color) = color {
                uniforms.insert((1, 0), bytes(color));
            }
            uniforms
        };
        let black = make_uniforms(Some([0.0; 4]));
        let red = make_uniforms(Some([1.0, 0.0, 0.0, 0.0]));
        let blue = make_uniforms(Some([0.0, 0.0, 1.0, 0.0]));
        let tint_only = make_uniforms(None);
        let guest_uniform = crate::FastMap::from_iter([((1, 0), (0x1000, 4))]);
        let mut draw = Draw {
            program: &program,
            colors: &[7],
            color_levels: &[0],
            color_layers: &[0],
            color_formats: &[],
            depth: None,
            depth_level: 0,
            depth_layer: 0,
            attributes: vec![VertexAttribute {
                location: 0,
                stream: 0,
                offset: 0,
                format: vk::Format::R32G32_SFLOAT,
            }],
            streams: vec![VertexStream {
                stride: 8,
                divisor: 0,
                data: positions
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
                guest: None,
            }],
            indices: Indices::None,
            count: 4,
            first: 0,
            base_vertex: 0,
            instances: 1,
            first_instance: 0,
            uniforms: &black,
            guest_uniforms: &crate::FastMap::default(),
            read_guest: None,
            textures: &textures,
            pool: Default::default(),
            storage: &storage,
            storage_in_place: &crate::FastMap::default(),
            uniforms_in_place: &crate::FastMap::default(),
            fixed: Fixed {
                topology: vk::PrimitiveTopology::TRIANGLE_STRIP,
                primitive_restart: false,
                cull: vk::CullModeFlags::NONE,
                front_face: vk::FrontFace::COUNTER_CLOCKWISE,
                polygon_mode: vk::PolygonMode::FILL,
                depth_test: false,
                depth_write: false,
                depth_compare: vk::CompareOp::ALWAYS,
                viewport: [0.0, 0.0, 4.0, 4.0, 0.0, 1.0],
                scissor: [0, 0, 4, 4],
                stencil: None,
                depth_minus_one_to_one: false,
                depth_bias: None,
                depth_bias_d24: false,
                alpha_to_coverage: false,
                logic_op: None,
                blend_constants: [0.0; 4],
            },
            blends: &blend,
            mesh: None,
            page_table: Default::default(),
            vertex_fetch: Vec::new(),
        };
        let indices = renderer
            .host_buffer(32, vk::BufferUsageFlags::INDEX_BUFFER)
            .unwrap();
        indices.write(0, &[0, 0, 1, 0, 2, 0, 3, 0]);
        draw.indices = Indices::Shared {
            buffer: indices.buffer,
            offset: 0,
            bytes: 32,
            kind: vk::IndexType::UINT16,
        };
        if pulled {
            assert!(renderer.gpu.buffer_device_address);
            verify_pulled_vertex_positions(&mut renderer, draw, true);
            indices.destroy(&renderer.gpu.device);
            renderer.destroy_program(program).unwrap();
            return;
        }
        if benchmark {
            let buffer = std::env::var_os("ECHORA_BENCH_SHARED_UNIFORMS").map(|_| {
                renderer
                    .host_buffer(512, vk::BufferUsageFlags::UNIFORM_BUFFER)
                    .unwrap()
            });
            let shared;
            if let Some(source) = &buffer {
                source.write(0, &black[&(1, 0)]);
                source.write(256, &black[&(1, 3)]);
                shared = crate::FastMap::from_iter([
                    ((1, 0), (source.buffer, 0, 16)),
                    ((1, 3), (source.buffer, 256, 16)),
                ]);
                draw.uniforms_in_place = &shared;
            }
            let alternate = std::env::var_os("ECHORA_BENCH_INDEX_OFFSETS").is_some();
            if alternate {
                indices.write(16, &[0, 0, 1, 0, 2, 0, 3, 0]);
            }
            for pass in 0..11 {
                renderer.draw(&draw).unwrap();
                let start = std::time::Instant::now();
                for i in 0..1024 {
                    if alternate {
                        draw.first = (i & 1) * 8;
                    }
                    renderer.draw(&draw).unwrap();
                }
                let elapsed = start.elapsed();
                renderer.flush().unwrap();
                if pass > 0 {
                    println!("record ns/draw {}", elapsed.as_nanos() / 1024);
                }
            }
            if let Some(buffer) = buffer {
                buffer.destroy(&renderer.gpu.device);
            }
            indices.destroy(&renderer.gpu.device);
            renderer.destroy_program(program).unwrap();
            return;
        }
        if texture_count != 0 {
            renderer
                .target(8, 16, 16, vk::Format::R8G8B8A8_UNORM)
                .unwrap();
            renderer
                .clear_color(8, None, vk::ClearColorValue { float32: [0.0; 4] })
                .unwrap();
            renderer.draw(&draw).unwrap();
            assert_eq!(renderer.graphics.rescaling.unwrap()[0], 0);
            // Replace slot 2 while another upload changes its sampler.
            let mut mixed = textures.clone();
            mixed.get_mut(&(1, 6)).unwrap().0 = TextureSource::Target(8);
            let sampler = &mut mixed.get_mut(&(1, 5)).unwrap().1;
            sampler.mag_filter = vk::Filter::NEAREST;
            sampler.min_filter = vk::Filter::NEAREST;
            sampler.lod[2] = 0.5;
            draw.textures = &mixed;
            renderer.draw(&draw).unwrap();
            assert_eq!(renderer.graphics.rescaling.unwrap()[0], 1 << 2);
            {
                let memo = program.texture_memo.lock().unwrap();
                assert_eq!(memo.len(), 6);
                assert!(memo[3].is_none());
                assert_eq!(memo[1].as_ref().unwrap().sampler, mixed[&(1, 5)].1);
            }
            draw.textures = &textures;
            renderer.draw(&draw).unwrap();
            assert_eq!(renderer.graphics.rescaling.unwrap()[0], 0);
            assert_eq!(
                program.texture_memo.lock().unwrap()[1]
                    .as_ref()
                    .unwrap()
                    .sampler,
                textures[&(1, 5)].1
            );
            assert_eq!(
                renderer.read_target(7).unwrap()[0],
                [0.0, 128.0 / 255.0, 0.0, 1.0]
            );
            indices.destroy(&renderer.gpu.device);
            renderer.destroy_program(program).unwrap();
            return;
        }
        // Without a reader even a huge guest range uses the local positions.
        draw.streams[0].guest = Some((0x1000, 128 << 20));
        renderer.draw(&draw).unwrap();
        let allocated = renderer.descriptor_usage();
        draw.streams[0].guest = None;
        renderer.draw(&draw).unwrap();

        draw.fixed.scissor = [0, 0, 1, 4];
        draw.blends = &red_only;
        draw.uniforms = &red;
        renderer.draw(&draw).unwrap();
        let stats = renderer.take_stats();
        if !program.dynamic_uniforms.is_empty() {
            assert_eq!(stats["stat: dynamic graphics descriptor sets reused"], 2);
            assert_eq!(allocated.0, 1);
            assert_eq!(renderer.descriptor_usage(), allocated);
        }
        if has_pool {
            assert_eq!(stats["stat: graphics texture pool binds"], 1);
        }
        assert_eq!(stats["stat: graphics vertex input sets"], 1);
        assert_eq!(stats["stat: graphics index binds"], 1);
        assert_eq!(stats["stat: graphics rescaling pushes"], 1);
        assert_eq!(stats["stat: graphics ABI pushes"], 1);
        let texels = renderer.read_target(7).unwrap();
        // The red-only write reaches the first column, retaining green.
        assert_eq!(texels[0], [1.0, 1.0, 0.0, 1.0]);
        assert_eq!(texels[4 + 1], [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(texels[3], [0.0; 4]);

        // This draw starts a new batch with the same raster and blend state.
        draw.uniforms = &black;
        renderer.draw(&draw).unwrap();
        let stats = renderer.take_stats();
        if !program.dynamic_uniforms.is_empty() {
            assert!(!stats.contains_key("stat: dynamic graphics descriptor sets reused"));
        }
        if has_pool {
            assert_eq!(stats["stat: graphics texture pool binds"], 1);
        }
        assert_eq!(stats["stat: graphics vertex input sets"], 1);
        assert_eq!(stats["stat: graphics index binds"], 1);
        assert_eq!(stats["stat: graphics rescaling pushes"], 1);
        assert_eq!(stats["stat: graphics ABI pushes"], 1);
        let texels = renderer.read_target(7).unwrap();
        assert_eq!(texels[0], [0.0, 1.0, 0.0, 1.0]);

        // The same bytes at offset 16 form a degenerate 16-bit strip
        // and a full 32-bit strip. Then change only the buffer.
        indices.write(16, words_as_bytes(&[0, 1, 2, 3]));
        let other = renderer
            .host_buffer(32, vk::BufferUsageFlags::INDEX_BUFFER)
            .unwrap();
        other.write(16, &[0; 16]);
        for (buffer, offset, kind) in [
            (indices.buffer, 0, vk::IndexType::UINT16),
            (indices.buffer, 16, vk::IndexType::UINT16),
            (indices.buffer, 16, vk::IndexType::UINT32),
            (other.buffer, 16, vk::IndexType::UINT32),
        ] {
            draw.indices = Indices::Shared {
                bytes: 32 - offset,
                buffer,
                offset,
                kind,
            };
            renderer.draw(&draw).unwrap();
        }
        assert_eq!(renderer.take_stats()["stat: graphics index binds"], 3);
        renderer.flush().unwrap();
        // The strip at 0 covers the first column. The degenerate strip
        // at 16 must leave it black even though both share one binding.
        for (offset, color) in [(0, &black), (16, &red)] {
            draw.uniforms = color;
            draw.indices = Indices::Shared {
                buffer: indices.buffer,
                offset,
                bytes: 32 - offset,
                kind: vk::IndexType::UINT16,
            };
            renderer.draw(&draw).unwrap();
        }
        assert_eq!(renderer.take_stats()["stat: graphics index binds"], 1);
        assert_eq!(renderer.read_target(7).unwrap()[0], [0.0, 1.0, 0.0, 1.0]);
        // Four u32 indices at the exact end of a shared buffer. If
        // first is applied twice, the draw would read past the allocation.
        draw.indices = Indices::Shared {
            buffer: indices.buffer,
            offset: 0,
            bytes: 32,
            kind: vk::IndexType::UINT32,
        };
        draw.first = 4;
        draw.uniforms = &red;
        draw.blends = &blend;
        renderer.draw(&draw).unwrap();
        assert_eq!(renderer.read_target(7).unwrap()[0], [1.0, 1.0, 0.0, 1.0]);
        draw.first = 0;
        other.destroy(&renderer.gpu.device);
        draw.indices = Indices::None;
        indices.destroy(&renderer.gpu.device);
        draw.blends = &blend;
        draw.uniforms = &blue;
        renderer.draw(&draw).unwrap();
        let texels = renderer.read_target(7).unwrap();
        assert_eq!(texels[0], [0.0, 1.0, 1.0, 1.0]);

        // Repeat a guest upload, then change its color at the same address
        // without submitting. The earlier draws must retain the first color.
        let uniforms =
            [12, 512].map(|length| crate::FastMap::from_iter([((1, 0), (0x1000, length))]));
        let color = std::cell::Cell::new([0u8; 512]);
        let read_color = |_, out: &mut [u8]| {
            out.copy_from_slice(&color.get()[..out.len()]);
            Ok(())
        };
        draw.uniforms = &tint_only;
        draw.read_guest = Some(&read_color);
        let original = draw.fixed.scissor;
        // Reverse the colors for the second binding so stale pixels cannot pass.
        let yellow = [1.0, 1.0, 0.0, 1.0];
        let cyan = [0.0, 1.0, 1.0, 1.0];
        for (binding, channels, first, last) in [
            (&uniforms[0], [8, 8, 0], cyan, yellow),
            (&uniforms[1], [0, 0, 8], yellow, cyan),
        ] {
            draw.guest_uniforms = binding;
            for (row, channel) in channels.into_iter().enumerate() {
                let mut bytes = [0u8; 512];
                bytes[channel..channel + 4].copy_from_slice(&1.0f32.to_le_bytes());
                color.set(bytes);
                draw.fixed.scissor = [0, row as i32, 1, 1];
                renderer
                    .draw_checking_uniforms(&draw, &|_, previous| {
                        previous == &color.get()[..previous.len()]
                    })
                    .unwrap();
            }
            let pixels = renderer.read_target(7).unwrap();
            assert_eq!(pixels[0], first);
            assert_eq!(pixels[4], first);
            assert_eq!(pixels[8], last);
        }
        draw.fixed.scissor = original;

        // Bind only the red word. The blue word from the previous upload
        // must be cleared before the shader reads the full vector.
        draw.uniforms = &tint_only;
        draw.guest_uniforms = &guest_uniform;
        let read_guest = |address, data: &mut [u8]| {
            assert_eq!(address, 0x1000);
            data.copy_from_slice(&1.0f32.to_le_bytes());
            Ok(())
        };
        draw.read_guest = Some(&read_guest);
        renderer.draw(&draw).unwrap();
        let texels = renderer.read_target(7).unwrap();
        assert_eq!(texels[0], [1.0, 1.0, 0.0, 1.0]);

        renderer
            .clear_color(7, None, vk::ClearColorValue { float32: [0.0; 4] })
            .unwrap();
        // A GPU producer writes red and blue, but only red is bound.
        // A direct vector load or an oversized transfer would show blue.
        let source = renderer
            .host_buffer(
                16,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .unwrap();
        let commands = renderer.commands().unwrap();
        // SAFETY: recording outside a pass into the live 16-byte source.
        unsafe {
            renderer
                .device()
                .cmd_fill_buffer(commands, source.buffer, 0, 16, 1.0f32.to_bits())
        };
        let shared = crate::FastMap::from_iter([((1, 0), (source.buffer, 0, 4))]);
        let previous = draw.uniforms_in_place;
        draw.uniforms_in_place = &shared;
        draw.read_guest = Some(&|_, _| panic!("GPU uniform read on CPU"));
        renderer.take_stats();
        let serial = renderer.recorded_serial();
        renderer.draw(&draw).unwrap();
        assert_eq!(renderer.recorded_serial(), serial);
        assert_eq!(renderer.take_stats()["stat: padded GPU uniform copies"], 1);
        assert_eq!(renderer.read_target(7).unwrap()[0], [1.0, 1.0, 0.0, 1.0]);
        draw.uniforms_in_place = previous;
        draw.read_guest = Some(&read_guest);
        source.destroy(&renderer.gpu.device);

        renderer.take_stats();
        renderer.draw(&draw).unwrap();
        // A page change alone updates the ABI. A later stream stride
        // change alone updates vertex input without another ABI push.
        draw.page_table.first_page = 255;
        renderer.draw(&draw).unwrap();
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: graphics ABI pushes"], 2);
        assert_eq!(stats["stat: graphics rescaling pushes"], 1);
        assert_eq!(stats["stat: graphics vertex input sets"], 1);

        let stream = &mut draw.streams[0];
        stream.data = stream
            .data
            .chunks_exact(8)
            .flat_map(|position| position.iter().copied().chain([0; 8]))
            .collect();
        stream.stride = 16;
        renderer.draw(&draw).unwrap();
        renderer.draw(&draw).unwrap();
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: graphics vertex input sets"], 1);
        assert!(!stats.contains_key("stat: graphics ABI pushes"));
        assert!(!stats.contains_key("stat: graphics rescaling pushes"));

        // Changing the first instance and restoring it each need a push.
        // Repeating the same value must leave the block alone.
        for first in [1, 1, 0] {
            draw.first_instance = first;
            renderer.draw(&draw).unwrap();
        }
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: graphics ABI pushes"], 2);
        assert!(!stats.contains_key("stat: graphics rescaling pushes"));
        assert!(!stats.contains_key("stat: graphics vertex input sets"));

        let serial = renderer.recorded_serial();
        renderer.guest_barrier(0x12).unwrap();
        renderer.draw(&draw).unwrap();
        assert_eq!(renderer.recorded_serial(), serial);
        let stats = renderer.take_stats();
        assert!(!stats.contains_key("stat: graphics vertex input sets"));

        let alternate = renderer.create_program(program.stages.clone()).unwrap();
        draw.program = &alternate;
        // The new program needs its first set after uploading the uniforms.
        // Even an unexpected pool failure must keep both draws in this slot.
        draw.fixed.scissor = [0, 1, 1, 1];
        draw.uniforms = &blue;
        renderer.simulate_full_descriptor_pool();
        renderer.draw(&draw).unwrap();
        assert_eq!(renderer.recorded_serial(), serial);
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: descriptor pool full mid-draw"], 1);
        assert!(!stats.contains_key("stat: graphics vertex input sets"));
        assert_eq!(stats["stat: graphics ABI pushes"], 1);
        assert_eq!(stats["stat: graphics rescaling pushes"], 1);
        draw.program = &program;
        draw.uniforms = &tint_only;
        draw.fixed.scissor = [0, 2, 1, 1];
        renderer.draw(&draw).unwrap();
        assert_eq!(renderer.recorded_serial(), serial);
        if !program.dynamic_uniforms.is_empty() {
            assert_eq!(
                renderer.take_stats()["stat: dynamic graphics descriptor sets reused"],
                1
            );
        }
        draw.fixed.scissor = [0, 0, 1, 4];
        let texels = renderer.read_target(7).unwrap();
        assert_eq!(texels[0], [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(texels[4], [0.0, 1.0, 1.0, 1.0]);
        assert_eq!(texels[8], [1.0, 1.0, 1.0, 1.0]);

        // An empty draw leaves both the image and the command buffer alone.
        draw.uniforms = &black;
        draw.instances = 0;
        let serial = renderer.recorded_serial();
        assert!(renderer.draw(&draw).unwrap().is_empty());
        assert_eq!(renderer.recorded_serial(), serial);
        draw.indices = Indices::U16(vec![0, 0, 1, 0, 2, 0, 3, 0]);
        assert!(renderer.draw(&draw).unwrap().is_empty());
        assert_eq!(renderer.recorded_serial(), serial);
        draw.instances = 1;
        draw.count = 0;
        assert!(renderer.draw(&draw).unwrap().is_empty());
        assert_eq!(renderer.recorded_serial(), serial);
        assert_eq!(renderer.read_target(7).unwrap(), texels);

        // One index beyond the supplied data must fail before recording.
        draw.count = 4;
        draw.first = 1;
        let serial = renderer.recorded_serial();
        assert!(renderer.draw(&draw).is_err());
        assert_eq!(renderer.recorded_serial(), serial);
        draw.first = 0;
        draw.uniforms = &blue;
        let no_guest_uniforms = crate::FastMap::default();
        draw.guest_uniforms = &no_guest_uniforms;
        let read_indices = |address, bytes: &mut [u8]| {
            let width = match address {
                0x2000 => 2,
                0x3000 => 4,
                _ => panic!("unexpected guest index address {address:#x}"),
            };
            assert_eq!(bytes.len(), 4 * width);
            for (source, destination) in (0u32..4).zip(bytes.chunks_exact_mut(width)) {
                destination.copy_from_slice(&source.to_le_bytes()[..width]);
            }
            Ok(())
        };
        draw.read_guest = Some(&read_indices);
        for (first, address, bytes, kind) in [
            (0, 0x2000, 8, vk::IndexType::UINT16),
            (2, 0x1ffc, 12, vk::IndexType::UINT16),
            (4, 0x2ff0, 128 << 20, vk::IndexType::UINT32),
            (0, 0x3000, 16, vk::IndexType::UINT32),
        ] {
            draw.first = first;
            renderer
                .clear_color(7, None, vk::ClearColorValue { float32: [0.0; 4] })
                .unwrap();
            draw.indices = Indices::Guest {
                address,
                bytes,
                kind,
            };
            renderer.draw(&draw).unwrap();
            let texels = renderer.read_target(7).unwrap();
            assert_eq!(texels[0], [0.0, 1.0, 1.0, 1.0]);
            assert_eq!(texels[3], [0.0; 4]);
        }

        draw.first = 0;
        let mut partial_stage = program.stages[1].as_ref().clone();
        partial_stage.frag_color_components = 0xc;
        let partial = renderer
            .create_program(vec![program.stages[0].clone(), Arc::new(partial_stage)])
            .unwrap();
        let red_and_blue = [Blend {
            write_mask: vk::ColorComponentFlags::R | vk::ColorComponentFlags::B,
            ..Blend::default()
        }];
        draw.program = &partial;
        let saved_indices = std::mem::replace(&mut draw.indices, Indices::None);
        draw.uniforms = &blue;
        draw.fixed.scissor = [0, 0, 4, 4];
        for (blends, alpha) in [(&blend, 1.0), (&red_and_blue, 0.0)] {
            renderer
                .clear_color(
                    7,
                    None,
                    vk::ClearColorValue {
                        float32: [1.0, 0.0, 0.0, 0.0],
                    },
                )
                .unwrap();
            draw.blends = blends;
            renderer.draw(&draw).unwrap();
            assert_eq!(renderer.read_target(7).unwrap()[0], [1.0, 0.0, 1.0, alpha]);
        }

        draw.program = &program;
        draw.indices = saved_indices;
        draw.blends = &blend;

        let keep_destination = (
            vk::BlendFactor::ZERO,
            vk::BlendFactor::ONE,
            vk::BlendOp::ADD,
        );
        let masked = [Blend {
            enable: true,
            color: keep_destination,
            alpha: keep_destination,
            write_mask: vk::ColorComponentFlags::G,
        }];
        let add = (vk::BlendFactor::ONE, vk::BlendFactor::ONE, vk::BlendOp::ADD);
        let additive = [Blend {
            enable: true,
            color: add,
            alpha: add,
            ..Blend::default()
        }];
        if renderer.gpu.logic_op {
            renderer
                .clear_color(
                    7,
                    None,
                    vk::ClearColorValue {
                        float32: [0.0, 1.0, 1.0, 1.0],
                    },
                )
                .unwrap();
            draw.fixed.logic_op = Some(vk::LogicOp::XOR);
            draw.fixed.scissor = [0, 0, 1, 4];
            draw.blends = &masked;
            renderer.draw(&draw).unwrap();

            draw.fixed.logic_op = None;
            draw.fixed.scissor = [1, 0, 1, 4];
            draw.uniforms = &red;
            draw.blends = &additive;
            renderer.draw(&draw).unwrap();
            let texels = renderer.read_target(7).unwrap();
            assert_eq!(texels[0], [0.0, 0.0, 1.0, 1.0]);
            assert_eq!(texels[1], [1.0, 1.0, 1.0, 1.0]);
            assert_eq!(
                renderer.take_stats()["stat: color logic operation draws"],
                1
            );
        }

        draw.blends = &blend;
        draw.uniforms = &blue;
        if renderer.gpu.buffer_device_address {
            let scissor = draw.fixed.scissor;
            draw.fixed.scissor = [0, 0, 4, 4];
            verify_deferred_queries(&mut renderer, &draw);
            verify_completed_counts(&mut renderer, &draw);
            draw.fixed.scissor = scissor;
            verify_pulled_vertex_positions(&mut renderer, draw, false);
        }
        renderer.destroy_program(partial).unwrap();
        renderer.destroy_program(alternate).unwrap();
        renderer.destroy_program(program).unwrap();
    }

    fn verify_deferred_queries(renderer: &mut Renderer, draw: &Draw<'_>) {
        renderer.flush().unwrap();
        let (buffer, _) = renderer.resident_buffer(98, 96).unwrap();
        // Enable counting during a pass begun without a query pool.
        renderer.draw(draw).unwrap();
        assert!(renderer.pass_open());
        renderer.samples_reset().unwrap();
        renderer.samples_report(buffer, 0, 10).unwrap();
        assert_eq!(renderer.sample_queries_used(), 0);
        renderer.draw(draw).unwrap();
        renderer.samples_report(buffer, 16, 11).unwrap();
        renderer.samples_report(buffer, 32, 12).unwrap();
        assert_eq!(renderer.sample_queries_used(), 1);
        renderer.draw(draw).unwrap();
        assert_eq!(renderer.sample_queries_used(), 2);
        renderer.flush().unwrap();

        // The first report carries the preceding total. A reset followed
        // by a report starts at zero even though it has no query either.
        renderer.samples_report(buffer, 48, 13).unwrap();
        renderer.samples_reset().unwrap();
        renderer.samples_report(buffer, 64, 14).unwrap();
        assert_eq!(renderer.sample_queries_used(), 0);
        renderer.draw(draw).unwrap();
        renderer.samples_report(buffer, 80, 15).unwrap();
        assert_eq!(renderer.sample_queries_used(), 1);
        let token = renderer.read_resident(98, 0, 96).unwrap();
        renderer.flush().unwrap();
        let data = renderer.take_reads(&[token]);
        for (i, expected) in [0, 8, 8, 16, 0, 8].into_iter().enumerate() {
            let pair = &data[&token][16 * i..16 * i + 16];
            let actual = u64::from_le_bytes(pair[..8].try_into().unwrap());
            if renderer.gpu.occlusion_query_precise {
                assert_eq!(actual, expected);
            } else {
                assert_eq!(actual == 0, expected == 0);
            }
            assert_eq!(pair[8..], (10 + i as u64).to_le_bytes());
        }
    }

    // A strip covering the left half of a 4x4 single-sample target.
    fn verify_completed_counts(renderer: &mut Renderer, draw: &Draw<'_>) {
        renderer.flush().unwrap();
        let (buffer, _) = renderer.resident_buffer(97, 64).unwrap();
        renderer.samples_reset().unwrap();
        assert_eq!(renderer.sample_queries_used(), 0);
        renderer.draw(draw).unwrap();
        let first = renderer
            .tracked_sample_report(buffer, 0, 10)
            .unwrap()
            .unwrap();
        renderer.end_pass();
        renderer.draw(draw).unwrap();
        let second = renderer
            .tracked_sample_report(buffer, 16, 11)
            .unwrap()
            .unwrap();
        // The following zero report supersedes this store, but both
        // history entries must survive the same resolve.
        let replaced = renderer
            .tracked_sample_report(buffer, 32, 99)
            .unwrap()
            .unwrap();
        renderer.samples_reset().unwrap();
        let empty = renderer
            .tracked_sample_report(buffer, 32, 12)
            .unwrap()
            .unwrap();
        // Only the two draws required queries. A pass change, reporting,
        // and resetting without any more draws need no additional ones.
        assert_eq!(renderer.sample_queries_used(), 2);
        assert_eq!(renderer.completed_sample_count(first), None);
        let token = renderer.read_resident(97, 0, 48).unwrap();
        renderer.flush().unwrap();
        let data = renderer.take_reads(&[token]);
        assert_eq!(
            renderer.completed_sample_count(replaced),
            renderer.completed_sample_count(second)
        );
        // The fence is complete, but the slot has yet to be reused.
        for (report, pair) in [first, second, empty]
            .into_iter()
            .zip(data[&token].chunks_exact(16))
        {
            assert_eq!(
                renderer.completed_sample_count(report),
                Some(u64::from_le_bytes(pair[..8].try_into().unwrap()))
            );
        }
        for _ in 0..=crate::renderer::SLOTS {
            renderer.recording_commands().unwrap();
            renderer.flush().unwrap();
        }
        for (i, (report, count)) in [(first, 8), (second, 16), (empty, 0)]
            .into_iter()
            .enumerate()
        {
            let pair = &data[&token][16 * i..16 * i + 16];
            let actual = u64::from_le_bytes(pair[..8].try_into().unwrap());
            assert_eq!(renderer.completed_sample_count(report), Some(actual));
            assert_eq!(pair[8..], (10 + i as u64).to_le_bytes());
            if renderer.gpu.occlusion_query_precise {
                assert_eq!(actual, count);
            } else {
                assert_eq!(actual == 0, count == 0);
            }
            if renderer.supports_conditions() {
                let at = (16 * i) as u64;
                assert!(!renderer.set_sample_condition(buffer, at, true, None));
                assert_eq!(
                    renderer.set_sample_condition(buffer, at, true, Some(report)),
                    actual != 0
                );
                assert_eq!(
                    renderer.set_sample_condition(buffer, at, false, Some(report)),
                    actual == 0
                );
                renderer.apply_condition().unwrap();
                // Already begun. A second set of the same predicate need
                // not make a second read of the current word.
                assert!(!renderer.set_sample_condition(buffer, at, false, Some(report)));
                renderer.set_condition(None);
            }
        }
        renderer.flush().unwrap();
    }

    fn verify_pulled_vertex_positions(renderer: &mut Renderer, draw: Draw<'_>, benchmark: bool) {
        use echora_shader::compute::Layout;
        use echora_shader::decode::{Instruction, Op, Pred, Reg};
        use echora_shader_abi::{
            PAGE_SHIFT, PAGE_SIZE, VERTEX_FORMAT_ALIGNED, VERTEX_FORMAT_SPEC_BASE, VertexFormat,
            VertexLayout, VertexNumeric,
        };

        let position = [
            Instruction {
                raw: 0,
                guard: Pred::TRUE,
                op: Op::Ald {
                    d: Reg(0),
                    offset: Reg::ZERO,
                    vertex: Reg::ZERO,
                    address: 0x80,
                    count: 4,
                    patch: false,
                    output: false,
                },
                uniform: false,
            },
            Instruction {
                raw: 0,
                guard: Pred::TRUE,
                op: Op::Ast {
                    data: Reg(0),
                    offset: Reg::ZERO,
                    vertex: Reg::ZERO,
                    address: 0x70,
                    count: 4,
                    patch: false,
                },
                uniform: false,
            },
            echora_shader::decode(0x94d | 7 << 12 | 7 << 87),
        ];
        let layout = Layout {
            stage: Stage::Vertex,
            ..Layout::workgroup([1, 1, 1])
        };
        let vertex = echora_shader::compute::translate(&position, &layout).unwrap();
        let program = renderer
            .create_program(vec![Arc::new(vertex), draw.program.stages[1].clone()])
            .unwrap();
        let positions = [
            [-1.0f32, -1.0, 0.0, 1.0],
            [0.0, -1.0, 0.0, 1.0],
            [-1.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 1.0],
        ];
        let bytes = positions
            .as_flattened()
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect::<Vec<_>>();
        let mut pages = [100, 101].map(|key| {
            let (buffer, _) = renderer.resident_buffer(key, PAGE_SIZE).unwrap();
            (renderer.buffer_address(buffer).unwrap(), key)
        });
        pages.sort_unstable_by_key(|&(address, _)| std::cmp::Reverse(address));
        let guest = 0x20 << PAGE_SHIFT;
        let page_table = renderer
            .set_page_table(0x20, &pages.map(|(address, _)| address))
            .unwrap()
            .0;
        let aligned = 128;
        let crosses_page = PAGE_SIZE as usize - 3;
        let mut first = [0; PAGE_SIZE as usize];
        let mut second = [0; PAGE_SIZE as usize];
        first[crosses_page..].copy_from_slice(&bytes[..3]);
        second[..bytes.len() - 3].copy_from_slice(&bytes[3..]);
        second[aligned..aligned + bytes.len()].copy_from_slice(&bytes);
        renderer.upload_resident(pages[0].1, 0, &first).unwrap();
        renderer.upload_resident(pages[1].1, 0, &second).unwrap();
        let mut draw = Draw {
            program: &program,
            fixed: Fixed {
                scissor: [0, 0, 4, 4],
                ..draw.fixed
            },
            attributes: Vec::new(),
            streams: Vec::new(),
            indices: Indices::None,
            count: 4,
            first: 0,
            page_table,
            vertex_fetch: vec![echora_shader_abi::VertexAttribute {
                address: guest + PAGE_SIZE + aligned as u64,
                stride: 16,
                format: VertexFormat {
                    components: 4,
                    layout: VertexLayout::Bits32,
                    numeric: VertexNumeric::Float,
                    bgra: false,
                }
                .encode(),
                size: bytes.len() as u32,
                ..Default::default()
            }],
            ..draw
        };
        draw.page_table.first_page += 1;
        assert!(
            renderer
                .draw(&draw)
                .unwrap_err()
                .contains("stale GPU page table")
        );
        draw.page_table = page_table;
        let render = |renderer: &mut Renderer, draw: &Draw| {
            renderer
                .clear_color(7, None, vk::ClearColorValue { float32: [0.0; 4] })
                .unwrap();
            renderer.draw(draw).unwrap();
            renderer.read_target(7).unwrap()
        };
        let specialization = [vec![(
            VERTEX_FORMAT_SPEC_BASE,
            draw.vertex_fetch[0].format | u32::from(VERTEX_FORMAT_ALIGNED),
        )]];
        let aligned_program = renderer
            .create_program_specialized(program.stages.clone(), &specialization)
            .unwrap();
        draw.program = &aligned_program;
        if benchmark {
            draw.vertex_fetch.resize(7, Default::default());
            for change in [false, true] {
                for pass in 0..11 {
                    renderer.draw(&draw).unwrap();
                    let before = renderer.staged_upload_bytes;
                    let start = std::time::Instant::now();
                    for i in 0..1024 {
                        if change {
                            draw.vertex_fetch[0].size = bytes.len() as u32 + (i & 1) * 16;
                        }
                        renderer.draw(&draw).unwrap();
                    }
                    let elapsed = start.elapsed();
                    let staged = renderer.staged_upload_bytes - before;
                    renderer.flush().unwrap();
                    if pass > 0 {
                        println!(
                            "changed {change} ns {} bytes {}",
                            elapsed.as_nanos() / 1024,
                            staged / 1024
                        );
                    }
                }
            }
            renderer.destroy_program(aligned_program).unwrap();
            renderer.destroy_program(program).unwrap();
            return;
        }
        let aligned_pixels = render(renderer, &draw);
        assert_eq!(
            aligned_pixels
                .iter()
                .filter(|value| value[3] == 1.0)
                .count(),
            8
        );
        draw.program = &program;
        draw.vertex_fetch[0].address = guest + crosses_page as u64;
        assert_eq!(render(renderer, &draw), aligned_pixels);
        // A draw that only reads the page table needs no dependency on
        // the host. Keep readbacks out of both submissions.
        let barriers = |renderer: &Renderer| {
            renderer
                .stats
                .get("stat: barriers in submit_current")
                .copied()
                .unwrap_or(0)
        };
        renderer.flush().unwrap();
        let before = barriers(renderer);
        renderer.draw(&draw).unwrap();
        let table = renderer.graphics.fetch_address;
        assert_ne!(table, 0);
        let staged = renderer.staged_upload_bytes;
        draw.first_instance = 1;
        renderer.draw(&draw).unwrap();
        let repeated = renderer.staged_upload_bytes - staged;
        assert_eq!(renderer.graphics.fetch_address, table);
        // Changing only the bound length still requires a fresh table.
        let staged = renderer.staged_upload_bytes;
        draw.vertex_fetch[0].size += 16;
        renderer.draw(&draw).unwrap();
        assert_ne!(renderer.graphics.fetch_address, table);
        assert_eq!(renderer.staged_upload_bytes - staged, repeated + 32);
        renderer.flush().unwrap();
        assert!(renderer.graphics.fetch_entries.is_empty());
        assert_eq!(renderer.graphics.fetch_address, 0);
        let staged = renderer.staged_upload_bytes;
        renderer.draw(&draw).unwrap();
        assert_eq!(renderer.staged_upload_bytes - staged, repeated + 32);
        renderer.flush().unwrap();
        draw.first_instance = 0;
        draw.vertex_fetch[0].size -= 16;
        assert_eq!(barriers(renderer), before);

        // SAFETY: the physical device belongs to the live instance.
        let features = unsafe {
            renderer
                .gpu
                .instance
                .get_physical_device_features(renderer.gpu.physical)
        };
        if features.vertex_pipeline_stores_and_atomics != 0 {
            use echora_shader::decode::{Address, Space, Src};
            // Exchange the same word from every invocation. There is no
            // readback copy or debug buffer to request a host barrier.
            let value = 0x152a_7b34u32;
            let instruction = |op| Instruction {
                raw: 0,
                guard: Pred::TRUE,
                op,
                uniform: false,
            };
            let [load, store, exit] = position;
            let vertex = echora_shader::compute::translate(
                &[
                    load,
                    store,
                    instruction(Op::Mov {
                        d: Reg(4),
                        src: Src::Imm(value),
                        lanes: 15,
                    }),
                    instruction(Op::Atomic {
                        d: Reg(5),
                        space: Space::Global,
                        address: Address {
                            reg: Reg::ZERO,
                            wide: false,
                            scale: 1,
                            uniform: None,
                            offset: (0x22 << PAGE_SHIFT),
                        },
                        data: Reg(4),
                        compare: None,
                        operation: 8,
                        kind: 0,
                    }),
                    exit,
                ],
                &layout,
            )
            .unwrap();
            let writer = renderer
                .create_program(vec![Arc::new(vertex), draw.program.stages[1].clone()])
                .unwrap();
            let (output, address) = renderer
                .addressable_host_buffer(PAGE_SIZE, vk::BufferUsageFlags::STORAGE_BUFFER)
                .unwrap();
            output.write(0, &[0; 4]);
            let table = renderer
                .set_page_table(0x20, &[pages[0].0, pages[1].0, address])
                .unwrap()
                .0;
            let mut writing = Draw {
                program: &writer,
                page_table: table,
                ..draw
            };
            renderer.draw(&writing).unwrap();
            // A later read-only draw must preserve the writer's dependency.
            writing.program = &program;
            renderer.draw(&writing).unwrap();
            renderer.flush().unwrap();
            assert_eq!(barriers(renderer), before + 1);
            assert_eq!(output.read_bytes(4), value.to_le_bytes());
            renderer.draw(&writing).unwrap();
            renderer.flush().unwrap();
            assert_eq!(barriers(renderer), before + 1);
            renderer.destroy_program(writer).unwrap();
            output.destroy(&renderer.gpu.device);
        }
        renderer.destroy_program(aligned_program).unwrap();
        renderer.destroy_program(program).unwrap();
    }
}
