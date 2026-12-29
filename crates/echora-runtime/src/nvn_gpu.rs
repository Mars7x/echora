//! Host GPU execution of NVN work (ECHORA_GPU=1): bound programs are
//! translated (`echora_gpu::shader`), their
//! bindings resolved through the inferred NVN2 binding map (docs/roadmap.md),
//! and clears and draws run through `echora_gpu`.
//!
//! Fixed-function state comes from record-time snapshots with NVN enum
//! values inferred from GL order (see compare_op, blend_factor, blend_op);
//! samplers keep only their filters and wrap modes;
//! textures upload their mip levels and layers. ASTC is decoded on the CPU
//! if compressed uploads are unavailable. Driver constant buffers 0..2
//! read as zeros.

use std::collections::{BTreeMap, VecDeque};
/// Maps here are keyed by addresses and names looked up on every call: the
/// fast hasher, not SipHash.
type HashMap<K, V> = super::FastMap<K, V>;
use std::sync::Arc;

use echora_gpu::ash::vk;
use echora_gpu::compute::StorageImage;
use echora_gpu::draw::{
    Blend, Draw, Fixed, ImageShape, Indices, MeshGroups, Program, Sampler, StencilFace,
    TextureSource, UploadRegion, VertexAttribute, VertexStream,
};
use echora_gpu::present::Presenter;
use echora_gpu::renderer::{Renderer, Scale, TargetInfo};
use echora_gpu::shader::{self, DescriptorKind, MeshParameters, Parameters, Stage, Translated};

#[path = "nvn_indices.rs"]
mod index_assembly;

use super::{
    Command, Guest, Image, MAX_COLOR_TARGETS, Nvn, PagePool, ReplayInputWait, StateSnapshots,
};

/// Reuse the allocation of the binding tables filled for each draw.
#[derive(Debug, Default)]
pub(super) struct DrawBindings {
    uniforms: echora_gpu::FastMap<(usize, u32), Vec<u8>>,
    spare_uniforms: Vec<Vec<u8>>,
    guest_uniforms: echora_gpu::FastMap<(usize, u32), (u64, usize)>,
    textures: echora_gpu::FastMap<(usize, u32), (TextureSource, Sampler)>,
    read_spans: Vec<SharedRange>,
    stage_variants: Vec<Arc<Translated>>,
    /// Stage index, driver constant offset, GPU address and size.
    storage_entries: Vec<(usize, u32, u64, u64)>,
    storage: echora_gpu::FastMap<(usize, u32), Vec<u8>>,
    storage_in_place: echora_gpu::FastMap<(usize, u32), (vk::Buffer, u64, u64)>,
    uniforms_in_place: echora_gpu::FastMap<(usize, u32), (vk::Buffer, u64, u64)>,
    storage_written: HashMap<(usize, u32), (u64, u64)>,
    sampled_textures: [Vec<shader::SampledTexture>; 3],
}

impl DrawBindings {
    /// Keep allocation capacity across draws. Clear all bindings even when
    /// a draw returns early, before the next program can reuse these slots.
    fn clear(&mut self) {
        self.spare_uniforms
            .extend(self.uniforms.drain().map(|(_, mut bytes)| {
                bytes.clear();
                bytes
            }));
        self.guest_uniforms.clear();
        self.textures.clear();
        self.read_spans.clear();
        self.stage_variants.clear();
        self.storage_entries.clear();
        self.storage.clear();
        self.storage_in_place.clear();
        self.uniforms_in_place.clear();
        self.storage_written.clear();
        for stage in &mut self.sampled_textures {
            stage.clear();
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct BindingEvictionScratch {
    keys: super::FastSet<u64>,
    bases: Vec<u64>,
}

/// A statistic's name, hashed and compared by its address: a static
/// string's bytes are not read per count. The same name held at two
/// addresses makes two counters, added together in the report.
#[derive(Clone, Copy, Debug)]
pub(super) struct StatName(&'static str);

impl PartialEq for StatName {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for StatName {}

impl std::hash::Hash for StatName {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.0.as_ptr() as usize ^ self.0.len() << 48);
    }
}

/// A built page table (see `Nvn::page_table`).
pub struct PageBuild {
    first: u64,
    entries: Vec<u64>,
    pools: Vec<PageMapping>,
    run_hints: std::cell::OnceCell<writer_ranges::PageRunHints>,
    shared_mapping: std::cell::OnceCell<Option<Vec<writer_ranges::SharedPages>>>,
    file_page_index: std::cell::OnceCell<Option<Arc<writer_ranges::FilePageIndex>>>,
    /// Virtual write ranges projected through `shared_mapping`, kept with
    /// it (the forest's culling passes project the same ranges, ~870 file
    /// ranges each, every frame: their sorting was ~4% of the replay
    /// thread).
    projections: std::cell::RefCell<ProjectedWrites>,
}

type ProjectedWrites = echora_gpu::FastMap<Vec<std::ops::Range<u64>>, Option<Vec<SharedRange>>>;

/// Projections kept per page table build (`PageBuild::projections`).
const KEPT_PROJECTIONS: usize = 256;

/// One entry in the previous build or the next build in progress. The
/// version identifies the actual shared storage or resident buffer. A
/// partial mapping made without a guest page table is retried with one.
#[derive(Clone, Copy, Debug)]
struct PageMapping {
    pool: PagePool,
    mapped: Option<(PoolShareVersion, bool)>,
}

impl PageMapping {
    /// An earlier owner may have rewritten a page this mapping won in
    /// the full build. Reapply the entire mapping in registry order.
    fn invalidate_overlap(
        &mut self,
        pages: &std::ops::Range<usize>,
        modified: &[std::ops::Range<u64>],
    ) {
        if self.mapped.is_some()
            && !pages.is_empty()
            && ranges_overlap(modified, &(pages.start as u64..pages.end as u64))
        {
            self.mapped = None;
        }
    }
}

/// Both lists follow the memory-pool registry's object order. Virtual
/// mappings within one object follow ascending offset (fixed-width hex).
/// Merge them once to carry forward matching mappings and collect the
/// page ranges to clear. A kept mapping overlapping any cleared page
/// must be populated again.
fn carry_page_mappings(
    previous: &[PageMapping],
    current: &mut [PageMapping],
    first: u64,
    count: usize,
) -> (Vec<std::ops::Range<u64>>, usize) {
    let key = |row: &PageMapping| (row.pool.owner, row.pool.gpu);
    debug_assert!(previous.is_sorted_by_key(key));
    debug_assert!(current.is_sorted_by_key(key));
    let mut cleared = Vec::new();
    let mut cursor = 0;
    let mut gone = 0;
    for old in previous {
        while cursor < current.len() && key(&current[cursor]) < key(old) {
            cursor += 1;
        }
        if let Some(row) = current.get_mut(cursor)
            && row.pool == old.pool
        {
            row.mapped = old.mapped;
            cursor += 1;
            continue;
        }
        gone += 1;
        let pages = old.pool.pages(first, count);
        if !pages.is_empty() {
            cleared.push(pages.start as u64..pages.end as u64);
        }
    }
    merge_ranges(&mut cleared);
    (cleared, gone)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PoolShareVersion {
    Unshared,
    Resident { address: u64, extent: u64 },
    Imported(usize),
}

/// The scan covers the longest live pool at this guest base, including
/// any holes after the last file-backed page.
struct PoolShare {
    size: u64,
    generation: usize,
}

/// Last resolved attachment at each draw location. Texture memory can be
/// aliased, so the view and level need to identify the same live image.
/// A renderer change (including the first write to an image), a replay
/// switch change, or any texture or pool change invalidates the answers.
#[derive(Default)]
struct DrawAttachments {
    colors: [Option<DrawAttachment>; MAX_COLOR_TARGETS],
    depth: Option<DrawAttachment>,
}

#[derive(Clone, Copy)]
struct DrawAttachment {
    view: (u64, u32),
    target: (u64, u32),
    generation: (u64, u64),
}

impl DrawAttachment {
    fn current(&self, texture: u64, level: u32, generation: (u64, u64)) -> bool {
        self.view == (texture, level) && self.generation == generation
    }
}

#[derive(Default)]
struct TargetIndex {
    stamp: Option<u64>,
    storage: HashMap<u64, Vec<u64>>,
    mips: HashMap<u64, Vec<TargetMip>>,
    by_target: HashMap<u64, (u64, Vec<u64>)>,
    /// The storage pool named by each target, even while unbacked.
    pool_dependent: HashMap<u64, u64>,
    /// Physical handles mentioned by each virtual pool, including handles
    /// temporarily missing during pool recreation and mappings of later mips.
    virtual_sources: HashMap<u64, super::FastSet<u64>>,
    changed: super::FastSet<u64>,
}

struct TargetMip {
    key: u64,
    level: u32,
    extent: (u32, u32),
    contiguous_bytes: Option<u64>,
}

/// Guest storage as seen at successive byte offsets in a texture.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum TextureBacking {
    Linear((u64, std::ops::Range<u64>)),
    Virtual {
        size: u64,
        pieces: Vec<(u64, std::ops::Range<u64>)>,
    },
}

impl TextureBacking {
    fn linear(base: u64, size: u64) -> Self {
        Self::Linear((0, base..base + size))
    }

    pub(super) fn pieces(&self) -> &[(u64, std::ops::Range<u64>)] {
        match self {
            Self::Linear(piece) => std::slice::from_ref(piece),
            Self::Virtual { pieces, .. } => pieces,
        }
    }

    fn size(&self) -> u64 {
        match self {
            Self::Linear((_, range)) => range.end - range.start,
            Self::Virtual { size, .. } => *size,
        }
    }

    /// Offsets within a request and the physical ranges that back them.
    pub(super) fn subranges(
        &self,
        offset: u64,
        length: usize,
    ) -> impl Iterator<Item = (usize, std::ops::Range<u64>)> + '_ {
        let end = offset + length as u64;
        let pieces = self.pieces();
        let first =
            pieces.partition_point(|(start, range)| start + (range.end - range.start) <= offset);
        pieces[first..]
            .iter()
            .take_while(move |(start, _)| *start < end)
            .map(move |(start, range)| {
                let left = offset.max(*start);
                let right = end.min(start + (range.end - range.start));
                let physical = range.start + (left - start);
                (
                    (left - offset) as usize,
                    physical..physical + (right - left),
                )
            })
    }

    fn read_into(&self, core: &Guest, offset: u64, bytes: &mut [u8]) {
        if let Self::Linear((_, range)) = self {
            read_storage_into(core, range.start + offset, bytes);
            return;
        }
        bytes.fill(0);
        for (start, range) in self.subranges(offset, bytes.len()) {
            let end = start + (range.end - range.start) as usize;
            read_storage_into(core, range.start, &mut bytes[start..end]);
        }
    }

    fn read(&self, core: &Guest) -> Vec<u8> {
        let mut bytes = vec![0; self.size() as usize];
        self.read_into(core, 0, &mut bytes);
        bytes
    }

    fn equals(&self, core: &Guest, expected: &[u8]) -> bool {
        if expected.len() as u64 != self.size() {
            return false;
        }
        let mut end = 0;
        for (start, range) in self.pieces() {
            let start = *start as usize;
            if expected[end..start].iter().any(|&byte| byte != 0) {
                return false;
            }
            end = start + (range.end - range.start) as usize;
            if !core
                .memory
                .equals(range.start, &expected[start..end])
                .unwrap_or(false)
            {
                return false;
            }
        }
        expected[end..].iter().all(|&byte| byte == 0)
    }

    fn matches_chunk_hashes(
        &self,
        core: &Guest,
        hashes: &[u64],
        mut chunks: impl Iterator<Item = u64>,
    ) -> bool {
        let size = self.size();
        let mut buffer = vec![0; STORAGE_CHUNK as usize];
        chunks.all(|chunk| {
            let Some(expected) = hashes.get(chunk as usize) else {
                return false;
            };
            let offset = chunk * STORAGE_CHUNK;
            let Some(remaining) = size.checked_sub(offset) else {
                return false;
            };
            let bytes = &mut buffer[..remaining.min(STORAGE_CHUNK) as usize];
            self.read_into(core, offset, bytes);
            *expected == hash_bytes(bytes)
        })
    }

    fn sample(&self, core: &Guest, format: u32, dimensions: [u32; 3]) -> u64 {
        if let Self::Linear((_, range)) = self {
            return texture_sample(core, range.start, self.size(), format, dimensions);
        }
        let seed = texture_sample_seed(format, dimensions);
        sample_chunks(seed, 0, self.size(), |offset, bytes| {
            let length = bytes.len().min((self.size() - offset) as usize);
            self.read_into(core, offset, &mut bytes[..length]);
            true
        })
    }
}

fn has_large_texels(source: &TextureSource) -> bool {
    matches!(source, TextureSource::Upload { texels, .. } if texels.len() >= 1 << 16)
}

/// The layout depends on creation parameters and the packaged-layout
/// debug switch. Pool mappings and texel data must still be checked live.
#[derive(Clone, Copy, Debug)]
pub(super) struct StorageLayout {
    bytes: u64,
    stride: u64,
    layers: crate::nvn_format::Layers,
    generation: u64,
}

impl StorageLayout {
    fn from_builder(
        builder: &BTreeMap<String, super::Args>,
        info: crate::nvn_format::FormatInfo,
        [width, height, depth]: [u32; 3],
        layers: u32,
        levels: u32,
    ) -> Option<Self> {
        let stride = texture_row_pitch(builder, info, width);
        let layers =
            super::texture_layout_layers(builder, info, [width, height, depth], layers, levels);
        let bytes = if stride != 0 {
            stride.checked_mul(u64::from(height.div_ceil(info.block_height)))?
        } else {
            crate::nvn_format::block_linear_size(info, width, height, depth, layers, levels).0
        };
        Some(Self {
            bytes,
            stride,
            layers,
            generation: super::debug_generation(),
        })
    }
}

fn texture_row_pitch(
    props: &BTreeMap<String, super::Args>,
    info: crate::nvn_format::FormatInfo,
    width: u32,
) -> u64 {
    // Buffer textures are linear arrays of texels.
    if props.get("Target").is_some_and(|target| target.x[0] == 10) {
        u64::from(width.div_ceil(info.block_width)) * u64::from(info.bytes_per_block)
    } else {
        props.get("Stride").map_or(0, |value| value.x[0])
    }
}

fn texture_height_and_depth(target: u32, height: u32, depth: u32) -> (u32, u32) {
    // For a 1D array, SetSize2D supplies the number of layers in Height.
    match target {
        0 => (1, 1),
        3 => (1, height.max(1)),
        _ => (height, depth.max(1)),
    }
}

impl TargetIndex {
    fn insert(&mut self, key: u64, base: u64, levels: impl Iterator<Item = (u64, TargetMip)>) {
        // Alias searches choose the first key in renderer order, even if
        // that target was inserted after the other candidates.
        let targets = self.storage.entry(base).or_default();
        targets.insert(targets.partition_point(|&target| target < key), key);
        let mut mip_storage = Vec::new();
        for (address, mip) in levels {
            let mips = self.mips.entry(address).or_default();
            let at =
                mips.partition_point(|previous| (previous.key, previous.level) < (key, mip.level));
            mips.insert(at, mip);
            mip_storage.push(address);
        }
        self.by_target.insert(key, (base, mip_storage));
    }

    fn remove(&mut self, key: u64) {
        use std::collections::hash_map::Entry;

        self.pool_dependent.remove(&key);
        let Some((base, mip_storage)) = self.by_target.remove(&key) else {
            return;
        };
        if let Entry::Occupied(mut entry) = self.storage.entry(base) {
            entry.get_mut().retain(|&target| target != key);
            if entry.get().is_empty() {
                entry.remove();
            }
        }
        for address in mip_storage {
            if let Entry::Occupied(mut entry) = self.mips.entry(address) {
                entry.get_mut().retain(|mip| mip.key != key);
                if entry.get().is_empty() {
                    entry.remove();
                }
            }
        }
    }
}

impl PagePool {
    fn pages(self, first: u64, count: usize) -> std::ops::Range<usize> {
        use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE};
        let start = (self.gpu >> PAGE_SHIFT).saturating_sub(first);
        let end = (self.gpu + self.size)
            .div_ceil(PAGE_SIZE)
            .saturating_sub(first);
        start as usize..end.min(count as u64) as usize
    }
}

#[path = "nvn_write_ranges.rs"]
mod writer_ranges;

struct VertexTraceReport {
    buffer: usize,
    reported: u64,
    texture_counts: Vec<[u32; 16]>,
}

#[derive(Clone, Copy)]
enum PixelWatchTarget {
    Key(u64),
    Storage(u64),
}

impl PixelWatchTarget {
    fn parse(text: &str) -> Option<Self> {
        match text.trim().strip_prefix('@') {
            Some(hex) => u64::from_str_radix(hex, 16).ok().map(Self::Storage),
            None => u64::from_str_radix(text.trim(), 16).ok().map(Self::Key),
        }
    }

    fn matches(self, target: u64, storage: Option<u64>) -> bool {
        match self {
            Self::Key(key) => target == key,
            Self::Storage(address) => storage == Some(address),
        }
    }
}

struct PixelWatchSelection {
    targets: Vec<PixelWatchTarget>,
    pixels: Vec<(u32, u32)>,
}

impl PixelWatchSelection {
    fn at(setting: &str, present: u64) -> Option<Self> {
        let mut fields = setting.splitn(4, ':');
        let first = fields.next()?.parse::<u64>().ok()?;
        let end = fields.next()?.parse::<u64>().ok()?;
        if !(first..end).contains(&present) || (end - first > 1 && !present.is_multiple_of(60)) {
            return None;
        }
        let targets = fields
            .next()?
            .split('+')
            .map(PixelWatchTarget::parse)
            .collect::<Option<_>>()?;
        let mut pixels = Vec::new();
        for pair in fields.next()?.split('+') {
            let (x, y) = pair.split_once(',')?;
            let pixel = (x.parse().ok()?, y.parse().ok()?);
            if !pixels.contains(&pixel) {
                pixels.push(pixel);
            }
        }
        Some(Self { targets, pixels })
    }
}

type WatchedPlane = (u64, u32, u32);

#[derive(Default)]
struct PixelWatchHistory {
    values: HashMap<(WatchedPlane, (u32, u32)), [f32; 4]>,
}

impl PixelWatchHistory {
    fn changed(&mut self, plane: WatchedPlane, pixel: (u32, u32), value: [f32; 4]) -> bool {
        self.values.insert((plane, pixel), value) != Some(value)
    }
}

impl VertexTraceReport {
    fn begin_report(&mut self, present: u64, records: usize) -> Option<u64> {
        let previous = (!self.texture_counts.is_empty()).then_some(self.reported);
        self.texture_counts.resize(records, [0; 16]);
        self.reported = present;
        previous
    }

    // Each texture instruction has its own cumulative execution counter.
    // Its last sample may predate other instructions in the same record.
    fn sample_interval(
        &mut self,
        record: usize,
        slot: usize,
        count: u32,
        previous_report: Option<u64>,
    ) -> String {
        let previous_count = std::mem::replace(&mut self.texture_counts[record][slot], count);
        match previous_report {
            None => " [first observation]".into(),
            Some(present) if count == previous_count => {
                format!(" [count unchanged since report at present {present}]")
            }
            Some(present) => format!(
                " [+{} since report at present {present}]",
                count.wrapping_sub(previous_count)
            ),
        }
    }
}

pub struct Backend {
    pub renderer: Renderer,
    /// Translations by stage key and the parameters that shape them.
    translations: HashMap<TranslationKey, Result<Arc<Translated>, String>>,
    jump_tables: HashMap<u64, Option<StageJumps>>,
    fragment_jump_stages: super::FastSet<usize>,
    fragment_jump_variants: HashMap<FragmentVariantKey, FragmentJumpVariant>,
    /// Bindless lookups by translation identity. The translation cache
    /// keeps each addressed translation alive.
    handle_reads: HashMap<usize, Arc<shader::handle_reads::HandleReads>>,
    global_writes: HashMap<usize, (shader::handle_reads::GlobalWrites, [u32; 3])>,
    reductions: HashMap<usize, shader::Reduction>,
    uniform_writes: HashMap<usize, shader::handle_reads::UniformWriteRanges>,
    /// Last unbounded store and bounded writes in submission order.
    unbounded_write_serial: u64,
    queue_reads: QueueAccesses,
    shared_clears: QueueAccesses,
    shared_writes: VecDeque<(u64, BoundedWrites)>,
    write_revision: u64,
    input_write_hits: std::cell::Cell<u64>,
    /// Compute stage keys translated with raw storage pointers
    /// (`Parameters::native_pointers`).
    native_programs: std::collections::HashSet<u64>,
    /// The GPU page table and the pool set it was built
    /// for (count, and the sum of their GPU addresses and sizes).
    page_table: Option<((usize, u64), echora_shader_abi::PageTable)>,
    /// The last page table built: its entries and, per pool (base, size,
    /// GPU address, flags), the sharing it was mapped with (None: some
    /// pages unmapped, so mapped again next time).
    page_build: Option<PageBuild>,
    keep_page_table_extent: bool,
    /// ECHORA_LOOP_TRACE (debugging): each traced compute program's
    /// counter buffer (`Renderer::debug_buffer` index and address) and the
    /// present it was last reported at.
    loop_traces: HashMap<u64, (usize, u64, u64)>,
    /// ECHORA_VERTEX_TRACE (debugging): each traced graphics stage's record
    /// buffer and reporting history by (vertex key, fragment key, stage index).
    vertex_traces: HashMap<(u64, u64, usize), VertexTraceReport>,
    /// Each debug buffer's device address, by its index.
    vertex_trace_addresses: Vec<u64>,
    /// Linked graphics programs by translation identities and trace mode.
    programs: HashMap<GraphicsProgramKey, Program>,
    /// Compute programs by translation identity and specialization bits.
    compute_programs: HashMap<(usize, u64), Program>,
    /// Counts of work skipped or approximated, by reason.
    pub notes: BTreeMap<String, u64>,
    /// "stat: " counters by their static name (`stat`; merged into the
    /// notes for the report by `notes_with_stats`).
    stats: super::FastMap<StatName, u64>,
    // Sum before rounding. Hundreds of thousands of lock attempts can
    // each take less than one microsecond during a benchmark.
    pub(super) replay_time: std::time::Duration,
    pub(super) replay_lock_wait: std::time::Duration,
    pub(super) replay_pieces: u64,
    draws: u64,
    draw_time: std::time::Duration,
    texture_checks: u64,
    texture_check_time: std::time::Duration,
    /// Draws described in ECHORA_GPU_LOG so far (the first few are).
    traced: u32,
    /// Draws probed (ECHORA_GPU_PROBE).
    probed: u32,
    /// Per-pixel last observations for ECHORA_GPU_PIXEL_WATCH.
    watched_pixels: PixelWatchHistory,
    /// ECHORA_CAPTURE_ASYNC (debugging): (present, renderer read token) of
    /// each presented frame's queued thumbnail, oldest first.
    thumbnail_reads: VecDeque<(u64, u64)>,
    /// The window swapchain (ECHORA_WINDOW), once created; None after a
    /// failure, which is noted and not retried.
    presenter: Option<Result<Presenter, ()>>,
    /// Untiled guest textures with a sample of their raw storage and its
    /// guest address range (see `texture_source`).
    textures: HashMap<u64, (u64, TextureSource, TextureBacking)>,
    /// Large CPU uploads still waiting for a matching Vulkan image.
    pending_texel_releases: super::FastSet<u64>,
    /// The present during which each cached texture's sample last matched:
    /// within one frame a texture is sampled once, not on every draw.
    texture_checked: HashMap<u64, u64>,
    single_mapping_textures: std::cell::Cell<u64>,
    /// The largest image extent the host GPU supports.
    max_extent: u32,
    /// Byte ranges (from the storage start) of cached uploads that
    /// application flushes overlapped: re-checked before the next use.
    dirty: HashMap<u64, Vec<std::ops::Range<u64>>>,
    /// Hashes of each upload's raw storage in STORAGE_CHUNK pieces, so a
    /// flush re-checks only the pieces it overlapped.
    storage_hashes: HashMap<u64, Vec<u64>>,
    /// Merged storage of the cached uploads, rebuilt when the set changes.
    cached_texture_ranges: Option<Vec<std::ops::Range<u64>>>,
    /// The linear rows a whole-level copy last wrote into a texture
    /// (`copy_texels`), with the texture's storage sample after it: while
    /// the storage samples the same they are its untiled level 0.
    pub(super) copied_levels: HashMap<u64, (u64, Arc<Vec<u8>>)>,
    /// Raw storage of uploads from CPU-uncached pools (up to
    /// SHADOW_LIMIT bytes). The application writes those without flushes
    /// (it flushes only CPU-cached pools), so each frame's first use
    /// compares the whole storage: a sample misses a few new glyphs in a
    /// font atlas.
    shadows: HashMap<u64, Vec<u8>>,
    /// Dispatch results not yet stored to guest memory: (renderer read
    /// token, guest range, binding, program, GPU address). They are
    /// stored at the end of the submission, or before work that may read
    /// that memory (`resolve_storage`): one wait for several dispatches.
    pending_storage: Vec<(u64, std::ops::Range<u64>, u32, u64, u64)>,
    /// Guest ranges compute shaders wrote in place (storage buffers bound
    /// over imported guest memory) since the GPU last finished: a CPU read
    /// of one waits for the GPU first (see `resolve_storage`).
    in_place_writes: Vec<std::ops::Range<u64>>,
    /// Bumped whenever GPU writes not yet in guest memory are recorded
    /// (in place, pending storage, resident ranges): a memoized binding
    /// checked at this generation needs no new check.
    gpu_writes: u64,
    /// Bumped whenever a resident pool's `gpu_dirty` ranges shrink.
    dirty_removals: u64,
    /// Every resident pool's `gpu_dirty` ranges, merged and sorted, as of
    /// `dirty_removals`: `gpu_writes_pending` searches it instead of every
    /// pool. New writes update a current index. A stale index is rebuilt
    /// on demand after ranges shrink (rebuilding per GPU write slowed spd200 ~27%).
    dirty_index: std::cell::RefCell<(u64, Vec<std::ops::Range<u64>>)>,
    /// A program storing through the page table was recorded since the
    /// last wait for it: its stores land in guest memory or a resident
    /// pool's copy with no range recorded (see `resolve_gpu_written`).
    page_table_writes: bool,
    /// The submission serial of the last such program recorded, and of the
    /// work before the last fence or event the guest could see signaled:
    /// a CPU read waits for stores up to that point only (it is entitled to
    /// no later ones, which the console's GPU may not have made yet).
    page_table_write_serial: u64,
    observable_serial: u64,
    /// The renderer's marker at the last such signal (`Renderer::mark`):
    /// a wait for it ends when the GPU passes it, not when its batch ends.
    observable_marker: Option<u64>,
    /// A later store can share the marker's submission without being
    /// covered by the marker.
    page_table_wrote_after_signal: bool,
    /// Work storing through the page table has run at some point: the
    /// resident pools' ranges a CPU read covers may hold its results.
    page_table_wrote: bool,
    /// Storage buffers kept on the GPU between dispatches (when guest
    /// memory cannot be imported), by guest address: see `Resident`.
    resident: HashMap<u64, ResidentPool>,
    /// GPU addresses SAMPLES_PASSED reports were written to on the GPU
    /// (`gpu_samples_report`): conditions on them are evaluated there.
    samples_reports: super::FastSet<u64>,
    /// Page-table writes can touch these mirrors without using a bound range.
    addressed_mirrors: super::FastSet<u64>,
    /// Already mapped mirrors receiving reports since the last table lookup.
    mapped_reports: super::FastSet<u64>,
    /// A failed predicate is a shortcut only for this exact report.
    rejected_sample: Option<(u64, u64, echora_gpu::SampleReport)>,
    /// Memory pools the GPU can read in place through guest memory's file
    /// (see `Renderer::import_file`), by guest base: size, file and the
    /// file offset of the base. Learned at presents (`share_new_pools`).
    shared_pools: HashMap<u64, (u64, i32, u64)>,
    /// Pools no single span shares (some pages unmapped, or their backing
    /// not contiguous): the pieces that are, by pool base, as (offset,
    /// length, file, offset in the file).
    shared_pieces: HashMap<u64, Vec<(u64, u64, i32, u64)>>,
    shared_guest_index: std::cell::RefCell<GuestFileIndex>,
    projection_counts: std::cell::Cell<[u64; 4]>,
    /// The publication of each live share, even when its span count or
    /// file offsets match those of an earlier share.
    pool_shares: HashMap<u64, PoolShare>,
    /// Bumped whenever a pool is shared (or shared again): the page table
    /// is rebuilt after it changes.
    share_generation: usize,
    /// Render targets and mip levels by their guest storage address.
    target_index: TargetIndex,
    draw_attachments: DrawAttachments,
    retired_since: HashMap<u64, u64>,
}

impl std::fmt::Debug for Backend {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Backend")
            .field("device", &self.renderer.gpu.name)
            .field("programs", &self.programs.len())
            .field("notes", &self.notes)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SharedRange {
    file: i32,
    start: u64,
    end: u64,
}

/// File bytes used by queued commands, indexed by submission. A CPU
/// access through a second mapping must respect the same ordering.
#[derive(Debug, Default)]
struct QueueAccesses(VecDeque<(u64, SharedRange)>);

impl QueueAccesses {
    fn record(&mut self, completed: u64, serial: u64, spans: &[SharedRange]) {
        while self.0.front().is_some_and(|&(at, _)| at <= completed) {
            self.0.pop_front();
        }
        if serial > completed {
            for &span in spans {
                if let Some((at, last)) = self.0.back_mut()
                    && *at == serial
                    && last.file == span.file
                    && last.start <= span.end
                    && span.start <= last.end
                {
                    last.start = last.start.min(span.start);
                    last.end = last.end.max(span.end);
                    continue;
                }
                self.0.push_back((serial, span));
            }
        }
    }

    fn latest(&self, completed: u64) -> Option<u64> {
        self.0
            .back()
            .map(|&(at, _)| at)
            .filter(|&at| at > completed)
    }

    fn pending(&self, completed: u64) -> bool {
        self.latest(completed).is_some()
    }

    fn last_access(&self, completed: u64, write: SharedRange) -> Option<u64> {
        self.0
            .iter()
            .rev()
            .take_while(|(at, _)| *at > completed)
            .find_map(|&(at, read)| {
                (read.file == write.file && read.start < write.end && write.start < read.end)
                    .then_some(at)
            })
    }
}

/// Files a submission can change and the virtual ranges that need to be
/// projected again if its page table receives new entries.
struct BoundedWrites {
    shared: Vec<SharedRange>,
    indexed: Vec<IndexedWrites>,
    virtual_ranges: Vec<std::ops::Range<u64>>,
}

struct IndexedWrites {
    index: Arc<writer_ranges::FilePageIndex>,
    ranges: Vec<std::ops::Range<u64>>,
}

impl From<Vec<SharedRange>> for BoundedWrites {
    fn from(shared: Vec<SharedRange>) -> Self {
        Self {
            shared,
            indexed: Vec::new(),
            virtual_ranges: Vec::new(),
        }
    }
}

fn merge_shared_writes(ranges: &mut Vec<SharedRange>) {
    ranges.sort_unstable_by_key(|range| (range.file, range.start));
    coalesce_shared_writes(ranges);
}

fn coalesce_shared_writes(ranges: &mut Vec<SharedRange>) {
    ranges.dedup_by(|next, previous| {
        if next.file == previous.file && next.start <= previous.end {
            previous.end = previous.end.max(next.end);
            true
        } else {
            false
        }
    });
}

/// Extend a submission's sorted, coalesced ranges with another set of writes.
fn extend_shared_writes(ranges: &mut Vec<SharedRange>, mut added: Vec<SharedRange>) {
    merge_shared_writes(&mut added);
    // Both lists are sorted and disjoint within each file. Walk the
    // existing ranges once to discard writes they already cover.
    let mut remaining = ranges.iter();
    let mut known = remaining.next();
    added.retain(|range| {
        while known.is_some_and(|known| (known.file, known.end) < (range.file, range.start)) {
            known = remaining.next();
        }
        !known.is_some_and(|known| {
            known.file == range.file && known.start <= range.start && known.end >= range.end
        })
    });
    let Some(&first) = added.first() else {
        return;
    };

    // Merge backwards so unread entries in `ranges` stay in place.
    let mut left = ranges.len();
    let mut destination = left + added.len();
    ranges.resize(destination, first);
    for right in added.into_iter().rev() {
        while left > 0
            && (ranges[left - 1].file, ranges[left - 1].start) > (right.file, right.start)
        {
            left -= 1;
            destination -= 1;
            ranges[destination] = ranges[left];
        }
        destination -= 1;
        ranges[destination] = right;
    }
    coalesce_shared_writes(ranges);
}

impl SharedRange {
    fn overlaps(self, other: Self) -> bool {
        self.file == other.file && self.start < other.end && other.start < self.end
    }
}

/// The uniform preflight and the draw often ask about the same bytes.
/// An entry belongs to a single GuestFileIndex, so republishing any pool
/// also drops cached misses and results from previous file aliases.
struct InputWrite {
    guest: std::ops::Range<u64>,
    revision: u64,
    completed: u64,
    serial: Option<u64>,
}

/// Imported guest spans indexed by address, in their original lookup
/// order when several spans cover a request.
struct GuestFileIndex {
    generation: usize,
    spans: Vec<GuestFileSpan>,
    buckets: super::SpanBuckets,
    // Remember search positions for nearby requests within this generation.
    hints: [std::cell::Cell<usize>; 32],
    input_writes: Box<[Option<InputWrite>; 128]>,
    /// Lookups and spans walked in the current profiling interval.
    walks: std::cell::Cell<[u64; 2]>,
}

struct GuestFileSpan {
    guest: u64,
    end: u64,
    furthest_end: u64,
    order: usize,
    file: i32,
    offset: u64,
}

impl Default for GuestFileIndex {
    fn default() -> Self {
        Self::new(0, std::iter::empty())
    }
}

impl GuestFileIndex {
    fn new(generation: usize, mappings: impl Iterator<Item = (u64, u64, i32, u64)>) -> Self {
        let mut spans: Vec<_> = mappings
            .enumerate()
            .filter_map(|(order, (guest, length, file, offset))| {
                Some(GuestFileSpan {
                    guest,
                    end: guest.checked_add(length)?,
                    furthest_end: 0,
                    order,
                    file,
                    offset,
                })
            })
            .collect();
        spans.sort_unstable_by_key(|span| span.guest);
        let mut furthest_end = 0;
        for span in &mut spans {
            furthest_end = furthest_end.max(span.end);
            span.furthest_end = furthest_end;
        }
        let mut buckets = super::SpanBuckets::default();
        buckets.rebuild(&spans, |span| span.guest);
        Self {
            generation,
            spans,
            buckets,
            hints: Default::default(),
            input_writes: Box::new(std::array::from_fn(|_| None)),
            walks: Default::default(),
        }
    }

    /// First mapping starting after this address. Validate both neighbors
    /// because the same 64 KiB band can contain multiple mapping starts.
    #[inline]
    fn after(&self, address: u64) -> usize {
        let hint = &self.hints[(address >> 16) as usize % self.hints.len()];
        let at = hint.get();
        if (at == 0 || self.spans[at - 1].guest <= address)
            && self.spans.get(at).is_none_or(|next| next.guest > address)
        {
            return at;
        }
        let at = self.buckets.after(&self.spans, address, |span| span.guest);
        hint.set(at);
        at
    }

    fn overlapping(&self, guest: std::ops::Range<u64>) -> impl Iterator<Item = SharedRange> + '_ {
        let after = guest.end.checked_sub(1).map_or(0, |last| self.after(last));
        let [lookups, walked] = self.walks.get();
        self.walks.set([lookups + 1, walked]);
        self.spans[..after]
            .iter()
            .rev()
            .take_while(move |span| span.furthest_end > guest.start)
            .inspect(|_| {
                let [lookups, walked] = self.walks.get();
                self.walks.set([lookups, walked + 1]);
            })
            .filter_map(move |span| {
                let first = span.guest.max(guest.start);
                let last = span.end.min(guest.end);
                if first >= last {
                    return None;
                }
                Some(SharedRange {
                    file: span.file,
                    start: span.offset.checked_add(first - span.guest)?,
                    end: span.offset.checked_add(last - span.guest)?,
                })
            })
    }

    fn range(&self, guest: u64, length: u64) -> Option<SharedRange> {
        self.covering_range(guest, length, length)
    }

    /// Select the mapping for the bytes actually used before checking
    /// the descriptor tail. A longer alias must not change the source.
    fn covering_range(&self, guest: u64, used: u64, length: u64) -> Option<SharedRange> {
        let end = guest.checked_add(used)?;
        let after = self.after(guest);
        let span = self.spans[..after]
            .iter()
            .rev()
            .take_while(|span| span.furthest_end >= end)
            .filter(|span| span.end >= end)
            .min_by_key(|span| span.order)?;
        if length < used || length > span.end - guest {
            return None;
        }
        let start = span.offset.checked_add(guest - span.guest)?;
        Some(SharedRange {
            file: span.file,
            start,
            end: start.checked_add(length)?,
        })
    }
}

/// Shared Vulkan binding, or the producer serial to wait for before a CPU copy.
enum UniformSource {
    Shared(vk::Buffer, u64, SharedRange),
    Copy(Option<u64>),
}

impl Drop for Backend {
    fn drop(&mut self) {
        if let Some(Ok(presenter)) = self.presenter.take() {
            self.renderer.destroy_presenter(presenter);
        }
        let programs = std::mem::take(&mut self.programs)
            .into_values()
            .chain(std::mem::take(&mut self.compute_programs).into_values());
        if let Err(error) = self.renderer.destroy_programs(programs) {
            eprintln!("GPU program cleanup: {error}");
        }
    }
}

impl Backend {
    fn configure_render_scale(renderer: &mut Renderer, guest_height: Option<u32>) {
        if Scale::env_override().is_some() {
            return;
        }
        let Some((numerator, denominator)) = crate::settings::render_scale(guest_height) else {
            return;
        };
        let scale = Scale::new(numerator, denominator).unwrap_or_else(|| {
            eprintln!(
                "settings: render scale {numerator}/{denominator} is outside 1/2..4; using 1"
            );
            Scale::ONE
        });
        renderer.set_resolution_scale(scale);
    }

    /// A backend when ECHORA_GPU is set, the recompiler is linked and a
    /// device with shader objects exists.
    #[cfg(test)]
    pub fn create(guest_display_height: Option<u32>) -> Result<Option<Self>, String> {
        Self::create_with_placement(guest_display_height, None)
    }

    fn create_with_placement(
        guest_display_height: Option<u32>,
        submit_cpus: Option<[usize; 2]>,
    ) -> Result<Option<Self>, String> {
        if super::debug_var_os("ECHORA_GPU").is_none_or(|value| value == "0") {
            return Ok(None);
        }
        if !shader::available() {
            eprintln!(
                "gpu: no shader translator plugin is installed (ECHORA_SHADER_PLUGIN): programs the Rust translator does not handle are skipped"
            );
        }
        let gpu = echora_gpu::vulkan::Gpu::new()?;
        let mut renderer = Renderer::with_submit_setup(gpu, move || {
            crate::host_cores::run_on(submit_cpus.as_ref().map(<[_; 2]>::as_slice));
        })?;
        // ECHORA_SHADER_CACHE=DIR (set by `echora run`): compiled shaders
        // are kept there for the next run (not with ECHORA_SHADER_STATS,
        // which needs the driver to compile each).
        if let Some(directory) = super::debug_var_os("ECHORA_SHADER_CACHE")
            .filter(|_| super::debug_var_os("ECHORA_SHADER_STATS").is_none())
        {
            renderer.set_shader_cache(directory.into());
        }
        Self::configure_render_scale(&mut renderer, guest_display_height);
        Ok(Some(Self {
            max_extent: renderer.max_image_extent(),
            renderer,
            translations: HashMap::default(),
            jump_tables: HashMap::default(),
            fragment_jump_stages: super::FastSet::default(),
            fragment_jump_variants: HashMap::default(),
            handle_reads: HashMap::default(),
            global_writes: HashMap::default(),
            reductions: HashMap::default(),
            uniform_writes: HashMap::default(),
            unbounded_write_serial: 0,
            queue_reads: QueueAccesses::default(),
            shared_clears: QueueAccesses::default(),
            shared_writes: VecDeque::new(),
            write_revision: 0,
            input_write_hits: Default::default(),
            native_programs: Default::default(),
            page_table: None,
            page_build: None,
            keep_page_table_extent: super::debug_var_os("ECHORA_KEEP_PAGE_TABLE_EXTENT")
                .is_none_or(|value| value != "0"),
            loop_traces: HashMap::default(),
            vertex_traces: HashMap::default(),
            vertex_trace_addresses: Vec::new(),
            programs: HashMap::default(),
            compute_programs: HashMap::default(),
            notes: BTreeMap::new(),
            stats: Default::default(),
            replay_time: Default::default(),
            replay_lock_wait: Default::default(),
            replay_pieces: 0,
            draws: 0,
            draw_time: Default::default(),
            texture_checks: 0,
            texture_check_time: Default::default(),
            traced: 0,
            probed: 0,
            watched_pixels: PixelWatchHistory::default(),
            thumbnail_reads: VecDeque::new(),
            presenter: None,
            textures: HashMap::default(),
            pending_texel_releases: Default::default(),
            texture_checked: HashMap::default(),
            single_mapping_textures: Default::default(),
            dirty: HashMap::default(),
            storage_hashes: HashMap::default(),
            cached_texture_ranges: None,
            copied_levels: HashMap::default(),
            shadows: HashMap::default(),
            pending_storage: Vec::new(),
            in_place_writes: Vec::new(),
            gpu_writes: 0,
            dirty_removals: 0,
            dirty_index: std::cell::RefCell::new((u64::MAX, Vec::new())),
            page_table_writes: false,
            page_table_write_serial: 0,
            observable_serial: 0,
            observable_marker: None,
            page_table_wrote_after_signal: false,
            page_table_wrote: false,
            resident: HashMap::default(),
            samples_reports: super::FastSet::default(),
            addressed_mirrors: Default::default(),
            mapped_reports: Default::default(),
            rejected_sample: None,
            shared_pools: HashMap::default(),
            shared_pieces: HashMap::default(),
            shared_guest_index: Default::default(),
            projection_counts: Default::default(),
            pool_shares: HashMap::default(),
            share_generation: 0,
            target_index: TargetIndex::default(),
            draw_attachments: DrawAttachments::default(),
            retired_since: HashMap::default(),
        }))
    }

    pub(super) fn has_pending_queue_reads(&self) -> bool {
        self.renderer.supports_submission_wait()
            && self.queue_reads.pending(self.renderer.completed_serial())
    }

    pub(super) fn has_pending_mapped_writes(&self) -> bool {
        self.renderer.supports_submission_wait()
            && self.page_table_writes
            && self.page_table_write_serial > self.renderer.completed_serial()
    }

    fn record_page_table_write(&mut self, serial: u64, bounded: Option<BoundedWrites>) {
        if Nvn::replay_thread() {
            self.renderer.track_submission_wait(serial);
        }
        self.page_table_writes = true;
        self.page_table_wrote = true;
        self.page_table_wrote_after_signal = true;
        self.page_table_write_serial = serial;
        // Several stores can extend the same submission.
        self.write_revision += 1;
        if let Some(mut writes) = bounded {
            if !writes.indexed.is_empty() {
                self.stat("stat: writes recorded with a file page index", 1);
            }
            let done = self.renderer.completed_serial();
            self.discard_shared_writes_through(done);
            if serial > self.unbounded_write_serial
                && (!writes.shared.is_empty() || !writes.virtual_ranges.is_empty())
            {
                if let Some((previous_serial, previous)) = self.shared_writes.back_mut()
                    && *previous_serial == serial
                {
                    if !writes.shared.is_empty() && previous.shared != writes.shared {
                        extend_shared_writes(&mut previous.shared, writes.shared);
                    }
                    for update in writes.indexed {
                        if let Some(same) = previous
                            .indexed
                            .iter_mut()
                            .find(|old| Arc::ptr_eq(&old.index, &update.index))
                        {
                            for range in update.ranges {
                                add_range(&mut same.ranges, range);
                            }
                        } else {
                            previous.indexed.push(update);
                        }
                    }
                    for range in writes.virtual_ranges {
                        add_range(&mut previous.virtual_ranges, range);
                    }
                } else {
                    debug_assert!(
                        self.shared_writes
                            .back()
                            .is_none_or(|&(previous, _)| previous < serial)
                    );
                    merge_shared_writes(&mut writes.shared);
                    self.shared_writes.push_back((serial, writes));
                }
            }
        } else {
            self.unbounded_write_serial = serial;
            self.shared_writes.clear();
        }
    }

    fn set_page_table(
        &mut self,
        key: (usize, u64),
        built: PageBuild,
        modified: Option<&[std::ops::Range<u64>]>,
    ) -> Result<echora_shader_abi::PageTable, String> {
        let previous_address = self.page_table.map(|(_, table)| table.address);
        let (table, extended) = if let Some(modified) = modified {
            self.stat("stat: page table uses patches", 1);
            let patches: Vec<_> = modified
                .iter()
                .map(|range| {
                    let start = range.start as usize;
                    (start, &built.entries[start..range.end as usize])
                })
                .collect();
            self.renderer
                .patch_page_table(built.first as u32, built.entries.len(), &patches)?
        } else {
            self.renderer
                .set_page_table(built.first as u32, &built.entries)?
        };
        debug_assert!(table.address == 0 || self.renderer.page_table_entries() == built.entries);
        self.page_table = Some((key, table));
        self.page_build = Some(built);
        if extended {
            self.extend_pending_writes();
        } else if previous_address != Some(table.address) {
            // Outstanding programs still read the retired table. Its
            // existing file ranges remain valid until their submissions finish.
            for (_, writes) in &mut self.shared_writes {
                writes.virtual_ranges.clear();
            }
        }
        Ok(table)
    }

    /// A new allocation at this GPU address does not inherit query results.
    pub(super) fn forget_reports(&mut self, range: &std::ops::Range<u64>) {
        self.samples_reports
            .retain(|address| !range.contains(address));
    }

    fn record_pool_share(&mut self, base: u64, size: u64) {
        self.share_generation += 1;
        self.pool_shares.insert(
            base,
            PoolShare {
                size,
                generation: self.share_generation,
            },
        );
    }

    fn covers_pool(&self, base: u64, size: u64) -> bool {
        self.pool_shares
            .get(&base)
            .is_some_and(|share| share.size >= size)
    }

    fn extend_pending_writes(&mut self) {
        self.discard_shared_writes_through(self.renderer.completed_serial());
        let Some(latest) = self
            .shared_writes
            .iter()
            .rev()
            .find(|(_, writes)| !writes.virtual_ranges.is_empty())
            .map(|&(serial, _)| serial)
        else {
            return;
        };
        // Reprojection can change which file bytes a recorded write reaches.
        self.write_revision += 1;
        let projected = self
            .shared_writes
            .iter()
            .map(|(_, writes)| {
                if writes.virtual_ranges.is_empty() {
                    Some(Vec::new())
                } else {
                    self.project_shared_writes(&writes.virtual_ranges)
                }
            })
            .collect::<Option<Vec<_>>>();
        if let Some(projected) = projected {
            // Keep the original file ranges too: queued programs can have
            // observed the table before the new entries became visible.
            for ((_, writes), mut additional) in self.shared_writes.iter_mut().zip(projected) {
                if !additional.is_empty() {
                    writes.shared.append(&mut additional);
                    merge_shared_writes(&mut writes.shared);
                }
            }
        } else {
            self.unbounded_write_serial = self.unbounded_write_serial.max(latest);
            self.discard_shared_writes_through(latest);
        }
    }

    fn project_shared_writes(&self, ranges: &[std::ops::Range<u64>]) -> Option<Vec<SharedRange>> {
        let built = self.page_build.as_ref()?;
        if let Some(known) = built.projections.borrow().get(ranges) {
            return known.clone();
        }
        let projected = self.project_shared_writes_in(built, ranges);
        let mut projections = built.projections.borrow_mut();
        if projections.len() >= KEPT_PROJECTIONS {
            projections.clear();
        }
        projections.insert(ranges.to_vec(), projected.clone());
        projected
    }

    fn project_shared_writes_in(
        &self,
        built: &PageBuild,
        ranges: &[std::ops::Range<u64>],
    ) -> Option<Vec<SharedRange>> {
        let mapping = self.shared_page_mapping(built)?;
        Some(
            writer_ranges::project_writes(mapping, ranges, &self.projection_counts)?
                .into_iter()
                .map(|range| SharedRange {
                    file: range.file,
                    start: range.bytes.start,
                    end: range.bytes.end,
                })
                .collect(),
        )
    }

    fn shared_page_mapping<'a>(
        &self,
        built: &'a PageBuild,
    ) -> Option<&'a [writer_ranges::SharedPages]> {
        built
            .shared_mapping
            .get_or_init(|| {
                use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE};
                let (file, imports) = self.renderer.shared_device_file_mappings()?;
                let imports = imports
                    .into_iter()
                    .map(|(device, offset)| writer_ranges::ImportedSpan {
                        file,
                        device,
                        offset,
                    })
                    .collect();
                let hints = built
                    .run_hints
                    .get_or_init(|| writer_ranges::PageRunHints::new(&built.entries, PAGE_SIZE));
                writer_ranges::project_table_with_hints(
                    built.first << PAGE_SHIFT,
                    PAGE_SIZE,
                    &built.entries,
                    hints,
                    imports,
                )
            })
            .as_deref()
    }

    fn discard_shared_writes_through(&mut self, serial: u64) {
        while self
            .shared_writes
            .front()
            .is_some_and(|&(recorded, _)| recorded <= serial)
        {
            self.shared_writes.pop_front();
        }
    }

    /// Newest submission that may write these file bytes.
    fn shared_write_serial(&self, range: SharedRange) -> u64 {
        let minimum = self
            .unbounded_write_serial
            .max(self.renderer.completed_serial());
        self.shared_writes
            .iter()
            .rev()
            .take_while(|&&(serial, _)| serial > minimum)
            .find(|(_, written)| {
                let first = written
                    .shared
                    .partition_point(|span| (span.file, span.end) <= (range.file, range.start));
                written
                    .shared
                    .get(first)
                    .is_some_and(|span| range.overlaps(*span))
                    || written.indexed.iter().any(|writes| {
                        writes
                            .index
                            .intersects(range.file, range.start..range.end, &writes.ranges)
                    })
            })
            .map_or(minimum, |(serial, _)| *serial)
    }

    /// A matching bounded write can supply a queued uniform read. An
    /// unbounded write is a wait dependency but does not establish that
    /// the GPU owns these bytes. The CPU may update them between draws.
    fn has_pending_bounded_write(&self, serial: u64) -> bool {
        serial
            > self
                .unbounded_write_serial
                .max(self.renderer.completed_serial())
    }

    fn wait_for_table_writes(&mut self, range: Option<SharedRange>) -> Result<(), String> {
        if !self.page_table_writes
            || self.renderer.completed_serial() >= self.page_table_write_serial
        {
            self.page_table_writes = false;
            return Ok(());
        }
        // ECHORA_UNBOUNDED_WRITE_WAITS (debugging): every read waits for
        // all page-table writes, not only the dispatches whose bounded write
        // ranges overlap it, to tell a stale read caused by the bounds apart.
        let range = range.filter(|_| super::debug_var_os("ECHORA_UNBOUNDED_WRITE_WAITS").is_none());
        let serial = range.map_or(self.page_table_write_serial, |range| {
            self.shared_write_serial(range)
        });
        self.renderer.wait_for(serial)?;
        if self.renderer.completed_serial() >= self.page_table_write_serial {
            self.page_table_writes = false;
        }
        Ok(())
    }

    /// Finish writes and any queued transfers before publishing the
    /// results. Account for fence waits separately from the CPU gather.
    fn flush_resident_reads(&mut self) -> Result<(), String> {
        let started = std::time::Instant::now();
        self.renderer.flush()?;
        let finished = std::time::Instant::now();
        self.stat(
            "stat: resident copy-back wait us",
            finished.duration_since(started).as_micros() as u64,
        );
        crate::timeline::span(u64::MAX - 3, "resident-copy-back-flush", started, finished);
        Ok(())
    }

    /// Whether a resident GPU copy holds bytes newer than guest memory
    /// anywhere in this range.
    fn resident_writes_pending(&self, range: &std::ops::Range<u64>) -> bool {
        if self.resident.is_empty() {
            return false;
        }
        let mut index = self.dirty_index.borrow_mut();
        let stamp = self.dirty_removals;
        if index.0 != stamp {
            let ranges = &mut index.1;
            ranges.clear();
            ranges.extend(
                self.resident
                    .values()
                    .flat_map(|pool| pool.gpu_dirty.iter().cloned()),
            );
            merge_ranges(ranges);
            index.0 = stamp;
        }
        ranges_overlap(&index.1, range)
    }

    /// Drop only the canonical CPU owner. Previously captured sources
    /// keep their own Arc, and unmaterialized uploads keep their bytes.
    fn release_upload_texels(&mut self, texture: u64) {
        let Some((_, source, _)) = self.textures.get_mut(&texture) else {
            return;
        };
        if has_large_texels(source)
            && self.renderer.has_upload_source(source)
            && let TextureSource::Upload { texels, .. } = source
        {
            *texels = Arc::default();
            self.stat("stat: upload texels released", 1);
        }
    }

    fn remove_texture_upload(&mut self, texture: u64) {
        if self.textures.remove(&texture).is_some() {
            self.cached_texture_ranges = None;
        }
    }

    fn cached_textures_overlap(&mut self, range: &std::ops::Range<u64>) -> bool {
        let ranges = self.cached_texture_ranges.get_or_insert_with(|| {
            let mut ranges: Vec<_> = self
                .textures
                .values()
                .flat_map(|(_, _, backing)| backing.pieces().iter().map(|(_, range)| range.clone()))
                .collect();
            merge_ranges(&mut ranges);
            ranges
        });
        ranges_overlap(ranges, range)
    }

    /// A physical write can cover parts of several textures, including
    /// more than one virtual offset in the same texture.
    fn mark_texture_bytes_changed(&mut self, range: &std::ops::Range<u64>) -> bool {
        let mut count = 0;
        if self.cached_textures_overlap(range) {
            for (&key, (_, _, backing)) in &self.textures {
                for (offset, storage) in backing.pieces() {
                    let start = range.start.max(storage.start);
                    let end = range.end.min(storage.end);
                    if start < end {
                        let start = offset + (start - storage.start);
                        let end = offset + (end - storage.start);
                        self.texture_checked.remove(&key);
                        self.dirty.entry(key).or_default().push(start..end);
                        count += 1;
                    }
                }
            }
        }
        self.stat("stat: textures invalidated", count);
        count != 0
    }

    /// Add `amount` to a counter in the notes (named "stat: ..."), for
    /// the run report; nothing is logged.
    pub(super) fn stat(&mut self, name: &'static str, amount: u64) {
        // Called dozens of times per draw: a lookup by the static name's
        // address (the notes are a string-ordered map thousands long).
        *self.stats.entry(StatName(name)).or_default() += amount;
    }

    pub(super) fn note_draw(&mut self, elapsed: std::time::Duration) {
        self.draws += 1;
        self.draw_time += elapsed;
    }

    fn note_texture_check(&mut self, elapsed: std::time::Duration) {
        self.texture_checks += 1;
        self.texture_check_time += elapsed;
    }

    /// A counter's value (its name may be held at several addresses).
    pub(super) fn stat_value(&self, name: &str) -> u64 {
        self.stats
            .iter()
            .filter(|(key, _)| key.0 == name)
            .map(|(_, amount)| amount)
            .sum()
    }

    /// The notes with the stat counters added in.
    pub(super) fn notes_with_stats(&self) -> BTreeMap<String, u64> {
        let mut notes = self.notes.clone();
        let creation = self.renderer.shader_creation();
        notes.insert("stat: programs from binary".into(), creation.binary_count);
        notes.insert(
            "stat: programs from binary us".into(),
            creation.binary_time.as_micros() as u64,
        );
        notes.insert("stat: programs from SPIR-V".into(), creation.spirv_count);
        notes.insert(
            "stat: programs from SPIR-V us".into(),
            creation.spirv_time.as_micros() as u64,
        );
        if self.draws != 0 {
            notes.insert("stat: draws".into(), self.draws);
            notes.insert(
                "stat: draw microseconds".into(),
                self.draw_time.as_micros() as u64,
            );
        }
        if self.texture_checks != 0 {
            notes.insert("stat: texture checks".into(), self.texture_checks);
            notes.insert(
                "stat: texture check microseconds".into(),
                self.texture_check_time.as_micros() as u64,
            );
        }
        if self.replay_pieces != 0 {
            notes.insert("stat: replay thread pieces".into(), self.replay_pieces);
            notes.insert(
                "stat: replay thread us".into(),
                self.replay_time.as_micros() as u64,
            );
        }
        if self.replay_pieces != 0 || !self.replay_lock_wait.is_zero() {
            notes.insert(
                "stat: replay thread us waiting for the lock".into(),
                self.replay_lock_wait.as_micros() as u64,
            );
        }
        for (name, counter) in [
            "stat: shared write projections",
            "stat: shared write projection writes",
            "stat: shared write projection file ranges",
            "stat: shared write projection spans walked",
        ]
        .into_iter()
        .zip(self.projection_counts.get())
        {
            notes.insert(name.into(), counter);
        }
        notes.insert(
            "stat: draw input write lookups reused".into(),
            self.input_write_hits.get(),
        );
        notes.insert(
            "stat: texture lookups covered by one virtual mapping".into(),
            self.single_mapping_textures.get(),
        );
        if let Ok(index) = self.shared_guest_index.try_borrow() {
            let [lookups, walked] = index.walks.get();
            notes.insert("stat: shared span index lookups".into(), lookups);
            notes.insert("stat: shared span index spans walked".into(), walked);
            notes.insert(
                "stat: shared span index spans".into(),
                index.spans.len() as u64,
            );
        }
        for (name, &amount) in &self.stats {
            *notes.entry(name.0.to_string()).or_default() += amount;
        }
        notes
    }

    /// Count a note; its first occurrence is appended to ECHORA_GPU_LOG
    /// when set, so reasons are visible while a run is in progress.
    fn note(&mut self, reason: impl Into<String>) {
        let reason = reason.into();
        let count = self.notes.entry(reason.clone()).or_default();
        *count += 1;
        if *count == 1 {
            if let Some(path) = super::debug_var_os("ECHORA_GPU_LOG") {
                use std::io::Write;
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = writeln!(file, "{reason}");
                }
            }
        }
    }
}

/// The translated vertex/fragment or task/mesh/fragment stages of a
/// graphics pipeline. The cached Program keeps these Arc allocations alive.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct GraphicsProgramKey {
    stages: [usize; 3],
    // Format and alignment for each vertex input.
    vertex_formats: [u16; 32],
    traced: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct GraphicsStageLayout {
    base: [u32; 3],
    previous_stores: Option<[u64; 8]>,
    generic_inputs: [u8; 32],
    mesh: Option<MeshParameters>,
}

/// Translated stages and binding counts shared by draws of the program.
#[derive(Debug)]
pub(super) struct BoundProgram {
    keys: (u64, u64),
    pipeline: GraphicsProgramKey,
    stages: Box<[Arc<Translated>]>,
    entries: Box<[(super::Args, GraphicsStageLayout)]>,
    uniforms: usize,
    textures: usize,
}

impl BoundProgram {
    fn new(
        keys: (u64, u64),
        stages: Box<[Arc<Translated>]>,
        entries: Box<[(super::Args, GraphicsStageLayout)]>,
    ) -> Self {
        let mut uniforms = 0;
        let mut textures = 0;
        for descriptor in stages.iter().flat_map(|stage| &stage.descriptors) {
            match descriptor.kind() {
                DescriptorKind::UniformBuffer => uniforms += 1,
                DescriptorKind::Texture | DescriptorKind::TextureBuffer => textures += 1,
                _ => {}
            }
        }
        let mut identities = [0; 3];
        for (identity, stage) in identities[..stages.len()].iter_mut().zip(stages.iter()) {
            *identity = Arc::as_ptr(stage) as usize;
        }
        Self {
            keys,
            pipeline: GraphicsProgramKey {
                stages: identities,
                vertex_formats: [0; 32],
                traced: false,
            },
            stages,
            entries,
            uniforms,
            textures,
        }
    }
}

/// Stage key, binding base, previous stage's stores, generic input types,
/// compute and mesh state, native pointers, and proved jump targets; then
/// the integer views of sampled textures and storage images.
type TranslationKey = ListKey<
    (
        u64,
        [u32; 3],
        Option<[u64; 8]>,
        [u8; 32],
        [u8; MAX_COLOR_TARGETS],
        [u32; 5],
        Option<MeshParameters>,
        bool,
        JumpKey,
    ),
    shader::SampledTexture,
    shader::BoundStorageImage,
>;

type FragmentVariantKey = ListKey<usize, shader::SampledTexture, ()>;

/// A map key of a fixed part and two lists. Draws look keys up from
/// borrowed lists (`ListKey::view`), so a hit allocates nothing.
struct ListKey<H, T, U> {
    head: H,
    first: Box<[T]>,
    second: Box<[U]>,
}

trait ListKeyView<H, T, U> {
    fn parts(&self) -> (&H, &[T], &[U]);
}

impl<H, T, U> ListKey<H, T, U> {
    fn new(head: H, first: &[T], second: &[U]) -> Self
    where
        T: Clone,
        U: Clone,
    {
        Self {
            head,
            first: first.into(),
            second: second.into(),
        }
    }

    /// The key these parts make, to look up without building it.
    fn view<'a>(parts: &'a (H, &'a [T], &'a [U])) -> &'a (dyn ListKeyView<H, T, U> + 'a) {
        parts
    }
}

impl<H, T, U> ListKeyView<H, T, U> for ListKey<H, T, U> {
    fn parts(&self) -> (&H, &[T], &[U]) {
        (&self.head, &self.first, &self.second)
    }
}

impl<H, T, U> ListKeyView<H, T, U> for (H, &[T], &[U]) {
    fn parts(&self) -> (&H, &[T], &[U]) {
        (&self.0, self.1, self.2)
    }
}

impl<'a, H: 'a, T: 'a, U: 'a> std::borrow::Borrow<dyn ListKeyView<H, T, U> + 'a>
    for ListKey<H, T, U>
{
    fn borrow(&self) -> &(dyn ListKeyView<H, T, U> + 'a) {
        self
    }
}

impl<H: std::hash::Hash, T: std::hash::Hash, U: std::hash::Hash> std::hash::Hash
    for dyn ListKeyView<H, T, U> + '_
{
    fn hash<S: std::hash::Hasher>(&self, state: &mut S) {
        self.parts().hash(state);
    }
}

impl<H: PartialEq, T: PartialEq, U: PartialEq> PartialEq for dyn ListKeyView<H, T, U> + '_ {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl<H: Eq, T: Eq, U: Eq> Eq for dyn ListKeyView<H, T, U> + '_ {}

impl<H: std::hash::Hash, T: std::hash::Hash, U: std::hash::Hash> std::hash::Hash
    for ListKey<H, T, U>
{
    fn hash<S: std::hash::Hasher>(&self, state: &mut S) {
        (self as &dyn ListKeyView<H, T, U>).hash(state);
    }
}

impl<H: PartialEq, T: PartialEq, U: PartialEq> PartialEq for ListKey<H, T, U> {
    fn eq(&self, other: &Self) -> bool {
        self.parts() == other.parts()
    }
}

impl<H: Eq, T: Eq, U: Eq> Eq for ListKey<H, T, U> {}

/// Proved jump targets in a translation key: compared whole (the same
/// `Arc` compares by pointer) but not hashed, as hashing their table on
/// every lookup costs more than the keys that differ only in them.
#[derive(Clone, PartialEq, Eq)]
struct JumpKey(Option<Arc<shader::JumpTargets>>);

impl std::hash::Hash for JumpKey {
    fn hash<S: std::hash::Hasher>(&self, state: &mut S) {
        self.0.is_some().hash(state);
    }
}

struct FragmentJumpVariant {
    targets: Arc<shader::JumpTargets>,
    stage: Option<Arc<Translated>>,
}

struct StageJumps {
    tables: shader::JumpTables,
    last: Option<(Vec<Box<[u8]>>, Option<Arc<shader::JumpTargets>>)>,
}

impl StageJumps {
    fn new(tables: shader::JumpTables) -> Self {
        Self { tables, last: None }
    }

    fn resolve(&mut self, constants: &[u8]) -> Option<Arc<shader::JumpTargets>> {
        if let Some((saved, targets)) = &self.last
            && self
                .tables
                .table_bytes(constants)
                .zip(saved)
                .all(|(current, saved)| current == Some(saved.as_ref()))
        {
            return targets.clone();
        }
        let bytes = self
            .tables
            .table_bytes(constants)
            .map(|table| table.map(Box::from))
            .collect::<Option<Vec<_>>>()?;
        let targets = self.tables.resolve(constants).map(Arc::new);
        self.last = Some((bytes, targets.clone()));
        targets
    }
}

fn typed_sampled_texture(
    descriptor: &shader::Descriptor,
    sample_type: shader::SampleType,
) -> Option<shader::SampledTexture> {
    if descriptor.kind() != DescriptorKind::Texture {
        return None;
    }
    (sample_type != shader::SampleType::Float).then_some(shader::SampledTexture {
        bank: descriptor.cbuf_index,
        offset: descriptor.cbuf_offset,
        view: descriptor.texture_type,
        sample_type,
    })
}

/// Integer sampled textures select a different sampler but keep the same
/// binding layout used to collect the bound resources.
fn same_typed_descriptor_layout(
    typed: &[shader::Descriptor],
    original: &[shader::Descriptor],
) -> bool {
    typed.len() == original.len()
        && typed.iter().zip(original).all(|(typed, original)| {
            let mut expected = *original;
            if expected.kind() == DescriptorKind::Texture {
                let integer = shader::Descriptor::INTEGER;
                expected.flags = (expected.flags & !integer) | (typed.flags & integer);
            }
            *typed == expected
        })
}

/// Shader input types for the bound vertex attributes.
fn generic_input_types(attributes: &[BTreeMap<String, super::Args>]) -> [u8; 32] {
    let mut types = [0; 32];
    for (location, props) in attributes.iter().enumerate().take(32) {
        let format = props.get("Format").map_or(0, |args| args.x[0]) as u32;
        let name = crate::nvn_format::info(format).map_or("", |info| info.name);
        types[location] = if name.ends_with("UI") {
            2
        } else if name.ends_with('I') {
            1
        } else {
            0
        };
    }
    types
}

/// Vulkan format of an NVN format, by its name in `nvn_format`.
pub fn vk_format(format: u32) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match crate::nvn_format::info(format)?.name {
        "R8" => F::R8_UNORM,
        "R8SN" => F::R8_SNORM,
        "R8UI" => F::R8_UINT,
        "R8I" => F::R8_SINT,
        "R16F" => F::R16_SFLOAT,
        "R16" => F::R16_UNORM,
        "R16SN" => F::R16_SNORM,
        "R16UI" => F::R16_UINT,
        "R16I" => F::R16_SINT,
        "R32F" => F::R32_SFLOAT,
        "R32UI" => F::R32_UINT,
        "R32I" => F::R32_SINT,
        "RG8" => F::R8G8_UNORM,
        "RG8SN" => F::R8G8_SNORM,
        "RG8UI" => F::R8G8_UINT,
        "RG8I" => F::R8G8_SINT,
        "RG16F" => F::R16G16_SFLOAT,
        "RG16" => F::R16G16_UNORM,
        "RG16SN" => F::R16G16_SNORM,
        "RG16UI" => F::R16G16_UINT,
        "RG16I" => F::R16G16_SINT,
        "RG32F" => F::R32G32_SFLOAT,
        "RG32UI" => F::R32G32_UINT,
        "RG32I" => F::R32G32_SINT,
        "RGB32F" => F::R32G32B32_SFLOAT,
        "RGB32UI" => F::R32G32B32_UINT,
        "RGB32I" => F::R32G32B32_SINT,
        "RGBA8" => F::R8G8B8A8_UNORM,
        "RGBA8SN" => F::R8G8B8A8_SNORM,
        "RGBA8UI" => F::R8G8B8A8_UINT,
        "RGBA8I" => F::R8G8B8A8_SINT,
        "RGBA16F" => F::R16G16B16A16_SFLOAT,
        "RGBA16" => F::R16G16B16A16_UNORM,
        "RGBA16SN" => F::R16G16B16A16_SNORM,
        "RGBA16UI" => F::R16G16B16A16_UINT,
        "RGBA16I" => F::R16G16B16A16_SINT,
        "RGBA32F" => F::R32G32B32A32_SFLOAT,
        "RGBA32UI" => F::R32G32B32A32_UINT,
        "RGBA32I" => F::R32G32B32A32_SINT,
        "DEPTH16" => F::D16_UNORM,
        "DEPTH32F" => F::D32_SFLOAT,
        // AMD GPUs have no D24S8; D32F_S8 holds every D24 value.
        "DEPTH24_STENCIL8" => F::D32_SFLOAT_S8_UINT,
        "DEPTH32F_STENCIL8" => F::D32_SFLOAT_S8_UINT,
        "RGBA8_SRGB" => F::R8G8B8A8_SRGB,
        "RGB10A2" => F::A2B10G10R10_UNORM_PACK32,
        "RGB10A2UI" => F::A2B10G10R10_UINT_PACK32,
        "RGB10A2SN" => F::A2B10G10R10_SNORM_PACK32,
        "RGB10A2I" => F::A2B10G10R10_SINT_PACK32,
        "R11G11B10F" => F::B10G11R11_UFLOAT_PACK32,
        "RGB9E5F" => F::E5B9G9R9_UFLOAT_PACK32,
        "BC1_UNORM" => F::BC1_RGBA_UNORM_BLOCK,
        "BC2_UNORM" => F::BC2_UNORM_BLOCK,
        "BC3_UNORM" => F::BC3_UNORM_BLOCK,
        "BC1_SRGB" => F::BC1_RGBA_SRGB_BLOCK,
        "BC2_SRGB" => F::BC2_SRGB_BLOCK,
        "BC3_SRGB" => F::BC3_SRGB_BLOCK,
        "BC4_UNORM" => F::BC4_UNORM_BLOCK,
        "BC4_SNORM" => F::BC4_SNORM_BLOCK,
        "BC5_UNORM" => F::BC5_UNORM_BLOCK,
        "BC5_SNORM" => F::BC5_SNORM_BLOCK,
        "BC7_UNORM" => F::BC7_UNORM_BLOCK,
        "BC7_SRGB" => F::BC7_SRGB_BLOCK,
        "BC6H_SFLOAT" => F::BC6H_SFLOAT_BLOCK,
        "BC6H_UFLOAT" => F::BC6H_UFLOAT_BLOCK,
        "BGRA8" => F::B8G8R8A8_UNORM,
        "BGRA8_SRGB" => F::B8G8R8A8_SRGB,
        _ => return None,
    })
}

fn astc_vk_format(format: u32) -> Option<vk::Format> {
    // NVN lists the same block footprints as Vulkan, first UNORM and then
    // sRGB. Vulkan interleaves the two variants.
    let (block, srgb) = match format {
        121..=134 => (format - 121, 0),
        135..=148 => (format - 135, 1),
        _ => return None,
    };
    Some(vk::Format::from_raw(
        vk::Format::ASTC_4X4_UNORM_BLOCK.as_raw() + (block * 2 + srgb) as i32,
    ))
}

/// How a vertex program pulling its inputs decodes an NVN vertex format
/// (`echora_shader_abi::VertexFormat`); 0 (no format) reads as unbound.
pub fn vertex_format(format: u32) -> Option<echora_shader_abi::VertexFormat> {
    use echora_shader_abi::{VertexFormat, VertexLayout as L, VertexNumeric as N};
    if format == 0 {
        return Some(VertexFormat::default());
    }
    let name = crate::nvn_format::info(format)?.name;
    let packed = |components, layout, numeric| VertexFormat {
        components,
        layout,
        numeric,
        bgra: false,
    };
    match name {
        "RGB10A2" => return Some(packed(4, L::Packed1010102, N::Unorm)),
        "RGB10A2UI" => return Some(packed(4, L::Packed1010102, N::Uint)),
        // Packed normals and tangents.
        "RGB10A2SN" => return Some(packed(4, L::Packed1010102, N::Snorm)),
        "RGB10A2I" => return Some(packed(4, L::Packed1010102, N::Sint)),
        "R11G11B10F" => return Some(packed(3, L::Packed111110, N::Float)),
        "BGRA8" => {
            return Some(VertexFormat {
                bgra: true,
                ..packed(4, L::Bits8, N::Unorm)
            });
        }
        _ => {}
    }
    // R/RG/RGB/RGBA, then 8/16/32, then "" (unorm), SN, UI, I or F.
    let channels = name.len() - name.trim_start_matches(['R', 'G', 'B', 'A']).len();
    let rest = &name[channels..];
    let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let layout = match &rest[..digits] {
        "8" => L::Bits8,
        "16" => L::Bits16,
        "32" => L::Bits32,
        _ => return None,
    };
    let numeric = match &rest[digits..] {
        "" => N::Unorm,
        "SN" => N::Snorm,
        "UI" => N::Uint,
        "I" => N::Sint,
        "F" => N::Float,
        _ => return None,
    };
    if !(1..=4).contains(&channels) || (numeric == N::Float && layout == L::Bits8) {
        return None;
    }
    Some(packed(channels as u32, layout, numeric))
}

fn empty_draw(command: &Command) -> bool {
    let x = &command.x;
    match command.name {
        "nvnCommandBufferDrawArrays"
        | "nvnCommandBufferDrawElements"
        | "nvnCommandBufferDrawElementsBaseVertex" => x[3] as u32 == 0,
        "nvnCommandBufferDrawArraysInstanced" => x[3] as u32 == 0 || x[5] as u32 == 0,
        "nvnCommandBufferDrawElementsInstanced" => x[3] as u32 == 0 || x[7] as u32 == 0,
        "nvnCommandBufferDrawMeshTasks" => x[2] as u32 == 0,
        _ => false,
    }
}

/// NVN stage index (as in BindTexture/BindUniformBuffer) of a stage.
fn nvn_stage(stage: Stage) -> u32 {
    match stage {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        Stage::Geometry => 2,
        Stage::TessControl => 3,
        Stage::TessEval => 4,
        Stage::Compute => 5,
        // The application binds a task or mesh program's resources at
        // these stages (the bound uniform buffers show them).
        Stage::Task => 6,
        Stage::Mesh => 7,
    }
}

/// Where NVN stage `nvn`'s storage buffer table starts in the driver
/// constants c0 (16 bytes a slot): 0x110 + 0x100 * the hardware's stage
/// order (vertex, tessellation control, tessellation evaluation,
/// geometry, fragment); task programs read theirs from 0x670 and mesh
/// programs from 0x770 (the offsets the game's own task and mesh programs
/// load their buffer addresses from).
fn c0_storage_table(nvn: u32) -> u32 {
    match nvn {
        0 => 0x110,
        3 => 0x210,
        4 => 0x310,
        2 => 0x410,
        6 => 0x670,
        7 => 0x770,
        _ => 0x510,
    }
}

/// The binding of the uniform buffer a stage reads as constant bank `bank`.
fn uniform_binding(stage: &Translated, bank: u32) -> Option<u32> {
    stage
        .descriptors
        .iter()
        .find(|descriptor| {
            descriptor.kind() == DescriptorKind::UniformBuffer && descriptor.index == bank
        })
        .map(|descriptor| descriptor.binding)
}

fn shader_word(bytes: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes.get(offset..offset + 4)?.try_into().ok()?,
    ))
}

/// Indirect workgroup counts replace bytes 4..16 of the driver uniform
/// on the GPU. Its CPU copy cannot prove a write address using those words.
fn dispatch_word(bytes: &[u8], offset: u16, indirect_grid: bool) -> Option<u32> {
    if indirect_grid && (1..16).contains(&offset) {
        return None;
    }
    shader_word(bytes, usize::from(offset))
}

/// The translator sizes a bank through its last referenced word.
fn set_shader_word(bytes: &mut [u8], offset: usize, word: u32) {
    if let Some(destination) = bytes.get_mut(offset..offset + 4) {
        destination.copy_from_slice(&word.to_le_bytes());
    }
}

fn storage_contains(base: u64, size: u64, address: u64, length: u64) -> bool {
    address
        .checked_sub(base)
        .and_then(|offset| offset.checked_add(length))
        .is_some_and(|end| end <= size)
}

/// Queue-local fixed-function state decoded when the guest binds it.
/// Keep the original commands alongside it for logging and capture. The
/// viewport, stencil reference and masks, and blend constants are dynamic.
#[derive(Clone, Debug)]
pub(super) struct RasterBindings {
    cull: u64,
    front_face: u64,
    polygon: (vk::PolygonMode, bool),
    depth_test: bool,
    depth_write: bool,
    depth_compare: vk::CompareOp,
    stencil_test: bool,
    stencil: [StencilFace; 2],
    alpha_to_coverage: bool,
    logic_op: u64,
    blends: [Blend; MAX_COLOR_TARGETS],
    unknown_factors: Vec<(usize, [u64; 4])>,
}

impl Default for RasterBindings {
    fn default() -> Self {
        Self {
            cull: 0,
            front_face: 1,
            polygon: polygon_raster(2, 0),
            depth_test: false,
            depth_write: true,
            depth_compare: compare_op(2),
            stencil_test: false,
            stencil: Self::stencil_ops(&BTreeMap::new()),
            alpha_to_coverage: false,
            logic_op: 3,
            blends: [Blend::default(); MAX_COLOR_TARGETS],
            unknown_factors: Vec::new(),
        }
    }
}

impl RasterBindings {
    fn stencil_ops(props: &BTreeMap<String, super::Args>) -> [StencilFace; 2] {
        std::array::from_fn(|face| {
            let function = super::stencil_face_property(props, "StencilFunc", face);
            let ops = super::stencil_face_property(props, "StencilOp", face);
            StencilFace {
                fail: ops.map_or(vk::StencilOp::KEEP, |args| stencil_op(args.x[1])),
                depth_fail: ops.map_or(vk::StencilOp::KEEP, |args| stencil_op(args.x[2])),
                pass: ops.map_or(vk::StencilOp::KEEP, |args| stencil_op(args.x[3])),
                compare: function.map_or(vk::CompareOp::ALWAYS, |args| compare_op(args.x[1])),
                compare_mask: 0,
                write_mask: 0,
                reference: 0,
            }
        })
    }

    pub(super) fn bind(
        &mut self,
        kind: &'static str,
        command: &Command,
        state: &mut super::FastMap<&'static str, Command>,
    ) {
        use std::collections::hash_map::Entry;
        static EMPTY: BTreeMap<String, super::Args> = BTreeMap::new();
        let props = command.states.first().unwrap_or(&EMPTY);
        let value = |name: &str, default| props.get(name).map_or(default, |args| args.x[0]);
        macro_rules! keys {
            ($name:literal, $($slot:literal),*) => {
                [$(concat!($name, "/", $slot)),*]
            };
        }
        let (key, slot) = if kind == "BindBlendState" {
            let slot = value("BlendTarget", 0);
            let key = if slot < MAX_COLOR_TARGETS as u64 {
                keys!("BindBlendState", 0, 1, 2, 3, 4, 5, 6, 7)[slot as usize]
            } else {
                bind_key(kind, None, slot)
            };
            (key, slot)
        } else {
            (kind, 0)
        };
        // Each key owns disjoint raster fields, including blend factors,
        // enables and channel masks. Rebinding the same immutable snapshot
        // only changes the arguments visible in diagnostic command dumps.
        match state.entry(key) {
            Entry::Occupied(mut entry) if entry.get().states.ptr_eq(&command.states) => {
                let previous = entry.get_mut();
                previous.name = command.name;
                previous.x = command.x;
                previous.v = command.v;
                previous.captured.clone_from(&command.captured);
                return;
            }
            Entry::Occupied(mut entry) => {
                entry.insert(command.clone());
            }
            Entry::Vacant(entry) => {
                entry.insert(command.clone());
            }
        }
        match kind {
            "BindPolygonState" => {
                self.polygon =
                    polygon_raster(value("PolygonMode", 2), value("PolygonOffsetEnables", 0));
                self.cull = value("CullFace", 0);
                self.front_face = value("FrontFace", 1);
            }
            "BindDepthStencilState" => {
                self.depth_test = value("DepthTestEnable", 0) != 0;
                self.depth_write = value("DepthWriteEnable", 1) != 0;
                self.depth_compare = compare_op(value("DepthFunc", 2));
                self.stencil_test = value("StencilTestEnable", 0) != 0;
                self.stencil = Self::stencil_ops(props);
            }
            "BindMultisampleState" => {
                self.alpha_to_coverage = value("AlphaToCoverageEnable", 0) != 0;
            }
            "BindColorState" => {
                self.logic_op = value("LogicOp", 3);
                let keys = keys!("BlendEnable", 0, 1, 2, 3, 4, 5, 6, 7);
                for (blend, key) in self.blends.iter_mut().zip(keys) {
                    blend.enable = props.get(key).is_some_and(|args| args.x[1] as u8 != 0);
                }
            }
            "BindChannelMaskState" => {
                let keys = keys!("ChannelMask", 0, 1, 2, 3, 4, 5, 6, 7);
                for (blend, key) in self.blends.iter_mut().zip(keys) {
                    blend.write_mask = props
                        .get(key)
                        .map_or(vk::ColorComponentFlags::RGBA, channel_write_mask);
                }
            }
            "BindBlendState" => {
                if slot < MAX_COLOR_TARGETS as u64 {
                    self.bind_blend(slot as usize, props);
                }
            }
            _ => unreachable!(),
        }
    }

    /// A blend bind replaces only the selected target's factors and equations.
    /// Per-target enables and masks come from separate state objects.
    fn bind_blend(&mut self, slot: usize, props: &BTreeMap<String, super::Args>) {
        let blend = &mut self.blends[slot];
        *blend = Blend {
            enable: blend.enable,
            write_mask: blend.write_mask,
            ..Default::default()
        };
        self.unknown_factors.retain(|(target, _)| *target != slot);
        if let Some(func) = props.get("BlendFunc") {
            if let [Some(src), Some(dst), Some(src_alpha), Some(dst_alpha)] =
                func.x.map(blend_factor)
            {
                blend.color.0 = src;
                blend.color.1 = dst;
                blend.alpha.0 = src_alpha;
                blend.alpha.1 = dst_alpha;
            } else {
                self.unknown_factors.push((slot, func.x));
            }
        }
        if let Some(equation) = props.get("BlendEquation") {
            blend.color.2 = blend_op(equation.x[0]);
            blend.alpha.2 = blend_op(equation.x[1]);
        }
    }
}

/// The SDK selects the polygon offset enable bit for the raster mode.
fn polygon_raster(mode: u64, offset_enables: u64) -> (vk::PolygonMode, bool) {
    let (mode, bit) = match mode {
        0 => (vk::PolygonMode::POINT, 1),
        1 => (vk::PolygonMode::LINE, 2),
        _ => (vk::PolygonMode::FILL, 4),
    };
    (mode, offset_enables & bit != 0)
}

/// Draw primitive modes, GL numbering (inferred: DrawElementsBaseVertex
/// mode 4 draws six indices per quad).
fn topology(mode: u64) -> Option<vk::PrimitiveTopology> {
    use vk::PrimitiveTopology as T;
    Some(match mode {
        0 => T::POINT_LIST,
        1 => T::LINE_LIST,
        3 => T::LINE_STRIP,
        4 => T::TRIANGLE_LIST,
        5 => T::TRIANGLE_STRIP,
        6 => T::TRIANGLE_FAN,
        _ => return None,
    })
}

/// NVN depth/stencil compare functions: GL order from 1 (inferred; the
/// game's depth func 7 with depth testing off).
fn compare_op(value: u64) -> vk::CompareOp {
    use vk::CompareOp as C;
    match value {
        1 => C::NEVER,
        2 => C::LESS,
        3 => C::EQUAL,
        4 => C::LESS_OR_EQUAL,
        5 => C::GREATER,
        6 => C::NOT_EQUAL,
        7 => C::GREATER_OR_EQUAL,
        _ => C::ALWAYS,
    }
}

/// NVN stencil operations: GL order from 1 (inferred, as the compare
/// functions are).
fn stencil_op(value: u64) -> vk::StencilOp {
    use vk::StencilOp as S;
    match value {
        2 => S::ZERO,
        3 => S::REPLACE,
        4 => S::INCREMENT_AND_CLAMP,
        5 => S::DECREMENT_AND_CLAMP,
        6 => S::INVERT,
        7 => S::INCREMENT_AND_WRAP,
        8 => S::DECREMENT_AND_WRAP,
        _ => S::KEEP,
    }
}

pub(super) fn channel_write_mask(mask: &super::Args) -> vk::ColorComponentFlags {
    // The fifth setter argument (alpha) occupies V1 in archived commands.
    let [_, r, g, b] = mask.x;
    let mut flags = vk::ColorComponentFlags::empty();
    for (value, component) in [
        (r, vk::ColorComponentFlags::R),
        (g, vk::ColorComponentFlags::G),
        (b, vk::ColorComponentFlags::B),
        (mask.v[1], vk::ColorComponentFlags::A),
    ] {
        if value as u8 != 0 {
            flags |= component;
        }
    }
    flags
}

/// NVN blend factors: GL order from 1 (inferred; the game's UI blends with
/// 5/6, source alpha over one minus source alpha).
fn blend_factor(value: u64) -> Option<vk::BlendFactor> {
    use vk::BlendFactor as F;
    Some(match value {
        1 => F::ZERO,
        2 => F::ONE,
        3 => F::SRC_COLOR,
        4 => F::ONE_MINUS_SRC_COLOR,
        5 => F::SRC_ALPHA,
        6 => F::ONE_MINUS_SRC_ALPHA,
        7 => F::DST_ALPHA,
        8 => F::ONE_MINUS_DST_ALPHA,
        9 => F::DST_COLOR,
        10 => F::ONE_MINUS_DST_COLOR,
        11 => F::SRC_ALPHA_SATURATE,
        // 0x10..0x13 are the dual-source factors (SRC1_COLOR ..
        // ONE_MINUS_SRC1_ALPHA): programs do not write a second source
        // yet, so they are refused (`None`).
        0x61 => F::CONSTANT_COLOR,
        0x62 => F::ONE_MINUS_CONSTANT_COLOR,
        0x63 => F::CONSTANT_ALPHA,
        0x64 => F::ONE_MINUS_CONSTANT_ALPHA,
        _ => return None,
    })
}

/// NVN blend equations: add, subtract, reverse subtract, min, max from 1
/// (inferred).
fn blend_op(value: u64) -> vk::BlendOp {
    use vk::BlendOp as O;
    match value {
        2 => O::SUBTRACT,
        3 => O::REVERSE_SUBTRACT,
        4 => O::MIN,
        5 => O::MAX,
        _ => O::ADD,
    }
}

impl Nvn {
    pub(super) fn record_window_resolution(&mut self, texture: u64) {
        if self.guest_display_height.is_some() {
            return;
        }
        let Ok((_, height)) = self.texture_extent(texture) else {
            return;
        };
        self.guest_display_height = Some(height);
        if let Some(backend) = self.gpu.as_mut()
            && backend.renderer.targets_created == 0
            && backend.translations.is_empty()
            && backend.programs.is_empty()
            && backend.compute_programs.is_empty()
        {
            // Device setup can precede window initialization. Until targets
            // or programs exist, the real guest height can replace the default.
            Backend::configure_render_scale(&mut backend.renderer, Some(height));
        }
    }

    /// Restart the GPU statistics ("stat: " notes; ECHORA_PROFILE_FROM).
    pub(crate) fn reset_gpu_stats(&mut self) {
        let memo = self.storage_memo.get_mut();
        memo.resolutions = 0;
        memo.retained_hits = 0;
        if let Some(backend) = self.gpu.as_mut() {
            // Device loss can occur during loading, before the timing window.
            // Include renderer counters still pending since the last present.
            for (name, amount) in backend.renderer.take_stats() {
                backend.stat(name, amount);
            }
            for name in [
                "stat: buffers retired while preparing bindings",
                "stat: submissions with held binding buffers",
                "stat: flushes with held binding buffers",
                "stat: textures retired while preparing bindings",
                "stat: submissions with held binding textures",
                "stat: images retained by later texture pool users",
                "stat: texture pool waits for retired views",
            ] {
                let value = backend.stat_value(name);
                backend
                    .notes
                    .insert(format!("before profile: {name}"), value);
            }
            backend.notes.retain(|name, _| !name.starts_with("stat: "));
            backend.stats.clear();
            backend.replay_time = Default::default();
            backend.replay_lock_wait = Default::default();
            backend.replay_pieces = 0;
            backend.draws = 0;
            backend.draw_time = Default::default();
            backend.texture_checks = 0;
            backend.texture_check_time = Default::default();
            backend.renderer.restart_timing();
            backend.projection_counts.set([0; 4]);
            backend.shared_guest_index.get_mut().walks.set([0; 2]);
            backend.input_write_hits.set(0);
            backend.single_mapping_textures.set(0);
        }
    }

    /// The GPU backend, created on first use when enabled.
    pub(super) fn gpu(&mut self) -> Option<&mut Backend> {
        if !self.gpu_checked {
            self.gpu_checked = true;
            match Backend::create_with_placement(self.guest_display_height, self.submit_cpus) {
                Ok(backend) => self.gpu = backend,
                Err(error) => {
                    // A driver known to hang the GPU ends the run: going
                    // on without a picture would only hide it.
                    if error.starts_with(echora_gpu::vulkan::UNSUPPORTED_DRIVER) {
                        eprintln!("echora: {error}");
                        if let Some(path) = super::debug_var_os("ECHORA_GPU_LOG") {
                            let _ = std::fs::write(path, format!("{error}\n"));
                        }
                        std::process::exit(i32::from(echora_config::UNSUPPORTED_DRIVER_EXIT));
                    }
                    let message = format!("GPU backend disabled: {error}");
                    eprintln!("nvn: {message}");
                    if let Some(path) = super::debug_var_os("ECHORA_GPU_LOG") {
                        let _ = std::fs::write(path, message + "\n");
                    }
                }
            }
        }
        self.gpu.as_mut()
    }

    /// Count a GPU approximation or skip by reason.
    pub(super) fn gpu_note(&mut self, reason: impl Into<String>) {
        let reason = reason.into();
        self.sequence_note(&reason);
        if let Some(backend) = self.gpu.as_mut() {
            backend.note(reason);
        }
    }

    /// Whether present being prepared is sequenced:
    /// ECHORA_GPU_SEQUENCE_FRAME=N or N-M (a range, inclusive).
    pub(super) fn sequencing(&self) -> bool {
        if self.sequence_chosen == Some(self.presented_frames) {
            return true;
        }
        let Ok(value) = super::debug_var("ECHORA_GPU_SEQUENCE_FRAME") else {
            return false;
        };
        let (first, last) = value.split_once('-').unwrap_or((&value, &value));
        match (first.parse::<u64>(), last.parse::<u64>()) {
            (Ok(first), Ok(last)) => (first..=last).contains(&self.presented_frames),
            _ => false,
        }
    }

    /// ECHORA_GPU_SEQUENCE_FRAME: flow notes made while a sequenced
    /// present is being prepared are also logged with their order (and
    /// that present's number).
    pub(super) fn sequence_note(&mut self, line: &str) {
        if self.sequencing() && line.starts_with("flow") {
            self.sequence += 1;
            let numbered = format!("seq {:05} f{} {line}", self.sequence, self.presented_frames);
            if let Some(backend) = self.gpu.as_mut() {
                backend.note(numbered);
            }
        }
    }

    /// Size and Vulkan format of a texture used as a render target.
    fn target_shape(&self, texture: u64) -> Result<(u32, u32, vk::Format), String> {
        if self.target_shapes.0 == super::debug_generation()
            && let Some(&(width, height, format, ..)) = self.target_shapes.1.get(&texture)
        {
            return Ok((width, height, format));
        }
        let properties = self.texture_properties(texture)?;
        let (width, height) = properties.extent(texture)?;
        let (height, _) = texture_height_and_depth(properties.target, height, 1);
        let format = properties.format.unwrap_or(0) as u32;
        let vk_format =
            vk_format(format).ok_or_else(|| format!("render target format {format}"))?;
        Ok((width, height, vk_format))
    }

    fn color_view_format(&self, location: usize) -> Option<vk::Format> {
        self.render
            .color_formats
            .get(location)
            .copied()
            .filter(|format| *format != 0)
            .and_then(vk_format)
    }

    fn fragment_output_types(&self) -> [u8; MAX_COLOR_TARGETS] {
        std::array::from_fn(|location| {
            let Some(texture) = self
                .render
                .colors
                .get(location)
                .copied()
                .filter(|key| *key != 0)
            else {
                return 0;
            };
            let format = self
                .color_view_format(location)
                .or_else(|| self.target_shape(texture).ok().map(|(_, _, format)| format));
            match format.map(echora_gpu::renderer::sampled_texture_type) {
                Some(shader::SampleType::Signed) => 1,
                Some(shader::SampleType::Unsigned) => 2,
                _ => 0,
            }
        })
    }

    /// Draws recorded so far (the statistics' count).
    pub(super) fn gpu_draw_count(&self) -> u64 {
        self.gpu.as_ref().map_or(0, |backend| backend.draws)
    }

    /// Resolve texture bindings anew (`binding_memo`), counted by `why`.
    pub(super) fn bump_binding_serial(&mut self, why: &'static str) {
        self.binding_serial += 1;
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat(why, 1);
        }
    }

    /// Drop cached textures whose storage overlaps guest `range`, or the
    /// texture object `texture` itself: the application wrote it.
    pub(super) fn gpu_invalidate(&mut self, range: std::ops::Range<u64>, texture: Option<u64>) {
        // Resolved bindings (`binding_memo`) change only with a texture's
        // bytes: one named, or one under the range. Descriptors are
        // registered, not read from the range.
        if self.stage_cache.get_mut().invalidate(&range)
            || self
                .code_pools
                .values()
                .any(|pool| pool.start < range.end && range.start < pool.end)
        {
            self.flush_epoch += 1;
        }
        // WriteTexels names the texture: its contents changed, and so did
        // its storage for everything else over it (a format twin, a layer
        // view, a resident pool's copy).
        let mut written = vec![range];
        if let Some(texture) = texture {
            if let Some(backing) = self.texture_object_backing(texture) {
                written.extend(backing.pieces().iter().map(|(_, piece)| piece.clone()));
            }
            self.evict_texture_bindings(texture);
            if let Some(backend) = self.gpu.as_mut() {
                backend.remove_texture_upload(texture);
            }
        }
        let Some(backend) = self.gpu.as_mut() else {
            return;
        };
        let mut changed = Vec::new();
        for range in written.into_iter().filter(|range| !range.is_empty()) {
            for pool in backend.resident.values_mut() {
                let start = range.start.max(pool.base);
                let end = range.end.min(pool.base + pool.size);
                if start < end {
                    pool.forget_reports(start..end);
                    // The CPU's bytes are newer there than the GPU's.
                    if remove_range(&mut pool.gpu_dirty, start..end) {
                        backend.dirty_removals += 1;
                    }
                    add_range(&mut pool.guest_dirty, start..end);
                }
            }
            if backend.mark_texture_bytes_changed(&range) {
                changed.push(range);
            }
        }
        if !changed.is_empty() {
            self.evict_bindings_over(&changed);
        }
    }

    /// An initialized target can override guest RAM on sampling, including
    /// through a finalized texture's storage alias. Discard it only when a
    /// guest write has replaced every byte of its backing or, for a padded
    /// write, it has the same layout and every texel was written.
    pub(super) fn discard_overwritten_targets(
        &mut self,
        written: &std::ops::Range<u64>,
        padded_texture: Option<u64>,
    ) {
        if self.gpu.is_none() || written.is_empty() {
            return;
        }
        self.refresh_target_index();
        let backend = self.gpu.as_ref().unwrap();
        let mut discarded = Vec::new();
        let mut find_overwritten = |base, keys: &[u64]| {
            for &key in keys {
                let Some(target) = backend.renderer.target_info(key) else {
                    continue;
                };
                let Some(object) = self.objects.get(&key) else {
                    continue;
                };
                let value =
                    |name: &str, default| object.builder.get(name).map_or(default, |v| v.x[0]);
                let extent = (target.width, target.height, target.format);
                // The footprint of a single 2D subresource is known in both
                // pitch-linear and block-linear storage. Multisample layouts,
                // partial virtual mappings and other shapes need their own proof.
                if target.levels != 1
                    || target.shape != (ImageShape::D2 { layers: 1 })
                    || value("Target", 1) != 1
                    || value("Depth", 1) > 1
                    || value("Levels", 1) > 1
                    || value("Samples", 1) > 1
                    || self.target_shape(key).ok() != Some(extent)
                {
                    continue;
                }
                if let Some(TextureBacking::Linear((0, range))) = self.texture_object_backing(key)
                    && range.start == base
                    && range.start < range.end
                    && range.end <= written.end
                    && padded_texture.is_none_or(|texture| {
                        &range == written
                            && self.target_shape(texture).ok() == Some(extent)
                            && self.texture_alias_layout_matches(texture, key, target)
                    })
                {
                    discarded.push(key);
                }
            }
        };
        let by_base = &backend.target_index.storage;
        if padded_texture.is_some() {
            if let Some(keys) = by_base.get(&written.start) {
                find_overwritten(written.start, keys);
            }
        } else {
            for (&base, keys) in by_base {
                if written.contains(&base) {
                    find_overwritten(base, keys);
                }
            }
        }
        if !discarded.is_empty() {
            let backend = self.gpu.as_mut().unwrap();
            for key in discarded {
                backend.renderer.discard_target(key);
                backend.retired_since.remove(&key);
            }
            self.evict_bindings_over(std::slice::from_ref(written));
        }
    }

    fn shared_clear_range(&self, address: u64, to: u64, size: u64) -> Option<SharedRange> {
        if size == 0 || (address | to | size) & 3 != 0 || self.gpu_writes_pending(&(to..to + size))
        {
            return None;
        }
        self.shared_table_range(address, to, size)
            .filter(|span| span.start & 3 == 0)
    }

    /// Keep an overlapping clear behind its readers on the GPU. Both the
    /// guest address and aliases of the imported bytes need to see this
    /// submission before a CPU access. Other clears use the CPU as usual.
    pub(super) fn try_shared_clear(
        &mut self,
        address: u64,
        to: u64,
        size: u64,
        value: u32,
    ) -> Result<bool, String> {
        if self.queue_read_serial(to..to + size).is_none() {
            return Ok(false);
        }
        let Some(span) = self.shared_clear_range(address, to, size) else {
            return Ok(false);
        };
        let backend = self.gpu.as_mut().unwrap();
        if !backend
            .renderer
            .fill_shared_file(span.file, span.start, size, value)?
        {
            return Ok(false);
        }
        let serial = backend.renderer.recorded_serial();
        backend.record_page_table_write(serial, Some(vec![span].into()));
        // A later CPU-side queue store must also follow this transfer.
        backend
            .queue_reads
            .record(backend.renderer.completed_serial(), serial, &[span]);
        backend
            .shared_clears
            .record(backend.renderer.completed_serial(), serial, &[span]);
        backend.gpu_writes += 1;
        backend.stat("stat: shared buffer clears", 1);
        backend.stat("stat: shared buffer bytes cleared", size);
        Ok(true)
    }

    /// ClearBuffer over guest `range` (written or queued in guest memory):
    /// cached textures over it are dropped as for a flush, and resident
    /// copies are filled with `value` on the GPU instead of uploaded.
    pub(super) fn gpu_clear_buffer(
        &mut self,
        range: std::ops::Range<u64>,
        value: u32,
    ) -> Result<(), String> {
        self.discard_overwritten_targets(&range, None);
        self.gpu_invalidate(range.clone(), None);
        let Some(backend) = self.gpu.as_mut() else {
            return Ok(());
        };
        let mut fills = Vec::new();
        for pool in backend.resident.values_mut() {
            let piece = range.start.max(pool.base)..range.end.min(pool.base + pool.size);
            if piece.start < piece.end {
                // Both copies hold the cleared words once the fill runs.
                remove_range(&mut pool.guest_dirty, piece.clone());
                fills.push((pool.base, piece));
            }
        }
        for (base, piece) in fills {
            backend.stat(
                "stat: resident bytes cleared on the GPU",
                piece.end - piece.start,
            );
            backend.renderer.fill_resident(
                base,
                piece.start - base,
                piece.end - piece.start,
                value,
            )?;
        }
        Ok(())
    }

    /// Clear selected color channels on the GPU using the captured view.
    pub(super) fn gpu_clear_color(
        &mut self,
        core: &Guest,
        (texture, level, layer): (u64, u32, u32),
        color: [u32; 4],
        rect: Option<[i32; 4]>,
        mask: u32,
        view_format: u32,
    ) -> Result<(), String> {
        let mask = vk::ColorComponentFlags::from_raw(mask & 0xf);
        if mask.is_empty() {
            return Ok(());
        }
        // A texture object over one level of another target clears that
        // target's level, as draws into it render there.
        let (texture, level) = self.resolve_color_target(texture, level)?;
        let plane = (texture, level, layer);
        let view = vk_format(view_format);
        let value = vk::ClearColorValue { uint32: color };
        if let Some(view) = view
            && let Some((alias, _)) = self.block_alias_target(core, 0, plane, view)?
        {
            let renderer = &mut self.gpu.as_mut().unwrap().renderer;
            renderer.clear_color_view((alias, 0, 0), None, rect, value, mask)?;
            return renderer.copy_block_plane((alias, 0, 0), plane);
        }
        let started = std::time::Instant::now();
        self.ensure_render_target(texture)?;
        let ensured = std::time::Instant::now();
        crate::timeline::span(u64::MAX - 2, "clear: ensure target", started, ensured);
        let renderer = &self.gpu.as_ref().unwrap().renderer;
        if (mask != vk::ColorComponentFlags::RGBA && renderer.target_needs_initialization(texture))
            || renderer.partial_write_needs_initialization(texture, level, layer, rect)
        {
            self.initialize_new_targets(core);
        }
        let backend = self.gpu.as_mut().unwrap();
        backend
            .renderer
            .clear_color_view(plane, view, rect, value, mask)?;
        backend.renderer.defined(texture);
        crate::timeline::span(
            u64::MAX - 2,
            "clear: clear",
            ensured,
            std::time::Instant::now(),
        );
        Ok(())
    }

    /// ClearDepthStencil on the GPU, preserving masked-off depth and stencil.
    pub(super) fn gpu_clear_depth(
        &mut self,
        core: &Guest,
        texture: u64,
        depth: Option<f32>,
        stencil: Option<(u32, u8)>,
    ) -> Result<(), String> {
        let (_, _, format) = self.target_shape(texture)?;
        let has_stencil = echora_gpu::renderer::has_stencil(format);
        let stencil = stencil.filter(|&(_, mask)| has_stencil && mask != 0);
        if depth.is_none() && stencil.is_none() {
            return Ok(());
        }
        let scissor = self.render.scissor;
        let level = if super::mip_targets() {
            self.render.depth_level
        } else {
            0
        };
        let layer = self.render.depth_layer;
        let attachment = self.resolve_depth_attachment(texture, level);
        if attachment != texture {
            self.gpu
                .as_mut()
                .unwrap()
                .stat("stat: depth clears through attachment aliases", 1);
        }
        let texture = attachment;
        self.ensure_render_target(texture)?;
        let renderer = &self.gpu.as_ref().unwrap().renderer;
        let full_stencil = stencil
            .filter(|&(_, mask)| mask == u8::MAX)
            .map(|(value, _)| value & 0xff);
        let untouched_aspect = has_stencil && (depth.is_none() || full_stencil.is_none());
        if (untouched_aspect && renderer.target_needs_initialization(texture))
            || renderer.partial_write_needs_initialization(texture, level, layer, scissor)
        {
            self.initialize_new_targets(core);
        }
        let renderer = &mut self.gpu.as_mut().unwrap().renderer;
        renderer.clear_depth_stencil_level(
            texture,
            (level, layer),
            scissor,
            depth,
            full_stencil,
        )?;
        if let Some((value, mask)) = stencil.filter(|&(_, mask)| mask != u8::MAX) {
            renderer.clear_stencil_masked_level(texture, (level, layer), scissor, value, mask)?;
        }
        renderer.defined(texture);
        Ok(())
    }

    /// Release what was cached for texture object `texture`, finalized:
    /// its upload (CPU texels and GPU image), saved storage copy and hashes.
    /// Gameplay streams textures, and these grew without bound. Render
    /// targets are retained by storage, independently of the texture object.
    pub(super) fn gpu_forget_texture(&mut self, texture: u64) {
        let Some(backend) = self.gpu.as_mut() else {
            return;
        };
        backend.remove_texture_upload(texture);
        backend.texture_checked.remove(&texture);
        backend.shadows.remove(&texture);
        backend.storage_hashes.remove(&texture);
        backend.dirty.remove(&texture);
        backend.copied_levels.remove(&texture);
        backend.renderer.forget_upload(texture);
    }

    fn overlaps_virtual_remap(&self, texture: u64, pool: u64, mappings: &[[u64; 4]]) -> bool {
        let Some(storage) = self
            .objects
            .get(&texture)
            .and_then(|object| object.builder.get("Storage"))
        else {
            return false;
        };
        if storage.x[0] != pool {
            return false;
        }
        let start = storage.x[1];
        let end = self
            .texture_storage_size(texture)
            .map_or(u64::MAX, |length| start.saturating_add(length));
        mappings.iter().any(|&[_, _, offset, length]| {
            length != 0 && start < offset.saturating_add(length) && offset < end
        })
    }

    /// Live render targets with linear backing that a virtual remap can change.
    pub(super) fn contiguous_targets_before_remap(
        &self,
        pool: u64,
        mappings: &[[u64; 4]],
    ) -> Vec<(u64, std::ops::Range<u64>)> {
        let Some(backend) = self.gpu.as_ref() else {
            return Vec::new();
        };
        backend
            .renderer
            .target_keys_in_order()
            .iter()
            .copied()
            .filter(|&texture| {
                texture >> 63 == 0 && self.overlaps_virtual_remap(texture, pool, mappings)
            })
            .filter_map(|texture| {
                let TextureBacking::Linear((_, range)) = self.texture_object_backing(texture)?
                else {
                    return None;
                };
                Some((texture, range))
            })
            .collect()
    }

    /// A whole remap leaves rendered texels with the previous physical
    /// allocation, available to other textures over that allocation.
    pub(super) fn move_remapped_targets(
        &mut self,
        targets: Vec<(u64, std::ops::Range<u64>)>,
    ) -> Result<(), String> {
        for (texture, previous) in targets {
            let new = match self.texture_object_backing(texture) {
                None => None,
                Some(TextureBacking::Linear((_, range)))
                    if range.end <= previous.start || range.start >= previous.end =>
                {
                    Some(range.start)
                }
                // Partial/overlapping remaps need per-subresource merging.
                _ => continue,
            };
            let Some(format) = self.objects[&texture]
                .builder
                .get("Format")
                .map(|value| value.x[0])
            else {
                continue;
            };
            let previous_identity = (previous.start, format);
            self.retain_texture_object(texture, previous_identity, Some(previous));
            self.gpu_move_texture(texture, previous_identity, new.map(|base| (base, format)))?;
        }
        Ok(())
    }

    /// Retain a texture's description alongside the image that holds its rendered texels.
    pub(super) fn retain_texture_object(
        &mut self,
        texture: u64,
        identity: (u64, u64),
        previous: Option<std::ops::Range<u64>>,
    ) {
        let retired = super::retired_texture(identity);
        let renderer = self.gpu.as_ref().map(|backend| &backend.renderer);
        let has_target = renderer.is_some_and(|renderer| {
            renderer.target_info(texture).is_some() && !renderer.target_is_undefined(texture)
        });
        // An alias with no image of its own leaves the existing image and its
        // description together.
        if !has_target
            && renderer.is_some_and(|renderer| renderer.target_info(retired).is_some())
            && self.objects.contains_key(&retired)
        {
            return;
        }
        let mut object = self.objects[&texture].clone();
        // A retired image stays with its physical bytes when a virtual page
        // is remapped or a physical pool handle is reused for another range.
        let backing = previous.or_else(|| {
            if !has_target {
                return None;
            }
            match self.texture_object_backing(texture)? {
                TextureBacking::Linear((_, range)) => Some(range),
                TextureBacking::Virtual { .. } => None,
            }
        });
        if let Some(backing) = backing.filter(|backing| backing.start == identity.0) {
            object.state.insert(
                "RetiredBacking".into(),
                super::Args {
                    x: [backing.start, backing.end - backing.start, 0, 0],
                    ..Default::default()
                },
            );
        }
        self.objects.insert(retired, object);
        self.object_changed(retired, "Texture");
    }

    /// Discard guest texture uploads whose virtual storage may change.
    pub(super) fn invalidate_virtual_texture_uploads(&mut self, pool: u64, mappings: &[[u64; 4]]) {
        if self.gpu.is_none() || mappings.is_empty() {
            return;
        }
        // Memoized bindings keep the physical backing their texture had
        // (render targets' included, which have no cached upload): every
        // binding resolves anew after a remap (rare).
        let backend = {
            self.bump_binding_serial("stat: binding serial by virtual texture remapping");
            self.gpu.as_ref().unwrap()
        };
        let mut affected: Vec<_> = backend
            .textures
            .keys()
            .chain(backend.copied_levels.keys())
            .copied()
            .filter(|&texture| self.overlaps_virtual_remap(texture, pool, mappings))
            .collect();
        if !affected.is_empty() {
            affected.sort_unstable();
            affected.dedup();
            for texture in affected {
                self.gpu_forget_texture(texture);
            }
        }
    }

    /// Forget the host target and cached upload kept for texture object
    /// `texture`, whose structure now describes another texture.
    /// Texture structure `texture` now describes `identity` (storage and
    /// format) instead of `previous`: what the GPU rendered stays with the
    /// memory, as on the console. Its target moves to the retired key of
    /// `previous` (where a descriptor registered before still finds it),
    /// and a target kept for `identity` from an earlier texture there
    /// becomes its own.
    pub(super) fn gpu_move_texture(
        &mut self,
        texture: u64,
        previous: (u64, u64),
        identity: Option<(u64, u64)>,
    ) -> Result<(), String> {
        self.texture_epoch += 1;
        self.binding_evictions.push((
            texture,
            [previous.0, identity.map_or(0, |(storage, _)| storage)],
        ));
        if self.depth_traced(texture) {
            eprintln!(
                "depth trace present {} texture {texture:x} now {identity:x?} (was {previous:x?}): targets move",
                self.presented_frames
            );
        }
        let restore = identity.and_then(|identity| {
            let renderer = &self.gpu.as_ref()?.renderer;
            let key = super::retired_texture(identity);
            let target = if previous == identity && !renderer.target_is_undefined(texture) {
                renderer
                    .target_info(texture)
                    .or_else(|| renderer.target_info(key))
            } else {
                renderer.target_info(key)
            }?;
            let (width, _) = self.texture_extent(texture).ok()?;
            // A different width changes the row layout. Keep the retained
            // image available to texture objects describing that layout.
            (target.width == width).then_some(key)
        });
        if let Some(backend) = self.gpu.as_mut() {
            backend.remove_texture_upload(texture);
            backend.texture_checked.remove(&texture);
            let renderer = &mut backend.renderer;
            renderer.discard_undefined_target(texture);
            let retired = super::retired_texture(previous);
            if renderer.target_info(texture).is_some() {
                backend.retired_since.insert(retired, self.presented_frames);
            }
            if let Some(key) = restore {
                backend.retired_since.remove(&key);
            }
            let result = renderer
                .move_target(texture, retired)
                .and_then(|_| match restore {
                    Some(key) => renderer.move_target(key, texture),
                    None => Ok(()),
                });
            if let Err(error) = result {
                // The guest has already changed the object or its backing.
                // A failed move leaves no valid image binding for that state.
                let message = format!("moving a reused texture's target: {error}");
                renderer.fatal.get_or_insert_with(|| message.clone());
                return Err(message);
            }
            backend.stat("stat: targets moved with their memory", 1);
        }
        Ok(())
    }

    /// Copy the GPU's latest texels for a rendered texture. Return false when
    /// the texture's bytes are in guest memory.
    /// Find the image already carrying this texture's rendered contents.
    pub(super) fn rendered_texel_destination(
        &self,
        texture: u64,
        level: u32,
        first_plane: u32,
        planes: u32,
    ) -> Option<u64> {
        let (key, base) =
            self.resolve_target_with_levels(texture, self.texture_levels(texture), true)?;
        let target = self.gpu.as_ref()?.renderer.target_info(key)?;
        if base != 0
            || level >= target.levels
            || echora_gpu::renderer::is_depth(target.format)
            || self.target_shape(texture).ok() != Some((target.width, target.height, target.format))
            || !self.texture_alias_layout_matches(texture, key, target)
        {
            return None;
        }
        let available = match target.shape {
            ImageShape::D3 { depth } => (depth >> level).max(1),
            shape => shape.layers(),
        };
        (first_plane.checked_add(planes)? <= available).then_some(key)
    }

    pub(super) fn write_rendered_texel_rows(
        &mut self,
        (key, level, plane): (u64, u32, u32),
        rectangle: [u32; 4],
        rows: &[u8],
    ) -> Result<(), String> {
        let backend = self.gpu.as_mut().unwrap();
        backend.renderer.restore_archived_target(key)?;
        backend
            .renderer
            .write_target_plane_bytes(key, (level, plane), rectangle, rows)?;
        backend.stat("stat: rendered texture writes", 1);
        Ok(())
    }

    pub(super) fn gpu_read_texels(
        &mut self,
        core: &mut Guest,
        texture: u64,
        transfer: super::TexelTransfer,
        destination: u64,
    ) -> Result<bool, String> {
        let Some((key, base_level)) =
            self.resolve_target_with_levels(texture, self.texture_levels(texture), true)
        else {
            return Ok(false);
        };
        let object = self.object(texture, "Texture")?;
        let get = |key: &str, default| {
            object
                .builder
                .get(key)
                .map_or(default, |args| args.x[0] as u32)
        };
        let format = get("Format", 0);
        let info = crate::nvn_format::info(format)
            .ok_or_else(|| format!("texture format {format} is not modeled"))?;
        let [x, y, z, width, height, layers] = transfer.region_for(get("Target", 1));
        let linear = transfer.layout(object)?;
        if linear.size == 0 {
            return Ok(true);
        }
        let [level, layer] = transfer.bases;
        let level = u32::try_from(level)
            .ok()
            .and_then(|level| base_level.checked_add(level))
            .ok_or("target copy mip level overflows")?;
        let layer = u32::try_from(layer)
            .ok()
            .and_then(|layer| z.checked_add(layer))
            .ok_or("target copy layer overflows")?;
        let backend = self.gpu.as_mut().unwrap();
        backend.renderer.restore_archived_target(key)?;
        let target = backend.renderer.existing_target(key).unwrap();
        let exact_format = vk_format(format).is_some_and(|format| {
            format == target.format
                || echora_gpu::renderer::srgb_twin(target.format) == Some(format)
        });
        // Not read back from the target (counted in the report's notes): the
        // copy reads guest memory instead, as before rendered targets were
        // read back at all, rather than ending the run.
        if info.block_width != 1 || info.block_height != 1 || !exact_format {
            backend.note(format!(
                "texel readback of rendered format {} read guest memory instead",
                info.name
            ));
            return Ok(false);
        }
        let planes = match target.shape {
            ImageShape::D3 { depth } if level < 32 => (depth >> level).max(1),
            shape => shape.layers(),
        };
        // The texture has levels or layers the rendered target lacks: those
        // were never rendered, so guest memory holds them.
        if level >= target.levels || layer.checked_add(layers).is_none_or(|end| end > planes) {
            backend.note("texel readback outside the rendered target read guest memory instead");
            return Ok(false);
        }
        let combined = target.format == vk::Format::D32_SFLOAT_S8_UINT;
        let texel = info.bytes_per_block;
        let row_bytes = width as usize * texel as usize;
        for plane in 0..layers {
            let rect = [x, y, width, height];
            let bytes = if combined {
                let planes = backend.renderer.read_target_depth_stencil_plane_bytes(
                    key,
                    level,
                    layer + plane,
                    rect,
                )?;
                let (depths, stencils) = planes.split_at(planes.len() / 5 * 4);
                let mut packed = Vec::with_capacity(stencils.len() * texel as usize);
                for (depth, &stencil) in depths.as_chunks::<4>().0.iter().zip(stencils) {
                    if texel == 4 {
                        let normalized = f64::from(f32::from_le_bytes(*depth));
                        let depth24 = (normalized * 16_777_215.0)
                            .clamp(0.0, 16_777_215.0)
                            .round_ties_even() as u32;
                        packed
                            .extend_from_slice(&(depth24 << 8 | u32::from(stencil)).to_le_bytes());
                    } else {
                        packed.extend_from_slice(depth);
                        packed.extend_from_slice(&[stencil, 0, 0, 0]);
                    }
                }
                packed
            } else {
                backend
                    .renderer
                    .read_target_plane_bytes(key, level, layer + plane, texel, rect)?
            };
            let destination = destination + u64::from(plane) * linear.image_stride;
            if linear.row_stride == row_bytes as u64 {
                core.memory
                    .write(destination, &bytes)
                    .map_err(|trap| format!("texture copy destination: {trap:?}"))?;
            } else {
                for (row, bytes) in bytes.chunks_exact(row_bytes).enumerate() {
                    core.memory
                        .write(destination + row as u64 * linear.row_stride, bytes)
                        .map_err(|trap| format!("texture copy destination: {trap:?}"))?;
                }
            }
        }
        backend.stat("stat: texture readbacks", 1);
        backend.stat(
            "stat: texture readback bytes",
            row_bytes as u64 * u64::from(height) * u64::from(layers),
        );
        if super::debug_var_os("ECHORA_GPU_FLOW").is_some() {
            backend.note(format!(
                "texels read from GPU {key:x} level {level} layers {layer}+{layers}: {} region {x},{y} {width}x{height}",
                info.name
            ));
        }
        Ok(true)
    }

    /// The presented texture's texels, read back from its GPU target.
    pub(super) fn gpu_read_back(&mut self, texture: u64) -> Result<Option<Image>, String> {
        let backend = self.gpu.as_mut().unwrap();
        let Some(target) = backend.renderer.existing_target(texture) else {
            return Ok(None);
        };
        let format = target.format;
        let (mut texels, width, height) = backend.renderer.read_target_scaled(texture)?;
        // Readback decodes sRGB targets to linear values; a presented
        // frame is the display texture's stored (encoded) texels.
        if matches!(
            format,
            vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
        ) {
            for texel in &mut texels {
                for channel in &mut texel[..3] {
                    *channel = linear_to_srgb(*channel);
                }
            }
        }
        Ok(Some(Image {
            width,
            height,
            texels,
        }))
    }

    /// Debug aid: ECHORA_CACHE_SIZES=<file> appends the sizes of the NVN
    /// and GPU caches every 600th present (finding memory growth).
    pub(super) fn log_cache_sizes(&self) {
        let Some(path) = super::debug_var_os("ECHORA_CACHE_SIZES") else {
            return;
        };
        // ECHORA_CACHE_SIZES_EVERY=N presents (600).
        let every = super::debug_var("ECHORA_CACHE_SIZES_EVERY")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(600)
            .max(1);
        if !self.presented_frames.is_multiple_of(every) {
            return;
        }
        let (commands, captured, list_count) = {
            let lists = self.lists.lock();
            let captured: usize = lists
                .command_lists
                .values()
                .flat_map(|list| list.commands.iter())
                .map(|command| command.captured.len() * 8 + command.states.len() * 512)
                .sum();
            (
                lists.command_list_commands,
                captured,
                lists.command_lists.len(),
            )
        };
        let mut line = format!(
            "present {} objects {} bags {} views {} finalized {} images {} lists {} commands {commands} captured~{}MB recording {}",
            self.presented_frames,
            self.objects.len(),
            self.bags.len(),
            self.views.len(),
            self.finalized_storage.len(),
            self.images.len(),
            list_count,
            captured >> 20,
            super::read_shared(&self.recording)
                .values()
                .map(|recording| super::lock_shared(recording).commands.len())
                .sum::<usize>(),
        );
        if let Some(backend) = self.gpu.as_ref() {
            let mut seen = std::collections::HashSet::new();
            let texels: usize = backend
                .textures
                .values()
                .filter_map(|(_, source, _)| match source {
                    TextureSource::Upload { texels, .. } => seen
                        .insert(std::sync::Arc::as_ptr(texels))
                        .then_some(texels.len()),
                    _ => None,
                })
                .sum();
            let shadows: usize = backend.shadows.values().map(Vec::len).sum();
            line += &format!(
                " | textures {} texels {}MB shadows {} {}MB hashes {} dirty {} checked {} notes {} pending {} index {}",
                backend.textures.len(),
                texels >> 20,
                backend.shadows.len(),
                shadows >> 20,
                backend.storage_hashes.len(),
                backend.dirty.len(),
                backend.texture_checked.len(),
                backend.notes.len(),
                backend.pending_storage.len(),
                backend.target_index.storage.len(),
            );
            for (name, size) in backend.renderer.cache_sizes() {
                line += &format!(" {name} {size}");
            }
            for (name, bytes) in backend.renderer.image_allocation_bytes() {
                line += &format!(" {name} {bytes}");
            }
            if let Some(heaps) = backend.renderer.gpu.memory_budget() {
                for (index, heap) in heaps.iter().enumerate() {
                    line += &format!(
                        " heap {index} local {} size {} budget {} usage {}",
                        u8::from(heap.device_local),
                        heap.size,
                        heap.budget,
                        heap.usage
                    );
                }
            }
        }
        use std::io::Write;
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{line}");
        }
    }

    /// Debug aid: with ECHORA_GPU_DUMP set to a directory, every 300th
    /// present writes each color target as target-<present>-<texture>.ppm,
    /// to see where draws land when the presented image does not change.
    /// ECHORA_GPU_DUMP_FROM=N starts at present N (past a long movie).
    pub(super) fn gpu_dump_targets(&mut self) -> Result<(), String> {
        let Some(directory) = super::debug_var_os("ECHORA_GPU_DUMP") else {
            return Ok(());
        };
        let from = super::debug_var("ECHORA_GPU_DUMP_FROM")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(0);
        if !self.presented_frames.is_multiple_of(300) || self.presented_frames < from {
            return Ok(());
        }
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        let present = self.presented_frames;
        let backend = self.gpu.as_mut().unwrap();
        for key in backend.renderer.target_keys() {
            let target = backend.renderer.existing_target(key).unwrap();
            if echora_gpu::renderer::is_depth(target.format) {
                // Depth: the probed values only.
                let (width, height) = (target.width as usize, target.height as usize);
                if let Ok(probes) = super::debug_var("ECHORA_GPU_PROBE") {
                    let bytes = backend.renderer.read_target_bytes(key, 4)?;
                    let mut line = format!("{key:x} {width}x{height} depth\n");
                    for probe in probes.split_whitespace() {
                        let Some((x, y)) = probe.split_once(',') else {
                            continue;
                        };
                        let (Ok(x), Ok(y)) = (x.parse::<usize>(), y.parse::<usize>()) else {
                            continue;
                        };
                        let offset = ((y * height / 1080) * width + x * width / 1920) * 4;
                        if let Some(word) = bytes.get(offset..offset + 4) {
                            let value = f32::from_le_bytes(word.try_into().unwrap());
                            line += &format!("  probe {probe} = {value}\n");
                        }
                    }
                    use std::io::Write;
                    if let Ok(mut file) = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(directory.join(format!("stats-{present:05}.txt")))
                    {
                        let _ = file.write_all(line.as_bytes());
                    }
                }
                continue;
            }
            let (width, height) = (target.width, target.height);
            let (vk_format, shape) = (target.format, target.shape);
            let nvn_format = self
                .objects
                .get(&key)
                .and_then(|texture| texture.builder.get("Format"))
                .map_or(0, |format| format.x[0]);
            // Deeper mip levels: statistics only.
            for level in 1..target.levels {
                let texels = backend.renderer.read_target_level(key, level)?;
                let finite = texels.iter().filter(|t| t.iter().all(|v| v.is_finite()));
                let (mut sum, mut count, mut max) = (0f64, 0usize, 0f32);
                for texel in finite {
                    sum += f64::from(texel[0]);
                    count += 1;
                    max = max.max(texel[0]);
                }
                use std::io::Write;
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(directory.join(format!("stats-{present:05}.txt")))
                {
                    let _ = writeln!(
                        file,
                        "{key:x} level {level} mean-r {:.4} max-r {max:.3} nonfinite {}",
                        sum / count.max(1) as f64,
                        texels.len() - count
                    );
                }
            }
            let raw = backend.renderer.read_target(key)?;
            // Float statistics of every target (dumps clip HDR values).
            {
                use std::io::Write;
                let finite: Vec<&[f32; 4]> = raw
                    .iter()
                    .filter(|t| t.iter().all(|v| v.is_finite()))
                    .collect();
                let nan = raw.len() - finite.len();
                let mut mean = [0f64; 4];
                let mut max = 0f32;
                for texel in &finite {
                    for (channel, value) in texel.iter().enumerate() {
                        mean[channel] += f64::from(*value);
                    }
                    max = max.max(texel[0].max(texel[1]).max(texel[2]));
                }
                let count = finite.len().max(1) as f64;
                let mut line = format!(
                    "{key:x} {width}x{height} mean {:.4} {:.4} {:.4} {:.4} max {max:.3} nonfinite {nan} {vk_format:?} nvn {nvn_format:#x} {shape:?}\n",
                    mean[0] / count,
                    mean[1] / count,
                    mean[2] / count,
                    mean[3] / count
                );
                // ECHORA_GPU_PROBE="x,y x,y" (1920x1080 coordinates,
                // scaled to the target): exact texels, to compare with a
                // reference capture.
                if let Ok(probes) = super::debug_var("ECHORA_GPU_PROBE") {
                    for probe in probes.split_whitespace() {
                        let Some((x, y)) = probe.split_once(',') else {
                            continue;
                        };
                        let (Ok(x), Ok(y)) = (x.parse::<usize>(), y.parse::<usize>()) else {
                            continue;
                        };
                        let (x, y) = (x * width as usize / 1920, y * height as usize / 1080);
                        if let Some(texel) = raw.get(y * width as usize + x) {
                            line += &format!("  probe {probe} = {texel:?}\n");
                        }
                    }
                }
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(directory.join(format!("stats-{present:05}.txt")))
                {
                    let _ = file.write_all(line.as_bytes());
                }
            }
            // Tiny targets (exposure values, ...) also as exact floats.
            if width * height <= 64 {
                let text: String = raw.iter().map(|texel| format!("{texel:?}\n")).collect();
                let path = directory.join(format!("target-{present:05}-{key:x}.txt"));
                std::fs::write(&path, text).map_err(|error| error.to_string())?;
            }
            // Probing compares numbers: no images (they fill the disk).
            if super::debug_var_os("ECHORA_GPU_PROBE").is_some() {
                continue;
            }
            let texels = raw;
            let image = Image {
                width,
                height,
                texels,
            };
            let path = directory.join(format!("target-{present:05}-{key:x}.ppm"));
            std::fs::write(&path, image.ppm()).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    /// The cached translation and code key of the stage at GPU address `gpu`.
    fn translate_stage(
        &mut self,
        core: &Guest,
        gpu: u64,
        // First binding, texture scaling bit and image scaling bit.
        base: [u32; 3],
        previous_stores: Option<[u64; 8]>,
        generic_input_types: [u8; 32],
        compute: [u32; 5],
        mesh: Option<MeshParameters>,
        stage_constants: Option<&[u8]>,
        sampled_textures: &[shader::SampledTexture],
        storage_images: &[shader::BoundStorageImage],
    ) -> Result<(Arc<Translated>, u64), String> {
        let (code, key) = self
            .stage_code(core, gpu)
            .ok_or_else(|| format!("stage at {gpu:#x} is in no memory pool"))?;
        // ECHORA_SHADER_DIR: a stage whose code was not yet readable when
        // its program was set is written when first translated.
        if let Some(directory) = super::debug_var_os("ECHORA_SHADER_DIR") {
            let path = std::path::Path::new(&directory).join(format!("stage-{key:016x}.code"));
            if !path.exists() {
                let _ = std::fs::create_dir_all(&directory);
                let _ = std::fs::write(path, code.as_slice());
            }
        }
        let fragment_output_types = if previous_stores.is_some() {
            self.fragment_output_types()
        } else {
            [0; MAX_COLOR_TARGETS]
        };
        let typed_outputs = fragment_output_types != [0; MAX_COLOR_TARGETS];
        let backend = self.gpu.as_mut().unwrap();
        let native_pointers = backend.native_programs.contains(&key);
        let jump_targets = stage_constants.and_then(|constants| {
            backend
                .jump_tables
                .entry(key)
                .or_insert_with(|| {
                    shader::JumpTables::from_compute_program(&code).map(StageJumps::new)
                })
                .as_mut()?
                .resolve(constants)
        });
        let constants_for_translation = jump_targets.as_ref().and(stage_constants);
        let head = (
            key,
            base,
            previous_stores,
            generic_input_types,
            fragment_output_types,
            compute,
            mesh,
            native_pointers,
            JumpKey(jump_targets.clone()),
        );
        let parts = (head, sampled_textures, storage_images);
        if let Some(found) = backend.translations.get(TranslationKey::view(&parts)) {
            return found.clone().map(|stage| (stage, key));
        }
        let cache_key = TranslationKey::new(parts.0, sampled_textures, storage_images);
        let resolution_scale = self
            .gpu
            .as_ref()
            .unwrap()
            .renderer
            .resolution_scale()
            .terms();
        // Programs reading the texture pool need the device to hold it.
        let pool_ready = self
            .gpu
            .as_ref()
            .unwrap()
            .renderer
            .gpu
            .texture_pool_layout
            .is_some();
        let mut notes: Vec<String> = Vec::new();
        let mut builtin = false;
        let translated = {
            let parameters = Parameters {
                binding_base: base[0],
                resolution_scale,
                scaling_base: [base[1], base[2]],
                mesh,
                previous_stores,
                generic_input_types,
                fragment_output_types,
                workgroup_size: [compute[0], compute[1], compute[2]],
                // Compute shared memory from the control section; zero
                // (graphics) is raised to 48 KiB, as zero aborts the
                // recompiler on shared accesses.
                shared_memory_size: if compute[3] == 0 { 0xc000 } else { compute[3] },
                // Local (per-invocation stack) memory: without it the
                // recompiler drops stores at constant offsets.
                local_memory_size: compute[4],
                native_pointers,
                subgroup_uniform_control_flow: self
                    .gpu
                    .as_ref()
                    .unwrap()
                    .renderer
                    .gpu
                    .subgroup_uniform_control_flow,
                // Instrument only these stage keys when a trace of every
                // translated stage would be too expensive to reach the frame.
                vertex_trace: super::debug_var("ECHORA_VERTEX_TRACE_PROGRAMS")
                    .ok()
                    .map(|keys| {
                        keys.split(',').any(|item| {
                            u64::from_str_radix(item.trim().trim_start_matches("0x"), 16) == Ok(key)
                        })
                    }),
            };
            // ECHORA_SHADER_TRACE=FILE (debugging): each translation's
            // stage key and parameters, appended before it runs, so the
            // last line names a translation that aborts the process.
            if let Some(path) = super::debug_var_os("ECHORA_SHADER_TRACE") {
                use std::io::Write as _;
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = writeln!(file, "{key:016x} {parameters:?}");
                }
            }
            // Compute programs see the bindings of the dispatch that
            // first runs them (which constant buffer words are
            // pointers); graphics stages bind every candidate.
            let plugin = |nvn: &Self| {
                if compute[0] != 0 {
                    shader::translate(
                        &code,
                        parameters,
                        &mut PointerProbe {
                            nvn,
                            core,
                            c1: stage_constants.unwrap_or_default(),
                        },
                    )
                } else {
                    shader::translate(&code, parameters, &mut shader::NoEnvironment)
                }
            };
            // ECHORA_SHADER_TRANSLATOR: the Rust translator for programs it
            // handles (`rust`), or beside the plugin for a report
            // (`compare`); what it does not handle is noted by reason.
            // ECHORA_PLUGIN_PROGRAMS=<stage key>[,...] (debugging): those
            // stages from the plugin whatever the translator, to tell a Rust
            // translation's fault from its neighbours'.
            // The plugin ABI has no attachment numeric types.
            let translator = if typed_outputs {
                shader::Translator::Rust
            } else if super::debug_var("ECHORA_PLUGIN_PROGRAMS").is_ok_and(|keys| {
                keys.split(',')
                    .any(|item| item.trim() == format!("{key:016x}"))
            }) {
                shader::Translator::Plugin
            } else {
                shader::Translator::from_env()
            };
            // A program reading the texture pool (set 1) needs a device
            // that holds it; elsewhere such programs stay with the plugin.
            let rust = (translator != shader::Translator::Plugin)
                .then(|| {
                    shader::translate_rust_with_bound_images(
                        &code,
                        &parameters,
                        constants_for_translation,
                        sampled_textures,
                        storage_images,
                    )
                })
                .map(|result| {
                    result.and_then(|translated| {
                        if translated.texture_pool_bindings == 0 || pool_ready {
                            Ok(translated)
                        } else {
                            Err(echora_shader_abi::Unsupported {
                                reason: "the device cannot hold the texture pool".into(),
                                offset: None,
                            })
                        }
                    })
                });
            let result = match (translator, rust) {
                (shader::Translator::Rust, Some(Ok(translated))) => {
                    builtin = true;
                    notes.push("stat: rust translator programs".into());
                    Ok(translated)
                }
                (_, Some(Err(unsupported))) => {
                    notes.push(format!("rust translator: {}", unsupported.reason));
                    if shader::available() && !typed_outputs {
                        plugin(self)
                    } else {
                        Err(match unsupported.offset {
                            Some(offset) => format!("{} (at byte {offset:#x})", unsupported.reason),
                            None => unsupported.reason,
                        })
                    }
                }
                (shader::Translator::Compare, Some(Ok(rust))) => {
                    let plugin = plugin(self);
                    if let Ok(plugin) = &plugin {
                        notes.push(match shader::compare(plugin, &rust) {
                            Some(difference) => format!("rust translator differs: {difference}"),
                            None => "stat: rust translator alike".into(),
                        });
                    }
                    plugin
                }
                _ => plugin(self),
            };
            result
                .map(Arc::new)
                .map_err(|error| format!("stage {key:016x}: {error}"))
        };
        // A refused program whose cached code is not what guest memory holds
        // now (written after its first bytes were read) is translated again
        // from the current bytes, once.
        if translated.is_err()
            && !self.stage_code_retry
            && self.stage_code_changed(core, gpu, &code)
        {
            self.stage_code_retry = true;
            let again = self.translate_stage(
                core,
                gpu,
                base,
                previous_stores,
                generic_input_types,
                compute,
                mesh,
                stage_constants,
                sampled_textures,
                storage_images,
            );
            self.stage_code_retry = false;
            return again;
        }
        let backend = self.gpu.as_mut().unwrap();
        for note in notes {
            backend.note(note);
        }
        // Without a translator plugin, a program the Rust translator does
        // not handle is reported once (its translation is kept as failed)
        // and the draws and dispatches that use it are skipped, so the game
        // goes on; ECHORA_UNTRANSLATED_STOP=1 stops the run with the report
        // instead. Nothing is drawn wrong in silence either way.
        // A failed fragment specialization can keep the general shader.
        if let Err(error) = &translated
            && (stage_constants.is_none() || compute[0] != 0)
            && (typed_outputs || !shader::available())
        {
            // The refused code, for a report: in the shader cache directory
            // as failed-stage-<key>.code.
            let mut kept = String::new();
            if let Some(directory) = super::debug_var_os("ECHORA_SHADER_CACHE") {
                let path =
                    std::path::Path::new(&directory).join(format!("failed-stage-{key:016x}.code"));
                if std::fs::write(&path, code.as_slice()).is_ok() {
                    kept = format!(" (code in {})", path.display());
                }
            }
            if super::debug_var_os("ECHORA_UNTRANSLATED_STOP").is_some_and(|value| value == "1") {
                backend.renderer.fatal = Some(format!("untranslated shader: {error}"));
            } else {
                eprintln!(
                    "gpu: untranslated shader, its draws and dispatches skipped: {error}{kept}"
                );
                backend.stat("stat: untranslated shaders", 1);
            }
        }
        if let Ok(stage) = &translated
            && stage.texture_pool_bindings != 0
            && let Some(reads) = shader::handle_reads::HandleReads::from_program(&code)
        {
            backend
                .handle_reads
                .insert(Arc::as_ptr(stage) as usize, Arc::new(reads));
        }
        if builtin
            && let Ok(stage) = &translated
            && stage.may_write_page_table()
        {
            let id = Arc::as_ptr(stage) as usize;
            if stage.stage == Stage::Compute {
                if let Some(plan) = shader::Reduction::from_program(&code, jump_targets.as_deref())
                {
                    backend.reductions.insert(id, plan);
                }
                if let Some(writes) = shader::handle_reads::GlobalWrites::from_program(&code) {
                    let local = [compute[0], compute[1], compute[2]].map(|size| size.max(1));
                    backend.global_writes.insert(id, (writes, local));
                }
            }
            let writes = if stage.stage == Stage::Compute {
                shader::handle_reads::UniformWriteRanges::from_compute_program(
                    &code,
                    constants_for_translation,
                )
            } else {
                shader::handle_reads::UniformWriteRanges::from_program(&code)
            };
            if let Some(writes) = writes {
                backend.uniform_writes.insert(id, writes);
            }
        }
        if builtin
            && let Ok(stage) = &translated
            && stage.stage == Stage::Fragment
            && stage_constants.is_none()
            && stage.descriptors.iter().any(|descriptor| {
                descriptor.kind() == DescriptorKind::UniformBuffer && descriptor.index == 1
            })
            && backend
                .jump_tables
                .entry(key)
                .or_insert_with(|| {
                    shader::JumpTables::from_fragment_program(&code).map(StageJumps::new)
                })
                .is_some()
        {
            backend
                .fragment_jump_stages
                .insert(Arc::as_ptr(stage) as usize);
        }
        backend.translations.insert(cache_key, translated.clone());
        translated.map(|stage| (stage, key))
    }

    /// The memory a raw storage pointer candidate of a compute program
    /// names (`Descriptor::flags` bit 5): the eight bytes at its place in
    /// c0 (`c0`, as filled), the stage's constants (c1) or bound uniform
    /// buffer `index - 3`, read through `indirect_offset` when set. The
    /// pointer carries no size: the binding runs to the end of its memory
    /// pool, at most `NATIVE_STORAGE_SPAN`. `None` when it maps nowhere.
    fn native_pointer(
        &mut self,
        core: &mut Guest,
        descriptor: &shader::Descriptor,
        c0: &[u8],
        c1: &[u8],
    ) -> Result<Option<(u64, u64)>, String> {
        let at = descriptor.cbuf_offset as usize;
        let mut word = [0u8; 8];
        match descriptor.cbuf_index {
            0 => match c0.get(at..at + 8) {
                Some(bytes) => word.copy_from_slice(bytes),
                None => return Ok(None),
            },
            1 => match c1.get(at..at + 8) {
                Some(bytes) => word.copy_from_slice(bytes),
                _ => return Ok(None),
            },
            2 => return Ok(None),
            index => {
                let Some(bind) = self
                    .render
                    .bound_uniforms
                    .get(5, u64::from(index - 3))
                    .map(|bind| (bind.x[3], bind.x[4]))
                else {
                    return Ok(None);
                };
                if at as u64 + 8 > bind.1 {
                    return Ok(None);
                }
                if !self.read_gpu_word(core, bind.0 + at as u64, &mut word)? {
                    return Ok(None);
                }
            }
        }
        let mut pointer = u64::from_le_bytes(word);
        if descriptor.indirect_offset != u32::MAX {
            let at = pointer.wrapping_add(u64::from(descriptor.indirect_offset));
            if !self.read_gpu_word(core, at, &mut word)? {
                return Ok(None);
            }
            pointer = u64::from_le_bytes(word);
        }
        let base = pointer & !15;
        Ok(self
            .pool_for(base)
            .map(|(_, remaining)| (base, remaining.min(NATIVE_STORAGE_SPAN))))
    }

    /// The eight bytes at GPU address `address`, after the dispatch results
    /// that may have written them; false when no pool maps it.
    fn read_gpu_word(
        &mut self,
        core: &mut Guest,
        address: u64,
        word: &mut [u8; 8],
    ) -> Result<bool, String> {
        let Ok(guest) = self.gpu_to_guest(address, 8) else {
            return Ok(false);
        };
        self.resolve_storage(core, Some(guest..guest + 8))?;
        Ok(core.memory.read(guest, word).is_ok())
    }

    /// The constants a stage's control section places beside its code.
    fn stage_constants_of(&self, core: &Guest, stage: super::Args) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        self.read_stage_constants(core, stage, &mut bytes)?;
        Some(bytes)
    }

    fn read_stage_constants(
        &self,
        core: &Guest,
        stage: super::Args,
        bytes: &mut Vec<u8>,
    ) -> Option<()> {
        let (code, control) = (stage.x[0], stage.x[1]);
        let size = core.memory.read_u32(control + 0x3c).ok()?;
        let offset = core.memory.read_u32(control + 0x40).ok()?;
        if size == 0 || size > 0x10000 {
            return None;
        }
        let guest = self
            .gpu_to_guest(code + u64::from(offset), u64::from(size))
            .ok()?;
        bytes.resize(size as usize, 0);
        core.memory.read(guest, bytes).ok()
    }

    /// The stage of `program` bound for stage bit `bit` (0 vertex, 1
    /// fragment): a program may hold one stage, or several (SetShadersExt
    /// gives one program both), told apart by the shader program header's
    /// type (word 0 bits 10..13: 1 vertex, 5 pixel; Maxwell SPH layout).
    fn program_stage(&self, core: &Guest, program: u64, bit: u32) -> Result<super::Args, String> {
        let program = self
            .objects
            .get(&program)
            .ok_or("bound program is not initialized")?;
        let mut stages = super::PROGRAM_STAGE_KEYS
            .iter()
            .map_while(|key| program.state.get(*key).copied());
        let first = stages.next().ok_or("bound program has no shaders")?;
        let Some(second) = stages.next() else {
            return Ok(first);
        };
        let wanted = match bit {
            0 => 1,
            1 => 5,
            _ => return Err(format!("stage bit {bit} is not modeled")),
        };
        [first, second]
            .into_iter()
            .chain(stages)
            .find(|stage| {
                self.stage_code(core, stage.x[0]).is_some_and(|(code, _)| {
                    code.len() >= 4
                        && (u32::from_le_bytes([code[0], code[1], code[2], code[3]]) >> 10) & 0xf
                            == wanted
                })
            })
            .ok_or_else(|| format!("bound program has no stage of type {wanted}"))
    }

    fn bound_program(&mut self, core: &Guest) -> Result<Arc<BoundProgram>, String> {
        // The same programs as the last draw, within a present and with no
        // flush of guest memory since (program code is revalidated once a
        // present, as textures are): its stages again.
        let bind = |bit: u32| {
            self.render
                .state
                .get(super::program_key(bit))
                .map(|command| command.x[1])
        };
        let attributes = self
            .render
            .state
            .get("BindVertexAttribState")
            .map(|command| command.states.clone())
            .unwrap_or_default();
        let stamp = (self.presented_frames, self.flush_epoch);
        if self.program_memo.0 != stamp {
            self.program_memo = (stamp, HashMap::default());
        }
        let key = bind(0)
            .zip(bind(1))
            .map(|(vertex, fragment)| (vertex, fragment, self.fragment_output_types()));
        if let Some(key) = key
            && let Some((memo_attributes, bound)) = self.program_memo.1.get(&key)
            && attributes.ptr_eq(memo_attributes)
        {
            return Ok(bound.clone());
        }
        let bound = Arc::new(self.resolve_bound_program(core)?);
        if let Some(key) = key {
            self.program_memo.1.insert(key, (attributes, bound.clone()));
        }
        Ok(bound)
    }

    fn resolve_bound_program(&mut self, core: &Guest) -> Result<BoundProgram, String> {
        let entry = |bit| {
            let bind = self
                .render
                .state
                .get(super::program_key(bit))
                .ok_or_else(|| format!("no program bound for stage {bit}"))?;
            self.program_stage(core, bind.x[1], bit)
        };
        let entries = [entry(0)?, entry(1)?];
        let addresses = entries.map(|stage| stage.x[0]);
        let types = self
            .render
            .state
            .get("BindVertexAttribState")
            .map_or([0; 32], |bind| generic_input_types(&bind.states));
        let vertex_layout = GraphicsStageLayout {
            generic_inputs: types,
            ..Default::default()
        };
        let (vertex, vertex_key) =
            self.translate_graphics_stage(core, addresses[0], vertex_layout, &[])?;
        let binding_base = vertex
            .descriptors
            .iter()
            .map(|descriptor| descriptor.binding + descriptor.count)
            .max()
            .unwrap_or(0);
        let count = |kind| {
            vertex
                .descriptors
                .iter()
                .filter(|descriptor| descriptor.kind() == kind)
                .count() as u32
        };
        let base = [
            binding_base,
            count(DescriptorKind::Texture),
            count(DescriptorKind::Image),
        ];
        // Fragment inputs the vertex stage does not write read as zero, so
        // the fragment stage is translated against the vertex stage's stores.
        let fragment_layout = GraphicsStageLayout {
            base,
            previous_stores: Some(vertex.stores),
            ..Default::default()
        };
        let (fragment, fragment_key) =
            self.translate_graphics_stage(core, addresses[1], fragment_layout, &[])?;
        if vertex.stage != Stage::Vertex || fragment.stage != Stage::Fragment {
            return Err(format!(
                "bound stages are {:?} and {:?}",
                vertex.stage, fragment.stage
            ));
        }
        let mut formats = [0; 32];
        if let Some(state) = self.render.state.get("BindVertexAttribState") {
            for constant in &vertex.spec_constants {
                if let echora_shader_abi::SpecMeaning::VertexFormat(location) = constant.meaning {
                    let location = usize::from(location);
                    formats[location] = state
                        .states
                        .get(location)
                        .and_then(|props| props.get("Format"))
                        .and_then(|value| vertex_format(value.x[0] as u32))
                        .map_or(0, |format| format.encode() as u16);
                }
            }
        }
        let mut program = BoundProgram::new(
            (vertex_key, fragment_key),
            Box::new([vertex, fragment]),
            Box::new([(entries[0], vertex_layout), (entries[1], fragment_layout)]),
        );
        program.pipeline.vertex_formats = formats;
        Ok(program)
    }

    /// The task (if any), mesh and fragment stages of the programs bound for
    /// a mesh draw: their keys, translations and stage entries. A mesh
    /// program writes the stage buffer, and its control
    /// section gives its largest vertex and primitive counts at +0x60 (low
    /// and high half) and its threads at +0x58; a task program has nothing
    /// at +0x60, and its +0x58 is laid out as SET_MESH_INIT_SHADER (threads
    /// 5:0, payload lines 30:22); a vertex program has neither. Without a task the mesh program sits in
    /// the vertex slot (its header names a vertex program), after one in the
    /// tessellation slot; a pass-through geometry program bound with it
    /// lists the per-primitive outputs.
    fn bound_mesh_program(&mut self, core: &Guest) -> Result<Arc<BoundProgram>, String> {
        // As `bound_program`: the same binds within a present and with no
        // shader-code flush or program change since give the same stages.
        let binds = std::array::from_fn(|slot| {
            if slot == nvn_stage(Stage::Compute) as usize {
                return None;
            }
            self.render
                .state
                .get(super::program_key(slot as u32))
                .map(|bind| bind.x[1])
        });
        let stamp = (self.presented_frames, self.flush_epoch);
        if self.mesh_program_memo.0 != stamp {
            self.mesh_program_memo = (stamp, HashMap::default());
        }
        let key = (binds, self.fragment_output_types());
        if let Some(found) = self.mesh_program_memo.1.get(&key) {
            return Ok(found.clone());
        }
        let found = Arc::new(self.resolve_bound_mesh_program(core)?);
        self.mesh_program_memo.1.insert(key, found.clone());
        Ok(found)
    }

    fn resolve_bound_mesh_program(&mut self, core: &Guest) -> Result<BoundProgram, String> {
        // The graphics stages' programs: the COMPUTE bit's (5, NVN's
        // 0x20) is not one. A program bound for every bit (0xff, as the
        // game binds its tile classifier) stays in the compute slot while
        // later graphics binds (0xdf) replace the rest; its fragment stage
        // then drew every following mesh draw.
        let programs = self
            .render
            .state
            .iter()
            .filter(|(key, _)| key.starts_with("BindProgram@") && **key != "BindProgram@5")
            .map(|(_, bind)| bind.x[1]);
        // For the skip reasons: each bound bit's program and its stages'
        // header types and +0x60 words.
        let bound = || {
            self.render
                .state
                .iter()
                .filter_map(|(key, bind)| Some((key.strip_prefix("BindProgram@")?, bind)))
                .map(|(bit, bind)| {
                    let stages: Vec<String> = super::PROGRAM_STAGE_KEYS
                        .into_iter()
                        .filter_map(|key| {
                            let stage = self.objects.get(&bind.x[1])?.state.get(key)?;
                            let (code, _) = self.stage_code(core, stage.x[0])?;
                            let kind = code.get(..4).map_or(0, |word| {
                                (u32::from_le_bytes(word.try_into().unwrap()) >> 10) & 0xf
                            });
                            let sizes = core.memory.read_u32(stage.x[1] + 0x60).unwrap_or(0);
                            Some(format!("t{kind}/{sizes:x}"))
                        })
                        .collect();
                    format!("{bit}:{}", stages.join("+"))
                })
                .collect::<Vec<_>>()
                .join(" ")
        };
        let mut stages: Vec<super::Args> = Vec::new();
        for program in programs {
            let Some(object) = self.objects.get(&program) else {
                continue;
            };
            for key in super::PROGRAM_STAGE_KEYS {
                if let Some(stage) = object.state.get(key) {
                    if !stages.iter().any(|known| known.x[0] == stage.x[0]) {
                        stages.push(*stage);
                    }
                }
            }
        }
        let control = |stage: &super::Args, offset: u64| {
            core.memory.read_u32(stage.x[1] + offset).unwrap_or(0)
        };
        let (mut task, mut mesh, mut fragment, mut geometry) = (None, None, None, None);
        for stage in &stages {
            let Some((code, _)) = self.stage_code(core, stage.x[0]) else {
                continue;
            };
            if code.len() < 0x50 {
                continue;
            }
            let kind = (u32::from_le_bytes([code[0], code[1], code[2], code[3]]) >> 10) & 0xf;
            match kind {
                5 => fragment = Some(*stage),
                4 => {
                    let mut header = [0u8; 0x50];
                    header.copy_from_slice(&code[..0x50]);
                    geometry = Some(header);
                }
                1 | 3 if control(stage, 0x60) != 0 => mesh = Some((*stage, kind)),
                // A task program's threads (+0x58 bits 5:0) are never 0; a
                // vertex program has 0 there. One is still bound from the
                // draws before when a mesh program replaces only other
                // stages (the game's first mesh draws after the opening
                // movie): it takes no part in the mesh draw.
                1 if control(stage, 0x58) & 0x3f != 0 => task = Some(*stage),
                _ => {}
            }
        }
        let (mesh, _) = mesh.ok_or_else(|| format!("no mesh program is bound ({})", bound()))?;
        let fragment = fragment.ok_or_else(|| {
            format!(
                "no fragment program is bound with the mesh program ({})",
                bound()
            )
        })?;
        let sizes = control(&mesh, 0x60);
        let (vertices, primitives) = (sizes & 0xffff, sizes >> 16);
        // Triangles, the only mesh output topology the recompiler takes.
        let shader_a = 4 | (vertices & 0x1ff) << 4 | (primitives & 0x3ff) << 13;
        let shader_b = (control(&mesh, 0x58) & 0x3f) << 20;
        let task_init = task.map(|task| control(&task, 0x58));
        let init = task_init.unwrap_or(control(&mesh, 0x58) & !0x3f);
        let advance = |stage: &Translated, base: [u32; 3]| {
            let count = |kind| {
                stage
                    .descriptors
                    .iter()
                    .filter(|descriptor| descriptor.kind() == kind)
                    .count() as u32
            };
            [
                stage
                    .descriptors
                    .iter()
                    .map(|descriptor| descriptor.binding + descriptor.count)
                    .max()
                    .unwrap_or(base[0])
                    .max(base[0]),
                base[1] + count(DescriptorKind::Texture),
                base[2] + count(DescriptorKind::Image),
            ]
        };
        let (mut translated, mut entries) = (Vec::new(), Vec::new());
        let mut base = [0u32; 3];
        let mut keys = 0u64;
        if let (Some(task), Some(init)) = (task, task_init) {
            let parameters = MeshParameters {
                task: true,
                registers: [shader_a, shader_b, init],
                primitive_header: None,
            };
            let layout = GraphicsStageLayout {
                base,
                mesh: Some(parameters),
                ..Default::default()
            };
            let (stage, key) = self.translate_graphics_stage(core, task.x[0], layout, &[])?;
            if stage.stage != Stage::Task {
                return Err(format!("the task program translated as {:?}", stage.stage));
            }
            base = advance(&stage, base);
            keys = key;
            translated.push(stage);
            entries.push((task, layout));
        }
        let parameters = MeshParameters {
            task: false,
            registers: [shader_a, shader_b, init],
            primitive_header: geometry,
        };
        let layout = GraphicsStageLayout {
            base,
            mesh: Some(parameters),
            ..Default::default()
        };
        let (stage, key) = self.translate_graphics_stage(core, mesh.x[0], layout, &[])?;
        if stage.stage != Stage::Mesh {
            return Err(format!("the mesh program translated as {:?}", stage.stage));
        }
        base = advance(&stage, base);
        let stores = stage.stores;
        keys = keys.rotate_left(1) ^ key;
        translated.push(stage);
        entries.push((mesh, layout));
        let layout = GraphicsStageLayout {
            base,
            previous_stores: Some(stores),
            ..Default::default()
        };
        let (stage, fragment_key) =
            self.translate_graphics_stage(core, fragment.x[0], layout, &[])?;
        if stage.stage != Stage::Fragment {
            return Err(format!(
                "the fragment program translated as {:?}",
                stage.stage
            ));
        }
        translated.push(stage);
        entries.push((fragment, layout));
        // Mesh programs never share a key with vertex programs' pipelines.
        Ok(BoundProgram::new(
            (keys ^ 0x6d65_7368, fragment_key),
            translated.into(),
            entries.into(),
        ))
    }

    fn translate_graphics_stage(
        &mut self,
        core: &Guest,
        address: u64,
        layout: GraphicsStageLayout,
        sampled_textures: &[shader::SampledTexture],
    ) -> Result<(Arc<Translated>, u64), String> {
        self.translate_stage(
            core,
            address,
            layout.base,
            layout.previous_stores,
            layout.generic_inputs,
            [0; 5],
            layout.mesh,
            None,
            sampled_textures,
            &[],
        )
    }

    /// A mesh draw's workgroups: DrawMeshTasks(cmd, first, count) draws
    /// `count` groups (from 0 only), DrawMeshTasksIndirect(cmd, address)
    /// reads one u32 group count at that GPU address, from the device
    /// buffer when the GPU may have written it.
    fn mesh_groups(
        &mut self,
        core: &mut Guest,
        command: &Command,
        read_spans: &mut Vec<SharedRange>,
    ) -> Result<MeshGroups, String> {
        match command.name {
            "nvnCommandBufferDrawMeshTasks" => {
                let (first, count) = (command.x[1] as u32, command.x[2] as u32);
                if first != 0 {
                    return Err(format!("mesh tasks from group {first}"));
                }
                // ECHORA_DIAG_TASK_GROUPS (diagnostic runs only), as the
                // indirect draws' bound.
                let bound = super::debug_var("ECHORA_DIAG_TASK_GROUPS")
                    .ok()
                    .and_then(|value| value.parse::<u32>().ok())
                    .unwrap_or(u32::MAX);
                Ok(MeshGroups::Direct([count.min(bound), 1, 1]))
            }
            "nvnCommandBufferDrawMeshTasksIndirect" => {
                let length = 4;
                let address = command.x[1];
                let guest = self.gpu_to_guest(address, length)?;
                let read_count = |core: &Guest<'_>| {
                    core.memory
                        .read_u32(guest)
                        .map_err(|trap| format!("reading GPU {address:#x}: {trap:?}"))
                };
                // ECHORA_MESH_LOG (debugging): each indirect mesh draw's
                // group counts as the GPU wrote them (waits for the GPU).
                if super::debug_var_os("ECHORA_MESH_LOG").is_some() {
                    self.resolve_gpu_written(core, guest..guest + length)?;
                    let groups = [read_count(core)?, 1, 1];
                    eprintln!(
                        "mesh indirect present {} at {address:#x}: groups {groups:?}",
                        self.presented_frames
                    );
                }
                self.diagnostic_probe(core)?;
                if let Some((buffer, offset)) =
                    self.indirect_arguments(core, guest, length, |span| read_spans.push(span))?
                {
                    return Ok(MeshGroups::Indirect { buffer, offset });
                }
                Ok(MeshGroups::Direct([read_count(core)?, 1, 1]))
            }
            other => Err(format!("{other} is not modeled on the GPU")),
        }
    }

    /// ECHORA_DIAG_PROBE=GPU address,... (diagnostic): at the first
    /// indirect mesh draw, each address's page table entry and the u32 the
    /// CPU sees there (printed now), and the u32 the GPU reads through that
    /// entry in command order (printed with the indirect counts, also when
    /// a wait stalls or the device is lost).
    fn diagnostic_probe(&mut self, core: &mut Guest) -> Result<(), String> {
        static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let Ok(list) = super::debug_var("ECHORA_DIAG_PROBE") else {
            return Ok(());
        };
        if DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        use echora_shader_abi::PAGE_SHIFT;
        let table = self.page_table(core)?;
        let addresses: Vec<u64> = list
            .split(',')
            .filter_map(|item| u64::from_str_radix(item.trim().trim_start_matches("0x"), 16).ok())
            .collect();
        let mut device = Vec::new();
        for address in addresses {
            let entry = self.gpu.as_ref().and_then(|backend| {
                let build = backend.page_build.as_ref()?;
                let index = (address >> PAGE_SHIFT).checked_sub(build.first)? as usize;
                build.entries.get(index).copied()
            });
            let cpu = self
                .gpu_to_guest(address, 4)
                .ok()
                .and_then(|guest| core.memory.read_u32(guest).ok());
            eprintln!(
                "probe present {} GPU {address:#x}: table {:#x}+{} pages, entry {entry:x?}, CPU word {cpu:x?}",
                self.presented_frames, table.first_page, table.page_count
            );
            if let Some(entry) = entry.filter(|entry| *entry != 0) {
                device.push(entry + (address & ((1 << PAGE_SHIFT) - 1)));
            }
        }
        self.gpu
            .as_mut()
            .unwrap()
            .renderer
            .probe_device_words(&device)
    }

    /// Guest bytes at GPU address `address`, `size` long.
    fn gpu_bytes(&self, core: &Guest, address: u64, size: u64) -> Result<Vec<u8>, String> {
        let guest = self.gpu_to_guest(address, size)?;
        let mut bytes = vec![0u8; size as usize];
        core.memory
            .read(guest, &mut bytes)
            .map_err(|trap| format!("reading GPU {address:#x}: {trap:?}"))?;
        Ok(bytes)
    }

    /// Level 0 of a sampled guest texture, untiled (block-linear) into
    /// rows of format blocks.
    /// Sampled textures for the flow trace: `t<key>` for render targets,
    /// `u<key>:<w>x<h>:<format>` for uploads of guest memory, marked `~`
    /// when their storage overlaps a render target's texture.
    fn describe_sources<'a>(&self, sources: impl Iterator<Item = &'a TextureSource>) -> String {
        let targets: Vec<(u64, u64)> = self
            .gpu
            .as_ref()
            .map(|backend| backend.renderer.target_keys())
            .unwrap_or_default()
            .into_iter()
            .filter_map(|key| Some((key, self.texture_storage(key)?)))
            .collect();
        let mut keys: Vec<String> = sources
            .map(|source| match source {
                TextureSource::Null => "null".to_string(),
                TextureSource::Target(key) => {
                    format!("t{key:x}@{:x}", self.texture_storage(*key).unwrap_or(0))
                }
                TextureSource::TargetView {
                    key,
                    base_level,
                    level_count,
                    base_layer,
                    layer_count,
                } => format!(
                    "t{key:x}@{:x}[{base_level}+{level_count}/{base_layer}+{layer_count}]",
                    self.texture_storage(*key).unwrap_or(0)
                ),
                TextureSource::Upload {
                    key,
                    width,
                    height,
                    shape,
                    format,
                    texels,
                    ..
                } => {
                    let value = if width * height <= 4 {
                        // Every layer of tiny textures, as floats when
                        // 16-byte texels (R32G32B32A32).
                        if texels.len() % 16 == 0 && texels.len() <= 256 {
                            let floats: Vec<f32> = texels
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|word| f32::from_le_bytes(*word))
                                .collect();
                            format!("={floats:?}")
                        } else {
                            format!("={:02x?}", &texels[..texels.len().min(64)])
                        }
                    } else {
                        String::new()
                    };
                    let base = self.texture_storage(*key);
                    let size = self.texture_storage_size(*key).unwrap_or(0);
                    // Targets over the same storage (~), or inside it (a
                    // mip level or layer of this texture: ^).
                    let shared = targets
                        .iter()
                        .filter_map(|(target, storage)| {
                            let base = base?;
                            if *storage == base {
                                Some(format!("~t{target:x}"))
                            } else if (base..base + size).contains(storage) {
                                Some(format!("^t{target:x}+{:#x}", storage - base))
                            } else {
                                None
                            }
                        })
                        .collect::<String>();
                    format!(
                        "u{key:x}:{width}x{height}:{shape:?}:{format:?}@{:x}{value}{shared}",
                        base.unwrap_or(0)
                    )
                }
            })
            .collect();
        keys.sort();
        format!("[{}]", keys.join(" "))
    }

    /// `key:WxH@storage` of written targets, for the flow trace.
    fn describe_targets(&self, keys: impl Iterator<Item = u64>) -> String {
        let described: Vec<String> = keys
            .map(|key| {
                let (width, height) = self.texture_extent(key).unwrap_or((0, 0));
                let levels = self
                    .objects
                    .get(&key)
                    .and_then(|object| object.builder.get("Levels"))
                    .map_or(1, |value| value.x[0]);
                let format = self
                    .objects
                    .get(&key)
                    .and_then(|object| object.builder.get("Format"))
                    .and_then(|value| crate::nvn_format::info(value.x[0] as u32))
                    .map_or("?", |info| info.name);
                format!(
                    "{key:x}:{width}x{height}/{levels}:{format}@{:x}",
                    self.texture_storage(key).unwrap_or(0)
                )
            })
            .collect();
        format!("[{}]", described.join(" "))
    }

    /// Bytes of a texture object's storage (all levels and layers).
    pub(super) fn texture_storage_size(&self, texture: u64) -> Option<u64> {
        self.texture_storage_layout(texture)
            .map(|layout| layout.bytes)
    }

    fn texture_storage_layout(&self, texture: u64) -> Option<StorageLayout> {
        let mut memo = self.layout_memo.borrow_mut();
        if let Some(&layout) = memo.get(&texture)
            && layout.is_none_or(|l| l.generation == super::debug_generation())
        {
            return layout;
        }
        let layout = self.texture_storage_layout_uncached(texture);
        memo.insert(texture, layout);
        layout
    }

    fn texture_storage_layout_uncached(&self, texture: u64) -> Option<StorageLayout> {
        let object = self.objects.get(&texture).filter(|o| o.kind == "Texture")?;
        let props = self.texture_properties(texture).ok()?;
        let info = crate::nvn_format::info(props.format? as u32)?;
        let (height, depth) =
            texture_height_and_depth(props.target, props.height.unwrap_or(1), props.depth);
        let (depth, layers) = if props.target == 2 {
            (depth, 1)
        } else {
            (1, depth)
        };
        StorageLayout::from_builder(
            &object.builder,
            info,
            [props.width.unwrap_or(1), height, depth],
            layers,
            props.levels,
        )
    }

    /// Look up the registration visible to this queue once for all fields
    /// of a view. A waiting queue can still see an earlier descriptor.
    fn handle_view(&self, handle: u64) -> Option<&super::Bag> {
        let pool = self.render.state.get("SetTexturePool")?.x[1];
        self.render_texture_view(pool, (handle & 0xf_ffff) as u32)
    }

    /// A base mip or layer and a count (zero selects the remaining ones).
    fn view_range(view: Option<&super::Bag>, field: &str) -> Option<(u32, u32)> {
        let range = view?.props.get(field)?;
        Some((range.x[0] as u32, range.x[1] as u32))
    }

    fn view_format(view: Option<&super::Bag>) -> Option<vk::Format> {
        let format = view?.props.get("Format")?.x[0] as u32;
        vk_format(format).or_else(|| astc_vk_format(format))
    }

    fn pool_list_stamp(&self, stage: u32) -> super::PoolListStamp {
        (
            (
                self.texture_epoch,
                self.gpu.as_ref().unwrap().renderer.target_changes,
                self.binding_serial,
                self.presented_frames,
            ),
            self.gpu_writes_now(),
            self.pool_inputs,
            self.stage_binds
                .get(&u64::from(stage))
                .copied()
                .unwrap_or(0),
        )
    }

    /// Resolve a shader's draw-uniform handles against the same constant
    /// and storage buffers that are about to be passed to the GPU.
    fn shader_pool_handles(
        &mut self,
        core: &mut Guest,
        stage: &Arc<Translated>,
        mut constant: impl FnMut(&Guest, u8, usize) -> Option<u32>,
        bound_storage: impl Fn(u64, u64) -> bool,
    ) -> Vec<u64> {
        let Some(reads) = self
            .gpu
            .as_ref()
            .and_then(|backend| backend.handle_reads.get(&(Arc::as_ptr(stage) as usize)))
            .cloned()
        else {
            return Vec::new();
        };
        let mut handles = Vec::new();
        reads.evaluate(
            |input| match input {
                shader::handle_reads::Input::Constant { bank, offset } => {
                    constant(core, bank, usize::from(offset))
                }
                shader::handle_reads::Input::GlobalWord {
                    address,
                    word,
                    words,
                } => {
                    let length = 4 * u64::from(words);
                    if !address.is_multiple_of(length) || !bound_storage(address, length) {
                        return None;
                    }
                    // Validate the full shader load, then synchronize only
                    // the word the handle expression actually reads.
                    let offset = 4 * u64::from(word);
                    let guest = self.gpu_to_guest(address, length).ok()? + offset;
                    self.resolve_queued_buffer_read(core, address + offset, guest, 4)
                        .ok()?;
                    core.memory.read_u32(guest).ok()
                }
            },
            |handle| {
                if handle & echora_shader_abi::TEXTURE_INDEX_MASK
                    < echora_shader_abi::TEXTURE_POOL_CAPACITY
                {
                    handles.push(u64::from(handle));
                }
            },
        );
        handles.sort_unstable();
        handles.dedup();
        handles
    }

    /// Texture pool entries for a program stage that reads the pool: the
    /// textures bound to NVN stage `nvn` (c2 from 0x20, 8 bytes per slot),
    /// plus handles read from the stage's other inputs. Handles that do
    /// not resolve are left out.
    fn pool_entries(
        &mut self,
        core: &mut Guest,
        nvn: u32,
        additional: &[u64],
    ) -> Result<std::sync::Arc<[echora_gpu::pool::PoolEntry]>, String> {
        // (The renderer's counts from pool writes reach the statistics
        // with the page table's at each present.)
        let key = self.pool_list_stamp(nvn);
        if let Some(cached) = self.pool_entry_cache.get(&nvn)
            && cached.stamp == key
            && cached.additional == additional
        {
            let list = cached.entries.clone();
            self.gpu
                .as_mut()
                .unwrap()
                .stat("stat: pool entry lists reused", 1);
            return Ok(list);
        }
        // Keep the same shared array when a GPU write changed the generation
        // but all its bindings still resolve to the same source and sampler.
        self.evict_bindings();
        let key = self.pool_list_stamp(nvn);
        if let Some(mut cached) = self.pool_entry_cache.remove(&nvn) {
            let previous = cached.stamp;
            if cached.additional == additional
                && (previous.0, previous.2, previous.3) == (key.0, key.2, key.3)
                && cached
                    .handles
                    .iter()
                    .zip(cached.entries.iter())
                    .all(|(&handle, entry)| {
                        if matches!(entry.source, TextureSource::Null) {
                            return self.is_default_null_texture(handle);
                        }
                        self.with_memoized_binding(handle, |binding| {
                            entry.matches_binding(&binding.source, &binding.sampler)
                        }) == Some(true)
                    })
            {
                cached.stamp = key;
                let list = cached.entries.clone();
                self.pool_entry_cache.insert(nvn, cached);
                self.gpu
                    .as_mut()
                    .unwrap()
                    .stat("stat: pool entry lists reused", 1);
                return Ok(list);
            }
            let backend = self.gpu.as_mut().unwrap();
            for (changed, name) in [
                (
                    previous.0 != key.0,
                    "stat: pool entry lists remade: memo stamp",
                ),
                (
                    previous.1 != key.1,
                    "stat: pool entry lists remade: GPU writes",
                ),
                (
                    previous.2 != key.2,
                    "stat: pool entry lists remade: registrations or queue",
                ),
                (
                    previous.3 != key.3,
                    "stat: pool entry lists remade: stage binds",
                ),
            ] {
                if changed {
                    backend.stat(name, 1);
                }
            }
        }
        let stage = u64::from(nvn);
        let mut handles: Vec<u64> = self.render.bound_textures.handles(stage).collect();
        handles.extend_from_slice(additional);
        // A dynamically indexed shader can read slot zero even if no stage
        // binding listed it. Preserve an explicit registration over the default.
        if self
            .render
            .state
            .get("SetTexturePool")
            .is_some_and(|bind| self.render_texture_descriptor(bind.x[1], 0).is_some())
        {
            handles.push(0);
        }
        handles.sort_unstable();
        handles.dedup();
        // Resolved handles are kept for the present as the draw path's
        // bindings are (`binding_memo`, same stamp).
        let stamp = (
            self.binding_epoch,
            0,
            self.binding_serial,
            // Across presents: entries are revalidated per present
            // (`memoized_binding`); texture and target changes evict what
            // they touch (`evict_bindings`).
            0,
        );
        if self.binding_memo.0 != stamp {
            self.binding_memo = (stamp, Default::default());
        }
        // Resolving a handle can evict a binding already in the list
        // (another handle's storage resolve stores GPU writes and evicts
        // what they touch): the list is kept under the stamp from before
        // the loop, so any such change has it checked or made again.
        let started = self.pool_list_stamp(nvn);
        let mut entries = Vec::with_capacity(handles.len());
        let mut resolved_handles = Vec::with_capacity(handles.len());
        let mut cacheable = true;
        for handle in handles {
            if self.is_default_null_texture(handle) {
                resolved_handles.push(handle);
                entries.push(echora_gpu::pool::PoolEntry {
                    texture: 0,
                    sampler: (handle >> echora_shader_abi::SAMPLER_INDEX_SHIFT & 0xfff) as u32,
                    source: TextureSource::Null,
                    sampler_state: Sampler::default(),
                });
                continue;
            }
            if let Some((source, sampler_state, _)) = self.memoized_binding(handle) {
                resolved_handles.push(handle);
                entries.push(echora_gpu::pool::PoolEntry {
                    texture: (handle & u64::from(echora_shader_abi::TEXTURE_INDEX_MASK)) as u32,
                    sampler: (handle >> echora_shader_abi::SAMPLER_INDEX_SHIFT & 0xfff) as u32,
                    source,
                    sampler_state,
                });
                continue;
            }
            let Ok(texture) = self.handle_texture(handle) else {
                self.gpu
                    .as_mut()
                    .unwrap()
                    .stat("stat: texture pool handles unresolved", 1);
                continue;
            };
            let (source, storage) = self.resolve_sampled_texture(core, texture)?;
            let source = self.through_view(source, handle);
            let sampler_state = self.binding_sampler(handle, texture, &source);
            let (_, memoized) =
                self.remember_binding(handle, texture, source.clone(), sampler_state, storage);
            cacheable &= memoized;
            resolved_handles.push(handle);
            entries.push(echora_gpu::pool::PoolEntry {
                texture: (handle & u64::from(echora_shader_abi::TEXTURE_INDEX_MASK)) as u32,
                sampler: (handle >> echora_shader_abi::SAMPLER_INDEX_SHIFT & 0xfff) as u32,
                source,
                sampler_state,
            });
        }
        let list: std::sync::Arc<[echora_gpu::pool::PoolEntry]> = entries.into();
        if self.pool_list_stamp(nvn) != started {
            self.gpu
                .as_mut()
                .unwrap()
                .stat("stat: pool entry lists changed while made", 1);
        }
        if cacheable {
            self.pool_entry_cache.insert(
                nvn,
                super::CachedPoolEntries {
                    stamp: started,
                    entries: list.clone(),
                    handles: resolved_handles,
                    additional: additional.to_vec(),
                },
            );
        }
        Ok(list)
    }

    /// The sampler a texture binding samples with: the handle's sampler,
    /// its view's swizzle and format and, for uploads, its view's levels
    /// (a view of those levels: its level 0 is the base, as on the
    /// console; the guest sampler itself stays as the game set it, one
    /// Vulkan sampler for every texture paired with it).
    fn binding_sampler(&self, handle: u64, texture: u64, source: &TextureSource) -> Sampler {
        let mut sampler = self.handle_sampler(handle);
        let view = self.handle_view(handle);
        sampler.components = self.view_components(view, texture);
        sampler.format = Self::view_format(view);
        // A separate texture can name the same render storage in the other
        // color space even when the descriptor has no explicit view format.
        if sampler.format.is_none()
            && let TextureSource::Target(key) | TextureSource::TargetView { key, .. } = source
            && *key != texture
            && let Some(format) = self
                .objects
                .get(&texture)
                .and_then(|object| object.builder.get("Format"))
                .and_then(|value| vk_format(value.x[0] as u32))
            && let Some(target) = self
                .gpu
                .as_ref()
                .and_then(|backend| backend.renderer.target_info(*key))
            && echora_gpu::renderer::srgb_twin(target.format) == Some(format)
        {
            sampler.format = Some(format);
        }
        // A decoded ASTC upload is an RGBA image. Its alternate ASTC view
        // still selects the other color space through the RGBA format.
        if let TextureSource::Upload { key, format, .. } = source
            && matches!(
                *format,
                vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB
            )
            && let Some(view) = sampler.format
            && let Some(encoded) = self
                .objects
                .get(key)
                .and_then(|object| object.builder.get("Format"))
                .and_then(|value| astc_vk_format(value.x[0] as u32))
            && echora_gpu::renderer::srgb_twin(encoded) == Some(view)
        {
            sampler.format = echora_gpu::renderer::srgb_twin(*format);
        }
        if sampler.format.is_some() && super::debug_var_os("ECHORA_GPU_FLOW").is_some() {
            let own = self
                .objects
                .get(&texture)
                .and_then(|object| object.builder.get("Format"))
                .and_then(|value| vk_format(value.x[0] as u32));
            if own != sampler.format {
                eprintln!(
                    "flow sampled view format {:?} of {own:?} on {texture:x}",
                    sampler.format
                );
            }
        }
        // ECHORA_GPU_LOD0=all|uploads|targets (debugging): those textures
        // sample level 0 only.
        if let Ok(which) = super::debug_var("ECHORA_GPU_LOD0") {
            let upload = matches!(source, TextureSource::Upload { .. });
            if which == "all" || (which == "uploads") == upload {
                sampler.base_level_only = true;
            }
        }
        if matches!(source, TextureSource::Upload { .. }) {
            sampler.view_levels = Self::view_range(view, "Levels").filter(|&range| range != (0, 0));
            sampler.view_layers = Self::view_range(view, "Layers").filter(|&range| range != (0, 0));
        }
        sampler
    }

    /// The component mapping of a handle's texture view swizzle: NVN
    /// swizzle values 0 ZERO, 1 ONE, 2..5 R, G, B, A (2, 3, 4, 5 is the
    /// identity; inferred from the application's views, which use that and
    /// 4, 3, 2, 5).
    fn view_components(&self, view: Option<&super::Bag>, texture: u64) -> vk::ComponentMapping {
        let Some(swizzle) = self.view_swizzle(view, texture) else {
            return vk::ComponentMapping::default();
        };
        let component = |value: u64, identity: vk::ComponentSwizzle| match value {
            0 => vk::ComponentSwizzle::ZERO,
            1 => vk::ComponentSwizzle::ONE,
            2 => vk::ComponentSwizzle::R,
            3 => vk::ComponentSwizzle::G,
            4 => vk::ComponentSwizzle::B,
            5 => vk::ComponentSwizzle::A,
            _ => identity,
        };
        let mapping = vk::ComponentMapping {
            r: component(swizzle[0], vk::ComponentSwizzle::R),
            g: component(swizzle[1], vk::ComponentSwizzle::G),
            b: component(swizzle[2], vk::ComponentSwizzle::B),
            a: component(swizzle[3], vk::ComponentSwizzle::A),
        };
        // The identity as IDENTITY, so unswizzled views are shared.
        if [mapping.r, mapping.g, mapping.b, mapping.a]
            == [
                vk::ComponentSwizzle::R,
                vk::ComponentSwizzle::G,
                vk::ComponentSwizzle::B,
                vk::ComponentSwizzle::A,
            ]
        {
            vk::ComponentMapping::default()
        } else {
            mapping
        }
    }

    /// An explicit view mapping overrides the texture's creation-time mapping,
    /// including when the view explicitly restores the identity mapping.
    fn view_swizzle(&self, view: Option<&super::Bag>, texture: u64) -> Option<[u64; 4]> {
        view.and_then(|view| view.props.get("Swizzle"))
            .or_else(|| self.objects.get(&texture)?.builder.get("Swizzle"))
            .map(|swizzle| swizzle.x)
    }

    /// A render target sampled through a handle whose view selects array
    /// layers (or cube faces) samples only those, and a view's mip levels
    /// only those (`mip_targets`).
    fn through_view(&self, source: TextureSource, handle: u64) -> TextureSource {
        let (key, source_level, source_levels) = match source {
            TextureSource::Target(key) => (key, 0, 0),
            TextureSource::TargetView {
                key,
                base_level,
                level_count,
                ..
            } => (key, base_level, level_count),
            TextureSource::Null | TextureSource::Upload { .. } => return source,
        };
        let view = self.handle_view(handle);
        let (mut base_level, mut level_count) = if super::mip_targets() {
            Self::view_range(view, "Levels").unwrap_or((0, 0))
        } else {
            (0, 0)
        };
        let (base_layer, layer_count) = Self::view_range(view, "Layers").unwrap_or((0, 0));
        if (base_level, level_count, base_layer, layer_count) == (0, 0, 0, 0) {
            return source;
        }
        // The view's levels are relative to the texture object, including
        // when it names just part of the render target's mip chain.
        if source_levels != 0 {
            base_level = base_level.min(source_levels - 1);
            let remaining = source_levels - base_level;
            level_count = if level_count == 0 {
                remaining
            } else {
                level_count.min(remaining)
            };
        }
        TextureSource::TargetView {
            key,
            base_level: source_level + base_level,
            level_count,
            base_layer,
            layer_count,
        }
    }

    /// Mip levels a texture object was built with, for its render target
    /// (1 with ECHORA_GPU_NO_MIPS, where every level renders into level 0).
    fn texture_levels(&self, texture: u64) -> u32 {
        if !super::mip_targets() {
            return 1;
        }
        self.texture_properties(texture)
            .map_or(1, |properties| properties.levels.clamp(1, 16))
    }

    /// Guest address of a texture object's storage. A virtual pool has no
    /// storage of its own: its offset resolves through the pool's GPU
    /// range to the physical pool mapped there (MapVirtual).
    /// A texture's storage and NVN format: what tells two textures over one
    /// structure (or one memory) apart.
    pub(super) fn texture_identity(&self, texture: u64) -> Option<(u64, u64)> {
        let format = self.texture_properties(texture).ok()?.format?;
        Some((self.texture_storage(texture)?, format))
    }

    pub(super) fn texture_storage(&self, texture: u64) -> Option<u64> {
        let mut memo = self.storage_memo.borrow_mut();
        let changes = memo.changes;
        if let Some(entry) = memo.direct.get_mut(&texture) {
            let address = entry.address;
            // Only the first hit after a pool change would have missed
            // under whole-cache invalidation.
            if entry.last_change != changes {
                entry.last_change = changes;
                memo.retained_hits += 1;
            }
            return Some(address);
        }
        if let Some(&address) = memo.indirect.get(&texture) {
            return address;
        }
        memo.resolutions += 1;
        let mut owner = None;
        let address = self.texture_storage_uncached(texture, &mut owner);
        if let (Some(pool), Some(address)) = (owner, address) {
            memo.direct.insert(
                texture,
                super::DirectStorage {
                    pool,
                    address,
                    last_change: changes,
                },
            );
            memo.by_pool.entry(pool).or_default().insert(texture);
        } else {
            memo.indirect.insert(texture, address);
        }
        address
    }

    /// A descriptor holds a virtual address, which stays the same while
    /// the memory at that address is remapped.
    pub(super) fn virtual_texture_address(&self, texture: u64) -> Option<u64> {
        let texture = self.object(texture, "Texture").ok()?;
        let storage = texture.builder.get("Storage")?;
        let pool = self.object(storage.x[0], "MemoryPool").ok()?;
        if pool.builder.get("Storage")?.x[0] != 0 {
            return None;
        }
        pool.state.get("GpuAddress")?.x[0].checked_add(storage.x[1])
    }

    fn texture_storage_uncached(&self, texture: u64, direct_pool: &mut Option<u64>) -> Option<u64> {
        let texture = self.objects.get(&texture).filter(|o| o.kind == "Texture")?;
        if let Some(backing) = texture.state.get("RetiredBacking") {
            return Some(backing.x[0]);
        }
        let storage = texture.builder.get("Storage")?;
        let pool = self
            .objects
            .get(&storage.x[0])
            .filter(|o| o.kind == "MemoryPool")?;
        let base = pool.builder.get("Storage")?.x[0];
        if base != 0 {
            *direct_pool = Some(storage.x[0]);
            return Some(base + storage.x[1]);
        }
        let gpu = pool.state.get("GpuAddress")?.x[0] + storage.x[1];
        self.pool_for(gpu).map(|(guest, _)| guest)
    }

    fn texture_backing_of(
        &self,
        object: &super::Object,
        size: u64,
    ) -> Result<TextureBacking, String> {
        if let Some(backing) = object.state.get("RetiredBacking") {
            if size > backing.x[1] {
                return Err("texture exceeds its retired physical backing".into());
            }
            return Ok(TextureBacking::linear(backing.x[0], size));
        }
        self.texture_backing(
            object
                .builder
                .get("Storage")
                .ok_or("texture has no storage")?,
            size,
        )
    }

    pub(super) fn texture_backing(
        &self,
        storage: &super::Args,
        size: u64,
    ) -> Result<TextureBacking, String> {
        let pool = self.object(storage.x[0], "MemoryPool")?;
        let [base, pool_size, ..] = pool
            .builder
            .get("Storage")
            .ok_or("texture pool has no storage")?
            .x;
        let start = storage.x[1];
        let end = start
            .checked_add(size)
            .ok_or("texture storage size overflows")?;
        if base != 0 {
            base.checked_add(end)
                .ok_or("texture storage address overflows")?;
            return Ok(TextureBacking::linear(base + start, size));
        }
        if end > pool_size {
            return Err("texture storage exceeds its virtual pool".into());
        }
        let mut pieces: Vec<(u64, std::ops::Range<u64>)> = Vec::new();
        // Fixed-width keys give increasing virtual offsets.
        let bounds = (
            std::ops::Bound::Included(super::VIRTUAL_MAPPING),
            std::ops::Bound::Unbounded,
        );
        for (name, mapping) in pool.state.range::<str, _>(bounds) {
            let Some(hex) = name.strip_prefix(super::VIRTUAL_MAPPING) else {
                break;
            };
            let Ok(offset) = u64::from_str_radix(hex, 16) else {
                continue;
            };
            if offset >= end {
                break;
            }
            // The mapping's virtual length is known even before resolving
            // its physical pool. Skip earlier mappings that end at the start.
            if offset <= start && start - offset >= mapping.x[2] {
                continue;
            }
            let Some(range) = self.virtual_mapping_storage(mapping) else {
                continue;
            };
            let left = start.max(offset);
            let right = end.min(offset + (range.end - range.start));
            if left >= right {
                continue;
            }
            // MapVirtual splits overlapping registrations, so no later
            // mapping can contribute when this one covers the whole request.
            if left == start && right == end {
                if let Some(backend) = &self.gpu {
                    let count = &backend.single_mapping_textures;
                    count.set(count.get() + 1);
                }
                return Ok(TextureBacking::linear(range.start + (start - offset), size));
            }
            let physical = range.start + (left - offset)..range.start + (right - offset);
            if let Some((last_offset, last)) = pieces.last_mut()
                && *last_offset + (last.end - last.start) == left - start
                && last.end == physical.start
            {
                last.end = physical.end;
            } else {
                pieces.push((left - start, physical));
            }
        }
        if let [(0, range)] = pieces.as_slice()
            && range.end - range.start == size
        {
            return Ok(TextureBacking::linear(range.start, size));
        }
        if pieces.is_empty() {
            return Err("texture storage is in no mapped memory".into());
        }
        Ok(TextureBacking::Virtual { size, pieces })
    }

    /// A render target whose texture object shares `texture`'s storage and
    /// size, if any.
    fn target_sharing_storage(&self, texture: u64, initialized_only: bool) -> Option<u64> {
        let base = self.texture_storage(texture)?;
        let extent = self
            .target_shape(texture)
            .map(|(width, height, _)| (width, height))
            .or_else(|_| self.texture_extent(texture))
            .ok()?;
        let backend = self.gpu.as_ref()?;
        let renderer = &backend.renderer;
        let matches = |key: &u64| {
            self.texture_storage(*key) == Some(base)
                && renderer.target_info(*key).is_some_and(|target| {
                    (target.width, target.height) == extent
                        && (!initialized_only || target.initialized)
                })
        };
        if self.target_index_current() {
            return backend
                .target_index
                .storage
                .get(&base)?
                .iter()
                .copied()
                .find(|key| matches(key));
        }
        renderer
            .target_keys_in_order()
            .iter()
            .copied()
            .find(matches)
    }

    /// Whether `target_index` describes the current targets and storage.
    fn target_index_current(&self) -> bool {
        self.gpu.as_ref().is_some_and(|backend| {
            backend.target_index.stamp == Some(backend.renderer.target_changes)
                && backend.target_index.changed.is_empty()
        })
    }

    pub(super) fn invalidate_target_texture(&mut self, texture: u64) {
        if let Some(backend) = self.gpu.as_mut() {
            // A view can use another image without a target of its own.
            backend.draw_attachments = DrawAttachments::default();
            if backend.renderer.target_info(texture).is_some() {
                backend.target_index.changed.insert(texture);
            }
        }
    }

    /// Recreating or releasing a pool can move its own textures and textures
    /// in virtual pools whose mappings refer to it.
    pub(super) fn invalidate_target_pool(&mut self, pool: u64) {
        if let Some(backend) = self.gpu.as_mut() {
            backend.draw_attachments = DrawAttachments::default();
            let index = &mut backend.target_index;
            // A remap changes this owner's dependencies. Refresh them
            // when its targets are indexed again, after the remap commits.
            index.virtual_sources.remove(&pool);
            let aliases = index
                .virtual_sources
                .iter()
                .filter_map(|(&owner, sources)| sources.contains(&pool).then_some(owner));
            for owner in std::iter::once(pool).chain(aliases) {
                index.changed.extend(
                    index
                        .pool_dependent
                        .iter()
                        .filter_map(|(&key, &storage_pool)| (storage_pool == owner).then_some(key)),
                );
            }
        }
    }

    /// Update changed targets and any whose address may depend on changed
    /// pools. Single-level retired images keep their captured backing.
    fn refresh_target_index(&mut self) {
        if self.target_index_current() {
            return;
        }
        let Some(backend) = self.gpu.as_mut() else {
            return;
        };
        let started = std::time::Instant::now();
        let mut index = std::mem::take(&mut backend.target_index);
        let backend = self.gpu.as_ref().unwrap();
        let renderer = &backend.renderer;
        let generation = renderer.target_changes;
        let add_target = |index: &mut TargetIndex, key| {
            if let Some(target) = renderer.target_info(key) {
                if let Some(object) = self.objects.get(&key)
                    && (target.levels != 1 || !object.state.contains_key("RetiredBacking"))
                    && let Some(storage) = object.builder.get("Storage")
                {
                    let pool = storage.x[0];
                    let virtual_pool = self.objects.get(&pool).filter(|object| {
                        object
                            .builder
                            .get("Storage")
                            .is_some_and(|storage| storage.x[0] == 0)
                    });
                    if let Some(owner) = virtual_pool {
                        index.virtual_sources.entry(pool).or_insert_with(|| {
                            owner
                                .state
                                .iter()
                                .filter_map(|(name, mapping)| {
                                    name.starts_with(super::VIRTUAL_MAPPING)
                                        .then_some(mapping.x[0])
                                })
                                .collect()
                        });
                    }
                    index.pool_dependent.insert(key, pool);
                }
                let Some(base) = self.texture_storage(key) else {
                    return;
                };
                let levels = (target.levels > 1)
                    .then(|| self.target_level_addresses(key, target, base))
                    .into_iter()
                    .flatten();
                index.insert(key, base, levels);
            }
        };
        let rebuild = index.stamp.is_none();
        if rebuild {
            index.storage.values_mut().for_each(Vec::clear);
            index.mips.values_mut().for_each(Vec::clear);
            index.by_target.clear();
            index.pool_dependent.clear();
            index.virtual_sources.clear();
            index.changed.clear();
            for &key in renderer.target_keys_in_order() {
                add_target(&mut index, key);
            }
            index.storage.retain(|_, targets| !targets.is_empty());
            index.mips.retain(|_, mips| !mips.is_empty());
        } else {
            if index.stamp != Some(generation) {
                index
                    .changed
                    .extend(renderer.changed_targets().iter().copied());
            }
            let mut changed = std::mem::take(&mut index.changed);
            for key in changed.drain() {
                index.remove(key);
                if renderer.target_keys_in_order().binary_search(&key).is_ok() {
                    add_target(&mut index, key);
                }
            }
            index.changed = changed;
        }
        index.stamp = Some(generation);
        let backend = self.gpu.as_mut().unwrap();
        backend.target_index = index;
        let (count, time) = if rebuild {
            (
                "stat: target index rebuilds",
                "stat: target index rebuild us",
            )
        } else {
            (
                "stat: target index incremental updates",
                "stat: target index incremental update us",
            )
        };
        backend.stat(count, 1);
        backend.stat(time, started.elapsed().as_micros() as u64);
    }

    /// The render target (and its mip level) a texture object's storage
    /// is, as a GPU texture cache resolves addresses: the target itself,
    /// another target at the same address and size, or a target whose mip
    /// level `level` starts at this storage with this size (a separate
    /// texture object per level, as bloom chains use; levels above 0 as
    /// `mip_targets` allows).
    fn resolve_target(&self, texture: u64) -> Option<(u64, u32)> {
        self.resolve_target_with_levels(texture, self.texture_levels(texture), false)
    }

    fn resolve_target_with_levels(
        &self,
        texture: u64,
        levels: u32,
        initialized_only: bool,
    ) -> Option<(u64, u32)> {
        let renderer = &self.gpu.as_ref()?.renderer;
        // Its own format (or its sRGB twin): a texture object
        // reinterpreting the memory in another format (RGB9E5 over the HDR
        // scene's R11G11B10) is not the same target.
        let (extent, format) = match self.target_shape(texture) {
            Ok((width, height, format)) => (Some((width, height)), Some(format)),
            Err(_) => (self.texture_extent(texture).ok(), None),
        };
        let same_format = |target_format: vk::Format| {
            format.is_some_and(|format| {
                target_format == format
                    || echora_gpu::renderer::srgb_twin(target_format) == Some(format)
            })
        };
        let covers_levels = |target: TargetInfo, base: u32| {
            (!initialized_only || target.initialized)
                && target.levels.saturating_sub(base) >= levels
        };
        // The object's own target, while the object still describes it:
        // applications rotate texture objects through a ring and initialize
        // one again over other storage or in another format (the target
        // the object last named is then another texture).
        if renderer.target_info(texture).is_some_and(|target| {
            (format.is_none() || same_format(target.format))
                && extent.is_none_or(|extent| (target.width, target.height) == extent)
                && covers_levels(target, 0)
        }) {
            return Some((texture, 0));
        }
        let mips = super::mip_targets();
        if !mips {
            return self
                .target_sharing_storage(texture, initialized_only)
                .map(|key| (key, 0));
        }
        let base = self.texture_storage(texture)?;
        let extent = extent?;
        // Prefer the same array or volume shape when the backing has
        // several views. A lone alias can still be reinterpreted by the
        // sampler as before.
        let base_alias = |keys: &[u64], indexed: bool| {
            let mut matching = keys
                .iter()
                .copied()
                .filter(|&key| indexed || self.texture_storage(key) == Some(base))
                .filter_map(|key| {
                    let target = renderer.target_info(key)?;
                    ((target.width, target.height) == extent
                        && same_format(target.format)
                        && covers_levels(target, 0))
                    .then_some((key, target.shape))
                })
                .peekable();
            let (first, first_shape) = matching.next()?;
            if matching.peek().is_none() {
                return Some((first, 0));
            }
            let shape = self.render_shape(texture);
            let key = if first_shape == shape {
                first
            } else {
                matching
                    .find_map(|(key, candidate)| (candidate == shape).then_some(key))
                    .unwrap_or(first)
            };
            Some((key, 0))
        };
        // From the index when it is current: the targets at this storage,
        // then the target levels that start there.
        if self.target_index_current() {
            let backend = self.gpu.as_ref()?;
            if let Some(keys) = backend.target_index.storage.get(&base)
                && let Some(target) = base_alias(keys, true)
            {
                return Some(target);
            }
            return backend
                .target_index
                .mips
                .get(&base)?
                .iter()
                .find(|mip| {
                    mip.extent == extent
                        && renderer.target_info(mip.key).is_some_and(|target| {
                            same_format(target.format) && covers_levels(target, mip.level)
                        })
                        && self.mip_matches_backing(mip, texture)
                })
                .map(|mip| (mip.key, mip.level));
        }
        let keys = renderer.target_keys_in_order();
        if let Some(target) = base_alias(keys, false) {
            return Some(target);
        }
        for &key in keys {
            let Some(target) = renderer
                .target_info(key)
                .filter(|target| same_format(target.format))
            else {
                continue;
            };
            let Some(target_base) = self.texture_storage(key) else {
                continue;
            };
            if target.levels == 1
                || (base <= target_base && self.virtual_texture_address(key).is_none())
            {
                continue;
            }
            for (address, mip) in self.target_level_addresses(key, target, target_base) {
                if address == base
                    && mip.extent == extent
                    && covers_levels(target, mip.level)
                    && self.mip_matches_backing(&mip, texture)
                {
                    return Some((key, mip.level));
                }
            }
        }
        None
    }

    /// A texture alias of a virtually mapped mip must fit its physical span.
    fn mip_matches_backing(&self, mip: &TargetMip, texture: u64) -> bool {
        mip.contiguous_bytes.is_none_or(|bytes| {
            matches!(self.texture_object_backing(texture), Some(TextureBacking::Linear((_, range)))
                if range.end - range.start <= bytes)
        })
    }

    fn draw_color_attachment(
        &mut self,
        location: usize,
        texture: u64,
        level: u32,
    ) -> Result<(u64, u32), String> {
        let backend = self.gpu.as_ref().unwrap();
        let generation = (backend.renderer.target_changes, super::debug_generation());
        if let Some(cached) = backend.draw_attachments.colors[location]
            && cached.current(texture, level, generation)
        {
            return Ok(cached.target);
        }
        let target = self.resolve_color_target(texture, level)?;
        // Keep the generation from before resolution. If it moved or
        // extended a target, the next draw will resolve the new image.
        self.gpu.as_mut().unwrap().draw_attachments.colors[location] = Some(DrawAttachment {
            view: (texture, level),
            target,
            generation,
        });
        Ok(target)
    }

    /// A renderable view of a compatible image covering the texture's
    /// mip chain. When extending a same-layout image, keep the levels
    /// already written through its shorter alias.
    fn resolve_color_target(&mut self, texture: u64, level: u32) -> Result<(u64, u32), String> {
        if !self.target_index_current()
            && self
                .gpu
                .as_ref()
                .is_some_and(|backend| backend.renderer.target_info(texture).is_none())
        {
            self.refresh_target_index();
        }
        let levels = self.texture_levels(texture);
        if let Some((key, base)) = self.resolve_target_with_levels(texture, levels, false) {
            return Ok((key, base + level));
        }
        if levels > 1
            && self
                .gpu
                .as_ref()
                .unwrap()
                .renderer
                .target_info(texture)
                .is_none()
            && let Some((alias, 0)) = self.resolve_target_with_levels(texture, 1, false)
            && let Some(target) = self.gpu.as_ref().unwrap().renderer.target_info(alias)
            && target.shape == (ImageShape::D2 { layers: 1 })
            && self.texture_alias_layout_matches(texture, alias, target)
        {
            self.gpu
                .as_mut()
                .unwrap()
                .renderer
                .move_target(alias, texture)?;
            self.ensure_render_target(texture)?;
        }
        Ok((texture, level))
    }

    /// Depth tests and clears must see the same image when the guest makes
    /// a second attachment object over the prepass's storage.
    fn resolve_depth_attachment(&mut self, texture: u64, level: u32) -> u64 {
        let backend = self.gpu.as_ref().unwrap();
        let generation = (backend.renderer.target_changes, super::debug_generation());
        if let Some(cached) = backend.draw_attachments.depth
            && cached.current(texture, level, generation)
        {
            return cached.target.0;
        }
        if backend.renderer.target_info(texture).is_some() {
            return texture;
        }
        self.refresh_target_index();
        let renderer = &self.gpu.as_ref().unwrap().renderer;
        let levels = self.texture_levels(texture);
        let Some((alias, 0)) = self.resolve_target_with_levels(texture, levels, true) else {
            return texture;
        };
        if renderer.target_info(alias).is_some_and(|target| {
            echora_gpu::renderer::is_depth(target.format)
                && level < target.levels
                && self.texture_alias_layout_matches(texture, alias, target)
                && self.texture_object_backing(texture).is_some_and(|backing| {
                    self.texture_object_backing(alias).as_ref() == Some(&backing)
                })
        }) {
            self.gpu.as_mut().unwrap().draw_attachments.depth = Some(DrawAttachment {
                view: (texture, level),
                target: (alias, level),
                generation,
            });
            alias
        } else {
            texture
        }
    }

    /// Check that both objects interpret their backing with the same shape,
    /// format, stride, sample count and block tiling.
    fn texture_alias_layout_matches(&self, texture: u64, alias: u64, target: TargetInfo) -> bool {
        let Some(identity) = self.texture_identity(texture) else {
            return false;
        };
        let Some(info) = crate::nvn_format::info(identity.1 as u32) else {
            return false;
        };
        if self.render_shape(texture) != target.shape
            || self.render_shape(alias) != target.shape
            || self.texture_identity(alias) != Some(identity)
            || Some(target.format) != vk_format(identity.1 as u32)
        {
            return false;
        }
        let layout = |key| -> Option<_> {
            let props = &self.objects.get(&key)?.builder;
            let value = |name| props.get(name).map_or(0, |args| args.x[0]);
            let depth = target.shape.depth();
            let dims = [target.width, target.height, depth];
            let layers = super::texture_layout_layers(
                props,
                info,
                dims,
                target.shape.layers(),
                self.texture_levels(key),
            );
            let block = crate::nvn_format::base_block_shape(info, target.height, depth, layers);
            Some((value("Stride"), value("Samples").max(1), block))
        };
        layout(texture)
            .zip(layout(alias))
            .is_some_and(|(a, b)| a == b)
    }

    /// Each level above 0 of a render target that occupies a contiguous
    /// physical range, with the address and extent of that level.
    fn target_level_addresses(
        &self,
        key: u64,
        target: echora_gpu::renderer::TargetInfo,
        base: u64,
    ) -> impl Iterator<Item = (u64, TargetMip)> + use<> {
        self.objects
            .get(&key)
            .and_then(|object| {
                let get = |name: &str| object.builder.get(name).map(|value| value.x[0] as u32);
                let info = get("Format").and_then(crate::nvn_format::info)?;
                let depth = if get("Target") == Some(2) {
                    get("Depth").unwrap_or(1).max(1)
                } else {
                    1
                };
                let backing = if self.virtual_texture_address(key).is_some() {
                    let backing = self.texture_object_backing(key)?;
                    // Block-linear mips of an array are interleaved with the
                    // other levels in each layer. Keep the normal offsets
                    // for arrays whose physical layout is contiguous.
                    if target.shape.layers() != 1
                        && matches!(backing, TextureBacking::Virtual { .. })
                    {
                        return None;
                    }
                    Some(backing)
                } else {
                    None
                };
                let (width, height) = (target.width, target.height);
                let dimensions = [width, height, depth];
                let layout = super::texture_layout_layers(
                    &object.builder,
                    info,
                    dimensions,
                    target.shape.layers(),
                    target.levels,
                );
                Some(
                    crate::nvn_format::block_linear_mips(info, dimensions, layout, target.levels)
                        .enumerate()
                        .skip(1)
                        .filter_map(move |(level, mip)| {
                            let (address, contiguous_bytes) = if let Some(backing) = &backing {
                                let remaining = backing.size().checked_sub(mip.offset)?;
                                let (offset, range) =
                                    backing.subranges(mip.offset, remaining as usize).next()?;
                                let bytes = range.end - range.start;
                                if offset != 0 || bytes < mip.size {
                                    return None;
                                }
                                (range.start, Some(bytes))
                            } else {
                                (base.checked_add(mip.offset)?, None)
                            };
                            let extent = ((width >> level).max(1), (height >> level).max(1));
                            Some((
                                address,
                                TargetMip {
                                    key,
                                    level: level as u32,
                                    extent,
                                    contiguous_bytes,
                                },
                            ))
                        }),
                )
            })
            .into_iter()
            .flatten()
    }

    /// Load the selected compressed plane into an integer attachment. The
    /// draw writes blocks there, then copies that plane back to guest storage.
    fn block_alias_target(
        &mut self,
        core: &Guest,
        slot: usize,
        (texture, level, layer): (u64, u32, u32),
        view: vk::Format,
    ) -> Result<Option<(u64, (u32, u32))>, String> {
        let Ok((_, _, format)) = self.target_shape(texture) else {
            return Ok(None);
        };
        let Some(bytes) = echora_gpu::renderer::bc_block_bytes(format) else {
            return Ok(None);
        };
        let texel = match echora_gpu::renderer::uint_alias(view) {
            Some(vk::Format::R32G32_UINT) => 8,
            Some(vk::Format::R32G32B32A32_UINT) => 16,
            _ => 0,
        };
        if texel != bytes {
            return Ok(None);
        }
        self.ensure_render_target(texture)?;
        let renderer = &mut self.gpu.as_mut().unwrap().renderer;
        // A scissor, channel mask or conditional draw can retain any of the
        // original blocks. Seed a newly allocated image from its guest bytes.
        if renderer.target_is_undefined(texture) {
            self.initialize_target_from_guest(core, texture)?;
            self.gpu.as_mut().unwrap().renderer.defined(texture);
            // A binding resolved while this allocation was still undefined
            // can hold an upload even though its allocation key did not change.
            self.evict_texture_bindings(texture);
        }
        let renderer = &mut self.gpu.as_mut().unwrap().renderer;
        let target = renderer.target_info(texture).unwrap();
        if level >= target.levels {
            return Err("compressed color view selects a missing mip".into());
        }
        let size = (
            (target.width >> level).max(1).div_ceil(4),
            (target.height >> level).max(1).div_ceil(4),
        );
        let alias = renderer.block_attachment(slot, size, view)?;
        renderer.copy_block_plane((texture, level, layer), (alias, 0, 0))?;
        Ok(Some((alias, size)))
    }

    fn resolve_sampled_texture(
        &mut self,
        core: &mut Guest,
        texture: u64,
    ) -> Result<(TextureSource, Option<TextureBacking>), String> {
        let storage = self.texture_object_backing(texture);
        if let Some(backing) = &storage {
            for (_, range) in backing.pieces() {
                self.resolve_storage(core, Some(range.clone()))?;
            }
        }
        Ok((self.texture_source(core, texture)?, storage))
    }

    fn texture_object_backing(&self, texture: u64) -> Option<TextureBacking> {
        let object = self.objects.get(&texture)?;
        let size = self.texture_storage_size(texture)?;
        self.texture_backing_of(object, size).ok()
    }

    pub(super) fn resolve_texture_copy_read(
        &mut self,
        core: &mut Guest,
        texture: u64,
    ) -> Result<(), String> {
        if let Some(backing) = self.texture_object_backing(texture) {
            for (_, range) in backing.pieces() {
                self.resolve_gpu_written(core, range.clone())?;
            }
        }
        Ok(())
    }

    fn texture_source(&mut self, core: &Guest, texture: u64) -> Result<TextureSource, String> {
        let source = self.texture_source_resolved(core, texture)?;
        if let TextureSource::Target(key) | TextureSource::TargetView { key, .. } = &source {
            let backend = self.gpu.as_mut().unwrap();
            if let Some(age) = backend.retired_since.get_mut(key) {
                *age = self.presented_frames;
            }
            backend.renderer.restore_archived_target(*key)?;
        }
        Ok(source)
    }

    fn texture_source_resolved(
        &mut self,
        core: &Guest,
        texture: u64,
    ) -> Result<TextureSource, String> {
        self.refresh_target_index();
        // The render target this texture is (its format and size, at its
        // address), or a mip level of one. Engines reuse transient memory
        // for textures of other formats within a frame (an RGB9E5 image
        // over the HDR scene's R11G11B10 memory once the scene is used):
        // the target in the texture's own format is the one it reads.
        let levels = self.texture_levels(texture);
        // A fresh allocation has no texels. Read a populated alias or
        // the guest backing until work writes that allocation.
        if let Some((key, level)) = self.resolve_target_with_levels(texture, levels, true) {
            if level > 0
                || (key != texture
                    && self
                        .gpu
                        .as_ref()
                        .unwrap()
                        .renderer
                        .target_info(key)
                        .is_some_and(|target| target.levels > levels))
            {
                return Ok(TextureSource::TargetView {
                    key,
                    base_level: level,
                    level_count: levels,
                    base_layer: 0,
                    layer_count: 0,
                });
            }
            return Ok(TextureSource::Target(key));
        }
        // Otherwise a target over the same memory in another format (a
        // depth target sampled as R32F, say).
        if self
            .gpu
            .as_ref()
            .unwrap()
            .renderer
            .target_info(texture)
            .is_some_and(|target| target.initialized)
        {
            return Ok(TextureSource::Target(texture));
        }
        // Another texture object over the same storage may be the one the
        // GPU rendered into (a separate object for sampling is common):
        // sample that render target.
        if let Some(target) = self.target_sharing_storage(texture, true) {
            return Ok(TextureSource::Target(target));
        }
        self.guest_texture(core, texture)
    }

    /// Start new render targets with their guest memory's contents, so
    /// later passes can read subresources the renderer has yet to write.
    pub(super) fn initialize_new_targets(&mut self, core: &Guest) {
        let fresh: Vec<u64> = self.gpu.as_mut().unwrap().renderer.take_fresh_targets();
        for key in fresh {
            if self.initialize_target_from_guest(core, key).is_ok() {
                self.gpu
                    .as_mut()
                    .unwrap()
                    .stat("stat: targets initialized from guest memory", 1);
            }
        }
    }

    fn initialize_target_from_guest(&mut self, core: &Guest, key: u64) -> Result<(), String> {
        let source = self.guest_texture(core, key)?;
        self.gpu
            .as_mut()
            .unwrap()
            .renderer
            .initialize_target(key, &source)?;
        // Subsequent draws sample the initialized target directly, so the
        // upload cache may never be looked up again to release these bytes.
        self.gpu.as_mut().unwrap().release_upload_texels(key);
        Ok(())
    }

    /// Some sampled textures materialize only after their source was looked
    /// up for the last time. The next present can release that CPU copy too.
    pub(super) fn release_present_upload_texels(&mut self) {
        let Some(backend) = self.gpu.as_mut() else {
            return;
        };
        if backend.pending_texel_releases.is_empty() {
            return;
        }
        let mut pending = std::mem::take(&mut backend.pending_texel_releases);
        let before = pending.len();
        pending.retain(|&texture| {
            backend.release_upload_texels(texture);
            backend
                .textures
                .get(&texture)
                .is_some_and(|(_, source, _)| has_large_texels(source))
        });
        let processed = before != pending.len();
        backend.pending_texel_releases = pending;
        if processed {
            // Upload memo entries must resolve again after the present, even
            // on idle queues. A stage's pool list also carries the present in
            // its stamp. Remove stale owners of large CPU pixel buffers.
            self.binding_memo
                .1
                .retain(|_, binding| !has_large_texels(&binding.source));
            for (_, memo) in self.queue_memos.values_mut() {
                memo.retain(|_, binding| !has_large_texels(&binding.source));
            }
            self.pool_entry_cache.retain(|_, list| {
                !list
                    .entries
                    .iter()
                    .any(|entry| has_large_texels(&entry.source))
            });
        }
    }

    /// The upload of a texture's guest memory, cached while it holds.
    fn guest_texture(&mut self, core: &Guest, texture: u64) -> Result<TextureSource, String> {
        // Flushed pieces of a cached upload: unchanged bytes keep it.
        if let Some(ranges) = self.gpu.as_mut().unwrap().dirty.remove(&texture) {
            // The CPU wrote the storage: a copy's rows no longer stand for it.
            self.gpu.as_mut().unwrap().copied_levels.remove(&texture);
            let backend = self.gpu.as_ref().unwrap();
            let unchanged = match (
                backend.textures.get(&texture),
                backend.storage_hashes.get(&texture),
            ) {
                (Some((_, _, backing)), Some(hashes)) => {
                    // A flush can change bytes missed by the periodic texture
                    // sample. Check every chunk the flush touches.
                    let mut chunks: Vec<_> = ranges
                        .into_iter()
                        .map(|range| range.start / STORAGE_CHUNK..range.end.div_ceil(STORAGE_CHUNK))
                        .collect();
                    merge_ranges(&mut chunks);
                    backing.matches_chunk_hashes(core, hashes, chunks.into_iter().flatten())
                }
                _ => false,
            };
            let backend = self.gpu.as_mut().unwrap();
            if unchanged {
                backend.stat("stat: texture uploads kept after flush", 1);
            } else {
                backend.remove_texture_upload(texture);
            }
        }
        let frame = self.presented_frames;
        let backend = self.gpu.as_mut().unwrap();
        // A previously captured source can put another revision back at this
        // key. Reconstruct released texels from guest storage if that occurs.
        if backend
            .textures
            .get(&texture)
            .is_some_and(|(_, source, _)| {
                matches!(source, TextureSource::Upload { texels, .. } if texels.is_empty())
                    && !backend.renderer.has_upload_source(source)
            })
        {
            backend.remove_texture_upload(texture);
        }
        if backend.texture_checked.get(&texture) == Some(&frame) {
            if backend.textures.contains_key(&texture) {
                backend.release_upload_texels(texture);
                return Ok(backend.textures[&texture].1.clone());
            }
        }
        let object = self.object(texture, "Texture")?;
        let properties = self.texture_properties(texture)?;
        let format = properties.format.unwrap_or(0) as u32;
        let info =
            crate::nvn_format::info(format).ok_or_else(|| format!("texture format {format}"))?;
        let width = properties.width.unwrap_or(1);
        let target = properties.target;
        let (height, depth_or_layers) =
            texture_height_and_depth(target, properties.height.unwrap_or(1), properties.depth);
        let storage = object
            .builder
            .get("Storage")
            .ok_or("texture has no storage")?;
        let pool = self.object(storage.x[0], "MemoryPool")?;
        // NVN memory pool flags (same bits as NVN1): CPU_UNCACHED 2,
        // CPU_CACHED 4; the builder default 0x21 gives the CPU no access.
        let pool_flags = pool.builder.get("Flags").map_or(0x21, |value| value.x[0]);
        let uncached = pool_flags & 2 != 0 && pool_flags & 4 == 0;
        let block = info.bytes_per_block as usize;
        // Untiling and hashing whole textures on every draw costs more than
        // the draw: a sample of 256 evenly spaced 64-byte chunks of the raw
        // storage (and the shape) decides whether the last upload still
        // holds. CPU writes the application flushes (memory pool flushes,
        // WriteTexels) drop overlapping entries (`gpu_invalidate`), so
        // small updates such as new glyphs in a font atlas are not missed.
        // NVN targets (inferred, GL order): 0 1D, 1 2D, 2 3D, 3 1D array,
        // 4 2D array, 7 rectangle, 8 cube, 9 cube array, 10 buffer (read as
        // a 1D image here); 2D arrays and cubes keep their layers in Depth.
        let shape = match target {
            0 | 10 => ImageShape::D1 { layers: 1 },
            3 => ImageShape::D1 {
                layers: depth_or_layers,
            },
            2 => ImageShape::D3 {
                depth: depth_or_layers,
            },
            4 => ImageShape::D2 {
                layers: depth_or_layers,
            },
            8 | 9 => ImageShape::Cube {
                layers: depth_or_layers.max(6) / 6 * 6,
            },
            _ => ImageShape::D2 { layers: 1 },
        };
        let (depth, layers) = (shape.depth(), shape.layers());
        let levels_set = properties.levels;
        // A cube upload rounds the layer count to whole cubes. Other
        // non-array uploads can ignore an extra depth field. Preserve
        // the builder's original size for storage queries in those cases.
        let StorageLayout {
            bytes: storage_size,
            layers: layout,
            stride,
            ..
        } = self
            .texture_storage_layout(texture)
            .filter(|layout| layout.layers.count == layers)
            .or_else(|| {
                StorageLayout::from_builder(
                    &object.builder,
                    info,
                    [width, height, depth],
                    layers,
                    levels_set,
                )
            })
            .ok_or("texture storage size overflows")?;
        let backing = self.texture_backing_of(object, storage_size)?;
        let base = backing.pieces().first().map_or(0, |(_, range)| range.start);
        let check_started = std::time::Instant::now();
        let backend = self.gpu.as_ref().unwrap();
        let cached = backend.textures.get(&texture);
        let mapping_changed = cached.is_some_and(|(_, _, previous)| *previous != backing);
        let shadow = backend.shadows.get(&texture);
        let shadowed = shadow.is_some();
        // Uncached memory can change without a flush, including between the
        // sample positions. Large textures use the existing chunk hashes
        // so they do not need another persistent copy of the raw storage.
        let content_matches = if let Some(shadow) = shadow {
            Some(backing.equals(core, shadow))
        } else if uncached && storage_size > SHADOW_LIMIT && cached.is_some() && !mapping_changed {
            let count = storage_size.div_ceil(STORAGE_CHUNK);
            Some(backend.storage_hashes.get(&texture).is_some_and(|hashes| {
                hashes.len() as u64 == count && backing.matches_chunk_hashes(core, hashes, 0..count)
            }))
        } else {
            None
        };
        let kept_sample = (content_matches == Some(true))
            .then(|| cached.map(|entry| entry.0))
            .flatten();
        let sample = kept_sample
            .unwrap_or_else(|| backing.sample(core, format, [width, height, depth_or_layers]));
        let check_time = check_started.elapsed();
        // ECHORA_GPU_VERIFY_UPLOADS=1 (debugging): a cached upload whose
        // sample still matches is also checked against its whole storage.
        let stale = super::debug_var_os("ECHORA_GPU_VERIFY_UPLOADS").is_some() && {
            let backend = self.gpu.as_ref().unwrap();
            let sampled = backend.textures.get(&texture).map(|entry| entry.0);
            sampled == Some(sample)
                && backend.storage_hashes.get(&texture).is_some_and(|hashes| {
                    let raw = backing.read(core);
                    let now: Vec<u64> =
                        raw.chunks(STORAGE_CHUNK as usize).map(hash_bytes).collect();
                    let changed = now.iter().zip(hashes).filter(|(a, b)| a != b).count();
                    changed > 0
                })
        };
        if stale {
            eprintln!(
                "stale upload missed by its sample: {} {width}x{height} at {base:x} (present {frame})",
                info.name
            );
        }
        if let Some((sampled, _, _)) = self.gpu.as_ref().unwrap().textures.get(&texture) {
            if *sampled == sample && !stale && content_matches != Some(false) && !mapping_changed {
                let backend = self.gpu.as_mut().unwrap();
                backend.release_upload_texels(texture);
                let source = backend.textures[&texture].1.clone();
                if !uncached {
                    backend.texture_checked.insert(texture, frame);
                } else {
                    backend.texture_checked.remove(&texture);
                }
                backend.note_texture_check(check_time);
                if shadowed {
                    backend.stat("stat: texture checks against a shadow", 1);
                }
                return Ok(source);
            }
        }
        let astc = info.name.starts_with("ASTC");
        let mut vk_format = match vk_format(format) {
            Some(vk_format) => vk_format,
            // ASTC has no host format on most desktop GPUs: decoded below.
            None if info.name == "ASTC" => vk::Format::R8G8B8A8_UNORM,
            None if info.name == "ASTC_SRGB" => vk::Format::R8G8B8A8_SRGB,
            None => {
                return Err(format!(
                    "texture format {} has no host equivalent",
                    info.name
                ));
            }
        };
        // Wider than the host's limit (buffer textures a million texels
        // long): out of specification, but the driver here samples them;
        // noted.
        let limit = self.gpu.as_ref().unwrap().max_extent;
        let beyond_limit = width > limit || height > limit;
        // The combined NVN encodings are packed. Vulkan transfers the
        // depth and stencil planes individually.
        let combined_depth_stencil = echora_gpu::renderer::has_stencil(vk_format);
        // Vulkan buffer offsets for a depth copy are four-byte aligned.
        let upload_alignment = if echora_gpu::renderer::is_depth(vk_format) {
            4
        } else {
            1
        };
        // Every mip level the texture has (linear textures have one), each
        // untiled to packed rows of blocks and, for ASTC, decoded to RGBA.
        let level_count = if stride != 0 {
            1
        } else {
            let levels = levels_set.clamp(1, 16);
            levels.min(32 - width.max(height).max(depth).leading_zeros())
        };
        let compressed_astc = astc_vk_format(format).filter(|&format| {
            self.gpu.as_ref().unwrap().renderer.supports_astc_upload(
                format,
                shape,
                width,
                height,
                level_count,
            )
        });
        let decode_astc = astc && compressed_astc.is_none();
        if let Some(format) = compressed_astc {
            vk_format = format;
        }
        // The rows of the last whole-level copy into the texture, when the
        // storage still samples as the copy left it: they are level 0
        // untiled, so neither the storage read nor untiling is needed.
        let copied = (level_count == 1
            && layers == 1
            && depth == 1
            && !astc
            && !uncached
            && !mapping_changed
            && matches!(backing, TextureBacking::Linear(_)))
        .then(|| {
            let backend = self.gpu.as_ref().unwrap();
            let (copied_sample, rows) = backend.copied_levels.get(&texture)?;
            (*copied_sample == sample).then(|| rows.clone())
        })
        .flatten();
        // The whole storage, read once: untiling reads it block by block.
        let raw = if copied.is_some() {
            self.gpu
                .as_mut()
                .unwrap()
                .stat("stat: texture uploads from copies", 1);
            Vec::new()
        } else {
            backing.read(core)
        };
        if matches!(shape, ImageShape::D3 { .. })
            && super::debug_var_os("ECHORA_GPU_FLOW").is_some()
        {
            let nonzero = raw.iter().filter(|byte| **byte != 0).count();
            let sum: u64 = raw.iter().map(|byte| u64::from(*byte)).sum();
            eprintln!(
                "present {frame}: 3D upload {texture:x} at {base:x} {width}x{height}x{depth} {}: {nonzero} of {} bytes nonzero, mean {:.1}",
                info.name,
                raw.len(),
                sum as f64 / raw.len().max(1) as f64
            );
        }
        // ECHORA_GPU_RAW_DUMP=<storage hex>[,...] with ECHORA_DUMP_DIR
        // (debugging): those textures' storage bytes as read for upload,
        // with the builder properties that decide their layout ("packaged":
        // every texture with a packaged layout, once each).
        if let (Ok(wanted), Some(directory)) = (
            super::debug_var("ECHORA_GPU_RAW_DUMP"),
            super::debug_var_os("ECHORA_DUMP_DIR"),
        ) && wanted.split(',').any(|item| {
            u64::from_str_radix(item.trim().trim_start_matches("0x"), 16) == Ok(base)
                || (item.trim() == "packaged"
                    && self
                        .object(texture, "Texture")
                        .is_ok_and(|object| object.builder.contains_key("PackagedTextureLayout"))
                    && !std::path::Path::new(&directory)
                        .join(format!("raw-{base:x}.txt"))
                        .exists())
        }) {
            let directory = std::path::Path::new(&directory);
            let _ = std::fs::create_dir_all(directory);
            let _ = std::fs::write(directory.join(format!("raw-{base:x}-{frame}.bin")), &raw);
            let _ = std::fs::write(directory.join(format!("raw-{base:x}.txt")), b"");
            let _ = std::fs::write(
                directory.join(format!("raw-{base:x}-{frame}.txt")),
                format!(
                    "{} block {}x{} bytes {} storage {storage_size:#x} levels {level_count} shape {shape:?} stride {stride} pool flags {pool_flags:#x}\n{:?}\n",
                    info.name,
                    info.block_width,
                    info.block_height,
                    info.bytes_per_block,
                    self.object(texture, "Texture")
                        .map(|object| &object.builder)
                ),
            );
        }
        let storage_hashes: Vec<u64> = raw.chunks(STORAGE_CHUNK as usize).map(hash_bytes).collect();
        let upload_start = std::time::Instant::now();
        // ECHORA_IDENTITY_LUT=1 (debugging) replaces RGBA8 3D textures
        // (colour lookup tables) with an identity table: neutral grading.
        let identity = matches!(shape, ImageShape::D3 { .. })
            && block == 4
            && !astc
            && !combined_depth_stencil
            && super::debug_var_os("ECHORA_IDENTITY_LUT").is_some();
        let raw = if identity {
            let channel = |value: u32, extent: u32| (value * 255 / (extent - 1).max(1)) as u8;
            let mut table = raw;
            for z in 0..depth {
                for y in 0..height {
                    for x in 0..width {
                        let offset = crate::nvn_format::block_linear_offset(
                            info, width, height, depth, 1, x, y, z,
                        ) as usize;
                        if let Some(texel) = table.get_mut(offset..offset + 4) {
                            texel.copy_from_slice(&[
                                channel(x, width),
                                channel(y, height),
                                channel(z, depth),
                                255,
                            ]);
                        }
                    }
                }
            }
            self.gpu
                .as_mut()
                .unwrap()
                .note("identity lookup table for a 3D RGBA8 texture (approximation)");
            table
        } else {
            raw
        };
        // Array layers each hold a whole mip chain at a fixed stride.
        let layer_stride = storage_size / u64::from(layers);
        let copy_block = |out: &mut [u8], at: u64| {
            let at = at as usize;
            match raw.get(at..at + out.len()) {
                Some(bytes) => out.copy_from_slice(bytes),
                None => out.fill(0),
            }
        };
        let extent_at = |level: u32| {
            [
                (width >> level).max(1),
                (height >> level).max(1),
                (depth >> level).max(1),
            ]
        };
        let layer_bytes = |[w, h, d]: [u32; 3]| {
            let (columns, rows, block_bytes) = if decode_astc {
                (w, h, 4)
            } else if combined_depth_stencil {
                (w, h, 5)
            } else {
                (
                    w.div_ceil(info.block_width),
                    h.div_ceil(info.block_height),
                    block,
                )
            };
            (columns as usize)
                .checked_mul(rows as usize)?
                .checked_mul(d as usize)?
                .checked_mul(block_bytes)
        };
        let upload_bytes = (0..level_count)
            .try_fold(0usize, |total, level| {
                let stride =
                    layer_bytes(extent_at(level))?.checked_next_multiple_of(upload_alignment)?;
                total.checked_add(stride.checked_mul(layers as usize)?)
            })
            .ok_or("texture upload size overflow")?;
        let stream = depth == 1
            && copied.is_none()
            && (decode_astc || (!astc && info.block_width == 1 && info.block_height == 1))
            && super::debug_var_os("ECHORA_TEXTURE_DUMP").is_none()
            && super::debug_var_os("ECHORA_GPU_TEXTURE_DUMP").is_none()
            && self
                .gpu
                .as_ref()
                .unwrap()
                .renderer
                .can_generate_upload_bands(
                    texture,
                    upload_bytes,
                    [width, height],
                    vk_format,
                    info.block_height,
                );
        // Whole-level copies already own tightly packed rows. Share them
        // when the host transfer needs neither plane conversion nor padding.
        let shared_rows = copied
            .as_ref()
            .filter(|rows| !combined_depth_stencil && rows.len() == upload_bytes);
        let mut packed = Vec::new();
        if !stream && shared_rows.is_none() {
            packed
                .try_reserve_exact(upload_bytes)
                .map_err(|err| format!("texture upload: {err}"))?;
        }
        let mut levels = Vec::with_capacity(level_count as usize * layers as usize);
        let mips: Vec<_> =
            crate::nvn_format::block_linear_mips(info, [width, height, depth], layout, level_count)
                .collect();
        let pack_layers = |(region, first_y): echora_gpu::renderer::UploadBand,
                           output: &mut [u8]|
         -> Result<(), String> {
            let [level_width, level_height, level_depth] = extent_at(region.level);
            let height = region.height;
            let (columns, rows) = (
                level_width.div_ceil(info.block_width),
                height.div_ceil(info.block_height),
            );
            let first_block_row = first_y / info.block_height;
            let mip = &mips[region.level as usize];
            let level_offset = mip.offset;
            let level_shape = mip.shape;
            let row_bytes = columns as usize * block;
            let slice_bytes = row_bytes * rows as usize;
            let gather_layer = |layer: usize, data: &mut [u8]| {
                let layer_base =
                    (u64::from(region.layer) + layer as u64) * layer_stride + level_offset;
                if let Some(rows) = copied.as_ref().filter(|rows| rows.len() == data.len()) {
                    data.copy_from_slice(rows);
                    return;
                }
                for z in 0..level_depth {
                    if stride == 0 && 16 % block == 0 {
                        let from = z as usize * slice_bytes;
                        crate::nvn_format::unpack_block_linear_slice(
                            raw.get(layer_base as usize..).unwrap_or_default(),
                            &mut data[from..from + slice_bytes],
                            info,
                            [level_width, level_height],
                            level_shape,
                            first_block_row,
                            z,
                        );
                        continue;
                    }
                    for row in 0..rows {
                        let from = z as usize * slice_bytes + row as usize * row_bytes;
                        let line = &mut data[from..from + row_bytes];
                        let row = first_block_row + row;
                        if stride != 0 {
                            copy_block(line, u64::from(row) * stride);
                            continue;
                        }
                        // Copy complete blocks at consecutive storage addresses.
                        let mut column = 0;
                        while column < columns {
                            let run = crate::nvn_format::block_linear_run(info, column)
                                .min(columns - column);
                            let offset = crate::nvn_format::block_linear_offset_in(
                                info,
                                level_width,
                                level_height,
                                level_shape,
                                column,
                                row,
                                z,
                            );
                            copy_block(
                                &mut line[column as usize * block..][..run as usize * block],
                                layer_base + offset,
                            );
                            column += run;
                        }
                    }
                }
            };
            let length = layer_bytes([level_width, height, level_depth])
                .expect("the size of each mip was checked");
            let upload_stride = length.next_multiple_of(upload_alignment);
            if decode_astc {
                crate::nvn_format::decode_astc_layers(
                    output,
                    [level_width, height, level_depth],
                    info,
                    gather_layer,
                )
                .map_err(|error| format!("ASTC decode: {error}"))?;
            } else if combined_depth_stencil {
                let samples = length / 5;
                let mut packed = vec![0; samples * block];
                for (layer, slice) in output.chunks_exact_mut(upload_stride).enumerate() {
                    gather_layer(layer, &mut packed);
                    let (depth, stencil) = slice[..length].split_at_mut(samples * 4);
                    for ((packed, depth), stencil) in packed
                        .chunks_exact(block)
                        .zip(depth.as_chunks_mut::<4>().0)
                        .zip(stencil)
                    {
                        if block == 4 {
                            // NVN DEPTH24_STENCIL8 uses NVIDIA Z24S8:
                            // low-byte stencil, high 24-bit UNORM depth.
                            let word = u32::from_le_bytes(packed.try_into().unwrap());
                            let depth32 = (word >> 8) as f32 / 16_777_215.0;
                            *depth = depth32.to_le_bytes();
                            *stencil = word as u8;
                        } else {
                            // ZF32_X24S8: float depth, low byte of
                            // the next word for stencil, then padding.
                            depth.copy_from_slice(&packed[..4]);
                            *stencil = packed[4];
                        }
                    }
                }
            } else {
                for (layer, slice) in output.chunks_exact_mut(upload_stride).enumerate() {
                    gather_layer(layer, &mut slice[..length]);
                }
            }
            Ok(())
        };
        let mut offset = 0;
        for level in 0..level_count {
            let [level_width, level_height, level_depth] = extent_at(level);
            let length = layer_bytes([level_width, level_height, level_depth])
                .expect("the size of each mip was checked");
            let upload_stride = length.next_multiple_of(upload_alignment);
            let region = UploadRegion {
                level,
                layer: 0,
                width: level_width,
                height: level_height,
                depth: level_depth,
                offset: offset as u64,
            };
            if !stream {
                let upload = if let Some(rows) = shared_rows {
                    rows.as_slice()
                } else {
                    packed.resize(offset + upload_stride * layers as usize, 0);
                    let output = &mut packed[offset..];
                    pack_layers((region, 0), output)?;
                    &output[..length]
                };
                // ECHORA_GPU_TEXTURE_DUMP=<dir> (debugging): the base level
                // of large 4-byte 2D textures, as last uploaded.
                if let Some(directory) = super::debug_var_os("ECHORA_GPU_TEXTURE_DUMP") {
                    let path = std::path::Path::new(&directory).join(format!(
                        "tex-{base:x}-{level_width}x{level_height}-{}.ppm",
                        info.name
                    ));
                    if level == 0
                        && block == 4
                        && !combined_depth_stencil
                        && level_depth == 1
                        && level_width >= 512
                    {
                        let mut ppm =
                            format!("P6\n{level_width} {level_height}\n255\n").into_bytes();
                        for texel in upload.as_chunks::<4>().0 {
                            ppm.extend_from_slice(&texel[..3]);
                        }
                        let _ = std::fs::write(&path, ppm);
                        let mut pgm =
                            format!("P5\n{level_width} {level_height}\n255\n").into_bytes();
                        pgm.extend(upload.as_chunks::<4>().0.iter().map(|texel| texel[3]));
                        let _ = std::fs::write(path.with_extension("alpha.pgm"), pgm);
                    }
                    // Compressed (16-byte block) textures: the untiled
                    // blocks, to compare with a reference capture.
                    if level == 0 && block == 16 && level_width >= 512 {
                        let _ = std::fs::write(path.with_extension("bin"), upload);
                    }
                }
            }
            levels.extend((0..layers).map(|layer| UploadRegion {
                layer,
                offset: (offset + layer as usize * upload_stride) as u64,
                ..region
            }));
            offset += upload_stride * layers as usize;
        }
        let texels = shared_rows.cloned().unwrap_or_else(|| Arc::new(packed));
        // Content-keyed: guest writes that change the texels upload again.
        let generation = if stream {
            // The new image is generated from these storage bytes. Use
            // their hash without rereading the mapped Vulkan staging ring.
            hash_bytes(&raw)
        } else {
            hash_bytes(&texels)
        };
        // ECHORA_TEXTURE_DUMP: each distinct upload, named by key, format,
        // size and content hash: 4-byte texels as a PAM image (RGBA), other
        // formats as their raw blocks.
        if let Some(directory) = super::debug_var_os("ECHORA_TEXTURE_DUMP") {
            // Level 0 only.
            let texels = &texels[..levels
                .get(1)
                .map_or(texels.len(), |level| level.offset as usize)];
            if texels.len() != width as usize * height as usize * 4 {
                let path = std::path::Path::new(&directory).join(format!(
                    "texture-{texture:x}-{}-{width}x{height}-{generation:016x}.bin",
                    info.name
                ));
                if !path.exists() {
                    let _ = std::fs::create_dir_all(directory);
                    let _ = std::fs::write(path, texels);
                }
            } else {
                let path = std::path::Path::new(&directory).join(format!(
                    "texture-{texture:x}-{}-{generation:016x}.pam",
                    info.name
                ));
                if !path.exists() {
                    let mut image = format!(
                        "P7\nWIDTH {width}\nHEIGHT {height}\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
                    )
                    .into_bytes();
                    image.extend_from_slice(texels);
                    let _ = std::fs::create_dir_all(directory);
                    let _ = std::fs::write(path, image);
                }
            }
        }
        // Compare the packaged and derived layouts when an upload is made.
        let layout_note = layout.shape.and_then(|shape| {
            let derived = crate::nvn_format::base_block_shape(info, height, depth, layers);
            (shape != derived).then(|| {
                let builder = &self.objects[&texture].builder;
                format!(
                    "layout shape {shape:?} instead of {derived:?}: {} {width}x{height}x{depth} layers {layers} levels {levels_set} target {:?} packaged {:016x}",
                    info.name,
                    builder.get("Target").map(|value| value.x[0] as u32),
                    builder.get("PackagedTextureLayout").map_or(0, |value| value.x[1])
                )
            })
        });
        let source = TextureSource::Upload {
            key: texture,
            generation,
            width,
            height,
            shape,
            format: vk_format,
            texels,
            levels: levels.into(),
        };
        let backend = self.gpu.as_mut().unwrap();
        if stream {
            backend.renderer.upload_generated_bands(
                &source,
                upload_bytes,
                info.block_height,
                |bands, output| {
                    let first = bands[0].0.offset;
                    let mut index = 0;
                    while index < bands.len() {
                        let (region, y) = bands[index];
                        // Complete layers of one mip share decoder workers. A
                        // partial layer uses the same row workers on its band.
                        let count = bands[index..]
                            .iter()
                            .take_while(|(next, next_y)| {
                                next.level == region.level
                                    && *next_y == y
                                    && next.height == region.height
                            })
                            .count();
                        let start = (region.offset - first) as usize;
                        let finish = bands
                            .get(index + count)
                            .map_or(output.len(), |(next, _)| (next.offset - first) as usize);
                        pack_layers((region, y), &mut output[start..finish])?;
                        index += count;
                    }
                    Ok(())
                },
            )?;
            backend.stat("stat: streamed texture upload bytes", upload_bytes as u64);
        }
        if compressed_astc.is_some() {
            backend.stat("stat: compressed ASTC uploads", 1);
            backend.stat("stat: compressed ASTC upload bytes", upload_bytes as u64);
        }
        if matches!(&backing, TextureBacking::Virtual { .. }) {
            backend.stat("stat: texture uploads across virtual mappings", 1);
        }
        if has_large_texels(&source) {
            backend.pending_texel_releases.insert(texture);
        }
        backend
            .textures
            .insert(texture, (sample, source.clone(), backing));
        backend.cached_texture_ranges = None;
        backend.storage_hashes.insert(texture, storage_hashes);
        // The copy already wrote guest storage. Once its upload is cached,
        // keeping the source rows here can pin them beyond GPU residency.
        backend.copied_levels.remove(&texture);
        if uncached && storage_size <= SHADOW_LIMIT {
            if backend.shadows.contains_key(&texture) {
                backend.stat("stat: uncached uploads changed", 1);
            }
            backend.shadows.insert(texture, raw);
        } else {
            backend.shadows.remove(&texture);
        }
        backend.stat("stat: texture uploads", 1);
        if let Some(note) = layout_note {
            backend.note(note);
        }
        // ECHORA_UPLOAD_LOG (debugging): uploads counted by shape, to find
        // textures re-uploaded every present.
        if super::debug_var_os("ECHORA_UPLOAD_LOG").is_some() {
            let layout = if stride != 0 { "pitch" } else { "block" };
            let note = format!(
                "upload {} {width}x{height} {layout} at {base:#x} (texture {texture:#x})",
                info.name
            );
            *backend.notes.entry(note).or_default() += 1;
        }
        backend.note_texture_check(check_time);
        if beyond_limit {
            backend.stat("stat: uploads beyond the host's image limit", 1);
        }
        backend.stat(
            "stat: texture upload microseconds",
            upload_start.elapsed().as_micros() as u64,
        );
        if !uncached {
            backend.texture_checked.insert(texture, frame);
        } else {
            backend.texture_checked.remove(&texture);
        }
        Ok(source)
    }

    /// The native pool initializer writes an invalid-format, all-zero-channel
    /// descriptor at slot zero. Explicit registrations still take precedence.
    fn is_default_null_texture(&self, handle: u64) -> bool {
        handle & u64::from(echora_shader_abi::TEXTURE_INDEX_MASK) == 0
            && self.render.state.get("SetTexturePool").is_some_and(|bind| {
                let pool = bind.x[1];
                self.object(pool, "TexturePool").is_ok()
                    && self.render_texture_descriptor(pool, 0).is_none()
            })
    }

    /// The texture object a bound handle names through the bound pool.
    fn handle_texture(&self, handle: u64) -> Result<u64, String> {
        let pool = self
            .render
            .state
            .get("SetTexturePool")
            .ok_or("no texture pool is set")?
            .x[1];
        let id = (handle & 0xf_ffff) as u32;
        let entry = match self.render_texture_descriptor(pool, id) {
            Some(entry) => entry,
            None => {
                self.object(pool, "TexturePool")?;
                return Err(format!("texture {id} is not registered"));
            }
        };
        // The structure was reused for other storage or in another format
        // since registration: the descriptor still names the texture it
        // held then.
        let registered = (entry.x[2], entry.x[3] & 0xffff_ffff);
        let current = self.texture_identity(entry.x[0]);
        let mut resolved = entry.x[0];
        if registered.0 != 0 && current != Some(registered) {
            let same_virtual_texture = entry.v[0] != 0
                && self.virtual_texture_address(entry.x[0]) == Some(entry.v[0])
                && self
                    .objects
                    .get(&entry.x[0])
                    .and_then(|object| object.builder.get("Format"))
                    .is_some_and(|format| format.x[0] == registered.1);
            if !same_virtual_texture {
                let retired = super::retired_texture(registered);
                if self.objects.contains_key(&retired) {
                    resolved = retired;
                }
            }
        }
        // ECHORA_HANDLE_LOG=<storage hex>[,...] (debugging): each lookup of
        // a descriptor registered over that storage (or whose texture is
        // over it now), with the identity
        // (storage, format) registered and the object's now.
        if super::debug_var("ECHORA_HANDLE_LOG").is_ok_and(|wanted| {
            wanted.split(',').any(|item| {
                let item = u64::from_str_radix(item.trim().trim_start_matches("0x"), 16);
                item == Ok(registered.0) || current.is_some_and(|(storage, _)| item == Ok(storage))
            })
        }) {
            eprintln!(
                "handle present {} id {id} object {:x} registered {:x?} now {current:x?} at {} resolves {resolved:x}",
                self.presented_frames,
                entry.x[0],
                registered,
                entry.x[3] >> 32
            );
        }
        Ok(resolved)
    }

    /// The filters and wrap modes of the sampler a texture handle names
    /// (bits 20.. index the bound sampler pool). An unregistered sampler
    /// samples linearly, clamped to the edge. NVN filter and wrap values are
    /// inferred: min filters NEAREST, LINEAR, then NEAREST/LINEAR with the
    /// nearest mip level and NEAREST/LINEAR blending two levels, mag NEAREST,
    /// LINEAR; wrap CLAMP, REPEAT, MIRROR_CLAMP, MIRROR_CLAMP_TO_EDGE,
    /// MIRROR_CLAMP_TO_BORDER, CLAMP_TO_BORDER, MIRRORED_REPEAT,
    /// CLAMP_TO_EDGE.
    fn handle_sampler(&self, handle: u64) -> Sampler {
        let id = (handle >> 20 & 0xfff) as u32;
        self.render
            .state
            .get("SetSamplerPool")
            .and_then(|bind| self.render_sampler_descriptor(bind.x[1], id))
            .copied()
            .unwrap_or_default()
    }

    pub(super) fn sampler_from_properties(props: &BTreeMap<String, super::Args>) -> Sampler {
        let mut sampler = Sampler::default();
        // SetDefaults leaves only explicit overrides in the property bag.
        // A registered NVN sampler uses the same defaults its getters return.
        let property = |name: &str| {
            props
                .get(name)
                .copied()
                .or_else(|| super::sampler_default(name))
        };
        let filter = |value: u64| match value {
            0 | 2 | 4 => vk::Filter::NEAREST,
            _ => vk::Filter::LINEAR,
        };
        let wrap = |value: u64| match value {
            1 => vk::SamplerAddressMode::REPEAT,
            3 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
            // Vulkan has no mirror-clamp modes for a border or a half border.
            2 | 4 | 6 => vk::SamplerAddressMode::MIRRORED_REPEAT,
            5 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        };
        if let Some(args) = property("MinMagFilter") {
            sampler.min_filter = filter(args.x[0]);
            sampler.mag_filter = filter(args.x[1]);
            // Mipmapped min filters: 2/3 pick the nearest level, 4/5 blend
            // two levels; 0/1 sample only level 0.
            sampler.base_level_only = args.x[0] < 2;
            sampler.mipmap = if matches!(args.x[0], 4 | 5) {
                vk::SamplerMipmapMode::LINEAR
            } else {
                vk::SamplerMipmapMode::NEAREST
            };
        }
        if let Some(args) = property("WrapMode") {
            sampler.address = [wrap(args.x[0]), wrap(args.x[1]), wrap(args.x[2])];
        }
        // NVN's AVERAGE, MIN and MAX are 0, 1 and 2, as in Vulkan.
        if let Some(args) = property("ReductionFilter") {
            sampler.reduction = vk::SamplerReductionMode::from_raw(args.x[0] as i32);
        }
        // SetLodClamp(builder, float min, float max) and SetLodBias(builder,
        // float bias): the floats are the first vector registers.
        let float = |bits: u64| f32::from_bits(bits as u32);
        if let Some(args) = property("MaxAnisotropy") {
            let value = float(args.v[0]);
            if value.is_finite() {
                sampler.max_anisotropy = value.max(1.0);
            }
        }
        if let Some(args) = property("LodClamp") {
            let (min, max) = (float(args.v[0]), float(args.v[1]));
            if min.is_finite() && max.is_finite() {
                sampler.lod[0] = min.max(0.0);
                sampler.lod[1] = max.max(0.0);
            }
        }
        if let Some(args) = property("LodBias") {
            let bias = float(args.v[0]);
            if bias.is_finite() {
                sampler.lod[2] = bias.clamp(-16.0, 16.0);
            }
        }
        // SetCompare(builder, mode, function): mode 1 (compare R to the
        // texture) makes a shadow-map sampler; the function in the depth
        // test's numbering.
        if let Some(args) = property("Compare")
            && args.x[0] != 0
        {
            sampler.compare = Some(compare_op(args.x[1]));
        }
        // SetBorderColor (floats): the colour clamp-to-border reads outside
        // the texture (1.0 for the game's shadow maps: outside is lit).
        if let Some(args) = property("BorderColor") {
            sampler.border = args.x.map(|word| word as u32);
        }
        sampler
    }

    /// Combine the bound depth-stencil state's operations with the current
    /// queue's stencil masks and reference for each face.
    fn stencil_faces(&self) -> [StencilFace; 2] {
        std::array::from_fn(|face| {
            let values = self.render.stencil_values[face];
            StencilFace {
                compare_mask: values.compare_mask,
                write_mask: values.write_mask,
                reference: values.reference,
                ..self.render.raster.stencil[face]
            }
        })
    }

    /// Show presented texture `texture` in the host window (ECHORA_WINDOW).
    /// Returns false when there is no window to present to.
    /// Submit the recorded work at each present without waiting for it (the
    /// GPU runs a frame behind; reads of results wait in `resolve_storage`).
    /// The GPU has finished all work given to it: a fence the CPU waits
    /// for has then really signaled. Frames otherwise run on the GPU while
    /// the CPU prepares the next, and the application rewrites what it
    /// believes finished frames read (its per-frame parameter blocks, read
    /// in place from guest memory).
    pub(super) fn gpu_finish(&mut self) -> Result<(), String> {
        let Some(backend) = self.gpu.as_mut() else {
            return Ok(());
        };
        backend.stat("stat: GPU waits for a CPU sync wait", 1);
        backend.renderer.flush()
    }

    /// Whether GPU results wait to be stored in guest memory at a CPU
    /// wait (`resolve_storage`), and the renderer's completed serial.
    pub(super) fn gpu_resolve_pending(&self) -> bool {
        let Some(backend) = self.gpu.as_ref() else {
            return false;
        };
        !backend.pending_storage.is_empty()
            || !backend.in_place_writes.is_empty()
            || backend
                .resident
                .values()
                .any(|pool| pool.uncached && !pool.gpu_dirty.is_empty())
    }

    /// Serial of the GPU submission holding everything recorded so far
    /// (0 without a GPU).
    pub(super) fn gpu_recorded_serial(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(0, |backend| backend.renderer.recorded_serial())
    }

    /// A CPU wait on a signaled sync: waits for the submission that held
    /// the work before its fence, or for everything when that is unknown.
    /// The submission a CPU read would wait for first (stores through the
    /// page table, `resolve_gpu_written`), submitted if still recording;
    /// None when none or it has finished. The caller waits for it without
    /// the NVN state (`gpu_poll_completed`, `gpu_completed_serial`).
    pub(super) fn gpu_read_wait_serial(&mut self) -> Result<Option<(u64, u64)>, String> {
        let Some(backend) = self.gpu.as_mut() else {
            return Ok(None);
        };
        if !backend.page_table_wrote || !backend.page_table_writes {
            return Ok(None);
        }
        let serial = backend
            .page_table_write_serial
            .min(backend.observable_serial);
        // Up to the last signal: its marker, when it is in that batch.
        let marker = backend
            .observable_marker
            .filter(|&marker| backend.renderer.marker_serial(marker) == Some(serial))
            .unwrap_or(0);
        if serial <= backend.renderer.completed_serial()
            || (marker != 0 && backend.renderer.marker_done(marker))
        {
            return Ok(None);
        }
        backend.renderer.submit_through(serial)?;
        Ok(Some((serial, marker)))
    }

    /// Submit the batch with this serial if it is still being recorded.
    pub(super) fn gpu_submit_through(&mut self, serial: u64) -> Result<(), String> {
        match self.gpu.as_mut() {
            Some(backend) => backend.renderer.submit_through(serial),
            None => Ok(()),
        }
    }

    /// Note finished submissions without waiting.
    pub(super) fn gpu_poll_completed(&mut self) -> Result<(), String> {
        match self.gpu.as_mut() {
            Some(backend) => backend.renderer.poll_completed(),
            None => Ok(()),
        }
    }

    fn archive_inactive_targets(&mut self) -> Result<(), String> {
        let Some(backend) = self.gpu.as_mut() else {
            return Ok(());
        };
        use echora_gpu::renderer::ArchiveRequest;
        backend.renderer.finish_target_archives()?;
        let present = self.presented_frames;
        // Targets moved or discarded since they retired leave the map.
        let renderer = &backend.renderer;
        backend
            .retired_since
            .retain(|&key, _| renderer.existing_target(key).is_some());
        let mut candidates: Vec<_> = backend
            .retired_since
            .iter()
            .filter_map(|(&key, &seen)| {
                if present.saturating_sub(seen) < ARCHIVE_AFTER_PRESENTS {
                    return None;
                }
                let target = backend.renderer.existing_target(key)?;
                let (width, height) = target.extent(0);
                Some((std::cmp::Reverse(u64::from(width) * u64::from(height)), key))
            })
            .collect();
        candidates.sort_unstable();
        for (_, key) in candidates.into_iter().take(ARCHIVES_PER_SUBMIT) {
            let request = backend.renderer.queue_target_archive(key)?;
            if matches!(request, ArchiveRequest::Queued)
                && let Some(cpus) = self.archive_cpus.take()
            {
                // A child started on the replay thread would inherit its
                // reserved CPU even when it spends the whole frame compressing.
                backend
                    .renderer
                    .start_archive_worker(move || crate::host_cores::run_on(Some(&cpus)));
            }
            match request {
                ArchiveRequest::Queued | ArchiveRequest::Ineligible => {
                    backend.retired_since.remove(&key);
                }
                ArchiveRequest::Deferred => {}
            }
        }
        Ok(())
    }

    /// The serial of the last finished submission.
    pub(super) fn gpu_completed_serial(&self) -> u64 {
        self.gpu
            .as_ref()
            .map_or(u64::MAX, |backend| backend.renderer.completed_serial())
    }

    /// Work recorded before submission `serial` ends at a fence or event
    /// the guest can see signaled.
    /// A marker is set here (`Renderer::mark`): a CPU wait for this point
    /// (a sync wait, a read of what the work before it stored) then ends
    /// when the GPU passes it, not when the rest of its batch, what the
    /// replay records after it, has run too. The marker, if one was set.
    pub(super) fn gpu_observable(&mut self, serial: u64) -> Option<u64> {
        let backend = self.gpu.as_mut()?;
        backend.observable_serial = backend.observable_serial.max(serial);
        let marker = match backend.renderer.mark() {
            Ok(marker) => marker,
            Err(error) => {
                backend.note(format!("marking a signal: {error}"));
                None
            }
        };
        backend.observable_marker = marker;
        backend.page_table_wrote_after_signal = false;
        marker
    }

    /// Whether the GPU passed marker `marker` (0: none).
    pub(super) fn gpu_marker_done(&self, marker: u64) -> bool {
        marker != 0
            && self
                .gpu
                .as_ref()
                .is_some_and(|backend| backend.renderer.marker_done(marker))
    }

    pub(super) fn gpu_wait_sync(&mut self, serial: Option<u64>) -> Result<(), String> {
        let Some(backend) = self.gpu.as_mut() else {
            return Ok(());
        };
        backend.stat("stat: GPU waits for a CPU sync wait", 1);
        // Census: how far the waited-for work is from what is recorded.
        let recorded = backend.renderer.recorded_serial();
        let census = match serial {
            None => "stat: sync waits for everything (no serial)",
            Some(serial) if serial >= recorded && recorded > backend.renderer.flushes => {
                "stat: sync waits on work still recording"
            }
            Some(serial) if serial + 1 >= recorded => "stat: sync waits on the last submission",
            Some(_) => "stat: sync waits on earlier submissions",
        };
        backend.stat(census, 1);
        match serial {
            Some(serial) => backend.renderer.wait_for(serial),
            None => backend.renderer.flush(),
        }
    }

    pub(super) fn gpu_submit(&mut self) -> Result<(), String> {
        self.archive_inactive_targets()?;
        match self.gpu.as_mut() {
            Some(backend) => backend.renderer.submit_frame(),
            None => Ok(()),
        }
    }

    pub(crate) fn gpu_has_presenter(&self) -> bool {
        self.gpu
            .as_ref()
            .and_then(|backend| backend.presenter.as_ref())
            .is_some_and(Result::is_ok)
    }

    /// ECHORA_CAPTURE_ASYNC=<file> (debugging): every presented frame from
    /// present ECHORA_CAPTURE_FROM on, scaled to ECHORA_CAPTURE_ASYNC_SIZE
    /// (`WxH`, default 320x180) RGBA8, appended to the file as a 16-byte
    /// header (present, width, height as little-endian u64, u32, u32) and
    /// its texels. The GPU copies each frame in order with the frame's work
    /// and the bytes are written once it has finished: unlike
    /// ECHORA_CAPTURE_PRESENTS, nothing waits for the GPU, so frames that
    /// depend on timing between the guest and the GPU are kept as shown.
    pub(super) fn gpu_capture_thumbnail(&mut self, texture: u64) -> Result<(), String> {
        let Some(path) = super::debug_var_os("ECHORA_CAPTURE_ASYNC") else {
            return Ok(());
        };
        let (width, height) = super::debug_var("ECHORA_CAPTURE_ASYNC_SIZE")
            .ok()
            .and_then(|size| {
                let (width, height) = size.split_once('x')?;
                Some((width.parse::<u32>().ok()?, height.parse::<u32>().ok()?))
            })
            .filter(|&(width, height)| width > 0 && height > 0)
            .unwrap_or((320, 180));
        let from = super::debug_var("ECHORA_CAPTURE_FROM")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(0);
        let present = self.presented_frames;
        let backend = self.gpu.as_mut().unwrap();
        if present >= from && backend.renderer.existing_target(texture).is_some() {
            let token = backend
                .renderer
                .queue_thumbnail_read(texture, width, height)?;
            backend.thumbnail_reads.push_back((present, token));
        }
        backend.renderer.poll_completed()?;
        let tokens: Vec<u64> = backend
            .thumbnail_reads
            .iter()
            .map(|&(_, token)| token)
            .collect();
        let mut reads = backend.renderer.take_reads(&tokens);
        if reads.is_empty() {
            return Ok(());
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|error| format!("ECHORA_CAPTURE_ASYNC: {error}"))?;
        // In present order: a later read may finish first only when an
        // earlier one is still waiting, so stop at the first missing one.
        while let Some(&(present, token)) = backend.thumbnail_reads.front() {
            let Some(bytes) = reads.remove(&token) else {
                break;
            };
            backend.thumbnail_reads.pop_front();
            let mut header = Vec::with_capacity(16);
            header.extend_from_slice(&present.to_le_bytes());
            header.extend_from_slice(&width.to_le_bytes());
            header.extend_from_slice(&height.to_le_bytes());
            use std::io::Write;
            file.write_all(&header)
                .and_then(|()| file.write_all(&bytes))
                .map_err(|error| format!("ECHORA_CAPTURE_ASYNC: {error}"))?;
        }
        Ok(())
    }

    pub(super) fn gpu_present_window(&mut self, texture: u64) -> Result<bool, String> {
        let Some(window) = crate::window::shared() else {
            return Ok(false);
        };
        let backend = self.gpu.as_mut().unwrap();
        if backend.presenter.is_none() {
            let preferred_modes = crate::menu::present_modes(crate::settings::get().display.vsync);
            let created = window
                .handle()
                .ok_or_else(|| "no window".to_string())
                .and_then(|handle| Presenter::new(&backend.renderer.gpu, handle, preferred_modes));
            backend.presenter = Some(created.map_err(|error| {
                backend.note(format!("window presentation failed: {error}"));
            }));
        }
        let Some(Ok(presenter)) = backend.presenter.as_mut() else {
            return Ok(false);
        };
        if backend.renderer.existing_target(texture).is_none() {
            return Ok(true);
        }
        if window.menu.active() {
            let _paused = self.clock.as_ref().and_then(|clock| clock.pause());
            crate::menu::show(
                window,
                &mut backend.renderer,
                presenter,
                texture,
                &mut self.graphics_addons,
            )?;
            // Previous display deadlines no longer apply after a pause.
            self.window_timing.clear();
        }
        backend
            .renderer
            .present(presenter, texture, window.size())?;
        Ok(true)
    }

    /// Execute DispatchCompute(cmd, x, y, z) on the GPU. Bindings follow
    /// the inferred map: uniform buffer slot s is c(3+s), texture slot s's
    /// handle is at c0 + 0x40 + 8 * s; storage buffer slot s's address and size sit in driver
    /// constant buffer c0 at 0x20 + 16 * s (inferred: two programs read c0
    /// +0x20 and +0x30, and share the buffer bound to slot 1), so c0 is
    /// synthesized with the bound storage buffers. Each
    /// storage buffer is passed from its 16-byte-aligned base, as the
    /// program indexes it, and written back to guest memory afterwards.
    /// CopyTextureToTexture between render targets: a scaled blit of the
    /// source region into the destination region. Copies from textures
    /// that were never rendered to, and views of other levels or layers,
    /// are not modeled.
    /// The image a texture renders into, with the array layers used by
    /// uploads and sampling.
    fn render_shape(&self, texture: u64) -> ImageShape {
        let Ok(properties) = self.texture_properties(texture) else {
            return ImageShape::D2 { layers: 1 };
        };
        let target = properties.target;
        let (_, depth) =
            texture_height_and_depth(target, properties.height.unwrap_or(1), properties.depth);
        match target {
            0 | 3 => ImageShape::D1 { layers: depth },
            // TARGET_3D: a volume of all its slices (the fog's froxel
            // volumes are 96 deep), as the dispatch image binding makes it;
            // one 2D layer would drop every store past slice 0.
            2 => ImageShape::D3 { depth },
            4 => ImageShape::D2 { layers: depth },
            // TARGET_CUBEMAP (and arrays): six faces even when Depth is
            // left at 1, as the upload path makes cubes; one 2D layer
            // left a cube sample nothing to read.
            8 | 9 => ImageShape::Cube {
                layers: depth.max(6) / 6 * 6,
            },
            _ => ImageShape::D2 { layers: 1 },
        }
    }

    /// The render target of texture `texture`, created at its size,
    /// format, levels and layers.
    #[track_caller]
    fn ensure_render_target(&mut self, texture: u64) -> Result<(u32, u32), String> {
        if self.depth_traced(texture)
            && self
                .gpu
                .as_ref()
                .is_some_and(|backend| backend.renderer.existing_target(texture).is_none())
        {
            eprintln!(
                "depth trace present {} target {texture:x} created from {}",
                self.presented_frames,
                std::panic::Location::caller()
            );
        }
        let generation = super::debug_generation();
        if self.target_shapes.0 != generation {
            self.target_shapes = (generation, HashMap::default());
        }
        let (width, height, format, levels, shape, storage) =
            match self.target_shapes.1.get(&texture) {
                Some(known) => *known,
                None => {
                    let (width, height, format) = self.target_shape(texture)?;
                    const TEXTURE_FLAG_IMAGE: u64 = 0x4;
                    let storage = self
                        .object(texture, "Texture")?
                        .builder
                        .get("Flags")
                        .is_some_and(|flags| flags.x[0] & TEXTURE_FLAG_IMAGE != 0);
                    let known = (
                        width,
                        height,
                        format,
                        self.texture_levels(texture),
                        self.render_shape(texture),
                        storage,
                    );
                    self.target_shapes.1.insert(texture, known);
                    known
                }
            };
        let backend = self.gpu.as_mut().unwrap();
        if storage {
            backend
                .renderer
                .guest_sized_target(texture, width, height, shape, format, levels)?;
        } else {
            backend
                .renderer
                .shaped_target(texture, width, height, shape, format, levels)?;
        }
        Ok((width, height))
    }

    /// ECHORA_DEPTH_TRACE=<storage hex> (debugging): whether `texture`'s
    /// storage is the traced one; draws, clears and copies over it are
    /// logged.
    pub(super) fn depth_traced(&self, texture: u64) -> bool {
        // ECHORA_DEPTH_TRACE=<storage>[,...].
        super::debug_var("ECHORA_DEPTH_TRACE").is_ok_and(|wanted| {
            let storage = self.texture_storage(texture);
            wanted.split(',').any(|item| {
                u64::from_str_radix(item.trim().trim_start_matches("0x"), 16).ok() == storage
            })
        })
    }

    pub(super) fn gpu_copy_texture(
        &mut self,
        core: &Guest,
        command: &Command,
    ) -> Result<(), String> {
        if self.depth_traced(command.x[1]) || self.depth_traced(command.x[4]) {
            eprintln!(
                "depth trace present {} copy {:x} ({:x?}) -> {:x} ({:x?})",
                self.presented_frames,
                command.x[1],
                self.texture_storage(command.x[1]),
                command.x[4],
                self.texture_storage(command.x[4])
            );
        }
        if command.captured.len() < 16 {
            return Err("texture copy has no recorded regions".into());
        }
        let recorded = |key, region: usize, view: usize| -> Result<_, String> {
            let transfer = super::TexelTransfer {
                region: std::array::from_fn(|index| command.captured[region + index] as u32),
                bases: [command.captured[view], command.captured[view + 1]],
                strides: [0; 2],
            };
            let target = self
                .object(key, "Texture")?
                .builder
                .get("Target")
                .map_or(1, |args| args.x[0] as u32);
            let [x, y, z, width, height, planes] = transfer.region_for(target);
            let level =
                u32::try_from(transfer.bases[0]).map_err(|_| "texture copy mip level overflows")?;
            let layer = u32::try_from(transfer.bases[1])
                .ok()
                .and_then(|layer| layer.checked_add(z))
                .ok_or("texture copy layer overflows")?;
            Ok((
                level,
                layer,
                [x as i32, y as i32, width as i32, height as i32],
                planes,
            ))
        };
        let (from, to) = (command.x[1], command.x[4]);
        let (source_level, source_layer, source, source_planes) = recorded(from, 0, 12)?;
        let (destination_level, destination_layer, destination, destination_planes) =
            recorded(to, 6, 14)?;
        if source_planes == 0 || destination_planes == 0 {
            return Ok(());
        }
        if source_planes != destination_planes {
            return Err("texture copy has different source and destination plane counts".into());
        }
        // A view or another texture object may name a region of an existing
        // target. Rendered mips keep their own level in that target.
        let target = |texture| {
            self.resolve_target(texture).or_else(|| {
                self.target_sharing_storage(texture, false)
                    .map(|key| (key, 0))
            })
        };
        let (from, source_base) = target(from).ok_or("source is not a render target")?;
        let (to, destination_base) = target(to).unwrap_or((to, 0));
        let source_level = source_base
            .checked_add(source_level)
            .ok_or("source copy level overflows")?;
        let destination_level = destination_base
            .checked_add(destination_level)
            .ok_or("destination copy level overflows")?;
        if self.depth_traced(command.x[1]) || self.depth_traced(command.x[4]) {
            eprintln!(
                "depth trace present {} copy resolved {from:x} -> {to:x} source {source:?} destination {destination:?}",
                self.presented_frames
            );
        }
        self.ensure_render_target(to)?;
        let renderer = &self.gpu.as_ref().unwrap().renderer;
        if source_planes > 1 {
            let fits = |key: u64, level: u32, first: u32| {
                renderer.target_info(key).is_some_and(|target| {
                    level < target.levels
                        && first.checked_add(source_planes).is_some_and(|end| {
                            end <= (target.shape.depth() >> level).max(target.shape.layers())
                        })
                })
            };
            if !fits(from, source_level, source_layer)
                || !fits(to, destination_level, destination_layer)
            {
                return Err("texture copy plane range is outside the render target".into());
            }
        }
        if renderer.partial_write_needs_initialization(
            to,
            destination_level,
            destination_layer,
            Some(destination),
        ) {
            self.initialize_new_targets(core);
        }
        let traced = (self.depth_traced(command.x[1]) || self.depth_traced(command.x[4]))
            && source_planes == 1
            && source_layer == 0
            && destination_layer == 0;
        let present = self.presented_frames;
        let renderer = &mut self.gpu.as_mut().unwrap().renderer;
        renderer.restore_archived_target(from)?;
        // When destinations overlap later source planes, read the higher
        // planes first so no copy observes an earlier destination write.
        let reverse =
            from == to && source_level == destination_level && destination_layer > source_layer;
        for index in 0..source_planes {
            let offset = if reverse {
                source_planes - 1 - index
            } else {
                index
            };
            renderer.copy_target_level(
                (from, source_level, source_layer + offset),
                source,
                (to, destination_level, destination_layer + offset),
                destination,
            )?;
        }
        // A traced copy: both ends read back after it, and how many texels
        // differ (a depth copy a later EQUAL test relies on must be exact).
        if traced {
            renderer.flush()?;
            let formats = (
                renderer.existing_target(from).map(|target| target.format),
                renderer.existing_target(to).map(|target| target.format),
            );
            let (a, b) = (
                renderer.read_target_level(from, source_level),
                renderer.read_target_level(to, destination_level),
            );
            match (a, b) {
                (Ok(a), Ok(b)) => {
                    let mean = |texels: &[[f32; 4]]| {
                        texels.iter().map(|texel| f64::from(texel[0])).sum::<f64>()
                            / texels.len().max(1) as f64
                    };
                    let differ = a.iter().zip(&b).filter(|(x, y)| x[0] != y[0]).count();
                    eprintln!(
                        "depth trace present {present} copy check formats {formats:?} means {:.6} {:.6} texels {} {} differ {differ}",
                        mean(&a),
                        mean(&b),
                        a.len(),
                        b.len()
                    );
                }
                (a, b) => eprintln!(
                    "depth trace present {present} copy check unreadable {:?} {:?}",
                    a.err(),
                    b.err()
                ),
            }
        }
        Ok(())
    }

    /// Storage writes use guest texel coordinates, including volume slices.
    fn prepare_compute_image(&mut self, texture: u64) -> Result<(u64, vk::Format), String> {
        let (width, height, format) = self.target_shape(texture)?;
        let levels = self.texture_levels(texture);
        let shape = self.render_shape(texture);
        // An image binding can name the same physical texels as an earlier
        // attachment. A new image initialized from guest RAM would lose
        // those GPU writes, including any texels this dispatch leaves alone.
        let renderer = &self.gpu.as_ref().unwrap().renderer;
        let target = if renderer
            .target_info(texture)
            .is_none_or(|info| !info.initialized)
        {
            self.refresh_target_index();
            let backend = self.gpu.as_ref().unwrap();
            self.texture_storage(texture)
                .and_then(|base| backend.target_index.storage.get(&base))
                .into_iter()
                .flatten()
                .copied()
                .find(|&alias| {
                    backend.renderer.target_info(alias).is_some_and(|info| {
                        info.initialized
                            && (info.width, info.height) == (width, height)
                            && info.shape == shape
                            && info.levels == levels
                            && info.scale.is_one()
                            && self.texture_alias_layout_matches(texture, alias, info)
                    }) && self.texture_object_backing(texture).is_some_and(|backing| {
                        self.texture_object_backing(alias).as_ref() == Some(&backing)
                    })
                })
                .unwrap_or(texture)
        } else {
            texture
        };
        let renderer = &mut self.gpu.as_mut().unwrap().renderer;
        renderer.guest_sized_target(target, width, height, shape, format, levels)?;
        if target != texture {
            renderer.discard_undefined_target(texture);
        }
        if matches!(shape, ImageShape::D3 { .. })
            && super::debug_var_os("ECHORA_GPU_FLOW").is_some()
        {
            eprintln!(
                "present {}: dispatch writes 3D image {texture:x} {width}x{height} {shape:?}",
                self.presented_frames
            );
        }
        Ok((target, format))
    }

    pub(super) fn gpu_dispatch(
        &mut self,
        core: &mut Guest,
        command: &Command,
    ) -> Result<(), String> {
        // What later texture bindings resolve to is not changed by running
        // it: images it writes are targets (their bindings name them), and
        // results it stores back into a texture's memory invalidate it
        // (`gpu_invalidate`, which evicts the bindings over those bytes);
        // guest textures are checked again each present.
        let bind = self
            .render
            .state
            .get("BindProgram@5")
            .ok_or("no compute program bound")?;
        let program = self
            .objects
            .get(&bind.x[1])
            .ok_or("bound compute program is not initialized")?;
        let stage_args = program
            .state
            .get("Stage0")
            .ok_or("bound program has no shaders")?;
        let (address, control) = (stage_args.x[0], stage_args.x[1]);
        // Control section words (inferred from two programs): workgroup
        // size x, y, z at 0x58, 0x5c, 0x60, shared memory bytes at 0x64 and
        // local memory bytes per invocation at 0x68 (inferred: in all 321
        // captured compute programs it covers every constant local offset).
        let mut compute = [0u32; 5];
        for (index, value) in compute.iter_mut().enumerate() {
            *value = core
                .memory
                .read_u32(control + 0x58 + 4 * index as u64)
                .map_err(|trap| format!("compute control section: {trap:?}"))?;
        }
        if compute[..3].iter().any(|size| *size == 0 || *size > 1024) {
            return Err(format!("compute workgroup {:?}", &compute[..3]));
        }
        // The jump proof and the shader bind see the same snapshot of
        // bank 1. Only the bytes read by the table shape the translation.
        let constants = self.stage_constants_of(core, *stage_args);
        let (mut stage, mut code_key) = self.translate_stage(
            core,
            address,
            [0; 3],
            None,
            [0; 32],
            compute,
            None,
            constants.as_deref(),
            &[],
            &[],
        )?;
        // Storage pointers the NVN tracking found outside c0 were constants,
        // not addresses (floats 1.0 and 10.0 in c1): such a program reads
        // its pointers as raw arguments instead, picking among every
        // mapped candidate at run time.
        if stage.descriptors.iter().any(|descriptor| {
            descriptor.kind() == DescriptorKind::StorageBuffer
                && descriptor.cbuf_index != 0
                && descriptor.flags & 32 == 0
        }) && self.gpu.as_mut().unwrap().native_programs.insert(code_key)
        {
            (stage, code_key) = self.translate_stage(
                core,
                address,
                [0; 3],
                None,
                [0; 32],
                compute,
                None,
                constants.as_deref(),
                &[],
                &[],
            )?;
        }
        if stage.stage != Stage::Compute {
            return Err(format!("bound compute stage is {:?}", stage.stage));
        }
        // ECHORA_GPU_C1_PROBE (debugging): for programs translated with raw
        // pointers, the words c1 could hold (the stage's constants, each
        // pushed root table, the first bound uniform buffers), every 300th
        // present.
        if super::debug_var_os("ECHORA_GPU_C1_PROBE").is_some()
            && self.presented_frames.is_multiple_of(300)
            && self
                .gpu
                .as_ref()
                .unwrap()
                .native_programs
                .contains(&code_key)
        {
            let words = |bytes: &[u8]| -> Vec<String> {
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .take(4)
                    .map(|word| format!("{:#x}", u64::from_le_bytes(*word)))
                    .collect()
            };
            let constants = constants.as_deref().unwrap_or_default();
            eprintln!(
                "c1probe present {} {:016x} constants {:?}",
                self.presented_frames,
                code_key,
                words(constants)
            );
            for (table, root) in self.render.roots[1].iter().enumerate().take(4) {
                let bytes: Vec<u8> = root[..8]
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .collect();
                eprintln!("c1probe   root {table} {:?}", words(&bytes));
            }
            for slot in 0..4 {
                if let Some(bind) = self.render.bound_uniforms.get(5, slot) {
                    eprintln!("c1probe   ubo {slot} {:#x}+{:#x}", bind.x[3], bind.x[4]);
                }
            }
        }
        // ECHORA_GPU_SKIP_DISPATCH=<program key>[,...] (debugging): those
        // compute programs are not run.
        if super::debug_var("ECHORA_GPU_SKIP_DISPATCH").is_ok_and(|skipped| {
            skipped
                .split(',')
                .any(|skip| skip == format!("{:016x}", code_key))
        }) {
            return Ok(());
        }
        // For skipped dispatches: the program's bindings and the compute
        // slots bound, from which the driver constant layout is inferred.
        let layout = |nvn: &Self| {
            let descriptors: Vec<String> = stage
                .descriptors
                .iter()
                .map(|d| format!("{:?}@c{}+{:#x}", d.kind(), d.cbuf_index, d.cbuf_offset))
                .collect();
            let bound: Vec<&str> = nvn
                .render
                .state
                .keys()
                .filter(|key| key.contains("/5/"))
                .copied()
                .collect();
            format!(
                "program {:#x} uses [{}], bound [{}]",
                code_key,
                descriptors.join(" "),
                bound.join(" ")
            )
        };
        // The driver constant buffer c0 of a compute program is a table of
        // its resources, in this order: uniform buffers (16 bytes each:
        // address and size), storage buffers (16 bytes), texture handles
        // (8 bytes), image handles (8 bytes). The counts are bytes 0xb1 (+1),
        // 0xb2, 0xb3 and 0xb6 of the control section, whose word 0xb8 holds
        // the table's size in its high half (inferred from the compute
        // programs dumped).
        let mut header = [0u8; 12];
        core.memory
            .read(control + 0xb0, &mut header)
            .map_err(|trap| format!("compute control section: {trap:?}"))?;
        // The resources are packed against the table's end: uniform
        // buffers may be followed by padding (program 0xf9e5b02b5fabff78:
        // one uniform buffer, textures from 0x50 in a 0x70-byte table), so
        // the bases count back from the size.
        let table_end = u32::from(u16::from_le_bytes([header[10], header[11]]));
        let image_base = table_end.saturating_sub(8 * u32::from(header[6]));
        let texture_base = image_base.saturating_sub(8 * u32::from(header[3]));
        let storage_base = texture_base.saturating_sub(16 * u32::from(header[2]));
        if storage_base < 16 * (u32::from(header[1]) + 1) {
            return Err(format!(
                "compute resource table {header:02x?} overlaps its uniform buffers"
            ));
        }
        let slot = |descriptor: &shader::Descriptor, kind: DescriptorKind| -> Option<u32> {
            if descriptor.cbuf_index != 0 {
                return None;
            }
            let offset = descriptor.cbuf_offset;
            match kind {
                DescriptorKind::StorageBuffer if (storage_base..texture_base).contains(&offset) => {
                    Some((offset - storage_base) / 16)
                }
                DescriptorKind::Texture | DescriptorKind::TextureBuffer
                    if (texture_base..image_base).contains(&offset) =>
                {
                    Some((offset - texture_base) / 8)
                }
                DescriptorKind::Image if (image_base..table_end).contains(&offset) => {
                    Some((offset - image_base) / 8)
                }
                _ => None,
            }
        };
        let unplaced = |nvn: &Self, descriptor: &shader::Descriptor| {
            format!(
                "{:?} binding at c{}+{:#x} in compute (control 0xb0.. {:02x?}): {}",
                descriptor.kind(),
                descriptor.cbuf_index,
                descriptor.cbuf_offset,
                header,
                layout(nvn),
            )
        };
        let mut c0 = vec![0u8; (table_end as usize).max(0x100)];
        // The 16-byte head: the table's byte length, then the dispatch's
        // workgroup counts (x, y, z), which programs read to size their
        // work (a reduction's 1 / invocation count). The SDK's own buffers
        // under Lichii read [0xb0, 8, 9, 12] for an 8x9x12 dispatch whose
        // tables end at 0xb0. The GPU fills the counts for indirect work.
        c0[..4].copy_from_slice(&table_end.to_le_bytes());
        if !command.name.ends_with("DispatchComputeIndirect") {
            for (axis, count) in command.x[1..4].iter().enumerate() {
                let at = 4 + axis * 4;
                c0[at..at + 4].copy_from_slice(&(*count as u32).to_le_bytes());
            }
        }
        // After the head: root tables 0-7 (words pushed with
        // PushComputeConstants), their word counts at control +0xa9..0xb0,
        // each padded to four words; then the uniform buffers' addresses
        // and sizes (16 bytes each) up to the storage buffers.
        let mut root_counts = [0u8; 8];
        core.memory
            .read(control + 0xa9, &mut root_counts)
            .map_err(|trap| format!("compute control section: {trap:?}"))?;
        let mut at = 0x10usize;
        for (table, &count) in root_counts.iter().enumerate() {
            let words = usize::from(count).min(64);
            if let Some(root) = self.render.roots[1].get(table) {
                for (index, word) in root[..words].iter().enumerate() {
                    if let Some(slot) = c0.get_mut(at + index * 4..at + index * 4 + 4) {
                        slot.copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
            at += words.next_multiple_of(4) * 4;
        }
        for slot in 0..u32::from(header[1]) {
            let entry = at + slot as usize * 16;
            if entry + 12 > storage_base as usize {
                break;
            }
            if let Some(bind) = self.render.bound_uniforms.get(5, u64::from(slot)) {
                c0[entry..entry + 8].copy_from_slice(&bind.x[3].to_le_bytes());
                c0[entry + 8..entry + 12].copy_from_slice(&(bind.x[4] as u32).to_le_bytes());
            }
        }
        // The storage buffers' addresses and sizes, every bound slot of the
        // table: a program reaching global memory through the page table
        // reads them from c0 itself (a counter's address, for one), with no
        // storage binding of its own.
        if stage.push_fields & echora_shader_abi::PUSH_PAGE_TABLE != 0 {
            for slot in 0..u32::from(header[2]) {
                let entry = (storage_base + slot * 16) as usize;
                if entry + 12 > texture_base as usize || entry + 12 > c0.len() {
                    break;
                }
                if let Some(bind) = self.render.bound_storage.get(5, u64::from(slot)) {
                    c0[entry..entry + 8].copy_from_slice(&bind.x[3].to_le_bytes());
                    c0[entry + 8..entry + 12].copy_from_slice(&(bind.x[4] as u32).to_le_bytes());
                }
            }
        }
        let mut storage = echora_gpu::FastMap::default();
        let mut storage_in_place = echora_gpu::FastMap::default();
        // Each storage binding's GPU range (ECHORA_DUMP_DISPATCH).
        let mut storage_ranges = Vec::new();
        let mut written_back = Vec::new();
        let mut uniforms = echora_gpu::FastMap::default();
        let mut textures = echora_gpu::FastMap::default();
        let mut images = echora_gpu::FastMap::default();
        // The view formats images are written through (see
        // `Dispatch::image_formats`).
        let mut image_formats = echora_gpu::FastMap::default();
        for descriptor in &stage.descriptors {
            let entry = descriptor.cbuf_offset as usize;
            match descriptor.kind() {
                DescriptorKind::StorageBuffer => {
                    let native = descriptor.flags & 32 != 0;
                    let (gpu, size) = match slot(descriptor, DescriptorKind::StorageBuffer) {
                        // A raw pointer candidate (the program picks among
                        // them by address): one that maps nowhere binds
                        // zeros it never selects.
                        _ if native => match self.native_pointer(
                            core,
                            descriptor,
                            &c0,
                            constants.as_deref().unwrap_or_default(),
                        )? {
                            Some(found) => found,
                            None => {
                                storage.insert(descriptor.binding, vec![0; 16]);
                                self.gpu
                                    .as_mut()
                                    .unwrap()
                                    .stat("stat: compute native pointers unmapped", 1);
                                continue;
                            }
                        },
                        Some(slot) => {
                            let bind = self
                                .render
                                .bound_storage
                                .get(5, u64::from(slot))
                                .ok_or_else(|| {
                                    format!(
                                        "storage buffer 5/{slot} is not bound: {}",
                                        layout(self)
                                    )
                                })?;
                            (bind.x[3], bind.x[4])
                        }
                        // Global memory through an address and size kept
                        // elsewhere in c0: a uniform buffer's entry or the
                        // pushed constants (OoT's post-movie passes).
                        None => {
                            let pointer = constant_pointer(descriptor, &c0);
                            let (gpu, size) = pointer
                                .filter(|&(gpu, size)| gpu != 0 && size != 0)
                                .ok_or_else(|| unplaced(self, descriptor))?;
                            self.gpu.as_mut().unwrap().note(format!(
                                "compute storage through c{}+{:#x}",
                                descriptor.cbuf_index, descriptor.cbuf_offset
                            ));
                            (gpu, size)
                        }
                    };
                    let base = gpu & !15;
                    let length = gpu - base + size;
                    // ECHORA_STORAGE_WRITE_LOG=<gpu start>-<end>[,...] or
                    // `all` (buffers up to 64 KiB) (debugging): each
                    // dispatch binding a storage buffer it writes over that
                    // range, with the present.
                    if let Ok(ranges) = super::debug_var("ECHORA_STORAGE_WRITE_LOG")
                        && descriptor.flags & 1 != 0
                        && super::debug_var("ECHORA_STORAGE_WRITE_LOG_FROM")
                            .ok()
                            .and_then(|value| value.parse::<u64>().ok())
                            .is_none_or(|from| self.presented_frames >= from)
                        && super::debug_var("ECHORA_STORAGE_WRITE_LOG_TO")
                            .ok()
                            .and_then(|value| value.parse::<u64>().ok())
                            .is_none_or(|to| self.presented_frames <= to)
                        && (ranges == "all" && size <= 0x10000
                            || ranges.split(',').any(|range| {
                            range.split_once('-').is_some_and(|(start, end)| {
                                let parse = |text: &str| {
                                    u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok()
                                };
                                matches!((parse(start), parse(end)), (Some(start), Some(end)) if gpu < end && start < gpu + size)
                            })
                        }))
                    {
                        eprintln!(
                            "storage write present {} dispatch {:016x} binding {} gpu {gpu:#x}+{size:#x}",
                            self.presented_frames, code_key, descriptor.binding
                        );
                    }
                    if descriptor.cbuf_index == 0 && !native {
                        c0[entry..entry + 8].copy_from_slice(&gpu.to_le_bytes());
                        c0[entry + 8..entry + 12].copy_from_slice(&(size as u32).to_le_bytes());
                    }
                    let guest = self.gpu_to_guest(base, length)?;
                    storage_ranges.push((descriptor.binding, base, length));
                    // ECHORA_GPU_STORAGE_PROBE=<program key> (debugging): each
                    // storage buffer that program binds, its flags and the
                    // path it takes, at every 300th present.
                    let probing = super::debug_var("ECHORA_GPU_STORAGE_PROBE")
                        .is_ok_and(|probe| probe == format!("{:016x}", code_key))
                        && self.presented_frames.is_multiple_of(300);
                    if probing {
                        eprintln!(
                            "probe present {} {:016x} binding {} c{}+{:#x} gpu {gpu:#x} size {size:#x} flags {:#x}",
                            self.presented_frames,
                            code_key,
                            descriptor.binding,
                            descriptor.cbuf_index,
                            descriptor.cbuf_offset,
                            descriptor.flags
                        );
                    }
                    // In place when guest memory can be imported: the GPU
                    // reads and writes it directly, with no copies either
                    // way (earlier in-place writes are already ordered on
                    // the GPU).
                    let in_place = match core.memory.host_span(guest, length as usize) {
                        Some(pointer) => self
                            .gpu
                            .as_mut()
                            .unwrap()
                            .renderer
                            .import_host(pointer, length)?,
                        None => None,
                    };
                    if let Some((buffer, offset)) = in_place {
                        if probing {
                            eprintln!("probe   in place");
                        }
                        self.resolve_copies(core, Some(guest..guest + length))?;
                        storage_in_place.insert(descriptor.binding, (buffer, offset, length));
                        let written = &mut self.gpu.as_mut().unwrap().in_place_writes;
                        if descriptor.flags & 1 != 0 && !written.contains(&(guest..guest + length))
                        {
                            written.push(guest..guest + length);
                            self.gpu.as_mut().unwrap().gpu_writes += 1;
                        }
                        continue;
                    }
                    // Otherwise the pool holding it stays on the GPU between
                    // dispatches (see `ResidentPool`); outside any pool the
                    // bytes are copied in and out. Copied results still
                    // pending for the range land first, so the pool's copy
                    // takes them (a counter an earlier pass wrote).
                    self.resolve_copies(core, Some(guest..guest + length))?;
                    match self.resident_pool_binding(core, guest, length)? {
                        Some((buffer, offset)) => {
                            if probing {
                                eprintln!("probe   resident at {offset:#x}");
                            }
                            storage_in_place.insert(descriptor.binding, (buffer, offset, length));
                            if descriptor.flags & 1 != 0 {
                                let backend = self.gpu.as_mut().unwrap();
                                if let Some(pool) = backend.resident.get_mut(&(guest - offset)) {
                                    pool.forget_reports(guest..guest + length);
                                    add_range(&mut pool.gpu_dirty, guest..guest + length);
                                    add_range(
                                        &mut backend.dirty_index.get_mut().1,
                                        guest..guest + length,
                                    );
                                    backend.gpu_writes += 1;
                                }
                            }
                        }
                        None => {
                            if probing {
                                eprintln!("probe   copied");
                            }
                            self.resolve_storage(core, Some(guest..guest + length))?;
                            storage.insert(descriptor.binding, self.gpu_bytes(core, base, length)?);
                            if descriptor.flags & 1 != 0 {
                                written_back.push((descriptor.binding, base));
                            }
                        }
                    }
                }
                // Texel buffers (buffer textures) bind like textures.
                kind @ (DescriptorKind::Texture | DescriptorKind::TextureBuffer) => {
                    let slot = slot(descriptor, kind).ok_or_else(|| unplaced(self, descriptor))?;
                    let &handle = self
                        .render
                        .bound_textures
                        .handle(5, u64::from(slot))
                        .ok_or_else(|| {
                            format!("texture 5/{slot} is not bound: {}", layout(self))
                        })?;
                    c0[entry..entry + 8].copy_from_slice(&handle.to_le_bytes());
                    if self.is_default_null_texture(handle) {
                        textures.insert(
                            descriptor.binding,
                            (TextureSource::Null, Sampler::default()),
                        );
                        continue;
                    }
                    let texture = self.handle_texture(handle)?;
                    let started = std::time::Instant::now();
                    let (source, _) = self.resolve_sampled_texture(core, texture)?;
                    let source = self.through_view(source, handle);
                    if super::debug_var_os("ECHORA_GPU_FLOW").is_some()
                        && let Some(swizzle) = self.view_swizzle(self.handle_view(handle), texture)
                    {
                        self.gpu_note(format!("flow view swizzle {swizzle:?} on {texture:x}"));
                    }
                    self.gpu.as_mut().unwrap().stat(
                        "stat: dispatch texture microseconds",
                        started.elapsed().as_micros() as u64,
                    );
                    let sampler = self.binding_sampler(handle, texture, &source);
                    textures.insert(descriptor.binding, (source, sampler));
                }
                // Images a compute program writes become render targets, so
                // later draws sample what it wrote.
                DescriptorKind::Image => {
                    let slot = slot(descriptor, DescriptorKind::Image)
                        .ok_or_else(|| unplaced(self, descriptor))?;
                    let handle = self
                        .render
                        .state
                        .get(bind_key("BindImage", Some(5), slot as u64))
                        .ok_or_else(|| format!("image 5/{slot} is not bound: {}", layout(self)))?
                        .x[3];
                    c0[entry..entry + 8].copy_from_slice(&handle.to_le_bytes());
                    let texture = self.handle_texture(handle)?;
                    let (target, format) = self.prepare_compute_image(texture)?;
                    let view = self.handle_view(handle);
                    let level = if super::mip_targets() {
                        Self::view_range(view, "Levels").map_or(0, |(base, _)| base)
                    } else {
                        0
                    };
                    if self.depth_traced(texture) {
                        eprintln!(
                            "depth trace present {} dispatch writes {texture:x} (binding {})",
                            self.presented_frames, descriptor.binding
                        );
                    }
                    let (base_layer, layer_count) =
                        Self::view_range(view, "Layers").unwrap_or((0, 0));
                    images.insert(
                        descriptor.binding,
                        StorageImage {
                            target,
                            level,
                            base_layer,
                            layer_count,
                        },
                    );
                    if let Some(view) = Self::view_format(view)
                        .filter(|view| echora_gpu::renderer::uint_alias(format) == Some(*view))
                    {
                        image_formats.insert(descriptor.binding, view);
                    }
                }
                DescriptorKind::UniformBuffer if descriptor.index >= 3 => {
                    let slot = descriptor.index - 3;
                    let bind = self
                        .render
                        .bound_uniforms
                        .get(5, u64::from(slot))
                        .ok_or_else(|| format!("uniform buffer 5/{slot} is not bound"))?;
                    let used = u64::from(stage.cbuf_used_sizes[descriptor.index as usize]);
                    let size = bind.x[4].min(used.max(16)).min(64 << 10);
                    let address = bind.x[3];
                    let guest = self.gpu_to_guest(address, size)?;
                    self.resolve_storage(core, Some(guest..guest + size))?;
                    uniforms.insert(descriptor.binding, self.gpu_bytes(core, address, size)?);
                }
                DescriptorKind::UniformBuffer if descriptor.index == 0 => {}
                DescriptorKind::UniformBuffer if descriptor.index == 1 => {
                    // Only the constants themselves: reads past them return
                    // zeros (robust buffer access).
                    let mut bytes = constants.clone().unwrap_or_default();
                    bytes.resize(bytes.len().max(16).next_multiple_of(16), 0);
                    uniforms.insert(descriptor.binding, bytes);
                }
                DescriptorKind::UniformBuffer => {
                    let used = stage.cbuf_used_sizes[descriptor.index as usize].max(16);
                    self.gpu.as_mut().unwrap().note(format!(
                        "driver constant buffer {} read as zeros",
                        descriptor.index
                    ));
                    uniforms.insert(descriptor.binding, vec![0; used as usize]);
                }
                _ => return Err(unplaced(self, descriptor)),
            }
        }
        self.initialize_new_targets(core);
        // c0 itself, once every handle in it is known.
        let mut grid_uniform = None;
        for descriptor in &stage.descriptors {
            if descriptor.kind() == DescriptorKind::UniformBuffer && descriptor.index == 0 {
                grid_uniform = Some(descriptor.binding);
                let used = (stage.cbuf_used_sizes[0] as usize).max(16);
                let mut bytes = c0.clone();
                self.graphics_addons
                    .apply_compute_constants(code_key, &mut bytes);
                bytes.resize(used.max(bytes.len()), 0);
                uniforms.insert(descriptor.binding, bytes);
            }
        }
        if super::debug_var_os("ECHORA_GPU_FLOW").is_some() {
            let line = format!(
                "flow dispatch {:016x} reads {} writes {} storage {} flags {:?}",
                code_key,
                self.describe_sources(textures.values().map(|(source, _)| source)),
                self.describe_targets(images.values().map(|image| image.target)),
                storage.len(),
                stage
                    .descriptors
                    .iter()
                    .filter(|descriptor| descriptor.kind() == DescriptorKind::StorageBuffer)
                    .map(|descriptor| descriptor.flags)
                    .collect::<Vec<_>>()
            );
            self.sequence_note(&line);
            self.gpu.as_mut().unwrap().note(line);
            // The uniform words the program sees (its histogram range, say).
            let mut bindings: Vec<_> = uniforms.iter().collect();
            bindings.sort_by_key(|(binding, _)| **binding);
            for (binding, bytes) in bindings {
                let words: Vec<String> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(48)
                    .map(|word| {
                        let bits = u32::from_le_bytes(*word);
                        format!("{bits:x}/{}", f32::from_bits(bits))
                    })
                    .collect();
                let line = format!(
                    "flow dispatch {:016x} uniform {binding} [{}]",
                    code_key,
                    words.join(" ")
                );
                self.sequence_note(&line);
            }
        }
        let image_keys: Vec<u64> = images.values().map(|image| image.target).collect();
        // ECHORA_DISPATCH_SOURCE_LOG=<program key hex>[,...] (debugging):
        // each dispatch of those programs logs the textures it reads, with
        // the program and present that last wrote each, and its images.
        if let Ok(wanted) = super::debug_var("ECHORA_DISPATCH_SOURCE_LOG") {
            if wanted
                .split(',')
                .any(|item| item.trim() == format!("{:016x}", code_key))
            {
                let mut bound: Vec<_> = textures.iter().collect();
                bound.sort_by_key(|(binding, _)| **binding);
                let reads: Vec<String> =
                    bound
                        .iter()
                        .map(|(binding, (source, _))| {
                            let writer = match source {
                            TextureSource::Target(target)
                            | TextureSource::TargetView { key: target, .. } => self
                                .target_writers
                                .get(target)
                                .map_or("never written".to_string(), |(program, present, storage)| {
                                    format!("written by {program:016x} at {present} to {storage:x}")
                                }),
                            _ => "upload".to_string(),
                        };
                            format!(
                                "{binding}={} ({writer})",
                                self.describe_sources(std::iter::once(source))
                            )
                        })
                        .collect();
                eprintln!(
                    "dispatch sources present {} {:016x}: reads {} writes {}",
                    self.presented_frames,
                    code_key,
                    reads.join(", "),
                    self.describe_targets(image_keys.iter().copied())
                );
            }
            for target in &image_keys {
                let storage = self.texture_storage(*target).unwrap_or(0);
                self.target_writers
                    .insert(*target, (code_key, self.presented_frames, storage));
            }
        }
        let images_written = image_keys.clone();
        let volume_mean = |backend: &mut Backend, key: u64| -> Option<f64> {
            let is_volume = backend
                .renderer
                .existing_target(key)
                .is_some_and(|target| matches!(target.shape, ImageShape::D3 { .. }));
            let texels = backend
                .renderer
                .read_target(key)
                .ok()
                .filter(|_| is_volume)?;
            Some(
                texels.iter().map(|texel| f64::from(texel[0])).sum::<f64>()
                    / texels.len().max(1) as f64,
            )
        };
        let before: Vec<Option<f64>> = if super::debug_var_os("ECHORA_GPU_FLOW").is_some() {
            let backend = self.gpu.as_mut().unwrap();
            image_keys
                .iter()
                .map(|key| volume_mean(backend, *key))
                .collect()
        } else {
            Vec::new()
        };
        let uniform_summary: Vec<(u32, Vec<f32>)> = uniforms
            .iter()
            .map(|(binding, bytes)| {
                let floats = bytes.as_chunks::<4>().0.iter().take(8);
                (
                    *binding,
                    floats.map(|word| f32::from_le_bytes(*word)).collect(),
                )
            })
            .collect();
        // ECHORA_DISPATCH_UNIFORM_DUMP=<program key hex>[,...] with
        // ECHORA_DUMP_DIR (debugging): each dispatch of those programs
        // writes its uniform buffers as uniforms-<key>-<present>-<n>.bin
        // (n counting dispatches within the present), with
        // ECHORA_DUMP_DISPATCH_FROM as the first present.
        if let (Ok(wanted), Some(directory)) = (
            super::debug_var("ECHORA_DISPATCH_UNIFORM_DUMP"),
            super::debug_var_os("ECHORA_DUMP_DIR"),
        ) && wanted
            .split(',')
            .any(|item| item.trim() == format!("{:016x}", code_key))
            && super::debug_var("ECHORA_DUMP_DISPATCH_FROM")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .is_none_or(|from| self.presented_frames >= from)
        {
            let directory = std::path::Path::new(&directory);
            let _ = std::fs::create_dir_all(directory);
            let mut index = 0;
            while directory
                .join(format!(
                    "uniforms-{:016x}-{}-{index}-0.bin",
                    code_key, self.presented_frames
                ))
                .exists()
            {
                index += 1;
            }
            for (binding, bytes) in &uniforms {
                let _ = std::fs::write(
                    directory.join(format!(
                        "uniforms-{:016x}-{}-{index}-{binding}.bin",
                        code_key, self.presented_frames
                    )),
                    bytes,
                );
            }
            // An empty marker so the index above finds this dispatch.
            let _ = std::fs::write(
                directory.join(format!(
                    "uniforms-{:016x}-{}-{index}-0.bin",
                    code_key, self.presented_frames
                )),
                uniforms.get(&0).map_or(&[][..], |bytes| &bytes[..]),
            );
        }
        // DispatchComputeIndirect(cmd, NVNbufferAddress): the GPU reads the
        // three group counts at the address when the dispatch runs, from
        // the pool's GPU copy (an earlier pass's writes, a counter its
        // atomics advanced, are there in order).
        let mut argument_read = None;
        let indirect = if command.name.ends_with("DispatchComputeIndirect") {
            let guest = self.gpu_to_guest(command.x[1], 12)?;
            Some(
                self.indirect_arguments(core, guest, 12, |span| argument_read = Some(span))?
                    .ok_or("indirect dispatch arguments are in no memory pool")?,
            )
        } else {
            None
        };
        self.graphics_addons.apply_compute_textures(
            code_key,
            &stage,
            &mut self.gpu.as_mut().unwrap().renderer,
            &mut textures,
        )?;
        let sampled_textures: Vec<_> = stage
            .descriptors
            .iter()
            .filter_map(|descriptor| {
                let (source, _) = textures.get(&descriptor.binding)?;
                let format = self.gpu.as_ref()?.renderer.source_format(source)?;
                typed_sampled_texture(
                    descriptor,
                    echora_gpu::renderer::sampled_texture_type(format),
                )
            })
            .collect();
        let mut storage_images = Vec::new();
        if !images.is_empty() {
            let renderer = &self.gpu.as_ref().unwrap().renderer;
            for constant in &stage.spec_constants {
                let echora_shader_abi::SpecMeaning::IntegerFormat(binding) = constant.meaning
                else {
                    continue;
                };
                let Some(image) = images.get(&binding) else {
                    continue;
                };
                let descriptor = stage
                    .descriptors
                    .iter()
                    .find(|descriptor| descriptor.binding == binding)
                    .ok_or("image specialization has no descriptor")?;
                let view = renderer.storage_image_binding_format(
                    *image,
                    descriptor.flags,
                    image_formats.get(&binding).copied(),
                )?;
                storage_images.push(shader::BoundStorageImage {
                    bank: descriptor.cbuf_index,
                    offset: descriptor.cbuf_offset,
                    view: descriptor.texture_type,
                    sample_type: echora_gpu::renderer::sampled_texture_type(view),
                });
            }
        }
        if !sampled_textures.is_empty() || !storage_images.is_empty() {
            let (typed, _) = self.translate_stage(
                core,
                address,
                [0; 3],
                None,
                [0; 32],
                compute,
                None,
                constants.as_deref(),
                &sampled_textures,
                &storage_images,
            )?;
            if !same_typed_descriptor_layout(&typed.descriptors, &stage.descriptors) {
                return Err("numeric image types changed the compute descriptor layout".into());
            }
            stage = typed;
        }
        // Resolve the remaining specializations for this exact translation.
        // An IntegerFormat constant is 1 for an integer image or texture.
        let backend = self.gpu.as_mut().unwrap();
        let mut specialization = Vec::new();
        for constant in &stage.spec_constants {
            let binding = match constant.meaning {
                echora_shader_abi::SpecMeaning::IntegerFormat(binding) => binding,
                // The renderer gives every program the pool's capacity.
                echora_shader_abi::SpecMeaning::TexturePoolCapacity => continue,
                // ECHORA_LOOP_TRACE: the program's counter buffer, 64 KiB.
                meaning @ (echora_shader_abi::SpecMeaning::LoopTraceLow
                | echora_shader_abi::SpecMeaning::LoopTraceHigh) => {
                    let address = match backend.loop_traces.get(&code_key) {
                        Some(&(_, address, _)) => address,
                        None => {
                            let (index, address) = backend.renderer.debug_buffer(64 << 10)?;
                            backend
                                .renderer
                                .mark_loop_trace(index, format!("dispatch {:016x}", code_key));
                            backend.loop_traces.insert(code_key, (index, address, 0));
                            address
                        }
                    };
                    let half = if meaning == echora_shader_abi::SpecMeaning::LoopTraceLow {
                        address as u32
                    } else {
                        (address >> 32) as u32
                    };
                    specialization.push((constant.id, half));
                    continue;
                }
                other => return Err(format!("compute spec constant {other:?}")),
            };
            let format = match images.get(&binding) {
                Some(image) => image_formats.get(&binding).copied().or_else(|| {
                    backend
                        .renderer
                        .existing_target(image.target)
                        .map(|target| target.format)
                }),
                None => textures
                    .get(&binding)
                    .and_then(|(source, _)| backend.renderer.source_format(source)),
            };
            let integer = format.is_some_and(echora_gpu::renderer::integer_format);
            specialization.push((constant.id, u32::from(integer)));
        }
        if specialization.len() > 32 {
            return Err(format!("{} spec constants", specialization.len()));
        }
        let specialization_bits = specialization
            .iter()
            .enumerate()
            .fold(0u64, |bits, (index, (_, value))| {
                bits | u64::from(*value != 0) << index
            });
        let program_key = (Arc::as_ptr(&stage) as usize, specialization_bits);
        if !backend.compute_programs.contains_key(&program_key) {
            // ECHORA_SHADER_STATS (debugging): which program compiles next,
            // for the driver's statistics (RADV_DEBUG=shaderstats) that follow.
            if super::debug_var_os("ECHORA_SHADER_STATS").is_some() {
                eprintln!("shader stats: dispatch {:016x}", code_key);
            }
            let program = backend
                .renderer
                .create_program_specialized(vec![stage.clone()], &[specialization])?;
            backend.compute_programs.insert(program_key, program);
        }
        // Every 60 presents, a traced program's loops that ran: for loop k,
        // total iterations, the most one invocation made, invocations the
        // budget stopped, and the header's guest offset.
        if let Some(&(index, address, reported)) = backend.loop_traces.get(&code_key)
            && self.presented_frames >= reported + 60
        {
            let words: Vec<u32> = backend
                .renderer
                .read_debug_buffer(index)?
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            for (loop_index, entry) in words.chunks_exact(4).enumerate() {
                if entry[0] != 0 {
                    eprintln!(
                        "loop trace present {} program {:016x} loop {loop_index} at {:#x}: {} iterations, at most {} per invocation, {} stopped by the budget",
                        self.presented_frames,
                        code_key,
                        entry[3].wrapping_sub(1),
                        entry[0],
                        entry[1],
                        entry[2]
                    );
                }
            }
            backend
                .loop_traces
                .insert(code_key, (index, address, self.presented_frames));
        }
        // The GPU page table, for programs that read global memory through
        // it.
        let page_table = if self.gpu.as_ref().unwrap().compute_programs[&program_key]
            .stages
            .iter()
            .any(|stage| stage.push_fields & echora_shader_abi::PUSH_PAGE_TABLE != 0)
        {
            self.page_table(core)?
        } else {
            Default::default()
        };
        // Only a program that stores through the table makes later CPU
        // reads wait (one that only reads it, the translator says, does not).
        let writes_page_table = page_table.address != 0
            && self.gpu.as_ref().unwrap().compute_programs[&program_key]
                .stages
                .iter()
                .any(|stage| stage.may_write_page_table());
        let pool = if stage.texture_pool_bindings != 0 {
            let additional = self.shader_pool_handles(
                core,
                &stage,
                |_, bank, offset| {
                    let binding = uniform_binding(&stage, u32::from(bank))?;
                    shader_word(uniforms.get(&binding)?, offset)
                },
                |address, length| {
                    c0[storage_base as usize..texture_base as usize]
                        .chunks_exact(16)
                        .any(|entry| {
                            let base = u64::from_le_bytes(entry[..8].try_into().unwrap());
                            let size = u32::from_le_bytes(entry[8..12].try_into().unwrap());
                            storage_contains(base, u64::from(size), address, length)
                        })
                },
            );
            self.pool_entries(core, 5, &additional)?
        } else {
            Default::default()
        };
        // ECHORA_DUMP_DISPATCH=<program key>[,...] (debugging): the first
        // dispatch of each listed program, for the workgroup simulator
        // (`dump_dispatch`).
        if let Some(keys) = super::debug_var_os("ECHORA_DUMP_DISPATCH") {
            let wanted = keys
                .to_string_lossy()
                .split(',')
                .any(|item| u64::from_str_radix(item.trim(), 16) == Ok(code_key));
            // ECHORA_DUMP_DISPATCH_FROM=N: from present N on (a temporal
            // pass's live frame, not its first run).
            let from = super::debug_var("ECHORA_DUMP_DISPATCH_FROM")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(0);
            if wanted && self.presented_frames >= from && self.dumped_dispatches.insert(code_key) {
                let groups = [command.x[1], command.x[2], command.x[3]].map(|count| count as u32);
                if let Err(error) = self.dump_dispatch(
                    core,
                    code_key,
                    &stage,
                    groups,
                    &uniforms,
                    &storage_ranges,
                    page_table,
                ) {
                    eprintln!("dispatch dump {:016x}: {error}", code_key);
                    self.gpu_note(format!("dispatch dump {:016x}: {error}", code_key));
                }
                let read: Vec<(u32, TextureSource)> =
                    textures
                        .iter()
                        .map(|(binding, (source, _))| (*binding, source.clone()))
                        .chain(images.iter().map(|(binding, image)| {
                            (*binding, TextureSource::Target(image.target))
                        }))
                        .collect();
                eprintln!(
                    "dispatch dump {:016x}: {} textures and images to read",
                    code_key,
                    read.len()
                );
                if let Err(error) = self.dump_images(code_key, &read) {
                    eprintln!("dispatch dump {:016x} images: {error}", code_key);
                    self.gpu_note(format!("dispatch dump {:016x} images: {error}", code_key));
                }
            }
            // ECHORA_DUMP_ONLY: listed programs are dumped, never run.
            if wanted && super::debug_var_os("ECHORA_DUMP_ONLY").is_some() {
                return Ok(());
            }
        }
        let groups = [command.x[1], command.x[2], command.x[3]].map(|count| count as u32);
        let reduction = if writes_page_table
            && indirect.is_none()
            && stage.texture_pool_bindings == 0
            && stage.descriptors.iter().all(|d| {
                matches!(
                    d.kind(),
                    DescriptorKind::Texture | DescriptorKind::UniformBuffer
                )
            })
            && let Some(plan) = self
                .gpu
                .as_ref()
                .unwrap()
                .reductions
                .get(&(Arc::as_ptr(&stage) as usize))
            && !super::debug_var("ECHORA_LOCAL_REDUCTIONS").is_ok_and(|v| v == "0")
            && let Some(range) = plan.range(|bank, offset| {
                let binding = uniform_binding(&stage, u32::from(bank))?;
                shader_word(uniforms.get(&binding)?, usize::from(offset))
            })
            && let Ok(guest) = self.gpu_to_guest(range.start, range.end - range.start)
            && let Some(shared) =
                self.shared_table_range(range.start, guest, range.end - range.start)
        {
            Some((range, shared))
        } else {
            None
        };
        let bounded = if let Some((_, shared)) = &reduction {
            Some(vec![*shared].into())
        } else if writes_page_table {
            self.compute_shared_writes(
                &stage,
                indirect.is_none().then_some(groups),
                |bank, offset| {
                    let binding = uniform_binding(&stage, u32::from(bank))?;
                    dispatch_word(
                        uniforms.get(&binding)?,
                        offset,
                        indirect.is_some() && grid_uniform == Some(binding),
                    )
                },
            )
        } else {
            None
        };
        let backend = self.gpu.as_mut().unwrap();
        let mut dispatch = echora_gpu::compute::Dispatch {
            program: &backend.compute_programs[&program_key],
            groups,
            uniforms,
            storage,
            storage_in_place,
            textures,
            images,
            image_formats,
            indirect,
            page_table,
            pool,
        };
        let started = std::time::Instant::now();
        let lengths: HashMap<u32, u64> = dispatch
            .storage
            .iter()
            .map(|(binding, bytes)| (*binding, bytes.len() as u64))
            .collect();
        if echora_gpu::renderer::Renderer::labelling() {
            let label = format!(
                "present {} dispatch {:016x} groups {} reads [{}] writes {:x?}",
                self.presented_frames,
                code_key,
                match dispatch.indirect {
                    Some(_) => format!("indirect at {:#x}", command.x[1]),
                    None => format!("{:?}", dispatch.groups),
                },
                label_sources(dispatch.textures.values().map(|(source, _)| source)),
                dispatch.images.values().collect::<Vec<_>>()
            );
            backend.renderer.label(label);
        }
        backend
            .renderer
            .next_dispatch_timing(self.presented_frames, code_key);
        let tokens: HashMap<u32, u64> = if let Some((range, shared)) = reduction
            && !super::debug_var("ECHORA_LOCAL_REDUCTIONS").is_ok_and(|v| v == "bounds")
            && backend.renderer.dispatch_local_reduction(
                &mut dispatch,
                range,
                shared.file,
                shared.start,
            )? {
            backend.stat("stat: local reductions", 1);
            HashMap::default()
        } else {
            backend
                .renderer
                .dispatch_deferred_with_grid_uniform(&dispatch, grid_uniform)?
                .into_iter()
                .collect()
        };
        if let Some(span) = argument_read {
            backend.queue_reads.record(
                backend.renderer.completed_serial(),
                backend.renderer.recorded_serial(),
                &[span],
            );
        }
        if writes_page_table {
            let serial = backend.renderer.recorded_serial();
            let uniform_writes = bounded
                .as_ref()
                .is_some_and(|writes| !writes.virtual_ranges.is_empty());
            backend.record_page_table_write(serial, bounded);
            if uniform_writes {
                backend.stat("stat: bounded uniform writes", 1);
                // Start an existing batch before a later draw needs its
                // results on the CPU. The draw still waits for its writer.
                backend.renderer.submit_for_cpu_dependency()?;
            }
        }
        backend.stat(
            "stat: dispatch renderer microseconds",
            started.elapsed().as_micros() as u64,
        );
        if super::debug_var_os("ECHORA_TARGET_TRACE").is_some()
            || super::debug_var_os("ECHORA_MEMORY_TRACE").is_some()
        {
            let label = format!("dispatch {:016x}", code_key);
            self.trace_targets(&images_written, &[], &label)?;
            if let Err(error) = self.trace_memory(core, &label) {
                eprintln!("memory trace: {error}");
            }
        }
        let backend = self.gpu.as_mut().unwrap();
        if super::debug_var_os("ECHORA_GPU_FLOW").is_some() {
            // Volumes a dispatch wrote, as their first slice reads back.
            for (key, before) in image_keys.into_iter().zip(before) {
                if let Some(after) = volume_mean(backend, key) {
                    eprintln!(
                        "dispatch wrote volume {key:x}: slice 0 mean red {before:?} -> {after:.4}, uniforms {uniform_summary:?}"
                    );
                }
            }
        }
        for (binding, base) in written_back {
            let (Some(token), Some(length)) = (tokens.get(&binding), lengths.get(&binding)) else {
                continue;
            };
            let guest = self.gpu_to_guest(base, *length)?;
            self.gpu.as_mut().unwrap().gpu_writes += 1;
            self.gpu.as_mut().unwrap().pending_storage.push((
                *token,
                guest..guest + length,
                binding,
                code_key,
                base,
            ));
        }
        Ok(())
    }

    /// The current GPU write generation (`gpu_writes`).
    fn gpu_writes_now(&self) -> u64 {
        self.gpu.as_ref().map_or(0, |backend| backend.gpu_writes)
    }

    /// A memoized binding of `handle`, unless GPU writes recorded since it
    /// was last checked lie under its texture (it resolves anew then).
    fn memoized_binding(
        &mut self,
        handle: u64,
    ) -> Option<(TextureSource, Sampler, shader::SampleType)> {
        self.with_memoized_binding(handle, |entry| {
            (entry.source.clone(), entry.sampler, entry.sample_type)
        })
    }

    fn remember_binding(
        &mut self,
        handle: u64,
        texture: u64,
        source: TextureSource,
        sampler: Sampler,
        backing: Option<TextureBacking>,
    ) -> (shader::SampleType, bool) {
        let sample_type = self
            .gpu
            .as_ref()
            .unwrap()
            .renderer
            .source_format(&source)
            .map_or(
                shader::SampleType::Float,
                echora_gpu::renderer::sampled_texture_type,
            );
        // Coherent CPU-uncached uploads must be checked at each use,
        // not just once per present. In particular, a bindless list
        // containing one cannot be retained across draws.
        if matches!(source, TextureSource::Upload { .. }) && self.texture_cpu_uncached(texture) {
            self.binding_memo.1.remove(&handle);
            return (sample_type, false);
        }
        self.binding_memo.1.insert(
            handle,
            super::ResolvedBinding {
                source,
                sampler,
                sample_type,
                backing,
                gpu_writes: self.gpu_writes_now(),
                present: self.presented_frames,
                texture,
            },
        );
        (sample_type, true)
    }

    fn texture_cpu_uncached(&self, texture: u64) -> bool {
        self.objects
            .get(&texture)
            .and_then(|object| object.builder.get("Storage"))
            .and_then(|storage| self.objects.get(&storage.x[0]))
            .and_then(|pool| pool.builder.get("Flags"))
            .is_some_and(|flags| flags.x[0] & 6 == 2)
    }

    fn with_memoized_binding<T>(
        &mut self,
        handle: u64,
        read: impl FnOnce(&super::ResolvedBinding) -> T,
    ) -> Option<T> {
        let now = self.gpu_writes_now();
        let frame = self.presented_frames;
        let entry = self.binding_memo.1.get(&handle)?;
        // The common case: checked at this present and GPU-write generation.
        if entry.present == frame && entry.gpu_writes == now {
            return Some(read(entry));
        }
        // A target binding holds across presents while its stamp is current.
        // Uploads are rechecked against guest memory once per present.
        if entry.present != frame
            && !matches!(
                entry.source,
                TextureSource::Target(_) | TextureSource::TargetView { .. }
            )
        {
            return None;
        }
        if entry.gpu_writes != now
            && entry.backing.as_ref().is_some_and(|backing| {
                backing
                    .pieces()
                    .iter()
                    .any(|(_, range)| self.gpu_writes_pending(range))
            })
        {
            return None;
        }
        let entry = self.binding_memo.1.get_mut(&handle)?;
        entry.gpu_writes = now;
        entry.present = frame;
        Some(read(entry))
    }

    /// Drop the memoized bindings that targets made, remade or moved since
    /// (the renderer's keys) and textures moved or finalized
    /// (`binding_evictions`) may change: those sampling such a target, of
    /// such a texture, or over its storage (another object's binding there
    /// may now resolve to a render target). The other bindings stay.
    fn evict_bindings(&mut self) {
        let targets = self
            .gpu
            .as_ref()
            .map(|backend| backend.renderer.changed_targets())
            .unwrap_or_default();
        if targets.is_empty() && self.binding_evictions.is_empty() {
            return;
        }
        let mut scratch = std::mem::take(&mut self.binding_eviction_scratch);
        let BindingEvictionScratch { keys, bases } = &mut scratch;
        for &key in targets {
            if keys.insert(key) {
                if let Some(base) = self.texture_storage(key) {
                    bases.push(base);
                }
                self.binding_target_alias_bases(key, bases);
            }
        }
        for &(texture, storages) in &self.binding_evictions {
            if keys.insert(texture) {
                self.binding_target_alias_bases(texture, bases);
            }
            bases.extend(storages.into_iter().filter(|base| *base != 0));
        }
        self.binding_evictions.clear();
        if let Some(backend) = self.gpu.as_mut() {
            if backend
                .target_index
                .stamp
                .is_some_and(|stamp| stamp != backend.renderer.target_changes)
            {
                backend
                    .target_index
                    .changed
                    .extend(backend.renderer.changed_targets().iter().copied());
            }
            backend.renderer.clear_changed_targets();
        }
        bases.sort_unstable();
        bases.dedup();
        let stale = |entry: &super::ResolvedBinding| {
            let source_key = match &entry.source {
                TextureSource::Target(key) | TextureSource::TargetView { key, .. } => Some(key),
                _ => None,
            };
            source_key.is_some_and(|key| keys.contains(&key))
                || keys.contains(&entry.texture)
                || entry.backing.as_ref().is_some_and(|backing| {
                    backing.pieces().iter().any(|(_, range)| {
                        let first = bases.partition_point(|base| *base < range.start);
                        bases.get(first).is_some_and(|base| *base < range.end)
                    })
                })
        };
        self.evict_memoized_bindings(stale);
        keys.clear();
        bases.clear();
        self.binding_eviction_scratch = scratch;
    }

    /// A sampled texture can name a render target's mip rather than its
    /// base address. Include both the last indexed locations and current
    /// ones when a target is created, resized, moved or reinitialized.
    fn binding_target_alias_bases(&self, key: u64, bases: &mut Vec<u64>) {
        let Some(backend) = self.gpu.as_ref() else {
            return;
        };
        if let Some((base, levels)) = backend.target_index.by_target.get(&key) {
            bases.push(*base);
            bases.extend(levels);
        }
        if let Some(target) = backend
            .renderer
            .target_info(key)
            .filter(|target| target.levels > 1)
            && let Some(base) = self.texture_storage(key)
        {
            bases.extend(
                self.target_level_addresses(key, target, base)
                    .map(|(address, _)| address),
            );
        }
    }

    /// Drop the memoized bindings (every queue's) that `stale` selects;
    /// pool entry lists made from them are made again.
    fn evict_memoized_bindings(&mut self, stale: impl Fn(&super::ResolvedBinding) -> bool) {
        let before = self.binding_memo.1.len();
        self.binding_memo.1.retain(|_, entry| !stale(entry));
        let mut evicted = before != self.binding_memo.1.len();
        for (_, memo) in self.queue_memos.values_mut() {
            let before = memo.len();
            memo.retain(|_, entry| !stale(entry));
            evicted |= before != memo.len();
        }
        if evicted {
            self.pool_inputs += 1;
            if let Some(backend) = self.gpu.as_mut() {
                backend.stat("stat: binding memo evictions", 1);
            }
        }
    }

    /// Guest bytes under `ranges` changed under cached textures: the
    /// bindings that can see them (their texture's storage overlaps, or
    /// their storage is unknown) resolve anew; the others stay. (Clearing
    /// every binding instead cost the forest most of its texture binding
    /// time.)
    fn evict_bindings_over(&mut self, ranges: &[std::ops::Range<u64>]) {
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat("stat: binding evictions by texture writes", 1);
        }
        // Pool entry lists are made again even when no memoized binding
        // goes (a list can hold a binding the memo no longer does).
        self.pool_inputs += 1;
        let overlaps = |range: &std::ops::Range<u64>| {
            ranges
                .iter()
                .any(|written| written.start < range.end && range.start < written.end)
        };
        self.evict_memoized_bindings(|entry| {
            entry
                .backing
                .as_ref()
                .is_none_or(|backing| backing.pieces().iter().any(|(_, range)| overlaps(range)))
        });
    }

    /// Texture object `texture`'s contents changed (WriteTexels, a copy
    /// into it): its bindings, those sampling it as a render target, and
    /// those over its storage resolve anew. With its storage unknown,
    /// every binding does.
    fn evict_texture_bindings(&mut self, texture: u64) {
        let Some(backing) = self.texture_object_backing(texture) else {
            self.bump_binding_serial("stat: binding serial by an invalidated texture");
            return;
        };
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat("stat: binding evictions by an invalidated texture", 1);
        }
        // (As `evict_bindings_over`.)
        self.pool_inputs += 1;
        let ranges = backing.pieces();
        self.evict_memoized_bindings(|entry| {
            let source_key = match &entry.source {
                TextureSource::Target(key) | TextureSource::TargetView { key, .. } => Some(*key),
                _ => None,
            };
            entry.texture == texture
                || source_key == Some(texture)
                || entry.backing.as_ref().is_none_or(|backing| {
                    backing.pieces().iter().any(|(_, range)| {
                        ranges.iter().any(|(_, written)| {
                            written.start < range.end && range.start < written.end
                        })
                    })
                })
        });
    }

    /// Whether GPU writes not yet in guest memory overlap `range` (what
    /// `resolve_storage` would bring back there).
    fn gpu_writes_pending(&self, range: &std::ops::Range<u64>) -> bool {
        let Some(backend) = self.gpu.as_ref() else {
            return false;
        };
        let overlaps =
            |written: &std::ops::Range<u64>| written.start < range.end && range.start < written.end;
        if backend.in_place_writes.iter().any(overlaps)
            || backend
                .pending_storage
                .iter()
                .any(|(_, guest, ..)| overlaps(guest))
        {
            return true;
        }
        backend.resident_writes_pending(range)
    }

    /// Submission covering possible page-table writes to a mapped input.
    fn draw_input_write_serial(&self, range: std::ops::Range<u64>) -> Option<u64> {
        let backend = self.gpu.as_ref()?;
        // Every write recorded so far has finished (the common case between
        // a frame's compute passes): nothing to wait for, without walking
        // the shared spans and their recorded writes.
        let completed = backend.renderer.completed_serial();
        if !backend.page_table_writes || backend.page_table_write_serial <= completed {
            return None;
        }
        let mut index = self.shared_guest_index()?;
        let revision = backend.write_revision;
        // Mix page and subpage bits because uniform starts are often aligned.
        let slot = ((range.start >> 4) ^ (range.start >> 11) ^ (range.start >> 18)) as usize
            % index.input_writes.len();
        if let Some(known) = &index.input_writes[slot]
            && known.revision == revision
            && known.completed == completed
            && known.guest == range
        {
            backend
                .input_write_hits
                .set(backend.input_write_hits.get() + 1);
            return known.serial;
        }
        let serial = index
            .overlapping(range.clone())
            .map(|span| backend.shared_write_serial(span))
            .max();
        index.input_writes[slot] = Some(InputWrite {
            guest: range,
            revision,
            completed,
            serial,
        });
        serial
    }

    fn queue_read_serial(&self, range: std::ops::Range<u64>) -> Option<u64> {
        self.queue_access_serial(&self.gpu.as_ref()?.queue_reads, Some(&range))
    }

    fn queue_access_serial(
        &self,
        accesses: &QueueAccesses,
        range: Option<&std::ops::Range<u64>>,
    ) -> Option<u64> {
        let completed = self.gpu.as_ref()?.renderer.completed_serial();
        let latest = accesses.latest(completed)?;
        let Some(range) = range else {
            return Some(latest);
        };
        if range.is_empty() {
            return None;
        }
        self.shared_guest_index()?
            .overlapping(range.clone())
            .filter_map(|span| accesses.last_access(completed, span))
            .max()
    }

    /// A queued CPU-side store must follow earlier in-place reads. No
    /// renderer wait is needed for a different file or disjoint range.
    pub(super) fn wait_for_queue_reads(
        &mut self,
        wait_stat: &'static str,
        range: std::ops::Range<u64>,
    ) -> Result<(), String> {
        if let Some(serial) = self.queue_read_serial(range) {
            let backend = self.gpu.as_mut().unwrap();
            let now = std::time::Instant::now();
            backend.renderer.wait_for(serial)?;
            backend.stat(wait_stat, 1);
            backend.stat("stat: CPU writes waiting for queued reads", 1);
            backend.stat(
                "stat: CPU writes waiting for queued reads us",
                now.elapsed().as_micros() as u64,
            );
        }
        Ok(())
    }

    /// Select a uniform source for replay preflight and draw submission.
    /// Leave pending writes in GPU order. When the shared import is not
    /// suitable, wait for the producer before reading the bytes on the CPU.
    fn draw_uniform_source(
        &mut self,
        stage: &Arc<Translated>,
        bank: u32,
        range: std::ops::Range<u64>,
        address: u64,
        bound: u64,
    ) -> Result<UniformSource, String> {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let mode = *MODE.get_or_init(|| {
            match super::debug_var_os("ECHORA_UNIFORMS_IN_PLACE")
                .as_deref()
                .and_then(std::ffi::OsStr::to_str)
            {
                Some("0") => 0,
                Some("all") => 2,
                Some("pending") => 3,
                _ => 1,
            }
        });
        let serial = self.draw_input_write_serial(range.clone());
        let Some(backend) = self.gpu.as_ref() else {
            return Ok(UniformSource::Copy(serial));
        };
        let pending = serial.is_some_and(|serial| {
            if mode == 1 {
                backend.has_pending_bounded_write(serial)
            } else {
                serial > backend.renderer.completed_serial()
            }
        });
        if mode == 0 || (mode != 2 && !pending) || self.gpu_writes_pending(&range) {
            return Ok(UniformSource::Copy(serial));
        }
        // The descriptor pool is populated on the CPU before the draw.
        // In-place bindings bypass guest_uniforms, so they cannot supply
        // a word that shader_pool_handles still has to read. The ordinary
        // path synchronizes the read and exposes the same bytes to both.
        if stage.texture_pool_bindings != 0
            && backend
                .handle_reads
                .get(&(Arc::as_ptr(stage) as usize))
                .is_some_and(|reads| reads.may_read_bank(bank))
        {
            return Ok(UniformSource::Copy(serial));
        }
        let alignment = backend.renderer.uniform_offset_alignment();
        // The shader may use a single word of its final 16-byte vector.
        // Only the requested bytes establish GPU ownership above. The
        // descriptor and read tracking must cover the whole vector, and
        // any missing tail has to come from a zero-padded ring copy.
        let used = range.end - range.start;
        let length = used.max(16).next_multiple_of(16);
        if length != used
            && (length > bound || self.gpu_to_guest(address, length).ok() != Some(range.start))
        {
            return Ok(UniformSource::Copy(serial));
        }
        let Some(span) = self
            .shared_guest_index()
            .and_then(|index| index.covering_range(range.start, used, length))
        else {
            return Ok(UniformSource::Copy(serial));
        };
        let Some((buffer, offset)) = self
            .gpu
            .as_mut()
            .unwrap()
            .renderer
            .import_file(span.file, span.start, length)?
        else {
            return Ok(UniformSource::Copy(serial));
        };
        if offset.is_multiple_of(alignment) {
            Ok(UniformSource::Shared(buffer, offset, span))
        } else {
            // The import succeeded, but the draw will copy. Check the current
            // backing after the import even if there was no writer beforehand.
            Ok(UniformSource::Copy(self.draw_input_write_serial(range)))
        }
    }

    /// The shared buffer and offset to read a draw's `length` bytes of
    /// guest indices at `guest` (`size` bytes each) from in place: when GPU
    /// work not yet finished may write them (else they are copied, as
    /// before) and they lie in a span the GPU shares, as for uniforms
    /// (`draw_uniform_source`). ECHORA_INDICES_IN_PLACE=0 (debugging): copied
    /// after that work, as before.
    fn indices_in_place(
        &mut self,
        guest: u64,
        length: u64,
        size: u64,
    ) -> Result<Option<(vk::Buffer, u64, SharedRange)>, String> {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| {
            super::debug_var_os("ECHORA_INDICES_IN_PLACE").is_none_or(|value| value != "0")
        });
        let Some(end) = guest.checked_add(length) else {
            return Ok(None);
        };
        let range = guest..end;
        let Some(backend) = self.gpu.as_ref() else {
            return Ok(None);
        };
        if !enabled
            || !self
                .draw_input_write_serial(range.clone())
                .is_some_and(|serial| serial > backend.renderer.completed_serial())
            || self.gpu_writes_pending(&range)
        {
            return Ok(None);
        }
        Ok(self
            .shared_input(guest, length)?
            .filter(|&(_, offset, _)| offset.is_multiple_of(size)))
    }

    fn uniform_write_serial(&mut self, stages: &[Arc<Translated>]) -> Result<u64, String> {
        let mut serial = 0;
        for stage in stages {
            let nvn = u64::from(nvn_stage(stage.stage));
            for descriptor in &stage.descriptors {
                let bank = descriptor.index;
                if descriptor.kind() != DescriptorKind::UniformBuffer || bank < 3 || bank == 24 {
                    continue;
                }
                let Some(bind) = self.render.bound_uniforms.get(nvn, u64::from(bank - 3)) else {
                    continue;
                };
                let used = u64::from(stage.cbuf_used_sizes[bank as usize]);
                let size = bind.x[4].min(used.max(16)).min(64 << 10);
                if size == 0 {
                    continue;
                }
                if let Ok(guest) = self.gpu_to_guest(bind.x[3], size)
                    && let Some(end) = guest.checked_add(size)
                    && let UniformSource::Copy(Some(writes)) =
                        self.draw_uniform_source(stage, bank, guest..end, bind.x[3], bind.x[4])?
                {
                    serial = serial.max(writes);
                }
            }
        }
        Ok(serial)
    }

    /// Let replay release the lock while an input the command will read
    /// is pending. The command resolves its inputs when replay resumes.
    pub(super) fn defer_replay_input_reads(
        &mut self,
        core: &Guest,
        command: &Command,
    ) -> Result<Option<ReplayInputWait>, String> {
        let condition = command.name == "nvnCommandBufferSetRenderEnableConditional";
        let clear = command.name == "nvnCommandBufferClearBuffer";
        let (serial, stat) = if clear {
            let size = command.x[2];
            if size % 4 != 0 || size > 1 << 32 {
                return Ok(None);
            }
            let Ok(to) = self.gpu_to_guest(command.x[1], size) else {
                return Ok(None);
            };
            let Some(serial) = self.queue_read_serial(to..to + size) else {
                return Ok(None);
            };
            if self.shared_clear_range(command.x[1], to, size).is_some() {
                return Ok(None);
            }
            // Leave the clear at the queue head until its last reader retires.
            // Already submitted work without a timeline signal falls back
            // to the synchronous check in execute_command.
            self.gpu
                .as_mut()
                .unwrap()
                .renderer
                .track_submission_wait(serial);
            (serial, "stat: replay deferred buffer clears")
        } else if condition {
            if super::debug_var_os("ECHORA_OCCLUSION_ASSUME_VISIBLE").is_some() {
                return Ok(None);
            }
            let mode = command.x[1] & 0xffff_ffff;
            let Some(guest) = self
                .conditional_comparison_address(mode, command.x[2])
                .ok()
                .flatten()
            else {
                return Ok(None);
            };
            let Some(end) = guest.checked_add(8) else {
                return Ok(None);
            };
            let serial = self.draw_input_write_serial(guest..end).unwrap_or(0);
            if self
                .pending_sample_comparison(command.x[2], guest, serial)?
                .is_some()
            {
                return Ok(None);
            }
            (serial, "stat: replay deferred conditional counter reads")
        } else {
            if empty_draw(command)
                || self.rejected_sample()
                || (self.render.render_enable.is_some() && !self.render.gpu_render_condition)
            {
                return Ok(None);
            }
            let program = if command.name.contains("DrawMeshTasks") {
                self.bound_mesh_program(core)
            } else {
                self.bound_program(core)
            };
            let Ok(program) = program else {
                return Ok(None);
            };
            (
                self.uniform_write_serial(&program.stages)?,
                "stat: replay deferred mapped uniform reads",
            )
        };
        let backend = self.gpu.as_mut().unwrap();
        if serial <= backend.renderer.completed_serial() {
            return Ok(None);
        }
        backend.renderer.submit_through(serial)?;
        backend.renderer.poll_completed()?;
        if serial <= backend.renderer.completed_serial() {
            return Ok(None);
        }
        let Some(submission) = backend.renderer.submission_wait(serial)? else {
            return Ok(None);
        };
        let timeline_kind = if clear {
            "replay-clear-wait"
        } else {
            match (condition, backend.has_pending_bounded_write(serial)) {
                (true, true) => "replay-counter-wait-bounded",
                (true, false) => "replay-counter-wait-unbounded",
                (false, true) => "replay-uniform-wait-bounded",
                (false, false) => "replay-uniform-wait-unbounded",
            }
        };
        backend.stat(stat, 1);
        Ok(Some(ReplayInputWait {
            submission,
            timeline_kind,
        }))
    }

    /// Make a mapped rendering input current before comparing it on the
    /// CPU or copying it into the upload ring.
    /// (Waits are also counted by the calling line.)
    #[track_caller]
    pub(super) fn resolve_draw_input(
        &mut self,
        core: &mut Guest,
        guest: u64,
        size: u64,
    ) -> Result<(), String> {
        let caller = std::panic::Location::caller();
        if self.resolve_draw_input_waiting(core, "other", guest, size, None)? {
            self.gpu.as_mut().unwrap().stat(wait_caller_stat(caller), 1);
        }
        Ok(())
    }

    /// `resolve_draw_input` for one `kind` of input ("indices",
    /// "vertices", "uniforms" or "other"), the name its waits for GPU work
    /// are counted under.
    pub(super) fn resolve_draw_input_of(
        &mut self,
        core: &mut Guest,
        kind: &'static str,
        guest: u64,
        size: u64,
    ) -> Result<(), String> {
        self.resolve_draw_input_after(core, kind, guest, size, None)
    }

    /// `resolve_draw_input_of` with the range's `draw_input_write_serial`
    /// already known (`Some`) or not (`None`).
    fn resolve_draw_input_after(
        &mut self,
        core: &mut Guest,
        kind: &'static str,
        guest: u64,
        size: u64,
        serial: Option<Option<u64>>,
    ) -> Result<(), String> {
        self.resolve_draw_input_waiting(core, kind, guest, size, serial)
            .map(|_| ())
    }

    /// `resolve_draw_input_after`, telling whether it waited for GPU work.
    fn resolve_draw_input_waiting(
        &mut self,
        core: &mut Guest,
        kind: &'static str,
        guest: u64,
        size: u64,
        serial: Option<Option<u64>>,
    ) -> Result<bool, String> {
        if size == 0 {
            return Ok(false);
        }
        let mut waited = false;
        let range = guest
            ..guest
                .checked_add(size)
                .ok_or("guest draw input overflows")?;
        let serial = serial.unwrap_or_else(|| self.draw_input_write_serial(range.clone()));
        if let Some(serial) = serial {
            let backend = self.gpu.as_mut().unwrap();
            if serial > backend.renderer.completed_serial() {
                waited = true;
                let started = std::time::Instant::now();
                backend.renderer.wait_for(serial)?;
                let (count, time) = match kind {
                    "indices" => (
                        "stat: draw input waits for indices",
                        "stat: draw input wait us for indices",
                    ),
                    "vertices" => (
                        "stat: draw input waits for vertices",
                        "stat: draw input wait us for vertices",
                    ),
                    "uniforms" => (
                        "stat: draw input waits for uniforms",
                        "stat: draw input wait us for uniforms",
                    ),
                    "8-bit indices" => (
                        "stat: draw input waits for 8-bit indices",
                        "stat: draw input wait us for 8-bit indices",
                    ),
                    "quad indices" => (
                        "stat: draw input waits for quad indices",
                        "stat: draw input wait us for quad indices",
                    ),
                    "restart indices" => (
                        "stat: draw input waits for restart indices",
                        "stat: draw input wait us for restart indices",
                    ),
                    "indices for fetched vertices" => (
                        "stat: draw input waits for indices of fetched vertices",
                        "stat: draw input wait us for indices of fetched vertices",
                    ),
                    _ => (
                        "stat: draw input waits for other inputs",
                        "stat: draw input wait us for other inputs",
                    ),
                };
                backend.stat(count, 1);
                backend.stat(time, started.elapsed().as_micros() as u64);
            }
            if backend.renderer.completed_serial() >= backend.page_table_write_serial {
                backend.page_table_writes = false;
            }
        }
        self.resolve_storage(core, Some(range))?;
        Ok(waited)
    }

    /// A queued consumer sees preceding GPU writes whether or not a
    /// fence has exposed those writes to guest CPU calls.
    pub(super) fn resolve_queued_buffer_read(
        &mut self,
        core: &mut Guest,
        address: u64,
        guest: u64,
        length: u64,
    ) -> Result<(), String> {
        if length == 0 || self.gpu.is_none() {
            return Ok(());
        }
        let end = guest
            .checked_add(length)
            .ok_or("guest buffer range overflows")?;
        let shared = self.shared_table_range(address, guest, length);
        self.gpu.as_mut().unwrap().wait_for_table_writes(shared)?;
        let range = guest..end;
        if shared.is_some() {
            self.resolve_storage(core, Some(range))
        } else {
            self.resolve_gpu_written(core, range)
        }
    }

    /// Finish GPU accesses to in-place memory before a queued CPU write.
    /// Separate resident buffers stay ordered through their dirty ranges.
    pub(super) fn prepare_queued_buffer_write(
        &mut self,
        core: &mut Guest,
        range: std::ops::Range<u64>,
    ) -> Result<(), String> {
        let shared = self
            .shared_guest_index()
            .is_some_and(|index| index.overlapping(range.clone()).next().is_some());
        if shared {
            let backend = self.gpu.as_mut().unwrap();
            backend
                .renderer
                .wait_for(backend.renderer.recorded_serial())?;
        }
        self.resolve_storage(core, Some(range))
    }

    pub(super) fn resolve_storage(
        &mut self,
        core: &mut Guest,
        range: Option<std::ops::Range<u64>>,
    ) -> Result<(), String> {
        // Clears already invalidated textures and updated resident mirrors
        // in queue order. Wait only through the last overlapping transfer.
        if let Some(backend) = self.gpu.as_ref()
            && let Some(serial) = self.queue_access_serial(&backend.shared_clears, range.as_ref())
        {
            let backend = self.gpu.as_mut().unwrap();
            backend.stat("stat: CPU reads waiting for shared clears", 1);
            backend.renderer.wait_for(serial)?;
        }
        self.resolve_deferred_storage(core, range)
    }

    /// Resolve results needing CPU copy-back or texture invalidation.
    /// A shared clear already invalidated its bindings and lands directly
    /// in guest memory, so the requested fence provides its visibility.
    pub(super) fn resolve_deferred_storage(
        &mut self,
        core: &mut Guest,
        range: Option<std::ops::Range<u64>>,
    ) -> Result<(), String> {
        // Writes made in place reach guest memory when the GPU finishes.
        if let Some(backend) = self.gpu.as_mut() {
            let waits = match &range {
                Some(range) => backend
                    .in_place_writes
                    .iter()
                    .any(|written| written.start < range.end && range.start < written.end),
                None => !backend.in_place_writes.is_empty(),
            };
            if waits {
                backend.stat("stat: GPU waits for in-place writes", 1);
                backend.renderer.flush()?;
                let mut changed = Vec::new();
                for written in std::mem::take(&mut backend.in_place_writes) {
                    if backend.mark_texture_bytes_changed(&written) {
                        changed.push(written);
                    }
                }
                if !changed.is_empty() {
                    self.evict_bindings_over(&changed);
                }
            }
        }
        self.resolve_copies(core, range.clone())?;
        self.resolve_resident(core, range)
    }

    /// A guest range the GPU may have written through the page table (a
    /// dispatch's arguments a compute program wrote): after such a dispatch
    /// the work is finished and, where a resident pool holds the range, its
    /// GPU copy is read back; then `resolve_storage` as usual.
    #[track_caller]
    pub(super) fn resolve_gpu_written(
        &mut self,
        core: &mut Guest,
        range: std::ops::Range<u64>,
    ) -> Result<(), String> {
        if let Some(backend) = self.gpu.as_mut()
            && backend.page_table_wrote
        {
            // Work storing through the table recorded since the last wait
            // finishes first; once it has, later reads need no wait until
            // more such work is recorded.
            if backend.page_table_writes {
                let started = std::time::Instant::now();
                let waited_serial = backend
                    .page_table_write_serial
                    .min(backend.observable_serial);
                if crate::timeline::on() {
                    crate::timeline::span(
                        u64::MAX - 3,
                        &format!(
                            "page-table-wait serial {waited_serial} recorded {} completed {}",
                            backend.renderer.recorded_serial(),
                            backend.renderer.completed_serial()
                        ),
                        started,
                        started,
                    );
                }
                // A marker at the last signal the GPU has passed already
                // covers what is waited for up to it.
                let marked = backend.observable_marker.is_some_and(|marker| {
                    backend.renderer.marker_serial(marker) == Some(backend.observable_serial)
                        && backend.renderer.marker_done(marker)
                });
                if backend.page_table_write_serial <= backend.observable_serial {
                    backend.stat("stat: GPU waits for page-table writes", 1);
                    if marked && backend.page_table_write_serial == backend.observable_serial {
                        backend.page_table_writes = backend.page_table_wrote_after_signal
                            && backend.renderer.completed_serial()
                                < backend.page_table_write_serial;
                    } else {
                        backend.renderer.wait_for(backend.page_table_write_serial)?;
                        backend.page_table_writes = false;
                    }
                } else {
                    // Stores recorded after the last signal the guest saw
                    // are not waited for; the ones before it are.
                    backend.stat("stat: GPU waits for page-table writes up to a signal", 1);
                    if !marked {
                        backend.renderer.wait_for(backend.observable_serial)?;
                    }
                }
                backend.stat(
                    "stat: GPU waits for page-table writes us",
                    started.elapsed().as_micros() as u64,
                );
                crate::timeline::span(
                    u64::MAX - 3,
                    "page-table-wait",
                    started,
                    std::time::Instant::now(),
                );
            }
            for pool in backend.resident.values_mut() {
                let piece = range.start.max(pool.base)..range.end.min(pool.base + pool.size);
                if piece.start < piece.end {
                    // Ranges the CPU wrote since (flushed, not yet uploaded)
                    // are newer in guest memory: the mirror's bytes there
                    // are older and stay on the GPU.
                    for piece in uncovered_ranges(piece, &pool.guest_dirty) {
                        ResidentPool::invalidate_reports(&mut pool.reports, piece.clone());
                        add_range(&mut pool.gpu_dirty, piece.clone());
                        add_range(&mut backend.dirty_index.get_mut().1, piece);
                    }
                    backend.gpu_writes += 1;
                }
            }
        }
        self.resolve_storage(core, Some(range))
    }

    /// Copy GPU-newer resident pool ranges back to the guest: what overlaps
    /// `range`, or with `None` (a CPU wait) what uncached pools hold (the
    /// CPU must invalidate a cached pool's range before reading it).
    #[track_caller]
    fn resolve_resident(
        &mut self,
        core: &mut Guest,
        range: Option<std::ops::Range<u64>>,
    ) -> Result<(), String> {
        let Some(backend) = self.gpu.as_mut() else {
            return Ok(());
        };
        if range
            .as_ref()
            .is_some_and(|range| !backend.resident_writes_pending(range))
        {
            return Ok(());
        }
        let mut batches = Vec::new();
        for pool in backend.resident.values() {
            let mut ranges = Vec::new();
            for dirty in &pool.gpu_dirty {
                let piece = match &range {
                    Some(range) => range.start.max(dirty.start)..range.end.min(dirty.end),
                    None if pool.uncached => dirty.clone(),
                    None => continue,
                };
                if !piece.is_empty() {
                    ranges.push((piece.start - pool.base, piece.end - piece.start));
                }
            }
            if !ranges.is_empty() {
                batches.push((pool.base, ranges));
            }
        }
        if batches.is_empty() {
            return Ok(());
        }

        // If every requested range is an intact counter, the same fence
        // we wait for below publishes its sum to host-visible memory.
        // Otherwise queue the regular packed copies before waiting.
        let counters = batches.iter().all(|(base, ranges)| {
            let pool = &backend.resident[base];
            ranges.len() <= pool.reports.len()
                && ranges.iter().all(|&(offset, length)| {
                    length == 16 && pool.reports.contains_key(&(base + offset))
                })
        });
        let reports = if counters {
            backend.flush_resident_reads()?;
            // A late read can miss an expired result. Gather the whole
            // set before touching guest memory so a miss falls back to
            // the original transfers with no partial writes.
            batches
                .iter()
                .map(|(base, ranges)| {
                    let pool = &backend.resident[base];
                    ranges
                        .iter()
                        .map(|(off, _)| pool.finished_report(&backend.renderer, base + off))
                        .collect::<Option<Vec<_>>>()
                })
                .collect::<Option<Vec<_>>>()
        } else {
            None
        };

        let mut tokens = Vec::new();
        let mut transfers = Vec::new();
        let range_count = batches.iter().map(|(_, ranges)| ranges.len() as u64).sum();
        if reports.is_some() {
            backend.stat(
                "stat: resident ranges from completed sample reports",
                range_count,
            );
        } else {
            for (base, ranges) in &batches {
                let reads = backend
                    .renderer
                    .read_packed_resident_ranges(*base, ranges)?;
                tokens.extend(reads.iter().map(|&(token, _)| token));
                transfers.push(reads);
            }
            backend.flush_resident_reads()?;
        }
        // Only these: pending dispatch and draw results stay for
        // `resolve_copies`.
        let mut completed = backend.renderer.take_reads(&tokens);
        backend.stat("stat: resident ranges copied back", range_count);
        backend.stat("stat: resident readback batches", tokens.len() as u64);
        // Which call site asked (`#[track_caller]` up the resolve chain).
        backend.stat(caller_stat(std::panic::Location::caller()), 1);
        let mut changed = Vec::new();
        let result = (|| {
            for (index, (base, ranges)) in batches.iter().enumerate() {
                let base = *base;
                let mut store = |offset: u64, data: &[u8]| -> Result<(), String> {
                    let start = base + offset;
                    core.memory
                        .write(start, data)
                        .map_err(|trap| format!("resident write-back: {trap:?}"))?;
                    let written = start..start + data.len() as u64;
                    if backend.mark_texture_bytes_changed(&written) {
                        changed.push(written);
                    }
                    Ok(())
                };
                if let Some(reports) = &reports {
                    for (&(offset, _), data) in ranges.iter().zip(&reports[index]) {
                        store(offset, data)?;
                    }
                } else {
                    for (token, indices) in &transfers[index] {
                        let bytes = completed
                            .remove(token)
                            .ok_or_else(|| format!("resident read {token} never completed"))?;
                        let mut remaining = bytes.as_slice();
                        for &(offset, length) in &ranges[indices.clone()] {
                            let (data, rest) = remaining
                                .split_at_checked(length as usize)
                                .ok_or("resident readback is shorter than its ranges")?;
                            remaining = rest;
                            store(offset, data)?;
                        }
                    }
                }
                // Keep this pool's ranges pending until every selected write
                // has reached guest memory.
                if let Some(pool) = backend.resident.get_mut(&base) {
                    if let Some(range) = &range {
                        remove_range(&mut pool.gpu_dirty, range.clone());
                    } else {
                        pool.gpu_dirty.clear();
                    }
                    backend.dirty_removals += 1;
                }
            }
            Ok(())
        })();
        if !changed.is_empty() {
            self.evict_bindings_over(&changed);
        }
        result
    }

    /// A memory pool at guest `base` is finalized: its mirror is dropped
    /// (the memory may hold something else next). GPU writes the guest has
    /// not seen are lost with it, as the pool is.
    pub(super) fn gpu_forget_pool(&mut self, base: u64, last_pool_at_base: bool) {
        if let Some(backend) = self.gpu.as_mut() {
            if backend
                .resident
                .remove(&base)
                .is_some_and(|pool| !pool.gpu_dirty.is_empty())
            {
                backend.dirty_removals += 1;
            }
            if last_pool_at_base {
                backend.addressed_mirrors.remove(&base);
                backend.mapped_reports.remove(&base);
                backend.renderer.retire_resident_buffer(base);
            }
            // Its pages may be released and reused: shared spans of them
            // would keep the old ones.
            let whole = backend.shared_pools.remove(&base);
            let pieces = backend.shared_pieces.remove(&base);
            let released = whole.iter().copied().chain(
                pieces
                    .iter()
                    .flatten()
                    .map(|&(_, size, file, offset)| (size, file, offset)),
            );
            for (size, file, offset) in released.clone() {
                backend.renderer.release_file_range(file, offset, size);
            }
            if backend.pool_shares.remove(&base).is_none() {
                return;
            }
            backend.share_generation += 1;
            // Other guest pools referring to the same file bytes can have
            // pages pointing at the retired Vulkan buffer as well.
            let overlaps = |size: u64, file, offset: u64| {
                released.clone().any(|(length, backing, start)| {
                    file == backing && offset < start + length && start < offset + size
                })
            };
            let whole = backend
                .shared_pools
                .iter()
                .filter_map(|(&base, &(size, file, offset))| {
                    overlaps(size, file, offset).then_some(base)
                });
            let split = backend.shared_pieces.iter().filter_map(|(&base, pieces)| {
                pieces
                    .iter()
                    .any(|&(_, size, file, offset)| overlaps(size, file, offset))
                    .then_some(base)
            });
            for alias in whole.chain(split) {
                if let Some(share) = backend.pool_shares.get_mut(&alias) {
                    share.generation = backend.share_generation;
                }
            }
        }
    }

    /// A vertex fetch table entry (`echora_shader_abi::VertexAttribute`)
    /// for an attribute state reading NVN `format`: its stream's bound
    /// buffer, stride and divisor. A stream with no buffer reads as
    /// unbound.
    /// The vertex attribute and stream snapshots bound now, parsed once
    /// per pair of snapshots (`vertex_state_memo`): their props are
    /// string-keyed maps, looked up per attribute and stream per draw.
    fn parsed_vertex_state(
        &mut self,
        attributes: &StateSnapshots,
        streams: &StateSnapshots,
    ) -> Arc<ParsedVertexState> {
        if let Some((known_attributes, known_streams, parsed)) = &self.vertex_state_memo
            && known_attributes.ptr_eq(attributes)
            && known_streams.ptr_eq(streams)
        {
            return parsed.clone();
        }
        let value = |props: &BTreeMap<String, super::Args>, key: &str| {
            props.get(key).map_or(0, |args| args.x[0])
        };
        let parsed = Arc::new(ParsedVertexState {
            attributes: attributes
                .iter()
                .map(|props| ParsedAttribute {
                    format: value(props, "Format") as u32,
                    stream: value(props, "StreamIndex"),
                    // SetFormat(state, format, relative offset).
                    offset: props.get("Format").map_or(0, |args| args.x[1]),
                })
                .collect(),
            streams: streams
                .iter()
                .map(|props| ParsedStream {
                    stride: value(props, "Stride"),
                    divisor: value(props, "Divisor"),
                })
                .collect(),
        });
        self.vertex_state_memo = Some((attributes.clone(), streams.clone(), parsed.clone()));
        parsed
    }

    fn fetch_entry(
        &self,
        attribute: &ParsedAttribute,
        streams: &[ParsedStream],
    ) -> Result<echora_shader_abi::VertexAttribute, String> {
        let format = attribute.format;
        let encoded =
            vertex_format(format).ok_or_else(|| format!("vertex attribute format {format}"))?;
        let stream = attribute.stream as usize;
        let offset = attribute.offset;
        let (Some(props), Some(bind)) = (
            streams.get(stream),
            self.render
                .state
                .get(bind_key("BindVertexBuffer", None, stream as u64)),
        ) else {
            return Ok(Default::default());
        };
        if encoded.components == 0 || bind.x[2] == 0 {
            return Ok(Default::default());
        }
        Ok(echora_shader_abi::VertexAttribute {
            address: bind.x[2] + offset,
            stride: props.stride as u32,
            divisor: props.divisor as u32,
            format: encoded.encode(),
            size: bind.x[3].saturating_sub(offset).min(u64::from(u32::MAX)) as u32,
            reserved: [0; 2],
        })
    }

    /// The GPU page table programs reach global memory through
    /// (`echora_shader_abi::PageTable`; ECHORA_PAGE_TABLE=0, debugging,
    /// leaves it empty), rebuilt when the
    /// memory pools change. A host-visible pool's pages point into shared
    /// spans of guest memory (the CPU's bytes, coherent as on the console);
    /// a GPU-only pool's into its resident copy. A page the GPU cannot reach
    /// stays 0 (reads 0).
    pub(super) fn page_table(
        &mut self,
        core: &mut Guest,
    ) -> Result<echora_shader_abi::PageTable, String> {
        use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE};
        if super::debug_var_os("ECHORA_PAGE_TABLE").is_some_and(|value| value == "0") {
            return Ok(Default::default());
        }
        // Even an unchanged table can now point at queued counter writes.
        if let Some(backend) = self.gpu.as_mut()
            && !backend.mapped_reports.is_empty()
        {
            for &base in &backend.mapped_reports {
                backend.renderer.prepare_mapped_reports(base)?;
            }
            backend.mapped_reports.clear();
        }
        // Host-visible pools reach the GPU through the file spans presents
        // record (`share_new_pools`, under the machine lock): a queue
        // submission's memory view cannot look them up. The table is rebuilt
        // when a pool is shared (one made between presents is mapped from
        // the next present on) or the pools change (`pool_epoch`), not by
        // walking the objects on every dispatch.
        let shared = self
            .gpu
            .as_ref()
            .map_or(0, |backend| backend.share_generation);
        let key = (shared, self.pool_epoch);
        if let Some((built, table)) = self.gpu.as_ref().and_then(|backend| backend.page_table)
            && built == key
        {
            return Ok(table);
        }
        let started = std::time::Instant::now();
        // Host-visible pools with no recorded span (never shared, or their
        // span dropped with another pool over the same memory): shared at
        // the next present. Mapped meanwhile only by a build that can look
        // spans up, they read zero to the GPU; the forest's task programs,
        // reading a header of zeros there, loop in every workgroup.
        // ECHORA_QUEUE_UNSHARED=0 (debugging): not queued, as before.
        let queue_unshared =
            !super::debug_var_os("ECHORA_QUEUE_UNSHARED").is_some_and(|value| value == "0");
        let unshared: Vec<u64> = self
            .gpu
            .as_ref()
            .filter(|_| queue_unshared)
            .map(|backend| {
                self.memory_pools
                    .iter()
                    .filter_map(|(&address, &known)| {
                        let pool = self.pool_allocation(address, known)?;
                        (pool.flags & 6 != 0
                            && pool.storage != 0
                            && !backend.covers_pool(pool.storage, pool.size))
                        .then_some(address)
                    })
                    .filter(|address| !self.new_pools.contains(address))
                    .collect()
            })
            .unwrap_or_default();
        if !unshared.is_empty() {
            self.gpu.as_mut().unwrap().stat(
                "stat: page table pools queued for sharing",
                unshared.len() as u64,
            );
            self.new_pools.extend(unshared);
        }
        let private_aliases = self.indexed_pool_ranges().private_aliases;
        if private_aliases != 0 {
            self.gpu.as_mut().unwrap().stat(
                "stat: private pool mappings sharing larger buffers",
                private_aliases as u64,
            );
        }
        let mut pools: Vec<_> = self
            .indexed_pool_ranges()
            .page_pools
            .iter()
            .map(|&pool| PageMapping { pool, mapped: None })
            .collect();
        let first = pools
            .iter()
            .map(|row| row.pool.gpu >> PAGE_SHIFT)
            .min()
            .unwrap_or(0);
        let end = pools
            .iter()
            .map(|row| (row.pool.gpu + row.pool.size).div_ceil(PAGE_SIZE))
            .max()
            .unwrap_or(first);
        // A table past 16 million pages (64 GiB) means the pools are not
        // what this model expects.
        // Rounded up to 262144 pages (1 GiB): pools are made at rising GPU
        // addresses, about one a present, and a table that grows by a page
        // each time would be built whole each time.
        let required = (end - first).next_multiple_of(1 << 18).min(16 << 20) as usize;
        let backend = self.gpu.as_mut().unwrap();
        let mut count = required;
        // Short-lived pools can repeatedly move the end of the table. Keep
        // a bounded tail while those pools come and go. The removed mappings
        // still clear their entries below, so the extra pages read as unmapped.
        const MAX_EXTRA_PAGES: usize = (32 << 20) / size_of::<u64>();
        if backend.keep_page_table_extent
            && required != 0
            && let Some(previous) = &backend.page_build
            && previous.first == first
            && let Some(extra) = previous.entries.len().checked_sub(required)
            && (1..=MAX_EXTRA_PAGES).contains(&extra)
        {
            count += extra;
            backend.stat("stat: retained GPU page table extent", 1);
            backend.stat("stat: extra GPU page table entries", extra as u64);
        }
        let traced = super::debug_var("ECHORA_POOL_TRACE")
            .ok()
            .and_then(|value| u64::from_str_radix(value.trim_start_matches("0x"), 16).ok());
        if let Some(traced) = traced {
            eprintln!(
                "pool trace page table (present {}): listed {:x?}, recorded {:x?}, generation {}",
                self.presented_frames,
                pools
                    .iter()
                    .map(|row| &row.pool)
                    .find(|pool| pool.base == traced),
                self.gpu
                    .as_ref()
                    .and_then(|backend| backend.shared_pools.get(&traced)),
                self.gpu
                    .as_ref()
                    .map_or(0, |backend| backend.share_generation),
            );
        }
        let previous = self.gpu.as_mut().unwrap().page_build.take();
        // Spans joined into larger ones, or dropped with other pools' pages
        // in them, leave entries only a whole build replaces.
        let (mut superseded, superseded_bytes, dropped) =
            self.gpu.as_ref().unwrap().renderer.superseded_spans();
        let mut whole = match &previous {
            None => Some("stat: page table built whole (first)"),
            Some(built) if built.first != first => Some("stat: page table built whole (extent)"),
            Some(_) if dropped => Some("stat: page table built whole (span dropped)"),
            Some(_) if superseded >= 64 || superseded_bytes >= 256 << 20 => {
                Some("stat: page table built whole (spans joined)")
            }
            Some(_) => None,
        };
        let backend = self.gpu.as_mut().unwrap();
        if !super::debug_var_os("ECHORA_PACK_DMA_SPANS").is_some_and(|value| value == "0") {
            if whole.is_some() {
                backend.renderer.pack_addressed_spans()?;
            } else if backend.renderer.compact_page_table_imports()? {
                whole = Some("stat: page table built whole (stable spans packed)");
            }
        }
        if let Some(reason) = whole {
            backend.stat(reason, 1);
            superseded = backend.renderer.superseded_spans().0;
        }
        let previous = previous.filter(|_| whole.is_none());
        let mut modified = previous.as_ref().map(|_| Vec::new());
        let mut old_pools = Vec::new();
        let mut run_hints = std::cell::OnceCell::new();
        let mut entries = match previous {
            Some(built) => {
                run_hints = built.run_hints;
                old_pools = built.pools;
                built.entries
            }
            None => vec![0u64; count],
        };
        // The table grew or shrank at its end; pools gone (finalized, or
        // made again elsewhere) lose their pages.
        let previous_count = entries.len();
        entries.resize(count, 0);
        if let Some(hints) = run_hints.get_mut() {
            hints.resize(previous_count, &entries, PAGE_SIZE);
        }
        if let Some(modified) = &mut modified {
            let (cleared, gone) = carry_page_mappings(&old_pools, &mut pools, first, count);
            *modified = cleared;
            for range in modified.iter() {
                entries[range.start as usize..range.end as usize].fill(0);
            }
            if gone != 0 {
                self.gpu
                    .as_mut()
                    .unwrap()
                    .stat("stat: page table pools unmapped", gone as u64);
            }
        }
        self.gpu.as_mut().unwrap().stat(
            "stat: page table walk microseconds",
            started.elapsed().as_micros() as u64,
        );
        let checked = core.memory.can_share();
        for row in &mut pools {
            let pool = row.pool;
            let pages = pool.pages(first, count);
            // Include both removals and all earlier writes in this build.
            // A remap can itself overwrite the next carried mapping.
            if let Some(changes) = &modified {
                row.invalidate_overlap(&pages, changes);
            }
            // Mapped with this sharing already; one with unmapped pages
            // again only when it was mapped without the guest's page table
            // to look spans up in, which this build has.
            if let Some((built, retry)) = row.mapped
                && !(retry && checked)
                && built == self.pool_share_signature(pool.base, pool.flags)
            {
                continue;
            }
            // ECHORA_PAGE_TABLE_LOG (debugging): each pool mapped and why.
            if super::debug_var_os("ECHORA_PAGE_TABLE_LOG").is_some() {
                let signature = self.pool_share_signature(pool.base, pool.flags);
                eprintln!(
                    "page table map {pool:x?} present {} checked {checked}: was {:x?}, now {signature:x?}",
                    self.presented_frames, row.mapped
                );
            }
            let backend = self.gpu.as_mut().unwrap();
            if row.mapped.is_some() {
                backend.stat("stat: page table pool remap attempts", 1);
                backend.stat("stat: page table bytes considered for remapping", pool.size);
            }
            let (complete, has_pages) = if let Some(range) = entries.get_mut(pages.clone()) {
                range.fill(0);
                self.map_pool_pages(core, pool, first + pages.start as u64, range)?;
                if let Some(modified) = &mut modified
                    && !pages.is_empty()
                {
                    add_range(modified, pages.start as u64..pages.end as u64);
                }
                let complete = !range.is_empty() && !range.contains(&0);
                (complete, complete || range.iter().any(|&entry| entry != 0))
            } else {
                (false, false)
            };
            let result = match (complete, has_pages) {
                (true, _) => "stat: page table pools mapped",
                (false, true) => "stat: page table pools partially mapped",
                (false, false) => "stat: page table pools with no mapped pages",
            };
            self.gpu.as_mut().unwrap().stat(result, 1);
            // A pool with unmapped pages, mapped without the guest's page
            // table, is mapped again by a build that has it.
            // Its signature after mapping (a GPU-only pool's resident
            // buffer exists from its first mapping on).
            let mapped = self.pool_share_signature(pool.base, pool.flags);
            row.mapped = Some((mapped, !complete && !checked));
        }
        let backend = self.gpu.as_mut().unwrap();
        // The renderer's counts from the spans just shared (refusals).
        for (name, amount) in backend.renderer.take_stats() {
            backend.stat(name, amount);
        }
        backend.stat(
            "stat: page table map microseconds",
            started.elapsed().as_micros() as u64,
        );
        if let Some(modified) = &modified
            && let Some(hints) = run_hints.get_mut()
        {
            hints.update(&entries, PAGE_SIZE, modified);
        }
        let table = backend.set_page_table(
            key,
            PageBuild {
                first,
                entries,
                pools,
                run_hints,
                shared_mapping: std::cell::OnceCell::new(),
                file_page_index: Default::default(),
                projections: Default::default(),
            },
            modified.as_deref(),
        )?;
        if whole.is_some() {
            backend.renderer.take_superseded(superseded);
        }
        // Validate after retiring superseded imports and before handing
        // the binding to a shader. A failed table must not be reused.
        if super::debug_var_os("ECHORA_CHECK_PAGE_TABLE").is_some_and(|v| v == "1") {
            if let Err(error) = backend.renderer.check_page_table() {
                backend.page_table = None;
                backend.renderer.fatal.get_or_insert_with(|| error.clone());
                return Err(error);
            }
            backend.stat("stat: page tables checked", 1);
        }
        backend.stat(
            "stat: page table pinned MiB",
            backend.renderer.addressed_bytes() >> 20,
        );
        backend.stat("stat: page table builds", 1);
        backend.stat(
            "stat: page table build microseconds",
            started.elapsed().as_micros() as u64,
        );
        Ok(table)
    }

    /// What decides how pool `base` maps into the page table besides its
    /// own properties: its recorded share (whole or in pieces) and, for a
    /// GPU-only pool, its resident buffer's address.
    fn pool_share_signature(&self, base: u64, flags: u64) -> PoolShareVersion {
        let Some(backend) = self.gpu.as_ref() else {
            return PoolShareVersion::Unshared;
        };
        if flags & 6 == 0 {
            // Adding a larger alias must resize the buffer before carrying
            // a private page forward, even if its own bounds did not change.
            return PoolShareVersion::Resident {
                address: backend.renderer.resident_address(base).unwrap_or(0),
                extent: self
                    .indexed_pool_ranges()
                    .resident_extents
                    .get(&base)
                    .copied()
                    .unwrap_or(0),
            };
        }
        backend
            .pool_shares
            .get(&base)
            .map_or(PoolShareVersion::Unshared, |share| {
                PoolShareVersion::Imported(share.generation)
            })
    }

    /// Write the GPU page entries for both a direct pool and a virtual alias.
    fn map_pool_pages(
        &mut self,
        core: &mut Guest,
        pool: PagePool,
        first: u64,
        entries: &mut [u64],
    ) -> Result<(), String> {
        use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE};
        let PagePool {
            base,
            backing_size,
            offset: backing_offset,
            size,
            gpu,
            flags,
            ..
        } = pool;
        // A page under the largest span shared at once, so a chunk whose
        // file offset is not page-aligned still fits once rounded to pages.
        const CHUNK: u64 = (64 << 20) - PAGE_SIZE;
        let host_visible = flags & 6 != 0;
        // A pool shared in pieces: each piece, in chunks.
        let pieces = self
            .gpu
            .as_ref()
            .and_then(|backend| backend.shared_pieces.get(&base))
            .filter(|_| host_visible)
            .cloned();
        if let Some(pieces) = pieces {
            for (piece_offset, piece_length, file, at) in pieces {
                let end = (piece_offset + piece_length).min(backing_offset + size);
                let mut current = piece_offset.max(backing_offset);
                while current < end {
                    let length = (end - current).min(CHUNK);
                    let address = self.gpu.as_mut().unwrap().renderer.address_span(
                        file,
                        at + current - piece_offset,
                        length,
                    )?;
                    if let Some(address) = address {
                        let first_page = (gpu + current - backing_offset) >> PAGE_SHIFT;
                        for page in 0..length.div_ceil(PAGE_SIZE) {
                            if let Some(entry) =
                                entries.get_mut((first_page + page - first) as usize)
                            {
                                *entry = address + page * PAGE_SIZE;
                            }
                        }
                    }
                    current += length;
                }
            }
            return Ok(());
        }
        let mut offset = 0;
        while offset < size {
            let length = (size - offset).min(CHUNK);
            let mut recorded_span = false;
            let address = if host_visible {
                let recorded = self
                    .gpu
                    .as_ref()
                    .and_then(|backend| backend.shared_pools.get(&base))
                    .filter(|(shared_size, ..)| *shared_size >= backing_offset + offset + length)
                    .map(|&(_, file, at)| (file, at + backing_offset + offset));
                recorded_span = recorded.is_some();
                match recorded.or_else(|| {
                    core.memory
                        .shared_span(base + backing_offset + offset, length)
                }) {
                    Some((file, at)) => self
                        .gpu
                        .as_mut()
                        .unwrap()
                        .renderer
                        .address_span(file, at, length)?,
                    None => None,
                }
            } else {
                // Use this allocation's exact key. A covering pool found
                // by guest address can have a different resident buffer.
                self.bind_resident_allocation(
                    core,
                    base,
                    backing_size,
                    false,
                    (base, backing_size, flags),
                )?;
                let backend = self.gpu.as_mut().unwrap();
                if let Some(pool) = backend.resident.get_mut(&base) {
                    pool.reports.clear();
                }
                // Reports can predate the first mapping of a private pool.
                backend.renderer.prepare_mapped_reports(base)?;
                backend.addressed_mirrors.insert(base);
                backend
                    .renderer
                    .resident_address(base)
                    .map(|address| address + backing_offset + offset)
            };
            // A chunk no single span shares (a page unmapped, or the
            // backing not contiguous): the runs of pages that are.
            if address.is_none() && host_visible {
                let mut runs: Vec<(u64, u64, i32, u64)> = Vec::new();
                let mut page = 0;
                while page * PAGE_SIZE < length {
                    let at = offset + page * PAGE_SIZE;
                    if let Some((file, file_at)) = core
                        .memory
                        .shared_span(base + backing_offset + at, PAGE_SIZE)
                    {
                        match runs.last_mut() {
                            Some(run)
                                if run.2 == file
                                    && run.0 + run.1 == at
                                    && run.3 + run.1 == file_at =>
                            {
                                run.1 += PAGE_SIZE;
                            }
                            _ => runs.push((at, PAGE_SIZE, file, file_at)),
                        }
                    }
                    page += 1;
                }
                let has_runs = !runs.is_empty();
                let mut mapped_in_runs = false;
                for (at, run_length, file, file_at) in runs {
                    let mapped = self
                        .gpu
                        .as_mut()
                        .unwrap()
                        .renderer
                        .address_span(file, file_at, run_length)?;
                    if let Some(mapped) = mapped {
                        let first_page = (gpu + at) >> PAGE_SHIFT;
                        for page in 0..run_length / PAGE_SIZE {
                            if let Some(entry) =
                                entries.get_mut((first_page + page - first) as usize)
                            {
                                *entry = mapped + page * PAGE_SIZE;
                                mapped_in_runs = true;
                            }
                        }
                    }
                }
                let backend = self.gpu.as_mut().unwrap();
                if mapped_in_runs {
                    backend.stat("stat: page table chunks mapped in runs", 1);
                } else {
                    let known = backend.shared_pools.get(&base).map(|&(shared, ..)| shared);
                    let reason = match (recorded_span, has_runs) {
                        (_, true) => "its backing runs did not import",
                        (true, false) => "its recorded span did not import",
                        (false, false) => "no shared span",
                    };
                    backend.note(format!(
                        "page table: pool at GPU {gpu:#x} (+{size:#x}) flags {flags:#x} not mapped ({reason}), guest {base:#x}, recorded size {known:x?}"
                    ));
                }
                offset += length;
                continue;
            }
            if address.is_none() {
                let note = format!(
                    "page table: pool at GPU {gpu:#x} (+{size:#x}) flags {flags:#x} not mapped{}",
                    if !host_visible {
                        " (no resident copy)"
                    } else if recorded_span {
                        " (its recorded span did not import)"
                    } else {
                        " (no shared span)"
                    }
                );
                let known = self
                    .gpu
                    .as_ref()
                    .and_then(|backend| backend.shared_pools.get(&base))
                    .map(|&(shared, ..)| shared);
                let note = format!("{note}, guest {base:#x}, recorded size {known:x?}");
                self.gpu.as_mut().unwrap().note(note);
            }
            if let Some(address) = address {
                let first_page = (gpu + offset) >> PAGE_SHIFT;
                for page in 0..length.div_ceil(PAGE_SIZE) {
                    if let Some(entry) = entries.get_mut((first_page + page - first) as usize) {
                        *entry = address + page * PAGE_SIZE;
                    }
                }
            }
            offset += length;
        }
        Ok(())
    }

    /// Write one dispatch's inputs for the workgroup simulator (`cargo run
    /// -p echora-shader --features sim --example simulate`) under
    /// ECHORA_DUMP_DIR (default the cache's dispatch-dumps), one directory
    /// per program: the SPIR-V, the group counts, the push constants, each
    /// uniform and storage buffer by binding, the page table and the memory
    /// behind it of every pool the dispatch can name (one its constant
    /// buffers hold an address in).
    #[allow(clippy::too_many_arguments)]
    fn dump_dispatch<S: std::hash::BuildHasher>(
        &self,
        core: &Guest,
        key: u64,
        stage: &Translated,
        groups: [u32; 3],
        uniforms: &std::collections::HashMap<u32, Vec<u8>, S>,
        storage: &[(u32, u64, u64)],
        page_table: echora_shader_abi::PageTable,
    ) -> Result<(), String> {
        use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE};
        let directory = self.dump_directory(key)?;
        std::fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        let write = |name: String, bytes: &[u8]| {
            std::fs::write(directory.join(&name), bytes).map_err(|error| format!("{name}: {error}"))
        };
        let words: Vec<u8> = stage
            .spirv
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        write("program.spv".into(), &words)?;
        // Each binding's guest source: kind, constant bank (`index`), its
        // used size, and where a handle or pointer for it is read.
        let mut listing = String::new();
        for descriptor in &stage.descriptors {
            listing += &format!(
                "binding {} kind {:?} bank {} used {} at c{}+{:#x} flags {:#x}\n",
                descriptor.binding,
                descriptor.kind(),
                descriptor.index,
                stage
                    .cbuf_used_sizes
                    .get(descriptor.index as usize)
                    .copied()
                    .unwrap_or(0),
                descriptor.cbuf_index,
                descriptor.cbuf_offset,
                descriptor.flags
            );
        }
        write("descriptors.txt".into(), listing.as_bytes())?;
        write(
            "dispatch.txt".into(),
            format!(
                "groups {} {} {}\nsubgroup 32\n",
                groups[0], groups[1], groups[2]
            )
            .as_bytes(),
        )?;
        let push = echora_shader_abi::PushConstants {
            page_table,
            ..Default::default()
        };
        write("push.bin".into(), &push.to_bytes())?;
        for (binding, bytes) in uniforms {
            write(format!("uniform-0-{binding}.bin"), bytes)?;
        }
        // Storage buffers as guest memory holds them now, from their
        // 16-byte aligned start (the translation's offsets count from it).
        for &(binding, base, length) in storage {
            write(
                format!("storage-0-{binding}.bin"),
                &self.gpu_bytes(core, base, length)?,
            )?;
        }
        let entries = self.gpu.as_ref().unwrap().renderer.page_table_entries();
        if page_table.address == 0 || entries.is_empty() {
            return Ok(());
        }
        let table: Vec<u8> = entries
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect();
        write(format!("memory-{:x}.bin", page_table.address), &table)?;
        // ECHORA_DUMP_MEMORY=all: every mapped page, in runs whose device
        // addresses follow on (the GPU addresses do too), at most 64 MiB a
        // file.
        // ECHORA_DUMP_MEMORY=START-END (hex guest GPU addresses): also the
        // mapped pages in that range (memory the program reaches through a
        // pointer it loads), beside the pools its constant buffers name.
        let mode = super::debug_var("ECHORA_DUMP_MEMORY").ok();
        let range = mode.as_deref().and_then(|mode| {
            let (start, end) = mode.split_once('-')?;
            let parse =
                |text: &str| u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok();
            Some(parse(start)?..parse(end)?)
        });
        if mode.as_deref() == Some("all") || range.is_some() {
            let first = u64::from(page_table.first_page);
            let (mut index, last) = match &range {
                Some(range) => (
                    ((range.start >> PAGE_SHIFT).saturating_sub(first) as usize).min(entries.len()),
                    ((range.end >> PAGE_SHIFT).saturating_sub(first) as usize).min(entries.len()),
                ),
                None => (0, entries.len()),
            };
            let entries = &entries[..last];
            while index < entries.len() {
                let base = entries[index];
                if base == 0 {
                    index += 1;
                    continue;
                }
                let mut end = index + 1;
                while end < entries.len()
                    && end - index < 16384
                    && entries[end] == base + (end - index) as u64 * PAGE_SIZE
                {
                    end += 1;
                }
                let gpu = (first + index as u64) << PAGE_SHIFT;
                let length = (end - index) as u64 * PAGE_SIZE;
                // Read from the file behind guest memory where there is one
                // (pread leaves the guest mapping's pages out of this
                // process's resident set; reading through the mapping
                // faulted gigabytes in). A page the guest cannot read stays
                // out (it reads as unmapped in the simulator).
                let shared = self
                    .gpu_to_guest(gpu, length)
                    .ok()
                    .and_then(|guest| core.memory.shared_span(guest, length));
                let bytes = shared
                    .and_then(|(file, at)| read_file_range(file, at, length))
                    .or_else(|| self.gpu_bytes(core, gpu, length).ok());
                if let Some(bytes) = bytes {
                    write(format!("memory-{base:x}.bin"), &bytes)?;
                }
                index = end;
            }
            if range.is_none() {
                return Ok(());
            }
        }
        // Pools an address in the constant buffers falls in.
        let pools: Vec<(u64, u64)> = self
            .memory_pools
            .iter()
            .filter_map(|(&address, &known)| {
                let pool = self.pool_allocation(address, known)?;
                let gpu = pool.gpu?;
                (gpu != 0 && pool.size != 0).then_some((gpu, pool.size))
            })
            .collect();
        let mut named: Vec<(u64, u64)> = Vec::new();
        for bytes in uniforms.values() {
            for word in bytes.chunks_exact(8) {
                let address = u64::from_le_bytes(word.try_into().unwrap());
                if let Some(&pool) = pools
                    .iter()
                    .find(|&&(gpu, size)| (gpu..gpu + size).contains(&address))
                    && !named.contains(&pool)
                {
                    named.push(pool);
                }
            }
        }
        let first = u64::from(page_table.first_page);
        let mut total = 0u64;
        for (gpu, size) in named {
            if total + size > 4 << 30 {
                return Err(format!("pools past 4 GiB; {gpu:#x} (+{size:#x}) left out"));
            }
            total += size;
            let bytes = self.gpu_bytes(core, gpu, size)?;
            // Runs of pages whose device addresses follow on.
            let pages = size.div_ceil(PAGE_SIZE);
            let mut start = 0;
            while start < pages {
                let device = |page: u64| {
                    ((gpu >> PAGE_SHIFT) + page)
                        .checked_sub(first)
                        .and_then(|index| entries.get(index as usize))
                        .copied()
                        .unwrap_or(0)
                };
                let base = device(start);
                let mut end = start + 1;
                while end < pages && base != 0 && device(end) == base + (end - start) * PAGE_SIZE {
                    end += 1;
                }
                if base != 0 {
                    let from = (start * PAGE_SIZE) as usize;
                    let to = ((end * PAGE_SIZE) as usize).min(bytes.len());
                    write(format!("memory-{base:x}.bin"), &bytes[from..to])?;
                }
                start = end;
            }
        }
        Ok(())
    }

    /// Where `dump_dispatch` writes program `key`'s dispatch this present.
    fn dump_directory(&self, key: u64) -> Result<std::path::PathBuf, String> {
        dump_directory_at(key, self.presented_frames)
    }

    /// ECHORA_DUMP_DRAW for a mesh draw: its task and mesh stages as
    /// dispatches (`dump_dispatch`, with the draw's group count; a task
    /// program's payload is left to the reader), in directories named by
    /// the fragment key xor "task" or "mesh".
    #[allow(clippy::too_many_arguments)]
    fn dump_mesh_stages(
        &mut self,
        core: &mut Guest,
        command: &Command,
        fragment: u64,
        stages: &[std::sync::Arc<Translated>],
        uniforms: &echora_gpu::FastMap<(usize, u32), Vec<u8>>,
        textures: &echora_gpu::FastMap<(usize, u32), (TextureSource, echora_gpu::draw::Sampler)>,
        page_table: echora_shader_abi::PageTable,
    ) {
        let groups = match command.name {
            "nvnCommandBufferDrawMeshTasksIndirect" => {
                let address = command.x[1];
                let count = self
                    .gpu_to_guest(address, 4)
                    .and_then(|guest| self.resolve_gpu_written(core, guest..guest + 4))
                    .and_then(|()| self.gpu_bytes(core, address, 4));
                match count {
                    Ok(bytes) => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                    Err(error) => {
                        eprintln!("draw dump {fragment:016x}: indirect count: {error}");
                        return;
                    }
                }
            }
            _ => command.x[2] as u32,
        };
        for (index, stage) in stages.iter().enumerate() {
            let tag: u64 = match stage.stage {
                echora_shader_abi::Stage::Task => 0x7461_736b,
                echora_shader_abi::Stage::Mesh => 0x6d65_7368,
                _ => continue,
            };
            let key = fragment ^ tag;
            self.dumped_dispatches.insert(key);
            let stage_uniforms: HashMap<u32, Vec<u8>> = uniforms
                .iter()
                .filter(|((stage_index, _), _)| *stage_index == index)
                .map(|((_, binding), bytes)| (*binding, bytes.clone()))
                .collect();
            if let Err(error) = self.dump_dispatch(
                core,
                key,
                stage,
                [groups, 1, 1],
                &stage_uniforms,
                &[],
                page_table,
            ) {
                eprintln!("draw dump {key:016x}: {error}");
            }
            let read: Vec<(u32, TextureSource)> = textures
                .iter()
                .filter(|((stage_index, _), _)| *stage_index == index)
                .map(|((_, binding), (source, _))| (*binding, source.clone()))
                .collect();
            if let Err(error) = self.dump_images(key, &read) {
                eprintln!("draw dump {key:016x} images: {error}");
            }
            eprintln!(
                "draw dump {key:016x}: {:?} stage, {groups} groups",
                stage.stage
            );
        }
    }

    /// ECHORA_DUMP_DRAW for an ordinary draw: its vertex stage as a
    /// dispatch (`dump_dispatch`) of one invocation, the vertex its index
    /// buffer names first, in a directory named by the fragment key xor
    /// "vert". The vertex fetch table goes into `memory-` at a made-up
    /// device address the push constants name, and `dispatch.txt` gives the
    /// draw's VertexIndex, BaseVertex, InstanceIndex and BaseInstance.
    #[allow(clippy::too_many_arguments)]
    fn dump_vertex_stage(
        &mut self,
        core: &mut Guest,
        command: &Command,
        fragment: u64,
        stages: &[std::sync::Arc<Translated>],
        uniforms: &echora_gpu::FastMap<(usize, u32), Vec<u8>>,
        textures: &echora_gpu::FastMap<(usize, u32), (TextureSource, echora_gpu::draw::Sampler)>,
        page_table: echora_shader_abi::PageTable,
        (fetch, base_vertex, first_instance): (&[echora_shader_abi::VertexAttribute], i32, u32),
    ) {
        let Some((index, stage)) = stages
            .iter()
            .enumerate()
            .find(|(_, stage)| stage.stage == echora_shader_abi::Stage::Vertex)
        else {
            return;
        };
        let key = fragment ^ 0x7665_7274;
        self.dumped_dispatches.insert(key);
        // The first index of an indexed draw (else vertex 0 of the draw).
        let first = if command.name.starts_with("nvnCommandBufferDrawElements") {
            let size = match command.x[2] {
                0 => 1,
                1 => 2,
                _ => 4,
            };
            self.gpu_bytes(core, command.x[4], size).map_or(0, |bytes| {
                bytes
                    .iter()
                    .rev()
                    .fold(0u32, |value, &byte| value << 8 | u32::from(byte))
            })
        } else {
            0
        };
        let stage_uniforms: HashMap<u32, Vec<u8>> = uniforms
            .iter()
            .filter(|((stage_index, _), _)| *stage_index == index)
            .map(|((_, binding), bytes)| (*binding, bytes.clone()))
            .collect();
        if let Err(error) = self.dump_dispatch(
            core,
            key,
            stage,
            [1, 1, 1],
            &stage_uniforms,
            &[],
            page_table,
        ) {
            eprintln!("draw dump {key:016x}: {error}");
            return;
        }
        let read: Vec<(u32, TextureSource)> = textures
            .iter()
            .filter(|((stage_index, _), _)| *stage_index == index)
            .map(|((_, binding), (source, _))| (*binding, source.clone()))
            .collect();
        if let Err(error) = self.dump_images(key, &read) {
            eprintln!("draw dump {key:016x} images: {error}");
        }
        let Ok(directory) = self.dump_directory(key) else {
            return;
        };
        // The fetch table at a device address no pool uses.
        const TABLE: u64 = 0x7f00_0000_0000;
        let table: Vec<u8> = fetch
            .iter()
            .flat_map(|entry| {
                let mut bytes = Vec::with_capacity(32);
                bytes.extend(entry.address.to_le_bytes());
                for word in [entry.stride, entry.divisor, entry.format, entry.size, 0, 0] {
                    bytes.extend(word.to_le_bytes());
                }
                bytes
            })
            .collect();
        let push = echora_shader_abi::PushConstants {
            vertex_fetch: echora_shader_abi::VertexFetch {
                table: if fetch.is_empty() { 0 } else { TABLE },
                base_instance: first_instance,
                attributes: (1u64 << fetch.len()).wrapping_sub(1) as u32,
            },
            resolution_scale: [1.0; 4],
            page_table,
            ..Default::default()
        };
        let vertex = (first as i64 + i64::from(base_vertex)) as u32;
        let lines = format!(
            "builtin 42 {vertex}\nbuiltin 4424 {}\nbuiltin 43 {first_instance}\nbuiltin 4425 {first_instance}\n",
            base_vertex as u32
        );
        let result = std::fs::write(directory.join(format!("memory-{TABLE:x}.bin")), &table)
            .and_then(|()| std::fs::write(directory.join("push.bin"), push.to_bytes()))
            .and_then(|()| {
                use std::io::Write;
                std::fs::OpenOptions::new()
                    .append(true)
                    .open(directory.join("dispatch.txt"))?
                    .write_all(lines.as_bytes())
            });
        match result {
            Ok(()) => eprintln!(
                "draw dump {key:016x}: vertex stage, vertex {vertex} (index {first} + base {base_vertex}), instance {first_instance}"
            ),
            Err(error) => eprintln!("draw dump {key:016x}: {error}"),
        }
    }

    /// A dumped draw's fragment program and inputs, for the simulator: as
    /// `dump_dispatch`, with `dispatch.txt` naming the target's middle
    /// pixel (`fragcoord`; its attributes are left to the reader) and each
    /// sampled texture's level 0, every slice of a 3D one.
    fn dump_draw(
        renderer: &mut echora_gpu::renderer::Renderer,
        directory: &std::path::Path,
        draw: &echora_gpu::draw::Draw,
        target_extent: Option<(u32, u32)>,
    ) -> Result<(), String> {
        std::fs::create_dir_all(directory).map_err(|error| error.to_string())?;
        let write = |name: String, bytes: &[u8]| {
            std::fs::write(directory.join(&name), bytes).map_err(|error| format!("{name}: {error}"))
        };
        let (index, stage) = draw
            .program
            .stages
            .iter()
            .enumerate()
            .find(|(_, stage)| stage.stage == echora_shader_abi::Stage::Fragment)
            .ok_or("no fragment stage")?;
        let words: Vec<u8> = stage
            .spirv
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        write("program.spv".into(), &words)?;
        let (width, height) = target_extent.unwrap_or((1, 1));
        write(
            "dispatch.txt".into(),
            format!(
                "groups 1 1 1\nfragcoord {}.5 {}.5 0.5 1.0\n",
                width / 2,
                height / 2
            )
            .as_bytes(),
        )?;
        let push = echora_shader_abi::PushConstants {
            resolution_scale: [1.0; 4],
            page_table: draw.page_table,
            ..Default::default()
        };
        write("push.bin".into(), &push.to_bytes())?;
        for ((stage_index, binding), bytes) in draw.uniforms {
            if *stage_index == index {
                write(format!("uniform-0-{binding}.bin"), bytes)?;
            }
        }
        for ((stage_index, binding), &(guest, length)) in draw.guest_uniforms {
            if *stage_index == index
                && let Some(read) = draw.read_guest
            {
                let mut bytes = vec![0; length];
                read(guest, &mut bytes)?;
                write(format!("uniform-0-{binding}.bin"), &bytes)?;
            }
        }
        for ((stage_index, binding), (source, _)) in draw.textures {
            if *stage_index != index {
                continue;
            }
            // Every slice of a volume and every layer of an array (the
            // simulator reads them all), slice or layer after slice.
            let (texels, width, height, depth, layers) = match source {
                TextureSource::Null => continue,
                TextureSource::Upload {
                    key,
                    width,
                    height,
                    shape,
                    ..
                } => {
                    renderer.texture_view_for(source)?;
                    let (depth, layers) = (shape.depth(), shape.layers());
                    let mut texels = Vec::new();
                    for slice in 0..depth.max(layers) {
                        texels.extend(renderer.read_upload_slice(*key, 0, slice)?);
                    }
                    (texels, *width, *height, depth, layers)
                }
                TextureSource::Target(key) | TextureSource::TargetView { key, .. } => {
                    let target = renderer.existing_target(*key).ok_or("no such target")?;
                    let (width, height) = (target.width, target.height);
                    let (depth, layers) = (target.shape.depth(), target.shape.layers());
                    let mut texels = Vec::new();
                    for slice in 0..depth.max(layers) {
                        texels.extend(renderer.read_target_slice(*key, 0, slice)?);
                    }
                    (texels, width, height, depth, layers)
                }
            };
            let bytes: Vec<u8> = texels
                .iter()
                .flat_map(|texel| texel.iter().flat_map(|part| part.to_bits().to_le_bytes()))
                .collect();
            write(format!("image-0-{binding}.bin"), &bytes)?;
            write(
                format!("image-0-{binding}.txt"),
                format!("{width} {height} {depth} {layers}\n").as_bytes(),
            )?;
        }
        Ok(())
    }

    /// A dumped dispatch's textures and storage images, by binding: level
    /// 0 read back from the GPU as RGBA f32 texels (`image-0-B.bin`, layer
    /// 0, every slice of a volume) with `WIDTH HEIGHT DEPTH LAYERS`
    /// (`image-0-B.txt`). Integer
    /// formats read back as floats here.
    fn dump_images(&mut self, key: u64, read: &[(u32, TextureSource)]) -> Result<(), String> {
        let directory = self.dump_directory(key)?;
        let renderer = &mut self.gpu.as_mut().unwrap().renderer;
        // A binding that cannot be read is reported and skipped, the
        // others still written.
        let mut failed = Vec::new();
        for (binding, source) in read {
            eprintln!("dispatch dump {key:016x}: reading binding {binding} from {source:?}");
            let mut one = || -> Result<(), String> {
                // Every slice of a volume and every layer of an array (the
                // simulator reads them all).
                let (depth, layers);
                let (texels, width, height) = match source {
                    TextureSource::Null => return Ok(()),
                    TextureSource::Upload {
                        key,
                        width,
                        height,
                        shape,
                        ..
                    } => {
                        renderer.texture_view_for(source)?;
                        (depth, layers) = (shape.depth(), shape.layers());
                        let mut texels = Vec::new();
                        for slice in 0..depth.max(layers) {
                            texels.extend(renderer.read_upload_slice(*key, 0, slice)?);
                        }
                        (texels, *width, *height)
                    }
                    TextureSource::Target(key) | TextureSource::TargetView { key, .. } => {
                        let target = renderer.existing_target(*key).ok_or("no such target")?;
                        let (width, height) = (target.width, target.height);
                        (depth, layers) = (target.shape.depth(), target.shape.layers());
                        let mut texels = Vec::new();
                        for slice in 0..depth.max(layers) {
                            texels.extend(renderer.read_target_slice(*key, 0, slice)?);
                        }
                        (texels, width, height)
                    }
                };
                let count = (width * height * depth.max(layers)) as usize;
                let bytes: Vec<u8> = texels
                    .iter()
                    .take(count)
                    .flat_map(|texel| texel.iter().flat_map(|part| part.to_bits().to_le_bytes()))
                    .collect();
                std::fs::write(directory.join(format!("image-0-{binding}.bin")), bytes)
                    .map_err(|error| error.to_string())?;
                std::fs::write(
                    directory.join(format!("image-0-{binding}.txt")),
                    format!("{width} {height} {depth} {layers}\n"),
                )
                .map_err(|error| error.to_string())
            };
            if let Err(error) = one() {
                failed.push(format!("binding {binding}: {error}"));
            }
        }
        if failed.is_empty() {
            Ok(())
        } else {
            Err(failed.join("; "))
        }
    }

    /// ECHORA_TARGET_TRACE=<target key>[,...] or `all` (debugging), from
    /// present ECHORA_TARGET_TRACE_FROM to ECHORA_TARGET_TRACE_TO: after
    /// each draw or dispatch that writes
    /// one of them, its level 0 read back, as its mean colour and how many
    /// texels are not finite (where a pass first leaves NaN or white).
    /// ECHORA_MEMORY_TRACE=START-END (hex GPU addresses, debugging), from
    /// present ECHORA_MEMORY_TRACE_FROM to ECHORA_MEMORY_TRACE_TO: after
    /// each draw or dispatch, that range as the guest sees it (GPU writes
    /// resolved), logged when it changed since the last look: which pass
    /// (or the CPU, between passes) wrote a buffer. Each look waits for the
    /// GPU, so keep the presents few.
    fn trace_memory(&mut self, core: &mut Guest, what: &str) -> Result<(), String> {
        let Ok(range) = super::debug_var("ECHORA_MEMORY_TRACE") else {
            return Ok(());
        };
        let present = |name: &'static str, default: u64| {
            super::debug_var(name)
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(default)
        };
        let (from, to) = (
            present("ECHORA_MEMORY_TRACE_FROM", 0),
            present("ECHORA_MEMORY_TRACE_TO", u64::MAX),
        );
        if !(from..=to).contains(&self.presented_frames) {
            return Ok(());
        }
        // START-END[,START-END...]: each range on its own.
        for item in range.split(',') {
            let Some((start, end)) = item.split_once('-').and_then(|(start, end)| {
                let parse =
                    |text: &str| u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok();
                Some((parse(start)?, parse(end)?))
            }) else {
                return Err(format!("ECHORA_MEMORY_TRACE={range}: not START-END"));
            };
            self.resolve_gpu_written(core, start..end)?;
            let bytes = self.gpu_bytes(core, start, end - start)?;
            if self.memory_trace_last.get(&start) != Some(&bytes) {
                let words: Vec<String> = bytes
                    .chunks_exact(4)
                    .take(16)
                    .map(|word| {
                        format!(
                            "{:08x}",
                            u32::from_le_bytes([word[0], word[1], word[2], word[3]])
                        )
                    })
                    .collect();
                eprintln!(
                    "memory trace present {} after {what}: {start:#x}.. now {}",
                    self.presented_frames,
                    words.join(" ")
                );
                self.memory_trace_last.insert(start, bytes);
            }
        }
        Ok(())
    }

    fn trace_targets(
        &mut self,
        written: &[u64],
        places: &[(u32, u32)],
        what: &str,
    ) -> Result<(), String> {
        let Ok(keys) = super::debug_var("ECHORA_TARGET_TRACE") else {
            return Ok(());
        };
        let from = super::debug_var("ECHORA_TARGET_TRACE_FROM")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(0);
        let to = super::debug_var("ECHORA_TARGET_TRACE_TO")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(u64::MAX);
        if !(from..=to).contains(&self.presented_frames) {
            return Ok(());
        }
        // Writes of the traced programs count as `sampled` too (their
        // result beside their inputs).
        let traced_write = what.starts_with("draw ")
            && super::debug_var("ECHORA_GPU_TRACE_PROGRAM").is_ok_and(|wanted| {
                wanted
                    .split(',')
                    .any(|item| what.ends_with(&format!("/{}", item.trim())))
            });
        let present = self.presented_frames;
        let storages: Vec<u64> = written
            .iter()
            .map(|key| self.texture_storage(*key).unwrap_or(0))
            .collect();
        let backend = self.gpu.as_mut().unwrap();
        for (index, &key) in written.iter().enumerate() {
            // The (level, layer) a draw rendered into (level 0, layer 0
            // otherwise).
            let (level, layer) = places.get(index).copied().unwrap_or((0, 0));
            // `sampled` in the list: the targets traced draws sample;
            // `@<storage hex>`: the target over that memory.
            if keys != "all"
                && !keys.split(',').any(|item| {
                    item.trim() == format!("{key:x}")
                        || item.trim() == format!("@{:x}", storages[index])
                        || (item.trim() == "sampled"
                            && (traced_write || what.starts_with("sampled by")))
                })
            {
                continue;
            }
            let Some(target) = backend.renderer.existing_target(key) else {
                continue;
            };
            let (width, height, format) = (target.width, target.height, target.format);
            let (width, height) = ((width >> level).max(1), (height >> level).max(1));
            let depth = target.shape.depth();
            backend.renderer.flush()?;
            // A depth target past 4096² (a 12288² shadow map is 2.4 GB as
            // RGBA f32): only the requested rectangles, read as raw depth.
            if echora_gpu::renderer::is_depth(format)
                && u64::from(width) * u64::from(height) > 4096 * 4096
            {
                let depth_of = |bytes: &[u8]| -> f32 {
                    match format {
                        vk::Format::D16_UNORM => {
                            f32::from(u16::from_le_bytes([bytes[0], bytes[1]])) / 65535.0
                        }
                        vk::Format::D24_UNORM_S8_UINT | vk::Format::X8_D24_UNORM_PACK32 => {
                            (u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                                & 0xff_ffff) as f32
                                / 16_777_215.0
                        }
                        _ => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                    }
                };
                let size = if format == vk::Format::D16_UNORM {
                    2
                } else {
                    4
                };
                let rects = super::debug_var("ECHORA_TARGET_TRACE_RECT").unwrap_or_default();
                for rect in rects.split(';') {
                    let values: Vec<u32> = rect
                        .split(',')
                        .filter_map(|value| value.trim().parse().ok())
                        .collect();
                    let [x, y, w, h] = values[..] else {
                        continue;
                    };
                    if x + w > width || y + h > height || level != 0 || layer != 0 {
                        continue;
                    }
                    let bytes =
                        backend
                            .renderer
                            .read_target_region_bytes(key, size, Some([x, y, w, h]))?;
                    for (row, line) in bytes.chunks_exact((w * size) as usize).enumerate() {
                        let values: Vec<String> = line
                            .chunks_exact(size as usize)
                            .map(|texel| format!("{:.6}", depth_of(texel)))
                            .collect();
                        eprintln!(
                            "target trace present {present} {what} {key:x} row {} from {x}: {}",
                            y as usize + row,
                            values.join(" ")
                        );
                    }
                }
                if let (Ok(regions), Some(directory)) = (
                    super::debug_var("ECHORA_TARGET_TRACE_PGM"),
                    super::debug_var_os("ECHORA_DUMP_DIR"),
                ) {
                    for region in regions.split(';') {
                        let values: Vec<u32> = region
                            .split(',')
                            .filter_map(|value| value.trim().parse().ok())
                            .collect();
                        let [x, y, w, h, step] = values[..] else {
                            continue;
                        };
                        let step = step.max(1);
                        if x + w > width || y + h > height || level != 0 || layer != 0 {
                            continue;
                        }
                        let (columns, rows) = (w / step, h / step);
                        let mut image = format!("P5\n{columns} {rows}\n65535\n").into_bytes();
                        // Row by row: a whole large map is never held at once.
                        for row in 0..rows {
                            let bytes = backend.renderer.read_target_region_bytes(
                                key,
                                size,
                                Some([x, y + row * step, w, 1]),
                            )?;
                            for column in 0..columns {
                                let at = (column * step * size) as usize;
                                let value = depth_of(&bytes[at..at + size as usize]);
                                let value = (value.clamp(0.0, 1.0) * 65535.0).round() as u16;
                                image.extend_from_slice(&value.to_be_bytes());
                            }
                        }
                        let directory = std::path::Path::new(&directory);
                        let _ = std::fs::create_dir_all(directory);
                        let _ = std::fs::write(
                            directory.join(format!("trace-{key:x}-{present}-{x}-{y}.pgm")),
                            image,
                        );
                    }
                }
                eprintln!(
                    "target trace present {present} {what} wrote {key:x} level {level} layer {layer} {width}x{height} {format:?}: too large for a full readback (rectangles only)"
                );
                continue;
            }
            let texels = match backend.renderer.read_target_slice(key, level, layer) {
                Ok(texels) => texels,
                Err(error) => {
                    eprintln!(
                        "target trace present {present} {what} wrote {key:x} level {level} layer {layer} {width}x{height} {format:?}: not read back: {error}"
                    );
                    continue;
                }
            };
            // A volume: also the mean first channel of a few slices
            // (the trace's other figures are slice 0's).
            let slices = if depth > 1 {
                let mut means = Vec::new();
                for slice in [1, depth / 8, depth / 2, depth - 1] {
                    let Ok(texels) = backend.renderer.read_target_slice(key, 0, slice) else {
                        continue;
                    };
                    let sum: f64 = texels.iter().map(|texel| f64::from(texel[0])).sum();
                    means.push(format!("{slice}:{:.4}", sum / texels.len().max(1) as f64));
                }
                format!(" depth {depth} slices {}", means.join(" "))
            } else {
                String::new()
            };
            // ECHORA_TARGET_TRACE_RECT=<x>,<y>,<w>,<h>[;...] (texels): also
            // those rectangles' first channels, row by row, in targets that
            // hold them (a shadow map's texels around a lookup).
            if let Ok(rects) = super::debug_var("ECHORA_TARGET_TRACE_RECT") {
                for rect in rects.split(';') {
                    let values: Vec<usize> = rect
                        .split(',')
                        .filter_map(|value| value.trim().parse().ok())
                        .collect();
                    let [x, y, w, h] = values[..] else {
                        continue;
                    };
                    if x + w > width as usize || y + h > height as usize {
                        continue;
                    }
                    for row in y..y + h {
                        let line: Vec<String> = (x..x + w)
                            .map(|column| {
                                format!("{:.6}", texels[row * width as usize + column][0])
                            })
                            .collect();
                        eprintln!(
                            "target trace present {present} {what} {key:x} row {row} from {x}: {}",
                            line.join(" ")
                        );
                    }
                }
            }
            // ECHORA_TARGET_TRACE_PGM=<x>,<y>,<w>,<h>,<step>[;...] with
            // ECHORA_DUMP_DIR: those regions' first channels (every step-th
            // texel, 0..1 as 0..65535) as 16-bit PGM images,
            // trace-<key>-<present>-<x>-<y>.pgm (a shadow map's casters).
            if let (Ok(regions), Some(directory)) = (
                super::debug_var("ECHORA_TARGET_TRACE_PGM"),
                super::debug_var_os("ECHORA_DUMP_DIR"),
            ) {
                for region in regions.split(';') {
                    let values: Vec<usize> = region
                        .split(',')
                        .filter_map(|value| value.trim().parse().ok())
                        .collect();
                    let [x, y, w, h, step] = values[..] else {
                        continue;
                    };
                    let step = step.max(1);
                    if x + w > width as usize || y + h > height as usize {
                        continue;
                    }
                    let (columns, rows) = (w / step, h / step);
                    let mut image = format!("P5\n{columns} {rows}\n65535\n").into_bytes();
                    for row in 0..rows {
                        for column in 0..columns {
                            let texel =
                                texels[(y + row * step) * width as usize + x + column * step][0];
                            let value = (texel.clamp(0.0, 1.0) * 65535.0).round() as u16;
                            image.extend_from_slice(&value.to_be_bytes());
                        }
                    }
                    let directory = std::path::Path::new(&directory);
                    let _ = std::fs::create_dir_all(directory);
                    let _ = std::fs::write(
                        directory.join(format!("trace-{key:x}-{present}-{x}-{y}.pgm")),
                        image,
                    );
                }
            }
            let count = texels.len().max(1) as f64;
            let nonfinite = texels
                .iter()
                .filter(|texel| texel.iter().any(|part| !part.is_finite()))
                .count();
            let mut mean = [0f64; 4];
            for texel in texels
                .iter()
                .filter(|texel| texel.iter().all(|part| part.is_finite()))
            {
                for (sum, part) in mean.iter_mut().zip(texel) {
                    *sum += f64::from(*part) / count;
                }
            }
            // ECHORA_TARGET_TRACE_PIXEL=<x>,<y> (fractions of the width and
            // height): also the texel there, the same place in targets of
            // every size (follows one point of the picture through passes).
            let pixel = super::debug_var("ECHORA_TARGET_TRACE_PIXEL")
                .ok()
                .and_then(|value| {
                    let (x, y) = value.split_once(',')?;
                    Some((x.parse::<f64>().ok()?, y.parse::<f64>().ok()?))
                })
                .and_then(|(x, y)| {
                    let column = ((x * f64::from(width)) as usize).min(width as usize - 1);
                    let row = ((y * f64::from(height)) as usize).min(height as usize - 1);
                    texels.get(row * width as usize + column)
                })
                .map_or(String::new(), |texel| format!(" pixel {texel:?}"));
            eprintln!(
                "target trace present {present} {what} wrote {key:x} level {level} layer {layer} {width}x{height} {format:?} @{:x}: mean {:.4} {:.4} {:.4} {:.4}, {nonfinite} not finite{pixel}{slices}",
                storages[index], mean[0], mean[1], mean[2], mean[3]
            );
        }
        Ok(())
    }

    /// Pool sharing at creation needs the machine's checked memory mappings.
    pub(crate) fn share_pools_at_init(&self) -> bool {
        self.gpu
            .as_ref()
            .is_some_and(|backend| backend.renderer.gpu.dma_buf_import.is_some())
            && super::debug_var_os("ECHORA_SHARE_AT_INIT").is_none_or(|value| value != "0")
    }

    /// Record file offsets while the guest page table is accessible.
    pub(super) fn share_new_pools(&mut self, core: &Guest) {
        // ECHORA_POOL_LOG (debugging): every 300th present, the memory
        // pools a GPU page table would cover: count, bytes by CPU access
        // (uncached, cached, none) and the GPU address range.
        if super::debug_var_os("ECHORA_POOL_LOG").is_some()
            && self.presented_frames.is_multiple_of(300)
        {
            let (mut count, mut bytes, mut low, mut high) = (0u64, [0u64; 3], u64::MAX, 0u64);
            for pool in self
                .objects
                .values()
                .filter(|object| object.kind == "MemoryPool")
            {
                let Some(storage) = pool.builder.get("Storage") else {
                    continue;
                };
                let flags = pool.builder.get("Flags").map_or(0x21, |flags| flags.x[0]);
                let class = if flags & 2 != 0 {
                    0
                } else if flags & 4 != 0 {
                    1
                } else {
                    2
                };
                count += 1;
                bytes[class] += storage.x[1];
                if let Some(gpu) = pool.state.get("GpuAddress").map(|address| address.x[0]) {
                    low = low.min(gpu);
                    high = high.max(gpu + storage.x[1]);
                }
            }
            eprintln!(
                "pools present {}: {count} pools, uncached {} MiB, cached {} MiB, gpu-only {} MiB, gpu {low:#x}..{high:#x} ({} MiB span)",
                self.presented_frames,
                bytes[0] >> 20,
                bytes[1] >> 20,
                bytes[2] >> 20,
                high.saturating_sub(low) >> 20
            );
        }
        let Some(backend) = self.gpu.as_ref() else {
            return;
        };
        if backend.renderer.gpu.dma_buf_import.is_none() {
            self.new_pools.clear();
            return;
        }
        // ECHORA_POOL_TRACE=<guest base> (debugging): that pool's sharing,
        // at each present and each page table build.
        let traced = super::debug_var("ECHORA_POOL_TRACE")
            .ok()
            .and_then(|value| u64::from_str_radix(value.trim_start_matches("0x"), 16).ok());
        if let Some(traced) = traced {
            let object = self.objects.values().find(|object| {
                object.kind == "MemoryPool"
                    && object.builder.get("Storage").map(|storage| storage.x[0]) == Some(traced)
            });
            eprintln!(
                "pool trace present {}: object {}, storage {:x?}, recorded {:x?}, pieces {}, whole span {:x?}",
                self.presented_frames,
                object.is_some(),
                object
                    .and_then(|object| object.builder.get("Storage"))
                    .map(|storage| (storage.x[0], storage.x[1])),
                backend.shared_pools.get(&traced),
                backend.shared_pieces.contains_key(&traced),
                object
                    .and_then(|object| object.builder.get("Storage"))
                    .and_then(|storage| core.memory.shared_span(storage.x[0], storage.x[1])),
            );
        }
        // Replay views cannot inspect file offsets. Leave the requests
        // queued for the next call under the machine lock.
        if !core.memory.can_share() {
            return;
        }
        let scanned = std::time::Instant::now();
        let backend = self.gpu.as_mut().unwrap();
        backend.stat("stat: pools scanned", self.new_pools.len() as u64);
        // Test coverage as each request is published. Multiple owners can
        // arrive together, and their order must never shorten a live share.
        for address in self.new_pools.drain(..) {
            let Some(storage) = self
                .objects
                .get(&address)
                .filter(|pool| pool.kind == "MemoryPool")
                .and_then(|pool| pool.builder.get("Storage"))
            else {
                continue;
            };
            let [base, size, ..] = storage.x;
            if base == 0 || size == 0 {
                continue;
            }
            if let Some(previous) = backend.pool_shares.get(&base) {
                if previous.size >= size {
                    if previous.size > size {
                        backend.stat("stat: shorter pool aliases covered", 1);
                    }
                    continue;
                }
                backend.stat("stat: pool shares extended", 1);
            }
            backend.stat("stat: pools tried for sharing", 1);
            if let Some((file, offset)) = core.memory.shared_span(base, size) {
                backend.stat("stat: pools shared whole", 1);
                backend.shared_pieces.remove(&base);
                backend.shared_pools.insert(base, (size, file, offset));
                backend.record_pool_share(base, size);
                continue;
            }
            // Page by page: runs of pages whose backing follows on.
            use echora_shader_abi::PAGE_SIZE;
            let mut pieces: Vec<(u64, u64, i32, u64)> = Vec::new();
            let mut offset = 0;
            while offset < size {
                let length = (size - offset).min(PAGE_SIZE);
                if let Some((file, at)) = core.memory.shared_span(base + offset, length) {
                    match pieces.last_mut() {
                        Some(last)
                            if last.2 == file
                                && last.0 + last.1 == offset
                                && last.3 + last.1 == at =>
                        {
                            last.1 += length;
                        }
                        _ => pieces.push((offset, length, file, at)),
                    }
                }
                offset += length;
            }
            backend.stat("stat: pools shared in pieces", 1);
            backend.shared_pools.remove(&base);
            backend.shared_pieces.insert(base, pieces);
            backend.record_pool_share(base, size);
        }
        backend.stat(
            "stat: present us processing new pools",
            scanned.elapsed().as_micros() as u64,
        );
    }

    /// The file bytes that back a guest range represented by one known
    /// in-place span. Comparing file offsets covers aliases of those pages.
    fn shared_guest_range(&self, guest: u64, length: u64) -> Option<SharedRange> {
        self.shared_guest_index()?.range(guest, length)
    }

    fn shared_guest_index(&self) -> Option<std::cell::RefMut<'_, GuestFileIndex>> {
        let backend = self.gpu.as_ref()?;
        let mut index = backend.shared_guest_index.borrow_mut();
        if index.generation != backend.share_generation {
            let whole = backend
                .shared_pools
                .iter()
                .map(|(&base, &(length, file, offset))| (base, length, file, offset));
            let pieces = backend.shared_pieces.iter().flat_map(|(&base, spans)| {
                spans
                    .iter()
                    .map(move |&(at, length, file, offset)| (base + at, length, file, offset))
            });
            let walks = index.walks.get();
            *index = GuestFileIndex::new(backend.share_generation, whole.chain(pieces));
            index.walks.set(walks);
        }
        Some(index)
    }

    /// Match the bound page table to the guest file before relying on
    /// shared memory. The same guest range can also have a separate
    /// device-local buffer whose writes must be copied back.
    fn shared_table_range(&self, gpu: u64, guest: u64, length: u64) -> Option<SharedRange> {
        use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE};
        let backend = self.gpu.as_ref()?;
        let (key, table) = backend.page_table?;
        if key != (backend.share_generation, self.pool_epoch) {
            return None;
        }
        let shared = self.shared_guest_range(guest, length)?;
        let entries = backend.renderer.page_table_entries();
        let mut done = 0;
        while done < length {
            let address = gpu.checked_add(done)?;
            let page = (address >> PAGE_SHIFT).checked_sub(u64::from(table.first_page))?;
            let inside = address & (PAGE_SIZE - 1);
            let device = *entries.get(usize::try_from(page).ok()?)?;
            let bytes = (length - done).min(PAGE_SIZE - inside);
            if device == 0
                || !backend.renderer.shares_device_range(
                    shared.file,
                    shared.start + done,
                    bytes,
                    device + inside,
                )
            {
                return None;
            }
            done += bytes;
        }
        Some(shared)
    }

    /// Bound writes to shared guest memory, first using the dispatch's
    /// invocation counts, then the full ranges of its uniform pointers.
    fn compute_shared_writes(
        &self,
        stage: &Arc<Translated>,
        groups: Option<[u32; 3]>,
        mut constant: impl FnMut(u8, u16) -> Option<u32>,
    ) -> Option<BoundedWrites> {
        let backend = self.gpu.as_ref()?;
        let key = Arc::as_ptr(stage) as usize;
        if let Some(groups) = groups
            && let Some((plan, local)) = backend.global_writes.get(&key)
            && let Some(exact) = plan.intervals(groups, *local, &mut constant)
            && let Some(shared) = exact
                .into_iter()
                .map(|range| {
                    let length = range.end - range.start;
                    let guest = self.gpu_to_guest(range.start, length).ok()?;
                    self.shared_table_range(range.start, guest, length)
                })
                .collect::<Option<Vec<_>>>()
        {
            return Some(shared.into());
        }

        let ranges = backend.uniform_writes.get(&key)?.intervals(constant)?;
        self.project_uniform_writes(ranges)
    }

    /// Each writing stage must supply a plan and all its pointer words.
    /// Read only the bytes captured for this draw, after storage addresses
    /// and other driver constants have been patched. In particular, do not
    /// read through an in-flight uniform binding on the CPU.
    fn draw_shared_writes(
        &self,
        stages: &[Arc<Translated>],
        uniforms: &echora_gpu::FastMap<(usize, u32), Vec<u8>>,
        table: u64,
    ) -> Option<BoundedWrites> {
        let backend = self.gpu.as_ref()?;
        if backend.page_table?.1.address != table {
            return None;
        }
        let mut ranges = Vec::new();
        for (index, stage) in stages.iter().enumerate() {
            if !stage.may_write_page_table() {
                continue;
            }
            let key = Arc::as_ptr(stage) as usize;
            let plan = backend.uniform_writes.get(&key)?;
            ranges.extend(plan.intervals(|bank, offset| {
                let binding = uniform_binding(stage, u32::from(bank))?;
                let bytes = uniforms.get(&(index, binding))?;
                shader_word(bytes, usize::from(offset))
            })?);
        }
        if ranges.is_empty() {
            return None;
        }
        self.project_uniform_writes(ranges)
    }

    fn project_uniform_writes(
        &self,
        mut virtual_ranges: Vec<std::ops::Range<u64>>,
    ) -> Option<BoundedWrites> {
        let backend = self.gpu.as_ref()?;
        let (stamp, _) = backend.page_table?;
        if stamp != (backend.share_generation, self.pool_epoch) {
            return None;
        }
        merge_ranges(&mut virtual_ranges);
        let built = backend.page_build.as_ref()?;
        let mapping = backend.shared_page_mapping(built)?;
        if writer_ranges::FilePageIndex::benefits_from_lookup(mapping, &virtual_ranges)
            && let Some(index) = built
                .file_page_index
                .get_or_init(|| writer_ranges::FilePageIndex::new(mapping).map(Arc::new))
                .as_ref()
        {
            let indexed = vec![IndexedWrites {
                index: index.clone(),
                ranges: virtual_ranges.clone(),
            }];
            return Some(BoundedWrites {
                shared: Vec::new(),
                indexed,
                virtual_ranges,
            });
        }
        Some(BoundedWrites {
            shared: backend.project_shared_writes(&virtual_ranges)?,
            indexed: Vec::new(),
            virtual_ranges,
        })
    }

    /// The buffer and offset that share `length` guest bytes at `guest` with
    /// the GPU in place, when they lie in a shared memory pool, or in one
    /// piece of a pool shared in pieces, and the span imports; None
    /// otherwise (the caller copies).
    fn shared_binding(
        &mut self,
        guest: u64,
        length: u64,
    ) -> Result<Option<(vk::Buffer, u64)>, String> {
        Ok(self
            .shared_input(guest, length)?
            .map(|(buffer, offset, _)| (buffer, offset)))
    }

    /// Keep the exact file range paired with the imported buffer. The
    /// command may land in a later submission than this import.
    fn shared_input(
        &mut self,
        guest: u64,
        length: u64,
    ) -> Result<Option<(vk::Buffer, u64, SharedRange)>, String> {
        let Some(range) = self.shared_guest_range(guest, length) else {
            return Ok(None);
        };
        self.gpu
            .as_mut()
            .unwrap()
            .renderer
            .import_file(range.file, range.start, length)
            .map(|import| import.map(|(buffer, offset)| (buffer, offset, range)))
    }

    /// Where the GPU reads `length` bytes of indirect arguments at guest
    /// `guest` from: the pool's GPU copy when a GPU write through a binding
    /// made it newer there, otherwise guest memory itself, shared in place,
    /// for a CPU-visible pool (what the CPU wrote, and what programs stored
    /// through the page table, which reaches such pools in guest memory and
    /// not their copy: a culling pass's counts were read from the stale
    /// copy, and foliage and particles were not drawn); the copy otherwise.
    fn indirect_arguments(
        &mut self,
        core: &mut Guest,
        guest: u64,
        length: u64,
        on_shared: impl FnOnce(SharedRange),
    ) -> Result<Option<(vk::Buffer, u64)>, String> {
        let range = guest..guest + length;
        // A storage binding may have written to a temporary GPU buffer.
        // Its results must reach guest memory before choosing an argument
        // source, for draws and dispatches alike.
        self.resolve_copies(core, Some(range.clone()))?;
        let copy_newer = self.gpu.as_ref().unwrap().resident.values().any(|pool| {
            pool.contains(guest)
                && pool
                    .gpu_dirty
                    .iter()
                    .any(|dirty| dirty.start < range.end && range.start < dirty.end)
        });
        if !copy_newer {
            if let Some((buffer, offset, span)) = self.shared_input(guest, length)? {
                on_shared(span);
                self.gpu
                    .as_mut()
                    .unwrap()
                    .stat("stat: indirect arguments read in place", 1);
                return Ok(Some((buffer, offset)));
            }
        }
        self.resident_pool_binding(core, guest, length)
    }

    /// The device buffer and offset for `length` storage bytes at guest
    /// `guest`: their memory pool, mirrored on the GPU (created and filled
    /// on first use, with the ranges the CPU changed since uploaded first).
    /// `None` outside a pool with storage of its own.
    fn resident_pool_binding(
        &mut self,
        core: &mut Guest,
        guest: u64,
        length: u64,
    ) -> Result<Option<(vk::Buffer, u64)>, String> {
        self.resident_pool_binding_for(core, guest, length, false)
    }

    /// `resident_pool_binding` for GPU work that writes all `length` bytes
    /// before anything reads them (a counter report) when `overwritten`:
    /// the guest's bytes there are neither stored back nor uploaded first.
    fn resident_pool_binding_for(
        &mut self,
        core: &mut Guest,
        guest: u64,
        length: u64,
        overwritten: bool,
    ) -> Result<Option<(vk::Buffer, u64)>, String> {
        // A pool already mirrored first (no scan of every NVN object); a
        // pool finalized since is dropped with its buffer key reused only
        // by a pool at the same address and size.
        let known = self
            .gpu
            .as_ref()
            .unwrap()
            .resident
            .values()
            .find(|pool| pool.base <= guest && guest + length <= pool.base + pool.size)
            .map(|pool| {
                let flags = if pool.uncached {
                    2
                } else if pool.host_visible {
                    4
                } else {
                    0
                };
                (pool.base, pool.size, flags)
            });
        let Some((base, size, flags)) = known.or_else(|| {
            self.memory_pools
                .iter()
                .filter_map(|(&address, &known)| {
                    let pool = self.pool_allocation(address, known)?;
                    Some((pool.storage, pool.size, pool.flags))
                })
                .find(|&(base, size, _)| {
                    base != 0 && base <= guest && guest + length <= base + size
                })
        }) else {
            return Ok(None);
        };
        self.bind_resident_allocation(core, guest, length, overwritten, (base, size, flags))
            .map(Some)
    }

    fn bind_resident_allocation(
        &mut self,
        core: &mut Guest,
        guest: u64,
        length: u64,
        overwritten: bool,
        (base, size, flags): (u64, u64, u64),
    ) -> Result<(vk::Buffer, u64), String> {
        // A CPU-uncached pool is coherent on the console: the CPU writes it
        // without flushing (a list it builds for a GPU pass to walk). Its
        // copy here takes the CPU's bytes for the bound range before each
        // binding, after any GPU-newer bytes there are stored back.
        let uncached = flags & 2 != 0 && flags & 4 == 0;
        // A range the GPU wrote last and the CPU has not read back since
        // (an occlusion report a condition reads) is newest in the GPU
        // copy already: neither copied back nor uploaded over again (each
        // round trip is a submission and a wait, hundreds a frame).
        let gpu_newer = uncached
            && !overwritten
            && self
                .gpu
                .as_ref()
                .unwrap()
                .resident
                .get(&base)
                .is_some_and(|pool| {
                    let at = pool.gpu_dirty.partition_point(|dirty| dirty.end <= guest);
                    pool.gpu_dirty
                        .get(at)
                        .is_some_and(|dirty| dirty.start <= guest && guest + length <= dirty.end)
                });
        if uncached && !gpu_newer && !overwritten {
            self.resolve_resident(core, Some(guest..guest + length))?;
        }
        let extent = self
            .indexed_pool_ranges()
            .resident_extents
            .get(&base)
            .copied();
        let backend = self.gpu.as_mut().unwrap();
        // A shader can address the whole final page of a private pool
        // through its device address. Keep the guest bounds exact while
        // providing storage for every byte advertised by map_pool_pages.
        let capacity = if flags & 6 == 0 || extent.is_some() {
            size.max(extent.unwrap_or(0))
                .checked_next_multiple_of(echora_shader_abi::PAGE_SIZE)
                .ok_or("resident pool page rounding overflows")?
        } else {
            size
        };
        if flags & 6 == 0 && extent.is_some_and(|bytes| bytes > size) {
            backend.stat("stat: private bindings reserving a larger alias", 1);
        }
        let mut extended = false;
        let (buffer, created) = if extent.is_some() && backend.resident.contains_key(&base) {
            (backend.renderer.reserve_resident(base, capacity)?, false)
        } else {
            backend.renderer.resident_buffer(base, capacity)?
        };
        if created {
            backend.addressed_mirrors.remove(&base);
            backend.mapped_reports.remove(&base);
        }
        // A larger alias using the same reservation must keep GPU writes
        // to the existing prefix. Only the new tail needs an initial copy.
        if !created
            && extent.is_some()
            && let Some(pool) = backend.resident.get_mut(&base)
        {
            if pool.size < size {
                extended = true;
                add_range(&mut pool.guest_dirty, base + pool.size..base + size);
                pool.size = size;
            }
            pool.host_visible |= flags & 6 != 0;
            pool.uncached |= uncached;
        }
        let refresh = created
            || backend
                .resident
                .get(&base)
                .is_none_or(|pool| pool.size != size && extent.is_none());
        if (refresh || extended)
            && capacity > size
            && !size.is_multiple_of(echora_shader_abi::PAGE_SIZE)
        {
            // A shorter replacement may reuse the previous pool's last
            // page. Keep the final guest bytes intact at unaligned ends.
            let padding = size.next_multiple_of(echora_shader_abi::PAGE_SIZE) - size;
            backend
                .renderer
                .upload_resident_with(base, size, padding, |_, bytes| bytes.fill(0))?;
            backend.stat("stat: private pool padding bytes", padding);
        }
        let pool = backend
            .resident
            .entry(base)
            .or_insert_with(|| ResidentPool {
                base,
                size,
                uncached: flags & 2 != 0,
                host_visible: flags & 6 != 0,
                reports: Default::default(),
                guest_dirty: Vec::new(),
                gpu_dirty: Vec::new(),
            });
        let mut dropped_dirty = false;
        if refresh {
            dropped_dirty = !pool.gpu_dirty.is_empty();
            *pool = ResidentPool {
                base,
                size,
                uncached: flags & 2 != 0,
                host_visible: flags & 6 != 0,
                reports: Default::default(),
                guest_dirty: vec![base..base + size],
                gpu_dirty: Vec::new(),
            };
        }
        // Its GPU-dirty ranges went with the old mirror: the index rebuilds.
        if dropped_dirty {
            backend.dirty_removals += 1;
        }
        if overwritten {
            remove_range(&mut pool.guest_dirty, guest..guest + length);
            // A host-visible report overwrites the whole binding. We just
            // removed exactly the bytes that an upload would consider.
            // Private mirrors still need the rest of the pool uploaded.
            if flags & 6 != 0 {
                return Ok((buffer, guest - base));
            }
        } else if uncached && !gpu_newer {
            add_range(&mut pool.guest_dirty, guest..guest + length);
        }
        // Only what this binding can read goes up; the pool's other dirty
        // ranges wait for a binding over them (a 16-byte report used to
        // bring up everything flushed anywhere in its pool).
        // A GPU-only pool (the page table reaches it through this copy, not
        // through guest memory) takes all of them, as before.
        let bound = if flags & 6 == 0 {
            base..base + size
        } else {
            guest..guest + length
        };
        let uploads = ranges_within(&pool.guest_dirty, bound.clone());
        if !uploads.is_empty() {
            remove_range(&mut pool.guest_dirty, bound);
        }
        for range in uploads {
            let length = range.end - range.start;
            let backend = self.gpu.as_mut().unwrap();
            backend.stat("stat: dispatch storage bytes", length);
            backend
                .resident
                .get_mut(&base)
                .unwrap()
                .forget_reports(range.clone());
            // Guest bytes go straight into the staging ring.
            backend.renderer.upload_resident_with(
                base,
                range.start - base,
                length,
                |done, piece| {
                    read_storage_into(core, range.start + done, piece);
                },
            )?;
        }
        Ok((buffer, guest - base))
    }

    /// ResetCounter(SAMPLES_PASSED) on the GPU (`Renderer::samples_reset`).
    pub(super) fn gpu_samples_reset(&mut self) -> Result<(), String> {
        self.gpu.as_mut().unwrap().renderer.samples_reset()
    }

    /// ReportCounter(SAMPLES_PASSED, `address`) on the GPU, into the device
    /// copy of the resident pool holding the address (later CPU reads of
    /// it store that back). False when no pool holds it.
    pub(super) fn gpu_samples_report(
        &mut self,
        core: &mut Guest,
        address: u64,
        timestamp: u64,
    ) -> Result<bool, String> {
        let guest = self.gpu_to_guest(address, 16)?;
        // The report writes all 16 bytes (the count and the timestamp).
        let Some((buffer, offset)) = self.resident_pool_binding_for(core, guest, 16, true)? else {
            return Ok(false);
        };
        let backend = self.gpu.as_mut().unwrap();
        let base = guest - offset;
        let pool = backend.resident.get_mut(&base).unwrap();
        let track = pool.host_visible
            && !backend.addressed_mirrors.contains(&base)
            && guest.is_multiple_of(16);
        let group = if !pool.host_visible {
            "stat: samples on private mirror"
        } else if !track {
            "stat: samples ineligible"
        } else {
            "stat: samples tracked"
        };
        if track {
            if let Some(id) = backend
                .renderer
                .tracked_sample_report(buffer, offset, timestamp)?
            {
                // An aligned report can overlap only the entry at its
                // own address. Replace that entry in one lookup.
                if pool.reports.len() >= 65536 && !pool.reports.contains_key(&guest) {
                    pool.reports.clear();
                }
                pool.reports.insert(guest, (id, timestamp));
            } else {
                pool.reports.remove(&guest);
            }
        } else {
            pool.forget_reports(guest..guest + 16);
            backend.renderer.samples_report(buffer, offset, timestamp)?;
            if backend.addressed_mirrors.contains(&base) {
                backend.mapped_reports.insert(base);
            }
        }
        add_range(&mut pool.gpu_dirty, guest..guest + 16);
        // A removal makes the combined index stale. Its next reader
        // rebuilds from every pool, including this report.
        let (stamp, ranges) = backend.dirty_index.get_mut();
        if *stamp == backend.dirty_removals {
            add_range(ranges, guest..guest + 16);
        }
        backend.gpu_writes += 1;
        backend.stat(group, 1);
        backend.samples_reports.insert(address);
        Ok(true)
    }

    /// SetRenderEnableConditional(`mode`, `address`) on the GPU when the
    /// counters can be read in GPU order. A sample report compared with a
    /// known zero can gate rendering directly. For a pending comparison
    /// word, keep the result of comparing the two 64-bit counters once.
    /// Returns false when the CPU must evaluate the condition.
    pub(super) fn gpu_condition(
        &mut self,
        core: &mut Guest,
        mode: u64,
        address: u64,
    ) -> Result<bool, String> {
        self.gpu.as_mut().unwrap().rejected_sample = None;
        // Compared on the GPU when it was set (this queue's state again
        // after another's, or after a replay): the outcome it had then, as
        // the console evaluates a condition once, where it is set.
        if let Some(outcome) = self.render.word_condition
            && (outcome.mode, outcome.address) == (mode, address)
        {
            let backend = self.gpu.as_mut().unwrap();
            if backend.renderer.word_outcome_held(outcome.made) {
                backend
                    .renderer
                    .set_condition(Some((outcome.buffer, outcome.offset, false)));
                backend.stat("stat: word conditions restored", 1);
                return Ok(true);
            }
            backend.stat("stat: word conditions compared again: slot reused", 1);
        }
        self.render.word_condition = None;
        // Why a condition is left to the CPU, counted.
        let mut why = {
            let backend = self.gpu.as_ref().unwrap();
            let second = address.wrapping_add(16);
            if mode > 1 {
                "stat: CPU conditions: mode above 1"
            } else if !backend.renderer.supports_conditions() {
                "stat: CPU conditions: unsupported"
            } else if !backend.samples_reports.contains(&address) {
                // Written by other work, or by the CPU.
                if self.gpu_to_guest(address, 8).is_ok_and(|guest| {
                    self.draw_input_write_serial(guest..guest + 8)
                        .is_some_and(|serial| serial > backend.renderer.completed_serial())
                }) {
                    "stat: CPU conditions: word GPU work is writing"
                } else {
                    "stat: CPU conditions: word not a samples report"
                }
            } else if backend.samples_reports.contains(&second) {
                "stat: CPU conditions: two samples reports compared"
            } else {
                "stat: CPU conditions: not a lone samples report"
            }
        };
        if let Some(other) = self.conditional_comparison_address(mode, address)? {
            let serial = self.draw_input_write_serial(other..other + 8).unwrap_or(0);
            if let Some((report, comparand)) =
                self.pending_sample_comparison(address, other, serial)?
                && let Some(bound) = self.resident_pool_binding(core, report, 8)?
                && let Some(outcome) = self.gpu.as_mut().unwrap().renderer.condition_on_word(
                    bound,
                    comparand,
                    mode == 0,
                )?
            {
                self.gpu
                    .as_mut()
                    .unwrap()
                    .stat("stat: sample reports compared with pending words", 1);
                self.record_word_read(other);
                self.use_word_condition(mode, address, outcome);
                return Ok(true);
            }
            self.resolve_draw_input(core, other, 8)?;
            why = "stat: CPU conditions: comparison word nonzero";
            if core
                .memory
                .read_u64(other)
                .map_err(|trap| format!("{trap:?}"))?
                == 0
            {
                let guest = self.gpu_to_guest(address, 8)?;
                if let Some((buffer, offset)) = self.resident_pool_binding(core, guest, 8)? {
                    let backend = self.gpu.as_mut().unwrap();
                    let base = guest - offset;
                    let report = backend.resident[&base]
                        .reports
                        .get(&guest)
                        .map(|&(id, _)| id);
                    if backend
                        .renderer
                        .set_sample_condition(buffer, offset, mode == 0, report)
                    {
                        backend.rejected_sample = report.map(|id| (base, guest, id));
                        backend.stat("stat: sample condition known false", 1);
                    } else if report.is_none() {
                        backend.stat("stat: sample condition untracked", 1);
                    } else {
                        backend.stat("stat: sample condition on GPU", 1);
                    }
                    return Ok(true);
                }
                why = "stat: CPU conditions: report not in a resident pool";
            }
        }
        if why == "stat: CPU conditions: word GPU work is writing"
            && let Some(outcome) = self.gpu_word_condition(core, mode, address)?
        {
            self.use_word_condition(mode, address, outcome);
            return Ok(true);
        }
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat(why, 1);
        }
        self.gpu_clear_condition();
        Ok(false)
    }

    /// The comparison shader is a reader just like an in-place uniform.
    /// A later CPU-side queue write can otherwise race the comparison.
    fn record_word_read(&mut self, guest: u64) {
        let span = self
            .shared_guest_range(guest, 8)
            .expect("shared word was just bound");
        let backend = self.gpu.as_mut().unwrap();
        backend.queue_reads.record(
            backend.renderer.completed_serial(),
            backend.renderer.recorded_serial(),
            &[span],
        );
    }

    fn use_word_condition(&mut self, mode: u64, address: u64, outcome: (vk::Buffer, u64)) {
        let renderer = &mut self.gpu.as_mut().unwrap().renderer;
        self.render.word_condition = Some(WordOutcome {
            mode,
            address,
            buffer: outcome.0,
            offset: outcome.1,
            made: renderer.word_conditions_made() - 1,
        });
        renderer.set_condition(Some((outcome.0, outcome.1, false)));
    }

    /// Replay preflight and execution must agree on whether the CPU needs
    /// to wait. Only use the resident report while all eight bytes are
    /// newer there. The other word must already be accessible in place,
    /// with no storage or resident results to copy back first.
    fn pending_sample_comparison(
        &mut self,
        address: u64,
        other: u64,
        serial: u64,
    ) -> Result<Option<(u64, echora_gpu::condition::Comparand)>, String> {
        let backend = self.gpu.as_ref().unwrap();
        if serial <= backend.renderer.completed_serial()
            || !Self::gpu_word_conditions()
            || !backend.renderer.gpu.buffer_device_address
        {
            return Ok(None);
        }
        let report = self.gpu_to_guest(address, 8)?;
        let Some(pool) = backend
            .resident
            .values()
            .find(|pool| pool.base <= report && report + 8 <= pool.base + pool.size)
        else {
            return Ok(None);
        };
        if !(report - pool.base).is_multiple_of(4)
            || !pool
                .gpu_dirty
                .iter()
                .any(|span| span.start <= report && report + 8 <= span.end)
            || self.gpu_writes_pending(&(other..other + 8))
        {
            return Ok(None);
        }
        Ok(self
            .shared_binding(other, 8)?
            .filter(|&(_, offset)| offset.is_multiple_of(4))
            .map(|(buffer, offset)| {
                (
                    report,
                    echora_gpu::condition::Comparand::Word(buffer, offset),
                )
            }))
    }

    fn gpu_word_conditions() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            super::debug_var_os("ECHORA_GPU_WORD_CONDITIONS").is_none_or(|value| value != "0")
        })
    }

    /// A condition on a counter word GPU work is still writing (mode 0:
    /// rendering holds while it equals the word 16 bytes on, mode 1 while
    /// they differ), compared on the GPU after that work
    /// (`Renderer::condition_on_word`) instead of waiting for it to read
    /// the word on the CPU: where the word is shared with the GPU in place,
    /// and so is the other word if GPU work writes it too (else its value
    /// is the CPU's). The word the condition reads, or None (the CPU
    /// compares them).
    /// ECHORA_GPU_WORD_CONDITIONS=0 (debugging): the CPU always does.
    fn gpu_word_condition(
        &mut self,
        core: &mut Guest,
        mode: u64,
        address: u64,
    ) -> Result<Option<(vk::Buffer, u64)>, String> {
        if !Self::gpu_word_conditions() {
            return Ok(None);
        }
        let (Ok(word), Ok(other)) = (
            self.gpu_to_guest(address, 8),
            self.gpu_to_guest(address.wrapping_add(16), 8),
        ) else {
            return Ok(None);
        };
        let completed = self.gpu.as_ref().unwrap().renderer.completed_serial();
        let pending = |nvn: &Self, guest: u64| {
            nvn.draw_input_write_serial(guest..guest + 8)
                .is_some_and(|serial| serial > completed)
        };
        // Why the CPU compares them after all, counted.
        let refused = [
            (
                !pending(self, word),
                "stat: word conditions refused: no pending write",
            ),
            (
                self.gpu_writes_pending(&(word..word + 8)),
                "stat: word conditions refused: results to copy into the word",
            ),
            (
                self.gpu_writes_pending(&(other..other + 8)),
                "stat: word conditions refused: results to copy into the other word",
            ),
        ]
        .into_iter()
        .find_map(|(refused, why)| refused.then_some(why));
        if let Some(why) = refused {
            self.gpu.as_mut().unwrap().stat(why, 1);
            return Ok(None);
        }
        let Some(bound) = self
            .shared_binding(word, 8)?
            .filter(|&(_, offset)| offset.is_multiple_of(4))
        else {
            self.gpu
                .as_mut()
                .unwrap()
                .stat("stat: word conditions refused: word not shared", 1);
            return Ok(None);
        };
        let comparand = if pending(self, other) {
            // Written by GPU work too: read where it is, after that work.
            let Some((buffer, offset)) = self
                .shared_binding(other, 8)?
                .filter(|&(_, offset)| offset.is_multiple_of(4))
            else {
                self.gpu
                    .as_mut()
                    .unwrap()
                    .stat("stat: word conditions refused: other word not shared", 1);
                return Ok(None);
            };
            echora_gpu::condition::Comparand::Word(buffer, offset)
        } else {
            // As the CPU holds it (nothing is pending there).
            self.resolve_draw_input(core, other, 8)?;
            echora_gpu::condition::Comparand::Value(
                core.memory
                    .read_u64(other)
                    .map_err(|trap| format!("{trap:?}"))?,
            )
        };
        let other_shared = matches!(comparand, echora_gpu::condition::Comparand::Word(..));
        let outcome =
            self.gpu
                .as_mut()
                .unwrap()
                .renderer
                .condition_on_word(bound, comparand, mode == 0)?;
        if outcome.is_some() {
            self.record_word_read(word);
            if other_shared {
                self.record_word_read(other);
            }
        }
        Ok(outcome)
    }

    /// Guest CPU address of the comparison operand read by `gpu_condition`.
    fn conditional_comparison_address(
        &self,
        mode: u64,
        address: u64,
    ) -> Result<Option<u64>, String> {
        let backend = self.gpu.as_ref().unwrap();
        if mode > 1
            || !backend.renderer.supports_conditions()
            || !backend.samples_reports.contains(&address)
        {
            return Ok(None);
        }
        let second = address.checked_add(16).ok_or("counter address overflows")?;
        if backend.samples_reports.contains(&second) {
            return Ok(None);
        }
        self.gpu_to_guest(second, 8).map(Some)
    }

    /// Predication is still installed on the GPU. Skip recording a draw
    /// only while the same completed report still occupies that word.
    pub(super) fn rejected_sample(&self) -> bool {
        if !self.render.gpu_render_condition {
            return false;
        }
        let Some(backend) = self.gpu.as_ref() else {
            return false;
        };
        let Some((base, guest, id)) = backend.rejected_sample else {
            return false;
        };
        backend
            .resident
            .get(&base)
            .and_then(|p| p.reports.get(&guest))
            .is_some_and(|&(current, _)| current == id)
    }

    /// Rendering is no longer gated on the GPU.
    pub(super) fn gpu_clear_condition(&mut self) {
        if let Some(backend) = self.gpu.as_mut() {
            backend.rejected_sample = None;
            backend.renderer.set_condition(None);
        }
    }

    /// Store deferred dispatch results (storage copied back from the GPU)
    /// that overlap `range` (all of them for `None`).
    fn resolve_copies(
        &mut self,
        core: &mut Guest,
        range: Option<std::ops::Range<u64>>,
    ) -> Result<(), String> {
        let Some(backend) = self.gpu.as_mut() else {
            return Ok(());
        };
        if backend.pending_storage.is_empty() {
            return Ok(());
        }
        if let Some(range) = &range {
            let overlaps = backend
                .pending_storage
                .iter()
                .any(|(_, guest, ..)| guest.start < range.end && range.start < guest.end);
            if !overlaps {
                return Ok(());
            }
        }
        let reason = if range.is_some() {
            "stat: dispatch results stored for a GPU read"
        } else {
            "stat: dispatch results stored at a CPU wait"
        };
        backend.stat(reason, 1);
        if backend.renderer.reads_pending() {
            backend.renderer.flush()?;
        }
        let pending = std::mem::take(&mut backend.pending_storage);
        let ids: Vec<u64> = pending.iter().map(|(token, ..)| *token).collect();
        let mut completed = backend.renderer.take_reads(&ids);
        for (token, guest, binding, program, base) in pending {
            let Some(bytes) = completed.remove(&token) else {
                return Err(format!("dispatch result {token} never completed"));
            };
            if bytes.len() <= 1024 && super::debug_var_os("ECHORA_GPU_FLOW").is_some() {
                let words: Vec<String> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| u32::from_le_bytes(*word).to_string())
                    .collect();
                let line = format!(
                    "flow dispatch {program:016x} stored {binding} @{base:x} [{}]",
                    words.join(" ")
                );
                self.sequence_note(&line);
            }
            self.wait_for_queue_reads(
                "stat: queued read waits before dispatch copy-back",
                guest.clone(),
            )?;
            core.memory
                .write(guest.start, &bytes)
                .map_err(|trap| format!("storing compute results: {trap:?}"))?;
            // Textures over the written memory (a histogram the next pass
            // reads as a texture, say) are checked again before their next
            // use, even within this frame.
            self.gpu_invalidate(guest, None);
        }
        Ok(())
    }

    /// Specialize from the exact constant bytes and image types the draw
    /// will bind, while keeping the discovery shader's resource layout.
    fn graphics_stage_variants(
        &mut self,
        core: &Guest,
        program: &BoundProgram,
        sampled_textures: &[Vec<shader::SampledTexture>],
        fragment_constants: Option<(usize, &[u8])>,
        variants: &mut Vec<Arc<Translated>>,
    ) -> Result<(), String> {
        for (index, (stage, numeric)) in program.stages.iter().zip(sampled_textures).enumerate() {
            let constants = fragment_constants.filter(|&(stage, _)| stage == index);
            if constants.is_none() && numeric.is_empty() {
                continue;
            }
            let (entry, layout) = program.entries[index];
            let specialized = constants.and_then(|(_, bytes)| {
                self.specialize_fragment(
                    core,
                    program.keys.1,
                    stage,
                    entry.x[0],
                    layout,
                    numeric,
                    bytes,
                )
            });
            let variant = match specialized {
                Some(fragment) => fragment,
                None if numeric.is_empty() => continue,
                None => {
                    let (typed, _) =
                        self.translate_graphics_stage(core, entry.x[0], layout, numeric)?;
                    if !same_typed_descriptor_layout(&typed.descriptors, &stage.descriptors) {
                        return Err(
                            "numeric image types changed the graphics descriptor layout".into()
                        );
                    }
                    typed
                }
            };
            if variants.is_empty() {
                variants.extend(program.stages.iter().cloned());
            }
            variants[index] = variant;
        }
        Ok(())
    }

    fn specialize_fragment(
        &mut self,
        core: &Guest,
        key: u64,
        original: &Arc<Translated>,
        address: u64,
        layout: GraphicsStageLayout,
        numeric: &[shader::SampledTexture],
        constants: &[u8],
    ) -> Option<Arc<Translated>> {
        let backend = self.gpu.as_mut()?;
        let targets = backend
            .jump_tables
            .get_mut(&key)?
            .as_mut()?
            .resolve(constants)?;
        let identity = Arc::as_ptr(original) as usize;
        let parts = (identity, numeric, &[][..]);
        if let Some(variant) = backend
            .fragment_jump_variants
            .get(FragmentVariantKey::view(&parts))
        {
            // A changing jump table can keep drawing with the general
            // shader without compiling a new program on every change.
            return (variant.targets == targets)
                .then(|| variant.stage.clone())
                .flatten();
        }
        let stage = self
            .translate_stage(
                core,
                address,
                layout.base,
                layout.previous_stores,
                layout.generic_inputs,
                [0; 5],
                layout.mesh,
                Some(constants),
                numeric,
                &[],
            )
            .ok()
            .filter(|(stage, actual)| {
                *actual == key
                    && stage.stage == original.stage
                    && same_typed_descriptor_layout(&stage.descriptors, &original.descriptors)
                    && stage.spec_constants == original.spec_constants
                    && stage.cbuf_used_sizes == original.cbuf_used_sizes
                    && stage.push_fields == original.push_fields
                    && stage.texture_pool_bindings == original.texture_pool_bindings
                    && stage.loaded_generics == original.loaded_generics
                    && stage.stored_generics == original.stored_generics
                    && stage.stores == original.stores
                    && stage.frag_colors == original.frag_colors
                    && stage.frag_color_components == original.frag_color_components
                    && stage.spirv != original.spirv
            })
            .map(|(stage, _)| stage);
        let backend = self.gpu.as_mut()?;
        if stage.is_some() {
            backend.stat("stat: fragment jump variants", 1);
        }
        backend.fragment_jump_variants.insert(
            FragmentVariantKey::new(identity, numeric, &[]),
            FragmentJumpVariant {
                targets,
                stage: stage.clone(),
            },
        );
        stage
    }

    fn ensure_graphics_program(
        &mut self,
        program: &BoundProgram,
        typed_stages: Option<&[Arc<Translated>]>,
        vertex_fetch: &[echora_shader_abi::VertexAttribute],
    ) -> Result<(GraphicsProgramKey, GraphicsProgramKey), String> {
        let keys = program.keys;
        // The translation identity includes the vertex input types, mesh
        // control state and any outputs the previous stage provides.
        let mut built = program.pipeline;
        for (format, source) in built.vertex_formats.iter_mut().zip(vertex_fetch) {
            if *format != 0 && u32::from(*format) == source.format && source.aligned_components() {
                *format |= echora_shader_abi::VERTEX_FORMAT_ALIGNED;
            }
        }
        if let Some(stages) = typed_stages {
            for (identity, stage) in built.stages.iter_mut().zip(stages) {
                *identity = Arc::as_ptr(stage) as usize;
            }
        }
        let stages = typed_stages.unwrap_or(&program.stages);
        let traced_variant = GraphicsProgramKey {
            traced: true,
            ..built
        };
        let backend = self.gpu.as_mut().unwrap();
        if !backend.programs.contains_key(&built) {
            // ECHORA_VERTEX_TRACE: each traced stage's record buffer (64
            // records of 128 words), its address in the stage's constants.
            let mut specialization = Vec::new();
            for (index, stage) in stages.iter().enumerate() {
                let mut values = Vec::new();
                for constant in &stage.spec_constants {
                    if let echora_shader_abi::SpecMeaning::VertexFormat(location) = constant.meaning
                    {
                        values.push((
                            constant.id,
                            u32::from(built.vertex_formats[usize::from(location)]),
                        ));
                        continue;
                    }
                    // ECHORA_FRAGMENT_TRACE_PIXEL=X,Y (debugging): the
                    // pixel a traced fragment program records (none
                    // without it).
                    if constant.meaning == echora_shader_abi::SpecMeaning::FragmentTracePixel {
                        let pixel = super::debug_var("ECHORA_FRAGMENT_TRACE_PIXEL")
                            .ok()
                            .and_then(|value| {
                                let (x, y) = value.split_once(',')?;
                                Some(
                                    x.trim().parse::<u32>().ok()?
                                        | y.trim().parse::<u32>().ok()? << 16,
                                )
                            })
                            .unwrap_or(u32::MAX);
                        values.push((constant.id, pixel));
                        continue;
                    }
                    // ECHORA_LOOP_TRACE: the stage's loop counters, as a
                    // dispatch's (`draw_loop_trace_key`).
                    if let meaning @ (echora_shader_abi::SpecMeaning::LoopTraceLow
                    | echora_shader_abi::SpecMeaning::LoopTraceHigh) = constant.meaning
                    {
                        let trace = draw_loop_trace_key(keys, index);
                        let address = match backend.loop_traces.get(&trace) {
                            Some(&(_, address, _)) => address,
                            None => {
                                let (buffer, address) = backend.renderer.debug_buffer(64 << 10)?;
                                backend.renderer.mark_loop_trace(
                                    buffer,
                                    format!("draw {:016x}/{:016x} stage {index}", keys.0, keys.1),
                                );
                                backend
                                    .loop_traces
                                    .insert(trace, (buffer, address, self.presented_frames));
                                address
                            }
                        };
                        let half = if meaning == echora_shader_abi::SpecMeaning::LoopTraceLow {
                            address as u32
                        } else {
                            (address >> 32) as u32
                        };
                        values.push((constant.id, half));
                        continue;
                    }
                    let low = match constant.meaning {
                        echora_shader_abi::SpecMeaning::VertexTraceLow => true,
                        echora_shader_abi::SpecMeaning::VertexTraceHigh => false,
                        _ => continue,
                    };
                    let trace = (keys.0, keys.1, index);
                    let address = match backend.vertex_traces.get(&trace) {
                        Some(report) => backend.vertex_trace_addresses[report.buffer],
                        None => {
                            let (buffer, address) = backend.renderer.debug_buffer(32 << 10)?;
                            backend.vertex_traces.insert(
                                trace,
                                VertexTraceReport {
                                    buffer,
                                    reported: self.presented_frames,
                                    texture_counts: Vec::new(),
                                },
                            );
                            if backend.vertex_trace_addresses.len() <= buffer {
                                backend.vertex_trace_addresses.resize(buffer + 1, 0);
                            }
                            backend.vertex_trace_addresses[buffer] = address;
                            address
                        }
                    };
                    let half = if low {
                        address as u32
                    } else {
                        (address >> 32) as u32
                    };
                    values.push((constant.id, half));
                }
                specialization.push(values);
            }
            // Only draws with the selected base get vertex trace addresses. Both
            // variants keep the program's vertex formats and other specialization.
            let untraced = super::debug_var_os("ECHORA_VERTEX_TRACE_BASE").map(|_| {
                stages
                    .iter()
                    .zip(&specialization)
                    .map(|(stage, values)| {
                        without_vertex_trace_addresses(&stage.spec_constants, values)
                    })
                    .collect::<Vec<_>>()
            });
            if super::debug_var_os("ECHORA_SHADER_STATS").is_some() {
                eprintln!("shader stats: draw {:016x}/{:016x}", keys.0, keys.1);
            }
            let program = backend.renderer.create_program_specialized(
                stages.to_vec(),
                untraced.as_deref().unwrap_or(&specialization),
            )?;
            backend.programs.insert(built, program);
            if untraced.is_some() {
                eprintln!(
                    "vertex trace program {:016x}/{:016x} trace constants per stage {:?}",
                    keys.0,
                    keys.1,
                    specialization.iter().map(Vec::len).collect::<Vec<_>>()
                );
            }
            if untraced.is_some() && specialization.iter().any(|values| !values.is_empty()) {
                let traced = backend
                    .renderer
                    .create_program_specialized(stages.to_vec(), &specialization)?;
                backend.programs.insert(traced_variant, traced);
            }
        }
        Ok((built, traced_variant))
    }

    /// Execute a draw command on the GPU.
    pub(super) fn gpu_draw(&mut self, core: &mut Guest, command: &Command) -> Result<(), String> {
        if empty_draw(command) {
            if let Some(backend) = &mut self.gpu {
                backend.stat("stat: empty draws", 1);
            }
            return Ok(());
        }
        let mut bindings = std::mem::take(&mut self.draw_bindings);
        let result = self.gpu_draw_with_bindings(core, command, &mut bindings);
        bindings.clear();
        self.draw_bindings = bindings;
        result
    }

    fn gpu_draw_with_bindings(
        &mut self,
        core: &mut Guest,
        command: &Command,
        bindings: &mut DrawBindings,
    ) -> Result<(), String> {
        // Time spent in each phase (stats, microseconds), measured only
        // when GPU timing or the timeline is on: the clock reads were ~4%
        // of the replay thread's time.
        let timing = draw_phase_timing();
        // Whether any of its debugging switches is set (none in normal
        // runs: then the draw looks none of them up).
        let switches = draw_switches_set();
        let phase = |nvn: &mut Self, name: &'static str, since: &mut Option<std::time::Instant>| {
            let Some(previous) = since.as_mut() else {
                return;
            };
            let now = std::time::Instant::now();
            nvn.gpu
                .as_mut()
                .unwrap()
                .stat(name, (now - *previous).as_micros() as u64);
            *previous = now;
        };
        let mut since = timing.then(std::time::Instant::now);
        let mesh_draw = command.name.contains("DrawMeshTasks");
        let program = if mesh_draw {
            self.bound_mesh_program(core)?
        } else {
            self.bound_program(core)?
        };
        let keys = program.keys;
        let stages = &*program.stages;
        let mesh_groups = if mesh_draw {
            let groups = self.mesh_groups(core, command, &mut bindings.read_spans)?;
            if matches!(groups, MeshGroups::Direct(groups) if groups.contains(&0)) {
                return Ok(());
            }
            Some(groups)
        } else {
            None
        };
        phase(self, "stat: draw us program", &mut since);
        // ECHORA_GPU_SEQUENCE_AFTER=<fragment key>: the present after the
        // first draw of that program is sequenced (scenes come at frames
        // that vary from run to run).
        if self.sequence_chosen.is_none()
            && draw_var(switches, "ECHORA_GPU_SEQUENCE_AFTER")
                .is_ok_and(|wanted| wanted == format!("{:016x}", keys.1))
        {
            self.sequence_chosen = Some(self.presented_frames + 1);
            eprintln!("sequencing present {}", self.presented_frames + 1);
        }
        // ECHORA_GPU_SKIP=<fragment key>[,...] (debugging): those
        // programs' draws are not rendered.
        if draw_var(switches, "ECHORA_GPU_SKIP").is_ok_and(|skipped| {
            skipped
                .split(',')
                .any(|key| key == format!("{:016x}", keys.1))
        }) {
            return Ok(());
        }
        // ECHORA_GPU_SNAP=<target>: during the sequenced present, that
        // target after each draw into it, as snap-<sequence>.ppm (x/(1+x)).
        let snap = draw_var(switches, "ECHORA_GPU_SNAP")
            .ok()
            .and_then(|key| u64::from_str_radix(&key, 16).ok())
            .zip(draw_var_os(switches, "ECHORA_GPU_DUMP"))
            .filter(|_| self.sequencing());
        let backend = self.gpu.as_mut().unwrap();
        // ECHORA_LOOP_TRACE: every 60 presents, each traced stage's loops
        // that ran, as for dispatches.
        for index in 0..stages.len() {
            let trace = draw_loop_trace_key(keys, index);
            let Some(&(buffer, address, reported)) = backend.loop_traces.get(&trace) else {
                continue;
            };
            if self.presented_frames < reported + 60 {
                continue;
            }
            let words: Vec<u32> = backend
                .renderer
                .read_debug_buffer(buffer)?
                .chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            for (loop_index, entry) in words.chunks_exact(4).enumerate() {
                if entry[0] != 0 {
                    eprintln!(
                        "loop trace present {} draw {:016x}/{:016x} stage {index} loop {loop_index} at {:#x}: {} iterations, at most {} per invocation, {} stopped by the budget",
                        self.presented_frames,
                        keys.0,
                        keys.1,
                        entry[3].wrapping_sub(1),
                        entry[0],
                        entry[1],
                        entry[2]
                    );
                }
            }
            backend
                .loop_traces
                .insert(trace, (buffer, address, self.presented_frames));
        }
        // ECHORA_VERTEX_TRACE_REPORT=<stage key>[,...]: every 60 presents,
        // the records a traced program's stages wrote (from earlier draws).
        if let Ok(wanted) = draw_var(switches, "ECHORA_VERTEX_TRACE_REPORT")
            && wanted
                .split(',')
                .any(|key| key == format!("{:016x}", keys.0) || key == format!("{:016x}", keys.1))
            && draw_var(switches, "ECHORA_VERTEX_TRACE_REPORT_FROM")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .is_none_or(|from| self.presented_frames >= from)
        {
            for index in 0..stages.len() {
                let trace = (keys.0, keys.1, index);
                let Some(report) = backend.vertex_traces.get_mut(&trace) else {
                    continue;
                };
                // ECHORA_VERTEX_TRACE_REPORT_EVERY=N presents (60).
                let every = draw_var(switches, "ECHORA_VERTEX_TRACE_REPORT_EVERY")
                    .ok()
                    .and_then(|value| value.parse::<u64>().ok())
                    .unwrap_or(60);
                if self.presented_frames < report.reported.saturating_add(every) {
                    continue;
                }
                let words: Vec<u32> = backend
                    .renderer
                    .read_debug_buffer(report.buffer)?
                    .chunks_exact(4)
                    .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                    .collect();
                let previous_report = report.begin_report(self.presented_frames, words.len() / 128);
                for (record, entry) in words.chunks_exact(128).enumerate() {
                    // Any record written (an invocation that left by an
                    // early exit has no "reached its end" bit).
                    if entry.iter().all(|word| *word == 0) {
                        continue;
                    }
                    let position: Vec<f32> = entry[4..8]
                        .iter()
                        .map(|bits| f32::from_bits(*bits))
                        .collect();
                    let mut line = format!(
                        "vertex trace present {} program {:016x}/{:016x} stage {index} record {record}: done {:#x} flags {:#x} ids {} {} position {position:?}",
                        self.presented_frames,
                        keys.0,
                        keys.1,
                        entry[0],
                        entry[1],
                        entry[2],
                        entry[3]
                    );
                    // A fragment program's registers r0..r3 at its end.
                    if entry[104..108].iter().any(|word| *word != 0) {
                        line += &format!(
                            " | out {:?}",
                            entry[104..108]
                                .iter()
                                .map(|bits| f32::from_bits(*bits))
                                .collect::<Vec<_>>()
                        );
                    }
                    for (index, texture) in entry[8..8 + 6 * 16].chunks_exact(6).enumerate() {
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
                            if entry[echora_shader_abi::VERTEX_TRACE_HANDLE_MASK] & (1 << index)
                                != 0
                            {
                                let handle =
                                    entry[echora_shader_abi::VERTEX_TRACE_HANDLE_WORD + index];
                                line += &format!(" handle {handle:#010x}");
                            }
                            line +=
                                &report.sample_interval(record, index, texture[1], previous_report);
                        }
                    }
                    echora_shader_abi::append_fragment_register_trace(&mut line, entry);
                    eprintln!("{line}");
                }
            }
        }

        // ECHORA_GPU_SKIP_DRAW=<stage key>[,...] (debugging): draws whose
        // program has one of those stages are not recorded.
        // ECHORA_GPU_SKIP_DRAW_DEPTH=<storage hex> (debugging): the skip
        // applies only to draws whose depth target is that memory (a
        // shadow map's casters, not the same programs' other passes).
        let skip_depth = draw_var(switches, "ECHORA_GPU_SKIP_DRAW_DEPTH")
            .ok()
            .and_then(|value| u64::from_str_radix(value.trim_start_matches("0x"), 16).ok());
        if draw_var(switches, "ECHORA_GPU_SKIP_DRAW").is_ok_and(|skipped| {
            skipped.split(',').any(|skip| {
                skip == format!("{:016x}", keys.0) || skip == format!("{:016x}", keys.1)
            })
        }) && skip_depth.is_none_or(|storage| {
            self.render.depth != 0 && self.texture_storage(self.render.depth) == Some(storage)
        }) {
            return Ok(());
        }
        let keys_for_note = [keys.0, keys.1];
        // Resolve color aliases before gathering sampled texture bindings.
        // Each color keeps its NVN target index as its attachment location
        // (a fragment program writes target n's registers to location n);
        // an unbound target between bound ones is a gap (0), trailing ones
        // are dropped.
        let bound = self
            .render
            .colors
            .iter()
            .rposition(|texture| *texture != 0)
            .map_or(0, |last| last + 1);
        let mut colors = [0; MAX_COLOR_TARGETS];
        let mut color_levels = [0; MAX_COLOR_TARGETS];
        let mut color_layers = [0; MAX_COLOR_TARGETS];
        let mut color_formats = [None; MAX_COLOR_TARGETS];
        let mips = super::mip_targets();
        for index in 0..bound {
            let texture = self.render.colors[index];
            let view = self.render.color_levels.get(index).copied().unwrap_or(0);
            color_layers[index] = (view >> 32) as u32;
            let level = if mips { view as u32 } else { 0 };
            let (target, attachment_level) = if texture == 0 {
                (0, 0)
            } else {
                self.draw_color_attachment(index, texture, level)?
            };
            colors[index] = target;
            color_levels[index] = attachment_level;
            // An sRGB view encodes writes to a UNORM target. An integer
            // view one block wide per texel renders into compressed blocks.
            color_formats[index] = self.color_view_format(index);
        }
        let DrawBindings {
            uniforms,
            spare_uniforms,
            guest_uniforms,
            read_spans,
            textures,
            stage_variants,
            storage_entries,
            storage,
            storage_in_place,
            uniforms_in_place,
            storage_written,
            sampled_textures,
        } = bindings;
        uniforms.reserve(program.uniforms);
        guest_uniforms.reserve(program.uniforms);
        textures.reserve(program.textures);
        let mut fragment_constants = None;
        let (mut uniform_time, mut texture_time) = Default::default();
        let mut uniform_bytes = 0u64;
        // Time per kind of binding (the statistics' "draw us binding ...").
        let mut binding_times = [std::time::Duration::ZERO; 5];
        let mut memo_hits = 0u64;
        let mut binding_lap: Option<(usize, std::time::Instant)> = None;
        for (index, stage) in stages.iter().enumerate() {
            let nvn = nvn_stage(stage.stage);
            for descriptor in &stage.descriptors {
                let now = timing.then(std::time::Instant::now);
                if let (Some((kind, since)), Some(now)) = (binding_lap, now) {
                    binding_times[kind] += now - since;
                }
                let kind = match descriptor.kind() {
                    DescriptorKind::UniformBuffer
                        if descriptor.index >= 3 && descriptor.index != 24 =>
                    {
                        0
                    }
                    DescriptorKind::UniformBuffer => 1,
                    DescriptorKind::StorageBuffer => 2,
                    DescriptorKind::Texture | DescriptorKind::TextureBuffer => 3,
                    _ => 4,
                };
                binding_lap = now.map(|now| (kind, now));
                match descriptor.kind() {
                    // Constant bank 24: root table 0 of the graphics
                    // pipeline (PushGraphicsConstants).
                    DescriptorKind::UniformBuffer if descriptor.index == 24 => {
                        let words = self.render.roots[0].first().copied().unwrap_or([0; 64]);
                        let mut bytes = spare_uniforms.pop().unwrap_or_default();
                        bytes.extend(words.iter().flat_map(|word| word.to_le_bytes()));
                        uniforms.insert((index, descriptor.binding), bytes);
                    }
                    DescriptorKind::UniformBuffer if descriptor.index >= 3 => {
                        let slot = descriptor.index - 3;
                        let bind = self
                            .render
                            .bound_uniforms
                            .get(u64::from(nvn), u64::from(slot))
                            .ok_or_else(|| {
                                // The slots that are bound, by stage, and
                                // the program's stages (which bank it reads).
                                let mut bound: Vec<&str> = self
                                    .render
                                    .named_uniform_bindings()
                                    .map(|(key, _)| key)
                                    .collect();
                                bound.sort_unstable();
                                format!(
                                    "uniform buffer {nvn}/{slot} is not bound (bound [{}], {:?} stage {:016x})",
                                    bound.join(" "),
                                    stage.stage,
                                    keys_for_note.get(index).copied().unwrap_or(0)
                                )
                            })?;
                        let used = u64::from(stage.cbuf_used_sizes[descriptor.index as usize]);
                        let size = bind.x[4].min(used.max(16)).min(64 << 10);
                        let address = bind.x[3];
                        // Read into the upload ring as the draw is recorded
                        // (nothing writes the range before then: what the
                        // GPU left there was just stored).
                        let started = timing.then(std::time::Instant::now);
                        let guest = self.gpu_to_guest(address, size)?;
                        if let Some(started) = started {
                            uniform_time += started.elapsed();
                        }
                        let writes = if let Some(end) = guest.checked_add(size) {
                            match self.draw_uniform_source(
                                stage,
                                descriptor.index,
                                guest..end,
                                address,
                                bind.x[4],
                            )? {
                                UniformSource::Shared(buffer, offset, span) => {
                                    read_spans.push(span);
                                    uniforms_in_place.insert(
                                        (index, descriptor.binding),
                                        (buffer, offset, span.end - span.start),
                                    );
                                    self.gpu
                                        .as_mut()
                                        .unwrap()
                                        .stat("stat: draw uniforms read in place", 1);
                                    continue;
                                }
                                UniformSource::Copy(serial) => Some(serial),
                            }
                        } else {
                            None
                        };
                        self.resolve_draw_input_after(core, "uniforms", guest, size, writes)?;
                        uniform_bytes += size;
                        guest_uniforms.insert((index, descriptor.binding), (guest, size as usize));
                    }
                    DescriptorKind::UniformBuffer if descriptor.index == 1 => {
                        let mut bytes = spare_uniforms.pop().unwrap_or_default();
                        if self
                            .read_stage_constants(core, program.entries[index].0, &mut bytes)
                            .is_none()
                        {
                            bytes.clear();
                        }
                        if stage.stage == Stage::Fragment
                            && self
                                .gpu
                                .as_ref()
                                .unwrap()
                                .fragment_jump_stages
                                .contains(&(Arc::as_ptr(stage) as usize))
                        {
                            fragment_constants = Some((index, descriptor.binding, bytes.len()));
                        }
                        bytes.resize(bytes.len().max(16).next_multiple_of(16), 0);
                        uniforms.insert((index, descriptor.binding), bytes);
                    }
                    DescriptorKind::UniformBuffer => {
                        let used = stage.cbuf_used_sizes[descriptor.index as usize].max(16);
                        // Every draw takes this path: the note is formatted
                        // only when tracing the flow.
                        if draw_var_os(switches, "ECHORA_GPU_FLOW").is_some() {
                            self.gpu.as_mut().unwrap().note(format!(
                                "driver constant buffer {} read as zeros ({used} bytes, {:?} stage {:016x})",
                                descriptor.index, stage.stage, keys_for_note.get(index).copied().unwrap_or(0)
                            ));
                        }
                        let mut bytes = spare_uniforms.pop().unwrap_or_default();
                        bytes.resize(used as usize, 0);
                        uniforms.insert((index, descriptor.binding), bytes);
                    }
                    // Storage buffer i of graphics stage s (NVN numbering):
                    // its address and size at c0+0x110+0x100*s+16*i, 16 per
                    // stage (vertex shaders read c0+0x170 and fragment
                    // shaders, stage 4, c0+0x570 where the application binds
                    // slot 6).
                    // The contents are read now; graphics stages' writes are
                    // not returned.
                    DescriptorKind::StorageBuffer
                        if descriptor.cbuf_index == 0
                            && descriptor.cbuf_offset >= c0_storage_table(nvn)
                            && descriptor.cbuf_offset < c0_storage_table(nvn) + 0x100
                            && descriptor.cbuf_offset % 16 == 0 =>
                    {
                        let slot = (descriptor.cbuf_offset - c0_storage_table(nvn)) / 16;
                        let bind = self
                            .render
                            .bound_storage
                            .get(u64::from(nvn), u64::from(slot))
                            .ok_or_else(|| {
                                let bound: Vec<&str> = self
                                    .render
                                    .named_storage_bindings()
                                    .filter(|(_, bind)| bind.x[1] == u64::from(nvn))
                                    .map(|(key, _)| key)
                                    .collect();
                                format!(
                                    "storage buffer {nvn}/{slot} (c0+{:#x}) is not bound (bound [{}])",
                                    descriptor.cbuf_offset,
                                    bound.join(" ")
                                )
                            })?;
                        let (gpu, size) = (bind.x[3], bind.x[4]);
                        let base = gpu & !15;
                        let length = gpu - base + size;
                        let guest = self.gpu_to_guest(base, length)?;
                        if descriptor.flags & 1 != 0 {
                            storage_written.insert((index, descriptor.binding), (guest, base));
                        }
                        storage_entries.push((index, descriptor.cbuf_offset, gpu, size));
                        // What dispatches wrote comes back to guest memory
                        // first, for the copy or the shared span alike.
                        self.resolve_storage(core, Some(guest..guest + length))?;
                        // A buffer the stage only reads is shared in place
                        // when its pool's file span imports (whole buffers
                        // copied per draw were most of the host's time after
                        // the movie). A buffer the stage writes keeps the
                        // copy, whose writes come back like a dispatch's
                        // (`resolve_storage`).
                        // ECHORA_DRAW_STORAGE_RESIDENT (measuring) reads it
                        // from the pool's GPU-memory copy instead, to compare
                        // the GPU's time reading system memory.
                        if descriptor.flags & 1 == 0 {
                            let in_place = if draw_var_os(switches, "ECHORA_DRAW_STORAGE_RESIDENT")
                                .is_some()
                            {
                                self.resident_pool_binding(core, guest, length)?
                            } else {
                                self.shared_input(guest, length)?
                                    .map(|(buffer, offset, span)| {
                                        read_spans.push(span);
                                        (buffer, offset)
                                    })
                            };
                            if let Some((buffer, offset)) = in_place {
                                storage_in_place
                                    .insert((index, descriptor.binding), (buffer, offset, length));
                                self.gpu
                                    .as_mut()
                                    .unwrap()
                                    .stat("stat: draw storage shared", 1);
                                continue;
                            }
                        }
                        self.gpu
                            .as_mut()
                            .unwrap()
                            .stat("stat: draw storage bytes", length);
                        storage.insert(
                            (index, descriptor.binding),
                            self.gpu_bytes(core, base, length)?,
                        );
                    }
                    // Texel buffers (buffer textures) bind like textures.
                    DescriptorKind::Texture | DescriptorKind::TextureBuffer
                        if descriptor.cbuf_index == 2 && descriptor.cbuf_offset >= 0x20 =>
                    {
                        let slot = (descriptor.cbuf_offset - 0x20) / 8;
                        let &handle = self
                            .render
                            .bound_textures
                            .handle(u64::from(nvn), u64::from(slot))
                            .ok_or_else(|| format!("texture {nvn}/{slot} is not bound"))?;
                        if self.is_default_null_texture(handle) {
                            textures.insert(
                                (index, descriptor.binding),
                                (TextureSource::Null, Sampler::default()),
                            );
                            continue;
                        }
                        // Valid within a present (textures are revalidated
                        // once per present); registrations evict their ids.
                        let stamp = (
                            self.binding_epoch,
                            0,
                            self.binding_serial,
                            // Across presents: entries are revalidated per
                            // present (`memoized_binding`); texture and
                            // target changes evict what they touch
                            // (`evict_bindings`).
                            0,
                        );
                        self.evict_bindings();
                        if self.binding_memo.0 != stamp {
                            let old = self.binding_memo.0;
                            let backend = self.gpu.as_mut().unwrap();
                            for (changed, name) in [
                                (
                                    old.0 != stamp.0,
                                    "stat: binding memo resets by texture epoch",
                                ),
                                (
                                    old.1 != stamp.1,
                                    "stat: binding memo resets by target changes",
                                ),
                                (
                                    old.2 != stamp.2,
                                    "stat: binding memo resets by binding serial",
                                ),
                                (old.3 != stamp.3, "stat: binding memo resets by present"),
                            ] {
                                if changed {
                                    backend.stat(name, 1);
                                }
                            }
                            self.binding_memo = (stamp, Default::default());
                        }
                        let (source, sampler, sample_type) = if let Some(binding) =
                            self.memoized_binding(handle)
                        {
                            memo_hits += 1;
                            binding
                        } else {
                            self.gpu
                                .as_mut()
                                .unwrap()
                                .stat("stat: texture binding memo misses", 1);
                            let started = timing.then(std::time::Instant::now);
                            let texture = self.handle_texture(handle).map_err(|error| {
                                format!(
                                    "{error} ({:?} stage {:016x}, binding {})",
                                    stage.stage,
                                    keys_for_note.get(index).copied().unwrap_or(0),
                                    descriptor.binding
                                )
                            })?;
                            let (source, storage) = self.resolve_sampled_texture(core, texture)?;
                            if let Some(started) = started {
                                texture_time += started.elapsed();
                            }
                            let source = self.through_view(source, handle);
                            if draw_var_os(switches, "ECHORA_GPU_FLOW").is_some()
                                && let Some(swizzle) =
                                    self.view_swizzle(self.handle_view(handle), texture)
                            {
                                self.gpu_note(format!(
                                    "flow view swizzle {swizzle:?} on {texture:x}"
                                ));
                            }
                            let sampler = self.binding_sampler(handle, texture, &source);
                            let (sample_type, _) = self.remember_binding(
                                handle,
                                texture,
                                source.clone(),
                                sampler,
                                storage,
                            );
                            (source, sampler, sample_type)
                        };
                        if let Some(sampled) = typed_sampled_texture(descriptor, sample_type) {
                            sampled_textures[index].push(sampled);
                        }
                        textures.insert((index, descriptor.binding), (source, sampler));
                    }
                    other => {
                        // The stage and its bound storage buffers, from
                        // which the driver constant layout can be inferred.
                        let bound: Vec<String> = self
                            .render
                            .named_storage_bindings()
                            .filter(|(_, bind)| bind.x[1] == u64::from(nvn))
                            .map(|(key, bind)| format!("{key}={:#x}+{:#x}", bind.x[3], bind.x[4]))
                            .collect();
                        return Err(format!(
                            "{other:?} binding at c{}+{:#x} in {:?} stage {:016x} (bound [{}])",
                            descriptor.cbuf_index,
                            descriptor.cbuf_offset,
                            stage.stage,
                            keys_for_note.get(index).copied().unwrap_or(0),
                            bound.join(" ")
                        ));
                    }
                }
            }
        }

        if let Some((kind, since)) = binding_lap.take() {
            binding_times[kind] += since.elapsed();
        }
        let fragment_constants = fragment_constants
            .map(|(index, binding, size)| (index, &uniforms[&(index, binding)][..size]));
        self.graphics_stage_variants(
            core,
            &program,
            sampled_textures,
            fragment_constants,
            stage_variants,
        )?;
        let variants = (!stage_variants.is_empty()).then_some(stage_variants.as_slice());
        let stages = variants.unwrap_or(&program.stages);

        let tail_started = timing.then(std::time::Instant::now);
        // Each stage's c0 holds its bound storage buffers' addresses and
        // sizes (slot i at the stage's table + 16 * i, `c0_storage_table`),
        // as the driver keeps them: a program that
        // reaches global memory through the page table reads them there
        // itself, with no storage binding of its own.
        for (index, stage) in stages.iter().enumerate() {
            if stage.push_fields & echora_shader_abi::PUSH_PAGE_TABLE == 0 {
                continue;
            }
            let nvn = nvn_stage(stage.stage);
            for (slot, bind) in self.render.storage_table(nvn as usize) {
                let offset = c0_storage_table(nvn) + 16 * slot as u32;
                storage_entries.push((index, offset, bind.x[3], bind.x[4]));
            }
        }
        // The driver's other words in each stage's c0: the largest point
        // size (0x610, the hardware's 2047; GLSLC clamps gl_PointSize to
        // it) and the draw's base instance (0x644; DrawElementsInstanced's
        // and DrawArraysInstanced's, 0 for other direct draws). Programs
        // read the base instance there to find per-instance data.
        let base_instance = match command.name {
            "nvnCommandBufferDrawArraysInstanced" => command.x[4] as u32,
            "nvnCommandBufferDrawElementsInstanced" => command.x[6] as u32,
            _ => 0,
        };
        // Each stage's c0 (looked up once per stage) holds its storage
        // buffers' addresses and sizes, which translated code reads to find
        // offsets in the buffer, then those words.
        for (index, stage) in stages.iter().enumerate() {
            let Some(c0) = stage.descriptors.iter().find(|descriptor| {
                descriptor.kind() == DescriptorKind::UniformBuffer && descriptor.index == 0
            }) else {
                continue;
            };
            let Some(bytes) = uniforms.get_mut(&(index, c0.binding)) else {
                continue;
            };
            for &(owner, offset, gpu, size) in storage_entries.iter() {
                if owner != index {
                    continue;
                }
                let entry = offset as usize;
                set_shader_word(bytes, entry, gpu as u32);
                set_shader_word(bytes, entry + 4, (gpu >> 32) as u32);
                set_shader_word(bytes, entry + 8, size as u32);
            }
            for (offset, word) in [(0x610, 2047.0f32.to_bits()), (0x644, base_instance)] {
                set_shader_word(bytes, offset, word);
            }
        }
        let pool_started = timing.then(std::time::Instant::now);
        // Texture pool entries, for stages that read the pool.
        // One stage's list is shared as it is (unchanged lists are then
        // known without comparing); several are joined.
        let mut lists = Vec::new();
        for (index, stage) in stages.iter().enumerate() {
            if stage.texture_pool_bindings != 0 {
                let additional = self.shader_pool_handles(
                    core,
                    stage,
                    |core, bank, offset| {
                        let key = (index, uniform_binding(stage, u32::from(bank))?);
                        if let Some(bytes) = uniforms.get(&key) {
                            return shader_word(bytes, offset);
                        }
                        let &(guest, length) = guest_uniforms.get(&key)?;
                        (offset + 4 <= length).then_some(())?;
                        core.memory.read_u32(guest + offset as u64).ok()
                    },
                    |address, length| {
                        storage_entries.iter().any(|&(owner, _, base, size)| {
                            owner == index && storage_contains(base, size, address, length)
                        })
                    },
                );
                lists.push(self.pool_entries(core, nvn_stage(stage.stage), &additional)?);
            }
        }
        let pool: std::sync::Arc<[echora_gpu::pool::PoolEntry]> = match lists.len() {
            0 => Default::default(),
            1 => lists.pop().unwrap(),
            _ => lists.iter().flat_map(|list| list.iter().cloned()).collect(),
        };
        {
            let backend = self.gpu.as_mut().unwrap();
            if let (Some(tail_started), Some(pool_started)) = (tail_started, pool_started) {
                backend.stat(
                    "stat: draw ns driver words",
                    (pool_started - tail_started).as_nanos() as u64,
                );
                backend.stat(
                    "stat: draw ns texture pool entries",
                    pool_started.elapsed().as_nanos() as u64,
                );
            }
            backend.stat("stat: texture binding memo hits", memo_hits);
            for (name, time) in [
                "stat: draw ns binding uniform buffers",
                "stat: draw ns binding driver constants",
                "stat: draw ns binding storage buffers",
                "stat: draw ns binding textures",
                "stat: draw ns binding images and others",
            ]
            .into_iter()
            .zip(binding_times)
            .filter(|_| timing)
            {
                backend.stat(name, time.as_nanos() as u64);
            }
        }
        phase(self, "stat: draw us bindings", &mut since);
        {
            let backend = self.gpu.as_mut().unwrap();
            if timing {
                let time: std::time::Duration = uniform_time;
                backend.stat("stat: draw us uniform reads", time.as_micros() as u64);
                let time: std::time::Duration = texture_time;
                backend.stat("stat: draw us texture sources", time.as_micros() as u64);
            }
            backend.stat("stat: draw uniform bytes", uniform_bytes);
        }
        // Vertex input from the snapshot states and bound streams.
        let attribute_states = self
            .render
            .state
            .get("BindVertexAttribState")
            .map(|bind| bind.states.clone())
            .unwrap_or_default();
        let stream_states = self
            .render
            .state
            .get("BindVertexStreamState")
            .map(|bind| bind.states.clone())
            .unwrap_or_default();
        let value = |props: &BTreeMap<String, super::Args>, key: &str| {
            props.get(key).map_or(0, |args| args.x[0])
        };
        let mut attributes = Vec::new();
        // Vertex pulling (a Rust-translated vertex program): the program
        // fetches its inputs through the page table from this table, and
        // no vertex data is copied.
        let pulling =
            !mesh_draw && stages[0].push_fields & echora_shader_abi::PUSH_VERTEX_FETCH != 0;
        let mut vertex_fetch = Vec::new();
        if pulling {
            let locations = 32 - stages[0].loaded_generics.leading_zeros() as usize;
            vertex_fetch = vec![echora_shader_abi::VertexAttribute::default(); locations];
        }
        // Attributes the shader loads but the state leaves without a format
        // (0): read as (0, 0, 0, 1), the usual value of an attribute with no
        // vertex data (inferred; NVN's documentation is not public).
        let mut unformatted = Vec::new();
        let parsed = self.parsed_vertex_state(&attribute_states, &stream_states);
        for (location, attribute) in parsed.attributes.iter().enumerate() {
            if stages[0].loaded_generics >> location & 1 == 0 {
                continue;
            }
            let format = attribute.format;
            if pulling {
                vertex_fetch[location] = self.fetch_entry(attribute, &parsed.streams)?;
                continue;
            }
            if format == 0 {
                unformatted.push(location as u32);
                continue;
            }
            let vk_format =
                vk_format(format).ok_or_else(|| format!("vertex attribute format {format}"))?;
            attributes.push(VertexAttribute {
                location: location as u32,
                stream: attribute.stream as u32,
                offset: attribute.offset as u32,
                format: vk_format,
            });
        }
        let (built, traced_variant) =
            self.ensure_graphics_program(&program, variants, &vertex_fetch)?;
        // The draw itself (a mesh pipeline's output is triangles).
        let mode = if mesh_draw { 4 } else { command.x[1] };
        // Quads (mode 7, GL order): drawn as two triangles each.
        let quads = mode == 7;
        let mut topology = if quads {
            vk::PrimitiveTopology::TRIANGLE_LIST
        } else {
            topology(mode).ok_or_else(|| format!("primitive mode {mode}"))?
        };
        // Instance count and base instance (1 and 0 for plain draws).
        let (instances, first_instance) = match command.name {
            // DrawArraysInstanced(cmd, mode, first, count, baseInstance,
            // instanceCount) (inferred NVN1 order).
            "nvnCommandBufferDrawArraysInstanced" => (command.x[5] as u32, command.x[4] as u32),
            // DrawElementsInstanced(cmd, mode, type, count, indexBuffer,
            // baseVertex, baseInstance, instanceCount) (inferred NVN1 order).
            "nvnCommandBufferDrawElementsInstanced" => (command.x[7] as u32, command.x[6] as u32),
            _ => (1, 0),
        };
        // Instanced and quad draws (ECHORA_GPU_NO_INSTANCED skips them,
        // debugging). The counts the application passes are recorded: 1 to
        // 256 instances from base 0 in gameplay, confirming the argument
        // order, and 4,112 to 5,136 for the forest's ground cover (moss and
        // grass blades); implausible counts are refused.
        let new_kind =
            instances != 1 || first_instance != 0 || quads || command.name.ends_with("Instanced");
        if new_kind {
            let backend = self.gpu.as_mut().unwrap();
            backend.stat("stat: instanced or quad draws", 1);
            let bucket = match instances {
                0 => "0",
                1 => "1",
                2..=16 => "2-16",
                17..=256 => "17-256",
                257..=4096 => "257-4096",
                _ => "over 4096",
            };
            if draw_var_os(switches, "ECHORA_GPU_FLOW").is_some() {
                backend.note(format!(
                    "instanced draw {} instances {bucket} base instance {}",
                    super::without_prefix(&command.name, "nvnCommandBuffer"),
                    if first_instance > 4096 {
                        "over 4096".to_string()
                    } else {
                        first_instance.to_string()
                    }
                ));
            }
            if draw_var_os(switches, "ECHORA_GPU_NO_INSTANCED").is_some() {
                return Err(format!(
                    "{} is not drawn (ECHORA_GPU_NO_INSTANCED)",
                    command.name
                ));
            }
            if instances > 1 << 20 || first_instance > 1 << 20 {
                return Err(format!("{instances} instances from {first_instance}"));
            }
        }
        // SetPrimitiveRestart(cmd, enable, index): in a strip or fan, an
        // An index equal to the supplied marker starts a new primitive.
        let restart = self
            .render
            .state
            .get("SetPrimitiveRestart")
            .filter(|command| command.x[1] & 0xff != 0)
            .map(|command| command.x[2] as u32);
        // A draw this large can only come from misread state; it would hold
        // the GPU for seconds (the kernel resets it past 10 s).
        let requested_count = command.x[3] as u32;
        if !mesh_draw && u64::from(requested_count) * u64::from(instances) > 1 << 24 {
            return Err(format!(
                "{requested_count} vertices x {instances} instances"
            ));
        }
        let mut index_restart = None;
        let (mut indices, mut count, mut first, mut base_vertex) = match command.name {
            // DrawArrays(cmd, mode, first, count).
            "nvnCommandBufferDrawArrays" | "nvnCommandBufferDrawArraysInstanced" => {
                (Indices::None, command.x[3] as u32, command.x[2] as u32, 0)
            }
            // DrawElementsBaseVertex(cmd, mode, type, count, indexBuffer,
            // baseVertex); type 0 = 8-bit, 1 = 16-bit, 2 = 32-bit (NVN1's
            // NVNindexType order). Widen unsigned bytes if the device or
            // the guest restart marker requires it.
            "nvnCommandBufferDrawElementsBaseVertex"
            | "nvnCommandBufferDrawElements"
            | "nvnCommandBufferDrawElementsInstanced" => {
                let count = command.x[3] as u32;
                let (size, wrap): (u64, fn(Vec<u8>) -> Indices) = match command.x[2] {
                    0 => (1, |bytes: Vec<u8>| {
                        Indices::U16(
                            bytes
                                .iter()
                                .flat_map(|&index| u16::from(index).to_le_bytes())
                                .collect(),
                        )
                    }),
                    1 => (2, Indices::U16),
                    2 => (4, Indices::U32),
                    other => return Err(format!("index type {other}")),
                };
                let address = command.x[4];
                let length = u64::from(count) * size;
                let guest = self.gpu_to_guest(address, length)?;
                // Vertex pulling needs the indices only on the GPU. Upload
                // them as-is when the CPU does not widen or rewrite them.
                index_restart = index_assembly::restart_marker(topology, restart, size);
                let custom =
                    index_restart.is_some_and(|marker| marker != index_assembly::index_max(size));
                let native_bytes =
                    size == 1 && self.gpu.as_ref().unwrap().renderer.supports_uint8_indices();
                let rewrites_indices = size == 1 && !native_bytes || quads || custom;
                let kind = match size {
                    1 => vk::IndexType::UINT8_KHR,
                    2 => vk::IndexType::UINT16,
                    _ => vk::IndexType::UINT32,
                };
                // Indices GPU work is still writing (compute culling's
                // output) are read in place, ordered after that work by its
                // barrier, instead of waiting for it to finish to copy them
                // (~12 ms a frame of the replay thread's in the forest).
                let in_place = if pulling && !rewrites_indices && count > 0 {
                    self.indices_in_place(guest, length, size)?
                } else {
                    None
                };
                if in_place.is_none() {
                    // Waits counted by why the CPU reads them.
                    let kind = if !pulling {
                        "indices for fetched vertices"
                    } else if size == 1 && rewrites_indices {
                        "8-bit indices"
                    } else if quads {
                        "quad indices"
                    } else if rewrites_indices {
                        "restart indices"
                    } else {
                        "indices"
                    };
                    self.resolve_draw_input_of(core, kind, guest, length)?;
                }
                let indices = if let Some((buffer, offset, span)) = in_place {
                    read_spans.push(span);
                    self.gpu
                        .as_mut()
                        .unwrap()
                        .stat("stat: draw indices read in place", 1);
                    Indices::Shared {
                        buffer,
                        offset,
                        kind,
                    }
                } else if pulling && !rewrites_indices && count > 0 {
                    Indices::Guest {
                        address: guest,
                        bytes: length,
                        kind,
                    }
                } else {
                    let mut bytes = vec![0; length as usize];
                    core.memory
                        .read(guest, &mut bytes)
                        .map_err(|trap| format!("reading GPU {address:#x}: {trap:?}"))?;
                    wrap(bytes)
                };
                let base = if command.name.ends_with("BaseVertex")
                    || command.name.ends_with("Instanced")
                {
                    command.x[5] as i32
                } else {
                    0
                };
                (indices, count, 0, base)
            }
            _ if mesh_draw => (Indices::None, 0, 0, 0),
            other => return Err(format!("{other} is not modeled on the GPU")),
        };
        let primitive_restart = if let Some(marker) = index_restart {
            index_assembly::prepare_restart(&mut indices, marker, &mut topology, &mut count)?
        } else {
            false
        };
        if quads {
            let corners: Vec<u32> = match &indices {
                Indices::None => (first..first + count).collect(),
                Indices::U16(bytes) => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|index| u32::from(u16::from_le_bytes(*index)))
                    .collect(),
                Indices::U32(bytes) => bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|index| u32::from_le_bytes(*index))
                    .collect(),
                Indices::Guest { .. } | Indices::Shared { .. } => {
                    unreachable!("quad indices are decoded on the CPU")
                }
            };
            let triangles: Vec<u8> = corners
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|[a, b, c, d]| [*a, *b, *c, *a, *c, *d])
                .flat_map(u32::to_le_bytes)
                .collect();
            if triangles.is_empty() {
                return Ok(());
            }
            count = (triangles.len() / 4) as u32;
            first = 0;
            indices = Indices::U32(triangles);
        }

        // One past the highest vertex the draw references, for CPU-selected
        // vertex stream ranges. Guest indices need no CPU-selected range.
        let (vertex_start, vertex_end) = if matches!(&indices, Indices::None) {
            (u64::from(first), u64::from(first) + u64::from(count))
        } else if let Some((low, high)) = index_assembly::bounds(&indices, primitive_restart) {
            let max_index = self.gpu.as_ref().unwrap().renderer.gpu.max_index_value;
            if high > max_index {
                return Err(format!(
                    "draw index {high:#x} exceeds the device limit {max_index:#x}"
                ));
            }
            let base = i64::from(base_vertex);
            (
                (i64::from(low) + base).max(0) as u64,
                (i64::from(high) + base + 1).max(0) as u64,
            )
        } else {
            (0, 0)
        };
        let needed = fixed_stream_extents(parsed.streams.len(), &attributes);
        let per_vertex = |props: &ParsedStream| props.divisor == 0 && props.stride != 0;
        // An unrelated bound stream must not change a procedural draw's
        // first vertex or base vertex. Pulled inputs use the guest fetch table.
        let shifted = vertex_start > 0
            && parsed
                .streams
                .iter()
                .zip(&needed)
                .any(|(props, &end)| end != 0 && per_vertex(props));
        let mut streams = Vec::new();
        for (index, (props, element)) in parsed.streams.iter().zip(needed).enumerate() {
            // Only the vertices this draw can reach are read.
            let stride = props.stride;
            if element == 0 {
                streams.push(VertexStream {
                    stride: stride as u32,
                    divisor: props.divisor as u32,
                    data: Vec::new(),
                    guest: None,
                });
                continue;
            }
            let skip = if shifted && per_vertex(props) {
                vertex_start * stride
            } else {
                0
            };
            let data = match self
                .render
                .state
                .get(bind_key("BindVertexBuffer", None, index as u64))
            {
                Some(bind) if bind.x[3] > skip => {
                    let reach = props
                        .byte_end(vertex_end, first_instance, instances, element)
                        .min(bind.x[3]);
                    let (address, size) = (bind.x[2] + skip, reach.saturating_sub(skip));
                    let guest = self.gpu_to_guest(address, size)?;
                    self.resolve_draw_input_of(core, "vertices", guest, size)?;
                    // Read into the ring when recorded, not copied here.
                    Some((guest, size as usize))
                }
                _ => None,
            };
            streams.push(VertexStream {
                stride: props.stride as u32,
                divisor: props.divisor as u32,
                data: Vec::new(),
                guest: data,
            });
        }
        // ECHORA_FETCH_BEYOND=<stage key>[,...] (debugging): each bound
        // stream's bytes at the draw's first vertex (base vertex and first
        // index applied), whether or not they are inside the bound size.
        if draw_var(switches, "ECHORA_FETCH_BEYOND").is_ok_and(|wanted| {
            wanted
                .split(',')
                .any(|key| key == format!("{:016x}", keys.0) || key == format!("{:016x}", keys.1))
        }) {
            for index in 0..16 {
                let (Some(bind), Some(props)) = (
                    self.render
                        .state
                        .get(bind_key("BindVertexBuffer", None, index as u64)),
                    stream_states.get(index),
                ) else {
                    continue;
                };
                let stride = value(props, "Stride");
                if bind.x[2] == 0 {
                    continue;
                }
                let vertex = (i64::from(first) + i64::from(base_vertex)).max(0) as u64;
                let at = bind.x[2] + vertex * stride;
                let words: Vec<f32> = self
                    .gpu_bytes(core, at, 64)
                    .unwrap_or_default()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word))
                    .collect();
                eprintln!(
                    "fetch beyond present {} {:016x}/{:016x} stream {index} at {:#x} size {:#x} stride {stride} vertex {vertex} -> {at:#x}: {words:?} state {props:?}",
                    self.presented_frames, keys.0, keys.1, bind.x[2], bind.x[3]
                );
            }
            eprintln!(
                "fetch beyond present {} attributes {:?}",
                self.presented_frames,
                attribute_states.iter().take(4).collect::<Vec<_>>()
            );
        }
        if shifted {
            if matches!(indices, Indices::None) {
                first -= vertex_start as u32;
            } else {
                base_vertex -= vertex_start as i32;
            }
        }
        if !unformatted.is_empty() {
            let stream = streams.len() as u32;
            streams.push(VertexStream {
                stride: 0,
                divisor: 0,
                data: [0.0f32, 0.0, 0.0, 1.0]
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
                guest: None,
            });
            attributes.extend(unformatted.into_iter().map(|location| VertexAttribute {
                location,
                stream,
                offset: 0,
                format: vk::Format::R32G32B32A32_SFLOAT,
            }));
        }

        let page_table = if pulling
            || stages
                .iter()
                .any(|stage| stage.push_fields & echora_shader_abi::PUSH_PAGE_TABLE != 0)
        {
            self.page_table(core)?
        } else {
            Default::default()
        };
        // Stages store through the table (a vertex program writing texels
        // back for the CPU): later CPU reads of those ranges wait for them.
        // Stages that only read through it (the translator says) do not.
        let writes_page_table =
            page_table.address != 0 && stages.iter().any(|stage| stage.may_write_page_table());
        phase(self, "stat: draw us geometry", &mut since);
        let geometry_bytes = streams.iter().map(VertexStream::len).sum::<usize>();
        if geometry_bytes > 1 << 20 && draw_var_os(switches, "ECHORA_GPU_FLOW").is_some() {
            let strides: Vec<(u32, u32, usize)> = streams
                .iter()
                .map(|stream| (stream.stride, stream.divisor, stream.len()))
                .collect();
            let note = format!(
                "flow large geometry {:016x}/{:016x} {} {:?} vertex range {vertex_start}..{vertex_end} count {count} streams {strides:?}",
                keys.0,
                keys.1,
                command.name,
                matches!(indices, Indices::None)
            );
            self.gpu_note(note);
        }
        self.gpu
            .as_mut()
            .unwrap()
            .stat("stat: draw geometry bytes", geometry_bytes as u64);
        let mut extent = None;
        let mut block_writes = Vec::new();
        for index in 0..bound {
            let plane = (colors[index], color_levels[index], color_layers[index]);
            if plane.0 != 0
                && let Some(view) = color_formats[index]
                && let Some((alias, size)) = self.block_alias_target(core, index, plane, view)?
            {
                block_writes.push((alias, plane));
                colors[index] = alias;
                color_levels[index] = 0;
                color_layers[index] = 0;
                color_formats[index] = None;
                extent.get_or_insert(size);
            }
        }
        let (colors, color_levels, color_layers, color_formats) = (
            &colors[..bound],
            &color_levels[..bound],
            &color_layers[..bound],
            &color_formats[..bound],
        );
        for (index, &texture) in colors.iter().enumerate() {
            if texture == 0 || block_writes.iter().any(|&(alias, _)| alias == texture) {
                continue;
            }
            if self.depth_traced(texture) {
                eprintln!(
                    "depth trace present {} draw {:016x}/{:016x} renders {texture:x} as view format {:?} level {:?}",
                    self.presented_frames,
                    keys.0,
                    keys.1,
                    self.render.color_formats.get(index),
                    color_levels.get(index)
                );
            }
            extent.get_or_insert(self.ensure_render_target(texture)?);
        }
        // A depth texture object over the storage of an existing depth
        // target is that target (the game builds a new object over the
        // same depth memory for its lit pass, testing EQUAL against what
        // the prepass wrote).
        let depth_level = if mips { self.render.depth_level } else { 0 };
        let depth = (self.render.depth != 0)
            .then(|| self.resolve_depth_attachment(self.render.depth, depth_level));
        let bound_viewport = self.render.viewport();
        if let Some(texture) = depth.filter(|&texture| self.depth_traced(texture)) {
            eprintln!(
                "depth trace present {} draw {:016x}/{:016x} depth {texture:x} (bound {:x}) viewport {:?} scissor {:?}",
                self.presented_frames,
                keys.0,
                keys.1,
                self.render.depth,
                bound_viewport,
                self.render.scissor
            );
        }
        if let Some(texture) = depth {
            let (width, height) = self.ensure_render_target(texture)?;
            let mip_extent = |size: u32| size.checked_shr(depth_level).unwrap_or(0).max(1);
            extent.get_or_insert((mip_extent(width), mip_extent(height)));
        }
        let depth_layer = self.render.depth_layer;
        // With no target bound the draw still runs its vertex stage (the
        // game reads texels back into a buffer from a vertex program, with
        // a fragment program that only exits): the area is the viewport's.
        let extent = extent.or_else(|| {
            let [_, _, width, height] = bound_viewport?;
            (width.is_finite() && height.is_finite() && width > 0.0 && height > 0.0)
                .then_some((width.ceil() as u32, height.ceil() as u32))
        });
        let (width, height) = extent.ok_or_else(|| {
            format!(
                "draw without render targets or viewport ({:016x}/{:016x})",
                keys.0, keys.1
            )
        })?;
        self.initialize_new_targets(core);
        let viewport = bound_viewport.unwrap_or([0.0, 0.0, width as f32, height as f32]);
        // The application passes 1 to SetWindowOriginMode: UPPER_LEFT, the
        // D3D convention (window row 0 at the top, clip +Y up to it). A
        // pass sampling the depth buffer by clip-space position showed the
        // scene mirrored vertically under the lower-left reading, and the
        // trainer portrait copy flips rows the way only this one undoes.
        // Viewports and scissors keep their window coordinates; the Vulkan
        // viewport's negative height maps clip +Y to row 0.
        let scissor = self
            .render
            .scissor
            .unwrap_or([0, 0, width as i32, height as i32]);
        // SetDepthRange(cmd, float near, float far) (S0, S1): the window
        // depth range. The intro's backdrop mesh is drawn with [0, 0], at
        // the far plane of its reverse-Z depth, so the sky behind it still
        // passes; at [0, 1] it covered the sky (a PokeDinner capture shows
        // that viewport).
        let depth_range = self
            .render
            .state
            .get("SetDepthRange")
            .map(|bind| {
                [
                    f32::from_bits(bind.v[0] as u32).clamp(0.0, 1.0),
                    f32::from_bits(bind.v[1] as u32).clamp(0.0, 1.0),
                ]
            })
            .unwrap_or([0.0, 1.0]);
        // Fixed-function state from the record-time snapshots.
        let raster = &self.render.raster;
        let (polygon_mode, offset_enabled) = raster.polygon;
        let logic_op = match raster.logic_op {
            3 => None,
            op @ 0..=15 => Some(vk::LogicOp::from_raw(op as i32)),
            op => return Err(format!("unknown color logic operation {op}")),
        };
        let fixed = Fixed {
            topology,
            primitive_restart,
            // ECHORA_GPU_NO_CULL=<fragment key>[,...] (debugging): those
            // programs' draws cull nothing (shows whether culling is what
            // drops a draw's triangles).
            cull: match raster.cull {
                _ if draw_var(switches, "ECHORA_GPU_NO_CULL").is_ok_and(|keys| {
                    keys.split(',')
                        .any(|key| key == format!("{:016x}", keys_for_note[1]))
                }) =>
                {
                    vk::CullModeFlags::NONE
                }
                1 => vk::CullModeFlags::FRONT,
                2 => vk::CullModeFlags::BACK,
                3 => vk::CullModeFlags::FRONT_AND_BACK,
                _ => vk::CullModeFlags::NONE,
            },
            // NVN's FrontFace: 0 clockwise, 1 counter-clockwise, in window
            // coordinates (the upper-left origin's, as Vulkan's; the other
            // way the Pokedex showed its back cover and Ditto its inside).
            // ECHORA_GPU_INVERT_FACE (debugging): every draw's front face
            // the other way (tests the facing convention against the
            // picture).
            front_face: match (
                raster.front_face,
                draw_var_os(switches, "ECHORA_GPU_INVERT_FACE").is_some(),
            ) {
                (0, false) | (1.., true) => vk::FrontFace::CLOCKWISE,
                _ => vk::FrontFace::COUNTER_CLOCKWISE,
            },
            polygon_mode,
            // ECHORA_GPU_NODEPTH=<fragment key>[,...] (debugging): those
            // programs draw without the depth test.
            depth_test: raster.depth_test
                && !draw_var(switches, "ECHORA_GPU_NODEPTH").is_ok_and(|keys| {
                    keys.split(',')
                        .any(|key| key == format!("{:016x}", keys_for_note[1]))
                }),
            // Earlier command archives stored only the fields explicitly
            // set after reset. Use the guest's reset values for absent fields.
            depth_write: raster.depth_write,
            // ECHORA_GPU_EQUAL_AS_LEQUAL=<fragment key>[,...] (debugging):
            // those programs' EQUAL depth tests as LESS_OR_EQUAL (tells a
            // depth that differs by rounding from one never written).
            depth_compare: match raster.depth_compare {
                vk::CompareOp::EQUAL
                    if draw_var(switches, "ECHORA_GPU_EQUAL_AS_LEQUAL").is_ok_and(|keys| {
                        keys.split(',')
                            .any(|key| key == format!("{:016x}", keys_for_note[1]))
                    }) =>
                {
                    vk::CompareOp::LESS_OR_EQUAL
                }
                // ECHORA_GPU_LESS_AS_LEQUAL=<fragment key>[,...] (debugging):
                // the same for LESS (tells whether a pass meets depth an
                // earlier pass already wrote exactly).
                vk::CompareOp::LESS
                    if draw_var(switches, "ECHORA_GPU_LESS_AS_LEQUAL").is_ok_and(|keys| {
                        keys.split(',')
                            .any(|key| key == format!("{:016x}", keys_for_note[1]))
                    }) =>
                {
                    vk::CompareOp::LESS_OR_EQUAL
                }
                op => op,
            },
            viewport: [
                viewport[0],
                viewport[1] + viewport[3],
                viewport[2],
                -viewport[3],
                depth_range[0],
                depth_range[1],
            ],
            scissor,
            // The device's depth mode (nvnDeviceSetDepthMode): 0,
            // NEAR_IS_MINUS_W (the OpenGL range, which this application
            // sets), maps clip z in [-w, w] to the depth range; 1,
            // NEAR_IS_ZERO, maps [0, w].
            depth_minus_one_to_one: self.depth_mode() == 0,
            // SetPolygonOffsetClamp supplies factor, units and clamp in S0–S2.
            // Vulkan takes constant factor, clamp and slope factor.
            depth_bias: offset_enabled
                .then(|| self.render.state.get("SetPolygonOffsetClamp"))
                .flatten()
                .map(|bind| {
                    let float = |index: usize| f32::from_bits(bind.v[index] as u32);
                    [float(1), float(2), float(0)]
                }),
            stencil: raster.stencil_test.then(|| self.stencil_faces()),
            alpha_to_coverage: raster.alpha_to_coverage,
            logic_op,
            // SetBlendColor(cmd, const float rgba[4]): the four floats
            // captured at record time; NVN's default is zero.
            blend_constants: self
                .render
                .state
                .get("SetBlendColor")
                .filter(|bind| bind.captured.len() == 4)
                .map_or([0.0; 4], |bind| {
                    std::array::from_fn(|channel| f32::from_bits(bind.captured[channel] as u32))
                }),
            // DEPTH24_STENCIL8 (NVN format 53) is held as D32F_S8 (`vk_format`).
            depth_bias_d24: self
                .object(self.render.depth, "Texture")
                .ok()
                .and_then(|texture| texture.builder.get("Format"))
                .is_some_and(|format| format.x[0] as u32 == 53),
        };
        if let Some([units, clamp, factor]) = fixed.depth_bias
            && draw_var_os(switches, "ECHORA_GPU_FLOW").is_some()
        {
            self.gpu.as_mut().unwrap().note(format!(
                "polygon offset units {units} factor {factor} clamp {clamp}"
            ));
        }
        // Blending: ColorState enables per target, each target's latest
        // BlendState its factors and equations, ChannelMaskState write
        // masks.
        // ECHORA_GPU_NO_BLEND=<fragment key hex>[,...] (debugging): those
        // programs draw without blending.
        let no_blend = draw_var(switches, "ECHORA_GPU_NO_BLEND").is_ok_and(|wanted| {
            wanted
                .split(',')
                .any(|item| item.trim() == format!("{:016x}", keys.1))
        });
        let mut blends = raster.blends;
        if no_blend {
            for blend in &mut blends[..bound] {
                blend.enable = false;
            }
        }
        let blends = &blends[..bound];
        // Warn only when a target with unknown factors actually participates.
        for &(target, factors) in &raster.unknown_factors {
            if target < bound {
                self.gpu.as_mut().unwrap().note(format!(
                    "blend factors {factors:#x?} not supported: target drawn unblended (program {:016x})",
                    keys.1
                ));
            }
        }
        if draw_var_os(switches, "ECHORA_GPU_FLOW").is_some() {
            let line = format!(
                "flow draw {:016x}/{:016x} count {count} reads {} writes {} level {:?} layers {:?} depth layer {} viewport {:?} depth {:x?} blend {:?} masks {:?} factors {:?} constants {:?}",
                keys.0,
                keys.1,
                self.describe_sources(textures.values().map(|(source, _)| source)),
                self.describe_targets(colors.iter().copied().filter(|key| *key != 0)),
                color_levels,
                color_layers,
                depth_layer,
                fixed.viewport,
                depth,
                blends.iter().map(|blend| blend.enable).collect::<Vec<_>>(),
                blends
                    .iter()
                    .map(|blend| blend.write_mask.as_raw())
                    .collect::<Vec<_>>(),
                blends
                    .iter()
                    .map(|blend| (blend.color, blend.alpha))
                    .collect::<Vec<_>>(),
                fixed.blend_constants
            );
            self.sequence_note(&line);
            self.gpu.as_mut().unwrap().note(line);
        }
        // ECHORA_GPU_TRACE_PROGRAM=<fragment key hex>[,...]: trace those
        // programs' draws, with their fixed-function state.
        let traced_program = draw_var(switches, "ECHORA_GPU_TRACE_PROGRAM").is_ok_and(|wanted| {
            wanted.split(',').any(|item| {
                item == format!("{:016x}", keys.1) || item == format!("{:016x}", keys.0)
            })
        });
        let trace_details = traced_program
            || (self.gpu.as_ref().unwrap().traced < 40
                && draw_var_os(switches, "ECHORA_GPU_LOG").is_some());
        let depth_storage = depth.filter(|_| trace_details).map(|texture| {
            (
                self.texture_storage(texture),
                self.texture_extent(texture).ok(),
                self.texture_storage(self.render.depth),
            )
        });
        // Each traced binding's texture, in binding order.
        let traced_textures = if traced_program {
            let mut bound_textures: Vec<_> = textures.iter().collect();
            bound_textures.sort_by_key(|(key, _)| **key);
            bound_textures
                .iter()
                .map(|(key, (source, sampler))| {
                    format!(
                        "{key:?}={} sampler {sampler:?}",
                        self.describe_sources(std::iter::once(source))
                    )
                })
                .collect::<Vec<_>>()
                .join(" ")
        } else {
            String::new()
        };
        let bound: Vec<String> = if traced_program {
            self.render
                .state
                .iter()
                .filter(|(key, _)| key.starts_with("BindProgram@"))
                .map(|(key, bind)| {
                    format!(
                        "{key}:program {:#x} bits {:#x} from buffer {:#x}",
                        bind.x[1], bind.x[2], bind.x[0]
                    )
                })
                .chain(
                    self.render
                        .named_uniform_bindings()
                        .map(|(key, bind)| format!("{key}:{:#x}+{:#x}", bind.x[3], bind.x[4])),
                )
                .collect()
        } else {
            Vec::new()
        };
        // A traced program's sampled targets, as the draw meets them, also
        // go through ECHORA_TARGET_TRACE (their contents when read, beside
        // those when written).
        if !traced_textures.is_empty() {
            let mut sampled: Vec<u64> = textures
                .values()
                .filter_map(|(source, _)| match source {
                    TextureSource::Target(key) | TextureSource::TargetView { key, .. } => {
                        Some(*key)
                    }
                    _ => None,
                })
                .collect();
            sampled.sort_unstable();
            sampled.dedup();
            self.trace_targets(
                &sampled,
                &[],
                &format!("sampled by draw {:016x}/{:016x}", keys.0, keys.1),
            )?;
        }
        // ECHORA_DRAW_UNIFORM_DUMP=<fragment or vertex key hex>[,...] with
        // ECHORA_DUMP_DIR (debugging): each draw of those programs writes
        // its uniform buffers whole, as uniforms-<key>-<present>-<n>-<stage>-
        // <binding>.bin (n counting draws within the present), from present
        // ECHORA_DRAW_UNIFORM_DUMP_FROM on (as ECHORA_DISPATCH_UNIFORM_DUMP).
        if let (Ok(wanted), Some(directory)) = (
            draw_var(switches, "ECHORA_DRAW_UNIFORM_DUMP"),
            draw_var_os(switches, "ECHORA_DUMP_DIR"),
        ) && wanted.split(',').any(|item| {
            item.trim() == format!("{:016x}", keys.1) || item.trim() == format!("{:016x}", keys.0)
        }) && draw_var(switches, "ECHORA_DRAW_UNIFORM_DUMP_FROM")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .is_none_or(|from| self.presented_frames >= from)
        {
            let directory = std::path::Path::new(&directory);
            let _ = std::fs::create_dir_all(directory);
            let prefix = format!(
                "uniforms-{:016x}-{:016x}-{}",
                keys.0, keys.1, self.presented_frames
            );
            let mut index = 0;
            while directory.join(format!("{prefix}-{index}.done")).exists() {
                index += 1;
            }
            // ECHORA_DRAW_UNIFORM_DUMP_MAX=N: the first N draws per present.
            let most = draw_var(switches, "ECHORA_DRAW_UNIFORM_DUMP_MAX")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or(usize::MAX);
            for ((stage, binding), bytes) in uniforms.iter().filter(|_| index < most) {
                let _ = std::fs::write(
                    directory.join(format!("{prefix}-{index}-{stage}-{binding}.bin")),
                    bytes,
                );
            }
            for ((stage, binding), &(guest, length)) in
                guest_uniforms.iter().filter(|_| index < most)
            {
                let mut bytes = vec![0; length];
                if core.memory.read(guest, &mut bytes).is_ok() {
                    let _ = std::fs::write(
                        directory.join(format!("{prefix}-{index}-{stage}-{binding}.bin")),
                        bytes,
                    );
                }
            }
            // Its storage buffers too, as the draw reads them, named by
            // stage and constant-buffer offset (with their GPU address in
            // a listing).
            if index < most {
                let mut listing = String::new();
                for &(stage, offset, gpu, size) in storage_entries.iter() {
                    if let Ok(bytes) = self.gpu_bytes(core, gpu, size) {
                        let _ = std::fs::write(
                            directory
                                .join(format!("{prefix}-{index}-storage-{stage}-{offset:x}.bin")),
                            bytes,
                        );
                    }
                    listing.push_str(&format!(
                        "stage {stage} c0+{offset:#x} gpu {gpu:#x} size {size:#x}\n"
                    ));
                }
                // And each bound uniform buffer's GPU range (NVN stage and
                // slot), to watch the bytes behind a constant bank.
                for (key, bind) in self.render.named_uniform_bindings() {
                    listing.push_str(&format!(
                        "uniform {key} gpu {:#x} size {:#x}\n",
                        bind.x[3], bind.x[4]
                    ));
                }
                let _ = std::fs::write(directory.join(format!("{prefix}-{index}.done")), listing);
            }
        }
        let bounded_writes = if writes_page_table {
            self.draw_shared_writes(stages, uniforms, page_table.address)
        } else {
            None
        };
        let backend = self.gpu.as_mut().unwrap();
        if traced_program {
            let line = format!(
                "trace textures present {} {:016x}/{:016x} base {base_vertex} buffer {:#x} {traced_textures}",
                self.presented_frames, keys.0, keys.1, command.x[0]
            );
            eprintln!("{line}");
            backend.note(line);
            // The colour state as snapshotted for this draw (blend enables).
            let color_state = self.render.properties("BindColorState");
            eprintln!(
                "trace color state {:016x}/{:016x} {color_state:?} blends {blends:?}",
                keys.0, keys.1
            );
            let line = format!(
                "trace program {:016x}/{:016x} bound {bound:?} depth test {} write {} {:?} bias {:?} stencil {:?} cull {:?} viewport {:?} scissor {:?} blends {:?} colors {:x?} view formats {:?} levels {:x?} uniforms {:?}",
                keys.0,
                keys.1,
                fixed.depth_test,
                fixed.depth_write,
                fixed.depth_compare,
                fixed.depth_bias,
                fixed.stencil,
                fixed.cull,
                fixed.viewport,
                fixed.scissor,
                blends,
                colors,
                self.render.color_formats,
                self.render.color_levels,
                uniforms
                    .iter()
                    .map(|(key, bytes)| (
                        *key,
                        bytes.len(),
                        bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .take(300)
                            .map(|word| f32::from_le_bytes(*word))
                            .collect::<Vec<_>>()
                    ))
                    .collect::<Vec<_>>()
            );
            eprintln!("{line}");
            backend.note(line);
        }
        if trace_details {
            backend.traced += 1;
            let floats = |bytes: &[u8], count: usize| -> Vec<f32> {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(count)
                    .map(|word| f32::from_le_bytes(*word))
                    .collect()
            };
            let vertices = streams
                .first()
                .map(|stream| {
                    let mut bytes = stream.data.clone();
                    if let Some((guest, length)) = stream.guest {
                        bytes = vec![0; length];
                        let _ = core.memory.read(guest, &mut bytes);
                    }
                    floats(&bytes, if traced_program { 64 } else { 9 })
                })
                .unwrap_or_default();
            let mut uniform_summary: Vec<String> = uniforms
                .iter()
                .map(|(key, bytes)| {
                    let count = if traced_program { 16 } else { 8 };
                    format!("{key:?}:{}B {:?}", bytes.len(), floats(bytes, count))
                })
                .collect();
            uniform_summary.sort();
            let polygon = self.render.properties("BindPolygonState");
            let polygon_trace = format!(
                "polygon bound {:#x?} props {polygon:?}",
                self.render
                    .state
                    .get("BindPolygonState")
                    .map(|bind| bind.x[1])
            );
            let index_sample = match &indices {
                Indices::U16(bytes) => bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .take(16)
                    .map(|index| u32::from(u16::from_le_bytes(*index)))
                    .collect::<Vec<_>>(),
                Indices::U32(bytes) => bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .take(16)
                    .map(|index| u32::from_le_bytes(*index))
                    .collect(),
                &Indices::Guest {
                    address,
                    bytes,
                    kind,
                } => {
                    let width = match kind {
                        vk::IndexType::UINT8_KHR => 1,
                        vk::IndexType::UINT16 => 2,
                        _ => 4,
                    };
                    let mut sample = [0u8; 64];
                    let sample = &mut sample[..(bytes as usize).min(16 * width)];
                    core.memory.read(address, sample).map_err(|trap| {
                        format!("reading guest indices at {address:#x}: {trap:?}")
                    })?;
                    if width == 1 {
                        sample.iter().map(|&index| u32::from(index)).collect()
                    } else if width == 2 {
                        sample
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|word| u32::from(u16::from_le_bytes(*word)))
                            .collect()
                    } else {
                        sample
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|word| u32::from_le_bytes(*word))
                            .collect()
                    }
                }
                // Still being written by the GPU.
                Indices::None | Indices::Shared { .. } => Vec::new(),
            };
            let line = format!(
                "trace draw {:016x}/{:016x} {polygon_trace} {:?} count {count} indices {index_sample:?} first {first} base {base_vertex} instances {instances}+{first_instance} fetch {:x?} cull {:?} {:?} blends {:?} mesh {:?} depth {:?} {depth_storage:x?} test {} write {} {:?} viewport {:?} scissor {:?} colors {:x?} attrs {:?} v0 {vertices:?} ubo {uniform_summary:?} textures {}",
                keys.0,
                keys.1,
                topology,
                vertex_fetch
                    .iter()
                    .map(|entry| (
                        entry.address,
                        entry.stride,
                        entry.divisor,
                        entry.format,
                        entry.size
                    ))
                    .collect::<Vec<_>>(),
                fixed.cull,
                fixed.front_face,
                blends
                    .iter()
                    .map(|blend| (blend.enable, blend.color, blend.alpha, blend.write_mask))
                    .collect::<Vec<_>>(),
                mesh_groups,
                depth,
                fixed.depth_test,
                fixed.depth_write,
                fixed.depth_compare,
                fixed.viewport,
                fixed.scissor,
                colors,
                attributes
                    .iter()
                    .map(|a| (a.location, a.offset, a.format))
                    .collect::<Vec<_>>(),
                textures.len(),
            );
            // Also to the log as it is made: a run stopped early (the
            // watchdog, a hang) never writes the report the notes go to.
            if traced_program {
                eprintln!("{line}");
            }
            backend.note(line);
        }
        // ECHORA_DUMP_DRAW also dumps a mesh draw's task and mesh stages
        // (as dispatches, at the end): their inputs, kept here.
        // ECHORA_DUMP_DRAW_FROM=N: draws are dumped from present N on.
        let dump_from = draw_var(switches, "ECHORA_DUMP_DRAW_FROM")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(0);
        // ECHORA_DUMP_DRAW_BASE=N: only draws with base vertex N (the same
        // patch drawn by two programs, compared in the simulator).
        let base_wanted = draw_var(switches, "ECHORA_DUMP_DRAW_BASE")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            .is_none_or(|wanted| wanted == base_vertex);
        let stage_dump = (self.presented_frames >= dump_from
            && base_wanted
            && draw_var(switches, "ECHORA_DUMP_DRAW").is_ok_and(|wanted| {
                wanted
                    .split(',')
                    .any(|item| u64::from_str_radix(item.trim(), 16) == Ok(keys.1))
            })
            && !self.dumped_dispatches.contains(&(keys.1 ^ 0x7461_736b))
            && !self.dumped_dispatches.contains(&(keys.1 ^ 0x6d65_7368))
            && !self.dumped_dispatches.contains(&(keys.1 ^ 0x7665_7274)))
        .then(|| {
            // Every uniform buffer's bytes, the guest-read ones included.
            let mut all = uniforms.clone();
            for (&key, &(guest, length)) in guest_uniforms.iter() {
                let mut bytes = vec![0; length];
                if core.memory.read(guest, &mut bytes).is_ok() {
                    all.insert(key, bytes);
                }
            }
            (stages.to_vec(), all, textures.clone(), page_table)
        });
        let vertex_fetch_dump = if stage_dump.is_some() {
            vertex_fetch.clone()
        } else {
            Vec::new()
        };
        let program_keys = if draw_var(switches, "ECHORA_VERTEX_TRACE_BASE")
            .ok()
            .and_then(|value| value.parse::<i32>().ok())
            == Some(base_vertex)
            && backend.programs.contains_key(&traced_variant)
        {
            traced_variant
        } else {
            built
        };
        let read_guest = |guest: u64, bytes: &mut [u8]| {
            core.memory
                .read(guest, bytes)
                .map_err(|trap| format!("reading guest bytes at {guest:#x}: {trap:?}"))
        };
        let draw = Draw {
            program: &backend.programs[&program_keys],
            blends,
            mesh: mesh_groups,
            colors,
            color_levels,
            color_layers,
            color_formats,
            depth,
            depth_level,
            depth_layer,
            attributes,
            streams,
            indices,
            count,
            first,
            base_vertex,
            instances,
            first_instance,
            uniforms,
            guest_uniforms,
            read_guest: Some(&read_guest),
            textures,
            storage,
            storage_in_place,
            uniforms_in_place,
            fixed,
            page_table,
            vertex_fetch,
            pool,
        };
        let mut colors_written = [0; MAX_COLOR_TARGETS];
        let mut color_places = [(0, 0); MAX_COLOR_TARGETS];
        let mut written = 0;
        for (index, &key) in draw.colors.iter().enumerate() {
            if key == 0 {
                continue;
            }
            *self.frame_target_draws.entry(key).or_default() += 1;
            colors_written[written] = key;
            color_places[written] = (draw.color_levels[index], draw.color_layers[index]);
            written += 1;
        }
        let colors_written = &colors_written[..written];
        let probe_target = colors_written.first().copied();
        let (draw_count, draw_instances) = (draw.count, draw.instances);
        let probe_level = draw.color_levels.first().copied().unwrap_or(0);
        let setup_end = timing.then(std::time::Instant::now);
        if echora_gpu::renderer::Renderer::labelling() {
            let label = format!(
                "present {} draw {:016x}/{:016x} count {} instances {} colors {:x?} depth {:x?} reads [{}]",
                self.presented_frames,
                keys.0,
                keys.1,
                draw.count,
                draw.instances,
                draw.colors,
                draw.depth,
                label_sources(draw.textures.values().map(|(source, _)| source))
            );
            backend.renderer.label(label);
        }
        let mut storage_results = 0;
        backend
            .renderer
            .next_draw_timing(self.presented_frames, keys, draw.colors, draw.depth);
        let result = backend.renderer.draw(&draw);
        if !read_spans.is_empty() {
            backend.queue_reads.record(
                backend.renderer.completed_serial(),
                backend.renderer.recorded_serial(),
                read_spans,
            );
        }
        for (key, token) in result? {
            let (Some(&(guest, base)), Some(bytes)) =
                (storage_written.get(&key), draw.storage.get(&key))
            else {
                continue;
            };
            storage_results += 1;
            backend.gpu_writes += 1;
            backend.pending_storage.push((
                token,
                guest..guest + bytes.len() as u64,
                key.1,
                keys.1,
                base,
            ));
        }
        let table_write_serial = writes_page_table.then(|| backend.renderer.recorded_serial());
        if storage_results > 0 {
            // (Not `stat`: the draw still borrows the programs.)
            *backend
                .notes
                .entry("stat: draw storage results".into())
                .or_default() += storage_results;
        }
        let timings = setup_end.zip(since).map(|(setup_end, since)| {
            [
                (setup_end - since).as_micros() as u64,
                setup_end.elapsed().as_micros() as u64,
            ]
        });
        // Only the trace switches below read it (a format per draw else).
        let draw_label = if draw_var_os(switches, "ECHORA_TARGET_TRACE").is_some()
            || draw_var_os(switches, "ECHORA_MEMORY_TRACE").is_some()
            || draw_var_os(switches, "ECHORA_DEPTH_TRACE_TEXEL").is_some()
        {
            format!("draw {:016x}/{:016x}", keys.0, keys.1)
        } else {
            String::new()
        };
        // ECHORA_GPU_UPLOAD_DUMP=<dir> with a traced program: each level of
        // the uploads it samples, once, as upload-<key>-<level>.ppm (RGB)
        // and .pgm (alpha).
        if let Some(directory) =
            draw_var_os(switches, "ECHORA_GPU_UPLOAD_DUMP").filter(|_| traced_program)
        {
            for (source, _) in draw.textures.values() {
                let TextureSource::Upload {
                    key,
                    width,
                    height,
                    levels,
                    ..
                } = source
                else {
                    continue;
                };
                for region in levels.iter().filter(|region| region.layer == 0) {
                    let level = region.level;
                    let path = std::path::Path::new(&directory)
                        .join(format!("upload-{key:x}-{width}x{height}-{level}.ppm"));
                    if path.exists() {
                        continue;
                    }
                    let Ok(texels) = backend.renderer.read_upload_level(*key, level) else {
                        continue;
                    };
                    let image = Image {
                        width: region.width,
                        height: region.height,
                        texels: texels.clone(),
                    };
                    let _ = std::fs::write(&path, image.ppm());
                    let mut pgm =
                        format!("P5\n{} {}\n255\n", region.width, region.height).into_bytes();
                    pgm.extend(texels.iter().map(|t| (t[3].clamp(0.0, 1.0) * 255.0) as u8));
                    let _ = std::fs::write(path.with_extension("pgm"), pgm);
                }
            }
        }
        // ECHORA_DUMP_DRAW=<fragment key>[,...] (debugging): the first draw
        // of each listed fragment program, for the simulator (`dump_draw`).
        if let Some(wanted) = draw_var_os(switches, "ECHORA_DUMP_DRAW")
            .filter(|_| self.presented_frames >= dump_from && base_wanted)
            && wanted
                .to_string_lossy()
                .split(',')
                .any(|item| u64::from_str_radix(item.trim(), 16) == Ok(keys.1))
            && self.dumped_dispatches.insert(keys.1)
        {
            let extent = probe_target
                .and_then(|key| backend.renderer.existing_target(key))
                .map(|target| (target.width, target.height));
            let result = dump_directory_at(keys.1, self.presented_frames).and_then(|directory| {
                Self::dump_draw(&mut backend.renderer, &directory, &draw, extent)
            });
            if let Err(error) = result {
                eprintln!("draw dump {:016x}: {error}", keys.1);
            }
        }
        if let Some(serial) = table_write_serial {
            if bounded_writes.is_some() {
                backend.stat("stat: draws with bounded page table writes", 1);
            }
            backend.record_page_table_write(serial, bounded_writes);
        }
        for (alias, plane) in block_writes {
            backend.renderer.copy_block_plane((alias, 0, 0), plane)?;
            backend.stat("stat: compressed blocks drawn copied in", 1);
        }
        if let Some((key, directory)) = snap.filter(|snap| Some(snap.0) == probe_target) {
            let sequence = self.sequence;
            let target = backend.renderer.existing_target(key).unwrap();
            let width = target.width;
            let texels = backend.renderer.read_target_level(key, probe_level)?;
            let peak = texels
                .iter()
                .map(|t| t[0].max(t[1]).max(t[2]))
                .fold(0f32, f32::max);
            let image = Image {
                width,
                height: texels.len() as u32 / width.max(1),
                texels: texels
                    .into_iter()
                    .map(|t| t.map(|value| value / (1.0 + value.max(0.0))))
                    .collect(),
            };
            let name = format!("snap-{sequence:05}-{:016x}.ppm", keys.1);
            std::fs::write(std::path::Path::new(&directory).join(name), image.ppm())
                .map_err(|error| error.to_string())?;
            backend.note(format!("snap {sequence:05} {:016x} peak {peak}", keys.1));
        }
        // ECHORA_GPU_PROBE=<fragment key>: the first 40 draws of that
        // program note the range of what they left in color target 0.
        if draw_var(switches, "ECHORA_GPU_PROBE")
            .is_ok_and(|wanted| wanted == format!("{:016x}", keys.1))
            && backend.probed < 40
        {
            backend.probed += 1;
            if let Some(target) = probe_target {
                let texels = backend.renderer.read_target_level(target, probe_level)?;
                let red: Vec<f32> = texels.iter().map(|texel| texel[0]).collect();
                let max = red.iter().copied().fold(0f32, f32::max);
                let mean = red.iter().map(|value| f64::from(*value)).sum::<f64>()
                    / red.len().max(1) as f64;
                backend.note(format!(
                    "probe {:016x} {target:x} level {probe_level} mean-r {mean:.4} max-r {max:.3} #{}",
                    keys.1, backend.probed
                ));
            }
        }
        let present = self.presented_frames;
        if let Some(watch) = draw_var_os(switches, "ECHORA_GPU_PIXEL_WATCH")
            .and_then(std::ffi::OsStr::to_str)
            .and_then(|setting| PixelWatchSelection::at(setting, present))
        {
            for (&target, &(level, layer)) in colors_written.iter().zip(&color_places) {
                let storage = self.texture_storage(target);
                if !watch
                    .targets
                    .iter()
                    .any(|selector| selector.matches(target, storage))
                {
                    continue;
                }
                let backend = self.gpu.as_mut().unwrap();
                for &(x, y) in &watch.pixels {
                    let Some(value) = backend
                        .renderer
                        .read_target_plane_pixel(target, level, layer, x, y)?
                    else {
                        continue;
                    };
                    if backend
                        .watched_pixels
                        .changed((target, level, layer), (x, y), value)
                    {
                        backend.note(format!(
                            "pixel watch present {present} {target:x} ({x},{y}) after {:016x}/{:016x} count {} instances {}: {value:?} level {level} layer {layer} storage {storage:x?}",
                            keys.0, keys.1, draw_count, draw_instances
                        ));
                    }
                }
            }
        }
        let backend = self.gpu.as_mut().unwrap();
        if let Some([setup, renderer]) = timings {
            backend.stat("stat: draw us setup", setup);
            backend.stat("stat: draw us renderer", renderer);
        }
        if let Some((stages, uniforms, textures, page_table)) = stage_dump.as_ref()
            && !mesh_draw
        {
            self.dump_vertex_stage(
                core,
                command,
                keys.1,
                stages,
                uniforms,
                textures,
                *page_table,
                (&vertex_fetch_dump, base_vertex, first_instance),
            );
        }
        if let Some((stages, uniforms, textures, page_table)) = stage_dump.filter(|_| mesh_draw) {
            self.dump_mesh_stages(
                core, command, keys.1, &stages, &uniforms, &textures, page_table,
            );
        }
        if draw_var_os(switches, "ECHORA_DISPATCH_SOURCE_LOG").is_some() {
            for key in colors_written {
                let storage = self.texture_storage(*key).unwrap_or(0);
                self.target_writers
                    .insert(*key, (keys.1, self.presented_frames, storage));
            }
        }
        self.trace_targets(colors_written, &color_places[..written], &draw_label)?;
        // ECHORA_DEPTH_TRACE_TEXEL=<x>,<y> with ECHORA_DEPTH_TRACE (debugging):
        // after each draw into the traced depth memory, that texel's depth
        // when the draw changed it (which draw put a shadow caster there).
        if let (Some(target), Ok(texel)) = (depth, draw_var(switches, "ECHORA_DEPTH_TRACE_TEXEL"))
            && self.depth_traced(target)
            && let Some((x, y)) = texel.split_once(',').and_then(|(x, y)| {
                Some((x.trim().parse::<u32>().ok()?, y.trim().parse::<u32>().ok()?))
            })
        {
            let format = self
                .gpu
                .as_ref()
                .unwrap()
                .renderer
                .existing_target(target)
                .map(|target| target.format);
            let size = if format == Some(vk::Format::D16_UNORM) {
                2
            } else {
                4
            };
            let renderer = &mut self.gpu.as_mut().unwrap().renderer;
            renderer.flush()?;
            if let Ok(bytes) = renderer.read_target_region_bytes(target, size, Some([x, y, 1, 1]))
                && bytes.len() >= size as usize
            {
                let value = if size == 2 {
                    f32::from(u16::from_le_bytes([bytes[0], bytes[1]])) / 65535.0
                } else {
                    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
                };
                if self.depth_texel_last != Some(value.to_bits()) {
                    self.depth_texel_last = Some(value.to_bits());
                    eprintln!(
                        "depth texel present {} after {draw_label} ({x},{y}) = {value:.6}",
                        self.presented_frames
                    );
                }
            }
        }
        // A debugging trace that cannot read its range says so; the draw
        // stands.
        if let Err(error) = self.trace_memory(core, &draw_label) {
            eprintln!("memory trace: {error}");
        }
        Ok(())
    }
}

/// A memory pool mirrored in a device-local buffer while compute shaders
/// use storage in it (`Renderer::resident_buffer`, keyed by `base`). The
/// pools the game puts storage in are CPU-cached: the CPU flushes ranges it
/// wrote (FlushMappedRange) and invalidates ranges it will read
/// (InvalidateMappedRange), which keeps the two copies in step without
/// comparing bytes. `guest_dirty` ranges are newer in guest memory (uploaded
/// before the next use), `gpu_dirty` ranges newer on the GPU (copied back
/// when the CPU or a CPU-executed command needs them).
#[derive(Clone, Debug)]
struct ResidentPool {
    base: u64,
    size: u64,
    /// The CPU reads the pool without invalidating (CPU_UNCACHED): GPU
    /// writes come back at every CPU wait.
    uncached: bool,
    /// The CPU can reach it (CPU_UNCACHED or CPU_CACHED): the page table
    /// maps its guest memory, not this copy.
    host_visible: bool,
    /// Aligned reports known to be the last writes to this mirror,
    /// with the exact timestamp passed to the GPU for each one.
    reports: super::FastMap<u64, (echora_gpu::SampleReport, u64)>,
    guest_dirty: Vec<std::ops::Range<u64>>,
    gpu_dirty: Vec<std::ops::Range<u64>>,
}

impl ResidentPool {
    /// A finished `NVNcounterData` can be recovered from the same 64-bit
    /// sum the resolve pass wrote to the destination. Never synthesize
    /// partial reports or read expired entries from the history ring.
    fn finished_report(&self, renderer: &Renderer, at: u64) -> Option<[u8; 16]> {
        let &(id, timestamp) = self.reports.get(&at)?;
        let count = renderer.completed_sample_count(id)?;
        let mut data = [0; 16];
        data[..8].copy_from_slice(&count.to_le_bytes());
        data[8..].copy_from_slice(&timestamp.to_le_bytes());
        Some(data)
    }

    /// Any overlapping write breaks the proof, even an unaligned one.
    /// No cost proportional to pool size on a large flush.
    fn forget_reports(&mut self, bytes: std::ops::Range<u64>) {
        Self::invalidate_reports(&mut self.reports, bytes);
    }

    fn invalidate_reports(
        reports: &mut super::FastMap<u64, (echora_gpu::SampleReport, u64)>,
        bytes: std::ops::Range<u64>,
    ) {
        if reports.is_empty() || bytes.is_empty() {
            return;
        }
        if bytes.end - bytes.start > 4096 {
            reports.retain(|&at, _| at >= bytes.end || at + 16 <= bytes.start);
        } else {
            for at in (bytes.start & !15..bytes.end).step_by(16) {
                reports.remove(&at);
            }
        }
    }

    fn contains(&self, guest: u64) -> bool {
        (self.base..self.base + self.size).contains(&guest)
    }
}

/// Add `range` to a sorted list of disjoint ranges, merging neighbours.
/// A stat name for a copy-back's call site, made once per site.
/// "stat: draw input waits from <file>:<line>" for a `resolve_draw_input`
/// caller, made once each.
fn wait_caller_stat(location: &'static std::panic::Location<'static>) -> &'static str {
    thread_local! {
        static NAMES: std::cell::RefCell<HashMap<(&'static str, u32), &'static str>> =
            std::cell::RefCell::new(HashMap::default());
    }
    NAMES.with(|names| {
        *names
            .borrow_mut()
            .entry((location.file(), location.line()))
            .or_insert_with(|| {
                Box::leak(
                    format!(
                        "stat: draw input waits from {}:{}",
                        location.file(),
                        location.line()
                    )
                    .into_boxed_str(),
                )
            })
    })
}

fn caller_stat(location: &'static std::panic::Location<'static>) -> &'static str {
    thread_local! {
        static NAMES: std::cell::RefCell<HashMap<(&'static str, u32), &'static str>> =
            std::cell::RefCell::new(HashMap::default());
    }
    NAMES.with(|names| {
        *names
            .borrow_mut()
            .entry((location.file(), location.line()))
            .or_insert_with(|| {
                Box::leak(
                    format!(
                        "stat: copy-back from {}:{}",
                        location.file(),
                        location.line()
                    )
                    .into_boxed_str(),
                )
            })
    })
}

pub(super) fn merge_ranges(ranges: &mut Vec<std::ops::Range<u64>>) {
    ranges.sort_unstable_by_key(|range| range.start);
    ranges.dedup_by(|next, previous| {
        if next.start <= previous.end {
            previous.end = previous.end.max(next.end);
            true
        } else {
            false
        }
    });
}

fn ranges_overlap(ranges: &[std::ops::Range<u64>], range: &std::ops::Range<u64>) -> bool {
    // Most guest reads lie above all resident writes. Check the two
    // extremes before searching what can be thousands of disjoint spans.
    let Some(last) = ranges.last() else {
        return false;
    };
    if range.start >= last.end || range.end <= ranges[0].start {
        return false;
    }
    let at = ranges.partition_point(|entry| entry.end <= range.start);
    ranges.get(at).is_some_and(|entry| entry.start < range.end)
}

fn add_range(ranges: &mut Vec<std::ops::Range<u64>>, range: std::ops::Range<u64>) {
    // Sequential counter records commonly append with a gap for
    // the comparison word, or extend the last interval.
    if let Some(last) = ranges.last_mut()
        && range.start >= last.end
    {
        if range.start == last.end {
            last.end = range.end;
        } else {
            ranges.push(range);
        }
        return;
    }
    // The list is sorted and disjoint. Search for the first touching
    // range, or the position where a new range belongs.
    let low = ranges.partition_point(|existing| existing.end < range.start);
    let Some(first) = ranges
        .get(low)
        .filter(|existing| existing.start <= range.end)
    else {
        ranges.insert(low, range);
        return;
    };
    if first.start <= range.start && range.end <= first.end {
        return;
    }
    let start = first.start.min(range.start);
    let end = first.end.max(range.end);
    let following = &ranges[low + 1..];
    if let Some(next) = following.first().filter(|next| next.start <= end) {
        if following.get(1).is_some_and(|next| next.start <= end) {
            let high = low + 1 + following.partition_point(|existing| existing.start <= end);
            ranges.splice(low..high, [start..end.max(ranges[high - 1].end)]);
        } else {
            ranges[low] = start..end.max(next.end);
            ranges.remove(low + 1);
        }
    } else {
        ranges[low] = start..end;
    }
}

/// Remove `range` from sorted, disjoint ranges. Returns whether any bytes
/// were removed.
fn remove_range(ranges: &mut Vec<std::ops::Range<u64>>, range: std::ops::Range<u64>) -> bool {
    if range.is_empty() {
        return false;
    }
    let low = ranges.partition_point(|existing| existing.end <= range.start);
    let Some(first) = ranges.get_mut(low) else {
        return false;
    };
    if first.start >= range.end {
        return false;
    }
    // Successive report writes often trim the front of the same range.
    if range.start <= first.start && range.end < first.end {
        first.start = range.end;
        return true;
    }
    let high = low + 1 + ranges[low + 1..].partition_point(|existing| existing.start < range.end);
    let remaining = [
        ranges[low].start..range.start,
        range.end..ranges[high - 1].end,
    ];
    let first = usize::from(remaining[0].is_empty());
    let end = remaining.len() - usize::from(remaining[1].is_empty());
    ranges.splice(low..high, remaining[first..end].iter().cloned());
    true
}

/// Return the gaps in a sorted, disjoint list, clipped to the request.
/// Skip earlier writes, then visit each overlapping write at most once.
fn uncovered_ranges(
    mut request: std::ops::Range<u64>,
    writes: &[std::ops::Range<u64>],
) -> impl Iterator<Item = std::ops::Range<u64>> + '_ {
    let first = writes.partition_point(|write| write.end <= request.start);
    let mut pending = writes[first..].iter();
    std::iter::from_fn(move || {
        while !request.is_empty() {
            let start = request.start;
            let Some(write) = pending.next().filter(|write| write.start < request.end) else {
                request.start = request.end;
                return Some(start..request.end);
            };
            request.start = write.end;
            if start < write.start {
                return Some(start..write.start);
            }
        }
        None
    })
}

/// The parts of a sorted list of disjoint ranges inside `range`.
fn ranges_within(
    ranges: &[std::ops::Range<u64>],
    range: std::ops::Range<u64>,
) -> Vec<std::ops::Range<u64>> {
    let low = ranges.partition_point(|existing| existing.end <= range.start);
    ranges[low..]
        .iter()
        .take_while(|existing| existing.start < range.end)
        .map(|existing| existing.start.max(range.start)..existing.end.min(range.end))
        .collect()
}

/// Uploads from CPU-uncached pools up to this size keep a copy of their
/// storage for exact change checks (see `Backend::shadows`).
const SHADOW_LIMIT: u64 = 16 << 20;

/// Granularity of upload storage hashes (see `Backend::storage_hashes`).
const STORAGE_CHUNK: u64 = 64 << 10;

/// Read guest storage into `bytes`, substituting zeros for unreadable pages.
fn read_storage_into(core: &Guest, base: u64, mut bytes: &mut [u8]) {
    if core.memory.read(base, bytes).is_ok() {
        return;
    }
    let mut address = base;
    let page_size = echora_shader_abi::PAGE_SIZE;
    while !bytes.is_empty() {
        let available = (page_size - address % page_size) as usize;
        let (chunk, rest) = bytes.split_at_mut(available.min(bytes.len()));
        if core.memory.read(address, chunk).is_err() {
            chunk.fill(0);
        }
        address += chunk.len() as u64;
        bytes = rest;
    }
}

/// A render condition's counter words as compared on the GPU where it was
/// set (`Nvn::gpu_word_condition`): its mode and counter address, the
/// outcome word conditional rendering reads, and when it was compared
/// (`Renderer::word_conditions_made`).
#[derive(Clone, Copy, Debug)]
pub(super) struct WordOutcome {
    mode: u64,
    address: u64,
    buffer: vk::Buffer,
    offset: u64,
    made: u64,
}

const SAMPLE_COUNT: usize = 256;
const SAMPLE_BYTES: usize = 64;
const SAMPLE_DATA: usize = SAMPLE_COUNT * SAMPLE_BYTES;
type TextureSample = [u8; SAMPLE_DATA + SAMPLE_COUNT / 8];

/// Hash the shape and either all the bytes of a small texture or 256
/// evenly spaced chunks and their readability mask.
pub(super) fn texture_sample(
    core: &Guest,
    base: u64,
    storage_size: u64,
    format: u32,
    dimensions: [u32; 3],
) -> u64 {
    // Each successful memory read fills its entire slice. Failed reads
    // fall back to sampling, which clears every unreadable chunk.
    thread_local! {
        static SCRATCH: std::cell::RefCell<TextureSample> =
            const { std::cell::RefCell::new([0; size_of::<TextureSample>()]) };
    }
    let seed = texture_sample_seed(format, dimensions);
    SCRATCH.with_borrow_mut(|data| {
        if storage_size <= SAMPLE_DATA as u64 {
            let bytes = &mut data[..storage_size as usize];
            if core.memory.read(base, bytes).is_ok() {
                return (seed ^ hash_bytes(bytes)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
        }
        match &core.memory {
            super::GuestMemory::Checked(memory) => {
                sample_into(data, seed, base, storage_size, |address, bytes| {
                    memory.read(address, bytes).is_ok()
                })
            }
            super::GuestMemory::View(view) => {
                // A contiguous live view can check all 256 chunks at once.
                // Keep the per-chunk fallback for partial and short reads.
                if storage_size > SAMPLE_DATA as u64
                    && let Ok(length) = usize::try_from(storage_size)
                    && let Some(ptr) = view.host_span(base, length)
                {
                    #[cfg(target_arch = "x86_64")]
                    if length <= 1 << 20 && std::is_x86_feature_detected!("avx2") {
                        // SAFETY: the whole range is live and separate from
                        // scratch, and the host supports AVX2.
                        #[allow(unsafe_code)]
                        unsafe {
                            gather_texture_sample(ptr, length, data);
                        }
                        return (seed ^ hash_bytes(data)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    }
                    return sample_into(data, seed, 0, storage_size, |offset, bytes| {
                        // SAFETY: sample_into selects offsets through length
                        // minus SAMPLE_BYTES. The entire span was checked
                        // above and scratch is separate from guest memory.
                        // As in GuestView::read, keep the live source raw.
                        #[allow(unsafe_code)]
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                ptr.add(offset as usize),
                                bytes.as_mut_ptr(),
                                SAMPLE_BYTES,
                            );
                        }
                        true
                    });
                }
                sample_into(data, seed, base, storage_size, |address, bytes| {
                    view.read(address, bytes).is_ok()
                })
            }
        }
    })
}

/// Gather the same 256 chunks as sample_into. For strides up to about
/// one page, prefetch both ends of each unaligned chunk 16 reads ahead.
///
/// # Safety
/// The caller supplies a readable span of 16 KiB to 1 MiB disjoint from
/// data and checks AVX2 support. Keep the live guest pointer raw.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_code)]
unsafe fn gather_texture_sample(ptr: *const u8, length: usize, data: &mut TextureSample) {
    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
    const AHEAD: usize = 16;
    let span = length - SAMPLE_BYTES;
    let offset = |i: usize| span * i / (SAMPLE_COUNT - 1);
    let (chunks, mask) = data.split_at_mut(SAMPLE_DATA);
    mask.fill(u8::MAX);
    let chunks = chunks.as_chunks_mut::<SAMPLE_BYTES>().0;
    let mut reads = chunks.iter_mut().enumerate();
    for (i, dst) in reads.by_ref().take(SAMPLE_COUNT - AHEAD) {
        // SAFETY: both indices are below SAMPLE_COUNT. Even the last
        // prefetched byte is within the checked mapping.
        unsafe {
            let next = ptr.add(offset(i + AHEAD));
            _mm_prefetch(next.cast(), _MM_HINT_T0);
            _mm_prefetch(next.add(SAMPLE_BYTES - 1).cast(), _MM_HINT_T0);
            std::ptr::copy_nonoverlapping(ptr.add(offset(i)), dst.as_mut_ptr(), SAMPLE_BYTES);
        }
    }
    for (i, dst) in reads {
        // SAFETY: the final copy ends exactly at length.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.add(offset(i)), dst.as_mut_ptr(), SAMPLE_BYTES);
        }
    }
}

fn texture_sample_seed(format: u32, [width, height, depth_or_layers]: [u32; 3]) -> u64 {
    u64::from(format) << 48
        ^ u64::from(width) << 24
        ^ u64::from(height)
        ^ u64::from(depth_or_layers) << 40
}

/// Segmented textures can fill just part of a chunk. Keep their
/// untouched bytes zero, including the tail of a short final piece.
fn sample_chunks(
    sample: u64,
    base: u64,
    storage_size: u64,
    read_chunk: impl Fn(u64, &mut [u8; SAMPLE_BYTES]) -> bool,
) -> u64 {
    sample_into(
        &mut [0; size_of::<TextureSample>()],
        sample,
        base,
        storage_size,
        read_chunk,
    )
}

fn sample_into(
    data: &mut TextureSample,
    sample: u64,
    base: u64,
    storage_size: u64,
    read_chunk: impl Fn(u64, &mut [u8; SAMPLE_BYTES]) -> bool,
) -> u64 {
    // Gather the same chunks before hashing so their cache misses
    // overlap. A bitmap distinguishes unreadable chunks from zeroes.
    let (chunks, read_mask) = data.split_at_mut(SAMPLE_DATA);
    read_mask.fill(u8::MAX);
    let span = storage_size.saturating_sub(SAMPLE_BYTES as u64);
    for (index, chunk) in chunks
        .as_chunks_mut::<SAMPLE_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let offset = span * index as u64 / (SAMPLE_COUNT - 1) as u64;
        if !read_chunk(base + offset, chunk) {
            read_mask[index / 8] &= !(1 << (index % 8));
            chunk.fill(0);
        }
    }
    (sample ^ hash_bytes(data)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    twox_hash::XxHash3_64::oneshot(bytes)
}

/// The sRGB encoding of a linear value in [0, 1].
fn linear_to_srgb(value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

/// Bytes one vertex attribute of `format` occupies.
fn attribute_format_size(format: vk::Format) -> u64 {
    use vk::Format as F;
    match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT | F::R8_USCALED | F::R8_SSCALED => 1,
        F::R8G8_UNORM
        | F::R8G8_SNORM
        | F::R8G8_UINT
        | F::R8G8_SINT
        | F::R16_UNORM
        | F::R16_SNORM
        | F::R16_UINT
        | F::R16_SINT
        | F::R16_SFLOAT
        | F::R8G8_USCALED
        | F::R8G8_SSCALED
        | F::R16_USCALED
        | F::R16_SSCALED => 2,
        F::R8G8B8_UNORM | F::R8G8B8_SNORM | F::R8G8B8_UINT | F::R8G8B8_SINT => 3,
        F::R16G16B16_UNORM
        | F::R16G16B16_SNORM
        | F::R16G16B16_UINT
        | F::R16G16B16_SINT
        | F::R16G16B16_SFLOAT => 6,
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_SFLOAT
        | F::R32G32_SFLOAT
        | F::R32G32_UINT
        | F::R32G32_SINT
        | F::R16G16B16A16_USCALED
        | F::R16G16B16A16_SSCALED => 8,
        F::R32G32B32_SFLOAT | F::R32G32B32_UINT | F::R32G32B32_SINT => 12,
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => 16,
        // Every other modeled vertex format is four bytes (RGBA8, RGB10A2,
        // R32, RG16, ...); 16 covers any larger one safely.
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R8G8B8A8_USCALED
        | F::R8G8B8A8_SSCALED
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_SNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::A2B10G10R10_SINT_PACK32
        | F::R32_SFLOAT
        | F::R32_UINT
        | F::R32_SINT
        | F::R16G16_UNORM
        | F::R16G16_SNORM
        | F::R16G16_UINT
        | F::R16G16_SINT
        | F::R16G16_SFLOAT
        | F::B10G11R11_UFLOAT_PACK32 => 4,
        _ => 16,
    }
}

#[cfg(test)]
mod program_tests {
    use super::{Arc, BoundProgram, GraphicsStageLayout, Stage, Translated};

    #[test]
    fn distinct_translations_of_the_same_guest_code_get_distinct_pipelines() {
        let translation = |stage| {
            Arc::new(Translated {
                abi_version: echora_shader_abi::ABI_VERSION,
                stage,
                spirv: Vec::new(),
                descriptors: Vec::new(),
                loaded_generics: 0,
                stored_generics: 0,
                stores: [0; 8],
                frag_colors: 0,
                frag_color_components: 0,
                cbuf_used_sizes: [0; 18],
                spec_constants: Vec::new(),
                push_fields: 0,
                texture_pool_bindings: 0,
            })
        };
        let mesh = translation(Stage::Mesh);
        let fragment = translation(Stage::Fragment);
        let bind = |mesh: Arc<Translated>| {
            BoundProgram::new(
                (4, 8),
                Box::new([mesh, fragment.clone()]),
                Box::new([(crate::nvn::Args::default(), GraphicsStageLayout::default()); 2]),
            )
        };

        let first = bind(mesh.clone());
        let same = bind(mesh);
        let variant = bind(translation(Stage::Mesh));
        assert_eq!(first.keys, variant.keys);
        assert_eq!(first.pipeline, same.pipeline);
        assert_ne!(first.pipeline, variant.pipeline);
    }
}

#[cfg(test)]
mod range_tests {
    use super::{add_range, dispatch_word, remove_range};

    #[test]
    fn indirect_dispatch_counts_cannot_bound_gpu_writes() {
        let bytes = [0xab; 20];
        for at in [4, 8, 12] {
            assert_eq!(dispatch_word(&bytes, at, true), None);
            assert_eq!(dispatch_word(&bytes, at, false), Some(0xabab_abab));
        }
        assert_eq!(dispatch_word(&bytes, 0, true), Some(0xabab_abab));
        assert_eq!(dispatch_word(&bytes, 16, true), Some(0xabab_abab));
        assert_eq!(dispatch_word(&bytes, 20, true), None);
    }

    #[test]
    fn uncovered_ranges_keep_exactly_the_bytes_without_newer_writes() {
        for mask in 0u32..256 {
            let mut writes = Vec::new();
            for at in 0..8 {
                if mask & (1 << at) != 0 {
                    add_range(&mut writes, at..at + 1);
                }
            }
            for start in 0..=8 {
                for end in start..=8 {
                    let gaps: Vec<_> = super::uncovered_ranges(start..end, &writes).collect();
                    assert!(gaps.iter().all(|gap| !gap.is_empty()));
                    assert!(gaps.windows(2).all(|pair| pair[0].end < pair[1].start));
                    let expected = (start..end).filter(|at| mask & (1 << at) == 0);
                    assert!(gaps.into_iter().flatten().eq(expected));
                }
            }
        }
    }

    #[test]
    fn overlap_bounds_agree_with_scanning_disjoint_ranges() {
        for mask in 0u32..256 {
            let mut writes = Vec::new();
            for at in 0..8 {
                if mask & (1 << at) != 0 {
                    add_range(&mut writes, at + 1..at + 2);
                }
            }
            for start in 0..10 {
                for end in start + 1..=10 {
                    let expected = writes.iter().any(|r| start < r.end && r.start < end);
                    assert_eq!(super::ranges_overlap(&writes, &(start..end)), expected);
                }
            }
        }
        let top = u64::MAX;
        let writes = [0..1, top - 1..top];
        assert!(!super::ranges_overlap(&writes, &(1..top - 1)));
        assert!(super::ranges_overlap(&writes, &(top - 1..top)));
    }

    #[test]
    fn ranges_merge_and_split() {
        let mut ranges = Vec::new();
        add_range(&mut ranges, 10..20);
        add_range(&mut ranges, 30..40);
        add_range(&mut ranges, 18..32);
        assert_eq!(ranges, [10..40]);
        add_range(&mut ranges, 0..5);
        add_range(&mut ranges, 12..20);
        add_range(&mut ranges, 0..2);
        assert_eq!(ranges, [0..5, 10..40]);
        let mut bridged = vec![0..5, 10..15, 20..25, 30..35];
        add_range(&mut bridged, 5..30);
        assert_eq!(bridged.as_slice(), std::slice::from_ref(&(0..35)));
        remove_range(&mut ranges, 15..25);
        assert_eq!(ranges, [0..5, 10..15, 25..40]);
        remove_range(&mut ranges, 0..12);
        assert_eq!(ranges, [12..15, 25..40]);
        assert!(!remove_range(&mut ranges, 100..200));
        assert!(!remove_range(&mut ranges, 13..13));
        assert_eq!(ranges, [12..15, 25..40]);
    }
}

/// The recompiler's view of a compute dispatch's bindings while it
/// translates the program: which constant buffer words are mapped GPU
/// addresses (c1, the stage's constants, and the bound uniform buffers;
/// c0 is built later, so its words count as pointers).
struct PointerProbe<'a, 'g> {
    nvn: &'a Nvn,
    core: &'a Guest<'g>,
    c1: &'a [u8],
}

impl PointerProbe<'_, '_> {
    /// The eight bytes at `offset` of constant buffer `index`.
    fn word(&self, index: u32, offset: u32) -> Option<u64> {
        let at = offset as usize;
        let mut word = [0u8; 8];
        match index {
            0 | 2 => return None,
            1 => word.copy_from_slice(self.c1.get(at..at + 8)?),
            index => {
                let bind = self
                    .nvn
                    .render
                    .bound_uniforms
                    .get(5, u64::from(index - 3))?;
                if u64::from(offset) + 8 > bind.x[4] {
                    return None;
                }
                self.read(bind.x[3] + u64::from(offset), &mut word)?;
            }
        }
        Some(u64::from_le_bytes(word))
    }

    fn read(&self, gpu: u64, word: &mut [u8; 8]) -> Option<()> {
        let guest = self.nvn.gpu_to_guest(gpu, 8).ok()?;
        self.core.memory.read(guest, word).ok()
    }

    fn mapped(&self, pointer: u64) -> bool {
        pointer != 0 && self.nvn.pool_for(pointer & !15).is_some()
    }
}

impl shader::Environment for PointerProbe<'_, '_> {
    fn is_storage_pointer(&mut self, index: u32, offset: u32) -> bool {
        index == 0
            || self
                .word(index, offset)
                .is_some_and(|pointer| self.mapped(pointer))
    }

    fn is_indirect_storage_pointer(&mut self, index: u32, offset: u32, indirect: u32) -> bool {
        if index == 0 {
            return true;
        }
        let Some(table) = self.word(index, offset) else {
            return false;
        };
        let mut word = [0u8; 8];
        self.read(table.wrapping_add(u64::from(indirect)), &mut word)
            .is_some_and(|()| self.mapped(u64::from_le_bytes(word)))
    }
}

/// The most a raw storage pointer binds: its memory pool's rest, up to this
/// (copied bindings carry it whole).
const NATIVE_STORAGE_SPAN: u64 = 4 << 20;

/// The storage buffer address and size (eight and four bytes) a compute
/// program reads at `descriptor`'s place in its c0 (`c0`, as filled)
/// outside the storage buffer entries. Words the tracking finds in other
/// constant buffers were constants, not addresses (floats 1.0 and 10.0 in
/// c1), so only c0 is read.
fn constant_pointer(descriptor: &shader::Descriptor, c0: &[u8]) -> Option<(u64, u64)> {
    if descriptor.cbuf_index != 0 {
        return None;
    }
    let at = descriptor.cbuf_offset as usize;
    let bytes = c0.get(at..at + 12)?;
    let gpu = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    let size = u64::from(u32::from_le_bytes(bytes[8..].try_into().unwrap()));
    Some((gpu, size))
}

/// Texture sources for a submission label: targets as `t<key>`, uploads
/// as `u<key>`.
fn label_sources<'a>(sources: impl Iterator<Item = &'a TextureSource>) -> String {
    sources
        .map(|source| match source {
            TextureSource::Null => "null".into(),
            TextureSource::Target(key) | TextureSource::TargetView { key, .. } => {
                format!("t{key:x}")
            }
            TextureSource::Upload { key, .. } => format!("u{key:x}"),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod vertex_format_tests {
    use super::vertex_format;
    use echora_shader_abi::{VertexLayout as L, VertexNumeric as N};

    #[test]
    fn vertex_formats_decode_by_name() {
        let decoded =
            |format| vertex_format(format).map(|f| (f.components, f.layout, f.numeric, f.bgra));
        assert_eq!(decoded(0).map(|f| f.0), Some(0));
        assert_eq!(decoded(1), Some((1, L::Bits8, N::Unorm, false))); // R8
        assert_eq!(decoded(19), Some((2, L::Bits16, N::Snorm, false))); // RG16SN
        assert_eq!(decoded(36), Some((3, L::Bits32, N::Sint, false))); // RGB32I
        assert_eq!(decoded(41), Some((4, L::Bits16, N::Float, false))); // RGBA16F
        assert_eq!(decoded(47), Some((4, L::Bits32, N::Uint, false))); // RGBA32UI
        assert_eq!(decoded(61), Some((4, L::Packed1010102, N::Unorm, false)));
        assert_eq!(decoded(105), Some((4, L::Packed1010102, N::Snorm, false)));
        assert_eq!(decoded(106), Some((4, L::Packed1010102, N::Sint, false)));
        assert_eq!(decoded(63), Some((3, L::Packed111110, N::Float, false)));
        assert_eq!(decoded(154), Some((4, L::Bits8, N::Unorm, true))); // BGRA8
        assert_eq!(decoded(50), None); // DEPTH16
        assert_eq!(decoded(66), None); // BC1
    }
}

/// `length` bytes of the file behind descriptor `file` at `at` (debugging
/// dumps), read without touching any mapping of it.
#[cfg(unix)]
fn read_file_range(file: i32, at: u64, length: u64) -> Option<Vec<u8>> {
    use std::os::unix::fs::FileExt as _;
    let mut bytes = vec![0u8; length as usize];
    std::fs::File::open(format!("/proc/self/fd/{file}"))
        .and_then(|file| file.read_exact_at(&mut bytes, at))
        .ok()?;
    Some(bytes)
}

/// Elsewhere the caller reads through guest memory instead.
#[cfg(not(unix))]
fn read_file_range(_file: i32, _at: u64, _length: u64) -> Option<Vec<u8>> {
    None
}

/// The directory a dump of program `key` at present `present` goes in:
/// ECHORA_DUMP_DIR, else the cache's echora/dispatch-dumps.
fn dump_directory_at(key: u64, present: u64) -> Result<std::path::PathBuf, String> {
    let root = match super::debug_var_os("ECHORA_DUMP_DIR") {
        Some(directory) => std::path::PathBuf::from(directory),
        None => std::env::var_os("XDG_CACHE_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|home| std::path::Path::new(&home).join(".cache"))
            })
            .ok_or("no cache directory")?
            .join("echora/dispatch-dumps"),
    };
    Ok(root.join(format!("{key:016x}-{present}")))
}

/// Whether gpu_draw measures its phases (the "stat: draw us/ns ..."
/// lines): with ECHORA_GPU_TIME (not 0) or the timeline on, as the
/// renderer's own GPU timing.
/// The debugging switches `gpu_draw_with_bindings` reads.
const DRAW_SWITCHES: &[&str] = &[
    "ECHORA_DEPTH_TRACE_TEXEL",
    "ECHORA_DISPATCH_SOURCE_LOG",
    "ECHORA_DRAW_STORAGE_RESIDENT",
    "ECHORA_DRAW_UNIFORM_DUMP",
    "ECHORA_DRAW_UNIFORM_DUMP_FROM",
    "ECHORA_DRAW_UNIFORM_DUMP_MAX",
    "ECHORA_DUMP_DIR",
    "ECHORA_DUMP_DRAW",
    "ECHORA_DUMP_DRAW_BASE",
    "ECHORA_DUMP_DRAW_FROM",
    "ECHORA_FETCH_BEYOND",
    "ECHORA_GPU_DUMP",
    "ECHORA_GPU_EQUAL_AS_LEQUAL",
    "ECHORA_GPU_FLOW",
    "ECHORA_GPU_INVERT_FACE",
    "ECHORA_GPU_LESS_AS_LEQUAL",
    "ECHORA_GPU_LOG",
    "ECHORA_GPU_NODEPTH",
    "ECHORA_GPU_NO_BLEND",
    "ECHORA_GPU_NO_CULL",
    "ECHORA_GPU_NO_INSTANCED",
    "ECHORA_GPU_PIXEL_WATCH",
    "ECHORA_GPU_PROBE",
    "ECHORA_GPU_SEQUENCE_AFTER",
    "ECHORA_GPU_SKIP",
    "ECHORA_GPU_SKIP_DRAW",
    "ECHORA_GPU_SKIP_DRAW_DEPTH",
    "ECHORA_GPU_SNAP",
    "ECHORA_GPU_TRACE_PROGRAM",
    "ECHORA_GPU_UPLOAD_DUMP",
    "ECHORA_MEMORY_TRACE",
    "ECHORA_TARGET_TRACE",
    "ECHORA_VERTEX_TRACE_BASE",
    "ECHORA_VERTEX_TRACE_REPORT",
    "ECHORA_VERTEX_TRACE_REPORT_EVERY",
    "ECHORA_VERTEX_TRACE_REPORT_FROM",
];

/// Whether any of `DRAW_SWITCHES` is set, checked once per switch
/// generation (each draw looked ~40 of them up, ~3% of the replay thread).
fn draw_switches_set() -> bool {
    use std::cell::Cell;
    thread_local! {
        static SET: Cell<Option<(u64, bool)>> = const { Cell::new(None) };
    }
    let generation = super::debug_generation();
    SET.with(|set| {
        if let Some((known, value)) = set.get()
            && known == generation
        {
            return value;
        }
        let value = DRAW_SWITCHES
            .iter()
            .any(|name| super::debug_var_os(name).is_some());
        set.set(Some((generation, value)));
        value
    })
}

/// `debug_var` for a draw switch: unset when none is (`draw_switches_set`).
fn draw_var(set: bool, name: &'static str) -> Result<String, std::env::VarError> {
    debug_assert!(DRAW_SWITCHES.contains(&name), "{name} is not a draw switch");
    if set {
        super::debug_var(name)
    } else {
        Err(std::env::VarError::NotPresent)
    }
}

/// `debug_var_os` for a draw switch (`draw_var`).
fn draw_var_os(set: bool, name: &'static str) -> Option<&'static std::ffi::OsStr> {
    debug_assert!(DRAW_SWITCHES.contains(&name), "{name} is not a draw switch");
    if set { super::debug_var_os(name) } else { None }
}

fn draw_phase_timing() -> bool {
    static GPU_TIME: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *GPU_TIME.get_or_init(|| std::env::var_os("ECHORA_GPU_TIME").is_some_and(|value| value != "0"))
        || crate::timeline::on()
}

/// The render state's key for a binding of `kind` (stage `stage`, if any)
/// at `slot`, as "{kind}/{stage}/{slot}" or "{kind}/{slot}": made once
/// each (draws looked a dozen up, each formatted anew).
pub(super) fn bind_key(kind: &'static str, stage: Option<u64>, slot: u64) -> &'static str {
    // The common kinds, stages and slots come from a table made once (a
    // map entry per lookup showed ~5% of the replay thread's samples).
    const KINDS: [&str; 5] = [
        "BindTexture",
        "BindImage",
        "BindUniformBuffer",
        "BindStorageBuffer",
        "BindVertexBuffer",
    ];
    const STAGES: usize = 9;
    const SLOTS: usize = 128;
    static TABLE: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    if let Some(kind_index) = KINDS.iter().position(|known| *known == kind)
        && stage.is_none_or(|stage| stage < STAGES as u64 - 1)
        && slot < SLOTS as u64
    {
        let table = TABLE.get_or_init(|| {
            let mut table = Vec::with_capacity(KINDS.len() * STAGES * SLOTS);
            for kind in KINDS {
                for stage in 0..STAGES {
                    for slot in 0..SLOTS {
                        let key = match stage {
                            0 => format!("{kind}/{slot}"),
                            stage => format!("{kind}/{}/{slot}", stage - 1),
                        };
                        table.push(&*Box::leak(key.into_boxed_str()));
                    }
                }
            }
            table
        });
        let stage_index = stage.map_or(0, |stage| stage as usize + 1);
        return table[(kind_index * STAGES + stage_index) * SLOTS + slot as usize];
    }
    thread_local! {
        static KEYS: std::cell::RefCell<
            HashMap<(usize, Option<u64>, u64), &'static str>,
        > = std::cell::RefCell::new(HashMap::default());
    }
    KEYS.with(|keys| {
        *keys
            .borrow_mut()
            .entry((kind.as_ptr() as usize, stage, slot))
            .or_insert_with(|| {
                let key = match stage {
                    Some(stage) => format!("{kind}/{stage}/{slot}"),
                    None => format!("{kind}/{slot}"),
                };
                Box::leak(key.into_boxed_str())
            })
    })
}

/// A vertex attribute's props (`parsed_vertex_state`): SetFormat's
/// format and relative offset, and its stream.
#[derive(Clone, Copy, Debug)]
pub(super) struct ParsedAttribute {
    format: u32,
    stream: u64,
    offset: u64,
}

/// A vertex stream's props (`parsed_vertex_state`).
#[derive(Clone, Copy, Debug)]
pub(super) struct ParsedStream {
    stride: u64,
    divisor: u64,
}

/// Exclusive byte end per Vulkan vertex binding. Keep holes below the last
/// consumed binding so that attributes retain their original binding numbers.
fn fixed_stream_extents(count: usize, attributes: &[VertexAttribute]) -> Vec<u64> {
    let mut extents = Vec::new();
    for attribute in attributes {
        let index = attribute.stream as usize;
        if index >= count {
            continue;
        }
        if index >= extents.len() {
            extents.resize(index + 1, 0);
        }
        let end = u64::from(attribute.offset) + attribute_format_size(attribute.format);
        extents[index] = extents[index].max(end);
    }
    extents
}

impl ParsedStream {
    /// Exclusive byte end of the last attribute fetched from this binding.
    fn byte_end(
        self,
        vertex_end: u64,
        first_instance: u32,
        instances: u32,
        attribute_end: u64,
    ) -> u64 {
        if instances == 0 {
            return 0;
        }
        let last = match u64::from(instances - 1).checked_div(self.divisor) {
            // The hardware adds the base instance after dividing the draw-relative index.
            Some(step) => u64::from(first_instance) + step,
            None => match vertex_end.checked_sub(1) {
                Some(vertex) => vertex,
                None => return 0,
            },
        };
        last.saturating_mul(self.stride)
            .saturating_add(attribute_end)
    }
}

#[cfg(test)]
mod vertex_stream_range_tests {
    use super::{ParsedStream, VertexAttribute, fixed_stream_extents, vk};

    #[test]
    fn fixed_fetch_only_binds_streams_reached_by_attributes() {
        let attribute = |stream, offset| VertexAttribute {
            location: 0,
            stream,
            offset,
            format: vk::Format::R32G32_SFLOAT,
        };
        // A procedural shader or a shader that pulls every input through the
        // page table uses no fixed bindings, even if the guest bound eight.
        assert!(fixed_stream_extents(8, &[]).is_empty());
        assert_eq!(
            fixed_stream_extents(8, &[attribute(2, 12), attribute(2, 4), attribute(0, 0)]),
            [8, 0, 20]
        );
        assert!(fixed_stream_extents(2, &[attribute(u32::MAX, 0)]).is_empty());
    }

    #[test]
    fn instance_divisor_advances_from_the_first_instance() {
        let stream = ParsedStream {
            stride: 16,
            divisor: 3,
        };
        // Four instances starting at seven fetch elements 7, 7, 7 and 8.
        assert_eq!(stream.byte_end(100, 7, 4, 12), 8 * 16 + 12);
    }

    #[test]
    fn vertex_range_includes_attributes_that_cross_a_stride() {
        let stream = ParsedStream {
            stride: 8,
            divisor: 0,
        };
        assert_eq!(stream.byte_end(4, 0, 1, 20), 3 * 8 + 20);
        assert_eq!(stream.byte_end(0, 0, 1, 20), 0);
        assert_eq!(
            ParsedStream {
                stride: 0,
                ..stream
            }
            .byte_end(4, 0, 1, 20),
            20
        );
    }
}

/// The vertex attribute and stream snapshots' props a draw reads.
#[derive(Debug)]
pub(super) struct ParsedVertexState {
    attributes: Vec<ParsedAttribute>,
    streams: Vec<ParsedStream>,
}

/// Disable vertex tracing without changing another specialization in the same stage.
fn without_vertex_trace_addresses(
    constants: &[echora_shader_abi::SpecConstant],
    values: &[(u32, u32)],
) -> Vec<(u32, u32)> {
    use echora_shader_abi::SpecMeaning::{VertexTraceHigh, VertexTraceLow};
    let mut untraced = values.to_vec();
    for constant in constants {
        if matches!(constant.meaning, VertexTraceLow | VertexTraceHigh)
            && let Some((_, value)) = untraced.iter_mut().find(|(id, _)| *id == constant.id)
        {
            *value = 0;
        }
    }
    untraced
}

/// ECHORA_LOOP_TRACE: the `loop_traces` key of a draw program's stage
/// (dispatches use their program key).
fn draw_loop_trace_key(keys: (u64, u64), stage: usize) -> u64 {
    keys.0 ^ keys.1.rotate_left(21) ^ (stage as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

#[cfg(test)]
mod binding_tests {
    use super::{DrawBindings, shader, vk};

    #[test]
    fn next_draw_reuses_storage_without_inheriting_descriptors_or_writes() {
        let mut bindings = DrawBindings::default();
        let key = (1, 5);
        let shared = (vk::Buffer::null(), 256, 32);
        bindings.uniforms.insert(key, vec![4; 32]);
        bindings.guest_uniforms.insert(key, (0x1000, 32));
        bindings.storage.insert(key, vec![7; 32]);
        bindings.storage_entries.push((1, 128, 0x2000, 32));
        bindings.storage_in_place.insert(key, shared);
        bindings.uniforms_in_place.insert(key, shared);
        bindings.storage_written.insert(key, (0x1000, 0x2000));
        for stage in &mut bindings.sampled_textures {
            stage.push(shader::SampledTexture {
                bank: 2,
                offset: 4,
                view: 1,
                sample_type: shader::SampleType::Unsigned,
            });
        }
        let capacity = bindings.uniforms_in_place.capacity();
        bindings.clear();
        assert_eq!(bindings.spare_uniforms.len(), 1);
        assert!(bindings.spare_uniforms[0].is_empty());
        assert!(bindings.uniforms.is_empty() && bindings.guest_uniforms.is_empty());
        assert!(bindings.storage.is_empty() && bindings.storage_entries.is_empty());
        assert!(bindings.uniforms_in_place.is_empty() && bindings.storage_in_place.is_empty());
        assert!(bindings.storage_written.is_empty());
        assert!(bindings.sampled_textures.iter().all(Vec::is_empty));
        assert!(capacity > 0);
        assert_eq!(bindings.uniforms_in_place.capacity(), capacity);
        bindings.clear();
        assert_eq!(bindings.spare_uniforms.len(), 1);
    }
}

#[cfg(test)]
mod bind_key_tests {
    use super::bind_key;

    #[test]
    fn bind_keys_name_kind_stage_and_slot() {
        assert_eq!(bind_key("BindTexture", Some(4), 7), "BindTexture/4/7");
        assert_eq!(bind_key("BindVertexBuffer", None, 3), "BindVertexBuffer/3");
        assert_eq!(
            bind_key("BindSeparateSampler", Some(1), 2),
            "BindSeparateSampler/1/2"
        );
        assert_eq!(bind_key("BindImage", Some(0), 200), "BindImage/0/200");
        let kind = String::from("BindUniformBuffer").leak();
        assert!(std::ptr::eq(
            bind_key(kind, Some(2), 5),
            bind_key("BindUniformBuffer", Some(2), 5)
        ));
    }
}

#[cfg(test)]
mod target_tests {
    use super::{Backend, Nvn};
    use crate::nvn::{Args, Command, Guest, GuestMemory};
    use echora_guest::{cpu::Cpu, memory::Memory};
    use std::collections::BTreeMap;

    #[test]
    fn queue_present_writes_only_requested_frames() {
        const CHILD: &str = "ECHORA_TEST_SELECTED_PRESENTS_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // The debug environment is snapshotted per process. A child also keeps
            // capture switches out of other concurrently running renderer tests.
            let directory = tempfile::tempdir().unwrap();
            let result = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "nvn::gpu::target_tests::queue_present_writes_only_requested_frames",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("ECHORA_CAPTURE_DIR", directory.path())
                .env("ECHORA_CAPTURE_PRESENTS", "2,4,5")
                .env("ECHORA_CAPTURE_EVERY", "3")
                .env("ECHORA_CAPTURE_FROM", "100")
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            let mut files: Vec<_> = std::fs::read_dir(directory.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name())
                .collect();
            files.sort();
            assert_eq!(
                files,
                ["frame-00002.png", "frame-00004.png", "frame-00005.png"]
            );
            return;
        }

        let mut nvn = Nvn {
            gpu: Backend::create(None).unwrap(),
            gpu_checked: true,
            ..Nvn::default()
        };
        let (queue, window, texture) = (0x100, 0x200, 0x300);
        nvn.initialize(queue, "Queue", Default::default()).unwrap();
        nvn.initialize(window, "Window", Default::default())
            .unwrap();
        nvn.objects.get_mut(&window).unwrap().state.insert(
            "Texture0".into(),
            Args {
                x: [texture, 0, 0, 0],
                ..Default::default()
            },
        );
        if let Some(backend) = &mut nvn.gpu {
            backend
                .renderer
                .target(texture, 2, 1, super::vk::Format::R8G8B8A8_UNORM)
                .unwrap();
        }
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let directory = std::path::PathBuf::from(std::env::var_os("ECHORA_CAPTURE_DIR").unwrap());
        for frame in 1..=6 {
            let rgba = [
                f32::from(frame & 1 != 0),
                f32::from(frame & 2 != 0),
                f32::from(frame & 4 != 0),
                1.0,
            ];
            let image = crate::nvn::Image {
                width: 2,
                height: 1,
                texels: vec![rgba; 2],
            };
            if let Some(backend) = &mut nvn.gpu {
                backend
                    .renderer
                    .clear_color(texture, None, super::vk::ClearColorValue { float32: rgba })
                    .unwrap();
            } else {
                nvn.images.insert(texture, image.clone());
            }
            core.cpu.regs[..3].copy_from_slice(&[queue, window, 0]);
            assert!(nvn.call("nvnQueuePresentTexture", &mut core).unwrap());
            while nvn.replay_paused() {
                nvn.resume_replay(&mut core).unwrap();
            }
            assert_eq!(nvn.presented_frames, frame);
            if matches!(frame, 2 | 4 | 5) {
                nvn.finish_png_capture().unwrap();
                let actual =
                    std::fs::read(directory.join(format!("frame-{frame:05}.png"))).unwrap();
                assert_eq!(actual, image.png(), "frame {frame}");
            }
        }
    }

    #[test]
    fn depth_textures_sample_initialized_guest_storage() {
        use crate::nvn::{Guest, GuestMemory};
        use echora_guest::{
            cpu::Cpu,
            memory::{Memory, READ, STATE_NORMAL, WRITE},
        };

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x10_0000;
        let (pool, texture) = (1, 2);
        let args = |x| crate::nvn::Args {
            x,
            ..Default::default()
        };
        let scalar = |value| args([value, 0, 0, 0]);
        let builder = BTreeMap::from([
            ("Storage".into(), args([pool, 0, 0, 0])),
            ("Width".into(), scalar(1)),
            ("Height".into(), scalar(1)),
            ("Depth".into(), scalar(2)),
            ("Target".into(), scalar(4)),
            ("Format".into(), scalar(50)),
        ]);
        let info = crate::nvn_format::info(50).unwrap();
        let layout = crate::nvn::texture_layout_layers(&builder, info, [1, 1, 1], 2, 1);
        let bytes = crate::nvn_format::block_linear_size(info, 1, 1, 1, layout, 1).0;
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([
                ("Storage".into(), args([base, 0x10000, 0, 0])),
                ("Flags".into(), scalar(0x24)),
            ]),
        )
        .unwrap();
        nvn.initialize(texture, "Texture", builder).unwrap();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x10000, READ | WRITE, STATE_NORMAL, "depth texture")
            .unwrap();
        for (layer, value) in [0x4000u16, 0xc000].into_iter().enumerate() {
            memory
                .write(base + layer as u64 * bytes / 2, &value.to_le_bytes())
                .unwrap();
        }
        let mut cpu = Cpu::default();
        let guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let source = nvn.guest_texture(&guest, texture).unwrap();
        let echora_gpu::draw::TextureSource::Upload { levels, .. } = &source else {
            panic!("initial depth comes from guest storage");
        };
        assert_eq!(
            levels.iter().map(|level| level.offset).collect::<Vec<_>>(),
            [0, 4]
        );
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        renderer.texture_view_for(&source).unwrap();
        for (layer, value) in [0x4000u16, 0xc000].into_iter().enumerate() {
            let image = renderer
                .read_upload_slice(texture, 0, layer as u32)
                .unwrap();
            assert_eq!(image.len(), 1);
            assert!((image[0][0] - f32::from(value) / 65535.0).abs() < 1e-5);
        }
    }

    fn texture_cache_fixture(flags: u64) -> Option<(Nvn, Memory, u64, u64)> {
        texture_cache_fixture_of_size(flags, 1024, 512)
    }

    fn texture_cache_fixture_of_size(
        flags: u64,
        width: u64,
        height: u64,
    ) -> Option<(Nvn, Memory, u64, u64)> {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let backend = Backend::create(None).ok()??;
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let (pool, texture) = (1, 2);
        let base = 0x10_0000;
        let stride = width * 4;
        let size = stride * height;
        let args = |x| Args {
            x,
            ..Default::default()
        };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([
                ("Storage".into(), args([base, size, 0, 0])),
                ("Flags".into(), scalar(flags)),
            ]),
        )
        .unwrap();
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([
                ("Storage".into(), args([pool, 0, 0, 0])),
                ("Width".into(), scalar(width)),
                ("Height".into(), scalar(height)),
                ("Stride".into(), scalar(stride)),
                ("Format".into(), scalar(37)),
            ]),
        )
        .unwrap();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, size, READ | WRITE, STATE_NORMAL, "texture storage")
            .unwrap();
        Some((nvn, memory, base, texture))
    }

    #[test]
    fn present_releases_materialized_uploads_and_preserves_pending_sources() {
        use super::{Sampler, TextureSource, has_large_texels};
        use std::sync::Arc;

        let Some((mut nvn, mut memory, base, texture)) =
            texture_cache_fixture_of_size(0x24, 128, 128)
        else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let expected: Vec<u8> = (0..(128 * 128 * 4))
            .map(|i| (i * 31 + i / 251) as u8)
            .collect();
        guest.memory.write(base, &expected).unwrap();
        let source = nvn.guest_texture(&guest, texture).unwrap();
        let TextureSource::Upload { texels, .. } = &source else {
            panic!("expected upload")
        };
        let original_bytes = Arc::downgrade(texels);

        // A different revision at the same key must leave our CPU data
        // available for the first real bind, including during a later frame.
        let mut stale = source.clone();
        let TextureSource::Upload { generation, .. } = &mut stale else {
            unreachable!()
        };
        *generation = generation.wrapping_add(1);
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .texture_view_for(&stale)
            .unwrap();
        drop(stale);
        nvn.present_frame(&mut guest, 0, texture).unwrap();
        assert!(has_large_texels(
            &nvn.gpu.as_ref().unwrap().textures[&texture].1
        ));
        assert!(
            nvn.gpu
                .as_ref()
                .unwrap()
                .pending_texel_releases
                .contains(&texture)
        );

        let sampler = Sampler::default();
        nvn.switch_render_queue(41, &mut guest).unwrap();
        nvn.remember_binding(10, texture, source.clone(), sampler, None);
        nvn.switch_render_queue(42, &mut guest).unwrap();
        nvn.remember_binding(20, texture, source.clone(), sampler, None);
        let list: Arc<[echora_gpu::pool::PoolEntry]> = vec![echora_gpu::pool::PoolEntry {
            texture: 2,
            sampler: 0,
            source: source.clone(),
            sampler_state: sampler,
        }]
        .into();
        nvn.pool_entry_cache.insert(
            0,
            crate::nvn::CachedPoolEntries {
                stamp: nvn.pool_list_stamp(0),
                entries: Arc::clone(&list),
                handles: vec![20],
                additional: vec![],
            },
        );
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .texture_view_for(&source)
            .unwrap();
        drop(source);
        nvn.present_frame(&mut guest, 0, texture).unwrap();
        let backend = nvn.gpu.as_ref().unwrap();
        assert!(!has_large_texels(&backend.textures[&texture].1));
        assert!(backend.pending_texel_releases.is_empty());
        assert!(
            original_bytes.upgrade().is_some(),
            "a held list is still a valid snapshot"
        );
        drop(list);
        assert!(
            original_bytes.upgrade().is_none(),
            "expired texture memos must release the final owner"
        );

        // The normal lookup and a new handle can bind the GPU-resident
        // image again without recreating a host copy. Check every channel.
        let rebound = nvn.guest_texture(&guest, texture).unwrap();
        assert!(!has_large_texels(&rebound));
        nvn.remember_binding(30, texture, rebound, sampler, None);
        let (rebound, _, _) = nvn.memoized_binding(30).unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        renderer.texture_view_for(&rebound).unwrap();
        let pixels = renderer.read_upload_level(texture, 0).unwrap();
        let actual: Vec<u8> = pixels
            .into_iter()
            .flatten()
            .map(|channel| (channel * 255.).round() as u8)
            .collect();
        assert_eq!(actual, expected);

        // The same key can be reused after release. A subsequent lookup must
        // recover the current guest bytes even within the same frame.
        renderer.forget_upload(texture);
        let restored = nvn.guest_texture(&guest, texture).unwrap();
        let TextureSource::Upload { texels, .. } = &restored else {
            unreachable!()
        };
        assert_eq!(texels.as_slice(), expected);
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .texture_view_for(&restored)
            .unwrap();
    }

    #[test]
    fn compressed_draw_plane_survives_finalization_and_preserves_untouched_blocks() {
        use super::vk;
        let Some((mut nvn, mut memory, base, texture)) = texture_cache_fixture(0x24) else {
            return;
        };
        let mut props = nvn.objects[&texture].builder.clone();
        let (texture, other) = (texture + 1, texture + 2);
        props.remove("Stride");
        for (key, value) in [
            ("Width", 20),
            ("Height", 12),
            ("Format", 73),
            ("Target", 4),
            ("Depth", 2),
            ("Levels", 3),
        ] {
            props.insert(
                key.into(),
                Args {
                    x: [value, 0, 0, 0],
                    ..Default::default()
                },
            );
        }
        nvn.initialize(texture, "Texture", props.clone()).unwrap();
        props.get_mut("Storage").unwrap().x[1] = 0x10000;
        nvn.initialize(other, "Texture", props).unwrap();
        let size = nvn.texture_storage_size(texture).unwrap() as usize;
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        core.memory.write(base, &vec![0x11; size]).unwrap();
        core.memory
            .write(base + 0x10000, &vec![0x88; size])
            .unwrap();
        let plane = (texture, 1, 1);
        let view = vk::Format::R32G32_UINT;
        nvn.ensure_render_target(texture).unwrap();
        nvn.evict_bindings();
        let (upload, backing) = nvn.resolve_sampled_texture(&mut core, texture).unwrap();
        assert!(matches!(upload, super::TextureSource::Upload { .. }));
        nvn.remember_binding(0x42, texture, upload, super::Sampler::default(), backing);
        let mut expected = vec![0x11; 3 * 2 * 8];
        let words = [0xfedc_ba98_u32, 0x7654_3210];
        for (x, y) in [(1, 0), (2, 1)] {
            let (alias, size) = nvn
                .block_alias_target(&core, 0, plane, view)
                .unwrap()
                .unwrap();
            assert_eq!(size, (3, 2));
            let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
            assert_eq!(renderer.read_target_bytes(alias, 8).unwrap(), expected);
            renderer
                .clear_color(
                    alias,
                    Some([x, y, 1, 1]),
                    vk::ClearColorValue {
                        uint32: [words[0], words[1], 0, 0],
                    },
                )
                .unwrap();
            renderer.copy_block_plane((alias, 0, 0), plane).unwrap();
            let at = ((y * 3 + x) * 8) as usize;
            expected[at..at + 4].copy_from_slice(&words[0].to_le_bytes());
            expected[at + 4..at + 8].copy_from_slice(&words[1].to_le_bytes());
        }

        // Clear just the second word of one block through the captured
        // RG32UI view. The rectangle is in view texels (compressed blocks).
        nvn.gpu_clear_color(
            &core,
            plane,
            [0, 0x1234_5678, 0, 0],
            Some([1, 0, 1, 1]),
            2,
            23,
        )
        .unwrap();
        expected[12..16].copy_from_slice(&0x1234_5678_u32.to_le_bytes());
        assert!(
            nvn.gpu_clear_color(&core, plane, [0; 4], None, 0xf, 0)
                .unwrap_err()
                .contains("compatible block view")
        );
        assert!(nvn.memoized_binding(0x42).is_none());
        assert!(
            matches!(nvn.texture_source(&core, texture).unwrap(), super::TextureSource::Target(key) if key == texture)
        );

        // The same slot can be reused before the first texture is finalized.
        let (alias, _) = nvn
            .block_alias_target(&core, 0, (other, 1, 1), view)
            .unwrap()
            .unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert_eq!(
            renderer.read_target_bytes(alias, 8).unwrap(),
            vec![0x88; expected.len()]
        );
        assert!(!renderer.target_keys_in_order().contains(&alias));
        core.cpu.regs[0] = texture;
        assert!(nvn.call("nvnTextureFinalize", &mut core).unwrap());
        let retired = crate::nvn::retired_texture((base, 73));
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        renderer
            .copy_block_plane((retired, 1, 1), (alias, 0, 0))
            .unwrap();
        assert_eq!(renderer.read_target_bytes(alias, 8).unwrap(), expected);
        renderer
            .copy_block_plane((retired, 1, 0), (alias, 0, 0))
            .unwrap();
        assert_eq!(
            renderer.read_target_bytes(alias, 8).unwrap(),
            vec![0x11; expected.len()]
        );
    }

    #[test]
    fn one_dimensional_storage_image_keeps_array_layers() {
        use echora_gpu::draw::ImageShape;
        let Some((mut nvn, mut memory, base, texture)) = texture_cache_fixture(0x24) else {
            return;
        };
        let props = &mut nvn.objects.get_mut(&texture).unwrap().builder;
        for (key, value) in [("Width", 8), ("Height", 3), ("Target", 3), ("Levels", 2)] {
            props.insert(
                key.into(),
                Args {
                    x: [value, 0, 0, 0],
                    ..Default::default()
                },
            );
        }
        props.remove("Stride");
        let (size, _) = crate::nvn::texture_storage(props).unwrap();
        assert_eq!(nvn.texture_storage_size(texture), Some(size));

        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let linear = base + (1 << 20);
        for layer in 0..3 {
            guest
                .memory
                .write(linear + layer * 32, &[0x40 + layer as u8; 32])
                .unwrap();
            guest
                .memory
                .write(linear + 96 + layer * 16, &[0x80 + layer as u8; 16])
                .unwrap();
        }
        for (level, width, address) in [(0, 8, linear), (1, 4, linear + 96)] {
            assert!(
                nvn.copy_texels(
                    &mut guest,
                    texture,
                    crate::nvn::TexelTransfer {
                        region: [0, 0, 0, width, 3, 1],
                        bases: [level, 0],
                        strides: [0; 2],
                    },
                    address,
                    true,
                )
                .is_ok()
            );
        }
        let source = nvn.guest_texture(&guest, texture).unwrap();
        let super::TextureSource::Upload {
            height,
            shape,
            texels,
            levels,
            ..
        } = &source
        else {
            panic!("expected a texture upload");
        };
        assert_eq!(*height, 1);
        assert_eq!(*shape, ImageShape::D1 { layers: 3 });
        assert_eq!(levels.len(), 6);
        for (index, region) in levels.iter().enumerate() {
            let (level, layer) = (index / 3, index % 3);
            assert_eq!(
                (region.level as usize, region.layer as usize),
                (level, layer)
            );
            assert_eq!(region.height, 1);
            let start = region.offset as usize;
            let end = start + region.width as usize * 4;
            assert!(
                texels[start..end]
                    .iter()
                    .all(|&byte| byte == ((level + 1) * 0x40 + layer) as u8)
            );
        }
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        renderer.texture_view_for(&source).unwrap();
        for level in 0..2 {
            for layer in 0..3 {
                let pixels = renderer.read_upload_slice(texture, level, layer).unwrap();
                assert_eq!(pixels.len(), 8 >> level);
                let expected = ((level + 1) * 0x40 + layer) as f32 / 255.0;
                for channel in pixels.iter().flatten() {
                    assert!((channel - expected).abs() < 1e-6);
                }
            }
        }
        let (target, _) = nvn.prepare_compute_image(texture).unwrap();
        nvn.initialize_new_targets(&guest);
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        let info = renderer.target_info(target).unwrap();
        assert_eq!((info.width, info.height), (8, 1));
        assert_eq!(info.shape, ImageShape::D1 { layers: 3 });
        for level in 0..2 {
            for layer in 0..3 {
                let width = 8 >> level;
                let expected = ((level + 1) * 0x40 + layer) as u8;
                assert_eq!(
                    renderer
                        .read_target_plane_bytes(target, level, layer, 4, [0, 0, width, 1])
                        .unwrap(),
                    vec![expected; width as usize * 4]
                );
            }
        }
    }

    #[test]
    fn layered_storage_images_find_the_compatible_rendered_alias() {
        use echora_gpu::draw::TextureSource;

        let Some((mut nvn, mut memory, _, template)) = texture_cache_fixture(0x24) else {
            return;
        };
        let (incompatible, rendered, storage) = (template + 1, template + 2, template + 3);
        let mut cpu = Cpu::default();
        let guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut props = nvn.objects[&template].builder.clone();
        props.remove("Stride");
        for (key, value) in [
            ("Width", 4),
            ("Height", 4),
            ("Format", 10),
            ("Target", 4),
            ("Depth", 2),
            ("Levels", 2),
        ] {
            props.insert(
                key.into(),
                Args {
                    x: [value, 0, 0, 0],
                    ..Default::default()
                },
            );
        }
        nvn.initialize(incompatible, "Texture", props.clone())
            .unwrap();
        props.get_mut("Depth").unwrap().x[0] = 3;
        nvn.initialize(rendered, "Texture", props.clone()).unwrap();
        nvn.initialize(storage, "Texture", props).unwrap();
        nvn.ensure_render_target(incompatible).unwrap();
        nvn.ensure_render_target(rendered).unwrap();
        nvn.gpu_clear_color(
            &guest,
            (incompatible, 0, 0),
            [1.0_f32, 0.0, 0.0, 1.0].map(f32::to_bits),
            None,
            0xf,
            0,
        )
        .unwrap();
        for level in 0..2 {
            for layer in 0..3 {
                let value = ((level * 3 + layer) + 1) as f32 / 8.0;
                nvn.gpu_clear_color(
                    &guest,
                    (rendered, level, layer),
                    [value, 0.0, 0.0, 1.0].map(f32::to_bits),
                    None,
                    0xf,
                    0,
                )
                .unwrap();
            }
        }

        nvn.ensure_render_target(storage).unwrap();
        assert!(
            nvn.gpu
                .as_ref()
                .unwrap()
                .renderer
                .target_is_undefined(storage)
        );
        let (target, _) = nvn.prepare_compute_image(storage).unwrap();
        nvn.initialize_new_targets(&guest);
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        for level in 0..2 {
            let side = 4 >> level;
            for layer in 0..3 {
                let value = ((level * 3 + layer) + 1) as f32 / 8.0;
                let bytes = renderer
                    .read_target_plane_bytes(target, level, layer, 4, [0, 0, side, side])
                    .unwrap();
                assert_eq!(bytes, value.to_le_bytes().repeat((side * side) as usize));
            }
        }
        assert_eq!(target, rendered);
        assert_eq!(
            nvn.resolve_target_with_levels(storage, 2, true),
            Some((rendered, 0))
        );
        match nvn.texture_source(&guest, storage).unwrap() {
            TextureSource::Target(key) => assert_eq!(key, rendered),
            source => panic!("expected the rendered alias, got {source:?}"),
        }
    }

    #[test]
    fn array_render_targets_keep_layers_above_sixty_four() {
        let Some((mut nvn, mut memory, _, array)) = texture_cache_fixture(0x24) else {
            return;
        };
        let mut cpu = Cpu::default();
        let guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let builder = nvn.objects[&array].builder.clone();
        let red = [1.0_f32, 0.0, 0.0, 1.0];
        let green = [0.0_f32, 1.0, 0.0, 1.0];
        for (texture, target, last_layer) in [(array + 1, 4, 65), (array + 2, 9, 71)] {
            let mut props = builder.clone();
            props.remove("Stride");
            props.get_mut("Storage").unwrap().x[1] = (texture - array) << 16;
            for (key, value) in [
                ("Width", 4),
                ("Height", 4),
                ("Depth", last_layer + 1),
                ("Target", target),
            ] {
                props.insert(
                    key.into(),
                    Args {
                        x: [value, 0, 0, 0],
                        ..Default::default()
                    },
                );
            }
            nvn.initialize(texture, "Texture", props).unwrap();
            let clears = [(0, green), (last_layer - 1, green), (last_layer, red)];
            for (layer, color) in clears {
                nvn.gpu_clear_color(
                    &guest,
                    (texture, 0, layer as u32),
                    color.map(f32::to_bits),
                    None,
                    0xf,
                    0,
                )
                .unwrap();
            }
            let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
            for (layer, color) in clears {
                let pixels = renderer
                    .read_target_slice(texture, 0, layer as u32)
                    .unwrap();
                assert_eq!(pixels, vec![color; 16]);
            }
        }
    }

    #[test]
    fn clearing_the_base_layer_preserves_the_other_texture_subresources() {
        let Some((mut nvn, mut memory, base, texture)) = texture_cache_fixture(0x24) else {
            return;
        };
        let props = &mut nvn.objects.get_mut(&texture).unwrap().builder;
        props.remove("Stride");
        for (key, value) in [
            ("Width", 8),
            ("Height", 8),
            ("Depth", 2),
            ("Target", 4),
            ("Levels", 2),
        ] {
            props.insert(
                key.into(),
                Args {
                    x: [value, 0, 0, 0],
                    ..Default::default()
                },
            );
        }
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let address = base + (1 << 20);
        for (level, byte) in [(0, 0x40), (1, 0x80)] {
            let extent = 8 >> level;
            guest
                .memory
                .write(address, &vec![byte; (extent * extent * 2 * 4) as usize])
                .unwrap();
            assert!(
                nvn.copy_texels(
                    &mut guest,
                    texture,
                    crate::nvn::TexelTransfer {
                        region: [0, 0, 0, extent, extent, 2],
                        bases: [level, 0],
                        strides: [0; 2],
                    },
                    address,
                    true,
                )
                .is_ok()
            );
        }
        let red = [1.0_f32, 0.0, 0.0, 1.0];
        nvn.gpu_clear_color(&guest, (texture, 0, 0), red.map(f32::to_bits), None, 0xf, 0)
            .unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert_eq!(
            renderer.read_target_slice(texture, 0, 0).unwrap(),
            vec![red; 64]
        );
        for (level, layer, byte) in [(0, 1, 0x40), (1, 0, 0x80), (1, 1, 0x80)] {
            let pixels = renderer.read_target_slice(texture, level, layer).unwrap();
            let channels = (8 >> level) * (8 >> level);
            assert_eq!(pixels.len(), channels);
            let expected = byte as f32 / 255.0;
            assert!(
                pixels
                    .iter()
                    .flatten()
                    .all(|pixel| (pixel - expected).abs() < 1e-6)
            );
        }
    }

    #[test]
    fn whole_level_copies_share_rows_when_the_upload_layout_matches() {
        let Some((mut nvn, mut memory, base, template)) = texture_cache_fixture(0x24) else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut props = nvn.objects[&template].builder.clone();
        props.remove("Stride");
        props.get_mut("Width").unwrap().x[0] = 1;
        props.get_mut("Height").unwrap().x[0] = 1;
        let source = base + (1 << 20);
        for (format, input, expected) in [
            (37, &[1, 2, 3, 4][..], &[1, 2, 3, 4][..]), // RGBA8
            (50, &[5, 6], &[5, 6, 0, 0]),               // D16 with end padding
            (
                54,
                &[0, 0, 128, 63, 9, 6, 7, 8],
                &[0, 0, 128, 63, 9, 0, 0, 0],
            ), // D32F+S8
        ] {
            let texture = template + format;
            props.get_mut("Format").unwrap().x[0] = format;
            nvn.initialize(texture, "Texture", props.clone()).unwrap();
            guest.memory.write(source, input).unwrap();
            let copied = nvn
                .copy_texels(
                    &mut guest,
                    texture,
                    crate::nvn::TexelTransfer {
                        region: [0, 0, 0, 1, 1, 1],
                        bases: [0; 2],
                        strides: [0; 2],
                    },
                    source,
                    true,
                )
                .ok()
                .flatten()
                .expect("whole-level rows");
            nvn.record_copied_level(texture, Some(copied));
            let rows =
                std::sync::Arc::downgrade(&nvn.gpu.as_ref().unwrap().copied_levels[&texture].1);
            let super::TextureSource::Upload {
                texels, generation, ..
            } = nvn.guest_texture(&guest, texture).unwrap()
            else {
                panic!("expected a texture upload");
            };
            assert_eq!(texels.as_slice(), expected);
            assert_eq!(generation, super::hash_bytes(expected));
            assert!(
                !nvn.gpu
                    .as_ref()
                    .unwrap()
                    .copied_levels
                    .contains_key(&texture)
            );
            if format == 37 {
                assert!(std::sync::Arc::ptr_eq(&texels, &rows.upgrade().unwrap()));
            } else {
                assert!(rows.upgrade().is_none());
            }
            nvn.gpu_forget_texture(texture);
            drop(texels);
            assert!(rows.upgrade().is_none());
        }
    }

    #[test]
    fn initializing_a_target_releases_host_texels_and_keeps_guest_writes_visible() {
        use echora_gpu::draw::TextureSource;
        let Some((mut nvn, mut memory, base, template)) = texture_cache_fixture(0x24) else {
            return;
        };
        // Small render-target planes are initialized on first use. The array
        // as a whole is 64 KiB, large enough to retire its host-side texels.
        let (texture, alias) = (template + 1, template + 2);
        let mut builder = nvn.objects[&template].builder.clone();
        builder.remove("Stride");
        for (name, value) in [("Width", 8), ("Height", 8), ("Target", 4), ("Depth", 256)] {
            builder.entry(name.into()).or_default().x[0] = value;
        }
        nvn.initialize(texture, "Texture", builder.clone()).unwrap();
        nvn.initialize(alias, "Texture", builder).unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        guest.memory.write(base, &[3, 5, 7, 255]).unwrap();
        nvn.ensure_render_target(texture).unwrap();
        nvn.initialize_new_targets(&guest);
        let backend = nvn.gpu.as_mut().unwrap();
        let TextureSource::Upload {
            generation, texels, ..
        } = &backend.textures[&texture].1
        else {
            panic!("expected a guest upload");
        };
        assert!(backend.renderer.has_upload(texture, *generation));
        assert!(texels.is_empty());
        assert_eq!(
            backend
                .renderer
                .read_target_plane_bytes(texture, 0, 0, 4, [0, 0, 1, 1])
                .unwrap(),
            [3, 5, 7, 255]
        );

        assert!(
            matches!(nvn.texture_source(&guest, alias).unwrap(), TextureSource::Target(key) if key == texture)
        );

        guest.memory.write(base, &[11, 13, 17, 255]).unwrap();
        nvn.gpu_invalidate(base..base + 4, None);
        let TextureSource::Upload { texels, .. } = nvn.guest_texture(&guest, texture).unwrap()
        else {
            panic!("expected the updated upload");
        };
        assert_eq!(texels[..4], [11, 13, 17, 255]);
    }

    #[test]
    fn sampled_storage_is_rechecked_on_each_present() {
        let Some((mut nvn, mut memory, base, texture)) =
            texture_cache_fixture_of_size(0x24, 64, 64)
        else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut generations = Vec::new();
        for red in [20, 20, 40] {
            nvn.presented_frames += 1;
            guest.memory.write(base, &[red, 0, 0, 255]).unwrap();
            let (source, backing) = nvn.resolve_sampled_texture(&mut guest, texture).unwrap();
            assert_eq!(
                backing,
                Some(super::TextureBacking::linear(base, 64 * 64 * 4))
            );
            let super::TextureSource::Upload {
                generation, texels, ..
            } = source
            else {
                panic!("expected guest texels");
            };
            generations.push(generation);
            assert_eq!(texels[..4], [red, 0, 0, 255]);
        }
        assert_eq!(generations[0], generations[1]);
        assert_ne!(generations[1], generations[2]);
    }

    #[test]
    fn a_small_flush_refreshes_a_large_cached_texture() {
        use echora_gpu::draw::TextureSource;

        let Some((mut nvn, mut memory, base, texture)) = texture_cache_fixture(0x24) else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let rgba = [255, 128, 64, 255];
        let offset = 256;
        let TextureSource::Upload { generation, .. } = nvn.guest_texture(&guest, texture).unwrap()
        else {
            panic!("expected the initial texture upload");
        };
        nvn.gpu_invalidate(base + offset..base + offset + 4, None);
        nvn.guest_texture(&guest, texture).unwrap();
        assert_eq!(
            nvn.gpu
                .as_ref()
                .unwrap()
                .stat_value("stat: texture uploads"),
            1
        );
        guest.memory.write(base + offset, &rgba).unwrap();
        nvn.gpu_invalidate(base + offset..base + offset + 4, None);
        let TextureSource::Upload {
            generation: updated,
            texels,
            ..
        } = nvn.guest_texture(&guest, texture).unwrap()
        else {
            panic!("expected the refreshed texture upload");
        };
        assert_ne!(updated, generation);
        assert_eq!(texels[offset as usize..][..4], rgba);
    }

    #[test]
    fn large_single_layer_uploads_generate_each_row_band_in_the_ring() {
        use crate::nvn_format;
        use echora_gpu::draw::{ImageShape, TextureSource};

        let (width, height) = (4096u32, 4101u32);
        let points = [(9, 0), (15, 4079), (30, 4080), (45, 4096), (55, height - 1)];
        for format in [37, 123] {
            // Linear RGBA8 and block-linear ASTC 5×5.
            let Some((mut nvn, mut memory, base, texture)) =
                texture_cache_fixture_of_size(0x24, width.into(), height.into())
            else {
                return;
            };
            let info = nvn_format::info(format).unwrap();
            let astc = info.block_height > 1;
            let levels = if astc { 2 } else { 1 };
            let layout = nvn_format::texture_layers(info, width, height, 1, 1, levels, 0, Some(0));
            if astc {
                let renderer = &nvn.gpu.as_ref().unwrap().renderer;
                if renderer.supports_astc_upload(
                    super::astc_vk_format(format).unwrap(),
                    ImageShape::D2 { layers: 1 },
                    width,
                    height,
                    levels,
                ) {
                    continue; // This host samples ASTC directly.
                }
                let props = &mut nvn.objects.get_mut(&texture).unwrap().builder;
                props.remove("Stride");
                props.get_mut("Format").unwrap().x[0] = format.into();
                props.insert(
                    "Levels".into(),
                    Args {
                        x: [levels.into(), 0, 0, 0],
                        ..Default::default()
                    },
                );
                props.insert(
                    "PackagedTextureLayout".into(),
                    Args {
                        x: [1, 0, 0, 0],
                        ..Default::default()
                    },
                );
                // A valid opaque constant-color block at every tiled address.
                let raw_size =
                    nvn_format::block_linear_size(info, width, height, 1, layout, levels).0;
                let mut block = [0xff; 16];
                block[..2].copy_from_slice(&[0xfc, 0xfd]);
                memory
                    .write(base, &block.repeat(raw_size as usize / 16))
                    .unwrap();
            }
            for (index, &(x, y)) in points.iter().enumerate() {
                let channel = 17 + 23 * index as u8;
                if astc {
                    let at = nvn_format::block_linear_offset(
                        info,
                        width,
                        height,
                        1,
                        layout,
                        x / info.block_width,
                        y / info.block_height,
                        0,
                    );
                    memory.write(base + at + 8, &[channel; 8]).unwrap();
                } else {
                    memory
                        .write(base + u64::from(y * width + x) * 4, &[channel; 4])
                        .unwrap();
                }
            }
            let mut cpu = Cpu::default();
            let guest = Guest {
                cpu: &mut cpu,
                memory: GuestMemory::Checked(&mut memory),
                counter: None,
            };
            let source = nvn.guest_texture(&guest, texture).unwrap();
            let TextureSource::Upload {
                texels,
                generation,
                format,
                ..
            } = &source
            else {
                panic!("expected an upload")
            };
            assert!(
                texels.is_empty(),
                "generated rows should already be on the GPU"
            );
            let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
            assert!(renderer.has_upload(texture, *generation));
            renderer
                .guest_sized_target(
                    7,
                    width,
                    height,
                    ImageShape::D2 { layers: 1 },
                    *format,
                    levels,
                )
                .unwrap();
            renderer.initialize_target(7, &source).unwrap();
            if astc {
                assert_eq!(
                    renderer
                        .read_target_plane_bytes(7, 1, 0, 4, [0, 0, 1, 1])
                        .unwrap(),
                    [255; 4]
                );
            }
            for (index, &(x, y)) in points.iter().enumerate() {
                let expected = [17 + 23 * index as u8; 4];
                assert_eq!(
                    renderer
                        .read_target_plane_bytes(7, 0, 0, 4, [x, y, 1, 1])
                        .unwrap(),
                    expected
                );
            }
        }
    }

    #[test]
    fn virtual_texture_uploads_follow_each_mapping_and_its_flushes() {
        use super::TextureBacking;
        let Some((mut nvn, mut memory, base, texture)) = texture_cache_fixture(0x24) else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let physical_pool = 1;
        let virtual_pool = 3;
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            virtual_pool,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([0, 2 << 20, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&texture)
            .unwrap()
            .builder
            .insert("Storage".into(), args([virtual_pool, 0, 0, 0]));
        let request = base + 0x10_0000;
        let map = |nvn: &mut Nvn, guest: &mut Guest, words: [u64; 4]| {
            for (index, word) in words.into_iter().enumerate() {
                guest
                    .memory
                    .write(request + index as u64 * 8, &word.to_le_bytes())
                    .unwrap();
            }
            guest.cpu.regs[..3].copy_from_slice(&[virtual_pool, 1, request]);
            assert!(nvn.call("nvnMemoryPoolMapVirtual", guest).unwrap());
            assert_eq!(guest.cpu.regs[0], 1);
        };
        map(&mut nvn, &mut guest, [physical_pool, 0x60_000, 0, 0x1000]);
        map(
            &mut nvn,
            &mut guest,
            [physical_pool, 0x40_000, 0x2000, 0x1000],
        );
        let backing =
            |nvn: &Nvn, start, size| nvn.texture_backing(&args([virtual_pool, start, 0, 0]), size);
        assert_eq!(
            backing(&nvn, 0x2100, 0xf00).unwrap(),
            TextureBacking::linear(base + 0x40_100, 0xf00)
        );
        assert!(backing(&nvn, 0x1000, 0x1000).is_err());
        assert_eq!(
            backing(&nvn, 0x1fff, 2).unwrap(),
            TextureBacking::Virtual {
                size: 2,
                pieces: vec![(1, base + 0x40_000..base + 0x40_001)],
            }
        );
        assert_eq!(nvn.gpu.as_ref().unwrap().single_mapping_textures.get(), 1);
        let red = [255, 0, 0, 255];
        let green = [0, 255, 0, 255];
        let blue = [0, 0, 255, 255];
        guest.memory.write(base + 0x60_000, &red).unwrap();
        // These bytes follow the first allocation physically but are not
        // mapped into the corresponding virtual offsets.
        guest.memory.write(base + 0x61_000, &blue).unwrap();
        guest.memory.write(base + 0x62_100, &blue).unwrap();
        guest.memory.write(base + 0x2100, &blue).unwrap();
        let physical = base + 0x40_100;
        guest.memory.write(physical, &green).unwrap();
        let (descriptor_pool, index) = (4, 256);
        nvn.render.state.insert(
            "SetTexturePool",
            Command {
                name: "nvnCommandBufferSetTexturePool",
                x: [0, descriptor_pool, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );
        nvn.texture_descriptors
            .entry(descriptor_pool)
            .or_default()
            .insert(index, args([texture, 0, 0, 0]));
        let upload = |nvn: &mut Nvn, guest: &mut Guest| {
            let entries = nvn.pool_entries(guest, 0, &[u64::from(index)]).unwrap();
            let super::TextureSource::Upload { texels, .. } = &entries[0].source else {
                panic!("expected a texture upload");
            };
            texels.clone()
        };
        let texels = upload(&mut nvn, &mut guest);
        assert_eq!(texels[..4], red);
        assert_eq!(texels[0x1000..0x1004], [0; 4]);
        assert_eq!(texels[0x2100..0x2104], green);

        // A newer GPU mirror is outside the range starting at the first
        // physical allocation. Refresh the memoized upload in this present.
        let backend = nvn.gpu.as_mut().unwrap();
        let resident = base + 0x40_000;
        let gpu_write = physical..physical + 4;
        backend.renderer.resident_buffer(resident, 0x3000).unwrap();
        backend
            .renderer
            .upload_resident(resident, 0x100, &blue)
            .unwrap();
        backend.resident.insert(
            resident,
            super::ResidentPool {
                base: resident,
                size: 0x3000,
                uncached: true,
                host_visible: true,
                reports: Default::default(),
                guest_dirty: Vec::new(),
                gpu_dirty: vec![gpu_write.clone()],
            },
        );
        super::add_range(&mut backend.dirty_index.get_mut().1, gpu_write);
        backend.gpu_writes += 1;
        assert_eq!(upload(&mut nvn, &mut guest)[0x2100..0x2104], blue);
        assert_eq!(
            guest.memory.read_u32(physical).unwrap(),
            u32::from_le_bytes(blue)
        );

        guest.memory.write(physical, &red).unwrap();
        nvn.gpu_invalidate(physical..physical + 4, None);
        assert_eq!(upload(&mut nvn, &mut guest)[0x2100..0x2104], red);

        // Transfer three pitch rows with an unmapped middle row. The
        // neighboring physical pages hold unrelated data.
        let input = base + 0x12_0000;
        let output = base + 0x13_0000;
        for (row, sample) in [0x31, 0x52, 0x73].into_iter().enumerate() {
            guest
                .memory
                .write(input + row as u64 * 0x1000, &[sample; 0x1000])
                .unwrap();
        }
        let transfer = crate::nvn::TexelTransfer {
            region: [0, 0, 0, 1024, 3, 1],
            bases: [0; 2],
            strides: [0; 2],
        };
        assert!(
            nvn.copy_texels(&mut guest, texture, transfer, input, true)
                .is_ok()
        );
        assert_eq!(
            guest.memory.read_u32(base + 0x61_000).unwrap(),
            u32::from_le_bytes(blue)
        );
        assert_eq!(
            guest.memory.read_u32(base + 0x62_100).unwrap(),
            u32::from_le_bytes(blue)
        );
        let updated = upload(&mut nvn, &mut guest);
        assert_eq!(updated[0..4], [0x31; 4]);
        assert_eq!(updated[0x2100..0x2104], [0x73; 4]);
        assert!(
            nvn.copy_texels(&mut guest, texture, transfer, output, false)
                .is_ok()
        );
        let mut read = [0xff; 0x3000];
        guest.memory.read(output, &mut read).unwrap();
        assert_eq!(&read[..0x1000], &[0x31; 0x1000]);
        assert_eq!(&read[0x1000..0x2000], &[0; 0x1000]);
        assert_eq!(&read[0x2000..], &[0x73; 0x1000]);

        map(&mut nvn, &mut guest, [0, 0, 0, 0x1000]);
        map(
            &mut nvn,
            &mut guest,
            [physical_pool, 0x2000, 0x2000, 0x1000],
        );
        assert_eq!(
            backing(&nvn, 0x2100, 0xf00).unwrap(),
            TextureBacking::linear(base + 0x2100, 0xf00)
        );
        let texels = upload(&mut nvn, &mut guest);
        assert_eq!(texels[..4], [0; 4]);
        assert_eq!(texels[0x2100..0x2104], blue);
    }

    #[test]
    fn sampled_view_inherits_texture_channels_until_it_overrides_them() {
        use super::{TextureSource, vk::ComponentSwizzle as C};
        let mut nvn = Nvn::default();
        let (pool, texture, handle) = (1, 2, 3);
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([(
                "Swizzle".into(),
                Args {
                    x: [4, 3, 2, 1],
                    ..Default::default()
                },
            )]),
        )
        .unwrap();
        nvn.render.state.insert(
            "SetTexturePool",
            Command {
                name: "nvnCommandBufferSetTexturePool",
                x: [0, pool, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );
        let components = |nvn: &Nvn| {
            let c = nvn
                .binding_sampler(handle, texture, &TextureSource::Target(texture))
                .components;
            [c.r, c.g, c.b, c.a]
        };
        assert_eq!(components(&nvn), [C::B, C::G, C::R, C::ONE]);
        let view = crate::nvn::Bag {
            kind: "TextureView".into(),
            ..Default::default()
        };
        nvn.views.insert((pool, handle as u32), view);
        assert_eq!(components(&nvn), [C::B, C::G, C::R, C::ONE]);
        nvn.views
            .get_mut(&(pool, handle as u32))
            .unwrap()
            .props
            .insert(
                "Swizzle".into(),
                Args {
                    x: [2, 3, 4, 5],
                    ..Default::default()
                },
            );
        assert_eq!(components(&nvn), [C::IDENTITY; 4]);
    }

    #[test]
    fn sampled_view_resolves_all_fields_from_the_queued_registration() {
        use super::{TextureSource, vk};
        use crate::nvn::{Bag, PreviousDescriptor, ReplacedRegistration};
        use echora_gpu::draw::ImageShape;
        let mut nvn = Nvn::default();
        let (pool, id) = (0x20, 3);
        nvn.render.state.insert(
            "SetTexturePool",
            Command {
                name: "nvnCommandBufferSetTexturePool",
                x: [0, pool, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );
        let args = |x| Args {
            x,
            ..Default::default()
        };
        let view = Bag {
            kind: "TextureView".into(),
            props: BTreeMap::from([
                ("Swizzle".into(), args([4, 3, 2, 5])),
                ("Levels".into(), args([1, 2, 0, 0])),
                ("Layers".into(), args([2, 3, 0, 0])),
                ("Format".into(), args([37, 0, 0, 0])),
            ]),
        };
        nvn.descriptor_epoch = 7;
        nvn.views.insert((pool, id), Bag::default());
        nvn.descriptor_history.insert(
            (pool, id),
            vec![PreviousDescriptor {
                epoch: 7,
                registration: ReplacedRegistration::Texture {
                    entry: Args::default(),
                    view: Some(view),
                },
            }],
        );
        let source = TextureSource::Upload {
            key: 2,
            generation: 1,
            format: vk::Format::R8G8B8A8_UNORM,
            width: 8,
            height: 8,
            shape: ImageShape::D2 { layers: 8 },
            texels: Default::default(),
            levels: Default::default(),
        };
        let sample = |nvn: &Nvn| nvn.binding_sampler((5 << 20) | u64::from(id), 2, &source);
        for epoch in [6, 7, 6] {
            nvn.select_descriptors(epoch);
            let sampler = sample(&nvn);
            if epoch == 6 {
                assert_eq!(sampler.view_levels, Some((1, 2)));
                assert_eq!(sampler.view_layers, Some((2, 3)));
                assert_eq!(sampler.components.r, vk::ComponentSwizzle::B);
                assert_eq!(sampler.format, Some(vk::Format::R8G8B8A8_UNORM));
            } else {
                assert_eq!(sampler.view_levels, None);
                assert_eq!(sampler.view_layers, None);
                assert_eq!(sampler.components.r, vk::ComponentSwizzle::IDENTITY);
                assert_eq!(sampler.format, None);
            }
        }
    }

    #[test]
    fn decoded_astc_views_keep_their_color_space_and_mip_range() {
        use super::{TextureSource, vk};
        use echora_gpu::draw::ImageShape;

        let mut nvn = Nvn::default();
        let (pool, index) = (1, 3);
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.render.state.insert(
            "SetTexturePool",
            Command {
                name: "nvnCommandBufferSetTexturePool",
                x: [0, pool, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );
        for (case, (encoded, view, upload, expected)) in [
            (
                121,
                135,
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::R8G8B8A8_SRGB,
            ),
            (
                135,
                121,
                vk::Format::R8G8B8A8_SRGB,
                vk::Format::R8G8B8A8_UNORM,
            ),
            (
                121,
                135,
                vk::Format::ASTC_4X4_UNORM_BLOCK,
                vk::Format::ASTC_4X4_SRGB_BLOCK,
            ),
            (
                121,
                136,
                vk::Format::R8G8B8A8_UNORM,
                vk::Format::ASTC_5X4_SRGB_BLOCK,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let texture = 2 + case as u64;
            nvn.initialize(
                texture,
                "Texture",
                BTreeMap::from([("Format".into(), args([encoded, 0, 0, 0]))]),
            )
            .unwrap();
            nvn.views.insert(
                (pool, index),
                crate::nvn::Bag {
                    kind: "TextureView".into(),
                    props: BTreeMap::from([
                        ("Format".into(), args([view, 0, 0, 0])),
                        ("Levels".into(), args([1, 0, 0, 0])),
                        ("Layers".into(), args([1, 2, 0, 0])),
                    ]),
                },
            );
            let source = TextureSource::Upload {
                key: texture,
                generation: 1,
                width: 4,
                height: 4,
                shape: ImageShape::D2 { layers: 4 },
                format: upload,
                texels: Default::default(),
                levels: Default::default(),
            };
            let sampler = nvn.binding_sampler(u64::from(index), texture, &source);
            assert_eq!(sampler.format, Some(expected));
            assert_eq!(sampler.view_levels, Some((1, 0)));
            assert_eq!(sampler.view_layers, Some((1, 2)));
        }
    }

    #[test]
    fn an_uncached_texture_observes_cpu_writes_between_draws_in_the_same_present() {
        use echora_gpu::draw::TextureSource;

        let Some((mut nvn, mut memory, base, texture)) =
            texture_cache_fixture_of_size(0x22, 32, 32)
        else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let (source, backing) = nvn.resolve_sampled_texture(&mut guest, texture).unwrap();
        let TextureSource::Upload { generation, .. } = source else {
            panic!("initial upload expected");
        };
        nvn.remember_binding(1, texture, source, super::Sampler::default(), backing);
        // CPU-uncached storage is coherent without a pool flush.
        let offset = 256;
        let rgba = [32, 64, 128, 255];
        guest.memory.write(base + offset, &rgba).unwrap();
        let TextureSource::Upload {
            generation: updated,
            texels,
            ..
        } = nvn.guest_texture(&guest, texture).unwrap()
        else {
            panic!("updated upload expected");
        };
        assert_ne!(updated, generation);
        assert_eq!(texels[offset as usize..][..4], rgba);
        assert!(
            nvn.memoized_binding(1).is_none(),
            "stale uncached handle was retained"
        );
        let (pool, index) = (4, 256_u32);
        nvn.render.state.insert(
            "SetTexturePool",
            Command {
                name: "nvnCommandBufferSetTexturePool",
                x: [0, pool, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );
        nvn.texture_descriptors.entry(pool).or_default().insert(
            index,
            Args {
                x: [texture, 0, 0, 0],
                ..Default::default()
            },
        );
        let first = nvn
            .pool_entries(&mut guest, 0, &[u64::from(index)])
            .unwrap();
        let new = [8, 16, 32, 255];
        guest.memory.write(base + offset, &new).unwrap();
        let second = nvn
            .pool_entries(&mut guest, 0, &[u64::from(index)])
            .unwrap();
        let TextureSource::Upload { texels, .. } = &second[0].source else {
            panic!("updated bindless upload expected");
        };
        assert_eq!(texels[offset as usize..][..4], new);
        assert!(!std::sync::Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn an_uncached_texture_sees_a_write_after_many_unchanged_frames() {
        use echora_gpu::draw::TextureSource;

        let Some((mut nvn, mut memory, base, texture)) = texture_cache_fixture(0x22) else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let TextureSource::Upload { generation, .. } = nvn.guest_texture(&guest, texture).unwrap()
        else {
            panic!("expected the initial texture upload");
        };
        for _ in 0..128 {
            nvn.presented_frames += 1;
            nvn.guest_texture(&guest, texture).unwrap();
        }
        assert_eq!(
            nvn.gpu
                .as_ref()
                .unwrap()
                .stat_value("stat: texture uploads"),
            1
        );
        nvn.presented_frames += 1;
        let rgba = [32, 64, 128, 255];
        let offset = 256;
        guest.memory.write(base + offset, &rgba).unwrap();
        let TextureSource::Upload {
            generation: updated,
            texels,
            ..
        } = nvn.guest_texture(&guest, texture).unwrap()
        else {
            panic!("expected the refreshed texture upload");
        };
        assert_ne!(updated, generation);
        assert_eq!(texels[offset as usize..][..4], rgba);
    }

    #[test]
    fn large_uncached_upload_refreshes_bytes_between_samples() {
        use echora_gpu::draw::TextureSource;

        let Some((mut nvn, mut memory, base, texture)) =
            texture_cache_fixture_of_size(0x22, 2048, 2050)
        else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let TextureSource::Upload { generation, .. } = nvn.guest_texture(&guest, texture).unwrap()
        else {
            panic!("expected the initial texture upload");
        };
        for _ in 0..2 {
            nvn.presented_frames += 1;
            nvn.guest_texture(&guest, texture).unwrap();
        }
        assert_eq!(
            nvn.gpu
                .as_ref()
                .unwrap()
                .stat_value("stat: texture uploads"),
            1
        );
        // The large upload must also see the change before another present.
        let rgba = [32, 64, 128, 255];
        let offset = 256;
        guest.memory.write(base + offset, &rgba).unwrap();
        let TextureSource::Upload {
            generation: updated,
            texels,
            ..
        } = nvn.guest_texture(&guest, texture).unwrap()
        else {
            panic!("expected the refreshed texture upload");
        };
        assert_ne!(updated, generation);
        assert_eq!(texels[offset as usize..][..4], rgba);
    }

    #[test]
    fn finalized_render_target_stays_visible_through_a_storage_alias() {
        use crate::nvn::{Bag, Guest, GuestMemory, retired_texture, write_shared};
        use echora_gpu::draw::TextureSource;
        use echora_guest::{cpu::Cpu, memory::Memory};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args { x, v: [0; 2] };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([0x10000, 0x10000, 0, 0]))]),
        )
        .unwrap();
        nvn.initialize(5, "Device", BTreeMap::new()).unwrap();
        let builder = BTreeMap::from([
            ("Device".into(), scalar(5)),
            ("Width".into(), scalar(8)),
            ("Height".into(), scalar(4)),
            ("Format".into(), scalar(52)),
            ("Storage".into(), args([1, 0, 0, 0])),
        ]);
        nvn.initialize(2, "Texture", builder.clone()).unwrap();
        nvn.initialize(3, "Texture", builder.clone()).unwrap();
        write_shared(nvn.bags.at(4)).insert(
            4,
            Bag {
                kind: "TextureBuilder".into(),
                props: builder,
            },
        );
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        cpu.regs[0] = 2;
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        nvn.gpu_clear_depth(&core, 2, Some(0.5), None).unwrap();
        assert_eq!(nvn.target_shape(2).unwrap().0, 8);
        assert!(nvn.call("nvnTextureFinalize", &mut core).unwrap());
        assert!(nvn.target_shape(2).is_err());

        let TextureSource::Target(key) = nvn.texture_source(&core, 3).unwrap() else {
            panic!("the alias must sample the retained target");
        };
        assert_eq!(key, retired_texture((0x10000, 52)));
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert!(renderer.existing_target(2).is_none());
        assert_eq!(
            renderer.read_target_bytes(key, 4).unwrap(),
            0.5_f32.to_le_bytes().repeat(32)
        );

        core.cpu.regs[..2].copy_from_slice(&[2, 4]);
        assert!(nvn.call("nvnTextureInitialize", &mut core).unwrap());
        assert_eq!(nvn.resolve_target(3), Some((2, 0)));
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert!(renderer.existing_target(key).is_none());
        assert_eq!(
            renderer.read_target_bytes(2, 4).unwrap(),
            0.5_f32.to_le_bytes().repeat(32)
        );
    }

    #[test]
    fn a_different_width_texture_does_not_consume_a_retained_target() {
        use crate::nvn::{Bag, Guest, GuestMemory, retired_texture, write_shared};
        use echora_gpu::draw::TextureSource;
        use echora_guest::{cpu::Cpu, memory::Memory};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x20_0000;
        let (pool, device, texture, alias, builder) = (1, 2, 3, 4, 5);
        let args = |x| Args { x, v: [0; 2] };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 0x10000, 0, 0]))]),
        )
        .unwrap();
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        let properties = |width| {
            BTreeMap::from([
                ("Device".into(), scalar(device)),
                ("Width".into(), scalar(width)),
                ("Height".into(), scalar(4)),
                ("Format".into(), scalar(10)),
                ("Storage".into(), args([pool, 0, 0, 0])),
            ])
        };
        nvn.initialize(texture, "Texture", properties(16)).unwrap();
        nvn.initialize(alias, "Texture", properties(16)).unwrap();
        write_shared(nvn.bags.at(builder)).insert(
            builder,
            Bag {
                kind: "TextureBuilder".into(),
                props: properties(4),
            },
        );
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let clear = [0.75_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&core, (texture, 0, 0), clear, None, 0xf, 0)
            .unwrap();
        core.cpu.regs[0] = texture;
        assert!(nvn.call("nvnTextureFinalize", &mut core).unwrap());
        core.cpu.regs[..2].copy_from_slice(&[texture, builder]);
        assert!(nvn.call("nvnTextureInitialize", &mut core).unwrap());

        // The smaller object may have its own attachment, whose allocation
        // has not written any of the larger target's bytes.
        nvn.ensure_render_target(texture).unwrap();
        let TextureSource::Target(key) = nvn.texture_source(&core, alias).unwrap() else {
            panic!("the wider texture lost its GPU texels when creating a different view");
        };
        assert_eq!(key, retired_texture((base, 10)));
        assert_eq!(
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .read_target_bytes(key, 4)
                .unwrap(),
            0.75_f32.to_le_bytes().repeat(64)
        );

        core.cpu.regs[0] = texture;
        assert!(nvn.call("nvnTextureFinalize", &mut core).unwrap());
        let TextureSource::Target(key) = nvn.texture_source(&core, alias).unwrap() else {
            panic!("retiring an untouched image discarded previously rendered texels");
        };
        assert_eq!(key, retired_texture((base, 10)));
        assert_eq!(
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .read_target_bytes(key, 4)
                .unwrap(),
            0.75_f32.to_le_bytes().repeat(64)
        );
    }

    #[test]
    fn sampling_an_untouched_target_keeps_texels_written_through_an_alias() {
        use crate::nvn::{Guest, GuestMemory, TexelTransfer};
        use echora_gpu::draw::TextureSource;
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};
        use echora_guest::{cpu::Cpu, memory::Memory};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args { x, v: [0; 2] };
        let scalar = |value| args([value, 0, 0, 0]);
        let (pool, rendered, sampled, linear) = (1, 2, 3, 4);
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([0x10000, 0x10000, 0, 0]))]),
        )
        .unwrap();
        let properties = BTreeMap::from([
            ("Width".into(), scalar(4)),
            ("Height".into(), scalar(4)),
            ("Format".into(), scalar(10)),
            ("Storage".into(), args([pool, 0, 0, 0])),
        ]);
        nvn.initialize(rendered, "Texture", properties.clone())
            .unwrap();
        nvn.initialize(sampled, "Texture", properties.clone())
            .unwrap();
        let mut linear_properties = properties;
        linear_properties.insert("Stride".into(), scalar(128));
        nvn.initialize(linear, "Texture", linear_properties)
            .unwrap();
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let output = 0x20000;
        memory
            .map(
                0x10000,
                0x10000,
                READ | WRITE,
                STATE_NORMAL,
                "texture backing",
            )
            .unwrap();
        memory
            .map(output, 0x1000, READ | WRITE, STATE_NORMAL, "texel readback")
            .unwrap();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let clear = [0.75_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&core, (rendered, 0, 0), clear, None, 0xf, 0)
            .unwrap();
        nvn.ensure_render_target(sampled).unwrap();
        assert!(
            nvn.gpu
                .as_ref()
                .unwrap()
                .renderer
                .target_is_undefined(sampled)
        );

        let TextureSource::Target(key) = nvn.texture_source(&core, sampled).unwrap() else {
            panic!("sampling must find the target with the rendered texels");
        };
        assert_eq!(key, rendered);
        let transfer = TexelTransfer {
            region: [0, 0, 0, 4, 4, 1],
            bases: [0; 2],
            strides: [0; 2],
        };
        assert!(
            nvn.gpu_read_texels(&mut core, sampled, transfer, output)
                .unwrap()
        );
        let expected = 0.75_f32.to_le_bytes().repeat(16);
        let mut readback = [0; 64];
        core.memory.read(output, &mut readback).unwrap();
        assert_eq!(readback.as_slice(), expected);
        assert_eq!(
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .read_target_bytes(key, 4)
                .unwrap(),
            expected
        );

        let (storage_image, _) = nvn.prepare_compute_image(sampled).unwrap();
        nvn.initialize_new_targets(&core);
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert_eq!(
            renderer.read_target_bytes(storage_image, 4).unwrap(),
            expected
        );
        assert_eq!(storage_image, rendered);

        let rect = Some([1, 0, 1, 1]);
        let update = [0.25_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&core, (storage_image, 0, 0), update, rect, 0xf, 0)
            .unwrap();
        assert!(
            nvn.gpu_read_texels(&mut core, sampled, transfer, output)
                .unwrap()
        );
        core.memory.read(output, &mut readback).unwrap();
        let mut expected = expected;
        expected[4..8].copy_from_slice(&0.25_f32.to_le_bytes());
        assert_eq!(readback.as_slice(), expected);
        assert_eq!(nvn.prepare_compute_image(linear).unwrap().0, linear);
    }

    #[test]
    fn clear_buffer_overwrites_rendered_storage_visible_through_texture_aliases() {
        use super::TextureSource;

        let Some((mut nvn, mut memory, base, texture)) =
            texture_cache_fixture_of_size(0x24, 512, 1024)
        else {
            return;
        };
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .set_resolution_scale(echora_gpu::renderer::Scale::ONE);
        nvn.objects
            .get_mut(&texture)
            .unwrap()
            .builder
            .get_mut("Height")
            .unwrap()
            .x[0] = 512;
        let size = 512 * 512 * 4;
        let gpu = 0x400_0000;
        let alias = 3;
        nvn.objects.get_mut(&1).unwrap().state.insert(
            "GpuAddress".into(),
            Args {
                x: [gpu, 0, 0, 0],
                ..Default::default()
            },
        );
        nvn.memory_pools.insert(1, None);
        nvn.initialize(alias, "Texture", nvn.objects[&texture].builder.clone())
            .unwrap();
        // This two-texel image straddles the end of the fill.
        let neighbor = 4;
        let mut desc = nvn.objects[&texture].builder.clone();
        desc.get_mut("Width").unwrap().x[0] = 2;
        desc.get_mut("Height").unwrap().x[0] = 1;
        desc.get_mut("Stride").unwrap().x[0] = 8;
        desc.get_mut("Storage").unwrap().x[1] = size - 4;
        nvn.initialize(neighbor, "Texture", desc).unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let clear = |nvn: &mut Nvn, core: &mut Guest, address, bytes, value| {
            nvn.execute_command(
                &Command {
                    name: "nvnCommandBufferClearBuffer",
                    x: [0, address, bytes, value, 0, 0, 0, 0],
                    v: [0; 8],
                    captured: Vec::new(),
                    states: Default::default(),
                },
                core,
            )
            .unwrap();
        };
        let red = [1.0_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&core, (neighbor, 0, 0), red, None, 15, 0)
            .unwrap();
        for archive in [false, true] {
            nvn.gpu_clear_color(&core, (texture, 0, 0), red, None, 15, 0)
                .unwrap();
            let key = if archive {
                core.cpu.regs[0] = texture;
                assert!(nvn.call("nvnTextureFinalize", &mut core).unwrap());
                let key = crate::nvn::retired_texture((base, 37));
                let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
                assert_eq!(
                    renderer.queue_target_archive(key).unwrap(),
                    echora_gpu::renderer::ArchiveRequest::Queued
                );
                renderer.flush().unwrap();
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while renderer.existing_target(key).is_some() {
                    assert!(std::time::Instant::now() < deadline);
                    renderer.finish_target_archives().unwrap();
                    std::thread::yield_now();
                }
                key
            } else {
                texture
            };
            // An offset fill omits the first texel, so the image still owns data.
            clear(&mut nvn, &mut core, gpu + 4, size - 4, 0);
            assert!(
                nvn.gpu
                    .as_ref()
                    .unwrap()
                    .renderer
                    .target_info(key)
                    .is_some()
            );
            // Queue a read of the original live attachment before its last guest
            // byte is replaced. Its Vulkan resources survive until that read ends.
            let read = (!archive).then(|| {
                nvn.gpu
                    .as_mut()
                    .unwrap()
                    .renderer
                    .queue_target_archive_read(key)
                    .unwrap()
            });
            clear(&mut nvn, &mut core, gpu, size, 0xdeadbeef);
            assert!(
                nvn.gpu
                    .as_ref()
                    .unwrap()
                    .renderer
                    .target_info(key)
                    .is_none(),
                "overwritten image persisted (archived={archive})"
            );
            let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
            assert_eq!(
                &renderer.read_target_bytes(neighbor, 4).unwrap()[4..8],
                &[255, 0, 0, 255]
            );
            let TextureSource::Upload { texels, .. } = nvn.texture_source(&core, alias).unwrap()
            else {
                panic!("alias still sees earlier rendering");
            };
            assert_eq!(
                &**texels,
                &0xdeadbeef_u32.to_le_bytes().repeat(size as usize / 4)
            );
            if let Some(read) = read {
                let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
                renderer.flush().unwrap();
                assert_eq!(&renderer.take_reads(&[read])[&read][..4], &[255, 0, 0, 255]);
            }
        }
    }

    #[test]
    fn whole_pitch_linear_texel_write_supersedes_old_rendering() {
        whole_texel_write_supersedes_old_rendering(64, true);
    }

    #[test]
    fn whole_dense_block_linear_texel_write_supersedes_old_rendering() {
        whole_texel_write_supersedes_old_rendering(64, false);
    }

    #[test]
    fn whole_padded_block_linear_texel_write_supersedes_old_rendering() {
        whole_texel_write_supersedes_old_rendering(60, false);
    }

    fn whole_texel_write_supersedes_old_rendering(width: u32, pitch_linear: bool) {
        use super::{Scale, TextureSource};
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let height = 16_u32;
        let Some((mut nvn, mut memory, base, texture)) =
            texture_cache_fixture_of_size(0x24, 64, height.into())
        else {
            return;
        };
        let padded = width < 64;
        let pitch_alias = 4;
        if padded {
            nvn.initialize(
                pitch_alias,
                "Texture",
                nvn.objects[&texture].builder.clone(),
            )
            .unwrap();
            memory.write(base, &[0x7b; 4096]).unwrap();
        }
        if !pitch_linear {
            let builder = &mut nvn.objects.get_mut(&texture).unwrap().builder;
            builder.get_mut("Width").unwrap().x[0] = width.into();
            builder.remove("Stride");
        }
        assert_eq!(
            nvn.texture_storage_size(texture),
            Some(u64::from(64 * height * 4))
        );
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .set_resolution_scale(Scale::ONE);
        let alias = 3;
        nvn.initialize(alias, "Texture", nvn.objects[&texture].builder.clone())
            .unwrap();
        let region_address = 0x20_0000;
        let source = region_address + 64;
        memory
            .map(
                region_address,
                8192,
                READ | WRITE,
                STATE_NORMAL,
                "texel input",
            )
            .unwrap();
        for (index, value) in [0, 0, 0, width, height, 1].into_iter().enumerate() {
            memory
                .write_u32(region_address + index as u64 * 4, value)
                .unwrap();
        }
        let expected: Vec<_> = (0..width * height)
            .flat_map(|pixel| [pixel as u8, (pixel >> 8) as u8, 0x33, 0xff])
            .collect();
        memory.write(source, &expected).unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let red = [1.0_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&core, (texture, 0, 0), red, None, 15, 0)
            .unwrap();
        if padded {
            nvn.gpu_clear_color(&core, (pitch_alias, 0, 0), red, None, 15, 0)
                .unwrap();
        }
        assert!(matches!(
            nvn.texture_source(&core, alias),
            Ok(TextureSource::Target(_))
        ));
        core.cpu.regs[..4].copy_from_slice(&[alias, 0, region_address, source]);
        assert!(nvn.call("nvnTextureWriteTexels", &mut core).unwrap());
        let TextureSource::Upload { texels, .. } = nvn.texture_source(&core, texture).unwrap()
        else {
            panic!("alias must see the new texels after a complete write");
        };
        assert_eq!(&**texels, &expected);
        if padded {
            assert!(matches!(
                nvn.texture_source(&core, pitch_alias),
                Ok(TextureSource::Target(key)) if key == pitch_alias
            ));
            let format = crate::nvn_format::info(37).unwrap();
            let shape = crate::nvn_format::level_block_shape(format, height, 1, 1, 0);
            let padding = crate::nvn_format::block_linear_offset_in(
                format, width, height, shape, width, 0, 0,
            );
            let mut byte = [0];
            core.memory.read(base + padding, &mut byte).unwrap();
            assert_eq!(byte, [0x7b]);
        }
    }

    #[test]
    fn partial_texel_write_updates_rendered_pixels_through_an_alias() {
        for (pitch_linear, scale) in [
            (true, super::Scale::ONE),
            (false, super::Scale::ONE),
            (false, super::Scale::new(2, 1).unwrap()),
        ] {
            check_partial_texel_write_through_an_alias(pitch_linear, scale);
        }
    }

    fn check_partial_texel_write_through_an_alias(pitch_linear: bool, scale: super::Scale) {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let Some((mut nvn, mut memory, _, texture)) = texture_cache_fixture_of_size(0x24, 64, 16)
        else {
            return;
        };
        if !pitch_linear {
            nvn.objects
                .get_mut(&texture)
                .unwrap()
                .builder
                .remove("Stride");
        }
        let alias = 3;
        nvn.initialize(alias, "Texture", nvn.objects[&texture].builder.clone())
            .unwrap();
        let region = 0x20_0000;
        let input = region + 64;
        let output = region + 4096;
        memory
            .map(region, 8192, READ | WRITE, STATE_NORMAL, "texel transfer")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .set_resolution_scale(scale);
        let red = [1.0_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&core, (texture, 0, 0), red, None, 15, 0)
            .unwrap();
        let patch = [0x23, 0x45, 0x67, 0xff];
        core.memory.write(input, &patch.repeat(7 * 4)).unwrap();
        let mut transfer = |texture, region_values: [u32; 6], address, name| {
            for (index, value) in region_values.into_iter().enumerate() {
                core.memory
                    .write(region + index as u64 * 4, &value.to_le_bytes())
                    .unwrap();
            }
            core.cpu.regs[..4].copy_from_slice(&[texture, 0, region, address]);
            assert!(nvn.call(name, &mut core).unwrap());
        };
        transfer(alias, [5, 3, 0, 7, 4, 1], input, "nvnTextureWriteTexels");
        transfer(
            texture,
            [0, 0, 0, 64, 16, 1],
            output,
            "nvnTextureReadTexels",
        );
        let mut actual = [0; 4096];
        core.memory.read(output, &mut actual).unwrap();
        for y in 0..16 {
            for x in 0..64 {
                let pixel = (y * 64 + x) * 4;
                let expected = if (5..12).contains(&x) && (3..7).contains(&y) {
                    patch
                } else {
                    [255, 0, 0, 255]
                };
                assert_eq!(actual[pixel..pixel + 4], expected, "texel ({x}, {y})");
            }
        }
    }

    #[test]
    fn archived_target_stays_visible_through_a_storage_alias() {
        use crate::nvn::{Bag, Guest, GuestMemory, retired_texture, write_shared};
        use echora_gpu::draw::TextureSource;
        use echora_guest::{cpu::Cpu, memory::Memory};

        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        backend
            .renderer
            .set_resolution_scale(echora_gpu::renderer::Scale::ONE);
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args { x, v: [0; 2] };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(5, "Device", BTreeMap::new()).unwrap();
        let mut builder = BTreeMap::from([
            ("Device".into(), scalar(5)),
            ("Width".into(), scalar(512)),
            ("Height".into(), scalar(512)),
            ("Format".into(), scalar(52)),
            ("Storage".into(), args([1, 0, 0, 0])),
        ]);
        nvn.initialize(2, "Texture", builder.clone()).unwrap();
        builder.insert("Storage".into(), args([6, 0, 0, 0]));
        nvn.initialize(3, "Texture", builder.clone()).unwrap();
        write_shared(nvn.bags.at(4)).insert(
            4,
            Bag {
                kind: "TextureBuilder".into(),
                props: builder,
            },
        );
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        cpu.regs[0] = 2;
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        // Two pool handles cover the same physical bytes. Recycle only the
        // one that originally supplied the finalized attachment.
        let initialize_pool = |nvn: &mut Nvn, core: &mut Guest, pool, address| {
            write_shared(nvn.bags.at(7)).insert(
                7,
                Bag {
                    kind: "MemoryPoolBuilder".into(),
                    props: BTreeMap::from([
                        ("Device".into(), scalar(5)),
                        ("Storage".into(), args([address, 0x20_0000, 0, 0])),
                    ]),
                },
            );
            core.cpu.regs[..2].copy_from_slice(&[pool, 7]);
            assert!(nvn.call("nvnMemoryPoolInitialize", core).unwrap());
            assert_eq!(core.cpu.regs[0], 1);
        };
        initialize_pool(&mut nvn, &mut core, 1, 0x10000);
        initialize_pool(&mut nvn, &mut core, 6, 0x10000);
        core.cpu.regs[0] = 2;
        nvn.gpu_clear_depth(&core, 2, Some(0.5), None).unwrap();
        assert!(nvn.call("nvnTextureFinalize", &mut core).unwrap());
        let archive = retired_texture((0x10000, 52));
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        let image = renderer.existing_target(archive).unwrap();
        assert_eq!(image.extent(0), (512, 512));
        assert_eq!(image.levels, 1);
        let archive_target = |renderer: &mut echora_gpu::renderer::Renderer, key| {
            assert_eq!(
                renderer.queue_target_archive(key).unwrap(),
                echora_gpu::renderer::ArchiveRequest::Queued
            );
            renderer.flush().unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while renderer.existing_target(key).is_some() {
                assert!(std::time::Instant::now() < deadline);
                renderer.finish_target_archives().unwrap();
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        archive_target(renderer, archive);

        core.cpu.regs[0] = 1;
        assert!(nvn.call("nvnMemoryPoolFinalize", &mut core).unwrap());
        let closed = nvn.texture_storage(archive);
        initialize_pool(&mut nvn, &mut core, 1, 0x400_0000);
        let mut new_desc = nvn.objects[&3].builder.clone();
        new_desc.insert("Storage".into(), args([1, 0, 0, 0]));
        nvn.initialize(8, "Texture", new_desc).unwrap();
        nvn.refresh_target_index();
        assert_eq!(nvn.resolve_target(8), None, "new pool inherited old texels");
        assert_eq!(closed, Some(0x10000));
        assert_eq!(nvn.texture_storage(archive), Some(0x10000));
        assert!(matches!(nvn.texture_object_backing(archive),
            Some(super::TextureBacking::Linear((0, range))) if range == (0x10000..0x110000)));
        let TextureSource::Target(key) = nvn.texture_source(&core, 3).unwrap() else {
            panic!("the alias must sample the retained target");
        };
        assert_eq!(key, retired_texture((0x10000, 52)));
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert!(renderer.existing_target(2).is_none());
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: target archives restored"], 1);
        assert_eq!(
            stats["stat: restored target archive image bytes"],
            512 * 512 * 4
        );
        assert!(stats["stat: restored target archive compressed bytes"] < 512 * 512 * 4);
        renderer.restore_archived_target(key).unwrap();
        assert!(
            !renderer
                .take_stats()
                .contains_key("stat: target archives restored")
        );
        assert_eq!(
            renderer.read_target_bytes(key, 4).unwrap(),
            0.5_f32.to_le_bytes().repeat(512 * 512)
        );

        core.cpu.regs[..2].copy_from_slice(&[2, 4]);
        assert!(nvn.call("nvnTextureInitialize", &mut core).unwrap());
        assert_eq!(nvn.resolve_target(3), Some((2, 0)));
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert!(renderer.existing_target(key).is_none());
        assert_eq!(
            renderer.read_target_bytes(2, 4).unwrap(),
            0.5_f32.to_le_bytes().repeat(512 * 512)
        );

        core.cpu.regs[0] = 2;
        assert!(nvn.call("nvnTextureFinalize", &mut core).unwrap());
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        archive_target(renderer, key);
        let injected_error = "injected texture restore failure";
        renderer.fatal = Some(injected_error.into());

        core.cpu.regs[..2].copy_from_slice(&[2, 4]);
        let error = nvn.call("nvnTextureInitialize", &mut core).unwrap_err();
        assert!(matches!(
            error,
            echora_guest::Trap::UnsupportedService { message, .. }
                if message.contains("moving a reused texture's target")
                    && message.contains(injected_error)
        ));
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert!(renderer.target_info(key).is_some());
        assert!(renderer.existing_target(key).is_none());
        assert!(renderer.existing_target(2).is_none());
        assert_eq!(renderer.fatal.as_deref(), Some(injected_error));
    }

    #[test]
    fn first_scissored_depth_clear_preserves_the_rest_of_guest_storage() {
        let Some((mut nvn, mut memory, base, texture)) = texture_cache_fixture(0x24) else {
            return;
        };
        let props = &mut nvn.objects.get_mut(&texture).unwrap().builder;
        for (key, value) in [("Width", 8), ("Height", 4), ("Stride", 32), ("Format", 52)] {
            props.insert(
                key.into(),
                Args {
                    x: [value, 0, 0, 0],
                    ..Default::default()
                },
            );
        }
        memory
            .write(base, &0.25_f32.to_le_bytes().repeat(32))
            .unwrap();
        let mut cpu = Cpu::default();
        let guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        nvn.render.scissor = Some([0, 0, 4, 4]);
        nvn.gpu_clear_depth(&guest, texture, Some(0.75), None)
            .unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        let pixels = renderer.read_target_bytes(texture, 4).unwrap();
        let expected: Vec<_> = [0.75_f32; 4]
            .into_iter()
            .chain([0.25; 4])
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(pixels, expected.repeat(4));
    }

    #[test]
    fn first_masked_color_clear_preserves_guest_channels() {
        let Some((mut nvn, mut memory, base, texture)) = texture_cache_fixture(0x24) else {
            return;
        };
        let props = &mut nvn.objects.get_mut(&texture).unwrap().builder;
        for (key, value) in [("Width", 8), ("Height", 4), ("Stride", 32), ("Format", 37)] {
            props.insert(
                key.into(),
                Args {
                    x: [value, 0, 0, 0],
                    ..Default::default()
                },
            );
        }
        memory.write(base, &[17, 77, 100, 190].repeat(32)).unwrap();
        let mut cpu = Cpu::default();
        let guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let green = [0.0_f32, 1.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&guest, (texture, 0, 0), green, None, 2, 0)
            .unwrap();
        let pixels = nvn
            .gpu
            .as_mut()
            .unwrap()
            .renderer
            .read_target_bytes(texture, 4)
            .unwrap();
        assert_eq!(pixels, [17, 255, 100, 190].repeat(32));
    }

    #[test]
    fn polygon_offset_enables_select_only_the_current_raster_mode() {
        use super::vk::PolygonMode;
        for (mode, expected) in [PolygonMode::POINT, PolygonMode::LINE, PolygonMode::FILL]
            .into_iter()
            .enumerate()
        {
            for enables in 0..16 {
                assert_eq!(
                    super::polygon_raster(mode as u64, enables),
                    (expected, enables & (1 << mode) != 0)
                );
            }
        }
    }

    #[test]
    fn repeated_raster_snapshots_keep_latest_arguments_and_separate_blend_slots() {
        let mut raster = super::RasterBindings::default();
        let mut state = Default::default();
        let blend = |slot, src| {
            let mut cmd = Command {
                name: "nvnCommandBufferBindBlendState",
                x: [0; 8],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            };
            cmd.states = vec![BTreeMap::from([
                (
                    "BlendTarget".into(),
                    Args {
                        x: [slot, 0, 0, 0],
                        ..Default::default()
                    },
                ),
                (
                    "BlendFunc".into(),
                    Args {
                        x: [src, 6, 2, 1],
                        ..Default::default()
                    },
                ),
            ])]
            .into();
            cmd
        };
        let mut first = blend(3, 5);
        let kind = "BindBlendState";
        raster.bind(kind, &first, &mut state);
        let saved = raster.blends[3];
        raster.bind(kind, &blend(1, 16), &mut state);
        first.x[1] = 42;
        first.v[2] = 17;
        first.captured.push(11);
        raster.bind(kind, &first, &mut state);
        let latest = &state["BindBlendState/3"];
        assert_eq!(latest.x, first.x);
        assert_eq!(latest.v, first.v);
        assert_eq!(latest.captured, first.captured);
        assert_eq!(raster.blends[3], saved);
        assert_eq!(raster.unknown_factors, [(1, [16, 6, 2, 1])]);
        raster.bind(kind, &blend(3, 16), &mut state);
        assert_ne!(raster.blends[3], saved);
        raster.bind(kind, &first, &mut state);
        assert_eq!(raster.blends[3], saved);
        assert_eq!(raster.unknown_factors, [(1, [16, 6, 2, 1])]);
    }

    #[test]
    fn raster_bindings_replace_only_their_own_fields_and_follow_the_queue() {
        use super::{Blend, vk};
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn {
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args {
            x,
            ..Default::default()
        };
        let bind = |nvn: &mut Nvn, guest: &mut Guest, name, props| {
            nvn.execute_command(
                &Command {
                    name,
                    x: [0; 8],
                    v: [0; 8],
                    captured: Vec::new(),
                    states: vec![props].into(),
                },
                guest,
            )
            .unwrap();
        };
        nvn.switch_render_queue(1, &mut guest).unwrap();
        let blend = |factors| {
            BTreeMap::from([
                ("BlendTarget".into(), args([3, 0, 0, 0])),
                ("BlendFunc".into(), args(factors)),
                ("BlendEquation".into(), args([3, 2, 0, 0])),
            ])
        };
        bind(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindBlendState",
            blend([5, 6, 2, 1]),
        );
        bind(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindColorState",
            BTreeMap::from([
                ("BlendEnable/3".into(), args([3, 1, 0, 0])),
                ("LogicOp".into(), args([7, 0, 0, 0])),
            ]),
        );
        bind(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindChannelMaskState",
            BTreeMap::from([(
                "ChannelMask/3".into(),
                Args {
                    x: [3, 1, 0, 0],
                    v: [0, 1],
                },
            )]),
        );
        let saved = nvn.render.raster.blends[3];
        assert_eq!(nvn.render.raster.blends[0], Blend::default());
        assert_eq!(nvn.render.raster.logic_op, 7);
        assert!(saved.enable);
        assert_eq!(
            saved.write_mask,
            vk::ColorComponentFlags::R | vk::ColorComponentFlags::A
        );
        assert_eq!(
            saved.color,
            (
                vk::BlendFactor::SRC_ALPHA,
                vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                vk::BlendOp::REVERSE_SUBTRACT
            )
        );
        assert_eq!(
            saved.alpha,
            (
                vk::BlendFactor::ONE,
                vk::BlendFactor::ZERO,
                vk::BlendOp::SUBTRACT
            )
        );
        nvn.switch_render_queue(2, &mut guest).unwrap();
        assert_eq!(nvn.render.raster.blends[3], Blend::default());
        nvn.switch_render_queue(1, &mut guest).unwrap();
        assert_eq!(nvn.render.raster.blends[3], saved);
        bind(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindBlendState",
            blend([16, 6, 2, 1]),
        );
        assert_eq!(nvn.render.raster.unknown_factors, [(3, [16, 6, 2, 1])]);
        assert_eq!(nvn.render.raster.blends[3].color.0, vk::BlendFactor::ONE);
        bind(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindBlendState",
            blend([5, 6, 2, 1]),
        );
        assert!(nvn.render.raster.unknown_factors.is_empty());
        assert_eq!(nvn.render.raster.blends[3], saved);
        bind(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindColorState",
            BTreeMap::new(),
        );
        assert!(!nvn.render.raster.blends[3].enable);
        assert_eq!(nvn.render.raster.logic_op, 3);
        assert_eq!(nvn.render.raster.blends[3].write_mask, saved.write_mask);
        bind(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindChannelMaskState",
            BTreeMap::new(),
        );
        assert_eq!(
            nvn.render.raster.blends[3].write_mask,
            vk::ColorComponentFlags::RGBA
        );
    }

    #[test]
    fn stencil_binds_preserve_settings_for_each_face() {
        use super::vk;
        use crate::nvn::snapshot_states;
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "stencil state")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let state = 0x1100;
        for (name, values) in [
            ("nvnDepthStencilStateSetDefaults", [0, 0, 0, 0]),
            ("nvnDepthStencilStateSetStencilFunc", [3, 3, 0, 0]),
            ("nvnDepthStencilStateSetStencilOp", [3, 1, 2, 3]),
            ("nvnDepthStencilStateSetStencilFunc", [2, 6, 0, 0]),
            ("nvnDepthStencilStateSetStencilOp", [2, 4, 5, 6]),
            ("nvnDepthStencilStateSetStencilFunc", [0, 1, 0, 0]),
        ] {
            guest.cpu.regs[..5]
                .copy_from_slice(&[state, values[0], values[1], values[2], values[3]]);
            assert!(nvn.call(name, &mut guest).unwrap());
        }
        guest.cpu.regs[..2].copy_from_slice(&[state, 1]);
        assert!(
            nvn.call("nvnDepthStencilStateGetStencilFunc", &mut guest)
                .unwrap()
        );
        assert_eq!(guest.cpu.regs[0], 3);
        guest.cpu.regs[..5].copy_from_slice(&[state, 2, 0x1200, 0x1204, 0x1208]);
        assert!(
            nvn.call("nvnDepthStencilStateGetStencilOp", &mut guest)
                .unwrap()
        );
        for (address, op) in [(0x1200, 4), (0x1204, 5), (0x1208, 6)] {
            assert_eq!(guest.memory.read_u32(address).unwrap(), op);
        }

        let mut bind = Command {
            name: "nvnCommandBufferBindDepthStencilState",
            x: [0, state, 0, 0, 0, 0, 0, 0],
            v: [0; 8],
            captured: Vec::new(),
            states: Default::default(),
        };
        snapshot_states(&nvn.bags, &guest, &mut bind).unwrap();
        // The queued bind keeps its snapshot after the guest reuses the state.
        guest.cpu.regs[0] = state;
        assert!(
            nvn.call("nvnDepthStencilStateSetDefaults", &mut guest)
                .unwrap()
        );

        nvn.switch_render_queue(1, &mut guest).unwrap();
        nvn.execute(&bind, &mut guest).unwrap();
        for (name, face, value) in [
            ("nvnCommandBufferSetStencilRef", 3, 0x11),
            ("nvnCommandBufferSetStencilValueMask", 3, 0x7f),
            ("nvnCommandBufferSetStencilMask", 3, 0x0f),
            ("nvnCommandBufferSetStencilRef", 2, 0x22),
            ("nvnCommandBufferSetStencilValueMask", 2, 0x80),
            ("nvnCommandBufferSetStencilMask", 2, 0xf0),
        ] {
            nvn.execute(
                &Command {
                    name,
                    x: [0, face, value, 0, 0, 0, 0, 0],
                    v: [0; 8],
                    captured: Vec::new(),
                    states: Default::default(),
                },
                &mut guest,
            )
            .unwrap();
        }
        nvn.switch_render_queue(2, &mut guest).unwrap();
        assert_eq!(nvn.render.stencil_values[0].write_mask, 0xff);
        nvn.switch_render_queue(1, &mut guest).unwrap();
        let [front, back] = nvn.stencil_faces();
        assert_eq!(front.compare, vk::CompareOp::EQUAL);
        assert_eq!(back.compare, vk::CompareOp::NOT_EQUAL);
        assert_eq!(
            [front.fail, front.depth_fail, front.pass],
            [
                vk::StencilOp::KEEP,
                vk::StencilOp::ZERO,
                vk::StencilOp::REPLACE
            ]
        );
        assert_eq!(
            [back.fail, back.depth_fail, back.pass],
            [
                vk::StencilOp::INCREMENT_AND_CLAMP,
                vk::StencilOp::DECREMENT_AND_CLAMP,
                vk::StencilOp::INVERT
            ]
        );
        assert_eq!(
            [front.reference, front.compare_mask, front.write_mask],
            [0x11, 0x7f, 0x0f]
        );
        assert_eq!(
            [back.reference, back.compare_mask, back.write_mask],
            [0x22, 0x80, 0xf0]
        );
    }

    #[test]
    fn a_first_masked_stencil_clear_preserves_depth_and_unselected_bits() {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x10000;
        let args = |x| Args { x, v: [0; 2] };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 0x3000, 0, 0]))]),
        )
        .unwrap();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(
                base,
                0x3000,
                READ | WRITE,
                STATE_NORMAL,
                "depth and stencil",
            )
            .unwrap();
        let depths24 = [0x345678_u32, 0xabcd12];
        let depths32 = [0.125_f32, 0.875];
        for (key, offset, format) in [(2, 0, 53), (3, 0x1000, 54)] {
            nvn.initialize(
                key,
                "Texture",
                BTreeMap::from([
                    ("Width".into(), scalar(2)),
                    ("Height".into(), scalar(1)),
                    ("Format".into(), scalar(format)),
                    ("Storage".into(), args([1, offset, 0, 0])),
                ]),
            )
            .unwrap();
            let packed: Vec<u8> = if format == 53 {
                depths24
                    .into_iter()
                    .flat_map(|depth| (depth << 8 | 42).to_le_bytes())
                    .collect()
            } else {
                depths32
                    .into_iter()
                    .flat_map(|depth| {
                        depth
                            .to_le_bytes()
                            .into_iter()
                            .chain([63, 0xab, 0xcd, 0xef])
                    })
                    .collect()
            };
            memory.write(base + offset, &packed).unwrap();
        }
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let transfer = super::super::TexelTransfer {
            region: [0, 0, 0, 2, 1, 1],
            bases: [0; 2],
            strides: [0; 2],
        };
        let expected24: Vec<_> = depths24
            .into_iter()
            .zip([0x21, 0x2a])
            .flat_map(|(depth, stencil)| (depth << 8 | stencil).to_le_bytes())
            .collect();
        let expected32: Vec<_> = depths32
            .into_iter()
            .zip([0x31, 0x3f])
            .flat_map(|(depth, stencil)| depth.to_le_bytes().into_iter().chain([stencil, 0, 0, 0]))
            .collect();
        nvn.render.scissor = Some([0, 0, 1, 1]);
        for (key, expected) in [(2, expected24), (3, expected32)] {
            nvn.gpu_clear_depth(&core, key, None, Some((0x81, 0x0f)))
                .unwrap();
            let output = base + 0x2000;
            assert!(
                nvn.gpu_read_texels(&mut core, key, transfer, output)
                    .unwrap()
            );
            let mut actual = vec![0; expected.len()];
            core.memory.read(output, &mut actual).unwrap();
            assert_eq!(actual, expected);
        }

        // The second texture object aliases the first image's depth/stencil
        // storage. Clearing stencil through it must update that image and
        // keep both its existing depth and the earlier stencil clear.
        let alias = 4;
        nvn.initialize(alias, "Texture", nvn.objects[&2].builder.clone())
            .unwrap();
        nvn.render.depth = alias;
        assert_eq!(nvn.resolve_depth_attachment(alias, 0), 2);
        assert_eq!(nvn.resolve_depth_attachment(alias, 1), alias);
        assert_eq!(nvn.resolve_depth_attachment(alias, 0), 2);
        nvn.render.scissor = Some([1, 0, 1, 1]);
        nvn.execute_command(
            &Command {
                name: "nvnCommandBufferClearDepthStencil",
                x: [0, 0, 7, 0xf, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
            &mut core,
        )
        .unwrap();
        let expected = [depths24[0] << 8 | 0x21, depths24[1] << 8 | 0x27]
            .map(u32::to_le_bytes)
            .concat();
        let output = base + 0x2000;
        for texture in [2, alias] {
            assert!(
                nvn.gpu_read_texels(&mut core, texture, transfer, output)
                    .unwrap()
            );
            let mut actual = [0; 8];
            core.memory.read(output, &mut actual).unwrap();
            assert_eq!(actual.as_slice(), expected, "texture {texture}");
        }
    }

    #[test]
    fn partial_and_conditional_color_clears_keep_guest_texels() {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        backend
            .renderer
            .set_resolution_scale(echora_gpu::renderer::Scale::ONE);
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x10000;
        let args = |x| Args {
            x,
            ..Args::default()
        };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 0x2000, 0, 0]))]),
        )
        .unwrap();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x2000, READ | WRITE, STATE_NORMAL, "color targets")
            .unwrap();
        for (texture, offset) in [(2, 0), (3, 0x1000)] {
            nvn.initialize(
                texture,
                "Texture",
                BTreeMap::from([
                    ("Width".into(), scalar(2)),
                    ("Height".into(), scalar(1)),
                    ("Format".into(), scalar(10)),
                    ("Storage".into(), args([1, offset, 0, 0])),
                ]),
            )
            .unwrap();
            memory.write_u32(base + offset, 0.25_f32.to_bits()).unwrap();
            memory
                .write_u32(base + offset + 4, 0.5_f32.to_bits())
                .unwrap();
        }
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut clear = Command {
            name: "nvnCommandBufferClearTexture",
            x: [0, 2, 0, 0, 0, 0xf, 0, 0],
            v: [0; 8],
            captured: vec![
                u64::from(0.75_f32.to_bits()),
                0,
                0,
                0,
                0,
                0,
                0,
                1,
                1,
                1,
                0,
                0,
            ],
            states: Default::default(),
        };
        nvn.execute_command(&clear, &mut core).unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        let expected = [0.75_f32, 0.5].map(f32::to_le_bytes).concat();
        assert_eq!(renderer.read_target_bytes(2, 4).unwrap(), expected);

        if renderer.supports_conditions() {
            let (predicate, _) = renderer.resident_buffer(4, 16).unwrap();
            renderer.fill_resident(4, 0, 16, 0).unwrap();
            renderer.set_condition(Some((predicate, 0, false)));
            clear.x[1] = 3;
            clear.captured.truncate(6);
            nvn.execute_command(&clear, &mut core).unwrap();
            let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
            let expected = [0.25_f32, 0.5].map(f32::to_le_bytes).concat();
            assert_eq!(renderer.read_target_bytes(3, 4).unwrap(), expected);
        }
    }

    #[test]
    fn color_clears_and_copies_preserve_other_slices_of_a_volume() {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        backend
            .renderer
            .set_resolution_scale(echora_gpu::renderer::Scale::ONE);
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x10000;
        let args = |x| Args {
            x,
            ..Args::default()
        };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 0x1000, 0, 0]))]),
        )
        .unwrap();
        nvn.initialize(
            2,
            "Texture",
            BTreeMap::from([
                ("Target".into(), scalar(2)),
                ("Width".into(), scalar(4)),
                ("Height".into(), scalar(2)),
                ("Depth".into(), scalar(4)),
                ("Format".into(), scalar(10)),
                ("Storage".into(), args([1, 0, 0, 0])),
            ]),
        )
        .unwrap();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x1000, READ | WRITE, STATE_NORMAL, "color volume")
            .unwrap();
        let format = crate::nvn_format::info(10).unwrap();
        for z in 0..4 {
            for y in 0..2 {
                for x in 0..4 {
                    let offset =
                        crate::nvn_format::block_linear_offset(format, 4, 2, 4, 1, x, y, z);
                    memory
                        .write_u32(base + offset, ((z + 1) as f32 / 8.0).to_bits())
                        .unwrap();
                }
            }
        }
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let clear = |red: f32, z, depth| Command {
            name: "nvnCommandBufferClearTexture",
            x: [0, 2, 0, 0, 0, 0xf, 0, 0],
            v: [0; 8],
            captured: vec![
                u64::from(red.to_bits()),
                0,
                0,
                0,
                0,
                0,
                z,
                4,
                2,
                depth,
                0,
                0,
                0,
            ],
            states: Default::default(),
        };
        let read = |nvn: &mut Nvn, z| {
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .read_target_plane_bytes(2, 0, z, 4, [0, 0, 4, 2])
                .unwrap()
        };

        nvn.execute_command(&clear(0.75, 0, 1), &mut core).unwrap();
        assert_eq!(read(&mut nvn, 0), 0.75_f32.to_le_bytes().repeat(8));
        assert_eq!(read(&mut nvn, 3), 0.5_f32.to_le_bytes().repeat(8));

        nvn.execute_command(&clear(1.0, 1, 2), &mut core).unwrap();
        for (z, red) in [0.75_f32, 1.0, 1.0, 0.5].into_iter().enumerate() {
            assert_eq!(
                read(&mut nvn, z as u32),
                red.to_le_bytes().repeat(8),
                "slice {z}"
            );
        }

        // An overlapping copy must read the original lower slices.
        let mut copy = Command {
            name: "nvnCommandBufferCopyTextureToTexture",
            x: [0, 2, 0, 0, 2, 0, 0, 0],
            v: [0; 8],
            captured: vec![0, 0, 0, 4, 2, 2, 0, 0, 1, 4, 2, 2, 0, 0, 0, 0],
            states: Default::default(),
        };
        nvn.execute_command(&copy, &mut core).unwrap();
        let expected = [0.75_f32, 0.75, 1.0, 0.5];
        for (z, red) in expected.into_iter().enumerate() {
            assert_eq!(read(&mut nvn, z as u32), red.to_le_bytes().repeat(8));
        }

        // A copy that would cross the final slice leaves the volume intact.
        copy.captured[8] = 3;
        assert!(nvn.gpu_copy_texture(&core, &copy).is_err());
        for (z, red) in expected.into_iter().enumerate() {
            assert_eq!(read(&mut nvn, z as u32), red.to_le_bytes().repeat(8));
        }
    }

    #[test]
    fn partial_texture_copies_keep_untouched_guest_texels() {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x10000;
        let args = |x| Args { x, v: [0; 2] };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 0x3000, 0, 0]))]),
        )
        .unwrap();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x3000, READ | WRITE, STATE_NORMAL, "texture copies")
            .unwrap();
        for (key, offset) in [(2, 0), (3, 0x1000), (4, 0x2000)] {
            nvn.initialize(
                key,
                "Texture",
                BTreeMap::from([
                    ("Width".into(), scalar(3)),
                    ("Height".into(), scalar(1)),
                    ("Format".into(), scalar(10)),
                    ("Storage".into(), args([1, offset, 0, 0])),
                ]),
            )
            .unwrap();
            memory
                .write(
                    base + offset,
                    &[0.125_f32, 0.25, 0.5].map(f32::to_le_bytes).concat(),
                )
                .unwrap();
        }
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let color = [0.75_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&core, (2, 0, 0), color, None, 0xf, 0)
            .unwrap();
        let mut command = Command {
            name: "nvnCommandBufferCopyTextureToTexture",
            x: [0, 2, 0, 0, 3, 0, 0, 0],
            v: [0; 8],
            captured: vec![0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0],
            states: Default::default(),
        };
        nvn.gpu_copy_texture(&mut core, &command).unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        let expected = [0.125_f32, 0.75, 0.5].map(f32::to_le_bytes).concat();
        assert_eq!(renderer.read_target_bytes(3, 4).unwrap(), expected);

        command.x[4] = 4;
        command.captured[3] = 0;
        command.captured[6] = 0;
        command.captured[9] = 3;
        nvn.gpu_copy_texture(&mut core, &command).unwrap();
        nvn.gpu_clear_color(&core, (4, 0, 0), color, Some([1, 0, 1, 1]), 0xf, 0)
            .unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert_eq!(renderer.read_target_bytes(4, 4).unwrap(), expected);
    }

    #[test]
    fn texture_copies_use_the_view_level_and_layer_offsets() {
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args { x, v: [0; 2] };
        let scalar = |value| args([value, 0, 0, 0]);
        let key = 2;
        nvn.initialize(
            key,
            "Texture",
            BTreeMap::from([
                ("Target".into(), scalar(4)),
                ("Width".into(), scalar(4)),
                ("Height".into(), scalar(4)),
                ("Depth".into(), scalar(4)),
                ("Levels".into(), scalar(2)),
                ("Format".into(), scalar(10)),
            ]),
        )
        .unwrap();
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        for (level, layer, red) in [(0, 3, 0.5_f32), (1, 2, 0.75), (1, 3, 0.125)] {
            let color = [red, 0.0, 0.0, 1.0].map(f32::to_bits);
            nvn.gpu_clear_color(&core, (key, level, layer), color, None, 0xf, 0)
                .unwrap();
        }
        let command = Command {
            name: "nvnCommandBufferCopyTextureToTexture",
            x: [0, key, 0, 0, key, 0, 0, 0],
            v: [0; 8],
            captured: vec![0, 0, 1, 2, 2, 1, 0, 0, 1, 1, 2, 1, 1, 1, 1, 2],
            states: Default::default(),
        };
        nvn.gpu_copy_texture(&mut core, &command).unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        for (level, layer, width, values) in [
            (0, 3, 4, vec![0.5_f32; 16]),
            (1, 2, 2, vec![0.75; 4]),
            (1, 3, 2, vec![0.75, 0.125, 0.75, 0.125]),
        ] {
            let bytes: Vec<u8> = values.into_iter().flat_map(f32::to_le_bytes).collect();
            assert_eq!(
                renderer
                    .read_target_plane_bytes(key, level, layer, 4, [0, 0, width, width])
                    .unwrap(),
                bytes
            );
        }
    }

    #[test]
    fn mip_storage_aliases_require_compatible_formats() {
        use super::{TextureSource, vk};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args { x, v: [0; 2] };
        let scalar = |value| args([value, 0, 0, 0]);
        let pool = 1;
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([0x10000, 0x10000, 0, 0]))]),
        )
        .unwrap();
        let texture = |size, levels, offset, format| {
            BTreeMap::from([
                ("Width".into(), scalar(size)),
                ("Height".into(), scalar(size)),
                ("Levels".into(), scalar(levels)),
                ("Format".into(), scalar(format)),
                ("Storage".into(), args([pool, offset, 0, 0])),
            ])
        };
        let parent = 2;
        nvn.initialize(parent, "Texture", texture(16, 4, 0, 37))
            .unwrap();
        nvn.ensure_render_target(parent).unwrap();
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .clear_color(parent, None, vk::ClearColorValue { float32: [0.5; 4] })
            .unwrap();
        let target = nvn
            .gpu
            .as_ref()
            .unwrap()
            .renderer
            .existing_target(parent)
            .unwrap();
        let base = nvn.texture_storage(parent).unwrap();
        let (address, _) = nvn
            .target_level_addresses(parent, target.into(), base)
            .next()
            .unwrap();
        let offset = address - base;
        nvn.initialize(3, "Texture", texture(8, 2, offset, 37))
            .unwrap();
        nvn.initialize(4, "Texture", texture(8, 1, offset, 56))
            .unwrap();
        nvn.initialize(5, "Texture", texture(8, 1, offset, 10))
            .unwrap();

        for indexed in [false, true] {
            if indexed {
                nvn.refresh_target_index();
            }
            assert_eq!(nvn.resolve_target(3), Some((parent, 1)));
            assert_eq!(nvn.resolve_target(4), Some((parent, 1)));
            assert_eq!(nvn.resolve_target(5), None);
        }
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let source = nvn.texture_source_resolved(&core, 3).unwrap();
        assert!(matches!(
            source,
            TextureSource::TargetView {
                key: 2,
                base_level: 1,
                level_count: 2,
                ..
            }
        ));
        nvn.render.state.insert(
            "SetTexturePool",
            Command {
                name: "nvnCommandBufferSetTexturePool",
                x: [0, pool, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );
        nvn.views.insert(
            (pool, 3),
            crate::nvn::Bag {
                kind: "TextureView".into(),
                props: BTreeMap::from([("Levels".into(), args([1, 0, 0, 0]))]),
            },
        );
        assert!(matches!(
            nvn.through_view(source, 3),
            TextureSource::TargetView {
                key: 2,
                base_level: 2,
                level_count: 1,
                ..
            }
        ));
        let srgb = nvn.texture_source_resolved(&core, 4).unwrap();
        let sampler = nvn.binding_sampler(4, 4, &srgb);
        assert_eq!(sampler.format, Some(vk::Format::R8G8B8A8_SRGB));
        nvn.ensure_render_target(3).unwrap();
        assert_eq!(nvn.resolve_target(4), Some((3, 0)));
        nvn.refresh_target_index();
        assert_eq!(nvn.resolve_target(4), Some((3, 0)));

        // Two compatible images of the same extent and storage are
        // present. Only one covers the bound texture's full mip chain.
        for (key, levels) in [(6, 1), (7, 3), (8, 3)] {
            nvn.initialize(key, "Texture", texture(16, levels, 0x4000, 37))
                .unwrap();
        }
        nvn.ensure_render_target(6).unwrap();
        nvn.ensure_render_target(7).unwrap();
        for indexed in [false, true] {
            if indexed {
                nvn.refresh_target_index();
            }
            assert_eq!(nvn.resolve_color_target(8, 2).unwrap(), (7, 2));
        }

        // When only a shallow image covers the storage, extending it
        // keeps pixels already written at level 0.
        nvn.initialize(9, "Texture", texture(16, 1, 0x8000, 37))
            .unwrap();
        nvn.initialize(10, "Texture", texture(16, 3, 0x8000, 37))
            .unwrap();
        let red = [1.0f32, 0.0, 0.0, 1.0];
        let blue = [0.0f32, 0.0, 1.0, 1.0];
        nvn.gpu_clear_color(&core, (9, 0, 0), red.map(f32::to_bits), None, 0xf, 0)
            .unwrap();
        nvn.refresh_target_index();
        nvn.gpu_clear_color(&core, (10, 2, 0), blue.map(f32::to_bits), None, 0xf, 0)
            .unwrap();
        assert_eq!(nvn.resolve_target(9), Some((10, 0)));
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert_eq!(renderer.read_target_level(10, 0).unwrap(), [red; 256]);
        assert_eq!(renderer.read_target_level(10, 2).unwrap(), [blue; 16]);
    }
}

#[cfg(test)]
mod pool_tests {
    use super::{
        Backend, GuestFileIndex, Nvn, Sampler, SharedRange, TextureBacking, TextureSource,
        extend_shared_writes, vk,
    };
    use crate::nvn::{Args, Command, Guest, GuestMemory};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    #[test]
    fn storage_layout_tracks_array_layers_and_reused_handles() {
        let mut nvn = Nvn::default();
        let texture = 0x2000;
        let value = |n| Args {
            x: [n, 0, 0, 0],
            ..Default::default()
        };
        let builder = |target, stride| {
            BTreeMap::from([
                ("Target".into(), value(target)),
                ("Width".into(), value(16)),
                ("Height".into(), value(3)),
                ("Depth".into(), value(5)),
                ("Levels".into(), value(2)),
                ("Stride".into(), value(stride)),
                ("Format".into(), value(37)),
            ])
        };
        assert!(nvn.texture_storage_size(texture).is_none());
        for (target, layers, depth, height) in [(3, 3, 1, 1), (4, 5, 1, 3), (2, 1, 5, 3)] {
            nvn.initialize(texture, "Texture", builder(target, 0))
                .unwrap();
            let expected = crate::nvn_format::block_linear_size(
                crate::nvn_format::info(37).unwrap(),
                16,
                height,
                depth,
                layers,
                2,
            )
            .0;
            assert_eq!(nvn.texture_storage_size(texture), Some(expected));
            let layout = nvn.texture_storage_layout(texture).unwrap();
            assert_eq!(layout.layers.count, layers);
            assert_eq!(layout.stride, 0);
            nvn.forget_object(texture);
        }
        nvn.initialize(texture, "Texture", builder(1, 128)).unwrap();
        assert_eq!(nvn.texture_storage_size(texture), Some(384));
        nvn.forget_object(texture);
        nvn.initialize(texture, "Texture", builder(1, u64::MAX))
            .unwrap();
        assert!(nvn.texture_storage_size(texture).is_none());
    }

    #[test]
    fn default_null_texture_requires_a_bound_pool_and_unregistered_zero_slot() {
        let mut nvn = Nvn::default();
        let pool = 5;
        assert!(!nvn.is_default_null_texture(0));
        nvn.render.state.insert(
            "SetTexturePool",
            Command {
                name: "nvnCommandBufferSetTexturePool",
                x: [0, pool, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );
        assert!(!nvn.is_default_null_texture(0));
        nvn.initialize(pool, "TexturePool", BTreeMap::new())
            .unwrap();
        assert!(nvn.is_default_null_texture(0));
        assert!(nvn.is_default_null_texture(258 << 20));
        assert!(!nvn.is_default_null_texture(1));
        assert!(nvn.handle_texture(1).is_err());
        let epoch = nvn.descriptor_epoch;
        nvn.frame_capture = Some(Box::new(crate::nvn::FrameCapture {
            commands: Vec::new(),
            render: nvn.render.clone(),
            queue_render: nvn.queue_render.clone(),
            render_queue: nvn.render_queue,
            oldest_descriptor_epoch: epoch,
        }));
        nvn.apply_registration(crate::nvn::Registration {
            pool,
            id: 0,
            sampler: None,
            view: Some(None),
            entry: Args {
                x: [7, 0, 0, 0],
                ..Default::default()
            },
        });
        assert!(!nvn.is_default_null_texture(0));
        nvn.select_descriptors(epoch);
        assert!(nvn.is_default_null_texture(0));
        assert!(nvn.render_texture_view(pool, 0).is_none());
        nvn.select_descriptors(nvn.descriptor_epoch);
        assert_eq!(nvn.handle_texture(0).unwrap(), 7);
    }

    #[test]
    fn rendered_mip_alias_uses_its_own_virtual_mapping() {
        use crate::nvn::TexelTransfer;
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x20_0000;
        let (physical, virtual_pool, parent, mip, decoy, mismapped_tail) = (1, 2, 3, 4, 5, 6);
        let args = |x| Args { x, v: [0; 2] };
        for (pool, start, size) in [(physical, base, 0x20_000), (virtual_pool, 0, 0x6000)] {
            nvn.initialize(
                pool,
                "MemoryPool",
                BTreeMap::from([("Storage".into(), args([start, size, 0, 0]))]),
            )
            .unwrap();
        }
        nvn.objects
            .get_mut(&virtual_pool)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([0x40_0000, 0, 0, 0]));
        for (key, pool, offset, width, levels) in [
            (parent, virtual_pool, 0, 64, 3),
            (mip, physical, 0x2000, 32, 1),
            (decoy, physical, 0x14000, 32, 1),
            (mismapped_tail, physical, 0x2000, 32, 2),
        ] {
            let scalar = |value| args([value, 0, 0, 0]);
            nvn.initialize(
                key,
                "Texture",
                BTreeMap::from([
                    ("Storage".into(), args([pool, offset, 0, 0])),
                    ("Width".into(), scalar(width)),
                    ("Height".into(), scalar(width)),
                    ("Levels".into(), scalar(levels)),
                    ("Format".into(), scalar(37)),
                ]),
            )
            .unwrap();
        }
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(
                base,
                0x20_000,
                READ | WRITE,
                STATE_NORMAL,
                "virtual render mip backing",
            )
            .unwrap();
        let request = base + 0x18000;
        for (index, words) in [
            [physical, 0x10000, 0, 0x4000],
            [physical, 0x2000, 0x4000, 0x1000],
            [physical, 0x4000, 0x5000, 0x1000],
        ]
        .into_iter()
        .enumerate()
        {
            for (word, value) in words.into_iter().enumerate() {
                memory
                    .write_u64(request + index as u64 * 0x28 + word as u64 * 8, value)
                    .unwrap();
            }
        }
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        core.cpu.regs[..3].copy_from_slice(&[virtual_pool, 3, request]);
        assert!(nvn.call("nvnMemoryPoolMapVirtual", &mut core).unwrap());

        let color = [0.0_f32, 1.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&core, (parent, 1, 0), color, None, 0xf, 0)
            .unwrap();
        assert!(!nvn.target_index_current());
        for indexed in [false, true] {
            if indexed {
                nvn.refresh_target_index();
                assert!(nvn.target_index_current());
            }
            assert_eq!(nvn.resolve_target(mip), Some((parent, 1)));
            assert_eq!(nvn.resolve_target(decoy), None);
            assert_eq!(nvn.resolve_target(mismapped_tail), None);
        }
        let transfer = TexelTransfer {
            region: [0, 0, 0, 2, 2, 1],
            bases: [0; 2],
            strides: [0; 2],
        };
        let destination = base + 0x19000;
        assert!(
            nvn.gpu_read_texels(&mut core, mip, transfer, destination)
                .unwrap()
        );
        let mut pixels = [0; 16];
        core.memory.read(destination, &mut pixels).unwrap();
        assert_eq!(pixels.as_slice(), [0_u8, 255, 0, 255].repeat(4));
    }

    #[test]
    fn a_remapped_render_target_keeps_pixels_with_its_physical_storage() {
        check_rendered_physical_alias_after_remap(false);
    }

    #[test]
    fn a_finalized_virtual_target_stays_on_its_last_physical_storage() {
        check_rendered_physical_alias_after_remap(true);
    }

    fn check_rendered_physical_alias_after_remap(finalized: bool) {
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x20_0000;
        let old = 1;
        let new = 2;
        let pool = 3;
        let gpu = 0x10_0000;
        let args = |x| Args { x, v: [0; 2] };
        for (key, address) in [(old, base), (new, base + 0x1000), (pool, 0)] {
            nvn.initialize(
                key,
                "MemoryPool",
                BTreeMap::from([("Storage".into(), args([address, 0x1000, 0, 0]))]),
            )
            .unwrap();
        }
        nvn.objects
            .get_mut(&pool)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([gpu, 0, 0, 0]));
        let texture = 4;
        let physical_alias = 5;
        let virtual_alias = 7;
        let scalar = |value| args([value, 0, 0, 0]);
        for (key, pool) in [
            (texture, pool),
            (physical_alias, old),
            (virtual_alias, pool),
        ] {
            nvn.initialize(
                key,
                "Texture",
                BTreeMap::from([
                    ("Target".into(), scalar(1)),
                    ("Width".into(), scalar(2)),
                    ("Height".into(), scalar(1)),
                    ("Levels".into(), scalar(1)),
                    ("Format".into(), scalar(10)),
                    ("Storage".into(), args([pool, 0, 0, 0])),
                ]),
            )
            .unwrap();
        }
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(
                base,
                0x3000,
                READ | WRITE,
                STATE_NORMAL,
                "remapped render surfaces",
            )
            .unwrap();
        let colors = [0.125_f32, 0.5].map(f32::to_le_bytes).concat();
        memory.write(base + 0x1000, &colors).unwrap();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let map = |nvn: &mut Nvn, core: &mut Guest<'_>, backing| {
            let request = base + 0x2000;
            for (index, word) in [backing, 0, 0, 0x1000_u64].into_iter().enumerate() {
                core.memory
                    .write(request + index as u64 * 8, &word.to_le_bytes())
                    .unwrap();
            }
            core.cpu.regs[..3].copy_from_slice(&[pool, 1, request]);
            assert!(nvn.call("nvnMemoryPoolMapVirtual", core).unwrap());
        };

        map(&mut nvn, &mut core, old);
        let descriptors = 6;
        nvn.initialize(
            descriptors,
            "TexturePool",
            BTreeMap::from([("Storage".into(), args([old, 0, 3, 0]))]),
        )
        .unwrap();
        core.cpu.regs[..4].copy_from_slice(&[descriptors, 1, texture, 0]);
        assert!(
            nvn.call("nvnTexturePoolRegisterTexture", &mut core)
                .unwrap()
        );
        nvn.render.state.insert(
            "SetTexturePool",
            Command {
                name: "nvnCommandBufferSetTexturePool",
                x: [0, descriptors, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );

        let drawn = [0.75_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        nvn.gpu_clear_color(&core, (texture, 0, 0), drawn, None, 0xf, 0)
            .unwrap();
        if finalized {
            core.cpu.regs[0] = texture;
            assert!(nvn.call("nvnTextureFinalize", &mut core).unwrap());
            core.cpu.regs[0] = virtual_alias;
            assert!(nvn.call("nvnTextureFinalize", &mut core).unwrap());
        }
        map(&mut nvn, &mut core, new);
        if !finalized {
            assert_eq!(nvn.handle_texture(1), Ok(texture));
            let TextureSource::Upload { texels, .. } = nvn.texture_source(&core, texture).unwrap()
            else {
                panic!("the new mapping must read the bytes of its physical range");
            };
            assert_eq!(texels.as_slice(), colors);
        }
        let TextureSource::Target(key) = nvn.texture_source(&core, physical_alias).unwrap() else {
            panic!("the alias of the old storage must keep the rendered texels");
        };
        let rendered = [0.75_f32; 2].map(f32::to_le_bytes).concat();
        assert_eq!(
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .read_target_bytes(key, 4)
                .unwrap(),
            rendered
        );
        if finalized {
            return;
        }
        map(&mut nvn, &mut core, old);
        let (restored, level) = nvn.resolve_target(texture).unwrap();
        assert_eq!(level, 0);
        assert_eq!(
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .read_target_bytes(restored, 4)
                .unwrap(),
            rendered
        );
    }

    #[test]
    fn page_mappings_follow_owner_order_virtual_offsets_and_replaced_backings() {
        use super::{PageMapping, PagePool, PoolShareVersion, carry_page_mappings};
        use echora_shader_abi::PAGE_SIZE;
        let row = |owner, gpu, pages, base| PageMapping {
            pool: PagePool {
                owner,
                base,
                gpu: gpu * PAGE_SIZE,
                backing_size: pages * PAGE_SIZE,
                offset: 0,
                size: pages * PAGE_SIZE,
                flags: 4,
            },
            mapped: None,
        };
        // Registry order differs from GPU address order. One object has
        // three virtual aliases. A different object's mapping overlaps
        // the removed middle alias and must be filled again.
        let mut old = vec![
            row(1, 30, 4, 1),
            row(3, 20, 2, 2),
            row(3, 22, 2, 2),
            row(3, 24, 2, 2),
            row(5, 23, 1, 3),
            row(7, 11, 1, 4),
            row(8, 41, 2, 5),
        ];
        for entry in &mut old {
            entry.mapped = Some((
                PoolShareVersion::Imported(entry.pool.owner as usize),
                entry.pool.owner == 3,
            ));
        }
        let mut next = vec![
            row(1, 30, 4, 1),
            row(2, 18, 1, 6),
            row(3, 20, 2, 2),
            row(3, 24, 2, 2),
            row(5, 23, 1, 3),
            row(7, 11, 1, 9),
            row(9, 13, 1, 6),
        ];
        let (cleared, gone) = carry_page_mappings(&old, &mut next, 10, 32);
        assert_eq!(gone, 3);
        assert_eq!(cleared, vec![1..2, 12..14, 31..32]);
        for row in &mut next {
            row.invalidate_overlap(&row.pool.pages(10, 32), &cleared);
        }
        let got = next.iter().map(|entry| entry.mapped).collect::<Vec<_>>();
        assert_eq!(
            got,
            vec![
                old[0].mapped,
                None,
                old[1].mapped,
                old[3].mapped,
                None,
                None,
                None
            ]
        );
        assert!(carry_page_mappings(&old, &mut [], 10, 1).0.is_empty());
    }

    #[test]
    fn private_aliases_keep_the_same_live_buffer_when_the_larger_pool_is_mapped_last() {
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        if !backend.renderer.gpu.buffer_device_address {
            return;
        }
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        use echora_shader_abi::PAGE_SIZE;
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let mut memory = Memory::new(1 << 39);
        let resident = 0x10_0000;
        memory
            .map(
                resident,
                2 * PAGE_SIZE,
                READ | WRITE,
                STATE_NORMAL,
                "resident pool",
            )
            .unwrap();
        for (object, size, gpu) in [
            (0x20_0000, PAGE_SIZE, 0x10_0000_0000),
            (0x20_0100, 2 * PAGE_SIZE, 0x10_0000_0000 + PAGE_SIZE),
        ] {
            let args = |x| Args {
                x,
                ..Default::default()
            };
            nvn.initialize(
                object,
                "MemoryPool",
                BTreeMap::from([
                    ("Storage".into(), args([resident, size, 0, 0])),
                    ("Flags".into(), args([0x21, 0, 0, 0])),
                ]),
            )
            .unwrap();
            nvn.objects
                .get_mut(&object)
                .unwrap()
                .state
                .insert("GpuAddress".into(), args([gpu, 0, 0, 0]));
        }
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        nvn.page_table(&mut guest).unwrap();
        let backend = nvn.gpu.as_ref().unwrap();
        let entries = backend.renderer.page_table_entries();
        let live = backend.renderer.resident_address(resident).unwrap();
        // Inspect addresses only. Never dispatch through a retired buffer.
        assert_eq!(&entries[..3], &[live, live, live + PAGE_SIZE]);
    }

    #[test]
    fn larger_host_mirror_keeps_private_page_addresses_live() {
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        if !backend.renderer.gpu.buffer_device_address {
            return;
        }
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        use echora_shader_abi::PAGE_SIZE;
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let mut memory = Memory::new(1 << 39);
        let base = 0x10_0000;
        memory
            .map(
                base,
                2 * PAGE_SIZE,
                READ | WRITE,
                STATE_NORMAL,
                "aliased storage",
            )
            .unwrap();
        let gpu = 0x10_0000_0000;
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        for (id, size, flags) in [(1, PAGE_SIZE, 0x21), (2, 2 * PAGE_SIZE, 0x24)] {
            nvn.memory_pools.insert(
                id,
                Some(crate::nvn::PoolAllocation {
                    storage: base,
                    size,
                    gpu: Some(gpu + (id - 1) * 2 * PAGE_SIZE),
                    flags,
                }),
            );
            nvn.pool_epoch += 1;
            if id == 1 {
                nvn.page_table(&mut guest).unwrap();
                nvn.gpu
                    .as_mut()
                    .unwrap()
                    .renderer
                    .upload_resident(base, 0, &[0x5a; 4])
                    .unwrap();
            }
        }
        nvn.page_table(&mut guest).unwrap();
        let before = nvn
            .gpu
            .as_ref()
            .unwrap()
            .renderer
            .resident_address(base)
            .unwrap();
        // Only the larger pool covers this report. Inspect the table without
        // executing shaders through potentially stale device addresses.
        let (_, offset) = nvn
            .resident_pool_binding_for(&mut guest, base + PAGE_SIZE, 16, true)
            .unwrap()
            .unwrap();
        assert_eq!(offset, PAGE_SIZE);
        nvn.page_table(&mut guest).unwrap();
        let renderer = &nvn.gpu.as_ref().unwrap().renderer;
        assert_eq!(renderer.page_table_entries()[0], before);
        assert_eq!(renderer.page_table_entries()[1], 0);
        assert_eq!(renderer.resident_address(base), Some(before));
        renderer.check_page_table().unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        let token = renderer.read_resident(base, 0, 4).unwrap();
        renderer.flush().unwrap();
        assert_eq!(renderer.take_reads(&[token])[&token], [0x5a; 4]);
    }

    #[test]
    fn page_table_counts_only_pools_with_valid_device_addresses_as_mapped() {
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        if !backend.renderer.gpu.buffer_device_address {
            return;
        }
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        use echora_shader_abi::PAGE_SIZE;
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let mut memory = Memory::new(1 << 39);
        let resident = 0x10_0000;
        memory
            .map(
                resident,
                PAGE_SIZE,
                READ | WRITE,
                STATE_NORMAL,
                "resident pool",
            )
            .unwrap();
        // NVN also accepts a private pool shorter than a page. The GPU
        // can address every byte of its page, but only the first 17 are
        // guest data. Leave a distinct sentinel in the adjacent memory.
        memory.write(resident, &[0x5a; PAGE_SIZE as usize]).unwrap();
        for (object, base, flags, gpu) in [
            (0x20_0000, resident, 0x21, 0x10_0000_0000),
            (
                0x20_0100,
                resident + PAGE_SIZE,
                0x22,
                0x10_0000_0000 + PAGE_SIZE,
            ),
        ] {
            let args = |x| Args {
                x,
                ..Default::default()
            };
            nvn.initialize(
                object,
                "MemoryPool",
                BTreeMap::from([
                    (
                        "Storage".into(),
                        args([base, if base == resident { 17 } else { PAGE_SIZE }, 0, 0]),
                    ),
                    ("Flags".into(), args([flags, 0, 0, 0])),
                ]),
            )
            .unwrap();
            nvn.objects
                .get_mut(&object)
                .unwrap()
                .state
                .insert("GpuAddress".into(), args([gpu, 0, 0, 0]));
        }
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        nvn.page_table(&mut guest).unwrap();
        let backend = nvn.gpu.as_ref().unwrap();
        let entries = backend.renderer.page_table_entries();
        assert_ne!(entries[0], 0);
        assert_eq!(entries[1], 0);
        let notes = backend.notes_with_stats();
        assert_eq!(notes.get("stat: page table pools mapped"), Some(&1));
        assert_eq!(
            notes.get("stat: page table pools with no mapped pages"),
            Some(&1)
        );
        assert!(!notes.contains_key("stat: page table pools partially mapped"));
        let backend = nvn.gpu.as_mut().unwrap();
        assert_eq!(backend.resident[&resident].size, 17);
        let renderer = &mut backend.renderer;
        let token = renderer.read_resident(resident, 0, PAGE_SIZE).unwrap();
        renderer.flush().unwrap();
        let result = renderer.take_reads(&[token]);
        let bytes = &result[&token];
        assert_eq!(bytes.len(), PAGE_SIZE as usize);
        assert_eq!(&bytes[..17], &[0x5a; 17]);
        assert!(bytes[17..].iter().all(|&byte| byte == 0));
    }

    #[test]
    fn virtual_gpu_pages_use_the_physical_pool_and_follow_remapping() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        if !backend.renderer.gpu.buffer_device_address {
            return;
        }
        backend.keep_page_table_extent = false;
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE};
        let storage = 0x10_0000;
        let request = 0x12_0000;
        let mut memory = Memory::new(1 << 39);
        memory
            .map(
                storage,
                4 * PAGE_SIZE,
                READ | WRITE,
                STATE_NORMAL,
                "physical pool",
            )
            .unwrap();
        memory
            .map(
                request,
                PAGE_SIZE,
                READ | WRITE,
                STATE_NORMAL,
                "mapping requests",
            )
            .unwrap();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let call = |nvn: &mut Nvn, guest: &mut Guest, name: &str, args: &[u64]| {
            guest.cpu.regs[..args.len()].copy_from_slice(args);
            assert!(nvn.call(name, guest).unwrap());
            guest.cpu.regs[0]
        };
        let physical = 0x30_0000;
        let virtual_pool = physical + 0x100;
        let builder = physical + 0x200;
        let device = physical + 0x300;
        let device_builder = physical + 0x400;
        call(
            &mut nvn,
            &mut guest,
            "nvnDeviceBuilderSetDefaults",
            &[device_builder],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnDeviceInitialize",
            &[device, device_builder],
        );
        let virtual_size = (1 << 30) + 8 * PAGE_SIZE;
        for (object, base, size, flags) in [
            (physical, storage, 4 * PAGE_SIZE, 8),
            (virtual_pool, 0, virtual_size, 0x100),
        ] {
            call(
                &mut nvn,
                &mut guest,
                "nvnMemoryPoolBuilderSetDefaults",
                &[builder],
            );
            call(
                &mut nvn,
                &mut guest,
                "nvnMemoryPoolBuilderSetDevice",
                &[builder, device],
            );
            call(
                &mut nvn,
                &mut guest,
                "nvnMemoryPoolBuilderSetFlags",
                &[builder, flags],
            );
            call(
                &mut nvn,
                &mut guest,
                "nvnMemoryPoolBuilderSetStorage",
                &[builder, base, size],
            );
            assert_eq!(
                call(
                    &mut nvn,
                    &mut guest,
                    "nvnMemoryPoolInitialize",
                    &[object, builder]
                ),
                1
            );
        }
        let gpu = call(
            &mut nvn,
            &mut guest,
            "nvnMemoryPoolGetBufferAddress",
            &[virtual_pool],
        );
        nvn.page_table(&mut guest).unwrap();
        let page = |nvn: &mut Nvn, guest: &mut Guest, address: u64| {
            let table = nvn.page_table(guest).unwrap();
            let index = (address >> PAGE_SHIFT).checked_sub(u64::from(table.first_page));
            index
                .and_then(|index| {
                    nvn.gpu
                        .as_ref()?
                        .renderer
                        .page_table_entries()
                        .get(index as usize)
                })
                .copied()
                .unwrap_or(0)
        };
        let physical_gpu = call(
            &mut nvn,
            &mut guest,
            "nvnMemoryPoolGetBufferAddress",
            &[physical],
        );
        // The CPU can address the physical pool, while the GPU can only
        // access it through a virtual alias.
        assert_eq!(nvn.gpu_to_guest(physical_gpu, 4), Ok(storage));
        assert_eq!(page(&mut nvn, &mut guest, physical_gpu), 0);
        let address = gpu + 3 * PAGE_SIZE;
        let texture = builder + 0x800;
        let scalar = |value| Args {
            x: [value, 0, 0, 0],
            ..Default::default()
        };
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([
                (
                    "Storage".into(),
                    Args {
                        x: [virtual_pool, 3 * PAGE_SIZE, 0, 0],
                        ..Default::default()
                    },
                ),
                ("Width".into(), scalar(1)),
                ("Height".into(), scalar(1)),
                ("Stride".into(), scalar(4)),
                ("Format".into(), scalar(37)),
            ]),
        )
        .unwrap();
        for offset in [PAGE_SIZE, 2 * PAGE_SIZE] {
            guest
                .memory
                .write(storage + offset, &[(offset / PAGE_SIZE) as u8, 0, 0, 255])
                .unwrap();
        }
        for (backing, offset) in [(physical, 2 * PAGE_SIZE), (physical, PAGE_SIZE), (0, 0)] {
            for (index, word) in [backing, offset, 3 * PAGE_SIZE, PAGE_SIZE]
                .into_iter()
                .enumerate()
            {
                guest
                    .memory
                    .write(request + index as u64 * 8, &word.to_le_bytes())
                    .unwrap();
            }
            assert_eq!(
                call(
                    &mut nvn,
                    &mut guest,
                    "nvnMemoryPoolMapVirtual",
                    &[virtual_pool, 1, request]
                ),
                1
            );
            let actual = page(&mut nvn, &mut guest, address);
            let expected = if backing == 0 {
                0
            } else {
                nvn.gpu
                    .as_ref()
                    .unwrap()
                    .renderer
                    .resident_address(storage)
                    .unwrap()
                    + offset
            };
            assert_eq!(actual, expected);
            assert_eq!(page(&mut nvn, &mut guest, address - PAGE_SIZE), 0);
            if backing == 0 {
                assert!(nvn.guest_texture(&guest, texture).is_err());
            } else {
                let TextureSource::Upload { texels, .. } =
                    nvn.guest_texture(&guest, texture).unwrap()
                else {
                    panic!("expected a texture uploaded from the mapped backing");
                };
                assert_eq!(texels.as_slice(), &[(offset / PAGE_SIZE) as u8, 0, 0, 255]);
            }
        }

        let update = |nvn: &mut Nvn, guest: &mut Guest, requests: &[[u64; 4]]| {
            for (index, words) in requests.iter().enumerate() {
                for (field, value) in words.iter().enumerate() {
                    guest
                        .memory
                        .write(
                            request + (index * 0x28 + field * 8) as u64,
                            &value.to_le_bytes(),
                        )
                        .unwrap();
                }
            }
            guest.cpu.regs[..3].copy_from_slice(&[virtual_pool, requests.len() as u64, request]);
            nvn.call("nvnMemoryPoolMapVirtual", guest)
        };
        // The adjacent pages keep their backing when the middle page unmaps
        // or is replaced, with the original offset retained on the right.
        update(
            &mut nvn,
            &mut guest,
            &[[physical, 0, 2 * PAGE_SIZE, 3 * PAGE_SIZE]],
        )
        .unwrap();
        let neighbor = |nvn: &mut Nvn, guest: &mut Guest| {
            [
                page(nvn, guest, address - PAGE_SIZE),
                page(nvn, guest, address + PAGE_SIZE),
            ]
        };
        let sides = neighbor(&mut nvn, &mut guest);
        assert_ne!(sides[0], 0);
        assert_eq!(sides[1], sides[0] + 2 * PAGE_SIZE);
        update(&mut nvn, &mut guest, &[[0, 0, 3 * PAGE_SIZE, PAGE_SIZE]]).unwrap();
        assert_eq!(page(&mut nvn, &mut guest, address), 0);
        assert_eq!(neighbor(&mut nvn, &mut guest), sides);
        update(
            &mut nvn,
            &mut guest,
            &[[physical, 3 * PAGE_SIZE, 3 * PAGE_SIZE, PAGE_SIZE]],
        )
        .unwrap();
        assert_eq!(
            page(&mut nvn, &mut guest, address),
            sides[0] + 3 * PAGE_SIZE
        );
        assert_eq!(neighbor(&mut nvn, &mut guest), sides);

        // Map one distant page, remove it, then map the next page. This
        // crosses the table's 1 GiB rounding boundary without allocating
        // extra guest memory. Old tail entries must not return on regrowth.
        let distant = (1 << 30) + 4 * PAGE_SIZE;
        let first = nvn.page_table(&mut guest).unwrap();
        assert_eq!(first.page_count, 1 << 18);
        for (backing, offset, size) in [
            (physical, distant, 2 << 18),
            (0, distant, 1 << 18),
            (physical, distant + PAGE_SIZE, 2 << 18),
        ] {
            update(&mut nvn, &mut guest, &[[backing, 0, offset, PAGE_SIZE]]).unwrap();
            let table = nvn.page_table(&mut guest).unwrap();
            assert_eq!(
                (table.first_page, table.page_count),
                (first.first_page, size)
            );
            assert_eq!(neighbor(&mut nvn, &mut guest), sides);
            assert_eq!(
                page(&mut nvn, &mut guest, gpu + offset),
                if backing == 0 { 0 } else { sides[0] }
            );
        }
        assert_eq!(page(&mut nvn, &mut guest, gpu + distant), 0);

        // Keeping the previous extent still unmaps the pages of pools that
        // vanished. A subsequent addition must not revive the old mapping.
        nvn.gpu.as_mut().unwrap().keep_page_table_extent = true;
        update(
            &mut nvn,
            &mut guest,
            &[[0, 0, distant + PAGE_SIZE, PAGE_SIZE]],
        )
        .unwrap();
        let retained = nvn.page_table(&mut guest).unwrap();
        assert_eq!(retained.page_count, 2 << 18);
        assert_eq!(page(&mut nvn, &mut guest, gpu + distant + PAGE_SIZE), 0);
        assert_eq!(neighbor(&mut nvn, &mut guest), sides);
        update(&mut nvn, &mut guest, &[[physical, 0, distant, PAGE_SIZE]]).unwrap();
        assert_eq!(page(&mut nvn, &mut guest, gpu + distant), sides[0]);
        assert_eq!(page(&mut nvn, &mut guest, gpu + distant + PAGE_SIZE), 0);

        // A request list with an invalid range leaves every mapping intact.
        assert!(
            update(
                &mut nvn,
                &mut guest,
                &[
                    [0, 0, 3 * PAGE_SIZE, PAGE_SIZE],
                    [0, 0, virtual_size, PAGE_SIZE]
                ],
            )
            .is_err()
        );
        assert_eq!(
            page(&mut nvn, &mut guest, address),
            sides[0] + 3 * PAGE_SIZE
        );
        assert_eq!(neighbor(&mut nvn, &mut guest), sides);
    }

    #[test]
    fn mesh_indirect_accepts_a_count_at_the_end_of_a_pool() {
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let pool = 1;
        let base = 0x10_0000;
        let address = 0x20_0000;
        let size = 4096;
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([(
                "Storage".into(),
                Args {
                    x: [base, size, 0, 0],
                    ..Args::default()
                },
            )]),
        )
        .unwrap();
        nvn.objects.get_mut(&pool).unwrap().state.insert(
            "GpuAddress".into(),
            Args {
                x: [address, 0, 0, 0],
                ..Args::default()
            },
        );
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, size, READ | WRITE, STATE_NORMAL, "mesh count")
            .unwrap();
        memory.write(base + size - 4, &73u32.to_le_bytes()).unwrap();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut command = Command {
            name: "nvnCommandBufferDrawMeshTasksIndirect",
            x: [0; 8],
            v: [0; 8],
            captured: Vec::new(),
            states: Default::default(),
        };
        command.x[1] = address + size - 4;
        let mut reads = Vec::new();
        let groups = nvn.mesh_groups(&mut guest, &command, &mut reads).unwrap();
        assert!(reads.is_empty());
        assert!(matches!(groups, super::MeshGroups::Indirect { .. }));

        // An earlier dispatch wrote a temporary storage binding at the
        // same guest address. The next draw must pick up its new count.
        let temporary = 0x30_0000;
        let count = 31u32.to_le_bytes();
        let backend = nvn.gpu.as_mut().unwrap();
        backend.renderer.resident_buffer(temporary, 16).unwrap();
        backend
            .renderer
            .upload_resident(temporary, 0, &count)
            .unwrap();
        let token = backend.renderer.read_resident(temporary, 0, 4).unwrap();
        backend
            .pending_storage
            .push((token, base + size - 4..base + size, 0, 0, command.x[1]));
        let mut reads = Vec::new();
        let groups = nvn.mesh_groups(&mut guest, &command, &mut reads).unwrap();
        assert!(reads.is_empty());
        assert!(matches!(groups, super::MeshGroups::Indirect { .. }));
        assert_eq!(guest.memory.read_u32(base + size - 4).unwrap(), 31);
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        let token = renderer.read_resident(base, size - 4, 4).unwrap();
        renderer.flush().unwrap();
        assert_eq!(renderer.take_reads(&[token])[&token], count);
    }

    #[test]
    fn observable_marker_leaves_later_writes_in_the_same_submission_pending() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let base = 0x10_0000;
        backend.renderer.resident_buffer(base, 4096).unwrap();
        backend.renderer.upload_resident(base, 0, &[1; 16]).unwrap();
        let serial = backend.renderer.recorded_serial();
        backend.record_page_table_write(serial, None);
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let marker = nvn.gpu_observable(serial).unwrap();
        let backend = nvn.gpu.as_mut().unwrap();
        backend
            .renderer
            .upload_resident(base, 16, &[2; 16])
            .unwrap();
        assert_eq!(backend.renderer.recorded_serial(), serial);
        backend.record_page_table_write(serial, None);
        backend.renderer.submit_through(serial).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !nvn.gpu_marker_done(marker) {
            assert!(
                std::time::Instant::now() < deadline,
                "GPU marker did not complete"
            );
            std::thread::yield_now();
        }

        let mut memory = echora_guest::memory::Memory::new(1 << 39);
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        assert_eq!(nvn.gpu_read_wait_serial().unwrap(), None);
        nvn.resolve_gpu_written(&mut guest, 0..0).unwrap();
        let backend = nvn.gpu.as_mut().unwrap();
        assert!(backend.renderer.completed_serial() < serial);
        assert!(backend.page_table_writes);
        backend.wait_for_table_writes(None).unwrap();
        assert!(backend.renderer.completed_serial() >= serial);
        assert!(!backend.page_table_writes);
    }

    #[test]
    fn shared_write_extension_keeps_ranges_sorted_and_coalesced() {
        let range = |file, start, end| SharedRange { file, start, end };
        let mut ranges = vec![range(1, 1, 8), range(1, 12, 20), range(3, 3, 7)];
        extend_shared_writes(&mut ranges, vec![range(3, 4, 6), range(1, 2, 8)]);
        assert_eq!(ranges, [range(1, 1, 8), range(1, 12, 20), range(3, 3, 7)]);

        extend_shared_writes(
            &mut ranges,
            vec![
                range(3, 7, 8),
                range(1, 9, 12),
                range(2, 2, 10),
                range(1, 8, 9),
                range(0, 0, 1),
            ],
        );
        assert_eq!(
            ranges,
            [
                range(0, 0, 1),
                range(1, 1, 20),
                range(2, 2, 10),
                range(3, 3, 8)
            ]
        );
    }

    #[test]
    fn shared_write_wait_uses_the_newest_overlapping_submission() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let range = |file, start, end| SharedRange { file, start, end };
        backend.record_page_table_write(1, None);
        backend.record_page_table_write(2, Some(vec![range(1, 0, 16)].into()));
        backend.record_page_table_write(3, Some(vec![range(2, 0, 16)].into()));
        backend.record_page_table_write(
            4,
            Some(
                vec![
                    range(1, 16, 32),
                    range(2, 24, 32),
                    range(1, 8, 16),
                    range(1, 12, 24),
                ]
                .into(),
            ),
        );

        assert_eq!(backend.shared_write_serial(range(1, 0, 8)), 2);
        assert_eq!(backend.shared_write_serial(range(1, 7, 9)), 4);
        assert_eq!(backend.shared_write_serial(range(2, 7, 9)), 3);
        assert_eq!(backend.shared_write_serial(range(2, 21, 24)), 1);
        assert_eq!(backend.shared_write_serial(range(2, 24, 25)), 4);
        assert_eq!(backend.shared_write_serial(range(1, 32, 40)), 1);
        assert!(backend.has_pending_bounded_write(backend.shared_write_serial(range(1, 0, 8))));
        assert!(!backend.has_pending_bounded_write(backend.shared_write_serial(range(1, 32, 40))));
        backend.discard_shared_writes_through(2);
        assert_eq!(backend.shared_writes.front().unwrap().0, 3);
        assert_eq!(backend.shared_write_serial(range(1, 7, 9)), 4);

        backend.record_page_table_write(5, None);
        assert!(backend.shared_writes.is_empty());
        assert_eq!(backend.shared_write_serial(range(1, 0, 16)), 5);
        assert!(!backend.has_pending_bounded_write(backend.shared_write_serial(range(1, 0, 16))));
    }

    #[test]
    fn draw_input_writes_follow_new_ranges_in_one_submission_and_republished_aliases() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let base = 0x4000;
        backend.shared_pools.insert(base, (64, 1, 0));
        backend.record_pool_share(base, 64);
        let store = |start| {
            Some(
                vec![SharedRange {
                    file: 1,
                    start,
                    end: start + 8,
                }]
                .into(),
            )
        };
        backend.record_page_table_write(1, store(8));
        let mut nvn = Nvn {
            gpu: Some(backend),
            ..Nvn::default()
        };
        let read = |nvn: &Nvn, len| nvn.draw_input_write_serial(base..base + len);
        assert_eq!(read(&nvn, 8), Some(0));
        assert_eq!(read(&nvn, 8), Some(0));
        assert_eq!(nvn.gpu.as_ref().unwrap().input_write_hits.get(), 1);
        assert_eq!(read(&nvn, 9), Some(1));
        assert_eq!(read(&nvn, 8), Some(0));
        nvn.gpu
            .as_mut()
            .unwrap()
            .record_page_table_write(1, store(0));
        assert_eq!(read(&nvn, 8), Some(1));
        let other = 0x40_4000;
        assert_eq!(nvn.draw_input_write_serial(other..other + 8), None);
        let backend = nvn.gpu.as_mut().unwrap();
        backend.shared_pools.insert(other, (64, 1, 0));
        backend.record_pool_share(other, 64);
        assert_eq!(nvn.draw_input_write_serial(other..other + 8), Some(1));
        let backend = nvn.gpu.as_mut().unwrap();
        backend.shared_pools.insert(other, (64, 2, 0));
        backend.record_pool_share(other, 64);
        assert_eq!(nvn.draw_input_write_serial(other..other + 8), Some(0));
        nvn.gpu.as_mut().unwrap().record_page_table_write(2, None);
        assert_eq!(nvn.draw_input_write_serial(other..other + 8), Some(2));
        nvn.reset_gpu_stats();
        assert_eq!(nvn.gpu.as_ref().unwrap().input_write_hits.get(), 0);
    }

    #[test]
    fn completing_an_earlier_submission_updates_the_cached_write_floor() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let base = 0x4000;
        backend.shared_pools.insert(base, (64, 1, 0));
        backend.record_pool_share(base, 64);
        backend.renderer.resident_buffer(base, 4096).unwrap();
        backend.renderer.upload_resident(base, 0, &[1; 16]).unwrap();
        let first = backend.renderer.recorded_serial();
        backend.renderer.submit_through(first).unwrap();
        backend.renderer.upload_resident(base, 0, &[2; 16]).unwrap();
        let second = backend.renderer.recorded_serial();
        assert!(second > first);
        backend.record_page_table_write(
            second,
            Some(
                vec![SharedRange {
                    file: 1,
                    start: 32,
                    end: 48,
                }]
                .into(),
            ),
        );
        let mut nvn = Nvn {
            gpu: Some(backend),
            ..Nvn::default()
        };
        let read = |nvn: &Nvn| nvn.draw_input_write_serial(base..base + 8);
        let initial = nvn.gpu.as_ref().unwrap().renderer.completed_serial();
        assert_eq!(read(&nvn), Some(initial));
        assert_eq!(read(&nvn), Some(initial));
        nvn.gpu.as_mut().unwrap().renderer.wait_for(first).unwrap();
        assert_eq!(read(&nvn), Some(first));
        nvn.gpu.as_mut().unwrap().renderer.flush().unwrap();
        assert_eq!(read(&nvn), None);
    }

    #[test]
    fn projected_writes_follow_only_additions_to_their_own_table() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let (buffer, _) = backend.renderer.resident_buffer(7, 8192).unwrap();
        let Some(address) = backend.renderer.buffer_address(buffer) else {
            return;
        };
        let page = echora_shader_abi::PAGE_SIZE;
        let initial = 10 * page;
        let entries = |addresses: &[u64]| {
            let mapping = super::writer_ranges::project_table(
                initial,
                page,
                addresses,
                vec![super::writer_ranges::ImportedSpan {
                    file: 1,
                    device: address..address + 2 * page,
                    offset: 0,
                }],
            );
            super::PageBuild {
                first: 10,
                entries: addresses.to_vec(),
                pools: Default::default(),
                run_hints: Default::default(),
                shared_mapping: std::cell::OnceCell::from(mapping),
                file_page_index: Default::default(),
                projections: Default::default(),
            }
        };
        let first = backend
            .set_page_table((0, 0), entries(&[address, 0, 0]), None)
            .unwrap();
        let touches = |start| SharedRange {
            file: 1,
            start,
            end: start + 8,
        };
        let original = backend.page_build.as_ref().unwrap();
        let mapping = backend.shared_page_mapping(original).unwrap();
        let index = Arc::new(super::writer_ranges::FilePageIndex::new(mapping).unwrap());
        let ranges: Vec<_> = std::iter::once(initial..initial + page + 8).collect();
        backend.record_page_table_write(
            1,
            Some(super::BoundedWrites {
                shared: Vec::new(),
                indexed: vec![super::IndexedWrites {
                    index,
                    ranges: ranges.clone(),
                }],
                virtual_ranges: ranges,
            }),
        );
        assert_eq!(backend.shared_write_serial(touches(0)), 1);
        let unchanged = backend
            .set_page_table((0, 1), entries(&[address, 0, 0]), None)
            .unwrap();
        assert_eq!(first, unchanged);
        let base = 0x10000;
        backend.shared_pools.insert(base, (page, 1, page));
        backend.record_pool_share(base, page);
        let mut nvn = Nvn {
            gpu: Some(backend),
            ..Nvn::default()
        };
        assert_eq!(nvn.draw_input_write_serial(base..base + 8), Some(0));
        let extended = nvn
            .gpu
            .as_mut()
            .unwrap()
            .set_page_table((0, 2), entries(&[address, address + page, 0]), None)
            .unwrap();
        assert_eq!(extended, first);
        assert_eq!(nvn.draw_input_write_serial(base..base + 8), Some(1));
        let mut backend = nvn.gpu.take().unwrap();
        assert_eq!(backend.shared_write_serial(touches(0)), 1);
        assert_eq!(backend.shared_write_serial(touches(page)), 1);
        assert_eq!(backend.shared_write_serial(touches(page + 8)), 0);
        assert_eq!(backend.unbounded_write_serial, 0);

        // A replacement gives newer work a different buffer. The previous
        // serial's virtual ranges must not be projected through it.
        let replaced = backend
            .set_page_table((0, 3), entries(&[address + page, 0, 0]), None)
            .unwrap();
        assert_ne!(replaced.address, first.address);
        backend
            .set_page_table((0, 4), entries(&[address + page, address, 0]), None)
            .unwrap();
        assert_eq!(backend.shared_write_serial(touches(page + 8)), 0);
        assert_eq!(backend.shared_write_serial(touches(page)), 1);

        // A resize also changes the binding. A real shared write through
        // the retired table remains pending, but its virtual addresses must
        // not acquire mappings from the smaller or subsequently reused table.
        backend.record_page_table_write(
            2,
            Some(super::BoundedWrites {
                shared: vec![touches(64)],
                indexed: Vec::new(),
                virtual_ranges: std::iter::once(initial + page..initial + page + 128).collect(),
            }),
        );
        let short = backend
            .set_page_table((0, 5), entries(&[address + page]), Some(&[]))
            .unwrap();
        assert_ne!(short.address, replaced.address);
        backend
            .set_page_table(
                (0, 6),
                entries(&[address + page, address, 0]),
                Some(&[1..2]),
            )
            .unwrap();
        assert_eq!(backend.shared_write_serial(touches(64)), 2);
        assert_eq!(backend.shared_write_serial(touches(96)), 1);
    }

    #[test]
    fn empty_draws_do_not_resolve_program_or_buffer_bindings() {
        let mut nvn = Nvn::default();
        let mut memory = echora_guest::memory::Memory::new(1 << 39);
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        for (name, count_arg) in [
            ("nvnCommandBufferDrawArrays", 3),
            ("nvnCommandBufferDrawElements", 3),
            ("nvnCommandBufferDrawElementsBaseVertex", 3),
            ("nvnCommandBufferDrawArraysInstanced", 5),
            ("nvnCommandBufferDrawElementsInstanced", 7),
            ("nvnCommandBufferDrawMeshTasks", 2),
        ] {
            let mut command = Command {
                name,
                x: [1; 8],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            };
            command.x[count_arg] = 0;
            nvn.gpu_draw(&mut guest, &command).unwrap();
            command.x[count_arg] = 1;
            assert!(nvn.gpu_draw(&mut guest, &command).is_err());
        }
    }

    #[test]
    fn draw_attachments_follow_target_moves_and_changes_to_views_and_pools() {
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Default::default()
        };
        let args = |x| Args {
            x,
            ..Args::default()
        };
        for pool in [1, 2] {
            nvn.initialize(
                pool,
                "MemoryPool",
                BTreeMap::from([("Storage".into(), args([0x20_0000, 0x10000, 0, 0]))]),
            )
            .unwrap();
        }
        for (id, pool) in [(3, 1), (4, 1), (5, 2)] {
            nvn.initialize(
                id,
                "Texture",
                BTreeMap::from([
                    ("Storage".into(), args([pool, 0, 0, 0])),
                    ("Width".into(), args([32, 0, 0, 0])),
                    ("Height".into(), args([32, 0, 0, 0])),
                    ("Format".into(), args([37, 0, 0, 0])),
                ]),
            )
            .unwrap();
        }
        nvn.ensure_render_target(3).unwrap();
        assert_eq!(nvn.draw_color_attachment(1, 5, 0).unwrap(), (3, 0));
        assert_eq!(nvn.draw_color_attachment(1, 5, 0).unwrap(), (3, 0));
        assert_eq!(nvn.draw_color_attachment(1, 5, 1).unwrap(), (3, 1));
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .move_target(3, 4)
            .unwrap();
        assert_eq!(nvn.draw_color_attachment(1, 5, 1).unwrap(), (4, 1));
        // Only the view changes. It has never owned a renderer image.
        nvn.objects
            .get_mut(&5)
            .unwrap()
            .builder
            .get_mut("Storage")
            .unwrap()
            .x[1] = 0x1000;
        nvn.object_changed(5, "Texture");
        assert_eq!(nvn.draw_color_attachment(1, 5, 1).unwrap(), (5, 1));
        nvn.objects
            .get_mut(&5)
            .unwrap()
            .builder
            .get_mut("Storage")
            .unwrap()
            .x[1] = 0;
        nvn.object_changed(5, "Texture");
        assert_eq!(nvn.draw_color_attachment(1, 5, 0).unwrap(), (4, 0));
        nvn.objects
            .get_mut(&2)
            .unwrap()
            .builder
            .get_mut("Storage")
            .unwrap()
            .x[0] = 0x30_0000;
        nvn.object_changed(2, "MemoryPool");
        assert_eq!(nvn.draw_color_attachment(1, 5, 0).unwrap(), (5, 0));
        assert_eq!(nvn.draw_color_attachment(1, 3, 0).unwrap(), (4, 0));
    }

    #[test]
    fn target_index_follows_virtual_sources_through_recreation_and_remapping() {
        use echora_guest::cpu::Cpu;
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Default::default()
        };
        let args = |x| Args {
            x,
            ..Default::default()
        };
        let pool = |base| BTreeMap::from([("Storage".into(), args([base, 0x1000, 0, 0]))]);
        let (old, new, owner, image) = (1, 2, 3, 4);
        nvn.initialize(old, "MemoryPool", pool(0x20000)).unwrap();
        nvn.initialize(new, "MemoryPool", pool(0x30000)).unwrap();
        nvn.initialize(owner, "MemoryPool", pool(0)).unwrap();
        nvn.objects
            .get_mut(&owner)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([0x100000, 0, 0, 0]));
        nvn.initialize(
            image,
            "Texture",
            BTreeMap::from([
                ("Storage".into(), args([owner, 0, 0, 0])),
                ("Width".into(), args([16, 0, 0, 0])),
                ("Height".into(), args([16, 0, 0, 0])),
                ("Format".into(), args([37, 0, 0, 0])),
            ]),
        )
        .unwrap();
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x10000, 0x1000, READ | WRITE, STATE_NORMAL, "mapping")
            .unwrap();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let map = |nvn: &mut Nvn, guest: &mut Guest<'_>, source| {
            for (i, word) in [source, 0, 0, 0x1000u64].into_iter().enumerate() {
                guest
                    .memory
                    .write(0x10000 + 8 * i as u64, &word.to_le_bytes())
                    .unwrap();
            }
            guest.cpu.regs[..3].copy_from_slice(&[owner, 1, 0x10000]);
            assert!(nvn.call("nvnMemoryPoolMapVirtual", guest).unwrap());
        };
        map(&mut nvn, &mut guest, old);
        assert_eq!(nvn.texture_storage(image), Some(0x20000));
        nvn.ensure_render_target(image).unwrap();
        nvn.refresh_target_index();
        assert_eq!(
            nvn.gpu.as_ref().unwrap().target_index.storage[&0x20000],
            [image]
        );
        nvn.invalidate_target_pool(new);
        assert!(nvn.target_index_current());

        guest.cpu.regs[0] = old;
        assert!(nvn.call("nvnMemoryPoolFinalize", &mut guest).unwrap());
        assert!(!nvn.target_index_current());
        nvn.refresh_target_index();
        assert!(nvn.gpu.as_ref().unwrap().target_index.storage.is_empty());
        nvn.initialize(old, "MemoryPool", pool(0x40000)).unwrap();
        nvn.pool_epoch += 1; // As in nvnMemoryPoolInitialize after publishing the pool.
        assert!(!nvn.target_index_current());
        nvn.refresh_target_index();
        assert_eq!(
            nvn.gpu.as_ref().unwrap().target_index.storage[&0x40000],
            [image]
        );

        map(&mut nvn, &mut guest, new);
        assert_eq!(nvn.texture_storage(image), Some(0x30000));
        nvn.ensure_render_target(image).unwrap();
        nvn.refresh_target_index();
        nvn.invalidate_target_pool(old);
        assert!(nvn.target_index_current());
        nvn.invalidate_target_pool(new);
        assert!(!nvn.target_index_current());
    }

    #[test]
    fn target_index_updates_when_backing_storage_changes() {
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            0x1000,
            "MemoryPool",
            BTreeMap::from([("Storage".to_owned(), args([0x10_0000, 0x10000, 0, 0]))]),
        )
        .unwrap();
        let props = BTreeMap::from([
            ("Storage".to_owned(), args([0x1000, 0x2000, 0, 0])),
            ("Width".to_owned(), args([16, 0, 0, 0])),
            ("Height".to_owned(), args([16, 0, 0, 0])),
            ("Format".to_owned(), args([37, 0, 0, 0])),
        ]);
        nvn.initialize(0x2000, "Texture", props.clone()).unwrap();
        nvn.ensure_render_target(0x2000).unwrap();
        nvn.refresh_target_index();
        assert_eq!(
            nvn.gpu.as_ref().unwrap().target_index.storage[&0x10_2000],
            [0x2000]
        );
        nvn.initialize(0x3000, "Texture", props.clone()).unwrap();
        assert!(nvn.target_index_current());
        nvn.initialize(
            0x4000,
            "MemoryPool",
            BTreeMap::from([("Storage".to_owned(), args([0x30_0000, 0x10000, 0, 0]))]),
        )
        .unwrap();
        assert!(nvn.target_index_current());

        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .move_target(0x2000, 0x3000)
            .unwrap();
        nvn.evict_bindings();
        assert!(!nvn.target_index_current());
        assert_eq!(nvn.resolve_color_target(0x2000, 0).unwrap(), (0x3000, 0));
        assert!(nvn.target_index_current());
        assert_eq!(
            nvn.gpu.as_ref().unwrap().target_index.storage[&0x10_2000],
            [0x3000]
        );

        let mut props = props;
        props.get_mut("Storage").unwrap().x[1] = 0x3000;
        nvn.objects.get_mut(&0x3000).unwrap().builder = props;
        nvn.object_changed(0x3000, "Texture");
        assert!(!nvn.target_index_current());
        nvn.refresh_target_index();
        let index = &nvn.gpu.as_ref().unwrap().target_index;
        assert!(!index.storage.contains_key(&0x10_2000));
        assert_eq!(index.storage[&0x10_3000], [0x3000]);

        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut memory = echora_guest::memory::Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        guest.cpu.regs[0] = 0x1000;
        assert!(nvn.call("nvnMemoryPoolFinalize", &mut guest).unwrap());
        assert!(!nvn.target_index_current());
        let index = &nvn.gpu.as_ref().unwrap().target_index;
        assert_eq!(index.changed.iter().copied().collect::<Vec<_>>(), [0x3000]);
        nvn.refresh_target_index();
        assert!(nvn.gpu.as_ref().unwrap().target_index.storage.is_empty());
        nvn.initialize(
            0x1000,
            "MemoryPool",
            BTreeMap::from([("Storage".to_owned(), args([0x20_0000, 0x10000, 0, 0]))]),
        )
        .unwrap();
        nvn.refresh_target_index();
        assert_eq!(
            nvn.gpu.as_ref().unwrap().target_index.storage[&0x20_3000],
            [0x3000]
        );
    }

    /// A memoized binding of texture `texture` sampling `source`, over
    /// `backing`.
    fn memo_binding(
        texture: u64,
        source: TextureSource,
        backing: Option<TextureBacking>,
    ) -> super::super::ResolvedBinding {
        super::super::ResolvedBinding {
            source,
            sampler: Sampler::default(),
            sample_type: super::shader::SampleType::Float,
            backing,
            gpu_writes: 0,
            present: 0,
            texture,
        }
    }

    #[test]
    fn a_new_render_target_evicts_cached_uploads_of_its_mip_aliases() {
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x10_0000;
        let args = |x| Args {
            x,
            ..Default::default()
        };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 0x10000, 0, 0]))]),
        )
        .unwrap();
        let texture = |size, levels, offset| {
            BTreeMap::from([
                ("Width".into(), scalar(size)),
                ("Height".into(), scalar(size)),
                ("Levels".into(), scalar(levels)),
                ("Format".into(), scalar(37)),
                ("Storage".into(), args([1, offset, 0, 0])),
            ])
        };
        let parent = texture(16, 4, 0);
        let format = crate::nvn_format::info(37).unwrap();
        let layout = crate::nvn::texture_layout_layers(&parent, format, [16, 16, 1], 1, 4);
        let mip = crate::nvn_format::block_linear_mips(format, [16, 16, 1], layout, 4)
            .nth(1)
            .unwrap();
        nvn.initialize(2, "Texture", parent).unwrap();
        nvn.initialize(3, "Texture", texture(8, 1, mip.offset))
            .unwrap();
        nvn.initialize(4, "Texture", texture(8, 1, 0x8000)).unwrap();
        nvn.evict_bindings();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x10000, READ | WRITE, STATE_NORMAL, "mip aliases")
            .unwrap();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        for key in [3, 4] {
            let (source, backing) = nvn.resolve_sampled_texture(&mut guest, key).unwrap();
            assert!(matches!(source, TextureSource::Upload { .. }));
            nvn.remember_binding(key, key, source, Sampler::default(), backing);
        }
        // A later pass renders through the larger texture object rather
        // than the separate object used to sample level one.
        nvn.ensure_render_target(2).unwrap();
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .clear_color(2, None, vk::ClearColorValue { float32: [0.5; 4] })
            .unwrap();
        assert!(matches!(
            nvn.texture_source_resolved(&guest, 3).unwrap(),
            TextureSource::TargetView {
                key: 2,
                base_level: 1,
                ..
            }
        ));
        nvn.evict_bindings();
        assert!(
            nvn.memoized_binding(3).is_none(),
            "obsolete mip upload survived"
        );
        assert!(
            nvn.memoized_binding(4).is_some(),
            "unrelated upload was evicted"
        );
    }

    #[test]
    fn first_render_target_write_evicts_cached_storage_aliases() {
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x10_0000;
        let args = |x| Args {
            x,
            ..Default::default()
        };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 0x10000, 0, 0]))]),
        )
        .unwrap();
        let texture = BTreeMap::from([
            ("Width".into(), scalar(16)),
            ("Height".into(), scalar(16)),
            ("Format".into(), scalar(37)),
            ("Storage".into(), args([1, 0, 0, 0])),
        ]);
        nvn.initialize(2, "Texture", texture.clone()).unwrap();
        nvn.initialize(3, "Texture", texture).unwrap();
        nvn.ensure_render_target(2).unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.target_is_undefined(2));
        // The newly allocated image has no contents yet. A sampling
        // alias legitimately reads guest storage until its first write.
        nvn.evict_bindings();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x10000, READ | WRITE, STATE_NORMAL, "target alias")
            .unwrap();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let (source, backing) = nvn.resolve_sampled_texture(&mut guest, 3).unwrap();
        assert!(matches!(source, TextureSource::Upload { .. }));
        nvn.remember_binding(3, 3, source, Sampler::default(), backing);
        nvn.gpu_clear_color(&guest, (2, 0, 0), [0.5_f32.to_bits(); 4], None, 0xf, 0)
            .unwrap();
        assert!(matches!(
            nvn.texture_source_resolved(&guest, 3).unwrap(),
            TextureSource::Target(2)
        ));
        nvn.evict_bindings();
        assert!(
            nvn.memoized_binding(3).is_none(),
            "obsolete upload survived the first target write"
        );
        let (source, _) = nvn.resolve_sampled_texture(&mut guest, 3).unwrap();
        assert!(matches!(source, TextureSource::Target(2)));
        let pixels = nvn
            .gpu
            .as_mut()
            .unwrap()
            .renderer
            .read_target_slice(2, 0, 0)
            .unwrap();
        assert_eq!(pixels.len(), 16 * 16);
        assert!(
            pixels
                .iter()
                .all(|pixel| pixel.iter().all(|value| (*value - 0.5).abs() < 0.01))
        );
    }

    #[test]
    fn binding_evictions_do_not_carry_over_to_the_next_batch() {
        let mut nvn = Nvn::default();
        let base = 0x20_0000;
        let binding_over = |start| {
            memo_binding(
                1,
                TextureSource::Target(2),
                Some(TextureBacking::linear(start, 4)),
            )
        };
        nvn.binding_memo.1.insert(1, binding_over(base));
        nvn.binding_memo.1.insert(2, binding_over(base - 4));
        nvn.binding_evictions.push((9, [base, base]));
        nvn.evict_bindings();
        assert!(!nvn.binding_memo.1.contains_key(&1));
        assert!(nvn.binding_memo.1.contains_key(&2));

        nvn.binding_memo.1.insert(1, binding_over(base));
        nvn.binding_evictions.push((10, [base - 4, 0]));
        nvn.evict_bindings();
        assert!(nvn.binding_memo.1.contains_key(&1));
        assert!(!nvn.binding_memo.1.contains_key(&2));
    }

    /// A pool at guest `base` (0x1000 bytes) and a 2x1 texture over its
    /// start.
    fn texture_over(nvn: &mut Nvn, pool: u64, texture: u64, base: u64) {
        let args = |x| Args { x, v: [0; 2] };
        let scalar = |value| args([value, 0, 0, 0]);
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 0x1000, 0, 0]))]),
        )
        .unwrap();
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([
                ("Target".into(), scalar(1)),
                ("Width".into(), scalar(2)),
                ("Height".into(), scalar(1)),
                ("Levels".into(), scalar(1)),
                ("Format".into(), scalar(10)),
                ("Storage".into(), args([pool, 0, 0, 0])),
            ]),
        )
        .unwrap();
    }

    #[test]
    fn an_invalidated_texture_evicts_the_bindings_that_can_see_it() {
        let mut nvn = Nvn::default();
        let base = 0x20_0000;
        let texture = 4;
        texture_over(&mut nvn, 3, texture, base);
        let far = || Some(TextureBacking::linear(0x90_0000, 0x100));
        let fill = |memo: &mut super::super::FastMap<u64, super::super::ResolvedBinding>| {
            memo.clear();
            // Of the texture itself.
            memo.insert(
                1,
                memo_binding(
                    texture,
                    TextureSource::Upload {
                        key: texture,
                        generation: 0,
                        width: 2,
                        height: 1,
                        shape: echora_gpu::draw::ImageShape::D2 { layers: 1 },
                        format: vk::Format::R8G8B8A8_UNORM,
                        texels: Default::default(),
                        levels: Arc::from([]),
                    },
                    far(),
                ),
            );
            // Another object sampling it as a render target.
            memo.insert(2, memo_binding(9, TextureSource::Target(texture), far()));
            // Another object over the same storage (a format twin).
            memo.insert(
                3,
                memo_binding(
                    8,
                    TextureSource::Target(8),
                    Some(TextureBacking::linear(base + 4, 4)),
                ),
            );
            // Storage unknown.
            memo.insert(4, memo_binding(7, TextureSource::Target(7), None));
            // Elsewhere: kept.
            memo.insert(5, memo_binding(6, TextureSource::Target(6), far()));
        };
        fill(&mut nvn.binding_memo.1);
        let mut queued = super::super::FastMap::default();
        fill(&mut queued);
        nvn.queue_memos.insert(77, (Default::default(), queued));
        let (serial, inputs) = (nvn.binding_serial, nvn.pool_inputs);

        nvn.evict_texture_bindings(texture);
        let kept = |memo: &super::super::FastMap<u64, super::super::ResolvedBinding>| {
            let mut kept: Vec<u64> = memo.keys().copied().collect();
            kept.sort_unstable();
            kept
        };
        assert_eq!(kept(&nvn.binding_memo.1), [5]);
        // Other queues' memoized bindings go the same way.
        assert_eq!(kept(&nvn.queue_memos[&77].1), [5]);
        assert!(nvn.pool_inputs > inputs);
        assert_eq!(nvn.binding_serial, serial);

        // A texture whose storage is unknown: every binding resolves anew.
        fill(&mut nvn.binding_memo.1);
        nvn.evict_texture_bindings(0x5555);
        assert_eq!(nvn.binding_serial, serial + 1);
        assert_eq!(kept(&nvn.binding_memo.1), [1, 2, 3, 4, 5]);
    }

    #[test]
    fn a_pool_list_made_while_a_binding_in_it_is_evicted_is_not_reused() {
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x20_0000;
        let (storage, texture, descriptors) = (3, 4, 6);
        texture_over(&mut nvn, storage, texture, base);
        let args = |x| Args { x, v: [0; 2] };
        nvn.initialize(
            descriptors,
            "TexturePool",
            BTreeMap::from([("Storage".into(), args([storage, 0x800, 16, 0]))]),
        )
        .unwrap();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x1000, READ | WRITE, STATE_NORMAL, "pool list race")
            .unwrap();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        // The texture is registered as handle 9 and resolves when listed.
        core.cpu.regs[..4].copy_from_slice(&[descriptors, 9, texture, 0]);
        assert!(
            nvn.call("nvnTexturePoolRegisterTexture", &mut core)
                .unwrap()
        );
        nvn.render.state.insert(
            "SetTexturePool",
            Command {
                name: "nvnCommandBufferSetTexturePool",
                x: [0, descriptors, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );
        // Handle 2, listed first, is memoized over the same bytes, which
        // GPU work wrote in place: resolving handle 9 stores those writes
        // and evicts handle 2's binding after it joined the list.
        let written = TextureBacking::linear(base, 0x10);
        nvn.binding_memo.0 = (nvn.binding_epoch, 0, nvn.binding_serial, 0);
        nvn.binding_memo.1.insert(
            2,
            memo_binding(99, TextureSource::Target(99), Some(written)),
        );
        {
            let backend = nvn.gpu.as_mut().unwrap();
            backend.textures.insert(
                99,
                (
                    0,
                    TextureSource::Target(99),
                    TextureBacking::linear(base, 0x10),
                ),
            );
            backend.in_place_writes.push(base..base + 0x10);
        }
        nvn.render.bound_textures.insert((0, 0), [2, 0, 0]);
        nvn.render.bound_textures.insert((0, 1), [9, 0, 0]);

        let first = nvn.pool_entries(&mut core, 0, &[]).unwrap();
        assert_eq!(first.len(), 2);
        assert!(!nvn.binding_memo.1.contains_key(&2));
        let backend = nvn.gpu.as_ref().unwrap();
        assert_eq!(
            backend.stat_value("stat: pool entry lists changed while made"),
            1
        );
        // Made again: handle 2 no longer resolves (its binding is gone).
        let second = nvn.pool_entries(&mut core, 0, &[]).unwrap();
        assert_eq!(
            second.iter().map(|entry| entry.texture).collect::<Vec<_>>(),
            [9]
        );
    }

    #[test]
    fn texel_writes_evict_only_the_bindings_over_them() {
        let mut nvn = Nvn::default();
        let binding =
            |texture: u64, backing: Option<TextureBacking>| super::super::ResolvedBinding {
                source: TextureSource::Target(texture),
                sampler: Sampler::default(),
                sample_type: super::shader::SampleType::Float,
                backing,
                gpu_writes: 0,
                present: 0,
                texture,
            };
        let fill = |nvn: &mut Nvn| {
            nvn.binding_memo.1.clear();
            nvn.binding_memo
                .1
                .insert(1, binding(1, Some(TextureBacking::linear(0x1000, 0x100))));
            nvn.binding_memo
                .1
                .insert(2, binding(2, Some(TextureBacking::linear(0x2000, 0x100))));
            // Storage unknown: any write may change it.
            nvn.binding_memo.1.insert(3, binding(3, None));
        };
        fill(&mut nvn);
        let inputs = nvn.pool_inputs;
        nvn.evict_bindings_over(&[0x10f0..0x1200]);
        let mut kept: Vec<u64> = nvn.binding_memo.1.keys().copied().collect();
        kept.sort_unstable();
        assert_eq!(kept, [2]);
        assert!(nvn.pool_inputs > inputs);

        // A write elsewhere keeps both known bindings.
        fill(&mut nvn);
        let inputs = nvn.pool_inputs;
        nvn.evict_bindings_over(&[0x3000..0x3010]);
        let mut kept: Vec<u64> = nvn.binding_memo.1.keys().copied().collect();
        kept.sort_unstable();
        assert_eq!(kept, [1, 2]);
        // Pool lists are made again all the same.
        assert!(nvn.pool_inputs > inputs);
    }

    #[test]
    fn texture_storage_index_preserves_flushes_and_named_invalidations() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        backend.textures.insert(
            1,
            (
                0,
                TextureSource::Target(1),
                TextureBacking::linear(0x1000, 0x80),
            ),
        );
        backend.textures.insert(
            2,
            (
                0,
                TextureSource::Target(2),
                TextureBacking::linear(0x1080, 0x80),
            ),
        );
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        nvn.gpu_invalidate(0x2000..0x2010, None);
        assert!(nvn.gpu.as_ref().unwrap().dirty.is_empty());

        nvn.gpu_invalidate(0x1040..0x10c0, None);
        let dirtied = &nvn.gpu.as_ref().unwrap().dirty;
        assert_eq!(dirtied[&1].len(), 1);
        assert_eq!(dirtied[&1][0], 0x40..0x80);
        assert_eq!(dirtied[&2].len(), 1);
        assert_eq!(dirtied[&2][0], 0..0x40);

        nvn.gpu_invalidate(0..0, Some(1));
        let backend = nvn.gpu.as_mut().unwrap();
        assert!(!backend.textures.contains_key(&1));
        assert!(!backend.cached_textures_overlap(&(0x1000..0x1080)));
        assert!(backend.cached_textures_overlap(&(0x1080..0x1081)));
    }

    #[test]
    fn shared_span_index_reuses_lookup_order_and_checks_the_whole_range() {
        let index = GuestFileIndex::new(
            1,
            [
                (0x1000, 0x400, 3, 0x8000),
                (0x1100, 0x80, 4, 0xa000),
                (0x1300, 0x400, 5, 0xc000),
            ]
            .into_iter(),
        );
        assert_eq!(
            index.range(0x1120, 8),
            Some(SharedRange {
                file: 3,
                start: 0x8120,
                end: 0x8128
            })
        );
        assert_eq!(
            index.range(0x1380, 0x100),
            Some(SharedRange {
                file: 5,
                start: 0xc080,
                end: 0xc180
            })
        );
        assert_eq!(index.range(0x13ff, 0x400), None);
        assert_eq!(index.range(u64::MAX, 8), None);
    }

    #[test]
    fn shared_span_buckets_preserve_overlapping_imports_at_boundaries() {
        let index = GuestFileIndex::new(
            1,
            [
                (0, 512, 1, 4096),
                (32, 96, 2, 2048),
                (96, 8, 3, 1024),
                (96, 80, 4, 0),
                (192, 16, 5, 128),
            ]
            .into_iter()
            .chain((0..128).map(|i| (512 + i * 16, 64, 6, i * 1024))),
        );
        for start in [0, 1, 31, 32, 95, 96, 127, 128, 191, 207, 511, 512] {
            for len in [0, 1, 2, 32, 256] {
                let end = start + len;
                let expected: Vec<_> = index
                    .spans
                    .iter()
                    .rev()
                    .filter_map(|span| {
                        let lo = start.max(span.guest);
                        let hi = end.min(span.end);
                        (lo < hi).then(|| SharedRange {
                            file: span.file,
                            start: span.offset + (lo - span.guest),
                            end: span.offset + (hi - span.guest),
                        })
                    })
                    .collect();
                for _ in 0..2 {
                    assert_eq!(index.overlapping(start..end).collect::<Vec<_>>(), expected);
                }
            }
        }
    }

    #[test]
    fn descriptor_tail_cannot_switch_to_a_longer_alias() {
        let index = GuestFileIndex::new(1, [(128, 20, 1, 32), (128, 64, 2, 0)].into_iter());
        assert_eq!(index.range(128, 20).unwrap().file, 1);
        assert_eq!(index.range(128, 32).unwrap().file, 2);
        assert_eq!(index.covering_range(128, 20, 32), None);
        assert_eq!(index.covering_range(128, 21, 32), index.range(128, 32));
        assert_eq!(index.covering_range(128, 16, 16), index.range(128, 16));
    }

    #[test]
    fn shared_span_hints_match_full_search_across_collisions_and_aliases() {
        let index = GuestFileIndex::new(
            1,
            (1..=96).flat_map(|i| {
                let base = i << 16;
                [
                    (base, 128, 1, base),
                    (base, 256, 2, base),
                    (base + 64, 512, 3, base),
                ]
            }),
        );
        for i in [1, 33, 65, 1, 96, 0, 32, 64, 96] {
            for delta in [64, 1, 63, 0, 128, 65535] {
                let addr = (i << 16) + delta;
                assert_eq!(
                    index.after(addr),
                    index.spans.partition_point(|s| s.guest <= addr)
                );
                let expected = index
                    .spans
                    .iter()
                    .filter(|span| span.guest <= addr && addr < span.end)
                    .min_by_key(|span| span.order)
                    .map(|span| {
                        let start = span.offset + (addr - span.guest);
                        SharedRange {
                            file: span.file,
                            start,
                            end: start + 1,
                        }
                    });
                assert_eq!(index.range(addr, 1), expected);
            }
        }
        assert_eq!(index.after(u64::MAX), index.spans.len());
        assert_eq!(GuestFileIndex::default().after(u64::MAX), 0);
    }

    #[test]
    fn draw_replay_and_texture_times_round_only_after_summing_the_measured_work() {
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            ..Nvn::default()
        };
        for _ in 0..3 {
            nvn.gpu
                .as_mut()
                .unwrap()
                .note_texture_check(std::time::Duration::from_nanos(800));
            nvn.gpu
                .as_mut()
                .unwrap()
                .note_draw(std::time::Duration::from_nanos(1_800));
            nvn.note_replay_thread_wait(std::time::Duration::from_nanos(700));
            nvn.note_replay_thread(std::time::Duration::from_nanos(1_400));
        }
        let notes = nvn.gpu.as_ref().unwrap().notes_with_stats();
        assert_eq!(nvn.gpu_draw_count(), 3);
        assert_eq!(notes["stat: draws"], 3);
        assert_eq!(notes["stat: draw microseconds"], 5);
        assert_eq!(notes["stat: texture checks"], 3);
        assert_eq!(notes["stat: texture check microseconds"], 2);
        assert_eq!(notes["stat: replay thread pieces"], 3);
        assert_eq!(notes["stat: replay thread us"], 4);
        assert_eq!(notes["stat: replay thread us waiting for the lock"], 2);
        nvn.reset_gpu_stats();
        nvn.gpu
            .as_mut()
            .unwrap()
            .note_texture_check(std::time::Duration::from_nanos(900));
        assert_eq!(nvn.gpu_draw_count(), 0);
        nvn.gpu
            .as_mut()
            .unwrap()
            .note_draw(std::time::Duration::from_nanos(900));
        nvn.note_replay_thread_wait(std::time::Duration::from_nanos(950));
        nvn.note_replay_thread(std::time::Duration::from_nanos(900));
        let notes = nvn.gpu.as_ref().unwrap().notes_with_stats();
        assert_eq!(notes["stat: draws"], 1);
        assert_eq!(notes["stat: draw microseconds"], 0);
        assert_eq!(notes["stat: texture checks"], 1);
        assert_eq!(notes["stat: texture check microseconds"], 0);
        assert_eq!(notes["stat: replay thread pieces"], 1);
        assert_eq!(notes["stat: replay thread us"], 0);
        assert_eq!(notes["stat: replay thread us waiting for the lock"], 0);
        assert_eq!(nvn.replay_pieces, 4);
    }

    #[test]
    fn loading_retirements_are_separate_from_window_counters() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let name = "stat: buffers retired while preparing bindings";
        backend.stat(name, 2);
        let images = "stat: images retained by later texture pool users";
        backend.stat(images, 4);
        backend.renderer.resident_buffer(7, 4096).unwrap();
        backend.renderer.begin_buffer_bindings();
        backend.renderer.retire_resident_buffer(7);
        backend.renderer.end_buffer_bindings();
        let mut nvn = Nvn {
            gpu: Some(backend),
            ..Nvn::default()
        };
        nvn.reset_gpu_stats();
        let backend = nvn.gpu.as_mut().unwrap();
        backend.stat(name, 1);
        let notes = backend.notes_with_stats();
        assert_eq!(notes[&format!("before profile: {images}")], 4);
        assert_eq!(
            notes["before profile: stat: texture pool waits for retired views"],
            0
        );
        assert!(!notes.contains_key(images));
        assert_eq!(notes[&format!("before profile: {name}")], 3);
        assert_eq!(notes[name], 1);
        assert_eq!(
            notes["before profile: stat: submissions with held binding buffers"],
            0
        );
    }

    #[test]
    fn shared_memory_counters_follow_the_profiling_interval() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        backend.shared_pools.insert(0x4000, (4096, 1, 0));
        backend.record_pool_share(0x4000, 4096);
        let mut nvn = Nvn {
            gpu: Some(backend),
            ..Nvn::default()
        };
        let walk = |nvn: &Nvn| {
            assert_eq!(
                nvn.shared_guest_index()
                    .unwrap()
                    .overlapping(0x4000..0x4100)
                    .count(),
                1
            );
            let counts = &nvn.gpu.as_ref().unwrap().projection_counts;
            super::writer_ranges::project_writes(&[], std::slice::from_ref(&(10..20)), counts)
                .unwrap();
        };
        let check = |nvn: &Nvn, calls| {
            let notes = nvn.gpu.as_ref().unwrap().notes_with_stats();
            for name in [
                "stat: shared write projections",
                "stat: shared write projection writes",
                "stat: shared span index lookups",
                "stat: shared span index spans walked",
            ] {
                assert_eq!(notes[name], calls, "{name}");
            }
            assert_eq!(notes["stat: shared span index spans"], 1);
        };
        walk(&nvn);
        nvn.gpu.as_mut().unwrap().record_pool_share(0x4000, 4096);
        walk(&nvn);
        check(&nvn, 2);
        nvn.reset_gpu_stats();
        check(&nvn, 0);
        walk(&nvn);
        check(&nvn, 1);
    }

    #[test]
    fn shared_aliases_keep_the_longer_span_in_either_order() {
        check_shared_aliases(false);
    }

    #[test]
    fn shared_aliases_extend_split_mappings_across_holes() {
        check_shared_aliases(true);
    }

    fn check_shared_aliases(split: bool) {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};
        use echora_guest::{cpu::Cpu, memory::Memory};
        use echora_shader_abi::PAGE_SIZE as P;

        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        if backend.renderer.gpu.dma_buf_import.is_none() {
            return;
        }
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let mut memory = Memory::new(1 << 39);
        let base = 0x10_0000;
        let gpu = 0x10_0000_0000;
        memory
            .map(
                base,
                if split { P } else { 4 * P },
                READ | WRITE,
                STATE_NORMAL,
                "shared",
            )
            .unwrap();
        if split {
            memory
                .map(base + 2 * P, 2 * P, READ | WRITE, STATE_NORMAL, "tail")
                .unwrap();
        }
        let Some((file, _)) = memory.shared_span(base, P) else {
            return;
        };
        let mut cpu = Cpu::default();
        let add = |nvn: &mut Nvn, owner, size, gpu| {
            let args = |x| Args {
                x,
                ..Default::default()
            };
            nvn.initialize(
                owner,
                "MemoryPool",
                BTreeMap::from([
                    ("Storage".into(), args([base, size, 0, 0])),
                    ("Flags".into(), args([4, 0, 0, 0])),
                ]),
            )
            .unwrap();
            nvn.objects
                .get_mut(&owner)
                .unwrap()
                .state
                .insert("GpuAddress".into(), args([gpu, 0, 0, 0]));
            nvn.pool_epoch += 1;
        };
        let guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        if split {
            add(&mut nvn, 1, P, gpu + 4 * P);
            nvn.share_new_pools(&guest);
            add(&mut nvn, 2, 3 * P, gpu + 5 * P);
            nvn.share_new_pools(&guest);
            assert!(nvn.shared_guest_range(base + P, 4).is_none());
            assert_eq!(
                nvn.shared_guest_range(base + 2 * P, P).unwrap().start,
                base + 2 * P
            );
            assert!(!nvn.gpu.as_ref().unwrap().shared_pools.contains_key(&base));
        }
        add(&mut nvn, 3, 4 * P, gpu);
        add(&mut nvn, 4, P, gpu + 8 * P);
        nvn.share_new_pools(&guest);
        let tail = nvn
            .shared_guest_range(base + 3 * P, P)
            .expect("long pool lost its last page");
        assert_eq!((tail.file, tail.start), (file, base + 3 * P));
        let signature = nvn.pool_share_signature(base, 4);
        add(&mut nvn, 5, P, gpu + 9 * P);
        nvn.share_new_pools(&guest);
        assert_eq!(nvn.pool_share_signature(base, 4), signature);
        let backend = nvn.gpu.as_ref().unwrap();
        assert_eq!(backend.stat_value("stat: shorter pool aliases covered"), 2);
        assert_eq!(
            backend.stat_value("stat: pool shares extended"),
            if split { 2 } else { 0 }
        );
        // A replay view cannot look up guest file mappings on demand.
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        if renderer.gpu.buffer_device_address
            && renderer.address_span(file, base, P).unwrap().is_some()
        {
            let mut view = memory.view();
            let mut replay = Guest {
                cpu: &mut cpu,
                memory: GuestMemory::View(&mut view),
                counter: None,
            };
            nvn.page_table(&mut replay).unwrap();
            eprintln!("checking imported pages through the replay view");
            assert!(
                nvn.shared_table_range(gpu + 3 * P, base + 3 * P, P)
                    .is_some()
            );
            assert!(nvn.shared_table_range(gpu + 8 * P, base, P).is_some());
            if split {
                assert_eq!(
                    nvn.gpu.as_ref().unwrap().renderer.page_table_entries()[1],
                    0
                );
            }
        }
        // Retire the longest alias. Only the surviving pools may be shared.
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        guest.cpu.regs[0] = 3;
        nvn.call("nvnMemoryPoolFinalize", &mut guest).unwrap();
        assert!(nvn.shared_guest_range(base, P).is_none());
        let mut view = memory.view();
        nvn.share_new_pools(&Guest {
            cpu: &mut cpu,
            memory: GuestMemory::View(&mut view),
            counter: None,
        });
        assert!(!nvn.new_pools.is_empty());
        nvn.share_new_pools(&Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        });
        assert!(nvn.shared_guest_range(base, P).is_some());
        assert!(nvn.shared_guest_range(base + 3 * P, P).is_none());
        assert_eq!(nvn.shared_guest_range(base + 2 * P, P).is_some(), split);
    }

    #[test]
    fn the_last_pool_at_a_guest_base_retires_its_resident_buffer() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        if !backend.renderer.gpu.buffer_device_address {
            return;
        }
        let base = 0x10_0000;
        let (old, _) = backend.renderer.resident_buffer(base, 4096).unwrap();
        backend
            .renderer
            .upload_resident(base, 0, &[13, 16, 19, 22])
            .unwrap();
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let mut memory = echora_guest::memory::Memory::new(1 << 39);
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        for handle in [0x3000, 0x4000] {
            nvn.initialize(
                handle,
                "MemoryPool",
                BTreeMap::from([(
                    "Storage".into(),
                    Args {
                        x: [base, 4096, 0, 0],
                        ..Default::default()
                    },
                )]),
            )
            .unwrap();
        }
        guest.cpu.regs[0] = 0x3000;
        nvn.call("nvnMemoryPoolFinalize", &mut guest).unwrap();
        let r = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert_eq!(r.resident_buffer(base, 4096).unwrap(), (old, false));
        let pending = r.read_resident(base, 0, 4).unwrap();
        guest.cpu.regs[0] = 0x4000;
        nvn.call("nvnMemoryPoolFinalize", &mut guest).unwrap();
        let r = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert!(r.resident_address(base).is_none());
        let (new, fresh) = r.resident_buffer(base, 4096).unwrap();
        assert!(fresh);
        assert_ne!(new, old);
        r.flush().unwrap();
        assert_eq!(r.take_reads(&[pending])[&pending], [13, 16, 19, 22]);
    }

    #[test]
    fn finalizing_a_pool_drops_all_of_its_shared_pieces() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        backend.shared_pieces.insert(
            0x1000,
            vec![(0, 0x100, 3, 0x8000), (0x200, 0x100, 3, 0xa000)],
        );
        backend.record_pool_share(0x1000, 0x300);
        backend.shared_pools.insert(0x2000, (0x100, 3, 0x8000));
        backend.record_pool_share(0x2000, 0x100);
        backend
            .shared_pieces
            .insert(0x3000, vec![(0, 0x40, 3, 0xa040)]);
        backend.record_pool_share(0x3000, 0x40);
        backend.shared_pools.insert(0x4000, (0x100, 3, 0xc000));
        backend.record_pool_share(0x4000, 0x100);
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        assert_eq!(nvn.shared_guest_range(0x1020, 8).unwrap().start, 0x8020);
        assert_eq!(nvn.shared_guest_range(0x1200, 8).unwrap().start, 0xa000);
        let previous = nvn.pool_share_signature(0x1000, 4);
        let whole_alias = nvn.pool_share_signature(0x2000, 4);
        let split_alias = nvn.pool_share_signature(0x3000, 4);
        let unrelated = nvn.pool_share_signature(0x4000, 4);
        nvn.gpu_forget_pool(0x1000, true);
        assert_eq!(nvn.shared_guest_range(0x1020, 8), None);
        assert_eq!(nvn.shared_guest_range(0x1200, 8), None);
        assert_ne!(nvn.pool_share_signature(0x2000, 4), whole_alias);
        assert_ne!(nvn.pool_share_signature(0x3000, 4), split_alias);
        assert_eq!(nvn.pool_share_signature(0x4000, 4), unrelated);
        assert_eq!(nvn.shared_guest_range(0x2000, 8).unwrap().start, 0x8000);
        assert_eq!(nvn.shared_guest_range(0x3000, 8).unwrap().start, 0xa040);

        // A replacement with the same span count can point elsewhere.
        let backend = nvn.gpu.as_mut().unwrap();
        backend.shared_pieces.insert(
            0x1000,
            vec![(0, 0x100, 3, 0x9000), (0x200, 0x100, 3, 0xb000)],
        );
        backend.record_pool_share(0x1000, 0x300);
        assert_ne!(nvn.pool_share_signature(0x1000, 4), previous);
        assert_eq!(nvn.shared_guest_range(0x1020, 8).unwrap().start, 0x9020);
        assert_eq!(nvn.shared_guest_range(0x1200, 8).unwrap().start, 0xb000);
    }

    #[test]
    fn texture_sample_retains_all_chunks_and_their_readability() {
        let size = 256 * 64;
        let empty = super::sample_chunks(7, 0, size, |_, _| true);
        for index in 0..256 {
            let changed = super::sample_chunks(7, 0, size, |address, bytes| {
                if address == index * 64 {
                    bytes[(index % 64) as usize] = 1;
                }
                true
            });
            assert_ne!(changed, empty);
        }
        let missing = super::sample_chunks(7, 0, size, |address, _| address != 64);
        assert_ne!(missing, empty);
        let failed = super::sample_chunks(7, 0, size, |address, bytes| {
            if address == 64 {
                bytes.fill(255);
                false
            } else {
                true
            }
        });
        assert_eq!(failed, missing);
    }

    #[test]
    fn unaligned_storage_reads_keep_bytes_next_to_unmapped_pages() {
        use crate::nvn::{Guest, GuestMemory};
        use echora_guest::{
            cpu::Cpu,
            memory::{Memory, READ, STATE_NORMAL, WRITE},
        };

        let mut memory = Memory::new(1 << 39);
        for base in [0x10_0000, 0x10_2000] {
            memory
                .map(base, 0x1000, READ | WRITE, STATE_NORMAL, "storage")
                .unwrap();
        }
        memory.write(0x10_0ffe, &[1, 2]).unwrap();
        memory.write(0x10_2000, &[3, 4]).unwrap();
        let mut cpu = Cpu::default();
        let guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut data = [0xff; 0x1004];
        super::read_storage_into(&guest, 0x10_0ffe, &mut data);
        assert_eq!(data[..2], [1, 2]);
        assert!(data[2..0x1002].iter().all(|&byte| byte == 0));
        assert_eq!(data[0x1002..], [3, 4]);
    }

    #[test]
    fn texture_samples_cover_four_pages_and_keep_gaps_distinct() {
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let base = 0x10000;
        memory
            .map(base, 0x4000, READ | WRITE, STATE_NORMAL, "texture")
            .unwrap();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let seed = super::texture_sample_seed(37, [64, 64, 1]);
        for size in [4097, 8192, 16383, 16384, 16385] {
            let snapshot = |core: &Guest| super::texture_sample(core, base, size, 37, [64, 64, 1]);
            let initial = snapshot(&core);
            let expected = if size <= 16384 {
                (seed ^ super::hash_bytes(&vec![0; size as usize]))
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            } else {
                super::sample_chunks(seed, base, size, |address, _| address + 64 <= base + 16384)
            };
            assert_eq!(initial, expected);
            let last = base + size - 1;
            if size <= 16384 {
                core.memory.write(last, &[1]).unwrap();
                assert_ne!(snapshot(&core), initial);
                core.memory.write(last, &[0]).unwrap();
            }
        }
        // A failed full read must still sample readable chunks.
        let partial =
            |core: &Guest| super::texture_sample(core, base + 8192, 16384, 37, [64, 64, 1]);
        let missing = partial(&core);
        assert_eq!(
            missing,
            super::sample_chunks(seed, 0, 16384, |offset, _| offset < 8192)
        );
        core.memory.write(base + 8192, &[1]).unwrap();
        assert_ne!(partial(&core), missing);
    }

    #[test]
    fn live_texture_samples_match_individual_reads_at_unaligned_offsets() {
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let base = 0x10000;
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x101000, READ | WRITE, STATE_NORMAL, "texture")
            .unwrap();
        let data: Vec<_> = (0..0x101000).map(|i| (i ^ (i >> 8)) as u8).collect();
        memory.write(base, &data).unwrap();
        let mut view = memory.view();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::View(&mut view),
            counter: None,
        };
        let dims = [128, 128, 1];
        let seed = super::texture_sample_seed(37, dims);
        for (start, length) in [
            (base + 1, 16385),
            (base + 63, 65536),
            (base + 3, 0x20000 - 3),
            (base + 4096, 1 << 20),
            (base + 4095, (1 << 20) + 1),
        ] {
            let expected = super::sample_chunks(seed, start, length, |address, bytes| {
                core.memory.read(address, bytes).is_ok()
            });
            assert_eq!(
                super::texture_sample(&core, start, length, 37, dims),
                expected
            );
        }
    }

    #[test]
    fn texture_scratch_discards_stale_chunks_and_resets_the_read_mask() {
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let base = 0x10000;
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x8000, READ | WRITE, STATE_NORMAL, "texture")
            .unwrap();
        memory.write(base, &[0xa5; 0x4000]).unwrap();
        let core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let dims = [64, 64, 1];
        let seed = super::texture_sample_seed(37, dims);
        let sample = |at, size| super::texture_sample(&core, at, size, 37, dims);
        let full = sample(base, 0x8000);
        for _ in 0..2 {
            // The small texture fills all the data bytes with 0xa5.
            sample(base, 0x4000);
            let partial = sample(base + 0x6000, 0x4000);
            assert_eq!(
                partial,
                super::sample_chunks(seed, 0, 0x4000, |off, _| off < 0x2000)
            );
            assert_eq!(sample(base, 0x8000), full);
        }
    }

    #[test]
    fn small_texture_samples_cover_the_storage_without_its_neighbors() {
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let base = 0x10000;
        memory
            .map(base, 1 << 12, READ | WRITE, STATE_NORMAL, "test texture")
            .unwrap();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let snapshot = |core: &Guest| super::texture_sample(core, base, 4, 37, [1, 1, 1]);
        let initial = snapshot(&core);
        core.memory.write(base + 4, &[1]).unwrap();
        assert_eq!(snapshot(&core), initial);
        core.memory.write(base + 3, &[1]).unwrap();
        assert_ne!(snapshot(&core), initial);
    }

    #[test]
    fn sampler_registration_captures_the_builder_properties() {
        let mut nvn = Nvn::default();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut memory = echora_guest::memory::Memory::new(1 << 39);
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let pool = 0x1000;
        let builder = 0x2000;
        let device = 0x3000;
        let sampler = 0x4000;
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        nvn.initialize(
            pool,
            "SamplerPool",
            BTreeMap::from([(
                "Storage".into(),
                Args {
                    x: [0, 0, 16, 0],
                    v: [0; 2],
                },
            )]),
        )
        .unwrap();
        nvn.render.state.insert(
            "SetSamplerPool",
            Command {
                name: "nvnCommandBufferSetSamplerPool",
                x: [0, pool, 0, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
        );
        let mut call = |nvn: &mut Nvn, name: &str, args: [u64; 4], v0: f32| {
            core.cpu.regs[..4].copy_from_slice(&args);
            core.cpu.vectors[0] = u128::from(v0.to_bits());
            assert!(nvn.call(name, &mut core).unwrap());
        };
        call(
            &mut nvn,
            "nvnSamplerBuilderSetDefaults",
            [builder, 0, 0, 0],
            0.0,
        );
        call(
            &mut nvn,
            "nvnSamplerBuilderSetDevice",
            [builder, device, 0, 0],
            0.0,
        );
        call(
            &mut nvn,
            "nvnSamplerPoolRegisterSamplerBuilder",
            [pool, 2, builder, 0],
            0.0,
        );
        let defaults = nvn.handle_sampler(2 << 20);
        assert_eq!(defaults.min_filter, vk::Filter::LINEAR);
        assert_eq!(defaults.mag_filter, vk::Filter::LINEAR);
        assert_eq!(
            defaults.reduction,
            vk::SamplerReductionMode::WEIGHTED_AVERAGE
        );
        assert_eq!(defaults.mipmap, vk::SamplerMipmapMode::NEAREST);
        assert!(defaults.base_level_only);
        assert_eq!(defaults.address, [vk::SamplerAddressMode::REPEAT; 3]);
        assert_eq!(defaults.lod, [0.0, 1000.0, 0.0]);
        call(
            &mut nvn,
            "nvnSamplerBuilderSetMinMagFilter",
            [builder, 0, 0, 0],
            0.0,
        );
        call(
            &mut nvn,
            "nvnSamplerBuilderSetMaxAnisotropy",
            [builder, 0, 0, 0],
            2.5,
        );
        call(
            &mut nvn,
            "nvnSamplerBuilderSetReductionFilter",
            [builder, 1, 0, 0],
            0.0,
        );
        call(
            &mut nvn,
            "nvnSamplerBuilderSetWrapMode",
            [builder, 3, 1, 7],
            0.0,
        );
        call(
            &mut nvn,
            "nvnSamplerInitialize",
            [sampler, builder, 0, 0],
            0.0,
        );
        call(
            &mut nvn,
            "nvnSamplerPoolRegisterSamplerBuilder",
            [pool, 2, builder, 0],
            0.0,
        );
        assert_eq!(nvn.handle_sampler(2 << 20).min_filter, vk::Filter::NEAREST);
        assert_eq!(nvn.handle_sampler(2 << 20).max_anisotropy, 2.5);
        assert_eq!(
            nvn.handle_sampler(2 << 20).reduction,
            vk::SamplerReductionMode::MIN
        );
        assert_eq!(
            nvn.handle_sampler(2 << 20).address,
            [
                vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
                vk::SamplerAddressMode::REPEAT,
                vk::SamplerAddressMode::CLAMP_TO_EDGE,
            ],
        );
        call(
            &mut nvn,
            "nvnSamplerBuilderSetMinMagFilter",
            [builder, 1, 1, 0],
            0.0,
        );
        call(
            &mut nvn,
            "nvnSamplerBuilderSetMaxAnisotropy",
            [builder, 0, 0, 0],
            8.0,
        );
        call(
            &mut nvn,
            "nvnSamplerBuilderSetReductionFilter",
            [builder, 2, 0, 0],
            0.0,
        );
        assert_eq!(nvn.handle_sampler(2 << 20).min_filter, vk::Filter::NEAREST);
        assert_eq!(nvn.handle_sampler(2 << 20).max_anisotropy, 2.5);
        call(
            &mut nvn,
            "nvnSamplerPoolRegisterSamplerBuilder",
            [pool, 2, builder, 0],
            0.0,
        );
        assert_eq!(nvn.handle_sampler(2 << 20).min_filter, vk::Filter::LINEAR);
        assert_eq!(nvn.handle_sampler(2 << 20).max_anisotropy, 8.0);
        assert_eq!(
            nvn.handle_sampler(2 << 20).reduction,
            vk::SamplerReductionMode::MAX
        );
        call(
            &mut nvn,
            "nvnSamplerPoolRegisterSampler",
            [pool, 3, sampler, 0],
            0.0,
        );
        assert_eq!(
            nvn.handle_sampler(3 << 20).reduction,
            vk::SamplerReductionMode::MIN
        );
        assert_eq!(nvn.handle_sampler(3 << 20).min_filter, vk::Filter::NEAREST);
        assert_eq!(nvn.handle_sampler(3 << 20).max_anisotropy, 2.5);
        call(&mut nvn, "nvnSamplerFinalize", [sampler, 0, 0, 0], 0.0);
        assert!(!nvn.holds_object(sampler));
        assert_eq!(nvn.handle_sampler(3 << 20).min_filter, vk::Filter::NEAREST);
        assert_eq!(nvn.handle_sampler(3 << 20).max_anisotropy, 2.5);
        call(
            &mut nvn,
            "nvnSamplerInitialize",
            [sampler, builder, 0, 0],
            0.0,
        );
        assert_eq!(nvn.handle_sampler(3 << 20).min_filter, vk::Filter::NEAREST);
        assert_eq!(nvn.handle_sampler(3 << 20).max_anisotropy, 2.5);
    }

    #[test]
    fn sampler_anisotropy_preserves_requests_and_normalizes_invalid_values() {
        let defaults = Nvn::sampler_from_properties(&BTreeMap::new());
        assert_eq!(defaults.max_anisotropy, 1.0);
        for (requested, expected) in [
            (4.0_f32, 4.0),
            (16.0, 16.0),
            (0.0, 1.0),
            (-2.0, 1.0),
            (f32::NAN, 1.0),
            (f32::INFINITY, 1.0),
        ] {
            let properties = BTreeMap::from([(
                "MaxAnisotropy".into(),
                Args {
                    x: [0; 4],
                    v: [u64::from(requested.to_bits()), 0],
                },
            )]);
            let sampler = Nvn::sampler_from_properties(&properties);
            assert_eq!(sampler.max_anisotropy, expected);
            assert_eq!(sampler == defaults, expected == 1.0);
        }
    }

    #[test]
    fn invalidating_a_mapped_buffer_reads_its_requested_cached_range() {
        use crate::nvn::{RegisteredBuffer, RegisteredPool, write_shared};
        use echora_guest::{
            cpu::Cpu,
            memory::{Memory, READ, STATE_NORMAL, WRITE},
        };

        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let base = 0x10_0000;
        let size = 4096;
        backend.renderer.resident_buffer(base, size).unwrap();
        backend
            .renderer
            .upload_resident(base, 16, &[0x42; 24])
            .unwrap();
        backend.resident.insert(
            base,
            super::ResidentPool {
                base,
                size,
                uncached: false,
                host_visible: false,
                reports: Default::default(),
                guest_dirty: Vec::new(),
                gpu_dirty: std::iter::once(base + 16..base + 40).collect(),
            },
        );
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        {
            let mut registry = write_shared(&nvn.registry);
            registry.pools.insert(
                1,
                RegisteredPool {
                    storage: base,
                    size,
                    gpu: 0,
                    flags: None,
                    buffers: 1,
                },
            );
            registry.buffers.insert(
                2,
                RegisteredBuffer {
                    pool: 1,
                    offset: 12,
                    size: 32,
                    state: BTreeMap::new(),
                },
            );
        }

        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, size, READ | WRITE, STATE_NORMAL, "buffer invalidate")
            .unwrap();
        let mut cpu = Cpu::default();
        cpu.regs[..3].copy_from_slice(&[2, 8, 4]);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        assert!(
            nvn.call("nvnBufferInvalidateMappedRange", &mut guest)
                .unwrap()
        );
        assert_eq!(guest.memory.read_u32(base + 16).unwrap(), 0);
        assert_eq!(guest.memory.read_u32(base + 20).unwrap(), 0x4242_4242);
        assert_eq!(guest.memory.read_u32(base + 24).unwrap(), 0);
    }

    #[test]
    fn draw_input_waits_for_overlapping_page_table_writes() {
        use echora_guest::{cpu::Cpu, memory::Memory};

        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let guest = 0x10_0000;
        backend
            .shared_pieces
            .insert(guest, vec![(0, 8, 1, 0), (8, 8, 2, 48)]);
        backend.record_pool_share(guest, 16);
        backend.renderer.resident_buffer(guest, 4096).unwrap();
        backend
            .renderer
            .upload_resident(guest, 0, &[0x42; 16])
            .unwrap();
        let serial = backend.renderer.recorded_serial();
        backend.record_page_table_write(
            serial,
            Some(
                vec![super::SharedRange {
                    file: 2,
                    start: 49,
                    end: 50,
                }]
                .into(),
            ),
        );

        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        nvn.resolve_draw_input(&mut core, guest, 9).unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() < serial);
        nvn.resolve_draw_input(&mut core, guest + 6, 5).unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() >= serial);
    }

    #[test]
    fn cpu_render_condition_waits_for_imported_gpu_writes() {
        use echora_guest::{
            cpu::Cpu,
            memory::{Memory, READ, STATE_NORMAL, WRITE},
        };

        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let base = 0x10_0000;
        let size = 4096;
        backend.shared_pieces.insert(base, vec![(0, size, 1, 0)]);
        backend.record_pool_share(base, size);
        backend.renderer.resident_buffer(base, size).unwrap();
        backend.renderer.upload_resident(base, 16, &[0; 8]).unwrap();
        let serial = backend.renderer.recorded_serial();
        backend.record_page_table_write(
            serial,
            Some(
                vec![super::SharedRange {
                    file: 1,
                    start: 16,
                    end: 24,
                }]
                .into(),
            ),
        );

        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([(
                "Storage".into(),
                Args {
                    x: [base, size, 0, 0],
                    ..Args::default()
                },
            )]),
        )
        .unwrap();
        nvn.objects.get_mut(&1).unwrap().state.insert(
            "GpuAddress".into(),
            Args {
                x: [base, 0, 0, 0],
                ..Args::default()
            },
        );
        nvn.render.render_enable = Some((0, base));

        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, size, READ | WRITE, STATE_NORMAL, "render condition")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() < serial);
        assert!(nvn.render_enabled(&mut core).unwrap());
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() >= serial);
    }

    #[test]
    fn draw_input_reads_only_overlapping_resident_bytes() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let base = 0x10_0000;
        backend.renderer.resident_buffer(base, 4096).unwrap();
        backend
            .renderer
            .upload_resident(base, 8, &[0x42; 16])
            .unwrap();
        backend.resident.insert(
            base,
            super::ResidentPool {
                base,
                size: 4096,
                uncached: true,
                host_visible: true,
                reports: Default::default(),
                guest_dirty: Vec::new(),
                gpu_dirty: std::iter::once(base + 8..base + 24).collect(),
            },
        );
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 4096, READ | WRITE, STATE_NORMAL, "resident test")
            .unwrap();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        assert!(nvn.gpu.as_ref().unwrap().pending_storage.is_empty());
        nvn.resolve_draw_input(&mut core, base, 8).unwrap();
        nvn.resolve_draw_input(&mut core, base + 12, 0).unwrap();
        assert_eq!(nvn.gpu.as_ref().unwrap().renderer.flushes, 0);
        nvn.resolve_draw_input(&mut core, base + 12, 4).unwrap();
        assert_eq!(core.memory.read_u32(base + 12).unwrap(), 0x4242_4242);
        assert_eq!(core.memory.read_u32(base + 16).unwrap(), 0);
        let backend = nvn.gpu.as_ref().unwrap();
        assert!(!backend.resident_writes_pending(&(base + 12..base + 16)));
        assert!(backend.resident_writes_pending(&(base + 16..base + 24)));
    }

    #[test]
    fn buffer_copy_reads_gpu_results_and_invalidates_the_destination() {
        use echora_guest::{
            cpu::Cpu,
            memory::{Memory, READ, STATE_NORMAL, WRITE},
        };

        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let base = 0x10_0000;
        let size = 4096;
        backend.renderer.resident_buffer(base, size).unwrap();
        let old = [11u32, 22, 33, 44, 55];
        let bytes: Vec<_> = old.into_iter().flat_map(u32::to_le_bytes).collect();
        backend.renderer.upload_resident(base, 0, &bytes).unwrap();
        backend.resident.insert(
            base,
            super::ResidentPool {
                base,
                size,
                uncached: true,
                host_visible: true,
                reports: Default::default(),
                guest_dirty: Vec::new(),
                gpu_dirty: std::iter::once(base..base + bytes.len() as u64).collect(),
            },
        );
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([(
                "Storage".into(),
                Args {
                    x: [base, size, 0, 0],
                    ..Args::default()
                },
            )]),
        )
        .unwrap();
        nvn.objects.get_mut(&1).unwrap().state.insert(
            "GpuAddress".into(),
            Args {
                x: [base, 0, 0, 0],
                ..Args::default()
            },
        );
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, size, READ | WRITE, STATE_NORMAL, "buffer copy")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };

        // The destination overlaps the source and has its own older GPU bytes.
        nvn.execute(
            &Command {
                name: "nvnCommandBufferCopyBufferToBuffer",
                x: [0, base, base + 4, 12, 0, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
            &mut core,
        )
        .unwrap();
        let backend = nvn.gpu.as_ref().unwrap();
        let pool = &backend.resident[&base];
        assert_eq!(pool.guest_dirty.as_slice(), &[base + 4..base + 16]);
        assert_eq!(pool.gpu_dirty.as_slice(), &[base + 16..base + 20]);
        nvn.resolve_draw_input(&mut core, base, 20).unwrap();
        let copied: Vec<_> = (0..5)
            .map(|word| core.memory.read_u32(base + word * 4).unwrap())
            .collect();
        assert_eq!(copied, [11, 11, 22, 33, 55]);
    }

    #[test]
    fn deferred_texture_bind_reads_the_gpu_written_handle() {
        use echora_guest::{
            cpu::Cpu,
            memory::{Memory, READ, STATE_NORMAL, WRITE},
        };

        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let base = 0x10_0000;
        let size = 4096;
        let handle = 0x1000_00ab_u64;
        backend.renderer.resident_buffer(base, size).unwrap();
        backend
            .renderer
            .upload_resident(base, 0, &[handle.to_le_bytes(); 2].concat())
            .unwrap();
        backend.resident.insert(
            base,
            super::ResidentPool {
                base,
                size,
                uncached: true,
                host_visible: true,
                reports: Default::default(),
                guest_dirty: Vec::new(),
                gpu_dirty: std::iter::once(base..base + 16).collect(),
            },
        );
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let mut memory = Memory::new(1 << 39);
        memory
            .map(
                base,
                size,
                READ | WRITE,
                STATE_NORMAL,
                "deferred texture binds",
            )
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        nvn.execute(
            &Command {
                name: "nvnCommandBufferBindTexturesDeferred",
                x: [0, 0, 1, 1, base, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            },
            &mut core,
        )
        .unwrap();

        assert_eq!(nvn.render.bound_textures.handle(0, 1), Some(&handle));
        assert_eq!(core.memory.read_u64(base + 8).unwrap(), 0);
        assert!(
            nvn.gpu
                .as_ref()
                .unwrap()
                .resident_writes_pending(&(base + 8..base + 16))
        );
    }

    #[test]
    fn failed_resident_writeback_keeps_unwritten_ranges_pending() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let base = 0x10_0000;
        let page = 4096;
        backend.renderer.resident_buffer(base, 2 * page).unwrap();
        backend
            .renderer
            .upload_resident(base, 8, &[0x42; 4])
            .unwrap();
        backend
            .renderer
            .upload_resident(base, page + 8, &[0x7b; 4])
            .unwrap();
        let first = base + 8..base + 12;
        let second = base + page + 8..base + page + 12;
        backend.resident.insert(
            base,
            super::ResidentPool {
                base,
                size: 2 * page,
                uncached: true,
                host_visible: true,
                reports: Default::default(),
                guest_dirty: Vec::new(),
                gpu_dirty: vec![first.clone(), second.clone()],
            },
        );
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let mut memory = Memory::new(1 << 39);
        memory
            .map(
                base,
                page,
                READ | WRITE,
                STATE_NORMAL,
                "writeback first page",
            )
            .unwrap();
        let mut cpu = echora_guest::cpu::Cpu::default();
        {
            let mut core = Guest {
                cpu: &mut cpu,
                memory: GuestMemory::Checked(&mut memory),
                counter: Some(0),
            };
            assert!(nvn.resolve_resident(&mut core, None).is_err());
            assert_eq!(core.memory.read_u32(first.start).unwrap(), 0x4242_4242);
        }
        assert!(nvn.gpu.as_ref().unwrap().resident_writes_pending(&second));
        memory
            .map(
                base + page,
                page,
                READ | WRITE,
                STATE_NORMAL,
                "writeback second page",
            )
            .unwrap();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        nvn.resolve_resident(&mut core, None).unwrap();
        assert_eq!(core.memory.read_u32(second.start).unwrap(), 0x7b7b_7b7b);
        let backend = nvn.gpu.as_ref().unwrap();
        assert!(!backend.resident_writes_pending(&first));
        assert!(!backend.resident_writes_pending(&second));
    }

    #[test]
    fn texture_copy_sees_an_earlier_page_table_write() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        let pool = 1;
        let texture = 2;
        let base = 0x10_0000;
        let address = 0x20_0000;
        let page = 4096;
        backend.renderer.resident_buffer(base, page).unwrap();
        backend
            .renderer
            .upload_resident(base, 0, &[0x7b; 16])
            .unwrap();
        backend.resident.insert(
            base,
            super::ResidentPool {
                base,
                size: page,
                uncached: true,
                host_visible: true,
                reports: Default::default(),
                guest_dirty: Vec::new(),
                gpu_dirty: Vec::new(),
            },
        );
        backend.record_page_table_write(backend.renderer.recorded_serial(), None);
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 2 * page, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&pool)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([address, 0, 0, 0]));
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([
                ("Storage".into(), args([pool, page, 0, 0])),
                ("Width".into(), args([2, 0, 0, 0])),
                ("Height".into(), args([2, 0, 0, 0])),
                ("Format".into(), args([37, 0, 0, 0])),
            ]),
        )
        .unwrap();
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 2 * page, READ | WRITE, STATE_NORMAL, "texture copy")
            .unwrap();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        nvn.resolve_storage(&mut core, Some(base..base + 16))
            .unwrap();
        assert_eq!(core.memory.read_u32(base).unwrap(), 0);
        nvn.execute_command(
            &Command {
                name: "nvnCommandBufferCopyBufferToTexture",
                x: [0, address, texture, 0, 0, 0, 0, 0],
                v: [0; 8],
                captured: vec![0, 0, 0, 2, 2, 1, 0, 0, 0],
                states: Default::default(),
            },
            &mut core,
        )
        .unwrap();
        assert_eq!(core.memory.read_u32(base + page).unwrap(), 0x7b7b_7b7b);
    }

    #[test]
    fn texture_copy_reads_the_rendered_mip_and_preserves_buffer_padding() {
        let Ok(Some(mut backend)) = Backend::create(None) else {
            return;
        };
        backend
            .renderer
            .set_resolution_scale(echora_gpu::renderer::Scale::new(3, 2).unwrap());
        let pool = 1;
        let texture = 2;
        let base = 0x10_0000;
        let address = 0x20_0000;
        let page = 4096;
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 8 * page, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&pool)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([address, 0, 0, 0]));
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([
                ("Storage".into(), args([pool, page, 0, 0])),
                ("Width".into(), args([8, 0, 0, 0])),
                ("Height".into(), args([8, 0, 0, 0])),
                ("Depth".into(), args([2, 0, 0, 0])),
                ("Target".into(), args([4, 0, 0, 0])),
                ("Levels".into(), args([2, 0, 0, 0])),
                ("Format".into(), args([37, 0, 0, 0])),
            ]),
        )
        .unwrap();
        let blue = [0.0f32, 0.0, 1.0, 1.0].map(f32::to_bits);
        let red = [1.0f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 8 * page, READ | WRITE, STATE_NORMAL, "texture copy")
            .unwrap();
        memory.write(base, &[0x4b; 64]).unwrap();
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        nvn.gpu_clear_color(&core, (texture, 1, 0), blue, None, 0xf, 0)
            .unwrap();
        nvn.gpu_clear_color(&core, (texture, 1, 1), red, None, 0xf, 0)
            .unwrap();
        nvn.execute_command(
            &Command {
                name: "nvnCommandBufferCopyTextureToBuffer",
                x: [0, texture, 0, 0, address, 0, 0, 0],
                v: [0; 8],
                captured: vec![1, 1, 0, 2, 2, 1, 1, 1, 1, 12, 0],
                states: Default::default(),
            },
            &mut core,
        )
        .unwrap();
        let mut output = [0; 24];
        core.memory.read(base, &mut output).unwrap();
        let red_row = [255, 0, 0, 255, 255, 0, 0, 255];
        assert_eq!(&output[..8], &red_row);
        assert_eq!(&output[8..12], &[0x4b; 4]);
        assert_eq!(&output[12..20], &red_row);
        assert_eq!(&output[20..], &[0x4b; 4]);
    }

    #[test]
    fn pool_list_is_reused_only_while_bindings_stay_current() {
        let Ok(Some(backend)) = Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let mut cpu = echora_guest::cpu::Cpu::default();
        let mut memory = echora_guest::memory::Memory::new(1 << 39);
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let handle = 19;
        nvn.render.bound_textures.insert((0, 0), [handle, 0, 0]);
        nvn.binding_memo.1.insert(
            handle,
            super::super::ResolvedBinding {
                source: TextureSource::Target(7),
                sampler: Sampler::default(),
                sample_type: super::shader::SampleType::Float,
                backing: Some(TextureBacking::linear(4096, 4096)),
                gpu_writes: 0,
                present: 0,
                texture: 7,
            },
        );

        let original = nvn.pool_entries(&mut core, 0, &[]).unwrap();
        assert_eq!(original.len(), 1);
        let backend = nvn.gpu.as_mut().unwrap();
        backend.in_place_writes.push(8192..8196);
        backend.gpu_writes += 1;
        let unchanged = nvn.pool_entries(&mut core, 0, &[]).unwrap();
        assert!(Arc::ptr_eq(&original, &unchanged));

        let dynamic = 20;
        nvn.binding_memo.1.insert(
            dynamic,
            super::super::ResolvedBinding {
                source: TextureSource::Target(8),
                sampler: Sampler::default(),
                sample_type: super::shader::SampleType::Float,
                backing: None,
                gpu_writes: 1,
                present: 0,
                texture: 8,
            },
        );
        let including_dynamic = nvn.pool_entries(&mut core, 0, &[dynamic]).unwrap();
        assert_eq!(including_dynamic.len(), 2);
        assert_eq!(including_dynamic[1].texture, dynamic as u32);
        let same = nvn.pool_entries(&mut core, 0, &[dynamic]).unwrap();
        assert!(Arc::ptr_eq(&including_dynamic, &same));
        let static_only = nvn.pool_entries(&mut core, 0, &[]).unwrap();
        assert_eq!(static_only.len(), 1);

        let backend = nvn.gpu.as_mut().unwrap();
        backend.in_place_writes.push(4096..4100);
        backend.gpu_writes += 1;
        let changed = nvn.pool_entries(&mut core, 0, &[]).unwrap();
        // There is no registered handle to rebuild this fixture's stale
        // binding. It must be resolved anew and disappear from the list.
        assert!(changed.is_empty());
    }
}

#[cfg(test)]
mod replay_input_wait_tests {
    use super::{Backend, BoundProgram, Guest, Nvn, SharedRange, vk};
    use crate::nvn::{Args, Command, GuestMemory, QueueItem, program_key};
    use echora_guest::{cpu::Cpu, memory::Memory};
    use echora_shader_abi::{ABI_VERSION, Descriptor, DescriptorKind, Stage, Translated};
    use std::{collections::BTreeMap, sync::Arc, time::Duration};

    fn uniform_fixture() -> Option<(Nvn, Arc<Translated>, u64, u64)> {
        let mut backend = Backend::create(None).ok()??;
        let guest = 0x10_0000;
        let gpu = 0x20_0000;
        backend
            .shared_pieces
            .insert(guest, vec![(0, 8, 1, 0), (8, 8, 2, 48), (16, 8, 3, 0)]);
        backend.record_pool_share(guest, 24);
        backend.renderer.resident_buffer(guest, 4096).unwrap();
        backend
            .renderer
            .upload_resident(guest, 0, &[0x42; 16])
            .unwrap();
        let serial = backend.renderer.recorded_serial();
        backend.record_page_table_write(
            serial,
            Some(
                vec![
                    SharedRange {
                        file: 2,
                        start: 49,
                        end: 50,
                    },
                    SharedRange {
                        file: 3,
                        start: 0,
                        end: 8,
                    },
                ]
                .into(),
            ),
        );
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let args = |x| Args {
            x,
            ..Default::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([guest, 0x1000, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&1)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([gpu, 0, 0, 0]));
        let stage = Arc::new(Translated {
            abi_version: ABI_VERSION,
            stage: Stage::Fragment,
            spirv: Vec::new(),
            descriptors: [24, 4, 6]
                .into_iter()
                .map(|index| Descriptor {
                    kind: DescriptorKind::UniformBuffer as u32,
                    index,
                    ..Default::default()
                })
                .collect(),
            loaded_generics: 0,
            stored_generics: 0,
            stores: [0; 8],
            frag_colors: 0,
            frag_color_components: 0,
            cbuf_used_sizes: [0; 18],
            spec_constants: Vec::new(),
            push_fields: 0,
            texture_pool_bindings: 0,
        });
        Some((nvn, stage, gpu, serial))
    }

    fn command(name: &'static str, x: [u64; 8]) -> Command {
        Command {
            name,
            x,
            v: [0; 8],
            captured: Vec::new(),
            states: Default::default(),
        }
    }

    fn bind_uniform(nvn: &mut Nvn, address: u64, size: u64) {
        nvn.render.bound_uniforms.insert(
            (1, 1),
            super::super::BindingArgs {
                x: [0, 1, 1, address, size, 0],
            },
        );
    }

    #[test]
    fn queue_reads_only_block_intersecting_file_ranges_until_their_submission_ends() {
        let mut reads = super::QueueAccesses::default();
        let span = |file, start, end| super::SharedRange { file, start, end };
        reads.record(1, 2, &[span(1, 4, 6), span(2, 0, 20)]);
        reads.record(1, 3, &[span(1, 8, 10), span(1, 8, 10)]);
        assert_eq!(reads.last_access(1, span(1, 6, 8)), None);
        assert_eq!(reads.last_access(1, span(1, 0, 5)), Some(2));
        assert_eq!(reads.last_access(1, span(1, 5, 9)), Some(3));
        assert_eq!(reads.last_access(1, span(3, 5, 9)), None);
        assert_eq!(reads.last_access(2, span(2, 0, 1)), None);
        assert!(reads.pending(2));
        assert!(!reads.pending(3));
        reads.record(2, 3, &[span(1, 10, 14), span(1, 6, 9)]);
        assert_eq!(reads.0.len(), 1);
        assert_eq!(reads.last_access(2, span(1, 6, 7)), Some(3));
        assert_eq!(reads.last_access(2, span(1, 13, 14)), Some(3));
        assert_eq!(reads.last_access(2, span(1, 14, 15)), None);
        reads.record(3, 3, &[span(1, 8, 12)]);
        assert!(reads.0.is_empty());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn shared_indices_and_indirect_inputs_protect_only_their_file_bytes() {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};
        let Some((mut nvn, _, gpu, serial)) = uniform_fixture() else {
            return;
        };
        let base = 0x10_0000;
        let alias = 0x30_0000;
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 4096, READ | WRITE, STATE_NORMAL, "shared inputs")
            .unwrap();
        let (file, offset) = memory.shared_span(base, 4096).unwrap();
        let backend = nvn.gpu.as_mut().unwrap();
        backend.shared_pieces.remove(&base);
        for guest in [base, alias] {
            backend.shared_pools.insert(guest, (4096, file, offset));
            backend.record_pool_share(guest, 4096);
        }
        backend.record_page_table_write(serial, None);
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        if nvn.shared_binding(base, 4).unwrap().is_none() {
            return;
        }
        eprintln!("checking shared index and indirect input ranges");
        let mut reads = Vec::new();
        let mesh = command(
            "nvnCommandBufferDrawMeshTasksIndirect",
            [0, gpu + 64, 0, 0, 0, 0, 0, 0],
        );
        nvn.mesh_groups(&mut guest, &mesh, &mut reads).unwrap();
        nvn.indirect_arguments(&mut guest, base + 96, 12, |span| reads.push(span))
            .unwrap()
            .unwrap();
        if super::super::debug_var_os("ECHORA_INDICES_IN_PLACE").is_none_or(|v| v != "0") {
            let (_, _, indices) = nvn.indices_in_place(base + 128, 6, 2).unwrap().unwrap();
            assert_eq!(indices, nvn.shared_guest_range(alias + 128, 6).unwrap());
            assert!(nvn.indices_in_place(base + 129, 6, 2).unwrap().is_none());
            reads.push(indices);
        }
        assert_eq!(reads[0], nvn.shared_guest_range(alias + 64, 4).unwrap());
        assert_eq!(reads[1], nvn.shared_guest_range(alias + 96, 12).unwrap());
        nvn.gpu
            .as_mut()
            .unwrap()
            .queue_reads
            .record(0, serial, &reads);
        nvn.wait_for_queue_reads("stat: test write", alias + 68..alias + 96)
            .unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() < serial);
        nvn.wait_for_queue_reads("stat: test write", alias + 107..alias + 108)
            .unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() >= serial);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn shared_clear_follows_readers_and_preserves_neighbors() {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};
        let Some((mut nvn, _, gpu, _)) = uniform_fixture() else {
            return;
        };
        let base = 0x10_0000;
        let alias = 0x30_0000;
        nvn.objects.get_mut(&1).unwrap().builder.insert(
            "Flags".into(),
            Args {
                x: [0x22, 0, 0, 0],
                ..Default::default()
            },
        );
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 4096, READ | WRITE, STATE_NORMAL, "clear")
            .unwrap();
        memory.write(base, &[0x55; 32]).unwrap();
        let (file, offset) = memory.shared_span(base, 4096).unwrap();
        let backend = nvn.gpu.as_mut().unwrap();
        backend.shared_pieces.remove(&base);
        for start in [base, alias] {
            backend.shared_pools.insert(start, (4096, file, offset));
            backend.record_pool_share(start, 4096);
        }
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        nvn.page_table(&mut guest).unwrap();
        if nvn.shared_table_range(gpu, base, 16).is_none() {
            return;
        }
        eprintln!("checking shared clear on imported guest memory");
        let sync = 0x1000;
        nvn.initialize(sync, "Sync", BTreeMap::new()).unwrap();
        nvn.signal_sync(sync, Args::default());
        nvn.gpu.as_mut().unwrap().renderer.flush().unwrap();
        let span = nvn.shared_guest_range(alias + 8, 4).unwrap();
        let backend = nvn.gpu.as_mut().unwrap();
        backend.renderer.upload_resident(base, 0, &[0; 16]).unwrap();
        let serial = backend.renderer.recorded_serial();
        backend
            .queue_reads
            .record(backend.renderer.completed_serial(), serial, &[span]);
        assert!(!nvn.try_shared_clear(gpu, base, 8, 0).unwrap());
        assert!(!nvn.try_shared_clear(gpu + 5, base + 5, 8, 0).unwrap());
        let clear = command(
            "nvnCommandBufferClearBuffer",
            [0, gpu + 4, 8, 0x12345678, 0, 0, 0, 0],
        );
        nvn.execute_command(&clear, &mut guest).unwrap();
        let backend = nvn.gpu.as_ref().unwrap();
        assert_eq!(backend.stat_value("stat: shared buffer clears"), 1);
        assert!(backend.renderer.completed_serial() < serial);
        // Even a blocking wait for the earlier fence must leave the
        // newer fill unsubmitted. A CPU read of the alias must see it.
        guest.cpu.regs[0] = sync;
        guest.cpu.regs[1] = u64::MAX;
        assert!(nvn.call("nvnSyncWait", &mut guest).unwrap());
        assert_eq!(guest.cpu.regs[0], 0);
        assert!(nvn.gpu.as_ref().unwrap().renderer.flushes < serial);
        assert!(nvn.queue_read_serial(alias + 4..alias + 8).is_some());
        nvn.resolve_storage(&mut guest, Some(alias + 12..alias + 16))
            .unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() < serial);
        nvn.resolve_storage(&mut guest, Some(alias + 4..alias + 12))
            .unwrap();
        for (i, expected) in [0x55555555, 0x12345678, 0x12345678, 0x55555555]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                guest.memory.read_u32(base + 4 * i as u64).unwrap(),
                expected
            );
        }
    }

    #[test]
    fn clear_yields_before_overwriting_a_pending_reader() {
        let Some((mut nvn, _, gpu, serial)) = uniform_fixture() else {
            return;
        };
        let span = nvn.shared_guest_range(0x10_0000 + 8, 4).unwrap();
        nvn.gpu
            .as_mut()
            .unwrap()
            .queue_reads
            .record(0, serial, &[span]);
        let clear = command("nvnCommandBufferClearBuffer", [0, gpu, 12, 0, 0, 0, 0, 0]);
        assert_replay_input_wait(nvn, clear, serial, "replay-clear-wait");
    }

    #[test]
    fn a_queued_uniform_update_waits_for_an_aliased_read_only() {
        let Some((mut nvn, _, gpu, serial)) = uniform_fixture() else {
            return;
        };
        let mut memory = Memory::new(1 << 39);
        let base = 0x10_0000;
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};
        memory
            .map(base, 4096, READ | WRITE, STATE_NORMAL, "uniform")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let backend = nvn.gpu.as_mut().unwrap();
        // Two mappings of the same file. The read spans the second half
        // of the range that a later command writes through the first.
        backend.shared_pools.insert(0x30_0000, (4096, 2, 48));
        backend.record_pool_share(0x30_0000, 4096);
        let alias = nvn.shared_guest_range(0x30_0004, 4).unwrap();
        nvn.gpu
            .as_mut()
            .unwrap()
            .queue_reads
            .record(0, serial, &[alias]);
        let mut update = command(
            "nvnCommandBufferUpdateUniformBuffer",
            [0, gpu, 64, 0, 8, 0, 0, 0],
        );
        update.captured = vec![123];
        nvn.execute_command(&update, &mut core).unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() < serial);
        update.x[3] = 8;
        nvn.execute_command(&update, &mut core).unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() >= serial);
        assert_eq!(
            nvn.gpu
                .as_ref()
                .unwrap()
                .stat_value("stat: queued read waits before uniform update"),
            1
        );
        assert_eq!(core.memory.read_u64(base + 8).unwrap(), 123);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn shared_uniform_covers_the_last_vector_only_inside_the_binding() {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};
        let Some((mut nvn, stage, gpu, serial)) = uniform_fixture() else {
            return;
        };
        let base = 0x10_0000;
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 4096, READ | WRITE, STATE_NORMAL, "uniform tail")
            .unwrap();
        let (file, offset) = memory.shared_span(base, 4096).unwrap();
        let backend = nvn.gpu.as_mut().unwrap();
        backend.shared_pieces.remove(&base);
        backend.shared_pools.insert(base, (4096, file, offset));
        backend.record_pool_share(base, 4096);
        backend.record_page_table_write(
            serial,
            Some(
                vec![SharedRange {
                    file,
                    start: offset,
                    end: offset + 20,
                }]
                .into(),
            ),
        );
        if nvn.shared_binding(base, 32).unwrap().is_none()
            || super::super::debug_var_os("ECHORA_UNIFORMS_IN_PLACE")
                .is_some_and(|mode| mode == "0")
        {
            return;
        }
        eprintln!("checking shared uniform vector coverage");
        for bound in [20, 21, 31] {
            let source = nvn
                .draw_uniform_source(&stage, 4, base..base + 20, gpu, bound)
                .unwrap();
            assert!(matches!(source, super::UniformSource::Copy(Some(at)) if at == serial));
        }
        let super::UniformSource::Shared(_, _, span) = nvn
            .draw_uniform_source(&stage, 4, base..base + 20, gpu, 32)
            .unwrap()
        else {
            panic!("expected shared vector");
        };
        assert_eq!(span, nvn.shared_guest_range(base, 32).unwrap());
        let backend = nvn.gpu.as_mut().unwrap();
        backend.queue_reads.record(0, serial, &[span]);
        assert_eq!(nvn.queue_read_serial(base + 31..base + 32), Some(serial));
        assert_eq!(nvn.queue_read_serial(base + 32..base + 33), None);
    }

    #[test]
    fn only_bound_uniform_bytes_contribute_to_the_draw_fence() {
        let Some((mut nvn, stage, gpu, serial)) = uniform_fixture() else {
            return;
        };
        let mut bind = |address, size| {
            bind_uniform(&mut nvn, address, size);
            nvn.uniform_write_serial(std::slice::from_ref(&stage))
                .unwrap()
        };
        assert_eq!(bind(gpu, 8), 0);
        assert_eq!(bind(gpu + 6, 3), 0);
        assert_eq!(bind(gpu + 6, 5), serial);
        assert_eq!(bind(gpu + 9, 0), 0);
        assert_eq!(bind(gpu + 9, 1), serial);
    }

    #[test]
    fn waiting_for_a_uniform_keeps_the_draw_at_the_queue_head() {
        let Some((mut nvn, stage, gpu_address, serial)) = uniform_fixture() else {
            return;
        };
        bind_uniform(&mut nvn, gpu_address + 9, 1);
        let key = (2, 3, nvn.fragment_output_types());
        nvn.program_memo.1.insert(
            key,
            (
                Default::default(),
                Arc::new(BoundProgram::new((2, 3), [stage].into(), [].into())),
            ),
        );
        for (bit, binding) in [(0, 2), (1, 3)] {
            nvn.render.state.insert(
                program_key(bit).into(),
                command(
                    "nvnCommandBufferBindProgram",
                    [0, binding, 0, 0, 0, 0, 0, 0],
                ),
            );
        }
        let draw = command("nvnCommandBufferDrawArrays", [0, 0, 0, 3, 0, 0, 0, 0]);
        assert_replay_input_wait(nvn, draw, serial, "replay-uniform-wait-bounded");
    }

    fn counter_fixture(flags: u64) -> Option<(Nvn, Memory, u64, u64)> {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let backend = Backend::create(None).ok()??;
        let base = 0x10_0000;
        let address = 0x20_0000;
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 16384, READ | WRITE, STATE_NORMAL, "counters")
            .unwrap();
        let args = |x| Args {
            x,
            ..Default::default()
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([
                ("Storage".into(), args([base, 16384, 0, 0])),
                ("Flags".into(), args([flags, 0, 0, 0])),
            ]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&1)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([address, 0, 0, 0]));
        Some((nvn, memory, base, address))
    }

    #[test]
    fn page_table_patch_matches_rebuild_across_overlapping_pools() {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};
        use echora_shader_abi::PAGE_SIZE;
        let Some((mut nvn, mut memory, base, address)) = counter_fixture(0x21) else {
            return;
        };
        if !nvn.gpu.as_ref().unwrap().renderer.gpu.buffer_device_address {
            return;
        }
        memory
            .map(
                base + 4 * PAGE_SIZE,
                6 * PAGE_SIZE,
                READ | WRITE,
                STATE_NORMAL,
                "aliases",
            )
            .unwrap();
        let add = |nvn: &mut Nvn, owner: u64| {
            let args = |x| Args {
                x,
                ..Default::default()
            };
            let storage = base + owner * 2 * PAGE_SIZE;
            nvn.initialize(
                owner,
                "MemoryPool",
                BTreeMap::from([
                    ("Storage".into(), args([storage, 2 * PAGE_SIZE, 0, 0])),
                    ("Flags".into(), args([0x21, 0, 0, 0])),
                ]),
            )
            .unwrap();
            let gpu = address + (owner - 2) * PAGE_SIZE;
            nvn.objects
                .get_mut(&owner)
                .unwrap()
                .state
                .insert("GpuAddress".into(), args([gpu, 0, 0, 0]));
        };
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        // Owner 2 replaces page 0 and touches 3's first page. Restoring
        // owner 3 in turn touches 4's first page.
        add(&mut nvn, 3);
        add(&mut nvn, 4);
        nvn.page_table(&mut core).unwrap();
        add(&mut nvn, 2);
        nvn.pool_epoch += 1;
        nvn.page_table(&mut core).unwrap();
        let backend = nvn.gpu.as_mut().unwrap();
        let patched = backend.renderer.page_table_entries()[..4].to_vec();
        backend.page_table = None;
        backend.page_build = None;
        nvn.page_table(&mut core).unwrap();
        let renderer = &nvn.gpu.as_ref().unwrap().renderer;
        let rebuilt = &renderer.page_table_entries()[..4];
        for owner in 2..=4 {
            assert_eq!(
                rebuilt[owner - 2],
                renderer
                    .resident_address(base + owner as u64 * 2 * PAGE_SIZE)
                    .unwrap()
            );
        }
        assert_eq!(patched, rebuilt);
    }

    #[test]
    fn page_table_publishes_private_reports_on_first_mapping_and_reuse() {
        let Some((mut nvn, mut memory, base, address)) = counter_fixture(0x21) else {
            return;
        };
        if !nvn.gpu.as_ref().unwrap().renderer.gpu.buffer_device_address {
            return;
        }
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let key = "stat: reports stored by resolve shader";
        nvn.gpu_samples_reset().unwrap();
        assert!(nvn.gpu_samples_report(&mut core, address, 42).unwrap());
        let table = nvn.page_table(&mut core).unwrap();
        let backend = nvn.gpu.as_ref().unwrap();
        assert!(backend.addressed_mirrors.contains(&base));
        assert_eq!(backend.notes_with_stats().get(key), Some(&1));
        assert!(nvn.gpu_samples_report(&mut core, address + 16, 43).unwrap());
        assert_eq!(nvn.page_table(&mut core).unwrap().address, table.address);
        let backend = nvn.gpu.as_mut().unwrap();
        assert_eq!(backend.renderer.take_stats().get(key), Some(&1));
        assert_eq!(
            backend.notes_with_stats().get("stat: page table builds"),
            Some(&1)
        );
        let renderer = &mut backend.renderer;
        let token = renderer.read_resident(base, 0, 32).unwrap();
        renderer.flush().unwrap();
        let words = [0_u64, 42, 0, 43].map(u64::to_le_bytes);
        assert_eq!(renderer.take_reads(&[token])[&token], words.as_flattened());
    }

    #[test]
    fn reports_replace_aligned_entries_and_refresh_the_dirty_index() {
        let Some((mut nvn, mut memory, base, address)) = counter_fixture(0x22) else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let pending = |nvn: &Nvn, offset| {
            let start = base + offset;
            nvn.gpu
                .as_ref()
                .unwrap()
                .resident_writes_pending(&(start..start + 16))
        };
        nvn.gpu_samples_reset().unwrap();
        assert!(nvn.gpu_samples_report(&mut core, address, 1).unwrap());
        assert!(pending(&nvn, 0));
        assert!(nvn.gpu_samples_report(&mut core, address, 2).unwrap());
        assert!(nvn.gpu_samples_report(&mut core, address + 32, 3).unwrap());
        assert!(pending(&nvn, 32));
        assert!(!pending(&nvn, 16));
        nvn.resolve_resident(&mut core, None).unwrap();
        assert_eq!(core.memory.read_u64(base + 8).unwrap(), 2);
        assert_eq!(core.memory.read_u64(base + 40).unwrap(), 3);
        // The previous resolve invalidated the combined index. Rebuild it
        // only after recording two adjacent writes and a partial overwrite.
        for (offset, stamp) in [(64, 4), (80, 5), (72, 6)] {
            assert!(
                nvn.gpu_samples_report(&mut core, address + offset, stamp)
                    .unwrap()
            );
        }
        assert!(!pending(&nvn, 0));
        assert!(!pending(&nvn, 32));
        assert!(pending(&nvn, 64));
        assert!(pending(&nvn, 80));
        let pool = &nvn.gpu.as_ref().unwrap().resident[&base];
        assert!(!pool.reports.contains_key(&(base + 64)));
        assert!(!pool.reports.contains_key(&(base + 80)));
        nvn.resolve_resident(&mut core, None).unwrap();
        assert_eq!(core.memory.read_u64(base + 80).unwrap(), 6);
        assert_eq!(core.memory.read_u64(base + 88).unwrap(), 5);
    }

    #[test]
    #[ignore = "manual sample report recording benchmark"]
    fn sample_report_cost() {
        let (mut nvn, memory, base, address) = counter_fixture(0x22).unwrap();
        let mut cpu = Cpu::default();
        let mut view = memory.view();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::View(&mut view),
            counter: None,
        };
        for stride in [1u64, 47, 511] {
            let mut times = Vec::new();
            for pass in 0..41 {
                let started = std::time::Instant::now();
                for i in 0..512 {
                    nvn.gpu_samples_reset().unwrap();
                    let offset = ((i * stride) % 512) * 32;
                    assert!(
                        nvn.gpu_samples_report(&mut core, address + offset, 1000 * pass + i)
                            .unwrap()
                    );
                }
                times.push(started.elapsed().as_nanos() / 512);
                assert!(
                    nvn.gpu
                        .as_ref()
                        .unwrap()
                        .resident_writes_pending(&(base..base + 16))
                );
                nvn.resolve_resident(&mut core, None).unwrap();
                for i in 0..512 {
                    let offset = ((i * stride) % 512) * 32;
                    assert_eq!(
                        core.memory.read_u64(base + offset + 8).unwrap(),
                        1000 * pass + i
                    );
                }
            }
            times.sort_unstable();
            eprintln!("stride {stride}: {} ns per reset and report", times[20]);
        }
    }

    #[test]
    fn overwritten_reports_leave_other_guest_bytes_pending_only_on_visible_pools() {
        for flags in [0x21, 0x22, 0x24] {
            let Some((mut nvn, mut memory, base, _)) = counter_fixture(flags) else {
                return;
            };
            let mut cpu = Cpu::default();
            let mut core = Guest {
                cpu: &mut cpu,
                memory: GuestMemory::Checked(&mut memory),
                counter: None,
            };
            for offset in [16, 32, 0] {
                nvn.resident_pool_binding_for(&mut core, base + offset, 16, true)
                    .unwrap()
                    .unwrap();
            }
            let pool = &nvn.gpu.as_ref().unwrap().resident[&base];
            if flags == 0x21 {
                assert!(pool.guest_dirty.is_empty());
            } else {
                assert_eq!(
                    pool.guest_dirty.as_slice(),
                    std::slice::from_ref(&(base + 48..base + 16384))
                );
            }
        }
    }

    #[test]
    fn intact_reports_write_back_both_words_and_partial_reads_use_the_mirror() {
        let Some((mut nvn, mut memory, base, address)) = counter_fixture(0x22) else {
            return;
        };
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let timestamp = 0x9988_7766_5544_3322;
        let transferred = |nvn: &Nvn| {
            nvn.gpu
                .as_ref()
                .unwrap()
                .stat_value("stat: resident readback batches")
        };
        let recovered = |nvn: &Nvn| {
            nvn.gpu
                .as_ref()
                .unwrap()
                .stat_value("stat: resident ranges from completed sample reports")
        };
        core.memory.write(base, &[0xba; 64]).unwrap();
        for offset in [0, 32] {
            nvn.gpu_samples_reset().unwrap();
            assert!(
                nvn.gpu_samples_report(&mut core, address + offset, timestamp + offset)
                    .unwrap()
            );
        }
        nvn.resolve_resident(&mut core, None).unwrap();
        assert_eq!(recovered(&nvn), 2);
        assert_eq!(transferred(&nvn), 0);
        for offset in [0, 32] {
            assert_eq!(core.memory.read_u64(base + offset).unwrap(), 0);
            assert_eq!(
                core.memory.read_u64(base + offset + 8).unwrap(),
                timestamp + offset
            );
            assert_eq!(
                core.memory.read_u64(base + offset + 16).unwrap(),
                0xbaba_baba_baba_baba
            );
        }
        nvn.gpu_samples_reset().unwrap();
        assert!(nvn.gpu_samples_report(&mut core, address, 54).unwrap());
        nvn.resolve_resident(&mut core, Some(base..base + 8))
            .unwrap();
        assert_eq!(core.memory.read_u64(base + 8).unwrap(), timestamp);
        assert_eq!(transferred(&nvn), 1);
        nvn.resolve_resident(&mut core, None).unwrap();
        assert_eq!(core.memory.read_u64(base + 8).unwrap(), 54);
        assert_eq!(transferred(&nvn), 2);
        assert_eq!(recovered(&nvn), 2);

        // A CPU flush between the report and the wait must keep its
        // bytes. A second, intact report in the same pool still arrives.
        for offset in [0, 32] {
            nvn.gpu_samples_reset().unwrap();
            assert!(
                nvn.gpu_samples_report(&mut core, address + offset, 100 + offset)
                    .unwrap()
            );
        }
        core.memory.write_u32(base + 4, 0x12345678).unwrap();
        nvn.gpu_invalidate(base + 4..base + 8, None);
        nvn.resolve_resident(&mut core, None).unwrap();
        assert_eq!(core.memory.read_u64(base).unwrap(), 0x12345678_00000000);
        assert_eq!(core.memory.read_u64(base + 8).unwrap(), 100);
        assert_eq!(core.memory.read_u64(base + 40).unwrap(), 132);
        assert!(transferred(&nvn) > 2);
        assert_eq!(recovered(&nvn), 2);
    }

    #[test]
    fn a_completed_condition_only_culls_draws_while_the_report_is_intact() {
        let Some((mut nvn, mut memory, base, address)) = counter_fixture(0x24) else {
            return;
        };
        let backend = nvn.gpu.as_ref().unwrap();
        if !backend.renderer.supports_conditions() || !backend.renderer.gpu.buffer_device_address {
            return;
        }
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let condition = |mode| {
            command(
                "nvnCommandBufferSetRenderEnableConditional",
                [0, mode, address, 0, 0, 0, 0, 0],
            )
        };
        let write = |nvn: &mut Nvn, core: &mut Guest, offset: u64| {
            nvn.gpu_samples_reset().unwrap();
            assert!(nvn.gpu_samples_report(core, address + offset, 7).unwrap());
        };
        let retire = |nvn: &mut Nvn| {
            let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
            renderer.flush().unwrap();
            for _ in 0..8 {
                renderer.samples_reset().unwrap();
                renderer.flush().unwrap();
            }
        };

        write(&mut nvn, &mut core, 0);
        nvn.execute_command(&condition(1), &mut core).unwrap();
        assert!(nvn.render.gpu_render_condition);
        assert!(!nvn.rejected_sample());
        retire(&mut nvn);
        nvn.execute_command(&condition(0), &mut core).unwrap();
        assert!(!nvn.rejected_sample());
        nvn.execute_command(&condition(1), &mut core).unwrap();
        assert!(nvn.rejected_sample());
        // A rejected draw doesn't need a valid bound program.
        let draw = command("nvnCommandBufferDrawArrays", [0, 0, 0, 3, 0, 0, 0, 0]);
        assert!(
            nvn.defer_replay_input_reads(&core, &draw)
                .unwrap()
                .is_none()
        );
        nvn.execute_command(&draw, &mut core).unwrap();
        assert_eq!(nvn.skipped_work.get("occlusion condition failed"), Some(&1));
        nvn.gpu_invalidate(base + 16..base + 8192, None);
        assert!(nvn.rejected_sample());
        nvn.gpu_clear_condition();
        assert!(!nvn.rejected_sample());
        nvn.restore_render_condition(&mut core).unwrap();
        assert!(nvn.rejected_sample());
        nvn.gpu_invalidate(base + 3..base + 4, None);
        assert!(!nvn.rejected_sample());
        nvn.restore_render_condition(&mut core).unwrap();
        assert!(!nvn.rejected_sample());

        write(&mut nvn, &mut core, 0);
        retire(&mut nvn);
        nvn.restore_render_condition(&mut core).unwrap();
        assert!(nvn.rejected_sample());
        write(&mut nvn, &mut core, 0);
        assert!(!nvn.rejected_sample());
        retire(&mut nvn);
        nvn.restore_render_condition(&mut core).unwrap();
        assert!(nvn.rejected_sample());
        write(&mut nvn, &mut core, 4);
        assert!(!nvn.rejected_sample());
        nvn.gpu_clear_condition();
        write(&mut nvn, &mut core, 0);
        retire(&mut nvn);
        nvn.restore_render_condition(&mut core).unwrap();
        assert!(nvn.rejected_sample());
        nvn.gpu_forget_pool(base, true);
        assert!(!nvn.rejected_sample());
        nvn.gpu_clear_condition();
        nvn.gpu.as_mut().unwrap().renderer.flush().unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn pending_word_and_resident_sample_report_are_compared_once_on_the_gpu() {
        use echora_guest::memory::{READ, STATE_NORMAL, WRITE};

        let base = 0x10_0000;
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 4096, READ | WRITE, STATE_NORMAL, "counter")
            .unwrap();
        let (file, offset) = memory.shared_span(base, 4096).unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let Some((mut nvn, _, address, serial)) = uniform_fixture() else {
            return;
        };
        let backend = nvn.gpu.as_mut().unwrap();
        if !backend.renderer.supports_conditions()
            || !backend.renderer.gpu.buffer_device_address
            || !Nvn::gpu_word_conditions()
        {
            return;
        }
        backend.shared_pieces.remove(&base);
        backend.shared_pools.insert(base, (4096, file, offset));
        backend.record_pool_share(base, 4096);
        backend.record_page_table_write(serial, None);
        if nvn.shared_binding(base + 16, 8).unwrap().is_none() {
            return;
        }

        nvn.gpu_samples_reset().unwrap();
        assert!(nvn.gpu_samples_report(&mut core, address, 3).unwrap());
        // Even an otherwise eligible pair must wait for storage copy-back.
        nvn.gpu
            .as_mut()
            .unwrap()
            .in_place_writes
            .push(base + 20..base + 24);
        assert!(
            nvn.pending_sample_comparison(address, base + 16, serial)
                .unwrap()
                .is_none()
        );
        nvn.gpu.as_mut().unwrap().in_place_writes.clear();

        let condition = command(
            "nvnCommandBufferSetRenderEnableConditional",
            [0, 1, address, 0, 0, 0, 0, 0],
        );
        assert!(
            nvn.defer_replay_input_reads(&core, &condition)
                .unwrap()
                .is_none()
        );
        nvn.execute_command(&condition, &mut core).unwrap();
        assert!(nvn.render.gpu_render_condition);
        let made = nvn.render.word_condition.unwrap().made;
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() < serial);
        nvn.gpu_clear_condition();
        nvn.restore_render_condition(&mut core).unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        assert_eq!(renderer.word_conditions_made(), made + 1);
        let read_serial = renderer.recorded_serial();
        // The outcome has been recorded but the comparison need not have
        // run yet. The output word is separate from both operands.
        let mut update = command(
            "nvnCommandBufferUpdateUniformBuffer",
            [0, address, 64, 24, 8, 0, 0, 0],
        );
        update.captured = vec![1];
        nvn.execute_command(&update, &mut core).unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() < read_serial);
        update.x[3] = 16;
        nvn.execute_command(&update, &mut core).unwrap();
        assert!(nvn.gpu.as_ref().unwrap().renderer.completed_serial() >= read_serial);
        assert_eq!(core.memory.read_u64(base + 16).unwrap(), 1);
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        renderer.flush().unwrap();
    }

    #[test]
    fn waiting_for_a_condition_counter_keeps_the_command_at_the_queue_head() {
        let Some((mut nvn, _, gpu_address, serial)) = uniform_fixture() else {
            return;
        };
        let backend = nvn.gpu.as_mut().unwrap();
        if !backend.renderer.supports_conditions() {
            return;
        }
        // The first operand is a GPU query. The condition setup checks the
        // second operand on the CPU before using the GPU predicate.
        backend.samples_reports.insert(gpu_address);
        backend.record_page_table_write(serial, None);
        let condition = command(
            "nvnCommandBufferSetRenderEnableConditional",
            [0, 1, gpu_address, 0, 0, 0, 0, 0],
        );
        assert_replay_input_wait(nvn, condition, serial, "replay-counter-wait-unbounded");
    }

    #[allow(unsafe_code)]
    fn assert_replay_input_wait(mut nvn: Nvn, command: Command, serial: u64, timeline_kind: &str) {
        if !Nvn::replay_thread()
            || !nvn
                .gpu
                .as_ref()
                .unwrap()
                .renderer
                .supports_submission_wait()
        {
            return;
        }
        nvn.pending
            .entry(5)
            .or_default()
            .push_back(QueueItem::List {
                commands: Arc::new(vec![command.clone()]),
                next: 0,
                descriptor_epoch: 0,
                submission: 0,
            });
        nvn.replay_budget = Some(crate::nvn::ReplayBudget::new(1, true));
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };

        let gpu = nvn.gpu.as_ref().unwrap().renderer.gpu.clone();
        let mut gate_type =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let gate = unsafe {
            gpu.device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut gate_type),
                None,
            )
        }
        .unwrap();
        let gates = [gate];
        let values = [1];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
        let block = vk::SubmitInfo::default()
            .wait_semaphores(&gates)
            .wait_dst_stage_mask(&stages)
            .push_next(&mut values);
        // Only this test has access to this device, and its submit thread
        // has no queued work until run_queue_work hands it the upload.
        unsafe {
            gpu.device
                .queue_submit(gpu.queue, &[block], vk::Fence::null())
        }
        .unwrap();
        let release = || {
            let signal = vk::SemaphoreSignalInfo::default().semaphore(gate).value(1);
            unsafe { gpu.device.signal_semaphore(&signal) }.unwrap();
        };
        // A regression may block replay in the command instead of yielding.
        // Release the Vulkan queue in that case so the test can fail.
        let (deferred, early, released_by_timer) = std::thread::scope(|scope| {
            let (done, watchdog) = std::sync::mpsc::channel();
            let timer = scope.spawn(move || {
                if watchdog.recv_timeout(Duration::from_secs(3)).is_err() {
                    release();
                    true
                } else {
                    false
                }
            });
            let deferred = nvn.run_queue_work(5, &mut core, false);
            let early = nvn
                .replay_waiting_on_inputs()
                .map(|wait| wait.submission.wait(Duration::ZERO));
            let _ = done.send(());
            (deferred, early, timer.join().unwrap())
        });
        if !released_by_timer {
            release();
        }
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        renderer.wait_for(serial).unwrap();
        unsafe { gpu.device.destroy_semaphore(gate, None) };

        assert!(!released_by_timer, "replay blocked on the Vulkan queue");
        assert!(!deferred.unwrap());
        assert!(nvn.replay_paused());
        assert!(matches!(
            nvn.pending[&5].front(),
            Some(QueueItem::List { next: 0, .. })
        ));
        assert!(!early.unwrap().unwrap());
        let wait = nvn.replay_waiting_on_inputs().unwrap();
        assert_eq!(wait.timeline_kind, timeline_kind);
        assert!(wait.submission.wait(Duration::ZERO).unwrap());
        assert!(
            nvn.defer_replay_input_reads(&core, &command)
                .unwrap()
                .is_none()
        );
    }
}

/// Presents a retired render target stays unused before it is compressed
/// and archived (a scene's targets come back within a few frames).
const ARCHIVE_AFTER_PRESENTS: u64 = 24;
/// Archives queued per submission, largest first, so one submission does
/// not hand the compressing thread a whole scene's targets at once.
const ARCHIVES_PER_SUBMIT: usize = 6;

#[cfg(test)]
mod vertex_trace_report_tests {
    use super::{PixelWatchHistory, PixelWatchSelection, PixelWatchTarget, VertexTraceReport};

    #[test]
    fn base_filter_only_disables_the_vertex_trace_address() {
        use echora_shader_abi::{SpecConstant, SpecMeaning::*};
        let meanings = [
            VertexFormat(2),
            LoopTraceLow,
            FragmentTracePixel,
            VertexTraceHigh,
            LoopTraceHigh,
            VertexTraceLow,
        ];
        let constants = meanings
            .into_iter()
            .enumerate()
            .map(|(i, meaning)| SpecConstant {
                id: i as u32,
                meaning,
            })
            .collect::<Vec<_>>();
        let values = [
            (1, 100),
            (0, 516),
            (5, 91),
            (2, 0x03560578),
            (4, 12),
            (3, 3),
        ];
        assert_eq!(
            super::without_vertex_trace_addresses(&constants, &values),
            [(1, 100), (0, 516), (5, 0), (2, 0x03560578), (4, 12), (3, 0)]
        );
    }

    #[test]
    fn pixel_watch_distinguishes_texture_keys_and_storage_addresses() {
        let targets: Vec<_> = "12+@ab"
            .split('+')
            .map(|s| PixelWatchTarget::parse(s).unwrap())
            .collect();
        assert!(targets[0].matches(0x12, None));
        assert!(!targets[0].matches(0xab, Some(0x12)));
        assert!(targets[1].matches(0x34, Some(0xab)));
        assert!(targets[1].matches(0x56, Some(0xab)));
        assert!(!targets[1].matches(0xab, None));
        assert!(PixelWatchTarget::parse("@").is_none());
    }

    #[test]
    fn pixel_watch_selects_coordinates_and_scheduled_presents() {
        let range = "59:121:12+@ab:7,8+21,4+7,8";
        for present in [58, 59, 61, 119, 121] {
            assert!(PixelWatchSelection::at(range, present).is_none());
        }
        for present in [60, 120] {
            let selected = PixelWatchSelection::at(range, present).unwrap();
            assert_eq!(selected.pixels, [(7, 8), (21, 4)]);
            assert!(selected.targets[0].matches(0x12, None));
            assert!(selected.targets[1].matches(0x42, Some(0xab)));
        }
        let single = PixelWatchSelection::at("61:62:12:9,2", 61).unwrap();
        assert_eq!(single.pixels, [(9, 2)]);
        for invalid in [
            "61:60:12:9,2",
            "61:61:12:9,2",
            "61:62:@:9,2",
            "61:62:12:9,2+",
            "61:62:12:9,2,3",
            "61:62:12:9,2+4",
            "61:62:12:-1,0",
        ] {
            assert!(PixelWatchSelection::at(invalid, 61).is_none());
        }
    }

    #[test]
    fn pixel_watch_reports_only_points_that_change_on_each_plane() {
        let mut history = PixelWatchHistory::default();
        let points = [(1, 2), (3, 4)];
        let mut reported = |plane, samples: [[f32; 4]; 2]| {
            points
                .into_iter()
                .zip(samples)
                .filter(|&(point, value)| history.changed(plane, point, value))
                .map(|(point, _)| point)
                .collect::<Vec<_>>()
        };
        let a = [0.25; 4];
        let b = [0.75; 4];
        let plane = (1, 0, 0);
        assert_eq!(reported(plane, [a, b]), points);
        assert!(reported(plane, [a, b]).is_empty());
        assert_eq!(reported(plane, [b, b]), [points[0]]);
        assert_eq!(reported(plane, [b, a]), [points[1]]);
        for other in [(2, 0, 0), (1, 1, 0), (1, 0, 1)] {
            assert_eq!(reported(other, [b, a]), points);
        }
        assert!(reported(plane, [b, a]).is_empty());
    }

    #[test]
    fn reports_texture_execution_changes_since_each_observation() {
        let mut report = VertexTraceReport {
            buffer: 0,
            reported: 13_000,
            texture_counts: Vec::new(),
        };
        let previous = report.begin_report(13_600, 2);
        assert_eq!(previous, None);
        assert_eq!(
            report.sample_interval(0, 0, 446, previous),
            " [first observation]"
        );
        report.sample_interval(0, 1, 256, previous);
        report.sample_interval(1, 0, u32::MAX, previous);

        let previous = report.begin_report(13_660, 2);
        assert_eq!(
            report.sample_interval(0, 0, 446, previous),
            " [count unchanged since report at present 13600]"
        );
        assert_eq!(
            report.sample_interval(0, 1, 261, previous),
            " [+5 since report at present 13600]"
        );
        assert_eq!(
            report.sample_interval(1, 0, 1, previous),
            " [+2 since report at present 13600]"
        );
        let previous = report.begin_report(13_720, 2);
        assert_eq!(
            report.sample_interval(0, 1, 261, previous),
            " [count unchanged since report at present 13660]"
        );
    }
}

#[cfg(test)]
mod translation_key_tests {
    use super::{FragmentVariantKey, HashMap, JumpKey, TranslationKey, shader};
    use echora_shader_abi::{ABI_VERSION, Stage, Translated};
    use std::sync::Arc;

    #[test]
    fn borrowed_lookups_find_the_stored_translation() {
        let stage = Arc::new(Translated {
            abi_version: ABI_VERSION,
            stage: Stage::Fragment,
            spirv: vec![7],
            descriptors: Vec::new(),
            loaded_generics: 0,
            stored_generics: 0,
            stores: [0; 8],
            frag_colors: 0,
            frag_color_components: 0,
            cbuf_used_sizes: [0; 18],
            spec_constants: Vec::new(),
            push_fields: 0,
            texture_pool_bindings: 0,
        });
        let texture = |view| shader::SampledTexture {
            bank: 1,
            offset: 8,
            view,
            sample_type: shader::SampleType::Unsigned,
        };
        let head = |key| {
            (
                key,
                [0; 3],
                None,
                [0; 32],
                [0; super::MAX_COLOR_TARGETS],
                [0; 5],
                None,
                false,
                JumpKey(None),
            )
        };
        let sampled = [texture(2), texture(3)];
        let mut translations: HashMap<TranslationKey, Result<Arc<Translated>, String>> =
            HashMap::default();
        translations.insert(
            TranslationKey::new(head(5), &sampled, &[]),
            Ok(stage.clone()),
        );

        let parts = (head(5), &sampled[..], &[][..]);
        let found = translations.get(TranslationKey::view(&parts));
        assert!(matches!(found, Some(Ok(found)) if Arc::ptr_eq(found, &stage)));
        for parts in [
            (head(6), &sampled[..], &[][..]),
            (head(5), &sampled[..1], &[][..]),
            (head(5), &[texture(3), texture(2)][..], &[][..]),
        ] {
            assert!(translations.get(TranslationKey::view(&parts)).is_none());
        }

        let mut variants = HashMap::default();
        variants.insert(FragmentVariantKey::new(9, &sampled, &[]), 1);
        let parts = (9, &sampled[..], &[][..]);
        assert_eq!(variants.get(FragmentVariantKey::view(&parts)), Some(&1));
        let parts = (10, &sampled[..], &[][..]);
        assert_eq!(variants.get(FragmentVariantKey::view(&parts)), None);
    }
}
