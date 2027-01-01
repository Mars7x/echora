//! Executes NVN work on the host GPU.
//!
//! Guest render targets are Vulkan images keyed by the guest texture's
//! address. Work is recorded into one command buffer and submitted when the
//! NVN layer needs the results (a present, a readback, a fence), then waited
//! for: simple and ordered, not fast.

mod fault_map;

use std::collections::HashMap;

use crate::fast_map::{FastMap, FastSet};

use ash::vk;
use smallvec::SmallVec;

use crate::compute::StorageImage;
use crate::draw::ImageShape;
use crate::vulkan::Gpu;

// Alternate upload images for bindings with a different image dimension.
const ROW_UPLOAD_BIT: u64 = 1 << 63;
const FLAT_VOLUME_UPLOAD_BIT: u64 = 1 << 62;
const VOLUME_ARRAY_UPLOAD_BIT: u64 = 1 << 61;

pub struct Target {
    pub image: vk::Image,
    pub view: vk::ImageView,
    /// The view shaders sample: `view`, or for depth-stencil formats a
    /// depth-only view (a sampled view may name one aspect only).
    pub sampled_view: vk::ImageView,
    /// Dimensionality and mip levels the image was created with.
    pub shape: crate::draw::ImageShape,
    pub levels: u32,
    memory: vk::DeviceMemory,
    allocation_bytes: vk::DeviceSize,
    pub format: vk::Format,
    /// Uses supported by views with this image's own format.
    view_usage: vk::ImageUsageFlags,
    /// The guest's extent; the image is `scale` times as wide and high.
    pub width: u32,
    pub height: u32,
    /// Resolution scale (none, or the renderer's scale for render targets).
    pub scale: Scale,
    /// Layout the image is in after the commands recorded so far.
    layout: vk::ImageLayout,
}

/// Image description available even when the texels are in a host archive.
#[derive(Clone, Copy)]
pub struct TargetInfo {
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub shape: ImageShape,
    pub levels: u32,
    pub scale: Scale,
    /// The image has been initialized or used by recorded GPU work.
    pub initialized: bool,
}

impl From<&Target> for TargetInfo {
    fn from(target: &Target) -> Self {
        Self {
            width: target.width,
            height: target.height,
            format: target.format,
            shape: target.shape,
            levels: target.levels,
            scale: target.scale,
            initialized: target.layout != vk::ImageLayout::UNDEFINED,
        }
    }
}

struct ArchivedTarget {
    info: TargetInfo,
    decoded_bytes: usize,
    hash: u64,
    compressed: std::sync::Arc<Box<[u8]>>,
}

struct PendingArchive {
    read: Option<u64>,
    bytes: u64,
    image: Option<vk::Image>,
}

struct ArchiveCompressor {
    jobs: std::sync::mpsc::Sender<(u64, Vec<u8>)>,
    results: std::sync::mpsc::Receiver<(u64, Option<Vec<u8>>)>,
    thread: std::thread::JoinHandle<()>,
}

impl ArchiveCompressor {
    fn start(setup: impl FnOnce() + Send + 'static) -> Option<Self> {
        let (jobs, pending) = std::sync::mpsc::channel::<(u64, Vec<u8>)>();
        let (finished, results) = std::sync::mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("echora-target-archive".into())
            .spawn(move || {
                setup();
                let mut compressor = zstd::bulk::Compressor::new(1).ok();
                for (key, raw) in pending {
                    let compressed = compressor.as_mut().and_then(|c| c.compress(&raw).ok());
                    if finished.send((key, compressed)).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            jobs,
            results,
            thread,
        })
    }

    fn stop(self) {
        drop(self.results);
        drop(self.jobs);
        let _ = self.thread.join();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArchiveRequest {
    Queued,
    Ineligible,
    Deferred,
}

impl Target {
    /// The image's extent at mip `level`.
    pub fn extent(&self, level: u32) -> (u32, u32) {
        (
            (self.scale.apply(self.width) >> level).max(1),
            (self.scale.apply(self.height) >> level).max(1),
        )
    }

    /// `rect` (x, y, width, height in guest texels) in image texels.
    fn scaled(&self, rect: [i32; 4]) -> [i32; 4] {
        self.scale.rect(rect)
    }
}

/// A resolution scale, numerator over denominator in lowest terms: image
/// texels per guest texel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scale {
    numerator: u32,
    denominator: u32,
}

impl Scale {
    pub const ONE: Self = Self {
        numerator: 1,
        denominator: 1,
    };

    /// `numerator / denominator`, reduced; None outside 1/2 to 4.
    pub fn new(numerator: u32, denominator: u32) -> Option<Self> {
        let n = u64::from(numerator);
        let d = u64::from(denominator);
        if d == 0 || n * 2 < d || n > d * 4 {
            return None;
        }
        let (mut a, mut b) = (numerator, denominator);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Some(Self {
            numerator: numerator / a,
            denominator: denominator / a,
        })
    }

    /// The scale chosen by ECHORA_RESOLUTION=WIDTHxHEIGHT (its height over
    /// the console's 1080 rows: 2560x1440 is 4/3) or ECHORA_RESOLUTION_SCALE
    /// (an integer, or N/D); none by default or when out of range.
    pub fn from_env() -> Self {
        Self::env_override().unwrap_or(Self::ONE)
    }

    /// The scale the environment asks for, if it asks.
    pub fn env_override() -> Option<Self> {
        let resolution = std::env::var("ECHORA_RESOLUTION").ok().and_then(|value| {
            let (_, height) = value.trim().split_once(['x', 'X'])?;
            Self::new(height.trim().parse().ok()?, 1080)
        });
        let factor = || {
            let value = std::env::var("ECHORA_RESOLUTION_SCALE").ok()?;
            let value = value.trim().trim_end_matches('x');
            match value.split_once('/') {
                Some((numerator, denominator)) => {
                    Self::new(numerator.parse().ok()?, denominator.parse().ok()?)
                }
                None => Self::new(value.parse().ok()?, 1),
            }
        };
        resolution.or_else(factor)
    }

    // A smaller Vulkan image can have fewer mip levels than its guest
    // target. Keep the guest dimensions if even one level would be lost.
    fn fits_mips(self, width: u32, height: u32, levels: u32) -> bool {
        levels <= u32::BITS - self.apply(width.max(height)).leading_zeros()
    }

    pub fn is_one(self) -> bool {
        self == Self::ONE
    }

    /// (numerator, denominator), as the shader translator takes them.
    pub fn terms(self) -> (u32, u32) {
        (self.numerator, self.denominator)
    }

    pub fn factor(self) -> f32 {
        self.numerator as f32 / self.denominator as f32
    }

    /// A guest extent in image texels.
    pub fn apply(self, value: u32) -> u32 {
        let scaled = u64::from(value) * u64::from(self.numerator) / u64::from(self.denominator);
        (scaled.min(u64::from(u32::MAX)) as u32).max(u32::from(value > 0))
    }

    /// A guest coordinate in image texels (rounded down, as the shaders'
    /// rescaled texel fetches are).
    fn coordinate(self, value: i32) -> i32 {
        (i64::from(value) * i64::from(self.numerator))
            .div_euclid(i64::from(self.denominator))
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }

    /// A rect (x, y, width, height) in image texels: its edges scaled, so
    /// neighbouring rects still meet.
    pub fn rect(self, [x, y, width, height]: [i32; 4]) -> [i32; 4] {
        let (left, top) = (self.coordinate(x), self.coordinate(y));
        let right = self.coordinate(x.saturating_add(width));
        let bottom = self.coordinate(y.saturating_add(height));
        [
            left,
            top,
            right.saturating_sub(left),
            bottom.saturating_sub(top),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TargetDescription {
    width: u32,
    height: u32,
    shape: ImageShape,
    format: vk::Format,
    levels: u32,
}

/// Whether a target of `description` at `key` can be scaled at all (the
/// rest of `Renderer::scale_for` aside).
fn could_scale(key: u64, description: TargetDescription) -> bool {
    matches!(description.shape, ImageShape::D2 { .. })
        && bc_block_bytes(description.format).is_none()
        && description.width * description.height > 64
        && key < STAGING_KEYS
}

impl From<&Target> for TargetDescription {
    fn from(target: &Target) -> Self {
        Self {
            width: target.width,
            height: target.height,
            shape: target.shape,
            format: target.format,
            levels: target.levels,
        }
    }
}

/// Allocations at least this large are logged with their caller.
const LARGE_ALLOCATION: u64 = 512 << 20;

/// ECHORA_ALLOC_LOG: running totals of device allocations by caller.
fn log_allocation(caller: &'static std::panic::Location<'static>, size: u64) {
    use std::collections::HashMap;
    use std::sync::Mutex;
    static TOTALS: Mutex<(u64, Option<HashMap<String, (u64, u64)>>)> = Mutex::new((0, None));
    let mut guard = TOTALS.lock().unwrap_or_else(|poison| poison.into_inner());
    let (sum, totals) = &mut *guard;
    let totals = totals.get_or_insert_with(HashMap::new);
    let entry = totals.entry(caller.to_string()).or_default();
    entry.0 += 1;
    entry.1 += size;
    let before = *sum >> 30;
    *sum += size;
    if *sum >> 30 > before {
        let mut ranked: Vec<_> = totals.iter().collect();
        ranked.sort_by_key(|(_, (_, bytes))| std::cmp::Reverse(*bytes));
        let top: Vec<String> = ranked
            .iter()
            .take(6)
            .map(|(site, (count, bytes))| format!("{site} {} MiB/{count}", bytes >> 20))
            .collect();
        eprintln!("gpu alloc: {} MiB total; {}", *sum >> 20, top.join(", "));
    }
}
/// The largest span `import_file` shares: udmabuf's default size limit.
const MAX_SHARED_SPAN: u64 = 64 << 20;
#[cfg(target_os = "linux")]
const SPAN_PACK_INTERVAL: u64 = 2048;
#[cfg(target_os = "linux")]
const SPAN_PACK_MIN_IMPORTS: usize = 128;
#[cfg(target_os = "linux")]
const SPAN_PACK_MAX_BYTES: u64 = 512 << 20;
/// Select the most stable imports that fit the packing byte budget. The
/// flags are returned in file offset order for the packer's range lookups.
#[cfg(target_os = "linux")]
fn select_stable_spans(sizes: impl ExactSizeIterator<Item = Option<u64>>) -> Vec<bool> {
    let mut selected = vec![false; sizes.len()];
    let mut candidates: Vec<_> = sizes
        .enumerate()
        .filter_map(|(index, size)| size.map(|size| (size, index)))
        .collect();
    candidates.sort_unstable();
    let mut remaining = SPAN_PACK_MAX_BYTES;
    for (size, index) in candidates {
        if size > remaining {
            break;
        }
        selected[index] = true;
        remaining -= size;
    }
    selected
}

#[cfg(target_os = "linux")]
const UDMABUF_FLAGS_CLOEXEC: u32 = 1;
/// Guest memory pinned by shared spans before the least recently used are
/// dropped.
const MAX_SHARED_BYTES: u64 = 1 << 30;
/// The largest texture upload: 1.5 GiB, above the largest the game makes
/// (a 1365x1365, 90-layer ASTC array with 11 levels, 852 MiB as RGBA8).
const MAX_UPLOAD_BYTES: u64 = 1536 << 20;

/// The thread that submits recorded batches, in order, so the recording
/// thread does not wait in vkQueueSubmit (about 1 ms a batch on RADV with
/// the ~1,700 imported buffers the game's forest holds). The command
/// buffer is ended before it is handed over: its pool is shared with the
/// slots still recorded. ECHORA_SUBMIT_THREAD=0 submits on the recording
/// thread.
struct Submitter {
    sender: Option<std::sync::mpsc::Sender<Submission>>,
    progress: std::sync::Arc<SubmissionProgress>,
    /// Nanoseconds the thread spent in vkQueueSubmit, for the statistics.
    submit_ns: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Batches handed to the thread, in submission order.
    handed: u64,
    thread: Option<std::thread::JoinHandle<()>>,
}

struct Submission {
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    signal: Option<vk::Semaphore>,
    timeline: Option<(vk::Semaphore, u64)>,
}

impl Submission {
    /// The queue is externally synchronized, the command buffer has ended,
    /// and the fence and both optional signals belong to this submission.
    unsafe fn submit(self, device: &ash::Device, queue: vk::Queue) -> Result<(), vk::Result> {
        let buffers = [self.commands];
        let signals = [
            self.signal.unwrap_or_default(),
            self.timeline
                .map_or_else(vk::Semaphore::null, |(semaphore, _)| semaphore),
        ];
        let first = usize::from(self.signal.is_none());
        let end = 1 + usize::from(self.timeline.is_some());
        let values = [0, self.timeline.map_or(0, |(_, value)| value)];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values[first..end]);
        let mut submit = vk::SubmitInfo::default()
            .command_buffers(&buffers)
            .signal_semaphores(&signals[first..end]);
        if self.timeline.is_some() {
            submit = submit.push_next(&mut timeline);
        }
        // SAFETY: the submission's caller owns the queue synchronization
        // and keeps all command resources and signals live.
        unsafe { device.queue_submit(queue, &[submit], self.fence) }
    }
}

struct SubmissionTimeline {
    gpu: std::sync::Arc<Gpu>,
    handle: vk::Semaphore,
}

impl SubmissionTimeline {
    fn new(gpu: std::sync::Arc<Gpu>) -> Option<Self> {
        if !gpu.timeline_semaphore {
            return None;
        }
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: the renderer checked that timeline semaphores are enabled.
        let handle = unsafe { gpu.device.create_semaphore(&info, None) }.ok()?;
        Some(Self { gpu, handle })
    }
}

impl Drop for SubmissionTimeline {
    fn drop(&mut self) {
        // SAFETY: the renderer drains its queue and joins the submitter
        // before dropping its reference. Any waiter owns another reference.
        unsafe { self.gpu.device.destroy_semaphore(self.handle, None) };
    }
}

/// A submitted serial that can be waited on without locking the renderer.
/// It owns the timeline and its device for the duration of any host wait.
#[derive(Clone)]
pub struct SubmissionWait {
    timeline: std::sync::Arc<SubmissionTimeline>,
    serial: u64,
}

impl std::fmt::Debug for SubmissionWait {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SubmissionWait")
            .field("serial", &self.serial)
            .finish_non_exhaustive()
    }
}

impl SubmissionWait {
    pub fn wait(&self, duration: std::time::Duration) -> Result<bool, String> {
        let semaphores = [self.timeline.handle];
        let values = [self.serial];
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(&semaphores)
            .values(&values);
        let timeout = u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        // SAFETY: the timeline and its enabled device remain live in the
        // shared allocation. This operation does not mutate the renderer.
        match unsafe { self.timeline.gpu.device.wait_semaphores(&info, timeout) } {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(error) => Err(vk_error("wait for submission timeline")(error)),
        }
    }
}

/// A batch's fence and command buffer belong to vkQueueSubmit until that call
/// returns, even if the fence has already signaled.
#[derive(Default)]
struct SubmissionProgress {
    returned: std::sync::atomic::AtomicU64,
    failure: std::sync::Mutex<Option<String>>,
    changed: std::sync::Condvar,
}

impl SubmissionProgress {
    /// The submitter stopped, leaving the failed batch and any later ones
    /// without a fence signal.
    const FAILED: u64 = u64::MAX;

    fn returned(&self, handed: u64) -> bool {
        let returned = self.returned.load(std::sync::atomic::Ordering::Acquire);
        returned != Self::FAILED && returned >= handed
    }

    fn failure(&self) -> Option<String> {
        if self.returned.load(std::sync::atomic::Ordering::Acquire) != Self::FAILED {
            return None;
        }
        self.failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn finish(&self, result: Result<(), String>) -> bool {
        use std::sync::atomic::Ordering::Release;

        let succeeded = result.is_ok();
        {
            // Use the same mutex as the wait predicate so a notification
            // cannot be lost between the check and parking.
            let mut failure = self
                .failure
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match result {
                Ok(()) => {
                    self.returned.fetch_add(1, Release);
                }
                Err(error) => {
                    *failure = Some(error);
                    self.returned.store(Self::FAILED, Release);
                }
            }
        }
        self.changed.notify_all();
        succeeded
    }

    fn wait(&self, handed: u64) -> Result<(), String> {
        if self.returned(handed) {
            return Ok(());
        }
        let failure = self
            .failure
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let failure = self
            .changed
            .wait_while(failure, |failure| {
                failure.is_none() && !self.returned(handed)
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        failure.clone().map_or(Ok(()), Err)
    }
}

impl Submitter {
    fn new(
        gpu: &Gpu,
        queue_lock: std::sync::Arc<std::sync::Mutex<()>>,
        setup: impl FnOnce() + Send + 'static,
    ) -> Result<Self, String> {
        let (sender, receiver) = std::sync::mpsc::channel::<Submission>();
        let progress = std::sync::Arc::new(SubmissionProgress::default());
        let submit_ns = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let (device, queue) = (gpu.device.clone(), gpu.queue);
        let thread = std::thread::Builder::new()
            .name("echora-submit".into())
            .spawn({
                let (progress, submit_ns) = (progress.clone(), submit_ns.clone());
                move || {
                    setup();
                    for submission in receiver {
                        let start = std::time::Instant::now();
                        let held = queue_lock
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        // SAFETY: the buffer was ended and is not touched
                        // again until its fence signals; the queue is held.
                        let result = unsafe { submission.submit(&device, queue) };
                        drop(held);
                        submit_ns.fetch_add(
                            start.elapsed().as_nanos() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        if !progress.finish(result.map_err(vk_error("vkQueueSubmit"))) {
                            break;
                        }
                    }
                }
            })
            .map_err(|error| format!("the submit thread: {error}"))?;
        Ok(Self {
            sender: Some(sender),
            progress,
            submit_ns,
            handed: 0,
            thread: Some(thread),
        })
    }

    /// Join the thread after it has drained the queue or hit a failure.
    fn stop(&mut self) {
        self.sender = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Whether the page-table imports can be packed from one backing file.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum AddressedFile {
    #[default]
    Unset,
    Single(i32),
    Multiple,
}

/// Only one exact, standalone import can outlive its pool. It disappears
/// from all address lookups on release. A new pool must present the same
/// live page identity before the buffer can be looked up again.
#[cfg(target_os = "linux")]
struct ImportWatch {
    range: (i32, u64, u64),
    pages: std::sync::Weak<()>,
    // Non-owning handle of a fresh import made under this watch.
    buffer: Option<vk::Buffer>,
    // Owns the import only while it is absent from addressed.
    spare: Option<AddressedSpan>,
}

#[derive(Clone, Copy)]
struct AddressedSpan {
    file: i32,
    start: u64,
    size: u64,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
    #[cfg(target_os = "linux")]
    imported: u64,
}

impl AddressedSpan {
    fn offset(&self, file: i32, start: u64, size: u64) -> Option<u64> {
        if self.file != file {
            return None;
        }
        let inside = start.checked_sub(self.start)?;
        size.checked_add(inside).filter(|&end| end <= self.size)?;
        Some(inside)
    }

    fn device_offset(&self, file: i32, offset: u64, length: u64, device: u64) -> Option<u64> {
        self.offset(file, offset, length)
            .filter(|&at| self.address + at == device)
    }

    fn overlaps(&self, file: i32, start: u64, end: u64) -> bool {
        self.file == file && self.start < end && start < self.start + self.size
    }
}

/// Discontiguous byte ranges packed back-to-back in the same imported buffer.
struct PackedSpans {
    file: i32,
    max_span: u64,
    bounds: std::ops::Range<u64>,
    ranges: Vec<(u64, u64, u64)>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
}

impl PackedSpans {
    #[cfg(any(target_os = "linux", test))]
    fn bounds(ranges: &[(u64, u64, u64)]) -> std::ops::Range<u64> {
        // Sorted by start, but an earlier span can extend beyond the last.
        ranges[0].0
            ..ranges
                .iter()
                .map(|&(start, size, _)| start + size)
                .max()
                .unwrap()
    }

    /// Packed offsets are contiguous even when the source file ranges
    /// overlap. Select the alias the shader actually sees, then verify
    /// the requested file interval lies entirely within that one span.
    fn device_offset(&self, file: i32, start: u64, length: u64, device: u64) -> Option<u64> {
        let at = device.checked_sub(self.address)?;
        if self.file != file || at > MAX_SHARED_SPAN {
            return None;
        }
        let after = self.ranges.partition_point(|&(_, _, offset)| offset <= at);
        for &(known, size, offset) in self.ranges[..after].iter().rev() {
            let inside = at - offset;
            if inside.checked_add(length)? > size {
                break;
            }
            if start.checked_sub(known) == Some(inside) {
                return Some(at);
            }
            // A zero-length query at a boundary can name either range.
            if length != 0 || inside != 0 {
                break;
            }
        }
        None
    }

    fn offset(&self, file: i32, start: u64, length: u64) -> Option<u64> {
        // Reject unrelated groups without touching their range allocations.
        if self.file != file
            || start < self.bounds.start
            || start.checked_add(length)? > self.bounds.end
        {
            return None;
        }
        let end = start + length;
        let after = self.ranges.partition_point(|&(known, ..)| known <= start);
        for &(known, size, offset) in self.ranges[..after].iter().rev() {
            if end <= known + size {
                return Some(offset + (start - known));
            }
            // An earlier span may extend farther, but none can reach
            // past this start plus the group's longest span.
            if end - known > self.max_span {
                break;
            }
        }
        None
    }
}

struct GeneratedTextureUpload<'a> {
    size: usize,
    row_alignment: Option<u32>,
    fill: &'a mut FillUploadBands<'a>,
}

/// A packed upload region and its first destination row within the original mip.
pub type UploadBand = (crate::draw::UploadRegion, u32);
type FillUploadBands<'a> = dyn FnMut(&[UploadBand], &mut [u8]) -> Result<(), String> + 'a;

/// Successful linked programs by source, including cache I/O and driver time.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShaderCreation {
    pub binary_count: u64,
    pub binary_time: std::time::Duration,
    pub spirv_count: u64,
    pub spirv_time: std::time::Duration,
}

pub struct Renderer {
    /// The submission slot being recorded: its command buffer, fence,
    /// ring, descriptor pool and what they hold until it completes (the
    /// per-draw recording helpers work on it).
    slot: Slot,
    /// Graphics state remains valid across render passes in one batch.
    pub(crate) graphics: crate::draw::GraphicsState,
    pub(crate) shader_clear_programs: [Option<crate::draw::Program>; 4],
    pub gpu: std::sync::Arc<Gpu>,
    submission_timeline: Option<std::sync::Arc<SubmissionTimeline>>,
    /// Held while the queue is used (submissions, presents).
    pub(crate) queue_lock: std::sync::Arc<std::sync::Mutex<()>>,
    submitter: Option<Submitter>,
    /// The texture pool's set (`crate::pool`), once a program reads it.
    pub(crate) texture_pool: Option<crate::pool::TexturePool>,
    pub(crate) spare_texture_pools: Vec<crate::pool::TexturePool>,
    pub(crate) texture_pool_spare_limit: usize,
    /// Past their original fence, but still named by a later pool user.
    pool_retirements: Vec<Target>,
    /// The texture pool entries last bound, the target changes then, and
    /// the targets they read (`bind_pool`).
    pub(crate) pool_cache: Option<crate::pool::BoundPool>,
    pub(crate) pool_slots: crate::pool::PoolSlots,
    /// Each uploaded pool entry's resolved descriptors, by (texture,
    /// sampler) index: reused while the entry is the same (`bind_pool`).
    pub(crate) pool_entry_memo: FastMap<(u32, u32), crate::pool::ResolvedEntry>,
    /// Changes when an upload's image may no longer be the one its key
    /// names (one removed or destroyed): programs' memoized upload
    /// bindings (`Program::texture_memo`) from before are stale. Unique
    /// to this renderer.
    pub(crate) texture_epoch: u64,
    /// Counts for the runtime's statistics (`take_stats`).
    pub(crate) stats: FastMap<&'static str, u64>,
    /// Counts `stat` noted, by the name's address (called dozens of times
    /// per draw: hashing and comparing the names' bytes showed in the
    /// replay thread's profile). Folded into `stats` by `take_stats`.
    pub(crate) counts: FastMap<crate::pool::StatName, u64>,
    // Thousands of small uniform uploads per present. Count these
    // directly and fold them into the named statistics once per report.
    pub(crate) staged_uploads: u64,
    pub(crate) staged_upload_bytes: u64,
    pub(crate) reused_uniform_bytes: u64,
    /// Rendering passes ended, by the source line that ended them (for
    /// the statistics: a pass that ends between draws costs a store and
    /// load of every attachment).
    pub(crate) pass_ends: FastMap<&'static std::panic::Location<'static>, u64>,
    /// Debugging buffers shaders write through device addresses
    /// (`debug_buffer`).
    debug_buffers: Vec<HostBuffer>,
    /// ECHORA_LOOP_TRACE buffers (index, the program it counts), reported
    /// when a wait stalls or the device is lost (`report_loop_traces`).
    loop_trace_buffers: Vec<LoopTraceBuffer>,
    recording: bool,
    /// No draws, dispatches or copies follow the last full barrier in the
    /// current command buffer.
    full_barrier_recorded: bool,
    memory_types: vk::PhysicalDeviceMemoryProperties,
    targets: FastMap<u64, Target>,
    archived_targets: FastMap<u64, ArchivedTarget>,
    archived_bytes: FastMap<u64, std::sync::Weak<Box<[u8]>>>,
    pending_archives: FastMap<u64, PendingArchive>,
    pending_archive_bytes: u64,
    archive_compressor: std::cell::OnceCell<Option<ArchiveCompressor>>,
    guest_target_keys: Vec<u64>,
    /// Guest textures uploaded for sampling, with the generation uploaded.
    uploads: FastMap<u64, (u64, Target)>,
    /// Byte length and subresource layout for reconstructing CPU uploads.
    upload_layouts: FastMap<u64, (u64, std::sync::Arc<[crate::draw::UploadRegion]>)>,
    /// The original source layout used to derive each dimensional alias.
    alias_sources: FastMap<u64, crate::draw::TextureRevision>,
    /// Texel buffers made from guest buffer textures (shaders read them as
    /// samplerBuffer), by upload key: the generation copied, the buffer and
    /// its view.
    texel_buffers: FastMap<u64, (crate::draw::TextureRevision, HostBuffer, vk::BufferView)>,
    /// Debugging (ECHORA_LAST_SUBMIT / ECHORA_SLOW_SUBMITS files): what
    /// the current submission records, to find work that stalls the GPU.
    labels: Vec<String>,
    /// Draws and dispatches recorded since the last submission.
    work_items: u32,
    batch: SubmissionBatch,
    samplers: FastMap<SamplerKey, vk::Sampler>,
    filter_minmax_formats: FastMap<vk::Format, bool>,
    /// Additional views retired with their image, by image and then by
    /// their range, format, and usage used to identify them.
    extra_views: FastMap<vk::Image, FastMap<ExtraView, vk::ImageView>>,
    /// Host memory imported as storage buffers (VK_EXT_external_memory_host),
    /// by page-aligned host address and length.
    imported: FastMap<(usize, u64), (vk::Buffer, vk::DeviceMemory)>,
    /// The GPU page table (`set_page_table`): its buffer and the entries
    /// written there.
    page_table: Option<PageTableBuffer>,
    /// Resources selected by a draw or dispatch can outlive an intervening
    /// submission while its other inputs are still being resolved.
    binding_retirements: BindingRetirements,
    /// A private page table and its one page for small reductions. Cache
    /// allocation failure on devices without mappable local memory.
    reduction_page: Option<Option<(HostBuffer, u64)>>,
    /// Buffers from completed submissions, ready for a table of the same size.
    free_page_tables: Vec<RecycledPageTable>,
    /// Spans the driver refused to import (file-backed memory, on drivers
    /// that only import anonymous memory): not tried again.
    import_refused: std::collections::HashSet<(usize, u64)>,
    /// Spans of guest memory's file shared as dma-bufs (see `import_file`),
    /// by backing descriptor, page-aligned file offset and length, oldest use first.
    shared: Vec<((i32, u64, u64), vk::Buffer, vk::DeviceMemory)>,
    /// Shared spans the GPU page table points into (`address_span`): kept
    /// until their file range is released, never evicted while the table
    /// may use them, sorted by file offset.
    addressed: Vec<AddressedSpan>,
    #[cfg(target_os = "linux")]
    import_watch: Option<ImportWatch>,
    /// Page-table spans another joined (`address_span`): the table may
    /// still point into them until it is built whole.
    superseded: Vec<AddressedSpan>,
    #[cfg(target_os = "linux")]
    last_span_pack_serial: u64,
    packed: Vec<PackedSpans>,
    addressed_file: AddressedFile,
    /// A released range dropped a span that held more than it: other pools
    /// mapped through it are mapped again by a whole build.
    dropped_shared_span: bool,
    /// Bytes `shared` pins in host memory (udmabuf pins its pages).
    pub shared_bytes: u64,
    /// /dev/udmabuf, opened on first use; None after it failed to open.
    #[cfg(target_os = "linux")]
    udmabuf: Option<Option<std::fs::File>>,
    /// Spans that could not be shared: not tried again.
    shared_refused: std::collections::HashSet<(i32, u64, u64)>,
    /// Storage buffers kept on the GPU between dispatches (see
    /// `resident_buffer`), by the caller's key: buffer, memory, size.
    resident: FastMap<u64, (vk::Buffer, vk::DeviceMemory, u64)>,
    /// Device address and size by handle. Only the renderer's separately
    /// allocated resident buffers qualify for direct query writes.
    report_buffers: FastMap<vk::Buffer, (u64, u64)>,
    /// How each sampled view was made (image, type, format, range), so a
    /// swizzled copy of it can be made.
    view_infos: FastMap<vk::ImageView, ViewInfo>,
    /// The `view_infos` entries of each image, so destroying a target
    /// touches only its own.
    image_views: FastMap<vk::Image, Vec<vk::ImageView>>,
    /// Targets created since the caller last took them (to initialize).
    fresh_targets: Vec<u64>,
    /// Submissions that waited for the GPU, and the microseconds waited.
    pub flushes: u64,
    completed_reads: Vec<(u64, Vec<u8>)>,
    next_read_token: u64,
    /// The other submission slots, the oldest submission first: while
    /// their work runs on the GPU, the CPU records into the current one
    /// (see `flush_async`).
    spares: Vec<Slot>,
    markers: FastMap<u64, (vk::Event, u64)>,
    free_events: Vec<vk::Event>,
    next_marker: u64,
    pub(crate) completed_serial: u64,
    /// `completed_serial`, readable by other threads (a CPU wait answered
    /// without the NVN state lock).
    completed_shared: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// ECHORA_HANG_MARKERS (debugging): the marker buffer and the labels of
    /// the work after each marker.
    hang: Option<HangMarkers>,
    /// Labels of the last submission (ECHORA_SLOW_SUBMITS reports them).
    submitted_labels: Vec<String>,
    /// Render targets created, and recreated because their shape changed.
    pub targets_created: u64,
    /// Changes to the set of targets (created, recreated, moved,
    /// removed): an index of them by key is current while this holds.
    pub target_changes: u64,
    /// The keys of the targets made, remade or moved since the last
    /// `take_changed_targets` (what `target_changes` counted).
    changed_targets: Vec<u64>,
    pub targets_recreated: u64,
    /// Scaled targets replaced by guest-resolution ones (`keep_unscaled`).
    pub descaled: u64,
    /// Render target resolution scale (`Scale::from_env`).
    scale: Scale,
    /// Descriptions kept at guest resolution by storage writes or by a
    /// pass with mixed attachment scales. A key can be reused for a
    /// different image description.
    unscaled: FastSet<(u64, TargetDescription)>,
    /// Targets marked before an image exists for the key.
    pending_unscaled: FastSet<u64>,
    /// Color clears limited by the scissor to part of the target.
    pub partial_clears: u64,
    pub flush_wait_microseconds: u64,
    /// Images rendered to or cleared since the last memory barrier.
    /// A later pass or transfer using one of them waits for those writes.
    written: FastSet<vk::Image>,
    /// Memory barriers recorded for those hazards.
    pub hazard_barriers: u64,
    /// GPU time per submission (ECHORA_GPU_TIME=1).
    timer: Option<crate::timing::GpuTimer>,
    /// The SAMPLES_PASSED counter and its occlusion queries, once used.
    pub(crate) occlusion: Option<crate::occlusion::Occlusion>,
    /// The indirect mesh draws' bounded group counts, once used
    /// (`bounded_mesh_count`).
    pub(crate) mesh_count: Option<crate::mesh_count::MeshCount>,
    /// Render conditions compared on the GPU (`condition_on_word`).
    pub(crate) word_conditions: Option<crate::condition::WordConditions>,
    /// The condition draws and dispatches are gated on (`set_condition`):
    /// wanted, and active in the command buffer being recorded.
    condition: Option<(vk::Buffer, u64, bool)>,
    /// A finalized resident allocation still supplying the current predicate.
    retired_condition: Option<(vk::Buffer, vk::DeviceMemory)>,
    /// A failure that must end the run rather than skip one draw (an upload
    /// over MAX_UPLOAD_BYTES): the runtime takes it after each draw and
    /// dispatch and stops with it.
    pub fatal: Option<String>,
    fault_map: Option<Box<fault_map::FaultMap>>,
    /// Where linked shader objects' driver binaries are kept between runs
    /// (see `crate::shader_cache`), if anywhere.
    pub(crate) shader_cache: Option<std::path::PathBuf>,
    pub(crate) shader_creation: std::cell::Cell<ShaderCreation>,
}

#[derive(PartialEq, Eq, Hash)]
enum ExtraView {
    SampledRange {
        view_type: vk::ImageViewType,
        base_level: u32,
        level_count: u32,
        base_layer: u32,
        layer_count: u32,
    },
    RelativeLevels {
        source: vk::ImageView,
        base: u32,
        count: u32,
    },
    Swizzled {
        source: vk::ImageView,
        format: vk::Format,
        components: [vk::ComponentSwizzle; 4],
    },
    Level(u32),
    StorageImage {
        format: vk::Format,
        view_type: vk::ImageViewType,
        level: u32,
        base_layer: u32,
        layer_count: u32,
    },
    Attachment {
        format: vk::Format,
        level: u32,
        layer: u32,
    },
}

type SamplerKey = (
    i32,
    i32,
    i32,
    i32,
    [i32; 3],
    [u32; 3],
    u32,
    Option<i32>,
    i32,
);

/// A single point from a single mip has the same minimum, maximum and mean.
fn effective_reduction(sampler: &crate::draw::Sampler) -> vk::SamplerReductionMode {
    if matches!(
        sampler.reduction,
        vk::SamplerReductionMode::MIN | vk::SamplerReductionMode::MAX
    ) && sampler.min_filter == vk::Filter::NEAREST
        && sampler.mag_filter == vk::Filter::NEAREST
        && (sampler.base_level_only || sampler.mipmap == vk::SamplerMipmapMode::NEAREST)
        && sampler.max_anisotropy <= 1.0
        && sampler.compare.is_none()
    {
        vk::SamplerReductionMode::WEIGHTED_AVERAGE
    } else {
        sampler.reduction
    }
}

/// Only asynchronous slot rotation charges these waits to slot reuse.
/// Explicit flushes and fence polls can also retire work.
#[derive(Default)]
struct SlotWait {
    submitter_ns: u64,
    fence_ns: u64,
}

/// What one submission owns until the GPU finishes it: its command
/// buffer and fence, the ring its uploads went to, its descriptor pool,
/// the reads deferred from its ring and the resources retired while it
/// was recorded. The renderer's own fields hold the slot being recorded.
struct Slot {
    command_pool: vk::CommandPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    ring: HostBuffer,
    ring_used: u64,
    // Only CPU uploads bound as read-only uniforms in this recording.
    // Address and size are hints. The bytes must still match on every hit.
    uniforms: Box<[(u64, usize, u64); UNIFORM_ENTRIES]>,
    descriptor_pool: vk::DescriptorPool,
    // If allocation failed, earlier sets still belong to this pool until
    // the slot's fence signals. At most one replacement per submission.
    retired_descriptor_pool: Option<vk::DescriptorPool>,
    #[cfg(test)]
    fail_next_set: bool,
    sets_used: u32,
    descriptors_used: [u32; 4],
    pending_reads: Vec<(u64, u64, usize)>,
    retired_uploads: Vec<Target>,
    retired_texel_buffers: Vec<(HostBuffer, vk::BufferView)>,
    retired_page_tables: Vec<RecycledPageTable>,
    retired_buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    /// Submitted and not yet waited for.
    in_flight: bool,
    /// The submit thread's batch number of this slot's last submission (0:
    /// submitted on the recording thread).
    handed: u64,
    /// Serial of its last submission.
    serial: u64,
    /// This batch can have mapped writes a CPU caller will wait for.
    signal_host_wait: bool,
    /// Markers its commands set (`mark`), freed once it completes.
    markers: Vec<u64>,
    /// The rendering pass left open after a draw. `commands` ends it.
    open_pass: Option<OpenPass>,
    /// The wanted condition (`Renderer::condition`) is active in this
    /// slot's command buffer, and began inside its open rendering pass.
    condition_active: bool,
    condition_inside: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ColorAttachment {
    target: u64,
    level: u32,
    layer: u32,
    format: Option<vk::Format>,
}

// NVN has eight color slots. Keep their usual lists inline, including
// empty slots, without imposing a new limit on other renderer callers.
type ColorSlots<T> = SmallVec<[T; 8]>;

struct OpenPass {
    /// Bindings of the last draw that used this pass. A target can be
    /// replaced under the same key while the pass is open.
    target_changes: u64,
    colors: ColorSlots<Option<ColorAttachment>>,
    depth: Option<(u64, u32, u32)>,
    /// The requested area only matters when there are no attachments.
    requested_area: Option<[i32; 4]>,
    views: ColorSlots<vk::ImageView>,
    depth_view: Option<vk::ImageView>,
    area: [i32; 4],
}

#[derive(Default)]
struct BindingRetirements {
    active: bool,
    held: Vec<(vk::Buffer, vk::DeviceMemory)>,
    images: Vec<Target>,
    texels: Vec<(HostBuffer, vk::BufferView)>,
}

impl BindingRetirements {
    fn has_views(&self) -> bool {
        !self.images.is_empty() || !self.texels.is_empty()
    }

    fn retire(&mut self, slot: &mut Slot, storage: (vk::Buffer, vk::DeviceMemory)) {
        if self.active {
            self.held.push(storage);
        } else {
            slot.retired_buffers.push(storage);
        }
    }
}

impl Slot {
    fn new(device: &ash::Device, queue_family: u32) -> Result<Self, String> {
        let mut slot = Self {
            command_pool: vk::CommandPool::null(),
            commands: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            ring: HostBuffer::empty(),
            ring_used: 0,
            uniforms: Box::new([(0, 0, 0); UNIFORM_ENTRIES]),
            descriptor_pool: vk::DescriptorPool::null(),
            retired_descriptor_pool: None,
            #[cfg(test)]
            fail_next_set: false,
            sets_used: 0,
            descriptors_used: [0; 4],
            pending_reads: Vec::new(),
            retired_uploads: Vec::new(),
            retired_texel_buffers: Vec::new(),
            retired_page_tables: Vec::new(),
            retired_buffers: Vec::new(),
            in_flight: false,
            handed: 0,
            serial: 0,
            signal_host_wait: false,
            markers: Vec::new(),
            open_pass: None,
            condition_active: false,
            condition_inside: false,
        };
        let created = (|| {
            let pool = vk::CommandPoolCreateInfo::default().queue_family_index(queue_family);
            // SAFETY: the device and its queue family are live.
            slot.command_pool = unsafe { device.create_command_pool(&pool, None) }
                .map_err(vk_error("vkCreateCommandPool"))?;
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(slot.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            // SAFETY: the pool belongs to this slot and is unused.
            slot.commands = unsafe { device.allocate_command_buffers(&allocate) }
                .map_err(vk_error("vkAllocateCommandBuffers"))?[0];
            // SAFETY: a valid create info on the live device.
            slot.fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
                .map_err(vk_error("vkCreateFence"))?;
            slot.descriptor_pool = create_descriptor_pool(device)?;
            Ok(())
        })();
        if let Err(error) = created {
            slot.destroy_pools_and_fence(device);
            return Err(error);
        }
        Ok(slot)
    }

    /// Destroy the slot after setup failed or the last submission finished.
    fn destroy_pools_and_fence(&self, device: &ash::Device) {
        // SAFETY: any created handles belong to the device and are idle.
        // The destroy operations accept null handles from partial setup.
        unsafe {
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            if let Some(pool) = self.retired_descriptor_pool {
                device.destroy_descriptor_pool(pool, None);
            }
            device.destroy_fence(self.fence, None);
            device.destroy_command_pool(self.command_pool, None);
        }
    }

    /// Whether `size` bytes at `alignment` fit this slot's ring.
    fn ring_fits(&self, size: u64, alignment: u64) -> bool {
        self.ring_used.next_multiple_of(alignment) + size <= RING_SIZE
    }

    /// The offset for `size` bytes at `alignment` in this slot's ring, or
    /// none when they would not fit (the slot is then sealed and the next
    /// one takes them).
    fn ring_place(&mut self, size: u64, alignment: u64) -> Option<u64> {
        let offset = self.ring_used.next_multiple_of(alignment);
        (offset + size <= RING_SIZE).then(|| {
            self.ring_used = offset + size;
            offset
        })
    }

    /// Whether one more draw's `bytes` of ring uploads (at the 256-byte
    /// uniform alignment) and one descriptor set with `descriptors` of each
    /// pooled type fit this slot.
    fn holds(&self, bytes: u64, descriptors: [u32; 4]) -> bool {
        let capacity = [MAX_SETS * 8, MAX_SETS * 16, MAX_SETS * 4, MAX_SETS * 4];
        let pool_full = self.sets_used + 1 > MAX_SETS
            || (0..4).any(|kind| self.descriptors_used[kind] + descriptors[kind] > capacity[kind]);
        !pool_full && self.ring_used.next_multiple_of(256) + bytes <= RING_SIZE
    }

    /// Count one descriptor set with `descriptors` of each pooled type.
    fn count_set(&mut self, descriptors: [u32; 4]) {
        self.sets_used += 1;
        for (used, more) in self.descriptors_used.iter_mut().zip(descriptors) {
            *used += more;
        }
    }

    /// Read `length` ring bytes at `offset` back under `token` once this
    /// slot's work has completed.
    fn defer_read(&mut self, token: u64, offset: u64, length: usize) {
        self.pending_reads.push((token, offset, length));
    }

    /// `bytes` copied into this slot's ring at `alignment`: the buffer
    /// and offset, or none when the ring is full (the slot is sealed and
    /// the next one takes them).
    fn upload(&mut self, bytes: &[u8], alignment: u64) -> Option<(vk::Buffer, u64)> {
        let offset = self.ring_place(bytes.len() as u64, alignment)?;
        self.ring.write(offset as usize, bytes);
        Some((self.ring.buffer, offset))
    }

    /// `size` bytes of this slot's ring that `fill` writes in place, or
    /// none when the ring is full (`fill` is then not called).
    fn upload_with(
        &mut self,
        size: u64,
        alignment: u64,
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<Option<(vk::Buffer, u64)>, String> {
        let previous = self.ring_used;
        let Some(offset) = self.ring_place(size, alignment) else {
            return Ok(None);
        };
        if let Err(error) = fill(self.ring.slice_mut(offset as usize, size as usize)) {
            self.ring_used = previous;
            return Err(error);
        }
        Ok(Some((self.ring.buffer, offset)))
    }

    /// A descriptor set of `layout` from this slot's pool, or none when
    /// the pool is full.
    fn allocate_set(
        &mut self,
        device: &ash::Device,
        layout: vk::DescriptorSetLayout,
    ) -> Result<Option<vk::DescriptorSet>, String> {
        #[cfg(test)]
        if std::mem::take(&mut self.fail_next_set) {
            return Ok(None);
        }
        let layouts = [layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        // SAFETY: the pool and layout are live.
        match unsafe { device.allocate_descriptor_sets(&info) } {
            Ok(sets) => Ok(Some(sets[0])),
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                Ok(None)
            }
            Err(error) => Err(format!("vkAllocateDescriptorSets: {error}")),
        }
    }
}

/// Submission slots: the CPU records into one while the GPU runs the
/// others' batches, so a submission waits only for the batch this many
/// before it.
pub(crate) const SLOTS: usize = 6;

/// Draws and dispatches a submission holds by default. Smaller batches let
/// the GPU start a frame while the replay thread is still recording it.
/// Two forest runs on a Radeon RX 9070 XT averaged 18.44 FPS at 100 items
/// and 16.95 FPS at 200 with packed page-table imports.
const SUBMIT_ITEMS: u32 = 100;

/// Draws and dispatches one submission may hold (see `bound_submission`).
const MAX_WORK_ITEMS: u32 = 1000;

/// Draw and dispatch limit for the next batch. In adaptive mode only
/// completed recordings influence the limit. Resource limits and explicit
/// synchronization can always end a batch sooner.
struct SubmissionBatch {
    limit: u32,
    dependency_min: u32,
    history: Option<BatchHistory>,
}

#[derive(Default)]
struct BatchHistory {
    submissions: u32,
    full: u32,
}

impl SubmissionBatch {
    const EXPANDED: u32 = 128;
    const NORMAL_MIN: u32 = 32;
    const EARLY_MIN: u32 = 16;

    fn new(setting: Option<&str>) -> Self {
        Self {
            limit: setting
                .and_then(|value| value.parse().ok())
                .unwrap_or(SUBMIT_ITEMS)
                .clamp(1, MAX_WORK_ITEMS),
            dependency_min: Self::NORMAL_MIN,
            history: (setting == Some("adaptive")).then(BatchHistory::default),
        }
    }

    fn submitted(&mut self, items: u32) {
        let Some(history) = &mut self.history else {
            return;
        };
        history.submissions += 1;
        history.full += u32::from(items >= self.limit);
        // Leave a gap around half full to avoid switching back and forth
        // when raising the limit itself reduces the number of full batches.
        if history.submissions == 128 {
            // Underfilled batches leave less work for the GPU to overlap
            // with a CPU read. Give bounded uniform writes a head start.
            // Require a window at the ordinary limit before lowering the
            // minimum, since a larger limit itself reduces the full count.
            if history.full <= 56 && self.limit == SUBMIT_ITEMS {
                self.dependency_min = Self::EARLY_MIN;
            } else if history.full >= 64 {
                self.dependency_min = Self::NORMAL_MIN;
            }
            if history.full >= 72 {
                self.limit = Self::EXPANDED;
            } else if history.full <= 56 {
                self.limit = SUBMIT_ITEMS;
            }
            *history = BatchHistory::default();
        }
    }
}

/// Ring size: everything recorded between flushes must fit.
const RING_SIZE: u64 = 64 << 20;
/// Descriptor sets per flush.
const MAX_SETS: u32 = 4096;

pub(crate) fn descriptor_buffer_range(length: usize) -> u64 {
    (length as u64).max(16).next_multiple_of(16)
}

// Keep frequent short bindings from evicting larger uploads.
const LARGE_UNIFORMS: usize = 128;
const SMALL_UNIFORMS: usize = 64;
const UNIFORM_ENTRIES: usize = LARGE_UNIFORMS + SMALL_UNIFORMS;

fn uniform_index(guest: u64, length: usize) -> usize {
    use std::hash::{BuildHasher, BuildHasherDefault};
    let hash = BuildHasherDefault::<crate::fast_map::FastHasher>::default();
    let hash = hash.hash_one((guest, length)) as usize;
    if length < 512 {
        LARGE_UNIFORMS + hash % SMALL_UNIFORMS
    } else {
        hash % LARGE_UNIFORMS
    }
}

/// A descriptor pool for one submission's sets.
fn create_descriptor_pool(device: &ash::Device) -> Result<vk::DescriptorPool, String> {
    let sizes = [
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER,
            descriptor_count: MAX_SETS * 8,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
            descriptor_count: MAX_SETS * 8,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: MAX_SETS * 16,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: MAX_SETS * 4,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: MAX_SETS * 4,
        },
        // Counted with the combined image samplers (`reserve`).
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
            descriptor_count: MAX_SETS * 16,
        },
    ];
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(MAX_SETS)
        .pool_sizes(&sizes);
    // SAFETY: valid create info; destroyed in Drop.
    let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
        .map_err(vk_error("vkCreateDescriptorPool"))?;
    Ok(descriptor_pool)
}

pub(crate) fn vk_error(context: &'static str) -> impl Fn(vk::Result) -> String {
    move |error| format!("{context}: {error}")
}

pub fn is_depth(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::D16_UNORM
            | vk::Format::D32_SFLOAT
            | vk::Format::D24_UNORM_S8_UINT
            | vk::Format::D32_SFLOAT_S8_UINT
    )
}

pub fn has_stencil(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
    )
}

fn aspect(format: vk::Format) -> vk::ImageAspectFlags {
    if has_stencil(format) {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else if is_depth(format) {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

/// Buffer/image transfers name one aspect for each plane. For a combined
/// depth-stencil upload, the four-byte depth texels precede the stencil bytes.
fn transfer_aspects(flags: vk::ImageAspectFlags) -> impl Iterator<Item = vk::ImageAspectFlags> {
    let stencil = vk::ImageAspectFlags::STENCIL;
    [flags & !stencil, flags & stencil]
        .into_iter()
        .filter(|flags| !flags.is_empty())
}

fn upload_copies(
    region: &crate::draw::UploadRegion,
    format: vk::Format,
    offset: u64,
) -> impl Iterator<Item = vk::BufferImageCopy> {
    transfer_aspects(aspect(format)).map(move |aspect_mask| {
        let mut buffer_offset = offset + region.offset;
        if aspect_mask == vk::ImageAspectFlags::STENCIL {
            buffer_offset +=
                4 * u64::from(region.width) * u64::from(region.height) * u64::from(region.depth);
        }
        vk::BufferImageCopy {
            buffer_offset,
            image_subresource: vk::ImageSubresourceLayers {
                aspect_mask,
                mip_level: region.level,
                base_array_layer: region.layer,
                layer_count: 1,
            },
            image_extent: vk::Extent3D {
                width: region.width,
                height: region.height,
                depth: region.depth,
            },
            ..Default::default()
        }
    })
}

/// Bytes per texel for a single uncompressed plane in a Vulkan buffer/image copy.
fn single_plane_bytes(format: vk::Format) -> u32 {
    match format {
        vk::Format::D16_UNORM => 2,
        vk::Format::D32_SFLOAT => 4,
        other => format_bytes(other),
    }
}

/// Split tightly packed 2D planes into ring-sized bands. Each tuple
/// retains the destination row as well as the source region's byte offset.
fn split_large_upload_rows(
    regions: &mut Vec<UploadBand>,
    size: u64,
    format: vk::Format,
    row_alignment: u32,
) {
    let texel_bytes = u64::from(single_plane_bytes(format));
    if !texel_bytes.is_power_of_two() {
        return;
    }
    for index in (0..regions.len()).rev() {
        let (region, _) = regions[index];
        let end = regions.get(index + 1).map_or(size, |(next, _)| next.offset);
        let row_bytes = u64::from(region.width) * texel_bytes;
        let Some(plane_bytes) = row_bytes.checked_mul(u64::from(region.height)) else {
            continue;
        };
        let region_bytes = end.saturating_sub(region.offset);
        // Each depth copy begins at a four-byte aligned offset. An odd-sized
        // D16 plane may therefore have a trailing two-byte pad.
        let tight = region_bytes == plane_bytes
            || (format == vk::Format::D16_UNORM
                && plane_bytes.checked_next_multiple_of(4) == Some(region_bytes));
        if region.depth != 1 || row_bytes == 0 || region_bytes <= RING_SIZE || !tight {
            continue;
        }
        let rows_per_band = upload_band_rows(row_bytes, row_alignment);
        if rows_per_band == 0 {
            continue;
        }
        regions.splice(
            index..=index,
            (0..region.height).step_by(rows_per_band as usize).map(|y| {
                (
                    crate::draw::UploadRegion {
                        height: rows_per_band.min(region.height - y),
                        offset: region.offset + u64::from(y) * row_bytes,
                        ..region
                    },
                    y,
                )
            }),
        );
    }
}

/// Keep the source block rows whole and the following staging offsets aligned.
fn upload_band_rows(row_bytes: u64, row_alignment: u32) -> u32 {
    let group = 16 * u64::from(row_alignment);
    if row_bytes == 0 || group == 0 {
        return 0;
    }
    (RING_SIZE / row_bytes / group * group) as u32
}

/// The operation that consumes a guest's indirect count before the
/// resulting arguments are read by a draw or dispatch.
pub(crate) enum CountReader {
    Compute,
    Copy,
}

impl Renderer {
    pub fn new(gpu: Gpu) -> Result<Self, String> {
        Self::with_submit_setup(gpu, || {})
    }

    /// Run setup once on the submission thread before its first batch.
    /// With synchronous submission there is no new thread to configure.
    pub fn with_submit_setup(
        gpu: Gpu,
        setup: impl FnOnce() + Send + 'static,
    ) -> Result<Self, String> {
        let gpu = std::sync::Arc::new(gpu);
        let submission_timeline = SubmissionTimeline::new(gpu.clone()).map(std::sync::Arc::new);
        let queue_lock = std::sync::Arc::new(std::sync::Mutex::new(()));
        let submitter =
            if std::env::var_os("ECHORA_SUBMIT_THREAD").is_some_and(|value| value == "0") {
                None
            } else {
                Some(Submitter::new(&gpu, queue_lock.clone(), setup)?)
            };
        let device = &gpu.device;
        let mut slots = Vec::with_capacity(SLOTS);
        for _ in 0..SLOTS {
            match Slot::new(device, gpu.queue_family) {
                Ok(slot) => slots.push(slot),
                Err(error) => {
                    for slot in slots {
                        slot.destroy_pools_and_fence(device);
                    }
                    return Err(error);
                }
            }
        }
        let mut fences = [vk::Fence::null(); SLOTS];
        for (fence, slot) in fences.iter_mut().zip(&slots) {
            *fence = slot.fence;
        }
        let slot = slots.remove(0);
        let spares = slots;
        let memory_types = gpu.memory_properties();
        // SAFETY: the physical device belongs to the live instance.
        let (period, valid_bits) = unsafe {
            let limits = gpu
                .instance
                .get_physical_device_properties(gpu.physical)
                .limits;
            let families = gpu
                .instance
                .get_physical_device_queue_family_properties(gpu.physical);
            let bits = families
                .get(gpu.queue_family as usize)
                .map_or(0, |family| family.timestamp_valid_bits);
            (limits.timestamp_period, bits)
        };
        let timer = crate::timing::GpuTimer::from_env(device, period, valid_bits, fences);
        let mut renderer = Self {
            texture_pool: None,
            spare_texture_pools: Vec::new(),
            texture_pool_spare_limit: gpu.texture_pool_spares,
            pool_retirements: Vec::new(),
            pool_cache: None,
            pool_slots: Default::default(),
            pool_entry_memo: FastMap::default(),
            texture_epoch: {
                static RENDERERS: std::sync::atomic::AtomicU64 =
                    std::sync::atomic::AtomicU64::new(0);
                RENDERERS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) << 40
            },
            stats: FastMap::default(),
            counts: FastMap::default(),
            staged_uploads: 0,
            staged_upload_bytes: 0,
            reused_uniform_bytes: 0,
            pass_ends: FastMap::default(),
            debug_buffers: Vec::new(),
            loop_trace_buffers: Vec::new(),
            timer,
            shader_cache: None,
            shader_creation: Default::default(),
            fatal: None,
            fault_map: None,
            gpu,
            submission_timeline,
            queue_lock,
            submitter,
            recording: false,
            full_barrier_recorded: false,
            graphics: Default::default(),
            shader_clear_programs: Default::default(),
            memory_types,
            targets: FastMap::default(),
            archived_targets: FastMap::default(),
            archived_bytes: FastMap::default(),
            pending_archives: FastMap::default(),
            pending_archive_bytes: 0,
            archive_compressor: std::cell::OnceCell::new(),
            guest_target_keys: Vec::new(),
            uploads: FastMap::default(),
            upload_layouts: FastMap::default(),
            alias_sources: FastMap::default(),
            texel_buffers: FastMap::default(),
            labels: Vec::new(),
            work_items: 0,
            batch: SubmissionBatch::new(std::env::var("ECHORA_SUBMIT_ITEMS").ok().as_deref()),
            samplers: FastMap::default(),
            filter_minmax_formats: FastMap::default(),
            extra_views: FastMap::default(),
            imported: FastMap::default(),
            addressed: Vec::new(),
            #[cfg(target_os = "linux")]
            import_watch: None,
            superseded: Vec::new(),
            #[cfg(target_os = "linux")]
            last_span_pack_serial: 0,
            packed: Vec::new(),
            addressed_file: AddressedFile::Unset,
            dropped_shared_span: false,
            page_table: None,
            binding_retirements: BindingRetirements::default(),
            reduction_page: None,
            free_page_tables: Vec::new(),
            import_refused: Default::default(),
            shared: Vec::new(),
            shared_bytes: 0,
            #[cfg(target_os = "linux")]
            udmabuf: None,
            shared_refused: Default::default(),
            resident: FastMap::default(),
            report_buffers: FastMap::default(),
            view_infos: FastMap::default(),
            image_views: FastMap::default(),
            fresh_targets: Vec::new(),
            flushes: 0,
            completed_reads: Vec::new(),
            next_read_token: 0,
            targets_created: 0,
            target_changes: 0,
            changed_targets: Vec::new(),
            targets_recreated: 0,
            descaled: 0,
            scale: Scale::from_env(),
            unscaled: FastSet::default(),
            pending_unscaled: FastSet::default(),
            partial_clears: 0,
            flush_wait_microseconds: 0,
            written: FastSet::default(),
            hazard_barriers: 0,
            spares,
            slot,
            markers: FastMap::default(),
            free_events: Vec::new(),
            next_marker: 1,
            completed_serial: 0,
            completed_shared: Default::default(),
            hang: None,
            submitted_labels: Vec::new(),
            occlusion: None,
            mesh_count: None,
            word_conditions: None,
            condition: None,
            retired_condition: None,
        };
        let usage = vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        // Render conditions are read from a ring copy (`apply_condition`).
        let usage = if renderer.gpu.conditional_rendering.is_some() {
            usage | vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT
        } else {
            usage
        };
        // Addressable, where the device allows: vertex fetch tables are
        // read through their device address.
        let addressable = renderer.gpu.buffer_device_address;
        renderer.slot.ring = renderer.host_buffer_with(RING_SIZE, usage, addressable)?;
        for index in 0..renderer.spares.len() {
            let ring = renderer.host_buffer_with(RING_SIZE, usage, addressable)?;
            renderer.spares[index].ring = ring;
        }
        if let Some(path) = std::env::var_os("ECHORA_GPU_FAULT_MAP") {
            renderer.fault_map = Some(Box::new(fault_map::FaultMap::new(path.into(), &renderer)));
        }
        Ok(renderer)
    }

    /// Whether a rendering pass is open in the recorded slot.
    pub(crate) fn pass_open(&self) -> bool {
        self.slot.open_pass.is_some()
    }

    /// The device, borrowed apart from `self`, for a method that records
    /// with it while calling `&mut self` helpers. Cloning the `Arc` instead
    /// cost two atomic updates of a count other threads' cores share, the
    /// hottest instructions of each draw and occlusion segment.
    ///
    /// # Safety
    /// Use the reference only while `self` lives and its `gpu` is not
    /// replaced (it never is after creation).
    pub(crate) unsafe fn detached_gpu<'a>(&self) -> &'a Gpu {
        // SAFETY: the caller keeps the Arc alive and in place meanwhile.
        unsafe { &*std::sync::Arc::as_ptr(&self.gpu) }
    }

    pub(crate) fn device(&self) -> &ash::Device {
        &self.gpu.device
    }

    /// The command buffer, begun if nothing is recording.
    /// The command buffer, for recording outside a rendering pass (an open
    /// one ends first).
    #[track_caller]
    pub(crate) fn commands(&mut self) -> Result<vk::CommandBuffer, String> {
        let commands = self.recording_commands()?;
        self.end_pass();
        if let Some(error) = &self.fatal {
            return Err(error.clone());
        }
        Ok(commands)
    }

    /// End the rendering pass a draw left open, if any.
    #[track_caller]
    pub(crate) fn end_pass(&mut self) {
        if self.slot.open_pass.is_some() {
            *self
                .pass_ends
                .entry(std::panic::Location::caller())
                .or_default() += 1;
            // A condition or a segment counting samples begun inside the
            // pass ends in it (the next draw begins the condition again).
            if self.slot.condition_active && self.slot.condition_inside {
                self.end_condition();
            }
            self.end_sample_segment(self.slot.commands);
            self.slot.open_pass = None;
            // SAFETY: recording, inside the pass begun by `begin_rendering`.
            unsafe { self.gpu.device.cmd_end_rendering(self.slot.commands) };
        }
    }

    /// The command buffer, for recording inside the open rendering pass.
    pub(crate) fn recording_commands(&mut self) -> Result<vk::CommandBuffer, String> {
        if let Some(error) = &self.fatal {
            return Err(error.clone());
        }
        self.full_barrier_recorded = false;
        if !self.recording {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: the buffer is idle (its slot's last submission was
            // waited for before it became current again).
            unsafe {
                self.device()
                    .begin_command_buffer(self.slot.commands, &begin)
            }
            .map_err(vk_error("vkBeginCommandBuffer"))
            .inspect_err(|error| self.note_command_failure(error))?;
            self.recording = true;
            self.slot.signal_host_wait = false;
            if let Some(timer) = self.timer.as_mut() {
                timer.begin(&self.gpu.device, self.slot.commands, self.slot.fence);
            }
            if self.spares.iter().any(|spare| spare.in_flight) {
                // Other slots' batches may still run: this one starts after
                // them, so batches finish in submission order and each
                // slot's retired resources are free once its fence signals.
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
                // SAFETY: recording, outside any rendering pass.
                unsafe {
                    *self
                        .stats
                        .entry("stat: barriers in recording_commands")
                        .or_default() += 1;
                    self.gpu.device.cmd_pipeline_barrier(
                        self.slot.commands,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    )
                };
            }
            self.occlusion_after_begin();
        }
        Ok(self.slot.commands)
    }

    /// Whether render conditions can be evaluated on the GPU
    /// (VK_EXT_conditional_rendering).
    pub fn supports_conditions(&self) -> bool {
        self.gpu.conditional_rendering.is_some()
    }

    /// The fences of the submission slots (they keep their handles when
    /// the slots swap).
    pub(crate) fn slot_fences(&self) -> [vk::Fence; SLOTS] {
        let mut fences = [self.slot.fence; SLOTS];
        for (slot, spare) in fences[1..].iter_mut().zip(&self.spares) {
            *slot = spare.fence;
        }
        fences
    }

    pub(crate) fn current_fence(&self) -> vk::Fence {
        self.slot.fence
    }

    /// Gate draws and attachment clears on the 32-bit
    /// word at `offset` in `buffer` (the guest memory's device copy): they
    /// run while it is nonzero, or zero when `inverted`; None: always.
    /// The GPU reads the word in place, as the console reads a render
    /// condition from memory for the draws it gates; reports not yet
    /// written are written first.
    pub fn set_condition(&mut self, condition: Option<(vk::Buffer, u64, bool)>) {
        if self.condition != condition {
            self.end_condition();
            if self.condition.map(|old| old.0) != condition.map(|next| next.0)
                && let Some(storage) = self.retired_condition.take()
            {
                self.binding_retirements.retire(&mut self.slot, storage);
            }
            self.condition = condition;
        }
    }

    /// Set the usual GPU predicate. A report known to be the most recent
    /// write of its word can sometimes rule out a draw on the CPU too.
    /// Do not reuse this observation after the word may have changed, or
    /// if an active condition may have read an earlier value.
    pub fn set_sample_condition(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        inverted: bool,
        report: Option<crate::SampleReport>,
    ) -> bool {
        self.set_condition(Some((buffer, offset, inverted)));
        !self.slot.condition_active
            && report
                .and_then(|id| self.completed_sample_count(id))
                .is_some_and(|count| u32::try_from(count).is_ok() && (count != 0) == inverted)
    }

    /// Whether beginning the wanted condition must first write reports
    /// (outside a rendering pass): one still waiting goes to the word it
    /// reads (a condition on an earlier, written report needs none).
    fn condition_needs_resolve(&self) -> bool {
        let Some((buffer, offset, _)) = self.condition else {
            return false;
        };
        !self.slot.condition_active
            && self
                .occlusion
                .as_ref()
                .is_some_and(|occlusion| occlusion.pending_at(buffer, offset))
    }

    /// Before a rendering pass begins: the report its condition
    /// reads is written (ending an open pass) when it still waits.
    pub(crate) fn prepare_condition(&mut self) -> Result<(), String> {
        if self.condition_needs_resolve() {
            let commands = self.commands()?;
            self.occlusion_resolve(commands);
        }
        Ok(())
    }

    /// Begin the wanted condition if it is not active (before recording a
    /// draw or attachment clear, inside a rendering pass or outside any):
    /// one begun inside a pass ends with it.
    pub(crate) fn apply_condition(&mut self) -> Result<(), String> {
        let Some((buffer, offset, inverted)) = self.condition else {
            return Ok(());
        };
        if self.slot.condition_active {
            return Ok(());
        }
        let Some(conditional) = self.gpu.conditional_rendering.clone() else {
            return Ok(());
        };
        let commands = if self.condition_needs_resolve() {
            // Reports not yet written are, before the condition reads one.
            let commands = self.commands()?;
            self.occlusion_resolve(commands);
            commands
        } else {
            self.recording_commands()?
        };
        let begin = vk::ConditionalRenderingBeginInfoEXT::default()
            .buffer(buffer)
            .offset(offset)
            .flags(if inverted {
                vk::ConditionalRenderingFlagsEXT::INVERTED
            } else {
                vk::ConditionalRenderingFlagsEXT::empty()
            });
        // SAFETY: recording; the buffer is live, made for conditional
        // rendering, and its writes were made visible to all reads.
        unsafe { (conditional.fp().cmd_begin_conditional_rendering_ext)(commands, &begin) };
        self.slot.condition_active = true;
        self.slot.condition_inside = self.slot.open_pass.is_some();
        *self.stats.entry("stat: conditions begun").or_default() += 1;
        Ok(())
    }

    /// End the active condition (inside the rendering pass it began in, or
    /// outside any for one begun outside).
    pub(crate) fn end_condition(&mut self) {
        if !self.slot.condition_active {
            return;
        }
        if !self.slot.condition_inside {
            self.end_pass();
        }
        if let Some(conditional) = self.gpu.conditional_rendering.as_ref() {
            // SAFETY: recording; conditional rendering is active, and this
            // is where it began (its pass still open, or outside any).
            unsafe { (conditional.fp().cmd_end_conditional_rendering_ext)(self.slot.commands) };
        }
        self.slot.condition_active = false;
    }

    /// A device-local storage buffer of `size` bytes kept under `key`
    /// across dispatches (created, or recreated at another size, as
    /// needed), and whether it is new (its contents undefined).
    #[track_caller]
    pub fn resident_buffer(&mut self, key: u64, size: u64) -> Result<(vk::Buffer, bool), String> {
        let size = size
            .max(16)
            .checked_next_multiple_of(16)
            .ok_or("resident buffer size overflow")?;
        if let Some(&(buffer, _, held)) = self.resident.get(&key)
            && held == size
        {
            return Ok((buffer, false));
        }
        let device = self.gpu.device.clone();
        let addressable = self.gpu.buffer_device_address;
        // Render conditions read reports here in place (`apply_condition`).
        let conditional_usage = if self.gpu.conditional_rendering.is_some() {
            vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT
        } else {
            vk::BufferUsageFlags::empty()
        };
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(addressed_usage(
                // INDIRECT_BUFFER: dispatches read their group counts here.
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | conditional_usage,
                addressable,
            ))
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid create info; destroyed with the renderer.
        let buffer =
            unsafe { device.create_buffer(&info, None) }.map_err(vk_error("vkCreateBuffer"))?;
        // SAFETY: the buffer is live.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let allocation = self.allocate_with(
            requirements,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            addressable,
        );
        let memory = self.bind_new_buffer(buffer, allocation)?;
        self.retire_resident_buffer(key);
        self.resident.insert(key, (buffer, memory, size));
        if let Some(address) = self.buffer_address(buffer) {
            self.report_buffers.insert(buffer, (address, size));
        }
        Ok((buffer, true))
    }

    /// Extend a live mirror without losing writes made through its old
    /// device address. A smaller alias can keep using the existing prefix.
    pub fn reserve_resident(&mut self, key: u64, bytes: u64) -> Result<vk::Buffer, String> {
        let &(old, _, held) = self.resident.get(&key).ok_or("no live resident mirror")?;
        if held >= bytes {
            return Ok(old);
        }
        let commands = self.commands()?;
        self.end_condition();
        self.occlusion_resolve(commands);
        // Unlike staging uploads the source can contain shader writes.
        self.memory_barrier()?;
        // The old allocation retires with this recording slot. No submission
        // intervenes before the transfer, which reads the old allocation.
        let (new, _) = self.resident_buffer(key, bytes)?;
        self.copy_to_resident(key, 0, old, 0, held)?;
        self.stat("stat: resident mirrors extended", 1);
        Ok(new)
    }

    fn retire_image(&mut self, image: Target) {
        if self.binding_retirements.active {
            self.binding_retirements.images.push(image);
        } else {
            self.slot.retired_uploads.push(image);
        }
    }

    fn retire_texel_buffer(&mut self, buffer: HostBuffer, view: vk::BufferView) {
        if self.binding_retirements.active {
            self.binding_retirements.texels.push((buffer, view));
        } else {
            self.slot.retired_texel_buffers.push((buffer, view));
        }
    }

    /// Direct renderer callers start here. NVN starts the scope earlier,
    /// before resolving guest storage, and ends it after the renderer returns.
    pub(crate) fn with_bindings<T>(&mut self, record: impl FnOnce(&mut Self) -> T) -> T {
        if self.binding_retirements.active {
            return record(self);
        }
        self.begin_buffer_bindings();
        let result = record(self);
        self.end_buffer_bindings();
        result
    }

    /// Pin buffers and views retired during preparation of one draw or dispatch.
    /// An upload or capacity check can submit a batch before the command
    /// using an earlier binding has even been recorded.
    pub fn begin_buffer_bindings(&mut self) {
        debug_assert!(!self.binding_retirements.active);
        self.binding_retirements.active = true;
    }

    /// Move ownership to the slot that follows all uses, including on
    /// early return. Its fence also orders any intervening submissions.
    pub fn end_buffer_bindings(&mut self) {
        debug_assert!(self.binding_retirements.active);
        self.binding_retirements.active = false;
        if self.binding_retirements.has_views() {
            let count =
                self.binding_retirements.images.len() + self.binding_retirements.texels.len();
            self.slot
                .retired_uploads
                .append(&mut self.binding_retirements.images);
            self.slot
                .retired_texel_buffers
                .append(&mut self.binding_retirements.texels);
            self.stat(
                "stat: textures retired while preparing bindings",
                count as u64,
            );
        }
        let count = self.binding_retirements.held.len();
        if count != 0 {
            self.slot
                .retired_buffers
                .append(&mut self.binding_retirements.held);
            self.stat(
                "stat: buffers retired while preparing bindings",
                count as u64,
            );
        }
    }

    /// Remove a device-local guest allocation from future bindings. Batches
    /// already using it retain its memory through the recording slot's fence.
    pub fn retire_resident_buffer(&mut self, key: u64) {
        if let Some((buffer, memory, size)) = self.resident.remove(&key) {
            if let Some((base, size)) = self.report_buffers.remove(&buffer)
                && let Some(map) = &mut self.fault_map
            {
                map.retire("resident", base, size, self.flushes);
            }
            if self
                .condition
                .is_some_and(|(source, _, _)| source == buffer)
            {
                self.retired_condition = Some((buffer, memory));
            } else {
                self.binding_retirements
                    .retire(&mut self.slot, (buffer, memory));
            }
            self.stat("stat: resident buffers retired", 1);
            self.stat("stat: resident buffer bytes retired", size);
        }
    }

    /// The device address of `buffer` (made by this renderer with device
    /// addresses: resident buffers, shared file spans), or None where the
    /// device has none.
    pub fn buffer_address(&self, buffer: vk::Buffer) -> Option<u64> {
        let info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        // SAFETY: a live buffer created with SHADER_DEVICE_ADDRESS usage
        // (addressed_usage) when the device supports addresses.
        self.gpu
            .buffer_device_address
            .then(|| unsafe { self.gpu.device.get_buffer_device_address(&info) })
    }

    /// Validate both transfer and shader destinations before recording.
    /// A retired allocation stays alive for already recorded reports only.
    #[inline]
    pub(crate) fn report_destination(
        &self,
        buffer: vk::Buffer,
        offset: u64,
    ) -> Result<Option<std::num::NonZeroU64>, String> {
        let &(address, size) = self
            .report_buffers
            .get(&buffer)
            .ok_or("sample report needs a live resident buffer")?;
        if size.saturating_sub(offset) < 16 {
            return Err("sample report outside resident buffer".into());
        }
        Ok(address
            .checked_add(offset)
            .filter(|at| address != 0 && at.is_multiple_of(16))
            .and_then(std::num::NonZeroU64::new))
    }

    /// A shader can reach any byte of this mirror through the page table.
    pub fn prepare_mapped_reports(&mut self, key: u64) -> Result<(), String> {
        if let Some(&(buffer, _, size)) = self.resident.get(&key) {
            self.prepare_report_inputs(std::iter::once((buffer, 0, size)))?;
        }
        Ok(())
    }

    /// Look up an existing binding without allocating or resizing its buffer.
    pub fn resident_binding(
        &self,
        key: u64,
        offset: u64,
        length: u64,
    ) -> Option<(vk::Buffer, u64)> {
        let &(buffer, _, size) = self.resident.get(&key)?;
        (offset.checked_add(length)? <= size).then_some((buffer, offset))
    }

    /// The device address of resident buffer `key`.
    pub fn resident_address(&self, key: u64) -> Option<u64> {
        let &(buffer, _, _) = self.resident.get(&key)?;
        self.buffer_address(buffer)
    }

    /// The GPU page table: `entries[i]` is the device address of guest page
    /// `first_page + i` (0: unmapped; see `echora_shader_abi::PageTable`).
    /// A replacement buffer when mappings change (the old one lives until
    /// the work that may read it has completed). Programs get this value
    /// in their push constants. The flag reports new mappings added to
    /// an idle table without replacing its buffer.
    pub fn set_page_table(
        &mut self,
        first_page: u32,
        entries: &[u64],
    ) -> Result<(echora_shader_abi::PageTable, bool), String> {
        if !self.gpu.buffer_device_address {
            return Ok((echora_shader_abi::PageTable::default(), false));
        }
        if self.page_table.as_ref().is_some_and(|table| {
            table.first_page == first_page && table.entries.len() == entries.len()
        }) {
            return self.patch_page_table(first_page, entries.len(), &[(0, entries)]);
        }
        self.replace_page_table(
            first_page,
            entries.len(),
            std::iter::once(0..entries.len()),
            |current| {
                current.clear();
                current.extend_from_slice(entries);
            },
        )?;
        Ok((self.page_table_binding(), false))
    }

    /// Change sorted, non-overlapping ranges of an existing page table.
    /// Keep the common prefix outside the patches. On growth, other new
    /// entries are zero. A different extent always produces a new binding,
    /// leaving all recorded or submitted readers on their original table.
    pub fn patch_page_table(
        &mut self,
        first_page: u32,
        count: usize,
        patches: &[(usize, &[u64])],
    ) -> Result<(echora_shader_abi::PageTable, bool), String> {
        if !self.gpu.buffer_device_address {
            return Ok((echora_shader_abi::PageTable::default(), false));
        }
        let table = self
            .page_table
            .as_ref()
            .filter(|table| table.first_page == first_page)
            .ok_or("page table patch does not match the current first page")?;
        let mut last = 0;
        for &(start, patch) in patches {
            if start < last {
                return Err("page table patches overlap or are unordered".into());
            }
            last = start
                .checked_add(patch.len())
                .filter(|&end| end <= count)
                .ok_or("page table patch runs past the end of the table")?;
        }

        let extent_delta = table.entries.len().abs_diff(count);
        if extent_delta != 0 {
            let changed = patches
                .iter()
                .map(|&(start, patch)| start..start + patch.len());
            self.replace_page_table(first_page, count, changed, |entries| {
                entries.resize(count, 0);
                for &(start, patch) in patches {
                    entries[start..start + patch.len()].copy_from_slice(patch);
                }
            })?;
            self.stat("stat: page table extent patches", 1);
            self.stat("stat: page table extent delta pages", extent_delta as u64);
            return Ok((self.page_table_binding(), false));
        }

        // A full rebuild can describe millions of unchanged entries.
        // Keep only runs of changed chunks for both the CPU copy and
        // the dirty lists of buffers that will be reused later.
        let mut runs = Vec::new();
        let mut replace = false;
        const CHUNK: usize = 512;
        let changes = if let [(start, patch)] = patches
            && patch.len() <= CHUNK
        {
            // One short patch needs no temporary list.
            let old = &table.entries[*start..*start + patch.len()];
            if old == *patch {
                return Ok((self.page_table_binding(), false));
            }
            replace = old.iter().zip(*patch).any(|(a, b)| a != b && *a != 0);
            patches
        } else {
            for &(start, patch) in patches {
                let old = &table.entries[start..start + patch.len()];
                let mut run = None;
                for (i, (before, after)) in old.chunks(CHUNK).zip(patch.chunks(CHUNK)).enumerate() {
                    if before == after {
                        if let Some(first) = run.take() {
                            runs.push((start + first, &patch[first..i * CHUNK]));
                        }
                        continue;
                    }
                    run.get_or_insert(i * CHUNK);
                    replace = replace || before.iter().zip(after).any(|(a, b)| a != b && *a != 0);
                }
                if let Some(first) = run {
                    runs.push((start + first, &patch[first..]));
                }
            }
            &runs[..]
        };
        // Recorded work already contains the table's device address. A
        // later pool must not become visible to those commands before
        // submission, even when the previous entry was unmapped.
        if !replace && !changes.is_empty() && table.recorded_read {
            replace = true;
            self.stat("stat: page tables replaced with recorded readers", 1);
        } else if !replace && !changes.is_empty() && table.submitted_read > self.completed_serial {
            self.poll_completed()?;
            if self.page_table.as_ref().unwrap().submitted_read > self.completed_serial {
                // Submitted shaders keep the table entries they can still read.
                replace = true;
                self.stat("stat: page tables replaced with submitted readers", 1);
            }
        }
        let changed = changes
            .iter()
            .map(|&(start, patch)| start..start + patch.len());
        if replace {
            self.replace_page_table(first_page, count, changed, |entries| {
                for &(start, patch) in changes {
                    entries[start..start + patch.len()].copy_from_slice(patch);
                }
            })?;
            return Ok((self.page_table_binding(), false));
        }
        let extended = !changes.is_empty();
        if extended {
            self.mark_recycled_page_tables_dirty(changed);
            let table = self.page_table.as_mut().unwrap();
            for &(start, entries) in changes {
                table.buffer.write_page_addresses(start * 8, entries);
                table.entries[start..start + entries.len()].copy_from_slice(entries);
            }
            self.stat("stat: page tables extended in place", 1);
        }
        Ok((self.page_table_binding(), extended))
    }

    /// Remember changes without touching buffers that the GPU can still read.
    fn mark_recycled_page_tables_dirty(
        &mut self,
        changed: impl Iterator<Item = std::ops::Range<usize>> + Clone,
    ) {
        let retired = std::iter::once(&mut self.slot)
            .chain(&mut self.spares)
            .flat_map(|slot| &mut slot.retired_page_tables);
        for table in self.free_page_tables.iter_mut().chain(retired) {
            for range in changed.clone() {
                table.mark_dirty(range);
            }
        }
    }

    fn replace_page_table(
        &mut self,
        first_page: u32,
        count: usize,
        changed: impl Iterator<Item = std::ops::Range<usize>> + Clone,
        update: impl FnOnce(&mut Vec<u64>),
    ) -> Result<(), String> {
        let bytes = u64::from(
            u32::try_from(count.max(1)).map_err(|_| "page count exceeds the shader ABI")?,
        ) * 8;
        // A larger retired table can have mappings in the removed tail.
        // Invalidate those entries before it can be reused on a later grow.
        let previous_count = self
            .page_table
            .as_ref()
            .map_or(0, |table| table.entries.len());
        let changed = changed.chain((previous_count > count).then_some(count..previous_count));

        // Acquire a completed buffer of exactly this size. The old binding
        // stays live until the submissions that used it finish.
        let recycled = self
            .free_page_tables
            .iter()
            .rposition(|table| table.buffer.size == bytes)
            .map(|index| self.free_page_tables.remove(index));
        self.trim_free_page_tables(bytes);
        let mut storage = if let Some(storage) = recycled {
            self.stat("stat: page table buffers reused", 1);
            storage
        } else {
            let buffer =
                self.device_written_buffer(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
            self.stat("stat: page table buffers allocated", 1);
            RecycledPageTable {
                buffer,
                dirty: std::iter::once(0..count).collect(),
            }
        };
        self.mark_recycled_page_tables_dirty(changed.clone());
        for range in changed.clone() {
            storage.mark_dirty(range);
        }
        if let Some(map) = &mut self.fault_map
            && let Some(old) = &self.page_table
        {
            map.retire("table", old.address, old.buffer.size, self.flushes);
        }
        let (mut entries, retired) = self
            .page_table
            .take()
            .map_or_else(|| (Vec::new(), None), |old| (old.entries, Some(old.buffer)));
        update(&mut entries);
        debug_assert_eq!(entries.len(), count);
        // A recycled buffer holds every entry outside its dirty ranges.
        for range in storage.dirty.drain(..) {
            let range = range.start.min(count)..range.end.min(count);
            storage
                .buffer
                .write_page_addresses(range.start * 8, &entries[range]);
        }
        let buffer = storage.buffer;
        if let Some(retired) = retired {
            // Work already recorded or submitted can still read the old
            // buffer. The end of this slot orders all those uses.
            let mut storage = RecycledPageTable {
                buffer: retired,
                dirty: storage.dirty,
            };
            // An empty table still owns one word. It was never written
            // and may next serve as a one-page table without a patch.
            if previous_count == 0 {
                storage.mark_dirty(0..1);
            }
            for range in changed {
                storage.mark_dirty(range);
            }
            self.slot.retired_page_tables.push(storage);
        }
        self.page_table = Some(PageTableBuffer {
            address: self.buffer_address(buffer.buffer).unwrap_or(0),
            buffer,
            entries,
            first_page,
            recorded_read: false,
            submitted_read: 0,
        });
        Ok(())
    }

    /// Retain the most recently completed buffers within the original budget
    /// of two current-sized tables. Never allocate a larger active binding.
    fn trim_free_page_tables(&mut self, active_bytes: u64) {
        let mut budget = active_bytes.saturating_mul(2);
        let mut kept = 0;
        for index in (0..self.free_page_tables.len()).rev() {
            let size = self.free_page_tables[index].buffer.size;
            if kept < 2 && size <= budget {
                kept += 1;
                budget -= size;
            } else {
                self.free_page_tables
                    .remove(index)
                    .buffer
                    .destroy(&self.gpu.device);
            }
        }
    }

    fn page_table_binding(&self) -> echora_shader_abi::PageTable {
        let table = self.page_table.as_ref().unwrap();
        echora_shader_abi::PageTable {
            address: table.address,
            first_page: table.first_page,
            page_count: table.entries.len() as u32,
        }
    }

    /// Retired tables are kept for commands already recorded. A new
    /// command must use the current allocation and its exact shader bounds.
    pub(crate) fn validate_page_table_binding(
        &self,
        binding: echora_shader_abi::PageTable,
    ) -> Result<(), String> {
        if (binding.address == 0 && binding.page_count == 0)
            || (self.page_table.is_some() && binding == self.page_table_binding())
        {
            return Ok(());
        }
        Err(format!(
            "stale GPU page table binding {binding:#x?}, current {:?}",
            self.page_table.as_ref().map(|_| self.page_table_binding())
        ))
    }

    /// Remember a command recorded with the current page-table buffer.
    pub(crate) fn record_page_table_read(&mut self, address: u64) {
        if address != 0
            && let Some(table) = &mut self.page_table
            && table.address == address
        {
            table.recorded_read = true;
        }
    }

    /// The page table's entries as last written (`set_page_table`).
    pub fn page_table_entries(&self) -> &[u64] {
        self.page_table
            .as_ref()
            .map_or(&[], |table| table.entries.as_slice())
    }

    /// Verify the active CPU table against known backing allocations.
    /// No Vulkan queries, mapped reads or access to retired buffers.
    pub fn check_page_table(&self) -> Result<(), String> {
        let Some(table) = &self.page_table else {
            return Ok(());
        };
        let imported = self
            .addressed
            .iter()
            .chain(&self.superseded)
            .map(|span| (span.address, span.size));
        let packed = self.packed.iter().flat_map(|group| {
            group
                .ranges
                .iter()
                .filter_map(|&(_, size, at)| Some((group.address.checked_add(at)?, size)))
        });
        let resident = self.report_buffers.values().copied();
        check_page_addresses(
            table.first_page,
            &table.entries,
            imported.chain(packed).chain(resident),
        )
    }

    /// Device address ranges and their offsets in the imported guest file.
    pub fn shared_device_file_mappings(&self) -> Option<(i32, Vec<(std::ops::Range<u64>, u64)>)> {
        let AddressedFile::Single(file) = self.addressed_file else {
            return None;
        };
        let ordinary = self
            .addressed
            .iter()
            .chain(&self.superseded)
            .map(|span| (span.address..span.address + span.size, span.start));
        let packed = self.packed.iter().flat_map(|group| {
            group
                .ranges
                .iter()
                .map(|&(offset, size, at)| (group.address + at..group.address + at + size, offset))
        });
        Some((file, ordinary.chain(packed).collect()))
    }

    /// Whether a device address covers these exact bytes of the shared
    /// guest file. Previous imports remain valid until the table replaces
    /// their device addresses.
    pub fn shares_device_range(&self, file: i32, offset: u64, length: u64, device: u64) -> bool {
        // Only existence matters here. Try the nearest ordinary span, then
        // packed imports before scanning older spans in the 64 MiB window.
        let mut candidates = self.addressed_candidates(offset);
        let matches =
            |span: &AddressedSpan| span.device_offset(file, offset, length, device).is_some();
        candidates.next().is_some_and(matches)
            || self
                .packed_buffer_at(file, offset, length, device)
                .is_some()
            || candidates.chain(&self.superseded).any(matches)
    }

    fn packed_buffer_at(
        &self,
        file: i32,
        offset: u64,
        length: u64,
        device: u64,
    ) -> Option<(vk::Buffer, u64)> {
        self.packed.iter().find_map(|group| {
            let at = group.device_offset(file, offset, length, device)?;
            Some((group.buffer, at))
        })
    }

    /// Find the buffer *and* offset named by this particular page table.
    /// Several imports can cover the same file bytes while an older table
    /// still references a previous import.
    fn imported_buffer_at(
        &self,
        file: i32,
        offset: u64,
        length: u64,
        device: u64,
    ) -> Option<(vk::Buffer, u64)> {
        self.addressed_candidates(offset)
            .chain(&self.superseded)
            .find_map(|span| {
                let at = span.device_offset(file, offset, length, device)?;
                Some((span.buffer, at))
            })
            .or_else(|| self.packed_buffer_at(file, offset, length, device))
    }

    /// Record a reduction on one contiguous interval in imported guest memory.
    /// Only for direct dispatches whose complete global access pattern has been
    /// proved by the translator. The shader and the number of additions stay
    /// unchanged. Returning false leaves the original path to the caller.
    pub fn dispatch_local_reduction(
        &mut self,
        dispatch: &mut crate::compute::Dispatch<'_>,
        gpu_range: std::ops::Range<u64>,
        file: i32,
        offset: u64,
    ) -> Result<bool, String> {
        use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE, PageTable};

        let Some(length) = gpu_range.end.checked_sub(gpu_range.start) else {
            return Ok(false);
        };
        let Ok(first_page) = u32::try_from(gpu_range.start >> PAGE_SHIFT) else {
            return Ok(false);
        };
        let inside = gpu_range.start & (PAGE_SIZE - 1);
        if !self.gpu.buffer_device_address
            || length == 0
            || length > PAGE_SIZE - inside
            || (offset | length | inside) & 3 != 0
            || offset.checked_add(length).is_none()
            || dispatch.indirect.is_some()
            || !dispatch.storage.is_empty()
            || !dispatch.storage_in_place.is_empty()
            || !dispatch.images.is_empty()
            || !dispatch.pool.is_empty()
            || dispatch.program.pool
            || dispatch.program.stages.len() != 1
            || dispatch.program.stages[0].stage != crate::shader::Stage::Compute
            || self.page_table.is_none()
            || dispatch.page_table != self.page_table_binding()
            || dispatch.program.abi_stages.is_empty()
            || dispatch
                .program
                .stages
                .iter()
                .flat_map(|stage| &stage.descriptors)
                .any(|d| {
                    !matches!(
                        d.kind(),
                        crate::shader::DescriptorKind::Texture
                            | crate::shader::DescriptorKind::UniformBuffer
                    )
                })
        {
            return Ok(false);
        }
        let Some(page) = first_page.checked_sub(dispatch.page_table.first_page) else {
            return Ok(false);
        };
        let Some(&base) = self.page_table_entries().get(page as usize) else {
            return Ok(false);
        };
        let Some(device) = base.checked_add(inside).filter(|_| base != 0) else {
            return Ok(false);
        };
        let Some((host, at)) = self.imported_buffer_at(file, offset, length, device) else {
            return Ok(false);
        };
        // The first word never changes after creation. Only GPU commands
        // touch the second page, so the same allocation can serve every
        // dispatch even with several command buffers in flight.
        if self.reduction_page.is_none() {
            let usage = vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::STORAGE_BUFFER;
            let local = vk::MemoryPropertyFlags::DEVICE_LOCAL
                | vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT;
            let page = self
                .mapped_buffer(2 * PAGE_SIZE, usage, true, &[local])
                .ok()
                .and_then(|page| {
                    if let Some(address) = self.buffer_address(page.buffer).filter(|a| *a != 0) {
                        page.write(0, &(address + PAGE_SIZE).to_le_bytes());
                        Some((page, address))
                    } else {
                        page.destroy(self.device());
                        None
                    }
                });
            self.reduction_page = Some(page);
        }
        let Some(Some((local, address))) = self.reduction_page.as_ref() else {
            return Ok(false);
        };
        let local = local.buffer;
        let table = PageTable {
            address: *address,
            first_page,
            page_count: 1,
        };
        let region = vk::BufferCopy {
            src_offset: at,
            dst_offset: PAGE_SIZE + inside,
            size: length,
        };
        self.end_condition();
        let commands = self.commands()?;
        let stages = vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST;
        let earlier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        // SAFETY: both buffers have transfer usage and live through the
        // submission. The validated interval fits each, outside rendering.
        unsafe {
            let device = self.device();
            device.cmd_pipeline_barrier(
                commands,
                stages,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[earlier],
                &[],
                &[],
            );
            device.cmd_copy_buffer(commands, host, local, &[region]);
        }
        // The normal compute barriers order each transfer with the shader,
        // including when the dispatch starts a new submission.
        let original = std::mem::replace(&mut dispatch.page_table, table);
        // The guest table was checked above. Only this dispatch uses
        // the renderer's private, permanent one-page reduction table.
        let submitted = self.with_bindings(|renderer| renderer.record_dispatch(dispatch, None));
        dispatch.page_table = original;
        let reads = submitted?;
        debug_assert!(reads.is_empty());
        let commands = self.commands()?;
        let later = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::MEMORY_WRITE
                    | vk::AccessFlags::MEMORY_READ
                    | vk::AccessFlags::HOST_READ,
            );
        let back = vk::BufferCopy {
            src_offset: region.dst_offset,
            dst_offset: at,
            size: length,
        };
        // SAFETY: reverse the same copy, publish the results to later work
        // and to host readers waiting for this submission.
        unsafe {
            let device = self.device();
            device.cmd_copy_buffer(commands, local, host, &[back]);
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                stages,
                vk::DependencyFlags::empty(),
                &[later],
                &[],
                &[],
            );
        }
        Ok(true)
    }

    /// Record a copy of `bytes` into resident buffer `key` at `at` (before
    /// work that reads it, after work that used it). Uploads larger than
    /// the ring go in pieces.
    pub fn upload_resident(&mut self, key: u64, at: u64, bytes: &[u8]) -> Result<(), String> {
        self.upload_resident_with(key, at, bytes.len() as u64, |done, piece| {
            piece.copy_from_slice(&bytes[done as usize..done as usize + piece.len()]);
        })
    }

    /// `upload_resident` of `length` bytes that `fill(offset, piece)`
    /// writes straight into the staging ring, piece by piece (no copy of
    /// the whole range on the side first).
    pub fn upload_resident_with(
        &mut self,
        key: u64,
        at: u64,
        length: u64,
        mut fill: impl FnMut(u64, &mut [u8]),
    ) -> Result<(), String> {
        const PIECE: u64 = 8 << 20;
        let mut done = 0;
        while done < length {
            let piece = (length - done).min(PIECE);
            let (source, offset) = self.ring_alloc(piece, 16)?;
            fill(
                done,
                self.slot.ring.slice_mut(offset as usize, piece as usize),
            );
            self.copy_to_resident(key, at + done, source, offset, piece)?;
            self.note_upload(piece);
            self.stat("stat: resident upload bytes", piece);
            done += piece;
        }
        Ok(())
    }

    /// Record a fill of `length` bytes of resident buffer `key` at `at`
    /// with the 32-bit `value` (in order with other work): ClearBuffer on
    /// the GPU's copy. Both must be multiples of 4.
    pub fn fill_resident(
        &mut self,
        key: u64,
        at: u64,
        length: u64,
        value: u32,
    ) -> Result<(), String> {
        let &(buffer, _, size) = self.resident.get(&key).ok_or("no such resident buffer")?;
        let length = length.min(size.saturating_sub(at));
        if length == 0 {
            return Ok(());
        }
        self.fill_buffer(buffer, at, length, value)
    }

    /// Fill shared guest words in queue order. The caller tracks CPU access
    /// until this submission completes, as for a shader store to the file.
    pub fn fill_shared_file(
        &mut self,
        file: i32,
        offset: u64,
        length: u64,
        value: u32,
    ) -> Result<bool, String> {
        if length == 0
            || (offset | length) & 3 != 0
            || length > MAX_SHARED_SPAN
            || offset.checked_add(length).is_none()
        {
            return Ok(false);
        }
        let Some((buffer, at)) = self.import_file(file, offset, length)? else {
            return Ok(false);
        };
        self.fill_buffer(buffer, at, length, value)?;
        // Include transfer-only batches in the host visibility barrier.
        self.graphics.guest_writes = true;
        Ok(true)
    }

    /// Record a captured uniform update after earlier shared reads. Vulkan
    /// copies the payload during recording, before the command is released.
    pub fn update_shared_file(
        &mut self,
        file: i32,
        offset: u64,
        data: &[u8],
    ) -> Result<bool, String> {
        let length = data.len() as u64;
        if length == 0
            || length > 64 << 10
            || !data.as_ptr().cast::<u32>().is_aligned()
            || (offset | length) & 3 != 0
            || offset.checked_add(length).is_none()
        {
            return Ok(false);
        }
        let Some((buffer, at)) = self.import_file(file, offset, length)? else {
            return Ok(false);
        };
        self.transfer_to_buffer(buffer, at, length, |device, commands| {
            // SAFETY: aligned, nonempty transfer within the imported range.
            unsafe { device.cmd_update_buffer(commands, buffer, at, data) };
        })?;
        self.graphics.guest_writes = true;
        Ok(true)
    }

    /// A barrier cannot order a counter whose resolve has not been
    /// recorded yet. Keep unrelated reports batched until their next use.
    fn buffer_write_commands(
        &mut self,
        buffer: vk::Buffer,
        at: u64,
        length: u64,
    ) -> Result<vk::CommandBuffer, String> {
        let commands = self.commands()?;
        if self
            .occlusion
            .as_ref()
            .is_some_and(|queries| queries.pending_overlaps(buffer, at, length))
        {
            self.end_condition();
            self.occlusion_resolve(commands);
        }
        Ok(commands)
    }

    fn fill_buffer(
        &mut self,
        buffer: vk::Buffer,
        at: u64,
        length: u64,
        value: u32,
    ) -> Result<(), String> {
        self.transfer_to_buffer(buffer, at, length, |device, commands| {
            // SAFETY: the caller supplies a live, word-aligned buffer range.
            unsafe { device.cmd_fill_buffer(commands, buffer, at, length, value) };
        })
    }

    fn transfer_to_buffer(
        &mut self,
        buffer: vk::Buffer,
        at: u64,
        length: u64,
        transfer: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), String> {
        let commands = self.buffer_write_commands(buffer, at, length)?;
        let before = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
        let after = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        // SAFETY: recording outside rendering; the buffer is live.
        unsafe {
            let device = &self.gpu.device;
            *self
                .stats
                .entry("stat: barriers in buffer transfers")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[before],
                &[],
                &[],
            );
            transfer(device, commands);
            *self
                .stats
                .entry("stat: barriers in buffer transfers")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[after],
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// Copy a range between distinct resident allocations without
    /// submitting or waiting for a host readback. Return the destination
    /// buffer for a subsequent indirect command.
    pub fn copy_resident_bytes(
        &mut self,
        source: u64,
        offset: u64,
        destination: u64,
        at: u64,
        length: u64,
    ) -> Result<vk::Buffer, String> {
        let &(buffer, _, size) = self.resident.get(&source).ok_or("no source mirror")?;
        let &(target, _, capacity) = self
            .resident
            .get(&destination)
            .ok_or("no destination mirror")?;
        if source == destination
            || length == 0
            || length > size.saturating_sub(offset)
            || length > capacity.saturating_sub(at)
        {
            return Err("invalid resident copy range".into());
        }
        self.prepare_report_inputs(std::iter::once((buffer, offset, length)))?;
        self.copy_to_resident(destination, at, buffer, offset, length)?;
        Ok(target)
    }

    /// Record a copy of `length` ring or resident bytes at `offset` of `source` into
    /// resident buffer `key` at `at`, ordered after earlier work.
    fn copy_to_resident(
        &mut self,
        key: u64,
        at: u64,
        source: vk::Buffer,
        offset: u64,
        length: u64,
    ) -> Result<(), String> {
        let &(buffer, _, size) = self.resident.get(&key).ok_or("no such resident buffer")?;
        let length = length.min(size.saturating_sub(at));
        if length == 0 {
            return Ok(());
        }
        let commands = self.buffer_write_commands(buffer, at, length)?;
        let before = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        let after = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        // SAFETY: recording outside rendering; both buffers are live.
        unsafe {
            let device = &self.gpu.device;
            *self
                .stats
                .entry("stat: barriers in copy_to_resident")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[before],
                &[],
                &[],
            );
            device.cmd_copy_buffer(
                commands,
                source,
                buffer,
                &[vk::BufferCopy {
                    src_offset: offset,
                    dst_offset: at,
                    size: length,
                }],
            );
            *self
                .stats
                .entry("stat: barriers in copy_to_resident")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[after],
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// Record a copy of `length` bytes of resident buffer `key` for the
    /// host: its token completes with the next flush (see
    /// `take_reads`).
    pub fn read_resident(&mut self, key: u64, at: u64, length: u64) -> Result<u64, String> {
        Ok(self.read_resident_ranges(key, &[(at, length)])?[0])
    }

    /// `read_resident` of several `(at, length)` ranges of buffer `key`,
    /// recorded as one copy (a frame's copy-back reads hundreds of small
    /// pieces of a pool). Submission makes the results visible to the
    /// host along with the other deferred reads. One token per range, in
    /// order.
    pub fn read_resident_ranges(
        &mut self,
        key: u64,
        ranges: &[(u64, u64)],
    ) -> Result<Vec<u64>, String> {
        let mut tokens = Vec::with_capacity(ranges.len());
        self.record_resident_reads(key, ranges, true, |renderer, base, _, _, batch| {
            let mut offset = base;
            for &(_, length) in batch {
                tokens.push(renderer.defer_ring_read(offset, length as usize));
                offset += length;
            }
        })?;
        Ok(tokens)
    }

    /// Read the requested ranges into tightly packed batches. Each token's
    /// bytes are the concatenation of the lengths at its input indices.
    pub fn read_packed_resident_ranges(
        &mut self,
        key: u64,
        ranges: &[(u64, u64)],
    ) -> Result<Vec<(u64, std::ops::Range<usize>)>, String> {
        let mut tokens = Vec::new();
        self.record_resident_reads(key, ranges, false, |renderer, base, total, first, batch| {
            let token = renderer.defer_ring_read(base, total as usize);
            tokens.push((token, first..first + batch.len()));
        })?;
        Ok(tokens)
    }

    fn record_resident_reads(
        &mut self,
        key: u64,
        ranges: &[(u64, u64)],
        clip: bool,
        mut read: impl FnMut(&mut Self, u64, u64, usize, &[(u64, u64)]),
    ) -> Result<(), String> {
        let &(buffer, _, size) = self.resident.get(&key).ok_or("no such resident buffer")?;
        let clipped;
        let ranges = if clip {
            clipped = ranges
                .iter()
                .map(|&(at, length)| (at, length.min(size.saturating_sub(at))))
                .collect::<Vec<_>>();
            clipped.as_slice()
        } else {
            if ranges
                .iter()
                .any(|&(at, length)| at > size || length > size - at)
            {
                return Err("resident read outside its buffer".into());
            }
            ranges
        };
        let mut first = 0;
        while first < ranges.len() {
            // As many ranges as one ring allocation holds (allocating them
            // one by one could flush the ring between them).
            let mut total = 0u64;
            let mut last = first;
            while last < ranges.len() {
                let length = ranges[last].1;
                if length > RING_SIZE {
                    return Err(format!("{length}-byte read exceeds the ring"));
                }
                if total + length > RING_SIZE {
                    break;
                }
                total += length;
                last += 1;
            }
            let (target, base) = self.ring_alloc(total, 16)?;
            let commands = self.commands()?;
            // Reports still pending are written first (they come before
            // this read in command order; the batch is otherwise resolved
            // only at submission, after the copy). A condition gating the
            // resolve's dispatch ends first; the next draw begins it again.
            self.end_condition();
            self.occlusion_resolve(commands);
            let mut copies = Vec::with_capacity(last - first);
            let mut offset = base;
            for &(at, length) in &ranges[first..last] {
                if length != 0 {
                    copies.push(vk::BufferCopy {
                        src_offset: at,
                        dst_offset: offset,
                        size: length,
                    });
                }
                offset += length;
            }
            if !copies.is_empty() {
                let before = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                self.stat("stat: barriers in read_resident", 1);
                // SAFETY: recording outside rendering; both buffers are live.
                unsafe {
                    let device = &self.gpu.device;
                    device.cmd_pipeline_barrier(
                        commands,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[before],
                        &[],
                        &[],
                    );
                    device.cmd_copy_buffer(commands, buffer, target, &copies);
                }
            }
            read(self, base, total, first, &ranges[first..last]);
            self.stat("stat: resident readback bytes", total);
            first = last;
        }
        Ok(())
    }

    /// Room for `size` bytes in the ring (flushing when it is full).
    fn ring_alloc(&mut self, size: u64, alignment: u64) -> Result<(vk::Buffer, u64), String> {
        if size > RING_SIZE {
            return Err(format!("{size}-byte read exceeds the ring"));
        }
        let offset = self.ring_place(size, alignment)?;
        Ok((self.slot.ring.buffer, offset))
    }

    /// Where `size` bytes at `alignment` go in the recorded slot's ring,
    /// sealing the slot (a flush) first when they would not fit.
    fn ring_place(&mut self, size: u64, alignment: u64) -> Result<u64, String> {
        if let Some(offset) = self.slot.ring_place(size, alignment) {
            return Ok(offset);
        }
        self.flush()?;
        self.slot
            .ring_place(size, alignment)
            .ok_or_else(|| format!("{size} bytes do not fit an empty ring"))
    }

    fn note_upload(&mut self, bytes: u64) {
        self.staged_uploads += 1;
        self.staged_upload_bytes += bytes;
    }

    pub(crate) fn ring_upload(
        &mut self,
        bytes: &[u8],
        alignment: u64,
    ) -> Result<(vk::Buffer, u64), String> {
        let size = bytes.len() as u64;
        if size > RING_SIZE {
            return Err(format!("{size}-byte upload exceeds the ring"));
        }
        let placed = if let Some(placed) = self.slot.upload(bytes, alignment) {
            placed
        } else {
            self.flush()?;
            self.slot
                .upload(bytes, alignment)
                .ok_or_else(|| format!("{size} bytes do not fit an empty ring"))?
        };
        self.note_upload(size);
        Ok(placed)
    }

    /// `ring_upload` of `size` bytes that `fill` writes in place in the
    /// ring (from guest memory, without a copy in between).
    pub(crate) fn ring_upload_with(
        &mut self,
        size: u64,
        alignment: u64,
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<(vk::Buffer, u64), String> {
        if size > RING_SIZE {
            return Err(format!("{size}-byte upload exceeds the ring"));
        }
        // `fill` runs once, in whichever slot takes the bytes.
        if !self.slot.ring_fits(size, alignment) {
            self.flush()?;
        }
        let placed = self
            .slot
            .upload_with(size, alignment, fill)?
            .ok_or_else(|| format!("{size} bytes do not fit an empty ring"))?;
        self.note_upload(size);
        Ok(placed)
    }

    /// Recheck the complete guest range before reusing an immutable upload.
    /// An exact length match preserves the descriptor's zero padding.
    pub(crate) fn upload_guest_uniform(
        &mut self,
        guest: u64,
        length: usize,
        read: &dyn Fn(u64, &mut [u8]) -> Result<(), String>,
        matches: Option<&dyn Fn(u64, &[u8]) -> bool>,
    ) -> Result<(vk::Buffer, u64, u64), String> {
        let range = descriptor_buffer_range(length);
        // Nearby bindings and different lengths at the same address can
        // displace one another. Mix both fields before choosing a candidate.
        let index = uniform_index(guest, length);
        let compare = matches.filter(|_| length != 0 && self.slot.ring.host_cached);
        if let Some(equal) = compare {
            let (address, size, offset) = self.slot.uniforms[index];
            if address == guest
                && size == length
                && equal(guest, self.slot.ring.slice_mut(offset as usize, length))
            {
                self.reused_uniform_bytes += range;
                return Ok((self.slot.ring.buffer, offset, range));
            }
        }
        let (buffer, offset) = self.ring_upload_with(range, 256, |ring| {
            let (data, padding) = ring.split_at_mut(length);
            if !data.is_empty() {
                read(guest, data)?;
            }
            padding.fill(0);
            Ok(())
        })?;
        // The upload can flush. Publish only in the slot it actually used.
        if compare.is_some() {
            self.slot.uniforms[index] = (guest, length, offset);
        }
        Ok((buffer, offset, range))
    }

    /// Upload a descriptor's bytes and initialize the rest of its range.
    pub(crate) fn ring_upload_padded(
        &mut self,
        bytes: &[u8],
    ) -> Result<(vk::Buffer, u64, u64), String> {
        let range = descriptor_buffer_range(bytes.len());
        let (buffer, offset) = if range == bytes.len() as u64 {
            self.ring_upload(bytes, 256)?
        } else {
            self.ring_upload_with(range, 256, |ring| {
                let (data, padding) = ring.split_at_mut(bytes.len());
                data.copy_from_slice(bytes);
                padding.fill(0);
                Ok(())
            })?
        };
        Ok((buffer, offset, range))
    }

    /// A storage array's length comes from its descriptor range. Keep the
    /// upload's zero-filled padding outside the bounds the shader sees.
    pub(crate) fn ring_upload_storage(
        &mut self,
        bytes: &[u8],
    ) -> Result<(vk::Buffer, u64, u64), String> {
        let (buffer, offset, padded) = self.ring_upload_padded(bytes)?;
        let range = if bytes.is_empty() {
            padded
        } else {
            bytes.len() as u64
        };
        self.check_storage_descriptor(offset, range)?;
        Ok((buffer, offset, range))
    }

    /// Make room, before recording one draw or dispatch, for `bytes` of
    /// ring uploads (alignment included) and one descriptor set holding
    /// `descriptors` of each pooled type, flushing first if either would
    /// overflow. A flush in the middle would reset the pool and the ring
    /// under the work being recorded (its set would be stale and its data
    /// overwritten).
    pub(crate) fn reserve(&mut self, bytes: u64, descriptors: [u32; 4]) -> Result<(), String> {
        // Room for the render condition's word too (`apply_condition`).
        let bytes = bytes + if self.condition.is_some() { 16 } else { 0 };
        if bytes > RING_SIZE {
            return Err(format!("{bytes} bytes of uploads exceed the ring"));
        }
        if !self.slot.holds(bytes, descriptors) {
            self.flush_async()?;
        }
        Ok(())
    }

    /// `length` bytes of the ring at `offset`, after the work writing them
    /// completed (flushed) and before the ring is reused.
    /// Read `length` ring bytes at `offset` once the recorded work has
    /// completed: returns a token `take_reads` answers after
    /// the next flush.
    pub(crate) fn defer_ring_read(&mut self, offset: u64, length: usize) -> u64 {
        let token = self.next_read_token;
        self.next_read_token += 1;
        self.slot.defer_read(token, offset, length);
        self.stat("stat: ring readback bytes", length as u64);
        token
    }

    /// Whether deferred reads wait for a flush.
    /// Whether deferred reads wait in either slot.
    pub fn reads_pending(&self) -> bool {
        !self.slot.pending_reads.is_empty()
            || self
                .spares
                .iter()
                .any(|spare| !spare.pending_reads.is_empty())
    }

    /// The completed deferred reads among `tokens`, by token; other
    /// readers' results stay for them.
    pub fn take_reads(&mut self, tokens: &[u64]) -> HashMap<u64, Vec<u8>> {
        let (Some(&first), Some(&last)) = (tokens.first(), tokens.last()) else {
            return HashMap::new();
        };
        // Readback batches usually request consecutive tokens.
        let contiguous = tokens
            .windows(2)
            .all(|pair| pair[0].checked_add(1) == Some(pair[1]));
        let sparse = (!contiguous).then(|| tokens.iter().copied().collect::<FastSet<_>>());
        let mut reads = HashMap::with_capacity(tokens.len().min(self.completed_reads.len()));
        self.completed_reads.retain_mut(|(token, bytes)| {
            let wanted = match &sparse {
                Some(tokens) => tokens.contains(token),
                None => (first..=last).contains(token),
            };
            if wanted {
                reads.insert(*token, std::mem::take(bytes));
            }
            !wanted
        });
        reads
    }

    pub(crate) fn ring_read(&self, offset: u64, length: usize) -> Vec<u8> {
        assert!(offset + length as u64 <= self.slot.ring.size);
        // SAFETY: in bounds of the mapped ring; the GPU work has completed.
        unsafe { std::slice::from_raw_parts(self.slot.ring.mapped.add(offset as usize), length) }
            .to_vec()
    }

    #[cfg(test)]
    pub(crate) fn simulate_full_descriptor_pool(&mut self) {
        self.slot.fail_next_set = true;
    }

    #[cfg(test)]
    pub(crate) fn descriptor_usage(&self) -> (u32, [u32; 4]) {
        (self.slot.sets_used, self.slot.descriptors_used)
    }

    /// Charge only allocated sets to the slot that actually provides them.
    /// A draw can reserve space and then reuse a previous dynamic set.
    pub(crate) fn descriptor_set(
        &mut self,
        layout: vk::DescriptorSetLayout,
        descriptors: [u32; 4],
    ) -> Result<vk::DescriptorSet, String> {
        if let Some(set) = self.slot.allocate_set(&self.gpu.device, layout)? {
            self.slot.count_set(descriptors);
            return Ok(set);
        }
        // A graphics draw has already written uniforms to the current
        // ring. Flushing here could overwrite them and invalidate earlier
        // sets. Replace only the pool and keep both alive for this batch.
        if self.slot.retired_descriptor_pool.is_some() {
            return Err("vkAllocateDescriptorSets: replacement pool exhausted".into());
        }
        let replacement = create_descriptor_pool(&self.gpu.device)?;
        self.slot.retired_descriptor_pool = Some(std::mem::replace(
            &mut self.slot.descriptor_pool,
            replacement,
        ));
        *self
            .stats
            .entry("stat: descriptor pool full mid-draw")
            .or_default() += 1;
        let set = self
            .slot
            .allocate_set(&self.gpu.device, layout)?
            .ok_or_else(|| "vkAllocateDescriptorSets: an empty pool is full".to_string())?;
        self.slot.count_set(descriptors);
        Ok(set)
    }

    /// The image view a texture binding of the shader's `texture_type`
    /// (the recompiler's TextureType: 1D, 1D array, 2D, 2D array, 3D, cube,
    /// cube array, buffer, rectangle) samples, uploading a guest texture
    /// when its generation changed.
    /// `texture_view` with `components` applied (a texture view's swizzle)
    /// and, when it is the image's sRGB twin, `format` (a texture view's
    /// format: sRGB decoding of a UNORM texture, or none of an sRGB one).
    pub(crate) fn texture_view_swizzled(
        &mut self,
        source: &crate::draw::TextureSource,
        texture_type: u32,
        sampler: &crate::draw::Sampler,
    ) -> Result<vk::ImageView, String> {
        let (components, format) = (sampler.components, sampler.format);
        let plain = self.texture_view_with_layers(source, texture_type, sampler.view_layers)?;
        let plain = match sampler.view_levels {
            Some((base, count)) => self.level_view_of(plain, base, count)?,
            None => plain,
        };
        let swizzle = [components.r, components.g, components.b, components.a];
        let identity = swizzle
            .into_iter()
            .all(|part| part == vk::ComponentSwizzle::IDENTITY);
        if identity && format.is_none() {
            return Ok(plain);
        }
        let Some(info) = self.view_infos.get(&plain).copied() else {
            return Ok(plain);
        };
        let format = format
            .filter(|format| srgb_twin(info.format) == Some(*format))
            .unwrap_or(info.format);
        if identity && format == info.format {
            return Ok(plain);
        }
        let cache = (
            info.image,
            ExtraView::Swizzled {
                source: plain,
                format,
                components: swizzle,
            },
        );
        if let Some(view) = self.extra_view(&cache) {
            return Ok(view);
        }
        // A twin-format view samples only (an sRGB format has no storage
        // use its image may have).
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let mut create = vk::ImageViewCreateInfo::default()
            .image(info.image)
            .view_type(info.view_type)
            .format(format)
            .components(components)
            .subresource_range(info.range);
        if format != info.format {
            create = create.push_next(&mut usage);
        }
        // SAFETY: the image is live; the view is destroyed with it.
        let view = unsafe { self.gpu.device.create_image_view(&create, None) }
            .map_err(vk_error("vkCreateImageView"))?;
        self.add_extra_view(cache, view);
        self.note_view(view, ViewInfo::of(&create));
        Ok(view)
    }

    /// A view of levels `base`.. (`count` of them) of what `view` shows,
    /// as an NVN texture view selecting them: its level 0 is `base`.
    fn level_view_of(
        &mut self,
        view: vk::ImageView,
        base: u32,
        count: u32,
    ) -> Result<vk::ImageView, String> {
        let Some(info) = self.view_infos.get(&view).copied() else {
            return Ok(view);
        };
        let levels = info.range.level_count.max(1);
        let base = base.min(levels - 1);
        let count = if count == 0 {
            levels - base
        } else {
            count.min(levels - base)
        };
        if base == 0 && count == levels {
            return Ok(view);
        }
        let cache = (
            info.image,
            ExtraView::RelativeLevels {
                source: view,
                base,
                count,
            },
        );
        if let Some(existing) = self.extra_view(&cache) {
            return Ok(existing);
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let create = vk::ImageViewCreateInfo::default()
            .image(info.image)
            .view_type(info.view_type)
            .format(info.format)
            .subresource_range(vk::ImageSubresourceRange {
                base_mip_level: info.range.base_mip_level + base,
                level_count: count,
                ..info.range
            })
            .push_next(&mut usage);
        // SAFETY: the image is live; the view is destroyed with it.
        let selected = unsafe { self.gpu.device.create_image_view(&create, None) }
            .map_err(vk_error("vkCreateImageView"))?;
        self.add_extra_view(cache, selected);
        self.note_view(selected, ViewInfo::of(&create));
        Ok(selected)
    }

    /// Note how a new target's own views were made (see `view_infos`).
    fn register_views(&mut self, target: &Target) {
        let mut range = vk::ImageSubresourceRange {
            level_count: target.levels,
            layer_count: target.shape.layers(),
            ..range(target.format)
        };
        let info = ViewInfo {
            image: target.image,
            view_type: own_view_type(target.shape),
            format: target.format,
            range,
        };
        self.note_view(target.view, info);
        if has_stencil(target.format) {
            range.aspect_mask = vk::ImageAspectFlags::DEPTH;
        }
        self.note_view(target.sampled_view, ViewInfo { range, ..info });
    }

    fn note_view(&mut self, view: vk::ImageView, info: ViewInfo) {
        self.view_infos.insert(view, info);
        let views = self.image_views.entry(info.image).or_default();
        if !views.contains(&view) {
            views.push(view);
        }
    }

    fn extra_view(&self, (image, kind): &(vk::Image, ExtraView)) -> Option<vk::ImageView> {
        self.extra_views.get(image)?.get(kind).copied()
    }

    fn add_extra_view(&mut self, (image, kind): (vk::Image, ExtraView), view: vk::ImageView) {
        self.extra_views
            .entry(image)
            .or_default()
            .insert(kind, view);
    }

    pub(crate) fn texture_view(
        &mut self,
        source: &crate::draw::TextureSource,
        texture_type: u32,
    ) -> Result<vk::ImageView, String> {
        self.texture_view_with_layers(source, texture_type, None)
    }

    fn texture_view_with_layers(
        &mut self,
        source: &crate::draw::TextureSource,
        texture_type: u32,
        layer_range: Option<(u32, u32)>,
    ) -> Result<vk::ImageView, String> {
        use crate::draw::{ImageShape, TextureSource};
        if let TextureSource::Target(key) | TextureSource::TargetView { key, .. } = source {
            self.cancel_target_archive(*key);
            self.restore_archived_target(*key)?;
        }
        // Incompatible image dimensions need separate uploads: a row of
        // a 2D image as 1D, a flat image as one 3D slice, or the slices of
        // level 0 of a volume as 2D array layers.
        if let TextureSource::Upload {
            key,
            height,
            shape,
            format,
            levels,
            ..
        } = source
            && !block_compressed(*format)
        {
            let alias = match *shape {
                ImageShape::D2 { layers } if matches!(texture_type, 0 | 1) => {
                    Some((key ^ ROW_UPLOAD_BIT, 1, ImageShape::D1 { layers }))
                }
                ImageShape::D2 { layers: 1 } if texture_type == 4 => Some((
                    key ^ FLAT_VOLUME_UPLOAD_BIT,
                    *height,
                    ImageShape::D3 { depth: 1 },
                )),
                ImageShape::D3 { depth } if depth > 0 && matches!(texture_type, 2 | 3) => {
                    levels.iter().any(|region| region.level == 0).then_some((
                        key ^ VOLUME_ARRAY_UPLOAD_BIT,
                        *height,
                        ImageShape::D2 { layers: depth },
                    ))
                }
                _ => None,
            };
            if let Some((alias, alias_height, alias_shape)) = alias {
                let revision = source.revision();
                let current = self
                    .alias_sources
                    .get(&alias)
                    .is_some_and(|cached| cached.matches(revision));
                // The alias already holds this generation. The source's
                // texels may have been released after its own upload.
                let mut source = if current {
                    source.clone()
                } else {
                    self.with_texels(source)?
                };
                let TextureSource::Upload {
                    key,
                    height,
                    shape,
                    texels,
                    levels,
                    ..
                } = &mut source
                else {
                    unreachable!("with_texels preserves an upload source");
                };
                *key = alias;
                *height = alias_height;
                *shape = alias_shape;
                if current {
                    *levels = self.upload_layouts[&alias].1.clone();
                } else {
                    match alias_shape {
                        ImageShape::D1 { .. } => {
                            *levels = levels
                                .iter()
                                .map(|region| crate::draw::UploadRegion {
                                    height: 1,
                                    ..*region
                                })
                                .collect();
                        }
                        ImageShape::D2 { layers } => {
                            let base = levels
                                .iter()
                                .find(|region| region.level == 0)
                                .copied()
                                .expect("the volume has level 0");
                            let end = levels
                                .iter()
                                .map(|region| region.offset)
                                .filter(|&offset| offset > base.offset)
                                .min()
                                .unwrap_or(texels.len() as u64);
                            let slice = (end - base.offset) / u64::from(layers);
                            *levels = (0..layers)
                                .map(|layer| crate::draw::UploadRegion {
                                    layer,
                                    depth: 1,
                                    offset: base.offset + u64::from(layer) * slice,
                                    ..base
                                })
                                .collect();
                        }
                        _ => {}
                    }
                }
                let view = self.texture_view_with_layers(&source, texture_type, layer_range)?;
                if !current {
                    self.alias_sources.insert(alias, revision.retained());
                }
                return Ok(view);
            }
        }
        // A view of some mip levels and/or array layers (cube faces) of a
        // render target.
        if let TextureSource::TargetView {
            key,
            base_level,
            level_count,
            base_layer,
            layer_count,
        } = *source
        {
            let whole = TextureSource::Target(key);
            let Some(target) = self.targets.get(&key) else {
                return Err("sampled target does not exist".into());
            };
            let base_level = base_level.min(target.levels - 1);
            let level_count = if level_count == 0 {
                target.levels - base_level
            } else {
                level_count.min(target.levels - base_level)
            };
            let layers = target.shape.layers();
            let base_layer = base_layer.min(layers - 1);
            let layer_count = if layer_count == 0 {
                layers - base_layer
            } else {
                layer_count.min(layers - base_layer)
            };
            let layered = matches!(
                target.shape,
                ImageShape::D2 { .. } | ImageShape::Cube { .. }
            );
            let cube = matches!(target.shape, ImageShape::Cube { .. });
            let one_dimensional = matches!(target.shape, ImageShape::D1 { .. });
            // The binding's view type over the selected range, when the
            // range can hold it.
            let view = match texture_type {
                0 if one_dimensional => Some((vk::ImageViewType::TYPE_1D, 1)),
                1 if one_dimensional => Some((vk::ImageViewType::TYPE_1D_ARRAY, layer_count)),
                2 | 8 if layered => Some((vk::ImageViewType::TYPE_2D, 1)),
                3 if layered => Some((vk::ImageViewType::TYPE_2D_ARRAY, layer_count)),
                4 if matches!(target.shape, ImageShape::D3 { .. }) => {
                    Some((vk::ImageViewType::TYPE_3D, 1))
                }
                5 if cube && layer_count >= 6 => Some((vk::ImageViewType::CUBE, 6)),
                6 if cube && layer_count >= 6 => {
                    Some((vk::ImageViewType::CUBE_ARRAY, layer_count / 6 * 6))
                }
                _ => None,
            };
            let Some((view_type, layer_count)) = view else {
                return self.texture_view(&whole, texture_type);
            };
            if (base_level, level_count, base_layer, layer_count) == (0, target.levels, 0, layers)
                && view_type == own_view_type(target.shape)
            {
                return self.texture_view(&whole, texture_type);
            }
            self.transition(key, vk::ImageLayout::GENERAL)?;
            let target = &self.targets[&key];
            return self.sampled_range_view(ViewInfo {
                image: target.image,
                view_type,
                format: target.format,
                range: vk::ImageSubresourceRange {
                    base_mip_level: base_level,
                    level_count,
                    base_array_layer: base_layer,
                    layer_count,
                    ..range(target.format)
                },
            });
        }
        // A 3D binding of a 2D render target: the application renders a 3D
        // colour lookup table slice by slice, which 2D targets do not hold
        // yet. An identity table of the same size (neutral grading) stands
        // in (an approximation).
        if let TextureSource::Target(key) = source {
            let flat = self.targets.get(key).is_some_and(|target| {
                matches!(target.shape, ImageShape::D2 { .. }) && target.width == target.height
            });
            if texture_type == 4 && flat {
                let size = self.targets[key].width.clamp(2, 64);
                let identity_key = u64::MAX - u64::from(size);
                let shape = ImageShape::D3 { depth: size };
                let format = vk::Format::R8G8B8A8_UNORM;
                if let Some((0, target)) = self.uploads.get(&identity_key)
                    && (target.width, target.height, target.shape, target.format)
                        == (size, size, shape, format)
                {
                    return Ok(target.sampled_view);
                }
                let texels: Vec<u8> = (0..size * size * size)
                    .flat_map(|index| {
                        let channel = |value: u32| (value * 255 / (size - 1)) as u8;
                        [
                            channel(index % size),
                            channel(index / size % size),
                            channel(index / (size * size)),
                            255,
                        ]
                    })
                    .collect();
                let identity = TextureSource::Upload {
                    key: identity_key,
                    generation: 0,
                    width: size,
                    height: size,
                    shape,
                    format,
                    texels: std::sync::Arc::new(texels),
                    levels: vec![crate::draw::UploadRegion {
                        level: 0,
                        layer: 0,
                        width: size,
                        height: size,
                        depth: size,
                        offset: 0,
                    }]
                    .into(),
                };
                return self.texture_view(&identity, texture_type);
            }
        }
        // A volume target read by a 2D or 2D-array binding: the device
        // samples no 2D view of a 3D image, so its slices are copied into a
        // 2D array beside it (refreshed at each such binding) and that is
        // sampled: a 2D read of a volume reads slice 0, as the hardware's.
        if let TextureSource::Target(key) | TextureSource::TargetView { key, .. } = source
            && matches!(texture_type, 2 | 3)
            && let Some(&Target {
                width,
                height,
                format,
                shape: ImageShape::D3 { depth },
                ..
            }) = self.targets.get(key)
        {
            let alias = key ^ 1 << 61;
            self.volume_as_layers(*key, alias, width, height, depth, format)?;
            return self.texture_view(&TextureSource::Target(alias), texture_type);
        }
        let (key, target, kind) = match source {
            TextureSource::Null => return self.null_view(),
            TextureSource::Target(key) | TextureSource::TargetView { key, .. } => {
                self.transition(*key, vk::ImageLayout::GENERAL)?;
                (
                    *key,
                    self.targets
                        .get(key)
                        .ok_or("sampled target does not exist")?,
                    "render target",
                )
            }
            TextureSource::Upload { key, .. } => {
                self.upload(source)?;
                (*key, &self.uploads[key].1, "upload")
            }
        };
        let wanted = match texture_type {
            0 => vk::ImageViewType::TYPE_1D,
            1 => vk::ImageViewType::TYPE_1D_ARRAY,
            3 => vk::ImageViewType::TYPE_2D_ARRAY,
            4 => vk::ImageViewType::TYPE_3D,
            5 => vk::ImageViewType::CUBE,
            6 => vk::ImageViewType::CUBE_ARRAY,
            _ => vk::ImageViewType::TYPE_2D,
        };
        if wanted == own_view_type(target.shape) && layer_range.is_none() {
            return Ok(target.sampled_view);
        }
        let layers = target.shape.layers();
        let (base_layer, count) = layer_range.unwrap_or_default();
        let remaining = layers
            .checked_sub(base_layer)
            .filter(|&remaining| remaining != 0)
            .ok_or_else(|| format!("texture {key:x} has no layer {base_layer}"))?;
        let selected = if count == 0 {
            remaining
        } else {
            count.min(remaining)
        };
        let layer_count = match (wanted, target.shape) {
            (vk::ImageViewType::TYPE_1D, ImageShape::D1 { .. })
            | (vk::ImageViewType::TYPE_2D, ImageShape::D2 { .. } | ImageShape::Cube { .. })
            | (vk::ImageViewType::TYPE_3D, ImageShape::D3 { .. }) => 1,
            (vk::ImageViewType::TYPE_1D_ARRAY, ImageShape::D1 { .. })
            | (vk::ImageViewType::TYPE_2D_ARRAY, ImageShape::D2 { .. } | ImageShape::Cube { .. }) => {
                selected
            }
            (vk::ImageViewType::CUBE, ImageShape::Cube { .. }) if selected >= 6 => 6,
            (vk::ImageViewType::CUBE_ARRAY, ImageShape::Cube { .. })
                if selected.is_multiple_of(6) =>
            {
                selected
            }
            _ => {
                return Err(format!(
                    "a {wanted:?} binding samples {kind} {key:x}, a {:?} image",
                    target.shape
                ));
            }
        };
        if wanted == own_view_type(target.shape) && (base_layer, layer_count) == (0, layers) {
            return Ok(target.sampled_view);
        }
        self.sampled_range_view(ViewInfo {
            image: target.image,
            view_type: wanted,
            format: target.format,
            range: vk::ImageSubresourceRange {
                level_count: target.levels,
                base_array_layer: base_layer,
                layer_count,
                ..range(target.format)
            },
        })
    }

    /// Read-only view of the selected mips and layers of a live image.
    fn sampled_range_view(&mut self, mut view: ViewInfo) -> Result<vk::ImageView, String> {
        let cache = (
            view.image,
            ExtraView::SampledRange {
                view_type: view.view_type,
                base_level: view.range.base_mip_level,
                level_count: view.range.level_count,
                base_layer: view.range.base_array_layer,
                layer_count: view.range.layer_count,
            },
        );
        if let Some(existing) = self.extra_view(&cache) {
            return Ok(existing);
        }
        if has_stencil(view.format) {
            view.range.aspect_mask = vk::ImageAspectFlags::DEPTH;
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let info = vk::ImageViewCreateInfo::default()
            .image(view.image)
            .view_type(view.view_type)
            .format(view.format)
            .subresource_range(view.range)
            .push_next(&mut usage);
        // SAFETY: the image is live; the view is destroyed with it.
        let view = unsafe { self.gpu.device.create_image_view(&info, None) }
            .map_err(vk_error("vkCreateImageView"))?;
        self.add_extra_view(cache, view);
        self.note_view(view, ViewInfo::of(&info));
        Ok(view)
    }

    /// Upload a guest texture when it is new or its generation changed.
    fn upload(&mut self, source: &crate::draw::TextureSource) -> Result<(), String> {
        self.upload_contents(source, None)
    }

    /// Whether a first upload is larger than the ring and can split into
    /// whole subresources that each fit into the ring.
    pub fn can_generate_upload(&self, key: u64, size: usize, largest_region: usize) -> bool {
        size as u64 > RING_SIZE
            && size as u64 <= MAX_UPLOAD_BYTES
            && largest_region as u64 <= RING_SIZE
            && !self.uploads.contains_key(&key)
    }

    /// A tightly packed single-plane 2D mip can also stream when only a band of
    /// source-block rows fits the ring. The widest mip sets the row limit.
    pub fn can_generate_upload_bands(
        &self,
        key: u64,
        size: usize,
        [width, height]: [u32; 2],
        format: vk::Format,
        row_alignment: u32,
    ) -> bool {
        let bytes = u64::from(single_plane_bytes(format));
        let rows = u64::from(height).min(16 * u64::from(row_alignment));
        let batch = (u64::from(width) * bytes).saturating_mul(rows);
        bytes.is_power_of_two()
            && batch != 0
            && self.can_generate_upload(key, size, usize::try_from(batch).unwrap_or(usize::MAX))
    }

    /// A first upload, with source bytes generated into successive ring
    /// chunks. A chunk always holds complete subresources at their offsets.
    pub fn upload_generated(
        &mut self,
        source: &crate::draw::TextureSource,
        size: usize,
        mut fill: impl FnMut(u64, &mut [u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        self.upload_contents(
            source,
            Some(GeneratedTextureUpload {
                size,
                row_alignment: None,
                fill: &mut |bands, output| fill(bands[0].0.offset, output),
            }),
        )
    }

    /// Generate complete layers and aligned bands of larger single-plane 2D mips
    /// directly in the staging ring. Band offsets refer to the original layout.
    pub fn upload_generated_bands(
        &mut self,
        source: &crate::draw::TextureSource,
        size: usize,
        row_alignment: u32,
        mut fill: impl FnMut(&[UploadBand], &mut [u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        self.upload_contents(
            source,
            Some(GeneratedTextureUpload {
                size,
                row_alignment: Some(row_alignment),
                fill: &mut fill,
            }),
        )
    }

    fn upload_contents(
        &mut self,
        source: &crate::draw::TextureSource,
        mut generated: Option<GeneratedTextureUpload<'_>>,
    ) -> Result<(), String> {
        let crate::draw::TextureSource::Upload {
            key,
            generation,
            width,
            height,
            shape,
            format,
            texels,
            levels,
        } = source
        else {
            return Ok(());
        };
        if self.has_upload_source(source) {
            return Ok(());
        }
        if generated.is_some() && (self.uploads.contains_key(key) || levels.is_empty()) {
            return Err("a generated upload needs an unused key and subresource layout".into());
        }
        if generated.is_none() && texels.is_empty() && !levels.is_empty() {
            return Err(format!(
                "upload {key:#x}: texels released without a current image"
            ));
        }
        let size = generated
            .as_ref()
            .map_or(texels.len(), |generated| generated.size);
        if has_stencil(*format)
            && (levels.is_empty()
                || levels.iter().any(|region| {
                    !region.offset.is_multiple_of(4)
                        || u64::from(region.width)
                            .checked_mul(u64::from(region.height))
                            .and_then(|texels| texels.checked_mul(u64::from(region.depth)))
                            .and_then(|texels| texels.checked_mul(5))
                            .and_then(|length| region.offset.checked_add(length))
                            .is_none_or(|end| end > size as u64)
                }))
        {
            return Err("depth-stencil upload does not contain both planes".into());
        }
        let level_count = levels
            .iter()
            .map(|region| region.level + 1)
            .max()
            .unwrap_or(1);
        // A texture whose contents change keeps its image when its shape
        // does (each movie picture): the new texels are copied over the
        // old, ordered after the work that read them, with no flush and no
        // new allocation. Another shape retires the old image, freed once
        // the work submitted so far has completed.
        let reusing = self.uploads.get(key).is_some_and(|(_, old)| {
            (old.width, old.height, old.format, old.shape) == (*width, *height, *format, *shape)
                && old.levels == level_count
        });
        // A guest texture's upload never needs more than this: a larger one
        // means a misread size, shape or format, which stops the run with
        // the texture's description instead of exhausting memory.
        if size as u64 > MAX_UPLOAD_BYTES {
            let message = format!(
                "upload {key:#x}: {width}x{height} {shape:?} {format:?}, {level_count} levels, is {} MiB, over the {} MiB limit",
                size >> 20,
                MAX_UPLOAD_BYTES >> 20
            );
            self.fatal = Some(message.clone());
            return Err(message);
        }
        // Each region's bytes: up to the next region's offset, the last to
        // the end.
        let mut by_offset: Vec<_> = levels.iter().map(|region| (*region, 0)).collect();
        by_offset.sort_by_key(|(region, _)| region.offset);
        if size as u64 > RING_SIZE
            && let Some(alignment) = generated
                .as_ref()
                .map_or(Some(1), |upload| upload.row_alignment)
        {
            split_large_upload_rows(&mut by_offset, size as u64, *format, alignment);
        }
        if generated.is_some()
            && (by_offset
                .first()
                .is_none_or(|(region, _)| region.offset != 0)
                || by_offset
                    .last()
                    .is_none_or(|(region, _)| region.offset >= size as u64)
                || by_offset
                    .windows(2)
                    .any(|pair| pair[0].0.offset == pair[1].0.offset))
        {
            return Err("invalid offsets for generated texture upload".into());
        }
        let region_bytes = |index: usize| {
            by_offset
                .get(index + 1)
                .map_or(size as u64, |(next, _)| next.offset)
                - by_offset[index].0.offset
        };
        // An upload larger than the ring (a big ASTC array decoded to
        // RGBA8) whose regions each fit goes through the ring a batch of
        // regions at a time, with no staging buffer of its own (two of
        // 852 MiB pushed host memory past its limit).
        let chunked = (generated.is_some() || size as u64 > RING_SIZE)
            && (0..by_offset.len()).all(|index| region_bytes(index) <= RING_SIZE);
        if generated.is_some() && !chunked {
            return Err("a generated upload region exceeds the ring".into());
        }
        let big = size as u64 > RING_SIZE;
        if big || Self::labelling() {
            let text = format!(
                "present - upload {key:#x} {width}x{height} {shape:?} {format:?} levels {level_count} bytes {} chunked {chunked} reused {}",
                size, reusing
            );
            if big {
                eprintln!("gpu: {}", &text[10..]);
            }
            if Self::labelling() {
                self.label(text);
            }
        }
        // The texels are staged before the image exists, so a failure
        // leaves nothing behind. Other uploads larger than the ring get a
        // staging buffer of their own, destroyed with the submission's
        // retired buffers.
        let (buffer, offset) = if chunked {
            (vk::Buffer::null(), 0)
        } else if texels.len() as u64 > RING_SIZE {
            let staging =
                self.host_buffer(texels.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC)?;
            staging.write(0, texels);
            let buffer = staging.buffer;
            self.slot
                .retired_texel_buffers
                .push((staging, vk::BufferView::null()));
            (buffer, 0)
        } else {
            self.ring_upload(texels, 16)?
        };
        let commands = self.commands()?;
        // Keep the old image available until staging succeeds. If the shape
        // changes, it can also remain available while the new image is filled.
        let mut target = if reusing {
            self.texture_epoch += 1;
            self.alias_sources.remove(key);
            self.uploads.remove(key).expect("matching image above").1
        } else {
            self.create_shaped_image(
                *width,
                *height,
                *shape,
                *format,
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC,
                level_count,
            )?
        };
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(if reusing {
                vk::AccessFlags::SHADER_READ
            } else {
                vk::AccessFlags::empty()
            })
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(target.image)
            .subresource_range(vk::ImageSubresourceRange {
                level_count: target.levels,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
                ..range(*format)
            });
        let after = vk::ImageMemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ,
            old_layout: vk::ImageLayout::GENERAL,
            ..barrier
        };
        // Levels the image cannot hold (create_shaped_image clamps) are
        // not copied.
        let copies: Vec<vk::BufferImageCopy> = by_offset
            .iter()
            .filter(|(region, _)| region.level < target.levels && region.layer < shape.layers())
            .flat_map(|(region, y)| {
                upload_copies(region, *format, offset).map(|copy| vk::BufferImageCopy {
                    image_offset: vk::Offset3D {
                        y: *y as i32,
                        ..Default::default()
                    },
                    ..copy
                })
            })
            .collect();
        // SAFETY: recording; the image and ring are live.
        unsafe {
            let device = &self.gpu.device;
            // A reused image: after every earlier read of it.
            *self.stats.entry("stat: barriers in upload").or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                if reusing {
                    vk::PipelineStageFlags::ALL_COMMANDS
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                },
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            if !chunked {
                device.cmd_copy_buffer_to_image(
                    commands,
                    buffer,
                    target.image,
                    vk::ImageLayout::GENERAL,
                    &copies,
                );
            }
        }
        let result = (|| {
            if chunked {
                // Batches of consecutive regions that fill the ring; a batch
                // may flush first (the barrier above is then submitted before
                // its copies).
                let mut start = 0;
                while start < by_offset.len() {
                    let mut end = start;
                    let mut bytes = 0;
                    while end < by_offset.len() && bytes + region_bytes(end) <= RING_SIZE {
                        bytes += region_bytes(end);
                        end += 1;
                    }
                    let first = by_offset[start].0.offset;
                    let (ring, at) = if let Some(generated) = generated.as_mut() {
                        self.ring_upload_with(bytes, 16, |output| {
                            (generated.fill)(&by_offset[start..end], output)
                        })?
                    } else {
                        self.ring_upload(&texels[first as usize..(first + bytes) as usize], 16)?
                    };
                    let batch: Vec<vk::BufferImageCopy> = copies
                        .iter()
                        .filter(|copy| {
                            let source = copy.buffer_offset - offset;
                            source >= first && source < first + bytes
                        })
                        .map(|copy| vk::BufferImageCopy {
                            buffer_offset: at + (copy.buffer_offset - offset - first),
                            ..*copy
                        })
                        .collect();
                    let commands = self.commands()?;
                    // SAFETY: recording; the image and ring are live.
                    unsafe {
                        self.gpu.device.cmd_copy_buffer_to_image(
                            commands,
                            ring,
                            target.image,
                            vk::ImageLayout::GENERAL,
                            &batch,
                        );
                    }
                    start = end;
                }
            }
            let commands = self.commands()?;
            // SAFETY: recording; the image is live.
            unsafe {
                *self.stats.entry("stat: barriers in upload").or_default() += 1;
                self.gpu.device.cmd_pipeline_barrier(
                    commands,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_GRAPHICS
                        | vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[after],
                );
            }
            Ok(())
        })();
        if let Err(error) = result {
            self.retire_image(target);
            return Err(error);
        }
        target.layout = vk::ImageLayout::GENERAL;
        if !reusing {
            self.register_views(&target);
        }
        if let Some((_, previous)) = self.uploads.insert(*key, (*generation, target)) {
            self.texture_epoch += 1;
            self.alias_sources.remove(key);
            self.retire_image(previous);
        }
        self.upload_layouts
            .insert(*key, (size as u64, levels.clone()));
        Ok(())
    }

    /// Whether upload `key` holds its texels at `generation` (its image
    /// was made from them).
    pub fn has_upload(&self, key: u64, generation: u64) -> bool {
        self.uploads
            .get(&key)
            .is_some_and(|(uploaded, _)| *uploaded == generation)
    }

    /// A resident image can supply this upload's contents without CPU texels.
    pub fn has_upload_source(&self, source: &crate::draw::TextureSource) -> bool {
        self.resident_upload_length(source).is_some()
    }

    fn resident_upload_length(&self, source: &crate::draw::TextureSource) -> Option<u64> {
        let crate::draw::TextureSource::Upload {
            key,
            generation,
            width,
            height,
            format,
            shape,
            levels,
            ..
        } = source
        else {
            return None;
        };
        let (uploaded, target) = self.uploads.get(key)?;
        let (length, resident) = self.upload_layouts.get(key)?;
        (uploaded == generation
            && (target.width, target.height, target.format, target.shape)
                == (*width, *height, *format, *shape)
            && (std::sync::Arc::ptr_eq(levels, resident) || levels == resident))
            .then_some(*length)
    }

    /// `source` with its texels: when the caller released them (an
    /// upload source with no texels, its image current), they are read
    /// back from the upload's image, region by region at the offsets
    /// they were uploaded from.
    pub(crate) fn with_texels(
        &mut self,
        source: &crate::draw::TextureSource,
    ) -> Result<crate::draw::TextureSource, String> {
        let crate::draw::TextureSource::Upload {
            key,
            texels,
            levels,
            ..
        } = source
        else {
            return Ok(source.clone());
        };
        if !texels.is_empty() {
            return Ok(source.clone());
        }
        let length = self
            .resident_upload_length(source)
            .ok_or_else(|| format!("upload {key:#x}: texels released and no current image"))?;
        if length == 0 {
            return Ok(source.clone());
        }
        let (image, image_levels, image_layers, format) = {
            let (_, target) = &self.uploads[key];
            (
                target.image,
                target.levels,
                target.shape.layers(),
                target.format,
            )
        };
        let buffer = self.host_buffer(length.max(16), vk::BufferUsageFlags::TRANSFER_DST)?;
        let copies: Vec<vk::BufferImageCopy> = levels
            .iter()
            .filter(|region| region.level < image_levels && region.layer < image_layers)
            .flat_map(|region| upload_copies(region, format, 0))
            .collect();
        if length > RING_SIZE {
            eprintln!("gpu: with_texels {key:#x} reads back {length} bytes");
        }
        if Self::labelling() {
            self.label(format!("present - with_texels {key:#x} bytes {length}"));
        }
        let commands = self.commands()?;
        // SAFETY: recording; the upload image is live, in GENERAL layout
        // and made with TRANSFER_SRC; the buffer holds every region.
        unsafe {
            let device = &self.gpu.device;
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            *self
                .stats
                .entry("stat: barriers in with_texels")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            device.cmd_copy_image_to_buffer(
                commands,
                image,
                vk::ImageLayout::GENERAL,
                buffer.buffer,
                &copies,
            );
        }
        self.flush()?;
        // SAFETY: in bounds; the copy has completed.
        let bytes =
            unsafe { std::slice::from_raw_parts(buffer.mapped.cast::<u8>(), length as usize) }
                .to_vec();
        buffer.destroy(self.device());
        let mut filled = source.clone();
        if let crate::draw::TextureSource::Upload { texels, .. } = &mut filled {
            *texels = std::sync::Arc::new(bytes);
        }
        Ok(filled)
    }

    /// Check the final sampled view, including format reinterpretation. Pool
    /// descriptors resolve a sampler independently of the images paired with it.
    pub(crate) fn check_sampler_view(
        &mut self,
        sampler: &crate::draw::Sampler,
        view: vk::ImageView,
    ) -> Result<(), String> {
        if effective_reduction(sampler) == vk::SamplerReductionMode::WEIGHTED_AVERAGE {
            return Ok(());
        }
        let info = self
            .view_infos
            .get(&view)
            .ok_or("unknown min/max sampler view")?;
        let format = info.format;
        let supported = self.filter_minmax_formats.entry(format).or_insert_with(|| {
            // SAFETY: this instance owns the live physical device.
            unsafe {
                self.gpu
                    .instance
                    .get_physical_device_format_properties(self.gpu.physical, format)
            }
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX)
        });
        if !*supported
            || info
                .range
                .aspect_mask
                .contains(vk::ImageAspectFlags::STENCIL)
        {
            return Err(format!(
                "min/max sampler filtering unsupported for {format:?} {:?}",
                info.range.aspect_mask
            ));
        }
        Ok(())
    }

    pub(crate) fn sampler(
        &mut self,
        sampler: &crate::draw::Sampler,
        integer: bool,
    ) -> Result<vk::Sampler, String> {
        let reduction = effective_reduction(sampler);
        let minmax = reduction != vk::SamplerReductionMode::WEIGHTED_AVERAGE;
        if minmax {
            if !matches!(
                reduction,
                vk::SamplerReductionMode::MIN | vk::SamplerReductionMode::MAX
            ) {
                return Err(format!(
                    "unknown sampler reduction mode {}",
                    reduction.as_raw()
                ));
            }
            if sampler.compare.is_some() {
                return Err("Vulkan min/max filtering does not support depth comparison".into());
            }
            if !self.gpu.sampler_filter_minmax {
                return Err("min/max filtering requires Vulkan samplerFilterMinmax".into());
            }
            if !self.gpu.filter_minmax_image_component_mapping {
                // Without this property even an identity view only defines R.
                return Err(
                    "full RGBA min/max filtering requires Vulkan filterMinmaxImageComponentMapping"
                        .into(),
                );
            }
        }
        // Integer formats use point sampling for weighted filtering. Min/max
        // can filter integers on formats which advertise that capability.
        let point = integer && !minmax;
        let (min_filter, mag_filter, anisotropy) = if point {
            (vk::Filter::NEAREST, vk::Filter::NEAREST, 1.0)
        } else {
            (
                sampler.min_filter,
                sampler.mag_filter,
                sampler
                    .max_anisotropy
                    .max(1.0)
                    .min(self.gpu.max_sampler_anisotropy),
            )
        };
        let lod_bias = sampler.lod[2].clamp(
            -self.gpu.max_sampler_lod_bias,
            self.gpu.max_sampler_lod_bias,
        );
        let (mipmap, min_lod, max_lod) = if sampler.base_level_only {
            // A positive maximum preserves the minification filter while
            // nearest mip selection keeps the sample in level zero.
            (vk::SamplerMipmapMode::NEAREST, 0.0, 0.25)
        } else {
            (
                if point {
                    vk::SamplerMipmapMode::NEAREST
                } else {
                    sampler.mipmap
                },
                sampler.lod[0],
                sampler.lod[1].max(sampler.lod[0]),
            )
        };
        let address = if self.gpu.sampler_mirror_clamp_to_edge {
            sampler.address
        } else {
            sampler.address.map(|mode| match mode {
                vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE => {
                    vk::SamplerAddressMode::MIRRORED_REPEAT
                }
                mode => mode,
            })
        };
        let border = if address.contains(&vk::SamplerAddressMode::CLAMP_TO_BORDER) {
            border_color(sampler.border, integer)
        } else if integer {
            vk::BorderColor::INT_TRANSPARENT_BLACK
        } else {
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        };
        let key: SamplerKey = (
            min_filter.as_raw(),
            mag_filter.as_raw(),
            mipmap.as_raw(),
            reduction.as_raw(),
            address.map(|mode| mode.as_raw()),
            [min_lod, max_lod, lod_bias].map(f32::to_bits),
            anisotropy.to_bits(),
            sampler.compare.map(|op| op.as_raw()),
            border.as_raw(),
        );
        if let Some(existing) = self.samplers.get(&key) {
            return Ok(*existing);
        }
        let mut info = vk::SamplerCreateInfo::default()
            .min_filter(min_filter)
            .mag_filter(mag_filter)
            .mipmap_mode(mipmap)
            .address_mode_u(address[0])
            .address_mode_v(address[1])
            .address_mode_w(address[2])
            .min_lod(min_lod)
            .max_lod(max_lod)
            .mip_lod_bias(lod_bias)
            .anisotropy_enable(anisotropy > 1.0)
            .max_anisotropy(anisotropy)
            .compare_enable(sampler.compare.is_some())
            .compare_op(sampler.compare.unwrap_or(vk::CompareOp::ALWAYS))
            .border_color(border);
        let mut reduction_info =
            vk::SamplerReductionModeCreateInfo::default().reduction_mode(reduction);
        if minmax {
            info = info.push_next(&mut reduction_info);
        }
        // SAFETY: valid create info; destroyed in Drop.
        let created = unsafe { self.gpu.device.create_sampler(&info, None) }
            .map_err(vk_error("vkCreateSampler"))?;
        self.samplers.insert(key, created);
        Ok(created)
    }

    /// Submit what was recorded and wait until all submitted work has
    /// completed: deferred reads are then available and retired resources
    /// are freed.
    pub fn flush(&mut self) -> Result<(), String> {
        if !self.binding_retirements.held.is_empty() {
            self.stat("stat: flushes with held binding buffers", 1);
        }
        if self.recording {
            self.submit_current(None)?;
        }
        for index in 0..self.spares.len() {
            if self.spares[index].in_flight {
                self.swap_with(index);
                let finished = self.finish_current(false);
                self.swap_with(index);
                finished?;
            }
        }
        if self.slot.in_flight {
            self.finish_current(false)?;
        } else {
            // Finalization between submissions retires into the idle recording
            // slot. Every earlier batch that could use its resources is done.
            self.release_retired_resources();
        }
        Ok(())
    }

    /// The highest completed submission serial, shared (see `wait_for`).
    pub fn completed_handle(&self) -> std::sync::Arc<std::sync::atomic::AtomicU64> {
        self.completed_shared.clone()
    }

    /// The highest completed submission serial while holding the renderer.
    pub fn completed_serial(&self) -> u64 {
        self.completed_serial
    }

    /// Serial of the submission that holds everything recorded so far:
    /// `wait_for` with it waits for that work and no later work.
    pub fn recorded_serial(&self) -> u64 {
        self.flushes + u64::from(self.recording)
    }

    /// Wait until the submission with this serial (and every earlier one)
    /// has completed. Work recorded after it keeps running; when the serial
    /// is still being recorded this is `flush`.
    pub fn wait_for(&mut self, serial: u64) -> Result<(), String> {
        if serial <= self.completed_serial {
            return Ok(());
        }
        if serial > self.flushes {
            return self.flush();
        }
        // After rotation the current slot is the oldest if its reuse
        // wait failed. Before rotation it holds the newest submission.
        if self.slot.in_flight && self.slot.serial < self.flushes && self.slot.serial <= serial {
            self.finish_current(false)?;
        }
        for index in 0..self.spares.len() {
            if self.spares[index].in_flight && self.spares[index].serial <= serial {
                self.swap_with(index);
                let finished = self.finish_current(false);
                self.swap_with(index);
                finished?;
            }
        }
        if self.slot.in_flight && self.slot.serial <= serial {
            self.finish_current(false)?;
        }
        Ok(())
    }

    /// A point in the commands recorded so far that the host can see the GPU
    /// pass (`marker_done`) before the rest of the batch runs: everything
    /// before it has completed and its writes are visible to the host. None
    /// when nothing is being recorded (the last submission's serial says).
    pub fn mark(&mut self) -> Result<Option<u64>, String> {
        if !self.recording {
            return Ok(None);
        }
        let commands = self.commands()?;
        // A report before the marker belongs to the work it signals.
        // Resolve it outside conditional rendering, before making writes
        // visible to the host.
        self.end_condition();
        self.occlusion_resolve(commands);
        let event = match self.free_events.pop() {
            Some(event) => event,
            // SAFETY: a valid create info on a live device.
            None => unsafe {
                self.gpu
                    .device
                    .create_event(&vk::EventCreateInfo::default(), None)
            }
            .map_err(vk_error("vkCreateEvent"))?,
        };
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        // SAFETY: recording outside rendering; the event is unsignaled.
        unsafe {
            self.gpu.device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            self.gpu
                .device
                .cmd_set_event(commands, event, vk::PipelineStageFlags::ALL_COMMANDS);
        }
        let id = self.next_marker;
        self.next_marker += 1;
        self.markers.insert(id, (event, self.flushes + 1));
        self.slot.markers.push(id);
        self.stat("stat: markers set", 1);
        Ok(Some(id))
    }

    /// Whether the GPU has passed marker `id` (or its batch completed).
    pub fn marker_done(&self, id: u64) -> bool {
        let Some(&(event, serial)) = self.markers.get(&id) else {
            return true;
        };
        serial <= self.completed_serial
            // SAFETY: the event is live.
            || unsafe { self.gpu.device.get_event_status(event) }.unwrap_or(false)
    }

    /// The batch serial marker `id` belongs to.
    pub fn marker_serial(&self, id: u64) -> Option<u64> {
        self.markers.get(&id).map(|&(_, serial)| serial)
    }

    /// Submit the batch with this serial if it is still being recorded
    /// (without waiting for it), so `poll_completed` can see it finish.
    pub fn submit_through(&mut self, serial: u64) -> Result<(), String> {
        if serial > self.flushes && self.recording {
            self.flush_async()?;
        }
        Ok(())
    }

    pub fn supports_submission_wait(&self) -> bool {
        self.submission_timeline.is_some()
    }

    /// Request a timeline signal for a recording with mapped GPU writes.
    pub fn track_submission_wait(&mut self, serial: u64) {
        if self.supports_submission_wait() && self.recording && serial == self.recorded_serial() {
            self.slot.signal_host_wait = true;
        }
    }

    /// Give the caller a host wait for an existing batch. A driver without
    /// timeline semaphores uses the ordinary completion polling path.
    pub fn submission_wait(&mut self, serial: u64) -> Result<Option<SubmissionWait>, String> {
        let Some(timeline) = self.submission_timeline.clone() else {
            return Ok(None);
        };
        if serial > self.recorded_serial() {
            return Err("cannot wait for a submission that has not been recorded".into());
        }
        self.submit_through(serial)?;
        if serial <= self.completed_serial {
            return Ok(Some(SubmissionWait {
                timeline,
                serial: 0,
            }));
        }
        let signaled = std::iter::once(&self.slot)
            .chain(&self.spares)
            .any(|slot| slot.in_flight && slot.serial == serial && slot.signal_host_wait);
        Ok(signaled.then_some(SubmissionWait { timeline, serial }))
    }

    /// Start GPU work early when the CPU may need a result. Keep small
    /// recordings together so an early submission can overlap useful work.
    pub fn submit_for_cpu_dependency(&mut self) -> Result<(), String> {
        if self.recording && self.work_items >= self.batch.dependency_min {
            self.flush_async()?;
            self.stat("stat: early CPU dependency submissions", 1);
        }
        Ok(())
    }

    /// Whether the submit thread's vkQueueSubmit of batch `handed` has
    /// returned (always, for batches submitted on this thread).
    fn submit_returned(&self, handed: u64) -> bool {
        self.submitter
            .as_ref()
            .is_none_or(|submitter| submitter.progress.returned(handed))
    }

    /// Note the submissions that have finished, without waiting: their
    /// slots are freed and `completed_handle` moves on.
    pub fn poll_completed(&mut self) -> Result<(), String> {
        self.poll_completed_fences(|device, fence| {
            // SAFETY: the fence is live and the submit call has returned.
            unsafe { device.get_fence_status(fence) }
        })
        .inspect_err(|error| self.note_command_failure(error))
    }

    fn poll_completed_fences(
        &mut self,
        fence_status: impl Fn(&ash::Device, vk::Fence) -> Result<bool, vk::Result>,
    ) -> Result<(), String> {
        if let Some(error) = self
            .submitter
            .as_ref()
            .and_then(|submitter| submitter.progress.failure())
        {
            return Err(error);
        }
        let signaled = |renderer: &Self, slot: &Slot| {
            if renderer.submit_returned(slot.handed) {
                fence_status(&renderer.gpu.device, slot.fence).map_err(vk_error("vkGetFenceStatus"))
            } else {
                Ok(false)
            }
        };
        for index in 0..self.spares.len() {
            if !self.spares[index].in_flight {
                continue;
            }
            // Spares are oldest first. The queue can advance between probes.
            // Retiring a later slot would let wait_for skip earlier readbacks.
            if !signaled(self, &self.spares[index])? {
                return Ok(());
            }
            self.swap_with(index);
            let finished = self.finish_current(true);
            self.swap_with(index);
            finished?;
        }
        if self.slot.in_flight && signaled(self, &self.slot)? {
            self.finish_current(true)?;
        }
        Ok(())
    }

    /// End of a frame: submit what was recorded without waiting for it, so
    /// the GPU renders this frame while the CPU prepares the next. Reads of
    /// results still go through `flush`, which waits.
    pub fn submit_frame(&mut self) -> Result<(), String> {
        self.flush_async()
    }

    /// Submit what was recorded and continue in the other slot, waiting
    /// only for that slot's previous submission: the GPU runs one batch
    /// while the CPU records the next. For capacity limits (work items,
    /// ring and descriptor space), where nothing reads results.
    pub(crate) fn flush_async(&mut self) -> Result<(), String> {
        self.flush_async_with_signal(None)
    }

    /// Queue the blit and its signal. Keep the Vulkan submission ahead of
    /// the caller's present operation without waiting for the GPU.
    pub(crate) fn submit_for_present(&mut self, signal: vk::Semaphore) -> Result<(), String> {
        self.flush_async_with_signal(Some(signal))?;
        if let Some(submitter) = &self.submitter {
            // The worker can fail after the handoff, before the window
            // queues its present. Stop recording just as fence polling does.
            submitter
                .progress
                .wait(submitter.handed)
                .inspect_err(|error| self.note_command_failure(error))?;
        }
        Ok(())
    }

    /// Release the window before shutting down this renderer and device.
    pub fn destroy_presenter(&mut self, presenter: crate::present::Presenter) {
        let _ = self.flush();
        if let Some(submitter) = &mut self.submitter {
            submitter.stop();
        }
        presenter.destroy(&self.gpu);
    }

    fn flush_async_with_signal(&mut self, signal: Option<vk::Semaphore>) -> Result<(), String> {
        if !self.recording {
            return Ok(());
        }
        let start = std::time::Instant::now();
        self.submit_current(signal)?;
        let submitted = std::time::Instant::now();
        self.stat(
            "stat: flush ns submitting",
            (submitted - start).as_nanos() as u64,
        );
        self.swap_slot();
        // Its previous submission (if any) must finish before reuse.
        let finished = self.finish_current(false);
        self.stat(
            "stat: flush ns waiting for the other slot",
            submitted.elapsed().as_nanos() as u64,
        );
        let wait = finished?;
        self.stat("stat: slot reuse ns submitter", wait.submitter_ns);
        self.stat("stat: slot reuse ns fence", wait.fence_ns);
        Ok(())
    }

    /// After a submission: the slot just submitted joins the spares as
    /// the newest, and the oldest becomes the one recorded.
    fn swap_slot(&mut self) {
        self.swap_with(0);
        self.spares.rotate_left(1);
    }

    /// Exchange the recorded slot with spare `index`.
    fn swap_with(&mut self, index: usize) {
        std::mem::swap(&mut self.slot, &mut self.spares[index]);
    }

    /// End and submit the current slot's command buffer.
    fn submit_current(&mut self, signal: Option<vk::Semaphore>) -> Result<(), String> {
        self.end_and_submit_current(signal)
            .inspect_err(|error| self.note_command_failure(error))
    }

    fn end_and_submit_current(&mut self, signal: Option<vk::Semaphore>) -> Result<(), String> {
        if self.binding_retirements.has_views() {
            self.stat("stat: submissions with held binding textures", 1);
        }
        if !self.binding_retirements.held.is_empty() {
            self.stat("stat: submissions with held binding buffers", 1);
        }
        self.time_span("submit: end pass", true);
        self.end_pass();
        self.time_span("submit: end pass", false);
        self.time_span("submit: end condition", true);
        self.end_condition();
        self.time_span("submit: end condition", false);
        self.time_span("submit: occlusion", true);
        self.occlusion_before_submit(self.slot.commands);
        self.time_span("submit: occlusion", false);
        self.time_span("submit: host barrier", true);
        // Waiting on the fence alone does not make shader writes
        // visible to the host. Draws can store through the page table
        // into mapped guest memory even when no readback was requested.
        if self.graphics.guest_writes
            || !self.slot.pending_reads.is_empty()
            || !self.debug_buffers.is_empty()
        {
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            // SAFETY: recording, outside rendering (the pass just ended).
            unsafe {
                *self
                    .stats
                    .entry("stat: barriers in submit_current")
                    .or_default() += 1;
                self.gpu.device.cmd_pipeline_barrier(
                    self.slot.commands,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
        }
        self.time_span("submit: host barrier", false);
        self.recording = false;
        self.graphics.reset();
        self.flushes += 1;
        self.slot.serial = self.flushes;
        if self.work_items >= self.batch.limit {
            self.stat("stat: submissions at item limit", 1);
        }
        if self.batch.history.is_some() && self.batch.limit == SubmissionBatch::EXPANDED {
            self.stat("stat: adaptive submissions at expanded limit", 1);
        }
        if self.batch.dependency_min == SubmissionBatch::EARLY_MIN {
            self.stat("stat: adaptive submissions at lower dependency minimum", 1);
        }
        self.batch.submitted(self.work_items);
        self.work_items = 0;
        let labels = std::mem::take(&mut self.labels);
        // The one before stays beside it (`.prev`): with two submissions in
        // flight, a hang can be in either.
        if Self::labelling()
            && let Some(path) = std::env::var_os("ECHORA_LAST_SUBMIT")
        {
            let mut previous = path.clone();
            previous.push(".prev");
            let _ = std::fs::rename(&path, previous);
            let _ = std::fs::write(path, labels.join("\n"));
        }
        // ECHORA_SUBMIT_LOG=<file> (debugging): every submission's labels
        // from present ECHORA_SUBMIT_LOG_FROM on, appended.
        if Self::labelling()
            && let Some(path) = std::env::var_os("ECHORA_SUBMIT_LOG")
        {
            let from = std::env::var("ECHORA_SUBMIT_LOG_FROM")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(0);
            let present = |label: &String| {
                label
                    .strip_prefix("present ")
                    .and_then(|rest| rest.split(' ').next())
                    .and_then(|number| number.parse::<u64>().ok())
            };
            let lines: Vec<&String> = labels
                .iter()
                .filter(|label| present(label).is_some_and(|number| number >= from))
                .collect();
            if !lines.is_empty() {
                use std::io::Write as _;
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    for line in lines {
                        let _ = writeln!(file, "{line}");
                    }
                    let _ = writeln!(file, "-- submit");
                }
            }
        }
        self.submitted_labels = labels;
        if let Some(timer) = &self.timer {
            timer.end(&self.gpu.device, self.slot.commands, self.slot.fence);
        }
        *self.stats.entry("stat: submissions").or_default() += 1;
        *self
            .stats
            .entry("stat: shared spans held at submissions")
            .or_default() += (self.shared.len() + self.addressed.len() + self.packed.len()) as u64;
        // ECHORA_SPAN_LOG (debugging): every 200th submission, how the
        // page table's spans lie in the file (sizes and the gaps between).
        if self.flushes.is_multiple_of(200) && std::env::var_os("ECHORA_SPAN_LOG").is_some() {
            let gaps: Vec<u64> = self
                .addressed
                .windows(2)
                .filter(|pair| pair[0].file == pair[1].file)
                .map(|pair| pair[1].start.saturating_sub(pair[0].start + pair[0].size))
                .collect();
            let small = gaps.iter().filter(|gap| **gap <= 64 << 10).count();
            let sizes: u64 = self.addressed.iter().map(|span| span.size).sum();
            eprintln!(
                "spans: {} page-table ({} MiB, {} gaps of 64 KiB or less, first gaps {:x?}), {} for bindings",
                self.addressed.len(),
                sizes >> 20,
                small,
                &gaps[..gaps.len().min(24)],
                self.shared.len()
            );
        }
        *self
            .stats
            .entry("stat: page-table spans held at submissions")
            .or_default() +=
            (self.addressed.len() + self.superseded.len() + self.packed.len()) as u64;
        let start = std::time::Instant::now();
        let device = &self.gpu.device;
        // SAFETY: the buffer was begun.
        unsafe { device.end_command_buffer(self.slot.commands) }
            .map_err(vk_error("vkEndCommandBuffer"))?;
        let submission = Submission {
            commands: self.slot.commands,
            fence: self.slot.fence,
            signal,
            timeline: self
                .submission_timeline
                .as_ref()
                .filter(|_| self.slot.signal_host_wait)
                .map(|timeline| (timeline.handle, self.slot.serial)),
        };
        if let Some(submitter) = &mut self.submitter {
            if let Some(error) = submitter.progress.failure() {
                return Err(error);
            }
            submitter
                .sender
                .as_ref()
                .ok_or("the submit thread has stopped")?
                .send(submission)
                .map_err(|_| {
                    submitter
                        .progress
                        .failure()
                        .unwrap_or_else(|| "the submit thread has stopped".to_string())
                })?;
            submitter.handed += 1;
            self.slot.handed = submitter.handed;
            *self
                .stats
                .entry("stat: flush ns handing to the submit thread")
                .or_default() += start.elapsed().as_nanos() as u64;
            *self
                .stats
                .entry("stat: submit thread ns in vkQueueSubmit")
                .or_default() += submitter
                .submit_ns
                .swap(0, std::sync::atomic::Ordering::Relaxed);
        } else {
            let held = self
                .queue_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: the buffer was ended; the fence is unsignaled; the
            // queue is held.
            unsafe { submission.submit(device, self.gpu.queue) }
                .map_err(vk_error("vkQueueSubmit"))?;
            drop(held);
            *self
                .stats
                .entry("stat: flush ns in vkQueueSubmit")
                .or_default() += start.elapsed().as_nanos() as u64;
        }
        self.slot.in_flight = true;
        if let Some(table) = &mut self.page_table
            && std::mem::take(&mut table.recorded_read)
        {
            table.submitted_read = self.slot.serial;
        }
        Ok(())
    }

    /// Wait for the current slot's submission, then free what it retired,
    /// collect its deferred reads and make the slot ready to record.
    fn finish_current(&mut self, fence_signaled: bool) -> Result<SlotWait, String> {
        self.retire_current(fence_signaled)
            .inspect_err(|error| self.note_command_failure(error))
    }

    fn note_command_failure(&mut self, error: &str) {
        // Later draws cannot safely reuse a slot after a command-buffer,
        // submission or fence error. Keep the first error for the caller.
        if self.fatal.is_none() {
            if let Some(map) = &self.fault_map
                && let Err(error) = map.save(self)
            {
                eprintln!("GPU failure map unavailable: {error}");
            }
            // Device loss can reach submission or polling before a fence
            // wait times out. Keep the first observation across teardown.
            if let Some(hang) = &self.hang {
                hang.report(&format!(
                    "GPU command failed ({error}), last completed submission {}",
                    self.completed_serial
                ));
            }
            // The current table can differ from the failed submission's
            // table. Report a discrepancy without replacing the first error.
            if let Err(detail) = self.check_page_table() {
                eprintln!("GPU command failure, current page table: {detail}");
            }
            self.fatal = Some(error.to_owned());
        }
    }

    fn retire_current(&mut self, fence_signaled: bool) -> Result<SlotWait, String> {
        if !self.slot.in_flight {
            return Ok(SlotWait::default());
        }
        let wait_start = std::time::Instant::now();
        // A fence is the submit thread's while its vkQueueSubmit runs (the
        // call holds it exclusively). A failed submission never signals.
        let mut wait = SlotWait::default();
        if let Some(submitter) = &self.submitter {
            submitter.progress.wait(self.slot.handed)?;
            wait.submitter_ns = wait_start.elapsed().as_nanos() as u64;
        }
        let device = &self.gpu.device;
        // Under ECHORA_HANG_MARKERS a wait over 2 s reports where the GPU
        // stopped, then goes on waiting.
        // So does one with ECHORA_MESH_COUNT_LOG: the indirect mesh counts
        // read since the last report.
        if !fence_signaled {
            let mut limit = if self.hang.is_some()
                || crate::mesh_count::logging()
                || !self.loop_trace_buffers.is_empty()
            {
                2_000_000_000
            } else {
                u64::MAX
            };
            let fence_start = std::time::Instant::now();
            loop {
                // SAFETY: the submit thread has released the fence and the
                // queue signals it when it finishes this batch.
                match unsafe { device.wait_for_fences(&[self.slot.fence], true, limit) } {
                    Ok(()) => break,
                    Err(vk::Result::TIMEOUT) if limit != u64::MAX => {
                        if let Some(hang) = &self.hang {
                            hang.report(&format!(
                                "GPU stalled over 2 s in submission {}",
                                self.slot.serial
                            ));
                        }
                        if let Some(mesh_count) = &self.mesh_count {
                            mesh_count.report_pending("GPU stalled over 2 s");
                        }
                        self.report_loop_traces("GPU stalled over 2 s");
                        limit = u64::MAX;
                    }
                    Err(vk::Result::TIMEOUT) => {}
                    Err(error) => {
                        if let Some(mesh_count) = &self.mesh_count {
                            mesh_count.report_pending("fence wait failed");
                        }
                        self.report_loop_traces("fence wait failed");
                        return Err(vk_error("vkWaitForFences")(error));
                    }
                }
            }
            wait.fence_ns = fence_start.elapsed().as_nanos() as u64;
        }
        // SAFETY: the fence has signaled and this slot is no longer in use.
        unsafe {
            device
                .reset_command_pool(self.slot.command_pool, vk::CommandPoolResetFlags::empty())
                .map_err(vk_error("vkResetCommandPool"))?;
            if self.slot.sets_used != 0 {
                device
                    .reset_descriptor_pool(
                        self.slot.descriptor_pool,
                        vk::DescriptorPoolResetFlags::empty(),
                    )
                    .map_err(vk_error("vkResetDescriptorPool"))?;
            }
            if let Some(pool) = self.slot.retired_descriptor_pool.take() {
                device.destroy_descriptor_pool(pool, None);
            }
            // Keep the completed fence signaled if a pool reset fails,
            // so a retry can observe completion without another submission.
            device
                .reset_fences(&[self.slot.fence])
                .map_err(vk_error("vkResetFences"))?;
        }
        self.slot.in_flight = false;
        if let Some(occlusion) = self.occlusion.as_mut() {
            occlusion.slot_finished(self.slot.fence);
        }
        // Its markers are passed: their events are reset for reuse.
        for id in std::mem::take(&mut self.slot.markers) {
            if let Some((event, _)) = self.markers.remove(&id) {
                // SAFETY: the batch that set it has completed.
                if unsafe { self.gpu.device.reset_event(event) }.is_ok() {
                    self.free_events.push(event);
                }
            }
        }
        self.completed_serial = self.completed_serial.max(self.slot.serial);
        self.completed_shared
            .store(self.completed_serial, std::sync::atomic::Ordering::Release);
        self.flush_wait_microseconds += wait_start.elapsed().as_micros() as u64;
        if let Some(timer) = self.timer.as_mut() {
            timer.finished(
                &self.gpu.device,
                self.slot.fence,
                self.slot.serial,
                self.flush_wait_microseconds,
            );
        }
        if Self::labelling()
            && let Some(path) = std::env::var_os("ECHORA_SLOW_SUBMITS")
        {
            // ECHORA_SLOW_SUBMITS_MS: the wait that counts as slow (1000).
            let slow = std::env::var("ECHORA_SLOW_SUBMITS_MS")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(1000);
            if wait_start.elapsed() > std::time::Duration::from_millis(slow) {
                use std::io::Write;
                if let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                {
                    let _ = writeln!(
                        file,
                        "submission waited {:?}:\n{}\n",
                        wait_start.elapsed(),
                        self.submitted_labels.join("\n")
                    );
                }
            }
        }
        self.release_retired_resources();
        // Deferred results leave the ring before its next use overwrites
        // them.
        let mut pending_reads = std::mem::take(&mut self.slot.pending_reads);
        for (token, offset, length) in pending_reads.drain(..) {
            let bytes = self.ring_read(offset, length);
            self.completed_reads.push((token, bytes));
        }
        self.slot.pending_reads = pending_reads;
        self.slot.ring_used = 0;
        self.slot.uniforms.fill((0, 0, 0));
        self.slot.sets_used = 0;
        self.slot.descriptors_used = [0; 4];
        Ok(wait)
    }

    fn pending_pool_use(&self, target: &Target) -> Option<u64> {
        let extra = self
            .extra_views
            .get(&target.image)
            .into_iter()
            .flat_map(|views| views.values().copied());
        self.pending_view_use([target.view, target.sampled_view].into_iter().chain(extra))
    }

    /// A busy descriptor set may still contain a view whose original
    /// slot has finished. Before binding the set again, give that view
    /// a chance to retire instead of extending its lifetime indefinitely.
    pub(crate) fn finish_pool_retirements(&mut self) -> Result<(), String> {
        while let Some(serial) = self
            .pool_retirements
            .iter()
            .filter_map(|target| self.pending_pool_use(target))
            .max()
        {
            self.stat("stat: texture pool waits for retired views", 1);
            self.wait_for(serial)?;
            if self.completed_serial < serial {
                return Err(format!("texture pool submission {serial} did not complete"));
            }
        }
        Ok(())
    }

    /// Release the slot's resources after its fence. Bindless descriptors
    /// can have users in newer slots, including the current recording.
    fn release_retired_resources(&mut self) {
        for i in (0..self.pool_retirements.len()).rev() {
            if self.pending_pool_use(&self.pool_retirements[i]).is_none() {
                let target = self.pool_retirements.swap_remove(i);
                self.destroy_target(target);
            }
        }
        for target in std::mem::take(&mut self.slot.retired_uploads) {
            if self.pending_pool_use(&target).is_some() {
                self.stat("stat: images retained by later texture pool users", 1);
                self.pool_retirements.push(target);
            } else {
                self.destroy_target(target);
            }
        }
        for (buffer, view) in std::mem::take(&mut self.slot.retired_texel_buffers) {
            self.destroy_texel_buffer(buffer, view);
        }
        if !self.slot.retired_page_tables.is_empty() {
            let active_bytes = self
                .page_table
                .as_ref()
                .map_or(0, |table| table.buffer.size);
            for storage in self.slot.retired_page_tables.drain(..) {
                if storage.buffer.size <= active_bytes.saturating_mul(2) {
                    self.free_page_tables.push(storage);
                } else {
                    storage.buffer.destroy(&self.gpu.device);
                }
            }
            self.trim_free_page_tables(active_bytes);
        }
        for (buffer, memory) in std::mem::take(&mut self.slot.retired_buffers) {
            // SAFETY: the work reading it has completed.
            unsafe {
                self.gpu.device.destroy_buffer(buffer, None);
                self.gpu.device.free_memory(memory, None);
            }
        }
    }

    fn null_view<T: vk::Handle>(&self) -> Result<T, String> {
        self.gpu
            .null_descriptor
            .then(|| T::from_raw(0))
            .ok_or_else(|| "null texture requires Vulkan nullDescriptor".to_string())
    }

    /// The texel-buffer view of guest buffer texture `source`: its level-0
    /// texels copied into a buffer once per generation. Buffer textures
    /// can be far longer than the largest 1D image (light lists a million
    /// texels long), which only a texel buffer reads correctly.
    pub(crate) fn texel_buffer_view(
        &mut self,
        source: &crate::draw::TextureSource,
    ) -> Result<vk::BufferView, String> {
        if matches!(source, crate::draw::TextureSource::Null) {
            return self.null_view();
        }
        let crate::draw::TextureSource::Upload {
            key,
            format,
            texels,
            levels,
            ..
        } = source
        else {
            return Err("texel buffers from render targets are not modeled".into());
        };
        // The plugin declares its uniform texel buffers with a float sampled
        // type. An integer view of such a buffer is not a valid binding.
        let view_format = bit_preserving_float(*format);
        if integer_format(view_format) {
            return Err(format!(
                "{format:?} needs an integer-typed texel-buffer shader"
            ));
        }
        if let Some((cached, _, view)) = self.texel_buffers.get(key) {
            if cached.matches(source.revision()) {
                return Ok(*view);
            }
        }
        // Released texels come back from the upload's image. Use the
        // recovered bytes directly, including when the image is empty.
        let filled;
        let texels = if texels.is_empty() {
            filled = self.with_texels(source)?;
            let crate::draw::TextureSource::Upload { texels, .. } = &filled else {
                unreachable!("with_texels preserves an upload source");
            };
            texels
        } else {
            texels
        };
        let start = levels.first().map_or(0, |region| region.offset as usize);
        let end = levels
            .get(1)
            .map_or(texels.len(), |region| region.offset as usize)
            .min(texels.len());
        let texel_size = format_bytes(*format) as usize;
        if texel_size == 0 {
            return Err(format!("{format:?} has no texel-buffer form"));
        }
        let bytes = &texels[start.min(end)..end];
        let length = bytes.len() / texel_size * texel_size;
        if length == 0 {
            return Err(format!(
                "buffer texture {key:#x} has no complete {format:?} texel"
            ));
        }
        let buffer = self.host_buffer(length as u64, vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER)?;
        buffer.write(0, &bytes[..length]);
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer.buffer)
            .format(view_format)
            .offset(0)
            .range(length as u64);
        // SAFETY: the buffer is live; the view is destroyed with it.
        let view = match unsafe { self.device().create_buffer_view(&info, None) } {
            Ok(view) => view,
            Err(error) => {
                buffer.destroy(self.device());
                return Err(format!("vkCreateBufferView {format:?}: {error}"));
            }
        };
        if let Some((_, old, old_view)) = self
            .texel_buffers
            .insert(*key, (source.revision().retained(), buffer, view))
        {
            self.retire_texel_buffer(old, old_view);
        }
        Ok(view)
    }

    fn destroy_texel_buffer(&self, buffer: HostBuffer, view: vk::BufferView) {
        // SAFETY: the work reading it has completed.
        unsafe { self.device().destroy_buffer_view(view, None) };
        buffer.destroy(self.device());
    }

    fn addressed_candidates(&self, start: u64) -> impl Iterator<Item = &AddressedSpan> {
        // Spans are sorted by start and each is at most MAX_SHARED_SPAN.
        let after = self.addressed.partition_point(|entry| entry.start <= start);
        self.addressed[..after]
            .iter()
            .rev()
            .take_while(move |entry| entry.start + MAX_SHARED_SPAN >= start)
    }

    fn addressed_span(&self, file: i32, start: u64, size: u64) -> Option<&AddressedSpan> {
        self.addressed_candidates(start)
            .find(|entry| entry.offset(file, start, size).is_some())
    }

    /// `length` bytes of guest memory's file `file` at `offset` as a storage
    /// buffer the GPU reads and writes in place: the buffer and the offset
    /// in it. The page-aligned span is shared as a dma-buf (a udmabuf of the
    /// file, which must be sealed against shrinking), so the GPU sees the
    /// CPU's writes without flushes, as the console's does. `None` where
    /// that is unavailable (no dma-buf import, no /dev/udmabuf, a span over
    /// udmabuf's 64 MiB limit, an import the driver refuses): the caller
    /// copies instead. Spans are kept for reuse, the least recently used
    /// dropped beyond MAX_SHARED_BYTES (udmabuf pins their pages).
    /// Keep the backing descriptor open until its imports are released.
    pub fn import_file(
        &mut self,
        file: i32,
        offset: u64,
        length: u64,
    ) -> Result<Option<(vk::Buffer, u64)>, String> {
        const PAGE: u64 = 4096;
        // Imports are made a chunk at a time and shared by every binding
        // inside one, with the page table's spans too: each imported
        // memory object is listed in every submission, so thousands of
        // binding-sized ones made each vkQueueSubmit take milliseconds.
        const CHUNK: u64 = 16 << 20;
        let start = offset & !(PAGE - 1);
        let span = (offset - start + length.max(1)).next_multiple_of(PAGE);
        let key = (file, start, span);
        if let Some((group, inside)) = self.packed.iter().find_map(|group| {
            group
                .offset(file, start, span)
                .map(|inside| (group, inside))
        }) {
            return Ok(Some((group.buffer, inside + offset - start)));
        }
        if let Some(entry) = self.addressed_span(file, start, span) {
            return Ok(Some((entry.buffer, offset - entry.start)));
        }
        if let Some(index) = self
            .shared
            .iter()
            .position(|&((backing, known, held), _, _)| {
                backing == file && known <= start && start + span <= known + held
            })
        {
            let entry = self.shared.remove(index);
            let ((_, known, _), buffer, _) = entry;
            self.shared.push(entry);
            return Ok(Some((buffer, offset - known)));
        }
        if span > MAX_SHARED_SPAN || self.shared_refused.contains(&key) {
            return Ok(None);
        }
        // The chunk around the span, where the file holds it all; else the
        // span alone.
        let chunk_start = start & !(CHUNK - 1);
        let chunk_span = (start + span - chunk_start).next_multiple_of(CHUNK);
        let chunk = (file, chunk_start, chunk_span);
        let widened = if chunk_span <= MAX_SHARED_SPAN && chunk != key {
            self.share_span(file, chunk_start, chunk_span)?
                .map(|imported| (chunk, imported))
        } else {
            None
        };
        let (key, imported) = match widened {
            Some(widened) => widened,
            None => match self.share_span(file, start, span)? {
                Some(imported) => (key, imported),
                None => {
                    self.shared_refused.insert(key);
                    return Ok(None);
                }
            },
        };
        self.stat("stat: spans imported for bindings", 1);
        let (_, start, span) = key;
        self.shared.push((key, imported.0, imported.1));
        self.shared_bytes += span;
        while self.shared_bytes > MAX_SHARED_BYTES && self.shared.len() > 1 {
            let ((_, _, dropped), buffer, memory) = self.shared.remove(0);
            self.shared_bytes -= dropped;
            self.binding_retirements
                .retire(&mut self.slot, (buffer, memory));
        }
        Ok(Some((imported.0, offset - start)))
    }

    /// Device address and byte count usable by whole GPU page table entries.
    pub fn address_pages(
        &mut self,
        file: i32,
        offset: u64,
        length: u64,
    ) -> Result<Option<(u64, u64)>, String> {
        // File imports round the end up from file offset zero. Shader
        // pages start at the requested byte, so their last page may
        // extend beyond that rounded end. Never rely on a wider import
        // from an unrelated pool to make the last page addressable.
        let bytes = shared_page_bytes(offset, length)?;
        if bytes < length {
            self.stat("stat: short shared page tails omitted", 1);
        }
        if bytes == 0 {
            return Ok(None);
        }
        Ok(self
            .address_span(file, offset, bytes)?
            .map(|address| (address, bytes)))
    }

    /// The device address of `length` bytes of guest memory's file `file`
    /// at `offset`, shared in place (a udmabuf, as `import_file`) for the
    /// GPU page table, at most `MAX_SHARED_SPAN` bytes. The span stays until
    /// `release_file_range` covers it. None where sharing or device
    /// addresses are unavailable. Keep the backing descriptor open until
    /// its imports are released.
    pub fn address_span(
        &mut self,
        file: i32,
        offset: u64,
        length: u64,
    ) -> Result<Option<u64>, String> {
        const PAGE: u64 = 4096;
        let start = offset & !(PAGE - 1);
        let span = (offset - start + length.max(1)).next_multiple_of(PAGE);
        if let Some(address) = self.packed.iter().find_map(|group| {
            group
                .offset(file, start, span)
                .map(|inside| group.address + inside)
        }) {
            return Ok(Some(address + offset - start));
        }
        self.addressed_file = match self.addressed_file {
            AddressedFile::Unset => AddressedFile::Single(file),
            AddressedFile::Single(known) if known != file => AddressedFile::Multiple,
            known => known,
        };
        // Kept sorted by start; a span holding this one starts at most
        // MAX_SHARED_SPAN before it.
        if let Some(entry) = self.addressed_span(file, start, span) {
            return Ok(Some(entry.address + (offset - entry.start)));
        }
        if span > MAX_SHARED_SPAN || !self.gpu.buffer_device_address {
            self.stat("stat: spans too large to share", 1);
            return Ok(None);
        }
        // Spans that touch this one in the file, or lie within a few pages
        // of it (pools are carved one after another with a page or so of
        // the allocator's between), join it: one import of their union pins
        // about the same pages, and every imported memory object is listed
        // in each submission (pools made one after another left thousands).
        // The spans it replaces stay until the table is built whole again
        // (`take_superseded`).
        const GAP: u64 = 64 << 10;
        let (mut low, mut high) = (start, start + span);
        loop {
            let grown = self
                .addressed
                .iter()
                .filter(|entry| {
                    entry.file == file
                        && entry.start <= high + GAP
                        && low <= entry.start + entry.size + GAP
                })
                .fold((low, high), |(low, high), entry| {
                    (low.min(entry.start), high.max(entry.start + entry.size))
                });
            if grown == (low, high) || grown.1 - grown.0 > MAX_SHARED_SPAN {
                break;
            }
            (low, high) = grown;
        }
        let joined = if (low, high) != (start, start + span) {
            self.share_span(file, low, high - low)?
                .map(|imported| (low, high - low, imported))
        } else {
            None
        };
        let (start, span, (buffer, memory)) = match joined {
            Some(joined) => joined,
            None => match self.share_span(file, start, span)? {
                Some(imported) => (start, span, imported),
                None => return Ok(None),
            },
        };
        let Some(address) = self.buffer_address(buffer) else {
            self.stat("stat: shared spans without a device address", 1);
            self.binding_retirements
                .retire(&mut self.slot, (buffer, memory));
            return Ok(None);
        };
        // Only starts inside the new span can be completely covered.
        // Keep the sorted allocation and the order of surviving aliases.
        let first = self.addressed.partition_point(|entry| entry.start < start);
        let after = self
            .addressed
            .partition_point(|entry| entry.start < start + span);
        let previous = self.superseded.len();
        self.superseded
            .extend(self.addressed.extract_if(first..after, |entry| {
                entry.file == file && entry.start + entry.size <= start + span
            }));
        let joined = self.superseded.len() - previous;
        if joined != 0 {
            self.stat("stat: page-table spans joined", joined as u64);
        }
        #[cfg(target_os = "linux")]
        if let Some(watch) = &mut self.import_watch
            && watch.range == (file, start, span)
            && watch.spare.is_none()
        {
            watch.buffer = Some(buffer);
        }
        let at = self.addressed.partition_point(|entry| entry.start <= start);
        self.addressed.insert(
            at,
            AddressedSpan {
                file,
                start,
                size: span,
                buffer,
                memory,
                address,
                #[cfg(target_os = "linux")]
                imported: self.flushes,
            },
        );
        Ok(Some(address + (offset - start)))
    }

    /// Pack imports when the caller already needs to rebuild the table.
    #[cfg(target_os = "linux")]
    pub fn pack_addressed_spans(&mut self) -> Result<(), String> {
        self.pack_addressed_spans_before(None).map(|_| ())
    }

    /// Pack long-lived imports when there are enough to justify rebuilding
    /// the table. Keep recent imports separate so releasing one of them does
    /// not force the other ranges in a packed buffer to be mapped again.
    #[cfg(target_os = "linux")]
    pub fn compact_page_table_imports(&mut self) -> Result<bool, String> {
        if self.addressed.len() < SPAN_PACK_MIN_IMPORTS
            || self.flushes - self.last_span_pack_serial < SPAN_PACK_INTERVAL
        {
            return Ok(false);
        }
        let cutoff = self.flushes - SPAN_PACK_INTERVAL;
        let stable = self
            .addressed
            .iter()
            .filter(|entry| entry.imported <= cutoff);
        if stable.take(SPAN_PACK_MIN_IMPORTS).count() < SPAN_PACK_MIN_IMPORTS {
            return Ok(false);
        }
        self.pack_addressed_spans_before(Some(cutoff))
    }

    #[cfg(target_os = "linux")]
    fn pack_addressed_spans_before(&mut self, cutoff: Option<u64>) -> Result<bool, String> {
        if self.addressed.len() < 64 {
            return Ok(false);
        }
        let AddressedFile::Single(file) = self.addressed_file else {
            return Ok(false);
        };
        self.last_span_pack_serial = self.flushes;
        let mut selected = cutoff
            .map(|cutoff| {
                select_stable_spans(
                    self.addressed
                        .iter()
                        .map(|entry| (entry.imported <= cutoff).then_some(entry.size)),
                )
            })
            .into_iter()
            .flatten();
        let (old, mut kept): (Vec<_>, Vec<_>) = std::mem::take(&mut self.addressed)
            .into_iter()
            .partition(|_| selected.next().unwrap_or(true));
        let mut changed = false;
        let mut start = 0;
        while start < old.len() {
            let mut length = 0;
            let mut end = start;
            let mut ranges = Vec::new();
            for &AddressedSpan {
                start: offset,
                size,
                ..
            } in old[start..].iter().take(128)
            {
                if length + size > MAX_SHARED_SPAN {
                    break;
                }
                ranges.push((offset, size, length));
                length += size;
                end += 1;
            }
            debug_assert!(end > start);
            let packed = if ranges.len() >= 4 {
                self.share_packed_spans(file, &ranges, length)
            } else {
                Ok(None)
            };
            let group = match packed {
                Ok(Some((buffer, memory))) => {
                    if let Some(address) = self.buffer_address(buffer) {
                        Some(PackedSpans {
                            file,
                            bounds: PackedSpans::bounds(&ranges),
                            max_span: ranges.iter().map(|&(_, size, _)| size).max().unwrap(),
                            ranges,
                            buffer,
                            memory,
                            address,
                        })
                    } else {
                        self.binding_retirements
                            .retire(&mut self.slot, (buffer, memory));
                        None
                    }
                }
                Ok(None) => None,
                Err(error) => {
                    kept.extend_from_slice(&old[start..]);
                    kept.sort_unstable_by_key(|entry| entry.start);
                    self.addressed = kept;
                    return Err(error);
                }
            };
            if let Some(group) = group {
                self.stat("stat: individual imports packed", (end - start) as u64);
                self.stat("stat: packed DMA imports", 1);
                self.packed.push(group);
                self.superseded.extend_from_slice(&old[start..end]);
                changed = true;
            } else {
                kept.extend_from_slice(&old[start..end]);
            }
            start = end;
        }
        kept.sort_unstable_by_key(|entry| entry.start);
        self.addressed = kept;
        Ok(changed)
    }

    #[cfg(not(target_os = "linux"))]
    pub fn pack_addressed_spans(&mut self) -> Result<(), String> {
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    pub fn compact_page_table_imports(&mut self) -> Result<bool, String> {
        Ok(false)
    }

    /// How many joined spans wait for the table to be built whole, the
    /// bytes they pin, and whether a released range dropped a span holding
    /// other pools too.
    pub fn superseded_spans(&self) -> (usize, u64, bool) {
        let bytes = self.superseded.iter().map(|entry| entry.size).sum();
        (self.superseded.len(), bytes, self.dropped_shared_span)
    }

    /// The table was built whole: the first `count` joined-away spans
    /// (replaced before the build began, so it points into none of them)
    /// go once work recorded so far has finished.
    pub fn take_superseded(&mut self, count: usize) {
        let count = count.min(self.superseded.len());
        for entry in self.superseded.drain(..count) {
            if let Some(map) = &mut self.fault_map {
                map.retire("import", entry.address, entry.size, self.flushes);
            }
            self.binding_retirements
                .retire(&mut self.slot, (entry.buffer, entry.memory));
        }
        self.dropped_shared_span = false;
    }

    /// Bytes of guest memory the page table's spans pin.
    pub fn addressed_bytes(&self) -> u64 {
        self.addressed.iter().map(|entry| entry.size).sum::<u64>()
            + self
                .packed
                .iter()
                .flat_map(|group| &group.ranges)
                .map(|&(_, span, _)| span)
                .sum::<u64>()
    }

    /// Register a page-aligned file range before mapping a new pool.
    /// The caller must invalidate the identity before releasing backing
    /// pages. Compare with a fresh token even if the descriptor and all
    /// the offsets match. The renderer never upgrades a token.
    #[cfg(target_os = "linux")]
    pub fn watch_import(&mut self, file: i32, start: u64, size: u64, pages: std::sync::Weak<()>) {
        let range = (file, start, size);
        if let Some(mut old) = self.import_watch.take() {
            if old.range == range && old.pages.ptr_eq(&pages) && pages.strong_count() != 0 {
                if let Some(mut entry) = old.spare.take() {
                    // Other owners could have established a new mapping in
                    // the meantime. Leave it alone and retire our spare.
                    if self.addressed_span(file, start, size).is_none() {
                        entry.imported = self.flushes;
                        let at = self.addressed.partition_point(|s| s.start <= start);
                        self.addressed.insert(at, entry);
                        self.stat("stat: dma-buf bytes reused after pool release", size);
                    } else {
                        self.binding_retirements
                            .retire(&mut self.slot, (entry.buffer, entry.memory));
                        old.buffer = None;
                    }
                }
                self.import_watch = Some(old);
                return;
            }
            if let Some(entry) = old.spare {
                self.binding_retirements
                    .retire(&mut self.slot, (entry.buffer, entry.memory));
                self.stat("stat: discarded spare imports", 1);
            }
        }
        if pages.strong_count() != 0 && size <= 16 << 20 {
            self.import_watch = Some(ImportWatch {
                range,
                pages,
                buffer: None,
                spare: None,
            });
        }
    }

    /// Stop sharing a backing file's range `[offset, offset + length)`:
    /// its pages may be released (a udmabuf would keep the old ones).
    pub fn release_file_range(&mut self, file: i32, offset: u64, length: u64) {
        if length == 0 {
            return;
        }
        let end = offset.saturating_add(length);
        self.packed.retain(|group| {
            if group.file != file {
                return true;
            }
            let after = group.ranges.partition_point(|&(start, ..)| start < end);
            if group.ranges[..after]
                .iter()
                .rev()
                .take_while(|&&(start, ..)| start + group.max_span > offset)
                .any(|&(start, size, _)| offset < start + size)
            {
                self.dropped_shared_span = true;
                if let Some(map) = &mut self.fault_map {
                    for &(_, size, offset) in &group.ranges {
                        if let Some(base) = group.address.checked_add(offset) {
                            map.retire("packed", base, size, self.flushes);
                        }
                    }
                }
                self.binding_retirements
                    .retire(&mut self.slot, (group.buffer, group.memory));
                false
            } else {
                true
            }
        });
        // The live imports are sorted by file offset and capped at
        // MAX_SHARED_SPAN. Keep their allocation across pool recreation.
        let earliest = offset.saturating_sub(MAX_SHARED_SPAN);
        let first = self
            .addressed
            .partition_point(|entry| entry.start < earliest);
        let after = self.addressed.partition_point(|entry| entry.start < end);
        for entry in self
            .addressed
            .extract_if(first..after, |entry| entry.overlaps(file, offset, end))
        {
            if let Some(map) = &mut self.fault_map {
                map.retire("import", entry.address, entry.size, self.flushes);
            }
            if entry.start < offset || end < entry.start + entry.size {
                self.dropped_shared_span = true;
            }
            #[cfg(target_os = "linux")]
            if let Some(watch) = &mut self.import_watch
                && watch.range == (file, offset, length)
                && watch.buffer == Some(entry.buffer)
                && watch.pages.strong_count() != 0
                && watch.spare.is_none()
            {
                watch.spare = Some(entry);
                continue;
            }
            self.binding_retirements
                .retire(&mut self.slot, (entry.buffer, entry.memory));
        }
        // Joined-away spans of the range keep old pages too: the table is
        // built whole before more work is recorded.
        for entry in self
            .superseded
            .extract_if(.., |entry| entry.overlaps(file, offset, end))
        {
            if let Some(map) = &mut self.fault_map {
                map.retire("import", entry.address, entry.size, self.flushes);
            }
            self.dropped_shared_span = true;
            self.binding_retirements
                .retire(&mut self.slot, (entry.buffer, entry.memory));
        }
        for ((_, _, span), buffer, memory) in self.shared.extract_if(.., |entry| {
            let (backing, start, span) = entry.0;
            backing == file && start < end && offset < start + span
        }) {
            self.shared_bytes -= span;
            self.binding_retirements
                .retire(&mut self.slot, (buffer, memory));
        }
        self.shared_refused.retain(|&(backing, start, span)| {
            backing != file || start >= end || start + span <= offset
        });
    }

    /// A udmabuf of `span` bytes of `file` at `start`, imported as a storage
    /// buffer, or None where that is unavailable.
    #[cfg(target_os = "linux")]
    fn share_span(
        &mut self,
        file: i32,
        start: u64,
        span: u64,
    ) -> Result<Option<(vk::Buffer, vk::DeviceMemory)>, String> {
        use std::os::fd::AsRawFd;
        let Some(external) = self.gpu.dma_buf_import.clone() else {
            return Ok(None);
        };
        let udmabuf = self.udmabuf.get_or_insert_with(|| {
            std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open("/dev/udmabuf")
                .ok()
        });
        let Some(udmabuf) = udmabuf else {
            self.stat("stat: udmabuf device unavailable", 1);
            return Ok(None);
        };
        // struct udmabuf_create { u32 memfd; u32 flags; u64 offset; u64 size; }
        // and UDMABUF_CREATE = _IOW('u', 0x42, struct udmabuf_create).
        #[repr(C)]
        struct Create {
            memfd: u32,
            flags: u32,
            offset: u64,
            size: u64,
        }
        let mut create = Create {
            memfd: file as u32,
            flags: UDMABUF_FLAGS_CLOEXEC,
            offset: start,
            size: span,
        };
        // SAFETY: a valid request for the udmabuf device; it returns a new
        // descriptor (or -1) and does not keep the pointer.
        let dma_buf = unsafe {
            libc::ioctl(
                udmabuf.as_raw_fd(),
                libc::_IOW::<Create>(u32::from(b'u'), 0x42),
                std::ptr::addr_of_mut!(create),
            )
        };
        if dma_buf < 0 {
            // The kernel's reason, the first few times (an import the page
            // table needs that fails leaves its pages unmapped).
            self.stat("stat: udmabuf creations refused", 1);
            if self.counted("stat: udmabuf creations refused") <= 4 {
                eprintln!(
                    "gpu: udmabuf of {span:#x} bytes at file offset {start:#x} refused: {}",
                    std::io::Error::last_os_error()
                );
            }
            return Ok(None);
        }
        self.import_shared_fd(&external, dma_buf, span)
    }

    #[cfg(target_os = "linux")]
    fn share_packed_spans(
        &mut self,
        file: i32,
        ranges: &[(u64, u64, u64)],
        span: u64,
    ) -> Result<Option<(vk::Buffer, vk::DeviceMemory)>, String> {
        use std::os::fd::AsRawFd;
        let (Some(external), Some(Some(udmabuf))) =
            (self.gpu.dma_buf_import.clone(), self.udmabuf.as_ref())
        else {
            return Ok(None);
        };
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Item {
            memfd: u32,
            padding: u32,
            offset: u64,
            size: u64,
        }

        #[repr(C)]
        struct ListHeader {
            flags: u32,
            count: u32,
        }

        #[repr(C)]
        struct CreateList {
            header: ListHeader,
            items: [Item; 128],
        }

        let mut create = CreateList {
            header: ListHeader {
                flags: UDMABUF_FLAGS_CLOEXEC,
                count: ranges.len() as u32,
            },
            items: [Item {
                memfd: file as u32,
                padding: 0,
                offset: 0,
                size: 0,
            }; 128],
        };
        for (item, &(offset, size, _)) in create.items.iter_mut().zip(ranges) {
            item.offset = offset;
            item.size = size;
        }
        // SAFETY: the request includes count initialized items. The kernel
        // copies them when making the new descriptor. The ioctl request
        // encodes the fixed header size, excluding the trailing items.
        let dma_buf = unsafe {
            libc::ioctl(
                udmabuf.as_raw_fd(),
                libc::_IOW::<ListHeader>(u32::from(b'u'), 0x43),
                &mut create,
            )
        };
        if dma_buf < 0 {
            self.stat("stat: packed DMA imports refused", 1);
            return Ok(None);
        }
        self.import_shared_fd(&external, dma_buf, span)
    }

    #[cfg(target_os = "linux")]
    fn import_shared_fd(
        &mut self,
        external: &ash::khr::external_memory_fd::Device,
        dma_buf: i32,
        span: u64,
    ) -> Result<Option<(vk::Buffer, vk::DeviceMemory)>, String> {
        let handle = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut properties = vk::MemoryFdPropertiesKHR::default();
        // SAFETY: `dma_buf` is a dma-buf descriptor we own.
        let queried =
            unsafe { external.get_memory_fd_properties(handle, dma_buf, &mut properties) };
        let device = self.gpu.device.clone();
        let close = || {
            // SAFETY: ours, and not imported.
            unsafe { libc::close(dma_buf) };
        };
        if queried.is_err() {
            close();
            self.stat("stat: dma-buf memory properties refused", 1);
            return Ok(None);
        }
        let addressable = self.gpu.buffer_device_address;
        let mut external_info = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
        let info = vk::BufferCreateInfo::default()
            .size(span)
            .usage(addressed_usage(
                // INDIRECT_BUFFER: dispatches read their group counts here.
                // UNIFORM_BUFFER, INDEX_BUFFER: draws read uniforms and
                // indices GPU work wrote here in place.
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::INDIRECT_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
                addressable,
            ))
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external_info);
        // SAFETY: valid create info; destroyed with the span.
        let buffer = match unsafe { device.create_buffer(&info, None) } {
            Ok(buffer) => buffer,
            Err(error) => {
                close();
                return Err(format!("vkCreateBuffer: {error}"));
            }
        };
        // SAFETY: the buffer is live.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let bits = properties.memory_type_bits & requirements.memory_type_bits;
        let refuse = |close: &dyn Fn()| {
            close();
            // SAFETY: unused buffer.
            unsafe { device.destroy_buffer(buffer, None) };
            Ok(None)
        };
        if bits == 0 || requirements.size > span {
            self.stat("stat: dma-buf imports refused (memory type or size)", 1);
            return refuse(&close);
        }
        let mut import = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(handle)
            .fd(dma_buf);
        let mut address_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(bits.trailing_zeros())
            .push_next(&mut import);
        if addressable {
            allocate = allocate.push_next(&mut address_flags);
        }
        // SAFETY: a successful import takes ownership of `dma_buf`.
        let memory = match unsafe { device.allocate_memory(&allocate, None) } {
            Ok(memory) => memory,
            Err(_) => {
                self.stat("stat: dma-buf imports refused (allocation)", 1);
                return refuse(&close);
            }
        };
        // SAFETY: fresh buffer and memory of the required size.
        if unsafe { device.bind_buffer_memory(buffer, memory, 0) }.is_err() {
            // SAFETY: unused buffer and memory.
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Ok(None);
        }
        // Imports expose existing pages. They can overlap or replace an
        // earlier import and contribute no bytes to the staging counters.
        self.stat("stat: dma-buf bytes imported", span);
        Ok(Some((buffer, memory)))
    }

    #[cfg(not(target_os = "linux"))]
    fn share_span(
        &mut self,
        _file: i32,
        _start: u64,
        _span: u64,
    ) -> Result<Option<(vk::Buffer, vk::DeviceMemory)>, String> {
        Ok(None)
    }

    /// `length` bytes of host memory at `pointer` as a storage buffer the
    /// GPU reads and writes in place (no copies): the buffer and the offset
    /// of `pointer` in it. `None` without host-memory import. The memory
    /// must stay mapped while the renderer lives; imports are kept per
    /// page-aligned span and reused.
    pub fn import_host(
        &mut self,
        pointer: *mut u8,
        length: u64,
    ) -> Result<Option<(vk::Buffer, u64)>, String> {
        let Some(host) = self.gpu.host_import.clone() else {
            return Ok(None);
        };
        const PAGE: usize = 4096;
        let start = pointer as usize & !(PAGE - 1);
        let offset = (pointer as usize - start) as u64;
        let Some(span) = offset
            .checked_add(length.max(1))
            .and_then(|bytes| bytes.checked_next_multiple_of(PAGE as u64))
        else {
            return Ok(None);
        };
        let alignment = self.gpu.host_import_alignment;
        // The caller only guarantees the guest pages in this span. Do
        // not round outward to the device's larger import alignment.
        if pointer.is_null()
            || !alignment.is_power_of_two()
            || ((start as u64 | span) & (alignment - 1)) != 0
        {
            return Ok(None);
        }
        if let Some((buffer, _)) = self.imported.get(&(start, span)) {
            return Ok(Some((*buffer, offset)));
        }
        if self.import_refused.contains(&(start, span)) {
            return Ok(None);
        }
        let handle = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut properties = vk::MemoryHostPointerPropertiesEXT::default();
        // SAFETY: `start` is a page-aligned host address the caller keeps
        // mapped (guest memory).
        let queried = unsafe {
            (host.fp().get_memory_host_pointer_properties_ext)(
                host.device(),
                handle,
                start as *const std::ffi::c_void,
                &mut properties,
            )
        }
        .result();
        if queried == Err(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE) {
            self.import_refused.insert((start, span));
            return Ok(None);
        }
        queried.map_err(vk_error("vkGetMemoryHostPointerPropertiesEXT"))?;
        let device = self.gpu.device.clone();
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle);
        let info = vk::BufferCreateInfo::default()
            .size(span)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut external);
        // SAFETY: valid create info; destroyed with the renderer.
        let buffer =
            unsafe { device.create_buffer(&info, None) }.map_err(vk_error("vkCreateBuffer"))?;
        // SAFETY: the buffer is live.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let bits = properties.memory_type_bits & requirements.memory_type_bits;
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(index) = (0..self.memory_types.memory_type_count).find(|index| {
            requirements.size <= span
                && bits & (1 << index) != 0
                && self.memory_types.memory_types[*index as usize]
                    .property_flags
                    .contains(coherent)
        }) else {
            // SAFETY: unused buffer.
            unsafe { device.destroy_buffer(buffer, None) };
            self.import_refused.insert((start, span));
            return Ok(None);
        };
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle)
            .host_pointer(start as *mut std::ffi::c_void);
        if span >= LARGE_ALLOCATION {
            eprintln!("gpu: {} MiB host import at {start:#x}", span >> 20);
        }
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(span)
            .memory_type_index(index)
            .push_next(&mut import);
        // SAFETY: the pointer is page aligned and `span` bytes stay mapped.
        let memory = match unsafe { device.allocate_memory(&allocate, None) } {
            Ok(memory) => memory,
            Err(_) => {
                // The caller copies instead.
                // SAFETY: unused buffer.
                unsafe { device.destroy_buffer(buffer, None) };
                self.import_refused.insert((start, span));
                return Ok(None);
            }
        };
        // SAFETY: fresh buffer and memory of the required size.
        if let Err(error) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: no work has referenced the buffer or its allocation.
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(vk_error("vkBindBufferMemory")(error));
        }
        self.imported.insert((start, span), (buffer, memory));
        Ok(Some((buffer, offset)))
    }

    #[track_caller]
    pub(crate) fn allocate(
        &self,
        requirements: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
    ) -> Result<vk::DeviceMemory, String> {
        self.allocate_with(requirements, flags, false)
    }

    /// `allocate`, and with `addressable` memory buffers bound to it can
    /// have device addresses (`buffer_address`).
    #[track_caller]
    pub(crate) fn allocate_with(
        &self,
        requirements: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
        addressable: bool,
    ) -> Result<vk::DeviceMemory, String> {
        // ECHORA_ALLOC_LOG (debugging): device memory allocated, summed by
        // caller, printed at each further GiB (frees are not counted).
        if std::env::var_os("ECHORA_ALLOC_LOG").is_some() {
            log_allocation(std::panic::Location::caller(), requirements.size);
        }
        // Allocations this large are unusual for guest-sized resources:
        // named with their caller, so a runaway size can be traced.
        if requirements.size >= LARGE_ALLOCATION {
            eprintln!(
                "gpu: {} MiB {flags:?} allocation at {}",
                requirements.size >> 20,
                std::panic::Location::caller()
            );
        }
        let index = (0..self.memory_types.memory_type_count)
            .find(|index| {
                requirements.memory_type_bits & (1 << index) != 0
                    && self.memory_types.memory_types[*index as usize]
                        .property_flags
                        .contains(flags)
            })
            .ok_or_else(|| format!("no memory type with {flags:?}"))?;
        let mut address_flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index);
        if addressable {
            info = info.push_next(&mut address_flags);
        }
        // SAFETY: valid allocate info; freed by the owner.
        unsafe { self.device().allocate_memory(&info, None) }.map_err(vk_error("vkAllocateMemory"))
    }

    /// The target for guest texture `key`, created (or recreated when its
    /// size or format changed) as needed.
    pub fn target(
        &mut self,
        key: u64,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<&Target, String> {
        // Keeps the mip levels an existing target was created with.
        let levels = self.targets.get(&key).map_or(1, |target| target.levels);
        self.target_with_levels(key, width, height, format, levels)
    }

    /// The target for guest texture `key` with `levels` mip levels (draws
    /// and compute passes may render into any of them).
    pub fn target_with_levels(
        &mut self,
        key: u64,
        width: u32,
        height: u32,
        format: vk::Format,
        levels: u32,
    ) -> Result<&Target, String> {
        let shape = crate::draw::ImageShape::D2 { layers: 1 };
        self.shaped_target(key, width, height, shape, format, levels)
    }

    /// Create a storage image at the guest's extent so that shader writes
    /// address the guest's texels. A retained image keeps its contents.
    pub fn guest_sized_target(
        &mut self,
        key: u64,
        width: u32,
        height: u32,
        shape: crate::draw::ImageShape,
        format: vk::Format,
        levels: u32,
    ) -> Result<(), String> {
        // An archived image comes back first: it is the key's image, so the
        // pending mark would otherwise wait for a later one.
        self.restore_archived_target(key)?;
        if !self.targets.contains_key(&key) {
            self.pending_unscaled.insert(key);
        }
        let scaled = !self
            .shaped_target(key, width, height, shape, format, levels)?
            .scale
            .is_one();
        if scaled {
            self.keep_unscaled(key)?;
        }
        Ok(())
    }

    /// The target for guest texture `key` as a `shape` image: a 3D one for
    /// volumes compute passes write (colour lookup tables).
    pub fn shaped_target(
        &mut self,
        key: u64,
        width: u32,
        height: u32,
        shape: crate::draw::ImageShape,
        format: vk::Format,
        levels: u32,
    ) -> Result<&Target, String> {
        self.restore_archived_target(key)?;
        let largest = width.max(height).max(shape.depth()).max(1);
        let levels = levels.clamp(1, 32 - largest.leading_zeros());
        let stale = self.targets.get(&key).is_some_and(|target| {
            (
                target.width,
                target.height,
                target.format,
                target.levels,
                target.shape,
            ) != (width, height, format, levels, shape)
        });
        if stale {
            self.targets_recreated += 1;
            if std::env::var_os("ECHORA_GPU_FLOW").is_some() {
                let old = &self.targets[&key];
                eprintln!(
                    "target {key:x} recreated: {}x{} {:?} levels {} {:?} -> {width}x{height} {format:?} levels {levels} {shape:?}",
                    old.width, old.height, old.format, old.levels, old.shape
                );
            }
            // The old image goes once the work recorded so far has run
            // (retired with this batch), not after a wait for it all.
            self.target_changes += 1;
            self.changed_targets.push(key);
            // A same-width replacement copies retained levels directly.
            // Convert them first if the longer chain requires guest size.
            let previous = &self.targets[&key];
            if previous.width == width
                && previous.format == format
                && previous.shape == (ImageShape::D2 { layers: 1 })
                && previous.shape == shape
                && !previous.scale.fits_mips(width, height, levels)
            {
                self.keep_unscaled(key)?;
            }
            let old = self.remove_target(key).unwrap();
            // The same memory taller or shorter, as the application
            // re-initializes a texture over it (a shadow map 2048 wide and
            // 2048 or 4096 high): rows both shapes have keep their texels,
            // as block-linear rows of one width lie alike in memory.
            let flat = |shape: ImageShape| matches!(shape, ImageShape::D2 { layers: 1 });
            if (old.width, old.format) == (width, format) && flat(old.shape) && flat(shape) {
                let result = self.create_target_keeping(key, &old, height, levels);
                self.retire_image(old);
                result?;
                return Ok(&self.targets[&key]);
            }
            self.retire_image(old);
        }
        if !self.targets.contains_key(&key) {
            let description = TargetDescription {
                width,
                height,
                shape,
                format,
                levels,
            };
            let scale = self.scale_for(key, description);
            let target = self.create_target(width, height, shape, format, levels, scale)?;
            if self.pending_unscaled.remove(&key) {
                self.mark_unscaled(key, description);
            }
            // Tiny targets (exposure values adapting from their previous
            // frame) start from guest memory, as on the console; mip chains
            // (bloom) start zeroed, as levels sampled before they are drawn
            // showed garbage. Other targets keep the device's initial
            // contents: zeroing them (or copying their guest bytes) lost the
            // 3D scene (measured on the trainer selection screen).
            self.targets_created += 1;
            let tiny = target.width * target.height <= 64;
            // (A block-compressed image cannot be cleared: its blocks
            // come in whole from `copy_block_plane`.)
            let zero = bc_block_bytes(target.format).is_none()
                && (target.levels > 1 || std::env::var_os("ECHORA_ZERO_TARGETS").is_some());
            self.register_views(&target);
            self.target_changes += 1;
            self.changed_targets.push(key);
            self.insert_target(key, target);
            if tiny {
                self.fresh_targets.push(key);
            } else if zero {
                self.zero_target(key)?;
            }
        }
        Ok(&self.targets[&key])
    }

    /// Replace a flat target at the same width and format, preserving
    /// the overlapping rows of each retained mip level.
    fn create_target_keeping(
        &mut self,
        key: u64,
        old: &Target,
        height: u32,
        levels: u32,
    ) -> Result<(), String> {
        let shape = ImageShape::D2 { layers: 1 };
        let target = self.create_target(old.width, height, shape, old.format, levels, old.scale)?;
        let compressed = bc_block_bytes(old.format).is_some();
        let retained = if old.layout == vk::ImageLayout::UNDEFINED {
            0
        } else {
            old.levels.min(levels)
        };
        let regions: Vec<_> = (0..retained)
            .filter_map(|mip_level| {
                let (width, old_height) = old.extent(mip_level);
                let (_, new_height) = target.extent(mip_level);
                let mut height = old_height.min(new_height);
                // A partial compressed block must end at both image edges.
                if compressed && old_height != new_height {
                    height -= height % 4;
                }
                let layers = vk::ImageSubresourceLayers {
                    aspect_mask: aspect(old.format),
                    mip_level,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                (height > 0).then_some(vk::ImageCopy {
                    src_subresource: layers,
                    dst_subresource: layers,
                    extent: vk::Extent3D {
                        width,
                        height,
                        depth: 1,
                    },
                    ..Default::default()
                })
            })
            .collect();
        self.targets_created += 1;
        self.register_views(&target);
        self.target_changes += 1;
        self.changed_targets.push(key);
        self.insert_target(key, target);
        if levels > 1 && retained < levels && !compressed {
            self.zero_target_levels(key, retained)?;
        }
        if regions.is_empty() {
            return Ok(());
        }
        self.transition(key, vk::ImageLayout::GENERAL)?;
        let commands = self.commands()?;
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        let image = self.targets[&key].image;
        // SAFETY: recording; both images are live and in GENERAL layout.
        unsafe {
            let device = &self.gpu.device;
            *self
                .stats
                .entry("stat: barriers in create_target_keeping")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            device.cmd_copy_image(
                commands,
                old.image,
                vk::ImageLayout::GENERAL,
                image,
                vk::ImageLayout::GENERAL,
                &regions,
            );
            *self
                .stats
                .entry("stat: barriers in create_target_keeping")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// Clear every mip level of a target to zero: images start with
    /// undefined contents, and levels the application samples before
    /// writing (a bloom chain's) would show garbage.
    fn zero_target(&mut self, key: u64) -> Result<(), String> {
        self.zero_target_levels(key, 0)
    }

    fn zero_target_levels(&mut self, key: u64, first_level: u32) -> Result<(), String> {
        self.transition(key, vk::ImageLayout::GENERAL)?;
        let commands = self.commands()?;
        let target = &self.targets[&key];
        let subresource = vk::ImageSubresourceRange {
            base_mip_level: first_level,
            level_count: target.levels - first_level,
            layer_count: target.shape.layers(),
            ..range(target.format)
        };
        // SAFETY: recording; the image is live and in GENERAL layout.
        unsafe {
            if is_depth(target.format) {
                self.gpu.device.cmd_clear_depth_stencil_image(
                    commands,
                    target.image,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearDepthStencilValue::default(),
                    &[subresource],
                );
            } else {
                self.gpu.device.cmd_clear_color_image(
                    commands,
                    target.image,
                    vk::ImageLayout::GENERAL,
                    &vk::ClearColorValue::default(),
                    &[subresource],
                );
            }
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            *self
                .stats
                .entry("stat: barriers in zero_target")
                .or_default() += 1;
            self.gpu.device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        Ok(())
    }

    pub fn existing_target(&self, key: u64) -> Option<&Target> {
        self.targets.get(&key)
    }

    pub fn target_info(&self, key: u64) -> Option<TargetInfo> {
        self.targets
            .get(&key)
            .map(TargetInfo::from)
            .or_else(|| self.archived_targets.get(&key).map(|target| target.info))
    }

    /// Whether a live allocation still has its initial undefined layout.
    pub fn target_is_undefined(&self, key: u64) -> bool {
        self.targets
            .get(&key)
            .is_some_and(|target| target.layout == vk::ImageLayout::UNDEFINED)
    }

    /// Retire an allocation that has no texels to keep under another key.
    pub fn discard_undefined_target(&mut self, key: u64) {
        if self.target_is_undefined(key) {
            self.discard_target(key);
        }
    }

    /// The guest has replaced all of this image's storage. Recorded commands
    /// still own the live allocation until their submission completes.
    pub fn discard_target(&mut self, key: u64) {
        if let Some(target) = self.remove_target(key) {
            self.retire_image(target);
        } else if self.remove_archive(key) {
            let index = self.guest_target_keys.binary_search(&key).unwrap();
            self.guest_target_keys.remove(index);
        } else {
            return;
        }
        self.fresh_targets.retain(|fresh| *fresh != key);
        self.target_changes += 1;
        self.changed_targets.push(key);
    }

    /// Schedule one lossless snapshot while the target is inactive. Leave
    /// the image resident until the copy completes and only use ring space
    /// available in this submission.
    pub fn queue_target_archive(&mut self, key: u64) -> Result<ArchiveRequest, String> {
        let Some(target) = self.targets.get(&key) else {
            return Ok(ArchiveRequest::Ineligible);
        };
        if target.layout == vk::ImageLayout::UNDEFINED
            || self.fresh_targets.contains(&key)
            || key >= STAGING_KEYS
        {
            return Ok(ArchiveRequest::Ineligible);
        }
        let Ok((_, size)) = self.archive_copy(key) else {
            return Ok(ArchiveRequest::Ineligible);
        };
        if !(1 << 20..=RING_SIZE).contains(&size) {
            return Ok(ArchiveRequest::Ineligible);
        }
        if self.pending_archives.contains_key(&key)
            || self.pending_archive_bytes + size > RING_SIZE
            || !self.slot.ring_fits(size, 16)
        {
            return Ok(ArchiveRequest::Deferred);
        }
        let image = target.image;
        let token = self.queue_target_archive_read(key)?;
        self.stat("stat: target archive readback bytes", size);
        self.pending_archives.insert(
            key,
            PendingArchive {
                read: Some(token),
                bytes: size,
                image: Some(image),
            },
        );
        self.pending_archive_bytes += size;
        Ok(ArchiveRequest::Queued)
    }

    fn cancel_target_archive(&mut self, key: u64) {
        let Some(archive) = self.pending_archives.get_mut(&key) else {
            return;
        };
        if archive.image.take().is_none() {
            return;
        }
        let Some(token) = archive.read else {
            return; // Already handed to the compression worker.
        };
        // Keep the token and budget until the fence retires. The GPU still
        // writes the full range, but the host only needs a completion marker.
        for slot in std::iter::once(&mut self.slot).chain(&mut self.spares) {
            if let Some((_, _, length)) = slot.pending_reads.iter_mut().find(|r| r.0 == token) {
                let saved = std::mem::take(length);
                self.stat(
                    "stat: cancelled archive host copy bytes avoided",
                    saved as u64,
                );
                break;
            }
        }
    }

    /// Start the archive worker with the caller's setup on its own thread.
    /// The first caller chooses the setup. Failure uses inline compression.
    pub fn start_archive_worker(&self, setup: impl FnOnce() + Send + 'static) {
        self.archive_compressor
            .get_or_init(|| ArchiveCompressor::start(setup));
    }

    /// Move completed copies to the compression worker and collect its
    /// results. A target remains live, and can cancel its archive, until
    /// the result is collected. The readback limit covers both stages.
    pub fn finish_target_archives(&mut self) -> Result<(), String> {
        if self.pending_archives.is_empty() {
            return Ok(());
        }
        let compressed: Vec<_> = self
            .archive_compressor
            .get()
            .and_then(Option::as_ref)
            .into_iter()
            .flat_map(|worker| worker.results.try_iter())
            .collect();
        for (key, bytes) in compressed {
            self.finish_target_archive(key, bytes);
        }
        let mut tokens: Vec<_> = self
            .pending_archives
            .values()
            .filter_map(|archive| archive.read)
            .collect();
        if tokens.is_empty() {
            return Ok(());
        }
        self.poll_completed()?;
        tokens.sort_unstable();
        let mut ready = self.take_reads(&tokens);
        let completed: Vec<_> = self
            .pending_archives
            .iter()
            .filter_map(|(&key, archive)| Some((key, ready.remove(&archive.read?)?)))
            .collect();
        for (key, raw) in completed {
            let archive = self.pending_archives.get_mut(&key).unwrap();
            archive.read = None;
            if archive.image.is_none() {
                self.finish_target_archive(key, None);
                continue;
            }
            let worker = self
                .archive_compressor
                .get_or_init(|| ArchiveCompressor::start(|| {}));
            let raw = match worker {
                Some(worker) => match worker.jobs.send((key, raw)) {
                    Ok(()) => continue,
                    Err(error) => error.0.1,
                },
                None => raw,
            };
            self.finish_target_archive(key, zstd::bulk::compress(&raw, 1).ok());
        }
        Ok(())
    }

    fn finish_target_archive(&mut self, key: u64, compressed: Option<Vec<u8>>) {
        let archive = self.pending_archives.remove(&key).unwrap();
        self.pending_archive_bytes -= archive.bytes;
        let Some(compressed) = compressed.filter(|bytes| bytes.len() < archive.bytes as usize)
        else {
            return;
        };
        let Some(target) = self
            .targets
            .get(&key)
            .filter(|target| Some(target.image) == archive.image)
        else {
            return;
        };
        let info = TargetInfo::from(target);
        use std::hash::Hasher;
        let mut hasher = crate::fast_map::FastHasher::default();
        hasher.write(&compressed);
        let hash = hasher.finish();
        let compressed = match self
            .archived_bytes
            .get(&hash)
            .and_then(std::sync::Weak::upgrade)
        {
            Some(shared) if shared.as_ref().as_ref() == compressed.as_slice() => shared,
            _ => {
                // Share the allocation already holding the compressed
                // bytes. Arc<[u8]> would copy the entire boxed slice.
                let shared = std::sync::Arc::new(compressed.into_boxed_slice());
                self.archived_bytes
                    .insert(hash, std::sync::Arc::downgrade(&shared));
                shared
            }
        };
        let target = self.targets.remove(&key).unwrap();
        self.retire_image(target);
        self.stat("stat: inactive target image bytes archived", archive.bytes);
        self.stat(
            "stat: inactive target compressed bytes",
            compressed.len() as u64,
        );
        self.archived_targets.insert(
            key,
            ArchivedTarget {
                info,
                decoded_bytes: archive.bytes as usize,
                hash,
                compressed,
            },
        );
        self.target_changes += 1;
        self.changed_targets.push(key);
    }

    /// The alignment of a uniform buffer bound in place (`Draw::uniforms_in_place`).
    pub fn uniform_offset_alignment(&self) -> u64 {
        self.gpu.uniform_offset_alignment
    }

    /// Required alignment of the actual Vulkan buffer offset, which can
    /// differ from the guest address after a pool or file mapping.
    pub fn storage_offset_alignment(&self) -> u64 {
        self.gpu.storage_offset_alignment
    }

    pub(crate) fn check_storage_descriptor(&self, offset: u64, range: u64) -> Result<(), String> {
        let alignment = self.storage_offset_alignment();
        if !offset.is_multiple_of(alignment) {
            return Err(format!(
                "storage offset {offset} requires alignment {alignment}"
            ));
        }
        if range == 0 || range > self.gpu.max_storage_range || offset.checked_add(range).is_none() {
            return Err(format!(
                "invalid storage range {offset}+{range} (maximum length {})",
                self.gpu.max_storage_range
            ));
        }
        Ok(())
    }

    /// Draws can bind 8-bit index buffers (`vk::IndexType::UINT8_KHR`).
    pub fn supports_uint8_indices(&self) -> bool {
        self.gpu.index_type_uint8
    }

    /// Remove the archive. The last target sharing the payload frees its bytes.
    fn remove_archive(&mut self, key: u64) -> bool {
        let Some(archive) = self.archived_targets.remove(&key) else {
            return false;
        };
        let hash = archive.hash;
        drop(archive);
        if self
            .archived_bytes
            .get(&hash)
            .is_some_and(|block| block.strong_count() == 0)
        {
            self.archived_bytes.remove(&hash);
        }
        true
    }

    /// Reconstitute an image before a command refers to it. Keep the
    /// archive until recording the upload has succeeded.
    pub fn restore_archived_target(&mut self, key: u64) -> Result<(), String> {
        let Some(archived) = self.archived_targets.get(&key) else {
            return Ok(());
        };
        let started = std::time::Instant::now();
        let info = archived.info;
        let compressed_bytes = archived.compressed.len() as u64;
        let decoded_bytes = archived.decoded_bytes;
        let compressed = archived.compressed.clone();
        let target = self.create_target(
            info.width,
            info.height,
            info.shape,
            info.format,
            info.levels,
            info.scale,
        )?;
        self.register_views(&target);
        self.targets.insert(key, target);
        // Zstd reads back previously decoded bytes. Keep those reads
        // off uncached mappings, which can be across PCIe.
        let direct = self.slot.ring.host_cached;
        let mut decode_us = 0;
        let restored = self.restore_target_with(key, decoded_bytes, |ring| {
            let decode = std::time::Instant::now();
            if direct {
                let written = zstd::bulk::decompress_to_buffer(&compressed, ring)
                    .map_err(|error| error.to_string())?;
                decode_us = decode.elapsed().as_micros() as u64;
                if written != ring.len() {
                    return Err("incomplete target archive".into());
                }
            } else {
                let bytes = zstd::bulk::decompress(&compressed, ring.len())
                    .map_err(|error| error.to_string())?;
                decode_us = decode.elapsed().as_micros() as u64;
                if bytes.len() != ring.len() {
                    return Err("incomplete target archive".into());
                }
                ring.copy_from_slice(&bytes);
            }
            Ok(())
        });
        drop(compressed);
        if let Err(error) = restored {
            let failed = self.targets.remove(&key).unwrap();
            self.retire_image(failed);
            return Err(error);
        }
        self.remove_archive(key);
        self.target_changes += 1;
        self.changed_targets.push(key);
        self.stat("stat: target archives restored", 1);
        if direct {
            self.stat(
                "stat: target archive bytes decoded in ring",
                decoded_bytes as u64,
            );
        }
        self.stat(
            "stat: restored target archive compressed bytes",
            compressed_bytes,
        );
        self.stat(
            "stat: restored target archive image bytes",
            decoded_bytes as u64,
        );
        self.stat("stat: target archive decode us", decode_us);
        self.stat(
            "stat: target archive restore us",
            started.elapsed().as_micros() as u64,
        );
        Ok(())
    }

    /// Bound GPU work per job so the GPU can start while recording
    /// continues. A single oversized job can trigger a GPU timeout.
    pub(crate) fn bound_submission(&mut self) -> Result<(), String> {
        if self.work_items >= self.batch.limit {
            self.flush_async()?;
        }
        self.reserve_occlusion_space()?;
        self.work_items += 1;
        Ok(())
    }

    /// Whether submissions are labelled (`label`).
    pub fn labelling() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("ECHORA_LAST_SUBMIT").is_some()
                || std::env::var_os("ECHORA_HANG_MARKERS").is_some()
                || std::env::var_os("ECHORA_SLOW_SUBMITS").is_some()
                || std::env::var_os("ECHORA_SUBMIT_LOG").is_some()
        })
    }

    /// Identify the next timed draw even if its setup flushes a submission.
    #[inline]
    pub fn next_draw_timing(
        &mut self,
        present: u64,
        shaders: (u64, u64),
        colors: &[u64],
        depth: Option<u64>,
    ) {
        if let Some(timer) = &mut self.timer {
            timer.next_draw(present, shaders, colors, depth);
        }
    }

    /// Identify the next timed dispatch independently of submission logs.
    #[inline]
    pub fn next_dispatch_timing(&mut self, present: u64, shader: u64) {
        if let Some(timer) = &mut self.timer {
            timer.next_dispatch(present, shader);
        }
    }

    pub(crate) fn time_item(&mut self, start: bool) {
        if let Some(timer) = self.timer.as_mut() {
            timer.item(
                &self.gpu.device,
                self.slot.commands,
                self.slot.fence,
                None,
                start,
            );
        }
    }

    /// Nested spans are charged to the enclosing item.
    pub(crate) fn time_span(&mut self, key: &str, start: bool) {
        if let Some(timer) = self.timer.as_mut() {
            timer.item(
                &self.gpu.device,
                self.slot.commands,
                self.slot.fence,
                Some(key),
                start,
            );
        }
    }

    /// Program creation totals since the last timing reset.
    pub fn shader_creation(&self) -> ShaderCreation {
        self.shader_creation.get()
    }

    /// Restart the timing report's totals (ECHORA_PROFILE_FROM).
    pub fn restart_timing(&mut self) {
        self.shader_creation.set(ShaderCreation::default());
        if let Some(timer) = self.timer.as_mut() {
            timer.restart();
        }
    }

    /// Debugging: name a piece of work in the current submission.
    pub fn label(&mut self, label: String) {
        if self.gpu.buffer_marker.is_some() && Self::hang_mark_kind(&label) {
            self.hang_mark(&label);
        }
        if self.labels.len() < 4096 {
            self.labels.push(label);
        }
    }

    /// ECHORA_HANG_MARKER_KINDS=draw,dispatch,upload,with_texels
    /// (debugging): mark only work
    /// whose label names one of these kinds ("present N <kind> ..."); all
    /// work is marked without it.
    fn hang_mark_kind(label: &str) -> bool {
        static KINDS: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
        let kinds = KINDS.get_or_init(|| {
            std::env::var("ECHORA_HANG_MARKER_KINDS")
                .ok()
                .map(|kinds| kinds.split(',').map(str::to_owned).collect())
        });
        kinds.as_ref().is_none_or(|kinds| {
            label
                .split_whitespace()
                .nth(2)
                .is_some_and(|kind| kinds.iter().any(|wanted| wanted == kind))
        })
    }

    /// ECHORA_HANG_MARKERS: a marker before the work `label` names, written
    /// when the GPU has finished what came before it.
    /// ECHORA_HANG_MARKER_STAGE=top writes it when the GPU reaches it
    /// instead (the work before it may still run), and
    /// ECHORA_HANG_MARKER_IN_PASS=1 leaves an open rendering pass open:
    /// together they mark the work without ordering it.
    fn hang_mark(&mut self, label: &str) {
        static TOP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let top = *TOP.get_or_init(|| {
            std::env::var_os("ECHORA_HANG_MARKER_STAGE").is_some_and(|value| value == "top")
        });
        static IN_PASS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let in_pass = *IN_PASS.get_or_init(|| {
            std::env::var_os("ECHORA_HANG_MARKER_IN_PASS").is_some_and(|value| value == "1")
        });
        let Some(marker) = self.gpu.buffer_marker.clone() else {
            return;
        };
        if self.hang.is_none() {
            let Ok(buffer) = self.host_buffer(4, vk::BufferUsageFlags::TRANSFER_DST) else {
                return;
            };
            buffer.write(0, &[0; 4]);
            self.hang = Some(HangMarkers {
                buffer,
                next: 0,
                labels: std::collections::VecDeque::new(),
                path: std::env::var_os("ECHORA_HANG_MARKERS").unwrap_or_default(),
            });
        }
        let commands = if in_pass {
            self.recording_commands()
        } else {
            self.commands()
        };
        let Ok(commands) = commands else {
            return;
        };
        let hang = self.hang.as_mut().unwrap();
        hang.next += 1;
        // SAFETY: a recording command buffer and a live buffer of 4 bytes.
        unsafe {
            marker.cmd_write_buffer_marker(
                commands,
                if top {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                } else {
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE
                },
                hang.buffer.buffer,
                0,
                hang.next,
            );
        }
        hang.labels.push_back((hang.next, label.to_owned()));
        if hang.labels.len() > 200_000 {
            hang.labels.pop_front();
        }
    }

    /// Debugging: the sizes of the renderer's caches.
    pub fn cache_sizes(&self) -> Vec<(&'static str, usize)> {
        let mut payloads = FastSet::default();
        let archive_bytes = self
            .archived_targets
            .values()
            .filter(|archive| payloads.insert(archive.compressed.as_ptr()))
            .map(|archive| archive.compressed.len())
            .sum();
        vec![
            ("targets", self.targets.len()),
            ("uploads", self.uploads.len()),
            (
                "retired uploads",
                std::iter::once(&self.slot)
                    .chain(&self.spares)
                    .map(|slot| slot.retired_uploads.len())
                    .chain([
                        self.binding_retirements.images.len(),
                        self.pool_retirements.len(),
                    ])
                    .sum(),
            ),
            ("samplers", self.samplers.len()),
            (
                "extra views",
                self.extra_views.values().map(FastMap::len).sum(),
            ),
            ("view infos", self.view_infos.len()),
            ("written", self.written.len()),
            ("pending reads", self.slot.pending_reads.len()),
            ("completed reads", self.completed_reads.len()),
            ("fresh targets", self.fresh_targets.len()),
            ("retained archive targets", self.archived_targets.len()),
            ("unique retained archive bytes", archive_bytes),
        ]
    }

    /// Vulkan image allocations held by each cache, including command
    /// buffers that still own images removed from either cache.
    pub fn image_allocation_bytes(&self) -> [(&'static str, u64); 3] {
        [
            (
                "target bytes",
                self.targets
                    .values()
                    .map(|image| image.allocation_bytes)
                    .sum(),
            ),
            (
                "upload bytes",
                self.uploads
                    .values()
                    .map(|(_, image)| image.allocation_bytes)
                    .sum(),
            ),
            (
                "retired image bytes",
                std::iter::once(&self.slot)
                    .chain(&self.spares)
                    .flat_map(|slot| &slot.retired_uploads)
                    .chain(&self.binding_retirements.images)
                    .chain(&self.pool_retirements)
                    .map(|image| image.allocation_bytes)
                    .sum(),
            ),
        ]
    }

    fn insert_target(&mut self, key: u64, target: Target) -> Option<Target> {
        let previous = self.targets.insert(key, target);
        if previous.is_none() && key < STAGING_KEYS {
            let index = self.guest_target_keys.binary_search(&key).unwrap_err();
            self.guest_target_keys.insert(index, key);
        }
        previous
    }

    fn remove_target(&mut self, key: u64) -> Option<Target> {
        self.cancel_target_archive(key);
        let target = self.targets.remove(&key)?;
        if key < STAGING_KEYS {
            let index = self.guest_target_keys.binary_search(&key).unwrap();
            self.guest_target_keys.remove(index);
        }
        Some(target)
    }

    /// Guest render-target keys in address order.
    pub fn target_keys_in_order(&self) -> &[u64] {
        &self.guest_target_keys
    }

    pub fn target_keys(&self) -> Vec<u64> {
        self.target_keys_in_order().to_vec()
    }

    /// Collect guest render-target keys in address order, reusing the buffer.
    pub fn collect_target_keys(&self, keys: &mut Vec<u64>) {
        keys.clear();
        keys.extend_from_slice(self.target_keys_in_order());
    }

    /// The largest 1D/2D image extent the device supports.
    pub fn max_image_extent(&self) -> u32 {
        // SAFETY: the instance and physical device are live.
        let limits = unsafe {
            self.gpu
                .instance
                .get_physical_device_properties(self.gpu.physical)
        }
        .limits;
        limits
            .max_image_dimension1_d
            .min(limits.max_image_dimension2_d)
    }

    /// Whether images of `format` can be storage images (compute writes).
    /// The UNORM twin an sRGB format stores through, when that twin
    /// supports storage.
    pub fn storage_twin(&self, format: vk::Format) -> Option<vk::Format> {
        let srgb = matches!(
            format,
            vk::Format::R8G8B8A8_SRGB | vk::Format::B8G8R8A8_SRGB
        );
        srgb_twin(format).filter(|twin| srgb && self.supports_storage(*twin))
    }

    /// The format a storage image binding views `format` as: the format
    /// the program declares (an unsigned or signed word format of the same
    /// texel size), else `format` itself or its storage twin.
    pub(crate) fn storage_view_format(
        &self,
        format: vk::Format,
        declared: Option<vk::Format>,
    ) -> Option<vk::Format> {
        if let Some(declared) = declared.filter(|declared| *declared != format) {
            return (uint_alias(format) == uint_alias(declared)).then_some(declared);
        }
        if self.supports_storage(format) {
            Some(format)
        } else {
            self.storage_twin(format)
        }
    }

    pub fn supports_storage(&self, format: vk::Format) -> bool {
        // SAFETY: the instance and physical device are live.
        unsafe {
            self.gpu
                .instance
                .get_physical_device_format_properties(self.gpu.physical, format)
        }
        .optimal_tiling_features
        .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
    }

    /// Whether this ASTC upload can use the renderer's sampled image layout.
    pub fn supports_astc_upload(
        &self,
        format: vk::Format,
        shape: crate::draw::ImageShape,
        width: u32,
        height: u32,
        levels: u32,
    ) -> bool {
        use crate::draw::ImageShape;
        let Some(twin) = self
            .gpu
            .texture_compression_astc_ldr
            .then(|| astc_srgb_twin(format))
            .flatten()
        else {
            return false;
        };
        let flags = match shape {
            ImageShape::D2 { .. } => vk::ImageCreateFlags::MUTABLE_FORMAT,
            ImageShape::Cube { .. } => {
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::CUBE_COMPATIBLE
            }
            _ => return false,
        };
        let views = [format, twin];
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&views);
        let info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .flags(flags)
            .push_next(&mut format_list);
        let mut properties = vk::ImageFormatProperties2::default();
        // SAFETY: the instance and physical device are live.
        let supported = unsafe {
            self.gpu
                .instance
                .get_physical_device_image_format_properties2(
                    self.gpu.physical,
                    &info,
                    &mut properties,
                )
        };
        let limits = properties.image_format_properties;
        supported.is_ok()
            && width <= limits.max_extent.width
            && height <= limits.max_extent.height
            && levels <= limits.max_mip_levels
            && shape.layers() <= limits.max_array_layers
    }

    /// The resolution scale a new target `key` of this extent gets: the
    /// renderer's for 2D targets larger than a few texels (tiny ones hold
    /// values such as exposure, not images).
    fn scale_for(&self, key: u64, description: TargetDescription) -> Scale {
        let TargetDescription { width, height, .. } = description;
        let scalable = could_scale(key, description)
            && !self.pending_unscaled.contains(&key)
            && !self.unscaled.contains(&(key, description))
            && self.scale.fits_mips(width, height, description.levels)
            && self.scale.apply(width.max(height)) <= self.max_image_extent();
        if scalable { self.scale } else { Scale::ONE }
    }

    /// Keep `description` at `key` at guest resolution. One that is never
    /// scaled needs no entry: `unscaled` keeps only marks that matter.
    fn mark_unscaled(&mut self, key: u64, description: TargetDescription) {
        if could_scale(key, description) {
            self.unscaled.insert((key, description));
        }
    }

    /// The common scale of a pass's attachments: targets bound with ones
    /// of another scale are kept unscaled from then on.
    pub(crate) fn attachment_scale(
        &mut self,
        colors: &[u64],
        depth: Option<u64>,
    ) -> Result<Scale, String> {
        if self.scale.is_one() {
            return Ok(Scale::ONE);
        }
        let attachments = || colors.iter().filter(|&&key| key != 0).chain(depth.iter());
        let mut scales = attachments().filter_map(|key| self.targets.get(key).map(|t| t.scale));
        let first = scales.next().unwrap_or(Scale::ONE);
        if scales.all(|scale| scale == first) {
            return Ok(first);
        }
        for key in attachments() {
            self.keep_unscaled(*key)?;
        }
        Ok(Scale::ONE)
    }

    /// Whether a texture binding of `source` samples a scaled target.
    /// The format a texture source's texels are in (a target's, or the
    /// decoded upload's).
    pub fn source_format(&self, source: &crate::draw::TextureSource) -> Option<vk::Format> {
        use crate::draw::TextureSource;
        match source {
            TextureSource::Target(key) | TextureSource::TargetView { key, .. } => {
                self.targets.get(key).map(|target| target.format)
            }
            TextureSource::Null => None,
            TextureSource::Upload { format, .. } => Some(*format),
        }
    }

    pub(crate) fn samples_scaled(&self, source: &crate::draw::TextureSource) -> bool {
        use crate::draw::TextureSource;
        match source {
            TextureSource::Target(key) | TextureSource::TargetView { key, .. } => self
                .targets
                .get(key)
                .is_some_and(|target| !target.scale.is_one()),
            TextureSource::Null | TextureSource::Upload { .. } => false,
        }
    }

    /// The renderer's resolution scale (shaders are translated for it).
    /// Chooses the render target scale. Call before any target exists.
    pub fn set_resolution_scale(&mut self, scale: Scale) {
        self.scale = scale;
    }

    /// Keep compiled shader binaries in `directory` and load them from
    /// there in later runs instead of compiling the same SPIR-V again.
    pub fn set_shader_cache(&mut self, directory: std::path::PathBuf) {
        self.shader_cache = Some(directory);
    }

    pub fn resolution_scale(&self) -> Scale {
        self.scale
    }

    /// Keep the current image at guest resolution, replacing a scaled
    /// image by a downscaled copy. Storage image writes use guest coordinates.
    /// If the key has no image, mark its next image.
    pub fn keep_unscaled(&mut self, key: u64) -> Result<(), String> {
        let Some(old) = self.targets.get(&key) else {
            self.pending_unscaled.insert(key);
            return Ok(());
        };
        let description = TargetDescription::from(old);
        if old.scale.is_one() {
            self.mark_unscaled(key, description);
            return Ok(());
        }
        let (width, height, shape, format, levels) =
            (old.width, old.height, old.shape, old.format, old.levels);
        self.transition(key, vk::ImageLayout::GENERAL)?;
        self.order_target(key)?;
        let target = self.create_target(width, height, shape, format, levels, Scale::ONE)?;
        self.register_views(&target);
        let old = self.insert_target(key, target).unwrap();
        let filter = if is_depth(format) || integer_format(format) {
            vk::Filter::NEAREST
        } else {
            vk::Filter::LINEAR
        };
        let new = &self.targets[&key];
        let blits: Vec<vk::ImageBlit> = (0..levels)
            .map(|level| {
                let layers = vk::ImageSubresourceLayers {
                    aspect_mask: range(format).aspect_mask,
                    mip_level: level,
                    base_array_layer: 0,
                    layer_count: shape.layers(),
                };
                let corner = |(width, height): (u32, u32)| vk::Offset3D {
                    x: width as i32,
                    y: height as i32,
                    z: 1,
                };
                vk::ImageBlit {
                    src_subresource: layers,
                    src_offsets: [vk::Offset3D::default(), corner(old.extent(level))],
                    dst_subresource: layers,
                    dst_offsets: [vk::Offset3D::default(), corner(new.extent(level))],
                }
            })
            .collect();
        let source = old.image;
        let destination = new.image;
        self.retire_image(old);
        self.mark_unscaled(key, description);
        self.descaled += 1;
        self.target_changes += 1;
        self.changed_targets.push(key);
        self.transition(key, vk::ImageLayout::GENERAL)?;
        let commands = self.commands()?;
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        // SAFETY: recording; both images are live and in GENERAL layout.
        unsafe {
            let device = &self.gpu.device;
            device.cmd_blit_image(
                commands,
                source,
                vk::ImageLayout::GENERAL,
                destination,
                vk::ImageLayout::GENERAL,
                &blits,
                filter,
            );
            *self
                .stats
                .entry("stat: barriers in keep_unscaled")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        Ok(())
    }

    fn create_target(
        &self,
        width: u32,
        height: u32,
        shape: crate::draw::ImageShape,
        format: vk::Format,
        levels: u32,
        scale: Scale,
    ) -> Result<Target, String> {
        let storage = if self.supports_storage(format) || self.storage_twin(format).is_some() {
            vk::ImageUsageFlags::STORAGE
        } else {
            vk::ImageUsageFlags::empty()
        };
        // A block-compressed target is never an attachment or a storage
        // image: draws write its blocks through an integer alias that is
        // copied in (`copy_block_plane`).
        let usage = if is_depth(format) {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else if bc_block_bytes(format).is_some() {
            vk::ImageUsageFlags::empty()
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT | storage
        } | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::TRANSFER_DST;
        let mut target = self.create_shaped_image(
            scale.apply(width),
            scale.apply(height),
            shape,
            format,
            usage,
            levels,
        )?;
        (target.width, target.height, target.scale) = (width, height, scale);
        Ok(target)
    }

    /// Keep target `from` (if any) under key `to` instead, dropping what
    /// `to` held.
    pub fn move_target(&mut self, from: u64, to: u64) -> Result<(), String> {
        self.restore_archived_target(from)?;
        let Some(target) = self.remove_target(from) else {
            return Ok(());
        };
        self.target_changes += 1;
        self.changed_targets.push(from);
        self.changed_targets.push(to);
        // What `to` held goes once the work recorded so far has run
        // (retired with this batch), not after a wait for it all.
        if let Some(replaced) = self.remove_target(to) {
            self.retire_image(replaced);
        } else if self.remove_archive(to) {
            let index = self.guest_target_keys.binary_search(&to).unwrap();
            self.guest_target_keys.remove(index);
        }
        if self.pending_unscaled.remove(&to) {
            self.mark_unscaled(to, TargetDescription::from(&target));
        }
        self.insert_target(to, target);
        let needs_initialization = self.fresh_targets.contains(&from);
        self.fresh_targets
            .retain(|fresh| *fresh != from && *fresh != to);
        if needs_initialization {
            self.fresh_targets.push(to);
        }
        Ok(())
    }

    /// Mark the pending target changes as consumed by binding invalidation.
    pub fn clear_changed_targets(&mut self) {
        self.changed_targets.clear();
    }

    /// Target changes that have not been consumed by binding invalidation.
    pub fn changed_targets(&self) -> &[u64] {
        &self.changed_targets
    }

    /// Targets created since the last call.
    pub fn take_fresh_targets(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.fresh_targets)
    }

    pub fn target_needs_initialization(&self, key: u64) -> bool {
        self.fresh_targets.contains(&key)
    }

    /// A write to a fresh target leaves some of its original texels intact.
    pub fn partial_write_needs_initialization(
        &self,
        key: u64,
        level: u32,
        layer: u32,
        rect: Option<[i32; 4]>,
    ) -> bool {
        if !self.target_needs_initialization(key) {
            return false;
        }
        let Some(target) = self.targets.get(&key) else {
            return false;
        };
        self.condition.is_some()
            || level != 0
            || layer != 0
            || target.levels > 1
            || target.shape.layers() > 1
            || target.shape.depth() > 1
            || rect.is_some_and(|rect| {
                let (width, height) = target.extent(level);
                let whole = [0, 0, width as i32, height as i32];
                clip(target.scaled(rect), whole) != whole
            })
    }

    /// Target `key` gets its contents otherwise (a clear or a copy): it
    /// needs no initialization.
    pub fn defined(&mut self, key: u64) {
        self.cancel_target_archive(key);
        self.fresh_targets.retain(|fresh| *fresh != key);
    }

    /// Initialize target `key` from a matching upload's subresources.
    pub fn initialize_target(
        &mut self,
        key: u64,
        source: &crate::draw::TextureSource,
    ) -> Result<(), String> {
        let crate::draw::TextureSource::Upload {
            key: upload,
            width,
            height,
            format,
            shape,
            levels,
            ..
        } = source
        else {
            return Err("target initialization needs a guest upload".into());
        };
        let target = self.targets.get(&key).ok_or("no such target")?;
        if (target.width, target.height, target.format, target.shape)
            != (*width, *height, *format, *shape)
        {
            return Err("upload and target differ".into());
        }
        let subresources =
            |(region, aspect_mask): (&crate::draw::UploadRegion, _)| vk::ImageSubresourceLayers {
                aspect_mask,
                mip_level: region.level,
                base_array_layer: region.layer,
                layer_count: 1,
            };
        let scaled = target.extent(0) != (*width, *height);
        let blit_filter = if scaled {
            // SAFETY: the instance and physical device are live.
            let features = unsafe {
                self.gpu
                    .instance
                    .get_physical_device_format_properties(self.gpu.physical, *format)
            }
            .optimal_tiling_features;
            if !features
                .contains(vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST)
            {
                return Err(format!("cannot initialize a scaled {format:?} image"));
            }
            if !is_depth(*format)
                && features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
            {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            }
        } else {
            vk::Filter::NEAREST
        };
        self.upload(source)?;
        let source = &self.uploads[upload].1;
        let target = &self.targets[&key];
        let regions = levels
            .iter()
            .filter(|region| {
                region.level < source.levels.min(target.levels) && region.layer < shape.layers()
            })
            .flat_map(|region| {
                transfer_aspects(aspect(*format)).map(move |aspect| (region, aspect))
            });
        let mut copies = Vec::new();
        let mut blits = Vec::new();
        if scaled {
            let corner = |width: u32, height: u32, depth: u32| vk::Offset3D {
                x: width as i32,
                y: height as i32,
                z: depth as i32,
            };
            blits.extend(regions.map(|(region, aspect)| {
                let layers = subresources((region, aspect));
                let (scaled_width, scaled_height) = target.extent(region.level);
                vk::ImageBlit {
                    src_subresource: layers,
                    src_offsets: [
                        vk::Offset3D::default(),
                        corner(region.width, region.height, region.depth),
                    ],
                    dst_subresource: layers,
                    dst_offsets: [
                        vk::Offset3D::default(),
                        corner(scaled_width, scaled_height, region.depth),
                    ],
                }
            }));
        } else {
            copies.extend(regions.map(|(region, aspect)| {
                let layers = subresources((region, aspect));
                vk::ImageCopy::default()
                    .src_subresource(layers)
                    .dst_subresource(layers)
                    .extent(vk::Extent3D {
                        width: region.width,
                        height: region.height,
                        depth: region.depth,
                    })
            }));
        }
        if copies.is_empty() && blits.is_empty() {
            return Ok(());
        }
        let (from, to) = (source.image, target.image);
        self.transition(key, vk::ImageLayout::GENERAL)?;
        let commands = self.commands()?;
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        // SAFETY: recording; both images are live and in GENERAL layout.
        unsafe {
            if scaled {
                self.gpu.device.cmd_blit_image(
                    commands,
                    from,
                    vk::ImageLayout::GENERAL,
                    to,
                    vk::ImageLayout::GENERAL,
                    &blits,
                    blit_filter,
                );
            } else {
                self.gpu.device.cmd_copy_image(
                    commands,
                    from,
                    vk::ImageLayout::GENERAL,
                    to,
                    vk::ImageLayout::GENERAL,
                    &copies,
                );
            }
            *self
                .stats
                .entry("stat: barriers in initialize_target")
                .or_default() += 1;
            self.gpu.device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// Select one mip and the layers addressed by the storage image shader.
    pub(crate) fn storage_image_view(
        &mut self,
        image: StorageImage,
        texture_type: u32,
        format: vk::Format,
    ) -> Result<vk::ImageView, String> {
        let StorageImage {
            target: key,
            level,
            base_layer,
            layer_count,
        } = image;
        let target = self.targets.get(&key).ok_or("no such target")?;
        if level >= target.levels {
            return Err(format!("level {level} of a {}-level target", target.levels));
        }
        let total = target.shape.layers();
        let own_type = own_view_type(target.shape);
        let view_type = match (texture_type, target.shape) {
            (0, ImageShape::D1 { .. }) => vk::ImageViewType::TYPE_1D,
            (1, ImageShape::D1 { .. }) => vk::ImageViewType::TYPE_1D_ARRAY,
            (2, ImageShape::D2 { .. } | ImageShape::Cube { .. }) => vk::ImageViewType::TYPE_2D,
            (3, ImageShape::D2 { .. } | ImageShape::Cube { .. }) => {
                vk::ImageViewType::TYPE_2D_ARRAY
            }
            _ => own_type,
        };
        let (base_layer, layer_count) = if view_type == vk::ImageViewType::TYPE_3D {
            // A storage volume's z coordinate selects a slice.
            (0, 1)
        } else {
            let available = total.saturating_sub(base_layer);
            if available == 0 || layer_count > available {
                return Err(format!(
                    "storage image layer range {base_layer}+{layer_count} exceeds {total} layers"
                ));
            }
            let layer_count = match view_type {
                vk::ImageViewType::TYPE_2D_ARRAY | vk::ImageViewType::TYPE_1D_ARRAY => {
                    if layer_count == 0 {
                        available
                    } else {
                        layer_count
                    }
                }
                _ => 1,
            };
            (base_layer, layer_count)
        };
        if format == target.format
            && view_type == own_type
            && base_layer == 0
            && layer_count == total
        {
            return self.level_view(key, level);
        }
        let cache = (
            target.image,
            ExtraView::StorageImage {
                format,
                view_type,
                level,
                base_layer,
                layer_count,
            },
        );
        if let Some(view) = self.extra_view(&cache) {
            return Ok(view);
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
        let info = vk::ImageViewCreateInfo::default()
            .image(target.image)
            .view_type(view_type)
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                base_mip_level: level,
                level_count: 1,
                base_array_layer: base_layer,
                layer_count,
                ..range(target.format)
            })
            .push_next(&mut usage);
        // SAFETY: the image is live; the view is destroyed with it.
        let view = unsafe { self.gpu.device.create_image_view(&info, None) }
            .map_err(vk_error("vkCreateImageView"))?;
        self.add_extra_view(cache, view);
        Ok(view)
    }

    pub(crate) fn level_view(&mut self, key: u64, level: u32) -> Result<vk::ImageView, String> {
        let target = self.targets.get(&key).ok_or("no such target")?;
        if target.levels == 1 && level == 0 {
            return Ok(target.view);
        }
        if level >= target.levels {
            return Err(format!("level {level} of a {}-level target", target.levels));
        }
        let cache = (target.image, ExtraView::Level(level));
        if let Some(view) = self.extra_view(&cache) {
            return Ok(view);
        }
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(target.view_usage);
        let info = vk::ImageViewCreateInfo::default()
            .image(target.image)
            .view_type(own_view_type(target.shape))
            .format(target.format)
            .subresource_range(vk::ImageSubresourceRange {
                base_mip_level: level,
                layer_count: target.shape.layers(),
                ..range(target.format)
            })
            .push_next(&mut usage);
        // SAFETY: the image is live; the view is destroyed with it.
        let view = unsafe { self.gpu.device.create_image_view(&info, None) }
            .map_err(vk_error("vkCreateImageView"))?;
        self.add_extra_view(cache, view);
        Ok(view)
    }

    /// A view of a single mip and layer, cube face, or volume slice.
    /// An sRGB or UNORM view selects how the attachment encodes writes.
    pub(crate) fn attachment_view(
        &mut self,
        key: u64,
        level: u32,
        layer: u32,
        view_format: Option<vk::Format>,
    ) -> Result<vk::ImageView, String> {
        let target = self.targets.get(&key).ok_or("no such target")?;
        if level >= target.levels {
            return Err(format!(
                "mip level {level} out of bounds (levels={}, extent={}x{}, format={:?}, layer={layer})",
                target.levels, target.width, target.height, target.format
            ));
        }
        // A volume's attachment is one slice of the level (a 3D view is no
        // attachment), viewed 2D through TYPE_2D_ARRAY_COMPATIBLE.
        let layers = match target.shape {
            ImageShape::D3 { depth } => (depth >> level).max(1),
            shape => shape.layers(),
        };
        if layer >= layers {
            return Err(format!(
                "level {level} layer {layer} of a {}-level {layers}-layer target",
                target.levels
            ));
        }
        let format = attachment_format(target.format, view_format);
        if format == target.format && layers == 1 && !matches!(target.shape, ImageShape::D3 { .. })
        {
            return self.level_view(key, level);
        }
        let cache = (
            target.image,
            ExtraView::Attachment {
                format,
                level,
                layer,
            },
        );
        if let Some(view) = self.extra_view(&cache) {
            return Ok(view);
        }
        let attachment = if is_depth(format) {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        };
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(attachment);
        let info = vk::ImageViewCreateInfo::default()
            .image(target.image)
            .view_type(if matches!(target.shape, ImageShape::D1 { .. }) {
                vk::ImageViewType::TYPE_1D
            } else {
                vk::ImageViewType::TYPE_2D
            })
            .format(format)
            .subresource_range(vk::ImageSubresourceRange {
                base_mip_level: level,
                base_array_layer: layer,
                ..range(format)
            })
            .push_next(&mut usage);
        // SAFETY: the image is live; the view is destroyed with it.
        let view = unsafe { self.gpu.device.create_image_view(&info, None) }
            .map_err(vk_error("vkCreateImageView"))?;
        self.add_extra_view(cache, view);
        Ok(view)
    }

    #[track_caller]
    fn create_shaped_image(
        &self,
        width: u32,
        height: u32,
        shape: crate::draw::ImageShape,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        levels: u32,
    ) -> Result<Target, String> {
        use crate::draw::ImageShape;
        let largest = width.max(height).max(shape.depth()).max(1);
        let levels = levels.clamp(1, 32 - largest.leading_zeros());
        let (image_type, flags) = match shape {
            ImageShape::D1 { .. } => (vk::ImageType::TYPE_1D, vk::ImageCreateFlags::empty()),
            ImageShape::D2 { .. } => (vk::ImageType::TYPE_2D, vk::ImageCreateFlags::empty()),
            // 2D views of its slices are a draw's attachments.
            ImageShape::D3 { .. } => (
                vk::ImageType::TYPE_3D,
                vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE,
            ),
            ImageShape::Cube { .. } => (
                vk::ImageType::TYPE_2D,
                vk::ImageCreateFlags::CUBE_COMPATIBLE,
            ),
        };
        // Formats with an sRGB twin may be viewed as either (an NVN texture
        // view's format): listed, so the driver keeps its compression.
        // Storage images stay single-format: sRGB formats have no storage
        // use, which a listed view format would need.
        // An sRGB format stores through its UNORM twin (image stores do
        // no sRGB encoding): STORAGE then applies to the twin's view only,
        // which EXTENDED_USAGE allows. A UNORM storage target keeps its
        // sRGB twin the same way (rendered through an NVN RGBA8_SRGB view,
        // as the game's window textures are): STORAGE stays with its own
        // format, and twin views name their usage (`twin_view_usage`).
        let store_twin = self.storage_twin(format);
        let unorm_with_twin =
            srgb_twin(format).is_some() && store_twin.is_none() && !is_srgb(format);
        let twin = srgb_twin(format).filter(|_| {
            !usage.contains(vk::ImageUsageFlags::STORAGE) || store_twin.is_some() || unorm_with_twin
        });
        // A storage target may also be written as unsigned words of its
        // texel size (a shader's R32UI view of an R11G11B10 or RGBA8
        // target): that alias is listed too.
        let alias = uint_alias(format)
            .filter(|alias| *alias != format && usage.contains(vk::ImageUsageFlags::STORAGE));
        let mut listed = vec![format];
        listed.extend(twin);
        listed.extend(alias);
        // R8 and R16 words may also be declared signed.
        listed.extend(alias.and_then(|alias| match alias {
            vk::Format::R8_UINT => Some(vk::Format::R8_SINT),
            vk::Format::R16_UINT => Some(vk::Format::R16_SINT),
            _ => None,
        }));
        listed.retain({
            let mut seen = Vec::new();
            move |format| {
                let new = !seen.contains(format);
                seen.push(*format);
                new
            }
        });
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&listed);
        let twin = twin.or(alias);
        let flags = if twin.is_some() {
            flags | vk::ImageCreateFlags::MUTABLE_FORMAT
        } else {
            flags
        };
        let flags = if (store_twin.is_some() || unorm_with_twin)
            && usage.contains(vk::ImageUsageFlags::STORAGE)
        {
            flags | vk::ImageCreateFlags::EXTENDED_USAGE
        } else {
            flags
        };
        let mut info = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(image_type)
            .format(format)
            .extent(vk::Extent3D {
                width,
                height: if image_type == vk::ImageType::TYPE_1D {
                    1
                } else {
                    height
                },
                depth: shape.depth(),
            })
            .mip_levels(levels)
            .array_layers(shape.layers())
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let mut uncompressed =
            vk::ImageCompressionControlEXT::default().flags(vk::ImageCompressionFlagsEXT::DISABLED);
        let uncompressed_depth = self.gpu.uncompressed_depth && is_depth(format);
        if info.array_layers > 1 {
            let mut query_formats = format_list;
            let mut query_compression = uncompressed;
            let mut query = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(format)
                .ty(image_type)
                .tiling(info.tiling)
                .usage(usage)
                .flags(flags);
            if twin.is_some() {
                query = query.push_next(&mut query_formats);
            }
            if uncompressed_depth {
                query = query.push_next(&mut query_compression);
            }
            let mut properties = vk::ImageFormatProperties2::default();
            // SAFETY: the instance and physical device are live.
            unsafe {
                self.gpu
                    .instance
                    .get_physical_device_image_format_properties2(
                        self.gpu.physical,
                        &query,
                        &mut properties,
                    )
            }
            .map_err(vk_error("vkGetPhysicalDeviceImageFormatProperties2"))?;
            let max_layers = properties.image_format_properties.max_array_layers;
            if info.array_layers > max_layers {
                return Err(format!(
                    "image has {} layers, but {format:?} supports at most {max_layers}",
                    info.array_layers
                ));
            }
        }
        if twin.is_some() {
            info = info.push_next(&mut format_list);
        }
        if uncompressed_depth {
            info = info.push_next(&mut uncompressed);
        }
        let device = self.device();
        // SAFETY: valid create info; destroyed by destroy_target.
        let image =
            unsafe { device.create_image(&info, None) }.map_err(vk_error("vkCreateImage"))?;
        // SAFETY: the image is live.
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let mut memory = vk::DeviceMemory::null();
        let mut view = vk::ImageView::null();
        let target = (|| {
            memory = self.allocate(requirements, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
            // SAFETY: fresh image and memory of the required size.
            unsafe { device.bind_image_memory(image, memory, 0) }
                .map_err(vk_error("vkBindImageMemory"))?;
            let view_usage = if store_twin.is_some() {
                usage & !vk::ImageUsageFlags::STORAGE
            } else {
                usage
            };
            let mut own_usage = vk::ImageViewUsageCreateInfo::default().usage(view_usage);
            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(own_view_type(shape))
                .format(format)
                .subresource_range(vk::ImageSubresourceRange {
                    level_count: levels,
                    layer_count: shape.layers(),
                    ..range(format)
                })
                .push_next(&mut own_usage);
            // SAFETY: as above.
            view = unsafe { device.create_image_view(&view_info, None) }
                .map_err(vk_error("vkCreateImageView"))?;
            let sampled_view = if has_stencil(format) {
                let depth_only = view_info.subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    ..view_info.subresource_range
                });
                // SAFETY: as above.
                unsafe { device.create_image_view(&depth_only, None) }
                    .map_err(vk_error("vkCreateImageView"))?
            } else {
                view
            };
            Ok(Target {
                image,
                view,
                sampled_view,
                shape,
                levels,
                memory,
                allocation_bytes: requirements.size,
                format,
                view_usage,
                width,
                height,
                scale: Scale::ONE,
                layout: vk::ImageLayout::UNDEFINED,
            })
        })();
        if target.is_err() {
            // SAFETY: construction did not publish any resource or record any use.
            // A resource whose creation failed still holds a null handle.
            unsafe {
                device.destroy_image_view(view, None);
                device.destroy_image(image, None);
                device.free_memory(memory, None);
            }
        }
        target
    }

    fn destroy_target(&mut self, target: Target) {
        self.texture_epoch += 1;
        for view in self.image_views.remove(&target.image).unwrap_or_default() {
            // (A view handle noted again for another image belongs to it.)
            if self
                .view_infos
                .get(&view)
                .is_some_and(|info| info.image == target.image)
            {
                self.view_infos.remove(&view);
            }
        }
        let extra: Vec<_> = self
            .extra_views
            .remove(&target.image)
            .unwrap_or_default()
            .into_values()
            .collect();
        let mut views = extra.clone();
        views.extend([target.view, target.sampled_view]);
        self.forget_pool_views(&views);
        // SAFETY: the batch containing the target's last use completed.
        unsafe {
            for view in extra {
                self.device().destroy_image_view(view, None);
            }
            if target.sampled_view != target.view {
                self.device().destroy_image_view(target.sampled_view, None);
            }
            self.device().destroy_image_view(target.view, None);
            self.device().destroy_image(target.image, None);
            self.device().free_memory(target.memory, None);
        }
    }

    /// Record a full barrier moving `key`'s image to `layout`. An image
    /// already there records nothing and leaves an open rendering pass open
    /// (a draw sampling a target would otherwise end the pass each time).
    #[track_caller]
    pub(crate) fn transition(&mut self, key: u64, layout: vk::ImageLayout) -> Result<(), String> {
        self.cancel_target_archive(key);
        if self.targets.get(&key).ok_or("no such target")?.layout == layout {
            return Ok(());
        }
        let commands = self.commands()?;
        let target = self.targets.get_mut(&key).ok_or("no such target")?;
        let was_undefined = target.layout == vk::ImageLayout::UNDEFINED;
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .old_layout(target.layout)
            .new_layout(layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(target.image)
            // Every level and layer: the whole image changes layout (other
            // levels and layers were left in UNDEFINED before).
            .subresource_range(vk::ImageSubresourceRange {
                level_count: vk::REMAINING_MIP_LEVELS,
                layer_count: vk::REMAINING_ARRAY_LAYERS,
                ..range(target.format)
            });
        target.layout = layout;
        if was_undefined && key < STAGING_KEYS {
            // An allocated target that had no contents was not eligible
            // for sampled storage aliases. Its first recorded use can
            // change a binding that was resolved to a guest upload.
            self.target_changes += 1;
            self.changed_targets.push(key);
        }
        self.time_span("transition", true);
        // SAFETY: recording; the image is live.
        unsafe {
            *self
                .stats
                .entry("stat: barriers in transition")
                .or_default() += 1;
            self.gpu.device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            )
        };
        self.time_span("transition", false);
        Ok(())
    }

    /// Whether one of these images has render or clear writes awaiting a barrier.
    pub(crate) fn rendering_pending(&self, images: impl IntoIterator<Item = vk::Image>) -> bool {
        images
            .into_iter()
            .any(|image| self.written.contains(&image))
    }

    /// Make earlier rendering visible before work that reads (or writes)
    /// `images`: one memory barrier when any of them was rendered to since
    /// the last one. Rendering passes are recorded one per draw, and
    /// nothing else orders a pass's attachment writes before a later
    /// sample, copy or read back of the same image (stale tiles otherwise).
    pub(crate) fn order_after_rendering(&mut self, images: &[vk::Image]) -> Result<(), String> {
        if !self.rendering_pending(images.iter().copied()) {
            return Ok(());
        }
        self.memory_barrier()
    }

    /// The game's nvnCommandBufferBarrier: its work so far is ordered
    /// before what follows and its writes made visible (a full barrier,
    /// ending an open pass, whatever the order and invalidate bits ask).
    /// `bits` (NVNbarrierBits) are counted per combination.
    pub fn guest_barrier(&mut self, bits: u64) -> Result<(), String> {
        static NAMES: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
        let names = NAMES.get_or_init(|| {
            (0..256)
                .map(|bits| &*format!("stat: guest barriers bits {bits:#04x}").leak())
                .collect()
        });
        let total = self.stats.entry("stat: guest barriers").or_default();
        *total += 1;
        // A run that hangs never reports its stats: the counts so far go
        // to the log every 20,000 barriers.
        let report = *total % 20_000 == 0;
        *self.stats.entry(names[(bits & 0xff) as usize]).or_default() += 1;
        if report {
            let mut counts: Vec<(&str, u64)> = self
                .stats
                .iter()
                .filter(|(name, _)| name.starts_with("stat: guest barriers"))
                .map(|(name, count)| (*name, *count))
                .collect();
            counts.sort_unstable();
            eprintln!("gpu: guest barriers so far {counts:?}");
        }
        self.memory_barrier()
    }

    /// A full dependency also orders all previous attachment writes.
    pub(crate) fn note_full_barrier(&mut self) {
        self.full_barrier_recorded = true;
        self.written.clear();
    }

    /// Check before requesting commands, which consumes this guarantee.
    pub(crate) fn full_barrier_is_last(&self) -> bool {
        self.recording && self.full_barrier_recorded
    }

    /// Order writes to indirect counts before expanding or copying them.
    /// A full barrier already covers both paths. Check before asking for
    /// the command buffer, which invalidates that state for the next use.
    /// Each path still needs its own barrier after writing the arguments.
    #[track_caller]
    pub(crate) fn count_commands(
        &mut self,
        reader: CountReader,
    ) -> Result<vk::CommandBuffer, String> {
        let ordered = self.full_barrier_is_last();
        let commands = self.commands()?;
        let (stage, access) = match reader {
            CountReader::Compute => {
                // Otherwise a previous condition could gate the count program.
                self.end_condition();
                (
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::AccessFlags::SHADER_READ,
                )
            }
            CountReader::Copy => (
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_READ,
            ),
        };
        if !ordered {
            let written = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(access);
            // SAFETY: recording outside rendering. Both operations run
            // on the same graphics and compute queue as earlier writes.
            unsafe {
                self.gpu.device.cmd_pipeline_barrier(
                    commands,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    stage,
                    vk::DependencyFlags::empty(),
                    &[written],
                    &[],
                    &[],
                );
            }
            *self.stats.entry("stat: barriers in draw").or_default() += 1;
        }
        Ok(commands)
    }

    /// A full memory barrier; everything written before is visible after.
    #[track_caller]
    pub(crate) fn memory_barrier(&mut self) -> Result<(), String> {
        if self.full_barrier_is_last() {
            // The previous barrier already orders all earlier work before
            // later work.
            self.stat("stat: redundant full barriers", 1);
            return Ok(());
        }
        let commands = self.commands()?;
        // Also cover host uploads so a following dispatch can reuse
        // this dependency for its uniforms and storage buffers.
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        self.time_span("memory_barrier", true);
        // SAFETY: recording outside rendering.
        unsafe {
            *self
                .stats
                .entry("stat: barriers in memory_barrier")
                .or_default() += 1;
            self.gpu.device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            )
        };
        self.time_span("memory_barrier", false);
        self.note_full_barrier();
        self.hazard_barriers += 1;
        Ok(())
    }

    /// Order a transfer reading or writing target `key` after rendering.
    fn order_target(&mut self, key: u64) -> Result<(), String> {
        let image = self.targets.get(&key).ok_or("no such target")?.image;
        self.order_after_rendering(&[image])
    }

    /// Copy level 0 of volume target `volume` (its `depth` slices) into
    /// the array layers of target `alias`, created beside it.
    fn volume_as_layers(
        &mut self,
        volume: u64,
        alias: u64,
        width: u32,
        height: u32,
        depth: u32,
        format: vk::Format,
    ) -> Result<(), String> {
        use crate::draw::ImageShape;
        // At guest size, as the volume itself (volumes are never scaled):
        // the copy below maps texels one to one.
        self.guest_sized_target(
            alias,
            width,
            height,
            ImageShape::D2 { layers: depth },
            format,
            1,
        )?;
        self.transition(volume, vk::ImageLayout::GENERAL)?;
        self.transition(alias, vk::ImageLayout::GENERAL)?;
        self.order_target(volume)?;
        self.order_target(alias)?;
        let commands = self.commands()?;
        let (from, to) = (&self.targets[&volume], &self.targets[&alias]);
        let aspect = range(format).aspect_mask;
        let region = vk::ImageCopy {
            src_subresource: vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            },
            src_offset: vk::Offset3D::default(),
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: depth,
            },
            dst_offset: vk::Offset3D::default(),
            // The images' own sizes bound the copy (a scaled image is not
            // its guest size).
            extent: vk::Extent3D {
                width: from.extent(0).0.min(to.extent(0).0),
                height: from.extent(0).1.min(to.extent(0).1),
                depth,
            },
        };
        let after = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        // SAFETY: recording outside rendering; both images are live and in
        // GENERAL layout; a volume's depth maps to the array's layers
        // (Vulkan 1.1).
        unsafe {
            let device = &self.gpu.device;
            device.cmd_copy_image(
                commands,
                from.image,
                vk::ImageLayout::GENERAL,
                to.image,
                vk::ImageLayout::GENERAL,
                &[region],
            );
            *self
                .stats
                .entry("stat: barriers in volume_as_layers")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[after],
                &[],
                &[],
            );
        }
        Ok(())
    }

    /// One reusable integer attachment per color slot. Its texels hold the
    /// compressed blocks of the mip and plane selected for a draw.
    pub fn block_attachment(
        &mut self,
        slot: usize,
        size: (u32, u32),
        format: vk::Format,
    ) -> Result<u64, String> {
        if slot >= 8 {
            return Err("block attachment index outside the eight color slots".into());
        }
        let key = STAGING_KEYS + 2 + slot as u64;
        self.guest_sized_target(key, size.0, size.1, ImageShape::D2 { layers: 1 }, format, 1)?;
        Ok(key)
    }

    /// Copy one plane between a compressed image and its integer attachment.
    /// Vulkan measures the copy extent in the source image's texels.
    pub fn copy_block_plane(
        &mut self,
        from: (u64, u32, u32),
        to: (u64, u32, u32),
    ) -> Result<(), String> {
        let plane = |(key, level, plane): (u64, u32, u32)| {
            let target = self.targets.get(&key).ok_or("no such block copy target")?;
            let volume = matches!(target.shape, ImageShape::D3 { .. });
            if level >= target.levels
                || plane
                    >= if volume {
                        (target.shape.depth() >> level).max(1)
                    } else {
                        target.shape.layers()
                    }
            {
                return Err("block copy outside the image subresources");
            }
            let subresource = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: level,
                base_array_layer: if volume { 0 } else { plane },
                layer_count: 1,
            };
            let offset = vk::Offset3D {
                z: if volume { plane as i32 } else { 0 },
                ..Default::default()
            };
            Ok((
                subresource,
                offset,
                target.extent(level),
                target.image,
                target.format,
            ))
        };
        let (src_subresource, src_offset, (width, height), source, source_format) = plane(from)?;
        let (dst_subresource, dst_offset, dst_size, destination, dst_format) = plane(to)?;
        let compressed_dst = bc_block_bytes(dst_format);
        let (block_bytes, compressed, plain, plain_format) =
            match (bc_block_bytes(source_format), compressed_dst) {
                (Some(bytes), None) => (bytes, (width, height), dst_size, dst_format),
                (None, Some(bytes)) => (bytes, dst_size, (width, height), source_format),
                _ => {
                    return Err("block copy requires a compressed and an uncompressed image".into());
                }
            };
        let expected = if block_bytes == 8 {
            vk::Format::R32G32_UINT
        } else {
            vk::Format::R32G32B32A32_UINT
        };
        if uint_alias(plain_format) != Some(expected)
            || plain != (compressed.0.div_ceil(4), compressed.1.div_ceil(4))
        {
            return Err("block copy images have incompatible texel sizes or extents".into());
        }
        self.transition(from.0, vk::ImageLayout::GENERAL)?;
        self.transition(to.0, vk::ImageLayout::GENERAL)?;
        self.order_target(from.0)?;
        self.order_target(to.0)?;
        let region = vk::ImageCopy {
            src_subresource,
            src_offset,
            dst_subresource,
            dst_offset,
            extent: vk::Extent3D {
                width,
                height,
                depth: 1,
            },
        };
        // A direct uncompressed-to-compressed copy implicitly multiplies
        // its destination extent by four. At a partial block that would
        // pass the image edge. Buffer copies specify each extent separately.
        if compressed_dst.is_some() && (compressed.0 % 4 != 0 || compressed.1 % 4 != 0) {
            let row_bytes = u64::from(width) * u64::from(block_bytes);
            let rows_per_copy = (RING_SIZE / row_bytes).max(1) as u32;
            for y in (0..height).step_by(rows_per_copy as usize) {
                let rows = rows_per_copy.min(height - y);
                let (buffer, offset) = self.ring_alloc(row_bytes * u64::from(rows), 16)?;
                let transfer = |subresource, mut origin: vk::Offset3D, row, width, height| {
                    origin.y += row as i32;
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset)
                        .image_subresource(subresource)
                        .image_offset(origin)
                        .image_extent(vk::Extent3D {
                            width,
                            height,
                            depth: 1,
                        })
                };
                let read = transfer(src_subresource, src_offset, y, width, rows);
                let write = transfer(
                    dst_subresource,
                    dst_offset,
                    y * 4,
                    compressed.0,
                    (rows * 4).min(compressed.1 - y * 4),
                );
                let visible = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                let commands = self.commands()?;
                // SAFETY: both copies fit the reserved ring range. The second
                // consumes the first copy's bytes after the transfer barrier.
                unsafe {
                    let device = self.device();
                    device.cmd_copy_image_to_buffer(
                        commands,
                        source,
                        vk::ImageLayout::GENERAL,
                        buffer,
                        &[read],
                    );
                    device.cmd_pipeline_barrier(
                        commands,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[visible],
                        &[],
                        &[],
                    );
                    device.cmd_copy_buffer_to_image(
                        commands,
                        buffer,
                        destination,
                        vk::ImageLayout::GENERAL,
                        &[write],
                    );
                }
            }
        } else {
            let commands = self.commands()?;
            // SAFETY: the matching block grids fit the selected subresources.
            unsafe {
                self.device().cmd_copy_image(
                    commands,
                    source,
                    vk::ImageLayout::GENERAL,
                    destination,
                    vk::ImageLayout::GENERAL,
                    &[region],
                );
            }
        }
        let commands = self.commands()?;
        let after = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
        // SAFETY: the completed plane copy is visible to subsequent work.
        unsafe {
            self.device().cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[after],
                &[],
                &[],
            );
        }
        self.stat("stat: barriers in copy_blocks", 1);
        self.defined(to.0);
        Ok(())
    }

    /// Copy `source` rect (x, y, width, height) of target `from` into
    /// `destination` rect of target `to`, scaling (linear filter) when the
    /// sizes differ. Rects are clipped to their targets.
    pub fn copy_target(
        &mut self,
        from: u64,
        source: [i32; 4],
        to: u64,
        destination: [i32; 4],
    ) -> Result<(), String> {
        self.copy_target_level((from, 0, 0), source, (to, 0, 0), destination)
    }

    /// Copy between selected mip levels and array layers or volume slices,
    /// with rectangles in their guest texel grids.
    pub fn copy_target_level(
        &mut self,
        from: (u64, u32, u32),
        source: [i32; 4],
        to: (u64, u32, u32),
        destination: [i32; 4],
    ) -> Result<(), String> {
        self.blit_target_level(from, source, to, destination, None)
    }

    fn blit_target_level(
        &mut self,
        (from, source_level, source_layer): (u64, u32, u32),
        source: [i32; 4],
        (to, destination_level, destination_layer): (u64, u32, u32),
        destination: [i32; 4],
        output_filter: Option<vk::Filter>,
    ) -> Result<(), String> {
        if (from, source_level, source_layer) == (to, destination_level, destination_layer) {
            return Err("copy within one render target subresource".into());
        }
        let plane_bounds = |key: u64, level: u32, plane: u32| -> Result<_, String> {
            let target = self.targets.get(&key).ok_or("no such copy target")?;
            if level >= target.levels {
                return Err("texture copy mip level is outside the render target".into());
            }
            let (layer, z) = match target.shape {
                ImageShape::D3 { depth } if plane < (depth >> level).max(1) => (0, plane as i32),
                shape if plane < shape.layers() => (plane, 0),
                _ => return Err("texture copy plane is outside the render target".into()),
            };
            let (width, height) = target.extent(level);
            Ok(([0, 0, width as i32, height as i32], layer, z))
        };
        let (source_bounds, source_layer, source_z) =
            plane_bounds(from, source_level, source_layer)?;
        let (destination_bounds, destination_layer, destination_z) =
            plane_bounds(to, destination_level, destination_layer)?;
        let source = clip(self.targets[&from].scaled(source), source_bounds);
        let destination = clip(self.targets[&to].scaled(destination), destination_bounds);
        if source[2] <= 0 || source[3] <= 0 || destination[2] <= 0 || destination[3] <= 0 {
            return Ok(());
        }
        self.transition(from, vk::ImageLayout::GENERAL)?;
        self.transition(to, vk::ImageLayout::GENERAL)?;
        let commands = self.commands()?;
        let (source_target, destination_target) = (&self.targets[&from], &self.targets[&to]);
        if aspect(source_target.format) != aspect(destination_target.format)
            || (is_depth(source_target.format) && source_target.format != destination_target.format)
        {
            return Err("texture copy between incompatible depth or stencil formats".into());
        }
        let corners = |[x, y, width, height]: [i32; 4], z| {
            [
                vk::Offset3D { x, y, z },
                vk::Offset3D {
                    x: x + width,
                    y: y + height,
                    z: z + 1,
                },
            ]
        };
        let subresource = |aspect_mask, mip_level, base_array_layer| vk::ImageSubresourceLayers {
            aspect_mask,
            mip_level,
            base_array_layer,
            layer_count: 1,
        };
        // Equal depth tests can follow an unscaled copy of the prepass.
        // Transfer its texels directly without introducing blit sampling.
        let is_2d = |shape| matches!(shape, ImageShape::D2 { .. } | ImageShape::Cube { .. });
        let exact_depth_copy = is_depth(source_target.format)
            && is_2d(source_target.shape)
            && is_2d(destination_target.shape)
            && source[2..] == destination[2..]
            && output_filter.is_none();
        // A slice uses a Z offset for a 3D image and a base array layer
        // for a 2D array. Vulkan supports both in a direct, unscaled copy.
        let volume = matches!(source_target.shape, ImageShape::D3 { .. })
            || matches!(destination_target.shape, ImageShape::D3 { .. });
        let exact_volume_copy = volume
            && !matches!(source_target.shape, ImageShape::D1 { .. })
            && !matches!(destination_target.shape, ImageShape::D1 { .. })
            && source_target.format == destination_target.format
            && single_plane_bytes(source_target.format) != 0
            && source[2..] == destination[2..]
            && output_filter.is_none();
        if volume && !exact_volume_copy && (source_layer != 0 || destination_layer != 0) {
            return Err("blit between a volume and a nonzero array layer".into());
        }
        let filter = output_filter.unwrap_or_else(|| {
            if is_depth(source_target.format)
                || integer_format(source_target.format)
                || source[2..] == destination[2..]
            {
                vk::Filter::NEAREST
            } else {
                vk::Filter::LINEAR
            }
        });
        let barrier = |target: &Target, mip_level, layer, src, dst| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(target.image)
                .subresource_range(vk::ImageSubresourceRange {
                    base_mip_level: mip_level,
                    base_array_layer: layer,
                    ..range(target.format)
                })
        };
        let read_write = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let before = [
            barrier(
                source_target,
                source_level,
                source_layer,
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_READ,
            ),
            barrier(
                destination_target,
                destination_level,
                destination_layer,
                read_write,
                vk::AccessFlags::TRANSFER_WRITE,
            ),
        ];
        let after = barrier(
            destination_target,
            destination_level,
            destination_layer,
            vk::AccessFlags::TRANSFER_WRITE,
            read_write,
        );
        // SAFETY: recording; both images are live and in GENERAL layout.
        unsafe {
            let device = &self.gpu.device;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &before,
            );
            let aspects = transfer_aspects(aspect(source_target.format));
            if exact_depth_copy || exact_volume_copy {
                let regions: Vec<_> = aspects
                    .map(|aspect_mask| {
                        vk::ImageCopy::default()
                            .src_subresource(subresource(aspect_mask, source_level, source_layer))
                            .src_offset(corners(source, source_z)[0])
                            .dst_subresource(subresource(
                                aspect_mask,
                                destination_level,
                                destination_layer,
                            ))
                            .dst_offset(corners(destination, destination_z)[0])
                            .extent(vk::Extent3D {
                                width: source[2] as u32,
                                height: source[3] as u32,
                                depth: 1,
                            })
                    })
                    .collect();
                device.cmd_copy_image(
                    commands,
                    source_target.image,
                    vk::ImageLayout::GENERAL,
                    destination_target.image,
                    vk::ImageLayout::GENERAL,
                    &regions,
                );
            } else {
                let regions: Vec<_> = aspects
                    .map(|aspect_mask| {
                        vk::ImageBlit::default()
                            .src_subresource(subresource(aspect_mask, source_level, source_layer))
                            .src_offsets(corners(source, source_z))
                            .dst_subresource(subresource(
                                aspect_mask,
                                destination_level,
                                destination_layer,
                            ))
                            .dst_offsets(corners(destination, destination_z))
                    })
                    .collect();
                device.cmd_blit_image(
                    commands,
                    source_target.image,
                    vk::ImageLayout::GENERAL,
                    destination_target.image,
                    vk::ImageLayout::GENERAL,
                    &regions,
                    filter,
                );
            }
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[after],
            );
        };
        self.stat("stat: barriers in copy_target", 2);
        if exact_depth_copy {
            self.stat("stat: direct depth target copies", 1);
        }
        self.defined(to);
        Ok(())
    }

    /// Clear `rect` (x, y, width, height; the whole target when None) of a
    /// color target to `color`.
    pub fn clear_color(
        &mut self,
        key: u64,
        rect: Option<[i32; 4]>,
        color: vk::ClearColorValue,
    ) -> Result<(), String> {
        self.clear_color_level(key, 0, 0, rect, color)
    }

    /// Clear `rect` of mip level `level` of array layer `layer` of a color
    /// target (see `clear_color`).
    pub fn clear_color_level(
        &mut self,
        key: u64,
        level: u32,
        layer: u32,
        rect: Option<[i32; 4]>,
        color: vk::ClearColorValue,
    ) -> Result<(), String> {
        self.clear_color_view(
            (key, level, layer),
            None,
            rect,
            color,
            vk::ColorComponentFlags::RGBA,
        )
    }

    /// Clear selected channels of a color attachment, using its view format.
    pub fn clear_color_view(
        &mut self,
        (key, level, layer): (u64, u32, u32),
        view_format: Option<vk::Format>,
        rect: Option<[i32; 4]>,
        color: vk::ClearColorValue,
        mask: vk::ColorComponentFlags,
    ) -> Result<(), String> {
        if mask.is_empty() {
            return Ok(());
        }
        let target = self.targets.get(&key).ok_or("no such target")?;
        if bc_block_bytes(target.format).is_some() {
            return Err("clearing a compressed image requires a compatible block view".into());
        }
        let depth = target.shape.depth().checked_shr(level).unwrap_or(0).max(1);
        let planes = depth.max(target.shape.layers());
        if level >= target.levels || layer >= planes {
            return Err(format!(
                "level {level} plane {layer} of a {}-level target with {planes} planes at this level",
                target.levels
            ));
        }
        let (whole_width, whole_height) = target.extent(level);
        let format = attachment_format(target.format, view_format);
        let reinterpret = format != target.format;
        let whole = [0, 0, whole_width as i32, whole_height as i32];
        let rect = rect.map(|rect| target.scaled(rect));
        let [x, y, width, height] = clip(rect.unwrap_or(whole), whole);
        if [x, y, width, height] != whole {
            self.partial_clears += 1;
        }
        if width <= 0 || height <= 0 {
            return Ok(());
        }
        self.reserve_occlusion_space()?;
        if mask != vk::ColorComponentFlags::RGBA {
            self.stat("stat: masked color clears", 1);
            // SAFETY: the union contains four initialized 32-bit words.
            let words = unsafe { color.uint32 };
            return self.clear_with_shader(
                (key, level, layer),
                (whole_width, whole_height),
                [x, y, width, height],
                crate::draw::ShaderClear::Color {
                    format,
                    words,
                    mask,
                },
            );
        }
        // A transfer clear covers the entire depth of a volume mip.
        if [x, y, width, height] == whole && depth == 1 && self.condition.is_none() && !reinterpret
        {
            self.transition(key, vk::ImageLayout::GENERAL)?;
            self.order_target(key)?;
            let commands = self.commands()?;
            let target = &self.targets[&key];
            // SAFETY: recording; the image is in GENERAL layout.
            unsafe {
                self.gpu.device.cmd_clear_color_image(
                    commands,
                    target.image,
                    vk::ImageLayout::GENERAL,
                    &color,
                    &[vk::ImageSubresourceRange {
                        base_mip_level: level,
                        base_array_layer: layer,
                        ..range(target.format)
                    }],
                )
            };
            self.written.insert(target.image);
            return Ok(());
        }
        // Attachment clears support scissoring and conditional rendering.
        self.prepare_condition()?;
        self.begin_rendering(&[key], &[level], &[layer], &[view_format], None, [0; 4])?;
        self.apply_condition()?;
        let commands = self.recording_commands()?;
        let attachment = vk::ClearAttachment {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            color_attachment: 0,
            clear_value: vk::ClearValue { color },
        };
        let rect = vk::ClearRect {
            rect: vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D {
                    width: width as u32,
                    height: height as u32,
                },
            },
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: inside the rendering begun above.
        unsafe {
            self.gpu
                .device
                .cmd_clear_attachments(commands, &[attachment], &[rect]);
        }
        Ok(())
    }

    /// Clear the depth and/or stencil of array layer `layer` of a depth
    /// target within `rect`.
    pub fn clear_depth_stencil(
        &mut self,
        key: u64,
        layer: u32,
        rect: Option<[i32; 4]>,
        depth: Option<f32>,
        stencil: Option<u32>,
    ) -> Result<(), String> {
        self.clear_depth_stencil_level(key, (0, layer), rect, depth, stencil)
    }

    /// Clear depth and/or stencil of the selected mip and array layer.
    pub fn clear_depth_stencil_level(
        &mut self,
        key: u64,
        (level, layer): (u32, u32),
        rect: Option<[i32; 4]>,
        depth: Option<f32>,
        stencil: Option<u32>,
    ) -> Result<(), String> {
        let target = self.targets.get(&key).ok_or("no such target")?;
        if level >= target.levels {
            return Err(format!(
                "mip level {level} of a {}-level depth target",
                target.levels
            ));
        }
        let format = target.format;
        let mut aspects = vk::ImageAspectFlags::empty();
        if depth.is_some() {
            aspects |= vk::ImageAspectFlags::DEPTH;
        }
        if stencil.is_some() && has_stencil(format) {
            aspects |= vk::ImageAspectFlags::STENCIL;
        }
        if aspects.is_empty() {
            return Ok(());
        }
        let (whole_width, whole_height) = target.extent(level);
        let whole = [0, 0, whole_width as i32, whole_height as i32];
        let rect = rect.map(|rect| target.scaled(rect));
        let [x, y, width, height] = clip(rect.unwrap_or(whole), whole);
        if width <= 0 || height <= 0 {
            return Ok(());
        }
        self.reserve_occlusion_space()?;
        self.prepare_condition()?;
        self.begin_rendering(&[], &[], &[], &[], Some((key, level, layer)), [0; 4])?;
        self.apply_condition()?;
        let commands = self.recording_commands()?;
        let attachment = vk::ClearAttachment {
            aspect_mask: aspects,
            color_attachment: 0,
            clear_value: vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: depth.unwrap_or(0.0),
                    stencil: stencil.unwrap_or(0),
                },
            },
        };
        let rect = vk::ClearRect {
            rect: vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D {
                    width: width as u32,
                    height: height as u32,
                },
            },
            base_array_layer: 0,
            layer_count: 1,
        };
        // SAFETY: inside the rendering begun above.
        unsafe {
            self.gpu
                .device
                .cmd_clear_attachments(commands, &[attachment], &[rect]);
        }
        Ok(())
    }

    /// Begin dynamic rendering into color targets `colors` and an optional
    /// depth target, limited to `area`. A color key of 0 is a gap: no
    /// attachment at that location (a fragment output there is dropped).
    /// Each color target renders into its mip level in `levels` and its
    /// layer in `layers` (0 when missing), as the format in `formats`
    /// (its own when missing). The depth binding gives its key, mip and layer.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn begin_rendering(
        &mut self,
        colors: &[u64],
        levels: &[u32],
        layers: &[u32],
        formats: &[Option<vk::Format>],
        depth: Option<(u64, u32, u32)>,
        area: [i32; 4],
    ) -> Result<(), String> {
        let level = |index: usize| levels.get(index).copied().unwrap_or(0);
        let layer = |index: usize| layers.get(index).copied().unwrap_or(0);
        let format = |index: usize| formats.get(index).copied().flatten();
        let color_bindings = colors.iter().enumerate().map(|(index, &target)| {
            (target != 0).then(|| ColorAttachment {
                target,
                level: level(index),
                layer: layer(index),
                format: format(index),
            })
        });
        if self.slot.open_pass.as_ref().is_some_and(|pass| {
            pass.target_changes == self.target_changes
                && pass.depth == depth
                && pass
                    .requested_area
                    .is_none_or(|requested| requested == area)
                && pass.colors.len() == colors.len()
                && pass.colors.iter().copied().eq(color_bindings.clone())
        }) {
            return Ok(());
        }
        let mut views = ColorSlots::with_capacity(colors.len());
        for binding in color_bindings.clone() {
            let Some(ColorAttachment {
                target,
                level,
                layer,
                format,
            }) = binding
            else {
                views.push(vk::ImageView::null());
                continue;
            };
            let view = self.attachment_view(target, level, layer, format)?;
            views.push(view);
        }
        let depth_view = match depth {
            Some((key, level, layer)) => Some(self.attachment_view(key, level, layer, None)?),
            None => None,
        };
        // The render area is the attachments' common extent (the
        // scissor limits each draw, a clear its rectangle), so draws with
        // other scissors continue one pass.
        let extent = |key: &u64, level: u32| {
            let (width, height) = self.targets[key].extent(level);
            (width as i32, height as i32)
        };
        let (smallest_width, smallest_height) = colors
            .iter()
            .enumerate()
            .filter(|(_, key)| **key != 0)
            .map(|(index, key)| extent(key, level(index)))
            .chain(depth.iter().map(|(key, level, _)| extent(key, *level)))
            .fold((i32::MAX, i32::MAX), |(w, h), (tw, th)| {
                (w.min(tw), h.min(th))
            });
        // A pass with no attachments renders over `area` (the draw's
        // scissor): only its vertex stage's stores have effect.
        let requested_area = (smallest_width == i32::MAX).then_some(area);
        let whole = requested_area.unwrap_or([0, 0, smallest_width, smallest_height]);
        if let Some(pass) = &mut self.slot.open_pass
            && pass.views == views
            && pass.depth_view == depth_view
            && pass.area == whole
        {
            pass.target_changes = self.target_changes;
            pass.colors.clear();
            pass.colors.extend(color_bindings);
            pass.depth = depth;
            pass.requested_area = requested_area;
            return Ok(());
        }
        self.end_pass();
        // Include the optional depth image in the same dependency check.
        let mut attachments = SmallVec::<[vk::Image; 16]>::new();
        for key in colors
            .iter()
            .copied()
            .filter(|key| *key != 0)
            .chain(depth.map(|(key, _, _)| key))
        {
            self.transition(key, vk::ImageLayout::GENERAL)?;
            attachments.push(self.targets[&key].image);
        }
        // Separate rendering passes need a memory dependency before
        // loading attachments that an earlier pass wrote.
        self.order_after_rendering(&attachments)?;
        self.written.extend(attachments.iter().copied());
        let commands = self.commands()?;
        let attachments: ColorSlots<_> = views
            .iter()
            .map(|view| {
                vk::RenderingAttachmentInfo::default()
                    .image_view(*view)
                    .image_layout(vk::ImageLayout::GENERAL)
                    .load_op(vk::AttachmentLoadOp::LOAD)
                    .store_op(vk::AttachmentStoreOp::STORE)
            })
            .collect();
        let depth_attachment = depth_view.map(|view| {
            vk::RenderingAttachmentInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::STORE)
        });
        // The render area may not exceed any attachment (the guest binds
        // targets of different sizes together; it renders within each).
        let [x, y, width, height] = whole;
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x, y },
                extent: vk::Extent2D {
                    width: width.max(0) as u32,
                    height: height.max(0) as u32,
                },
            })
            .layer_count(1)
            .color_attachments(&attachments);
        if let Some(depth_attachment) = depth_attachment.as_ref() {
            info = info.depth_attachment(depth_attachment);
            if depth.is_some_and(|(key, _, _)| has_stencil(self.targets[&key].format)) {
                info = info.stencil_attachment(depth_attachment);
            }
        }
        *self.stats.entry("stat: render passes begun").or_default() += 1;
        self.prepare_sample_queries(commands);
        // SAFETY: recording; attachments are live and in GENERAL layout.
        unsafe { self.gpu.device.cmd_begin_rendering(commands, &info) };
        self.slot.open_pass = Some(OpenPass {
            target_changes: self.target_changes,
            colors: color_bindings.collect(),
            depth,
            requested_area,
            views,
            depth_view,
            area: whole,
        });
        Ok(())
    }

    /// Fill an acquired swapchain image and release it for presentation.
    pub(crate) fn blit_to_swapchain(
        &mut self,
        key: u64,
        image: vk::Image,
        format: vk::Format,
        extent: vk::Extent2D,
    ) -> Result<(), String> {
        self.write_present_image(key, image, format, extent, *output_options())?;
        let commands = self.commands()?;
        let to_present = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::empty())
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .image(image)
            .subresource_range(range(format));
        // SAFETY: the acquired image is now in TRANSFER_DST_OPTIMAL.
        unsafe {
            *self
                .stats
                .entry("stat: barriers in blit_to_swapchain")
                .or_default() += 1;
            self.gpu.device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_present],
            );
        }
        Ok(())
    }

    /// Write display texels with the chosen fit and filter. The destination can
    /// discard its previous contents and finishes in TRANSFER_DST_OPTIMAL.
    pub(crate) fn write_present_image(
        &mut self,
        key: u64,
        image: vk::Image,
        format: vk::Format,
        extent: vk::Extent2D,
        (mode, filter): (ScalingMode, vk::Filter),
    ) -> Result<(), String> {
        let target = self.targets.get(&key).ok_or("no such present target")?;
        let (width, height) = target.extent(0);
        let source_format = target.format;
        let fitted = present_rect(mode, (width, height), (extent.width, extent.height));
        let (w, h) = (
            (fitted[2] - fitted[0]) as u32,
            (fitted[3] - fitted[1]) as u32,
        );
        // vkCmdBlitImage decodes an sRGB source and encodes an sRGB destination.
        // With opposite 8-bit encodings, final transfer must copy display bytes.
        let display_format = match format {
            vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SRGB
                if is_srgb(source_format) != is_srgb(format) =>
            {
                srgb_twin(format)
            }
            _ => None,
        };
        let source_key = if let Some(display_format) = display_format
            && w > 0
            && h > 0
            && ((w, h) != (width, height) || source_format != display_format)
        {
            // Blit into the destination's byte order with the source's transfer
            // curve. The reusable staging target always has host-pixel dimensions.
            let source = [0, 0, target.width as i32, target.height as i32];
            self.target(STAGING_KEYS, w, h, display_format)?;
            self.blit_target_level(
                (key, 0, 0),
                source,
                (STAGING_KEYS, 0, 0),
                [0, 0, w as i32, h as i32],
                Some(filter),
            )?;
            STAGING_KEYS
        } else {
            key
        };
        self.transition(source_key, vk::ImageLayout::GENERAL)?;
        let commands = self.commands()?;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_transfer = vk::ImageMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(image)
            .subresource_range(range);
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        // By default the frame keeps its aspect ratio: scaled to fit and
        // centred, with black bars filling the rest of the window
        // (ECHORA_SCALING_MODE chooses another fit).
        let blit = vk::ImageBlit {
            src_subresource: layers,
            // Targets keep the console's row order: row 0 is the top.
            src_offsets: [
                vk::Offset3D::default(),
                vk::Offset3D {
                    x: width as i32,
                    y: height as i32,
                    z: 1,
                },
            ],
            dst_subresource: layers,
            dst_offsets: [
                vk::Offset3D {
                    x: fitted[0],
                    y: fitted[1],
                    z: 0,
                },
                vk::Offset3D {
                    x: fitted[2],
                    y: fitted[3],
                    z: 1,
                },
            ],
        };
        let letterboxed = fitted != [0, 0, extent.width as i32, extent.height as i32];
        let source = self.targets[&source_key].image;
        // SAFETY: recording; the target is in GENERAL layout and the
        // swapchain image was acquired.
        unsafe {
            let device = &self.gpu.device;
            *self
                .stats
                .entry("stat: barriers in blit_to_swapchain")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)],
                &[],
                &[to_transfer],
            );
            if letterboxed {
                device.cmd_clear_color_image(
                    commands,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &vk::ClearColorValue {
                        float32: [0.0, 0.0, 0.0, 1.0],
                    },
                    &[range],
                );
                *self
                    .stats
                    .entry("stat: barriers in blit_to_swapchain")
                    .or_default() += 1;
                device.cmd_pipeline_barrier(
                    commands,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)],
                    &[],
                    &[],
                );
            }
            if w != 0 && h != 0 {
                if display_format.is_some() {
                    let region = vk::ImageCopy::default()
                        .src_subresource(layers)
                        .dst_subresource(layers)
                        .dst_offset(blit.dst_offsets[0])
                        .extent(vk::Extent3D {
                            width: w,
                            height: h,
                            depth: 1,
                        });
                    device.cmd_copy_image(
                        commands,
                        source,
                        vk::ImageLayout::GENERAL,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                } else {
                    device.cmd_blit_image(
                        commands,
                        source,
                        vk::ImageLayout::GENERAL,
                        image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[blit],
                        filter,
                    );
                }
            }
        }
        Ok(())
    }

    /// Read a color target back as RGBA f32 texels (row-major).
    pub fn read_target(&mut self, key: u64) -> Result<Vec<[f32; 4]>, String> {
        self.read_target_level(key, 0)
    }

    /// Retire a finalized texture’s images and texel buffer after pending GPU use.
    pub fn forget_upload(&mut self, key: u64) {
        if let Some((_, buffer, view)) = self.texel_buffers.remove(&key) {
            self.retire_texel_buffer(buffer, view);
        }
        for key in [
            key,
            key ^ ROW_UPLOAD_BIT,
            key ^ FLAT_VOLUME_UPLOAD_BIT,
            key ^ VOLUME_ARRAY_UPLOAD_BIT,
        ] {
            if let Some((_, target)) = self.uploads.remove(&key) {
                self.texture_epoch += 1;
                self.retire_image(target);
            }
            self.upload_layouts.remove(&key);
            self.alias_sources.remove(&key);
        }
    }

    /// Debugging: a zeroed host-visible buffer of `size` bytes that shaders
    /// can write through its device address; returns its index (for
    /// `read_debug_buffer`) and that address.
    pub fn debug_buffer(&mut self, size: u64) -> Result<(usize, u64), String> {
        let buffer = self.host_buffer_with(size, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
        buffer.write(0, &vec![0; size as usize]);
        let address = self
            .buffer_address(buffer.buffer)
            .ok_or("debug buffers need buffer device addresses")?;
        self.debug_buffers.push(buffer);
        Ok((self.debug_buffers.len() - 1, address))
    }

    /// Name debug buffer `index` as a loop trace of `program`.
    pub fn mark_loop_trace(&mut self, index: usize, program: String) {
        self.loop_trace_buffers.push(LoopTraceBuffer {
            index,
            program,
            completed: None,
            long_or_stopped: Vec::new(),
        });
    }

    /// A failed or stalled fence cannot synchronize a host read. Use only
    /// loop counters saved by the most recent completed report.
    fn report_loop_traces(&self, why: &str) {
        for trace in &self.loop_trace_buffers {
            let program = &trace.program;
            let Some(serial) = trace.completed else {
                eprintln!("loop trace ({why}) {program}: no completed snapshot");
                continue;
            };
            eprintln!(
                "loop trace ({why}) {program}: last completed snapshot at submission {serial}"
            );
            for (number, entry) in &trace.long_or_stopped {
                eprintln!(
                    "loop trace {program} loop {number} at {:#x}: {} iterations, at most {} per invocation, {} stopped by the budget",
                    entry[3].wrapping_sub(1),
                    entry[0],
                    entry[1],
                    entry[2]
                );
            }
        }
    }

    /// Submit recorded writes and wait for all trace writers before reading
    /// their coherent mapping. Earlier asynchronous submissions also carry
    /// the host-read barrier in `submit_current`.
    pub fn read_debug_buffer(&mut self, index: usize) -> Result<Vec<u8>, String> {
        self.flush()?;
        let bytes = self
            .debug_buffers
            .get(index)
            .map_or_else(Vec::new, |buffer| buffer.read_bytes(buffer.size as usize));
        if let Some(trace) = self
            .loop_trace_buffers
            .iter_mut()
            .find(|t| t.index == index)
        {
            trace.completed = Some(self.completed_serial);
            trace.long_or_stopped.clear();
            for (number, data) in bytes.as_chunks::<16>().0.iter().enumerate() {
                let words: &[[u8; 4]; 4] = data.as_chunks::<4>().0.try_into().unwrap();
                let entry = words.map(u32::from_le_bytes);
                if entry[0] != 0 && (entry[2] != 0 || entry[1] >= 256) {
                    trace.long_or_stopped.push((number, entry));
                }
            }
        }
        Ok(bytes)
    }

    /// Make sure a guest texture is uploaded (debugging reads).
    pub fn texture_view_for(&mut self, source: &crate::draw::TextureSource) -> Result<(), String> {
        match source {
            crate::draw::TextureSource::Upload { .. } => self.upload(source),
            _ => self.texture_view(source, 2).map(|_| ()),
        }
    }

    /// Debugging: read mip level `level` of upload `key` back as RGBA f32
    /// texels (as a target would be).
    pub fn read_upload_level(&mut self, key: u64, level: u32) -> Result<Vec<[f32; 4]>, String> {
        self.read_upload_slice(key, level, 0)
    }

    /// Debugging: as `read_upload_level`, slice `slice` of a 3D upload.
    pub fn read_upload_slice(
        &mut self,
        key: u64,
        level: u32,
        slice: u32,
    ) -> Result<Vec<[f32; 4]>, String> {
        let (generation, target) = self.uploads.remove(&key).ok_or("no such upload")?;
        self.texture_epoch += 1;
        let temporary = u64::MAX - 1;
        self.insert_target(temporary, target);
        let texels = self
            .read_level(temporary, level, false, slice, None)
            .map(|(texels, ..)| texels);
        let target = self.remove_target(temporary).unwrap();
        self.uploads.insert(key, (generation, target));
        texels
    }

    /// Read mip level `level` of a color target back as RGBA f32 texels
    /// (at the guest's resolution).
    pub fn read_target_level(&mut self, key: u64, level: u32) -> Result<Vec<[f32; 4]>, String> {
        self.read_level(key, level, false, 0, None)
            .map(|(texels, ..)| texels)
    }

    /// One level-zero texel in guest coordinates, decoded as in `read_target_level`.
    pub fn read_target_pixel(
        &mut self,
        key: u64,
        x: u32,
        y: u32,
    ) -> Result<Option<[f32; 4]>, String> {
        self.read_target_plane_pixel(key, 0, 0, x, y)
    }

    /// One guest-resolution texel from the selected mip and layer or volume slice.
    pub fn read_target_plane_pixel(
        &mut self,
        key: u64,
        level: u32,
        slice: u32,
        x: u32,
        y: u32,
    ) -> Result<Option<[f32; 4]>, String> {
        self.read_level(key, level, false, slice, Some([x, y]))
            .map(|(texels, ..)| texels.first().copied())
    }

    /// As `read_target_level`, slice `slice` of a 3D target (array layer
    /// `slice` of any other).
    pub fn read_target_slice(
        &mut self,
        key: u64,
        level: u32,
        slice: u32,
    ) -> Result<Vec<[f32; 4]>, String> {
        self.read_level(key, level, false, slice, None)
            .map(|(texels, ..)| texels)
    }

    /// Level 0 of a color target at the image's own (scaled) resolution,
    /// with that width and height: the frame as the window shows it.
    pub fn read_target_scaled(&mut self, key: u64) -> Result<(Vec<[f32; 4]>, u32, u32), String> {
        self.read_level(key, 0, true, 0, None)
    }

    /// Level `level` (slice `slice` of a 3D target) as RGBA f32 texels.
    fn read_level(
        &mut self,
        key: u64,
        level: u32,
        full: bool,
        slice: u32,
        pixel: Option<[u32; 2]>,
    ) -> Result<(Vec<[f32; 4]>, u32, u32), String> {
        let (width, height, format, scaled) = {
            let target = self.targets.get(&key).ok_or("no such target")?;
            if level >= target.levels {
                return Err(format!("level {level} of a {}-level target", target.levels));
            }
            let scaled = target.extent(level);
            let (width, height) = if full {
                scaled
            } else {
                (
                    (target.width >> level).max(1),
                    (target.height >> level).max(1),
                )
            };
            (width, height, target.format, scaled)
        };
        let [x, y, read_width, read_height] = match pixel {
            Some([x, y]) if x < width && y < height => [x, y, 1, 1],
            Some(_) => return Ok((Vec::new(), 0, 0)),
            None => [0, 0, width, height],
        };
        // Depth targets cannot be blitted to a color image: their depth
        // aspect is copied as it is and read as (depth, 0, 0, 1).
        if is_depth(format) {
            if full && !self.targets[&key].scale.is_one() {
                return Err("depth readback uses the guest resolution".into());
            }
            let bytes = self.read_target_plane_bytes(
                key,
                level,
                slice,
                4,
                [x, y, read_width, read_height],
            )?;
            let depth = |bytes: &[u8]| match format {
                vk::Format::D16_UNORM => {
                    f32::from(u16::from_le_bytes([bytes[0], bytes[1]])) / 65535.0
                }
                vk::Format::D24_UNORM_S8_UINT | vk::Format::X8_D24_UNORM_PACK32 => {
                    let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    (word & 0xff_ffff) as f32 / 16_777_215.0
                }
                _ => f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            };
            let size = if format == vk::Format::D16_UNORM {
                2
            } else {
                4
            };
            let texels = bytes
                .chunks_exact(size)
                .map(|texel| [depth(texel), 0.0, 0.0, 1.0])
                .collect();
            return Ok((texels, read_width, read_height));
        }
        // Integer blits must preserve signedness. Widen channels on the GPU
        // and convert them to the public readback's f32 values on the host.
        use crate::shader::SampleType;
        let numeric = sampled_texture_type(format);
        let staging_format = match numeric {
            SampleType::Signed => vk::Format::R32G32B32A32_SINT,
            SampleType::Unsigned => vk::Format::R32G32B32A32_UINT,
            SampleType::Float => vk::Format::R32G32B32A32_SFLOAT,
        };
        // Keep the full blit transform when resampling so nearest filtering
        // chooses precisely the same source texel as a full-level read.
        let (origin, end, staging_extent, copy_origin) =
            if pixel.is_some() && scaled == (width, height) {
                ([x, y], [x + 1, y + 1], (1, 1), [0, 0])
            } else {
                ([0, 0], [scaled.0, scaled.1], (width, height), [x, y])
            };
        let staging_key = u64::MAX;
        self.target(
            staging_key,
            staging_extent.0,
            staging_extent.1,
            staging_format,
        )?;
        self.transition(key, vk::ImageLayout::GENERAL)?;
        self.order_target(key)?;
        self.transition(staging_key, vk::ImageLayout::GENERAL)?;
        let size = u64::from(read_width) * u64::from(read_height) * 16;
        let buffer = self.host_buffer(size, vk::BufferUsageFlags::TRANSFER_DST)?;
        let commands = self.commands()?;
        // `slice` is a depth slice of a volume, else an array layer.
        let volume = matches!(self.targets[&key].shape, crate::draw::ImageShape::D3 { .. });
        let (slice, layer) = if volume { (slice, 0) } else { (0, slice) };
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: aspect(format),
            mip_level: level,
            base_array_layer: layer,
            layer_count: 1,
        };
        let corner = vk::Offset3D {
            x: staging_extent.0 as i32,
            y: staging_extent.1 as i32,
            z: 1,
        };
        let blit = vk::ImageBlit {
            src_subresource: layers,
            src_offsets: [
                vk::Offset3D {
                    x: origin[0] as i32,
                    y: origin[1] as i32,
                    z: slice as i32,
                },
                vk::Offset3D {
                    x: end[0] as i32,
                    y: end[1] as i32,
                    z: slice as i32 + 1,
                },
            ],
            dst_subresource: vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                ..layers
            },
            dst_offsets: [vk::Offset3D::default(), corner],
        };
        let copy = vk::BufferImageCopy {
            image_subresource: blit.dst_subresource,
            image_offset: vk::Offset3D {
                x: copy_origin[0] as i32,
                y: copy_origin[1] as i32,
                z: 0,
            },
            image_extent: vk::Extent3D {
                width: read_width,
                height: read_height,
                depth: 1,
            },
            ..Default::default()
        };
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        let (source, staging) = (self.targets[&key].image, self.targets[&staging_key].image);
        // SAFETY: recording; images in GENERAL layout; the buffer fits.
        unsafe {
            let device = &self.gpu.device;
            device.cmd_blit_image(
                commands,
                source,
                vk::ImageLayout::GENERAL,
                staging,
                vk::ImageLayout::GENERAL,
                &[blit],
                vk::Filter::NEAREST,
            );
            *self
                .stats
                .entry("stat: barriers in read_level")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            device.cmd_copy_image_to_buffer(
                commands,
                staging,
                vk::ImageLayout::GENERAL,
                buffer.buffer,
                &[copy],
            );
        }
        self.flush()?;
        let texels = buffer.read_rgba32((size / 16) as usize, numeric);
        buffer.destroy(self.device());
        Ok((texels, read_width, read_height))
    }

    /// Readback layout for a single-level, single-layer target in its
    /// real host extent and format, with no resampling or conversion.
    fn archive_copy(&self, key: u64) -> Result<(vk::BufferImageCopy, u64), String> {
        let target = self.targets.get(&key).ok_or("no such target")?;
        if target.shape != (ImageShape::D2 { layers: 1 }) || target.levels != 1 {
            return Err("target has multiple subresources".into());
        }
        let texel_bytes = single_plane_bytes(target.format);
        if !texel_bytes.is_power_of_two() {
            return Err("target format needs a separate archive layout".into());
        }
        let (width, height) = target.extent(0);
        let size = u64::from(width) * u64::from(height) * u64::from(texel_bytes);
        let copy = vk::BufferImageCopy::default()
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect(target.format))
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });
        Ok((copy, size))
    }

    pub fn queue_target_archive_read(&mut self, key: u64) -> Result<u64, String> {
        let (copy, size) = self.archive_copy(key)?;
        let (buffer, offset) = self.ring_alloc(size, 16)?;
        self.transition(key, vk::ImageLayout::GENERAL)?;
        self.order_target(key)?;
        let image = self.targets[&key].image;
        self.end_pass();
        self.end_condition();
        let commands = self.commands()?;
        // SAFETY: recording outside rendering. Both resources are live,
        // and the ring has room for the whole plane.
        unsafe {
            self.gpu.device.cmd_copy_image_to_buffer(
                commands,
                image,
                vk::ImageLayout::GENERAL,
                buffer,
                &[copy.buffer_offset(offset)],
            );
            // Later commands can reuse this image before the copy returns.
            // Order their writes after the transfer has read the snapshot.
            self.gpu.device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[],
            );
        }
        Ok(self.defer_ring_read(offset, size as usize))
    }

    /// Queue a read of target `key` scaled to `width`×`height` RGBA8 texels
    /// (an sRGB target keeps its encoded values). The token is answered by
    /// `take_reads` once the GPU has passed this point; nothing waits for it.
    pub fn queue_thumbnail_read(
        &mut self,
        key: u64,
        width: u32,
        height: u32,
    ) -> Result<u64, String> {
        let target = self.targets.get(&key).ok_or("no such target")?;
        if is_depth(target.format) {
            return Err("cannot take a thumbnail of a depth target".into());
        }
        let format = if is_srgb(target.format) {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let source = [0, 0, target.width as i32, target.height as i32];
        self.target(THUMBNAIL_KEY, width, height, format)?;
        self.blit_target_level(
            (key, 0, 0),
            source,
            (THUMBNAIL_KEY, 0, 0),
            [0, 0, width as i32, height as i32],
            Some(vk::Filter::LINEAR),
        )?;
        self.queue_target_archive_read(THUMBNAIL_KEY)
    }

    /// Upload an opaque host image for presentation, retaining the displayed
    /// target's transfer curve. This leaves the application's frame available
    /// for the next present. The returned key belongs to the renderer.
    pub fn stage_overlay(
        &mut self,
        displayed: u64,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<u64, String> {
        let target = self
            .existing_target(displayed)
            .ok_or("no such display target")?;
        let format = if is_srgb(target.format) {
            vk::Format::R8G8B8A8_SRGB
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        let size = u64::from(width) * u64::from(height);
        if size == 0 || size.checked_mul(4) != Some(rgba.len() as u64) {
            return Err("invalid RGBA overlay dimensions".into());
        }
        self.target(OVERLAY_KEY, width, height, format)?;
        self.restore_target_archive(OVERLAY_KEY, rgba)?;
        Ok(OVERLAY_KEY)
    }

    pub fn restore_target_archive(&mut self, key: u64, bytes: &[u8]) -> Result<(), String> {
        self.restore_target_with(key, bytes.len(), |ring| {
            ring.copy_from_slice(bytes);
            Ok(())
        })
    }

    fn restore_target_with(
        &mut self,
        key: u64,
        length: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        let (copy, size) = self.archive_copy(key)?;
        if length as u64 != size {
            return Err("archived texel count does not match the target".into());
        }
        let (buffer, offset) = self.ring_upload_with(size, 16, fill)?;
        self.transition(key, vk::ImageLayout::GENERAL)?;
        self.order_target(key)?;
        let image = self.targets[&key].image;
        let commands = self.commands()?;
        // SAFETY: recording outside rendering. Both resources are live.
        // The upload contains the entire plane in the image's format.
        unsafe {
            self.gpu.device.cmd_copy_buffer_to_image(
                commands,
                buffer,
                image,
                vk::ImageLayout::GENERAL,
                &[copy.buffer_offset(offset)],
            );
        }
        self.written.insert(image);
        self.defined(key);
        Ok(())
    }

    /// Level 0 of a color target as its own format's bytes, rows packed:
    /// `texel_bytes` is that format's texel size, which the caller knows.
    pub fn read_target_bytes(&mut self, key: u64, texel_bytes: u32) -> Result<Vec<u8>, String> {
        self.read_target_region_bytes(key, texel_bytes, None)
    }

    /// `read_target_bytes` of the rectangle `rect` (x, y, width, height in
    /// texels, clipped to the target) only, row after row: a few texels of
    /// a large target without its whole readback.
    pub fn read_target_region_bytes(
        &mut self,
        key: u64,
        texel_bytes: u32,
        rect: Option<[u32; 4]>,
    ) -> Result<Vec<u8>, String> {
        let target = self.targets.get(&key).ok_or("no such target")?;
        let (full_width, full_height) = (target.width, target.height);
        let [x, y, width, height] = rect.unwrap_or([0, 0, full_width, full_height]);
        let (x, y) = (x.min(full_width), y.min(full_height));
        let (width, height) = (width.min(full_width - x), height.min(full_height - y));
        self.read_target_plane_bytes(key, 0, 0, texel_bytes, [x, y, width, height])
    }

    /// Replace a rectangle of a color target with tightly packed guest
    /// texels. The other pixels keep their rendered contents.
    pub fn write_target_plane_bytes(
        &mut self,
        key: u64,
        (level, plane): (u32, u32),
        [guest_x, guest_y, guest_width, guest_height]: [u32; 4],
        texels: &[u8],
    ) -> Result<(), String> {
        let target = self.targets.get(&key).ok_or("no such target")?;
        let texel_bytes = format_bytes(target.format);
        let (layer, slice, planes) = match target.shape {
            ImageShape::D3 { depth } if level < target.levels => {
                (0, plane, (depth >> level).max(1))
            }
            shape => (plane, 0, shape.layers()),
        };
        if texel_bytes == 0 || level >= target.levels || plane >= planes {
            return Err("unsupported target texel write".into());
        }
        let guest_extent = [
            (target.width >> level).max(1),
            (target.height >> level).max(1),
        ];
        if guest_x
            .checked_add(guest_width)
            .is_none_or(|end| end > guest_extent[0])
            || guest_y
                .checked_add(guest_height)
                .is_none_or(|end| end > guest_extent[1])
        {
            return Err("target texel write extends past the mip level".into());
        }
        let source_row_bytes = guest_width as usize * texel_bytes as usize;
        if texels.len() != source_row_bytes * guest_height as usize {
            return Err("target texel write does not contain the complete rectangle".into());
        }
        if texels.is_empty() {
            return Ok(());
        }
        let scale = target.scale;
        let (target_width, target_height) = target.extent(level);
        let mut rect = target.scaled([
            guest_x as i32,
            guest_y as i32,
            guest_width as i32,
            guest_height as i32,
        ]);
        // Rounding a scaled base extent before halving it can give a mip
        // one additional pixel. Include that pixel at the logical edge.
        if guest_x + guest_width == guest_extent[0] {
            rect[2] = target_width as i32 - rect[0];
        }
        if guest_y + guest_height == guest_extent[1] {
            rect[3] = target_height as i32 - rect[1];
        }
        let [x, y, width, height] = clip(rect, [0, 0, target_width as i32, target_height as i32]);
        if width <= 0 || height <= 0 {
            return Ok(());
        }
        let [x, y, width, height] = [x as u32, y as u32, width as u32, height as u32];
        let (numerator, denominator) = scale.terms();
        let sample = |image: u32, start: u32, length: u32| -> usize {
            // A guest texel owns the half-open interval between its scaled
            // edges. Using absolute coordinates keeps adjacent writes aligned.
            let guest =
                ((u64::from(image) + 1) * u64::from(denominator) - 1) / u64::from(numerator);
            (guest.clamp(u64::from(start), u64::from(start + length - 1)) - u64::from(start))
                as usize
        };
        let columns: Vec<_> = if scale.is_one() {
            Vec::new()
        } else {
            (x..x + width)
                .map(|column| sample(column, guest_x, guest_width) * texel_bytes as usize)
                .collect()
        };
        self.transition(key, vk::ImageLayout::GENERAL)?;
        let image = self.targets[&key].image;
        let aspect_mask = vk::ImageAspectFlags::COLOR;
        let subresource = vk::ImageSubresourceLayers {
            aspect_mask,
            mip_level: level,
            base_array_layer: layer,
            layer_count: 1,
        };
        let barrier = |src, dst| {
            vk::ImageMemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask,
                    base_mip_level: level,
                    level_count: 1,
                    base_array_layer: layer,
                    layer_count: 1,
                })
        };
        let full = vk::PipelineStageFlags::ALL_COMMANDS;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let read_write = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let transfer_write = vk::AccessFlags::TRANSFER_WRITE;
        let commands = self.commands()?;
        // SAFETY: prior reads and writes of this live subresource are ordered
        // before the buffer copies, including reads from earlier submissions.
        unsafe {
            self.device().cmd_pipeline_barrier(
                commands,
                full,
                transfer,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(read_write, transfer_write)],
            );
        }
        let row_bytes = width as usize * texel_bytes as usize;
        let rows_per_copy = (RING_SIZE as usize / row_bytes).max(1);
        let alignment = u64::from(texel_bytes) * 4;
        for row in (0..height).step_by(rows_per_copy) {
            let rows = (height - row).min(rows_per_copy as u32);
            let bytes = rows as usize * row_bytes;
            let (ring, offset) = if scale.is_one() {
                let first = row as usize * source_row_bytes;
                self.ring_upload(&texels[first..first + bytes], alignment)?
            } else {
                self.ring_upload_with(bytes as u64, alignment, |output| {
                    let texel_bytes = texel_bytes as usize;
                    for (line, destination) in output.chunks_exact_mut(row_bytes).enumerate() {
                        let source =
                            sample(y + row + line as u32, guest_y, guest_height) * source_row_bytes;
                        for (&column, pixel) in columns
                            .iter()
                            .zip(destination.chunks_exact_mut(texel_bytes))
                        {
                            let offset = source + column;
                            pixel.copy_from_slice(&texels[offset..offset + texel_bytes]);
                        }
                    }
                    Ok(())
                })?
            };
            let commands = self.commands()?;
            let copy = vk::BufferImageCopy::default()
                .buffer_offset(offset)
                .image_subresource(subresource)
                .image_offset(vk::Offset3D {
                    x: x as i32,
                    y: (y + row) as i32,
                    z: slice as i32,
                })
                .image_extent(vk::Extent3D {
                    width,
                    height: rows,
                    depth: 1,
                });
            // SAFETY: the ring holds the complete rows and the region is
            // within the selected subresource and in GENERAL layout.
            unsafe {
                self.device().cmd_copy_buffer_to_image(
                    commands,
                    ring,
                    image,
                    vk::ImageLayout::GENERAL,
                    &[copy],
                );
            }
        }
        let commands = self.commands()?;
        // SAFETY: publish the transferred region before later image uses.
        unsafe {
            self.device().cmd_pipeline_barrier(
                commands,
                transfer,
                full,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(transfer_write, read_write)],
            );
        }
        self.defined(key);
        Ok(())
    }

    /// A rectangle of a mip level's array layer or 3D slice, in the
    /// guest's texel grid, with no buffer padding between rows.
    pub fn read_target_plane_bytes(
        &mut self,
        key: u64,
        level: u32,
        plane: u32,
        texel_bytes: u32,
        rect: [u32; 4],
    ) -> Result<Vec<u8>, String> {
        // Depth targets: their depth aspect (2 bytes per texel for D16, 4
        // for the others: a float for the D32 formats, the depth in the
        // low 24 bits for D24).
        let format = self.targets.get(&key).ok_or("no such target")?.format;
        let (aspect_mask, texel_bytes) = if is_depth(format) {
            let bytes = if format == vk::Format::D16_UNORM {
                2
            } else {
                4
            };
            (vk::ImageAspectFlags::DEPTH, bytes)
        } else {
            (vk::ImageAspectFlags::COLOR, texel_bytes)
        };
        self.read_target_aspect_bytes(key, (level, plane), rect, (aspect_mask, texel_bytes))
    }

    /// Read a depth and stencil plane in one transfer. Four-byte depth
    /// texels are followed by one stencil byte for each texel.
    pub fn read_target_depth_stencil_plane_bytes(
        &mut self,
        key: u64,
        level: u32,
        plane: u32,
        rect: [u32; 4],
    ) -> Result<Vec<u8>, String> {
        let format = self.targets.get(&key).ok_or("no such target")?.format;
        if !has_stencil(format) {
            return Err("depth-stencil readback requires both aspects".into());
        }
        self.read_target_aspect_bytes(key, (level, plane), rect, (aspect(format), 5))
    }

    fn read_target_aspect_bytes(
        &mut self,
        key: u64,
        (level, plane): (u32, u32),
        [x, y, width, height]: [u32; 4],
        (aspect_mask, texel_bytes): (vk::ImageAspectFlags, u32),
    ) -> Result<Vec<u8>, String> {
        let target = self.targets.get(&key).ok_or("no such target")?;
        if level >= target.levels
            || x.checked_add(width)
                .is_none_or(|end| end > (target.width >> level).max(1))
            || y.checked_add(height)
                .is_none_or(|end| end > (target.height >> level).max(1))
        {
            return Err("target copy rectangle is outside the mip level".into());
        }
        let (slice, layer, planes) = if matches!(target.shape, ImageShape::D3 { .. }) {
            (plane, 0, (target.shape.depth() >> level).max(1))
        } else {
            (0, plane, target.shape.layers())
        };
        if plane >= planes {
            return Err("target copy layer or slice is outside the mip level".into());
        }
        if width == 0 || height == 0 {
            return Ok(Vec::new());
        }
        let (key, level, layer, slice) = if target.scale.is_one() {
            (key, level, layer, slice)
        } else {
            (
                self.unscaled_copy(key, level, layer, slice, aspect_mask)?,
                0,
                0,
                0,
            )
        };
        let image = self.targets[&key].image;
        self.transition(key, vk::ImageLayout::GENERAL)?;
        self.order_target(key)?;
        let size = u64::from(width) * u64::from(height) * u64::from(texel_bytes);
        let buffer = self.host_buffer(size, vk::BufferUsageFlags::TRANSFER_DST)?;
        let commands = self.commands()?;
        let copies: Vec<_> = transfer_aspects(aspect_mask)
            .enumerate()
            .map(|(index, aspect_mask)| vk::BufferImageCopy {
                buffer_offset: index as u64 * 4 * u64::from(width) * u64::from(height),
                image_subresource: vk::ImageSubresourceLayers {
                    aspect_mask,
                    mip_level: level,
                    base_array_layer: layer,
                    layer_count: 1,
                },
                image_offset: vk::Offset3D {
                    x: x as i32,
                    y: y as i32,
                    z: slice as i32,
                },
                image_extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
                ..Default::default()
            })
            .collect();
        // SAFETY: recording; the image is in GENERAL layout; the buffer fits.
        unsafe {
            self.gpu.device.cmd_copy_image_to_buffer(
                commands,
                image,
                vk::ImageLayout::GENERAL,
                buffer.buffer,
                &copies,
            );
        }
        self.flush()?;
        // SAFETY: in bounds; the copy has completed.
        let bytes =
            unsafe { std::slice::from_raw_parts(buffer.mapped.cast::<u8>(), size as usize) }
                .to_vec();
        buffer.destroy(self.device());
        Ok(bytes)
    }

    /// Copy one plane of a scaled target into a staging target at the
    /// guest's resolution.
    fn unscaled_copy(
        &mut self,
        key: u64,
        level: u32,
        layer: u32,
        slice: u32,
        aspect_mask: vk::ImageAspectFlags,
    ) -> Result<u64, String> {
        let target = self.targets.get(&key).ok_or("no such target")?;
        let (width, height, format) = (
            (target.width >> level).max(1),
            (target.height >> level).max(1),
            target.format,
        );
        let (scaled_width, scaled_height) = target.extent(level);
        let staging_key = STAGING_KEYS + 1;
        self.target_with_levels(staging_key, width, height, format, 1)?;
        self.transition(key, vk::ImageLayout::GENERAL)?;
        self.order_target(key)?;
        self.transition(staging_key, vk::ImageLayout::GENERAL)?;
        let commands = self.commands()?;
        let subresource = vk::ImageSubresourceLayers {
            aspect_mask,
            mip_level: level,
            base_array_layer: layer,
            layer_count: 1,
        };
        let corner = |width: u32, height: u32| vk::Offset3D {
            x: width as i32,
            y: height as i32,
            z: 1,
        };
        let blits: Vec<_> = transfer_aspects(aspect_mask)
            .map(|aspect_mask| {
                let subresource = vk::ImageSubresourceLayers {
                    aspect_mask,
                    ..subresource
                };
                vk::ImageBlit {
                    src_subresource: subresource,
                    src_offsets: [
                        vk::Offset3D {
                            z: slice as i32,
                            ..Default::default()
                        },
                        vk::Offset3D {
                            z: slice as i32 + 1,
                            ..corner(scaled_width, scaled_height)
                        },
                    ],
                    dst_subresource: vk::ImageSubresourceLayers {
                        mip_level: 0,
                        base_array_layer: 0,
                        ..subresource
                    },
                    dst_offsets: [vk::Offset3D::default(), corner(width, height)],
                }
            })
            .collect();
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        let (source, staging) = (self.targets[&key].image, self.targets[&staging_key].image);
        // SAFETY: recording; both images are live and in GENERAL layout.
        unsafe {
            let device = &self.gpu.device;
            device.cmd_blit_image(
                commands,
                source,
                vk::ImageLayout::GENERAL,
                staging,
                vk::ImageLayout::GENERAL,
                &blits,
                vk::Filter::NEAREST,
            );
            *self
                .stats
                .entry("stat: barriers in unscaled_copy")
                .or_default() += 1;
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        Ok(staging_key)
    }

    /// A host-visible, coherent buffer.
    #[track_caller]
    pub(crate) fn host_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<HostBuffer, String> {
        self.host_buffer_with(size, usage, false)
    }

    /// Bind a freshly created buffer. If allocation or binding fails, release
    /// the unpublished handles before returning the original error.
    fn bind_new_buffer(
        &self,
        buffer: vk::Buffer,
        allocation: Result<vk::DeviceMemory, String>,
    ) -> Result<vk::DeviceMemory, String> {
        let device = self.device();
        let memory = match allocation {
            Ok(memory) => memory,
            Err(error) => {
                // SAFETY: the buffer has never been bound or used.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(error);
            }
        };
        // SAFETY: the allocation matches this buffer's memory requirements.
        if let Err(error) = unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            // SAFETY: neither resource has been exposed to a command.
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(vk_error("vkBindBufferMemory")(error));
        }
        Ok(memory)
    }

    pub(crate) fn addressable_host_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
    ) -> Result<(HostBuffer, u64), String> {
        if !self.gpu.buffer_device_address {
            return Err("buffer device addresses are unavailable".into());
        }
        let buffer = self.host_buffer_with(size, usage, true)?;
        if let Some(address) = self
            .buffer_address(buffer.buffer)
            .filter(|address| *address != 0)
        {
            return Ok((buffer, address));
        }
        buffer.destroy(self.device());
        Err("the new host buffer has no device address".into())
    }

    /// `host_buffer`, with a device address when `addressable`.
    #[track_caller]
    pub(crate) fn host_buffer_with(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        addressable: bool,
    ) -> Result<HostBuffer, String> {
        // Host-cached memory when there is some: the CPU reads results back
        // from these buffers, and reads from uncached (often device-local,
        // PCIe-mapped) memory are an order of magnitude slower.
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        self.mapped_buffer(
            size,
            usage,
            addressable,
            &[coherent | vk::MemoryPropertyFlags::HOST_CACHED, coherent],
        )
    }

    /// A mapped buffer the CPU only writes and shaders read often (a page
    /// table): in device-local memory the host can map where there is
    /// some, so the GPU's reads stay out of system memory, else as
    /// `host_buffer_with`.
    pub(crate) fn device_written_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        addressable: bool,
    ) -> Result<HostBuffer, String> {
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        self.mapped_buffer(
            size,
            usage,
            addressable,
            &[
                coherent | vk::MemoryPropertyFlags::DEVICE_LOCAL,
                coherent | vk::MemoryPropertyFlags::HOST_CACHED,
                coherent,
            ],
        )
    }

    /// A buffer bound to memory of the first of `preferences` that can
    /// hold it, mapped for its life.
    fn mapped_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        addressable: bool,
        preferences: &[vk::MemoryPropertyFlags],
    ) -> Result<HostBuffer, String> {
        let usage = addressed_usage(usage, addressable);
        let info = vk::BufferCreateInfo::default()
            .size(size.max(4))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let device = self.device();
        // SAFETY: valid create info; destroyed by HostBuffer::destroy.
        let buffer =
            unsafe { device.create_buffer(&info, None) }.map_err(vk_error("vkCreateBuffer"))?;
        // SAFETY: the buffer is live.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let mut host_cached = false;
        let mut allocation = Err(String::from("no memory type preference"));
        for &flags in preferences {
            allocation = self.allocate_with(requirements, flags, addressable);
            if allocation.is_ok() {
                host_cached = flags.contains(vk::MemoryPropertyFlags::HOST_CACHED);
                break;
            }
        }
        let memory = self.bind_new_buffer(buffer, allocation)?;
        // SAFETY: fresh bound host-visible memory, mapped for the buffer's life.
        let mapped = match unsafe {
            device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        } {
            Ok(mapped) => mapped,
            Err(error) => {
                // SAFETY: the mapping failed and no command uses the new buffer.
                unsafe {
                    device.destroy_buffer(buffer, None);
                    device.free_memory(memory, None);
                }
                return Err(vk_error("vkMapMemory")(error));
            }
        };
        Ok(HostBuffer {
            buffer,
            memory,
            mapped: mapped.cast(),
            host_cached,
            size: size.max(4),
        })
    }
}

struct RecycledPageTable {
    buffer: HostBuffer,
    // Covers changes since this memory was the current table. The buffer
    // itself stays immutable until its last submitted references finish.
    dirty: Vec<std::ops::Range<usize>>,
}

impl RecycledPageTable {
    fn mark_dirty(&mut self, mut changed: std::ops::Range<usize>) {
        // A completed or retiring buffer may belong to a shorter extent.
        changed.end = changed.end.min((self.buffer.size / 8) as usize);
        if changed.is_empty() {
            return;
        }
        let first = self
            .dirty
            .partition_point(|range| range.end < changed.start);
        let end = self
            .dirty
            .partition_point(|range| range.start <= changed.end);
        if first < end {
            changed.start = changed.start.min(self.dirty[first].start);
            changed.end = changed.end.max(self.dirty[end - 1].end);
        }
        self.dirty.splice(first..end, [changed]);
    }
}

/// Keep the longest prefix whose shader pages fit in the file import.
fn shared_page_bytes(offset: u64, length: u64) -> Result<u64, String> {
    use echora_shader_abi::PAGE_SIZE;
    let end = offset
        .checked_add(length)
        .and_then(|end| end.checked_next_multiple_of(PAGE_SIZE))
        .ok_or("shared page range overflows")?;
    Ok(length.min((end - offset) & !(PAGE_SIZE - 1)))
}

/// Check CPU bookkeeping only, including after a device loss. A page
/// must fit inside one allocation, even if another starts immediately
/// after it. Overlapping ranges can have different end addresses.
fn check_page_addresses(
    first: u32,
    entries: &[u64],
    allocations: impl Iterator<Item = (u64, u64)>,
) -> Result<(), String> {
    use echora_shader_abi::PAGE_SIZE;
    let mut starts: Vec<_> = allocations
        .filter_map(|(base, size)| {
            let last = base.checked_add(size.checked_sub(PAGE_SIZE)?)?;
            last.checked_add(PAGE_SIZE - 1)?;
            Some((base, last))
        })
        .collect();
    starts.sort_unstable();
    // Prefix maxima let a single lookup cover all earlier allocations.
    let mut furthest = 0;
    for (_, last) in &mut starts {
        furthest = furthest.max(*last);
        *last = furthest;
    }
    let mut covered = 0..=0;
    for (index, &address) in entries.iter().enumerate() {
        if address == 0 || covered.contains(&address) {
            continue;
        }
        let after = starts.partition_point(|&(base, _)| base <= address);
        if let Some(&(base, last)) = starts[..after].last()
            && address <= last
        {
            covered = base..=last;
            continue;
        }
        let page = u64::from(first) + index as u64;
        return Err(format!(
            "GPU page {page:#x} at device address {address:#x} lacks a full {PAGE_SIZE}-byte backing range"
        ));
    }
    Ok(())
}

struct PageTableBuffer {
    address: u64,
    buffer: HostBuffer,
    entries: Vec<u64>,
    first_page: u32,
    recorded_read: bool,
    submitted_read: u64,
}

struct LoopTraceBuffer {
    index: usize,
    program: String,
    completed: Option<u64>,
    long_or_stopped: Vec<(usize, [u32; 4])>,
}

/// A mapped host-visible buffer.
pub(crate) struct HostBuffer {
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    host_cached: bool,
    pub size: u64,
}

// SAFETY: the mapping belongs to this buffer alone; whoever owns the buffer
// may use it from any thread.
unsafe impl Send for HostBuffer {}

impl HostBuffer {
    /// A placeholder owning nothing.
    pub(crate) fn empty() -> Self {
        Self {
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            mapped: std::ptr::null_mut(),
            host_cached: false,
            size: 0,
        }
    }

    /// `length` bytes of the mapping at `offset`, to write in place.
    pub fn slice_mut(&mut self, offset: usize, length: usize) -> &mut [u8] {
        assert!(offset + length <= self.size as usize);
        // SAFETY: in bounds of the mapping, which lives as long as self;
        // borrowed mutably, so no other slice of it exists meanwhile.
        unsafe { std::slice::from_raw_parts_mut(self.mapped.add(offset), length) }
    }

    pub fn write(&self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.size as usize);
        // SAFETY: in bounds of the mapping, which lives as long as self.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped.add(offset), bytes.len())
        };
    }

    fn write_page_addresses(&self, offset: usize, entries: &[u64]) {
        #[cfg(target_endian = "little")]
        {
            // SAFETY: u64 has no padding, and bytes have alignment 1.
            let bytes = unsafe {
                std::slice::from_raw_parts(
                    entries.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(entries),
                )
            };
            self.write(offset, bytes);
        }
        #[cfg(target_endian = "big")]
        for (index, entry) in entries.iter().enumerate() {
            self.write(offset + index * 8, &entry.to_le_bytes());
        }
    }

    /// The first `length` bytes as they are now (debugging: work may still
    /// be writing them).
    pub(crate) fn read_bytes(&self, length: usize) -> Vec<u8> {
        let length = length.min(self.size as usize);
        // SAFETY: in bounds of the mapping.
        unsafe { std::slice::from_raw_parts(self.mapped, length) }.to_vec()
    }

    fn read_rgba32(&self, count: usize, numeric: crate::shader::SampleType) -> Vec<[f32; 4]> {
        use crate::shader::SampleType;
        assert!(count * 16 <= self.size as usize);
        // SAFETY: the mapped allocation is aligned and in bounds. The GPU
        // has completed the copy of four 32-bit components for each pixel.
        let words = unsafe { std::slice::from_raw_parts(self.mapped.cast::<[u32; 4]>(), count) };
        words
            .iter()
            .map(|pixel| match numeric {
                SampleType::Signed => pixel.map(|word| word as i32 as f32),
                SampleType::Unsigned => pixel.map(|word| word as f32),
                SampleType::Float => pixel.map(f32::from_bits),
            })
            .collect()
    }

    pub fn destroy(self, device: &ash::Device) {
        if self.buffer == vk::Buffer::null() {
            return;
        }
        // SAFETY: no pending work uses the buffer (callers flush first).
        unsafe {
            device.unmap_memory(self.memory);
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

fn range(format: vk::Format) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: aspect(format),
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// `rect` limited to `bounds`, both (x, y, width, height).
pub(crate) fn clip(rect: [i32; 4], bounds: [i32; 4]) -> [i32; 4] {
    let x0 = rect[0].max(bounds[0]);
    let y0 = rect[1].max(bounds[1]);
    let x1 = rect[0]
        .saturating_add(rect[2])
        .min(bounds[0].saturating_add(bounds[2]));
    let y1 = rect[1]
        .saturating_add(rect[3])
        .min(bounds[1].saturating_add(bounds[3]));
    [x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0)]
}

impl Drop for Renderer {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Some(entry) = self.import_watch.take().and_then(|watch| watch.spare) {
            self.binding_retirements
                .retire(&mut self.slot, (entry.buffer, entry.memory));
        }
        if let Some(Some(compressor)) = self.archive_compressor.take() {
            compressor.stop();
        }
        self.set_condition(None);
        let flushed = self.flush();
        if let Some(mut submitter) = self.submitter.take() {
            submitter.stop();
        }
        if flushed.is_err() {
            let _held = self
                .queue_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // SAFETY: the submit thread has joined and earlier submissions
            // may still own these resources after a submission failed.
            let _ = unsafe { self.gpu.device.device_wait_idle() };
        }
        if let Some(hang) = self.hang.take() {
            hang.buffer.destroy(&self.gpu.device);
        }
        if let Some(occlusion) = self.occlusion.take() {
            occlusion.destroy(&self.gpu.device);
        }
        let clear_programs = std::mem::take(&mut self.shader_clear_programs);
        let _ = self.destroy_idle_programs(clear_programs.into_iter().flatten());
        if let Some(mesh_count) = self.mesh_count.take() {
            mesh_count.destroy(&self.gpu.device);
        }
        if let Some(conditions) = self.word_conditions.take() {
            conditions.destroy(&self.gpu.device);
        }
        if let Some(timer) = self.timer.take() {
            timer.destroy(&self.gpu.device);
        }
        for (_, (buffer, memory, _)) in std::mem::take(&mut self.resident) {
            // SAFETY: the flush above finished every use of the buffer.
            unsafe {
                self.gpu.device.destroy_buffer(buffer, None);
                self.gpu.device.free_memory(memory, None);
            }
        }
        if let Some((page, _)) = self.reduction_page.take().flatten() {
            page.destroy(self.device());
        }
        if let Some(table) = self.page_table.take() {
            table.buffer.destroy(&self.gpu.device);
        }
        for storage in self.free_page_tables.drain(..) {
            storage.buffer.destroy(&self.gpu.device);
        }
        for slot in std::iter::once(&mut self.slot).chain(&mut self.spares) {
            for storage in slot.retired_page_tables.drain(..) {
                storage.buffer.destroy(&self.gpu.device);
            }
        }
        for (_, (buffer, memory)) in std::mem::take(&mut self.imported) {
            // SAFETY: the flush above finished every use of the buffer.
            unsafe {
                self.gpu.device.destroy_buffer(buffer, None);
                self.gpu.device.free_memory(memory, None);
            }
        }
        let shared = std::mem::take(&mut self.shared)
            .into_iter()
            .map(|(_, buffer, memory)| (buffer, memory))
            .chain(
                std::mem::take(&mut self.addressed)
                    .into_iter()
                    .chain(std::mem::take(&mut self.superseded))
                    .map(|entry| (entry.buffer, entry.memory)),
            )
            .chain(
                std::mem::take(&mut self.packed)
                    .into_iter()
                    .map(|group| (group.buffer, group.memory)),
            );
        let retired = std::mem::take(&mut self.slot.retired_buffers)
            .into_iter()
            .chain(std::mem::take(&mut self.binding_retirements.held))
            .chain(
                self.spares
                    .iter_mut()
                    .flat_map(|spare| std::mem::take(&mut spare.retired_buffers))
                    .collect::<Vec<_>>(),
            );
        for (buffer, memory) in shared.chain(retired) {
            // SAFETY: the flush above finished every use of the buffer.
            unsafe {
                self.gpu.device.destroy_buffer(buffer, None);
                self.gpu.device.free_memory(memory, None);
            }
        }
        for (_, target) in std::mem::take(&mut self.targets) {
            self.destroy_target(target);
        }
        for (_, (_, target)) in std::mem::take(&mut self.uploads) {
            self.destroy_target(target);
        }
        let mut retired_uploads = std::mem::take(&mut self.slot.retired_uploads);
        let mut retired_texel_buffers = std::mem::take(&mut self.slot.retired_texel_buffers);
        retired_uploads.append(&mut self.binding_retirements.images);
        retired_uploads.append(&mut self.pool_retirements);
        retired_texel_buffers.append(&mut self.binding_retirements.texels);
        for spare in &mut self.spares {
            retired_uploads.append(&mut spare.retired_uploads);
            retired_texel_buffers.append(&mut spare.retired_texel_buffers);
        }
        for target in retired_uploads {
            self.destroy_target(target);
        }
        for (_, (_, buffer, view)) in std::mem::take(&mut self.texel_buffers) {
            self.destroy_texel_buffer(buffer, view);
        }
        for (buffer, view) in retired_texel_buffers {
            self.destroy_texel_buffer(buffer, view);
        }
        let ring = std::mem::replace(&mut self.slot.ring, HostBuffer::empty());
        ring.destroy(&self.gpu.device);
        for index in 0..self.spares.len() {
            let ring = std::mem::replace(&mut self.spares[index].ring, HostBuffer::empty());
            ring.destroy(&self.gpu.device);
        }
        self.destroy_texture_pool();
        for buffer in std::mem::take(&mut self.debug_buffers) {
            buffer.destroy(&self.gpu.device);
        }
        // SAFETY: all work has completed.
        unsafe {
            for (_, sampler) in std::mem::take(&mut self.samplers) {
                self.gpu.device.destroy_sampler(sampler, None);
            }
            for slot in std::iter::once(&self.slot).chain(&self.spares) {
                slot.destroy_pools_and_fence(&self.gpu.device);
            }
            for (_, (event, _)) in std::mem::take(&mut self.markers) {
                self.gpu.device.destroy_event(event, None);
            }
            for event in std::mem::take(&mut self.free_events) {
                self.gpu.device.destroy_event(event, None);
            }
        }
    }
}

/// Whether `format` stores texels in compressed blocks (BC, ETC2, EAC,
/// ASTC), which 1D images cannot hold.
fn block_compressed(format: vk::Format) -> bool {
    let raw = format.as_raw();
    (131..=184).contains(&raw) || (1_000_066_000..=1_000_066_013).contains(&raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submission_batch_keeps_fixed_limits() {
        for (setting, expected) in [
            (None, 100),
            (Some("invalid"), 100),
            (Some("0"), 1),
            (Some("50"), 50),
            (Some("128"), 128),
            (Some("2000"), MAX_WORK_ITEMS),
        ] {
            let mut batch = SubmissionBatch::new(setting);
            assert!(batch.history.is_none());
            for items in [expected, 0] {
                for _ in 0..256 {
                    batch.submitted(items);
                    assert_eq!(batch.limit, expected);
                    assert_eq!(batch.dependency_min, 32);
                }
            }
        }
    }

    #[test]
    fn submission_batch_adapts_only_after_a_full_window() {
        let mut batch = SubmissionBatch::new(Some("adaptive"));
        assert_eq!(batch.limit, 100);
        for (full, expected) in [
            (71, 100),
            (72, 128),
            (57, 128),
            (56, 100),
            (0, 100),
            (128, 128),
        ] {
            let previous = batch.limit;
            for index in 0..128 {
                assert_eq!(batch.limit, previous);
                batch.submitted(if index < full { previous } else { previous - 1 });
            }
            assert_eq!(batch.limit, expected);
        }
        // A 100-item recording no longer fills an expanded batch.
        for _ in 0..128 {
            batch.submitted(100);
        }
        assert_eq!(batch.limit, 100);
    }

    #[test]
    fn adaptive_dependency_minimum_needs_underfilled_ordinary_batches() {
        let mut batch = SubmissionBatch::new(Some("adaptive"));
        for (full, limit, minimum) in [
            (57, 100, 32),
            (56, 100, 16),
            (63, 100, 16),
            (64, 100, 32),
            (0, 100, 16),
            (72, 128, 32),
            (56, 100, 32),
            (56, 100, 16),
        ] {
            let previous = (batch.limit, batch.dependency_min);
            for index in 0..128 {
                assert_eq!((batch.limit, batch.dependency_min), previous);
                batch.submitted(if index < full { previous.0 } else { 16 });
            }
            assert_eq!((batch.limit, batch.dependency_min), (limit, minimum));
        }
    }

    #[test]
    fn page_address_check_accepts_covered_pages_and_holes() {
        let allocations = [(0x2000, 0x1000), (0x1000, 0x4000), (0x9000, 0x1000)];
        check_page_addresses(
            3,
            &[0, 0x1000, 0x4000, 0x9000, 0x3800, 0],
            allocations.into_iter(),
        )
        .unwrap();
        check_page_addresses(0, &[0, 0], std::iter::empty()).unwrap();
    }

    #[test]
    fn page_address_check_rejects_short_split_retired_and_wrapping_pages() {
        for (address, allocations) in [
            (0x1000, vec![(0x1000, 4095)]),
            (0x1800, vec![(0x1000, 4096), (0x2000, 4096)]),
            (0x3000, vec![(0x1000, 8192), (0x4000, 4096)]),
            (u64::MAX - 4094, vec![(u64::MAX - 4094, 4096)]),
        ] {
            let error =
                check_page_addresses(15, &[0, address], allocations.into_iter()).unwrap_err();
            assert!(error.contains("page 0x10"));
            assert!(error.contains(&format!("{address:#x}")));
        }
    }

    #[test]
    fn shared_range_checks_match_handle_lookup_across_live_and_old_imports() {
        let Some(mut r) = renderer() else { return };
        let span = |start, size, address| AddressedSpan {
            file: 7,
            start,
            size,
            address,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            #[cfg(target_os = "linux")]
            imported: 0,
        };
        r.addressed.extend([span(8, 32, 100), span(16, 4, 200)]);
        r.superseded.push(span(12, 16, 300));
        r.packed.push(PackedSpans {
            file: 7,
            bounds: 12..28,
            max_span: 16,
            ranges: vec![(12, 16, 0), (16, 4, 16)],
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            address: 400,
        });
        for device in [110, 202, 306, 406, 418] {
            assert!(r.shares_device_range(7, 18, 2, device));
        }
        for file in [7, 8] {
            for offset in 0..42 {
                for len in [0, 1, 4, 16, u64::MAX] {
                    for device in 98..422 {
                        assert_eq!(
                            r.shares_device_range(file, offset, len, device),
                            r.imported_buffer_at(file, offset, len, device).is_some(),
                            "{file} {offset} + {len} at {device}"
                        );
                    }
                }
            }
        }
        r.superseded.clear();
        r.packed.clear();
        assert!(!r.shares_device_range(7, 18, 2, 306));
        assert!(!r.shares_device_range(7, 18, 2, 406));
        assert!(r.shares_device_range(7, 18, 2, 110));
        r.addressed.clear();
    }

    #[test]
    fn packed_lookup_matches_reverse_search_across_gaps_and_overlaps() {
        let ranges = vec![(8, 4, 0), (16, 24, 4), (20, 2, 28), (24, 4, 30)];
        let group = PackedSpans {
            file: 7,
            bounds: PackedSpans::bounds(&ranges),
            max_span: ranges.iter().map(|&(_, size, _)| size).max().unwrap(),
            ranges,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            address: 0,
        };
        for start in 0..48 {
            for len in 0..32 {
                let expected = group.ranges.iter().rev().find_map(|&(base, size, offset)| {
                    (base <= start && start + len <= base + size).then(|| offset + (start - base))
                });
                assert_eq!(group.offset(7, start, len), expected, "{start} + {len}");
                assert_eq!(group.offset(8, start, len), None);
                for at in 0..36 {
                    let matches = group.ranges.iter().any(|&(base, size, offset)| {
                        base <= start && start + len <= base + size && offset + (start - base) == at
                    });
                    assert_eq!(
                        group.device_offset(7, start, len, at),
                        matches.then_some(at),
                        "file {start} + {len}, packed offset {at}"
                    );
                }
            }
        }
        // Two packed offsets name file byte 20. Either can be in the
        // current page table, but only the earlier one covers three bytes.
        assert_eq!(group.device_offset(7, 20, 2, 8), Some(8));
        assert_eq!(group.device_offset(7, 20, 2, 28), Some(28));
        assert_eq!(group.device_offset(7, 20, 3, 28), None);
        assert_eq!(group.device_offset(7, 20, 3, 8), Some(8));
        assert_eq!(group.device_offset(8, 20, 2, 8), None);
        assert_eq!(group.device_offset(7, 21, 1, 8), None);
        assert_eq!(group.offset(7, 16, u64::MAX), None);
    }

    #[test]
    fn opaque_integer_borders_use_integer_component_words() {
        assert_eq!(
            border_color([0, 0, 0, 1], true),
            vk::BorderColor::INT_OPAQUE_BLACK
        );
        assert_eq!(
            border_color([1; 4], true),
            vk::BorderColor::INT_OPAQUE_WHITE
        );
        assert_eq!(
            border_color([0; 4], true),
            vk::BorderColor::INT_TRANSPARENT_BLACK
        );
        assert_eq!(
            border_color([1; 4], false),
            vk::BorderColor::FLOAT_TRANSPARENT_BLACK
        );
    }

    #[test]
    fn host_import_falls_back_when_the_guest_span_is_too_small() {
        #[repr(align(4096))]
        struct HostPage([u8; 4096]);

        let mut page = Box::new(HostPage([0; 4096]));
        let Ok(mut gpu) = Gpu::new() else {
            return;
        };
        if gpu.host_import.is_none() {
            return;
        }
        gpu.host_import_alignment = 64 << 10;
        let mut renderer = Renderer::new(gpu).unwrap();
        assert!(
            renderer
                .import_host(page.0.as_mut_ptr(), page.0.len() as u64)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn failed_submission_releases_waiters_for_queued_batches() {
        let progress = SubmissionProgress::default();
        assert!(progress.finish(Ok(())));
        assert!(progress.returned(1));
        assert!(!progress.returned(2));
        std::thread::scope(|scope| {
            let failed = scope.spawn(|| progress.wait(2));
            let queued = scope.spawn(|| progress.wait(3));
            assert!(!progress.finish(Err("submission failed".into())));
            assert_eq!(failed.join().unwrap(), Err("submission failed".into()));
            assert_eq!(queued.join().unwrap(), Err("submission failed".into()));
        });
        assert_eq!(progress.failure().as_deref(), Some("submission failed"));
        assert!(!progress.returned(2));
    }

    #[test]
    fn failed_submission_stops_further_command_recording() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer.recording_commands().unwrap();
        let Some(submitter) = &renderer.submitter else {
            return;
        };
        submitter.progress.finish(Err("submission failed".into()));

        assert_eq!(renderer.flush_async(), Err("submission failed".into()));
        assert!(!renderer.recording);
        assert_eq!(renderer.fatal.as_deref(), Some("submission failed"));
        assert_eq!(
            renderer.recording_commands(),
            Err("submission failed".into())
        );
        assert!(!renderer.recording);
    }

    #[test]
    fn sampler_cache_uses_effective_filtering_limits() {
        use crate::draw::Sampler;

        let Some(mut renderer) = renderer() else {
            return;
        };
        let limit = renderer.gpu.max_sampler_anisotropy;
        let requested = Sampler {
            max_anisotropy: limit + 1.0,
            ..Sampler::default()
        };
        let first = renderer.sampler(&requested, false).unwrap();
        let clamped = Sampler {
            max_anisotropy: limit,
            ..requested
        };
        let count = renderer.samplers.len();
        assert_eq!(renderer.sampler(&clamped, false).unwrap(), first);
        assert_eq!(renderer.samplers.len(), count);

        for sign in [-1.0, 1.0] {
            let limit = renderer.gpu.max_sampler_lod_bias;
            let mut requested = Sampler::default();
            requested.lod[2] = sign * (limit + 1.0);
            let first = renderer.sampler(&requested, false).unwrap();
            requested.lod[2] = sign * limit;
            let count = renderer.samplers.len();
            assert_eq!(renderer.sampler(&requested, false).unwrap(), first);
            assert_eq!(renderer.samplers.len(), count);
        }

        let base_level = Sampler {
            base_level_only: true,
            lod: [8.0, 12.0, 0.0],
            mipmap: vk::SamplerMipmapMode::LINEAR,
            border: [1.0f32.to_bits(); 4],
            ..Sampler::default()
        };
        let first = renderer.sampler(&base_level, false).unwrap();
        let equivalent = Sampler {
            lod: [0.0, 0.25, 0.0],
            mipmap: vk::SamplerMipmapMode::NEAREST,
            border: [0; 4],
            ..base_level
        };
        assert_eq!(renderer.sampler(&equivalent, false).unwrap(), first);

        let linear = Sampler {
            min_filter: vk::Filter::LINEAR,
            mag_filter: vk::Filter::LINEAR,
            mipmap: vk::SamplerMipmapMode::LINEAR,
            max_anisotropy: 4.0,
            base_level_only: false,
            ..Sampler::default()
        };
        let nearest = Sampler {
            min_filter: vk::Filter::NEAREST,
            mag_filter: vk::Filter::NEAREST,
            mipmap: vk::SamplerMipmapMode::NEAREST,
            max_anisotropy: 1.0,
            ..linear
        };
        let integer = renderer.sampler(&linear, true).unwrap();
        assert_eq!(renderer.sampler(&nearest, true).unwrap(), integer);
        assert_ne!(
            renderer.sampler(&linear, false).unwrap(),
            renderer.sampler(&nearest, false).unwrap()
        );
    }

    #[test]
    fn reduction_filters_reject_unsupported_combinations_and_preserve_point_sampling() {
        use crate::draw::{Sampler, TextureSource};

        let Ok(mut gpu) = Gpu::new() else {
            return;
        };
        gpu.sampler_filter_minmax = false;
        let mut renderer = Renderer::new(gpu).unwrap();
        let min = Sampler {
            reduction: vk::SamplerReductionMode::MIN,
            ..Sampler::default()
        };
        let max = Sampler {
            reduction: vk::SamplerReductionMode::MAX,
            ..min
        };
        assert_ne!(min, max);
        let shadow = Sampler {
            compare: Some(vk::CompareOp::LESS),
            ..min
        };
        assert!(
            renderer
                .sampler(&shadow, false)
                .unwrap_err()
                .contains("depth comparison")
        );
        assert!(
            renderer
                .sampler(&min, false)
                .unwrap_err()
                .contains("samplerFilterMinmax")
        );
        let point = Sampler {
            min_filter: vk::Filter::NEAREST,
            mag_filter: vk::Filter::NEAREST,
            ..min
        };
        let average = Sampler {
            reduction: vk::SamplerReductionMode::WEIGHTED_AVERAGE,
            ..point
        };
        assert_eq!(
            renderer.sampler(&point, false).unwrap(),
            renderer.sampler(&average, false).unwrap()
        );

        // The bound sRGB twin can have different format features from the image.
        let unorm = vk::Format::R8G8B8A8_UNORM;
        let srgb = vk::Format::R8G8B8A8_SRGB;
        renderer.target(1, 2, 2, unorm).unwrap();
        renderer.filter_minmax_formats.insert(unorm, true);
        renderer.filter_minmax_formats.insert(srgb, false);
        let source = TextureSource::Target(1);
        let plain = renderer.texture_view_swizzled(&source, 2, &min).unwrap();
        renderer.check_sampler_view(&min, plain).unwrap();
        let twin = Sampler {
            format: Some(srgb),
            ..min
        };
        let view = renderer.texture_view_swizzled(&source, 2, &twin).unwrap();
        assert!(
            renderer
                .check_sampler_view(&twin, view)
                .unwrap_err()
                .contains("SRGB")
        );
    }

    fn renderer() -> Option<Renderer> {
        // No device (CI): the GPU tests have nothing to run on.
        Gpu::new().ok().map(|gpu| Renderer::new(gpu).unwrap())
    }

    #[test]
    fn watched_pixel_matches_the_guest_resolution_srgb_readback() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let (width, height) = (17, 9);
        for (key, scale) in [(1, Scale::ONE), (2, Scale::new(3, 2).unwrap())] {
            renderer.set_resolution_scale(scale);
            let (w, h) = renderer
                .target(key, width, height, vk::Format::R8G8B8A8_SRGB)
                .unwrap()
                .extent(0);
            assert_eq!((w, h), (scale.apply(width), scale.apply(height)));
            let bytes = (0..h)
                .flat_map(|y| (0..w).flat_map(move |x| [x as u8 * 8, y as u8 * 8, 128, 255]))
                .collect::<Vec<_>>();
            renderer.restore_target_archive(key, &bytes).unwrap();
            let full = renderer.read_target_level(key, 0).unwrap();
            for (x, y) in [(0, 0), (3, 5), (width - 1, height - 1)] {
                let reference = full[(y * width + x) as usize];
                assert!((reference[2] - 0.216).abs() < 0.005);
                assert_eq!(
                    renderer.read_target_pixel(key, x, y).unwrap(),
                    Some(reference)
                );
            }
            assert_eq!(renderer.read_target_pixel(key, width, 0).unwrap(), None);
            assert_eq!(renderer.read_target_pixel(key, 0, height).unwrap(), None);
        }
    }

    #[test]
    fn watched_pixel_reads_the_bound_mip_and_layer() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer
            .shaped_target(
                1,
                8,
                4,
                crate::draw::ImageShape::D2 { layers: 2 },
                vk::Format::R8G8B8A8_UNORM,
                2,
            )
            .unwrap();
        for (level, layer, color) in [
            (0, 1, [1.0, 0.0, 0.0, 1.0]),
            (1, 0, [0.0, 1.0, 0.0, 1.0]),
            (1, 1, [0.0, 0.0, 1.0, 1.0]),
        ] {
            renderer
                .clear_color_level(
                    1,
                    level,
                    layer,
                    None,
                    vk::ClearColorValue { float32: color },
                )
                .unwrap();
        }
        let expected = renderer.read_target_slice(1, 1, 1).unwrap();
        assert_eq!(expected[7], [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(
            renderer.read_target_plane_pixel(1, 1, 1, 3, 1).unwrap(),
            Some(expected[7])
        );
        assert_eq!(
            renderer.read_target_plane_pixel(1, 1, 1, 4, 1).unwrap(),
            None
        );
    }

    #[test]
    fn submission_batch_preserves_early_dependencies_and_readback() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer.resident_buffer(1, 4).unwrap();
        renderer.batch = SubmissionBatch::new(Some("adaptive"));
        for _ in 0..127 {
            renderer.batch.submitted(100);
        }
        // Count items separately from a real GPU write and readback.
        let mut tokens = Vec::new();
        for (value, limit) in [(1u32, 100), (2, 128)] {
            assert_eq!(renderer.batch.limit, limit);
            renderer.fill_resident(1, 0, 4, value).unwrap();
            for _ in renderer.work_items..limit {
                renderer.bound_submission().unwrap();
            }
            tokens.push(renderer.read_resident(1, 0, 4).unwrap());
            let before = renderer.flushes;
            renderer.bound_submission().unwrap();
            assert_eq!(renderer.flushes, before + 1);
            assert_eq!(renderer.work_items, 1);
        }
        renderer.fill_resident(1, 0, 4, 3).unwrap();
        tokens.push(renderer.read_resident(1, 0, 4).unwrap());
        let before = renderer.flushes;
        for _ in renderer.work_items..31 {
            renderer.bound_submission().unwrap();
        }
        renderer.submit_for_cpu_dependency().unwrap();
        assert_eq!(renderer.flushes, before);
        renderer.bound_submission().unwrap();
        renderer.submit_for_cpu_dependency().unwrap();
        assert_eq!(renderer.flushes, before + 1);
        renderer.flush().unwrap();
        let reads = renderer.take_reads(&tokens);
        for (i, token) in tokens.iter().enumerate() {
            assert_eq!(reads[token], (i as u32 + 1).to_le_bytes());
        }
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: submissions at item limit"], 2);
        assert_eq!(stats["stat: adaptive submissions at expanded limit"], 2);
        assert_eq!(stats["stat: early CPU dependency submissions"], 1);

        // Two underfilled windows return to 100 and then lower the
        // dependency minimum. The earlier flush must retain readbacks.
        for _ in 0..256 {
            renderer.batch.submitted(16);
        }
        let before = renderer.flushes;
        renderer.fill_resident(1, 0, 4, 4).unwrap();
        let token = renderer.read_resident(1, 0, 4).unwrap();
        for _ in renderer.work_items..15 {
            renderer.bound_submission().unwrap();
        }
        renderer.submit_for_cpu_dependency().unwrap();
        assert_eq!(renderer.flushes, before);
        renderer.bound_submission().unwrap();
        renderer.submit_for_cpu_dependency().unwrap();
        assert_eq!(renderer.flushes, before + 1);
        renderer.flush().unwrap();
        assert_eq!(renderer.take_reads(&[token])[&token], 4u32.to_le_bytes());
        let stats = renderer.take_stats();
        assert_eq!(
            stats["stat: adaptive submissions at lower dependency minimum"],
            1
        );
        assert_eq!(stats["stat: early CPU dependency submissions"], 1);
    }

    #[test]
    fn reads_an_upload_before_separate_submission() {
        use crate::draw::{ImageShape, TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        for (generation, bytes, rgba) in [
            (1, [255, 0, 0, 255], [1.0, 0.0, 0.0, 1.0]),
            (2, [0, 0, 255, 255], [0.0, 0.0, 1.0, 1.0]),
        ] {
            renderer
                .texture_view_for(&TextureSource::Upload {
                    key: 1,
                    generation,
                    width: 1,
                    height: 1,
                    shape: ImageShape::D2 { layers: 1 },
                    format: vk::Format::R8G8B8A8_UNORM,
                    texels: std::sync::Arc::new(bytes.to_vec()),
                    levels: [UploadRegion {
                        level: 0,
                        layer: 0,
                        width: 1,
                        height: 1,
                        depth: 1,
                        offset: 0,
                    }]
                    .into(),
                })
                .unwrap();
            assert_eq!(renderer.read_upload_level(1, 0).unwrap(), [rgba]);
        }
    }

    #[test]
    #[ignore = "manual full flush benchmark"]
    fn submission_flush_cost() {
        let mut renderer = renderer().expect("benchmark needs Vulkan");
        renderer.resident_buffer(1, 4).unwrap();
        for count in [1, 3, SLOTS] {
            for pass in 0..9 {
                let mut elapsed = std::time::Duration::ZERO;
                for round in 0..64 {
                    let mut tokens = Vec::with_capacity(count);
                    let start = std::time::Instant::now();
                    for i in 0..count {
                        renderer
                            .fill_resident(1, 0, 4, (round * count + i) as u32)
                            .unwrap();
                        tokens.push(renderer.read_resident(1, 0, 4).unwrap());
                        if i + 1 < count {
                            renderer.submit_frame().unwrap();
                        }
                    }
                    renderer.flush().unwrap();
                    elapsed += start.elapsed();
                    let reads = renderer.take_reads(&tokens);
                    for (i, token) in tokens.iter().enumerate() {
                        assert_eq!(reads[token], ((round * count + i) as u32).to_le_bytes());
                    }
                }
                if pass != 0 {
                    eprintln!("flush {count} {}", elapsed.as_nanos() / 64);
                }
            }
        }
    }

    #[test]
    fn partial_flush_leaves_a_later_submitted_read_pending() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer.resident_buffer(1, 4).unwrap();
        renderer.fill_resident(1, 0, 4, 0x1111_1111).unwrap();
        let first = renderer.read_resident(1, 0, 4).unwrap();
        renderer.submit_frame().unwrap();
        let earlier = renderer.recorded_serial();
        renderer.fill_resident(1, 0, 4, 0x2222_2222).unwrap();
        let second = renderer.read_resident(1, 0, 4).unwrap();
        renderer.submit_current(None).unwrap();
        let later = renderer.recorded_serial();

        renderer.wait_for(earlier).unwrap();
        assert_eq!(renderer.completed_serial(), earlier);
        assert!(renderer.slot.in_flight);
        assert!(renderer.reads_pending());
        assert_eq!(renderer.take_reads(&[first])[&first], [0x11; 4]);
        renderer.wait_for(later).unwrap();
        assert_eq!(renderer.completed_serial(), later);
        assert_eq!(renderer.take_reads(&[second])[&second], [0x22; 4]);
    }

    #[test]
    fn partial_flush_retries_the_oldest_slot_after_rotation() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer.resident_buffer(1, 4).unwrap();
        for i in 0..SLOTS {
            renderer.fill_resident(1, 0, 4, i as u32).unwrap();
            renderer.read_resident(1, 0, 4).unwrap();
            renderer.submit_current(None).unwrap();
            renderer.swap_slot();
        }
        let oldest = renderer.slot.serial;
        renderer.wait_for(oldest + 1).unwrap();
        assert_eq!(renderer.completed_serial(), oldest + 1);
        assert!(!renderer.slot.in_flight);
        assert!(renderer.reads_pending());
        renderer.flush().unwrap();
        assert!(!renderer.reads_pending());
    }

    #[test]
    fn flush_collects_reads_from_queued_and_recorded_work() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer.resident_buffer(1, 4).unwrap();
        renderer.fill_resident(1, 0, 4, 0x1111_1111).unwrap();
        let first = renderer.read_resident(1, 0, 4).unwrap();
        renderer.submit_frame().unwrap();
        renderer.fill_resident(1, 0, 4, 0x2222_2222).unwrap();
        let second = renderer.read_resident(1, 0, 4).unwrap();
        let serial = renderer.recorded_serial();
        assert!(renderer.reads_pending());

        renderer.flush().unwrap();

        assert_eq!(renderer.completed_serial, serial);
        assert!(!renderer.reads_pending());
        let reads = renderer.take_reads(&[first, second]);
        assert_eq!(reads[&first], [0x11; 4]);
        assert_eq!(reads[&second], [0x22; 4]);
    }

    #[test]
    fn debug_snapshots_observe_submitted_and_recorded_gpu_writes() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        // Use the transfer engine to write two loop records into the same
        // kind of coherent mapping the shader instrumentation uses.
        let buffer = renderer
            .host_buffer(32, vk::BufferUsageFlags::TRANSFER_DST)
            .unwrap();
        let handle = buffer.buffer;
        let index = renderer.debug_buffers.len();
        renderer.debug_buffers.push(buffer);
        renderer.mark_loop_trace(index, "test".into());
        assert_eq!(renderer.loop_trace_buffers[0].completed, None);
        for (already_submitted, iterations) in [(true, 300u32), (false, 400)] {
            let words = [7, 4, 0, 17, iterations, 256, 0, 33];
            let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let commands = renderer.commands().unwrap();
            // SAFETY: outside rendering, destination live, aligned and in bounds.
            unsafe {
                renderer
                    .device()
                    .cmd_update_buffer(commands, handle, 0, &bytes);
            }
            let serial = renderer.recorded_serial();
            if already_submitted {
                renderer.flush_async().unwrap();
            }
            assert_eq!(renderer.read_debug_buffer(index).unwrap(), bytes);
            assert!(renderer.completed_serial() >= serial);
            let emergency = &renderer.loop_trace_buffers[0];
            assert_eq!(emergency.completed, Some(serial));
            assert_eq!(emergency.long_or_stopped, [(1, [iterations, 256, 0, 33])]);
        }
    }

    #[test]
    fn uniform_cache_distinguishes_ranges_and_checks_colliding_addresses() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.slot.ring.host_cached {
            return;
        }
        // The two addresses used to pick the same slot, as did both
        // lengths at one address. All three ranges can stay live together.
        let upload = |renderer: &mut Renderer, guest, length| {
            renderer
                .upload_guest_uniform(
                    guest,
                    length,
                    &|_, data| {
                        data.fill(7);
                        Ok(())
                    },
                    Some(&|_, previous| previous.iter().all(|&v| v == 7)),
                )
                .unwrap()
        };
        let a = upload(&mut renderer, 0x1000, 512);
        let b = upload(&mut renderer, 0x9000, 512);
        let c = upload(&mut renderer, 0x1000, 513);
        assert_eq!(upload(&mut renderer, 0x1000, 512), a);
        assert_eq!(upload(&mut renderer, 0x9000, 512), b);
        assert_eq!(upload(&mut renderer, 0x1000, 513), c);

        // A different address must still go through the reader even
        // when its bytes compare equal to the displaced upload.
        let collision = (0x2000..0x20_0000)
            .step_by(256)
            .find(|&guest| uniform_index(guest, 512) == uniform_index(0x1000, 512))
            .unwrap();
        let d = upload(&mut renderer, collision, 512);
        assert_ne!(d, a);
        assert_eq!(upload(&mut renderer, collision, 512), d);
        assert_ne!(upload(&mut renderer, 0x1000, 512), d);
    }

    #[test]
    #[ignore = "manual timing of guest uniform cache hits on Vulkan"]
    fn uniform_hit_cost() {
        use std::hint::black_box;
        let mut renderer = renderer().expect("a Vulkan device is required");
        assert!(renderer.slot.ring.host_cached, "requires a CPU-cached ring");
        const HITS: u64 = 131_072;
        for length in [12, 128, 512, 4096] {
            let bytes = vec![7; length];
            let upload = |renderer: &mut Renderer| {
                renderer
                    .upload_guest_uniform(
                        black_box(0x1000),
                        black_box(length),
                        &|_, out| {
                            out.copy_from_slice(&bytes);
                            Ok(())
                        },
                        Some(&|_, previous| previous == black_box(bytes.as_slice())),
                    )
                    .unwrap()
            };
            let first = upload(&mut renderer);
            renderer.take_stats();
            let mut samples = Vec::new();
            for pass in 0..13 {
                let start = std::time::Instant::now();
                for _ in 0..HITS {
                    black_box(upload(&mut renderer));
                }
                let elapsed = start.elapsed();
                let stats = renderer.take_stats();
                assert_eq!(stats["stat: uniform upload bytes reused"], HITS * first.2);
                assert!(!stats.contains_key("stat: ring uploads"));
                if pass >= 2 {
                    samples.push(elapsed.as_nanos());
                }
            }
            samples.sort_unstable();
            println!("uniform {length} ns {}", samples[samples.len() / 2]);
        }
    }

    #[test]
    fn short_uniform_reuse_checks_tail_bytes_and_preserves_large_uploads() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let upload = |renderer: &mut Renderer, bytes: &[u8]| {
            renderer
                .upload_guest_uniform(
                    0,
                    bytes.len(),
                    &|_, out| {
                        out.copy_from_slice(bytes);
                        Ok(())
                    },
                    Some(&|_, previous| previous == bytes),
                )
                .unwrap()
        };
        let cached = renderer.slot.ring.host_cached;
        // A zero address and length also describe an unused cache entry.
        let empty = upload(&mut renderer, &[]);
        assert_eq!(empty.2, 16);
        assert_ne!(upload(&mut renderer, &[]), empty);
        let large = upload(&mut renderer, &[9; 512]);
        for length in [1, 15, 16, 31, 32, 127, 128, 255, 256, 511] {
            let mut bytes = vec![7; length];
            let first = upload(&mut renderer, &bytes);
            assert_eq!(upload(&mut renderer, &bytes) == first, cached);
            bytes[length - 1] ^= 1;
            let changed = upload(&mut renderer, &bytes);
            assert_ne!(changed, first);
            bytes.resize(changed.2 as usize, 0);
            assert_eq!(renderer.ring_read(changed.1, bytes.len()), bytes);
            assert!(uniform_index(0, length) >= LARGE_UNIFORMS);
        }
        assert_eq!(upload(&mut renderer, &[9; 512]) == large, cached);
    }

    #[test]
    fn guest_uniform_reuse_checks_contents_padding_and_slot_lifetime() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let mut bytes = [7; 513];
        let upload = |renderer: &mut Renderer, bytes: &[u8]| {
            renderer
                .upload_guest_uniform(
                    0x1000,
                    bytes.len(),
                    &|_, out| {
                        out.copy_from_slice(bytes);
                        Ok(())
                    },
                    Some(&|_, previous| previous == bytes),
                )
                .unwrap()
        };
        let cached = renderer.slot.ring.host_cached;
        let first = upload(&mut renderer, &bytes);
        assert_eq!(first.2, 528);
        assert_eq!(renderer.ring_read(first.1 + 513, 15), [0; 15]);
        // A report can contain only hits, with no fresh ring allocations.
        renderer.take_stats();
        let same = upload(&mut renderer, &bytes);
        assert_eq!(first == same, cached);
        let key = "stat: uniform upload bytes reused";
        let reused = if cached { 528 } else { 0 };
        assert_eq!(renderer.counted(key), reused);
        let stats = renderer.take_stats();
        assert_eq!(stats.get(key).copied(), cached.then_some(528));
        assert_eq!(renderer.counted(key), 0);
        assert!(!renderer.take_stats().contains_key(key));
        bytes[512] ^= 1;
        let changed = upload(&mut renderer, &bytes);
        assert_ne!(same, changed);
        assert_eq!(renderer.ring_read(changed.1, bytes.len()), bytes);
        assert!(
            renderer
                .upload_guest_uniform(
                    0x1000,
                    bytes.len(),
                    &|_, _| Err("missing".into()),
                    Some(&|_, _| false)
                )
                .is_err()
        );
        assert_eq!(changed == upload(&mut renderer, &bytes), cached);
        let short = upload(&mut renderer, &bytes[..512]);
        assert_ne!(short.1, changed.1);
        renderer.slot.ring.host_cached = false;
        assert_ne!(short, upload(&mut renderer, &bytes[..512]));
        renderer.slot.ring.host_cached = cached;
        // Submit and recycle the slot. No offset may survive its cursor reset.
        renderer.commands().unwrap();
        renderer.flush().unwrap();
        for slot in std::iter::once(&renderer.slot).chain(&renderer.spares) {
            if slot.ring.buffer == first.0 {
                assert_eq!(slot.ring_used, 0);
                assert!(slot.uniforms.iter().all(|&(_, length, _)| length == 0));
            }
        }
    }

    #[test]
    fn upload_statistics_count_successful_payloads_once_without_alignment_gaps() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer.take_stats();
        renderer.ring_upload(&[7; 3], 16).unwrap();
        let (_, offset) = renderer
            .ring_upload_with(5, 256, |bytes| {
                bytes.fill(1);
                Ok(())
            })
            .unwrap();
        assert_eq!(offset % 256, 0);
        assert!(
            renderer
                .ring_upload_with(8, 16, |_| Err("no data".into()))
                .is_err()
        );
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: ring uploads"], 2);
        assert_eq!(stats["stat: ring upload bytes"], 8);
        let empty = renderer.take_stats();
        assert!(!empty.contains_key("stat: ring uploads"));
        assert!(!empty.contains_key("stat: ring upload bytes"));
        let (_, _, padded) = renderer.ring_upload_padded(&[1; 3]).unwrap();
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: ring uploads"], 1);
        assert_eq!(stats["stat: ring upload bytes"], padded);
    }

    #[test]
    fn resident_copies_check_both_ranges_and_resolve_queued_reports() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let (src, _) = renderer.resident_buffer(1, 32).unwrap();
        let (dst, _) = renderer.resident_buffer(2, 32).unwrap();
        assert!(renderer.copy_resident_bytes(1, 0, 1, 16, 8).is_err());
        assert!(renderer.copy_resident_bytes(1, 0, 2, 0, 0).is_err());
        assert!(renderer.copy_resident_bytes(1, 28, 2, 0, 8).is_err());
        assert!(renderer.copy_resident_bytes(1, 0, 2, 28, 8).is_err());
        assert!(renderer.copy_resident_bytes(1, u64::MAX, 2, 0, 8).is_err());
        renderer.samples_reset().unwrap();
        renderer.samples_report(src, 16, 42).unwrap();
        renderer.samples_report(dst, 0, 13).unwrap();
        assert_eq!(renderer.copy_resident_bytes(1, 24, 2, 8, 8).unwrap(), dst);
        let token = renderer.read_resident(2, 0, 16).unwrap();
        renderer.flush().unwrap();
        assert_eq!(
            renderer.take_reads(&[token])[&token],
            [0u64, 42].map(u64::to_le_bytes).as_flattened()
        );
    }

    #[test]
    fn resident_readback_batches_keep_ranges_in_order() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer.resident_buffer(1, 16).unwrap();
        renderer.fill_resident(1, 0, 8, 0x11_11_11_11).unwrap();
        renderer.fill_resident(1, 8, 8, 0x22_22_22_22).unwrap();
        let tokens = renderer
            .read_resident_ranges(1, &[(8, 4), (16, 0), (4, 4)])
            .unwrap();
        renderer.flush().unwrap();

        assert!(renderer.take_reads(&[]).is_empty());
        let reads = renderer.take_reads(&[tokens[2], tokens[0], tokens[2]]);
        assert_eq!(reads.len(), 2);
        assert_eq!(reads[&tokens[0]], [0x22; 4]);
        assert_eq!(reads[&tokens[2]], [0x11; 4]);
        let remaining = renderer.take_reads(&[tokens[1]]);
        assert!(remaining[&tokens[1]].is_empty());
        assert!(renderer.take_reads(&tokens).is_empty());
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: barriers in read_resident"], 1);
        assert_eq!(stats["stat: barriers in submit_current"], 1);
    }

    #[test]
    fn packed_resident_reads_preserve_byte_ranges_and_other_tokens() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let bytes: Vec<u8> = (0..32).collect();
        renderer.resident_buffer(1, 32).unwrap();
        renderer.upload_resident(1, 0, &bytes).unwrap();
        let other = renderer.read_resident(1, 16, 4).unwrap();
        assert!(
            renderer
                .read_packed_resident_ranges(1, &[(0, 2), (30, 3)])
                .is_err()
        );
        let packed = renderer
            .read_packed_resident_ranges(1, &[(7, 3), (32, 0), (2, 5), (7, 3)])
            .unwrap();
        assert_eq!(packed.len(), 1);
        let (token, indices) = &packed[0];
        assert_eq!(*indices, 0..4);
        renderer.flush().unwrap();
        let mut reads = renderer.take_reads(&[*token]);
        assert_eq!(
            reads.remove(token).unwrap(),
            [&bytes[7..10], &bytes[2..7], &bytes[7..10]].concat()
        );
        assert_eq!(renderer.take_reads(&[other])[&other], bytes[16..20]);
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: ring uploads"], 1);
        assert_eq!(stats["stat: ring upload bytes"], 32);
        assert_eq!(stats["stat: resident upload bytes"], 32);
        assert_eq!(stats["stat: resident readback bytes"], 4 + 3 + 5 + 3);
        assert_eq!(stats["stat: ring readback bytes"], 4 + 3 + 5 + 3);
    }

    #[test]
    fn polling_collects_reads_after_the_submitter_and_fence_finish() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer.resident_buffer(1, 4).unwrap();
        renderer.fill_resident(1, 0, 4, 0x1234_5678).unwrap();
        let token = renderer.read_resident(1, 0, 4).unwrap();
        let serial = renderer.recorded_serial();
        renderer.submit_frame().unwrap();

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while renderer.completed_serial() < serial {
            renderer.poll_completed().unwrap();
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        let reads = renderer.take_reads(&[token]);
        assert_eq!(reads[&token], 0x1234_5678_u32.to_le_bytes());
    }

    #[test]
    fn only_an_immediately_preceding_full_barrier_orders_an_indirect_count() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let (source, _) = renderer.resident_buffer(1, 16).unwrap();
        let mut reads = Vec::new();
        for compute in [false, true] {
            if compute && !renderer.gpu.buffer_device_address {
                continue;
            }
            for (count, already_ordered) in [(17u32, true), (73, false), (9, true)] {
                renderer.guest_barrier(0x11).unwrap();
                renderer.fill_resident(1, 0, 4, count).unwrap();
                let words = [0u32, 1, 1].map(u32::to_le);
                let target = renderer
                    .ring_upload(crate::draw::words_as_bytes(&words), 16)
                    .unwrap();
                if already_ordered {
                    renderer.guest_barrier(0x12).unwrap();
                }
                let key = "stat: barriers in draw";
                let before = renderer.stats.get(key).copied().unwrap_or(0);
                if compute {
                    assert!(
                        renderer
                            .bounded_indirect(
                                (source, 0),
                                target,
                                crate::mesh_count::IndirectCounts::Mesh
                            )
                            .unwrap()
                    );
                } else {
                    renderer
                        .copy_indirect_counts(
                            (source, 0),
                            target,
                            crate::mesh_count::IndirectCounts::Mesh,
                        )
                        .unwrap();
                }
                assert_eq!(
                    renderer.stats[key] - before,
                    if already_ordered { 1 } else { 2 }
                );
                reads.push((renderer.defer_ring_read(target.1, 12), count));
            }
        }
        renderer.flush().unwrap();
        let tokens: Vec<_> = reads.iter().map(|&(token, _)| token).collect();
        let copied = renderer.take_reads(&tokens);
        for (token, count) in reads {
            let expected = [count, 1, 1].map(u32::to_le);
            assert_eq!(copied[&token], crate::draw::words_as_bytes(&expected));
        }
    }

    #[test]
    fn consecutive_full_barriers_share_one_dependency() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer.guest_barrier(0x11).unwrap();
        renderer.guest_barrier(0x12).unwrap();
        assert_eq!(renderer.hazard_barriers, 1);

        renderer
            .target(1, 8, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        renderer
            .clear_color(
                1,
                None,
                vk::ClearColorValue {
                    float32: [1.0, 0.0, 0.0, 1.0],
                },
            )
            .unwrap();
        renderer.guest_barrier(0x11).unwrap();
        assert_eq!(renderer.hazard_barriers, 2);
        assert_eq!(renderer.read_target(1).unwrap()[0], [1.0, 0.0, 0.0, 1.0]);

        renderer.guest_barrier(0x12).unwrap();
        assert_eq!(renderer.hazard_barriers, 3);
        renderer.flush().unwrap();
        renderer.guest_barrier(0x12).unwrap();
        assert_eq!(renderer.hazard_barriers, 4);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn packed_dma_spans_share_noncontiguous_file_pages() {
        use std::io::{Seek, SeekFrom, Write};
        use std::os::fd::{AsRawFd, FromRawFd};

        let Some(mut renderer) = renderer() else {
            assert!(
                std::env::var_os("ECHORA_REQUIRE_PACKED_DMA").is_none(),
                "packed DMA test requires a Vulkan device"
            );
            return;
        };
        let page = 4096;
        let name = c"echora-packed-test";
        // SAFETY: a valid name and flags. Ownership goes to File below.
        let fd = unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC)
        };
        assert!(fd >= 0);
        let mut backing = unsafe { std::fs::File::from_raw_fd(fd) };
        backing.set_len(9 * page).unwrap();
        assert_eq!(
            unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) },
            0
        );

        let pages = [7, 1, 5, 3];
        let ranges: Vec<_> = pages
            .iter()
            .enumerate()
            .map(|(index, &slot)| {
                backing.seek(SeekFrom::Start(slot * page)).unwrap();
                backing.write_all(&[slot as u8; 32]).unwrap();
                (slot * page, page, index as u64 * page)
            })
            .collect();
        let Some((single, single_memory)) = renderer
            .share_span(backing.as_raw_fd(), page, page)
            .unwrap()
        else {
            assert!(std::env::var_os("ECHORA_REQUIRE_PACKED_DMA").is_none());
            return;
        };
        let (buffer, memory) = renderer
            .share_packed_spans(backing.as_raw_fd(), &ranges, page * 4)
            .unwrap()
            .unwrap();
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: dma-buf bytes imported"], page * 5);
        assert!(!stats.contains_key("stat: ring upload bytes"));
        let output = renderer
            .host_buffer(page * 4, vk::BufferUsageFlags::TRANSFER_DST)
            .unwrap();
        let commands = renderer.commands().unwrap();
        let regions: Vec<_> = (0..4)
            .map(|index| vk::BufferCopy {
                src_offset: index * page,
                dst_offset: index * page,
                size: 32,
            })
            .collect();
        // SAFETY: both buffers are live and the regions fit. Queue completion
        // makes the writes visible to the coherent output mapping.
        unsafe {
            let device = &renderer.gpu.device;
            device.cmd_copy_buffer(commands, buffer, output.buffer, &regions);
            device.cmd_fill_buffer(commands, buffer, 64, 4, 0x1234_5678);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            device.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
        renderer.flush().unwrap();
        let mut updated = [0; 4];
        use std::os::unix::fs::FileExt;
        backing
            .read_exact_at(&mut updated, pages[0] * page + 64)
            .unwrap();
        assert_eq!(updated, 0x1234_5678_u32.to_le_bytes());
        let bytes = output.read_bytes((page * 4) as usize);
        for (index, slot) in pages.into_iter().enumerate() {
            assert_eq!(&bytes[index * page as usize..][..32], &[slot as u8; 32]);
        }
        // SAFETY: idle buffers. The Vulkan imports own their DMA descriptors.
        unsafe {
            for (buffer, memory) in [(buffer, memory), (single, single_memory)] {
                renderer.gpu.device.destroy_buffer(buffer, None);
                renderer.gpu.device.free_memory(memory, None);
            }
            output.destroy(&renderer.gpu.device);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stable_span_packing_favors_smaller_imports_within_its_budget() {
        let large = Some(64 << 20);
        let medium = Some(16 << 20);
        let small = Some(1 << 20);
        let mut sizes = [large; 21];
        sizes[16..].copy_from_slice(&[medium, None, small, medium, small]);
        let selected = select_stable_spans(sizes.into_iter());
        assert!(selected[..7].iter().all(|&entry| entry));
        assert!(selected[7..16].iter().all(|&entry| !entry));
        assert_eq!(selected[16..], [true, false, true, true, true]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn spare_import_requires_the_same_live_pages() {
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::fs::FileExt;
        use std::sync::Arc;

        let Some(mut renderer) = renderer() else {
            assert!(
                std::env::var_os("ECHORA_REQUIRE_PACKED_DMA").is_none(),
                "packed DMA test requires a Vulkan device"
            );
            return;
        };
        let page = 4096;
        // SAFETY: a valid name and flags. Ownership goes to File below.
        let fd = unsafe {
            libc::memfd_create(
                c"echora-reuse-test".as_ptr(),
                libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
            )
        };
        assert!(fd >= 0);
        // SAFETY: successful memfd_create returned a newly owned fd.
        let backing = unsafe { std::fs::File::from_raw_fd(fd) };
        backing.set_len(page).unwrap();
        // SAFETY: the memfd is live and allows seals.
        assert_eq!(
            unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) },
            0
        );
        let file = backing.as_raw_fd();
        let pages = Arc::new(());
        renderer.watch_import(file, 0, page, Arc::downgrade(&pages));
        let Some(address) = renderer.address_span(file, 0, page).unwrap() else {
            assert!(std::env::var_os("ECHORA_REQUIRE_PACKED_DMA").is_none());
            return;
        };
        let check = |renderer: &mut Renderer, value: u32| {
            assert!(renderer.fill_shared_file(file, 0, 4, value).unwrap());
            renderer.flush().unwrap();
            let mut bytes = [0; 4];
            backing.read_exact_at(&mut bytes, 0).unwrap();
            assert_eq!(u32::from_le_bytes(bytes), value);
        };
        check(&mut renderer, 42);
        renderer.release_file_range(file, 0, page);
        assert!(!renderer.shares_device_range(file, 0, page, address));
        renderer.watch_import(file, 0, page, Arc::downgrade(&pages));
        assert!(renderer.shares_device_range(file, 0, page, address));
        check(&mut renderer, 43);

        renderer.release_file_range(file, 0, page);
        drop(pages);
        // SAFETY: release only our test file, after completing GPU work.
        assert_eq!(
            unsafe {
                libc::fallocate(
                    file,
                    libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE,
                    0,
                    page as i64,
                )
            },
            0
        );
        let replaced = Arc::new(());
        renderer.watch_import(file, 0, page, Arc::downgrade(&replaced));
        assert!(!renderer.shares_device_range(file, 0, page, address));
        let fresh = renderer.address_span(file, 0, page).unwrap().unwrap();
        check(&mut renderer, 44);
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: dma-buf bytes imported"], 2 * page);
        assert_eq!(stats["stat: dma-buf bytes reused after pool release"], page);
        assert_eq!(stats["stat: discarded spare imports"], 1);

        renderer.release_file_range(file, 0, page / 2);
        renderer.watch_import(file, 0, page, Arc::downgrade(&replaced));
        assert!(!renderer.shares_device_range(file, 0, page, fresh));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn compacted_dma_spans_preserve_buffer_offsets_and_retire_together() {
        use std::os::fd::{AsRawFd, FromRawFd};

        let Some(mut renderer) = renderer() else {
            assert!(
                std::env::var_os("ECHORA_REQUIRE_PACKED_DMA").is_none(),
                "packed DMA test requires a Vulkan device"
            );
            return;
        };
        let page = 4096;
        let gap = 128 * 1024;
        // SAFETY: a valid name and flags. Ownership goes to File below.
        let fd = unsafe {
            libc::memfd_create(
                c"echora-addressed-test".as_ptr(),
                libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
            )
        };
        assert!(fd >= 0);
        // SAFETY: successful memfd_create returned a newly owned fd.
        let backing = unsafe { std::fs::File::from_raw_fd(fd) };
        backing.set_len(64 * gap).unwrap();
        // SAFETY: the memfd is live and allows seals.
        assert_eq!(
            unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) },
            0
        );
        let file = backing.as_raw_fd();
        let Some(original) = renderer.address_span(file, 0, page).unwrap() else {
            assert!(std::env::var_os("ECHORA_REQUIRE_PACKED_DMA").is_none());
            return;
        };
        for index in 1..64 {
            assert!(
                renderer
                    .address_span(file, index * gap, page)
                    .unwrap()
                    .is_some()
            );
        }
        renderer.pack_addressed_spans().unwrap();
        if renderer.packed.is_empty() {
            assert!(std::env::var_os("ECHORA_REQUIRE_PACKED_DMA").is_none());
            return;
        }
        assert_eq!(renderer.addressed.len(), 0);
        assert_eq!(renderer.packed.len(), 1);
        assert_eq!(renderer.superseded_spans().0, 64);
        let base = renderer.packed[0].address;
        let buffer = renderer.packed[0].buffer;
        assert_ne!(base, original);
        assert!(renderer.shares_device_range(file, 24, 64, original + 24));
        for index in 0..64 {
            assert_eq!(
                renderer.address_span(file, index * gap, page).unwrap(),
                Some(base + index * page)
            );
            assert_eq!(
                renderer.import_file(file, index * gap + 24, 64).unwrap(),
                Some((buffer, index * page + 24))
            );
            assert!(renderer.shares_device_range(
                file,
                index * gap + 24,
                64,
                base + index * page + 24,
            ));
        }
        assert!(!renderer.shares_device_range(file, gap + 24, 64, base + 24));
        assert!(!renderer.shares_device_range(file, gap + page - 32, 64, base + 2 * page - 32));
        renderer.take_superseded(64);
        assert!(!renderer.shares_device_range(file, 24, 64, original + 24));
        renderer.release_file_range(file, gap, page);
        assert!(renderer.packed.is_empty());
        assert!(renderer.superseded_spans().2);
    }

    fn reduction_input() -> Vec<u8> {
        use echora_shader_abi::PAGE_SIZE;
        let lo = PAGE_SIZE - 8;
        let hi = PAGE_SIZE + 8;
        let mut expected = vec![0xa5; 2 * PAGE_SIZE as usize];
        let mut put = |at: u64, value: u32| {
            expected[at as usize..at as usize + 4].copy_from_slice(&value.to_le_bytes())
        };
        for at in [lo, hi] {
            put(at, 10);
            put(at + 4, 20);
        }
        expected
    }

    // Use the same shader and transfers on a driver allocation and a real
    // shared file. Return the expected final words, including untouched bytes.
    fn reduce_pages(renderer: &mut Renderer, address: u64, fd: i32) -> Option<Vec<u8>> {
        use crate::compute::Dispatch;
        use echora_shader::compute::{Layout, translate};
        use echora_shader::decode::{Address, Instruction, Op, Pred, Reg, Space, Src, UniformReg};
        use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE};
        use std::sync::Arc;
        let guest = 0x3_1234_5000u64;
        let (table, _) = renderer
            .set_page_table(
                (guest >> PAGE_SHIFT) as u32,
                &[address, address + PAGE_SIZE],
            )
            .unwrap();
        let lo = PAGE_SIZE - 8;
        let hi = PAGE_SIZE + 8;
        let atomic = |offset| Op::Atomic {
            d: Reg::ZERO,
            space: Space::Global,
            address: Address {
                reg: Reg::ZERO,
                wide: true,
                scale: 1,
                uniform: Some((UniformReg(8), true)),
                offset,
            },
            data: Reg(3),
            compare: None,
            operation: 0,
            kind: 0,
        };
        let code = [
            Op::Mov {
                d: Reg(3),
                src: Src::Imm(2),
                lanes: 15,
            },
            Op::Uldc {
                d: UniformReg(8),
                src: Src::Const { bank: 0, offset: 0 },
                size: 5,
            },
            atomic(0),
            atomic(4),
            Op::Exit {
                condition: Pred::TRUE,
            },
        ]
        .map(|op| Instruction {
            raw: 0,
            guard: Pred::TRUE,
            uniform: matches!(op, Op::Uldc { .. }),
            op,
        });
        let stage = Arc::new(translate(&code, &Layout::workgroup([1, 1, 1])).unwrap());
        let binding = stage.descriptors[0].binding;
        let program = renderer.create_program(vec![stage]).unwrap();
        let mut dispatch = Dispatch {
            program: &program,
            groups: [3, 1, 1],
            uniforms: FastMap::default(),
            storage: FastMap::default(),
            storage_in_place: FastMap::default(),
            textures: FastMap::default(),
            images: FastMap::default(),
            image_formats: FastMap::default(),
            indirect: None,
            page_table: table,
            pool: Default::default(),
        };
        let edge = guest + PAGE_SIZE - 4;
        assert!(
            !renderer
                .dispatch_local_reduction(&mut dispatch, edge..edge + 8, fd, lo + 4)
                .unwrap()
        );
        let start = guest + hi;
        let range = start..start + 8;
        // An offset in the correct file but on the wrong page, a missing
        // page, or a different table cannot stand in for the guest mapping.
        for (bad, offset) in [
            (range.clone(), lo),
            (range.clone(), hi + 4),
            (start + PAGE_SIZE..start + PAGE_SIZE + 8, hi),
            (start + 1..start + 9, hi + 1),
        ] {
            assert!(
                !renderer
                    .dispatch_local_reduction(&mut dispatch, bad, fd, offset)
                    .unwrap()
            );
        }
        dispatch.page_table.first_page += 1;
        assert!(
            !renderer
                .dispatch_local_reduction(&mut dispatch, range, fd, hi)
                .unwrap()
        );
        dispatch.page_table = table;
        for (n, at) in [lo, lo, hi, lo, hi, hi, lo].into_iter().enumerate() {
            let va = guest + at;
            dispatch.uniforms.insert(binding, va.to_le_bytes().to_vec());
            if n == 3 {
                renderer.dispatch_deferred(&dispatch).unwrap();
                renderer.submit_frame().unwrap();
            } else if !renderer
                .dispatch_local_reduction(&mut dispatch, va..va + 8, fd, at)
                .unwrap()
            {
                assert_eq!(n, 0);
                renderer.destroy_program(program).unwrap();
                return None;
            }
            assert_eq!(dispatch.page_table, table);
        }
        renderer.flush().unwrap();
        renderer.destroy_program(program).unwrap();
        let mut expected = reduction_input();
        for (at, count) in [(lo, 4), (hi, 3)] {
            for (index, initial) in [10u32, 20].into_iter().enumerate() {
                let i = at as usize + index * 4;
                expected[i..i + 4].copy_from_slice(&(initial + count * 6).to_le_bytes());
            }
        }
        Some(expected)
    }

    #[test]
    fn local_reductions_preserve_neighbors_and_restore_the_page_table() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if renderer.gpu.shader_objects().is_err() || !renderer.gpu.buffer_device_address {
            return;
        }
        let input = reduction_input();
        let key = 1;
        let file = 23;
        // Exercise real transfers and atomics on systems without udmabuf.
        // Give the span sole ownership of a resident buffer during dispatch.
        renderer.resident_buffer(key, input.len() as u64).unwrap();
        renderer.upload_resident(key, 0, &input).unwrap();
        let address = renderer.resident_address(key).unwrap();
        let (buffer, memory, size) = renderer.resident.remove(&key).unwrap();
        renderer.addressed.push(AddressedSpan {
            file,
            start: 0,
            size,
            buffer,
            memory,
            address,
            #[cfg(target_os = "linux")]
            imported: 0,
        });
        let Some(expected) = reduce_pages(&mut renderer, address, file) else {
            return;
        };
        let span = renderer.addressed.pop().unwrap();
        renderer
            .resident
            .insert(key, (span.buffer, span.memory, span.size));
        let token = renderer.read_resident(key, 0, size).unwrap();
        renderer.flush().unwrap();
        let actual = renderer.take_reads(&[token]).remove(&token).unwrap();
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.iter().zip(&expected).position(|(a, b)| a != b), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn local_reductions_order_repeated_dispatches_and_preserve_neighbors() {
        use echora_shader_abi::PAGE_SIZE;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::fs::FileExt;
        let Ok(gpu) = Gpu::new() else { return };
        if gpu.shader_objects().is_err() || !gpu.buffer_device_address {
            return;
        }
        // SAFETY: valid name and flags. File owns the descriptor hereafter.
        let fd = unsafe {
            libc::memfd_create(
                c"echora-reduction".as_ptr(),
                libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC,
            )
        };
        assert!(fd >= 0);
        let backing = unsafe { std::fs::File::from_raw_fd(fd) };
        backing.set_len(2 * PAGE_SIZE).unwrap();
        // SAFETY: the file is open and permits seals.
        assert_eq!(
            unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) },
            0
        );
        let mut renderer = Renderer::new(gpu).unwrap();
        let Some(address) = renderer
            .address_span(backing.as_raw_fd(), 0, 2 * PAGE_SIZE)
            .unwrap()
        else {
            return;
        };
        backing.write_all_at(&reduction_input(), 0).unwrap();
        let Some(expected) = reduce_pages(&mut renderer, address, fd) else {
            return;
        };
        let mut actual = vec![0; expected.len()];
        backing.read_exact_at(&mut actual, 0).unwrap();
        assert_eq!(actual.iter().zip(&expected).position(|(a, b)| a != b), None);
    }

    #[test]
    fn releasing_part_of_an_import_preserves_neighbors_and_holds_bindings() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        let page = 4096;
        let mut storage = |key, file, start| {
            renderer.resident_buffer(key, page).unwrap();
            let (buffer, memory, size) = renderer.resident.remove(&key).unwrap();
            renderer.report_buffers.remove(&buffer);
            AddressedSpan {
                file,
                start,
                size,
                buffer,
                memory,
                address: renderer.buffer_address(buffer).unwrap(),
                #[cfg(target_os = "linux")]
                imported: 0,
            }
        };
        let left = storage(1, 7, 0);
        let middle = storage(2, 7, page);
        let alias = storage(3, 8, page);
        let right = storage(4, 7, 2 * page);
        let old = storage(5, 7, page);
        let shared = storage(6, 7, page);
        renderer.addressed.extend([left, middle, alias, right]);
        renderer.superseded.push(old);
        renderer
            .shared
            .push(((7, page, page), shared.buffer, shared.memory));
        renderer.shared_bytes = page;
        let allocation = renderer.addressed.as_ptr();
        renderer.begin_buffer_bindings();
        renderer.release_file_range(7, page + 8, 0);
        assert_eq!(renderer.addressed.len(), 4);
        renderer.release_file_range(7, page + 8, page - 8);
        assert_eq!(renderer.addressed.as_ptr(), allocation);
        assert_eq!(
            renderer
                .addressed
                .iter()
                .map(|s| s.buffer)
                .collect::<Vec<_>>(),
            [left.buffer, alias.buffer, right.buffer]
        );
        assert_eq!(renderer.superseded_spans(), (0, 0, true));
        assert_eq!(renderer.shared_bytes, 0);
        assert!(renderer.shared.is_empty());
        renderer.flush().unwrap();
        assert_eq!(
            renderer.binding_retirements.held,
            [middle, old, shared].map(|s| (s.buffer, s.memory))
        );
        renderer.end_buffer_bindings();
        renderer.flush().unwrap();
        assert!(renderer.slot.retired_buffers.is_empty());
    }

    #[test]
    fn shared_page_tail_matches_import_bounds_at_every_start_offset() {
        use echora_shader_abi::PAGE_SIZE as P;
        for at in 0..P {
            for length in [0, 1, P - at, P - at + 1, P - 1, P, 2 * P - at, 2 * P] {
                let bytes = super::shared_page_bytes(at, length).unwrap();
                let end = (at + length).next_multiple_of(P);
                assert!(bytes <= length);
                assert!(at + bytes.next_multiple_of(P) <= end);
                if bytes < length {
                    assert!(bytes.is_multiple_of(P));
                    assert!(at + bytes + P > end);
                }
            }
        }
        assert!(super::shared_page_bytes(u64::MAX, 2).is_err());
        assert!(super::shared_page_bytes(u64::MAX - 1, 1).is_err());
    }

    #[test]
    fn shared_page_tail_stays_inside_the_import() {
        use echora_shader_abi::PAGE_SIZE as P;
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        // Stand in for a completed two-page import without requiring DMA-BUF.
        renderer.resident_buffer(1, 2 * P).unwrap();
        let (buffer, memory, size) = renderer.resident.remove(&1).unwrap();
        renderer.report_buffers.remove(&buffer);
        let address = renderer.buffer_address(buffer).unwrap();
        let file = 21;
        renderer.addressed.push(AddressedSpan {
            file,
            start: 0,
            size,
            buffer,
            memory,
            address,
            #[cfg(target_os = "linux")]
            imported: 0,
        });
        let (start, bytes) = renderer
            .address_pages(file, 24, 2 * P - 24)
            .unwrap()
            .unwrap();
        let pages: Vec<_> = (0..bytes.div_ceil(P)).map(|i| start + i * P).collect();
        renderer.set_page_table(0, &pages).unwrap();
        renderer.check_page_table().unwrap();
        assert_eq!(pages, [address + 24]);
        assert_eq!(renderer.address_pages(file, 24, P - 24).unwrap(), None);
        assert_eq!(
            renderer.address_pages(file, 24, P - 23).unwrap(),
            Some((address + 24, P - 23))
        );
        assert_eq!(
            renderer.address_pages(file, 0, P + 1).unwrap(),
            Some((address, P + 1))
        );
        assert_eq!(
            renderer.address_span(file, 24, 8).unwrap(),
            Some(address + 24)
        );
    }

    #[test]
    fn equal_offsets_in_separate_files_keep_their_own_imports() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        let page = 4096;
        let (first, second) = (21, 22);
        let storage = |renderer: &mut Renderer, key| {
            renderer.resident_buffer(key, page).unwrap();
            let (buffer, memory, _) = renderer.resident.remove(&key).unwrap();
            let address = renderer.buffer_address(buffer).unwrap();
            (buffer, memory, address)
        };
        // Seed the completed Vulkan imports so lookup and retirement are
        // exercised even on hosts without the Linux sharing device.
        let (first_buffer, first_memory, first_address) = storage(&mut renderer, 0);
        renderer.addressed.push(AddressedSpan {
            file: first,
            start: 0,
            size: page,
            buffer: first_buffer,
            memory: first_memory,
            address: first_address,
            #[cfg(target_os = "linux")]
            imported: 0,
        });
        let (second_buffer, second_memory, second_address) = storage(&mut renderer, 1);
        renderer.addressed.push(AddressedSpan {
            file: second,
            start: 0,
            size: page,
            buffer: second_buffer,
            memory: second_memory,
            address: second_address,
            #[cfg(target_os = "linux")]
            imported: 0,
        });
        let (bound, bound_memory, _) = storage(&mut renderer, 2);
        renderer
            .shared
            .push(((second, page, page), bound, bound_memory));
        renderer.shared_bytes += page;
        renderer
            .shared_refused
            .extend([(first, page * 2, page), (second, page * 2, page)]);
        for (file, buffer, address) in [
            (first, first_buffer, first_address),
            (second, second_buffer, second_address),
        ] {
            assert_eq!(
                renderer.address_span(file, 24, 8).unwrap(),
                Some(address + 24)
            );
            assert_eq!(
                renderer.import_file(file, 24, 8).unwrap(),
                Some((buffer, 24))
            );
            assert!(renderer.shares_device_range(file, 24, 8, address + 24));
        }
        assert!(!renderer.shares_device_range(second, 24, 8, first_address + 24));
        renderer.release_file_range(first, 0, page * 3);
        assert!(!renderer.shares_device_range(first, 24, 8, first_address + 24));
        assert!(renderer.shares_device_range(second, 24, 8, second_address + 24));
        assert_eq!(
            renderer.import_file(second, page + 24, 8).unwrap(),
            Some((bound, 24))
        );
        assert!(renderer.shared_refused.contains(&(second, page * 2, page)));
        assert!(!renderer.shared_refused.contains(&(first, page * 2, page)));
        assert_eq!(
            renderer.slot.retired_buffers,
            [(first_buffer, first_memory)]
        );

        // A binding can name the old import before rebuilding the page
        // table joins its span. A flush during preparation must leave it
        // owned until the binding's consumer has been recorded.
        renderer.begin_buffer_bindings();
        assert_eq!(
            renderer.import_file(second, 24, 8).unwrap(),
            Some((second_buffer, 24))
        );
        renderer.superseded.push(renderer.addressed.pop().unwrap());
        renderer.take_superseded(1);
        renderer.flush().unwrap();
        assert!(renderer.slot.retired_buffers.is_empty());
        renderer.end_buffer_bindings();
        assert_eq!(
            renderer.slot.retired_buffers,
            [(second_buffer, second_memory)]
        );
        renderer.flush().unwrap();
        assert!(renderer.slot.retired_buffers.is_empty());
    }

    #[test]
    fn recorded_page_table_read_keeps_unmapped_pages_until_submission() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        renderer.resident_buffer(7, 8192).unwrap();
        let address = renderer.resident_address(7).unwrap();
        let (original, _) = renderer.set_page_table(9, &[address, 0]).unwrap();
        renderer.commands().unwrap();
        renderer.record_page_table_read(original.address);
        // No mapping changed, so a reader alone must not force a copy.
        assert_eq!(
            renderer.set_page_table(9, &[address, 0]).unwrap(),
            (original, false)
        );
        let (replacement, extended) = renderer
            .patch_page_table(9, 2, &[(1, &[address + 4096])])
            .unwrap();
        assert_ne!(replacement.address, original.address);
        assert!(!extended);
        assert!(renderer.validate_page_table_binding(original).is_err());
        renderer.validate_page_table_binding(replacement).unwrap();
        assert_eq!(renderer.page_table_entries(), [address, address + 4096]);
        assert_eq!(
            renderer.slot.retired_page_tables[0].buffer.read_bytes(16),
            [address.to_le_bytes(), [0; 8]].concat()
        );
        renderer.flush().unwrap();
    }

    #[test]
    fn page_table_extension_preserves_a_submitted_readers_buffer() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let (buffer, _) = renderer.resident_buffer(9, 8192).unwrap();
        let Some(address) = renderer.buffer_address(buffer) else {
            return;
        };
        let (original, _) = renderer.set_page_table(8, &[address, 0]).unwrap();
        let device = renderer.device().clone();
        let mut timeline = vk::PhysicalDeviceVulkan12Features::default();
        let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline);
        // SAFETY: the instance and physical device are live.
        unsafe {
            renderer
                .gpu
                .instance
                .get_physical_device_features2(renderer.gpu.physical, &mut features);
        }
        if timeline.timeline_semaphore == 0 {
            return;
        }
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut kind);
        // SAFETY: the feature is enabled and the device is live.
        let gate = unsafe { device.create_semaphore(&info, None) }.unwrap();

        renderer.commands().unwrap();
        renderer.record_page_table_read(original.address);
        let wait = [gate];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let mut value = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&[1]);
        let prior = vk::SubmitInfo::default()
            .wait_semaphores(&wait)
            .wait_dst_stage_mask(&stages)
            .push_next(&mut value);
        let queue = renderer.gpu.queue;
        {
            let _hold = renderer.queue_lock.lock().unwrap();
            // SAFETY: the queue is held and the live timeline semaphore
            // is signaled below, before waiting for either submission.
            unsafe { device.queue_submit(queue, &[prior], vk::Fence::null()) }.unwrap();
        }
        let submitted = renderer.submit_frame();
        let replacement = renderer.set_page_table(8, &[address, address + 4096]);
        let resized = renderer.patch_page_table(8, 3, &[(0, &[0])]);
        let original_bytes = renderer
            .slot
            .retired_page_tables
            .first()
            .map(|table| table.buffer.read_bytes(16));
        let signal = vk::SemaphoreSignalInfo::default().semaphore(gate).value(1);
        // SAFETY: signal a new value on a live timeline semaphore.
        let released = unsafe { device.signal_semaphore(&signal) };
        let finished = renderer.flush();
        submitted.unwrap();
        released.unwrap();
        finished.unwrap();
        // SAFETY: the last submission's fence orders the earlier wait.
        unsafe { device.destroy_semaphore(gate, None) };

        let (after, extended) = replacement.unwrap();
        assert!(!extended);
        assert_ne!(original.address, after.address);
        let (new_extent, extended) = resized.unwrap();
        assert!(!extended);
        assert_ne!(new_extent.address, original.address);
        assert_eq!(renderer.page_table_entries(), [0, address + 4096, 0]);
        assert_eq!(
            original_bytes.unwrap(),
            [address.to_le_bytes(), [0; 8]].concat()
        );
    }

    #[test]
    fn page_table_cache_keeps_reusable_sizes_when_a_large_buffer_finishes() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        for bytes in [2048, 4096, 16384] {
            let buffer = renderer
                .host_buffer_with(bytes, vk::BufferUsageFlags::STORAGE_BUFFER, true)
                .unwrap();
            renderer.free_page_tables.push(RecycledPageTable {
                buffer,
                dirty: std::iter::once(0..bytes as usize / 8).collect(),
            });
        }
        renderer.trim_free_page_tables(4096);
        let sizes: Vec<_> = renderer
            .free_page_tables
            .iter()
            .map(|table| table.buffer.size)
            .collect();
        assert_eq!(sizes, [2048, 4096]);

        renderer.set_page_table(8, &[0; 512]).unwrap();
        assert_eq!(renderer.take_stats()["stat: page table buffers reused"], 1);
    }

    #[test]
    fn resized_page_tables_reuse_only_finished_exact_sizes_with_valid_entries() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        let initial = [11u64, 22, 33, 44, 71, 72, 73, 74];
        let (large, _) = renderer.set_page_table(5, &initial).unwrap();
        renderer.commands().unwrap();
        renderer.record_page_table_read(large.address);
        let (small, extended) = renderer.patch_page_table(5, 4, &[(1, &[200])]).unwrap();
        assert!(!extended);
        assert_ne!(large.address, small.address);
        let as_bytes = |entries: &[u64]| {
            entries
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let retired = &renderer.slot.retired_page_tables[0];
        assert_eq!(retired.buffer.read_bytes(64), as_bytes(&initial));
        assert_eq!(retired.dirty, [1..2, 4..8]);
        assert!(renderer.patch_page_table(6, 8, &[]).is_err());
        if usize::BITS > 32 {
            assert!(renderer.patch_page_table(5, usize::MAX, &[]).is_err());
        }
        assert!(renderer.patch_page_table(5, 8, &[(7, &[1, 2])]).is_err());
        assert_eq!(renderer.page_table_entries(), [11, 200, 33, 44]);
        renderer.flush().unwrap();
        // The recycled large table must clear the intervening truncated tail,
        // keep the latest prefix changes, and write new entries from patches.
        let (regrown, extended) = renderer.patch_page_table(5, 8, &[(6, &[91])]).unwrap();
        assert!(!extended);
        assert_eq!(large.address, regrown.address);
        assert_eq!(
            renderer.page_table.as_ref().unwrap().buffer.read_bytes(64),
            as_bytes(&[11, 200, 33, 44, 0, 0, 91, 0])
        );
        renderer.flush().unwrap();

        // Rebase without patches; on a return to the smaller allocation,
        // bytes left from the old first page cannot become visible.
        renderer
            .set_page_table(19, &[1, 2, 3, 4, 5, 6, 7, 8])
            .unwrap();
        renderer.flush().unwrap();
        let (rebased, _) = renderer.patch_page_table(19, 4, &[]).unwrap();
        assert_eq!(rebased.address, small.address);
        assert_eq!(
            renderer.page_table.as_ref().unwrap().buffer.read_bytes(32),
            as_bytes(&[1, 2, 3, 4])
        );
        renderer.flush().unwrap();

        // An extent outside the two-current-tables byte budget is discarded
        // after completion, however recently it was used.
        renderer.patch_page_table(19, 1, &[]).unwrap();
        renderer.flush().unwrap();
        assert!(renderer.free_page_tables.len() <= 2);
        assert!(
            renderer
                .free_page_tables
                .iter()
                .map(|t| t.buffer.size)
                .sum::<u64>()
                <= 16
        );
        let (large_again, _) = renderer.patch_page_table(19, 8, &[]).unwrap();
        assert_eq!(large_again.page_count, 8);
        assert_eq!(
            renderer.page_table.as_ref().unwrap().buffer.read_bytes(64),
            as_bytes(&[1, 0, 0, 0, 0, 0, 0, 0])
        );
    }

    #[test]
    fn recycled_empty_page_table_clears_its_unused_word_on_growth() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        let (empty, _) = renderer.set_page_table(5, &[]).unwrap();
        // Model nonzero allocator contents. No command reads this buffer.
        renderer
            .page_table
            .as_ref()
            .unwrap()
            .buffer
            .write_page_addresses(0, &[0xdead0000]);
        renderer.patch_page_table(5, 2, &[]).unwrap();
        renderer.flush().unwrap();
        let (single, _) = renderer.patch_page_table(5, 1, &[]).unwrap();
        assert_eq!(single.address, empty.address);
        assert_eq!(renderer.page_table_entries(), [0]);
        assert_eq!(
            renderer.page_table.as_ref().unwrap().buffer.read_bytes(8),
            [0; 8]
        );
    }

    #[test]
    fn page_table_replacement_tracks_only_changed_runs_across_reuse() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        renderer.resident_buffer(7, 8192).unwrap();
        let address = renderer.resident_address(7).unwrap();
        let mut entries = vec![0u64; 4099];
        entries[3] = address;
        entries[2048] = address;
        let bytes = |entries: &[u64]| {
            entries
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let (original, _) = renderer.set_page_table(9, &entries).unwrap();
        renderer.commands().unwrap();
        renderer.record_page_table_read(original.address);
        let prior = bytes(&entries);
        entries[3] = address + 4096;
        entries[512] = address;
        entries[4098] = address;
        let (replacement, _) = renderer.set_page_table(9, &entries).unwrap();
        assert_ne!(replacement.address, original.address);
        let old = &renderer.slot.retired_page_tables[0];
        assert_eq!(old.dirty, [0..1024, 4096..4099]);
        assert_eq!(old.buffer.read_bytes(prior.len()), prior);
        renderer.flush().unwrap();

        // Include the tail from the previous replacement, even though
        // this update doesn't mention it. Keep the untouched middle.
        entries[512] = 0;
        entries[3000] = address;
        let (reused, _) = renderer
            .patch_page_table(
                9,
                entries.len(),
                &[(1, &entries[1..1800]), (2500, &entries[2500..4000])],
            )
            .unwrap();
        assert_eq!(reused.address, original.address);
        assert_eq!(renderer.page_table_entries(), entries);
        let current = renderer.page_table.as_ref().unwrap();
        assert_eq!(current.buffer.read_bytes(prior.len()), bytes(&entries));
    }

    #[test]
    #[ignore = "manual timing of page table replacements on Vulkan"]
    fn page_table_patch_cost() {
        let mut renderer = renderer().expect("Vulkan renderer");
        renderer.resident_buffer(7, 8192).unwrap();
        let address = renderer.resident_address(7).unwrap();
        let mut entries = vec![0; 262144];
        for size in [1, 4096, entries.len()] {
            entries.fill(0);
            entries[0] = address;
            renderer.set_page_table(0, &entries).unwrap();
            renderer.flush().unwrap();
            let mut samples = Vec::new();
            for i in 0..43 {
                entries[0] = address + (i % 2) * 4096;
                let start = std::time::Instant::now();
                renderer
                    .patch_page_table(0, entries.len(), &[(0, &entries[..size])])
                    .unwrap();
                let elapsed = start.elapsed();
                renderer.flush().unwrap();
                if i >= 2 {
                    samples.push(elapsed.as_nanos());
                }
                assert_eq!(renderer.page_table_entries(), entries);
                let table = renderer.page_table.as_ref().unwrap();
                assert_eq!(table.buffer.read_bytes(8), entries[0].to_le_bytes());
            }
            samples.sort_unstable();
            eprintln!("patch-cost {size} {}", samples[samples.len() / 2]);
        }
    }

    #[test]
    fn recycled_page_table_includes_changes_after_its_retirement() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        renderer.resident_buffer(7, 8192).unwrap();
        let address = renderer.resident_address(7).unwrap();
        let mut entries = vec![0; 1025];
        entries[128] = address;
        entries[131] = address + 4096;
        entries[1024] = address;
        let (original, _) = renderer.set_page_table(0x100, &entries).unwrap();
        renderer.commands().unwrap();
        renderer.record_page_table_read(original.address);
        entries[128] = address + 4096;
        let (replacement, extended) = renderer
            .patch_page_table(0x100, entries.len(), &[(128, &entries[128..129])])
            .unwrap();
        assert!(!extended);
        assert_ne!(original.address, replacement.address);

        entries[130] = address + 4096;
        entries[900] = address + 4096;
        let (extended_in_place, extended) = renderer
            .patch_page_table(
                0x100,
                entries.len(),
                &[(130, &entries[130..131]), (900, &entries[900..901])],
            )
            .unwrap();
        assert!(extended);
        assert_eq!(replacement.address, extended_in_place.address);
        assert_eq!(
            renderer.slot.retired_page_tables[0].dirty,
            [128..129, 130..131, 900..901]
        );
        let old = &renderer.slot.retired_page_tables[0].buffer;
        let prefix = old.read_bytes(901 * 8);
        assert_eq!(&prefix[128 * 8..129 * 8], &address.to_le_bytes());
        assert_eq!(&prefix[130 * 8..131 * 8], &[0; 8]);
        assert_eq!(&prefix[900 * 8..901 * 8], &[0; 8]);
        renderer.flush().unwrap();

        entries[131] = address;
        let (reused, extended) = renderer
            .patch_page_table(0x100, entries.len(), &[(131, &entries[131..132])])
            .unwrap();
        assert!(!extended);
        assert_eq!(reused.address, original.address);
        let expected: Vec<_> = entries
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        assert_eq!(
            renderer
                .page_table
                .as_ref()
                .unwrap()
                .buffer
                .read_bytes(expected.len()),
            expected,
        );
    }

    #[test]
    fn a_failed_host_buffer_allocation_can_be_retried() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        let types = renderer.memory_types;
        renderer.memory_types.memory_type_count = 0;
        let usage = vk::BufferUsageFlags::TRANSFER_SRC;
        assert!(renderer.host_buffer(64, usage).is_err());
        renderer.memory_types = types;
        let mut buffer = renderer.host_buffer(64, usage).unwrap();
        buffer.write(32, &[6, 5, 4]);
        assert_eq!(buffer.slice_mut(32, 3), &[6, 5, 4]);
        buffer.destroy(&renderer.gpu.device);
    }

    #[test]
    fn resident_replacement_keeps_prior_commands_and_recovers_from_allocation_failure() {
        let Ok(gpu) = crate::vulkan::Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        let (first, _) = renderer.resident_buffer(7, 64).unwrap();
        renderer.upload_resident(7, 0, &[7, 8, 9, 10]).unwrap();
        let memory_types = renderer.memory_types;
        renderer.memory_types.memory_type_count = 0;
        let failed = renderer.resident_buffer(7, 128);
        renderer.memory_types = memory_types;
        assert!(failed.is_err());
        assert_eq!(renderer.resident_buffer(7, 64).unwrap(), (first, false));
        let old_bytes = renderer.read_resident(7, 0, 4).unwrap();
        let (second, created) = renderer.resident_buffer(7, 128).unwrap();
        assert!(created);
        assert_ne!(first, second);
        renderer.upload_resident(7, 0, &[20, 21, 22, 23]).unwrap();
        let new_bytes = renderer.read_resident(7, 0, 4).unwrap();
        renderer.flush().unwrap();
        let reads = renderer.take_reads(&[old_bytes, new_bytes]);
        assert_eq!(reads[&old_bytes], [7, 8, 9, 10]);
        assert_eq!(reads[&new_bytes], [20, 21, 22, 23]);
        // A condition can outlive the submission in which its pool was retired.
        renderer.set_condition(Some((second, 0, false)));
        renderer.retire_resident_buffer(7);
        renderer.flush().unwrap();
        assert_eq!(
            renderer.retired_condition.map(|(buffer, _)| buffer),
            Some(second)
        );
        renderer.set_condition(Some((second, 4, true)));
        assert!(renderer.retired_condition.is_some());
        renderer.set_condition(None);
        assert!(renderer.retired_condition.is_none());
        renderer.flush().unwrap();
        assert!(renderer.slot.retired_buffers.is_empty());
    }

    #[test]
    fn prepared_texture_views_survive_a_flush_before_recording() {
        use crate::draw::{TextureSource, UploadRegion};
        let Some(mut renderer) = renderer() else {
            return;
        };
        let source = |width| TextureSource::Upload {
            key: 31,
            generation: u64::from(width),
            width,
            height: 1,
            shape: ImageShape::D2 { layers: 1 },
            format: vk::Format::R8G8B8A8_UNORM,
            texels: std::sync::Arc::new(vec![0x71; 4 * width as usize]),
            levels: [UploadRegion {
                level: 0,
                layer: 0,
                width,
                height: 1,
                depth: 1,
                offset: 0,
            }]
            .into(),
        };
        renderer.begin_buffer_bindings();
        let image = renderer.texture_view(&source(4), 2).unwrap();
        let texel = renderer.texel_buffer_view(&source(4)).unwrap();
        // A different layout under the same key replaces both views.
        assert_ne!(renderer.texture_view(&source(8), 2).unwrap(), image);
        assert_ne!(renderer.texel_buffer_view(&source(8)).unwrap(), texel);
        renderer.flush_async().unwrap();
        renderer.flush().unwrap();
        // Only inspect ownership. Never submit commands using a stale view.
        renderer.recording_commands().unwrap();
        renderer.end_buffer_bindings();
        let held_image = renderer.view_infos.contains_key(&image);
        let held_texel = renderer
            .slot
            .retired_texel_buffers
            .iter()
            .any(|(_, view)| *view == texel);
        assert_eq!((held_image, held_texel), (true, true));
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: textures retired while preparing bindings"], 2);
        assert_eq!(stats["stat: submissions with held binding textures"], 1);
        renderer.flush().unwrap();
        assert!(!renderer.view_infos.contains_key(&image));
        assert!(renderer.slot.retired_texel_buffers.is_empty());
    }

    #[test]
    fn prepared_buffer_survives_a_flush_before_recording() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let (selected, _) = renderer.resident_buffer(1, 4096).unwrap();
        renderer.upload_resident(1, 0, &[1, 2, 3, 4]).unwrap();
        renderer.begin_buffer_bindings();
        // A later binding needs a larger buffer under the same key.
        let (replacement, _) = renderer.resident_buffer(1, 8192).unwrap();
        assert_ne!(selected, replacement);
        renderer.flush_async().unwrap();
        renderer.flush().unwrap();
        // Simulate the consumer in the next batch. Never issue a Vulkan
        // command against a potentially released buffer in this test.
        renderer.recording_commands().unwrap();
        renderer.end_buffer_bindings();
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: submissions with held binding buffers"], 1);
        assert_eq!(stats["stat: flushes with held binding buffers"], 1);
        assert_eq!(stats["stat: buffers retired while preparing bindings"], 1);
        assert!(
            renderer
                .slot
                .retired_buffers
                .iter()
                .any(|&(buffer, _)| buffer == selected)
        );
        renderer.flush().unwrap();
        assert!(renderer.slot.retired_buffers.is_empty());
    }

    #[test]
    fn page_address_check_tracks_resident_buffer_retirement() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        let page = echora_shader_abi::PAGE_SIZE;
        renderer.resident_buffer(7, page * 2).unwrap();
        let address = renderer.resident_address(7).unwrap();
        renderer
            .set_page_table(0x100, &[0, address + page])
            .unwrap();
        renderer.check_page_table().unwrap();
        // Only inspect the CPU table. No command reads the retired address.
        renderer.retire_resident_buffer(7);
        let error = renderer.check_page_table().unwrap_err();
        assert!(error.contains("page 0x101"));
        renderer.set_page_table(0x100, &[0, 0]).unwrap();
        renderer.check_page_table().unwrap();
    }

    #[test]
    fn the_page_table_and_resident_buffers_have_device_addresses() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.gpu.buffer_device_address {
            return;
        }
        let (_, created) = renderer.resident_buffer(7, 8192).unwrap();
        assert!(created);
        let resident = renderer.resident_address(7).unwrap();
        assert_ne!(resident, 0);
        let mut entries = vec![0; 1025];
        entries[0] = resident;
        entries[2] = resident + 4096;
        let (table, extended) = renderer.set_page_table(0x100, &entries).unwrap();
        assert!(!extended);
        assert_ne!(table.address, 0);
        assert_eq!((table.first_page, table.page_count), (0x100, 1025));

        let (again, extended) = renderer.set_page_table(0x100, &entries).unwrap();
        assert_eq!(again, table);
        assert!(!extended);

        entries[1] = resident + 4096;
        entries[1024] = resident;
        let before = renderer.page_table_entries().to_vec();
        assert!(
            renderer
                .patch_page_table(
                    0x100,
                    entries.len(),
                    &[(1, &entries[1..3]), (2, &entries[2..3])]
                )
                .is_err()
        );
        assert!(
            renderer
                .patch_page_table(
                    0x100,
                    entries.len(),
                    &[(1, &entries[1..2]), (1025, &entries[1024..])]
                )
                .is_err()
        );
        assert_eq!(renderer.page_table_entries(), before);
        let (same, extended) = renderer
            .patch_page_table(
                0x100,
                entries.len(),
                &[(1, &entries[1..2]), (1024, &entries[1024..])],
            )
            .unwrap();
        assert_eq!(same, table);
        assert!(extended);
        assert_eq!(renderer.page_table_entries(), entries);
        let expected: Vec<_> = entries
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect();
        assert_eq!(
            renderer
                .page_table
                .as_ref()
                .unwrap()
                .buffer
                .read_bytes(expected.len()),
            expected
        );

        renderer.commands().unwrap();
        entries[0] = 0;
        entries[1] = resident;
        let (replaced, extended) = renderer
            .patch_page_table(0x100, entries.len(), &[(0, &entries[..2])])
            .unwrap();
        assert_eq!(renderer.page_table_entries(), entries);
        assert!(!extended);
        assert_ne!(replaced.address, table.address);
        assert!(renderer.free_page_tables.is_empty());
        assert_eq!(renderer.slot.retired_page_tables.len(), 1);

        renderer.flush().unwrap();
        entries[0] = resident + 4096;
        entries[1] = 0;
        entries[2] = resident;
        let (reused, extended) = renderer.set_page_table(0x200, &entries).unwrap();
        assert!(!extended);
        assert_eq!(reused.address, table.address);
        assert_eq!((reused.first_page, reused.page_count), (0x200, 1025));
        assert_eq!(renderer.page_table_entries(), entries);
        let expected: Vec<_> = entries
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect();
        assert_eq!(
            renderer
                .page_table
                .as_ref()
                .unwrap()
                .buffer
                .read_bytes(expected.len()),
            expected
        );
        let (rebased, extended) = renderer.set_page_table(0x201, &entries).unwrap();
        assert!(!extended);
        assert_ne!(rebased.address, reused.address);
    }

    #[test]
    fn clip_limits_to_bounds() {
        assert_eq!(clip([-5, 2, 20, 4], [0, 0, 10, 10]), [0, 2, 10, 4]);
        assert_eq!(clip([12, 0, 4, 4], [0, 0, 10, 10])[2], -2);
        assert!(clip([i32::MAX, 0, 4, 4], [0, 0, 10, 10])[2] < 0);
    }

    #[test]
    fn relative_mip_views_keep_their_source_ranges() {
        use crate::draw::{ImageShape, Sampler, TextureSource};

        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer
            .target_with_levels(7, 8, 8, vk::Format::R8G8B8A8_UNORM, 4)
            .unwrap();
        let sampler = Sampler {
            view_levels: Some((0, 1)),
            ..Default::default()
        };
        for base_level in [1, 2, 1] {
            let source = TextureSource::TargetView {
                key: 7,
                base_level,
                level_count: 2,
                base_layer: 0,
                layer_count: 1,
            };
            let view = renderer
                .texture_view_swizzled(&source, 2, &sampler)
                .unwrap();
            let range = renderer.view_infos[&view].range;
            assert_eq!((range.base_mip_level, range.level_count), (base_level, 1));
        }
        for relative_base in [1, 2, 3] {
            let sampler = Sampler {
                view_levels: Some((relative_base, 0)),
                ..Default::default()
            };
            let view = renderer
                .texture_view_swizzled(&TextureSource::Target(7), 2, &sampler)
                .unwrap();
            let range = renderer.view_infos[&view].range;
            assert_eq!(
                (range.base_mip_level, range.level_count),
                (relative_base, 4 - relative_base)
            );
        }
        renderer
            .shaped_target(
                9,
                8,
                1,
                ImageShape::D1 { layers: 3 },
                vk::Format::R8G8B8A8_UNORM,
                4,
            )
            .unwrap();
        let source = TextureSource::TargetView {
            key: 9,
            base_level: 1,
            level_count: 2,
            base_layer: 1,
            layer_count: 2,
        };
        for (texture_type, view_type, layer_count) in [
            (0, vk::ImageViewType::TYPE_1D, 1),
            (1, vk::ImageViewType::TYPE_1D_ARRAY, 2),
        ] {
            let view = renderer.texture_view(&source, texture_type).unwrap();
            let info = &renderer.view_infos[&view];
            assert_eq!(info.view_type, view_type);
            assert_eq!(
                (
                    info.range.base_mip_level,
                    info.range.level_count,
                    info.range.base_array_layer,
                    info.range.layer_count,
                ),
                (1, 2, 1, layer_count),
            );
        }
        renderer
            .shaped_target(
                8,
                8,
                8,
                ImageShape::D3 { depth: 8 },
                vk::Format::R8G8B8A8_UNORM,
                4,
            )
            .unwrap();
        let volume = TextureSource::TargetView {
            key: 8,
            base_level: 1,
            level_count: 2,
            base_layer: 0,
            layer_count: 1,
        };
        let view = renderer.texture_view(&volume, 4).unwrap();
        let range = renderer.view_infos[&view].range;
        assert_eq!((range.base_mip_level, range.level_count), (1, 2));
    }

    #[test]
    fn combined_depth_stencil_uploads_copy_each_plane() {
        use crate::draw::{ImageShape, TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::D32_SFLOAT_S8_UINT;
        let shape = ImageShape::D2 { layers: 2 };
        if renderer.shaped_target(9, 2, 1, shape, format, 2).is_err() {
            // D32_SFLOAT_S8_UINT is optional.
            return;
        }
        let contents = [
            (0, 0, vec![0.125_f32, 0.25_f32], vec![9, 25]),
            (0, 1, vec![0.375, 0.5], vec![72, 255]),
            (1, 0, vec![0.625], vec![94]),
            (1, 1, vec![0.75], vec![141]),
        ];
        let mut texels = Vec::new();
        let levels: std::sync::Arc<[UploadRegion]> = contents
            .iter()
            .map(|(level, layer, depth, stencil)| {
                let offset = texels.len() as u64;
                texels.extend(depth.iter().flat_map(|value| value.to_le_bytes()));
                texels.extend(stencil);
                texels.resize(texels.len().next_multiple_of(4), 0);
                UploadRegion {
                    level: *level,
                    layer: *layer,
                    width: depth.len() as u32,
                    height: 1,
                    depth: 1,
                    offset,
                }
            })
            .collect();
        let mut source = TextureSource::Upload {
            key: 6,
            generation: 1,
            width: 2,
            height: 1,
            shape,
            format,
            texels: std::sync::Arc::new(texels),
            levels: levels.clone(),
        };
        renderer.initialize_target(9, &source).unwrap();
        if let TextureSource::Upload { texels, .. } = &mut source {
            *texels = Default::default();
        }
        let TextureSource::Upload { texels, .. } = renderer.with_texels(&source).unwrap() else {
            unreachable!();
        };
        renderer.set_resolution_scale(Scale::new(2, 1).unwrap());
        renderer.shaped_target(10, 2, 1, shape, format, 2).unwrap();
        renderer.initialize_target(10, &source).unwrap();
        for (region, (level, layer, depth, stencil)) in levels.iter().zip(contents) {
            let rect = [0, 0, region.width, 1];
            let start = region.offset as usize;
            let depth: Vec<_> = depth.iter().flat_map(|value| value.to_le_bytes()).collect();
            let split = start + depth.len();
            assert_eq!(texels[start..split], depth);
            assert_eq!(texels[split..split + stencil.len()], stencil);
            assert_eq!(
                renderer
                    .read_target_plane_bytes(9, level, layer, 4, rect)
                    .unwrap(),
                depth
            );
            assert_eq!(
                renderer
                    .read_target_aspect_bytes(
                        9,
                        (level, layer),
                        rect,
                        (vk::ImageAspectFlags::STENCIL, 1)
                    )
                    .unwrap(),
                stencil
            );
            let expected = [depth, stencil].concat();
            for key in [9, 10] {
                assert_eq!(
                    renderer
                        .read_target_depth_stencil_plane_bytes(key, level, layer, rect)
                        .unwrap(),
                    expected
                );
            }
        }

        // The same format and extent use a direct copy across layers. Both
        // aspects move together and the adjacent destination texel stays.
        renderer
            .copy_target_level((9, 0, 1), [0, 0, 1, 1], (9, 0, 0), [1, 0, 1, 1])
            .unwrap();
        let expected: Vec<_> = [0.125_f32, 0.375]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .chain([9, 72])
            .collect();
        assert_eq!(
            renderer
                .read_target_depth_stencil_plane_bytes(9, 0, 0, [0, 0, 2, 1])
                .unwrap(),
            expected
        );
        assert_eq!(renderer.take_stats()["stat: direct depth target copies"], 1);
    }

    #[test]
    fn upload_views_select_layers_and_mips_together() {
        use crate::draw::{ImageShape, Sampler, TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        let mut texels = Vec::new();
        let mut levels = Vec::new();
        for level in 0..2 {
            let size = 2 >> level;
            for layer in 0..4 {
                levels.push(UploadRegion {
                    level,
                    layer,
                    width: size,
                    height: size,
                    depth: 1,
                    offset: texels.len() as u64,
                });
                texels.extend(std::iter::repeat_n(layer as u8, (size * size * 4) as usize));
            }
        }
        let source = TextureSource::Upload {
            key: 19,
            generation: 1,
            width: 2,
            height: 2,
            shape: ImageShape::D2 { layers: 4 },
            format: vk::Format::R8G8B8A8_UNORM,
            texels: std::sync::Arc::new(texels),
            levels: levels.into(),
        };
        for (texture_type, layers, selected) in [
            (2, (2, 0), (2, 1)),
            (3, (2, 0), (2, 2)),
            (3, (1, 1), (1, 1)),
            (3, (2, 0), (2, 2)),
        ] {
            let sampler = Sampler {
                view_levels: Some((1, 0)),
                view_layers: Some(layers),
                ..Default::default()
            };
            let view = renderer
                .texture_view_swizzled(&source, texture_type, &sampler)
                .unwrap();
            let range = renderer.view_infos[&view].range;
            assert_eq!((range.base_mip_level, range.level_count), (1, 1));
            assert_eq!((range.base_array_layer, range.layer_count), selected);
        }
        // A reused key and content hash can describe the same bytes with
        // different layer offsets. A matching extent alone cannot release them.
        let mut remapped = source.clone();
        let TextureSource::Upload { levels, .. } = &mut remapped else {
            unreachable!()
        };
        let regions = std::sync::Arc::make_mut(levels);
        (regions[0].layer, regions[1].layer) = (1, 0);
        assert!(!renderer.has_upload_source(&remapped));
        assert!(renderer.has_upload_source(&source));
        // Both an ordinary 2D-array binding and its 1D-row alias must
        // follow the layer remap when the byte-content hash stays the same.
        for (input, first) in [(&source, 0), (&remapped, 1), (&source, 0)] {
            for (kind, key) in [(3, 19), (1, 19 ^ super::ROW_UPLOAD_BIT)] {
                renderer.texture_view(input, kind).unwrap();
                let pixel = renderer.read_upload_slice(key, 0, 0).unwrap()[0];
                assert_eq!((pixel[0] * 255.0).round() as u8, first);
            }
        }
    }

    #[test]
    fn oversized_depth_planes_use_bounded_upload_bands() {
        use crate::draw::UploadRegion;

        let (width, height) = (12288, 12288);
        let size = u64::from(width) * u64::from(height) * 2;
        let mut bands = vec![(
            UploadRegion {
                width,
                height,
                depth: 1,
                level: 0,
                layer: 0,
                offset: 0,
            },
            0,
        )];
        super::split_large_upload_rows(&mut bands, size, vk::Format::D16_UNORM, 1);
        let mut rows = 0;
        for (band, y) in bands {
            assert_eq!(y, rows);
            assert_eq!(band.offset, u64::from(y) * u64::from(width) * 2);
            assert!(u64::from(band.height) * u64::from(width) * 2 <= super::RING_SIZE);
            rows += band.height;
        }
        assert_eq!(rows, height);
        assert_eq!(super::single_plane_bytes(vk::Format::D32_SFLOAT), 4);
        assert_eq!(super::single_plane_bytes(vk::Format::D32_SFLOAT_S8_UINT), 0);
    }

    #[test]
    fn streamed_depth_mip_preserves_rows_and_final_alignment() {
        use crate::draw::{ImageShape, TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        // D16 needs two padding bytes after this odd number of texels.
        let (width, height) = (6001u32, 6001u32);
        let size = (width as usize * height as usize * 2).next_multiple_of(4);
        let format = vk::Format::D16_UNORM;
        assert!(renderer.can_generate_upload_bands(7, size, [width, height], format, 1));
        let source = TextureSource::Upload {
            key: 7,
            generation: 1,
            width,
            height,
            shape: ImageShape::D2 { layers: 1 },
            format,
            texels: Default::default(),
            levels: vec![UploadRegion {
                width,
                height,
                depth: 1,
                level: 0,
                layer: 0,
                offset: 0,
            }]
            .into(),
        };
        let mut checked_rows = Vec::new();
        renderer
            .upload_generated_bands(&source, size, 1, |bands, output| {
                assert!(output.len() as u64 <= super::RING_SIZE);
                let first_offset = bands[0].0.offset;
                for &(region, y) in bands {
                    for row in [y, y + region.height - 1] {
                        let offset = (region.offset - first_offset) as usize
                            + ((row - y) as usize * width as usize + width as usize - 1) * 2;
                        output[offset..offset + 2].copy_from_slice(&(row as u16 + 1).to_le_bytes());
                        checked_rows.push(row);
                    }
                }
                Ok(())
            })
            .unwrap();
        assert!(checked_rows.len() > 2);
        let (_, target) = renderer.uploads.remove(&7).unwrap();
        renderer.insert_target(7, target);
        for row in checked_rows {
            let bytes = renderer
                .read_target_plane_bytes(7, 0, 0, 2, [width - 1, row, 1, 1])
                .unwrap();
            assert_eq!(bytes, (row as u16 + 1).to_le_bytes());
        }
    }

    #[test]
    fn oversized_color_mip_uses_the_ring_and_preserves_its_rows() {
        use crate::draw::{ImageShape, TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        let (width, height) = (4096, 4097);
        let mip_offset = (width * height * 4) as usize;
        let mip_bytes = ((width / 2) * (height / 2) * 4) as usize;
        let mut bytes = vec![0; mip_offset + mip_bytes];
        let colors = [[15, 31, 63, 127], [3, 5, 7, 9], [19, 23, 27, 33]];
        let locations = [(0, 3, 4095), (0, 5, 4096), (1, 7, 0)];
        for ((level, x, y), color) in locations.into_iter().zip(colors) {
            let start = if level == 0 { 0 } else { mip_offset };
            let offset = start + ((y * (width >> level) + x) * 4) as usize;
            bytes[offset..offset + 4].copy_from_slice(&color);
        }
        let source = TextureSource::Upload {
            key: 7,
            generation: 1,
            width,
            height,
            shape: ImageShape::D2 { layers: 1 },
            format: vk::Format::R8G8B8A8_UNORM,
            texels: std::sync::Arc::new(bytes),
            levels: [0, 1]
                .map(|level| UploadRegion {
                    level,
                    layer: 0,
                    width: width >> level,
                    height: height >> level,
                    depth: 1,
                    offset: if level == 0 { 0 } else { mip_offset as u64 },
                })
                .into(),
        };
        renderer.texture_view_for(&source).unwrap();
        assert!(
            renderer.slot.retired_texel_buffers.is_empty(),
            "dedicated staging buffer retained"
        );
        let (_, target) = renderer.uploads.remove(&7).unwrap();
        renderer.insert_target(7, target);
        for ((level, x, y), color) in locations.into_iter().zip(colors) {
            assert_eq!(
                renderer
                    .read_target_plane_bytes(7, level, 0, 4, [x, y, 1, 1])
                    .unwrap(),
                color
            );
        }
    }

    #[test]
    fn generated_upload_retries_after_a_partial_failure() {
        use crate::draw::{ImageShape, TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        let key = 19;
        // Padding forces several ring batches with only a few actual
        // pixels to read back from the GPU.
        let stride = super::RING_SIZE / 2;
        let levels: Vec<_> = (0..4)
            .map(|index| {
                let level = index / 2;
                let extent = 2 >> level;
                UploadRegion {
                    level,
                    layer: index % 2,
                    width: extent,
                    height: extent,
                    depth: 1,
                    offset: u64::from(index) * stride,
                }
            })
            .collect();
        let source = TextureSource::Upload {
            key,
            generation: 1,
            width: 2,
            height: 2,
            shape: ImageShape::D2 { layers: 2 },
            format: vk::Format::R8G8B8A8_UNORM,
            texels: Default::default(),
            levels: levels.clone().into(),
        };
        let size = (3 * stride + 4) as usize;
        let fill = |offset, bytes: &mut [u8]| {
            let end = offset + bytes.len() as u64;
            for region in levels
                .iter()
                .filter(|region| (offset..end).contains(&region.offset))
            {
                let start = (region.offset - offset) as usize;
                let length = (region.width * region.height * 4) as usize;
                bytes[start..start + length].fill(10 + (region.offset / stride) as u8);
            }
        };
        let failure = renderer.upload_generated(&source, size, |offset, bytes| {
            if offset != 0 {
                return Err("generated texels unavailable".into());
            }
            fill(offset, bytes);
            Ok(())
        });
        assert_eq!(failure, Err("generated texels unavailable".into()));
        assert!(!renderer.has_upload(key, 1));

        renderer
            .upload_generated(&source, size, |offset, bytes| {
                fill(offset, bytes);
                Ok(())
            })
            .unwrap();
        renderer.texture_view_for(&source).unwrap();
        for region in levels {
            let pixels = renderer
                .read_upload_slice(key, region.level, region.layer)
                .unwrap();
            let value = (10 + region.offset / stride) as f32 / 255.0;
            assert_eq!(pixels.len(), (region.width * region.height) as usize);
            assert!(
                pixels
                    .iter()
                    .flatten()
                    .all(|pixel| (pixel - value).abs() < 1e-6)
            );
        }
    }

    #[test]
    fn srgb_target_views_keep_storage_on_the_unorm_twin() {
        use crate::draw::{ImageShape, Sampler, TextureSource};

        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R8G8B8A8_SRGB;
        let Some(storage) = renderer.storage_twin(format) else {
            return;
        };
        let target = renderer
            .shaped_target(7, 8, 8, ImageShape::D2 { layers: 2 }, format, 4)
            .unwrap();
        assert!(!target.view_usage.contains(vk::ImageUsageFlags::STORAGE));
        assert!(target.view_usage.contains(vk::ImageUsageFlags::SAMPLED));
        let mip = renderer.level_view(7, 2).unwrap();
        let layer = renderer.attachment_view(7, 2, 1, None).unwrap();
        let writable = renderer
            .storage_image_view(
                StorageImage {
                    target: 7,
                    level: 2,
                    ..Default::default()
                },
                2,
                storage,
            )
            .unwrap();
        assert_ne!(mip, writable);
        assert_ne!(layer, writable);

        renderer.texture_view(&TextureSource::Target(7), 2).unwrap();
        let source = TextureSource::TargetView {
            key: 7,
            base_level: 1,
            level_count: 2,
            base_layer: 1,
            layer_count: 1,
        };
        let sampler = Sampler {
            view_levels: Some((1, 1)),
            ..Default::default()
        };
        let view = renderer
            .texture_view_swizzled(&source, 2, &sampler)
            .unwrap();
        let range = renderer.view_infos[&view].range;
        assert_eq!((range.base_mip_level, range.base_array_layer), (2, 1));
    }

    #[test]
    fn destroying_a_target_drops_only_its_own_views() {
        use crate::draw::{ImageShape, Sampler, TextureSource};

        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R8G8B8A8_UNORM;
        let shape = ImageShape::D2 { layers: 2 };
        let mut images = Vec::new();
        for key in [7, 8] {
            images.push(
                renderer
                    .shaped_target(key, 8, 8, shape, format, 4)
                    .unwrap()
                    .image,
            );
            renderer.level_view(key, 2).unwrap();
            renderer.attachment_view(key, 2, 1, None).unwrap();
            let source = TextureSource::TargetView {
                key,
                base_level: 1,
                level_count: 2,
                base_layer: 1,
                layer_count: 1,
            };
            let sampler = Sampler {
                view_levels: Some((1, 1)),
                ..Default::default()
            };
            renderer
                .texture_view_swizzled(&source, 2, &sampler)
                .unwrap();
        }
        let infos_of = |renderer: &Renderer, image| {
            renderer
                .view_infos
                .values()
                .filter(|info| info.image == image)
                .count()
        };
        let (old, kept) = (images[0], images[1]);
        let kept_infos = infos_of(&renderer, kept);
        let kept_views = renderer.extra_views[&kept].len();
        assert!(kept_infos > 2 && kept_views > 2);
        assert_eq!(renderer.image_views[&kept].len(), kept_infos);

        // A new shape replaces key 7's image, destroyed once its batch ran.
        renderer.shaped_target(7, 16, 16, shape, format, 4).unwrap();
        renderer.flush().unwrap();
        assert_eq!(infos_of(&renderer, old), 0);
        assert!(!renderer.image_views.contains_key(&old));
        assert!(!renderer.extra_views.contains_key(&old));
        assert_eq!(infos_of(&renderer, kept), kept_infos);
        assert_eq!(renderer.extra_views[&kept].len(), kept_views);
        assert_eq!(renderer.image_views[&kept].len(), kept_infos);
    }

    #[test]
    fn repeated_identity_volume_binds_keep_the_uploaded_texels() {
        use crate::draw::{ImageShape, TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R8G8B8A8_UNORM;
        renderer.target(18, 8, 8, format).unwrap();
        let source = TextureSource::Target(18);
        let first = renderer.texture_view(&source, 4).unwrap();
        assert_eq!(renderer.texture_view(&source, 4).unwrap(), first);

        let upload = TextureSource::Upload {
            key: u64::MAX - 8,
            generation: 0,
            width: 8,
            height: 8,
            shape: ImageShape::D3 { depth: 8 },
            format,
            texels: Default::default(),
            levels: [UploadRegion {
                level: 0,
                layer: 0,
                width: 8,
                height: 8,
                depth: 8,
                offset: 0,
            }]
            .into(),
        };
        let TextureSource::Upload { texels, .. } = renderer.with_texels(&upload).unwrap() else {
            unreachable!();
        };
        assert_eq!(&texels[..4], &[0, 0, 0, 255]);
        assert_eq!(&texels[4 * 511..], &[255, 255, 255, 255]);
        assert_eq!(&texels[4 * 163..4 * 164], &[109, 145, 72, 255]);
    }

    #[test]
    fn repeated_volume_array_copies_are_ordered() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R8G8B8A8_UNORM;
        renderer
            .shaped_target(1, 4, 4, ImageShape::D3 { depth: 2 }, format, 1)
            .unwrap();
        renderer.zero_target(1).unwrap();
        renderer.volume_as_layers(1, 2, 4, 4, 2, format).unwrap();
        renderer.volume_as_layers(1, 2, 4, 4, 2, format).unwrap();
        assert_eq!(renderer.read_target_bytes(2, 4).unwrap(), vec![0; 64]);
    }

    #[test]
    fn copies_between_volume_slices_and_array_layers_use_the_requested_planes() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R8G8B8A8_UNORM;
        for (key, shape) in [
            (1, ImageShape::D3 { depth: 4 }),
            (2, ImageShape::D2 { layers: 2 }),
        ] {
            renderer.shaped_target(key, 4, 4, shape, format, 1).unwrap();
            renderer.zero_target(key).unwrap();
        }
        let rectangle = [0, 0, 4, 4];
        let texel = [15, 88, 122, 255];
        let filled_plane = texel.repeat(16);
        renderer
            .write_target_plane_bytes(1, (0, 1), [0, 0, 4, 4], &filled_plane)
            .unwrap();

        for (source, destination) in [
            ((1, 0, 1), (1, 0, 2)),
            ((1, 0, 2), (2, 0, 1)),
            ((2, 0, 1), (1, 0, 0)),
        ] {
            renderer
                .copy_target_level(source, rectangle, destination, rectangle)
                .unwrap();
        }
        for (key, plane) in [(1, 0), (1, 1), (1, 2), (2, 1)] {
            assert_eq!(
                renderer
                    .read_target_plane_bytes(key, 0, plane, 4, [0, 0, 4, 4])
                    .unwrap(),
                filled_plane
            );
        }
        assert_eq!(
            renderer
                .read_target_plane_bytes(2, 0, 0, 4, [0, 0, 4, 4])
                .unwrap(),
            [0; 64]
        );

        renderer
            .copy_target_level((1, 0, 2), rectangle, (1, 0, 3), [0, 0, 2, 2])
            .unwrap();
        let scaled = renderer
            .read_target_plane_bytes(1, 0, 3, 4, [0, 0, 4, 4])
            .unwrap();
        for (index, pixel) in scaled.chunks_exact(4).enumerate() {
            assert_eq!(
                pixel,
                if index / 4 < 2 && index % 4 < 2 {
                    texel
                } else {
                    [0; 4]
                }
            );
        }
    }

    #[test]
    fn a_cached_upload_alias_needs_no_readback_of_the_original() {
        use crate::draw::{ImageShape, TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        for (key, shape, depth, original_type, alias_type) in [
            (20, ImageShape::D2 { layers: 1 }, 1, 2, 0),
            (21, ImageShape::D2 { layers: 1 }, 1, 2, 4),
            (22, ImageShape::D3 { depth: 4 }, 4, 4, 3),
        ] {
            let mut source = TextureSource::Upload {
                key,
                generation: 1,
                width: 4,
                height: 4,
                shape,
                format: vk::Format::R8G8B8A8_UNORM,
                texels: std::sync::Arc::new(vec![0x3a; 64 * depth as usize]),
                levels: [UploadRegion {
                    level: 0,
                    layer: 0,
                    width: 4,
                    height: 4,
                    depth,
                    offset: 0,
                }]
                .into(),
            };
            renderer.texture_view(&source, original_type).unwrap();
            let alias = renderer.texture_view(&source, alias_type).unwrap();
            renderer.flush().unwrap();
            let TextureSource::Upload { texels, .. } = &mut source else {
                unreachable!();
            };
            *texels = Default::default();
            let submissions = renderer.flushes;
            assert_eq!(renderer.texture_view(&source, alias_type).unwrap(), alias);
            assert_eq!(renderer.flushes, submissions);
            if let TextureSource::Upload { generation, .. } = &mut source {
                *generation += 1;
            }
            assert!(renderer.texture_view(&source, alias_type).is_err());
        }
    }

    #[test]
    fn finalized_uploads_discard_all_dimensional_aliases() {
        use crate::draw::{TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        let key = 20;
        for (shape, bindings) in [
            (ImageShape::D2 { layers: 1 }, &[2, 0, 4][..]),
            (ImageShape::D3 { depth: 2 }, &[4, 3][..]),
        ] {
            let depth = shape.depth();
            let source = TextureSource::Upload {
                key,
                generation: 1,
                width: 4,
                height: 4,
                shape,
                format: vk::Format::R8G8B8A8_UNORM,
                texels: std::sync::Arc::new(vec![0x3a; 64 * depth as usize]),
                levels: [UploadRegion {
                    level: 0,
                    layer: 0,
                    width: 4,
                    height: 4,
                    depth,
                    offset: 0,
                }]
                .into(),
            };
            for &binding in bindings {
                renderer.texture_view(&source, binding).unwrap();
            }
            renderer.submit_frame().unwrap();
            assert!(!renderer.recording && renderer.spares.iter().any(|slot| slot.in_flight));
            assert_eq!(renderer.uploads.len(), bindings.len());
            let retired = renderer.slot.retired_uploads.len();
            let [_, (_, upload_bytes), (_, retired_bytes)] = renderer.image_allocation_bytes();
            assert!(upload_bytes > 0);
            renderer.forget_upload(key);
            let [_, (_, remaining), (_, after)] = renderer.image_allocation_bytes();
            assert_eq!(remaining, 0);
            assert_eq!(after - retired_bytes, upload_bytes);
            assert!(renderer.uploads.is_empty());
            assert!(renderer.upload_layouts.is_empty());
            assert_eq!(
                renderer.slot.retired_uploads.len() - retired,
                bindings.len()
            );
            renderer.poll_completed_fences(|_, _| Ok(false)).unwrap();
            assert_eq!(renderer.image_allocation_bytes()[2].1, after);
            let submissions = renderer.flushes;
            renderer.flush().unwrap();
            assert_eq!(renderer.image_allocation_bytes()[2].1, 0);
            assert_eq!(renderer.flushes, submissions);
        }
    }

    #[test]
    fn recycled_texture_handle_reads_its_new_buffer_texels() {
        use crate::draw::TextureSource;

        let Some(mut renderer) = renderer() else {
            return;
        };
        let key = 21;
        for byte in [0x11, 0x77] {
            let source = TextureSource::Upload {
                key,
                generation: 1,
                width: 4,
                height: 1,
                shape: ImageShape::D1 { layers: 1 },
                format: vk::Format::R32_UINT,
                texels: std::sync::Arc::new(vec![byte; 16]),
                levels: Default::default(),
            };
            renderer.texel_buffer_view(&source).unwrap();
            assert_eq!(renderer.texel_buffers[&key].1.read_bytes(16), [byte; 16]);
            renderer.forget_upload(key);
        }
        assert!(renderer.texel_buffers.is_empty());
        assert_eq!(renderer.slot.retired_texel_buffers.len(), 2);
        assert!(!renderer.recording);
        let submissions = renderer.flushes;
        renderer.flush().unwrap();
        assert!(renderer.slot.retired_texel_buffers.is_empty());
        assert_eq!(renderer.flushes, submissions);
    }

    #[test]
    fn buffer_view_uses_the_first_mip_of_the_current_layout() {
        use crate::draw::{TextureSource, UploadRegion};
        let Some(mut renderer) = renderer() else {
            return;
        };
        let bytes = std::sync::Arc::new((0_u8..16).collect::<Vec<_>>());
        for offset in [0, 8, 0] {
            let source = TextureSource::Upload {
                key: 47,
                generation: 1,
                width: 2,
                height: 1,
                shape: ImageShape::D1 { layers: 1 },
                format: vk::Format::R32_SFLOAT,
                texels: bytes.clone(),
                levels: [UploadRegion {
                    level: 0,
                    layer: 0,
                    width: 2,
                    height: 1,
                    depth: 1,
                    offset,
                }]
                .into(),
            };
            renderer.texel_buffer_view(&source).unwrap();
            let offset = offset as usize;
            assert_eq!(
                renderer.texel_buffers[&47].1.read_bytes(8),
                bytes[offset..offset + 8]
            );
        }
        let incomplete = TextureSource::Upload {
            key: 47,
            generation: 2,
            width: 1,
            height: 1,
            shape: ImageShape::D1 { layers: 1 },
            format: vk::Format::R32_SFLOAT,
            texels: std::sync::Arc::new(vec![1, 2]),
            levels: Default::default(),
        };
        assert!(
            renderer
                .texel_buffer_view(&incomplete)
                .unwrap_err()
                .contains("no complete")
        );
    }

    #[test]
    fn color_readback_converts_signed_and_unsigned_channels_to_float() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let key = 7;
        let cases = [
            (
                vk::Format::R16G16_SINT,
                vk::ClearColorValue {
                    int32: [-300, 511, 0, 0],
                },
                [-300., 511., 0., 1.],
            ),
            (
                vk::Format::R8G8B8A8_UINT,
                vk::ClearColorValue {
                    uint32: [128, 1, 255, 37],
                },
                [128., 1., 255., 37.],
            ),
            (
                vk::Format::R8G8B8A8_UNORM,
                vk::ClearColorValue {
                    float32: [1., 0., 0., 1.],
                },
                [1., 0., 0., 1.],
            ),
        ];
        for (format, clear, expected) in cases {
            renderer.target(key, 2, 1, format).unwrap();
            renderer.clear_color(key, None, clear).unwrap();
            assert_eq!(
                renderer.read_target_level(key, 0).unwrap(),
                [expected; 2],
                "{format:?}"
            );
            assert_eq!(
                renderer.read_target_pixel(key, 1, 0).unwrap(),
                Some(expected)
            );
        }
    }

    #[test]
    fn packed_integer_color_formats_use_their_declared_signedness() {
        use crate::shader::SampleType;
        use vk::Format as F;
        assert_eq!(
            sampled_texture_type(F::A2B10G10R10_SINT_PACK32),
            SampleType::Signed
        );
        assert_eq!(
            sampled_texture_type(F::A2B10G10R10_UINT_PACK32),
            SampleType::Unsigned
        );
        assert_eq!(
            sampled_texture_type(F::A2B10G10R10_SNORM_PACK32),
            SampleType::Float
        );
    }

    #[test]
    fn packed_color_transfer_sizes_match_raw_archive_layouts() {
        use vk::Format as F;
        for format in [
            F::A2B10G10R10_UINT_PACK32,
            F::A2B10G10R10_SINT_PACK32,
            F::A2B10G10R10_SNORM_PACK32,
            F::E5B9G9R9_UFLOAT_PACK32,
            F::B8G8R8A8_SRGB,
        ] {
            assert_eq!(format_bytes(format), 4);
            assert_eq!(uint_alias(format), Some(F::R32_UINT));
        }
        assert_eq!(format_bytes(F::R32G32B32_SFLOAT), 12);
        assert_eq!(uint_alias(F::R32G32B32_SFLOAT), None);
        let Some(mut renderer) = renderer() else {
            return;
        };
        let key = 11;
        for format in [F::B8G8R8A8_SRGB, F::A2B10G10R10_UINT_PACK32] {
            renderer.target(key, 2, 2, format).unwrap();
            let bytes = [
                0xef, 0xcd, 0xab, 0x89, 0x11, 0x22, 0x33, 0x44, 0x71, 0x62, 0x53, 0x44, 0, 0, 0, 0,
            ];
            renderer.restore_target_archive(key, &bytes).unwrap();
            let token = renderer.queue_target_archive_read(key).unwrap();
            renderer.flush().unwrap();
            assert_eq!(renderer.take_reads(&[token])[&token], bytes);
        }
    }

    #[test]
    fn overlay_is_separate_from_the_displayed_frame() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_SRGB] {
            renderer.target(5, 2, 1, format).unwrap();
            let game = [103, 24, 3, 255, 4, 56, 215, 255];
            renderer.restore_target_archive(5, &game).unwrap();
            assert!(renderer.stage_overlay(5, 1, 1, &[]).is_err());
            let ui = [60, 80, 100, 255];
            let key = renderer.stage_overlay(5, 1, 1, &ui).unwrap();
            assert_eq!(
                is_srgb(renderer.existing_target(key).unwrap().format),
                is_srgb(format)
            );
            assert_eq!(renderer.read_target_bytes(key, 4).unwrap(), ui);
            renderer.discard_target(key);
            assert_eq!(renderer.read_target_bytes(5, 4).unwrap(), game);
        }
    }

    #[test]
    fn thumbnail_reads_scale_frames_without_waiting() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let key = 12;
        renderer
            .target(key, 4, 2, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        // Left half red, right half blue: each thumbnail texel averages one half.
        let red = [255, 0, 0, 255];
        let blue = [0, 0, 255, 255];
        let row = [red, red, blue, blue].concat();
        renderer
            .restore_target_archive(key, &[row.clone(), row].concat())
            .unwrap();
        let token = renderer.queue_thumbnail_read(key, 2, 1).unwrap();
        // Submitted without waiting; the read arrives once the GPU finished.
        renderer.submit_frame().unwrap();
        let mut reads = renderer.take_reads(&[token]);
        for _ in 0..1000 {
            if !reads.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
            renderer.poll_completed().unwrap();
            reads = renderer.take_reads(&[token]);
        }
        assert_eq!(reads[&token], [red, blue].concat());
        assert!(renderer.queue_thumbnail_read(99, 2, 1).is_err());
    }

    #[test]
    fn float_texel_buffer_shaders_report_unsupported_integer_views() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        for format in [vk::Format::R16_SINT, vk::Format::A2B10G10R10_UINT_PACK32] {
            let source = crate::draw::TextureSource::Upload {
                key: 17,
                generation: 1,
                width: 1,
                height: 1,
                shape: ImageShape::D1 { layers: 1 },
                format,
                texels: std::sync::Arc::new(vec![0; format_bytes(format) as usize]),
                levels: Default::default(),
            };
            assert!(
                renderer
                    .texel_buffer_view(&source)
                    .unwrap_err()
                    .contains("integer-typed")
            );
            assert!(!renderer.texel_buffers.contains_key(&17));
        }
    }

    #[test]
    fn the_archive_worker_runs_setup_once_on_its_own_thread() {
        let Some(renderer) = renderer() else { return };
        let (sender, observed) = std::sync::mpsc::channel();
        for i in 0..2 {
            let sender = sender.clone();
            renderer.start_archive_worker(move || {
                sender.send((i, std::thread::current().id())).unwrap();
            });
        }
        drop(sender);
        let (which, id) = observed
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        assert_eq!(which, 0);
        assert_ne!(id, std::thread::current().id());
        drop(renderer);
        assert!(observed.recv().is_err());
    }

    #[test]
    fn cancelling_a_submitted_archive_preserves_other_reads() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let key = 7;
        renderer
            .target(key, 512, 512, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        renderer.defined(key);
        renderer
            .clear_color(
                key,
                None,
                vk::ClearColorValue {
                    float32: [1.0, 0.0, 0.0, 1.0],
                },
            )
            .unwrap();
        renderer.flush().unwrap();
        let other = renderer.queue_target_archive_read(key).unwrap();
        assert_eq!(
            renderer.queue_target_archive(key).unwrap(),
            ArchiveRequest::Queued
        );
        renderer.flush_async().unwrap();
        renderer.discard_target(key);
        assert!(renderer.reads_pending());
        renderer.flush().unwrap();
        renderer.finish_target_archives().unwrap();
        assert_eq!(renderer.pending_archive_bytes, 0);
        assert_eq!(
            renderer.counted("stat: cancelled archive host copy bytes avoided"),
            512 * 512 * 4
        );
        assert_eq!(
            renderer.take_reads(&[other])[&other],
            [255, 0, 0, 255].repeat(512 * 512)
        );
        assert!(renderer.completed_reads.is_empty());
    }

    #[test]
    fn reusing_a_target_cancels_its_pending_archive() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let key = 7;
        renderer
            .target(key, 512, 512, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        let clear = |renderer: &mut Renderer, red| {
            renderer.defined(key);
            renderer
                .clear_color(
                    key,
                    None,
                    vk::ClearColorValue {
                        float32: [red, 0.0, 0.0, 1.0],
                    },
                )
                .unwrap();
        };
        clear(&mut renderer, 0.0);
        renderer.flush().unwrap();
        assert_eq!(
            renderer.queue_target_archive(key).unwrap(),
            ArchiveRequest::Queued
        );
        let token = renderer.pending_archives[&key].read.unwrap();
        clear(&mut renderer, 1.0);
        assert_eq!(renderer.pending_archive_bytes, 512 * 512 * 4);
        renderer.flush().unwrap();
        assert_eq!(renderer.completed_reads, [(token, Vec::new())]);
        renderer.finish_target_archives().unwrap();
        assert!(renderer.archived_targets.is_empty());
        assert_eq!(
            renderer.counted("stat: cancelled archive host copy bytes avoided"),
            512 * 512 * 4
        );
        let stats = renderer.take_stats();
        assert_eq!(stats["stat: target archive readback bytes"], 512 * 512 * 4);
        assert_eq!(stats["stat: ring readback bytes"], 512 * 512 * 4);
        assert!(!stats.contains_key("stat: inactive target image bytes archived"));
        assert_eq!(renderer.pending_archive_bytes, 0);
        assert_eq!(
            renderer.read_target_bytes(key, 4).unwrap(),
            [255, 0, 0, 255].repeat(512 * 512)
        );

        assert_eq!(
            renderer.queue_target_archive(key).unwrap(),
            ArchiveRequest::Queued
        );
        renderer.flush().unwrap();
        renderer.finish_target_archives().unwrap();
        if let Some(worker) = renderer.archive_compressor.get().and_then(Option::as_ref) {
            let (result, compressed) = worker
                .results
                .recv_timeout(std::time::Duration::from_secs(5))
                .unwrap();
            assert_eq!(result, key);
            clear(&mut renderer, 0.0);
            renderer.finish_target_archive(result, compressed);
            assert!(renderer.archived_targets.is_empty());
            assert_eq!(renderer.pending_archive_bytes, 0);
            assert_eq!(
                renderer.read_target_bytes(key, 4).unwrap(),
                [0, 0, 0, 255].repeat(512 * 512)
            );
        }
    }

    #[test]
    fn sparse_render_pass_keeps_locations_and_rejects_missing_mips() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R8G8B8A8_UNORM;
        renderer.target(1, 8, 4, format).unwrap();
        renderer.target(2, 4, 4, format).unwrap();
        let colors = [1, 0, 2];
        let area = [0, 0, 4, 4];
        renderer
            .begin_rendering(&colors, &[], &[], &[], None, area)
            .unwrap();
        let pass = renderer.slot.open_pass.as_ref().unwrap();
        assert!(!pass.views.spilled() && !pass.colors.spilled());
        assert_eq!(pass.views[1], vk::ImageView::null());
        assert_eq!(pass.views[2], renderer.targets[&2].view);
        assert_eq!(pass.area, area);
        let error = renderer
            .begin_rendering(&colors, &[1], &[], &[], None, area)
            .unwrap_err();
        assert!(error.contains("mip level 1 out of bounds (levels=1, extent=8x4"));
        renderer
            .begin_rendering(&colors, &[], &[], &[], None, area)
            .unwrap();
        assert_eq!(renderer.counted("stat: render passes begun"), 1);
        renderer.flush().unwrap();
    }

    #[test]
    fn open_pass_tracks_the_image_under_each_target_key() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R8G8B8A8_UNORM;
        renderer.target(1, 4, 4, format).unwrap();
        renderer
            .begin_rendering(&[1], &[], &[], &[], None, [0, 0, 2, 2])
            .unwrap();
        renderer.target(3, 4, 4, format).unwrap();
        renderer
            .begin_rendering(&[1], &[0], &[0], &[Some(format)], None, [2, 2, 2, 2])
            .unwrap();
        assert_eq!(renderer.counted("stat: render passes begun"), 1);

        renderer.move_target(1, 2).unwrap();
        assert_eq!(renderer.target_keys_in_order(), [2, 3]);
        renderer.target(1, 4, 4, format).unwrap();
        renderer.target(STAGING_KEYS + 1, 4, 4, format).unwrap();
        assert_eq!(renderer.target_keys_in_order(), [1, 2, 3]);
        renderer
            .begin_rendering(&[1], &[0], &[0], &[Some(format)], None, [2, 2, 2, 2])
            .unwrap();
        renderer.flush().unwrap();
        assert_eq!(renderer.counted("stat: render passes begun"), 2);
        renderer.move_target(2, 3).unwrap();
        assert_eq!(renderer.target_keys_in_order(), [1, 3]);
        renderer.move_target(3, STAGING_KEYS + 1).unwrap();
        assert_eq!(renderer.target_keys_in_order(), [1]);
        renderer.move_target(STAGING_KEYS + 1, 4).unwrap();
        assert_eq!(renderer.target_keys_in_order(), [1, 4]);
    }

    #[test]
    fn moving_a_target_keeps_its_guest_initialization_state() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R32_SFLOAT;
        renderer.target(1, 1, 1, format).unwrap();
        renderer.target(2, 1, 1, format).unwrap();
        renderer.defined(2);
        renderer.move_target(1, 2).unwrap();
        assert_eq!(renderer.take_fresh_targets(), [2]);

        renderer.target(3, 1, 1, format).unwrap();
        renderer.move_target(2, 3).unwrap();
        assert!(renderer.take_fresh_targets().is_empty());
    }

    #[test]
    fn resizing_a_target_keeps_all_overlapping_mip_levels() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R8G8B8A8_UNORM;
        let red = [1.0, 0.0, 0.0, 1.0];
        let green = [0.0, 1.0, 0.0, 1.0];
        renderer.target_with_levels(1, 16, 8, format, 2).unwrap();
        renderer
            .clear_color_level(1, 0, 0, None, vk::ClearColorValue { float32: red })
            .unwrap();
        renderer
            .clear_color_level(1, 1, 0, None, vk::ClearColorValue { float32: green })
            .unwrap();

        renderer.target_with_levels(1, 16, 16, format, 3).unwrap();
        let base = renderer.read_target_level(1, 0).unwrap();
        assert_eq!(&base[..16 * 8], &[red; 16 * 8]);
        let mip = renderer.read_target_level(1, 1).unwrap();
        assert_eq!(&mip[..8 * 4], &[green; 8 * 4]);
        assert_eq!(
            renderer.read_target_level(1, 2).unwrap(),
            vec![[0.0; 4]; 16]
        );

        renderer.target_with_levels(1, 16, 4, format, 2).unwrap();
        assert_eq!(renderer.read_target_level(1, 0).unwrap(), vec![red; 16 * 4]);
        assert_eq!(
            renderer.read_target_level(1, 1).unwrap(),
            vec![green; 8 * 2]
        );
    }

    #[test]
    fn failed_replacement_keeps_the_previous_upload_available_for_sampling() {
        use crate::draw::{TextureSource, UploadRegion};

        let Some(mut renderer) = renderer() else {
            return;
        };
        let make = |width: u32, red: u8| TextureSource::Upload {
            key: 71,
            generation: u64::from(red),
            width,
            height: 1,
            shape: ImageShape::D2 { layers: 1 },
            format: vk::Format::R8G8B8A8_UNORM,
            texels: std::sync::Arc::new([red, 0, 0, 255].repeat(width as usize)),
            levels: [UploadRegion {
                level: 0,
                layer: 0,
                width,
                height: 1,
                depth: 1,
                offset: 0,
            }]
            .into(),
        };
        let original = make(1, 255);
        let replacement = make(2, 0);
        renderer.upload(&original).unwrap();
        renderer.submit_frame().unwrap();
        let memories = renderer.memory_types.memory_type_count;
        renderer.memory_types.memory_type_count = 0;
        let failure = renderer.upload(&replacement);
        renderer.memory_types.memory_type_count = memories;
        assert_eq!(failure.unwrap_err(), "no memory type with DEVICE_LOCAL");
        assert!(renderer.has_upload_source(&original));
        assert_eq!(
            renderer.read_upload_level(71, 0).unwrap(),
            [[1.0, 0.0, 0.0, 1.0]]
        );
        renderer.upload(&replacement).unwrap();
        assert_eq!(
            renderer.read_upload_level(71, 0).unwrap(),
            [[0.0, 0.0, 0.0, 1.0]; 2]
        );
    }

    #[test]
    fn target_allocation_failure_can_be_retried() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let memories = renderer.memory_types.memory_type_count;
        renderer.memory_types.memory_type_count = 0;
        let format = vk::Format::R8G8B8A8_UNORM;
        let key = 1;
        let error = renderer.target(key, 2, 2, format).err();
        renderer.memory_types.memory_type_count = memories;
        assert_eq!(error.as_deref(), Some("no memory type with DEVICE_LOCAL"));
        assert!(renderer.existing_target(key).is_none());

        renderer.target(key, 2, 2, format).unwrap();
        let color = [1.0, 0.0, 1.0, 1.0];
        renderer
            .clear_color(key, None, vk::ClearColorValue { float32: color })
            .unwrap();
        assert_eq!(renderer.read_target(key).unwrap(), vec![color; 4]);
    }

    #[test]
    fn whole_and_partial_clears_read_back() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer
            .target(1, 8, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        renderer
            .clear_color(
                1,
                None,
                vk::ClearColorValue {
                    float32: [1.0, 0.0, 0.0, 1.0],
                },
            )
            .unwrap();
        renderer
            .clear_color(
                1,
                Some([4, 0, 4, 4]),
                vk::ClearColorValue {
                    float32: [0.0, 0.0, 1.0, 1.0],
                },
            )
            .unwrap();
        let texels = renderer.read_target(1).unwrap();
        assert_eq!(texels.len(), 32);
        assert_eq!(texels[0], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(texels[7], [0.0, 0.0, 1.0, 1.0]);
        assert_eq!(texels[3 * 8 + 3], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn reopening_the_same_attachment_orders_the_previous_pass() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        renderer
            .target(1, 8, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        let red = [1.0, 0.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 1.0];
        renderer
            .clear_color(1, Some([0, 0, 4, 4]), vk::ClearColorValue { float32: red })
            .unwrap();
        renderer.end_pass();
        let before = renderer.hazard_barriers;
        renderer
            .clear_color(1, Some([4, 0, 4, 4]), vk::ClearColorValue { float32: blue })
            .unwrap();
        let ordered = renderer.hazard_barriers > before;
        let texels = renderer.read_target(1).unwrap();
        assert_eq!(texels[0..8], [red, red, red, red, blue, blue, blue, blue]);
        assert!(
            ordered,
            "a new rendering pass must wait for the prior store"
        );
    }

    #[test]
    fn failed_archive_decode_keeps_the_ring_and_allows_retry() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let cached = renderer.slot.ring.host_cached;
        let raw = [12, 23, 34, 255].repeat(16 * 16);
        let encode = |bytes: &[u8]| {
            std::sync::Arc::new(zstd::bulk::compress(bytes, 1).unwrap().into_boxed_slice())
        };
        for (key, direct) in [(7, cached), (8, false)] {
            renderer.slot.ring.host_cached = direct;
            let info = TargetInfo {
                width: 16,
                height: 16,
                format: vk::Format::R8G8B8A8_UNORM,
                shape: ImageShape::D2 { layers: 1 },
                levels: 1,
                scale: Scale::ONE,
                initialized: true,
            };
            let good = encode(&raw);
            renderer.guest_target_keys.push(key);
            renderer.archived_targets.insert(
                key,
                ArchivedTarget {
                    info,
                    compressed: encode(&raw[..raw.len() - 4]),
                    hash: key,
                    decoded_bytes: raw.len(),
                },
            );
            // A failed fill must release alignment padding as well as data.
            renderer.ring_upload(&[1, 2, 3], 1).unwrap();
            let cursor = renderer.slot.ring_used;
            let uploads = renderer.staged_uploads;
            for truncated in [false, true] {
                if truncated {
                    renderer.archived_targets.get_mut(&key).unwrap().compressed =
                        std::sync::Arc::new(good[..good.len() - 1].into());
                }
                assert!(renderer.restore_archived_target(key).is_err());
                assert!(renderer.archived_targets.contains_key(&key));
                assert!(renderer.existing_target(key).is_none());
                assert_eq!(renderer.slot.ring_used, cursor);
                assert_eq!(renderer.staged_uploads, uploads);
            }
            renderer.archived_targets.get_mut(&key).unwrap().compressed = good;
            let old = renderer.counted("stat: target archive bytes decoded in ring");
            renderer.restore_archived_target(key).unwrap();
            assert!(!renderer.archived_targets.contains_key(&key));
            assert_eq!(
                renderer.counted("stat: target archive bytes decoded in ring") - old,
                if direct { raw.len() as u64 } else { 0 }
            );
            assert_eq!(renderer.read_target_bytes(key, 4).unwrap(), raw);
        }
    }

    #[test]
    #[ignore = "manual target archive restore benchmark"]
    fn archive_restore_cost() {
        let mut renderer = renderer().expect("benchmark needs Vulkan");
        eprintln!(
            "archive upload ring cached: {}",
            renderer.slot.ring.host_cached
        );
        let key = 7;
        for (width, height) in [(512, 512), (1280, 720), (1920, 1080)] {
            let info = TargetInfo {
                width,
                height,
                format: vk::Format::R8G8B8A8_UNORM,
                shape: ImageShape::D2 { layers: 1 },
                levels: 1,
                scale: Scale::ONE,
                initialized: true,
            };
            let row: Vec<_> = (0..width)
                .flat_map(|x| x.wrapping_mul(0x9e3779b9).to_le_bytes())
                .collect();
            let raw = row.repeat(height as usize);
            let compressed =
                std::sync::Arc::new(zstd::bulk::compress(&raw, 1).unwrap().into_boxed_slice());
            for pass in 0..13 {
                renderer.guest_target_keys.push(key);
                renderer.archived_targets.insert(
                    key,
                    ArchivedTarget {
                        info,
                        compressed: compressed.clone(),
                        hash: 0,
                        decoded_bytes: raw.len(),
                    },
                );
                let start = std::time::Instant::now();
                renderer.restore_archived_target(key).unwrap();
                let elapsed = start.elapsed();
                if pass > 1 {
                    eprintln!("restore {} {}", raw.len(), elapsed.as_nanos());
                }
                assert_eq!(renderer.read_target_bytes(key, 4).unwrap(), raw);
                renderer.discard_target(key);
                renderer.flush().unwrap();
            }
        }
    }

    #[test]
    fn retiring_an_image_keeps_its_scaled_texels_and_logical_target_key() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let format = vk::Format::R16G16B16A16_SFLOAT;
        renderer.set_resolution_scale(Scale::new(3, 2).unwrap());
        let (width, height) = renderer.target(7, 512, 256, format).unwrap().extent(0);
        assert_eq!((width, height), (768, 384));
        let color = [0.5, 4.0, 0.25, 1.0];
        renderer.target(9, 512, 256, format).unwrap();
        for key in [7, 9] {
            renderer
                .clear_color(key, None, vk::ClearColorValue { float32: color })
                .unwrap();
            assert_eq!(
                renderer.queue_target_archive(key).unwrap(),
                ArchiveRequest::Queued
            );
        }
        renderer.flush().unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while renderer.archived_targets.len() < 2 {
            assert!(std::time::Instant::now() < deadline);
            renderer.finish_target_archives().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let archive = &renderer.archived_targets[&7];
        assert_eq!(archive.decoded_bytes, (width * height * 8) as usize);
        assert!(archive.compressed.len() < archive.decoded_bytes);
        assert!(std::sync::Arc::ptr_eq(
            &archive.compressed,
            &renderer.archived_targets[&9].compressed
        ));
        let compressed_size = archive.compressed.len();
        let occupancy = |renderer: &Renderer| {
            let sizes: FastMap<_, _> = renderer.cache_sizes().into_iter().collect();
            (
                sizes["retained archive targets"],
                sizes["unique retained archive bytes"],
            )
        };
        assert_eq!(occupancy(&renderer), (2, compressed_size));
        renderer.move_target(7, 8).unwrap();
        assert_eq!(occupancy(&renderer), (1, compressed_size));
        assert_eq!(renderer.archived_bytes.len(), 1);
        renderer.move_target(8, 9).unwrap();
        assert_eq!(occupancy(&renderer), (0, 0));
        assert!(renderer.archived_bytes.is_empty());
        assert_eq!(renderer.target_keys_in_order(), [9]);
        assert_eq!(
            renderer.existing_target(9).unwrap().extent(0),
            (width, height)
        );
        let texels = renderer.read_target_scaled(9).unwrap().0;
        assert!(texels.iter().all(|texel| *texel == color));
    }

    #[test]
    fn marker_includes_pending_counter_reports() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let (buffer, _) = renderer.resident_buffer(1, 16).unwrap();
        renderer.fill_resident(1, 0, 16, 0).unwrap();
        renderer.samples_reset().unwrap();
        renderer.samples_report(buffer, 0, 0x1234).unwrap();
        let reports_pending =
            |renderer: &Renderer| renderer.occlusion.as_ref().unwrap().pending_at(buffer, 0);
        assert!(reports_pending(&renderer));
        let marker = renderer.mark().unwrap().unwrap();
        assert!(!reports_pending(&renderer));
        let token = renderer.read_resident(1, 0, 16).unwrap();
        renderer.flush().unwrap();
        assert!(renderer.marker_done(marker));
        assert_eq!(
            renderer.take_reads(&[token])[&token],
            [0_u64, 0x1234].map(u64::to_le_bytes).concat()
        );
    }

    #[test]
    fn overlapping_counter_reports_follow_command_order() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let (buffer, _) = renderer.resident_buffer(1, 24).unwrap();
        renderer.samples_reset().unwrap();
        renderer.samples_report(buffer, 0, 0x1234).unwrap();
        renderer.samples_report(buffer, 8, 0x2345).unwrap();
        renderer.samples_report(buffer, 8, 0x3456).unwrap();
        renderer.mark().unwrap();
        let token = renderer.read_resident(1, 0, 24).unwrap();
        renderer.flush().unwrap();
        assert_eq!(
            renderer.take_reads(&[token])[&token],
            [0_u64, 0, 0x3456].map(u64::to_le_bytes).concat()
        );
    }

    #[test]
    fn color_and_depth_clears_follow_a_gpu_condition() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.supports_conditions() {
            return;
        }
        let (predicate, _) = renderer.resident_buffer(1, 16).unwrap();
        renderer.fill_resident(1, 0, 16, 0).unwrap();
        renderer
            .target(2, 8, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        renderer.target(3, 8, 4, vk::Format::D32_SFLOAT).unwrap();
        let red = [1.0, 0.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 1.0];
        renderer
            .clear_color(2, None, vk::ClearColorValue { float32: red })
            .unwrap();
        renderer
            .clear_depth_stencil(3, 0, None, Some(0.25), None)
            .unwrap();

        renderer.set_condition(Some((predicate, 0, false)));
        renderer
            .clear_color(2, None, vk::ClearColorValue { float32: blue })
            .unwrap();
        renderer
            .clear_depth_stencil(3, 0, None, Some(0.75), None)
            .unwrap();
        assert_eq!(renderer.read_target(2).unwrap(), vec![red; 32]);
        let depth = renderer.read_target_bytes(3, 4).unwrap();
        assert_eq!(depth, 0.25_f32.to_le_bytes().repeat(32));

        renderer.set_condition(Some((predicate, 0, true)));
        renderer
            .clear_color(2, Some([4, 0, 4, 4]), vk::ClearColorValue { float32: blue })
            .unwrap();
        renderer
            .clear_depth_stencil(3, 0, Some([4, 0, 4, 4]), Some(0.75), None)
            .unwrap();
        let colors = renderer.read_target(2).unwrap();
        let depth = renderer.read_target_bytes(3, 4).unwrap();
        for row in colors.chunks_exact(8) {
            assert_eq!(row, [red, red, red, red, blue, blue, blue, blue]);
        }
        for row in depth.chunks_exact(32) {
            assert_eq!(&row[..16], 0.25_f32.to_le_bytes().repeat(4));
            assert_eq!(&row[16..], 0.75_f32.to_le_bytes().repeat(4));
        }
    }

    #[test]
    fn masked_color_clears_preserve_channels_and_use_the_view_format() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.supports_conditions() {
            return;
        }
        let (predicate, _) = renderer.resident_buffer(1, 32).unwrap();
        renderer.fill_resident(1, 0, 32, 0).unwrap();
        renderer
            .target(2, 4, 2, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        let initial = vk::ClearColorValue {
            float32: [0.0, 1.0, 1.0, 1.0],
        };
        let color = vk::ClearColorValue {
            float32: [0.25, 0.0, 0.0, 0.5],
        };
        let srgb = Some(vk::Format::R8G8B8A8_SRGB);
        let mask = vk::ColorComponentFlags::R | vk::ColorComponentFlags::A;
        renderer.clear_color(2, None, initial).unwrap();
        renderer.samples_reset().unwrap();
        renderer.set_condition(Some((predicate, 0, false)));
        renderer
            .clear_color_view((2, 0, 0), srgb, None, color, mask)
            .unwrap();
        renderer.set_condition(Some((predicate, 0, true)));
        renderer
            .clear_color_view((2, 0, 0), srgb, Some([2, 0, 2, 2]), color, mask)
            .unwrap();
        renderer.set_condition(None);
        renderer
            .clear_color_view(
                (2, 0, 0),
                srgb,
                None,
                color,
                vk::ColorComponentFlags::empty(),
            )
            .unwrap();
        renderer.samples_report(predicate, 16, 0x1234).unwrap();
        let token = renderer.read_resident(1, 16, 16).unwrap();
        let bytes = renderer.read_target_bytes(2, 4).unwrap();
        for row in bytes.chunks_exact(16) {
            assert_eq!(&row[..8], &[0, 255, 255, 255].repeat(2));
            for pixel in row[8..].chunks_exact(4) {
                assert!(pixel[0].abs_diff(137) <= 1, "{pixel:?}");
                assert_eq!(&pixel[1..3], &[255, 255]);
                assert!(pixel[3].abs_diff(128) <= 1, "{pixel:?}");
            }
        }
        assert_eq!(
            renderer.take_reads(&[token])[&token],
            [0_u64, 0x1234].map(u64::to_le_bytes).concat()
        );

        renderer
            .clear_color_view((2, 0, 0), srgb, None, color, vk::ColorComponentFlags::RGBA)
            .unwrap();
        for pixel in renderer.read_target_bytes(2, 4).unwrap().chunks_exact(4) {
            assert!(pixel[0].abs_diff(137) <= 1, "{pixel:?}");
            assert_eq!(&pixel[1..3], &[0, 0]);
            assert!(pixel[3].abs_diff(128) <= 1, "{pixel:?}");
        }
    }

    #[test]
    fn masked_integer_color_clears_keep_exact_words() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        let initial = [0x8123_4567_u32, 45, 0x0100_0001, 111];
        let update = [0xFEDC_BA98_u32, 1, 2, 0x8ABD_EFFF];
        let mask = vk::ColorComponentFlags::R | vk::ColorComponentFlags::A;
        for (key, format) in [vk::Format::R32G32B32A32_UINT, vk::Format::R32G32B32A32_SINT]
            .into_iter()
            .enumerate()
        {
            let key = key as u64 + 1;
            renderer.target(key, 2, 2, format).unwrap();
            renderer
                .clear_color(key, None, vk::ClearColorValue { uint32: initial })
                .unwrap();
            renderer
                .clear_color_view(
                    (key, 0, 0),
                    None,
                    None,
                    vk::ClearColorValue { uint32: update },
                    mask,
                )
                .unwrap();
            let texel = [update[0], initial[1], initial[2], update[3]]
                .map(u32::to_le_bytes)
                .concat();
            assert_eq!(
                renderer.read_target_bytes(key, 16).unwrap(),
                texel.repeat(4)
            );
        }
    }

    #[test]
    fn masked_stencil_clears_follow_conditions_without_counting_samples() {
        let Some(mut renderer) = renderer() else {
            return;
        };
        if !renderer.supports_conditions() {
            return;
        }
        let (buffer, _) = renderer.resident_buffer(1, 32).unwrap();
        renderer.fill_resident(1, 0, 32, 0).unwrap();
        renderer
            .target(2, 4, 2, vk::Format::D32_SFLOAT_S8_UINT)
            .unwrap();
        renderer
            .clear_depth_stencil(2, 0, None, Some(0.25), Some(0x49))
            .unwrap();
        renderer.samples_reset().unwrap();
        renderer.set_condition(Some((buffer, 0, false)));
        renderer
            .clear_stencil_masked(2, 0, None, 0x88, 0xff)
            .unwrap();
        renderer.set_condition(Some((buffer, 0, true)));
        renderer
            .clear_stencil_masked(2, 0, Some([2, 0, 2, 2]), 0x36, 0x0f)
            .unwrap();
        renderer.set_condition(None);
        renderer.samples_report(buffer, 16, 0x1234).unwrap();
        let token = renderer.read_resident(1, 16, 16).unwrap();
        let pixels = renderer
            .read_target_depth_stencil_plane_bytes(2, 0, 0, [0, 0, 4, 2])
            .unwrap();
        assert_eq!(&pixels[..32], 0.25_f32.to_le_bytes().repeat(8));
        assert_eq!(&pixels[32..], [0x49, 0x49, 0x46, 0x46].repeat(2));
        assert_eq!(
            renderer.take_reads(&[token])[&token],
            [0_u64, 0x1234].map(u64::to_le_bytes).concat()
        );

        renderer.set_resolution_scale(Scale::new(1, 2).unwrap());
        renderer
            .target(3, 1, 1, vk::Format::D32_SFLOAT_S8_UINT)
            .unwrap();
        renderer
            .clear_depth_stencil(3, 0, None, Some(0.5), Some(0x84))
            .unwrap();
        renderer
            .clear_stencil_masked(3, 0, None, 0x21, 0x0f)
            .unwrap();
        let pixel = renderer
            .read_target_depth_stencil_plane_bytes(3, 0, 0, [0, 0, 1, 1])
            .unwrap();
        assert_eq!(pixel, [0.5_f32.to_le_bytes().as_slice(), &[0x81]].concat());
    }
}

/// The view type an image of `shape` is created with.
fn own_view_type(shape: crate::draw::ImageShape) -> vk::ImageViewType {
    use crate::draw::ImageShape;
    match shape {
        ImageShape::D1 { layers } if layers > 1 => vk::ImageViewType::TYPE_1D_ARRAY,
        ImageShape::D1 { .. } => vk::ImageViewType::TYPE_1D,
        ImageShape::D2 { layers } if layers > 1 => vk::ImageViewType::TYPE_2D_ARRAY,
        ImageShape::D2 { .. } => vk::ImageViewType::TYPE_2D,
        ImageShape::D3 { .. } => vk::ImageViewType::TYPE_3D,
        ImageShape::Cube { layers } if layers > 6 => vk::ImageViewType::CUBE_ARRAY,
        ImageShape::Cube { .. } => vk::ImageViewType::CUBE,
    }
}

/// The parameters a view was created with.
#[derive(Clone, Copy, Debug)]
struct ViewInfo {
    image: vk::Image,
    view_type: vk::ImageViewType,
    format: vk::Format,
    range: vk::ImageSubresourceRange,
}

impl ViewInfo {
    fn of(info: &vk::ImageViewCreateInfo) -> Self {
        Self {
            image: info.image,
            view_type: info.view_type,
            format: info.format,
            range: info.subresource_range,
        }
    }
}

/// Select a built-in border colour from the guest's four raw component words.
fn border_color(rgba: [u32; 4], integer: bool) -> vk::BorderColor {
    use vk::BorderColor as Color;
    let [transparent_black, opaque_black, opaque_white] = if integer {
        // Signed and unsigned integer textures both use the integer bit
        // pattern for one. Interpreting these words as floats would turn an
        // opaque border into a transparent one.
        match rgba {
            [0, 0, 0, 1] => return Color::INT_OPAQUE_BLACK,
            [1, 1, 1, 1] => return Color::INT_OPAQUE_WHITE,
            _ => {}
        }
        [
            Color::INT_TRANSPARENT_BLACK,
            Color::INT_OPAQUE_BLACK,
            Color::INT_OPAQUE_WHITE,
        ]
    } else {
        [
            Color::FLOAT_TRANSPARENT_BLACK,
            Color::FLOAT_OPAQUE_BLACK,
            Color::FLOAT_OPAQUE_WHITE,
        ]
    };
    // Preserve the existing approximation for other colors until samplers
    // can supply a custom border to every view they are paired with.
    let [r, g, b, a] = rgba.map(f32::from_bits);
    if a < 0.5 {
        transparent_black
    } else if (r + g + b) / 3.0 < 0.5 {
        opaque_black
    } else {
        opaque_white
    }
}

/// The sRGB or UNORM counterpart of `format` (the pairs NVN texture views
/// reinterpret between), if it has one.
/// The bytes of one 4x4 block of a BC (block-compressed) format.
pub fn bc_block_bytes(format: vk::Format) -> Option<u32> {
    use vk::Format as F;
    match format {
        F::BC1_RGB_UNORM_BLOCK
        | F::BC1_RGB_SRGB_BLOCK
        | F::BC1_RGBA_UNORM_BLOCK
        | F::BC1_RGBA_SRGB_BLOCK
        | F::BC4_UNORM_BLOCK
        | F::BC4_SNORM_BLOCK => Some(8),
        F::BC2_UNORM_BLOCK
        | F::BC2_SRGB_BLOCK
        | F::BC3_UNORM_BLOCK
        | F::BC3_SRGB_BLOCK
        | F::BC5_UNORM_BLOCK
        | F::BC5_SNORM_BLOCK
        | F::BC6H_UFLOAT_BLOCK
        | F::BC6H_SFLOAT_BLOCK
        | F::BC7_UNORM_BLOCK
        | F::BC7_SRGB_BLOCK => Some(16),
        _ => None,
    }
}

/// UNORM formats and their sRGB-encoded twins.
const SRGB_PAIRS: [(vk::Format, vk::Format); 6] = [
    (vk::Format::R8G8B8A8_UNORM, vk::Format::R8G8B8A8_SRGB),
    (vk::Format::B8G8R8A8_UNORM, vk::Format::B8G8R8A8_SRGB),
    (
        vk::Format::BC1_RGBA_UNORM_BLOCK,
        vk::Format::BC1_RGBA_SRGB_BLOCK,
    ),
    (vk::Format::BC2_UNORM_BLOCK, vk::Format::BC2_SRGB_BLOCK),
    (vk::Format::BC3_UNORM_BLOCK, vk::Format::BC3_SRGB_BLOCK),
    (vk::Format::BC7_UNORM_BLOCK, vk::Format::BC7_SRGB_BLOCK),
];

/// Whether `format` is one of the sRGB-encoded twins.
fn is_srgb(format: vk::Format) -> bool {
    astc_ldr_format_index(format).is_some_and(|index| index % 2 == 1)
        || SRGB_PAIRS.iter().any(|&(_, srgb)| srgb == format)
}

pub fn srgb_twin(format: vk::Format) -> Option<vk::Format> {
    if let Some(twin) = astc_srgb_twin(format) {
        return Some(twin);
    }
    SRGB_PAIRS.iter().find_map(|&(unorm, srgb)| {
        if format == unorm {
            Some(srgb)
        } else if format == srgb {
            Some(unorm)
        } else {
            None
        }
    })
}

fn attachment_format(format: vk::Format, view: Option<vk::Format>) -> vk::Format {
    view.filter(|&view| srgb_twin(format) == Some(view))
        .unwrap_or(format)
}

fn astc_srgb_twin(format: vk::Format) -> Option<vk::Format> {
    astc_ldr_format_index(format)
        .map(|index| vk::Format::from_raw(vk::Format::ASTC_4X4_UNORM_BLOCK.as_raw() + (index ^ 1)))
}

fn astc_ldr_format_index(format: vk::Format) -> Option<i32> {
    // Vulkan assigns consecutive UNORM/sRGB pairs to the ASTC LDR formats.
    (vk::Format::ASTC_4X4_UNORM_BLOCK.as_raw()..=vk::Format::ASTC_12X12_SRGB_BLOCK.as_raw())
        .contains(&format.as_raw())
        .then(|| format.as_raw() - vk::Format::ASTC_4X4_UNORM_BLOCK.as_raw())
}

/// The float format of the same texel size for a 32-bit integer format.
/// Translated shaders declare every texture with a float sampled type and
/// reinterpret the bits they read, as the console's texel fetch returns raw
/// 32-bit values; reading an integer format through a float sampler is
/// undefined in Vulkan (RADV converts the value, so light-list indices came
/// back as garbage). A float view of the same bits keeps them intact.
pub(crate) fn bit_preserving_float(format: vk::Format) -> vk::Format {
    use vk::Format as F;
    match format {
        F::R32_UINT | F::R32_SINT => F::R32_SFLOAT,
        F::R32G32_UINT | F::R32G32_SINT => F::R32G32_SFLOAT,
        F::R32G32B32_UINT | F::R32G32B32_SINT => F::R32G32B32_SFLOAT,
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT => F::R32G32B32A32_SFLOAT,
        other => other,
    }
}

/// Bytes per texel for uncompressed color transfers (0 for other layouts).
pub(crate) fn format_bytes(format: vk::Format) -> u32 {
    use vk::Format as F;
    match format {
        F::R8_UNORM | F::R8_SNORM | F::R8_UINT | F::R8_SINT => 1,
        F::R8G8_UNORM | F::R8G8_SNORM | F::R8G8_UINT | F::R8G8_SINT => 2,
        F::R16_UNORM | F::R16_SNORM | F::R16_UINT | F::R16_SINT | F::R16_SFLOAT => 2,
        F::R8G8B8A8_UNORM
        | F::R8G8B8A8_SNORM
        | F::R8G8B8A8_UINT
        | F::R8G8B8A8_SINT
        | F::R8G8B8A8_SRGB
        | F::B8G8R8A8_UNORM
        | F::B8G8R8A8_SRGB
        | F::A2B10G10R10_UNORM_PACK32
        | F::A2B10G10R10_SNORM_PACK32
        | F::A2B10G10R10_UINT_PACK32
        | F::A2B10G10R10_SINT_PACK32
        | F::B10G11R11_UFLOAT_PACK32
        | F::E5B9G9R9_UFLOAT_PACK32 => 4,
        F::R16G16_UNORM | F::R16G16_SNORM | F::R16G16_UINT | F::R16G16_SINT | F::R16G16_SFLOAT => 4,
        F::R32_UINT | F::R32_SINT | F::R32_SFLOAT => 4,
        F::R16G16B16A16_UNORM
        | F::R16G16B16A16_SNORM
        | F::R16G16B16A16_UINT
        | F::R16G16B16A16_SINT
        | F::R16G16B16A16_SFLOAT => 8,
        F::R32G32_UINT | F::R32G32_SINT | F::R32G32_SFLOAT => 8,
        F::R32G32B32_UINT | F::R32G32B32_SINT | F::R32G32B32_SFLOAT => 12,
        F::R32G32B32A32_UINT | F::R32G32B32A32_SINT | F::R32G32B32A32_SFLOAT => 16,
        _ => 0,
    }
}

/// The rectangle `[x0, y0, x1, y1]` that shows a `source`-sized frame in a
/// `window`-sized surface at its own aspect ratio: as large as fits,
/// centred (letterboxed or pillarboxed).
/// Keys from here up are the renderer's own staging targets (never scaled).
const STAGING_KEYS: u64 = u64::MAX - 0x10;
/// The staging target `queue_thumbnail_read` scales presented frames into
/// (after the present staging target, the readback one and eight block
/// attachments).
const THUMBNAIL_KEY: u64 = STAGING_KEYS + 10;
/// Host UI pixels never alias an application texture or use its render scale.
const OVERLAY_KEY: u64 = STAGING_KEYS + 11;

/// How a presented frame fills the window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScalingMode {
    /// Largest size with the frame's aspect ratio, centred (black bars).
    Fit,
    /// The whole window, whatever its aspect ratio.
    Stretch,
    /// The largest whole multiple of the frame's size that fits, centred
    /// (sharp pixels); Fit when even one does not fit.
    Integer,
}

/// ECHORA_SCALING_MODE (fit, stretch or integer; default fit) and
/// ECHORA_SCALING_FILTER (linear or nearest; default linear).
fn output_options() -> &'static (ScalingMode, vk::Filter) {
    static OPTIONS: std::sync::OnceLock<(ScalingMode, vk::Filter)> = std::sync::OnceLock::new();
    OPTIONS.get_or_init(|| {
        let var = |name| std::env::var(name).unwrap_or_default().to_ascii_lowercase();
        let mode = match var("ECHORA_SCALING_MODE").as_str() {
            "stretch" => ScalingMode::Stretch,
            "integer" => ScalingMode::Integer,
            _ => ScalingMode::Fit,
        };
        let filter = match var("ECHORA_SCALING_FILTER").as_str() {
            "nearest" => vk::Filter::NEAREST,
            _ => vk::Filter::LINEAR,
        };
        (mode, filter)
    })
}

/// The window rect (x0, y0, x1, y1) a `source`-sized frame is shown in.
pub(crate) fn present_rect(mode: ScalingMode, source: (u32, u32), window: (u32, u32)) -> [i32; 4] {
    match mode {
        ScalingMode::Fit => fit_rect(source, window),
        ScalingMode::Stretch => [0, 0, window.0 as i32, window.1 as i32],
        ScalingMode::Integer => {
            let factor = (window.0 / source.0.max(1)).min(window.1 / source.1.max(1));
            if factor == 0 {
                return fit_rect(source, window);
            }
            let (width, height) = (source.0 * factor, source.1 * factor);
            let (x, y) = ((window.0 - width) / 2, (window.1 - height) / 2);
            [x as i32, y as i32, (x + width) as i32, (y + height) as i32]
        }
    }
}

pub(crate) fn fit_rect(source: (u32, u32), window: (u32, u32)) -> [i32; 4] {
    let (sw, sh) = (u64::from(source.0.max(1)), u64::from(source.1.max(1)));
    let (ww, wh) = (u64::from(window.0), u64::from(window.1));
    // Fit the width unless that makes the frame taller than the window.
    let (w, h) = if ww * sh <= wh * sw {
        (ww, (ww * sh + sw / 2) / sw)
    } else {
        ((wh * sw + sh / 2) / sh, wh)
    };
    let (x, y) = ((ww - w) / 2, (wh - h) / 2);
    [x as i32, y as i32, (x + w) as i32, (y + h) as i32]
}

#[cfg(test)]
mod fit_tests {
    use super::{ScalingMode, fit_rect, present_rect};

    #[test]
    fn scales_are_rational() {
        use super::Scale;
        let qhd = Scale::new(1440, 1080).unwrap();
        assert_eq!(qhd.terms(), (4, 3));
        assert_eq!((qhd.apply(1920), qhd.apply(1080)), (2560, 1440));
        // Edges scale, so rects that meet still meet.
        assert_eq!(qhd.rect([0, 0, 960, 540]), [0, 0, 1280, 720]);
        assert_eq!(qhd.rect([1, 1, 2, 2]), [1, 1, 3, 3]);
        assert_eq!(Scale::new(2160, 1080).unwrap().terms(), (2, 1));
        assert_eq!(Scale::new(720, 1080).unwrap().apply(1920), 1280);
        assert!(Scale::new(500, 1080).is_none());
        assert!(Scale::new(5000, 1080).is_none());
        assert_eq!(Scale::new(u32::MAX, u32::MAX), Some(Scale::ONE));
        assert!(Scale::new(u32::MAX, 1).is_none());
        assert!(Scale::new(1, u32::MAX).is_none());
        assert!(Scale::new(0, 0).is_none());

        let fourfold = Scale::new(4, 1).unwrap();
        assert_eq!(fourfold.apply(u32::MAX / 4 + 1), u32::MAX);
        assert_eq!(
            fourfold.rect([-1_000_000_000, 0, 2_000_000_000, 1]),
            [i32::MIN, 0, i32::MAX, 4]
        );
    }

    #[test]
    fn frames_keep_their_aspect_ratio() {
        // Same shape: the whole window.
        assert_eq!(fit_rect((1920, 1080), (2560, 1440)), [0, 0, 2560, 1440]);
        // Wider window: bars at the sides.
        assert_eq!(fit_rect((1920, 1080), (2560, 1080)), [320, 0, 2240, 1080]);
        // Taller window: bars above and below.
        assert_eq!(fit_rect((1920, 1080), (1280, 1024)), [0, 152, 1280, 872]);
        let integer = |source, window| present_rect(ScalingMode::Integer, source, window);
        assert_eq!(integer((1920, 1080), (3840, 2160)), [0, 0, 3840, 2160]);
        assert_eq!(integer((1920, 1080), (2560, 1440)), [320, 180, 2240, 1260]);
        assert_eq!(integer((1920, 1080), (1280, 720)), [0, 0, 1280, 720]);
        assert_eq!(
            present_rect(ScalingMode::Stretch, (1920, 1080), (3440, 1440)),
            [0, 0, 3440, 1440]
        );
        assert_eq!(fit_rect((1920, 1080), (0, 0)), [0, 0, 0, 0]);
    }
}

#[cfg(test)]
mod rescaling_tests {
    use super::*;

    #[test]
    fn storage_targets_keep_the_guest_extent() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        let shape = ImageShape::D2 { layers: 1 };
        let format = vk::Format::R8G8B8A8_UNORM;
        renderer.set_resolution_scale(Scale::new(2, 1).unwrap());

        renderer
            .guest_sized_target(7, 16, 8, shape, format, 1)
            .unwrap();
        assert_eq!(renderer.targets[&7].extent(0), (16, 8));
        assert_eq!(renderer.descaled, 0);

        renderer.shaped_target(8, 16, 8, shape, format, 1).unwrap();
        assert_eq!(renderer.targets[&8].extent(0), (32, 16));
        renderer
            .clear_color(
                8,
                None,
                vk::ClearColorValue {
                    float32: [1.0, 0.0, 0.0, 1.0],
                },
            )
            .unwrap();
        renderer
            .guest_sized_target(8, 16, 8, shape, format, 1)
            .unwrap();
        assert_eq!(renderer.targets[&8].extent(0), (16, 8));
        assert_eq!(renderer.descaled, 1);
        let pixels = renderer.read_target_bytes(8, 4).unwrap();
        assert_eq!(pixels.len(), 16 * 8 * 4);
        assert!(
            pixels
                .chunks_exact(4)
                .all(|texel| texel == [255, 0, 0, 255])
        );
    }

    #[test]
    fn downscaling_keeps_the_last_guest_mip_on_creation_and_extension() {
        let Ok(gpu) = Gpu::new() else { return };
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer.set_resolution_scale(Scale::new(2, 3).unwrap());
        let format = vk::Format::R8G8_UNORM;
        let red = vk::ClearColorValue {
            float32: [1., 0., 0., 1.],
        };
        let green = vk::ClearColorValue {
            float32: [0., 1., 0., 1.],
        };
        let short = renderer.target_with_levels(1, 260, 260, format, 8).unwrap();
        assert!(!short.scale.is_one());
        renderer.clear_color_level(1, 0, 0, None, red).unwrap();
        for key in [1, 2] {
            let target = renderer
                .target_with_levels(key, 260, 260, format, 9)
                .unwrap();
            assert_eq!(target.levels, 9);
            assert_eq!(target.extent(8), (1, 1));
            let image = target.image;
            renderer.clear_color_level(key, 8, 0, None, green).unwrap();
            assert_eq!(
                renderer
                    .target_with_levels(key, 260, 260, format, 9)
                    .unwrap()
                    .image,
                image
            );
            assert_eq!(
                renderer.read_target_level(key, 8).unwrap(),
                [[0., 1., 0., 1.]]
            );
        }
        assert!(
            renderer
                .read_target_level(1, 0)
                .unwrap()
                .iter()
                .all(|p| *p == [1., 0., 0., 1.])
        );
    }

    #[test]
    fn reusing_a_target_keeps_unscaled_only_for_the_marked_description() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        let format = vk::Format::R8G8B8A8_UNORM;
        renderer.set_resolution_scale(Scale::new(2, 1).unwrap());

        assert_eq!(
            renderer.target(7, 16, 8, format).unwrap().extent(0),
            (32, 16)
        );
        renderer.keep_unscaled(7).unwrap();
        renderer.move_target(7, 8).unwrap();
        assert_eq!(
            renderer.target(7, 32, 8, format).unwrap().extent(0),
            (64, 16)
        );
        assert_eq!(renderer.existing_target(8).unwrap().extent(0), (16, 8));
        assert_eq!(
            renderer.target(7, 16, 8, format).unwrap().extent(0),
            (16, 8)
        );

        renderer.keep_unscaled(9).unwrap();
        assert_eq!(
            renderer.target(9, 16, 8, format).unwrap().extent(0),
            (16, 8)
        );
        assert_eq!(
            renderer.target(9, 32, 8, format).unwrap().extent(0),
            (64, 16)
        );

        // A tiny target is never scaled: marking it keeps no entry.
        assert_eq!(renderer.target(10, 8, 8, format).unwrap().extent(0), (8, 8));
        renderer.keep_unscaled(10).unwrap();
        assert!(!renderer.unscaled.iter().any(|(key, _)| *key == 10));
    }

    #[test]
    fn partial_writes_follow_fractional_scaled_texel_boundaries() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer.set_resolution_scale(Scale::new(3, 2).unwrap());
        renderer
            .target(1, 16, 8, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        let background = [1., 0., 0., 1.];
        renderer
            .clear_color(
                1,
                None,
                vk::ClearColorValue {
                    float32: background,
                },
            )
            .unwrap();
        let patch = [
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [0, 255, 255, 255],
            [255, 255, 255, 255],
        ];
        // Write separate row bands, as large guest writes do.
        for (row, slice) in patch.as_flattened().chunks_exact(8).enumerate() {
            renderer
                .write_target_plane_bytes(1, (0, 0), [1, 1 + row as u32, 2, 1], slice)
                .unwrap();
        }
        let (pixels, width, height) = renderer.read_target_scaled(1).unwrap();
        assert_eq!((width, height), (24, 12));
        for y in 0..height {
            for x in 0..width {
                let expected = if (1..4).contains(&x) && (1..4).contains(&y) {
                    let texel = usize::from(y == 3) * 2 + usize::from(x == 3);
                    patch[texel].map(|value| f32::from(value) / 255.)
                } else {
                    background
                };
                assert_eq!(
                    pixels[(y * width + x) as usize],
                    expected,
                    "texel ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn chained_target_copies_see_previous_writes() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer.set_resolution_scale(Scale::new(3, 2).unwrap());
        renderer.keep_unscaled(8).unwrap();
        for key in [7, 8, 9] {
            renderer
                .target(key, 16, 8, vk::Format::R8G8B8A8_UNORM)
                .unwrap();
            let rgba = if key == 7 {
                [1.0, 0.0, 0.0, 1.0]
            } else {
                [0.0, 0.0, 1.0, 1.0]
            };
            renderer
                .clear_color(key, None, vk::ClearColorValue { float32: rgba })
                .unwrap();
        }

        let rect = [0, 0, 16, 8];
        renderer.copy_target(7, rect, 8, rect).unwrap();
        renderer.copy_target(8, rect, 9, rect).unwrap();
        renderer.copy_target(9, rect, 7, rect).unwrap();
        let (pixels, width, height) = renderer.read_target_scaled(7).unwrap();
        assert_eq!((width, height), (24, 12));
        assert!(pixels.iter().all(|pixel| *pixel == [1.0, 0.0, 0.0, 1.0]));
    }

    #[test]
    fn descales_a_replaced_attachment_in_command_order() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        let scale = Scale::new(2, 1).unwrap();
        let format = vk::Format::R8G8B8A8_UINT;
        renderer.set_resolution_scale(scale);
        renderer.keep_unscaled(7).unwrap();
        renderer.keep_unscaled(8).unwrap();
        renderer.target(8, 16, 8, format).unwrap();
        assert_eq!(renderer.target(9, 16, 8, format).unwrap().scale, scale);
        let source = renderer.targets[&9].image;
        let left = [200, 25, 41, 255];
        let right = [8, 65, 79, 255];
        renderer
            .clear_color(9, None, vk::ClearColorValue { uint32: left })
            .unwrap();
        renderer
            .clear_color(9, Some([8, 0, 8, 8]), vk::ClearColorValue { uint32: right })
            .unwrap();
        renderer.move_target(9, 7).unwrap();

        let submissions = renderer.flushes;
        assert_eq!(
            renderer.attachment_scale(&[0, 7, 8], None).unwrap(),
            Scale::ONE
        );
        assert_eq!(renderer.targets[&7].extent(0), (16, 8));
        assert_eq!(renderer.flushes, submissions);
        assert!(
            renderer
                .slot
                .retired_uploads
                .iter()
                .any(|old| old.image == source)
        );

        let bytes = renderer.read_target_bytes(7, 4).unwrap();
        assert_eq!(bytes.len(), 16 * 8 * 4);
        for row in bytes.chunks_exact(16 * 4) {
            assert_eq!(&row[..8 * 4], &left.map(|v| v as u8).repeat(8));
            assert_eq!(&row[8 * 4..], &right.map(|v| v as u8).repeat(8));
        }
    }
}

/// The unsigned word format with `format`'s texel size, which a storage
/// image of it can be viewed as (None: no such size, or compressed).
pub fn uint_alias(format: vk::Format) -> Option<vk::Format> {
    use vk::Format as F;
    match format_bytes(format) {
        1 => Some(F::R8_UINT),
        2 => Some(F::R16_UINT),
        4 => Some(F::R32_UINT),
        8 => Some(F::R32G32_UINT),
        16 => Some(F::R32G32B32A32_UINT),
        _ => None,
    }
}

/// The format a storage image descriptor declares (`Descriptor::flags` bits
/// 8-11: the recompiler's ImageFormat), None when typeless.
pub(crate) fn declared_image_format(flags: u32) -> Option<vk::Format> {
    use vk::Format as F;
    Some(match flags >> 8 & 0xf {
        1 => F::R8_UINT,
        2 => F::R8_SINT,
        3 => F::R16_UINT,
        4 => F::R16_SINT,
        5 => F::R32_UINT,
        6 => F::R32G32_UINT,
        7 => F::R32G32B32A32_UINT,
        _ => return None,
    })
}

/// Whether texels of `format` are integers (read through int or uint
/// images), as SpecMeaning::IntegerFormat asks.
pub fn integer_format(format: vk::Format) -> bool {
    sampled_texture_type(format) != crate::shader::SampleType::Float
}

/// SPIR-V sampled type required by a texture format.
pub fn sampled_texture_type(format: vk::Format) -> crate::shader::SampleType {
    use crate::shader::SampleType;
    use vk::Format as F;
    match format {
        F::R8_UINT
        | F::R8G8_UINT
        | F::R8G8B8A8_UINT
        | F::R16_UINT
        | F::R16G16_UINT
        | F::R16G16B16A16_UINT
        | F::R32_UINT
        | F::R32G32_UINT
        | F::R32G32B32_UINT
        | F::R32G32B32A32_UINT
        | F::A2B10G10R10_UINT_PACK32
        | F::S8_UINT => SampleType::Unsigned,
        F::R8_SINT
        | F::R8G8_SINT
        | F::R8G8B8A8_SINT
        | F::R16_SINT
        | F::R16G16_SINT
        | F::R16G16B16A16_SINT
        | F::R32_SINT
        | F::R32G32_SINT
        | F::R32G32B32_SINT
        | F::R32G32B32A32_SINT
        | F::A2B10G10R10_SINT_PACK32 => SampleType::Signed,
        _ => SampleType::Float,
    }
}

/// `usage`, plus device addresses when the device supports them.
fn addressed_usage(usage: vk::BufferUsageFlags, addressable: bool) -> vk::BufferUsageFlags {
    if addressable {
        usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
    } else {
        usage
    }
}

/// ECHORA_HANG_MARKERS (debugging): each labelled piece of work is preceded
/// by a VK_AMD_buffer_marker write of its number, done when the GPU has
/// finished what came before; a stalled wait reads the last number written
/// and names the work after it.
struct HangMarkers {
    buffer: HostBuffer,
    next: u32,
    labels: std::collections::VecDeque<(u32, String)>,
    path: std::ffi::OsString,
}

impl HangMarkers {
    /// Write where the GPU stopped: the work after the last marker passed
    /// (the one it is in) and its neighbours.
    fn report(&self, reason: &str) {
        let passed = u32::from_le_bytes(self.buffer.read_bytes(4).try_into().unwrap_or([0; 4]));
        let mut text = format!("{reason}: last marker passed {passed} of {}\n", self.next);
        for (number, label) in &self.labels {
            if *number >= passed.saturating_sub(5) && *number <= passed.saturating_add(20) {
                let mark = if *number == passed { "-> " } else { "   " };
                text.push_str(&format!("{mark}{number} {label}\n"));
            }
        }
        eprintln!("{}", text.lines().next().unwrap_or_default());
        let _ = std::fs::write(&self.path, text);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod submission_timeline_tests {
    use super::{Gpu, Renderer, vk};
    use std::time::Duration;

    #[test]
    fn submit_setup_runs_on_the_worker_before_its_first_batch() {
        let Ok(gpu) = Gpu::new() else { return };
        let (send, receive) = std::sync::mpsc::channel();
        let mut renderer = Renderer::with_submit_setup(gpu, move || {
            send.send(std::thread::current().id()).unwrap();
        })
        .unwrap();
        renderer.recording_commands().unwrap();
        renderer.flush().unwrap();
        if renderer.submitter.is_some() {
            assert_ne!(receive.try_recv().unwrap(), std::thread::current().id());
        }
        assert!(receive.try_recv().is_err());
    }

    #[test]
    fn first_submission_failure_preserves_marker_context() {
        let Ok(gpu) = Gpu::new() else { return };
        let mut renderer = Renderer::new(gpu).unwrap();
        let buffer = renderer
            .host_buffer(4, vk::BufferUsageFlags::TRANSFER_DST)
            .unwrap();
        buffer.write(0, &7u32.to_le_bytes());
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("marker.log");
        renderer.hang = Some(super::HangMarkers {
            buffer,
            next: 8,
            labels: [(7, "draw".into()), (8, "dispatch".into())].into(),
            path: path.clone().into_os_string(),
        });
        renderer.note_command_failure("vkQueueSubmit failed");
        renderer.note_command_failure("later error");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("vkQueueSubmit failed"));
        assert!(text.contains("last marker passed 7 of 8"));
        assert!(text.contains("-> 7 draw"));
        assert!(text.contains("8 dispatch"));
        assert!(!text.contains("later error"));
    }

    #[test]
    fn present_wait_failure_stops_recording_and_keeps_gpu_progress() {
        let Ok(gpu) = Gpu::new() else { return };
        let mut renderer = Renderer::new(gpu).unwrap();
        if renderer.submitter.is_none() {
            return;
        }
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("present.log");
        let markers = renderer.gpu.buffer_marker.is_some();
        if markers {
            renderer.hang_mark("present 1 draw");
            renderer.hang.as_mut().unwrap().path = path.clone().into_os_string();
        }
        renderer.recording_commands().unwrap();
        renderer.flush().unwrap();
        // No pending work or active recording. Simulate the submit thread
        // failing between a handoff and the presenter's progress check.
        assert!(!renderer.recording);
        let submitter = renderer.submitter.as_ref().unwrap();
        assert!(
            !submitter
                .progress
                .finish(Err("present submission failed".into()))
        );
        let error = renderer
            .submit_for_present(vk::Semaphore::null())
            .unwrap_err();
        assert_eq!(error, "present submission failed");
        assert_eq!(renderer.recording_commands(), Err(error));
        if markers {
            let report = std::fs::read_to_string(path).unwrap();
            assert!(report.contains("present submission failed"));
            assert!(report.contains("last marker passed 1 of 1"));
            assert!(report.contains("-> 1 present 1 draw"));
        }
    }

    #[test]
    fn only_slot_rotation_charges_reuse_waits() {
        let Ok(gpu) = Gpu::new() else { return };
        let mut renderer = Renderer::new(gpu).unwrap();
        for _ in 0..renderer.spares.len() + 2 {
            renderer.recording_commands().unwrap();
            renderer.submit_frame().unwrap();
        }
        let stats = renderer.take_stats();
        let submitter = stats["stat: slot reuse ns submitter"];
        let fence = stats["stat: slot reuse ns fence"];
        assert!(submitter + fence <= stats["stat: flush ns waiting for the other slot"]);
        if renderer.submitter.is_none() {
            assert_eq!(submitter, 0);
        }
        renderer.flush().unwrap();
        let stats = renderer.take_stats();
        assert!(!stats.contains_key("stat: slot reuse ns submitter"));
        assert!(!stats.contains_key("stat: slot reuse ns fence"));
    }

    #[test]
    fn fence_poll_does_not_skip_an_earlier_read() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer.resident_buffer(1, 4).unwrap();
        let tokens = [0x11, 0x22].map(|byte| {
            renderer.upload_resident(1, 0, &[byte; 4]).unwrap();
            let token = renderer.read_resident(1, 0, 4).unwrap();
            renderer.submit_frame().unwrap();
            token
        });
        if let Some(submitter) = &renderer.submitter {
            submitter.progress.wait(submitter.handed).unwrap();
        }
        let last = renderer.recorded_serial();
        let before = renderer.completed_serial();
        // Simulate the queue finishing between the first and second probes.
        let first = std::cell::Cell::new(true);
        renderer
            .poll_completed_fences(|device, fence| {
                if first.replace(false) {
                    return Ok(false);
                }
                // SAFETY: the submitter released the live fence before polling.
                unsafe { device.wait_for_fences(&[fence], true, u64::MAX)? };
                Ok(true)
            })
            .unwrap();
        assert!(!first.get());
        assert_eq!(renderer.completed_serial(), before);
        renderer.wait_for(last).unwrap();
        let reads = renderer.take_reads(&tokens);
        assert_eq!(reads[&tokens[0]], [0x11; 4]);
        assert_eq!(reads[&tokens[1]], [0x22; 4]);
    }

    #[test]
    fn fence_poll_reports_device_loss() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        renderer.resident_buffer(1, 4096).unwrap();
        renderer.upload_resident(1, 0, &[12; 16]).unwrap();
        let serial = renderer.recorded_serial();
        renderer.submit_through(serial).unwrap();
        if let Some(submitter) = &renderer.submitter {
            submitter.progress.wait(submitter.handed).unwrap();
        }

        renderer.poll_completed_fences(|_, _| Ok(false)).unwrap();
        let error = renderer
            .poll_completed_fences(|_, _| Err(vk::Result::ERROR_DEVICE_LOST))
            .unwrap_err();
        assert_eq!(
            error,
            format!("vkGetFenceStatus: {}", vk::Result::ERROR_DEVICE_LOST)
        );
        assert!(renderer.completed_serial() < serial);

        renderer.wait_for(serial).unwrap();
        assert_eq!(renderer.completed_serial(), serial);
    }

    #[test]
    fn submission_timeline_tracks_serials_and_can_outlive_the_renderer() {
        let Ok(gpu) = Gpu::new() else {
            return;
        };
        let mut renderer = Renderer::new(gpu).unwrap();
        if !renderer.supports_submission_wait() {
            return;
        }
        assert!(
            renderer
                .submission_wait(0)
                .unwrap()
                .unwrap()
                .wait(Duration::ZERO)
                .unwrap()
        );
        assert!(renderer.submission_wait(1).is_err());
        renderer.resident_buffer(1, 4096).unwrap();
        renderer.upload_resident(1, 0, &[12; 16]).unwrap();
        let first = renderer.recorded_serial();
        renderer.track_submission_wait(first);

        let gpu = renderer.gpu.clone();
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
        let gate_values = [1];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let mut gate_values =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&gate_values);
        let block = vk::SubmitInfo::default()
            .wait_semaphores(&gates)
            .wait_dst_stage_mask(&stages)
            .push_next(&mut gate_values);
        {
            let _queue = renderer.queue_lock.lock().unwrap();
            unsafe {
                gpu.device
                    .queue_submit(gpu.queue, &[block], vk::Fence::null())
            }
            .unwrap();
        }
        let wait = renderer.submission_wait(first);
        let signaled_early = match &wait {
            Ok(Some(wait)) => wait.wait(Duration::ZERO),
            _ => Ok(false),
        };
        // Unblock the queue before asserting, so a failing assertion can
        // still drop the renderer and drain its submissions.
        let release = vk::SemaphoreSignalInfo::default().semaphore(gate).value(1);
        unsafe { gpu.device.signal_semaphore(&release) }.unwrap();
        let wait = wait.unwrap().unwrap();
        let done = std::thread::spawn(move || wait.wait(Duration::from_secs(2)));
        assert!(done.join().unwrap().unwrap());
        renderer.wait_for(first).unwrap();
        unsafe { gpu.device.destroy_semaphore(gate, None) };
        assert!(!signaled_early.unwrap());

        // Presentation keeps a separate binary signal in the same batch.
        let binary = unsafe {
            renderer
                .gpu
                .device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .unwrap();
        renderer.upload_resident(1, 16, &[34; 16]).unwrap();
        let second = renderer.recorded_serial();
        assert!(second > first);
        renderer.track_submission_wait(second);
        renderer.submit_for_present(binary).unwrap();
        let wait = renderer.submission_wait(second).unwrap().unwrap();
        renderer.wait_for(second).unwrap();
        unsafe { renderer.gpu.device.destroy_semaphore(binary, None) };

        renderer.upload_resident(1, 32, &[56; 16]).unwrap();
        let untracked = renderer.recorded_serial();
        assert!(renderer.submission_wait(untracked).unwrap().is_none());
        renderer.wait_for(untracked).unwrap();
        drop(renderer);
        assert!(wait.wait(Duration::ZERO).unwrap());
    }
}
