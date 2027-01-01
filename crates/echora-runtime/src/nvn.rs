//! High-level NVN: the game's graphics API calls run as host code.
//!
//! The application looks up every NVN entry point by name: it imports
//! `nvnBootstrapLoader` from the sdk module, asks it for
//! `nvnDeviceGetProcAddress`, and stores each returned function pointer in a
//! global (`nvnLoadCProcs`). The runtime replaces the sdk export with a host
//! function, so every pointer the application receives is a host thunk and the
//! NVIDIA driver in the sdk module never runs.
//!
//! NVN is not publicly documented. Entry-point names come from the binary;
//! argument layouts are inferred from the application's own calls and are
//! labeled where implemented. A thunk whose function is not implemented stops
//! with the function's name when called, never earlier: a lookup alone has no
//! observable effect.

use echora_guest::Trap;
use echora_guest::cpu::Cpu;
use echora_guest::memory::Memory;

/// What an NVN call sees of the guest: the calling thread's registers, the
/// full memory with its checked host-side accesses, and the system counter
/// for calls that can execute work.
pub struct Guest<'a> {
    pub cpu: &'a mut Cpu,
    pub memory: GuestMemory<'a>,
    pub counter: Option<u64>,
}

impl Guest<'_> {
    fn counter(&self) -> Result<u64, Trap> {
        self.counter.ok_or_else(|| Trap::InvalidState {
            message: "NVN execution needs a guest counter sample".into(),
        })
    }
}

/// Guest memory as an NVN call reaches it: the machine's checked memory
/// (under the machine lock), or the calling worker's flat view while a
/// queue submission runs without the lock (the view other guest threads
/// already use concurrently; it faults only outside the address space).
pub enum GuestMemory<'a> {
    Checked(&'a mut Memory),
    View(&'a mut echora_guest::view::GuestView),
}

impl GuestMemory<'_> {
    /// Host address of `length` guest bytes, when guest memory is one
    /// contiguous host mapping (for sharing it with the GPU in place).
    pub fn host_span(&self, address: u64, length: usize) -> Option<*mut u8> {
        match self {
            Self::Checked(memory) => memory.view().host_span(address, length),
            Self::View(view) => view.host_span(address, length),
        }
    }

    /// Whether `shared_span` can answer (a queue submission's view
    /// cannot look the page table up).
    pub fn can_share(&self) -> bool {
        matches!(self, Self::Checked(_))
    }

    /// Guest memory's file and the file offset of `length` bytes at
    /// `address`, when they can be shared with the GPU in place (see
    /// `Memory::shared_span`); the page table is only reachable under the
    /// machine lock.
    pub fn shared_span(&self, address: u64, length: u64) -> Option<(i32, u64)> {
        match self {
            Self::Checked(memory) => memory.shared_span(address, length),
            Self::View(_) => None,
        }
    }

    pub fn read(&self, address: u64, out: &mut [u8]) -> Result<(), Trap> {
        match self {
            Self::Checked(memory) => memory.read(address, out),
            Self::View(view) => view.read(address, out),
        }
    }

    pub fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), Trap> {
        match self {
            Self::Checked(memory) => memory.write(address, bytes),
            Self::View(view) => view.write(address, bytes),
        }
    }

    pub fn read_u32(&self, address: u64) -> Result<u32, Trap> {
        let mut bytes = [0; 4];
        self.read(address, &mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// Read one complete binding array before changing any slots.
    fn read_words(&self, address: u64, words: &mut [u64]) -> Result<(), Trap> {
        if !words.is_empty() {
            self.read(address, bytemuck::cast_slice_mut(words))?;
            #[cfg(target_endian = "big")]
            for word in words {
                *word = u64::from_le(*word);
            }
        }
        Ok(())
    }

    pub fn read_u64(&self, address: u64) -> Result<u64, Trap> {
        let mut bytes = [0; 8];
        self.read(address, &mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    pub fn write_u32(&mut self, address: u64, value: u32) -> Result<(), Trap> {
        self.write(address, &value.to_le_bytes())
    }

    pub fn write_u64(&mut self, address: u64, value: u64) -> Result<(), Trap> {
        self.write(address, &value.to_le_bytes())
    }

    /// Whether the bytes at `address` equal `expected`, compared in place.
    pub fn equals(&self, address: u64, expected: &[u8]) -> Result<bool, Trap> {
        match self {
            Self::Checked(memory) => memory.equals(address, expected),
            Self::View(view) => {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2")
                    && let Some(guest) = view.host_span(address, expected.len())
                {
                    // SAFETY: host_span checked the full range, and the CPU supports AVX2.
                    #[allow(unsafe_code)]
                    return Ok(unsafe { guest_bytes_equal_avx2(guest, expected) });
                }
                let mut chunk = [0u8; 4096];
                for (index, part) in expected.chunks(chunk.len()).enumerate() {
                    let out = &mut chunk[..part.len()];
                    view.read(address + (index * 4096) as u64, out)?;
                    if out != part {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
    }
}

/// Compare the live view without creating a Rust reference into memory
/// other guest workers can write. The view's page protections still apply.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "avx2")]
unsafe fn guest_bytes_equal_avx2(guest: *const u8, expected: &[u8]) -> bool {
    // Shader windows usually match. Reduce four vector comparisons
    // to one mask before branching, without reading past either range.
    let (groups, remainder) = expected.as_chunks::<128>();
    for (index, reference) in groups.iter().enumerate() {
        let mask: u32;
        // SAFETY: each group has 128 bytes on both sides. As for the
        // tail, keep the guest operand a raw pointer into the live view.
        unsafe {
            std::arch::asm!(
                "vmovdqu ymm0, [{guest}]",
                "vmovdqu ymm1, [{guest} + 32]",
                "vmovdqu ymm2, [{guest} + 64]",
                "vmovdqu ymm3, [{guest} + 96]",
                "vpcmpeqb ymm0, ymm0, [{reference}]",
                "vpcmpeqb ymm1, ymm1, [{reference} + 32]",
                "vpcmpeqb ymm2, ymm2, [{reference} + 64]",
                "vpcmpeqb ymm3, ymm3, [{reference} + 96]",
                "vpand ymm0, ymm0, ymm1",
                "vpand ymm2, ymm2, ymm3",
                "vpand ymm0, ymm0, ymm2",
                "vpmovmskb {mask:e}, ymm0",
                guest = in(reg) guest.add(index * 128),
                reference = in(reg) reference.as_ptr(),
                mask = out(reg) mask,
                out("ymm0") _, out("ymm1") _, out("ymm2") _, out("ymm3") _,
                options(nostack, readonly, preserves_flags)
            );
        }
        if mask != u32::MAX {
            return false;
        }
    }
    // SAFETY: groups covers exactly the prefix just compared.
    let guest = unsafe { guest.add(groups.len() * 128) };
    let (blocks, tail) = remainder.as_chunks::<32>();
    for (index, reference) in blocks.iter().enumerate() {
        let mask: u32;
        // SAFETY: the caller checked the live range, and both operands
        // contain all 32 bytes of this block. Neither needs alignment.
        unsafe {
            std::arch::asm!(
                "vmovdqu ymm0, [{guest}]",
                "vpcmpeqb ymm0, ymm0, [{reference}]",
                "vpmovmskb {mask:e}, ymm0",
                guest = in(reg) guest.add(index * 32),
                reference = in(reg) reference.as_ptr(),
                mask = out(reg) mask,
                out("ymm0") _,
                options(nostack, readonly, preserves_flags)
            );
        }
        if mask != u32::MAX {
            return false;
        }
    }
    let tail_start = blocks.len() * 32;
    tail.iter().enumerate().all(|(index, &byte)| {
        // SAFETY: these are the remaining bytes in the checked range.
        unsafe { guest.add(tail_start + index).read_volatile() == byte }
    })
}
use serde::Serialize;
use std::collections::{BTreeMap, VecDeque};
/// Maps here are keyed by addresses and names looked up on every call: the
/// fast hasher, not SipHash.
type HashMap<K, V> = FastMap<K, V>;

/// Exports replaced by host functions, resolved by symbol name in whichever
/// loaded module defines them. Shared by the lifter (which leaves these
/// addresses untranslated) and the runtime (which handles them).
pub const HOOKED_EXPORTS: &[&str] = &["nvnBootstrapLoader"];

/// Thunk address range, left unmapped. Nothing is ever executed there: the
/// translated code reaches a thunk only by branching to it, and the host loop
/// handles that branch before any instruction would run.
pub const THUNK_BASE: u64 = 0x7e_0000_0000;
pub const THUNK_SIZE: u64 = 0x10000;
const THUNK_STRIDE: u64 = 16;

/// Longest entry-point name accepted from guest memory.
pub const MAX_NAME: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum HostEntry {
    /// The replaced sdk export `nvnBootstrapLoader(const char* name)`.
    BootstrapLoader,
    /// A thunk handed to the application for one NVN entry point (its
    /// interned name: looking one up allocates nothing).
    Proc(&'static str),
    /// A guest function replaced by an equivalent host implementation
    /// (`crate::hle`), installed only for its exact code bytes.
    ZlibUncompress,
    /// The game's zstd wrapper, likewise (`crate::hle`).
    ZstdDecompress,
    /// A `bl inflate` call site with flush Z_FINISH (`crate::hle`): the
    /// call is performed on the host and execution continues after it.
    InflateFinishCall,
    /// The zstd frame decoder (`crate::hle`), likewise.
    ZstdFrames,
    /// The streaming zstd reader's call site (`crate::hle`): performed on
    /// the host when it can be, else by the guest decoder it calls.
    ZstdStreamCall,
    /// A guest bit-zero branch with an add-on that can always take it.
    AddonBranch {
        target: u64,
        test_register: usize,
        force_taken: bool,
    },
}

#[path = "nvn_gpu.rs"]
mod gpu;

#[path = "nvn_multisample.rs"]
mod multisample;

#[path = "nvn_list_archive.rs"]
mod list_archive;

use list_archive::ArchivedList;

/// One frame's executed commands (each with the queue it ran on) and the
/// render state when it began (ECHORA_CAPTURE_FRAME).
#[derive(Debug)]
struct FrameCapture {
    commands: Vec<(Option<u64>, u64, Command)>,
    render: RenderState,
    queue_render: HashMap<u64, RenderState>,
    render_queue: Option<u64>,
    oldest_descriptor_epoch: u64,
}

/// Lossless PNG encoding only needs the finished CPU image. Bound the
/// memory and keep captures in order by finishing one before starting another.
#[derive(Debug, Default)]
struct PngCapture {
    worker: Option<std::thread::JoinHandle<Result<(), Trap>>>,
}

/// An explicit list selects only those live presents. Periodic capture keeps
/// its original first-frame behavior, including with a later starting frame.
fn capture_present(present: u64, selected: Option<&str>, every: u64, from: u64) -> bool {
    if let Some(list) = selected {
        return list
            .split(',')
            .any(|item| item.trim().parse() == Ok(present));
    }
    every != 0 && (present == 1 || (present >= from && present.is_multiple_of(every)))
}

impl PngCapture {
    fn write(&mut self, path: std::path::PathBuf, image: Image) -> Result<(), Trap> {
        self.finish()?;
        self.worker = Some(
            std::thread::Builder::new()
                .name("echora-png".into())
                .spawn(move || {
                    std::fs::write(&path, image.png()).map_err(|error| Trap::InvalidState {
                        message: format!("write {}: {error}", path.display()),
                    })
                })
                .map_err(|error| Trap::InvalidState {
                    message: format!("start PNG capture worker: {error}"),
                })?,
        );
        Ok(())
    }

    fn finish(&mut self) -> Result<(), Trap> {
        if let Some(worker) = self.worker.take() {
            worker.join().map_err(|_| Trap::InvalidState {
                message: "PNG capture worker panicked".into(),
            })??;
        }
        Ok(())
    }
}

impl Drop for PngCapture {
    fn drop(&mut self) {
        if let Err(error) = self.finish() {
            eprintln!("PNG capture: {error:?}");
        }
    }
}

/// Queued work of one queue (see `Nvn::pending`).
#[derive(Debug)]
enum QueueItem {
    /// Commands of a list from `next` on.
    List {
        commands: std::sync::Arc<Vec<Command>>,
        next: usize,
        descriptor_epoch: u64,
        /// The guest submission it came from (`Nvn::submissions`); lists
        /// it calls keep it.
        submission: u64,
    },
    /// A FenceSync: the sync signals once earlier work has run.
    Fence { sync: u64, args: Args },
    /// A WaitSync: later work waits for the sync.
    WaitSync { sync: u64 },
    /// A present (with a replay thread): the frame is shown once earlier
    /// work has run.
    Present { texture: u64 },
}

#[derive(Clone, Debug)]
pub(crate) struct ReplayInputWait {
    pub(crate) submission: echora_gpu::renderer::SubmissionWait,
    /// The input and whether its dependency has a known written range.
    pub(crate) timeline_kind: &'static str,
}

#[derive(Debug)]
struct CommandList {
    commands: std::sync::Arc<Vec<Command>>,
    position: usize,
    submissions: u32,
    small: bool,
}

#[derive(Debug, Default)]
struct OrderNode {
    prev: usize,
    next: usize,
    handle: u64,
    clock: u64,
}

/// One node per live list. Slots 0 and 1 anchor circular queues for large
/// and small lists respectively. Moving a list touches only its neighbors,
/// so replay never has to scan stale entries under the publication lock.
#[derive(Debug)]
struct CommandOrder {
    nodes: Vec<OrderNode>,
    free: Vec<usize>,
}

impl Default for CommandOrder {
    fn default() -> Self {
        Self {
            nodes: vec![
                OrderNode::default(),
                OrderNode {
                    prev: 1,
                    next: 1,
                    ..Default::default()
                },
            ],
            free: Vec::new(),
        }
    }
}

impl CommandOrder {
    fn record(&mut self, handle: u64, commands: Vec<Command>, clock: u64) -> CommandList {
        let position = self.free.pop().unwrap_or_else(|| {
            self.nodes.push(OrderNode::default());
            self.nodes.len() - 1
        });
        let list = CommandList {
            small: commands.len() <= SMALL_COMMAND_LIST,
            commands: std::sync::Arc::new(commands),
            submissions: 0,
            position,
        };
        self.nodes[position].handle = handle;
        self.append(&list, clock);
        list
    }

    fn append(&mut self, list: &CommandList, clock: u64) {
        let head = usize::from(list.small);
        let tail = self.nodes[head].prev;
        let node = &mut self.nodes[list.position];
        node.clock = clock;
        node.prev = tail;
        node.next = head;
        self.nodes[tail].next = list.position;
        self.nodes[head].prev = list.position;
    }

    fn unlink(&mut self, position: usize) {
        debug_assert!(position >= 2);
        let OrderNode { prev, next, .. } = self.nodes[position];
        self.nodes[prev].next = next;
        self.nodes[next].prev = prev;
    }

    fn touch(&mut self, list: &CommandList, clock: u64) {
        self.unlink(list.position);
        self.append(list, clock);
    }

    fn oldest(&self, prefer_large: bool) -> Option<u64> {
        let large = self.nodes[0].next;
        let small = self.nodes[1].next;
        if large != 0
            && (prefer_large || small == 1 || self.nodes[large].clock <= self.nodes[small].clock)
        {
            Some(self.nodes[large].handle)
        } else if small != 1 {
            Some(self.nodes[small].handle)
        } else {
            None
        }
    }
}

#[derive(Clone, Debug, Default)]
struct SharedCommandLists(std::sync::Arc<std::sync::Mutex<CommandLists>>);

impl SharedCommandLists {
    fn lock(&self) -> std::sync::MutexGuard<'_, CommandLists> {
        lock_shared(&self.0)
    }
}

impl Serialize for SharedCommandLists {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.lock().serialize(serializer)
    }
}

#[derive(Debug, Default, Serialize)]
struct CommandLists {
    /// Successful EndRecording calls that bypassed the NVN call table.
    /// Count under the publication lock so a profile reset splits them
    /// at publication, even if a worker hasn't reached its next boundary.
    #[serde(skip)]
    recorder_publications: u64,
    /// Finished command lists by NVNcommandHandle, with the order of their
    /// last recording or submission.
    #[serde(skip)]
    command_lists: FastMap<u64, CommandList>,
    /// Valid handles whose recorded lists are outside the replay cache.
    #[serde(skip)]
    archived_lists: FastMap<u64, ArchivedList>,
    restored_command_lists: u64,
    #[serde(skip)]
    command_list_use: CommandOrder,
    /// The command buffer that recorded each live or archived handle.
    #[serde(skip)]
    list_recorders: FastMap<u64, u64>,
    /// Lists archived under replay cache pressure (`COMMAND_LIST_LIMIT`,
    /// `COMMAND_LIMIT`) while still valid.
    pub capped_command_lists: u64,
    command_list_clock: u64,
    /// Commands in `command_lists`.
    command_list_commands: usize,
    next_command_handle: u64,
}

/// A descriptor registration, with the sampler or texture view state
/// captured when it was registered.
#[derive(Debug)]
struct Registration {
    pool: u64,
    id: u32,
    sampler: Option<echora_gpu::draw::Sampler>,
    entry: Args,
    view: Option<Option<Bag>>,
}

/// The registration replaced at `epoch`, for work submitted before it.
#[derive(Debug)]
struct PreviousDescriptor {
    epoch: u64,
    registration: ReplacedRegistration,
}

#[derive(Debug)]
enum ReplacedRegistration {
    DefaultNullTexture,
    Texture { entry: Args, view: Option<Bag> },
    Sampler(echora_gpu::draw::Sampler),
}

/// The ECHORA_* environment, read once: the draw path consulted debug
/// switches several times per draw, and each lookup locks and scans the
/// environment.
fn debug_env() -> &'static HashMap<String, std::ffi::OsString> {
    static ENV: std::sync::OnceLock<HashMap<String, std::ffi::OsString>> =
        std::sync::OnceLock::new();
    ENV.get_or_init(|| {
        std::env::vars_os()
            .filter_map(|(name, value)| Some((name.into_string().ok()?, value)))
            .filter(|(name, _)| name.starts_with("ECHORA_"))
            .collect()
    })
}

/// Switches a frame replay sets over the snapshot (ECHORA_CAPTURE_FRAME):
/// a name mapped to `None` is unset. Bumping the generation empties the
/// lookup caches.
type DebugOverrides = HashMap<String, Option<&'static std::ffi::OsStr>>;
static DEBUG_OVERRIDES: std::sync::RwLock<Option<DebugOverrides>> = std::sync::RwLock::new(None);
static DEBUG_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn debug_generation() -> u64 {
    DEBUG_GENERATION.load(std::sync::atomic::Ordering::Relaxed)
}

/// Replace the replay switches (`None` for none). The values are leaked:
/// replays set a few dozen short strings.
fn set_debug_overrides(overrides: Option<HashMap<String, Option<String>>>) {
    let leaked = overrides.map(|overrides| {
        overrides
            .into_iter()
            .map(|(name, value)| {
                let value = value
                    .map(|value| &*Box::leak(std::ffi::OsString::from(value).into_boxed_os_str()));
                (name, value)
            })
            .collect()
    });
    *DEBUG_OVERRIDES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = leaked;
    DEBUG_GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

/// Look up a static Echora switch name in the environment snapshot or a
/// frame replay's overrides. Each worker caches misses as well as values.
pub(crate) fn debug_var_os(name: &'static str) -> Option<&'static std::ffi::OsStr> {
    use std::cell::Cell;
    type Slot = Option<(&'static str, Option<&'static std::ffi::OsStr>)>;
    const SLOTS: usize = 1024;
    struct Cache {
        generation: Cell<u64>,
        used: Cell<usize>,
        slots: [Cell<Slot>; SLOTS],
    }
    thread_local! {
        static CACHE: Cache = const { Cache {
            generation: Cell::new(0),
            used: Cell::new(0),
            slots: [const { Cell::new(None) }; SLOTS],
        } };
    }
    let address = name.as_ptr() as usize;
    let generation = debug_generation();
    CACHE.with(|cache| {
        if cache.generation.get() != generation {
            for slot in &cache.slots {
                slot.set(None);
            }
            cache.generation.set(generation);
            cache.used.set(0);
        }
        let mut index = (address ^ address >> 10 ^ name.len() << 5) % SLOTS;
        while let Some((key, value)) = cache.slots[index].get() {
            if std::ptr::eq(key, name) {
                return value;
            }
            index = (index + 1) % SLOTS;
        }
        let value = lookup_debug_var(name);
        let used = cache.used.get();
        if used < SLOTS / 2 {
            cache.slots[index].set(Some((name, value)));
            cache.used.set(used + 1);
        }
        value
    })
}

/// Cache the logging and capture switches checked by the command loop.
/// A replay request can override them between runs of the same list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CommandSwitches {
    profile: bool,
    readback_log: bool,
    capture_frame: bool,
    command_log: bool,
    work_log: bool,
    unpooled_log: bool,
    list_log: bool,
}

fn command_switches() -> CommandSwitches {
    use std::cell::Cell;
    thread_local! {
        static SWITCHES: Cell<Option<(u64, CommandSwitches)>> = const { Cell::new(None) };
    }
    let generation = debug_generation();
    SWITCHES.with(|switches| {
        if let Some((known, value)) = switches.get()
            && known == generation
        {
            return value;
        }
        let value = CommandSwitches {
            profile: debug_var_os("ECHORA_NVN_PROFILE").is_some(),
            readback_log: debug_var_os("ECHORA_READBACK_LOG").is_some(),
            capture_frame: debug_var_os("ECHORA_CAPTURE_FRAME").is_some(),
            command_log: debug_var_os("ECHORA_COMMAND_LOG").is_some(),
            work_log: debug_var_os("ECHORA_WORK_LOG").is_some(),
            unpooled_log: debug_var_os("ECHORA_UNPOOLED_LOG").is_some(),
            list_log: debug_var_os("ECHORA_LIST_LOG").is_some(),
        };
        switches.set(Some((generation, value)));
        value
    })
}

#[cold]
fn lookup_debug_var(name: &str) -> Option<&'static std::ffi::OsStr> {
    let overridden = DEBUG_OVERRIDES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|overrides| overrides.get(name).copied());
    match overridden {
        Some(value) => value,
        None => debug_env().get(name).map(|value| value.as_os_str()),
    }
}

/// `std::env::var` for a ECHORA_* switch, from the snapshot.
/// Render targets have their mip levels, and draws, clears and views
/// reach each level, as the game renders pyramids level by level
/// (ECHORA_GPU_NO_MIPS, debugging: every level is level 0, as before).
pub(crate) fn mip_targets() -> bool {
    debug_var_os("ECHORA_GPU_NO_MIPS").is_none()
}

pub(crate) fn debug_var(name: &'static str) -> Result<String, std::env::VarError> {
    let value = debug_var_os(name).ok_or(std::env::VarError::NotPresent)?;
    value
        .to_str()
        .map(str::to_owned)
        .ok_or_else(|| std::env::VarError::NotUnicode(value.to_owned()))
}

/// A small, fast hasher for host-side maps looked up many times per draw
/// (multiply-rotate over 8-byte words, as rustc's FxHasher; not
/// collision-resistant, which these keys need not be).
#[derive(Clone, Copy, Default)]
pub struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (words, tail) = bytes.as_chunks::<8>();
        for word in words {
            self.add(u64::from_le_bytes(*word));
        }
        if !tail.is_empty() {
            let mut last = [0u8; 8];
            last[..tail.len()].copy_from_slice(tail);
            self.add(u64::from_le_bytes(last));
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.add(value);
    }

    fn finish(&self) -> u64 {
        // The well-mixed high bits rotated down: the maps index buckets by
        // the low bits, which a multiply leaves zero for aligned keys (64-
        // byte aligned addresses used 64 of 4096 buckets).
        self.0.rotate_left(26)
    }
}

impl FastHasher {
    fn add(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

/// A HashMap with [`FastHasher`].
pub type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FastHasher>>;
pub type FastSet<K> = std::collections::HashSet<K, std::hash::BuildHasherDefault<FastHasher>>;

/// A texture handle's resolved binding: its source, sampler, physical
/// backing (checked for GPU writes on reuse) and last checked generation.
#[derive(Debug)]
struct ResolvedBinding {
    source: echora_gpu::draw::TextureSource,
    sampler: echora_gpu::draw::Sampler,
    sample_type: echora_gpu::shader::SampleType,
    backing: Option<gpu::TextureBacking>,
    gpu_writes: u64,
    present: u64,
    texture: u64,
}

/// A queue's resolved handles. Each half of the bitmap tracks the low
/// twelve bits of one descriptor kind. Collisions and removals can leave
/// extra bits set, so a positive result always needs an exact check.
#[derive(Debug, Default)]
struct BindingMemo {
    entries: FastMap<u64, ResolvedBinding>,
    slots: Option<Box<[u64; 128]>>,
}

impl BindingMemo {
    fn slot(id: u64, sampler: bool) -> (usize, u64) {
        let word = ((id >> 6) & 63) as usize + usize::from(sampler) * 64;
        (word, 1 << (id & 63))
    }

    fn insert(&mut self, handle: u64, entry: ResolvedBinding) -> Option<ResolvedBinding> {
        let slots = self.slots.get_or_insert_with(|| Box::new([0; 128]));
        for (word, bit) in [Self::slot(handle, false), Self::slot(handle >> 20, true)] {
            slots[word] |= bit;
        }
        self.entries.insert(handle, entry)
    }

    fn clear(&mut self) {
        self.entries.clear();
        if let Some(slots) = &mut self.slots {
            slots.fill(0);
        }
    }

    fn evict_slot(&mut self, id: u32, sampler: bool) {
        let id = u64::from(id);
        let (word, bit) = Self::slot(id, sampler);
        if self
            .slots
            .as_ref()
            .is_none_or(|slots| slots[word] & bit == 0)
        {
            return;
        }
        self.entries.retain(|&handle, _| {
            let named = if sampler {
                handle >> 20 & 0xfff
            } else {
                handle & 0xf_ffff
            };
            named != id
        });
    }
}

type PoolListStamp = ((u64, u64, u64, u64), u64, u64, u64);

#[derive(Debug)]
struct CachedPoolEntries {
    stamp: PoolListStamp,
    entries: std::sync::Arc<[echora_gpu::pool::PoolEntry]>,
    /// The resolved handles, in the same order as `entries`.
    handles: Vec<u64>,
    /// Handles read from shader inputs beyond the stage's texture binds.
    additional: Vec<u64>,
}

/// A render target's width, height, format, mip levels, shape and storage usage.
type TargetShape = (
    u32,
    u32,
    echora_gpu::ash::vk::Format,
    u32,
    echora_gpu::draw::ImageShape,
    bool,
);

/// A stage's code window and its program key.
type StageCode = (std::sync::Arc<Vec<u8>>, u64);

#[derive(Debug, Default)]
struct StageCodeCache {
    /// By GPU address: the guest address, the code window and its key, how
    /// many of its bytes the key covers, and the submission whose replay
    /// last compared it with guest memory (0: none).
    entries: HashMap<u64, (u64, StageCode, usize, u64)>,
    /// An envelope around the current guest ranges. Most pool flushes
    /// miss it without walking any entries.
    guest_span: Option<std::ops::Range<u64>>,
}

impl StageCodeCache {
    fn insert(&mut self, gpu: u64, guest: u64, stage: StageCode, keyed: usize, checked: u64) {
        let end = guest + stage.0.len() as u64;
        let span = self.guest_span.get_or_insert(guest..end);
        span.start = span.start.min(guest);
        span.end = span.end.max(end);
        self.entries.insert(gpu, (guest, stage, keyed, checked));
    }

    fn invalidate(&mut self, range: &std::ops::Range<u64>) -> bool {
        if range.is_empty()
            || self
                .guest_span
                .as_ref()
                .is_none_or(|span| span.start >= range.end || range.start >= span.end)
        {
            return false;
        }
        let before = self.entries.len();
        self.entries.retain(|_, (guest, (code, _), _, _)| {
            *guest >= range.end || range.start >= *guest + code.len() as u64
        });
        if self.entries.is_empty() {
            self.guest_span = None;
        }
        self.entries.len() != before
    }
}

/// Keep the report's [count, microseconds] format, rounding once per command name.
#[derive(Debug, Default)]
pub(crate) struct ReplayTime {
    count: u64,
    elapsed: std::time::Duration,
}

impl ReplayTime {
    fn record(&mut self, elapsed: std::time::Duration) {
        self.count += 1;
        self.elapsed += elapsed;
    }
}

impl Serialize for ReplayTime {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (self.count, self.elapsed.as_micros() as u64).serialize(serializer)
    }
}

#[derive(Debug, Default, Serialize)]
pub struct Nvn {
    /// Guest addresses of replaced exports.
    hooks: BTreeMap<u64, HostEntry>,
    #[serde(skip)]
    pub(crate) graphics_addons: crate::addons::GraphicsAddons,
    #[serde(skip)]
    pub(crate) clock: Option<echora_guest::clock::Clock>,
    /// Thunk index -> interned entry-point name.
    thunks: Vec<&'static str>,
    #[serde(skip)]
    by_name: BTreeMap<&'static str, u64>,
    /// Calls per entry point that reached the host.
    pub calls: BTreeMap<String, u64>,
    /// ECHORA_NVN_PROFILE: host microseconds spent in each entry point.
    pub call_microseconds: BTreeMap<String, u64>,
    /// ECHORA_NVN_PROFILE: replayed commands' (count, host microseconds)
    /// by name.
    pub(crate) replay_microseconds: BTreeMap<String, ReplayTime>,
    /// Property bags of builders and builder-like structures (anything set up
    /// with `nvn<Kind>SetDefaults`), keyed by guest address. Their layout is
    /// host-private: the application touches them only through NVN calls.
    /// Shared with workers recording command buffers (see `Recorder`).
    #[serde(skip)]
    bags: Bags,
    /// Initialized objects by guest address.
    objects: BTreeMap<u64, Object>,
    /// Height of the first window's guest output texture for resolution settings.
    #[serde(skip)]
    guest_display_height: Option<u32>,
    /// Next unused GPU virtual address for memory pools.
    next_gpu_address: u64,
    /// Physical mappings available again after the last submission that
    /// could read them. No buffers, imports or guest objects are retained.
    #[serde(skip)]
    retired_pool_addresses: VecDeque<(u64, PoolAllocation)>,
    /// Bumped when a memory pool is initialized or finalized: the GPU page
    /// table is rebuilt only then (and when pools are shared).
    pub(super) pool_epoch: u64,
    /// Programs whose dispatch ECHORA_DUMP_DISPATCH wrote (debugging).
    #[serde(skip)]
    pub(super) dumped_dispatches: std::collections::HashSet<u64>,
    /// The bytes ECHORA_MEMORY_TRACE last saw, by range start (debugging).
    #[serde(skip)]
    pub(super) memory_trace_last: HashMap<u64, Vec<u8>>,
    /// Stage code windows by GPU address (see `stage_code`).
    #[serde(skip)]
    stage_cache: std::cell::RefCell<StageCodeCache>,
    /// Set while `translate_stage` translates a stage again after finding
    /// its cached code stale, so it does so once.
    #[serde(skip)]
    pub(super) stage_code_retry: bool,
    /// Ranges for CPU address lookup and GPU page-table construction,
    /// rebuilt when a memory pool or virtual mapping changes.
    #[serde(skip)]
    pool_ranges: std::cell::RefCell<PoolRanges>,
    /// The tiled level `copy_texels` builds a whole-level copy in, kept
    /// between copies.
    #[serde(skip)]
    tiled_scratch: std::cell::RefCell<Vec<u8>>,
    /// Live pool handles and their fixed allocation parameters. A pool
    /// without a published allocation still resolves through its object.
    #[serde(skip)]
    memory_pools: BTreeMap<u64, Option<PoolAllocation>>,
    /// Memory pools made since the last present's `share_new_pools` (the
    /// only ones it can find unshared; thousands are live).
    #[serde(skip)]
    new_pools: Vec<u64>,
    /// Texture objects and storage bases whose memoized bindings go before
    /// the memo is next used (`evict_bindings`): a texture moved, finalized
    /// or made again, instead of emptying the whole memo.
    #[serde(skip)]
    binding_evictions: Vec<(u64, [u64; 2])>,
    #[serde(skip)]
    binding_eviction_scratch: gpu::BindingEvictionScratch,
    /// Changes the binding memo cannot evict by texture (a texture made
    /// again over a live one, a window going): the memo starts empty.
    #[serde(skip)]
    binding_epoch: u64,
    /// Fixed creation properties. Mappings and contents have their own
    /// invalidation rules and never enter this cache.
    #[serde(skip)]
    texture_properties: std::cell::RefCell<FastMap<u64, TextureProperties>>,
    /// The storage query and upload use the same immutable builder layout.
    #[serde(skip)]
    layout_memo: std::cell::RefCell<FastMap<u64, Option<gpu::StorageLayout>>>,
    /// Texture addresses also depend on the current memory pools and mappings.
    #[serde(skip)]
    storage_memo: std::cell::RefCell<StorageMemo>,
    /// Initialized command buffers (see `CommandBufferObject`).
    #[serde(skip)]
    command_buffers: CommandBuffers,
    /// Workers query devices, pools, buffers, samplers and events here
    /// without the NVN lock. This registry owns the buffers and samplers.
    #[serde(skip)]
    registry: SharedRegistry,
    /// Handles identify retained lists. Each submitted queue item keeps its
    /// own reference when control memory is reused.
    #[serde(flatten)]
    lists: SharedCommandLists,
    /// Submissions of command handles no longer kept (skipped).
    pub stale_command_submissions: u64,
    /// Host images of textures that have been rendered to.
    #[serde(skip)]
    images: BTreeMap<u64, Image>,
    /// Storage and format of finalized textures, by structure address: a
    /// texture initialized there later with other storage or in another
    /// format is another texture.
    #[serde(skip)]
    finalized_storage: HashMap<u64, (u64, u64)>,
    /// Texture views registered with texture pool descriptors, by (pool, id).
    #[serde(skip)]
    views: BTreeMap<(u64, u32), Bag>,
    /// Texture and image registrations by pool and descriptor index.
    #[serde(skip)]
    texture_descriptors: FastMap<u64, TextureDescriptors>,
    /// Older registrations still visible to submitted work and frame captures.
    #[serde(skip)]
    descriptor_history: FastMap<(u64, u32), Vec<PreviousDescriptor>>,
    #[serde(skip)]
    descriptor_epoch: u64,
    /// Guest queue submissions so far: each submitted list's id
    /// (`QueueItem::List`).
    #[serde(skip)]
    submissions: u64,
    /// The submission whose list is replaying, 0 outside a list's replay.
    /// A shader code window compared with guest memory once during it is
    /// not compared again (`stage_code`).
    #[serde(skip)]
    replayed_submission: u64,
    /// Sampler descriptors by pool and descriptor index.
    #[serde(skip)]
    sampler_states: HashMap<u64, HashMap<u32, echora_gpu::draw::Sampler>>,
    /// Render state the host executor tracks between submitted lists.
    #[serde(skip)]
    render: RenderState,
    pub presented_frames: u64,
    /// Elapsed microseconds from the first guest present, for cadence reports.
    #[serde(skip)]
    present_timestamps_us: Vec<u64>,
    #[serde(skip)]
    first_timed_present: Option<std::time::Instant>,
    /// Stop requests count completed presents, including those replay queued.
    #[serde(skip)]
    pub(crate) present_limit: Option<u64>,
    #[serde(skip)]
    window_timing: FastMap<u64, WindowTiming>,
    /// Draws into each target since the last present (the capture log
    /// shows the presented texture's).
    #[serde(skip)]
    frame_target_draws: HashMap<u64, u64>,
    /// ECHORA_DISPATCH_SOURCE_LOG: the program (fragment or compute key)
    /// and present that last wrote each target, and its storage then.
    #[serde(skip)]
    target_writers: HashMap<u64, (u64, u64, u64)>,
    /// ECHORA_DEPTH_TRACE_TEXEL: the traced texel's last depth bits.
    #[serde(skip)]
    depth_texel_last: Option<u32>,
    /// Work skipped as "rendering disabled" before the last present: the
    /// capture log shows each captured frame's own.
    #[serde(skip)]
    disabled_before_present: u64,
    /// Nesting of command lists running through CallCommands.
    #[serde(skip)]
    call_depth: u32,
    /// Work each queue has been given but not run yet, in order: a queue
    /// stops at a WaitEvent whose condition does not hold (or a WaitSync on
    /// a sync not yet signaled) and resumes when another queue or the CPU
    /// changes that (see `pump_queues`).
    #[serde(skip)]
    pending: BTreeMap<u64, std::collections::VecDeque<QueueItem>>,
    /// Reusable snapshot of queue keys while a pass mutates pending work.
    #[serde(skip)]
    replay_queue_keys: Vec<u64>,
    /// Each queue's GPU state (render targets, viewports, bound programs and
    /// resources) while another queue's runs: a queue's commands see only
    /// the state its own commands set, as on the console, however the host
    /// interleaves queues (`render` holds the running queue's).
    #[serde(skip)]
    queue_render: HashMap<u64, RenderState>,
    /// ECHORA_CAPTURE_FRAME=N[,M...] (debugging): the commands present N runs,
    /// with the render state it began from, replayed on request (see
    /// `replay_captured_frame`).
    #[serde(skip)]
    frame_capture: Option<Box<FrameCapture>>,
    #[serde(skip)]
    png_capture: PngCapture,
    /// A captured frame is being replayed (its commands are not captured
    /// again).
    #[serde(skip)]
    replaying: bool,
    /// The queue whose state `render` holds.
    #[serde(skip)]
    render_queue: Option<u64>,
    /// Waits that never held when work had to run anyway (a present,
    /// Finish or blocking CPU wait drained the queue), by kind.
    pub forced_waits: BTreeMap<String, u64>,
    /// ECHORA_NVN_TEXTURE_LOG: each texture initialized (format, target,
    /// size, stride and guest storage address), the first 512; a hex
    /// `low-high` value keeps those with storage in that range.
    texture_log: Vec<String>,
    /// Order of flow notes in the sequenced frame (see `sequence_note`).
    pub sequence: u64,
    /// The present ECHORA_GPU_SEQUENCE_AFTER chose to sequence.
    #[serde(skip)]
    sequence_chosen: Option<u64>,
    /// Texture objects initialized, finalized or moved: a storage index of
    /// render targets is current while this holds.
    #[serde(skip)]
    texture_epoch: u64,
    /// Render-target shapes by texture. Each lasts until its texture
    /// changes or a replay can override mip handling.
    #[serde(skip)]
    target_shapes: (u64, HashMap<u64, TargetShape>),
    /// Moved when every texture binding resolved before may differ after:
    /// a texture or sampler pool set or finalized, a replay or restored
    /// capture, a virtual remap, a named texture of unknown storage
    /// invalidated (`bump_binding_serial`). Texel writes evict only the
    /// bindings over them (`evict_bindings_over`).
    #[serde(skip)]
    binding_serial: u64,
    /// Texture bindings resolved during the current stamp (texture epoch,
    /// render-target changes, binding serial, present): a submission's
    /// draws share most handles, and resolving one walks several maps per
    /// draw. Registering a descriptor evicts the handles that name it.
    #[serde(skip)]
    binding_memo: ((u64, u64, u64, u64), BindingMemo),
    /// The other queues' memos, kept with their render state
    /// (`switch_render_queue`): their handles resolve through their own
    /// texture and sampler pools.
    #[serde(skip)]
    queue_memos: HashMap<u64, ((u64, u64, u64, u64), BindingMemo)>,
    /// Bumped whenever texture pool entries may change other than through
    /// the memo stamp and the stage's binds: a descriptor registration, a
    /// render queue switch (`pool_entry_cache`).
    #[serde(skip)]
    pool_inputs: u64,
    /// Texture binds that changed a stage's bound handle, by NVN stage.
    #[serde(skip)]
    stage_binds: StageChanges,
    /// Each NVN stage's resolved texture pool entries. Draws share the
    /// list when its bindings still name the same resources.
    #[serde(skip)]
    pool_entry_cache: FastMap<u32, CachedPoolEntries>,
    #[serde(skip)]
    draw_bindings: Option<Box<gpu::DrawBindings>>,
    /// Bumped by every flush of guest memory over a SHADER_CODE pool
    /// (`gpu_invalidate`) and every change of a program object or its
    /// shaders.
    #[serde(skip)]
    flush_epoch: u64,
    /// Commands a replay in pieces may still run before it stops
    /// (`pump_queues`), and whether it stopped with work left.
    #[serde(skip)]
    replay_budget: Option<ReplayBudget>,
    #[serde(skip)]
    replay_paused: bool,
    /// Progress under the NVN lock lets observers distinguish contention
    /// from an inactive replay thread.
    #[serde(skip)]
    pub(crate) replay_pieces: u64,
    #[serde(skip)]
    replay_waiting_on_inputs: Option<ReplayInputWait>,
    /// `program_memo` for mesh draws, by program handle in each graphics slot.
    #[serde(skip)]
    mesh_program_memo: (
        (u64, u64),
        HashMap<([Option<u64>; 8], [u8; MAX_COLOR_TARGETS]), std::sync::Arc<gpu::BoundProgram>>,
    ),
    /// Guest storage for each live SHADER_CODE pool, indexed by its handle.
    #[serde(skip)]
    code_pools: BTreeMap<u64, std::ops::Range<u64>>,
    /// Bound programs draws resolved, by the two program handles,
    /// with the vertex attribute snapshot they were resolved with; valid
    /// for a (present, flush epoch) (see `bound_program`).
    /// The vertex input types of the last vertex attribute snapshot a draw
    /// asked for (`vertex_input_types`), with that snapshot (kept alive, so
    /// its address names it).
    /// Mesh draws written by ECHORA_TASK_DUMP so far.
    #[serde(skip)]
    mesh_draws_dumped: u32,
    /// ECHORA_TASK_DUMP: the present each memory pool object was made at
    /// (its sharing into the page table waits for the next present).
    #[serde(skip)]
    pool_made_at: HashMap<u64, u64>,
    /// ECHORA_UNPOOLED_LOG: finalized pools (GPU address, size, present),
    /// and the unpooled addresses already logged.
    #[serde(skip)]
    finalized_pools: Vec<(u64, u64, u64)>,
    #[serde(skip)]
    unpooled_seen: std::collections::HashSet<u64>,
    /// ECHORA_TASK_DUMP_KEY: draws dumped so far.
    #[serde(skip)]
    key_draws_dumped: u32,
    /// ECHORA_DISPATCH_DUMP: the present being dumped and its dispatches.
    #[serde(skip)]
    dispatch_dump: (u64, u32),
    /// The present ECHORA_TASK_DUMP=first dumps (the first with a mesh draw).
    #[serde(skip)]
    task_dump_present: Option<u64>,
    /// Parsed immutable layouts, keyed by the two retained snapshots.
    #[serde(skip)]
    vertex_state_memo: gpu::VertexLayouts,
    #[serde(skip)]
    program_memo: (
        (u64, u64),
        HashMap<
            (u64, u64, [u8; MAX_COLOR_TARGETS]),
            (StateSnapshots, std::sync::Arc<gpu::BoundProgram>),
        >,
    ),
    /// nvnSyncWait calls that timed out (never fenced), by sync address.
    pub sync_timeouts: BTreeMap<u64, u64>,
    /// Hash of the last frame written to ECHORA_FRAME_DIR; identical
    /// frames are not written again.
    #[serde(skip)]
    last_frame_hash: Option<u64>,
    /// Work commands skipped under ECHORA_NVN_SKIP_WORK, by name.
    pub skipped_work: BTreeMap<String, u64>,
    /// Host workers may use these CPUs when replay has its own core.
    #[serde(skip)]
    pub(crate) archive_cpus: Option<Vec<usize>>,
    /// Spare sibling pair for the Vulkan submission thread.
    #[serde(skip)]
    pub(crate) submit_cpus: Option<[usize; 2]>,
    /// Host GPU execution (ECHORA_GPU), created on first use.
    #[serde(skip)]
    gpu: Option<gpu::Backend>,
    #[serde(skip)]
    gpu_checked: bool,
}

/// One recorded command: its entry point, argument registers and any data
/// NVN reads through pointer arguments at record time.
#[derive(Clone, Debug)]
pub struct Command {
    pub name: &'static str,
    pub x: [u64; 8],
    pub v: [u64; 8],
    pub captured: Vec<u64>,
    /// Snapshots of the state structures a Bind*State command points to,
    /// taken at record time: the application may reuse that memory before
    /// the list executes. Shared: draws read them without copying.
    pub states: StateSnapshots,
}

/// Physical texture addresses depend only on their own pool and builder.
/// Virtual addresses can resolve through any overlapping GPU range, so
/// invalidate them (including failed resolutions) on every pool change.
#[derive(Debug, Default)]
struct StorageMemo {
    direct: FastMap<u64, DirectStorage>,
    by_pool: FastMap<u64, FastSet<u64>>,
    indirect: FastMap<u64, Option<u64>>,
    changes: u64,
    resolutions: u64,
    retained_hits: u64,
}

#[derive(Debug)]
struct DirectStorage {
    pool: u64,
    address: u64,
    last_change: u64,
}

impl StorageMemo {
    fn pool_changed(&mut self, pool: u64) {
        self.changes += 1;
        self.indirect.clear();
        if let Some(textures) = self.by_pool.remove(&pool) {
            for texture in textures {
                self.direct.remove(&texture);
            }
        }
    }

    fn forget_texture(&mut self, texture: u64) {
        if let Some(entry) = self.direct.remove(&texture) {
            let textures = self.by_pool.get_mut(&entry.pool).expect("indexed texture");
            textures.remove(&texture);
            if textures.is_empty() {
                self.by_pool.remove(&entry.pool);
            }
        } else {
            self.indirect.remove(&texture);
        }
    }
}

/// Recorded fixed-function state, shared by commands binding the same
/// snapshots. Commands with no state use one empty pointer value.
#[derive(Clone, Debug, Default)]
pub struct StateSnapshots(Option<std::sync::Arc<SnapshotData>>);

/// Keep the guest word immutable at record time. Only inspection and
/// capture need the equivalent property map for packed raster states.
#[derive(Debug)]
enum SnapshotData {
    Named(Vec<BTreeMap<String, Args>>),
    Packed {
        kind: PackedState,
        bits: u64,
        properties: std::sync::OnceLock<[BTreeMap<String, Args>; 1]>,
    },
}

/// Store the latest command and report whether its immutable state changed.
/// Equal snapshots can keep their decoded fields, but diagnostic arguments
/// must always follow the latest bind.
fn replace_snapshot(
    state: &mut FastMap<&'static str, Command>,
    key: &'static str,
    command: &Command,
) -> bool {
    use std::collections::hash_map::Entry;
    match state.entry(key) {
        Entry::Occupied(mut entry) => {
            let previous = entry.get_mut();
            previous.name = command.name;
            previous.x = command.x;
            previous.v = command.v;
            if !previous.captured.is_empty() || !command.captured.is_empty() {
                previous.captured.clone_from(&command.captured);
            }
            if previous.states.ptr_eq(&command.states) {
                return false;
            }
            previous.states = command.states.clone();
        }
        Entry::Vacant(entry) => {
            entry.insert(command.clone());
        }
    }
    true
}

impl StateSnapshots {
    fn packed(&self) -> Option<(PackedState, u64)> {
        match self.0.as_deref()? {
            SnapshotData::Packed { kind, bits, .. } => Some((*kind, *bits)),
            SnapshotData::Named(_) => None,
        }
    }

    pub(super) fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(a), Some(b)) => std::sync::Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }
}

impl From<Vec<BTreeMap<String, Args>>> for StateSnapshots {
    fn from(states: Vec<BTreeMap<String, Args>>) -> Self {
        Self((!states.is_empty()).then(|| std::sync::Arc::new(SnapshotData::Named(states))))
    }
}

impl std::ops::Deref for StateSnapshots {
    type Target = [BTreeMap<String, Args>];

    fn deref(&self) -> &Self::Target {
        match self.0.as_deref() {
            None => &[],
            Some(SnapshotData::Named(states)) => states,
            Some(SnapshotData::Packed {
                kind,
                bits,
                properties,
            }) => properties.get_or_init(|| [packed_properties(*bits, *kind)]),
        }
    }
}

const WINDOW_TEXTURES: usize = 16;

/// Release times on the modeled 60 Hz docked display.
#[derive(Debug, Default)]
struct WindowTiming {
    next_release: Option<std::time::Instant>,
    releases: [Option<std::time::Instant>; WINDOW_TEXTURES],
}

impl WindowTiming {
    fn present(&mut self, index: usize, now: std::time::Instant, interval: u32) {
        let start = self.next_release.map_or(now, |previous| previous.max(now));
        let period = std::time::Duration::from_nanos(16_666_667) * interval;
        let release = start + period;
        self.next_release = Some(release);
        self.releases[index] = Some(release);
    }
}

/// Narrow searches in a sorted span list to the starts in one address
/// bucket. Overlaps still use the full list and its running maximum end.
/// The shift adapts to sparse or clustered guest addresses.
#[derive(Debug, Default)]
struct SpanBuckets {
    first: u64,
    shift: u32,
    bounds: Vec<usize>,
}

impl SpanBuckets {
    fn rebuild<T>(&mut self, spans: &[T], start: impl Fn(&T) -> u64) {
        self.bounds.clear();
        if spans.len() < 64 {
            return;
        }
        self.first = start(&spans[0]);
        let width = start(&spans[spans.len() - 1]) - self.first;
        let bits = spans.len().ilog2().min(12);
        self.shift = (u64::BITS - width.leading_zeros()).saturating_sub(bits);
        self.bounds.reserve((width >> self.shift) as usize + 2);
        for (index, span) in spans.iter().enumerate() {
            let bucket = ((start(span) - self.first) >> self.shift) as usize;
            if bucket >= self.bounds.len() {
                self.bounds.resize(bucket + 1, index);
            }
        }
        self.bounds.push(spans.len());
    }

    /// First span starting strictly after the address, including when
    /// the address precedes the whole index or falls in an empty bucket.
    #[inline]
    fn after<T>(&self, spans: &[T], address: u64, start: impl Fn(&T) -> u64) -> usize {
        if self.bounds.is_empty() {
            return spans.partition_point(|span| start(span) <= address);
        }
        let Some(delta) = address.checked_sub(self.first) else {
            return 0;
        };
        let bucket = (delta >> self.shift) as usize;
        if bucket >= self.bounds.len() - 1 {
            return spans.len();
        }
        let lo = self.bounds[bucket];
        let hi = self.bounds[bucket + 1];
        lo + spans[lo..hi].partition_point(|span| start(span) <= address)
    }
}

/// GPU pool starts usually occupy distinct 64 KiB pages. Each word
/// counts earlier starts and marks the next 32 pages in address order.
#[derive(Debug, Default)]
struct PoolStarts {
    first: u64,
    words: Vec<(u32, u32)>,
    fallback: SpanBuckets,
}

impl PoolStarts {
    const PAGE_SHIFT: u32 = 16;
    const WORD_SHIFT: u32 = Self::PAGE_SHIFT + 5;

    fn rebuild(&mut self, ranges: &[PoolRange]) {
        self.words.clear();
        if ranges.len() >= 64 {
            self.first = ranges[0].gpu;
            let last = (ranges.last().unwrap().gpu - self.first) >> Self::WORD_SHIFT;
            // Limit storage to 32 KiB. With unique page starts the
            // number of earlier entries then fits comfortably in u32.
            if last < 4096 {
                self.words.reserve(last as usize + 1);
                for (i, range) in ranges.iter().enumerate() {
                    let delta = range.gpu - self.first;
                    let word = (delta >> Self::WORD_SHIFT) as usize;
                    if word >= self.words.len() {
                        self.words.resize(word + 1, (i as u32, 0));
                    }
                    let mask = 1 << ((delta >> Self::PAGE_SHIFT) & 31);
                    if !delta.is_multiple_of(1 << Self::PAGE_SHIFT)
                        || self.words[word].1 & mask != 0
                    {
                        self.words.clear();
                        break;
                    }
                    self.words[word].1 |= mask;
                }
                if !self.words.is_empty() {
                    return;
                }
            }
        }
        self.fallback.rebuild(ranges, |range| range.gpu);
    }

    #[inline(never)]
    fn search(&self, ranges: &[PoolRange], address: u64) -> usize {
        self.fallback.after(ranges, address, |range| range.gpu)
    }

    #[inline]
    fn after(&self, ranges: &[PoolRange], address: u64) -> usize {
        if self.words.is_empty() {
            return self.search(ranges, address);
        }
        let Some(delta) = address.checked_sub(self.first) else {
            return 0;
        };
        let word = delta >> Self::WORD_SHIFT;
        if word >= self.words.len() as u64 {
            return ranges.len();
        }
        let (before, mask) = self.words[word as usize];
        // Shift later starts out of the word, retaining the current page.
        let through = mask << (31 - ((delta >> Self::PAGE_SHIFT) & 31));
        (before + through.count_ones()) as usize
    }
}

#[derive(Debug, Default)]
struct PoolRanges {
    buckets: PoolStarts,
    epoch: Option<u64>,
    entries: Vec<PoolRange>,
    scratch: Vec<PoolRange>,
    order: Vec<usize>,
    page_pools: Vec<PagePool>,
    /// Largest live mirror at each base used by private GPU pages.
    resident_extents: FastMap<u64, u64>,
    private_aliases: usize,
}

impl PoolRanges {
    fn finish_ranges(&mut self) {
        // Pool recreation often changes just the last GPU range. Start
        // with the previous permutation, but sort on current addresses
        // and break ties by registry position as in a stable sort.
        if !self.entries.is_sorted_by_key(|range| range.gpu) {
            let count = self.entries.len();
            if self.order.len() > count {
                self.order.retain(|&i| i < count);
            }
            self.order.extend(self.order.len()..count);
            self.order
                .sort_unstable_by_key(|&i| (self.entries[i].gpu, i));
            self.scratch.clear();
            self.scratch
                .extend(self.order.iter().map(|&i| self.entries[i]));
            std::mem::swap(&mut self.entries, &mut self.scratch);
        }
        let mut end = 0;
        for range in &mut self.entries {
            end = end.max(range.gpu.saturating_add(range.size));
            range.furthest_end = end;
        }
        self.buckets.rebuild(&self.entries);
    }
}

#[derive(Clone, Copy, Debug)]
struct PoolAllocation {
    storage: u64,
    size: u64,
    gpu: Option<u64>,
    flags: u64,
}

/// One GPU address range backed by a physical allocation. Virtual pools
/// can name a subrange of the same allocation at a different GPU address.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PagePool {
    /// Address of the memory-pool object, including the virtual owner
    /// when the pages come from a separate physical allocation.
    owner: u64,
    base: u64,
    backing_size: u64,
    offset: u64,
    gpu: u64,
    size: u64,
    flags: u64,
}

#[derive(Clone, Copy, Debug)]
struct PoolRange {
    gpu: u64,
    size: u64,
    guest: u64,
    furthest_end: u64,
}

/// A host image: RGBA, one f32 per channel.
#[derive(Clone, Debug, Default)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub texels: Vec<[f32; 4]>,
}

const MAX_COLOR_TARGETS: usize = 8;

#[derive(Clone, Debug, Default)]
pub struct RenderState {
    pub colors: Vec<u64>,
    /// The mip level each color target renders into (low 32 bits) and
    /// the array layer or cube face (high 32 bits), from its view.
    pub color_levels: Vec<u64>,
    /// The NVN format each color target's view renders it as (0: the
    /// texture's own), as an RGBA8_SRGB view of an RGBA8 texture.
    pub color_formats: Vec<u32>,
    pub depth: u64,
    /// The mip level and array layer the depth target view selects.
    pub depth_level: u32,
    pub depth_layer: u32,
    pub scissor: Option<[i32; 4]>,
    /// SetRenderEnable(false) (`Some((2, 0))`) or
    /// SetRenderEnableConditional(mode, address) (`Some((mode, address))`):
    /// draws and 3D clears run only while it holds (`render_enabled`).
    pub render_enable: Option<(u64, u64)>,
    /// The current queue's predicate is being evaluated by the GPU.
    gpu_render_condition: bool,
    /// Where its counter words were compared on the GPU when it was set.
    word_condition: Option<gpu::WordOutcome>,
    stencil_values: [StencilValues; 2],
    /// The SAMPLES_PASSED counter (NVNcounterType 1) since its last reset,
    /// with ECHORA_OCCLUSION_ASSUME_VISIBLE (debugging, an approximation):
    /// occlusion counts are not measured, so each draw executed counts as
    /// one that passed samples. Without it the counter reports 0.
    pub samples_passed: u64,
    /// Root tables written by Push{Graphics,Compute}Constants: [graphics,
    /// compute] x 8 tables of 64 words (256 bytes each).
    pub roots: [Vec<[u32; 64]>; 2],
    /// Decoded raster state follows the queue across switches and replays.
    raster: gpu::RasterBindings,
    /// Decoded immutable snapshots for this queue. Buffer addresses and
    /// lengths remain live in bound_vertices.
    vertex_layout: Option<std::sync::Arc<gpu::ParsedVertexState>>,
    /// Original bindings are also available to diagnostic command dumps.
    pub state: FastMap<&'static str, Command>,
    descriptor_epoch: Option<u64>,
    /// A queue released by a guest wait can see registrations published
    /// while it was blocked.
    descriptors_after_wait: u64,
    blocked_on_wait: bool,
    /// The texture handle bound at each (NVN stage, slot), indexed for
    /// individual bindings and for gathering all handles from a stage.
    pub bound_textures: TextureBindings,
    bound_uniforms: StageBindings<BindingArgs>,
    bound_storage: StageBindings<BindingArgs>,
    /// Vertex streams have one slot namespace shared by all stages.
    bound_vertices: StageBindings<BindingArgs, 1>,
    programs: [Option<ProgramBinding>; 8],
}

#[derive(Clone, Copy, Debug)]
struct StencilValues {
    reference: u32,
    compare_mask: u32,
    write_mask: u32,
}

impl Default for StencilValues {
    fn default() -> Self {
        Self {
            reference: 0,
            compare_mask: 0xff,
            write_mask: 0xff,
        }
    }
}

/// Integer arguments needed to replay and dump a resource binding. A
/// binding never reads the original command's snapshot or captured data.
#[derive(Clone, Copy, Debug)]
struct BindingArgs {
    x: [u64; 6],
}

impl BindingArgs {
    fn from_command(command: &Command) -> Self {
        Self {
            x: *command.x.first_chunk().unwrap(),
        }
    }
}

/// These commands only replace one slot. Unlike array bindings, they
/// never depend on guest memory or captured data.
enum SlotBinding {
    Texture,
    Uniform,
    Storage,
    Vertex,
}

impl SlotBinding {
    fn decode(rest: &str) -> Option<Self> {
        match rest {
            "BindTexture" => Some(Self::Texture),
            "BindUniformBuffer" => Some(Self::Uniform),
            "BindStorageBuffer" => Some(Self::Storage),
            "BindVertexBuffer" => Some(Self::Vertex),
            _ => None,
        }
    }
}

/// Per stage and slot, the handle (x3) and the two trailing arguments
/// shown in draw dumps. Keep a single copy even for array binds.
pub type TextureBindings = StageBindings<[u64; 3]>;

const INLINE_STAGES: usize = 8;

/// Keep the texture pool invalidation counters indexed like the bindings.
#[derive(Debug, Default)]
struct StageChanges {
    stages: [u64; INLINE_STAGES],
    extended: FastMap<u64, u64>,
}

impl StageChanges {
    fn add(&mut self, stage: u64, count: u64) {
        if stage < INLINE_STAGES as u64 {
            self.stages[stage as usize] += count;
        } else {
            *self.extended.entry(stage).or_default() += count;
        }
    }

    fn count(&self, stage: u64) -> u64 {
        if stage < INLINE_STAGES as u64 {
            self.stages[stage as usize]
        } else {
            self.extended.get(&stage).copied().unwrap_or(0)
        }
    }
}

/// Resource bindings indexed by stage and slot.
#[derive(Clone, Debug)]
pub struct StageBindings<T, const N: usize = INLINE_STAGES> {
    stages: [Vec<Option<T>>; N],
    extended: BTreeMap<(u64, u64), T>,
}

impl<T, const N: usize> Default for StageBindings<T, N> {
    fn default() -> Self {
        Self {
            stages: std::array::from_fn(|_| Vec::new()),
            extended: BTreeMap::new(),
        }
    }
}

impl<T, const N: usize> StageBindings<T, N> {
    /// Match the range of cached command state keys.
    const SLOTS: u64 = 128;

    fn insert(&mut self, (stage, slot): (u64, u64), value: T) -> Option<T> {
        if slot < Self::SLOTS && stage < self.stages.len() as u64 {
            let slots = &mut self.stages[stage as usize];
            let index = slot as usize;
            if index >= slots.len() {
                slots.resize_with(index + 1, || None);
            }
            return slots[index].replace(value);
        }
        self.extended.insert((stage, slot), value)
    }

    fn get(&self, stage: u64, slot: u64) -> Option<&T> {
        if slot < Self::SLOTS && stage < self.stages.len() as u64 {
            return self.stages[stage as usize].get(slot as usize)?.as_ref();
        }
        self.extended.get(&(stage, slot))
    }

    fn iter(&self) -> impl Iterator<Item = ((u64, u64), &T)> {
        self.stages
            .iter()
            .enumerate()
            .flat_map(|(stage, slots)| {
                slots.iter().enumerate().filter_map(move |(slot, value)| {
                    Some(((stage as u64, slot as u64), value.as_ref()?))
                })
            })
            .chain(self.extended.iter().map(|(&key, value)| (key, value)))
    }
}

impl TextureBindings {
    /// Replace one consecutive run, counting only handles that changed.
    fn bind_handles(&mut self, stage: u64, first: u64, handles: &[u64]) -> u64 {
        let mut changed = 0;
        if stage < self.stages.len() as u64
            && first.saturating_add(handles.len() as u64) <= Self::SLOTS
        {
            let slots = &mut self.stages[stage as usize];
            let end = first as usize + handles.len();
            if end > slots.len() {
                slots.resize(end, None);
            }
            for (slot, &handle) in slots[first as usize..end].iter_mut().zip(handles) {
                let old = slot.replace([handle, 0, 0]);
                changed += u64::from(old.is_none_or(|args| args[0] != handle));
            }
        } else {
            for (i, &handle) in handles.iter().enumerate() {
                let old = self.insert((stage, first + i as u64), [handle, 0, 0]);
                changed += u64::from(old.is_none_or(|args| args[0] != handle));
            }
        }
        changed
    }

    fn handle(&self, stage: u64, slot: u64) -> Option<&u64> {
        self.get(stage, slot).map(|args| &args[0])
    }

    fn handles(&self, stage: u64) -> impl Iterator<Item = u64> + '_ {
        usize::try_from(stage)
            .ok()
            .and_then(|stage| self.stages.get(stage))
            .into_iter()
            .flat_map(|slots| slots.iter().flatten().map(|args| args[0]))
            .chain(
                self.extended
                    .range((stage, 0)..=(stage, u64::MAX))
                    .map(|(_, args)| args[0]),
            )
    }
}

#[derive(Clone, Copy, Debug)]
struct ProgramBinding {
    buffer: u64,
    program: u64,
    bits: u64,
}

impl RenderState {
    fn bind_program(&mut self, buffer: u64, program: u64, bits: u64) {
        let binding = ProgramBinding {
            buffer,
            program,
            bits,
        };
        for (bit, slot) in self.programs.iter_mut().enumerate() {
            if bits & (1 << bit) != 0 {
                *slot = Some(binding);
            }
        }
    }

    fn program(&self, bit: usize) -> Option<u64> {
        self.programs[bit].map(|binding| binding.program)
    }

    fn bound_programs(&self) -> impl Iterator<Item = (usize, ProgramBinding)> + '_ {
        self.programs
            .iter()
            .enumerate()
            .filter_map(|(bit, slot)| Some((bit, (*slot)?)))
    }

    fn viewport(&self) -> Option<[f32; 4]> {
        let command = self.state.get("SetViewport")?;
        if command.name == "nvnCommandBufferSetViewports" {
            let rect = command.captured.first_chunk::<4>()?;
            return Some(rect.map(|bits| f32::from_bits(bits as u32)));
        }
        Some(std::array::from_fn(|index| {
            command.x[index + 1] as i32 as f32
        }))
    }

    /// Properties captured for the latest bind of this kind, or the defaults.
    fn properties(&self, key: &str) -> &BTreeMap<String, Args> {
        static EMPTY: BTreeMap<String, Args> = BTreeMap::new();
        self.state
            .get(key)
            .and_then(|bind| bind.states.first())
            .unwrap_or(&EMPTY)
    }

    /// Bindings read through the driver's fixed 16-entry storage table.
    /// Explicit zero bindings remain present in the table.
    fn storage_table(&self, stage: usize) -> impl Iterator<Item = (usize, &BindingArgs)> {
        self.bound_storage.stages[stage]
            .iter()
            .take(16)
            .enumerate()
            .filter_map(|(slot, binding)| Some((slot, binding.as_ref()?)))
    }

    fn named_storage_bindings(&self) -> impl Iterator<Item = (&'static str, &BindingArgs)> {
        self.bound_storage.iter().map(|((stage, slot), command)| {
            (
                gpu::bind_key("BindStorageBuffer", Some(stage), slot),
                command,
            )
        })
    }

    fn named_uniform_bindings(&self) -> impl Iterator<Item = (&'static str, &BindingArgs)> {
        self.bound_uniforms.iter().map(|((stage, slot), command)| {
            (
                gpu::bind_key("BindUniformBuffer", Some(stage), slot),
                command,
            )
        })
    }

    fn vertex_buffer(&self, stream: usize) -> Option<&BindingArgs> {
        self.bound_vertices.get(0, stream as u64)
    }

    fn named_bindings(&self) -> impl Iterator<Item = (&'static str, BindingArgs)> {
        self.state
            .iter()
            .filter(|(key, _)| key.contains('/'))
            .map(|(&key, bind)| (key, BindingArgs::from_command(bind)))
            .chain(
                self.bound_vertices.iter().map(|((_, slot), &bind)| {
                    (gpu::bind_key("BindVertexBuffer", None, slot), bind)
                }),
            )
            .chain(
                self.bound_textures
                    .iter()
                    .map(|((stage, slot), &[handle, x4, x5])| {
                        (
                            gpu::bind_key("BindTexture", Some(stage), slot),
                            BindingArgs {
                                x: [0, stage, slot, handle, x4, x5],
                            },
                        )
                    }),
            )
            .chain(
                self.named_uniform_bindings()
                    .chain(self.named_storage_bindings())
                    .map(|(key, bind)| (key, *bind)),
            )
    }
}

/// Recorded commands that only change render state (SetRenderTargets,
/// SetScissor and ClearColor have their own host execution). They execute by
/// updating `RenderState::state`.
/// ECHORA_LIST_LOG (debugging): a list's first vertex buffer bind of 64 KiB
/// or more (slot, address, size), which marks the lists worth following.
fn big_vertex_bind(commands: &[Command]) -> Option<(u64, u64, u64)> {
    commands
        .iter()
        .find(|command| {
            command.name == "nvnCommandBufferBindVertexBuffer" && command.x[3] >= 0x1_0000
        })
        .map(|command| (command.x[1], command.x[2], command.x[3]))
}

impl CommandLists {
    /// The kept lists by the command buffer that recorded them (the 16 that
    /// hold the most captured bytes): lists, commands, captured bytes.
    fn kept_lists_by_buffer(&self) -> Vec<(String, u64, u64, u64)> {
        let mut by: BTreeMap<u64, (u64, u64, u64)> = BTreeMap::new();
        for (handle, list) in &self.command_lists {
            let buffer = self.list_recorders.get(handle).copied().unwrap_or(0);
            let entry = by.entry(buffer).or_default();
            entry.0 += 1;
            entry.1 += list.commands.len() as u64;
            entry.2 += list
                .commands
                .iter()
                .map(|command| (command.captured.len() * 8) as u64)
                .sum::<u64>();
        }
        let mut rows: Vec<_> = by
            .into_iter()
            .map(|(buffer, (lists, commands, bytes))| {
                (format!("{buffer:#x}"), lists, commands, bytes)
            })
            .collect();
        rows.sort_by_key(|row| std::cmp::Reverse(row.3));
        rows.truncate(16);
        rows
    }
}

impl Nvn {
    /// ECHORA_CAPTURE_FRAME (debugging): with the captured frame's work
    /// done, replay it on request until asked to go on. The directory
    /// (ECHORA_REPLAY_DIR, default ~/.cache/echora/replay) takes requests
    /// as `request-<name>.env`, one `NAME=VALUE` switch per line (`NAME=`
    /// alone unsets it); each replays the frame's commands from the render
    /// state it began with, under those switches, writes the presented
    /// image as `replay-<name>.png` and renames the request `done-<name>.env`.
    /// A `quit` file ends interactive replay. ECHORA_REPLAY_BATCH=1 runs
    /// prequeued requests and returns to the guest when the directory is
    /// drained. Guest memory stays at the end of the captured frame.
    fn replay_captured_frame(&mut self, core: &mut Guest, texture: u64) -> Result<(), String> {
        let Some(capture) = self.frame_capture.take() else {
            return Ok(());
        };
        let directory = debug_var_os("ECHORA_REPLAY_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|home| std::path::Path::new(&home).join(".cache/echora/replay"))
            })
            .ok_or("no replay directory")?;
        std::fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
        let _ = std::fs::remove_file(directory.join("quit"));
        let batch = debug_var_os("ECHORA_REPLAY_BATCH").is_some_and(|value| value == "1");
        if batch
            && self.gpu.is_some()
            && debug_var_os("ECHORA_REPLAY_NO_IMAGE").is_none()
            && let Some(image) = self.gpu_read_back(texture)?
        {
            let original = directory.join(format!("original-{}.png", self.presented_frames));
            std::fs::write(&original, image.png())
                .map_err(|error| format!("writing {}: {error}", original.display()))?;
        }
        std::fs::write(
            directory.join("ready"),
            format!(
                "present {} commands {}\n",
                self.presented_frames,
                capture.commands.len()
            ),
        )
        .map_err(|error| error.to_string())?;
        eprintln!(
            "replay ready: present {} with {} commands in {}",
            self.presented_frames,
            capture.commands.len(),
            directory.display()
        );
        let result = self.process_replay_requests(core, texture, &capture, &directory, batch);
        let _ = std::fs::remove_file(directory.join("ready"));
        result
    }

    fn process_replay_requests(
        &mut self,
        core: &mut Guest,
        texture: u64,
        capture: &FrameCapture,
        directory: &std::path::Path,
        batch: bool,
    ) -> Result<(), String> {
        loop {
            if directory.join("quit").exists() {
                break;
            }
            let mut requests: Vec<std::path::PathBuf> = std::fs::read_dir(directory)
                .map_err(|error| error.to_string())?
                .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                .filter(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| name.starts_with("request-") && name.ends_with(".env"))
                })
                .collect();
            requests.sort();
            let Some(request) = requests.first().cloned() else {
                if batch {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
                continue;
            };
            let name = request
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("request")
                .trim_start_matches("request-")
                .to_string();
            let text = std::fs::read_to_string(&request)
                .map_err(|error| format!("reading {}: {error}", request.display()))?;
            let switches: HashMap<String, Option<String>> = text
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .filter_map(|line| {
                    let (name, value) = line.split_once('=')?;
                    Some((
                        name.trim().to_string(),
                        (!value.is_empty()).then(|| value.to_string()),
                    ))
                })
                .collect();
            set_debug_overrides(Some(switches));
            eprintln!("replay {name} begins");
            let draws_before = self.gpu_draw_count();
            let started = std::time::Instant::now();
            let failed = self.replay_frame_commands(capture, core).err();
            let replayed = started.elapsed();
            let image = (|| {
                let Some(backend) = self.gpu() else {
                    return Ok(None);
                };
                backend.renderer.flush()?;
                let finished = started.elapsed();
                // The replay's times, for comparing builds on one frame:
                // its commands, and those with the GPU's work finished.
                std::fs::write(
                    directory.join(format!("replay-{name}.txt")),
                    format!(
                        "commands_us {} finished_us {} draws {}\n",
                        replayed.as_micros(),
                        finished.as_micros(),
                        self.gpu_draw_count() - draws_before
                    ),
                )
                .map_err(|error| format!("writing replay-{name}.txt: {error}"))?;
                if debug_var_os("ECHORA_REPLAY_NO_IMAGE").is_some() {
                    Ok(None)
                } else {
                    self.gpu_read_back(texture)
                }
            })();
            set_debug_overrides(None);
            if batch && let Some(error) = &failed {
                return Err(format!("replay {name}: {error}"));
            }
            if let Some(image) = image? {
                std::fs::write(directory.join(format!("replay-{name}.png")), image.png())
                    .map_err(|error| format!("writing replay-{name}.png: {error}"))?;
            }
            eprintln!(
                "replay {name} ends{}",
                failed
                    .as_ref()
                    .map_or(String::new(), |failed| format!(": {failed}"))
            );
            std::fs::rename(&request, directory.join(format!("done-{name}.env")))
                .map_err(|error| format!("finishing replay {name}: {error}"))?;
        }
        Ok(())
    }

    fn replay_frame_commands(
        &mut self,
        capture: &FrameCapture,
        core: &mut Guest,
    ) -> Result<(), String> {
        // The capture contains flattened commands executed before the
        // present. Other live queue work belongs to the running game.
        let pending = std::mem::take(&mut self.pending);
        let budget = self.replay_budget.take();
        let paused = self.replay_paused;
        let render = std::mem::replace(&mut self.render, capture.render.clone());
        let queue_render = std::mem::replace(&mut self.queue_render, capture.queue_render.clone());
        let render_queue = std::mem::replace(&mut self.render_queue, capture.render_queue);
        self.replaying = true;
        self.bump_binding_serial("stat: binding serial by a restored capture");
        let result = (|| {
            self.restore_render_condition(core)?;
            for (queue, epoch, command) in &capture.commands {
                if let Some(queue) = *queue {
                    self.switch_render_queue(queue, core)?;
                }
                self.select_descriptors(*epoch);
                self.execute(command, core)
                    .map_err(|trap| format!("{} failed: {trap:?}", command.name))?;
            }
            self.drain_queues(core)
                .map_err(|trap| format!("queued work failed: {trap:?}"))
        })();
        self.replaying = false;
        self.render = render;
        self.queue_render = queue_render;
        self.render_queue = render_queue;
        self.pending = pending;
        self.replay_budget = budget;
        self.replay_paused = paused;
        self.bump_binding_serial("stat: binding serial after a replay");
        let restored = self.restore_render_condition(core);
        result.and(restored)
    }
}

impl CommandLists {
    fn publish(
        &mut self,
        this: u64,
        place: Option<u64>,
        commands: Vec<Command>,
        logged_present: Option<u64>,
    ) -> (u64, Option<std::sync::Arc<Vec<Command>>>) {
        self.next_command_handle += 1;
        let handle = 0x4e56_0000_0000_0000
            | place.map_or(self.next_command_handle, |place| {
                0x8000_0000_0000 | (place & 0x7fff_ffff_ffff)
            });
        // The recorder needs only the handle. Clone a reference for the
        // NVN path's diagnostics before any trimming can archive the list.
        let retain = |list: &CommandList| logged_present.map(|_| list.commands.clone());
        self.list_recorders.insert(handle, this);
        self.command_list_clock += 1;
        self.command_list_commands += commands.len();
        let commands = match self.command_lists.entry(handle) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                let list = entry.get_mut();
                self.command_list_commands -= list.commands.len();
                self.command_list_use.unlink(list.position);
                list.small = commands.len() <= SMALL_COMMAND_LIST;
                list.submissions = 0;
                // A queued submission must keep its original commands.
                // Only recycle an unshared, cheap-to-drop allocation.
                if plain_list(&list.commands)
                    && let Some(slot) = std::sync::Arc::get_mut(&mut list.commands)
                {
                    *slot = commands;
                } else {
                    release_list(std::mem::replace(
                        &mut list.commands,
                        std::sync::Arc::new(commands),
                    ));
                }
                self.command_list_use.append(list, self.command_list_clock);
                retain(list)
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                self.archived_lists.remove(&handle);
                let list = self
                    .command_list_use
                    .record(handle, commands, self.command_list_clock);
                retain(entry.insert(list))
            }
        };
        self.trim_command_lists(
            COMMAND_LIST_LIMIT,
            command_limit(),
            logged_present.unwrap_or(0),
        );
        (handle, commands)
    }

    /// A list run again (submitted or called): most recently used, and
    /// counted as reused (the resource cap's second chance).
    fn use_command_list(
        &mut self,
        handle: u64,
        present: u64,
    ) -> Option<std::sync::Arc<Vec<Command>>> {
        let Some(list) = self.command_lists.get_mut(&handle) else {
            return self.restore_command_list(handle, present);
        };
        list.submissions = list.submissions.saturating_add(1);
        self.command_list_clock += 1;
        self.command_list_use.touch(list, self.command_list_clock);
        Some(list.commands.clone())
    }

    #[cold]
    fn restore_command_list(
        &mut self,
        handle: u64,
        present: u64,
    ) -> Option<std::sync::Arc<Vec<Command>>> {
        let commands = self.archived_lists.remove(&handle)?.unpack();
        self.command_list_commands += commands.len();
        self.restored_command_lists += 1;
        self.command_list_clock += 1;
        let mut list = self
            .command_list_use
            .record(handle, commands, self.command_list_clock);
        list.submissions = 1;
        let commands = list.commands.clone();
        self.command_lists.insert(handle, list);
        // Restores alone (a scene that records nothing new) would grow the
        // lists past the cap for good. They are trimmed at twice the cap,
        // so lists used every frame are not archived and restored in turn;
        // the one just used is the newest and stays (the caller holds its
        // commands either way).
        self.trim_command_lists(2 * COMMAND_LIST_LIMIT, 2 * command_limit(), present);
        Some(commands)
    }

    fn remove_command_list(&mut self, handle: u64) -> Option<CommandList> {
        let list = self.command_lists.remove(&handle)?;
        self.command_list_use.unlink(list.position);
        self.command_list_use.free.push(list.position);
        self.command_list_commands -= list.commands.len();
        Some(list)
    }

    fn trim_command_lists(&mut self, list_limit: usize, command_limit: usize, present: u64) {
        // With too many commands, long lists are the most useful to
        // archive. When short lists alone exceed the budget, archive the
        // least recently used ones too. Exceeding the handle count limit
        // instead considers lists of every size in their use order.
        while self.command_lists.len() > list_limit || self.command_list_commands > command_limit {
            let prefer_large = self.command_lists.len() <= list_limit;
            let Some(oldest) = self.command_list_use.oldest(prefer_large) else {
                break;
            };
            let list = self
                .command_lists
                .get_mut(&oldest)
                .expect("live eviction entry");
            if list.submissions > 1 {
                list.submissions = 1;
                self.command_list_clock += 1;
                self.command_list_use.touch(list, self.command_list_clock);
                continue;
            }
            let list = self.remove_command_list(oldest).unwrap().commands;
            self.capped_command_lists += 1;
            if debug_var_os("ECHORA_LIST_LOG").is_some()
                && let Some(bind) = big_vertex_bind(&list)
            {
                eprintln!("list archived present {present} handle {oldest:#x} bind {bind:x?}");
            }
            self.archived_lists
                .insert(oldest, ArchivedList::pack(&list));
            release_list(list);
        }
    }
}

impl Nvn {
    /// The replay queue's device depth mode (nvnDeviceSetDepthMode).
    /// NVN defaults to 0 (NEAR_IS_MINUS_W) until the application sets one.
    pub(crate) fn depth_mode(&self) -> u64 {
        let device = self
            .render_queue
            .and_then(|queue| self.objects.get(&queue))
            .filter(|object| object.kind == "Queue")
            .and_then(|queue| queue.builder.get("Device"))
            .and_then(|device| self.objects.get(&device.x[0]))
            .filter(|object| object.kind == "Device");
        device
            .or_else(|| self.objects.values().find(|object| object.kind == "Device"))
            .and_then(|device| device.state.get("DepthMode"))
            .map_or(0, |args| args.x[0])
    }

    /// Count an unavailable command handle. ECHORA_STALE_LOG=<present>
    /// also prints each handle and its call site from that present onward.
    #[cold]
    fn note_stale(count: &mut u64, present: u64, handle: u64, place: &str) {
        *count += 1;
        if let Ok(from) = debug_var("ECHORA_STALE_LOG")
            && from.parse::<u64>().is_ok_and(|from| present >= from)
        {
            eprintln!("stale list present {present} {place} {handle:#x}");
        }
    }
}

fn is_state_command(rest: &str) -> bool {
    const PREFIXES: &[&str] = &["Set", "Bind", "Push", "Pop", "Insert", "Enable"];
    const OTHERS: &[&str] = &["Barrier", "ShadingRateImagePalette", "OverrideSubtileSize"];
    PREFIXES.iter().any(|prefix| rest.starts_with(prefix)) || OTHERS.contains(&rest)
}

/// Commands that produce GPU work. Without a host rasterizer they stop by
/// name, unless ECHORA_NVN_SKIP_WORK is set: then they are counted and
/// skipped, so CPU-side progress can continue past them. A skipped command
/// leaves its targets unchanged; frames rendered that way are incomplete.
fn is_work_command(rest: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "Draw",
        "MultiDraw",
        "Dispatch",
        "Copy",
        "Clear",
        "Downsample",
        "TiledDownsample",
        "Resolve",
        "Discard",
        "Build",
        "Compact",
        "Relocate",
        "EvaluateDlss",
        "ComputeDirty",
        "UpdateUniformBuffer",
        "ReportCounter",
        "ReportValue",
        "ResetCounter",
        "SaveZCull",
        "RestoreZCull",
    ];
    PREFIXES.iter().any(|prefix| rest.starts_with(prefix))
}

/// Limits on command lists kept ready for replay. Lists moved out of
/// this cache retain their captured state in a compact representation.
const COMMAND_LIST_LIMIT: usize = 262_144;
const COMMAND_LIMIT: usize = 400_000;

fn command_limit() -> usize {
    static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        parse_command_limit(
            debug_env()
                .get("ECHORA_COMMAND_LIMIT")
                .and_then(|value| value.to_str()),
        )
    })
}

fn parse_command_limit(value: Option<&str>) -> usize {
    value
        .and_then(|value| value.parse().ok())
        .filter(|count| (1..=1_600_000).contains(count))
        .unwrap_or(COMMAND_LIMIT)
}

/// Lists of at most this many commands are not dropped for the command cap.
const SMALL_COMMAND_LIST: usize = 16;

/// Command-buffer management calls (everything else on a recording command
/// buffer is recorded).
const COMMAND_BUFFER_MANAGEMENT: &[&str] = &[
    "Initialize",
    "Finalize",
    "AddCommandMemory",
    "AddControlMemory",
    "BeginRecording",
    "EndRecording",
    "GetCommandMemoryUsed",
    "GetControlMemoryUsed",
    "GetCommandMemorySize",
    "GetControlMemorySize",
    "GetCommandMemoryFree",
    "GetControlMemoryFree",
    "SetMemoryCallback",
    "SetMemoryCallbackData",
    "GetMemoryCallback",
    "GetMemoryCallbackData",
    "SetCommandMemoryCallbackEnabled",
    "SetControlMemoryCallbackEnabled",
    "IsRecording",
    "SetDebugLabel",
    "SetRecordingMode",
    "SetCopyRowStride",
    "GetCopyRowStride",
    "SetCopyImageStride",
    "GetCopyImageStride",
];

const COPY_STRIDE_KEYS: [&str; 2] = ["CopyRowStride", "CopyImageStride"];

/// Command buffer memory the host counts as used (GetCommandMemoryUsed,
/// GetControlMemoryUsed): per recorded command, and per non-empty list for
/// its handle. Host lists do not live in that memory, but the application
/// reads a list with no used memory as empty and never submits it (main
/// 0x7100666970 keeps that flag beside each worker list's handle).
const COMMAND_MEMORY_PER_COMMAND: u64 = 16;
const CONTROL_MEMORY_PER_LIST: u64 = 16;

/// First GPU virtual address handed to a memory pool, and pool alignment.
const GPU_ADDRESS_BASE: u64 = 0x10_0000_0000;
const GPU_ADDRESS_ALIGNMENT: u64 = 0x10000;
const PROGRAM_STAGE_KEYS: [&str; 6] = ["Stage0", "Stage1", "Stage2", "Stage3", "Stage4", "Stage5"];

/// Directly index common pool slots. Allocate only populated blocks and
/// keep high indices in a map so the directory needs at most 2,048 slots.
#[derive(Debug, Default)]
struct TextureDescriptors {
    blocks: Vec<Option<Box<[Option<Args>; 32]>>>,
    high: FastMap<u32, Args>,
}

impl TextureDescriptors {
    fn get(&self, id: u32) -> Option<&Args> {
        if id > u16::MAX as u32 {
            return self.high.get(&id);
        }
        let block = self.blocks.get(id as usize / 32)?.as_ref()?;
        block[id as usize % 32].as_ref()
    }

    fn insert(&mut self, id: u32, entry: Args) -> Option<Args> {
        if id > u16::MAX as u32 {
            return self.high.insert(id, entry);
        }
        let index = id as usize / 32;
        if index >= self.blocks.len() {
            self.blocks.resize_with(index + 1, || None);
        }
        let block = self.blocks[index].get_or_insert_with(|| Box::new([None; 32]));
        block[id as usize % 32].replace(entry)
    }
}

/// Raw argument registers after the object pointer (X1..X4, V0..V1 low 64
/// bits). Setters store them; matching getters return the first of each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
pub struct Args {
    pub x: [u64; 4],
    pub v: [u64; 2],
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Bag {
    pub kind: String,
    pub props: BTreeMap<String, Args>,
}

/// Builder and state bags by guest address, shared with workers that
/// record command buffers without the NVN state's lock (see `Recorder`).
type Bags = std::sync::Arc<BagShards>;

/// The bags in shards by address: state setters on several guest threads
/// lock only the shard of the structure they set.
#[derive(Debug, Default)]
pub struct BagShards([std::sync::RwLock<BTreeMap<u64, Bag>>; 16]);

impl BagShards {
    /// The shard holding the bag at `address`.
    fn at(&self, address: u64) -> &std::sync::RwLock<BTreeMap<u64, Bag>> {
        let mixed = (address >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        &self.0[(mixed >> 60) as usize]
    }

    /// How many bags there are.
    fn len(&self) -> usize {
        self.0.iter().map(|shard| read_shared(shard).len()).sum()
    }

    /// The first `count` bags of `kind` at `base` or above, by address
    /// (each shard's first `count`, merged).
    fn kind_from(&self, base: u64, kind: &str, count: usize) -> Vec<(u64, Bag)> {
        // The shards in address order together, stopping at the `count`th
        // match, as one map's `range(base..)` would.
        let guards: Vec<_> = self.0.iter().map(read_shared).collect();
        let mut cursors: Vec<_> = guards
            .iter()
            .map(|shard| shard.range(base..).peekable())
            .collect();
        let mut found = Vec::new();
        while found.len() < count {
            let Some(next) = cursors
                .iter_mut()
                .enumerate()
                .filter_map(|(index, cursor)| cursor.peek().map(|(address, _)| (**address, index)))
                .min()
                .map(|(_, index)| index)
            else {
                break;
            };
            let (address, bag) = cursors[next].next().unwrap();
            if bag.kind == kind {
                found.push((*address, bag.clone()));
            }
        }
        found
    }
}

/// A recording command buffer's commands, and the command memory they use
/// that its object does not count yet (its management calls fold it in).
#[derive(Debug, Default)]
pub struct Recording {
    commands: Vec<Command>,
    command_memory: u64,
    /// Control chunk address and used bytes when recording began.
    control_start: (u64, u64),
    copy_strides: [u64; 2],
}

/// One kind of a command buffer's memory (command or control) as its
/// management calls track it: the last chunk added, its size and the
/// amount the host counts as used. None until first set, as the object
/// properties these were kept as before.
#[derive(Clone, Copy, Debug, Default)]
struct CommandMemory {
    /// AddCommandMemory's (pool, offset, size, 0) or AddControlMemory's
    /// (address, size, 0, 0).
    chunk: Option<[u64; 4]>,
    size: Option<u64>,
    used: Option<u64>,
}

impl CommandMemory {
    /// Count `bytes` as used, up to the memory added.
    fn use_bytes(&mut self, bytes: u64) {
        let size = self.size.unwrap_or(0);
        self.used = Some((self.used.unwrap_or(0) + bytes).min(size));
    }
}

/// An initialized command buffer's own state: its memory, callbacks,
/// recording mode and copy strides. It lives apart from the NVN state,
/// each buffer behind its own lock, so the game's management calls on its
/// many command buffers (AddCommandMemory, BeginRecording, the used-memory
/// queries...) run on any worker without the NVN state's lock, which the
/// replay holds. EndRecording publishes through the command-list registry.
#[derive(Debug, Default)]
pub struct CommandBufferObject {
    /// Command memory, then control memory.
    memory: [CommandMemory; 2],
    /// Callback and callback data are set on most short-lived buffers.
    callbacks: [Option<Args>; 2],
    properties: BTreeMap<&'static str, Args>,
    /// SetCopyRowStride's and SetCopyImageStride's arguments.
    copy_strides: [Option<Args>; 2],
    /// Present only between BeginRecording and EndRecording. Commands
    /// and management calls serialize on this buffer's own lock.
    recording: Option<Recording>,
    /// Set by Finalize: a handle to it someone still holds is stale.
    finalized: bool,
}

impl CommandBufferObject {
    /// Account for commands since the last management call before reading
    /// or replacing the current chunk.
    fn fold(&mut self) {
        if let Some(recording) = &mut self.recording {
            let used = std::mem::take(&mut recording.command_memory);
            if used != 0 {
                self.memory[0].use_bytes(used);
            }
        }
    }

    /// The value its generic getter (nvnCommandBufferGet<Prop>) returns for
    /// `property`, under the names it had as an object property.
    fn property(&self, property: &str) -> Option<Args> {
        let word = |value: u64| Args {
            x: [value, 0, 0, 0],
            v: [0; 2],
        };
        for (index, key) in ["CommandMemory", "ControlMemory"].into_iter().enumerate() {
            let memory = &self.memory[index];
            if let Some(suffix) = property.strip_prefix(key) {
                return match suffix {
                    "" => memory.size.map(word),
                    "Chunk" => memory.chunk.map(|x| Args { x, v: [0; 2] }),
                    "Used" => memory.used.map(word),
                    _ => self.properties.get(property).copied(),
                };
            }
        }
        if let Some(slot) = COPY_STRIDE_KEYS.iter().position(|key| *key == property) {
            return self.copy_strides[slot];
        }
        match property {
            "MemoryCallback" => self.callbacks[0],
            "MemoryCallbackData" => self.callbacks[1],
            _ => self.properties.get(property).copied(),
        }
    }
}

type CommandBufferEntry = std::sync::Arc<std::sync::Mutex<CommandBufferObject>>;
/// Initialized command buffers by guest address.
type CommandBufferMap = std::sync::RwLock<FastMap<u64, CommandBufferEntry>>;
type CommandBuffers = std::sync::Arc<CommandBufferMap>;

/// What the command buffer objects and the registry let a
/// management call see: the parts of the NVN state that
/// `command_buffer_call` needs, all shared.
#[derive(Clone, Copy)]
struct CommandBufferState<'a> {
    buffers: &'a CommandBufferMap,
    registry: &'a std::sync::RwLock<Registry>,
}

/// Command buffer management calls `command_buffer_call` makes without
/// the NVN state. EndRecording also needs the command-list registry.
fn command_buffer_unlocked(rest: &str) -> bool {
    COMMAND_BUFFER_MANAGEMENT.contains(&rest) && rest != "EndRecording"
}

impl CommandBufferState<'_> {
    /// Publish before releasing the buffer so a new recording at the same
    /// control address cannot overtake this one. The registry never takes
    /// buffer or renderer locks.
    fn end_recording(
        &self,
        this: u64,
        lists: &SharedCommandLists,
        logged_present: Option<u64>,
    ) -> Result<(u64, Option<std::sync::Arc<Vec<Command>>>), String> {
        // Recording needs an initialized buffer (Finalize ends it).
        let buffer = self
            .buffer(this)
            .map_err(|_| "command buffer is not recording")?;
        let mut object = CommandBufferState::live(&buffer, this)?;
        object.fold();
        let recording = object
            .recording
            .take()
            .ok_or("command buffer is not recording")?;
        let commands = recording.commands;
        let (start_chunk, start_used) = recording.control_start;
        if !commands.is_empty() {
            object.memory[1].use_bytes(CONTROL_MEMORY_PER_LIST);
        }
        // NVN's handle is the list's place in control memory: a list
        // recorded at the same place later has the same handle, and
        // a stored handle runs whatever was recorded there last.
        // The place is the control chunk's address plus the amount
        // used when the recording began (from the chunk's start when
        // memory was added during it), by the host's used amounts,
        // which are the ones the application allocates by.
        let control_chunk = object.memory[1].chunk.map_or(0, |chunk| chunk[0]);
        let place = if control_chunk == 0 {
            None
        } else if start_chunk == control_chunk {
            Some(control_chunk + start_used)
        } else {
            Some(control_chunk)
        };
        let mut lists = lists.lock();
        // Only calls made through the NVN state supply a frame for logging.
        if logged_present.is_none() {
            lists.recorder_publications += 1;
        }
        Ok(lists.publish(this, place, commands, logged_present))
    }

    /// The command buffer at `address`, if initialized.
    /// Lock command buffer `buffer` at `address` for a management call:
    /// refused once a Finalize on another thread has retired it (between
    /// `buffer` and this lock), so no call acts on a dead buffer.
    fn live<'b>(
        buffer: &'b CommandBufferEntry,
        address: u64,
    ) -> Result<std::sync::MutexGuard<'b, CommandBufferObject>, String> {
        let object = lock_shared(buffer);
        if object.finalized {
            return Err(format!("CommandBuffer {address:#x} is not initialized"));
        }
        Ok(object)
    }

    fn buffer(&self, address: u64) -> Result<CommandBufferEntry, String> {
        read_shared(self.buffers)
            .get(&address)
            .cloned()
            .ok_or_else(|| format!("CommandBuffer {address:#x} is not initialized"))
    }
}

/// Make command buffer management call `name` (nvnCommandBuffer<rest>,
/// one `command_buffer_unlocked` names, or a generic getter) on the shared
/// command buffer state, as the NVN state made it when command buffers
/// were its objects: the same results, errors and recordings. Ok(false)
/// when it is no such call, or a getter finds nothing (the caller then
/// goes on as `Nvn::call` does).
fn command_buffer_call(
    state: CommandBufferState<'_>,
    name: &str,
    rest: &str,
    core: &mut Guest,
) -> Result<bool, Trap> {
    let invalid = |message: String| Trap::InvalidState {
        message: format!("{name}: {message}"),
    };
    let x = core.cpu.regs;
    let this = x[0];
    // As `Nvn::call_inner` refuses it for every object call.
    if this == 0 {
        return Err(invalid("null object".into()));
    }
    let args = Args {
        x: [x[1], x[2], x[3], x[4]],
        v: [core.cpu.vectors[0] as u64, core.cpu.vectors[1] as u64],
    };
    match rest {
        // nvnCommandBufferInitialize(NVNcommandBuffer*, NVNdevice*) ->
        // NVNboolean. Host command buffers record calls, not GPU words, so
        // the command and control memory the application adds is tracked
        // for its size queries but never consumed.
        "Initialize" => {
            {
                let registry = read_shared(state.registry);
                if registry.objects.get(&x[1]) != Some(&"Device") {
                    return Err(invalid(format!("Device {:#x} is not initialized", x[1])));
                }
                // Checked again below under the map's lock: objects of other
                // kinds are initialized under the NVN state's lock only.
                if registry.objects.contains_key(&this) {
                    return Err(invalid(format!(
                        "CommandBuffer {this:#x} is already initialized"
                    )));
                }
            }
            let mut buffers = write_shared(state.buffers);
            let std::collections::hash_map::Entry::Vacant(slot) = buffers.entry(this) else {
                return Err(invalid(format!(
                    "CommandBuffer {this:#x} is already initialized"
                )));
            };
            // Claimed in the registry with the map locked, so an object of
            // another kind initialized meanwhile is seen by one of the two.
            {
                let mut registry = write_shared(state.registry);
                if registry.objects.contains_key(&this) {
                    return Err(invalid(format!(
                        "CommandBuffer {this:#x} is already initialized"
                    )));
                }
                registry.objects.insert(this, "CommandBuffer");
            }
            slot.insert(Default::default());
            core.cpu.regs[0] = 1;
            Ok(true)
        }
        "Finalize" => {
            // Retired, marked and unregistered with the map locked (the
            // order Initialize takes them in), so an Initialize at this
            // address after it sees it gone everywhere.
            let mut buffers = write_shared(state.buffers);
            let buffer = buffers
                .remove(&this)
                .ok_or_else(|| invalid(format!("CommandBuffer {this:#x} is not initialized")))?;
            {
                let mut object = lock_shared(&buffer);
                object.finalized = true;
                object.recording = None;
            }
            write_shared(state.registry).objects.remove(&this);
            Ok(true)
        }
        // AddCommandMemory(cmd, pool, offset, size) and
        // AddControlMemory(cmd, void* memory, size).
        "AddCommandMemory" | "AddControlMemory" => {
            let buffer = state.buffer(this).map_err(invalid)?;
            let (slot, size, chunk) = if rest == "AddCommandMemory" {
                if read_shared(state.registry).objects.get(&x[1]) != Some(&"MemoryPool") {
                    return Err(invalid(format!(
                        "MemoryPool {:#x} is not initialized",
                        x[1]
                    )));
                }
                (0, x[3], [x[1], x[2], x[3], 0])
            } else {
                (1, x[2], [x[1], x[2], 0, 0])
            };
            let mut object = CommandBufferState::live(&buffer, this).map_err(invalid)?;
            object.fold();
            // Lists recorded into memory this overlaps are kept: the
            // application calls lists whose memory the host's model says it
            // added again (the host's used amounts are not the driver's, so
            // the model cannot say what the GPU would read). A list keeps
            // its commands until it is finalized or the resource cap drops
            // it.
            let memory = &mut object.memory[slot];
            memory.chunk = Some(chunk);
            memory.size = Some(size);
            // New memory starts unused.
            memory.used = None;
            Ok(true)
        }
        "GetCommandMemorySize"
        | "GetControlMemorySize"
        | "GetCommandMemoryFree"
        | "GetControlMemoryFree"
        | "GetCommandMemoryUsed"
        | "GetControlMemoryUsed" => {
            let buffer = state.buffer(this).map_err(invalid)?;
            let mut object = CommandBufferState::live(&buffer, this).map_err(invalid)?;
            object.fold();
            let memory = object.memory[usize::from(rest.starts_with("GetControl"))];
            let size = memory.size.unwrap_or(0);
            let used = memory.used.unwrap_or(0);
            core.cpu.regs[0] = if rest.ends_with("Used") {
                used
            } else if rest.ends_with("Free") {
                size - used
            } else {
                size
            };
            Ok(true)
        }
        // Memory callbacks are recorded; the host never runs out of command
        // memory, so they are never invoked.
        "SetMemoryCallback"
        | "SetMemoryCallbackData"
        | "SetCommandMemoryCallbackEnabled"
        | "SetControlMemoryCallbackEnabled"
        | "SetDebugLabel"
        // SetRecordingMode(cmd, mode): how the driver writes command memory
        // (inferred). Host command buffers record calls either way.
        | "SetRecordingMode" => {
            let buffer = state.buffer(this).map_err(invalid)?;
            let mut object = CommandBufferState::live(&buffer, this).map_err(invalid)?;
            object.fold();
            match rest {
                "SetMemoryCallback" => object.callbacks[0] = Some(args),
                "SetMemoryCallbackData" => object.callbacks[1] = Some(args),
                _ => {
                    let property = intern(&rest["Set".len()..]);
                    object.properties.insert(property, args);
                }
            }
            Ok(true)
        }
        // Copy strides belong to the command buffer. Both copies snapshot
        // them while recording, without emitting a setter.
        "SetCopyRowStride" | "SetCopyImageStride" | "GetCopyRowStride" | "GetCopyImageStride" => {
            let slot = usize::from(rest.ends_with("ImageStride"));
            let buffer = state.buffer(this).map_err(invalid)?;
            let mut object = CommandBufferState::live(&buffer, this).map_err(invalid)?;
            object.fold();
            if rest.starts_with("Get") {
                core.cpu.regs[0] = object.copy_strides[slot].map_or(0, |stride| stride.x[0]);
            } else {
                object.copy_strides[slot] = Some(args);
                if let Some(recording) = &mut object.recording {
                    recording.copy_strides[slot] = x[1];
                }
            }
            Ok(true)
        }
        "BeginRecording" => {
            let buffer = state.buffer(this).map_err(invalid)?;
            let mut object = CommandBufferState::live(&buffer, this).map_err(invalid)?;
            let control = object.memory[1];
            let control_start = (
                control.chunk.map_or(0, |chunk| chunk[0]),
                control.used.unwrap_or(0),
            );
            let copy_strides = object
                .copy_strides
                .map(|stride| stride.map_or(0, |stride| stride.x[0]));
            if object.recording.is_some() {
                return Err(invalid("command buffer is already recording".into()));
            }
            object.recording = Some(Recording {
                control_start,
                copy_strides,
                ..Recording::default()
            });
            Ok(true)
        }
        "IsRecording" => {
            let buffer = state.buffer(this).map_err(invalid)?;
            let object = CommandBufferState::live(&buffer, this).map_err(invalid)?;
            core.cpu.regs[0] = u64::from(object.recording.is_some());
            Ok(true)
        }
        // Generic getters: what the matching setter stored.
        _ => {
            let Some(property) = rest.strip_prefix("Get") else {
                return Ok(false);
            };
            let Some(buffer) = read_shared(state.buffers).get(&this).cloned() else {
                return Ok(false);
            };
            let mut object = CommandBufferState::live(&buffer, this).map_err(invalid)?;
            object.fold();
            let Some(value) = object.property(property) else {
                return Ok(false);
            };
            core.cpu.regs[0] = value.x[0];
            core.cpu.vectors[0] = u128::from(value.v[0]);
            Ok(true)
        }
    }
}

fn read_shared<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    lock.read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn write_shared<T>(lock: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn lock_shared<T>(lock: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    lock.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Records calls on recording command buffers without the NVN state's
/// lock: the game records command buffers on several cores at once, and
/// recording needs only the buffer's own recording and the bags it reads.
/// Finished lists are published before the handle is returned to the guest.
#[derive(Clone, Debug)]
pub struct Recorder {
    lists: SharedCommandLists,
    bags: Bags,
    command_buffers: CommandBuffers,
    registry: SharedRegistry,
}

/// What the hottest object calls read (device checks, texture handles, a
/// pool's flags and addresses, buffers, event addresses), kept apart from
/// the NVN state so workers make those calls without its lock: none of them
/// is read by command replay. Pools, devices and events are added and
/// removed by their calls under the NVN state's lock. Buffer and sampler
/// objects live here. Registration copies sampler properties into the
/// descriptor pool under the NVN lock, so replay never reads this map.
#[derive(Debug, Default)]
pub struct Registry {
    devices: FastSet<u64>,
    /// The kind of each initialized object by guest address, command
    /// buffers included: command buffers are initialized without the NVN
    /// state (`command_buffer_call`), so both check an address here.
    objects: FastMap<u64, &'static str>,
    pools: FastMap<u64, RegisteredPool>,
    buffers: FastMap<u64, RegisteredBuffer>,
    samplers: FastMap<u64, Object>,
    /// Each event's guest address (its u32), by event object.
    events: FastMap<u64, u64>,
    /// Sync objects not signaled (a zero-timeout wait on one times out).
    unsignaled: FastSet<u64>,
    /// Signaled syncs and the GPU submission serial that held the work
    /// before their fence.
    signaled: FastMap<u64, u64>,
    /// The renderer's completed submission serial (see `Renderer::wait_for`).
    completed: Option<std::sync::Arc<std::sync::atomic::AtomicU64>>,
    /// GPU results are waiting to be stored in guest memory at a CPU wait
    /// (pending dispatch reads, in-place writes, uncached pools' GPU
    /// writes): a CPU wait then needs the NVN state.
    resolve_pending: bool,
    /// A replay stopped after a piece with work left (`Nvn::replay_paused`):
    /// polls of syncs and events go to the NVN state, whose calls run the
    /// next piece first, so the polled work gets done.
    replay_pending: bool,
}

impl Registry {
    fn sampler(&self, address: u64) -> Result<&Object, String> {
        self.samplers
            .get(&address)
            .ok_or_else(|| format!("Sampler {address:#x} is not initialized"))
    }
}

type SharedRegistry = std::sync::Arc<std::sync::RwLock<Registry>>;

/// A memory pool as `Registry` keeps it.
#[derive(Clone, Copy, Debug)]
struct RegisteredPool {
    /// Guest storage and size (the builder's SetStorage).
    storage: u64,
    size: u64,
    /// Its GPU virtual address.
    gpu: u64,
    /// The builder's Flags, if it set them.
    flags: Option<Args>,
    /// Buffers made in the pool and not finalized.
    buffers: u64,
}

/// A buffer's fixed range and the state set after initialization.
#[derive(Clone, Debug)]
struct RegisteredBuffer {
    pool: u64,
    offset: u64,
    size: u64,
    state: BTreeMap<String, Args>,
}

/// Calls `Registry` answers alone (`registry_call`).
const REGISTRY_CALLS: &[&str] = &[
    "nvnMemoryPoolGetFlags",
    "nvnDeviceGetTextureHandle",
    "nvnDeviceGetTexelFetchHandle",
    "nvnDeviceGetImageHandle",
    "nvnDeviceGetSeparateTextureHandle",
    "nvnDeviceGetSeparateSamplerHandle",
    "nvnDeviceGetInteger",
    "nvnBufferInitialize",
    "nvnBufferFinalize",
    "nvnBufferGetAddress",
    "nvnBufferMap",
    "nvnBufferGetSize",
    "nvnBufferGetMemoryPool",
    "nvnBufferGetMemoryOffset",
    "nvnBufferFlushMappedRange",
    "nvnBufferSetDebugLabel",
    "nvnSamplerInitialize",
    "nvnSamplerFinalize",
    "nvnSamplerSetDebugLabel",
    "nvnEventGetValue",
];

/// Whether workers make NVN call `name` without the NVN state
/// (`Recorder::front`).
pub fn front_call(name: &str) -> bool {
    RecordedCall::front(name).is_some()
}

/// A thunk's route through the recorder. Workers classify names while
/// copying newly published thunks.
#[derive(Clone, Copy)]
pub(crate) enum RecordedCall<'a> {
    /// A command on a recording buffer.
    Command {
        rest: &'a str,
        registers_only: bool,
    },
    EndRecording,
    /// A command buffer management call made on the buffer's own state
    /// (`command_buffer_call`).
    Management(&'a str),
    SyncWait,
    Registry,
    TextureBuilderQuery,
    Property {
        kind: &'static str,
        rest: &'a str,
    },
}

impl<'a> RecordedCall<'a> {
    pub(crate) fn classify(name: &'a str) -> Option<Self> {
        Self::command(name).or_else(|| Self::front(name))
    }

    fn command(name: &'a str) -> Option<Self> {
        let rest = name.strip_prefix("nvnCommandBuffer")?;
        if rest == "EndRecording" {
            return Some(Self::EndRecording);
        }
        if command_buffer_unlocked(rest) {
            return Some(Self::Management(rest));
        }
        // These calls never dereference guest pointers at record time.
        // Classify once when the worker caches the thunk. New operations
        // default to the full capture and state snapshot path.
        let registers_only = SlotBinding::decode(rest).is_some()
            || matches!(
                rest,
                "BindProgram"
                    | "BindTexturesDeferred"
                    | "ReportCounter"
                    | "ResetCounter"
                    | "SetRenderEnableConditional"
                    | "SetRenderEnable"
                    | "SetPolygonOffsetClamp"
                    | "SetDepthClamp"
                    | "SetDepthRange"
                    | "SetScissor"
                    | "DrawArrays"
                    | "DrawElements"
                    | "DrawArraysInstanced"
                    | "DrawElementsInstanced"
            );
        Some(Self::Command {
            rest,
            registers_only,
        })
    }

    fn front(name: &'a str) -> Option<Self> {
        if name == "nvnSyncWait" {
            return Some(Self::SyncWait);
        }
        if REGISTRY_CALLS.contains(&name) {
            return Some(Self::Registry);
        }
        let (kind, rest) = split_name(name)?;
        if kind == "TextureBuilder"
            && matches!(
                rest,
                "GetStorageClass"
                    | "GetZCullStorageSize"
                    | "GetStorageSize"
                    | "GetStorageAlignment"
            )
        {
            return Some(Self::TextureBuilderQuery);
        }
        front_bag(kind, rest).then_some(Self::Property { kind, rest })
    }
}

/// A property-bag call workers make without the NVN state: any on a kind
/// in `FRONT_KINDS`, and setters on texture and sampler builders and texture views.
/// Their getters use type-specific logic in `Nvn::call`.
fn front_bag(kind: &str, rest: &str) -> bool {
    FRONT_KINDS.contains(&kind)
        || (matches!(kind, "TextureBuilder" | "TextureView" | "SamplerBuilder")
            && rest.starts_with("Set"))
}

/// Kinds handled entirely by `bag_call`, including the vertex states
/// stored in guest memory. Workers can make these calls without locking NVN.
const FRONT_KINDS: &[&str] = &[
    "BlendState",
    "ChannelMaskState",
    "ColorState",
    "DepthStencilState",
    "MultisampleState",
    "PolygonState",
    "VertexAttribState",
    "VertexStreamState",
    "BufferBuilder",
];

impl Recorder {
    pub(crate) fn call(
        &self,
        name: &'static str,
        call: RecordedCall<'static>,
        core: &mut Guest,
    ) -> Result<bool, Trap> {
        match call {
            RecordedCall::Command {
                rest,
                registers_only,
            } => self.record_known(name, rest, registers_only, core),
            RecordedCall::EndRecording => {
                call_watch(name, core);
                let this = core.cpu.regs[0];
                if this == 0 {
                    return Err(Trap::InvalidState {
                        message: format!("{name}: null object"),
                    });
                }
                // Publication takes the same buffer and list locks in the
                // same order as the NVN path. A replay that already looked
                // up the handle keeps the old Arc. The present is used
                // only by list logging, which stays on the NVN path.
                let (handle, _) = self
                    .command_buffer_state()
                    .end_recording(this, &self.lists, None)
                    .map_err(|message| Trap::InvalidState {
                        message: format!("{name}: {message}"),
                    })?;
                core.cpu.regs[0] = handle;
                Ok(true)
            }
            RecordedCall::Management(rest) => {
                call_watch(name, core);
                command_buffer_call(self.command_buffer_state(), name, rest, core)
            }
            _ => self.front_known(name, call, core),
        }
    }

    fn command_buffer_state(&self) -> CommandBufferState<'_> {
        CommandBufferState {
            buffers: &self.command_buffers,
            registry: &self.registry,
        }
    }

    /// Make NVN call `name` when it is a property-bag call on a kind in
    /// `FRONT_KINDS`, as `Nvn::call` would: Ok(true) once made.
    pub fn front(&self, name: &str, core: &mut Guest) -> Result<bool, Trap> {
        let Some(call) = RecordedCall::front(name) else {
            return Ok(false);
        };
        self.front_known(name, call, core)
    }

    fn front_known(
        &self,
        name: &str,
        call: RecordedCall<'_>,
        core: &mut Guest,
    ) -> Result<bool, Trap> {
        if name == "nvnEventGetValue" && read_shared(&self.registry).replay_pending {
            return Ok(false);
        }
        // A zero-timeout poll of a sync no fence has signaled yet times out
        // (2) without the NVN state, so a thread polling one does not wait
        // for a whole queue replay to learn that; anything else is made
        // with the state.
        if matches!(call, RecordedCall::SyncWait) {
            let x = core.cpu.regs;
            let registry = read_shared(&self.registry);
            // Inline replay advances on locked calls. The replay worker
            // can advance independently while a poll uses a published result.
            if registry.replay_pending && !Nvn::replay_thread() {
                return Ok(false);
            }
            if x[1] == 0 && registry.unsignaled.contains(&x[0]) {
                drop(registry);
                call_watch(name, core);
                core.cpu.regs[0] = 2;
                return Ok(true);
            }
            // Signaled, its work done on the GPU and no results waiting to
            // be stored: what the locked wait would find (0), without
            // waiting for a queue replay to release the state.
            let finished = registry.signaled.get(&x[0]).is_some_and(|&serial| {
                !registry.resolve_pending
                    && registry.completed.as_ref().is_some_and(|completed| {
                        completed.load(std::sync::atomic::Ordering::Acquire) >= serial
                    })
            });
            drop(registry);
            if finished {
                call_watch(name, core);
                core.cpu.regs[0] = 0;
                return Ok(true);
            }
            return Ok(false);
        }
        if matches!(call, RecordedCall::Registry) {
            call_watch(name, core);
            return registry_call(&self.registry, &self.bags, name, core);
        }
        if matches!(call, RecordedCall::TextureBuilderQuery) {
            let address = core.cpu.regs[0];
            let result = {
                let bags = read_shared(self.bags.at(address));
                bag_in(&bags, address, "TextureBuilder")
                    .and_then(|bag| texture_builder_result(name, &bag.props))
            };
            let Ok(value) = result else {
                // The locked call reports invalid builder and format errors.
                return Ok(false);
            };
            call_watch(name, core);
            core.cpu.regs[0] = value;
            return Ok(true);
        }
        let RecordedCall::Property { kind, rest } = call else {
            return Ok(false);
        };
        call_watch(name, core);
        let x = core.cpu.regs;
        let this = x[0];
        if this == 0 {
            return Ok(false);
        }
        let args = Args {
            x: [x[1], x[2], x[3], x[4]],
            v: [core.cpu.vectors[0] as u64, core.cpu.vectors[1] as u64],
        };
        bag_call(&self.bags, core, name, kind, rest, this, args)
    }

    /// Record NVN call `name` when it is a call on a recording command
    /// buffer (X0), or make it when it is a management call on the
    /// buffer's own state: Ok(true) once made,
    /// Ok(false) when it is not (the caller makes it with the NVN state).
    pub fn record(&self, name: &'static str, core: &mut Guest) -> Result<bool, Trap> {
        let Some(call) = RecordedCall::command(name) else {
            return Ok(false);
        };
        self.call(name, call, core)
    }

    // Keep the recording loop separate from management and property calls.
    #[inline(never)]
    fn record_known(
        &self,
        name: &'static str,
        rest: &str,
        registers_only: bool,
        core: &mut Guest,
    ) -> Result<bool, Trap> {
        let this = core.cpu.regs[0];
        // A cached buffer stays valid across recordings. Finalize clears
        // its recording before a replacement can claim the address.
        struct CachedBuffer {
            owner: std::sync::Weak<CommandBufferMap>,
            address: u64,
            buffer: CommandBufferEntry,
        }
        thread_local! {
            static LAST: std::cell::RefCell<Option<CachedBuffer>> =
                const { std::cell::RefCell::new(None) };
        }
        let mut record = |buffer: &CommandBufferEntry| -> Result<bool, Trap> {
            let mut object = lock_shared(buffer);
            let Some(recording) = object.recording.as_mut() else {
                return Ok(false);
            };
            if registers_only && debug_var_os("ECHORA_RECORD_LOG").is_none() {
                call_watch(name, core);
                recording.push(Command::registers(name, core.cpu));
            } else {
                record_command(name, rest, core, &self.bags, recording, None)?;
            }
            Ok(true)
        };
        if LAST.with(|last| {
            last.borrow()
                .as_ref()
                .filter(|cached| {
                    cached.address == this
                        && cached.owner.as_ptr() == std::sync::Arc::as_ptr(&self.command_buffers)
                })
                .map_or(Ok(false), |cached| record(&cached.buffer))
        })? {
            return Ok(true);
        }
        let Some(buffer) = read_shared(&self.command_buffers).get(&this).cloned() else {
            return Ok(false);
        };
        let recorded = record(&buffer)?;
        if recorded {
            LAST.with(|last| {
                *last.borrow_mut() = Some(CachedBuffer {
                    owner: std::sync::Arc::downgrade(&self.command_buffers),
                    address: this,
                    buffer,
                });
            });
        }
        Ok(recorded)
    }
}

/// The entry point whose thunk is at `pc`, in a table of thunk names
/// (`Nvn::thunk_names`).
pub fn thunk_in<'a>(names: &'a [impl AsRef<str>], pc: u64) -> Option<&'a str> {
    names.get(thunk_index(pc)?).map(AsRef::as_ref)
}

/// Every thunk's entry point in thunk order, for fault reports (`thunk_name`).
#[cfg(unix)]
static THUNK_NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());

/// The entry point of the thunk at `pc`, if `pc` is one handed out in this
/// process (fault reports: it does not wait for the list's lock).
#[cfg(unix)]
pub(crate) fn thunk_name(pc: u64) -> Option<&'static str> {
    let names = THUNK_NAMES.try_lock().ok()?;
    names.get(thunk_index(pc)?).copied()
}

/// The index of the thunk at `pc` in thunk order, if `pc` is one.
pub fn thunk_index(pc: u64) -> Option<usize> {
    let offset = pc.checked_sub(THUNK_BASE)?;
    if offset >= THUNK_SIZE || !offset.is_multiple_of(THUNK_STRIDE) {
        return None;
    }
    Some((offset / THUNK_STRIDE) as usize)
}

/// `name` as a string that lives for the run: entry point names are a
/// fixed set, kept once, so recorded commands carry them without
/// allocating.
pub fn intern(name: &str) -> &'static str {
    static NAMES: std::sync::RwLock<Option<FastSet<&'static str>>> = std::sync::RwLock::new(None);
    if let Some(known) = NAMES
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .as_ref()
        .and_then(|names| names.get(name).copied())
    {
        return known;
    }
    let mut names = NAMES
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let names = names.get_or_insert_with(Default::default);
    if let Some(known) = names.get(name) {
        return known;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(leaked);
    leaked
}

/// A bag's properties, when the bag at `address` is a `kind`.
/// Make one of `REGISTRY_CALLS` from `registry` (and the bags, for a
/// buffer's builder), as `Nvn::call` would have from its objects: Ok(true)
/// once made, Ok(false) when the registry cannot answer (the caller makes
/// the call with the NVN state, which reports the error it always did).
fn registry_call(
    registry: &SharedRegistry,
    bags: &Bags,
    name: &str,
    core: &mut Guest,
) -> Result<bool, Trap> {
    let invalid = |message: String| Trap::InvalidState {
        message: format!("{name}: {message}"),
    };
    let x = core.cpu.regs;
    let this = x[0];
    if this == 0 {
        return Ok(false);
    }
    match name {
        // Only registration changes a sampler descriptor. Keep its immutable
        // snapshot independent of both the mutable builder and the GPU.
        "nvnSamplerInitialize" => {
            let builder = {
                let bags = read_shared(bags.at(x[1]));
                bag_in(&bags, x[1], "SamplerBuilder")
                    .map_err(invalid)?
                    .props
                    .clone()
            };
            let device = builder
                .get("Device")
                .ok_or_else(|| invalid("builder device was never set".into()))?
                .x[0];
            let mut registry = write_shared(registry);
            if registry.objects.get(&device) != Some(&"Device") {
                return Err(invalid(format!("Device {device:#x} is not initialized")));
            }
            if registry.objects.contains_key(&this) {
                return Err(invalid(format!("Sampler {this:#x} is already initialized")));
            }
            registry.objects.insert(this, "Sampler");
            registry.samplers.insert(
                this,
                Object {
                    kind: "Sampler".into(),
                    builder,
                    state: BTreeMap::new(),
                },
            );
            core.cpu.regs[0] = 1;
            Ok(true)
        }
        "nvnSamplerFinalize" => {
            let mut registry = write_shared(registry);
            if registry.samplers.remove(&this).is_none() {
                return Err(invalid(format!("Sampler {this:#x} is not initialized")));
            }
            registry.objects.remove(&this);
            Ok(true)
        }
        "nvnSamplerSetDebugLabel" => {
            let mut registry = write_shared(registry);
            let sampler = registry
                .samplers
                .get_mut(&this)
                .ok_or_else(|| invalid("Sampler is not initialized".into()))?;
            sampler.state.insert(
                "DebugLabel".into(),
                Args {
                    x: [x[1], x[2], x[3], x[4]],
                    v: [core.cpu.vectors[0] as u64, core.cpu.vectors[1] as u64],
                },
            );
            Ok(true)
        }
        // nvnMemoryPoolGetFlags: the builder's Flags (the generic getter).
        "nvnMemoryPoolGetFlags" => {
            let Some(flags) = read_shared(registry)
                .pools
                .get(&this)
                .and_then(|pool| pool.flags)
            else {
                return Ok(false);
            };
            core.cpu.regs[0] = flags.x[0];
            core.cpu.vectors[0] = u128::from(flags.v[0]);
            Ok(true)
        }
        // Texture and sampler handles: arithmetic on the indices (see the
        // arms in `Nvn::call`), on an initialized device.
        "nvnDeviceGetTextureHandle"
        | "nvnDeviceGetTexelFetchHandle"
        | "nvnDeviceGetImageHandle"
        | "nvnDeviceGetSeparateTextureHandle"
        | "nvnDeviceGetSeparateSamplerHandle" => {
            if !read_shared(registry).devices.contains(&this) {
                return Ok(false);
            }
            let (texture, sampler) = match name {
                "nvnDeviceGetTextureHandle" => (x[1] as u32, x[2] as u32),
                "nvnDeviceGetSeparateSamplerHandle" => (0, x[1] as u32),
                _ => (x[1] as u32, 0),
            };
            if texture >= 1 << 20 || sampler >= 1 << 12 {
                return Ok(false);
            }
            core.cpu.regs[0] = if name == "nvnDeviceGetSeparateSamplerHandle" {
                u64::from(sampler) << 20
            } else {
                combined_texture_handle(texture, sampler)
            };
            Ok(true)
        }
        "nvnDeviceGetInteger" => {
            if !read_shared(registry).devices.contains(&this) || x[2] == 0 {
                return Ok(false);
            }
            let Some(value) = device_integer(x[1] as u32) else {
                return Ok(false);
            };
            core.memory.write_u32(x[2], value as u32)?;
            Ok(true)
        }
        // nvnBufferInitialize(NVNbuffer*, const NVNbufferBuilder*): Storage
        // is (pool, offset, size) within an initialized pool.
        "nvnBufferInitialize" => {
            let (device, storage) = {
                let bags = read_shared(bags.at(x[1]));
                let builder = &bag_in(&bags, x[1], "BufferBuilder").map_err(invalid)?.props;
                let device = builder
                    .get("Device")
                    .ok_or_else(|| invalid("builder device was never set".into()))?
                    .x[0];
                let storage = builder
                    .get("Storage")
                    .copied()
                    .ok_or_else(|| invalid("buffer storage was never set".into()))?;
                (device, storage)
            };
            let (pool, offset, size) = (storage.x[0], storage.x[1], storage.x[2]);
            let mut registry = write_shared(registry);
            if !registry.devices.contains(&device) {
                return Err(invalid(format!("Device {device:#x} is not initialized")));
            }
            let pool_size = registry
                .pools
                .get(&pool)
                .ok_or_else(|| invalid(format!("MemoryPool {pool:#x} is not initialized")))?
                .size;
            if offset.checked_add(size).is_none_or(|end| end > pool_size) {
                return Err(invalid(format!(
                    "buffer {offset:#x}+{size:#x} outside its pool"
                )));
            }
            if registry.buffers.contains_key(&this) {
                return Err(invalid(format!("Buffer {this:#x} is already initialized")));
            }
            registry.buffers.insert(
                this,
                RegisteredBuffer {
                    pool,
                    offset,
                    size,
                    state: BTreeMap::new(),
                },
            );
            if let Some(pool) = registry.pools.get_mut(&pool) {
                pool.buffers += 1;
            }
            core.cpu.regs[0] = 1;
            Ok(true)
        }
        // Destructors finalize embedded buffers that may never have been
        // initialized; the driver tolerates that (see `Nvn::call`).
        "nvnBufferFinalize" => {
            let mut registry = write_shared(registry);
            if let Some(buffer) = registry.buffers.remove(&this) {
                if let Some(pool) = registry.pools.get_mut(&buffer.pool) {
                    pool.buffers = pool.buffers.saturating_sub(1);
                }
            }
            Ok(true)
        }
        "nvnBufferGetAddress" | "nvnBufferMap" | "nvnBufferGetSize" => {
            let registry = read_shared(registry);
            let buffer = registry
                .buffers
                .get(&this)
                .ok_or_else(|| invalid(format!("Buffer {this:#x} is not initialized")))?;
            core.cpu.regs[0] = match name {
                "nvnBufferGetSize" => buffer.size,
                _ => {
                    let pool = registry.pools.get(&buffer.pool).ok_or_else(|| {
                        invalid(format!("MemoryPool {:#x} is not initialized", buffer.pool))
                    })?;
                    if name == "nvnBufferGetAddress" {
                        pool.gpu + buffer.offset
                    } else {
                        pool.storage + buffer.offset
                    }
                }
            };
            Ok(true)
        }
        "nvnBufferGetMemoryPool" | "nvnBufferGetMemoryOffset" => {
            let registry = read_shared(registry);
            let buffer = registry
                .buffers
                .get(&this)
                .ok_or_else(|| invalid(format!("Buffer {this:#x} is not initialized")))?;
            core.cpu.regs[0] = if name.ends_with("Pool") {
                buffer.pool
            } else {
                buffer.offset
            };
            Ok(true)
        }
        // CPU cache maintenance on a buffer: a range check (host storage is
        // coherent). InvalidateMappedRange stays with the NVN state: the CPU
        // may read what the GPU wrote there.
        "nvnBufferFlushMappedRange" => {
            let size = read_shared(registry)
                .buffers
                .get(&this)
                .ok_or_else(|| invalid(format!("Buffer {this:#x} is not initialized")))?
                .size;
            if x[1].checked_add(x[2]).is_none_or(|end| end > size) {
                return Err(invalid(format!(
                    "range {:#x}+{:#x} outside the buffer",
                    x[1], x[2]
                )));
            }
            Ok(true)
        }
        "nvnBufferSetDebugLabel" => {
            let mut registry = write_shared(registry);
            let buffer = registry
                .buffers
                .get_mut(&this)
                .ok_or_else(|| invalid("Buffer is not initialized".into()))?;
            buffer.state.insert(
                "DebugLabel".into(),
                Args {
                    x: [x[1], x[2], x[3], x[4]],
                    v: [core.cpu.vectors[0] as u64, core.cpu.vectors[1] as u64],
                },
            );
            Ok(true)
        }
        // nvnEventGetValue: the u32 at the event's storage, as the GPU or
        // the CPU last wrote it (a CPU polling an event sees the GPU's
        // signal as soon as replay reaches it, not after the whole replay).
        "nvnEventGetValue" => {
            let Some(address) = read_shared(registry).events.get(&this).copied() else {
                return Ok(false);
            };
            core.cpu.regs[0] = u64::from(core.memory.read_u32(address)?);
            Ok(true)
        }
        _ => Ok(false),
    }
}

/// Native NVN ignores the sampler when forming a combined handle for slot zero.
fn combined_texture_handle(texture: u32, sampler: u32) -> u64 {
    if texture == 0 {
        0
    } else {
        u64::from(texture) | (u64::from(sampler) << 20)
    }
}

fn bag_in<'a>(bags: &'a BTreeMap<u64, Bag>, address: u64, kind: &str) -> Result<&'a Bag, String> {
    bags.get(&address)
        .filter(|bag| bag.kind == kind)
        .ok_or_else(|| format!("no {kind} at {address:#x}"))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Object {
    pub kind: String,
    /// Builder properties at initialization.
    pub builder: BTreeMap<String, Args>,
    /// Properties set on the object afterwards (nvn<Kind>Set<Prop>).
    pub state: BTreeMap<String, Args>,
}

/// A texture's builder is immutable between initialization and
/// finalization. Decode its frequently read scalar properties once. Retain
/// absent sizes separately from explicit zeroes as uploads and render
/// targets handle them differently.
#[derive(Clone, Copy, Debug)]
struct TextureProperties {
    width: Option<u32>,
    height: Option<u32>,
    depth: u32,
    levels: u32,
    target: u32,
    format: Option<u64>,
}

impl TextureProperties {
    fn from_builder(builder: &BTreeMap<String, Args>) -> Self {
        let value = |name: &str| builder.get(name).map(|args| args.x[0] as u32);
        Self {
            width: value("Width"),
            height: value("Height"),
            depth: value("Depth").unwrap_or(1),
            levels: value("Levels").unwrap_or(1),
            target: value("Target").unwrap_or(1),
            format: builder.get("Format").map(|args| args.x[0]),
        }
    }

    fn extent(self, texture: u64) -> Result<(u32, u32), String> {
        match (self.width, self.height) {
            (Some(width @ 1..=16384), Some(height @ 1..=16384)) => Ok((width, height)),
            _ => Err(format!("texture {texture:#x} has no usable size")),
        }
    }
}

/// Key of the copy kept of a texture whose structure was finalized or
/// reused, by its storage and format: pool descriptors registered before
/// still describe it (guest addresses never set bit 63, nor reach bit 48;
/// two textures over one memory in different formats, as RGB9E5 over an
/// R11G11B10 scene, stay apart).
pub(crate) fn retired_texture((storage, format): (u64, u64)) -> u64 {
    1 << 63 | (format & 0x7fff) << 48 | storage & 0xffff_ffff_ffff
}

/// NVN object kinds, longest first so prefixes resolve uniquely.
const KINDS: &[&str] = &[
    "TextureBuilder",
    "TextureView",
    "TexturePool",
    "TextureHandle",
    "Texture",
    "SamplerBuilder",
    "SamplerPool",
    "Sampler",
    "BufferBuilder",
    "Buffer",
    "MemoryPoolBuilder",
    "MemoryPool",
    "QueueBuilder",
    "Queue",
    "CommandBuffer",
    "DeviceBuilder",
    "Device",
    "WindowBuilder",
    "Window",
    "Sync",
    "ProgramBuilder",
    "Program",
    "BlendState",
    "ChannelMaskState",
    "ColorState",
    "DepthStencilState",
    "MultisampleState",
    "PolygonState",
    "VertexAttribState",
    "VertexStreamState",
    "EventBuilder",
    "Event",
];

/// Threads waiting to take the NVN state's lock.
pub static NVN_WAITERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReplayBudget {
    remaining: u32,
    handover_at: u32,
}

impl ReplayBudget {
    fn new(commands: u32, early: bool) -> Self {
        // Run at least a quarter of the piece before yielding to a waiter.
        // Subtracting keeps the threshold exact even at u32::MAX.
        Self {
            remaining: commands,
            handover_at: if early {
                commands - commands.div_ceil(4)
            } else {
                0
            },
        }
    }

    /// Set the earliest handoff without changing the uncontended limit.
    /// A pending caller must still allow at least one command to run.
    fn with_handover_after(mut self, minimum: u32) -> Self {
        self.handover_at = self.remaining.saturating_sub(minimum.max(1));
        self
    }

    #[inline]
    fn take(&mut self, waiters: &std::sync::atomic::AtomicUsize) -> bool {
        if self.remaining == 0
            || self.remaining <= self.handover_at
                && waiters.load(std::sync::atomic::Ordering::Relaxed) != 0
        {
            return false;
        }
        self.remaining -= 1;
        true
    }
}

/// Copy the configured budget for each replay piece. Zero runs the whole queue.
fn replay_chunk() -> Option<ReplayBudget> {
    static CHUNK: std::sync::OnceLock<Option<ReplayBudget>> = std::sync::OnceLock::new();
    *CHUNK.get_or_init(|| {
        let commands = std::env::var("ECHORA_REPLAY_CHUNK")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(96);
        let early = std::env::var_os("ECHORA_REPLAY_NO_HANDOVER").is_none();
        let mut budget = (commands > 0).then(|| ReplayBudget::new(commands, early))?;
        if early
            && let Ok(value) = std::env::var("ECHORA_REPLAY_HANDOVER")
            && let Ok(minimum) = value.parse()
        {
            budget = budget.with_handover_after(minimum);
        }
        Some(budget)
    })
}

/// `name` without `prefix` when it starts with it (`strip_prefix`: no
/// substring searcher is built, unlike `trim_start_matches`, which every
/// replayed command paid for several times).
pub(crate) fn without_prefix<'a>(name: &'a str, prefix: &str) -> &'a str {
    name.strip_prefix(prefix).unwrap_or(name)
}

/// Split "nvn<Kind><Rest>" into (kind, rest).
fn split_name(name: &str) -> Option<(&'static str, &str)> {
    let body = name.strip_prefix("nvn")?;
    KINDS
        .iter()
        .find(|kind| body.starts_with(**kind))
        .map(|kind| (*kind, &body[kind.len()..]))
}

impl Nvn {
    pub fn add_hook(&mut self, address: u64, entry: HostEntry) {
        self.hooks.insert(address, entry);
    }

    pub fn hook_addresses(&self) -> impl Iterator<Item = u64> + '_ {
        self.hooks.keys().copied()
    }

    /// Addresses where translated code must resume after a hooked call site
    /// (the instruction after the replaced `bl`).
    pub fn hook_continuations(&self) -> impl Iterator<Item = u64> + '_ {
        self.hooks
            .iter()
            .filter(|(_, entry)| **entry == HostEntry::InflateFinishCall)
            .map(|(address, _)| address + 4)
    }

    /// The host entry a branch to `pc` reaches, if any.
    pub fn entry(&self, pc: u64) -> Option<HostEntry> {
        if let Some(entry) = self.hooks.get(&pc) {
            return Some(entry.clone());
        }
        self.thunks
            .get(thunk_index(pc)?)
            .copied()
            .map(HostEntry::Proc)
    }

    /// Whether `pc` is a host entry.
    pub fn has_entry(&self, pc: u64) -> bool {
        self.hooks.contains_key(&pc) || self.thunk_name(pc).is_some()
    }

    /// Whether `pc` is the thunk of entry point `name`.
    pub fn entry_is(&self, pc: u64, name: &str) -> bool {
        self.thunk_name(pc) == Some(name)
    }

    fn thunk_name(&self, pc: u64) -> Option<&str> {
        thunk_in(&self.thunks, pc)
    }

    /// The entry point name of each thunk, in thunk order (see `thunk_in`).
    pub fn thunk_names(&self) -> Vec<&'static str> {
        self.thunks.clone()
    }

    /// How many entry point thunks exist (lookups add them).
    pub fn thunk_count(&self) -> usize {
        self.thunks.len()
    }

    /// A stand-in holding only the entry-point table, while workers keep
    /// the real state behind its own lock (see `Worker::held_nvn_call`).
    pub fn entries_only(&self) -> Self {
        Self {
            hooks: self.hooks.clone(),
            thunks: self.thunks.clone(),
            by_name: self.by_name.clone(),
            ..Self::default()
        }
    }

    /// The thunk address for an NVN entry point, allocated on first lookup.
    pub fn thunk(&mut self, name: &str) -> Result<u64, Trap> {
        if let Some(&address) = self.by_name.get(name) {
            return Ok(address);
        }
        let address = THUNK_BASE + self.thunks.len() as u64 * THUNK_STRIDE;
        if address + THUNK_STRIDE > THUNK_BASE + THUNK_SIZE {
            return Err(Trap::InvalidState {
                message: "NVN thunk range exhausted".into(),
            });
        }
        let name = intern(name);
        self.thunks.push(name);
        self.by_name.insert(name, address);
        #[cfg(unix)]
        if let Ok(mut names) = THUNK_NAMES.lock()
            && names.len() < self.thunks.len()
        {
            names.push(name);
        }
        Ok(address)
    }

    /// Run an implemented entry point. Arguments follow the AArch64 calling
    /// convention (X0..X7, V0..V7); a result goes to X0 (or V0). Returns
    /// Ok(false) when `name` is not implemented, so the caller stops with it.
    pub fn call(&mut self, name: &str, core: &mut Guest) -> Result<bool, Trap> {
        let result = self.call_inner(name, core);
        self.publish_resolve_state();
        result
    }

    /// Tell lock-free sync waits (`Recorder::front`) whether GPU results
    /// wait to be stored, and where the completed serial is.
    fn publish_resolve_state(&self) {
        let pending = self.gpu_resolve_pending();
        let current = read_shared(&self.registry);
        if current.resolve_pending == pending
            && current.replay_pending == self.replay_paused
            && current.completed.is_some() == self.gpu.is_some()
        {
            return;
        }
        drop(current);
        let mut registry = write_shared(&self.registry);
        registry.resolve_pending = pending;
        registry.replay_pending = self.replay_paused;
        if registry.completed.is_none()
            && let Some(backend) = &self.gpu
        {
            registry.completed = Some(backend.renderer.completed_handle());
        }
    }

    fn call_inner(&mut self, name: &str, core: &mut Guest) -> Result<bool, Trap> {
        call_watch(name, core);
        let x = core.cpu.regs;
        if name == "nvnSyncWait" && x[0] != 0 && x[1] == 0 && !self.poll_sync(x[0])? {
            // A poll of unfinished work cannot resolve deferred GPU
            // results: doing so would submit and wait for that work.
            *self.sync_timeouts.entry(x[0]).or_default() += 1;
            core.cpu.regs[0] = 2;
            return Ok(true);
        }
        // Where the CPU may look at what the GPU wrote (after waiting for
        // it, or invalidating its view of a mapped range), deferred
        // dispatch results are stored first; between those points they
        // stay with the GPU (one wait for many dispatches). A queued present
        // does not wait for the GPU (the frame's work runs after it), so
        // what the GPU wrote is stored at the next wait instead.
        let resolves = match name {
            "nvnSyncWait" | "nvnQueueFinish" | "nvnTextureReadTexels" => true,
            "nvnQueuePresentTexture" => !Self::present_queued_mode(),
            _ => false,
        };
        if resolves {
            if let Some(backend) = self.gpu.as_mut() {
                backend.stat(
                    match name {
                        "nvnSyncWait" => "stat: resolves before nvnSyncWait",
                        "nvnQueueFinish" => "stat: resolves before nvnQueueFinish",
                        "nvnTextureReadTexels" => "stat: resolves before nvnTextureReadTexels",
                        _ => "stat: resolves before nvnQueuePresentTexture",
                    },
                    1,
                );
            }
            // SyncWait below already waits through its own marker or
            // submission. A later shared fill must not extend that fence.
            let resolved = if name == "nvnSyncWait" {
                self.resolve_deferred_storage(core, None)
            } else {
                self.resolve_storage(core, None)
            };
            if let Err(message) = resolved {
                return Err(Trap::InvalidState {
                    message: format!("{name}: dispatch results: {message}"),
                });
            }
        }
        let args = Args {
            x: [x[1], x[2], x[3], x[4]],
            v: [core.cpu.vectors[0] as u64, core.cpu.vectors[1] as u64],
        };
        let invalid = |message: String| Trap::InvalidState {
            message: format!("{name}: {message}"),
        };
        let pc = core.cpu.pc;
        let stop = move |message: String| Trap::UnsupportedService {
            pc,
            service: "nvn".into(),
            command_id: None,
            message: format!("{name}: {message}"),
        };
        let this = x[0];
        if this == 0 {
            return Err(invalid("null object".into()));
        }
        // Calls the registry answers (buffers and samplers live only there).
        if REGISTRY_CALLS.contains(&name)
            && !(name == "nvnEventGetValue" && debug_var_os("ECHORA_GPU_FLOW").is_some())
            && registry_call(&self.registry, &self.bags, name, core)?
        {
            return Ok(true);
        }
        // Command buffer management, on the buffers' own state (workers
        // make the same calls without the NVN state, `Recorder::call`).
        if let Some(rest) = name
            .strip_prefix("nvnCommandBuffer")
            .filter(|rest| command_buffer_unlocked(rest))
        {
            if command_buffer_call(self.command_buffer_state(), name, rest, core)? {
                return Ok(true);
            }
        }
        match name {
            // nvnDeviceInitialize(NVNdevice*, const NVNdeviceBuilder*) ->
            // NVNboolean. Builder flags (debug-layer levels) are recorded; no
            // debug layer exists, so they have no further effect.
            "nvnDeviceInitialize" => {
                let builder = self.bag(x[1], "DeviceBuilder").map_err(invalid)?;
                self.initialize(this, "Device", builder).map_err(invalid)?;
                write_shared(&self.registry).devices.insert(this);
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnDeviceGetInteger(const NVNdevice*, NVNdeviceInfo, int* out).
            // Device properties are added one by one as the application asks;
            // an unknown property stops with its number.
            "nvnDeviceGetInteger" => {
                self.object(this, "Device").map_err(invalid)?;
                let property = x[1] as u32;
                let Some(value) = device_integer(property) else {
                    return Err(Trap::UnsupportedService {
                        pc: core.cpu.pc,
                        service: "nvn".into(),
                        command_id: Some(property),
                        message: format!(
                            "{name} property {property} ({property:#x}) is not modeled"
                        ),
                    });
                };
                if x[2] == 0 {
                    return Err(invalid("null output".into()));
                }
                core.memory.write_u32(x[2], value as u32)?;
                return Ok(true);
            }
            // nvnDeviceRegisterFastClearColor(device, const float* rgba,
            // NVNformat): registers a clear color for compressed fast
            // clears; the application ignores the result (main+0xb44c4c).
            // The host renderer has no fast-clear path, so nothing changes.
            "nvnDeviceRegisterFastClearColor" => {
                self.object(this, "Device").map_err(invalid)?;
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnDeviceGetTimestampInNanoseconds(device, const
            // NVNcounterData*) -> u64 (NVN1's signature): the report's GPU
            // timestamp (offset 8, written by ReportCounter as the physical
            // counter) in nanoseconds.
            "nvnDeviceGetTimestampInNanoseconds" => {
                self.object(this, "Device").map_err(invalid)?;
                let ticks = core.memory.read_u64(x[1] + 8)?;
                let nanoseconds = u128::from(ticks) * 1_000_000_000
                    / u128::from(echora_guest::PHYSICAL_COUNTER_FREQUENCY_HZ);
                if debug_var_os("ECHORA_TIMESTAMP_LOG").is_some() {
                    // x19 is the caller's object where it keeps one
                    // (main+0x3b4eb50 stores its frame timing at +0x108..0x150).
                    let object = core.cpu.regs[19];
                    let fields: Vec<String> = [0x108u64, 0x140, 0x148, 0x150]
                        .iter()
                        .map(|offset| {
                            core.memory
                                .read_u64(object + offset)
                                .map_or("-".into(), |value| format!("{:#x}", value))
                        })
                        .collect();
                    eprintln!(
                        "timestamp read {:#x} ticks {ticks} ns {nanoseconds} lr {:#x} now {} x19 {object:#x} {}",
                        x[1],
                        core.cpu.regs[30],
                        core.counter()?,
                        fields.join(" ")
                    );
                }
                core.cpu.regs[0] = nanoseconds as u64;
                return Ok(true);
            }
            // nvnQueueBuilderGetQueueMemorySize(builder) -> size: the
            // memory the application must allocate and pass back with
            // SetQueueMemory (main+0xf49150 allocates it 4 KiB aligned).
            // The host queue keeps nothing there; the answer is the sum of
            // the command, compute and control sizes the builder set.
            "nvnQueueBuilderGetQueueMemorySize" => {
                let bags = read_shared(self.bags.at(this));
                let bag = bags
                    .get(&this)
                    .filter(|bag| bag.kind == "QueueBuilder")
                    .ok_or_else(|| invalid(format!("no QueueBuilder at {this:#x}")))?;
                let mut size = 0u64;
                for property in ["CommandMemorySize", "ComputeMemorySize", "ControlMemorySize"] {
                    let Some(value) = bag.props.get(property) else {
                        return Err(stop(format!("{property} was never set")));
                    };
                    size += value.x[0] & 0xffff_ffff;
                }
                core.cpu.regs[0] = size;
                return Ok(true);
            }
            // nvnDeviceSetWindowOriginMode / nvnDeviceSetDepthMode (device,
            // enum), recorded on the device. The application passes 1
            // (upper left) for the window origin, which the renderer draws
            // with, and 0 (NEAR_IS_MINUS_W, the OpenGL [-1, 1] clip depth)
            // for the depth mode, which draws read (`depth_mode`).
            "nvnDeviceSetWindowOriginMode" | "nvnDeviceSetDepthMode" => {
                let mode = x[1] as u32;
                if mode > 1 {
                    return Err(stop(format!("mode {mode} is not modeled")));
                }
                let device = self.objects.get_mut(&this).filter(|o| o.kind == "Device");
                let device = device.ok_or_else(|| invalid("device is not initialized".into()))?;
                let property = without_prefix(&name, "nvnDeviceSet");
                device.state.insert(property.into(), args);
                return Ok(true);
            }
            // nvnQueueInitialize(NVNqueue*, const NVNqueueBuilder*) ->
            // NVNboolean. The host queue executes submitted work in order at
            // submission; the builder's memory sizes and flush threshold are
            // recorded and need no reservation.
            "nvnQueueInitialize" => {
                let builder = self.bag(x[1], "QueueBuilder").map_err(invalid)?;
                self.require_device(&builder).map_err(invalid)?;
                self.initialize(this, "Queue", builder).map_err(invalid)?;
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnSyncInitialize(NVNsync*, NVNdevice*) -> NVNboolean. A new
            // sync object is unsignaled until a queue fence signals it.
            "nvnSyncInitialize" => {
                self.object(x[1], "Device").map_err(invalid)?;
                self.initialize(this, "Sync", BTreeMap::new())
                    .map_err(invalid)?;
                {
                    let mut registry = write_shared(&self.registry);
                    registry.unsignaled.insert(this);
                    registry.signaled.remove(&this);
                }
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnSyncWait(const NVNsync*, u64 timeout_ns) -> NVNsyncWaitResult.
            // The application treats 0 as "already signaled" and anything else
            // as not yet (inferred from its polling loop with timeout 0, which
            // flushes the queue and retries). A poll of an unfinished fence
            // returns timeout expired (2) above. A blocking wait may finish
            // replay before waiting for its recorded GPU work.
            "nvnSyncWait" => {
                self.object(this, "Sync").map_err(invalid)?;
                // A blocking wait on a sync a blocked queue will signal: the
                // queues are drained (the CPU would wait forever otherwise).
                if x[1] != 0 && self.sync_fence_pending(this) {
                    self.drain_queues(core)?;
                }
                let sync = self.object(this, "Sync").map_err(invalid)?;
                let signaled = sync.state.contains_key("Signaled");
                // A fence signals when the work before it has completed:
                // the GPU's share of it too, not only its submission. Only
                // the submission holding the fence is waited for; later
                // work keeps running.
                if signaled {
                    let recorded = sync.state.get("GpuSerial").copied();
                    // Its marker passed: the work before the fence is done.
                    if !recorded.is_some_and(|recorded| self.gpu_marker_done(recorded.x[1])) {
                        let serial = recorded.map(|serial| serial.x[0]);
                        self.gpu_wait_sync(serial).map_err(stop)?;
                    }
                }
                core.cpu.regs[0] = if signaled {
                    0
                } else if x[1] == 0 {
                    *self.sync_timeouts.entry(this).or_default() += 1;
                    2
                } else {
                    return Err(stop(
                        "blocking wait on a sync that no queue will signal".into(),
                    ));
                };
                return Ok(true);
            }
            // nvnMemoryPoolInitialize(NVNmemoryPool*, const NVNmemoryPoolBuilder*)
            // -> NVNboolean. Storage is the application's own guest memory
            // (SetStorage: pointer, size); the pool gets a host GPU address
            // range of the same size. Host rendering reads guest memory
            // directly, so pools are coherent.
            "nvnMemoryPoolInitialize" => {
                let builder = self.bag(x[1], "MemoryPoolBuilder").map_err(invalid)?;
                self.require_device(&builder).map_err(invalid)?;
                let storage = builder
                    .get("Storage")
                    .copied()
                    .ok_or_else(|| invalid("memory pool storage was never set".into()))?;
                let (memory, size) = (storage.x[0], storage.x[1]);
                if size == 0 || size.checked_add(memory).is_none() {
                    return Err(invalid(format!(
                        "memory pool storage {memory:#x}+{size:#x}"
                    )));
                }
                let flags = builder.get("Flags").copied();
                let bits = flags.map_or(0x21, |args| args.x[0]);
                let completed = self.gpu.as_ref().map_or(0, |gpu| gpu.renderer.completed_serial());
                let recycled = self.reusable_pool_address(memory, size, bits, completed);
                let gpu = recycled.map_or(self.next_gpu_address.max(GPU_ADDRESS_BASE), |(_, address)| address);
                let end = gpu.checked_add(size)
                    .and_then(|end| end.checked_next_multiple_of(GPU_ADDRESS_ALIGNMENT))
                    .ok_or_else(|| invalid("GPU address space exhausted".into()))?;
                self.initialize(this, "MemoryPool", builder)
                    .map_err(invalid)?;
                if let Some((index, _)) = recycled {
                    self.retired_pool_addresses.remove(index);
                    if let Some(backend) = self.gpu.as_mut() {
                        backend.stat("stat: recycled GPU pool addresses",1);
                    }
                } else {
                    self.next_gpu_address = end;
                }
                // SHADER_CODE (0x40): program code lives here; a flush over
                // it resolves bound programs again (`program_memo`).
                if flags.is_some_and(|flags| flags.x[0] & 0x40 != 0) {
                    self.code_pools.insert(this, memory..memory + size);
                }
                let pool = self.objects.get_mut(&this).unwrap();
                pool.state.insert(
                    "GpuAddress".into(),
                    Args {
                        x: [gpu, 0, 0, 0],
                        v: [0; 2],
                    },
                );
                write_shared(&self.registry).pools.insert(
                    this,
                    RegisteredPool {
                        storage: memory,
                        size,
                        gpu,
                        flags,
                        buffers: 0,
                    },
                );
                self.memory_pools.insert(
                    this,
                    Some(PoolAllocation {
                        storage: memory,
                        size,
                        gpu: Some(gpu),
                        flags: bits,
                    }),
                );
                self.pool_epoch += 1;
                // The GPU reaches the pool from now on, as on the console:
                // shared into the page table here, not at the next present.
                // GPU work recorded before that present but replayed ahead
                // of it read zero for the pool (an unmapped page), and the
                // forest's task programs, given zeros, loop in every
                // workgroup until the loop budget: their first frame ran
                // the GPU past the kernel's job limit. The threaded runtime
                // uses checked memory here when the backend can import it.
                // ECHORA_SHARE_AT_INIT=0 (debugging): only at presents, as before.
                if core.memory.can_share() && self.share_pools_at_init() {
                    self.share_new_pools(core);
                }
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnMemoryPoolGetBufferAddress(const NVNmemoryPool*) -> u64.
            // A pool not yet initialized answers 0: the application tests
            // for it before initializing a pool lazily (main+0xb45f44), where
            // the driver reads its still-zeroed structure.
            "nvnMemoryPoolGetBufferAddress" => {
                core.cpu.regs[0] = match self.objects.get(&this) {
                    None => 0,
                    Some(_) => {
                        let pool = self.object(this, "MemoryPool").map_err(invalid)?;
                        pool.state["GpuAddress"].x[0]
                    }
                };
                return Ok(true);
            }
            // nvnMemoryPoolMapVirtual(NVNmemoryPool* virtual, int count,
            // const NVNmappingRequest*) -> NVNboolean. A request (0x28
            // bytes, from the application's call at main+0x11a9d40): u64
            // physical pool, s64 physical offset, s64 virtual offset, u64
            // size, u16 storage class. A null physical pool unmaps. The
            // virtual pool (no storage) keeps each mapping; its GPU range
            // resolves through it to the physical pool's storage.
            "nvnMemoryPoolMapVirtual" => {
                let pool = self.object(this, "MemoryPool").map_err(invalid)?;
                let storage = pool.builder["Storage"];
                if storage.x[0] != 0 {
                    return Err(stop("MapVirtual on a pool with storage".into()));
                }
                let pool_size = storage.x[1];
                let count = x[1] as i32;
                if !(0..=4096).contains(&count) {
                    return Err(invalid(format!("{count} mapping requests")));
                }
                if x[2].checked_add(count as u64 * 0x28).is_none() {
                    return Err(invalid("mapping requests exceed the address space".into()));
                }
                let mut mappings = Vec::with_capacity(count as usize);
                for index in 0..count as u64 {
                    let at = x[2] + index * 0x28;
                    let word = |offset: u64| core.memory.read_u64(at + offset);
                    let request = [word(0)?, word(8)?, word(0x10)?, word(0x18)?];
                    let [physical, physical_offset, offset, size] = request;
                    if size == 0 || offset.checked_add(size).is_none_or(|end| end > pool_size) {
                        return Err(invalid(format!(
                            "virtual mapping {offset:#x}+{size:#x} outside the pool"
                        )));
                    }
                    if physical != 0 {
                        let target = self.object(physical, "MemoryPool").map_err(invalid)?;
                        let target = target.builder["Storage"];
                        if target.x[0] == 0
                            || physical_offset
                                .checked_add(size)
                                .is_none_or(|end| end > target.x[1])
                        {
                            return Err(invalid(format!(
                                "physical range {physical_offset:#x}+{size:#x} of pool {physical:#x}"
                            )));
                        }
                    }
                    mappings.push(request);
                }
                if mappings.is_empty() {
                    core.cpu.regs[0] = 1;
                    return Ok(true);
                }
                // Invalidate the GPU and CPU translations after validating
                // the entire request list.
                let old_targets = self.contiguous_targets_before_remap(this, &mappings);
                self.invalidate_virtual_texture_uploads(this, &mappings);
                self.pool_epoch += 1;
                self.pool_ranges.get_mut().epoch = None;
                self.storage_memo.get_mut().pool_changed(this);
                self.invalidate_target_pool(this);
                let state = &mut self.objects.get_mut(&this).unwrap().state;
                for [physical, physical_offset, offset, size] in mappings {
                    let end = offset + size;
                    let overlapping: Vec<_> = state
                        .iter()
                        .filter_map(|(name, &mapping)| {
                            let start = u64::from_str_radix(name.strip_prefix(VIRTUAL_MAPPING)?, 16)
                                .ok()?;
                            (start < end && offset < start + mapping.x[2])
                                .then(|| (name.clone(), start, mapping))
                        })
                        .collect();
                    for (name, start, mapping) in overlapping {
                        let mapped_end = start + mapping.x[2];
                        // Preserve the portions outside the requested range.
                        if start < offset {
                            let mut left = mapping;
                            left.x[2] = offset - start;
                            state.insert(name, left);
                        } else {
                            state.remove(&name);
                        }
                        if end < mapped_end {
                            let mut right = mapping;
                            right.x[1] += end - start;
                            right.x[2] = mapped_end - end;
                            state.insert(format!("{VIRTUAL_MAPPING}{end:016x}"), right);
                        }
                    }
                    if physical != 0 {
                        state.insert(
                            format!("{VIRTUAL_MAPPING}{offset:016x}"),
                            Args {
                                x: [physical, physical_offset, size, 0],
                                v: [0; 2],
                            },
                        );
                    }
                }
                self.move_remapped_targets(old_targets).map_err(stop)?;
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnMemoryPoolGetSize(const NVNmemoryPool*) -> size_t: the
            // size the builder's SetStorage gave.
            "nvnMemoryPoolGetSize" => {
                let pool = self.object(this, "MemoryPool").map_err(invalid)?;
                core.cpu.regs[0] = pool.builder["Storage"].x[1];
                return Ok(true);
            }
            // nvnMemoryPoolMap(const NVNmemoryPool*) -> void*: the storage.
            "nvnMemoryPoolMap" => {
                let pool = self.object(this, "MemoryPool").map_err(invalid)?;
                core.cpu.regs[0] = pool.builder["Storage"].x[0];
                return Ok(true);
            }
            // nvnMemoryPoolFlushMappedRange / InvalidateMappedRange (pool,
            // offset, size): pools are coherent with host rendering. A flush
            // follows CPU writes, so cached textures in the range are stale.
            "nvnMemoryPoolFlushMappedRange" | "nvnMemoryPoolInvalidateMappedRange" => {
                let pool = self.object(this, "MemoryPool").map_err(invalid)?;
                let (base, size) = (pool.builder["Storage"].x[0], pool.builder["Storage"].x[1]);
                if x[1].checked_add(x[2]).is_none_or(|end| end > size) {
                    return Err(invalid(format!(
                        "range {:#x}+{:#x} outside the pool",
                        x[1], x[2]
                    )));
                }
                let start = base + x[1];
                if name == "nvnMemoryPoolFlushMappedRange" {
                    if let Some(backend) = self.gpu() {
                        backend.stat("stat: pool flushes", 1);
                        backend.stat("stat: pool flush bytes", x[2]);
                    }
                    self.gpu_invalidate(start..start + x[2], None);
                } else if self.pool_read_disjoint(this, x[1], x[2]) {
                    // Recheck under the lock after replay had a chance to
                    // submit more work. Transfers and storage still resolve.
                    if let Some(backend) = self.gpu.as_mut() {
                        backend.stat("stat: pool reads disjoint from pending page-table writes", 1);
                    }
                    self.resolve_storage(core, Some(start..start + x[2])).map_err(invalid)?;
                } else if let Err(message) = self.resolve_gpu_written(core, start..start + x[2]) {
                    // The CPU is about to read the range: GPU results in it
                    // come back first, stores programs made through the
                    // page table included (a vertex program writing texels
                    // back for the CPU).
                    return Err(Trap::InvalidState {
                        message: format!("{name}: dispatch results: {message}"),
                    });
                }
                return Ok(true);
            }
            // Buffers: `registry_call` (they live in the registry only).
            // nvnTextureGetTextureAddress -> the GPU address of the
            // texture's storage: its pool's GPU address plus the offset its
            // builder's SetStorage gave, as for buffers.
            "nvnTextureGetTextureAddress" => {
                let texture = self.object(this, "Texture").map_err(invalid)?;
                let storage = *texture
                    .builder
                    .get("Storage")
                    .ok_or_else(|| stop("Texture has no storage".into()))?;
                let pool = self.object(storage.x[0], "MemoryPool").map_err(invalid)?;
                let base = pool
                    .state
                    .get("GpuAddress")
                    .ok_or_else(|| invalid("memory pool has no GPU address".into()))?
                    .x[0];
                core.cpu.regs[0] = base + storage.x[1];
                return Ok(true);
            }
            // nvnTextureGetMemoryPool / GetMemoryOffset: the pool and offset
            // given to the builder's SetStorage(pool, offset) (buffers:
            // `registry_call`).
            "nvnTextureGetMemoryPool" | "nvnTextureGetMemoryOffset" => {
                let kind = "Texture";
                let object = self.object(this, kind).map_err(invalid)?;
                let storage = object
                    .builder
                    .get("Storage")
                    .ok_or_else(|| stop(format!("{kind} has no storage")))?;
                core.cpu.regs[0] = if name.ends_with("Pool") {
                    storage.x[0]
                } else {
                    storage.x[1]
                };
                return Ok(true);
            }
            // nvnQueueFenceSync(NVNqueue*, NVNsync*, condition, flags): the
            // sync signals when prior work completes, which on the host is at
            // submission, so it is signaled now.
            "nvnQueueFenceSync" => {
                self.object(this, "Queue").map_err(invalid)?;
                if debug_var_os("ECHORA_GPU_FLOW").is_some() {
                    let note = format!("flow queue {this:x} fences sync {:x}", x[1]);
                    self.gpu_note(note);
                }
                self.object(x[1], "Sync").map_err(invalid)?;
                if self.pending.get(&this).is_some_and(|work| !work.is_empty()) {
                    // Signaled when the queue's earlier work has run.
                    let sync = self.objects.get_mut(&x[1]).unwrap();
                    sync.state.remove("Signaled");
                    {
                        let mut registry = write_shared(&self.registry);
                        registry.unsignaled.insert(x[1]);
                        registry.signaled.remove(&x[1]);
                    }
                    self.pending
                        .get_mut(&this)
                        .unwrap()
                        .push_back(QueueItem::Fence { sync: x[1], args });
                } else {
                    self.signal_sync(x[1], args);
                }
                return Ok(true);
            }
            // nvnQueueFlush / nvnQueueFinish: queued work runs as far as its
            // waits allow; Finish waits for all of it, so a queue still
            // blocked then is drained.
            "nvnQueueFlush" | "nvnQueueFinish" => {
                self.object(this, "Queue").map_err(invalid)?;
                if name == "nvnQueueFinish" {
                    self.pump_queues(core)?;
                } else {
                    self.pump_queues_handed_on(core)?;
                }
                if name == "nvnQueueFinish" {
                    self.drain_queues(core)?;
                    self.gpu_finish().map_err(stop)?;
                }
                return Ok(true);
            }
            // nvnQueueWaitSync(NVNqueue*, const NVNsync*) -> NVNboolean: later
            // work waits for the sync. A fenced sync is already signaled; an
            // unfenced one would block the queue forever, so it stops.
            "nvnQueueWaitSync" => {
                self.object(this, "Queue").map_err(invalid)?;
                if debug_var_os("ECHORA_GPU_FLOW").is_some() {
                    let note = format!("flow queue {this:x} waits sync {:x}", x[1]);
                    self.gpu_note(note);
                }
                self.object(x[1], "Sync").map_err(invalid)?;
                self.pending
                    .entry(this)
                    .or_default()
                    .push_back(QueueItem::WaitSync { sync: x[1] });
                self.pump_queues_handed_on(core)?;
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // EndRecording(cmd) -> NVNcommandHandle: a nonzero host handle.
            "nvnCommandBufferEndRecording" => {
                let (handle, commands) = self.command_buffer_state().end_recording(
                    this, &self.lists, Some(self.presented_frames),
                ).map_err(invalid)?;
                let commands = commands.expect("the NVN path retains the published list");
                // Only in a sequenced present: lists are recorded by the
                // dozen per frame.
                if debug_var_os("ECHORA_GPU_FLOW").is_some() && self.sequencing() {
                    let mut names: BTreeMap<&str, usize> = BTreeMap::new();
                    for command in commands.iter() {
                        *names
                            .entry(without_prefix(&command.name, "nvnCommandBuffer"))
                            .or_default() += 1;
                    }
                    let work: Vec<String> = names
                        .iter()
                        .filter(|(name, _)| {
                            is_work_command(name) || name.starts_with("Call") || name.ends_with("Event")
                        })
                        .map(|(name, count)| format!("{name} {count}"))
                        .collect();
                    let note = format!(
                        "flow recorded {this:x} list {handle:x} from lr {:#x} commands {} [{}]",
                        core.cpu.regs[30],
                        commands.len(),
                        work.join(", ")
                    );
                    self.gpu_note(note);
                }
                if debug_var_os("ECHORA_LIST_LOG").is_some()
                    && let Some(bind) = big_vertex_bind(&commands)
                {
                    eprintln!(
                        "list recorded present {} cmdbuf {this:#x} handle {handle:#x} commands {} bind {bind:x?}",
                        self.presented_frames,
                        commands.len()
                    );
                }
                core.cpu.regs[0] = handle;
                return Ok(true);
            }
            // nvnDeviceFinalizeCommandHandle(device, NVNcommandHandle): the
            // handle's command list is released; it cannot be submitted again.
            "nvnDeviceFinalizeCommandHandle" => {
                self.object(this, "Device").map_err(invalid)?;
                let mut lists = self.lists.lock();
                if lists.remove_command_list(x[1]).is_none() && lists.archived_lists.remove(&x[1]).is_none() {
                    return Err(invalid(format!("unknown command handle {:#x}", x[1])));
                }
                lists.list_recorders.remove(&x[1]);
                return Ok(true);
            }
            // nvnQueueSubmitCommands(NVNqueue*, int count, const
            // NVNcommandHandle* handles): executed in order at submission.
            "nvnQueueSubmitCommands" => {
                self.object(this, "Queue").map_err(invalid)?;
                // Resolved bindings stay across submissions: one whose
                // texture the GPU has written since resolves anew
                // (`gpu_writes_pending`).
                let count = x[1] as u32;
                if count > 4096 {
                    return Err(invalid(format!("{count} command handles")));
                }
                let shared_lists = self.lists.clone();
                let mut lists = shared_lists.lock();
                for index in 0..u64::from(count) {
                    let handle = core.memory.read_u64(x[2] + index * 8)?;
                    let Some(list) = lists.use_command_list(handle, self.presented_frames) else {
                        // Count unavailable NVN handles so the diagnostic
                        // report identifies skipped work.
                        if handle >> 48 == 0x4e56 {
                            Self::note_stale(&mut self.stale_command_submissions, self.presented_frames, handle, "submit");
                            continue;
                        }
                        return Err(invalid(format!("unknown command handle {handle:#x}")));
                    };
                    if debug_var_os("ECHORA_LIST_LOG").is_some()
                        && let Some(bind) = big_vertex_bind(&list)
                    {
                        eprintln!(
                            "list submitted present {} handle {handle:#x} bind {bind:x?}",
                            self.presented_frames
                        );
                    }
                    if debug_var_os("ECHORA_GPU_FLOW").is_some() {
                        let work = list
                            .iter()
                            .filter(|command| command.name.contains("Draw") || command.name.contains("Dispatch"))
                            .count();
                        let waits = list.iter().filter(|command| command.name.ends_with("WaitSync")).count();
                        let note = format!(
                            "flow submit queue {this:x} list {handle:x} from lr {:#x} commands {} work {work} waits {waits}",
                            core.cpu.regs[30],
                            list.len()
                        );
                        self.gpu_note(note);
                    }
                    self.submissions += 1;
                    self.pending
                        .entry(this)
                        .or_default()
                        .push_back(QueueItem::List {
                            commands: list,
                            next: 0,
                            descriptor_epoch: self.descriptor_epoch,
                            submission: self.submissions,
                        });
                }
                drop(lists);
                self.pump_queues_handed_on(core)?;
                return Ok(true);
            }
            // nvnTextureGetSwizzle(texture, int* r, int* g, int* b, int* a):
            // the builder's SetSwizzle, or the identity (R, G, B, A: 2, 3, 4,
            // 5 in the numbering nvn_gpu decodes) when never set.
            "nvnTextureGetSwizzle" => {
                let texture = self.object(this, "Texture").map_err(invalid)?;
                let swizzle = texture.builder.get("Swizzle").map_or([2, 3, 4, 5], |value| value.x);
                for (index, component) in swizzle.iter().enumerate() {
                    let out = x[1 + index];
                    if out == 0 {
                        return Err(invalid("null swizzle output".into()));
                    }
                    core.memory.write_u32(out, *component as u32)?;
                }
                return Ok(true);
            }
            // nvnTextureGetSamples(texture) -> int: the builder's SetSamples,
            // 0 (single-sampled) when never set, as SetDefaults leaves it.
            "nvnTextureGetSamples" => {
                let texture = self.object(this, "Texture").map_err(invalid)?;
                core.cpu.regs[0] = texture.builder.get("Samples").map_or(0, |value| value.x[0]);
                return Ok(true);
            }
            "nvnTextureGetStorageClass" => {
                self.object(this, "Texture").map_err(invalid)?;
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            "nvnTextureBuilderGetStorageClass"
            | "nvnTextureBuilderGetZCullStorageSize"
            | "nvnTextureBuilderGetStorageSize"
            | "nvnTextureBuilderGetStorageAlignment"
            => {
                let props = self.bag(this, "TextureBuilder").map_err(invalid)?;
                core.cpu.regs[0] = texture_builder_result(&name, &props).map_err(stop)?;
                return Ok(true);
            }
            "nvnTextureGetStorageSize" => {
                let texture = self.object(this, "Texture").map_err(invalid)?;
                core.cpu.regs[0] = texture_storage(&texture.builder).map_err(stop)?.0;
                return Ok(true);
            }
            // nvnSamplerInitialize(NVNsampler*, const NVNsamplerBuilder*) ->
            // NVNboolean.
            // nvnEventSignal(NVNevent*, mode, u32 value) from the CPU and
            // nvnEventGetValue(const NVNevent*) -> u32: the event is the u32
            // at its storage (memory pool, offset). Mode 0 writes the value
            // and 1 adds it (inferred; the application signals mode 0 with
            // value 0 at main+0x2cb41c).
            "nvnEventSignal" | "nvnEventGetValue" => {
                let address = self.event_address(this).map_err(invalid)?;
                let flow = debug_var_os("ECHORA_GPU_FLOW").is_some() && self.sequencing();
                if name == "nvnEventGetValue" {
                    let value = core.memory.read_u32(address)?;
                    if flow {
                        let note = format!(
                            "flow event {this:x} read {value} from lr {:#x}",
                            core.cpu.regs[30]
                        );
                        self.gpu_note(note);
                    }
                    core.cpu.regs[0] = u64::from(value);
                    return Ok(true);
                }
                let (mode, value) = (x[1] as u32, x[2] as u32);
                if flow {
                    let note = format!(
                        "flow event {this:x} cpu signal mode {mode} value {value} from lr {:#x}",
                        core.cpu.regs[30]
                    );
                    self.gpu_note(note);
                }
                let new = match mode {
                    0 => value,
                    1 => core.memory.read_u32(address)?.wrapping_add(value),
                    _ => return Err(stop(format!("event signal mode {mode} is not modeled"))),
                };
                core.memory.write_u32(address, new)?;
                // The work it releases runs in pieces: the caller lets other
                // threads' calls in between (`resume_replay`).
                self.replay_budget = replay_chunk();
                let pumped = self.pump_queues(core);
                self.replay_budget = None;
                pumped?;
                return Ok(true);
            }
            // nvnEventInitialize(NVNevent*, const NVNeventBuilder*) ->
            // NVNboolean. The builder's storage (memory pool, offset) is
            // recorded; signal and wait calls are modeled as they appear.
            "nvnEventInitialize" => {
                let builder = self.bag(x[1], "EventBuilder").map_err(invalid)?;
                self.initialize(this, "Event", builder).map_err(invalid)?;
                // Where its value lives, for lock-free reads; an event whose
                // storage does not resolve is read with the NVN state (which
                // reports why).
                if let Ok(address) = self.event_address(this) {
                    write_shared(&self.registry).events.insert(this, address);
                }
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            "nvnTexturePoolFinalize" | "nvnSamplerPoolFinalize" => {
                let kind = without_prefix(&name, "nvn").trim_end_matches("Finalize");
                self.object(this, kind).map_err(invalid)?;
                self.forget_object(this);
                self.memory_pools.remove(&this);
                self.object_changed(this, kind);
                match kind {
                    "TexturePool" => {
                        self.texture_descriptors.remove(&this);
                        self.views.retain(|&(pool, _), _| pool != this);
                        self.descriptor_history.retain(|&(pool, _), _| pool != this);
                        self.bump_binding_serial("stat: binding serial by texture pool finalized");
                    }
                    "SamplerPool" => {
                        self.sampler_states.remove(&this);
                        self.descriptor_history.retain(|&(pool, _), _| pool != this);
                        self.bump_binding_serial("stat: binding serial by sampler pool finalized");
                    }
                    _ => {}
                }
                return Ok(true);
            }
            // nvnTexturePoolRegisterTexture / RegisterImage(pool, int id, const
            // NVNtexture*, const NVNtextureView*) and
            // nvnSamplerPoolRegisterSampler(pool, int id, const NVNsampler*) /
            // RegisterSamplerBuilder(pool, int id, const NVNsamplerBuilder*):
            // the descriptor at `id` now describes that object. The host keeps
            // the registration (with the view's properties, read now) instead
            // of writing hardware descriptors into the pool memory.
            "nvnTexturePoolRegisterTexture"
            | "nvnTexturePoolRegisterImage"
            | "nvnSamplerPoolRegisterSampler"
            | "nvnSamplerPoolRegisterSamplerBuilder" => {
                let (kind, rest) = split_name(name).unwrap();
                let count = self.object(this, kind).map_err(invalid)?.builder["Storage"].x[2] as u32;
                let id = x[1] as u32;
                if id >= count {
                    return Err(invalid(format!("descriptor {id} outside a pool of {count}")));
                }
                let mut entry = Args::default();
                let (sampler, view) = match rest {
                    "RegisterSamplerBuilder" => {
                        let bags = read_shared(self.bags.at(x[2]));
                        let builder = bag_in(&bags, x[2], "SamplerBuilder").map_err(invalid)?;
                        (Some(Self::sampler_from_properties(&builder.props)), None)
                    }
                    "RegisterSampler" => {
                        let registry = read_shared(&self.registry);
                        let object = registry.sampler(x[2]).map_err(invalid)?;
                        (Some(Self::sampler_from_properties(&object.builder)), None)
                    }
                    _ => {
                        self.object(x[2], "Texture").map_err(invalid)?;
                        let view = if x[3] != 0 {
                            let bags = read_shared(self.bags.at(x[3]));
                            Some(bag_in(&bags, x[3], "TextureView").map_err(invalid)?.clone())
                        } else {
                            None
                        };
                        (None, Some(view))
                    }
                };
                entry.x[0] = x[2];
                entry.x[1] = u64::from(rest == "RegisterImage");
                // A hardware descriptor captures the texture as it is now:
                // its storage and format tell a later reuse of the
                // structure apart.
                let (storage, format) = self.texture_identity(x[2]).unwrap_or((0, 0));
                // The format, and the present it was registered in (high
                // half, for ECHORA_HANDLE_LOG).
                entry.x[2] = storage;
                entry.x[3] = format & 0xffff_ffff | self.presented_frames << 32;
                if sampler.is_none() {
                    entry.v[0] = self.virtual_texture_address(x[2]).unwrap_or(0);
                }
                let registration = Registration {
                    pool: this,
                    id,
                    sampler,
                    entry,
                    view,
                };
                self.apply_registration(registration);
                return Ok(true);
            }
            // nvn{Texture,Sampler}PoolGetMemoryPool / GetMemoryOffset / GetSize:
            // the initialization arguments (pool, offset, descriptor count).
            "nvnTexturePoolGetMemoryPool"
            | "nvnTexturePoolGetMemoryOffset"
            | "nvnTexturePoolGetSize"
            | "nvnSamplerPoolGetMemoryPool"
            | "nvnSamplerPoolGetMemoryOffset"
            | "nvnSamplerPoolGetSize" => {
                let (kind, rest) = split_name(name).unwrap();
                let storage = self.object(this, kind).map_err(invalid)?.builder["Storage"];
                core.cpu.regs[0] = match rest {
                    "GetMemoryPool" => storage.x[0],
                    "GetMemoryOffset" => storage.x[1],
                    _ => storage.x[2] as u32 as u64,
                };
                return Ok(true);
            }
            // nvnDeviceGet{Texture,TexelFetch,Image,SeparateTexture,
            // SeparateSampler}Handle(device, ...) -> u64 handles shaders use
            // to address descriptors. Packed as Maxwell bindless handles
            // (texture index in bits 0..19, sampler index in bits 20..31;
            // inferred), since translated shaders will decode them that way.
            "nvnDeviceGetTextureHandle" => {
                self.object(this, "Device").map_err(invalid)?;
                let (texture, sampler) = (x[1] as u32, x[2] as u32);
                if texture >= 1 << 20 || sampler >= 1 << 12 {
                    return Err(invalid(format!("handle for {texture}/{sampler}")));
                }
                core.cpu.regs[0] = combined_texture_handle(texture,sampler);
                return Ok(true);
            }
            "nvnDeviceGetTexelFetchHandle"
            | "nvnDeviceGetImageHandle"
            | "nvnDeviceGetSeparateTextureHandle" => {
                self.object(this, "Device").map_err(invalid)?;
                let texture = x[1] as u32;
                if texture >= 1 << 20 {
                    return Err(invalid(format!("handle for texture {texture}")));
                }
                core.cpu.regs[0] = u64::from(texture);
                return Ok(true);
            }
            "nvnDeviceGetSeparateSamplerHandle" => {
                self.object(this, "Device").map_err(invalid)?;
                let sampler = x[1] as u32;
                if sampler >= 1 << 12 {
                    return Err(invalid(format!("handle for sampler {sampler}")));
                }
                core.cpu.regs[0] = u64::from(sampler) << 20;
                return Ok(true);
            }
            // nvnTexture{Flush,Invalidate}Texels(texture, view, region) and
            // nvnBuffer{Flush,Invalidate}MappedRange(buffer, offset, size):
            // CPU cache maintenance. Host storage is coherent.
            "nvnTextureFlushTexels" | "nvnTextureInvalidateTexels" => {
                self.object(this, "Texture").map_err(invalid)?;
                if name == "nvnTextureFlushTexels" {
                    self.gpu_invalidate(0..0, Some(this));
                }
                return Ok(true);
            }
            "nvnBufferInvalidateMappedRange" => {
                let start = {
                    let registry = read_shared(&self.registry);
                    let buffer = registry
                        .buffers
                        .get(&this)
                        .ok_or_else(|| invalid("Buffer is not initialized".into()))?;
                    if x[1].checked_add(x[2]).is_none_or(|end| end > buffer.size) {
                        return Err(invalid(format!(
                            "range {:#x}+{:#x} outside the buffer",
                            x[1], x[2]
                        )));
                    }
                    let pool = registry.pools.get(&buffer.pool).ok_or_else(|| {
                        invalid(format!("MemoryPool {:#x} is not initialized", buffer.pool))
                    })?;
                    pool.storage + buffer.offset + x[1]
                };
                if x[2] != 0 {
                    self.resolve_gpu_written(core, start..start + x[2])
                        .map_err(invalid)?;
                }
                return Ok(true);
            }
            // nvnTextureWriteTexels(const NVNtexture*, const NVNtextureView*,
            // const NVNcopyRegion*, const void* data): the CPU writes tightly
            // packed texels (format blocks, row after row) into the texture's
            // storage. NVNcopyRegion is six ints: x, y, z offsets and width,
            // height, depth (NVN's public layout). Storage is block-linear
            // (buffer textures are linear), so the write is swizzled the way
            // the GPU reads it. Level 0 of a single-layer 1D/2D/rectangle or
            // buffer texture is modeled.
            // nvnTextureReadTexels has the same arguments and copies the
            // other way, into the CPU buffer: from the GPU target when the
            // texture was rendered to, else from guest memory.
            "nvnTextureWriteTexels" | "nvnTextureReadTexels" => {
                let view = if x[1] != 0 {
                    Some(self.bag(x[1], "TextureView").map_err(invalid)?)
                } else {
                    None
                };
                let region = read_region(core, x[2])?;
                let to_texture = name == "nvnTextureWriteTexels";
                let bases = ["Levels", "Layers"].map(|key| {
                    view.as_ref().and_then(|view| view.get(key)).map_or(0, |value| value.x[0])
                });
                let transfer = TexelTransfer {
                    region,
                    bases,
                    strides: [0; 2],
                };
                if to_texture && debug_var_os("ECHORA_GPU_FLOW").is_some() {
                    let mut sample = [0u8; 16];
                    let _ = core.memory.read(x[3], &mut sample);
                    let note = format!(
                        "flow write texels {this:x} region {region:?} from lr {:#x} first {sample:02x?}",
                        core.cpu.regs[30]
                    );
                    self.gpu_note(note);
                }
                if !to_texture && bases == [0; 2] {
                    match self.gpu_read_texels(core, this, transfer, x[3]) {
                        Ok(true) => return Ok(true),
                        Ok(false) => {}
                        Err(error) => self.gpu_note(format!("texel read: {error}")),
                    }
                }
                let copied = self
                    .copy_texels(core, this, transfer, x[3], to_texture)
                    .map_err(|error| error.into_trap(name, core.cpu.pc))?;
                if to_texture {
                    self.gpu_invalidate(0..0, Some(this));
                    self.record_copied_level(this, copied);
                }
                return Ok(true);
            }
            // nvnTexturePoolInitialize / nvnSamplerPoolInitialize(pool, const
            // NVNmemoryPool*, ptrdiff_t offset, int count) -> NVNboolean: the
            // descriptor table lives in the memory pool at offset (each entry
            // is the descriptor size from GetInteger 15/16).
            "nvnTexturePoolInitialize" | "nvnSamplerPoolInitialize" => {
                let storage = self.object(x[1], "MemoryPool").map_err(invalid)?.builder["Storage"];
                let count = x[3] as u32;
                let end = x[2].checked_add(u64::from(count) * 32);
                if count == 0 || end.is_none_or(|end| end > storage.x[1]) {
                    return Err(invalid(format!(
                        "{count} descriptors at {:#x} outside the pool",
                        x[2]
                    )));
                }
                let kind = without_prefix(&name, "nvn")
                    .trim_end_matches("Initialize");
                let mut builder = BTreeMap::new();
                builder.insert("Storage".to_string(), args);
                let null_slot = if kind == "TexturePool" && storage.x[0] != 0 {
                    Some(storage.x[0].checked_add(x[2]).ok_or_else(|| invalid("texture pool address overflows".into()))?)
                } else { None };
                self.initialize(this, kind, builder).map_err(invalid)?;
                if let Some(address) = null_slot {
                    // The guest SDK initializes only the first 32-byte TIC:
                    // invalid format, four ZERO sources, block-linear header.
                    let words = [0x0002_4900u32, 0, 0x0060_0000, 0, 0, 0, 0, 0];
                    if let Err(error) = core.memory.write(address, words.map(u32::to_le_bytes).as_flattened()) {
                        self.forget_object(this);
                        return Err(error);
                    }
                }
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnTextureInitialize(NVNtexture*, const NVNtextureBuilder*) ->
            // NVNboolean. Builder properties are kept for rendering; the
            // texture's storage stays the application's pool memory.
            "nvnTextureInitialize" => {
                // A structure holding no texture yet: nothing remembered can
                // name it (finalizing one moved the epoch already, and a
                // descriptor registers only an initialized texture), so only
                // what is kept for its address goes; a texture made again
                // over a live one changes everything keyed by the epoch.
                if self.objects.contains_key(&this) {
                    self.texture_epoch += 1;
                    self.binding_epoch += 1;
                }
                let builder = self.bag(x[1], "TextureBuilder").map_err(invalid)?;
                self.require_device(&builder).map_err(invalid)?;
                let finalized = self.finalized_storage.remove(&this);
                let previous = self.texture_identity(this).or(finalized);
                if self.objects.get(&this).is_some_and(|o| o.kind == "Texture")
                    && let Some(identity) = self.texture_identity(this)
                {
                    self.retain_texture_object(this, identity, None);
                }
                self.initialize(this, "Texture", builder).map_err(invalid)?;
                // A texture structure reused for other storage or another
                // format: what the GPU kept under its address describes the
                // old texture.
                let identity = self.texture_identity(this);
                let storage = identity.map(|(storage, _)| storage);
                // ECHORA_NVN_TEXTURE_LOG=<low>-<high> (hex) logs only textures
                // whose storage starts in that range.
                let logged = debug_var("ECHORA_NVN_TEXTURE_LOG").ok().is_some_and(|range| {
                    let bounds = range.split_once('-').and_then(|(low, high)| {
                        let parse = |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16).ok();
                        Some((parse(low)?, parse(high)?))
                    });
                    match (bounds, storage) {
                        (Some((low, high)), Some(storage)) => (low..high).contains(&storage),
                        (Some(_), None) => false,
                        (None, _) => true,
                    }
                });
                if self.texture_log.len() < 512 && logged {
                    let get = |key: &str| self.objects[&this].builder.get(key).map_or(0, |v| v.x[0]);
                    self.texture_log.push(format!(
                        "format {} target {} {}x{}x{} levels {} stride {:#x} storage {:#x} after {} frames",
                        get("Format"),
                        get("Target"),
                        get("Width"),
                        get("Height"),
                        get("Depth"),
                        get("Levels"),
                        get("Stride"),
                        storage.unwrap_or(0),
                        self.presented_frames,
                    ));
                }
                if let Some(previous) =
                    previous.filter(|previous| finalized.is_some() || Some(*previous) != identity)
                {
                    self.gpu_move_texture(this, previous, identity)
                        .map_err(stop)?;
                }
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            "nvnTextureFinalize" | "nvnWindowFinalize" => {
                self.texture_epoch += 1;
                match self.texture_storage(this) {
                    Some(base) if name == "nvnTextureFinalize" => {
                        self.binding_evictions.push((this, [base, 0]));
                    }
                    _ => self.binding_epoch += 1,
                }
                let kind = without_prefix(&name, "nvn").trim_end_matches("Finalize");
                self.object(this, kind).map_err(invalid)?;
                if let Some(identity) = self.texture_identity(this) {
                    self.finalized_storage.insert(this, identity);
                    self.retain_texture_object(this, identity, None);
                    self.gpu_move_texture(this, identity, None).map_err(stop)?;
                }
                if kind == "Texture" {
                    self.gpu_forget_texture(this);
                }
                if kind == "Window" {
                    self.window_timing.remove(&this);
                }
                self.forget_object(this);
                self.memory_pools.remove(&this);
                self.object_changed(this, kind);
                self.images.remove(&this);
                return Ok(true);
            }
            // nvnWindowInitialize(NVNwindow*, const NVNwindowBuilder*) ->
            // NVNboolean. SetTextures(builder, count, const NVNtexture* const*)
            // supplies the presentable textures; their pointers are read now.
            "nvnWindowInitialize" => {
                let builder = self.bag(x[1], "WindowBuilder").map_err(invalid)?;
                self.require_device(&builder).map_err(invalid)?;
                let textures = builder
                    .get("Textures")
                    .copied()
                    .ok_or_else(|| invalid("window textures were never set".into()))?;
                let count = textures.x[0];
                if count == 0 || count > WINDOW_TEXTURES as u64 {
                    return Err(invalid(format!("{count} window textures")));
                }
                self.window_timing.remove(&this);
                self.initialize(this, "Window", builder).map_err(invalid)?;
                let mut pointers = Vec::new();
                for index in 0..count {
                    pointers.push(core.memory.read_u64(textures.x[1] + index * 8)?);
                }
                let window = self.objects.get_mut(&this).unwrap();
                for (index, texture) in pointers.iter().enumerate() {
                    let mut entry = Args::default();
                    entry.x[0] = *texture;
                    window.state.insert(format!("Texture{index}"), entry);
                }
                window.state.insert("NextTexture".into(), Args::default());
                self.record_window_resolution(pointers[0]);
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnWindowAcquireTexture(NVNwindow*, NVNsync*, int* index) ->
            // NVNwindowAcquireTextureResult: textures are handed out in order
            // when their previous presentation releases them. The worker takes
            // the wait outside the NVN state lock before making this call.
            "nvnWindowAcquireTexture" => {
                self.object(x[1], "Sync").map_err(invalid)?;
                let delay = self.window_texture_wait(this);
                if !delay.is_zero() {
                    std::thread::sleep(delay);
                }
                let window = self
                    .objects
                    .get_mut(&this)
                    .filter(|object| object.kind == "Window")
                    .ok_or_else(|| invalid("window is not initialized".into()))?;
                let count = window.builder["Textures"].x[0];
                let next = window.state["NextTexture"].x[0];
                window.state.get_mut("NextTexture").unwrap().x[0] = (next + 1) % count;
                core.memory.write_u32(x[2], next as u32)?;
                self.signal_sync(x[1], args);
                core.cpu.regs[0] = 0;
                return Ok(true);
            }
            // nvnQueuePresentTexture(NVNqueue*, NVNwindow*, int index): the
            // presented texture is the frame. With ECHORA_FRAME_DIR set, each
            // presented host image that differs from the last one written is
            // written there as a PPM (frame-<present count>.ppm); GPU frames
            // are sampled (ECHORA_FRAME_EVERY).
            "nvnQueuePresentTexture" => {
                // Presents run under the machine lock, with the page table:
                // pools made since the last one learn their file offsets.
                let mut since = std::time::Instant::now();
                self.share_new_pools(core);
                self.present_lap("stat: present us sharing pools", &mut since);
                self.object(this, "Queue").map_err(invalid)?;
                // The presented image needs the work queued before it (a
                // queued present: the previous present's, so the replay is
                // at most a frame behind).
                if Self::present_queued_mode() {
                    if self.present_pending() {
                        self.present_lap("stat: present us before waiting", &mut since);
                    }
                    while self.present_pending() {
                        self.pump_queues(core)?;
                        if self.present_pending() {
                            self.drain_queues(core)?;
                        }
                    }
                    self.present_lap("stat: present us waiting for the previous present", &mut since);
                } else {
                    self.pump_queues(core)?;
                    self.present_lap("stat: present us running queues", &mut since);
                    self.drain_queues(core)?;
                    self.present_lap("stat: present us draining queues", &mut since);
                }
                // Finishing the previous queued present can reach the limit
                // during this call. Let the machine stop before queuing another.
                if self.present_limit_reached() {
                    return Ok(true);
                }
                let window = self.object(x[1], "Window").map_err(invalid)?;
                let index = x[2] as u32;
                let texture = window
                    .state
                    .get(&format!("Texture{index}"))
                    .ok_or_else(|| invalid(format!("window texture {index} does not exist")))?
                    .x[0];
                self.record_window_present(x[1], index as usize);
                // With a replay thread the present is queued behind the
                // frame's work, as the console queues it, and the frame is
                // shown when the replay reaches it; the caller goes on. The
                // replay thread runs the work (woken after the call), not
                // this call under the machine lock.
                if Self::present_queued_mode() && !self.replaying {
                    self.pending
                        .entry(this)
                        .or_default()
                        .push_back(QueueItem::Present { texture });
                    self.replay_paused = true;
                    return Ok(true);
                }
                self.present_frame(core, this, texture)?;
                return Ok(true);
            }
            // State-only setters on initialized objects: recorded for the
            // presenter and matching getters. nvnWindowSetCrop(window, int x,
            // int y, int width, int height) selects the presented rectangle;
            // nvnWindowSetPresentInterval(window, int) the vsync interval.
            "nvnWindowSetCrop"
            | "nvnWindowSetPresentInterval"
            // SetNumActiveTextures(window, int): how many of the window's
            // textures the application cycles through (its builder's
            // SetNumActiveTextures at run time); the host presents what is
            // presented, so it is recorded only.
            | "nvnWindowSetNumActiveTextures"
            | "nvnTextureSetDebugLabel"
            | "nvnMemoryPoolSetDebugLabel"
            | "nvnQueueSetDebugLabel"
            | "nvnSyncSetDebugLabel"
            | "nvnWindowSetDebugLabel"
            | "nvnTexturePoolSetDebugLabel"
            | "nvnSamplerPoolSetDebugLabel" => {
                let (kind, rest) = split_name(name).unwrap();
                let property = without_prefix(&rest, "Set");
                let object = self
                    .objects
                    .get_mut(&this)
                    .filter(|object| object.kind == kind)
                    .ok_or_else(|| invalid(format!("{kind} is not initialized")))?;
                object.state.insert(property.into(), args);
                return Ok(true);
            }
            // nvnWindowGetCrop(const NVNwindow*, NVNrectangle* out): four ints
            // (x, y, width, height); the full first texture until SetCrop.
            "nvnWindowGetCrop" => {
                let window = self.object(this, "Window").map_err(invalid)?;
                let crop = match window.state.get("Crop") {
                    Some(crop) => [crop.x[0], crop.x[1], crop.x[2], crop.x[3]].map(|v| v as u32),
                    None => {
                        let texture = window.state["Texture0"].x[0];
                        let (width, height) = self.texture_extent(texture).map_err(stop)?;
                        [0, 0, width, height]
                    }
                };
                for (index, value) in crop.iter().enumerate() {
                    core.memory.write_u32(x[1] + index as u64 * 4, *value)?;
                }
                return Ok(true);
            }
            // nvnProgramInitialize(NVNprogram*, NVNdevice*) -> NVNboolean.
            "nvnProgramInitialize" => {
                self.object(x[1], "Device").map_err(invalid)?;
                self.initialize(this, "Program", BTreeMap::new())
                    .map_err(invalid)?;
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnProgramSetShaders(NVNprogram*, int count, const
            // NVNshaderData*) -> NVNboolean. Each 16-byte entry is the GPU
            // address of a compiled stage and a pointer to its control
            // section (inferred from the 16-byte stride at the call sites).
            // The stages are kept for shader translation; nothing is
            // compiled yet, so the program always links.
            // nvnProgramSetShadersExt: the same with 24-byte entries, whose
            // first two fields are SetShaders' and the third a further u64
            // the application copies from its shader record (main+0x12a4798).
            "nvnProgramSetShaders" | "nvnProgramSetShadersExt" => {
                self.object(this, "Program").map_err(invalid)?;
                let stride = if name.ends_with("Ext") { 24 } else { 16 };
                self.set_program_shaders(core, this, x[1], x[2], stride)?;
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            // nvnProgramInitializeFromBuilder(NVNprogram*, const
            // NVNprogramBuilder*) -> NVNboolean: Initialize with the
            // builder's device, then its SetShaders(count, data), read now
            // (the application calls it right after setting them).
            "nvnProgramInitializeFromBuilder" => {
                let builder = self.bag(x[1], "ProgramBuilder").map_err(invalid)?;
                self.require_device(&builder).map_err(invalid)?;
                let shaders = builder
                    .get("Shaders")
                    .copied()
                    .ok_or_else(|| stop("program builder has no shaders".into()))?;
                self.initialize(this, "Program", builder).map_err(invalid)?;
                self.set_program_shaders(core, this, shaders.x[0], shaders.x[1], 16)?;
                core.cpu.regs[0] = 1;
                return Ok(true);
            }
            "nvnProgramSetDebugLabel" => {
                let program = self
                    .objects
                    .get_mut(&this)
                    .filter(|object| object.kind == "Program")
                    .ok_or_else(|| invalid("program is not initialized".into()))?;
                program.state.insert("DebugLabel".into(), args);
                return Ok(true);
            }
            "nvnProgramFinalize"
            | "nvnSyncFinalize"
            | "nvnQueueFinalize"
            | "nvnMemoryPoolFinalize" => {
                let kind = without_prefix(&name, "nvn").trim_end_matches("Finalize");
                // Destructors finalize embedded objects that may never have
                // been initialized (main+0x3b61ab4 finalizes two buffers of
                // every instance); the driver tolerates that, so it is a
                // counted no-op.
                if !self.objects.contains_key(&this) {
                    *self.skipped_work.entry(format!("{kind} finalized uninitialized")).or_default() += 1;
                    return Ok(true);
                }
                self.object(this, kind).map_err(invalid)?;
                if kind == "MemoryPool" {
                    let mut registry = write_shared(&self.registry);
                    if registry.pools.get(&this).is_some_and(|pool| pool.buffers > 0) {
                        return Err(stop("memory pool finalized while buffers use it".into()));
                    }
                    let pool = registry.pools.remove(&this);
                    // Events whose storage was in the pool resolve no more.
                    if let Some(pool) = pool {
                        registry
                            .events
                            .retain(|_, address| !(pool.storage..pool.storage + pool.size).contains(address));
                    }
                }
                if kind == "MemoryPool" {
                    let [base, size, _, _] = self.objects[&this]
                        .builder
                        .get("Storage")
                        .map_or([0; 4], |storage| storage.x);
                    // ECHORA_UNPOOLED_LOG: finalized pools' GPU ranges.
                    if debug_var_os("ECHORA_UNPOOLED_LOG").is_some() {
                        let object = &self.objects[&this];
                        if let (Some(gpu), Some(storage)) =
                            (object.state.get("GpuAddress"), object.builder.get("Storage"))
                        {
                            self.finalized_pools.push((
                                gpu.x[0],
                                storage.x[1],
                                self.presented_frames,
                            ));
                            let range = gpu.x[0]..gpu.x[0] + storage.x[1];
                            let mut stale: Vec<&str> = self
                                .render
                                .named_storage_bindings()
                                .chain(self.render.named_uniform_bindings())
                                .filter(|(_, bind)| range.contains(&bind.x[3]))
                                .map(|(key, _)| key)
                                .collect();
                            stale.sort_unstable();
                            if !stale.is_empty() {
                                eprintln!(
                                    "unpooled finalize present {} pool {:#x}+{:#x} leaves bound {stale:?}",
                                    self.presented_frames, gpu.x[0], storage.x[1]
                                );
                            }
                        }
                    }
                    // Another live pool over the same memory loses the
                    // shared span with it (spans are kept by base): it is
                    // shared again at the next present.
                    let others: Vec<u64> = self
                        .memory_pools
                        .iter()
                        .filter_map(|(&other, &known)| {
                            (other != this
                                && self.pool_allocation(other, known)
                                    .is_some_and(|pool| pool.storage == base))
                            .then_some(other)
                        })
                        .collect();
                    self.gpu_forget_pool(base, others.is_empty());
                    if let Some(&Some(pool)) = self.memory_pools.get(&this)
                        && let Some(gpu) = pool.gpu
                        && base != 0
                    {
                        let recorded = self.gpu.as_mut().map_or(0, |backend| {
                            backend.forget_reports(&(gpu..gpu + size));
                            backend.renderer.recorded_serial()
                        });
                        // Bound the history even for workloads that never repeat a mapping.
                        const KEPT: usize = (64 << 10) / size_of::<(u64, PoolAllocation)>();
                        if self.retired_pool_addresses.len() >= KEPT {
                            self.retired_pool_addresses.pop_front();
                        }
                        self.retired_pool_addresses.push_back((recorded, pool));
                    }
                    if base != 0 && !others.is_empty() {
                        // ECHORA_POOL_SHARE_LOG (debugging, works without a
                        // GPU): each such finalize.
                        if debug_var_os("ECHORA_POOL_SHARE_LOG").is_some() {
                            eprintln!(
                                "pool share: present {} finalize {this:#x} over {base:#x} leaves live {others:x?}",
                                self.presented_frames
                            );
                        }
                        self.new_pools.extend(others);
                    }
                    self.code_pools.remove(&this);
                    if base != 0 {
                        self.stage_cache.get_mut().invalidate(&(base..base + size));
                    }
                    self.flush_epoch += 1;
                    self.pool_epoch += 1;
                }
                if kind == "Sync" {
                    let mut registry = write_shared(&self.registry);
                    registry.unsignaled.remove(&this);
                    registry.signaled.remove(&this);
                }
                self.forget_object(this);
                self.memory_pools.remove(&this);
                self.object_changed(this, kind);
                return Ok(true);
            }
            _ => {}
        }
        // Calls on a recording command buffer are recorded for execution at
        // submission, with any data NVN reads through pointers captured now.
        if let Some(rest) = name.strip_prefix("nvnCommandBuffer") {
            let buffer = (!COMMAND_BUFFER_MANAGEMENT.contains(&rest))
                .then(|| read_shared(&self.command_buffers).get(&this).cloned())
                .flatten();
            if let Some(mut object) = buffer.as_ref().map(|buffer| lock_shared(buffer))
                && let Some(recording) = &mut object.recording
            {
                let mut notes = Vec::new();
                let flow = debug_var_os("ECHORA_GPU_FLOW").is_some();
                record_command(
                    intern(name),
                    rest,
                    core,
                    &self.bags,
                    recording,
                    flow.then_some(&mut notes),
                )?;
                drop(object);
                for note in notes {
                    self.gpu_note(note);
                }
                return Ok(true);
            }
        }
        // Generic builder-style property bags: SetDefaults / Set<Prop> /
        // Get<Prop> on structures the application only reaches through these
        // calls. Getters return what the matching setter stored; a property
        // that was never set stops explicitly (defaults are not modeled).
        let Some((kind, rest)) = split_name(name) else {
            return Ok(false);
        };
        // Sampler getters that write through output pointers (X1.. in
        // order): nvnSampler[Builder]GetLodClamp(s, float* min, float* max),
        // GetMinMagFilter(s, int* min, int* mag), GetWrapMode(s, int* s,
        // int* t, int* r) and GetCompare(s, int* mode, int* function). They
        // return what the matching setter stored (floats in V0/V1).
        if matches!(kind, "Sampler" | "SamplerBuilder") {
            if matches!(
                rest,
                "GetBorderColor" | "GetBorderColori" | "GetBorderColorui"
            ) {
                let props = if kind == "Sampler" {
                    read_shared(&self.registry)
                        .sampler(this)
                        .map_err(invalid)?
                        .builder
                        .clone()
                } else {
                    self.bag(this, "SamplerBuilder").map_err(invalid)?
                };
                let words = props.get("BorderColor").map_or([0; 4], |value| value.x);
                for (index, word) in words.iter().enumerate() {
                    core.memory
                        .write_u32(x[1] + index as u64 * 4, *word as u32)?;
                }
                return Ok(true);
            }
            let outputs = match rest {
                "GetLodClamp" => Some((2, true)),
                "GetMinMagFilter" | "GetCompare" => Some((2, false)),
                "GetWrapMode" => Some((3, false)),
                _ => None,
            };
            if let Some((count, floats)) = outputs {
                let property = &rest[3..];
                let props = if kind == "Sampler" {
                    read_shared(&self.registry)
                        .sampler(this)
                        .map_err(invalid)?
                        .builder
                        .clone()
                } else {
                    self.bag(this, "SamplerBuilder").map_err(invalid)?
                };
                let Some(value) = props.get(property).copied().or(sampler_default(property)) else {
                    return Err(stop(format!("{property} was never set")));
                };
                for index in 0..count {
                    let out = x[1 + index];
                    if out == 0 {
                        return Err(invalid("null output".into()));
                    }
                    let word = if floats {
                        value.v[index] as u32
                    } else {
                        value.x[index] as u32
                    };
                    core.memory.write_u32(out, word)?;
                }
                return Ok(true);
            }
        }
        // Fixed-function state objects (nvn<Kind>State) are plain structures
        // the application configures with SetDefaults/Set and binds by
        // pointer, like builders.
        let bag_like =
            kind.ends_with("Builder") || kind == "TextureView" || kind.ends_with("State");
        if bag_like && bag_call(&self.bags, core, name, kind, rest, this, args)? {
            return Ok(true);
        }
        // Generic getters on initialized objects for properties their
        // builder set (nvn<Kind>Get<Prop> after nvn<Kind>BuilderSet<Prop>).
        if kind == "CommandBuffer" {
            return command_buffer_call(self.command_buffer_state(), name, rest, core);
        }
        if let Some(property) = rest.strip_prefix("Get") {
            let registry;
            let object = if kind == "Sampler" {
                registry = read_shared(&self.registry);
                registry.samplers.get(&this)
            } else {
                self.objects.get(&this)
            };
            if let Some(object) = object.filter(|object| object.kind == kind) {
                let default = match kind {
                    "Sampler" => sampler_default(property),
                    "Texture" => texture_default(property),
                    _ => None,
                };
                if let Some(value) = object
                    .state
                    .get(property)
                    .or(object.builder.get(property))
                    .or(default.as_ref())
                {
                    core.cpu.regs[0] = value.x[0];
                    core.cpu.vectors[0] = u128::from(value.v[0]);
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Run queued work on every queue until none can advance: a queue stops
    /// at a wait that does not hold, and work another queue runs (a
    /// SignalEvent, a fence) may let it continue.
    fn pump_queues(&mut self, core: &mut Guest) -> Result<(), Trap> {
        let mut queues = std::mem::take(&mut self.replay_queue_keys);
        let result = self.pump_queue_snapshot(core, &mut queues);
        queues.clear();
        self.replay_queue_keys = queues;
        result
    }

    fn pump_queue_snapshot(&mut self, core: &mut Guest, queues: &mut Vec<u64>) -> Result<(), Trap> {
        self.replay_paused = false;
        self.replay_waiting_on_inputs = None;
        loop {
            let mut progressed = false;
            queues.clear();
            queues.extend(self.pending.keys().copied());
            for &queue in queues.iter() {
                progressed |= self.run_queue(queue, core, false)?;
                if self.replay_paused {
                    return Ok(());
                }
            }
            if !progressed {
                self.pending.retain(|_, work| !work.is_empty());
                return Ok(());
            }
        }
    }

    /// Show the presented `texture` (queue `this`): the frame count, the
    /// window, its submission, and the captures and dumps switches ask for.
    fn present_frame(&mut self, core: &mut Guest, this: u64, texture: u64) -> Result<bool, Trap> {
        let name = "nvnQueuePresentTexture";
        // The renderer's counts since the last present reach the
        // statistics (draws no longer forward them one by one).
        if let Some(backend) = self.gpu() {
            for (stat, amount) in backend.renderer.take_stats() {
                backend.stat(stat, amount);
            }
        }
        let invalid = |message: String| Trap::InvalidState {
            message: format!("{name}: {message}"),
        };
        let pc = core.cpu.pc;
        let stop = move |message: String| Trap::UnsupportedService {
            pc,
            service: "nvn".into(),
            command_id: None,
            message: format!("{name}: {message}"),
        };
        let mut since = std::time::Instant::now();
        if debug_var_os("ECHORA_GPU_FLOW").is_some() {
            let note = format!("flow present queue {this:x} texture {texture:x}");
            self.gpu_note(note);
        }
        if !self.replaying && self.frame_capture.is_some() {
            self.replay_captured_frame(core, texture).map_err(stop)?;
        }
        self.presented_frames += 1;
        self.release_present_upload_texels();
        crate::timeline::present(self.presented_frames);
        static RECORD_PRESENTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *RECORD_PRESENTS.get_or_init(|| {
            std::env::var_os("ECHORA_PRESENT_INTERVALS").is_some_and(|value| value == "1")
        }) {
            self.note_present_time(std::time::Instant::now());
        }
        self.arm_call_watch();
        // ECHORA_PRESENT_RATE=N: every N presents, the count, the
        // seconds since the first present and the rate over those N.
        if let Some(every) = debug_var("ECHORA_PRESENT_RATE")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|every| *every > 0)
            && self.presented_frames.is_multiple_of(every)
        {
            static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
            let now = std::time::Instant::now();
            let start = *START.get_or_init(|| now);
            let mut last = LAST
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let window = last.map_or(0.0, |last| (now - last).as_secs_f64());
            *last = Some(now);
            eprintln!(
                "presents: {} at {:.1} s, {:.1}/s over the last {every}",
                self.presented_frames,
                (now - start).as_secs_f64(),
                if window > 0.0 {
                    every as f64 / window
                } else {
                    0.0
                }
            );
        }
        // A line every 500 presents: where a long run is.
        if self.presented_frames.is_multiple_of(500) {
            eprintln!("present {}", self.presented_frames);
        }
        self.present_lap("stat: present us bookkeeping", &mut since);
        if self.gpu().is_some() {
            self.gpu_present_window(texture).map_err(stop)?;
            self.present_lap("stat: present us window", &mut since);
            self.gpu_capture_thumbnail(texture).map_err(stop)?;
            // A frame's work is submitted by its present, windowed or
            // not: headless runs otherwise gathered hundreds of
            // frames into one GPU job, which the kernel's 10 s job
            // limit ended with a whole-GPU reset.
            self.gpu_submit().map_err(stop)?;
            self.present_lap("stat: present us submitting", &mut since);
        }
        // ECHORA_CAPTURE_EVERY=N with ECHORA_CAPTURE_DIR (echora run
        // sets it beside the report): the first and every N-th
        // presented image as frame-<present>.png, unchanged frames
        // included, so a run shows what was on screen. N=0 is off.
        if let Some(directory) = debug_var_os("ECHORA_CAPTURE_DIR") {
            let selected = debug_var_os("ECHORA_CAPTURE_PRESENTS").and_then(|s| s.to_str());
            let every = debug_var_os("ECHORA_CAPTURE_EVERY")
                .and_then(|s| s.to_str()?.parse().ok())
                .unwrap_or(0);
            let disabled = self
                .skipped_work
                .get("rendering disabled")
                .copied()
                .unwrap_or(0);
            // ECHORA_CAPTURE_FROM=N (debugging): only from present N
            // (dense captures of one scene).
            let from = debug_var("ECHORA_CAPTURE_FROM")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(0);
            if capture_present(self.presented_frames, selected, every, from) {
                let image = if self.gpu().is_some() {
                    self.gpu_read_back(texture).map_err(stop)?
                } else {
                    self.images.get(&texture).cloned()
                };
                if let Some(image) = image {
                    eprintln!(
                        "capture present {} window texture {texture:#x} {}x{} mean {:.4} forced waits {:?} disabled this frame {} draws into it {}",
                        self.presented_frames,
                        image.width,
                        image.height,
                        image
                            .texels
                            .iter()
                            .map(|texel| texel[0] + texel[1] + texel[2])
                            .sum::<f32>()
                            / (3 * image.texels.len().max(1)) as f32,
                        self.forced_waits,
                        disabled - self.disabled_before_present,
                        self.frame_target_draws.get(&texture).copied().unwrap_or(0)
                    );
                    let directory = std::path::Path::new(&directory);
                    std::fs::create_dir_all(directory).map_err(|error| {
                        invalid(format!("create {}: {error}", directory.display()))
                    })?;
                    let path = directory.join(format!("frame-{:05}.png", self.presented_frames));
                    self.png_capture.write(path, image)?;
                }
            }
        }
        self.frame_target_draws.clear();
        self.disabled_before_present = self
            .skipped_work
            .get("rendering disabled")
            .copied()
            .unwrap_or(0);
        if self.gpu().is_some() {
            self.gpu_dump_targets().map_err(stop)?;
        }
        if self.gpu().is_some() {
            self.log_cache_sizes();
        }
        if let Some(directory) = debug_var_os("ECHORA_FRAME_DIR") {
            // Reading back, encoding and hashing a frame costs more
            // than rendering it: only every ECHORA_FRAME_EVERY-th
            // present (default 60) and the first are written.
            let every = debug_var("ECHORA_FRAME_EVERY")
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(60)
                .max(1);
            if self.presented_frames != 1 && !self.presented_frames.is_multiple_of(every) {
                return Ok(true);
            }
            if self.gpu().is_some() {
                if let Some(image) = self.gpu_read_back(texture).map_err(stop)? {
                    self.images.insert(texture, image);
                }
            }
            let image = self.images.get(&texture).ok_or_else(|| {
                stop(format!("presented texture {texture:#x} was never rendered"))
            })?;
            let directory = std::path::Path::new(&directory);
            std::fs::create_dir_all(directory)
                .map_err(|error| invalid(format!("create {}: {error}", directory.display())))?;
            let ppm = image.ppm();
            let hash = {
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                ppm.hash(&mut hasher);
                hasher.finish()
            };
            if self.last_frame_hash == Some(hash) {
                return Ok(true);
            }
            self.last_frame_hash = Some(hash);
            let path = directory.join(format!("frame-{:05}.ppm", self.presented_frames));
            std::fs::write(&path, ppm)
                .map_err(|error| invalid(format!("write {}: {error}", path.display())))?;
        }
        Ok(true)
    }

    /// Cumulative counters while holding the machine and NVN locks.
    /// Active workers credit their guest steps at host boundaries.
    pub(crate) fn log_frame_work(&self, thread: u64, steps: u64, guest: u64, lock: u64) {
        let Some(backend) = &self.gpu else { return };
        let Some(at) = self.present_timestamps_us.last() else {
            return;
        };
        eprintln!(
            "frame-work {} {at} {thread} {steps} {guest} {lock} {} {} {} {} {}",
            self.presented_frames,
            backend.replay_time.as_micros(),
            backend.replay_lock_wait.as_micros(),
            backend.stat_value("stat: replay finished us for nvnMemoryPoolFinalize"),
            backend.stat_value("stat: pool wait preemptions"),
            self.gpu_draw_count(),
        );
    }

    fn note_present_time(&mut self, now: std::time::Instant) {
        let first = *self.first_timed_present.get_or_insert(now);
        self.present_timestamps_us
            .push(now.saturating_duration_since(first).as_micros() as u64);
    }

    /// With a replay thread: presents are queued behind the frame's work
    /// (`QueueItem::Present`).
    pub fn present_queued_mode() -> bool {
        Self::replay_thread() && debug_var_os("ECHORA_PRESENT_NOW").is_none()
    }

    pub(crate) fn present_limit_reached(&self) -> bool {
        self.present_limit
            .is_some_and(|limit| self.presented_frames >= limit)
    }

    /// With a replay thread, before an invalidate: the GPU submission its
    /// read waits for (`gpu_read_wait_serial`), which the caller waits for
    /// without holding the NVN state.
    pub fn read_wait_serial(&mut self) -> Result<Option<(u64, u64)>, Trap> {
        self.gpu_read_wait_serial()
            .map_err(|message| Trap::InvalidState { message })
    }

    /// Narrow the pre-wait with the arguments to InvalidateMappedRange.
    pub(crate) fn pool_read_wait_serial(
        &mut self,
        pool: u64,
        offset: u64,
        length: u64,
    ) -> Result<Option<(u64, u64)>, Trap> {
        if let Some(writer) = self.earlier_pool_writer(pool, offset, length) {
            if writer <= self.gpu_completed_serial() {
                return Ok(None);
            }
            // A strictly earlier submission is already queued. The latest
            // observable marker belongs to later work. Use the writer's fence.
            if let Some(backend) = self.gpu.as_mut() {
                backend.stat("stat: pool reads waiting for an earlier writer", 1);
            }
            return Ok(Some((writer, 0)));
        }
        self.read_wait_serial()
    }

    /// With a replay thread, before nvnSyncWait on `sync`: the submission
    /// holding its fence when it has signaled and the GPU may not have
    /// finished it yet (submitted if still recording), which the caller
    /// waits for without holding the NVN state.
    pub fn sync_wait_serial(&mut self, sync: u64) -> Result<Option<(u64, u64)>, Trap> {
        let Some(recorded) = self
            .objects
            .get(&sync)
            .filter(|object| object.state.contains_key("Signaled"))
            .and_then(|object| object.state.get("GpuSerial"))
            .copied()
        else {
            return Ok(None);
        };
        let (serial, marker) = (recorded.x[0], recorded.x[1]);
        if self.gpu_completed_serial() >= serial || self.gpu_marker_done(marker) {
            return Ok(None);
        }
        self.gpu_submit_through(serial)
            .map_err(|message| Trap::InvalidState { message })?;
        Ok(Some((serial, marker)))
    }

    #[cfg(test)]
    pub(crate) fn create_pending_sync_for_test(&mut self, sync: u64) -> bool {
        let Ok(Some(backend)) = gpu::Backend::create(None) else {
            return false;
        };
        self.gpu = Some(backend);
        self.gpu_checked = true;
        assert!(self.initialize(sync, "Sync", BTreeMap::new()).is_ok());
        self.signal_sync(sync, Args::default());
        // An outstanding serial without a submitted batch leaves the fence
        // pending indefinitely, without stalling a Vulkan device.
        self.objects
            .get_mut(&sync)
            .expect("test sync")
            .state
            .insert(
                "GpuSerial".into(),
                Args {
                    x: [1, 0, 0, 0],
                    ..Default::default()
                },
            );
        true
    }

    /// A mapped read may wait on an already submitted batch outside
    /// the NVN lock. A marker can pass before the end of its batch.
    pub(crate) fn pool_submission_wait(
        &mut self,
        serial: u64,
        marker: u64,
    ) -> Result<Option<echora_gpu::renderer::SubmissionWait>, Trap> {
        let Some(backend) = self.gpu.as_mut() else {
            return Ok(None);
        };
        if marker != 0 || serial > backend.renderer.flushes {
            return Ok(None);
        }
        let wait = backend
            .renderer
            .submission_wait(serial)
            .map_err(|message| Trap::InvalidState { message })?;
        if wait.is_some() {
            backend.stat("stat: mapped reads waiting on the submission timeline", 1);
        }
        Ok(wait)
    }

    /// Whether submission `serial` has finished (noting finished ones).
    pub fn submission_done(&mut self, serial: u64, marker: u64) -> Result<bool, Trap> {
        if self.gpu_marker_done(marker) {
            return Ok(true);
        }
        self.gpu_poll_completed()
            .map_err(|message| Trap::InvalidState { message })?;
        Ok(self.gpu_completed_serial() >= serial)
    }

    /// Check the fence's current state without submitting more work.
    fn poll_sync(&mut self, sync: u64) -> Result<bool, Trap> {
        let sync = self
            .object(sync, "Sync")
            .map_err(|message| Trap::InvalidState {
                message: format!("nvnSyncWait: {message}"),
            })?;
        if !sync.state.contains_key("Signaled") {
            return Ok(false);
        }
        let (serial, marker) = sync.state.get("GpuSerial").map_or_else(
            || (self.gpu_recorded_serial(), 0),
            |recorded| (recorded.x[0], recorded.x[1]),
        );
        if self.gpu_completed_serial() >= serial {
            return Ok(true);
        }
        self.submission_done(serial, marker)
    }

    /// Whether an NVN object lives at `address`.
    pub fn holds_object(&self, address: u64) -> bool {
        self.objects.contains_key(&address)
    }

    /// Whether texture or sampler pool `pool` already has a descriptor
    /// registered at `id` (a registration there replaces one queued work may
    /// name).
    pub fn descriptor_registered(&self, pool: u64, id: u64) -> bool {
        let Some(object) = self.objects.get(&pool) else {
            return true;
        };
        let Ok(id) = u32::try_from(id) else {
            return false;
        };
        if object.kind == "SamplerPool" {
            self.sampler_states
                .get(&pool)
                .is_some_and(|entries| entries.contains_key(&id))
        } else {
            self.texture_descriptor(pool, id).is_some()
        }
    }

    fn texture_descriptor(&self, pool: u64, id: u32) -> Option<&Args> {
        self.texture_descriptors.get(&pool)?.get(id)
    }

    fn previous_descriptor(&self, pool: u64, id: u32) -> Option<&ReplacedRegistration> {
        let epoch = self.render.descriptor_epoch?;
        if epoch == self.descriptor_epoch {
            return None;
        }
        let changes = self.descriptor_history.get(&(pool, id))?;
        changes
            .get(changes.partition_point(|change| change.epoch <= epoch))
            .map(|change| &change.registration)
    }

    fn render_texture_descriptor(&self, pool: u64, id: u32) -> Option<&Args> {
        match self.previous_descriptor(pool, id) {
            Some(ReplacedRegistration::Texture { entry, .. }) => Some(entry),
            Some(ReplacedRegistration::DefaultNullTexture) => None,
            _ => self.texture_descriptor(pool, id),
        }
    }

    fn render_texture_view(&self, pool: u64, id: u32) -> Option<&Bag> {
        match self.previous_descriptor(pool, id) {
            Some(ReplacedRegistration::Texture { view, .. }) => view.as_ref(),
            Some(ReplacedRegistration::DefaultNullTexture) => None,
            _ => self.views.get(&(pool, id)),
        }
    }

    fn render_sampler_descriptor(&self, pool: u64, id: u32) -> Option<&echora_gpu::draw::Sampler> {
        match self.previous_descriptor(pool, id) {
            Some(ReplacedRegistration::Sampler(sampler)) => Some(sampler),
            _ => self.sampler_states.get(&pool)?.get(&id),
        }
    }

    fn select_descriptors(&mut self, epoch: u64) {
        if self.render.descriptor_epoch != Some(epoch) {
            self.render.descriptor_epoch = Some(epoch);
            self.binding_memo.1.clear();
            self.pool_inputs += 1;
        }
    }

    fn resume_descriptor_visibility(&mut self) {
        if std::mem::take(&mut self.render.blocked_on_wait) {
            self.render.descriptors_after_wait = self.descriptor_epoch;
        }
    }

    /// Whether texture pool `pool`'s RegisterTexture or RegisterImage
    /// (`image`) of `texture` with view `view` at `id` would write the
    /// descriptor already there: the same texture, as it is now (storage
    /// and format), the same kind and the same view. Queued work reading
    /// that descriptor reads the same either way.
    pub fn registration_unchanged(
        &self,
        pool: u64,
        id: u64,
        texture: u64,
        view: u64,
        image: bool,
    ) -> bool {
        let Some(entry) = u32::try_from(id)
            .ok()
            .and_then(|id| self.texture_descriptor(pool, id))
        else {
            return false;
        };
        let (storage, format) = self.texture_identity(texture).unwrap_or((0, 0));
        if entry.x[0] != texture
            || entry.x[1] != u64::from(image)
            || entry.x[2] != storage
            || entry.x[3] & 0xffff_ffff != format & 0xffff_ffff
            || entry.v[0] != self.virtual_texture_address(texture).unwrap_or(0)
        {
            return false;
        }
        let registered = self.views.get(&(pool, id as u32));
        if view == 0 {
            return registered.is_none();
        }
        let Some(registered) = registered else {
            return false;
        };
        read_shared(self.bags.at(view))
            .get(&view)
            .is_some_and(|bag| bag == registered)
    }

    fn oldest_descriptor_epoch(&self) -> Option<u64> {
        let submitted = self.pending.values().filter_map(|work| {
            work.iter().find_map(|item| match item {
                QueueItem::List {
                    descriptor_epoch, ..
                } => Some(*descriptor_epoch),
                _ => None,
            })
        });
        let captured = self
            .frame_capture
            .as_ref()
            .map(|capture| capture.oldest_descriptor_epoch);
        submitted.chain(captured).min()
    }

    /// How many queues have work still to run.
    pub fn pending_queues(&self) -> usize {
        self.pending
            .values()
            .filter(|work| !work.is_empty())
            .count()
    }

    fn replace_texture_descriptor(
        &mut self,
        pool: u64,
        id: u32,
        entry: Args,
        view: Option<&Option<Bag>>,
    ) {
        let previous = self
            .texture_descriptors
            .entry(pool)
            .or_default()
            .insert(id, entry);
        let Some(previous) = previous else {
            // The native pool initializer already populated slot zero. Older
            // submissions must still see it after the first explicit write.
            if id == 0 {
                self.replace_descriptor(pool, id, |_| ReplacedRegistration::DefaultNullTexture);
            }
            return;
        };
        let current_view = self.views.get(&(pool, id));
        if previous.x[..3] == entry.x[..3]
            && previous.x[3] as u32 == entry.x[3] as u32
            && previous.v[0] == entry.v[0]
            && view.is_none_or(|view| view.as_ref() == current_view)
        {
            return;
        }
        self.replace_descriptor(pool, id, |nvn| ReplacedRegistration::Texture {
            entry: previous,
            view: nvn.views.get(&(pool, id)).cloned(),
        });
    }

    /// Only clone a replaced registration while a submitted list or capture
    /// can still use it. Both descriptor kinds share the submission's epoch.
    fn replace_descriptor(
        &mut self,
        pool: u64,
        id: u32,
        previous: impl FnOnce(&Self) -> ReplacedRegistration,
    ) {
        let oldest = self.oldest_descriptor_epoch();
        self.descriptor_epoch += 1;
        let Some(oldest) = oldest else {
            self.descriptor_history.clear();
            return;
        };
        let registration = previous(self);
        self.descriptor_history.retain(|_, versions| {
            let first_live = versions.partition_point(|version| version.epoch <= oldest);
            versions.drain(..first_live);
            !versions.is_empty()
        });
        self.descriptor_history
            .entry((pool, id))
            .or_default()
            .push(PreviousDescriptor {
                epoch: self.descriptor_epoch,
                registration,
            });
    }

    /// Make descriptor `registration.id` of its pool describe its object:
    /// handles naming it resolve anew (texture ids are bits 0..20 of a
    /// handle, sampler ids bits 20..32).
    fn apply_registration(&mut self, registration: Registration) {
        let Registration {
            pool,
            id,
            sampler,
            entry,
            view,
        } = registration;
        self.binding_memo.1.evict_slot(id, sampler.is_some());
        for (_, memo) in self.queue_memos.values_mut() {
            memo.evict_slot(id, sampler.is_some());
        }
        self.pool_inputs += 1;
        if let Some(sampler) = sampler {
            let previous = self
                .sampler_states
                .entry(pool)
                .or_default()
                .insert(id, sampler);
            if let Some(previous) = previous.filter(|value| *value != sampler) {
                self.replace_descriptor(pool, id, |_| ReplacedRegistration::Sampler(previous));
            }
        } else if self.objects.contains_key(&pool) {
            self.replace_texture_descriptor(pool, id, entry, view.as_ref());
        }
        match view {
            Some(Some(view)) => {
                self.views.insert((pool, id), view);
            }
            Some(None) => {
                self.views.remove(&(pool, id));
            }
            None => {}
        }
    }

    /// A visible, synchronized window holds queued textures for the guest's
    /// requested number of display intervals. Other work can continue while
    /// those textures are owned by the display.
    fn record_window_present(&mut self, address: u64, index: usize) {
        if !self.gpu_has_presenter() || !crate::settings::wait_for_vsync() {
            self.window_timing.remove(&address);
            return;
        }
        let window = &self.objects[&address];
        let interval = window
            .state
            .get("PresentInterval")
            .or(window.builder.get("PresentInterval"))
            .map_or(1, |value| value.x[0] as i32);
        if !(1..=5).contains(&interval) {
            self.window_timing.remove(&address);
            return;
        }
        self.window_timing.entry(address).or_default().present(
            index,
            std::time::Instant::now(),
            interval as u32,
        );
    }

    pub(crate) fn window_texture_wait(&self, address: u64) -> std::time::Duration {
        if crate::window::STOP_REQUESTED.load(std::sync::atomic::Ordering::Acquire) {
            return std::time::Duration::ZERO;
        }
        self.window_timing
            .get(&address)
            .and_then(|timing| {
                let index = self.objects.get(&address)?.state.get("NextTexture")?.x[0] as usize;
                timing.releases.get(index).copied().flatten()
            })
            .map_or(std::time::Duration::ZERO, |at| {
                at.saturating_duration_since(std::time::Instant::now())
            })
    }

    /// Whether a queued present has not been shown yet.
    pub fn present_pending(&self) -> bool {
        self.pending
            .values()
            .flatten()
            .any(|item| matches!(item, QueueItem::Present { .. }))
    }

    /// `pump_queues`, which with a replay thread runs one piece and leaves
    /// the rest to it (`resume_replay`).
    fn pump_queues_handed_on(&mut self, core: &mut Guest) -> Result<(), Trap> {
        if !Self::replay_thread() {
            return self.pump_queues(core);
        }
        self.replay_budget = replay_chunk();
        let pumped = self.pump_queues(core);
        self.replay_budget = None;
        pumped
    }

    /// Whether a replay stopped after its piece (`replay_budget`) has work
    /// left that `resume_replay` continues.
    pub fn replay_paused(&self) -> bool {
        self.replay_paused
    }

    pub(crate) fn replay_waiting_on_inputs(&self) -> Option<ReplayInputWait> {
        self.replay_waiting_on_inputs.clone()
    }

    /// ECHORA_ASYNC_REPLAY: nvnEventSignal returns once its replay's first
    /// piece is done; later NVN calls (any thread's) run the rest a piece
    /// at a time first, as the console's GPU runs it while the CPU goes on.
    pub fn replay_async() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("ECHORA_ASYNC_REPLAY").is_some() || Self::replay_thread()
        })
    }

    /// Replays run on a thread of their own (asynchronous, as
    /// ECHORA_ASYNC_REPLAY), and only calls that need their results finish
    /// them first; ECHORA_REPLAY_INLINE (debugging) runs them on the
    /// calling guest thread as before.
    pub fn replay_thread() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("ECHORA_REPLAY_INLINE").is_none())
    }

    #[cfg(test)]
    pub(crate) fn initialize_pool_for_test(&mut self, address: u64) {
        self.initialize(address, "MemoryPool", BTreeMap::new())
            .unwrap();
    }

    #[cfg(test)]
    pub(crate) fn set_replay_paused_for_test(&mut self, paused: bool) {
        self.replay_paused = paused;
    }

    /// Charge only time actually waiting. The resumed call may find
    /// replay already finished and never enter the wait loop again.
    pub(crate) fn note_pool_wait_preemption(&mut self, time: std::time::Duration) {
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat("stat: pool wait preemptions", 1);
            backend.stat(
                "stat: replay finished us for nvnMemoryPoolFinalize",
                time.as_micros() as u64,
            );
        }
    }

    /// A call (`name`) waited for a replay to finish before it ran.
    pub fn note_replay_wait(&mut self, name: &str, time: std::time::Duration) {
        thread_local! {
            static NAMES: std::cell::RefCell<FastMap<String, (&'static str, &'static str)>> =
                std::cell::RefCell::new(FastMap::default());
        }
        // Looked up without a new key's allocation once it exists.
        let (count, micros) = NAMES.with(|names| {
            let mut names = names.borrow_mut();
            if let Some(known) = names.get(name) {
                return *known;
            }
            *names.entry(name.to_string()).or_insert_with(|| {
                (
                    Box::leak(format!("stat: replay finished for {name}").into_boxed_str()),
                    Box::leak(format!("stat: replay finished us for {name}").into_boxed_str()),
                )
            })
        });
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat(count, 1);
            backend.stat(micros, time.as_micros() as u64);
        }
    }

    /// One completed pre-wait round. A call may need another round
    /// if replay recorded new writes while the worker released the lock.
    pub(crate) fn note_gpu_pre_wait(
        &mut self,
        sync: Option<u64>,
        marker: u64,
        elapsed: std::time::Duration,
    ) {
        let Some(backend) = self.gpu.as_mut() else {
            return;
        };
        let (checks, ns) = match (sync, marker) {
            (None, 0) => (
                "stat: mapped read submission checks",
                "stat: mapped read submission ns",
            ),
            (None, _) => (
                "stat: mapped read marker checks",
                "stat: mapped read marker ns",
            ),
            (Some(_), 0) => ("stat: sync submission checks", "stat: sync submission ns"),
            (Some(_), _) => ("stat: sync marker checks", "stat: sync marker ns"),
        };
        backend.stat(checks, 1);
        backend.stat(ns, elapsed.as_nanos() as u64);
    }

    /// A guest thread held the NVN state `time` for call `name`.
    pub fn note_held(&mut self, name: &str, time: std::time::Duration) {
        thread_local! {
            static NAMES: std::cell::RefCell<FastMap<String, &'static str>> =
                std::cell::RefCell::new(FastMap::default());
        }
        // Looked up without a new key's allocation once it exists.
        let key = NAMES.with(|names| {
            let mut names = names.borrow_mut();
            if let Some(known) = names.get(name) {
                return *known;
            }
            *names.entry(name.to_string()).or_insert_with(|| {
                Box::leak(format!("stat: nvn held us by {name}").into_boxed_str())
            })
        });
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat(key, time.as_micros() as u64);
        }
    }

    /// The replay thread waited `time` for the NVN state.
    pub fn note_replay_thread_wait(&mut self, time: std::time::Duration) {
        if let Some(backend) = self.gpu.as_mut() {
            backend.replay_lock_wait += time;
        }
    }

    /// Time outside the NVN lock waiting for a GPU input. Charge it
    /// when replay next acquires the lock, separately from lock contention.
    pub(crate) fn note_replay_input_wait(&mut self, time: std::time::Duration) {
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat(
                "stat: replay thread ns waiting for inputs",
                time.as_nanos() as u64,
            );
        }
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn note_replay_usage(
        &mut self,
        elapsed: std::time::Duration,
        cpu_ns: u64,
        voluntary: u64,
        involuntary: u64,
    ) {
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat("stat: replay sampled pieces", 1);
            backend.stat("stat: replay sampled ns", elapsed.as_nanos() as u64);
            backend.stat("stat: replay cpu ns", cpu_ns);
            backend.stat("stat: replay voluntary switches", voluntary);
            backend.stat("stat: replay involuntary switches", involuntary);
            if voluntary != 0 || involuntary != 0 {
                backend.stat("stat: replay switched pieces", 1);
                backend.stat("stat: replay switched ns", elapsed.as_nanos() as u64);
                backend.stat("stat: replay switched cpu ns", cpu_ns);
            }
        }
    }

    /// The replay thread ran a piece for `time`.
    pub fn note_replay_thread(&mut self, time: std::time::Duration) {
        self.replay_pieces = self.replay_pieces.wrapping_add(1);
        if let Some(backend) = self.gpu.as_mut() {
            backend.replay_pieces += 1;
            backend.replay_time += time;
        }
    }

    /// Continue a replay that stopped after its piece, for another piece:
    /// the caller drops the NVN state lock between pieces, so other
    /// threads' calls (recording, texture setup) run meanwhile, as the CPU
    /// does while the GPU works.
    pub fn resume_replay(&mut self, core: &mut Guest) -> Result<(), Trap> {
        self.replay_budget = replay_chunk();
        let pumped = self.pump_queues(core);
        self.replay_budget = None;
        self.publish_resolve_state();
        pumped
    }

    /// Run all queued work, waits that do not hold included (counted in
    /// `forced_waits`): the CPU needs the results now.
    fn drain_queues(&mut self, core: &mut Guest) -> Result<(), Trap> {
        while let Some(&queue) = self
            .pending
            .iter()
            .find(|(_, work)| !work.is_empty())
            .map(|(queue, _)| queue)
        {
            // Queues that can run first, so the forced wait is the last
            // resort.
            self.pump_queues(core)?;
            if self
                .pending
                .get(&queue)
                .is_some_and(|work| !work.is_empty())
            {
                self.run_queue(queue, core, true)?;
            }
        }
        self.pending.clear();
        Ok(())
    }

    /// Whether `sync` has a fence queued behind blocked work.
    fn sync_fence_pending(&self, sync: u64) -> bool {
        self.pending
            .values()
            .flatten()
            .any(|item| matches!(item, QueueItem::Fence { sync: fenced, .. } if *fenced == sync))
    }

    /// Whether a recorded WaitEvent's condition holds now.
    fn event_wait_holds(&self, command: &Command, core: &Guest) -> Result<bool, Trap> {
        let address = self
            .event_address(command.x[1])
            .map_err(|message| Trap::InvalidState {
                message: format!("WaitEvent: {message}"),
            })?;
        let value = core.memory.read_u32(address)?;
        let target = command.x[3] as u32;
        Ok(match command.x[2] as u32 {
            1 => value >= target,
            _ => value == target,
        })
    }

    /// Run `queue`'s work in order until it is done or blocked (`force`
    /// runs through waits), with that queue's own GPU state. Returns
    /// whether anything ran.
    fn run_queue(&mut self, queue: u64, core: &mut Guest, force: bool) -> Result<bool, Trap> {
        self.switch_render_queue(queue, core)
            .map_err(|message| Trap::UnsupportedService {
                pc: core.cpu.pc,
                service: "nvn".into(),
                command_id: None,
                message: format!("restore queue {queue:#x} render condition: {message}"),
            })?;
        self.run_queue_work(queue, core, force)
    }

    /// Make `queue`'s GPU state the current one.
    fn switch_render_queue(&mut self, queue: u64, core: &mut Guest) -> Result<(), String> {
        if self.render_queue != Some(queue) {
            self.pool_inputs += 1;
            let incoming = self.queue_render.remove(&queue).unwrap_or_default();
            let outgoing = std::mem::replace(&mut self.render, incoming);
            // Resolved texture bindings go with the queue's state; the
            // stamp still drops what changed meanwhile.
            let incoming_memo = self.queue_memos.remove(&queue).unwrap_or_default();
            let outgoing_memo = std::mem::replace(&mut self.binding_memo, incoming_memo);
            if let Some(previous) = self.render_queue {
                self.queue_render.insert(previous, outgoing);
                self.queue_memos.insert(previous, outgoing_memo);
            }
            self.render_queue = Some(queue);
            self.restore_render_condition(core)?;
        }
        Ok(())
    }

    fn run_queue_work(&mut self, queue: u64, core: &mut Guest, force: bool) -> Result<bool, Trap> {
        // Replay owns the NVN lock until this slice ends. Borrow commands
        // directly from a local queue, including across calls that update
        // the render state. Restore the cursor on waits, yields and errors.
        let Some(pending) = self.pending.get_mut(&queue) else {
            return Ok(false);
        };
        let mut work = std::mem::take(pending);
        let result = self.replay_queue_work(queue, core, force, &mut work);
        let pending = self.pending.entry(queue).or_default();
        if !pending.is_empty() {
            work.append(pending);
        }
        *pending = work;
        self.replayed_submission = 0;
        result
    }

    fn replay_queue_work(
        &mut self,
        queue: u64,
        core: &mut Guest,
        force: bool,
        work: &mut std::collections::VecDeque<QueueItem>,
    ) -> Result<bool, Trap> {
        let mut progressed = false;
        // Replay overrides are installed between requests. A present
        // can turn the timeline on or off inside this piece.
        let observe = command_switches();
        let direct = !observe.profile
            && !observe.readback_log
            && !observe.capture_frame
            && !observe.command_log;
        loop {
            let Some(item) = work.front_mut() else {
                return Ok(progressed);
            };
            // Retiring a consumed list leaves no command to hand to another worker.
            if matches!(item, QueueItem::List { commands, next, .. } if *next >= commands.len()) {
                work.pop_front();
                continue;
            }
            // A replay in pieces (`replay_budget`) stops here when its piece
            // is done; `resume_replay` goes on from this item.
            // After the minimum (a quarter by default) it also stops when
            // another thread waits for the NVN state (`NVN_WAITERS`): a
            // recording thread waits for a short piece, and the replay
            // still makes headway (stopping after every command starved
            // it: spd160).
            if let Some(budget) = self.replay_budget.as_mut()
                && !budget.take(&NVN_WAITERS)
            {
                self.replay_paused = true;
                return Ok(progressed);
            }
            match item {
                QueueItem::List {
                    commands,
                    next,
                    descriptor_epoch,
                    submission,
                } => {
                    let submission = *submission;
                    self.replayed_submission = submission;
                    let descriptor_epoch = *descriptor_epoch;
                    let command = &commands[*next];
                    let rest = without_prefix(command.name, "nvnCommandBuffer");
                    // Copy just the arguments before releasing the queue borrow.
                    // Keep the normal per-command budget and descriptor epoch.
                    let direct = direct && !crate::timeline::on();
                    if direct && let Some(binding) = SlotBinding::decode(rest) {
                        let args = BindingArgs::from_command(command);
                        *next += 1;
                        self.select_descriptors(
                            descriptor_epoch.max(self.render.descriptors_after_wait),
                        );
                        self.bind_slot(binding, args, observe.unpooled_log);
                        progressed = true;
                        continue;
                    }
                    if rest == "WaitEvent" {
                        if !self.event_wait_holds(command, core)? {
                            if !force {
                                self.render.blocked_on_wait = true;
                                return Ok(progressed);
                            }
                            *self.forced_waits.entry("WaitEvent".into()).or_default() += 1;
                            *self
                                .skipped_work
                                .entry("WaitEvent unsatisfied".into())
                                .or_default() += 1;
                        }
                        *next += 1;
                        self.resume_descriptor_visibility();
                        progressed = true;
                        continue;
                    }
                    if !force
                        && self.replay_budget.is_some()
                        && (rest.starts_with("Draw")
                            || matches!(
                                rest,
                                "SetRenderEnableConditional"
                                    | "ClearBuffer"
                                    | "UpdateUniformBuffer"
                            ))
                        && Self::replay_thread()
                        && self.gpu.as_ref().is_some_and(|backend| {
                            if matches!(rest, "ClearBuffer" | "UpdateUniformBuffer") {
                                backend.has_pending_queue_reads()
                            } else {
                                backend.has_pending_mapped_writes()
                            }
                        })
                    {
                        if let Some(wait) =
                            self.defer_replay_input_reads(core, command)
                                .map_err(|message| Trap::InvalidState {
                                    message: format!("{}: {message}", command.name),
                                })?
                        {
                            self.replay_paused = true;
                            self.replay_waiting_on_inputs = Some(wait);
                            return Ok(progressed);
                        }
                    }
                    *next += 1;
                    progressed = true;
                    if matches!(rest, "CallCommands" | "CopyCommands") {
                        // The called lists run next, in order, ahead of
                        // the rest of this one (their waits block too).
                        // Pushing children can relocate the caller in the deque.
                        // Keep a single handle on the stack, or pin the caller
                        // while iterating a longer slice.
                        let (single, caller);
                        let handles = if let [handle] = command.captured.as_slice() {
                            single = *handle;
                            std::slice::from_ref(&single)
                        } else {
                            caller = commands.clone();
                            &caller[*next - 1].captured
                        };
                        let mut lists = self.lists.lock();
                        for handle in handles.iter().rev() {
                            match lists.use_command_list(*handle, self.presented_frames) {
                                Some(list) => {
                                    // Later siblings can start bringing their first
                                    // command into cache while earlier ones run.
                                    #[cfg(target_arch = "x86_64")]
                                    if handles.len() > 1
                                        && let Some(first) = list.first()
                                    {
                                        // SAFETY: the list owns the live command.
                                        #[allow(unsafe_code)]
                                        unsafe {
                                            std::arch::x86_64::_mm_prefetch::<
                                                { std::arch::x86_64::_MM_HINT_T0 },
                                            >(
                                                std::ptr::from_ref(&first.name).cast()
                                            );
                                        }
                                    }
                                    if observe.list_log
                                        && let Some(bind) = big_vertex_bind(&list)
                                    {
                                        eprintln!(
                                            "list called present {} handle {handle:#x} bind {bind:x?}",
                                            self.presented_frames
                                        );
                                    }
                                    work.push_front(QueueItem::List {
                                        commands: list,
                                        next: 0,
                                        descriptor_epoch,
                                        submission,
                                    });
                                }
                                None => Self::note_stale(
                                    &mut self.stale_command_submissions,
                                    self.presented_frames,
                                    *handle,
                                    "queued call",
                                ),
                            }
                        }
                        continue;
                    }
                    self.select_descriptors(
                        descriptor_epoch.max(self.render.descriptors_after_wait),
                    );
                    if direct {
                        self.run_other(rest, command, core)?;
                    } else {
                        self.execute(command, core)?;
                    }
                }
                QueueItem::Fence { sync, args } => {
                    let (sync, args) = (*sync, *args);
                    work.pop_front();
                    self.signal_sync(sync, args);
                    progressed = true;
                }
                QueueItem::Present { texture } => {
                    let texture = *texture;
                    work.pop_front();
                    self.present_frame(core, queue, texture)?;
                    progressed = true;
                }
                QueueItem::WaitSync { sync } => {
                    let sync = *sync;
                    let signaled = self
                        .objects
                        .get(&sync)
                        .is_some_and(|object| object.state.contains_key("Signaled"));
                    if !signaled && !self.sync_fence_pending(sync)
                        && !work.iter().any(|item| matches!(item, QueueItem::Fence { sync: fenced, .. } if *fenced == sync)) {
                        // No queue will signal it: waiting would never end.
                        return Err(Trap::UnsupportedService {
                            pc: core.cpu.pc,
                            service: "nvn".into(),
                            command_id: None,
                            message: "queue waits on a sync that is never signaled".into(),
                        });
                    }
                    if !signaled && !force {
                        self.render.blocked_on_wait = true;
                        return Ok(progressed);
                    }
                    if !signaled {
                        *self.forced_waits.entry("WaitSync".into()).or_default() += 1;
                    }
                    work.pop_front();
                    self.resume_descriptor_visibility();
                    progressed = true;
                }
            }
        }
    }

    /// Execute one recorded command on the host. Commands that are not
    /// modeled stop with their name.
    fn execute(&mut self, command: &Command, core: &mut Guest) -> Result<(), Trap> {
        // ECHORA_NVN_PROFILE: replayed commands' host time too, under
        // "replay <name>".
        if crate::timeline::on() {
            // Commands of a millisecond or more on the timeline, by name.
            let started = std::time::Instant::now();
            let result = self.execute_untimed(command, core);
            let ended = std::time::Instant::now();
            if ended - started >= std::time::Duration::from_millis(1) {
                crate::timeline::span(u64::MAX - 1, &command.name, started, ended);
            }
            return result;
        }
        if !command_switches().profile {
            return self.execute_untimed(command, core);
        }
        let started = std::time::Instant::now();
        let result = self.execute_untimed(command, core);
        let elapsed = started.elapsed();
        match self.replay_microseconds.get_mut(command.name) {
            Some(total) => total.record(elapsed),
            None => {
                self.replay_microseconds
                    .entry(command.name.into())
                    .or_default()
                    .record(elapsed);
            }
        }
        result
    }

    fn execute_untimed(&mut self, command: &Command, core: &mut Guest) -> Result<(), Trap> {
        // ECHORA_READBACK_LOG (debugging; ECHORA_READBACK_LOG_FROM/_TO
        // presents): each copy, report, counter or query command as it
        // runs, with its arguments and captured words (what the GPU hands
        // the CPU, a meter's luminance, say).
        let switches = command_switches();
        if switches.readback_log {
            let present = |name: &'static str, default: u64| {
                debug_var(name)
                    .ok()
                    .and_then(|value| value.parse::<u64>().ok())
                    .unwrap_or(default)
            };
            let window = present("ECHORA_READBACK_LOG_FROM", 0)
                ..=present("ECHORA_READBACK_LOG_TO", u64::MAX);
            let rest = without_prefix(&command.name, "nvnCommandBuffer");
            if window.contains(&self.presented_frames)
                && ["Copy", "Report", "Counter", "Query"]
                    .iter()
                    .any(|word| rest.contains(word))
            {
                eprintln!(
                    "readback present {} {} x {:x?} captured {:x?}",
                    self.presented_frames,
                    rest,
                    &command.x[..6],
                    &command.captured[..command.captured.len().min(16)]
                );
            }
        }
        // ECHORA_CAPTURE_FRAME=N[,M...]: present N's commands, from the
        // render state the first of them met (each listed present is held
        // for replays in turn).
        if switches.capture_frame
            && !self.replaying
            && debug_var("ECHORA_CAPTURE_FRAME").is_ok_and(|value| {
                value
                    .split(',')
                    .any(|item| item.trim().parse::<u64>().ok() == Some(self.presented_frames))
            })
        {
            let descriptor_epoch = self
                .render
                .descriptor_epoch
                .unwrap_or(self.descriptor_epoch);
            let capture = self.frame_capture.get_or_insert_with(|| {
                Box::new(FrameCapture {
                    commands: Vec::new(),
                    render: self.render.clone(),
                    queue_render: self.queue_render.clone(),
                    render_queue: self.render_queue,
                    oldest_descriptor_epoch: descriptor_epoch,
                })
            });
            capture.oldest_descriptor_epoch = capture.oldest_descriptor_epoch.min(descriptor_epoch);
            capture
                .commands
                .push((self.render_queue, descriptor_epoch, command.clone()));
        }
        // ECHORA_COMMAND_LOG=FROM-TO (debugging): each command executed
        // while preparing presents FROM to TO, with its first arguments.
        // ECHORA_COMMAND_LOG_ONLY=<text>[,...]: only commands whose name
        // contains one of them.
        if switches.command_log
            && let Ok(range) = debug_var("ECHORA_COMMAND_LOG")
            && let Some((from, to)) = range.split_once('-')
            && let (Ok(from), Ok(to)) = (from.parse::<u64>(), to.parse::<u64>())
            && (from..=to).contains(&self.presented_frames)
            && debug_var("ECHORA_COMMAND_LOG_ONLY").map_or(true, |only| {
                only.split(',').any(|part| command.name.contains(part))
            })
        {
            eprintln!(
                "command present {} queue {:x?} {} x {:x?}",
                self.presented_frames,
                self.render_queue,
                without_prefix(&command.name, "nvnCommandBuffer"),
                &command.x[1..8]
            );
        }
        let rest = without_prefix(command.name, "nvnCommandBuffer");
        if let Some(binding) = SlotBinding::decode(rest) {
            self.bind_slot(
                binding,
                BindingArgs::from_command(command),
                switches.unpooled_log,
            );
            return Ok(());
        }
        self.run_other(rest, command, core)
    }

    #[inline]
    fn run_other(
        &mut self,
        rest: &'static str,
        command: &Command,
        core: &mut Guest,
    ) -> Result<(), Trap> {
        // A guest memory fault names the command that made it.
        self.execute_other(rest, command, core)
            .map_err(|trap| match trap {
                Trap::MemoryFault { address, access } => Trap::UnsupportedService {
                    pc: core.cpu.pc,
                    service: "nvn".into(),
                    command_id: None,
                    message: format!(
                        "executing {}: {access} fault at {address:#x} (x {:x?})",
                        command.name,
                        &command.x[..5]
                    ),
                },
                other => other,
            })
    }

    /// Whether rendering is on: SetRenderEnable, or for
    /// SetRenderEnableConditional(mode, address) the two NVNcounterData
    /// counters at the address and 16 bytes on, as the GPU released them:
    /// equal (mode 0) or different (mode 1). The game gates clears with it:
    /// it writes counter 1 to ask for one, and the report after the clear
    /// writes 0, so the frame's later gated clears do nothing.
    fn render_enabled(&mut self, core: &mut Guest) -> Result<bool, String> {
        if self.render.gpu_render_condition {
            return Ok(true);
        }
        match self.render.render_enable {
            None => Ok(true),
            Some((2, _)) => Ok(false),
            Some((mode, address)) => {
                let second_address = address.checked_add(16);
                let first = self.gpu_to_guest(address, 8).ok();
                let second = second_address.and_then(|at| self.gpu_to_guest(at, 8).ok());
                let (Some(first), Some(second)) = (first, second) else {
                    return Ok(true);
                };
                // Some comparisons cannot use a Vulkan predicate. Resolve
                // any queued reports before reading their values on the CPU.
                self.resolve_draw_input(core, first, 8)?;
                self.resolve_draw_input(core, second, 8)?;
                match (core.memory.read_u64(first), core.memory.read_u64(second)) {
                    (Ok(first), Ok(second)) => Ok((first == second) == (mode == 0)),
                    _ => Ok(true),
                }
            }
        }
    }

    fn restore_render_condition(&mut self, core: &mut Guest) -> Result<(), String> {
        self.render.gpu_render_condition = false;
        if self.gpu().is_some() {
            if let Some((mode, address)) = self.render.render_enable
                && mode <= 1
                && debug_var_os("ECHORA_OCCLUSION_ASSUME_VISIBLE").is_none()
            {
                self.render.gpu_render_condition = self.gpu_condition(core, mode, address)?;
            } else {
                self.gpu_clear_condition();
            }
        }
        Ok(())
    }

    fn bind_texture(&mut self, stage: u64, slot: u64, args: [u64; 3]) {
        let old = self.render.bound_textures.insert((stage, slot), args);
        if old.is_none_or(|previous| previous[0] != args[0]) {
            self.stage_binds.add(stage, 1);
        }
    }

    #[inline]
    fn bind_slot(&mut self, binding: SlotBinding, args: BindingArgs, log: bool) {
        match binding {
            SlotBinding::Vertex => {
                self.render.bound_vertices.insert((0, args.x[1]), args);
            }
            SlotBinding::Texture => {
                let [_, stage, slot, handle, a, b] = args.x;
                self.bind_texture(stage, slot, [handle, a, b]);
            }
            SlotBinding::Uniform => self.bind_buffer("BindUniformBuffer", true, args, log),
            SlotBinding::Storage => self.bind_buffer("BindStorageBuffer", false, args, log),
        }
    }

    fn bind_buffer(&mut self, operation: &str, uniform: bool, bind: BindingArgs, log: bool) {
        let [_, stage, slot, address, size, _] = bind.x;
        // ECHORA_UNPOOLED_LOG logs the first use of each unpooled address.
        if address != 0
            && log
            && self.pool_for(address).is_none()
            && self.unpooled_seen.insert(address)
        {
            let finalized: Vec<_> = self
                .finalized_pools
                .iter()
                .copied()
                .filter(|&(gpu, size, _)| (gpu..gpu + size).contains(&address))
                .collect();
            eprintln!(
                "unpooled bind present {} {operation} stage {stage} slot {slot} at {address:#x} size {size:#x}: finalized pools over it (gpu, size, present) {finalized:x?}",
                self.presented_frames
            );
        }
        let slots = if uniform {
            &mut self.render.bound_uniforms
        } else {
            &mut self.render.bound_storage
        };
        slots.insert((stage, slot), bind);
    }

    fn execute_command(&mut self, command: &Command, core: &mut Guest) -> Result<(), Trap> {
        let rest = without_prefix(command.name, "nvnCommandBuffer");
        if let Some(binding) = SlotBinding::decode(rest) {
            self.bind_slot(
                binding,
                BindingArgs::from_command(command),
                command_switches().unpooled_log,
            );
            Ok(())
        } else {
            self.execute_other(rest, command, core)
        }
    }

    // Draw-heavy passes can reject thousands of commands for the same
    // reason. Allocate its report label only the first time.
    fn note_disabled_draw(&mut self, reason: &'static str) {
        if let Some(count) = self.skipped_work.get_mut(reason) {
            *count += 1;
        } else {
            self.skipped_work.insert(reason.into(), 1);
        }
    }

    fn bind_array(
        &mut self,
        command: &Command,
        core: &mut Guest,
        rest: &str,
        single: &'static str,
        words: usize,
    ) -> Result<(), Trap> {
        let pc = core.cpu.pc;
        let stop = |message: String| Trap::UnsupportedService {
            pc,
            service: "nvn".into(),
            command_id: None,
            message: format!("executing {}: {message}", command.name),
        };
        let count = (command.x[3] as usize).min(MAX_ARRAY_BINDINGS);
        if count == 0 {
            return Ok(());
        }
        command.x[2]
            .checked_add(count as u64 - 1)
            .ok_or_else(|| stop(format!("{rest} slot overflow")))?;
        let length = count * words;
        // At most two words (address and size) per binding.
        let mut scratch;
        let values = if rest.ends_with("Deferred") {
            self.resolve_draw_input(core, command.x[4], (length * 8) as u64)
                .map_err(stop)?;
            scratch = [0u64; MAX_ARRAY_BINDINGS * 2];
            core.memory
                .read_words(command.x[4], &mut scratch[..length])?;
            &scratch[..length]
        } else {
            command
                .captured
                .get(..length)
                .ok_or_else(|| stop(format!("incomplete {rest} array")))?
        };
        if single == "BindTexture" {
            let stage = command.x[1];
            let changed = self
                .render
                .bound_textures
                .bind_handles(stage, command.x[2], values);
            if changed != 0 {
                self.stage_binds.add(stage, changed);
            }
            return Ok(());
        }
        let unpooled_log = command_switches().unpooled_log;
        for (index, value) in values.chunks_exact(words).enumerate() {
            let slot = command.x[2] + index as u64;
            // Built directly: a clone would copy the whole
            // captured array per slot only to drop it.
            if words == 2 {
                let bind = BindingArgs {
                    x: [command.x[0], command.x[1], slot, value[0], value[1], 0],
                };
                self.bind_buffer(rest, single == "BindUniformBuffer", bind, unpooled_log);
                continue;
            }
            let bind = Command {
                name: "nvnCommandBufferBindImage",
                x: [command.x[0], command.x[1], slot, value[0], 0, 0, 0, 0],
                v: command.v,
                captured: Vec::new(),
                states: command.states.clone(),
            };
            self.render
                .state
                .insert(gpu::bind_key(single, Some(command.x[1]), slot), bind);
        }
        Ok(())
    }

    // Apply recorded state before entering the general command handler.
    // These commands never touch guest memory or depend on render enable.
    #[inline]
    fn execute_other(
        &mut self,
        rest: &'static str,
        command: &Command,
        core: &mut Guest,
    ) -> Result<(), Trap> {
        match rest {
            // SetScissor(cmd, x, y, width, height).
            "SetScissor" if command.name == "nvnCommandBufferSetScissor" => {
                self.render.scissor = Some([
                    command.x[1] as i32,
                    command.x[2] as i32,
                    command.x[3] as i32,
                    command.x[4] as i32,
                ]);
            }
            "SetBlendColor" => {
                // Reuse the queue's four captured words across color changes.
                replace_snapshot(&mut self.render.state, rest, command);
            }
            "BindVertexAttribState" | "BindVertexStreamState" => {
                if replace_snapshot(&mut self.render.state, rest, command) {
                    self.render.vertex_layout = None;
                }
            }
            "BindPolygonState"
            | "BindDepthStencilState"
            | "BindMultisampleState"
            | "BindColorState"
            | "BindChannelMaskState"
            | "BindBlendState" => {
                self.render
                    .raster
                    .bind(rest, command, &mut self.render.state);
            }
            _ => return self.execute_remaining(rest, command, core),
        }
        Ok(())
    }

    fn execute_remaining(
        &mut self,
        rest: &'static str,
        command: &Command,
        core: &mut Guest,
    ) -> Result<(), Trap> {
        match command.name {
            "nvnCommandBufferSetRenderEnable" => {
                self.render.render_enable = (command.x[1] & 0xff == 0).then_some((2, 0));
                self.render.gpu_render_condition = false;
                if self.gpu().is_some() {
                    self.gpu_clear_condition();
                }
                return Ok(());
            }
            "nvnCommandBufferSetRenderEnableConditional" => {
                // ECHORA_CONDITION_LOG (debugging): each condition's counters
                // as guest memory holds them when it is set.
                if debug_var_os("ECHORA_CONDITION_LOG").is_some() {
                    let word = |at: u64| {
                        self.gpu_to_guest(at, 8)
                            .ok()
                            .and_then(|guest| core.memory.read_u64(guest).ok())
                    };
                    eprintln!(
                        "condition present {} mode {} at {:#x}: {:x?} vs {:x?}",
                        self.presented_frames,
                        command.x[1],
                        command.x[2],
                        word(command.x[2]),
                        word(command.x[2] + 16)
                    );
                }
                let (mode, address) = (command.x[1] & 0xffff_ffff, command.x[2]);
                // On the GPU when the counter is a measured report there;
                // else (counters the CPU wrote) evaluated here.
                self.render.render_enable = Some((mode, address));
                self.render.word_condition = None;
                self.restore_render_condition(core).map_err(|message| {
                    Trap::UnsupportedService {
                        pc: core.cpu.pc,
                        service: "nvn".into(),
                        command_id: None,
                        message: format!("{}: {message}", command.name),
                    }
                })?;
                return Ok(());
            }
            name if (name.starts_with("nvnCommandBufferDraw")
                || name.starts_with("nvnCommandBufferMultiDraw"))
                && self.rejected_sample() =>
            {
                self.note_disabled_draw("occlusion condition failed");
                return Ok(());
            }
            name if (name.starts_with("nvnCommandBufferDraw")
                || name.starts_with("nvnCommandBufferMultiDraw")
                || name.starts_with("nvnCommandBufferClear"))
                && name != "nvnCommandBufferClearBuffer"
                && !self
                    .render_enabled(core)
                    .map_err(|message| Trap::UnsupportedService {
                        pc: core.cpu.pc,
                        service: "nvn".into(),
                        command_id: None,
                        message: format!("{name}: resolve render condition: {message}"),
                    })? =>
            {
                self.note_disabled_draw("rendering disabled");
                return Ok(());
            }
            name if (name.starts_with("nvnCommandBufferDraw")
                || name.starts_with("nvnCommandBufferMultiDraw"))
                && debug_var_os("ECHORA_OCCLUSION_ASSUME_VISIBLE").is_some() =>
            {
                self.render.samples_passed += 1;
            }
            _ => {}
        }
        // Commands that read or write guest memory themselves see earlier
        // dispatches' results in place, for the range they touch (draws and
        // dispatches resolve what they read; ReportCounter resolves only
        // the report it writes on the CPU). Resolving everything here read
        // back every uncached pool's GPU writes, a wait each time.
        let touched = match command.name {
            "nvnCommandBufferClearBuffer" => Some(
                self.gpu_to_guest(command.x[1], command.x[2])
                    .ok()
                    .map(|to| to..to + command.x[2]),
            ),
            "nvnCommandBufferCopyTextureToTexture" => Some(
                self.texture_storage(command.x[1])
                    .zip(self.texture_storage_size(command.x[1]))
                    .map(|(base, size)| base..base + size),
            ),
            // Its source range is known once the region is (in the arm).
            _ => None,
        };
        if let Some(range) = touched {
            if let Err(message) = self.resolve_storage(core, range) {
                return Err(Trap::UnsupportedService {
                    pc: core.cpu.pc,
                    service: "nvn".into(),
                    command_id: None,
                    message: format!("executing {}: {message}", command.name),
                });
            }
        }
        let pc = core.cpu.pc;
        let stop = |message: String| Trap::UnsupportedService {
            pc,
            service: "nvn".into(),
            command_id: None,
            message: format!("executing {}: {message}", command.name),
        };
        match command.name {
            // Push{Graphics,Compute}Constants: words into root table `table`
            // at `offset` (bytes, word aligned, within the 256-byte table).
            "nvnCommandBufferPushGraphicsConstants" | "nvnCommandBufferPushComputeConstants" => {
                let pipeline = usize::from(command.name.ends_with("ComputeConstants"));
                let table = (command.x[1] & 7) as usize;
                let offset = command.x[2] as usize;
                if offset % 4 != 0 || offset + command.captured.len() * 4 > 0x100 {
                    self.gpu_note(format!(
                        "push constants at {offset:#x} outside the root table"
                    ));
                    return Ok(());
                }
                let roots = &mut self.render.roots[pipeline];
                if roots.len() < 8 {
                    roots.resize(8, [0; 64]);
                }
                for (index, word) in command.captured.iter().enumerate() {
                    roots[table][offset / 4 + index] = *word as u32;
                }
                Ok(())
            }
            // CallCommands / CopyCommands: the called lists run in place, in
            // order (a copy runs the same commands when it is submitted).
            // Lists no longer kept are skipped and counted, as at
            // submission.
            "nvnCommandBufferCallCommands" | "nvnCommandBufferCopyCommands" => {
                if self.call_depth >= 8 {
                    return Err(stop("command lists call each other too deeply".into()));
                }
                // Resolve this group together, then release the registry before
                // executing any child (which may call another group).
                let children: Vec<_> = {
                    let mut lists = self.lists.lock();
                    command
                        .captured
                        .iter()
                        .map(|&handle| {
                            (
                                handle,
                                lists.use_command_list(handle, self.presented_frames),
                            )
                        })
                        .collect()
                };
                for (handle, child) in children {
                    let Some(list) = child else {
                        Self::note_stale(
                            &mut self.stale_command_submissions,
                            self.presented_frames,
                            handle,
                            "call",
                        );
                        continue;
                    };
                    self.call_depth += 1;
                    let result = list
                        .iter()
                        .try_for_each(|called| self.execute(called, core));
                    self.call_depth -= 1;
                    result?;
                }
                Ok(())
            }
            // SetRenderTargets(cmd, int colors, const NVNtexture* const*,
            // const NVNtextureView* const*, depth, depthView). Captured:
            // color texture pointers, then color view pointers.
            "nvnCommandBufferSetRenderTargets" => {
                let count = command.x[1] as usize;
                let colors = command.captured[..count].to_vec();
                let views = &command.captured[count..];
                // Each color target's mip level and layer, resolved at
                // record time; the depth view's follows the colors'.
                self.render.color_levels = (0..count)
                    .map(|index| views.get(index).copied().unwrap_or(0))
                    .collect();
                let depth_view = views.get(count).copied().unwrap_or(0);
                self.render.depth_level = depth_view as u32;
                self.render.depth_layer = (depth_view >> 32) as u32;
                self.render.color_formats = (0..count)
                    .map(|index| views.get(count + 1 + index).copied().unwrap_or(0) as u32)
                    .collect();
                // The depth-stencil target (X4) is validated and kept; depth
                // testing needs draws, which are not rendered yet.
                if command.x[4] != 0 {
                    self.object(command.x[4], "Texture").map_err(stop)?;
                }
                self.render.depth = command.x[4];
                for texture in &colors {
                    if *texture != 0 {
                        self.object(*texture, "Texture").map_err(stop)?;
                    }
                }
                self.render.colors = colors;
                Ok(())
            }
            // SetViewports(cmd, first, count, const float* {x, y, w, h}...)
            // and SetScissors(cmd, first, count, const int* {x, y, w, h}...)
            // (GL-style, inferred): the first array entry, read at record
            // time, sets viewport (or scissor) 0, as SetViewport and
            // SetScissor do.
            "nvnCommandBufferSetViewports" | "nvnCommandBufferSetScissors" => {
                if command.x[1] != 0 || command.captured.len() < 4 {
                    return Ok(());
                }
                if command.name.ends_with("Viewports") {
                    self.render.state.insert("SetViewport", command.clone());
                } else {
                    self.render.scissor =
                        Some(std::array::from_fn(|index| command.captured[index] as i32));
                }
                Ok(())
            }
            // SetDepthRanges(cmd, first, count, const float* {near, far}...)
            // (inferred like SetViewports): the first entry, read at record
            // time, sets viewport 0's window depth range.
            "nvnCommandBufferSetDepthRanges" => {
                if command.x[1] != 0 || command.captured.len() < 2 {
                    return Ok(());
                }
                let mut range = command.clone();
                range.name = "nvnCommandBufferSetDepthRange";
                range.v[0] = command.captured[0];
                range.v[1] = command.captured[1];
                self.render.state.insert("SetDepthRange", range);
                Ok(())
            }
            // ClearTexture(cmd, view, region, color, mask): the view's level,
            // the region's rectangle (not the scissor, which limits draws)
            // and its planes z..z+depth in a volume, array or cube, after
            // the view's base layer.
            "nvnCommandBufferClearTexture" => {
                let texture = command.x[1];
                self.object(texture, "Texture").map_err(stop)?;
                let captured = &command.captured;
                let has_region = captured.len() >= 12;
                let view = if has_region { 10 } else { 4 };
                let (level, layer) = (captured[view] as u32, captured[view + 1] as u32);
                let format = captured.get(view + 2).copied().unwrap_or(0) as u32;
                let color: [u32; 4] = std::array::from_fn(|channel| captured[channel] as u32);
                let mask = command.x[5] as u32 & 0xf;
                if mask == 0 {
                    return Ok(());
                }
                // CopyRegion { x, y, z, width, height, depth }.
                let (rect, layers) = if has_region {
                    let region = &captured[4..10];
                    let target = self
                        .object(texture, "Texture")
                        .ok()
                        .and_then(|object| object.builder.get("Target"))
                        .map_or(1, |value| value.x[0]);
                    let multi_plane = matches!(target, 2 | 4 | 6 | 8 | 9);
                    let layers = if multi_plane {
                        let (z, depth) = (region[2] as u32, (region[5] as u32).max(1));
                        layer + z..layer + z + depth
                    } else {
                        layer..layer + 1
                    };
                    let rect = [
                        region[0] as i32,
                        region[1] as i32,
                        region[3] as i32,
                        region[4] as i32,
                    ];
                    (Some(rect), layers)
                } else {
                    (None, layer..layer + 1)
                };
                if level != 0 && !mip_targets() {
                    return Ok(());
                }
                if self.gpu().is_some() {
                    for layer in layers {
                        self.gpu_clear_color(
                            core,
                            (texture, level, layer),
                            color,
                            rect,
                            mask,
                            format,
                        )
                        .map_err(stop)?;
                    }
                    return Ok(());
                }
                self.gpu_note("texture clears without the GPU are not modeled");
                Ok(())
            }
            // ClearColor(cmd, int index, const float color[4], int mask):
            // fills the bound color target (inferred GL semantics: the
            // scissor rectangle limits the clear; mask bit i enables channel
            // i).
            "nvnCommandBufferClearColor" => {
                let index = command.x[1] as usize;
                let texture = *self
                    .render
                    .colors
                    .get(index)
                    .filter(|texture| **texture != 0)
                    .ok_or_else(|| stop(format!("no color target {index}")))?;
                let view = self.render.color_levels.get(index).copied().unwrap_or(0);
                let (level, layer) = (view & 0xffff_ffff, (view >> 32) as u32);
                if debug_var_os("ECHORA_GPU_FLOW").is_some() {
                    let note = format!(
                        "flow clear {texture:x} index {index} level {level} layer {layer} mask {:#x} scissor {:?} color {:?}",
                        command.x[3],
                        self.render.scissor,
                        command.captured[..command.captured.len().min(4)]
                            .iter()
                            .map(|word| f32::from_bits(*word as u32))
                            .collect::<Vec<_>>()
                    );
                    self.gpu_note(note);
                }
                if level != 0 && !mip_targets() {
                    // Without mip-level targets, only level 0 exists.
                    return Ok(());
                }
                let mask = command.x[3] as u32 & 0xf;
                if mask == 0 {
                    return Ok(());
                }
                if self.gpu().is_some() {
                    let color = std::array::from_fn(|channel| command.captured[channel] as u32);
                    // The scissor rectangle limits the clear.
                    let scissor = self.render.scissor;
                    let format = self.render.color_formats.get(index).copied().unwrap_or(0);
                    return self
                        .gpu_clear_color(
                            core,
                            (texture, level as u32, layer),
                            color,
                            scissor,
                            mask,
                            format,
                        )
                        .map_err(stop);
                }
                let (width, height) = self.texture_extent(texture).map_err(stop)?;
                let color: [f32; 4] =
                    std::array::from_fn(|channel| f32::from_bits(command.captured[channel] as u32));
                let scissor = self
                    .render
                    .scissor
                    .unwrap_or([0, 0, width as i32, height as i32]);
                let image = self.images.entry(texture).or_insert_with(|| Image {
                    width,
                    height,
                    texels: vec![[0.0; 4]; width as usize * height as usize],
                });
                let x0 = scissor[0].clamp(0, width as i32) as u32;
                let y0 = scissor[1].clamp(0, height as i32) as u32;
                let x1 = (scissor[0] + scissor[2]).clamp(0, width as i32) as u32;
                let y1 = (scissor[1] + scissor[3]).clamp(0, height as i32) as u32;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let texel = &mut image.texels[(y * width + x) as usize];
                        for channel in 0..4 {
                            if mask & (1 << channel) != 0 {
                                texel[channel] = color[channel];
                            }
                        }
                    }
                }
                Ok(())
            }
            // CopyBufferToBuffer(cmd, NVNbufferAddress src, NVNbufferAddress
            // dst, size, int flags): a byte copy between pool memory.
            "nvnCommandBufferCopyBufferToBuffer" => {
                let (source, destination, size) = (command.x[1], command.x[2], command.x[3]);
                if size > 1 << 32 {
                    return Err(stop(format!("{size:#x}-byte copy")));
                }
                if size == 0 {
                    return Ok(());
                }
                let from = self.gpu_to_guest(source, size).map_err(stop)?;
                let to = self.gpu_to_guest(destination, size).map_err(stop)?;
                self.resolve_queued_buffer_read(core, source, from, size)
                    .map_err(stop)?;
                self.prepare_queued_buffer_write(core, to..to + size)
                    .map_err(stop)?;
                let mut bytes = vec![0u8; size as usize];
                core.memory.read(from, &mut bytes)?;
                core.memory.write(to, &bytes)?;
                self.gpu_invalidate(to..to + size, None);
                Ok(())
            }
            // FenceSync(cmd, NVNsync*, condition, flags) in a command buffer:
            // the sync signals when execution reaches it, which on the host is
            // now. WaitSync(cmd, const NVNsync*): later commands wait for it;
            // an unsignaled sync would block the queue forever, so it stops.
            "nvnCommandBufferFenceSync" => {
                self.objects
                    .get(&command.x[1])
                    .filter(|object| object.kind == "Sync")
                    .ok_or_else(|| stop("fenced sync is not initialized".into()))?;
                let mut args = Args::default();
                args.x[..3].copy_from_slice(&command.x[1..4]);
                self.signal_sync(command.x[1], args);
                Ok(())
            }
            "nvnCommandBufferWaitSync" => {
                let sync = self.object(command.x[1], "Sync").map_err(stop)?;
                if !sync.state.contains_key("Signaled") {
                    return Err(stop(
                        "command buffer waits on a sync that is never signaled".into(),
                    ));
                }
                Ok(())
            }
            // ClearDepthStencil(cmd, float depth, NVNboolean depthMask, int
            // stencil, int stencilMask) on the bound depth attachment.
            "nvnCommandBufferClearDepthStencil" => {
                if self.render.depth == 0 {
                    return Err(stop("no depth-stencil target is bound".into()));
                }
                self.render
                    .state
                    .insert("ClearDepthStencil".into(), command.clone());
                if self.gpu().is_some() {
                    // The depth value is the first float argument (V0).
                    let depth = f32::from_bits(command.v[0] as u32);
                    let (depth_mask, stencil, stencil_mask) =
                        (command.x[1] != 0, command.x[2] as u32, command.x[3] as u8);
                    let texture = self.render.depth;
                    if self.depth_traced(texture) {
                        eprintln!(
                            "depth trace present {} clear {texture:x} value {depth} write {depth_mask} args {:x?} scissor {:?} level {} layer {}",
                            self.presented_frames,
                            &command.x[1..4],
                            self.render.scissor,
                            self.render.depth_level,
                            self.render.depth_layer
                        );
                    }
                    if debug_var_os("ECHORA_GPU_FLOW").is_some() {
                        let note = format!(
                            "flow clear depth {texture:x} value {depth} write {depth_mask} stencil {stencil} mask {stencil_mask:#x}"
                        );
                        self.gpu_note(note);
                    }
                    return self
                        .gpu_clear_depth(
                            core,
                            texture,
                            depth_mask.then_some(depth),
                            (stencil_mask != 0).then_some((stencil, stencil_mask)),
                        )
                        .map_err(stop);
                }
                Ok(())
            }
            // CopyBufferToTexture(cmd, NVNbufferAddress src, const NVNtexture*
            // dst, const NVNtextureView*, const NVNcopyRegion*, int flags):
            // rows of texels from pool memory into the texture.
            "nvnCommandBufferCopyBufferToTexture" => {
                let transfer = TexelTransfer::recorded(command);
                let texture = self.object(command.x[2], "Texture").map_err(stop)?;
                let size = transfer.layout(texture).map_err(stop)?.size;
                if size == 0 {
                    return Ok(());
                }
                let source = self.gpu_to_guest(command.x[1], size).map_err(stop)?;
                // Earlier dispatches' results in the source come back first.
                self.resolve_queued_buffer_read(core, command.x[1], source, size)
                    .map_err(|message| stop(format!("dispatch results: {message}")))?;
                if debug_var_os("ECHORA_GPU_FLOW").is_some() {
                    let mut sample = vec![0u8; size.min(1 << 20) as usize];
                    core.memory.read(source, &mut sample)?;
                    let nonzero = sample.iter().any(|byte| *byte != 0);
                    self.gpu_note(format!(
                        "copy to texture {:x}: source {}",
                        command.x[2],
                        if nonzero { "has data" } else { "is zero" }
                    ));
                }
                let copied = self
                    .copy_texels(core, command.x[2], transfer, source, true)
                    .map_err(|error| error.into_trap(&command.name, core.cpu.pc))?;
                // As WriteTexels: the texture's contents changed (new glyphs
                // in a font atlas, say), so its cached upload is dropped.
                self.gpu_invalidate(0..0, Some(command.x[2]));
                self.record_copied_level(command.x[2], copied);
                Ok(())
            }
            // CopyTextureToBuffer(cmd, src texture, src view, src region,
            // dst buffer address, flags): the rows the GPU last produced,
            // or the texture's guest storage when it was never rendered.
            "nvnCommandBufferCopyTextureToBuffer" => {
                let transfer = TexelTransfer::recorded(command);
                let (texture, address) = (command.x[1], command.x[4]);
                let object = self.object(texture, "Texture").map_err(stop)?;
                let size = transfer.layout(object).map_err(stop)?.size;
                if size == 0 {
                    return Ok(());
                }
                let guest = self.gpu_to_guest(address, size).map_err(stop)?;
                self.resolve_queued_buffer_read(core, address, guest, size)
                    .map_err(stop)?;
                self.wait_for_queue_reads(
                    "stat: queued read waits before texture readback",
                    guest..guest + size,
                )
                .map_err(stop)?;
                if !self
                    .gpu_read_texels(core, texture, transfer, guest)
                    .map_err(stop)?
                {
                    self.resolve_texture_copy_read(core, texture)
                        .map_err(stop)?;
                    self.copy_texels(core, texture, transfer, guest, false)
                        .map_err(|error| error.into_trap(&command.name, core.cpu.pc))?;
                }
                self.gpu_invalidate(guest..guest + size, None);
                Ok(())
            }
            // ReportCounter(cmd, NVNcounterType, NVNbufferAddress): the GPU
            // writes a 16-byte report, a u64 counter then a u64 GPU
            // timestamp (NVNcounterData; layout inferred from NVN1).
            // SAMPLES_PASSED is measured on the GPU (occlusion queries) where
            // a resident pool holds the report, else written here like the
            // other counters (0); the timestamp is the physical counter,
            // the domain nvnDeviceGetCurrentTimestampInNanoseconds converts.
            "nvnCommandBufferReportCounter" => {
                if debug_var_os("ECHORA_GPU_FLOW").is_some() {
                    self.gpu_note(format!("counter report of type {}", command.x[1]));
                }
                let timestamp = core.counter()?;
                // ECHORA_SAMPLES_PASSED_FORCE=N (debugging): every
                // SAMPLES_PASSED report says N (which consumer reads them).
                if command.x[1] & 0xffff_ffff == 1
                    && let Some(forced) = debug_var("ECHORA_SAMPLES_PASSED_FORCE")
                        .ok()
                        .and_then(|value| value.parse::<u64>().ok())
                {
                    let to = self.gpu_to_guest(command.x[2], 16).map_err(stop)?;
                    self.wait_for_queue_reads(
                        "stat: queued read waits before counter report",
                        to..to + 16,
                    )
                    .map_err(stop)?;
                    self.resolve_storage(core, Some(to..to + 16))
                        .map_err(|message| stop(format!("{}: {message}", command.name)))?;
                    let mut report = [0u8; 16];
                    report[..8].copy_from_slice(&forced.to_le_bytes());
                    report[8..].copy_from_slice(&timestamp.to_le_bytes());
                    core.memory.write(to, &report)?;
                    return Ok(());
                }
                // SAMPLES_PASSED, measured with occlusion queries: the GPU
                // writes the report in command order.
                if command.x[1] & 0xffff_ffff == 1
                    && self.gpu().is_some()
                    && debug_var_os("ECHORA_OCCLUSION_ASSUME_VISIBLE").is_none()
                    && self
                        .gpu_samples_report(core, command.x[2], timestamp)
                        .map_err(stop)?
                {
                    return Ok(());
                }
                if debug_var_os("ECHORA_TIMESTAMP_LOG").is_some() && command.x[1] & 0xffff_ffff != 1
                {
                    eprintln!(
                        "timestamp report type {:#x} to {:#x} ticks {timestamp}",
                        command.x[1], command.x[2]
                    );
                }
                let to = self.gpu_to_guest(command.x[2], 16).map_err(stop)?;
                // Written on the CPU: earlier GPU writes to the slot land
                // first, so this one is the newest.
                self.wait_for_queue_reads(
                    "stat: queued read waits before counter report",
                    to..to + 16,
                )
                .map_err(stop)?;
                self.resolve_storage(core, Some(to..to + 16))
                    .map_err(|message| stop(format!("{}: {message}", command.name)))?;
                let mut report = [0u8; 16];
                if command.x[1] & 0xffff_ffff == 1 {
                    report[..8].copy_from_slice(&self.render.samples_passed.to_le_bytes());
                } else if debug_var_os("ECHORA_TIMESTAMP_IN_COUNTER").is_some() {
                    // Debugging: timestamp counters carry the time in their
                    // value word too (which consumer reads which word).
                    report[..8].copy_from_slice(&timestamp.to_le_bytes());
                }
                report[8..].copy_from_slice(&timestamp.to_le_bytes());
                core.memory.write(to, &report)?;
                Ok(())
            }
            // ResetCounter(cmd, NVNcounterType): sets that counter to 0 (only
            // SAMPLES_PASSED, 1, is counted: on the GPU, or approximated
            // under ECHORA_OCCLUSION_ASSUME_VISIBLE).
            "nvnCommandBufferResetCounter" => {
                if command.x[1] & 0xffff_ffff == 1 {
                    self.render.samples_passed = 0;
                    if self.gpu().is_some()
                        && debug_var_os("ECHORA_OCCLUSION_ASSUME_VISIBLE").is_none()
                    {
                        self.gpu_samples_reset().map_err(stop)?;
                    }
                }
                Ok(())
            }
            // ClearBuffer(cmd, NVNbufferAddress, size, u32 value): fills with
            // the 32-bit value (size is a multiple of 4).
            "nvnCommandBufferClearBuffer" => {
                let (address, size, value) = (command.x[1], command.x[2], command.x[3] as u32);
                if size % 4 != 0 || size > 1 << 32 {
                    return Err(stop(format!("{size:#x}-byte clear")));
                }
                let to = self.gpu_to_guest(address, size).map_err(stop)?;
                if self
                    .try_shared_clear(address, to, size, value)
                    .map_err(stop)?
                {
                    return self.gpu_clear_buffer(to..to + size, value).map_err(stop);
                }
                self.wait_for_queue_reads(
                    "stat: queued read waits before buffer clear",
                    to..to + size,
                )
                .map_err(stop)?;
                // Written a megabyte at a time from one repeated pattern.
                let pattern: Vec<u8> =
                    std::iter::repeat_n(value.to_le_bytes(), (size as usize / 4).min(1 << 18))
                        .flatten()
                        .collect();
                let mut done = 0;
                while done < size {
                    let length = (size - done).min(pattern.len() as u64);
                    core.memory.write(to + done, &pattern[..length as usize])?;
                    done += length;
                }
                // In GPU order: a resident copy of the range (a counter a
                // later dispatch adds to) takes the cleared words too,
                // filled there rather than uploaded again.
                self.gpu_clear_buffer(to..to + size, value).map_err(stop)?;
                Ok(())
            }
            _ => {
                // Bind{Textures,Images,UniformBuffers,StorageBuffers}[Deferred]
                // (cmd, stage, first, count, array): one binding per slot,
                // as the singular command would make it.
                // ECHORA_WORK_LOG=FROM-TO (debugging, works without a GPU):
                // each work command, barrier and program bind replayed at
                // presents FROM..TO, with an indirect mesh draw's guest
                // bytes at its address.
                if command_switches().work_log
                    && let Some(range) = debug_var("ECHORA_WORK_LOG").ok().and_then(|value| {
                        let (from, to) = value.split_once('-')?;
                        Some(from.parse::<u64>().ok()?..to.parse::<u64>().ok()?)
                    })
                    && range.contains(&self.presented_frames)
                    && (is_work_command(rest) || matches!(rest, "Barrier" | "BindProgram"))
                {
                    let mut line = format!(
                        "work present {} {rest} x {:x?}",
                        self.presented_frames,
                        &command.x[..6]
                    );
                    if rest == "DrawMeshTasksIndirect" {
                        let words = self.gpu_to_guest(command.x[1], 16).ok().and_then(|guest| {
                            (0..4)
                                .map(|index| core.memory.read_u32(guest + index * 4).ok())
                                .collect::<Option<Vec<u32>>>()
                        });
                        line.push_str(&format!(" guest words {words:?}"));
                    }
                    if rest.starts_with("Draw") || rest.starts_with("Dispatch") {
                        for (bit, bind) in self.render.bound_programs() {
                            line.push_str(&format!(" program[{bit}]={:#x}", bind.program));
                        }
                    }
                    eprintln!("{line}");
                }
                if let Some((single, words)) = plural_bind(rest) {
                    return self.bind_array(command, core, rest, single, words);
                }
                // nvnCommandBufferBarrier(cmd, NVNbarrierBits): draws in an
                // open pass and the work before have no ordering of their
                // own beyond what the game asks for here (storage writes
                // read by later draws, indirect data, texture invalidates).
                // ECHORA_GUEST_BARRIERS=0 (debugging) drops them as before,
                // to measure what they cost.
                if rest == "Barrier" {
                    if debug_var_os("ECHORA_GUEST_BARRIERS").is_some_and(|value| value == "0") {
                        return Ok(());
                    }
                    if let Some(backend) = self.gpu() {
                        backend.renderer.guest_barrier(command.x[1]).map_err(stop)?;
                    }
                    return Ok(());
                }
                if is_state_command(rest) {
                    if matches!(
                        rest,
                        "SetStencilRef" | "SetStencilValueMask" | "SetStencilMask"
                    ) {
                        let faces = command.x[1];
                        let value = command.x[2] as u32;
                        for (index, face) in self.render.stencil_values.iter_mut().enumerate() {
                            if faces & (1 << index) != 0 {
                                match rest {
                                    "SetStencilRef" => face.reference = value,
                                    "SetStencilValueMask" => face.compare_mask = value,
                                    _ => face.write_mask = value,
                                }
                            }
                        }
                        return Ok(());
                    }
                    // Per-slot bindings are kept per stage and slot; the
                    // others keep their latest command.
                    let key = match rest {
                        "BindImage" | "BindSeparateTexture" | "BindSeparateSampler" => {
                            gpu::bind_key(rest, Some(command.x[1]), command.x[2])
                        }
                        // BindProgram(cmd, program, stage bits): a program
                        // replaces the stages its bits name (inferred).
                        "BindProgram" => {
                            self.render
                                .bind_program(command.x[0], command.x[1], command.x[2]);
                            return Ok(());
                        }
                        // Another pool: every handle may name other entries.
                        // Setting the pool already set changes nothing
                        // (each list sets its pools at its start); the same
                        // pool's registrations evict their own ids.
                        "SetTexturePool" | "SetSamplerPool" => {
                            if self.render.state.get(rest).map(|set| set.x[1]) != Some(command.x[1])
                            {
                                self.bump_binding_serial("stat: binding serial by a pool set");
                            }
                            rest
                        }
                        _ => rest,
                    };
                    self.render.state.insert(key, command.clone());
                    return Ok(());
                }
                if rest.starts_with("Draw") || rest.starts_with("Dispatch") {
                    // Opt-in only: a line per draw grew to gigabytes and
                    // took most of the run time in long runs.
                    // ECHORA_DRAW_LOG_FROM=N starts at present N.
                    if let Some(path) = debug_var_os("ECHORA_DRAW_LOG") {
                        let from = debug_var("ECHORA_DRAW_LOG_FROM")
                            .ok()
                            .and_then(|value| value.parse::<u64>().ok())
                            .unwrap_or(0);
                        if self.presented_frames >= from {
                            self.log_draw(core, command, path);
                        }
                    }
                    // ECHORA_TASK_DUMP=PRESENT,DIR (debugging, works without
                    // a GPU): the first 160 mesh draws at that present (`first`:
                    // the first present with any), with their stages and
                    // every buffer they bind, for the shader simulator
                    // (`dump_mesh_draw`).
                    // ECHORA_DISPATCH_DUMP=FROM,DIR (debugging, works without
                    // a GPU): each dispatch from present FROM on, as
                    // ECHORA_TASK_DUMP writes a draw but without pools (the
                    // draw dump of the same present has them), in
                    // DIR/present-P/dispatch-NN; the last three presents are
                    // kept until ECHORA_TASK_DUMP's present, which stays.
                    if rest.starts_with("Dispatch")
                        && let Ok(value) = debug_var("ECHORA_DISPATCH_DUMP")
                        && let Some((from, directory)) = value.split_once(',')
                        && from
                            .parse::<u64>()
                            .is_ok_and(|from| self.presented_frames >= from)
                        && self
                            .task_dump_present
                            .is_none_or(|present| present == self.presented_frames)
                    {
                        let present = self.presented_frames;
                        if self.dispatch_dump.0 != present {
                            self.dispatch_dump = (present, 0);
                            if self.task_dump_present.is_none() && present >= 3 {
                                let _ = std::fs::remove_dir_all(
                                    std::path::Path::new(directory)
                                        .join(format!("present-{}", present - 3)),
                                );
                            }
                        }
                        let number = self.dispatch_dump.1;
                        self.dispatch_dump.1 += 1;
                        let present_directory =
                            std::path::Path::new(directory).join(format!("present-{present}"));
                        let directory = present_directory.join(format!("dispatch-{number:03}"));
                        match self.dump_mesh_draw(core, command, &directory, false) {
                            // The pools the present's dispatches reach, each
                            // once, in present-P/pools/pool-<gpu>.bin.
                            Ok(pools) => {
                                let pools_directory = present_directory.join("pools");
                                let _ = std::fs::create_dir_all(&pools_directory);
                                for (gpu, memory, size) in pools {
                                    let path = pools_directory.join(format!("pool-{gpu:x}.bin"));
                                    if path.exists() {
                                        continue;
                                    }
                                    let mut bytes = vec![0u8; size.min(256 << 20) as usize];
                                    if core.memory.read(memory, &mut bytes).is_ok() {
                                        let _ = std::fs::write(path, bytes);
                                    }
                                }
                            }
                            Err(error) => eprintln!("dispatch dump {number}: {error}"),
                        }
                    }
                    // ECHORA_TASK_DUMP_KEY=<stage key>,DIR (debugging, works
                    // without a GPU): the first 64 draws whose bound programs
                    // have that stage, dumped as ECHORA_TASK_DUMP dumps mesh
                    // draws (key-draw-NN).
                    if rest.starts_with("Draw")
                        && let Ok(value) = debug_var("ECHORA_TASK_DUMP_KEY")
                        && let Some((wanted, directory)) = value.split_once(',')
                        && self.key_draws_dumped < 64
                        && self
                            .bound_stage_keys(core)
                            .iter()
                            .any(|key| format!("{key:016x}") == wanted)
                    {
                        let number = self.key_draws_dumped;
                        self.key_draws_dumped += 1;
                        let directory =
                            std::path::Path::new(directory).join(format!("key-draw-{number:02}"));
                        if let Err(error) = self.dump_mesh_draw(core, command, &directory, true) {
                            eprintln!("key draw dump {number}: {error}");
                        }
                    }
                    // ECHORA_TASK_DUMP_INDIRECT: indirect ones only.
                    if rest.starts_with("DrawMeshTasks")
                        && (rest.ends_with("Indirect")
                            || debug_var_os("ECHORA_TASK_DUMP_INDIRECT").is_none())
                        && let Ok(value) = debug_var("ECHORA_TASK_DUMP")
                        && let Some((present, directory)) = value.split_once(',')
                        && (present.parse::<u64>() == Ok(self.presented_frames)
                            || present == "first"
                                && *self.task_dump_present.get_or_insert(self.presented_frames)
                                    == self.presented_frames)
                    {
                        let number = self.mesh_draws_dumped;
                        if number < 160 {
                            self.mesh_draws_dumped += 1;
                            let directory =
                                std::path::Path::new(directory).join(format!("draw-{number:02}"));
                            if let Err(error) = self.dump_mesh_draw(core, command, &directory, true)
                            {
                                eprintln!("task dump {number}: {error}");
                            }
                        }
                    }
                }
                if rest == "CopyTextureToTexture" && self.gpu().is_some() {
                    if let Err(error) = self.gpu_copy_texture(core, command) {
                        self.gpu_note(format!("texture copy skipped: {error}"));
                        *self.skipped_work.entry(rest.into()).or_default() += 1;
                    }
                    return Ok(());
                }
                // DispatchComputeIndirect(cmd, NVNbufferAddress): the group
                // counts are three u32 at the address when the GPU reaches
                // the command. The results that may have written them
                // (a counter in a resident pool's GPU copy) are stored for
                // that range, and it runs as DispatchCompute with them,
                // when there is no GPU or under ECHORA_CPU_INDIRECT
                // (debugging); otherwise the GPU reads them itself in
                // command order (see `gpu_dispatch`).
                if rest == "DispatchComputeIndirect"
                    && (self.gpu().is_none() || debug_var_os("ECHORA_CPU_INDIRECT").is_some())
                {
                    let at = self.gpu_to_guest(command.x[1], 12).map_err(stop)?;
                    // ECHORA_INDIRECT_EXACT (being investigated): the counts
                    // a resident pool's GPU copy holds are stored first. The
                    // dispatches they enable past the movie hang the GPU
                    // (a runaway shader under study), so by default only
                    // uncached pools are read back, as before.
                    let resolved = match debug_var_os("ECHORA_INDIRECT_EXACT") {
                        Some(_) => {
                            if let Some(backend) = self.gpu.as_mut() {
                                backend.stat("stat: indirect dispatch counts read back", 1);
                            }
                            self.resolve_gpu_written(core, at..at + 12)
                        }
                        None => self.resolve_storage(core, None),
                    };
                    if let Err(message) = resolved {
                        return Err(stop(format!("dispatch results: {message}")));
                    }
                    let mut direct = command.clone();
                    direct.name = "nvnCommandBufferDispatchCompute";
                    for (index, slot) in direct.x[1..4].iter_mut().enumerate() {
                        *slot = u64::from(core.memory.read_u32(at + index as u64 * 4)?);
                    }
                    // ECHORA_GPU_INDIRECT_LOG (debugging): every indirect
                    // dispatch's counts and where they were read.
                    if debug_var_os("ECHORA_GPU_INDIRECT_LOG").is_some() {
                        eprintln!(
                            "indirect present {} at {:#x} groups {:?}",
                            self.presented_frames,
                            command.x[1],
                            &direct.x[1..4]
                        );
                    }
                    // Counts past the smallest per-axis limit Vulkan allows,
                    // or a million groups in all, are not dispatched (an
                    // overrun stalls the GPU): noted, since they mean the
                    // arguments were read wrong.
                    if direct.x[1..4].iter().any(|count| *count > 65_535)
                        || direct.x[1..4].iter().product::<u64>() > 1 << 20
                    {
                        let note = format!(
                            "indirect dispatch skipped: groups {:?} at {:#x}",
                            &direct.x[1..4],
                            command.x[1]
                        );
                        self.gpu_note(note);
                        return Ok(());
                    }
                    return self.execute_command(&direct, core);
                }
                if matches!(rest, "DispatchCompute" | "DispatchComputeIndirect")
                    && self.gpu().is_some()
                {
                    let start = std::time::Instant::now();
                    self.gpu.as_mut().unwrap().renderer.begin_buffer_bindings();
                    let result = self.gpu_dispatch(core, command);
                    let backend = self.gpu().unwrap();
                    backend.renderer.end_buffer_bindings();
                    backend.stat("stat: dispatches", 1);
                    backend.stat(
                        "stat: dispatch microseconds",
                        start.elapsed().as_micros() as u64,
                    );
                    if let Some(fatal) = self
                        .gpu()
                        .and_then(|backend| backend.renderer.fatal.clone())
                    {
                        return Err(stop(fatal));
                    }
                    if let Err(error) = result {
                        self.gpu_note(format!("dispatch skipped: {error}"));
                    }
                    return Ok(());
                }
                if rest.starts_with("Draw") && self.gpu().is_some() {
                    // GPU execution is best effort: a draw it cannot run is
                    // counted by reason and skipped.
                    let start = std::time::Instant::now();
                    self.gpu.as_mut().unwrap().renderer.begin_buffer_bindings();
                    let result = self.gpu_draw(core, command);
                    let backend = self.gpu().unwrap();
                    backend.renderer.end_buffer_bindings();
                    backend.note_draw(start.elapsed());
                    if let Some(fatal) = backend.renderer.fatal.clone() {
                        return Err(stop(fatal));
                    }
                    if let Err(error) = result {
                        self.gpu_note(format!("draw skipped: {error}"));
                    }
                    return Ok(());
                }
                // WaitEvent(event, mode, u32 value): the GPU waits until the
                // event satisfies the comparison (the application waits mode
                // 0 for 1 on an event it set to 0, frame pacing). Queues run
                // at submission and cannot stall, so the wait is evaluated
                // (mode 0 as equal, 1 as at least, inferred) and execution
                // continues; unsatisfied waits are counted in the report.
                // SignalEvent(event, mode, location, flags, u32 value): the
                // GPU writes (mode 0) or adds (1) the value when it reaches
                // the command; location (which pipeline stage) has no host
                // meaning since earlier commands have already run.
                // UpdateUniformBuffer: the data captured at record time is
                // written into the buffer when the command runs.
                if rest == "UpdateUniformBuffer" {
                    let (address, range) = self.uniform_update_range(command).map_err(stop)?;
                    let size = command.x[4];
                    // Captured words already have guest byte order on little-endian
                    // hosts. Exclude any padding in the final word.
                    #[cfg(target_endian = "little")]
                    let words = &command.captured;
                    #[cfg(target_endian = "big")]
                    let words = &command
                        .captured
                        .iter()
                        .map(|w| w.to_le())
                        .collect::<Vec<_>>();
                    let bytes = bytemuck::cast_slice::<u64, u8>(words)
                        .get(..size as usize)
                        .ok_or_else(|| stop("truncated uniform update".into()))?;
                    if !self
                        .queue_uniform_update(core, address, range.clone(), bytes)
                        .map_err(stop)?
                    {
                        core.memory.write(range.start, bytes)?;
                    }
                    self.gpu_invalidate(range, None);
                    return Ok(());
                }
                if rest == "SignalEvent" {
                    let serial = self.gpu_recorded_serial();
                    self.gpu_observable(serial);
                    let address = self.event_address(command.x[1]).map_err(stop)?;
                    self.wait_for_queue_reads(
                        "stat: queued read waits before event signal",
                        address..address + 4,
                    )
                    .map_err(stop)?;
                    let value = command.x[5] as u32;
                    let new = match command.x[2] as u32 {
                        0 => value,
                        1 => core.memory.read_u32(address)?.wrapping_add(value),
                        mode => {
                            return Err(stop(format!("event signal mode {mode} is not modeled")));
                        }
                    };
                    core.memory.write_u32(address, new)?;
                    return Ok(());
                }
                if rest == "WaitEvent" {
                    let address = self.event_address(command.x[1]).map_err(stop)?;
                    let (mode, target) = (command.x[2] as u32, command.x[3] as u32);
                    let value = core.memory.read_u32(address)?;
                    let satisfied = match mode {
                        0 => value == target,
                        1 => value >= target,
                        _ => return Err(stop(format!("event wait mode {mode} is not modeled"))),
                    };
                    if !satisfied {
                        *self
                            .skipped_work
                            .entry("WaitEvent unsatisfied".into())
                            .or_default() += 1;
                    }
                    return Ok(());
                }
                if is_work_command(rest) && debug_var_os("ECHORA_NVN_SKIP_WORK").is_some() {
                    *self.skipped_work.entry(rest.into()).or_default() += 1;
                    return Ok(());
                }
                Err(stop(format!(
                    "command is not modeled (x {:x?})",
                    &command.x[..5]
                )))
            }
        }
    }

    /// Write tightly packed texels (format blocks, row after row, slice after
    /// slice) from guest memory at `source` into `region` (x, y, z, width,
    /// height, depth) of `texture`'s level 0. Storage is block-linear (buffer
    /// textures are linear), so the write is swizzled the way the GPU reads
    /// it. 1D, 2D, 3D, rectangle and buffer textures are modeled; views of
    /// other levels or layers are not.
    /// Copy tightly packed texels between CPU memory at `source` and the
    /// texture's storage: into the texture when `to_texture`, else out.
    /// Keep the linear rows of a whole-level copy into `texture` (see
    /// `copy_texels`) for its next upload; any other copy forgets them.
    fn record_copied_level(&mut self, texture: u64, copied: Option<(u64, Vec<u8>)>) {
        let Some(backend) = self.gpu.as_mut() else {
            return;
        };
        match copied {
            Some((sample, rows)) => {
                if backend.copied_levels.len() >= 64 {
                    backend.copied_levels.clear();
                }
                backend
                    .copied_levels
                    .insert(texture, (sample, std::sync::Arc::new(rows)));
            }
            None => {
                backend.copied_levels.remove(&texture);
            }
        }
    }

    fn copy_texels(
        &mut self,
        core: &mut Guest,
        texture: u64,
        transfer: TexelTransfer,
        source: u64,
        to_texture: bool,
    ) -> Result<Option<(u64, Vec<u8>)>, TexelError> {
        let texture_object = texture;
        let texture = self
            .object(texture, "Texture")
            .map_err(TexelError::Invalid)?;
        let get = |key: &str| texture.builder.get(key).map(|value| value.x[0] as u32);
        let format = get("Format").unwrap_or(0);
        let info = crate::nvn_format::info(format)
            .ok_or_else(|| TexelError::Stop(format!("texture format {format} is not modeled")))?;
        let target = get("Target").unwrap_or(1);
        let (width, mut height) = (get("Width").unwrap_or(1), get("Height").unwrap_or(1));
        let depth = if target == 2 {
            get("Depth").unwrap_or(1)
        } else {
            1
        };
        // Array and cube targets keep their layers (faces) in Depth; the
        // region's z selects them. Each layer is a whole mip chain at a fixed
        // stride (the per-layer size block_linear_size uses). A 1D array
        // (target 3) keeps its layers in Height and selects them with the
        // region's y: each layer is one row, the region's y/height become
        // its z/depth.
        let layers = match target {
            4 | 6 | 8 | 9 => get("Depth").unwrap_or(1),
            3 => std::mem::replace(&mut height, 1),
            _ => 1,
        };
        let levels = get("Levels").unwrap_or(1).max(1);
        let [level, layer] = transfer.bases;
        if level >= u64::from(levels) || level >= 32 || layer >= u64::from(layers.max(1)) {
            return Err(TexelError::Invalid(
                "texture view is outside the texture".into(),
            ));
        }
        let level = level as u32;
        let layout = texture_layout_layers(
            &texture.builder,
            info,
            [width, height, depth],
            layers,
            levels,
        );
        let layer_stride = if layers > 1 {
            let pair = crate::nvn_format::Layers { count: 2, ..layout };
            crate::nvn_format::block_linear_size(info, width, height, 1, pair, levels).0 / 2
        } else {
            0
        };
        let [rx, ry, rz, rw, rh, rd] = transfer.region_for(target);
        let rz = rz
            .checked_add(layer as u32)
            .ok_or_else(|| TexelError::Invalid("texture view layer overflows".into()))?;
        let base_extent = [width, height, depth];
        let (width, height, depth) = (
            (width >> level).max(1),
            (height >> level).max(1),
            (depth >> level).max(1),
        );
        let stride = texture.builder.get("Stride").map_or(0, |value| value.x[0]);
        if !matches!(target, 0..=4 | 7..=10)
            || rz.checked_add(rd).is_none_or(|end| end > depth.max(layers))
        {
            return Err(TexelError::Stop(format!(
                "texel write to target {target} at depth {rz}+{rd} of {depth}"
            )));
        }
        if rx.checked_add(rw).is_none_or(|end| end > width)
            || ry.checked_add(rh).is_none_or(|end| end > height.max(1))
        {
            return Err(TexelError::Invalid(format!(
                "region {rx},{ry} {rw}x{rh} outside {width}x{height}"
            )));
        }
        let (bw, bh) = (info.block_width, info.block_height);
        if rx % bw != 0 || ry % bh != 0 {
            return Err(TexelError::Invalid("region is not block aligned".into()));
        }
        let linear = transfer.layout(texture).map_err(TexelError::Invalid)?;
        if linear.size == 0 {
            return Ok(None);
        }
        let bytes = u64::from(info.bytes_per_block);
        let (columns, rows) = (rw.div_ceil(bw), rh.div_ceil(bh));
        let row_size = u64::from(columns) * bytes;
        let [base_width, base_height, base_depth] = base_extent;
        let shape =
            crate::nvn_format::level_block_shape(info, base_height, base_depth, layout, level);
        let level_offset = crate::nvn_format::block_linear_level_offset(
            info,
            base_width,
            base_height,
            base_depth,
            layout,
            level,
        );
        let storage = texture
            .builder
            .get("Storage")
            .ok_or_else(|| TexelError::Stop("texture has no storage".into()))?;
        let size = self
            .texture_storage_size(texture_object)
            .ok_or_else(|| TexelError::Stop("texture storage size is unknown".into()))?;
        let backing = self
            .texture_backing(storage, size)
            .map_err(TexelError::Stop)?;
        let base = match &backing {
            gpu::TextureBacking::Linear((_, range)) => Some(range.start),
            gpu::TextureBacking::Virtual { .. } => None,
        };
        let whole_level = (rx, ry, rz, rd) == (0, 0, 0, 1) && (rw, rh) == (width, height);
        let single_sample = get("Samples").unwrap_or(1) <= 1;
        if to_texture {
            for (_, range) in backing.pieces() {
                self.wait_for_queue_reads(
                    "stat: queued read waits before texture write",
                    range.clone(),
                )
                .map_err(TexelError::Stop)?;
            }
        }
        // A copy into the whole of a single 2D block-linear level (a movie
        // picture every present): tiled in memory with the rows' 16-byte
        // runs, then written back at once, instead of a guest write per run.
        // The level's storage is read first so its padding keeps its bytes.
        if let Some(base) = base
            && to_texture
            && stride == 0
            && level == 0
            && matches!(target, 1 | 7)
            && layers == 1
            && depth == 1
            && whole_level
            && bytes != 0
            && 16 % bytes == 0
            && linear.row_stride == row_size
        {
            let level_size =
                crate::nvn_format::block_linear_size(info, width, height, 1, layout, 1).0;
            let packed_size = row_size * u64::from(rows);
            // The buffer is kept between copies (a picture each present).
            // Without padding the rows cover every byte; otherwise the
            // level is read first.
            let mut tiled = std::mem::take(&mut *self.tiled_scratch.borrow_mut());
            tiled.resize(level_size as usize, 0);
            if packed_size != level_size {
                core.memory
                    .read(base, &mut tiled)
                    .map_err(TexelError::Trap)?;
            }
            let mut linear = vec![0u8; packed_size as usize];
            core.memory
                .read(source, &mut linear)
                .map_err(TexelError::Trap)?;
            crate::nvn_format::pack_block_linear_level(
                &linear,
                &mut tiled,
                info,
                [width, height],
                shape,
            );
            core.memory.write(base, &tiled).map_err(TexelError::Trap)?;
            *self.tiled_scratch.borrow_mut() = tiled;
            // Padding can be read as texels by an alias with another layout.
            // Only a matching layout is fully overwritten in that case.
            if target == 1
                && levels == 1
                && single_sample
                && level_size == size
                && let gpu::TextureBacking::Linear((0, range)) = &backing
            {
                let padded = (packed_size != level_size).then_some(texture_object);
                self.discard_overwritten_targets(range, padded);
            } else if single_sample
                && bw == 1
                && bh == 1
                && let Some(key) = self.rendered_texel_destination(texture_object, 0, 0, 1)
            {
                self.write_rendered_texel_rows((key, 0, 0), [0, 0, width, height], &linear)
                    .map_err(TexelError::Stop)?;
            }
            // A single-level texture's upload can take these rows as they
            // are while its storage stays as written here.
            let copied = (levels == 1).then(|| {
                let sample =
                    gpu::texture_sample(core, base, level_size, format, [width, height, 1]);
                (sample, linear)
            });
            return Ok(copied);
        }
        let replace_pitch_backing = target == 1
            && levels == 1
            && whole_level
            && single_sample
            && stride == row_size
            && row_size.checked_mul(u64::from(rows)) == Some(size);
        let rendered = if to_texture
            && base.is_some()
            && !replace_pitch_backing
            && single_sample
            && bw == 1
            && bh == 1
        {
            self.rendered_texel_destination(texture_object, level, rz, rd)
        } else {
            None
        };
        if base.is_none() {
            for (_, range) in backing.pieces() {
                self.resolve_storage(core, Some(range.clone()))
                    .map_err(TexelError::Stop)?;
            }
        }
        let mut line = vec![0u8; row_size as usize];
        let mut written = Vec::new();
        let mut rendered_rows = Vec::new();
        // Move `length` bytes between the CPU line at `start` and texture
        // storage at `offset`, in the copy's direction.
        let mut transfer = |core: &mut Guest, line: &mut [u8], offset: u64| {
            let offset = level_offset + offset;
            if let Some(base) = base {
                return if to_texture {
                    core.memory.write(base + offset, line)
                } else {
                    core.memory.read(base + offset, line)
                }
                .map_err(TexelError::Trap);
            }
            // Unmapped bytes behave as they do in a sampled upload.
            if !to_texture {
                line.fill(0);
            }
            for (start, range) in backing.subranges(offset, line.len()) {
                let end = start + (range.end - range.start) as usize;
                if to_texture {
                    core.memory
                        .write(range.start, &line[start..end])
                        .map_err(TexelError::Trap)?;
                    written.push(range);
                } else {
                    core.memory
                        .read(range.start, &mut line[start..end])
                        .map_err(TexelError::Trap)?;
                }
            }
            Ok(())
        };
        let result = (|| {
            for slice in 0..rd {
                for row in 0..rows {
                    let from = source
                        + u64::from(slice) * linear.image_stride
                        + u64::from(row) * linear.row_stride;
                    if to_texture {
                        core.memory
                            .read(from, &mut line)
                            .map_err(TexelError::Trap)?;
                    }
                    if target == 10 {
                        // Buffer textures have one linear row.
                        transfer(core, &mut line, u64::from(rx) * bytes)?;
                    } else if stride != 0 {
                        let offset = u64::from(ry / bh + row) * stride + u64::from(rx / bw) * bytes;
                        transfer(core, &mut line, offset)?;
                    } else {
                        let (z, layer) = if layers > 1 {
                            (0, u64::from(rz + slice))
                        } else {
                            (rz + slice, 0)
                        };
                        // A run of blocks at consecutive addresses at a time.
                        let mut column = 0;
                        while column < columns {
                            let x = rx / bw + column;
                            let run =
                                crate::nvn_format::block_linear_run(info, x).min(columns - column);
                            let offset = layer * layer_stride
                                + crate::nvn_format::block_linear_offset_in(
                                    info,
                                    width,
                                    height,
                                    shape,
                                    x,
                                    ry / bh + row,
                                    z,
                                );
                            let start = (u64::from(column) * bytes) as usize;
                            transfer(
                                core,
                                &mut line[start..start + (u64::from(run) * bytes) as usize],
                                offset,
                            )?;
                            column += run;
                        }
                    }
                    if let Some(key) = rendered {
                        // Upload the rows actually read from the source,
                        // preserving all untouched pixels in the GPU image.
                        rendered_rows.extend_from_slice(&line);
                        if rendered_rows.len() >= 1 << 20 || row + 1 == rows {
                            let count = (rendered_rows.len() / line.len()) as u32;
                            self.write_rendered_texel_rows(
                                (key, level, rz + slice),
                                [rx, ry + row + 1 - count, rw, count],
                                &rendered_rows,
                            )
                            .map_err(TexelError::Stop)?;
                            rendered_rows.clear();
                        }
                    } else if !to_texture {
                        core.memory.write(from, &line).map_err(TexelError::Trap)?;
                    }
                }
            }
            Ok(None)
        })();
        gpu::merge_ranges(&mut written);
        for range in written {
            self.gpu_invalidate(range, None);
        }
        // A successful full pitch-linear write with no row or trailing
        // padding replaces the complete backing. Old rendered texels must
        // no longer override these bytes when another texture aliases them.
        if result.is_ok()
            && to_texture
            && replace_pitch_backing
            && let gpu::TextureBacking::Linear((0, range)) = &backing
        {
            self.discard_overwritten_targets(range, None);
        }
        result
    }

    /// The code window of the stage at GPU address `gpu` (up to 256 KiB:
    /// two gameplay programs run past 64 KiB; clipped to its memory pool
    /// and to readable memory) and its key: an
    /// FNV-1a hash of the program up to the end `sass::program_length` finds.
    /// Windows are cached by address. Pool flushes and shader registrations
    /// can invalidate them. Compare all keyed bytes and at least the first
    /// 512 bytes, or the entire window when a plugin can consume it.
    fn stage_code(&self, core: &Guest, gpu: u64) -> Option<(std::sync::Arc<Vec<u8>>, u64)> {
        // An external translator can inspect the entire window, even as a
        // fallback. Its decoder need not stop where the built-in one does.
        // GPU startup already loads the plugin. Do not load it in CPU-only
        // runs or when inventorying stages.
        let whole_window = self.gpu.is_some() && echora_gpu::shader::available();
        self.stage_code_window(core, gpu, whole_window)
    }

    fn stage_code_window(
        &self,
        core: &Guest,
        gpu: u64,
        whole_window: bool,
    ) -> Option<(std::sync::Arc<Vec<u8>>, u64)> {
        let (guest, remaining) = self.pool_for(gpu)?;
        let length = remaining.min(0x40000);
        // A cached window is reused while guest memory still holds the
        // bytes its key covers (the program, and at least its first 512
        // bytes): a program rewritten anywhere is read again, whether or not
        // a flush or a SetShaders said so.
        //
        // Within the replay of one guest submission a window is compared
        // once: the guest's writes before it submitted are in memory when
        // its replay starts, and a write after the submit is not ordered
        // with the console's GPU either. Flushes and program changes over
        // the window still drop it (`StageCodeCache::invalidate`), and work
        // outside a list's replay always compares.
        let submission = self.replayed_submission;
        if let Some((cached_guest, (code, key), keyed, compared)) =
            self.stage_cache.borrow_mut().entries.get_mut(&gpu)
            && *cached_guest == guest
            && code.len() as u64 == length
            && (!whole_window || *keyed == code.len())
        {
            if submission != 0 && *compared == submission {
                return Some((code.clone(), *key));
            }
            let checked = (*keyed).max(code.len().min(512)).min(code.len());
            if matches!(core.memory.equals(guest, &code[..checked]), Ok(true)) {
                *compared = submission;
                return Some((code.clone(), *key));
            }
        }
        let code = read_prefix(core, guest, length);
        let end = if whole_window {
            code.len()
        } else {
            crate::sass::program_length(&code).map_or(code.len(), |count| count * 16)
        };
        let key = code[..end]
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
            });
        let code = std::sync::Arc::new(code);
        self.stage_cache
            .borrow_mut()
            .insert(gpu, guest, (code.clone(), key), end, submission);
        Some((code, key))
    }

    /// Whether the code window cached for the stage at `gpu` (`code`) is no
    /// longer what guest memory holds there, past the program too; its
    /// entry is then dropped so the next `stage_code` reads it again.
    pub(super) fn stage_code_changed(&self, core: &Guest, gpu: u64, code: &[u8]) -> bool {
        let Some((guest, remaining)) = self.pool_for(gpu) else {
            return false;
        };
        let length = remaining.min(0x40000);
        let same = if code.len() as u64 == length {
            matches!(core.memory.equals(guest, code), Ok(true))
        } else {
            read_prefix(core, guest, length).as_slice() == code
        };
        if same {
            return false;
        }
        self.stage_cache.borrow_mut().entries.remove(&gpu);
        true
    }

    /// With ECHORA_DRAW_LOG set, append one JSON line per executed draw or
    /// dispatch:
    /// the bound program's stage keys (as in ECHORA_SHADER_DIR) and the
    /// per-slot bindings, the evidence for how NVN bindings reach the
    /// constant buffers translated shaders read.
    fn log_draw(&self, core: &Guest, command: &Command, path: &std::ffi::OsStr) {
        // Stage keys by stage bit, from each bound program's stages.
        let stages: Vec<serde_json::Value> = self
            .render
            .bound_programs()
            .map(|(bit, bind)| {
                let keys: Vec<String> = self
                    .objects
                    .get(&bind.program)
                    .map(|program| {
                        (0..6)
                            .filter_map(|index| program.state.get(&format!("Stage{index}")))
                            .filter_map(|stage| self.stage_code(core, stage.x[0]))
                            .map(|(_, key)| format!("{key:016x}"))
                            .collect()
                    })
                    .unwrap_or_default();
                serde_json::json!([bit.to_string(), format!("{:#x}", bind.program), keys])
            })
            .collect();
        let binds: Vec<serde_json::Value> = self
            .render
            .named_bindings()
            .map(|(key, bind)| serde_json::json!([key, bind.x[1..6]]))
            .collect();
        // Fixed-function state: each property's arguments.
        let states: serde_json::Map<String, serde_json::Value> = self
            .render
            .state
            .iter()
            .filter(|(key, bind)| key.ends_with("State") && !bind.states.is_empty())
            .map(|(key, bind)| {
                let elements: Vec<BTreeMap<&String, [u64; 4]>> = bind
                    .states
                    .iter()
                    .map(|props| props.iter().map(|(name, args)| (name, args.x)).collect())
                    .collect();
                (key.to_string(), serde_json::json!(elements))
            })
            .collect();
        // Indexed instanced draws also use x6 and x7 for the first instance
        // and the instance count.
        let args = if command.name == "nvnCommandBufferDrawElementsInstanced" {
            &command.x[1..8]
        } else {
            &command.x[1..6]
        };
        let line = serde_json::json!({
            "present": self.presented_frames,
            "colors": self.render.colors.iter().map(|texture| format!("{texture:x}")).collect::<Vec<_>>(),
            "depth": format!("{:x}", self.render.depth),
            "draw": command.name,
            "args": args,
            "stages": stages,
            "binds": binds,
            "states": states,
        });
        use std::io::Write;
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            && let Ok(mut encoded) = serde_json::to_vec(&line)
        {
            // JSON formatting writes individual fields and punctuation.
            // Stage a whole line so tracing each draw needs one append.
            encoded.push(b'\n');
            let _ = file.write_all(&encoded);
        }
    }

    /// ECHORA_TASK_DUMP: one mesh draw into `directory`: `draw.txt` (the
    /// command, each bound program's stages with their code and control
    /// addresses and keys, every per-slot binding), `stage-<key>.code` and
    /// `.control` per stage, and each memory pool any binding or the
    /// indirect record reaches, whole (up to 256 MiB), as
    /// `pool-<gpu address>.bin`, so the program's pointers find guest
    /// memory as the GPU would.
    fn dump_mesh_draw(
        &self,
        core: &Guest,
        command: &Command,
        directory: &std::path::Path,
        with_pools: bool,
    ) -> Result<Vec<(u64, u64, u64)>, String> {
        std::fs::create_dir_all(directory).map_err(|error| error.to_string())?;
        let write = |name: String, bytes: &[u8]| {
            std::fs::write(directory.join(&name), bytes).map_err(|error| format!("{name}: {error}"))
        };
        let mut text = format!(
            "present {} {} x {:x?}\n",
            self.presented_frames,
            command.name,
            &command.x[..6]
        );
        let mut addresses: Vec<u64> = Vec::new();
        if command.name.ends_with("Indirect") {
            addresses.push(command.x[1]);
            let words: Option<Vec<u32>> =
                self.gpu_to_guest(command.x[1], 16).ok().and_then(|guest| {
                    (0..4)
                        .map(|index| core.memory.read_u32(guest + index * 4).ok())
                        .collect()
                });
            text += &format!("indirect record words {words:x?}\n");
        }
        for (bit, bind) in self.render.bound_programs() {
            text += &format!("program bit {bit} object {:#x}\n", bind.program);
            let Some(object) = self.objects.get(&bind.program) else {
                continue;
            };
            for index in 0..6 {
                let Some(stage) = object.state.get(&format!("Stage{index}")) else {
                    continue;
                };
                let Some((code, stage_key)) = self.stage_code(core, stage.x[0]) else {
                    continue;
                };
                let kind = code.get(..4).map_or(0, |word| {
                    (u32::from_le_bytes(word.try_into().unwrap()) >> 10) & 0xf
                });
                text += &format!(
                    "stage {index} key {stage_key:016x} kind {kind} code {:#x} control {:#x}\n",
                    stage.x[0], stage.x[1]
                );
                write(format!("stage-{stage_key:016x}.code"), &code)?;
                let mut control = vec![0u8; 4096];
                if core.memory.read(stage.x[1], &mut control).is_ok() {
                    write(format!("stage-{stage_key:016x}.control"), &control)?;
                }
            }
        }
        let mut binds: Vec<_> = self.render.named_bindings().collect();
        binds.sort_unstable_by_key(|(key, _)| *key);
        for (key, bind) in binds {
            text += &format!("bind {key} x {:x?}\n", &bind.x[1..6]);
            // A uniform block's bytes as the draw reads them:
            // uniform-STAGE-SLOT.bin (BindUniformBuffer(cmd, stage, slot,
            // address, size)).
            if key.starts_with("BindUniformBuffer/") && bind.x[3] != 0 {
                let size = bind.x[4].min(0x10000);
                let mut bytes = vec![0u8; size as usize];
                if let Ok(guest) = self.gpu_to_guest(bind.x[3], size)
                    && core.memory.read(guest, &mut bytes).is_ok()
                {
                    write(format!("uniform-{}-{}.bin", bind.x[1], bind.x[2]), &bytes)?;
                }
            }
            if key.starts_with("BindUniformBuffer")
                || key.starts_with("BindStorageBuffer")
                || key.starts_with("BindVertexBuffer")
            {
                addresses.push(
                    bind.x[if key.starts_with("BindVertexBuffer") {
                        2
                    } else {
                        3
                    }],
                );
            }
        }
        // Each pool reached, whole.
        // Pointers held in the task and mesh stages' storage buffers (the
        // first 4 KiB of each), one level deep: an 8-byte value inside a
        // pool's GPU range is followed (`pointer` lines), as are the
        // addresses in ECHORA_TASK_DUMP_ADDRESSES (hex, comma-separated).
        let mut pointers: Vec<u64> = debug_var("ECHORA_TASK_DUMP_ADDRESSES")
            .ok()
            .map(|list| {
                list.split(',')
                    .filter_map(|item| {
                        u64::from_str_radix(item.trim().trim_start_matches("0x"), 16).ok()
                    })
                    .collect()
            })
            .unwrap_or_default();
        for ((stage, _), bind) in self.render.bound_storage.iter() {
            if !matches!(stage, 5..=7) {
                continue;
            }
            let length = bind.x[4].min(4096) & !7;
            let Ok(guest) = self.gpu_to_guest(bind.x[3], length) else {
                continue;
            };
            let mut bytes = vec![0u8; length as usize];
            if core.memory.read(guest, &mut bytes).is_err() {
                continue;
            }
            for word in bytes.as_chunks::<8>().0 {
                let value = u64::from_le_bytes(*word);
                if value != 0 && self.pool_for(value).is_some() && !pointers.contains(&value) {
                    pointers.push(value);
                }
            }
        }
        for &pointer in &pointers {
            text += &format!(
                "pointer {pointer:#x}: resolves to {:x?}\n",
                self.pool_for(pointer)
            );
            addresses.push(pointer);
        }
        let addresses_reached: Vec<u64> = addresses.clone();
        let mut pools: Vec<(u64, u64, u64)> = Vec::new();
        for address in addresses.into_iter().filter(|address| *address != 0) {
            for (object, pool) in &self.objects {
                if pool.kind != "MemoryPool" {
                    continue;
                }
                let (Some(gpu), Some(storage)) =
                    (pool.state.get("GpuAddress"), pool.builder.get("Storage"))
                else {
                    continue;
                };
                let (gpu, memory, size) = (gpu.x[0], storage.x[0], storage.x[1]);
                if memory != 0
                    && (gpu..gpu + size).contains(&address)
                    && !pools.iter().any(|known| known.0 == gpu)
                {
                    pools.push((gpu, memory, size));
                    let flags = pool.builder.get("Flags").map_or(0, |flags| flags.x[0]);
                    text += &format!(
                        "pool {gpu:#x} object {object:#x} flags {flags:#x} made at present {:?} (now {})\n",
                        self.pool_made_at.get(object),
                        self.presented_frames
                    );
                }
            }
        }
        // Each address no dumped pool holds: what `pool_for` resolves it to
        // (a virtual pool's mapping) and the nearest pool below it.
        for &address in addresses_reached.iter().filter(|address| **address != 0) {
            if pools
                .iter()
                .any(|&(gpu, _, size)| (gpu..gpu + size).contains(&address))
            {
                continue;
            }
            let nearest = self
                .objects
                .iter()
                .filter(|(_, pool)| pool.kind == "MemoryPool")
                .filter_map(|(object, pool)| {
                    let gpu = pool.state.get("GpuAddress")?.x[0];
                    let storage = pool.builder.get("Storage")?;
                    (gpu <= address).then_some((gpu, *object, storage.x[0], storage.x[1]))
                })
                .max_by_key(|&(gpu, ..)| gpu);
            text += &format!(
                "unpooled {address:#x}: resolves to {:x?}, nearest pool below (gpu, object, storage, size) {nearest:x?}\n",
                self.pool_for(address)
            );
        }
        // Virtual pools any address lands in: each mapping (virtual GPU
        // range -> physical pool's GPU address and offset), and the
        // physical pools dumped as the others are.
        let mut virtuals: Vec<u64> = Vec::new();
        for (_, pool) in &self.objects {
            if pool.kind != "MemoryPool" {
                continue;
            }
            let (Some(gpu), Some(storage)) =
                (pool.state.get("GpuAddress"), pool.builder.get("Storage"))
            else {
                continue;
            };
            let (gpu, size) = (gpu.x[0], storage.x[1]);
            if storage.x[0] != 0
                || !addresses_reached
                    .iter()
                    .any(|address| (gpu..gpu + size).contains(address))
                || virtuals.contains(&gpu)
            {
                continue;
            }
            virtuals.push(gpu);
            text += &format!("virtual pool {gpu:#x} size {size:#x}\n");
            for (name, mapping) in &pool.state {
                let Some(offset) = name
                    .strip_prefix(VIRTUAL_MAPPING)
                    .and_then(|hex| u64::from_str_radix(hex, 16).ok())
                else {
                    continue;
                };
                let [physical, physical_offset, length, _] = mapping.x;
                let Some(target) = self.objects.get(&physical) else {
                    continue;
                };
                let (Some(physical_gpu), Some(physical_storage)) = (
                    target.state.get("GpuAddress"),
                    target.builder.get("Storage"),
                ) else {
                    continue;
                };
                let physical_gpu = physical_gpu.x[0];
                text += &format!(
                    "mapping {:#x}+{length:#x} -> {:#x} (pool {physical_gpu:#x} +{physical_offset:#x})\n",
                    gpu + offset,
                    physical_gpu + physical_offset
                );
                if !pools.iter().any(|known| known.0 == physical_gpu) {
                    pools.push((physical_gpu, physical_storage.x[0], physical_storage.x[1]));
                    text += &format!(
                        "pool {physical_gpu:#x} object {physical:#x} flags {:#x} made at present {:?} (now {}) (behind virtual {gpu:#x})\n",
                        target.builder.get("Flags").map_or(0, |flags| flags.x[0]),
                        self.pool_made_at.get(&physical),
                        self.presented_frames
                    );
                }
            }
        }
        if !with_pools {
            write("draw.txt".into(), text.as_bytes())?;
            return Ok(pools);
        }
        for &(gpu, memory, size) in &pools {
            let length = size.min(256 << 20);
            let mut bytes = vec![0u8; length as usize];
            core.memory
                .read(memory, &mut bytes)
                .map_err(|trap| format!("pool {gpu:#x}: {trap:?}"))?;
            text += &format!("pool {gpu:#x} size {size:#x} dumped {length:#x}\n");
            write(format!("pool-{gpu:x}.bin"), &bytes)?;
        }
        write("draw.txt".into(), text.as_bytes())?;
        Ok(pools)
    }

    /// The stage keys of every bound program (as ECHORA_SHADER_DIR names
    /// them).
    fn bound_stage_keys(&self, core: &Guest) -> Vec<u64> {
        let mut keys = Vec::new();
        for (_, bind) in self.render.bound_programs() {
            let Some(object) = self.objects.get(&bind.program) else {
                continue;
            };
            for index in 0..6 {
                if let Some(stage) = object.state.get(&format!("Stage{index}"))
                    && let Some((_, stage_key)) = self.stage_code(core, stage.x[0])
                    && !keys.contains(&stage_key)
                {
                    keys.push(stage_key);
                }
            }
        }
        keys
    }

    /// Finish the requested images before returning the run's result.
    pub(crate) fn finish_png_capture(&mut self) -> Result<(), Trap> {
        self.png_capture.finish()
    }

    /// Presents so far.
    pub fn presents(&self) -> u64 {
        self.presented_frames
    }

    /// Debug aid for shader translation: with ECHORA_SHADER_DIR set, write
    /// each stage's code (up to 64 KiB, clipped to its memory pool) and
    /// control section (first 4 KiB) as stage-<key>.{code,control}. The code
    /// window is kept whole: library subroutines after the main EXIT belong
    /// to the program, and the translator finds the end itself. The key
    /// hashes the code up to the end `sass::program_length` finds, so a
    /// program shared by many NVN programs is written once.
    fn dump_shader_stages(
        &self,
        core: &Guest,
        stages: &[Args],
        directory: &std::path::Path,
    ) -> Result<(), String> {
        std::fs::create_dir_all(directory).map_err(|error| error.to_string())?;
        for stage in stages {
            let (gpu, control) = (stage.x[0], stage.x[1]);
            let Some((code, key)) = self.stage_code(core, gpu) else {
                continue;
            };
            let path = directory.join(format!("stage-{key:016x}.code"));
            if path.exists() {
                continue;
            }
            std::fs::write(
                directory.join(format!("stage-{key:016x}.control")),
                read_prefix(core, control, 0x1000),
            )
            .map_err(|error| error.to_string())?;
            std::fs::write(&path, &code[..]).map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    /// Issuing ever higher addresses for transient pools grows the dense
    /// GPU page table while the working set stays constant. Reuse only an
    /// identical mapping after its last recorded work completes. A stale
    /// GPU address must never resolve to a different allocation. Virtual
    /// pools can remap arbitrary pages and always get fresh addresses.
    fn reusable_pool_address(
        &self,
        storage: u64,
        size: u64,
        flags: u64,
        completed: u64,
    ) -> Option<(usize, u64)> {
        if storage == 0 || debug_var_os("ECHORA_RECYCLE_GPU_ADDRESSES").is_some_and(|v| v == "0") {
            return None;
        }
        self.retired_pool_addresses
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, &(recorded, pool))| {
                if recorded <= completed
                    && (pool.storage, pool.size, pool.flags) == (storage, size, flags)
                {
                    Some((index, pool.gpu?))
                } else {
                    None
                }
            })
    }

    /// Resolve again on replay resumption because the pool mapping may
    /// have changed while the NVN lock was released.
    fn uniform_update_range(
        &self,
        command: &Command,
    ) -> Result<(u64, std::ops::Range<u64>), String> {
        let address = command.x[1]
            .checked_add(command.x[3])
            .ok_or_else(|| "uniform update address overflow".to_owned())?;
        let size = command.x[4];
        let guest = self.gpu_to_guest(address, size)?;
        let end = guest
            .checked_add(size)
            .ok_or_else(|| "uniform update destination overflow".to_owned())?;
        Ok((address, guest..end))
    }

    /// Guest address of `size` bytes at GPU address `address`: the memory
    /// pool whose GPU range holds them, at the same offset in its storage.
    fn gpu_to_guest(&self, address: u64, size: u64) -> Result<u64, String> {
        self.pool_for(address)
            .filter(|(_, remaining)| size <= *remaining)
            .map(|(guest, _)| guest)
            .ok_or_else(|| format!("GPU range {address:#x}+{size:#x} is in no memory pool"))
    }

    /// The guest address of GPU address `address` and the bytes left in its
    /// memory pool. Sorted ranges and their running maximum end allow a
    /// binary search even when ranges overlap.
    fn pool_for(&self, address: u64) -> Option<(u64, u64)> {
        let index = self.indexed_pool_ranges();
        let ranges = &index.entries;
        let after = index.buckets.after(ranges, address);
        ranges[..after]
            .iter()
            .rev()
            .take_while(|range| address < range.furthest_end)
            .find_map(|range| {
                let offset = address - range.gpu;
                (offset < range.size).then(|| (range.guest + offset, range.size - offset))
            })
    }

    fn indexed_pool_ranges(&self) -> std::cell::RefMut<'_, PoolRanges> {
        let mut index = self.pool_ranges.borrow_mut();
        if index.epoch != Some(self.pool_epoch) {
            self.index_pool_ranges(&mut index);
            index.epoch = Some(self.pool_epoch);
        }
        index
    }

    fn pool_allocation(
        &self,
        address: u64,
        known: Option<PoolAllocation>,
    ) -> Option<PoolAllocation> {
        known.or_else(|| {
            let pool = self
                .objects
                .get(&address)
                .filter(|pool| pool.kind == "MemoryPool")?;
            let storage = pool.builder.get("Storage")?;
            Some(PoolAllocation {
                storage: storage.x[0],
                size: storage.x[1],
                gpu: pool.state.get("GpuAddress").map(|args| args.x[0]),
                flags: pool.builder.get("Flags").map_or(0x21, |args| args.x[0]),
            })
        })
    }

    fn index_pool_ranges(&self, index: &mut PoolRanges) {
        use echora_shader_abi::PAGE_SIZE;

        index.entries.clear();
        index.page_pools.clear();
        let mut add = |gpu, size, guest| {
            index.entries.push(PoolRange {
                gpu,
                size,
                guest,
                furthest_end: 0,
            })
        };
        for (&address, &known) in &self.memory_pools {
            let Some(PoolAllocation {
                storage: base,
                size,
                gpu: Some(gpu),
                flags,
            }) = self.pool_allocation(address, known)
            else {
                continue;
            };
            let gpu_visible = gpu != 0 && size != 0;
            if base != 0 {
                add(gpu, size, base);
                // GPU_NO_ACCESS exposes the allocation only through aliases.
                if gpu_visible && flags & 8 == 0 {
                    index.page_pools.push(PagePool {
                        owner: address,
                        base,
                        backing_size: size,
                        offset: 0,
                        gpu,
                        size,
                        flags,
                    });
                }
                continue;
            }
            for (name, mapping) in &self.objects[&address].state {
                let Some(offset) = name
                    .strip_prefix(VIRTUAL_MAPPING)
                    .and_then(|hex| u64::from_str_radix(hex, 16).ok())
                else {
                    continue;
                };
                let Some((backing, range)) = self.virtual_mapping_backing(mapping) else {
                    continue;
                };
                let gpu = gpu + offset;
                let size = range.end - range.start;
                add(gpu, size, range.start);
                let physical_offset = mapping.x[1];
                if gpu_visible
                    && physical_offset.is_multiple_of(PAGE_SIZE)
                    && gpu.is_multiple_of(PAGE_SIZE)
                {
                    index.page_pools.push(PagePool {
                        owner: address,
                        base: backing.storage,
                        backing_size: backing.size,
                        offset: physical_offset,
                        gpu,
                        size,
                        flags: backing.flags,
                    });
                }
            }
        }
        // Resident buffers are keyed by storage base. Choose their size
        // before emitting any device addresses, including virtual aliases.
        // Changing the common size also invalidates carried page mappings.
        index.resident_extents.clear();
        index.private_aliases = 0;
        for pool in &index.page_pools {
            if pool.flags & 6 == 0 {
                let size = index.resident_extents.entry(pool.base).or_default();
                *size = (*size).max(pool.backing_size);
            }
        }
        for pool in &mut index.page_pools {
            if pool.flags & 6 == 0 {
                let size = index.resident_extents[&pool.base];
                if size > pool.backing_size {
                    pool.backing_size = size;
                    index.private_aliases += 1;
                }
            }
        }
        // Host-visible pools can also use a resident buffer for reports
        // and indirect arguments. Reserve room for them without extending
        // any private mapping or its initial upload.
        if !index.resident_extents.is_empty() {
            for (&address, &known) in &self.memory_pools {
                if let Some(pool) = self.pool_allocation(address, known)
                    && let Some(extent) = index.resident_extents.get_mut(&pool.storage)
                {
                    *extent = (*extent).max(pool.size);
                }
            }
        }
        index.finish_ranges();
    }

    fn virtual_mapping_storage(&self, mapping: &Args) -> Option<std::ops::Range<u64>> {
        self.virtual_mapping_backing(mapping)
            .map(|(_, range)| range)
    }

    fn virtual_mapping_backing(
        &self,
        mapping: &Args,
    ) -> Option<(PoolAllocation, std::ops::Range<u64>)> {
        let [physical, offset, size, _] = mapping.x;
        let backing = self.pool_allocation(
            physical,
            self.memory_pools.get(&physical).copied().flatten(),
        )?;
        let end = offset.checked_add(size)?;
        let base = backing.storage;
        if base == 0 || end > backing.size {
            return None;
        }
        Some((backing, base.checked_add(offset)?..base.checked_add(end)?))
    }

    #[inline]
    fn texture_properties(&self, texture: u64) -> Result<TextureProperties, String> {
        let mut map = self.texture_properties.borrow_mut();
        if let Some(known) = map.get(&texture) {
            return Ok(*known);
        }
        let object = self.object(texture, "Texture")?;
        let properties = TextureProperties::from_builder(&object.builder);
        map.insert(texture, properties);
        Ok(properties)
    }

    fn texture_extent(&self, texture: u64) -> Result<(u32, u32), String> {
        self.texture_properties(texture)?.extent(texture)
    }

    fn bag(&self, address: u64, kind: &str) -> Result<BTreeMap<String, Args>, String> {
        Ok(bag_in(&read_shared(self.bags.at(address)), address, kind)?
            .props
            .clone())
    }

    /// The handle workers record command buffers through without the NVN
    /// state's lock (see `Recorder`).
    fn command_buffer_state(&self) -> CommandBufferState<'_> {
        CommandBufferState {
            buffers: &self.command_buffers,
            registry: &self.registry,
        }
    }

    pub fn recorder(&self) -> Recorder {
        Recorder {
            lists: self.lists.clone(),
            bags: self.bags.clone(),
            command_buffers: self.command_buffers.clone(),
            registry: self.registry.clone(),
        }
    }

    /// Signal a sync, noting the GPU submission that holds the work
    /// before it (what a CPU wait on it has to wait for).
    fn signal_sync(&mut self, sync: u64, args: Args) {
        let serial = self.gpu_recorded_serial();
        let marker = self.gpu_observable(serial).unwrap_or(0);
        {
            let mut registry = write_shared(&self.registry);
            registry.unsignaled.remove(&sync);
            registry.signaled.insert(sync, serial);
            // Results of the work before the fence may still be stored by
            // this call; the state is published again when it returns.
            registry.resolve_pending = true;
        }
        if let Some(object) = self.objects.get_mut(&sync) {
            object.state.insert("Signaled".into(), args);
            let mut recorded = Args::default();
            recorded.x[0] = serial;
            recorded.x[1] = marker;
            object.state.insert("GpuSerial".into(), recorded);
        }
    }

    fn object(&self, address: u64, kind: &str) -> Result<&Object, String> {
        self.objects
            .get(&address)
            .filter(|object| object.kind == kind)
            .ok_or_else(|| format!("{kind} {address:#x} is not initialized"))
    }

    fn require_device(&self, builder: &BTreeMap<String, Args>) -> Result<(), String> {
        let device = builder
            .get("Device")
            .ok_or_else(|| "builder device was never set".to_string())?;
        self.object(device.x[0], "Device").map(|_| ())
    }

    /// Guest address of an initialized event's u32: its builder's storage
    /// (memory pool, offset) inside the pool's storage.
    fn event_address(&self, event: u64) -> Result<u64, String> {
        let event = self.object(event, "Event")?;
        let storage = event
            .builder
            .get("Storage")
            .copied()
            .ok_or("event has no storage")?;
        let pool = self.object(storage.x[0], "MemoryPool")?;
        let pool_storage = pool.builder["Storage"];
        if pool_storage.x[0] == 0 || storage.x[1].saturating_add(4) > pool_storage.x[1] {
            return Err(format!(
                "event storage {:#x}+{:#x} outside its pool",
                storage.x[0], storage.x[1]
            ));
        }
        Ok(pool_storage.x[0] + storage.x[1])
    }

    /// SetShaders(count, const NVNshaderData*) on an initialized program.
    /// Each entry (`stride` bytes) starts with the GPU address of a compiled
    /// stage and a
    /// pointer to its control section (inferred from the 16-byte stride at
    /// the call sites). The stages are kept for shader translation; nothing
    /// is compiled yet, so the program always links.
    fn set_program_shaders(
        &mut self,
        core: &mut Guest,
        program: u64,
        count: u64,
        data: u64,
        stride: u64,
    ) -> Result<(), Trap> {
        // Bound programs resolve again (`program_memo`).
        self.flush_epoch += 1;
        let invalid = |message: String| Trap::InvalidState {
            message: format!("nvnProgram shaders: {message}"),
        };
        let count = count as u32;
        if count == 0 || count > 6 {
            return Err(invalid(format!("{count} shader stages")));
        }
        let mut stages = Vec::new();
        for index in 0..u64::from(count) {
            let entry = data + index * stride;
            stages.push(Args {
                x: [
                    core.memory.read_u64(entry)?,
                    core.memory.read_u64(entry + 8)?,
                    0,
                    0,
                ],
                v: [0; 2],
            });
        }
        let cache = self.stage_cache.get_mut();
        for stage in &stages {
            cache.entries.remove(&stage.x[0]);
        }
        if cache.entries.is_empty() {
            cache.guest_span = None;
        }
        if let Some(directory) = debug_var_os("ECHORA_SHADER_DIR") {
            self.dump_shader_stages(core, &stages, std::path::Path::new(&directory))
                .map_err(|error| invalid(format!("shader dump: {error}")))?;
        }
        let program = self
            .objects
            .get_mut(&program)
            .filter(|object| object.kind == "Program")
            .ok_or_else(|| invalid("program is not initialized".into()))?;
        program.state.retain(|key, _| !key.starts_with("Stage"));
        for (index, stage) in stages.into_iter().enumerate() {
            program.state.insert(format!("Stage{index}"), stage);
        }
        Ok(())
    }

    /// An object made or removed at `address` invalidates the cached
    /// properties that depend on its builder or memory pool.
    fn object_changed(&mut self, address: u64, kind: &str) {
        match kind {
            "Program" => self.flush_epoch += 1,
            "MemoryPool" => {
                self.storage_memo.get_mut().pool_changed(address);
                self.invalidate_target_pool(address);
            }
            "Texture" => {
                self.target_shapes.1.remove(&address);
                self.storage_memo.get_mut().forget_texture(address);
                self.texture_properties.get_mut().remove(&address);
                self.layout_memo.get_mut().remove(&address);
                self.invalidate_target_texture(address);
            }
            _ => {}
        }
    }

    /// Remove the object at `address` (see `Registry::objects`).
    fn forget_object(&mut self, address: u64) {
        self.objects.remove(&address);
        write_shared(&self.registry).objects.remove(&address);
    }

    fn initialize(
        &mut self,
        address: u64,
        kind: &str,
        builder: BTreeMap<String, Args>,
    ) -> Result<(), String> {
        {
            // Command buffers are initialized without the NVN state: the
            // registry's objects name them too.
            let mut registry = write_shared(&self.registry);
            if self.objects.contains_key(&address) || registry.objects.contains_key(&address) {
                return Err(format!("{kind} {address:#x} is already initialized"));
            }
            registry.objects.insert(address, intern(kind));
        }
        if kind == "CommandBuffer" {
            write_shared(&self.command_buffers).insert(address, Default::default());
            return Ok(());
        }
        self.object_changed(address, kind);
        if kind == "MemoryPool" {
            self.memory_pools.insert(address, None);
            self.new_pools.push(address);
            if debug_var_os("ECHORA_TASK_DUMP").is_some() {
                self.pool_made_at.insert(address, self.presented_frames);
            }
        }
        self.objects.insert(
            address,
            Object {
                kind: kind.into(),
                builder,
                state: BTreeMap::new(),
            },
        );
        Ok(())
    }

    pub(crate) fn reset_call_profile(&mut self) {
        self.lists.lock().recorder_publications = 0;
        self.calls.clear();
        self.call_microseconds.clear();
    }

    pub fn report(&self) -> serde_json::Value {
        let objects = self.objects.len()
            + read_shared(&self.command_buffers).len()
            + read_shared(&self.registry).samplers.len();
        let lists = self.lists.lock();
        let mut calls = self.calls.clone();
        if lists.recorder_publications != 0 {
            *calls
                .entry("nvnCommandBufferEndRecording".into())
                .or_default() += lists.recorder_publications;
        }
        let mut report = serde_json::json!({
            "model": "host_nvn_entry_points",
            "objects": objects,
            "devices": self.objects.values().filter(|o| o.kind == "Device").collect::<Vec<_>>(),
            "hooked_exports": self.hooks.values().collect::<Vec<_>>(),
            "entry_points_looked_up": self.thunks.len(),
            "calls": calls,
            "call_microseconds": self.call_microseconds,
            "replay_microseconds": self.replay_microseconds,
            "presented_frames": self.presented_frames,
            "texture_log": self.texture_log,
            "texture_address_resolutions": self.storage_memo.borrow().resolutions,
            "texture_address_retained_hits": self.storage_memo.borrow().retained_hits,
            "stale_command_submissions": self.stale_command_submissions,
            "capped_command_lists": lists.capped_command_lists,
            "archived_command_lists": lists.archived_lists.len(),
            "archived_command_bytes": lists.archived_lists.values().map(ArchivedList::bytes).sum::<usize>(),
            "restored_command_lists": lists.restored_command_lists,
            "kept_command_lists": lists.command_lists.len(),
            "kept_commands": lists.command_list_commands,
            "command_limit": command_limit(),
            "kept_lists_by_buffer": lists.kept_lists_by_buffer(),
            "skipped_work": self.skipped_work,
            "forced_waits": self.forced_waits,
            "sync_timeouts": self.sync_timeouts.iter().map(|(sync, count)| (format!("{sync:#x}"), count)).collect::<BTreeMap<_, _>>(),
            "gpu_notes": self.gpu.as_ref().map(|backend| backend.notes_with_stats()),
            "gpu_flushes": self.gpu.as_ref().map(|backend| {
                [
                    backend.renderer.flushes,
                    backend.renderer.flush_wait_microseconds,
                    backend.renderer.targets_created,
                    backend.renderer.targets_recreated,
                    backend.renderer.partial_clears,
                    backend.renderer.descaled,
                ]
            }),
        });
        if !self.present_timestamps_us.is_empty() {
            report["present_timestamps_us"] = serde_json::json!(self.present_timestamps_us);
        }
        report
    }
}

/// Storage size and alignment of a texture described by builder properties.
/// Targets (inferred from the application's nn::gfx conversion, which picks
/// them by dimension and sample count, and consistent with NVN's public enum
/// order): 0 1D, 1 2D, 2 3D, 3 1D array (layers in Height), 4 2D array, 5 2D
/// multisample, 6 2D multisample array, 7 rectangle, 8 cube map (depth 6), 9
/// cube map array (depth 6 x layers), 10 buffer (the application sizes it
/// with SetSize1D in texels of its format). Array and cube targets carry their
/// layers in Depth. Buffer textures are linear: width times the texel size,
/// with the 256-byte alignment used for every buffer.
/// Up to `length` bytes at `address`, shrunk to the readable prefix when the
/// window crosses unmapped memory.
fn read_prefix(core: &Guest, address: u64, length: u64) -> Vec<u8> {
    let mut bytes = vec![0u8; length as usize];
    let readable = read_prefix_into(core, address, &mut bytes);
    bytes.truncate(readable);
    bytes
}

fn read_prefix_into(core: &Guest, address: u64, bytes: &mut [u8]) -> usize {
    let mut readable = 0;
    let mut chunk = bytes.len();
    while chunk != 0 {
        let end = readable + chunk;
        if core
            .memory
            .read(address + readable as u64, &mut bytes[readable..end])
            .is_ok()
        {
            readable = end;
            chunk = chunk.min(bytes.len() - readable);
        } else {
            // Keep bytes already read while locating the boundary of the
            // readable range with progressively smaller requests.
            chunk /= 2;
        }
    }
    readable
}

/// `layers` array layers of the texture `props` describe, with the block
/// shape its Flags give it (`nvn_format::texture_layers`).
pub(crate) fn texture_layout_layers(
    props: &BTreeMap<String, Args>,
    info: crate::nvn_format::FormatInfo,
    [width, height, depth]: [u32; 3],
    layers: u32,
    levels: u32,
) -> crate::nvn_format::Layers {
    let flags = props.get("Flags").map_or(0, |value| value.x[0]);
    // SetPackagedTextureLayout's eight bytes, captured when it was called
    // (in X1).
    // ECHORA_IGNORE_PACKAGED_LAYOUT=1 (debugging): the extent's shape
    // instead, for comparison.
    let packaged = props
        .get("PackagedTextureLayout")
        .filter(|value| value.x[0] != 0)
        .filter(|_| debug_var_os("ECHORA_IGNORE_PACKAGED_LAYOUT").is_none())
        .map(|value| value.x[1] as u8);
    crate::nvn_format::texture_layers(info, width, height, depth, layers, levels, flags, packaged)
}

fn texture_builder_result(name: &str, props: &BTreeMap<String, Args>) -> Result<u64, String> {
    match name {
        // The host currently exposes one storage class and no separate
        // allocation for the guest's depth culling state.
        "nvnTextureBuilderGetStorageClass" => Ok(1),
        "nvnTextureBuilderGetZCullStorageSize" => Ok(0),
        "nvnTextureBuilderGetStorageSize" => texture_storage(props).map(|(size, _)| size),
        "nvnTextureBuilderGetStorageAlignment" => {
            texture_storage(props).map(|(_, alignment)| alignment)
        }
        _ => unreachable!("only texture builder storage queries use this path"),
    }
}

fn texture_storage(props: &BTreeMap<String, Args>) -> Result<(u64, u64), String> {
    let get = |key: &str| props.get(key).map(|value| value.x[0] as u32);
    let format = get("Format").ok_or("texture format was never set")?;
    let info = crate::nvn_format::info(format)
        .ok_or_else(|| format!("texture format {format} is not modeled"))?;
    let target = get("Target").ok_or("texture target was never set")?;
    let width = get("Width").ok_or("texture width was never set")?;
    let height = get("Height").unwrap_or(1);
    let depth = get("Depth").unwrap_or(1);
    let levels = get("Levels").unwrap_or(1);
    let samples = get("Samples").unwrap_or(0).max(1);
    let max_width = if target == 10 { 1 << 27 } else { 32768 };
    if width == 0
        || width > max_width
        || height == 0
        || height > 32768
        || levels == 0
        || levels > 16
    {
        return Err(format!("texture {width}x{height} with {levels} levels"));
    }
    // Linear (pitch) textures: SetStride gives the row pitch in bytes.
    let stride = props.get("Stride").map_or(0, |value| value.x[0]);
    if stride != 0 && target != 10 {
        if levels != 1 || !matches!(target, 1 | 7) {
            return Err(format!(
                "linear texture target {target} with {levels} levels"
            ));
        }
        let rows = u64::from(height.div_ceil(info.block_height));
        return Ok((stride * rows, 256));
    }
    if target == 10 {
        if info.block_width != 1 || info.block_height != 1 || levels != 1 {
            return Err(format!(
                "buffer texture of format {format} with {levels} levels"
            ));
        }
        return Ok((u64::from(width) * u64::from(info.bytes_per_block), 256));
    }
    let (height, depth, layers) = match target {
        0 => (1, 1, 1),
        1 | 5 | 7 => (height, 1, 1),
        2 => (height, depth, 1),
        3 => (1, 1, height),
        4 | 6 | 8 | 9 => (height, 1, depth),
        _ => return Err(format!("texture target {target} is not modeled")),
    };
    // Multisampled surfaces store their samples as a larger grid.
    let (sample_x, sample_y) = match samples {
        1 => (1, 1),
        2 => (2, 1),
        4 => (2, 2),
        8 => (4, 2),
        _ => return Err(format!("{samples} samples")),
    };
    let (width, height) = (width * sample_x, height * sample_y);
    Ok(crate::nvn_format::block_linear_size(
        info,
        width,
        height,
        depth,
        texture_layout_layers(props, info, [width, height, depth], layers, levels),
        levels,
    ))
}

/// Why a texel transfer could not run.
enum TexelError {
    Stop(String),
    Invalid(String),
    Trap(Trap),
}

/// A texture region and the view and byte strides captured for the transfer.
#[derive(Clone, Copy)]
struct TexelTransfer {
    region: [u32; 6],
    bases: [u64; 2],
    strides: [u64; 2],
}

struct LinearTexelLayout {
    row_stride: u64,
    image_stride: u64,
    size: u64,
}

impl TexelTransfer {
    fn recorded(command: &Command) -> Self {
        Self {
            region: std::array::from_fn(|index| command.captured[index] as u32),
            bases: [command.captured[7], command.captured[8]],
            strides: command.captured.get(9..11).map_or([0; 2], |s| [s[0], s[1]]),
        }
    }

    fn region_for(self, target: u32) -> [u32; 6] {
        if target == 3 {
            let [x, layer, _, width, layers, _] = self.region;
            [x, 0, layer, width, 1, layers]
        } else {
            self.region
        }
    }

    fn layout(self, texture: &Object) -> Result<LinearTexelLayout, String> {
        let get = |key: &str, default| {
            texture
                .builder
                .get(key)
                .map_or(default, |value| value.x[0] as u32)
        };
        let format = get("Format", 0);
        let info = crate::nvn_format::info(format)
            .ok_or_else(|| format!("texture format {format} is not modeled"))?;
        let [_, _, _, width, height, depth] = self.region_for(get("Target", 1));
        if width == 0 || height == 0 || depth == 0 {
            return Ok(LinearTexelLayout {
                row_stride: 0,
                image_stride: 0,
                size: 0,
            });
        }
        let row_size =
            u64::from(width.div_ceil(info.block_width)) * u64::from(info.bytes_per_block);
        let rows = u64::from(height.div_ceil(info.block_height));
        let [row_stride, image_stride] = self.strides;
        let row_stride = if row_stride == 0 {
            row_size
        } else {
            row_stride
        };
        if row_stride < row_size || row_stride > i64::MAX as u64 || image_stride > i64::MAX as u64 {
            return Err("invalid texture copy stride".into());
        }
        let span = || "texture copy span overflows".to_string();
        let plane = (rows - 1)
            .checked_mul(row_stride)
            .and_then(|start| start.checked_add(row_size))
            .ok_or_else(span)?;
        let image_stride = if image_stride == 0 {
            rows.checked_mul(row_stride).ok_or_else(span)?
        } else {
            image_stride
        };
        if depth > 1 && image_stride < plane {
            return Err("texture copy image stride overlaps previous rows".into());
        }
        let size = (u64::from(depth) - 1)
            .checked_mul(image_stride)
            .and_then(|start| start.checked_add(plane))
            .ok_or_else(span)?;
        Ok(LinearTexelLayout {
            row_stride,
            image_stride,
            size,
        })
    }
}

impl TexelError {
    fn into_trap(self, name: &str, pc: u64) -> Trap {
        match self {
            Self::Stop(message) => Trap::UnsupportedService {
                pc,
                service: "nvn".into(),
                command_id: None,
                message: format!("{name}: {message}"),
            },
            Self::Invalid(message) => Trap::InvalidState {
                message: format!("{name}: {message}"),
            },
            Self::Trap(trap) => trap,
        }
    }
}

/// NVNcopyRegion: six ints (x, y, z offsets; width, height, depth), NVN's
/// public layout.
fn read_region(core: &Guest, address: u64) -> Result<[u32; 6], Trap> {
    let mut region = [0u32; 6];
    for (index, value) in region.iter_mut().enumerate() {
        *value = core.memory.read_u32(address + index as u64 * 4)?;
    }
    Ok(region)
}

// The SDK's four-byte attribute and eight-byte stream travel with guest
// memory, including ordinary memcpy and prebuilt arrays. Bind captures the
// decoded values in the same format as previously recorded commands.
fn snapshot_vertex_states(
    core: &Guest,
    command: &mut Command,
    attribute: bool,
) -> Result<(), Trap> {
    let count = command.x[1] as u32 as usize;
    let stride = if attribute { 4 } else { 8 };
    let mut bytes = [0; 32 * 8];
    if count > 32 {
        return Err(Trap::InvalidState {
            message: format!("{}: invalid vertex state count {count}", command.name),
        });
    }
    if count == 0 {
        command.states = StateSnapshots::default();
        return Ok(());
    }
    let bytes = &mut bytes[..count * stride];
    core.memory.read(command.x[2], bytes)?;
    // A captured forest frame reused fewer than 50 layouts across over a
    // thousand draws. Share immutable snapshots on the recording worker.
    // Always read the guest bytes first: the same address can be rewritten.
    type Snapshots = std::cell::RefCell<FastMap<Vec<u8>, StateSnapshots>>;
    thread_local! {
        static ATTRIBUTES: Snapshots = Snapshots::default();
        static STREAMS: Snapshots = Snapshots::default();
    }
    let cache = if attribute { &ATTRIBUTES } else { &STREAMS };
    command.states = cache.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(states) = cache.get(&*bytes) {
            return states.clone();
        }
        let states = decode_vertex_states(bytes, attribute, stride);
        if cache.len() == 128 {
            cache.clear();
        }
        cache.insert(bytes.to_vec(), states.clone());
        states
    });
    Ok(())
}

fn decode_vertex_states(bytes: &[u8], attribute: bool, stride: usize) -> StateSnapshots {
    let args = |first: u32, second: u32| Args {
        x: [u64::from(first), u64::from(second), 0, 0],
        ..Args::default()
    };
    bytes
        .chunks_exact(stride)
        .enumerate()
        .map(|(index, element)| {
            let word = u32::from_le_bytes(element[..4].try_into().unwrap());
            let mut props = BTreeMap::from([("@Offset".into(), args((index * stride) as u32, 0))]);
            if attribute {
                if word & 0x40 != 0 {
                    props.insert(
                        "Format".into(),
                        args(attrib_format(word), attrib_offset(word)),
                    );
                    props.insert("StreamIndex".into(), args(word & 31, 0));
                }
            } else {
                let divisor = u32::from_le_bytes(element[4..].try_into().unwrap());
                // BindVertexStreamState emits the low twelve stride bits;
                // the in-memory stride and its getter retain the whole word.
                props.insert("Stride".into(), args(word & 0xfff, 0));
                props.insert("Divisor".into(), args(divisor, 0));
            }
            props
        })
        .collect::<Vec<_>>()
        .into()
}

fn snapshot_states(bags: &Bags, core: &Guest, command: &mut Command) -> Result<(), Trap> {
    let Some(kind) = command
        .name
        .strip_prefix("nvnCommandBufferBind")
        .filter(|kind| kind.ends_with("State"))
    else {
        return Ok(());
    };
    if matches!(kind, "VertexAttribState" | "VertexStreamState") {
        return snapshot_vertex_states(core, command, kind == "VertexAttribState");
    }
    let base = command.x[1];
    if base == 0 {
        return Ok(());
    }
    let packed = match kind {
        "BlendState" => Some(PackedState::Blend),
        "ColorState" => Some(PackedState::Color),
        "ChannelMaskState" => Some(PackedState::ChannelMask),
        "PolygonState" => Some(PackedState::Polygon),
        "DepthStencilState" => Some(PackedState::DepthStencil),
        _ => None,
    };
    if let Some(kind) = packed {
        let bits = match kind {
            PackedState::DepthStencil | PackedState::Blend => core.memory.read_u64(base)?,
            _ => u64::from(core.memory.read_u32(base)?),
        };
        command.states = packed_state_snapshot(bits, kind);
        return Ok(());
    }
    if kind == "MultisampleState" {
        command.states = multisample::snapshot(core, base)?;
        return Ok(());
    }
    command.states = bags
        .kind_from(base, kind, 1)
        .into_iter()
        .map(|(address, bag)| {
            let mut props = bag.props;
            // Element offset from the array start, as evidence of the layout.
            props.insert(
                "@Offset".into(),
                Args {
                    x: [address - base, 0, 0, 0],
                    v: [0; 2],
                },
            );
            props
        })
        .collect::<Vec<_>>()
        .into();
    Ok(())
}

/// Record NVN call `name` (`nvnCommandBuffer` + `rest`) on a recording
/// command buffer, with any data NVN reads through pointers captured now.
/// ECHORA_CALL_WATCH=START-END (hex GPU addresses, debugging), from
/// present ECHORA_CALL_WATCH_FROM to ECHORA_CALL_WATCH_TO: the range as the
/// CPU sees it, compared at every NVN call; each change is logged with the
/// call that saw it and its return address, so the CPU code that wrote it
/// ran just before that call site.
struct CallWatch {
    range: std::ops::Range<u64>,
    active: bool,
    last: Option<Vec<u8>>,
}

static CALL_WATCH: std::sync::Mutex<Option<CallWatch>> = std::sync::Mutex::new(None);
/// The watch is mapped and inside its present window (set once per
/// present; a call takes no lock otherwise).
static CALL_WATCH_ACTIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Nvn {
    /// At each present: map ECHORA_CALL_WATCH's GPU range to guest memory
    /// once and follow its present window (`call_watch` compares).
    /// Count the time since `since` under `name` in the GPU statistics
    /// and restart it (a present's phases).
    fn present_lap(&mut self, name: &'static str, since: &mut std::time::Instant) {
        let now = std::time::Instant::now();
        if let Some(backend) = self.gpu.as_mut() {
            backend.stat(name, (now - *since).as_micros() as u64);
        }
        *since = now;
    }

    fn arm_call_watch(&self) {
        // ECHORA_CALL_WATCH_GUEST=<start>-<end>: the range in guest
        // memory (a CPU-side object) instead of GPU addresses.
        let guest_range = debug_var("ECHORA_CALL_WATCH_GUEST").ok();
        let Some(range) = guest_range
            .clone()
            .or_else(|| debug_var("ECHORA_CALL_WATCH").ok())
        else {
            return;
        };
        let present = |name: &'static str, default: u64| {
            debug_var(name)
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or(default)
        };
        let window =
            present("ECHORA_CALL_WATCH_FROM", 0)..=present("ECHORA_CALL_WATCH_TO", u64::MAX);
        let active = window.contains(&self.presented_frames);
        let mut watch = CALL_WATCH
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(watch) = watch.as_mut() {
            watch.active = active;
            CALL_WATCH_ACTIVE.store(active, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        let Some((start, end)) = range.split_once('-').and_then(|(start, end)| {
            let parse = |text: &str| u64::from_str_radix(text.trim_start_matches("0x"), 16).ok();
            Some((parse(start)?, parse(end)?))
        }) else {
            return;
        };
        let guest = if guest_range.is_some() {
            start
        } else {
            let Ok(guest) = self.gpu_to_guest(start, end - start) else {
                return;
            };
            eprintln!("call watch: GPU {start:#x}..{end:#x} is guest {guest:#x}");
            guest
        };
        CALL_WATCH_ACTIVE.store(active, std::sync::atomic::Ordering::Relaxed);
        *watch = Some(CallWatch {
            range: guest..guest + (end - start),
            active,
            last: None,
        });
    }
}

fn stencil_property_keys(property: &str) -> Option<[&'static str; 2]> {
    match property {
        "StencilFunc" => Some(["StencilFunc/1", "StencilFunc/2"]),
        "StencilOp" => Some(["StencilOp/1", "StencilOp/2"]),
        _ => None,
    }
}

fn stencil_face_property<'a>(
    props: &'a BTreeMap<String, Args>,
    property: &str,
    face: usize,
) -> Option<&'a Args> {
    let key = stencil_property_keys(property)?[face];
    props.get(key).or_else(|| {
        // Earlier recorded state snapshots used a single masked setting.
        props
            .get(property)
            .filter(|args| args.x[0] & (1 << face) != 0)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackedState {
    Blend,
    Color,
    ChannelMask,
    Polygon,
    DepthStencil,
}

// PolygonState's four byte word, as read by its getters and BindPolygonState.
const POLYGON_FIELDS: [(&str, u32, u32); 4] = [
    ("CullFace", 0, 3),
    ("FrontFace", 2, 1),
    ("PolygonMode", 3, 3),
    ("PolygonOffsetEnables", 15, 15),
];

/// Share immutable guest state across binds on this recording thread.
fn packed_state_snapshot(bits: u64, kind: PackedState) -> StateSnapshots {
    thread_local! {
        static SNAPSHOTS: std::cell::RefCell<[Option<(u64, StateSnapshots)>; 80]> =
            const { std::cell::RefCell::new([const { None }; 80]) };
    }
    SNAPSHOTS.with_borrow_mut(|entries| {
        let word = bits as u32;
        let upper = (bits >> 32) as u32;
        let index = ((word ^ upper).wrapping_mul(0x9e37_79b9) >> 28) as usize;
        let slot = &mut entries[16 * kind as usize + index];
        if let Some((known, snapshot)) = slot
            && *known == bits
        {
            return snapshot.clone();
        }
        let snapshot = StateSnapshots(Some(std::sync::Arc::new(SnapshotData::Packed {
            kind,
            bits,
            properties: Default::default(),
        })));
        *slot = Some((bits, snapshot.clone()));
        snapshot
    })
}

/// Expand a packed snapshot using the property names in archived commands.
fn packed_properties(bits: u64, kind: PackedState) -> BTreeMap<String, Args> {
    let word = bits as u32;
    let upper = (bits >> 32) as u32;
    let mut properties = BTreeMap::from([("@Offset".into(), Args::default())]);
    match kind {
        PackedState::Blend => {
            for (property, shift, mask) in BLEND_FIELDS {
                properties.insert(
                    property.into(),
                    Args {
                        x: [u64::from((word >> shift) & mask), 0, 0, 0],
                        ..Args::default()
                    },
                );
            }
            properties.insert(
                "BlendFunc".into(),
                Args {
                    x: upper.to_le_bytes().map(|factor| u64::from(factor & 127)),
                    ..Args::default()
                },
            );
            properties.insert(
                "BlendEquation".into(),
                Args {
                    x: [
                        u64::from((word >> 24) & 7),
                        u64::from((word >> 28) & 7),
                        0,
                        0,
                    ],
                    ..Args::default()
                },
            );
        }
        PackedState::ChannelMask => {
            for index in 0..8 {
                let mask = u64::from(word >> (index * 4));
                // The fifth argument (alpha) is in V1 in archived binds.
                properties.insert(
                    format!("ChannelMask/{index}"),
                    Args {
                        x: [index, mask & 1, (mask >> 1) & 1, (mask >> 2) & 1],
                        v: [0, (mask >> 3) & 1],
                    },
                );
            }
        }
        PackedState::Color => {
            for (name, value) in [
                ("LogicOp", (word >> 16) & 255),
                ("AlphaTest", (word >> 24) & 15),
            ] {
                properties.insert(
                    name.into(),
                    Args {
                        x: [u64::from(value), 0, 0, 0],
                        ..Args::default()
                    },
                );
            }
            for target in 0..8 {
                if word & (1 << (8 + target)) != 0 {
                    properties.insert(
                        format!("BlendEnable/{target}"),
                        Args {
                            x: [target, 1, 0, 0],
                            ..Args::default()
                        },
                    );
                }
            }
        }
        PackedState::DepthStencil => {
            for (name, shift, mask) in DEPTH_FIELDS {
                properties.insert(
                    name.into(),
                    Args {
                        x: [u64::from((word >> shift) & mask), 0, 0, 0],
                        ..Args::default()
                    },
                );
            }
            for (face, shift) in [(1, 0), (2, 16)] {
                let side = u64::from(upper >> shift);
                properties.insert(
                    format!("StencilFunc/{face}"),
                    Args {
                        x: [face, side & 15, 0, 0],
                        ..Args::default()
                    },
                );
                properties.insert(
                    format!("StencilOp/{face}"),
                    Args {
                        x: [face, (side >> 4) & 15, (side >> 12) & 15, (side >> 8) & 15],
                        ..Args::default()
                    },
                );
            }
        }
        PackedState::Polygon => {
            for (property, shift, mask) in POLYGON_FIELDS {
                let value = (word >> shift) & mask;
                properties.insert(
                    property.into(),
                    Args {
                        x: [u64::from(value), 0, 0, 0],
                        ..Args::default()
                    },
                );
            }
        }
    }
    properties
}

const BLEND_FIELDS: [(&str, u32, u32); 5] = [
    ("BlendTarget", 0, 7),
    ("AdvancedMode", 8, 63),
    ("AdvancedOverlap", 16, 3),
    ("AdvancedPremultipliedSrc", 18, 1),
    ("AdvancedNormalizedDst", 19, 1),
];

fn blend_state_call(core: &mut Guest, rest: &str) -> Result<bool, Trap> {
    let [state, a, b, c, d, ..] = core.cpu.regs;
    let factors = state.wrapping_add(4);
    match rest {
        "SetDefaults" => core.memory.write_u64(state, 0x0102_0102_110c_0000)?,
        "SetBlendFunc" => {
            // The SDK retains the seven-bit fields' spare bits and ORs in
            // any spare bits set by the original W-register arguments.
            let word = (core.memory.read_u32(factors)? & 0x8080_8080)
                | (a as u32 & 0x8080_80ff)
                | ((b as u32) << 8 & 0x8080_ff00)
                | ((c as u32) << 16 & 0x80ff_ffff)
                | ((d as u32) << 24);
            core.memory.write_u32(factors, word)?;
        }
        "SetBlendEquation" => {
            let word = (core.memory.read_u32(state)? & 0x88ff_ffff)
                | ((a as u32) << 24 & 0x8fff_ffff)
                | ((b as u32) << 28);
            core.memory.write_u32(state, word)?;
        }
        "GetBlendFunc" => {
            // Each output may alias the state. Preserve native load order
            // and widths, including the shorter loads for the alpha factors.
            let src = core.memory.read_u32(factors)? & 127;
            core.memory.write_u32(a, src)?;
            let dst = (core.memory.read_u32(factors)? >> 8) & 127;
            core.memory.write_u32(b, dst)?;
            let mut src_alpha = [0; 2];
            core.memory.read(state.wrapping_add(6), &mut src_alpha)?;
            core.memory.write_u32(c, u32::from(src_alpha[0] & 127))?;
            let mut dst_alpha = [0];
            core.memory.read(state.wrapping_add(7), &mut dst_alpha)?;
            core.memory.write_u32(d, u32::from(dst_alpha[0] & 127))?;
        }
        "GetBlendEquation" => {
            let mut byte = [0];
            core.memory.read(state.wrapping_add(3), &mut byte)?;
            core.memory.write_u32(a, u32::from(byte[0] & 7))?;
            let alpha = (core.memory.read_u32(state)? >> 28) & 7;
            core.memory.write_u32(b, alpha)?;
        }
        _ => {
            let Some(name) = rest
                .strip_prefix("Set")
                .or_else(|| rest.strip_prefix("Get"))
            else {
                return Ok(false);
            };
            let Some((_, shift, mask)) = BLEND_FIELDS.into_iter().find(|field| field.0 == name)
            else {
                return Ok(false);
            };
            if rest.starts_with("Set") {
                let field = if mask == 1 {
                    u32::from(a as u8 != 0)
                } else {
                    a as u32
                };
                let word = (core.memory.read_u32(state)? & !(mask << shift)) | (field << shift);
                core.memory.write_u32(state, word)?;
            } else if name == "AdvancedOverlap" {
                let mut half = [0; 2];
                core.memory.read(state.wrapping_add(2), &mut half)?;
                core.cpu.regs[0] = u64::from(half[0] & 3);
            } else {
                core.cpu.regs[0] = u64::from((core.memory.read_u32(state)? >> shift) & mask);
            }
        }
    }
    Ok(true)
}

const DEPTH_FIELDS: [(&str, u32, u32); 4] = [
    ("DepthTestEnable", 0, 1),
    ("DepthWriteEnable", 1, 1),
    ("StencilTestEnable", 2, 1),
    ("DepthFunc", 4, 15),
];

fn depth_stencil_state_call(core: &mut Guest, rest: &str) -> Result<bool, Trap> {
    let [state, face_or_value, a, b, c, ..] = core.cpu.regs;
    let stencil = state.wrapping_add(4);
    let value = face_or_value as u32;
    let shift = if value == 2 { 16 } else { 0 };
    match rest {
        "SetDefaults" => core.memory.write_u64(state, 0x1118_1118_0000_0022)?,
        "GetStencilFunc" => {
            core.cpu.regs[0] = u64::from((core.memory.read_u32(stencil)? >> shift) & 15)
        }
        "GetStencilOp" => {
            // The guest loads the word again between outputs, which may alias it.
            for (out, field) in [(a, 4), (b, 12), (c, 8)] {
                let op = (core.memory.read_u32(stencil)? >> (shift + field)) & 15;
                core.memory.write_u32(out, op)?;
            }
        }
        "SetStencilFunc" | "SetStencilOp" => {
            for (face, shift) in [(1, 0), (2, 16)] {
                if value & face == 0 {
                    continue;
                }
                let word = core.memory.read_u32(stencil)?;
                let (mask, fields) = if rest == "SetStencilFunc" {
                    (15, a as u32)
                } else {
                    // Mirror the guest's field writes including bits above the
                    // valid enum range. Both faces retain their compare field.
                    let fail = if face == 1 {
                        ((a as u32) << 4) & 0xffff_00ff
                    } else {
                        ((a as u32) & 15) << 4
                    };
                    (0xfff0, fail | ((b as u32) << 12) | ((c as u32) << 8))
                };
                core.memory
                    .write_u32(stencil, (word & !(mask << shift)) | (fields << shift))?;
            }
        }
        _ => {
            let Some((set, property)) = rest
                .strip_prefix("Set")
                .map(|s| (true, s))
                .or_else(|| rest.strip_prefix("Get").map(|s| (false, s)))
            else {
                return Ok(false);
            };
            let Some((_, shift, mask)) = DEPTH_FIELDS.into_iter().find(|field| field.0 == property)
            else {
                return Ok(false);
            };
            if set {
                let word = core.memory.read_u32(state)?;
                let field = if mask == 1 {
                    u32::from(value as u8 != 0)
                } else {
                    value
                };
                core.memory
                    .write_u32(state, (word & !(mask << shift)) | (field << shift))?;
            } else {
                let word = if mask == 1 {
                    let mut byte = [0];
                    core.memory.read(state, &mut byte)?;
                    u32::from(byte[0])
                } else {
                    core.memory.read_u32(state)?
                };
                core.cpu.regs[0] = u64::from((word >> shift) & mask);
            }
        }
    }
    Ok(true)
}

fn polygon_state_call(core: &mut Guest, rest: &str) -> Result<bool, Trap> {
    let [state, value, ..] = core.cpu.regs;
    if rest == "SetDefaults" {
        core.memory.write_u32(state, 0x14)?;
        return Ok(true);
    }
    let Some(property) = rest
        .strip_prefix("Set")
        .or_else(|| rest.strip_prefix("Get"))
    else {
        return Ok(false);
    };
    let Some((_, shift, mask)) = POLYGON_FIELDS.into_iter().find(|field| field.0 == property)
    else {
        return Ok(false);
    };
    let word = core.memory.read_u32(state)?;
    if rest.starts_with("Set") {
        // The SDK clears just the old field and ORs the shifted W1 as given.
        core.memory
            .write_u32(state, (word & !(mask << shift)) | ((value as u32) << shift))?;
    } else {
        core.cpu.regs[0] = u64::from((word >> shift) & mask);
    }
    Ok(true)
}

fn channel_mask_call(core: &mut Guest, rest: &str) -> Result<bool, Trap> {
    let [state, target, r, g, b, a, ..] = core.cpu.regs;
    // The SDK uses 32-bit variable shifts by W1 * 4.
    let shift = (target as u32 & 7) * 4;
    match rest {
        "SetDefaults" => core.memory.write_u32(state, u32::MAX)?,
        "SetChannelMask" => {
            let mask = [r, g, b, a]
                .into_iter()
                .enumerate()
                .fold(0, |mask, (i, value)| {
                    mask | (u32::from(value as u8 != 0) << i)
                });
            let word = core.memory.read_u32(state)?;
            core.memory
                .write_u32(state, (word & !(15 << shift)) | (mask << shift))?;
        }
        "GetChannelMask" => {
            let mask = core.memory.read_u32(state)? >> shift;
            // Read once before the four one-byte outputs, which may alias.
            for (i, pointer) in [r, g, b, a].into_iter().enumerate() {
                core.memory.write(pointer, &[((mask >> i) & 1) as u8])?;
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn color_state_call(core: &mut Guest, rest: &str) -> Result<bool, Trap> {
    let [state, value, enable, ..] = core.cpu.regs;
    let value = value as u32;
    let read_byte = |offset| -> Result<u32, Trap> {
        let mut byte = [0];
        core.memory.read(state.wrapping_add(offset), &mut byte)?;
        Ok(u32::from(byte[0]))
    };
    match rest {
        // COPY logic operation, ALWAYS alpha test, blending disabled.
        "SetDefaults" => core.memory.write_u32(state, 0x0803_0000)?,
        "GetBlendEnable" => core.cpu.regs[0] = u64::from(read_byte(1)?.wrapping_shr(value) & 1),
        "GetLogicOp" => core.cpu.regs[0] = u64::from(read_byte(2)?),
        "GetAlphaTest" => core.cpu.regs[0] = u64::from(read_byte(3)? & 15),
        "SetBlendEnable" => {
            let word = core.memory.read_u32(state)?;
            let bit = 1u32.wrapping_shl(value);
            let previous = (word >> 8) & 255;
            let enabled = if enable as u8 != 0 { bit } else { 0 };
            let blend = (previous & !bit) | enabled;
            core.memory
                .write_u32(state, (word & !0xff00) | (blend << 8))?;
        }
        // The native stores shift their whole W1 argument, preserving the
        // effects of high input bits on adjacent bits of the guest word.
        "SetLogicOp" => {
            let word = core.memory.read_u32(state)?;
            core.memory
                .write_u32(state, (word & 0xff00_ffff) | (value << 16))?;
        }
        "SetAlphaTest" => {
            let word = core.memory.read_u32(state)?;
            core.memory
                .write_u32(state, (word & 0xf0ff_ffff) | (value << 24))?;
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn attrib_format(word: u32) -> u32 {
    (word >> 21) & 0x3ff
}

fn attrib_offset(word: u32) -> u32 {
    (word >> 7) & 0x3fff
}

/// SDK vertex setters operate on W-registers. Preserve their exact masks
/// and writes, including bits outside a setter's normal input range.
fn vertex_state_call(core: &mut Guest, kind: &str, rest: &str) -> Result<bool, Trap> {
    let [state, x1, x2, ..] = core.cpu.regs;
    match (kind, rest) {
        ("VertexAttribState", "SetDefaults") => core.memory.write_u32(state, 0)?,
        ("VertexAttribState", "SetFormat") => {
            let old = core.memory.read_u32(state)?;
            let word = (old & 0x8000_003f) | ((x1 as u32) << 21) | ((x2 as u32) << 7) | 0x40;
            core.memory.write_u32(state, word)?;
        }
        ("VertexAttribState", "SetStreamIndex") => {
            let old = core.memory.read_u32(state)?;
            core.memory.write_u32(state, (old & !31) | x1 as u32)?;
        }
        ("VertexAttribState", "GetStreamIndex") => {
            core.cpu.regs[0] = u64::from(core.memory.read_u32(state)? & 31)
        }
        ("VertexAttribState", "GetFormat") => {
            let format = attrib_format(core.memory.read_u32(state)?);
            core.memory.write_u32(x1, format)?;
            // The native getter reads the word again after the first store.
            let offset = attrib_offset(core.memory.read_u32(state)?);
            core.memory.write_u64(x2, u64::from(offset))?;
        }
        ("VertexStreamState", "SetDefaults") => core.memory.write_u64(state, 0)?,
        ("VertexStreamState", "SetStride") => core.memory.write_u32(state, x1 as u32)?,
        ("VertexStreamState", "SetDivisor") => {
            core.memory.write_u32(state.wrapping_add(4), x1 as u32)?
        }
        ("VertexStreamState", "GetStride") => {
            core.cpu.regs[0] = u64::from(core.memory.read_u32(state)?)
        }
        ("VertexStreamState", "GetDivisor") => {
            core.cpu.regs[0] = u64::from(core.memory.read_u32(state.wrapping_add(4))?)
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Read or update guest fixed-function structures and host-side builder or view
/// properties. Recording workers can make these calls without the NVN state.
fn bag_call(
    bags: &Bags,
    core: &mut Guest,
    name: &str,
    kind: &str,
    rest: &str,
    this: u64,
    args: Args,
) -> Result<bool, Trap> {
    let native = match kind {
        "BlendState" => Some(blend_state_call(core, rest)?),
        "MultisampleState" => Some(multisample::call(core, rest)?),
        "VertexAttribState" | "VertexStreamState" => Some(vertex_state_call(core, kind, rest)?),
        "ChannelMaskState" => Some(channel_mask_call(core, rest)?),
        "ColorState" => Some(color_state_call(core, rest)?),
        "DepthStencilState" => Some(depth_stencil_state_call(core, rest)?),
        "PolygonState" => Some(polygon_state_call(core, rest)?),
        _ => None,
    };
    if let Some(handled) = native {
        if handled && rest.starts_with("Set") {
            // This address may previously have held a different kind of builder.
            write_shared(bags.at(this)).remove(&this);
        }
        return Ok(handled);
    }
    let invalid = |message: String| Trap::InvalidState {
        message: format!("{name}: {message}"),
    };
    let pc = core.cpu.pc;
    let stop = move |message: String| Trap::UnsupportedService {
        pc,
        service: "nvn".into(),
        command_id: None,
        message: format!("{name}: {message}"),
    };
    // The SDK's float, signed and unsigned border setters overwrite
    // the same four words. Snapshot them before the guest reuses X1.
    if kind == "SamplerBuilder"
        && matches!(
            rest,
            "SetBorderColor" | "SetBorderColori" | "SetBorderColorui"
        )
    {
        let mut words = [0u64; 4];
        for (index, word) in words.iter_mut().enumerate() {
            *word = u64::from(core.memory.read_u32(args.x[0] + index as u64 * 4)?);
        }
        let mut bags = write_shared(bags.at(this));
        let bag = bags.entry(this).or_insert_with(|| Bag {
            kind: kind.into(),
            ..Bag::default()
        });
        if bag.kind != kind {
            return Err(invalid(format!("no SamplerBuilder at {this:#x}")));
        }
        bag.props.insert(
            "BorderColor".into(),
            Args {
                x: words,
                v: [0; 2],
            },
        );
        return Ok(true);
    }
    let bag_like = kind.ends_with("Builder") || kind == "TextureView" || kind.ends_with("State");
    if bag_like && rest == "SetDefaults" {
        // Builders keep their device across SetDefaults: the application
        // sets the device first for some kinds (QueueBuilder).
        let mut shard = write_shared(bags.at(this));
        let device = shard
            .get(&this)
            .and_then(|bag| bag.props.get("Device").copied());
        let mut bag = Bag {
            kind: kind.into(),
            ..Bag::default()
        };
        if let Some(device) = device {
            bag.props.insert("Device".into(), device);
        }
        shard.insert(this, bag);
        return Ok(true);
    }
    if bag_like {
        if let Some(property) = rest.strip_prefix("Set") {
            // Structures live in application memory (often the stack):
            // a setter of another kind at the same address means the old
            // structure's lifetime ended, so a new one starts there.
            let mut bags = write_shared(bags.at(this));
            let bag = bags
                .entry(this)
                .and_modify(|bag| {
                    if bag.kind != kind {
                        *bag = Bag {
                            kind: kind.into(),
                            ..Bag::default()
                        };
                    }
                })
                .or_insert_with(|| Bag {
                    kind: kind.into(),
                    ..Bag::default()
                });
            // SetSize1D/2D/3D(builder, width[, height[, depth]]) are the
            // combined forms of SetWidth/SetHeight/SetDepth.
            if let Some(dimensions) = property
                .strip_prefix("Size")
                .and_then(|rest| rest.strip_suffix('D'))
                .and_then(|count| count.parse::<usize>().ok())
                .filter(|count| (1..=3).contains(count))
            {
                for (index, key) in ["Width", "Height", "Depth"].iter().enumerate() {
                    let value = if index < dimensions { args.x[index] } else { 1 };
                    bag.props.insert(
                        (*key).into(),
                        Args {
                            x: [value, 0, 0, 0],
                            v: [0; 2],
                        },
                    );
                }
                return Ok(true);
            }
            let mut args = args;
            // SetPackagedTextureLayout(builder, const
            // NVNpackagedTextureLayout*): its eight bytes now, in X1
            // (the structure may not outlive the call).
            if kind == "TextureBuilder" && property == "PackagedTextureLayout" {
                args.x[1] = if args.x[0] != 0 {
                    core.memory.read_u64(args.x[0])?
                } else {
                    0
                };
            }
            if let Some(value) = bag.props.get_mut(property) {
                *value = args;
            } else {
                bag.props.insert(property.into(), args);
            }
            return Ok(true);
        }
        if let Some(property) = rest.strip_prefix("Get") {
            let locked = read_shared(bags.at(this));
            let bag = locked
                .get(&this)
                .filter(|bag| bag.kind == kind)
                .ok_or_else(|| invalid(format!("no {kind} at {this:#x}")))?;
            let Some(value) = bag.props.get(property) else {
                return Err(stop(format!("{property} was never set")));
            };
            core.cpu.regs[0] = value.x[0];
            core.cpu.vectors[0] = u128::from(value.v[0]);
            return Ok(true);
        }
    }
    Ok(false)
}

fn call_watch(name: &str, core: &Guest) {
    if !CALL_WATCH_ACTIVE.load(std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let mut watch = CALL_WATCH
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(watch) = watch.as_mut().filter(|watch| watch.active) else {
        return;
    };
    let mut bytes = vec![0u8; (watch.range.end - watch.range.start) as usize];
    if core.memory.read(watch.range.start, &mut bytes).is_err() {
        return;
    }
    if let Some(last) = &watch.last
        && *last != bytes
    {
        let changed: Vec<usize> = (0..bytes.len() / 4)
            .filter(|word| bytes[word * 4..word * 4 + 4] != last[word * 4..word * 4 + 4])
            .collect();
        let word = |data: &[u8], index: usize| {
            u32::from_le_bytes([
                data[index * 4],
                data[index * 4 + 1],
                data[index * 4 + 2],
                data[index * 4 + 3],
            ])
        };
        let first = changed[0];
        eprintln!(
            "call watch: {} words changed before {name} (lr {:#x}, pc {:#x}), first at +{:#x}: {:08x} -> {:08x}, then {:08x?}",
            changed.len(),
            core.cpu.regs[30],
            core.cpu.pc,
            first * 4,
            word(last, first),
            word(&bytes, first),
            (first..(first + 8).min(bytes.len() / 4))
                .map(|index| word(&bytes, index))
                .collect::<Vec<_>>()
        );
    }
    watch.last = Some(bytes);
}

impl Command {
    fn registers(name: &'static str, cpu: &Cpu) -> Self {
        Self {
            name,
            x: std::array::from_fn(|index| cpu.regs[index]),
            v: std::array::from_fn(|index| cpu.vectors[index] as u64),
            captured: Vec::new(),
            states: Default::default(),
        }
    }
}

impl Recording {
    fn push(&mut self, command: Command) {
        self.commands.push(command);
        self.command_memory += COMMAND_MEMORY_PER_COMMAND;
    }
}

fn record_command(
    name: &'static str,
    rest: &str,
    core: &mut Guest,
    bags: &Bags,
    recording: &mut Recording,
    mut notes: Option<&mut Vec<String>>,
) -> Result<(), Trap> {
    call_watch(name, core);
    let invalid = |message: String| Trap::InvalidState {
        message: format!("{name}: {message}"),
    };
    let x = core.cpu.regs;
    let mut command = Command::registers(name, core.cpu);
    capture(&mut command, core)?;
    // ECHORA_RECORD_LOG=<text>[,...] (debugging): each recorded command
    // whose name contains one of them, as the application records it: the
    // command buffer, the arguments and the guest's return address (the
    // code that issued it).
    if let Ok(wanted) = debug_var("ECHORA_RECORD_LOG")
        && wanted.split(',').any(|part| rest.contains(part))
    {
        // The command buffer object's first words: NVN keeps the command
        // memory's write pointer and end there, where the application can
        // write GPU methods itself.
        let head: Vec<u64> = (0..4)
            .map(|index| core.memory.read_u64(x[0] + 8 * index).unwrap_or(u64::MAX))
            .collect();
        eprintln!(
            "record {:#x} {rest} x {:x?} from {:#x} head {head:x?}",
            x[0],
            &x[1..8],
            x[30]
        );
    }
    // CallCommands / CopyCommands(cmd, int count, const
    // NVNcommandHandle* handles): the handles are read now.
    if matches!(rest, "CallCommands" | "CopyCommands") {
        let count = x[1] as u32;
        if count > 4096 {
            return Err(invalid(format!("{count} called command handles")));
        }
        for index in 0..u64::from(count) {
            command
                .captured
                .push(core.memory.read_u64(x[2] + index * 8)?);
        }
    }
    snapshot_states(bags, core, &mut command)?;
    let copy_view = match command.name {
        "nvnCommandBufferCopyBufferToTexture" => Some(command.x[3]),
        "nvnCommandBufferCopyTextureToBuffer" => Some(command.x[2]),
        _ => None,
    };
    if let Some(view_address) = copy_view {
        if view_address != 0 {
            let view_bags = read_shared(bags.at(view_address));
            let view = &bag_in(&view_bags, view_address, "TextureView")
                .map_err(invalid)?
                .props;
            for (index, key) in ["Levels", "Layers"].iter().enumerate() {
                command.captured[7 + index] = view.get(*key).map_or(0, |value| value.x[0]);
            }
        }
        if recording.copy_strides != [0, 0] {
            command.captured.extend(recording.copy_strides);
        }
    }
    if command.name == "nvnCommandBufferClearTexture" {
        let view = if command.x[2] == 0 {
            [0, 0, 0]
        } else {
            let view_bags = read_shared(bags.at(command.x[2]));
            let view = &bag_in(&view_bags, command.x[2], "TextureView")
                .map_err(invalid)?
                .props;
            ["Levels", "Layers", "Format"].map(|key| view.get(key).map_or(0, |value| value.x[0]))
        };
        command.captured.extend(view);
    }
    if command.name == "nvnCommandBufferCopyTextureToTexture" {
        // After both regions: each view's level and layer base
        // (0 without a view), read now as NVN does.
        for view in [command.x[2], command.x[5]] {
            let bases = if view == 0 {
                [0, 0]
            } else {
                let view_bags = read_shared(bags.at(view));
                let view = &bag_in(&view_bags, view, "TextureView")
                    .map_err(invalid)?
                    .props;
                ["Levels", "Layers"].map(|key| view.get(key).map_or(0, |value| value.x[0]))
            };
            command.captured.extend(bases);
        }
    }
    if command.name == "nvnCommandBufferSetRenderTargets" {
        // Views are resolved now (NVN reads them at record time)
        // to the mip level (low 32 bits) and base layer (high
        // 32 bits) they select (0 without a view). The depth
        // view (X5) is appended after the color views, then each color
        // view's format (0 without one).
        let count = command.x[1] as usize;
        let mut views: Vec<u64> = command.captured[count..].to_vec();
        views.push(command.x[5]);
        let mut formats = vec![0; count];
        for (index, view) in views.iter_mut().enumerate() {
            if *view != 0 {
                let view_bags = read_shared(bags.at(*view));
                let bag = &bag_in(&view_bags, *view, "TextureView")
                    .map_err(invalid)?
                    .props;
                if let (Some(format), Some(slot)) = (bag.get("Format"), formats.get_mut(index)) {
                    *slot = format.x[0];
                }
                if let (Some(format), Some(notes)) = (bag.get("Format"), notes.as_mut()) {
                    let texture = command.captured[..count]
                        .get(index)
                        .copied()
                        .unwrap_or(command.x[4]);
                    notes.push(format!(
                        "flow target view format {} on {texture:x}",
                        format.x[0]
                    ));
                }
                let level = bag.get("Levels").map_or(0, |value| value.x[0]);
                let layer = bag.get("Layers").map_or(0, |value| value.x[0]);
                *view = level & 0xffff_ffff | layer << 32;
            }
        }
        command.captured.truncate(count);
        command.captured.extend(views);
        command.captured.extend(formats);
    }
    recording.push(command);
    Ok(())
}

fn plain_list(list: &[Command]) -> bool {
    matches!(list, [command] if command.captured.capacity() == 0 && command.states.0.is_none())
}

/// Drop a command list on a thread of its own: freeing hundreds of
/// commands and their snapshots held the NVN lock in EndRecording.
fn release_list(list: std::sync::Arc<Vec<Command>>) {
    // A single plain command has no nested allocations or snapshots to
    // release. Avoid sending these tiny lists to the cleanup thread.
    if plain_list(&list) {
        return;
    }
    static RELEASE: std::sync::OnceLock<
        std::sync::Mutex<std::sync::mpsc::Sender<std::sync::Arc<Vec<Command>>>>,
    > = std::sync::OnceLock::new();
    let sender = RELEASE.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::channel::<std::sync::Arc<Vec<Command>>>();
        let spawned = std::thread::Builder::new()
            .name("nvn-release".into())
            .spawn(move || receiver.into_iter().for_each(drop));
        if spawned.is_err() {
            eprintln!("nvn: no list release thread; lists are freed in place");
        }
        std::sync::Mutex::new(sender)
    });
    // Without the thread the send fails and the list drops here.
    let _ = sender
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .send(list);
}

const MAX_ARRAY_BINDINGS: usize = 32;

/// The singular command a plural bind stands for, and the words of each
/// array entry (a handle, or a buffer range's address and size).
fn plural_bind(rest: &str) -> Option<(&'static str, usize)> {
    // strip_suffix, not trim_end_matches: this runs for every replayed
    // command, and a &str pattern search sets up a searcher per call.
    match rest.strip_suffix("Deferred").unwrap_or(rest) {
        "BindTextures" => Some(("BindTexture", 1)),
        "BindImages" => Some(("BindImage", 1)),
        "BindUniformBuffers" => Some(("BindUniformBuffer", 2)),
        "BindStorageBuffers" => Some(("BindStorageBuffer", 2)),
        _ => None,
    }
}

/// Data NVN reads through pointer arguments when a command is recorded.
fn capture(command: &mut Command, core: &Guest) -> Result<(), Trap> {
    let read_u64s = |address: u64, count: usize| -> Result<Vec<u64>, Trap> {
        let mut values = vec![0; count];
        if address != 0 {
            core.memory.read_words(address, &mut values)?;
        }
        Ok(values)
    };
    // Plural binds read their array at record time (Deferred ones when the
    // work runs).
    let rest = without_prefix(&command.name, "nvnCommandBuffer");
    if let Some((_, words)) = plural_bind(rest).filter(|_| !rest.ends_with("Deferred")) {
        let count = (command.x[3] as usize).min(MAX_ARRAY_BINDINGS);
        command.captured = read_u64s(command.x[4], count * words)?;
        return Ok(());
    }
    match command.name {
        "nvnCommandBufferSetRenderTargets" => {
            let count = command.x[1] as usize;
            if count > MAX_COLOR_TARGETS {
                return Err(Trap::InvalidState {
                    message: format!("{count} render targets"),
                });
            }
            command.captured = read_u64s(command.x[2], count)?;
            command.captured.extend(read_u64s(command.x[3], count)?);
        }
        "nvnCommandBufferCopyBufferToTexture" | "nvnCommandBufferCopyTextureToBuffer" => {
            let view_index = if command.name == "nvnCommandBufferCopyBufferToTexture" {
                3
            } else {
                2
            };
            command.captured = read_region(core, command.x[view_index + 1])?
                .iter()
                .map(|value| u64::from(*value))
                .collect();
            // View presence, then its level and layer bases (filled in by
            // Nvn::call, which holds the view's property bag).
            command
                .captured
                .extend([u64::from(command.x[view_index] != 0), 0, 0]);
        }
        // CopyTextureToTexture(cmd, src texture, src view, src region,
        // dst texture, dst view, dst region, flags) (inferred from the
        // other copies): both regions, read at record time.
        "nvnCommandBufferCopyTextureToTexture" => {
            command.captured = read_region(core, command.x[3])?
                .iter()
                .chain(read_region(core, command.x[6])?.iter())
                .map(|value| u64::from(*value))
                .collect();
        }
        "nvnCommandBufferSetDepthRanges" => {
            // The first entry's near and far (floats).
            if command.x[2] != 0 && command.x[3] != 0 {
                command.captured = (0..2)
                    .map(|word| core.memory.read_u32(command.x[3] + word * 4).map(u64::from))
                    .collect::<Result<_, _>>()?;
            }
        }
        "nvnCommandBufferSetViewports" | "nvnCommandBufferSetScissors" => {
            // The first entry's four 32-bit words (floats or ints).
            if command.x[2] != 0 && command.x[3] != 0 {
                command.captured = (0..4)
                    .map(|word| core.memory.read_u32(command.x[3] + word * 4).map(u64::from))
                    .collect::<Result<_, _>>()?;
            }
        }
        // UpdateUniformBuffer(cmd, buffer address, buffer size, offset,
        // size, const void* data): the data, in u64 words (the last one
        // zero-padded).
        "nvnCommandBufferUpdateUniformBuffer" => {
            let size = command.x[4];
            if size > 0x1_0000
                || command.x[3]
                    .checked_add(size)
                    .is_none_or(|end| end > command.x[2])
            {
                return Err(Trap::InvalidState {
                    message: format!(
                        "uniform update {:#x}+{size:#x} of a {:#x}-byte buffer",
                        command.x[3], command.x[2]
                    ),
                });
            }
            let mut words = vec![0u64; size.div_ceil(8) as usize];
            let bytes = bytemuck::cast_slice_mut(&mut words);
            core.memory
                .read(command.x[5], &mut bytes[..size as usize])?;
            #[cfg(target_endian = "big")]
            for word in &mut words {
                *word = u64::from_le(*word);
            }
            command.captured = words;
        }
        // Push{Graphics,Compute}Constants(cmd, int table, int offset, int
        // bytes, const void* data): the words now (the driver clamps to the
        // 256-byte table and drops pushes under 4 bytes).
        "nvnCommandBufferPushGraphicsConstants" | "nvnCommandBufferPushComputeConstants" => {
            let bytes = (command.x[3] as u32).min(0x100);
            command.captured = (0..u64::from(bytes / 4))
                .map(|word| core.memory.read_u32(command.x[4] + word * 4).map(u64::from))
                .collect::<Result<_, _>>()?;
        }
        // SetBlendColor(cmd, const float rgba[4]).
        "nvnCommandBufferSetBlendColor" => {
            command.captured = (0..4)
                .map(|channel| {
                    core.memory
                        .read_u32(command.x[1] + channel * 4)
                        .map(u64::from)
                })
                .collect::<Result<_, _>>()?;
        }
        "nvnCommandBufferClearColor" => {
            command.captured = (0..4)
                .map(|channel| {
                    core.memory
                        .read_u32(command.x[2] + channel * 4)
                        .map(u64::from)
                })
                .collect::<Result<_, _>>()?;
        }
        // ClearTexture(cmd, const NVNtexture*, const NVNtextureView*, const
        // NVNcopyRegion*, const float color[4], int mask): the four color
        // words, then the region's six words (none for a null region); the
        // view's level and layer bases and format follow at record time.
        "nvnCommandBufferClearTexture" => {
            let mut captured: Vec<u64> = (0..4)
                .map(|channel| {
                    core.memory
                        .read_u32(command.x[4] + channel * 4)
                        .map(u64::from)
                })
                .collect::<Result<_, _>>()?;
            if command.x[3] != 0 {
                for word in 0..6 {
                    captured.push(u64::from(core.memory.read_u32(command.x[3] + word * 4)?));
                }
            }
            command.captured = captured;
        }
        _ => {}
    }
    Ok(())
}

impl Image {
    /// Binary PPM (P6), 8 bits per channel, channels clamped to [0, 1].
    /// The frame as written: a binary PPM of 8-bit RGB.
    pub fn ppm(&self) -> Vec<u8> {
        let mut bytes = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        for texel in &self.texels {
            for channel in &texel[..3] {
                bytes.push((channel.clamp(0.0, 1.0) * 255.0).round() as u8);
            }
        }
        bytes
    }

    /// PNG of 8-bit RGB (channels clamped to [0, 1]), for frame captures.
    pub fn png(&self) -> Vec<u8> {
        let mut raw = Vec::with_capacity(self.texels.len() * 3 + self.height as usize);
        for row in self.texels.chunks(self.width.max(1) as usize) {
            raw.push(1); // PNG Sub filter: subtract the same channel from the left pixel.
            let mut previous = [0; 3];
            for texel in row {
                for (channel, left) in texel.iter().zip(&mut previous) {
                    let value = (channel.clamp(0.0, 1.0) * 255.0).round() as u8;
                    raw.push(value.wrapping_sub(*left));
                    *left = value;
                }
            }
        }
        let mut header = Vec::with_capacity(13);
        header.extend_from_slice(&self.width.to_be_bytes());
        header.extend_from_slice(&self.height.to_be_bytes());
        header.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        for (kind, data) in [
            (b"IHDR", header),
            (b"IDAT", miniz_oxide::deflate::compress_to_vec_zlib(&raw, 1)),
            (b"IEND", Vec::new()),
        ] {
            png.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let start = png.len();
            png.extend_from_slice(kind);
            png.extend_from_slice(&data);
            let crc = crc32fast::hash(&png[start..]);
            png.extend_from_slice(&crc.to_be_bytes());
        }
        png
    }
}

/// Modeled nvnDeviceGetInteger properties. NVN is undocumented, so each value
/// is justified by how the application uses the answer; the values describe
/// this host implementation, not NVIDIA's driver:
/// - 42, 90: folded as `value != 0` into two optional-feature bits, and both
///   states are handled. The host device offers neither optional feature.
/// - 4, 10, 11, 12, 13, 53, 111, 124: used only as alignment requirements (the
///   application takes the maximum with its own power-of-two alignment) for
///   buffers selected by usage flags. Host memory pools are plain guest memory,
///   so one 256-byte alignment (Vulkan's largest common offset requirement)
///   serves every usage.
/// - 15, 16: the per-slot increment of texture and sampler descriptor pools
///   (slot count times this value sizes the pool). 32 bytes, the hardware
///   texture-header and sampler entry size (NVIDIA open-gpu-doc).
/// - 17, 18: reserved texture and sampler descriptor counts. NVN reserves
///   the first 256 entries of each pool.
/// - 19, 20: command and control memory alignments, respectively. The
///   Switch 2 NVN device reports 4 and 8 bytes.
/// - 56, 57: the row-pitch alignment of linear textures (57 when the
///   texture's render-target usage bits 0x180 are set); the application rounds
///   the pitch up to it before setting the stride (main+0x16b9268). 256, a
///   multiple of every pitch-linear alignment and the host's buffer alignment.
/// - 36, 37: queried next to 17 and 18 when nn::gfx initializes a texture or
///   sampler descriptor pool (main+0x105cb1c); the answer is stored to a
///   stack slot that is never read. 0.
/// - 0, 1: the API major and minor version. The application requires major
///   231 and minor 40 or later (main+0x346c10c) before it creates its
///   graphics system; the sdk's own NVN reports 231.40 (sdk+0x69f000).
/// - 24, 25, 26: the application multiplies 24 by a count of its own and
///   requires the product to be a multiple of 25, of 26 and of 4 KiB before
///   allocating it (main+0xf4962c), the shape of shader scratch memory
///   (factor, alignment, granularity). The host needs no scratch memory, so
///   each is 4096, the smallest answer every check accepts.
/// - 81, 85, 91: copied into the size fields of a default configuration
///   structure next to fixed 4 MiB and 1 MiB sizes (main+0xf26c70).
///   Host command buffers record into host memory and need none of it, so
///   each is 4096, valid as a size and as a power-of-two alignment.
///   Provisional.
/// - 39, 78, 103: cached with 15..18, 25, 36, 37 in the application's
///   device-info structure (main+0x20e8540). With 103 at 0 a buffer offset
///   computed from it becomes -1 (rounding up to a multiple of 0), and with
///   39 at 0 a flushed range falls outside its buffer, so both act as
///   alignments: 256, like the other alignments. 78 showed no effect: 0.
///   Provisional.
/// - 54: queried when the application creates a render target after the
///   opening movie (main+0x244bdc) and kept with it (+0xe4) as the
///   alignment of the memory that saves and restores the target's depth
///   culling state. The host keeps no such state: 256, like the other
///   alignments. Provisional.
fn device_integer(property: u32) -> Option<i32> {
    match property {
        39 => Some(256),
        78 => Some(0),
        103 => Some(256),
        81 | 85 | 91 => Some(4096),
        24..=26 => Some(4096),
        0 => Some(231),
        1 => Some(40),
        36 | 37 => Some(0),
        56 | 57 => Some(256),
        42 | 90 => Some(0),
        4 | 10 | 11 | 12 | 13 | 17 | 18 | 53 | 54 | 111 | 124 => Some(256),
        15 | 16 => Some(32),
        19 => Some(4),
        20 => Some(8),
        _ => None,
    }
}

/// Default NVN sampler properties, verified by running the guest builder's
/// reset and getter routines. Registrations and getters use the same values.
fn sampler_default(property: &str) -> Option<Args> {
    let float = |value: f32| u64::from(value.to_bits());
    let (x, v) = match property {
        "LodClamp" => ([0; 4], [float(0.0), float(1000.0)]),
        "LodBias" => ([0; 4], [float(0.0), 0]),
        "Compare" => ([0, 2, 0, 0], [0; 2]),
        "MaxAnisotropy" => ([0; 4], [float(1.0), 0]),
        "MinMagFilter" => ([1, 1, 0, 0], [0; 2]),
        "WrapMode" => ([1, 1, 1, 0], [0; 2]),
        "ReductionFilter" => ([0; 4], [0; 2]),
        "LodSnap" => ([0; 4], [float(0.0), 0]),
        _ => return None,
    };
    Some(Args { x, v })
}

/// A texture property SetDefaults sets, for getters on textures whose
/// builder never set it: no stride (block-linear), single-sampled, depth
/// read mode 0, no flags, one level, depth 1.
fn texture_default(property: &str) -> Option<Args> {
    let value = match property {
        "Stride" | "Samples" | "DepthStencilMode" | "Flags" => 0,
        "Levels" | "Depth" => 1,
        _ => return None,
    };
    Some(Args {
        x: [value, 0, 0, 0],
        v: [0; 2],
    })
}

/// State-key prefix of a virtual pool's mapping (followed by the virtual
/// offset in hex): physical pool, physical offset, size.
const VIRTUAL_MAPPING: &str = "VirtualMapping/";

/// Whether `name` is a plausible NVN entry-point name (ASCII identifier with
/// the `nvn` prefix). Lookups of anything else stop explicitly.
pub fn is_entry_point_name(name: &str) -> bool {
    name.starts_with("nvn")
        && name.len() > 3
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

#[allow(clippy::unwrap_used)]
#[cfg(test)]
mod tests {
    use super::*;

    use echora_guest::memory::{Memory, READ, STATE_NORMAL, WRITE};

    #[test]
    fn texture_slots_preserve_holes_zero_entries_and_high_indices() {
        let mut slots = TextureDescriptors::default();
        for id in [0, 31, 32, 65535, 65536, u32::MAX] {
            assert_eq!(slots.insert(id, Args::default()), None);
            let mut entry = Args::default();
            entry.x[0] = u64::from(id);
            assert_eq!(slots.insert(id, entry), Some(Args::default()));
        }
        for id in [0, 31, 32, 65535, 65536, u32::MAX] {
            assert_eq!(slots.get(id).unwrap().x[0], u64::from(id));
        }
        for id in [1, 33, 64, 65534, 65537] {
            assert!(slots.get(id).is_none());
        }
    }

    #[test]
    fn replay_times_preserve_submicrosecond_calls_and_report_units() {
        let mut nvn = Nvn::default();
        let time = nvn.replay_microseconds.entry("bind".into()).or_default();
        for _ in 0..7 {
            time.record(std::time::Duration::from_nanos(450));
        }
        assert_eq!(
            nvn.report()["replay_microseconds"]["bind"],
            serde_json::json!([7, 3])
        );
        nvn.replay_microseconds.clear();
        assert_eq!(nvn.report()["replay_microseconds"], serde_json::json!({}));
    }

    #[test]
    fn command_switches_follow_replay_overrides() {
        // Only switches that log or time (others' tests may run meanwhile).
        let before = command_switches();
        set_debug_overrides(Some(HashMap::from_iter([
            ("ECHORA_READBACK_LOG".to_string(), Some("1".to_string())),
            ("ECHORA_NVN_PROFILE".to_string(), None),
            ("ECHORA_COMMAND_LOG".to_string(), Some("1-0".to_string())),
            ("ECHORA_CAPTURE_FRAME".to_string(), Some("".to_string())),
            ("ECHORA_WORK_LOG".to_string(), Some("0-0".to_string())),
            ("ECHORA_UNPOOLED_LOG".to_string(), None),
            ("ECHORA_LIST_LOG".to_string(), Some("1".to_string())),
        ])));
        let overridden = command_switches();
        assert!(overridden.readback_log);
        assert!(!overridden.profile);
        assert!(overridden.command_log && overridden.capture_frame && overridden.work_log);
        assert!(!overridden.unpooled_log);
        assert!(overridden.list_log);
        set_debug_overrides(None);
        assert_eq!(command_switches(), before);
    }
    #[test]
    fn guest_view_compares_unaligned_ranges_across_pages() {
        let end = 1 << 39;
        let mut memory = Memory::new(end);
        let base = 0x20_0000;
        let bytes: Vec<u8> = (0..8192).map(|i| (i >> 4) as u8).collect();
        memory
            .map(base, 8192, READ | WRITE, STATE_NORMAL, "comparison input")
            .unwrap();
        memory.write(base, &bytes).unwrap();
        let mut view = memory.view();
        let view = GuestMemory::View(&mut view);
        for length in [
            0_usize, 1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 4095, 4096, 4097, 8189,
        ] {
            let mut expected = bytes[3..3 + length].to_vec();
            assert!(view.equals(base + 3, &expected).unwrap());
            let probes = [0, length / 2, length.saturating_sub(1)];
            for index in probes.into_iter().chain(0..length.min(257)) {
                if let Some(byte) = expected.get_mut(index) {
                    *byte ^= 1;
                    assert!(!view.equals(base + 3, &expected).unwrap());
                    expected[index] ^= 1;
                }
            }
        }
        assert!(matches!(
            view.equals(end, &[0]),
            Err(Trap::MemoryFault { address, .. }) if address == end
        ));
    }

    #[test]
    fn pool_range_updates_match_stable_sort_after_growth_removal_and_reordering() {
        let mut index = PoolRanges::default();
        for (pass, count) in [128, 128, 127, 33, 513, 0, 81].into_iter().enumerate() {
            index.entries = (0..count)
                .map(|i| {
                    let gpu = ((i * 31 + pass as u64 * 17) % 47) * 64;
                    PoolRange {
                        gpu,
                        size: i % 113 + 1,
                        guest: 4096 * (i + 1),
                        furthest_end: 0,
                    }
                })
                .collect();
            let mut expected: Vec<_> = index
                .entries
                .iter()
                .map(|r| (r.gpu, r.size, r.guest))
                .collect();
            expected.sort_by_key(|entry| entry.0);
            index.finish_ranges();
            assert_eq!(index.entries.len(), count as usize);
            let mut end = 0;
            for (entry, (gpu, size, guest)) in index.entries.iter().zip(expected) {
                end = end.max(gpu + size);
                assert_eq!(
                    (entry.gpu, entry.size, entry.guest, entry.furthest_end),
                    (gpu, size, guest, end)
                );
            }
        }
    }

    #[test]
    fn pool_lookup_preserves_overlap_precedence_and_forgets_remapped_storage() {
        let mut nvn = Nvn::default();
        let pool = |gpu, size, storage| {
            Some(PoolAllocation {
                storage,
                size,
                gpu: Some(gpu),
                flags: 0x21,
            })
        };
        nvn.memory_pools.insert(1, pool(0x1003, 0x200, 0x8000));
        nvn.memory_pools.insert(2, pool(0x1080, 0x10, 0x9000));
        nvn.memory_pools.insert(3, pool(0x1001003, 0x20, 0xa000));
        for _ in 0..2 {
            assert_eq!(nvn.pool_for(0x1003), Some((0x8000, 0x200)));
            assert_eq!(nvn.pool_for(0x107f), Some((0x807c, 0x184)));
            assert_eq!(nvn.pool_for(0x1080), Some((0x9000, 0x10)));
            assert_eq!(nvn.pool_for(0x108f), Some((0x900f, 1)));
            assert_eq!(nvn.pool_for(0x1090), Some((0x808d, 0x173)));
            assert_eq!(nvn.pool_for(0x1203), None);
            assert_eq!(nvn.pool_for(0x1001003), Some((0xa000, 0x20)));
            assert_eq!(nvn.pool_for(u64::MAX), None);
        }
        assert_eq!(nvn.pool_for(0x1081), Some((0x9001, 15)));
        nvn.memory_pools.insert(2, pool(0x1080, 0x10, 0xb000));
        nvn.pool_epoch += 1;
        assert_eq!(nvn.pool_for(0x1081), Some((0xb001, 15)));
        nvn.memory_pools.clear();
        nvn.pool_epoch += 1;
        assert_eq!(nvn.pool_for(0x1081), None);
    }

    #[test]
    fn pool_starts_match_sorted_search_across_layout_changes() {
        let mut starts = super::PoolStarts::default();
        let mut ranges: Vec<_> = (0..96)
            .map(|i| PoolRange {
                gpu: 3 + ((i + 96 * (i / 32)) << 16),
                size: 1 << 20,
                guest: i,
                furthest_end: 0,
            })
            .collect();
        let mut check = |ranges: &[PoolRange], packed: bool| {
            starts.rebuild(ranges);
            assert_eq!(!starts.words.is_empty(), packed);
            for base in ranges.iter().map(|r| r.gpu).chain([0, u64::MAX]) {
                for address in [base.saturating_sub(1), base, base.saturating_add(65536)] {
                    let expected = ranges.partition_point(|r| r.gpu <= address);
                    assert_eq!(starts.after(ranges, address), expected);
                }
            }
        };
        check(&ranges, true);
        let last = ranges.pop().unwrap();
        check(&ranges[..63], false);
        ranges.push(*ranges.last().unwrap());
        check(&ranges, false);
        ranges.last_mut().unwrap().gpu = last.gpu + 1;
        check(&ranges, false);
        ranges.last_mut().unwrap().gpu = 3 + (1 << 33);
        check(&ranges, false);
        check(&[], false);
        ranges.last_mut().unwrap().gpu = 3 + (1 << 33) - (1 << 16);
        check(&ranges, true);
    }

    #[test]
    fn span_buckets_match_a_whole_search_across_gaps_duplicates_and_remaps() {
        let mut buckets = super::SpanBuckets::default();
        for count in [4096, 64, 127, 63, 0, 8193] {
            for step in [0, 1, 4096, 1 << 32] {
                let mut spans: Vec<_> = (0..count).map(|i| 3 + (i / 3) * step).collect();
                for _ in 0..2 {
                    buckets.rebuild(&spans, |&v| v);
                    for &base in spans.iter().step_by(3).chain([0, u64::MAX].iter()) {
                        for address in [base.saturating_sub(1), base, base.saturating_add(1)] {
                            let expected = spans.partition_point(|&start| start <= address);
                            assert_eq!(buckets.after(&spans, address, |&v| v), expected);
                        }
                    }
                    spans.push(u64::MAX);
                }
            }
        }
    }

    #[test]
    fn explicit_screenshots_capture_only_the_selected_live_presents() {
        let chosen = |list, every, from| {
            (1..=10)
                .filter(|&present| capture_present(present, list, every, from))
                .collect::<Vec<_>>()
        };
        assert_eq!(chosen(Some("4, 7,8,7"), 2, 8), [4, 7, 8]);
        assert_eq!(chosen(None, 3, 5), [1, 6, 9]);
        assert!(chosen(None, 0, 0).is_empty());
    }

    #[test]
    fn batch_replays_finish_prequeued_requests_and_report_read_errors() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path();
        let mut nvn = Nvn {
            gpu_checked: true,
            ..Default::default()
        };
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let capture = FrameCapture {
            commands: Vec::new(),
            render: nvn.render.clone(),
            queue_render: nvn.queue_render.clone(),
            render_queue: nvn.render_queue,
            oldest_descriptor_epoch: nvn.descriptor_epoch,
        };
        for name in ["b", "a"] {
            std::fs::write(path.join(format!("request-{name}.env")), "").unwrap();
        }
        nvn.process_replay_requests(&mut guest, 0, &capture, path, true)
            .unwrap();
        for name in ["a", "b"] {
            assert!(path.join(format!("done-{name}.env")).is_file());
        }
        let invalid = path.join("request-bad.env");
        std::fs::write(&invalid, [0xff]).unwrap();
        let error = nvn
            .process_replay_requests(&mut guest, 0, &capture, path, true)
            .unwrap_err();
        assert!(error.contains("request-bad.env"));
        assert!(invalid.exists());
        assert!(!path.join("done-bad.env").exists());
    }

    #[test]
    fn indexed_draw_log_includes_the_instance_range() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let nvn = Nvn::default();
        let directory = tempfile::tempdir().unwrap();
        let file = directory.path().join("draw.jsonl");
        let mut command = Command {
            name: "nvnCommandBufferDrawElementsInstanced",
            x: [0xa0, 4, 1, 36, 0x4000, 7, 53, 211],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        nvn.log_draw(&guest, &command, file.as_os_str());
        command.name = "nvnCommandBufferDrawElementsBaseVertex";
        nvn.log_draw(&guest, &command, file.as_os_str());

        let log = std::fs::read_to_string(file).unwrap();
        let rows: Vec<serde_json::Value> = log
            .lines()
            .map(|row| serde_json::from_str(row).unwrap())
            .collect();
        assert_eq!(
            rows[0]["args"],
            serde_json::json!([4, 1, 36, 0x4000, 7, 53, 211])
        );
        assert_eq!(rows[1]["args"], serde_json::json!([4, 1, 36, 0x4000, 7]));
    }

    fn numeric_texture_fixture(nvn: &mut Nvn, output: u64) {
        use echora_gpu::ash::vk;

        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(3, "TexturePool", BTreeMap::new()).unwrap();
        nvn.initialize(4, "SamplerPool", BTreeMap::new()).unwrap();
        let sampler = echora_gpu::draw::Sampler {
            min_filter: vk::Filter::NEAREST,
            mag_filter: vk::Filter::NEAREST,
            base_level_only: true,
            address: [vk::SamplerAddressMode::CLAMP_TO_BORDER; 3],
            border: [1.0f32.to_bits(); 4],
            ..Default::default()
        };
        nvn.sampler_states.entry(4).or_default().insert(1, sampler);
        for (texture, id, format) in [
            (6, 20, vk::Format::R16G16_UINT),
            (7, 21, vk::Format::R16G16_SINT),
            (output, 11, vk::Format::R32_UINT),
            (9, 18, vk::Format::R16G16_UNORM),
        ] {
            nvn.initialize(
                texture,
                "Texture",
                BTreeMap::from([
                    ("Width".into(), args([1, 0, 0, 0])),
                    ("Height".into(), args([1, 0, 0, 0])),
                    ("Format".into(), args([id, 0, 0, 0])),
                ]),
            )
            .unwrap();
            let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
            renderer.target(texture, 1, 1, format).unwrap();
            renderer
                .clear_color(texture, None, vk::ClearColorValue { uint32: [0; 4] })
                .unwrap();
            nvn.apply_registration(Registration {
                pool: 3,
                id: texture as u32,
                sampler: None,
                entry: args([texture, 0, 0, 0]),
                view: None,
            });
        }
    }

    #[test]
    fn compute_dispatch_samples_bound_integer_textures() {
        use echora_gpu::ash::vk;

        let Ok(Some(backend)) = gpu::Backend::create(None) else {
            return;
        };
        if !backend.renderer.supports_storage(vk::Format::R32_UINT) {
            return;
        }
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let address = 0x10_0000;
        let control = address + 0x400;
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([address, 4096, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&1)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([address, 0, 0, 0]));
        let word = |fields: &[(u32, u128)]| {
            fields
                .iter()
                .fold(7 << 12, |word, &(shift, value)| word | value << shift)
        };
        let mov = |register, value| word(&[(0, 0x802), (16, register), (32, value), (72, 15)]);
        // TEX takes its handle from c0+0x40; SUST writes R10 to the R32UI
        // image at c0+0x48. The coordinate of the sample is off the image.
        let code: Vec<_> = [
            mov(0, u128::from(1.75f32.to_bits())),
            mov(1, u128::from(0.5f32.to_bits())),
            mov(2, 0),
            mov(4, 0),
            mov(5, 0),
            word(&[
                (0, 0xb60),
                (16, 10),
                (32, 2),
                (40, 0x10),
                (61, 1),
                (64, 255),
                (72, 1),
                (81, 7),
                (87, 3),
            ]),
            word(&[(0, 0xb9b), (24, 4), (32, 10), (40, 0x12), (61, 3), (72, 1)]),
            word(&[(0, 0x94d), (87, 7)]),
        ]
        .into_iter()
        .flat_map(u128::to_le_bytes)
        .collect();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(
                address,
                4096,
                READ | WRITE,
                STATE_NORMAL,
                "compute texture test",
            )
            .unwrap();
        memory.write(address, &code).unwrap();
        for offset in [0x58, 0x5c, 0x60] {
            memory.write_u32(control + offset, 1).unwrap();
        }
        let mut resources = [0; 12];
        resources[3] = 1;
        resources[6] = 1;
        resources[10] = 0x50;
        memory.write(control + 0xb0, &resources).unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        nvn.initialize(2, "Program", BTreeMap::new()).unwrap();
        nvn.objects
            .get_mut(&2)
            .unwrap()
            .state
            .insert("Stage0".into(), args([address, control, 0, 0]));
        let output = 8;
        numeric_texture_fixture(&mut nvn, output);
        let command = |name, x| Command {
            name,
            x,
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        for bind in [
            command("nvnCommandBufferBindProgram", [0, 2, 0x20, 0, 0, 0, 0, 0]),
            command("nvnCommandBufferSetTexturePool", [0, 3, 0, 0, 0, 0, 0, 0]),
            command("nvnCommandBufferSetSamplerPool", [0, 4, 0, 0, 0, 0, 0, 0]),
            command("nvnCommandBufferBindImage", [0, 5, 0, output, 0, 0, 0, 0]),
            command("nvnCommandBufferSetRenderEnable", [0; 8]),
        ] {
            nvn.execute(&bind, &mut guest).unwrap();
        }
        for (texture, expected) in [(6, 1u32), (7, 1), (9, 1.0f32.to_bits())] {
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .clear_color(output, None, vk::ClearColorValue { uint32: [0; 4] })
                .unwrap();
            let bind = command(
                "nvnCommandBufferBindTexture",
                [0, 5, 0, (1 << 20) | texture, 0, 0, 0, 0],
            );
            nvn.execute(&bind, &mut guest).unwrap();
            let dispatch = command("nvnCommandBufferDispatchCompute", [0, 1, 1, 1, 0, 0, 0, 0]);
            nvn.execute(&dispatch, &mut guest).unwrap();
            let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
            assert_eq!(
                renderer.read_target_bytes(output, 4).unwrap(),
                expected.to_le_bytes()
            );
        }

        // A captured dispatch retains the border color that was registered
        // for its frame, even if the same pool index changes before replay.
        let dispatch = command("nvnCommandBufferDispatchCompute", [0, 1, 1, 1, 0, 0, 0, 0]);
        let epoch = nvn.descriptor_epoch;
        nvn.frame_capture = Some(Box::new(FrameCapture {
            commands: vec![(None, epoch, dispatch.clone())],
            render: nvn.render.clone(),
            queue_render: nvn.queue_render.clone(),
            render_queue: nvn.render_queue,
            oldest_descriptor_epoch: epoch,
        }));
        nvn.objects
            .get_mut(&4)
            .unwrap()
            .builder
            .insert("Storage".into(), args([0, 0, 16, 0]));
        call(&mut nvn, &mut guest, "nvnSamplerBuilderSetDefaults", &[10]);
        call(
            &mut nvn,
            &mut guest,
            "nvnSamplerPoolRegisterSamplerBuilder",
            &[4, 1, 10],
        );
        let capture = nvn.frame_capture.take().unwrap();
        nvn.select_descriptors(nvn.descriptor_epoch);
        nvn.execute(&dispatch, &mut guest).unwrap();
        assert_eq!(
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .read_target_bytes(output, 4)
                .unwrap(),
            0u32.to_le_bytes()
        );
        nvn.replay_frame_commands(&capture, &mut guest).unwrap();
        assert_eq!(
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .read_target_bytes(output, 4)
                .unwrap(),
            1.0f32.to_bits().to_le_bytes()
        );
    }

    fn centered_point_shader() -> Vec<u8> {
        let word = |fields: &[(u32, u128)]| {
            fields
                .iter()
                .fold(7 << 12, |word, &(shift, value)| word | value << shift)
        };
        let mov = |register, value| word(&[(0, 0x802), (16, register), (32, value), (72, 15)]);
        let exit = word(&[(0, 0x94d), (87, 7)]);
        let ast = |offset, register, words_minus_one| {
            word(&[
                (0, 0x322),
                (24, 255),
                (32, register),
                (40, offset),
                (64, 255),
                (74, words_minus_one),
            ])
        };
        // A single centered point with a one-pixel size.
        let mut vertex_code = vec![0; 128];
        vertex_code[..4].copy_from_slice(&(1u32 | (1 << 10)).to_le_bytes());
        vertex_code.extend(
            [
                mov(0, 0),
                mov(1, 0),
                mov(2, 0),
                mov(3, u128::from(1f32.to_bits())),
                ast(0x70, 0, 3),
                ast(0x6c, 3, 0),
                exit,
            ]
            .into_iter()
            .flat_map(u128::to_le_bytes),
        );
        vertex_code
    }

    #[test]
    fn native_blend_state_drives_color_and_alpha_on_a_vulkan_target() {
        use echora_gpu::ash::vk;
        let Ok(Some(backend)) = gpu::Backend::create(None) else {
            return;
        };
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x10_0000;
        let fragment = base + 0x400;
        let state = base + 0xc00;
        let args = |x| Args {
            x,
            ..Default::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 4096, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&1)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([base, 0, 0, 0]));
        nvn.initialize(2, "Program", Default::default()).unwrap();
        nvn.objects.get_mut(&2).unwrap().state.extend([
            ("Stage0".into(), args([base, 0, 0, 0])),
            ("Stage1".into(), args([fragment, 0, 0, 0])),
        ]);
        let mut fs = vec![0u8; 128];
        fs[..4].copy_from_slice(&(2u32 | (5 << 10)).to_le_bytes());
        fs[576 / 8] = 15;
        // MOV R0..R3, RGBA; EXIT. Each draw shades a single sample.
        for (reg, value) in [1.0f32, 0.5, 0.0, 0.25].into_iter().enumerate() {
            let mov = 0x7802u128
                | ((reg as u128) << 16)
                | (u128::from(value.to_bits()) << 32)
                | (15 << 72);
            fs.extend(mov.to_le_bytes());
        }
        fs.extend((0x794du128 | (7 << 87)).to_le_bytes());
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 4096, READ | WRITE, STATE_NORMAL, "blend draw")
            .unwrap();
        memory.write(base, &centered_point_shader()).unwrap();
        memory.write(fragment, &fs).unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let output = 8;
        nvn.initialize(
            output,
            "Texture",
            BTreeMap::from([
                ("Width".into(), args([1, 0, 0, 0])),
                ("Height".into(), args([1, 0, 0, 0])),
                ("Format".into(), args([37, 0, 0, 0])),
            ]),
        )
        .unwrap();
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .target(output, 1, 1, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        let buffer = 5;
        nvn.initialize(buffer, "CommandBuffer", Default::default())
            .unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnColorStateSetDefaults",
            &[state + 8],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnColorStateSetBlendEnable",
            &[state + 8, 0, 1],
        );
        guest.memory.write_u64(state + 16, output).unwrap();
        for (word, expected) in [
            // Source replaces destination, then source-alpha blend on RGB with
            // the original destination alpha. Source and destination differ on all channels.
            (0x0102_0102_110c_0000, [255, 128, 0, 64]),
            (0x0201_0605_110c_0000, [64, 32, 191, 128]),
        ] {
            guest.memory.write_u64(state, word).unwrap();
            call(
                &mut nvn,
                &mut guest,
                "nvnCommandBufferBeginRecording",
                &[buffer],
            );
            for (name, values) in [
                ("nvnCommandBufferBindProgram", &[buffer, 2, 3][..]),
                ("nvnCommandBufferBindColorState", &[buffer, state + 8]),
                ("nvnCommandBufferBindBlendState", &[buffer, state]),
                (
                    "nvnCommandBufferSetRenderTargets",
                    &[buffer, 1, state + 16, 0, 0, 0],
                ),
                ("nvnCommandBufferDrawArrays", &[buffer, 0, 0, 1]),
            ] {
                call(&mut nvn, &mut guest, name, values);
            }
            let handle = call(
                &mut nvn,
                &mut guest,
                "nvnCommandBufferEndRecording",
                &[buffer],
            );
            // Force the test to exercise the recording snapshot rather than
            // consulting the bound pointer at draw time.
            guest.memory.write_u64(state, 0).unwrap();
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .clear_color(
                    output,
                    None,
                    vk::ClearColorValue {
                        float32: [0.0, 0.0, 1.0, 0.5],
                    },
                )
                .unwrap();
            let list = nvn.lists.lock().use_command_list(handle, 0).unwrap();
            for cmd in list.iter() {
                nvn.execute(cmd, &mut guest).unwrap();
            }
            let pixels = nvn
                .gpu
                .as_mut()
                .unwrap()
                .renderer
                .read_target_bytes(output, 4)
                .unwrap();
            assert_eq!(pixels, expected);
        }
    }

    #[test]
    fn graphics_draw_samples_bound_integer_textures() {
        use echora_gpu::ash::vk;

        let Ok(Some(backend)) = gpu::Backend::create(None) else {
            return;
        };
        if !backend.renderer.supports_storage(vk::Format::R32_UINT) {
            return;
        }
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let address = 0x10_0000;
        let fragment = address + 0x400;
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([address, 4096, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&1)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([address, 0, 0, 0]));
        let word = |fields: &[(u32, u128)]| {
            fields
                .iter()
                .fold(7 << 12, |word, &(shift, value)| word | value << shift)
        };
        let mov = |register, value| word(&[(0, 0x802), (16, register), (32, value), (72, 15)]);
        let header = |tag: u32| {
            let mut bytes = vec![0; 128];
            bytes[..4].copy_from_slice(&tag.to_le_bytes());
            bytes
        };
        let exit = word(&[(0, 0x94d), (87, 7)]);
        // TEX R0, R4, R6, 2D, 0x1, c[2][0x20], explicit LOD0.
        let mut fragment_code = header(2 | (5 << 10));
        fragment_code[576 / 8] = 1;
        fragment_code.extend(
            [
                mov(4, u128::from(1.75f32.to_bits())),
                mov(5, u128::from(0.5f32.to_bits())),
                mov(6, 0),
                word(&[
                    (0, 0xb60),
                    (16, 0),
                    (24, 4),
                    (32, 6),
                    (40, 8),
                    (54, 2),
                    (61, 1),
                    (64, 255),
                    (72, 1),
                    (81, 7),
                    (87, 3),
                ]),
                exit,
            ]
            .into_iter()
            .flat_map(u128::to_le_bytes),
        );
        let mut memory = Memory::new(1 << 39);
        memory
            .map(
                address,
                4096,
                READ | WRITE,
                STATE_NORMAL,
                "graphics texture test",
            )
            .unwrap();
        memory.write(address, &centered_point_shader()).unwrap();
        memory.write(fragment, &fragment_code).unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        nvn.initialize(2, "Program", BTreeMap::new()).unwrap();
        nvn.objects.get_mut(&2).unwrap().state.extend([
            ("Stage0".into(), args([address, 0, 0, 0])),
            ("Stage1".into(), args([fragment, 0, 0, 0])),
        ]);
        let output = 8;
        numeric_texture_fixture(&mut nvn, output);
        let command = |name, x| Command {
            name,
            x,
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        for bind in [
            command("nvnCommandBufferBindProgram", [0, 2, 0x03, 0, 0, 0, 0, 0]),
            command("nvnCommandBufferSetTexturePool", [0, 3, 0, 0, 0, 0, 0, 0]),
            command("nvnCommandBufferSetSamplerPool", [0, 4, 0, 0, 0, 0, 0, 0]),
        ] {
            nvn.execute(&bind, &mut guest).unwrap();
        }
        let mut targets = command("nvnCommandBufferSetRenderTargets", [0, 1, 0, 0, 0, 0, 0, 0]);
        targets.captured.push(output);
        nvn.execute(&targets, &mut guest).unwrap();
        for (texture, expected) in [(6, 1u32), (7, 1), (9, 1.0f32.to_bits()), (6, 1)] {
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .clear_color(output, None, vk::ClearColorValue { uint32: [0; 4] })
                .unwrap();
            let bind = command(
                "nvnCommandBufferBindTexture",
                [0, 1, 0, (1 << 20) | texture, 0, 0, 0, 0],
            );
            nvn.execute(&bind, &mut guest).unwrap();
            let draw = command("nvnCommandBufferDrawArrays", [0, 0, 0, 1, 0, 0, 0, 0]);
            nvn.gpu_draw(&mut guest, &draw).unwrap();
            let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
            assert_eq!(
                renderer.read_target_bytes(output, 4).unwrap(),
                expected.to_le_bytes()
            );
        }
    }

    #[test]
    fn fragment_jump_variants_follow_bound_constants() {
        use echora_gpu::ash::vk;

        let Ok(Some(backend)) = gpu::Backend::create(None) else {
            return;
        };
        if !backend.renderer.supports_storage(vk::Format::R32_UINT) {
            return;
        }
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let base = 0x10_0000;
        let fragment = base + 0x400;
        let control = base + 0x900;
        let table_offset = 0x800u32;
        let table = fragment + u64::from(table_offset);
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, 4096, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&1)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([base, 0, 0, 0]));
        nvn.initialize(2, "Program", BTreeMap::new()).unwrap();
        nvn.objects.get_mut(&2).unwrap().state.extend([
            ("Stage0".into(), args([base, 0, 0, 0])),
            ("Stage1".into(), args([fragment, control, 0, 0])),
        ]);

        let word = |fields: &[(u32, u128)]| {
            fields
                .iter()
                .fold(7 << 12, |word, &(at, value)| word | value << at)
        };
        let mov = |rd, value| word(&[(0, 0x802), (16, rd), (32, value), (72, 15)]);
        let exit = word(&[(0, 0x94d), (87, 7)]);
        let ast = |offset, reg, words_minus_one| {
            word(&[
                (0, 0x322),
                (24, 255),
                (32, reg),
                (40, offset),
                (64, 255),
                (74, words_minus_one),
            ])
        };
        let mut vs = vec![0; 128];
        vs[..4].copy_from_slice(&(1u32 | (1 << 10)).to_le_bytes());
        vs.extend(
            [
                mov(0, 0),
                mov(1, 0),
                mov(2, 0),
                mov(3, u128::from(1f32.to_bits())),
                ast(0x70, 0, 3),
                ast(0x6c, 3, 0),
                exit,
            ]
            .into_iter()
            .flat_map(u128::to_le_bytes),
        );

        let branch = |offset| word(&[(0, 0x947), (32, offset), (87, 7)]);
        let mut fs = vec![0; 128];
        fs[..4].copy_from_slice(&(2u32 | (5 << 10)).to_le_bytes());
        fs[576 / 8] = 1;
        fs.extend(
            [
                mov(0, 0),
                // Clamp the index, scale it to a byte address, and jump via c1.
                word(&[(0, 0x817), (16, 1), (32, 2), (87, 7)]),
                word(&[(0, 0x819), (16, 1), (24, 1), (32, 2), (64, 255), (73, 3)]),
                word(&[(0, 0xb82), (16, 2), (24, 1), (54, 1), (73, 4)]),
                word(&[(0, 0x949), (24, 2)]),
                mov(0, 11),
                branch(64),
                mov(0, 22),
                branch(32),
                mov(0, 33),
                branch(0),
                exit,
            ]
            .into_iter()
            .flat_map(u128::to_le_bytes),
        );
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 4096, READ | WRITE, STATE_NORMAL, "fragment jump test")
            .unwrap();
        memory.write(base, &vs).unwrap();
        memory.write(fragment, &fs).unwrap();
        memory.write_u32(control + 0x40, table_offset).unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let output = 8;
        numeric_texture_fixture(&mut nvn, output);
        let command = |name, x| Command {
            name,
            x,
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        nvn.execute(
            &command("nvnCommandBufferBindProgram", [0, 2, 0x03, 0, 0, 0, 0, 0]),
            &mut guest,
        )
        .unwrap();
        let mut targets = command("nvnCommandBufferSetRenderTargets", [0, 1, 0, 0, 0, 0, 0, 0]);
        targets.captured.push(output);
        nvn.execute(&targets, &mut guest).unwrap();
        let draw = command("nvnCommandBufferDrawArrays", [0, 0, 0, 1, 0, 0, 0, 0]);
        for (words, size, expected, variants) in [
            ([80, 112, 80], 12, 11u32, 1),
            ([112, 80, 80], 12, 22, 1),
            ([144, 80, 144], 12, 33, 1),
            ([112, 80, 80], 8, 22, 1),
            ([80, 112, 80], 12, 11, 1),
        ] {
            for (index, value) in words.into_iter().enumerate() {
                guest
                    .memory
                    .write_u32(table + index as u64 * 4, value)
                    .unwrap();
            }
            guest.memory.write_u32(control + 0x3c, size).unwrap();
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .clear_color(output, None, vk::ClearColorValue { uint32: [0; 4] })
                .unwrap();
            nvn.gpu_draw(&mut guest, &draw).unwrap();
            let gpu = nvn.gpu.as_mut().unwrap();
            assert_eq!(
                gpu.renderer.read_target_bytes(output, 4).unwrap(),
                expected.to_le_bytes()
            );
            assert_eq!(
                gpu.notes_with_stats().get("stat: fragment jump variants"),
                Some(&variants)
            );
        }
    }

    #[test]
    fn gpu_render_condition_follows_its_queue() {
        use echora_gpu::ash::vk;

        let Ok(Some(backend)) = gpu::Backend::create(None) else {
            return;
        };
        if !backend.renderer.supports_conditions() {
            return;
        }
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let address = 0x10_0000;
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([(
                "Storage".into(),
                Args {
                    x: [address, 4096, 0, 0],
                    ..Args::default()
                },
            )]),
        )
        .unwrap();
        nvn.objects.get_mut(&1).unwrap().state.insert(
            "GpuAddress".into(),
            Args {
                x: [address, 0, 0, 0],
                ..Args::default()
            },
        );
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(address, 4096, READ | WRITE, STATE_NORMAL, "condition test")
            .unwrap();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let target = 7;
        nvn.gpu
            .as_mut()
            .unwrap()
            .renderer
            .target(target, 4, 4, vk::Format::R8G8B8A8_UNORM)
            .unwrap();
        let clear = |nvn: &mut Nvn, float32| {
            nvn.gpu
                .as_mut()
                .unwrap()
                .renderer
                .clear_color(target, None, vk::ClearColorValue { float32 })
                .unwrap();
        };
        let red = [1.0, 0.0, 0.0, 1.0];
        let green = [0.0, 1.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 1.0];

        nvn.switch_render_queue(1, &mut guest).unwrap();
        clear(&mut nvn, red);
        nvn.gpu_samples_reset().unwrap();
        assert!(nvn.gpu_samples_report(&mut guest, address, 0).unwrap());
        let condition = Command {
            name: "nvnCommandBufferSetRenderEnableConditional",
            x: [0, 1, address, 0, 0, 0, 0, 0],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        nvn.execute(&condition, &mut guest).unwrap();
        assert!(nvn.render.gpu_render_condition);

        nvn.switch_render_queue(2, &mut guest).unwrap();
        clear(&mut nvn, green);
        nvn.switch_render_queue(1, &mut guest).unwrap();
        clear(&mut nvn, blue);
        let texels = nvn
            .gpu
            .as_mut()
            .unwrap()
            .renderer
            .read_target(target)
            .unwrap();
        assert_eq!(texels, vec![green; 16]);

        // A CPU comparison with a nonzero second counter must see the
        // preceding GPU report overwrite the first counter.
        guest.memory.write_u64(address, 1).unwrap();
        guest.memory.write_u64(address + 16, 1).unwrap();
        nvn.gpu_samples_reset().unwrap();
        assert!(nvn.gpu_samples_report(&mut guest, address, 0).unwrap());
        let mut equal = condition;
        equal.x[1] = 0;
        nvn.execute(&equal, &mut guest).unwrap();
        assert!(!nvn.render.gpu_render_condition);
        let skipped_clear = Command {
            name: "nvnCommandBufferClearColor",
            x: [0; 8],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        nvn.execute(&skipped_clear, &mut guest).unwrap();
        assert_eq!(nvn.skipped_work["rendering disabled"], 1);
    }

    #[test]
    fn recorder_thunks_keep_their_command_and_property_routes() {
        for &name in REGISTRY_CALLS {
            assert!(matches!(
                RecordedCall::classify(name),
                Some(RecordedCall::Registry)
            ));
        }
        for management in COMMAND_BUFFER_MANAGEMENT {
            let name = format!("nvnCommandBuffer{management}");
            if *management == "EndRecording" {
                assert!(matches!(
                    RecordedCall::classify(&name),
                    Some(RecordedCall::EndRecording)
                ));
            } else {
                assert!(matches!(
                    RecordedCall::classify(&name),
                    Some(RecordedCall::Management(rest)) if rest == *management
                ));
            }
        }
        assert!(matches!(
            RecordedCall::classify("nvnCommandBufferDrawArrays"),
            Some(RecordedCall::Command {
                rest: "DrawArrays",
                registers_only: true
            })
        ));
        assert!(matches!(
            RecordedCall::classify("nvnTextureBuilderSetWidth"),
            Some(RecordedCall::Property {
                kind: "TextureBuilder",
                rest: "SetWidth"
            })
        ));
        assert!(RecordedCall::classify("nvnTextureBuilderGetWidth").is_none());
        assert!(matches!(
            RecordedCall::classify("nvnSyncWait"),
            Some(RecordedCall::SyncWait)
        ));
    }

    #[test]
    fn direct_texture_addresses_follow_only_their_own_pool() {
        let mut nvn = Nvn::default();
        let storage = |base, offset| {
            BTreeMap::from([(
                "Storage".into(),
                Args {
                    x: [base, offset, 0, 0],
                    ..Default::default()
                },
            )])
        };
        nvn.initialize(1, "MemoryPool", storage(0x20000, 4096))
            .unwrap();
        nvn.initialize(3, "Texture", storage(1, 64)).unwrap();
        nvn.initialize(4, "Texture", storage(2, 16)).unwrap();
        assert_eq!(nvn.texture_storage(3), Some(0x20040));
        assert_eq!(nvn.texture_storage(4), None);
        nvn.initialize(2, "MemoryPool", storage(0x20000, 4096))
            .unwrap();
        nvn.reset_gpu_stats();
        for _ in 0..2 {
            assert_eq!(nvn.texture_storage(3), Some(0x20040));
            assert_eq!(nvn.texture_storage(4), Some(0x20010));
        }
        assert_eq!(nvn.storage_memo.borrow().retained_hits, 1);
        assert_eq!(nvn.storage_memo.borrow().resolutions, 1);
        nvn.forget_object(1);
        nvn.object_changed(1, "MemoryPool");
        assert_eq!(nvn.texture_storage(3), None);
        nvn.initialize(1, "MemoryPool", storage(0x40000, 4096))
            .unwrap();
        assert_eq!(nvn.texture_storage(3), Some(0x40040));
        // Reuse the handle for a texture belonging to the other pool.
        nvn.forget_object(3);
        nvn.initialize(3, "Texture", storage(2, 32)).unwrap();
        assert_eq!(nvn.texture_storage(3), Some(0x20020));
        assert!(!nvn.storage_memo.borrow().by_pool.contains_key(&1));
        nvn.object_changed(1, "MemoryPool");
        assert_eq!(nvn.texture_storage(3), Some(0x20020));
        assert_eq!(nvn.texture_storage(4), Some(0x20010));
        nvn.object_changed(2, "MemoryPool");
        assert!(nvn.storage_memo.borrow().direct.is_empty());
    }

    #[test]
    fn render_target_capture_keeps_views_and_replay_clears_old_slots() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let targets = 0x10000;
        let views = targets + 4096 - 16;
        memory
            .map(targets, 4096, READ | WRITE, STATE_NORMAL, "targets")
            .unwrap();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let (color, depth) = (0x2000, 0x2400);
        for texture in [color, depth] {
            nvn.initialize(texture, "Texture", BTreeMap::new()).unwrap();
        }
        let (cv, dv) = (0x3000, 0x3400);
        for (view, level, layer, format) in [(cv, 2, 7, 39), (dv, 1, 3, 52)] {
            call(&mut nvn, &mut core, "nvnTextureViewSetDefaults", &[view]);
            call(
                &mut nvn,
                &mut core,
                "nvnTextureViewSetLevels",
                &[view, level, 1],
            );
            call(
                &mut nvn,
                &mut core,
                "nvnTextureViewSetLayers",
                &[view, layer, 1],
            );
            call(
                &mut nvn,
                &mut core,
                "nvnTextureViewSetFormat",
                &[view, format],
            );
        }
        core.memory.write_u64(targets + 8, color).unwrap();
        core.memory.write_u64(views + 8, cv).unwrap();
        let mut recording = Recording::default();
        let mut notes = Vec::new();
        let record = |core: &mut Guest, recording: &mut Recording, notes: &mut Vec<String>| {
            record_command(
                "nvnCommandBufferSetRenderTargets",
                "SetRenderTargets",
                core,
                &nvn.bags,
                recording,
                Some(notes),
            )
        };
        core.cpu.regs[..6].copy_from_slice(&[1, 2, targets, views, depth, dv]);
        record(&mut core, &mut recording, &mut notes).unwrap();
        assert_eq!(
            notes,
            [
                "flow target view format 39 on 2000",
                "flow target view format 52 on 2400"
            ]
        );
        core.cpu.regs[1] = 3;
        assert!(record(&mut core, &mut recording, &mut notes).is_err());
        core.cpu.regs[1] = 9;
        assert!(record(&mut core, &mut recording, &mut notes).is_err());
        assert_eq!(recording.commands.len(), 1);
        for count in [1, 0] {
            core.cpu.regs[..6].copy_from_slice(&[1, count, 0, 0, 0, 0]);
            record(&mut core, &mut recording, &mut notes).unwrap();
        }
        core.memory.write_u64(views + 8, 0).unwrap();
        core.memory.write_u64(targets + 8, 0).unwrap();
        call(&mut nvn, &mut core, "nvnTextureViewSetFormat", &[cv, 37]);
        let first = &recording.commands[0];
        assert_eq!(
            first.captured,
            [0, color, 0, 7 << 32 | 2, 3 << 32 | 1, 0, 39]
        );
        nvn.execute_command(first, &mut core).unwrap();
        assert_eq!(nvn.render.colors, [0, color]);
        assert_eq!(nvn.render.color_levels, [0, 7 << 32 | 2]);
        assert_eq!(nvn.render.color_formats, [0, 39]);
        assert_eq!(
            (
                nvn.render.depth,
                nvn.render.depth_level,
                nvn.render.depth_layer
            ),
            (depth, 1, 3)
        );
        for command in &recording.commands[1..] {
            nvn.execute_command(command, &mut core).unwrap();
            let count = command.x[1] as usize;
            assert_eq!(nvn.render.colors, vec![0; count]);
            assert_eq!(nvn.render.color_levels, vec![0; count]);
            assert_eq!(nvn.render.color_formats, vec![0; count]);
            assert_eq!(
                (
                    nvn.render.depth,
                    nvn.render.depth_level,
                    nvn.render.depth_layer
                ),
                (0, 0, 0)
            );
        }
    }

    #[test]
    fn texture_properties_follow_finalization_and_address_reuse() {
        let mut nvn = Nvn::default();
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let texture = 0x2000;
        let value = |n| Args {
            x: [n, 0, 0, 0],
            ..Default::default()
        };
        assert!(nvn.texture_properties(texture).is_err());
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([
                ("Width".into(), value(32)),
                ("Height".into(), value(16)),
                ("Format".into(), value(123)),
                ("Levels".into(), value(4)),
            ]),
        )
        .unwrap();
        assert_eq!(nvn.texture_extent(texture).unwrap(), (32, 16));
        let properties = nvn.texture_properties(texture).unwrap();
        assert_eq!(properties.format, Some(123));
        assert_eq!(properties.levels, 4);
        assert_eq!(properties.depth, 1);
        assert_eq!(properties.target, 1);
        call(&mut nvn, &mut guest, "nvnTextureFinalize", &[texture]);
        assert!(nvn.texture_extent(texture).is_err());

        // A new builder may omit a size. Upload defaults only apply to
        // missing properties, and a render target needs a valid extent.
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([("Width".into(), value(0)), ("Target".into(), value(0))]),
        )
        .unwrap();
        let properties = nvn.texture_properties(texture).unwrap();
        assert_eq!(properties.width, Some(0));
        assert_eq!(properties.height, None);
        assert_eq!(properties.format, None);
        assert_eq!(properties.levels, 1);
        assert_eq!(properties.target, 0);
        assert!(nvn.texture_extent(texture).is_err());
    }

    #[test]
    fn recorder_texture_storage_queries_follow_builder_changes() {
        let mut nvn = Nvn::default();
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let recorder = nvn.recorder();
        let builder = 0x1000;
        let size = "nvnTextureBuilderGetStorageSize";
        core.cpu.regs[0] = builder;
        assert!(!recorder.front(size, &mut core).unwrap());
        assert_eq!(core.cpu.regs[0], builder);

        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetDefaults",
            &[builder],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetTarget",
            &[builder, 1],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetHeight",
            &[builder, 64],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetFormat",
            &[builder, 37],
        );

        let mut sizes = Vec::new();
        for width in [64, 1024] {
            call(
                &mut nvn,
                &mut core,
                "nvnTextureBuilderSetWidth",
                &[builder, width],
            );
            for name in [
                size,
                "nvnTextureBuilderGetStorageAlignment",
                "nvnTextureBuilderGetStorageClass",
                "nvnTextureBuilderGetZCullStorageSize",
            ] {
                let locked = call(&mut nvn, &mut core, name, &[builder]);
                core.cpu.regs[0] = builder;
                assert!(recorder.front(name, &mut core).unwrap());
                assert_eq!(core.cpu.regs[0], locked, "{name}");
                if name == size {
                    sizes.push(locked);
                }
            }
        }
        assert!(sizes[0] < sizes[1]);
        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetFormat",
            &[builder, u32::MAX as u64],
        );
        core.cpu.regs[0] = builder;
        assert!(!recorder.front(size, &mut core).unwrap());
        assert_eq!(core.cpu.regs[0], builder);
        assert!(nvn.call(size, &mut core).is_err());
    }

    #[test]
    fn guest_worker_publishes_once_and_accounts_for_the_call() {
        use crate::runtime::{Layout, Machine};
        use echora_guest::memory::{EXECUTE, PAGE_SIZE, STATE_CODE};

        let layout = Layout {
            workers: 2,
            ..Layout::default()
        };
        let mut machine = Machine::new(layout, 100);
        let code = 0x1000;
        let buffer = 0x2200;
        machine
            .memory
            .map(code, PAGE_SIZE, READ | EXECUTE, STATE_CODE, "guest code")
            .unwrap();
        machine.core.cpu.pc = code;
        machine
            .nvn
            .initialize(buffer, "CommandBuffer", BTreeMap::new())
            .unwrap();
        let end = "nvnCommandBufferEndRecording";
        let begin = machine.nvn.thunk("nvnCommandBufferBeginRecording").unwrap();
        let scissor = machine.nvn.thunk("nvnCommandBufferSetScissor").unwrap();
        let publish = machine.nvn.thunk(end).unwrap();
        let outcome = machine.run_generated(|core| {
            let next = match core.cpu.pc - code {
                0 => begin,
                4 => scissor,
                8 => publish,
                12 => return Err(Trap::Exit { code: 0 }),
                offset => panic!("unexpected guest code offset {offset:#x}"),
            };
            core.cpu.regs[..5].copy_from_slice(&[buffer, 11, 22, 33, 44]);
            core.cpu.regs[30] = core.cpu.pc + 4;
            core.cpu.pc = next;
            Err(Trap::MissingBlock { pc: next })
        });
        assert!(matches!(outcome, Err(Trap::Exit { code: 0 })));
        let handle = machine.core.cpu.regs[0];
        let report = machine.nvn.report();
        assert_eq!(report["calls"][end], 1);
        assert_eq!(report["kept_command_lists"], 1);
        machine.nvn.reset_call_profile();
        assert!(machine.nvn.report()["calls"][end].is_null());
        let mut lists = machine.nvn.lists.lock();
        let commands = lists.use_command_list(handle, 0).unwrap();
        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].name, "nvnCommandBufferSetScissor");
        assert_eq!(&commands[0].x[..5], &[buffer, 11, 22, 33, 44]);
    }

    fn call(nvn: &mut Nvn, core: &mut Guest, name: &str, args: &[u64]) -> u64 {
        core.cpu.regs[..args.len()].copy_from_slice(args);
        assert!(nvn.call(name, core).unwrap(), "{name} is not implemented");
        core.cpu.regs[0]
    }

    #[test]
    fn sync_polls_can_return_while_an_independent_replay_is_pending() {
        if !Nvn::replay_thread() {
            return;
        }
        let mut nvn = Nvn::default();
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let recorder = nvn.recorder();
        let completed = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(5));
        let unfenced = 0x1000;
        let finished = 0x2000;
        let in_flight = 0x3000;
        for sync in [unfenced, finished, in_flight] {
            nvn.initialize(sync, "Sync", BTreeMap::new()).unwrap();
        }
        {
            let mut registry = write_shared(&nvn.registry);
            registry.replay_pending = true;
            registry.completed = Some(completed);
            registry.unsignaled.insert(unfenced);
            registry.signaled.extend([(finished, 5), (in_flight, 6)]);
        }
        for (sync, timeout, result) in [(unfenced, 0, 2), (finished, 0, 0), (finished, u64::MAX, 0)]
        {
            guest.cpu.regs[..2].copy_from_slice(&[sync, timeout]);
            assert!(recorder.front("nvnSyncWait", &mut guest).unwrap());
            assert_eq!(guest.cpu.regs[0], result);
        }
        for (sync, timeout) in [(unfenced, 1000), (in_flight, 0), (in_flight, u64::MAX)] {
            guest.cpu.regs[..2].copy_from_slice(&[sync, timeout]);
            assert!(!recorder.front("nvnSyncWait", &mut guest).unwrap());
        }
        write_shared(&nvn.registry).resolve_pending = true;
        guest.cpu.regs[..2].copy_from_slice(&[finished, 0]);
        assert!(!recorder.front("nvnSyncWait", &mut guest).unwrap());
    }

    #[test]
    fn zero_timeout_sync_poll_does_not_submit_unfinished_gpu_work() {
        let Ok(Some(mut backend)) = gpu::Backend::create(None) else {
            return;
        };
        let base = 0x10_0000;
        backend.renderer.resident_buffer(base, 4096).unwrap();
        backend.renderer.upload_resident(base, 0, &[1; 16]).unwrap();
        let mut nvn = Nvn {
            gpu: Some(backend),
            gpu_checked: true,
            ..Nvn::default()
        };
        let sync = 0x1000;
        nvn.initialize(sync, "Sync", BTreeMap::new()).unwrap();
        nvn.signal_sync(sync, Args::default());
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        assert_eq!(call(&mut nvn, &mut core, "nvnSyncWait", &[sync, 0]), 2);
        assert_eq!(nvn.gpu.as_ref().unwrap().renderer.flushes, 0);
        assert_eq!(nvn.sync_timeouts[&sync], 1);

        nvn.gpu.as_mut().unwrap().renderer.flush().unwrap();
        assert_eq!(call(&mut nvn, &mut core, "nvnSyncWait", &[sync, 0]), 0);
        assert_eq!(nvn.gpu.as_ref().unwrap().renderer.flushes, 1);
        assert_eq!(nvn.sync_timeouts[&sync], 1);
    }

    #[test]
    fn polygon_state_uses_the_guest_word_and_snapshots_copied_fields() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "polygon state")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let rec = nvn.recorder();
        let (buffer, state, copy) = (0x1020, 0x1100, 0x1ffc);
        core.memory.write_u64(state, u64::MAX).unwrap();
        core.cpu.regs[0] = state;
        assert!(rec.front("nvnPolygonStateSetDefaults", &mut core).unwrap());
        assert_eq!(core.memory.read_u64(state).unwrap(), 0xffff_ffff_0000_0014);

        // The setters clear the field, then OR the shifted W1. Preserve
        // unrelated bytes and the SDK's spill from out-of-range values.
        core.memory.write_u32(state, 0x8100_0014).unwrap();
        for (name, value) in [
            ("nvnPolygonStateSetCullFace", 2),
            ("nvnPolygonStateSetFrontFace", 0),
            ("nvnPolygonStateSetPolygonMode", 1),
            ("nvnPolygonStateSetPolygonOffsetEnables", 0x12),
        ] {
            call(&mut nvn, &mut core, name, &[state, value]);
        }
        let word = core.memory.read_u32(state).unwrap();
        assert_eq!(word, 0x8109_000a);
        core.memory.write_u32(copy, word | 4).unwrap();
        for (name, expected) in [
            ("nvnPolygonStateGetCullFace", 2),
            ("nvnPolygonStateGetFrontFace", 1),
            ("nvnPolygonStateGetPolygonMode", 1),
            ("nvnPolygonStateGetPolygonOffsetEnables", 2),
        ] {
            assert_eq!(call(&mut nvn, &mut core, name, &[copy]), expected);
        }

        nvn.initialize(buffer, "CommandBuffer", Default::default())
            .unwrap();
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        core.cpu.regs[..2].copy_from_slice(&[buffer, copy]);
        assert!(
            rec.record("nvnCommandBufferBindPolygonState", &mut core)
                .unwrap()
        );
        call(&mut nvn, &mut core, "nvnPolygonStateSetDefaults", &[copy]);
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferBindPolygonState",
            &[buffer, copy],
        );
        let list = call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let binds =
            ArchivedList::pack(&nvn.lists.lock().use_command_list(list, 0).unwrap()).unpack();
        assert_eq!(binds.len(), 2);
        for (bind, expected) in binds.iter().zip([[2, 1, 1, 2], [0, 1, 2, 0]]) {
            nvn.execute(bind, &mut core).unwrap();
            let props = nvn.render.properties("BindPolygonState");
            for (key, expected) in [
                "CullFace",
                "FrontFace",
                "PolygonMode",
                "PolygonOffsetEnables",
            ]
            .into_iter()
            .zip(expected)
            {
                assert_eq!(props[key].x[0], expected, "{key}");
            }
        }
    }

    #[test]
    fn blend_state_matches_guest_bytes_and_preserves_recorded_target() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 4096, READ | WRITE, STATE_NORMAL, "blend state")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let (state, copy, buffer, out) = (0x1100, 0x1ff8, 0x1200, 0x1300);
        let recorder = nvn.recorder();
        guest.cpu.regs[0] = state;
        assert!(
            recorder
                .front("nvnBlendStateSetDefaults", &mut guest)
                .unwrap()
        );
        assert_eq!(guest.memory.read_u64(state).unwrap(), 0x0102_0102_110c_0000);
        // The native setters' treatment of high argument bits is observable
        // through guest reads and independent of valid blend enumerants.
        guest
            .memory
            .write_u64(state, 0x86a7_4a63_a8c7_d9e0)
            .unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnBlendStateSetBlendFunc",
            &[state, 0x10e8_ad01, 0xbee8_0626, 0xbc9e_28ea, 0x794e_c926],
        );
        assert_eq!(guest.memory.read_u64(state).unwrap(), 0xa6ea_a601_a8c7_d9e0);
        call(
            &mut nvn,
            &mut guest,
            "nvnBlendStateGetBlendFunc",
            &[state, out, out + 4, out + 8, out + 12],
        );
        assert_eq!(guest.memory.read_u64(out).unwrap(), 0x0000_0026_0000_0001);
        assert_eq!(
            guest.memory.read_u64(out + 8).unwrap(),
            0x0000_0026_0000_006a
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnBlendStateGetBlendFunc",
            &[state, state + 4, out + 4, out + 8, out + 12],
        );
        assert_eq!(guest.memory.read_u32(state + 4).unwrap(), 1);
        assert_eq!(guest.memory.read_u32(out + 4).unwrap(), 0);
        assert_eq!(guest.memory.read_u64(out + 8).unwrap(), 0);
        guest
            .memory
            .write_u64(state, 0xa66d_58b5_d1a4_c01e)
            .unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnBlendStateSetBlendEquation",
            &[state, 0x6ea3_30a1, 0xa811_00a1],
        );
        assert_eq!(guest.memory.read_u64(state).unwrap(), 0xa66d_58b5_91a4_c01e);
        call(
            &mut nvn,
            &mut guest,
            "nvnBlendStateGetBlendEquation",
            &[state, state, out],
        );
        assert_eq!(guest.memory.read_u32(state).unwrap(), 1);
        assert_eq!(guest.memory.read_u32(out).unwrap(), 0);

        // A native memcpy into memory ending on a page boundary followed by
        // field setters must retain the factors, equations, and other flags.
        guest
            .memory
            .write_u64(state, 0x0201_0605_210c_0000)
            .unwrap();
        let mut bytes = [0; 8];
        guest.memory.read(state, &mut bytes).unwrap();
        guest.memory.write(copy, &bytes).unwrap();
        for (property, value, expected) in [
            ("BlendTarget", 5, 5),
            ("AdvancedMode", 33, 33),
            ("AdvancedOverlap", 2, 2),
            ("AdvancedNormalizedDst", 0x100, 0),
            ("AdvancedPremultipliedSrc", 0x180, 1),
        ] {
            call(
                &mut nvn,
                &mut guest,
                &format!("nvnBlendStateSet{property}"),
                &[copy, value],
            );
            assert_eq!(
                call(
                    &mut nvn,
                    &mut guest,
                    &format!("nvnBlendStateGet{property}"),
                    &[copy]
                ),
                expected
            );
        }
        assert_eq!(guest.memory.read_u64(copy).unwrap(), 0x0201_0605_2106_2105);
        assert_eq!(nvn.bags.len(), 0);
        nvn.initialize(buffer, "CommandBuffer", Default::default())
            .unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        guest.cpu.regs[..2].copy_from_slice(&[buffer, copy]);
        assert!(
            recorder
                .record("nvnCommandBufferBindBlendState", &mut guest)
                .unwrap()
        );
        guest.memory.write_u64(copy, 0x0102_0102_110c_0000).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindBlendState",
            &[buffer, copy],
        );
        let handle = call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let archived =
            ArchivedList::pack(&nvn.lists.lock().use_command_list(handle, 0).unwrap()).unpack();
        for bind in archived.iter() {
            nvn.execute(bind, &mut guest).unwrap();
        }
        let fifth = nvn.render.properties("BindBlendState/5");
        assert_eq!(fifth["BlendFunc"].x, [5, 6, 1, 2]);
        assert_eq!(fifth["BlendEquation"].x, [1, 2, 0, 0]);
        assert_eq!(fifth["AdvancedMode"].x[0], 33);
        assert_eq!(fifth["AdvancedPremultipliedSrc"].x[0], 1);
        let zero = nvn.render.properties("BindBlendState/0");
        assert_eq!(zero["BlendFunc"].x, [2, 1, 2, 1]);
        assert_eq!(zero["BlendEquation"].x, [1, 1, 0, 0]);
    }

    #[test]
    fn native_color_state_preserves_guest_fields_and_records_the_bound_word() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "color state")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let rec = nvn.recorder();
        let (buffer, state, copy) = (0x1020, 0x1100, 0x1ffc);
        // A builder's device previously leaked into a color state reusing its address.
        call(
            &mut nvn,
            &mut core,
            "nvnBufferBuilderSetDevice",
            &[state, 0x1900],
        );
        core.memory.write_u64(state, u64::MAX).unwrap();
        core.cpu.regs[0] = state;
        assert!(rec.front("nvnColorStateSetDefaults", &mut core).unwrap());
        assert_eq!(core.memory.read_u64(state).unwrap(), 0xffff_ffff_0803_0000);
        assert_eq!(nvn.bags.len(), 0);
        assert_eq!(
            call(&mut nvn, &mut core, "nvnColorStateGetLogicOp", &[state]),
            3
        );
        assert_eq!(
            call(&mut nvn, &mut core, "nvnColorStateGetAlphaTest", &[state]),
            8
        );

        core.memory.write_u32(state, 0xaab1_2066).unwrap();
        call(
            &mut nvn,
            &mut core,
            "nvnColorStateSetAlphaTest",
            &[state, 0x54],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnColorStateSetLogicOp",
            &[state, 0x211],
        );
        assert_eq!(core.memory.read_u32(state).unwrap(), 0xf611_2066);
        // W1 shift modulo 32, W2 interpreted as NVNboolean. An overflowing
        // true target bit spills into the logic op just as the SDK OR does.
        call(
            &mut nvn,
            &mut core,
            "nvnColorStateSetBlendEnable",
            &[state, 9, 1],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnColorStateSetBlendEnable",
            &[state, 0x1_0000_0022, 0x180],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnColorStateSetBlendEnable",
            &[state, 5, 0x100],
        );
        assert_eq!(core.memory.read_u32(state).unwrap(), 0xf613_0466);
        assert_eq!(
            call(
                &mut nvn,
                &mut core,
                "nvnColorStateGetBlendEnable",
                &[state, 5]
            ),
            0
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut core,
                "nvnColorStateGetBlendEnable",
                &[state, 34]
            ),
            1
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut core,
                "nvnColorStateGetBlendEnable",
                &[state, 8]
            ),
            0
        );
        // Each getter reads just its field byte. Here only that byte is mapped.
        core.memory.write(0x1000, &[0xe5]).unwrap();
        assert_eq!(
            call(&mut nvn, &mut core, "nvnColorStateGetLogicOp", &[0xffe]),
            0xe5
        );
        assert_eq!(
            call(&mut nvn, &mut core, "nvnColorStateGetAlphaTest", &[0xffd]),
            5
        );

        // A guest copy and raw edit, followed by mutation after recording.
        // Bind and replay use all eight enables and both scalar properties.
        let mut raw = [0; 4];
        core.memory.read(state, &mut raw).unwrap();
        core.memory.write(copy, &raw).unwrap();
        core.memory.write(copy + 1, &[0xa5]).unwrap();
        nvn.initialize(buffer, "CommandBuffer", Default::default())
            .unwrap();
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        core.cpu.regs[..2].copy_from_slice(&[buffer, copy]);
        assert!(
            rec.record("nvnCommandBufferBindColorState", &mut core)
                .unwrap()
        );
        call(&mut nvn, &mut core, "nvnColorStateSetDefaults", &[copy]);
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferBindColorState",
            &[buffer, copy],
        );
        let handle = call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let archived =
            ArchivedList::pack(&nvn.lists.lock().use_command_list(handle, 0).unwrap()).unpack();
        assert_eq!(archived.len(), 2);
        for (bind, (blend, logic, alpha)) in archived.iter().zip([(0xa5, 0x13, 6), (0, 3, 8)]) {
            nvn.execute(bind, &mut core).unwrap();
            let props = nvn.render.properties("BindColorState");
            assert!(!props.contains_key("Device"));
            assert_eq!(props["LogicOp"].x[0], logic);
            assert_eq!(props["AlphaTest"].x[0], alpha);
            for target in 0..8 {
                let enabled = props
                    .get(&format!("BlendEnable/{target}"))
                    .map_or(0, |args| args.x[1]);
                assert_eq!(enabled, (blend >> target) & 1);
            }
        }
    }

    #[test]
    fn native_channel_masks_follow_guest_bytes_and_replay_each_rgba_target() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "channel mask")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let recorder = nvn.recorder();
        let (buffer, state, copy, outputs) = (0x1080, 0x1100, 0x1ffc, 0x1180);

        // Defaults clear any stale builder at this address and touch four bytes.
        call(
            &mut nvn,
            &mut guest,
            "nvnBufferBuilderSetDefaults",
            &[state],
        );
        guest
            .memory
            .write_u64(state, 0x1234_5678_0000_0000)
            .unwrap();
        guest.cpu.regs[0] = state;
        assert!(
            recorder
                .front("nvnChannelMaskStateSetDefaults", &mut guest)
                .unwrap()
        );
        assert_eq!(guest.memory.read_u64(state).unwrap(), 0x1234_5678_ffff_ffff);
        assert_eq!(nvn.bags.len(), 0);

        // Native W-register shifts select target 7. Only the low byte of
        // each NVNboolean affects the setter. Hand-built state supplies the
        // other targets without ever calling their setters.
        guest.memory.write_u32(state, 0x8241_0de7).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnChannelMaskStateSetChannelMask",
            &[state, 0x1_0000_000f, 0x100, 2, 0x200, 0x180],
        );
        let packed = guest.memory.read_u32(state).unwrap();
        assert_eq!(packed, 0xa241_0de7);
        guest.memory.write_u32(copy, packed).unwrap();

        // R aliases the state and overwrites the source nibble for target
        // 1. The other three results come from the word originally loaded.
        guest.memory.write_u64(outputs, u64::MAX).unwrap();
        guest.cpu.regs[..6].copy_from_slice(&[state, 1, state, outputs, outputs + 2, outputs + 4]);
        assert!(
            recorder
                .front("nvnChannelMaskStateGetChannelMask", &mut guest)
                .unwrap()
        );
        assert_eq!(guest.memory.read_u32(state).unwrap(), packed & !0xff);
        assert_eq!(
            guest.memory.read_u64(outputs).unwrap(),
            0xffff_ff01_ff01_ff01
        );

        nvn.initialize(buffer, "CommandBuffer", Default::default())
            .unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        guest.cpu.regs[..2].copy_from_slice(&[buffer, copy]);
        assert!(
            recorder
                .record("nvnCommandBufferBindChannelMaskState", &mut guest)
                .unwrap()
        );
        guest.memory.write_u32(copy, 0).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindChannelMaskState",
            &[buffer, copy],
        );
        let handle = call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let archived =
            ArchivedList::pack(&nvn.lists.lock().use_command_list(handle, 0).unwrap()).unpack();
        assert_eq!(archived.len(), 2);
        for (bind, word) in archived.iter().zip([packed, 0]) {
            nvn.execute(bind, &mut guest).unwrap();
            let props = nvn.render.properties("BindChannelMaskState");
            for target in 0..8 {
                let mask = &props[&format!("ChannelMask/{target}")];
                assert_eq!(
                    gpu::channel_write_mask(mask).as_raw(),
                    (word >> (target * 4)) & 15
                );
            }
        }
        // Old setter snapshots store alpha in V1, with arbitrary values
        // outside each argument's low byte and no packed mask.
        let old = Args {
            x: [4, 0x100, 0x80, 256],
            v: [u64::MAX, 0x180],
        };
        assert_eq!(gpu::channel_write_mask(&old).as_raw(), 0b1010);
    }

    #[test]
    fn native_vertex_state_setters_and_getters_follow_the_guest_bytes() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "vertex states")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let recorder = nvn.recorder();
        let front = |guest: &mut Guest, name: &'static str, args: &[u64]| {
            guest.cpu.regs[..args.len()].copy_from_slice(args);
            assert!(
                recorder
                    .call(name, RecordedCall::classify(name).unwrap(), guest)
                    .unwrap()
            );
        };
        let (state, copy, format, offset) = (0x1100, 0x11c0, 0x1200, 0x1220);
        call(
            &mut nvn,
            &mut guest,
            "nvnBufferBuilderSetDefaults",
            &[state],
        );
        guest.memory.write_u64(state, u64::MAX).unwrap();
        front(&mut guest, "nvnVertexAttribStateSetDefaults", &[state]);
        assert_eq!(guest.memory.read_u64(state).unwrap(), 0xffff_ffff_0000_0000);
        assert_eq!(nvn.bags.len(), 0);
        guest.memory.write_u32(state, 0x8000_0020).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnVertexAttribStateSetFormat",
            &[state, 0x143, 0x1234],
        );
        front(
            &mut guest,
            "nvnVertexAttribStateSetStreamIndex",
            &[state, 7],
        );
        let word = 0x8000_0067 | (0x143 << 21) | (0x1234 << 7);
        assert_eq!(guest.memory.read_u32(state).unwrap(), word);
        guest.memory.write_u32(copy, word).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnVertexAttribStateSetDefaults",
            &[state],
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut guest,
                "nvnVertexAttribStateGetStreamIndex",
                &[copy]
            ),
            7
        );
        guest.memory.write_u64(format, u64::MAX).unwrap();
        guest.memory.write_u64(offset, u64::MAX).unwrap();
        front(
            &mut guest,
            "nvnVertexAttribStateGetFormat",
            &[copy, format, offset],
        );
        assert_eq!(
            guest.memory.read_u64(format).unwrap(),
            0xffff_ffff_0000_0143
        );
        assert_eq!(guest.memory.read_u64(offset).unwrap(), 0x1234);
        // The first output aliases the state, so the SDK's second load sees 0x143.
        call(
            &mut nvn,
            &mut guest,
            "nvnVertexAttribStateGetFormat",
            &[copy, copy, offset],
        );
        assert_eq!(guest.memory.read_u64(offset).unwrap(), 2);

        // The setters do not pre-mask their arguments. Excess format and
        // offset bits reach bits 31 and 21 respectively.
        front(
            &mut guest,
            "nvnVertexAttribStateSetFormat",
            &[state, 0x400, 0x4000],
        );
        assert_eq!(guest.memory.read_u32(state).unwrap(), 0x8020_0040);
        front(&mut guest, "nvnVertexAttribStateSetDefaults", &[state]);
        front(
            &mut guest,
            "nvnVertexAttribStateSetStreamIndex",
            &[state, 0x8000_0061],
        );
        assert_eq!(guest.memory.read_u32(state).unwrap(), 0x8000_0061);
        front(&mut guest, "nvnVertexStreamStateSetDefaults", &[state]);
        assert_eq!(guest.memory.read_u64(state).unwrap(), 0);
        call(
            &mut nvn,
            &mut guest,
            "nvnVertexStreamStateSetStride",
            &[state, 0x1234_abcd],
        );
        front(
            &mut guest,
            "nvnVertexStreamStateSetDivisor",
            &[state, 0xabcdef12],
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut guest,
                "nvnVertexStreamStateGetStride",
                &[state]
            ),
            0x1234_abcd
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut guest,
                "nvnVertexStreamStateGetDivisor",
                &[state]
            ),
            0xabcdef12
        );
        assert_eq!(nvn.bags.len(), 0);
    }

    #[test]
    fn equal_vertex_arrays_share_snapshots_across_guest_addresses() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "vertex arrays")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let packed = u64::from((9u32 << 21) | 0x40);
        guest.memory.write_u64(0x1000, packed).unwrap();
        guest.memory.write_u64(0x1008, packed).unwrap();
        let mut bind = Command {
            name: "nvnCommandBufferBindVertexAttribState",
            x: [0, 2, 0x1000, 0, 0, 0, 0, 0],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        snapshot_vertex_states(&guest, &mut bind, true).unwrap();
        let first = bind.states.clone();
        let mut nvn = Nvn::default();
        nvn.execute_command(&bind, &mut guest).unwrap();
        bind.x[2] = 0x1008;
        bind.v[0] = 17;
        bind.captured.push(22);
        snapshot_vertex_states(&guest, &mut bind, true).unwrap();
        assert!(first.ptr_eq(&bind.states));
        nvn.execute_command(&bind, &mut guest).unwrap();
        let saved = &nvn.render.state["BindVertexAttribState"];
        assert_eq!(saved.x, bind.x);
        assert_eq!(saved.v, bind.v);
        assert_eq!(saved.captured, bind.captured);
        assert!(saved.states.ptr_eq(&first));
        bind.x[1] = 1;
        snapshot_vertex_states(&guest, &mut bind, false).unwrap();
        assert_eq!(bind.states.len(), 1);
        assert!(bind.states[0].contains_key("Stride"));
        guest.memory.write_u32(0x1008, 0).unwrap();
        bind.x[1] = 2;
        snapshot_vertex_states(&guest, &mut bind, true).unwrap();
        assert!(!bind.states[0].contains_key("Format"));
        nvn.execute_command(&bind, &mut guest).unwrap();
        let saved = &nvn.render.state["BindVertexAttribState"];
        assert!(saved.states.ptr_eq(&bind.states));
        assert!(!saved.states.ptr_eq(&first));
        assert_eq!(first[0]["Format"].x[0], 9);
    }

    #[test]
    fn native_vertex_state_arrays_bind_exactly_the_recorded_elements() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "vertex arrays")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let (buffer, attributes, streams) = (0x1010, 0x1ff4, 0x1808);
        nvn.initialize(buffer, "CommandBuffer", Default::default())
            .unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        let recorder = nvn.recorder();
        // All three elements come directly from memory. The middle one has
        // plausible format bits but its enable bit is clear.
        for (i, word) in [
            (9 << 21) | (47 << 7) | 0x43,
            (3 << 21) | 9,
            (5 << 21) | 0x44,
        ]
        .into_iter()
        .enumerate()
        {
            guest
                .memory
                .write_u32(attributes + i as u64 * 4, word)
                .unwrap();
        }
        guest.cpu.regs[..3].copy_from_slice(&[buffer, 0x1_0000_0003, attributes]);
        assert!(
            recorder
                .record("nvnCommandBufferBindVertexAttribState", &mut guest)
                .unwrap()
        );
        // An additional element crosses the mapped boundary; it must fault
        // without appending a partially recorded command.
        guest.cpu.regs[1] = 4;
        assert!(
            recorder
                .record("nvnCommandBufferBindVertexAttribState", &mut guest)
                .is_err()
        );
        guest.cpu.regs[..3].copy_from_slice(&[buffer, 0, 0]);
        assert!(
            recorder
                .record("nvnCommandBufferBindVertexAttribState", &mut guest)
                .unwrap()
        );
        guest
            .memory
            .write_u64(streams, (7u64 << 32) | 0xabcd)
            .unwrap();
        guest
            .memory
            .write_u64(streams + 8, (9u64 << 32) | 32)
            .unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindVertexStreamState",
            &[buffer, 2, streams],
        );
        guest.memory.write_u32(attributes, 0).unwrap();
        guest.memory.write_u64(streams, 0).unwrap();
        let handle = call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let recorded = nvn.lists.lock().use_command_list(handle, 0).unwrap();
        let archived = ArchivedList::pack(&recorded).unpack();
        assert_eq!(archived.len(), 3);
        let attrs = &archived[0].states;
        assert_eq!(attrs.len(), 3);
        assert_eq!(attrs[0]["Format"].x, [9, 47, 0, 0]);
        assert_eq!(attrs[0]["StreamIndex"].x[0], 3);
        assert!(!attrs[1].contains_key("Format"));
        assert_eq!(attrs[1]["@Offset"].x[0], 4);
        assert_eq!(attrs[2]["Format"].x[0], 5);
        assert!(archived[1].states.is_empty());
        assert_eq!(archived[2].states[0]["Stride"].x[0], 0xbcd);
        assert_eq!(archived[2].states[0]["Divisor"].x[0], 7);
        assert_eq!(archived[2].states[1]["@Offset"].x[0], 8);
        assert_eq!(archived[2].states[1]["Stride"].x[0], 32);

        // Archives written before native state storage contain setter
        // properties, including unused argument registers, and no enable bit.
        let mut legacy = archived[0].clone();
        legacy.x[2] = 0x3000; // Original guest storage is no longer mapped.
        let format = Args {
            x: [17, 4, 93, 71],
            ..Args::default()
        };
        legacy.states = vec![BTreeMap::from([("Format".into(), format)])].into();
        nvn.execute(&legacy, &mut guest).unwrap();
        assert_eq!(
            nvn.render.state["BindVertexAttribState"].states[0]["Format"],
            format
        );
    }

    #[test]
    fn multisample_bind_records_copied_state_and_replays_archived_properties() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 4096, READ | WRITE, STATE_NORMAL, "multisample")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let recorder = nvn.recorder();
        let (state, copy, buffer, grid_x, grid_y) = (0x1100, 0x1fe8, 0x1200, 0x1300, 0x1304);
        call(
            &mut nvn,
            &mut guest,
            "nvnTextureBuilderSetDefaults",
            &[copy],
        );
        guest.cpu.regs[0] = state;
        assert!(
            recorder
                .front("nvnMultisampleStateSetDefaults", &mut guest)
                .unwrap()
        );
        let mut bytes = [0; 24];
        guest.memory.read(state, &mut bytes).unwrap();
        guest.memory.write(copy, &bytes).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnMultisampleStateSetSamples",
            &[copy, 2],
        );
        assert_eq!(nvn.bags.len(), 0);
        guest.cpu.regs[..2].copy_from_slice(&[copy, 0x101]);
        assert!(
            recorder
                .front("nvnMultisampleStateSetAlphaToCoverageEnable", &mut guest)
                .unwrap()
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut guest,
                "nvnMultisampleStateGetAlphaToCoverageEnable",
                &[copy]
            ),
            1
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut guest,
                "nvnMultisampleStateGetAlphaToCoverageEnable",
                &[state]
            ),
            0
        );
        // Grid selection uses the larger of the framebuffer and raster sample counts.
        for (raster, expected) in [
            (1, (2, 4)),
            (4, (2, 2)),
            (8, (1, 2)),
            (16, (1, 1)),
            (3, (99, 100)),
        ] {
            call(
                &mut nvn,
                &mut guest,
                "nvnMultisampleStateSetRasterSamples",
                &[copy, raster],
            );
            guest.memory.write_u32(grid_x, 99).unwrap();
            guest.memory.write_u32(grid_y, 100).unwrap();
            call(
                &mut nvn,
                &mut guest,
                "nvnMultisampleStateGetSampleLocationsGrid",
                &[copy, grid_x, grid_y],
            );
            assert_eq!(
                (
                    guest.memory.read_u32(grid_x).unwrap(),
                    guest.memory.read_u32(grid_y).unwrap()
                ),
                expected
            );
        }
        call(
            &mut nvn,
            &mut guest,
            "nvnMultisampleStateSetSampleLocationsEnable",
            &[copy, 1],
        );
        guest.memory.write(copy + 4, &[0x36]).unwrap();
        nvn.initialize(buffer, "CommandBuffer", Default::default())
            .unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        guest.cpu.regs[..2].copy_from_slice(&[buffer, copy]);
        assert!(
            recorder
                .record("nvnCommandBufferBindMultisampleState", &mut guest)
                .unwrap()
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnMultisampleStateSetDefaults",
            &[copy],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBindMultisampleState",
            &[buffer, copy],
        );
        let handle = call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let archived =
            ArchivedList::pack(&nvn.lists.lock().use_command_list(handle, 0).unwrap()).unpack();
        assert_eq!(archived.len(), 2);
        let first = &archived[0].states[0];
        assert_eq!(first["AlphaToCoverageEnable"].x[0], 1);
        assert_eq!(first["PackedSampleLocations"].x[0] as u8, 0x36);
        assert_eq!(first["@Offset"], Args::default());
        assert_eq!(archived[1].states[0]["AlphaToCoverageEnable"].x[0], 0);
        assert!(!archived[1].states[0].contains_key("PackedSampleLocations"));
        // Older archives retain the setter's spare registers and may omit defaults.
        let mut legacy = archived[0].clone();
        legacy.x[1] = 0x3000;
        let saved = Args {
            x: [1, 0xcafe, 0, 0],
            ..Args::default()
        };
        legacy.states = vec![BTreeMap::from([("AlphaToCoverageEnable".into(), saved)])].into();
        nvn.execute(&legacy, &mut guest).unwrap();
        assert_eq!(
            nvn.render.state["BindMultisampleState"].states[0]["AlphaToCoverageEnable"],
            saved
        );
    }

    #[test]
    fn bound_depth_stencil_state_uses_guest_bytes_for_both_faces() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "state")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let state = 0x1100;
        call(
            &mut nvn,
            &mut guest,
            "nvnDepthStencilStateSetDefaults",
            &[state],
        );
        assert_eq!(guest.memory.read_u64(state).unwrap(), 0x1118_1118_0000_0022);
        // A prebuilt structure, including different front and back operations.
        guest
            .memory
            .write_u64(state, 0x5678_1234_0000_0077)
            .unwrap();
        let mut bind = Command {
            name: "nvnCommandBufferBindDepthStencilState",
            x: [0; 8],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        bind.x[1] = state;
        snapshot_states(&nvn.bags, &guest, &mut bind).unwrap();
        let props = &bind.states[0];
        for name in ["DepthTestEnable", "DepthWriteEnable", "StencilTestEnable"] {
            assert_eq!(props[name].x[0], 1);
        }
        assert_eq!(props["DepthFunc"].x[0], 7);
        assert_eq!(props["StencilFunc/1"].x[1], 4);
        assert_eq!(props["StencilFunc/2"].x[1], 8);
        assert_eq!(props["StencilOp/1"].x, [1, 3, 1, 2]);
        assert_eq!(props["StencilOp/2"].x, [2, 7, 5, 6]);
        // The first result overwrites the stencil word. Subsequent reads observe it.
        call(
            &mut nvn,
            &mut guest,
            "nvnDepthStencilStateGetStencilOp",
            &[state, 2, state + 4, 0x1200, 0x1204],
        );
        assert_eq!(guest.memory.read_u32(state + 4).unwrap(), 7);
        assert_eq!(guest.memory.read_u32(0x1200).unwrap(), 0);
        assert_eq!(guest.memory.read_u32(0x1204).unwrap(), 0);
        // The recorded command still owns the original values.
        assert_eq!(bind.states[0]["StencilOp/2"].x, [2, 7, 5, 6]);
    }

    #[test]
    fn setters_preserve_other_properties_of_a_copied_state() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "test")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let (source, destination) = (0x1100, 0x1200);
        for (address, depth) in [(source, 3), (destination, 5)] {
            call(
                &mut nvn,
                &mut guest,
                "nvnDepthStencilStateSetDefaults",
                &[address],
            );
            call(
                &mut nvn,
                &mut guest,
                "nvnDepthStencilStateSetDepthFunc",
                &[address, depth],
            );
        }
        let original = guest.memory.read_u32(source).unwrap();
        guest.memory.write_u32(destination, original).unwrap();
        assert_eq!(
            call(
                &mut nvn,
                &mut guest,
                "nvnDepthStencilStateGetDepthFunc",
                &[destination]
            ),
            3
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnDepthStencilStateSetDepthWriteEnable",
            &[destination, 1],
        );
        let mut bind = Command {
            name: "nvnCommandBufferBindDepthStencilState",
            x: [0; 8],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        bind.x[1] = destination;
        snapshot_states(&nvn.bags, &guest, &mut bind).unwrap();
        assert_eq!(bind.states[0]["DepthFunc"].x[0], 3);
        assert_eq!(bind.states[0]["DepthWriteEnable"].x[0], 1);
        assert_eq!(guest.memory.read_u32(source).unwrap(), original);
    }

    #[test]
    fn reset_sampler_builder_reports_guest_filter_compare_and_lod_defaults() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "sampler")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let (builder, left, right) = (0x1100, 0x1200, 0x1204);
        call(
            &mut nvn,
            &mut core,
            "nvnSamplerBuilderSetDefaults",
            &[builder],
        );
        for (name, expected) in [
            ("nvnSamplerBuilderGetMinMagFilter", [1, 1]),
            ("nvnSamplerBuilderGetCompare", [0, 2]),
            (
                "nvnSamplerBuilderGetLodClamp",
                [0.0_f32.to_bits(), 1000.0_f32.to_bits()],
            ),
        ] {
            core.memory.write_u32(left, u32::MAX).unwrap();
            core.memory.write_u32(right, u32::MAX).unwrap();
            call(&mut nvn, &mut core, name, &[builder, left, right]);
            assert_eq!(
                [left, right].map(|at| core.memory.read_u32(at).unwrap()),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn recorder_sampler_lifecycle_checks_object_owners_and_preserves_properties() {
        let mut nvn = Nvn::default();
        let (device, builder, sampler) = (0x1234, 0x2345, 0x3456);
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let recorder = nvn.recorder();
        let send = |name: &'static str, args: &[u64], guest: &mut Guest| {
            guest.cpu.regs[..args.len()].copy_from_slice(args);
            recorder.front(name, guest)
        };
        assert!(send("nvnSamplerBuilderSetDevice", &[builder, device], &mut guest).unwrap());
        assert!(send("nvnSamplerBuilderSetDefaults", &[builder], &mut guest).unwrap());
        assert!(send("nvnSamplerInitialize", &[sampler, builder], &mut guest).is_err());
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        assert!(send("nvnSamplerInitialize", &[device, builder], &mut guest).is_err());
        assert!(send("nvnSamplerFinalize", &[device], &mut guest).is_err());
        assert!(
            send(
                "nvnSamplerBuilderSetMaxAnisotropy",
                &[builder, 4],
                &mut guest
            )
            .unwrap()
        );
        assert!(send("nvnSamplerInitialize", &[sampler, builder], &mut guest).unwrap());
        assert_eq!(guest.cpu.regs[0], 1);
        assert!(send("nvnSamplerInitialize", &[sampler, builder], &mut guest).is_err());
        assert!(nvn.initialize(sampler, "Texture", BTreeMap::new()).is_err());
        assert!(send("nvnSamplerBuilderSetDefaults", &[builder], &mut guest).unwrap());
        assert_eq!(
            call(
                &mut nvn,
                &mut guest,
                "nvnSamplerGetMaxAnisotropy",
                &[sampler]
            ),
            4
        );
        assert!(send("nvnSamplerSetDebugLabel", &[sampler, 42], &mut guest).unwrap());
        assert_eq!(
            call(&mut nvn, &mut guest, "nvnSamplerGetDebugLabel", &[sampler]),
            42
        );
        assert!(send("nvnSamplerFinalize", &[sampler], &mut guest).unwrap());
        assert!(send("nvnSamplerFinalize", &[sampler], &mut guest).is_err());
        nvn.initialize(sampler, "Texture", BTreeMap::new()).unwrap();
        assert!(send("nvnSamplerInitialize", &[sampler, builder], &mut guest).is_err());
        assert!(nvn.object(sampler, "Texture").is_ok());
    }

    #[test]
    fn sampler_initialization_captures_builder_state_before_reset() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "sampler")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let (device, builder, sampler, min, max) = (0x1000, 0x1100, 0x1180, 0x1200, 0x1204);
        let mut nvn = Nvn::default();
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        let recorder = nvn.recorder();
        call(
            &mut nvn,
            &mut guest,
            "nvnSamplerBuilderSetDevice",
            &[builder, device],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnSamplerBuilderSetDefaults",
            &[builder],
        );
        let lod = [0.5_f32.to_bits(), 4.25_f32.to_bits()];
        guest.cpu.vectors[..2].copy_from_slice(&lod.map(u128::from));
        call(
            &mut nvn,
            &mut guest,
            "nvnSamplerBuilderSetLodClamp",
            &[builder],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnSamplerBuilderSetCompare",
            &[builder, 1, 3],
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut guest,
                "nvnSamplerInitialize",
                &[sampler, builder]
            ),
            1
        );

        // Reset the shared builder. The initialized sampler retains the previous values.
        call(
            &mut nvn,
            &mut guest,
            "nvnSamplerBuilderSetDefaults",
            &[builder],
        );
        for (object, name, expected) in [
            (
                builder,
                "nvnSamplerBuilderGetLodClamp",
                [0, 1000.0_f32.to_bits()],
            ),
            (sampler, "nvnSamplerGetLodClamp", lod),
            (builder, "nvnSamplerBuilderGetCompare", [0, 2]),
            (sampler, "nvnSamplerGetCompare", [1, 3]),
        ] {
            guest.cpu.regs[..3].copy_from_slice(&[object, min, max]);
            assert!(!recorder.front(name, &mut guest).unwrap());
            call(&mut nvn, &mut guest, name, &[object, min, max]);
            assert_eq!(
                [min, max].map(|at| guest.memory.read_u32(at).unwrap()),
                expected
            );
        }
        guest.cpu.regs[0] = 0;
        assert!(
            !recorder
                .front("nvnSamplerBuilderSetDefaults", &mut guest)
                .unwrap()
        );
        assert!(
            nvn.call("nvnSamplerBuilderSetDefaults", &mut guest)
                .is_err()
        );
    }

    #[test]
    fn sampler_border_queries_share_the_last_four_words() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "sampler")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let recorder = nvn.recorder();
        let (device, builder, sampler, input, out) = (0x1000, 0x1100, 0x1180, 0x1200, 0x1210);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        call(
            &mut nvn,
            &mut core,
            "nvnSamplerBuilderSetDefaults",
            &[builder],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnSamplerBuilderSetDevice",
            &[builder, device],
        );
        for (generation, suffix) in ["", "i", "ui"].into_iter().cycle().take(6).enumerate() {
            let words = [0x7fa1_2345, 0x8000_0000, u32::MAX, generation as u32];
            for (index, word) in words.iter().enumerate() {
                core.memory
                    .write_u32(input + 4 * index as u64, *word)
                    .unwrap();
            }
            let setter = format!("nvnSamplerBuilderSetBorderColor{suffix}");
            core.cpu.regs[..2].copy_from_slice(&[builder, input]);
            if generation < 3 {
                assert!(recorder.front(&setter, &mut core).unwrap());
            } else {
                assert!(nvn.call(&setter, &mut core).unwrap());
            }
            core.memory.write(input, &[0; 16]).unwrap();
            call(
                &mut nvn,
                &mut core,
                "nvnSamplerInitialize",
                &[sampler, builder],
            );
            for (kind, object) in [("SamplerBuilder", builder), ("Sampler", sampler)] {
                for getter in ["", "i", "ui"] {
                    core.memory.write(out, &[0; 16]).unwrap();
                    call(
                        &mut nvn,
                        &mut core,
                        &format!("nvn{kind}GetBorderColor{getter}"),
                        &[object, out],
                    );
                    assert_eq!(
                        std::array::from_fn(|i| core.memory.read_u32(out + 4 * i as u64).unwrap()),
                        words
                    );
                }
            }
            assert_eq!(
                Nvn::sampler_from_properties(&nvn.bag(builder, "SamplerBuilder").unwrap()).border,
                words
            );
            call(&mut nvn, &mut core, "nvnSamplerFinalize", &[sampler]);
        }
    }

    #[test]
    fn texture_copy_captures_command_buffer_strides_and_view() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "copy region")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let (buffer, view, region) = (0x1100, 0x1200, 0x1300);
        nvn.initialize(buffer, "CommandBuffer", BTreeMap::new())
            .unwrap();
        for (index, word) in [1u32, 2, 0, 3, 4, 1].into_iter().enumerate() {
            core.memory
                .write_u32(region + index as u64 * 4, word)
                .unwrap();
        }
        call(&mut nvn, &mut core, "nvnTextureViewSetDefaults", &[view]);
        call(
            &mut nvn,
            &mut core,
            "nvnTextureViewSetLevels",
            &[view, 2, 1],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferSetCopyRowStride",
            &[buffer, 32],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferSetCopyImageStride",
            &[buffer, 256],
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut core,
                "nvnCommandBufferGetCopyRowStride",
                &[buffer]
            ),
            32,
        );
        let recorder = nvn.recorder();
        core.cpu.regs[..5].copy_from_slice(&[buffer, 0x1700, view, region, 0x1f00]);
        assert!(
            recorder
                .record("nvnCommandBufferCopyTextureToBuffer", &mut core)
                .unwrap()
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferSetCopyRowStride",
            &[buffer, 0],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureViewSetLevels",
            &[view, 0, 1],
        );
        core.memory.write_u32(region, 0).unwrap();
        let handle = call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let list = nvn.lists.lock().use_command_list(handle, 0).unwrap();
        assert_eq!(list.len(), 1);
        let copy = TexelTransfer::recorded(&list[0]);
        assert_eq!(copy.region, [1, 2, 0, 3, 4, 1]);
        assert_eq!(copy.bases, [2, 0]);
        assert_eq!(copy.strides, [32, 256]);
    }

    #[test]
    fn replayed_blend_colors_reuse_storage_and_preserve_recorded_bits() {
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let color = |address, values: [u64; 4]| Command {
            name: "nvnCommandBufferSetBlendColor",
            x: [1, address, 0, 0, 0, 0, 0, 0],
            v: [address; 8],
            captured: values.to_vec(),
            states: StateSnapshots::default(),
        };
        let first = color(0x1000, [0, 0x80000000, 0x3f800000, 0x7fc00001]);
        let second = color(0x2000, [0x3f000000, 0, 0x80000000, 0x3f800000]);
        nvn.execute_command(&first, &mut core).unwrap();
        let storage = nvn.render.state["SetBlendColor"].captured.as_ptr();
        for command in [&second, &first] {
            nvn.execute_command(command, &mut core).unwrap();
            let saved = &nvn.render.state["SetBlendColor"];
            assert_eq!(saved.captured.as_ptr(), storage);
            assert_eq!(saved.captured, command.captured);
            assert_eq!(saved.x, command.x);
            assert_eq!(saved.v, command.v);
        }
    }

    #[test]
    fn recorded_viewport_arrays_preserve_fractional_coordinates() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "viewports")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let (buffer, ranges) = (0x1100, 0x1200);
        nvn.initialize(buffer, "CommandBuffer", BTreeMap::new())
            .unwrap();
        let viewport = [0.75f32, -0.5, 19.25, 8.75];
        for (index, value) in viewport.into_iter().enumerate() {
            core.memory
                .write_u32(ranges + index as u64 * 4, value.to_bits())
                .unwrap();
        }
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferSetViewports",
            &[buffer, 0, 1, ranges],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferSetViewport",
            &[buffer, 0, 0xffff_fffe, 8, 8],
        );
        core.memory.write_u32(ranges, 0).unwrap();
        let handle = call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let list = nvn.lists.lock().use_command_list(handle, 0).unwrap();
        assert_eq!(list.len(), 2);
        nvn.execute_command(&list[0], &mut core).unwrap();
        assert_eq!(nvn.render.viewport(), Some(viewport));
        nvn.execute_command(&list[1], &mut core).unwrap();
        assert_eq!(nvn.render.viewport(), Some([0.0, -2.0, 8.0, 8.0]));
    }

    #[test]
    fn depth_view_clears_only_its_recorded_mip_and_layer() {
        use echora_gpu::{ash::vk, draw::ImageShape, renderer::Scale};

        let mut nvn = Nvn::default();
        if nvn.gpu().is_none() {
            return;
        }
        let (buffer, texture, view) = (0x1100, 0x1200, 0x1300);
        let scalar = |value| Args {
            x: [value, 0, 0, 0],
            ..Args::default()
        };
        nvn.initialize(buffer, "CommandBuffer", BTreeMap::new())
            .unwrap();
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([
                ("Width".into(), scalar(4)),
                ("Height".into(), scalar(4)),
                ("Depth".into(), scalar(2)),
                ("Levels".into(), scalar(2)),
                ("Target".into(), scalar(4)),
                ("Format".into(), scalar(54)),
            ]),
        )
        .unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        renderer.set_resolution_scale(Scale::ONE);
        renderer
            .shaped_target(
                texture,
                4,
                4,
                ImageShape::D2 { layers: 2 },
                vk::Format::D32_SFLOAT_S8_UINT,
                2,
            )
            .unwrap();
        for (level, layer) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            renderer
                .clear_depth_stencil_level(texture, (level, layer), None, Some(0.25), Some(0xa4))
                .unwrap();
        }
        renderer.defined(texture);

        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        call(&mut nvn, &mut core, "nvnTextureViewSetDefaults", &[view]);
        call(
            &mut nvn,
            &mut core,
            "nvnTextureViewSetLevels",
            &[view, 1, 1],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureViewSetLayers",
            &[view, 1, 1],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferSetRenderTargets",
            &[buffer, 0, 0, 0, texture, view],
        );
        core.cpu.vectors[0] = u128::from(0.75f32.to_bits());
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferClearDepthStencil",
            &[buffer, 1, 0x97, 0x0f],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureViewSetLevels",
            &[view, 0, 1],
        );
        let handle = call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let list = nvn.lists.lock().use_command_list(handle, 0).unwrap();
        for command in list.iter() {
            nvn.execute_command(command, &mut core).unwrap();
        }
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        for (level, layer) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let pixels = renderer
                .read_target_depth_stencil_plane_bytes(texture, level, layer, [0, 0, 2, 2])
                .unwrap();
            let (depth, stencil) = if (level, layer) == (1, 1) {
                (0.75f32, 0xa7)
            } else {
                (0.25, 0xa4)
            };
            assert_eq!(&pixels[..16], depth.to_le_bytes().repeat(4));
            assert_eq!(&pixels[16..], &[stencil; 4]);
        }
    }

    #[test]
    fn color_clears_preserve_unselected_channels_in_the_recorded_view() {
        use echora_gpu::{ash::vk, draw::ImageShape, renderer::Scale};

        let mut nvn = Nvn::default();
        if nvn.gpu().is_none() {
            return;
        }
        let (buffer, texture, view) = (0x1100, 0x1200, 0x1300);
        let scalar = |value| Args {
            x: [value, 0, 0, 0],
            ..Args::default()
        };
        nvn.initialize(buffer, "CommandBuffer", BTreeMap::new())
            .unwrap();
        nvn.initialize(
            texture,
            "Texture",
            BTreeMap::from([
                ("Width".into(), scalar(4)),
                ("Height".into(), scalar(4)),
                ("Depth".into(), scalar(2)),
                ("Levels".into(), scalar(2)),
                ("Target".into(), scalar(4)),
                ("Format".into(), scalar(37)),
            ]),
        )
        .unwrap();
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        renderer.set_resolution_scale(Scale::ONE);
        renderer
            .shaped_target(
                texture,
                4,
                4,
                ImageShape::D2 { layers: 2 },
                vk::Format::R8G8B8A8_UNORM,
                2,
            )
            .unwrap();
        let original = vk::ClearColorValue {
            float32: [0.0, 1.0, 1.0, 1.0],
        };
        for (level, layer) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            renderer
                .clear_color_level(texture, level, layer, None, original)
                .unwrap();
        }
        renderer.defined(texture);

        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(
                0x10_0000,
                0x1000,
                READ | WRITE,
                STATE_NORMAL,
                "clear parameters",
            )
            .unwrap();
        let color = 0x10_0000;
        let region = 0x10_0010;
        let targets = 0x10_0030;
        let views = 0x10_0038;
        for (index, value) in [0.25f32, 0.0, 0.25, 0.0].into_iter().enumerate() {
            memory
                .write_u32(color + index as u64 * 4, value.to_bits())
                .unwrap();
        }
        for (index, value) in [1, 0, 0, 1, 1, 1].into_iter().enumerate() {
            memory.write_u32(region + index as u64 * 4, value).unwrap();
        }
        memory.write_u64(targets, texture).unwrap();
        memory.write_u64(views, view).unwrap();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        call(&mut nvn, &mut core, "nvnTextureViewSetDefaults", &[view]);
        call(
            &mut nvn,
            &mut core,
            "nvnTextureViewSetLevels",
            &[view, 1, 1],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureViewSetLayers",
            &[view, 1, 1],
        );
        call(&mut nvn, &mut core, "nvnTextureViewSetFormat", &[view, 56]);
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferSetRenderTargets",
            &[buffer, 1, targets, views, 0, 0],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferClearColor",
            &[buffer, 0, color, 0x1],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferClearTexture",
            &[buffer, texture, view, region, color, 0x4],
        );
        call(&mut nvn, &mut core, "nvnTextureViewSetFormat", &[view, 37]);
        core.memory.write_u32(color, 0).unwrap();
        let handle = call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        let commands = nvn.lists.lock().use_command_list(handle, 0).unwrap();
        for command in commands.iter() {
            nvn.execute_command(command, &mut core).unwrap();
        }
        let renderer = &mut nvn.gpu.as_mut().unwrap().renderer;
        for (level, layer) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let pixels = renderer
                .read_target_plane_bytes(texture, level, layer, 4, [0, 0, 2, 2])
                .unwrap();
            for (index, pixel) in pixels.chunks_exact(4).enumerate() {
                if (level, layer) == (1, 1) {
                    assert!(pixel[0].abs_diff(137) <= 1, "{pixel:?}");
                    assert_eq!(pixel[1], 255);
                    assert_eq!(pixel[3], 255);
                    assert!(
                        pixel[2].abs_diff(if index == 1 { 137 } else { 255 }) <= 1,
                        "{pixel:?}"
                    );
                } else {
                    assert_eq!(pixel, &[0, 255, 255, 255]);
                }
            }
        }
    }

    #[test]
    fn background_png_capture_finishes_the_requested_images() {
        let directory = tempfile::tempdir().unwrap();
        let first = directory.path().join("first.png");
        let second = directory.path().join("second.png");
        let image = Image {
            width: 1,
            height: 1,
            texels: vec![[0.125, 0.25, 0.75, 1.0]],
        };
        let expected = image.png();
        let mut capture = PngCapture::default();
        capture.write(first.clone(), image.clone()).unwrap();
        capture.write(second.clone(), image.clone()).unwrap();
        capture.finish().unwrap();
        assert_eq!(std::fs::read(first).unwrap(), expected);
        assert_eq!(std::fs::read(second).unwrap(), expected);

        capture.write(directory.path().to_owned(), image).unwrap();
        assert!(matches!(
            capture.finish(),
            Err(Trap::InvalidState { message }) if message.starts_with("write ")
        ));
    }

    #[test]
    fn png_sub_filter_preserves_pixels_across_row_boundaries() {
        let image = Image {
            width: 2,
            height: 2,
            texels: vec![
                [0.0, 1.0, 0.5, 1.0],
                [1.0, 0.25, -1.0, 1.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.5, 1.0, 0.0],
            ],
        };
        let encoded = image.png();
        let chunks = &encoded[8..];
        let header_length = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
        let data_chunk = &chunks[12 + header_length..];
        assert_eq!(&data_chunk[4..8], b"IDAT");
        let length = u32::from_be_bytes(data_chunk[..4].try_into().unwrap()) as usize;
        let decoded =
            miniz_oxide::inflate::decompress_to_vec_zlib(&data_chunk[8..8 + length]).unwrap();
        assert_eq!(
            decoded,
            [1, 0, 255, 128, 255, 65, 128, 1, 255, 0, 0, 1, 128, 255]
        );
    }

    #[test]
    fn display_textures_are_released_in_present_order() {
        let mut timing = WindowTiming::default();
        let now = std::time::Instant::now();
        let period = std::time::Duration::from_nanos(16_666_667);
        assert_eq!(timing.releases[0], None);
        timing.present(0, now, 1);
        timing.present(1, now, 2);
        assert_eq!(timing.releases[0], Some(now + period));
        assert_eq!(timing.releases[1], Some(now + period * 3));
        assert_eq!(timing.releases[2], None);
        timing.present(0, now + period * 8, 1);
        assert_eq!(timing.releases[0], Some(now + period * 9));
        assert_eq!(timing.releases[1], Some(now + period * 3));
    }

    #[test]
    fn descriptor_indices_are_scoped_to_their_pool() {
        let mut nvn = Nvn::default();
        nvn.initialize(1, "TexturePool", BTreeMap::new()).unwrap();
        nvn.initialize(2, "TexturePool", BTreeMap::new()).unwrap();
        nvn.initialize(3, "SamplerPool", BTreeMap::new()).unwrap();
        let id = 2074;
        let entry = Args {
            x: [99, 1, 0, 0],
            v: [0; 2],
        };
        assert!(!nvn.descriptor_registered(1, u64::from(id)));
        nvn.apply_registration(Registration {
            pool: 1,
            id,
            sampler: None,
            entry,
            view: Some(None),
        });
        assert!(nvn.descriptor_registered(1, u64::from(id)));
        assert!(!nvn.descriptor_registered(2, u64::from(id)));
        assert!(!nvn.descriptor_registered(3, u64::from(id)));
        assert!(nvn.registration_unchanged(1, u64::from(id), 99, 0, true));
        assert!(!nvn.registration_unchanged(1, u64::from(id), 99, 0, false));

        nvn.apply_registration(Registration {
            pool: 3,
            id,
            sampler: Some(Default::default()),
            entry: Args::default(),
            view: None,
        });
        assert!(nvn.descriptor_registered(3, u64::from(id)));
        assert!(nvn.texture_descriptor(3, id).is_none());

        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        call(&mut nvn, &mut guest, "nvnTexturePoolFinalize", &[1]);
        nvn.initialize(1, "TexturePool", BTreeMap::new()).unwrap();
        assert!(!nvn.descriptor_registered(1, u64::from(id)));
        assert!(!nvn.registration_unchanged(1, u64::from(id), 99, 0, true));
    }

    #[test]
    fn recorder_counts_follow_profile_resets_without_waiting_for_worker_boundaries() {
        let mut nvn = Nvn::default();
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let buffer = 0x2200;
        nvn.initialize(buffer, "CommandBuffer", BTreeMap::new())
            .unwrap();
        let recorder = nvn.recorder();
        let begin = "nvnCommandBufferBeginRecording";
        let end = "nvnCommandBufferEndRecording";
        made_free(&recorder, &mut guest, begin, &[buffer]).unwrap();
        made_free(&recorder, &mut guest, end, &[buffer]).unwrap();
        assert_eq!(nvn.report()["calls"][end], 1);
        made_free(&recorder, &mut guest, begin, &[buffer]).unwrap();
        nvn.reset_call_profile();
        assert!(nvn.report()["calls"][end].is_null());
        made_free(&recorder, &mut guest, end, &[buffer]).unwrap();
        assert!(made_free(&recorder, &mut guest, end, &[buffer]).is_err());
        // A call already counted by the renderer must not be counted twice.
        nvn.calls.insert(end.into(), 1);
        call(&mut nvn, &mut guest, begin, &[buffer]);
        call(&mut nvn, &mut guest, end, &[buffer]);
        for _ in 0..2 {
            assert_eq!(nvn.report()["calls"][end], 2);
        }
    }

    #[test]
    fn cached_recording_belongs_to_its_recorder_and_ends_with_its_buffer() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let address = 0x10_0000;
        guest.cpu.regs[0] = address;
        let command = "nvnCommandBufferSetViewport";
        let first = Nvn::default().recorder();
        let second = Nvn::default().recorder();
        let begin = || {
            let buffer = CommandBufferEntry::default();
            lock_shared(&buffer).recording = Some(Recording::default());
            write_shared(&first.command_buffers).insert(address, buffer.clone());
            buffer
        };
        let original = begin();
        assert!(first.record(command, &mut guest).unwrap());
        assert!(!second.record(command, &mut guest).unwrap());
        assert!(first.record(command, &mut guest).unwrap());
        let ended = lock_shared(&original).recording.take().unwrap();
        assert_eq!(ended.commands.len(), 2);
        assert!(!first.record(command, &mut guest).unwrap());
        let replacement = begin();
        assert!(first.record(command, &mut guest).unwrap());
        assert_eq!(
            lock_shared(&replacement)
                .recording
                .as_ref()
                .unwrap()
                .commands
                .len(),
            1
        );
        assert!(lock_shared(&original).recording.is_none());
    }

    #[test]
    fn texture_pool_initializes_only_zero_and_combined_handles_preserve_it() {
        let mut nvn = Nvn::default();
        let (device, pool, table, backing) = (0x111, 0x222, 0x333, 0x1000);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        nvn.initialize(
            pool,
            "MemoryPool",
            BTreeMap::from([(
                "Storage".into(),
                Args {
                    x: [backing, 128, 0, 0],
                    ..Default::default()
                },
            )]),
        )
        .unwrap();
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(backing, 4096, READ | WRITE, STATE_NORMAL, "texture table")
            .unwrap();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        guest.memory.write(backing, &[0xcc; 128]).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnTexturePoolInitialize",
            &[table, pool, 32, 2],
        );
        let mut observed = [0; 128];
        guest.memory.read(backing, &mut observed).unwrap();
        let mut expected = [0xcc; 128];
        expected[32..64].fill(0);
        expected[32..36].copy_from_slice(&0x24900u32.to_le_bytes());
        expected[40..44].copy_from_slice(&0x600000u32.to_le_bytes());
        assert_eq!(observed, expected);
        // Exercise the locked fallback, then the shared registry fast path.
        for shared in [false, true] {
            if shared {
                write_shared(&nvn.registry).devices.insert(device);
            }
            for (name, args, expected) in [
                ("nvnDeviceGetTextureHandle", vec![device, 0, 258], 0),
                (
                    "nvnDeviceGetTextureHandle",
                    vec![device, 1, 258],
                    0x10200001,
                ),
                (
                    "nvnDeviceGetSeparateSamplerHandle",
                    vec![device, 258],
                    0x10200000,
                ),
            ] {
                assert_eq!(call(&mut nvn, &mut guest, name, &args), expected);
            }
        }
    }

    #[test]
    fn texture_registration_captures_the_validated_view() {
        let mut nvn = Nvn::default();
        let (pool, texture, view) = (0x1000, 0x2000, 0x3000);
        let storage = Args {
            x: [0, 0, 4, 0],
            ..Args::default()
        };
        nvn.initialize(
            pool,
            "TexturePool",
            BTreeMap::from([("Storage".into(), storage)]),
        )
        .unwrap();
        nvn.initialize(texture, "Texture", BTreeMap::new()).unwrap();
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        call(&mut nvn, &mut guest, "nvnTextureViewSetDefaults", &[view]);
        call(&mut nvn, &mut guest, "nvnTextureViewSetFormat", &[view, 56]);
        call(
            &mut nvn,
            &mut guest,
            "nvnTexturePoolRegisterTexture",
            &[pool, 1, texture, view],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnSamplerBuilderSetDefaults",
            &[view],
        );
        guest.cpu.regs[..4].copy_from_slice(&[pool, 1, texture, view]);
        assert!(
            nvn.call("nvnTexturePoolRegisterTexture", &mut guest)
                .is_err()
        );
        assert_eq!(nvn.views[&(pool, 1)].props["Format"].x[0], 56);
    }

    #[test]
    fn pending_queues_read_the_texture_and_view_from_their_submission() {
        let mut nvn = Nvn::default();
        let pool = 1;
        let id = 10;
        nvn.initialize(pool, "TexturePool", BTreeMap::new())
            .unwrap();
        let register = |nvn: &mut Nvn, texture: u64, format: Option<u64>| {
            let view = format.map(|format| Bag {
                kind: "TextureView".into(),
                props: BTreeMap::from([(
                    "Format".into(),
                    Args {
                        x: [format, 0, 0, 0],
                        ..Args::default()
                    },
                )]),
            });
            nvn.apply_registration(Registration {
                pool,
                id,
                sampler: None,
                entry: Args {
                    x: [texture, 0, 0, 0],
                    ..Args::default()
                },
                view: Some(view),
            });
        };
        let commands = std::sync::Arc::new(vec![Command {
            name: "nvnCommandBufferSetTexturePool",
            x: [0, pool, 0, 0, 0, 0, 0, 0],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        }]);
        let enqueue = |nvn: &mut Nvn, queue| {
            nvn.pending
                .entry(queue)
                .or_default()
                .push_back(QueueItem::List {
                    commands: commands.clone(),
                    next: 0,
                    descriptor_epoch: nvn.descriptor_epoch,
                    submission: 0,
                });
        };
        let memory_pool = 7;
        let event = 8;
        let address = 0x10_0000;
        let storage = |x| {
            BTreeMap::from([(
                "Storage".into(),
                Args {
                    x,
                    ..Args::default()
                },
            )])
        };
        nvn.initialize(memory_pool, "MemoryPool", storage([address, 4096, 0, 0]))
            .unwrap();
        nvn.initialize(event, "Event", storage([memory_pool, 0, 0, 0]))
            .unwrap();
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(address, 4096, READ | WRITE, STATE_NORMAL, "descriptor wait")
            .unwrap();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };

        register(&mut nvn, 100, None::<u64>);
        enqueue(&mut nvn, 2);
        enqueue(&mut nvn, 3);
        let wait = Command {
            name: "nvnCommandBufferWaitEvent",
            x: [0, event, 0, 1, 0, 0, 0, 0],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        let waiting = std::iter::once(wait)
            .chain(commands.iter().cloned())
            .collect();
        nvn.pending
            .entry(6)
            .or_default()
            .push_back(QueueItem::List {
                commands: std::sync::Arc::new(waiting),
                next: 0,
                descriptor_epoch: nvn.descriptor_epoch,
                submission: 0,
            });
        assert!(!nvn.run_queue(6, &mut guest, false).unwrap());
        register(&mut nvn, 100, Some(37));
        enqueue(&mut nvn, 4);
        register(&mut nvn, 200, Some(41));
        enqueue(&mut nvn, 5);

        let check = |nvn: &mut Nvn, guest: &mut Guest<'_>, queue, texture, format| {
            assert!(nvn.run_queue(queue, guest, false).unwrap());
            assert_eq!(
                nvn.render_texture_descriptor(pool, id).unwrap().x[0],
                texture
            );
            let selected = nvn
                .render_texture_view(pool, id)
                .map(|view| view.props["Format"].x[0]);
            assert_eq!(selected, format);
            assert_eq!(nvn.texture_descriptor(pool, id).unwrap().x[0], 200);
        };
        check(&mut nvn, &mut guest, 4, 100, Some(37));
        check(&mut nvn, &mut guest, 2, 100, None);
        check(&mut nvn, &mut guest, 3, 100, None);
        check(&mut nvn, &mut guest, 5, 200, Some(41));
        guest.memory.write_u32(address, 1).unwrap();
        check(&mut nvn, &mut guest, 6, 200, Some(41));
        register(&mut nvn, 300, None);
        assert!(nvn.descriptor_history.is_empty());
    }

    #[test]
    fn queued_sampler_keeps_the_registration_visible_when_its_wait_released() {
        check_queued_sampler(false);
    }

    #[test]
    fn queued_sampler_survives_destruction_and_reuse_of_the_registered_object() {
        check_queued_sampler(true);
    }

    fn check_queued_sampler(use_object: bool) {
        use echora_gpu::ash::vk;
        let mut nvn = Nvn::default();
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let address = 0x100000;
        memory
            .map(address, 4096, READ | WRITE, STATE_NORMAL, "queue and event")
            .unwrap();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let (queue, pool, builder, memory_pool, event, handle) = (1, 2, 3, 4, 5, 6);
        let storage = |x| {
            BTreeMap::from([(
                "Storage".into(),
                Args {
                    x,
                    ..Args::default()
                },
            )])
        };
        nvn.initialize(queue, "Queue", BTreeMap::new()).unwrap();
        nvn.initialize(pool, "SamplerPool", storage([0, 0, 4, 0]))
            .unwrap();
        nvn.initialize(memory_pool, "MemoryPool", storage([address, 4096, 0, 0]))
            .unwrap();
        nvn.initialize(event, "Event", storage([memory_pool, 0, 0, 0]))
            .unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnSamplerBuilderSetDefaults",
            &[builder],
        );
        let (device, sampler) = (7, 8);
        if use_object {
            nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
            call(
                &mut nvn,
                &mut guest,
                "nvnSamplerBuilderSetDevice",
                &[builder, device],
            );
        }
        let register = |nvn: &mut Nvn, guest: &mut Guest, filter| {
            call(
                nvn,
                guest,
                "nvnSamplerBuilderSetMinMagFilter",
                &[builder, filter, filter],
            );
            if use_object {
                // Destroy the sampler immediately after registration and use
                // the same address for a different filter while work is queued.
                let recorder = nvn.recorder();
                guest.cpu.regs[..2].copy_from_slice(&[sampler, builder]);
                assert!(recorder.front("nvnSamplerInitialize", guest).unwrap());
                call(
                    nvn,
                    guest,
                    "nvnSamplerPoolRegisterSampler",
                    &[pool, 1, sampler],
                );
                guest.cpu.regs[0] = sampler;
                assert!(recorder.front("nvnSamplerFinalize", guest).unwrap());
            } else {
                call(
                    nvn,
                    guest,
                    "nvnSamplerPoolRegisterSamplerBuilder",
                    &[pool, 1, builder],
                );
            }
        };
        let cmd = |name, x| Command {
            name,
            x,
            v: [0; 8],
            captured: Vec::new(),
            states: Default::default(),
        };
        // The real submit is blocked on the guest event. Resume just through
        // that wait before a second replacement arrives between replay pieces.
        register(&mut nvn, &mut guest, 0);
        let list = vec![
            cmd("nvnCommandBufferWaitEvent", [0, event, 0, 1, 0, 0, 0, 0]),
            cmd(
                "nvnCommandBufferSetSamplerPool",
                [0, pool, 0, 0, 0, 0, 0, 0],
            ),
        ];
        nvn.lists.lock().seed(handle, list);
        guest.memory.write_u64(address + 16, handle).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnQueueSubmitCommands",
            &[queue, 1, address + 16],
        );
        assert!(nvn.render.blocked_on_wait);
        register(&mut nvn, &mut guest, 1);
        guest.memory.write_u32(address, 1).unwrap();
        nvn.replay_budget = Some(ReplayBudget::new(1, true));
        nvn.run_queue(queue, &mut guest, false).unwrap();
        nvn.replay_budget = None;
        assert!(!nvn.render.blocked_on_wait);
        register(&mut nvn, &mut guest, 0);
        let epoch = nvn.descriptor_epoch;
        register(&mut nvn, &mut guest, 0);
        assert_eq!(nvn.descriptor_epoch, epoch);
        nvn.run_queue(queue, &mut guest, false).unwrap();
        assert_eq!(
            nvn.render_sampler_descriptor(pool, 1).unwrap().min_filter,
            vk::Filter::LINEAR
        );
        nvn.select_descriptors(nvn.descriptor_epoch);
        assert_eq!(
            nvn.render_sampler_descriptor(pool, 1).unwrap().min_filter,
            vk::Filter::NEAREST
        );
        register(&mut nvn, &mut guest, 1);
        assert!(nvn.descriptor_history.is_empty());
    }

    #[test]
    fn uniform_update_preserves_recorded_bytes_and_destination_edges() {
        check_uniform_updates(false);
    }

    #[test]
    #[ignore = "manual uniform update benchmark"]
    fn uniform_update_cost() {
        check_uniform_updates(true);
    }

    fn check_uniform_updates(benchmark: bool) {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let base = 0x10000;
        memory
            .map(base, 0x40000, READ | WRITE, STATE_NORMAL, "uniform updates")
            .unwrap();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn {
            gpu_checked: true,
            ..Default::default()
        };
        let gpu = 0x80000;
        let source = base + 3;
        let dest = base + 0x20000;
        nvn.memory_pools.insert(
            1,
            Some(PoolAllocation {
                storage: dest,
                size: 0x20000,
                gpu: Some(gpu),
                flags: 4,
            }),
        );
        for size in [0, 1, 7, 8, 9, 256, 4095, 16384, 65536] {
            let mut update = Command {
                name: "nvnCommandBufferUpdateUniformBuffer",
                x: [0, gpu, 0x20000, 5, size, source, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            };
            let size = size as usize;
            let bytes: Vec<u8> = (0..size).map(|i| (i * 13 + 7) as u8).collect();
            core.memory.write(source, &bytes).unwrap();
            if benchmark && size >= 256 {
                let count = (1 << 22) / size;
                let start = std::time::Instant::now();
                for _ in 0..count {
                    update.captured = Vec::new();
                    capture(&mut update, &core).unwrap();
                    nvn.execute_command(&update, &mut core).unwrap();
                }
                println!(
                    "update {size} ns {}",
                    start.elapsed().as_nanos() / count as u128
                );
            }
            capture(&mut update, &core).unwrap();
            let padded: Vec<u8> = update
                .captured
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            assert_eq!(&padded[..size], bytes);
            assert_eq!(&padded[size..], vec![0; size.next_multiple_of(8) - size]);
            core.memory.write(source, &vec![0; size]).unwrap();
            core.memory.write(dest + 4, &vec![0x55; size + 2]).unwrap();
            nvn.execute_command(&update, &mut core).unwrap();
            let mut result = vec![0; size + 2];
            core.memory.read(dest + 4, &mut result).unwrap();
            assert_eq!(result[0], 0x55);
            assert_eq!(&result[1..=size], bytes);
            assert_eq!(result[size + 1], 0x55);
            if size == 9 {
                // Reject a missing final word before writing even the prefix.
                core.memory.write(dest + 5, &[0x55; 9]).unwrap();
                let tail = update.captured.pop().unwrap();
                assert!(nvn.execute_command(&update, &mut core).is_err());
                assert!(core.memory.equals(dest + 5, &[0x55; 9]).unwrap());
                update.captured.push(tail);
                update.x[1] = u64::MAX;
                assert!(nvn.execute_command(&update, &mut core).is_err());
            }
        }
    }

    #[test]
    #[ignore = "manual deferred texture binding benchmark"]
    fn deferred_texture_cost() {
        let base = 0x10_0000;
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x2000, READ | WRITE, STATE_NORMAL, "deferred")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut view = memory.view();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::View(&mut view),
            counter: None,
        };
        let mut nvn = Nvn {
            gpu_checked: true,
            ..Default::default()
        };
        for i in 0..64 {
            guest.memory.write_u64(base + i * 8, i + 100).unwrap();
        }
        for count in [1, 4, 8, 16, 32] {
            let mut command = Command {
                name: "nvnCommandBufferBindTexturesDeferred",
                x: [0, 1, 0, count, base, 0, 0, 0],
                v: [0; 8],
                captured: Vec::new(),
                states: Default::default(),
            };
            let start = std::time::Instant::now();
            for i in 0..32768 {
                command.x[4] = base + (i % 2) * 256;
                nvn.execute_command(&command, &mut guest).unwrap();
            }
            println!("deferred {count} ns {}", start.elapsed().as_nanos() / 32768);
            assert_eq!(
                nvn.render.bound_textures.handle(1, count - 1),
                Some(&(131 + count))
            );
        }
    }

    #[test]
    fn array_bindings_read_all_words_before_changing_slots() {
        let mut memory = Memory::new(1 << 39);
        let base = 0x10_0000;
        memory
            .map(base, 8192, READ | WRITE, STATE_NORMAL, "bindings")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let address = base + 4093;
        let handles = [0u64, 12, 13, 14];
        core.memory
            .write(address, handles.map(u64::to_le_bytes).as_flattened())
            .unwrap();
        let mut command = Command {
            name: "nvnCommandBufferBindTextures",
            x: [0, 1, 2, 4, address, 0, 0, 0],
            v: [0; 8],
            captured: Vec::new(),
            states: Default::default(),
        };
        capture(&mut command, &core).unwrap();
        core.memory.write_u64(address + 8, 99).unwrap();
        nvn.execute_command(&command, &mut core).unwrap();
        assert_eq!(nvn.render.bound_textures.handle(1, 3), Some(&12));
        assert_eq!(nvn.stage_binds.count(1), 4);
        command.captured.pop();
        assert!(nvn.execute_command(&command, &mut core).is_err());
        command.name = "nvnCommandBufferBindTexturesDeferred";
        nvn.execute_command(&command, &mut core).unwrap();
        nvn.execute_command(&command, &mut core).unwrap();
        assert_eq!(nvn.render.bound_textures.handle(1, 3), Some(&99));
        assert_eq!(nvn.stage_binds.count(1), 5);
        command.x[4] = base + 8192 - 24;
        assert!(nvn.execute_command(&command, &mut core).is_err());
        assert_eq!(
            nvn.render.bound_textures.handles(1).collect::<Vec<_>>(),
            [0, 99, 13, 14]
        );
        assert_eq!(nvn.stage_binds.count(1), 5);
        command.x[3] = 0;
        command.x[4] = u64::MAX;
        nvn.execute_command(&command, &mut core).unwrap();

        // Two words per buffer. The last pair ends exactly at the mapping boundary.
        command.name = "nvnCommandBufferBindStorageBuffersDeferred";
        command.x[3] = 33;
        command.x[4] = base + 8192 - 512;
        core.memory.write_u64(base + 8192 - 16, 0x1234).unwrap();
        core.memory.write_u64(base + 8192 - 8, 0x56).unwrap();
        nvn.execute_command(&command, &mut core).unwrap();
        assert_eq!(
            nvn.render.bound_storage.get(1, 33).unwrap().x[3..5],
            [0x1234, 0x56]
        );
        assert!(nvn.render.bound_storage.get(1, 34).is_none());
        command.x[2] = u64::MAX;
        assert!(nvn.execute_command(&command, &mut core).is_err());
    }

    #[test]
    fn resource_slots_track_sparse_single_plural_and_deferred_binds() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x10_0000, 0x10_0000, READ | WRITE, STATE_NORMAL, "test")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        guest.memory.write_u64(0x10_0000, 9001).unwrap();
        guest.memory.write_u64(0x10_0010, 0x2340).unwrap();
        guest.memory.write_u64(0x10_0018, 0x100).unwrap();
        let mut nvn = Nvn::default();
        for (name, x, captured) in [
            (
                "nvnCommandBufferBindTexture",
                [0, 1, 3, 4001, 0, 0, 0, 0],
                Vec::new(),
            ),
            (
                "nvnCommandBufferBindTextures",
                [0, 1, 127, 2, 0, 0, 0, 0],
                vec![4002, 4003],
            ),
            (
                "nvnCommandBufferBindTexturesDeferred",
                [0, 7, 3, 1, 0x10_0000, 0, 0, 0],
                Vec::new(),
            ),
            (
                "nvnCommandBufferBindTexture",
                [0, 1, 3, 0, 0, 0, 0, 0],
                Vec::new(),
            ),
            (
                "nvnCommandBufferBindUniformBuffer",
                [0, 1, 3, 0, 0, 0, 0, 0],
                Vec::new(),
            ),
            (
                "nvnCommandBufferBindUniformBuffers",
                [0, 1, 127, 2, 0, 0, 0, 0],
                vec![0x2000, 0x180, 0x2400, 0x200],
            ),
            (
                "nvnCommandBufferBindUniformBuffersDeferred",
                [0, 5, 1, 1, 0x10_0010, 0, 0, 0],
                Vec::new(),
            ),
        ] {
            nvn.execute_command(
                &Command {
                    name,
                    x,
                    v: [0; 8],
                    captured,
                    states: StateSnapshots::default(),
                },
                &mut guest,
            )
            .unwrap();
        }
        let bindings = &nvn.render.bound_textures;
        assert_eq!(bindings.handle(1, 2), None);
        assert_eq!(bindings.handle(1, 3), Some(&0));
        assert_eq!(bindings.handle(1, 128), Some(&4003));
        assert_eq!(bindings.handles(1).collect::<Vec<_>>(), [0, 4002, 4003]);
        assert_eq!(bindings.handles(7).collect::<Vec<_>>(), [9001]);
        assert_eq!(nvn.stage_binds.count(7), 1);
        assert_eq!(nvn.stage_binds.count(8), 0);
        let uniforms = &nvn.render.bound_uniforms;
        assert!(uniforms.get(1, 2).is_none());
        assert_eq!(uniforms.get(1, 3).unwrap().x[3..5], [0, 0]);
        assert_eq!(uniforms.get(1, 128).unwrap().x[3..5], [0x2400, 0x200]);
        assert_eq!(uniforms.get(5, 1).unwrap().x[3..5], [0x2340, 0x100]);
        let named: Vec<_> = nvn
            .render
            .named_uniform_bindings()
            .map(|(key, _)| key)
            .collect();
        assert!(named.contains(&"BindUniformBuffer/1/128"));
        assert!(named.contains(&"BindUniformBuffer/5/1"));
    }

    #[test]
    fn texture_changes_are_independent_across_stage_boundaries() {
        let mut nvn = Nvn::default();
        for stage in [0, 7, 8, u64::MAX] {
            assert_eq!(nvn.stage_binds.count(stage), 0);
            nvn.bind_texture(stage, 0, [12, 0, 0]);
            nvn.bind_texture(stage, 0, [12, 1, 2]);
        }
        nvn.bind_texture(8, 0, [0, 0, 0]);
        assert_eq!(
            [0, 7, 8, u64::MAX].map(|stage| nvn.stage_binds.count(stage)),
            [1, 1, 2, 1]
        );
    }

    #[test]
    fn compact_bindings_keep_dump_arguments_and_track_only_changed_handles() {
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        for (name, handle, trailing) in [
            ("nvnCommandBufferBindTexture", 91, 33),
            ("BindTexture", 91, 44),
            ("BindTexture", 0, 55),
            ("BindUniformBuffer", 512, 66),
            ("BindStorageBuffer", 768, 77),
        ] {
            nvn.execute_command(
                &Command {
                    name,
                    x: [2, 9, 128, handle, 24, trailing, 0, 0],
                    v: [0; 8],
                    captured: Vec::new(),
                    states: StateSnapshots::default(),
                },
                &mut guest,
            )
            .unwrap();
        }
        assert_eq!(nvn.stage_binds.count(9), 2);
        let mut named: Vec<_> = nvn
            .render
            .named_bindings()
            .map(|(name, args)| (name, args.x[1..6].to_vec()))
            .collect();
        named.sort_unstable();
        assert_eq!(
            named,
            [
                ("BindStorageBuffer/9/128", vec![9, 128, 768, 24, 77]),
                ("BindTexture/9/128", vec![9, 128, 0, 24, 55]),
                ("BindUniformBuffer/9/128", vec![9, 128, 512, 24, 66]),
            ]
        );
    }

    #[test]
    fn storage_slot_index_tracks_single_and_plural_binds() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x10_0000, 0x10_0000, READ | WRITE, STATE_NORMAL, "test")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        guest.memory.write(0x10_0000, &[0; 16]).unwrap();
        let mut nvn = Nvn::default();
        for (name, x, captured) in [
            (
                "nvnCommandBufferBindStorageBuffer",
                [0, 1, 3, 0x1000, 0x100, 0, 0, 0],
                Vec::new(),
            ),
            (
                "nvnCommandBufferBindStorageBuffers",
                [0, 1, 14, 3, 0, 0, 0, 0],
                vec![0x1100, 0x100, 0x1200, 0x100, 0x1300, 0x100],
            ),
            (
                "nvnCommandBufferBindStorageBuffersDeferred",
                [0, 7, 2, 1, 0x10_0000, 0, 0, 0],
                Vec::new(),
            ),
        ] {
            nvn.execute_command(
                &Command {
                    name,
                    x,
                    v: [0; 8],
                    captured,
                    states: StateSnapshots::default(),
                },
                &mut guest,
            )
            .unwrap();
        }
        let entries: Vec<_> = nvn
            .render
            .storage_table(1)
            .map(|(slot, bind)| (slot, bind.x[3]))
            .collect();
        assert_eq!(entries, [(3, 0x1000), (14, 0x1100), (15, 0x1200)]);
        assert_eq!(nvn.render.bound_storage.get(1, 16).unwrap().x[3], 0x1300);
        assert_eq!(nvn.render.bound_storage.get(7, 2).unwrap().x[3..5], [0, 0]);
        assert_eq!(nvn.render.named_storage_bindings().count(), 5);
    }

    #[test]
    fn shader_code_flushes_and_registrations_refresh_bytes_past_the_prefix() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let base = 0x10_000;
        let size = 0x2000;
        memory
            .map(base, size, READ | WRITE, STATE_NORMAL, "shader pool")
            .unwrap();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let gpu = GPU_ADDRESS_BASE;
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, size, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&1)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([gpu, 0, 0, 0]));
        nvn.initialize(2, "Program", BTreeMap::new()).unwrap();
        guest
            .memory
            .write_u32(
                base + 0x300,
                (crate::sass::ALWAYS << 12) | crate::sass::opcode::EXIT,
            )
            .unwrap();
        guest
            .memory
            .write_u32(base + 0x308, crate::sass::ALWAYS << 23)
            .unwrap();
        let (first, key) = nvn.stage_code(&guest, gpu).unwrap();

        nvn.gpu_invalidate(0x5000..0x6000, None);
        let (unaffected, _) = nvn.stage_code(&guest, gpu).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &unaffected));

        let changed = base + 0x214;
        guest.memory.write(changed, &[7]).unwrap();
        let epoch = nvn.flush_epoch;
        nvn.gpu_invalidate(changed..changed + 1, None);
        assert_eq!(nvn.flush_epoch, epoch + 1);
        let (flushed, flushed_key) = nvn.stage_code(&guest, gpu).unwrap();
        assert_eq!(flushed[0x214], 7);
        assert_ne!(key, flushed_key);

        guest.memory.write(changed, &[12]).unwrap();
        guest.memory.write_u64(base + 0x1000, gpu).unwrap();
        nvn.set_program_shaders(&mut guest, 2, 1, base + 0x1000, 16)
            .unwrap();
        let (registered, registered_key) = nvn.stage_code(&guest, gpu).unwrap();
        assert_eq!(registered[0x214], 12);
        assert_ne!(flushed_key, registered_key);

        let GuestMemory::Checked(memory) = &mut guest.memory else {
            unreachable!("the fixture uses checked guest memory");
        };
        memory.set_permissions(base, 0x1000, 0).unwrap();
        let (unreadable, unreadable_key) = nvn.stage_code(&guest, gpu).unwrap();
        assert!(unreadable.is_empty());
        assert_ne!(unreadable_key, registered_key);
    }

    /// A shader pool at guest `base` (GPU `GPU_ADDRESS_BASE`) holding a
    /// program that ends at +0x308, with a version word at +0x100.
    pub(super) fn shader_pool_fixture(memory: &mut Memory, base: u64) -> Nvn {
        let size = 0x2000;
        memory
            .map(base, size, READ | WRITE, STATE_NORMAL, "shader pool")
            .unwrap();
        let mut nvn = Nvn::default();
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, size, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&1)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([GPU_ADDRESS_BASE, 0, 0, 0]));
        let exit = (crate::sass::ALWAYS << 12) | crate::sass::opcode::EXIT;
        memory.write(base + 0x300, &exit.to_le_bytes()).unwrap();
        memory
            .write(base + 0x308, &(crate::sass::ALWAYS << 23).to_le_bytes())
            .unwrap();
        nvn
    }

    fn version_of(code: &[u8]) -> u32 {
        u32::from_le_bytes(code[0x100..0x104].try_into().unwrap())
    }

    #[test]
    fn called_path_ending_at_exit_keeps_the_whole_program_in_the_key() {
        use crate::sass::{ALWAYS, opcode::CALL};
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let base = 0x10_000;
        let nvn = shader_pool_fixture(&mut memory, base);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        guest.memory.write_u32(base, (ALWAYS << 12) | CALL).unwrap();
        guest.memory.write_u32(base + 4, 0x270).unwrap();
        let (first, key) = nvn.stage_code(&guest, GPU_ADDRESS_BASE).unwrap();
        assert_eq!(crate::sass::program_length(&first), Some(0x31));
        // Padding and adjacent programs can change independently.
        guest.memory.write(base + 0x310, &[5]).unwrap();
        let (kept, same) = nvn.stage_code(&guest, GPU_ADDRESS_BASE).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &kept));
        assert_eq!(key, same);
        // Even the final byte of the EXIT word is inside the compared range.
        guest.memory.write(base + 0x30f, &[6]).unwrap();
        let (fresh, next) = nvn.stage_code(&guest, GPU_ADDRESS_BASE).unwrap();
        assert_ne!(next, key);
        assert_eq!(fresh[0x30f], 6);
        assert_eq!(fresh[0x310], 5);

        // A plugin can see the full window, including bytes the Rust
        // translator ignores. Even a warm prefix entry must be replaced.
        let full = |guest: &Guest| {
            nvn.stage_code_window(guest, GPU_ADDRESS_BASE, true)
                .unwrap()
        };
        let (plugin, full_key) = full(&guest);
        assert_ne!(full_key, next);
        assert!(!std::sync::Arc::ptr_eq(&fresh, &plugin));
        guest.memory.write(base + 0x310, &[7]).unwrap();
        let (rewritten, changed) = full(&guest);
        assert_ne!(changed, full_key);
        assert_eq!(rewritten[0x310], 7);
    }

    #[test]
    fn shader_code_is_compared_once_per_replayed_submission() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let base = 0x10_000;
        let mut nvn = shader_pool_fixture(&mut memory, base);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let gpu = GPU_ADDRESS_BASE;
        guest.memory.write_u32(base + 0x100, 1).unwrap();
        nvn.replayed_submission = 1;
        let (first, key) = nvn.stage_code(&guest, gpu).unwrap();
        assert_eq!(version_of(&first), 1);

        // Written after submission 1 began replaying: not ordered with its
        // work, so its later lookups keep what it first compared.
        guest.memory.write_u32(base + 0x100, 2).unwrap();
        let (same, same_key) = nvn.stage_code(&guest, gpu).unwrap();
        assert!(std::sync::Arc::ptr_eq(&first, &same));
        assert_eq!(same_key, key);

        // The next submission compares again and reads the new bytes.
        nvn.replayed_submission = 2;
        let (second, second_key) = nvn.stage_code(&guest, gpu).unwrap();
        assert_eq!(version_of(&second), 2);
        assert_ne!(second_key, key);

        // A flush over the window during a submission drops it at once.
        guest.memory.write_u32(base + 0x100, 3).unwrap();
        nvn.gpu_invalidate(base + 0x100..base + 0x104, None);
        let (flushed, _) = nvn.stage_code(&guest, gpu).unwrap();
        assert_eq!(version_of(&flushed), 3);

        // Outside a list's replay every lookup compares.
        nvn.replayed_submission = 0;
        guest.memory.write_u32(base + 0x100, 4).unwrap();
        assert_eq!(version_of(&nvn.stage_code(&guest, gpu).unwrap().0), 4);
        guest.memory.write_u32(base + 0x100, 5).unwrap();
        assert_eq!(version_of(&nvn.stage_code(&guest, gpu).unwrap().0), 5);
        // ... and leaves nothing a later submission could reuse unchecked.
        nvn.replayed_submission = 3;
        guest.memory.write_u32(base + 0x100, 6).unwrap();
        assert_eq!(version_of(&nvn.stage_code(&guest, gpu).unwrap().0), 6);
    }

    #[test]
    fn submissions_see_every_shader_write_made_before_them_under_concurrent_writes() {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::sync::mpsc::sync_channel;

        const SUBMISSIONS: u32 = 2000;
        const WRITES_PER_BATCH: u32 = 16;
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let base = 0x10_000;
        let mut nvn = shader_pool_fixture(&mut memory, base);
        let gpu = GPU_ADDRESS_BASE;
        let mut writer = memory.view();
        let mut reader = memory.view();
        // The writer stores versions 1, 2, ... and publishes each after its
        // store, as a guest thread writes code and then submits work.
        let published = AtomicU32::new(0);
        std::thread::scope(|scope| {
            // The reader can finish before a newly spawned writer runs.
            // Wait for a batch after each first lookup so the reader
            // cannot outrun the writer. The next batch races with lookups as
            // before. Dropping the receiver on a failed assertion also
            // releases the writer before the scope joins it.
            let (progress, next) = sync_channel(0);
            let published = &published;
            scope.spawn(move || {
                for version in 1..=SUBMISSIONS * WRITES_PER_BATCH {
                    writer.write_u32(base + 0x100, version).unwrap();
                    published.store(version, Ordering::Release);
                    if version.is_multiple_of(WRITES_PER_BATCH) && progress.send(()).is_err() {
                        break;
                    }
                }
            });
            let guest = Guest {
                cpu: &mut cpu,
                memory: GuestMemory::View(&mut reader),
                counter: Some(0),
            };
            let mut seen = 0;
            for submission in 1..=SUBMISSIONS {
                let submitted = published.load(Ordering::Acquire);
                nvn.replayed_submission = u64::from(submission);
                let (first, key) = nvn.stage_code(&guest, gpu).unwrap();
                // Everything written before the submission is visible.
                assert!(version_of(&first) >= submitted);
                assert!(version_of(&first) >= seen);
                seen = version_of(&first);
                next.recv().unwrap();
                // The submission's lookups agree with each other while the
                // writer keeps going.
                for _ in 0..4 {
                    let (again, again_key) = nvn.stage_code(&guest, gpu).unwrap();
                    assert!(std::sync::Arc::ptr_eq(&first, &again));
                    assert_eq!(again_key, key);
                }
            }
            assert!(seen >= (SUBMISSIONS - 1) * WRITES_PER_BATCH);
        });
    }

    #[test]
    fn shader_code_rewritten_past_the_prefix_is_read_again() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let base = 0x10_000;
        let size = 0x2000;
        memory
            .map(base, size, READ | WRITE, STATE_NORMAL, "shader pool")
            .unwrap();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let gpu = GPU_ADDRESS_BASE;
        let args = |x| Args {
            x,
            ..Args::default()
        };
        nvn.initialize(
            1,
            "MemoryPool",
            BTreeMap::from([("Storage".into(), args([base, size, 0, 0]))]),
        )
        .unwrap();
        nvn.objects
            .get_mut(&1)
            .unwrap()
            .state
            .insert("GpuAddress".into(), args([gpu, 0, 0, 0]));
        guest
            .memory
            .write_u32(
                base + 0x300,
                (crate::sass::ALWAYS << 12) | crate::sass::opcode::EXIT,
            )
            .unwrap();
        guest
            .memory
            .write_u32(base + 0x308, crate::sass::ALWAYS << 23)
            .unwrap();
        let (first, key) = nvn.stage_code(&guest, gpu).unwrap();
        assert!(!nvn.stage_code_changed(&guest, gpu, &first));

        // An instruction rewritten past the first 512 bytes, still a whole
        // program, with no flush or SetShaders: the next lookup reads it.
        let nop = (crate::sass::ALWAYS << 12) | 0x918;
        guest.memory.write_u32(base + 0x250, nop).unwrap();
        let (rewritten, rewritten_key) = nvn.stage_code(&guest, gpu).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&first, &rewritten));
        assert_eq!(rewritten[0x250..0x254], nop.to_le_bytes());
        assert_ne!(rewritten_key, key);
        assert_eq!(
            crate::sass::program_length(&rewritten),
            crate::sass::program_length(&first)
        );

        // Bytes after the program are not part of its identity: the cached
        // window stays (`stage_code_changed` still compares all of it).
        guest.memory.write(base + 0x400, &[5]).unwrap();
        let (kept, kept_key) = nvn.stage_code(&guest, gpu).unwrap();
        assert!(std::sync::Arc::ptr_eq(&rewritten, &kept));
        assert_eq!(kept_key, rewritten_key);
        assert!(nvn.stage_code_changed(&guest, gpu, &kept));
        let (fresh, fresh_key) = nvn.stage_code(&guest, gpu).unwrap();
        assert_eq!(fresh[0x400], 5);
        assert_eq!(fresh_key, rewritten_key);

        let GuestMemory::Checked(memory) = &mut guest.memory else {
            unreachable!("the fixture uses checked guest memory");
        };
        memory.set_permissions(base + 0x1000, 0x1000, 0).unwrap();
        assert!(nvn.stage_code_changed(&guest, gpu, &fresh));
        let (clipped, clipped_key) = nvn.stage_code(&guest, gpu).unwrap();
        assert_eq!(clipped.as_slice(), &fresh[..0x1000]);
        assert_eq!(clipped_key, fresh_key);
        assert!(!nvn.stage_code_changed(&guest, gpu, &clipped));
    }

    #[test]
    fn shader_prefix_keeps_every_readable_byte_before_a_gap() {
        let base = 0x10_000;
        let offset = 0x0e88;
        let expected = [0x71; 0x178];
        let mut memory = Memory::new(1 << 39);
        memory
            .map(base, 0x1000, READ | WRITE, STATE_NORMAL, "shader prefix")
            .unwrap();
        memory.write(base + offset, &expected).unwrap();
        let mut cpu = Cpu::default();
        let guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        assert_eq!(read_prefix(&guest, base + offset, 0x400), expected);
    }

    #[test]
    #[ignore = "manual render queue switching benchmark"]
    fn render_queue_switch_cost() {
        let mut nvn = Nvn::default();
        nvn.gpu_checked = true;
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        for queue in 1..=4 {
            nvn.switch_render_queue(queue, &mut guest).unwrap();
            nvn.render.colors = vec![queue];
        }
        println!("render state bytes {}", size_of::<RenderState>());
        for pass in 0..10 {
            let mut sum = 0;
            let start = std::time::Instant::now();
            for i in 0..100_000 {
                let queue = std::hint::black_box(1 + i % 4);
                nvn.switch_render_queue(queue, &mut guest).unwrap();
                sum += nvn.render.colors[0];
            }
            let elapsed = start.elapsed();
            assert_eq!(sum, 250_000);
            if pass != 0 {
                println!("ns/switch {:.2}", elapsed.as_secs_f64() * 10_000.0);
            }
        }
    }

    #[test]
    fn draw_depth_mode_follows_the_replay_queue_device() {
        let mut nvn = Nvn::default();
        for address in [0x1000, 0x2000] {
            nvn.initialize(address, "Device", BTreeMap::new()).unwrap();
        }
        nvn.objects.get_mut(&0x2000).unwrap().state.insert(
            "DepthMode".into(),
            Args {
                x: [1, 0, 0, 0],
                ..Default::default()
            },
        );
        for (queue, device) in [(0x3000, 0x1000), (0x4000, 0x2000)] {
            nvn.initialize(
                queue,
                "Queue",
                BTreeMap::from([(
                    "Device".into(),
                    Args {
                        x: [device, 0, 0, 0],
                        ..Default::default()
                    },
                )]),
            )
            .unwrap();
        }
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        assert_eq!(nvn.depth_mode(), 0);
        nvn.switch_render_queue(0x4000, &mut guest).unwrap();
        assert_eq!(nvn.depth_mode(), 1);
        nvn.switch_render_queue(0x3000, &mut guest).unwrap();
        assert_eq!(nvn.depth_mode(), 0);
    }

    #[test]
    fn replay_handover_minimum_keeps_the_idle_limit_and_makes_progress() {
        use std::sync::atomic::AtomicUsize;
        let waiting = AtomicUsize::new(1);
        let idle = AtomicUsize::new(0);
        for (minimum, expected) in [(0, 1), (8, 8), (24, 24), (96, 96), (u32::MAX, 96)] {
            let mut budget = ReplayBudget::new(96, true).with_handover_after(minimum);
            for _ in 0..expected {
                assert!(budget.take(&waiting));
            }
            assert!(!budget.take(&waiting));
            for _ in expected..96 {
                assert!(budget.take(&idle));
            }
            assert!(!budget.take(&idle));
        }
    }

    #[test]
    fn replay_handover_respects_waiters_and_rounds_up_the_first_quarter() {
        use std::sync::atomic::AtomicUsize;
        let waiting = AtomicUsize::new(1);
        let idle = AtomicUsize::new(0);
        for commands in [1, 2, 3, 4, 5, 48, 95, 96, 97] {
            let mut budget = ReplayBudget::new(commands, true);
            for _ in 0..commands.div_ceil(4) {
                assert!(budget.take(&waiting));
            }
            assert!(!budget.take(&waiting));
            for _ in commands.div_ceil(4)..commands {
                assert!(budget.take(&idle));
            }
            assert!(!budget.take(&idle));

            let mut full = ReplayBudget::new(commands, false);
            for _ in 0..commands {
                assert!(full.take(&waiting));
            }
            assert!(!full.take(&waiting));
        }
        let mut large = ReplayBudget::new(u32::MAX, true);
        large.remaining = 0xc000_0000;
        assert!(large.take(&waiting));
        assert!(!large.take(&waiting));
    }

    #[test]
    #[ignore = "manual queue replay benchmark with captured colors"]
    fn replay_blend_color_cost() {
        let lists = (0..512)
            .map(|list| {
                std::sync::Arc::new(
                    (0..128)
                        .map(|i| {
                            let n = list * 128 + i;
                            Command {
                                name: "nvnCommandBufferSetBlendColor",
                                x: [0, n * 16, 0, 0, 0, 0, 0, 0],
                                v: [0; 8],
                                captured: vec![n, n + 1, n + 2, n + 3],
                                states: StateSnapshots::default(),
                            }
                        })
                        .collect(),
                )
            })
            .collect();
        measure_lists(lists, |nvn| {
            let color = &nvn.render.state["SetBlendColor"];
            assert_eq!(color.x[1], 65535 * 16);
            assert_eq!(color.captured, [65535, 65536, 65537, 65538]);
        });
    }

    #[test]
    #[ignore = "manual queue replay benchmark"]
    fn replay_binding_cost() {
        measure_binding_replay(false, false);
    }

    #[test]
    #[ignore = "manual queue replay benchmark with vertex buffers"]
    fn replay_vertex_binding_cost() {
        measure_binding_replay(true, false);
    }

    #[test]
    #[ignore = "manual queue replay benchmark with program changes"]
    fn replay_program_binding_cost() {
        measure_binding_replay(false, true);
    }

    #[test]
    #[ignore = "manual packed raster state replay benchmark"]
    fn packed_raster_binding_cost() {
        let states = [
            (
                "BindDepthStencilState",
                PackedState::DepthStencil,
                0x1118_1118_0000_0022,
            ),
            ("BindBlendState", PackedState::Blend, 0x0102_0102_110c_0000),
            ("BindColorState", PackedState::Color, 0x0003_0100),
            (
                "BindChannelMaskState",
                PackedState::ChannelMask,
                0xffff_ffff,
            ),
            ("BindPolygonState", PackedState::Polygon, 0x14),
        ];
        let mut commands = Vec::new();
        for i in 0..128 {
            for (name, kind, bits) in states {
                let change = match kind {
                    PackedState::Blend => 1 << 24,
                    PackedState::Color => 1 << 8,
                    _ => 1,
                };
                commands.push(Command {
                    name,
                    x: [i; 8],
                    v: [0; 8],
                    captured: Vec::new(),
                    states: packed_state_snapshot(bits ^ ((i & 1) * change), kind),
                });
            }
        }
        let list = std::sync::Arc::new(commands);
        measure_lists(vec![list.clone(); 100], |nvn| {
            for command in list.iter().rev().take(5) {
                let key = match command.name {
                    "BindBlendState" => "BindBlendState/0",
                    key => key,
                };
                let saved = &nvn.render.state[key];
                assert!(saved.states.ptr_eq(&command.states));
                assert_eq!(saved.x, command.x);
            }
        });
    }

    #[test]
    #[ignore = "manual state snapshot replay benchmark"]
    fn snapshot_binding_cost() {
        let names = [
            "nvnCommandBufferBindVertexAttribState",
            "nvnCommandBufferBindVertexStreamState",
            "nvnCommandBufferBindColorState",
            "nvnCommandBufferBindChannelMaskState",
            "nvnCommandBufferBindDepthStencilState",
            "nvnCommandBufferBindBlendState",
            "nvnCommandBufferBindPolygonState",
            "nvnCommandBufferBindMultisampleState",
        ];
        for repeats in [1, 2, 8192] {
            let mut lists = Vec::new();
            let mut snapshots: [StateSnapshots; 8] = Default::default();
            for list in 0..512 {
                let mut commands = Vec::new();
                for group in 0..16 {
                    let n = list * 16 + group;
                    for (index, name) in names.iter().enumerate() {
                        if n % repeats == 0 {
                            snapshots[index] = vec![BTreeMap::new()].into();
                        }
                        commands.push(Command {
                            name,
                            x: [n; 8],
                            v: [n; 8],
                            captured: Vec::new(),
                            states: snapshots[index].clone(),
                        });
                    }
                }
                lists.push(std::sync::Arc::new(commands));
            }
            measure_lists(lists, |nvn| {
                for (name, snapshot) in names.iter().zip(&snapshots) {
                    let rest = without_prefix(name, "nvnCommandBuffer");
                    let key = if rest == "BindBlendState" {
                        "BindBlendState/0"
                    } else {
                        rest
                    };
                    let latest = &nvn.render.state[key];
                    assert!(latest.states.ptr_eq(snapshot));
                    assert_eq!(latest.x, [8191; 8]);
                    assert_eq!(latest.v, [8191; 8]);
                }
            });
        }
    }

    #[test]
    #[ignore = "manual mixed binding and state replay benchmark"]
    fn replay_mixed_binding_cost() {
        let names = [
            "nvnCommandBufferBindProgram",
            "nvnCommandBufferBindVertexAttribState",
            "nvnCommandBufferBindVertexStreamState",
            "nvnCommandBufferBindVertexBuffer",
            "nvnCommandBufferBindUniformBuffer",
            "nvnCommandBufferBindStorageBuffer",
            "nvnCommandBufferBindTexture",
            "nvnCommandBufferBindColorState",
            "nvnCommandBufferBindChannelMaskState",
            "nvnCommandBufferBindDepthStencilState",
            "nvnCommandBufferBindBlendState",
            "nvnCommandBufferBindPolygonState",
            "nvnCommandBufferBindUniformBuffer",
            "nvnCommandBufferBindTexture",
            "nvnCommandBufferBindTexture",
            "nvnCommandBufferSetScissor",
        ];
        let lists: Vec<std::sync::Arc<Vec<Command>>> = (0..512)
            .map(|list| {
                std::sync::Arc::new(
                    (0..128)
                        .map(|i| {
                            let name = names[i % names.len()];
                            let n = (list * 128 + i) as u64;
                            Command {
                                name,
                                x: if i % names.len() == 0 {
                                    [0, n + 1, 3, 0, 0, 0, 0, 0]
                                } else {
                                    [0, 1, (i / 16) as u64, n, 16, 0, 0, 0]
                                },
                                v: [0; 8],
                                captured: Vec::new(),
                                states: if name.ends_with("State") {
                                    vec![BTreeMap::new()].into()
                                } else {
                                    StateSnapshots::default()
                                },
                            }
                        })
                        .collect(),
                )
            })
            .collect();
        let last = lists.last().unwrap().clone();
        measure_lists(lists, |nvn| {
            assert_eq!(nvn.render.program(0), Some(65521));
            assert_eq!(nvn.render.program(1), Some(65521));
            assert_eq!(nvn.render.bound_storage.get(1, 7).unwrap().x[3], 65525);
            assert_eq!(nvn.render.bound_uniforms.get(1, 7).unwrap().x[3], 65532);
            assert_eq!(nvn.render.bound_textures.get(1, 7), Some(&[65534, 16, 0]));
            assert_eq!(nvn.render.scissor, Some([1, 7, 65535, 16]));
            for command in &last[112..] {
                if command.name.ends_with("State") {
                    let key = without_prefix(command.name, "nvnCommandBuffer");
                    let key = if key == "BindBlendState" {
                        "BindBlendState/0"
                    } else {
                        key
                    };
                    assert!(nvn.render.state[key].states.ptr_eq(&command.states));
                }
            }
        });
    }

    fn measure_binding_replay(vertices: bool, programs: bool) {
        let lists: Vec<std::sync::Arc<Vec<Command>>> = (0..512)
            .map(|list| {
                std::sync::Arc::new(
                    (0..128)
                        .map(|i| Command {
                            name: match i % 8 {
                                0 if programs && i % 32 == 0 => "nvnCommandBufferBindProgram",
                                5 if vertices => "nvnCommandBufferBindVertexBuffer",
                                0 | 3 | 5 => "nvnCommandBufferBindTexture",
                                1 | 2 | 6 => "nvnCommandBufferBindUniformBuffer",
                                4 => "nvnCommandBufferBindStorageBuffer",
                                _ => "nvnCommandBufferSetScissor",
                            },
                            x: if programs && i % 32 == 0 {
                                [
                                    1,
                                    list * 128 + i + 1,
                                    [0xff, 0xdf, 3, 2][i as usize / 32],
                                    0,
                                    0,
                                    0,
                                    0,
                                    0,
                                ]
                            } else {
                                [0, list % 6, i / 8, list * 128 + i, 16, 0, 0, 0]
                            },
                            v: [0; 8],
                            captured: Vec::new(),
                            states: Default::default(),
                        })
                        .collect(),
                )
            })
            .collect();
        measure_lists(lists, |nvn| {
            assert_eq!(nvn.render.scissor, Some([1, 15, 65535, 16]));
            let texture = if vertices { 65531 } else { 65533 };
            assert_eq!(
                nvn.render.bound_textures.get(1, 15),
                Some(&[texture, 16, 0])
            );
            if programs {
                for (bit, program) in [(0, 65473), (1, 65505), (5, 65409), (7, 65441)] {
                    assert_eq!(nvn.render.program(bit), Some(program));
                }
            }
            if vertices {
                let (_, bind) = nvn
                    .render
                    .named_bindings()
                    .find(|(name, _)| *name == "BindVertexBuffer/1")
                    .unwrap();
                assert_eq!(bind.x, [0, 1, 15, 65533, 16, 0]);
            }
            assert_eq!(nvn.render.bound_uniforms.get(1, 15).unwrap().x[3], 65534);
            assert_eq!(nvn.render.bound_storage.get(1, 15).unwrap().x[3], 65532);
        });
    }

    fn measure_lists(lists: Vec<std::sync::Arc<Vec<Command>>>, check: impl Fn(&Nvn)) {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        for pass in 0..13 {
            let work = nvn.pending.entry(1).or_default();
            for (i, commands) in lists.iter().enumerate() {
                work.push_back(QueueItem::List {
                    commands: commands.clone(),
                    next: 0,
                    descriptor_epoch: i as u64 / 16,
                    submission: i as u64 + 1,
                });
            }
            let start = std::time::Instant::now();
            loop {
                nvn.replay_budget = Some(ReplayBudget::new(96, false));
                nvn.pump_queues(&mut guest).unwrap();
                if !nvn.replay_paused() {
                    break;
                }
            }
            let elapsed = start.elapsed();
            check(&nvn);
            if pass > 2 {
                println!("replay ns {}", elapsed.as_nanos());
            }
        }
    }

    #[test]
    fn replay_keeps_the_queue_on_a_blocked_wait_and_an_error() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let sync = 42;
        nvn.pending.insert(1, [QueueItem::WaitSync { sync }].into());
        // Missing fence is a trap. A fence behind the wait is blocked
        // until forced. Neither result may consume the wait.
        assert!(nvn.run_queue(1, &mut guest, false).is_err());
        assert!(matches!(
            nvn.pending[&1].front(),
            Some(QueueItem::WaitSync { .. })
        ));
        nvn.pending
            .get_mut(&1)
            .unwrap()
            .push_back(QueueItem::Fence {
                sync,
                args: Args::default(),
            });
        assert!(!nvn.run_queue(1, &mut guest, false).unwrap());
        assert_eq!(nvn.pending[&1].len(), 2);
        assert!(nvn.run_queue(1, &mut guest, true).unwrap());
        assert!(nvn.pending[&1].is_empty());
        assert!(read_shared(&nvn.registry).signaled.contains_key(&sync));
    }

    #[test]
    fn replay_applies_state_changes_one_budget_unit_at_a_time() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let names = [
            "nvnCommandBufferBindVertexStreamState",
            "nvnCommandBufferBindColorState",
            "nvnCommandBufferBindVertexStreamState",
            "nvnCommandBufferBindColorState",
        ];
        let commands = std::sync::Arc::new(
            names
                .into_iter()
                .enumerate()
                .map(|(i, name)| Command {
                    name,
                    x: [i as u64; 8],
                    v: [10 + i as u64; 8],
                    captured: if i < 2 { vec![42] } else { Vec::new() },
                    states: vec![BTreeMap::new()].into(),
                })
                .collect::<Vec<_>>(),
        );
        nvn.pending
            .entry(1)
            .or_default()
            .push_back(QueueItem::List {
                commands: commands.clone(),
                next: 0,
                descriptor_epoch: 5,
                submission: 1,
            });
        for (i, command) in commands.iter().enumerate() {
            nvn.replay_budget = Some(ReplayBudget::new(1, false));
            nvn.pump_queues(&mut guest).unwrap();
            let key = without_prefix(command.name, "nvnCommandBuffer");
            let saved = &nvn.render.state[key];
            assert_eq!(
                (saved.name, saved.x, saved.v),
                (command.name, command.x, command.v)
            );
            assert_eq!(saved.captured, command.captured);
            assert!(saved.states.ptr_eq(&command.states));
            assert_eq!(nvn.render.descriptor_epoch, Some(5));
            assert_eq!(nvn.replay_paused(), i + 1 != commands.len());
        }
        assert!(nvn.pending.is_empty());
    }

    #[test]
    fn replay_resumes_mixed_bindings_and_scissor_in_order_across_budgets() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let commands = [
            "nvnCommandBufferBindTexture",
            "BindUniformBuffer",
            "BindTexture",
            "nvnCommandBufferSetScissor",
            "BindStorageBuffer",
        ]
        .into_iter()
        .enumerate()
        .map(|(i, name)| Command {
            name,
            x: [0, 1, 2, 30 + i as u64, 4, 5, 6, 7],
            v: [0; 8],
            captured: Vec::new(),
            states: Default::default(),
        })
        .collect();
        nvn.pending.insert(
            1,
            [QueueItem::List {
                commands: std::sync::Arc::new(commands),
                next: 0,
                descriptor_epoch: 7,
                submission: 3,
            }]
            .into(),
        );
        for (handle, scissor, paused) in [
            (30, None, true),
            (32, Some([1, 2, 33, 4]), true),
            (32, Some([1, 2, 33, 4]), false),
        ] {
            nvn.replay_budget = Some(ReplayBudget::new(2, false));
            nvn.pump_queues(&mut guest).unwrap();
            assert_eq!(nvn.render.bound_textures.get(1, 2), Some(&[handle, 4, 5]));
            assert_eq!(nvn.render.scissor, scissor);
            assert_eq!(nvn.replay_paused(), paused);
            assert_eq!(nvn.render.descriptor_epoch, Some(7));
            assert_eq!(
                nvn.render.bound_uniforms.get(1, 2).unwrap().x,
                [0, 1, 2, 31, 4, 5]
            );
            assert_eq!(nvn.render.bound_storage.get(1, 2).is_none(), paused);
        }
        assert_eq!(
            nvn.render.bound_storage.get(1, 2).unwrap().x,
            [0, 1, 2, 34, 4, 5]
        );
        assert_eq!(nvn.stage_binds.count(1), 2);
        assert!(nvn.pending.is_empty());
    }

    #[test]
    fn replay_budget_counts_commands_across_empty_and_finished_lists() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let list = |left: Option<u64>| QueueItem::List {
            commands: std::sync::Arc::new(
                left.into_iter()
                    .map(|x| Command {
                        name: "nvnCommandBufferSetScissor",
                        x: [0, x, 2, 3, 4, 0, 0, 0],
                        v: [0; 8],
                        captured: Vec::new(),
                        states: Default::default(),
                    })
                    .collect(),
            ),
            next: 0,
            descriptor_epoch: 0,
            submission: 0,
        };
        nvn.pending.insert(
            1,
            [
                list(None),
                list(Some(11)),
                list(None),
                list(Some(22)),
                list(None),
            ]
            .into(),
        );
        nvn.replay_budget = Some(ReplayBudget::new(1, true));
        nvn.pump_queues(&mut guest).unwrap();
        assert_eq!(nvn.render.scissor, Some([11, 2, 3, 4]));
        assert!(nvn.replay_paused());
        nvn.replay_budget = Some(ReplayBudget::new(1, true));
        nvn.pump_queues(&mut guest).unwrap();
        assert_eq!(nvn.render.scissor, Some([22, 2, 3, 4]));
        assert!(!nvn.replay_paused());
        assert!(nvn.pending.is_empty());
    }

    #[test]
    fn replay_leaves_pending_live_work_and_render_state_in_place() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        nvn.render_queue = Some(1);
        nvn.render.colors = vec![3];
        nvn.replay_budget = Some(ReplayBudget::new(7, true));
        nvn.pending
            .entry(1)
            .or_default()
            .push_back(QueueItem::Fence {
                sync: 0x1000,
                args: Args::default(),
            });
        let capture = FrameCapture {
            render_queue: Some(2),
            render: RenderState::default(),
            queue_render: HashMap::default(),
            oldest_descriptor_epoch: 0,
            commands: vec![(
                Some(2),
                0,
                Command {
                    name: "nvnCommandBufferSetScissor",
                    x: [0, 1, 2, 3, 4, 0, 0, 0],
                    v: [0; 8],
                    captured: Vec::new(),
                    states: StateSnapshots::default(),
                },
            )],
        };
        for _ in 0..2 {
            nvn.replay_frame_commands(&capture, &mut guest).unwrap();
            assert_eq!(nvn.render_queue, Some(1));
            assert_eq!(nvn.render.colors, [3]);
            assert!(nvn.render.scissor.is_none());
            assert_eq!(nvn.replay_budget, Some(ReplayBudget::new(7, true)));
            assert!(matches!(
                nvn.pending[&1].front(),
                Some(QueueItem::Fence { sync: 0x1000, .. })
            ));
            assert!(!read_shared(&nvn.registry).signaled.contains_key(&0x1000));
        }
    }

    #[test]
    fn a_second_begin_preserves_the_active_recording() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "test")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let device = 0x1100;
        let buffer = 0x1200;
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferInitialize",
            &[buffer, device],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferAddControlMemory",
            &[buffer, 0x1600, 0x100],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferSetScissor",
            &[buffer, 11, 12, 13, 14],
        );

        guest.cpu.regs[0] = buffer;
        assert!(matches!(
            nvn.call("nvnCommandBufferBeginRecording", &mut guest),
            Err(Trap::InvalidState { message }) if message.contains("already recording")
        ));

        let handle = call(
            &mut nvn,
            &mut guest,
            "nvnCommandBufferEndRecording",
            &[buffer],
        );
        assert_eq!(handle, 0x4e56_8000_0000_1600);
        let list = nvn.lists.lock().command_lists[&handle].commands.clone();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name, "nvnCommandBufferSetScissor");
        assert_eq!(&list[0].x[1..5], &[11, 12, 13, 14]);
        assert_eq!(
            nvn.lists.lock().kept_lists_by_buffer()[0],
            (format!("{buffer:#x}"), 1, 1, 0),
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnDeviceFinalizeCommandHandle",
            &[device, handle],
        );
        assert!(!nvn.lists.lock().list_recorders.contains_key(&handle));
        assert!(nvn.lists.lock().kept_lists_by_buffer().is_empty());

        for (new_chunk, expected) in [(None, 0x1610), (Some(0x1700), 0x1700)] {
            call(
                &mut nvn,
                &mut guest,
                "nvnCommandBufferBeginRecording",
                &[buffer],
            );
            if let Some(chunk) = new_chunk {
                call(
                    &mut nvn,
                    &mut guest,
                    "nvnCommandBufferAddControlMemory",
                    &[buffer, chunk, 0x100],
                );
            }
            let handle = call(
                &mut nvn,
                &mut guest,
                "nvnCommandBufferEndRecording",
                &[buffer],
            );
            assert_eq!(handle, 0x4e56_8000_0000_0000 | expected);
        }
    }

    #[test]
    fn submitted_archived_lists_replay_and_finalize_normally() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "test")
            .unwrap();
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let device = 0x2000;
        let queue = 0x3000;
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        nvn.initialize(queue, "Queue", BTreeMap::new()).unwrap();
        let handle = 0x4e56_0000_0000_002a;
        let recorded = Command {
            name: "nvnCommandBufferSetScissor",
            x: [0, 11, 12, 13, 14, 0, 0, 0],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        nvn.lists
            .lock()
            .archived_lists
            .insert(handle, ArchivedList::pack(std::slice::from_ref(&recorded)));
        guest.memory.write_u64(0x1000, handle).unwrap();
        call(
            &mut nvn,
            &mut guest,
            "nvnQueueSubmitCommands",
            &[queue, 1, 0x1000],
        );
        assert_eq!(nvn.render.scissor, Some([11, 12, 13, 14]));
        assert_eq!(nvn.lists.lock().restored_command_lists, 1);
        assert_eq!(nvn.stale_command_submissions, 0);
        assert_eq!(nvn.lists.lock().command_list_commands, 1);

        let archived = handle + 1;
        nvn.lists
            .lock()
            .archived_lists
            .insert(archived, ArchivedList::pack(&[recorded]));
        for handle in [archived, handle] {
            call(
                &mut nvn,
                &mut guest,
                "nvnDeviceFinalizeCommandHandle",
                &[device, handle],
            );
            assert!(nvn.lists.lock().use_command_list(handle, 0).is_none());
        }
        assert_eq!(nvn.lists.lock().command_list_commands, 0);
        assert_eq!(nvn.lists.lock().command_list_use.oldest(false), None);
    }

    #[test]
    fn submitted_lists_keep_their_generation_and_nested_handles_resolve_after_a_wait() {
        for nested in [
            "nvnCommandBufferCallCommands",
            "nvnCommandBufferCopyCommands",
        ] {
            for publish in [false, true] {
                check(nested, publish);
            }
        }
        fn check(nested: &'static str, publish: bool) {
            let (direct, indirect, leaf, caller, device, pool, event) = (1, 2, 3, 4, 5, 6, 7);
            let (address, handles) = (0x1000, 0x1100);
            let mut memory = Memory::new(1 << 39);
            memory
                .map(
                    address,
                    4096,
                    READ | WRITE,
                    STATE_NORMAL,
                    "event and handles",
                )
                .unwrap();
            let mut cpu = Cpu::default();
            let mut guest = Guest {
                cpu: &mut cpu,
                memory: GuestMemory::Checked(&mut memory),
                counter: None,
            };
            let mut nvn = Nvn::default();
            for (handle, kind) in [
                (device, "Device"),
                (direct, "Queue"),
                (indirect, "Queue"),
                (leaf, "CommandBuffer"),
                (caller, "CommandBuffer"),
            ] {
                nvn.initialize(handle, kind, BTreeMap::new()).unwrap();
            }
            for (handle, kind, storage) in [
                (pool, "MemoryPool", [address, 4096, 0, 0]),
                (event, "Event", [pool, 0, 0, 0]),
            ] {
                nvn.initialize(
                    handle,
                    kind,
                    BTreeMap::from([(
                        "Storage".into(),
                        Args {
                            x: storage,
                            ..Default::default()
                        },
                    )]),
                )
                .unwrap();
            }
            let recorder = nvn.recorder();
            let record = |guest: &mut Guest, name, args: &[u64]| {
                made_free(&recorder, guest, name, args).unwrap()
            };
            let end = |nvn: &mut Nvn, guest: &mut Guest, buffer| {
                guest.cpu.regs[0] = buffer;
                let name = "nvnCommandBufferEndRecording";
                if publish {
                    assert!(recorder.record(name, guest).unwrap());
                } else {
                    assert!(nvn.call(name, guest).unwrap());
                }
                guest.cpu.regs[0]
            };
            let start = |guest: &mut Guest, buffer, control| {
                record(
                    guest,
                    "nvnCommandBufferAddControlMemory",
                    &[buffer, control, 0x100],
                );
                record(guest, "nvnCommandBufferBeginRecording", &[buffer]);
            };
            start(&mut guest, leaf, 0x2000);
            record(
                &mut guest,
                "nvnCommandBufferWaitEvent",
                &[leaf, event, 0, 1],
            );
            record(
                &mut guest,
                "nvnCommandBufferSetScissor",
                &[leaf, 11, 2, 3, 4],
            );
            let original = end(&mut nvn, &mut guest, leaf);
            guest.memory.write_u64(handles, original).unwrap();
            start(&mut guest, caller, 0x3000);
            record(
                &mut guest,
                "nvnCommandBufferWaitEvent",
                &[caller, event, 0, 1],
            );
            record(&mut guest, nested, &[caller, 1, handles]);
            let parent = end(&mut nvn, &mut guest, caller);
            guest.memory.write_u64(handles + 8, original).unwrap();
            guest.memory.write_u64(handles + 16, parent).unwrap();
            call(
                &mut nvn,
                &mut guest,
                "nvnQueueSubmitCommands",
                &[direct, 2, handles],
            );
            call(
                &mut nvn,
                &mut guest,
                "nvnQueueSubmitCommands",
                &[indirect, 1, handles + 16],
            );
            assert!(nvn.render.blocked_on_wait);
            let mut submitted = nvn.pending[&direct].iter().map(|item| match item {
                QueueItem::List { commands, .. } => commands,
                _ => panic!("expected a submitted list"),
            });
            assert!(std::sync::Arc::ptr_eq(
                submitted.next().unwrap(),
                submitted.next().unwrap()
            ));
            assert!(submitted.next().is_none());
            call(
                &mut nvn,
                &mut guest,
                "nvnDeviceFinalizeCommandHandle",
                &[device, parent],
            );

            // Replace the leaf in the exact same control bytes while both queues wait.
            start(&mut guest, leaf, 0x2000);
            record(
                &mut guest,
                "nvnCommandBufferSetScissor",
                &[leaf, 33, 2, 3, 4],
            );
            assert_eq!(end(&mut nvn, &mut guest, leaf), original);
            guest.memory.write_u32(address, 1).unwrap();
            assert!(nvn.run_queue(direct, &mut guest, false).unwrap());
            assert_eq!(nvn.render.scissor, Some([11, 2, 3, 4]));
            assert!(nvn.run_queue(indirect, &mut guest, false).unwrap());
            assert_eq!(nvn.render.scissor, Some([33, 2, 3, 4]));
            assert_eq!(nvn.stale_command_submissions, 0);
            // The removed NVN handle is stale. An arbitrary invalid handle is an error.
            call(
                &mut nvn,
                &mut guest,
                "nvnQueueSubmitCommands",
                &[direct, 1, handles + 16],
            );
            assert_eq!(nvn.stale_command_submissions, 1);
            guest.memory.write_u64(handles, 0x1234).unwrap();
            guest.cpu.regs[..3].copy_from_slice(&[direct, 1, handles]);
            assert!(
                matches!(nvn.call("nvnQueueSubmitCommands", &mut guest), Err(Trap::InvalidState { message }) if message.contains("unknown command handle 0x1234"))
            );
            assert_eq!(nvn.report()["kept_command_lists"], 1);
            nvn.reset_call_profile();
            assert_eq!(nvn.report()["kept_command_lists"], 1);
        }
    }

    #[test]
    fn called_lists_refresh_use_order_in_direct_and_queued_replay() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        for name in [
            "nvnCommandBufferCallCommands",
            "nvnCommandBufferCopyCommands",
        ] {
            let mut nvn = Nvn::default();
            let mut commands = Vec::new();
            for handle in [10, 20] {
                commands.push(handle);
                nvn.lists.lock().seed(
                    handle,
                    vec![Command {
                        name: "nvnCommandBufferSetScissor",
                        x: [0, handle, 2, 3, 4, 0, 0, 0],
                        v: [0; 8],
                        captured: Vec::new(),
                        states: StateSnapshots::default(),
                    }],
                );
            }
            let caller = Command {
                name,
                x: [0; 8],
                v: [0; 8],
                captured: commands,
                states: StateSnapshots::default(),
            };
            nvn.execute(&caller, &mut guest).unwrap();
            assert_eq!(nvn.render.scissor, Some([20, 2, 3, 4]));
            assert_eq!(nvn.lists.lock().last_used(10), 3);
            assert_eq!(nvn.lists.lock().last_used(20), 4);

            nvn.render.scissor = None;
            nvn.pending
                .entry(1)
                .or_default()
                .push_back(QueueItem::List {
                    commands: std::sync::Arc::new(vec![caller]),
                    next: 0,
                    descriptor_epoch: 0,
                    submission: 0,
                });
            nvn.run_queue(1, &mut guest, false).unwrap();
            assert_eq!(nvn.render.scissor, Some([20, 2, 3, 4]));
            assert_eq!(nvn.lists.lock().last_used(20), 5);
            assert_eq!(nvn.lists.lock().last_used(10), 6);
            assert_eq!(nvn.lists.lock().command_list_use.oldest(false), Some(20));
            assert_eq!(nvn.lists.lock().command_lists[&10].submissions, 2);
            assert_eq!(nvn.lists.lock().command_lists[&20].submissions, 2);
        }
    }

    impl CommandLists {
        fn seed(&mut self, handle: u64, commands: Vec<Command>) {
            self.remove_command_list(handle);
            self.command_list_clock += 1;
            self.command_list_commands += commands.len();
            let list = self
                .command_list_use
                .record(handle, commands, self.command_list_clock);
            self.command_lists.insert(handle, list);
        }

        fn last_used(&self, handle: u64) -> u64 {
            self.command_list_use.nodes[self.command_lists[&handle].position].clock
        }
    }

    #[test]
    #[ignore = "timing nested command list replay"]
    fn nested_list_replay_cost() {
        const LISTS: u64 = 32768;
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn::default();
        let command = |name, x, captured| Command {
            name,
            x: [0, x, 2, 3, 4, 0, 0, 0],
            v: [0; 8],
            captured,
            states: Default::default(),
        };
        {
            let mut lists = nvn.lists.lock();
            for i in 1..=LISTS {
                lists.seed(
                    i * 64,
                    vec![command("nvnCommandBufferSetScissor", i, Vec::new())],
                );
            }
        }
        // Visit every list once per pass in a fixed, non-sequential order.
        let handles = (0..LISTS)
            .map(|i| (1 + (i * 17389) % LISTS) * 64)
            .collect::<Vec<_>>();
        for width in [1, 8] {
            let caller = std::sync::Arc::new(
                handles
                    .chunks_exact(width)
                    .map(|group| {
                        command("nvnCommandBufferCallCommands", width as u64, group.to_vec())
                    })
                    .collect::<Vec<_>>(),
            );
            for pass in 0..13 {
                nvn.pending
                    .entry(1)
                    .or_default()
                    .push_back(QueueItem::List {
                        commands: caller.clone(),
                        next: 0,
                        descriptor_epoch: 7,
                        submission: 1,
                    });
                let before = nvn.lists.lock().command_list_clock;
                let start = std::time::Instant::now();
                loop {
                    nvn.replay_budget = Some(ReplayBudget::new(96, false));
                    nvn.pump_queues(&mut guest).unwrap();
                    if !nvn.replay_paused() {
                        break;
                    }
                }
                let elapsed = start.elapsed();
                assert!(nvn.pending.is_empty());
                assert_eq!(nvn.lists.lock().command_list_clock, before + LISTS);
                assert_eq!(
                    nvn.render.scissor,
                    Some([(*handles.last().unwrap() / 64) as i32, 2, 3, 4])
                );
                if pass > 2 {
                    println!("nested {width} ns {}", elapsed.as_nanos());
                }
            }
        }
    }

    #[test]
    #[ignore = "timing command list lookups"]
    fn list_touch_cost() {
        eprintln!(
            "list bytes {}, order node bytes {}",
            size_of::<super::CommandList>(),
            size_of::<super::OrderNode>()
        );
        for bits in [12, 16, 18] {
            let count = 1u64 << bits;
            let mut lists = CommandLists::default();
            for h in 0..count {
                lists.seed(h * 64, vec![]);
            }
            // Repeat the same random access pattern for each batch.
            // Use high bits so adjacent handles need not be neighbors.
            let mut x = 1_234_567u64;
            let handles: Vec<_> = (0..131_072)
                .map(|_| {
                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (x >> (64 - bits)) * 64
                })
                .collect();
            for _ in 0..9 {
                let start = std::time::Instant::now();
                for &h in &handles {
                    std::hint::black_box(lists.use_command_list(h, 0).unwrap());
                }
                eprintln!("{count} lists batch ns {}", start.elapsed().as_nanos());
            }
            assert_eq!(lists.command_list_clock, count + 9 * 131_072);
        }
    }

    #[test]
    fn command_list_order_recycles_slots_and_keeps_idle_handles() {
        let mut nvn = CommandLists::default();
        for handle in 1..=4 {
            nvn.seed(handle, vec![]);
        }
        for _ in 0..800 {
            assert!(nvn.use_command_list(2, 0).is_some());
            nvn.seed(1, vec![]);
        }
        assert_eq!(nvn.command_list_use.nodes.len(), 6);
        nvn.remove_command_list(3);
        nvn.use_command_list(2, 0).unwrap();
        for h in [4, 1, 2] {
            assert_eq!(nvn.command_list_use.oldest(false), Some(h));
            nvn.remove_command_list(h);
        }
        assert_eq!(nvn.command_list_use.oldest(false), None);
    }

    #[test]
    fn command_order_matches_clock_scan_under_mixed_churn() {
        let mut lists = CommandLists::default();
        let fixture = Command {
            name: "nvnCommandBufferSetScissor",
            x: [0; 8],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        let mut live = std::collections::BTreeMap::new();
        let mut seed = 12345u32;
        for clock in 1..=10000 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let handle = u64::from(seed >> 26);
            match (seed >> 16) % 5 {
                0 => {
                    live.remove(&handle);
                    lists.remove_command_list(handle);
                }
                1 | 2 => {
                    let entry = live.get_mut(&handle);
                    assert_eq!(lists.use_command_list(handle, 0).is_some(), entry.is_some());
                    if let Some((_, last)) = entry {
                        *last = clock;
                    }
                }
                op => {
                    let small = op == 3;
                    live.insert(handle, (small, clock));
                    lists.seed(
                        handle,
                        vec![fixture.clone(); if small { 1 } else { SMALL_COMMAND_LIST + 1 }],
                    );
                }
            }
            for prefer_large in [false, true] {
                let expected = live
                    .iter()
                    .min_by_key(|&(_, &(small, last))| (prefer_large && small, last))
                    .map(|(&h, _)| h);
                assert_eq!(lists.command_list_use.oldest(prefer_large), expected);
            }
            let order = &lists.command_list_use;
            assert_eq!(order.nodes.len(), live.len() + order.free.len() + 2);
            assert!(order.nodes.len() <= 66);
        }
    }

    #[test]
    fn command_cache_override_is_bounded() {
        for value in [None, Some("0"), Some("unlimited"), Some("1600001")] {
            assert_eq!(super::parse_command_limit(value), super::COMMAND_LIMIT);
        }
        assert_eq!(super::parse_command_limit(Some("1200000")), 1_200_000);
    }

    #[test]
    fn command_budget_archives_large_lists_without_rotating_small_lists() {
        let fixture = Command {
            name: "nvnCommandBufferSetScissor",
            x: [0, 11, 2, 3, 4, 0, 0, 0],
            v: [0; 8],
            captured: Vec::new(),
            states: StateSnapshots::default(),
        };
        let mut nvn = CommandLists::default();
        let record = |nvn: &mut CommandLists, handle, count| {
            nvn.seed(handle, vec![fixture.clone(); count]);
        };
        for handle in 1..=4 {
            record(&mut nvn, handle, 3);
        }
        record(&mut nvn, 5, SMALL_COMMAND_LIST + 1);
        nvn.trim_command_lists(12, 12, 0);
        assert_eq!(nvn.command_list_commands, 12);
        assert_eq!(nvn.command_list_clock, 5);
        assert!(nvn.archived_lists.contains_key(&5));
        assert_eq!(nvn.last_used(1), 1);

        // The small lists have exceeded the command budget by themselves.
        // A reused list gets a second chance, and the next oldest remains
        // usable through its original handle after it goes to the archive.
        nvn.command_lists.get_mut(&1).unwrap().submissions = 2;
        nvn.trim_command_lists(12, 9, 0);
        assert_eq!(nvn.command_list_commands, 9);
        assert_eq!(nvn.command_lists[&1].submissions, 1);
        assert!(nvn.archived_lists.contains_key(&2));
        let before = nvn.command_list_clock;
        let restored = nvn.use_command_list(2, 0).unwrap();
        assert_eq!(restored[0].x, fixture.x);
        assert!(!nvn.archived_lists.contains_key(&2));
        assert_eq!(nvn.command_lists[&2].submissions, 1);
        assert_eq!(nvn.last_used(2), before + 1);
        assert_eq!(nvn.command_list_commands, 12);
        let live = nvn.use_command_list(2, 0).unwrap();
        assert!(std::sync::Arc::ptr_eq(&restored, &live));
        assert_eq!(nvn.command_lists[&2].submissions, 2);
        assert_eq!(nvn.last_used(2), before + 2);
        assert_eq!(nvn.command_list_commands, 12);
        assert_eq!(nvn.restored_command_lists, 1);

        // A handle-count limit considers both queues in recency order.
        record(&mut nvn, 6, SMALL_COMMAND_LIST + 1);
        nvn.trim_command_lists(4, 100, 0);
        assert!(nvn.archived_lists.contains_key(&3));
        assert!(nvn.command_lists.contains_key(&6));
    }

    fn exercise_buffers(workers: usize, rounds: usize) {
        let nvn = Nvn::default();
        let recorder = nvn.recorder();
        let (device, pool) = (0x1100, 0x1200);
        {
            let mut registry = write_shared(&nvn.registry);
            registry.devices.insert(device);
            registry.pools.insert(
                pool,
                RegisteredPool {
                    storage: 0x8000,
                    size: 0x1000,
                    gpu: 0x4_0000,
                    flags: None,
                    buffers: Default::default(),
                },
            );
        }
        let start = std::sync::Barrier::new(workers);
        let now = std::time::Instant::now();
        std::thread::scope(|scope| {
            for worker in 0..workers {
                let recorder = &recorder;
                let start = &start;
                scope.spawn(move || {
                    let mut memory = Memory::new(1 << 32);
                    let mut cpu = Cpu::default();
                    let mut guest = Guest {
                        cpu: &mut cpu,
                        memory: GuestMemory::Checked(&mut memory),
                        counter: None,
                    };
                    let builder = 0x2000 + worker as u64 * 256;
                    let mut invoke = |name: &'static str, args: &[u64]| {
                        guest.cpu.regs[..args.len()].copy_from_slice(args);
                        assert!(recorder.front(name, &mut guest).unwrap());
                        guest.cpu.regs[0]
                    };
                    start.wait();
                    for round in 0..rounds {
                        let buffer = 0x10000 + ((round % 256 * workers + worker) * 64) as u64;
                        let offset = (round as u64 % 32) * 64;
                        invoke("nvnBufferBuilderSetDevice", &[builder, device]);
                        invoke("nvnBufferBuilderSetDefaults", &[builder]);
                        invoke("nvnBufferBuilderSetStorage", &[builder, pool, offset, 64]);
                        assert_eq!(invoke("nvnBufferInitialize", &[buffer, builder]), 1);
                        assert_eq!(invoke("nvnBufferGetAddress", &[buffer]), 0x40000 + offset);
                        invoke("nvnBufferFinalize", &[buffer]);
                    }
                });
            }
        });
        println!(
            "buffer workers {workers} ns {}",
            now.elapsed().as_nanos() / (workers * rounds) as u128
        );
        assert_eq!(read_shared(&nvn.registry).pools[&pool].buffers, 0);
    }

    #[test]
    fn concurrent_buffer_lifetimes_share_a_pool() {
        exercise_buffers(6, 512);
    }

    #[test]
    #[ignore = "timing concurrent buffer initialization and release"]
    fn buffer_registry_cost() {
        for workers in [1, 3, 6] {
            exercise_buffers(workers, 32_768);
        }
    }

    #[test]
    fn buffer_queries_keep_the_range_from_initialization() {
        let mut cpu = Cpu::default();
        let mut memory = Memory::new(1 << 39);
        let mut guest = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let (device, pool, builder, buffer) = (0x1100, 0x1200, 0x1300, 0x1400);
        {
            let mut registry = write_shared(&nvn.registry);
            registry.devices.insert(device);
            registry.pools.insert(
                pool,
                RegisteredPool {
                    storage: 0x8000,
                    size: 0x1000,
                    gpu: 0x4_0000,
                    flags: None,
                    buffers: 0,
                },
            );
        }
        call(
            &mut nvn,
            &mut guest,
            "nvnBufferBuilderSetDevice",
            &[builder, device],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnBufferBuilderSetStorage",
            &[builder, pool, 0x180, 0x100],
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut guest,
                "nvnBufferInitialize",
                &[buffer, builder]
            ),
            1
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnBufferBuilderSetStorage",
            &[builder, pool, 0x280, 0x200],
        );
        call(
            &mut nvn,
            &mut guest,
            "nvnBufferBuilderSetDefaults",
            &[builder],
        );
        {
            let bags = read_shared(nvn.bags.at(builder));
            let props = &bag_in(&bags, builder, "BufferBuilder").unwrap().props;
            assert_eq!(props.len(), 1);
            assert_eq!(props["Device"].x[0], device);
        }
        guest.cpu.regs[..2].copy_from_slice(&[buffer + 64, builder]);
        assert!(
            nvn.recorder()
                .front("nvnBufferInitialize", &mut guest)
                .is_err()
        );
        for (name, value) in [
            ("nvnBufferMap", 0x8180),
            ("nvnBufferGetAddress", 0x4_0180),
            ("nvnBufferGetSize", 0x100),
            ("nvnBufferGetMemoryPool", pool),
            ("nvnBufferGetMemoryOffset", 0x180),
        ] {
            assert_eq!(call(&mut nvn, &mut guest, name, &[buffer]), value);
        }
        call(
            &mut nvn,
            &mut guest,
            "nvnBufferFlushMappedRange",
            &[buffer, 0x20, 0xe0],
        );
        assert_eq!(read_shared(&nvn.registry).pools[&pool].buffers, 1);
        call(&mut nvn, &mut guest, "nvnBufferFinalize", &[buffer]);
        assert_eq!(read_shared(&nvn.registry).pools[&pool].buffers, 0);
    }

    #[test]
    fn shader_code_flushes_follow_each_live_pool_at_the_same_guest_address() {
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn {
            gpu_checked: true,
            ..Nvn::default()
        };
        let (device, builder, base) = (0x10000, 0x11000, 0x20000);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetDefaults",
            &[builder],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetDevice",
            &[builder, device],
        );
        for (handle, size, flags) in [(1, 8192, 0x40), (2, 4096, 0x40), (3, 8192, 0x21)] {
            call(
                &mut nvn,
                &mut core,
                "nvnMemoryPoolBuilderSetStorage",
                &[builder, base, size],
            );
            call(
                &mut nvn,
                &mut core,
                "nvnMemoryPoolBuilderSetFlags",
                &[builder, flags],
            );
            assert_eq!(
                call(
                    &mut nvn,
                    &mut core,
                    "nvnMemoryPoolInitialize",
                    &[handle, builder]
                ),
                1
            );
        }
        let flush = |nvn: &mut Nvn, offset: u64| {
            let previous = nvn.flush_epoch;
            nvn.gpu_invalidate(base + offset..base + offset + 4, None);
            nvn.flush_epoch != previous
        };
        assert!(flush(&mut nvn, 5000));
        call(&mut nvn, &mut core, "nvnMemoryPoolFinalize", &[3]);
        assert!(flush(&mut nvn, 0));
        call(&mut nvn, &mut core, "nvnMemoryPoolFinalize", &[1]);
        assert!(flush(&mut nvn, 0));
        assert!(!flush(&mut nvn, 5000));
        call(&mut nvn, &mut core, "nvnMemoryPoolFinalize", &[2]);
        assert!(!flush(&mut nvn, 0));
    }

    #[test]
    fn address_reuse_needs_the_same_physical_mapping_and_a_completed_serial() {
        let mut nvn = Nvn::default();
        let gpu = GPU_ADDRESS_BASE;
        let pool = PoolAllocation {
            storage: 0x10000,
            size: 0x20000,
            flags: 4,
            gpu: Some(gpu),
        };
        nvn.retired_pool_addresses.push_back((3, pool));
        nvn.retired_pool_addresses
            .push_back((0, PoolAllocation { storage: 0, ..pool }));
        let find = |base, size, bits, serial| nvn.reusable_pool_address(base, size, bits, serial);
        assert_eq!(find(0, 0x20000, 4, 3), None);
        assert_eq!(find(0x10000, 0x20000, 4, 2), None);
        assert_eq!(find(0x10000, 0x20000, 8, 3), None);
        assert_eq!(find(0x10000, 0x10000, 4, 3), None);
        assert_eq!(find(0x20000, 0x20000, 4, 3), None);
        assert_eq!(find(0x10000, 0x20000, 4, 3), Some((0, gpu)));
    }

    #[test]
    fn a_transient_physical_pool_does_not_grow_the_gpu_page_table() {
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn {
            gpu_checked: true,
            ..Nvn::default()
        };
        let (device, builder, live, transient) = (0x10000, 0x11000, 0x12000, 0x13000);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetDefaults",
            &[builder],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetDevice",
            &[builder, device],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetStorage",
            &[builder, 0x20000, 0x10000],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolInitialize",
            &[live, builder],
        );
        let first = GPU_ADDRESS_BASE;
        let second = first + GPU_ADDRESS_ALIGNMENT;
        for _ in 0..64 {
            // Failure must not lose a reservation, even when an address is available.
            core.cpu.regs[..2].copy_from_slice(&[live, builder]);
            assert!(nvn.call("nvnMemoryPoolInitialize", &mut core).is_err());
            call(
                &mut nvn,
                &mut core,
                "nvnMemoryPoolInitialize",
                &[transient, builder],
            );
            assert_eq!(nvn.gpu_to_guest(first + 12, 4), Ok(0x2000c));
            assert_eq!(nvn.gpu_to_guest(second + 8, 8), Ok(0x20008));
            assert!(nvn.gpu_to_guest(second + 0xffff, 2).is_err());
            call(&mut nvn, &mut core, "nvnMemoryPoolFinalize", &[transient]);
            assert!(nvn.gpu_to_guest(second, 1).is_err());
        }
        assert_eq!(nvn.next_gpu_address, second + GPU_ADDRESS_ALIGNMENT);
        assert_eq!(nvn.retired_pool_addresses.len(), 1);
    }

    #[test]
    fn failed_memory_pool_initialization_keeps_gpu_addresses_available() {
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let mut nvn = Nvn {
            gpu_checked: true,
            ..Nvn::default()
        };
        let (device, builder, pool, other_pool) = (0x10000, 0x11000, 0x12000, 0x13000);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetDefaults",
            &[builder],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetDevice",
            &[builder, device],
        );
        let set_storage = |nvn: &mut Nvn, core: &mut Guest, address, size| {
            call(
                nvn,
                core,
                "nvnMemoryPoolBuilderSetStorage",
                &[builder, address, size],
            );
        };
        let initialize = |nvn: &mut Nvn, core: &mut Guest, object| {
            core.cpu.regs[..2].copy_from_slice(&[object, builder]);
            nvn.call("nvnMemoryPoolInitialize", core)
        };

        set_storage(&mut nvn, &mut core, 0x20000, 0x1000);
        assert!(initialize(&mut nvn, &mut core, pool).unwrap());
        let next = nvn.next_gpu_address;

        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetFlags",
            &[builder, 0x61],
        );
        set_storage(&mut nvn, &mut core, 0x30000, 0x1000);
        assert!(matches!(
            initialize(&mut nvn, &mut core, pool),
            Err(Trap::InvalidState { .. })
        ));
        assert_eq!(nvn.next_gpu_address, next);
        assert!(!nvn.code_pools.contains_key(&pool));

        set_storage(&mut nvn, &mut core, 0, u64::MAX);
        assert!(matches!(
            initialize(&mut nvn, &mut core, other_pool),
            Err(Trap::InvalidState { .. })
        ));
        assert_eq!(nvn.next_gpu_address, next);
        assert!(!nvn.objects.contains_key(&other_pool));

        set_storage(&mut nvn, &mut core, 0x30000, 0x1000);
        assert!(initialize(&mut nvn, &mut core, other_pool).unwrap());
        assert_eq!(
            call(
                &mut nvn,
                &mut core,
                "nvnMemoryPoolGetBufferAddress",
                &[other_pool]
            ),
            next
        );
        assert_eq!(nvn.code_pools[&other_pool], 0x30000..0x31000);
    }

    #[test]
    fn virtual_pool_mappings_resolve_to_physical_storage() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x10_0000, 0x10_0000, READ | WRITE, STATE_NORMAL, "test")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let (device_builder, device) = (0x10_0000, 0x10_1000);
        call(
            &mut nvn,
            &mut core,
            "nvnDeviceBuilderSetDefaults",
            &[device_builder],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnDeviceInitialize",
            &[device, device_builder],
        );
        let pool = |nvn: &mut Nvn, core: &mut Guest, builder, object, storage, size| {
            call(nvn, core, "nvnMemoryPoolBuilderSetDefaults", &[builder]);
            call(
                nvn,
                core,
                "nvnMemoryPoolBuilderSetDevice",
                &[builder, device],
            );
            call(
                nvn,
                core,
                "nvnMemoryPoolBuilderSetStorage",
                &[builder, storage, size],
            );
            assert_eq!(
                call(nvn, core, "nvnMemoryPoolInitialize", &[object, builder]),
                1
            );
            call(nvn, core, "nvnMemoryPoolGetBufferAddress", &[object])
        };
        let physical_gpu = pool(&mut nvn, &mut core, 0x10_2000, 0x10_3000, 0x10_8000, 0x4000);
        let virtual_gpu = pool(&mut nvn, &mut core, 0x10_2000, 0x10_3100, 0, 0x8000);
        let texture = 0x10_3200;
        let props = BTreeMap::from([
            (
                "Storage".into(),
                Args {
                    x: [0x10_3100, 0x2010, 0, 0],
                    ..Args::default()
                },
            ),
            (
                "Format".into(),
                Args {
                    x: [37, 0, 0, 0],
                    ..Args::default()
                },
            ),
        ]);
        assert_eq!(nvn.texture_storage_size(texture), None);
        nvn.initialize(texture, "Texture", props).unwrap();
        let texture_size = nvn.texture_storage_size(texture).unwrap();
        assert_eq!(nvn.texture_storage(texture), None);
        // Physical offset 0x1000 of the first pool at virtual offset 0x2000.
        let request = 0x10_5000;
        for (index, word) in [0x10_3000u64, 0x1000, 0x2000, 0x2000].iter().enumerate() {
            core.memory
                .write(request + index as u64 * 8, &word.to_le_bytes())
                .unwrap();
        }
        let map = [0x10_3100, 1, request];
        assert_eq!(
            call(&mut nvn, &mut core, "nvnMemoryPoolMapVirtual", &map),
            1
        );
        assert_eq!(nvn.gpu_to_guest(virtual_gpu + 0x2010, 0x10), Ok(0x10_9010));
        assert_eq!(nvn.texture_storage(texture), Some(0x10_9010));
        assert_eq!(nvn.texture_storage_size(texture), Some(texture_size));
        // Remapping the same virtual range must change a cached address.
        core.memory.write(request + 8, &0u64.to_le_bytes()).unwrap();
        assert_eq!(
            call(&mut nvn, &mut core, "nvnMemoryPoolMapVirtual", &map),
            1
        );
        assert_eq!(nvn.texture_storage(texture), Some(0x10_8010));
        assert!(nvn.gpu_to_guest(virtual_gpu + 0x3ff0, 0x20).is_err());
        assert!(nvn.gpu_to_guest(virtual_gpu, 4).is_err());
        call(&mut nvn, &mut core, "nvnMemoryPoolFinalize", &[0x10_3000]);
        assert!(nvn.gpu_to_guest(virtual_gpu + 0x2010, 0x10).is_err());
        assert_eq!(nvn.texture_storage(texture), None);
        assert_eq!(nvn.texture_storage_size(texture), Some(texture_size));
        // A null physical pool unmaps the range.
        core.memory.write(request, &0u64.to_le_bytes()).unwrap();
        assert_eq!(
            call(&mut nvn, &mut core, "nvnMemoryPoolMapVirtual", &map),
            1
        );
        assert!(nvn.gpu_to_guest(virtual_gpu + 0x2010, 0x10).is_err());
        // Reuse the physical object's handle with new storage and GPU_NO_ACCESS.
        // Only its virtual alias contributes pages, using the new allocation.
        let builder = 0x10_2000;
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetStorage",
            &[builder, 0x10_d000, 0x2000],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnMemoryPoolBuilderSetFlags",
            &[builder, 8],
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut core,
                "nvnMemoryPoolInitialize",
                &[0x10_3000, builder]
            ),
            1
        );
        core.memory
            .write(request, &0x10_3000u64.to_le_bytes())
            .unwrap();
        assert_eq!(
            call(&mut nvn, &mut core, "nvnMemoryPoolMapVirtual", &map),
            1
        );
        assert!(nvn.gpu_to_guest(physical_gpu, 4).is_err());
        assert_eq!(nvn.texture_storage(texture), Some(0x10_d010));
        let expected = [PagePool {
            owner: 0x10_3100,
            base: 0x10_d000,
            backing_size: 0x2000,
            offset: 0,
            gpu: virtual_gpu + 0x2000,
            size: 0x2000,
            flags: 8,
        }];
        assert_eq!(nvn.indexed_pool_ranges().page_pools, expected);
        // Partially constructed pools can still resolve from the object maps.
        nvn.memory_pools
            .values_mut()
            .for_each(|allocation| *allocation = None);
        let mut ranges = PoolRanges::default();
        nvn.index_pool_ranges(&mut ranges);
        assert_eq!(ranges.page_pools, expected);
    }

    #[test]
    fn queue_memory_size_sums_the_builder_sizes() {
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let builder = 0x10_0000;
        call(
            &mut nvn,
            &mut core,
            "nvnQueueBuilderSetDefaults",
            &[builder],
        );
        for (name, size) in [("Command", 0x1_0000), ("Compute", 0x4000)] {
            let setter = format!("nvnQueueBuilderSet{name}MemorySize");
            call(&mut nvn, &mut core, &setter, &[builder, size]);
        }
        let getter = "nvnQueueBuilderGetQueueMemorySize";
        assert!(nvn.call(getter, &mut core).is_err());
        call(
            &mut nvn,
            &mut core,
            "nvnQueueBuilderSetControlMemorySize",
            &[builder, 0x1000],
        );
        assert_eq!(call(&mut nvn, &mut core, getter, &[builder]), 0x1_5000);
    }

    #[test]
    fn present_timestamps_are_relative_and_optional_in_the_report() {
        let mut nvn = Nvn::default();
        let json = nvn.report();
        assert!(json.get("present_timestamps_us").is_none());
        let first = std::time::Instant::now();
        for micros in [0, 16_667, 38_420] {
            nvn.presented_frames += 1;
            nvn.note_present_time(first + std::time::Duration::from_micros(micros));
        }
        let json = nvn.report();
        assert_eq!(json["presented_frames"], 3);
        assert_eq!(
            json["present_timestamps_us"],
            serde_json::json!([0, 16667, 38420])
        );
    }

    #[test]
    fn clear_and_present_writes_the_frame() {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x10_0000, 0x10_0000, READ | WRITE, STATE_NORMAL, "test")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        // The CPU reference path: no GPU backend, so the images hold texels.
        let mut nvn = Nvn {
            gpu_checked: true,
            ..Nvn::default()
        };
        let (device_builder, device) = (0x10_0000, 0x10_1000);
        call(
            &mut nvn,
            &mut core,
            "nvnDeviceBuilderSetDefaults",
            &[device_builder],
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut core,
                "nvnDeviceInitialize",
                &[device, device_builder]
            ),
            1
        );
        let (texture_builder, texture) = (0x10_2000, 0x10_3000);
        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetDevice",
            &[texture_builder, device],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetDefaults",
            &[texture_builder],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetWidth",
            &[texture_builder, 4],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetHeight",
            &[texture_builder, 2],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureBuilderSetFormat",
            &[texture_builder, 37], // RGBA8
        );
        assert_eq!(
            call(
                &mut nvn,
                &mut core,
                "nvnTextureBuilderGetWidth",
                &[texture_builder]
            ),
            4
        );
        call(
            &mut nvn,
            &mut core,
            "nvnTextureInitialize",
            &[texture, texture_builder],
        );
        // Window with one texture: the pointer array lives at 0x10_4000.
        core.memory.write_u64(0x10_4000, texture).unwrap();
        let (window_builder, window, sync, queue_builder, queue) =
            (0x10_5000, 0x10_6000, 0x10_7000, 0x10_8000, 0x10_9000);
        call(
            &mut nvn,
            &mut core,
            "nvnWindowBuilderSetDevice",
            &[window_builder, device],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnWindowBuilderSetDefaults",
            &[window_builder],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnWindowBuilderSetTextures",
            &[window_builder, 1, 0x10_4000],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnWindowInitialize",
            &[window, window_builder],
        );
        assert_eq!(nvn.guest_display_height, Some(2));
        call(
            &mut nvn,
            &mut core,
            "nvnQueueBuilderSetDevice",
            &[queue_builder, device],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnQueueBuilderSetDefaults",
            &[queue_builder],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnQueueInitialize",
            &[queue, queue_builder],
        );
        call(&mut nvn, &mut core, "nvnSyncInitialize", &[sync, device]);
        assert_eq!(call(&mut nvn, &mut core, "nvnSyncWait", &[sync, 0]), 2);
        call(
            &mut nvn,
            &mut core,
            "nvnWindowAcquireTexture",
            &[window, sync, 0x10_4100],
        );
        assert_eq!(core.memory.read_u32(0x10_4100).unwrap(), 0);
        assert_eq!(call(&mut nvn, &mut core, "nvnSyncWait", &[sync, 0]), 0);
        // Record SetRenderTargets + ClearColor(0.5, 0.25, 1.0, 1.0).
        let command_buffer = 0x10_a000;
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferInitialize",
            &[command_buffer, device],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[command_buffer],
        );
        core.memory.write_u64(0x10_4200, texture).unwrap();
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferSetRenderTargets",
            &[command_buffer, 1, 0x10_4200, 0, 0, 0],
        );
        for (index, value) in [0.5f32, 0.25, 1.0, 1.0].iter().enumerate() {
            core.memory
                .write_u32(0x10_4300 + index as u64 * 4, value.to_bits())
                .unwrap();
        }
        call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferClearColor",
            &[command_buffer, 0, 0x10_4300, 0xf],
        );
        // The color is captured at record time.
        core.memory.write_u32(0x10_4300, 0).unwrap();
        let handle = call(
            &mut nvn,
            &mut core,
            "nvnCommandBufferEndRecording",
            &[command_buffer],
        );
        core.memory.write_u64(0x10_4400, handle).unwrap();
        call(
            &mut nvn,
            &mut core,
            "nvnQueueSubmitCommands",
            &[queue, 1, 0x10_4400],
        );
        let image = &nvn.images[&texture];
        assert_eq!((image.width, image.height), (4, 2));
        assert!(
            image
                .texels
                .iter()
                .all(|texel| *texel == [0.5, 0.25, 1.0, 1.0])
        );
        nvn.present_limit = Some(1);
        call(
            &mut nvn,
            &mut core,
            "nvnQueuePresentTexture",
            &[queue, window, 0],
        );
        call(
            &mut nvn,
            &mut core,
            "nvnQueuePresentTexture",
            &[queue, window, 0],
        );
        // A queued present is shown when the replay (thread) reaches it.
        while nvn.replay_paused() {
            nvn.resume_replay(&mut core).unwrap();
        }
        assert_eq!(nvn.presented_frames, 1);
    }

    #[test]
    fn thunks_are_stable_and_hooks_resolve() {
        let mut nvn = Nvn::default();
        nvn.add_hook(0x7104_0000, HostEntry::BootstrapLoader);
        let first = nvn.thunk("nvnDeviceGetProcAddress").unwrap();
        let second = nvn.thunk("nvnQueueInitialize").unwrap();
        assert_eq!(first, THUNK_BASE);
        assert_eq!(second, THUNK_BASE + THUNK_STRIDE);
        assert_eq!(nvn.thunk("nvnDeviceGetProcAddress").unwrap(), first);
        assert_eq!(
            nvn.entry(second),
            Some(HostEntry::Proc("nvnQueueInitialize"))
        );
        assert_eq!(nvn.entry(second + 4), None);
        assert_eq!(nvn.entry(THUNK_BASE + 0x100), None);
        assert_eq!(nvn.entry(0x7104_0000), Some(HostEntry::BootstrapLoader));
        assert!(is_entry_point_name("nvnQueueFinish"));
        assert!(!is_entry_point_name("nvn"));
        assert!(!is_entry_point_name("glClear"));
        assert!(!is_entry_point_name("nvn Queue"));
        assert_eq!(
            split_name("nvnTextureViewSetLevels"),
            Some(("TextureView", "SetLevels"))
        );
        assert_eq!(
            split_name("nvnTextureBuilderGetHeight"),
            Some(("TextureBuilder", "GetHeight"))
        );
        assert_eq!(split_name("nvnQueueFinish"), Some(("Queue", "Finish")));
        assert_eq!(
            split_name("nvnSamplerPoolGetSize"),
            Some(("SamplerPool", "GetSize"))
        );
        assert_eq!(
            split_name("nvnProgramBuilderSetShaders"),
            Some(("ProgramBuilder", "SetShaders"))
        );
    }

    /// Make `name` through the recorder, as a worker does without the NVN
    /// state: its X0 result, or the error.
    fn made_free(
        recorder: &Recorder,
        core: &mut Guest,
        name: &str,
        args: &[u64],
    ) -> Result<u64, Trap> {
        core.cpu.regs[..args.len()].copy_from_slice(args);
        let name = intern(name);
        let call = RecordedCall::classify(name).expect("a recorder call");
        assert!(recorder.call(name, call, core)?, "{name} was not made");
        Ok(core.cpu.regs[0])
    }

    /// One command buffer's management and recording, each call made with
    /// the NVN state (`lock_free` false) or through the recorder: the
    /// results of every call (an error as its message) and the lists.
    fn command_buffer_script(
        lock_free: bool,
    ) -> (Vec<Result<u64, String>>, Vec<Vec<(String, Vec<u64>)>>) {
        let mut memory = Memory::new(1 << 39);
        memory
            .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "test")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: Some(0),
        };
        let mut nvn = Nvn::default();
        let (device, pool, buffer, texture) = (0x1100, 0x1180, 0x1200, 0x1280);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        nvn.initialize(pool, "MemoryPool", BTreeMap::new()).unwrap();
        nvn.initialize(texture, "Texture", BTreeMap::new()).unwrap();
        let recorder = nvn.recorder();
        let mut results = Vec::new();
        let mut handles = Vec::new();
        let script: &[(&str, &[u64])] = &[
            ("nvnCommandBufferInitialize", &[buffer, pool]),
            ("nvnCommandBufferAddControlMemory", &[buffer, 0x1600, 0x100]),
            ("nvnCommandBufferInitialize", &[buffer, device]),
            ("nvnCommandBufferInitialize", &[buffer, device]),
            ("nvnCommandBufferInitialize", &[texture, device]),
            ("nvnCommandBufferSetMemoryCallback", &[buffer, 0x7100_0000]),
            ("nvnCommandBufferSetMemoryCallbackData", &[buffer, 0x55]),
            ("nvnCommandBufferSetRecordingMode", &[buffer, 1]),
            ("nvnCommandBufferGetMemoryCallback", &[buffer]),
            ("nvnCommandBufferGetMemoryCallbackData", &[buffer]),
            ("nvnCommandBufferGetCommandMemoryUsed", &[buffer]),
            (
                "nvnCommandBufferAddCommandMemory",
                &[buffer, device, 0, 0x1000],
            ),
            (
                "nvnCommandBufferAddCommandMemory",
                &[buffer, pool, 0, 0x1000],
            ),
            ("nvnCommandBufferAddControlMemory", &[buffer, 0x1600, 0x100]),
            ("nvnCommandBufferSetCopyRowStride", &[buffer, 0x40]),
            ("nvnCommandBufferGetCopyImageStride", &[buffer]),
            ("nvnCommandBufferIsRecording", &[buffer]),
            ("nvnCommandBufferBeginRecording", &[buffer]),
            ("nvnCommandBufferBeginRecording", &[buffer]),
            ("nvnCommandBufferIsRecording", &[buffer]),
            ("nvnCommandBufferSetScissor", &[buffer, 1, 2, 3, 4]),
            ("nvnCommandBufferSetCopyImageStride", &[buffer, 0x400]),
            ("nvnCommandBufferSetScissor", &[buffer, 5, 6, 7, 8]),
            ("nvnCommandBufferGetCommandMemoryUsed", &[buffer]),
            ("nvnCommandBufferGetCommandMemoryFree", &[buffer]),
            ("nvnCommandBufferGetControlMemoryUsed", &[buffer]),
            ("nvnCommandBufferEndRecording", &[buffer]),
            ("nvnCommandBufferGetControlMemoryUsed", &[buffer]),
            ("nvnCommandBufferGetControlMemoryFree", &[buffer]),
            ("nvnCommandBufferGetCommandMemorySize", &[buffer]),
            ("nvnCommandBufferGetCopyImageStride", &[buffer]),
            // A second list after the first in control memory.
            ("nvnCommandBufferBeginRecording", &[buffer]),
            ("nvnCommandBufferSetScissor", &[buffer, 9, 10, 11, 12]),
            ("nvnCommandBufferEndRecording", &[buffer]),
            // An empty list uses no control memory.
            ("nvnCommandBufferBeginRecording", &[buffer]),
            ("nvnCommandBufferEndRecording", &[buffer]),
            ("nvnCommandBufferGetControlMemoryUsed", &[buffer]),
            ("nvnCommandBufferEndRecording", &[buffer]),
            // Finalized while recording: the recording ends with it.
            ("nvnCommandBufferBeginRecording", &[buffer]),
            ("nvnCommandBufferSetScissor", &[buffer, 13, 14, 15, 16]),
            ("nvnCommandBufferFinalize", &[buffer]),
            ("nvnCommandBufferFinalize", &[buffer]),
            ("nvnCommandBufferGetCommandMemoryUsed", &[buffer]),
            ("nvnCommandBufferEndRecording", &[buffer]),
            ("nvnCommandBufferInitialize", &[buffer, device]),
            ("nvnCommandBufferGetControlMemoryUsed", &[buffer]),
            ("nvnSyncInitialize", &[buffer, device]),
        ];
        for &(name, args) in script {
            let locked = !lock_free || !name.starts_with("nvnCommandBuffer");
            let result = if locked {
                core.cpu.regs[..args.len()].copy_from_slice(args);
                nvn.call(name, &mut core).map(|made| {
                    assert!(made, "{name} is not implemented");
                    core.cpu.regs[0]
                })
            } else {
                made_free(&recorder, &mut core, name, args)
            };
            let result = result.map_err(|trap| format!("{trap:?}"));
            if name.ends_with("EndRecording")
                && let Ok(handle) = result
            {
                handles.push(handle);
            }
            results.push(result);
        }
        let lists = handles
            .iter()
            .map(|handle| {
                nvn.lists.lock().command_lists[handle]
                    .commands
                    .iter()
                    .map(|command| {
                        let mut words = command.x.to_vec();
                        words.extend(&command.v);
                        words.extend(&command.captured);
                        (command.name.to_string(), words)
                    })
                    .collect()
            })
            .collect();
        (results, lists)
    }

    /// Management calls made without the NVN state return what they did
    /// with it, fail as they did, and leave the same lists and handles.
    #[test]
    fn a_buffer_finalized_meanwhile_refuses_management_calls() {
        // A call that looked the buffer up before another thread's
        // Finalize must not act on it once it holds its lock.
        let buffer = CommandBufferEntry::default();
        assert!(CommandBufferState::live(&buffer, 0x1000).is_ok());
        lock_shared(&buffer).finalized = true;
        assert_eq!(
            CommandBufferState::live(&buffer, 0x1000).err(),
            Some("CommandBuffer 0x1000 is not initialized".to_string())
        );
    }

    #[test]
    fn command_buffer_management_without_the_nvn_state_matches_it() {
        let (locked, locked_lists) = command_buffer_script(false);
        let (free, free_lists) = command_buffer_script(true);
        assert_eq!(locked, free);
        assert_eq!(locked_lists, free_lists);
        // The script checks what it means to.
        let ok = |index: usize| locked[index].clone().unwrap();
        let failed = |index: usize, text: &str| {
            assert!(
                locked[index]
                    .as_ref()
                    .is_err_and(|error| error.contains(text)),
                "call {index}: {:?}",
                locked[index]
            );
        };
        failed(0, "Device 0x1180 is not initialized");
        failed(1, "CommandBuffer 0x1200 is not initialized");
        assert_eq!(ok(2), 1);
        failed(3, "CommandBuffer 0x1200 is already initialized");
        failed(4, "CommandBuffer 0x1280 is already initialized");
        assert_eq!((ok(8), ok(9), ok(10)), (0x7100_0000, 0x55, 0));
        failed(11, "MemoryPool 0x1100 is not initialized");
        assert_eq!((ok(15), ok(16)), (0, 0));
        failed(18, "already recording");
        assert_eq!(ok(19), 1);
        assert_eq!((ok(23), ok(24), ok(25)), (32, 0x1000 - 32, 0));
        assert_eq!(ok(26), 0x4e56_8000_0000_1600);
        assert_eq!(
            (ok(27), ok(28), ok(29), ok(30)),
            (16, 0x100 - 16, 0x1000, 0x400)
        );
        assert_eq!(ok(33), 0x4e56_8000_0000_1610);
        assert_eq!(ok(36), 32);
        failed(37, "not recording");
        failed(41, "CommandBuffer 0x1200 is not initialized");
        failed(42, "CommandBuffer 0x1200 is not initialized");
        failed(43, "not recording");
        // Made again, it starts with no memory.
        assert_eq!((ok(44), ok(45)), (1, 0));
        failed(46, "already initialized");
        // The copy strides recorded with the first list.
        assert_eq!(locked_lists.len(), 3);
        assert_eq!(locked_lists[0].len(), 2);
    }

    #[test]
    fn republishing_resets_list_age_size_class_and_submission_count() {
        let mut lists = CommandLists::default();
        let command = Command::registers("nvnCommandBufferSetScissor", &Cpu::default());
        let (handle, diagnostic) = lists.publish(1, Some(32), vec![command.clone()], None);
        assert!(diagnostic.is_none());
        let original = std::sync::Arc::as_ptr(&lists.command_lists[&handle].commands);
        lists.use_command_list(handle, 0).unwrap();
        lists.use_command_list(handle, 0).unwrap();
        let (older, _) = lists.publish(2, Some(64), vec![command.clone()], None);

        let large = SMALL_COMMAND_LIST + 1;
        let (again, retained) = lists.publish(3, Some(32), vec![command.clone(); large], Some(1));
        assert_eq!(again, handle);
        let retained = retained.unwrap();
        assert_eq!(std::sync::Arc::as_ptr(&retained), original);
        assert_eq!(lists.command_lists[&handle].submissions, 0);
        assert_eq!(lists.list_recorders[&handle], 3);
        assert_eq!(lists.command_list_commands, large + 1);
        assert_eq!(lists.command_list_use.oldest(false), Some(older));
        assert_eq!(lists.command_list_use.oldest(true), Some(handle));

        lists.publish(4, Some(32), vec![command.clone()], None);
        assert_eq!(retained.len(), large);
        assert_eq!(lists.command_list_commands, 2);
        assert_eq!(lists.command_list_use.oldest(true), Some(older));
        lists.trim_command_lists(1, 100, 0);
        assert!(lists.archived_lists.contains_key(&older));
        lists.publish(5, Some(64), vec![command; 2], None);
        assert!(!lists.archived_lists.contains_key(&older));
        assert_eq!(lists.use_command_list(older, 0).unwrap().len(), 2);
        assert_eq!(lists.command_list_commands, 3);
    }

    #[test]
    fn publishing_at_reused_control_memory_preserves_submitted_commands() {
        let mut nvn = Nvn::default();
        let (buffer, device) = (0x1000, 0x2000);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let recorder = nvn.recorder();
        let end = "nvnCommandBufferEndRecording";
        let mut record = |x: u64| {
            let mut issue =
                |name, args: &[u64]| made_free(&recorder, &mut core, name, args).unwrap();
            issue("nvnCommandBufferInitialize", &[buffer, device]);
            issue("nvnCommandBufferAddControlMemory", &[buffer, 0x4000, 256]);
            issue("nvnCommandBufferBeginRecording", &[buffer]);
            issue("nvnCommandBufferSetScissor", &[buffer, x, 2, 3, 4]);
            let handle = issue(end, &[buffer]);
            issue("nvnCommandBufferFinalize", &[buffer]);
            handle
        };
        let first = record(8);
        let submitted = nvn.lists.lock().use_command_list(first, 0).unwrap();
        let second = record(13);
        assert_eq!(first, second);
        let current = nvn.lists.lock().use_command_list(second, 1).unwrap();
        assert_eq!(submitted[0].x[1], 8);
        assert_eq!(current[0].x[1], 13);
        assert!(matches!(made_free(&recorder, &mut core, end, &[0]),
            Err(Trap::InvalidState { message }) if message == format!("{end}: null object")));
    }

    #[test]
    fn packed_recordings_capture_each_word_before_replay() {
        let mut nvn = Nvn::default();
        let (device, buffer, data) = (0x1100, 0x2000, 0x4000);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        let recorder = nvn.recorder();
        let mut memory = Memory::new(1 << 39);
        memory
            .map(data, 4096, READ | WRITE, STATE_NORMAL, "state")
            .unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        made_free(
            &recorder,
            &mut core,
            "nvnCommandBufferInitialize",
            &[buffer, device],
        )
        .unwrap();
        made_free(
            &recorder,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        )
        .unwrap();
        let entry = read_shared(&recorder.command_buffers)[&buffer].clone();
        for (index, (rest, kind, wide)) in [
            ("BindBlendState", PackedState::Blend, true),
            ("BindColorState", PackedState::Color, false),
            ("BindChannelMaskState", PackedState::ChannelMask, false),
            ("BindDepthStencilState", PackedState::DepthStencil, true),
            ("BindPolygonState", PackedState::Polygon, false),
        ]
        .into_iter()
        .enumerate()
        {
            let name = intern(&format!("nvnCommandBuffer{rest}"));
            let bits = if wide {
                0x1234_5678_90ab_cdef
            } else {
                0x90ab_cdef
            };
            let address = data + 4096 - if wide { 8 } else { 4 };
            if wide {
                core.memory.write_u64(address, bits).unwrap();
            } else {
                core.memory.write_u32(address, bits as u32).unwrap();
            }
            made_free(&recorder, &mut core, name, &[buffer, address]).unwrap();
            core.memory.write_u64(data + 4088, 0).unwrap();
            made_free(&recorder, &mut core, name, &[buffer, address]).unwrap();
            made_free(&recorder, &mut core, name, &[buffer, 0]).unwrap();
            assert!(made_free(&recorder, &mut core, name, &[buffer, data + 4096]).is_err());
            let object = lock_shared(&entry);
            let recording = object.recording.as_ref().unwrap();
            let count = 3 * (index + 1);
            assert_eq!(recording.commands.len(), count);
            assert_eq!(
                recording.command_memory,
                count as u64 * COMMAND_MEMORY_PER_COMMAND
            );
            let commands = &recording.commands[count - 3..];
            for (command, expected) in commands.iter().zip([bits, 0]) {
                assert_eq!(command.name, name);
                assert_eq!(command.x[1], address);
                assert_eq!(command.states.packed(), Some((kind, expected)));
                assert!(command.captured.is_empty());
            }
            assert!(commands[2].states.0.is_none());
        }
    }

    #[test]
    fn register_recordings_match_full_capture() {
        let mut nvn = Nvn::default();
        let (device, buffer) = (0x1100, 0x2000);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        let recorder = nvn.recorder();
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        made_free(
            &recorder,
            &mut core,
            "nvnCommandBufferInitialize",
            &[buffer, device],
        )
        .unwrap();
        made_free(
            &recorder,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        )
        .unwrap();
        let mut reference = Recording::default();
        for (index, rest) in [
            "BindTexture",
            "BindUniformBuffer",
            "BindStorageBuffer",
            "BindVertexBuffer",
            "BindTexturesDeferred",
            "ReportCounter",
            "ResetCounter",
            "SetRenderEnableConditional",
            "SetRenderEnable",
            "SetPolygonOffsetClamp",
            "SetDepthClamp",
            "SetDepthRange",
            "BindProgram",
            "SetScissor",
            "DrawArrays",
            "DrawElements",
            "DrawArraysInstanced",
            "DrawElementsInstanced",
        ]
        .into_iter()
        .enumerate()
        {
            let name = intern(&format!("nvnCommandBuffer{rest}"));
            let call = RecordedCall::classify(name).unwrap();
            assert!(matches!(
                call,
                RecordedCall::Command {
                    registers_only: true,
                    ..
                }
            ));
            core.cpu.regs[0] = buffer;
            for i in 1..8 {
                core.cpu.regs[i] = (index as u64) << 32 | i as u64;
            }
            for i in 0..8 {
                core.cpu.vectors[i] = (1 << 100) | (index as u128) << 48 | i as u128;
            }
            record_command(name, rest, &mut core, &recorder.bags, &mut reference, None).unwrap();
            assert!(recorder.call(name, call, &mut core).unwrap());
        }
        let entry = read_shared(&recorder.command_buffers)[&buffer].clone();
        let object = lock_shared(&entry);
        let actual = object.recording.as_ref().unwrap();
        assert_eq!(actual.command_memory, reference.command_memory);
        assert_eq!(actual.commands.len(), reference.commands.len());
        for (a, b) in actual.commands.iter().zip(reference.commands) {
            assert_eq!((a.name, a.x, a.v), (b.name, b.x, b.v));
            assert_eq!(a.captured, b.captured);
            assert!(a.states.0.is_none() && b.states.0.is_none());
        }
        for rest in [
            "SetBlendColor",
            "SetDepthRanges",
            "SetViewports",
            "BindTextures",
            "BindColorState",
            "CallCommands",
            "SetScissors",
            "Unknown",
        ] {
            let name = format!("nvnCommandBuffer{rest}");
            assert!(matches!(
                RecordedCall::classify(&name),
                Some(RecordedCall::Command {
                    registers_only: false,
                    ..
                })
            ));
        }
    }

    #[test]
    #[ignore = "timing register command recording"]
    fn register_recording_cost() {
        let mut nvn = Nvn::default();
        let (device, buffer) = (0x1100, 0x2000);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        let recorder = nvn.recorder();
        let mut memory = Memory::new(1 << 39);
        let data = 0x4000;
        memory
            .map(data, 4096, READ | WRITE, STATE_NORMAL, "viewport")
            .unwrap();
        memory.write_u32(data, 123).unwrap();
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        made_free(
            &recorder,
            &mut core,
            "nvnCommandBufferInitialize",
            &[buffer, device],
        )
        .unwrap();
        made_free(
            &recorder,
            &mut core,
            "nvnCommandBufferBeginRecording",
            &[buffer],
        )
        .unwrap();
        for (label, calls) in [
            (
                "register",
                [
                    "nvnCommandBufferBindTexture",
                    "nvnCommandBufferBindUniformBuffer",
                    "nvnCommandBufferBindTexture",
                    "nvnCommandBufferBindStorageBuffer",
                    "nvnCommandBufferBindVertexBuffer",
                    "nvnCommandBufferBindProgram",
                    "nvnCommandBufferSetScissor",
                    "nvnCommandBufferDrawElementsInstanced",
                ],
            ),
            (
                "counter and state",
                [
                    "nvnCommandBufferBindTexturesDeferred",
                    "nvnCommandBufferReportCounter",
                    "nvnCommandBufferResetCounter",
                    "nvnCommandBufferSetRenderEnableConditional",
                    "nvnCommandBufferSetRenderEnable",
                    "nvnCommandBufferSetPolygonOffsetClamp",
                    "nvnCommandBufferSetDepthClamp",
                    "nvnCommandBufferSetDepthRange",
                ],
            ),
            (
                "packed",
                [
                    "nvnCommandBufferBindBlendState",
                    "nvnCommandBufferBindColorState",
                    "nvnCommandBufferBindChannelMaskState",
                    "nvnCommandBufferBindPolygonState",
                    "nvnCommandBufferBindDepthStencilState",
                    "nvnCommandBufferBindBlendState",
                    "nvnCommandBufferBindColorState",
                    "nvnCommandBufferBindPolygonState",
                ],
            ),
            (
                "array",
                [
                    "nvnCommandBufferSetViewports",
                    "nvnCommandBufferSetScissors",
                    "nvnCommandBufferSetDepthRanges",
                    "nvnCommandBufferSetScissors",
                    "nvnCommandBufferSetViewports",
                    "nvnCommandBufferSetScissors",
                    "nvnCommandBufferSetDepthRanges",
                    "nvnCommandBufferSetScissors",
                ],
            ),
        ] {
            if label == "array" {
                core.cpu.regs[2] = 1;
                core.cpu.regs[3] = data;
            }
            let calls = calls.map(|name| (name, RecordedCall::classify(name).unwrap()));
            let entry = read_shared(&recorder.command_buffers)[&buffer].clone();
            let mut samples = Vec::new();
            for pass in 0..13 {
                let start = std::time::Instant::now();
                for i in 0..8192 {
                    for &(name, call) in &calls {
                        core.cpu.regs[0] = buffer;
                        core.cpu.regs[1] = if label == "packed" { data } else { i };
                        assert!(recorder.call(name, call, &mut core).unwrap());
                    }
                }
                let elapsed = start.elapsed();
                let mut object = lock_shared(&entry);
                let recording = object.recording.as_mut().unwrap();
                assert_eq!(recording.commands.len(), 65536);
                if label == "packed" {
                    assert_eq!(
                        recording
                            .commands
                            .last()
                            .unwrap()
                            .states
                            .packed()
                            .unwrap()
                            .1,
                        123
                    );
                } else {
                    assert_eq!(recording.commands.last().unwrap().x[1], 8191);
                }
                if label == "array" {
                    assert_eq!(recording.commands[0].captured, [123, 0, 0, 0]);
                    assert_eq!(recording.commands[2].captured, [123, 0]);
                }
                if pass > 1 {
                    samples.push(elapsed.as_nanos());
                }
                recording.commands.clear();
                recording.command_memory = 0;
            }
            samples.sort_unstable();
            println!("{label} batch ns {}", samples[5]);
        }
    }

    #[test]
    #[ignore = "timing short command buffer recordings"]
    fn short_recording_cost() {
        let mut nvn = Nvn::default();
        let (device, pool, buffer) = (0x1100, 0x1180, 0x2000);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        nvn.initialize(pool, "MemoryPool", BTreeMap::new()).unwrap();
        let recorder = nvn.recorder();
        let mut memory = Memory::new(1 << 39);
        let mut cpu = Cpu::default();
        let mut core = Guest {
            cpu: &mut cpu,
            memory: GuestMemory::Checked(&mut memory),
            counter: None,
        };
        let script: [(&'static str, &[u64]); 12] = [
            ("nvnCommandBufferInitialize", &[buffer, device]),
            ("nvnCommandBufferSetMemoryCallback", &[buffer, 0x7100]),
            ("nvnCommandBufferSetMemoryCallbackData", &[buffer, 0x4000]),
            ("nvnCommandBufferAddCommandMemory", &[buffer, pool, 0, 4096]),
            ("nvnCommandBufferAddControlMemory", &[buffer, 0x8000, 4096]),
            ("nvnCommandBufferBeginRecording", &[buffer]),
            (
                "nvnCommandBufferDrawElementsInstanced",
                &[buffer, 3, 1, 3, 0x1234, 0, 0, 1],
            ),
            ("nvnCommandBufferEndRecording", &[buffer]),
            ("nvnCommandBufferGetCommandMemoryUsed", &[buffer]),
            ("nvnCommandBufferGetControlMemoryUsed", &[buffer]),
            ("nvnCommandBufferGetMemoryCallbackData", &[buffer]),
            ("nvnCommandBufferFinalize", &[buffer]),
        ];
        let calls = script.map(|(name, args)| (name, RecordedCall::classify(name).unwrap(), args));
        let mut times = Vec::new();
        for _ in 0..9 {
            let now = std::time::Instant::now();
            for _ in 0..8192 {
                for &(name, call, args) in &calls {
                    core.cpu.regs[..args.len()].copy_from_slice(args);
                    assert!(recorder.call(name, call, &mut core).unwrap());
                    std::hint::black_box(core.cpu.regs[0]);
                }
            }
            times.push(now.elapsed().as_nanos() / 8192);
        }
        times.sort_unstable();
        println!("short recording ns {}", times[4]);
    }

    /// Several threads manage and record their own command buffers at once
    /// without the NVN state, publishing each list at EndRecording: each
    /// list holds its thread's commands, at the handle its control memory
    /// gives it.
    #[test]
    fn command_buffers_record_concurrently_without_the_nvn_state() {
        const THREADS: u64 = 8;
        const LISTS: u64 = 40;
        let mut nvn = Nvn::default();
        let (device, pool) = (0x1100, 0x1180);
        nvn.initialize(device, "Device", BTreeMap::new()).unwrap();
        nvn.initialize(pool, "MemoryPool", BTreeMap::new()).unwrap();
        let recorder = nvn.recorder();
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                let recorder = recorder.clone();
                scope.spawn(move || {
                    let mut memory = Memory::new(1 << 39);
                    let mut cpu = Cpu::default();
                    let mut core = Guest {
                        cpu: &mut cpu,
                        memory: GuestMemory::Checked(&mut memory),
                        counter: None,
                    };
                    let buffer = 0x10_0000 + thread * 0x100;
                    let control = 0x100_0000 + thread * 0x10_0000;
                    let free = |core: &mut Guest, name: &str, args: &[u64]| {
                        made_free(&recorder, core, name, args).unwrap()
                    };
                    for round in 0..3 {
                        assert_eq!(
                            free(&mut core, "nvnCommandBufferInitialize", &[buffer, device]),
                            1
                        );
                        free(
                            &mut core,
                            "nvnCommandBufferSetMemoryCallback",
                            &[buffer, 0x7100_0000 + thread],
                        );
                        free(
                            &mut core,
                            "nvnCommandBufferAddCommandMemory",
                            &[buffer, pool, thread << 16, 0x1_0000],
                        );
                        free(
                            &mut core,
                            "nvnCommandBufferAddControlMemory",
                            &[buffer, control, 0x1_0000],
                        );
                        for list in 0..LISTS {
                            let count = 1 + (list + thread) % 5;
                            let used =
                                free(&mut core, "nvnCommandBufferGetCommandMemoryUsed", &[buffer]);
                            free(&mut core, "nvnCommandBufferBeginRecording", &[buffer]);
                            for index in 0..count {
                                free(
                                    &mut core,
                                    "nvnCommandBufferSetScissor",
                                    &[buffer, thread, round, list, index],
                                );
                            }
                            assert_eq!(
                                free(&mut core, "nvnCommandBufferGetCommandMemoryUsed", &[buffer]),
                                used + 16 * count
                            );
                            let control_used =
                                free(&mut core, "nvnCommandBufferGetControlMemoryUsed", &[buffer]);
                            assert_eq!(control_used, 16 * list);
                            let handle = free(&mut core, "nvnCommandBufferEndRecording", &[buffer]);
                            assert_eq!(handle, 0x4e56_8000_0000_0000 | (control + control_used));
                            let commands = recorder.lists.lock().command_lists[&handle]
                                .commands
                                .clone();
                            assert_eq!(commands.len() as u64, count);
                            for (index, command) in commands.iter().enumerate() {
                                assert_eq!(command.name, "nvnCommandBufferSetScissor");
                                assert_eq!(
                                    &command.x[..5],
                                    &[buffer, thread, round, list, index as u64]
                                );
                            }
                        }
                        assert_eq!(
                            free(&mut core, "nvnCommandBufferGetMemoryCallback", &[buffer]),
                            0x7100_0000 + thread
                        );
                        free(&mut core, "nvnCommandBufferFinalize", &[buffer]);
                    }
                });
            }
        });
        assert!(read_shared(&nvn.command_buffers).is_empty());
        assert_eq!(nvn.lists.lock().command_lists.len() as u64, THREADS * LISTS);
    }

    /// A list recorded without the NVN state, then submitted, replays as
    /// the one recorded with it does: the same commands and the same frame.
    #[test]
    fn list_recorded_without_the_nvn_state_replays_identically() {
        fn run(lock_free: bool) -> (Vec<(String, Vec<u64>)>, Vec<[f32; 4]>) {
            let mut memory = Memory::new(1 << 39);
            memory
                .map(0x10_0000, 0x10_0000, READ | WRITE, STATE_NORMAL, "test")
                .unwrap();
            let mut cpu = Cpu::default();
            let mut core = Guest {
                cpu: &mut cpu,
                memory: GuestMemory::Checked(&mut memory),
                counter: Some(0),
            };
            // The CPU reference path: no GPU backend, so images hold texels.
            let mut nvn = Nvn {
                gpu_checked: true,
                ..Nvn::default()
            };
            let (device_builder, device) = (0x10_0000, 0x10_1000);
            let (texture_builder, texture) = (0x10_2000, 0x10_3000);
            let (queue_builder, queue) = (0x10_8000, 0x10_9000);
            for (name, args) in [
                ("nvnDeviceBuilderSetDefaults", vec![device_builder]),
                ("nvnDeviceInitialize", vec![device, device_builder]),
                ("nvnTextureBuilderSetDevice", vec![texture_builder, device]),
                ("nvnTextureBuilderSetDefaults", vec![texture_builder]),
                ("nvnTextureBuilderSetWidth", vec![texture_builder, 4]),
                ("nvnTextureBuilderSetHeight", vec![texture_builder, 2]),
                ("nvnTextureBuilderSetFormat", vec![texture_builder, 37]),
                ("nvnTextureInitialize", vec![texture, texture_builder]),
                ("nvnQueueBuilderSetDevice", vec![queue_builder, device]),
                ("nvnQueueBuilderSetDefaults", vec![queue_builder]),
                ("nvnQueueInitialize", vec![queue, queue_builder]),
            ] {
                call(&mut nvn, &mut core, name, &args);
            }
            let recorder = nvn.recorder();
            let command_buffer = 0x10_a000;
            core.memory.write_u64(0x10_4200, texture).unwrap();
            for (index, value) in [0.5f32, 0.25, 1.0, 1.0].iter().enumerate() {
                core.memory
                    .write_u32(0x10_4300 + index as u64 * 4, value.to_bits())
                    .unwrap();
            }
            for (name, args) in [
                ("nvnCommandBufferInitialize", vec![command_buffer, device]),
                (
                    "nvnCommandBufferAddControlMemory",
                    vec![command_buffer, 0x10_c000, 0x400],
                ),
                ("nvnCommandBufferBeginRecording", vec![command_buffer]),
                (
                    "nvnCommandBufferSetRenderTargets",
                    vec![command_buffer, 1, 0x10_4200, 0, 0, 0],
                ),
                (
                    "nvnCommandBufferClearColor",
                    vec![command_buffer, 0, 0x10_4300, 0xf],
                ),
            ] {
                if lock_free {
                    made_free(&recorder, &mut core, name, &args).unwrap();
                } else {
                    call(&mut nvn, &mut core, name, &args);
                }
            }
            // The color is captured at record time.
            core.memory.write_u32(0x10_4300, 0).unwrap();
            let handle = call(
                &mut nvn,
                &mut core,
                "nvnCommandBufferEndRecording",
                &[command_buffer],
            );
            let commands = nvn.lists.lock().command_lists[&handle]
                .commands
                .iter()
                .map(|command| {
                    let mut words = command.x.to_vec();
                    words.extend(&command.v);
                    words.extend(&command.captured);
                    (command.name.to_string(), words)
                })
                .collect();
            core.memory.write_u64(0x10_4400, handle).unwrap();
            call(
                &mut nvn,
                &mut core,
                "nvnQueueSubmitCommands",
                &[queue, 1, 0x10_4400],
            );
            while nvn.replay_paused() {
                nvn.resume_replay(&mut core).unwrap();
            }
            (commands, nvn.images[&texture].texels.clone())
        }
        let locked = run(false);
        let free = run(true);
        assert_eq!(locked.0.len(), 2);
        assert!(locked.1.iter().all(|texel| *texel == [0.5, 0.25, 1.0, 1.0]));
        assert_eq!(locked, free);
    }
}
