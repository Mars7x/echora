//! Guest state shared by the runtime and generated code.
//!
//! Generated region crates depend only on this crate, so changes to services,
//! the scheduler or the kernel model never force them to recompile. Generated
//! code runs against [`Core`]; anything that needs the host (an SVC, or a block
//! boundary while scheduling or exit work is pending) returns a control
//! transfer through [`Trap`] to the runtime's host loop.

// Unsafe code is denied except where a module allows it with a stated
// invariant (the TLB's direct page references in `memory`).
#![deny(unsafe_code)]
// Machine state types are large and not meaningfully printable.
#![allow(missing_debug_implementations)]

pub mod clock;
pub mod cpu;
mod host_memory;
pub mod memory;
pub mod simd;
mod trap;
pub mod view;

use serde::Serialize;
use std::time::{Duration, Instant};

pub use trap::Trap;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ThreadPc {
    pub thread_id: u64,
    pub pc: u64,
}

const RECENT_PCS: usize = 64;

/// Bit position of the instruction count in `Core::block_tag`.
const BLOCK_TAG_SHIFT: u64 = 40;

/// Trace hits kept in full; later hits are only counted.
pub const TRACE_LIMIT: usize = 1 << 20;

/// Entry into a block that the lifter was asked to trace: the thread, its
/// argument registers and link register, and the instruction count.
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct TraceHit {
    pub thread_id: u64,
    pub pc: u64,
    pub steps: u64,
    pub x: [u64; 4],
    pub lr: u64,
}

/// CNTPCT_EL0 frequency: 31.25 MHz on the Switch 2 (Eden-NS2's guest
/// counter frequency). The SDK converts ticks with this constant, so the
/// Switch 1 value (19.2 MHz) ran the game's clock at 61 %.
pub const PHYSICAL_COUNTER_FREQUENCY_HZ: u64 = 31_250_000;

pub fn physical_ticks_for_elapsed(elapsed: Duration) -> u64 {
    // Even Duration::MAX * this fixed frequency fits u128. Round down before
    // the intentional modulo-2^64 cast; neither floats nor guest steps enter.
    (elapsed.as_nanos() * u128::from(PHYSICAL_COUNTER_FREQUENCY_HZ) / 1_000_000_000) as u64
}

#[derive(Clone)]
enum Epoch {
    Host(Instant),
    Interactive(clock::Clock),
}

#[derive(Clone)]
pub struct PhysicalCounter {
    epoch: Epoch,
    maximum_elapsed: Duration,
    pub read_count: u64,
    pub last_value: Option<u64>,
    pub backward_samples_clamped: u64,
    /// When set, guest time follows executed instructions at this rate
    /// instead of host time, so a slower host does not look like a slower
    /// console to code that budgets work by time.
    pub instructions_per_second: Option<u64>,
}

impl Default for PhysicalCounter {
    fn default() -> Self {
        Self {
            epoch: Epoch::Host(Instant::now()),
            maximum_elapsed: Duration::ZERO,
            read_count: 0,
            last_value: None,
            backward_samples_clamped: 0,
            instructions_per_second: None,
        }
    }
}

impl PhysicalCounter {
    /// Enable pausing before cloning this counter for worker cores.
    pub fn interactive_clock(&mut self) -> clock::Clock {
        match &self.epoch {
            Epoch::Interactive(clock) => clock.clone(),
            Epoch::Host(epoch) => {
                let clock = clock::Clock::new(*epoch);
                self.epoch = Epoch::Interactive(clock.clone());
                clock
            }
        }
    }

    pub fn sample_elapsed(&mut self, elapsed: Duration) -> u64 {
        if elapsed < self.maximum_elapsed {
            self.backward_samples_clamped = self.backward_samples_clamped.saturating_add(1);
        } else {
            self.maximum_elapsed = elapsed;
        }
        // Clamp unwrapped elapsed time, not the final register value: a real
        // modulo wrap must still be possible. Equal samples remain equal.
        let ticks = physical_ticks_for_elapsed(self.maximum_elapsed);
        self.read_count = self.read_count.saturating_add(1);
        self.last_value = Some(ticks);
        ticks
    }

    /// The counter after `steps` guest instructions in all.
    pub fn read(&mut self, steps: u64) -> u64 {
        let elapsed = match self.instructions_per_second {
            Some(rate) => Duration::from_nanos(
                (u128::from(steps) * 1_000_000_000 / u128::from(rate.max(1))) as u64,
            ),
            None => match &self.epoch {
                Epoch::Host(epoch) => epoch.elapsed(),
                Epoch::Interactive(clock) => clock.elapsed(),
            },
        };
        self.sample_elapsed(elapsed)
    }
}

/// Spin polls a thread makes before it yields (see [`Core::spin_hint`]).
pub const SPIN_POLL_LIMIT: u32 = 32;

/// A translated window: runs blocks from the PC until it leaves the window.
pub type WindowFn = fn(&mut Core) -> Result<(), Trap>;

/// Every window function by window index (guest address >> `shift`), for
/// direct calls between windows (`Core::call`). Installed once by the
/// generated dispatcher.
struct WindowTable {
    shift: u32,
    first: u64,
    functions: Vec<Option<WindowFn>>,
}

static WINDOWS: std::sync::OnceLock<WindowTable> = std::sync::OnceLock::new();

/// Install the window functions (window index, function) of `shift`-bit
/// windows. Later calls are ignored.
pub fn install_windows(shift: u32, windows: &[(u64, WindowFn)]) {
    WINDOWS.get_or_init(|| {
        let first = windows.iter().map(|(index, _)| *index).min().unwrap_or(0);
        let last = windows.iter().map(|(index, _)| *index).max().unwrap_or(0);
        let mut functions = vec![None; (last - first + 1) as usize];
        for (index, function) in windows {
            functions[(index - first) as usize] = Some(*function);
        }
        WindowTable {
            shift,
            first,
            functions,
        }
    });
}

/// Lifted functions by entry, for indirect calls (`Core::call_indirect`):
/// the entries ascending, and the function of each.
struct FunctionEntries {
    entries: &'static [u64],
    functions: &'static [WindowFn],
}

static FUNCTION_ENTRIES: std::sync::OnceLock<FunctionEntries> = std::sync::OnceLock::new();

/// Install the lifted functions indirect calls reach directly: `entries`
/// ascending, `functions[i]` the function entered at `entries[i]`. Later
/// calls are ignored.
pub fn install_function_entries(entries: &'static [u64], functions: &'static [WindowFn]) {
    assert_eq!(entries.len(), functions.len(), "one function per entry");
    debug_assert!(entries.is_sorted(), "entries ascending");
    let _ = FUNCTION_ENTRIES.set(FunctionEntries { entries, functions });
}

/// A call site's last two targets (`Core::call_indirect`), the latest
/// first: each the guest PC in the low 40 bits and its lifted function's index plus one above, in one word
/// so that threads sharing the site never see a PC with another's
/// function (index part 0: the target has none; the whole word 0: empty,
/// as no guest code runs at 0).
pub struct CallCache([std::sync::atomic::AtomicU64; 2]);

/// Guest PCs a call cache holds: below 2^40.
const CACHE_PC_BITS: u32 = 40;

impl CallCache {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Self {
        Self([
            std::sync::atomic::AtomicU64::new(0),
            std::sync::atomic::AtomicU64::new(0),
        ])
    }
}

impl Default for CallCache {
    fn default() -> Self {
        Self::new()
    }
}

/// The lifted function entered at `pc`, by index, if any.
#[cold]
#[inline(never)]
fn function_entry(pc: u64) -> Option<usize> {
    let table = FUNCTION_ENTRIES.get()?;
    table.entries.binary_search(&pc).ok()
}

/// Nesting limit of `Core::call` (host stack frames per guest call).
const MAX_CALL_DEPTH: u32 = 48;

pub struct Core {
    pub cpu: cpu::Cpu,
    pub memory: view::GuestView,
    pub steps: u64,
    pub max_steps: u64,
    pub current_thread_id: u64,
    /// `steps` when the host last credited instructions to the active
    /// thread's record; the difference is what it has started since.
    pub thread_steps_base: u64,
    pub completed_blocks: u64,
    /// Set by the host when the next block boundary needs host work (it
    /// then also sets `host_check_at` to 0).
    pub attention: bool,
    /// Step count at which the next block boundary returns to the host:
    /// slices, timed waits, `attention`. Starts at 0 so the first boundary
    /// reaches the host.
    pub host_check_at: u64,
    /// Set by another host thread when a better-priority guest thread waits
    /// for this core: the next block boundary returns to the host, which
    /// reschedules (the host clears it there).
    pub preempt: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Whether other host threads run guest code too (only then can
    /// `preempt` be set, so single-threaded runs skip the shared load).
    pub parallel: bool,
    /// The step count past which a block takes the exact check
    /// (`block_limit`): at most min(`max_steps`, `host_check_at`), and 0
    /// to check at the next block. Each block start compares against it
    /// alone. The host lowers it to 0 before running guest code after
    /// changing either limit (`rearm`), and a thread that sets `preempt`
    /// stores 0 into it after the flag.
    pub stop: std::sync::Arc<std::sync::atomic::AtomicU64>,
    /// Spin-poll hints (YIELD, WFE, a compare-and-swap that cannot change
    /// memory) since the host last scheduled; past SPIN_POLL_LIMIT the
    /// thread gives up the processor at its next block boundary.
    pub spin_polls: u32,
    /// `steps` when the host last scheduled this core (its slice start).
    pub slice_start: u64,
    /// Ring of the last RECENT_PCS instructions; `recent_next` counts every
    /// instruction ever recorded.
    recent: [ThreadPc; RECENT_PCS],
    recent_next: usize,
    /// The block charged by the latest `tick_block`, so a trap inside it can
    /// refund the unexecuted tail: its last instruction's address in the
    /// low 40 bits (guest addresses fit) and its instruction count above;
    /// 0 when no block is charged. One store per block.
    block_tag: u64,
    pub physical_counter: PhysicalCounter,
    /// Hits of traced blocks (see [`Core::trace_hit`]), the first
    /// TRACE_LIMIT in full; `trace_count` counts them all.
    pub trace: Vec<TraceHit>,
    pub trace_count: u64,
    /// Guest calls running in nested host frames (`call`).
    call_depth: u32,
}

impl Core {
    pub fn new(memory: view::GuestView) -> Self {
        Self {
            cpu: cpu::Cpu::default(),
            memory,
            steps: 0,
            max_steps: 0,
            current_thread_id: 0,
            thread_steps_base: 0,
            completed_blocks: 0,
            attention: true,
            host_check_at: 0,
            preempt: Default::default(),
            parallel: false,
            stop: Default::default(),
            spin_polls: 0,
            slice_start: 0,
            recent: [ThreadPc::default(); RECENT_PCS],
            recent_next: 0,
            block_tag: 0,
            physical_counter: PhysicalCounter::default(),
            trace: Vec::new(),
            trace_count: 0,
            call_depth: 0,
        }
    }

    /// A guest call (BL/BLR) that just set the PC to its callee and the
    /// link register to `return_to`: run the callee's windows in nested
    /// host frames until it returns there, instead of returning to the
    /// dispatcher at every window exit. Only an optimization: the PC alone
    /// says where execution continues, so returning early (no window for
    /// the PC, the nesting limit, a trap unwinding to the host) leaves the
    /// rest to the dispatcher.
    #[inline]
    pub fn call(&mut self, return_to: u64) -> Result<(), Trap> {
        let Some(table) = WINDOWS.get() else {
            return Ok(());
        };
        if self.call_depth >= MAX_CALL_DEPTH {
            return Ok(());
        }
        self.call_depth += 1;
        let result = loop {
            let pc = self.cpu.pc;
            if pc == return_to {
                break Ok(());
            }
            let function = (pc >> table.shift)
                .checked_sub(table.first)
                .and_then(|index| table.functions.get(index as usize).copied().flatten());
            let Some(function) = function else {
                break Ok(());
            };
            // Each window runs at least one block (or traps), and every
            // block boundary checks for host work: this loop yields.
            if let Err(trap) = function(self) {
                break Err(trap);
            }
        };
        self.call_depth -= 1;
        result
    }

    /// As `call`, but runs `function` first: the window function holding
    /// the callee's PC, as the window table would give. Generated code
    /// passes it for a BL to a known translated function, skipping the
    /// table lookup and the indirect call. Same depth limit, traps and
    /// return: Ok can still mean the callee left early (a host function,
    /// the depth limit), and the caller checks the PC as after `call`.
    /// Only this fast path is inlined at each call site; continuing
    /// through the window table is out of line.
    #[inline]
    pub fn call_window(&mut self, return_to: u64, function: WindowFn) -> Result<(), Trap> {
        if self.call_depth >= MAX_CALL_DEPTH || self.cpu.pc == return_to {
            return Ok(());
        }
        self.call_depth += 1;
        let result = function(self);
        self.call_depth -= 1;
        match result {
            Ok(()) if self.cpu.pc != return_to => self.continue_call(return_to),
            other => other,
        }
    }

    /// A BLR that just set the PC to its target and the link register to
    /// `return_to`: as `call`, but a target that is a lifted function's
    /// entry runs that function (`call_window`), found through the call
    /// site's `cache` (its last two targets) or else by a search of the
    /// installed entries.
    #[inline]
    pub fn call_indirect(&mut self, return_to: u64, cache: &CallCache) -> Result<(), Trap> {
        use std::sync::atomic::Ordering::Relaxed;
        let pc = self.cpu.pc;
        let mask = (1u64 << CACHE_PC_BITS) - 1;
        let mut word = cache.0[0].load(Relaxed);
        if word & mask != pc || pc > mask {
            let second = cache.0[1].load(Relaxed);
            if second & mask == pc && pc <= mask {
                word = second;
            } else {
                word = 0;
                if pc <= mask {
                    // A target without a function is remembered too
                    // (index 0).
                    word = pc;
                    if let Some(index) = function_entry(pc)
                        && (index as u64) < (1 << (64 - CACHE_PC_BITS)) - 1
                    {
                        word |= (index as u64 + 1) << CACHE_PC_BITS;
                    }
                    let first = cache.0[0].load(Relaxed);
                    cache.0[1].store(first, Relaxed);
                    cache.0[0].store(word, Relaxed);
                }
            }
        }
        match (word >> CACHE_PC_BITS).checked_sub(1) {
            Some(index) if let Some(table) = FUNCTION_ENTRIES.get() => {
                self.call_window(return_to, table.functions[index as usize])
            }
            _ => self.call(return_to),
        }
    }

    /// Runs the lifted function (or resume function) installed for the
    /// current PC, if any (`install_function_entries`); none leaves the PC
    /// as it is.
    #[inline]
    pub fn run_function_at_pc(&mut self) -> Result<(), Trap> {
        match function_entry(self.cpu.pc) {
            Some(index) if let Some(table) = FUNCTION_ENTRIES.get() => {
                (table.functions[index])(self)
            }
            _ => Ok(()),
        }
    }

    /// The rest of a `call_window` whose callee left its window before
    /// returning: as `call`, through the window table.
    #[cold]
    #[inline(never)]
    fn continue_call(&mut self, return_to: u64) -> Result<(), Trap> {
        self.call(return_to)
    }

    /// Per-instruction accounting. Thread-state checks happen in the host at
    /// block boundaries, which is the only place that state can change. The
    /// common path is a budget compare, an alignment check and a ring store.
    /// Execute permission is checked by the host where it enters generated
    /// code (see `enter_window`).
    #[inline(always)]
    pub fn tick(&mut self) -> Result<(), Trap> {
        let pc = self.cpu.pc;
        if self.steps >= self.max_steps || pc & 3 != 0 {
            return self.tick_slow();
        }
        self.count_instruction(pc);
        Ok(())
    }

    /// Entry into translated code at the current PC: alignment and the
    /// recent-PC ring. Split window functions call this once on entry;
    /// single dispatch functions call it for every block. The execute
    /// permission of the PC's page is the host's to check before it enters
    /// generated code: translated blocks only branch to other translated
    /// code, which the loader maps executable, and permissions change only
    /// in SVCs, which return to the host.
    #[inline(always)]
    pub fn enter_window(&mut self) -> Result<(), Trap> {
        let pc = self.cpu.pc;
        if pc & 3 != 0 {
            return self.enter_window_slow();
        }
        self.record_recent(pc);
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn enter_window_slow(&mut self) -> Result<(), Trap> {
        let pc = self.cpu.pc;
        if !pc.is_multiple_of(4) {
            return Err(Trap::InvalidState {
                message: format!("unaligned instruction address {pc:#x}"),
            });
        }
        self.record_recent(pc);
        Ok(())
    }

    #[inline(always)]
    fn record_recent(&mut self, pc: u64) {
        self.recent[self.recent_next % RECENT_PCS] = ThreadPc {
            thread_id: self.current_thread_id,
            pc,
        };
        self.recent_next = self.recent_next.wrapping_add(1);
    }

    /// Accounting for a straight-line block of `count` instructions starting
    /// at the current PC, charged once on entry. Generated code enters blocks
    /// only at their start, and SVCs and host boundaries end blocks, so budget
    /// and preemption keep their meaning at block granularity. Execute checks
    /// happen in `enter_window`.
    #[inline(always)]
    pub fn tick_block(&mut self, count: u64) -> Result<(), Trap> {
        self.tick_block_at(self.cpu.pc, count)
    }

    /// `tick_block` for a block at `pc`, which must be the current PC;
    /// translated code passes it as a constant, saving the PC's reload.
    /// A block at a boundary (`steps` at or past `host_check_at`, or a
    /// preemption) returns to the host before it runs, charging nothing:
    /// the boundary the end of the previous block would have taken.
    #[inline(always)]
    pub fn tick_block_at(&mut self, pc: u64, count: u64) -> Result<(), Trap> {
        if self.steps + count > self.stop.load(std::sync::atomic::Ordering::Relaxed) {
            return self.block_limit(pc, count, true);
        }
        self.steps += count;
        self.block_tag = (pc + 4 * (count - 1)) | count << BLOCK_TAG_SHIFT;
        Ok(())
    }

    /// `tick_block_at` for a block execution cannot resume at (generated
    /// code inlined it into its only predecessor): it never takes a host
    /// boundary, only the budget's trap; the next block that can take one
    /// does.
    #[inline(always)]
    pub fn tick_inline_block_at(&mut self, pc: u64, count: u64) -> Result<(), Trap> {
        if self.steps + count > self.stop.load(std::sync::atomic::Ordering::Relaxed) {
            return self.block_limit(pc, count, false);
        }
        self.steps += count;
        self.block_tag = (pc + 4 * (count - 1)) | count << BLOCK_TAG_SHIFT;
        Ok(())
    }

    /// `tick_block_at` for a block nothing in which can return an error
    /// after this charge (generated code checks): no trap is ever settled
    /// inside it, so it stores no block tag.
    #[inline(always)]
    pub fn tick_untagged_block_at(&mut self, pc: u64, count: u64) -> Result<(), Trap> {
        if self.steps + count > self.stop.load(std::sync::atomic::Ordering::Relaxed) {
            return self.block_limit(pc, count, true);
        }
        self.steps += count;
        Ok(())
    }

    /// `tick_inline_block_at` without the block tag, as
    /// `tick_untagged_block_at`.
    #[inline(always)]
    pub fn tick_untagged_inline_block_at(&mut self, pc: u64, count: u64) -> Result<(), Trap> {
        if self.steps + count > self.stop.load(std::sync::atomic::Ordering::Relaxed) {
            return self.block_limit(pc, count, false);
        }
        self.steps += count;
        Ok(())
    }

    /// The fast half of a block's charge: true when `stop` clears the
    /// block and it is charged (tagged when `tagged`, as `tick_block_at`
    /// or `tick_untagged_block_at`); false, charging nothing, when the
    /// exact checks must run (`charge_block_slow`). Generated code keeps
    /// the `Result` of those checks off this path, so the common case is
    /// a compare and a store.
    #[inline(always)]
    pub fn charge_block_at(&mut self, pc: u64, count: u64, tagged: bool) -> bool {
        if self.steps + count > self.stop.load(std::sync::atomic::Ordering::Relaxed) {
            return false;
        }
        self.steps += count;
        if tagged {
            self.block_tag = (pc + 4 * (count - 1)) | count << BLOCK_TAG_SHIFT;
        }
        true
    }

    /// The slow half of a block's charge, after `charge_block_at` returned
    /// false: the exact checks of `tick_block_at` (`boundary`) or
    /// `tick_inline_block_at`.
    #[cold]
    #[inline(never)]
    pub fn charge_block_slow(&mut self, pc: u64, count: u64, boundary: bool) -> Result<(), Trap> {
        self.block_limit(pc, count, boundary)
    }

    /// The exact checks for a block `stop` does not clear: the budget,
    /// and where `boundary` allows one, a host boundary or a preemption;
    /// otherwise the block runs.
    #[cold]
    #[inline(never)]
    fn block_limit(&mut self, pc: u64, count: u64, boundary: bool) -> Result<(), Trap> {
        use std::sync::atomic::Ordering;
        if self.steps + count > self.max_steps {
            return self.block_budget_exhausted();
        }
        if !boundary {
            self.steps += count;
            self.block_tag = (pc + 4 * (count - 1)) | count << BLOCK_TAG_SHIFT;
            return Ok(());
        }
        // Stored before the flag is read: a preemption setting the flag
        // after the read stores 0 after this.
        self.stop
            .store(self.max_steps.min(self.host_check_at), Ordering::SeqCst);
        if self.steps >= self.host_check_at
            || (self.parallel && self.preempt.load(Ordering::SeqCst))
        {
            self.block_tag = 0;
            self.cpu.pc = pc;
            return Err(Trap::HostBoundary);
        }
        self.steps += count;
        self.block_tag = (pc + 4 * (count - 1)) | count << BLOCK_TAG_SHIFT;
        Ok(())
    }

    /// The host changed `max_steps` or `host_check_at` (or may have):
    /// the next block takes the exact checks, which set `stop` again.
    #[inline]
    pub fn rearm(&self) {
        self.stop.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    #[cold]
    #[inline(never)]
    fn block_budget_exhausted(&mut self) -> Result<(), Trap> {
        // Nothing of this block is charged.
        self.block_tag = 0;
        Err(Trap::Budget {
            pc: self.cpu.pc,
            steps: self.steps,
        })
    }

    #[inline(always)]
    fn count_instruction(&mut self, pc: u64) {
        self.steps += 1;
        self.recent[self.recent_next % RECENT_PCS] = ThreadPc {
            thread_id: self.current_thread_id,
            pc,
        };
        self.recent_next = self.recent_next.wrapping_add(1);
    }

    /// Budget and alignment.
    #[cold]
    #[inline(never)]
    fn tick_slow(&mut self) -> Result<(), Trap> {
        let pc = self.cpu.pc;
        if self.steps >= self.max_steps {
            return Err(Trap::Budget {
                pc,
                steps: self.steps,
            });
        }
        if !pc.is_multiple_of(4) {
            return Err(Trap::InvalidState {
                message: format!("unaligned instruction address {pc:#x}"),
            });
        }
        self.count_instruction(pc);
        Ok(())
    }

    /// Called by the host when a trap leaves generated code: an instruction
    /// that trapped inside the current block keeps its own count, and the
    /// instructions after it, charged on block entry, are refunded. The PC of
    /// a trapping instruction is exact, so counts after faults and SVCs match
    /// per-instruction accounting.
    pub fn settle_block_trap(&mut self) {
        let pc = self.cpu.pc;
        let end = self.block_tag & ((1 << BLOCK_TAG_SHIFT) - 1);
        let count = self.block_tag >> BLOCK_TAG_SHIFT;
        if count != 0 && (end - 4 * (count - 1)..=end).contains(&pc) {
            let unexecuted = (end - pc) / 4;
            self.steps -= unexecuted;
        }
        self.block_tag = 0;
    }

    /// Forgets the charged block, for generated code that counted a trap's
    /// instructions exactly itself: `settle_block_trap` then refunds
    /// nothing.
    #[inline]
    pub fn clear_block_tag(&mut self) {
        self.block_tag = 0;
    }

    /// The most recent instructions or block starts, oldest first (any thread).
    pub fn recent_thread_pcs(&self) -> Vec<ThreadPc> {
        let count = self.recent_next.min(RECENT_PCS);
        (self.recent_next - count..self.recent_next)
            .map(|index| self.recent[index % RECENT_PCS])
            .collect()
    }

    /// The most recent instruction addresses, oldest first (any thread).
    pub fn recent_pcs(&self) -> impl Iterator<Item = u64> + '_ {
        self.recent_thread_pcs().into_iter().map(|entry| entry.pc)
    }

    /// SVC: the host performs the call, sets the PC to the next instruction
    /// and completes the block.
    #[inline]
    pub fn svc(&mut self, number: u16) -> Result<(), Trap> {
        Err(Trap::SupervisorCall { number })
    }

    /// Read the modeled physical counter once (MRS CNTPCT_EL0).
    #[inline]
    pub fn physical_counter_ticks(&mut self) -> u64 {
        self.physical_counter.read(self.steps)
    }

    /// A spin-wait poll: a thread polling memory another thread must change
    /// gets nowhere on this single host processor, so after a few polls its
    /// slice ends at the next block boundary.
    #[inline(always)]
    pub fn spin_hint(&mut self) {
        self.spin_polls += 1;
        if self.spin_polls >= SPIN_POLL_LIMIT {
            self.host_check_at = self.host_check_at.min(self.steps);
            self.rearm();
        }
    }

    /// Record entry into a traced block. The lifter emits this call only at
    /// the block starts it was asked to trace.
    #[cold]
    #[inline(never)]
    pub fn trace_hit(&mut self) {
        self.trace_count += 1;
        if self.trace.len() < TRACE_LIMIT {
            let regs = &self.cpu.regs;
            self.trace.push(TraceHit {
                thread_id: self.current_thread_id,
                pc: self.cpu.pc,
                steps: self.steps,
                x: [regs[0], regs[1], regs[2], regs[3]],
                lr: regs[30],
            });
        }
    }

    /// The end of a block. Host boundaries and preemptions are taken at
    /// the start of the next block (`tick_block_at`), so nothing is
    /// checked here.
    #[inline(always)]
    pub fn finish_block(&mut self) -> Result<(), Trap> {
        Ok(())
    }
}

#[cfg(all(test, any(target_os = "linux", windows)))]
mod block_accounting_tests {
    use super::*;

    #[test]
    fn a_boundary_before_a_block_charges_and_refunds_nothing() {
        let memory = memory::Memory::new(0x1_0000_0000);
        let mut core = Core::new(memory.view());
        core.max_steps = u64::MAX;
        core.host_check_at = 3;
        core.tick_block_at(0x1000, 3).unwrap();
        assert!(core.finish_block().is_ok());
        // The block loops to its own start: the boundary is taken there,
        // before it runs again.
        core.cpu.pc = 0x1000;
        assert!(matches!(
            core.tick_block_at(0x1000, 3),
            Err(Trap::HostBoundary)
        ));
        core.settle_block_trap();
        assert_eq!(core.steps, 3);
        // A trap inside a block still charges only what ran.
        core.host_check_at = u64::MAX;
        core.rearm();
        core.tick_block_at(0x2000, 4).unwrap();
        core.cpu.pc = 0x2004;
        core.settle_block_trap();
        assert_eq!(core.steps, 3 + 2);
    }

    #[test]
    fn a_budget_trap_at_a_block_start_charges_nothing() {
        let memory = memory::Memory::new(0x1_0000_0000);
        let mut core = Core::new(memory.view());
        core.max_steps = 5;
        core.host_check_at = u64::MAX;
        core.tick_block_at(0x1000, 4).unwrap();
        core.cpu.pc = 0x1010;
        assert!(matches!(
            core.tick_block_at(0x1010, 2),
            Err(Trap::Budget { .. })
        ));
        core.settle_block_trap();
        assert_eq!(core.steps, 4);
    }

    #[test]
    fn a_preemption_stops_the_next_block() {
        let memory = memory::Memory::new(0x1_0000_0000);
        let mut core = Core::new(memory.view());
        core.max_steps = u64::MAX;
        core.host_check_at = u64::MAX;
        core.parallel = true;
        core.tick_block_at(0x1000, 2).unwrap();
        // Another thread preempts: the flag, then the limit.
        core.preempt
            .store(true, std::sync::atomic::Ordering::SeqCst);
        core.stop.store(0, std::sync::atomic::Ordering::SeqCst);
        core.cpu.pc = 0x1008;
        assert!(matches!(
            core.tick_block_at(0x1008, 2),
            Err(Trap::HostBoundary)
        ));
        assert_eq!(core.steps, 2);
    }
}
