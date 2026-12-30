// Every unwrap below is on `write!`/`writeln!` into a `String`, which cannot fail.
#![allow(clippy::unwrap_used)]

//! Ahead-of-time discovery and Rust emission. Generated execution contains no decoder.

use crate::aarch64::{
    self, Address, AtomicOp, BitfieldOp, CompareOperand, Instruction, LogicalOp, MemoryOp, WideOp,
    Writeback,
};
use crate::simd::SimdOp;
use anyhow::{Context, Result, bail};
use serde::{Serialize, ser::SerializeStruct};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt::Write;
use std::sync::Arc;

/// Keep the host compiler's largest generated function bounded. Small
/// translations retain the direct single-function form to avoid extra dispatch.
pub const MAX_BLOCKS_PER_FUNCTION: usize = 128;
/// Guest address window (4 KiB) per generated dispatch function.
const WINDOW_BITS: u32 = 12;
/// Split crates use 1 KiB windows: densely seeded windows of FP-heavy code
/// otherwise produce single functions too large to compile in bounded memory.
pub(crate) const SPLIT_WINDOW_BITS: u32 = 10;

const REGION_CRATE_BITS: u32 = 40;

/// A region can be split over several crates. The low bits always give
/// the region whose options selected this code, even for a later piece.
pub const fn source_region(crate_id: u64) -> u64 {
    crate_id & ((1 << REGION_CRATE_BITS) - 1)
}

#[path = "byte_runs.rs"]
mod byte_runs;
#[path = "regalloc.rs"]
mod regalloc;
pub use regalloc::{
    FUNCTION_BYTES, FUNCTION_INSTRUCTIONS, take_capped_functions, take_split_functions,
};

#[derive(Clone, Debug)]
pub struct CodeRegion {
    pub name: String,
    pub base: u64,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct TranslatedInstruction {
    pub pc: u64,
    pub word: u32,
    pub instruction: Instruction,
}

impl TranslatedInstruction {
    /// Format the instruction when a diagnostic needs it.
    pub fn disassembly(&self) -> String {
        aarch64::disassemble(self.word, self.pc)
    }
}

impl Serialize for TranslatedInstruction {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut record = serializer.serialize_struct("TranslatedInstruction", 4)?;
        record.serialize_field("pc", &self.pc)?;
        record.serialize_field("word", &self.word)?;
        record.serialize_field("instruction", &self.instruction)?;
        record.serialize_field("disassembly", &self.disassembly())?;
        record.end()
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct BasicBlock {
    pub start: u64,
    pub instructions: Vec<TranslatedInstruction>,
}

#[derive(Clone, Debug)]
pub struct Translation {
    pub instructions: BTreeMap<u64, TranslatedInstruction>,
    pub blocks: Vec<BasicBlock>,
    pub entries: Vec<u64>,
    pub unresolved_targets: Vec<u64>,
    pub truncated: bool,
    /// Recovered jump tables: BR address -> number of distinct case targets.
    pub jump_tables: BTreeMap<u64, usize>,
    /// Every recovered jump-table case target (reached by an indirect branch).
    pub indirect_targets: BTreeSet<u64>,
    /// The case targets of each recovered jump table, by its BR's address.
    pub jump_table_cases: BTreeMap<u64, Vec<u64>>,
    /// Predicted 64-bit words of data the guest's dynamic linker writes
    /// (GOT slots), by address: what the loader's relocations say it will
    /// store there. Empty unless the caller fills it after discovery. A
    /// prediction only chooses a guarded fast path (see `plt_stubs`); the
    /// word in guest memory decides where execution goes.
    pub got_words: BTreeMap<u64, u64>,
    /// The deferred roots discovery was given (relocation targets, address
    /// constants, prologue candidates) that start translated code, whether
    /// or not discovery had reached them first (`entries` holds only those
    /// it had not).
    pub deferred_roots: BTreeSet<u64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct UnsupportedSite {
    pub pc: u64,
    pub word: u32,
    pub disassembly: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct TranslationReport {
    pub translated_instructions: usize,
    pub supported_instructions: usize,
    pub unsupported_instructions: usize,
    /// UDF sites: translated as an explicit undefined-instruction stop.
    pub undefined_instructions: usize,
    pub block_count: usize,
    pub entries: Vec<u64>,
    pub unresolved_targets: Vec<u64>,
    pub truncated: bool,
    pub jump_tables: usize,
    pub jump_table_targets: usize,
    pub unsupported: Vec<UnsupportedSite>,
}

impl Translation {
    pub fn report(&self) -> TranslationReport {
        let unsupported: Vec<_> = self
            .instructions
            .values()
            .filter(|record| record.instruction == Instruction::Unsupported)
            .map(|record| UnsupportedSite {
                pc: record.pc,
                word: record.word,
                disassembly: record.disassembly(),
            })
            .collect();
        TranslationReport {
            translated_instructions: self.instructions.len(),
            supported_instructions: self.instructions.len() - unsupported.len(),
            unsupported_instructions: unsupported.len(),
            undefined_instructions: self
                .instructions
                .values()
                .filter(|record| record.instruction == Instruction::Undefined)
                .count(),
            block_count: self.blocks.len(),
            entries: self.entries.clone(),
            unresolved_targets: self.unresolved_targets.clone(),
            truncated: self.truncated,
            jump_tables: self.jump_tables.len(),
            jump_table_targets: self.jump_tables.values().sum(),
            unsupported,
        }
    }
}

pub fn discover(
    regions: &[CodeRegion],
    entries: &[u64],
    max_instructions: usize,
) -> Result<Translation> {
    discover_prioritized(regions, entries, &[], &BTreeSet::new(), max_instructions)
}

/// Two-phase discovery: `entries` are explored to completion (or the limit)
/// before any `deferred` root is queued. Deferred roots are data-derived
/// candidates (e.g. relocation targets); unreadable ones are skipped rather
/// than rejected, and those queued become dispatch entries like the others.
/// `host_entries` are addresses the runtime handles as host functions: they are
/// never translated, so every branch or fallthrough reaching one returns to the
/// host loop.
pub fn discover_prioritized(
    regions: &[CodeRegion],
    entries: &[u64],
    deferred: &[u64],
    host_entries: &BTreeSet<u64>,
    max_instructions: usize,
) -> Result<Translation> {
    discover_with_tables(
        regions,
        &[],
        entries,
        deferred,
        host_entries,
        max_instructions,
    )
}

/// `discover_prioritized`, also following compiler-generated jump tables
/// stored in the read-only `data` regions (see `jump_table_targets`).
pub fn discover_with_tables(
    regions: &[CodeRegion],
    data: &[CodeRegion],
    entries: &[u64],
    deferred: &[u64],
    host_entries: &BTreeSet<u64>,
    max_instructions: usize,
) -> Result<Translation> {
    if max_instructions == 0 {
        bail!("translation instruction limit must be nonzero");
    }
    if entries.is_empty() {
        bail!("at least one translation entry is required");
    }
    let mut ranges = Vec::new();
    for region in regions {
        if region.base & 3 != 0 {
            bail!("code region {} is not instruction aligned", region.name);
        }
        let end = region
            .base
            .checked_add(region.bytes.len() as u64)
            .context("code region address overflow")?;
        ranges.push((region.base, end, region.name.as_str()));
    }
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            bail!("overlapping code regions {} and {}", pair[0].2, pair[1].2);
        }
    }
    let read_word = |pc: u64| -> Option<u32> {
        if pc & 3 != 0 {
            return None;
        }
        regions.iter().find_map(|region| {
            let offset = usize::try_from(pc.checked_sub(region.base)?).ok()?;
            let bytes = region.bytes.get(offset..offset.checked_add(4)?)?;
            Some(u32::from_le_bytes(bytes.try_into().ok()?))
        })
    };
    for &entry in entries {
        if read_word(entry).is_none() {
            bail!("entry {entry:#x} is outside aligned executable bytes");
        }
    }
    let mut pending: VecDeque<u64> = entries.iter().copied().collect();
    let mut instructions = BTreeMap::new();
    let mut starts: BTreeSet<u64> = entries.iter().copied().collect();
    let mut unresolved = BTreeSet::new();
    let mut truncated = false;
    let mut all_entries = entries.to_vec();
    let mut deferred_queued = deferred.is_empty();
    let mut jump_tables = BTreeMap::new();
    let mut jump_table_cases = BTreeMap::new();
    let mut indirect_targets = BTreeSet::new();
    loop {
        let pc = match pending.pop_front() {
            Some(pc) => pc,
            None if !deferred_queued => {
                deferred_queued = true;
                for &root in deferred {
                    if read_word(root).is_some() && !instructions.contains_key(&root) {
                        starts.insert(root);
                        all_entries.push(root);
                        pending.push_back(root);
                    }
                }
                continue;
            }
            None => break,
        };
        if instructions.contains_key(&pc) || unresolved.contains(&pc) || host_entries.contains(&pc)
        {
            continue;
        }
        let Some(word) = read_word(pc) else {
            unresolved.insert(pc);
            continue;
        };
        if instructions.len() == max_instructions {
            truncated = true;
            break;
        }
        let instruction = aarch64::decode(word, pc);
        if instruction.ends_block() {
            let mut successors = instruction.successors(pc);
            if is_plain_br(word) {
                let targets = jump_table_targets(pc, &read_word, regions, data);
                if !targets.is_empty() {
                    jump_tables.insert(pc, targets.len());
                    jump_table_cases.insert(pc, targets.clone());
                    indirect_targets.extend(targets.iter().copied());
                    successors.extend(targets);
                }
            }
            starts.extend(successors.iter().copied());
            pending.extend(successors);
        } else {
            pending.push_back(pc.wrapping_add(4));
        }
        instructions.insert(
            pc,
            TranslatedInstruction {
                pc,
                word,
                instruction,
            },
        );
    }
    let mut blocks: Vec<BasicBlock> = Vec::new();
    for record in instructions.values() {
        let append = blocks.last().is_some_and(|block| {
            let previous = block
                .instructions
                .last()
                .expect("blocks start with one instruction");
            previous.pc.checked_add(4) == Some(record.pc)
                && !previous.instruction.ends_block()
                && !starts.contains(&record.pc)
                // A straight-line run never crosses a dispatch window, so
                // one block cannot grow a window function without bound.
                && record.pc & ((1 << SPLIT_WINDOW_BITS) - 1) != 0
        });
        if append {
            blocks
                .last_mut()
                .expect("append implies a last block")
                .instructions
                .push(record.clone());
        } else {
            blocks.push(BasicBlock {
                start: record.pc,
                instructions: vec![record.clone()],
            });
        }
    }
    let deferred_roots: BTreeSet<u64> = deferred
        .iter()
        .copied()
        .filter(|root| instructions.contains_key(root))
        .collect();
    Ok(Translation {
        instructions,
        blocks,
        entries: all_entries,
        unresolved_targets: unresolved.into_iter().collect(),
        truncated,
        jump_tables,
        indirect_targets,
        jump_table_cases,
        got_words: BTreeMap::new(),
        deferred_roots,
    })
}

/// BR Xn (not BLR, RET or the authenticated forms).
fn is_plain_br(word: u32) -> bool {
    word & 0xffff_fc1f == 0xd61f_0000
}

/// Cases of an index masked by `and Rd, Rn, #(2^k - 1)` (AND immediate with
/// rotation 0 and a run of k low ones): 2^k, or None for other words.
fn low_mask_cases(word: u32) -> Option<u64> {
    if word & 0x7f80_0000 != 0x1200_0000 || (word >> 16) & 0x3f != 0 {
        return None;
    }
    let (sf, n) = (word >> 31, (word >> 22) & 1);
    let ones = (word >> 10) & 0x3f;
    // Up to 16 low ones: wider masks (`and x, x, #0xffffffff`) are
    // zero-extensions, not bounds.
    if n != sf || ones >= 16 {
        return None;
    }
    Some(1 << (ones + 1))
}

/// Most cases a recovered jump table may have.
const MAX_JUMP_TABLE_ENTRIES: u64 = 65536;
/// Instructions after a dispatch searched for a hoisted table address.
const HOISTED_TABLE_WINDOW: u64 = 1024;
/// Entries read from an unsigned byte table whose bound is not found.
const UNBOUNDED_BYTE_TABLE_ENTRIES: u64 = 64;
/// Entries read from an unsigned halfword table whose bound is not found.
const UNBOUNDED_HALFWORD_TABLE_ENTRIES: u64 = 128;
/// How far back from the BR the table setup is searched, in instructions.
/// OoT's vertex-format decoder (main+0x191e3d0) sets its table base 184
/// instructions before the dispatch, above a long loop body.
const JUMP_TABLE_WINDOW: u64 = 512;

/// Case targets of a compiler-generated jump table ending in `br` at `pc`:
///
/// ```text
///   cmp   wIdx, #N ; b.hi default     (or b.hs with #N+1)
///   adrp  xTab, table ; add xTab, xTab, #lo
///   ldr{b,h,sb,sh,w,sw} wE, [xTab, xIdx, lsl #s]
///   adr   xBase, anchor               (or the table itself as base)
///   add   xT, xBase, xE, {lsl,sxtw,uxtw} #k
///   br    xT
/// ```
///
/// Instructions are matched by raw encoding while scanning backwards in
/// address order, so setup hoisted out of a loop (straight-line code above the
/// loop head) is still found. Any write to a tracked register by an
/// unrecognized instruction abandons the match. A wrong match only adds
/// discovery roots: blocks run solely when guest control reaches them.
fn jump_table_targets(
    pc: u64,
    read_word: &dyn Fn(u64) -> Option<u32>,
    regions: &[CodeRegion],
    data: &[CodeRegion],
) -> Vec<u64> {
    jump_table(pc, read_word, regions, data).unwrap_or_default()
}

/// Destination register of an instruction that writes a general register,
/// for the instruction classes a jump-table scan must not skip over. None for
/// stores, branches, compares and other instructions without a destination.
fn written_register(word: u32) -> Option<u8> {
    let rd = (word & 31) as u8;
    let rs = ((word >> 16) & 31) as u8;
    let class = (word >> 25) & 0xf;
    // MRS writes Rt.
    if word & 0xfff0_0000 == 0xd530_0000 {
        return Some(rd);
    }
    // Loads and stores. SIMD&FP transfers (bit 26) write no general register.
    if class & 0b0101 == 0b0100 {
        if (word >> 26) & 1 == 1 {
            return None;
        }
        if word & 0x3800_0000 == 0x3800_0000 {
            // Atomic memory operations (LDADD, SWP, ...: bit 21 set, bits
            // 11:10 clear) load into Rt whatever their acquire and release
            // bits (22, 23), which the plain forms' opc field would read
            // as a store. LDRAA and LDRAB (bits 21 and 10 set, size 11)
            // load into Rt too.
            if (word >> 24) & 3 == 0 && (word >> 21) & 1 == 1 {
                match (word >> 10) & 3 {
                    0b00 => return Some(rd),
                    0b01 | 0b11 if word >> 30 == 3 => return Some(rd),
                    _ => {}
                }
            }
            // Single register (immediate, register offset, pre/post-index):
            // opc 00 is a store, and size 11 with opc 10 is PRFM, whose Rt
            // names a prefetch operation (PLDL1KEEP is 0), not a register.
            let opc = (word >> 22) & 3;
            return (opc != 0 && !(word >> 30 == 3 && opc == 2)).then_some(rd);
        }
        if word & 0x3f00_0000 == 0x0800_0000 {
            // Exclusives and compare-and-swap. CAS{A,L,AL}{B,H} and CASP
            // (bit 23 and 21 set) write the compare register Rs; STXR and
            // STLXR (o2 and L clear) write their status register Rs; the
            // other loads (L set) write Rt.
            let (o2, load, o1) = ((word >> 23) & 1, (word >> 22) & 1, (word >> 21) & 1);
            // CASP{A,L,AL} (o2 clear, o1 set, Rt2 all ones) writes Rs too.
            let casp = o2 == 0 && o1 == 1 && (word >> 10) & 31 == 31 && word >> 31 == 0;
            return match (o2, load, o1) {
                (1, _, 1) => Some(rs),
                _ if casp => Some(rs),
                (0, 0, _) => Some(rs),
                (_, 1, _) => Some(rd),
                _ => None,
            };
        }
        let load = if word & 0x3800_0000 == 0x2800_0000 {
            // Pairs: L bit. Only the first destination is reported; a
            // jump-table scan never tracks a pair's second one.
            (word >> 22) & 1 == 1
        } else {
            // Literal loads; opc 11 is PRFM (literal).
            word & 0x3b00_0000 == 0x1800_0000 && word >> 30 != 3
        };
        return load.then_some(rd);
    }
    // CCMP and CCMN (register and immediate) set only the flags: their Rd
    // field is the NZCV immediate, not a register.
    if word & 0x3fe0_0000 == 0x3a40_0000 {
        return None;
    }
    // PAC*, AUT* and XPAC* (data processing, one source, 0xdac1_xxxx) leave
    // their register unchanged with every key disabled, as the guest runs.
    if word & 0xffff_0000 == 0xdac1_0000 {
        return None;
    }
    // Data processing (immediate and register): every form writes Rd except
    // flag-setting compares that target the zero register.
    if class & 0b1110 == 0b1000 || class & 0b0111 == 0b0101 {
        if (word >> 29) & 1 == 1 && rd == 31 {
            return None;
        }
        return Some(rd);
    }
    // BL, BLR, BLRAA, BLRAB, BLRAAZ and BLRABZ write the link register.
    if word & 0xfc00_0000 == 0x9400_0000
        || word & 0xffff_fc1f == 0xd63f_0000
        || word & 0xfeff_f800 == 0xd63f_0800
    {
        return Some(30);
    }
    None
}

fn jump_table(
    pc: u64,
    read_word: &dyn Fn(u64) -> Option<u32>,
    regions: &[CodeRegion],
    data: &[CodeRegion],
) -> Option<Vec<u64>> {
    let br = read_word(pc)?;
    let target_reg = ((br >> 5) & 31) as u8;
    let start = pc.saturating_sub(JUMP_TABLE_WINDOW * 4);
    // Walk back over [start, pc) once, resolving registers in dependency order.
    let want = target_reg;
    let mut stage = 0;
    let (mut base_reg, mut entry_reg, mut shift, mut sign_extend32) = (0u8, 0u8, 0u32, false);
    let (mut table_reg, mut entry_size, mut entry_signed) = (0u8, 0u64, false);
    let mut base: Option<u64> = None;
    let mut table: Option<u64> = None;
    let mut table_low: Option<u64> = None;
    let mut base_low: Option<u64> = None;
    let mut compares: Vec<(u8, u64)> = Vec::new();
    let mut index_copies: Vec<u8> = Vec::new();
    // Registers a select clamps into range against an earlier compare,
    // and whether the compare's limit is itself in range (ls/hi).
    // Registers a select clamps into range against an earlier compare:
    // (source, whether the compare's limit is itself in range (ls/hi), the
    // case the out-of-range indices take).
    let mut clamps: Vec<(u8, bool, u64)> = Vec::new();
    // The tightest bound on the index or any copy of it.
    let bound = |compares: &[(u8, u64)], copies: &[u8]| {
        compares
            .iter()
            .filter(|(register, _)| copies.contains(register))
            .map(|(_, cases)| *cases)
            .min()
    };
    let mut cursor = pc;
    while cursor > start {
        let base_done = base.is_some() || base_low == Some(u64::MAX);
        if stage == 2 && base_done && table.is_some() && bound(&compares, &index_copies).is_some() {
            break;
        }
        cursor -= 4;
        let Some(word) = read_word(cursor) else {
            break;
        };
        let rd = (word & 31) as u8;
        let rn = ((word >> 5) & 31) as u8;
        let rm = ((word >> 16) & 31) as u8;
        match stage {
            // add xT, xBase, xE, (lsl #k | sxtw/uxtw #k)
            0 => {
                if written_register(word) != Some(want) {
                    continue;
                }
                if word & 0xff20_0000 == 0x8b00_0000 && (word >> 22) & 3 == 0 {
                    shift = (word >> 10) & 63;
                } else if word & 0xffe0_0000 == 0x8b20_0000 {
                    let option = (word >> 13) & 7;
                    shift = (word >> 10) & 7;
                    sign_extend32 = match option {
                        0b110 => true,
                        0b010 | 0b011 => false,
                        _ => return None,
                    };
                } else {
                    return None;
                }
                if shift > 4 {
                    return None;
                }
                base_reg = rn;
                entry_reg = rm;
                stage = 1;
            }
            // The entry load and the base definition, in either order.
            1 | 2 => {
                let written = written_register(word);
                if written == Some(entry_reg) && entry_size == 0 {
                    // ldr{b,h,w,sb,sh,sw} (register offset)
                    let (size, signed) = match word & 0xffe0_0c00 {
                        0x3860_0800 => (1, false),
                        0x7860_0800 => (2, false),
                        0xb860_0800 => (4, false),
                        0x38e0_0800 | 0x38a0_0800 => (1, true),
                        0x78e0_0800 | 0x78a0_0800 => (2, true),
                        0xb8a0_0800 => (4, true),
                        _ => return None,
                    };
                    let scaled = (word >> 12) & 1 == 1;
                    let option = (word >> 13) & 7;
                    if !matches!(option, 0b011 | 0b010 | 0b110 | 0b111) {
                        return None;
                    }
                    if !scaled && size != 1 {
                        return None;
                    }
                    entry_size = size;
                    entry_signed = signed;
                    table_reg = rn;
                    index_copies.push(rm);
                    if table_reg == base_reg {
                        // Table-relative entries: the base is the table.
                        base_low = Some(u64::MAX);
                    }
                    stage = 2;
                    continue;
                }
                if written == Some(base_reg) && base.is_none() && base_low != Some(u64::MAX) {
                    if word & 0x9f00_0000 == 0x1000_0000 {
                        base = Some(
                            adr_target(word, cursor, false).checked_add(base_low.unwrap_or(0))?,
                        );
                        continue;
                    }
                    if word & 0xffc0_0000 == 0x9100_0000 && rn == rd && base_low.is_none() {
                        base_low = Some(u64::from((word >> 10) & 0xfff));
                        continue;
                    }
                    if word & 0x9f00_0000 == 0x9000_0000 && base_low.is_some() {
                        base = Some(adr_target(word, cursor, true).checked_add(base_low?)?);
                        continue;
                    }
                    return None;
                }
                if entry_size != 0 && written == Some(table_reg) && table.is_none() {
                    if word & 0x9f00_0000 == 0x1000_0000 {
                        table = Some(
                            adr_target(word, cursor, false).checked_add(table_low.unwrap_or(0))?,
                        );
                        continue;
                    }
                    if word & 0xffc0_0000 == 0x9100_0000 && rn == rd && table_low.is_none() {
                        table_low = Some(u64::from((word >> 10) & 0xfff));
                        continue;
                    }
                    if word & 0x9f00_0000 == 0x9000_0000 && table_low.is_some() {
                        table = Some(adr_target(word, cursor, true).checked_add(table_low?)?);
                        continue;
                    }
                    // Any other write (a call's link register, a reload):
                    // the table address comes later in program order, if
                    // anywhere (`hoisted_addresses` below).
                    break;
                }
                // Bound: `cmp wN/xN, #imm` followed by b.hi / b.hs, on the
                // index register or a register it was copied from. Copies
                // (`mov wIdx, wN`) often sit above the loop head, after the
                // compare in this backwards walk, so compares are collected
                // and matched against the copies at the end.
                // The same with the limit in a register (`mov w9, #N; cmp
                // w0, w9`, the constant from MOVZ/MOVN and MOVKs, ORR with an
                // immediate or a literal load; see `register_constant`).
                let limit = if word & 0x7f80_001f == 0x7100_001f && (word >> 22) & 1 == 0 {
                    Some(u64::from((word >> 10) & 0xfff))
                } else if word & 0x7f20_fc1f == 0x6b00_001f {
                    register_constant(read_word, cursor, rm)
                } else {
                    None
                };
                if entry_size != 0
                    && let Some(limit) = limit
                {
                    if let Some(cases) = conditional_bound(read_word, cursor, limit) {
                        compares.push((rn, cases));
                    } else if let Some(&(_, inclusive, default)) =
                        clamps.iter().find(|(register, _, _)| *register == rn)
                    {
                        let cases = if inclusive { limit + 1 } else { limit };
                        compares.push((rn, cases.max(default + 1)));
                    }
                    continue;
                }
                // `ccmp wN, #imm, #nzcv, cond` before the b.hi / b.hs: when
                // its condition fails the flags are `nzcv`, and with C set
                // and Z clear the branch to the default case is taken
                // either way, so the immediate still bounds the index (main
                // 0x71008f7e14: cmn w0, #1; ccmp w21, #9, #2, ne; b.hi).
                if entry_size != 0 && word & 0x7fe0_0c10 == 0x7a40_0800 && word & 0b0110 == 0b0010 {
                    let limit = u64::from((word >> 16) & 31);
                    if let Some(cases) = conditional_bound(read_word, cursor, limit) {
                        compares.push((rn, cases));
                    }
                    continue;
                }
                if entry_size != 0
                    && written.is_some_and(|register| index_copies.contains(&register))
                {
                    // mov wIdx, wN (ORR with the zero register, no shift).
                    if word & 0x7fe0_ffe0 == 0x2a00_03e0 {
                        index_copies.push(rm);
                    }
                    // and wIdx/xIdx, wN/xN, #(2^k - 1): the mask itself bounds
                    // the index to 2^k cases (a byte switch with no compare).
                    if let Some(cases) = low_mask_cases(word) {
                        compares.push((rd, cases));
                        index_copies.push(rn);
                    }
                    // A clamp instead of a branch to the default case:
                    // `cmp wN, #imm; csel wIdx, wN, wzr, ls` (or lo, or the
                    // operands swapped with hi/hs) keeps wN when it is in
                    // range and takes case 0 otherwise.
                    // The default case may also be a constant in a register
                    // (`mov w8, #K; csel wIdx, wN, w8, ls`): then K is one of
                    // the cases too.
                    if word & 0x7fe0_0c00 == 0x1a80_0000 {
                        let condition = (word >> 12) & 15;
                        let clamp = match condition {
                            0b1001 => Some((rn, rm, true)),
                            0b1000 => Some((rm, rn, true)),
                            0b0011 => Some((rn, rm, false)),
                            0b0010 => Some((rm, rn, false)),
                            _ => None,
                        };
                        let default = |register: u8| {
                            if register == 31 {
                                Some(0)
                            } else {
                                register_constant(read_word, cursor, register)
                                    .filter(|&value| value < MAX_JUMP_TABLE_ENTRIES)
                            }
                        };
                        if let Some((source, other, inclusive)) = clamp
                            && let Some(default) = default(other)
                        {
                            clamps.push((source, inclusive, default));
                            index_copies.push(source);
                        }
                    }
                    // Other rewrites (zero-extending `and`) keep the value.
                    continue;
                }
            }
            _ => {}
        }
    }
    // A table address hoisted out of a loop is defined after the dispatch
    // in program order (main 0x7100b83eb0 reads its table through x30, set
    // by adrp/add pairs later in the function): when the backward walk
    // found none, each address the adrp/add pairs writing the table
    // register compute in the next instructions is a candidate. Later
    // loops of the same function may hoist other tables into the same
    // register (main 0x7101862928 and 0x7101863a28 both use x4), so every
    // candidate's targets are taken; extra targets only add block entries.
    // The table register may also have been set long before the dispatch
    // and spilled and reloaded around a loop in between (main+0x1b6ca58:
    // adrp/add x17 591 instructions above its `br`, an `ldp x9, x17,
    // [sp, #0x38]` reload on a sibling path). The adrp/add pairs writing it
    // further up, in PRECEDING_TABLE_WINDOW instructions, are candidates
    // too.
    let tables = match table {
        Some(table) => vec![table],
        None if entry_size != 0 => {
            let mut tables = hoisted_addresses(pc, table_reg, read_word).unwrap_or_default();
            for address in preceding_addresses(pc, table_reg, read_word) {
                if !tables.contains(&address) {
                    tables.push(address);
                }
            }
            if tables.is_empty() {
                return None;
            }
            tables
        }
        None => return None,
    };
    let candidates = tables.len();
    // Unsigned byte or halfword entries scaled to instructions only reach
    // forward from the base, into code after the dispatch. With no bound in
    // the window (a loop counter whose exit test is elsewhere, as at main
    // 0x71009c93f0 and 0x7100b4cbac), a fixed number of entries is read
    // instead; extra targets only add block entries.
    let unbounded = !entry_signed && shift == 2 && !sign_extend32;
    let (count, exact) = match (bound(&compares, &index_copies), entry_size) {
        (Some(count), _) => (count, true),
        (None, 1) if unbounded => (UNBOUNDED_BYTE_TABLE_ENTRIES, false),
        (None, 2) if unbounded => (UNBOUNDED_HALFWORD_TABLE_ENTRIES, false),
        _ => return None,
    };
    if count == 0 || count > MAX_JUMP_TABLE_ENTRIES {
        return None;
    }
    let read_data = |address: u64, size: u64| -> Option<u64> {
        data.iter().chain(regions).find_map(|region| {
            let offset = usize::try_from(address.checked_sub(region.base)?).ok()?;
            let bytes = region
                .bytes
                .get(offset..offset.checked_add(size as usize)?)?;
            let mut value = [0u8; 8];
            value[..size as usize].copy_from_slice(bytes);
            Some(u64::from_le_bytes(value))
        })
    };
    let mut targets = Vec::new();
    for table in tables {
        let Some(table_targets) = (|| {
            let base = if base_low == Some(u64::MAX) {
                table
            } else {
                base?
            };
            let mut targets = Vec::new();
            for index in 0..count {
                let Some(raw) = read_data(table.checked_add(index * entry_size)?, entry_size)
                else {
                    if exact {
                        return None;
                    }
                    break;
                };
                let bits = entry_size * 8;
                let mut value = if entry_signed && bits < 64 {
                    (((raw << (64 - bits)) as i64) >> (64 - bits)) as u64
                } else {
                    raw
                };
                if sign_extend32 {
                    value = value as u32 as i32 as i64 as u64;
                }
                let target = base.wrapping_add(value << shift);
                if read_word(target).is_some() {
                    targets.push(target);
                } else if exact {
                    return None;
                }
            }
            Some(targets)
        })() else {
            // One candidate whose entries leave the code is not this
            // dispatch's table; a lone table must read cleanly.
            if candidates == 1 {
                return None;
            }
            continue;
        };
        targets.extend(table_targets);
    }
    if targets.is_empty() {
        return None;
    }
    targets.sort_unstable();
    targets.dedup();
    Some(targets)
}

/// The distinct addresses that `adrp reg; add reg, reg, #imm` pairs in the
/// HOISTED_TABLE_WINDOW instructions after `pc` compute, in program order.
/// An adrp of the register not followed by such an add (`adrp x8, page;
/// ldr x9, [x8, #lo]` for some other data) is no table address and is
/// skipped.
fn hoisted_addresses(
    pc: u64,
    register: u8,
    read_word: &dyn Fn(u64) -> Option<u32>,
) -> Option<Vec<u64>> {
    let mut found = Vec::new();
    for index in 1..HOISTED_TABLE_WINDOW {
        let at = pc + index * 4;
        let Some(word) = read_word(at) else {
            break;
        };
        if word & 0x9f00_0000 != 0x9000_0000 || (word & 31) as u8 != register {
            continue;
        }
        let Some(next) = read_word(at + 4) else {
            break;
        };
        let rd = (next & 31) as u8;
        let rn = ((next >> 5) & 31) as u8;
        if next & 0xffc0_0000 != 0x9100_0000 || rd != register || rn != register {
            continue;
        }
        let address = adr_target(word, at, true) + u64::from((next >> 10) & 0xfff);
        if !found.contains(&address) {
            found.push(address);
        }
    }
    (!found.is_empty()).then_some(found)
}

/// The constant register `register` holds at `pc`, from the instruction
/// before it that last wrote it, within a few dozen instructions: MOVZ or
/// MOVN with the MOVKs that follow it, ORR with an immediate from the zero
/// register, or LDR (literal). None for anything else. A wrong value only
/// misbounds a jump table, which adds or drops roots of that table.
fn register_constant(read_word: &dyn Fn(u64) -> Option<u32>, pc: u64, register: u8) -> Option<u64> {
    use crate::aarch64::{LogicalOp, WideOp};
    // MOVK fields seen so far (in reverse program order): (shift, value).
    let mut kept: Vec<(u8, u16)> = Vec::new();
    let finish = |value: u64, bits: u8, kept: &[(u8, u16)]| {
        let mut value = value;
        // The earliest MOVK in program order is applied first.
        for &(shift, field) in kept.iter().rev() {
            value = (value & !(0xffff << shift)) | (u64::from(field) << shift);
        }
        Some(if bits == 32 {
            value & 0xffff_ffff
        } else {
            value
        })
    };
    for step in 1..=32u64 {
        let at = pc.checked_sub(step * 4)?;
        let word = read_word(at)?;
        if written_register(word) != Some(register) {
            continue;
        }
        return match crate::aarch64::decode(word, at) {
            Instruction::MoveWide {
                op: WideOp::Keep,
                immediate,
                shift,
                ..
            } => {
                kept.push((shift, immediate));
                continue;
            }
            Instruction::MoveWide {
                op: WideOp::Zero,
                immediate,
                shift,
                bits,
                ..
            } => finish(u64::from(immediate) << shift, bits, &kept),
            Instruction::MoveWide {
                op: WideOp::Not,
                immediate,
                shift,
                bits,
                ..
            } => finish(!(u64::from(immediate) << shift), bits, &kept),
            Instruction::LogicalImmediate {
                op: LogicalOp::Orr,
                rn: 31,
                bits,
                mask,
                ..
            } => finish(mask, bits, &kept),
            Instruction::LoadLiteral {
                bytes,
                address,
                signed: false,
                ..
            } if kept.is_empty() => match bytes {
                4 => read_word(address).map(u64::from),
                8 => {
                    Some(u64::from(read_word(address)?) | u64::from(read_word(address + 4)?) << 32)
                }
                _ => None,
            },
            _ => None,
        };
    }
    None
}

/// Instructions before a dispatch searched for adrp/add pairs that set its
/// table register (see `preceding_addresses`).
const PRECEDING_TABLE_WINDOW: u64 = 4096;

/// The distinct addresses that `adrp reg; add reg, reg, #imm` pairs in the
/// PRECEDING_TABLE_WINDOW instructions before `pc` compute, nearest first.
/// Candidates only: a table whose entries leave the code is dropped later.
fn preceding_addresses(pc: u64, register: u8, read_word: &dyn Fn(u64) -> Option<u32>) -> Vec<u64> {
    let mut found = Vec::new();
    for index in 1..PRECEDING_TABLE_WINDOW {
        let Some(at) = pc.checked_sub(index * 4) else {
            break;
        };
        let Some(word) = read_word(at) else {
            break;
        };
        if word & 0x9f00_0000 != 0x9000_0000 || (word & 31) as u8 != register {
            continue;
        }
        let Some(next) = read_word(at + 4) else {
            continue;
        };
        let rd = (next & 31) as u8;
        let rn = ((next >> 5) & 31) as u8;
        if next & 0xffc0_0000 != 0x9100_0000 || rd != register || rn != register {
            continue;
        }
        let address = adr_target(word, at, true) + u64::from((next >> 10) & 0xfff);
        if !found.contains(&address) {
            found.push(address);
        }
    }
    found
}

fn adr_target(word: u32, pc: u64, page: bool) -> u64 {
    let immlo = u64::from((word >> 29) & 3);
    let immhi = u64::from((word >> 5) & 0x7ffff);
    let imm = (((immhi << 2) | immlo) << 43) as i64 >> 43;
    if page {
        (pc & !0xfff).wrapping_add((imm << 12) as u64)
    } else {
        pc.wrapping_add(imm as u64)
    }
}

/// Number of in-range indices for `cmp idx, #limit` at `pc`, from the
/// conditional branch that follows it within a few instructions: to the
/// default case, b.hi (idx > limit) leaves limit + 1 cases and b.hs leaves
/// limit; to the dispatch, b.ls (idx <= limit) gives limit + 1 cases and
/// b.lo limit. A wrong bound only adds or drops roots of this table.
fn conditional_bound(read_word: &dyn Fn(u64) -> Option<u32>, pc: u64, limit: u64) -> Option<u64> {
    for step in 1..=4 {
        let word = read_word(pc + step * 4)?;
        if word & 0xff00_0010 == 0x5400_0000 {
            return match word & 15 {
                8 | 9 => Some(limit + 1),
                2 | 3 => Some(limit),
                _ => None,
            };
        }
    }
    None
}

/// A register read resolved at generation time (Cpu::read_reg semantics):
/// register 31 is SP or zero, and 32-bit reads take the low word.
fn reg(index: u8, bits: u8, sp: bool) -> String {
    let place = match (index, sp) {
        (31, false) => return "0u64".into(),
        (31, true) => "m.cpu.sp".to_string(),
        _ => format!("m.cpu.regs[{index}]"),
    };
    if bits == 64 {
        place
    } else {
        format!("({place} & {:#x})", (1u64 << bits) - 1)
    }
}
/// A register write resolved at generation time (Cpu::write_reg semantics):
/// a 32-bit write zero-extends, and XZR discards the (still evaluated) value.
fn put(output: &mut String, index: u8, bits: u8, sp: bool, value: &str) {
    let masked = if bits == 64 {
        value.to_string()
    } else {
        format!("({value}) & {:#x}", (1u64 << bits) - 1)
    };
    match (index, sp) {
        (31, false) => writeln!(output, "                let _ = {value};"),
        (31, true) => writeln!(output, "                m.cpu.sp = {masked};"),
        _ => writeln!(output, "                m.cpu.regs[{index}] = {masked};"),
    }
    .unwrap();
}
/// Shifted-register operand; a zero shift of an already width-masked
/// register read is the read itself.
fn shifted(value: String, kind: u8, amount: u8, bits: u8) -> String {
    if amount == 0 {
        value
    } else {
        format!("cpu::shift({value}, {kind}, {amount}, {bits})")
    }
}
fn logical(op: LogicalOp, a: &str, b: &str) -> String {
    match op {
        LogicalOp::And | LogicalOp::Ands => format!("({a}) & ({b})"),
        LogicalOp::Orr => format!("({a}) | ({b})"),
        LogicalOp::Eor => format!("({a}) ^ ({b})"),
    }
}
fn read_memory(bytes: u8, address: &str) -> String {
    format!("m.memory.load_u{}({address}) as u64", bytes * 8)
}
fn write_memory(output: &mut String, bytes: u8, address: &str, value: &str) {
    writeln!(
        output,
        "                m.memory.store_u{}({address}, ({value}) as u{});",
        bytes * 8,
        bytes * 8
    )
    .unwrap();
}
fn load_register(output: &mut String, rt: u8, bytes: u8, op: MemoryOp, value: &str) {
    let MemoryOp::Load { signed, bits } = op else {
        unreachable!()
    };
    let value = if signed {
        format!("cpu::sign_extend({value}, {})", bytes * 8)
    } else {
        value.to_owned()
    };
    put(output, rt, bits, false, &value);
}
fn address(output: &mut String, rn: u8, mode: Address) -> Option<String> {
    writeln!(output, "                let base = {};", reg(rn, 64, true)).unwrap();
    if rn == 31 {
        writeln!(output, "                {SP_ALIGNMENT_CHECK}").unwrap();
    }
    match mode {
        Address::Immediate { offset, writeback } => {
            writeln!(
                output,
                "                let adjusted = base.wrapping_add({:#x}u64);",
                offset as u64
            )
            .unwrap();
            if writeback == Writeback::Post {
                output.push_str("                let address = base;\n");
            } else {
                output.push_str("                let address = adjusted;\n");
            }
            (writeback != Writeback::None).then(|| "adjusted".to_owned())
        }
        Address::Register { rm, option, shift } => {
            writeln!(output, "                let address = base.wrapping_add(cpu::extend({}, {option}, {shift}));", reg(rm, 64, false)).unwrap();
            None
        }
    }
}

/// SIMD structure transfer at [Xn|SP]; post-index adds the transfer size
/// (Rm = 31) or Xm to the base after the transfer completes.
fn structure_transfer(output: &mut String, rn: u8, post: Option<u8>, call: &str) {
    address(
        output,
        rn,
        Address::Immediate {
            offset: 0,
            writeback: Writeback::None,
        },
    );
    writeln!(output, "                let moved: u64 = {call};").unwrap();
    match post {
        None => output.push_str("                let _ = moved;\n"),
        Some(31) => put(output, rn, 64, true, "base.wrapping_add(moved)"),
        Some(rm) => {
            let increment = reg(rm, 64, false);
            put(
                output,
                rn,
                64,
                true,
                &format!("base.wrapping_add({increment})"),
            );
        }
    }
}

/// `last` is false for an instruction followed by another in the same block:
/// that successor stores its own PC before anything can observe it, so the
/// fallthrough PC store is only emitted for a block's final instruction.
/// `block_size` is set for a block's first instruction, which charges the
/// whole block's accounting; every instruction still stores its own PC so a
/// fault reports the exact instruction. `resumable`: execution can resume
/// at the block (it has its own dispatch arm), so its charge may take a
/// host boundary first; an inlined block's never does.
fn emit_instruction(
    output: &mut String,
    record: &TranslatedInstruction,
    last: bool,
    block_size: Option<usize>,
    check_entry: bool,
    resumable: bool,
) {
    let pc = record.pc;
    let mut body = String::new();
    // Split windows (no per-block entry check) dispatch on a local PC.
    emit_instruction_body(&mut body, record, last, !check_entry);
    // The PC is stored where it can be observed: before anything that can
    // trap, read the PC or call a helper that might. Plain register and flag arithmetic skips
    // it, which keeps the host code smaller.
    // A block's first instruction runs with the PC its `match` arm tested.
    // Elsewhere, an instruction whose only use of the PC is reporting a trap
    // sets it on the error path; anything else stores it up front.
    if block_size.is_none() && needs_pc(&body) {
        match pc_on_error_paths(&body, pc) {
            Some(rewritten) => body = rewritten,
            None => writeln!(output, "                m.cpu.pc = {pc:#x};").unwrap(),
        }
    }
    if let Some(count) = block_size {
        if check_entry {
            writeln!(output, "                m.enter_window()?;").unwrap();
        }
        let tick = if resumable {
            "tick_block_at"
        } else {
            "tick_inline_block_at"
        };
        writeln!(output, "                m.{tick}({pc:#x}, {count})?;").unwrap();
    }
    output.push_str(&body);
}

/// After a BL/BLR set the PC and link register: run the callee in nested
/// host frames until it returns to `next` (`Core::call`). A trap leaves with
/// the callee's PC, so this is not a `?` (those get the caller's PC stored
/// on their error path).
fn emit_call(output: &mut String, next: u64) {
    writeln!(
        output,
        "                if let Err(trap) = m.call({next:#x}) {{ return Err(trap); }}"
    )
    .unwrap();
}

/// With `EmitOptions::window_calls`, in a split window: a return (the
/// next PC already set from X30) leaves the window as the window's loop
/// does when its next PC is outside it, so a window entered by a call
/// stops at the callee's return (`window_call_summaries`). Without a `?`,
/// so a block's charge and tag are as before.
fn emit_return_leaves(output: &mut String, local_pc: bool) {
    if local_pc && RET_LEAVES.get() && !IN_FUNCTION.get() {
        output.push_str(
            "                m.cpu.pc = next_pc;\n                return m.finish_block();\n",
        );
    }
}

/// With `EmitOptions::deferred_charges`: whether the pending count may be
/// nonzero where the block at `start` charges: a block that may defer its
/// charge reaches it by a constant successor, or one in its
/// window leaves by a computed one (every block of the window then
/// flushes), or it is emitted in a lifted function (which flushes every
/// charge). Elsewhere the count is zero: a window starts at zero, every
/// charge that keeps its own resets it, and a call comes after its block's
/// charge.
fn pending_may_be_set(start: u64) -> bool {
    IN_FUNCTION.get()
        || EMISSION_ANALYSES.with_borrow(|analysis| {
            analysis
                .as_deref()
                .and_then(|analysis| analysis.pending.as_ref())
                .is_none_or(|(reached, windows)| {
                    reached.contains(&start) || windows.contains(&(start >> SPLIT_WINDOW_BITS))
                })
        })
}

thread_local! {
    /// Set while a lifted function is emitted.
    static IN_FUNCTION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::transitive_summaries` of the emission on this thread.
    static TRANSITIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The blocks a block that may defer its charge reaches by a constant
/// successor, and the windows such a block leaves by a computed one. A
/// block may defer unless it keeps its host boundary (in `resume` and not
/// inlined) or calls or makes an SVC (a superset of the blocks that defer:
/// the emitted check also sees traps and counter reads).
fn pending_reach(
    translation: &Translation,
    resume: &BTreeSet<u64>,
    inlined: &BTreeSet<u64>,
) -> (BTreeSet<u64>, BTreeSet<u64>) {
    use Instruction::*;
    let (mut reached, mut windows) = (BTreeSet::new(), BTreeSet::new());
    for block in &translation.blocks {
        let calls_or_traps = block.instructions.iter().any(|record| {
            matches!(
                record.instruction,
                Branch { link: true, .. } | BranchReg { link: true, .. } | Svc { .. }
            )
        });
        if calls_or_traps || (resume.contains(&block.start) && !inlined.contains(&block.start)) {
            continue;
        }
        let last = block
            .instructions
            .last()
            .expect("blocks have an instruction");
        let next = last.pc.wrapping_add(4);
        match &last.instruction {
            Branch {
                target,
                link: false,
            } => {
                reached.insert(*target);
            }
            BranchCond { target, .. }
            | CompareBranch { target, .. }
            | TestBranch { target, .. } => {
                reached.insert(*target);
                reached.insert(next);
            }
            instruction if instruction.ends_block() => {
                windows.insert(block.start >> SPLIT_WINDOW_BITS);
            }
            _ => {
                reached.insert(next);
            }
        }
    }
    (reached, windows)
}

/// With `EmitOptions::deferred_charges`: the deferred blocks' instructions
/// added to the steps, where the `Core` must count them (a charge's
/// check).
fn flush_pending(output: &mut String) {
    if DEFERRED_CHARGES.get() {
        output.push_str("                m.steps += *pending; *pending = 0;\n");
    }
}

/// A call whose callee left its target in X17 (an inlined PLT stub, see
/// `emit_plt_stub`): when that is the predicted target and its window is in
/// this region, the callee's window function runs directly
/// (`Core::call_window`); otherwise, as any call, through the window table.
fn emit_call_predicted(output: &mut String, next: u64, direct: Option<(u64, u64)>) {
    // In crates packed by size (`regalloc_crates`) another window of the
    // region may be in another crate.
    let direct = direct.filter(|_| !REGALLOC_SPLIT.get());
    let Some((predicted, window)) = direct else {
        emit_call(output, next);
        return;
    };
    writeln!(
        output,
        "                if {} == {predicted:#x} {{",
        reg(17, 64, false)
    )
    .unwrap();
    writeln!(
        output,
        "                if let Err(trap) = m.call_window({next:#x}, run_window_{window:x}) {{ return Err(trap); }}"
    )
    .unwrap();
    output.push_str("                } else {\n");
    emit_call(output, next);
    output.push_str("                }\n");
}

/// A PLT stub as the static linker writes them:
/// `ADRP X16, page; LDR X17, [X16, #off]; ADD X16, X16, #off; BR X17`,
/// one block of exactly these four instructions.
#[derive(Clone, Debug)]
pub struct PltStub {
    pub address: u64,
    /// The GOT slot the stub loads its target from.
    pub slot: u64,
    /// The word the loader is expected to leave in the slot
    /// (`Translation::got_words`), if known.
    pub predicted: Option<u64>,
    /// ADRP, LDR and ADD: run inline where a branch reaches the stub.
    body: [TranslatedInstruction; 3],
}

/// Every PLT stub of `translation`, by address.
pub fn plt_stubs(translation: &Translation) -> BTreeMap<u64, PltStub> {
    let mut stubs = BTreeMap::new();
    for block in &translation.blocks {
        let [adrp, ldr, add, br] = block.instructions.as_slice() else {
            continue;
        };
        let offset = (ldr.word >> 10 & 0xfff) * 8;
        if adrp.word & 0x9f00_001f != 0x9000_0010
            || ldr.word & 0xffc0_03ff != 0xf940_0211
            || add.word & 0xffc0_03ff != 0x9100_0210
            || add.word >> 10 & 0xfff != offset
            || br.word != 0xd61f_0220
        {
            continue;
        }
        let Instruction::Adr { address: page, .. } = adrp.instruction else {
            continue;
        };
        let slot = page.wrapping_add(u64::from(offset));
        stubs.insert(
            block.start,
            PltStub {
                address: block.start,
                slot,
                predicted: translation.got_words.get(&slot).copied(),
                body: [adrp.clone(), ldr.clone(), add.clone()],
            },
        );
    }
    stubs
}

/// Blocks every emission keeps a dispatch arm for: translation entries and
/// the targets of BL. A host boundary may resume at them, and a direct
/// window call may start there.
fn entered_blocks(translation: &Translation) -> BTreeSet<u64> {
    let mut entered: BTreeSet<u64> = translation.entries.iter().copied().collect();
    for record in translation.instructions.values() {
        if let Instruction::Branch { target, link: true } = record.instruction {
            entered.insert(target);
        }
    }
    let starts: BTreeSet<u64> = translation.blocks.iter().map(|block| block.start).collect();
    entered.retain(|pc| starts.contains(pc));
    entered
}

/// How split emission treats the PLT stubs of a translation.
struct Plt {
    stubs: BTreeMap<u64, PltStub>,
    entered: BTreeSet<u64>,
    region_bits: u32,
}

impl Plt {
    fn of(translation: &Translation, region_bits: u32) -> Self {
        let entered = entered_blocks(translation);
        let mut stubs = plt_stubs(translation);
        // A stub runs inline only where it keeps its own arm (where a
        // host boundary at its start resumes) and is not traced.
        stubs.retain(|pc, _| entered.contains(pc) && !traced_pcs().contains(pc));
        Self {
            stubs,
            entered,
            region_bits,
        }
    }

    /// The stub a branch at `from` to `target` runs inline, and for a call
    /// the window to call directly when the stub's word is the predicted
    /// one: a translated entry in the caller's region (window functions of
    /// other regions are only reachable through the window table).
    fn site(&self, from: u64, target: u64, link: bool) -> Option<(&PltStub, Option<(u64, u64)>)> {
        let stub = self.stubs.get(&target)?;
        // A branch within the stub's window would be expanded or followed
        // by the window's own structure; only crossing ones are rewritten.
        if from >> SPLIT_WINDOW_BITS == target >> SPLIT_WINDOW_BITS {
            return None;
        }
        let direct = stub.predicted.filter(|predicted| {
            link && self.entered.contains(predicted)
                && predicted >> self.region_bits == from >> self.region_bits
        });
        Some((stub, direct.map(|p| (p, p >> SPLIT_WINDOW_BITS))))
    }
}

/// What split emission does with a translation's PLT stubs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct PltReport {
    /// Blocks matching the stub pattern.
    pub stubs: usize,
    /// Stubs whose GOT slot has a predicted word.
    pub predicted: usize,
    /// Stubs that run inline at their callers (those with a dispatch arm
    /// of their own, see `entered_blocks`).
    pub inlined: usize,
    /// BL instructions to an inlined stub from another window.
    pub call_sites: usize,
    /// Of those, the calls that run the predicted target's window directly
    /// when guest memory holds the predicted word.
    pub direct_call_sites: usize,
    /// B instructions to an inlined stub from another window.
    pub tail_sites: usize,
}

/// [`PltReport`] of split emission with `region_bits`-bit regions.
pub fn plt_report(translation: &Translation, region_bits: u32) -> PltReport {
    let all = plt_stubs(translation);
    let plt = Plt::of(translation, region_bits);
    let mut report = PltReport {
        stubs: all.len(),
        predicted: all.values().filter(|stub| stub.predicted.is_some()).count(),
        inlined: plt.stubs.len(),
        ..PltReport::default()
    };
    for record in translation.instructions.values() {
        let Instruction::Branch { target, link } = record.instruction else {
            continue;
        };
        if let Some((_, direct)) = plt.site(record.pc, target, link) {
            if link {
                report.call_sites += 1;
                report.direct_call_sites += usize::from(direct.is_some());
            } else {
                report.tail_sites += 1;
            }
        }
    }
    report
}

/// A branch at `from` to the PLT stub at `target` (the branch has set the
/// link register; for a call, `m.cpu.pc` is the stub): the stub runs here
/// instead of in its window, as the same block (charged and with a host
/// boundary before it, which resumes at the stub through the dispatcher),
/// leaving its target in X17. Returns None, writing nothing, when `target`
/// is not a stub this emission inlines; otherwise the predicted target and
/// its window when a call can run that window directly.
fn emit_plt_stub(
    output: &mut String,
    from: u64,
    target: u64,
    link: bool,
) -> Option<Option<(u64, u64)>> {
    if !PLT_ON.get() {
        return None;
    }
    EMISSION_ANALYSES.with_borrow(|analysis| {
        let (stub, direct) = analysis.as_deref()?.plt.as_ref()?.site(from, target, link)?;
        if !link {
            writeln!(output, "                m.cpu.pc = {target:#x};").unwrap();
        }
        if STEPS_LOCAL.get() {
            writeln!(
                output,
                "                m.steps = *st; let ticked = m.tick_block_at({target:#x}, 4); *st = m.steps; if let Err(trap) = ticked {{ return Err(trap); }}"
            )
            .unwrap();
        } else {
            writeln!(
                output,
                "                if let Err(trap) = m.tick_block_at({target:#x}, 4) {{ return Err(trap); }}"
            )
            .unwrap();
        }
        for record in &stub.body {
            emit_instruction_body(output, record, false, true);
        }
        if link {
            writeln!(
                output,
                "                m.cpu.pc = {};",
                reg(17, 64, false)
            )
            .unwrap();
        }
        Some(direct)
    })
}

/// An LDR of a SIMD&FP register: with `EmitOptions::inline_vector`, the
/// same direct guest-memory loads as an integer LDR (a fault ends the run
/// as one does), zero-extended into the register; otherwise the helper.
fn vector_load(address: &str, rt: u8, bytes: u8) -> String {
    let inline = INLINE_VECTOR.get();
    match bytes {
        1 | 2 | 4 | 8 if inline => {
            let bits = u32::from(bytes) * 8;
            format!(
                "                m.cpu.vectors[{rt}] = u128::from(m.memory.load_u{bits}({address}));\n"
            )
        }
        16 if inline => format!(
            "                m.cpu.vectors[{rt}] = u128::from(m.memory.load_u64({address})) | (u128::from(m.memory.load_u64(({address}).wrapping_add(8))) << 64);\n"
        ),
        _ => format!(
            "                echora_guest::simd::load(&mut m.cpu, &m.memory, {address}, {rt}, {bytes})?;\n"
        ),
    }
}

/// An STR of a SIMD&FP register (see [`vector_load`]).
fn vector_store(address: &str, rt: u8, bytes: u8) -> String {
    let inline = INLINE_VECTOR.get();
    match bytes {
        1 | 2 | 4 | 8 if inline => {
            let bits = u32::from(bytes) * 8;
            format!(
                "                m.memory.store_u{bits}({address}, m.cpu.vectors[{rt}] as u{bits});\n"
            )
        }
        16 if inline => format!(
            "                {{ let value = m.cpu.vectors[{rt}]; m.memory.store_u64({address}, value as u64); m.memory.store_u64(({address}).wrapping_add(8), (value >> 64) as u64); }}\n"
        ),
        _ => format!(
            "                echora_guest::simd::store(&m.cpu, &mut m.memory, {address}, {rt}, {bytes})?;\n"
        ),
    }
}

/// An LDP of SIMD&FP registers: both loaded before either is written, as
/// in the helper (Rt and Rt2 may name one register).
fn vector_load_pair(rt: u8, rt2: u8, bytes: u8) -> String {
    if !INLINE_VECTOR.get() || !matches!(bytes, 4 | 8 | 16) {
        return format!(
            "                echora_guest::simd::load_pair(&mut m.cpu, &m.memory, address, {rt}, {rt2}, {bytes})?;\n"
        );
    }
    let one = |at: &str| match bytes {
        16 => format!(
            "u128::from(m.memory.load_u64({at})) | (u128::from(m.memory.load_u64(({at}).wrapping_add(8))) << 64)"
        ),
        _ => format!("u128::from(m.memory.load_u{}({at}))", u32::from(bytes) * 8),
    };
    format!(
        "                {{ let first = {}; let second = {}; m.cpu.vectors[{rt}] = first; m.cpu.vectors[{rt2}] = second; }}\n",
        one("address"),
        one(&format!("address.wrapping_add({bytes})"))
    )
}

/// An STP of SIMD&FP registers (see [`vector_load_pair`]).
fn vector_store_pair(rt: u8, rt2: u8, bytes: u8) -> String {
    if !INLINE_VECTOR.get() || !matches!(bytes, 4 | 8 | 16) {
        return format!(
            "                echora_guest::simd::store_pair(&m.cpu, &mut m.memory, address, {rt}, {rt2}, {bytes})?;\n"
        );
    }
    let one = |at: &str, register: u8| match bytes {
        16 => format!(
            "{{ let value = m.cpu.vectors[{register}]; m.memory.store_u64({at}, value as u64); m.memory.store_u64(({at}).wrapping_add(8), (value >> 64) as u64); }}"
        ),
        _ => {
            let bits = u32::from(bytes) * 8;
            format!("m.memory.store_u{bits}({at}, m.cpu.vectors[{register}] as u{bits});")
        }
    };
    format!(
        "                {} {}\n",
        one("address", rt),
        one(&format!("address.wrapping_add({bytes})"), rt2)
    )
}

/// Guest registers as locals of a split window function: the registers its
/// blocks use are read into locals on entry and the ones they write are
/// stored back when it returns, so the host compiler keeps them in host
/// registers (guest stores through raw pointers may alias the `Core`, which
/// otherwise forces a reload of every register after each store). Direct
/// calls and the helpers that read or write general registers through the
/// `Core` see it current: around them the written locals are stored and the
/// used ones reloaded. NZCV is a local (`fl`) the same way: compares the
/// window never reads afterwards then cost nothing.
struct RegisterLocals {
    used: BTreeSet<u8>,
    written: BTreeSet<u8>,
    sp_used: bool,
    sp_written: bool,
    flags: bool,
    /// With `EmitOptions::fp_status_locals`: FPCR and FPSR as locals
    /// (used, written).
    fpcr: (bool, bool),
    fpsr: (bool, bool),
}

/// Helper calls that read general registers from the `Core`.
const READS_REGISTERS: &[&str] = &[
    "pauth_disabled_return(",
    "read_reg(",
    "::fp_move_from_general(",
    "::int_to_fp(",
    "::int_to_fp_fixed(",
    "::insert_general(",
    "::dup_general(",
    "m.trace_hit(",
];

/// Helper calls that write general registers in the `Core`.
const WRITES_REGISTERS: &[&str] = &[
    "write_reg(",
    "strip_lr_instruction_pac(",
    "strip_pac(",
    "::fp_move_to_general(",
    "::fp_to_int(",
    "::move_to_general(",
    "::fp_to_fixed(",
];

/// Calls into other windows as emitted (`emit_call`), with the `Core`
/// method each makes.
const CALL_PREFIXES: &[(&str, &str)] = &[
    ("if let Err(trap) = m.call(", "m.call("),
    ("if let Err(trap) = m.call_window(", "m.call_window("),
    ("if let Err(trap) = run_entry(", "run_entry("),
    ("if let Err(trap) = run_entry_at(", "run_entry_at("),
    ("if let Err(trap) = run_entry_pc(", "run_entry_pc("),
    ("if let Err(trap) = m.call_indirect(", "m.call_indirect("),
];

/// With `EmitOptions::regalloc`: a window arm runs its block's structured
/// function (`REGALLOC_ENTRIES`), as a call that is no guest call.
const RUN_ENTRY_HELPER: &str = "#[allow(dead_code)]\n#[inline(always)]\nfn run_entry(m: &mut Machine, function: fn(&mut Machine) -> Result<(), Trap>) -> Result<(), Trap> { function(m) }\n";

/// The general registers from which a store or reload list's set is shared
/// (`EmitOptions::shared_reloads`, `RegisterLocals::finalize`).
const SHARED_SET_LENGTH: usize = 3;

/// Delimits a shared set's placeholder until `RegisterLocals::finalize`.
const SHARED_MARK: char = '\u{3}';

/// Flag operations on the `Core`, done on the `fl` local instead.
const FLAG_OPERATIONS: &[(&str, &str)] = &[
    ("m.cpu.nzcv", "r.fl.nzcv"),
    ("m.cpu.add_sub(", "r.fl.add_sub("),
    ("m.cpu.add_with_carry(", "r.fl.add_with_carry("),
    ("m.cpu.condition(", "r.fl.condition("),
    ("m.cpu.logical_flags(", "r.fl.logical_flags("),
    ("m.cpu.conditional_compare(", "r.fl.conditional_compare("),
    (
        "m.cpu.conditional_compare_negative(",
        "r.fl.conditional_compare_negative(",
    ),
];

/// Helper calls that read or write NZCV in the `Core`.
const USES_FLAGS: &[&str] = &[
    "simd::fp_compare(",
    "simd::fp_conditional_compare(",
    "simd::fp_select(",
];

/// Rewrite the generated `m.cpu.regs[n]` references in one pass. The
/// intermediate `x[n]` spelling is also accepted by the window emitter.
fn localize_registers<'a>(line: &'a str, used: &BTreeSet<u8>) -> Cow<'a, str> {
    const CORE_REGS: &str = "m.cpu.regs";
    let mut output = String::new();
    let mut copied = 0;
    for (open, _) in line.match_indices('[') {
        let prefix = &line[..open];
        let core = prefix.ends_with(CORE_REGS);
        if !core && !prefix.ends_with('x') {
            continue;
        }
        let start = open - if core { CORE_REGS.len() } else { 1 };
        let tail = &line[open + 1..];
        let register = match tail.as_bytes() {
            [units @ b'0'..=b'9', b']', ..] => Some((units - b'0', 1)),
            [tens @ b'1'..=b'9', units @ b'0'..=b'9', b']', ..] => {
                Some(((tens - b'0') * 10 + (units - b'0'), 2))
            }
            _ => None,
        };
        let local = register.filter(|(index, _)| used.contains(index));
        if !core && local.is_none() {
            continue;
        }
        if copied == 0 {
            output.reserve(line.len());
        }
        output.push_str(&line[copied..start]);
        if let Some((_, digits)) = local {
            output.push_str("r.x");
            output.push_str(&tail[..digits]);
            copied = open + digits + 2;
        } else {
            output.push_str("x[");
            copied = open + 1;
        }
    }
    if copied == 0 {
        return Cow::Borrowed(line);
    }
    output.push_str(&line[copied..]);
    Cow::Owned(output)
}

impl RegisterLocals {
    fn for_window(cases: &str, direct_call_regs: bool) -> Self {
        let mut locals = Self::of(cases);
        // Calls can change every GPR. Keep their values in the Core across
        // the whole window, including arms that resume after a call.
        if direct_call_regs && (cases.contains("m.call(") || cases.contains("m.call_indirect(")) {
            locals.used.clear();
            locals.written.clear();
        }
        locals
    }

    fn of(cases: &str) -> Self {
        let mut locals = Self {
            used: BTreeSet::new(),
            written: BTreeSet::new(),
            sp_used: false,
            sp_written: false,
            flags: FLAG_OPERATIONS.iter().any(|(cpu, _)| cases.contains(cpu)),
            fpcr: (false, false),
            fpsr: (false, false),
        };
        if FP_STATUS_LOCALS.get() {
            for (field, place) in [("fpcr", &mut locals.fpcr), ("fpsr", &mut locals.fpsr)] {
                let name = format!("m.cpu.{field}");
                *place = (cases.contains(&name), cases.contains(&format!("{name} = ")));
            }
        }
        for (at, _) in cases.match_indices("m.cpu.regs[") {
            let rest = &cases[at + "m.cpu.regs[".len()..];
            let Some(end) = rest.find(']') else { continue };
            let Ok(index) = rest[..end].parse::<u8>() else {
                continue;
            };
            locals.used.insert(index);
            if Self::assigned(&rest[end + 1..]) {
                locals.written.insert(index);
            }
        }
        for (at, _) in cases.match_indices("m.cpu.sp") {
            let rest = &cases[at + "m.cpu.sp".len()..];
            if rest.starts_with(|c: char| c.is_alphanumeric() || c == '_') {
                continue;
            }
            locals.sp_used = true;
            locals.sp_written |= Self::assigned(rest);
        }
        locals
    }

    /// Whether text following a place assigns to it (` = `, not ` == `).
    fn assigned(rest: &str) -> bool {
        rest.starts_with(" = ")
    }

    /// The window's `R` (one field per local) and `r`, read from the Core.
    fn load(&self) -> String {
        let mut fields = String::new();
        let mut values = String::new();
        for index in &self.used {
            write!(fields, "x{index}: u64, ").unwrap();
            write!(values, "x{index}: m.cpu.regs[{index}], ").unwrap();
        }
        if self.sp_used {
            fields.push_str("sp: u64, ");
            values.push_str("sp: m.cpu.sp, ");
        }
        if self.flags {
            fields.push_str("fl: cpu::Flags, ");
            values.push_str("fl: cpu::Flags { nzcv: m.cpu.nzcv }, ");
        }
        for (field, (used, _)) in [("fpcr", self.fpcr), ("fpsr", self.fpsr)] {
            if used {
                write!(fields, "{field}: u32, ").unwrap();
                write!(values, "{field}: m.cpu.{field}, ").unwrap();
            }
        }
        format!("    struct R {{ {fields}}}\n    let mut r = R {{ {values}}};\n")
    }

    /// Whether the full reload is one shared method (`r.reload(m)`,
    /// `EmitOptions::shared_reloads`): with the option, where it reloads
    /// more than a few locals.
    fn shared_reload(&self) -> bool {
        SHARED_RELOADS.get() && self.used.len() + usize::from(self.flags) >= 4
    }

    fn store(&self) -> String {
        let mut text = String::new();
        for index in &self.written {
            writeln!(text, "    m.cpu.regs[{index}] = r.x{index};").unwrap();
        }
        if self.sp_written {
            text.push_str("    m.cpu.sp = r.sp;\n");
        }
        if self.flags {
            text.push_str("    m.cpu.nzcv = r.fl.nzcv;\n");
        }
        text.push_str(&self.store_fp_status());
        text
    }

    /// FPCR and FPSR stored into the `Cpu` where the window writes them.
    fn store_fp_status(&self) -> String {
        let mut text = String::new();
        for (field, (_, written)) in [("fpcr", self.fpcr), ("fpsr", self.fpsr)] {
            if written {
                write!(text, "m.cpu.{field} = r.{field}; ").unwrap();
            }
        }
        text
    }

    /// FPCR and FPSR reloaded from the `Cpu` where the window uses them.
    fn reload_fp_status(&self) -> String {
        let mut text = String::new();
        for (field, (used, _)) in [("fpcr", self.fpcr), ("fpsr", self.fpsr)] {
            if used {
                write!(text, "r.{field} = m.cpu.{field}; ").unwrap();
            }
        }
        text
    }

    fn reload(&self) -> String {
        let mut text = String::new();
        for index in &self.used {
            write!(text, "r.x{index} = m.cpu.regs[{index}]; ").unwrap();
        }
        if self.sp_used {
            text.push_str("r.sp = m.cpu.sp; ");
        }
        if self.flags {
            text.push_str("r.fl.nzcv = m.cpu.nzcv; ");
        }
        text.push_str(&self.reload_fp_status());
        text
    }

    /// `reload`, of only the locals in `which` (FPCR and FPSR as `reload`).
    fn reload_subset(&self, which: Dirty) -> String {
        let mask = self.reloaded_set(which);
        if self.shared_reload()
            && (mask & !(DIRTY_SP | DIRTY_NZCV)).count_ones() as usize >= SHARED_SET_LENGTH
        {
            return format!("{SHARED_MARK}R{mask:x}{SHARED_MARK}");
        }
        self.reload_subset_text(mask)
    }

    /// The text of the shared stores and reloads `text` holds as
    /// placeholders (`shared_reloads`): a set used at least twice becomes
    /// a method of `R` (`r.store_<set>(m)`, `r.reload_<set>(m)`, returned
    /// as an `impl R` block to emit in the function), one used once its
    /// assignments in place.
    fn finalize(&self, text: &str) -> (String, String) {
        if !text.contains(SHARED_MARK) {
            return (text.to_owned(), String::new());
        }
        let parts: Vec<&str> = text.split(SHARED_MARK).collect();
        // Odd parts are the placeholders.
        let mut uses: BTreeMap<&str, usize> = BTreeMap::new();
        for part in parts.iter().skip(1).step_by(2) {
            *uses.entry(part).or_default() += 1;
        }
        // (store, set; None for `F`, the full reload).
        let parse = |part: &str| -> (bool, Option<Dirty>) {
            let (kind, mask) = part.split_at(1);
            let mask = Dirty::from_str_radix(mask, 16).expect("a shared set");
            (kind == "S", (kind != "F").then_some(mask))
        };
        let name = |store: bool, mask: Option<Dirty>| match (store, mask) {
            (_, None) => "reload".to_owned(),
            (true, Some(mask)) => format!("store_{mask:x}"),
            (false, Some(mask)) => format!("reload_{mask:x}"),
        };
        let text_of = |store: bool, mask: Option<Dirty>| match (store, mask) {
            (_, None) => self.reload(),
            (true, Some(mask)) => self.store_dirty_text(mask),
            (false, Some(mask)) => self.reload_subset_text(mask),
        };
        let mut output = String::with_capacity(text.len());
        for (index, part) in parts.iter().enumerate() {
            if index % 2 == 0 {
                output.push_str(part);
                continue;
            }
            let (store, mask) = parse(part);
            if uses[part] >= 2 {
                write!(output, "r.{}(m); ", name(store, mask)).unwrap();
            } else {
                output.push_str(&text_of(store, mask));
            }
        }
        // Only the sets the text calls: no method goes unused.
        let mut methods = String::new();
        for (part, &count) in &uses {
            if count < 2 {
                continue;
            }
            let (store, mask) = parse(part);
            let receiver = if store {
                "&self, m: &mut Machine"
            } else {
                "&mut self, m: &Machine"
            };
            write!(
                methods,
                "        #[inline(always)]\n        fn {}({receiver}) {{ let r = self; {} }}\n",
                name(store, mask),
                text_of(store, mask)
            )
            .unwrap();
        }
        if !methods.is_empty() {
            methods = format!("    impl R {{\n{methods}    }}\n");
        }
        (output, methods)
    }

    /// `reload_subset`'s text, always written out.
    fn reload_subset_text(&self, which: Dirty) -> String {
        let mut text = String::new();
        for &index in &self.used {
            if which & 1 << index != 0 {
                write!(text, "r.x{index} = m.cpu.regs[{index}]; ").unwrap();
            }
        }
        if self.sp_used && which & DIRTY_SP != 0 {
            text.push_str("r.sp = m.cpu.sp; ");
        }
        if self.flags && which & DIRTY_NZCV != 0 {
            text.push_str("r.fl.nzcv = m.cpu.nzcv; ");
        }
        text.push_str(&self.reload_fp_status());
        text
    }

    /// `store`, of only the locals in `dirty` (FPCR and FPSR as `store`).
    fn store_dirty(&self, dirty: Dirty) -> String {
        // A long list: a placeholder `finalize` makes a shared method of
        // where the same set recurs.
        let mask = self.stored_set(dirty);
        if self.shared_reload()
            && (mask & !(DIRTY_SP | DIRTY_NZCV)).count_ones() as usize >= SHARED_SET_LENGTH
        {
            return format!("{SHARED_MARK}S{mask:x}{SHARED_MARK}");
        }
        self.store_dirty_text(mask)
    }

    /// The locals in `dirty` that `store_dirty` stores, as a set.
    fn stored_set(&self, dirty: Dirty) -> Dirty {
        let mut mask = 0;
        for &index in &self.written {
            mask |= dirty & 1 << index;
        }
        if self.sp_written {
            mask |= dirty & DIRTY_SP;
        }
        if self.flags {
            mask |= dirty & DIRTY_NZCV;
        }
        mask
    }

    /// The locals in `which` that `reload_subset` reloads, as a set.
    fn reloaded_set(&self, which: Dirty) -> Dirty {
        let mut mask = 0;
        for &index in &self.used {
            mask |= which & 1 << index;
        }
        if self.sp_used {
            mask |= which & DIRTY_SP;
        }
        if self.flags {
            mask |= which & DIRTY_NZCV;
        }
        mask
    }

    /// `store_dirty`'s text, always written out.
    fn store_dirty_text(&self, dirty: Dirty) -> String {
        let mut text = String::new();
        for index in &self.written {
            if dirty & 1 << index != 0 {
                write!(text, "    m.cpu.regs[{index}] = r.x{index};").unwrap();
            }
        }
        if self.sp_written && dirty & DIRTY_SP != 0 {
            text.push_str("    m.cpu.sp = r.sp;");
        }
        if self.flags && dirty & DIRTY_NZCV != 0 {
            text.push_str("    m.cpu.nzcv = r.fl.nzcv;");
        }
        text.push_str(&self.store_fp_status());
        if !text.is_empty() {
            text.push(' ');
        }
        text
    }

    /// The window's match arms with guest state in locals: each line's
    /// `Core` registers, SP and NZCV become the locals, and every call,
    /// helper or flag helper that runs on the `Core` gets the locals
    /// stored before and reloaded after. Only locals possibly written
    /// since they last equalled the `Core` are stored (`Dirty`): a local
    /// that was not still holds the `Core`'s value. That is tracked
    /// forward through each arm, from the union over every arm's end (the
    /// arms follow one another through the window's loop) and the window's
    /// entry (all equal); a store or reload at an arm's top level leaves
    /// every local equal on all paths past it, one in a nested branch
    /// changes nothing (a conservative superset). Arms with their own
    /// loops or jumps (structured emission) store every written local, as
    /// a linear walk does not see their back edges.
    fn rewrite(&self, cases: &str) -> String {
        let fp_status = self.fpcr.0 || self.fpsr.0;
        let (store_fp, reload_fp) = (self.store_fp_status(), self.reload_fp_status());
        let mut pieces = Vec::new();
        let mut depth = 0usize;
        let mut tracked = true;
        for line in cases.lines() {
            let mut line = if self.used.is_empty() {
                Cow::Borrowed(line)
            } else {
                localize_registers(line, &self.used)
            };
            if fp_status {
                for (cpu, local) in [("m.cpu.fpcr", "r.fpcr"), ("m.cpu.fpsr", "r.fpsr")] {
                    if line.contains(cpu) {
                        line = Cow::Owned(line.replace(cpu, local));
                    }
                }
                if line.contains("(&mut m.cpu") || line.contains("(&m.cpu") {
                    line = Cow::Owned(wrap_cpu_helpers(&line, &store_fp, &reload_fp));
                }
            }
            if line.contains("m.cpu.sp") {
                line = Cow::Owned(replace_sp(&line));
            }
            let before = depth;
            let code = without_strings(&line);
            depth = (depth + code.matches('{').count())
                .checked_sub(code.matches('}').count())
                .expect("balanced braces");
            if code.contains("loop {") || code.contains("continue") || code.contains("break") {
                tracked = false;
            }
            let indent = line[..line.len() - line.trim_start().len()].to_owned();
            let kind = if self.flags {
                for (cpu, local) in FLAG_OPERATIONS {
                    if line.contains(cpu) {
                        line = Cow::Owned(line.replace(cpu, local));
                    }
                }
                USES_FLAGS
                    .iter()
                    .any(|helper| line.contains(helper))
                    .then_some(Kind::Flags)
            } else {
                None
            };
            let kind = kind.unwrap_or_else(|| {
                if let Some(rest) = line.trim_start().strip_prefix(SUMMARIZED_ENTRY) {
                    let fields: Vec<&str> = rest
                        .split_once(") {")
                        .expect("a summarized entry")
                        .0
                        .split(", ")
                        .collect();
                    let number = |text: &str| {
                        Dirty::from_str_radix(text.trim_start_matches("0x"), 16).expect("a number")
                    };
                    return Kind::SummarizedEntry {
                        callee: fields[0].to_owned(),
                        touched: number(fields[1]),
                        writes: number(fields[2]),
                    };
                }
                if let Some(rest) = line.trim_start().strip_prefix(SUMMARIZED_CALL) {
                    let fields: Vec<&str> = rest
                        .split_once(") {")
                        .expect("a summarized call")
                        .0
                        .split(", ")
                        .collect();
                    let number = |text: &str| {
                        Dirty::from_str_radix(text.trim_start_matches("0x"), 16).expect("a number")
                    };
                    return Kind::Summarized {
                        next: number(fields[0]),
                        callee: fields[1].to_owned(),
                        touched: number(fields[2]),
                        writes: number(fields[3]),
                        propagate: fields[4] == "1",
                    };
                }
                if let Some((rest, call)) = CALL_PREFIXES.iter().find_map(|(prefix, call)| {
                    Some((line.trim_start().strip_prefix(prefix)?, call))
                }) {
                    let arguments = rest[..rest.find(')').expect("call target")].to_owned();
                    return Kind::Call(call, arguments);
                }
                let reads = READS_REGISTERS.iter().any(|helper| line.contains(helper));
                let writes = WRITES_REGISTERS.iter().any(|helper| line.contains(helper));
                match (reads, writes) {
                    (_, true) => Kind::Helper { reload: true },
                    (true, false) => Kind::Helper { reload: false },
                    _ => Kind::Plain,
                }
            });
            let writes = local_writes(&line);
            pieces.push(Piece {
                indent,
                line: line.into_owned(),
                kind,
                before,
                after: depth,
                writes,
            });
        }
        // Each arm's state on entry: the union of the states its
        // predecessors set `next_pc` to it with (a successor that is not a
        // constant may be any arm), to a fixed point; entering the window
        // leaves every local equal to the `Core`.
        let labels: Vec<Option<u64>> = pieces
            .iter()
            .filter(|piece| piece.before == 0 && piece.after > 0)
            .map(|piece| arm_label(&piece.line))
            .collect();
        let precise = tracked && labels.iter().all(Option::is_some);
        let arms: BTreeMap<u64, usize> = labels
            .iter()
            .enumerate()
            .filter_map(|(index, label)| Some(((*label)?, index)))
            .collect();
        let mut heads = Heads {
            arms: vec![if tracked { 0 } else { Dirty::MAX }; labels.len()],
            any: if tracked { 0 } else { Dirty::MAX },
        };
        loop {
            let next = self.walk(&pieces, &heads, precise.then_some(&arms), None);
            let grown = next.any & !heads.any != 0
                || next.arms.iter().zip(&heads.arms).any(|(n, h)| n & !h != 0);
            if !grown {
                break;
            }
            heads.any |= next.any;
            for (head, n) in heads.arms.iter_mut().zip(&next.arms) {
                *head |= n;
            }
        }
        if !tracked {
            heads.any = Dirty::MAX;
        }
        let mut text = String::with_capacity(cases.len());
        self.walk(&pieces, &heads, precise.then_some(&arms), Some(&mut text));
        without_overwritten_pc(&text)
    }

    /// One pass over the arms, each from its entry state in `heads`: the
    /// states the arms hand on (to each arm, and to any arm), and with
    /// `out` the arms written with their stores. Without `arms` (the arm
    /// of each PC), every arm's successors may be any arm.
    fn walk(
        &self,
        pieces: &[Piece],
        heads: &Heads,
        arms: Option<&BTreeMap<u64, usize>>,
        mut out: Option<&mut String>,
    ) -> Heads {
        let reload = if self.shared_reload() {
            format!("{SHARED_MARK}F0{SHARED_MARK}")
        } else {
            self.reload()
        };
        let tracked = heads.any != Dirty::MAX;
        let mut next = Heads {
            arms: vec![0; heads.arms.len()],
            any: 0,
        };
        let mut state: Dirty = 0;
        let mut arm = 0usize;
        let mut started = false;
        let mut assigns = false;
        // Whether the arm's last top-level line returns: its end is not
        // reached.
        let mut returns = false;
        for piece in pieces {
            if piece.before == 0 {
                if piece.after > 0 {
                    if started {
                        arm += 1;
                    }
                    started = true;
                    assigns = false;
                    returns = false;
                    state = heads.arms[arm] | heads.any;
                } else {
                    state = 0;
                }
            }
            // Past a store (and reload) at an arm's top level every local
            // equals the `Core` on all paths.
            let top = tracked && piece.before == 1;
            let indent = &piece.indent;
            let line = &piece.line;
            match &piece.kind {
                Kind::Plain => {
                    if let Some(out) = out.as_deref_mut() {
                        // Core methods that read the step count.
                        let reads_steps =
                            ["physical_counter_ticks", "m.spin_hint()", "m.trace_hit()"];
                        if STEPS_LOCAL.get() && reads_steps.iter().any(|text| line.contains(text)) {
                            out.push_str(indent);
                            out.push_str(steps_out());
                        }
                        out.push_str(line);
                        out.push('\n');
                    }
                    state |= piece.writes;
                }
                Kind::Flags => {
                    if let Some(out) = out.as_deref_mut() {
                        writeln!(
                            out,
                            "{indent}m.cpu.nzcv = r.fl.nzcv;\n{line}\n{indent}r.fl.nzcv = m.cpu.nzcv;"
                        )
                        .unwrap();
                    }
                    state |= piece.writes;
                    if top {
                        state &= !DIRTY_NZCV;
                    }
                }
                Kind::Summarized {
                    next,
                    callee,
                    touched,
                    writes,
                    propagate,
                } => {
                    // A leaf with a summary: only the dirty locals it may
                    // read or write are stored, and only those it may
                    // write reloaded; the rest stay in host locals. A leaf
                    // that leaves before returning (its PC not the return
                    // address) gets the rest stored before anything else
                    // runs, through the window table.
                    let held = state & !touched;
                    if WINDOW_CALLS_AUDIT.get()
                        && let Some(out) = out.as_deref_mut()
                    {
                        let early = if *propagate {
                            "return Ok(());".to_owned()
                        } else {
                            format!(
                                "let called = m.call({next:#x}); {reload}{}if let Err(trap) = called {{ return Err(trap); }}",
                                steps_in()
                            )
                        };
                        writeln!(
                            out,
                            "{indent}{}{}{}",
                            self.store_dirty(state) + steps_out(),
                            audited_call(*next, callee, *touched, *writes),
                            format_args!("{reload}{}if let Err(trap) = called {{ return Err(trap); }} if m.cpu.pc != {next:#x} {{ {early} }}", steps_in())
                        )
                        .unwrap();
                    } else if let Some(out) = out.as_deref_mut() {
                        let store = self.store_dirty(state & touched) + steps_out();
                        let reload_writes = self.reload_subset(*writes) + steps_in();
                        let store_held = self.store_dirty(held) + steps_out();
                        let early = if *propagate {
                            "return Ok(());".to_owned()
                        } else {
                            format!(
                                "{store_held}let called = m.call({next:#x}); {reload}{}if let Err(trap) = called {{ return Err(trap); }}",
                                steps_in()
                            )
                        };
                        writeln!(
                            out,
                            "{indent}{store}let called = {callee}(m); {reload_writes}if let Err(trap) = called {{ return Err(trap); }} \
                             if m.cpu.pc != {next:#x} {{ {early} }}"
                        )
                        .unwrap();
                    }
                    if top {
                        state = if WINDOW_CALLS_AUDIT.get() { 0 } else { held };
                    }
                }
                Kind::SummarizedEntry {
                    callee,
                    touched,
                    writes,
                } => {
                    if let Some(out) = out.as_deref_mut() {
                        let store = self.store_dirty(state & touched) + steps_out();
                        let reload_writes = self.reload_subset(*writes) + steps_in();
                        writeln!(
                            out,
                            "{indent}{store}let called = {callee}(m); {reload_writes}if let Err(trap) = called {{ return Err(trap); }}"
                        )
                        .unwrap();
                    }
                    if top {
                        state &= !touched;
                    }
                }
                Kind::Call(call, arguments) => {
                    // The callee runs on the Core: store before, reload
                    // after (also on its error path, so the final store
                    // keeps what the callee left).
                    if let Some(out) = out.as_deref_mut() {
                        let store = self.store_dirty(state) + steps_out();
                        writeln!(
                            out,
                            "{indent}{store}let called = {call}{arguments}); {reload}{}if let Err(trap) = called {{ return Err(trap); }}",
                            steps_in()
                        )
                        .unwrap();
                    }
                    if top {
                        state = 0;
                    }
                }
                Kind::Helper { reload: reloads } => {
                    if let Some(out) = out.as_deref_mut() {
                        writeln!(out, "{indent}{}", self.store_dirty(state)).unwrap();
                        out.push_str(line);
                        out.push('\n');
                        if *reloads {
                            writeln!(out, "{indent}{reload}").unwrap();
                        }
                    }
                    if top {
                        state = 0;
                    }
                    if !(top && *reloads) {
                        state |= piece.writes;
                    }
                }
            }
            if !tracked {
                state = Dirty::MAX;
            }
            if piece.before > 0 {
                if let Some(rest) = line.trim().strip_prefix("next_pc = ") {
                    assigns = true;
                    match (arms, successors(rest)) {
                        (Some(arms), Some(targets)) => {
                            for target in targets {
                                // A PC outside the window leaves it.
                                if let Some(&to) = arms.get(&target) {
                                    next.arms[to] |= state;
                                }
                            }
                        }
                        _ => next.any |= state,
                    }
                }
                if piece.before == 1 && piece.after == 1 {
                    returns = line.trim().starts_with("return ");
                }
                // An arm whose end is reached without setting `next_pc`
                // runs itself again.
                if piece.after == 0 && !assigns && !returns {
                    next.any |= state;
                }
            }
        }
        next
    }
}

/// Entry states of a window's arms (`RegisterLocals::walk`): per arm, and
/// for every arm.
struct Heads {
    arms: Vec<Dirty>,
    any: Dirty,
}

/// The PC of an arm's first line (`0x1000 => {`).
fn arm_label(line: &str) -> Option<u64> {
    let label = line.trim().strip_suffix(" => {")?.strip_prefix("0x")?;
    u64::from_str_radix(label, 16).ok()
}

/// The constant PCs a `next_pc = ...;` assignment (after the `=`) can set:
/// a constant, or either side of a two-way conditional; None for anything
/// else.
fn successors(rest: &str) -> Option<Vec<u64>> {
    let hex = |text: &str| u64::from_str_radix(text.trim().strip_prefix("0x")?, 16).ok();
    let rest = rest.strip_suffix(';')?;
    if let Some(value) = hex(rest) {
        return Some(vec![value]);
    }
    let body = rest.strip_prefix("if ")?.strip_suffix(" }")?;
    let (head, other) = body.rsplit_once(" } else { ")?;
    let (_, taken) = head.rsplit_once(" { ")?;
    Some(vec![hex(taken)?, hex(other)?])
}

/// Lower a plain window to one labelled block per arm. Breaking out of
/// a block reaches its body, so both dispatch and earlier arms can enter
/// it without copying guest instructions. Back edges and unpredicted
/// targets still use the original match, including its two default arms.
fn forward_dispatch(body: &str) -> Option<String> {
    // Bound lexical nesting even in windows with many tiny blocks.
    const MAX_ARMS: usize = 80;
    let default = body.find("            pc if pc >> ")?;
    let (cases, fallback) = body.split_at(default);
    let mut arms = Vec::new();
    let mut rest = cases;
    while !rest.is_empty() {
        let (head, tail) = rest.split_once('\n')?;
        let pc = arm_label(head)?;
        let (code, next) = tail.split_once("\n            }\n")?;
        if arms.len() == MAX_ARMS || arms.last().is_some_and(|&(last, _)| last >= pc) {
            return None;
        }
        arms.push((pc, code));
        rest = next;
    }
    let mut edges = Vec::new();
    for &(pc, code) in &arms {
        let mut targets = BTreeSet::new();
        for line in code.lines() {
            let line = line.trim();
            if let Some(values) = line.strip_prefix("next_pc = ").and_then(successors) {
                targets.extend(values);
            }
            // A call can also return to a different PC. The guard below
            // checks its actual result before taking the shortcut.
            for call in ["let called = m.call(0x", "let called = m.call_indirect(0x"] {
                if let Some((_, tail)) = line.split_once(call)
                    && let Some((value, _)) = tail.split_once([',', ')'])
                    && let Ok(address) = u64::from_str_radix(value, 16)
                {
                    targets.insert(address);
                }
            }
        }
        targets.retain(|&to| to > pc && arms.binary_search_by_key(&to, |&(pc, _)| pc).is_ok());
        edges.push(targets);
    }
    if edges.iter().all(BTreeSet::is_empty) {
        return None;
    }
    let mut out = String::with_capacity(body.len());
    // A trap-only arm leaves its common epilogue unreachable.
    out.push_str("#[allow(unreachable_code)]\n'dispatch: loop {\n");
    for (pc, _) in arms.iter().rev() {
        writeln!(out, "'arm{pc:#x}: {{").unwrap();
    }
    out.push_str("match next_pc {\n");
    for (pc, _) in &arms {
        writeln!(out, "{pc:#x} => break 'arm{pc:#x},").unwrap();
    }
    out.push_str(fallback);
    out.push_str("}\n");
    for ((_, code), targets) in arms.into_iter().zip(edges) {
        writeln!(
            out,
            "}}\n{{\n{code}\n}}\nm.cpu.pc = next_pc;\nm.finish_block()?;"
        )
        .unwrap();
        for to in targets {
            writeln!(out, "if next_pc == {to:#x} {{ break 'arm{to:#x}; }}").unwrap();
        }
        out.push_str("continue 'dispatch;\n");
    }
    out.push_str("}\n");
    Some(out)
}

/// The line a summarized call is emitted as (`emit_summarized_call`),
/// which `RegisterLocals::rewrite` replaces.
const SUMMARIZED_CALL: &str = "if let Err(trap) = m.call_summarized(";

/// A window arm running a structured function that has an effect summary
/// (`EmitOptions::regalloc_summarized_entries`): the function, and the
/// locals it may read or write, and those it may write. Rewritten by
/// `RegisterLocals` as a call storing and reloading only those.
const SUMMARIZED_ENTRY: &str = "if let Err(trap) = m.run_entry_summarized(";

/// Guest state a window's locals may hold that the `Core` does not:
/// general register n at bit n, SP and NZCV above.
type Dirty = u64;
const DIRTY_SP: Dirty = 1 << 32;
const DIRTY_NZCV: Dirty = 1 << 33;

/// What a line of a window's arms does with the `Core`.
enum Kind {
    Plain,
    /// A helper reading or writing NZCV in the `Core`.
    Flags,
    /// A call into other windows: the `Core` method and its arguments.
    Call(&'static str, String),
    /// A call of a lifted leaf function with an effect summary
    /// (`EmitOptions::call_summaries`): its return address, the callee,
    /// and the locals it may read or write, and those it may write.
    /// A window arm's structured function with a summary
    /// (`SUMMARIZED_ENTRY`): the callee and the locals it may read or
    /// write, and those it may write. Unlike a guest call nothing is
    /// expected of the PC after it: the window goes on wherever it is,
    /// and the locals it did not touch still hold the guest's values.
    SummarizedEntry {
        callee: String,
        touched: Dirty,
        writes: Dirty,
    },
    Summarized {
        next: u64,
        callee: String,
        touched: Dirty,
        writes: Dirty,
        /// In a lifted function with transitive summaries: a callee's
        /// early return returns from this function too (its final store
        /// writes every local), for the caller to continue, instead of
        /// running other code here while a caller further out holds
        /// locals.
        propagate: bool,
    },
    /// A helper reading general registers in the `Core`, and writing them
    /// with `reload`.
    Helper {
        reload: bool,
    },
}

/// A line of a window's arms (`RegisterLocals::rewrite`), with its brace
/// depth before and after and the locals it assigns.
struct Piece {
    indent: String,
    line: String,
    kind: Kind,
    before: usize,
    after: usize,
    writes: Dirty,
}

/// The locals a rewritten line assigns: `r.xN = `, `r.sp = `, and NZCV
/// through `r.fl` (any flag operation but `condition`, which reads it).
fn local_writes(line: &str) -> Dirty {
    let mut dirty = 0;
    for (at, _) in line.match_indices("r.x") {
        let rest = &line[at + 3..];
        let digits = rest.chars().take_while(char::is_ascii_digit).count();
        if digits == 0 || at > 0 && line[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_')
        {
            continue;
        }
        let index: u32 = rest[..digits].parse().expect("register digits");
        if RegisterLocals::assigned(&rest[digits..])
            || rest[digits..].trim_start().starts_with("+=")
        {
            dirty |= 1 << index;
        }
    }
    if line
        .match_indices("r.sp")
        .any(|(at, _)| RegisterLocals::assigned(&line[at + 4..]))
    {
        dirty |= DIRTY_SP;
    }
    if line.contains("r.fl.nzcv = ")
        || line
            .match_indices("r.fl.")
            .any(|(at, _)| sets_flags(&line[at + 5..]))
    {
        dirty |= DIRTY_NZCV;
    }
    if line.contains("&mut r") {
        dirty = Dirty::MAX;
    }
    dirty
}

/// Whether the `Flags` method call at the start of `call` (after `r.fl.`)
/// may write NZCV: any but `condition`, and ADD/SUB and add-with-carry
/// whose last argument (whether to set the flags) is not `false`.
fn sets_flags(call: &str) -> bool {
    if call.starts_with("condition(") || call.starts_with("nzcv") {
        return false;
    }
    if !(call.starts_with("add_sub(") || call.starts_with("add_with_carry(")) {
        return true;
    }
    let open = call.find('(').expect("a call");
    let mut depth = 0usize;
    for (at, c) in call[open..].char_indices() {
        match c {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    let arguments = &call[open + 1..open + at];
                    let last = arguments.rsplit(',').next().unwrap_or("").trim();
                    return last != "false";
                }
            }
            _ => {}
        }
    }
    true
}

/// `line` without the contents of its string literals.
fn without_strings(line: &str) -> Cow<'_, str> {
    if !line.contains(['"', '\'']) {
        return Cow::Borrowed(line);
    }
    let mut code = String::with_capacity(line.len());
    let mut quoted = false;
    let mut escaped = false;
    for c in line.chars() {
        if quoted {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                quoted = false;
            }
            continue;
        }
        if c == '"' {
            quoted = true;
        } else if c != '\'' {
            code.push(c);
        }
    }
    Cow::Owned(code)
}

/// `text` without each `m.cpu.pc = X;` line that another `m.cpu.pc = `
/// line follows with only constants moved into registers between: nothing
/// can read the first.
fn without_overwritten_pc(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let constant_move = |line: &str| {
        let Some((dest, value)) = line.split_once(" = 0x") else {
            return false;
        };
        let index = dest
            .strip_prefix("r.x")
            .or_else(|| dest.strip_prefix("m.cpu.regs[")?.strip_suffix(']'));
        // A constant in-bounds index cannot trap or observe the PC.
        if !matches!(index.and_then(|i| i.parse::<u8>().ok()), Some(0..=30)) {
            return false;
        }
        let value = value.strip_suffix(';').unwrap_or(value);
        let value = value.strip_suffix("u64").unwrap_or(value);
        !value.is_empty() && value.chars().all(|c| c.is_ascii_hexdigit())
    };
    let pc_store = |line: &str| line.starts_with("m.cpu.pc = ") && line.ends_with(';');
    let mut text = String::with_capacity(text.len());
    for (index, line) in lines.iter().enumerate() {
        if pc_store(line.trim()) {
            let next = lines[index + 1..]
                .iter()
                .map(|line| line.trim())
                .find(|line| !constant_move(line));
            if next.is_some_and(pc_store) {
                continue;
            }
        }
        text.push_str(line);
        text.push('\n');
    }
    text
}

/// Each call in `line` that hands the `Cpu` to a helper (`&mut m.cpu`,
/// `&m.cpu`), wrapped as a block that stores `store` first and, when the
/// helper may write, runs `reload` after (also when it fails, so the
/// window's final store keeps what it left). Only the call is wrapped: an
/// inline fast path on the same line keeps its locals.
fn wrap_cpu_helpers(line: &str, store: &str, reload: &str) -> String {
    let mut text = String::with_capacity(line.len());
    let mut rest = line;
    loop {
        // The earliest helper call left in the line: (start of the call,
        // index of its opening parenthesis, whether it may write).
        // Only a free function handed the whole `Cpu` (`&m.cpu` then `,`
        // or `)`), never a method (`.copy_from_slice(&m.cpu.vectors[7]..)`)
        // nor a field of the `Cpu` passed by reference.
        let found = [("(&mut m.cpu", true), ("(&m.cpu", false)]
            .iter()
            .filter_map(|&(pattern, writes)| {
                rest.match_indices(pattern).find_map(|(at, _)| {
                    let whole = rest[at + pattern.len()..].starts_with([',', ')']);
                    // Back over the helper's path to the start of its name.
                    let start = rest[..at]
                        .rfind(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':'))
                        .map_or(0, |i| i + 1);
                    let free = start < at && !rest[..start].ends_with('.');
                    (whole && free).then_some((start, at, writes))
                })
            })
            .min_by_key(|&(start, _, _)| start);
        let Some((start, open, writes)) = found else {
            text.push_str(rest);
            return text;
        };
        // The call's closing parenthesis.
        let mut depth = 0usize;
        let mut close = None;
        for (offset, c) in rest[open..].char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(open + offset);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else {
            text.push_str(rest);
            return text;
        };
        let call = &rest[start..=close];
        let question = rest[close + 1..].starts_with('?');
        let after = if writes { reload } else { "" };
        text.push_str(&rest[..start]);
        if question {
            write!(text, "{{ {store}let called = {call}; {after}called? }}").unwrap();
            rest = &rest[close + 2..];
        } else {
            write!(text, "{{ {store}let called = {call}; {after}called }}").unwrap();
            rest = &rest[close + 1..];
        }
    }
}

/// `m.cpu.sp` (the place, not a longer name) replaced by the local `r.sp`.
fn replace_sp(line: &str) -> String {
    let mut text = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(at) = rest.find("m.cpu.sp") {
        let after = &rest[at + "m.cpu.sp".len()..];
        text.push_str(&rest[..at]);
        if after.starts_with(|c: char| c.is_alphanumeric() || c == '_') {
            text.push_str("m.cpu.sp");
        } else {
            text.push_str("r.sp");
        }
        rest = after;
    }
    text.push_str(rest);
    text
}

/// The stack alignment check `emit_sp_alignment_check` writes.
/// Its trap is built out of line (`unaligned_sp`, `AT_HELPER`): the check
/// stands before every SP-based access, and an inline `format!` there put
/// the formatting code in every hot path that touches the stack.
const SP_ALIGNMENT_CHECK: &str = "if base & 15 != 0 { return Err(unaligned_sp(m.cpu.pc)); }";

/// `body` with the PC stored only where it leaves with a trap, when its
/// fallible calls (`)?`) and stack alignment checks are the only reasons it
/// needs the PC; otherwise None.
fn pc_on_error_paths(body: &str, pc: u64) -> Option<String> {
    let stripped = body.replace(SP_ALIGNMENT_CHECK, "").replace(")?", ")");
    if needs_pc(&stripped) || body.matches('?').count() != body.matches(")?").count() {
        return None;
    }
    let check =
        SP_ALIGNMENT_CHECK.replacen("{ return", &format!("{{ m.cpu.pc = {pc:#x}; return"), 1);
    Some(
        body.replace(SP_ALIGNMENT_CHECK, &check)
            .replace(")?", &format!(").at(m, {pc:#x})?")),
    )
}

/// Written once into every generated source: `.at(m, pc)` on a fallible
/// call's result stores the instruction's PC on its error path only. A
/// generic helper rather than a `map_err` closure per call site, which the
/// compiler would type-check, borrow-check and compile as a function each.
const AT_HELPER: &str = "#[allow(dead_code)]\ntrait At<T> { fn at(self, m: &mut echora_guest::Core, pc: u64) -> Result<T, Trap>; }\n\
impl<T> At<T> for Result<T, Trap> { #[inline(always)] fn at(self, m: &mut echora_guest::Core, pc: u64) -> Result<T, Trap> { if self.is_err() { m.cpu.pc = pc; } self } }\n\
/// The trap of a stack access with SP not 16-byte aligned (`SP_ALIGNMENT_CHECK`).\n\
#[allow(dead_code)]\n#[cold]\n#[inline(never)]\nfn unaligned_sp(pc: u64) -> Trap { Trap::InvalidState { message: format!(\"unaligned SP memory access at {pc:#x}\") } }\n";

/// With `EmitOptions::cold_fp_exact`, written into a region's source: the
/// exact scalar float helpers the inline paths fall back to, each behind
/// one cold, never-inlined wrapper the region's call sites share (the
/// helpers are inlinable, so each site would otherwise hold a copy).
const COLD_FP_HELPERS: &[(&str, &str, &str)] = &[
    (
        "fp_binary",
        "op: echora_guest::simd::FpBinaryOp, size: echora_guest::simd::FpSize, rd: u8, rn: u8, rm: u8",
        "op, size, rd, rn, rm",
    ),
    (
        "fp_ternary",
        "op: echora_guest::simd::FpTernaryOp, size: echora_guest::simd::FpSize, rd: u8, rn: u8, rm: u8, ra: u8",
        "op, size, rd, rn, rm, ra",
    ),
    (
        "fp_compare",
        "size: echora_guest::simd::FpSize, rn: u8, rm: Option<u8>, signaling: bool",
        "size, rn, rm, signaling",
    ),
];

/// A region's source with `EmitOptions::cold_fp_exact`: its calls of the
/// helpers in `COLD_FP_HELPERS` through the region's cold wrappers
/// (written after the header, `header_end` bytes in, for the helpers it
/// calls).
fn cold_fp_helpers(source: &str, header_end: usize) -> String {
    let (header, body) = source.split_at(header_end);
    let mut body = body.to_owned();
    let mut wrappers = String::new();
    for (name, parameters, arguments) in COLD_FP_HELPERS {
        let call = format!("echora_guest::simd::{name}(");
        if !body.contains(&call) {
            continue;
        }
        body = body.replace(&call, &format!("cold_{name}("));
        writeln!(
            wrappers,
            "/// `echora_guest::simd::{name}` out of the hot code (`EmitOptions::cold_fp_exact`).\n\
             #[cold]\n#[inline(never)]\n\
             fn cold_{name}(cpu: &mut echora_guest::cpu::Cpu, {parameters}) -> Result<(), Trap> {{ echora_guest::simd::{name}(cpu, {arguments}) }}"
        )
        .unwrap();
    }
    format!("{header}{wrappers}{body}")
}

/// Whether an instruction's emitted code might observe `m.cpu.pc`: it can
/// trap or return early, reads the PC, or calls a CPU or SIMD helper other
/// than the pure arithmetic ones.
fn needs_pc(body: &str) -> bool {
    const PURE: &[&str] = &[
        "m.cpu.add_sub(",
        "m.cpu.add_with_carry(",
        "m.cpu.condition(",
        "m.cpu.logical_flags(",
        "m.cpu.conditional_compare(",
        "m.cpu.conditional_compare_negative(",
    ];
    if body.contains('?') || body.contains("Err(") || body.contains("Trap") {
        return true;
    }
    let reads_pc = body
        .match_indices("m.cpu.pc")
        .any(|(at, _)| !body[at + 8..].starts_with(" ="));
    if reads_pc || body.contains("simd::") || body.contains("m.spin_hint") {
        return true;
    }
    body.match_indices("m.cpu.")
        .filter(|(at, _)| {
            let rest = &body[at + 6..];
            rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .is_some_and(|end| rest[end..].starts_with('('))
        })
        .any(|(at, _)| !PURE.iter().any(|pure| body[at..].starts_with(pure)))
}

/// `local_pc`: the block's successor goes to the window's `next_pc` local,
/// which its loop stores into `m.cpu.pc` after the block (see
/// `emit_split_windows`), so the host compiler can see constant successors
/// and branch to them directly instead of dispatching through memory.
fn emit_instruction_body(
    output: &mut String,
    record: &TranslatedInstruction,
    last: bool,
    local_pc: bool,
) {
    use Instruction::*;
    let pc = record.pc;
    let next = pc.wrapping_add(4);
    let mut sets_pc = false;
    let successor = if local_pc { "next_pc" } else { "m.cpu.pc" };
    // After a direct call the callee left its return PC in `m.cpu.pc`.
    // With `EmitOptions::known_returns` the window goes on at the return
    // point as a constant (no dispatch), and any other PC leaves it.
    let returned;
    let after_call = if local_pc && REGALLOC_BODY.get() {
        returned = format!(
            "                next_pc = {next:#x};\n                if m.cpu.pc != next_pc {{ return Ok(()); }}\n"
        );
        returned.as_str()
    } else if local_pc && KNOWN_RETURNS.get() && !IN_FUNCTION.get() {
        returned = format!(
            "                next_pc = {next:#x};\n                if m.cpu.pc != next_pc {{ return m.finish_block(); }}\n"
        );
        returned.as_str()
    } else if local_pc {
        "                next_pc = m.cpu.pc;\n"
    } else {
        ""
    };
    match &record.instruction {
        Nop => {}
        SpinHint => writeln!(output, "                m.spin_hint();").unwrap(),
        PAuthDisabledHint { hint } => {
            writeln!(
                output,
                "                m.cpu.pauth_disabled_hint(cpu::PAuthHint::{hint:?});"
            )
            .unwrap();
        }
        PAuthDisabledReturn { key } => {
            writeln!(output, "                {successor} = m.cpu.pauth_disabled_return(cpu::InstructionAuthKey::{key:?});").unwrap();
            emit_return_leaves(output, local_pc);
            sets_pc = true;
        }
        StripLrInstructionPac => output.push_str(
            "                m.cpu.strip_lr_instruction_pac(m.memory.address_space_end())?;\n",
        ),
        ClearExclusive => output.push_str("                m.memory.clear_exclusive();\n"),
        Barrier => output.push_str(
            "                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);\n",
        ),
        Adr { rd, address } => put(output, *rd, 64, false, &format!("{address:#x}")),
        Branch { target, link } => {
            if *link {
                put(output, 30, 64, false, &format!("{next:#x}"));
            }
            if *link
                && REGALLOC_BODY.get()
                && REGALLOC_INLINED.with_borrow(|inlined| inlined.contains(&pc))
            {
                writeln!(output, "                {successor} = {target:#x};").unwrap();
            } else if *link {
                writeln!(output, "                m.cpu.pc = {target:#x};").unwrap();
                match emit_plt_stub(output, pc, *target, true) {
                    Some(direct) => emit_call_predicted(output, next, direct),
                    None if function_call(pc, *target).is_some()
                        && let Some((touched, writes)) =
                            SUMMARIES.with_borrow(|summaries| summaries.as_ref()?.get(target).copied()) =>
                    {
                        let callee = match function_call(pc, *target) {
                            Some(Some(index)) => format!("function_at({index})"),
                            _ => format!("run_function_{target:x}"),
                        };
                        writeln!(
                            output,
                            "                {SUMMARIZED_CALL}{next:#x}, {callee}, {touched:#x}, {writes:#x}, {}) {{ return Err(trap); }}",
                            u8::from(IN_FUNCTION.get() && (TRANSITIVE.get() || REGALLOC_BODY.get()))
                        )
                        .unwrap();
                    }
                    None if function_call(pc, *target).is_some() => {
                        let callee = match function_call(pc, *target) {
                            Some(Some(index)) => {
                                writeln!(output, "                let callee = function_at({index});").unwrap();
                                "callee".to_owned()
                            }
                            _ => format!("run_function_{target:x}"),
                        };
                        writeln!(
                            output,
                            "                if let Err(trap) = m.call_window({next:#x}, {callee}) {{ return Err(trap); }}"
                        )
                        .unwrap();
                    }
                    None if let Some((callee, touched, writes)) = window_call(pc, *target) => {
                        // The callee's window returns whenever it leaves
                        // (its RETs too), and when a call inside it comes
                        // back early: such an early return here returns
                        // from this window as well (`1`), so no other code
                        // runs while a caller holds locals.
                        writeln!(
                            output,
                            "                {SUMMARIZED_CALL}{next:#x}, {callee}, {touched:#x}, {writes:#x}, 1) {{ return Err(trap); }}"
                        )
                        .unwrap();
                    }
                    None => match direct_call_window(pc, *target) {
                        Some(window) => writeln!(
                            output,
                            "                if let Err(trap) = m.call_window({next:#x}, run_window_{window:x}) {{ return Err(trap); }}"
                        )
                        .unwrap(),
                        None => emit_call(output, next),
                    },
                }
                output.push_str(after_call);
            } else if emit_plt_stub(output, pc, *target, false).is_some() {
                writeln!(
                    output,
                    "                {successor} = {};",
                    reg(17, 64, false)
                )
                .unwrap();
            } else {
                writeln!(output, "                {successor} = {target:#x};").unwrap();
            }
            sets_pc = true;
        }
        BranchCond { target, condition } => {
            // Fused: the flag setter before it computed the condition.
            let test = if FUSE
                .get()
                .is_some_and(|(setter, _)| setter + 4 == record.pc)
            {
                "fused".to_string()
            } else {
                format!("m.cpu.condition({condition})")
            };
            writeln!(
                output,
                "                {successor} = if {test} {{ {target:#x} }} else {{ {next:#x} }};"
            )
            .unwrap();
            sets_pc = true;
        }
        CompareBranch {
            rt,
            bits,
            nonzero,
            target,
        } => {
            let comparison = if *nonzero { "!=" } else { "==" };
            writeln!(output, "                {successor} = if {} {comparison} 0 {{ {target:#x} }} else {{ {next:#x} }};", reg(*rt, *bits, false)).unwrap();
            sets_pc = true;
        }
        TestBranch {
            rt,
            bit,
            nonzero,
            target,
        } => {
            let comparison = if *nonzero { "!=" } else { "==" };
            writeln!(output, "                {successor} = if ({} & (1u64 << {bit})) {comparison} 0 {{ {target:#x} }} else {{ {next:#x} }};", reg(*rt, 64, false)).unwrap();
            sets_pc = true;
        }
        BranchReg { rn, link } => {
            writeln!(
                output,
                "                let target = {};",
                reg(*rn, 64, false)
            )
            .unwrap();
            if *link {
                put(output, 30, 64, false, &format!("{next:#x}"));
            }
            if *link {
                output.push_str("                m.cpu.pc = target;\n");
                if REGALLOC_BODY.get()
                    && FUNCTIONS
                        .with_borrow(|functions| functions.as_ref().is_some_and(|set| set.table))
                {
                    // A target that is a lifted function's entry runs it
                    // directly, found through the site's cache.
                    writeln!(
                        output,
                        "                static CALL_SITE_{pc:X}: echora_guest::CallCache = echora_guest::CallCache::new();\n                if let Err(trap) = m.call_indirect({next:#x}, &CALL_SITE_{pc:X}) {{ return Err(trap); }}"
                    )
                    .unwrap();
                } else {
                    emit_call(output, next);
                }
                output.push_str(after_call);
            } else {
                writeln!(output, "                {successor} = target;").unwrap();
                if *rn == 30 {
                    emit_return_leaves(output, local_pc);
                }
            }
            sets_pc = true;
        }
        Svc { number } => writeln!(output, "                m.svc({number})?;").unwrap(),
        MoveWide {
            rd,
            bits,
            op,
            immediate,
            shift,
        } => {
            let immediate = (*immediate as u64) << shift;
            let value = match op {
                WideOp::Zero => format!("{immediate:#x}u64"),
                WideOp::Not => format!("!{immediate:#x}u64"),
                WideOp::Keep => format!(
                    "({} & !{:#x}u64) | {immediate:#x}u64",
                    reg(*rd, *bits, false),
                    0xffff_u64 << shift
                ),
            };
            put(output, *rd, *bits, false, &value);
        }
        AddSubImmediate {
            rd,
            rn,
            bits,
            immediate,
            subtract,
            flags,
        } => {
            if let Some((_, condition)) = FUSE.get().filter(|(setter, _)| *setter == record.pc) {
                writeln!(output, "                let lhs = {};\n                let rhs = {immediate:#x}u64;\n                let value = m.cpu.add_sub(lhs, rhs, {subtract}, {bits}, false);\n                let fused = {};", reg(*rn, *bits, true), fused_condition(Some(*subtract), *bits, condition)).unwrap();
            } else {
                writeln!(output, "                let lhs = {};\n                let value = m.cpu.add_sub(lhs, {immediate:#x}, {subtract}, {bits}, {flags});", reg(*rn, *bits, true)).unwrap();
            }
            put(output, *rd, *bits, !flags, "value");
        }
        AddSubShifted {
            rd,
            rn,
            rm,
            bits,
            shift,
            amount,
            subtract,
            flags,
        } => {
            let fused = FUSE.get().filter(|(setter, _)| *setter == record.pc);
            writeln!(output, "                let lhs = {};\n                let rhs = {};\n                let value = m.cpu.add_sub(lhs, rhs, {subtract}, {bits}, {});", reg(*rn, *bits, false), shifted(reg(*rm, *bits, false), *shift, *amount, *bits), *flags && fused.is_none()).unwrap();
            if let Some((_, condition)) = fused {
                writeln!(
                    output,
                    "                let fused = {};",
                    fused_condition(Some(*subtract), *bits, condition)
                )
                .unwrap();
            }
            put(output, *rd, *bits, false, "value");
        }
        AddSubExtended {
            rd,
            rn,
            rm,
            bits,
            option,
            amount,
            subtract,
            flags,
        } => {
            let fused = FUSE.get().filter(|(setter, _)| *setter == record.pc);
            writeln!(output, "                let lhs = {};\n                let rhs = cpu::extend({}, {option}, {amount});\n                let value = m.cpu.add_sub(lhs, rhs, {subtract}, {bits}, {});", reg(*rn, *bits, true), reg(*rm, 64, false), *flags && fused.is_none()).unwrap();
            if let Some((_, condition)) = fused {
                writeln!(
                    output,
                    "                let fused = {};",
                    fused_condition(Some(*subtract), *bits, condition)
                )
                .unwrap();
            }
            put(output, *rd, *bits, !flags, "value");
        }
        AddCarry {
            rd,
            rn,
            rm,
            bits,
            subtract,
            flags,
        } => {
            writeln!(output, "                let lhs = {};\n                let rhs = {}{};\n                let carry = m.cpu.nzcv & 2 != 0;\n                let value = m.cpu.add_with_carry(lhs, rhs, carry, {bits}, {flags});", reg(*rn, *bits, false), if *subtract { "!" } else { "" }, reg(*rm, *bits, false)).unwrap();
            put(output, *rd, *bits, false, "value");
        }
        LogicalShifted {
            rd,
            rn,
            rm,
            bits,
            op,
            invert,
            shift,
            amount,
        } => {
            writeln!(output, "                let lhs = {};\n                let rhs = {}({});\n                let value = {};", reg(*rn, *bits, false), if *invert { "!" } else { "" }, shifted(reg(*rm, *bits, false), *shift, *amount, *bits), logical(*op, "lhs", "rhs")).unwrap();
            if *op == LogicalOp::Ands {
                match FUSE.get().filter(|(setter, _)| *setter == record.pc) {
                    Some((_, condition)) => writeln!(
                        output,
                        "                let fused = {};",
                        fused_condition(None, *bits, condition)
                    )
                    .unwrap(),
                    None => writeln!(
                        output,
                        "                m.cpu.logical_flags(value, {bits});"
                    )
                    .unwrap(),
                }
            }
            put(output, *rd, *bits, false, "value");
        }
        LogicalImmediate {
            rd,
            rn,
            bits,
            op,
            mask,
        } => {
            writeln!(
                output,
                "                let value = {};",
                logical(*op, &reg(*rn, *bits, false), &format!("{mask:#x}u64"))
            )
            .unwrap();
            if *op == LogicalOp::Ands {
                match FUSE.get().filter(|(setter, _)| *setter == record.pc) {
                    Some((_, condition)) => writeln!(
                        output,
                        "                let fused = {};",
                        fused_condition(None, *bits, condition)
                    )
                    .unwrap(),
                    None => writeln!(
                        output,
                        "                m.cpu.logical_flags(value, {bits});"
                    )
                    .unwrap(),
                }
            }
            put(output, *rd, *bits, *op != LogicalOp::Ands, "value");
        }
        Bitfield {
            rd,
            rn,
            bits,
            op,
            rotation,
            sign_bit,
            write_mask,
            top_mask,
        } => {
            writeln!(output, "                let source = {};\n                let rotated = cpu::shift(source, 3, {rotation}, {bits});", reg(*rn, *bits, false)).unwrap();
            match op {
                BitfieldOp::Unsigned => writeln!(output, "                let value = rotated & {write_mask:#x}u64 & {top_mask:#x}u64;").unwrap(),
                BitfieldOp::Signed => writeln!(output, "                let top = if (source >> {sign_bit}) & 1 != 0 {{ cpu::width_mask({bits}) }} else {{ 0 }};\n                let value = (top & !{top_mask:#x}u64) | (rotated & {write_mask:#x}u64 & {top_mask:#x}u64);").unwrap(),
                BitfieldOp::Merge => writeln!(output, "                let old = {};\n                let bottom = (old & !{write_mask:#x}u64) | (rotated & {write_mask:#x}u64);\n                let value = (old & !{top_mask:#x}u64) | (bottom & {top_mask:#x}u64);", reg(*rd, *bits, false)).unwrap(),
            }
            put(output, *rd, *bits, false, "value");
        }
        Extract {
            rd,
            rn,
            rm,
            bits,
            lsb,
        } => {
            let value = if *lsb == 0 {
                reg(*rm, *bits, false)
            } else {
                format!(
                    "({} >> {lsb}) | ({} << {})",
                    reg(*rm, *bits, false),
                    reg(*rn, *bits, false),
                    bits - lsb
                )
            };
            put(output, *rd, *bits, false, &value);
        }
        Select {
            rd,
            rn,
            rm,
            bits,
            condition,
            operation,
        } => {
            let rhs = match operation {
                0 => reg(*rm, *bits, false),
                1 => format!("{}.wrapping_add(1)", reg(*rm, *bits, false)),
                2 => format!("!{}", reg(*rm, *bits, false)),
                3 => format!("{}.wrapping_neg()", reg(*rm, *bits, false)),
                _ => unreachable!(),
            };
            writeln!(output, "                let value = if m.cpu.condition({condition}) {{ {} }} else {{ {rhs} }};", reg(*rn, *bits, false)).unwrap();
            put(output, *rd, *bits, false, "value");
        }
        ConditionalCompare {
            rn,
            bits,
            rhs,
            condition,
            nzcv,
        } => {
            let rhs = match rhs {
                CompareOperand::Register(rm) => reg(*rm, *bits, false),
                CompareOperand::Immediate(value) => format!("{value}u64"),
            };
            writeln!(output, "                let lhs = {};\n                let rhs = {rhs};\n                m.cpu.conditional_compare(lhs, rhs, {bits}, {condition}, {nzcv});", reg(*rn, *bits, false)).unwrap();
        }
        MultiplyAdd {
            rd,
            rn,
            rm,
            ra,
            bits,
            subtract,
        } => {
            writeln!(output, "                let product = {}.wrapping_mul({});\n                let value = {}.{}(product);", reg(*rn, *bits, false), reg(*rm, *bits, false), reg(*ra, *bits, false), if *subtract { "wrapping_sub" } else { "wrapping_add" }).unwrap();
            put(output, *rd, *bits, false, "value");
        }
        UnsignedMultiplyAddLong { rd, rn, rm, ra } => {
            writeln!(
                output,
                "                let value = cpu::unsigned_multiply_add_long({}, {}, {});",
                reg(*rn, 32, false),
                reg(*rm, 32, false),
                reg(*ra, 64, false)
            )
            .unwrap();
            put(output, *rd, 64, false, "value");
        }
        MultiplyHigh { rd, rn, rm, signed } => {
            let cast = if *signed { "as i64 as i128" } else { "as u128" };
            let value = format!(
                "((({} {cast}) * ({} {cast})) >> 64) as u64",
                reg(*rn, 64, false),
                reg(*rm, 64, false)
            );
            put(output, *rd, 64, false, &value);
        }
        Divide {
            rd,
            rn,
            rm,
            bits,
            signed,
        } => {
            writeln!(
                output,
                "                let lhs = {};\n                let rhs = {};",
                reg(*rn, *bits, false),
                reg(*rm, *bits, false)
            )
            .unwrap();
            let expression = if *signed {
                format!(
                    "(cpu::sign_extend(lhs, {bits}) as i64).wrapping_div(cpu::sign_extend(rhs, {bits}) as i64) as u64"
                )
            } else {
                "lhs / rhs".to_owned()
            };
            writeln!(
                output,
                "                let value = if rhs == 0 {{ 0 }} else {{ {expression} }};"
            )
            .unwrap();
            put(output, *rd, *bits, false, "value");
        }
        VariableShift {
            rd,
            rn,
            rm,
            bits,
            shift,
        } => {
            let value = format!(
                "cpu::shift({}, {shift}, ({} & {}) as u8, {bits})",
                reg(*rn, *bits, false),
                reg(*rm, *bits, false),
                bits - 1
            );
            put(output, *rd, *bits, false, &value);
        }
        CountLeading { rd, rn, bits, sign } => {
            writeln!(
                output,
                "                let source = {};",
                reg(*rn, *bits, false)
            )
            .unwrap();
            let value = if *sign {
                format!(
                    "((if source & (1u64 << {}) != 0 {{ !source }} else {{ source }}) as u{bits}).leading_zeros() as u64 - 1",
                    bits - 1
                )
            } else {
                format!("(source as u{bits}).leading_zeros() as u64")
            };
            put(output, *rd, *bits, false, &value);
        }
        ReverseBits { rd, rn, bits } => put(
            output,
            *rd,
            *bits,
            false,
            &format!(
                "({} as u{bits}).reverse_bits() as u64",
                reg(*rn, *bits, false)
            ),
        ),
        ReverseBytes {
            rd,
            rn,
            bits,
            group_bits,
        } => {
            writeln!(
                output,
                "                let source = {};",
                reg(*rn, *bits, false)
            )
            .unwrap();
            let pieces: Vec<_> = (0..*bits).step_by(*group_bits as usize).map(|offset| format!("((((source >> {offset}) as u{group_bits}).swap_bytes() as u64) << {offset})")).collect();
            put(output, *rd, *bits, false, &pieces.join(" | "));
        }
        CompareAndSwap {
            rs,
            rt,
            rn,
            bytes,
            acquire,
            release,
        } => {
            address(
                output,
                *rn,
                Address::Immediate {
                    offset: 0,
                    writeback: Writeback::None,
                },
            );
            let bits = if *bytes == 8 { 64 } else { 32 };
            writeln!(
                output,
                "                let expected = {};\n                let desired = {};",
                reg(*rs, bits, false),
                reg(*rt, bits, false),
            )
            .unwrap();
            writeln!(output, "                let observed = m.memory.compare_exchange_single_thread(address, {bytes}, expected, desired, {acquire}, {release})?;").unwrap();
            // A swap that cannot change memory is an atomic read: a poll.
            writeln!(
                output,
                "                if expected == desired {{ m.spin_hint(); }}"
            )
            .unwrap();
            // Rs can alias either source, including Rn. Update it only after
            // every operand is captured and the memory operation succeeds.
            put(output, *rs, bits, false, "observed");
        }
        CompareAndSwapPair {
            rs,
            rt,
            rn,
            bytes,
            acquire,
            release,
        } => {
            address(
                output,
                *rn,
                Address::Immediate {
                    offset: 0,
                    writeback: Writeback::None,
                },
            );
            let bits = bytes * 8;
            writeln!(
                output,
                "                let expected = ({}, {});\n                let desired = ({}, {});",
                reg(*rs, bits, false),
                reg(*rs + 1, bits, false),
                reg(*rt, bits, false),
                reg(*rt + 1, bits, false),
            )
            .unwrap();
            writeln!(output, "                let observed = m.memory.compare_exchange_pair_single_thread(address, {bytes}, expected, desired, {acquire}, {release})?;").unwrap();
            writeln!(
                output,
                "                if expected == desired {{ m.spin_hint(); }}"
            )
            .unwrap();
            // As for CAS: write the pair only after every operand is
            // captured and the memory operation succeeded.
            put(output, *rs, bits, false, "observed.0");
            put(output, *rs + 1, bits, false, "observed.1");
        }
        AtomicAdd {
            rs,
            rt,
            rn,
            bytes,
            acquire,
            release,
        } => {
            address(
                output,
                *rn,
                Address::Immediate {
                    offset: 0,
                    writeback: Writeback::None,
                },
            );
            let bits = if *bytes == 8 { 64 } else { 32 };
            writeln!(
                output,
                "                let addend = {};",
                reg(*rs, bits, false)
            )
            .unwrap();
            // Rt==31 suppresses acquire, independently of the release bit.
            let effective_acquire = *acquire && *rt != 31;
            writeln!(output, "                let observed = m.memory.fetch_add_single_thread(address, {bytes}, addend, {effective_acquire}, {release})?;").unwrap();
            // Capture Rn/SP and Rs/ZR before Rt changes: all source/destination
            // aliases are legal, and faults must leave the destination intact.
            put(output, *rt, bits, false, "observed");
        }
        LoadAcquireRcpc { rt, rn, bytes } => {
            address(
                output,
                *rn,
                Address::Immediate {
                    offset: 0,
                    writeback: Writeback::None,
                },
            );
            writeln!(output, "                let loaded = m.memory.load_acquire_rcpc_single_thread(address, {bytes})?;").unwrap();
            put(
                output,
                *rt,
                if *bytes == 8 { 64 } else { 32 },
                false,
                "loaded",
            );
        }
        LoadAcquireRcsc { rt, rn, bytes } => {
            address(
                output,
                *rn,
                Address::Immediate {
                    offset: 0,
                    writeback: Writeback::None,
                },
            );
            writeln!(output, "                let loaded = m.memory.load_acquire_rcsc_single_thread(address, {bytes})?;").unwrap();
            put(
                output,
                *rt,
                if *bytes == 8 { 64 } else { 32 },
                false,
                "loaded",
            );
        }
        LoadExclusive {
            rt,
            rn,
            bytes,
            acquire,
        } => {
            address(
                output,
                *rn,
                Address::Immediate {
                    offset: 0,
                    writeback: Writeback::None,
                },
            );
            writeln!(output, "                let loaded = m.memory.load_exclusive_single_thread(address, {bytes}, {acquire})?;").unwrap();
            // Rn/SP was captured before Rt changes, so Rt == Rn is fine.
            put(
                output,
                *rt,
                if *bytes == 8 { 64 } else { 32 },
                false,
                "loaded",
            );
        }
        StoreExclusive {
            rs,
            rt,
            rn,
            bytes,
            release,
        } => {
            address(
                output,
                *rn,
                Address::Immediate {
                    offset: 0,
                    writeback: Writeback::None,
                },
            );
            writeln!(
                output,
                "                let value = {};",
                reg(*rt, if *bytes == 8 { 64 } else { 32 }, false)
            )
            .unwrap();
            writeln!(output, "                let stored = m.memory.store_exclusive_single_thread(address, {bytes}, value, {release})?;").unwrap();
            // Ws gets 0 on success and 1 on failure; a fault leaves it intact.
            put(output, *rs, 32, false, "u64::from(!stored)");
        }
        StoreRelease { rt, rn, bytes } => {
            address(
                output,
                *rn,
                Address::Immediate {
                    offset: 0,
                    writeback: Writeback::None,
                },
            );
            writeln!(
                output,
                "                let value = {};",
                reg(*rt, if *bytes == 8 { 64 } else { 32 }, false)
            )
            .unwrap();
            writeln!(
                output,
                "                m.memory.store_release_single_thread(address, {bytes}, value)?;"
            )
            .unwrap();
        }
        LoadStore {
            rt,
            rn,
            bytes,
            op,
            address: mode,
        } => {
            let writeback = address(output, *rn, *mode);
            match op {
                MemoryOp::Store => write_memory(
                    output,
                    *bytes,
                    "address",
                    &reg(*rt, if *bytes == 8 { 64 } else { 32 }, false),
                ),
                MemoryOp::Load { .. } => {
                    writeln!(
                        output,
                        "                let loaded = {};",
                        read_memory(*bytes, "address")
                    )
                    .unwrap();
                    load_register(output, *rt, *bytes, *op, "loaded");
                }
            }
            if let Some(value) = writeback {
                put(output, *rn, 64, true, &value);
            }
        }
        LoadStorePair {
            rt,
            rt2,
            rn,
            bytes,
            op,
            offset,
            writeback,
        } => {
            let update = address(
                output,
                *rn,
                Address::Immediate {
                    offset: *offset,
                    writeback: *writeback,
                },
            );
            writeln!(
                output,
                "                let second_address = address.wrapping_add({bytes});"
            )
            .unwrap();
            match op {
                MemoryOp::Store => {
                    write_memory(
                        output,
                        *bytes,
                        "address",
                        &reg(*rt, if *bytes == 8 { 64 } else { 32 }, false),
                    );
                    write_memory(
                        output,
                        *bytes,
                        "second_address",
                        &reg(*rt2, if *bytes == 8 { 64 } else { 32 }, false),
                    );
                }
                MemoryOp::Load { .. } => {
                    writeln!(
                        output,
                        "                let first = {};\n                let second = {};",
                        read_memory(*bytes, "address"),
                        read_memory(*bytes, "second_address")
                    )
                    .unwrap();
                    load_register(output, *rt, *bytes, *op, "first");
                    load_register(output, *rt2, *bytes, *op, "second");
                }
            }
            if let Some(value) = update {
                put(output, *rn, 64, true, &value);
            }
        }
        LoadStoreVectorPair {
            rt,
            rt2,
            rn,
            load,
            offset,
            writeback,
        } => {
            let update = address(
                output,
                *rn,
                Address::Immediate {
                    offset: *offset,
                    writeback: *writeback,
                },
            );
            if DIRECT_Q_PAIRS.get() {
                // `EmitOptions::direct_q_pairs`: the body of
                // `Cpu::load_q_pair`/`store_q_pair` written out, the same
                // single `GuestView::read`/`write` of the 32 bytes (its
                // range check and trap, then one copy) and both registers
                // written after the read. Eight direct 8-byte accesses
                // instead (single-copy atomic each, so never merged) made
                // memcpy 27% slower than the out-of-line call.
                if *load {
                    writeln!(
                        output,
                        "                {{ let mut bytes = [0u8; 32]; m.memory.read(address, &mut bytes)?; \
                         let mut first = [0u8; 16]; first.copy_from_slice(&bytes[..16]); let mut second = [0u8; 16]; second.copy_from_slice(&bytes[16..]); \
                         m.cpu.vectors[{rt}] = u128::from_le_bytes(first); m.cpu.vectors[{rt2}] = u128::from_le_bytes(second); }}"
                    )
                    .unwrap();
                } else {
                    writeln!(
                        output,
                        "                {{ let mut bytes = [0u8; 32]; bytes[..16].copy_from_slice(&m.cpu.vectors[{rt}].to_le_bytes()); bytes[16..].copy_from_slice(&m.cpu.vectors[{rt2}].to_le_bytes()); \
                         m.memory.write(address, &bytes)?; }}"
                    )
                    .unwrap();
                }
            } else if *load {
                writeln!(
                    output,
                    "                m.cpu.load_q_pair(&m.memory, address, {rt}, {rt2})?;"
                )
                .unwrap();
            } else {
                writeln!(
                    output,
                    "                m.cpu.store_q_pair(&mut m.memory, address, {rt}, {rt2})?;"
                )
                .unwrap();
            }
            if let Some(value) = update {
                put(output, *rn, 64, true, &value);
            }
        }
        LoadLiteral {
            rt,
            bytes,
            signed,
            bits,
            address,
        } => {
            writeln!(
                output,
                "                let loaded = {};",
                read_memory(*bytes, &format!("{address:#x}"))
            )
            .unwrap();
            load_register(
                output,
                *rt,
                *bytes,
                MemoryOp::Load {
                    signed: *signed,
                    bits: *bits,
                },
                "loaded",
            );
        }
        ReadPhysicalCounter { rt } => {
            // Sample once after the instruction's budget/tick check, including
            // an XZR destination. The runtime owns clock/epoch/frequency policy.
            output.push_str("                let counter = m.physical_counter_ticks();\n");
            put(output, *rt, 64, false, "counter");
        }
        ReadThreadPointer { rt, read_only } => put(
            output,
            *rt,
            64,
            false,
            if *read_only {
                "m.cpu.tpidrro_el0"
            } else {
                "m.cpu.tpidr_el0"
            },
        ),
        WriteThreadPointer { rt } => writeln!(
            output,
            "                m.cpu.tpidr_el0 = {};",
            reg(*rt, 64, false)
        )
        .unwrap(),
        StripPac { rd } => writeln!(
            output,
            "                m.cpu.strip_pac({rd}, m.memory.address_space_end())?;"
        )
        .unwrap(),
        PacGeneric { rd, rn, rm } => {
            let value = format!(
                "{{ let h = ({} ^ ({}).rotate_left(29)).wrapping_mul(0x9e37_79b9_7f4a_7c15); \
                 (h ^ (h >> 29)) & 0xffff_ffff_0000_0000 }}",
                reg(*rn, 64, false),
                reg(*rm, 64, true)
            );
            put(output, *rd, 64, false, &value);
        }
        PAuthDisabledData | CacheMaintenance => {}
        ReadNzcv { rt } => put(output, *rt, 64, false, "(u64::from(m.cpu.nzcv) << 28)"),
        WriteNzcv { rt } => writeln!(
            output,
            "                m.cpu.nzcv = (({} >> 28) & 0xf) as u8;",
            reg(*rt, 64, false)
        )
        .unwrap(),
        Crc32 {
            rd,
            rn,
            rm,
            bytes,
            castagnoli,
        } => {
            let data_bits = if *bytes == 8 { 64 } else { 32 };
            let value = format!(
                "u64::from(echora_guest::cpu::crc32(({}) as u32, {}, {bytes}, {castagnoli}))",
                reg(*rn, 32, false),
                reg(*rm, data_bits, false)
            );
            put(output, *rd, 32, false, &value);
        }
        ReadCacheType { rt } => {
            // Cortex-A78 cache geometry: 64-byte I/D lines, PIPT L1I, 64-byte
            // ERG/CWG; IDC/DIC report that maintenance is required.
            put(output, *rt, 64, false, "0x8444_c004u64");
        }
        ConditionalCompareNegative {
            rn,
            bits,
            rhs,
            condition,
            nzcv,
        } => {
            let rhs = match rhs {
                CompareOperand::Register(rm) => reg(*rm, *bits, false),
                CompareOperand::Immediate(value) => format!("{value}u64"),
            };
            writeln!(output, "                let lhs = {};\n                let rhs = {rhs};\n                m.cpu.conditional_compare_negative(lhs, rhs, {bits}, {condition}, {nzcv});", reg(*rn, *bits, false)).unwrap();
        }
        MultiplyAddLong {
            rd,
            rn,
            rm,
            ra,
            signed,
            subtract,
        } => {
            let widen = if *signed {
                "as u32 as i32 as i64 as u64"
            } else {
                "as u32 as u64"
            };
            writeln!(
                output,
                "                let product = (({}) {widen}).wrapping_mul(({}) {widen});\n                let value = ({}).{}(product);",
                reg(*rn, 32, false),
                reg(*rm, 32, false),
                reg(*ra, 64, false),
                if *subtract { "wrapping_sub" } else { "wrapping_add" }
            )
            .unwrap();
            put(output, *rd, 64, false, "value");
        }
        AtomicMemory {
            op,
            rs,
            rt,
            rn,
            bytes,
            acquire,
            release,
        } => {
            address(
                output,
                *rn,
                Address::Immediate {
                    offset: 0,
                    writeback: Writeback::None,
                },
            );
            let bits = if *bytes == 8 { 64 } else { 32 };
            writeln!(
                output,
                "                let operand = {};",
                reg(*rs, bits, false)
            )
            .unwrap();
            let effective_acquire = *acquire && (*rt != 31 || *op == AtomicOp::Swap);
            writeln!(output, "                let observed = m.memory.atomic_rmw_single_thread(address, {bytes}, echora_guest::memory::AtomicOp::{op:?}, operand, {effective_acquire}, {release})?;").unwrap();
            put(output, *rt, bits, false, "observed");
        }
        ReadFpControl { rt, status } => {
            let field = if *status { "fpsr" } else { "fpcr" };
            put(output, *rt, 64, false, &format!("u64::from(m.cpu.{field})"));
        }
        WriteFpControl { rt, status } => {
            let field = if *status { "fpsr" } else { "fpcr" };
            writeln!(
                output,
                "                m.cpu.{field} = {} as u32;",
                reg(*rt, 64, false)
            )
            .unwrap();
        }
        Simd(op) => match op {
            SimdOp::LoadStore {
                rt,
                rn,
                bytes,
                load,
                address: mode,
            } => {
                let writeback = address(output, *rn, *mode);
                if *load {
                    output.push_str(&vector_load("address", *rt, *bytes));
                } else {
                    output.push_str(&vector_store("address", *rt, *bytes));
                }
                if let Some(value) = writeback {
                    put(output, *rn, 64, true, &value);
                }
            }
            SimdOp::LoadStorePair {
                rt,
                rt2,
                rn,
                bytes,
                load,
                offset,
                writeback,
            } => {
                let update = address(
                    output,
                    *rn,
                    Address::Immediate {
                        offset: *offset,
                        writeback: *writeback,
                    },
                );
                if *load {
                    output.push_str(&vector_load_pair(*rt, *rt2, *bytes));
                } else {
                    output.push_str(&vector_store_pair(*rt, *rt2, *bytes));
                }
                if let Some(value) = update {
                    put(output, *rn, 64, true, &value);
                }
            }
            SimdOp::TransferMultiple {
                rt,
                rn,
                registers,
                structure,
                bits,
                q,
                load,
                post,
            } => {
                let call = crate::simd_misc::emit_transfer(op).unwrap_or_else(|| format!(
                    "echora_guest::simd::transfer_multiple(&mut m.cpu, &mut m.memory, address, {rt}, {registers}, {structure}, {bits}, {q}, {load})?"
                ));
                structure_transfer(output, *rn, *post, &call);
            }
            SimdOp::TransferSingle {
                rt,
                rn,
                registers,
                bits,
                index,
                load,
                post,
            } => {
                let call = crate::simd_misc::emit_transfer(op).unwrap_or_else(|| format!(
                    "echora_guest::simd::transfer_single(&mut m.cpu, &mut m.memory, address, {rt}, {registers}, {bits}, {index}, {load})?"
                ));
                structure_transfer(output, *rn, *post, &call);
            }
            SimdOp::LoadReplicate {
                rt,
                rn,
                registers,
                bits,
                q,
                post,
            } => {
                let call = crate::simd_misc::emit_transfer(op).unwrap_or_else(|| format!(
                    "echora_guest::simd::load_replicate(&mut m.cpu, &m.memory, address, {rt}, {registers}, {bits}, {q})?"
                ));
                structure_transfer(output, *rn, *post, &call);
            }
            SimdOp::LoadLiteral { rt, bytes, address } => {
                // A typed literal where inlined code calls methods on it;
                // the helper call stays as it was.
                let literal = if INLINE_VECTOR.get() {
                    format!("{address:#x}u64")
                } else {
                    format!("{address:#x}")
                };
                output.push_str(&vector_load(&literal, *rt, *bytes));
            }
            other => {
                let inline = INLINE_VECTOR
                    .get()
                    .then(|| crate::simd::emit_inline(other))
                    .flatten()
                    .map(|text| {
                        if COUNT_FALLBACKS.get() {
                            count_fallbacks(&text)
                        } else {
                            text
                        }
                    });
                let call = inline.unwrap_or_else(|| {
                    crate::simd::emit_call(other).expect("non-memory SIMD operation")
                });
                writeln!(output, "                {call}").unwrap();
            }
        },
        Undefined => {
            writeln!(output, "                return Err(Trap::UndefinedInstruction {{ pc: {pc:#x}, word: {:#x} }});", record.word).unwrap();
            sets_pc = true;
        }
        Unsupported => {
            writeln!(output, "                return Err(Trap::UnsupportedInstruction {{ pc: {pc:#x}, word: {:#x} }});", record.word).unwrap();
            sets_pc = true;
        }
    }
    if !sets_pc && last {
        writeln!(output, "                {successor} = {next:#x};").unwrap();
    }
}

/// `check_entry`: each block checks its page and records its start (single
/// dispatch functions); split windows check once on entry instead.
/// Block starts whose entries generated code records with `trace_hit`:
/// ECHORA_TRACE_PCS at lift time, comma-separated hexadecimal guest
/// addresses. Only the region crates holding them change.
fn traced_pcs() -> &'static std::collections::BTreeSet<u64> {
    static PCS: std::sync::OnceLock<std::collections::BTreeSet<u64>> = std::sync::OnceLock::new();
    PCS.get_or_init(|| {
        std::env::var("ECHORA_TRACE_PCS")
            .unwrap_or_default()
            .split(',')
            .filter_map(|pc| u64::from_str_radix(pc.trim().trim_start_matches("0x"), 16).ok())
            .collect()
    })
}

fn emit_block_cases(output: &mut String, blocks: &[BasicBlock], check_entry: bool) {
    for block in blocks {
        writeln!(output, "            {:#x} => {{", block.start).unwrap();
        emit_block_body(output, block, check_entry, false, true);
        output.push_str("            }\n");
    }
}

fn emit_block_body(
    output: &mut String,
    block: &BasicBlock,
    check_entry: bool,
    spin_head: bool,
    resumable: bool,
) {
    if traced_pcs().contains(&block.start) {
        output.push_str("                m.trace_hit();\n");
    }
    // A loop that only another thread can end polls on (see `crate::spin`):
    // each pass through its head counts as a poll, so the thread hands its
    // worker on soon instead of spinning out its slice.
    if spin_head {
        output.push_str("                m.spin_hint();\n");
    }
    let count = block.instructions.len();
    let fuse = FUSE.replace(fusion(block));
    let runs = if FLOAT_RUNS.get() {
        float_runs_in(block, FLOAT_RUN_LOADS.get() && INLINE_VECTOR.get())
    } else {
        Vec::new()
    };
    // With MXCSR groups, scalar groups take the scalar float operations; a
    // float run holding a load keeps its own copy (no group overlaps it),
    // the others give way.
    let (runs, scalar_groups) = if MXCSR_GROUPS.get() {
        let holds_load = |&(start, end): &(usize, usize)| {
            block.instructions[start..end].iter().any(|record| {
                matches!(&record.instruction, Instruction::Simd(op) if crate::simd::float_run_load(op))
            })
        };
        let kept: Vec<(usize, usize)> = runs.iter().copied().filter(holds_load).collect();
        let groups = scalar_groups_in(block)
            .into_iter()
            .filter(|&(start, end)| kept.iter().all(|&(s, e)| end <= s || e <= start))
            .collect();
        (kept, groups)
    } else {
        (runs, Vec::new())
    };
    // Vector float runs hold no scalar float run's operation: disjoint.
    let vector_runs = if MXCSR_GROUPS.get() {
        vector_groups_in(block)
    } else if VECTOR_FLOAT_RUNS.get() && INLINE_VECTOR.get() {
        vector_runs_in(block)
    } else {
        Vec::new()
    };
    let mut skip_to = 0;
    // Each instruction's code, and whether it is an inlined float operation
    // `hoist_fp_mode` may group (with its PC).
    let mut pieces: Vec<(String, Option<u64>)> = Vec::new();
    for (index, instruction) in block.instructions.iter().enumerate() {
        if index < skip_to {
            continue;
        }
        let mut body = String::new();
        if let Some(&(_, end)) = scalar_groups.iter().find(|&&(start, _)| start == index) {
            emit_scalar_group(
                &mut body,
                &block.instructions[index..end],
                check_entry,
                resumable,
            );
            skip_to = end;
            pieces.push((body, None));
            continue;
        }
        if let Some(&(_, end)) = runs.iter().find(|&&(start, _)| start == index) {
            emit_float_run(
                &mut body,
                &block.instructions[index..end],
                check_entry,
                resumable,
            );
            skip_to = end;
            pieces.push((body, None));
            continue;
        }
        if let Some(&(_, end)) = vector_runs.iter().find(|&&(start, _)| start == index) {
            emit_vector_run(
                &mut body,
                &block.instructions[index..end],
                check_entry,
                resumable,
            );
            skip_to = end;
            pieces.push((body, None));
            continue;
        }
        let block_size = (index == 0 && !REGALLOC_BODY.get()).then_some(count);
        if REGALLOC_BODY.get()
            && matches!(
                instruction.instruction,
                Instruction::ReadPhysicalCounter { .. }
            )
        {
            // The counter reads the steps, which a charged block holds
            // whole: as in window code.
            body.push_str("                m.steps += *n; *n = 0;\n");
        }
        if REGALLOC_BODY.get()
            && index + 1 == count
            && matches!(
                instruction.instruction,
                Instruction::Branch { link: true, .. } | Instruction::BranchReg { link: true, .. }
            )
            && !REGALLOC_INLINED.with_borrow(|inlined| inlined.contains(&instruction.pc))
        {
            // The callee charges its own blocks against exact steps.
            body.push_str("                m.steps += *n; *n = 0;\n");
        }
        emit_instruction(
            &mut body,
            instruction,
            index + 1 == count,
            block_size,
            check_entry,
            resumable,
        );
        let grouped = (HOIST_FP_MODE.get() && index > 0 && fp_mode_test(&body).is_some())
            .then_some(instruction.pc);
        pieces.push((body, grouped));
    }
    let body = hoist_fp_mode(pieces);
    FUSE.set(fuse);
    if REGALLOC_BODY.get() {
        writeln!(output, "                *n += {count};").unwrap();
        // A spin hint reads the steps (and may lower the stop word, which
        // the function's next test sees, as a preemption).
        output.push_str(&body.replace(
            "m.spin_hint();",
            "{ m.steps += *n; *n = 0; m.spin_hint(); }",
        ));
        return;
    }
    if SPLIT_TICKS.get()
        && let Some((tick, rest)) = body.split_once(")?;\n")
        && !tick.contains("enter_window")
        && let Some((indent, call)) = tick.rsplit_once("m.tick_")
        && let Some((kind, arguments)) = call.split_once('(')
    {
        // A block nothing in which can return an error past its charge
        // never has a trap settled inside it: it need not be tagged.
        let tagged = !(UNTAGGED_BLOCKS.get() && !rest.contains('?') && !rest.contains("Err("));
        let resumable = kind == "block_at";
        if DEFERRED_CHARGES.get() {
            // A block with no host boundary that cannot trap, call, read
            // the counter or poll: its instructions join the window's
            // pending count, which the next charge, call or the window's
            // end adds to the steps.
            let observes = [
                "?",
                "Err(",
                "m.call",
                "physical_counter",
                "spin_hint",
                "trace_hit",
            ];
            let checked = EMISSION_ANALYSES.with_borrow(|analysis| {
                analysis
                    .as_deref()
                    .and_then(|analysis| analysis.resume.as_ref())
                    .is_none_or(|resume| resume.contains(&block.start))
            });
            if (!resumable || !checked) && !observes.iter().any(|text| rest.contains(text)) {
                output.push_str(&format!("{indent}*pending += {count};\n"));
                output.push_str(rest);
                return;
            }
            if pending_may_be_set(block.start) {
                flush_pending(output);
            }
        }
        if STEPS_LOCAL.get() {
            // The count is the window's local: an untagged block's charge
            // tests it against the stop word (the same relaxed load as
            // `Core::charge_block_at`) without the `Core`; the exact checks
            // and tagged charges go through the `Core`.
            let count = count as u64;
            if tagged {
                output.push_str(&format!(
                    "{indent}m.steps = *st; if !m.charge_block_at({arguments}, true) {{ let charged = m.charge_block_slow({arguments}, {resumable}); *st = m.steps; charged?; }} *st = m.steps;\n"
                ));
            } else {
                output.push_str(&format!(
                    "{indent}if *st + {count} <= m.stop.load(std::sync::atomic::Ordering::Relaxed) {{ *st += {count}; }} else {{ m.steps = *st; let charged = m.charge_block_slow({arguments}, {resumable}); *st = m.steps; charged?; }}\n"
                ));
            }
            output.push_str(rest);
            return;
        }
        if CACHED_STOP.get() && !IN_FUNCTION.get() && !tagged {
            // The window's copy of the stop word (`EmitOptions::cached_stop`):
            // the steps in the `Core` as before; only a charge it does not
            // clear reloads the word and takes the exact checks.
            let count = count as u64;
            output.push_str(&format!(
                "{indent}if m.steps + {count} <= stop {{ m.steps += {count}; }} else {{ stop = m.stop.load(std::sync::atomic::Ordering::Relaxed); if !m.charge_block_at({arguments}, false) {{ m.charge_block_slow({arguments}, {resumable})?; }} }}\n"
            ));
            output.push_str(rest);
            return;
        }
        output.push_str(&format!(
            "{indent}if !m.charge_block_at({arguments}, {tagged}) {{ m.charge_block_slow({arguments}, {resumable})?; }}\n"
        ));
        output.push_str(rest);
        return;
    }
    // A block nothing in which can return an error past its charge never
    // has a trap settled inside it: its charge need not tag it
    // (`Core::settle_block_trap`).
    if UNTAGGED_BLOCKS.get()
        && let Some((tick, rest)) = body.split_once(")?;\n")
        && !rest.contains('?')
        && !rest.contains("Err(")
        && !tick.contains("enter_window")
    {
        let untagged = tick
            .replacen("m.tick_block_at(", "m.tick_untagged_block_at(", 1)
            .replacen(
                "m.tick_inline_block_at(",
                "m.tick_untagged_inline_block_at(",
                1,
            );
        output.push_str(&untagged);
        output.push_str(")?;\n");
        output.push_str(rest);
    } else {
        output.push_str(&body);
    }
}

/// The inline paths' FPCR mode and sticky IXC test as an instruction's
/// code spells it (on `m.cpu` or, with FPCR and FPSR in locals, `r`), if
/// it holds one.
fn fp_mode_test(code: &str) -> Option<String> {
    let test = format!(
        "{} && m.cpu.fpsr & echora_guest::simd::FPSR_IXC != 0",
        crate::simd::FP_MODE
    );
    let local = test.replace("m.cpu.", "r.");
    [test, local]
        .into_iter()
        .find(|test| code.contains(test.as_str()))
}

/// A block's instructions' code (`emit_block_body`), with
/// `EmitOptions::hoist_fp_mode`: two or more consecutive inlined float
/// operations test the FPCR mode and IXC once, before the first. The test
/// is all a group's operations share: each keeps its operand and result
/// tests and its exact fallback. No helper writes FPCR or clears an FPSR
/// flag (they only add flags), so a test true before the group stays
/// true; one false stays false, and the group's operations take their
/// exact helpers, as each would have alone until IXC was raised.
fn hoist_fp_mode(pieces: Vec<(String, Option<u64>)>) -> String {
    let mut body = String::new();
    let mut index = 0;
    while index < pieces.len() {
        let end = (index..pieces.len())
            .find(|&at| pieces[at].1.is_none())
            .unwrap_or(pieces.len());
        let Some(first) = pieces[index].1.filter(|_| end - index >= 2) else {
            body.push_str(&pieces[index].0);
            index += 1;
            continue;
        };
        let name = format!("fp_mode_{first:x}");
        let test = fp_mode_test(&pieces[index].0).expect("a grouped operation tests the mode");
        let fpcr = test.split(" & (").next().expect("the mode test reads FPCR");
        let nonzero = format!("{fpcr} != 0 && {test}");
        writeln!(
            body,
            "                let {name} = ({test}, {fpcr} != 0 && {test});"
        )
        .unwrap();
        for (code, _) in &pieces[index..end] {
            body.push_str(
                &code
                    .replace(&nonzero, &format!("{name}.1"))
                    .replace(&test, &format!("{name}.0")),
            );
        }
        index = end;
    }
    body
}

/// Scalar single-precision operations a float run needs at least.
pub const FLOAT_RUN_MINIMUM: usize = 8;

/// The float runs of `block` (start and end indices): maximal sequences of
/// `crate::simd::float_run_op` operations, neither the block's first
/// instruction (its charge) nor its last (its successor), holding at least
/// `FLOAT_RUN_MINIMUM` arithmetic ones. Nothing in a run stores, branches,
/// calls or touches anything but S registers, FPCR and FPSR, so it can run
/// again from its start.
fn float_runs_in(block: &BasicBlock, loads: bool) -> Vec<(usize, usize)> {
    // Some(true): arithmetic; Some(false): a move, or with `loads` an S load.
    let kind = |record: &TranslatedInstruction| match &record.instruction {
        Instruction::Simd(op) if loads && crate::simd::float_run_load(op) => Some(false),
        Instruction::Simd(op) => crate::simd::float_run_op(op),
        _ => None,
    };
    let count = block.instructions.len();
    let mut runs = Vec::new();
    let mut index = 1;
    while index + 1 < count {
        if kind(&block.instructions[index]).is_none() {
            index += 1;
            continue;
        }
        let mut start = index;
        let mut arithmetic = 0;
        while index + 1 < count
            && let Some(counts) = kind(&block.instructions[index])
        {
            arithmetic += usize::from(counts);
            index += 1;
        }
        // With `loads`, only loads between the run's operations: one that
        // leads or ends the run runs before or after it as it would alone.
        let load = |record: &TranslatedInstruction| matches!(&record.instruction, Instruction::Simd(op) if crate::simd::float_run_load(op));
        let mut end = index;
        while start < end && load(&block.instructions[start]) {
            start += 1;
        }
        while start < end && load(&block.instructions[end - 1]) {
            end -= 1;
        }
        if arithmetic >= FLOAT_RUN_MINIMUM {
            runs.push((start, end));
        }
    }
    runs
}

/// Float runs over a translation (`EmitOptions::float_runs`): how many,
/// and the arithmetic operations they hold.
pub fn float_run_report(translation: &Translation, loads: bool) -> (usize, usize) {
    let mut report = (0, 0);
    for block in &translation.blocks {
        for (start, end) in float_runs_in(block, loads) {
            report.0 += 1;
            report.1 += block.instructions[start..end]
                .iter()
                .filter(|record| {
                    matches!(&record.instruction, Instruction::Simd(op) if crate::simd::float_run_op(op) == Some(true))
                })
                .count();
        }
    }
    report
}

/// A float run (`float_runs_in`), emitted twice: a fast copy on host
/// single-precision locals (`crate::simd::float_run_fast`), committed to
/// the vector registers only when FPCR is in the inline paths' mode, FPSR
/// already holds the sticky IXC, and every operand from before the run and
/// every result is normal or zero (a zero result exact), so the values are
/// the Arm ones and nothing else would be raised; else the exact copy, as
/// each operation is emitted alone, from the run's start.
fn emit_float_run(
    output: &mut String,
    run: &[TranslatedInstruction],
    check_entry: bool,
    resumable: bool,
) {
    let ops: Vec<SimdOp> = run
        .iter()
        .map(|record| match &record.instruction {
            Instruction::Simd(op) => *op,
            _ => unreachable!("float runs hold SIMD operations"),
        })
        .collect();
    let (fast, finals, gpr_finals) = crate::simd::float_run_fast(&ops);
    let (_, _, _, kit) = crate::simd::float_kit(crate::simd::FpSize::S);
    let commits: String = finals
        .iter()
        .map(|(register, value)| format!("m.cpu.vectors[{register}] = u128::from({value}); "))
        .chain(gpr_finals.iter().map(|(register, value)| {
            if *register == 31 {
                format!("m.cpu.sp = {value}; ")
            } else {
                format!("m.cpu.regs[{register}] = {value}; ")
            }
        }))
        .collect();
    writeln!(
        output,
        "                {{ {kit} let committed = {} && m.cpu.fpsr & echora_guest::simd::FPSR_IXC != 0 && {{ let mut good = true; {fast}if good {{ {commits}}} good }};",
        crate::simd::FP_MODE
    )
    .unwrap();
    // The exact copy, marked for `crate::census` (which counts the tests of
    // the path taken when the fast copy commits).
    let (open, close) = if crate::simd::census_on() {
        ("/*exact*/", "/*end exact*/")
    } else {
        ("", "")
    };
    let cold = if COLD_FP_EXACT.get() {
        " core::hint::cold_path();"
    } else {
        ""
    };
    writeln!(output, "                if !committed {{{cold}{open}").unwrap();
    for record in run {
        emit_instruction(output, record, false, None, check_entry, resumable);
    }
    writeln!(output, "                }}{close}\n                }}").unwrap();
}

/// Vector float runs in `block` (`EmitOptions::vector_float_runs`): as
/// `float_runs_in`, maximal sequences of two or more consecutive vector
/// float arithmetic operations (`crate::simd::vector_run_op`), not the
/// block's first instruction (which charges the block) or its last.
/// Nothing between two of a run's operations writes FPCR, calls a helper
/// or leaves the block: they are consecutive instructions.
pub(crate) fn vector_runs_in(block: &BasicBlock) -> Vec<(usize, usize)> {
    let held = |record: &TranslatedInstruction| matches!(&record.instruction, Instruction::Simd(op) if crate::simd::vector_run_op(op));
    let count = block.instructions.len();
    let mut runs = Vec::new();
    let mut index = 1;
    while index + 1 < count {
        if !held(&block.instructions[index]) {
            index += 1;
            continue;
        }
        let start = index;
        while index + 1 < count && held(&block.instructions[index]) {
            index += 1;
        }
        if index - start >= 2 {
            runs.push((start, index));
        }
    }
    runs
}

/// `ECHORA_LIFT_REPORT=helpers`: the SIMD and float operations each
/// region's options still emit as helper calls, by helper and form (the
/// operation without its registers), largest first. Each instruction counts
/// once, or with its window's weight (`weights`, as
/// `crate::vector_float_report`'s); an operation a vector run, a float run or
/// an MXCSR group takes is counted as emitted alone, which is what its
/// group's exact copy runs.
pub fn helper_report(
    translation: &Translation,
    region_bits: u32,
    options: EmitOptions,
    listed_options: EmitOptions,
    listed_regions: &BTreeSet<u64>,
    weights: Option<&BTreeMap<(u64, String), f64>>,
) -> String {
    let mut counts: BTreeMap<(String, String), f64> = BTreeMap::new();
    let mut total = 0.0;
    let functions = Arc::new(BTreeMap::new());
    let mut by_region: BTreeMap<u64, Vec<&BasicBlock>> = BTreeMap::new();
    for block in &translation.blocks {
        by_region
            .entry(block.start >> region_bits)
            .or_default()
            .push(block);
    }
    for (region, blocks) in by_region {
        let region_options = if listed_regions.contains(&region) {
            listed_options
        } else {
            options
        };
        let _settings = RegionSettings::set(region_options, region_bits, &functions, &None, &None);
        for block in blocks {
            let weight = match weights {
                Some(weights) => {
                    let window = format!("run_window_{:x}", block.start >> SPLIT_WINDOW_BITS);
                    weights.get(&(region, window)).copied().unwrap_or(0.0)
                }
                None => 1.0,
            };
            if weight == 0.0 {
                continue;
            }
            for record in &block.instructions {
                let simd = matches!(
                    record.instruction,
                    Instruction::Simd(_) | Instruction::LoadStoreVectorPair { .. }
                );
                if simd {
                    total += weight;
                }
                let mut body = String::new();
                emit_instruction_body(&mut body, record, false, false);
                // A helper of `echora_guest::simd`, or the CPU's own Q pair
                // transfers (`Cpu::load_q_pair`, `Cpu::store_q_pair`).
                let found = ["load_q_pair", "store_q_pair"]
                    .into_iter()
                    .find(|name| body.contains(&format!("m.cpu.{name}(")))
                    .or_else(|| {
                        let at = body.find("echora_guest::simd::")?;
                        let rest = &body[at + "echora_guest::simd::".len()..];
                        let helper = &rest[..rest.find('(')?];
                        (!helper.is_empty()
                            && helper
                                .chars()
                                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'))
                        .then_some(helper)
                    });
                let Some(helper) = found else {
                    continue;
                };
                if !simd {
                    total += weight;
                }
                let text = match &record.instruction {
                    Instruction::Simd(op) => format!("{op:?}"),
                    other => format!("{other:?}"),
                };
                let form: String = text
                    .split(", ")
                    .filter(|field| {
                        let field = field.trim_start();
                        !["rd:", "rn:", "rm:", "ra:", "rt:", "rt2:"]
                            .iter()
                            .any(|name| {
                                field.starts_with(name) || field.contains(&format!("{{ {name}"))
                            })
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                *counts.entry((helper.to_owned(), form)).or_default() += weight;
            }
        }
    }
    let mut rows: Vec<_> = counts.into_iter().collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let called: f64 = rows.iter().map(|row| row.1).sum();
    let mut out = format!(
        "helper calls: {:.0} of {:.0} SIMD and float operations ({:.1}%)\n",
        called.abs(),
        total.abs(),
        if total > 0.0 {
            100.0 * called / total
        } else {
            0.0
        }
    );
    let mut by_helper: BTreeMap<&str, f64> = BTreeMap::new();
    for ((helper, _), count) in &rows {
        *by_helper.entry(helper).or_default() += count;
    }
    let mut helpers: Vec<_> = by_helper.into_iter().collect();
    helpers.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (helper, count) in helpers {
        out.push_str(&format!("{count:>12.0}  {helper}\n"));
    }
    out.push_str("by form:\n");
    for ((helper, form), count) in rows.iter().take(200) {
        out.push_str(&format!("{count:>12.0}  {helper}  {form}\n"));
    }
    out
}

/// `EmitOptions::special_lanes` of the region being emitted.
pub(crate) fn special_lanes_on() -> bool {
    SPECIAL_LANES.get()
}

/// `EmitOptions::shared_float_tests` of the region being emitted.
pub(crate) fn shared_float_tests_on() -> bool {
    SHARED_FLOAT_TESTS.get()
}

/// With `EmitOptions::shared_float_tests`, written into a region's header:
/// the inline paths' tests of a raw single or double (`crate::simd`'s
/// `float_kit`), which each operation binds by name.
const FLOAT_TEST_HELPER: &str = "#[allow(dead_code)]\n#[inline(always)]\nfn fp_normal_32(value: u32) -> bool { let field = value & 0x7f80_0000u32; field != 0 && field != 0x7f80_0000u32 }\n\
#[allow(dead_code)]\n#[inline(always)]\nfn fp_zero_32(value: u32) -> bool { value & !0x8000_0000u32 == 0 }\n\
#[allow(dead_code)]\n#[inline(always)]\nfn fp_usable_32(value: u32) -> bool { fp_normal_32(value) | fp_zero_32(value) }\n\
#[allow(dead_code)]\n#[inline(always)]\nfn fp_smallest_normal_32(value: u32) -> bool { value & 0x7fff_ffffu32 == 0x0080_0000u32 }\n\
#[allow(dead_code)]\n#[inline(always)]\nfn fp_normal_64(value: u64) -> bool { let field = value & 0x7ff0_0000_0000_0000u64; field != 0 && field != 0x7ff0_0000_0000_0000u64 }\n\
#[allow(dead_code)]\n#[inline(always)]\nfn fp_zero_64(value: u64) -> bool { value & !0x8000_0000_0000_0000u64 == 0 }\n\
#[allow(dead_code)]\n#[inline(always)]\nfn fp_usable_64(value: u64) -> bool { fp_normal_64(value) | fp_zero_64(value) }\n\
#[allow(dead_code)]\n#[inline(always)]\nfn fp_smallest_normal_64(value: u64) -> bool { value & 0x7fff_ffff_ffff_ffffu64 == 0x0010_0000_0000_0000u64 }\n";

/// Whether `EmitOptions::mxcsr_groups` is in effect: with `inline_vector`,
/// on an x86-64 host (the translation builds on the machine that runs it).
pub fn mxcsr_groups_on(options: &EmitOptions) -> bool {
    options.mxcsr_groups && options.inline_vector && cfg!(target_arch = "x86_64")
}

/// Vector float groups in `block` (`EmitOptions::mxcsr_groups`): the runs
/// `vector_runs_in` finds, and a single operation an MXCSR group takes
/// (`crate::simd::mxcsr_group_op`) where no run holds it.
pub(crate) fn vector_groups_in(block: &BasicBlock) -> Vec<(usize, usize)> {
    let held = |record: &TranslatedInstruction| matches!(&record.instruction, Instruction::Simd(op) if crate::simd::vector_run_op(op));
    let single = |record: &TranslatedInstruction| matches!(&record.instruction, Instruction::Simd(op) if crate::simd::mxcsr_group_op(op));
    let count = block.instructions.len();
    let mut groups = Vec::new();
    let mut index = 1;
    while index + 1 < count {
        if !held(&block.instructions[index]) {
            index += 1;
            continue;
        }
        let start = index;
        while index + 1 < count && held(&block.instructions[index]) {
            index += 1;
        }
        if index - start >= 2 || single(&block.instructions[start]) {
            groups.push((start, index));
        }
    }
    groups
}

/// Scalar float groups in `block` (`EmitOptions::mxcsr_groups`): maximal
/// sequences of `crate::simd::scalar_group_op` operations, neither the
/// block's first instruction (its charge) nor its last, holding at least
/// one arithmetic operation: not a bit operation (FABS, FNEG, FMOV), and
/// not a conversion from or to an integer or a compare, which the inline
/// paths test as cheaply alone (a group of those would only add the MXCSR
/// clear and read).
pub(crate) fn scalar_groups_in(block: &BasicBlock) -> Vec<(usize, usize)> {
    let held = |record: &TranslatedInstruction| matches!(&record.instruction, Instruction::Simd(op) if crate::simd::scalar_group_op(op));
    let arithmetic = |record: &TranslatedInstruction| {
        !matches!(
            &record.instruction,
            Instruction::Simd(
                SimdOp::FpUnary {
                    op: crate::simd::FpUnaryOp::Abs
                        | crate::simd::FpUnaryOp::Neg
                        | crate::simd::FpUnaryOp::Mov,
                    ..
                } | SimdOp::IntToFp { .. }
                    | SimdOp::SimdIntToFp { .. }
                    | SimdOp::FpToInt { .. }
                    | SimdOp::FpCompare { .. }
            )
        )
    };
    let count = block.instructions.len();
    let mut groups = Vec::new();
    let mut index = 1;
    while index + 1 < count {
        if !held(&block.instructions[index]) {
            index += 1;
            continue;
        }
        let start = index;
        while index + 1 < count && held(&block.instructions[index]) {
            index += 1;
        }
        if block.instructions[start..index].iter().any(arithmetic) {
            groups.push((start, index));
        }
    }
    groups
}

/// A scalar float group (`scalar_groups_in`), emitted as a vector group
/// is: the fast copy (`crate::simd::scalar_group_mxcsr`), committed when
/// FPCR is in the inline paths' mode, FPSR holds the sticky IXC (and, for a
/// fused group, the host has FMA) and the host's flags and the tracked
/// results are clean; else the exact copy from the group's start.
fn emit_scalar_group(
    output: &mut String,
    run: &[TranslatedInstruction],
    check_entry: bool,
    resumable: bool,
) {
    let ops: Vec<SimdOp> = run
        .iter()
        .map(|record| match &record.instruction {
            Instruction::Simd(op) => *op,
            _ => unreachable!("scalar groups hold SIMD operations"),
        })
        .collect();
    let (fast, finals, writes, fused) = crate::simd::scalar_group_mxcsr(&ops);
    let mut commits: String = finals
        .iter()
        .map(|(register, value)| format!("m.cpu.vectors[{register}] = {value}; "))
        .collect();
    for (register, value) in &writes.general {
        commits.push_str(&format!("m.cpu.regs[{register}] = {value}; "));
    }
    if let Some(nzcv) = &writes.nzcv {
        commits.push_str(&format!("m.cpu.nzcv = {nzcv}; "));
    }
    let fma = if fused {
        " && cfg!(target_feature = \"fma\")"
    } else {
        ""
    };
    writeln!(
        output,
        "                {{ let committed = {} && m.cpu.fpsr & echora_guest::simd::FPSR_IXC != 0{fma} && {{ {fast}if good {{ {commits}}} good }};",
        crate::simd::FP_MODE
    )
    .unwrap();
    let (open, close) = if crate::simd::census_on() {
        ("/*exact*/", "/*end exact*/")
    } else {
        ("", "")
    };
    writeln!(output, "                if !committed {{{open}").unwrap();
    for record in run {
        emit_instruction(output, record, false, None, check_entry, resumable);
    }
    writeln!(output, "                }}{close}\n                }}").unwrap();
}

/// With `EmitOptions::mxcsr_groups`, written into a region's header: the
/// host's floating-point exception flags, cleared before a group and read
/// after it. `mxcsr_read` takes a value computed from every result of the
/// group as an operand, so the host compiler computes them first; the
/// group loads its operands after `mxcsr_clear`, which may write memory.
const MXCSR_HELPER: &str = r#"/// MXCSR's IE, DE, ZE, OE and UE flags (`EmitOptions::mxcsr_groups`).
#[allow(dead_code)]
const MXCSR_EXCEPTIONS: u32 = 0x1f;
/// Clears MXCSR's exception flags.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mxcsr_clear() {
    let mut csr = 0u32;
    // SAFETY: stores, changes and loads MXCSR through a local; only the
    // sticky flags (bits 0-5) change.
    unsafe { core::arch::asm!("stmxcsr [{p}]", "and dword ptr [{p}], -64", "ldmxcsr [{p}]", p = in(reg) &mut csr, options(nostack)) }
}
/// The lanes of a 4S (or 2S, upper lanes zero) result an MXCSR group
/// cannot trust: a denormal, exactly the smallest normal, or a NaN (a bit
/// per lane; `crate::simd::vector_group_mxcsr`). With the sign cleared the
/// signed compares order the magnitudes.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mxcsr_suspect_4s(value: u128) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 is part of every x86-64 target; the transmutes keep
    // all 128 bits in lane order.
    unsafe {
        let v: __m128i = core::mem::transmute::<u128, __m128i>(value);
        let a = _mm_and_si128(v, _mm_set1_epi32(0x7fff_ffff));
        let tiny = _mm_and_si128(_mm_cmpgt_epi32(a, _mm_setzero_si128()), _mm_cmplt_epi32(a, _mm_set1_epi32(0x0080_0001)));
        let nan = _mm_cmpgt_epi32(a, _mm_set1_epi32(0x7f80_0000));
        _mm_movemask_ps(_mm_castsi128_ps(_mm_or_si128(tiny, nan))) as u64
    }
}
/// Four singles in an SSE register, and back (`crate::simd::vector_group_mxcsr`
/// keeps a group's 4S values as `__m128`).
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_singles(value: u128) -> core::arch::x86_64::__m128 {
    // SAFETY: both are 128 bits; the lanes keep their order.
    unsafe { core::mem::transmute::<u128, core::arch::x86_64::__m128>(value) }
}
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_bits(value: core::arch::x86_64::__m128) -> u128 {
    // SAFETY: as `mx_singles`.
    unsafe { core::mem::transmute::<core::arch::x86_64::__m128, u128>(value) }
}
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_add(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    // SAFETY: SSE is part of every x86-64 target.
    unsafe { core::arch::x86_64::_mm_add_ps(a, b) }
}
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_sub(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    // SAFETY: as `mx_add`.
    unsafe { core::arch::x86_64::_mm_sub_ps(a, b) }
}
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_mul(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    // SAFETY: as `mx_add`.
    unsafe { core::arch::x86_64::_mm_mul_ps(a, b) }
}
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_div(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    // SAFETY: as `mx_add`.
    unsafe { core::arch::x86_64::_mm_div_ps(a, b) }
}
/// a * b + c, one rounding (FMLA). Without the host's FMA the group never
/// commits (its condition tests the feature); the lanes are then only
/// placeholders.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_mul_add(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128, c: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    #[cfg(target_feature = "fma")]
    // SAFETY: the target has FMA.
    return unsafe { core::arch::x86_64::_mm_fmadd_ps(a, b, c) };
    #[cfg(not(target_feature = "fma"))]
    return mx_add(mx_mul(a, b), c);
}
/// c - a * b, one rounding (FMLS).
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_mul_sub(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128, c: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    #[cfg(target_feature = "fma")]
    // SAFETY: the target has FMA.
    return unsafe { core::arch::x86_64::_mm_fnmadd_ps(a, b, c) };
    #[cfg(not(target_feature = "fma"))]
    return mx_sub(c, mx_mul(a, b));
}
/// |a| (FABD's last step: clears every lane's sign).
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_abs(a: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::*;
    // SAFETY: as `mx_add`.
    unsafe { _mm_and_ps(a, _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff))) }
}
/// FMAX and FMAXNM where no lane is a NaN (any NaN raises IE): the larger
/// lane, and +0 of +0 and -0 (where the lanes compare equal their AND,
/// which is the lane itself unless they are zeros of both signs).
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_max(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::*;
    // SAFETY: as `mx_add`.
    unsafe {
        let equal = _mm_cmpeq_ps(a, b);
        _mm_or_ps(_mm_andnot_ps(equal, _mm_max_ps(a, b)), _mm_and_ps(equal, _mm_and_ps(a, b)))
    }
}
/// FMIN and FMINNM as `mx_max`: -0 of +0 and -0 (their OR).
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_min(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::*;
    // SAFETY: as `mx_add`.
    unsafe {
        let equal = _mm_cmpeq_ps(a, b);
        _mm_or_ps(_mm_andnot_ps(equal, _mm_min_ps(a, b)), _mm_and_ps(equal, _mm_or_ps(a, b)))
    }
}
/// FRECPS: 2 - a * b, one rounding (needs the host's FMA, as `mx_mul_add`).
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_recip_step(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    // SAFETY: as `mx_add`.
    let two = unsafe { core::arch::x86_64::_mm_set1_ps(2.0) };
    mx_mul_sub(a, b, two)
}
/// FRSQRTS: (3 - a * b) / 2, one rounding and an exact halving where the
/// result is normal (the lane test sees the rest).
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_rsqrt_step(a: core::arch::x86_64::__m128, b: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    // SAFETY: as `mx_add`.
    let (three, half) = unsafe { (core::arch::x86_64::_mm_set1_ps(3.0), core::arch::x86_64::_mm_set1_ps(0.5)) };
    mx_mul(mx_mul_sub(a, b, three), half)
}
/// The first of each adjacent pair of Vm:Vn (pairwise forms): n0, n2,
/// m0, m2.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_evens(n: core::arch::x86_64::__m128, m: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    // SAFETY: as `mx_add`.
    unsafe { core::arch::x86_64::_mm_shuffle_ps::<0b10_00_10_00>(n, m) }
}
/// The second of each pair: n1, n3, m1, m3.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_odds(n: core::arch::x86_64::__m128, m: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    // SAFETY: as `mx_add`.
    unsafe { core::arch::x86_64::_mm_shuffle_ps::<0b11_01_11_01>(n, m) }
}
/// Lane `lane` of `a` in every lane (by element).
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_lane(a: core::arch::x86_64::__m128, lane: u8) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::_mm_shuffle_ps;
    // SAFETY: as `mx_add`.
    unsafe {
        match lane & 3 {
            0 => _mm_shuffle_ps::<0x00>(a, a),
            1 => _mm_shuffle_ps::<0x55>(a, a),
            2 => _mm_shuffle_ps::<0xaa>(a, a),
            _ => _mm_shuffle_ps::<0xff>(a, a),
        }
    }
}
/// `mxcsr_suspect_4s` of an `__m128`.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mxcsr_suspect_singles(value: core::arch::x86_64::__m128) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: as `mx_add`.
    unsafe {
        let a = _mm_and_si128(_mm_castps_si128(value), _mm_set1_epi32(0x7fff_ffff));
        let tiny = _mm_and_si128(_mm_cmpgt_epi32(a, _mm_setzero_si128()), _mm_cmplt_epi32(a, _mm_set1_epi32(0x0080_0001)));
        let nan = _mm_cmpgt_epi32(a, _mm_set1_epi32(0x7f80_0000));
        _mm_movemask_ps(_mm_castsi128_ps(_mm_or_si128(tiny, nan))) as u64
    }
}
/// The running extremes of a group's 4S results (`mx_track`): the
/// unsigned minimum of each lane's magnitude minus one (a zero wraps to the
/// top) and the unsigned maximum of its magnitude.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_track_start() -> (core::arch::x86_64::__m128i, core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 is part of every x86-64 target.
    unsafe { (_mm_set1_epi32(-1), _mm_setzero_si128()) }
}
/// Adds a result to the extremes: four instructions, where testing it
/// alone (`mxcsr_suspect_singles`) takes seven.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_track(value: core::arch::x86_64::__m128, lo: &mut core::arch::x86_64::__m128i, hi: &mut core::arch::x86_64::__m128i) {
    use core::arch::x86_64::*;
    // SAFETY: SSE4.1's `pminud`/`pmaxud` where the target has it (else
    // the compiler emulates them with SSE2).
    unsafe {
        let a = _mm_and_si128(_mm_castps_si128(value), _mm_set1_epi32(0x7fff_ffff));
        *lo = mx_min_u32(*lo, _mm_add_epi32(a, _mm_set1_epi32(-1)));
        *hi = mx_max_u32(*hi, a);
    }
}
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_min_u32(a: core::arch::x86_64::__m128i, b: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    #[cfg(target_feature = "sse4.1")]
    // SAFETY: the target has SSE4.1.
    return unsafe { core::arch::x86_64::_mm_min_epu32(a, b) };
    #[cfg(not(target_feature = "sse4.1"))]
    {
        let (x, y): ([u32; 4], [u32; 4]) = (mx_lanes(a), mx_lanes(b));
        mx_from_lanes(std::array::from_fn(|lane| x[lane].min(y[lane])))
    }
}
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_max_u32(a: core::arch::x86_64::__m128i, b: core::arch::x86_64::__m128i) -> core::arch::x86_64::__m128i {
    #[cfg(target_feature = "sse4.1")]
    // SAFETY: the target has SSE4.1.
    return unsafe { core::arch::x86_64::_mm_max_epu32(a, b) };
    #[cfg(not(target_feature = "sse4.1"))]
    {
        let (x, y): ([u32; 4], [u32; 4]) = (mx_lanes(a), mx_lanes(b));
        mx_from_lanes(std::array::from_fn(|lane| x[lane].max(y[lane])))
    }
}
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_lanes(a: core::arch::x86_64::__m128i) -> [u32; 4] {
    // SAFETY: 128 bits either way.
    unsafe { core::mem::transmute::<core::arch::x86_64::__m128i, [u32; 4]>(a) }
}
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_from_lanes(a: [u32; 4]) -> core::arch::x86_64::__m128i {
    // SAFETY: 128 bits either way.
    unsafe { core::mem::transmute::<[u32; 4], core::arch::x86_64::__m128i>(a) }
}
/// Whether the extremes saw a denormal, the smallest normal (some lane's
/// magnitude minus one below it) or a NaN (a magnitude above infinity's).
/// Unsigned compares as SSE4.1's min and max and an equality: `lo` below
/// 0x0080_0000 where min(lo, 0x007f_ffff) is `lo`, `hi` above 0x7f80_0000
/// where max(hi, 0x7f80_0001) is `hi`; one movemask for both.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mx_track_bad(lo: core::arch::x86_64::__m128i, hi: core::arch::x86_64::__m128i) -> u64 {
    use core::arch::x86_64::*;
    // SAFETY: SSE2 is part of every x86-64 target.
    unsafe {
        let tiny = _mm_cmpeq_epi32(mx_min_u32(lo, _mm_set1_epi32(0x007f_ffff)), lo);
        let nan = _mm_cmpeq_epi32(mx_max_u32(hi, _mm_set1_epi32(0x7f80_0001)), hi);
        _mm_movemask_epi8(_mm_or_si128(tiny, nan)) as u64
    }
}
/// A scalar result's magnitude into a group's extremes (`mx_track`'s
/// scalar form): single precision.
#[allow(dead_code)]
#[inline(always)]
fn mx_track_scalar32(bits: u32, lo: &mut u32, hi: &mut u32) {
    let a = bits & 0x7fff_ffff;
    *lo = (*lo).min(a.wrapping_sub(1));
    *hi = (*hi).max(a);
}
/// Double precision.
#[allow(dead_code)]
#[inline(always)]
fn mx_track_scalar64(bits: u64, lo: &mut u64, hi: &mut u64) {
    let a = bits & 0x7fff_ffff_ffff_ffff;
    *lo = (*lo).min(a.wrapping_sub(1));
    *hi = (*hi).max(a);
}
/// MXCSR, read after `after` is computed.
#[allow(dead_code, unsafe_code)]
#[inline(always)]
fn mxcsr_read(after: u64) -> u32 {
    let mut csr = 0u32;
    // SAFETY: stores MXCSR into a local; `after` only orders the read.
    unsafe { core::arch::asm!("/* {a} */", "stmxcsr [{p}]", a = in(reg) after, p = in(reg) &mut csr, options(nostack)) }
    csr
}
"#;

/// A vector float run (`vector_runs_in`), emitted twice: the fast copy
/// (`crate::simd::vector_run_fast`), committed only when FPCR is in the
/// inline paths' mode, FPSR already holds the sticky IXC and every lane is
/// what each operation's own fast path takes (it then raises nothing); else
/// the exact copy, each operation as it is emitted alone, from the run's
/// start: the fast copy wrote nothing, so the exact copy's helpers raise
/// the flags they raise today, in the same order.
fn emit_vector_run(
    output: &mut String,
    run: &[TranslatedInstruction],
    check_entry: bool,
    resumable: bool,
) {
    let ops: Vec<SimdOp> = run
        .iter()
        .map(|record| match &record.instruction {
            Instruction::Simd(op) => *op,
            _ => unreachable!("vector runs hold SIMD operations"),
        })
        .collect();
    if MXCSR_GROUPS.get() && crate::simd::mxcsr_group(&ops) {
        let (fast, finals, fused) = crate::simd::vector_group_mxcsr(&ops);
        let commits: String = finals
            .iter()
            .map(|(register, value)| format!("m.cpu.vectors[{register}] = {value}; "))
            .collect();
        // Fused operations need the host's FMA (`fmaf` in software rounds
        // through double): without it the exact copy runs.
        let fma = if fused {
            " && cfg!(target_feature = \"fma\")"
        } else {
            ""
        };
        writeln!(
            output,
            "                {{ let committed = {} && m.cpu.fpsr & echora_guest::simd::FPSR_IXC != 0{fma} && {{ {fast}if good {{ {commits}}} good }};",
            crate::simd::FP_MODE
        )
        .unwrap();
    } else {
        let (fast, finals) = crate::simd::vector_run_fast(&ops);
        let commits: String = finals
            .iter()
            .map(|(register, value)| format!("m.cpu.vectors[{register}] = {value}; "))
            .collect();
        writeln!(
            output,
            "                {{ let committed = {} && m.cpu.fpsr & echora_guest::simd::FPSR_IXC != 0 && {{ let mut good = true; {fast}if good {{ {commits}}} good }};",
            crate::simd::FP_MODE
        )
        .unwrap();
    }
    // The exact copy, marked for `crate::census` (which counts the tests of
    // the path taken when the fast copy commits).
    let (open, close) = if crate::simd::census_on() {
        ("/*exact*/", "/*end exact*/")
    } else {
        ("", "")
    };
    let cold = if COLD_FP_EXACT.get() {
        " core::hint::cold_path();"
    } else {
        ""
    };
    writeln!(output, "                if !committed {{{cold}{open}").unwrap();
    for record in run {
        emit_instruction(output, record, false, None, check_entry, resumable);
    }
    writeln!(output, "                }}{close}\n                }}").unwrap();
}

/// Blocks a lifted function may hold at most (`EmitOptions::functions`);
/// larger ones run through their windows only.
pub const FUNCTION_BLOCK_LIMIT: usize = 256;

/// Lifted functions (`EmitOptions::functions`): every BL target that starts
/// a block, with the blocks reachable from it in its region through
/// branches, both sides of conditional ones, fallthroughs and the return
/// point after a call, not entering another function's entry. A return, an
/// indirect branch, an SVC or another trapping end, a branch to another
/// function or out of the region leaves the function (its host function
/// returns with the PC there, and the caller's `Core::call_window`
/// continues through the window table). By entry: its blocks, in order.
pub fn functions(translation: &Translation, region_bits: u32) -> BTreeMap<u64, Vec<u64>> {
    functions_with(
        translation,
        region_bits,
        &BTreeSet::new(),
        FUNCTION_BLOCK_LIMIT,
        false,
    )
}

/// The blocks a lifted function may hold with `EmitOptions::regalloc`,
/// whose size caps (`regalloc::FUNCTION_INSTRUCTIONS`, `FUNCTION_BYTES`)
/// bound what it emits.
pub const REGALLOC_BLOCK_LIMIT: usize = 1024;

/// The blocks a lifted function may hold with
/// `EmitOptions::regalloc_split_capped`, whose pieces bound what each
/// structured function emits.
pub const REGALLOC_SPLIT_BLOCK_LIMIT: usize = 16_384;

/// [`functions`], with `extra` entries besides the BL targets (with
/// `EmitOptions::regalloc`: the translation's entries, which windows then
/// run as structured functions).
pub fn functions_with(
    translation: &Translation,
    region_bits: u32,
    extra: &BTreeSet<u64>,
    block_limit: usize,
    span_regions: bool,
) -> BTreeMap<u64, Vec<u64>> {
    use Instruction::*;
    let by_start: BTreeMap<u64, &BasicBlock> = translation
        .blocks
        .iter()
        .map(|block| (block.start, block))
        .collect();
    let entries: BTreeSet<u64> = translation
        .instructions
        .values()
        .filter_map(|record| match record.instruction {
            Branch { target, link: true } if by_start.contains_key(&target) => Some(target),
            _ => None,
        })
        .chain(
            extra
                .iter()
                .copied()
                .filter(|entry| by_start.contains_key(entry)),
        )
        .collect();
    let mut functions = BTreeMap::new();
    'entries: for &entry in &entries {
        let mut seen = BTreeSet::from([entry]);
        let mut pending = vec![entry];
        while let Some(start) = pending.pop() {
            let block = by_start[&start];
            let last = block
                .instructions
                .last()
                .expect("blocks have an instruction");
            let next = last.pc.wrapping_add(4);
            let successors = match &last.instruction {
                Branch {
                    target,
                    link: false,
                } => vec![*target],
                Branch { link: true, .. } | BranchReg { link: true, .. } => vec![next],
                BranchCond { target, .. }
                | CompareBranch { target, .. }
                | TestBranch { target, .. } => vec![*target, next],
                // A recovered jump table: its cases (a target the table
                // does not hold at run time leaves the function).
                BranchReg { link: false, .. }
                    if let Some(cases) = translation.jump_table_cases.get(&last.pc) =>
                {
                    cases.clone()
                }
                instruction if instruction.ends_block() => Vec::new(),
                _ => vec![next],
            };
            for successor in successors {
                if by_start.contains_key(&successor)
                    && (span_regions || successor >> region_bits == entry >> region_bits)
                    && (successor == entry || !entries.contains(&successor))
                    && seen.insert(successor)
                {
                    if seen.len() > block_limit {
                        continue 'entries;
                    }
                    pending.push(successor);
                }
            }
        }
        functions.insert(entry, seen.into_iter().collect());
    }
    functions
}

/// With `EmitOptions::functions`: the lifted functions by entry, each
/// with its index in the function table, and the region bits; with
/// `EmitOptions::function_table`, calls go through the table.
struct FunctionSet {
    entries: Arc<BTreeMap<u64, usize>>,
    region_bits: u32,
    table: bool,
}

thread_local! {
    /// The lifted functions of the emission running on this thread.
    static FUNCTIONS: std::cell::RefCell<Option<FunctionSet>> =
        const { std::cell::RefCell::new(None) };
}

/// How a BL at `from` to `target` reaches `target`'s lifted function: None
/// when it does not (no function, or one of another region without the
/// table); Some(None) directly; Some(Some(index)) through the function
/// table (`EmitOptions::function_table`), from any region.
fn function_call(from: u64, target: u64) -> Option<Option<usize>> {
    FUNCTIONS.with_borrow(|functions| {
        let set = functions.as_ref()?;
        let &index = set.entries.get(&target)?;
        let same_region = target >> set.region_bits == from >> set.region_bits;
        // With regalloc's own crates: always through the table (the crates
        // are packed after emission).
        if set.table && REGALLOC_SPLIT.get() {
            return Some(Some(index));
        }
        if set.table && !(REGALLOC.get() && same_region) {
            Some(Some(index))
        } else {
            (target >> set.region_bits == from >> set.region_bits).then_some(None)
        }
    })
}

/// Restores [`FUNCTIONS`] when it goes.
struct Functions(Option<FunctionSet>);

impl Drop for Functions {
    fn drop(&mut self) {
        FUNCTIONS.set(self.0.take());
    }
}

/// With `EmitOptions::function_table`: every region's copy of the function
/// table, which the root's `install` fills (no table yet: a call runs
/// nothing and continues through the window table).
const FUNCTION_TABLE_HELPER: &str = "#[allow(dead_code)]\nstatic FUNCTIONS: std::sync::OnceLock<&'static [echora_guest::WindowFn]> = std::sync::OnceLock::new();\n\
/// The lifted functions by index, from the root's `install`.\npub fn install_functions(table: &'static [echora_guest::WindowFn]) { let _ = FUNCTIONS.set(table); }\n\
#[allow(dead_code)]\n#[inline(always)]\nfn function_at(index: usize) -> echora_guest::WindowFn { match FUNCTIONS.get() { Some(table) => table[index], None => not_installed } }\n\
#[allow(dead_code)]\nfn not_installed(_m: &mut Machine) -> Result<(), Trap> { Ok(()) }\n";

/// BL sites by what function emission can do with them
/// (`EmitOptions::functions`, `function_table`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct CallReport {
    pub sites: usize,
    /// Whose target lies in the caller's region.
    pub same_region: usize,
    /// Whose target is a lifted function's entry (`functions`): reached
    /// with the function table from any region.
    pub function_entries: usize,
    /// Of those, in the caller's region (reached directly).
    pub same_region_functions: usize,
    /// Lifted functions.
    pub functions: usize,
    /// Of those, leaves with an effect summary (`leaf_summaries`).
    pub leaves: usize,
    /// BL sites whose target is such a leaf.
    pub leaf_sites: usize,
    /// Functions that call others with a transitive summary
    /// (`transitive_summaries`, through the function table).
    pub summarized_callers: usize,
    /// BL sites whose target is such a function.
    pub summarized_caller_sites: usize,
    /// BL targets starting a block that are no lifted function (their
    /// body over `FUNCTION_BLOCK_LIMIT` blocks).
    pub over_limit: usize,
    /// Lifted functions holding a recovered jump table with its cases.
    pub with_jump_tables: usize,
    /// Instructions in lifted functions' bodies (each a copy of window
    /// code: what `functions` adds to compile).
    pub function_instructions: usize,
}

/// [`CallReport`] of a translation with `region_bits`-bit regions.
pub fn call_report(translation: &Translation, region_bits: u32) -> CallReport {
    let lifted = functions(translation, region_bits);
    let leaves = leaf_summaries(translation, &lifted);
    let transitive = transitive_summaries(translation, &lifted, region_bits, true);
    let callers: BTreeSet<u64> = transitive
        .keys()
        .filter(|entry| !leaves.contains_key(entry))
        .copied()
        .collect();
    let sizes: BTreeMap<u64, usize> = translation
        .blocks
        .iter()
        .map(|block| (block.start, block.instructions.len()))
        .collect();
    let targets: BTreeSet<u64> = translation
        .instructions
        .values()
        .filter_map(|record| match record.instruction {
            Instruction::Branch { target, link: true } if sizes.contains_key(&target) => {
                Some(target)
            }
            _ => None,
        })
        .collect();
    let mut report = CallReport {
        functions: lifted.len(),
        leaves: leaves.len(),
        summarized_callers: callers.len(),
        over_limit: targets.iter().filter(|t| !lifted.contains_key(t)).count(),
        with_jump_tables: lifted
            .values()
            .filter(|starts| {
                starts.iter().any(|start| {
                    translation
                        .jump_table_cases
                        .keys()
                        .any(|br| (*start..*start + 4 * sizes[start] as u64).contains(br))
                })
            })
            .count(),
        function_instructions: lifted
            .values()
            .flat_map(|starts| starts.iter().map(|start| sizes[start]))
            .sum(),
        ..CallReport::default()
    };
    for record in translation.instructions.values() {
        if let Instruction::Branch { target, link: true } = record.instruction {
            let same = target >> region_bits == record.pc >> region_bits;
            report.sites += 1;
            report.same_region += usize::from(same);
            report.leaf_sites += usize::from(leaves.contains_key(&target));
            report.summarized_caller_sites += usize::from(callers.contains(&target));
            if lifted.contains_key(&target) {
                report.function_entries += 1;
                report.same_region_functions += usize::from(same);
            }
        }
    }
    report
}

/// Whether a lifted function's body (`starts`) leaves only by its own
/// return (RET, RETAA, RETAB) or a trap after a call returns: every
/// branch, fallthrough and call return point stays in the body, and no
/// block ends in an SVC, BR or another end. A function that can end by
/// running on outside its body (after an SVC, through a resume point, by a
/// branch out) gets no summary, so the code it reaches never relies on a
/// caller's held local.
fn exits_only_by_return(
    starts: &[u64],
    by_start: &BTreeMap<u64, &BasicBlock>,
    jump_tables: &BTreeMap<u64, Vec<u64>>,
) -> bool {
    use Instruction::*;
    let body: BTreeSet<u64> = starts.iter().copied().collect();
    starts.iter().all(|start| {
        let block = by_start[start];
        let last = block
            .instructions
            .last()
            .expect("blocks have an instruction");
        let next = last.pc.wrapping_add(4);
        match &last.instruction {
            BranchReg {
                rn: 30,
                link: false,
            }
            | PAuthDisabledReturn { .. } => true,
            // A recovered jump table with every case in the body.
            BranchReg { link: false, .. } if let Some(cases) = jump_tables.get(&last.pc) => {
                cases.iter().all(|case| body.contains(case))
            }
            Branch {
                target,
                link: false,
            } => body.contains(target),
            Branch { link: true, .. } | BranchReg { link: true, .. } => body.contains(&next),
            BranchCond { target, .. }
            | CompareBranch { target, .. }
            | TestBranch { target, .. } => body.contains(target) && body.contains(&next),
            instruction if instruction.ends_block() => false,
            _ => body.contains(&next),
        }
    })
}

/// The effect summaries of the lifted leaf functions (no BL or BLR in
/// them, so nothing else runs while they do): by entry, the general
/// registers, SP and NZCV they may read or write (`Dirty` bits), and those
/// they may write, from `crate::defuse` over all their instructions.
pub fn leaf_summaries(
    translation: &Translation,
    lifted: &BTreeMap<u64, Vec<u64>>,
) -> BTreeMap<u64, (Dirty, Dirty)> {
    let mut summaries = BTreeMap::new();
    let by_start: BTreeMap<u64, &BasicBlock> = translation
        .blocks
        .iter()
        .map(|block| (block.start, block))
        .collect();
    let bits = |regs: crate::defuse::Regs| -> Dirty {
        Dirty::from(regs.gpr & 0x7fff_ffff)
            | if regs.sp { DIRTY_SP } else { 0 }
            | if regs.nzcv { DIRTY_NZCV } else { 0 }
    };
    'functions: for (&entry, starts) in lifted {
        if !exits_only_by_return(starts, &by_start, &translation.jump_table_cases) {
            continue;
        }
        let (mut touched, mut writes): (Dirty, Dirty) = (0, 0);
        for start in starts {
            for record in &by_start[start].instructions {
                if matches!(
                    record.instruction,
                    Instruction::Branch { link: true, .. }
                        | Instruction::BranchReg { link: true, .. }
                ) {
                    continue 'functions;
                }
                let effects = crate::defuse::effects(&record.instruction);
                touched |= bits(effects.reads) | bits(effects.writes);
                writes |= bits(effects.writes);
            }
        }
        summaries.insert(entry, (touched, writes));
    }
    summaries
}

/// With `EmitOptions::transitive_summaries`: effect summaries for lifted
/// functions that call others. A function has one when every call in it
/// is of a function that has one and that this call reaches as a function
/// (`function_call`: its region, or any through the table), it is not a
/// PLT stub, the function is on no cycle of calls (so direct calls nest a
/// bounded depth), and it has no BLR: then its summary is its own effects
/// and its callees', to a fixpoint. No other code runs while it does: an
/// early return of a callee inside it returns from it too (a summarized
/// call in a lifted function propagates it), up to the caller that holds
/// nothing or continues through the window table.
/// A function's own effects and calls (`transitive_summaries`), None where
/// a call is not of a lifted function reached as one.
type OwnEffects = Option<(Dirty, Dirty, Vec<u64>)>;

pub fn transitive_summaries(
    translation: &Translation,
    lifted: &BTreeMap<u64, Vec<u64>>,
    region_bits: u32,
    table: bool,
) -> BTreeMap<u64, (Dirty, Dirty)> {
    use Instruction::*;
    let by_start: BTreeMap<u64, &BasicBlock> = translation
        .blocks
        .iter()
        .map(|block| (block.start, block))
        .collect();
    let stubs = plt_stubs(translation);
    let bits = |regs: crate::defuse::Regs| -> Dirty {
        Dirty::from(regs.gpr & 0x7fff_ffff)
            | if regs.sp { DIRTY_SP } else { 0 }
            | if regs.nzcv { DIRTY_NZCV } else { 0 }
    };
    // Own effects and calls; None where a call is not of a lifted function
    // reached as one.
    let mut own: BTreeMap<u64, OwnEffects> = BTreeMap::new();
    for (&entry, starts) in lifted {
        let (mut touched, mut writes, mut calls) = (0, 0, Vec::new());
        let mut valid = exits_only_by_return(starts, &by_start, &translation.jump_table_cases);
        for start in starts {
            for record in &by_start[start].instructions {
                match record.instruction {
                    Branch { target, link: true } => {
                        let reached = lifted.contains_key(&target)
                            && !stubs.contains_key(&target)
                            && (table || target >> region_bits == record.pc >> region_bits);
                        if reached {
                            calls.push(target);
                        } else {
                            valid = false;
                        }
                    }
                    BranchReg { link: true, .. } => valid = false,
                    _ => {}
                }
                let effects = crate::defuse::effects(&record.instruction);
                touched |= bits(effects.reads) | bits(effects.writes);
                writes |= bits(effects.writes);
            }
        }
        own.insert(entry, valid.then_some((touched, writes, calls)));
    }
    // Functions on a cycle of calls have none.
    let mut on_cycle = BTreeSet::new();
    let mut state: BTreeMap<u64, u8> = BTreeMap::new();
    fn visit(
        entry: u64,
        own: &BTreeMap<u64, OwnEffects>,
        state: &mut BTreeMap<u64, u8>,
        stack: &mut Vec<u64>,
        on_cycle: &mut BTreeSet<u64>,
    ) {
        state.insert(entry, 1);
        stack.push(entry);
        if let Some(Some((_, _, calls))) = own.get(&entry) {
            for &callee in calls {
                match state.get(&callee).copied().unwrap_or(0) {
                    0 => visit(callee, own, state, stack, on_cycle),
                    1 => {
                        let from = stack
                            .iter()
                            .position(|&e| e == callee)
                            .expect("on the stack");
                        on_cycle.extend(stack[from..].iter().copied());
                    }
                    _ => {}
                }
            }
        }
        stack.pop();
        state.insert(entry, 2);
    }
    for &entry in own.keys() {
        if !state.contains_key(&entry) {
            visit(entry, &own, &mut state, &mut Vec::new(), &mut on_cycle);
        }
    }
    let mut summaries: BTreeMap<u64, Option<(Dirty, Dirty)>> = own
        .iter()
        .map(|(&entry, effects)| {
            let summary = effects
                .as_ref()
                .filter(|_| !on_cycle.contains(&entry))
                .map(|(touched, writes, _)| (*touched, *writes));
            (entry, summary)
        })
        .collect();
    loop {
        let mut changed = false;
        for (&entry, effects) in &own {
            let Some((_, _, calls)) = effects else {
                continue;
            };
            let Some(mut summary) = summaries[&entry] else {
                continue;
            };
            let mut valid = true;
            for callee in calls {
                match summaries.get(callee).copied().flatten() {
                    Some((touched, writes)) => {
                        summary.0 |= touched;
                        summary.1 |= writes;
                    }
                    None => valid = false,
                }
            }
            let next = valid.then_some(summary);
            if next != summaries[&entry] {
                summaries.insert(entry, next);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // Summarized calls take no `Core::call` depth: chains nest at most
    // `WINDOW_CALL_DEPTH_LIMIT` deep (the call graph of summarized
    // functions is acyclic; a caller is deeper than its callees, so it
    // goes with them).
    let mut depths: BTreeMap<u64, u32> = BTreeMap::new();
    fn depth(entry: u64, own: &BTreeMap<u64, OwnEffects>, depths: &mut BTreeMap<u64, u32>) -> u32 {
        if let Some(&known) = depths.get(&entry) {
            return known;
        }
        let calls = match own.get(&entry) {
            Some(Some((_, _, calls))) => calls.clone(),
            _ => Vec::new(),
        };
        let deepest = calls
            .into_iter()
            .map(|callee| depth(callee, own, depths))
            .max()
            .unwrap_or(0);
        depths.insert(entry, deepest + 1);
        deepest + 1
    }
    summaries
        .into_iter()
        .filter_map(|(entry, summary)| Some((entry, summary?)))
        .filter(|(entry, _)| depth(*entry, &own, &mut depths) <= WINDOW_CALL_DEPTH_LIMIT)
        .collect()
}

/// Nesting limit of summarized window calls (`window_call_summaries`):
/// they take no `Core::call` depth, so a chain of them is bounded here.
pub const WINDOW_CALL_DEPTH_LIMIT: u32 = 16;

/// With `EmitOptions::window_calls`: effect summaries of BL targets run
/// as calls of their windows. `active` says, by guest address, whether
/// that code's region emits window calls (its RETs leave the window).
/// A target T has one when the blocks its window runs from T (reached
/// within the window through branches, both sides of conditional ones,
/// fallthroughs and call return points; a RET leaves the window; any other
/// indirect branch, or a branch to a PLT stub run in place, may reach any
/// block of the window) end in no BLR, SVC, undefined or unsupported
/// instruction, hold no traced block, and call (BL) only targets with a
/// summary themselves, on no cycle and at most `WINDOW_CALL_DEPTH_LIMIT`
/// calls deep. T is no PLT stub and has its own dispatch arm. The
/// summary is the general registers, SP and NZCV those blocks and their
/// callees may read or write, and those they may write (`crate::defuse`).
/// No other code runs while the window does: anything leaving it returns
/// from it, and a summarized call inside it whose callee left early
/// returns from it too.
pub fn window_call_summaries(
    translation: &Translation,
    active: &dyn Fn(u64) -> Option<bool>,
) -> BTreeMap<u64, (Dirty, Dirty)> {
    let windows = window_blocks(translation, SPLIT_WINDOW_BITS, &|_| false);
    window_call_summaries_in(translation, active, &windows)
}

/// [`window_call_summaries`] where each window runs the blocks `windows`
/// gives it (`window_blocks`, with long windows: also blocks of other
/// windows, which then count as inside it).
pub fn window_call_summaries_in(
    translation: &Translation,
    active: &dyn Fn(u64) -> Option<bool>,
    window_blocks: &BTreeMap<u64, Vec<u64>>,
) -> BTreeMap<u64, (Dirty, Dirty)> {
    use Instruction::*;
    let by_start: BTreeMap<u64, &BasicBlock> = translation
        .blocks
        .iter()
        .map(|block| (block.start, block))
        .collect();
    let members: BTreeMap<u64, BTreeSet<u64>> = window_blocks
        .iter()
        .map(|(window, starts)| (*window, starts.iter().copied().collect()))
        .collect();
    let inlined = inlined_blocks(translation);
    let stubs = plt_stubs(translation);
    let traced = traced_pcs();
    let bits = |regs: crate::defuse::Regs| -> Dirty {
        Dirty::from(regs.gpr & 0x7fff_ffff)
            | if regs.sp { DIRTY_SP } else { 0 }
            | if regs.nzcv { DIRTY_NZCV } else { 0 }
    };
    let targets: BTreeSet<u64> = translation
        .instructions
        .values()
        .filter_map(|record| match record.instruction {
            Branch { target, link: true }
                if by_start.contains_key(&target)
                    && active(target).is_some()
                    && active(record.pc).is_some()
                    && !stubs.contains_key(&target)
                    && !inlined.contains(&target) =>
            {
                Some(target)
            }
            _ => None,
        })
        .collect();
    let mut own: BTreeMap<u64, OwnEffects> = BTreeMap::new();
    for &entry in &targets {
        let window = entry >> SPLIT_WINDOW_BITS;
        let in_window = |pc: u64| members[&window].contains(&pc);
        let (mut touched, mut writes, mut calls): (Dirty, Dirty, Vec<u64>) = (0, 0, Vec::new());
        let mut seen = BTreeSet::from([entry]);
        let mut pending = vec![entry];
        let mut valid = true;
        let (mut whole_window, mut expanded) = (false, false);
        // Whether the window can be left other than by a return, and
        // whether T's region allows that.
        let mut leaves_early = false;
        let early_allowed = active(entry) == Some(true);
        let add = |record: &TranslatedInstruction, touched: &mut Dirty, writes: &mut Dirty| {
            let effects = crate::defuse::effects(&record.instruction);
            *touched |= bits(effects.reads) | bits(effects.writes);
            *writes |= bits(effects.writes);
        };
        'blocks: while let Some(start) = pending.pop() {
            let block = by_start[&start];
            if traced.contains(&start) {
                valid = false;
                break;
            }
            for record in &block.instructions {
                match record.instruction {
                    Branch { target, link: true } => {
                        if targets.contains(&target) {
                            calls.push(target);
                        } else {
                            valid = false;
                            break 'blocks;
                        }
                    }
                    BranchReg { link: true, .. } | Svc { .. } | Undefined | Unsupported => {
                        valid = false;
                        break 'blocks;
                    }
                    _ => {}
                }
                add(record, &mut touched, &mut writes);
            }
            let last = block
                .instructions
                .last()
                .expect("blocks have an instruction");
            let next = last.pc.wrapping_add(4);
            let successors = match &last.instruction {
                Branch {
                    target,
                    link: false,
                } => {
                    if let Some(stub) = stubs.get(target) {
                        // Run in place: its ADRP, LDR and ADD, then a
                        // branch to the loaded X17.
                        for record in &stub.body {
                            add(record, &mut touched, &mut writes);
                        }
                        whole_window = true;
                    }
                    vec![*target]
                }
                Branch { link: true, .. } => vec![next],
                BranchCond { target, .. }
                | CompareBranch { target, .. }
                | TestBranch { target, .. } => vec![*target, next],
                BranchReg {
                    rn: 30,
                    link: false,
                }
                | PAuthDisabledReturn { .. } => Vec::new(),
                BranchReg { link: false, .. } => {
                    whole_window = true;
                    leaves_early = true;
                    Vec::new()
                }
                instruction if instruction.ends_block() => Vec::new(),
                _ => vec![next],
            };
            if whole_window {
                // A computed target may lie outside the window.
                leaves_early = true;
            }
            for successor in successors {
                if !in_window(successor) {
                    leaves_early = true;
                } else if seen.insert(successor) {
                    pending.push(successor);
                }
            }
            if leaves_early && !early_allowed {
                valid = false;
                break;
            }
            if whole_window && !expanded {
                expanded = true;
                for &start in &window_blocks[&window] {
                    if seen.insert(start) {
                        pending.push(start);
                    }
                }
            }
        }
        own.insert(entry, valid.then_some((touched, writes, calls)));
    }
    // Resolved level by level: a target whose callees all have summaries
    // gets their union and one more level of depth; one calling a target
    // without (or past the depth limit) has none. Targets on a cycle never
    // resolve.
    let mut resolved: BTreeMap<u64, Option<(Dirty, Dirty, u32)>> = BTreeMap::new();
    loop {
        let mut changed = false;
        for (&entry, effects) in &own {
            if resolved.contains_key(&entry) {
                continue;
            }
            let Some((touched, writes, calls)) = effects else {
                resolved.insert(entry, None);
                changed = true;
                continue;
            };
            let mut summary = Some((*touched, *writes, 1));
            for callee in calls {
                match resolved.get(callee).copied() {
                    None => {
                        summary = None;
                        break;
                    }
                    Some(None) => {
                        resolved.insert(entry, None);
                        changed = true;
                        summary = None;
                        break;
                    }
                    Some(Some((touched, writes, depth))) => {
                        if let Some(summary) = summary.as_mut() {
                            summary.0 |= touched;
                            summary.1 |= writes;
                            summary.2 = summary.2.max(depth + 1);
                        }
                    }
                }
            }
            if let Some(summary) = summary {
                resolved.insert(
                    entry,
                    (summary.2 <= WINDOW_CALL_DEPTH_LIMIT).then_some(summary),
                );
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    resolved
        .into_iter()
        .filter_map(|(entry, summary)| {
            summary.map(|(touched, writes, _)| (entry, (touched, writes)))
        })
        .collect()
}

/// [`window_call_summaries_in`] with `windows`, for the targets that also
/// have a summary with plain 1 KiB windows: long windows give each target
/// the summary of what its longer window runs (which is what a call of it
/// runs), but add no targets, so the windows window calls enter (each a
/// function of its own) stay those of plain window calls.
pub fn window_call_targets(
    translation: &Translation,
    active: &dyn Fn(u64) -> Option<bool>,
    windows: &BTreeMap<u64, Vec<u64>>,
) -> BTreeMap<u64, (Dirty, Dirty)> {
    let mut summaries = window_call_summaries_in(translation, active, windows);
    if windows.iter().any(|(window, starts)| {
        starts
            .iter()
            .any(|start| start >> SPLIT_WINDOW_BITS != *window)
    }) {
        let plain = window_call_summaries(translation, active);
        summaries.retain(|target, _| plain.contains_key(target));
    }
    summaries
}

/// BL sites by what window calls (`EmitOptions::window_calls`) do with
/// them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct WindowCallReport {
    pub sites: usize,
    /// BL targets with a window-call summary.
    pub targets: usize,
    /// Of those, targets whose window can be left other than by a return
    /// (summarized only with `EmitOptions::window_call_early_exits`).
    pub early_exit_targets: usize,
    /// Targets that would have a summary with early exits allowed but
    /// have none without (counted whatever the setting).
    pub early_exit_only_targets: usize,
    /// BL sites calling a summarized target, and of those in its region.
    pub summarized_sites: usize,
    pub same_region_sites: usize,
    /// Windows entered by summarized calls.
    pub windows: usize,
}

/// [`WindowCallReport`] where `active` says, by guest address, whether
/// that code's region makes window calls and allows early exits (see
/// `window_call_summaries`).
pub fn window_call_report(
    translation: &Translation,
    region_bits: u32,
    active: &dyn Fn(u64) -> Option<bool>,
    windows: &BTreeMap<u64, Vec<u64>>,
) -> WindowCallReport {
    let summaries = window_call_targets(translation, active, windows);
    let strict = window_call_targets(translation, &|pc| active(pc).map(|_| false), windows);
    let early = window_call_targets(translation, &|pc| active(pc).map(|_| true), windows);
    let mut report = WindowCallReport {
        targets: summaries.len(),
        early_exit_targets: summaries.keys().filter(|t| !strict.contains_key(t)).count(),
        early_exit_only_targets: early.keys().filter(|t| !strict.contains_key(t)).count(),
        windows: summaries
            .keys()
            .map(|target| target >> SPLIT_WINDOW_BITS)
            .collect::<BTreeSet<_>>()
            .len(),
        ..WindowCallReport::default()
    };
    for record in translation.instructions.values() {
        if let Instruction::Branch { target, link: true } = record.instruction {
            report.sites += 1;
            if summaries.contains_key(&target) {
                report.summarized_sites += 1;
                report.same_region_sites +=
                    usize::from(target >> region_bits == record.pc >> region_bits);
            }
        }
    }
    report
}

/// With `EmitOptions::window_calls`: the window-call summaries, the
/// windows they enter by index in the window-call table, and the region
/// bits.
struct WindowCallSet {
    summaries: SummaryMap,
    windows: Arc<BTreeMap<u64, usize>>,
    region_bits: u32,
}

thread_local! {
    /// The window calls of the region being emitted (None without them).
    static WINDOW_CALLS: std::cell::RefCell<Option<WindowCallSet>> =
        const { std::cell::RefCell::new(None) };
    /// With `EmitOptions::window_calls`: a RET leaves its split window.
    static RET_LEAVES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::known_returns` of the region being emitted.
    static KNOWN_RETURNS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::cold_fp_exact` of the region being emitted.
    static COLD_FP_EXACT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::hoist_fp_mode` of the region being emitted.
    static HOIST_FP_MODE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::mxcsr_groups` of the region being emitted, on an
    /// x86-64 host.
    static MXCSR_GROUPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::special_lanes` of the region being emitted.
    static SPECIAL_LANES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::shared_float_tests` of the region being emitted.
    static SHARED_FLOAT_TESTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::threaded_successors` of the region being emitted.
    static THREADED_SUCCESSORS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::arm_charges` of the region being emitted (split
    /// ticks, without deferred charges, a local step count or the cached
    /// stop word).
    static ARM_CHARGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::cached_stop` of the region being emitted (split
    /// windows with split ticks, not structured, without deferred charges
    /// or a local step count).
    static CACHED_STOP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Restores [`WINDOW_CALLS`] when it goes.
struct WindowCalls(Option<WindowCallSet>);

impl Drop for WindowCalls {
    fn drop(&mut self) {
        WINDOW_CALLS.set(self.0.take());
    }
}

/// A summarized window call for a BL at `from` to `target`: the callee
/// (`enter_window_<w>` in `from`'s region, through the table otherwise)
/// and the summary.
fn window_call(from: u64, target: u64) -> Option<(String, Dirty, Dirty)> {
    WINDOW_CALLS.with_borrow(|calls| {
        let set = calls.as_ref()?;
        let &(touched, writes) = set.summaries.get(&target)?;
        let window = target >> SPLIT_WINDOW_BITS;
        let callee = if target >> set.region_bits == from >> set.region_bits {
            format!("enter_window_{window:x}")
        } else {
            format!("window_call_at({})", set.windows[&window])
        };
        Some((callee, touched, writes))
    })
}

/// With `EmitOptions::window_calls_audit`: a summarized call of `callee`
/// returning to `next`, the `Core` holding every local: the registers,
/// SP and NZCV outside `touched` get a marker, and when the callee comes
/// back (also with a trap) any of them outside `writes` that changed is a
/// `Trap::InvalidState` naming the call site; then the caller's values go
/// back. Leaves the callee's result in `called`.
fn audited_call(next: u64, callee: &str, touched: Dirty, writes: Dirty) -> String {
    let site = next.wrapping_sub(4);
    format!(
        "let saved = (m.cpu.regs, m.cpu.sp, m.cpu.nzcv); \
         for n in 0..31 {{ if {touched:#x}u64 >> n & 1 == 0 {{ m.cpu.regs[n] = 0xa5a5_5a5a_0000_0000 | n as u64; }} }} \
         if {touched:#x}u64 & {DIRTY_SP:#x} == 0 {{ m.cpu.sp = 0xa5a5_5a5a_ffff_fff0; }} \
         if {touched:#x}u64 & {DIRTY_NZCV:#x} == 0 {{ m.cpu.nzcv = !saved.2 & 0xf; }} \
         let expected = (m.cpu.regs, m.cpu.sp, m.cpu.nzcv); \
         let called = {callee}(m); \
         let mut changed = None; \
         for n in 0..31 {{ if {writes:#x}u64 >> n & 1 == 0 && m.cpu.regs[n] != expected.0[n] {{ changed = Some(format!(\"x{{n}}\")); }} }} \
         if {writes:#x}u64 & {DIRTY_SP:#x} == 0 && m.cpu.sp != expected.1 {{ changed = Some(\"sp\".to_owned()); }} \
         if {writes:#x}u64 & {DIRTY_NZCV:#x} == 0 && m.cpu.nzcv != expected.2 {{ changed = Some(\"nzcv\".to_owned()); }} \
         if let Some(register) = changed {{ return Err(Trap::InvalidState {{ message: format!(\"summary audit: the call at {site:#x} ({callee}) changed {{register}}, outside its summary {touched:#x}/{writes:#x}\") }}); }} \
         for n in 0..31 {{ if {touched:#x}u64 >> n & 1 == 0 {{ m.cpu.regs[n] = saved.0[n]; }} }} \
         if {touched:#x}u64 & {DIRTY_SP:#x} == 0 {{ m.cpu.sp = saved.1; }} \
         if {touched:#x}u64 & {DIRTY_NZCV:#x} == 0 {{ m.cpu.nzcv = saved.2; }} "
    )
}

thread_local! {
    /// `EmitOptions::window_calls_audit` of the region being emitted.
    static WINDOW_CALLS_AUDIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// With `EmitOptions::window_calls`: every region's copy of the window-call
/// table (the entered windows' `enter_window_<w>`), which the root's
/// `install` fills (no table yet: a call runs nothing, and the caller
/// continues as after any early return).
const WINDOW_CALL_HELPER: &str = "#[allow(dead_code)]\nstatic WINDOW_CALLS: std::sync::OnceLock<&'static [echora_guest::WindowFn]> = std::sync::OnceLock::new();\n\
/// The windows summarized calls enter, by index, from the root's `install`.\npub fn install_window_calls(table: &'static [echora_guest::WindowFn]) { let _ = WINDOW_CALLS.set(table); }\n\
#[allow(dead_code)]\n#[inline(always)]\nfn window_call_at(index: usize) -> echora_guest::WindowFn { match WINDOW_CALLS.get() { Some(table) => table[index], None => window_calls_not_installed } }\n\
#[allow(dead_code)]\nfn window_calls_not_installed(_m: &mut Machine) -> Result<(), Trap> { Ok(()) }\n\
/// Whether the root's `install` filled the window-call table.\npub fn window_calls_installed() -> bool { WINDOW_CALLS.get().is_some_and(|table| !table.is_empty()) }\n";

thread_local! {
    /// With `EmitOptions::call_summaries`: the leaf summaries
    /// (`leaf_summaries`) of the emission running on this thread.
    static SUMMARIES: std::cell::RefCell<Option<SummaryMap>> =
        const { std::cell::RefCell::new(None) };
}

/// Restores [`TRANSITIVE`] when it goes.
struct TransitiveSummaries(bool);

impl Drop for TransitiveSummaries {
    fn drop(&mut self) {
        TRANSITIVE.set(self.0);
    }
}

/// Effect summaries by function entry, shared between regions.
type SummaryMap = Arc<BTreeMap<u64, (Dirty, Dirty)>>;

/// Restores [`SUMMARIES`] when it goes.
struct Summaries(Option<SummaryMap>);

impl Drop for Summaries {
    fn drop(&mut self) {
        SUMMARIES.set(self.0.take());
    }
}

/// A lifted function's host function (`functions`): as a window's, over
/// the function's blocks instead of a window's, starting at its entry
/// (the PC a call sets), and returning when the next PC is none of its
/// blocks; the caller's `Core::call_window` then continues from there.
fn emit_function(
    output: &mut String,
    entry: u64,
    blocks: &[BasicBlock],
    inlined: &BTreeSet<u64>,
    spin_heads: &BTreeSet<u64>,
) {
    let mut cases = String::new();
    let outer = IN_FUNCTION.replace(true);
    emit_split_cases(
        &mut cases,
        blocks,
        inlined,
        spin_heads,
        &BTreeMap::new(),
        &BTreeMap::new(),
    );
    IN_FUNCTION.set(outer);
    cases.push_str("            _ => return Ok(()),\n");
    let locals = RegisterLocals::of(&cases);
    let deferred = DEFERRED_CHARGES.get();
    writeln!(
        output,
        "\n#[inline(never)]\n#[allow(unused_parens, unused_mut, unused_assignments, unused_variables, unreachable_patterns, unused_labels)]\npub fn run_function_{entry:x}(m: &mut Machine) -> Result<(), Trap> {{"
    )
    .unwrap();
    // The rewrite first: its shared methods go next to `R` (an `impl R`
    // inside `body` would be a non-local definition).
    let (body, methods) = locals.finalize(&locals.rewrite(&cases));
    output.push_str(&locals.load());
    output.push_str(&methods);
    let pending = if deferred {
        ", pending: &mut u64"
    } else if STEPS_LOCAL.get() {
        ", st: &mut u64"
    } else {
        ""
    };
    writeln!(
        output,
        "    #[inline(always)]\n    fn body(m: &mut Machine, r: &mut R{pending}) -> Result<(), Trap> {{\n    let mut next_pc: u64 = {entry:#x};"
    )
    .unwrap();
    if WINDOW_MEMORY.get() {
        output.push_str("    let wmem = m.memory.window_memory();\n");
        output.push_str("    loop {\n        match next_pc {\n");
        output.push_str(
            &body
                .replace("m.memory.load_u", "wmem.load_u")
                .replace("m.memory.store_u", "wmem.store_u"),
        );
    } else {
        output.push_str("    loop {\n        match next_pc {\n");
        output.push_str(&body);
    }
    if STEPS_LOCAL.get() && !deferred {
        output.push_str(
            "}\nm.cpu.pc = next_pc;\nm.finish_block()?;\n}\n}\nlet mut st = m.steps;\nlet result = body(m, &mut r, &mut st);\nm.steps = st;\n",
        );
    } else if deferred {
        output.push_str(
            "}\nm.cpu.pc = next_pc;\nm.finish_block()?;\n}\n}\nlet mut pending = 0u64;\nlet result = body(m, &mut r, &mut pending);\nm.steps += pending;\n",
        );
    } else {
        output.push_str(
            "}\nm.cpu.pc = next_pc;\nm.finish_block()?;\n}\n}\nlet result = body(m, &mut r);\n",
        );
    }
    output.push_str(&locals.store());
    output.push_str("    result\n}\n");
}

/// The blocks structured emission lets execution resume at, so the only
/// blocks that keep a boundary before them: where the host resumes after
/// a call, an SVC or another instruction that continues through the
/// dispatcher; translation entries, call, indirect and ADR targets; blocks
/// with or after an exclusive access (another thread can take the
/// reservation at their boundaries); and the target of every backward
/// branch. Every cycle in the address space contains a backward branch,
/// so every loop still ends an iteration in a boundary.
fn resume_blocks(translation: &Translation) -> BTreeSet<u64> {
    use Instruction::*;
    let starts: BTreeSet<u64> = translation.blocks.iter().map(|block| block.start).collect();
    let mut resume: BTreeSet<u64> = translation.entries.iter().copied().collect();
    resume.extend(translation.indirect_targets.iter().copied());
    for record in translation.instructions.values() {
        match &record.instruction {
            Branch { target, link: true } => {
                resume.insert(*target);
            }
            Adr { address, .. } => {
                resume.insert(*address);
            }
            _ => {}
        }
    }
    for block in &translation.blocks {
        let last = block
            .instructions
            .last()
            .expect("blocks have an instruction");
        let next = last.pc.wrapping_add(4);
        let constant = match &last.instruction {
            Branch {
                target,
                link: false,
            } => vec![*target],
            BranchCond { target, .. }
            | CompareBranch { target, .. }
            | TestBranch { target, .. } => vec![*target, next],
            instruction if instruction.ends_block() => {
                resume.insert(next);
                Vec::new()
            }
            Branch { link: true, .. } => {
                resume.insert(next);
                Vec::new()
            }
            _ => vec![next],
        };
        let exclusive = block.instructions.iter().any(|record| {
            matches!(
                record.instruction,
                LoadExclusive { .. } | StoreExclusive { .. }
            )
        });
        if exclusive {
            resume.insert(block.start);
        }
        for target in constant {
            if exclusive || target <= block.start {
                resume.insert(target);
            }
        }
    }
    resume.retain(|pc| starts.contains(pc));
    resume
}

/// Blocks a split window runs inside their predecessor's arm instead of
/// coming back through its dispatch loop: those with exactly one constant
/// predecessor, in the same window, that nothing else can enter. Entries
/// (function starts and other roots), call targets (a call runs the
/// target's window from the dispatcher), addresses taken with ADR,
/// jump-table targets and the block after anything that continues through
/// the dispatcher (a call, an indirect branch, an SVC: the host resumes
/// there) keep their own arm, as do blocks with or after an exclusive load
/// or store (their boundaries are where another thread can take the
/// reservation), and
/// so does every block a host boundary can resume at, since only arms set
/// `next_pc` before the loop's boundary check.
fn inlined_blocks(translation: &Translation) -> BTreeSet<u64> {
    use Instruction::*;
    let starts: BTreeSet<u64> = translation.blocks.iter().map(|block| block.start).collect();
    let mut entered: BTreeSet<u64> = translation.entries.iter().copied().collect();
    entered.extend(translation.indirect_targets.iter().copied());
    // Constant successor -> (its one predecessor so far, predecessor count).
    let mut predecessors: BTreeMap<u64, (u64, usize)> = BTreeMap::new();
    for record in translation.instructions.values() {
        match &record.instruction {
            Branch { target, link: true } => {
                entered.insert(*target);
            }
            Adr { address, .. } => {
                entered.insert(*address);
            }
            _ => {}
        }
    }
    for block in &translation.blocks {
        let last = block
            .instructions
            .last()
            .expect("blocks have an instruction");
        let next = last.pc.wrapping_add(4);
        let constant = match &last.instruction {
            Branch {
                target,
                link: false,
            } => vec![*target],
            BranchCond { target, .. }
            | CompareBranch { target, .. }
            | TestBranch { target, .. } => vec![*target, next],
            instruction if instruction.ends_block() => {
                entered.insert(next);
                Vec::new()
            }
            Branch { link: true, .. } => {
                entered.insert(next);
                Vec::new()
            }
            _ => vec![next],
        };
        for target in constant {
            let entry = predecessors.entry(target).or_insert((block.start, 0));
            entry.1 += 1;
        }
    }
    // Blocks holding an exclusive access keep every boundary around them.
    let exclusive: BTreeSet<u64> = translation
        .blocks
        .iter()
        .filter(|block| {
            block.instructions.iter().any(|record| {
                matches!(
                    record.instruction,
                    LoadExclusive { .. } | StoreExclusive { .. }
                )
            })
        })
        .map(|block| block.start)
        .collect();
    predecessors
        .into_iter()
        .filter(|&(target, (predecessor, count))| {
            count == 1
                && predecessor != target
                && predecessor >> SPLIT_WINDOW_BITS == target >> SPLIT_WINDOW_BITS
                && starts.contains(&target)
                && !entered.contains(&target)
                && !exclusive.contains(&target)
                && !exclusive.contains(&predecessor)
        })
        .map(|(target, _)| target)
        .collect()
}

/// A split window's match arms: one per block that keeps an arm, each with
/// its inlined successors written in place of `next_pc` assignments.
fn emit_split_cases(
    output: &mut String,
    blocks: &[BasicBlock],
    inlined: &BTreeSet<u64>,
    spin_heads: &BTreeSet<u64>,
    runs: &BTreeMap<u64, byte_runs::Run>,
    branched: &BTreeMap<u64, String>,
) {
    let mut bodies: BTreeMap<u64, String> = blocks
        .iter()
        .map(|block| {
            let mut body = String::new();
            emit_block_body(
                &mut body,
                block,
                false,
                spin_heads.contains(&block.start),
                !inlined.contains(&block.start),
            );
            (block.start, body)
        })
        .collect();
    let loop_heads: Arc<BTreeSet<u64>> = Arc::new(
        blocks
            .iter()
            .flat_map(|block| {
                crate::structure::block_successors(block)
                    .0
                    .into_iter()
                    .filter(move |target| *target <= block.start)
            })
            .collect(),
    );
    for block in blocks {
        if inlined.contains(&block.start) {
            continue;
        }
        writeln!(output, "            {:#x} => {{", block.start).unwrap();
        // A structured function's entry runs the function; where it comes
        // back at its entry (its first test of the stop word failed), the
        // block runs here with its per-block charge.
        let entered = REGALLOC_ENTRIES.with_borrow(|entries| entries.get(&block.start).copied());
        if let Some(function) = entered {
            // In its own crate (`regalloc_crates`) through the table.
            let callee = match function_call(function, function) {
                Some(Some(index)) => format!("run_entry_at(m, {index}"),
                // A resume function in a crate of its own: by PC, through
                // the installed entries.
                _ if REGALLOC_SPLIT.get() => "run_entry_pc(m".to_owned(),
                _ => format!("run_entry(m, run_function_{function:x}"),
            };
            // With a summary of the function (its own effects and its
            // callees', over all its instructions, so wherever it is
            // entered), only what it may touch is stored and only what it
            // may write reloaded.
            let summary = REGALLOC_SUMMARIZED_ENTRIES
                .get()
                .then(|| {
                    SUMMARIES.with_borrow(|summaries| summaries.as_ref()?.get(&function).copied())
                })
                .flatten();
            let summarized = match (summary, function_call(function, function)) {
                (Some((touched, writes)), Some(Some(index))) => {
                    Some((format!("function_at({index})"), touched, writes))
                }
                (Some((touched, writes)), Some(None)) => {
                    Some((format!("run_function_{function:x}"), touched, writes))
                }
                _ => None,
            };
            let call = match summarized {
                Some((callee, touched, writes)) => {
                    format!(
                        "{SUMMARIZED_ENTRY}{callee}, {touched:#x}, {writes:#x}) {{ return Err(trap); }}"
                    )
                }
                None => format!("if let Err(trap) = {callee}) {{ return Err(trap); }}"),
            };
            writeln!(
                output,
                "                {call}\n                if m.cpu.pc != {:#x} {{\n                next_pc = m.cpu.pc;\n                }} else {{",
                block.start
            )
            .unwrap();
        }
        // The fast arm covers the entire comparison run. Preserve the
        // ordinary arm for short budgets and the original entry points
        // for branches or boundary restarts in the middle of the run.
        let fast = branched.get(&block.start);
        if let Some(fast) = fast {
            output.push_str(fast);
        }
        let run = runs.get(&block.start);
        if let Some(run) = run {
            writeln!(output,"                if m.steps + {} <= m.stop.load(std::sync::atomic::Ordering::Relaxed) {{",run.longest).unwrap();
            let original = bodies
                .insert(block.start, run.body("m.steps"))
                .expect("every block in the window has a body");
            expand_block_copying(output, &bodies, inlined, block.start, &mut None);
            bodies.insert(block.start, original);
            output.push_str("                } else {\n");
        }
        // Spin-wait heads keep their dispatch (`crate::spin`).
        let mut copying =
            (THREADED_SUCCESSORS.get() && !spin_heads.contains(&block.start)).then(|| Copying {
                chain: Vec::new(),
                budget: THREADED_LINE_BUDGET,
                loop_heads: loop_heads.clone(),
            });
        if ARM_CHARGES.get() {
            let mut arm = String::new();
            expand_block_copying(&mut arm, &bodies, inlined, block.start, &mut copying);
            output.push_str(&arm_charges(&arm));
        } else {
            expand_block_copying(output, &bodies, inlined, block.start, &mut copying);
        }
        if run.is_some() || fast.is_some() {
            output.push_str("                }\n");
        }
        if entered.is_some() {
            output.push_str("                }\n");
        }
        output.push_str("            }\n");
    }
}

/// With `EmitOptions::arm_charges`: an arm whose untagged blocks after
/// its first charge (inlined and copied blocks: no dispatch, so its blocks
/// form a tree) tests once, at its first charge, that every charge in it
/// fits under the stop word (`arm_fast`: the steps plus the sum of all its
/// counts, at least its longest path); each untagged charge then only adds
/// its count, and takes the exact checks when the test failed. The steps
/// are as before at every block; where the test passed no block's own
/// check could have failed, so budgets and boundaries fall on the same
/// blocks. A preemption another thread requests is seen at the next arm.
fn arm_charges(arm: &str) -> String {
    // (pc, count, tagged, resumable) of a split-ticks charge line.
    let parse = |line: &str| -> Option<(u64, u64, bool, bool)> {
        let rest = line.trim_start().strip_prefix("if !m.charge_block_at(")?;
        let (head, slow) = rest.split_once(") { m.charge_block_slow(")?;
        let fields: Vec<&str> = head.split(", ").collect();
        let slow: Vec<&str> = slow.strip_suffix(")?; }")?.split(", ").collect();
        Some((
            u64::from_str_radix(fields.first()?.trim_start_matches("0x"), 16).ok()?,
            fields.get(1)?.parse().ok()?,
            *fields.get(2)? == "true",
            *slow.get(2)? == "true",
        ))
    };
    let charges: Vec<(u64, u64, bool, bool)> = arm.lines().filter_map(parse).collect();
    if charges
        .iter()
        .skip(1)
        .filter(|(_, _, tagged, _)| !tagged)
        .count()
        == 0
    {
        return arm.to_owned();
    }
    let total: u64 = charges.iter().map(|(_, count, _, _)| count).sum();
    let mut out = String::with_capacity(arm.len() + 256);
    let mut first = true;
    for line in arm.split_inclusive('\n') {
        let Some((pc, count, tagged, resumable)) = parse(line.trim_end()) else {
            out.push_str(line);
            continue;
        };
        let indent = &line[..line.len() - line.trim_start().len()];
        if first {
            first = false;
            out.push_str(&format!(
                "{indent}let arm_fast = m.steps + {total} <= m.stop.load(std::sync::atomic::Ordering::Relaxed);\n"
            ));
        }
        if tagged {
            out.push_str(line);
        } else {
            out.push_str(&format!(
                "{indent}if arm_fast {{ m.steps += {count}; }} else if !m.charge_block_at({pc:#x}, {count}, false) {{ m.charge_block_slow({pc:#x}, {count}, {resumable})?; }}\n"
            ));
        }
    }
    out
}

/// The match arms that run a structured window's entries through its tree.
/// Each arm runs blocks as the per-block arms do (the same bodies and the
/// same `m.cpu.pc` store and boundary check after each), but goes from one
/// to the next as the tree says: `loop`, `if` and labelled blocks, local
/// dispatch for irreducible regions. Whenever `next_pc` is not where the
/// tree goes next (a call that came back early, an indirect branch, a
/// leave), the arm ends and the window's loop dispatches `next_pc` afresh.
fn emit_structured_cases(
    output: &mut String,
    blocks: &[BasicBlock],
    analysis: &crate::structure::WindowAnalysis,
    tree: &crate::structure::Structured,
    spin_heads: &BTreeSet<u64>,
    inlined: &BTreeSet<u64>,
) {
    let window = blocks[0].start >> SPLIT_WINDOW_BITS;
    let mut emitter = TreeEmitter {
        inlined: inlined.clone(),
        bodies: blocks
            .iter()
            .map(|block| {
                let mut body = String::new();
                emit_block_body(
                    &mut body,
                    block,
                    false,
                    spin_heads.contains(&block.start),
                    !inlined.contains(&block.start),
                );
                (block.start, body)
            })
            .collect(),
        successors: blocks
            .iter()
            .map(|block| {
                let (targets, _) = crate::structure::block_successors(block);
                let inside = targets
                    .into_iter()
                    .filter(|target| target >> SPLIT_WINDOW_BITS == window)
                    .collect();
                (block.start, inside)
            })
            .collect(),
        taken: blocks
            .iter()
            .filter_map(|block| {
                let (targets, _) = crate::structure::block_successors(block);
                Some((block.start, *targets.first()?))
            })
            .collect(),
        labels: Vec::new(),
        next_label: 0,
        loop_heads: Vec::new(),
    };
    let entries: Vec<String> = analysis
        .control_entries()
        .map(|pc| format!("{pc:#x}"))
        .collect();
    if entries.is_empty() {
        return;
    }
    // `break 'tree` re-dispatches `next_pc` without a boundary; `break
    // 'latch` goes through the window loop's own PC store and boundary
    // check (as every flat block does) and then re-dispatches.
    writeln!(
        output,
        "            {} => {{\n                let through = 'latch: {{\n                'tree: {{",
        entries.join(" | ")
    )
    .unwrap();
    emitter.emit(output, tree);
    output.push_str(
        "                }\n                false\n                };\n                if !through {\n                continue;\n                }\n            }\n",
    );
}

/// Writes a structured tree as Rust (see [`emit_structured_cases`]).
struct TreeEmitter {
    /// Blocks no boundary comes before: every block but the tree's entries.
    inlined: BTreeSet<u64>,
    bodies: BTreeMap<u64, String>,
    /// Each block's successors inside the window.
    successors: BTreeMap<u64, Vec<u64>>,
    /// Each block's taken (first) successor.
    taken: BTreeMap<u64, u64>,
    /// Enclosing labels, innermost last: (is a loop, number).
    labels: Vec<(bool, usize)>,
    next_label: usize,
    /// Heads of the enclosing loops: edges to them stay in the tree, with
    /// their boundary in place.
    loop_heads: Vec<u64>,
}

/// The block a tree starts with, when it starts with one.
fn first_block(tree: &crate::structure::Structured) -> Option<u64> {
    use crate::structure::Structured::*;
    match tree {
        Code(start) => Some(*start),
        Seq(parts) => parts.first().and_then(first_block),
        Block(body) | Loop(body) => first_block(body),
        _ => None,
    }
}

impl TreeEmitter {
    /// A block's body, then where it goes. A successor no boundary comes
    /// before (not an entry) runs next in the tree; so does the head of an
    /// enclosing loop, after the boundary in place. Any other next PC (an
    /// entry, a PC outside the window, an indirect target) leaves through
    /// the window loop's shared boundary (`break 'latch`) and comes back
    /// through the tree's dispatch.
    fn block(&self, output: &mut String, start: u64, _guard: bool) {
        output.push_str(&self.bodies[&start]);
        let successors = &self.successors[&start];
        let heads: Vec<u64> = successors
            .iter()
            .copied()
            .filter(|pc| !self.inlined.contains(pc) && self.loop_heads.contains(pc))
            .collect();
        let stay: Vec<u64> = successors
            .iter()
            .copied()
            .filter(|pc| self.inlined.contains(pc) || heads.contains(pc))
            .collect();
        if stay.is_empty() {
            output.push_str("                break 'latch true;\n");
            return;
        }
        // A call's return or a branch out of the window can still go
        // elsewhere; the compiler folds the test where `next_pc` is known.
        let test: Vec<String> = stay
            .iter()
            .map(|pc| format!("next_pc != {pc:#x}"))
            .collect();
        writeln!(
            output,
            "                if {} {{ break 'latch true; }}",
            test.join(" && ")
        )
        .unwrap();
        // The next block's code expects its PC in `m.cpu.pc`.
        output.push_str("                m.cpu.pc = next_pc;\n");
        if !heads.is_empty() {
            if heads.len() == stay.len() {
                output.push_str("                m.finish_block()?;\n");
            } else {
                let test: Vec<String> = heads
                    .iter()
                    .map(|pc| format!("next_pc == {pc:#x}"))
                    .collect();
                writeln!(
                    output,
                    "                if {} {{ m.finish_block()?; }}",
                    test.join(" || ")
                )
                .unwrap();
            }
        }
    }

    /// One side of a block's conditional branch: its constant next PC,
    /// then the tree's code for that side, or the shared boundary when
    /// it leaves the tree (see `block`).
    fn side(&mut self, output: &mut String, next: u64, tree: &crate::structure::Structured) {
        writeln!(output, "                next_pc = {next:#x};").unwrap();
        if self.inlined.contains(&next) {
            output.push_str("                m.cpu.pc = next_pc;\n");
        } else if self.loop_heads.contains(&next) {
            output.push_str(
                "                m.cpu.pc = next_pc;\n                m.finish_block()?;\n",
            );
        } else {
            output.push_str("                break 'latch true;\n");
            return;
        }
        self.emit(output, tree);
    }

    fn label(&mut self, is_loop: bool) -> usize {
        let number = self.next_label;
        self.next_label += 1;
        self.labels.push((is_loop, number));
        number
    }

    fn emit(&mut self, output: &mut String, tree: &crate::structure::Structured) {
        use crate::structure::Structured::*;
        match tree {
            Code(start) => self.block(output, *start, true),
            Seq(parts) => {
                let mut index = 0;
                while index < parts.len() {
                    // A block ending in a conditional branch, then the `If`
                    // it decides: branch on the condition itself, so each
                    // side knows its next PC (a `next_pc` select tested
                    // again is what the compiler would otherwise see).
                    if let (
                        Code(start),
                        Some(If {
                            block,
                            taken,
                            fallthrough,
                        }),
                    ) = (&parts[index], parts.get(index + 1))
                        && block == start
                        && let Some((head, condition, to_taken, to_other)) =
                            split_conditional(&self.bodies[start])
                        && self.taken.get(start) == Some(&to_taken)
                    {
                        output.push_str(head);
                        writeln!(output, "                if {condition} {{").unwrap();
                        self.side(output, to_taken, taken);
                        output.push_str("                } else {\n");
                        self.side(output, to_other, fallthrough);
                        output.push_str("                }\n");
                        index += 2;
                        continue;
                    }
                    self.emit(output, &parts[index]);
                    index += 1;
                }
            }
            Block(body) => {
                let number = self.label(false);
                writeln!(output, "                'b{number}: {{").unwrap();
                self.emit(output, body);
                output.push_str("                }\n");
                self.labels.pop();
            }
            Loop(body) => {
                let number = self.label(true);
                let head = first_block(body);
                if let Some(head) = head {
                    self.loop_heads.push(head);
                }
                writeln!(output, "                'l{number}: loop {{").unwrap();
                self.emit(output, body);
                if head.is_some() {
                    self.loop_heads.pop();
                }
                writeln!(
                    output,
                    "                break 'l{number};\n                }}"
                )
                .unwrap();
                self.labels.pop();
            }
            If {
                block,
                taken,
                fallthrough,
            } => {
                writeln!(
                    output,
                    "                if next_pc == {:#x} {{",
                    self.taken[block]
                )
                .unwrap();
                self.emit(output, taken);
                output.push_str("                } else {\n");
                self.emit(output, fallthrough);
                output.push_str("                }\n");
            }
            Dispatch(cases) => {
                output.push_str("                match next_pc {\n");
                for (pc, body) in cases {
                    writeln!(output, "                {pc:#x} => {{").unwrap();
                    self.emit(output, body);
                    output.push_str("                }\n");
                }
                output.push_str("                _ => break 'tree,\n                }\n");
            }
            Region(blocks) => {
                // As the flat arms: the bodies in a match, then one PC
                // store and boundary for whichever ran (none before a
                // successor that is not an entry), so the compiler sees
                // the same loop as for flat emission.
                output.push_str("                loop {\n                match next_pc {\n");
                for &start in blocks {
                    writeln!(output, "                {start:#x} => {{").unwrap();
                    output.push_str(&self.bodies[&start]);
                    output.push_str("                }\n");
                }
                output.push_str("                _ => break,\n                }\n                m.cpu.pc = next_pc;\n");
                let skip: BTreeSet<u64> = blocks
                    .iter()
                    .flat_map(|start| self.successors[start].iter().copied())
                    .filter(|pc| self.inlined.contains(pc))
                    .collect();
                if skip.is_empty() {
                    output.push_str("                m.finish_block()?;\n");
                } else {
                    let test: Vec<String> = skip
                        .iter()
                        .map(|pc| format!("next_pc != {pc:#x}"))
                        .collect();
                    writeln!(
                        output,
                        "                if {} {{ m.finish_block()?; }}",
                        test.join(" && ")
                    )
                    .unwrap();
                }
                output.push_str("                }\n");
                // Leave the tree unless the region left by one of its
                // exits in the window.
                let exits: BTreeSet<u64> = blocks
                    .iter()
                    .flat_map(|start| self.successors[start].iter().copied())
                    .filter(|pc| !blocks.contains(pc))
                    .collect();
                if exits.is_empty() {
                    output.push_str("                break 'tree;\n");
                } else {
                    let test: Vec<String> = exits
                        .iter()
                        .map(|pc| format!("next_pc != {pc:#x}"))
                        .collect();
                    writeln!(
                        output,
                        "                if {} {{ break 'tree; }}",
                        test.join(" && ")
                    )
                    .unwrap();
                }
            }
            Switch { cases, default } => {
                output.push_str("                match next_pc {\n");
                for (pcs, body) in cases {
                    let pattern: Vec<String> = pcs.iter().map(|pc| format!("{pc:#x}")).collect();
                    writeln!(output, "                {} => {{", pattern.join(" | ")).unwrap();
                    self.emit(output, body);
                    output.push_str("                }\n");
                }
                output.push_str("                _ => {\n");
                self.emit(output, default);
                output.push_str("                }\n                }\n");
            }
            Br(depth) => {
                let (is_loop, number) = self.labels[self.labels.len() - 1 - depth];
                if is_loop {
                    writeln!(output, "                continue 'l{number};").unwrap();
                } else {
                    writeln!(output, "                break 'b{number};").unwrap();
                }
            }
            Leave(_) => output.push_str("                break 'tree;\n"),
        }
    }
}

/// A block body ending in `next_pc = if CONDITION { A } else { B };` with
/// constant targets: the body before that line, the condition, A and B.
fn split_conditional(body: &str) -> Option<(&str, &str, u64, u64)> {
    let trimmed = body.trim_end_matches('\n');
    let split = trimmed.rfind('\n').map_or(0, |at| at + 1);
    let target = |text: &str| u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok();
    let rest = trimmed[split..]
        .trim()
        .strip_prefix("next_pc = if ")?
        .strip_suffix(" };")?;
    let (condition, arms) = rest.split_once(" { ")?;
    let (taken, other) = arms.split_once(" } else { ")?;
    let (taken, other) = (target(taken)?, target(other)?);
    (!condition.contains('{')).then_some((&body[..split], condition, taken, other))
}

/// With `EmitOptions::threaded_successors`: the blocks an arm's expansion
/// is in (a successor among them is a loop's back edge and dispatches),
/// and the lines of copied bodies it may still add.
struct Copying {
    chain: Vec<u64>,
    budget: usize,
    /// Targets of the window's backward branches: loop heads, which their
    /// back edge reaches through the `match` every iteration anyway, and
    /// whose copy measured slower (the arm grows, and the host compiler's
    /// registers for the loop with it).
    loop_heads: Arc<BTreeSet<u64>>,
}

/// Lines of copied successors one arm may hold
/// (`EmitOptions::threaded_successors`).
pub const THREADED_LINE_BUDGET: usize = 24;

/// `start`'s body with each successor that is inlined here written out in
/// place of its `next_pc` assignment. An inlined block stores its PC first:
/// its first instruction relies on `m.cpu.pc` as an arm's does. With
/// `copying`, also successors that keep their own arms: a constant successor of the window not on the
/// arm's chain runs in place, as an inlined block does (the same body: its
/// PC stored, its charge, which may take a host boundary there, since
/// execution can resume at its arm), instead of going back through the
/// window's `match`.
fn expand_block_copying(
    output: &mut String,
    bodies: &BTreeMap<u64, String>,
    inlined: &BTreeSet<u64>,
    start: u64,
    copying: &mut Option<Copying>,
) {
    let body = &bodies[&start];
    let trimmed = body.trim_end_matches('\n');
    let split = trimmed.rfind('\n').map_or(0, |at| at + 1);
    let (head, last) = (&body[..split], &trimmed[split..]);
    if let Some(copy) = copying.as_mut() {
        copy.chain.push(start);
    }
    // Only forward successors: a backward one is a loop's head, which
    // every iteration reaches through the `match` anyway (copying it into
    // the latch only grows the arm; measured slower on tight loops).
    let copies = |copying: &Option<Copying>, target: u64| {
        copying.as_ref().is_some_and(|copy| {
            target > start
                && !copy.loop_heads.contains(&target)
                && !inlined.contains(&target)
                && !copy.chain.contains(&target)
                && bodies.get(&target).is_some_and(|body| {
                    // Not a cold end (an SVC or a trap).
                    body.lines().count() <= copy.budget
                        && !body.contains("m.svc(")
                        && !body.contains("return Err(Trap::")
                })
        })
    };
    let here = |copying: &Option<Copying>, target: u64| {
        (inlined.contains(&target) && bodies.contains_key(&target)) || copies(copying, target)
    };
    let target = |text: &str| u64::from_str_radix(text.trim().trim_start_matches("0x"), 16).ok();
    let branch = |output: &mut String, next: u64, copying: &mut Option<Copying>| {
        if here(copying, next) {
            if copies(copying, next)
                && let Some(copy) = copying.as_mut()
            {
                copy.budget -= bodies[&next].lines().count();
            }
            writeln!(output, "                m.cpu.pc = {next:#x};").unwrap();
            expand_block_copying(output, bodies, inlined, next, copying);
        } else {
            writeln!(output, "                next_pc = {next:#x};").unwrap();
        }
    };
    output.push_str(head);
    let statement = last.trim();
    if let Some(next) = statement
        .strip_prefix("next_pc = ")
        .and_then(|rest| rest.strip_suffix(';'))
        .and_then(target)
        .filter(|&next| here(copying, next))
    {
        branch(output, next, copying);
    } else {
        let conditional = split_conditional(body)
            .map(|(_, condition, taken, other)| (condition, taken, other))
            .filter(|&(_, taken, other)| here(copying, taken) || here(copying, other));
        match conditional {
            Some((condition, taken, other)) => {
                writeln!(output, "                if {condition} {{").unwrap();
                branch(output, taken, copying);
                output.push_str("                } else {\n");
                branch(output, other, copying);
                output.push_str("                }\n");
            }
            None => {
                output.push_str(last);
                output.push('\n');
            }
        }
    }
    if let Some(copy) = copying.as_mut() {
        copy.chain.pop();
    }
}

/// Code generation choices. The defaults are what the game build uses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmitOptions {
    /// Emit each split window's entries from its structured tree
    /// (`crate::structure`): plain loops, ifs and labelled blocks, with
    /// irreducible parts as local dispatch loops. Every block execution can
    /// resume at (`resume_blocks`: after calls and SVCs, entries, targets
    /// of indirect and backward branches, around exclusive accesses) is an
    /// entry of its tree and keeps the boundary check before it; no other
    /// block has one, so the tree is the window's only copy of its code.
    pub structured: bool,
    /// Run common vector float, logic and integer operations as native
    /// code instead of helper calls (`crate::simd::emit_inline`), with the
    /// exact helper still taking every float case its fast path would not.
    pub inline_vector: bool,
    /// Fuse a flag-setting ADD/SUB (CMP, CMN) or ANDS (TST) with the B.cond
    /// right after it when NZCV is dead at the end of their block
    /// (`crate::liveness`): the branch tests the operands directly and NZCV
    /// is not computed. Where it is dead, nothing reads it before it is
    /// written again, so no guest-visible state changes. Also recognize
    /// sequences of byte comparisons where each continuing edge makes
    /// the next comparison overwrite all remaining flags (`byte_runs`).
    pub fused_flags: bool,
    /// With `inline_vector`: check an inlined vector float operation's
    /// operands and results a whole vector at a time
    /// (`crate::simd::set_whole_vector_checks`) instead of lane by lane.
    pub whole_vector_checks: bool,
    /// With `inline_vector`: vector FSQRT, FCVTZS/FCVTZU (integer, toward
    /// zero), FRSQRTE, FRECPE and FRINT* run natively per lane where the
    /// lane gives the exact helper's result and flags
    /// (`crate::simd::set_inline_vector_unary`); any other lane goes
    /// through the helper alone (its scalar form), never the whole vector.
    pub inline_vector_unary: bool,
    /// With `inline_vector`: vector integer operations (three-same, by
    /// element, pairwise, unary, shifts by immediate, widening, narrowing,
    /// across lanes) and element moves (DUP, INS, UMOV/SMOV, MOVI, ORR/BIC
    /// immediate) as native code: the helpers' lane functions written out
    /// for the operation's lane width (`crate::simd_int`).
    pub inline_vector_int: bool,
    /// With `inline_vector`: FADDP, FMAXP, FMINP, FMAXNMP and FMINNMP per
    /// lane natively under the inlined float operations' rules, any other
    /// lane through the exact single-lane helper.
    pub inline_vector_pairwise: bool,
    /// With `inline_vector`: scalar float moves (FMOV to and from general
    /// registers), conversions (SCVTF, UCVTF, FCVT*S/U to general
    /// registers, FCVT between single and double), FSQRT, FRINT* and
    /// FCCMP as native code where exact, the helper otherwise
    /// (`crate::simd_scalar`).
    pub inline_fp_scalar: bool,
    /// With `inline_vector`: TBL/TBX, the lane, replicate and
    /// multiple-structure loads and stores, FABD, FMULX, FMAXV and its
    /// kin, and the remaining conversions as native code
    /// (`crate::simd_misc`).
    pub inline_vector_misc: bool,
    /// Debugging: each helper call an inlined operation falls back to
    /// first adds one to a per-helper counter (the region's
    /// `FALLBACKS`); the root's `fallback_counts` sums them over the
    /// regions and `print_fallback_counts` prints them.
    pub count_fallbacks: bool,
    /// For the build, not the emission (nothing generated changes): the
    /// translation's crates are compiled with every function aligned to
    /// 64 bytes (`echora lift` adds `-C llvm-args=-align-all-functions=6`
    /// to the workspace's rustflags), so a window's loops sit at the same
    /// place in their 64-byte fetch lines whatever code comes before it.
    pub align_windows: bool,
    /// Each inlined operation's code starts with a `/*inline:<option>*/`
    /// comment naming the option that inlined it, for `crate::census`;
    /// nothing compiled changes.
    pub census: bool,
    /// LDP/STP of Q registers with the body of `Cpu::load_q_pair`/
    /// `store_q_pair` written out in place of the call: the same single
    /// range-checked `GuestView::read`/`write` of the 32 bytes.
    pub direct_q_pairs: bool,
    /// With `inline_vector`: two or more consecutive vector float
    /// arithmetic operations of a block (`crate::simd::vector_run_op`) as
    /// one fast copy on locals, the FPCR mode and FPSR.IXC tested once and
    /// an operand that is an earlier result not tested again, committed
    /// only when every lane is what each operation's own fast path takes;
    /// otherwise the operations as each is emitted alone, from the run's
    /// start (`emit_vector_run`).
    pub vector_float_runs: bool,
    /// Keep FPCR and FPSR in window locals, like the general registers:
    /// stored and reloaded around each helper or call that takes the `Cpu`
    /// (helpers read FPCR and raise FPSR flags), not reloaded after every
    /// guest store.
    pub fp_status_locals: bool,
    /// Split windows reach guest memory through a copy of the view's
    /// access path kept in a local (`GuestView::window_memory`), so its
    /// base and range test are not reloaded after every guest store.
    pub window_memory: bool,
    /// Split windows dispatch their blocks on a dense index (the PC's
    /// offset in the window, in instructions) instead of the PC itself, so
    /// the compiler can use a jump table instead of a search of 64-bit
    /// constants. Measured slower (kernels: memset -18%, calls -4%, the
    /// rest within noise): the compare tree predicts better than one
    /// shared indirect jump. Off by default.
    pub dense_dispatch: bool,
    /// Blocks that cannot return an error after their charge skip storing
    /// the block tag (only a trap inside a block reads it).
    pub untagged_blocks: bool,
    /// Run every PLT stub (`plt_stubs`) in its own window, as before stubs
    /// were inlined: a BL or B to a stub from another window otherwise runs
    /// the stub's ADRP, LDR and ADD in place (the same block accounting and
    /// boundary), and a BL then calls the loaded target, through its window
    /// function directly where it is the predicted word
    /// (`Translation::got_words`) in the caller's region.
    pub stub_windows: bool,
    /// Blocks charge through `Core::charge_block_at` and only on its slow
    /// path call `charge_block_slow` with `?`, keeping the checks' `Result`
    /// off the common path.
    pub split_ticks: bool,
    /// A BL to a block with its own dispatch arm in the caller's region
    /// calls that block's window function directly (`Core::call_window`)
    /// instead of looking it up in the window table (`Core::call`).
    /// Measured slower (kernels: calls -21%, the rest within noise): the
    /// inlined call path at each site costs the caller's window more than
    /// the table lookup it saves. Off by default.
    pub direct_calls: bool,
    /// Each lifted function (`functions`) is also one host function over
    /// all its blocks of its region, and a BL to a function of the caller's
    /// region calls it directly (`Core::call_window`); the windows stay
    /// for everything else and for resuming after traps and boundaries.
    pub functions: bool,
    /// With `functions`: a BL to a lifted function of any region calls it
    /// through a table of function pointers every region holds a copy of
    /// (filled by the root's `install`), instead of only those of the
    /// caller's region directly.
    pub function_table: bool,
    /// With `split_ticks` (not with `deferred_charges`): a split window or
    /// lifted function keeps the step count in a local; an untagged
    /// block's charge tests it against the stop word without the `Core`,
    /// and the count goes back to the `Core` before calls, the exact
    /// checks, tagged charges, a host check, the counter, spin hints and
    /// traces, and when the window leaves.
    pub steps_local: bool,
    /// With `functions`: a call of a leaf function (no BL or BLR in it)
    /// stores only the dirty locals the leaf may read or write and reloads
    /// only those it may write (`leaf_summaries`); the rest stay in host
    /// locals across the call.
    pub call_summaries: bool,
    /// With `call_summaries`: functions that call others get transitive
    /// summaries too (`transitive_summaries`), and a summarized call in a
    /// lifted function returns from it when the callee returns early.
    pub transitive_summaries: bool,
    /// Runs of at least `FLOAT_RUN_MINIMUM` scalar single-precision
    /// operations (`float_runs_in`) run as plain host arithmetic, checked
    /// once at the end, with the per-operation emission as the fallback
    /// (`emit_float_run`).
    pub float_runs: bool,
    /// With `float_runs` and `inline_vector`: runs may also hold LDR,
    /// LDUR and LDP of S registers (base updates committed with the run;
    /// a load that faults ends the process at the same load as before).
    pub float_run_loads: bool,
    /// With `split_ticks`: a block that cannot trap, call or read the
    /// counter, and is neither inlined into one that does nor a block
    /// execution can resume at or a backward branch's target
    /// (`resume_blocks`), adds its instructions to a count in the window
    /// instead of charging them; the next charge, call or the window's end
    /// adds that count to the steps. Every loop still passes a checked
    /// charge.
    pub deferred_charges: bool,
    /// Split windows only (not with `structured` or `functions`): a BL to
    /// a block that has a window-call summary (`window_call_summaries`)
    /// calls that block's window directly (`enter_window_<w>` in the
    /// caller's region, the per-region window-call table otherwise),
    /// without the entry's diagnostics, storing only the dirty locals the
    /// callee may read or write and reloading only those it may write.
    /// A RET (or BR X30, RETAA, RETAB) leaves its window, so a summary
    /// covers what its window runs from the target until it returns.
    pub window_calls: bool,
    /// With `window_calls`: also summarize targets whose window can be
    /// left other than by a return (a branch or fallthrough out of the
    /// window, an indirect branch, a call whose return point is outside
    /// it). Such an exit unwinds every summarized caller to the window the
    /// dispatcher runs, so it is off by default.
    pub window_call_early_exits: bool,
    /// With `window_calls`, for checking summaries in a real run: every
    /// summarized call stores all locals, fills the registers outside the
    /// callee's summary with a marker and, when the callee returns, traps
    /// (`Trap::InvalidState` naming the call site) if a register outside
    /// what it may write changed, then puts the caller's values back. Not
    /// for speed.
    pub window_calls_audit: bool,
    /// Split windows (not structured, nor with lifted functions or
    /// deferred charges) also run, as arms of their own `match`, copies
    /// of the blocks their code reaches past the 1 KiB window
    /// (`window_blocks`): a function or loop crossing a window edge stays
    /// in one window function and its locals in host registers, instead
    /// of leaving and entering the next window. Every block keeps its arm
    /// in its own window, which the dispatcher, `Core::call` and resuming
    /// after traps and boundaries use as before.
    pub long_windows: bool,
    /// After a call in a split window (BL, BLR, through `Core::call`,
    /// directly or summarized), the window goes on at the return point as
    /// a constant successor when the callee came back there, so the host
    /// compiler branches to it instead of dispatching `m.cpu.pc` through
    /// the window's `match`; any other PC (an early return, the depth
    /// limit) leaves the window, and its caller or the dispatcher goes on
    /// from the PC as with any exit.
    pub known_returns: bool,
    /// The exact paths of inlined float operations out of the hot code: a
    /// float run's exact copy is marked cold (`core::hint::cold_path`), and
    /// each exact scalar helper the inline paths fall back to (`fp_binary`,
    /// `fp_ternary`, `fp_compare`, inlinable in echora-simd) is called
    /// through one cold, never-inlined wrapper per region
    /// (`COLD_FP_HELPERS`), so the inline fast paths stay small.
    pub cold_fp_exact: bool,
    /// Consecutive inlined float operations in a block (outside float
    /// runs) test the inline paths' FPCR mode and sticky IXC once, before
    /// the first (`hoist_fp_mode`): no helper writes FPCR or clears an
    /// FPSR flag, so the test cannot turn false inside the group, and each
    /// operation keeps its own exact fallback.
    pub hoist_fp_mode: bool,
    /// With `inline_vector`, on an x86-64 host: vector float groups
    /// (consecutive operations `vector_runs_in` takes, and single FADD,
    /// FSUB, FMUL, FDIV, FMLA or FMLS) whose operations are all
    /// `crate::simd::mxcsr_group_op` compute natively with no operand
    /// tests, checked once by the host's exception flags and a test of
    /// each result's lanes (`crate::simd::vector_group_mxcsr`); any hit
    /// reruns the group exactly from its unchanged registers.
    pub mxcsr_groups: bool,
    /// With `inline_vector` and `whole_vector_checks`: a lane of an inlined
    /// vector FADD, FSUB, FMUL, FDIV, FMLA or FMLS whose operands include an
    /// infinity (none a NaN or a denormal) runs natively when its result is
    /// an infinity, or a quotient's zero by an infinite divisor: IEEE's
    /// arithmetic on infinities is Arm's and raises nothing. Other lanes
    /// still take the exact single-lane helper (`special_lanes_on`).
    pub special_lanes: bool,
    /// The inline paths' operand and result tests (`normal`, `zero`,
    /// `usable`, `smallest_normal`) as functions written once into each
    /// region's header (`FLOAT_TEST_HELPER`, `#[inline(always)]`) and bound
    /// by name in each operation, in place of closures defined in every
    /// one: the same code, but no closure for rustc to infer, check and
    /// lower per inlined float operation.
    pub shared_float_tests: bool,
    /// With `functions` and `call_summaries`: every summarized call of a
    /// lifted function is audited as `window_calls_audit` audits window
    /// calls (all locals stored, markers in the registers outside the
    /// callee's summary, a `Trap::InvalidState` naming the call site when
    /// one outside what it may write changed, the caller's values put
    /// back). For one checked run, not for speed.
    pub call_summaries_audit: bool,
    /// Split windows (not structured): a block's constant forward successor
    /// in its window that keeps its own arm runs as a copy in the arm, as an
    /// inlined block does, instead of going back through the window's
    /// `match next_pc` (whose compare tree and indirect jump the host
    /// compiler does not thread through the loop). Only successors on the
    /// arm's chain (a loop's back edge) and those past
    /// `THREADED_LINE_BUDGET` lines of copies per arm still dispatch. The
    /// copies are the blocks' own code (PC store, charge, boundary), and
    /// every block keeps its arm, so resuming is unchanged.
    pub threaded_successors: bool,
    /// With split ticks (not structured, without deferred charges or a
    /// local step count): a split window keeps the stop word in a local,
    /// loaded on entry, at every backward dispatch and whenever an
    /// untagged block's charge does not clear it; that charge is then
    /// `m.steps + n <= stop` and an add, without the two dependent loads
    /// of `Core::charge_block_at`. Steps stay in the `Core`, exact for
    /// calls, traps and counters; budgets and host boundaries fall on the
    /// same blocks. A preemption another thread requests (lowering the
    /// word) is seen at the next backward dispatch or failed check.
    pub cached_stop: bool,
    /// With split ticks (without deferred charges, a local step count or
    /// the cached stop word): each split window arm tests once that all
    /// its charges fit under the stop word, and its untagged blocks then
    /// only add their counts (`arm_charges`).
    pub arm_charges: bool,
    /// With `functions` (not with deferred charges or a local step
    /// count): each lifted function whose blocks form a reducible graph
    /// is emitted as structured host code (`crate::structure::
    /// function_structure`: loops, ifs and labelled blocks, constant
    /// successors as direct jumps) instead of a `match next_pc` loop over
    /// its blocks. Its blocks add their counts to a local; the steps are
    /// exact wherever they can be observed (calls, traps, SVCs, exits),
    /// and the function tests the stop word only at its entry, its loop
    /// heads and its call return points, against the longest path to the
    /// next such test: where that could pass the stop word it leaves to
    /// the windows at that block, whose per-block charges then take every
    /// budget and host boundary exactly where window code would.
    pub regalloc: bool,
    /// With `regalloc`: callees of up to `regalloc::LOOP_INLINE_LIMIT`
    /// instructions (with what they call) run inlined where they are
    /// called inside a loop, not only those of up to `INLINE_LIMIT`.
    pub regalloc_loop_inlining: bool,
    /// With `regalloc`: each small inner loop (up to
    /// `regalloc::RESUME_LIMIT` instructions to the function's next entry)
    /// gets a structured resume function its window arm runs, so that
    /// execution resuming there after a host boundary leaves the windows
    /// at once instead of at the loop's end.
    pub regalloc_resume_loops: bool,
    /// With `regalloc` and `function_table`: each region is emitted as
    /// crates of at most `REGALLOC_CRATE_BYTES` of Rust (the first keeps
    /// the region's id, the others are `region | k << 40`): its windows,
    /// then its lifted functions, in order. The root's tables name each
    /// window's and function's crate; windows and functions reach
    /// functions through the function table, and PLT stubs' predicted
    /// targets through the window table. Resume functions
    /// (`regalloc_resume_loops`) are not emitted then.
    pub regalloc_crates: bool,
    /// With `regalloc_crates`: the bytes of Rust per crate, 0 for
    /// `REGALLOC_CRATE_BYTES`.
    pub regalloc_crate_bytes: usize,
    /// With `regalloc`: the bytes of Rust a function or its fallback may take,
    /// 0 for `regalloc::FUNCTION_BYTES`.
    pub regalloc_function_bytes: usize,
    /// With `regalloc_crates`: a lifted function's body is not cut at its
    /// region's edge (code that falls through or branches into the next
    /// region stays in the function); it is emitted with its entry's
    /// region, and reaches everything else through the tables.
    pub regalloc_span_regions: bool,
    /// With `regalloc`: the blocks structured functions' calls return to
    /// get resume functions too (as `regalloc_resume_loops` gives inner
    /// loops), so execution that comes back there through the windows (a
    /// failed test after a call, a resumed boundary) is structured again.
    pub regalloc_resume_returns: bool,
    /// With `regalloc`: every deferred root of discovery that starts a
    /// block is a function entry too (`Translation::deferred_roots`:
    /// relocation targets such as vtable slots, address constants,
    /// prologues), not only those discovery had not reached otherwise, so
    /// code reached only through BLR runs structured.
    pub regalloc_indirect_entries: bool,
    /// With `regalloc`: vector registers in structured functions' locals,
    /// written through to the `Core` (`regalloc::vector_locals`).
    pub regalloc_vector_locals: bool,
    /// With `regalloc`: PC stores moved into the slow paths (helper calls
    /// and returns) of the code after them (`regalloc::lazy_pc`).
    pub regalloc_lazy_pc: bool,
    /// With `regalloc`: a function over the size caps emitted as several
    /// structured pieces under a driver (`regalloc::split_capped`) instead
    /// of left to the windows.
    pub regalloc_split_capped: bool,
    /// With `regalloc_split_capped`: the blocks a lifted function may
    /// hold, 0 for `REGALLOC_SPLIT_BLOCK_LIMIT` (`REGALLOC_BLOCK_LIMIT`
    /// keeps the functions of `regalloc` alone, splitting only those over
    /// the size caps).
    pub regalloc_split_block_limit: usize,
    /// Windows' and structured functions' full reload of their register
    /// locals after a call or helper as one `#[inline(always)]` method per
    /// window or function (`r.reload(m)`) instead of a copy of every
    /// assignment at each site: the same machine code, much less Rust for
    /// rustc's front end.
    pub shared_reloads: bool,
    /// Access general registers directly in split windows containing
    /// Core calls. SP, flags and FP status keep their usual locals.
    pub direct_call_regs: bool,
    /// Jump directly to known later arms in ordinary split windows.
    pub forward_dispatch: bool,
    /// With `regalloc`: the blocks a structured function's own calls
    /// return to outside its loops are entries of the function (window
    /// arms there run it), not only resume points.
    pub regalloc_return_entries: bool,
    /// With `regalloc` and summaries: a window arm running a structured
    /// function stores and reloads only the locals the function's summary
    /// names (`SUMMARIZED_ENTRY`), not all of them.
    pub regalloc_summarized_entries: bool,
}

/// With `EmitOptions::regalloc_crates`: the bytes of Rust a region crate
/// holds at most, but for a single larger window or function.
pub const REGALLOC_CRATE_BYTES: usize = 10_000_000;

/// One region's emission: its crates' sources, and with
/// `EmitOptions::regalloc_crates` the crate of each window and function.
#[derive(Default)]
struct Placed {
    sources: Vec<(u64, String)>,
    windows: Vec<(u64, u64)>,
    functions: Vec<(u64, u64)>,
    /// Resume functions (`regalloc_resume_*`) and their crates.
    resumes: Vec<(u64, u64)>,
}

thread_local! {
    /// `EmitOptions::regalloc` of the region being emitted (with
    /// functions).
    static REGALLOC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Set while the blocks of a structured lifted function are emitted
    /// (`EmitOptions::regalloc`): no per-block charges, the count added
    /// to the function's local `n`, flushed into the steps before calls.
    static REGALLOC_BODY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::regalloc_loop_inlining` of the region being emitted.
    static REGALLOC_LOOP_INLINING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::regalloc_crates` of the region being emitted (with
    /// regalloc and the function table).
    static REGALLOC_SPLIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::regalloc_function_bytes` of the region being emitted.
    static REGALLOC_FUNCTION_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Functions of the region the size caps left to the windows
    /// (`regalloc::capped`).
    static REGALLOC_CAPPED: std::cell::RefCell<BTreeSet<u64>> =
        const { std::cell::RefCell::new(BTreeSet::new()) };
    /// `EmitOptions::regalloc_vector_locals` of the region being emitted.
    static REGALLOC_VECTOR_LOCALS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::regalloc_lazy_pc` of the region being emitted.
    static REGALLOC_LAZY_PC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::regalloc_split_capped` of the region being emitted.
    static REGALLOC_SPLIT_CAPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::shared_reloads` of the region being emitted.
    static SHARED_RELOADS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::regalloc_return_entries` of the region being emitted.
    static REGALLOC_RETURN_ENTRIES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::regalloc_summarized_entries` of the region being emitted.
    static REGALLOC_SUMMARIZED_ENTRIES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::regalloc_resume_returns` of the region being emitted.
    static REGALLOC_RESUME_RETURNS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::regalloc_resume_loops` of the region being emitted.
    static REGALLOC_RESUME_LOOPS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The BLs of the structured lifted function being emitted whose
    /// callee runs inlined: they only set X30 and branch.
    static REGALLOC_INLINED: std::cell::RefCell<BTreeSet<u64>> =
        const { std::cell::RefCell::new(BTreeSet::new()) };
    /// The entries of the region's functions emitted structured: their
    /// window arms run the function first (`run_entry`).
    static REGALLOC_ENTRIES: std::cell::RefCell<BTreeMap<u64, u64>> =
        const { std::cell::RefCell::new(BTreeMap::new()) };
    /// The blocks the region's structured functions hold.
    static REGALLOC_COVERED: std::cell::RefCell<BTreeSet<u64>> =
        const { std::cell::RefCell::new(BTreeSet::new()) };
    /// `EmitOptions::float_runs` of the emission running on this thread.
    static FLOAT_RUNS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::float_run_loads` of the emission running on this thread.
    static FLOAT_RUN_LOADS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Restores [`FLOAT_RUN_LOADS`] when it goes.
struct FloatRunLoads(bool);

impl Drop for FloatRunLoads {
    fn drop(&mut self) {
        FLOAT_RUN_LOADS.set(self.0);
    }
}

/// Sets [`FLOAT_RUNS`] for as long as it lives.
struct FloatRuns(bool);

impl FloatRuns {
    fn set(on: bool) -> Self {
        Self(FLOAT_RUNS.replace(on))
    }
}

impl Drop for FloatRuns {
    fn drop(&mut self) {
        FLOAT_RUNS.set(self.0);
    }
}

thread_local! {
    /// `EmitOptions::deferred_charges` of the emission running on this thread.
    static DEFERRED_CHARGES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sets [`DEFERRED_CHARGES`] for as long as it lives.
struct DeferredCharges(bool);

impl DeferredCharges {
    fn set(on: bool) -> Self {
        Self(DEFERRED_CHARGES.replace(on))
    }
}

impl Drop for DeferredCharges {
    fn drop(&mut self) {
        DEFERRED_CHARGES.set(self.0);
    }
}

thread_local! {
    /// Per region of a split emission: whether PLT stubs run inline
    /// (`!EmitOptions::stub_windows`), BLs call windows directly
    /// (`direct_calls`) and flag setters fuse (`fused_flags`), over the
    /// analyses the emission set once.
    static PLT_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    static DIRECT_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    static FUSED_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

thread_local! {
    /// `EmitOptions::steps_local` of the region being emitted.
    static STEPS_LOCAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// With `EmitOptions::steps_local`: the window's step count into the
/// `Core` (before anything that reads or charges it), and back.
fn steps_out() -> &'static str {
    if STEPS_LOCAL.get() {
        "m.steps = *st; "
    } else {
        ""
    }
}

fn steps_in() -> &'static str {
    if STEPS_LOCAL.get() {
        "*st = m.steps; "
    } else {
        ""
    }
}

/// Restores a thread-local flag when it goes.
struct Flag(&'static std::thread::LocalKey<std::cell::Cell<bool>>, bool);

impl Flag {
    fn set(key: &'static std::thread::LocalKey<std::cell::Cell<bool>>, on: bool) -> Self {
        Self(key, key.replace(on))
    }
}

impl Drop for Flag {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

thread_local! {
    /// `EmitOptions::inline_vector` of the emission running on this thread,
    /// read where SIMD operations are written.
    static INLINE_VECTOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Sets `crate::simd`'s whole-vector checks for as long as it lives.
struct WholeVectorChecks(bool);

impl WholeVectorChecks {
    fn set(on: bool) -> Self {
        Self(crate::simd::set_whole_vector_checks(on))
    }
}

impl Drop for WholeVectorChecks {
    fn drop(&mut self) {
        crate::simd::set_whole_vector_checks(self.0);
    }
}

/// Restores `crate::simd`'s inlined unary operations when it goes.
struct InlineVectorUnary(bool);

impl Drop for InlineVectorUnary {
    fn drop(&mut self) {
        crate::simd::set_inline_vector_unary(self.0);
    }
}

/// Restores `crate::simd_int`'s inlined integer operations when it goes.
struct InlineVectorInt(bool);

impl Drop for InlineVectorInt {
    fn drop(&mut self) {
        crate::simd_int::set_inline_vector_int(self.0);
    }
}

/// Restores `crate::simd_int`'s inlined float pairwise operations when it
/// goes.
struct InlineVectorPairwise(bool);

impl Drop for InlineVectorPairwise {
    fn drop(&mut self) {
        crate::simd_int::set_inline_vector_pairwise(self.0);
    }
}

/// Restores `crate::simd_scalar`'s inlined scalar operations when it goes.
struct InlineFpScalar(bool);

impl Drop for InlineFpScalar {
    fn drop(&mut self) {
        crate::simd_scalar::set_inline_fp_scalar(self.0);
    }
}

/// Restores `crate::simd`'s census markers when it goes.
struct Census(bool);

impl Drop for Census {
    fn drop(&mut self) {
        crate::simd::set_census(self.0);
    }
}

/// Restores `crate::simd_misc`'s inlined operations when it goes.
struct InlineVectorMisc(bool);

impl Drop for InlineVectorMisc {
    fn drop(&mut self) {
        crate::simd_misc::set_inline_vector_misc(self.0);
    }
}

thread_local! {
    /// `EmitOptions::vector_float_runs` of the region being emitted.
    static VECTOR_FLOAT_RUNS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// `EmitOptions::direct_q_pairs` of the region being emitted.
    static DIRECT_Q_PAIRS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// `EmitOptions::count_fallbacks` of the region being emitted.
    static COUNT_FALLBACKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The helpers inlined code falls back to, by counter index
/// (`EmitOptions::count_fallbacks`); the last counts any other.
const FALLBACK_HELPERS: &[&str] = &[
    "vec_fp_lane",
    "vec_fp",
    "vec_fp_element",
    "vec_fp_unary",
    "vec_fp_pairwise",
    "vec_fp_across",
    "fp_binary",
    "fp_ternary",
    "fp_compare",
    "fp_conditional_compare",
    "fp_unary",
    "fp_convert",
    "fp_to_int",
    "fp_to_fixed",
    "int_to_fp",
    "int_to_fp_fixed",
    "simd_int_to_fp",
    "other",
];

/// Each helper call in inlined code `text` wrapped as a block that first
/// adds one to its counter in the region's `FALLBACKS`
/// (`EmitOptions::count_fallbacks`).
fn count_fallbacks(text: &str) -> String {
    const PATH: &str = "echora_guest::simd::";
    let mut out = String::with_capacity(text.len() + 64);
    let mut rest = text;
    while let Some(at) = rest.find(PATH) {
        let name_start = at + PATH.len();
        let name_len = rest[name_start..]
            .find(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'))
            .unwrap_or(rest.len() - name_start);
        let open = name_start + name_len;
        // A constant or a type path, not a call.
        if name_len == 0 || !rest[open..].starts_with('(') {
            out.push_str(&rest[..open.max(name_start)]);
            rest = &rest[open.max(name_start)..];
            continue;
        }
        let mut depth = 0usize;
        let mut close = None;
        for (offset, c) in rest[open..].char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(open + offset);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else {
            out.push_str(rest);
            return out;
        };
        let name = &rest[name_start..open];
        let index = FALLBACK_HELPERS
            .iter()
            .position(|helper| *helper == name)
            .unwrap_or(FALLBACK_HELPERS.len() - 1);
        out.push_str(&rest[..at]);
        write!(
            out,
            "{{ FALLBACKS[{index}].fetch_add(1, std::sync::atomic::Ordering::Relaxed); {} }}",
            &rest[at..=close]
        )
        .unwrap();
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    out
}

/// Sets [`INLINE_VECTOR`] for as long as it lives.
struct InlineVector(bool);

impl InlineVector {
    fn set(on: bool) -> Self {
        Self(INLINE_VECTOR.replace(on))
    }
}

impl Drop for InlineVector {
    fn drop(&mut self) {
        INLINE_VECTOR.set(self.0);
    }
}

thread_local! {
    /// `EmitOptions::fp_status_locals` of the emission running on this thread.
    static FP_STATUS_LOCALS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::window_memory` of the emission running on this thread.
    static WINDOW_MEMORY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::dense_dispatch` of the emission running on this thread.
    static DENSE_DISPATCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::untagged_blocks` of the emission running on this thread.
    static UNTAGGED_BLOCKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// `EmitOptions::split_ticks` of the emission running on this thread.
    static SPLIT_TICKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The window to call directly for a BL at `from` to `target`
/// (`EmitOptions::direct_calls`): `target`'s, when it is a block with a
/// dispatch arm in `from`'s region.
fn direct_call_window(from: u64, target: u64) -> Option<u64> {
    // In crates packed by size (`regalloc_crates`) the target's window may
    // be in another crate.
    if !DIRECT_ON.get() || REGALLOC_SPLIT.get() {
        return None;
    }
    EMISSION_ANALYSES.with_borrow(|analysis| {
        let (entered, region_bits) = analysis.as_deref()?.direct_calls.as_ref()?;
        (entered.contains(&target) && target >> region_bits == from >> region_bits)
            .then_some(target >> SPLIT_WINDOW_BITS)
    })
}

/// Sets [`SPLIT_TICKS`] for as long as it lives.
struct SplitTicks(bool);

impl SplitTicks {
    fn set(on: bool) -> Self {
        Self(SPLIT_TICKS.replace(on))
    }
}

impl Drop for SplitTicks {
    fn drop(&mut self) {
        SPLIT_TICKS.set(self.0);
    }
}

/// Sets [`UNTAGGED_BLOCKS`] for as long as it lives.
struct UntaggedBlocks(bool);

impl UntaggedBlocks {
    fn set(on: bool) -> Self {
        Self(UNTAGGED_BLOCKS.replace(on))
    }
}

impl Drop for UntaggedBlocks {
    fn drop(&mut self) {
        UNTAGGED_BLOCKS.set(self.0);
    }
}

/// Sets [`DENSE_DISPATCH`] for as long as it lives.
struct DenseDispatch(bool);

impl DenseDispatch {
    fn set(on: bool) -> Self {
        Self(DENSE_DISPATCH.replace(on))
    }
}

impl Drop for DenseDispatch {
    fn drop(&mut self) {
        DENSE_DISPATCH.set(self.0);
    }
}

/// Sets [`WINDOW_MEMORY`] for as long as it lives.
struct WindowMemory(bool);

impl WindowMemory {
    fn set(on: bool) -> Self {
        Self(WINDOW_MEMORY.replace(on))
    }
}

impl Drop for WindowMemory {
    fn drop(&mut self) {
        WINDOW_MEMORY.set(self.0);
    }
}

/// Sets [`FP_STATUS_LOCALS`] for as long as it lives.
struct FpStatusLocals(bool);

impl FpStatusLocals {
    fn set(on: bool) -> Self {
        Self(FP_STATUS_LOCALS.replace(on))
    }
}

impl Drop for FpStatusLocals {
    fn drop(&mut self) {
        FP_STATUS_LOCALS.set(self.0);
    }
}

thread_local! {
    /// The block being emitted fuses the flag setter at this PC with the
    /// B.cond after it, which tests this condition.
    static FUSE: std::cell::Cell<Option<(u64, u8)>> = const { std::cell::Cell::new(None) };
}

/// The flag setter and condition `block` fuses, if any: its last two
/// instructions are a fusable flag setter and a B.cond, and NZCV is dead
/// at its end.
fn fusion(block: &BasicBlock) -> Option<(u64, u8)> {
    use Instruction::*;
    let count = block.instructions.len();
    if count < 2 {
        return None;
    }
    let BranchCond { condition, .. } = block.instructions[count - 1].instruction else {
        return None;
    };
    let setter = &block.instructions[count - 2];
    let fusable = match setter.instruction {
        AddSubImmediate { flags, .. }
        | AddSubShifted { flags, .. }
        | AddSubExtended { flags, .. } => flags,
        LogicalShifted { op, .. } | LogicalImmediate { op, .. } => op == LogicalOp::Ands,
        _ => false,
    };
    if !fusable || condition >= 14 {
        return None;
    }
    if !FUSED_ON.get() {
        return None;
    }
    EMISSION_ANALYSES.with_borrow(|analysis| {
        let live = analysis.as_deref()?.live_out.as_ref()?.get(&block.start)?;
        (!live.nzcv).then_some((setter.pc, condition))
    })
}

/// The B.cond condition `condition` as a Rust expression over the flag
/// setter's `lhs`, `rhs` and `value` (`Some(subtract)` for ADD/SUB) or
/// over `value` alone (ANDS: C and V are clear).
fn fused_condition(arithmetic: Option<bool>, bits: u8, condition: u8) -> String {
    let mask = if bits == 32 {
        "0xffff_ffffu64"
    } else {
        "u64::MAX"
    };
    let sign = bits - 1;
    let signed = |name: &str| {
        if bits == 32 {
            format!("({name} as u32 as i32)")
        } else {
            format!("({name} as i64)")
        }
    };
    let invert = condition & 1 != 0;
    let base = condition >> 1;
    let test = match arithmetic {
        // SUB (CMP): direct comparisons of the operands.
        Some(true) => {
            let compare = |op: &str, signed_compare: bool| {
                if signed_compare {
                    format!("{} {op} {}", signed("a"), signed("b"))
                } else {
                    format!("a {op} b")
                }
            };
            // (condition, inverted condition)
            let (taken, not_taken) = match base {
                0 => (compare("==", false), compare("!=", false)),
                1 => (compare(">=", false), compare("<", false)),
                2 => (
                    format!("(v >> {sign}) & 1 != 0"),
                    format!("(v >> {sign}) & 1 == 0"),
                ),
                // V: the signed subtraction overflows (one host subtract
                // and its overflow flag).
                3 => {
                    let overflows = format!("{}.overflowing_sub({}).1", signed("a"), signed("b"));
                    (overflows.clone(), format!("!{overflows}"))
                }
                4 => (compare(">", false), compare("<=", false)),
                5 => (compare(">=", true), compare("<", true)),
                _ => (compare(">", true), compare("<=", true)),
            };
            let expression = if invert { not_taken } else { taken };
            return format!(
                "{{ let a = lhs & {mask}; let b = rhs & {mask}; let v = value & {mask}; let _ = v; {expression} }}"
            );
        }
        // ADD (CMN): the flags as AddWithCarry sets them.
        Some(false) => format!(
            "let a = lhs & {mask}; let b = rhs & {mask}; let v = value & {mask}; \
             let n = (v >> {sign}) & 1 != 0; let z = v == 0; let c = v < a; \
             let o = {}.overflowing_add({}).1;",
            signed("a"),
            signed("b")
        ),
        // ANDS (TST): N and Z from the result, C and V clear.
        None => format!(
            "let v = value & {mask}; let n = (v >> {sign}) & 1 != 0; let z = v == 0; \
             let c = false; let o = false;"
        ),
    };
    let expression = match base {
        0 => "z",
        1 => "c",
        2 => "n",
        3 => "o",
        4 => "c && !z",
        5 => "n == o",
        _ => "!z && n == o",
    };
    let expression = if invert {
        format!("!({expression})")
    } else {
        expression.to_string()
    };
    format!("{{ {test} let _ = (n, z, c, o); {expression} }}")
}

/// Split emission: one library source per region of `1 << region_bits` guest
/// bytes, each holding public 4 KiB window functions, plus a root dispatcher.
/// Unchanged regions produce byte-identical sources, so a caller that writes
/// only changed files lets cargo skip recompiling them entirely.
/// Returns (root `generated.rs`, [(region index, region `lib.rs`)]).
pub fn emit_rust_split(
    translation: &Translation,
    region_bits: u32,
) -> (String, Vec<(u64, String)>) {
    emit_rust_split_with(translation, region_bits, EmitOptions::default())
}

/// [`emit_rust_split`] with options.
pub fn emit_rust_split_with(
    translation: &Translation,
    region_bits: u32,
    options: EmitOptions,
) -> (String, Vec<(u64, String)>) {
    let mut regions = Vec::new();
    let root = emit_rust_split_to_with(translation, region_bits, options, &mut |region, source| {
        regions.push((region, source));
        Ok::<(), std::convert::Infallible>(())
    });
    match root {
        Ok(root) => (root, regions),
        Err(never) => match never {},
    }
}

/// [`emit_rust_split`], handing each region's source to `sink` as soon as it
/// is complete (in ascending region order) so that at most one region is
/// held in memory. Returns the root dispatcher source.
pub fn emit_rust_split_to<E>(
    translation: &Translation,
    region_bits: u32,
    sink: &mut dyn FnMut(u64, String) -> Result<(), E>,
) -> Result<String, E> {
    emit_rust_split_to_with(translation, region_bits, EmitOptions::default(), sink)
}

/// [`emit_rust_split_to`] with options.
pub fn emit_rust_split_to_with<E>(
    translation: &Translation,
    region_bits: u32,
    options: EmitOptions,
    sink: &mut dyn FnMut(u64, String) -> Result<(), E>,
) -> Result<String, E> {
    emit_rust_split_to_regions(
        translation,
        region_bits,
        options,
        options,
        &BTreeSet::new(),
        &mut |region, source, _| sink(region, source),
    )
}

/// The thread-local settings of one region's emission
/// (`emit_rust_split_to_regions`): set when the region starts, restored
/// when it goes.
#[allow(dead_code)]
struct RegionSettings {
    inline_vector: InlineVector,
    float_runs: FloatRuns,
    float_run_loads: FloatRunLoads,
    deferred_charges: DeferredCharges,
    fp_status_locals: FpStatusLocals,
    window_memory: WindowMemory,
    dense_dispatch: DenseDispatch,
    untagged_blocks: UntaggedBlocks,
    split_ticks: SplitTicks,
    whole_vector_checks: WholeVectorChecks,
    inline_vector_unary: InlineVectorUnary,
    inline_vector_int: InlineVectorInt,
    inline_vector_pairwise: InlineVectorPairwise,
    inline_fp_scalar: InlineFpScalar,
    inline_vector_misc: InlineVectorMisc,
    count_fallbacks: Flag,
    census: Census,
    direct_q_pairs: Flag,
    vector_float_runs: Flag,
    steps_local: Flag,
    plt: Flag,
    direct: Flag,
    fused: Flag,
    functions: Functions,
    transitive: TransitiveSummaries,
    summaries: Summaries,
    window_calls: WindowCalls,
    ret_leaves: Flag,
    audit: Flag,
    known_returns: Flag,
    cold_fp_exact: Flag,
    hoist_fp_mode: Flag,
    mxcsr_groups: Flag,
    special_lanes: Flag,
    shared_float_tests: Flag,
    threaded: Flag,
    cached_stop: Flag,
    arm_charges: Flag,
    regalloc: Flag,
    regalloc_loop_inlining: Flag,
    regalloc_resume_loops: Flag,
    regalloc_resume_returns: Flag,
    regalloc_vector_locals: Flag,
    regalloc_lazy_pc: Flag,
    regalloc_split_capped: Flag,
    shared_reloads: Flag,
    regalloc_return_entries: Flag,
    regalloc_summarized_entries: Flag,
}

impl RegionSettings {
    fn set(
        options: EmitOptions,
        region_bits: u32,
        functions: &Arc<BTreeMap<u64, usize>>,
        summaries: &Option<SummaryMap>,
        window_calls: &Option<(SummaryMap, Arc<BTreeMap<u64, usize>>)>,
    ) -> Self {
        let calls_windows = window_calls_on(&options);
        Self {
            inline_vector: InlineVector::set(options.inline_vector),
            float_runs: FloatRuns::set(options.float_runs),
            float_run_loads: FloatRunLoads(FLOAT_RUN_LOADS.replace(options.float_run_loads)),
            deferred_charges: DeferredCharges::set(options.deferred_charges && options.split_ticks),
            fp_status_locals: FpStatusLocals::set(options.fp_status_locals),
            window_memory: WindowMemory::set(options.window_memory),
            dense_dispatch: DenseDispatch::set(options.dense_dispatch),
            untagged_blocks: UntaggedBlocks::set(options.untagged_blocks),
            split_ticks: SplitTicks::set(options.split_ticks),
            whole_vector_checks: WholeVectorChecks::set(options.whole_vector_checks),
            inline_vector_unary: InlineVectorUnary(crate::simd::set_inline_vector_unary(
                options.inline_vector_unary,
            )),
            inline_vector_int: InlineVectorInt(crate::simd_int::set_inline_vector_int(
                options.inline_vector_int,
            )),
            inline_vector_pairwise: InlineVectorPairwise(
                crate::simd_int::set_inline_vector_pairwise(options.inline_vector_pairwise),
            ),
            inline_fp_scalar: InlineFpScalar(crate::simd_scalar::set_inline_fp_scalar(
                options.inline_fp_scalar,
            )),
            inline_vector_misc: InlineVectorMisc(crate::simd_misc::set_inline_vector_misc(
                options.inline_vector_misc,
            )),
            count_fallbacks: Flag::set(&COUNT_FALLBACKS, options.count_fallbacks),
            census: Census(crate::simd::set_census(options.census)),
            direct_q_pairs: Flag::set(&DIRECT_Q_PAIRS, options.direct_q_pairs),
            vector_float_runs: Flag::set(&VECTOR_FLOAT_RUNS, options.vector_float_runs),
            steps_local: Flag::set(
                &STEPS_LOCAL,
                options.steps_local && options.split_ticks && !options.deferred_charges,
            ),
            plt: Flag::set(&PLT_ON, !options.stub_windows),
            direct: Flag::set(&DIRECT_ON, options.direct_calls),
            fused: Flag::set(&FUSED_ON, options.fused_flags),
            functions: Functions(FUNCTIONS.replace(options.functions.then(|| FunctionSet {
                entries: functions.clone(),
                region_bits,
                table: options.function_table,
            }))),
            transitive: TransitiveSummaries(TRANSITIVE.replace(options.transitive_summaries)),
            summaries: Summaries(
                SUMMARIES.replace(
                    (options.functions && options.call_summaries)
                        .then(|| summaries.clone())
                        .flatten(),
                ),
            ),
            window_calls: WindowCalls(
                WINDOW_CALLS.replace(window_calls.as_ref().filter(|_| calls_windows).map(
                    |(summaries, windows)| WindowCallSet {
                        summaries: summaries.clone(),
                        windows: windows.clone(),
                        region_bits,
                    },
                )),
            ),
            ret_leaves: Flag::set(&RET_LEAVES, calls_windows),
            audit: Flag::set(
                &WINDOW_CALLS_AUDIT,
                (calls_windows && options.window_calls_audit)
                    || (options.functions
                        && options.call_summaries
                        && options.call_summaries_audit),
            ),
            known_returns: Flag::set(&KNOWN_RETURNS, options.known_returns),
            cold_fp_exact: Flag::set(&COLD_FP_EXACT, options.cold_fp_exact),
            hoist_fp_mode: Flag::set(&HOIST_FP_MODE, options.hoist_fp_mode),
            mxcsr_groups: Flag::set(&MXCSR_GROUPS, mxcsr_groups_on(&options)),
            special_lanes: Flag::set(&SPECIAL_LANES, options.special_lanes),
            shared_float_tests: Flag::set(&SHARED_FLOAT_TESTS, options.shared_float_tests),
            threaded: Flag::set(&THREADED_SUCCESSORS, options.threaded_successors),
            arm_charges: Flag::set(
                &ARM_CHARGES,
                options.arm_charges
                    && options.split_ticks
                    && !options.deferred_charges
                    && !options.steps_local
                    && !options.cached_stop,
            ),
            regalloc_loop_inlining: Flag::set(
                &REGALLOC_LOOP_INLINING,
                options.regalloc_loop_inlining,
            ),
            regalloc_resume_loops: Flag::set(&REGALLOC_RESUME_LOOPS, options.regalloc_resume_loops),
            regalloc_resume_returns: Flag::set(
                &REGALLOC_RESUME_RETURNS,
                options.regalloc_resume_returns,
            ),
            regalloc_vector_locals: Flag::set(
                &REGALLOC_VECTOR_LOCALS,
                options.regalloc_vector_locals,
            ),
            regalloc_lazy_pc: Flag::set(&REGALLOC_LAZY_PC, options.regalloc_lazy_pc),
            regalloc_split_capped: Flag::set(&REGALLOC_SPLIT_CAPPED, options.regalloc_split_capped),
            shared_reloads: Flag::set(&SHARED_RELOADS, options.shared_reloads),
            regalloc_return_entries: Flag::set(
                &REGALLOC_RETURN_ENTRIES,
                options.regalloc_return_entries,
            ),
            regalloc_summarized_entries: Flag::set(
                &REGALLOC_SUMMARIZED_ENTRIES,
                options.regalloc_summarized_entries,
            ),
            regalloc: Flag::set(
                &REGALLOC,
                options.regalloc
                    && options.functions
                    && !options.deferred_charges
                    && !options.steps_local,
            ),
            cached_stop: Flag::set(
                &CACHED_STOP,
                options.cached_stop
                    && options.split_ticks
                    && !options.structured
                    && !options.deferred_charges
                    && !options.steps_local,
            ),
        }
    }
}

/// Whether a region with `options` emits window calls
/// (`EmitOptions::window_calls`: split windows, not structured ones nor
/// with lifted functions).
pub fn window_calls_on(options: &EmitOptions) -> bool {
    options.window_calls && !options.structured && !options.functions
}

/// Whether a region with `options` emits long windows
/// (`EmitOptions::long_windows`: split windows, not structured ones, nor
/// with lifted functions or deferred charges).
pub fn long_windows_on(options: &EmitOptions) -> bool {
    options.long_windows && !options.structured && !options.functions && !options.deferred_charges
}

/// Guest instructions a long window (`EmitOptions::long_windows`) may hold
/// beyond its own 1 KiB, as copies of other windows' blocks: one window's
/// worth (256) measured 8% slower on the game, bound by instruction fetch:
/// a quarter of that, and only loops (`window_extension`).
pub const WINDOW_EXTENSION_LIMIT: usize = 64;

/// Block starts by split window (`window_blocks`).
pub type WindowBlocks = BTreeMap<u64, Vec<u64>>;

/// The blocks each split window's `match` has arms for, by window, in
/// address order: its own blocks and, where `extend` says so for the
/// window's region (`EmitOptions::long_windows`), the blocks of the same
/// region its code reaches outside the window (`window_extension`).
pub fn window_blocks(
    translation: &Translation,
    region_bits: u32,
    extend: &dyn Fn(u64) -> bool,
) -> BTreeMap<u64, Vec<u64>> {
    let mut windows: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for block in &translation.blocks {
        windows
            .entry(block.start >> SPLIT_WINDOW_BITS)
            .or_default()
            .push(block.start);
    }
    if !windows
        .keys()
        .any(|window| extend(window >> (region_bits - SPLIT_WINDOW_BITS)))
    {
        return windows;
    }
    let by_start: BTreeMap<u64, &BasicBlock> = translation
        .blocks
        .iter()
        .map(|block| (block.start, block))
        .collect();
    let inlined = inlined_blocks(translation);
    let stubs = plt_stubs(translation);
    for (window, starts) in &mut windows {
        if extend(*window >> (region_bits - SPLIT_WINDOW_BITS)) {
            let extra = window_extension(&by_start, &inlined, &stubs, starts, region_bits);
            starts.extend(extra);
            starts.sort_unstable();
        }
    }
    windows
}

/// Of `windows` (`window_blocks`): the windows holding blocks of other
/// windows, those blocks and their instructions.
pub fn window_extension_report(
    translation: &Translation,
    windows: &BTreeMap<u64, Vec<u64>>,
) -> (usize, usize, usize) {
    let sizes: BTreeMap<u64, usize> = translation
        .blocks
        .iter()
        .map(|block| (block.start, block.instructions.len()))
        .collect();
    let (mut extended, mut blocks, mut instructions) = (0, 0, 0);
    for (window, starts) in windows {
        let outside: Vec<&u64> = starts
            .iter()
            .filter(|start| *start >> SPLIT_WINDOW_BITS != *window)
            .collect();
        extended += usize::from(!outside.is_empty());
        blocks += outside.len();
        instructions += outside.iter().map(|start| sizes[start]).sum::<usize>();
    }
    (extended, blocks, instructions)
}

/// The blocks outside a window (its blocks `own`) its code reaches through
/// branches, both sides of conditional ones, fallthroughs and call return
/// points, breadth first: in the same region, no PLT stub, each with the
/// blocks inlined into it (they have no arm of their own), while the total
/// stays within `WINDOW_EXTENSION_LIMIT` instructions, of which only those
/// from which the window's own blocks are reached again (loops across its
/// edge). A block left out leaves the window when reached, as before.
fn window_extension(
    by_start: &BTreeMap<u64, &BasicBlock>,
    inlined: &BTreeSet<u64>,
    stubs: &BTreeMap<u64, PltStub>,
    own: &[u64],
    region_bits: u32,
) -> Vec<u64> {
    let window = own[0] >> SPLIT_WINDOW_BITS;
    let region = own[0] >> region_bits;
    let mut members: BTreeSet<u64> = own.iter().copied().collect();
    let mut queue: VecDeque<u64> = VecDeque::new();
    let successors = |start: u64| crate::structure::block_successors(by_start[&start]).0;
    for &start in own {
        queue.extend(successors(start));
    }
    let (mut extra, mut size) = (Vec::new(), 0);
    let mut groups: Vec<Vec<u64>> = Vec::new();
    while let Some(start) = queue.pop_front() {
        if members.contains(&start)
            || start >> SPLIT_WINDOW_BITS == window
            || start >> region_bits != region
            || !by_start.contains_key(&start)
            || inlined.contains(&start)
            || stubs.contains_key(&start)
        {
            continue;
        }
        // The block and those inlined into it, which its arm runs.
        let mut group = vec![start];
        let mut index = 0;
        while let Some(&block) = group.get(index) {
            index += 1;
            for next in successors(block) {
                if inlined.contains(&next) && by_start.contains_key(&next) && !group.contains(&next)
                {
                    group.push(next);
                }
            }
        }
        let instructions: usize = group.iter().map(|b| by_start[b].instructions.len()).sum();
        if size + instructions > WINDOW_EXTENSION_LIMIT {
            continue;
        }
        size += instructions;
        for &block in &group {
            members.insert(block);
            queue.extend(successors(block));
        }
        groups.push(group);
    }
    // Only the copies that pay: groups from which the window's own blocks
    // are reached again (a loop across the window's edge, which would
    // otherwise leave and enter windows every iteration). A straight run
    // out of the window leaves it once either way.
    let mut back: BTreeSet<u64> = own.iter().copied().collect();
    let mut kept = vec![false; groups.len()];
    loop {
        let mut grew = false;
        for (index, group) in groups.iter().enumerate() {
            if !kept[index]
                && group
                    .iter()
                    .any(|&block| successors(block).iter().any(|next| back.contains(next)))
            {
                kept[index] = true;
                back.extend(group.iter().copied());
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    for (group, kept) in groups.into_iter().zip(kept) {
        if kept {
            extra.extend(group);
        }
    }
    extra
}

/// Read-only results shared by the region emitters. A worker's region
/// options stay in thread-local storage, independent of other regions.
struct EmissionAnalyses {
    pending: Option<(BTreeSet<u64>, BTreeSet<u64>)>,
    resume: Option<BTreeSet<u64>>,
    plt: Option<Plt>,
    direct_calls: Option<(BTreeSet<u64>, u32)>,
    live_out: Option<BTreeMap<u64, crate::defuse::Regs>>,
}

thread_local! {
    static EMISSION_ANALYSES: std::cell::RefCell<Option<Arc<EmissionAnalyses>>> =
        const { std::cell::RefCell::new(None) };
}

struct WorkerAnalyses(Option<Arc<EmissionAnalyses>>);

impl WorkerAnalyses {
    fn install(analyses: &Arc<EmissionAnalyses>) -> Self {
        Self(EMISSION_ANALYSES.replace(Some(Arc::clone(analyses))))
    }
}

impl Drop for WorkerAnalyses {
    fn drop(&mut self) {
        EMISSION_ANALYSES.set(self.0.take());
    }
}

/// [`emit_rust_split_to_with`], with `listed` instead of `base` for the
/// regions in `regions` (region indices, as in the crate names `gen-r-<x>`):
/// options can be tried on some regions while the others keep `base`'s
/// emission byte for byte. Analyses run once over the whole translation;
/// lifted functions exist only in regions whose options have `functions`
/// (so a BL elsewhere, or to a function of such a region from elsewhere,
/// keeps `Core::call`, and the function table holds only emitted
/// functions), and a function has a transitive summary only when its own
/// region's options have `transitive_summaries`. The sink receives the
/// region id, its emitted source, and the total number of regions.
pub fn emit_rust_split_to_regions<E>(
    translation: &Translation,
    region_bits: u32,
    base: EmitOptions,
    listed: EmitOptions,
    regions: &BTreeSet<u64>,
    sink: &mut dyn FnMut(u64, String, usize) -> Result<(), E>,
) -> Result<String, E> {
    assert!(region_bits >= SPLIT_WINDOW_BITS);
    let options_of = |region: u64| {
        if regions.contains(&region) {
            listed
        } else {
            base
        }
    };
    let used =
        |pick: fn(&EmitOptions) -> bool| pick(&base) || (!regions.is_empty() && pick(&listed));
    let mut inlined = inlined_blocks(translation);
    // With regalloc-indirect-entries every deferred root is an entry a
    // structured function can hand back at: its window keeps an arm.
    // (Also without functions: a window lift to compare with.)
    if used(|o| o.regalloc_indirect_entries) {
        for root in &translation.deferred_roots {
            inlined.remove(root);
        }
    }
    let resume = used(|o| o.deferred_charges && o.split_ticks).then(|| resume_blocks(translation));
    let analyses = Arc::new(EmissionAnalyses {
        pending: resume
            .as_ref()
            .map(|resume| pending_reach(translation, resume, &inlined)),
        resume,
        plt: used(|o| !o.stub_windows).then(|| Plt::of(translation, region_bits)),
        direct_calls: used(|o| o.direct_calls).then(|| (entered_blocks(translation), region_bits)),
        live_out: used(|o| o.fused_flags).then(|| crate::liveness::live_out(translation)),
    });
    let trees: BTreeMap<u64, crate::structure::WindowAnalysis> = if used(|o| o.structured) {
        // Every block execution can resume at is an entry of its tree, so
        // the tree is the window's only copy of its code.
        crate::structure::analyze_windows_resuming(
            translation,
            SPLIT_WINDOW_BITS,
            Default::default(),
            &resume_blocks(translation),
        )
        .into_iter()
        .map(|analysis| (analysis.window, analysis))
        .collect()
    } else {
        BTreeMap::new()
    };
    let mut windows: Vec<(u64, &[BasicBlock])> = Vec::new();
    let mut first = 0;
    for index in 1..=translation.blocks.len() {
        let window = translation.blocks[first].start >> SPLIT_WINDOW_BITS;
        if index == translation.blocks.len()
            || translation.blocks[index].start >> SPLIT_WINDOW_BITS != window
        {
            windows.push((window, &translation.blocks[first..index]));
            first = index;
        }
    }
    let shift = region_bits - SPLIT_WINDOW_BITS;
    let spin_heads: BTreeSet<u64> = crate::spin::find_spin_loops(&translation.blocks)
        .into_iter()
        .map(|spin| spin.head)
        .collect();
    let mut root = format!(
        "// Generated from user-provided executable bytes. Keep this file local.\n\
         use echora_guest::{{Core, Trap, WindowFn}};\n\n\
         /// Registers the window table used for direct calls between windows.\n\
         pub fn install() {{\n    echora_guest::install_windows({SPLIT_WINDOW_BITS}, WINDOWS);\n}}\n\n\
         /// Runs translated code from `m.cpu.pc` until its window returns or traps.\n\
         pub fn dispatch(m: &mut Core) -> Result<(), Trap> {{\n    let pc = m.cpu.pc;\n    let window = pc >> {SPLIT_WINDOW_BITS};\n"
    );
    let first = windows.first().map_or(0, |(index, _)| *index);
    let last = windows.last().map_or(first, |(index, _)| *index);
    let span = last - first + 1;
    // A dense slot costs half a sorted entry. Bound its memory by the
    // size of WINDOWS on this host, even for large gaps between modules.
    if let Ok(span) = usize::try_from(span)
        && span <= windows.len().saturating_mul(2)
    {
        writeln!(
            root,
            r#"    static DENSE: std::sync::OnceLock<Vec<Option<WindowFn>>> = std::sync::OnceLock::new();
    const FIRST: u64 = {first:#x};
    let dense = DENSE.get_or_init(|| {{
        let mut entries = vec![None; {span}];
        for &(index, run) in WINDOWS {{
            entries[(index - FIRST) as usize] = Some(run);
        }}
        entries
    }});
    let index = usize::try_from(window.wrapping_sub(FIRST)).unwrap_or(usize::MAX);
    let run = dense.get(index).copied().flatten();"#
        )
        .unwrap();
    } else {
        root.push_str(
            "    let run = WINDOWS.binary_search_by_key(&window, |&(index, _)| index)\n        .ok().map(|index| WINDOWS[index].1);\n",
        );
    }
    root.push_str(
        "    match run {\n        Some(run) => run(m),\n        None => Err(Trap::MissingBlock { pc }),\n    }\n}\n",
    );
    let plain_header = format!(
        "// Generated from user-provided executable bytes. Keep this file local.\n#[allow(unused_imports)]\nuse echora_guest::cpu;\nuse echora_guest::{{Core as Machine, Trap}};\n{AT_HELPER}"
    );
    let header_of = |options: EmitOptions| {
        let mut header = if options.functions && options.function_table {
            plain_header.clone() + FUNCTION_TABLE_HELPER
        } else {
            plain_header.clone()
        };
        if window_calls_on(&options) {
            header.push_str(WINDOW_CALL_HELPER);
        }
        if options.functions && options.regalloc {
            header.push_str(RUN_ENTRY_HELPER);
            if options.function_table {
                header.push_str("#[allow(dead_code)]\n#[inline(always)]\nfn run_entry_at(m: &mut Machine, index: usize) -> Result<(), Trap> { function_at(index)(m) }\n#[allow(dead_code)]\n#[inline(always)]\nfn run_entry_pc(m: &mut Machine) -> Result<(), Trap> { m.run_function_at_pc() }\n");
            }
        }
        if mxcsr_groups_on(&options) {
            header.push_str(MXCSR_HELPER);
        }
        if options.shared_float_tests {
            header.push_str(FLOAT_TEST_HELPER);
        }
        if options.count_fallbacks {
            header.push_str(&format!(
                "/// Calls of each helper inlined code fell back to (`FALLBACK_HELPERS` of the root).\n\
                 pub static FALLBACKS: [std::sync::atomic::AtomicU64; {count}] = [const {{ std::sync::atomic::AtomicU64::new(0) }}; {count}];\n",
                count = FALLBACK_HELPERS.len()
            ));
        }
        header
    };
    // Lifted functions, emitted after their region's windows: only those of
    // regions whose options have them.
    let lifted: BTreeMap<u64, Vec<u64>> = if used(|o| o.functions) {
        let mut extra: BTreeSet<u64> = if used(|o| o.functions && o.regalloc) {
            translation.entries.iter().copied().collect()
        } else {
            BTreeSet::new()
        };
        // With regalloc-indirect-entries, every deferred root (function
        // pointers, vtable slots, prologues), reached first or not.
        if used(|o| o.functions && o.regalloc && o.regalloc_indirect_entries) {
            extra.extend(translation.deferred_roots.iter().copied());
        }
        let limit = if used(|o| o.functions && o.regalloc && o.regalloc_split_capped) {
            match base
                .regalloc_split_block_limit
                .max(listed.regalloc_split_block_limit)
            {
                0 => REGALLOC_SPLIT_BLOCK_LIMIT,
                limit => limit,
            }
        } else if used(|o| o.functions && o.regalloc) {
            REGALLOC_BLOCK_LIMIT
        } else {
            FUNCTION_BLOCK_LIMIT
        };
        // With regalloc-span-regions (and its own crates, where every call
        // goes through the function table) a body may run on into the
        // regions after its entry's.
        let span = used(|o| {
            o.functions
                && o.function_table
                && o.regalloc
                && o.regalloc_crates
                && o.regalloc_span_regions
        });
        functions_with(translation, region_bits, &extra, limit, span)
            .into_iter()
            .filter(|(entry, _)| options_of(entry >> region_bits).functions)
            .collect()
    } else {
        BTreeMap::new()
    };
    let function_indices: Arc<BTreeMap<u64, usize>> = Arc::new(
        lifted
            .keys()
            .enumerate()
            .map(|(index, &entry)| (entry, index))
            .collect(),
    );
    // Summaries: leaves' are their own; a transitive summary only for a
    // function whose region propagates early returns.
    let summaries = used(|o| o.functions && o.call_summaries).then(|| {
        let mut summaries = leaf_summaries(translation, &lifted);
        for options in [base, listed] {
            if options.functions && options.call_summaries && options.transitive_summaries {
                let own: BTreeMap<u64, Vec<u64>> = lifted
                    .iter()
                    .filter(|(entry, _)| options_of(*entry >> region_bits) == options)
                    .map(|(entry, starts)| (*entry, starts.clone()))
                    .collect();
                let reached =
                    transitive_summaries(translation, &lifted, region_bits, options.function_table);
                summaries.extend(
                    reached
                        .into_iter()
                        .filter(|(entry, _)| own.contains_key(entry)),
                );
            }
        }
        Arc::new(summaries)
    });
    // Long windows: each window's blocks with those it runs from other
    // windows.
    let long_windows: Option<(WindowBlocks, BTreeMap<u64, &BasicBlock>)> = used(long_windows_on)
        .then(|| {
            (
                window_blocks(translation, region_bits, &|region| {
                    long_windows_on(&options_of(region))
                }),
                translation
                    .blocks
                    .iter()
                    .map(|block| (block.start, block))
                    .collect(),
            )
        });
    // Window calls: the summaries of the targets in regions emitting them,
    // and the windows they enter by index in the window-call table.
    let window_calls: Option<(SummaryMap, Arc<BTreeMap<u64, usize>>)> =
        used(window_calls_on).then(|| {
            let plain;
            let windows = match &long_windows {
                Some((windows, _)) => windows,
                None => {
                    plain = window_blocks(translation, region_bits, &|_| false);
                    &plain
                }
            };
            let active = |pc: u64| {
                let options = options_of(pc >> region_bits);
                window_calls_on(&options).then_some(options.window_call_early_exits)
            };
            let summaries = window_call_targets(translation, &active, windows);
            let windows: BTreeSet<u64> = summaries
                .keys()
                .map(|target| target >> SPLIT_WINDOW_BITS)
                .collect();
            let windows = windows
                .into_iter()
                .enumerate()
                .map(|(index, window)| (window, index))
                .collect();
            (Arc::new(summaries), Arc::new(windows))
        });
    let mut regions_seen: Vec<u64> = Vec::new();
    let by_start: BTreeMap<u64, &BasicBlock> = if lifted.is_empty() {
        BTreeMap::new()
    } else {
        translation
            .blocks
            .iter()
            .map(|block| (block.start, block))
            .collect()
    };
    // Each resume function (`regalloc_resume_*`) with the function whose
    // text holds it.
    let region_functions = |region: u64,
                            texts: &mut Vec<(u64, String)>,
                            resumes: &mut Vec<(u64, u64)>| {
        let first = region << region_bits;
        let last = first + ((1u64 << region_bits) - 1);
        for (&entry, starts) in lifted.range(first..=last) {
            texts.push((entry, String::new()));
            let output = &mut texts.last_mut().expect("just pushed").1;
            let blocks: Vec<BasicBlock> =
                starts.iter().map(|start| by_start[start].clone()).collect();
            if REGALLOC.get()
                && let Some(entered) = regalloc::emit_function(
                    output,
                    entry,
                    &blocks,
                    &spin_heads,
                    &translation.jump_table_cases,
                    &lifted,
                    &by_start,
                    &inlined,
                )
            {
                for &(_, function) in &entered {
                    if function != entry && !resumes.iter().any(|(head, _)| *head == function) {
                        resumes.push((function, entry));
                    }
                }
                REGALLOC_ENTRIES.with_borrow_mut(|entries| {
                    for (block, function) in entered {
                        entries.entry(block).or_insert(function);
                    }
                });
                REGALLOC_COVERED.with_borrow_mut(|covered| covered.extend(starts.iter().copied()));
            } else if REGALLOC_CAPPED.with_borrow(|capped| capped.contains(&entry)) {
                regalloc::capped_stub(output, entry);
            } else {
                emit_function(output, entry, &blocks, &inlined, &spin_heads);
                if REGALLOC.get() {
                    regalloc::cap_fallback(output, entry);
                }
            }
        }
    };
    for (window, _) in &windows {
        let region = window >> shift;
        if regions_seen.last() != Some(&region) {
            regions_seen.push(region);
        }
    }
    let emit = |region_windows: &[(u64, &[BasicBlock])]| {
        let region = region_windows[0].0 >> shift;
        let options = options_of(region);
        let _analyses = WorkerAnalyses::install(&analyses);
        let _settings = RegionSettings::set(
            options,
            region_bits,
            &function_indices,
            &summaries,
            &window_calls,
        );
        let mut source = header_of(options);
        let header_end = source.len();
        let split = options.functions
            && options.function_table
            && options.regalloc
            && options.regalloc_crates;
        let _split = Flag::set(&REGALLOC_SPLIT, split);
        let outer_bytes = REGALLOC_FUNCTION_BYTES.replace(options.regalloc_function_bytes);
        // With regalloc the region's functions are emitted first, so its
        // windows know which entries run structured.
        let mut functions_first: Vec<(u64, String)> = Vec::new();
        let mut resumes: Vec<(u64, u64)> = Vec::new();
        if REGALLOC.get() {
            REGALLOC_ENTRIES.with_borrow_mut(BTreeMap::clear);
            REGALLOC_COVERED.with_borrow_mut(BTreeSet::clear);
            REGALLOC_CAPPED.with_borrow_mut(BTreeSet::clear);
            region_functions(region, &mut functions_first, &mut resumes);
        }
        // A short zero-result arm can sit in another window and branch
        // straight back. Inspect its instructions too. Keep the comparison
        // itself within its dispatch window so both successors retain
        // exactly their original entry points or inline expansions.
        let mut branched = BTreeMap::new();
        let runs = if SPLIT_TICKS.get()
            && UNTAGGED_BLOCKS.get()
            && !DEFERRED_CHARGES.get()
            && !STEPS_LOCAL.get()
            && !CACHED_STOP.get()
        {
            let mut runs = byte_runs::window_runs(
                region_windows.iter().flat_map(|(_, blocks)| blocks.iter()),
                &spin_heads,
                &inlined,
                &mut branched,
            );
            runs.retain(|pc, run| pc >> SPLIT_WINDOW_BITS == (run.next - 4) >> SPLIT_WINDOW_BITS);
            runs
        } else {
            BTreeMap::new()
        };
        // In a standard split translation only the recurring comparison
        // loops need a structured function. No global function table or
        // cross-region call changes are needed.
        let comparison_loops = if !runs.is_empty()
            && !options.functions
            && !options.structured
            && !options.long_windows
            && !options.window_calls
            && !options.arm_charges
            && !options.threaded_successors
        {
            regalloc::comparison_loops(
                region_windows.iter().flat_map(|(_, blocks)| blocks.iter()),
                &runs,
                &spin_heads,
                &inlined,
            )
        } else {
            None
        };
        let with_loops = comparison_loops.is_some();
        if let Some(loops) = comparison_loops {
            source.push_str(RUN_ENTRY_HELPER);
            source.push_str(&loops.code);
            REGALLOC_ENTRIES.with_borrow_mut(|entries| *entries = loops.entries);
        }
        // Where each window's text starts in `source` (`regalloc_crates`).
        let mut window_starts: Vec<(u64, usize)> = Vec::new();
        for (window, blocks) in region_windows {
            window_starts.push((*window, source.len()));
            let output = &mut source;
            let extended: Vec<BasicBlock>;
            let blocks: &[BasicBlock] = match long_windows
                .as_ref()
                .filter(|_| long_windows_on(&options))
                .and_then(|(windows, by_start)| Some((windows.get(window)?, by_start)))
                .filter(|(starts, _)| starts.len() > blocks.len())
            {
                Some((starts, by_start)) => {
                    extended = starts.iter().map(|start| by_start[start].clone()).collect();
                    &extended
                }
                None => blocks,
            };
            // A window lies within one page, and page permissions change only in
            // SVCs, which leave the window: one execute check on entry covers
            // every block run before it returns.
            let mut cases = String::new();
            let structured =
                trees
                    .get(window)
                    .filter(|_| options.structured)
                    .and_then(|analysis| {
                        let tree = analysis.structure.as_ref()?;
                        analysis.control_entries().next()?;
                        Some((analysis, tree))
                    });
            if let Some((analysis, tree)) = structured {
                // No boundary comes before a block that is not an entry, so
                // execution never resumes there and the tree needs no other
                // arms.
                let entries: BTreeSet<u64> = analysis.control_entries().collect();
                let skip: BTreeSet<u64> = blocks
                    .iter()
                    .map(|block| block.start)
                    .filter(|start| !entries.contains(start))
                    .collect();
                emit_structured_cases(&mut cases, blocks, analysis, tree, &spin_heads, &skip);
            } else {
                emit_split_cases(&mut cases, blocks, &inlined, &spin_heads, &runs, &branched);
            }
            // Dense dispatch: each arm is the block's offset in the window in
            // instructions; the matched value is the offset rotated right by
            // two, so a misaligned PC or one outside the window (a huge value)
            // matches no arm.
            let dense = DENSE_DISPATCH.get() && structured.is_none();
            let base = window << SPLIT_WINDOW_BITS;
            if dense {
                let mut indexed = String::with_capacity(cases.len());
                for line in cases.split_inclusive('\n') {
                    let arm = line
                        .strip_prefix("            0x")
                        .and_then(|rest| rest.strip_suffix(" => {\n"))
                        .and_then(|pc| u64::from_str_radix(pc, 16).ok());
                    match arm {
                        Some(pc) => {
                            // Long windows' arms outside the window too
                            // (in decimal: `arm_label` reads only PCs).
                            writeln!(
                                indexed,
                                "            {} => {{",
                                pc.wrapping_sub(base).rotate_right(2)
                            )
                            .unwrap();
                        }
                        None => indexed.push_str(line),
                    }
                }
                cases = indexed;
                writeln!(
                cases,
                "            _ if next_pc >> {SPLIT_WINDOW_BITS} != {window:#x} => return Ok(()),"
            )
            .unwrap();
                cases
                    .push_str("            _ => return Err(Trap::MissingBlock { pc: next_pc }),\n");
            } else {
                writeln!(
                    cases,
                    "            pc if pc >> {SPLIT_WINDOW_BITS} != {window:#x} => return Ok(()),"
                )
                .unwrap();
                // Every completed block passes the boundary check, so a loop that
                // stays inside one window still yields to the host scheduler.
                cases.push_str("            pc => return Err(Trap::MissingBlock { pc }),\n");
            }
            let locals = RegisterLocals::for_window(&cases, options.direct_call_regs);
            // Structured trees leave dead code after their `break`s.
            let dead = if structured.is_some() {
                ", unreachable_code"
            } else {
                ""
            };
            let entered = window_calls_on(&options)
                && window_calls
                    .as_ref()
                    .is_some_and(|(_, windows)| windows.contains_key(window));
            if entered {
                // Summarized calls enter the window past the entry's
                // diagnostics (`window_call_summaries`). The body is compiled
                // once, in `enter_window_<w>`; the dispatcher's entry runs
                // the diagnostics and calls it (one more call there: a
                // `Result<(), Trap>` returns through memory, so it is no tail
                // jump; inlining the body into both doubled every entered
                // window's machine code, which the game, bound by
                // instruction fetch, paid for).
                writeln!(output, "\n#[inline(never)]\npub fn run_window_{window:x}(m: &mut Machine) -> Result<(), Trap> {{\n    m.enter_window()?;\n    enter_window_{window:x}(m)\n}}\n\n#[inline(never)]\n#[allow(unused_parens, unused_mut, unused_assignments, unused_variables, unreachable_patterns, unused_labels{dead})]\npub fn enter_window_{window:x}(m: &mut Machine) -> Result<(), Trap> {{").unwrap();
            } else {
                // With regalloc, a window whose every block a structured
                // function holds runs only next to budgets and host
                // boundaries: cold, out of the hot code's way.
                let cold = REGALLOC.get()
                    && REGALLOC_COVERED.with_borrow(|covered| {
                        blocks.iter().all(|block| covered.contains(&block.start))
                    });
                let cold = if cold { "#[cold]\n" } else { "" };
                writeln!(output, "\n{cold}#[inline(never)]\n#[allow(unused_parens, unused_mut, unused_assignments, unused_variables, unreachable_patterns, unused_labels{dead})]\npub fn run_window_{window:x}(m: &mut Machine) -> Result<(), Trap> {{\n    m.enter_window()?;").unwrap();
            }
            // The rewrite first: its shared methods go next to `R`.
            let (body, methods) = locals.finalize(&locals.rewrite(&cases));
            output.push_str(&locals.load());
            output.push_str(&methods);
            // The blocks run in a nested function so their early returns still
            // pass the final store; it is always inlined, as a closure is not,
            // so `r`'s fields stay host registers instead of stack slots
            // reached through pointers. The PC is a local the blocks set;
            // memory gets it after each block, where the boundary check and
            // anything leaving the window see it.
            output.push_str(
            if DEFERRED_CHARGES.get() {
                "    #[inline(always)]\n    fn body(m: &mut Machine, r: &mut R, pending: &mut u64) -> Result<(), Trap> {\n    let mut next_pc = m.cpu.pc;\n"
            } else if STEPS_LOCAL.get() {
                "    #[inline(always)]\n    fn body(m: &mut Machine, r: &mut R, st: &mut u64) -> Result<(), Trap> {\n    let mut next_pc = m.cpu.pc;\n"
            } else if CACHED_STOP.get() {
                "    #[inline(always)]\n    fn body(m: &mut Machine, r: &mut R) -> Result<(), Trap> {\n    let mut next_pc = m.cpu.pc;\n    let mut stop = m.stop.load(std::sync::atomic::Ordering::Relaxed);\n"
            } else {
                "    #[inline(always)]\n    fn body(m: &mut Machine, r: &mut R) -> Result<(), Trap> {\n    let mut next_pc = m.cpu.pc;\n"
            },
        );
            let body = if WINDOW_MEMORY.get() {
                output.push_str("    let wmem = m.memory.window_memory();\n");
                body.replace("m.memory.load_u", "wmem.load_u")
                    .replace("m.memory.store_u", "wmem.store_u")
            } else {
                body
            };
            if options.forward_dispatch
                && !dense
                && structured.is_none()
                && !CACHED_STOP.get()
                && !DEFERRED_CHARGES.get()
                && let Some(forward) = forward_dispatch(&body)
            {
                output.push_str(&forward);
            } else {
                if dense {
                    writeln!(
                        output,
                        "    loop {{\n        match next_pc.wrapping_sub({base:#x}).rotate_right(2) {{"
                    )
                    .unwrap();
                } else {
                    output.push_str("    loop {\n        match next_pc {\n");
                }
                output.push_str(&body);
                output.push_str("}\n");
                if CACHED_STOP.get() && !DEFERRED_CHARGES.get() && !STEPS_LOCAL.get() {
                    // Every backward dispatch reloads the stop word.
                    output.push_str("if next_pc <= m.cpu.pc { stop = m.stop.load(std::sync::atomic::Ordering::Relaxed); }\n");
                }
                output.push_str("m.cpu.pc = next_pc;\nm.finish_block()?;\n}\n");
            }
            // Both dispatch forms leave through the same inlined body.
            // Publish the exact step count even when it returned a trap.
            output.push_str("}\n");
            if DEFERRED_CHARGES.get() {
                output.push_str("let mut pending = 0u64;\nlet result = body(m, &mut r, &mut pending);\nm.steps += pending;\n");
            } else if STEPS_LOCAL.get() {
                output.push_str("let mut st = m.steps;\nlet result = body(m, &mut r, &mut st);\nm.steps = st;\n");
            } else {
                output.push_str("let result = body(m, &mut r);\n");
            }
            output.push_str(&locals.store());
            output.push_str("    result\n}\n");
        }
        if REGALLOC.get() || with_loops {
            REGALLOC_ENTRIES.with_borrow_mut(BTreeMap::clear);
            REGALLOC_COVERED.with_borrow_mut(BTreeSet::clear);
            REGALLOC_CAPPED.with_borrow_mut(BTreeSet::clear);
        } else {
            region_functions(region, &mut functions_first, &mut resumes);
        }
        let mut placed = Placed::default();
        for &(head, _) in &resumes {
            placed.resumes.push((head, region));
        }
        if !split {
            for (_, text) in functions_first {
                source.push_str(&text);
            }
            if options.cold_fp_exact {
                source = cold_fp_helpers(&source, header_end);
            }
            placed.sources.push((region, unindent(&source)));
            REGALLOC_FUNCTION_BYTES.set(outer_bytes);
            return placed;
        }
        // Crates of at most REGALLOC_CRATE_BYTES of Rust each: the windows
        // (the first crate keeps the region's own id), then the functions.
        let header = header_of(options);
        let budget = match options.regalloc_crate_bytes {
            0 => REGALLOC_CRATE_BYTES,
            bytes => bytes,
        };
        let mut crates: Vec<String> = vec![header.clone()];
        let place = |crates: &mut Vec<String>, text: &str| -> u64 {
            let last = crates.last().expect("a crate");
            if last.len() > header.len() && last.len() + text.len() > budget {
                crates.push(header.clone());
            }
            crates.last_mut().expect("a crate").push_str(text);
            crates.len() as u64 - 1
        };
        let ends: Vec<usize> = window_starts
            .iter()
            .skip(1)
            .map(|&(_, start)| start)
            .chain(std::iter::once(source.len()))
            .collect();
        let headers = window_starts
            .first()
            .map_or(source.len(), |&(_, start)| start);
        crates[0].push_str(&source[header.len().min(headers)..headers]);
        let id = |index: u64| {
            if index == 0 {
                region
            } else {
                region | index << REGION_CRATE_BITS
            }
        };
        for (&(window, start), &end) in window_starts.iter().zip(&ends) {
            let index = place(&mut crates, &source[start..end]);
            placed.windows.push((window, id(index)));
        }
        crates.push(header.clone());
        for (entry, text) in functions_first {
            let index = place(&mut crates, &text);
            placed.functions.push((entry, id(index)));
            for resume in placed.resumes.iter_mut() {
                if resumes
                    .iter()
                    .any(|&(head, of)| head == resume.0 && of == entry)
                {
                    resume.1 = id(index);
                }
            }
        }
        for (index, text) in crates.into_iter().enumerate() {
            if index == 0 || text.len() > header.len() {
                // Each crate starts with the header; with `cold_fp_exact`
                // it gets its own wrappers after it.
                let text = if options.cold_fp_exact {
                    cold_fp_helpers(&text, header.len())
                } else {
                    text
                };
                placed.sources.push((id(index as u64), unindent(&text)));
            }
        }
        REGALLOC_FUNCTION_BYTES.set(outer_bytes);
        placed
    };
    let groups: Vec<_> = windows
        .chunk_by(|a, b| a.0 >> shift == b.0 >> shift)
        .collect();
    // With regalloc_crates: the crate of each window and function that is
    // not in its region's own, and every crate emitted.
    let mut window_crates: BTreeMap<u64, u64> = BTreeMap::new();
    let mut function_crates: BTreeMap<u64, u64> = BTreeMap::new();
    let mut crate_ids: Vec<u64> = Vec::new();
    let mut resume_crates: BTreeMap<u64, u64> = BTreeMap::new();
    let workers = if windows.len() < 256 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(8)
    };
    for batch in groups.chunks(workers) {
        if let [one] = batch {
            let placed = emit(one);
            window_crates.extend(placed.windows);
            function_crates.extend(placed.functions);
            resume_crates.extend(placed.resumes);
            for (region, source) in placed.sources {
                crate_ids.push(region);
                sink(region, source, groups.len())?;
            }
        } else {
            std::thread::scope(|scope| {
                let pending: Vec<_> = batch
                    .iter()
                    .map(|windows| scope.spawn(|| emit(windows)))
                    .collect();
                // Keep deterministic sink order and hold at most one batch
                // of completed region sources at a time.
                for worker in pending {
                    let placed = worker
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                    window_crates.extend(placed.windows);
                    function_crates.extend(placed.functions);
                    resume_crates.extend(placed.resumes);
                    for (region, source) in placed.sources {
                        crate_ids.push(region);
                        sink(region, source, groups.len())?;
                    }
                }
                Ok(())
            })?;
        }
    }
    // The window table for direct calls between windows (`Core::call`).
    root.push_str("\nstatic WINDOWS: &[(u64, WindowFn)] = &[\n");
    for (window, _) in &windows {
        let region = window_crates
            .get(window)
            .copied()
            .unwrap_or(window >> shift);
        writeln!(
            root,
            "    ({window:#x}, gen_r_{region:x}::run_window_{window:x}),"
        )
        .unwrap();
    }
    root.push_str("];\n");
    if used(|o| o.count_fallbacks) {
        let count = FALLBACK_HELPERS.len();
        let tables: String = regions_seen
            .iter()
            .filter(|region| options_of(**region).count_fallbacks)
            .map(|region| format!("&gen_r_{region:x}::FALLBACKS, "))
            .collect();
        writeln!(
            root,
            "\n/// The helpers counted in each region's `FALLBACKS`.\npub const FALLBACK_HELPERS: [&str; {count}] = {FALLBACK_HELPERS:?};\n\
             /// Fallback calls so far, per helper, over every region that counts them.\n\
             pub fn fallback_counts() -> [u64; {count}] {{\n    let mut counts = [0u64; {count}];\n    \
             for table in [{tables}] {{\n        for (count, slot) in counts.iter_mut().zip(table.iter()) {{\n            \
             *count += slot.load(std::sync::atomic::Ordering::Relaxed);\n        }}\n    }}\n    counts\n}}\n\
             /// The fallback counts on standard error, most first.\n\
             pub fn print_fallback_counts() {{\n    let counts = fallback_counts();\n    \
             let mut named: Vec<(u64, &str)> = counts.iter().copied().zip(FALLBACK_HELPERS).filter(|(count, _)| *count != 0).collect();\n    \
             named.sort_unstable_by(|a, b| b.cmp(a));\n    eprintln!(\"helper fallbacks: {{named:?}}\");\n}}"
        )
        .unwrap();
    }
    if let Some((_, entered)) = &window_calls {
        // The windows summarized calls enter, by index, which every region
        // making window calls gets a copy of.
        root.push_str("\nstatic WINDOW_CALL_TABLE: &[WindowFn] = &[\n");
        for &window in entered.keys() {
            writeln!(
                root,
                "    gen_r_{:x}::enter_window_{window:x},",
                window >> shift
            )
            .unwrap();
        }
        root.push_str("];\n");
        let mut installs = String::new();
        let mut checks = Vec::new();
        for region in regions_seen
            .iter()
            .filter(|region| window_calls_on(&options_of(**region)))
        {
            writeln!(
                installs,
                "    gen_r_{region:x}::install_window_calls(WINDOW_CALL_TABLE);"
            )
            .unwrap();
            checks.push(format!("gen_r_{region:x}::window_calls_installed()"));
        }
        writeln!(
            root,
            "\n/// Whether every region making window calls has the window-call table\n/// (with at least one window: none when nothing is summarized).\npub fn window_calls_installed() -> bool {{\n    {}\n}}",
            if checks.is_empty() || entered.is_empty() { "false".to_owned() } else { checks.join(" && ") }
        )
        .unwrap();
        add_installs(&mut root, &installs);
    }
    if used(|o| o.functions && o.function_table) {
        // The lifted functions by index, which every region using the table
        // gets a copy of.
        root.push_str("\nstatic FUNCTION_TABLE: &[WindowFn] = &[\n");
        for &entry in lifted.keys() {
            let crate_id = function_crates
                .get(&entry)
                .copied()
                .unwrap_or(entry >> region_bits);
            writeln!(root, "    gen_r_{crate_id:x}::run_function_{entry:x},").unwrap();
        }
        root.push_str("];\n");
        let mut installs = String::new();
        if used(|o| o.functions && o.function_table && o.regalloc) {
            // Indirect calls from structured functions enter functions by
            // entry (`Core::call_indirect`).
            // ... and resume functions (`regalloc_resume_*`) by their head.
            let mut entries: BTreeMap<u64, u64> = lifted
                .keys()
                .map(|&entry| {
                    (
                        entry,
                        function_crates
                            .get(&entry)
                            .copied()
                            .unwrap_or(entry >> region_bits),
                    )
                })
                .collect();
            for (&head, &crate_id) in &resume_crates {
                entries.entry(head).or_insert(crate_id);
            }
            root.push_str("\nstatic FUNCTION_ENTRIES: &[u64] = &[\n");
            for &entry in entries.keys() {
                writeln!(root, "    {entry:#x},").unwrap();
            }
            root.push_str("];\nstatic ENTRY_FUNCTIONS: &[WindowFn] = &[\n");
            for (&entry, &crate_id) in &entries {
                writeln!(root, "    gen_r_{crate_id:x}::run_function_{entry:x},").unwrap();
            }
            root.push_str("];\n");
            installs.push_str(
                "    echora_guest::install_function_entries(FUNCTION_ENTRIES, ENTRY_FUNCTIONS);\n",
            );
        }
        // Crates of their own (`regalloc_crates`) hold a table copy too.
        let extra: Vec<u64> = crate_ids
            .iter()
            .copied()
            .filter(|id| id >> REGION_CRATE_BITS != 0)
            .collect();
        for region in regions_seen
            .iter()
            .filter(|region| {
                let options = options_of(**region);
                options.functions && options.function_table
            })
            .chain(&extra)
        {
            writeln!(
                installs,
                "    gen_r_{region:x}::install_functions(FUNCTION_TABLE);"
            )
            .unwrap();
        }
        add_installs(&mut root, &installs);
    }
    Ok(root)
}

/// `root` with `installs` (lines of the root's `install`) run after the
/// window table's: a table nobody fills would turn every call through it
/// into an early return, so a root without that line is a bug.
fn add_installs(root: &mut String, installs: &str) {
    let anchor = format!("    echora_guest::install_windows({SPLIT_WINDOW_BITS}, WINDOWS);\n");
    assert!(
        root.contains(&anchor),
        "the root's install has no window table line"
    );
    *root = root.replacen(&anchor, &format!("{anchor}{installs}"), 1);
}

/// `source` without the indentation at the start of its lines. Nobody reads
/// the generated code, and rustc compiles it a fifth faster without: on
/// the aot-tests programs, flat split emission takes 86 s instead of 108.
fn unindent(source: &str) -> String {
    let mut text = String::with_capacity(source.len());
    for line in source.lines() {
        text.push_str(&without_unused_parens(line.trim_start()));
        text.push('\n');
    }
    text
}

/// `line` without the parentheses rustc's `unused_parens` lint flags in
/// generated code: around a whole initializer or assigned value
/// (`= (...);`), a whole call argument (`f((...), ...)`) or a whole block
/// tail (`{ (...) }`), where removing them cannot change the parse. That
/// lint runs even where it is allowed, and for each pair it copies all the
/// source before it, so in a large generated file the pairs cost time
/// quadratic in its size: on the aot-tests programs it was half of
/// rustc's front-end time. Lines with string literals are left alone.
fn without_unused_parens(line: &str) -> std::borrow::Cow<'_, str> {
    if !line.contains('(') || line.contains('"') || line.contains('\'') {
        return std::borrow::Cow::Borrowed(line);
    }
    let bytes = line.as_bytes();
    let before = |at: usize| bytes[..at].iter().rposition(|c| *c != b' ');
    let after = |at: usize| {
        bytes[at + 1..]
            .iter()
            .position(|c| *c != b' ')
            .map(|i| at + 1 + i)
    };
    let mut open: Vec<usize> = Vec::new();
    let mut remove = vec![false; bytes.len()];
    for (at, &c) in bytes.iter().enumerate() {
        match c {
            b'(' => open.push(at),
            b')' => {
                let Some(start) = open.pop() else {
                    return std::borrow::Cow::Borrowed(line);
                };
                let Some(previous) = before(start) else {
                    continue;
                };
                let prev = bytes[previous];
                // A call's or a tuple's parentheses are not grouping.
                if prev.is_ascii_alphanumeric() || matches!(prev, b'_' | b')' | b']' | b'>' | b'!')
                {
                    continue;
                }
                let next = after(at).map(|i| bytes[i]);
                let whole = match prev {
                    // `= (...);`, not `==`, `!=`, `<=` or `>=`.
                    b'=' => {
                        next == Some(b';')
                            && !(previous > 0
                                && matches!(bytes[previous - 1], b'=' | b'!' | b'<' | b'>'))
                    }
                    b'(' | b',' => matches!(next, Some(b',' | b')')),
                    b'{' => next == Some(b'}'),
                    _ => false,
                };
                // Not a tuple: a top-level comma inside means more than one
                // element.
                let tuple = {
                    let mut depth = 0i32;
                    bytes[start + 1..at].iter().any(|c| {
                        match c {
                            b'(' | b'[' | b'{' => depth += 1,
                            b')' | b']' | b'}' => depth -= 1,
                            b',' if depth == 0 => return true,
                            _ => {}
                        }
                        false
                    })
                };
                if whole && !tuple && at > start + 1 {
                    remove[start] = true;
                    remove[at] = true;
                }
            }
            _ => {}
        }
    }
    if !open.is_empty() || !remove.contains(&true) {
        return std::borrow::Cow::Borrowed(line);
    }
    std::borrow::Cow::Owned(
        line.char_indices()
            .filter(|(at, _)| !remove[*at])
            .map(|(_, c)| c)
            .collect(),
    )
}

pub fn emit_rust(translation: &Translation) -> String {
    let mut output = String::from(
        "// Generated from user-provided executable bytes. Keep this file local.\n// Guest opcodes were decoded before Rust compilation.\n#[allow(unused_imports)]\nuse echora_guest::cpu;\nuse echora_guest::{Core, Trap};\n",
    );
    output.push_str(AT_HELPER);
    output.push_str(
        "\n/// Runs translated code from `m.cpu.pc` until it traps or leaves a window.\n#[allow(unused_parens)]\npub fn dispatch(m: &mut Core) -> Result<(), Trap> {\n    loop {\n        match m.cpu.pc {\n",
    );
    if translation.blocks.len() <= MAX_BLOCKS_PER_FUNCTION {
        emit_block_cases(&mut output, &translation.blocks, true);
        output.push_str(
            "            pc => return Err(Trap::MissingBlock { pc }),\n        }\n        m.finish_block()?;\n    }\n}\n",
        );
        return output;
    }

    // Large translations dispatch through one function per fixed 4 KiB guest
    // address window. Window functions are named by address, so adding a
    // block changes only its own window's code: unchanged windows emit
    // byte-identical Rust and incremental rebuilds can reuse them. Blocks are
    // sorted by start, so each window's blocks are contiguous in the list.
    let mut windows: Vec<(u64, &[BasicBlock])> = Vec::new();
    let mut first = 0;
    for index in 1..=translation.blocks.len() {
        let window = translation.blocks[first].start >> WINDOW_BITS;
        if index == translation.blocks.len()
            || translation.blocks[index].start >> WINDOW_BITS != window
        {
            windows.push((window, &translation.blocks[first..index]));
            first = index;
        }
    }
    // The host loop calls `dispatch` again whenever a window returns.
    output.push_str("            pc => match pc >> 12 {\n");
    for (window, _) in &windows {
        writeln!(
            output,
            "                {window:#x} => return run_window_{window:x}(m),"
        )
        .unwrap();
    }
    output.push_str(
        "                _ => return Err(Trap::MissingBlock { pc }),\n            },\n        }\n    }\n}\n",
    );
    for (window, blocks) in &windows {
        writeln!(output, "\n#[inline(never)]\n#[allow(unused_parens)]\nfn run_window_{window:x}(m: &mut Core) -> Result<(), Trap> {{\n    loop {{\n        match m.cpu.pc {{").unwrap();
        emit_block_cases(&mut output, blocks, true);
        // Leaving the window executes no guest instruction; the dispatcher
        // selects the next window or reports an absent target. A hole inside
        // this window still traps immediately here.
        writeln!(
            output,
            "            pc if pc >> 12 != {window:#x} => return Ok(()),"
        )
        .unwrap();
        output.push_str(
            "            pc => return Err(Trap::MissingBlock { pc }),\n        }\n        m.finish_block()?;\n    }\n}\n",
        );
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overwritten_pc_can_skip_a_direct_link_register_write() {
        let before = "m.cpu.pc = 0x100;\n";
        let after = "m.cpu.pc = 0x200;\n";
        let link = "m.cpu.regs[30] = 0x104;\n";
        assert_eq!(
            without_overwritten_pc(&format!("{before}{link}{after}")),
            format!("{link}{after}")
        );
        for assignment in [
            "m.cpu.regs[0] = m.cpu.pc;",
            "m.cpu.regs[n] = 0x104;",
            "m.cpu.regs[99] = 0x104;",
        ] {
            let text = format!("{before}{assignment}\n{after}");
            assert_eq!(without_overwritten_pc(&text), text);
        }
    }

    #[test]
    fn direct_call_regs_only_bypasses_gprs_in_calling_windows() {
        let body = "m.cpu.regs[10] = m.cpu.regs[1];\nm.cpu.sp = m.cpu.regs[10];\n";
        assert!(
            RegisterLocals::for_window(body, true)
                .rewrite(body)
                .contains("r.x10 = r.x1")
        );
        for call in ["m.call(0x1000)", "m.call_indirect(0x1000, &CALL_SITE)"] {
            let cases = format!("{body}if let Err(trap) = {call} {{ return Err(trap); }}\n");
            let direct = RegisterLocals::for_window(&cases, true);
            assert!(!direct.load().contains("m.cpu.regs"));
            assert!(!direct.store().contains("m.cpu.regs"));
            let text = direct.rewrite(&cases);
            assert!(text.contains("m.cpu.regs[10] = m.cpu.regs[1]"));
            assert!(text.contains("r.sp = m.cpu.regs[10]"));
            assert!(!text.contains("r.x"));
            assert!(
                RegisterLocals::for_window(&cases, false)
                    .rewrite(&cases)
                    .contains("r.x10 = r.x1")
            );
        }
    }

    #[test]
    fn localize_registers_matches_whole_register_indices() {
        let used = BTreeSet::from([1, 10, 27]);
        let input = "m.cpu.regs[1] = m.cpu.regs[10] + x[27] + m.cpu.regs[11] + r.x2 + x[01];";
        let expected = "r.x1 = r.x10 + r.x27 + x[11] + r.x2 + x[01];";
        assert_eq!(localize_registers(input, &used), expected);
    }

    /// Expected text written with the Cpu::read_reg/write_reg helper calls,
    /// in the form the generator emits after resolving them statically.
    fn resolved(text: &str) -> String {
        let mut text = text.to_string();
        while let Some(start) = text.find("m.cpu.read_reg(") {
            let end = start + text[start..].find(')').unwrap();
            let args: Vec<&str> = text[start + 15..end].split(", ").collect();
            let (index, bits, sp): (u8, u8, bool) = (
                args[0].parse().unwrap(),
                args[1].parse().unwrap(),
                args[2] == "true",
            );
            let replacement = reg(index, bits, sp);
            text.replace_range(start..=end, &replacement);
        }
        while let Some(start) = text.find("m.cpu.write_reg(") {
            let mut depth = 1;
            let mut end = start + 16;
            for (offset, c) in text[start + 16..].char_indices() {
                match c {
                    '(' => depth += 1,
                    ')' => depth -= 1,
                    _ => {}
                }
                if depth == 0 {
                    end = start + 16 + offset;
                    break;
                }
            }
            let args: Vec<String> = text[start + 16..end]
                .splitn(4, ", ")
                .map(str::to_string)
                .collect();
            let mut line = String::new();
            put(
                &mut line,
                args[0].parse().unwrap(),
                args[1].parse().unwrap(),
                args[2] == "true",
                &args[3],
            );
            let replacement = line.trim().trim_end_matches(';').to_string();
            text.replace_range(start..=end, &replacement);
        }
        text
    }

    /// Guest instructions charged by the emitted per-block accounting.
    fn charged(output: &str) -> usize {
        output
            .split("m.tick_block_at(")
            .skip(1)
            .map(|rest| {
                let arguments = &rest[..rest.find(')').unwrap()];
                arguments
                    .rsplit(", ")
                    .next()
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
            })
            .sum()
    }
    fn region(words: &[u32]) -> CodeRegion {
        CodeRegion {
            name: "synthetic".into(),
            base: 0x1000,
            bytes: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn split_root_uses_an_index_only_when_the_windows_are_dense() {
        let first = region(&[0xd65f_03c0]); // RET
        for (base, dense) in [(0x1800, true), (0x1_0000_0000, false)] {
            let second = CodeRegion {
                base,
                ..first.clone()
            };
            let translation = discover(&[first.clone(), second], &[first.base, base], 2).unwrap();
            let (root, _) = emit_rust_split(&translation, 16);
            assert_eq!(root.contains("DENSE.get_or_init"), dense);
            assert_ne!(root.contains("WINDOWS.binary_search_by_key"), dense);
            assert_eq!(root.matches("::run_window_").count(), 2);
            assert!(root.contains("Err(Trap::MissingBlock { pc })"));
        }
    }

    #[test]
    fn the_helper_report_counts_helper_calls_by_form() {
        // FRINTM V1.2S (a helper call), FADD V3.4S (inlined), SVC.
        let translation = discover(
            &[region(&[0x0e21_9801, 0x4e21_d403, 0xd400_00e1])],
            &[0x1000],
            4,
        )
        .unwrap();
        let options = EmitOptions {
            inline_vector: true,
            ..EmitOptions::default()
        };
        let report = helper_report(&translation, 16, options, options, &BTreeSet::new(), None);
        assert!(report.starts_with("helper calls: 1 of 2 "), "{report}");
        assert!(report.contains("vec_fp_unary  VecFpUnary { op: Round(Minus), size: S, q: false, scalar: false, fbits: 0 }"), "{report}");
        assert!(!report.contains("VecFp { op: Add"), "{report}");
        // Without inline_vector both call their helpers.
        let report = helper_report(
            &translation,
            16,
            EmitOptions::default(),
            EmitOptions::default(),
            &BTreeSet::new(),
            None,
        );
        assert!(report.starts_with("helper calls: 2 of 2 "), "{report}");
        // LDP Q0, Q1, [X2]: the CPU's own pair load, unless direct_q_pairs.
        let translation = discover(&[region(&[0xad40_0440, 0xd400_00e1])], &[0x1000], 4).unwrap();

        let report = helper_report(&translation, 16, options, options, &BTreeSet::new(), None);
        assert!(report.contains("load_q_pair"), "{report}");
        let direct = EmitOptions {
            direct_q_pairs: true,
            ..options
        };
        let report = helper_report(&translation, 16, direct, direct, &BTreeSet::new(), None);
        assert!(report.starts_with("helper calls: 0 of 1 "), "{report}");
    }

    #[test]
    fn physical_counter_read_samples_once_after_tick_and_preserves_fallthrough() {
        for rt in [0u8, 1, 17, 30, 31] {
            let word = 0xd53b_e020 | u32::from(rt);
            let translation = discover(&[region(&[word, 0xd400_00e1])], &[0x1000], 2).unwrap();
            assert_eq!(translation.report().unsupported_instructions, 0);
            let output = emit_rust(&translation);
            // The block's first instruction runs with the PC its arm tested.
            assert!(!output.contains("m.cpu.pc = 0x1000;"));
            let current_pc = output.find("0x1000 => {").unwrap();
            let tick = output.find("m.tick_block_at(").unwrap();
            let sample = output
                .find("let counter = m.physical_counter_ticks();")
                .unwrap();
            let commit = output
                .find(&resolved(&format!(
                    "m.cpu.write_reg({rt}, 64, false, counter);"
                )))
                .unwrap();
            let next_pc = output.find(".at(m, 0x1004)").unwrap();
            assert!(current_pc < tick && tick < sample && sample < commit && commit < next_pc);
            assert_eq!(output.matches("m.physical_counter_ticks()").count(), 1);
            let write = resolved(&format!("m.cpu.write_reg({rt}, 64, false, counter);"));
            assert_eq!(output.matches(write.as_str()).count(), 1);
            assert_eq!(output.matches("m.cpu.regs[").count(), usize::from(rt != 31));
            assert_eq!(charged(&output), 2);
            assert!(!output.contains("m.cpu.nzcv"));
            assert!(!output.contains("m.cpu.sp"));
            assert!(!output.contains("aarch64::decode"));
        }
    }

    #[test]
    fn spin_waits_hint_the_scheduler() {
        // YIELD, WFE, then CAS W1, W1, [X0] (a swap that cannot change memory).
        let words = [0xd503_203f, 0xd503_205f, 0x88a1_7c01, 0xd400_00e1];
        let translation = discover(&[region(&words)], &[0x1000], 4).unwrap();
        let output = emit_rust(&translation);
        assert_eq!(output.matches("m.spin_hint();").count(), 3);
        assert!(output.contains("if expected == desired { m.spin_hint(); }"));
    }

    #[test]
    fn cas_emits_static_captured_operands_and_commits_result_after_memory_success() {
        for (word, rs, rt, rn, bytes, bits, acquire, release) in [
            (0x88e8_7c14, 8, 20, 0, 4, 32, true, false),
            (0x08e1_fc02, 1, 2, 0, 1, 32, true, true),
            (0x48a1_fc02, 1, 2, 0, 2, 32, false, true),
            (0xc8a0_7c01, 0, 1, 0, 8, 64, false, false),
            (0x88a1_ffff, 1, 31, 31, 4, 32, false, true),
        ] {
            let translation = discover(&[region(&[word, 0xd400_00e1])], &[0x1000], 2).unwrap();
            assert_eq!(translation.report().unsupported_instructions, 0);
            let output = emit_rust(&translation);
            let base = output
                .find(&resolved(&format!(
                    "let base = m.cpu.read_reg({rn}, 64, true)"
                )))
                .unwrap();
            let expected = output
                .find(&resolved(&format!(
                    "let expected = m.cpu.read_reg({rs}, {bits}, false)"
                )))
                .unwrap();
            let desired = output
                .find(&resolved(&format!(
                    "let desired = m.cpu.read_reg({rt}, {bits}, false)"
                )))
                .unwrap();
            let access = output.find(&format!("let observed = m.memory.compare_exchange_single_thread(address, {bytes}, expected, desired, {acquire}, {release})?;")).unwrap();
            let commit = output
                .find(&resolved(&format!(
                    "m.cpu.write_reg({rs}, {bits}, false, observed)"
                )))
                .unwrap();
            assert!(base < expected && expected < desired && desired < access && access < commit);
            if rn == 31 {
                assert!(output.contains("if base & 15 != 0"));
            }
            assert!(!output.contains("aarch64::decode"));
            assert_eq!(charged(&output), 2);
        }
    }

    #[test]
    fn ldadd_captures_operands_before_rmw_and_suppresses_acquire_only_for_rt31() {
        for (word, rs, rt, rn, bytes, bits, acquire, release) in [
            (0x3821_0002, 1, 2, 0, 1, 32, false, false),
            (0x78a1_0002, 1, 2, 0, 2, 32, true, false),
            (0xb8e8_0008, 8, 8, 0, 4, 32, true, true),
            (0xf861_0002, 1, 2, 0, 8, 64, false, true),
            (0xf821_0000, 1, 0, 0, 8, 64, false, false),
            (0xf820_0002, 0, 2, 0, 8, 64, false, false),
            (0xf8ff_03e2, 31, 2, 31, 8, 64, true, true),
            (0xf8e1_03ff, 1, 31, 31, 8, 64, false, true),
        ] {
            let translation = discover(&[region(&[word, 0xd400_00e1])], &[0x1000], 2).unwrap();
            assert_eq!(translation.report().unsupported_instructions, 0);
            let output = emit_rust(&translation);
            let base = output
                .find(&resolved(&format!(
                    "let base = m.cpu.read_reg({rn}, 64, true)"
                )))
                .unwrap();
            let source = output
                .find(&resolved(&format!(
                    "let addend = m.cpu.read_reg({rs}, {bits}, false)"
                )))
                .unwrap();
            let access = output.find(&format!("let observed = m.memory.fetch_add_single_thread(address, {bytes}, addend, {acquire}, {release})?;")).unwrap();
            let commit = output
                .find(&resolved(&format!(
                    "m.cpu.write_reg({rt}, {bits}, false, observed)"
                )))
                .unwrap();
            assert!(base < source && source < access && access < commit);
            if rn == 31 {
                assert!(output.contains("if base & 15 != 0"));
            }
            assert!(!output.contains("m.cpu.nzcv"));
            assert!(!output.contains("aarch64::decode"));
            assert_eq!(charged(&output), 2);
        }
    }

    #[test]
    fn ldapr_captures_base_and_commits_only_after_ordered_read_success() {
        for (word, rt, rn, bytes, bits) in [
            (0x38bf_c108, 8, 8, 1, 32),
            (0x78bf_c002, 2, 0, 2, 32),
            (0xb8bf_c01f, 31, 0, 4, 32),
            (0xf8bf_c3e2, 2, 31, 8, 64),
        ] {
            let translation = discover(&[region(&[word, 0xd400_00e1])], &[0x1000], 2).unwrap();
            assert_eq!(translation.report().unsupported_instructions, 0);
            let output = emit_rust(&translation);
            let base = output
                .find(&resolved(&format!(
                    "let base = m.cpu.read_reg({rn}, 64, true)"
                )))
                .unwrap();
            let access = output
                .find(&format!(
                    "let loaded = m.memory.load_acquire_rcpc_single_thread(address, {bytes})?;"
                ))
                .unwrap();
            let commit = output
                .find(&resolved(&format!(
                    "m.cpu.write_reg({rt}, {bits}, false, loaded)"
                )))
                .unwrap();
            assert!(base < access && access < commit);
            if rn == 31 {
                assert!(output.contains("if base & 15 != 0"));
            }
            assert!(!output.contains("aarch64::decode"));
            assert_eq!(charged(&output), 2);
        }
    }

    #[test]
    fn ldar_uses_rcsc_helper_and_commits_only_after_successful_read() {
        for (word, rt, rn, bytes, bits) in [
            (0x08df_fc63, 3, 3, 1, 32),
            (0x48df_fc25, 5, 1, 2, 32),
            (0x88df_fc3f, 31, 1, 4, 32),
            (0xc8df_fd00, 0, 8, 8, 64),
            (0xc8df_ffe5, 5, 31, 8, 64),
        ] {
            let translation = discover(&[region(&[word, 0xd400_00e1])], &[0x1000], 2).unwrap();
            assert_eq!(translation.report().unsupported_instructions, 0);
            let output = emit_rust(&translation);
            let base = output
                .find(&resolved(&format!(
                    "let base = m.cpu.read_reg({rn}, 64, true)"
                )))
                .unwrap();
            let access = output
                .find(&format!(
                    "let loaded = m.memory.load_acquire_rcsc_single_thread(address, {bytes})?;"
                ))
                .unwrap();
            let commit = output
                .find(&resolved(&format!(
                    "m.cpu.write_reg({rt}, {bits}, false, loaded)"
                )))
                .unwrap();
            assert!(base < access && access < commit);
            if rn == 31 {
                assert!(output.contains("if base & 15 != 0"));
            }
            assert!(!output.contains("load_acquire_rcpc_single_thread"));
            assert!(!output.contains("m.cpu.nzcv"));
            assert!(!output.contains("aarch64::decode"));
            assert_eq!(charged(&output), 2);
        }
    }

    #[test]
    fn stlr_captures_base_and_value_without_register_or_flag_writeback() {
        for (word, rt, rn, bytes, bits) in [
            (0x089f_fc15, 21, 0, 1, 32),
            (0x489f_fc02, 2, 0, 2, 32),
            (0x889f_fc02, 2, 0, 4, 32),
            (0xc89f_fc00, 0, 0, 8, 64),
            (0xc89f_ffff, 31, 31, 8, 64),
        ] {
            let translation = discover(&[region(&[word, 0xd400_00e1])], &[0x1000], 2).unwrap();
            assert_eq!(translation.report().unsupported_instructions, 0);
            let output = emit_rust(&translation);
            let base = output
                .find(&resolved(&format!(
                    "let base = m.cpu.read_reg({rn}, 64, true)"
                )))
                .unwrap();
            let source = output
                .find(&resolved(&format!(
                    "let value = m.cpu.read_reg({rt}, {bits}, false)"
                )))
                .unwrap();
            let store = output
                .find(&format!(
                    "m.memory.store_release_single_thread(address, {bytes}, value)?;"
                ))
                .unwrap();
            assert!(base < source && source < store);
            if rn == 31 {
                assert!(output.contains("if base & 15 != 0"));
            }
            assert!(!output.contains("] = ") && !output.contains("m.cpu.sp = "));
            assert!(!output.contains("m.cpu.nzcv"));
            assert!(!output.contains("aarch64::decode"));
            assert_eq!(charged(&output), 2);
        }
    }

    #[test]
    fn large_translations_shard_by_address_window_without_extra_guest_ticks() {
        // 1025 one-instruction blocks span windows 0x1 (0x1000..0x1fff) and 0x2.
        let count = 1025;
        let mut words = vec![0xd503_201f; count];
        // The call and return cross the window boundary.
        words[0] = 0x9400_0000 | 1024;
        words[1024] = 0xd65f_03c0;
        let entries: Vec<_> = (0..count).map(|index| 0x1000 + index as u64 * 4).collect();
        let translation = discover(&[region(&words)], &entries, count).unwrap();
        let output = emit_rust(&translation);
        assert_eq!(translation.blocks.len(), count);
        // The two windows and the cold trap helper (`AT_HELPER`).
        assert_eq!(output.matches("#[inline(never)]").count(), 3);
        assert_eq!(output.matches("fn run_window_").count(), 2);
        assert!(output.contains("0x1 => return run_window_1(m),"));
        assert!(output.contains("0x2 => return run_window_2(m),"));
        assert!(output.contains("pc if pc >> 12 != 0x1 => return Ok(())"));
        assert_eq!(charged(&output), count);
        let windows: Vec<_> = output.split("fn run_window_").skip(1).collect();
        assert_eq!(
            windows.iter().map(|text| charged(text)).collect::<Vec<_>>(),
            vec![1024, 1]
        );
        assert!(windows[0].contains(&resolved("m.cpu.write_reg(30, 64, false, 0x1004)")));
        assert!(windows[0].contains("m.cpu.pc = 0x2000;"));
        assert!(windows[1].contains(&resolved("let target = m.cpu.read_reg(30, 64, false)")));
        // One absent-target arm per window plus the outer dispatcher's.
        assert_eq!(
            output
                .matches("return Err(Trap::MissingBlock { pc })")
                .count(),
            3
        );
    }

    #[test]
    fn small_translations_keep_direct_dispatch_and_windows_do_not_fill_holes() {
        let small = discover(&[region(&[0xd65f_03c0])], &[0x1000], 1).unwrap();
        assert!(!emit_rust(&small).contains("run_window_"));
        let count = MAX_BLOCKS_PER_FUNCTION + 1;
        let mut words = vec![0; count * 2];
        let entries: Vec<_> = (0..count)
            .map(|index| {
                words[index * 2] = 0x1400_0000; // Each known instruction branches to itself.
                0x1000 + index as u64 * 8
            })
            .collect();
        let translation = discover(&[region(&words)], &entries, count).unwrap();
        let output = emit_rust(&translation);
        assert!(output.contains("0x1 => return run_window_1(m),"));
        assert!(!output.contains("0x1004 => {"));
        let window = output.split("fn run_window_1").nth(1).unwrap();
        assert!(window.contains("pc if pc >> 12 != 0x1 => return Ok(())"));
        assert!(window.contains("pc => return Err(Trap::MissingBlock { pc })"));
    }

    #[test]
    fn split_windows_check_the_host_boundary_after_every_block() {
        // A self-loop stays inside one window; without the boundary check it
        // would never return to the host scheduler.
        let translation = discover(&[region(&[0x1400_0000])], &[0x1000], 1).unwrap();
        let (_, regions) = emit_rust_split(&translation, SPLIT_WINDOW_BITS);
        assert_eq!(regions.len(), 1);
        let window = regions[0].1.split("fn run_window_").nth(1).unwrap();
        assert!(window.contains(
            "}\nm.cpu.pc = next_pc;\nm.finish_block()?;\n}\n}\nlet result = body(m, &mut r);\n"
        ));
        // The loop's successor is a local constant the host compiler sees.
        assert!(window.contains("match next_pc {"));
        assert!(window.contains("next_pc = 0x1000;"));
    }

    #[test]
    fn split_windows_keep_guest_registers_in_locals() {
        // ADD X1, X1, #1; BL +8: X1 lives in a local, stored before the
        // direct call and reloaded after it, and stored when the window
        // returns.
        let translation =
            discover(&[region(&[0x9100_0421, 0x9400_0002, 0, 0])], &[0x1000], 4).unwrap();
        let (_, regions) = emit_rust_split(&translation, SPLIT_WINDOW_BITS);
        let window = regions[0].1.split("fn run_window_").nth(1).unwrap();
        assert!(window.contains("let mut r = R { x1: m.cpu.regs[1], "));
        assert!(window.contains("x1 = (x1).wrapping_add(") || window.contains("x1 = "));
        assert!(!window.contains("match m.cpu.pc {\n") || window.contains("m.cpu.regs[1] = r.x1;"));
        let call = window.find("let called = m.call(0x1008);").unwrap();
        let stored = window[..call].rfind("m.cpu.regs[1] = r.x1;").unwrap();
        assert!(window[call..].find("r.x1 = m.cpu.regs[1];").unwrap() > 0);
        assert!(stored < call);
        assert!(window.ends_with(
            "m.cpu.regs[1] = r.x1;\nm.cpu.regs[30] = r.x30;\nm.cpu.nzcv = r.fl.nzcv;\nresult\n}\n"
        ));
    }

    #[test]
    fn split_windows_keep_flags_in_a_local() {
        // CMP X1, #1; B.EQ +8; BL +8: the compare and the branch use the
        // local, which the direct call and the return see.
        let translation = discover(
            &[region(&[0xf100_043f, 0x5400_0040, 0x9400_0002, 0, 0])],
            &[0x1000],
            4,
        )
        .unwrap();
        let (_, regions) = emit_rust_split(&translation, SPLIT_WINDOW_BITS);
        let window = regions[0].1.split("fn run_window_").nth(1).unwrap();
        assert!(window.contains("fl: cpu::Flags { nzcv: m.cpu.nzcv }, };\n"));
        assert!(window.contains("#[inline(always)]\nfn body(m: &mut Machine, r: &mut R)"));
        assert!(window.contains("r.fl.add_sub("));
        assert!(window.contains("r.fl.condition(0)"));
        assert!(!window.contains("m.cpu.add_sub(") && !window.contains("m.cpu.condition("));
        let call = window.find("let called = m.call(").unwrap();
        assert!(window[..call].rfind("m.cpu.nzcv = r.fl.nzcv;").is_some());
        assert!(window[call..].contains("r.fl.nzcv = m.cpu.nzcv;"));
        assert!(window.ends_with("m.cpu.nzcv = r.fl.nzcv;\nresult\n}\n"));
    }

    #[test]
    fn forward_dispatch_keeps_one_copy_of_the_join_and_checks_each_exit() {
        // CBZ to the second ADD. Both paths reach the RET at 0x1010.
        let translation = discover(
            &[region(&[
                0xb400_0060,
                0x9100_0421,
                0x1400_0002,
                0x9100_0442,
                0xd65f_03c0,
            ])],
            &[0x1000],
            8,
        )
        .unwrap();
        let options = EmitOptions {
            forward_dispatch: true,
            ..Default::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, SPLIT_WINDOW_BITS, options);
        let window = regions[0].1.split("fn run_window_").nth(1).unwrap();
        assert!(window.contains("0x1010 => break 'arm0x1010,"));
        assert_eq!(window.matches("m.tick_block_at(0x1010, 1)?;").count(), 1);
        assert_eq!(
            window
                .matches("m.cpu.pc = next_pc;\nm.finish_block()?;")
                .count(),
            2
        );
        assert!(window.contains("if next_pc == 0x1010 { break 'arm0x1010; }"));
        assert!(window.contains("pc => return Err(Trap::MissingBlock { pc })"));
        assert!(!window.contains("if next_pc == 0x1000"));
    }

    #[test]
    fn forward_dispatch_publishes_local_steps_on_every_exit() {
        let translation = discover(
            &[region(&[0x9400_0002, 0x17ff_ffff, 0xd65f_03c0])],
            &[0x1000],
            3,
        )
        .unwrap();
        let options = EmitOptions {
            split_ticks: true,
            steps_local: true,
            forward_dispatch: true,
            direct_call_regs: true,
            ..Default::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, SPLIT_WINDOW_BITS, options);
        let window = regions[0].1.split("fn run_window_").nth(1).unwrap();
        assert!(window.contains("if next_pc == 0x1004 { break 'arm0x1004; }"));
        assert!(window.contains("let result = body(m, &mut r, &mut st);\nm.steps = st;"));
    }

    #[test]
    fn forward_dispatch_guards_returns_and_leaves_loop_edges_to_dispatch() {
        // BL to 0x1008, B back to the call, RET.
        let translation = discover(
            &[region(&[0x9400_0002, 0x17ff_ffff, 0xd65f_03c0])],
            &[0x1000],
            3,
        )
        .unwrap();
        let options = EmitOptions {
            forward_dispatch: true,
            direct_call_regs: true,
            ..Default::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, SPLIT_WINDOW_BITS, options);
        let window = regions[0].1.split("fn run_window_").nth(1).unwrap();
        assert!(window.contains("let called = m.call(0x1004);"));
        assert!(window.contains("if next_pc == 0x1004 { break 'arm0x1004; }"));
        assert!(!window.contains("if next_pc == 0x1000"));
        assert!(window.contains("continue 'dispatch;"));
    }

    #[test]
    fn split_windows_inline_single_predecessor_blocks() {
        // CBZ X0, +0xc; ADD X1, X1, #1; B +8; ADD X2, X2, #1; RET: both arms
        // of the CBZ have it as their only predecessor and run inside its
        // arm; the join at 0x1010 (two predecessors) keeps its own arm.
        let translation = discover(
            &[region(&[
                0xb400_0060,
                0x9100_0421,
                0x1400_0002,
                0x9100_0442,
                0xd65f_03c0,
            ])],
            &[0x1000],
            8,
        )
        .unwrap();
        let inlined = inlined_blocks(&translation);
        assert_eq!(inlined, BTreeSet::from([0x1004, 0x100c]));
        let (_, regions) = emit_rust_split(&translation, SPLIT_WINDOW_BITS);
        let window = regions[0].1.split("fn run_window_").nth(1).unwrap();
        assert!(window.contains("0x1000 => {") && window.contains("0x1010 => {"));
        assert!(!window.contains("0x1004 => {") && !window.contains("0x100c => {"));
        assert!(window.contains("m.cpu.pc = 0x1004;") && window.contains("m.cpu.pc = 0x100c;"));
        // Inlined blocks never take a host boundary (nothing resumes
        // there); the join, which has its own arm, can.
        assert!(window.contains("m.tick_inline_block_at(0x1004, 2)?;"));
        assert!(window.contains("m.tick_block_at(0x1010, 1)?;"));
        assert_eq!(window.matches("next_pc = 0x1010;").count(), 2);
        assert!(!window.contains("next_pc = if"));
    }

    #[test]
    fn split_windows_hint_at_spin_loop_heads() {
        // LDR W8, [X0]; CBZ W8, -4; RET: a poll only another thread can end.
        let translation = discover(
            &[region(&[0xb940_0008, 0x34ff_ffe8, 0xd65f_03c0])],
            &[0x1000],
            8,
        )
        .unwrap();
        let (_, regions) = emit_rust_split(&translation, SPLIT_WINDOW_BITS);
        let window = regions[0].1.split("fn run_window_").nth(1).unwrap();
        assert!(window.contains("0x1000 => {\nm.spin_hint();\n"));
        assert_eq!(window.matches("m.spin_hint();").count(), 1);
    }

    #[test]
    fn split_windows_keep_arms_for_call_targets() {
        // BL +0xc; B +8; RET; RET: 0x100c is both the call's target and the
        // B's only constant successor; the call enters it from the
        // dispatcher, so it keeps an arm.
        let translation = discover(
            &[region(&[
                0x9400_0003,
                0x1400_0002,
                0xd65f_03c0,
                0xd65f_03c0,
            ])],
            &[0x1000],
            8,
        )
        .unwrap();
        assert!(!inlined_blocks(&translation).contains(&0x100c));
    }

    /// Where two options take the same thing, the emission with both is
    /// the winner's alone, and the loser alone changes it (so the
    /// comparison sees something): deferred charges turn the step-count
    /// local off, and a BL to a lifted function calls it whatever
    /// `direct_calls` says.
    #[test]
    fn overlapping_options_emit_the_winners_code() {
        let emit = |translation: &Translation, options: EmitOptions| {
            let (root, regions) = emit_rust_split_with(translation, 16, options);
            let mut text = root;
            for (_, source) in regions {
                text.push_str(&source);
            }
            text
        };
        let base = EmitOptions {
            split_ticks: true,
            untagged_blocks: true,
            ..EmitOptions::default()
        };
        // ADD X0, X0, #1; SUBS X1, X1, #1; B.NE -8; BL +12; SVC; (pad);
        // ADD X2, X2, #1; RET.
        let translation = discover(
            &[region(&[
                0x9100_0400,
                0xf100_0421,
                0x54ff_ffc1,
                0x9400_0003,
                0xd400_00e1,
                0xd503_201f,
                0x9100_0442,
                0xd65f_03c0,
            ])],
            &[0x1000],
            16,
        )
        .unwrap();
        let deferred = EmitOptions {
            deferred_charges: true,
            ..base
        };
        let steps_local = EmitOptions {
            steps_local: true,
            ..base
        };
        assert_ne!(emit(&translation, steps_local), emit(&translation, base));
        assert_eq!(
            emit(
                &translation,
                EmitOptions {
                    steps_local: true,
                    ..deferred
                }
            ),
            emit(&translation, deferred)
        );
        let functions = EmitOptions {
            functions: true,
            ..base
        };
        let direct = EmitOptions {
            direct_calls: true,
            ..base
        };
        assert!(emit(&translation, direct).contains("m.call_window(0x1010, run_window_"));
        let both = emit(
            &translation,
            EmitOptions {
                direct_calls: true,
                ..functions
            },
        );
        assert!(
            both.contains("m.call_window(0x1010, run_function_1018)"),
            "{both}"
        );
        assert_eq!(both, emit(&translation, functions));
        // Window calls give way to lifted functions; with direct calls, a
        // BL to a summarized target is a window call.
        let window_calls = EmitOptions {
            window_calls: true,
            ..base
        };
        assert_ne!(emit(&translation, window_calls), emit(&translation, base));
        assert_eq!(
            emit(
                &translation,
                EmitOptions {
                    window_calls: true,
                    ..functions
                }
            ),
            emit(&translation, functions)
        );
        assert_eq!(
            emit(
                &translation,
                EmitOptions {
                    direct_calls: true,
                    ..window_calls
                }
            ),
            emit(&translation, window_calls)
        );
        // Long windows give way to lifted functions and deferred charges
        // (on a loop across a window edge, which they change).
        let (crossing, _) = crossing_function();
        let long = EmitOptions {
            long_windows: true,
            ..base
        };
        assert_ne!(emit(&crossing, long), emit(&crossing, base));
        for winner in [functions, deferred] {
            assert_eq!(
                emit(
                    &crossing,
                    EmitOptions {
                        long_windows: true,
                        ..winner
                    }
                ),
                emit(&crossing, winner)
            );
        }
    }

    #[test]
    fn cold_fp_exact_moves_the_exact_paths_out_of_line() {
        // A float run of eight FMUL S2, S0, S1 between NOPs, an FADD S2,
        // S2, S3, an FCMP S0, S1 and an FMADD S0, S1, S2, S3; SVC.
        let mut words = vec![0xd503_201f];
        words.extend([0x1e21_0802; 8]);
        words.extend([
            0xd503_201f,
            0x1e23_2842,
            0x1e21_2000,
            0x1f02_0c20,
            0xd400_00e1,
        ]);
        let translation = discover(&[region(&words)], &[0x1000], 32).unwrap();
        let emit = |cold_fp_exact| {
            let options = EmitOptions {
                inline_vector: true,
                float_runs: true,
                split_ticks: true,
                cold_fp_exact,
                ..EmitOptions::default()
            };
            let (_, regions) = emit_rust_split_with(&translation, 16, options);
            regions
                .into_iter()
                .map(|(_, source)| source)
                .collect::<String>()
        };
        let (plain, cold) = (emit(false), emit(true));
        for name in ["fp_binary", "fp_ternary", "fp_compare"] {
            let direct = format!("echora_guest::simd::{name}(&mut m.cpu");
            assert!(plain.contains(&direct), "{name}");
            assert!(!cold.contains(&direct), "{name}");
            assert_eq!(
                cold.matches(&format!("fn cold_{name}(")).count(),
                1,
                "{name}: one wrapper per region"
            );
            assert_eq!(
                cold.matches(&format!("cold_{name}(&mut m.cpu")).count(),
                plain.matches(&direct).count(),
                "{name}: every call through it"
            );
        }
        assert!(cold.contains("if !committed { core::hint::cold_path();"));
        assert!(!plain.contains("cold_path") && !plain.contains("fn cold_"));
        // Nothing else changes.
        let undone = COLD_FP_HELPERS.iter().fold(
            cold.replace(" core::hint::cold_path();", ""),
            |text, (name, _, _)| {
                text.replace(
                    &format!("cold_{name}("),
                    &format!("echora_guest::simd::{name}("),
                )
            },
        );
        let without_wrappers: String = undone
            .lines()
            .filter(|line| {
                !line.contains("out of the hot code (`EmitOptions::cold_fp_exact`)")
                    && *line != "#[cold]"
                    && *line != "#[inline(never)]"
                    && !line.starts_with("fn echora_guest::simd::")
            })
            .map(|line| format!("{line}\n"))
            .collect();
        let plain_lines: String = plain
            .lines()
            .filter(|line| *line != "#[cold]" && *line != "#[inline(never)]")
            .map(|line| format!("{line}\n"))
            .collect();
        assert_eq!(without_wrappers, plain_lines);
    }

    #[test]
    fn float_runs_hold_only_loads_between_their_operations() {
        // NOP; LDR S0, [X1]; LDR S1, [X1, #4]; four FMUL S2, S0, S1;
        // LDR S3, [X1, #8]; four FADD S2, S2, S3; LDR S4, [X1, #12]; SVC.
        let mut words = vec![0xd503_201f, 0xbd40_0020, 0xbd40_0421];
        words.extend([0x1e21_0802; 4]);
        words.push(0xbd40_0823);
        words.extend([0x1e23_2842; 4]);
        words.extend([0xbd40_0c24, 0xd400_00e1]);
        let translation = discover(&[region(&words)], &[0x1000], 32).unwrap();
        let block = &translation.blocks[0];
        assert_eq!(block.instructions.len(), words.len());
        // The leading and trailing loads stay outside; the one between
        // operations is held.
        assert_eq!(float_runs_in(block, true), [(3, 12)]);
        // Without loads, no eight consecutive operations.
        assert!(float_runs_in(block, false).is_empty());
    }

    #[test]
    fn split_windows_keep_arms_after_calls() {
        // BL +8; ADD X1, X1, #1; RET: the block after the call is where the
        // callee's return resumes, so it keeps an arm.
        let translation = discover(
            &[region(&[0x9400_0002, 0x9100_0421, 0xd65f_03c0])],
            &[0x1000],
            8,
        )
        .unwrap();
        assert!(!inlined_blocks(&translation).contains(&0x1004));
    }

    #[test]
    fn written_register_agrees_with_the_decoders_writes() {
        // The jump-table walk classifies raw words with written_register;
        // the decoder and defuse are tested against the Arm reference.
        // Every register it reports must be one the instruction writes.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32
        };
        let mut problems = Vec::new();
        let mut checked = 0;
        for round in 0..400_000 {
            let word = match round % 4 {
                // Loads and stores, data processing, branches and system.
                0 => (next() & !0x0a00_0000) | 0x0800_0000,
                1 => (next() & !0x0e00_0000) | 0x1000_0000 | (next() & 0x0200_0000) << 2,
                2 => (next() & !0x0e00_0000) | 0x0a00_0000,
                _ => next(),
            };
            let instruction = crate::aarch64::decode(word, 0x1000);
            if matches!(
                instruction,
                Instruction::Unsupported | Instruction::Undefined
            ) {
                continue;
            }
            checked += 1;
            let writes = crate::defuse::effects(&instruction).writes.gpr;
            let reported = written_register(word);
            // Only false writes matter: one makes the walk stop or give up
            // and lose a table, while a missed write at worst lets it use
            // a stale definition, which only adds roots.
            let wrong = matches!(reported, Some(register) if register < 31 && writes & (1 << register) == 0);
            if wrong && problems.len() < 20 {
                problems.push(format!(
                    "{word:#010x} {instruction:?}: reported {reported:?}, writes {writes:#x}"
                ));
            }
        }
        assert!(checked > 100_000, "{checked}");
        assert!(problems.is_empty(), "{}", problems.join("\n"));
    }

    #[test]
    fn unused_parens_go_only_where_the_parse_stays_the_same() {
        let cases = [
            (
                "let lhs = (r.x1 & 0xffffffff);",
                "let lhs = r.x1 & 0xffffffff;",
            ),
            ("let value = (lhs) | (rhs);", "let value = (lhs) | (rhs);"),
            (
                "r.x8 = (u64::from(f(((r.x15 & 0xffffffff)) as u32, (r.x1 & 0xff), 2))) & 0xffffffff;",
                "r.x8 = (u64::from(f((r.x15 & 0xffffffff) as u32, r.x1 & 0xff, 2))) & 0xffffffff;",
            ),
            (
                "let value = if c { (r.x1 & 0xff) } else { !(r.x2 & 0xff) };",
                "let value = if c { r.x1 & 0xff } else { !(r.x2 & 0xff) };",
            ),
            ("let same = (a == b);", "let same = a == b;"),
            ("if x == (a) { y }", "if x == (a) { y }"),
            ("let pair = (a, b);", "let pair = (a, b);"),
            ("f(-(a), (b));", "f(-(a), b);"),
            (
                "let m = format!(\"({})\", (a));",
                "let m = format!(\"({})\", (a));",
            ),
        ];
        for (line, expected) in cases {
            assert_eq!(without_unused_parens(line), expected, "{line}");
        }
    }

    #[test]
    fn q_pair_emission_commits_writeback_after_successful_whole_pair_access() {
        let translation = discover(
            &[region(&[0xadbf_07e0, 0xacc1_07e0, 0xd65f_03c0])],
            &[0x1000],
            8,
        )
        .unwrap();
        let output = emit_rust(&translation);
        assert_eq!(translation.report().unsupported_instructions, 0);
        let store = output
            .find("m.cpu.store_q_pair(&mut m.memory, address, 0, 1)?;")
            .unwrap();
        let load = output
            .find("m.cpu.load_q_pair(&m.memory, address, 0, 1)?;")
            .unwrap();
        let first_writeback = output
            .find(&resolved("m.cpu.write_reg(31, 64, true, adjusted)"))
            .unwrap();
        let last_writeback = output
            .rfind(&resolved("m.cpu.write_reg(31, 64, true, adjusted)"))
            .unwrap();
        assert!(store < first_writeback && first_writeback < load && load < last_writeback);
        assert!(output.contains("if base & 15 != 0"));
        assert!(output.contains("let address = adjusted;"));
        assert!(output.contains("let address = base;"));
    }

    #[test]
    fn long_multiply_and_conditional_compare_emit_typed_static_semantics() {
        let translation = discover(
            &[region(&[
                0x9bb5_2508,
                0x7a48_1924,
                0xfa49_1100,
                0xd65f_03c0,
            ])],
            &[0x1000],
            8,
        )
        .unwrap();
        assert_eq!(translation.report().unsupported_instructions, 0);
        let output = emit_rust(&translation);
        assert!(output.contains(&resolved("cpu::unsigned_multiply_add_long(m.cpu.read_reg(8, 32, false), m.cpu.read_reg(21, 32, false), m.cpu.read_reg(9, 64, false))")));
        assert!(output.contains(&resolved("m.cpu.write_reg(8, 64, false, value)")));
        assert!(output.contains("let rhs = 8u64;"));
        assert!(output.contains("m.cpu.conditional_compare(lhs, rhs, 32, 1, 4)"));
        assert!(output.contains(&resolved("let rhs = m.cpu.read_reg(9, 64, false);")));
        assert!(output.contains("m.cpu.conditional_compare(lhs, rhs, 64, 1, 0)"));
        assert_eq!(charged(&output), 4);
        assert!(!output.contains("aarch64::decode"));
    }

    #[test]
    fn discovery_tracks_calls_and_fallthrough_without_decoding_data_as_reachable() {
        // BL 0x100c; NOP; B self; RET; unsupported data.
        let translation = discover(
            &[region(&[
                0x9400_0003,
                0xd503_201f,
                0x1400_0000,
                0xd65f_03c0,
                0,
            ])],
            &[0x1000],
            50,
        )
        .unwrap();
        assert_eq!(translation.instructions.len(), 4);
        assert!(!translation.instructions.contains_key(&0x1010));
        assert!(translation.blocks.iter().any(|block| block.start == 0x100c));
        let output = emit_rust(&translation);
        assert!(output.contains(&resolved("m.cpu.write_reg(30, 64, false, 0x1004)")));
        assert!(!output.contains("aarch64::decode"));
        assert_eq!(charged(&output), 4);
    }

    #[test]
    fn generic_authentication_codes_are_deterministic_upper_halves() {
        // pacga x2, x19, x17; ret
        let translation = discover(&[region(&[0x9ad1_3262, 0xd65f_03c0])], &[0x1000], 8).unwrap();
        assert_eq!(translation.report().unsupported_instructions, 0);
        let output = emit_rust(&translation);
        assert!(output.contains("rotate_left(29)"));
        assert!(output.contains("& 0xffff_ffff_0000_0000"));
    }

    #[test]
    fn jump_tables_seed_every_case() {
        // adrp x16, table page; add x16, x16, #0x10; cmp w17, #2; b.hi 0x1028;
        // ldrh w0, [x16, x17, lsl #1]; adr x3, 0x1020; add x3, x3, x0, lsl #2;
        // br x3; three RET cases. The table (u16 0, 1, 2) is in read-only data.
        let words = [
            0xb000_0010,
            0x9100_4210,
            0x7100_0a3f,
            0x5400_00e8,
            0x7871_7a00,
            0x1000_0063,
            0x8b00_0863,
            0xd61f_0060,
            0xd65f_03c0,
            0xd65f_03c0,
            0xd65f_03c0,
        ];
        let mut table = vec![0u8; 16];
        table.extend([0, 0, 1, 0, 2, 0]);
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        let host = BTreeSet::new();
        let with =
            discover_with_tables(&[region(&words)], &[data], &[0x1000], &[], &host, 64).unwrap();
        for case in [0x1020, 0x1024, 0x1028] {
            assert!(with.instructions.contains_key(&case), "{case:#x}");
            assert!(with.blocks.iter().any(|block| block.start == case));
        }
        // Without the table only the bound check's default case is reached.
        let without = discover(&[region(&words)], &[0x1000], 64).unwrap();
        assert!(!without.instructions.contains_key(&0x1024));
    }

    #[test]
    fn jump_tables_find_setup_hoisted_far_above_the_dispatch() {
        // As `jump_tables_seed_every_case`, with 300 instructions between
        // the table address and the bound check.
        let mut words = vec![0xb000_0010, 0x9100_4210];
        words.extend([0xd503_201f; 300]);
        words.extend([
            0x7100_0a3f,
            0x5400_00e8,
            0x7871_7a00,
            0x1000_0063,
            0x8b00_0863,
            0xd61f_0060,
            0xd65f_03c0,
            0xd65f_03c0,
            0xd65f_03c0,
        ]);
        let mut table = vec![0u8; 16];
        table.extend([0, 0, 1, 0, 2, 0]);
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            1024,
        )
        .unwrap();
        let first_case = 0x1020 + 300 * 4;
        for case in [first_case, first_case + 4, first_case + 8] {
            assert!(translation.instructions.contains_key(&case), "{case:#x}");
        }
    }

    #[test]
    fn jump_tables_look_past_prefetches_of_operation_zero() {
        // As `jump_tables_seed_every_case` with the table in x0, and a
        // `prfm pldl1keep, [x1]` (Rt 0) between its address and the
        // dispatch, as in the loop at main+0x1da0660.
        let words = [
            0xb000_0000,
            0x9100_4000,
            0xf980_0020,
            0x7100_0a3f,
            0x5400_00e8,
            0x7871_7800,
            0x1000_0063,
            0x8b00_0863,
            0xd61f_0060,
            0xd65f_03c0,
            0xd65f_03c0,
            0xd65f_03c0,
        ];
        let mut table = vec![0u8; 16];
        table.extend([0, 0, 1, 0, 2, 0]);
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        for case in [0x1024, 0x1028, 0x102c] {
            assert!(translation.instructions.contains_key(&case), "{case:#x}");
        }
    }

    #[test]
    fn jump_tables_look_past_conditional_compares() {
        // As above without the prefetch, and a `ccmp w21, #9, #0, ne`
        // between the entry load (into w0) and the dispatch: CCMP's Rd
        // field is its NZCV immediate (0 here), not a written register.
        let words = [
            0xb000_0000,
            0x9100_4000,
            0x7100_0a3f,
            0x5400_00e8,
            0x7871_7800,
            0x7a49_1aa0,
            0x1000_0063,
            0x8b00_0863,
            0xd61f_0060,
            0xd65f_03c0,
            0xd65f_03c0,
            0xd65f_03c0,
            0xd65f_03c0,
        ];
        assert!(matches!(
            crate::aarch64::decode(words[5], 0x1014),
            Instruction::ConditionalCompare { .. }
        ));
        let mut table = vec![0u8; 16];
        table.extend([0, 0, 1, 0, 2, 0]);
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        for case in [0x1024, 0x1028, 0x102c] {
            assert!(translation.instructions.contains_key(&case), "{case:#x}");
        }
    }

    #[test]
    fn jump_table_bounds_follow_index_copies() {
        // As above, but the load indexes x26 = w3 (`mov w26, w3` before the
        // bound check `cmp w3, #2`), the form hoisted out of dispatch loops.
        let words = [
            0xb000_0010,
            0x9100_4210,
            0x2a03_03fa,
            0x7100_087f,
            0x5400_00e8,
            0x787a_7a00,
            0x1000_0063,
            0x8b00_0863,
            0xd61f_0060,
            0xd65f_03c0,
            0xd65f_03c0,
            0xd65f_03c0,
        ];
        let mut table = vec![0u8; 16];
        table.extend([0, 0, 1, 0, 2, 0]);
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1020), Some(&3));
        assert!(translation.instructions.contains_key(&0x1028));
    }

    #[test]
    fn conditional_compares_bound_jump_tables() {
        // adrp x8, 0x2000; add x8, x8, #0; ccmp w1, #2, #2, ne; b.hi 0x1024;
        // adr x9, 0x101c; ldrh w10, [x8, x1, lsl #1]; add x9, x9, x10, lsl
        // #2; br x9 (at 0x101c), then three RET cases.
        let words = [
            0xb000_0008, // adrp x8, 0x2000
            0x9100_0108, // add x8, x8, #0
            0x7a42_1822, // ccmp w1, #2, #2, ne
            0x5400_00a8, // b.hi 0x1020
            0x1000_00a9, // adr x9, 0x1024
            0x7861_790a, // ldrh w10, [x8, x1, lsl #1]
            0x8b0a_0929, // add x9, x9, x10, lsl #2
            0xd61f_0120, // br x9
            0xd65f_03c0, // 0x1020: default
            0xd65f_03c0, // 0x1024: case 0
            0xd65f_03c0, // case 1
            0xd65f_03c0, // case 2
        ];
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: vec![0, 0, 1, 0, 2, 0],
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x101c), Some(&3));
        assert!(translation.instructions.contains_key(&0x102c));
    }

    #[test]
    fn jump_tables_of_signed_words_reach_back_from_the_table() {
        // clang's 32-bit form: cmp w0, #2; b.hi; adrp x9, 0x2000; add x9,
        // x9, #0x10; ldrsw x8, [x9, w0, uxtw #2]; add x8, x9, x8; br x8,
        // with offsets relative to the table (negative: the cases sit in
        // the code below it).
        let words = [
            0x7100_081f, // cmp w0, #2
            0x5400_00e8, // b.hi 0x1020
            0xb000_0009, // adrp x9, 0x2000
            0x9100_4129, // add x9, x9, #0x10
            0xb8a0_5928, // ldrsw x8, [x9, w0, uxtw #2]
            0x8b08_0128, // add x8, x9, x8
            0xd61f_0100, // br x8
            0xd65f_03c0, // 0x101c
            0xd65f_03c0, // 0x1020: case 0
            0xd65f_03c0, // 0x1024: case 1
            0xd65f_03c0, // 0x1028: case 2
        ];
        let mut table = vec![0u8; 16];
        for target in [0x1020i64, 0x1024, 0x1028] {
            table.extend(((target - 0x2010) as i32).to_le_bytes());
        }
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1018), Some(&3));
        for case in [0x1020, 0x1024, 0x1028] {
            assert!(translation.instructions.contains_key(&case), "{case:#x}");
        }
    }

    #[test]
    fn jump_table_bounds_come_from_a_branch_to_the_dispatch_too() {
        // cmp w0, #2; b.ls 0x100c (the dispatch); b 0x1024 (default);
        // then the signed-word table dispatch.
        let words = [
            0x7100_081f, // cmp w0, #2
            0x5400_0049, // b.ls 0x100c
            0x1400_0008, // b 0x1028
            0xb000_0009, // 0x100c: adrp x9, 0x2000
            0x9100_4129, // add x9, x9, #0x10
            0xb8a0_5928, // ldrsw x8, [x9, w0, uxtw #2]
            0x8b08_0128, // add x8, x9, x8
            0xd61f_0100, // br x8
            0xd65f_03c0, // 0x1020: case 0
            0xd65f_03c0, // 0x1024: case 1
            0xd65f_03c0, // 0x1028: case 2, and the default
        ];
        let mut table = vec![0u8; 16];
        for target in [0x1020i64, 0x1024, 0x1028] {
            table.extend(((target - 0x2010) as i32).to_le_bytes());
        }
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x101c), Some(&3));
    }

    /// Discovers `words` at 0x1000 with `entries` as the table data at
    /// 0x2010 (signed words relative to 0x2010 when `words_relative`,
    /// else bytes).
    fn discover_switch(words: &[u32], entries: &[i64], words_relative: bool) -> Translation {
        let mut table = vec![0u8; 16];
        for &entry in entries {
            if words_relative {
                table.extend(((entry - 0x2010) as i32).to_le_bytes());
            } else {
                table.push(entry as u8);
            }
        }
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        discover_with_tables(
            &[region(words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap()
    }

    const RET: u32 = 0xd65f_03c0;

    #[test]
    fn jump_tables_set_up_far_above_and_reloaded_are_recovered() {
        // As at main+0x1b6ca58: the table base set by adrp/add 600
        // instructions above the dispatch (beyond JUMP_TABLE_WINDOW), and
        // reloaded on a sibling path (`ldp x9, x17, [sp, #0x38]`); then
        // `sub w19, w19, #1; cmp w19, #0xe; b.hi; adr x22, cases; ldrh w23,
        // [x17, x19, lsl #1]; add x22, x22, x23, lsl #2; br x22`. Two more
        // dispatches of the same function read halfword tables through x14,
        // which two adrp/add pairs set further up.
        const DATA: u64 = 0x10_0000;
        let adrp = |pc: u64, rd: u32, target: u64| {
            let pages = ((target >> 12) as i64 - (pc >> 12) as i64) as u32;
            0x9000_0000 | (pages & 3) << 29 | ((pages >> 2) & 0x7ffff) << 5 | rd
        };
        let add = |rd: u32, low: u32| 0x9100_0000 | low << 10 | rd << 5 | rd;
        let adr = |pc: u64, rd: u32, target: u64| {
            let offset = (target as i64 - pc as i64) as u32;
            0x1000_0000 | (offset & 3) << 29 | ((offset >> 2) & 0x7ffff) << 5 | rd
        };
        let b_hi = |pc: u64, target: u64| {
            0x5400_0008 | ((((target as i64 - pc as i64) / 4) as u32) & 0x7ffff) << 5
        };
        let mut words: Vec<u32> = Vec::new();
        let at = |words: &Vec<u32>| 0x1000 + words.len() as u64 * 4;
        // Table addresses: x17 -> DATA + 0x10, x14 -> DATA + 0x100 and + 0x200.
        for (rd, low) in [(17, 0x10), (14, 0x100), (14, 0x200)] {
            words.push(adrp(at(&words), rd, DATA));
            words.push(add(rd, low));
        }
        words.push(0xb500_0041); // cbnz x1, +8
        words.push(0xa943_c7e9); // ldp x9, x17, [sp, #0x38]
        words.extend(std::iter::repeat_n(0xd503_201f, 600)); // a long loop body
        // Dispatches: (index bound, table register, case count).
        let mut dispatches = Vec::new();
        for (cmp, load, cases) in [
            (0x7100_3a7f, 0x7873_7a37, 15),
            (0x7100_0a7f, 0x7873_79d7, 3),
            (0x7100_0a7f, 0x7873_79d7, 3),
        ] {
            let start = at(&words);
            words.push(0x5100_0673); // sub w19, w19, #1
            words.push(cmp);
            let default = start + (8 + cases) * 4;
            words.push(b_hi(at(&words), default));
            let first_case = start + 8 * 4;
            words.push(adr(at(&words), 22, first_case));
            words.push(load);
            words.push(0x8b17_0ad6); // add x22, x22, x23, lsl #2
            words.push(0xd61f_02c0); // br x22
            words.push(0xd503_201f);
            words.extend(std::iter::repeat_n(RET, cases as usize));
            dispatches.push((start + 6 * 4, first_case, cases));
        }
        words.push(RET);
        // Halfword tables: case k at first_case + 4 * k, in reverse order.
        let mut data = vec![0u8; 0x300];
        for (index, &(_, _, cases)) in dispatches.iter().enumerate() {
            let table = [0x10usize, 0x100, 0x200][index];
            for case in 0..cases as usize {
                let entry = (cases as usize - 1 - case) as u16;
                data[table + case * 2..table + case * 2 + 2].copy_from_slice(&entry.to_le_bytes());
            }
        }
        let rodata = CodeRegion {
            name: "rodata".into(),
            base: DATA,
            bytes: data,
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[rodata],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            4096,
        )
        .unwrap();
        for (br, first_case, cases) in dispatches {
            assert!(translation.jump_tables.contains_key(&br), "{br:#x}");
            for case in 0..cases {
                let target = first_case + case * 4;
                assert!(
                    translation.instructions.contains_key(&target),
                    "{br:#x}: {target:#x}"
                );
            }
        }
    }

    #[test]
    fn jump_table_bounds_come_from_a_register_compare() {
        let words = [
            0x5280_0049, // movz w9, #2
            0x72a0_0009, // movk w9, #0, lsl #16
            0x6b09_001f, // cmp w0, w9
            0x5400_0108, // b.hi 0x102c
            0xb000_0009, // adrp x9, 0x2000
            0x9100_4129, // add x9, x9, #0x10
            0xb8a0_5928, // ldrsw x8, [x9, w0, uxtw #2]
            0x8b08_0128, // add x8, x9, x8
            0xd61f_0100, // br x8
            RET,         // 0x1024: case 0
            RET,         // case 1
            RET,         // case 2, and the default
        ];
        let translation = discover_switch(&words, &[0x1024, 0x1028, 0x102c], true);
        assert_eq!(translation.jump_tables.get(&0x1020), Some(&3));
    }

    #[test]
    fn jump_table_bounds_come_from_a_literal_pool() {
        let words = [
            0x1800_0189, // ldr w9, 0x1030 (= 2)
            0x6b09_001f, // cmp w0, w9
            0x5400_0108, // b.hi 0x1028
            0xb000_0009, // adrp x9, 0x2000
            0x9100_4129, // add x9, x9, #0x10
            0xb8a0_5928, // ldrsw x8, [x9, w0, uxtw #2]
            0x8b08_0128, // add x8, x9, x8
            0xd61f_0100, // br x8
            RET,         // 0x1020: case 0
            RET,         // case 1
            RET,         // case 2, and the default
            RET,
            2, // 0x1030: the bound
        ];
        let translation = discover_switch(&words, &[0x1020, 0x1024, 0x1028], true);
        assert_eq!(translation.jump_tables.get(&0x101c), Some(&3));
    }

    #[test]
    fn jump_table_clamps_to_a_constant_case_include_it() {
        // cmp w0, #2; mov w8, #3; csel w0, w0, w8, ls: out-of-range indices
        // take case 3, so the table has four cases.
        let words = [
            0x7100_081f, // cmp w0, #2
            0x5280_0068, // mov w8, #3
            0x1a88_9000, // csel w0, w0, w8, ls
            0xb000_0009, // adrp x9, 0x2000
            0x9100_4129, // add x9, x9, #0x10
            0xb8a0_5928, // ldrsw x8, [x9, w0, uxtw #2]
            0x8b08_0128, // add x8, x9, x8
            0xd61f_0100, // br x8
            RET,         // 0x1020: case 0
            RET,
            RET,
            RET, // 0x102c: case 3, the default
        ];
        let translation = discover_switch(&words, &[0x1020, 0x1024, 0x1028, 0x102c], true);
        assert_eq!(translation.jump_tables.get(&0x101c), Some(&4));
        assert!(translation.instructions.contains_key(&0x102c));
    }

    #[test]
    fn jump_tables_of_biased_cases_are_bounded_after_the_bias() {
        // switch (x) { case 5: case 6: case 7: }: sub w8, w0, #5 before the
        // compare, and the table indexed by w8.
        let words = [
            0x5100_1408, // sub w8, w0, #5
            0x7100_091f, // cmp w8, #2
            0x5400_0108, // b.hi 0x1028
            0xb000_0009, // adrp x9, 0x2000
            0x9100_4129, // add x9, x9, #0x10
            0xb8a8_5928, // ldrsw x8, [x9, w8, uxtw #2]
            0x8b08_0128, // add x8, x9, x8
            0xd61f_0100, // br x8
            RET,         // 0x1020: case 5
            RET,
            RET,
        ];
        let translation = discover_switch(&words, &[0x1020, 0x1024, 0x1028], true);
        assert_eq!(translation.jump_tables.get(&0x101c), Some(&3));
    }

    #[test]
    fn jump_tables_of_bytes_scaled_by_four_reach_their_cases() {
        let words = [
            0x7100_081f, // cmp w0, #2
            0x5400_00e8, // b.hi 0x1020
            0xb000_0009, // adrp x9, 0x2000
            0x9100_4129, // add x9, x9, #0x10
            0x3860_6928, // ldrb w8, [x9, x0]
            0x1000_008a, // adr x10, 0x1024
            0x8b08_0948, // add x8, x10, x8, lsl #2
            0xd61f_0100, // br x8
            RET,         // 0x1020: the default
            RET,         // 0x1024: case 0
            RET,
            RET,
        ];
        let translation = discover_switch(&words, &[0, 1, 2], false);
        assert_eq!(translation.jump_tables.get(&0x101c), Some(&3));
        assert!(translation.instructions.contains_key(&0x102c));
    }

    #[test]
    fn jump_table_indices_clamped_by_a_select_are_bounded() {
        // A clamp instead of a branch: cmp w0, #2; csel w0, w0, wzr, ls
        // (out-of-range indices become case 0); then a word table as
        // above.
        let words = [
            0x7100_081f, // cmp w0, #2
            0x1a9f_9000, // csel w0, w0, wzr, ls
            0xb000_0009, // adrp x9, 0x2000
            0x9100_4129, // add x9, x9, #0x10
            0xb8a0_5928, // ldrsw x8, [x9, w0, uxtw #2]
            0x8b08_0128, // add x8, x9, x8
            0xd61f_0100, // br x8
            0xd65f_03c0, // 0x101c
            0xd65f_03c0, // 0x1020: case 0
            0xd65f_03c0, // 0x1024: case 1
            0xd65f_03c0, // 0x1028: case 2
        ];
        let mut table = vec![0u8; 16];
        for target in [0x1020i64, 0x1024, 0x1028] {
            table.extend(((target - 0x2010) as i32).to_le_bytes());
        }
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        assert!(matches!(
            crate::aarch64::decode(words[1], 0x1004),
            Instruction::Select { .. }
        ));
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1018), Some(&3));
        for case in [0x1020, 0x1024, 0x1028] {
            assert!(translation.instructions.contains_key(&case), "{case:#x}");
        }
    }

    #[test]
    fn hoisted_table_addresses_are_found_after_the_dispatch() {
        // cmp w1, #2; b.hi 0x1020; adr x0, 0x1020; ldrh w2, [x30, x1, lsl
        // #1]; add x0, x0, x2, lsl #2; br x0; then the table base x30 set
        // after the dispatch (adrp x30, 0x2000; add x30, x30, #0); cases.
        let words = [
            0x7100_083f, // cmp w1, #2
            0x5400_00e8, // b.hi 0x1020
            0x1000_00c0, // adr x0, 0x1020
            0x7861_7bc2, // ldrh w2, [x30, x1, lsl #1]
            0x8b02_0800, // add x0, x0, x2, lsl #2
            0xd61f_0000, // br x0
            0xb000_001e, // adrp x30, 0x2000
            0x9100_03de, // add x30, x30, #0
            0xd65f_03c0, // 0x1020: case 0
            0xd65f_03c0, // case 1
            0xd65f_03c0, // case 2
        ];
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: vec![0, 0, 1, 0, 2, 0],
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1014), Some(&3));
        assert!(translation.instructions.contains_key(&0x1028));
    }

    #[test]
    fn hoisted_table_addresses_are_found_past_other_uses_of_the_register() {
        // As above, with `adrp x30, 0x2000; ldr x9, [x30]` (another datum
        // through the same register, no table address) before the table's
        // adrp/add pair.
        let words = [
            0x7100_083f, // cmp w1, #2
            0x5400_0128, // b.hi 0x1028
            0x1000_0100, // adr x0, 0x1028
            0x7861_7bc2, // ldrh w2, [x30, x1, lsl #1]
            0x8b02_0800, // add x0, x0, x2, lsl #2
            0xd61f_0000, // br x0
            0xb000_001e, // adrp x30, 0x2000
            0xf940_03c9, // ldr x9, [x30]
            0xb000_001e, // adrp x30, 0x2000
            0x9100_03de, // add x30, x30, #0
            0xd65f_03c0, // 0x1028: case 0
            0xd65f_03c0, // case 1
            0xd65f_03c0, // case 2
        ];
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: vec![0, 0, 1, 0, 2, 0],
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1014), Some(&3));
        assert!(translation.instructions.contains_key(&0x1030));
    }

    #[test]
    fn hoisted_table_addresses_are_found_past_an_earlier_call() {
        // As above, after a BL that writes x30 (the table register) before
        // the dispatch: the backward walk stops there, and the address set
        // after the dispatch is still found.
        let words = [
            0x9400_0001, // bl 0x1004
            0x7100_083f, // cmp w1, #2
            0x5400_00e8, // b.hi 0x1024
            0x1000_00c0, // adr x0, 0x1024
            0x7861_7bc2, // ldrh w2, [x30, x1, lsl #1]
            0x8b02_0800, // add x0, x0, x2, lsl #2
            0xd61f_0000, // br x0
            0xb000_001e, // adrp x30, 0x2000
            0x9100_03de, // add x30, x30, #0
            0xd65f_03c0, // 0x1024: case 0
            0xd65f_03c0, // case 1
            0xd65f_03c0, // case 2
        ];
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: vec![0, 0, 1, 0, 2, 0],
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1018), Some(&3));
        assert!(translation.instructions.contains_key(&0x102c));
    }

    #[test]
    fn hoisted_tables_of_later_loops_add_their_targets() {
        // As above, then a later loop hoists another table into x30
        // (adrp x30, 0x2000; add x30, x30, #8): both tables' targets are
        // block entries.
        let words = [
            0x7100_083f, // cmp w1, #2
            0x5400_0128, // b.hi 0x1028
            0x1000_0100, // adr x0, 0x1028
            0x7861_7bc2, // ldrh w2, [x30, x1, lsl #1]
            0x8b02_0800, // add x0, x0, x2, lsl #2
            0xd61f_0000, // br x0
            0xb000_001e, // adrp x30, 0x2000
            0x9100_03de, // add x30, x30, #0
            0xb000_001e, // adrp x30, 0x2000
            0x9100_23de, // add x30, x30, #8
            0xd65f_03c0, // 0x1028: cases
            0xd65f_03c0,
            0xd65f_03c0,
            0xd65f_03c0,
            0xd65f_03c0,
        ];
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: vec![0, 0, 1, 0, 2, 0, 0, 0, 2, 0, 3, 0, 4, 0],
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1014), Some(&5));
        assert!(translation.instructions.contains_key(&0x1038));
    }

    #[test]
    fn unbounded_byte_tables_read_a_fixed_number_of_entries() {
        // As the low-mask case, but the index (x8) has no bound in the
        // window: a loop counter tested elsewhere. Entries are read anyway.
        let words = [
            0xb000_0009, // adrp x9, 0x2000
            0x9100_0129, // add x9, x9, #0
            0x1000_008a, // adr x10, 0x1018
            0x3868_692b, // ldrb w11, [x9, x8]
            0x8b0b_094a, // add x10, x10, x11, lsl #2
            0xd61f_0140, // br x10
            0xd65f_03c0, // 0x1018: case 0
            0xd65f_03c0, // case 1
            0xd65f_03c0, // case 2
        ];
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: vec![0, 2, 1],
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1014), Some(&3));
        assert!(translation.instructions.contains_key(&0x1020));
    }

    #[test]
    fn unbounded_halfword_tables_read_a_fixed_number_of_entries() {
        // As above with halfword entries: ldrh w11, [x9, x8, lsl #1].
        let words = [
            0xb000_0009, // adrp x9, 0x2000
            0x9100_0129, // add x9, x9, #0
            0x1000_008a, // adr x10, 0x1018
            0x7868_792b, // ldrh w11, [x9, x8, lsl #1]
            0x8b0b_094a, // add x10, x10, x11, lsl #2
            0xd61f_0140, // br x10
            0xd65f_03c0, // 0x1018: case 0
            0xd65f_03c0, // case 1
            0xd65f_03c0, // case 2
        ];
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: vec![0, 0, 2, 0, 1, 0],
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1014), Some(&3));
        assert!(translation.instructions.contains_key(&0x1020));
    }

    #[test]
    fn jump_table_bounds_follow_low_masks() {
        // A byte switch with no compare (as in update 655360's main
        // 0x7101f72440): x8 = x0 & 0xff indexes a byte table of word
        // offsets from `adr x10, 0x1010`; cases 0, 1 and 2 are seeded.
        let words = [
            0xb000_0009, // adrp x9, 0x2000
            0x9100_0129, // add x9, x9, #0
            0x9240_1c08, // and x8, x0, #0xff
            0x1000_008a, // adr x10, 0x101c
            0x3868_692b, // ldrb w11, [x9, x8]
            0x8b0b_094a, // add x10, x10, x11, lsl #2
            0xd61f_0140, // br x10
            0xd65f_03c0, // 0x101c: case 0
            0xd65f_03c0, // case 1
            0xd65f_03c0, // case 2
        ];
        let mut table = vec![0u8, 1, 2];
        table.resize(256, 0);
        let data = CodeRegion {
            name: "rodata".into(),
            base: 0x2000,
            bytes: table,
        };
        let translation = discover_with_tables(
            &[region(&words)],
            &[data],
            &[0x1000],
            &[],
            &BTreeSet::new(),
            64,
        )
        .unwrap();
        assert_eq!(translation.jump_tables.get(&0x1018), Some(&3));
        assert!(translation.instructions.contains_key(&0x1020));
        assert!(translation.instructions.contains_key(&0x1024));
        assert_eq!(low_mask_cases(0x9240_1c08), Some(256));
        assert_eq!(low_mask_cases(0x1200_0c00), Some(16)); // and w0, w0, #0xf
        assert_eq!(low_mask_cases(0x9100_0129), None);
        // and x17, x17, #0xffffffff zero-extends; it bounds nothing.
        assert_eq!(low_mask_cases(0x9240_7e31), None);
    }

    #[test]
    fn host_entries_are_never_translated() {
        // NOP, NOP, NOP, RET: the third NOP is a host entry, so the run from
        // 0x1000 stops before it and a root at it is ignored.
        let words = [0xd503_201f, 0xd503_201f, 0xd503_201f, 0xd65f_03c0];
        let host = BTreeSet::from([0x1008]);
        let translation =
            discover_prioritized(&[region(&words)], &[0x1000], &[0x1008], &host, 16).unwrap();
        assert!(translation.instructions.contains_key(&0x1004));
        assert!(!translation.instructions.contains_key(&0x1008));
        assert!(!translation.instructions.contains_key(&0x100c));
    }

    #[test]
    fn discovery_rejects_bad_entries_and_bounds_work() {
        assert!(discover(&[region(&[0])], &[0x1001], 4).is_err());
        assert!(discover(&[region(&[0])], &[0x1004], 4).is_err());
        let translation = discover(&[region(&[0xd503_201f; 8])], &[0x1000], 3).unwrap();
        assert!(translation.truncated);
        assert_eq!(translation.instructions.len(), 3);
        let translation = discover(&[region(&[0x1400_0020])], &[0x1000], 4).unwrap();
        assert_eq!(translation.unresolved_targets, vec![0x1080]);
    }

    #[test]
    fn loads_go_through_the_guest_view_and_svcs_set_the_pc_on_error() {
        // NOP, LDR X0, [X1], SVC #7: the load reads the guest view directly
        // (no error path, so no PC), and the SVC writes its PC only where
        // it leaves with a trap.
        let words = [0xd503_201f, 0xf940_0020, 0xd400_00e1];
        let translation = discover(&[region(&words)], &[0x1000], 3).unwrap();
        let output = emit_rust(&translation);
        assert!(output.contains("m.memory.load_u64(address)"));
        assert!(!output.contains("m.cpu.pc = 0x1004"));
        assert!(output.contains(".at(m, 0x1008)?"));
    }

    #[test]
    fn udf_is_an_undefined_instruction_stop_not_an_unsupported_one() {
        // Execution cannot continue past UDF, so the NOP after it is not discovered.
        let translation = discover(&[region(&[0x0000_0123, 0xd503_201f])], &[0x1000], 3).unwrap();
        let report = translation.report();
        assert_eq!(report.translated_instructions, 1);
        assert_eq!(
            (
                report.unsupported_instructions,
                report.undefined_instructions
            ),
            (0, 1)
        );
        let output = emit_rust(&translation);
        assert!(output.contains("UndefinedInstruction { pc: 0x1000, word: 0x123 }"));
    }

    #[test]
    fn unknown_instruction_has_precise_pc_and_explicit_trap() {
        let translation = discover(&[region(&[0xffff_ffff])], &[0x1000], 3).unwrap();
        assert_eq!(translation.report().unsupported_instructions, 1);
        let output = emit_rust(&translation);
        assert!(output.contains("UnsupportedInstruction { pc: 0x1000, word: 0xffffffff }"));
        // The arm `0x1000 =>` fixes the PC; no store precedes the charge.
        assert!(output.find("0x1000 => {").unwrap() < output.find("m.tick_block_at(").unwrap());
        assert!(!output.contains("m.cpu.pc = 0x1000"));
    }

    #[test]
    fn indirect_link_reads_old_lr_before_replacing_it() {
        let translation = discover(&[region(&[0xd63f_03c0, 0])], &[0x1000], 3).unwrap();
        let output = emit_rust(&translation);
        assert!(
            output
                .find(&resolved("let target = m.cpu.read_reg(30, 64, false)"))
                .unwrap()
                < output
                    .find(&resolved("m.cpu.write_reg(30, 64, false, 0x1004)"))
                    .unwrap()
        );
    }

    #[test]
    fn disabled_auth_hints_emit_dedicated_calls_and_returns_end_discovery() {
        for (sign, authenticate, ret, hint_prefix, key) in [
            (0xd503_233f, 0xd503_23bf, 0xd65f_0bff, "ia", "A"),
            (0xd503_237f, 0xd503_23ff, 0xd65f_0fff, "ib", "B"),
        ] {
            let translation =
                discover(&[region(&[sign, authenticate, ret, 0])], &[0x1000], 8).unwrap();
            assert_eq!(translation.instructions.len(), 3);
            assert_eq!(translation.report().unsupported_instructions, 0);
            assert!(!translation.instructions.contains_key(&0x100c));
            let output = emit_rust(&translation);
            assert!(output.contains(&format!(
                "m.cpu.pauth_disabled_hint(cpu::PAuthHint::Pac{hint_prefix}Sp)"
            )));
            assert!(output.contains(&format!(
                "m.cpu.pauth_disabled_hint(cpu::PAuthHint::Aut{hint_prefix}Sp)"
            )));
            assert!(output.contains(&format!(
                "m.cpu.pc = m.cpu.pauth_disabled_return(cpu::InstructionAuthKey::{key})"
            )));
            assert_eq!(charged(&output), 3);
            assert!(!output.contains("m.cpu.regs[30] = "));
            assert!(!output.contains("m.cpu.pc = 0x100c"));
            assert!(!output.contains("aarch64::decode"));
        }
    }

    #[test]
    fn xpaclri_emits_separate_stripping_with_address_model_validation() {
        let translation = discover(&[region(&[0xd503_20ff])], &[0x1000], 8).unwrap();
        let output = emit_rust(&translation);
        assert_eq!(translation.report().unsupported_instructions, 0);
        assert!(output.contains("m.cpu.strip_lr_instruction_pac(m.memory.address_space_end())?;"));
        assert!(!output.contains("pauth_disabled_hint("));
    }

    /// BL from `from` to `to` (byte addresses).
    fn bl(from: u64, to: u64) -> u32 {
        0x9400_0000 | ((to.wrapping_sub(from) as i64 / 4) as u32 & 0x03ff_ffff)
    }

    /// B.cond (`cond`) from `from` to `to` (byte addresses).
    fn b_cond(from: u64, to: u64, cond: u32) -> u32 {
        0x5400_0000 | (((to.wrapping_sub(from) as i64 / 4) as u32 & 0x7_ffff) << 5) | cond
    }

    /// A function called from window 0x4 (0x1000) whose loop crosses into
    /// window 0x5 (0x1400): head in 0x4, latch in 0x5.
    fn crossing_function() -> (Translation, impl Fn(u64) -> u64) {
        let at = |index: u64| 0x1000 + 4 * index;
        let mut words = vec![0u32; 262];
        words[0] = bl(at(0), at(252));
        words[1] = 0xd400_00e1; // svc #7
        words[252] = 0x9100_0421; // add x1, x1, #1
        words[253] = 0xd503_201f; // nop
        words[254] = 0x9100_0463; // loop: add x3, x3, #1
        words[255] = 0xd503_201f; // nop (the window's last word)
        words[256] = 0x9100_0484; // add x4, x4, #1 (window 0x5)
        words[257] = 0xf100_0442; // subs x2, x2, #1
        words[258] = b_cond(at(258), at(254), 1); // b.ne loop
        words[259] = 0xd65f_03c0; // ret
        let translation = discover(&[region(&words)], &[at(0)], words.len()).unwrap();
        (translation, at)
    }

    #[test]
    fn long_windows_hold_the_blocks_their_code_reaches_in_other_windows() {
        let (translation, at) = crossing_function();
        let plain = window_blocks(&translation, 16, &|_| false);
        assert!(
            plain
                .iter()
                .all(|(window, starts)| starts.iter().all(|s| s >> 10 == *window))
        );
        let long = window_blocks(&translation, 16, &|_| true);
        // 0x4 runs the latch in 0x5, 0x5 the loop head in 0x4.
        assert!(long[&4].contains(&at(256)), "{long:x?}");
        assert!(long[&5].contains(&at(254)), "{long:x?}");
        assert!(!long[&5].contains(&at(0)), "a caller is not reached");
        // Not across regions (10 bits: one window per region).
        assert_eq!(window_blocks(&translation, 10, &|_| true), plain);
        let (extended, blocks, instructions) = window_extension_report(&translation, &long);
        assert_eq!(extended, 2);
        assert!(blocks >= 2 && instructions >= 4, "{blocks} {instructions}");

        let options = EmitOptions {
            long_windows: true,
            ..EmitOptions::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, options);
        let source = &regions[0].1;
        let window = |w: &str| {
            let start = source.find(&format!("pub fn run_window_{w}(")).unwrap();
            let end = source[start + 1..]
                .find("pub fn run_window_")
                .map_or(source.len(), |e| start + 1 + e);
            source[start..end].to_owned()
        };
        assert!(window("4").contains(&format!("{:#x} => {{", at(256))));
        assert!(window("5").contains(&format!("{:#x} => {{", at(254))));
        let (_, regions) = emit_rust_split_with(&translation, 16, EmitOptions::default());
        let source = &regions[0].1;
        let start = source.find("pub fn run_window_5(").unwrap();
        assert!(!source[start..].contains(&format!("{:#x} => {{", at(254))));
        // Dense dispatch indexes the outside arms from the window's base.
        let (_, regions) = emit_rust_split_with(
            &translation,
            16,
            EmitOptions {
                dense_dispatch: true,
                ..options
            },
        );
        let index = at(254).wrapping_sub(0x1400).rotate_right(2);
        assert!(regions[0].1.contains(&format!("\n{index} => {{")));
        // Not with structured emission, lifted functions or deferred charges.
        for options in [
            EmitOptions {
                structured: true,
                ..options
            },
            EmitOptions {
                functions: true,
                ..options
            },
            EmitOptions {
                deferred_charges: true,
                split_ticks: true,
                ..options
            },
        ] {
            assert!(!long_windows_on(&options));
        }
    }

    #[test]
    fn known_returns_go_on_at_the_return_point_or_leave() {
        let (translation, at) = crossing_function();
        let options = EmitOptions {
            known_returns: true,
            ..EmitOptions::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, options);
        let expected = format!(
            "next_pc = {next:#x};\nif m.cpu.pc != next_pc {{ return m.finish_block(); }}",
            next = at(1)
        );
        assert!(regions[0].1.contains(&expected), "{}", regions[0].1);
        assert!(!regions[0].1.contains("\nnext_pc = m.cpu.pc;"));
        let (_, regions) = emit_rust_split_with(&translation, 16, EmitOptions::default());
        assert!(regions[0].1.contains("\nnext_pc = m.cpu.pc;"));
        assert!(!regions[0].1.contains(&expected));
    }

    #[test]
    fn threaded_successors_copy_a_join_into_both_branches() {
        // CBZ X0 over one ADD to a join (two predecessors: an arm of its
        // own), then a loop back to the start through a SUBS/B.NE.
        let words = [
            0xb400_0040, // 0x1000: cbz x0, 0x1008
            0x9100_0421, // 0x1004: add x1, x1, #1
            0x9100_0842, // 0x1008: join: add x2, x2, #2
            0xf100_0400, // 0x100c: subs x0, x0, #1
            0x54ff_ff81, // 0x1010: b.ne 0x1000
            0xd65f_03c0, // 0x1014: ret
        ];
        let translation = discover(&[region(&words)], &[0x1000], words.len()).unwrap();
        // An arm: from its label to the next one (or the catch-all).
        let arm = |source: &str, pc: u64| {
            let start = source.find(&format!("\n{pc:#x} => {{")).unwrap() + 1;
            let end = source[start..]
                .find("\n0x")
                .or_else(|| source[start..].find("\npc "))
                .map_or(source.len(), |at| start + at);
            source[start..end].to_owned()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, EmitOptions::default());
        let plain = arm(&regions[0].1, 0x1000);
        assert!(plain.contains("next_pc = 0x1008;"), "{plain}");
        assert!(!plain.contains("m.cpu.pc = 0x1008;"), "{plain}");
        let options = EmitOptions {
            threaded_successors: true,
            ..EmitOptions::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, options);
        let source = &regions[0].1;
        let threaded = arm(source, 0x1000);
        // The join runs in place on both sides; it keeps its own arm; the
        // loop's back edge to the arm's own start still dispatches.
        assert_eq!(
            threaded.matches("m.cpu.pc = 0x1008;").count(),
            2,
            "{threaded}"
        );
        assert!(!threaded.contains("next_pc = 0x1008;"), "{threaded}");
        assert!(threaded.contains("0x1000"), "{threaded}");
        assert!(source.contains("\n0x1008 => {"));
    }

    #[test]
    fn cached_stop_charges_untagged_blocks_against_the_window_s_word() {
        let words = [
            0x9100_0421, // 0x1000: add x1, x1, #1
            0xf100_0400, // 0x1004: subs x0, x0, #1
            0x54ff_ffc1, // 0x1008: b.ne 0x1000
            0xd65f_03c0, // 0x100c: ret
        ];
        let translation = discover(&[region(&words)], &[0x1000], words.len()).unwrap();
        let options = EmitOptions {
            split_ticks: true,
            untagged_blocks: true,
            cached_stop: true,
            ..EmitOptions::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, options);
        let source = &regions[0].1;
        assert!(
            source.contains("let mut stop = m.stop.load(std::sync::atomic::Ordering::Relaxed);")
        );
        assert!(
            source.contains("if m.steps + 3 <= stop { m.steps += 3; } else { stop = m.stop.load(")
        );
        assert!(source.contains("if next_pc <= m.cpu.pc { stop = m.stop.load("));
        for other in [
            EmitOptions {
                steps_local: true,
                ..options
            },
            EmitOptions {
                deferred_charges: true,
                ..options
            },
            EmitOptions {
                split_ticks: false,
                ..options
            },
        ] {
            let (_, regions) = emit_rust_split_with(&translation, 16, other);
            assert!(!regions[0].1.contains("<= stop {"), "{other:?}");
        }
    }

    #[test]
    fn arm_charges_test_the_stop_word_once_per_arm() {
        // CBZ over an ADD (inlined both sides) to a join.
        let words = [0xb400_0040, 0x9100_0421, 0x9100_0842, 0xd65f_03c0];
        let translation = discover(&[region(&words)], &[0x1000], words.len()).unwrap();
        let options = EmitOptions {
            split_ticks: true,
            untagged_blocks: true,
            arm_charges: true,
            ..EmitOptions::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, options);
        let source = &regions[0].1;
        // The arm at 0x1000 holds its own and the inlined 0x1004's charges.
        assert!(
            source.contains("let arm_fast = m.steps + 2 <= m.stop.load("),
            "{source}"
        );
        assert!(source.contains(
            "if arm_fast { m.steps += 1; } else if !m.charge_block_at(0x1004, 1, false)"
        ));
        let (_, regions) = emit_rust_split_with(
            &translation,
            16,
            EmitOptions {
                arm_charges: false,
                ..options
            },
        );
        assert!(!regions[0].1.contains("arm_fast"));
    }

    #[test]
    fn long_windows_stop_at_the_extension_limit() {
        // A straight run over three windows from 0x1000's last words: no
        // window takes more than WINDOW_EXTENSION_LIMIT instructions, and
        // none that do not loop back.
        let at = |index: u64| 0x1000 + 4 * index;
        let mut words = vec![0x9100_0421u32; 256 * 3 + 2];
        words[0] = bl(at(0), at(200));
        words[1] = 0xd400_00e1;
        *words.last_mut().unwrap() = 0xd65f_03c0;
        let translation = discover(&[region(&words)], &[at(0)], words.len()).unwrap();
        let long = window_blocks(&translation, 16, &|_| true);
        let sizes: BTreeMap<u64, usize> = translation
            .blocks
            .iter()
            .map(|block| (block.start, block.instructions.len()))
            .collect();
        for (window, starts) in &long {
            let outside: usize = starts
                .iter()
                .filter(|start| *start >> 10 != *window)
                .map(|start| sizes[start])
                .sum();
            assert!(outside <= WINDOW_EXTENSION_LIMIT, "{window:#x}: {outside}");
        }
        // A straight run leaves each window once either way: no copies.
        assert_eq!(long, window_blocks(&translation, 16, &|_| false));
    }

    #[test]
    fn long_windows_summarize_but_add_no_window_call_targets() {
        let (translation, at) = crossing_function();
        let active = |_: u64| Some(false);
        // Without long windows the callee leaves its window early: no
        // summary without early exits.
        assert!(!window_call_summaries(&translation, &active).contains_key(&at(252)));
        // Its long window's summary covers the loop across the edge...
        let long = window_blocks(&translation, 16, &|_| true);
        let summaries = window_call_summaries_in(&translation, &active, &long);
        let x = |n: u32| 1u64 << n;
        let (touched, writes) = summaries[&at(252)];
        assert_eq!(writes, x(1) | x(2) | x(3) | x(4) | DIRTY_NZCV);
        assert_eq!(touched, writes | x(30));
        // ...but window calls keep plain windows' targets.
        assert!(!window_call_targets(&translation, &active, &long).contains_key(&at(252)));
        let options = EmitOptions {
            long_windows: true,
            window_calls: true,
            ..EmitOptions::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, options);
        assert!(!regions[0].1.contains("let called = enter_window_4(m);"));
    }

    /// A BL at 0x1000 to a switch at 0x1008 through a halfword jump table
    /// in the code (as `tests/window_calls.rs`'s program has it).
    fn switch_program() -> Translation {
        let b = |from: u32, to: u32| 0x1400_0000 | (to.wrapping_sub(from) & 0x03ff_ffff);
        let adr = |from: u32, to: u32, rd: u32| {
            let delta = to.wrapping_sub(from);
            0x1000_0000 | ((delta & 3) << 29) | (((delta >> 2) & 0x7_ffff) << 5) | rd
        };
        let mut words = vec![bl(0x1000, 0x1008), 0xd400_00e1];
        let mut switch = vec![
            0x1200_0411,        // and w17, w0, #3
            adr(4, 4 * 15, 16), // adr x16, table
            0x7871_7a09,        // ldrh w9, [x16, x17, lsl #1]
            adr(12, 4 * 6, 3),  // adr x3, cases
            0x8b09_0863,        // add x3, x3, x9, lsl #2
            0xd61f_0060,        // br x3
        ];
        for case in 0..4u32 {
            switch.push(0x9100_0000 | ((case + 1) << 10)); // add x0, x0, #case+1
            switch.push(b(switch.len() as u32, 14));
        }
        switch.push(0xd65f_03c0);
        switch.extend([2 << 16, 4 | (6 << 16)]);
        words.extend(switch);
        discover(&[region(&words)], &[0x1000], words.len()).unwrap()
    }

    /// A function whose last block is a BL at the end of its 1 KiB region:
    /// the call returns past its body (into the next region), to a block no
    /// function starts at, so it gets no resume function (it once panicked
    /// looking that block up).
    #[test]
    fn a_call_returning_past_the_function_gets_no_resume_function() {
        let mut words = vec![0u32; 0x130];
        words[0] = 0x9400_0000 | 0xff; // 0x1000: bl F (0x13fc)
        words[1] = 0xd400_00e1; // 0x1004: svc #7
        words[0xff] = 0x9400_0000 | 0x3; // 0x13fc: F: bl G (0x1408)
        words[0x100] = 0x9100_0400; // 0x1400: add x0, x0, #1 (F's return point)
        words[0x101] = 0xd65f_03c0; // 0x1404: ret
        // 0x1408: G, too long to run inlined: 30 ADDs, RET.
        words[0x102..0x102 + 30].fill(0x9100_0400);
        words[0x102 + 30] = 0xd65f_03c0;
        let translation = discover(&[region(&words)], &[0x1000], words.len()).unwrap();
        let options = EmitOptions {
            functions: true,
            function_table: true,
            call_summaries: true,
            transitive_summaries: true,
            regalloc: true,
            regalloc_resume_loops: true,
            regalloc_resume_returns: true,
            ..EmitOptions::default()
        };
        for crates in [false, true] {
            let (_, regions) = emit_rust_split_with(
                &translation,
                10,
                EmitOptions {
                    regalloc_crates: crates,
                    ..options
                },
            );
            let text: String = regions.iter().map(|(_, source)| source.as_str()).collect();
            // F is structured, and nothing runs from its return point.
            let f = &text[text.find("pub fn run_function_13fc(").unwrap()..];
            assert!(f[..f.find("\npub fn ").unwrap_or(f.len())].contains("n: &mut u64"));
            assert!(!text.contains("pub fn run_function_1400("));
        }
    }

    #[test]
    fn only_helpers_handed_the_whole_cpu_are_wrapped() {
        // A Q pair's code (`direct_q_pairs`): methods on CPU fields, not
        // helpers taking the CPU.
        let pair = "{ let mut bytes = [0u8; 32]; bytes[..16].copy_from_slice(&m.cpu.vectors[7].to_le_bytes()); bytes[16..].copy_from_slice(&m.cpu.vectors[8].to_le_bytes()); }";
        assert_eq!(wrap_cpu_helpers(pair, "S;", "L;"), pair);
        // A field of the CPU by reference to a free function: not the CPU.
        let field = "let x = helper(&m.cpu.vectors[3]);";
        assert_eq!(wrap_cpu_helpers(field, "S;", "L;"), field);
        // A helper taking the CPU, beside a pair on the same line.
        let both = format!("{pair} echora_guest::simd::vec_fp(&mut m.cpu, 1, 2)?;");
        assert_eq!(
            wrap_cpu_helpers(&both, "S; ", "L; "),
            format!(
                "{pair} {{ S; let called = echora_guest::simd::vec_fp(&mut m.cpu, 1, 2); L; called? }};"
            )
        );
        assert_eq!(
            wrap_cpu_helpers("let v = read(&m.cpu);", "S; ", "L; "),
            "let v = { S; let called = read(&m.cpu); called };"
        );
    }

    #[test]
    fn a_function_with_two_loop_entries_respects_the_rust_size_cap() {
        // The loop can start at either ADD or CBNZ. It needs a match
        // fallback when the structured emitter declines it.
        let words = [
            0x9400_0002, // bl F
            0xd400_00e1, // svc
            0xb400_0040, // F: cbz x0, +8
            0x9100_0421, // add x1, x1, #1
            0xb5ff_ffe1, // cbnz x1, -4
            0xd65f_03c0, // ret
        ];
        let translation = discover(&[region(&words)], &[0x1000], words.len()).unwrap();
        let text = |limit| {
            let options = EmitOptions {
                functions: true,
                function_table: true,
                regalloc: true,
                regalloc_function_bytes: limit,
                ..EmitOptions::default()
            };
            let (_, regions) = emit_rust_split_with(&translation, 16, options);
            regions
                .into_iter()
                .map(|(_, source)| source)
                .collect::<String>()
        };
        let ordinary = text(0);
        assert!(ordinary.contains("pub fn run_function_1008(m:"));
        let capped = text(1);
        assert!(capped.contains("pub fn run_function_1008(_m:"));
    }

    #[test]
    fn a_function_over_the_caps_runs_in_structured_pieces() {
        // 0x1000: bl F; svc. F (0x1008): a loop of 800 `cbz x0, +8; add
        // x1, x1, #1` pairs (1,600 blocks, past REGALLOC_BLOCK_LIMIT), then
        // `subs x2, x2, #1; b.ne F; ret`.
        const PAIRS: usize = 800;
        let mut words = vec![0x9400_0002, 0xd400_00e1];
        for _ in 0..PAIRS {
            words.push(0xb400_0040); // cbz x0, +8
            words.push(0x9100_0421); // add x1, x1, #1
        }
        words.push(0xf100_0442); // subs x2, x2, #1
        let back = (-(2 * PAIRS as i32 + 1)) as u32 & 0x7_ffff;
        words.push(0x5400_0001 | (back << 5)); // b.ne F
        words.push(0xd65f_03c0); // ret
        let translation = discover(&[region(&words)], &[0x1000], words.len()).unwrap();
        let options = EmitOptions {
            functions: true,
            function_table: true,
            call_summaries: true,
            transitive_summaries: true,
            regalloc: true,
            regalloc_function_bytes: 100_000,
            ..EmitOptions::default()
        };
        let text = |options: EmitOptions| -> String {
            let (_, regions) = emit_rust_split_with(&translation, 16, options);
            regions.iter().map(|(_, source)| source.as_str()).collect()
        };
        // Past the block limit: not lifted at all.
        assert!(!text(options).contains("pub fn run_function_1008("));
        let split = text(EmitOptions {
            regalloc_split_capped: true,
            ..options
        });
        let driver = &split[split.find("pub fn run_function_1008(").unwrap()..];
        assert!(
            split[..split.find("pub fn run_function_1008(").unwrap()]
                .ends_with("#[inline(never)]\n")
        );
        assert!(driver.starts_with(
            "pub fn run_function_1008(m: &mut Machine) -> Result<(), Trap> {\nloop {"
        ));
        let pieces = split.matches("fn run_piece_1008_").count();
        assert!(pieces > 2, "{pieces} pieces");
        // Every piece is structured, and the driver runs each.
        assert_eq!(
            split.matches("n: &mut u64) -> Result<(), Trap>").count() - 1,
            pieces
        );
        assert_eq!(driver.matches("=> { run_piece_1008_").count(), pieces);
        assert_eq!(take_split_functions(), vec![0x1008]);
    }

    #[test]
    fn lifted_functions_hold_their_jump_tables_cases() {
        let translation = switch_program();
        let br = 0x1008 + 4 * 5;
        let cases = &translation.jump_table_cases[&br];
        assert_eq!(cases.len(), 4);
        let lifted = functions(&translation, 16);
        for case in cases {
            assert!(lifted[&0x1008].contains(case), "{case:#x}");
        }
        // Every exit is the RET, so the switch gets a summary.
        let x = |n: u32| 1u64 << n;
        let (touched, writes) = leaf_summaries(&translation, &lifted)[&0x1008];
        assert_eq!(writes, x(0) | x(3) | x(9) | x(16) | x(17));
        assert_eq!(touched, writes | x(30));
        assert!(transitive_summaries(&translation, &lifted, 16, true).contains_key(&0x1008));
    }

    #[test]
    fn transitive_summaries_stop_at_the_depth_limit() {
        // A caller, then 20 functions each calling the next with a frame.
        const CHAIN: u64 = 20;
        let at = |index: u64| 0x1000 + 4 * index;
        let function = |i: u64| at(2 + 4 * i);
        let mut words = vec![bl(at(0), function(0)), 0xd400_00e1];
        for i in 0..CHAIN {
            if i + 1 == CHAIN {
                words.extend([0xd503_201f, 0xd503_201f, 0xd503_201f, 0xd65f_03c0]);
            } else {
                words.extend([
                    0xa9bf_7bfd,
                    bl(function(i) + 4, function(i + 1)),
                    0xa8c1_7bfd,
                    0xd65f_03c0,
                ]);
            }
        }
        let translation = discover(&[region(&words)], &[at(0)], words.len()).unwrap();
        let lifted = functions(&translation, 16);
        let summaries = transitive_summaries(&translation, &lifted, 16, true);
        for i in 0..CHAIN {
            // Function i nests CHAIN - i deep.
            let depth = (CHAIN - i) as u32;
            assert_eq!(
                summaries.contains_key(&function(i)),
                depth <= WINDOW_CALL_DEPTH_LIMIT,
                "{i}"
            );
        }
    }

    #[test]
    fn call_summaries_audit_audits_every_summarized_function_call() {
        let translation = switch_program();
        let options = EmitOptions {
            functions: true,
            function_table: true,
            call_summaries: true,
            transitive_summaries: true,
            ..EmitOptions::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, options);
        assert!(regions[0].1.contains("let called = function_at(0)(m);"));
        assert!(!regions[0].1.contains("summary audit"));
        let (_, regions) = emit_rust_split_with(
            &translation,
            16,
            EmitOptions {
                call_summaries_audit: true,
                ..options
            },
        );
        let source = &regions[0].1;
        assert!(source.contains("summary audit: the call at 0x1000 (function_at(0))"));
        assert!(!source.contains("let called = function_at(0)(m); r."));
    }

    #[test]
    fn window_call_summaries_cover_callees_and_refuse_blr_svc_and_cycles() {
        let at = |index: u64| 0x1000 + 4 * index;
        let words = [
            bl(at(0), at(4)),   // caller: A
            bl(at(1), at(6)),   // B
            bl(at(2), at(9)),   // C
            0xd400_00e1,        // svc #7
            0x9100_0421,        // A: add x1, x1, #1
            0xd65f_03c0,        // ret
            0xd63f_0040,        // B: blr x2
            0xd65f_03c0,        // ret
            0xd400_0061,        // E: svc #3 (called by nothing but F)
            0xa9bf_7bfd,        // C: stp x29, x30, [sp, #-16]!
            bl(at(10), at(4)),  // bl A
            0xa8c1_7bfd,        // ldp x29, x30, [sp], #16
            0xd65f_03c0,        // ret
            bl(at(13), at(13)), // D: bl D
            0xd65f_03c0,        // ret
            bl(at(15), at(8)),  // F: bl E
            0xd65f_03c0,        // ret
        ];
        let translation =
            discover(&[region(&words)], &[at(0), at(13), at(15)], words.len()).unwrap();
        let summaries = window_call_summaries(&translation, &|_| Some(true));
        let x = |n: u32| 1u64 << n;
        assert_eq!(summaries.get(&at(4)), Some(&(x(1) | x(30), x(1))));
        let (touched, writes) = summaries[&at(9)];
        assert_eq!(writes, x(1) | x(29) | x(30) | DIRTY_SP);
        assert_eq!(touched, writes);
        // BLR, a cycle, an SVC and a call of a target without a summary.
        for none in [at(6), at(13), at(8), at(15)] {
            assert!(!summaries.contains_key(&none), "{none:#x}");
        }
        // No region with window calls: none.
        assert!(window_call_summaries(&translation, &|_| None).is_empty());

        let options = EmitOptions {
            window_calls: true,
            ..EmitOptions::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, options);
        let source = &regions[0].1;
        assert!(source.contains("pub fn enter_window_4("));
        assert!(source.contains("let called = enter_window_4(m);"));
        assert!(source.contains("return m.finish_block();"));
        let (_, plain) = emit_rust_split_with(&translation, 16, EmitOptions::default());
        assert!(!plain[0].1.contains("enter_window_"));
        assert!(!plain[0].1.contains("return m.finish_block();"));
        // Not with structured emission or lifted functions.
        for options in [
            EmitOptions {
                structured: true,
                ..options
            },
            EmitOptions {
                functions: true,
                ..options
            },
        ] {
            let (root, regions) = emit_rust_split_with(&translation, 16, options);
            assert!(!regions[0].1.contains("enter_window_"));
            assert!(!root.contains("WINDOW_CALL_TABLE"));
        }
    }

    /// A traced block (`ECHORA_TRACE_PCS`, read once per process) gets no
    /// summary, nor do its callers; checked in a child process.
    #[test]
    fn window_call_summaries_refuse_traced_blocks() {
        let at = |index: u64| 0x1000 + 4 * index;
        if std::env::var_os("ECHORA_TRACE_PCS").is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "codegen::tests::window_call_summaries_refuse_traced_blocks",
                    "--exact",
                    "--test-threads=1",
                ])
                .env("ECHORA_TRACE_PCS", format!("{:#x}", at(7)))
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        assert!(traced_pcs().contains(&at(7)));
        let words = [
            bl(at(0), at(3)), // caller: A
            bl(at(1), at(5)), // B
            0xd400_00e1,      // svc #7
            0x9100_0421,      // A: add x1, x1, #1
            0xd65f_03c0,      // ret
            bl(at(5), at(7)), // B: bl C
            0xd65f_03c0,      // ret
            0x9100_0442,      // C (traced): add x2, x2, #1
            0xd65f_03c0,      // ret
        ];
        let translation = discover(&[region(&words)], &[at(0)], words.len()).unwrap();
        let summaries = window_call_summaries(&translation, &|_| Some(true));
        assert!(summaries.contains_key(&at(3)));
        assert!(!summaries.contains_key(&at(7)), "the traced block");
        assert!(!summaries.contains_key(&at(5)), "its caller");
        let options = EmitOptions {
            window_calls: true,
            ..EmitOptions::default()
        };
        let (_, regions) = emit_rust_split_with(&translation, 16, options);
        assert!(regions[0].1.contains("m.trace_hit();"));
    }

    #[test]
    fn window_call_chains_stop_at_the_depth_limit() {
        // A caller, then 18 functions each keeping a frame and calling the
        // next, the last a leaf.
        const CHAIN: u64 = 18;
        let at = |index: u64| 0x1000 + 4 * index;
        let function = |i: u64| at(2 + 4 * i);
        let mut words = vec![bl(at(0), function(0)), 0xd400_00e1];
        for i in 0..CHAIN {
            if i + 1 == CHAIN {
                words.extend([0x9100_0421, 0xd65f_03c0, 0xd503_201f, 0xd503_201f]);
            } else {
                let call = function(i) + 4;
                words.extend([
                    0xa9bf_7bfd,
                    bl(call, function(i + 1)),
                    0xa8c1_7bfd,
                    0xd65f_03c0,
                ]);
            }
        }
        let translation = discover(&[region(&words)], &[at(0)], words.len()).unwrap();
        let summaries = window_call_summaries(&translation, &|_| Some(true));
        for i in 0..CHAIN {
            let depth = (CHAIN - i) as u32;
            assert_eq!(
                summaries.contains_key(&function(i)),
                depth <= WINDOW_CALL_DEPTH_LIMIT,
                "function {i}"
            );
        }
    }

    #[test]
    fn an_indirect_branch_in_a_window_call_reaches_the_whole_window() {
        let at = |index: u64| 0x1000 + 4 * index;
        // The caller in the next window: the BR may reach any block of
        // A's window (one with the caller's BL to A would be a cycle).
        let mut words = vec![0xd503_201f; 258];
        words[0] = 0x9100_0842; // add x2, x2, #2
        words[1] = 0xd65f_03c0; // ret
        words[3] = 0xd61f_0060; // A: br x3
        words[4] = 0x9100_0421; // add x1, x1, #1 (the BR's possible target)
        words[5] = 0xd65f_03c0; // ret
        words[256] = bl(at(256), at(3));
        words[257] = 0xd400_00e1;
        let translation =
            discover(&[region(&words)], &[at(256), at(0), at(4)], words.len()).unwrap();
        let summaries = window_call_summaries(&translation, &|_| Some(true));
        let (touched, writes) = summaries[&at(3)];
        let x = |n: u32| 1u64 << n;
        // X1 and X2 from the blocks the BR may reach, X3 from the BR.
        assert_eq!(writes, x(1) | x(2));
        assert_eq!(touched, x(1) | x(2) | x(3) | x(30));
        // The BR may leave the window: only with early exits allowed.
        assert!(window_call_summaries(&translation, &|_| Some(false)).is_empty());
        let plain_windows = window_blocks(&translation, 16, &|_| false);
        let report = window_call_report(&translation, 16, &|_| Some(false), &plain_windows);
        assert_eq!((report.targets, report.early_exit_only_targets), (0, 1));
        let report = window_call_report(&translation, 16, &|_| Some(true), &plain_windows);
        assert_eq!((report.targets, report.early_exit_targets), (1, 1));
    }

    use crate::defuse;

    /// The comma-separated arguments of the call whose `(` is at the start
    /// of `text`, split at the top level.
    fn call_arguments(text: &str) -> Vec<String> {
        let mut depth = 0;
        let mut arguments = vec![String::new()];
        for c in text.chars() {
            match c {
                '(' | '[' | '{' => {
                    depth += 1;
                    if depth == 1 {
                        continue;
                    }
                }
                ')' | ']' | '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                ',' if depth == 1 => {
                    arguments.push(String::new());
                    continue;
                }
                _ => {}
            }
            arguments.last_mut().unwrap().push(c);
        }
        arguments.iter().map(|a| a.trim().to_owned()).collect()
    }

    /// The general registers, SP and NZCV the emitted Rust `body` of one
    /// instruction reads and writes in the `Core`: `m.cpu.regs[n]`,
    /// `m.cpu.sp`, `m.cpu.nzcv`, the flag operations and the helpers in
    /// `READS_REGISTERS`/`WRITES_REGISTERS`/`USES_FLAGS` (by their
    /// register arguments), or a description of an access it cannot place.
    fn body_accesses(body: &str) -> Result<(defuse::Regs, defuse::Regs), String> {
        use defuse::Regs;
        let (mut reads, mut writes) = (Regs::NONE, Regs::NONE);
        let number = |text: &str| -> Result<u8, String> {
            text.parse::<u8>()
                .map_err(|_| format!("a register number that is not a literal: {text:?}"))
        };
        // How the place just before `rest` is used: (read, written).
        let usage = |before: &str, rest: &str| -> (bool, bool) {
            let rest = rest.trim_start();
            let compound = ["+=", "-=", "|=", "&=", "^=", "<<=", ">>=", "*="];
            if before.ends_with("&mut ") || compound.iter().any(|op| rest.starts_with(op)) {
                (true, true)
            } else if rest.starts_with('=') && !rest.starts_with("==") {
                (false, true)
            } else {
                (true, false)
            }
        };
        for (at, _) in body.match_indices("m.cpu.regs[") {
            let rest = &body[at + 11..];
            let close = rest.find(']').unwrap();
            let n = number(&rest[..close])?;
            let (read, written) = usage(&body[..at], &rest[close + 1..]);
            if read {
                reads.add_gpr(n);
            }
            if written {
                writes.add_gpr(n);
            }
        }
        for (at, _) in body.match_indices("m.cpu.regs") {
            if !body[at + 10..].starts_with('[') {
                return Err("the whole register file".to_owned());
            }
        }
        for (field, is_sp) in [("m.cpu.sp", true), ("m.cpu.nzcv", false)] {
            for (at, _) in body.match_indices(field) {
                let rest = &body[at + field.len()..];
                if rest.starts_with(|c: char| c.is_alphanumeric() || c == '_') {
                    continue;
                }
                let (read, written) = usage(&body[..at], rest);
                let (r, w) = if is_sp {
                    (&mut reads.sp, &mut writes.sp)
                } else {
                    (&mut reads.nzcv, &mut writes.nzcv)
                };
                *r |= read;
                *w |= written;
            }
        }
        for (at, _) in body.match_indices("m.cpu.read_reg(") {
            let arguments = call_arguments(&body[at + 14..]);
            let n = number(&arguments[0])?;
            if n == 31 && arguments[2] == "true" {
                reads.sp = true;
            } else {
                reads.add_gpr(n);
            }
        }
        for (at, _) in body.match_indices("m.cpu.write_reg(") {
            let arguments = call_arguments(&body[at + 15..]);
            let n = number(&arguments[0])?;
            if n == 31 && arguments[2] == "true" {
                writes.sp = true;
            } else {
                writes.add_gpr(n);
            }
        }
        // Flag operations: (name, reads NZCV, writes NZCV, index of the
        // `flags` argument that decides the write, if any).
        let flag_operations: [(&str, bool, bool, Option<usize>); 6] = [
            ("m.cpu.add_sub(", false, true, Some(4)),
            ("m.cpu.add_with_carry(", false, true, Some(4)),
            ("m.cpu.condition(", true, false, None),
            ("m.cpu.logical_flags(", false, true, None),
            ("m.cpu.conditional_compare(", true, true, None),
            ("m.cpu.conditional_compare_negative(", true, true, None),
        ];
        for (name, read, written, flags) in flag_operations {
            for (at, _) in body.match_indices(name) {
                let arguments = call_arguments(&body[at + name.len() - 1..]);
                reads.nzcv |= read;
                writes.nzcv |= written
                    && flags.is_none_or(|index| {
                        arguments.get(index).map(String::as_str) != Some("false")
                    });
            }
        }
        for helper in USES_FLAGS {
            if body.contains(helper) {
                // FCMP writes NZCV, FCCMP reads and writes it, FCSEL reads it.
                reads.nzcv |= !helper.contains("fp_compare(");
                writes.nzcv |= !helper.contains("fp_select(");
            }
        }
        // SIMD helpers taking `(&mut m.cpu, rd, rn, ..)`: the general
        // register each reads (rn) or writes (rd); 31 is the zero register.
        let simd_helpers: [(&str, bool); 9] = [
            ("::fp_move_from_general(", false),
            ("::int_to_fp(", false),
            ("::int_to_fp_fixed(", false),
            ("::insert_general(", false),
            ("::dup_general(", false),
            ("::fp_move_to_general(", true),
            ("::fp_to_int(", true),
            ("::move_to_general(", true),
            ("::fp_to_fixed(", true),
        ];
        for (name, writes_rd) in simd_helpers {
            for (at, _) in body.match_indices(name) {
                let arguments = call_arguments(&body[at + name.len() - 1..]);
                if writes_rd {
                    writes.add_gpr(number(&arguments[1])?);
                } else {
                    reads.add_gpr(number(&arguments[2])?);
                }
            }
        }
        if body.contains("m.cpu.strip_lr_instruction_pac(")
            || body.contains("pauth_disabled_return(")
        {
            reads.add_gpr(30);
        }
        if body.contains("strip_lr_instruction_pac(") {
            writes.add_gpr(30);
        }
        for (at, _) in body.match_indices("m.cpu.strip_pac(") {
            let n = number(&call_arguments(&body[at + 15..])[0])?;
            reads.add_gpr(n);
            writes.add_gpr(n);
        }
        // Anything else handed the whole `Cpu` must be a helper known not
        // to touch these (vector and FP helpers, which take V numbers).
        for (at, _) in body.match_indices("&mut m.cpu") {
            let rest = &body[at + 10..];
            if rest.starts_with('.') {
                continue;
            }
            let call = body[..at].rfind(|c: char| !(c.is_alphanumeric() || "_:(".contains(c)));
            let name = &body[call.map_or(0, |c| c + 1)..at];
            let known_gpr = simd_helpers
                .iter()
                .any(|(helper, _)| name.ends_with(&helper[2..]));
            let known_flags = USES_FLAGS.iter().any(|helper| name.ends_with(&helper[6..]));
            if !known_gpr && !known_flags && !name.contains("simd::") && !name.contains("simd_") {
                return Err(format!("the Cpu handed to {name:?}"));
            }
        }
        Ok((reads, writes))
    }

    #[test]
    fn body_accesses_reads_the_emitted_forms() {
        let (reads, writes) = body_accesses(
            "m.cpu.regs[3] = m.cpu.regs[4] + 1; m.cpu.regs[5] += 1; let f = m.cpu.nzcv; m.cpu.sp = m.cpu.read_reg(31, 64, true); m.cpu.write_reg(7, 64, false, m.cpu.add_sub(1, 2, false, 64, false));",
        )
        .unwrap();
        let x = |ns: &[u8]| ns.iter().fold(0u32, |set, n| set | 1 << n);
        assert_eq!((reads.gpr, reads.sp, reads.nzcv), (x(&[4, 5]), true, true));
        assert_eq!(
            (writes.gpr, writes.sp, writes.nzcv),
            (x(&[3, 5, 7]), true, false)
        );
        assert!(
            body_accesses("simd::fp_to_int(&mut m.cpu, 9, 1, 64, x, y, z)?;")
                .unwrap()
                .1
                .has_gpr(9)
        );
        assert!(body_accesses("helper(&mut m.cpu);").is_err());
        assert!(body_accesses("m.cpu.regs[n] = 0;").is_err());
    }

    /// Window calls keep the registers outside a callee's summary in the
    /// caller's locals, so `defuse::effects` must cover every general
    /// register, SP and NZCV access of every instruction's emitted Rust.
    /// Checked on random words over every value of the top 16 bits (each
    /// encoding class) and fully random words, in both PC forms.
    #[test]
    fn defuse_effects_cover_every_emitted_register_access() {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut random = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut words = Vec::new();
        for high in 0..1u32 << 16 {
            for _ in 0..12 {
                words.push(high << 16 | (random() as u32 & 0xffff));
            }
        }
        for high in 0..1u32 << 21 {
            words.push(high << 11 | (random() as u32 & 0x7ff));
        }
        // System instructions (MRS, MSR, SYS, hints, barriers) by every
        // operand field.
        for system in 0..1u32 << 17 {
            words.push(0xd500_0000 | system << 5 | (random() as u32 & 31));
            words.push(0xd500_0000 | system << 5 | 31);
        }
        // Data processing with one source (REV, CLZ, PAC, AUT, XPAC), by
        // every opcode and Rn field.
        for opcode in 0..1u32 << 16 {
            words.push(0xdac0_0000 | opcode << 5 | (random() as u32 & 31));
            words.push(0x5ac0_0000 | opcode << 5 | (random() as u32 & 31));
        }
        // Branches to registers (BR, BLR, RET and their PAC forms), by
        // every opcode field, with zero, all-ones and random low fields.
        for opcode in 0..1u32 << 15 {
            let rn = (random() as u32 & 31) << 5;
            for low in [0, 31, random() as u32 & 31] {
                words.push(0xd600_0000 | opcode << 10 | rn | low);
                words.push(0xd600_0000 | opcode << 10 | 30 << 5 | low);
                words.push(0xd600_0000 | opcode << 10 | 31 << 5 | low);
            }
        }
        for _ in 0..400_000 {
            words.push(random() as u32);
        }
        let mut variants: BTreeMap<String, usize> = BTreeMap::new();
        let mut failures: BTreeMap<String, String> = BTreeMap::new();
        let pc = 0x10_0000u64;
        for word in words {
            let instruction = aarch64::decode(word, pc);
            if matches!(
                instruction,
                Instruction::Undefined | Instruction::Unsupported
            ) {
                continue;
            }
            let debug = format!("{instruction:?}");
            let variant = debug[..debug.find([' ', '(', '{']).unwrap_or(debug.len())].to_owned();
            let detail = match &instruction {
                Instruction::Simd(op) => {
                    let op = format!("{op:?}");
                    op[..op.find([' ', '(', '{']).unwrap_or(op.len())].to_owned()
                }
                _ => String::new(),
            };
            *variants.entry(format!("{variant} {detail}")).or_default() += 1;
            let effects = defuse::effects(&instruction);
            let record = TranslatedInstruction {
                pc,
                word,
                instruction,
            };
            for local_pc in [false, true] {
                let mut body = String::new();
                emit_instruction_body(&mut body, &record, true, local_pc);
                let problem = match body_accesses(&body) {
                    Err(problem) => Some(problem),
                    Ok((reads, writes)) => {
                        let missing_reads = reads.difference(effects.reads);
                        let missing_writes = writes.difference(effects.writes);
                        (!missing_reads.is_empty() || !missing_writes.is_empty()).then(|| {
                            format!("reads {missing_reads:?} and writes {missing_writes:?} outside the effects")
                        })
                    }
                };
                if let Some(problem) = problem {
                    failures
                        .entry(format!("{variant} {detail}"))
                        .or_insert_with(|| {
                            format!("{word:#010x} {:?}: {problem}\n{body}", record.instruction)
                        });
                }
            }
        }
        println!("{} instruction kinds checked:", variants.len());
        for (variant, count) in &variants {
            println!("  {variant}: {count}");
        }
        assert!(variants.len() > 110, "too few instruction kinds");
        assert!(
            failures.is_empty(),
            "{} instruction kinds access registers outside defuse::effects:\n{}",
            failures.len(),
            failures.values().cloned().collect::<Vec<_>>().join("\n")
        );
    }
}
