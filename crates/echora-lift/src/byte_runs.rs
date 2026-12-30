//! Unrolled byte comparisons. On a continuing edge the bytes are equal,
//! and nonzero if the code tests for termination. A following comparison
//! overwrites both bytes, the flags, and any selected comparison result.
//! Perform the original loads up to the first exit, then compute the live
//! registers and flags once, for the last pair that actually executed.
//!
//! Word loads are limited to two independently checked page interiors.
//! The scalar fallback never reads beyond a mismatch or terminator.

use super::*;
use Instruction::*;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Load {
    reg: u8,
    base: u8,
    offset: i64,
}

fn load(i: &Instruction) -> Option<Load> {
    match *i {
        LoadStore {
            rt: reg @ 0..=30,
            rn: base @ 0..=30,
            bytes: 1,
            op:
                MemoryOp::Load {
                    signed: false,
                    bits: 32,
                },
            address:
                Address::Immediate {
                    offset,
                    writeback: Writeback::None,
                },
        } => Some(Load { reg, base, offset }),
        _ => None,
    }
}

/// For a signed comparison result, CSNEG selects a value or its
/// negation, CSEL keeps the previous result on equality.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ResultRegs {
    tmp: u8,
    sign: u8,
    result: u8,
    condition: u8,
    clear: bool,
}

#[derive(Clone, Copy)]
struct Pair {
    a: Load,
    b: Load,
    result: Option<ResultRegs>,
    test_zero: bool,
    /// When the left byte is zero, a CCMP may supply its own flags.
    zero_flags: Option<u8>,
    normal_steps: u64,
    zero_steps: u64,
    exit: u64,
    next: u64,
}

type Blocks<'a> = BTreeMap<u64, &'a BasicBlock>;

fn cmp(i: &Instruction, a: u8, b: u8) -> bool {
    matches!(*i, AddSubShifted {rd:31,rn,rm,bits:32,shift:0,amount:0,subtract:true,flags:true} if rn==a && rm==b)
}

fn instructions(block: &BasicBlock) -> Vec<&Instruction> {
    block.instructions.iter().map(|i| &i.instruction).collect()
}

fn next(block: &BasicBlock) -> Option<u64> {
    block.instructions.last()?.pc.checked_add(4)
}

fn pair(blocks: &Blocks<'_>, pc: u64) -> Option<Pair> {
    let block = *blocks.get(&pc)?;
    let a = load(&block.instructions.first()?.instruction)?;
    let first = instructions(block);
    let mut join = block;
    let joined;
    // CBZ may select a zero result before the second load. The zero
    // arm must do just that and rejoin at the very same load.
    let (clear, right) = match first.as_slice() {
        [
            _,
            CompareBranch {
                rt,
                nonzero: false,
                target,
                ..
            },
        ] if *rt == a.reg => {
            let side = *blocks.get(target)?;
            let branch = instructions(side);
            let [
                LogicalShifted {
                    rd,
                    rn: 31,
                    rm: 31,
                    bits: 32,
                    op: LogicalOp::Orr,
                    invert: false,
                    ..
                },
                Branch {
                    target: to,
                    link: false,
                },
            ] = branch.as_slice()
            else {
                return None;
            };
            if *to != next(block)? {
                return None;
            }
            join = *blocks.get(to)?;
            joined = instructions(join);
            (Some(*rd), joined.as_slice())
        }
        [_, rest @ ..] => (None, rest),
        _ => return None,
    };
    let [second, compare, rest @ ..] = right else {
        return None;
    };
    let b = load(second)?;
    if !cmp(compare, a.reg, b.reg) {
        return None;
    }
    let (result, tail) = match rest {
        [
            Select {
                rd: tmp,
                rn,
                rm,
                bits: 32,
                operation: 3,
                condition,
            },
            Select {
                rd,
                rn: prev,
                rm: other,
                bits: 32,
                condition: 0,
                operation: 0,
            },
            tail @ ..,
        ] if rn == rm && rd == prev && tmp == other && clear.is_none_or(|r| r == *rd) => (
            Some(ResultRegs {
                tmp: *tmp,
                sign: *rn,
                result: *rd,
                condition: *condition,
                clear: clear.is_some(),
            }),
            tail,
        ),
        _ if clear.is_none() => (None, rest),
        _ => return None,
    };
    // Operands are loop invariant and all the scratch registers distinct.
    let mut written = vec![a.reg, b.reg];
    if let Some(r) = result {
        written.extend([r.tmp, r.result]);
        if written.contains(&r.sign) || r.sign == 31 {
            return None;
        }
    }
    if written
        .iter()
        .enumerate()
        .any(|(i, &r)| r == 31 || r == a.base || r == b.base || written[..i].contains(&r))
    {
        return None;
    }
    let common = 1 + right.len() as u64 + u64::from(clear.is_some());
    let zero_steps = common + 2 * u64::from(clear.is_some());
    let mut normal_steps = common;
    let mut fall = next(join)?;
    let mut zero_flags = None;
    let (exit, test_zero) = match tail {
        [
            BranchCond {
                target,
                condition: 1,
            },
        ] if clear.is_none() => (*target, false),
        [
            CompareBranch {
                rt,
                nonzero: false,
                target,
                ..
            },
        ] if *rt == a.reg => {
            let test = *blocks.get(&fall)?;
            let end = instructions(test);
            let [
                compare,
                BranchCond {
                    target: exit,
                    condition: 1,
                },
            ] = end.as_slice()
            else {
                return None;
            };
            if target != exit || !cmp(compare, a.reg, b.reg) {
                return None;
            }
            normal_steps += 2;
            fall = next(test)?;
            (*exit, true)
        }
        [
            AddSubImmediate {
                rd: 31,
                rn,
                bits: 32,
                immediate: 0,
                subtract: true,
                flags: true,
            },
            ConditionalCompare {
                rn: left,
                rhs: CompareOperand::Register(right),
                bits: 32,
                condition: 1,
                nzcv,
            },
            BranchCond {
                target,
                condition: 1,
            },
        ] if *rn == a.reg && *left == a.reg && *right == b.reg && nzcv & 4 == 0 => {
            zero_flags = Some(*nzcv);
            (*target, true)
        }
        _ => return None,
    };
    Some(Pair {
        a,
        b,
        result,
        test_zero,
        zero_flags,
        zero_steps,
        normal_steps,
        exit,
        next: fall,
    })
}

pub(super) struct Run {
    pairs: Vec<Pair>,
    pub(super) exit: u64,
    pub(super) next: u64,
    pub(super) longest: u64,
}

impl Run {
    fn from(blocks: &Blocks<'_>, pc: u64) -> Option<Self> {
        let first = pair(blocks, pc)?;
        let mut pairs = vec![first];
        let mut cost = first.normal_steps;
        let mut longest = cost.max(first.zero_steps);
        let mut next = first.next;
        // Bound code size even for very large unrolled loops.
        while pairs.len() < 8
            && let Some(other) = pair(blocks, next)
        {
            let adjacent = |one: Load, two: Load| {
                one.reg == two.reg
                    && one.base == two.base
                    && one.offset.checked_add(pairs.len() as i64) == Some(two.offset)
            };
            if other.exit != first.exit
                || other.result != first.result
                || other.test_zero != first.test_zero
                || !adjacent(first.a, other.a)
                || !adjacent(first.b, other.b)
            {
                break;
            }
            longest = longest
                .max(cost + other.zero_steps)
                .max(cost + other.normal_steps);
            cost += other.normal_steps;
            next = other.next;
            pairs.push(other);
        }
        (pairs.len() >= 2).then_some(Self {
            pairs,
            exit: first.exit,
            next,
            longest,
        })
    }

    /// The first byte of each input is always read. For ordinary guest RAM
    /// on x86-64 a single unaligned word load stays under exactly the same
    /// page protections when the whole word shares its first byte's page.
    /// At an edge keep the original short-circuit loads, even for a pair
    /// that would only cross one of the two page boundaries.
    fn word_arm(&self, out: &mut String) {
        use echora_guest::memory::PAGE_SIZE;
        let width = self.pairs.len();
        let first = self.pairs[0];
        let plain_three = width == 3 && !first.test_zero && first.result.is_none();
        if !plain_three && !matches!(width, 4 | 8) {
            return;
        }
        let rest = self.pairs[1];
        if self
            .pairs
            .iter()
            .any(|p| p.normal_steps != first.normal_steps)
            || self.pairs[2..]
                .iter()
                .any(|p| p.zero_steps != rest.zero_steps || p.zero_flags != rest.zero_flags)
        {
            return;
        }
        let load_bytes = width.next_power_of_two();
        let bits = load_bytes * 8;
        let mask = PAGE_SIZE - 1;
        let last = PAGE_SIZE - load_bytes as u64;
        let ones = (u64::MAX / 255) >> (64 - bits);
        let highs = ones << 7;
        for (name, load) in [("left", first.a), ("right", first.b)] {
            writeln!(
                out,
                "                let {name} = m.cpu.regs[{}].wrapping_add({:#x}u64);",
                load.base, load.offset as u64
            )
            .unwrap();
        }
        writeln!(out, "                if cfg!(target_arch = \"x86_64\") && ((left & {mask}) <= {last}) & ((right & {mask}) <= {last}) {{").unwrap();
        writeln!(out, "                    let x = m.memory.load_u{bits}(left);\n                    let y = m.memory.load_u{bits}(right);").unwrap();
        if plain_three {
            // Force a stop in byte two even when all three compare equal.
            // The spare byte is on the same page and cannot select a lane.
            out.push_str(
                "                    let shift = ((x ^ y) | (1 << 16)).trailing_zeros() & !7;\n",
            );
            writeln!(out, "                    break 'bytes (((x >> shift) & 255) as u64, ((y >> shift) & 255) as u64, ((shift >> 3) as u64 + 1) * {}, 16u8);\n                }}", first.normal_steps).unwrap();
            return;
        }
        // Subtracting 1 in each byte finds zero bytes. A borrow can
        // mark higher bytes too, but only the first exit is observable.
        if first.test_zero {
            writeln!(out, "                    let ended = x.wrapping_sub({ones:#x}) & !x & {highs:#x};\n                    let exits = (x ^ y) | ended;").unwrap();
        } else {
            out.push_str("                    let exits = x ^ y;\n");
        }
        let normal = first.normal_steps;
        let flags = first.zero_flags.unwrap_or(16);
        let later = rest.zero_flags.unwrap_or(16);
        let last_shift = bits - 8;
        let total = normal * width as u64;
        writeln!(out, "                    if exits == 0 {{ break 'bytes ((x >> {last_shift}) as u64, (y >> {last_shift}) as u64, {total}, {later}u8); }}").unwrap();
        out.push_str("                    let shift = exits.trailing_zeros() & !7;\n                    let lane = (shift >> 3) as u64;\n                    let a = ((x >> shift) & 255) as u64;\n                    let b = ((y >> shift) & 255) as u64;\n");
        let final_steps = if first.zero_steps == normal && rest.zero_steps == normal {
            normal.to_string()
        } else {
            format!(
                "if a != 0 {{ {normal} }} else if lane == 0 {{ {} }} else {{ {} }}",
                first.zero_steps, rest.zero_steps
            )
        };
        let zero_flags = if flags == later {
            format!("{flags}u8")
        } else {
            format!("if lane == 0 {{ {flags}u8 }} else {{ {later}u8 }}")
        };
        writeln!(out, "                    break 'bytes (a, b, lane * {normal} + {final_steps}, {zero_flags});\n                }}").unwrap();
    }

    pub(super) fn body(&self, steps: &str) -> String {
        let mut out = String::new();
        let first = self.pairs[0];
        let cond = if first.test_zero {
            "(a == 0) | (a != b)"
        } else {
            "a != b"
        };
        let mut total = 0;
        out.push_str("                let (a, b, charge, zero_flags) = 'bytes: {\n");
        self.word_arm(&mut out);
        for (i, p) in self.pairs.iter().enumerate() {
            for (name, src) in [("a", p.a), ("b", p.b)] {
                writeln!(out,"                let {name} = m.memory.load_u8(m.cpu.regs[{}].wrapping_add({:#x}u64)) as u64;",src.base,src.offset as u64).unwrap();
            }
            let count = total + p.normal_steps;
            let zero = total + p.zero_steps;
            let charge = if count == zero {
                count.to_string()
            } else {
                format!("if a == 0 {{ {zero} }} else {{ {count} }}")
            };
            let flags = p.zero_flags.unwrap_or(16);
            let value = format!("(a, b, {charge}, {flags}u8)");
            if i + 1 == self.pairs.len() {
                writeln!(out, "                {value}").unwrap();
            } else {
                writeln!(out, "                if {cond} {{ break 'bytes {value}; }}").unwrap();
            }
            total = count;
        }
        writeln!(
            out,
            "                }};\n                {steps} += charge;"
        )
        .unwrap();
        writeln!(
            out,
            "                m.cpu.regs[{}] = a;\n                m.cpu.regs[{}] = b;",
            first.a.reg, first.b.reg
        )
        .unwrap();
        out.push_str("                let _ = m.cpu.add_sub(a, b, true, 32, true);\n");
        if let Some(r) = first.result {
            let previous = if r.clear {
                format!("if a == 0 {{ 0 }} else {{ m.cpu.regs[{}] }}", r.result)
            } else {
                format!("m.cpu.regs[{}]", r.result)
            };
            writeln!(out,"                let sign = m.cpu.regs[{}];\n                m.cpu.regs[{}] = (if m.cpu.condition({}) {{ sign }} else {{ sign.wrapping_neg() }}) & 0xffffffff;\n                m.cpu.regs[{}] = (if a == b {{ {previous} }} else {{ m.cpu.regs[{}] }}) & 0xffffffff;",r.sign,r.tmp,r.condition,r.result,r.tmp).unwrap();
        }
        if self.pairs.iter().any(|p| p.zero_flags.is_some()) {
            out.push_str("                if a == 0 && zero_flags < 16 {\n                m.cpu.nzcv = zero_flags;\n                }\n");
        }
        writeln!(
            out,
            "                next_pc = if {cond} {{ {:#x} }} else {{ {:#x} }};",
            self.exit, self.next
        )
        .unwrap();
        out
    }
}

/// Some byte comparisons select the sign and update the accumulator with
/// two branches per pair. Both arms must rejoin before the next test.
/// A pair leaves the continuation bit in the left byte register.
#[derive(Clone, Copy)]
struct BranchedPair {
    a: Load,
    b: Load,
    result: u8,
    sign: u8,
    nonzero: u8,
    exit: u64,
}

fn branched_pair(blocks: &Blocks<'_>, pc: u64) -> Option<BranchedPair> {
    // A window boundary can split a straight-line sequence. Look up each
    // instruction through its containing block, excluding spin heads.
    let at = |address: u64| {
        // Only the entry page has passed the window execute check.
        let page = echora_guest::memory::PAGE_SIZE;
        if address / page != pc / page {
            return None;
        }
        let (&start, block) = blocks.range(..=address).next_back()?;
        let i = block.instructions.get(((address - start) / 4) as usize)?;
        (i.pc == address).then_some(&i.instruction)
    };
    let op = |n: u64| at(pc.checked_add(n * 4)?);
    let a = load(op(0)?)?;
    let b = load(op(1)?)?;
    let zero = AddSubImmediate {
        rd: 31,
        rn: a.reg,
        bits: 32,
        immediate: 0,
        subtract: true,
        flags: true,
    };
    if *op(2)? != zero || !cmp(op(4)?, a.reg, b.reg) {
        return None;
    }
    let Select {
        rd: result,
        rn,
        rm: 31,
        bits: 32,
        operation: 0,
        condition: 1,
    } = *op(3)?
    else {
        return None;
    };
    let BranchCond {
        condition: 3,
        target: negative,
    } = *op(5)?
    else {
        return None;
    };
    let MoveWide {
        rd: sign,
        bits: 32,
        op: WideOp::Zero,
        immediate: 1,
        shift: 0,
    } = *op(6)?
    else {
        return None;
    };
    let Select {
        rd: nonzero,
        rn: 31,
        rm: 31,
        bits: 32,
        operation: 1,
        condition: 0,
    } = *op(8)?
    else {
        return None;
    };
    let BranchCond {
        condition: 1,
        target: assign,
    } = *op(11)?
    else {
        return None;
    };
    let exit = match *op(12)? {
        TestBranch {
            rt,
            bit: 0,
            nonzero: false,
            target,
        }
        | CompareBranch {
            rt,
            nonzero: false,
            target,
            ..
        } if rt == a.reg => target,
        _ => return None,
    };
    let select = Select {
        rd: a.reg,
        rn: 31,
        rm: nonzero,
        bits: 32,
        operation: 0,
        condition: 1,
    };
    let minus_one = MoveWide {
        rd: sign,
        bits: 32,
        op: WideOp::Not,
        immediate: 0,
        shift: 0,
    };
    let copy_sign = LogicalShifted {
        rd: result,
        rn: 31,
        rm: sign,
        bits: 32,
        op: LogicalOp::Orr,
        invert: false,
        shift: 0,
        amount: 0,
    };
    let jump = |target| Branch {
        target,
        link: false,
    };
    if result != rn
        || *op(7)? != zero
        || !cmp(op(9)?, a.reg, b.reg)
        || *op(10)? != select
        || *at(negative)? != minus_one
        || *at(negative.checked_add(4)?)? != jump(pc + 7 * 4)
        || *at(assign)? != copy_sign
        || *at(assign.checked_add(4)?)? != jump(pc + 12 * 4)
    {
        return None;
    }
    // All five destinations are overwritten along the continuing path
    // except the low word of the accumulator. Neither pointer may change.
    let mut written = [a.reg, b.reg, result, sign, nonzero];
    written.sort_unstable();
    if written[4] == 31
        || written.windows(2).any(|w| w[0] == w[1])
        || written.contains(&a.base)
        || written.contains(&b.base)
    {
        return None;
    }
    Some(BranchedPair {
        a,
        b,
        result,
        sign,
        nonzero,
        exit,
    })
}

/// Keep both outgoing arms resumable. Stop immediately before the final
/// guard, which may have a single-predecessor fallthrough inlined into it.
fn branched_word(blocks: &Blocks<'_>, pc: u64, inlined: &BTreeSet<u64>) -> Option<String> {
    use echora_guest::memory::PAGE_SIZE;
    let first = branched_pair(blocks, pc)?;
    let BranchedPair {
        a,
        b,
        result,
        sign,
        nonzero,
        exit,
    } = first;
    let guard = pc.checked_add((8 * 13 - 1) * 4)?;
    if inlined.contains(&pc)
        || inlined.contains(&guard)
        || inlined.contains(&exit)
        || !blocks.contains_key(&guard)
        || !blocks.contains_key(&exit)
    {
        return None;
    }
    for lane in 1..8 {
        let other = branched_pair(blocks, pc + lane * 13 * 4)?;
        let adjacent = |base: Load, next: Load| {
            base.base == next.base
                && base.reg == next.reg
                && base.offset.checked_add(lane as i64) == Some(next.offset)
        };
        if !adjacent(a, other.a)
            || !adjacent(b, other.b)
            || other.exit != exit
            || other.result != result
            || other.sign != sign
            || other.nonzero != nonzero
        {
            return None;
        }
    }
    // Every continuing pair takes 13 steps. A less-than result takes one
    // extra branch, and a mismatch takes two steps to copy the sign. The
    // eighth guard is always executed by the original code (max 106 here).
    Some(format!(
        r#"                let left = m.cpu.regs[{}].wrapping_add({:#x}u64);
                let right = m.cpu.regs[{}].wrapping_add({:#x}u64);
                if cfg!(target_arch = "x86_64") && ((left & {mask}) <= {last}) & ((right & {mask}) <= {last}) && m.stop.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(m.steps) >= 106 {{
                    let x = m.memory.load_u64(left);
                    let y = m.memory.load_u64(right);
                    let ended = x.wrapping_sub(0x0101010101010101) & !x & 0x8080808080808080;
                    let shift = ((x ^ y) | ended | (1 << 56)).trailing_zeros() & !7;
                    let lane = (shift >> 3) as u64;
                    let a = (x >> shift) & 255;
                    let b = (y >> shift) & 255;
                    m.steps += (lane + 1) * 13 + (a < b) as u64 + 2 * (a != b) as u64 - (lane == 7) as u64;
                    m.cpu.regs[{sign}] = if a < b {{ 0xffffffff }} else {{ 1 }};
                    m.cpu.regs[{result}] = if a != b {{ m.cpu.regs[{sign}] }} else if a == 0 {{ 0 }} else {{ m.cpu.regs[{result}] & 0xffffffff }};
                    m.cpu.regs[{nonzero}] = (a != 0) as u64;
                    m.cpu.regs[{}] = ((a != 0) & (a == b)) as u64;
                    m.cpu.regs[{}] = b;
                    let _ = m.cpu.add_sub(a, b, true, 32, true);
                    next_pc = if lane == 7 {{ {guard:#x} }} else {{ {exit:#x} }};
                }} else {{
"#,
        a.base,
        a.offset as u64,
        b.base,
        b.offset as u64,
        a.reg,
        b.reg,
        mask = PAGE_SIZE - 1,
        last = PAGE_SIZE - 8
    ))
}

pub(super) fn runs<'a>(
    blocks: impl Iterator<Item = &'a BasicBlock>,
    spin_heads: &BTreeSet<u64>,
) -> BTreeMap<u64, Run> {
    collect_runs(blocks, spin_heads, None)
}

pub(super) fn window_runs<'a>(
    blocks: impl Iterator<Item = &'a BasicBlock>,
    spin_heads: &BTreeSet<u64>,
    inlined: &BTreeSet<u64>,
    branched: &mut BTreeMap<u64, String>,
) -> BTreeMap<u64, Run> {
    collect_runs(blocks, spin_heads, Some((inlined, branched)))
}

fn collect_runs<'a>(
    blocks: impl Iterator<Item = &'a BasicBlock>,
    spin_heads: &BTreeSet<u64>,
    mut windows: Option<(&BTreeSet<u64>, &mut BTreeMap<u64, String>)>,
) -> BTreeMap<u64, Run> {
    let mut out = BTreeMap::new();
    if !FUSED_ON.get() || !traced_pcs().is_empty() {
        return out;
    }
    let mut seen = None;
    let mut starts = Vec::new();
    let all: Vec<_> = blocks.collect();
    for block in &all {
        if block
            .instructions
            .first()
            .is_some_and(|i| load(&i.instruction).is_some())
        {
            starts.push(block.start);
        }
    }
    if starts.len() < 2 {
        return out;
    }
    let map = all
        .iter()
        .filter(|b| !spin_heads.contains(&b.start))
        .map(|&b| (b.start, b))
        .collect();
    starts.sort_unstable();
    for pc in starts {
        if let Some((inlined, branched)) = &mut windows
            && let Some(body) = branched_word(&map, pc, inlined)
        {
            branched.insert(pc, body);
        }
        if seen.is_none_or(|end| pc >= end)
            && let Some(run) = Run::from(&map, pc)
        {
            seen = Some(run.next);
            out.insert(pc, run);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1000;
    const WORDS: [u32; 10] = [
        0x3940_000b, // LDRB W11, [X0]
        0x3940_002e, // LDRB W14, [X1]
        0x6b0e_017f, // CMP W11, W14
        0x5400_00c1, // B.NE exit
        0x3940_040b, // LDRB W11, [X0, #1]
        0x3940_042e, // LDRB W14, [X1, #1]
        0x6b0e_017f, // CMP W11, W14
        0x5400_0041, // B.NE exit
        0x5280_0e2c, // MOV W12, #113
        0xd65f_03c0, // exit: RET
    ];

    fn detect(words: [u32; 10]) -> Option<Run> {
        let region = CodeRegion {
            name: "byte comparisons".into(),
            base: BASE,
            bytes: words.into_iter().flat_map(u32::to_le_bytes).collect(),
        };
        let code = discover(&[region], &[BASE], words.len()).unwrap();
        let blocks = code
            .blocks
            .iter()
            .map(|block| (block.start, block))
            .collect();
        Run::from(&blocks, BASE)
    }

    #[test]
    fn checks_operands_and_exits_before_fusing() {
        let run = detect(WORDS).unwrap();
        assert_eq!((run.exit, run.next, run.longest), (BASE + 36, BASE + 32, 8));
        for (index, word) in [
            (0, 0x3940_016b), // left byte clobbers the left base
            (1, 0x3940_016e), // right load depends on the left byte
            (1, 0x3940_002b), // both loads use the same destination
            (2, 0x6b0b_01df), // reversed comparison
            (3, 0x5400_00a1), // different exit
            (4, 0x3940_080b), // nonconsecutive left bytes
            (5, 0x3940_002e), // repeating the right byte
            (5, 0x3940_044e), // different right base
            (6, 0x6b0e_0170), // SUBS writes a live register
            (7, 0x5400_0040), // reversed sense of branch
        ] {
            let mut modified = WORDS;
            modified[index] = word;
            assert!(detect(modified).is_none(), "accepted {word:#x} at {index}");
        }
        for base in [11, 14] {
            let mut modified = WORDS;
            for i in [0, 4] {
                modified[i] |= base << 5;
            }
            assert!(detect(modified).is_none());
        }
    }
}
