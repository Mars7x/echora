//! Find bindless handles derived from draw-uniform inputs. The renderer
//! uses these lookups to populate descriptors before draws that read their
//! handles from a buffer. Unrecognized instructions end the analysis.

mod computed_pointers;

use crate::decode::{
    Address, Combine, Instruction, IntCompare, Op, Operand, Pred, Reg, Space, Src, UniformReg,
};
use computed_pointers::ComputedPointers;

type Id = usize;
type Value = Option<Id>;

/// A shader word the renderer can read from the same inputs as the draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    Constant { bank: u8, offset: u16 },
    GlobalWord { address: u64, word: u8, words: u8 },
}

#[derive(Clone, Copy, Debug)]
enum Expr {
    Literal(u32),
    Constant {
        bank: u8,
        offset: u16,
    },
    Load {
        base: [Id; 2],
        offset: [Id; 2],
        byte_offset: i32,
        word: u8,
        words: u8,
    },
    Add(Id, Id),
    Multiply(Id, Id),
    MultiplyAddWide {
        a: Id,
        b: Id,
        c: [Id; 2],
        high: bool,
    },
    LocalId(u8),
    GroupId(u8),
    And(Id, Id),
    ShiftLeft(Id, u8),
    NotEqual(Id, Id),
    Not(Id),
    Select(Id, Id, Id),
}

impl Expr {
    fn operands(&mut self, mut visit: impl FnMut(&mut Id)) {
        match self {
            Self::Literal(_) | Self::Constant { .. } | Self::LocalId(_) | Self::GroupId(_) => {}
            Self::Not(a) | Self::ShiftLeft(a, _) => visit(a),
            Self::Add(a, b) | Self::Multiply(a, b) | Self::And(a, b) | Self::NotEqual(a, b) => {
                [a, b].into_iter().for_each(visit);
            }
            Self::Select(cond, a, b) => [cond, a, b].into_iter().for_each(visit),
            Self::Load {
                base: [a, b],
                offset: [lo, hi],
                ..
            }
            | Self::MultiplyAddWide {
                a, b, c: [lo, hi], ..
            } => [a, b, lo, hi].into_iter().for_each(visit),
        }
    }
}

/// Keep the per-draw cache proportional to the inputs of sampled handles.
/// Operands precede their users, so one reverse walk reaches both branches
/// of each selection and every word used to compute a load address.
fn compact_handles(expressions: &mut Vec<Expr>, handles: &mut [Id]) -> u32 {
    if handles.is_empty() {
        expressions.clear();
        return 0;
    }
    let mut mapped = vec![None; expressions.len()];
    for &id in handles.iter() {
        mapped[id] = Some(0);
    }
    let mut banks = 0;
    for (id, expr) in expressions.iter_mut().enumerate().rev() {
        if mapped[id].is_some() {
            if let Expr::Constant { bank, .. } = *expr {
                banks |= 1u32.checked_shl(u32::from(bank)).unwrap_or(0);
            }
            expr.operands(|input| mapped[*input] = Some(0));
        }
    }
    // Assign dense IDs in dependency order. No handle is evaluated here,
    // so unavailable inputs on unselected paths remain unread.
    for (next, id) in mapped.iter_mut().flatten().enumerate() {
        *id = next;
    }
    let mut ids = mapped.iter();
    expressions.retain_mut(|expr| {
        if ids.next().expect("one mapping per expression").is_none() {
            return false;
        }
        expr.operands(|input| {
            *input = mapped[*input].expect("live expression depends on a live input")
        });
        true
    });
    for id in handles {
        *id = mapped[*id].expect("all handles are live");
    }
    banks
}

/// Expressions for handles read in a straight-line shader prefix, with
/// each register value derived from constants or uniform global addresses.
#[derive(Debug)]
pub struct HandleReads {
    expressions: Vec<Expr>,
    handles: Vec<Id>,
    constant_banks: u32,
}

impl HandleReads {
    /// Reads from the native graphics or compute program's instruction
    /// stream. Stages without analyzable handles return no plan.
    pub fn from_program(program: &[u8]) -> Option<Self> {
        let code = if crate::is_graphics(program) {
            program.get(crate::GRAPHICS_HEADER_SIZE..)?
        } else {
            program
        };
        let compiled = Self::compile(&crate::program_code(code).ok()?);
        (!compiled.is_empty()).then_some(compiled)
    }

    /// Compile the part of the shader that can be interpreted without
    /// executing any per-invocation work or modeling control flow.
    pub fn compile(code: &[Instruction]) -> Self {
        let mut compiler = Compiler::new();
        // Limit both analysis and expression evaluation on large programs.
        for &instruction in code.iter().take(512) {
            if !compiler.instruction(instruction) {
                break;
            }
        }
        let constant_banks = compact_handles(&mut compiler.expressions, &mut compiler.handles);
        Self {
            expressions: compiler.expressions,
            handles: compiler.handles,
            constant_banks,
        }
    }

    /// Whether any of the shader's bindless handles could be expressed.
    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    /// Whether evaluating a handle can read from this constant bank.
    /// Treat a bank outside the mask conservatively.
    pub fn may_read_bank(&self, bank: u32) -> bool {
        bank >= u32::BITS || self.constant_banks & (1 << bank) != 0
    }

    /// Report the handles whose inputs were available for this draw.
    pub fn evaluate(
        &self,
        mut read: impl FnMut(Input) -> Option<u32>,
        mut handle: impl FnMut(u32),
    ) {
        let mut small;
        let mut local;
        let mut allocated;
        let evaluated: &mut [_] = match self.expressions.len() {
            0 => return,
            1..=16 => {
                small = [None; 16];
                &mut small
            }
            17..=128 => {
                local = [None; 128];
                &mut local
            }
            n => {
                allocated = vec![None; n];
                &mut allocated
            }
        };
        for &id in &self.handles {
            if let Some(word) = self.word(id, &mut read, evaluated) {
                handle(word);
            }
        }
    }

    fn word(
        &self,
        id: Id,
        read: &mut impl FnMut(Input) -> Option<u32>,
        evaluated: &mut [Option<Option<u32>>],
    ) -> Option<u32> {
        if let Some(result) = evaluated[id] {
            return result;
        }
        let result = self.evaluate_expr(self.expressions[id], read, evaluated);
        evaluated[id] = Some(result);
        result
    }

    fn evaluate_expr(
        &self,
        expression: Expr,
        read: &mut impl FnMut(Input) -> Option<u32>,
        evaluated: &mut [Option<Option<u32>>],
    ) -> Option<u32> {
        let mut get = |id| self.word(id, read, evaluated);
        Some(match expression {
            Expr::Literal(word) => word,
            Expr::Constant { bank, offset } => return read(Input::Constant { bank, offset }),
            Expr::Load {
                base: [lo, hi],
                offset: [off_lo, off_hi],
                byte_offset,
                word,
                words,
            } => {
                let base = u64::from(get(lo)?) | u64::from(get(hi)?) << 32;
                let offset = u64::from(get(off_lo)?) | u64::from(get(off_hi)?) << 32;
                let address = base
                    .wrapping_add(offset)
                    .wrapping_add_signed(i64::from(byte_offset));
                return read(Input::GlobalWord {
                    address,
                    word,
                    words,
                });
            }
            Expr::Add(a, b) => get(a)?.wrapping_add(get(b)?),
            Expr::Multiply(a, b) => get(a)?.wrapping_mul(get(b)?),
            Expr::MultiplyAddWide {
                a,
                b,
                c: [lo, hi],
                high,
            } => wide_word(get(a)?, get(b)?, get(lo)?, get(hi)?, high),

            Expr::LocalId(_) | Expr::GroupId(_) => return None,
            Expr::And(a, b) => get(a)? & get(b)?,
            Expr::ShiftLeft(id, shift) => get(id)?.wrapping_shl(u32::from(shift)),
            Expr::NotEqual(a, b) => u32::from(get(a)? != get(b)?),
            Expr::Not(id) => u32::from(get(id)? == 0),
            Expr::Select(condition, a, b) => {
                let selected = if get(condition)? != 0 { a } else { b };
                return get(selected);
            }
        })
    }
}

fn wide_word(a: u32, b: u32, lo: u32, hi: u32, high: bool) -> u32 {
    let c = u64::from(lo) | u64::from(hi) << 32;
    let value = (u64::from(a) * u64::from(b)).wrapping_add(c);
    (value >> if high { 32 } else { 0 }) as u32
}

#[derive(Clone, Copy, Debug)]
struct GlobalAddress {
    base: [Id; 2],
    offset: [Id; 2],
    byte_offset: i32,
}

/// A conservative address plan for the possible global stores and atomics
/// of a compute shader. If any write cannot be bounded, the plan fails.
#[derive(Debug)]
pub struct GlobalWrites {
    expressions: Vec<Expr>,
    writes: Vec<GlobalAddress>,
}

impl GlobalWrites {
    /// Build a plan for a compute program with bounded writes.
    pub fn from_program(program: &[u8]) -> Option<Self> {
        if crate::is_graphics(program) {
            return None;
        }
        let code = crate::program_code(program).ok()?;
        if code.len() > 512 {
            return None;
        }
        Self::compile(&code).or_else(|| Self::compile_uniform_stores(&code))
    }

    fn compile(code: &[Instruction]) -> Option<Self> {
        if code.len() > 512 {
            return None;
        }
        let mut state = Compiler::new();
        let mut writes = Vec::new();
        // Walk both paths of each forward branch. Only register values
        // common to every incoming edge can establish an address.
        use computed_pointers::Values;
        let mut targets = std::collections::BTreeMap::<usize, Box<Values>>::new();
        let mut live = true;
        for (index, &instruction) in code.iter().enumerate() {
            if let Some(mut incoming) = targets.remove(&index) {
                if live {
                    incoming.intersect(&state);
                }
                incoming.restore(&mut state);
                state.predicates[..7].fill(None);
                live = true;
            }
            if !live {
                continue;
            }
            match instruction.op {
                Op::Bra {
                    offset,
                    mode: 0,
                    condition,
                } if offset >= 0 && offset % 16 == 0 => {
                    let target = index + 1 + usize::try_from(offset / 16).ok()?;
                    if target >= code.len() {
                        return None;
                    }
                    targets
                        .entry(target)
                        .and_modify(|incoming| incoming.intersect(&state))
                        .or_insert_with(|| Box::new(Values::of(&state)));
                    live = !(condition.is_true() && instruction.guard.is_true());
                }
                Op::Exit { condition } => {
                    live = !(condition.is_true() && instruction.guard.is_true());
                }
                Op::Bssy | Op::Bsync => {}
                Op::Plop3 { .. } => state.predicates[..7].fill(None),
                Op::Iadd3 {
                    d,
                    extended,
                    carry_out,
                    ..
                } if instruction.uniform
                    && (extended || carry_out.iter().any(|p| p.index != 7)) =>
                {
                    state.set_register(d, true, None);
                    state.predicates[..7].fill(None);
                }
                Op::Load {
                    d,
                    size: size @ 4..=6,
                    ..
                } if !instruction.uniform => {
                    // A loaded value cannot establish a static bound.
                    // Drop up to the full 128-bit destination.
                    for word in 0..(1 << (size - 4)) {
                        state.set_register(Reg(d.0.saturating_add(word)), false, None);
                    }
                }
                Op::Store {
                    space: Space::Global,
                    address,
                    ..
                }
                | Op::Atomic {
                    space: Space::Global,
                    address,
                    ..
                } => {
                    if instruction.uniform || address.scale != 1 {
                        return None;
                    }
                    writes.push(state.global_address(address)?);
                    if let Op::Atomic { d, .. } = instruction.op {
                        // The old value is unknown. Invalidate the pair
                        // as well, for instructions with a wide result.
                        state.set_register(d, false, None);
                        state.set_register(Reg(d.0.saturating_add(1)), false, None);
                    }
                }
                _ if !state.instruction(instruction) => return None,
                _ => {}
            }
        }
        (!writes.is_empty()).then_some(Self {
            expressions: state.expressions,
            writes,
        })
    }

    /// Global operations with zero general offset can use a uniform
    /// pointer established before divergent control flow. Use it only
    /// when every path to a store executes the whole initialization and
    /// nothing after it changes a uniform register.
    fn compile_uniform_stores(code: &[Instruction]) -> Option<Self> {
        let writes: Vec<_> = code
            .iter()
            .enumerate()
            .filter_map(|(index, instruction)| match instruction.op {
                Op::Store {
                    space: Space::Global,
                    address,
                    ..
                }
                | Op::Atomic {
                    space: Space::Global,
                    address,
                    ..
                } => Some((index, address)),
                _ => None,
            })
            .collect();
        let &(first, _) = writes.first()?;
        let mut pointer_words = 0u64;
        for &(_, address) in &writes {
            if address.reg != Reg::ZERO {
                return None;
            }
            if let Some((reg, wide)) = address.uniform {
                pointer_words |= 1u64 << reg.0;
                if wide {
                    pointer_words |= 1u64 << reg.0.saturating_add(1).min(63);
                }
            }
        }
        let changes_uniforms = |instruction: &Instruction| {
            instruction.uniform
                || matches!(
                    instruction.op,
                    Op::Uldc { .. }
                        | Op::R2ur { .. }
                        | Op::Redux { .. }
                        | Op::Vote {
                            uniform_out: true,
                            ..
                        }
                )
        };
        let changes_pointer = |instruction: &Instruction| match instruction.op {
            Op::R2ur { d, .. } => pointer_words & (1u64 << d.0.min(63)) != 0,
            Op::Redux { d, .. } => pointer_words & (1u64 << d.0.min(63)) != 0,
            Op::Vote {
                d,
                uniform_out: true,
                ..
            } => pointer_words & (1u64 << d.0.min(63)) != 0,
            _ => changes_uniforms(instruction),
        };
        let last = code[..first].iter().rposition(changes_pointer)?;
        if code[last + 1..].iter().any(changes_pointer) {
            return None;
        }
        let mut edges = Vec::new();
        let mut start = 0;
        for (source, instruction) in code.iter().enumerate() {
            match instruction.op {
                Op::Call { .. } | Op::Ret { .. } | Op::Brx { .. } => return None,
                Op::Bra {
                    offset, mode: 0, ..
                } if offset % 16 == 0 => {
                    let target = usize::try_from(source as i64 + 1 + offset / 16).ok()?;
                    if target >= code.len() {
                        return None;
                    }
                    if target <= last {
                        start = start.max(target);
                    }
                    if source < last {
                        start = start.max(source + 1);
                    }
                    edges.push((source, target));
                }
                Op::Bra { .. } => return None,
                _ => {}
            }
        }
        if edges
            .into_iter()
            .any(|(source, target)| source < start && target > last)
        {
            return None;
        }
        let mut state = Compiler::new();
        for &instruction in &code[start..=last] {
            if changes_uniforms(&instruction) && !state.instruction(instruction) {
                return None;
            }
        }
        let writes = writes
            .into_iter()
            .map(|(_, address)| state.global_address(address))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            expressions: state.expressions,
            writes,
        })
    }

    /// Byte intervals covering every invocation's possible writes. Each
    /// count comes from the actual host dispatch and shader local size.
    pub fn intervals(
        &self,
        groups: [u32; 3],
        local_size: [u32; 3],
        mut constant: impl FnMut(u8, u16) -> Option<u32>,
    ) -> Option<Vec<std::ops::Range<u64>>> {
        if groups.contains(&0) {
            return Some(Vec::new());
        }
        let interval = |kind: u8, axis: u8| {
            let count = if kind == 0 { local_size } else { groups };
            Some([0, count[usize::from(axis)].checked_sub(1)?])
        };
        let mut cache = vec![None; self.expressions.len()];
        let mut word = |id| self.word_bounds(id, &mut constant, interval, &mut cache);
        let mut ranges = Vec::with_capacity(self.writes.len());
        for &address in &self.writes {
            let mut pair = |[lo, hi]: [Id; 2]| -> Option<[u64; 2]> {
                let low = word(lo)?;
                let high = word(hi)?;
                Some(std::array::from_fn(|n| {
                    u64::from(low[n]) | u64::from(high[n]) << 32
                }))
            };
            let [base_lo, base_hi] = pair(address.base)?;
            let [offset_lo, offset_hi] = pair(address.offset)?;
            let offset = i64::from(address.byte_offset);
            let first = base_lo.checked_add(offset_lo)?.checked_add_signed(offset)?;
            let last = base_hi.checked_add(offset_hi)?.checked_add_signed(offset)?;
            // Subword stores can atomically update their aligned word.
            // At most 16 bytes are written by one translated instruction.
            ranges.push((first & !3)..last.checked_add(16)?);
        }
        Some(ranges)
    }

    fn word_bounds(
        &self,
        id: Id,
        constant: &mut impl FnMut(u8, u16) -> Option<u32>,
        invocation: impl Fn(u8, u8) -> Option<[u32; 2]> + Copy,
        known: &mut [Option<[u32; 2]>],
    ) -> Option<[u32; 2]> {
        if let Some(bounds) = known[id] {
            return Some(bounds);
        }
        let mut get = |id| self.word_bounds(id, constant, invocation, known);
        let bounds = match self.expressions[id] {
            Expr::Literal(value) => [value; 2],
            Expr::Constant { bank, offset } => [constant(bank, offset)?; 2],
            Expr::LocalId(axis) => invocation(0, axis)?,
            Expr::GroupId(axis) => invocation(1, axis)?,
            Expr::Add(a, b) => {
                let [a_min, a_max] = get(a)?;
                let [b_min, b_max] = get(b)?;
                [a_min.checked_add(b_min)?, a_max.checked_add(b_max)?]
            }
            Expr::Multiply(a, b) => {
                let [a_min, a_max] = get(a)?;
                let [b_min, b_max] = get(b)?;
                [a_min.checked_mul(b_min)?, a_max.checked_mul(b_max)?]
            }
            Expr::MultiplyAddWide {
                a,
                b,
                c: [lo, hi],
                high,
            } => {
                let mut exact = |id| {
                    let [min, max] = get(id)?;
                    (min == max).then_some(min)
                };
                [wide_word(exact(a)?, exact(b)?, exact(lo)?, exact(hi)?, high); 2]
            }
            Expr::And(a, b) => [0, get(a)?[1].min(get(b)?[1])],
            Expr::ShiftLeft(id, shift) => {
                let [min, max] = get(id)?;
                let multiplier = 1u32 << shift;
                [min.checked_mul(multiplier)?, max.checked_mul(multiplier)?]
            }
            Expr::NotEqual(..) | Expr::Not(..) => [0, 1],
            Expr::Select(_, a, b) => {
                let [a_min, a_max] = get(a)?;
                let [b_min, b_max] = get(b)?;
                [a_min.min(b_min), a_max.max(b_max)]
            }
            Expr::Load { .. } => return None,
        };
        known[id] = Some(bounds);
        Some(bounds)
    }
}

struct Compiler {
    expressions: Vec<Expr>,
    handles: Vec<Id>,
    registers: [Value; 256],
    uniforms: [Value; 64],
    predicates: [Value; 8],
}

impl Compiler {
    fn new() -> Self {
        let mut registers = [None; 256];
        registers[255] = Some(0);
        let mut uniforms = [None; 64];
        uniforms[63] = Some(0);
        let mut predicates = [None; 8];
        predicates[7] = Some(1);
        Self {
            expressions: vec![Expr::Literal(0), Expr::Literal(1)],
            handles: Vec::new(),
            registers,
            uniforms,
            predicates,
        }
    }

    fn push(&mut self, value: Expr) -> Id {
        let id = self.expressions.len();
        self.expressions.push(value);
        id
    }

    fn source(&mut self, source: Src, uniform: bool) -> Value {
        Some(match source {
            Src::Reg(reg) => self.register(reg, uniform)?,
            Src::Uniform(reg) => self.uniforms.get(reg.0 as usize).copied().flatten()?,
            Src::Imm(0) => 0,
            Src::Imm(1) => 1,
            Src::Imm(value) => self.push(Expr::Literal(value)),
            Src::Const { bank, offset } => self.push(Expr::Constant { bank, offset }),
            Src::BindlessConst { .. } => return None,
        })
    }

    fn operand(&mut self, value: Operand, uniform: bool) -> Value {
        if value.neg || value.abs {
            return None;
        }
        self.source(value.src, uniform)
    }

    fn register(&self, reg: Reg, uniform: bool) -> Value {
        if uniform {
            return self.uniforms.get(reg.0 as usize).copied().flatten();
        }
        self.registers[reg.0 as usize]
    }

    fn set_register(&mut self, reg: Reg, uniform: bool, value: Value) {
        if uniform {
            if reg.0 < UniformReg::ZERO.0 {
                self.uniforms[reg.0 as usize] = value;
            }
        } else if reg != Reg::ZERO {
            self.registers[reg.0 as usize] = value;
        }
    }

    fn predicate(&mut self, pred: Pred) -> Value {
        let id = self
            .predicates
            .get(pred.index as usize)
            .copied()
            .flatten()?;
        Some(if pred.negated {
            self.push(Expr::Not(id))
        } else {
            id
        })
    }

    fn binary(&mut self, a: Value, b: Value, operation: fn(Id, Id) -> Expr) -> Value {
        Some(self.push(operation(a?, b?)))
    }

    fn select(&mut self, pred: Pred, a: Value, b: Value) -> Value {
        if pred.is_true() {
            return a;
        }
        if pred.index == 7 {
            return b;
        }
        if a == b {
            return a;
        }
        let pred = self.predicate(pred)?;
        Some(self.push(Expr::Select(pred, a?, b?)))
    }

    fn global_address(&self, address: Address) -> Option<GlobalAddress> {
        let low = self.register(address.reg, false)?;
        let high = if address.wide {
            self.register(Reg(address.reg.0.saturating_add(1)), false)?
        } else {
            0
        };
        let offset = match address.uniform {
            Some((reg, wide)) => {
                let low = self.uniforms.get(reg.0 as usize).copied().flatten()?;
                let high = if wide {
                    self.uniforms
                        .get(reg.0.saturating_add(1).min(63) as usize)
                        .copied()
                        .flatten()?
                } else {
                    0
                };
                [low, high]
            }
            None => [0, 0],
        };
        Some(GlobalAddress {
            base: [low, high],
            offset,
            byte_offset: address.offset,
        })
    }

    fn load(&mut self, address: Address, word: u8, words: u8) -> Value {
        let address = self.global_address(address)?;
        Some(self.push(Expr::Load {
            base: address.base,
            offset: address.offset,
            byte_offset: address.byte_offset,
            word,
            words,
        }))
    }

    fn instruction(
        &mut self,
        Instruction {
            guard, op, uniform, ..
        }: Instruction,
    ) -> bool {
        let (dst, value) = match op {
            Op::Mov { d, src, lanes: 15 } => (d, self.source(src, uniform)),
            Op::Mov { d, .. } => (d, None),
            Op::Uldc {
                d,
                src: Src::Const { bank, offset },
                size: size @ (4 | 5),
            } if guard.is_true() => {
                let lo = self.source(Src::Const { bank, offset }, true);
                self.set_register(Reg(d.0), true, lo);
                if size == 5 {
                    let hi = self.source(
                        Src::Const {
                            bank,
                            offset: offset.wrapping_add(4),
                        },
                        true,
                    );
                    self.set_register(Reg(d.0.saturating_add(1)), true, hi);
                }
                return true;
            }
            Op::R2ur { d, src } => {
                let value = guard.is_true().then(|| self.register(src, false)).flatten();
                self.set_register(Reg(d.0), true, value);
                return true;
            }
            Op::Lop3 {
                d,
                a,
                b,
                lut,
                p,
                pand: false,
                ..
            } if p.is_true() && lut == 0xc0 => {
                let lower = self.register(a, uniform);
                let upper = self.operand(b, uniform);
                (d, self.binary(lower, upper, Expr::And))
            }
            Op::Lop3 {
                d,
                p: Pred { index: 7, .. },
                ..
            } => (d, None),
            Op::Iadd3 {
                d,
                a,
                b,
                c,
                carry_out,
                extended: false,
                ..
            } if carry_out.iter().all(|p| p.index == 7) => {
                let a = self.operand(a, uniform);
                let b = self.operand(b, uniform);
                let c = self.operand(c, uniform);
                let sum = self.binary(a, b, Expr::Add);
                (
                    d,
                    if c == Some(0) {
                        sum
                    } else {
                        self.binary(sum, c, Expr::Add)
                    },
                )
            }
            Op::Imad {
                d,
                a,
                b,
                c,
                carry_in: None,
            } => {
                // The shader's integer multiply reads a and b as raw
                // words. Only the third term has a negate modifier.
                let a = self.source(a.src, uniform);
                let b = self.source(b.src, uniform);
                let c = if c.neg && !matches!(c.src, Src::Imm(_)) {
                    None
                } else {
                    self.source(c.src, uniform)
                };
                let product = self.binary(a, b, Expr::Multiply);
                (d, self.binary(product, c, Expr::Add))
            }
            Op::Imad { d, .. } => (d, None),
            Op::ImadWide {
                d,
                a,
                b,
                c:
                    Operand {
                        src: Src::Reg(addend),
                        neg: false,
                        abs: false,
                    },
                signed: false,
                high: false,
                carry_out: 7,
                carry_in: None,
            } if guard.is_true() => {
                let make = |state: &mut Self| -> Option<(Id, Id)> {
                    let a = state.source(a.src, uniform)?;
                    let b = state.source(b.src, uniform)?;
                    let lo = state.register(addend, uniform)?;
                    let hi = if lo == 0 && addend.0 == if uniform { 63 } else { 255 } {
                        0
                    } else {
                        state.register(Reg(addend.0.saturating_add(1)), uniform)?
                    };
                    let c = [lo, hi];
                    let low = state.push(Expr::MultiplyAddWide {
                        a,
                        b,
                        c,
                        high: false,
                    });
                    let high = state.push(Expr::MultiplyAddWide {
                        a,
                        b,
                        c,
                        high: true,
                    });
                    Some((low, high))
                };
                let (lower, upper) =
                    make(self).map_or((None, None), |(lo, hi)| (Some(lo), Some(hi)));
                self.set_register(d, uniform, lower);
                self.set_register(Reg(d.0.saturating_add(1)), uniform, upper);
                return true;
            }
            Op::S2r { d, special } if !uniform => {
                let expression = match special {
                    0x21..=0x23 => Some(Expr::LocalId(special - 0x21)),
                    0x25..=0x27 => Some(Expr::GroupId(special - 0x25)),
                    _ => None,
                };
                (d, expression.map(|expression| self.push(expression)))
            }
            Op::Lea {
                d,
                a,
                b,
                shift,
                high: false,
                negate_shifted: false,
                extended: false,
                overflow: 7,
                ..
            } if shift < 32 => {
                let a = self
                    .register(a, uniform)
                    .map(|id| self.push(Expr::ShiftLeft(id, shift)));
                let b = self.operand(b, uniform);
                (d, self.binary(a, b, Expr::Add))
            }
            Op::Shf {
                d,
                low,
                high,
                shift:
                    Operand {
                        src: Src::Imm(shift),
                        abs: false,
                        neg: false,
                    },
                kind: 2 | 3,
                wrap: false,
                right: false,
                high_word,
                ..
            } if shift < 32 && (!high_word || self.register(low, uniform) == Some(0)) => {
                let value = if high_word {
                    self.operand(high, uniform)
                } else {
                    self.register(low, uniform)
                };
                (
                    d,
                    value.map(|id| self.push(Expr::ShiftLeft(id, shift as u8))),
                )
            }
            Op::Shf { d, .. } => (d, None),
            Op::Sel {
                d,
                a,
                b,
                condition,
                float: false,
            } if !uniform => {
                let a = self.operand(a, false);
                let b = self.operand(b, false);
                (d, self.select(condition, a, b))
            }
            Op::Isetp {
                p,
                q,
                a,
                b,
                compare,
                combine,
                accumulate,
                extended,
                ..
            } if !uniform => {
                let result = if guard.is_true()
                    && compare == IntCompare::Ne
                    && combine == Combine::And
                    && accumulate.is_true()
                    && extended.is_none()
                {
                    let a = self.operand(a, false);
                    let b = self.operand(b, false);
                    self.binary(a, b, Expr::NotEqual)
                } else {
                    None
                };
                for (index, value) in [(p, result), (q, result.map(|id| self.push(Expr::Not(id))))]
                {
                    if index < 7 {
                        self.predicates[index as usize] = value;
                    }
                }
                return true;
            }
            Op::Fsetp { p, q, .. } if !uniform => {
                for index in [p, q] {
                    if index < 7 {
                        self.predicates[index as usize] = None;
                    }
                }
                return true;
            }
            Op::Load {
                d,
                space: Space::Global,
                address,
                size: size @ (4 | 5),
                condition,
                strong: false,
            } if !uniform && guard.is_true() && condition.is_true() => {
                let words = size - 3;
                let low = self.load(address, 0, words);
                let high = (words == 2).then(|| self.load(address, 1, words));
                self.set_register(d, false, low);
                if let Some(high) = high {
                    self.set_register(Reg(d.0.saturating_add(1)), false, high);
                }
                return true;
            }
            Op::Tex(texture) => {
                if let Some(reg) = texture.handle
                    && let Some(value) = self.uniforms.get(reg.0 as usize).copied().flatten()
                    && !self.handles.contains(&value)
                {
                    self.handles.push(value);
                }
                for reg in texture.output_registers() {
                    self.set_register(reg, false, None);
                }
                return true;
            }
            Op::Cs2r { d, wide, .. } if !uniform => {
                if wide {
                    self.set_register(Reg(d.0.saturating_add(1)), false, None);
                }
                (d, None)
            }
            Op::Fadd { d, .. }
            | Op::Fmul { d, .. }
            | Op::Ffma { d, .. }
            | Op::Fmnmx { d, .. }
            | Op::Imnmx { d, .. }
            | Op::Fset { d, .. }
            | Op::F2i {
                d, dst_size: 0..=2, ..
            }
            | Op::I2f { d, dst_size: 2, .. }
            | Op::Sel { d, .. }
            | Op::Mufu { d, .. }
            | Op::Ipa { d, .. } => (d, None),
            Op::Depbar => return true,
            _ => return false,
        };
        let value = if uniform && !guard.is_true() {
            None
        } else {
            self.select(guard, value, self.register(dst, uniform))
        };
        self.set_register(dst, uniform, value);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{Texture, TextureOp};

    fn op(op: Op) -> Instruction {
        Instruction {
            raw: 0,
            guard: Pred::TRUE,
            op,
            uniform: false,
        }
    }

    #[test]
    fn global_write_bounds_cover_dispatch_coordinates_and_reject_wrap() {
        let base = op(Op::Uldc {
            d: UniformReg(4),
            src: Src::Const {
                bank: 0,
                offset: 32,
            },
            size: 5,
        });
        let group = op(Op::S2r {
            d: Reg(1),
            special: 0x25,
        });
        let local = op(Op::S2r {
            d: Reg(2),
            special: 0x21,
        });
        let operand = |src| Operand {
            src,
            abs: false,
            neg: false,
        };
        let offset = op(Op::Imad {
            d: Reg(3),
            a: operand(Src::Reg(Reg(1))),
            b: operand(Src::Imm(64)),
            c: operand(Src::Reg(Reg(2))),
            carry_in: None,
        });
        let store = op(Op::Store {
            data: Reg(0),
            space: Space::Global,
            address: Address {
                reg: Reg(3),
                wide: false,
                scale: 1,
                uniform: Some((UniformReg(4), true)),
                offset: -16,
            },
            size: 4,
            strong: false,
        });
        let exit = op(Op::Exit {
            condition: Pred::TRUE,
        });
        let branch = |offset| {
            op(Op::Bra {
                offset,
                mode: 0,
                condition: Pred {
                    index: 0,
                    negated: false,
                },
            })
        };
        let compile = |tail: &[Instruction]| {
            let mut code = vec![base, group, local, offset];
            code.extend_from_slice(tail);
            GlobalWrites::compile(&code)
        };
        // A taken edge can reach a store past an unconditional exit.
        let joined = compile(&[branch(16), exit, store, exit]).unwrap();
        let overwrite = op(Op::Mov {
            d: Reg(3),
            src: Src::Imm(8),
            lanes: 15,
        });
        assert!(compile(&[branch(16), overwrite, store, exit]).is_none());
        assert!(compile(&[branch(32), overwrite, branch(0), store, exit]).is_none());
        assert!(compile(&[branch(-16), store, exit]).is_none());
        assert!(compile(&[branch(48), store, exit]).is_none());
        assert!(compile(&[branch(1), store, exit]).is_none());
        let load = op(Op::Load {
            d: Reg(0),
            space: Space::Global,
            address: Address {
                reg: Reg::ZERO,
                wide: false,
                scale: 1,
                uniform: None,
                offset: 0,
            },
            size: 6,
            condition: Pred::TRUE,
            strong: false,
        });
        assert!(compile(&[load, store, exit]).is_none());
        let code = [base, group, local, offset, store, exit];
        let plan = GlobalWrites::compile(&code).unwrap();
        let constant = |_, offset| match offset {
            32 => Some(0x2000),
            36 => Some(0x10),
            _ => None,
        };
        assert_eq!(
            joined.intervals([3, 1, 1], [8, 1, 1], constant),
            plan.intervals([3, 1, 1], [8, 1, 1], constant)
        );
        assert_eq!(
            plan.intervals([3, 1, 1], [8, 1, 1], constant).unwrap(),
            Vec::from_iter(std::iter::once(0x10_0000_1ff0..0x10_0000_2087))
        );
        assert!(
            plan.intervals([u32::MAX, 1, 1], [8, 1, 1], constant)
                .is_none()
        );
        assert!(
            plan.intervals([0, 1, 1], [8, 1, 1], constant)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn uniform_write_bounds_require_every_branch_to_initialize_the_pointer() {
        let base = op(Op::Uldc {
            d: UniformReg(4),
            src: Src::Const {
                bank: 0,
                offset: 32,
            },
            size: 5,
        });
        let branch = op(Op::Bra {
            offset: 16,
            mode: 0,
            condition: Pred {
                index: 0,
                negated: false,
            },
        });
        let vote = |d| {
            op(Op::Vote {
                d: Reg(d),
                p: 7,
                condition: Pred::TRUE,
                mode: 0,
                uniform_out: true,
            })
        };
        let store = op(Op::Store {
            data: Reg(0),
            space: Space::Global,
            address: Address {
                reg: Reg::ZERO,
                wide: true,
                scale: 1,
                uniform: Some((UniformReg(4), true)),
                offset: 20,
            },
            size: 4,
            strong: false,
        });
        let exit = op(Op::Exit {
            condition: Pred::TRUE,
        });
        let plan =
            GlobalWrites::compile_uniform_stores(&[base, branch, vote(6), store, exit]).unwrap();
        let constant = |_, offset| match offset {
            32 => Some(0x1000),
            36 => Some(0),
            _ => None,
        };
        assert_eq!(
            plan.intervals([1; 3], [1; 3], constant).unwrap(),
            Vec::from_iter(std::iter::once(0x1014..0x1024))
        );
        assert!(GlobalWrites::compile_uniform_stores(&[branch, base, store, exit]).is_none());
        assert!(
            GlobalWrites::compile_uniform_stores(&[base, branch, vote(4), store, exit]).is_none()
        );
    }

    fn sample() -> Instruction {
        op(Op::Tex(Texture {
            op: TextureOp::Sample,
            d: Reg(8),
            d2: Reg::ZERO,
            a: Reg(5),
            b: Reg::ZERO,
            bank: 0,
            handle_offset: 0,
            handle: Some(UniformReg(2)),
            handle_value: false,
            packed: true,
            dimension: 1,
            lod: 0,
            offsets: false,
            per_tap: false,
            depth_compare: false,
            mask: 15,
            half: false,
        }))
    }

    fn program() -> [Instruction; 6] {
        [
            Instruction {
                uniform: true,
                ..op(Op::Uldc {
                    d: UniformReg(4),
                    src: Src::Const {
                        bank: 0,
                        offset: 0x110,
                    },
                    size: 5,
                })
            },
            op(Op::Mov {
                d: Reg(0),
                src: Src::Const {
                    bank: 3,
                    offset: 16,
                },
                lanes: 15,
            }),
            op(Op::Lea {
                d: Reg(0),
                a: Reg(0),
                b: Operand {
                    src: Src::Imm(8),
                    abs: false,
                    neg: false,
                },
                c: Operand {
                    src: Src::Reg(Reg::ZERO),
                    abs: false,
                    neg: false,
                },
                shift: 4,
                high: false,
                negate_shifted: false,
                extended: false,
                overflow: 7,
                carry_in: Pred {
                    index: 7,
                    negated: true,
                },
            }),
            op(Op::Load {
                d: Reg(10),
                space: Space::Global,
                address: Address {
                    reg: Reg(0),
                    wide: false,
                    scale: 1,
                    uniform: Some((UniformReg(4), true)),
                    offset: -8,
                },
                size: 5,
                condition: Pred::TRUE,
                strong: false,
            }),
            op(Op::R2ur {
                d: UniformReg(2),
                src: Reg(11),
            }),
            sample(),
        ]
    }

    fn with_overwrites(count: usize) -> Vec<Instruction> {
        let mut code = program().to_vec();
        code.splice(
            1..1,
            (0..count).map(|i| {
                op(Op::Mov {
                    d: Reg(0),
                    src: Src::Const {
                        bank: 5,
                        offset: (i * 4) as u16,
                    },
                    lanes: 15,
                })
            }),
        );
        code
    }

    #[test]
    #[ignore = "manual texture handle benchmark"]
    fn handle_evaluation_cost() {
        use std::hint::black_box;
        for count in [0, 96, 192, 480] {
            let plan = HandleReads::compile(&with_overwrites(count));
            for pass in 0..9 {
                let start = std::time::Instant::now();
                let mut sum = 0u64;
                for i in 0..65536u32 {
                    black_box(&plan).evaluate(
                        |input| match input {
                            Input::Constant { bank: 0, .. } => Some(0),
                            Input::Constant { bank: 3, .. } => Some(i),
                            Input::GlobalWord {
                                address,
                                word: 1,
                                words: 2,
                            } => Some(address as u32),
                            _ => None,
                        },
                        |handle| sum += u64::from(handle),
                    );
                }
                let elapsed = start.elapsed();
                assert_eq!(sum, 16 * 65535 * 65536u64 / 2);
                if pass != 0 {
                    eprintln!("handle {count} {}", elapsed.as_nanos());
                }
            }
        }
    }

    #[test]
    fn overwritten_inputs_do_not_force_a_handle_bank_read() {
        let plan = HandleReads::compile(&with_overwrites(480));
        assert_eq!(
            plan.expressions.len(),
            HandleReads::compile(&program()).expressions.len()
        );
        assert!(
            !plan
                .expressions
                .iter()
                .any(|e| matches!(e, Expr::Constant { bank: 5, .. }))
        );
        assert!(!plan.may_read_bank(5));
        assert!(plan.may_read_bank(0));
        assert!(plan.may_read_bank(3));
        assert!(plan.may_read_bank(32));
    }

    #[test]
    fn compact_handles_keep_lazy_reads_and_duplicate_outputs() {
        for count in [0, 16, 128] {
            let mut expressions = vec![
                Expr::Literal(42),
                Expr::Constant { bank: 1, offset: 0 },
                Expr::Literal(99),
                Expr::Constant { bank: 2, offset: 4 },
                Expr::Constant { bank: 3, offset: 8 },
                Expr::Select(1, 3, 4),
                Expr::Add(5, 5),
            ];
            let mut handles = vec![6, 5, 6];
            for i in 0..count {
                handles.push(expressions.len());
                expressions.push(Expr::Literal(i));
            }
            let constant_banks = compact_handles(&mut expressions, &mut handles);
            assert_eq!(expressions.len(), 5 + count as usize);
            let plan = HandleReads {
                expressions,
                handles,
                constant_banks,
            };
            for choice in [0, 1] {
                let mut reads = Vec::new();
                let mut results = Vec::new();
                plan.evaluate(
                    |input| {
                        let Input::Constant { bank, .. } = input else {
                            panic!()
                        };
                        reads.push(bank);
                        match bank {
                            1 => Some(choice),
                            2 => Some(7),
                            3 => None,
                            _ => panic!(),
                        }
                    },
                    |word| results.push(word),
                );
                assert_eq!(reads, [1, if choice == 1 { 2 } else { 3 }]);
                let mut expected = if choice == 1 {
                    vec![14, 7, 14]
                } else {
                    Vec::new()
                };
                expected.extend(0..count);
                assert_eq!(results, expected);
            }
        }
    }

    #[test]
    fn handle_banks_include_address_halves_and_both_selection_paths() {
        let mut expressions: Vec<_> = (0..8)
            .map(|bank| Expr::Constant { bank, offset: 0 })
            .collect();
        expressions.extend([
            Expr::MultiplyAddWide {
                a: 0,
                b: 1,
                c: [2, 3],
                high: true,
            },
            Expr::Load {
                base: [8, 4],
                offset: [5, 6],
                byte_offset: 0,
                word: 0,
                words: 1,
            },
            Expr::Select(7, 9, 0),
        ]);
        let banks = |ids: &[Id]| compact_handles(&mut expressions.clone(), &mut ids.to_vec());
        assert_eq!(banks(&[]), 0);
        assert_eq!(banks(&[8]), 0x0f);
        assert_eq!(banks(&[9]), 0x7f);
        assert_eq!(banks(&[10]), 0xff);
        assert_eq!(banks(&[8, 7]), 0x8f);
    }

    #[test]
    fn bindless_handle_reads_the_selected_word_of_uniform_storage() {
        let plan = HandleReads::compile(&program());
        assert!(plan.may_read_bank(0));
        assert!(plan.may_read_bank(3));
        assert!(!plan.may_read_bank(4));
        assert!(plan.may_read_bank(32));
        let mut handles = Vec::new();
        let mut loads = Vec::new();
        let mut evaluate = |material, handle| {
            plan.evaluate(
                |input| match input {
                    Input::Constant {
                        bank: 0,
                        offset: 0x110,
                    } => Some(0x1000),
                    Input::Constant {
                        bank: 0,
                        offset: 0x114,
                    } => Some(2),
                    Input::Constant {
                        bank: 3,
                        offset: 16,
                    } => Some(material),
                    Input::GlobalWord {
                        address,
                        word,
                        words,
                    } => {
                        loads.push((address, word, words));
                        handle
                    }
                    _ => None,
                },
                |handle| handles.push(handle),
            );
        };
        evaluate(7, Some(0x3210_0004u32));
        evaluate(8, Some(0x3210_0009u32));
        evaluate(9, None);
        assert_eq!(handles, [0x3210_0004, 0x3210_0009]);
        assert_eq!(
            loads,
            [
                (0x2_0000_1070, 1, 2),
                (0x2_0000_1080, 1, 2),
                (0x2_0000_1090, 1, 2)
            ]
        );
    }

    #[test]
    fn ignores_handles_derived_from_invocations_or_written_storage() {
        let mut code = program();
        code[1] = op(Op::Ipa {
            d: Reg(0),
            address: 0,
            location: 0,
            mode: 0,
            offset: Reg::ZERO,
            index: None,
        });
        assert!(HandleReads::compile(&code).is_empty());

        let mut code = program();
        code[4] = op(Op::Store {
            data: Reg(4),
            space: Space::Global,
            address: Address {
                reg: Reg(0),
                wide: false,
                scale: 1,
                uniform: None,
                offset: 0,
            },
            size: 5,
            strong: false,
        });
        assert!(HandleReads::compile(&code).is_empty());
    }
}

/// All bytes a program can write through pointers derived from
/// uniform constant-bank loads, independent of control flow.
#[derive(Debug)]
pub struct UniformWriteRanges(Vec<UniformPointer>, Option<ComputedPointers>);

// Straight-line code and direct branches need at most two successors.
// Borrow resolved switch destinations instead of copying each table.
struct Successors<'a> {
    direct: [Option<usize>; 2],
    table: &'a [usize],
}

impl Successors<'_> {
    fn iter(&self) -> impl Iterator<Item = usize> {
        self.direct
            .into_iter()
            .flatten()
            .chain(self.table.iter().copied())
    }
}

#[derive(Debug)]
struct UniformPointer {
    offsets: std::ops::RangeInclusive<i64>,
    constant: (u8, u16),
    low_unknown: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct UniformAddress {
    constant: (u8, u16),
    /// Inclusive upper bound for the unsigned additions to the base.
    max_offset: i64,
}

/// A carry from adding an unsigned word to the low word of a pointer.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PointerCarry {
    base: UniformAddress,
    high_input: u8,
    low_result: u8,
}

#[derive(Clone, Copy)]
struct UniformDefinitions {
    pointers: [Option<UniformAddress>; 64],
    /// Pointer high words can survive an unrelated change to the low word
    /// or be copied into a register pair with a different low word.
    high_words: [Option<UniformAddress>; 64],
    carries: [Option<PointerCarry>; 7],
}

impl UniformDefinitions {
    const UNKNOWN: Self = Self {
        pointers: [None; 64],
        high_words: [None; 64],
        carries: [None; 7],
    };

    fn overwrite(&mut self, first: u8, last: u8) {
        let last = last.min(62);
        if first <= last {
            self.pointers[usize::from(first.saturating_sub(1))..=usize::from(last)].fill(None);
            self.high_words[usize::from(first)..=usize::from(last)].fill(None);
            let words = first..=last;
            for carry in &mut self.carries {
                if carry.is_some_and(|carry| {
                    words.contains(&carry.low_result) || words.contains(&carry.high_input)
                }) {
                    *carry = None;
                }
            }
        }
    }

    fn set_carry(&mut self, predicate: u8, carry: Option<PointerCarry>) {
        if let Some(output) = self.carries.get_mut(usize::from(predicate)) {
            *output = carry;
        }
    }

    fn pointer_word(operand: Operand) -> Option<u8> {
        match operand {
            Operand {
                src: Src::Reg(Reg(reg)),
                abs: false,
                neg: false,
            } if reg < 63 => Some(reg),
            _ => None,
        }
    }

    fn zero(operand: Operand) -> bool {
        !operand.neg && matches!(operand.src, Src::Reg(Reg(63)) | Src::Imm(0))
    }

    fn low_sum(&self, d: Reg, base: Operand, extra: u32) -> Option<PointerCarry> {
        if d.0 >= 62 {
            return None;
        }
        let pointer = Self::pointer_word(base)?;
        // The high addition must still be able to read the original
        // high word after this instruction writes its low result.
        if d.0 == pointer + 1 {
            return None;
        }
        let mut base = self.pointers[usize::from(pointer)]?;
        base.max_offset = base.max_offset.checked_add(i64::from(extra))?;
        Some(PointerCarry {
            base,
            high_input: pointer + 1,
            low_result: d.0,
        })
    }

    fn high_sum(
        &self,
        d: Reg,
        a: Operand,
        b: Operand,
        c: Operand,
        carry_in: [Pred; 2],
    ) -> Option<(usize, UniformAddress)> {
        if carry_in[0].negated
            || carry_in[1]
                != (Pred {
                    index: 7,
                    negated: true,
                })
            || !Self::zero(c)
        {
            return None;
        }
        let carry = self
            .carries
            .get(usize::from(carry_in[0].index))
            .copied()
            .flatten()?;
        if d.0 != carry.low_result + 1
            || ![(a, b), (b, a)].into_iter().any(|(high, zero)| {
                Self::pointer_word(high) == Some(carry.high_input) && Self::zero(zero)
            })
        {
            return None;
        }
        Some((usize::from(carry.low_result), carry.base))
    }

    fn advance(&mut self, instruction: &Instruction) {
        if instruction.guard.index == 7 && instruction.guard.negated {
            return;
        }
        let unconditional = instruction.guard.is_true();
        match instruction.op {
            Op::Uldc { d, src, size } => {
                // Sizes 0-4 load one word, 5 two and 6 four; any other is
                // taken as four, so no stale fact survives in d+1..d+3.
                let words: u8 = match size {
                    0..=4 => 1,
                    5 => 2,
                    _ => 4,
                };
                self.overwrite(d.0, d.0.saturating_add(words - 1));
                if unconditional
                    && size == 5
                    && d.0 < 62
                    && let Src::Const { bank, offset } = src
                {
                    let address = UniformAddress {
                        constant: (bank, offset & !3),
                        max_offset: 0,
                    };
                    self.pointers[usize::from(d.0)] = Some(address);
                    self.high_words[usize::from(d.0 + 1)] = Some(address);
                }
            }
            Op::Iadd3 {
                d,
                a,
                b,
                c,
                carry_out,
                carry_in,
                extended,
            } if instruction.uniform => {
                let completed = (unconditional && extended)
                    .then(|| self.high_sum(d, a, b, c, carry_in))
                    .flatten();
                let carry = (unconditional
                    && !extended
                    && !a.neg
                    && !b.neg
                    && !carry_out[0].negated
                    && Self::zero(c))
                .then(|| {
                    // A literal addition has a much smaller upper bound
                    // than the full range of an unknown register.
                    let bound = |operand: Operand| match operand.src {
                        Src::Imm(value) => value,
                        _ => u32::MAX,
                    };
                    self.low_sum(d, a, bound(b))
                        .or_else(|| self.low_sum(d, b, bound(a)))
                })
                .flatten();
                self.overwrite(d.0, d.0);
                self.set_carry(carry_out[0].index, carry);
                self.set_carry(carry_out[1].index, None);
                if let Some((low, address)) = completed {
                    self.pointers[low] = Some(address);
                    self.high_words[low + 1] = Some(address);
                }
            }
            Op::Lea {
                d,
                b,
                high,
                negate_shifted,
                extended,
                overflow,
                ..
            } if instruction.uniform => {
                // LEA's shifted term is a u32, so its addition has the
                // same carry and bound as an unsigned low-word sum.
                let carry = (unconditional && !high && !negate_shifted && !extended)
                    .then(|| self.low_sum(d, b, u32::MAX))
                    .flatten();
                self.overwrite(d.0, d.0);
                self.set_carry(overflow, carry);
            }
            Op::Isetp { p, q, .. } if instruction.uniform => {
                self.set_carry(p, None);
                self.set_carry(q, None);
            }
            Op::Mov { d, src, lanes } if instruction.uniform => {
                let source = match src {
                    Src::Uniform(UniformReg(word)) | Src::Reg(Reg(word)) if word < 63 => {
                        self.high_words[usize::from(word)]
                    }
                    _ => None,
                };
                self.overwrite(d.0, d.0);
                if unconditional && lanes == 15 && d.0 < 63 {
                    self.high_words[usize::from(d.0)] = source;
                }
            }
            Op::Imad { d, .. } | Op::Shf { d, .. } if instruction.uniform => {
                self.overwrite(d.0, d.0);
            }
            Op::ImadWide { d, carry_out, .. } if instruction.uniform => {
                self.overwrite(d.0, d.0.saturating_add(1));
                self.set_carry(carry_out, None);
            }
            Op::Bra { .. } | Op::Call { .. } | Op::Exit { .. } => {}
            Op::R2ur { d, .. } | Op::Redux { d, .. } => self.overwrite(d.0, d.0),
            Op::Vote {
                d,
                p,
                uniform_out: true,
                ..
            } => {
                self.overwrite(d.0, d.0);
                self.set_carry(p, None);
            }
            _ if instruction.uniform => *self = Self::UNKNOWN,
            _ => {}
        }
    }

    fn intersect(&mut self, other: Self) -> bool {
        fn keep_matching<T: PartialEq>(
            current: &mut [Option<T>],
            other: impl IntoIterator<Item = Option<T>>,
        ) -> bool {
            let mut changed = false;
            for (old, new) in current.iter_mut().zip(other) {
                if old.is_some() && *old != new {
                    *old = None;
                    changed = true;
                }
            }
            changed
        }
        keep_matching(&mut self.pointers, other.pointers)
            | keep_matching(&mut self.high_words, other.high_words)
            | keep_matching(&mut self.carries, other.carries)
    }
}

impl UniformWriteRanges {
    pub fn from_program(program: &[u8]) -> Option<Self> {
        let instructions = if crate::is_graphics(program) {
            program.get(crate::GRAPHICS_HEADER_SIZE..)?
        } else {
            program
        };
        Self::compile(&crate::program_code(instructions).ok()?)
    }

    fn compile(code: &[Instruction]) -> Option<Self> {
        // A return through a register has no single successor in the
        // original code. Reuse the translator's proof of each return
        // address and follow the direct branches of each private copy.
        if code.iter().any(|i| matches!(i.op, Op::Ret { .. })) {
            let expanded = crate::compute::expand_for_writes(code)?;
            return Self::compile_reaching(&expanded);
        }
        Self::compile_reaching(code)
    }

    /// LEA adds a 32-bit value to the low half of a pointer. When
    /// IMAD.X or IADD3.X adds exactly its carry to the matching high half, the
    /// resulting address lies within one unsigned word of the base.
    /// Walk a short straight-line span so joins, loops and long lists
    /// of stores cannot make this analysis quadratic.
    fn carried_pointer(
        at: usize,
        low: Reg,
        code: &[Instruction],
        entries: &[bool],
    ) -> Option<UniformAddress> {
        let high = Reg(low.0.checked_add(1)?);
        if high == Reg::ZERO {
            return None;
        }
        let guard = code[at].guard;
        let mut upper = None;
        for i in (at.saturating_sub(32)..at).rev() {
            // A branch into the span can bypass either definition.
            if entries[i + 1] || code[i].uniform {
                return None;
            }
            let instruction = &code[i];
            let (dest, predicates) = match instruction.op {
                Op::Mov { d, .. } | Op::Sel { d, .. } | Op::Imad { d, .. } => (d, [7, 7]),
                Op::Lea { d, overflow, .. } => (d, [overflow, 7]),
                Op::Iadd3 { d, carry_out, .. } => (d, carry_out.map(|p| p.index)),
                Op::Lop3 { d, p, .. } => (d, [p.index, 7]),
                Op::Plop3 { p, q, .. } | Op::Isetp { p, q, .. } | Op::Fsetp { p, q, .. } => {
                    (Reg::ZERO, [p, q])
                }
                Op::Store { .. } => continue,
                _ => return None,
            };
            if !guard.is_true() && predicates.contains(&guard.index) {
                return None;
            }
            let defines = instruction.guard.is_true() || instruction.guard == guard;
            if dest == low {
                let (bank, upper_offset, carry) = upper?;
                let Op::Lea {
                    b:
                        Operand {
                            src:
                                Src::Const {
                                    bank: low_bank,
                                    offset,
                                },
                            neg: false,
                            ..
                        },
                    high: false,
                    negate_shifted: false,
                    extended: false,
                    overflow,
                    ..
                } = instruction.op
                else {
                    return None;
                };
                if defines
                    && overflow == carry
                    && bank == low_bank
                    && offset.is_multiple_of(4)
                    && offset.checked_add(4)? == upper_offset
                {
                    return Some(UniformAddress {
                        constant: (bank, offset),
                        max_offset: i64::from(u32::MAX),
                    });
                }
                return None;
            }
            if let Some((_, _, carry)) = upper {
                if predicates.contains(&carry) {
                    return None;
                }
            } else if dest == high {
                let zero =
                    |op: Operand| !op.neg && matches!(op.src, Src::Reg(Reg::ZERO) | Src::Imm(0));
                let (source, index) = match instruction.op {
                    Op::Imad {
                        a,
                        b,
                        c,
                        carry_in:
                            Some(Pred {
                                index,
                                negated: false,
                            }),
                        ..
                    } if zero(a) || zero(b) => (c, index),
                    Op::Iadd3 {
                        a,
                        b,
                        c,
                        extended: true,
                        carry_in:
                            [
                                Pred {
                                    index,
                                    negated: false,
                                },
                                Pred {
                                    index: 7,
                                    negated: true,
                                },
                            ],
                        ..
                    } if zero(a) && zero(c) => (b, index),
                    _ => return None,
                };
                let Operand {
                    src: Src::Const { bank, offset },
                    neg: false,
                    ..
                } = source
                else {
                    return None;
                };
                if !defines || index >= 7 || bank >= 18 {
                    return None;
                }
                upper = Some((bank, offset, index));
            }
        }
        None
    }

    /// Constant-bank pointer definitions that reach every path to a write.
    /// Any incoming path with a different or unknown definition invalidates
    /// the pair until a later instruction establishes a new definition.
    fn compile_reaching(code: &[Instruction]) -> Option<Self> {
        Self::compile_resolved(code, None)
    }

    /// Analyze only the destinations of switches resolved by the translator.
    /// Pass the same constant snapshot as the translation, or None to
    /// decline indirect branches. Never accept a table from unrelated code.
    pub fn from_compute_program(program: &[u8], constants: Option<&[u8]>) -> Option<Self> {
        let instructions = crate::program_code(program).ok()?;
        if instructions.iter().any(|i| matches!(i.op, Op::Brx { .. })) {
            let targets =
                crate::jump_tables::JumpTables::analyze(&instructions)?.resolve(constants?)?;
            return Self::compile_resolved(&instructions, Some(&targets));
        }
        Self::compile(&instructions)
    }

    fn compile_resolved(
        code: &[Instruction],
        targets: Option<&crate::jump_tables::JumpTargets>,
    ) -> Option<Self> {
        let mut entries = vec![false; code.len()];
        let mut successors = Vec::with_capacity(code.len());
        let mut writes = Vec::new();
        for (index, instruction) in code.iter().enumerate() {
            let next = (index + 1 < code.len()).then_some(index + 1);
            let mut table: &[usize] = &[];
            let direct = match instruction.op {
                Op::Brx { .. } => {
                    table = targets?.0.get(&index)?;
                    if table.is_empty() {
                        return None;
                    }
                    for &target in table {
                        *entries.get_mut(target)? = true;
                    }
                    [
                        if instruction.guard.is_true() {
                            None
                        } else {
                            next
                        },
                        None,
                    ]
                }
                Op::Bra {
                    mode: 0,
                    offset,
                    condition,
                } => {
                    let target = crate::compute::relative_target(index, offset, code.len())?;
                    entries[target] = true;
                    let fallthrough = if instruction.guard.is_true() && condition.is_true() {
                        None
                    } else {
                        next
                    };
                    [Some(target), fallthrough]
                }
                Op::Exit { condition } if condition.is_true() && instruction.guard.is_true() => {
                    [None, None]
                }
                Op::Call { offset } => {
                    let target = crate::compute::relative_target(index, offset, code.len())?;
                    entries[target] = true;
                    [
                        Some(target),
                        if instruction.guard.is_true() {
                            None
                        } else {
                            next
                        },
                    ]
                }
                Op::Bra { .. } | Op::Ret { .. } | Op::Unknown { .. } => {
                    return None;
                }
                Op::Store {
                    space: Space::Global,
                    address,
                    ..
                }
                | Op::Atomic {
                    space: Space::Global,
                    address,
                    ..
                } => {
                    writes.push((index, address));
                    [next, None]
                }
                _ => [next, None],
            };
            successors.push(Successors { direct, table });
        }
        if writes.is_empty() {
            return None;
        }

        let mut inputs = vec![None; code.len()];
        inputs[0] = Some(UniformDefinitions::UNKNOWN);
        let mut pending = std::collections::VecDeque::from([0]);
        let mut queued = vec![false; code.len()];
        while let Some(at) = pending.pop_front() {
            queued[at] = false;
            let mut output = inputs[at]?;
            output.advance(&code[at]);
            for next in successors[at].iter() {
                let changed = if let Some(input) = &mut inputs[next] {
                    input.intersect(output)
                } else {
                    inputs[next] = Some(output);
                    true
                };
                if changed && !queued[next] {
                    pending.push_back(next);
                    queued[next] = true;
                }
            }
        }

        let mut computed = Vec::new();
        let mut ranges = std::collections::BTreeMap::new();
        for (index, address) in writes {
            let Some(state) = &inputs[index] else {
                continue;
            };
            let probe = (|| {
                Some(match address.uniform {
                    Some((pointer, true)) => {
                        let dynamic = address.reg != Reg::ZERO;
                        if address.wide && dynamic {
                            return None;
                        }
                        let word = usize::from(pointer.0);
                        match state.pointers[word] {
                            Some(source) => (source, false, dynamic),
                            None => (
                                state.high_words.get(word + 1).copied().flatten()?,
                                true,
                                dynamic,
                            ),
                        }
                    }
                    None if address.wide && address.scale == 1 && !code[index].uniform => (
                        Self::carried_pointer(index, address.reg, code, &entries)?,
                        false,
                        false,
                    ),
                    _ => return None,
                })
            })();
            let Some((source, low_unknown, dynamic)) = probe else {
                computed.push((index, address));
                continue;
            };
            let first = i64::from(address.offset);
            let last = first
                .checked_add(source.max_offset)?
                .checked_add(i64::from(u32::MAX) * (i64::from(dynamic) + i64::from(low_unknown)))?;
            ranges
                .entry((source.constant, low_unknown))
                .and_modify(|(lo, hi): &mut (i64, i64)| {
                    *lo = (*lo).min(first);
                    *hi = (*hi).max(last);
                })
                .or_insert((first, last));
        }
        let computed = if computed.is_empty() {
            None
        } else {
            Some(ComputedPointers::compile(
                code,
                &successors,
                &computed,
                &inputs,
            )?)
        };
        (!ranges.is_empty() || computed.is_some()).then(|| {
            Self(
                ranges
                    .into_iter()
                    .map(|((source, low_unknown), (lo, hi))| UniformPointer {
                        offsets: lo..=hi,
                        constant: source,
                        low_unknown,
                    })
                    .collect(),
                computed,
            )
        })
    }

    pub fn intervals(
        &self,
        mut constant: impl FnMut(u8, u16) -> Option<u32>,
    ) -> Option<Vec<std::ops::Range<u64>>> {
        let mut ranges = Vec::new();
        for pointer in &self.0 {
            let (bank, offset) = pointer.constant;
            let base = u64::from(constant(bank, offset)?)
                | u64::from(constant(bank, offset.wrapping_add(4))?) << 32;
            // Subword stores can update a whole aligned word. One translated
            // instruction writes at most sixteen bytes.
            // With only the high word known, any low word can appear.
            let first_base = if pointer.low_unknown {
                base & !u64::from(u32::MAX)
            } else {
                base
            };
            let first = first_base.checked_add_signed(*pointer.offsets.start())? & !3;
            let end = base
                .checked_add_signed(*pointer.offsets.end())?
                .checked_add(16)?;
            ranges.push(first..end);
        }
        if let Some(extra) = &self.1 {
            extra.intervals(&mut constant, &mut ranges)?;
        }
        Some(ranges)
    }
}

#[cfg(test)]
mod uniform_range_tests {
    use super::*;

    fn ins(op: Op) -> Instruction {
        Instruction {
            raw: 0,
            guard: Pred::TRUE,
            uniform: false,
            op,
        }
    }

    fn load(d: u8, offset: u16, size: u8) -> Instruction {
        let mut load = ins(Op::Uldc {
            d: UniformReg(d),
            src: Src::Const { bank: 0, offset },
            size,
        });
        load.guard = Pred {
            index: 0,
            negated: true,
        };
        load.uniform = true;
        load
    }

    fn store(reg: Reg, wide: bool, offset: i32) -> Instruction {
        ins(Op::Store {
            address: Address {
                reg,
                wide,
                offset,
                scale: 1,
                uniform: Some((UniformReg(4), true)),
            },
            data: Reg(3),
            space: Space::Global,
            size: 6,
            strong: false,
        })
    }

    #[test]
    fn uniform_writes_after_a_leaf_follow_only_the_proven_return() {
        let mut pair = load(4, 32, 5);
        pair.guard = Pred::TRUE;
        let link = |value| {
            ins(Op::Mov {
                d: Reg(6),
                src: Src::Imm(value),
                lanes: 15,
            })
        };
        let mut code = [
            pair,
            link(3 * 16),
            ins(Op::Call { offset: 2 * 16 }),
            store(Reg::ZERO, true, 8),
            ins(Op::Exit {
                condition: Pred::TRUE,
            }),
            ins(Op::Mov {
                d: Reg(5),
                src: Src::Imm(0),
                lanes: 15,
            }),
            ins(Op::Ret { target: Reg(6) }),
        ];
        let plan = UniformWriteRanges::compile(&code).unwrap();
        assert_eq!(
            plan.intervals(|bank, offset| match (bank, offset) {
                (0, 32) => Some(0x120),
                (0, 36) => Some(1),
                _ => None,
            })
            .unwrap()[0],
            0x1_0000_0128..0x1_0000_0138
        );
        // An unproven call, a changed return register or a conditional
        // return must leave the write unbounded.
        code[1] = link(4 * 16);
        assert!(UniformWriteRanges::compile(&code).is_none());
        code[1] = link(3 * 16);
        code[6].guard = Pred {
            index: 0,
            negated: false,
        };
        assert!(UniformWriteRanges::compile(&code).is_none());
        code[6].guard = Pred::TRUE;
        code[5] = link(0);
        assert!(UniformWriteRanges::compile(&code).is_none());
        let vote = |d, uniform_out| {
            ins(Op::Vote {
                d: Reg(d),
                p: 7,
                condition: Pred::TRUE,
                mode: 0,
                uniform_out,
            })
        };
        code[5] = vote(5, false);
        assert!(UniformWriteRanges::compile(&code).is_some());
        code[5] = vote(6, false);
        assert!(UniformWriteRanges::compile(&code).is_none());
        code[5] = vote(6, true);
        assert!(UniformWriteRanges::compile(&code).is_some());
        code[5] = vote(5, true);
        assert!(UniformWriteRanges::compile(&code).is_none());
    }

    fn carried_store() -> [Instruction; 3] {
        let zero = Operand {
            src: Src::Reg(Reg::ZERO),
            abs: false,
            neg: false,
        };
        let word = |offset| Operand {
            src: Src::Const { bank: 1, offset },
            ..zero
        };
        [
            ins(Op::Lea {
                d: Reg(4),
                a: Reg(6),
                b: word(32),
                c: zero,
                shift: 4,
                high: false,
                negate_shifted: false,
                extended: false,
                overflow: 2,
                carry_in: Pred::TRUE,
            }),
            ins(Op::Imad {
                d: Reg(5),
                a: zero,
                b: zero,
                c: word(36),
                carry_in: Some(Pred {
                    index: 2,
                    negated: false,
                }),
            }),
            ins(Op::Store {
                address: Address {
                    reg: Reg(4),
                    wide: true,
                    offset: -2,
                    scale: 1,
                    uniform: None,
                },
                data: Reg(0),
                space: Space::Global,
                size: 6,
                strong: false,
            }),
        ]
    }

    #[test]
    fn add_with_carry_bounds_a_register_pointer_across_a_word_boundary() {
        let mut code = carried_store();
        for i in &mut code {
            i.guard = Pred {
                index: 1,
                negated: true,
            };
        }
        let Op::Store { address, .. } = code[2].op else {
            unreachable!()
        };
        let atomic = ins(Op::Atomic {
            address: Address {
                offset: 12,
                ..address
            },
            d: Reg::ZERO,
            space: Space::Global,
            data: Reg(8),
            compare: None,
            operation: 1,
            kind: 0,
        });
        let [lower, upper, store] = code;
        let atomic = Instruction {
            guard: store.guard,
            ..atomic
        };
        let plan = UniformWriteRanges::compile_reaching(&[lower, upper, store, atomic]).unwrap();
        let evaluate = |base: u64| {
            plan.intervals(|bank, word| match (bank, word) {
                (1, 32) => Some(base as u32),
                (1, 36) => Some((base >> 32) as u32),
                _ => None,
            })
        };
        let base = 0x2_ffff_ffff;
        let end = base + u64::from(u32::MAX) + 12 + 16;
        assert_eq!(
            evaluate(base).unwrap().as_slice(),
            std::slice::from_ref(&(base - 3..end))
        );
        assert!(evaluate(1).is_none());
        assert!(evaluate(u64::MAX - 16).is_none());
        assert!(plan.intervals(|_, at| (at == 32).then_some(1)).is_none());
    }

    #[test]
    fn both_halves_must_execute_with_the_original_carry() {
        let [lower, upper, store] = carried_store();
        let valid = |code: &[Instruction]| UniformWriteRanges::compile_reaching(code).is_some();
        // Both an entry at IMAD.X and a back edge to the store skip a definition.
        assert!(!valid(&[branch(16, false), lower, upper, store]));
        assert!(!valid(&[lower, upper, store, branch(-32, false)]));
        assert!(valid(&[lower, upper, store, branch(-64, false)]));
        let pred = Pred {
            index: 1,
            negated: false,
        };
        assert!(!valid(&[
            Instruction {
                guard: pred,
                ..lower
            },
            upper,
            store
        ]));
        assert!(!valid(&[
            lower,
            Instruction {
                guard: pred,
                ..upper
            },
            store
        ]));
        let mut clobber = lower;
        let Op::Lea { d, .. } = &mut clobber.op else {
            unreachable!()
        };
        *d = Reg(0);
        assert!(!valid(&[lower, clobber, upper, store]));
        assert!(valid(&[lower, upper, clobber, store]));
        let Op::Lea { overflow, .. } = &mut clobber.op else {
            unreachable!()
        };
        *overflow = pred.index;
        let guarded = |i| Instruction { guard: pred, ..i };
        assert!(!valid(&[
            guarded(lower),
            guarded(upper),
            clobber,
            guarded(store)
        ]));
        assert!(!valid(&[lower, upper, lower, store]));
        assert!(!valid(&[
            lower,
            upper,
            Instruction {
                guard: pred,
                ..upper
            },
            store
        ]));
    }

    #[test]
    fn only_the_matching_unsigned_address_addition_is_accepted() {
        type Edit = fn(&mut [Instruction; 3]);
        fn change_lea(code: &mut [Instruction; 3]) -> &mut Op {
            &mut code[0].op
        }
        fn change_imad(code: &mut [Instruction; 3]) -> &mut Op {
            &mut code[1].op
        }
        let invalid: &[Edit] = &[
            |code| {
                if let Op::Lea { b, .. } = change_lea(code) {
                    b.neg = true
                }
            },
            |code| {
                if let Op::Lea { b, .. } = change_lea(code) {
                    b.src = Src::Const {
                        bank: 0,
                        offset: 32,
                    }
                }
            },
            |code| {
                if let Op::Lea { extended, .. } = change_lea(code) {
                    *extended = true
                }
            },
            |code| {
                if let Op::Lea { negate_shifted, .. } = change_lea(code) {
                    *negate_shifted = true
                }
            },
            |code| {
                if let Op::Imad { c, .. } = change_imad(code) {
                    c.src = Src::Const {
                        bank: 1,
                        offset: 40,
                    }
                }
            },
            |code| {
                if let Op::Imad { c, .. } = change_imad(code) {
                    c.neg = true
                }
            },
            |code| {
                if let Op::Imad { a, b, .. } = change_imad(code) {
                    a.src = Src::Imm(1);
                    b.src = Src::Reg(Reg(6))
                }
            },
            |code| {
                if let Op::Imad {
                    carry_in: Some(p), ..
                } = change_imad(code)
                {
                    p.negated = true
                }
            },
            |code| {
                if let Op::Imad {
                    carry_in: Some(p), ..
                } = change_imad(code)
                {
                    p.index = 3
                }
            },
            |code| code[1].uniform = true,
            |code| {
                if let Op::Store { address, .. } = &mut code[2].op {
                    address.wide = false
                }
            },
        ];
        for (n, change) in invalid.iter().enumerate() {
            let mut code = carried_store();
            change(&mut code);
            assert!(
                UniformWriteRanges::compile_reaching(&code).is_none(),
                "edit {n}"
            );
        }
    }

    #[test]
    fn complete_pair_definitions_after_partial_writes_bound_straight_line_stores() {
        let mut pair = load(4, 32, 5);
        pair.guard = Pred::TRUE;
        let partial = load(5, 64, 4);
        let write = store(Reg(2), false, 0);
        let plan = UniformWriteRanges::compile_reaching(&[partial, pair, write]).unwrap();
        let constants = |_, at| match at {
            32 => Some(0x100),
            36 => Some(8),
            _ => None,
        };
        assert_eq!(
            plan.intervals(constants).unwrap()[0],
            0x8_0000_0100..0x9_0000_010f
        );
        assert!(UniformWriteRanges::compile_reaching(&[pair, partial, write]).is_none());
    }

    #[test]
    fn uniform_pointer_additions_follow_their_carry_through_control_flow() {
        let reg = |n| Operand {
            src: Src::Reg(Reg(n)),
            abs: false,
            neg: false,
        };
        let uniform = |op| Instruction {
            uniform: true,
            ..ins(op)
        };
        let never = Pred {
            index: 7,
            negated: true,
        };
        let carry = Pred {
            index: 2,
            negated: false,
        };
        let call = |offset| Instruction {
            guard: carry,
            ..ins(Op::Call { offset })
        };
        let exit = ins(Op::Exit {
            condition: Pred::TRUE,
        });
        let write = store(Reg(2), false, 0);
        for base_register in [3, 4, 8] {
            let mut base = load(base_register, 32, 5);
            base.guard = Pred::TRUE;
            let low = uniform(Op::Iadd3 {
                d: Reg(4),
                a: reg(7),
                b: reg(base_register),
                c: reg(63),
                carry_out: [carry, Pred::TRUE],
                carry_in: [never; 2],
                extended: false,
            });
            let shifted_low = uniform(Op::Lea {
                d: Reg(4),
                a: Reg(7),
                b: reg(base_register),
                c: reg(63),
                shift: 1,
                high: false,
                negate_shifted: false,
                extended: false,
                overflow: 2,
                carry_in: never,
            });
            let high = uniform(Op::Iadd3 {
                d: Reg(5),
                a: reg(63),
                b: reg(base_register + 1),
                c: reg(63),
                carry_out: [Pred::TRUE; 2],
                carry_in: [carry, never],
                extended: true,
            });
            let mut add = low;
            let Op::Iadd3 { a, .. } = &mut add.op else {
                unreachable!()
            };
            a.src = Src::Imm(32);
            let fixed = store(Reg::ZERO, true, 0);
            let plan = UniformWriteRanges::compile_reaching(&[base, add, high, fixed]).unwrap();
            let span = plan
                .intervals(|_, word| match word {
                    32 => Some(0xffff_fff0),
                    36 => Some(8),
                    _ => None,
                })
                .unwrap();
            if base_register == 3 {
                // With a literal addend the expression evaluator can
                // recover the exact pair even when low clobbers high.
                // The new low is 16, so the high sum reads 16 + carry.
                assert_eq!(span[0], 0x11_0000_0010..0x11_0000_0020);
            } else {
                assert_eq!(span[0], 0x8_ffff_fff0..0x9_0000_0020);
            }
            for low in [low, shifted_low] {
                if base_register == 3 {
                    // The low sum replaces UR4, the high half of UR3:UR4.
                    // The high addition now reads the sum in place of the
                    // original high word, even though its carry is intact.
                    assert!(
                        UniformWriteRanges::compile_reaching(&[base, low, high, write]).is_none()
                    );
                    continue;
                }
                // The call goes straight to the exit on lanes that take it.
                let plan =
                    UniformWriteRanges::compile_reaching(&[base, low, call(32), high, write, exit])
                        .unwrap();
                let ranges = plan
                    .intervals(|_, word| match word {
                        32 => Some(0x100),
                        36 => Some(8),
                        _ => None,
                    })
                    .unwrap();
                assert_eq!(ranges[0], 0x8_0000_0100..0xa_0000_010e);
                // A path entering the store without its high word has no bound.
                assert!(
                    UniformWriteRanges::compile_reaching(&[base, low, call(16), high, write, exit])
                        .is_none()
                );
                // Even a conditional overwrite of the base invalidates the carry.
                assert!(
                    UniformWriteRanges::compile_reaching(&[
                        base,
                        low,
                        load(base_register + 1, 64, 4),
                        high,
                        write
                    ])
                    .is_none()
                );
            }
        }
    }

    #[test]
    fn a_forwarded_high_word_bounds_unknown_low_words() {
        let mut base = load(8, 32, 5);
        base.guard = Pred::TRUE;
        let copy_high = Instruction {
            uniform: true,
            ..ins(Op::Mov {
                d: Reg(5),
                src: Src::Uniform(UniformReg(9)),
                lanes: 15,
            })
        };
        let write = store(Reg::ZERO, false, -4);
        let plan = UniformWriteRanges::compile_reaching(&[base, copy_high, write]).unwrap();
        let ranges = plan
            .intervals(|_, word| match word {
                32 => Some(0x100),
                36 => Some(8),
                _ => None,
            })
            .unwrap();
        assert_eq!(ranges[0], 0x7_ffff_fffc..0x9_0000_010b);
        assert!(
            UniformWriteRanges::compile_reaching(&[base, load(9, 64, 4), copy_high, write])
                .is_none()
        );
    }

    fn branch(offset: i64, unconditional: bool) -> Instruction {
        let mut branch = ins(Op::Bra {
            offset,
            mode: 0,
            condition: Pred::TRUE,
        });
        if !unconditional {
            branch.guard = Pred {
                index: 0,
                negated: false,
            };
        }
        branch
    }

    #[test]
    fn reaching_definitions_survive_only_when_every_path_agrees() {
        let pair = |offset| {
            let mut pair = load(4, offset, 5);
            pair.guard = Pred::TRUE;
            pair
        };
        let write = store(Reg(2), false, 0);
        let mut code = [
            branch(32, false),
            pair(32),
            branch(16, true),
            pair(32),
            write,
        ];
        let matching = UniformWriteRanges::compile_reaching(&code).unwrap();
        assert_eq!(matching.intervals(|_, _| Some(0)).unwrap().len(), 1);
        code[3] = pair(64);
        assert!(UniformWriteRanges::compile_reaching(&code).is_none());
    }

    #[test]
    fn back_edges_can_invalidate_a_definition_seen_on_the_first_iteration() {
        let mut pair = load(4, 32, 5);
        pair.guard = Pred::TRUE;
        let partial = load(5, 64, 4);
        let write = store(Reg(2), false, 0);
        assert!(
            UniformWriteRanges::compile_reaching(&[pair, write, partial, branch(-48, false)])
                .is_none()
        );
        assert!(
            UniformWriteRanges::compile_reaching(&[pair, write, partial, branch(-64, false)])
                .is_some()
        );
    }

    #[test]
    fn branch_around_a_load_cannot_define_the_pointer() {
        let mut pair = load(4, 32, 5);
        pair.guard = Pred::TRUE;
        let write = store(Reg(2), false, 0);
        assert!(UniformWriteRanges::compile_reaching(&[branch(16, false), pair, write]).is_none());
        assert!(
            UniformWriteRanges::compile_reaching(&[pair, branch(16, true), load(5, 64, 4), write])
                .is_some()
        );
    }

    #[test]
    fn a_conditional_exit_keeps_the_fallthrough_write_reachable() {
        let exit = ins(Op::Exit {
            condition: Pred {
                index: 0,
                negated: false,
            },
        });
        let mut pair = load(4, 32, 5);
        pair.guard = Pred::TRUE;
        let write = store(Reg::ZERO, false, 4);
        let plan = UniformWriteRanges::compile_reaching(&[exit, pair, write]).unwrap();
        let ranges = plan.intervals(|_, _| Some(0)).unwrap();
        assert_eq!(ranges.len(), 1);
        assert_eq!(ranges[0], 4..20);
        let exit = ins(Op::Exit {
            condition: Pred::TRUE,
        });
        assert!(UniformWriteRanges::compile_reaching(&[exit, pair, write]).is_none());
    }

    fn literal(src: Src) -> Operand {
        Operand {
            src,
            neg: false,
            abs: false,
        }
    }

    fn uop(op: Op) -> Instruction {
        Instruction {
            uniform: true,
            ..ins(op)
        }
    }

    fn write_pair() -> [Instruction; 3] {
        let mov = |d, u| {
            ins(Op::Mov {
                d: Reg(d),
                src: Src::Uniform(UniformReg(u)),
                lanes: 15,
            })
        };
        let mut write = store(Reg(38), true, 0);
        let Op::Store { address, .. } = &mut write.op else {
            unreachable!()
        };
        address.uniform = None;
        [mov(38, 4), mov(39, 5), write]
    }

    // Run the emitted SPIR-V separately from the address analysis. Only
    // the expected destination is mapped. A guessed page is observable
    // even when the shader stores zero.
    fn check_store(code: &[Instruction], bank: &[u32], expected: u64, required: bool) {
        use crate::{compute, sim};
        use echora_shader_abi::{PAGE_SHIFT, PAGE_SIZE, PUSH_PAGE_TABLE_OFFSET};
        let translated = compute::translate(code, &compute::Layout::workgroup([1; 3])).unwrap();
        assert_eq!(translated.descriptors.len(), 1);
        let binding = translated.descriptors[0].binding;
        let table = 0x2000_0000u64;
        let device = 0x3000_0000u64;
        let mut push = vec![0; 128];
        let start = PUSH_PAGE_TABLE_OFFSET as usize;
        push[start..start + 8].copy_from_slice(&table.to_le_bytes());
        let page = u32::try_from(expected >> PAGE_SHIFT).unwrap();
        push[start + 8..start + 12].copy_from_slice(&page.to_le_bytes());
        push[start + 12..start + 16].copy_from_slice(&1u32.to_le_bytes());
        let constants = bank.iter().flat_map(|word| word.to_le_bytes()).collect();
        let report = sim::Machine::new(&translated.spirv).simulate(&sim::Inputs {
            workgroup_count: [1; 3],
            push,
            uniforms: [((0, binding), constants)].into(),
            memory: [
                (table, device.to_le_bytes().to_vec()),
                (device, vec![0xff; PAGE_SIZE as usize]),
            ]
            .into(),
            watch: std::iter::once(device..device + PAGE_SIZE).collect(),
            ..Default::default()
        });
        assert!(report.problems.is_empty(), "{:?}", report.problems);
        assert!(
            report.unmapped_pages.is_empty(),
            "{:?}",
            report.unmapped_pages
        );
        assert_eq!(report.writes.len(), 1);
        let write = &report.writes[0];
        assert_eq!(write.guest, Some(expected));
        let plan = UniformWriteRanges::compile(code).and_then(|plan| {
            plan.intervals(|index, offset| {
                assert_eq!(index, 0);
                bank.get(usize::from(offset / 4)).copied()
            })
        });
        if let Some(ranges) = plan {
            assert!(
                ranges
                    .iter()
                    .any(|r| r.start <= expected && r.end >= expected + write.new.len() as u64),
                "{expected:#x} outside {ranges:?}"
            );
        } else {
            assert!(!required, "lost the address of the simulated write");
        }
    }

    #[test]
    fn simulated_forward_branches_write_inside_dispatch_bounds() {
        let mut base = load(4, 0, 5);
        base.guard = Pred::TRUE;
        let exit = ins(Op::Exit {
            condition: Pred::TRUE,
        });
        let write = |offset| {
            let mut op = store(Reg(1), false, offset);
            if let Op::Store { data, size, .. } = &mut op.op {
                *data = Reg::ZERO;
                *size = 4;
            }
            op
        };
        let code = [
            base,
            ins(Op::S2r {
                d: Reg(1),
                special: 0x21,
            }),
            ins(Op::Isetp {
                p: 0,
                q: 7,
                a: literal(Src::Reg(Reg(1))),
                b: literal(Src::Const { bank: 0, offset: 8 }),
                compare: IntCompare::Ne,
                signed: false,
                combine: Combine::And,
                accumulate: Pred::TRUE,
                extended: None,
            }),
            branch(32, false),
            write(16),
            exit,
            write(64),
            exit,
        ];
        let plan = GlobalWrites::compile(&code).unwrap();
        for (flag, offset) in [(0, 16), (1, 64)] {
            let bank = [0x1000, 0, flag];
            let expected = 0x1000 + offset;
            check_store(&code, &bank, expected, false);
            let ranges = plan
                .intervals([1; 3], [1; 3], |_, byte| {
                    bank.get(usize::from(byte / 4)).copied()
                })
                .unwrap();
            assert!(
                ranges
                    .iter()
                    .any(|r| r.start <= expected && r.end >= expected + 4)
            );
        }
    }

    #[test]
    fn simulated_pointer_additions_write_inside_their_bounds() {
        let reg = |n| literal(Src::Reg(Reg(n)));
        let carry = Pred {
            index: 2,
            negated: false,
        };
        let never = Pred {
            index: 7,
            negated: true,
        };
        let exit = ins(Op::Exit {
            condition: Pred::TRUE,
        });
        let mut write = store(Reg::ZERO, false, 0);
        if let Op::Store { size, data, .. } = &mut write.op {
            *size = 4;
            *data = Reg::ZERO;
        }
        for source in [3, 4, 8] {
            let mut start = load(source, 0, 5);
            start.guard = Pred::TRUE;
            let mut shift = load(7, 8, 4);
            shift.guard = Pred::TRUE;
            let add = uop(Op::Iadd3 {
                d: Reg(4),
                a: reg(7),
                b: reg(source),
                c: reg(63),
                carry_out: [carry, Pred::TRUE],
                carry_in: [never; 2],
                extended: false,
            });
            let high = uop(Op::Iadd3 {
                d: Reg(5),
                a: reg(63),
                b: reg(source + 1),
                c: reg(63),
                carry_out: [Pred::TRUE; 2],
                carry_in: [carry, never],
                extended: true,
            });
            for low in [0x10u32, 0xffff_ff80] {
                let sum = u64::from(low) + 0x100;
                let upper = if source == 3 { sum as u32 } else { 8 };
                let expected = (u64::from(upper) << 32) + sum;
                check_store(
                    &[start, shift, add, high, write, exit],
                    &[low, 8, 0x100, 0],
                    expected,
                    source != 3,
                );
            }
        }
    }

    #[test]
    fn simulated_constant_products_cover_both_register_files() {
        // A multiply that overflows one word, followed by a signed
        // address displacement. Check both a uniform register pair and
        // a computed pair moved into the general register file.
        let reg = |n| literal(Src::Reg(Reg(n)));
        let exit = ins(Op::Exit {
            condition: Pred::TRUE,
        });
        let mut start = load(4, 0, 5);
        start.guard = Pred::TRUE;
        let mut stride = load(8, 8, 4);
        stride.guard = Pred::TRUE;
        let product = uop(Op::ImadWide {
            d: Reg(4),
            a: reg(8),
            b: literal(Src::Imm(3072)),
            c: reg(4),
            signed: false,
            high: false,
            carry_out: 7,
            carry_in: None,
        });
        let scalar = |mut write: Instruction| {
            let Op::Store {
                address,
                size,
                data,
                ..
            } = &mut write.op
            else {
                unreachable!()
            };
            *size = 4;
            *data = Reg::ZERO;
            address.offset = -32;
            write
        };
        let [lo, hi, general] = write_pair();
        let uniform = scalar(store(Reg::ZERO, false, 0));
        let general = scalar(general);
        for n in [0, 1, 0x12_3456, 0xff_ffff] {
            let bank = [0xffff_fff0, 3, n, 0];
            let address = 0x3_ffff_fff0 + u64::from(n) * 3072 - 32;
            check_store(
                &[start, stride, product, uniform, exit],
                &bank,
                address,
                true,
            );
            check_store(
                &[start, stride, product, lo, hi, general, exit],
                &bank,
                address,
                true,
            );
        }
    }

    #[test]
    fn derived_pointer_uses_the_same_wrapping_product_as_the_shader() {
        let reg = |n| literal(Src::Reg(Reg(n)));
        let seed = |d, bank, offset| {
            uop(Op::Uldc {
                d: UniformReg(d),
                src: Src::Const { bank, offset },
                size: 5,
            })
        };
        let [lo, hi, write] = write_pair();
        // The high word of a 64-bit stride contributes a second product.
        let code = [
            seed(4, 1, 0),
            seed(8, 0, 144),
            uop(Op::Uldc {
                d: UniformReg(6),
                src: Src::Const {
                    bank: 0,
                    offset: 40,
                },
                size: 4,
            }),
            uop(Op::ImadWide {
                d: Reg(4),
                a: reg(6),
                b: reg(8),
                c: reg(4),
                signed: false,
                high: false,
                carry_out: 7,
                carry_in: None,
            }),
            uop(Op::Imad {
                d: Reg(6),
                a: reg(6),
                b: reg(9),
                c: reg(63),
                carry_in: None,
            }),
            uop(Op::Iadd3 {
                d: Reg(5),
                a: reg(5),
                b: reg(6),
                c: reg(63),
                carry_out: [Pred::TRUE; 2],
                carry_in: [Pred::TRUE; 2],
                extended: false,
            }),
            lo,
            hi,
            write,
        ];
        let plan = UniformWriteRanges::compile(&code).unwrap();
        let mut state = 1_u64;
        let mut word = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state
        };
        for _ in 0..1024 {
            let base = word();
            let stride = word();
            let mul = word() as u32;
            let fetch = |bank, offset| match (bank, offset) {
                (1, 0) => Some(base as u32),
                (1, 4) => Some((base >> 32) as u32),
                (0, 144) => Some(stride as u32),
                (0, 148) => Some((stride >> 32) as u32),
                (0, 40) => Some(mul),
                _ => None,
            };
            let addr = base.wrapping_add(stride.wrapping_mul(u64::from(mul)));
            let result = plan.intervals(fetch).unwrap();
            assert_eq!(result.len(), 1);
            assert_eq!(result[0], addr & !3..addr + 16);
        }
        for missing in [(1, 0), (1, 4), (0, 144), (0, 148), (0, 40)] {
            assert!(
                plan.intervals(|b, o| ((b, o) != missing).then_some(9))
                    .is_none()
            );
        }
        for mutate in [2, 3, 4, 5, 6, 7] {
            let mut conditional = code;
            conditional[mutate].guard = Pred {
                index: 1,
                negated: false,
            };
            assert!(
                UniformWriteRanges::compile(&conditional).is_none(),
                "{mutate}"
            );
        }
        let mut skipped = code.to_vec();
        skipped.insert(3, branch(16, false));
        assert!(UniformWriteRanges::compile(&skipped).is_none());
        let mut looped = code.to_vec();
        looped.insert(6, branch(-64, false));
        assert!(UniformWriteRanges::compile(&looped).is_none());
    }

    #[test]
    fn computed_pointer_carry_must_reach_the_high_addition() {
        let reg = |n| literal(Src::Reg(Reg(n)));
        let carry = Pred {
            index: 0,
            negated: false,
        };
        let never = Pred {
            index: 7,
            negated: true,
        };
        let [lo, hi, write] = write_pair();
        let mut code = [
            Instruction {
                guard: Pred::TRUE,
                ..load(4, 32, 5)
            },
            uop(Op::Iadd3 {
                d: Reg(4),
                a: reg(4),
                b: literal(Src::Imm(12)),
                c: reg(63),
                carry_out: [carry, Pred::TRUE],
                carry_in: [Pred::TRUE; 2],
                extended: false,
            }),
            uop(Op::BitCount {
                d: Reg(8),
                src: reg(4),
                invert: false,
            }),
            uop(Op::Iadd3 {
                d: Reg(5),
                a: reg(63),
                b: reg(5),
                c: reg(63),
                carry_out: [Pred::TRUE; 2],
                carry_in: [carry, never],
                extended: true,
            }),
            lo,
            hi,
            write,
        ];
        let plan = UniformWriteRanges::compile(&code).unwrap();
        for base in [
            0_u64,
            3,
            0xffff_fff3,
            0xffff_fff4,
            0x4_ffff_ffff,
            u64::MAX - 4,
        ] {
            let addr = base.wrapping_add(12);
            let result = plan
                .intervals(|b, o| match (b, o) {
                    (0, 32) => Some(base as u32),
                    (0, 36) => Some((base >> 32) as u32),
                    _ => None,
                })
                .unwrap();
            assert_eq!(result.len(), 1);
            assert_eq!(result[0], addr & !3..addr + 16);
        }
        for bad in [
            branch(0, false),
            uop(Op::BitCount {
                d: Reg(4),
                src: reg(4),
                invert: false,
            }),
            code[3],
        ] {
            let mut modified = code;
            modified[2] = bad;
            assert!(UniformWriteRanges::compile(&modified).is_none());
        }
        let Op::Iadd3 { carry_in, .. } = &mut code[3].op else {
            unreachable!()
        };
        carry_in[0].negated = true;
        assert!(UniformWriteRanges::compile(&code).is_none());
    }

    #[test]
    fn a_switch_proof_must_cover_every_destination_and_fallthrough() {
        use crate::jump_tables::JumpTargets;
        let pair = Instruction {
            guard: Pred::TRUE,
            ..load(4, 32, 5)
        };
        let [lo, hi, write] = write_pair();
        // A bypass jumps directly to hi without defining the low word.
        let mut code = [
            pair,
            ins(Op::Brx {
                target: Src::Reg(Reg(7)),
            }),
            branch(16, true),
            lo,
            hi,
            write,
        ];
        let check = |stream: &[Instruction], dest: &[usize]| {
            let jump = JumpTargets([(1, dest.to_vec())].into());
            UniformWriteRanges::compile_resolved(stream, Some(&jump)).is_some()
        };
        assert!(UniformWriteRanges::compile(&code).is_none());
        assert!(!check(&code, &[]));
        assert!(!check(&code, &[6]));
        assert!(check(&code, &[3]));
        assert!(!check(&code, &[3, 4]));
        assert!(!check(&code, &[3, 2]));
        code[1].guard = Pred {
            index: 0,
            negated: false,
        };
        assert!(!check(&code, &[3]));
    }

    #[test]
    fn uniform_add_only_invalidates_the_word_it_overwrites() {
        let mut pair = load(4, 32, 5);
        pair.guard = Pred::TRUE;
        let value = Operand {
            src: Src::Imm(1),
            abs: false,
            neg: false,
        };
        let add = |d| {
            let mut instruction = ins(Op::Iadd3 {
                d: Reg(d),
                a: value,
                b: value,
                c: value,
                carry_out: [Pred::TRUE; 2],
                carry_in: [Pred::TRUE; 2],
                extended: false,
            });
            instruction.uniform = true;
            instruction
        };
        let write = store(Reg(2), false, 0);
        for d in [0, 3, 6, 62, 63] {
            let plan = UniformWriteRanges::compile_reaching(&[pair, add(d), write]).unwrap();
            assert!(!plan.0[0].low_unknown);
        }
        let plan = UniformWriteRanges::compile_reaching(&[pair, add(4), write]).unwrap();
        assert!(plan.0[0].low_unknown);
        // Replacing the high word invalidates the original pointer.
        // A fresh constant expression is sufficient to bound the new pair.
        let plan = UniformWriteRanges::compile_reaching(&[pair, add(5), write]).unwrap();
        assert!(plan.0.is_empty());
        let result = plan
            .intervals(|bank, offset| (bank == 0 && offset == 32).then_some(32))
            .unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0], 0x3_0000_0020..0x4_0000_002f);
        let mut unknown = add(5);
        let Op::Iadd3 { a, .. } = &mut unknown.op else {
            unreachable!()
        };
        a.src = Src::Uniform(UniformReg(7));
        assert!(UniformWriteRanges::compile_reaching(&[pair, unknown, write]).is_none());
    }

    #[test]
    fn declines_wrapping_addresses() {
        let mut pair = load(4, 32, 5);
        pair.guard = Pred::TRUE;
        let plan = UniformWriteRanges::compile_reaching(&[pair, store(Reg(2), false, 8)]).unwrap();
        assert!(plan.intervals(|_, _| Some(u32::MAX)).is_none());
        let plan =
            UniformWriteRanges::compile_reaching(&[pair, store(Reg::ZERO, true, -8)]).unwrap();
        assert!(plan.intervals(|_, _| Some(0)).is_none());
    }
}
