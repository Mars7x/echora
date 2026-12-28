//! Bound addresses that are built from constant-bank words using the
//! handle reader's existing word expressions. Only equal expressions
//! survive joins. Discard all facts at loop headers and keep a carry bit
//! only along a single straight-line path.

use super::{
    Address, Compiler, Expr, HandleReads, Id, Input, Instruction, Op, Pred, Reg, Src, Successors,
    UniformDefinitions, Value,
};

/// Addresses calculated solely from constant words and literals.
#[derive(Debug)]
pub(super) struct ComputedPointers {
    words: HandleReads,
    pairs: Vec<([Id; 2], i32, bool)>,
}

pub(super) struct Values {
    normal: [Value; 256],
    uniform: [Value; 64],
}

impl Values {
    pub(super) fn of(c: &Compiler) -> Self {
        Self {
            normal: c.registers,
            uniform: c.uniforms,
        }
    }
    pub(super) fn restore(&self, c: &mut Compiler) {
        c.registers = self.normal;
        c.uniforms = self.uniform;
    }
    pub(super) fn intersect(&mut self, c: &Compiler) {
        for (x, y) in self
            .normal
            .iter_mut()
            .zip(&c.registers)
            .chain(self.uniform.iter_mut().zip(&c.uniforms))
        {
            if x != y {
                *x = None;
            }
        }
    }
}

impl ComputedPointers {
    fn address(c: &Compiler, insn: Instruction, a: Address) -> Option<([Id; 2], i32, bool)> {
        if insn.uniform || a.scale != 1 {
            return None;
        }
        let (reg, uniform, dynamic) = match a.uniform {
            Some((u, true)) if u.0 < 62 && (!a.wide || a.reg == Reg::ZERO) => {
                (Reg(u.0), true, a.reg != Reg::ZERO)
            }
            None if a.wide && a.reg.0 < 254 => (a.reg, false, false),
            _ => return None,
        };
        let pair = [
            c.register(reg, uniform),
            c.register(Reg(reg.0 + 1), uniform),
        ];
        let [Some(lo), Some(hi)] = pair else {
            return None;
        };
        Some(([lo, hi], a.offset, dynamic))
    }

    // Clear at least the words written by an instruction we can model.
    // False asks the caller to forget the whole register file.
    fn advance(c: &mut Compiler, insn: Instruction, carry: &mut Option<(u8, Id)>) -> bool {
        let previous = carry.take();
        match insn.op {
            Op::BitCount { d, .. } if insn.uniform => {
                *carry = previous;
                c.set_register(d, true, None);
                true
            }
            Op::Iadd3 {
                d,
                a,
                b,
                c: last,
                carry_out,
                carry_in,
                extended,
            } if insn.uniform
                && insn.guard.is_true()
                && !a.neg
                && !b.neg
                && !last.neg
                && matches!(last.src, Src::Reg(Reg(63)) | Src::Imm(0)) =>
            {
                let x = c.source(a.src, true);
                let y = c.source(b.src, true);
                let mut sum = c.binary(x, y, Expr::Add);
                if !extended
                    && carry_out[0].index < 7
                    && carry_out[1].index == 7
                    && let (Some(x), Some(y)) = (x, y)
                {
                    let bit = c.push(Expr::MultiplyAddWide {
                        a: 1,
                        b: x,
                        c: [y, 0],
                        high: true,
                    });
                    *carry = Some((carry_out[0].index, bit));
                }
                if extended {
                    let bit = previous.and_then(|(p, id)| {
                        (carry_in[0]
                            == Pred {
                                index: p,
                                negated: false,
                            }
                            && carry_in[1]
                                == Pred {
                                    index: 7,
                                    negated: true,
                                })
                        .then_some(id)
                    });
                    sum = c.binary(sum, bit, Expr::Add);
                }
                c.set_register(d, true, sum);
                true
            }
            Op::Mov { .. } | Op::Imad { .. } => c.instruction(insn),
            Op::ImadWide { d, .. } => {
                if !c.instruction(insn) {
                    c.set_register(d, insn.uniform, None);
                    c.set_register(Reg(d.0.saturating_add(1)), insn.uniform, None);
                }
                true
            }
            Op::Iadd3 { d, .. } => {
                if !c.instruction(insn) {
                    c.set_register(d, insn.uniform, None);
                }
                true
            }
            Op::Uldc {
                src: Src::Const { bank, offset },
                ..
            } if offset.is_multiple_of(4) && bank < 18 => c.instruction(insn),
            Op::Brx { .. }
            | Op::Bra { mode: 0, .. }
            | Op::Exit { .. }
            | Op::Store { .. }
            | Op::Isetp { .. }
            | Op::Fsetp { .. }
            | Op::Plop3 { .. }
            | Op::Depbar
            | Op::Bssy
            | Op::Bsync
            | Op::Nop
            | Op::Errbar
            | Op::Ldgdepbar => true,
            Op::R2ur { d, .. } | Op::Redux { d, .. } => {
                c.set_register(Reg(d.0), true, None);
                true
            }
            Op::Vote { d, uniform_out, .. } => {
                c.set_register(d, uniform_out || insn.uniform, None);
                true
            }
            Op::F2i {
                d, dst_size: 0..=2, ..
            }
            | Op::I2f { d, dst_size: 2, .. }
            | Op::F2ip { d, .. }
            | Op::Prmt { d, .. }
            | Op::Fadd { d, .. }
            | Op::Fmul { d, .. }
            | Op::Ffma { d, .. }
            | Op::Fmnmx { d, .. }
            | Op::Mufu { d, .. }
            | Op::P2r { d, .. }
            | Op::Brev { d, .. }
            | Op::Shfl { d, .. }
            | Op::Imnmx { d, .. }
            | Op::BitCount { d, .. }
            | Op::Flo { d, .. }
            | Op::S2r { d, .. }
            | Op::Lop3 { d, .. }
            | Op::Shf { d, .. }
            | Op::Lea { d, .. }
            | Op::Sel { d, .. } => {
                c.set_register(d, insn.uniform, None);
                true
            }
            Op::F2i { d, .. } | Op::I2f { d, .. } | Op::Cs2r { d, .. } if !insn.uniform => {
                c.set_register(d, false, None);
                c.set_register(Reg(d.0.saturating_add(1)), false, None);
                true
            }
            Op::Atomic { d, .. } | Op::Load { d, .. } | Op::Ldc { d, .. } => {
                let words = match insn.op {
                    Op::Load { size: 0..=4, .. }
                    | Op::Ldc { size: 0..=4, .. }
                    | Op::Atomic {
                        kind: 0 | 1 | 3, ..
                    } => 1,
                    Op::Load { size: 5, .. } | Op::Ldc { size: 5, .. } => 2,
                    _ => 4,
                };
                for i in 0..words {
                    c.set_register(Reg(d.0.saturating_add(i)), insn.uniform, None);
                }
                true
            }
            _ => false,
        }
    }

    pub(super) fn compile(
        code: &[Instruction],
        edges: &[Successors<'_>],
        unknown: &[(usize, Address)],
        reachable: &[Option<UniformDefinitions>],
    ) -> Option<Self> {
        let mut c = Compiler::new();
        let empty = Values::of(&c);
        let mut pairs = Vec::new();
        let mut need = unknown.iter().peekable();
        let mut incoming = std::collections::HashMap::<usize, Box<Values>>::new();
        let mut loops = vec![false; code.len()];
        for (i, jumps) in edges.iter().enumerate() {
            for j in jumps.iter() {
                if j <= i {
                    loops[j] = true;
                }
            }
        }
        let mut straight = false;
        let mut carry = None;
        for (i, &insn) in code.iter().enumerate() {
            if reachable[i].is_none() {
                straight = false;
                continue;
            }
            if loops[i] || !straight || incoming.contains_key(&i) {
                carry = None;
            }
            if loops[i] {
                empty.restore(&mut c);
            } else if let Some(mut state) = incoming.remove(&i) {
                if straight {
                    state.intersect(&c);
                }
                state.restore(&mut c);
            } else if !straight {
                empty.restore(&mut c);
            }
            if let Some(&&(at, a)) = need.peek()
                && at == i
            {
                pairs.push(Self::address(&c, insn, a)?);
                need.next();
                if need.peek().is_none() {
                    break;
                }
            }
            let accepted = Self::advance(&mut c, insn, &mut carry);
            if !accepted {
                empty.restore(&mut c);
            }
            straight = false;
            for j in edges[i].iter() {
                if j == i + 1 {
                    straight = true;
                } else if j > i && !loops[j] {
                    incoming
                        .entry(j)
                        .and_modify(|s| s.intersect(&c))
                        .or_insert_with(|| Box::new(Values::of(&c)));
                }
            }
        }
        if need.next().is_some() {
            return None;
        }
        // A predicated choice, memory input or lane-dependent value would
        // require more than the constant snapshot at dispatch time.
        let mut levels = Vec::<u16>::new();
        for &e in &c.expressions {
            let depth = match e {
                Expr::Literal(_) | Expr::Constant { .. } => 1,
                Expr::Add(a, b) | Expr::Multiply(a, b) => levels[a].max(levels[b]) + 1,
                Expr::MultiplyAddWide {
                    a, b, c: [l, h], ..
                } => levels[a].max(levels[b]).max(levels[l]).max(levels[h]) + 1,
                _ => return None,
            };
            if depth > 96 {
                return None;
            }
            levels.push(depth);
        }
        let words = HandleReads {
            expressions: c.expressions,
            handles: Vec::new(),
            constant_banks: 0,
        };
        Some(Self { words, pairs })
    }
    pub(super) fn intervals(
        &self,
        constant: &mut impl FnMut(u8, u16) -> Option<u32>,
        ranges: &mut Vec<std::ops::Range<u64>>,
    ) -> Option<()> {
        let mut cache = vec![None; self.words.expressions.len()];
        let mut word = |id| {
            self.words.word(
                id,
                &mut |input| match input {
                    Input::Constant { bank, offset } if bank < 18 && offset.is_multiple_of(4) => {
                        constant(bank, offset)
                    }
                    _ => None,
                },
                &mut cache,
            )
        };
        for &(pair, offset, dynamic) in &self.pairs {
            let base = u64::from(word(pair[0])?) | u64::from(word(pair[1])?) << 32;
            let low = base.checked_add_signed(i64::from(offset))?;
            let end = low
                .checked_add(if dynamic { u64::from(u32::MAX) } else { 0 })?
                .checked_add(16)?;
            ranges.push((low & !3)..end);
        }
        Some(())
    }
}
