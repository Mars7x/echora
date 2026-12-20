//! Recognize dispatches whose only global memory traffic is one contiguous
//! series of reductions through a uniform pointer. The whole run must be in
//! the same basic block as the load that defines its address. A lane can skip
//! the block, but cannot enter after the definition.

use std::ops::Range;

use super::{Instruction, JumpTargets, Op, Pred, Reg, Src, UniformReg, blocks_for_targets};
use crate::decode::{Address, Space};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Reduction {
    bank: u8,
    offset: u16,
    add: u32,
    displacement: i32,
    size: u64,
}

impl Reduction {
    /// Use the same indirect destinations that specialized the translation.
    pub fn from_program(program: &[u8], targets: Option<&JumpTargets>) -> Option<Self> {
        Self::analyze(&crate::program_code(program).ok()?, targets)
    }

    fn analyze(code: &[Instruction], targets: Option<&JumpTargets>) -> Option<Self> {
        let mut first = None;
        let mut last = 0;
        for (index, instruction) in code.iter().enumerate() {
            match instruction.op {
                Op::Brx { .. } => {
                    if targets?.0.get(&index)?.is_empty() {
                        return None;
                    }
                }
                Op::Ret { .. }
                | Op::Call { .. }
                | Op::Unknown { .. }
                | Op::Ldgsts { .. }
                | Op::Surface { .. }
                | Op::SurfaceReduce { .. }
                | Op::Load {
                    space: Space::Global,
                    ..
                }
                | Op::Store {
                    space: Space::Global,
                    ..
                } => return None,
                Op::Atomic {
                    space: Space::Global,
                    ..
                } => {
                    first.get_or_insert(index);
                    last = index;
                }
                _ => {}
            }
        }
        let first = first?;
        let (reg, displacement) = reduction(code[first])?;
        let mut size = 4;
        for &instruction in &code[first + 1..last + 1] {
            let (next, offset) = reduction(instruction)?;
            if next != reg || i64::from(offset) != i64::from(displacement) + size {
                return None;
            }
            size += 4;
        }
        let block = blocks_for_targets(code, targets)
            .ok()?
            .into_iter()
            .find(|block| block.start <= first && last < block.body_end)?;
        let prefix = &code[block.start..first];
        let (load, add) = match prefix {
            [.., load, low, high] if matches!(high.op, Op::Iadd3 { .. }) => {
                (*load, pointer_add(*low, *high, reg)?)
            }
            [.., load] => (*load, 0),
            [] => return None,
        };
        let Op::Uldc {
            d,
            src: Src::Const { bank, offset },
            size: 5,
        } = load.op
        else {
            return None;
        };
        if !load.guard.is_true()
            || !load.uniform
            || d != reg
            || d.0 >= 62
            || offset % 4 != 0
            || offset > u16::MAX - 7
        {
            return None;
        }
        Some(Self {
            bank,
            offset,
            add,
            displacement,
            size: size as u64,
        })
    }

    /// Resolve the touched bytes against the uniform data actually bound.
    pub fn range(self, mut word: impl FnMut(u8, u16) -> Option<u32>) -> Option<Range<u64>> {
        let low = word(self.bank, self.offset)?;
        let high = word(self.bank, self.offset + 4)?;
        let base = u64::from(low) | u64::from(high) << 32;
        let start = base
            .checked_add(u64::from(self.add))?
            .checked_add_signed(i64::from(self.displacement))?;
        if start % 4 != 0 {
            return None;
        }
        Some(start..start.checked_add(self.size)?)
    }
}

fn reduction(instruction: Instruction) -> Option<(UniformReg, i32)> {
    match instruction.op {
        Op::Atomic {
            d: Reg::ZERO,
            space: Space::Global,
            address:
                Address {
                    reg: Reg::ZERO,
                    wide: true,
                    scale: 1,
                    uniform: Some((reg, true)),
                    offset,
                },
            operation: 0,
            compare: None,
            kind: 0 | 1 | 3,
            ..
        } if instruction.guard.is_true() && !instruction.uniform => Some((reg, offset)),
        _ => None,
    }
}

/// The optional 64-bit add must propagate exactly the low word's carry.
/// Integer IADD3 ignores the absolute value bit.
fn pointer_add(low: Instruction, high: Instruction, reg: UniformReg) -> Option<u32> {
    if ![low, high].iter().all(|i| i.uniform && i.guard.is_true()) {
        return None;
    }
    let Op::Iadd3 {
        d,
        a,
        b,
        c,
        carry_out: [carry, other],
        extended: false,
        ..
    } = low.op
    else {
        return None;
    };
    let Src::Imm(add) = b.src else { return None };
    let zero = Src::Reg(Reg(UniformReg::ZERO.0));
    if d.0 != reg.0
        || a.src != Src::Reg(d)
        || c.src != zero
        || a.neg
        || b.neg
        || c.neg
        || carry.index >= 7
        || carry.negated
        || other.index != 7
    {
        return None;
    }
    let Op::Iadd3 {
        d,
        a,
        b,
        c,
        carry_in: [input, extra],
        extended: true,
        ..
    } = high.op
    else {
        return None;
    };
    if reg.0 >= 62
        || d.0 != reg.0 + 1
        || a.src != zero
        || b.src != Src::Reg(d)
        || c.src != zero
        || a.neg
        || b.neg
        || c.neg
        || input != carry
        || extra
            != (Pred {
                index: 7,
                negated: true,
            })
    {
        return None;
    }
    Some(add)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Operand;

    fn sequence() -> Vec<Instruction> {
        let op = |op, uniform| Instruction {
            op,
            raw: 0,
            guard: Pred::TRUE,
            uniform,
        };
        let word = |src| Operand {
            src,
            neg: false,
            abs: false,
        };
        let zero = word(Src::Reg(Reg(63)));
        let carry = Pred {
            index: 1,
            negated: false,
        };
        let off = Pred {
            index: 7,
            negated: true,
        };
        let atomic = |offset| {
            op(
                Op::Atomic {
                    d: Reg::ZERO,
                    space: Space::Global,
                    address: Address {
                        reg: Reg::ZERO,
                        wide: true,
                        scale: 1,
                        uniform: Some((UniformReg(8), true)),
                        offset,
                    },
                    operation: 0,
                    kind: 3,
                    compare: None,
                    data: Reg(5),
                },
                false,
            )
        };
        vec![
            op(
                Op::Uldc {
                    d: UniformReg(8),
                    src: Src::Const {
                        bank: 3,
                        offset: 20,
                    },
                    size: 5,
                },
                true,
            ),
            op(
                Op::Iadd3 {
                    d: Reg(8),
                    a: word(Src::Reg(Reg(8))),
                    b: word(Src::Imm(28)),
                    c: zero,
                    carry_out: [carry, Pred::TRUE],
                    carry_in: [off, off],
                    extended: false,
                },
                true,
            ),
            op(
                Op::Iadd3 {
                    d: Reg(9),
                    a: zero,
                    b: word(Src::Reg(Reg(9))),
                    c: zero,
                    carry_out: [Pred::TRUE; 2],
                    carry_in: [carry, off],
                    extended: true,
                },
                true,
            ),
            atomic(-8),
            atomic(-4),
            op(
                Op::Exit {
                    condition: Pred::TRUE,
                },
                false,
            ),
        ]
    }

    fn resolve(plan: Reduction, base: u64) -> Option<Range<u64>> {
        plan.range(|bank, at| match (bank, at) {
            (3, 20) => Some(base as u32),
            (3, 24) => Some((base >> 32) as u32),
            _ => None,
        })
    }

    #[test]
    fn resolve_both_words_and_check_the_interval() {
        let mut code = sequence();
        let plan = Reduction::analyze(&code, None).unwrap();
        assert_eq!(
            resolve(plan, 0x2_ffff_fff0),
            Some(0x3_0000_0004..0x3_0000_000c)
        );
        assert_eq!(resolve(plan, 0x17), None);
        assert_eq!(resolve(plan, u64::MAX - 15), None);
        assert_eq!(plan.range(|_, _| None), None);
        code.drain(1..3);
        let direct = Reduction::analyze(&code, None).unwrap();
        assert_eq!(resolve(direct, 64), Some(56..64));
        assert_eq!(resolve(direct, 4), None);
    }

    #[test]
    fn jumps_cannot_skip_the_pointer_or_enter_the_run() {
        let mut code = sequence();
        let mut jump = code[0];
        jump.op = Op::Brx {
            target: Src::Uniform(UniformReg(3)),
        };
        code.insert(0, jump);
        assert!(Reduction::analyze(&code, None).is_none());
        let targets = |at| JumpTargets([(0, vec![1, at])].into());
        assert!(Reduction::analyze(&code, Some(&targets(6))).is_some());
        for at in 2..=5 {
            assert!(Reduction::analyze(&code, Some(&targets(at))).is_none());
            code[0].op = Op::Bra {
                mode: 0,
                offset: (at as i64 - 1) * 16,
                condition: Pred::TRUE,
            };
            assert!(Reduction::analyze(&code, None).is_none());
            code[0] = jump;
        }
    }

    #[test]
    fn an_additional_global_access_requires_the_original_table() {
        let original = sequence();
        let Op::Atomic { address, .. } = original[3].op else {
            unreachable!()
        };
        for op in [
            Op::Load {
                d: Reg(1),
                space: Space::Global,
                address,
                size: 4,
                condition: Pred::TRUE,
                strong: false,
            },
            Op::Store {
                data: Reg(1),
                space: Space::Global,
                address,
                size: 4,
                strong: true,
            },
            Op::Ldgsts {
                shared: Reg(0),
                shared_offset: 0,
                global: Reg(4),
                global_offset: 8,
                enable: Pred::TRUE,
            },
        ] {
            for index in [0, original.len() - 1] {
                let mut code = original.clone();
                code.insert(index, Instruction { op, ..original[3] });
                assert!(Reduction::analyze(&code, None).is_none());
            }
        }
    }

    #[test]
    fn only_word_additions_without_a_return_value_qualify() {
        for kind in 0..=7 {
            for operation in 0..=10 {
                let mut code = sequence();
                let Op::Atomic {
                    kind: ty,
                    operation: op,
                    ..
                } = &mut code[3].op
                else {
                    unreachable!()
                };
                *ty = kind;
                *op = operation;
                assert_eq!(
                    Reduction::analyze(&code, None).is_some(),
                    operation == 0 && matches!(kind, 0 | 1 | 3)
                );
            }
        }
    }

    #[test]
    fn guards_bad_carry_and_hidden_accesses_are_rejected() {
        let clean = sequence();
        for n in 0..5 {
            let mut code = clean.clone();
            code[n].guard.index = 2;
            assert!(Reduction::analyze(&code, None).is_none());
            code[n] = clean[n];
            code[n].uniform ^= true;
            assert!(Reduction::analyze(&code, None).is_none());
        }
        let mut code = clean.clone();
        if let Op::Iadd3 {
            ref mut carry_in, ..
        } = code[2].op
        {
            carry_in[0].negated = true;
        }
        assert!(Reduction::analyze(&code, None).is_none());
        for i in 0..6 {
            let mut code = clean.clone();
            if let Op::Atomic {
                ref mut address,
                ref mut d,
                ..
            } = code[4].op
            {
                match i {
                    0 => address.offset += 4,
                    1 => address.uniform = Some((UniformReg(8), false)),
                    2 => address.reg = Reg(3),
                    3 => *d = Reg(13),
                    4 => code.insert(0, clean[4]),
                    _ => code.insert(
                        0,
                        Instruction {
                            op: Op::Ret { target: Reg(2) },
                            ..clean[4]
                        },
                    ),
                }
            }
            assert!(Reduction::analyze(&code, None).is_none());
        }
    }
}
