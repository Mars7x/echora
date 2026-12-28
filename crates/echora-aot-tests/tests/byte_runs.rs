//! Short-circuiting byte comparisons against the instruction interpreter,
//! with the last accessible byte on either side at the first exit.
#![cfg(any(target_os = "linux", windows))]
#![allow(clippy::unwrap_used)]

mod common;

use common::{DATA, DATA_SIZE, Random, State, interpret};
use echora_aot_tests::{Core, Machine, Trap};
use echora_lift::aarch64::{Instruction, decode};

#[allow(
    missing_debug_implementations,
    clippy::all,
    dead_code,
    unused_imports,
    unused_parens,
    unreachable_code
)]
mod lifted {
    include!(concat!(env!("OUT_DIR"), "/lifted_byte_runs.rs"));
}
use lifted::{BASE, ENTRIES, WORDS, structured, windows};

/// State before every instruction up to and including the SVC.
fn reference(mut pc: u64, state: &mut State) -> Vec<(u64, [u64; 31], u8)> {
    let mut trace = Vec::new();
    loop {
        assert!(trace.len() < 192);
        trace.push((pc, state.x, state.nzcv));
        let word = WORDS[((pc - BASE) / 4) as usize];
        if word == 0xd400_00e1 {
            return trace;
        }
        let instruction = decode(word, pc);
        pc = match instruction {
            Instruction::Branch { target, link } => {
                if link {
                    state.x[30] = pc + 4;
                }
                target
            }
            Instruction::BranchReg { rn, .. } => state.x[rn as usize],
            _ => match (interpret(&instruction, state).unwrap(), instruction) {
                (
                    true,
                    Instruction::BranchCond { target, .. }
                    | Instruction::CompareBranch { target, .. },
                ) => target,
                _ => pc + 4,
            },
        };
    }
}

type Dispatch = fn(&mut Core) -> Result<(), Trap>;

fn exercise(
    m: &mut Machine,
    dispatch: Dispatch,
    trace: &[(u64, [u64; 31], u8)],
    budget: u64,
    slice: u64,
) {
    m.core.cpu.pc = trace[0].0;
    m.core.cpu.regs = trace[0].1;
    m.core.cpu.nzcv = trace[0].2;
    m.core.steps = 0;
    m.core.max_steps = budget;
    m.core.host_check_at = slice;
    m.core.rearm();
    loop {
        let trap = match dispatch(&mut m.core) {
            Ok(()) => continue,
            Err(trap) => trap,
        };
        m.core.settle_block_trap();
        let steps = m.core.steps;
        assert!(steps <= budget);
        let finished = matches!(trap, Trap::SupervisorCall { number: 7 });
        let position = (steps - u64::from(finished)) as usize;
        let cpu = &m.core.cpu;
        assert_eq!(
            (cpu.pc, cpu.regs, cpu.nzcv),
            trace[position],
            "entry {:#x}, steps {steps}, budget {budget}, slice {slice}, {trap:?}",
            trace[0].0
        );
        match trap {
            Trap::HostBoundary => {
                assert!(steps >= m.core.host_check_at);
                m.core.host_check_at = steps + slice;
                m.core.rearm();
            }
            Trap::Budget { .. } => {
                assert!(budget < trace.len() as u64);
                break;
            }
            Trap::SupervisorCall { number: 7 } => {
                assert_eq!(steps, trace.len() as u64);
                break;
            }
            _ => panic!("unexpected trap {trap:?}"),
        }
    }
}

#[test]
fn matches_each_exit_and_sliced_execution() {
    // Each form must actually be fused, including in the function body.
    const { assert!(windows::RUNS >= 10) };
    const { assert!(structured::RUNS >= windows::RUNS + 8) };
    windows::install();
    structured::install();
    let code = WORDS
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let mut m = Machine::with_layout(BASE, &code, 0x2000, DATA, DATA_SIZE);
    let mut random = Random(0x77f0_abec_45af_49ab);
    let mut state = State {
        x: [0; 31],
        sp: 0,
        nzcv: 0,
        memory: vec![0; DATA_SIZE as usize],
    };
    // A mismatch at each lane, and no mismatch. Test every budget
    // and slice through both loop heads and the normally inlined exit.
    for entry in [lifted::LOOP, lifted::SPLIT] {
        for mismatch in 0..=16 {
            for offset in [17, 4093] {
                state.x = std::array::from_fn(|_| random.next());
                state.nzcv = random.value() as u8 & 15;
                state.x[2] = 4;
                state.x[9] = u64::from(offset == 17); // one inlined exit returns, one calls
                for side in 0..2 {
                    let start = offset + side * 128;
                    let mut bytes = [73u8; 16];
                    if side == 1 && mismatch < 16 {
                        bytes[mismatch] ^= 1;
                    }
                    state.x[side] = DATA + start as u64;
                    state.memory[start..start + 16].copy_from_slice(&bytes);
                    m.memory.write(state.x[side], &bytes).unwrap();
                }
                let trace = reference(entry, &mut state);
                for dispatch in [windows::dispatch as Dispatch, structured::dispatch] {
                    exercise(&mut m, dispatch, &trace, u64::MAX, u64::MAX);
                    for limit in 1..=trace.len() as u64 {
                        exercise(&mut m, dispatch, &trace, limit, u64::MAX);
                        exercise(&mut m, dispatch, &trace, u64::MAX, limit);
                    }
                }
            }
        }
    }
    for (mode, &entry) in ENTRIES.iter().enumerate() {
        if [lifted::LOOP, lifted::SPLIT].contains(&entry) {
            continue;
        }
        let width = if mode < 4 { 4 } else { 8 };
        for position in 0..width {
            for (a, b) in [(0, 0), (0, 1), (1, 0), (255, 1), (2, 254), (129, 129)] {
                let mut left = [113, 0xff, 1, 0x88, 0x11, 0xff, 1, 1];
                let mut right = left;
                left[position] = a;
                right[position] = b;
                let length = if a != b || (a == 0 && mode % 4 >= 2) {
                    position + 1
                } else {
                    width
                };
                for guarded in 0..5 {
                    state.x = std::array::from_fn(|_| random.next());
                    state.nzcv = random.value() as u8 & 15;
                    for (side, bytes) in [left, right].iter().enumerate() {
                        let start = if guarded == side {
                            DATA_SIZE as usize - length
                        } else if guarded == 2 {
                            32 + 128 * side
                        } else if guarded == 3 {
                            15 + 128 * side
                        } else if side == 0 {
                            4093
                        } else {
                            31
                        };
                        state.memory[start..start + length].copy_from_slice(&bytes[..length]);
                        state.x[side] = DATA + start as u64;
                        m.memory.write(state.x[side], &bytes[..length]).unwrap();
                    }
                    let trace = reference(entry, &mut state);
                    for dispatch in [windows::dispatch as Dispatch, structured::dispatch] {
                        exercise(&mut m, dispatch, &trace, u64::MAX, u64::MAX);
                        for limit in 1..=trace.len() as u64 {
                            exercise(&mut m, dispatch, &trace, limit, u64::MAX);
                            exercise(&mut m, dispatch, &trace, u64::MAX, limit);
                        }
                    }
                }
            }
        }
    }
}
