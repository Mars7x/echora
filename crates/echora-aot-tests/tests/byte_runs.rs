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
                    | Instruction::CompareBranch { target, .. }
                    | Instruction::TestBranch { target, .. },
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
    if trace[0].0 == lifted::BRANCHED {
        // Simulate entering after a preceding block armed the stop word.
        // A cold entry always takes the original first block.
        m.core
            .stop
            .store(budget.min(slice), std::sync::atomic::Ordering::Relaxed);
    }
    loop {
        let trap = match dispatch(&mut m.core) {
            Ok(()) => {
                assert!(m.core.steps < trace.len() as u64, "comparison did not exit");
                continue;
            }
            Err(trap) => trap,
        };
        m.core.settle_block_trap();
        let steps = m.core.steps;
        assert!(steps <= budget);
        let finished = matches!(trap, Trap::SupervisorCall { number: 7 });
        let position = (steps - u64::from(finished)) as usize;
        let cpu = &m.core.cpu;
        let (pc, regs, nzcv) = trace[position];
        // The ordinary fused B.LO path omits a comparison whose flags
        // both sign arms overwrite. Check all flags observable on resume,
        // including the final pair's flags at the supervisor call.
        let dead_flags = trace[0].0 == lifted::BRANCHED
            && trace[position..].iter().find_map(|&(at, ..)| {
                let op = decode(WORDS[((at - BASE) / 4) as usize], at);
                let effect = echora_lift::defuse::effects(&op);
                (effect.reads.nzcv || effect.writes.nzcv).then_some(!effect.reads.nzcv)
            }) == Some(true);
        if !dead_flags {
            assert_eq!(cpu.nzcv, nzcv, "flags at {pc:#x}, steps {steps}");
        }
        assert_eq!(
            (cpu.pc, cpu.regs),
            (pc, regs),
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
    const { assert!(windows::RUNS >= 11) };
    const { assert!(structured::RUNS >= windows::RUNS + 9) };
    windows::install();
    structured::install();
    let code = WORDS
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let mut m = Machine::with_layout(BASE, &code, 0x3000, DATA, DATA_SIZE);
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
        let width = match mode {
            0..=3 => 4,
            4..=7 => 8,
            8 => 3,
            _ if entry == lifted::BRANCHED => 8,
            _ => unreachable!(),
        };
        for position in 0..width {
            for (a, b) in [(0, 0), (0, 1), (1, 0), (255, 1), (2, 254), (129, 129)] {
                let mut left = [113, 0xff, 1, 0x88, 0x11, 0xff, 1, 1];
                let mut right = left;
                left[position] = a;
                right[position] = b;
                // A wider load must never compare a fourth byte.
                if width == 3 {
                    right[3] ^= 0xff;
                }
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
                        let length = if width == 3 && guarded == 2 {
                            4
                        } else {
                            length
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

#[test]
#[ignore = "manual comparison timing"]
fn byte_comparison_cost() {
    // Eight pairs with result selection, termination and a conditional compare.
    time_comparison(ENTRIES[7], 8);
}

#[test]
#[ignore = "manual three-byte comparison timing"]
fn three_byte_cost() {
    time_comparison(ENTRIES[8], 3);
}

#[test]
#[ignore = "manual branched comparison timing"]
fn branched_byte_cost() {
    time_comparison(lifted::BRANCHED, 8);
}

#[inline(always)]
fn compare(core: &mut Core, dispatch: Dispatch, entry: u64, left: u64, right: u64) {
    core.cpu.pc = entry;
    core.cpu.regs[0] = left;
    core.cpu.regs[1] = right;
    core.cpu.regs[5] = 1;
    core.cpu.regs[10] = 0;
    loop {
        match dispatch(core) {
            Ok(()) => continue,
            Err(Trap::SupervisorCall { number: 7 }) => break,
            Err(other) => panic!("{other:?}"),
        }
    }
    core.settle_block_trap();
}

// A search makes the next load depend on the preceding comparison.
// Use one cache line per sorted key and probe both operand orders.
#[test]
#[ignore = "manual dependent comparison timing"]
fn byte_search_cost() {
    use std::hint::black_box;
    const COUNT: usize = 1 << 18;
    const STRIDE: usize = 64;
    const PASSES: usize = 128;
    fn key(n: usize) -> [u8; 8] {
        // Big-endian base 128, with a common prefix and no embedded zero.
        [
            b'k',
            b'e',
            b'y',
            b'-',
            1 + (n >> 14) as u8,
            1 + ((n >> 7) & 127) as u8,
            1 + (n & 127) as u8,
            0,
        ]
    }
    structured::install();
    let code = WORDS
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect::<Vec<_>>();
    let mut m = Machine::with_layout(BASE, &code, 0x3000, DATA, (COUNT * STRIDE) as u64 + 4096);
    let mut table = vec![0; COUNT * STRIDE];
    for (i, slot) in table.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
        slot[..8].copy_from_slice(&key(2 * i));
    }
    m.memory.write(DATA, &table).unwrap();
    let queries = DATA + table.len() as u64;
    let mut random = Random(0x984e13);
    let mut expected = [0usize; 256];
    for (i, position) in expected.iter_mut().enumerate() {
        let n = match i {
            0 => 0,
            1 => 2 * COUNT - 1,
            _ => random.next() as usize % (2 * COUNT),
        };
        m.memory.write(queries + 8 * i as u64, &key(n)).unwrap();
        // Even keys exist. Odd keys fall just after the preceding even key.
        *position = n.div_ceil(2);
    }
    let core = &mut m.core;
    core.max_steps = u64::MAX;
    core.host_check_at = u64::MAX;
    for fixed_left in [false, true] {
        core.steps = 0;
        core.rearm();
        let mut digest = 0usize;
        let start = std::time::Instant::now();
        for _ in 0..PASSES {
            for (i, &position) in expected.iter().enumerate() {
                let needle = black_box(queries + 8 * i as u64);
                let (mut lo, mut hi) = (0, COUNT);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    let probe = DATA + (mid * STRIDE) as u64;
                    let (left, right) = if fixed_left {
                        (needle, probe)
                    } else {
                        (probe, needle)
                    };
                    compare(core, structured::dispatch, ENTRIES[7], left, right);
                    let sign = core.cpu.regs[10] as i32;
                    let less = if fixed_left { sign > 0 } else { sign < 0 };
                    if less {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                assert_eq!(lo, position);
                digest += lo;
            }
        }
        let elapsed = start.elapsed();
        let side = if fixed_left { "left" } else { "right" };
        println!(
            "{side} {:.3} ns/search {} {digest}",
            elapsed.as_nanos() as f64 / (256 * PASSES) as f64,
            core.steps
        );
    }
}

fn time_comparison(entry: u64, width: usize) {
    let dispatch = if entry == lifted::BRANCHED {
        windows::install();
        windows::dispatch as Dispatch
    } else {
        structured::dispatch
    };
    use std::hint::black_box;
    structured::install();
    let code = WORDS
        .iter()
        .flat_map(|word| word.to_le_bytes())
        .collect::<Vec<_>>();
    let mut m = Machine::with_layout(BASE, &code, 0x3000, DATA, DATA_SIZE);
    let left = [0x75u8; 8];
    let mut random = Random(0x347ae123);
    m.memory.write(DATA, &left).unwrap();
    const PASSES: u64 = 2048;
    let mut state = State {
        x: [0; 31],
        sp: 0,
        nzcv: 0,
        memory: vec![0; DATA_SIZE as usize],
    };
    state.x[5] = 1;
    state.memory[..8].copy_from_slice(&left);
    for group in ["fixed", "mixed", "equal", "early", "terminator"] {
        if width == 3 && group == "terminator" {
            continue;
        }
        let mut expected_steps = 0;
        let mut expected_digest = 0u64;
        let addresses: Vec<_> = (0..256)
            .map(|i| {
                let mut right = left;
                let position = match group {
                    "equal" => width as u64,
                    "early" => random.next() % 2,
                    _ => random.next() % (width as u64 + 1),
                };
                if position < width as u64 {
                    right[position as usize] = if random.next() & 1 != 0 { 0xf2 } else { 0x30 };
                }
                let mut input = left;
                if group == "terminator" {
                    let lane = i % 8;
                    input[lane] = 0;
                    right = input;
                }
                let offset = 16 + i * 16;
                let address = DATA + offset as u64;
                let pair = [input, right];
                m.memory.write(address, pair.as_flattened()).unwrap();
                state.memory[offset..offset + 16].copy_from_slice(pair.as_flattened());
                let base = if group == "fixed" { DATA } else { address };
                state.x[0] = base;
                state.x[1] = address + 8;
                state.x[10] = 0;
                expected_steps += reference(entry, &mut state).len() as u64;
                expected_digest += state.x[10] ^ u64::from(state.nzcv);
                (base, address + 8)
            })
            .collect();
        let core = &mut m.core;
        core.max_steps = u64::MAX;
        core.host_check_at = u64::MAX;
        core.steps = 0;
        core.rearm();
        let start = std::time::Instant::now();
        let mut digest = 0u64;
        for _ in 0..PASSES {
            for &pair in &addresses {
                let (left, right) = black_box(pair);
                compare(core, dispatch, entry, left, right);
                digest = digest.wrapping_add(core.cpu.regs[10] ^ u64::from(core.cpu.nzcv));
            }
        }
        let elapsed = start.elapsed();
        assert_eq!(core.steps, expected_steps * PASSES);
        assert_eq!(digest, expected_digest * PASSES);
        println!(
            "{group} {:.3} ns {} {digest}",
            elapsed.as_nanos() as f64 / (PASSES as f64 * addresses.len() as f64),
            core.steps
        );
    }
}

#[test]
fn branched_comparison_requires_identical_arms_and_one_code_page() {
    use echora_lift::codegen::{CodeRegion, EmitOptions, discover, emit_rust_split_with};

    // Move the whole position-independent fixture so a code page boundary
    // can split the pairs or just the out-of-line sign assignments.
    let start = ((lifted::BRANCHED - BASE) / 4) as usize;
    let fused = |base: u64, words: &[u32]| {
        let region = CodeRegion {
            name: "comparison".into(),
            base,
            bytes: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
        };
        let code = discover(&[region], &[base], words.len()).unwrap();
        let (_, regions) = emit_rust_split_with(
            &code,
            16,
            EmitOptions {
                window_memory: true,
                fused_flags: true,
                untagged_blocks: true,
                split_ticks: true,
                ..EmitOptions::default()
            },
        );
        regions
            .iter()
            .any(|(_, source)| source.contains("lane + 1) * 13"))
    };
    let original = &WORDS[start..];
    assert!(fused(lifted::BRANCHED, original));
    assert!(!fused(BASE + 0xf00, original));
    assert!(!fused(BASE + 0xe40, original));
    for (index, mask) in [
        (0, 2 << 5),            // the left load clobbers its own pointer
        (5, 1),                 // reversed sign
        (13 + 1, 1 << 10),      // nonadjacent byte
        (3 * 13 + 10, 1),       // different continuation register
        (7 * 13 + 12, 1 << 24), // last guard reversed
        (8 * 13 + 2, 1 << 5),   // negative arm selects -2
        (8 * 13 + 3, 1),        // sign arm rejoins at a different instruction
        (8 * 13 + 5, 1),        // mismatch skips the continuation test
        (8 * 13 + 4, 1 << 16),  // mismatch copies a different register
    ] {
        let mut changed = original.to_vec();
        changed[index] ^= mask;
        assert!(!fused(lifted::BRANCHED, &changed), "accepted word {index}");
    }
}
