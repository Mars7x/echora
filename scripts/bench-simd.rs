//! Time the exported SIMD calls in a generated guest shared library.
//! See docs/development.md for build and comparison instructions.

use echora_guest_shared::{
    cpu::Cpu,
    memory::{Memory, READ, STATE_NORMAL, WRITE},
    simd::{
        FPSR_IXC, FpSize, VecFpOp, VecFpUnaryOp, VecIntOp::*, VecLongOp, VecUnaryOp, fp_convert,
        load_replicate, transfer_multiple, vec_fp_pairwise, vec_fp_unary, vec_int, vec_long,
        vec_unary,
    },
};
use std::time::Instant;

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("float") => float(),
        Some("integer") => integer(),
        Some("words") => words(),
        Some("transfers") => transfers(),
        Some("replicate") => replicate(),
        Some("roots") => roots(),
        _ => panic!("expected float, integer, words, transfers, replicate or roots"),
    }
}

fn words() {
    let mut cpu = Cpu::default();
    let mut v = 0x8000_0000_7fff_ffff_0000_0000_ffff_ffff_u128;
    for r in 1..32 {
        cpu.vectors[r] = v;
        v = v.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
    }
    for op in [Smin, Smax, CmEq, CmGt, CmGe, Add] {
        let mut sum = 0u128;
        let start = Instant::now();
        for i in 0..500_000 {
            vec_int(
                &mut cpu,
                op,
                32,
                true,
                false,
                0,
                1 + (i % 31) as u8,
                1 + ((i / 31) % 31) as u8,
            );
            sum = sum.wrapping_add(cpu.vectors[0]);
        }
        println!("{op:?} {} {}", start.elapsed().as_nanos(), sum);
    }
}

fn transfers() {
    let mut memory = Memory::new(1 << 24);
    memory
        .map(0x1000, 8192, READ | WRITE, STATE_NORMAL, "vectors")
        .unwrap();
    let data: Vec<u8> = (0..8192).map(|i| (i * 47 + 23) as u8).collect();
    memory.write(0x1000, &data).unwrap();
    let mut view = memory.view();
    let mut cpu = Cpu::default();
    for (regs, layout, bits, q) in [
        (4, 4, 32, true),
        (3, 3, 32, false),
        (4, 1, 32, true),
        (1, 1, 8, false),
        (2, 2, 16, true),
    ] {
        for load in [true, false] {
            let mut sum = 0u128;
            let start = Instant::now();
            for i in 0..250_000 {
                let address = 0x1000 + ((i * 31) & 4095);
                let rt = (i % 32) as u8;
                let moved = transfer_multiple(
                    &mut cpu, &mut view, address, rt, regs, layout, bits, q, load,
                )
                .unwrap();
                sum = sum.wrapping_add(cpu.vectors[rt as usize] ^ u128::from(moved));
            }
            let ns = start.elapsed().as_nanos();
            let mut bytes = [0u8; 8192];
            view.read(0x1000, &mut bytes).unwrap();
            for b in bytes {
                sum = sum.rotate_left(7) ^ u128::from(b);
            }
            println!("{regs}-{layout}-{bits}-{q}-{load} {ns} {sum}");
        }
    }
}

fn roots() {
    let mut cpu = Cpu::default();
    for r in 1..32 {
        for lane in 0..4 {
            let x = (r * 4 + lane) as f32 / 16.0;
            cpu.vectors[r] |= u128::from(x.to_bits()) << (lane * 32);
        }
    }
    for op in [VecFpUnaryOp::Sqrt, VecFpUnaryOp::RSqrtEstimate] {
        for q in [false, true] {
            let mut sum = 0u128;
            cpu.fpsr = 0;
            let start = Instant::now();
            for i in 0..500_000 {
                vec_fp_unary(&mut cpu, op, FpSize::S, q, false, 0, 1 + (i % 31) as u8, 0).unwrap();
                sum = sum.wrapping_add(cpu.vectors[0]);
            }
            println!(
                "{op:?}-{q} {} {sum}-{}",
                start.elapsed().as_nanos(),
                cpu.fpsr
            );
        }
    }
}

fn replicate() {
    let mut memory = Memory::new(1 << 24);
    memory
        .map(0x1000, 8192, READ | WRITE, STATE_NORMAL, "vectors")
        .unwrap();
    let data: Vec<u8> = (0..8192).map(|i| (i * 47 + 23) as u8).collect();
    memory.write(0x1000, &data).unwrap();
    let view = memory.view();
    let mut cpu = Cpu::default();
    for regs in 1..=4 {
        for bits in [8, 16, 32, 64] {
            for q in [false, true] {
                let mut sum = 0u128;
                let start = Instant::now();
                for i in 0..250_000 {
                    let address = 0x1000 + ((i * 31) & 4095);
                    let rt = (i % 32) as u8;
                    let moved =
                        load_replicate(&mut cpu, &view, address, rt, regs, bits, q).unwrap();
                    sum = sum.wrapping_add(u128::from(moved));
                    for r in 0..regs {
                        sum = sum.rotate_left(7) ^ cpu.vectors[usize::from((rt + r) % 32)];
                    }
                }
                println!("{regs}-{bits}-{q} {} {sum}", start.elapsed().as_nanos());
            }
        }
    }
}

fn integer() {
    use VecUnaryOp::*;
    let mut cpu = Cpu::default();
    let mut value = 0x8000_0000_7fff_ffff_0000_0000_ffff_ffff_u128;
    for r in 1..32 {
        cpu.vectors[r] = value;
        value = value.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
    }
    for op in [
        Not, CmEqZero, CmGeZero, CmGtZero, CmLeZero, CmLtZero, Rev64, Clz,
    ] {
        let bits = if op == Not { 8 } else { 32 };
        for q in [false, true] {
            let mut sum = 0u128;
            let start = Instant::now();
            for i in 0..500_000 {
                vec_unary(&mut cpu, op, bits, q, false, 0, 1 + (i % 31) as u8);
                sum = sum.wrapping_add(cpu.vectors[0]);
            }
            println!("{op:?}-{q} {} {sum}", start.elapsed().as_nanos());
        }
    }
    for signed in [true, false] {
        for upper in [false, true] {
            let mut sum = 0u128;
            let start = Instant::now();
            for i in 0..500_000 {
                vec_long(
                    &mut cpu,
                    VecLongOp::Addw,
                    signed,
                    16,
                    upper,
                    0,
                    1 + (i % 31) as u8,
                    1 + ((i / 31) % 31) as u8,
                );
                sum = sum.wrapping_add(cpu.vectors[0]);
            }
            println!("Addw-{signed}-{upper} {} {sum}", start.elapsed().as_nanos());
        }
    }
}

fn float() {
    let mut cpu = Cpu::default();
    for (from, to, exact) in [
        (FpSize::S, FpSize::D, true),
        (FpSize::D, FpSize::S, true),
        (FpSize::D, FpSize::S, false),
    ] {
        for i in 1..32 {
            let x = (i as f64 - 16.0) / if exact { 8.0 } else { 11.0 };
            cpu.vectors[i] = match from {
                FpSize::S => u128::from((x as f32).to_bits()),
                FpSize::D => u128::from(x.to_bits()),
            };
        }
        cpu.fpsr = 0;
        let mut sum = 0u128;
        let start = Instant::now();
        for i in 0..500_000 {
            fp_convert(&mut cpu, 0, 1 + (i % 31) as u8, from, to).unwrap();
            sum = sum.wrapping_add(cpu.vectors[0]);
        }
        println!(
            "{from:?}-{to:?}-{exact} {} {sum}-{}",
            start.elapsed().as_nanos(),
            cpu.fpsr
        );
    }
    for i in 1..32 {
        cpu.vectors[i] = 0;
        for lane in 0..4 {
            let x = (i * 4 + lane) as f32 / 8.0;
            cpu.vectors[i] |= u128::from(x.to_bits()) << (lane * 32);
        }
    }
    for q in [false, true] {
        for flags in [0, FPSR_IXC] {
            cpu.fpsr = flags;
            let mut sum = 0u128;
            let start = Instant::now();
            for i in 0..500_000 {
                vec_fp_pairwise(
                    &mut cpu,
                    VecFpOp::Add,
                    FpSize::S,
                    q,
                    false,
                    0,
                    1 + (i % 31) as u8,
                    1 + ((i / 31) % 31) as u8,
                )
                .unwrap();
                sum = sum.wrapping_add(cpu.vectors[0]);
            }
            println!(
                "Add-{q}-{flags} {} {sum}-{}",
                start.elapsed().as_nanos(),
                cpu.fpsr
            );
        }
    }
}
