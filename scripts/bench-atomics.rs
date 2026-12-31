//! Time live guest atomics through the same dynamic library as a translation.
//! Build and run as described in docs/development.md.

use echora_guest_shared::memory::{AtomicOp, Memory, READ, STATE_NORMAL, WRITE};
use std::hint::black_box;
use std::time::Instant;

fn measure(
    name: &str,
    offset: u64,
    changes: bool,
    mut operation: impl FnMut(u64, u8, u64) -> u64,
    memory: &mut Memory,
) {
    const CALLS: u64 = 200_000;
    let address = 0x1000 + offset;
    let mut times = [0; 9];
    for time in &mut times {
        memory.write_u32(address, 0).unwrap();
        let start = Instant::now();
        let mut sum = 0;
        for i in 0..CALLS {
            sum += operation(black_box(address), black_box(4), i);
        }
        *time = start.elapsed().as_nanos();
        assert_eq!(sum, if changes { CALLS * (CALLS - 1) / 2 } else { 0 });
        assert_eq!(
            memory.read_u32(address).unwrap(),
            if changes { CALLS as u32 } else { 0 }
        );
    }
    times.sort_unstable();
    println!("{offset} {name} {:.3}", times[4] as f64 / CALLS as f64);
}

fn main() {
    let mut memory = Memory::new(0x10000);
    memory
        .map(0x1000, 0x1000, READ | WRITE, STATE_NORMAL, "atomics")
        .unwrap();
    let mut view = memory.view();
    for offset in [0, 1] {
        measure(
            "cas",
            offset,
            true,
            |at, width, i| {
                view.compare_exchange_single_thread(at, width, i, i + 1, true, true)
                    .unwrap()
            },
            &mut memory,
        );
        measure(
            "miss",
            offset,
            false,
            |at, width, i| {
                view.compare_exchange_single_thread(at, width, i + 1, i, true, true)
                    .unwrap()
            },
            &mut memory,
        );
        measure(
            "add",
            offset,
            true,
            |at, width, _| {
                view.fetch_add_single_thread(at, width, 1, true, true)
                    .unwrap()
            },
            &mut memory,
        );
        measure(
            "swap",
            offset,
            true,
            |at, width, i| {
                view.atomic_rmw_single_thread(at, width, AtomicOp::Swap, i + 1, true, true)
                    .unwrap()
            },
            &mut memory,
        );
    }
    measure(
        "acquire",
        0,
        false,
        |at, width, _| view.load_acquire_rcpc_single_thread(at, width).unwrap(),
        &mut memory,
    );
}
