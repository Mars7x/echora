//! Runs workgroups of a translated compute program on the CPU and reports
//! what would hang or fault on a GPU (see `echora_shader::sim`).
//!
//! ```text
//! cargo run -p echora-shader --features sim --example simulate -- DUMP [X,Y,Z ...]
//! ```
//!
//! DUMP is a directory holding one dispatch:
//! - `program.spv`: the SPIR-V (little-endian words);
//! - `dispatch.txt`: lines `groups X Y Z` (the dispatch's workgroup counts),
//!   optionally `subgroup N` (default 32) and `loop_limit N` (iterations
//!   of one loop by one invocation that count as runaway, default 65536)
//!   and `spec ID VALUE` (a specialization constant, else its default);
//!   `builtin ID VALUE` (a built-in input by its SPIR-V number, as a
//!   vertex program's VertexIndex 42, BaseVertex 4424, InstanceIndex 43,
//!   BaseInstance 4425);
//!   for a fragment program (one pixel), `fragcoord X Y Z W` (FragCoord, W
//!   being 1/w) and `attribute LOCATION X Y Z W` (an interpolated input as
//!   Vulkan hands it over, perspective-corrected), floats; for a 2x2 quad
//!   instead (derivatives and implicit levels across it), per pixel N
//!   (0 top left, 1 top right, 2 bottom left, 3 bottom right) `quad N
//!   fragcoord X Y Z W`, `quad N attribute LOCATION X Y Z W` and `quad N
//!   helper`; `input LOCATION W0 W1 W2 W3` (also `quad N input ...`) an
//!   input vector exactly as the fragment stage's input variable holds it
//!   (hex words, missing ones 0; what IPA reads, before its own 1/w), in
//!   place of `attribute`; `front_facing 0|1` and `sample_mask W` (hex)
//!   those built-ins; `trace_pixel X Y` the pixel a program translated with
//!   ECHORA_VERTEX_TRACE records (else the FragCoord given): its record is
//!   printed as the runtime's ECHORA_VERTEX_TRACE_REPORT prints it (`out
//!   [...]`, `tex at OFFSET xTIMES W0 W1 W2 W3`), so the two compare field
//!   by field; `compare_op N` the depth comparisons' VkCompareOp where a
//!   sampler gives none; `sampler KEYS` the state of every sample whose
//!   binding has none of its own, `sampler SET BINDING KEYS` a combined
//!   image sampler's (or sampler variable's) and `sampler SET BINDING
//!   ELEMENT KEYS` a sampler array element's (the sampler pool, set 1
//!   binding 0, by the handle's sampler index), each from the defaults
//!   (nearest, clamped to the edge, no compare op), the keys any of
//!   `linear`/`nearest`, `min=`/`mag=` (`linear` or `nearest`),
//!   `mip_linear`/`mip_nearest`, `lod_bias=`, `min_lod=`, `max_lod=`,
//!   `anisotropy=` (recorded only), `repeat`,
//!   `address=U[,V[,W]]` (VkSamplerAddressMode numbers or names; a missing
//!   axis takes the last), `border=W0,W1,W2,W3` (hex words as the shader
//!   reads texels) and `compare=N` (VkCompareOp);
//! - `push.bin`: the push constants' bytes;
//! - `payload.bin`: a mesh program's task payload (what its task program
//!   wrote), if it has one;
//! - `uniform-SET-BINDING.bin`: each bound uniform buffer's bytes;
//! - `memory-ADDRESS.bin` (ADDRESS in hex, no 0x): device memory from that
//!   address: the page table and every page the dispatch may touch;
//! - `image-SET-BINDING.txt` (`WIDTH HEIGHT DEPTH LAYERS`) and
//!   `image-SET-BINDING.bin`: a bound texture's or image's level 0, layers
//!   (or 3D slices) one after another, each texel four little-endian u32:
//!   the components as the shader reads them (float bits for float, unorm
//!   and snorm formats, integers for integer ones; missing ones 0, 0, 0,
//!   1). Textures and images without these read as zeros. The `.bin`
//!   files are read in 64 KiB blocks as the run touches them, so large
//!   images cost only what is sampled;
//! - `image-SET-BINDING-ELEMENT.txt` and `.bin`: likewise, element ELEMENT
//!   of an image array (a texture pool view; its flags buffer is a
//!   `uniform-` file).
//!
//! Each X,Y,Z argument names a workgroup to run (default 0,0,0); `A..B`
//! names workgroups A to B - 1 by linear index (x fastest), and `all`
//! every one. Several run in sequence over one memory image, each seeing
//! the earlier ones' writes and atomics (a valid schedule, which lets a
//! last-workgroup pattern finish), unless `--independent` starts each from
//! the dump. `--quiet` prints only workgroups with problems, unmapped
//! pages or watched writes. Otherwise each workgroup's report lists
//! where its invocations ended and which guest EXIT (byte offset) each
//! took. `--registers=N,M` prints those invocations' registers (R, P, UR,
//! UP) as they ended. `--write-images=DIR` writes every bound image as the
//! run left it, in the dump's `image-SET-BINDING` format. Each
//! `watch=START..END` argument (hex addresses, or a `watch START END` line
//! in dispatch.txt) lists every store and atomic into that range, guest
//! (through the page table) or device: the invocation, the instruction
//! (index in the entry function, as the ends), its SPIR-V opcode and the
//! bytes before and after; then each watched word's first and last
//! values.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use echora_shader::sim::{Address, Image, Inputs, Machine, Sampler, Texels};

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let Some(directory) = arguments.first() else {
        eprintln!("usage: simulate DUMP [X,Y,Z ...]");
        std::process::exit(2);
    };
    let directory = Path::new(directory);
    let read = |name: &str| {
        std::fs::read(directory.join(name)).unwrap_or_else(|error| {
            eprintln!("{name}: {error}");
            std::process::exit(2);
        })
    };
    let words: Vec<u32> = read("program.spv")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&word| u32::from_le_bytes(word))
        .collect();
    let mut inputs = Inputs {
        workgroup_count: [1, 1, 1],
        push: std::fs::read(directory.join("push.bin")).unwrap_or_default(),
        payload: std::fs::read(directory.join("payload.bin")).unwrap_or_default(),
        ..Inputs::default()
    };
    let dispatch = String::from_utf8_lossy(&read("dispatch.txt")).into_owned();
    // The traced pixel (`trace_pixel`, else the FragCoord given).
    let mut trace_pixel: Option<u32> = None;
    for line in dispatch.lines() {
        let floats: Vec<u64> = line
            .split_whitespace()
            .filter_map(|field| field.parse::<f32>().ok())
            .map(|value| u64::from(value.to_bits()))
            .collect();
        let fields: Vec<&str> = line.split_whitespace().collect();
        if let ["quad", pixel, rest @ ..] = &fields[..]
            && let Ok(pixel) = pixel.parse::<usize>()
            && pixel < 4
        {
            if inputs.quad.len() < 4 {
                inputs
                    .quad
                    .resize(4, echora_shader::sim::QuadPixel::default());
            }
            let floats: Vec<f32> = rest.iter().filter_map(|f| f.parse().ok()).collect();
            let quad = &mut inputs.quad[pixel];
            match rest.first() {
                Some(&"fragcoord") if floats.len() == 4 => {
                    quad.frag_coord = [floats[0], floats[1], floats[2], floats[3]];
                }
                Some(&"attribute") if floats.len() == 5 => {
                    let words = floats[1..].iter().map(|v| u64::from(v.to_bits())).collect();
                    quad.locations.insert(floats[0] as u32, words);
                }
                Some(&"input") => {
                    if let Some((location, words)) = input_words(&rest[1..]) {
                        quad.locations.insert(location, words);
                    }
                }
                Some(&"helper") => quad.helper = true,
                _ => {}
            }
            continue;
        }
        if let ["sampler", rest @ ..] = &fields[..] {
            // `sampler [SET BINDING [ELEMENT]] KEYS`: a binding's (or a
            // sampler array element's) own state, else every other's.
            let numbers: Vec<u32> = rest.iter().map_while(|word| word.parse().ok()).collect();
            let keys = &rest[numbers.len()..];
            let parse = |state: Result<Sampler, String>| {
                state.unwrap_or_else(|error| {
                    eprintln!("dispatch.txt: {error}");
                    std::process::exit(2)
                })
            };
            match numbers[..] {
                [set, binding] => {
                    let state = parse(sampler_state(keys, Sampler::default()));
                    inputs.samplers.insert((set, binding), state);
                }
                [set, binding, element] => {
                    let state = parse(sampler_state(keys, Sampler::default()));
                    inputs.sampler_arrays.insert((set, binding, element), state);
                }
                [] => inputs.sampler = parse(sampler_state(keys, inputs.sampler)),
                _ => {
                    parse(Err(format!("sampler line `{line}`: SET BINDING [ELEMENT]")));
                }
            }
            continue;
        }
        if let ["compare_op", op] = &fields[..]
            && let Ok(op) = op.parse()
        {
            inputs.compare_op = Some(op);
            continue;
        }
        match line.split_whitespace().next() {
            Some("fragcoord") if floats.len() == 4 => {
                inputs.builtins.insert(15, floats);
                continue;
            }
            Some("attribute") if floats.len() == 5 => {
                let location = f32::from_bits(floats[0] as u32) as u32;
                inputs.locations.insert(location, floats[1..].to_vec());
                continue;
            }
            Some("input") => {
                if let Some((location, words)) = input_words(&fields[1..]) {
                    inputs.locations.insert(location, words);
                }
                continue;
            }
            Some("front_facing") if fields.len() == 2 => {
                let front = fields[1] != "0";
                inputs.builtins.insert(17, vec![u64::from(front)]);
                continue;
            }
            Some("sample_mask") if fields.len() == 2 => {
                if let Ok(mask) = u32::from_str_radix(fields[1].trim_start_matches("0x"), 16) {
                    inputs.builtins.insert(20, vec![u64::from(mask)]);
                }
                continue;
            }
            Some("trace_pixel") if fields.len() == 3 => {
                if let (Ok(x), Ok(y)) = (fields[1].parse::<u32>(), fields[2].parse::<u32>()) {
                    trace_pixel = Some(x | y << 16);
                }
                continue;
            }
            _ => {}
        }
        let fields: Vec<u32> = line
            .split_whitespace()
            .skip(1)
            .filter_map(|field| field.parse().ok())
            .collect();
        match (line.split_whitespace().next(), fields.as_slice()) {
            (Some("groups"), &[x, y, z]) => inputs.workgroup_count = [x, y, z],
            (Some("subgroup"), &[size]) => inputs.subgroup_size = size,
            (Some("builtin"), &[id, value]) => {
                inputs.builtins.insert(id, vec![u64::from(value)]);
            }
            (Some("loop_limit"), &[limit]) => inputs.loop_limit = limit,
            (Some("spec"), &[id, value]) => {
                inputs.specialization.insert(id, value);
            }
            (Some("watch"), _) => {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if let [_, start, end] = parts[..]
                    && let Some(range) = hex_range(&format!("{start}..{end}"))
                {
                    inputs.watch.push(range);
                }
            }
            _ => {}
        }
    }
    let mut uniforms = HashMap::new();
    let mut memory = BTreeMap::new();
    let mut images = HashMap::new();
    let mut image_arrays = HashMap::new();
    for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        let Some(stem) = name.strip_suffix(".bin") else {
            continue;
        };
        if let Some(key) = stem.strip_prefix("uniform-") {
            let parts: Vec<u32> = key
                .split('-')
                .filter_map(|part| part.parse().ok())
                .collect();
            if let [set, binding] = parts[..] {
                uniforms.insert((set, binding), read(&name));
            }
        } else if let Some(key) = stem.strip_prefix("image-") {
            let parts: Vec<u32> = key
                .split('-')
                .filter_map(|part| part.parse().ok())
                .collect();
            let header = String::from_utf8_lossy(&read(&format!("image-{key}.txt"))).into_owned();
            let size: Vec<u32> = header
                .split_whitespace()
                .filter_map(|field| field.parse().ok())
                .collect();
            if let [width, height, depth, layers] = size[..] {
                // Read as the run touches them: dumps hold images of
                // hundreds of megabytes.
                let texels = Texels::from_file(&directory.join(&name)).unwrap_or_else(|error| {
                    eprintln!("{name}: {error}");
                    std::process::exit(2);
                });
                let image = Image {
                    width,
                    height,
                    depth,
                    layers,
                    texels,
                };
                match parts[..] {
                    [set, binding] => {
                        images.insert((set, binding), image);
                    }
                    [set, binding, element] => {
                        image_arrays.insert((set, binding, element), image);
                    }
                    _ => {}
                }
            }
        } else if let Some(Ok(address)) = stem
            .strip_prefix("memory-")
            .map(|address| u64::from_str_radix(address, 16))
        {
            memory.insert(address, read(&name));
        }
    }
    inputs.uniforms = uniforms;
    inputs.memory = memory;
    inputs.images = images;
    inputs.image_arrays = image_arrays;
    let machine = Machine::new(&words);
    // A program translated with ECHORA_VERTEX_TRACE (a fragment program's
    // trace of one pixel): its record buffer, read back after the run.
    let trace_buffer = (machine.has_spec_id(echora_shader_abi::VERTEX_TRACE_LOW_SPEC_ID)
        && machine.has_spec_id(echora_shader_abi::VERTEX_TRACE_HIGH_SPEC_ID))
    .then_some(0x7e00_0000_0000u64);
    if let Some(buffer) = trace_buffer {
        inputs.memory.insert(buffer, vec![0; 64 * 512]);
        inputs
            .specialization
            .insert(echora_shader_abi::VERTEX_TRACE_LOW_SPEC_ID, buffer as u32);
        inputs.specialization.insert(
            echora_shader_abi::VERTEX_TRACE_HIGH_SPEC_ID,
            (buffer >> 32) as u32,
        );
        let frag_coord = inputs
            .quad
            .first()
            .map(|pixel| pixel.frag_coord)
            .or_else(|| {
                inputs.builtins.get(&15).map(|words| {
                    std::array::from_fn(|n| {
                        f32::from_bits(words.get(n).copied().unwrap_or(0) as u32)
                    })
                })
            });
        let pixel = trace_pixel.or_else(|| {
            frag_coord.map(|[x, y, ..]| (x.max(0.0) as u32) | (y.max(0.0) as u32) << 16)
        });
        if let Some(pixel) = pixel {
            inputs
                .specialization
                .insert(echora_shader_abi::FRAGMENT_TRACE_PIXEL_SPEC_ID, pixel);
        }
    }
    for argument in &arguments[1..] {
        if let Some(range) = argument.strip_prefix("watch=").and_then(hex_range) {
            inputs.watch.push(range);
        }
    }
    // --trace=N,NAME: every store to register NAME by invocation N.
    inputs.trace = arguments
        .iter()
        .filter_map(|argument| argument.strip_prefix("--trace="))
        .find_map(|spec| {
            let (number, name) = spec.split_once(',')?;
            Some((number.parse().ok()?, *machine.names.get(name)?))
        });
    let independent = arguments.iter().any(|argument| argument == "--independent");
    let quiet = arguments.iter().any(|argument| argument == "--quiet");
    let image_output = arguments
        .iter()
        .find_map(|argument| argument.strip_prefix("--write-images="))
        .map(std::path::PathBuf::from);
    // Invocations whose final registers to print.
    let shown: Vec<usize> = arguments
        .iter()
        .filter_map(|argument| argument.strip_prefix("--registers="))
        .flat_map(|list| list.split(','))
        .filter_map(|n| n.parse().ok())
        .collect();
    // The register variables by kind and number.
    let mut registers: Vec<(&str, u32, u32)> = machine
        .names
        .iter()
        .filter_map(|(name, &id)| {
            let at = name.find(|c: char| c.is_ascii_digit())?;
            let (kind, number) = name.split_at(at);
            matches!(kind, "R" | "P" | "UR" | "UP")
                .then(|| number.parse().ok().map(|number| (kind, number, id)))
                .flatten()
        })
        .collect();
    registers.sort_by_key(|&(kind, number, _)| {
        (
            ["R", "P", "UR", "UP"].iter().position(|k| *k == kind),
            number,
        )
    });
    let group_arguments: Vec<&String> = arguments[1..]
        .iter()
        .filter(|argument| !argument.starts_with("watch=") && !argument.starts_with("--"))
        .collect();
    // Workgroups by linear index, x fastest.
    let [count_x, count_y, count_z] = inputs.workgroup_count.map(|count| count.max(1));
    let total = count_x * count_y * count_z;
    let by_index = |n: u32| [n % count_x, n / count_x % count_y, n / (count_x * count_y)];
    let mut groups: Vec<[u32; 3]> = Vec::new();
    for argument in group_arguments {
        if argument == "all" {
            groups.extend((0..total).map(by_index));
        } else if let Some((first, end)) = argument.split_once("..") {
            if let (Ok(first), Ok(end)) = (first.parse::<u32>(), end.parse::<u32>()) {
                groups.extend((first..end.min(total)).map(by_index));
            }
        } else {
            let parts: Vec<u32> = argument
                .split(',')
                .filter_map(|part| part.parse().ok())
                .collect();
            if let [x, y, z] = parts[..] {
                groups.push([x, y, z]);
            }
        }
    }
    if groups.is_empty() {
        groups.push([0, 0, 0]);
    }
    if groups.len() > 1 && !independent {
        println!(
            "{} workgroups in sequence over one memory image (each sees the earlier ones' \
             writes and atomics)",
            groups.len()
        );
    }
    let hex = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .rev()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    // Each watched word's first and last value, and its writes.
    let mut words: BTreeMap<u64, (Vec<u8>, Vec<u8>, usize)> = BTreeMap::new();
    let mut failed = false;
    for group in groups {
        inputs.workgroup_id = group;
        let report = machine.simulate(&inputs);
        if let Some(buffer) = trace_buffer
            && let Some(bytes) = report.memory.get(&buffer)
        {
            for line in echora_shader::sim::trace_lines(bytes) {
                println!("{line}");
            }
        }
        let quiet_group = quiet
            && report.problems.is_empty()
            && report.writes.is_empty()
            && report.unmapped_pages.is_empty();
        if !quiet_group {
            println!(
                "workgroup {group:?} ({:?} invocations): {} barriers passed",
                machine.local_size,
                report.barriers.len()
            );
        }
        // Each invocation's first NaN and first infinite float result, as
        // runs of invocations (guest offsets need ECHORA_GUEST_LINES at
        // translation).
        for (what, sites) in [("NaN", &report.first_nan), ("Inf", &report.first_infinite)] {
            let mut start = 0;
            for n in 1..=sites.len() {
                if n == sites.len() || sites[n] != sites[start] {
                    if let Some((step, opcode, at)) = sites[start] {
                        let guest = step.map_or_else(
                            || "an unmarked guest instruction".to_string(),
                            |offset| format!("guest {offset:#06x}"),
                        );
                        println!(
                            "  invocations {start}-{} first made a {what} at {guest} \
                             (instruction {at}, SPIR-V opcode {opcode})",
                            n - 1
                        );
                    }
                    start = n;
                }
            }
        }
        for (step, value) in &report.traced {
            let guest =
                step.map_or_else(|| "unmarked".to_string(), |offset| format!("{offset:#06x}"));
            let words: Vec<String> = value.iter().map(|word| format!("{word:#x}")).collect();
            println!("  traced store at guest {guest}: {}", words.join(" "));
        }
        if !quiet {
            // Where invocations ended, as runs of invocations.
            let mut start = 0;
            for n in 1..=report.ends.len() {
                if n == report.ends.len() || report.ends[n] != report.ends[start] {
                    println!(
                        "  invocations {start}-{} ended at instruction {}",
                        n - 1,
                        report.ends[start]
                    );
                    start = n;
                }
            }
            // The guest EXIT each took, as runs of invocations.
            let mut start = 0;
            for n in 1..=report.exits.len() {
                if n == report.exits.len() || report.exits[n] != report.exits[start] {
                    let site = report.exits[start].map_or_else(
                        || "no guest EXIT".to_string(),
                        |offset| format!("the EXIT at {offset:#06x}"),
                    );
                    println!("  invocations {start}-{} took {site}", n - 1);
                    start = n;
                }
            }
            // The uniform buffer words read, as ranges per binding.
            let mut reads = report.uniform_reads.iter().peekable();
            while let Some(&(set, binding, first)) = reads.next() {
                let mut last = first;
                while let Some(&&(next_set, next_binding, next)) = reads.peek() {
                    if (next_set, next_binding, next) != (set, binding, last + 4) {
                        break;
                    }
                    last = next;
                    reads.next();
                }
                println!("  uniform {set}/{binding} read at {first:#x}..={last:#x}");
            }
        }
        // Guest pages the page table does not map: the program reads 0
        // from them and its stores there are dropped.
        let misses: u32 = report.unmapped_pages.values().sum();
        for (&page, &count) in &report.unmapped_pages {
            println!(
                "  note: guest page {:#x} (address {:#x}) is not mapped: {count} failed lookups",
                page,
                page << echora_shader_abi::PAGE_SHIFT
            );
        }
        if misses > 0 {
            println!(
                "  note: {misses} failed lookups across {} unmapped pages",
                report.unmapped_pages.len()
            );
        }
        for write in &report.writes {
            let guest = write
                .guest
                .map_or_else(|| "unmapped".to_string(), |guest| format!("{guest:#x}"));
            println!(
                "  write: invocation {} instruction {} (op {}) guest {guest} device {:#x}: \
                 {} -> {}",
                write.invocation,
                write.instruction,
                write.opcode,
                write.device,
                hex(&write.old),
                hex(&write.new)
            );
            let at = write.guest.unwrap_or(write.device);
            let entry = words
                .entry(at)
                .or_insert_with(|| (write.old.clone(), Vec::new(), 0));
            entry.1.clone_from(&write.new);
            entry.2 += 1;
        }
        if !quiet {
            for note in &report.notes {
                println!("  note: {note}");
            }
        }
        for problem in &report.problems {
            println!("  PROBLEM: {problem}");
        }
        // A task program's emitted groups; a mesh program's counts, its
        // primitives' indices and its vertices' positions.
        if let Some([x, y, z]) = report.mesh_tasks {
            println!("  task: emits {x}x{y}x{z} mesh workgroups");
        }
        if let Some((vertices, primitives)) = report.mesh_outputs {
            println!("  mesh: {vertices} vertices, {primitives} primitives");
            for (&variable, value) in &report.workgroup_outputs {
                match machine.builtin(variable) {
                    Some(0) => {
                        for (n, position) in value.chunks(4).enumerate() {
                            let floats: Vec<String> = position
                                .iter()
                                .map(|&word| format!("{}", f32::from_bits(word as u32)))
                                .collect();
                            println!("    vertex {n} position {}", floats.join(" "));
                        }
                    }
                    Some(5294..=5296) => {
                        let corners = match machine.builtin(variable) {
                            Some(5294) => 1,
                            Some(5295) => 2,
                            _ => 3,
                        };
                        for (n, indices) in
                            value.chunks(corners).take(primitives as usize).enumerate()
                        {
                            println!("    primitive {n} indices {indices:?}");
                        }
                    }
                    _ => {}
                }
            }
        }
        // A vertex program's position (BuiltIn Position), per invocation.
        if report.invocations.len() <= 4 {
            for (n, variables) in report.invocations.iter().enumerate() {
                for (&variable, value) in variables {
                    if machine.builtin(variable) == Some(0) && value.len() == 4 {
                        let floats: Vec<String> = value
                            .iter()
                            .map(|&word| format!("{}", f32::from_bits(word as u32)))
                            .collect();
                        println!("  invocation {n} position {}", floats.join(" "));
                    }
                }
            }
        }
        // A one-pixel run (a fragment program): its located variables (the
        // attributes given and the colours written).
        if report.invocations.len() <= 4 && !machine.locations.is_empty() {
            let mut located: Vec<(&u32, &u32)> = machine.locations.iter().collect();
            located.sort_by_key(|&(variable, location)| (*location, *variable));
            for (n, variables) in report.invocations.iter().enumerate() {
                for &(variable, location) in &located {
                    if let Some(value) = variables.get(variable) {
                        let floats: Vec<String> = value
                            .iter()
                            .map(|&word| format!("{}", f32::from_bits(word as u32)))
                            .collect();
                        // Index 1: a dual-source blend's second colour.
                        let index = match machine.indices.get(variable) {
                            Some(&index) if index != 0 => format!(" index {index}"),
                            _ => String::new(),
                        };
                        println!(
                            "  pixel {n} location {location}{index} (%{variable}): {}",
                            floats.join(" ")
                        );
                    }
                }
            }
        }
        for &n in &shown {
            let Some(variables) = report.invocations.get(n) else {
                continue;
            };
            let values: Vec<String> = registers
                .iter()
                .filter_map(|&(kind, number, id)| {
                    let value = *variables.get(&id)?.first()?;
                    Some(if kind.ends_with('P') {
                        format!("{kind}{number}={}", u8::from(value != 0))
                    } else {
                        format!("{kind}{number}={value:#x}")
                    })
                })
                .collect();
            println!(
                "  invocation {n} registers at its end: {}",
                values.join(" ")
            );
        }
        failed |= !report.problems.is_empty();
        if !independent {
            inputs.memory = report.memory;
            inputs.images = report.images;
        }
    }
    // --write-images=DIR: the images as the run left them, in the dump's
    // `image-SET-BINDING` format (after every workgroup in sequence).
    if let Some(directory) = &image_output {
        std::fs::create_dir_all(directory).expect("create the image directory");
        for (&(set, binding), image) in &inputs.images {
            let name = format!("image-{set}-{binding}");
            let header = format!(
                "{} {} {} {}\n",
                image.width, image.height, image.depth, image.layers
            );
            std::fs::write(directory.join(format!("{name}.txt")), header)
                .expect("write an image header");
            let bytes: Vec<u8> = image
                .texels
                .to_vec()
                .iter()
                .flatten()
                .flat_map(|word| word.to_le_bytes())
                .collect();
            std::fs::write(directory.join(format!("{name}.bin")), bytes).expect("write an image");
        }
    }
    for (address, (first, last, count)) in &words {
        println!(
            "watched {address:#x}: {} -> {} ({count} writes)",
            hex(first),
            hex(last)
        );
    }
    std::process::exit(i32::from(failed));
}

/// `START..END` in hex (with or without 0x).
fn hex_range(text: &str) -> Option<std::ops::Range<u64>> {
    let (start, end) = text.trim().split_once("..")?;
    let number = |text: &str| {
        let text = text.trim();
        u64::from_str_radix(text.strip_prefix("0x").unwrap_or(text), 16).ok()
    };
    Some(number(start)?..number(end)?)
}

/// A `sampler` line's keys on `state`: `linear` or `nearest` (both
/// filters), `min=` and `mag=` (`linear` or `nearest`, one filter),
/// `mip_linear` or `mip_nearest`, `lod_bias=`, `min_lod=` and `max_lod=`
/// (floats; a sample's λ gets the bias, then the clamps), `anisotropy=`
/// (maxAnisotropy, recorded only), `repeat` (every axis), `address=U[,V[,W]]`
/// (VkSamplerAddressMode numbers, or `repeat`, `mirrored_repeat`,
/// `clamp_to_edge`, `clamp_to_border`, `mirror_clamp_to_edge`; a missing
/// axis takes the last given), `border=W0,W1,W2,W3` (the border texel's
/// words as the shader reads them, hex) and `compare=N` (VkCompareOp).
fn sampler_state(keys: &[&str], mut state: Sampler) -> Result<Sampler, String> {
    let mode = |name: &str| {
        Ok(match name {
            "0" | "repeat" => Address::Repeat,
            "1" | "mirrored_repeat" => Address::MirroredRepeat,
            "2" | "clamp_to_edge" => Address::ClampToEdge,
            "3" | "clamp_to_border" => Address::ClampToBorder,
            "4" | "mirror_clamp_to_edge" => Address::MirrorClampToEdge,
            _ => return Err(format!("sampler address mode `{name}`")),
        })
    };
    for key in keys {
        match key.split_once('=') {
            None => match *key {
                "linear" => state = state.linear(),
                "nearest" => (state.mag_linear, state.min_linear) = (false, false),
                "mip_linear" => state.mip_linear = true,
                "mip_nearest" => state.mip_linear = false,
                "repeat" => state = state.repeat(),
                _ => return Err(format!("sampler key `{key}`")),
            },
            Some(("address", modes)) => {
                let modes = modes.split(',').map(mode).collect::<Result<Vec<_>, _>>()?;
                let last = *modes.last().ok_or("an empty address list")?;
                state.address = std::array::from_fn(|n| modes.get(n).copied().unwrap_or(last));
            }
            Some(("border", words)) => {
                let words: Vec<u32> = words
                    .split(',')
                    .map(|word| u32::from_str_radix(word.trim_start_matches("0x"), 16))
                    .collect::<Result<_, _>>()
                    .map_err(|error| format!("sampler border `{words}`: {error}"))?;
                if words.len() != 4 {
                    return Err(format!(
                        "sampler border needs four words, not {}",
                        words.len()
                    ));
                }
                state.border = [words[0], words[1], words[2], words[3]];
            }
            Some((which @ ("min" | "mag"), filter)) => {
                let linear = match filter {
                    "linear" => true,
                    "nearest" => false,
                    _ => return Err(format!("sampler {which} filter `{filter}`")),
                };
                if which == "min" {
                    state.min_linear = linear;
                } else {
                    state.mag_linear = linear;
                }
            }
            Some((which @ ("lod_bias" | "min_lod" | "max_lod" | "anisotropy"), number)) => {
                let number: f32 = number
                    .parse()
                    .map_err(|_| format!("sampler {which} `{number}`"))?;
                match which {
                    "lod_bias" => state.lod_bias = number,
                    "min_lod" => state.min_lod = number,
                    "max_lod" => state.max_lod = number,
                    _ => state.max_anisotropy = number,
                }
            }
            Some(("compare", op)) => {
                state.compare = Some(
                    op.parse()
                        .map_err(|_| format!("sampler compare op `{op}`"))?,
                );
            }
            _ => return Err(format!("sampler key `{key}`")),
        }
    }
    Ok(state)
}

/// `LOCATION w0 [w1 [w2 [w3]]]` (the words hex, as the stage's input
/// variable holds them; missing ones 0).
fn input_words(fields: &[&str]) -> Option<(u32, Vec<u64>)> {
    let (location, words) = fields.split_first()?;
    let location = location.parse().ok()?;
    let mut words: Vec<u64> = words
        .iter()
        .map(|word| u32::from_str_radix(word.trim_start_matches("0x"), 16).map(u64::from))
        .collect::<Result<_, _>>()
        .ok()?;
    words.resize(4, 0);
    Some((location, words))
}
