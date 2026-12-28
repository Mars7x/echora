//! Translate every dumped program stage and rank the refusals.
//!
//! `cargo run --release -p echora-shader --example survey -- DIR` reads
//! the `stage-<key>.code` / `.control` pairs `echora shaders --dump` (or
//! ECHORA_SHADER_DIR) writes, translates each as its header names it
//! (compute programs take their workgroup, shared and local memory sizes
//! from the control section's words at 0x58..0x6c, as the runtime does),
//! and prints each refusal reason (numbers dropped) with how many
//! programs it stopped. Task and mesh programs are told apart as the
//! runtime does and translated against the state their own control
//! section gives. Then the device features the translated programs need
//! beyond core Vulkan (`echora_shader::requirements`), each with how many
//! programs need it and one that does (key and instruction offset), and
//! the `.DNZ` multiplies by how they are written. `SURVEY_KEYS=KEY,...`
//! also prints, for each of those programs, its SPIR-V words and `.DNZ`
//! multiplies. `SURVEY_TIME=1` reports the total time inside the translator,
//! excluding file I/O and the feature survey.

use std::collections::BTreeMap;

use echora_shader_abi::{MeshParameters, Parameters, Stage};

fn main() {
    let directory = std::env::args().nth(1).expect("usage: survey DIR");
    let mut reasons: BTreeMap<String, (u32, String)> = BTreeMap::new();
    // Feature: (programs, reason, an example key and offset).
    let mut needs: BTreeMap<&'static str, (u32, &'static str, String)> = BTreeMap::new();
    // TXQs whose view came from the handle's other uses, and the rest.
    let (mut txq_inferred, mut txq_fallback) = (0u32, 0u32);
    // The fallbacks by component mask, and some reading component 2.
    let mut fallback_masks: BTreeMap<u8, u32> = BTreeMap::new();
    let mut fallback_third: Vec<String> = Vec::new();
    let (mut total, mut translated, mut unread) = (0u32, 0u32, 0u32);
    let mut dnz = [0u32; 3];
    let keys = std::env::var("SURVEY_KEYS").unwrap_or_default();
    let keys: Vec<&str> = keys.split(',').filter(|key| !key.is_empty()).collect();
    let (mut mesh_count, mut task_count) = (0u32, 0u32);
    let mut entries: Vec<_> = std::fs::read_dir(&directory)
        .expect("read the directory")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "code")
        })
        .collect();
    entries.sort();
    // A task program's INIT word (+0x58) is the mesh stage's when the two
    // are bound together; the pairs are not in the dump, so each mesh
    // program in the task program's slot (header kind 3, which NVN uses
    // when a task program holds the vertex slot) is translated with the
    // task program passing the most payload, and each task program
    // against the first such mesh program's output counts.
    let (mut task_init, mut paired_sizes) = (None::<u32>, None::<u32>);
    for path in &entries {
        let (Ok(code), Ok(control)) = (
            std::fs::read(path),
            std::fs::read(path.with_extension("control")),
        ) else {
            continue;
        };
        let word = |offset: usize| {
            control
                .get(offset..)
                .and_then(|rest| rest.first_chunk::<4>())
                .map_or(0, |bytes| u32::from_le_bytes(*bytes))
        };
        let kind = code
            .first_chunk::<4>()
            .map_or(0, |word| (u32::from_le_bytes(*word) >> 10) & 0xf);
        if !echora_shader::is_graphics(&code) {
            continue;
        }
        if kind == 1 && word(0x60) == 0 && word(0x58) & 0x3f != 0 {
            let passed = |init: u32| init >> 22 & 0x1ff;
            if task_init.is_none_or(|init| passed(word(0x58)) > passed(init)) {
                task_init = Some(word(0x58));
            }
        }
        if kind == 3 && word(0x60) != 0 && paired_sizes.is_none() {
            paired_sizes = Some(word(0x60));
        }
    }
    let outputs = |sizes: u32| {
        let (vertices, primitives) = (sizes & 0xffff, sizes >> 16);
        4 | (vertices & 0x1ff) << 4 | (primitives & 0x3ff) << 13
    };
    let timing = std::env::var_os("SURVEY_TIME").is_some();
    let mut translation_time = std::time::Duration::ZERO;
    for path in entries {
        total += 1;
        let Ok(code) = std::fs::read(&path) else {
            unread += 1;
            continue;
        };
        let control = std::fs::read(path.with_extension("control")).unwrap_or_default();
        let word = |offset: usize| {
            control
                .get(offset..)
                .and_then(|rest| rest.first_chunk::<4>())
                .map_or(0, |bytes| u32::from_le_bytes(*bytes))
        };
        let mut parameters = Parameters::default();
        // Task and mesh programs as the runtime's `bound_mesh_program` tells
        // them apart (header kind, control words): a mesh program has its
        // vertex and primitive counts at +0x60, a task program its threads
        // at +0x58 bits 5:0.
        let kind = code
            .first_chunk::<4>()
            .map_or(0, |word| (u32::from_le_bytes(*word) >> 10) & 0xf);
        let graphics = echora_shader::is_graphics(&code);
        let sizes = word(0x60);
        if graphics && matches!(kind, 1 | 3) && sizes != 0 {
            mesh_count += 1;
            let init = match task_init {
                Some(init) if kind == 3 => init,
                _ => word(0x58) & !0x3f,
            };
            parameters.stage_slot = Some(Stage::Mesh);
            parameters.mesh = Some(MeshParameters {
                task: false,
                registers: [outputs(sizes), (word(0x58) & 0x3f) << 20, init],
                primitive_header: None,
            });
        } else if graphics && kind == 1 && word(0x58) & 0x3f != 0 {
            task_count += 1;
            parameters.stage_slot = Some(Stage::Task);
            parameters.mesh = Some(MeshParameters {
                task: true,
                registers: [outputs(paired_sizes.unwrap_or(0)), 0, word(0x58)],
                primitive_header: None,
            });
        } else if graphics && kind == 3 {
            eprintln!("{} kind 3 with +0x60 = 0", path.display());
        }
        if !graphics {
            let workgroup = [word(0x58), word(0x5c), word(0x60)];
            if workgroup.iter().all(|size| (1..=1024).contains(size)) {
                parameters.workgroup_size = Some(workgroup);
            }
            parameters.shared_memory_size = Some(word(0x64));
            parameters.local_memory_size = Some(word(0x68));
        }
        let key = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or("")
            .trim_start_matches("stage-")
            .to_string();
        let options = echora_shader_abi::Options::default();
        let started = timing.then(std::time::Instant::now);
        let result = echora_shader::translate_with_needs(&code, &parameters, &options);
        if let Some(started) = started {
            translation_time += started.elapsed();
        }
        match result {
            Ok((program, program_needs)) => {
                translated += 1;
                for (total, count) in dnz.iter_mut().zip(program_needs.dnz) {
                    *total += count;
                }
                if keys
                    .iter()
                    .any(|wanted| *wanted == "*" || key.starts_with(wanted))
                {
                    let [fmul, ffma, kept] = program_needs.dnz;
                    println!(
                        "{key}: {} SPIR-V words; .DNZ: {fmul} FMUL as fmulz, {ffma} FFMA as ffmaz, {kept} with a select",
                        program.spirv.len()
                    );
                    // SURVEY_SPV_DIR=DIR: also write the module as <key>.spv.
                    if let Some(directory) = std::env::var_os("SURVEY_SPV_DIR") {
                        let bytes: Vec<u8> = program
                            .spirv
                            .iter()
                            .flat_map(|word| word.to_le_bytes())
                            .collect();
                        let path = std::path::Path::new(&directory).join(format!("{key}.spv"));
                        std::fs::write(&path, bytes).expect("write SPIR-V");
                    }
                }
                txq_inferred += program_needs.txq_views.0;
                txq_fallback += program_needs.txq_views.1;
                for &(mask, offset) in &program_needs.txq_fallbacks {
                    *fallback_masks.entry(mask).or_insert(0) += 1;
                    if mask & 4 != 0 && fallback_third.len() < 5 {
                        fallback_third.push(format!("{key} at {offset:#x} (mask {mask:#x})"));
                    }
                }
                let list =
                    echora_shader::requirements::requirements(&program, &program_needs, &options);
                for requirement in list {
                    let entry = needs.entry(requirement.feature).or_insert_with(|| {
                        let at = requirement
                            .first_use
                            .map_or_else(String::new, |offset| format!(" at {offset:#x}"));
                        (0, requirement.reason, format!("{key}{at}"))
                    });
                    entry.0 += 1;
                }
            }
            Err(error) => {
                if std::env::var_os("SURVEY_RAW").is_some() {
                    eprintln!("{key} {} at {:?}", error.reason, error.offset);
                }
                // One bucket per reason with its numbers dropped.
                let reason: String = error
                    .reason
                    .split_whitespace()
                    .map(|part| {
                        if part.starts_with("0x")
                            || part.chars().all(|c| c.is_ascii_digit() || c == ',')
                        {
                            "N"
                        } else {
                            part
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                let entry = reasons.entry(reason).or_insert((0, key));
                entry.0 += 1;
            }
        }
    }
    let mut ranked: Vec<_> = reasons.into_iter().collect();
    ranked.sort_by_key(|(_, (count, _))| std::cmp::Reverse(*count));
    println!(
        "{total} stages ({mesh_count} mesh, {task_count} task), {translated} translated, {unread} unreadable"
    );
    if timing {
        println!("Translation time {:.6} s", translation_time.as_secs_f64());
    }
    for (reason, (count, example)) in ranked {
        println!("{count:6}  {reason}  (e.g. {example})");
    }
    let mut needed: Vec<_> = needs.into_iter().collect();
    needed.sort_by_key(|(_, (count, _, _))| std::cmp::Reverse(*count));
    println!(
        "TXQ views: {txq_inferred} from the handle's other uses, {txq_fallback} queried as 2D arrays"
    );
    for (mask, count) in &fallback_masks {
        println!("{count:6}  fallback TXQ mask {mask:#x}");
    }
    for example in &fallback_third {
        println!("        fallback reading component 2: {example}");
    }
    println!(
        ".DNZ multiplies: {} FMUL as fmulz, {} FFMA as ffmaz, {} with a select (rounding or scale)",
        dnz[0], dnz[1], dnz[2]
    );
    println!("device features needed beyond core Vulkan 1.3:");
    for (feature, (count, reason, example)) in needed {
        println!("{count:6}  {feature}: {reason}  (e.g. {example})");
    }
}
